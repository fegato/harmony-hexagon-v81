#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/audio/q4aud_io.py
==========================

Canonical `Q4AU` v1 binary container writer, reader, verifier, and row-wise
`Q8_0_g32` / `Q4_0_g32` / `F16` / `BF16` / `F32` quantizers matching
`src_audio/q4_audio_format.h` and `src_audio/q4_audio_loader.c` byte-for-byte.

Binary layout (little-endian):
  - Header (`128 B`, `<4s9I5Q32s16s`):
      magic="Q4AU", version=1, model_kind (1=QWEN3_ASR_06B, 2=SILMA_TTS_V1_VOCOS),
      flags, n_tensors, sample_rate, n_mel_bins, n_fft, hop_length, reserved0=0,
      meta_json_off, meta_json_len, vocab_off, vocab_len, tensor_table_off,
      sha256[32] (FIPS 180-4 SHA-256 over file bytes `[128 .. EOF)`), reserved[16].
  - Metadata JSON (UTF-8, optional, 64-byte padded after end)
  - Vocab blob (UTF-8, optional, 64-byte padded after end)
  - Tensor Table (`n_tensors * 128 B`, `<64s6I2Q24s`, 64-byte aligned):
      name[64], qtype (0=F32, 1=F16, 2=Q8_0_g32, 3=Q4_0_g32, 4=BF16),
      n_dims (1..4), dims[4], data_off (64-byte aligned), byte_size, reserved[24].
  - Tensor Payloads (each 64-byte aligned; `Q8_0_g32` & `Q4_0_g32` quantized row-wise
    over inner dim `K = dims[n_dims - 1]` matching `q4_aud_expected_bytes`!).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

Q4_AUD_MAGIC = b"Q4AU"
Q4_AUD_VERSION = 1
Q4_AUD_HEADER_BYTES = 128
Q4_AUD_TENSOR_ENTRY_BYTES = 128
Q4_AUD_DATA_ALIGN = 64

MODEL_KIND_QWEN3_ASR_06B = 1
MODEL_KIND_SILMA_TTS_V1_VOCOS = 2
MODEL_KIND_COHERE_ASR2 = 3
MODEL_KIND_AUDAR_TTS_NEUCODEC = 4

QT_F32 = 0
QT_F16 = 1
QT_Q8_0_G32 = 2
QT_Q4_0_G32 = 3
QT_BF16 = 4
QT_Q5_0_G32 = 5
QT_Q5_0_4X4 = 6

QT_NAMES: Dict[int, str] = {
    QT_F32: "F32",
    QT_F16: "F16",
    QT_Q8_0_G32: "Q8_0_g32",
    QT_Q4_0_G32: "Q4_0_g32",
    QT_BF16: "BF16",
    QT_Q5_0_G32: "Q5_0_g32",
    QT_Q5_0_4X4: "Q5_0_4x4",
}

FLAG_HAS_SHA256 = 1 << 0
FLAG_COMMERCIAL_OK = 1 << 1
FLAG_HAS_VOCOS = 1 << 2
FLAG_BILINGUAL_AR_EN = 1 << 3

Q8_BLOCK_ELEMS = 32
Q8_BLOCK_BYTES = 34  # fp16 scale d (2 B) + int8 qs[32] (32 B)
Q4_BLOCK_ELEMS = 32
Q4_BLOCK_BYTES = 18  # fp16 scale d (2 B) + uint8 qs[16] (16 B, lo4=0..15, hi4=16..31, zp=8)
Q5_BLOCK_ELEMS = 32
Q5_BLOCK_BYTES = 22  # fp16 scale d (2 B) + uint8 qh[4] (4 B) + uint8 qs[16] (16 B, 5-bit sym [-16..+15])
Q5_4X4_ROWS = 4
Q5_4X4_BLOCK_BYTES = 88  # fp16 d[4] (8 B) + uint8 qh[16] (16 B) + uint8 qs[64] (64 B)

HEADER_STRUCT = struct.Struct("<4s9I5Q32s16s")
TENSOR_STRUCT = struct.Struct("<64s6I2Q24s")
assert HEADER_STRUCT.size == Q4_AUD_HEADER_BYTES
assert TENSOR_STRUCT.size == Q4_AUD_TENSOR_ENTRY_BYTES


def align_up(offset: int, alignment: int = Q4_AUD_DATA_ALIGN) -> int:
    return (offset + alignment - 1) & ~(alignment - 1)


def row_byte_stride(qtype: int, k_inner: int) -> int:
    if k_inner <= 0:
        raise ValueError(f"Inner dim must be > 0, got {k_inner}")
    if qtype == QT_F32:
        return k_inner * 4
    if qtype in (QT_F16, QT_BF16):
        return k_inner * 2
    if qtype == QT_Q8_0_G32:
        return ((k_inner + 31) // 32) * Q8_BLOCK_BYTES
    if qtype == QT_Q4_0_G32:
        return ((k_inner + 31) // 32) * Q4_BLOCK_BYTES
    if qtype == QT_Q5_0_G32:
        return ((k_inner + 31) // 32) * Q5_BLOCK_BYTES
    if qtype == QT_Q5_0_4X4:
        return ((k_inner + 31) // 32) * Q5_4X4_BLOCK_BYTES
    raise ValueError(f"Unsupported qtype={qtype}")


def expected_tensor_bytes(qtype: int, shape: Sequence[int]) -> int:
    if not (1 <= len(shape) <= 4):
        raise ValueError(f"Q4AU supports 1..4 dims, got {shape}")
    outer = 1
    for d in shape[:-1]:
        if int(d) <= 0:
            raise ValueError(f"Invalid shape {shape}")
        outer *= int(d)
    if qtype == QT_Q5_0_4X4:
        ngroups = (outer + Q5_4X4_ROWS - 1) // Q5_4X4_ROWS
        return ngroups * row_byte_stride(qtype, int(shape[-1]))
    return outer * row_byte_stride(qtype, int(shape[-1]))


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 uint16 matching `q4_aud_f32_to_bf16` (preserving NaNs as 0x7FC0)."""
    u = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    b16 = (rounded >> np.uint32(16)).astype("<u2")
    return np.where(is_nan, np.uint16(0x7FC0), b16).astype("<u2")


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(u16, dtype="<u2").astype("<u4") << np.uint32(16)
    return u32.view("<f4")


def quantize_q8_0_rows(arr_f32: np.ndarray) -> bytes:
    """
    Row-wise `Q8_0_g32` matching `q4_aud_quantize_q8_0` in `src_audio/q4_audio_loader.c`:
      - Each inner row `K = shape[-1]` padded to `nb * 32` blocks.
      - Per block: `d = amax(|v|) / 127.0` stored as IEEE FP16, `qs[i] = clamp(round(v / d), -127, 127)` int8.
    """
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    k = int(a.shape[-1])
    rows = a.reshape(-1, k)
    n_rows = int(rows.shape[0])
    nb = (k + 31) // 32
    k_pad = nb * 32
    if k_pad != k:
        padded = np.zeros((n_rows, k_pad), dtype=np.float32)
        padded[:, :k] = rows
    else:
        padded = rows
    blk = padded.reshape(n_rows * nb, 32)
    amax = np.max(np.abs(blk), axis=1, keepdims=True)
    # Clamp scale to IEEE FP16 max normal (65504.0) and quantize using exact FP16-rounded scale
    d_clamped = np.minimum(amax / np.float32(127.0), np.float32(65504.0))
    d_f16 = np.ascontiguousarray(d_clamped[:, 0].astype("<f2"))
    d_eff = d_f16.astype(np.float32)[:, None]
    inv_d = np.where(d_eff > 0.0, np.float32(1.0) / np.where(d_eff > 0.0, d_eff, np.float32(1.0)), np.float32(0.0))
    dh_u8 = d_f16.view(np.uint8).reshape(n_rows * nb, 2)
    qs_i8 = np.clip(np.rint(blk * inv_d), -127.0, 127.0).astype(np.int8)
    out = np.empty((n_rows * nb, Q8_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = dh_u8
    out[:, 2:] = qs_i8.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0_rows(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Bit-exact inverse of `quantize_q8_0_rows` matching `q4_aud_dequantize_q8_0`."""
    k = int(shape[-1])
    outer = 1
    for d in shape[:-1]:
        outer *= int(d)
    nb = (k + 31) // 32
    expected = outer * nb * Q8_BLOCK_BYTES
    if len(raw) < expected:
        raise ValueError(f"Q8_0 buffer too short: {len(raw)} < {expected}")
    u8 = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(outer * nb, Q8_BLOCK_BYTES)
    d = np.ascontiguousarray(u8[:, :2]).view("<f2").astype(np.float32)  # [N*nb, 1]
    qs = u8[:, 2:].view(np.int8).astype(np.float32)
    vals = (d * qs).reshape(outer, nb * 32)[:, :k]
    return np.ascontiguousarray(vals, dtype=np.float32).reshape(tuple(shape))


def quantize_q4_0_rows(arr_f32: np.ndarray) -> bytes:
    """
    Row-wise `Q4_0_g32` matching `q4_aud_quantize_q4_0` in `src_audio/q4_audio_loader.c`:
      - Per 32-elem block: `vmax = argmax_abs(v)`, `d = vmax / -8.0` stored as IEEE FP16.
      - `lo4 = clamp(round(v[0..15] / d) + 8, 0, 15)`, `hi4 = clamp(round(v[16..31] / d) + 8, 0, 15)`.
      - `qs[j] = (lo4[j] & 0x0F) | ((hi4[j] & 0x0F) << 4)`.
    """
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    k = int(a.shape[-1])
    rows = a.reshape(-1, k)
    n_rows = int(rows.shape[0])
    nb = (k + 31) // 32
    k_pad = nb * 32
    if k_pad != k:
        padded = np.zeros((n_rows, k_pad), dtype=np.float32)
        padded[:, :k] = rows
    else:
        padded = rows
    blk = padded.reshape(n_rows * nb, 32)
    idx_max = np.argmax(np.abs(blk), axis=1)
    vmax = blk[np.arange(n_rows * nb), idx_max]
    # Clamp scale to IEEE FP16 finite range [-65504.0, 65504.0] and quantize using exact FP16-rounded scale
    d_clamped = np.clip(vmax / np.float32(-8.0), np.float32(-65504.0), np.float32(65504.0))
    d_f16 = np.ascontiguousarray(d_clamped.astype("<f2"))
    d_eff = d_f16.astype(np.float32)
    nz = np.abs(d_eff) > np.float32(0.0)
    inv_d = np.where(nz, np.float32(1.0) / np.where(nz, d_eff, np.float32(1.0)), np.float32(0.0))[:, None]
    dh_u8 = d_f16.view(np.uint8).reshape(n_rows * nb, 2)
    q = np.clip(np.rint(blk * inv_d) + np.float32(8.0), 0.0, 15.0).astype(np.uint8)
    packed = (q[:, :16] & np.uint8(0x0F)) | ((q[:, 16:] & np.uint8(0x0F)) << np.uint8(4))
    out = np.empty((n_rows * nb, Q4_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = dh_u8
    out[:, 2:] = packed
    return out.tobytes()


def dequantize_q4_0_rows(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Bit-exact inverse of `quantize_q4_0_rows` matching `q4_aud_dequantize_q4_0`."""
    k = int(shape[-1])
    outer = 1
    for d in shape[:-1]:
        outer *= int(d)
    nb = (k + 31) // 32
    expected = outer * nb * Q4_BLOCK_BYTES
    if len(raw) < expected:
        raise ValueError(f"Q4_0 buffer too short: {len(raw)} < {expected}")
    u8 = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(outer * nb, Q4_BLOCK_BYTES)
    d = np.ascontiguousarray(u8[:, :2]).view("<f2").astype(np.float32)  # [N*nb, 1]
    qs = u8[:, 2:]
    lo = (qs & np.uint8(0x0F)).astype(np.int32) - 8
    hi = (qs >> np.uint8(4)).astype(np.int32) - 8
    vals = np.empty((outer * nb, 32), dtype=np.float32)
    vals[:, :16] = d * lo.astype(np.float32)
    vals[:, 16:] = d * hi.astype(np.float32)
    vals = vals.reshape(outer, nb * 32)[:, :k]
    return np.ascontiguousarray(vals, dtype=np.float32).reshape(tuple(shape))


def quantize_q5_0_rows(arr_f32: np.ndarray) -> bytes:
    """
    Row-wise `Q5_0_g32` (`22 B/block`) matching `q4_aud_quantize_q5_0` in `src_audio/q4_audio_loader.c`:
      - Per 32-elem block: `vmax = argmax_abs(v)`, `d = vmax / -16.0` stored as IEEE FP16.
      - `q = clamp(round(v / d) + 16, 0, 31)` (signed 5-bit `[-16..+15]`).
      - `qh[4]` stores 32 high bits in little-endian bit order; `qs[16]` packs lo4(0..15) | hi4(16..31).
    """
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    k = int(a.shape[-1])
    rows = a.reshape(-1, k)
    n_rows = int(rows.shape[0])
    nb = (k + 31) // 32
    k_pad = nb * 32
    if k_pad != k:
        padded = np.zeros((n_rows, k_pad), dtype=np.float32)
        padded[:, :k] = rows
    else:
        padded = rows
    blk = padded.reshape(n_rows * nb, 32)
    idx_max = np.argmax(np.abs(blk), axis=1)
    vmax = blk[np.arange(n_rows * nb), idx_max]
    d_clamped = np.clip(vmax / np.float32(-16.0), np.float32(-65504.0), np.float32(65504.0))
    d_f16 = np.ascontiguousarray(d_clamped.astype("<f2"))
    d_eff = d_f16.astype(np.float32)
    nz = np.abs(d_eff) > np.float32(0.0)
    inv_d = np.where(nz, np.float32(1.0) / np.where(nz, d_eff, np.float32(1.0)), np.float32(0.0))[:, None]
    dh_u8 = d_f16.view(np.uint8).reshape(n_rows * nb, 2)
    q = np.clip(np.rint(blk * inv_d) + np.float32(16.0), 0.0, 31.0).astype(np.uint8)
    hi_bits = ((q >> np.uint8(4)) & np.uint8(1)).reshape(n_rows * nb, 4, 8)
    qh_u8 = np.packbits(hi_bits, axis=2, bitorder="little").reshape(n_rows * nb, 4)
    packed = (q[:, :16] & np.uint8(0x0F)) | ((q[:, 16:] & np.uint8(0x0F)) << np.uint8(4))
    out = np.empty((n_rows * nb, Q5_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = dh_u8
    out[:, 2:6] = qh_u8
    out[:, 6:] = packed
    return out.tobytes()


def dequantize_q5_0_rows(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Bit-exact inverse of `quantize_q5_0_rows` matching `q4_aud_dequantize_q5_0`."""
    k = int(shape[-1])
    outer = 1
    for d in shape[:-1]:
        outer *= int(d)
    nb = (k + 31) // 32
    expected = outer * nb * Q5_BLOCK_BYTES
    if len(raw) < expected:
        raise ValueError(f"Q5_0 buffer too short: {len(raw)} < {expected}")
    u8 = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(outer * nb, Q5_BLOCK_BYTES)
    d = np.ascontiguousarray(u8[:, :2]).view("<f2").astype(np.float32)  # [N*nb, 1]
    qh_bits = np.unpackbits(u8[:, 2:6], axis=1, bitorder="little").astype(np.int32)  # [N*nb, 32]
    qs = u8[:, 6:]
    lo = ((qs & np.uint8(0x0F)).astype(np.int32) | (qh_bits[:, :16] << 4)) - 16
    hi = ((qs >> np.uint8(4)).astype(np.int32) | (qh_bits[:, 16:] << 4)) - 16
    vals = np.empty((outer * nb, 32), dtype=np.float32)
    vals[:, :16] = d * lo.astype(np.float32)
    vals[:, 16:] = d * hi.astype(np.float32)
    vals = vals.reshape(outer, nb * 32)[:, :k]
    return np.ascontiguousarray(vals, dtype=np.float32).reshape(tuple(shape))


def repack_q5_0_to_4x4(raw_q5: bytes, shape: Sequence[int]) -> bytes:
    """Zero-overhead 4-row superblock repack matching `q4_aud_repack_q5_0_to_4x4` & ARM64 SDOT kernel."""
    k = int(shape[-1])
    outer = 1
    for d in shape[:-1]:
        outer *= int(d)
    nb = (k + 31) // 32
    exp_in = outer * nb * Q5_BLOCK_BYTES
    if len(raw_q5) < exp_in:
        raise ValueError(f"Q5_0 repack input too short: {len(raw_q5)} < {exp_in}")
    ngroups = (outer + Q5_4X4_ROWS - 1) // Q5_4X4_ROWS
    padded_rows = ngroups * Q5_4X4_ROWS
    src = np.frombuffer(raw_q5[:exp_in], dtype=np.uint8).reshape(outer, nb, Q5_BLOCK_BYTES)
    if padded_rows != outer:
        buf = np.zeros((padded_rows, nb, Q5_BLOCK_BYTES), dtype=np.uint8)
        buf[:outer] = src
    else:
        buf = src
    # [ngroups, 4, nb, 22] -> [ngroups, nb, 4, 22]
    grp = np.transpose(buf.reshape(ngroups, Q5_4X4_ROWS, nb, Q5_BLOCK_BYTES), (0, 2, 1, 3))
    out = np.empty((ngroups, nb, Q5_4X4_BLOCK_BYTES), dtype=np.uint8)
    out[:, :, 0:8] = grp[:, :, :, 0:2].reshape(ngroups, nb, 8)
    out[:, :, 8:24] = grp[:, :, :, 2:6].reshape(ngroups, nb, 16)
    out[:, :, 24:88] = grp[:, :, :, 6:22].reshape(ngroups, nb, 64)
    return out.tobytes()


def quantize_q5_0_4x4(arr_f32: np.ndarray) -> bytes:
    raw_q5 = quantize_q5_0_rows(arr_f32)
    return repack_q5_0_to_4x4(raw_q5, arr_f32.shape)


def dequantize_q5_0_4x4(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Bit-exact inverse of `quantize_q5_0_4x4` matching `q4_aud_dequantize_q5_0_4x4_row`."""
    k = int(shape[-1])
    outer = 1
    for d in shape[:-1]:
        outer *= int(d)
    nb = (k + 31) // 32
    ngroups = (outer + Q5_4X4_ROWS - 1) // Q5_4X4_ROWS
    expected = ngroups * nb * Q5_4X4_BLOCK_BYTES
    if len(raw) < expected:
        raise ValueError(f"Q5_0_4x4 buffer too short: {len(raw)} < {expected}")
    u8 = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(ngroups, nb, Q5_4X4_BLOCK_BYTES)
    d_part = u8[:, :, 0:8].reshape(ngroups, nb, Q5_4X4_ROWS, 2)
    qh_part = u8[:, :, 8:24].reshape(ngroups, nb, Q5_4X4_ROWS, 4)
    qs_part = u8[:, :, 24:88].reshape(ngroups, nb, Q5_4X4_ROWS, 16)
    blk = np.concatenate([d_part, qh_part, qs_part], axis=3)  # [ngroups, nb, 4, 22]
    row_major = np.transpose(blk, (0, 2, 1, 3)).reshape(ngroups * Q5_4X4_ROWS, nb, Q5_BLOCK_BYTES)[:outer]
    return dequantize_q5_0_rows(np.ascontiguousarray(row_major).tobytes(), shape)


def encode_tensor(arr: np.ndarray, qtype: int) -> Tuple[bytes, float]:
    """Encode a float32/float16/bf16 NumPy tensor to `qtype` bytes and compute SQNR (dB)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("Refusing to pack non-finite tensor values into Q4AU")
    if qtype == QT_F32:
        raw = np.ascontiguousarray(a, dtype="<f4").tobytes()
        return raw, float("inf")
    if qtype == QT_F16:
        f16 = np.ascontiguousarray(a, dtype="<f2")
        dq = f16.astype(np.float32)
        if not np.all(np.isfinite(dq)):
            raise ValueError("FP16 tensor encoding overflowed to non-finite values")
        raw = f16.tobytes()
    elif qtype == QT_BF16:
        u16 = f32_to_bf16_u16(a)
        dq = bf16_u16_to_f32(u16)
        raw = u16.tobytes()
    elif qtype == QT_Q8_0_G32:
        raw = quantize_q8_0_rows(a)
        dq = dequantize_q8_0_rows(raw, a.shape)
    elif qtype == QT_Q4_0_G32:
        raw = quantize_q4_0_rows(a)
        dq = dequantize_q4_0_rows(raw, a.shape)
    elif qtype == QT_Q5_0_G32:
        raw = quantize_q5_0_rows(a)
        dq = dequantize_q5_0_rows(raw, a.shape)
    elif qtype == QT_Q5_0_4X4:
        raw = quantize_q5_0_4x4(a)
        dq = dequantize_q5_0_4x4(raw, a.shape)
    else:
        raise ValueError(f"Unsupported qtype={qtype}")
    if not np.all(np.isfinite(dq)):
        raise ValueError(f"Dequantized Q4AU tensor (qtype={qtype}) contains non-finite values")
    sig = float(np.sum(a.astype(np.float64) ** 2))
    nse = float(np.sum((a.astype(np.float64) - dq.astype(np.float64)) ** 2))
    if not (math.isfinite(sig) and math.isfinite(nse)):
        raise ValueError(f"Non-finite SQNR energy during Q4AU encode (sig={sig}, nse={nse})")
    sqnr = 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30)) if nse > 0.0 else float("inf")
    return raw, sqnr


def decode_tensor(raw: bytes, qtype: int, shape: Sequence[int]) -> np.ndarray:
    if qtype == QT_F32:
        return np.frombuffer(raw, dtype="<f4").reshape(tuple(shape)).copy()
    if qtype == QT_F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(tuple(shape)).copy()
    if qtype == QT_BF16:
        return bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2")).reshape(tuple(shape)).copy()
    if qtype == QT_Q8_0_G32:
        return dequantize_q8_0_rows(raw, shape)
    if qtype == QT_Q4_0_G32:
        return dequantize_q4_0_rows(raw, shape)
    if qtype == QT_Q5_0_G32:
        return dequantize_q5_0_rows(raw, shape)
    if qtype == QT_Q5_0_4X4:
        return dequantize_q5_0_4x4(raw, shape)
    raise ValueError(f"Unsupported qtype={qtype}")


@dataclass
class Q4AudTensorSpec:
    name: str
    qtype: int
    shape: Tuple[int, ...]
    data_off: int
    byte_size: int


@dataclass
class Q4AudHeader:
    version: int
    model_kind: int
    flags: int
    n_tensors: int
    sample_rate: int
    n_mel_bins: int
    n_fft: int
    hop_length: int
    meta_json_off: int
    meta_json_len: int
    vocab_off: int
    vocab_len: int
    tensor_table_off: int
    sha256: bytes


def write_q4aud(
    out_path: Path,
    *,
    model_kind: int,
    sample_rate: int,
    n_mel_bins: int,
    n_fft: int,
    hop_length: int,
    tensors: Sequence[Tuple[str, np.ndarray, int]],
    meta_dict: Optional[Mapping[str, Any]] = None,
    vocab_bytes: bytes = b"",
    flags: int = FLAG_HAS_SHA256 | FLAG_COMMERCIAL_OK | FLAG_BILINGUAL_AR_EN,
) -> Dict[str, Any]:
    """
    Atomically write a canonical `Q4AU` v1 `.q4aud` file with 64-byte aligned tensor payloads
    and FIPS 180-4 SHA-256 over `[128 .. EOF)`.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    meta_raw = (
        json.dumps(meta_dict, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if meta_dict is not None
        else b""
    )
    vocab_raw = bytes(vocab_bytes)
    n_tensors = len(tensors)
    flags_eff = int(flags) | FLAG_HAS_SHA256

    seen_names = set()
    for name, arr, qt in tensors:
        name_b = name.encode("utf-8")
        if len(name_b) == 0 or len(name_b) > 63:
            raise ValueError(f"Tensor name must be 1..63 UTF-8 bytes, got {name!r} ({len(name_b)} B)")
        if name in seen_names:
            raise ValueError(f"Duplicate tensor name: {name!r}")
        seen_names.add(name)
        if not (1 <= arr.ndim <= 4):
            raise ValueError(f"Tensor {name!r} has invalid ndim={arr.ndim}")
        if qt not in QT_NAMES:
            raise ValueError(f"Tensor {name!r} has invalid qtype={qt}")

    # Pre-encode payloads & compute exact deterministic offsets:
    #   [0..128)                Header (128 B)
    #   [128..meta_end)         meta_json (if len > 0)
    #   [vocab_off..vocab_end)  vocab blob (64B aligned, if len > 0)
    #   [table_off..table_end)  tensor table (64B aligned, n_tensors * 128 B)
    #   [data_off..EOF)         64B aligned tensor payloads
    cursor = Q4_AUD_HEADER_BYTES
    if meta_raw:
        meta_off = cursor
        meta_len = len(meta_raw)
        cursor = align_up(cursor + meta_len, Q4_AUD_DATA_ALIGN)
    else:
        meta_off = 0
        meta_len = 0

    if vocab_raw:
        vocab_off = align_up(cursor, Q4_AUD_DATA_ALIGN)
        vocab_len = len(vocab_raw)
        cursor = align_up(vocab_off + vocab_len, Q4_AUD_DATA_ALIGN)
    else:
        vocab_off = 0
        vocab_len = 0

    table_off = align_up(cursor, Q4_AUD_DATA_ALIGN)
    cursor = align_up(table_off + n_tensors * Q4_AUD_TENSOR_ENTRY_BYTES, Q4_AUD_DATA_ALIGN)

    entries_packed: List[bytes] = []
    payload_blobs: List[Tuple[int, bytes]] = []
    manifest_tensors: List[Dict[str, Any]] = []
    sqnr_by_qt: Dict[str, List[float]] = {}

    for name, arr, qt in tensors:
        blob, sqnr = encode_tensor(arr, qt)
        exp_b = expected_tensor_bytes(qt, arr.shape)
        if len(blob) != exp_b:
            raise RuntimeError(f"Internal size mismatch on {name!r}: {len(blob)} != {exp_b}")
        data_off = align_up(cursor, Q4_AUD_DATA_ALIGN)
        cursor = align_up(data_off + len(blob), Q4_AUD_DATA_ALIGN)

        dims4 = [int(arr.shape[i]) if i < arr.ndim else 0 for i in range(4)]
        name_fixed = name.encode("utf-8").ljust(64, b"\x00")
        entries_packed.append(
            TENSOR_STRUCT.pack(
                name_fixed,
                int(qt),
                int(arr.ndim),
                dims4[0], dims4[1], dims4[2], dims4[3],
                int(data_off),
                int(len(blob)),
                b"\x00" * 24,
            )
        )
        payload_blobs.append((data_off, blob))
        qt_name = QT_NAMES[qt]
        if math.isfinite(sqnr):
            sqnr_by_qt.setdefault(qt_name, []).append(sqnr)
        manifest_tensors.append({
            "name": name,
            "qtype": qt_name,
            "qtype_id": int(qt),
            "shape": [int(x) for x in arr.shape],
            "data_off": int(data_off),
            "byte_size": int(len(blob)),
            "sqnr_db": round(sqnr, 3) if math.isfinite(sqnr) else None,
        })

    total_size = cursor
    h = hashlib.sha256()

    with tmp_path.open("wb") as f:
        # Reserve 128 B header (filled once SHA-256 over [128..EOF) is finalized)
        f.write(b"\x00" * Q4_AUD_HEADER_BYTES)
        pos = Q4_AUD_HEADER_BYTES

        def _pad_to(target_off: int) -> None:
            nonlocal pos
            if target_off < pos:
                raise RuntimeError(f"Non-monotonic offset {target_off} < {pos}")
            if target_off > pos:
                z = b"\x00" * (target_off - pos)
                f.write(z)
                h.update(z)
                pos = target_off

        if meta_raw:
            _pad_to(meta_off)
            f.write(meta_raw)
            h.update(meta_raw)
            pos += len(meta_raw)

        if vocab_raw:
            _pad_to(vocab_off)
            f.write(vocab_raw)
            h.update(vocab_raw)
            pos += len(vocab_raw)

        _pad_to(table_off)
        for ent in entries_packed:
            f.write(ent)
            h.update(ent)
            pos += len(ent)

        for data_off, blob in payload_blobs:
            _pad_to(data_off)
            f.write(blob)
            h.update(blob)
            pos += len(blob)

        _pad_to(total_size)
        sha_digest = h.digest()

        hdr_bytes = HEADER_STRUCT.pack(
            Q4_AUD_MAGIC,
            Q4_AUD_VERSION,
            int(model_kind),
            int(flags_eff),
            int(n_tensors),
            int(sample_rate),
            int(n_mel_bins),
            int(n_fft),
            int(hop_length),
            0,  # reserved0
            int(meta_off),
            int(meta_len),
            int(vocab_off),
            int(vocab_len),
            int(table_off),
            sha_digest,
            b"\x00" * 16,
        )
        f.seek(0)
        f.write(hdr_bytes)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp_path, out_path)

    full_file_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    sqnr_summary = {
        qt_k: {
            "count": len(vals),
            "min_db": round(min(vals), 3),
            "mean_db": round(sum(vals) / len(vals), 3),
            "max_db": round(max(vals), 3),
        }
        for qt_k, vals in sorted(sqnr_by_qt.items())
    }
    return {
        "schema": "harmony_q4aud_v1_manifest",
        "path": str(out_path.name),
        "total_bytes": int(total_size),
        "total_mib": round(total_size / (1024.0 ** 2), 3),
        "model_kind": int(model_kind),
        "n_tensors": int(n_tensors),
        "sample_rate": int(sample_rate),
        "n_mel_bins": int(n_mel_bins),
        "n_fft": int(n_fft),
        "hop_length": int(hop_length),
        "payload_sha256": sha_digest.hex(),
        "file_sha256": full_file_sha,
        "sqnr_summary": sqnr_summary,
        "tensors": manifest_tensors,
    }


def read_and_verify_q4aud(
    path: Path,
    *,
    verify_sha256: bool = True,
) -> Tuple[Q4AudHeader, Optional[Dict[str, Any]], bytes, Dict[str, Q4AudTensorSpec]]:
    """Read and strictly validate a `Q4AU` v1 `.q4aud` file (mirrors `q4_aud_file_open`)."""
    raw = Path(path).read_bytes()
    if len(raw) < Q4_AUD_HEADER_BYTES:
        raise ValueError(f"Q4AU file too small: {len(raw)} B")
    unp = HEADER_STRUCT.unpack_from(raw, 0)
    magic = unp[0]
    if magic != Q4_AUD_MAGIC:
        raise ValueError(f"Bad Q4AU magic: {magic!r}")
    hdr = Q4AudHeader(
        version=unp[1],
        model_kind=unp[2],
        flags=unp[3],
        n_tensors=unp[4],
        sample_rate=unp[5],
        n_mel_bins=unp[6],
        n_fft=unp[7],
        hop_length=unp[8],
        meta_json_off=unp[10],
        meta_json_len=unp[11],
        vocab_off=unp[12],
        vocab_len=unp[13],
        tensor_table_off=unp[14],
        sha256=unp[15],
    )
    if hdr.version != Q4_AUD_VERSION:
        raise ValueError(f"Unsupported Q4AU version {hdr.version}")
    if hdr.model_kind not in (
        MODEL_KIND_QWEN3_ASR_06B,
        MODEL_KIND_SILMA_TTS_V1_VOCOS,
        MODEL_KIND_COHERE_ASR2,
        MODEL_KIND_AUDAR_TTS_NEUCODEC,
    ):
        raise ValueError(f"Unknown model_kind {hdr.model_kind}")
    if unp[9] != 0:
        raise ValueError(f"Non-zero reserved0={unp[9]}")

    if verify_sha256:
        if (hdr.flags & FLAG_HAS_SHA256) == 0 or hdr.sha256 == b"\x00" * 32:
            raise ValueError("Q4AU missing mandatory FLAG_HAS_SHA256 or zero sha256 digest")
        got_sha = hashlib.sha256(raw[Q4_AUD_HEADER_BYTES:]).digest()
        if got_sha != hdr.sha256:
            raise ValueError("Q4AU SHA-256 payload mismatch")

    meta_dict: Optional[Dict[str, Any]] = None
    if hdr.meta_json_len > 0:
        if hdr.meta_json_off < Q4_AUD_HEADER_BYTES or hdr.meta_json_off + hdr.meta_json_len > len(raw):
            raise ValueError("meta_json out of bounds")
        meta_dict = json.loads(raw[hdr.meta_json_off : hdr.meta_json_off + hdr.meta_json_len].decode("utf-8"))

    vocab_bytes = b""
    if hdr.vocab_len > 0:
        if hdr.vocab_off < Q4_AUD_HEADER_BYTES or hdr.vocab_off + hdr.vocab_len > len(raw):
            raise ValueError("vocab blob out of bounds")
        vocab_bytes = raw[hdr.vocab_off : hdr.vocab_off + hdr.vocab_len]

    tbl_end = hdr.tensor_table_off + hdr.n_tensors * Q4_AUD_TENSOR_ENTRY_BYTES
    if hdr.n_tensors > 0 and (hdr.tensor_table_off < Q4_AUD_HEADER_BYTES or tbl_end > len(raw)):
        raise ValueError("tensor table out of bounds")

    specs: Dict[str, Q4AudTensorSpec] = {}
    for i in range(hdr.n_tensors):
        ent = TENSOR_STRUCT.unpack_from(raw, hdr.tensor_table_off + i * Q4_AUD_TENSOR_ENTRY_BYTES)
        name_raw = ent[0].split(b"\x00", 1)[0].decode("utf-8")
        qt, n_dims = int(ent[1]), int(ent[2])
        if not (1 <= n_dims <= 4):
            raise ValueError(f"Tensor {name_raw!r} has invalid n_dims={n_dims} (must be 1..4)")
        if name_raw in specs:
            raise ValueError(f"Duplicate tensor name {name_raw!r}")
        dims = tuple(int(ent[3 + j]) for j in range(n_dims))
        data_off, byte_size = int(ent[7]), int(ent[8])
        if data_off < Q4_AUD_HEADER_BYTES or data_off % Q4_AUD_DATA_ALIGN != 0:
            raise ValueError(f"Tensor {name_raw!r} data_off={data_off} invalid or not 64-byte aligned")
        exp_b = expected_tensor_bytes(qt, dims)
        if byte_size != exp_b or data_off + byte_size > len(raw):
            raise ValueError(f"Tensor {name_raw!r} bounds/size mismatch ({byte_size} vs {exp_b})")
        specs[name_raw] = Q4AudTensorSpec(
            name=name_raw, qtype=qt, shape=dims, data_off=data_off, byte_size=byte_size
        )
    return hdr, meta_dict, vocab_bytes, specs


def load_q4aud_tensor(path: Path, spec: Q4AudTensorSpec) -> np.ndarray:
    with Path(path).open("rb") as f:
        f.seek(spec.data_off)
        raw = f.read(spec.byte_size)
    return decode_tensor(raw, spec.qtype, spec.shape)
