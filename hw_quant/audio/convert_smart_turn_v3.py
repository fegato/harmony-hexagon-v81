#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/audio/convert_smart_turn_v3.py
=======================================

Offline converter, architecture/license inspector, and pure-NumPy reference
evaluator for `pipecat-ai/smart-turn-v3` (BSD-2-Clause, Whisper-tiny encoder +
attention pooling + 3-layer MLP classifier, ~8 MB INT8) into Harmony's compact
pure-C11 `Q4ST` v1 binary container (`src_audio/q4_eager_duplex.{h,c}`).

Zero external ONNXRuntime / PyTorch / protobuf dependencies at runtime:
uses an embedded pure-Python ONNX wire parser + NumPy to extract all 79 tensors
directly from `smart-turn-v3.2-cpu.onnx` (static INT8 QDQ) or
`smart-turn-v3.2-gpu.onnx` (FP32) without lossy weight re-quantization.

Canonical `Q4ST` v1 Binary Layout (exact 128 B Header + 128 B Tensor Entries):
  - Header (`128 B`, `<4s9I5Q32s16s`):
      magic="Q4ST", version=1, model_kind=1 (SMART_TURN_V3), flags,
      n_tensors, sample_rate (16000), n_mel_bins (80), n_fft (400),
      hop_length (160), max_audio_sec (8), meta_json_off, meta_json_len,
      reserved_u64_0 (0), reserved_u64_1 (0), tensor_table_off,
      sha256[32] (FIPS 180-4 SHA-256 over file bytes [128 .. EOF)), reserved[16].
  - Metadata JSON (UTF-8, 64-byte padded after end)
  - Tensor Table (`n_tensors * 128 B`, `<64s6I2Q24s`, 64-byte aligned):
      name[64], qtype (0=F32, 1=F16, 2=Q8_0_G32, 3=I8_PER_ROW),
      n_dims (1..4), dims[4], data_off (64-byte aligned), byte_size, reserved[24].
  - Tensor Payloads (each 64-byte aligned).

Usage:
  python3 hw_quant/audio/convert_smart_turn_v3.py --self-test
  python3 hw_quant/audio/convert_smart_turn_v3.py --inspect smart-turn-v3.2-cpu.onnx
  python3 hw_quant/audio/convert_smart_turn_v3.py --onnx smart-turn-v3.2-cpu.onnx --out smart_turn_v3.q4st
  python3 hw_quant/audio/convert_smart_turn_v3.py --synthetic-test-out /tmp/st_mini.q4st
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# =============================================================================
# 1. Q4ST v1 Binary Format Constants (Byte-Exact Mirror of q4_eager_duplex.h)
# =============================================================================

Q4ST_MAGIC = b"Q4ST"
Q4ST_VERSION = 1
Q4ST_MODEL_SMART_TURN_V3 = 1

Q4ST_HEADER_BYTES = 128
Q4ST_TENSOR_ENTRY_BYTES = 128
Q4ST_DATA_ALIGN = 64
Q4ST_MAX_TENSORS = 256
Q4ST_MAX_META_BYTES = 4 * 1024 * 1024

Q4ST_FLAG_HAS_SHA256 = 1 << 0
Q4ST_FLAG_COMMERCIAL_OK = 1 << 1
Q4ST_FLAG_MULTILINGUAL_23 = 1 << 2
Q4ST_FLAG_DO_NORMALIZE = 1 << 3

Q4ST_QT_F32 = 0
Q4ST_QT_F16 = 1
Q4ST_QT_Q8_0_G32 = 2
Q4ST_QT_I8_PER_ROW = 3

QT_NAMES: Dict[int, str] = {
    Q4ST_QT_F32: "F32",
    Q4ST_QT_F16: "F16",
    Q4ST_QT_Q8_0_G32: "Q8_0_g32",
    Q4ST_QT_I8_PER_ROW: "I8_PER_ROW",
}

QT_BY_CLI: Dict[str, int] = {
    "f32": Q4ST_QT_F32,
    "f16": Q4ST_QT_F16,
    "q8_0": Q4ST_QT_Q8_0_G32,
    "i8_row": Q4ST_QT_I8_PER_ROW,
}

Q8_BLOCK_ELEMS = 32
Q8_BLOCK_BYTES = 34  # fp16 scale (2 B) + int8 qs[32] (32 B)

HEADER_STRUCT = struct.Struct("<4s9I5Q32s16s")
TENSOR_STRUCT = struct.Struct("<64s6I2Q24s")
assert HEADER_STRUCT.size == Q4ST_HEADER_BYTES
assert TENSOR_STRUCT.size == Q4ST_TENSOR_ENTRY_BYTES

# Verified upstream pipecat-ai/smart-turn-v3 architecture & license metadata
SMART_TURN_V3_META: Dict[str, Any] = {
    "model_type": "smart_turn_v3",
    "upstream_repo": "pipecat-ai/smart-turn-v3",
    "backbone": "openai/whisper-tiny (encoder-only)",
    "license": "BSD-2-Clause",
    "copyright": "Copyright (c) 2024-2025, Daily",
    "commercial_ok": True,
    "sample_rate": 16000,
    "n_mel_bins": 80,
    "n_fft": 400,
    "hop_length": 160,
    "max_audio_sec": 8,
    "max_mel_frames": 800,
    "max_source_pos": 400,
    "n_layers": 4,
    "d_model": 384,
    "n_heads": 6,
    "head_dim": 64,
    "ffn_dim": 1536,
    "pool_hidden": 256,
    "cls_h1": 256,
    "cls_h2": 64,
    "layer_norm_eps": 1e-5,
    "do_normalize": True,
    "languages_count": 23,
    "languages": [
        "ar", "bn", "da", "de", "en", "fi", "fr", "hi", "id", "it", "ja",
        "ko", "mr", "nl", "no", "pl", "pt", "ru", "es", "tr", "uk", "vi", "zh",
    ],
    "benchmark_v3_2_cpu_overall_acc_pct": 92.63,
    "benchmark_v3_2_cpu_overall_f1": 0.927,
    "benchmark_v3_2_cpu_arabic_f1": 0.903,
    "benchmark_v3_2_cpu_english_f1": 0.942,
}


def align_up(offset: int, alignment: int = Q4ST_DATA_ALIGN) -> int:
    return (offset + alignment - 1) & ~(alignment - 1)


def tensor_rows_and_k(shape: Sequence[int]) -> Tuple[int, int]:
    if not (1 <= len(shape) <= 4):
        raise ValueError(f"Q4ST supports 1..4 dims, got {shape}")
    for d in shape:
        if int(d) <= 0:
            raise ValueError(f"Invalid non-positive dim in shape {shape}")
    if len(shape) == 1:
        return 1, int(shape[0])
    rows = int(shape[0])
    k = 1
    for d in shape[1:]:
        k *= int(d)
    return rows, k


def row_byte_stride(qtype: int, k: int) -> int:
    if k <= 0:
        raise ValueError(f"Invalid inner dim k={k}")
    if qtype == Q4ST_QT_F32:
        return k * 4
    if qtype == Q4ST_QT_F16:
        return k * 2
    if qtype == Q4ST_QT_Q8_0_G32:
        return ((k + 31) // 32) * Q8_BLOCK_BYTES
    if qtype == Q4ST_QT_I8_PER_ROW:
        return 4 + ((k + 3) & ~3)
    raise ValueError(f"Unsupported qtype={qtype}")


def expected_tensor_bytes(qtype: int, shape: Sequence[int]) -> int:
    rows, k = tensor_rows_and_k(shape)
    return rows * row_byte_stride(qtype, k)


# =============================================================================
# 2. Row-Wise Quantizers & Dequantizers (Matching q4_eager_duplex.c Byte-Exact)
# =============================================================================

def quantize_i8_per_row(
    arr_f32: np.ndarray,
    *,
    prequant_i8: Optional[np.ndarray] = None,
    prequant_scales: Optional[np.ndarray] = None,
) -> bytes:
    """
    Encode tensor as `Q4ST_QT_I8_PER_ROW`:
      Each row `r in [0..rows)` = `[float32 scale (4 B)] + [int8 qs[K]] + [pad to 4 B]`.
    When `prequant_i8` and `prequant_scales` are provided (e.g. from ONNX static QDQ
    with zero_point == 0), preserves the exact quantized weights with 0 re-quant error!
    """
    rows, k = tensor_rows_and_k(arr_f32.shape)
    k_pad = (k + 3) & ~3
    stride = 4 + k_pad
    out = np.zeros((rows, stride), dtype=np.uint8)

    if prequant_i8 is not None and prequant_scales is not None:
        q = np.ascontiguousarray(prequant_i8, dtype=np.int8).reshape(rows, k)
        sc = np.ascontiguousarray(prequant_scales, dtype="<f4").reshape(rows)
        if not np.all(np.isfinite(sc)):
            raise ValueError("Non-finite prequantized scales")
        out[:, :4] = sc.view(np.uint8).reshape(rows, 4)
        out[:, 4 : 4 + k] = q.view(np.uint8)
        return out.tobytes()

    a = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(rows, k)
    if not np.all(np.isfinite(a)):
        raise ValueError("Refusing to quantize non-finite values")
    amax = np.max(np.abs(a), axis=1)
    scales = (amax / np.float32(127.0)).astype("<f4")
    inv_s = np.where(scales > 0.0, np.float32(1.0) / np.where(scales > 0.0, scales, np.float32(1.0)), np.float32(0.0))
    q = np.clip(np.rint(a * inv_s[:, None]), -127.0, 127.0).astype(np.int8)
    out[:, :4] = scales.view(np.uint8).reshape(rows, 4)
    out[:, 4 : 4 + k] = q.view(np.uint8)
    return out.tobytes()


def dequantize_i8_per_row(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    rows, k = tensor_rows_and_k(shape)
    k_pad = (k + 3) & ~3
    stride = 4 + k_pad
    exp = rows * stride
    if len(raw) < exp:
        raise ValueError(f"I8_PER_ROW buffer too short: {len(raw)} < {exp}")
    u8 = np.frombuffer(raw[:exp], dtype=np.uint8).reshape(rows, stride)
    scales = np.ascontiguousarray(u8[:, :4]).view("<f4")  # [rows, 1]
    qs = u8[:, 4 : 4 + k].view(np.int8).astype(np.float32)
    return np.ascontiguousarray(scales * qs, dtype=np.float32).reshape(tuple(shape))


def quantize_q8_0_rows(arr_f32: np.ndarray) -> bytes:
    rows, k = tensor_rows_and_k(arr_f32.shape)
    a = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(rows, k)
    nb = (k + 31) // 32
    k_pad = nb * 32
    if k_pad != k:
        padded = np.zeros((rows, k_pad), dtype=np.float32)
        padded[:, :k] = a
    else:
        padded = a
    blk = padded.reshape(rows * nb, 32)
    amax = np.max(np.abs(blk), axis=1, keepdims=True)
    d_clamped = np.minimum(amax / np.float32(127.0), np.float32(65504.0))
    d_f16 = np.ascontiguousarray(d_clamped[:, 0].astype("<f2"))
    d_eff = d_f16.astype(np.float32)[:, None]
    inv_d = np.where(d_eff > 0.0, np.float32(1.0) / np.where(d_eff > 0.0, d_eff, np.float32(1.0)), np.float32(0.0))
    qs = np.clip(np.rint(blk * inv_d), -127.0, 127.0).astype(np.int8)
    out = np.empty((rows * nb, Q8_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(rows * nb, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0_rows(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    rows, k = tensor_rows_and_k(shape)
    nb = (k + 31) // 32
    exp = rows * nb * Q8_BLOCK_BYTES
    if len(raw) < exp:
        raise ValueError(f"Q8_0 buffer too short: {len(raw)} < {exp}")
    u8 = np.frombuffer(raw[:exp], dtype=np.uint8).reshape(rows * nb, Q8_BLOCK_BYTES)
    d = np.ascontiguousarray(u8[:, :2]).view("<f2").astype(np.float32)
    qs = u8[:, 2:].view(np.int8).astype(np.float32)
    vals = (d * qs).reshape(rows, nb * 32)[:, :k]
    return np.ascontiguousarray(vals, dtype=np.float32).reshape(tuple(shape))


def encode_tensor(
    arr: np.ndarray,
    qtype: int,
    *,
    prequant_i8: Optional[np.ndarray] = None,
    prequant_scales: Optional[np.ndarray] = None,
) -> Tuple[bytes, float]:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("Refusing to pack non-finite tensor values into Q4ST")
    if qtype == Q4ST_QT_F32:
        return np.ascontiguousarray(a, dtype="<f4").tobytes(), float("inf")
    if qtype == Q4ST_QT_F16:
        f16 = np.ascontiguousarray(a, dtype="<f2")
        dq = f16.astype(np.float32)
        if not np.all(np.isfinite(dq)):
            raise ValueError("FP16 encoding overflowed")
        raw = f16.tobytes()
    elif qtype == Q4ST_QT_Q8_0_G32:
        raw = quantize_q8_0_rows(a)
        dq = dequantize_q8_0_rows(raw, a.shape)
    elif qtype == Q4ST_QT_I8_PER_ROW:
        raw = quantize_i8_per_row(a, prequant_i8=prequant_i8, prequant_scales=prequant_scales)
        dq = dequantize_i8_per_row(raw, a.shape)
    else:
        raise ValueError(f"Unsupported qtype={qtype}")

    sig = float(np.sum(a.astype(np.float64) ** 2))
    nse = float(np.sum((a.astype(np.float64) - dq.astype(np.float64)) ** 2))
    sqnr = 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30)) if nse > 0.0 else float("inf")
    return raw, sqnr


def decode_tensor(raw: bytes, qtype: int, shape: Sequence[int]) -> np.ndarray:
    if qtype == Q4ST_QT_F32:
        return np.frombuffer(raw, dtype="<f4").reshape(tuple(shape)).copy()
    if qtype == Q4ST_QT_F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(tuple(shape)).copy()
    if qtype == Q4ST_QT_Q8_0_G32:
        return dequantize_q8_0_rows(raw, shape)
    if qtype == Q4ST_QT_I8_PER_ROW:
        return dequantize_i8_per_row(raw, shape)
    raise ValueError(f"Unsupported qtype={qtype}")


# =============================================================================
# 3. Q4ST v1 Writer & Fail-Closed Verifier
# =============================================================================

@dataclass
class Q4StTensorSpec:
    name: str
    qtype: int
    shape: Tuple[int, ...]
    data_off: int
    byte_size: int


@dataclass
class Q4StHeader:
    version: int
    model_kind: int
    flags: int
    n_tensors: int
    sample_rate: int
    n_mel_bins: int
    n_fft: int
    hop_length: int
    max_audio_sec: int
    meta_json_off: int
    meta_json_len: int
    tensor_table_off: int
    sha256: bytes


def write_q4st(
    out_path: Path,
    *,
    sample_rate: int,
    n_mel_bins: int,
    n_fft: int,
    hop_length: int,
    max_audio_sec: int,
    tensors: Sequence[Tuple[str, np.ndarray, int, Optional[np.ndarray], Optional[np.ndarray]]],
    meta_dict: Mapping[str, Any],
    flags: int = (
        Q4ST_FLAG_HAS_SHA256
        | Q4ST_FLAG_COMMERCIAL_OK
        | Q4ST_FLAG_MULTILINGUAL_23
        | Q4ST_FLAG_DO_NORMALIZE
    ),
) -> Dict[str, Any]:
    """Atomically write a canonical `Q4ST` v1 file with 64-byte alignment & SHA-256."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    meta_raw = json.dumps(meta_dict, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(meta_raw) > Q4ST_MAX_META_BYTES:
        raise ValueError(f"meta_json exceeds {Q4ST_MAX_META_BYTES} B limit")
    n_tensors = len(tensors)
    if n_tensors == 0 or n_tensors > Q4ST_MAX_TENSORS:
        raise ValueError(f"Invalid tensor count {n_tensors} (must be 1..{Q4ST_MAX_TENSORS})")

    flags_eff = int(flags) | Q4ST_FLAG_HAS_SHA256
    seen: set[str] = set()
    for name, arr, qt, _, _ in tensors:
        nb = name.encode("utf-8")
        if len(nb) == 0 or len(nb) > 63:
            raise ValueError(f"Invalid tensor name {name!r}")
        if name in seen:
            raise ValueError(f"Duplicate tensor name {name!r}")
        seen.add(name)
        if not (1 <= arr.ndim <= 4):
            raise ValueError(f"Invalid ndim={arr.ndim} on {name!r}")
        if qt not in QT_NAMES:
            raise ValueError(f"Invalid qtype={qt} on {name!r}")

    cursor = Q4ST_HEADER_BYTES
    meta_off = cursor
    meta_len = len(meta_raw)
    cursor = align_up(cursor + meta_len, Q4ST_DATA_ALIGN)

    table_off = align_up(cursor, Q4ST_DATA_ALIGN)
    cursor = align_up(table_off + n_tensors * Q4ST_TENSOR_ENTRY_BYTES, Q4ST_DATA_ALIGN)

    entries_packed: List[bytes] = []
    payload_blobs: List[Tuple[int, bytes]] = []
    manifest_tensors: List[Dict[str, Any]] = []
    sqnr_by_qt: Dict[str, List[float]] = {}

    for name, arr, qt, pq_i8, pq_sc in tensors:
        blob, sqnr = encode_tensor(arr, qt, prequant_i8=pq_i8, prequant_scales=pq_sc)
        exp_b = expected_tensor_bytes(qt, arr.shape)
        if len(blob) != exp_b:
            raise RuntimeError(f"Encoded byte_size mismatch for {name!r}: {len(blob)} != {exp_b}")
        data_off = align_up(cursor, Q4ST_DATA_ALIGN)
        cursor = align_up(data_off + len(blob), Q4ST_DATA_ALIGN)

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
            "shape": [int(x) for x in arr.shape],
            "data_off": int(data_off),
            "byte_size": int(len(blob)),
            "sqnr_db": round(sqnr, 3) if math.isfinite(sqnr) else None,
        })

    total_size = cursor
    h = hashlib.sha256()

    with tmp_path.open("wb") as f:
        f.write(b"\x00" * Q4ST_HEADER_BYTES)
        pos = Q4ST_HEADER_BYTES

        def _pad_to(target: int) -> None:
            nonlocal pos
            if target < pos:
                raise RuntimeError("Non-monotonic write offset")
            if target > pos:
                z = b"\x00" * (target - pos)
                f.write(z)
                h.update(z)
                pos = target

        _pad_to(meta_off)
        f.write(meta_raw)
        h.update(meta_raw)
        pos += len(meta_raw)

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
            Q4ST_MAGIC,
            Q4ST_VERSION,
            Q4ST_MODEL_SMART_TURN_V3,
            int(flags_eff),
            int(n_tensors),
            int(sample_rate),
            int(n_mel_bins),
            int(n_fft),
            int(hop_length),
            int(max_audio_sec),
            int(meta_off),
            int(meta_len),
            0,  # reserved_u64_0
            0,  # reserved_u64_1
            int(table_off),
            sha_digest,
            b"\x00" * 16,
        )
        f.seek(0)
        f.write(hdr_bytes)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp_path, out_path)
    return {
        "schema": "harmony_q4st_v1_manifest",
        "path": str(out_path.name),
        "total_bytes": int(total_size),
        "total_mib": round(total_size / (1024.0 ** 2), 3),
        "n_tensors": int(n_tensors),
        "sample_rate": int(sample_rate),
        "n_mel_bins": int(n_mel_bins),
        "n_fft": int(n_fft),
        "hop_length": int(hop_length),
        "max_audio_sec": int(max_audio_sec),
        "payload_sha256": sha_digest.hex(),
        "sqnr_summary": {
            k: {
                "count": len(v),
                "min_db": round(min(v), 3),
                "mean_db": round(sum(v) / len(v), 3),
            }
            for k, v in sorted(sqnr_by_qt.items())
        },
        "tensors": manifest_tensors,
    }


def read_and_verify_q4st(
    path: Path,
    *,
    verify_sha256: bool = True,
) -> Tuple[Q4StHeader, Dict[str, Any], Dict[str, Q4StTensorSpec]]:
    raw = Path(path).read_bytes()
    if len(raw) < Q4ST_HEADER_BYTES:
        raise ValueError(f"Q4ST file too small: {len(raw)} B")
    unp = HEADER_STRUCT.unpack_from(raw, 0)
    if unp[0] != Q4ST_MAGIC:
        raise ValueError(f"Bad Q4ST magic: {unp[0]!r}")
    hdr = Q4StHeader(
        version=unp[1],
        model_kind=unp[2],
        flags=unp[3],
        n_tensors=unp[4],
        sample_rate=unp[5],
        n_mel_bins=unp[6],
        n_fft=unp[7],
        hop_length=unp[8],
        max_audio_sec=unp[9],
        meta_json_off=unp[10],
        meta_json_len=unp[11],
        tensor_table_off=unp[14],
        sha256=unp[15],
    )
    if hdr.version != Q4ST_VERSION:
        raise ValueError(f"Unsupported Q4ST version {hdr.version}")
    if hdr.model_kind != Q4ST_MODEL_SMART_TURN_V3:
        raise ValueError(f"Unknown Q4ST model_kind {hdr.model_kind}")
    if unp[12] != 0 or unp[13] != 0 or unp[16] != b"\x00" * 16:
        raise ValueError("Non-zero reserved header fields")
    if hdr.n_tensors == 0 or hdr.n_tensors > Q4ST_MAX_TENSORS:
        raise ValueError(f"Invalid n_tensors={hdr.n_tensors}")

    if verify_sha256:
        if (hdr.flags & Q4ST_FLAG_HAS_SHA256) == 0 or hdr.sha256 == b"\x00" * 32:
            raise ValueError("Missing mandatory Q4ST SHA-256")
        got = hashlib.sha256(raw[Q4ST_HEADER_BYTES:]).digest()
        if got != hdr.sha256:
            raise ValueError("Q4ST SHA-256 payload mismatch")

    if hdr.meta_json_len == 0 or hdr.meta_json_len > Q4ST_MAX_META_BYTES:
        raise ValueError("Missing or oversized meta_json")
    if hdr.meta_json_off < Q4ST_HEADER_BYTES or hdr.meta_json_off + hdr.meta_json_len > len(raw):
        raise ValueError("meta_json out of bounds")
    meta = json.loads(raw[hdr.meta_json_off : hdr.meta_json_off + hdr.meta_json_len].decode("utf-8"))

    tbl_end = hdr.tensor_table_off + hdr.n_tensors * Q4ST_TENSOR_ENTRY_BYTES
    if hdr.meta_json_off + hdr.meta_json_len > hdr.tensor_table_off:
        raise ValueError("meta_json overlaps tensor_table")
    if hdr.tensor_table_off < Q4ST_HEADER_BYTES or hdr.tensor_table_off % Q4ST_DATA_ALIGN != 0 or tbl_end > len(raw):
        raise ValueError("tensor table out of bounds or misaligned")

    specs: Dict[str, Q4StTensorSpec] = {}
    for i in range(hdr.n_tensors):
        ent = TENSOR_STRUCT.unpack_from(raw, hdr.tensor_table_off + i * Q4ST_TENSOR_ENTRY_BYTES)
        if ent[9] != b"\x00" * 24:
            raise ValueError(f"Non-zero reserved bytes in tensor entry {i}")
        raw_name = ent[0]
        nul_pos = raw_name.find(b"\x00")
        if nul_pos <= 0 or any(b != 0 for b in raw_name[nul_pos:]):
            raise ValueError(f"Invalid or non-zero-padded tensor name in entry {i}")
        name = raw_name[:nul_pos].decode("utf-8")
        qt, n_dims = int(ent[1]), int(ent[2])
        if not name or name in specs:
            raise ValueError(f"Invalid or duplicate tensor name {name!r}")
        if not (1 <= n_dims <= 4):
            raise ValueError(f"Invalid n_dims={n_dims} for {name!r}")
        if any(int(ent[3 + j]) != 0 for j in range(n_dims, 4)):
            raise ValueError(f"Non-zero unused dims for {name!r}")
        dims = tuple(int(ent[3 + j]) for j in range(n_dims))
        data_off, byte_size = int(ent[7]), int(ent[8])
        if data_off < tbl_end or data_off % Q4ST_DATA_ALIGN != 0:
            raise ValueError(f"Tensor {name!r} data_off={data_off} invalid or misaligned")
        exp_b = expected_tensor_bytes(qt, dims)
        if byte_size != exp_b or data_off + byte_size > len(raw):
            raise ValueError(f"Tensor {name!r} byte_size/bounds mismatch ({byte_size} vs {exp_b})")
        specs[name] = Q4StTensorSpec(name=name, qtype=qt, shape=dims, data_off=data_off, byte_size=byte_size)

    # Reject any overlapping tensor payload byte ranges [data_off, data_off + byte_size)
    spans = sorted(
        ((sp.data_off, sp.data_off + sp.byte_size, sp.name) for sp in specs.values()),
        key=lambda item: (item[0], item[1]),
    )
    for idx in range(1, len(spans)):
        prev_start, prev_end, prev_name = spans[idx - 1]
        cur_start, cur_end, cur_name = spans[idx]
        if prev_end > cur_start:
            raise ValueError(
                f"Overlapping tensor payload spans: {prev_name!r} [{prev_start}, {prev_end}) "
                f"vs {cur_name!r} [{cur_start}, {cur_end})"
            )
    return hdr, meta, specs


def load_q4st_tensors(path: Path) -> Tuple[Q4StHeader, Dict[str, Any], Dict[str, np.ndarray]]:
    hdr, meta, specs = read_and_verify_q4st(path, verify_sha256=True)
    raw = Path(path).read_bytes()
    out: Dict[str, np.ndarray] = {}
    for name, sp in specs.items():
        out[name] = decode_tensor(raw[sp.data_off : sp.data_off + sp.byte_size], sp.qtype, sp.shape)
    return hdr, meta, out


# =============================================================================
# 4. Zero-Dependency Pure-Python ONNX Protobuf Wire Parser (Smart Turn v3)
# =============================================================================

_ONNX_DTYPE_MAP = {
    1: np.float32,
    2: np.uint8,
    3: np.int8,
    4: np.uint16,
    5: np.int16,
    6: np.int32,
    7: np.int64,
    10: np.float16,
    11: np.float64,
}


def _pb_read_varint(buf: bytes, idx: int) -> Tuple[int, int]:
    shift = 0
    val = 0
    end = len(buf)
    while True:
        if idx >= end or shift > 63:
            raise ValueError("Truncated or malformed protobuf varint")
        b = buf[idx]
        idx += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, idx
        shift += 7


def _pb_iter_fields(buf: bytes) -> Iterator[Tuple[int, int, Any]]:
    idx = 0
    end = len(buf)
    while idx < end:
        tag, idx = _pb_read_varint(buf, idx)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, idx = _pb_read_varint(buf, idx)
            yield fn, wt, v
        elif wt == 1:
            if idx + 8 > end:
                raise ValueError("Truncated protobuf 64-bit field")
            yield fn, wt, buf[idx : idx + 8]
            idx += 8
        elif wt == 2:
            ln, idx = _pb_read_varint(buf, idx)
            if idx + ln > end:
                raise ValueError("Truncated protobuf length-delimited field")
            yield fn, wt, buf[idx : idx + ln]
            idx += ln
        elif wt == 5:
            if idx + 4 > end:
                raise ValueError("Truncated protobuf 32-bit field")
            yield fn, wt, buf[idx : idx + 4]
            idx += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")


def _parse_onnx_tensor_proto(buf: bytes) -> Tuple[str, np.ndarray]:
    dims: List[int] = []
    dt = 0
    tname = ""
    raw = b""
    fdata: List[float] = []
    idata: List[int] = []
    i64data: List[int] = []
    for fn, wt, v in _pb_iter_fields(buf):
        if fn == 1:
            if wt == 0:
                dims.append(v)
            elif wt == 2:
                j = 0
                while j < len(v):
                    dv, j = _pb_read_varint(v, j)
                    dims.append(dv)
        elif fn == 2:
            dt = int(v)
        elif fn == 4:
            if wt == 2:
                fdata.extend(struct.unpack(f"<{len(v) // 4}f", v))
            else:
                fdata.append(struct.unpack("<f", v)[0])
        elif fn == 5:
            if wt == 2:
                j = 0
                while j < len(v):
                    dv, j = _pb_read_varint(v, j)
                    if dv >= (1 << 31):
                        dv -= 1 << 32
                    idata.append(dv)
            else:
                dv = int(v)
                if dv >= (1 << 31):
                    dv -= 1 << 32
                idata.append(dv)
        elif fn == 7:
            if wt == 2:
                j = 0
                while j < len(v):
                    dv, j = _pb_read_varint(v, j)
                    if dv >= (1 << 63):
                        dv -= 1 << 64
                    i64data.append(dv)
            else:
                dv = int(v)
                if dv >= (1 << 63):
                    dv -= 1 << 64
                i64data.append(dv)
        elif fn == 8:
            tname = v.decode("utf-8", errors="replace")
        elif fn == 9:
            raw = v

    if dt not in _ONNX_DTYPE_MAP:
        return tname, np.zeros(tuple(dims) if dims else (1,), dtype=np.float32)
    np_dt = _ONNX_DTYPE_MAP[dt]
    if raw:
        arr = np.frombuffer(raw, dtype=np_dt).copy()
    elif fdata:
        arr = np.array(fdata, dtype=np_dt)
    elif idata:
        arr = np.array(idata, dtype=np_dt)
    elif i64data:
        arr = np.array(i64data, dtype=np_dt)
    else:
        n_el = int(np.prod(dims)) if dims else 1
        arr = np.zeros(n_el, dtype=np_dt)
    return tname, arr.reshape(dims) if dims else arr


@dataclass
class OnnxNode:
    op_type: str
    name: str
    inputs: List[str]
    outputs: List[str]


def parse_onnx_graph(onnx_path: Path) -> Tuple[List[OnnxNode], Dict[str, np.ndarray], Dict[str, Any]]:
    data = Path(onnx_path).read_bytes()
    graph_bytes = None
    info: Dict[str, Any] = {"file_bytes": len(data)}
    for fn, _, v in _pb_iter_fields(data):
        if fn == 1:
            info["ir_version"] = int(v)
        elif fn == 2:
            info["producer_name"] = v.decode("utf-8", errors="replace")
        elif fn == 3:
            info["producer_version"] = v.decode("utf-8", errors="replace")
        elif fn == 7:
            graph_bytes = v
    if graph_bytes is None:
        raise ValueError(f"ONNX file missing GraphProto: {onnx_path}")

    nodes: List[OnnxNode] = []
    inits: Dict[str, np.ndarray] = {}
    inputs: List[str] = []
    outputs: List[str] = []
    for fn, _, v in _pb_iter_fields(graph_bytes):
        if fn == 1:
            op = ""
            name = ""
            ins: List[str] = []
            outs: List[str] = []
            for nfn, _, nv in _pb_iter_fields(v):
                if nfn == 1:
                    ins.append(nv.decode("utf-8", errors="replace"))
                elif nfn == 2:
                    outs.append(nv.decode("utf-8", errors="replace"))
                elif nfn == 3:
                    name = nv.decode("utf-8", errors="replace")
                elif nfn == 4:
                    op = nv.decode("utf-8", errors="replace")
            nodes.append(OnnxNode(op_type=op, name=name, inputs=ins, outputs=outs))
        elif fn == 5:
            tname, arr = _parse_onnx_tensor_proto(v)
            inits[tname] = arr
        elif fn == 11:
            for vfn, _, vv in _pb_iter_fields(v):
                if vfn == 1:
                    inputs.append(vv.decode("utf-8", errors="replace"))
        elif fn == 12:
            for vfn, _, vv in _pb_iter_fields(v):
                if vfn == 1:
                    outputs.append(vv.decode("utf-8", errors="replace"))
    info["inputs"] = inputs
    info["outputs"] = outputs
    info["n_nodes"] = len(nodes)
    info["n_initializers"] = len(inits)
    return nodes, inits, info


def _resolve_onnx_tensor(
    tensor_name: str,
    inits: Mapping[str, np.ndarray],
    dq_map: Mapping[str, List[str]],
    *,
    transpose_2d: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Resolve an ONNX initializer or `DequantizeLinear(x, scale, zp)` output to:
      `(f32_array, optional_symmetric_i8_array, optional_per_row_f32_scales)`.
    If `transpose_2d` is True, transposes 2D `[in_dim, out_dim]` -> `[out_dim, in_dim]`.
    """
    if tensor_name in inits:
        arr = np.asarray(inits[tensor_name], dtype=np.float32)
        if transpose_2d and arr.ndim == 2:
            arr = np.ascontiguousarray(arr.T)
        return arr, None, None

    if tensor_name not in dq_map:
        raise KeyError(f"ONNX tensor {tensor_name!r} not found in initializers or DequantizeLinear map")

    dq_ins = dq_map[tensor_name]
    x_raw = inits[dq_ins[0]]
    scale = np.asarray(inits[dq_ins[1]], dtype=np.float32)
    zp = np.asarray(inits[dq_ins[2]], dtype=np.float32) if len(dq_ins) >= 3 and dq_ins[2] in inits else np.float32(0.0)

    # Determine broadcasting axis for per-channel scale
    if scale.ndim == 1 and x_raw.ndim >= 2:
        if x_raw.ndim == 3 and scale.shape[0] == x_raw.shape[0]:
            s_b = scale.reshape(-1, 1, 1)
            z_b = zp.reshape(-1, 1, 1) if np.ndim(zp) == 1 else zp
        elif x_raw.ndim == 2 and scale.shape[0] == x_raw.shape[1] and transpose_2d:
            s_b = scale.reshape(1, -1)
            z_b = zp.reshape(1, -1) if np.ndim(zp) == 1 else zp
        elif x_raw.ndim == 2 and scale.shape[0] == x_raw.shape[0]:
            s_b = scale.reshape(-1, 1)
            z_b = zp.reshape(-1, 1) if np.ndim(zp) == 1 else zp
        else:
            s_b = scale
            z_b = zp
    else:
        s_b = scale
        z_b = zp

    f32 = (x_raw.astype(np.float32) - z_b) * s_b
    pq_i8: Optional[np.ndarray] = None
    pq_sc: Optional[np.ndarray] = None

    if x_raw.dtype == np.int8 and np.all(zp == 0):
        q = np.ascontiguousarray(x_raw.T) if (transpose_2d and x_raw.ndim == 2) else np.ascontiguousarray(x_raw)
        rows = int(q.shape[0])
        if scale.ndim == 0 or scale.size == 1:
            pq_sc = np.full(rows, float(scale.reshape(-1)[0]), dtype=np.float32)
            pq_i8 = q
        elif scale.ndim == 1 and scale.shape[0] == rows:
            pq_sc = np.ascontiguousarray(scale, dtype=np.float32)
            pq_i8 = q

    if transpose_2d and f32.ndim == 2:
        f32 = np.ascontiguousarray(f32.T)
    return np.ascontiguousarray(f32, dtype=np.float32), pq_i8, pq_sc


def extract_smart_turn_v3_from_onnx(
    onnx_path: Path,
    *,
    weight_qtype: int = Q4ST_QT_I8_PER_ROW,
    pos_qtype: int = Q4ST_QT_F16,
) -> Tuple[Dict[str, Any], List[Tuple[str, np.ndarray, int, Optional[np.ndarray], Optional[np.ndarray]]], Dict[str, Any]]:
    """
    Extract all 79 canonical Smart Turn v3 tensors from a real `pipecat-ai/smart-turn-v3`
    ONNX checkpoint (`smart-turn-v3.2-cpu.onnx` INT8 QDQ or `smart-turn-v3.2-gpu.onnx` FP32).
    """
    nodes, inits, graph_info = parse_onnx_graph(onnx_path)
    dq_map: Dict[str, List[str]] = {}
    for nd in nodes:
        if nd.op_type == "DequantizeLinear" and nd.outputs:
            dq_map[nd.outputs[0]] = nd.inputs

    # Build direct bias-consumer lookup: maps a MatMul output (or its DQ wrapper) -> bias init name
    # Pattern: MatMul -> out -> (optional Q->DQ) -> Add(x, bias_init)
    q_to_src: Dict[str, str] = {}
    for nd in nodes:
        if nd.op_type in ("QuantizeLinear", "DequantizeLinear") and nd.inputs and nd.outputs:
            q_to_src[nd.outputs[0]] = nd.inputs[0]

    def _trace_back(name: str) -> str:
        seen_t = set()
        cur = name
        while cur in q_to_src and cur not in seen_t:
            seen_t.add(cur)
            cur = q_to_src[cur]
        return cur

    add_bias_by_src: Dict[str, str] = {}
    for nd in nodes:
        if nd.op_type == "Add" and len(nd.inputs) == 2:
            a, b = nd.inputs
            if b in inits and "bias" in b:
                add_bias_by_src[_trace_back(a)] = b
            elif a in inits and "bias" in a:
                add_bias_by_src[_trace_back(b)] = a

    # Locate Conv1 / Conv2
    conv_nodes = [nd for nd in nodes if nd.op_type == "Conv"]
    if len(conv_nodes) != 2:
        raise ValueError(f"Expected 2 Whisper Conv1d nodes, found {len(conv_nodes)}")

    conv1_w, conv1_i8, conv1_sc = _resolve_onnx_tensor(conv_nodes[0].inputs[1], inits, dq_map)
    conv1_b, _, _ = _resolve_onnx_tensor(conv_nodes[0].inputs[2], inits, dq_map)
    conv2_w, conv2_i8, conv2_sc = _resolve_onnx_tensor(conv_nodes[1].inputs[1], inits, dq_map)
    conv2_b, _, _ = _resolve_onnx_tensor(conv_nodes[1].inputs[2], inits, dq_map)

    d_model = int(conv1_w.shape[0])
    n_mels = int(conv1_w.shape[1])

    # Locate embed_positions
    pos_key = next((k for k in inits if k.endswith("encoder.embed_positions.weight")), None)
    if pos_key is None:
        raise ValueError("Missing encoder.embed_positions.weight initializer")
    pos_embed = np.asarray(inits[pos_key], dtype=np.float32)
    max_source_pos = int(pos_embed.shape[0])

    # Discover encoder layer count from LayerNorm initializers
    ln_pat = re.compile(r"encoder\.layers\.(\d+)\.self_attn_layer_norm\.weight$")
    layer_ids = sorted({int(m.group(1)) for k in inits for m in [ln_pat.search(k)] if m})
    if not layer_ids or layer_ids != list(range(len(layer_ids))):
        raise ValueError(f"Invalid encoder layer indices: {layer_ids}")
    n_layers = len(layer_ids)

    def _find_init_suffix(suffix: str) -> np.ndarray:
        k = next((name for name in inits if name.endswith(suffix)), None)
        if k is None:
            raise KeyError(f"Missing initializer ending with {suffix!r}")
        return np.asarray(inits[k], dtype=np.float32)

    # Collect all weight-bearing MatMul nodes (where input[1] resolves to an initializer)
    mm_by_bias_suffix: Dict[str, Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = {}
    k_proj_candidates: List[Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = []

    for nd in nodes:
        if nd.op_type != "MatMul" or len(nd.inputs) < 2:
            continue
        w_name = nd.inputs[1]
        is_weight = (w_name in inits) or (w_name in dq_map and dq_map[w_name][0] in inits)
        if not is_weight:
            continue
        w_f32, w_i8, w_sc = _resolve_onnx_tensor(w_name, inits, dq_map, transpose_2d=True)
        bias_init = add_bias_by_src.get(nd.outputs[0])
        if bias_init is not None:
            mm_by_bias_suffix[bias_init] = (w_f32, w_i8, w_sc)
        elif w_f32.shape == (d_model, d_model):
            # Whisper k_proj uniquely has NO bias!
            k_proj_candidates.append((w_f32, w_i8, w_sc))

    if len(k_proj_candidates) != n_layers:
        raise ValueError(f"Expected {n_layers} bias-free k_proj MatMuls, found {len(k_proj_candidates)}")

    def _pop_mm_by_bias(suffix: str) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        k = next((bk for bk in mm_by_bias_suffix if bk.endswith(suffix)), None)
        if k is None:
            raise KeyError(f"Missing MatMul feeding bias {suffix!r}")
        return mm_by_bias_suffix[k]

    # Collect 3 classifier Gemm nodes in topological order
    gemm_nodes = [nd for nd in nodes if nd.op_type == "Gemm"]
    if len(gemm_nodes) != 3:
        raise ValueError(f"Expected 3 classifier Gemm nodes, found {len(gemm_nodes)}")

    cls0_w, cls0_i8, cls0_sc = _resolve_onnx_tensor(gemm_nodes[0].inputs[1], inits, dq_map, transpose_2d=False)
    cls0_b, _, _ = _resolve_onnx_tensor(gemm_nodes[0].inputs[2], inits, dq_map)
    cls4_w, cls4_i8, cls4_sc = _resolve_onnx_tensor(gemm_nodes[1].inputs[1], inits, dq_map, transpose_2d=False)
    cls4_b, _, _ = _resolve_onnx_tensor(gemm_nodes[1].inputs[2], inits, dq_map)
    cls6_w, cls6_i8, cls6_sc = _resolve_onnx_tensor(gemm_nodes[2].inputs[1], inits, dq_map, transpose_2d=False)
    cls6_b, _, _ = _resolve_onnx_tensor(gemm_nodes[2].inputs[2], inits, dq_map)

    pool0_w, pool0_i8, pool0_sc = _pop_mm_by_bias("pool_attention.0.bias")
    pool0_b = _find_init_suffix("pool_attention.0.bias")
    pool2_w, pool2_i8, pool2_sc = _pop_mm_by_bias("pool_attention.2.bias")
    pool2_b = _find_init_suffix("pool_attention.2.bias")

    ffn_dim = int(_find_init_suffix("encoder.layers.0.fc1.bias").shape[0])
    pool_hidden = int(pool0_b.shape[0])
    cls_h1 = int(cls0_b.shape[0])
    cls_h2 = int(cls4_b.shape[0])
    n_heads = 6 if d_model == 384 else max(1, d_model // 64)

    packed: List[Tuple[str, np.ndarray, int, Optional[np.ndarray], Optional[np.ndarray]]] = [
        ("enc.conv1.w", conv1_w, weight_qtype, conv1_i8, conv1_sc),
        ("enc.conv1.b", conv1_b, Q4ST_QT_F32, None, None),
        ("enc.conv2.w", conv2_w, weight_qtype, conv2_i8, conv2_sc),
        ("enc.conv2.b", conv2_b, Q4ST_QT_F32, None, None),
        ("enc.pos_embed", pos_embed, pos_qtype, None, None),
    ]

    for li in range(n_layers):
        p = f"enc.L{li}"
        qw, qi, qs = _pop_mm_by_bias(f"encoder.layers.{li}.self_attn.q_proj.bias")
        kw, ki, ks = k_proj_candidates[li]
        vw, vi, vs = _pop_mm_by_bias(f"encoder.layers.{li}.self_attn.v_proj.bias")
        ow, oi, os_ = _pop_mm_by_bias(f"encoder.layers.{li}.self_attn.out_proj.bias")
        f1w, f1i, f1s = _pop_mm_by_bias(f"encoder.layers.{li}.fc1.bias")
        f2w, f2i, f2s = _pop_mm_by_bias(f"encoder.layers.{li}.fc2.bias")

        packed.extend([
            (f"{p}.sa_ln.w", _find_init_suffix(f"encoder.layers.{li}.self_attn_layer_norm.weight"), Q4ST_QT_F32, None, None),
            (f"{p}.sa_ln.b", _find_init_suffix(f"encoder.layers.{li}.self_attn_layer_norm.bias"), Q4ST_QT_F32, None, None),
            (f"{p}.q.w", qw, weight_qtype, qi, qs),
            (f"{p}.q.b", _find_init_suffix(f"encoder.layers.{li}.self_attn.q_proj.bias"), Q4ST_QT_F32, None, None),
            (f"{p}.k.w", kw, weight_qtype, ki, ks),
            (f"{p}.v.w", vw, weight_qtype, vi, vs),
            (f"{p}.v.b", _find_init_suffix(f"encoder.layers.{li}.self_attn.v_proj.bias"), Q4ST_QT_F32, None, None),
            (f"{p}.o.w", ow, weight_qtype, oi, os_),
            (f"{p}.o.b", _find_init_suffix(f"encoder.layers.{li}.self_attn.out_proj.bias"), Q4ST_QT_F32, None, None),
            (f"{p}.ff_ln.w", _find_init_suffix(f"encoder.layers.{li}.final_layer_norm.weight"), Q4ST_QT_F32, None, None),
            (f"{p}.ff_ln.b", _find_init_suffix(f"encoder.layers.{li}.final_layer_norm.bias"), Q4ST_QT_F32, None, None),
            (f"{p}.fc1.w", f1w, weight_qtype, f1i, f1s),
            (f"{p}.fc1.b", _find_init_suffix(f"encoder.layers.{li}.fc1.bias"), Q4ST_QT_F32, None, None),
            (f"{p}.fc2.w", f2w, weight_qtype, f2i, f2s),
            (f"{p}.fc2.b", _find_init_suffix(f"encoder.layers.{li}.fc2.bias"), Q4ST_QT_F32, None, None),
        ])

    packed.extend([
        ("enc.ln.w", _find_init_suffix("encoder.layer_norm.weight"), Q4ST_QT_F32, None, None),
        ("enc.ln.b", _find_init_suffix("encoder.layer_norm.bias"), Q4ST_QT_F32, None, None),
        ("pool.fc1.w", pool0_w, weight_qtype, pool0_i8, pool0_sc),
        ("pool.fc1.b", pool0_b, Q4ST_QT_F32, None, None),
        ("pool.fc2.w", pool2_w, weight_qtype, pool2_i8, pool2_sc),
        ("pool.fc2.b", pool2_b, Q4ST_QT_F32, None, None),
        ("cls.fc1.w", cls0_w, weight_qtype, cls0_i8, cls0_sc),
        ("cls.fc1.b", cls0_b, Q4ST_QT_F32, None, None),
        ("cls.ln.w", _find_init_suffix("classifier.1.weight"), Q4ST_QT_F32, None, None),
        ("cls.ln.b", _find_init_suffix("classifier.1.bias"), Q4ST_QT_F32, None, None),
        ("cls.fc2.w", cls4_w, weight_qtype, cls4_i8, cls4_sc),
        ("cls.fc2.b", cls4_b, Q4ST_QT_F32, None, None),
        ("cls.fc3.w", cls6_w, weight_qtype, cls6_i8, cls6_sc),
        ("cls.fc3.b", cls6_b, Q4ST_QT_F32, None, None),
    ])

    meta = dict(SMART_TURN_V3_META)
    meta.update({
        "n_mel_bins": n_mels,
        "max_source_pos": max_source_pos,
        "max_mel_frames": max_source_pos * 2,
        "max_audio_sec": max(1, (max_source_pos * 2 * 160) // 16000),
        "n_layers": n_layers,
        "d_model": d_model,
        "n_heads": n_heads,
        "head_dim": d_model // n_heads,
        "ffn_dim": ffn_dim,
        "pool_hidden": pool_hidden,
        "cls_h1": cls_h1,
        "cls_h2": cls_h2,
        "weight_qtype": QT_NAMES[weight_qtype],
        "source_onnx_name": Path(onnx_path).name,
        "source_onnx_bytes": int(graph_info["file_bytes"]),
        "total_params": int(sum(int(t[1].size) for t in packed)),
    })
    return meta, packed, graph_info


# =============================================================================
# 5. Pure-NumPy Reference Whisper 80-Mel & Smart Turn v3 Forward Pass
# =============================================================================

def _hz_to_mel_slaney(hz: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(
        hz >= min_log_hz,
        min_log_mel + np.log(np.maximum(hz, 1e-12) / min_log_hz) / logstep,
        hz / f_sp,
    )


def _mel_to_hz_slaney(mel: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(
        mel >= min_log_mel,
        min_log_hz * np.exp(logstep * (mel - min_log_mel)),
        mel * f_sp,
    )


def compute_whisper_log_mel(
    audio_16k: np.ndarray,
    *,
    sample_rate: int = 16000,
    n_mels: int = 80,
    n_fft: int = 400,
    hop_length: int = 160,
    max_audio_sec: int = 8,
    do_normalize: bool = True,
) -> np.ndarray:
    """
    Bit-faithful NumPy implementation of `pipecat-ai/smart-turn`'s `WhisperFeatureExtractor`:
      1. Truncate to last `max_audio_sec` or left-pad with zeros to `max_audio_sec * sample_rate`.
      2. Optional zero-mean unit-variance waveform norm (`do_normalize=True`).
      3. Periodic Hann window, center reflect padding (`n_fft // 2`), RFFT power spectrum,
         Slaney mel filterbank, `log10(max(x, 1e-10))`, clamp `>= max - 8.0`, `(x + 4) / 4`.
    Returns shape `[n_mels, max_frames]` where `max_frames = max_audio_sec * sample_rate // hop_length`.
    """
    max_samples = max_audio_sec * sample_rate
    x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if x.size > max_samples:
        x = x[-max_samples:].copy()
    elif x.size < max_samples:
        x = np.pad(x, (max_samples - x.size, 0), mode="constant", constant_values=0.0)
    else:
        x = x.copy()

    if do_normalize:
        mean = float(np.mean(x, dtype=np.float64))
        var = float(np.var(x, dtype=np.float64))
        x = ((x.astype(np.float64) - mean) / math.sqrt(var + 1e-7)).astype(np.float32)

    pad = n_fft // 2
    xp = np.pad(x.astype(np.float64), (pad, pad), mode="reflect")
    win = 0.5 * (1.0 - np.cos(2.0 * math.pi * np.arange(n_fft, dtype=np.float64) / float(n_fft)))
    n_frames = 1 + (len(xp) - n_fft) // hop_length
    if n_frames > 1:
        n_frames -= 1

    n_bins = n_fft // 2 + 1
    mels = np.linspace(
        float(_hz_to_mel_slaney(np.array([0.0]))[0]),
        float(_hz_to_mel_slaney(np.array([0.5 * sample_rate]))[0]),
        n_mels + 2,
    )
    pts = _mel_to_hz_slaney(mels)
    freqs = np.linspace(0.0, 0.5 * sample_rate, n_bins)
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        fl, fc, fr = pts[m], pts[m + 1], pts[m + 2]
        enorm = 2.0 / (fr - fl)
        up = (freqs - fl) / max(fc - fl, 1e-12)
        dn = (fr - freqs) / max(fr - fc, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(up, dn)) * enorm

    frames = np.lib.stride_tricks.as_strided(
        xp,
        shape=(n_frames, n_fft),
        strides=(xp.strides[0] * hop_length, xp.strides[0]),
    )
    spec = np.fft.rfft(frames * win[None, :], axis=1)
    pwr = spec.real ** 2 + spec.imag ** 2
    mel_spec = fb @ pwr.T
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, float(np.max(log_spec)) - 8.0)
    log_spec = (log_spec + 4.0) * 0.25
    return log_spec.astype(np.float32)


def _gelu_exact(x: np.ndarray) -> np.ndarray:
    v_erf = np.vectorize(math.erf, otypes=[np.float64])
    xf = x.astype(np.float64)
    return (0.5 * xf * (1.0 + v_erf(xf * (1.0 / math.sqrt(2.0))))).astype(np.float32)


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    xf = x.astype(np.float64)
    mean = np.mean(xf, axis=-1, keepdims=True)
    var = np.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    y = (xf - mean) / np.sqrt(var + eps)
    return (y * w.astype(np.float64) + b.astype(np.float64)).astype(np.float32)


def _conv1d_pad1(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int) -> np.ndarray:
    # x: [C_in, T], w: [C_out, C_in, 3], b: [C_out]
    c_in, t_in = x.shape
    c_out = w.shape[0]
    t_out = (t_in + 2 - 3) // stride + 1
    xp = np.pad(x, ((0, 0), (1, 1)), mode="constant")
    cols = np.empty((t_out, c_in * 3), dtype=np.float32)
    for t in range(t_out):
        s = t * stride
        cols[t] = xp[:, s : s + 3].reshape(-1)
    wf = w.reshape(c_out, c_in * 3)
    y = cols @ wf.T + b[None, :]
    return y.T.astype(np.float32)


def run_smart_turn_v3_numpy(
    mel: np.ndarray,
    tensors: Mapping[str, np.ndarray],
    meta: Mapping[str, Any],
) -> float:
    """Reference forward pass matching `SmartTurnV3Model` + `q4_eager_duplex.c`."""
    n_layers = int(meta["n_layers"])
    d_model = int(meta["d_model"])
    n_heads = int(meta["n_heads"])
    head_dim = d_model // n_heads
    eps = float(meta.get("layer_norm_eps", 1e-5))

    x = _gelu_exact(_conv1d_pad1(mel, tensors["enc.conv1.w"], tensors["enc.conv1.b"], stride=1))
    x = _gelu_exact(_conv1d_pad1(x, tensors["enc.conv2.w"], tensors["enc.conv2.b"], stride=2))
    # [d_model, T] -> [T, d_model]
    h = x.T + tensors["enc.pos_embed"][: x.shape[1], :]

    scale = 1.0 / math.sqrt(float(head_dim))
    for li in range(n_layers):
        p = f"enc.L{li}"
        res = h
        hn = _layer_norm(h, tensors[f"{p}.sa_ln.w"], tensors[f"{p}.sa_ln.b"], eps=eps)
        q = hn @ tensors[f"{p}.q.w"].T + tensors[f"{p}.q.b"]
        k = hn @ tensors[f"{p}.k.w"].T
        v = hn @ tensors[f"{p}.v.w"].T + tensors[f"{p}.v.b"]

        t_len = h.shape[0]
        qh = q.reshape(t_len, n_heads, head_dim).transpose(1, 0, 2)
        kh = k.reshape(t_len, n_heads, head_dim).transpose(1, 0, 2)
        vh = v.reshape(t_len, n_heads, head_dim).transpose(1, 0, 2)

        scores = (qh @ kh.transpose(0, 2, 1)) * scale
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        attn = (probs @ vh).transpose(1, 0, 2).reshape(t_len, d_model)
        h = res + (attn @ tensors[f"{p}.o.w"].T + tensors[f"{p}.o.b"])

        res = h
        hn = _layer_norm(h, tensors[f"{p}.ff_ln.w"], tensors[f"{p}.ff_ln.b"], eps=eps)
        ff = _gelu_exact(hn @ tensors[f"{p}.fc1.w"].T + tensors[f"{p}.fc1.b"])
        h = res + (ff @ tensors[f"{p}.fc2.w"].T + tensors[f"{p}.fc2.b"])

    h = _layer_norm(h, tensors["enc.ln.w"], tensors["enc.ln.b"], eps=eps)

    # Attention pooling
    pa = np.tanh(h @ tensors["pool.fc1.w"].T + tensors["pool.fc1.b"])
    aw = (pa @ tensors["pool.fc2.w"].T + tensors["pool.fc2.b"]).reshape(-1)
    aw = aw - float(np.max(aw))
    aw_e = np.exp(aw)
    aw_s = aw_e / float(np.sum(aw_e))
    pooled = (aw_s[:, None] * h).sum(axis=0)

    # 3-layer classifier
    c1 = pooled @ tensors["cls.fc1.w"].T + tensors["cls.fc1.b"]
    c1 = _gelu_exact(_layer_norm(c1, tensors["cls.ln.w"], tensors["cls.ln.b"], eps=eps))
    c2 = _gelu_exact(c1 @ tensors["cls.fc2.w"].T + tensors["cls.fc2.b"])
    logit = float((c2 @ tensors["cls.fc3.w"].T + tensors["cls.fc3.b"]).reshape(-1)[0])
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))


# =============================================================================
# 6. Synthetic Deterministic Q4ST Builder (Unit Tests & C11 Parity)
# =============================================================================

def build_synthetic_smart_turn_q4st(
    out_path: Path,
    *,
    seed: int = 20261225,
    n_layers: int = 2,
    d_model: int = 32,
    n_heads: int = 4,
    ffn_dim: int = 64,
    n_mels: int = 80,
    max_audio_sec: int = 1,
    pool_hidden: int = 32,
    cls_h1: int = 32,
    cls_h2: int = 16,
    weight_qtype: int = Q4ST_QT_I8_PER_ROW,
    final_bias: float = 0.0,
) -> Dict[str, Any]:
    """Generate a compact, mathematically valid synthetic Smart Turn v3 `Q4ST` pack."""
    rng = np.random.default_rng(seed)
    max_mel_frames = (max_audio_sec * 16000) // 160
    max_source_pos = max_mel_frames // 2

    def _w(shape: Tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def _b(n: int, scale: float = 0.02) -> np.ndarray:
        return (rng.standard_normal((n,)) * scale).astype(np.float32)

    tensors: List[Tuple[str, np.ndarray, int, Optional[np.ndarray], Optional[np.ndarray]]] = [
        ("enc.conv1.w", _w((d_model, n_mels, 3), 0.05), weight_qtype, None, None),
        ("enc.conv1.b", _b(d_model), Q4ST_QT_F32, None, None),
        ("enc.conv2.w", _w((d_model, d_model, 3), 0.05), weight_qtype, None, None),
        ("enc.conv2.b", _b(d_model), Q4ST_QT_F32, None, None),
        ("enc.pos_embed", _w((max_source_pos, d_model), 0.1), Q4ST_QT_F16, None, None),
    ]

    for li in range(n_layers):
        p = f"enc.L{li}"
        tensors.extend([
            (f"{p}.sa_ln.w", np.ones((d_model,), dtype=np.float32), Q4ST_QT_F32, None, None),
            (f"{p}.sa_ln.b", np.zeros((d_model,), dtype=np.float32), Q4ST_QT_F32, None, None),
            (f"{p}.q.w", _w((d_model, d_model)), weight_qtype, None, None),
            (f"{p}.q.b", _b(d_model), Q4ST_QT_F32, None, None),
            (f"{p}.k.w", _w((d_model, d_model)), weight_qtype, None, None),
            (f"{p}.v.w", _w((d_model, d_model)), weight_qtype, None, None),
            (f"{p}.v.b", _b(d_model), Q4ST_QT_F32, None, None),
            (f"{p}.o.w", _w((d_model, d_model)), weight_qtype, None, None),
            (f"{p}.o.b", _b(d_model), Q4ST_QT_F32, None, None),
            (f"{p}.ff_ln.w", np.ones((d_model,), dtype=np.float32), Q4ST_QT_F32, None, None),
            (f"{p}.ff_ln.b", np.zeros((d_model,), dtype=np.float32), Q4ST_QT_F32, None, None),
            (f"{p}.fc1.w", _w((ffn_dim, d_model)), weight_qtype, None, None),
            (f"{p}.fc1.b", _b(ffn_dim), Q4ST_QT_F32, None, None),
            (f"{p}.fc2.w", _w((d_model, ffn_dim)), weight_qtype, None, None),
            (f"{p}.fc2.b", _b(d_model), Q4ST_QT_F32, None, None),
        ])

    tensors.extend([
        ("enc.ln.w", np.ones((d_model,), dtype=np.float32), Q4ST_QT_F32, None, None),
        ("enc.ln.b", np.zeros((d_model,), dtype=np.float32), Q4ST_QT_F32, None, None),
        ("pool.fc1.w", _w((pool_hidden, d_model)), weight_qtype, None, None),
        ("pool.fc1.b", _b(pool_hidden), Q4ST_QT_F32, None, None),
        ("pool.fc2.w", _w((1, pool_hidden)), weight_qtype, None, None),
        ("pool.fc2.b", np.zeros((1,), dtype=np.float32), Q4ST_QT_F32, None, None),
        ("cls.fc1.w", _w((cls_h1, d_model)), weight_qtype, None, None),
        ("cls.fc1.b", _b(cls_h1), Q4ST_QT_F32, None, None),
        ("cls.ln.w", np.ones((cls_h1,), dtype=np.float32), Q4ST_QT_F32, None, None),
        ("cls.ln.b", np.zeros((cls_h1,), dtype=np.float32), Q4ST_QT_F32, None, None),
        ("cls.fc2.w", _w((cls_h2, cls_h1)), weight_qtype, None, None),
        ("cls.fc2.b", _b(cls_h2), Q4ST_QT_F32, None, None),
        ("cls.fc3.w", _w((1, cls_h2)), weight_qtype, None, None),
        ("cls.fc3.b", np.array([final_bias], dtype=np.float32), Q4ST_QT_F32, None, None),
    ])

    meta = dict(SMART_TURN_V3_META)
    meta.update({
        "synthetic": True,
        "n_mel_bins": n_mels,
        "max_audio_sec": max_audio_sec,
        "max_mel_frames": max_mel_frames,
        "max_source_pos": max_source_pos,
        "n_layers": n_layers,
        "d_model": d_model,
        "n_heads": n_heads,
        "head_dim": d_model // n_heads,
        "ffn_dim": ffn_dim,
        "pool_hidden": pool_hidden,
        "cls_h1": cls_h1,
        "cls_h2": cls_h2,
        "weight_qtype": QT_NAMES[weight_qtype],
        "total_params": int(sum(int(t[1].size) for t in tensors)),
    })

    return write_q4st(
        out_path,
        sample_rate=16000,
        n_mel_bins=n_mels,
        n_fft=400,
        hop_length=160,
        max_audio_sec=max_audio_sec,
        tensors=tensors,
        meta_dict=meta,
    )


def estimate_full_smart_turn_v3_bytes(weight_qtype: int = Q4ST_QT_I8_PER_ROW) -> int:
    """Calculate exact packed payload size for real 4L Whisper-tiny Smart Turn v3."""
    shapes = [
        ((384, 80, 3), weight_qtype),
        ((384,), Q4ST_QT_F32),
        ((384, 384, 3), weight_qtype),
        ((384,), Q4ST_QT_F32),
        ((400, 384), Q4ST_QT_F16),
    ]
    for _ in range(4):
        shapes.extend([
            ((384,), Q4ST_QT_F32), ((384,), Q4ST_QT_F32),
            ((384, 384), weight_qtype), ((384,), Q4ST_QT_F32),
            ((384, 384), weight_qtype),
            ((384, 384), weight_qtype), ((384,), Q4ST_QT_F32),
            ((384, 384), weight_qtype), ((384,), Q4ST_QT_F32),
            ((384,), Q4ST_QT_F32), ((384,), Q4ST_QT_F32),
            ((1536, 384), weight_qtype), ((1536,), Q4ST_QT_F32),
            ((384, 1536), weight_qtype), ((384,), Q4ST_QT_F32),
        ])
    shapes.extend([
        ((384,), Q4ST_QT_F32), ((384,), Q4ST_QT_F32),
        ((256, 384), weight_qtype), ((256,), Q4ST_QT_F32),
        ((1, 256), weight_qtype), ((1,), Q4ST_QT_F32),
        ((256, 384), weight_qtype), ((256,), Q4ST_QT_F32),
        ((256,), Q4ST_QT_F32), ((256,), Q4ST_QT_F32),
        ((64, 256), weight_qtype), ((64,), Q4ST_QT_F32),
        ((1, 64), weight_qtype), ((1,), Q4ST_QT_F32),
    ])
    total = Q4ST_HEADER_BYTES + align_up(1024) + align_up(len(shapes) * Q4ST_TENSOR_ENTRY_BYTES)
    for sh, qt in shapes:
        total += align_up(expected_tensor_bytes(qt, sh))
    return total


# =============================================================================
# 7. Self-Test & CLI
# =============================================================================

def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="harmony_q4st_selftest_") as td:
        p_i8 = Path(td) / "st_mini_i8.q4st"
        p_q8 = Path(td) / "st_mini_q8.q4st"

        man_i8 = build_synthetic_smart_turn_q4st(p_i8, weight_qtype=Q4ST_QT_I8_PER_ROW)
        man_q8 = build_synthetic_smart_turn_q4st(p_q8, weight_qtype=Q4ST_QT_Q8_0_G32)
        assert man_i8["n_tensors"] == 49, f"Expected 49 tensors for 2L model, got {man_i8['n_tensors']}"

        hdr, meta, tdict = load_q4st_tensors(p_i8)
        assert hdr.version == Q4ST_VERSION
        assert hdr.model_kind == Q4ST_MODEL_SMART_TURN_V3
        assert meta["license"] == "BSD-2-Clause"
        assert "ar" in meta["languages"] and "en" in meta["languages"]

        # Verify 1-bit SHA-256 tamper fails closed
        tampered = Path(td) / "tampered.q4st"
        raw = bytearray(p_i8.read_bytes())
        raw[-17] ^= 0x01
        tampered.write_bytes(bytes(raw))
        try:
            read_and_verify_q4st(tampered, verify_sha256=True)
            raise AssertionError("Tampered Q4ST was not rejected")
        except ValueError as exc:
            assert "SHA-256" in str(exc)

        # Verify Whisper 80-mel + forward pass produce finite probability in (0, 1)
        t = np.arange(8000, dtype=np.float32) / 16000.0
        wav = (0.25 * np.sin(2.0 * math.pi * 320.0 * t)).astype(np.float32)
        mel = compute_whisper_log_mel(wav, max_audio_sec=1, do_normalize=True)
        assert mel.shape == (80, 100), f"Unexpected mel shape {mel.shape}"
        prob_i8 = run_smart_turn_v3_numpy(mel, tdict, meta)
        assert 0.0 < prob_i8 < 1.0 and math.isfinite(prob_i8)

        _, meta_q8, tdict_q8 = load_q4st_tensors(p_q8)
        prob_q8 = run_smart_turn_v3_numpy(mel, tdict_q8, meta_q8)
        assert 0.0 < prob_q8 < 1.0 and abs(prob_i8 - prob_q8) < 0.05

        est_mb = estimate_full_smart_turn_v3_bytes(Q4ST_QT_I8_PER_ROW) / (1024.0 * 1024.0)
        assert 7.5 <= est_mb <= 9.0, f"Unexpected full Smart Turn v3 size {est_mb:.2f} MiB"

        print(
            f"[convert_smart_turn_v3 --self-test] PASS | "
            f"mini_i8={man_i8['total_bytes']} B (p={prob_i8:.5f}) | "
            f"mini_q8={man_q8['total_bytes']} B (p={prob_q8:.5f}) | "
            f"full_8m_est={est_mb:.2f} MiB | tamper_reject=OK"
        )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert pipecat-ai/smart-turn-v3 ONNX to Harmony Q4ST v1 binary container."
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in pack/verify/tamper/forward self-test")
    ap.add_argument("--inspect", type=Path, help="Inspect a real smart-turn-v3 ONNX checkpoint")
    ap.add_argument("--onnx", type=Path, help="Input pipecat-ai/smart-turn-v3 ONNX model path")
    ap.add_argument("--out", type=Path, help="Output .q4st binary container path")
    ap.add_argument("--qtype", choices=sorted(QT_BY_CLI.keys()), default="i8_row", help="Weight quantization format")
    ap.add_argument("--pos-qtype", choices=("f16", "f32"), default="f16", help="Position embedding storage dtype")
    ap.add_argument("--synthetic-test-out", type=Path, help="Write a compact synthetic .q4st for unit tests")
    ap.add_argument("--manifest-out", type=Path, help="Optional JSON manifest output path")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.inspect is not None:
        meta, packed, ginfo = extract_smart_turn_v3_from_onnx(
            args.inspect,
            weight_qtype=QT_BY_CLI[args.qtype],
            pos_qtype=QT_BY_CLI[args.pos_qtype],
        )
        est_bytes = sum(align_up(expected_tensor_bytes(t[2], t[1].shape)) for t in packed)
        report = {
            "onnx": args.inspect.name,
            "onnx_bytes": ginfo["file_bytes"],
            "n_nodes": ginfo["n_nodes"],
            "n_initializers": ginfo["n_initializers"],
            "extracted_tensors": len(packed),
            "total_params": meta["total_params"],
            "license": meta["license"],
            "architecture": {
                "n_layers": meta["n_layers"],
                "d_model": meta["d_model"],
                "n_heads": meta["n_heads"],
                "ffn_dim": meta["ffn_dim"],
                "n_mel_bins": meta["n_mel_bins"],
                "max_source_pos": meta["max_source_pos"],
                "pool_hidden": meta["pool_hidden"],
                "cls_h1": meta["cls_h1"],
                "cls_h2": meta["cls_h2"],
            },
            "estimated_q4st_bytes": est_bytes,
            "estimated_q4st_mib": round(est_bytes / (1024.0 ** 2), 3),
        }
        print(json.dumps(report, indent=2))
        return 0

    if args.synthetic_test_out is not None:
        man = build_synthetic_smart_turn_q4st(
            args.synthetic_test_out,
            weight_qtype=QT_BY_CLI[args.qtype],
        )
        if args.manifest_out is not None:
            args.manifest_out.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in man.items() if k != "tensors"}, indent=2))
        return 0

    if args.onnx is not None:
        if args.out is None:
            ap.error("--out is required when --onnx is specified")
        meta, packed, _ = extract_smart_turn_v3_from_onnx(
            args.onnx,
            weight_qtype=QT_BY_CLI[args.qtype],
            pos_qtype=QT_BY_CLI[args.pos_qtype],
        )
        man = write_q4st(
            args.out,
            sample_rate=int(meta["sample_rate"]),
            n_mel_bins=int(meta["n_mel_bins"]),
            n_fft=int(meta["n_fft"]),
            hop_length=int(meta["hop_length"]),
            max_audio_sec=int(meta["max_audio_sec"]),
            tensors=packed,
            meta_dict=meta,
        )
        if args.manifest_out is not None:
            args.manifest_out.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in man.items() if k != "tensors"}, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
