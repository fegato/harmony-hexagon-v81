#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""pack_q4vlocr.py — Harmony Unified Q4VLOCR v1 ("Q4VO") Binary Container Packer.

Packs Qwen3.5-0.8B Vision-Language OCR checkpoints into a single fail-closed,
64-byte tensor-aligned, 4096-byte section-aligned `.q4vo` container matching
`src_ocr/q4_vlocr.h` and `src_ocr/q4_vlocr.c` bit-for-bit:

  - Universal Default Pack: `ATH-MaaS/OvisOCR3` (0.853B, Apache-2.0, 12L ViT +
    24L LLM = 18 GDN + 6 GQA via `gqa_layer_mask = 0x00888888`, ~483 MiB).
  - Arabic / Tashkeel Pro Pack: `SalahALHaismawi/Nuqta-Arabic-OCR-0.8B` (0.890B,
    Apache-2.0, 12L ViT + 26L LLM = 18 GDN + 8 GQA via `gqa_layer_mask = 0x03111888`,
    ~502 MiB full 248K W4_G64 or ~469 MiB 96K Q8_ROW).
  - European / Grounding Pack: `lightonai/LightOnOCR-3-0.8B` (0.853B, Apache-2.0,
    12L ViT + 24L LLM, zero C11 code changes).

Binary Layout (little-endian, zero implicit padding):
  [0 .. 4096)                       q4_vlocr_header_t (4096 B, header_crc32 @ 544)
  [vit_dir_off .. +N_vit*64)        q4_vlocr_tensor_desc_t[vit_tensor_count]
  [llm_dir_off .. +N_llm*64)        q4_vlocr_tensor_desc_t[llm_tensor_count]
  [vocab_map_off .. +PV*4)          optional uint32_t pruned_to_canon[pruned_vocab]
  [tok_table_off .. +tok_bytes)     optional compact UTF-8 decode table ("Q4VT")
  [vit_data_off .. +vit_data_bytes) 4096B-aligned, 64B-aligned ViT payloads (Q8_0)
                                    -> lazily mmapped & unmapped after image encode!
  [llm_data_off .. +llm_data_bytes) 4096B-aligned, 64B-aligned LLM payloads
                                    (W4_G64 body, Q8_ROW GDN alpha/beta, W4_G64/Q8_ROW head)

Integrity:
  - Header IEEE 802.3 CRC32 over [0 .. 544)
  - Directory/metadata IEEE 802.3 CRC32 over [vit_dir_off .. vit_data_off)
  - Per-tensor IEEE 802.3 CRC32 for every ViT & LLM tensor
  - FIPS 180-4 SHA-256 over full payload [vit_data_off .. total_file_bytes)

Zero external dependencies beyond Python 3 stdlib + NumPy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# =============================================================================
# 1. Exact Q4VLOCR v1 ("Q4VO") Binary ABI (1:1 with src_ocr/q4_vlocr.h)
# =============================================================================

Q4_VLOCR_MAGIC = 0x4F563451        # "Q4VO" little-endian
Q4_VLOCR_TOK_MAGIC = 0x54563451    # "Q4VT" little-endian
Q4_VLOCR_VERSION = 1
Q4_VLOCR_HEADER_BYTES = 4096
Q4_VLOCR_TENSOR_ALIGN = 64
Q4_VLOCR_PAGE_ALIGN = 4096
Q4_VLOCR_MAX_VIT_LAYERS = 64
Q4_VLOCR_MAX_LLM_LAYERS = 64
Q4_VLOCR_MAX_TENSORS = 4096

# Model family IDs
Q4_VLOCR_FAMILY_GENERIC = 0
Q4_VLOCR_FAMILY_OVISOCR3 = 1
Q4_VLOCR_FAMILY_NUQTA_ARABIC = 2
Q4_VLOCR_FAMILY_LIGHTONOCR3 = 3

# Header flags (1:1 with src_ocr/q4_vlocr.h)
Q4_VLOCR_FLAG_HAS_PAYLOAD_SHA256 = 1 << 0
Q4_VLOCR_FLAG_HAS_DIR_CRC32 = 1 << 1
Q4_VLOCR_FLAG_HAS_TENSOR_CRC32 = 1 << 2
Q4_VLOCR_FLAG_TIED_EMBED = 1 << 3
Q4_VLOCR_FLAG_PRUNED_VOCAB_MAP = 1 << 4
Q4_VLOCR_FLAG_HAS_TOK_TABLE = 1 << 5
Q4_VLOCR_FLAG_RMSNORM_PLUS_ONE = 1 << 6
Q4_VLOCR_FLAG_GQA_GATED = 1 << 7
Q4_VLOCR_FLAG_GQA_QK_NORM = 1 << 8
Q4_VLOCR_FLAG_GDN_GATE_SIGMOID = 1 << 9
Q4_VLOCR_FLAG_GDN_PAIR_GROUPED = 1 << 10
Q4_VLOCR_FLAG_VIT_POST_NORM = 1 << 11
Q4_VLOCR_FLAG_VIT_PATCH_SUMMED = 1 << 12

# Per-tensor flags
Q4_VLOCR_TFLAG_HAS_CRC32 = 1 << 0
Q4_VLOCR_TFLAG_Q8_TAIL_ZPAD = 1 << 1

# Quantization dtypes
Q4_VLOCR_QT_F32 = 0
Q4_VLOCR_QT_F16 = 1
Q4_VLOCR_QT_Q8_0 = 2
Q4_VLOCR_QT_Q8_ROW = 3
Q4_VLOCR_QT_W4_G64 = 4

QTYPE_NAME_TO_ID: dict[str, int] = {
    "f32": Q4_VLOCR_QT_F32,
    "f16": Q4_VLOCR_QT_F16,
    "q8_0": Q4_VLOCR_QT_Q8_0,
    "q8_row": Q4_VLOCR_QT_Q8_ROW,
    "w4_g64": Q4_VLOCR_QT_W4_G64,
}
QTYPE_ID_TO_NAME: dict[int, str] = {v: k for k, v in QTYPE_NAME_TO_ID.items()}

Q4_VLOCR_Q8_0_GROUP = 32
Q4_VLOCR_Q8_0_BLK_BYTES = 34      # uint16 d_f16 + int8 qs[32]
Q4_VLOCR_W4_G64_GROUP = 64
Q4_VLOCR_W4_G64_BLK_BYTES = 34    # uint16 d_f16 + uint8 qs[32]

# ViT tensor role IDs (1..35)
Q4_VLOCR_ROLE_VIT_PATCH_W = 1
Q4_VLOCR_ROLE_VIT_PATCH_B = 2
Q4_VLOCR_ROLE_VIT_POS_W = 3
Q4_VLOCR_ROLE_VIT_NORM1_W = 10
Q4_VLOCR_ROLE_VIT_NORM1_B = 11
Q4_VLOCR_ROLE_VIT_QKV_W = 12
Q4_VLOCR_ROLE_VIT_QKV_B = 13
Q4_VLOCR_ROLE_VIT_PROJ_W = 14
Q4_VLOCR_ROLE_VIT_PROJ_B = 15
Q4_VLOCR_ROLE_VIT_NORM2_W = 16
Q4_VLOCR_ROLE_VIT_NORM2_B = 17
Q4_VLOCR_ROLE_VIT_FC1_W = 18
Q4_VLOCR_ROLE_VIT_FC1_B = 19
Q4_VLOCR_ROLE_VIT_FC2_W = 20
Q4_VLOCR_ROLE_VIT_FC2_B = 21
Q4_VLOCR_ROLE_VIT_M_NORM_W = 30
Q4_VLOCR_ROLE_VIT_M_NORM_B = 31
Q4_VLOCR_ROLE_VIT_M_FC1_W = 32
Q4_VLOCR_ROLE_VIT_M_FC1_B = 33
Q4_VLOCR_ROLE_VIT_M_FC2_W = 34
Q4_VLOCR_ROLE_VIT_M_FC2_B = 35

# LLM tensor role IDs (100..150)
Q4_VLOCR_ROLE_LLM_TOKEN_EMBD = 101
Q4_VLOCR_ROLE_LLM_OUTPUT_NORM = 102
Q4_VLOCR_ROLE_LLM_LM_HEAD = 103
Q4_VLOCR_ROLE_LLM_ATTN_NORM = 110
Q4_VLOCR_ROLE_LLM_FFN_NORM = 111
Q4_VLOCR_ROLE_LLM_FFN_GATE = 112
Q4_VLOCR_ROLE_LLM_FFN_UP = 113
Q4_VLOCR_ROLE_LLM_FFN_DOWN = 114
Q4_VLOCR_ROLE_LLM_GDN_QKV = 120
Q4_VLOCR_ROLE_LLM_GDN_GATE = 121
Q4_VLOCR_ROLE_LLM_GDN_BETA = 122
Q4_VLOCR_ROLE_LLM_GDN_ALPHA = 123
Q4_VLOCR_ROLE_LLM_GDN_CONV1D = 124
Q4_VLOCR_ROLE_LLM_GDN_SSM_A = 125
Q4_VLOCR_ROLE_LLM_GDN_DT_BIAS = 126
Q4_VLOCR_ROLE_LLM_GDN_NORM = 127
Q4_VLOCR_ROLE_LLM_GDN_OUT = 128
Q4_VLOCR_ROLE_LLM_GQA_Q = 140
Q4_VLOCR_ROLE_LLM_GQA_K = 141
Q4_VLOCR_ROLE_LLM_GQA_V = 142
Q4_VLOCR_ROLE_LLM_GQA_O = 143
Q4_VLOCR_ROLE_LLM_GQA_Q_NORM = 144
Q4_VLOCR_ROLE_LLM_GQA_K_NORM = 145

# Verified production model presets (from live HF config.json)
OVISOCR3_GQA_MASK = 0x00888888    # 24L: GQA at {3, 7, 11, 15, 19, 23} (6 GQA + 18 GDN)
NUQTA_08B_GQA_MASK = 0x03111888   # 26L: GQA at {3, 7, 11, 12, 16, 20, 24, 25} (8 GQA + 18 GDN)

CANON_BOS_ID = 248045
CANON_EOS_ID = 248044
CANON_PAD_ID = 248044
CANON_VIS_START_ID = 248053
CANON_VIS_END_ID = 248054
CANON_IMG_PAD_ID = 248056
CANON_VID_PAD_ID = 248057
CANON_IM_START_ID = 248045

# Exact header prefix layout [0 .. 544), zero implicit padding:
#   @0   8I     (32B)  magic, version, header_bytes, flags, tensor_align, page_align, model_family, reserved_id0
#   @32  12I    (48B)  vit_depth..vit_out_hidden_size
#   @80  8f     (32B)  vit_norm_eps, vit_rope_theta, vit_image_mean[3], vit_image_std[3]
#   @112 4I     (16B)  img_min_pixels, img_max_pixels, vit_merger_hidden_size, vit_reserved0
#   @128 10I    (40B)  llm_num_layers..rope_rot_dim
#   @168 2f     (8B)   llm_rope_theta, llm_rms_norm_eps
#   @176 10I    (40B)  mrope_section[3], mrope_interleaved, gdn_k_heads..full_attn_interval
#   @216 Q      (8B)   gqa_layer_mask
#   @224 2I     (8B)   llm_reserved0, llm_reserved1
#   @232 8i     (32B)  bos, eos, pad, vis_start, vis_end, img_pad, vid_pad, im_start
#   @264 2I     (8B)   vit_tensor_count, llm_tensor_count
#   @272 13Q    (104B) vit_dir_off..total_file_bytes
#   @376 2I     (8B)   dir_crc32, vit_data_crc32
#   @384 32s32s32s64s (160B) payload_sha256, arch_name, license_spdx, quant_profile
# Total prefix = 544 bytes; header_crc32 @ 544 (4B); pad = 3548 bytes -> 4096B.
HEADER_PREFIX_FMT = "<8I12I8f4I10I2f10IQ2I8i2I13Q2I32s32s32s64s"
HEADER_CRC_OFF = struct.calcsize(HEADER_PREFIX_FMT)
assert HEADER_CRC_OFF == 544, f"Expected header_crc32 offset 544, got {HEADER_CRC_OFF}"

# Tensor descriptor layout (64 bytes, zero padding):
#   role_id(I), layer_id(i), qtype(I), flags(I), rows(I), cols(I),
#   file_offset(Q), byte_size(Q), crc32(I), dims[5](5I)
TENSOR_DESC_FMT = "<Ii4IQQI5I"
TENSOR_DESC_BYTES = struct.calcsize(TENSOR_DESC_FMT)
assert TENSOR_DESC_BYTES == 64, f"Expected tensor desc size 64, got {TENSOR_DESC_BYTES}"


# =============================================================================
# 2. Alignment, Byte Sizing, CRC32 & Quantization Codecs
# =============================================================================

def align_up(n: int, align: int = Q4_VLOCR_TENSOR_ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def crc32_ieee(data: bytes | bytearray | memoryview, init: int = 0) -> int:
    return zlib.crc32(data, init) & 0xFFFFFFFF


def q4_vlocr_tensor_expected_bytes(qtype: int, rows: int, cols: int) -> int:
    """Exact byte size matching q4_vlocr_tensor_expected_bytes() in src_ocr/q4_vlocr.h."""
    if rows <= 0 or cols <= 0:
        return 0
    if qtype == Q4_VLOCR_QT_F32:
        return rows * cols * 4
    if qtype == Q4_VLOCR_QT_F16:
        return rows * cols * 2
    if qtype == Q4_VLOCR_QT_Q8_0:
        nblk = (cols + Q4_VLOCR_Q8_0_GROUP - 1) // Q4_VLOCR_Q8_0_GROUP
        return rows * nblk * Q4_VLOCR_Q8_0_BLK_BYTES
    if qtype == Q4_VLOCR_QT_Q8_ROW:
        return rows * cols + rows * 4
    if qtype == Q4_VLOCR_QT_W4_G64:
        if (cols & (Q4_VLOCR_W4_G64_GROUP - 1)) != 0:
            return 0
        return rows * (cols // Q4_VLOCR_W4_G64_GROUP) * Q4_VLOCR_W4_G64_BLK_BYTES
    return 0


def _ensure_finite_f32(name: str, arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"Non-finite values in tensor '{name}'")
    return out


def quantize_q8_0(w_f32: np.ndarray) -> tuple[bytes, bool]:
    """Block-32 symmetric INT8 (34 B/blk: fp16 d + int8 qs[32]), tail zero-padded."""
    w = _ensure_finite_f32("q8_0", w_f32)
    if w.ndim != 2:
        raise ValueError(f"Q8_0 requires 2D matrix, got shape {w.shape}")
    rows, cols = w.shape
    tail_pad = (cols % Q4_VLOCR_Q8_0_GROUP) != 0
    k_pad = align_up(cols, Q4_VLOCR_Q8_0_GROUP)
    if tail_pad:
        wp = np.zeros((rows, k_pad), dtype=np.float32)
        wp[:, :cols] = w
    else:
        wp = w
    nblk = k_pad // Q4_VLOCR_Q8_0_GROUP
    blks = wp.reshape(rows, nblk, Q4_VLOCR_Q8_0_GROUP)
    amax = np.max(np.abs(blks), axis=2)
    d16 = np.minimum(amax / np.float32(127.0), np.float32(65504.0)).astype("<f2")
    df = d16.astype(np.float32)
    safe_df = np.where(df > np.float32(0.0), df, np.float32(1.0)).astype(np.float32)
    inv_d = np.where(df > np.float32(0.0), np.float32(1.0) / safe_df, np.float32(0.0)).astype(np.float32)
    qs = np.clip(np.rint(blks * inv_d[:, :, None]), -127.0, 127.0).astype(np.int8)
    if tail_pad:
        qs[:, nblk - 1, cols % Q4_VLOCR_Q8_0_GROUP :] = 0
    out = np.empty((rows, nblk, Q4_VLOCR_Q8_0_BLK_BYTES), dtype=np.uint8)
    out[:, :, :2] = d16.view(np.uint8).reshape(rows, nblk, 2)
    out[:, :, 2:] = qs.view(np.uint8)
    raw = out.tobytes(order="C")
    assert len(raw) == q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_Q8_0, rows, cols)
    return raw, tail_pad


def quantize_q8_row(w_f32: np.ndarray) -> bytes:
    """Symmetric per-row INT8 + FP32 scales: int8[rows, cols] + float32[rows]."""
    w = _ensure_finite_f32("q8_row", w_f32)
    if w.ndim != 2:
        raise ValueError(f"Q8_ROW requires 2D matrix, got shape {w.shape}")
    rows, cols = w.shape
    amax = np.max(np.abs(w), axis=1)
    scales = (amax / np.float32(127.0)).astype(np.float32)
    safe_sc = np.where(scales > np.float32(0.0), scales, np.float32(1.0)).astype(np.float32)
    inv = np.where(scales > np.float32(0.0), np.float32(1.0) / safe_sc, np.float32(0.0)).astype(np.float32)
    q = np.clip(np.rint(w * inv[:, None]), -127, 127).astype(np.int8)
    raw = np.ascontiguousarray(q, dtype=np.int8).tobytes() + np.ascontiguousarray(scales, dtype="<f4").tobytes()
    assert len(raw) == q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_Q8_ROW, rows, cols)
    return raw


def quantize_w4_g64(w_f32: np.ndarray) -> bytes:
    """Symmetric group-64 INT4 (34 B/blk: fp16 d + 32B split-half nibbles)."""
    w = _ensure_finite_f32("w4_g64", w_f32)
    if w.ndim != 2:
        raise ValueError(f"W4_G64 requires 2D matrix, got shape {w.shape}")
    rows, cols = w.shape
    if (cols & 63) != 0:
        raise ValueError(f"W4_G64 requires cols % 64 == 0, got cols={cols}")
    half = 32
    ng = cols // 64
    blocks = w.reshape(rows, ng, 64)
    amax = np.max(np.abs(blocks), axis=2)
    d16 = np.clip(amax / np.float32(7.0), np.float32(0.0), np.float32(65504.0)).astype("<f2")
    df = d16.astype(np.float32)
    safe_df = np.where(df > np.float32(0.0), df, np.float32(1.0)).astype(np.float32)
    inv = np.where(df > np.float32(0.0), np.float32(1.0) / safe_df, np.float32(0.0)).astype(np.float32)
    q_lo = np.clip(np.rint(blocks[:, :, :half] * inv[:, :, None]) + 8.0, 0.0, 15.0).astype(np.uint8)
    q_hi = np.clip(np.rint(blocks[:, :, half:] * inv[:, :, None]) + 8.0, 0.0, 15.0).astype(np.uint8)
    qs = (q_lo | (q_hi << np.uint8(4))).astype(np.uint8)
    out = np.empty((rows, ng, Q4_VLOCR_W4_G64_BLK_BYTES), dtype=np.uint8)
    out[:, :, :2] = d16.view(np.uint8).reshape(rows, ng, 2)
    out[:, :, 2:] = qs
    raw = out.tobytes(order="C")
    assert len(raw) == q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_W4_G64, rows, cols)
    return raw


def encode_tensor(w_f32: np.ndarray, qtype: int, rows: int, cols: int, name: str = "") -> tuple[bytes, int]:
    """Encode array reshaped to `[rows, cols]` into requested Q4VLOCR qtype. Returns `(raw, tflags)`."""
    arr = _ensure_finite_f32(name or f"qt_{qtype}", w_f32)
    if arr.size != rows * cols:
        raise ValueError(f"Tensor '{name}' elem count {arr.size} != {rows}x{cols}")
    mat = arr.reshape(rows, cols)
    tflags = 0
    if qtype == Q4_VLOCR_QT_F32:
        raw = np.ascontiguousarray(mat, dtype="<f4").tobytes()
    elif qtype == Q4_VLOCR_QT_F16:
        raw = np.ascontiguousarray(mat, dtype="<f2").tobytes()
    elif qtype == Q4_VLOCR_QT_Q8_0:
        raw, tail_pad = quantize_q8_0(mat)
        if tail_pad:
            tflags |= Q4_VLOCR_TFLAG_Q8_TAIL_ZPAD
    elif qtype == Q4_VLOCR_QT_Q8_ROW:
        raw = quantize_q8_row(mat)
    elif qtype == Q4_VLOCR_QT_W4_G64:
        raw = quantize_w4_g64(mat)
    else:
        raise ValueError(f"Unsupported qtype {qtype} for '{name}'")
    exp = q4_vlocr_tensor_expected_bytes(qtype, rows, cols)
    if len(raw) != exp:
        raise AssertionError(f"Tensor '{name}' encoded {len(raw)} B != expected {exp} B")
    return raw, tflags


def dequantize_tensor(qtype: int, raw: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    """Exact pure-NumPy dequantizer matching src_ocr/q4_vlocr.c."""
    exp = q4_vlocr_tensor_expected_bytes(qtype, rows, cols)
    if exp == 0 or len(raw) != exp:
        raise ValueError(f"Invalid payload len {len(raw)} for qt={qtype} shape=({rows},{cols})")
    if qtype == Q4_VLOCR_QT_F32:
        return np.frombuffer(raw, dtype="<f4").reshape(rows, cols).copy()
    if qtype == Q4_VLOCR_QT_F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(rows, cols).copy()
    if qtype == Q4_VLOCR_QT_Q8_0:
        nblk = (cols + 31) // 32
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nblk, 34)
        d = blk[:, :, :2].copy().view("<f2").reshape(rows, nblk).astype(np.float32)
        qs = blk[:, :, 2:].view(np.int8).astype(np.float32)
        out = (qs * d[:, :, None]).reshape(rows, nblk * 32)
        return out[:, :cols].copy()
    if qtype == Q4_VLOCR_QT_Q8_ROW:
        q_bytes = rows * cols
        q = np.frombuffer(raw, dtype=np.int8, count=q_bytes, offset=0).reshape(rows, cols)
        sc = np.frombuffer(raw, dtype="<f4", count=rows, offset=q_bytes)
        return (q.astype(np.float32) * sc[:, None]).astype(np.float32)
    if qtype == Q4_VLOCR_QT_W4_G64:
        ng = cols // 64
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(rows, ng, 34)
        d = blk[:, :, :2].copy().view("<f2").reshape(rows, ng).astype(np.float32)
        qs = blk[:, :, 2:]
        lo = ((qs & np.uint8(0x0F)).astype(np.int32) - 8).astype(np.float32)
        hi = ((qs >> np.uint8(4)).astype(np.int32) - 8).astype(np.float32)
        out = np.empty((rows, ng, 64), dtype=np.float32)
        out[:, :, :32] = lo * d[:, :, None]
        out[:, :, 32:] = hi * d[:, :, None]
        return out.reshape(rows, cols)
    raise ValueError(f"Unsupported qtype {qtype}")


# =============================================================================
# 3. Compact Embedded UTF-8 Token String Table ("Q4VT")
# =============================================================================

def _build_gpt2_u2b() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def encode_tok_table(pieces: Sequence[bytes]) -> bytes:
    """Encode a compact UTF-8 decode table (`"Q4VT"` + count + offsets[count+1] + blob)."""
    count = len(pieces)
    offsets = np.empty(count + 1, dtype="<u4")
    blob = bytearray()
    cur = 0
    for i, piece in enumerate(pieces):
        offsets[i] = cur
        blob.extend(piece)
        cur += len(piece)
    offsets[count] = cur
    return struct.pack("<2I", Q4_VLOCR_TOK_MAGIC, count) + offsets.tobytes() + bytes(blob)


def decode_tok_table(raw: bytes | memoryview) -> list[bytes]:
    """Decode & validate a compact `"Q4VT"` UTF-8 token table."""
    if len(raw) < 12:
        raise ValueError("Token table truncated (< 12 B)")
    magic, count = struct.unpack_from("<2I", raw, 0)
    if magic != Q4_VLOCR_TOK_MAGIC:
        raise ValueError(f"Bad token table magic: 0x{magic:08x}")
    off_bytes = (count + 1) * 4
    if 8 + off_bytes > len(raw):
        raise ValueError("Token table offsets out of bounds")
    offsets = np.frombuffer(raw, dtype="<u4", count=count + 1, offset=8)
    blob_start = 8 + off_bytes
    blob_len = len(raw) - blob_start
    if int(offsets[0]) != 0 or int(offsets[count]) > blob_len:
        raise ValueError("Token table offset range invalid")
    if count > 0 and np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("Token table offsets non-monotonic")
    blob = memoryview(raw)[blob_start:]
    return [bytes(blob[int(offsets[i]) : int(offsets[i + 1])]) for i in range(count)]


def _decode_gpt2_piece(piece: str, u2b: Mapping[str, int]) -> bytes:
    out = bytearray()
    for ch in piece:
        b = u2b.get(ch)
        if b is not None:
            out.append(b)
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


def load_tok_pieces_from_vocab_json(vocab_json_path: Path, vocab_size: int) -> list[bytes]:
    """Load decoded byte pieces from a HuggingFace Qwen2/Qwen3.5 `vocab.json`."""
    raw_map: dict[str, int] = json.loads(Path(vocab_json_path).read_text(encoding="utf-8"))
    u2b = _build_gpt2_u2b()
    pieces: list[bytes] = [b""] * vocab_size
    for piece, tid in raw_map.items():
        if isinstance(tid, int) and 0 <= tid < vocab_size:
            pieces[tid] = _decode_gpt2_piece(piece, u2b)
    return pieces


def load_tok_pieces_from_hf_dir(model_dir: Path, vocab_size: int) -> list[bytes] | None:
    """Load decoded byte pieces from `vocab.json` OR `tokenizer.json` + `added_tokens`."""
    model_dir = Path(model_dir)
    vocab_json = model_dir / "vocab.json"
    tok_json = model_dir / "tokenizer.json"
    added_json = model_dir / "added_tokens.json"
    tok_cfg_json = model_dir / "tokenizer_config.json"

    if not vocab_json.is_file() and not tok_json.is_file():
        return None

    u2b = _build_gpt2_u2b()
    pieces: list[bytes] = [b""] * vocab_size

    if vocab_json.is_file():
        pieces = load_tok_pieces_from_vocab_json(vocab_json, vocab_size)
    elif tok_json.is_file():
        tj = json.loads(tok_json.read_text(encoding="utf-8"))
        vocab_map = (tj.get("model") or {}).get("vocab")
        if isinstance(vocab_map, dict):
            for piece, tid in vocab_map.items():
                if isinstance(tid, int) and 0 <= tid < vocab_size:
                    pieces[tid] = _decode_gpt2_piece(str(piece), u2b)

    # Overlay added_tokens from tokenizer.json, added_tokens.json, tokenizer_config.json
    if tok_json.is_file():
        tj = json.loads(tok_json.read_text(encoding="utf-8"))
        for entry in tj.get("added_tokens") or []:
            if isinstance(entry, dict):
                tid = entry.get("id")
                content = entry.get("content")
                if isinstance(tid, int) and isinstance(content, str) and 0 <= tid < vocab_size:
                    pieces[tid] = content.encode("utf-8")
    if added_json.is_file():
        amap = json.loads(added_json.read_text(encoding="utf-8"))
        if isinstance(amap, dict):
            for content, tid in amap.items():
                if isinstance(tid, int) and 0 <= tid < vocab_size:
                    pieces[tid] = str(content).encode("utf-8")
    if tok_cfg_json.is_file():
        tc = json.loads(tok_cfg_json.read_text(encoding="utf-8"))
        dec = tc.get("added_tokens_decoder")
        if isinstance(dec, dict):
            for tid_s, entry in dec.items():
                if isinstance(entry, dict) and isinstance(entry.get("content"), str):
                    try:
                        tid = int(tid_s)
                    except ValueError:
                        continue
                    if 0 <= tid < vocab_size and not pieces[tid]:
                        pieces[tid] = entry["content"].encode("utf-8")
    return pieces


# =============================================================================
# 4. Pure-Python + NumPy Safetensors Reader & Writer
# =============================================================================

_ST_DTYPE_SIZES = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F64": 8,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
}


def _decode_st_bytes(raw: bytes | memoryview, dtype: str, shape: Sequence[int]) -> np.ndarray:
    dims = tuple(int(d) for d in shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(dims).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(dims).copy()
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return f32.reshape(dims).copy()
    if dtype == "F64":
        return np.frombuffer(raw, dtype="<f8").astype(np.float32).reshape(dims).copy()
    raise ValueError(f"Unsupported safetensors dtype '{dtype}'")


def write_safetensors_file(
    path: Path,
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Write a HuggingFace `.safetensors` file (pure NumPy)."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    cur = 0
    for key in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[key])
        if arr.dtype == np.float16:
            dt = "F16"
            raw = arr.astype("<f2", copy=False).tobytes()
        else:
            dt = "F32"
            raw = arr.astype("<f4", copy=False).tobytes()
        header[key] = {
            "dtype": dt,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [cur, cur + len(raw)],
        }
        chunks.append(raw)
        cur += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    os.replace(tmp, path)


class SafetensorsStore:
    """Lazy shard-aware reader over single or multi-shard HF `.safetensors` directories."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self._index: dict[str, tuple[Path, int, str, tuple[int, ...], int, int]] = {}
        self._load_index()

    def _index_shard(self, shard_path: Path) -> None:
        with shard_path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"Truncated safetensors header: {shard_path}")
            hlen = struct.unpack("<Q", raw_len)[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        data_base = 8 + hlen
        for key, info in hdr.items():
            if key == "__metadata__":
                continue
            s_off, e_off = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            self._index[key] = (
                shard_path,
                data_base,
                str(info["dtype"]),
                tuple(int(d) for d in info["shape"]),
                s_off,
                e_off,
            )

    def _load_index(self) -> None:
        idx_json = self.model_dir / "model.safetensors.index.json"
        if idx_json.is_file():
            idx = json.loads(idx_json.read_text(encoding="utf-8"))
            shards = sorted(set(idx.get("weight_map", {}).values()))
            for rel in shards:
                p = self.model_dir / rel
                if not p.is_file():
                    raise FileNotFoundError(f"Missing safetensors shard: {p}")
                self._index_shard(p)
            return
        st_files = sorted(self.model_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files in {self.model_dir}")
        for p in st_files:
            self._index_shard(p)

    def has(self, key: str) -> bool:
        return key in self._index

    def shape(self, key: str) -> tuple[int, ...]:
        return self._index[key][3]

    def read_f32(self, key: str) -> np.ndarray:
        shard_path, data_base, dtype, shape, s_off, e_off = self._index[key]
        with shard_path.open("rb") as f:
            f.seek(data_base + s_off)
            raw = f.read(e_off - s_off)
        return _decode_st_bytes(raw, dtype, shape).astype(np.float32, copy=False)

    def read_rows_f32(self, key: str, row_indices: np.ndarray) -> np.ndarray:
        shard_path, data_base, dtype, shape, s_off, e_off = self._index[key]
        if len(shape) != 2:
            raise ValueError(f"Expected 2D tensor for row slicing '{key}', got {shape}")
        rows, cols = shape
        elem_sz = _ST_DTYPE_SIZES[dtype]
        row_bytes = cols * elem_sz
        idx = np.asarray(row_indices, dtype=np.int64)
        if idx.size > 0 and (int(idx.min()) < 0 or int(idx.max()) >= rows):
            raise ValueError(f"Row index out of bounds [0, {rows}) for '{key}'")
        if (e_off - s_off) <= 64 * 1024 * 1024 or idx.size * 2 >= rows:
            return np.ascontiguousarray(self.read_f32(key)[idx], dtype=np.float32)
        order = np.argsort(idx)
        out = np.empty((idx.size, cols), dtype=np.float32)
        with shard_path.open("rb") as f:
            for pos in order:
                r = int(idx[pos])
                f.seek(data_base + s_off + r * row_bytes)
                out[pos] = _decode_st_bytes(f.read(row_bytes), dtype, (cols,))
        return out


# =============================================================================
# 5. Low-Level Q4VLOCR v1 ("Q4VO") Writer & Fail-Closed Verifier
# =============================================================================

def _pad_utf8(text: str, width: int) -> bytes:
    parts: list[bytes] = []
    total = 0
    for ch in text:
        cb = ch.encode("utf-8")
        if total + len(cb) > width - 1:
            break
        parts.append(cb)
        total += len(cb)
    return b"".join(parts).ljust(width, b"\x00")


def layer_is_gqa(layer_idx: int, gqa_layer_mask: int, full_attn_interval: int) -> bool:
    if gqa_layer_mask != 0:
        return ((gqa_layer_mask >> layer_idx) & 1) != 0
    if full_attn_interval > 0:
        return ((layer_idx + 1) % full_attn_interval) == 0
    return False


def write_q4vlocr_container(
    out_path: Path,
    *,
    cfg: Mapping[str, Any],
    vit_tensors: Sequence[tuple[int, int, int, int, int, int, tuple[int, ...], bytes]],
    llm_tensors: Sequence[tuple[int, int, int, int, int, int, tuple[int, ...], bytes]],
    pruned_to_canon: np.ndarray | None = None,
    tok_pieces: Sequence[bytes] | None = None,
    arch_name: str = "ovisocr3-0.8b",
    license_spdx: str = "Apache-2.0",
    quant_profile: str = "vit-q8_0-llm-w4_g64-tied",
    compute_tensor_crc32: bool = True,
) -> dict[str, Any]:
    """Assemble and atomically write a byte-exact Q4VLOCR v1 (`.q4vo`) container.

    Each entry in `vit_tensors` / `llm_tensors` is:
      `(role_id, layer_id, qtype, tflags, rows, cols, dims_tuple, raw_bytes)`.
    """
    vit_depth = int(cfg["vit_depth"])
    llm_num_layers = int(cfg["llm_num_layers"])
    if not (1 <= vit_depth <= Q4_VLOCR_MAX_VIT_LAYERS):
        raise ValueError(f"Invalid vit_depth={vit_depth}")
    if not (1 <= llm_num_layers <= Q4_VLOCR_MAX_LLM_LAYERS):
        raise ValueError(f"Invalid llm_num_layers={llm_num_layers}")
    if not (1 <= len(vit_tensors) <= Q4_VLOCR_MAX_TENSORS):
        raise ValueError(f"Invalid vit_tensor_count={len(vit_tensors)}")
    if not (1 <= len(llm_tensors) <= Q4_VLOCR_MAX_TENSORS):
        raise ValueError(f"Invalid llm_tensor_count={len(llm_tensors)}")

    vocab_size = int(cfg["vocab_size"])
    pruned_vocab_size = int(cfg["pruned_vocab_size"])
    flags = int(cfg["flags"]) | Q4_VLOCR_FLAG_HAS_PAYLOAD_SHA256 | Q4_VLOCR_FLAG_HAS_DIR_CRC32
    if compute_tensor_crc32:
        flags |= Q4_VLOCR_FLAG_HAS_TENSOR_CRC32

    if pruned_to_canon is not None:
        flags |= Q4_VLOCR_FLAG_PRUNED_VOCAB_MAP
        vmap_u32 = np.ascontiguousarray(pruned_to_canon, dtype="<u4")
        if vmap_u32.shape != (pruned_vocab_size,):
            raise ValueError(f"pruned_to_canon shape {vmap_u32.shape} != ({pruned_vocab_size},)")
        if vmap_u32.size > 0 and int(vmap_u32.max()) >= vocab_size:
            raise ValueError("pruned_to_canon contains out-of-range canonical token ID")
        if len(np.unique(vmap_u32)) != pruned_vocab_size:
            raise ValueError("pruned_to_canon contains duplicate token IDs")
        vmap_bytes = vmap_u32.tobytes()
    else:
        flags &= ~Q4_VLOCR_FLAG_PRUNED_VOCAB_MAP
        vmap_bytes = b""

    if tok_pieces is not None:
        flags |= Q4_VLOCR_FLAG_HAS_TOK_TABLE
        tok_bytes = encode_tok_table(tok_pieces)
    else:
        flags &= ~Q4_VLOCR_FLAG_HAS_TOK_TABLE
        tok_bytes = b""

    # Layout metadata sections [4096 .. vit_data_off)
    vit_dir_off = Q4_VLOCR_HEADER_BYTES
    vit_dir_bytes = len(vit_tensors) * TENSOR_DESC_BYTES
    llm_dir_off = align_up(vit_dir_off + vit_dir_bytes, Q4_VLOCR_TENSOR_ALIGN)
    llm_dir_bytes = len(llm_tensors) * TENSOR_DESC_BYTES
    meta_cur = llm_dir_off + llm_dir_bytes

    if vmap_bytes:
        vocab_map_off = align_up(meta_cur, Q4_VLOCR_TENSOR_ALIGN)
        vocab_map_bytes = len(vmap_bytes)
        meta_cur = vocab_map_off + vocab_map_bytes
    else:
        vocab_map_off = 0
        vocab_map_bytes = 0

    if tok_bytes:
        tok_table_off = align_up(meta_cur, Q4_VLOCR_TENSOR_ALIGN)
        tok_table_bytes = len(tok_bytes)
        meta_cur = tok_table_off + tok_table_bytes
    else:
        tok_table_off = 0
        tok_table_bytes = 0

    # Separate 4096B page-aligned ViT and LLM data sections!
    vit_data_off = align_up(meta_cur, Q4_VLOCR_PAGE_ALIGN)

    def _plan_section(
        items: Sequence[tuple[int, int, int, int, int, int, tuple[int, ...], bytes]],
        start_off: int,
    ) -> tuple[list[bytes], list[int], int, int, dict[str, int]]:
        descs: list[bytes] = []
        offs: list[int] = []
        by_qt: dict[str, int] = {}
        cur = start_off
        sec_crc = 0
        for role_id, layer_id, qtype, tflags, rows, cols, dims, raw in items:
            exp = q4_vlocr_tensor_expected_bytes(qtype, rows, cols)
            if exp == 0 or len(raw) != exp:
                raise ValueError(
                    f"Tensor (role={role_id}, layer={layer_id}, qt={qtype}, {rows}x{cols}) "
                    f"len={len(raw)} != expected={exp}"
                )
            aligned = align_up(cur, Q4_VLOCR_TENSOR_ALIGN)
            if aligned > cur:
                sec_crc = crc32_ieee(b"\x00" * (aligned - cur), sec_crc)
                cur = aligned
            offs.append(cur)
            tcrc = crc32_ieee(raw) if compute_tensor_crc32 else 0
            eff_tf = int(tflags) | (Q4_VLOCR_TFLAG_HAS_CRC32 if compute_tensor_crc32 else 0)
            sec_crc = crc32_ieee(raw, sec_crc)
            d5 = list(dims[:5]) + [0] * max(0, 5 - len(dims))
            descs.append(
                struct.pack(
                    TENSOR_DESC_FMT,
                    int(role_id),
                    int(layer_id),
                    int(qtype),
                    eff_tf,
                    int(rows),
                    int(cols),
                    int(cur),
                    int(len(raw)),
                    int(tcrc),
                    int(d5[0]),
                    int(d5[1]),
                    int(d5[2]),
                    int(d5[3]),
                    int(d5[4]),
                )
            )
            qn = QTYPE_ID_TO_NAME.get(int(qtype), str(qtype))
            by_qt[qn] = by_qt.get(qn, 0) + len(raw)
            cur += len(raw)
        return descs, offs, cur, sec_crc, by_qt

    vit_descs, vit_offs, vit_end, vit_crc, vit_by_qt = _plan_section(vit_tensors, vit_data_off)
    vit_data_bytes = align_up(vit_end - vit_data_off, Q4_VLOCR_PAGE_ALIGN)
    if vit_end < vit_data_off + vit_data_bytes:
        vit_crc = crc32_ieee(b"\x00" * (vit_data_off + vit_data_bytes - vit_end), vit_crc)

    llm_data_off = vit_data_off + vit_data_bytes
    llm_descs, llm_offs, llm_end, _llm_crc, llm_by_qt = _plan_section(llm_tensors, llm_data_off)
    llm_data_bytes = llm_end - llm_data_off
    total_file_bytes = llm_end

    # Build exact directory/metadata buffer [vit_dir_off .. vit_data_off) for dir_crc32
    meta_buf = bytearray(vit_data_off - vit_dir_off)
    pos = 0
    for d in vit_descs:
        meta_buf[pos : pos + TENSOR_DESC_BYTES] = d
        pos += TENSOR_DESC_BYTES
    l_rel = llm_dir_off - vit_dir_off
    for i, d in enumerate(llm_descs):
        meta_buf[l_rel + i * TENSOR_DESC_BYTES : l_rel + (i + 1) * TENSOR_DESC_BYTES] = d
    if vmap_bytes:
        v_rel = vocab_map_off - vit_dir_off
        meta_buf[v_rel : v_rel + len(vmap_bytes)] = vmap_bytes
    if tok_bytes:
        t_rel = tok_table_off - vit_dir_off
        meta_buf[t_rel : t_rel + len(tok_bytes)] = tok_bytes
    dir_crc32 = crc32_ieee(meta_buf)

    # Stream full payload SHA-256 over [vit_data_off .. total_file_bytes)
    sha = hashlib.sha256()
    cur_sha = vit_data_off
    for (_, _, _, _, _, _, _, raw), off in zip(vit_tensors, vit_offs):
        if off > cur_sha:
            sha.update(b"\x00" * (off - cur_sha))
            cur_sha = off
        sha.update(raw)
        cur_sha += len(raw)
    if llm_data_off > cur_sha:
        sha.update(b"\x00" * (llm_data_off - cur_sha))
        cur_sha = llm_data_off
    for (_, _, _, _, _, _, _, raw), off in zip(llm_tensors, llm_offs):
        if off > cur_sha:
            sha.update(b"\x00" * (off - cur_sha))
            cur_sha = off
        sha.update(raw)
        cur_sha += len(raw)
    assert cur_sha == total_file_bytes
    payload_sha256 = sha.digest()

    mrope_sec = cfg.get("mrope_section", (11, 11, 10))
    img_mean = cfg.get("vit_image_mean", (0.5, 0.5, 0.5))
    img_std = cfg.get("vit_image_std", (0.5, 0.5, 0.5))

    hdr_prefix = struct.pack(
        HEADER_PREFIX_FMT,
        Q4_VLOCR_MAGIC,
        Q4_VLOCR_VERSION,
        Q4_VLOCR_HEADER_BYTES,
        flags,
        Q4_VLOCR_TENSOR_ALIGN,
        Q4_VLOCR_PAGE_ALIGN,
        int(cfg.get("model_family", Q4_VLOCR_FAMILY_GENERIC)),
        0,
        vit_depth,
        int(cfg["vit_hidden_size"]),
        int(cfg["vit_num_heads"]),
        int(cfg["vit_head_dim"]),
        int(cfg["vit_intermediate_size"]),
        int(cfg.get("vit_in_channels", 3)),
        int(cfg.get("vit_patch_size", 16)),
        int(cfg.get("vit_temporal_patch", 2)),
        int(cfg.get("vit_spatial_merge", 2)),
        int(cfg["vit_pos_grid_size"]),
        int(cfg["vit_num_pos_embed"]),
        int(cfg["vit_out_hidden_size"]),
        float(cfg.get("vit_norm_eps", 1e-6)),
        float(cfg.get("vit_rope_theta", 10000.0)),
        float(img_mean[0]),
        float(img_mean[1]),
        float(img_mean[2]),
        float(img_std[0]),
        float(img_std[1]),
        float(img_std[2]),
        int(cfg.get("img_min_pixels", 65536)),
        int(cfg.get("img_max_pixels", 1048576)),
        int(cfg["vit_merger_hidden_size"]),
        0,
        llm_num_layers,
        int(cfg["llm_hidden_size"]),
        int(cfg["llm_intermediate_size"]),
        vocab_size,
        pruned_vocab_size,
        int(cfg.get("max_context_len", 4096)),
        int(cfg["gqa_q_heads"]),
        int(cfg["gqa_kv_heads"]),
        int(cfg["gqa_head_dim"]),
        int(cfg["rope_rot_dim"]),
        float(cfg.get("llm_rope_theta", 10000000.0)),
        float(cfg.get("llm_rms_norm_eps", 1e-6)),
        int(mrope_sec[0]),
        int(mrope_sec[1]),
        int(mrope_sec[2]),
        int(cfg.get("mrope_interleaved", 1)),
        int(cfg["gdn_k_heads"]),
        int(cfg["gdn_v_heads"]),
        int(cfg["gdn_k_dim"]),
        int(cfg["gdn_v_dim"]),
        int(cfg.get("gdn_conv_kernel", 4)),
        int(cfg.get("full_attn_interval", 4)),
        int(cfg["gqa_layer_mask"]),
        0,
        0,
        int(cfg.get("bos_token_id", CANON_BOS_ID)),
        int(cfg.get("eos_token_id", CANON_EOS_ID)),
        int(cfg.get("pad_token_id", CANON_PAD_ID)),
        int(cfg.get("vision_start_token_id", CANON_VIS_START_ID)),
        int(cfg.get("vision_end_token_id", CANON_VIS_END_ID)),
        int(cfg.get("image_pad_token_id", CANON_IMG_PAD_ID)),
        int(cfg.get("video_pad_token_id", CANON_VID_PAD_ID)),
        int(cfg.get("im_start_token_id", CANON_IM_START_ID)),
        len(vit_tensors),
        len(llm_tensors),
        vit_dir_off,
        vit_dir_bytes,
        llm_dir_off,
        llm_dir_bytes,
        vocab_map_off,
        vocab_map_bytes,
        tok_table_off,
        tok_table_bytes,
        vit_data_off,
        vit_data_bytes,
        llm_data_off,
        llm_data_bytes,
        total_file_bytes,
        dir_crc32,
        vit_crc,
        payload_sha256,
        _pad_utf8(arch_name, 32),
        _pad_utf8(license_spdx, 32),
        _pad_utf8(quant_profile, 64),
    )
    assert len(hdr_prefix) == HEADER_CRC_OFF
    hdr_crc32 = crc32_ieee(hdr_prefix)
    header_full = (
        hdr_prefix
        + struct.pack("<I", hdr_crc32)
        + b"\x00" * (Q4_VLOCR_HEADER_BYTES - HEADER_CRC_OFF - 4)
    )
    assert len(header_full) == Q4_VLOCR_HEADER_BYTES

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    written = 0

    def _w(f: Any, b: bytes | bytearray) -> None:
        nonlocal written
        if b:
            f.write(b)
            written += len(b)

    def _pad(f: Any, target: int) -> None:
        if target < written:
            raise AssertionError(f"Section overlap: target={target} < written={written}")
        if target > written:
            _w(f, b"\x00" * (target - written))

    with tmp_path.open("wb") as f:
        _w(f, header_full)
        _w(f, meta_buf)
        assert written == vit_data_off
        for (_, _, _, _, _, _, _, raw), off in zip(vit_tensors, vit_offs):
            _pad(f, off)
            _w(f, raw)
        _pad(f, llm_data_off)
        for (_, _, _, _, _, _, _, raw), off in zip(llm_tensors, llm_offs):
            _pad(f, off)
            _w(f, raw)
    assert written == total_file_bytes
    os.replace(tmp_path, out_path)

    return {
        "out_path": str(out_path),
        "total_bytes": total_file_bytes,
        "total_mib": round(total_file_bytes / (1024.0 * 1024.0), 3),
        "vit_data_bytes": vit_data_bytes,
        "vit_mib": round(vit_data_bytes / (1024.0 * 1024.0), 3),
        "llm_data_bytes": llm_data_bytes,
        "llm_mib": round(llm_data_bytes / (1024.0 * 1024.0), 3),
        "vit_tensor_count": len(vit_tensors),
        "llm_tensor_count": len(llm_tensors),
        "header_crc32": f"0x{hdr_crc32:08x}",
        "dir_crc32": f"0x{dir_crc32:08x}",
        "vit_data_crc32": f"0x{vit_crc:08x}",
        "payload_sha256": payload_sha256.hex(),
        "flags": f"0x{flags:08x}",
        "gqa_layer_mask": f"0x{int(cfg['gqa_layer_mask']):08x}",
        "vit_bytes_by_qtype": vit_by_qt,
        "llm_bytes_by_qtype": llm_by_qt,
        "arch_name": arch_name,
        "license_spdx": license_spdx,
        "quant_profile": quant_profile,
    }


def verify_q4vlocr_file(
    path: Path,
    *,
    check_sha256: bool = True,
    check_tensor_crc32: bool = True,
) -> dict[str, Any]:
    """Fail-closed Q4VLOCR v1 verifier matching src_ocr/q4_vlocr.c."""
    p = Path(path)
    fsize = p.stat().st_size
    if fsize < Q4_VLOCR_HEADER_BYTES:
        raise ValueError(f"Q4VO file too small: {fsize} B")

    with p.open("rb") as f:
        hdr_raw = f.read(Q4_VLOCR_HEADER_BYTES)
        prefix = hdr_raw[:HEADER_CRC_OFF]
        hdr_crc_stored = struct.unpack_from("<I", hdr_raw, HEADER_CRC_OFF)[0]
        hdr_crc_calc = crc32_ieee(prefix)
        if hdr_crc_calc != hdr_crc_stored:
            raise ValueError(
                f"Header CRC32 mismatch: calc=0x{hdr_crc_calc:08x} stored=0x{hdr_crc_stored:08x}"
            )
        if any(hdr_raw[HEADER_CRC_OFF + 4 :]):
            raise ValueError("Non-zero bytes in reserved header padding")

        vals = struct.unpack(HEADER_PREFIX_FMT, prefix)
        (
            magic, version, header_bytes, flags, tensor_align, page_align, model_family, _rid0,
            vit_depth, vit_hidden, vit_heads, vit_hd, vit_ffn, vit_in_ch, vit_patch, vit_tpatch,
            vit_merge, vit_pos_grid, vit_num_pos, vit_out_h,
            vit_eps, vit_rope_theta, mean0, mean1, mean2, std0, std1, std2,
            img_min_px, img_max_px, vit_mh, _vr0,
            llm_layers, llm_hidden, llm_ffn, vocab_size, pruned_vocab, max_ctx,
            gqa_qh, gqa_kvh, gqa_hd, rope_rot,
            llm_rope_theta, llm_eps,
            mrope_t, mrope_h, mrope_w, mrope_inter,
            gdn_kh, gdn_vh, gdn_kd, gdn_vd, gdn_ck, full_attn_iv,
            gqa_mask, _lr0, _lr1,
            bos_id, eos_id, pad_id, vis_s_id, vis_e_id, img_p_id, vid_p_id, im_s_id,
            vit_tc, llm_tc,
            vit_dir_off, vit_dir_bytes, llm_dir_off, llm_dir_bytes,
            vmap_off, vmap_bytes, tok_off, tok_bytes,
            vit_data_off, vit_data_bytes, llm_data_off, llm_data_bytes, total_file_bytes,
            dir_crc_stored, vit_crc_stored,
            payload_sha_stored, arch_b, spdx_b, qprof_b,
        ) = vals

        if magic != Q4_VLOCR_MAGIC:
            raise ValueError(f"Bad magic: 0x{magic:08x}")
        if version != Q4_VLOCR_VERSION or header_bytes != Q4_VLOCR_HEADER_BYTES:
            raise ValueError(f"Unsupported version={version} header_bytes={header_bytes}")
        if tensor_align != Q4_VLOCR_TENSOR_ALIGN or page_align != Q4_VLOCR_PAGE_ALIGN:
            raise ValueError(f"Bad align: tensor={tensor_align} page={page_align}")
        if total_file_bytes != fsize:
            raise ValueError(f"File size mismatch: header={total_file_bytes} actual={fsize}")
        if not (1 <= vit_depth <= Q4_VLOCR_MAX_VIT_LAYERS) or not (1 <= llm_layers <= Q4_VLOCR_MAX_LLM_LAYERS):
            raise ValueError("Invalid layer depth")
        if vit_heads == 0 or vit_hd * vit_heads != vit_hidden or (vit_hd % 4) != 0:
            raise ValueError("Invalid ViT head geometry")
        if vit_in_ch != 3 or vit_merge != 2 or vit_pos_grid * vit_pos_grid != vit_num_pos:
            raise ValueError("Invalid ViT grid/merge geometry")
        if vit_out_h != llm_hidden:
            raise ValueError(f"ViT out_hidden {vit_out_h} != LLM hidden {llm_hidden}")
        if any(s <= 0.0 for s in (std0, std1, std2)):
            raise ValueError("Non-positive image std")
        if gqa_kvh == 0 or gqa_qh == 0 or (gqa_qh % gqa_kvh) != 0:
            raise ValueError("Invalid GQA heads")
        if (mrope_t + mrope_h + mrope_w) * 2 != rope_rot:
            raise ValueError("M-RoPE section sum mismatch with rope_rot_dim")
        if vit_data_off % page_align != 0 or llm_data_off % page_align != 0:
            raise ValueError("ViT/LLM data sections must be 4096B page-aligned")
        if vit_dir_off != Q4_VLOCR_HEADER_BYTES or vit_dir_bytes != vit_tc * TENSOR_DESC_BYTES:
            raise ValueError("Invalid ViT directory bounds")
        if llm_dir_off < vit_dir_off + vit_dir_bytes or llm_dir_bytes != llm_tc * TENSOR_DESC_BYTES:
            raise ValueError("Invalid LLM directory bounds")
        if vit_data_off < llm_dir_off + llm_dir_bytes:
            raise ValueError("ViT data overlaps metadata")
        if vit_data_off + vit_data_bytes > llm_data_off or llm_data_off + llm_data_bytes != total_file_bytes:
            raise ValueError("Invalid ViT/LLM section boundaries")

        f.seek(vit_dir_off)
        meta_raw = f.read(vit_data_off - vit_dir_off)
        if (flags & Q4_VLOCR_FLAG_HAS_DIR_CRC32) and crc32_ieee(meta_raw) != dir_crc_stored:
            raise ValueError("Directory/metadata CRC32 mismatch")

        def _parse_dir(off: int, count: int, sec_lo: int, sec_hi: int) -> dict[tuple[int, int], dict[str, Any]]:
            rel = off - vit_dir_off
            found: dict[tuple[int, int], dict[str, Any]] = {}
            spans: list[tuple[int, int, int, int]] = []
            for idx in range(count):
                rec = struct.unpack_from(TENSOR_DESC_FMT, meta_raw, rel + idx * TENSOR_DESC_BYTES)
                role_id, layer_id, qt, tf, rows, cols, foff, bsz, tcrc, d0, d1, d2, d3, d4 = rec
                if foff < sec_lo or foff + bsz > sec_hi or (foff % tensor_align) != 0:
                    raise ValueError(f"Tensor ({role_id},{layer_id}) out of section bounds or unaligned")
                exp = q4_vlocr_tensor_expected_bytes(qt, rows, cols)
                if exp == 0 or bsz != exp:
                    raise ValueError(f"Tensor ({role_id},{layer_id}) byte_size {bsz} != expected {exp}")
                key = (role_id, layer_id)
                if key in found:
                    raise ValueError(f"Duplicate tensor key {key}")
                found[key] = {
                    "role_id": role_id,
                    "layer_id": layer_id,
                    "qtype": qt,
                    "flags": tf,
                    "rows": rows,
                    "cols": cols,
                    "file_offset": foff,
                    "byte_size": bsz,
                    "crc32": tcrc,
                    "dims": (d0, d1, d2, d3, d4),
                }
                spans.append((foff, foff + bsz, role_id, layer_id))
            spans.sort()
            for a, b in zip(spans, spans[1:]):
                if b[0] < a[1]:
                    raise ValueError(f"Overlapping tensors ({a[2]},{a[3]}) and ({b[2]},{b[3]})")
            return found

        vit_map = _parse_dir(vit_dir_off, vit_tc, vit_data_off, vit_data_off + vit_data_bytes)
        llm_map = _parse_dir(llm_dir_off, llm_tc, llm_data_off, llm_data_off + llm_data_bytes)

        # Verify optional token table
        tok_count = 0
        if flags & Q4_VLOCR_FLAG_HAS_TOK_TABLE:
            if tok_off < llm_dir_off + llm_dir_bytes or tok_off + tok_bytes > vit_data_off:
                raise ValueError("Token table out of metadata bounds")
            tok_rel = tok_off - vit_dir_off
            tok_count = len(decode_tok_table(memoryview(meta_raw)[tok_rel : tok_rel + tok_bytes]))

        # Check all required ViT tensors
        patch_summed = (flags & Q4_VLOCR_FLAG_VIT_PATCH_SUMMED) != 0
        patch_k = vit_in_ch * (1 if patch_summed else vit_tpatch) * vit_patch * vit_patch
        post_norm = (flags & Q4_VLOCR_FLAG_VIT_POST_NORM) != 0
        mi = vit_hidden * vit_merge * vit_merge

        def _req(tbl: dict[tuple[int, int], dict[str, Any]], role: int, layer: int, r: int, c: int) -> None:
            ent = tbl.get((role, layer))
            if ent is None:
                raise ValueError(f"Missing required tensor role={role} layer={layer}")
            if ent["rows"] != r or ent["cols"] != c:
                raise ValueError(
                    f"Shape mismatch role={role} layer={layer}: got ({ent['rows']},{ent['cols']}), exp ({r},{c})"
                )

        _req(vit_map, Q4_VLOCR_ROLE_VIT_PATCH_W, -1, vit_hidden, patch_k)
        _req(vit_map, Q4_VLOCR_ROLE_VIT_PATCH_B, -1, vit_hidden, 1)
        _req(vit_map, Q4_VLOCR_ROLE_VIT_POS_W, -1, vit_num_pos, vit_hidden)
        for l in range(vit_depth):
            _req(vit_map, Q4_VLOCR_ROLE_VIT_NORM1_W, l, vit_hidden, 1)
            _req(vit_map, Q4_VLOCR_ROLE_VIT_NORM1_B, l, vit_hidden, 1)
            _req(vit_map, Q4_VLOCR_ROLE_VIT_QKV_W, l, 3 * vit_hidden, vit_hidden)
            _req(vit_map, Q4_VLOCR_ROLE_VIT_QKV_B, l, 3 * vit_hidden, 1)
            _req(vit_map, Q4_VLOCR_ROLE_VIT_PROJ_W, l, vit_hidden, vit_hidden)
            _req(vit_map, Q4_VLOCR_ROLE_VIT_PROJ_B, l, vit_hidden, 1)
            _req(vit_map, Q4_VLOCR_ROLE_VIT_NORM2_W, l, vit_hidden, 1)
            _req(vit_map, Q4_VLOCR_ROLE_VIT_NORM2_B, l, vit_hidden, 1)
            _req(vit_map, Q4_VLOCR_ROLE_VIT_FC1_W, l, vit_ffn, vit_hidden)
            _req(vit_map, Q4_VLOCR_ROLE_VIT_FC1_B, l, vit_ffn, 1)
            _req(vit_map, Q4_VLOCR_ROLE_VIT_FC2_W, l, vit_hidden, vit_ffn)
            _req(vit_map, Q4_VLOCR_ROLE_VIT_FC2_B, l, vit_hidden, 1)
        _req(vit_map, Q4_VLOCR_ROLE_VIT_M_NORM_W, -1, mi if post_norm else vit_hidden, 1)
        _req(vit_map, Q4_VLOCR_ROLE_VIT_M_NORM_B, -1, mi if post_norm else vit_hidden, 1)
        _req(vit_map, Q4_VLOCR_ROLE_VIT_M_FC1_W, -1, vit_mh, mi)
        _req(vit_map, Q4_VLOCR_ROLE_VIT_M_FC1_B, -1, vit_mh, 1)
        _req(vit_map, Q4_VLOCR_ROLE_VIT_M_FC2_W, -1, vit_out_h, vit_mh)
        _req(vit_map, Q4_VLOCR_ROLE_VIT_M_FC2_B, -1, vit_out_h, 1)

        # Check all required LLM tensors (driven by gqa_layer_mask!)
        c_ssm = 2 * gdn_kh * gdn_kd + gdn_vh * gdn_vd
        v_dim = gdn_vh * gdn_vd
        gqa_gated = (flags & Q4_VLOCR_FLAG_GQA_GATED) != 0
        gqa_qkn = (flags & Q4_VLOCR_FLAG_GQA_QK_NORM) != 0
        q_rows = gqa_qh * gqa_hd * (2 if gqa_gated else 1)

        _req(llm_map, Q4_VLOCR_ROLE_LLM_TOKEN_EMBD, -1, pruned_vocab, llm_hidden)
        _req(llm_map, Q4_VLOCR_ROLE_LLM_OUTPUT_NORM, -1, llm_hidden, 1)
        if (Q4_VLOCR_ROLE_LLM_LM_HEAD, -1) in llm_map:
            _req(llm_map, Q4_VLOCR_ROLE_LLM_LM_HEAD, -1, pruned_vocab, llm_hidden)
        elif (flags & Q4_VLOCR_FLAG_TIED_EMBED) == 0:
            raise ValueError("Missing LM_HEAD and TIED_EMBED flag not set")

        n_gdn = 0
        n_gqa = 0
        for l in range(llm_layers):
            _req(llm_map, Q4_VLOCR_ROLE_LLM_ATTN_NORM, l, llm_hidden, 1)
            _req(llm_map, Q4_VLOCR_ROLE_LLM_FFN_NORM, l, llm_hidden, 1)
            _req(llm_map, Q4_VLOCR_ROLE_LLM_FFN_GATE, l, llm_ffn, llm_hidden)
            _req(llm_map, Q4_VLOCR_ROLE_LLM_FFN_UP, l, llm_ffn, llm_hidden)
            _req(llm_map, Q4_VLOCR_ROLE_LLM_FFN_DOWN, l, llm_hidden, llm_ffn)
            if not layer_is_gqa(l, gqa_mask, full_attn_iv):
                n_gdn += 1
                _req(llm_map, Q4_VLOCR_ROLE_LLM_GDN_QKV, l, c_ssm, llm_hidden)
                _req(llm_map, Q4_VLOCR_ROLE_LLM_GDN_GATE, l, v_dim, llm_hidden)
                _req(llm_map, Q4_VLOCR_ROLE_LLM_GDN_BETA, l, gdn_vh, llm_hidden)
                _req(llm_map, Q4_VLOCR_ROLE_LLM_GDN_ALPHA, l, gdn_vh, llm_hidden)
                _req(llm_map, Q4_VLOCR_ROLE_LLM_GDN_CONV1D, l, c_ssm, gdn_ck)
                _req(llm_map, Q4_VLOCR_ROLE_LLM_GDN_SSM_A, l, gdn_vh, 1)
                _req(llm_map, Q4_VLOCR_ROLE_LLM_GDN_DT_BIAS, l, gdn_vh, 1)
                _req(llm_map, Q4_VLOCR_ROLE_LLM_GDN_NORM, l, gdn_vd, 1)
                _req(llm_map, Q4_VLOCR_ROLE_LLM_GDN_OUT, l, llm_hidden, v_dim)
            else:
                n_gqa += 1
                _req(llm_map, Q4_VLOCR_ROLE_LLM_GQA_Q, l, q_rows, llm_hidden)
                _req(llm_map, Q4_VLOCR_ROLE_LLM_GQA_K, l, gqa_kvh * gqa_hd, llm_hidden)
                _req(llm_map, Q4_VLOCR_ROLE_LLM_GQA_V, l, gqa_kvh * gqa_hd, llm_hidden)
                _req(llm_map, Q4_VLOCR_ROLE_LLM_GQA_O, l, llm_hidden, gqa_qh * gqa_hd)
                if gqa_qkn:
                    _req(llm_map, Q4_VLOCR_ROLE_LLM_GQA_Q_NORM, l, gqa_hd, 1)
                    _req(llm_map, Q4_VLOCR_ROLE_LLM_GQA_K_NORM, l, gqa_hd, 1)

        if check_tensor_crc32:
            for tbl in (vit_map, llm_map):
                for ent in tbl.values():
                    if ent["flags"] & Q4_VLOCR_TFLAG_HAS_CRC32:
                        f.seek(ent["file_offset"])
                        raw = f.read(ent["byte_size"])
                        if crc32_ieee(raw) != ent["crc32"]:
                            raise ValueError(
                                f"Tensor CRC32 mismatch role={ent['role_id']} layer={ent['layer_id']}"
                            )

        sha_ok = False
        if check_sha256 and (flags & Q4_VLOCR_FLAG_HAS_PAYLOAD_SHA256):
            sha = hashlib.sha256()
            f.seek(vit_data_off)
            rem = total_file_bytes - vit_data_off
            while rem > 0:
                chunk = f.read(min(rem, 1 << 20))
                if not chunk:
                    raise ValueError("Unexpected EOF during payload SHA-256 verification")
                sha.update(chunk)
                rem -= len(chunk)
            if sha.digest() != payload_sha_stored:
                raise ValueError("Payload SHA-256 mismatch")
            sha_ok = True

    return {
        "verified": True,
        "sha256_verified": sha_ok,
        "total_bytes": total_file_bytes,
        "vit_depth": vit_depth,
        "vit_hidden_size": vit_hidden,
        "vit_data_off": vit_data_off,
        "vit_data_bytes": vit_data_bytes,
        "llm_data_off": llm_data_off,
        "llm_data_bytes": llm_data_bytes,
        "llm_num_layers": llm_layers,
        "gdn_layers": n_gdn,
        "gqa_layers": n_gqa,
        "gqa_layer_mask": gqa_mask,
        "vocab_size": vocab_size,
        "pruned_vocab_size": pruned_vocab,
        "tok_count": tok_count,
        "flags": flags,
        "model_family": model_family,
        "arch_name": arch_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
        "license_spdx": spdx_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
        "quant_profile": qprof_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
        "eos_token_id": eos_id,
        "image_pad_token_id": img_p_id,
    }


# =============================================================================
# 6. HuggingFace Qwen3.5-VL OCR Checkpoint -> Q4VLOCR v1 Converter
#    Supports OvisOCR3 (24L), Nuqta-Arabic-OCR-0.8B (26L), LightOnOCR-3-0.8B!
# =============================================================================

def parse_hf_vlocr_config(config_path: Path) -> dict[str, Any]:
    """Parse HF Qwen3_5ForConditionalGeneration `config.json` (OvisOCR3 / Nuqta / LightOnOCR3)."""
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    vc = raw.get("vision_config", {})
    tc = raw.get("text_config", raw)

    def _int_or(v: Any, default: int) -> int:
        if isinstance(v, list) and v:
            v = v[0]
        return default if v is None else int(v)

    vit_depth = _int_or(vc.get("depth"), 12)
    vit_hidden = _int_or(vc.get("hidden_size"), 768)
    vit_heads = _int_or(vc.get("num_heads"), 12)
    vit_hd = vit_hidden // vit_heads
    vit_ffn = _int_or(vc.get("intermediate_size"), 3072)
    vit_in_ch = _int_or(vc.get("in_channels"), 3)
    vit_patch = _int_or(vc.get("patch_size"), 16)
    vit_tpatch = _int_or(vc.get("temporal_patch_size"), 2)
    vit_merge = _int_or(vc.get("spatial_merge_size"), 2)
    vit_num_pos = _int_or(vc.get("num_position_embeddings"), 2304)
    vit_pos_grid = int(round(vit_num_pos ** 0.5))
    vit_out_h = _int_or(vc.get("out_hidden_size"), _int_or(tc.get("hidden_size"), 1024))
    vit_mh = vit_hidden * vit_merge * vit_merge

    llm_layers = _int_or(tc.get("num_hidden_layers"), 24)
    llm_hidden = _int_or(tc.get("hidden_size"), 1024)
    llm_ffn = _int_or(tc.get("intermediate_size"), 3584)
    vocab_size = _int_or(tc.get("vocab_size"), 248320)
    max_ctx = _int_or(tc.get("max_position_embeddings"), 262144)

    gqa_qh = _int_or(tc.get("num_attention_heads"), 8)
    gqa_kvh = _int_or(tc.get("num_key_value_heads"), 2)
    gqa_hd = _int_or(tc.get("head_dim"), llm_hidden // gqa_qh)

    rope_p = tc.get("rope_parameters", {}) or {}
    llm_rope_theta = float(rope_p.get("rope_theta", tc.get("rope_theta", 10000000.0)))
    partial_rot = float(rope_p.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
    rope_rot = int(round(gqa_hd * partial_rot))
    if rope_rot <= 0 or (rope_rot & 1) != 0:
        rope_rot = gqa_hd
    mrope_sec = rope_p.get("mrope_section")
    if isinstance(mrope_sec, list) and len(mrope_sec) == 3 and sum(int(x) for x in mrope_sec) * 2 == rope_rot:
        mrope_tuple = (int(mrope_sec[0]), int(mrope_sec[1]), int(mrope_sec[2]))
    else:
        half = rope_rot // 2
        t_s = (half + 2) // 3
        h_s = (half + 1) // 3
        w_s = half - t_s - h_s
        mrope_tuple = (t_s, h_s, w_s)

    llm_eps = float(tc.get("rms_norm_eps", 1e-6))
    gdn_kh = _int_or(tc.get("linear_num_key_heads"), 16)
    gdn_vh = _int_or(tc.get("linear_num_value_heads"), 16)
    gdn_kd = _int_or(tc.get("linear_key_head_dim"), 128)
    gdn_vd = _int_or(tc.get("linear_value_head_dim"), 128)
    gdn_ck = _int_or(tc.get("linear_conv_kernel_dim"), 4)
    full_attn_iv = _int_or(tc.get("full_attention_interval"), 4)

    layer_types = tc.get("layer_types")
    gqa_mask = 0
    if isinstance(layer_types, list) and len(layer_types) == llm_layers:
        for idx, lt in enumerate(layer_types):
            if lt == "full_attention":
                gqa_mask |= 1 << idx
    else:
        for idx in range(llm_layers):
            if full_attn_iv > 0 and ((idx + 1) % full_attn_iv) == 0:
                gqa_mask |= 1 << idx

    tie_emb = bool(tc.get("tie_word_embeddings", raw.get("tie_word_embeddings", True)))
    attn_gate = bool(tc.get("attn_output_gate", True))

    eos_id = _int_or(tc.get("eos_token_id", raw.get("eos_token_id")), CANON_EOS_ID)
    bos_id = _int_or(tc.get("bos_token_id", raw.get("bos_token_id")), CANON_BOS_ID)
    pad_id = _int_or(tc.get("pad_token_id", raw.get("pad_token_id")), eos_id)
    vis_s_id = _int_or(raw.get("vision_start_token_id"), CANON_VIS_START_ID)
    vis_e_id = _int_or(raw.get("vision_end_token_id"), CANON_VIS_END_ID)
    img_p_id = _int_or(raw.get("image_token_id"), CANON_IMG_PAD_ID)
    vid_p_id = _int_or(raw.get("video_token_id"), CANON_VID_PAD_ID)

    # Infer canonical family from layer geometry
    if llm_layers == 26 and gqa_mask == NUQTA_08B_GQA_MASK:
        family = Q4_VLOCR_FAMILY_NUQTA_ARABIC
    elif llm_layers == 24 and gqa_mask == OVISOCR3_GQA_MASK:
        family = Q4_VLOCR_FAMILY_OVISOCR3
    else:
        family = Q4_VLOCR_FAMILY_GENERIC

    return {
        "model_family": family,
        "vit_depth": vit_depth,
        "vit_hidden_size": vit_hidden,
        "vit_num_heads": vit_heads,
        "vit_head_dim": vit_hd,
        "vit_intermediate_size": vit_ffn,
        "vit_in_channels": vit_in_ch,
        "vit_patch_size": vit_patch,
        "vit_temporal_patch": vit_tpatch,
        "vit_spatial_merge": vit_merge,
        "vit_pos_grid_size": vit_pos_grid,
        "vit_num_pos_embed": vit_num_pos,
        "vit_out_hidden_size": vit_out_h,
        "vit_merger_hidden_size": vit_mh,
        "vit_norm_eps": 1e-6,
        "vit_rope_theta": 10000.0,
        "vit_image_mean": (0.5, 0.5, 0.5),
        "vit_image_std": (0.5, 0.5, 0.5),
        "img_min_pixels": 65536,
        "img_max_pixels": 1048576,
        "llm_num_layers": llm_layers,
        "llm_hidden_size": llm_hidden,
        "llm_intermediate_size": llm_ffn,
        "vocab_size": vocab_size,
        "max_context_len": max_ctx,
        "gqa_q_heads": gqa_qh,
        "gqa_kv_heads": gqa_kvh,
        "gqa_head_dim": gqa_hd,
        "rope_rot_dim": rope_rot,
        "llm_rope_theta": llm_rope_theta,
        "llm_rms_norm_eps": llm_eps,
        "mrope_section": mrope_tuple,
        "mrope_interleaved": 1 if rope_p.get("mrope_interleaved", True) else 0,
        "gdn_k_heads": gdn_kh,
        "gdn_v_heads": gdn_vh,
        "gdn_k_dim": gdn_kd,
        "gdn_v_dim": gdn_vd,
        "gdn_conv_kernel": gdn_ck,
        "full_attn_interval": full_attn_iv,
        "gqa_layer_mask": gqa_mask,
        "tie_word_embeddings": tie_emb,
        "attn_output_gate": attn_gate,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "vision_start_token_id": vis_s_id,
        "vision_end_token_id": vis_e_id,
        "image_pad_token_id": img_p_id,
        "video_pad_token_id": vid_p_id,
        "im_start_token_id": bos_id,
    }


def _detect_prefixes(store: SafetensorsStore) -> tuple[str, str]:
    vis_pfx = ""
    for p in ("model.visual.", "visual."):
        if store.has(f"{p}patch_embed.proj.weight"):
            vis_pfx = p
            break
    if not vis_pfx:
        raise KeyError("Could not locate '*visual.patch_embed.proj.weight' in checkpoint")
    lm_pfx = ""
    for p in ("model.language_model.", "model.language_model.model.", "language_model.model.", "model.", ""):
        if store.has(f"{p}embed_tokens.weight"):
            lm_pfx = p
            break
    if not store.has(f"{lm_pfx}embed_tokens.weight"):
        raise KeyError("Could not locate '*embed_tokens.weight' in checkpoint")
    return vis_pfx, lm_pfx


def pack_hf_to_q4vlocr(
    model_dir: Path,
    out_path: Path,
    *,
    vit_qtype_name: str = "q8_0",
    llm_body_qtype_name: str = "w4_g64",
    llm_head_qtype_name: str = "w4_g64",
    embed_tok_table: bool = True,
    fold_rmsnorm_plus_one: bool = False,
    rmsnorm_plus_one: bool = True,
    pre_sum_vit_patch: bool = True,
    arch_name: str | None = None,
    license_spdx: str = "Apache-2.0",
) -> dict[str, Any]:
    """Pack a HuggingFace `OvisOCR3` / `Nuqta-Arabic-OCR-0.8B` / `LightOnOCR-3` directory into `.q4vo`."""
    model_dir = Path(model_dir)
    cfg = parse_hf_vlocr_config(model_dir / "config.json")
    store = SafetensorsStore(model_dir)
    vpfx, lpfx = _detect_prefixes(store)

    vit_qt = QTYPE_NAME_TO_ID[vit_qtype_name.lower()]
    body_qt = QTYPE_NAME_TO_ID[llm_body_qtype_name.lower()]
    head_qt = QTYPE_NAME_TO_ID[llm_head_qtype_name.lower()]
    ba_qt = Q4_VLOCR_QT_F32 if body_qt == Q4_VLOCR_QT_F32 else Q4_VLOCR_QT_Q8_ROW

    # ViT dims
    vd = cfg["vit_depth"]
    vh = cfg["vit_hidden_size"]
    vffn = cfg["vit_intermediate_size"]
    vpatch = cfg["vit_patch_size"]
    vtpatch = cfg["vit_temporal_patch"]
    vpos = cfg["vit_num_pos_embed"]
    vmi = vh * cfg["vit_spatial_merge"] * cfg["vit_spatial_merge"]
    vmh = cfg["vit_merger_hidden_size"]
    vout = cfg["vit_out_hidden_size"]

    # LLM dims
    nl = cfg["llm_num_layers"]
    H = cfg["llm_hidden_size"]
    I = cfg["llm_intermediate_size"]
    V = cfg["vocab_size"]
    HK, HV = cfg["gdn_k_heads"], cfg["gdn_v_heads"]
    DK, DV, CK = cfg["gdn_k_dim"], cfg["gdn_v_dim"], cfg["gdn_conv_kernel"]
    C_ssm = 2 * HK * DK + HV * DV
    V_dim = HV * DV
    NQ, NKV, HD = cfg["gqa_q_heads"], cfg["gqa_kv_heads"], cfg["gqa_head_dim"]

    # Detect merger norm pre/post & GQA gating/QK-norm from actual tensor shapes
    mn_shape = store.shape(f"{vpfx}merger.norm.weight")
    vit_post_norm = mn_shape[0] == vmi

    first_gqa = next(
        (l for l in range(nl) if layer_is_gqa(l, cfg["gqa_layer_mask"], cfg["full_attn_interval"])),
        None,
    )
    gqa_gated = cfg["attn_output_gate"]
    gqa_qkn = False
    if first_gqa is not None:
        qs = store.shape(f"{lpfx}layers.{first_gqa}.self_attn.q_proj.weight")
        gqa_gated = qs[0] == NQ * HD * 2
        gqa_qkn = (
            store.has(f"{lpfx}layers.{first_gqa}.self_attn.q_norm.weight")
            and store.has(f"{lpfx}layers.{first_gqa}.self_attn.k_norm.weight")
        )

    has_lm_head = store.has("lm_head.weight") or store.has(f"{lpfx}lm_head.weight")
    lm_head_key = "lm_head.weight" if store.has("lm_head.weight") else f"{lpfx}lm_head.weight"
    use_tied = (not has_lm_head) and cfg["tie_word_embeddings"]

    flags = Q4_VLOCR_FLAG_HAS_PAYLOAD_SHA256 | Q4_VLOCR_FLAG_HAS_DIR_CRC32 | Q4_VLOCR_FLAG_HAS_TENSOR_CRC32
    if rmsnorm_plus_one and not fold_rmsnorm_plus_one:
        flags |= Q4_VLOCR_FLAG_RMSNORM_PLUS_ONE
    if gqa_gated:
        flags |= Q4_VLOCR_FLAG_GQA_GATED
    if gqa_qkn:
        flags |= Q4_VLOCR_FLAG_GQA_QK_NORM
    if use_tied:
        flags |= Q4_VLOCR_FLAG_TIED_EMBED
    if vit_post_norm:
        flags |= Q4_VLOCR_FLAG_VIT_POST_NORM
    if pre_sum_vit_patch:
        flags |= Q4_VLOCR_FLAG_VIT_PATCH_SUMMED

    vit_out: list[tuple[int, int, int, int, int, int, tuple[int, ...], bytes]] = []
    llm_out: list[tuple[int, int, int, int, int, int, tuple[int, ...], bytes]] = []

    def _add(
        dst: list[tuple[int, int, int, int, int, int, tuple[int, ...], bytes]],
        role: int,
        layer: int,
        qt: int,
        arr: np.ndarray,
        rows: int,
        cols: int,
        tag: str,
        dims: tuple[int, ...] | None = None,
    ) -> None:
        raw, tf = encode_tensor(arr, qt, rows, cols, name=tag)
        dst.append((role, layer, qt, tf, rows, cols, dims if dims is not None else (rows, cols), raw))

    # --- 1. Pack ViT section (12L ViT, Q8_0 for 2D linear mats, F16 for pos_embed, F32 for norms/biases) ---
    pw = store.read_f32(f"{vpfx}patch_embed.proj.weight")  # [vh, 3, pt, P, P]
    if pre_sum_vit_patch:
        if pw.ndim == 5 and pw.shape[2] == 2:
            pw_still = (pw[:, :, 0, :, :] + pw[:, :, 1, :, :]).reshape(vh, 3 * vpatch * vpatch)
        else:
            pw_still = pw.reshape(vh, 3 * vpatch * vpatch)
        _add(
            vit_out, Q4_VLOCR_ROLE_VIT_PATCH_W, -1, Q4_VLOCR_QT_F32, pw_still,
            vh, 3 * vpatch * vpatch, "vit.patch_w", dims=(vh, 3, 1, vpatch, vpatch),
        )
    else:
        pk = 3 * vtpatch * vpatch * vpatch
        _add(
            vit_out, Q4_VLOCR_ROLE_VIT_PATCH_W, -1, Q4_VLOCR_QT_F32, pw.reshape(vh, pk),
            vh, pk, "vit.patch_w", dims=(vh, 3, vtpatch, vpatch, vpatch),
        )
    _add(vit_out, Q4_VLOCR_ROLE_VIT_PATCH_B, -1, Q4_VLOCR_QT_F32, store.read_f32(f"{vpfx}patch_embed.proj.bias"), vh, 1, "vit.patch_b", dims=(vh,))
    pos_qt = Q4_VLOCR_QT_F32 if vit_qt == Q4_VLOCR_QT_F32 else Q4_VLOCR_QT_F16
    _add(vit_out, Q4_VLOCR_ROLE_VIT_POS_W, -1, pos_qt, store.read_f32(f"{vpfx}pos_embed.weight"), vpos, vh, "vit.pos_w")

    for l in range(vd):
        bp = f"{vpfx}blocks.{l}."
        _add(vit_out, Q4_VLOCR_ROLE_VIT_NORM1_W, l, Q4_VLOCR_QT_F32, store.read_f32(f"{bp}norm1.weight"), vh, 1, f"vit.L{l}.n1w", dims=(vh,))
        _add(vit_out, Q4_VLOCR_ROLE_VIT_NORM1_B, l, Q4_VLOCR_QT_F32, store.read_f32(f"{bp}norm1.bias"), vh, 1, f"vit.L{l}.n1b", dims=(vh,))
        _add(vit_out, Q4_VLOCR_ROLE_VIT_QKV_W, l, vit_qt, store.read_f32(f"{bp}attn.qkv.weight"), 3 * vh, vh, f"vit.L{l}.qkv_w")
        _add(vit_out, Q4_VLOCR_ROLE_VIT_QKV_B, l, Q4_VLOCR_QT_F32, store.read_f32(f"{bp}attn.qkv.bias"), 3 * vh, 1, f"vit.L{l}.qkv_b", dims=(3 * vh,))
        _add(vit_out, Q4_VLOCR_ROLE_VIT_PROJ_W, l, vit_qt, store.read_f32(f"{bp}attn.proj.weight"), vh, vh, f"vit.L{l}.proj_w")
        _add(vit_out, Q4_VLOCR_ROLE_VIT_PROJ_B, l, Q4_VLOCR_QT_F32, store.read_f32(f"{bp}attn.proj.bias"), vh, 1, f"vit.L{l}.proj_b", dims=(vh,))
        _add(vit_out, Q4_VLOCR_ROLE_VIT_NORM2_W, l, Q4_VLOCR_QT_F32, store.read_f32(f"{bp}norm2.weight"), vh, 1, f"vit.L{l}.n2w", dims=(vh,))
        _add(vit_out, Q4_VLOCR_ROLE_VIT_NORM2_B, l, Q4_VLOCR_QT_F32, store.read_f32(f"{bp}norm2.bias"), vh, 1, f"vit.L{l}.n2b", dims=(vh,))
        _add(vit_out, Q4_VLOCR_ROLE_VIT_FC1_W, l, vit_qt, store.read_f32(f"{bp}mlp.linear_fc1.weight"), vffn, vh, f"vit.L{l}.fc1_w")
        _add(vit_out, Q4_VLOCR_ROLE_VIT_FC1_B, l, Q4_VLOCR_QT_F32, store.read_f32(f"{bp}mlp.linear_fc1.bias"), vffn, 1, f"vit.L{l}.fc1_b", dims=(vffn,))
        _add(vit_out, Q4_VLOCR_ROLE_VIT_FC2_W, l, vit_qt, store.read_f32(f"{bp}mlp.linear_fc2.weight"), vh, vffn, f"vit.L{l}.fc2_w")
        _add(vit_out, Q4_VLOCR_ROLE_VIT_FC2_B, l, Q4_VLOCR_QT_F32, store.read_f32(f"{bp}mlp.linear_fc2.bias"), vh, 1, f"vit.L{l}.fc2_b", dims=(vh,))

    mn_dim = vmi if vit_post_norm else vh
    _add(vit_out, Q4_VLOCR_ROLE_VIT_M_NORM_W, -1, Q4_VLOCR_QT_F32, store.read_f32(f"{vpfx}merger.norm.weight"), mn_dim, 1, "vit.m.nw", dims=(mn_dim,))
    _add(vit_out, Q4_VLOCR_ROLE_VIT_M_NORM_B, -1, Q4_VLOCR_QT_F32, store.read_f32(f"{vpfx}merger.norm.bias"), mn_dim, 1, "vit.m.nb", dims=(mn_dim,))
    _add(vit_out, Q4_VLOCR_ROLE_VIT_M_FC1_W, -1, vit_qt, store.read_f32(f"{vpfx}merger.linear_fc1.weight"), vmh, vmi, "vit.m.fc1_w")
    _add(vit_out, Q4_VLOCR_ROLE_VIT_M_FC1_B, -1, Q4_VLOCR_QT_F32, store.read_f32(f"{vpfx}merger.linear_fc1.bias"), vmh, 1, "vit.m.fc1_b", dims=(vmh,))
    _add(vit_out, Q4_VLOCR_ROLE_VIT_M_FC2_W, -1, vit_qt, store.read_f32(f"{vpfx}merger.linear_fc2.weight"), vout, vmh, "vit.m.fc2_w")
    _add(vit_out, Q4_VLOCR_ROLE_VIT_M_FC2_B, -1, Q4_VLOCR_QT_F32, store.read_f32(f"{vpfx}merger.linear_fc2.bias"), vout, 1, "vit.m.fc2_b", dims=(vout,))

    # --- 2. Pack LLM section (24L OvisOCR3 / 26L Nuqta / arbitrary gqa_layer_mask!) ---
    def _norm(key: str, *, is_gdn_norm: bool = False) -> np.ndarray:
        w = store.read_f32(key).reshape(-1)
        if rmsnorm_plus_one and fold_rmsnorm_plus_one and not is_gdn_norm:
            w = (w + np.float32(1.0)).astype(np.float32)
        return w

    emb_mat = store.read_f32(f"{lpfx}embed_tokens.weight")
    _add(llm_out, Q4_VLOCR_ROLE_LLM_TOKEN_EMBD, -1, head_qt, emb_mat, V, H, "llm.token_embd")
    _add(llm_out, Q4_VLOCR_ROLE_LLM_OUTPUT_NORM, -1, Q4_VLOCR_QT_F32, _norm(f"{lpfx}norm.weight"), H, 1, "llm.output_norm", dims=(H,))
    if not use_tied:
        lm_mat = store.read_f32(lm_head_key) if has_lm_head else emb_mat
        _add(llm_out, Q4_VLOCR_ROLE_LLM_LM_HEAD, -1, head_qt, lm_mat, V, H, "llm.lm_head")

    q_rows = NQ * HD * (2 if gqa_gated else 1)
    for l in range(nl):
        lp = f"{lpfx}layers.{l}."
        is_gqa = layer_is_gqa(l, cfg["gqa_layer_mask"], cfg["full_attn_interval"])
        _add(llm_out, Q4_VLOCR_ROLE_LLM_ATTN_NORM, l, Q4_VLOCR_QT_F32, _norm(f"{lp}input_layernorm.weight"), H, 1, f"llm.L{l}.an", dims=(H,))
        _add(llm_out, Q4_VLOCR_ROLE_LLM_FFN_NORM, l, Q4_VLOCR_QT_F32, _norm(f"{lp}post_attention_layernorm.weight"), H, 1, f"llm.L{l}.fn", dims=(H,))
        _add(llm_out, Q4_VLOCR_ROLE_LLM_FFN_GATE, l, body_qt, store.read_f32(f"{lp}mlp.gate_proj.weight"), I, H, f"llm.L{l}.fg")
        _add(llm_out, Q4_VLOCR_ROLE_LLM_FFN_UP, l, body_qt, store.read_f32(f"{lp}mlp.up_proj.weight"), I, H, f"llm.L{l}.fu")
        _add(llm_out, Q4_VLOCR_ROLE_LLM_FFN_DOWN, l, body_qt, store.read_f32(f"{lp}mlp.down_proj.weight"), H, I, f"llm.L{l}.fd")

        if not is_gqa:
            gp = f"{lp}linear_attn."
            if store.has(f"{gp}in_proj_qkv.weight"):
                qkv_w = store.read_f32(f"{gp}in_proj_qkv.weight")
            else:
                qkv_w = np.concatenate(
                    [store.read_f32(f"{gp}q_proj.weight"), store.read_f32(f"{gp}k_proj.weight"), store.read_f32(f"{gp}v_proj.weight")],
                    axis=0,
                )
            _add(llm_out, Q4_VLOCR_ROLE_LLM_GDN_QKV, l, body_qt, qkv_w, C_ssm, H, f"llm.L{l}.gdn_qkv")
            _add(llm_out, Q4_VLOCR_ROLE_LLM_GDN_GATE, l, body_qt, store.read_f32(f"{gp}in_proj_z.weight"), V_dim, H, f"llm.L{l}.gdn_z")
            _add(llm_out, Q4_VLOCR_ROLE_LLM_GDN_BETA, l, ba_qt, store.read_f32(f"{gp}in_proj_b.weight"), HV, H, f"llm.L{l}.gdn_b")
            _add(llm_out, Q4_VLOCR_ROLE_LLM_GDN_ALPHA, l, ba_qt, store.read_f32(f"{gp}in_proj_a.weight"), HV, H, f"llm.L{l}.gdn_a")
            conv_w = store.read_f32(f"{gp}conv1d.weight")
            if conv_w.ndim == 3 and conv_w.shape[1] == 1:
                conv_w = conv_w[:, 0, :]
            _add(llm_out, Q4_VLOCR_ROLE_LLM_GDN_CONV1D, l, Q4_VLOCR_QT_F32, conv_w, C_ssm, CK, f"llm.L{l}.gdn_c")
            a_log = store.read_f32(f"{gp}A_log").reshape(-1)
            ssm_a = (-np.exp(a_log.astype(np.float64))).astype(np.float32)
            _add(llm_out, Q4_VLOCR_ROLE_LLM_GDN_SSM_A, l, Q4_VLOCR_QT_F32, ssm_a, HV, 1, f"llm.L{l}.gdn_sa", dims=(HV,))
            _add(llm_out, Q4_VLOCR_ROLE_LLM_GDN_DT_BIAS, l, Q4_VLOCR_QT_F32, store.read_f32(f"{gp}dt_bias").reshape(-1), HV, 1, f"llm.L{l}.gdn_dt", dims=(HV,))
            _add(llm_out, Q4_VLOCR_ROLE_LLM_GDN_NORM, l, Q4_VLOCR_QT_F32, _norm(f"{gp}norm.weight", is_gdn_norm=True), DV, 1, f"llm.L{l}.gdn_gn", dims=(DV,))
            _add(llm_out, Q4_VLOCR_ROLE_LLM_GDN_OUT, l, body_qt, store.read_f32(f"{gp}out_proj.weight"), H, V_dim, f"llm.L{l}.gdn_o")
        else:
            ap = f"{lp}self_attn."
            _add(llm_out, Q4_VLOCR_ROLE_LLM_GQA_Q, l, body_qt, store.read_f32(f"{ap}q_proj.weight"), q_rows, H, f"llm.L{l}.gqa_q")
            _add(llm_out, Q4_VLOCR_ROLE_LLM_GQA_K, l, body_qt, store.read_f32(f"{ap}k_proj.weight"), NKV * HD, H, f"llm.L{l}.gqa_k")
            _add(llm_out, Q4_VLOCR_ROLE_LLM_GQA_V, l, body_qt, store.read_f32(f"{ap}v_proj.weight"), NKV * HD, H, f"llm.L{l}.gqa_v")
            _add(llm_out, Q4_VLOCR_ROLE_LLM_GQA_O, l, body_qt, store.read_f32(f"{ap}o_proj.weight"), H, NQ * HD, f"llm.L{l}.gqa_o")
            if gqa_qkn:
                _add(llm_out, Q4_VLOCR_ROLE_LLM_GQA_Q_NORM, l, Q4_VLOCR_QT_F32, _norm(f"{ap}q_norm.weight"), HD, 1, f"llm.L{l}.gqa_qn", dims=(HD,))
                _add(llm_out, Q4_VLOCR_ROLE_LLM_GQA_K_NORM, l, Q4_VLOCR_QT_F32, _norm(f"{ap}k_norm.weight"), HD, 1, f"llm.L{l}.gqa_kn", dims=(HD,))

    tok_pieces: list[bytes] | None = None
    if embed_tok_table:
        tok_pieces = load_tok_pieces_from_hf_dir(model_dir, V)

    if arch_name is None:
        if cfg["model_family"] == Q4_VLOCR_FAMILY_NUQTA_ARABIC:
            arch_name = "nuqta-arabic-ocr-0.8b"
        elif cfg["model_family"] == Q4_VLOCR_FAMILY_OVISOCR3:
            arch_name = "ovisocr3-0.8b"
        else:
            arch_name = f"q4vlocr-{nl}l"

    qprof = (
        f"vit-{QTYPE_ID_TO_NAME[vit_qt]}-llm-{QTYPE_ID_TO_NAME[body_qt]}"
        f"-head-{QTYPE_ID_TO_NAME[head_qt]}" + ("-tied" if use_tied else "")
    )
    hdr_cfg = dict(cfg)
    hdr_cfg["pruned_vocab_size"] = V
    hdr_cfg["flags"] = flags

    summary = write_q4vlocr_container(
        out_path,
        cfg=hdr_cfg,
        vit_tensors=vit_out,
        llm_tensors=llm_out,
        pruned_to_canon=None,
        tok_pieces=tok_pieces,
        arch_name=arch_name,
        license_spdx=license_spdx,
        quant_profile=qprof,
        compute_tensor_crc32=True,
    )
    vres = verify_q4vlocr_file(out_path, check_sha256=True, check_tensor_crc32=True)
    summary["verified"] = vres["verified"]
    summary["sha256_verified"] = vres["sha256_verified"]
    summary["gdn_layers"] = vres["gdn_layers"]
    summary["gqa_layers"] = vres["gqa_layers"]
    summary["tok_count"] = vres["tok_count"]
    return summary


# =============================================================================
# 7. Exact Byte-Budget Estimator & Synthetic OvisOCR3 / Nuqta HF Generators
# =============================================================================

def estimate_q4vlocr_bytes(
    *,
    preset: str = "ovisocr3",
    vit_qtype_name: str = "q8_0",
    llm_body_qtype_name: str = "w4_g64",
    llm_head_qtype_name: str = "w4_g64",
    vocab_size: int = 248320,
    max_ctx: int = 4096,
) -> dict[str, Any]:
    """Compute exact byte-level disk & peak phone RSS budget for OvisOCR3 (24L) / Nuqta (26L)."""
    p = preset.lower()
    if p == "ovisocr3":
        n_layers, n_gdn, n_gqa, mask = 24, 18, 6, OVISOCR3_GQA_MASK
    elif p in ("nuqta", "nuqta-0.8b", "nuqta_arabic"):
        n_layers, n_gdn, n_gqa, mask = 26, 18, 8, NUQTA_08B_GQA_MASK
    elif p in ("lighton", "lightonocr3"):
        n_layers, n_gdn, n_gqa, mask = 24, 18, 6, OVISOCR3_GQA_MASK
    else:
        raise ValueError(f"Unknown preset '{preset}'")

    vit_qt = QTYPE_NAME_TO_ID[vit_qtype_name.lower()]
    body_qt = QTYPE_NAME_TO_ID[llm_body_qtype_name.lower()]
    head_qt = QTYPE_NAME_TO_ID[llm_head_qtype_name.lower()]
    ba_qt = Q4_VLOCR_QT_F32 if body_qt == Q4_VLOCR_QT_F32 else Q4_VLOCR_QT_Q8_ROW

    # 12L ViT (D=768, FFN=3072, P=16, pos=2304, merge=2 -> 3072 -> 1024)
    vd, vh, vffn, vpos, vmi, vmh, vout = 12, 768, 3072, 2304, 3072, 3072, 1024
    vit_front = (
        q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, vh, 3 * 16 * 16)
        + q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, vh, 1)
        + q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F16, vpos, vh)
    )
    vit_1l = (
        4 * q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, vh, 1)
        + q4_vlocr_tensor_expected_bytes(vit_qt, 3 * vh, vh)
        + q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, 3 * vh, 1)
        + q4_vlocr_tensor_expected_bytes(vit_qt, vh, vh)
        + q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, vh, 1)
        + q4_vlocr_tensor_expected_bytes(vit_qt, vffn, vh)
        + q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, vffn, 1)
        + q4_vlocr_tensor_expected_bytes(vit_qt, vh, vffn)
        + q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, vh, 1)
    )
    vit_merger = (
        2 * q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, vh, 1)
        + q4_vlocr_tensor_expected_bytes(vit_qt, vmh, vmi)
        + q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, vmh, 1)
        + q4_vlocr_tensor_expected_bytes(vit_qt, vout, vmh)
        + q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, vout, 1)
    )
    vit_total = align_up(vit_front + vd * vit_1l + vit_merger, Q4_VLOCR_PAGE_ALIGN)

    # LLM (H=1024, I=3584, GDN 16x128, GQA 8/2 x 256)
    H, I, HK, HV, DK, DV, CK = 1024, 3584, 16, 16, 128, 128, 4
    C_ssm, V_dim, NQ, NKV, HD = 2 * HK * DK + HV * DV, HV * DV, 8, 2, 256
    mlp_1l = (
        2 * q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, H, 1)
        + 2 * q4_vlocr_tensor_expected_bytes(body_qt, I, H)
        + q4_vlocr_tensor_expected_bytes(body_qt, H, I)
    )
    gdn_1l = (
        q4_vlocr_tensor_expected_bytes(body_qt, C_ssm, H)
        + q4_vlocr_tensor_expected_bytes(body_qt, V_dim, H)
        + 2 * q4_vlocr_tensor_expected_bytes(ba_qt, HV, H)
        + q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, C_ssm, CK)
        + 2 * q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, HV, 1)
        + q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, DV, 1)
        + q4_vlocr_tensor_expected_bytes(body_qt, H, V_dim)
    )
    gqa_1l = (
        q4_vlocr_tensor_expected_bytes(body_qt, NQ * HD * 2, H)
        + 2 * q4_vlocr_tensor_expected_bytes(body_qt, NKV * HD, H)
        + q4_vlocr_tensor_expected_bytes(body_qt, H, NQ * HD)
        + 2 * q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, HD, 1)
    )
    llm_body = n_layers * mlp_1l + n_gdn * gdn_1l + n_gqa * gqa_1l + q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, H, 1)
    llm_head = q4_vlocr_tensor_expected_bytes(head_qt, vocab_size, H)
    llm_total = llm_body + llm_head
    disk_total = 32768 + vit_total + llm_total

    # Runtime state during decode (ViT already unmapped = 0 B!)
    gdn_state_b = n_gdn * (HV * DK * DV * 4 + C_ssm * (CK - 1) * 4)
    gqa_kv_fp16_b = n_gqa * 2 * max_ctx * NKV * HD * 2
    peak_decode_rss = llm_total + gdn_state_b + gqa_kv_fp16_b

    return {
        "preset": preset,
        "llm_num_layers": n_layers,
        "gdn_layers": n_gdn,
        "gqa_layers": n_gqa,
        "gqa_layer_mask": f"0x{mask:08x}",
        "vit_mib": round(vit_total / (1024.0 * 1024.0), 2),
        "llm_body_mib": round(llm_body / (1024.0 * 1024.0), 2),
        "llm_head_mib": round(llm_head / (1024.0 * 1024.0), 2),
        "total_disk_mib": round(disk_total / (1024.0 * 1024.0), 2),
        "decode_vit_resident_mib": 0.0,
        "runtime_gdn_fp32_mib": round(gdn_state_b / (1024.0 * 1024.0), 2),
        "runtime_gqa_kv_fp16_mib": round(gqa_kv_fp16_b / (1024.0 * 1024.0), 2),
        "est_peak_decode_rss_mib": round(peak_decode_rss / (1024.0 * 1024.0), 2),
    }


def build_synthetic_vlocr_hf_dir(
    out_dir: Path,
    *,
    preset: str = "ovisocr3",
    vit_depth: int = 2,
    vit_hidden: int = 64,
    vit_heads: int = 4,
    vit_ffn: int = 128,
    vit_patch: int = 4,
    vit_pos_grid: int = 4,
    llm_num_layers: int | None = None,
    gqa_layer_mask: int | None = None,
    llm_hidden: int = 64,
    llm_ffn: int = 128,
    gqa_q_heads: int = 4,
    gqa_kv_heads: int = 2,
    gqa_head_dim: int = 32,
    gdn_k_heads: int = 4,
    gdn_v_heads: int = 4,
    gdn_k_dim: int = 16,
    gdn_v_dim: int = 16,
    vocab_size: int = 128,
    arabic_tokens: Mapping[int, str] | None = None,
    seed: int = 1337,
) -> Path:
    """Create a complete synthetic HF Qwen3.5-VL OCR directory for OvisOCR3 (24L) or Nuqta (26L) testing."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    p = preset.lower()
    if llm_num_layers is None:
        llm_num_layers = 26 if "nuqta" in p else 24
    if gqa_layer_mask is None:
        if llm_num_layers == 26:
            gqa_layer_mask = NUQTA_08B_GQA_MASK
        elif llm_num_layers == 24:
            gqa_layer_mask = OVISOCR3_GQA_MASK
        else:
            gqa_layer_mask = sum((1 << l) for l in range(llm_num_layers) if (l + 1) % 4 == 0)

    layer_types = [
        "full_attention" if ((gqa_layer_mask >> l) & 1) else "linear_attention"
        for l in range(llm_num_layers)
    ]

    bos_id = vocab_size - 6
    eos_id = vocab_size - 5
    vis_s_id = vocab_size - 4
    vis_e_id = vocab_size - 3
    img_p_id = vocab_size - 2
    vid_p_id = vocab_size - 1

    # Compute exact M-RoPE section summing to rope_rot_dim / 2 (rot = 0.25 * gqa_head_dim or >= 8)
    rot_dim = max(8, (gqa_head_dim // 4) & ~1)
    if rot_dim > gqa_head_dim:
        rot_dim = gqa_head_dim
    half = rot_dim // 2
    m_t = (half + 2) // 3
    m_h = (half + 1) // 3
    m_w = half - m_t - m_h

    cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": True,
        "vision_start_token_id": vis_s_id,
        "vision_end_token_id": vis_e_id,
        "image_token_id": img_p_id,
        "video_token_id": vid_p_id,
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": vit_depth,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": vit_hidden,
            "in_channels": 3,
            "intermediate_size": vit_ffn,
            "num_heads": vit_heads,
            "num_position_embeddings": vit_pos_grid * vit_pos_grid,
            "out_hidden_size": llm_hidden,
            "patch_size": vit_patch,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        "text_config": {
            "attn_output_gate": True,
            "bos_token_id": None if "nuqta" in p else bos_id,
            "eos_token_id": eos_id,
            "pad_token_id": None if "nuqta" in p else eos_id,
            "full_attention_interval": None if "nuqta" in p else 4,
            "head_dim": gqa_head_dim,
            "hidden_act": "silu",
            "hidden_size": llm_hidden,
            "intermediate_size": llm_ffn,
            "layer_types": layer_types,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": gdn_k_dim,
            "linear_num_key_heads": gdn_k_heads,
            "linear_num_value_heads": gdn_v_heads,
            "linear_value_head_dim": gdn_v_dim,
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 2048,
            "num_attention_heads": gqa_q_heads,
            "num_hidden_layers": llm_num_layers,
            "num_key_value_heads": gqa_kv_heads,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": True,
            "vocab_size": vocab_size,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [m_t, m_h, m_w],
                "partial_rotary_factor": rot_dim / float(gqa_head_dim),
                "rope_theta": 10000000.0,
                "rope_type": "default",
            },
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Synthetic vocab.json with Arabic + Tashkeel + Markdown/BBox tokens
    vocab: dict[str, int] = {}
    default_ar = {
        0: " ",
        1: "بِسْمِ",
        2: " اللَّهِ",
        3: " الرَّحْمَٰنِ",
        4: " الرَّحِيمِ",
        5: "[100,50,900,120]",
        6: "| عمود ١ | عمود ٢ |\n",
    }
    if arabic_tokens:
        default_ar.update(arabic_tokens)
    for i in range(vocab_size):
        if i in default_ar:
            vocab[default_ar[i]] = i
        elif i == eos_id:
            vocab["<|im_end|>"] = i
        elif i == vis_s_id:
            vocab["<|vision_start|>"] = i
        elif i == vis_e_id:
            vocab["<|vision_end|>"] = i
        elif i == img_p_id:
            vocab["<|image_pad|>"] = i
        else:
            vocab[f"tok_{i}"] = i
    (out_dir / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )

    def _w(shape: tuple[int, ...], scale: float = 0.04) -> np.ndarray:
        return rng.normal(0.0, scale, size=shape).astype(np.float32)

    tensors: dict[str, np.ndarray] = {}
    vmi = vit_hidden * 4

    # ViT tensors
    tensors["model.visual.patch_embed.proj.weight"] = _w((vit_hidden, 3, 2, vit_patch, vit_patch), 0.05)
    tensors["model.visual.patch_embed.proj.bias"] = _w((vit_hidden,), 0.01)
    tensors["model.visual.pos_embed.weight"] = _w((vit_pos_grid * vit_pos_grid, vit_hidden), 0.02)
    for l in range(vit_depth):
        bp = f"model.visual.blocks.{l}."
        tensors[f"{bp}norm1.weight"] = np.ones((vit_hidden,), dtype=np.float32)
        tensors[f"{bp}norm1.bias"] = np.zeros((vit_hidden,), dtype=np.float32)
        tensors[f"{bp}attn.qkv.weight"] = _w((3 * vit_hidden, vit_hidden))
        tensors[f"{bp}attn.qkv.bias"] = _w((3 * vit_hidden,), 0.01)
        tensors[f"{bp}attn.proj.weight"] = _w((vit_hidden, vit_hidden))
        tensors[f"{bp}attn.proj.bias"] = _w((vit_hidden,), 0.01)
        tensors[f"{bp}norm2.weight"] = np.ones((vit_hidden,), dtype=np.float32)
        tensors[f"{bp}norm2.bias"] = np.zeros((vit_hidden,), dtype=np.float32)
        tensors[f"{bp}mlp.linear_fc1.weight"] = _w((vit_ffn, vit_hidden))
        tensors[f"{bp}mlp.linear_fc1.bias"] = _w((vit_ffn,), 0.01)
        tensors[f"{bp}mlp.linear_fc2.weight"] = _w((vit_hidden, vit_ffn))
        tensors[f"{bp}mlp.linear_fc2.bias"] = _w((vit_hidden,), 0.01)
    tensors["model.visual.merger.norm.weight"] = np.ones((vit_hidden,), dtype=np.float32)
    tensors["model.visual.merger.norm.bias"] = np.zeros((vit_hidden,), dtype=np.float32)
    tensors["model.visual.merger.linear_fc1.weight"] = _w((vmi, vmi))
    tensors["model.visual.merger.linear_fc1.bias"] = _w((vmi,), 0.01)
    tensors["model.visual.merger.linear_fc2.weight"] = _w((llm_hidden, vmi))
    tensors["model.visual.merger.linear_fc2.bias"] = _w((llm_hidden,), 0.01)

    # LLM tensors
    c_ssm = 2 * gdn_k_heads * gdn_k_dim + gdn_v_heads * gdn_v_dim
    v_dim = gdn_v_heads * gdn_v_dim
    tensors["model.language_model.embed_tokens.weight"] = _w((vocab_size, llm_hidden), 0.08)
    tensors["model.language_model.norm.weight"] = _w((llm_hidden,), 0.02)
    for l in range(llm_num_layers):
        lp = f"model.language_model.layers.{l}."
        tensors[f"{lp}input_layernorm.weight"] = _w((llm_hidden,), 0.02)
        tensors[f"{lp}post_attention_layernorm.weight"] = _w((llm_hidden,), 0.02)
        tensors[f"{lp}mlp.gate_proj.weight"] = _w((llm_ffn, llm_hidden))
        tensors[f"{lp}mlp.up_proj.weight"] = _w((llm_ffn, llm_hidden))
        tensors[f"{lp}mlp.down_proj.weight"] = _w((llm_hidden, llm_ffn))
        if layer_types[l] == "linear_attention":
            gp = f"{lp}linear_attn."
            tensors[f"{gp}in_proj_qkv.weight"] = _w((c_ssm, llm_hidden))
            tensors[f"{gp}in_proj_z.weight"] = _w((v_dim, llm_hidden))
            tensors[f"{gp}in_proj_b.weight"] = _w((gdn_v_heads, llm_hidden))
            tensors[f"{gp}in_proj_a.weight"] = _w((gdn_v_heads, llm_hidden))
            tensors[f"{gp}conv1d.weight"] = _w((c_ssm, 1, 4), 0.1)
            tensors[f"{gp}A_log"] = rng.uniform(-2.0, -0.2, size=(gdn_v_heads,)).astype(np.float32)
            tensors[f"{gp}dt_bias"] = rng.uniform(-0.5, 0.5, size=(gdn_v_heads,)).astype(np.float32)
            tensors[f"{gp}norm.weight"] = np.ones((gdn_v_dim,), dtype=np.float32)
            tensors[f"{gp}out_proj.weight"] = _w((llm_hidden, v_dim))
        else:
            ap = f"{lp}self_attn."
            tensors[f"{ap}q_proj.weight"] = _w((gqa_q_heads * gqa_head_dim * 2, llm_hidden))
            tensors[f"{ap}k_proj.weight"] = _w((gqa_kv_heads * gqa_head_dim, llm_hidden))
            tensors[f"{ap}v_proj.weight"] = _w((gqa_kv_heads * gqa_head_dim, llm_hidden))
            tensors[f"{ap}o_proj.weight"] = _w((llm_hidden, gqa_q_heads * gqa_head_dim))
            tensors[f"{ap}q_norm.weight"] = _w((gqa_head_dim,), 0.02)
            tensors[f"{ap}k_norm.weight"] = _w((gqa_head_dim,), 0.02)

    write_safetensors_file(out_dir / "model.safetensors", tensors)
    return out_dir


def run_self_test() -> dict[str, Any]:
    """Synthetic end-to-end round-trip self-test for BOTH 24L OvisOCR3 and 26L Nuqta-0.8B."""
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="q4vlocr_selftest_") as td:
        tdp = Path(td)
        for preset, exp_l, exp_gdn, exp_gqa, exp_mask in (
            ("ovisocr3", 24, 18, 6, OVISOCR3_GQA_MASK),
            ("nuqta", 26, 18, 8, NUQTA_08B_GQA_MASK),
        ):
            hf_dir = build_synthetic_vlocr_hf_dir(tdp / f"hf_{preset}", preset=preset, seed=100 + exp_l)
            out_q4vo = tdp / f"{preset}.q4vo"
            summary = pack_hf_to_q4vlocr(
                hf_dir,
                out_q4vo,
                vit_qtype_name="q8_0",
                llm_body_qtype_name="w4_g64",
                llm_head_qtype_name="w4_g64",
            )
            vres = verify_q4vlocr_file(out_q4vo, check_sha256=True, check_tensor_crc32=True)
            assert vres["verified"] and vres["sha256_verified"]
            assert vres["llm_num_layers"] == exp_l
            assert vres["gdn_layers"] == exp_gdn
            assert vres["gqa_layers"] == exp_gqa
            assert vres["gqa_layer_mask"] == exp_mask
            assert vres["vit_data_off"] % Q4_VLOCR_PAGE_ALIGN == 0
            assert vres["llm_data_off"] % Q4_VLOCR_PAGE_ALIGN == 0
            assert vres["tok_count"] == 128

            # Verify fail-closed rejection on 1-bit header CRC tamper & payload SHA tamper
            orig = out_q4vo.read_bytes()
            for tag, pos in (("hdr", 32), ("payload", vres["vit_data_off"] + 8)):
                corrupt = bytearray(orig)
                corrupt[pos] ^= 0x01
                bad_p = tdp / f"bad_{preset}_{tag}.q4vo"
                bad_p.write_bytes(bytes(corrupt))
                try:
                    verify_q4vlocr_file(bad_p, check_sha256=True, check_tensor_crc32=True)
                    raise AssertionError(f"Expected fail-closed rejection for {preset}/{tag}")
                except ValueError:
                    pass
            results[preset] = {
                "verified": True,
                "llm_layers": exp_l,
                "gdn_layers": exp_gdn,
                "gqa_layers": exp_gqa,
                "gqa_layer_mask": f"0x{exp_mask:08x}",
                "total_bytes": summary["total_bytes"],
                "vit_data_bytes": summary["vit_data_bytes"],
                "llm_data_bytes": summary["llm_data_bytes"],
            }

    results["budget_ovisocr3"] = estimate_q4vlocr_bytes(preset="ovisocr3")
    results["budget_nuqta"] = estimate_q4vlocr_bytes(preset="nuqta")
    return results


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harmony Q4VLOCR v1 ('.q4vo') Packer & Verifier.")
    ap.add_argument("--src", type=Path, help="Input HF checkpoint dir (OvisOCR3 / Nuqta / LightOnOCR3)")
    ap.add_argument("--out", type=Path, help="Output .q4vo path")
    ap.add_argument("--vit-qtype", default="q8_0", choices=sorted(QTYPE_NAME_TO_ID))
    ap.add_argument("--llm-body-qtype", default="w4_g64", choices=sorted(QTYPE_NAME_TO_ID))
    ap.add_argument("--llm-head-qtype", default="w4_g64", choices=sorted(QTYPE_NAME_TO_ID))
    ap.add_argument("--fold-rmsnorm-plus-one", action="store_true")
    ap.add_argument("--arch-name", default=None)
    ap.add_argument("--verify-only", type=Path, help="Verify an existing .q4vo file")
    ap.add_argument("--estimate", choices=("ovisocr3", "nuqta", "lightonocr3"), help="Print exact byte/RSS budget")
    ap.add_argument("--self-test", action="store_true", help="Run 24L OvisOCR3 + 26L Nuqta synthetic round-trip self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0
    if args.estimate:
        print(json.dumps(estimate_q4vlocr_bytes(preset=args.estimate), indent=2))
        return 0
    if args.verify_only:
        res = verify_q4vlocr_file(args.verify_only, check_sha256=True, check_tensor_crc32=True)
        print(json.dumps(res, indent=2))
        return 0
    if not args.src or not args.out:
        ap.error("--src and --out are required (or pass --self-test / --verify-only / --estimate)")
    res = pack_hf_to_q4vlocr(
        args.src,
        args.out,
        vit_qtype_name=args.vit_qtype,
        llm_body_qtype_name=args.llm_body_qtype,
        llm_head_qtype_name=args.llm_head_qtype,
        fold_rmsnorm_plus_one=args.fold_rmsnorm_plus_one,
        arch_name=args.arch_name,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
