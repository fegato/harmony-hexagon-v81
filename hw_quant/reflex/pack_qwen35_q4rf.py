#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""pack_qwen35_q4rf.py — Qwen3.5-0.8B HuggingFace Safetensors -> Bare-Metal Q4RF v1 Packer.

Produces deterministic, 64-byte-aligned Q4RF v1 binary containers matching
`src_reflex/q4_reflex_format.h`, `src_reflex/q4_reflex_math.c`, and
`src_reflex/q4_reflex_engine.c` bit-for-bit:

  - 4,096-byte header (`Q4RF` magic `0x46523451`, version 1) with IEEE 802.3 CRC32
    at byte offset 280 over header bytes `[0 .. 280)`.
  - 64-byte tensor descriptors (`q4_rf_tensor_desc_t`) with per-tensor IEEE CRC32.
  - Optional 64K -> 248,320 canonical Qwen4 pruned vocabulary map integrated directly
    with `hw_quant/v7/build_stratified_frspec_vocab.py` (pinning 100.0% of all 8,826
    Arabic tokens, all 276 control/ChatML tokens, all 256 byte tokens, and CUA JSON
    core tokens inside `[0 .. pruned_vocab_size)`).
  - Exact quantization codecs matching `src_reflex/q4_reflex_math.c`:
      * `W4_G64` (`qtype=3`, 34 B / 64 weights: FP16 scale + 32B split-half nibbles)
      * `Q4_0`   (`qtype=4`, 18 B / 32 weights: FP16 scale + 16B split-half nibbles)
      * `Q8_ROW` (`qtype=2`, int8[rows, cols] + float32[rows] scales; used for head
        and fraQtl-promoted `gdn_beta`/`gdn_alpha` projections)
      * `F16`    (`qtype=1`) and `F32` (`qtype=0`, used for norms, GDN `conv1d`,
        `ssm_a = -exp(A_log) <= 0`, `dt_bias`, and `gdn_norm`).
  - Full payload FIPS 180-4 SHA-256 digest over `[data_off .. total_file_bytes)`.

Zero external runtime dependencies beyond Python 3 stdlib + NumPy.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# =============================================================================
# 1. Exact Q4RF v1 Binary Container ABI (1:1 with src_reflex/q4_reflex_format.h)
# =============================================================================

Q4_RF_MAGIC = 0x46523451  # "Q4RF" little-endian
Q4_RF_FMT_VERSION = 1
Q4_RF_HEADER_BYTES = 4096
Q4_RF_TENSOR_ALIGN = 64
Q4_RF_MAX_LAYERS = 64
Q4_RF_MAX_TENSORS = 4096

# Header flags (exact 1:1 bit positions with src_reflex/q4_reflex_format.h)
Q4_RF_FLAG_GDN_GATE_SIGMOID = 1 << 0
Q4_RF_FLAG_GDN_PAIR_GROUPED = 1 << 1
Q4_RF_FLAG_GQA_GATED = 1 << 2
Q4_RF_FLAG_TIED_EMBED = 1 << 3
Q4_RF_FLAG_PRUNED_VOCAB_MAP = 1 << 4
Q4_RF_FLAG_RMSNORM_PLUS_ONE = 1 << 5
Q4_RF_FLAG_HAS_PAYLOAD_SHA256 = 1 << 6
Q4_RF_FLAG_GQA_QK_NORM = 1 << 7

# Quantization type IDs
Q4_RF_QT_F32 = 0
Q4_RF_QT_F16 = 1
Q4_RF_QT_Q8_ROW = 2
Q4_RF_QT_W4_G64 = 3
Q4_RF_QT_Q4_0 = 4

QTYPE_NAME_TO_ID: dict[str, int] = {
    "f32": Q4_RF_QT_F32,
    "f16": Q4_RF_QT_F16,
    "q8_row": Q4_RF_QT_Q8_ROW,
    "w4_g64": Q4_RF_QT_W4_G64,
    "q4_0": Q4_RF_QT_Q4_0,
}
QTYPE_ID_TO_NAME: dict[int, str] = {v: k for k, v in QTYPE_NAME_TO_ID.items()}

Q4_RF_W4_G64_BLK_ELEMS = 64
Q4_RF_W4_G64_BLK_BYTES = 34
Q4_RF_Q4_0_BLK_ELEMS = 32
Q4_RF_Q4_0_BLK_BYTES = 18

# Tensor role IDs
Q4_RF_ROLE_TOKEN_EMBD = 1
Q4_RF_ROLE_OUTPUT_NORM = 2
Q4_RF_ROLE_LM_HEAD = 3

Q4_RF_ROLE_ATTN_NORM = 10
Q4_RF_ROLE_FFN_NORM = 11
Q4_RF_ROLE_FFN_GATE = 12
Q4_RF_ROLE_FFN_UP = 13
Q4_RF_ROLE_FFN_DOWN = 14

Q4_RF_ROLE_GDN_QKV = 20
Q4_RF_ROLE_GDN_GATE = 21
Q4_RF_ROLE_GDN_BETA = 22
Q4_RF_ROLE_GDN_ALPHA = 23
Q4_RF_ROLE_GDN_CONV1D = 24
Q4_RF_ROLE_GDN_SSM_A = 25
Q4_RF_ROLE_GDN_DT_BIAS = 26
Q4_RF_ROLE_GDN_NORM = 27
Q4_RF_ROLE_GDN_OUT = 28

Q4_RF_ROLE_GQA_Q = 40
Q4_RF_ROLE_GQA_K = 41
Q4_RF_ROLE_GQA_V = 42
Q4_RF_ROLE_GQA_O = 43
Q4_RF_ROLE_GQA_Q_NORM = 44
Q4_RF_ROLE_GQA_K_NORM = 45

# Canonical Qwen3.5-0.8B architecture constants
QWEN35_08B_LAYERS = 24
QWEN35_08B_HIDDEN = 1024
QWEN35_08B_INTERMEDIATE = 3584
QWEN35_08B_VOCAB = 248_320
QWEN35_08B_PRUNED_VOCAB = 65_536
QWEN35_08B_MAX_CTX = 262_144
QWEN35_08B_GQA_Q_HEADS = 8
QWEN35_08B_GQA_KV_HEADS = 2
QWEN35_08B_GQA_HEAD_DIM = 256
QWEN35_08B_ROPE_ROT_DIM = 64
QWEN35_08B_ROPE_THETA = 10_000_000.0
QWEN35_08B_RMS_EPS = 1e-6
QWEN35_08B_GDN_K_HEADS = 16
QWEN35_08B_GDN_V_HEADS = 16
QWEN35_08B_GDN_K_DIM = 128
QWEN35_08B_GDN_V_DIM = 128
QWEN35_08B_GDN_CONV_K = 4
QWEN35_08B_FULL_ATTN_INT = 4
QWEN35_08B_BOS_ID = 248_045
QWEN35_08B_EOS_ID = 248_044
QWEN35_08B_PAD_ID = 248_044

# Exact struct layouts (little-endian, zero implicit padding)
# Prefix [0..280) covered by header_crc32:
#   4I      (16B)  magic, version, header_bytes, flags
#   6I      (24B)  num_layers, hidden_size, intermediate_size, vocab_size, pruned_vocab_size, max_context_len
#   4I2f    (24B)  gqa_q_heads, gqa_kv_heads, gqa_head_dim, rope_rot_dim, rope_theta, rms_norm_eps
#   6I      (24B)  gdn_k_heads, gdn_v_heads, gdn_k_dim, gdn_v_dim, gdn_conv_kernel, full_attn_interval
#   Q       (8B)   gqa_layer_mask
#   3iI     (16B)  bos_token_id, eos_token_id, pad_token_id, reserved_tok
#   2I4Q    (40B)  tensor_count, reserved_cnt, tensor_table_off, vocab_map_off, data_off, total_file_bytes
#   32s*4   (128B) payload_sha256, arch_name, license_spdx, quant_profile
# Total = 280 bytes; followed by header_crc32 (I, 4B) and pad (3812B) -> 4096B.
HEADER_PREFIX_FMT = "<4I6I4I2f6IQ3iI2I4Q32s32s32s32s"
HEADER_CRC_OFF = struct.calcsize(HEADER_PREFIX_FMT)
assert HEADER_CRC_OFF == 280, f"Expected header_crc32 offset 280, got {HEADER_CRC_OFF}"

TENSOR_DESC_FMT = "<Ii4IQQI5I"
TENSOR_DESC_BYTES = struct.calcsize(TENSOR_DESC_FMT)
assert TENSOR_DESC_BYTES == 64, f"Expected tensor_desc size 64, got {TENSOR_DESC_BYTES}"


# =============================================================================
# 2. Alignment, Expected Byte Sizing, IEEE CRC32 & Exact Quantization Codecs
# =============================================================================

def align_up(n: int, align: int = Q4_RF_TENSOR_ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def q4_rf_crc32(data: bytes | bytearray | memoryview, crc_init: int = 0) -> int:
    """IEEE 802.3 CRC32 matching q4_rf_crc32() in src_reflex/q4_reflex_math.c."""
    return zlib.crc32(data, crc_init) & 0xFFFFFFFF


def q4_rf_tensor_expected_bytes(qtype: int, rows: int, cols: int) -> int:
    """Exact byte-size formula matching q4_rf_tensor_expected_bytes() in q4_reflex_format.h."""
    if rows <= 0 or cols <= 0:
        return 0
    if qtype == Q4_RF_QT_F32:
        return rows * cols * 4
    if qtype == Q4_RF_QT_F16:
        return rows * cols * 2
    if qtype == Q4_RF_QT_Q8_ROW:
        return rows * cols + rows * 4
    if qtype == Q4_RF_QT_W4_G64:
        if (cols & 63) != 0:
            return 0
        return rows * (cols // Q4_RF_W4_G64_BLK_ELEMS) * Q4_RF_W4_G64_BLK_BYTES
    if qtype == Q4_RF_QT_Q4_0:
        if (cols & 31) != 0:
            return 0
        return rows * (cols // Q4_RF_Q4_0_BLK_ELEMS) * Q4_RF_Q4_0_BLK_BYTES
    return 0


def _ensure_finite_f32(name: str, arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"Non-finite values detected in tensor '{name}'")
    return out


def quantize_q8_row(w_f32: np.ndarray) -> bytes:
    """Symmetric per-row INT8 + FP32 scales matching q4_rf_quantize_q8_row()."""
    w = _ensure_finite_f32("q8_row", w_f32)
    if w.ndim != 2:
        raise ValueError(f"Q8_ROW requires 2D matrix, got shape {w.shape}")
    rows, cols = w.shape
    amax = np.max(np.abs(w), axis=1)
    scales = (amax / np.float32(127.0)).astype(np.float32)
    safe_scales = np.where(scales > np.float32(0.0), scales, np.float32(1.0)).astype(np.float32)
    inv = np.where(scales > np.float32(0.0), np.float32(1.0) / safe_scales, np.float32(0.0)).astype(np.float32)
    q = np.clip(np.rint(w * inv[:, None]), -127, 127).astype(np.int8)
    raw = np.ascontiguousarray(q, dtype=np.int8).tobytes() + np.ascontiguousarray(scales, dtype="<f4").tobytes()
    assert len(raw) == q4_rf_tensor_expected_bytes(Q4_RF_QT_Q8_ROW, rows, cols)
    return raw


def _quantize_w4_grouped(w_f32: np.ndarray, grp: int) -> bytes:
    """Shared vectorized symmetric 4-bit group quantizer matching q4_rf_quantize_w4_g64 / q4_0.

    Block layout (`2 + grp/2` bytes):
      - `uint16 d16`: IEEE-754 binary16 scale = `fp16(amax / 7.0)`
      - `uint8 qs[grp/2]`:
          * low nibble  `qs[i] & 0x0F` = `clamp(rint(x[i] / df) + 8, 0, 15)`
          * high nibble `qs[i] >> 4`   = `clamp(rint(x[i + grp/2] / df) + 8, 0, 15)`
    """
    w = _ensure_finite_f32(f"w4_g{grp}", w_f32)
    if w.ndim != 2:
        raise ValueError(f"W4_G{grp} requires 2D matrix, got shape {w.shape}")
    rows, cols = w.shape
    if cols % grp != 0:
        raise ValueError(f"W4_G{grp} requires cols % {grp} == 0, got cols={cols}")
    half = grp // 2
    ng = cols // grp
    blk_bytes = 2 + half

    blocks = w.reshape(rows, ng, grp)
    amax = np.max(np.abs(blocks), axis=2)
    # Match C: d16 = q4_rf_f32_to_fp16(amax / 7.0f), df = q4_rf_fp16_to_f32(d16)
    d16 = np.clip(amax / np.float32(7.0), np.float32(0.0), np.float32(65504.0)).astype("<f2")
    df = d16.astype(np.float32)
    safe_df = np.where(df > np.float32(0.0), df, np.float32(1.0)).astype(np.float32)
    inv = np.where(df > np.float32(0.0), np.float32(1.0) / safe_df, np.float32(0.0)).astype(np.float32)

    q_lo = np.clip(np.rint(blocks[:, :, :half] * inv[:, :, None]) + 8.0, 0.0, 15.0).astype(np.uint8)
    q_hi = np.clip(np.rint(blocks[:, :, half:] * inv[:, :, None]) + 8.0, 0.0, 15.0).astype(np.uint8)
    qs = (q_lo | (q_hi << np.uint8(4))).astype(np.uint8)

    out = np.empty((rows, ng, blk_bytes), dtype=np.uint8)
    out[:, :, :2] = d16.view(np.uint8).reshape(rows, ng, 2)
    out[:, :, 2:] = qs
    raw = out.tobytes(order="C")
    assert len(raw) == rows * ng * blk_bytes
    return raw


def quantize_w4_g64(w_f32: np.ndarray) -> bytes:
    """Symmetric group-64 4-bit quantizer matching q4_rf_quantize_w4_g64()."""
    return _quantize_w4_grouped(w_f32, Q4_RF_W4_G64_BLK_ELEMS)


def quantize_q4_0(w_f32: np.ndarray) -> bytes:
    """GGML Q4_0 group-32 4-bit quantizer matching q4_rf_quantize_q4_0()."""
    return _quantize_w4_grouped(w_f32, Q4_RF_Q4_0_BLK_ELEMS)


def encode_q4rf_tensor(w_f32: np.ndarray, qtype: int, rows: int, cols: int, name: str = "") -> bytes:
    """Encode float32 array reshaped to `[rows, cols]` into the requested Q4RF qtype."""
    arr = _ensure_finite_f32(name or f"qtype_{qtype}", w_f32)
    if arr.size != rows * cols:
        raise ValueError(f"Tensor '{name}' elem count {arr.size} != {rows}x{cols}")
    mat = arr.reshape(rows, cols)
    if qtype == Q4_RF_QT_F32:
        raw = np.ascontiguousarray(mat, dtype="<f4").tobytes()
    elif qtype == Q4_RF_QT_F16:
        raw = np.ascontiguousarray(mat, dtype="<f2").tobytes()
    elif qtype == Q4_RF_QT_Q8_ROW:
        raw = quantize_q8_row(mat)
    elif qtype == Q4_RF_QT_W4_G64:
        raw = quantize_w4_g64(mat)
    elif qtype == Q4_RF_QT_Q4_0:
        raw = quantize_q4_0(mat)
    else:
        raise ValueError(f"Unsupported Q4RF qtype {qtype} for '{name}'")
    exp = q4_rf_tensor_expected_bytes(qtype, rows, cols)
    if len(raw) != exp:
        raise AssertionError(f"Tensor '{name}' encoded {len(raw)} B != expected {exp} B")
    return raw


def dequantize_q4rf_tensor(qtype: int, raw: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    """Pure-NumPy dequantizer matching q4_rf_dequantize_row() in src_reflex/q4_reflex_math.c."""
    exp = q4_rf_tensor_expected_bytes(qtype, rows, cols)
    if exp == 0 or len(raw) != exp:
        raise ValueError(f"Invalid payload length {len(raw)} for qtype={qtype}, shape=({rows},{cols})")
    if qtype == Q4_RF_QT_F32:
        return np.frombuffer(raw, dtype="<f4").reshape(rows, cols).copy()
    if qtype == Q4_RF_QT_F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(rows, cols).copy()
    if qtype == Q4_RF_QT_Q8_ROW:
        q_bytes = rows * cols
        q = np.frombuffer(raw, dtype=np.int8, count=q_bytes, offset=0).reshape(rows, cols)
        sc = np.frombuffer(raw, dtype="<f4", count=rows, offset=q_bytes)
        return (q.astype(np.float32) * sc[:, None]).astype(np.float32)
    if qtype in (Q4_RF_QT_W4_G64, Q4_RF_QT_Q4_0):
        grp = Q4_RF_W4_G64_BLK_ELEMS if qtype == Q4_RF_QT_W4_G64 else Q4_RF_Q4_0_BLK_ELEMS
        half = grp // 2
        ng = cols // grp
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(rows, ng, 2 + half)
        d = blk[:, :, :2].copy().view("<f2").reshape(rows, ng).astype(np.float32)
        qs = blk[:, :, 2:]
        lo = ((qs & np.uint8(0x0F)).astype(np.int32) - 8).astype(np.float32)
        hi = ((qs >> np.uint8(4)).astype(np.int32) - 8).astype(np.float32)
        out = np.empty((rows, ng, grp), dtype=np.float32)
        out[:, :, :half] = lo * d[:, :, None]
        out[:, :, half:] = hi * d[:, :, None]
        return out.reshape(rows, cols)
    raise ValueError(f"Unsupported Q4RF qtype: {qtype}")


# =============================================================================
# 3. Pure-Python + NumPy Safetensors Reader & Writer (Zero External Deps)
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


def _decode_safetensors_bytes(raw: bytes | memoryview, dtype: str, shape: Sequence[int]) -> np.ndarray:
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
    if dtype == "I64":
        return np.frombuffer(raw, dtype="<i8").reshape(dims).copy()
    if dtype == "I32":
        return np.frombuffer(raw, dtype="<i4").reshape(dims).copy()
    raise ValueError(f"Unsupported safetensors dtype '{dtype}'")


def write_safetensors_file(path: Path, tensors: Mapping[str, np.ndarray], metadata: Mapping[str, str] | None = None) -> None:
    """Write a standard HuggingFace `.safetensors` file (F32/F16/BF16-free pure NumPy)."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    cur = 0
    for key in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[key])
        if arr.dtype == np.float32:
            dt = "F32"
            raw = arr.astype("<f4", copy=False).tobytes()
        elif arr.dtype == np.float16:
            dt = "F16"
            raw = arr.astype("<f2", copy=False).tobytes()
        elif arr.dtype == np.int64:
            dt = "I64"
            raw = arr.astype("<i8", copy=False).tobytes()
        else:
            dt = "F32"
            raw = arr.astype("<f4").tobytes()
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
    """Lazy shard-aware reader over single or multi-shard HuggingFace `.safetensors` checkpoints."""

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
                    raise FileNotFoundError(f"Missing safetensors shard referenced by index: {p}")
                self._index_shard(p)
            return
        st_files = sorted(self.model_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")
        for p in st_files:
            self._index_shard(p)

    def keys(self) -> list[str]:
        return sorted(self._index.keys())

    def has(self, key: str) -> bool:
        return key in self._index

    def shape(self, key: str) -> tuple[int, ...]:
        return self._index[key][3]

    def read_f32(self, key: str) -> np.ndarray:
        shard_path, data_base, dtype, shape, s_off, e_off = self._index[key]
        with shard_path.open("rb") as f:
            f.seek(data_base + s_off)
            raw = f.read(e_off - s_off)
        return _decode_safetensors_bytes(raw, dtype, shape).astype(np.float32, copy=False)

    def read_rows_f32(self, key: str, row_indices: np.ndarray) -> np.ndarray:
        """Read selected rows `[len(row_indices), cols]` without materializing full 248K matrix."""
        shard_path, data_base, dtype, shape, s_off, e_off = self._index[key]
        if len(shape) != 2:
            raise ValueError(f"Expected 2D tensor for row slicing '{key}', got {shape}")
        rows, cols = shape
        elem_sz = _ST_DTYPE_SIZES.get(dtype)
        if elem_sz is None:
            raise ValueError(f"Unsupported dtype '{dtype}' for row slicing '{key}'")
        row_bytes = cols * elem_sz
        idx = np.asarray(row_indices, dtype=np.int64)
        if idx.size > 0 and (int(idx.min()) < 0 or int(idx.max()) >= rows):
            raise ValueError(f"Row index out of bounds [0, {rows}) for '{key}'")

        # Fast path: if selecting >= 50% of rows or total matrix <= 64 MiB, read once and index.
        if (e_off - s_off) <= 64 * 1024 * 1024 or idx.size * 2 >= rows:
            full = self.read_f32(key)
            return np.ascontiguousarray(full[idx], dtype=np.float32)

        # Memory-efficient seek path for 248,320 -> 65,536 pruning on RAM-constrained hosts.
        order = np.argsort(idx)
        out = np.empty((idx.size, cols), dtype=np.float32)
        with shard_path.open("rb") as f:
            for pos in order:
                r = int(idx[pos])
                f.seek(data_base + s_off + r * row_bytes)
                raw = f.read(row_bytes)
                out[pos] = _decode_safetensors_bytes(raw, dtype, (cols,))
        return out


# =============================================================================
# 4. Canonical 64K -> 248,320 Stratified Vocab Map Integration (100% Arabic Pinned)
# =============================================================================

def _load_v7_vocab_module() -> Any:
    """Dynamically import hw_quant/v7/build_stratified_frspec_vocab.py without brittle sys.path hacks."""
    v7_path = Path(__file__).resolve().parent.parent / "v7" / "build_stratified_frspec_vocab.py"
    if not v7_path.is_file():
        raise FileNotFoundError(f"Missing stratified vocab pruner: {v7_path}")
    spec = importlib.util.spec_from_file_location("_q4rf_v7_vocab", str(v7_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load spec for {v7_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_pruned_vocab_map(
    *,
    vocab_size: int,
    pruned_vocab_size: int,
    q4vp_path: Path | None = None,
    vocab_json_path: Path | None = None,
    required_token_ids: Sequence[int] = (),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct `pruned_to_canon[pruned_vocab_size]` (uint32) preserving 100% Arabic & specials.

    Priority:
      1. `--q4vp <perm.q4vp>`: loads verified Q4VP bijection from `build_stratified_frspec_vocab.py`.
      2. `--vocab-json <vocab.json>`: computes stratified P1+P2 permutation pinning 100.0% of all
         Arabic tokens (`8,826` on canonical Qwen4), all 276 control tokens, all 256 byte tokens,
         and CUA/JSON core tokens inside `[0 .. pruned_vocab_size)`.
      3. Deterministic fallback (only for tiny synthetic vocab tests where no vocab.json exists):
         places `required_token_ids` first, then ascending remaining IDs.
    """
    if pruned_vocab_size <= 0 or pruned_vocab_size > vocab_size:
        raise ValueError(f"Invalid pruned_vocab_size={pruned_vocab_size} for vocab_size={vocab_size}")

    req_clean: list[int] = []
    seen_req: set[int] = set()
    for tid in required_token_ids:
        it = int(tid)
        if 0 <= it < vocab_size and it not in seen_req:
            seen_req.add(it)
            req_clean.append(it)

    if q4vp_path is not None:
        v7 = _load_v7_vocab_module()
        plan = v7.load_q4vp_binary(Path(q4vp_path))
        if int(plan["vocab_size"]) != vocab_size:
            raise ValueError(
                f"Q4VP vocab_size={plan['vocab_size']} != model vocab_size={vocab_size}"
            )
        n2o = np.asarray(plan["new_to_old"], dtype=np.uint32)
        vmap = n2o[:pruned_vocab_size].copy()
        vmap = _ensure_required_ids_in_vmap(vmap, req_clean, vocab_size)
        info = {
            "source": "q4vp",
            "vocab_size": vocab_size,
            "pruned_vocab_size": pruned_vocab_size,
            "p1_counts": plan["p1_counts"],
            "arabic_pinned_count": int(plan["p1_counts"].get("arabic", 0)),
            "arabic_pinned_pct": 100.0 if int(plan["p1_counts"].get("arabic", 0)) > 0 else None,
        }
        return vmap, info

    if vocab_json_path is not None:
        v7 = _load_v7_vocab_module()
        meta = v7.load_vocab_metadata(Path(vocab_json_path), vocab_size=vocab_size)
        cua_target = (
            v7.QWEN4_CUA_CORE_TARGET
            if pruned_vocab_size >= 16_384
            else min(v7.QWEN4_CUA_CORE_TARGET, max(0, pruned_vocab_size // 8))
        )
        # Keep P1 + P2 filling the entire pruned_vocab_size budget (m_static == v_eff == pruned_vocab_size)
        plan = v7.build_stratified_frspec_permutation(
            meta,
            v_eff=pruned_vocab_size,
            m_static=pruned_vocab_size,
            cua_core_target=cua_target,
            include_bpe_prior=True,
        )
        vmap = np.asarray(plan["new_to_old"][:pruned_vocab_size], dtype=np.uint32).copy()
        ar_ids = set(meta["arabic_ids"])
        chatml_pins = _resolve_chatml_reflex_pin_ids(Path(vocab_json_path), vocab_size)
        all_req = list(req_clean) + [t for t in chatml_pins if t not in seen_req]
        vmap = _ensure_required_ids_in_vmap(vmap, all_req, vocab_size, protected_ids=ar_ids)
        ar_in_map = sum(1 for cid in vmap.tolist() if cid in ar_ids)
        ar_pct = 100.0 * ar_in_map / max(1, len(ar_ids))
        if len(ar_ids) > 0 and ar_in_map != len(ar_ids):
            raise AssertionError(f"Expected 100% Arabic pinned, got {ar_in_map}/{len(ar_ids)}")
        info = {
            "source": "stratified_vocab_json",
            "vocab_size": vocab_size,
            "pruned_vocab_size": pruned_vocab_size,
            "p1_counts": plan["p1_counts"],
            "chatml_reflex_pins": len(chatml_pins),
            "arabic_total": len(ar_ids),
            "arabic_pinned_count": ar_in_map,
            "arabic_pinned_pct": round(ar_pct, 4),
        }
        return vmap, info

    # Fallback deterministic map (for synthetic tests without a tokenizer vocab.json)
    ids: list[int] = list(req_clean)
    for tid in range(vocab_size):
        if len(ids) >= pruned_vocab_size:
            break
        if tid not in seen_req:
            ids.append(tid)
            seen_req.add(tid)
    vmap = np.asarray(ids[:pruned_vocab_size], dtype=np.uint32)
    return vmap, {
        "source": "deterministic_prefix_with_specials",
        "vocab_size": vocab_size,
        "pruned_vocab_size": pruned_vocab_size,
        "arabic_pinned_count": None,
        "arabic_pinned_pct": None,
    }


# Core ChatML role & Harmony Tier-0 Reflex schema tokens pinned alongside P1 (0 B extra size)
_CHATML_AND_REFLEX_PIN_PIECES: tuple[str, ...] = (
    "assistant",
    "\u0120assistant",
    "system",
    "\u0120system",
    "user",
    "\u0120user",
    "tool",
    "\u0120tool",
    "Harmony",
    "\u0120Harmony",
    "Reasoning",
    "\u0120Reasoning",
    "confidence",
    "\u0120confidence",
    "route",
    "handle",
    "intent",
    "reply",
    "action",
    "summary",
    "status",
    "thinking",
    "\u0120thinking",
)


def _resolve_chatml_reflex_pin_ids(vocab_json_path: Path, vocab_size: int) -> list[int]:
    """Resolve core ChatML role & Reflex schema token IDs directly from vocab.json."""
    try:
        raw = json.loads(Path(vocab_json_path).read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, dict):
        return []
    out: list[int] = []
    seen: set[int] = set()
    for piece in _CHATML_AND_REFLEX_PIN_PIECES:
        tid = raw.get(piece)
        if isinstance(tid, int) and 0 <= tid < vocab_size and tid not in seen:
            seen.add(tid)
            out.append(tid)
    return out


def _ensure_required_ids_in_vmap(
    vmap: np.ndarray,
    required_ids: Sequence[int],
    vocab_size: int,
    *,
    protected_ids: set[int] | None = None,
) -> np.ndarray:
    """Guarantee every required special/ChatML token ID appears in `vmap` without duplicates."""
    present = set(int(x) for x in vmap.tolist())
    missing = [int(t) for t in required_ids if 0 <= int(t) < vocab_size and int(t) not in present]
    if not missing:
        return vmap
    out = vmap.copy()
    keep_set = set(int(t) for t in required_ids)
    if protected_ids:
        keep_set.update(protected_ids)
    replace_pos = len(out) - 1
    for tid in missing:
        while replace_pos >= 0 and int(out[replace_pos]) in keep_set:
            replace_pos -= 1
        if replace_pos < 0:
            raise ValueError("Not enough slots in pruned_vocab_size to fit required special tokens")
        out[replace_pos] = np.uint32(tid)
        keep_set.add(tid)
        replace_pos -= 1
    return out


# =============================================================================
# 5. Low-Level Q4RF v1 Container Writer & Strict Self-Verifier
# =============================================================================

def _pad_ascii32(text: str) -> bytes:
    """Truncate UTF-8 string cleanly at codepoint boundaries (<= 31 bytes) and NUL-pad to 32 bytes."""
    parts: list[bytes] = []
    total = 0
    for ch in text:
        cb = ch.encode("utf-8")
        if total + len(cb) > 31:
            break
        parts.append(cb)
        total += len(cb)
    return b"".join(parts).ljust(32, b"\x00")


def layer_is_gqa(layer_idx: int, gqa_layer_mask: int, full_attn_interval: int) -> bool:
    """Exact match to rf_layer_is_gqa() in src_reflex/q4_reflex_engine.c."""
    if gqa_layer_mask != 0:
        return ((gqa_layer_mask >> layer_idx) & 1) != 0
    if full_attn_interval > 0:
        return ((layer_idx + 1) % full_attn_interval) == 0
    return False


def write_q4rf_container(
    out_path: Path,
    *,
    cfg: Mapping[str, Any],
    tensors: Sequence[tuple[int, int, int, int, int, bytes]],
    pruned_to_canon: np.ndarray | None = None,
    arch_name: str = "qwen35-0.8b-reflex",
    license_spdx: str = "Apache-2.0",
    quant_profile: str = "w4g64-body-q8-head",
    compute_tensor_crc32: bool = True,
) -> dict[str, Any]:
    """Assemble and atomically write a byte-exact Q4RF v1 binary container.

    `tensors`: sequence of `(role_id, layer_id, qtype, rows, cols, encoded_bytes)`.
    """
    num_layers = int(cfg["num_layers"])
    hidden_size = int(cfg["hidden_size"])
    intermediate_size = int(cfg["intermediate_size"])
    vocab_size = int(cfg["vocab_size"])
    pruned_vocab_size = int(cfg["pruned_vocab_size"])
    max_context_len = int(cfg["max_context_len"])
    gqa_q_heads = int(cfg["gqa_q_heads"])
    gqa_kv_heads = int(cfg["gqa_kv_heads"])
    gqa_head_dim = int(cfg["gqa_head_dim"])
    rope_rot_dim = int(cfg["rope_rot_dim"])
    rope_theta = float(cfg["rope_theta"])
    rms_norm_eps = float(cfg["rms_norm_eps"])
    gdn_k_heads = int(cfg["gdn_k_heads"])
    gdn_v_heads = int(cfg["gdn_v_heads"])
    gdn_k_dim = int(cfg["gdn_k_dim"])
    gdn_v_dim = int(cfg["gdn_v_dim"])
    gdn_conv_kernel = int(cfg["gdn_conv_kernel"])
    full_attn_interval = int(cfg["full_attn_interval"])
    gqa_layer_mask = int(cfg["gqa_layer_mask"])
    bos_token_id = int(cfg.get("bos_token_id", QWEN35_08B_BOS_ID))
    eos_token_id = int(cfg.get("eos_token_id", QWEN35_08B_EOS_ID))
    pad_token_id = int(cfg.get("pad_token_id", QWEN35_08B_PAD_ID))
    flags = int(cfg["flags"]) | Q4_RF_FLAG_HAS_PAYLOAD_SHA256

    if len(tensors) == 0 or len(tensors) > Q4_RF_MAX_TENSORS:
        raise ValueError(f"Invalid tensor_count={len(tensors)}")
    if num_layers <= 0 or num_layers > Q4_RF_MAX_LAYERS:
        raise ValueError(f"Invalid num_layers={num_layers}")

    has_vmap = pruned_to_canon is not None
    if has_vmap:
        flags |= Q4_RF_FLAG_PRUNED_VOCAB_MAP
        vmap_u32 = np.ascontiguousarray(pruned_to_canon, dtype="<u4")
        if vmap_u32.shape != (pruned_vocab_size,):
            raise ValueError(f"pruned_to_canon shape {vmap_u32.shape} != ({pruned_vocab_size},)")
        if vmap_u32.size > 0 and int(vmap_u32.max()) >= vocab_size:
            raise ValueError(f"pruned_to_canon contains ID >= vocab_size ({vocab_size})")
        if len(np.unique(vmap_u32)) != pruned_vocab_size:
            raise ValueError("pruned_to_canon contains duplicate canonical token IDs")
        vmap_bytes = vmap_u32.tobytes()
    else:
        flags &= ~Q4_RF_FLAG_PRUNED_VOCAB_MAP
        vmap_bytes = b""

    tensor_table_off = Q4_RF_HEADER_BYTES
    tbl_bytes = len(tensors) * TENSOR_DESC_BYTES
    if has_vmap:
        vocab_map_off = align_up(tensor_table_off + tbl_bytes)
        data_off = align_up(vocab_map_off + len(vmap_bytes))
    else:
        vocab_map_off = 0
        data_off = align_up(tensor_table_off + tbl_bytes)

    # Plan 64B-aligned offsets & compute streaming payload SHA-256 + per-tensor CRC32
    descs_packed: list[bytes] = []
    tensor_offsets: list[int] = []
    sha = hashlib.sha256()
    cur = data_off
    bytes_by_qtype: dict[str, int] = {}

    for role_id, layer_id, qtype, rows, cols, raw in tensors:
        exp = q4_rf_tensor_expected_bytes(qtype, rows, cols)
        if exp == 0 or len(raw) != exp:
            raise ValueError(
                f"Tensor (role={role_id}, layer={layer_id}, qt={qtype}, {rows}x{cols}) "
                f"has {len(raw)} B != expected {exp} B"
            )
        aligned_cur = align_up(cur)
        if aligned_cur > cur:
            sha.update(b"\x00" * (aligned_cur - cur))
            cur = aligned_cur
        tensor_offsets.append(cur)
        sha.update(raw)
        tcrc = q4_rf_crc32(raw) if compute_tensor_crc32 else 0
        descs_packed.append(
            struct.pack(
                TENSOR_DESC_FMT,
                int(role_id),
                int(layer_id),
                int(qtype),
                0,
                int(rows),
                int(cols),
                int(cur),
                int(len(raw)),
                int(tcrc),
                0,
                0,
                0,
                0,
                0,
            )
        )
        qname = QTYPE_ID_TO_NAME.get(int(qtype), str(qtype))
        bytes_by_qtype[qname] = bytes_by_qtype.get(qname, 0) + len(raw)
        cur += len(raw)

    total_file_bytes = cur
    payload_sha256 = sha.digest()

    hdr_prefix = struct.pack(
        HEADER_PREFIX_FMT,
        Q4_RF_MAGIC,
        Q4_RF_FMT_VERSION,
        Q4_RF_HEADER_BYTES,
        flags,
        num_layers,
        hidden_size,
        intermediate_size,
        vocab_size,
        pruned_vocab_size,
        max_context_len,
        gqa_q_heads,
        gqa_kv_heads,
        gqa_head_dim,
        rope_rot_dim,
        rope_theta,
        rms_norm_eps,
        gdn_k_heads,
        gdn_v_heads,
        gdn_k_dim,
        gdn_v_dim,
        gdn_conv_kernel,
        full_attn_interval,
        gqa_layer_mask,
        bos_token_id,
        eos_token_id,
        pad_token_id,
        0,
        len(tensors),
        0,
        tensor_table_off,
        vocab_map_off,
        data_off,
        total_file_bytes,
        payload_sha256,
        _pad_ascii32(arch_name),
        _pad_ascii32(license_spdx),
        _pad_ascii32(quant_profile),
    )
    assert len(hdr_prefix) == HEADER_CRC_OFF
    hdr_crc32 = q4_rf_crc32(hdr_prefix)
    header_full = hdr_prefix + struct.pack("<I", hdr_crc32) + b"\x00" * (Q4_RF_HEADER_BYTES - HEADER_CRC_OFF - 4)
    assert len(header_full) == Q4_RF_HEADER_BYTES

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    file_sha = hashlib.sha256()
    written = 0

    def _write_chunk(f: Any, chunk: bytes) -> None:
        nonlocal written
        if chunk:
            f.write(chunk)
            file_sha.update(chunk)
            written += len(chunk)

    def _pad_to(f: Any, target: int) -> None:
        if target < written:
            raise AssertionError(f"Overlapping section: target={target} < written={written}")
        if target > written:
            _write_chunk(f, b"\x00" * (target - written))

    with tmp_path.open("wb") as f:
        _write_chunk(f, header_full)
        _pad_to(f, tensor_table_off)
        for d in descs_packed:
            _write_chunk(f, d)
        if has_vmap:
            _pad_to(f, vocab_map_off)
            _write_chunk(f, vmap_bytes)
        _pad_to(f, data_off)
        for (_, _, _, _, _, raw), off in zip(tensors, tensor_offsets):
            _pad_to(f, off)
            _write_chunk(f, raw)

    assert written == total_file_bytes, f"Wrote {written} B != total_file_bytes {total_file_bytes}"
    os.replace(tmp_path, out_path)

    return {
        "out_path": str(out_path),
        "total_bytes": total_file_bytes,
        "total_mb": round(total_file_bytes / 1e6, 3),
        "total_mib": round(total_file_bytes / (1024.0 * 1024.0), 3),
        "header_crc32": f"0x{hdr_crc32:08x}",
        "payload_sha256": payload_sha256.hex(),
        "file_sha256": file_sha.hexdigest(),
        "tensor_count": len(tensors),
        "flags": f"0x{flags:08x}",
        "arch_name": arch_name,
        "license_spdx": license_spdx,
        "quant_profile": quant_profile,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "pruned_vocab_size": pruned_vocab_size,
        "bytes_by_qtype": bytes_by_qtype,
    }


def verify_q4rf_file(path: Path, *, check_sha256: bool = True, check_tensor_crc32: bool = True) -> dict[str, Any]:
    """Fail-closed Q4RF v1 verifier matching q4_reflex_open() in src_reflex/q4_reflex_engine.c."""
    p = Path(path)
    fsize = p.stat().st_size
    if fsize < Q4_RF_HEADER_BYTES:
        raise ValueError(f"Q4RF file too small: {fsize} B < {Q4_RF_HEADER_BYTES} B")

    with p.open("rb") as f:
        hdr_raw = f.read(Q4_RF_HEADER_BYTES)
        prefix = hdr_raw[:HEADER_CRC_OFF]
        hdr_crc_stored = struct.unpack_from("<I", hdr_raw, HEADER_CRC_OFF)[0]
        hdr_crc_calc = q4_rf_crc32(prefix)
        if hdr_crc_calc != hdr_crc_stored:
            raise ValueError(
                f"Header CRC32 mismatch: calc=0x{hdr_crc_calc:08x} stored=0x{hdr_crc_stored:08x}"
            )

        vals = struct.unpack(HEADER_PREFIX_FMT, prefix)
        (
            magic, version, header_bytes, flags,
            num_layers, hidden_size, intermediate_size, vocab_size, pruned_vocab_size, max_context_len,
            gqa_q_heads, gqa_kv_heads, gqa_head_dim, rope_rot_dim, rope_theta, rms_norm_eps,
            gdn_k_heads, gdn_v_heads, gdn_k_dim, gdn_v_dim, gdn_conv_kernel, full_attn_interval,
            gqa_layer_mask,
            bos_id, eos_id, pad_id, _res_tok,
            tensor_count, _res_cnt, tensor_table_off, vocab_map_off, data_off, total_file_bytes,
            payload_sha256_stored, arch_b, spdx_b, qprof_b,
        ) = vals

        if magic != Q4_RF_MAGIC or version != Q4_RF_FMT_VERSION or header_bytes != Q4_RF_HEADER_BYTES:
            raise ValueError(f"Invalid Q4RF header: magic=0x{magic:08x} ver={version} hdr={header_bytes}")
        if not (0 < num_layers <= Q4_RF_MAX_LAYERS):
            raise ValueError(f"Invalid num_layers={num_layers} (must be 1..{Q4_RF_MAX_LAYERS})")
        if not (0 < tensor_count <= Q4_RF_MAX_TENSORS):
            raise ValueError(f"Invalid tensor_count={tensor_count} (must be 1..{Q4_RF_MAX_TENSORS})")
        if not (0 < pruned_vocab_size <= vocab_size):
            raise ValueError(f"Invalid vocab dimensions: pruned={pruned_vocab_size} vocab={vocab_size}")
        if total_file_bytes != fsize:
            raise ValueError(f"File size mismatch: header={total_file_bytes} actual={fsize}")
        if data_off < Q4_RF_HEADER_BYTES or data_off > total_file_bytes:
            raise ValueError(f"Invalid data_off={data_off}")

        tbl_bytes = tensor_count * TENSOR_DESC_BYTES
        if tensor_table_off < Q4_RF_HEADER_BYTES or tensor_table_off + tbl_bytes > data_off:
            raise ValueError("Tensor table out of bounds")

        # Payload SHA-256 over [data_off .. total_file_bytes) — fail closed when check_sha256=True
        sha_ok = False
        if check_sha256:
            if (flags & Q4_RF_FLAG_HAS_PAYLOAD_SHA256) == 0 or payload_sha256_stored == b"\x00" * 32:
                raise ValueError("Q4RF missing mandatory Q4_RF_FLAG_HAS_PAYLOAD_SHA256 or zero payload_sha256")
            f.seek(data_off)
            h = hashlib.sha256()
            rem = total_file_bytes - data_off
            while rem > 0:
                chunk = f.read(min(4 * 1024 * 1024, rem))
                if not chunk:
                    raise ValueError("Unexpected EOF reading payload for SHA-256")
                h.update(chunk)
                rem -= len(chunk)
            if h.digest() != payload_sha256_stored:
                raise ValueError("Payload SHA-256 mismatch")
            sha_ok = True

        # Vocab map verification (non-overlap with tensor table + unique canonical IDs)
        vmap: np.ndarray | None = None
        if flags & Q4_RF_FLAG_PRUNED_VOCAB_MAP:
            vmap_bytes = pruned_vocab_size * 4
            if vocab_map_off < Q4_RF_HEADER_BYTES or vocab_map_off + vmap_bytes > data_off:
                raise ValueError("Vocab map out of bounds")
            if not (vocab_map_off + vmap_bytes <= tensor_table_off or tensor_table_off + tbl_bytes <= vocab_map_off):
                raise ValueError("Vocab map overlaps tensor descriptor table")
            f.seek(vocab_map_off)
            vmap = np.frombuffer(f.read(vmap_bytes), dtype="<u4").copy()
            if vmap.size != pruned_vocab_size:
                raise ValueError("Short read on vocab map")
            if vmap.size > 0 and int(vmap.max()) >= vocab_size:
                raise ValueError("Vocab map entry >= vocab_size")
            if len(np.unique(vmap)) != pruned_vocab_size:
                raise ValueError("Vocab map contains duplicate canonical token IDs")

        # Tensor descriptors, payload non-overlap, uniqueness & per-tensor CRC32 verification
        f.seek(tensor_table_off)
        tbl_raw = f.read(tbl_bytes)
        descs: list[dict[str, Any]] = []
        by_key: dict[tuple[int, int], dict[str, Any]] = {}
        payload_ranges: list[tuple[int, int, int]] = []
        for i in range(tensor_count):
            td = struct.unpack_from(TENSOR_DESC_FMT, tbl_raw, i * TENSOR_DESC_BYTES)
            role_id, layer_id, qtype, tflags, rows, cols, foff, bsz, tcrc = td[:9]
            exp = q4_rf_tensor_expected_bytes(qtype, rows, cols)
            if exp == 0 or bsz != exp:
                raise ValueError(f"Tensor {i} invalid size: {bsz} != {exp}")
            if foff < data_off or foff + bsz > total_file_bytes or (foff % Q4_RF_TENSOR_ALIGN) != 0:
                raise ValueError(f"Tensor {i} unaligned or out-of-bounds offset {foff}")
            if check_tensor_crc32:
                if tcrc == 0:
                    raise ValueError(f"Tensor {i} missing mandatory per-tensor CRC32 (crc32=0)")
                f.seek(foff)
                got_crc = q4_rf_crc32(f.read(bsz))
                if got_crc != tcrc:
                    raise ValueError(f"Tensor {i} CRC32 mismatch: got=0x{got_crc:08x} exp=0x{tcrc:08x}")
            key = (role_id, layer_id)
            if key in by_key:
                raise ValueError(f"Duplicate tensor descriptor for role={role_id} layer={layer_id}")
            payload_ranges.append((foff, foff + bsz, i))
            entry = {
                "role_id": role_id,
                "layer_id": layer_id,
                "qtype": qtype,
                "flags": tflags,
                "rows": rows,
                "cols": cols,
                "file_offset": foff,
                "byte_size": bsz,
                "crc32": tcrc,
            }
            descs.append(entry)
            by_key[key] = entry

        payload_ranges.sort(key=lambda x: x[0])
        for prev, curr in zip(payload_ranges, payload_ranges[1:]):
            if curr[0] < prev[1]:
                raise ValueError(
                    f"Overlapping tensor payloads: tensor {prev[2]} [{prev[0]}, {prev[1]}) "
                    f"vs tensor {curr[2]} [{curr[0]}, {curr[1]})"
                )

    # Verify all required global & per-layer tensors match exact expected shapes
    H, I, PV = hidden_size, intermediate_size, pruned_vocab_size
    C_ssm = 2 * gdn_k_heads * gdn_k_dim + gdn_v_heads * gdn_v_dim
    V_dim = gdn_v_heads * gdn_v_dim
    gqa_gated = (flags & Q4_RF_FLAG_GQA_GATED) != 0
    gqa_qkn = (flags & Q4_RF_FLAG_GQA_QK_NORM) != 0
    q_rows = gqa_q_heads * gqa_head_dim * (2 if gqa_gated else 1)

    def _req(role: int, layer: int, r: int, c: int) -> None:
        ent = by_key.get((role, layer))
        if ent is None:
            raise ValueError(f"Missing required tensor role={role} layer={layer}")
        if ent["rows"] != r or ent["cols"] != c:
            raise ValueError(
                f"Shape mismatch for role={role} layer={layer}: "
                f"got ({ent['rows']},{ent['cols']}), expected ({r},{c})"
            )

    _req(Q4_RF_ROLE_TOKEN_EMBD, -1, PV, H)
    _req(Q4_RF_ROLE_OUTPUT_NORM, -1, H, 1)
    if (Q4_RF_ROLE_LM_HEAD, -1) in by_key:
        _req(Q4_RF_ROLE_LM_HEAD, -1, PV, H)
    elif (flags & Q4_RF_FLAG_TIED_EMBED) == 0:
        raise ValueError("Missing LM_HEAD tensor and Q4_RF_FLAG_TIED_EMBED not set")

    n_gdn = 0
    n_gqa = 0
    for l in range(num_layers):
        _req(Q4_RF_ROLE_ATTN_NORM, l, H, 1)
        _req(Q4_RF_ROLE_FFN_NORM, l, H, 1)
        _req(Q4_RF_ROLE_FFN_GATE, l, I, H)
        _req(Q4_RF_ROLE_FFN_UP, l, I, H)
        _req(Q4_RF_ROLE_FFN_DOWN, l, H, I)
        if not layer_is_gqa(l, gqa_layer_mask, full_attn_interval):
            n_gdn += 1
            _req(Q4_RF_ROLE_GDN_QKV, l, C_ssm, H)
            _req(Q4_RF_ROLE_GDN_GATE, l, V_dim, H)
            _req(Q4_RF_ROLE_GDN_BETA, l, gdn_v_heads, H)
            _req(Q4_RF_ROLE_GDN_ALPHA, l, gdn_v_heads, H)
            _req(Q4_RF_ROLE_GDN_CONV1D, l, C_ssm, gdn_conv_kernel)
            _req(Q4_RF_ROLE_GDN_SSM_A, l, gdn_v_heads, 1)
            _req(Q4_RF_ROLE_GDN_DT_BIAS, l, gdn_v_heads, 1)
            _req(Q4_RF_ROLE_GDN_NORM, l, gdn_v_dim, 1)
            _req(Q4_RF_ROLE_GDN_OUT, l, H, V_dim)
        else:
            n_gqa += 1
            _req(Q4_RF_ROLE_GQA_Q, l, q_rows, H)
            _req(Q4_RF_ROLE_GQA_K, l, gqa_kv_heads * gqa_head_dim, H)
            _req(Q4_RF_ROLE_GQA_V, l, gqa_kv_heads * gqa_head_dim, H)
            _req(Q4_RF_ROLE_GQA_O, l, H, gqa_q_heads * gqa_head_dim)
            if gqa_qkn:
                _req(Q4_RF_ROLE_GQA_Q_NORM, l, gqa_head_dim, 1)
                _req(Q4_RF_ROLE_GQA_K_NORM, l, gqa_head_dim, 1)

    return {
        "verified": True,
        "sha256_verified": sha_ok,
        "header_crc32": f"0x{hdr_crc_stored:08x}",
        "payload_sha256": payload_sha256_stored.hex(),
        "total_bytes": total_file_bytes,
        "tensor_count": tensor_count,
        "num_layers": num_layers,
        "gdn_layers": n_gdn,
        "gqa_layers": n_gqa,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "pruned_vocab_size": pruned_vocab_size,
        "has_pruned_vocab_map": bool(flags & Q4_RF_FLAG_PRUNED_VOCAB_MAP),
        "flags": flags,
        "arch_name": arch_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
        "license_spdx": spdx_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
        "quant_profile": qprof_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "vocab_map_len": int(vmap.size) if vmap is not None else 0,
        "tensors": descs,
    }


# =============================================================================
# 6. HuggingFace Qwen3.5-0.8B Checkpoint -> Q4RF v1 Converter
# =============================================================================

def parse_hf_qwen35_config(config_path: Path) -> dict[str, Any]:
    """Parse HuggingFace `Qwen/Qwen3.5-0.8B` (nested `text_config` or flat text config)."""
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    tc = raw.get("text_config", raw)

    num_layers = int(tc["num_hidden_layers"])
    hidden_size = int(tc["hidden_size"])
    intermediate_size = int(tc["intermediate_size"])
    vocab_size = int(tc["vocab_size"])
    max_context_len = int(tc.get("max_position_embeddings", QWEN35_08B_MAX_CTX))

    gqa_q_heads = int(tc["num_attention_heads"])
    gqa_kv_heads = int(tc["num_key_value_heads"])
    gqa_head_dim = int(tc.get("head_dim", hidden_size // gqa_q_heads))

    rope_params = tc.get("rope_parameters", {}) or {}
    rope_theta = float(rope_params.get("rope_theta", tc.get("rope_theta", QWEN35_08B_ROPE_THETA)))
    partial_rotary = float(
        rope_params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
    )
    rope_rot_dim = int(round(gqa_head_dim * partial_rotary))
    if rope_rot_dim <= 0 or (rope_rot_dim & 1) != 0:
        rope_rot_dim = gqa_head_dim

    rms_norm_eps = float(tc.get("rms_norm_eps", QWEN35_08B_RMS_EPS))
    gdn_k_heads = int(tc.get("linear_num_key_heads", QWEN35_08B_GDN_K_HEADS))
    gdn_v_heads = int(tc.get("linear_num_value_heads", QWEN35_08B_GDN_V_HEADS))
    gdn_k_dim = int(tc.get("linear_key_head_dim", QWEN35_08B_GDN_K_DIM))
    gdn_v_dim = int(tc.get("linear_value_head_dim", QWEN35_08B_GDN_V_DIM))
    gdn_conv_kernel = int(tc.get("linear_conv_kernel_dim", QWEN35_08B_GDN_CONV_K))
    full_attn_interval = int(tc.get("full_attention_interval", QWEN35_08B_FULL_ATTN_INT))

    layer_types = tc.get("layer_types")
    gqa_layer_mask = 0
    if isinstance(layer_types, list) and len(layer_types) == num_layers:
        for idx, lt in enumerate(layer_types):
            if lt == "full_attention":
                gqa_layer_mask |= 1 << idx
    else:
        for idx in range(num_layers):
            if full_attn_interval > 0 and ((idx + 1) % full_attn_interval) == 0:
                gqa_layer_mask |= 1 << idx

    tie_word_embeddings = bool(tc.get("tie_word_embeddings", raw.get("tie_word_embeddings", True)))
    attn_output_gate = bool(tc.get("attn_output_gate", True))

    def _first_int(v: Any, default: int) -> int:
        if isinstance(v, list) and v:
            return int(v[0])
        if v is None:
            return default
        return int(v)

    eos_id = _first_int(tc.get("eos_token_id", raw.get("eos_token_id")), QWEN35_08B_EOS_ID)
    bos_id = _first_int(tc.get("bos_token_id", raw.get("bos_token_id")), QWEN35_08B_BOS_ID)
    pad_id = _first_int(tc.get("pad_token_id", raw.get("pad_token_id")), eos_id)

    return {
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "max_context_len": max_context_len,
        "gqa_q_heads": gqa_q_heads,
        "gqa_kv_heads": gqa_kv_heads,
        "gqa_head_dim": gqa_head_dim,
        "rope_rot_dim": rope_rot_dim,
        "rope_theta": rope_theta,
        "rms_norm_eps": rms_norm_eps,
        "gdn_k_heads": gdn_k_heads,
        "gdn_v_heads": gdn_v_heads,
        "gdn_k_dim": gdn_k_dim,
        "gdn_v_dim": gdn_v_dim,
        "gdn_conv_kernel": gdn_conv_kernel,
        "full_attn_interval": full_attn_interval,
        "gqa_layer_mask": gqa_layer_mask,
        "tie_word_embeddings": tie_word_embeddings,
        "attn_output_gate": attn_output_gate,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
    }


def _detect_hf_prefix(store: SafetensorsStore) -> str:
    """Detect HF Qwen3.5 text backbone tensor key prefix."""
    for pfx in ("model.language_model.", "model.language_model.model.", "language_model.model.", "model.", ""):
        if store.has(f"{pfx}embed_tokens.weight"):
            return pfx
    raise KeyError("Could not locate '*embed_tokens.weight' in safetensors checkpoint")


def pack_hf_qwen35_to_q4rf(
    model_dir: Path,
    out_path: Path,
    *,
    body_qtype_name: str = "w4_g64",
    head_qtype_name: str = "q8_row",
    embed_qtype_name: str = "auto",
    pruned_vocab_size: int | None = QWEN35_08B_PRUNED_VOCAB,
    q4vp_path: Path | None = None,
    vocab_json_path: Path | None = None,
    tie_embeddings: str = "auto",
    fold_rmsnorm_plus_one: bool = False,
    rmsnorm_plus_one: bool = True,
    arch_name: str = "qwen35-0.8b-reflex",
    license_spdx: str = "Apache-2.0",
) -> dict[str, Any]:
    """Convert a HuggingFace Qwen3.5 checkpoint directory into a verified Q4RF v1 binary."""
    model_dir = Path(model_dir)
    cfg = parse_hf_qwen35_config(model_dir / "config.json")
    store = SafetensorsStore(model_dir)
    pfx = _detect_hf_prefix(store)

    body_qt = QTYPE_NAME_TO_ID[body_qtype_name.lower()]
    head_qt = QTYPE_NAME_TO_ID[head_qtype_name.lower()]
    if embed_qtype_name.lower() == "auto":
        embed_qt = head_qt if cfg["tie_word_embeddings"] else Q4_RF_QT_F16
    else:
        embed_qt = QTYPE_NAME_TO_ID[embed_qtype_name.lower()]

    # fraQtl recipe: always keep GDN alpha/beta gate projections at Q8_ROW (or F32 in F32 mode)
    gdn_gate_ba_qt = Q4_RF_QT_F32 if body_qt == Q4_RF_QT_F32 else Q4_RF_QT_Q8_ROW

    vocab_size = cfg["vocab_size"]
    if pruned_vocab_size is None or pruned_vocab_size >= vocab_size:
        eff_pruned = vocab_size
        vmap: np.ndarray | None = None
        vocab_info: dict[str, Any] = {
            "source": "full_vocab_unpruned",
            "vocab_size": vocab_size,
            "pruned_vocab_size": vocab_size,
        }
    else:
        eff_pruned = int(pruned_vocab_size)
        vj = vocab_json_path
        if vj is None and q4vp_path is None:
            cand = model_dir / "vocab.json"
            if cand.is_file():
                vj = cand
        vmap, vocab_info = build_pruned_vocab_map(
            vocab_size=vocab_size,
            pruned_vocab_size=eff_pruned,
            q4vp_path=q4vp_path,
            vocab_json_path=vj,
            required_token_ids=(cfg["bos_token_id"], cfg["eos_token_id"], cfg["pad_token_id"]),
        )

    H = cfg["hidden_size"]
    I = cfg["intermediate_size"]
    HK, HV = cfg["gdn_k_heads"], cfg["gdn_v_heads"]
    DK, DV = cfg["gdn_k_dim"], cfg["gdn_v_dim"]
    CK = cfg["gdn_conv_kernel"]
    C_ssm = 2 * HK * DK + HV * DV
    V_dim = HV * DV
    NQ, NKV, HD = cfg["gqa_q_heads"], cfg["gqa_kv_heads"], cfg["gqa_head_dim"]

    # Detect GQA Q-gate & QK-norm from actual layer weights
    first_gqa_layer = next(
        (l for l in range(cfg["num_layers"]) if layer_is_gqa(l, cfg["gqa_layer_mask"], cfg["full_attn_interval"])),
        None,
    )
    gqa_gated = cfg["attn_output_gate"]
    gqa_qk_norm = False
    if first_gqa_layer is not None:
        q_shape = store.shape(f"{pfx}layers.{first_gqa_layer}.self_attn.q_proj.weight")
        if q_shape[0] == NQ * HD * 2:
            gqa_gated = True
        elif q_shape[0] == NQ * HD:
            gqa_gated = False
        else:
            raise ValueError(f"Unexpected GQA q_proj shape {q_shape} for NQ={NQ}, HD={HD}")
        gqa_qk_norm = (
            store.has(f"{pfx}layers.{first_gqa_layer}.self_attn.q_norm.weight")
            and store.has(f"{pfx}layers.{first_gqa_layer}.self_attn.k_norm.weight")
        )

    has_explicit_lm_head = store.has("lm_head.weight") or store.has(f"{pfx}lm_head.weight")
    lm_head_key = "lm_head.weight" if store.has("lm_head.weight") else f"{pfx}lm_head.weight"

    if tie_embeddings == "true":
        use_tied = True
    elif tie_embeddings == "false":
        use_tied = False
    else:
        use_tied = (not has_explicit_lm_head) and cfg["tie_word_embeddings"] and (embed_qt == head_qt)

    flags = Q4_RF_FLAG_HAS_PAYLOAD_SHA256
    if rmsnorm_plus_one and not fold_rmsnorm_plus_one:
        flags |= Q4_RF_FLAG_RMSNORM_PLUS_ONE
    if gqa_gated:
        flags |= Q4_RF_FLAG_GQA_GATED
    if gqa_qk_norm:
        flags |= Q4_RF_FLAG_GQA_QK_NORM
    if use_tied:
        flags |= Q4_RF_FLAG_TIED_EMBED
    if vmap is not None:
        flags |= Q4_RF_FLAG_PRUNED_VOCAB_MAP

    def _norm_f32(key: str, *, is_gdn_norm: bool = False) -> np.ndarray:
        w = store.read_f32(key).reshape(-1)
        if rmsnorm_plus_one and fold_rmsnorm_plus_one and not is_gdn_norm:
            w = (w + np.float32(1.0)).astype(np.float32)
        return w

    tensors_out: list[tuple[int, int, int, int, int, bytes]] = []

    def _append(role: int, layer: int, qtype: int, arr: np.ndarray, rows: int, cols: int, tag: str) -> None:
        raw = encode_q4rf_tensor(arr, qtype, rows, cols, name=tag)
        tensors_out.append((role, layer, qtype, rows, cols, raw))

    # Global embeddings, final norm, and optional separate lm_head
    emb_key = f"{pfx}embed_tokens.weight"
    if vmap is not None:
        emb_mat = store.read_rows_f32(emb_key, vmap)
    else:
        emb_mat = store.read_f32(emb_key)
    _append(Q4_RF_ROLE_TOKEN_EMBD, -1, embed_qt, emb_mat, eff_pruned, H, "token_embd")
    _append(Q4_RF_ROLE_OUTPUT_NORM, -1, Q4_RF_QT_F32, _norm_f32(f"{pfx}norm.weight"), H, 1, "output_norm")

    if not use_tied:
        if has_explicit_lm_head:
            lm_mat = store.read_rows_f32(lm_head_key, vmap) if vmap is not None else store.read_f32(lm_head_key)
        else:
            lm_mat = emb_mat
        _append(Q4_RF_ROLE_LM_HEAD, -1, head_qt, lm_mat, eff_pruned, H, "lm_head")

    # Per-layer trunk (18 GDN + 6 GQA for Qwen3.5-0.8B)
    q_rows = NQ * HD * (2 if gqa_gated else 1)
    for l in range(cfg["num_layers"]):
        lp = f"{pfx}layers.{l}."
        is_gqa = layer_is_gqa(l, cfg["gqa_layer_mask"], cfg["full_attn_interval"])

        _append(Q4_RF_ROLE_ATTN_NORM, l, Q4_RF_QT_F32, _norm_f32(f"{lp}input_layernorm.weight"), H, 1, f"L{l}.attn_norm")
        _append(Q4_RF_ROLE_FFN_NORM, l, Q4_RF_QT_F32, _norm_f32(f"{lp}post_attention_layernorm.weight"), H, 1, f"L{l}.ffn_norm")
        _append(Q4_RF_ROLE_FFN_GATE, l, body_qt, store.read_f32(f"{lp}mlp.gate_proj.weight"), I, H, f"L{l}.ffn_gate")
        _append(Q4_RF_ROLE_FFN_UP, l, body_qt, store.read_f32(f"{lp}mlp.up_proj.weight"), I, H, f"L{l}.ffn_up")
        _append(Q4_RF_ROLE_FFN_DOWN, l, body_qt, store.read_f32(f"{lp}mlp.down_proj.weight"), H, I, f"L{l}.ffn_down")

        if not is_gqa:
            gp = f"{lp}linear_attn."
            if store.has(f"{gp}in_proj_qkv.weight"):
                qkv_w = store.read_f32(f"{gp}in_proj_qkv.weight")
            else:
                q_w = store.read_f32(f"{gp}q_proj.weight")
                k_w = store.read_f32(f"{gp}k_proj.weight")
                v_w = store.read_f32(f"{gp}v_proj.weight")
                qkv_w = np.concatenate([q_w, k_w, v_w], axis=0)
            _append(Q4_RF_ROLE_GDN_QKV, l, body_qt, qkv_w, C_ssm, H, f"L{l}.gdn_qkv")
            _append(Q4_RF_ROLE_GDN_GATE, l, body_qt, store.read_f32(f"{gp}in_proj_z.weight"), V_dim, H, f"L{l}.gdn_gate")
            _append(Q4_RF_ROLE_GDN_BETA, l, gdn_gate_ba_qt, store.read_f32(f"{gp}in_proj_b.weight"), HV, H, f"L{l}.gdn_beta")
            _append(Q4_RF_ROLE_GDN_ALPHA, l, gdn_gate_ba_qt, store.read_f32(f"{gp}in_proj_a.weight"), HV, H, f"L{l}.gdn_alpha")

            conv_w = store.read_f32(f"{gp}conv1d.weight")
            if conv_w.ndim == 3 and conv_w.shape[1] == 1:
                conv_w = conv_w[:, 0, :]
            _append(Q4_RF_ROLE_GDN_CONV1D, l, Q4_RF_QT_F32, conv_w, C_ssm, CK, f"L{l}.gdn_conv1d")

            # CRITICAL: HF stores A_log; Q4RF stores ssm_a = -exp(A_log) <= 0.0
            a_log = store.read_f32(f"{gp}A_log").reshape(-1)
            ssm_a = (-np.exp(a_log.astype(np.float64))).astype(np.float32)
            if not np.all(np.isfinite(ssm_a)) or not np.all(ssm_a <= 0.0):
                raise ValueError(f"Invalid GDN ssm_a derived from A_log at layer {l}")
            _append(Q4_RF_ROLE_GDN_SSM_A, l, Q4_RF_QT_F32, ssm_a, HV, 1, f"L{l}.gdn_ssm_a")

            dt_bias = store.read_f32(f"{gp}dt_bias").reshape(-1)
            _append(Q4_RF_ROLE_GDN_DT_BIAS, l, Q4_RF_QT_F32, dt_bias, HV, 1, f"L{l}.gdn_dt_bias")

            # CRITICAL: GDN output RMSNorm is NEVER zero-centered (+1)!
            gdn_norm = _norm_f32(f"{gp}norm.weight", is_gdn_norm=True)
            _append(Q4_RF_ROLE_GDN_NORM, l, Q4_RF_QT_F32, gdn_norm, DV, 1, f"L{l}.gdn_norm")

            _append(Q4_RF_ROLE_GDN_OUT, l, body_qt, store.read_f32(f"{gp}out_proj.weight"), H, V_dim, f"L{l}.gdn_out")
        else:
            ap = f"{lp}self_attn."
            _append(Q4_RF_ROLE_GQA_Q, l, body_qt, store.read_f32(f"{ap}q_proj.weight"), q_rows, H, f"L{l}.gqa_q")
            _append(Q4_RF_ROLE_GQA_K, l, body_qt, store.read_f32(f"{ap}k_proj.weight"), NKV * HD, H, f"L{l}.gqa_k")
            _append(Q4_RF_ROLE_GQA_V, l, body_qt, store.read_f32(f"{ap}v_proj.weight"), NKV * HD, H, f"L{l}.gqa_v")
            _append(Q4_RF_ROLE_GQA_O, l, body_qt, store.read_f32(f"{ap}o_proj.weight"), H, NQ * HD, f"L{l}.gqa_o")
            if gqa_qk_norm:
                _append(Q4_RF_ROLE_GQA_Q_NORM, l, Q4_RF_QT_F32, _norm_f32(f"{ap}q_norm.weight"), HD, 1, f"L{l}.gqa_q_norm")
                _append(Q4_RF_ROLE_GQA_K_NORM, l, Q4_RF_QT_F32, _norm_f32(f"{ap}k_norm.weight"), HD, 1, f"L{l}.gqa_k_norm")

    qprof = (
        f"{QTYPE_ID_TO_NAME[body_qt]}-body-{QTYPE_ID_TO_NAME[head_qt]}-head"
        + ("-tied" if use_tied else "")
    )
    hdr_cfg = dict(cfg)
    hdr_cfg["pruned_vocab_size"] = eff_pruned
    hdr_cfg["flags"] = flags

    summary = write_q4rf_container(
        out_path,
        cfg=hdr_cfg,
        tensors=tensors_out,
        pruned_to_canon=vmap,
        arch_name=arch_name,
        license_spdx=license_spdx,
        quant_profile=qprof,
        compute_tensor_crc32=True,
    )
    verify_res = verify_q4rf_file(out_path, check_sha256=True, check_tensor_crc32=True)
    summary["vocab_pruning"] = vocab_info
    summary["verified"] = verify_res["verified"]
    summary["sha256_verified"] = verify_res["sha256_verified"]
    summary["gdn_layers"] = verify_res["gdn_layers"]
    summary["gqa_layers"] = verify_res["gqa_layers"]
    return summary


# =============================================================================
# 7. Exact Full-System Byte Accounting Estimator & Synthetic Mini HF Generator
# =============================================================================

def estimate_qwen35_08b_bytes(
    *,
    body_qtype_name: str = "w4_g64",
    head_qtype_name: str = "q8_row",
    embed_qtype_name: str = "auto",
    pruned_vocab_size: int = QWEN35_08B_PRUNED_VOCAB,
    tied: bool = True,
) -> dict[str, Any]:
    """Compute exact byte-level Q4RF v1 size breakdown for Qwen/Qwen3.5-0.8B."""
    body_qt = QTYPE_NAME_TO_ID[body_qtype_name.lower()]
    head_qt = QTYPE_NAME_TO_ID[head_qtype_name.lower()]
    embed_qt = head_qt if embed_qtype_name.lower() == "auto" and tied else (
        Q4_RF_QT_F16 if embed_qtype_name.lower() == "auto" else QTYPE_NAME_TO_ID[embed_qtype_name.lower()]
    )
    ba_qt = Q4_RF_QT_F32 if body_qt == Q4_RF_QT_F32 else Q4_RF_QT_Q8_ROW

    H, I = QWEN35_08B_HIDDEN, QWEN35_08B_INTERMEDIATE
    HK, HV = QWEN35_08B_GDN_K_HEADS, QWEN35_08B_GDN_V_HEADS
    DK, DV, CK = QWEN35_08B_GDN_K_DIM, QWEN35_08B_GDN_V_DIM, QWEN35_08B_GDN_CONV_K
    C_ssm = 2 * HK * DK + HV * DV
    V_dim = HV * DV
    NQ, NKV, HD = QWEN35_08B_GQA_Q_HEADS, QWEN35_08B_GQA_KV_HEADS, QWEN35_08B_GQA_HEAD_DIM
    PV = int(pruned_vocab_size)

    emb_b = q4_rf_tensor_expected_bytes(embed_qt, PV, H)
    lm_b = 0 if (tied and embed_qt == head_qt) else q4_rf_tensor_expected_bytes(head_qt, PV, H)
    norm_b = q4_rf_tensor_expected_bytes(Q4_RF_QT_F32, H, 1)

    mlp_1l = (
        2 * q4_rf_tensor_expected_bytes(Q4_RF_QT_F32, H, 1)
        + 2 * q4_rf_tensor_expected_bytes(body_qt, I, H)
        + q4_rf_tensor_expected_bytes(body_qt, H, I)
    )
    gdn_1l = (
        q4_rf_tensor_expected_bytes(body_qt, C_ssm, H)
        + q4_rf_tensor_expected_bytes(body_qt, V_dim, H)
        + 2 * q4_rf_tensor_expected_bytes(ba_qt, HV, H)
        + q4_rf_tensor_expected_bytes(Q4_RF_QT_F32, C_ssm, CK)
        + 2 * q4_rf_tensor_expected_bytes(Q4_RF_QT_F32, HV, 1)
        + q4_rf_tensor_expected_bytes(Q4_RF_QT_F32, DV, 1)
        + q4_rf_tensor_expected_bytes(body_qt, H, V_dim)
    )
    gqa_1l = (
        q4_rf_tensor_expected_bytes(body_qt, NQ * HD * 2, H)
        + 2 * q4_rf_tensor_expected_bytes(body_qt, NKV * HD, H)
        + q4_rf_tensor_expected_bytes(body_qt, H, NQ * HD)
        + 2 * q4_rf_tensor_expected_bytes(Q4_RF_QT_F32, HD, 1)
    )

    n_tensors = 2 + (0 if lm_b == 0 else 1) + 24 * 5 + 18 * 9 + 6 * 6
    vmap_b = PV * 4 if PV < QWEN35_08B_VOCAB else 0
    meta_b = align_up(align_up(Q4_RF_HEADER_BYTES + n_tensors * TENSOR_DESC_BYTES) + vmap_b)
    trunk_b = 24 * mlp_1l + 18 * gdn_1l + 6 * gqa_1l
    total_b = meta_b + emb_b + lm_b + norm_b + trunk_b + n_tensors * 32  # upper bound with <=32B avg pad

    # Exact runtime persistent state (18 GDN FP32 S_mat + conv_hist + 6 GQA FP16 KV @ 4K ctx)
    gdn_state_b = 18 * (HV * DK * DV + C_ssm * (CK - 1)) * 4
    gqa_kv_4k_f16_b = 6 * (4096 * NKV * HD * 2) * 2
    return {
        "model": "Qwen/Qwen3.5-0.8B",
        "body_qtype": body_qtype_name,
        "head_qtype": head_qtype_name,
        "embed_qtype": QTYPE_ID_TO_NAME[embed_qt],
        "tied": bool(lm_b == 0),
        "pruned_vocab_size": PV,
        "tensor_count": n_tensors,
        "trunk_bytes": trunk_b,
        "trunk_mb": round(trunk_b / 1e6, 2),
        "vocab_bytes": emb_b + lm_b + vmap_b,
        "vocab_mb": round((emb_b + lm_b + vmap_b) / 1e6, 2),
        "est_total_bytes": total_b,
        "est_total_mb": round(total_b / 1e6, 2),
        "est_total_mib": round(total_b / (1024.0 * 1024.0), 2),
        "runtime_gdn_fp32_state_mib": round(gdn_state_b / (1024.0 * 1024.0), 2),
        "runtime_gqa_kv_4k_fp16_mib": round(gqa_kv_4k_f16_b / (1024.0 * 1024.0), 2),
    }


def build_synthetic_mini_hf_dir(
    out_dir: Path,
    *,
    num_layers: int = 4,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    vocab_size: int = 512,
    gqa_q_heads: int = 4,
    gqa_kv_heads: int = 2,
    gqa_head_dim: int = 64,
    gdn_k_heads: int = 2,
    gdn_v_heads: int = 4,
    gdn_k_dim: int = 32,
    gdn_v_dim: int = 32,
    gdn_conv_kernel: int = 4,
    tie_word_embeddings: bool = True,
    seed: int = 20260417,
) -> Path:
    """Write a complete synthetic Qwen3.5 HF checkpoint (3 GDN + 1 GQA) for end-to-end testing."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    layer_types = ["full_attention" if ((l + 1) % 4 == 0) else "linear_attention" for l in range(num_layers)]
    cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": tie_word_embeddings,
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": num_layers,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "vocab_size": vocab_size,
            "max_position_embeddings": 256,
            "num_attention_heads": gqa_q_heads,
            "num_key_value_heads": gqa_kv_heads,
            "head_dim": gqa_head_dim,
            "attn_output_gate": True,
            "full_attention_interval": 4,
            "layer_types": layer_types,
            "linear_num_key_heads": gdn_k_heads,
            "linear_num_value_heads": gdn_v_heads,
            "linear_key_head_dim": gdn_k_dim,
            "linear_value_head_dim": gdn_v_dim,
            "linear_conv_kernel_dim": gdn_conv_kernel,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": tie_word_embeddings,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    H, I = hidden_size, intermediate_size
    C_ssm = 2 * gdn_k_heads * gdn_k_dim + gdn_v_heads * gdn_v_dim
    V_dim = gdn_v_heads * gdn_v_dim
    pfx = "model.language_model."

    def _w(shape: tuple[int, ...], scale: float) -> np.ndarray:
        return rng.uniform(-scale, scale, size=shape).astype(np.float32)

    tensors: dict[str, np.ndarray] = {
        f"{pfx}embed_tokens.weight": _w((vocab_size, H), 0.30),
        # Zero-centered RMSNorm weights (Qwen3.5 uses 1 + w)
        f"{pfx}norm.weight": _w((H,), 0.08),
    }
    if not tie_word_embeddings:
        tensors["lm_head.weight"] = _w((vocab_size, H), 0.25)

    for l in range(num_layers):
        lp = f"{pfx}layers.{l}."
        tensors[f"{lp}input_layernorm.weight"] = _w((H,), 0.06)
        tensors[f"{lp}post_attention_layernorm.weight"] = _w((H,), 0.06)
        tensors[f"{lp}mlp.gate_proj.weight"] = _w((I, H), 0.08)
        tensors[f"{lp}mlp.up_proj.weight"] = _w((I, H), 0.08)
        tensors[f"{lp}mlp.down_proj.weight"] = _w((H, I), 0.04)

        if layer_types[l] == "linear_attention":
            gp = f"{lp}linear_attn."
            tensors[f"{gp}in_proj_qkv.weight"] = _w((C_ssm, H), 0.08)
            tensors[f"{gp}in_proj_z.weight"] = _w((V_dim, H), 0.08)
            tensors[f"{gp}in_proj_b.weight"] = _w((gdn_v_heads, H), 0.12)
            tensors[f"{gp}in_proj_a.weight"] = _w((gdn_v_heads, H), 0.12)
            tensors[f"{gp}conv1d.weight"] = _w((C_ssm, 1, gdn_conv_kernel), 0.20)
            # A_log so ssm_a = -exp(A_log) in [-2.0, -0.1]
            tensors[f"{gp}A_log"] = rng.uniform(-2.0, 0.2, size=(gdn_v_heads,)).astype(np.float32)
            tensors[f"{gp}dt_bias"] = rng.uniform(-0.8, 0.4, size=(gdn_v_heads,)).astype(np.float32)
            # GDN norm is centered at 1.0 (NEVER +1!)
            tensors[f"{gp}norm.weight"] = rng.uniform(0.85, 1.15, size=(gdn_v_dim,)).astype(np.float32)
            tensors[f"{gp}out_proj.weight"] = _w((H, V_dim), 0.04)
        else:
            ap = f"{lp}self_attn."
            tensors[f"{ap}q_proj.weight"] = _w((gqa_q_heads * gqa_head_dim * 2, H), 0.08)
            tensors[f"{ap}k_proj.weight"] = _w((gqa_kv_heads * gqa_head_dim, H), 0.08)
            tensors[f"{ap}v_proj.weight"] = _w((gqa_kv_heads * gqa_head_dim, H), 0.08)
            tensors[f"{ap}o_proj.weight"] = _w((H, gqa_q_heads * gqa_head_dim), 0.04)
            tensors[f"{ap}q_norm.weight"] = _w((gqa_head_dim,), 0.08)
            tensors[f"{ap}k_norm.weight"] = _w((gqa_head_dim,), 0.08)

    write_safetensors_file(out_dir / "model.safetensors", tensors, metadata={"format": "pt"})
    return out_dir


# =============================================================================
# 8. CLI Entry Point
# =============================================================================

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pack HuggingFace Qwen3.5-0.8B safetensors into a bare-metal Q4RF v1 (.q4rf) container."
    )
    parser.add_argument("--hf-dir", type=Path, default=None, help="HF Qwen3.5 model directory (config.json + *.safetensors)")
    parser.add_argument("--out", type=Path, default=None, help="Output .q4rf file path")
    parser.add_argument(
        "--body-qtype",
        choices=("w4_g64", "q4_0", "q8_row", "f16", "f32"),
        default="w4_g64",
        help="Quantization codec for trunk linear layers (default: w4_g64)",
    )
    parser.add_argument(
        "--head-qtype",
        choices=("q8_row", "f16", "f32"),
        default="q8_row",
        help="Quantization codec for lm_head (default: q8_row)",
    )
    parser.add_argument(
        "--embed-qtype",
        choices=("auto", "q8_row", "f16", "w4_g64", "q4_0", "f32"),
        default="auto",
        help="Quantization codec for token_embd (default: auto = q8_row when tied, f16 when untied)",
    )
    parser.add_argument(
        "--pruned-vocab-size",
        type=int,
        default=QWEN35_08B_PRUNED_VOCAB,
        help="Pruned vocab row count (default: 65536; set 0 or --no-vocab-prune for full 248,320)",
    )
    parser.add_argument("--no-vocab-prune", action="store_true", help="Disable 64K vocab pruning (keep full vocab)")
    parser.add_argument("--q4vp", type=Path, default=None, help="Prebuilt Q4VP stratified vocab permutation file")
    parser.add_argument(
        "--vocab-json",
        type=Path,
        default=None,
        help="Canonical vocab.json for stratified 64K pruning (pins 100%% of Arabic tokens)",
    )
    parser.add_argument(
        "--tie-embeddings",
        choices=("auto", "true", "false"),
        default="auto",
        help="Tie lm_head to token_embd via Q4_RF_FLAG_TIED_EMBED (default: auto)",
    )
    parser.add_argument(
        "--fold-rmsnorm-plus-one",
        action="store_true",
        help="Pre-add +1.0 to zero-centered RMSNorm weights and clear Q4_RF_FLAG_RMSNORM_PLUS_ONE",
    )
    parser.add_argument("--arch-name", default="qwen35-0.8b-reflex", help="Architecture tag in Q4RF header")
    parser.add_argument("--license-spdx", default="Apache-2.0", help="SPDX license tag in Q4RF header")
    parser.add_argument("--verify-only", type=Path, default=None, help="Verify an existing .q4rf file and exit")
    parser.add_argument(
        "--estimate-qwen35-08b",
        action="store_true",
        help="Print exact byte & RAM budget estimate for Qwen/Qwen3.5-0.8B and exit",
    )
    parser.add_argument(
        "--synthetic-mini",
        action="store_true",
        help="Generate and pack a synthetic 4L (3 GDN + 1 GQA) mini .q4rf at --out",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.verify_only is not None:
        res = verify_q4rf_file(args.verify_only, check_sha256=True, check_tensor_crc32=True)
        res_out = {k: v for k, v in res.items() if k != "tensors"}
        print(json.dumps(res_out, indent=2))
        return 0

    if args.estimate_qwen35_08b:
        pv = QWEN35_08B_VOCAB if (args.no_vocab_prune or args.pruned_vocab_size <= 0) else args.pruned_vocab_size
        est = estimate_qwen35_08b_bytes(
            body_qtype_name=args.body_qtype,
            head_qtype_name=args.head_qtype,
            embed_qtype_name=args.embed_qtype,
            pruned_vocab_size=pv,
            tied=(args.tie_embeddings != "false"),
        )
        print(json.dumps(est, indent=2))
        return 0

    if args.synthetic_mini:
        if args.out is None:
            parser.error("--synthetic-mini requires --out <path.q4rf>")
        import tempfile

        with tempfile.TemporaryDirectory(prefix="q4rf_mini_") as td:
            hf_tmp = build_synthetic_mini_hf_dir(Path(td) / "hf_mini")
            pv = None if args.no_vocab_prune else min(64, 512)
            summary = pack_hf_qwen35_to_q4rf(
                hf_tmp,
                args.out,
                body_qtype_name=args.body_qtype,
                head_qtype_name=args.head_qtype,
                embed_qtype_name=args.embed_qtype,
                pruned_vocab_size=pv,
                tie_embeddings=args.tie_embeddings,
                fold_rmsnorm_plus_one=args.fold_rmsnorm_plus_one,
                arch_name=args.arch_name,
                license_spdx=args.license_spdx,
            )
        print(json.dumps(summary, indent=2))
        return 0

    if args.hf_dir is None or args.out is None:
        parser.error("Provide --hf-dir and --out (or --verify-only / --estimate-qwen35-08b / --synthetic-mini)")

    pv = None if (args.no_vocab_prune or args.pruned_vocab_size <= 0) else args.pruned_vocab_size
    summary = pack_hf_qwen35_to_q4rf(
        args.hf_dir,
        args.out,
        body_qtype_name=args.body_qtype,
        head_qtype_name=args.head_qtype,
        embed_qtype_name=args.embed_qtype,
        pruned_vocab_size=pv,
        q4vp_path=args.q4vp,
        vocab_json_path=args.vocab_json,
        tie_embeddings=args.tie_embeddings,
        fold_rmsnorm_plus_one=args.fold_rmsnorm_plus_one,
        arch_name=args.arch_name,
        license_spdx=args.license_spdx,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
