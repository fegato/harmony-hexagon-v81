#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""pack_v7_fitq2_q4rm.py — Harmony V7 FITQ 2.0 Sharded `safetensors` -> `.q4rm` Packer & Verifier.

Zero-PyTorch-required (pure Python + NumPy) importer that verifies a FITQ 2.0 Container v2
sharded `safetensors` checkpoint (`fitq2_manifest_reader.py`), transposes `input_major`
`[K/16, N/16, W]` streams into Harmony HVX-lockstep `TILE32` (`Q4_LAYOUT_HVX_FITQ2_32 = 10`)
self-contained 128B `"FTQ2"` matrix blobs with unconditional FP32 `s_row` and block-128 `A8`
metadata, enforces up to `--max-expert-codes 3` per MoE layer, and enforces Harmony's hard
`<= 12,168,454,144 B` (100%-RAM on 16 GB phones) `.q4rm` container ceiling.

Binary ABI matches `include/q4_format.h` & `hw_quant/v4/fitq2_ref.h` 1:1:
  - `q4_qtype_t`: `Q4_QT_HVX_FITQ2_FQ0P5 = 80` .. `FQ6 = 94`, `PLAIN8 = 95` (`code_id = qt - 80`)
  - `q4_layout_mode_t`: `Q4_LAYOUT_HVX_FITQ2_32 = 10` (leaves FITQ 1.0 `FTQ1` / layout `7` untouched)
  - 128-byte `q4_fitq2_mat_hdr_t` (`"FTQ2"`, `<IHHHHHHIIffIIIIII72s`):
      @0  u32 magic = 0x32515446 ("FTQ2" LE)
      @4  u16 version = 2
      @6  u16 code_id (0..14 = fq0p5..fq6, 15 = plain8)
      @8  u16 flags (bit0=IN_SIGNS, bit1=OUT_SIGNS, bit2=SROW_FP32, bit3=TILE_INMAJOR, bit4=SIGNED_I8)
      @10 u16 a8_block_size (128 default; 0 = whole-token/A16; or power-of-2 >= 16)
      @12 u16 rot_in, @14 u16 rot_out
      @16 u32 n_rows, @20 u32 n_cols
      @24 f32 unit_f32, @28 f32 centre_f32
      @32 u32 tile_words (W: 4..48; 64 for plain8)
      @36 u32 tiles_off, @40 u32 srow_off, @44 u32 insign_off, @48 u32 outsign_off
      @52 u32 total_bytes, @56..127 u8 reserved[72]

Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
Apache-2.0 / CC-BY-4.0.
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
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
HW_QUANT_DIR = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from fitq2_manifest_reader import (  # noqa: E402
    ALL_15_FQ2_CODES,
    FP32_MIN_NORMAL,
    FQ2_CODES,
    FQ2_CODE_BY_ID,
    Fitq2CheckpointReader,
    Fitq2FormatError,
    NORMATIVE_WEIGHTS_SHA256_V2,
    PureSafetensorsShard,
    decode_ring_u8,
    get_fq2_code,
    packedrow_words,
    verify_normative_weights_sha256_vector,
    write_fitq2_checkpoint,
)

# =============================================================================
# 1. Canonical Harmony `.q4rm` & FITQ 2.0 (`FTQ2`) Binary ABI Constants
# =============================================================================

Q4_MAGIC_RM = 0x4D523451
Q4_FORMAT_VERSION = 0x00010000
Q4_HEADER_BYTES = 4096
Q4_ALIGN_VEC = 128
Q4_ALIGN_PAGE = 4096
Q4_LAYER_GLOBAL = 0xFFFF

# Hard 16 GB phone 100%-RAM container ceiling (must NEVER be exceeded!)
V7_MAX_Q4RM_BYTES = 12_168_454_144

Q4_MODEL_FLAG_GDN_PAIR_GROUPED = 1 << 0
Q4_MODEL_FLAG_HAS_MTP = 1 << 1
Q4_MODEL_FLAG_HAS_TOKEN_EMBD = 1 << 2
Q4_MODEL_FLAG_SSM_A_NEGATED = 1 << 4
Q4_MODEL_FLAG_HAS_CRC32 = 1 << 6
Q4_MODEL_FLAG_HAS_SPLIT_HC = 1 << 8
Q4_MODEL_FLAG_HAS_SPLIT_QKVZ = 1 << 9
Q4_MODEL_FLAG_HAS_SPLIT_BA = 1 << 10

Q4_TFLAG_PAGE_ALIGNED = 1 << 4
Q4_TFLAG_ODIRECT_STREAM = 1 << 5
Q4_TFLAG_PROMOTED_F32 = 1 << 6
Q4_TFLAG_NORM_PLUS_ONE = 1 << 9

Q4_EFLAG_FWHT_GATE_UP = 1 << 4
Q4_EFLAG_FWHT_DOWN = 1 << 5
Q4_EFLAG_FWHT_SIGNS = 1 << 6
Q4_EFLAG_IS_MTP_EXPERT = 1 << 7
Q4_EFLAG_PIN_HINT = 1 << 8

Q4_MHINT_DENSE = 0
Q4_MHINT_LM_HEAD = 1
Q4_MHINT_EMBD_ODIRECT = 2
Q4_MHINT_MTP_DENSE = 3

Q4_SCALE_FP16 = 0
Q4_SCALE_FP32 = 2

Q4_QT_F32 = 0
Q4_QT_F16 = 1
Q4_QT_BF16 = 2
Q4_QT_HVX_Q8_G64 = 40
Q4_QT_HVX_W6_G64 = 41
Q4_QT_HVX_W4_G64 = 42
Q4_QT_HVX_P12_BF16 = 64

# Frozen additive FITQ 2.0 qtype IDs (80..95; contiguous code_id = qt - 80)
Q4_QT_HVX_FITQ2_BASE = 80
Q4_QT_HVX_FITQ2_FQ0P5 = 80
Q4_QT_HVX_FITQ2_FQ0P75 = 81
Q4_QT_HVX_FITQ2_FQ1 = 82
Q4_QT_HVX_FITQ2_FQ1P25 = 83
Q4_QT_HVX_FITQ2_FQ1P5 = 84
Q4_QT_HVX_FITQ2_FQ1P75 = 85
Q4_QT_HVX_FITQ2_FQ2 = 86
Q4_QT_HVX_FITQ2_FQ2P5 = 87
Q4_QT_HVX_FITQ2_FQ3 = 88
Q4_QT_HVX_FITQ2_FQ3P5 = 89
Q4_QT_HVX_FITQ2_FQ4 = 90
Q4_QT_HVX_FITQ2_FQ4P5 = 91
Q4_QT_HVX_FITQ2_FQ5 = 92
Q4_QT_HVX_FITQ2_FQ5P5 = 93
Q4_QT_HVX_FITQ2_FQ6 = 94
Q4_QT_HVX_FITQ2_PLAIN8 = 95

Q4_LAYOUT_ROW_MAJOR = 3
Q4_LAYOUT_HVX_TILE32 = 5
Q4_LAYOUT_HVX_FITQ32 = 7
Q4_LAYOUT_HVX_P12 = 8
Q4_LAYOUT_HVX_FITQ2_32 = 10  # Distinct fail-closed FITQ 2.0 layout mode

# Canonical Qwen4-35B-A3B Dense / Global Tensor IDs (`include/q4_format.h`)
Q4_TID_TOKEN_EMBD = 1
Q4_TID_OUTPUT_LM_HEAD = 2
Q4_TID_OUTPUT_HC_NORM = 3
Q4_TID_OUTPUT_HC_DOWN = 4
Q4_TID_OUTPUT_HC_UP = 5
Q4_TID_HC_ATTN_NORM = 10
Q4_TID_HC_ATTN_UP = 12
Q4_TID_HC_FFN_NORM = 13
Q4_TID_HC_FFN_UP = 15
Q4_TID_HC_ATTN_DOWN = 16
Q4_TID_HC_ATTN_INJECT = 17
Q4_TID_HC_FFN_DOWN = 18
Q4_TID_HC_FFN_INJECT = 19
Q4_TID_SSM_CONV1D = 21
Q4_TID_SSM_A = 23
Q4_TID_SSM_DT_BIAS = 24
Q4_TID_SSM_NORM = 25
Q4_TID_SSM_OUT = 26
Q4_TID_GDN_QKV = 27
Q4_TID_GDN_GATE = 28
Q4_TID_SSM_BETA = 29
Q4_TID_SSM_ALPHA = 30
Q4_TID_ATTN_Q = 40
Q4_TID_ATTN_K = 41
Q4_TID_ATTN_V = 42
Q4_TID_ATTN_Q_NORM = 43
Q4_TID_ATTN_K_NORM = 44
Q4_TID_ATTN_OUTPUT = 45
Q4_TID_INDEXER_Q_PROJ = 46
Q4_TID_INDEXER_K_PROJ = 47
Q4_TID_INDEXER_Q_NORM = 48
Q4_TID_INDEXER_K_NORM = 49
Q4_TID_PLE_KEY = 60
Q4_TID_PLE_VALUE = 61
Q4_TID_PLE_NORM_KEY = 62
Q4_TID_PLE_NORM_QUERY = 63
Q4_TID_PLE_CONV1D = 64
Q4_TID_PLE_NORM_CONV = 65
Q4_TID_FFN_GATE_INP = 70
Q4_TID_FFN_GATE_INP_SHEXP = 71
Q4_TID_FFN_GATE_SHEXP = 72
Q4_TID_FFN_UP_SHEXP = 73
Q4_TID_FFN_DOWN_SHEXP = 74

# Canonical Qwen4 Layer-1 PLE / Engram defaults (`include/q4_format.h`)
Q4_QSA_LAYER_MASK_DEF = 0x0000008888888888
Q4_PLE_MULTIPLIERS_DEF = (23703573157769, 20109073645365, 8052911324071, 0)
Q4_PLE_HEAD_VOCAB_DEF = (
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
)

# Required dense TID sets for fail-closed standalone completeness verification
REQUIRED_GLOBAL_TIDS: Tuple[int, ...] = (
    Q4_TID_TOKEN_EMBD,
    Q4_TID_OUTPUT_LM_HEAD,
    Q4_TID_OUTPUT_HC_NORM,
    Q4_TID_OUTPUT_HC_DOWN,
    Q4_TID_OUTPUT_HC_UP,
)
REQUIRED_COMMON_LAYER_TIDS: Tuple[int, ...] = (
    Q4_TID_HC_ATTN_NORM,
    Q4_TID_HC_ATTN_DOWN,
    Q4_TID_HC_ATTN_INJECT,
    Q4_TID_HC_ATTN_UP,
    Q4_TID_HC_FFN_NORM,
    Q4_TID_HC_FFN_DOWN,
    Q4_TID_HC_FFN_INJECT,
    Q4_TID_HC_FFN_UP,
    Q4_TID_FFN_GATE_INP,
    Q4_TID_FFN_GATE_INP_SHEXP,
    Q4_TID_FFN_GATE_SHEXP,
    Q4_TID_FFN_UP_SHEXP,
    Q4_TID_FFN_DOWN_SHEXP,
)
REQUIRED_GDN_LAYER_TIDS: Tuple[int, ...] = (
    Q4_TID_GDN_QKV,
    Q4_TID_GDN_GATE,
    Q4_TID_SSM_BETA,
    Q4_TID_SSM_ALPHA,
    Q4_TID_SSM_A,
    Q4_TID_SSM_DT_BIAS,
    Q4_TID_SSM_CONV1D,
    Q4_TID_SSM_NORM,
    Q4_TID_SSM_OUT,
)
REQUIRED_QSA_LAYER_TIDS: Tuple[int, ...] = (
    Q4_TID_ATTN_Q,
    Q4_TID_ATTN_K,
    Q4_TID_ATTN_V,
    Q4_TID_ATTN_Q_NORM,
    Q4_TID_ATTN_K_NORM,
    Q4_TID_ATTN_OUTPUT,
    Q4_TID_INDEXER_Q_PROJ,
    Q4_TID_INDEXER_K_PROJ,
    Q4_TID_INDEXER_Q_NORM,
    Q4_TID_INDEXER_K_NORM,
)
REQUIRED_PLE_LAYER_TIDS: Tuple[int, ...] = (
    Q4_TID_PLE_KEY,
    Q4_TID_PLE_VALUE,
    Q4_TID_PLE_NORM_KEY,
    Q4_TID_PLE_NORM_QUERY,
    Q4_TID_PLE_CONV1D,
    Q4_TID_PLE_NORM_CONV,
)
F16_FASTPATH_TIDS = frozenset({
    Q4_TID_HC_ATTN_INJECT,
    Q4_TID_HC_FFN_INJECT,
    Q4_TID_SSM_BETA,
    Q4_TID_SSM_ALPHA,
})

# 128-byte self-contained FTQ2 header
Q4_FITQ2_MAT_MAGIC = 0x32515446  # "FTQ2" little-endian
Q4_FITQ2_MAT_VERSION = 2
Q4_FITQ2_FLAG_IN_SIGNS = 1 << 0
Q4_FITQ2_FLAG_OUT_SIGNS = 1 << 1
Q4_FITQ2_FLAG_SROW_FP32 = 1 << 2
Q4_FITQ2_FLAG_TILE_INMAJOR = 1 << 3
Q4_FITQ2_FLAG_SIGNED_I8 = 1 << 4
Q4_FITQ2_PLAIN8_CODE_ID = 15
Q4_FITQ2_PLAIN8_TILE_WORDS = 64

_TDESC_FMT = "<QQ4I6I6I4I4H4BIb15B"
_EDESC_FMT = "<Q8I5I5I5I4HBbHIIfI"
_AUDIT_FMT = "<6Iff"
_FTQ2_HDR_FMT = "<IHHHHHHIIffIIIIII72s"
assert struct.calcsize(_TDESC_FMT) == 128
assert struct.calcsize(_EDESC_FMT) == 128
assert struct.calcsize(_AUDIT_FMT) == 32
assert struct.calcsize(_FTQ2_HDR_FMT) == 128

FITQ2_CODE_TO_QT: Dict[str, int] = {name: Q4_QT_HVX_FITQ2_BASE + FQ2_CODES[name].code_id for name in ALL_15_FQ2_CODES}
FITQ2_CODE_TO_QT["plain8"] = Q4_QT_HVX_FITQ2_PLAIN8
FITQ2_QT_TO_NAME: Dict[int, str] = {v: k for k, v in FITQ2_CODE_TO_QT.items()}

IMMUTABLE_DIRS = (
    (HW_QUANT_DIR / "out").resolve(),
    (HW_QUANT_DIR / "out_v2").resolve(),
    (HW_QUANT_DIR / "out_v3").resolve(),
    (HW_QUANT_DIR / "v3").resolve(),
)

# Regexes matching BOTH Morrowmake/fitq@v2.0.0 canonical `qwen4_exp` names (`.gate_up`, `.down`)
# AND legacy HF names (`.gate_up_proj`, `.gate_proj`, `.up_proj`, `.down_proj`, `.w1/.w2/.w3`)!
_EXPERT_SEP_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|gate|up|down|w1|w2|w3)(?:\.weight)?$"
)
_EXPERT_FUSED_GU_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(\d+)\.(?:gate_up_proj|gate_up)(?:\.weight)?$"
)
_ROUTER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.gate(?:\.weight)?$")
_LAYER_SUB_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def _check_not_immutable(out_path: Path) -> None:
    res = out_path.resolve()
    for prot in IMMUTABLE_DIRS:
        if res.parent == prot or prot in res.parents:
            raise RuntimeError(f"Refusing to write inside immutable directory {prot}: {res}")


def recompute_header_crc32(hdr: bytearray) -> int:
    struct.pack_into("<I", hdr, 24, 0)
    crc = zlib.crc32(hdr[:Q4_HEADER_BYTES]) & 0xFFFFFFFF
    struct.pack_into("<I", hdr, 24, crc)
    return crc


def copy_range(src, dst, offset: int, nbytes: int, chunk: int = 16 * 1024 * 1024) -> None:
    src.seek(offset)
    rem = nbytes
    while rem > 0:
        buf = src.read(min(chunk, rem))
        if not buf:
            raise EOFError(f"Unexpected EOF copying {nbytes} B from offset {offset} ({rem} B left)")
        dst.write(buf)
        rem -= len(buf)


def crc32_file(path: Path, offset: int, nbytes: int, chunk: int = 16 * 1024 * 1024) -> int:
    crc = 0
    with path.open("rb") as f:
        f.seek(offset)
        rem = nbytes
        while rem > 0:
            buf = f.read(min(chunk, rem))
            if not buf:
                raise EOFError(f"Unexpected EOF computing CRC32 of {path}")
            crc = zlib.crc32(buf, crc)
            rem -= len(buf)
    return crc & 0xFFFFFFFF


# =============================================================================
# 2. FTQ2 Layout, `input_major` -> HVX `TILE32` Transpose & FP32 Scale Audit
# =============================================================================

def ftq2_matrix_layout(
    n_rows: int,
    n_cols: int,
    code_name: str,
    has_in: bool,
    has_out: bool,
) -> Tuple[int, int, int, int, int]:
    """Return exact 128B-aligned `(tiles_off, srow_off, insign_off, outsign_off, total_bytes)`."""
    if n_rows <= 0 or (n_rows % 16) != 0:
        raise Fitq2FormatError(f"FTQ2 n_rows={n_rows} must be a positive multiple of 16")
    if n_cols <= 0 or (n_cols % 16) != 0:
        raise Fitq2FormatError(f"FTQ2 n_cols={n_cols} must be a positive multiple of 16")

    tiles_off = 128
    if code_name == "plain8":
        tiles_bytes = n_rows * n_cols
    else:
        spec = get_fq2_code(code_name)
        r_bands = (n_rows + 511) // 512
        kt = n_cols // 16
        tiles_bytes = r_bands * kt * spec.W * 32 * 4

    srow_off = align_up(tiles_off + tiles_bytes, Q4_ALIGN_VEC)
    cur = srow_off + n_rows * 4  # unconditional FP32 s_row

    if has_in:
        insign_off = align_up(cur, Q4_ALIGN_VEC)
        cur = insign_off + 4 * ((n_cols + 31) // 32)
    else:
        insign_off = 0

    if has_out:
        outsign_off = align_up(cur, Q4_ALIGN_VEC)
        cur = outsign_off + 4 * ((n_rows + 31) // 32)
    else:
        outsign_off = 0

    return tiles_off, srow_off, insign_off, outsign_off, align_up(cur, Q4_ALIGN_VEC)


def transpose_input_major_to_fitq2_tile32(
    streams_kmajor: np.ndarray,
    *,
    tile_inmajor: bool = False,
) -> np.ndarray:
    """Transpose FITQ 2.0 `input_major` `[K/16, N/16, W]` u32 into Harmony HVX-lockstep `TILE32`.

    - Default (`tile_inmajor=False`, matching FTQ1): `[r_bands, K/16, W, 32]` `<u4`
    - Optional (`tile_inmajor=True`): `[K/16, r_bands, W, 32]` `<u4`
    where `r_bands = ceil((N/16) / 32) = (N + 511) // 512`, zero-padding trailing lanes if `(N/16) % 32 != 0`.
    """
    arr = np.asarray(streams_kmajor, dtype=np.uint32)
    if arr.ndim != 3:
        raise Fitq2FormatError(f"Expected 3D input_major [K/16, N/16, W], got {arr.shape}")
    kt, nt_r, w_c = arr.shape
    r_bands = (nt_r + 31) // 32
    padded_nt_r = r_bands * 32
    if padded_nt_r != nt_r:
        padded = np.zeros((kt, padded_nt_r, w_c), dtype=np.uint32)
        padded[:, :nt_r, :] = arr
    else:
        padded = arr
    shaped = padded.reshape(kt, r_bands, 32, w_c)
    if tile_inmajor:
        t32 = shaped.transpose(0, 1, 3, 2)  # [kt, r_bands, W, 32]
    else:
        t32 = shaped.transpose(1, 0, 3, 2)  # [r_bands, kt, W, 32]
    return np.ascontiguousarray(t32, dtype="<u4")


def untranspose_fitq2_tile32_to_input_major(
    tile32_u32: np.ndarray,
    n_rows: int,
    n_cols: int,
    tile_words: int,
    *,
    tile_inmajor: bool = False,
) -> np.ndarray:
    """Inverse of `transpose_input_major_to_fitq2_tile32`: recover exact `[K/16, N/16, W]` `<u4`."""
    r_bands = (n_rows + 511) // 512
    kt = n_cols // 16
    nt_r = n_rows // 16
    raw = np.asarray(tile32_u32, dtype="<u4")
    if tile_inmajor:
        shaped = raw.reshape(kt, r_bands, tile_words, 32).transpose(0, 1, 3, 2)
    else:
        shaped = raw.reshape(r_bands, kt, tile_words, 32).transpose(1, 0, 3, 2)
    return np.ascontiguousarray(shaped.reshape(kt, r_bands * 32, tile_words)[:, :nt_r, :], dtype="<u4")


def audit_srow_f32(s_row_f32: np.ndarray) -> Tuple[int, int, int, int, int, float, float]:
    """Validate unconditional FP32 normal finite `s_row` (`|s| >= 2^-126`) and return audit tuple."""
    s = np.asarray(s_row_f32, dtype="<f4").ravel()
    nan_c = int(np.sum(np.isnan(s)))
    inf_c = int(np.sum(np.isinf(s)))
    zero_c = int(np.sum(s == 0.0))
    abs_s = np.abs(s)
    sub_c = int(np.sum((abs_s > 0.0) & (abs_s < FP32_MIN_NORMAL)))
    if nan_c or inf_c or zero_c or sub_c:
        raise Fitq2FormatError(
            f"FITQ 2.0 FP32 s_row failed normal-finite check: nan={nan_c}, inf={inf_c}, zero={zero_c}, subnormal={sub_c}"
        )
    mn = float(abs_s.min()) if abs_s.size > 0 else float("inf")
    mx = float(abs_s.max()) if abs_s.size > 0 else 0.0
    return nan_c, inf_c, 0, sub_c, zero_c, mn, mx


def pack_sign_words_u32(arr: np.ndarray, expected_len: int) -> bytes:
    """Normalize FITQ 2.0 `U32[ceil(n/32)]` (or `uint8[n/8]` or `±1[n]`) -> LE `<u4` bytes with zero high pad bits."""
    n_words = (expected_len + 31) // 32
    a = np.asarray(arr)
    if a.dtype == np.uint32 and a.size == n_words:
        words = np.ascontiguousarray(a.ravel(), dtype="<u4")
    elif a.dtype == np.uint8 and a.size == expected_len // 8 and (expected_len % 32) == 0:
        words = np.ascontiguousarray(np.frombuffer(a.ravel().tobytes(), dtype="<u4"), dtype="<u4")
    elif a.size == expected_len:
        bits = (a.ravel().astype(np.float32) < 0.0).astype(np.uint8)
        pad_bits = n_words * 32 - expected_len
        if pad_bits > 0:
            bits = np.concatenate([bits, np.zeros(pad_bits, dtype=np.uint8)])
        packed_u8 = np.packbits(bits, bitorder="little")
        words = np.ascontiguousarray(np.frombuffer(packed_u8.tobytes(), dtype="<u4"), dtype="<u4")
    else:
        raise Fitq2FormatError(f"Unsupported sign array shape={a.shape} dtype={a.dtype} for len={expected_len}")

    rem = expected_len & 31
    if rem != 0:
        hi_mask = np.uint32((~((1 << rem) - 1)) & 0xFFFFFFFF)
        if (words[-1] & hi_mask) != 0:
            raise Fitq2FormatError(f"Non-zero unused high bits in sign vector (len={expected_len})")
    return words.tobytes()


def build_ftq2_blob(
    *,
    code_name: str,
    streams_or_u8: np.ndarray,
    s_row_f32: np.ndarray,
    n_rows: int,
    n_cols: int,
    unit_f32: float,
    rot_in: int,
    rot_out: int,
    a8_block_size: Optional[int] = 128,
    in_signs: Optional[np.ndarray] = None,
    out_signs: Optional[np.ndarray] = None,
    tile_inmajor: bool = False,
) -> Tuple[bytes, int, Tuple[int, int, int, int, int, float, float]]:
    """Build a self-contained 128B-aligned `"FTQ2"` matrix blob matching `q4_fitq2_mat_hdr_t`.

    Returns `(blob_bytes, qtype_id, s_row_audit_tuple)`.
    """
    sr = np.ascontiguousarray(np.asarray(s_row_f32, dtype="<f4").ravel())
    if sr.size != n_rows:
        raise Fitq2FormatError(f"FTQ2 s_row len={sr.size} != n_rows={n_rows}")
    aud = audit_srow_f32(sr)

    in_b = pack_sign_words_u32(in_signs, n_cols) if in_signs is not None else None
    out_b = pack_sign_words_u32(out_signs, n_rows) if out_signs is not None else None
    if rot_in > 1 and in_b is None:
        raise Fitq2FormatError(f"FTQ2 rot_in={rot_in} > 1 requires in_signs")
    if rot_out > 1 and out_b is None:
        raise Fitq2FormatError(f"FTQ2 rot_out={rot_out} > 1 requires out_signs")

    flags = Q4_FITQ2_FLAG_SROW_FP32
    if in_b is not None:
        flags |= Q4_FITQ2_FLAG_IN_SIGNS
    if out_b is not None:
        flags |= Q4_FITQ2_FLAG_OUT_SIGNS
    if tile_inmajor:
        flags |= Q4_FITQ2_FLAG_TILE_INMAJOR

    if code_name == "plain8":
        code_id = Q4_FITQ2_PLAIN8_CODE_ID
        qtype = Q4_QT_HVX_FITQ2_PLAIN8
        tile_words = Q4_FITQ2_PLAIN8_TILE_WORDS
        centre_f32 = 128.0
        unit_val = 1.0
        flags |= Q4_FITQ2_FLAG_SIGNED_I8
        u8 = np.ascontiguousarray(np.asarray(streams_or_u8, dtype=np.uint8))
        if u8.shape != (n_rows, n_cols):
            raise Fitq2FormatError(f"plain8 shape {u8.shape} != ({n_rows}, {n_cols})")
        payload_bytes = u8.tobytes()
    else:
        spec = get_fq2_code(code_name)
        code_id = spec.code_id
        qtype = Q4_QT_HVX_FITQ2_BASE + code_id
        tile_words = spec.W
        centre_f32 = float(spec.centre)
        unit_val = float(np.float32(unit_f32))
        if spec.needs_s8_xor:
            flags |= Q4_FITQ2_FLAG_SIGNED_I8
        exp_st_shape = (n_cols // 16, n_rows // 16, spec.W)
        st = np.asarray(streams_or_u8, dtype=np.uint32)
        if st.shape != exp_st_shape:
            raise Fitq2FormatError(f"FITQ 2.0 {spec.name} streams shape {st.shape} != input_major {exp_st_shape}")
        payload_bytes = transpose_input_major_to_fitq2_tile32(st, tile_inmajor=tile_inmajor).tobytes()

    a8_hdr = 0 if (a8_block_size is None or rot_in <= 1) else int(a8_block_size)
    tiles_off, srow_off, insign_off, outsign_off, total_b = ftq2_matrix_layout(
        n_rows, n_cols, code_name, in_b is not None, out_b is not None
    )

    buf = bytearray(total_b)
    struct.pack_into(
        _FTQ2_HDR_FMT,
        buf,
        0,
        Q4_FITQ2_MAT_MAGIC,
        Q4_FITQ2_MAT_VERSION,
        code_id,
        flags,
        a8_hdr,
        int(rot_in),
        int(rot_out),
        int(n_rows),
        int(n_cols),
        float(unit_val),
        float(centre_f32),
        int(tile_words),
        int(tiles_off),
        int(srow_off),
        int(insign_off),
        int(outsign_off),
        int(total_b),
        b"\x00" * 72,
    )
    buf[tiles_off : tiles_off + len(payload_bytes)] = payload_bytes
    sr_bytes = sr.tobytes()
    buf[srow_off : srow_off + len(sr_bytes)] = sr_bytes
    if in_b is not None:
        buf[insign_off : insign_off + len(in_b)] = in_b
    if out_b is not None:
        buf[outsign_off : outsign_off + len(out_b)] = out_b
    return bytes(buf), qtype, aud


# =============================================================================
# 3. FITQ 2.0 MoE Expert Inventory, Mixed-Code Cap & Packing Helpers
# =============================================================================

def _parse_code_csv(raw: Optional[str]) -> Tuple[str, ...]:
    if not raw:
        return ()
    out: List[str] = []
    for tok in str(raw).split(","):
        c = tok.strip()
        if not c:
            continue
        if c != "plain8":
            get_fq2_code(c)
        if c not in out:
            out.append(c)
    return tuple(out)


def discover_fitq2_experts(
    reader: Fitq2CheckpointReader,
    *,
    max_expert_codes: int = 3,
    ban_codes: Sequence[str] = (),
) -> Dict[str, Any]:
    """Discover all routed MoE experts in a verified FITQ 2.0 manifest and enforce `--max-expert-codes` / `--ban-codes`."""
    banned = set(ban_codes)
    for bc in banned:
        if bc != "plain8":
            get_fq2_code(bc)
    # layers[L][e] -> {"gate": name, "up": name, "down": name} OR {"gate_up": name, "down": name}
    layers: Dict[int, Dict[int, Dict[str, str]]] = {}
    layer_codes: Dict[int, set[str]] = {}
    code_hist: Dict[str, int] = {}
    proj_code_hist: Dict[str, Dict[str, int]] = {"gate": {}, "up": {}, "down": {}}

    for tname, rec in reader.tensors.items():
        if rec["kind"] not in ("packed", "plain8"):
            continue
        if tname.startswith(("mtp.", "language_model.mtp.", "model.visual.", "visual.")):
            continue
        m_sep = _EXPERT_SEP_RE.search(tname)
        m_gu = _EXPERT_FUSED_GU_RE.search(tname) if m_sep is None else None
        if m_sep is None and m_gu is None:
            continue
        code_str = rec["code"] if rec["kind"] == "packed" else "plain8"
        if code_str != "plain8":
            get_fq2_code(code_str)
        if code_str in banned:
            raise Fitq2FormatError(
                f"Tensor {tname!r} uses banned FITQ 2.0 code {code_str!r} (banned={sorted(banned)})"
            )

        if m_sep is not None:
            lid, eid, raw_proj = int(m_sep.group(1)), int(m_sep.group(2)), m_sep.group(3)
            proj_map = {
                "gate_proj": "gate", "gate": "gate", "w1": "gate",
                "up_proj": "up", "up": "up", "w3": "up",
                "down_proj": "down", "down": "down", "w2": "down",
            }
            pkey = proj_map[raw_proj]
            layers.setdefault(lid, {}).setdefault(eid, {})[pkey] = tname
            layer_codes.setdefault(lid, set()).add(code_str)
            code_hist[code_str] = code_hist.get(code_str, 0) + 1
            proj_code_hist[pkey][code_str] = proj_code_hist[pkey].get(code_str, 0) + 1
        else:
            assert m_gu is not None
            lid, eid = int(m_gu.group(1)), int(m_gu.group(2))
            layers.setdefault(lid, {}).setdefault(eid, {})["gate_up"] = tname
            layer_codes.setdefault(lid, set()).add(code_str)
            code_hist[code_str] = code_hist.get(code_str, 0) + 2
            proj_code_hist["gate"][code_str] = proj_code_hist["gate"].get(code_str, 0) + 1
            proj_code_hist["up"][code_str] = proj_code_hist["up"].get(code_str, 0) + 1

    if not layers:
        raise Fitq2FormatError("No routed MoE expert tensors discovered in FITQ 2.0 manifest")

    sorted_layers = sorted(layers.keys())
    n_experts_set = {len(layers[l]) for l in sorted_layers}
    if len(n_experts_set) != 1:
        raise Fitq2FormatError(f"Inconsistent expert counts across layers: {sorted(n_experts_set)}")
    n_experts = next(iter(n_experts_set))

    # Validate completeness & enforce `--max-expert-codes`
    per_layer_codes_sorted: Dict[str, List[str]] = {}
    for lid in sorted_layers:
        codes_l = sorted(layer_codes.get(lid, set()))
        per_layer_codes_sorted[str(lid)] = codes_l
        if max_expert_codes > 0 and len(codes_l) > max_expert_codes:
            raise Fitq2FormatError(
                f"Layer {lid} uses {len(codes_l)} distinct routed-expert codes {codes_l}, "
                f"exceeding --max-expert-codes {max_expert_codes}"
            )
        for eid in range(n_experts):
            ed = layers[lid].get(eid)
            if ed is None:
                raise Fitq2FormatError(f"Missing expert {eid} in layer {lid}")
            has_sep = ("gate" in ed and "up" in ed and "down" in ed)
            has_fused = ("gate_up" in ed and "down" in ed)
            if not (has_sep or has_fused):
                raise Fitq2FormatError(f"Incomplete expert L{lid}.E{eid}: found projections {sorted(ed.keys())}")

    return {
        "layers": layers,
        "layer_ids": sorted_layers,
        "n_layers": len(sorted_layers),
        "n_experts": n_experts,
        "per_layer_codes": per_layer_codes_sorted,
        "max_codes_observed_in_any_layer": max(len(v) for v in per_layer_codes_sorted.values()),
        "code_hist": dict(sorted(code_hist.items())),
        "proj_code_hist": {k: dict(sorted(v.items())) for k, v in proj_code_hist.items()},
    }


def _pack_one_matrix_from_reader(
    reader: Fitq2CheckpointReader,
    tensor_name: str,
    *,
    slice_half: Optional[int] = None,
    row_slice: Optional[Tuple[int, int]] = None,
    tile_inmajor: bool = False,
) -> Tuple[bytes, int, int, Tuple[int, int, int, int, int, float, float], Dict[str, Any]]:
    """Read one `packed` or `plain8` matrix (optionally row-slicing fused `gate_up` or `index_qk_proj`) -> FTQ2 blob."""
    rec = reader.tensors[tensor_name]
    kind = rec["kind"]
    n_out, k_in = int(rec["shape"][0]), int(rec["shape"][1])
    rot_in, rot_out = int(rec["rot_in"]), int(rec["rot_out"])
    in_signs = reader.read_part_numpy(rec["sign_in"], "bits") if rec["sign_in"] is not None else None
    out_signs = reader.read_part_numpy(tensor_name, "out_signs") if "out_signs" in rec["parts"] else None
    s_row = reader.read_part_numpy(tensor_name, "s_row")

    if kind == "packed":
        code_name = rec["code"]
        unit_val = float(rec["unit"])
        data = reader.read_part_numpy(tensor_name, "streams")  # [K/16, N/16, W]
    elif kind == "plain8":
        code_name = "plain8"
        unit_val = 1.0
        data = reader.read_part_numpy(tensor_name, "u8")  # [N, K]
    else:
        raise Fitq2FormatError(f"Unsupported matrix kind={kind!r} for {tensor_name!r}")

    if slice_half is not None:
        if row_slice is not None:
            raise ValueError("Cannot specify both slice_half and row_slice")
        if (n_out % 32) != 0:
            raise Fitq2FormatError(f"Fused gate_up {tensor_name!r} N={n_out} must be divisible by 32")
        half = n_out // 2
        row_slice = (0, half) if slice_half == 0 else (half, n_out)

    if row_slice is not None:
        lo, hi = int(row_slice[0]), int(row_slice[1])
        sub_rows = hi - lo
        if lo < 0 or hi > n_out or sub_rows <= 0 or (lo % 16) != 0 or (sub_rows % 16) != 0:
            raise Fitq2FormatError(
                f"Row slice [{lo}:{hi}) invalid for {tensor_name!r} with N={n_out} (must be 16-row aligned)"
            )
        if rot_out > 1 and ((lo % rot_out) != 0 or (sub_rows % rot_out) != 0):
            raise Fitq2FormatError(
                f"Row slice [{lo}:{hi}) on {tensor_name!r} incompatible with rot_out={rot_out}"
            )
        if out_signs is not None and ((lo % 32) != 0 or (sub_rows % 32) != 0):
            raise Fitq2FormatError(
                f"Row slice [{lo}:{hi}) on {tensor_name!r} incompatible with packed 32-bit out_signs"
            )
        if kind == "packed":
            data = data[:, lo // 16 : hi // 16, :]
        else:
            data = data[lo:hi, :]
        s_row = s_row[lo:hi]
        if out_signs is not None:
            out_signs = out_signs[lo // 32 : hi // 32]
        n_out = sub_rows

    blob, qt, aud = build_ftq2_blob(
        code_name=code_name,
        streams_or_u8=data,
        s_row_f32=s_row,
        n_rows=n_out,
        n_cols=k_in,
        unit_f32=unit_val,
        rot_in=rot_in,
        rot_out=rot_out,
        a8_block_size=reader.a8_block_size,
        in_signs=in_signs,
        out_signs=out_signs,
        tile_inmajor=tile_inmajor,
    )
    meta_used = {
        "tensor_name": tensor_name,
        "code": code_name,
        "n_rows": n_out,
        "n_cols": k_in,
        "rot_in": rot_in,
        "rot_out": rot_out,
        "has_in_signs": in_signs is not None,
        "has_out_signs": out_signs is not None,
        "slice_half": slice_half,
        "row_slice": list(row_slice) if row_slice is not None else None,
    }
    return blob, qt, rot_in, aud, meta_used


# =============================================================================
# 3b. Native Full-Trunk Dense / 1D / PLE / LM-Head / Embed Discovery & Packing
# =============================================================================

def _bf16_u16_to_f32(raw_bytes: bytes, shape: Sequence[int]) -> np.ndarray:
    u16 = np.frombuffer(raw_bytes, dtype="<u2").reshape(tuple(shape))
    return (u16.astype(np.uint32) << np.uint32(16)).view("<f4")


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype("<u2")
    nan_bits = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype("<u2")
    return np.where(is_nan, nan_bits, rounded)


def _exact_bytes_to_f32(raw_bytes: bytes, dtype: str, shape: Sequence[int]) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(raw_bytes, dtype="<f4").reshape(tuple(shape)).copy()
    if dtype == "F16":
        return np.frombuffer(raw_bytes, dtype="<f2").reshape(tuple(shape)).astype(np.float32)
    if dtype == "BF16":
        return _bf16_u16_to_f32(raw_bytes, shape)
    if dtype == "F64":
        return np.frombuffer(raw_bytes, dtype="<f8").reshape(tuple(shape)).astype(np.float32)
    raise Fitq2FormatError(f"Unsupported exact float dtype={dtype!r} for shape={tuple(shape)}")


class _SourceSafetensorsLookup:
    """Zero-PyTorch optional fallback reader for raw HF source BF16 checkpoints (`--source-model-dir`)."""

    def __init__(self, model_dir: Optional[Path]) -> None:
        self.root = model_dir
        self._weight_map: Dict[str, str] = {}
        self._shards: Dict[str, PureSafetensorsShard] = {}
        self.config: Dict[str, Any] = {}
        if model_dir is None or not model_dir.is_dir():
            return
        cfg_p = model_dir / "config.json"
        if cfg_p.is_file():
            try:
                self.config = json.loads(cfg_p.read_text(encoding="utf-8"))
            except Exception:
                self.config = {}
        idx_p = model_dir / "model.safetensors.index.json"
        if idx_p.is_file():
            wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
            if isinstance(wmap, dict):
                self._weight_map = {str(k): str(v) for k, v in wmap.items()}
        elif (model_dir / "model.safetensors").is_file():
            sh = PureSafetensorsShard(model_dir / "model.safetensors")
            self._shards["model.safetensors"] = sh
            for k in sh.entries:
                self._weight_map[k] = "model.safetensors"

    def available_keys(self) -> Sequence[str]:
        return tuple(self._weight_map.keys())

    def has_key(self, key: str) -> bool:
        return key in self._weight_map

    def peek_meta(self, key: str) -> Tuple[str, Tuple[int, ...]]:
        """Read `(dtype, shape)` from the safetensors header only without loading payload bytes."""
        assert self.root is not None
        sfile = self._weight_map[key]
        sh = self._shards.get(sfile)
        if sh is None:
            sh = PureSafetensorsShard(self.root / sfile)
            self._shards[sfile] = sh
        ent = sh.entries[key]
        return ent.dtype, tuple(ent.shape)

    def read_exact(self, key: str) -> Tuple[bytes, str, Tuple[int, ...]]:
        assert self.root is not None
        sfile = self._weight_map[key]
        sh = self._shards.get(sfile)
        if sh is None:
            sh = PureSafetensorsShard(self.root / sfile)
            self._shards[sfile] = sh
        ent = sh.entries[key]
        return sh.read_bytes(key), ent.dtype, tuple(ent.shape)


def _strip_optional_weight_suffix(key: str) -> str:
    return key[:-7] if key.endswith(".weight") else key


def _map_non_expert_trunk_name(raw_name: str) -> Optional[List[Tuple[int, int, str, Optional[str]]]]:
    """Map a FITQ 2.0 / HF Qwen4 non-expert trunk tensor name to Harmony `(layer_id, tid, transform, slice_tag)` list.

    Returns `None` for non-trunk tensors (`signs`, `model.visual.*`, `mtp.*`, `ple.ple_embedding.*`, routed experts).
    """
    if raw_name.startswith(("model.visual.", "visual.", "vision_tower.", "mtp.", "language_model.mtp.")):
        return None
    if ".mlp.experts." in raw_name or ".ple_embedding." in raw_name or "ngram_embedding" in raw_name:
        return None
    norm = _strip_optional_weight_suffix(raw_name)
    # Strip optional `model.language_model.` or `model.` prefix for global checks
    tail = norm
    for pfx in ("model.language_model.", "language_model.", "model."):
        if tail.startswith(pfx):
            tail = tail[len(pfx):]
            break

    if tail == "embed_tokens":
        return [(Q4_LAYER_GLOBAL, Q4_TID_TOKEN_EMBD, "embed", None)]
    if tail == "lm_head":
        return [(Q4_LAYER_GLOBAL, Q4_TID_OUTPUT_LM_HEAD, "lm_head", None)]
    if tail == "hyper_connection_mixer.hc_norm":
        return [(Q4_LAYER_GLOBAL, Q4_TID_OUTPUT_HC_NORM, "gemma_norm", None)]
    if tail == "hyper_connection_mixer.input_mix_weight_down":
        return [(Q4_LAYER_GLOBAL, Q4_TID_OUTPUT_HC_DOWN, "matrix", None)]
    if tail == "hyper_connection_mixer.input_mix_weight_up":
        return [(Q4_LAYER_GLOBAL, Q4_TID_OUTPUT_HC_UP, "matrix", None)]

    m = _LAYER_SUB_RE.search(norm)
    if m is None:
        return None
    lid = int(m.group(1))
    sub = m.group(2)

    # Hyper-Connections
    hc_map = {
        "attn_hyper_connection.hc_norm": (Q4_TID_HC_ATTN_NORM, "gemma_norm"),
        "attn_hyper_connection.input_mix_weight_down": (Q4_TID_HC_ATTN_DOWN, "matrix"),
        "attn_hyper_connection.block_inject_weight": (Q4_TID_HC_ATTN_INJECT, "f16_fastpath"),
        "attn_hyper_connection.input_mix_weight_up": (Q4_TID_HC_ATTN_UP, "matrix"),
        "mlp_hyper_connection.hc_norm": (Q4_TID_HC_FFN_NORM, "gemma_norm"),
        "mlp_hyper_connection.input_mix_weight_down": (Q4_TID_HC_FFN_DOWN, "matrix"),
        "mlp_hyper_connection.block_inject_weight": (Q4_TID_HC_FFN_INJECT, "f16_fastpath"),
        "mlp_hyper_connection.input_mix_weight_up": (Q4_TID_HC_FFN_UP, "matrix"),
    }
    if sub in hc_map:
        tid, xform = hc_map[sub]
        return [(lid, tid, xform, None)]

    # Gated DeltaNet (`linear_attn.*`, kept in native HF grouped V-head order with Q4_MODEL_FLAG_GDN_PAIR_GROUPED)
    gdn_map = {
        "linear_attn.in_proj_qkv": (Q4_TID_GDN_QKV, "matrix"),
        "linear_attn.in_proj_z": (Q4_TID_GDN_GATE, "matrix"),
        "linear_attn.in_proj_b": (Q4_TID_SSM_BETA, "f16_fastpath"),
        "linear_attn.in_proj_a": (Q4_TID_SSM_ALPHA, "f16_fastpath"),
        "linear_attn.A_log": (Q4_TID_SSM_A, "ssm_a_neg_exp"),
        "linear_attn.dt_bias": (Q4_TID_SSM_DT_BIAS, "f32_1d"),
        "linear_attn.conv1d": (Q4_TID_SSM_CONV1D, "conv1d_f32"),
        "linear_attn.norm": (Q4_TID_SSM_NORM, "direct_norm_f32"),
        "linear_attn.out_proj": (Q4_TID_SSM_OUT, "matrix"),
    }
    if sub in gdn_map:
        tid, xform = gdn_map[sub]
        return [(lid, tid, xform, None)]

    # QSA Sparse Attention (`self_attn.*`)
    if sub == "self_attn.indexer.index_qk_proj":
        return [
            (lid, Q4_TID_INDEXER_Q_PROJ, "matrix", "idx_q"),
            (lid, Q4_TID_INDEXER_K_PROJ, "matrix", "idx_k"),
        ]
    qsa_map = {
        "self_attn.q_proj": (Q4_TID_ATTN_Q, "matrix"),
        "self_attn.k_proj": (Q4_TID_ATTN_K, "matrix"),
        "self_attn.v_proj": (Q4_TID_ATTN_V, "matrix"),
        "self_attn.q_norm": (Q4_TID_ATTN_Q_NORM, "gemma_norm"),
        "self_attn.k_norm": (Q4_TID_ATTN_K_NORM, "gemma_norm"),
        "self_attn.o_proj": (Q4_TID_ATTN_OUTPUT, "matrix"),
        "self_attn.indexer.q_proj": (Q4_TID_INDEXER_Q_PROJ, "matrix"),
        "self_attn.indexer.k_proj": (Q4_TID_INDEXER_K_PROJ, "matrix"),
        "self_attn.indexer.q_layernorm": (Q4_TID_INDEXER_Q_NORM, "gemma_norm"),
        "self_attn.indexer.k_layernorm": (Q4_TID_INDEXER_K_NORM, "gemma_norm"),
        "self_attn.indexer.q_norm": (Q4_TID_INDEXER_Q_NORM, "gemma_norm"),
        "self_attn.indexer.k_norm": (Q4_TID_INDEXER_K_NORM, "gemma_norm"),
    }
    if sub in qsa_map:
        tid, xform = qsa_map[sub]
        return [(lid, tid, xform, None)]

    # Layer-1 PLE Dense Projections & Norms (`layers.1.ple.*`)
    ple_map = {
        "ple.key_proj": (Q4_TID_PLE_KEY, "matrix"),
        "ple.value_proj": (Q4_TID_PLE_VALUE, "matrix"),
        "ple.norm_key": (Q4_TID_PLE_NORM_KEY, "gemma_norm"),
        "ple.norm_query": (Q4_TID_PLE_NORM_QUERY, "gemma_norm"),
        "ple.conv1d": (Q4_TID_PLE_CONV1D, "conv1d_f32"),
        "ple.norm_conv": (Q4_TID_PLE_NORM_CONV, "gemma_norm"),
    }
    if sub in ple_map:
        tid, xform = ple_map[sub]
        return [(lid, tid, xform, None)]

    # MoE Dense (`mlp.gate`, `mlp.shared_expert*`)
    moe_map = {
        "mlp.gate": (Q4_TID_FFN_GATE_INP, "router"),
        "mlp.shared_expert_gate": (Q4_TID_FFN_GATE_INP_SHEXP, "f32_1d"),
        "mlp.shared_expert.gate_proj": (Q4_TID_FFN_GATE_SHEXP, "matrix"),
        "mlp.shared_expert.up_proj": (Q4_TID_FFN_UP_SHEXP, "matrix"),
        "mlp.shared_expert.down_proj": (Q4_TID_FFN_DOWN_SHEXP, "matrix"),
    }
    if sub in moe_map:
        tid, xform = moe_map[sub]
        return [(lid, tid, xform, None)]

    return None


def _resolve_index_qk_slice(n_out: int, slice_tag: str) -> Tuple[int, int]:
    """Compute exact row slice for fused `index_qk_proj` (`[640, 2048]` -> `512` Q + `128` K, or 4:1 ratio)."""
    if n_out == 640:
        q_rows = 512
    else:
        q_rows = (n_out * 4) // 5
    if q_rows <= 0 or q_rows >= n_out:
        raise Fitq2FormatError(f"Cannot split index_qk_proj with n_out={n_out}")
    return (0, q_rows) if slice_tag == "idx_q" else (q_rows, n_out)


def discover_fitq2_dense_trunk(
    reader: Fitq2CheckpointReader,
    exp_inv: Mapping[str, Any],
    *,
    source_lookup: Optional[_SourceSafetensorsLookup] = None,
    require_complete_trunk: bool = True,
    ban_codes: Sequence[str] = (),
) -> Dict[str, Any]:
    """Discover ALL dense backbone, 1D norm/bias/router, PLE dense, `lm_head`, and `embed_tokens` tensors.

    Fail-closed by default (`require_complete_trunk=True`): raises `Fitq2FormatError` listing
    every missing required tensor so an unrunnable expert-only `.q4rm` is NEVER emitted silently.
    """
    banned = set(ban_codes)
    entries: Dict[Tuple[int, int], Dict[str, Any]] = {}  # (layer_id, tid) -> entry descriptor

    # 1. Scan verified FITQ 2.0 manifest tensors
    for tname, rec in sorted(reader.tensors.items()):
        if rec["kind"] == "signs":
            continue
        mapped = _map_non_expert_trunk_name(tname)
        if not mapped:
            continue
        if rec["kind"] in ("packed", "plain8"):
            cname = rec["code"] if rec["kind"] == "packed" else "plain8"
            if cname in banned:
                raise Fitq2FormatError(
                    f"Dense/head tensor {tname!r} uses banned FITQ 2.0 code {cname!r} (banned={sorted(banned)})"
                )
        for lid, tid, xform, slice_tag in mapped:
            if lid != Q4_LAYER_GLOBAL and lid not in exp_inv["layer_ids"]:
                continue
            entries[(lid, tid)] = {
                "source": "fitq2",
                "tensor_name": tname,
                "layer_id": lid,
                "tid": tid,
                "transform": xform,
                "slice_tag": slice_tag,
                "kind": rec["kind"],
                "shape": list(rec["shape"]),
            }

    # 2. Optional source BF16 fallback for omitted exact tensors (e.g. embed_tokens, lm_head, norms)
    if source_lookup is not None:
        for tname in sorted(source_lookup.available_keys()):
            mapped = _map_non_expert_trunk_name(tname)
            if not mapped:
                continue
            for lid, tid, xform, slice_tag in mapped:
                if (lid, tid) in entries:
                    continue
                if lid != Q4_LAYER_GLOBAL and lid not in exp_inv["layer_ids"]:
                    continue
                entries[(lid, tid)] = {
                    "source": "source_bf16",
                    "tensor_name": tname,
                    "layer_id": lid,
                    "tid": tid,
                    "transform": xform,
                    "slice_tag": slice_tag,
                    "kind": "exact",
                }

    # 3. Classify each layer's token mixer (QSA vs GDN) and enforce completeness if required
    qsa_layer_mask = 0
    layer_mixer: Dict[int, str] = {}
    missing: List[str] = []

    if require_complete_trunk:
        for gtid in REQUIRED_GLOBAL_TIDS:
            if (Q4_LAYER_GLOBAL, gtid) not in entries:
                missing.append(f"global.tid_{gtid}")

    for lid in exp_inv["layer_ids"]:
        has_qsa = any((lid, t) in entries for t in REQUIRED_QSA_LAYER_TIDS)
        has_gdn = any((lid, t) in entries for t in REQUIRED_GDN_LAYER_TIDS)
        if has_qsa and not has_gdn:
            layer_mixer[lid] = "qsa"
            if lid < 64:
                qsa_layer_mask |= (1 << lid)
        elif has_gdn and not has_qsa:
            layer_mixer[lid] = "gdn"
        elif has_qsa and has_gdn:
            raise Fitq2FormatError(f"Layer {lid} contains BOTH QSA and GDN tensors")
        else:
            # Default from canonical Qwen4 pattern (L % 4 == 3 -> QSA)
            is_q = (lid % 4 == 3)
            layer_mixer[lid] = "qsa" if is_q else "gdn"
            if is_q and lid < 64:
                qsa_layer_mask |= (1 << lid)

        if require_complete_trunk:
            for tid in REQUIRED_COMMON_LAYER_TIDS:
                if (lid, tid) not in entries:
                    missing.append(f"L{lid}.tid_{tid}")
            req_mix = REQUIRED_QSA_LAYER_TIDS if layer_mixer[lid] == "qsa" else REQUIRED_GDN_LAYER_TIDS
            for tid in req_mix:
                if (lid, tid) not in entries:
                    missing.append(f"L{lid}.tid_{tid}")
            if lid == 1:
                for tid in REQUIRED_PLE_LAYER_TIDS:
                    if (lid, tid) not in entries:
                        missing.append(f"L1.ple.tid_{tid}")

    if require_complete_trunk and missing:
        raise Fitq2FormatError(
            f"Standalone FITQ 2.0 -> .q4rm packing failed closed: missing {len(missing)} required "
            f"dense/norm/PLE/lm_head/embed_tokens tensor(s): {missing[:16]}"
            + (f" ... (+{len(missing) - 16} more)" if len(missing) > 16 else "")
            + ". Refusing to emit an unrunnable expert-only .q4rm (pass --source-model-dir if "
            "omitted from FITQ 2.0 dir, or --allow-experts-only strictly for diagnostic tests)."
        )

    # Extract optional PLE hash constants from `table_const` exact tensors
    ple_consts: Dict[str, List[int]] = {}
    for tname, rec in reader.tensors.items():
        if rec["kind"] == "exact" and ".ple_embedding." in tname:
            for cname in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
                if tname.endswith(cname):
                    arr = reader.read_part_numpy(tname, "data").astype(np.uint64).ravel()
                    ple_consts[cname] = [int(x) for x in arr.tolist()]

    # Partition ordered lists for dense / lm_head / embd segments
    dense_entries = [
        entries[k] for k in sorted(entries.keys())
        if k[1] not in (Q4_TID_OUTPUT_LM_HEAD, Q4_TID_TOKEN_EMBD)
    ]
    lm_head_entry = entries.get((Q4_LAYER_GLOBAL, Q4_TID_OUTPUT_LM_HEAD))
    embd_entry = entries.get((Q4_LAYER_GLOBAL, Q4_TID_TOKEN_EMBD))

    return {
        "entries": entries,
        "dense_entries": dense_entries,
        "lm_head_entry": lm_head_entry,
        "embd_entry": embd_entry,
        "qsa_layer_mask": qsa_layer_mask,
        "layer_mixer": layer_mixer,
        "ple_consts": ple_consts,
        "dense_count": len(dense_entries),
        "has_lm_head": lm_head_entry is not None,
        "has_embed_tokens": embd_entry is not None,
    }


def _project_dense_entry_bytes(
    reader: Fitq2CheckpointReader,
    entry: Mapping[str, Any],
    source_lookup: Optional[_SourceSafetensorsLookup],
) -> int:
    """Compute exact byte length of one packed dense / lm_head / embed_tokens entry without loading tile payloads."""
    src = entry["source"]
    tname = entry["tensor_name"]
    xform = entry["transform"]
    slice_tag = entry.get("slice_tag")

    if src == "fitq2":
        rec = reader.tensors[tname]
        kind = rec["kind"]
        shape = [int(x) for x in rec["shape"]]
        if kind in ("packed", "plain8"):
            n_out, k_in = shape[0], shape[1]
            if slice_tag is not None:
                lo, hi = _resolve_index_qk_slice(n_out, slice_tag)
                n_out = hi - lo
            cname = rec["code"] if kind == "packed" else "plain8"
            return ftq2_matrix_layout(
                n_out, k_in, cname, rec["sign_in"] is not None, "out_signs" in rec["parts"]
            )[4]
        if kind == "int8row":
            v_rows, d_cols = shape[0], shape[1]
            p1_off = align_up(v_rows * d_cols, Q4_ALIGN_VEC)
            return align_up(p1_off + v_rows * 2, Q4_ALIGN_PAGE)
        if kind == "packedrow":
            v_rows, d_cols = shape[0], shape[1]
            return align_up(v_rows * d_cols * 2, Q4_ALIGN_PAGE)
        # exact
        dt = rec["dtype"]
    else:
        assert source_lookup is not None
        dt, sh_t = source_lookup.peek_meta(tname)
        shape = [int(x) for x in sh_t]

    if slice_tag is not None:
        lo, hi = _resolve_index_qk_slice(shape[0], slice_tag)
        shape = [hi - lo, shape[1]]
    numel = 1
    for d in shape:
        numel *= d
    if xform in ("gemma_norm", "ssm_a_neg_exp", "f32_1d", "direct_norm_f32", "conv1d_f32"):
        return numel * 4
    if xform == "f16_fastpath":
        return numel * 2
    if xform == "embed":
        bpe = 4 if dt == "F32" else 2
        return align_up(numel * bpe, Q4_ALIGN_PAGE)
    bpe = 4 if dt == "F32" else 2
    return numel * bpe


def _encode_dense_entry(
    reader: Fitq2CheckpointReader,
    entry: Mapping[str, Any],
    *,
    source_lookup: Optional[_SourceSafetensorsLookup],
    tile_inmajor: bool = False,
) -> Dict[str, Any]:
    """Encode a single dense / 1D / PLE / `lm_head` / `embed_tokens` tensor into Harmony `.q4rm` bytes + desc metadata."""
    src = entry["source"]
    tname = entry["tensor_name"]
    lid = int(entry["layer_id"])
    tid = int(entry["tid"])
    xform = entry["transform"]
    slice_tag = entry.get("slice_tag")

    plane_off = [0, 0, 0, 0, 0, 0]
    plane_size = [0, 0, 0, 0, 0, 0]
    n_planes = 1
    scale_dtype = Q4_SCALE_FP16
    group_size = 1
    fwht_bs = 0
    flags = 0
    region_hint = Q4_MHINT_DENSE
    aud: Optional[Tuple[int, int, int, int, int, float, float]] = None

    if tid == Q4_TID_OUTPUT_LM_HEAD:
        region_hint = Q4_MHINT_LM_HEAD
        flags |= Q4_TFLAG_PAGE_ALIGNED
    elif tid == Q4_TID_TOKEN_EMBD:
        region_hint = Q4_MHINT_EMBD_ODIRECT
        flags |= Q4_TFLAG_PAGE_ALIGNED | Q4_TFLAG_ODIRECT_STREAM

    # Case A: Native FITQ 2.0 `packed` or `plain8` 2D matrix -> self-contained FTQ2 blob!
    if src == "fitq2" and reader.tensors[tname]["kind"] in ("packed", "plain8"):
        rec = reader.tensors[tname]
        rslice = _resolve_index_qk_slice(int(rec["shape"][0]), slice_tag) if slice_tag is not None else None
        blob, qt, rot_in, aud, meta_used = _pack_one_matrix_from_reader(
            reader, tname, row_slice=rslice, tile_inmajor=tile_inmajor
        )
        n_rows, k_cols = int(meta_used["n_rows"]), int(meta_used["n_cols"])
        plane_size[0] = len(blob)
        return {
            "layer_id": lid,
            "tid": tid,
            "raw": blob,
            "dims": (k_cols, n_rows, 0, 0),
            "n_dims": 2,
            "qtype": qt,
            "layout_mode": Q4_LAYOUT_HVX_FITQ2_32,
            "fwht_block_size": rot_in,
            "flags": flags,
            "region_hint": region_hint,
            "plane_off": plane_off,
            "plane_size": plane_size,
            "n_planes": 1,
            "scale_dtype": Q4_SCALE_FP32,
            "group_size": 16,
            "audit": aud,
            "tensor_name": tname,
            "row_slice": rslice,
            "is_ftq2": True,
        }

    # Case B: `embed_tokens` in FITQ 2.0 `int8row` -> Harmony 2-plane `int8-row` (`src/engram_ufs.c:1630`)!
    if src == "fitq2" and reader.tensors[tname]["kind"] == "int8row":
        u8 = reader.read_part_numpy(tname, "u8")  # [V, D] uint8 with signed value (u8 - 128)
        sc = reader.read_part_numpy(tname, "scale").astype("<f2", copy=False)  # [V] FP16
        v_rows, d_cols = int(u8.shape[0]), int(u8.shape[1])
        # Exact bit-flip u8 -> signed int8: (u8 ^ 0x80).view(int8) == int(u8) - 128
        i8_bytes = np.ascontiguousarray(u8 ^ np.uint8(0x80), dtype=np.uint8).tobytes()
        sc_bytes = np.ascontiguousarray(sc, dtype="<f2").tobytes()
        p0_sz = len(i8_bytes)
        p1_off = align_up(p0_sz, Q4_ALIGN_VEC)
        p1_sz = len(sc_bytes)
        tot_b = align_up(p1_off + p1_sz, Q4_ALIGN_PAGE)
        buf = bytearray(tot_b)
        buf[0:p0_sz] = i8_bytes
        buf[p1_off : p1_off + p1_sz] = sc_bytes
        plane_off[0], plane_off[1] = 0, p1_off
        plane_size[0], plane_size[1] = p0_sz, p1_sz
        return {
            "layer_id": lid,
            "tid": tid,
            "raw": bytes(buf),
            "dims": (d_cols, v_rows, 0, 0),
            "n_dims": 2,
            "qtype": Q4_QT_HVX_Q8_G64,
            "layout_mode": Q4_LAYOUT_ROW_MAJOR,
            "fwht_block_size": 0,
            "flags": flags,
            "region_hint": region_hint,
            "plane_off": plane_off,
            "plane_size": plane_size,
            "n_planes": 2,
            "scale_dtype": Q4_SCALE_FP16,
            "group_size": d_cols,
            "audit": None,
            "tensor_name": tname,
            "row_slice": None,
            "is_ftq2": False,
        }

    # Case C: `embed_tokens` in FITQ 2.0 `packedrow` -> decode cleanly to exact 4 KiB-aligned BF16!
    if src == "fitq2" and reader.tensors[tname]["kind"] == "packedrow":
        rec = reader.tensors[tname]
        spec = get_fq2_code(rec["code"])
        v_rows, d_cols = int(rec["shape"][0]), int(rec["shape"][1])
        st = reader.read_part_numpy(tname, "streams")
        sc = reader.read_part_numpy(tname, "scale").astype(np.float32)
        unit_f = float(np.float32(rec["unit"]))
        out_f32 = np.empty((v_rows, d_cols), dtype=np.float32)
        n_full = d_cols // 256
        rem = d_cols % 256
        w_off = 0
        for fi in range(n_full):
            q_u8 = decode_ring_u8(spec.name, st[:, w_off : w_off + spec.W], 256, check_pad=False)
            out_f32[:, fi * 256 : (fi + 1) * 256] = (q_u8.astype(np.float32) - spec.centre) * unit_f
            w_off += spec.W
        if rem > 0:
            q_u8 = decode_ring_u8(spec.name, st[:, w_off:], rem, check_pad=False)
            out_f32[:, n_full * 256 :] = (q_u8.astype(np.float32) - spec.centre) * unit_f
        out_f32 *= sc[:, None]
        raw_bf16 = np.ascontiguousarray(_f32_to_bf16_u16(out_f32), dtype="<u2").tobytes()
        tot_b = align_up(len(raw_bf16), Q4_ALIGN_PAGE)
        blob = raw_bf16 + (b"\x00" * (tot_b - len(raw_bf16)))
        plane_size[0] = len(raw_bf16)
        return {
            "layer_id": lid,
            "tid": tid,
            "raw": blob,
            "dims": (d_cols, v_rows, 0, 0),
            "n_dims": 2,
            "qtype": Q4_QT_BF16,
            "layout_mode": Q4_LAYOUT_ROW_MAJOR,
            "fwht_block_size": 0,
            "flags": flags,
            "region_hint": region_hint,
            "plane_off": plane_off,
            "plane_size": plane_size,
            "n_planes": 1,
            "scale_dtype": Q4_SCALE_FP16,
            "group_size": 1,
            "audit": None,
            "tensor_name": tname,
            "row_slice": None,
            "is_ftq2": False,
        }

    # Case D: Exact tensor from FITQ 2.0 manifest OR optional source BF16 checkpoint
    if src == "fitq2":
        rec = reader.tensors[tname]
        raw_src = reader.read_part_bytes(tname, "data")
        dt = str(rec["dtype"])
        shape = tuple(int(x) for x in rec["shape"])
    else:
        assert source_lookup is not None
        raw_src, dt, shape = source_lookup.read_exact(tname)

    if xform == "gemma_norm":
        arr = _exact_bytes_to_f32(raw_src, dt, shape).reshape(-1) + np.float32(1.0)
        if not np.all(np.isfinite(arr)):
            raise Fitq2FormatError(f"Non-finite values in Gemma norm {tname!r}")
        blob = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        plane_size[0] = len(blob)
        return {
            "layer_id": lid, "tid": tid, "raw": blob,
            "dims": (arr.size, 0, 0, 0), "n_dims": 1,
            "qtype": Q4_QT_F32, "layout_mode": Q4_LAYOUT_ROW_MAJOR,
            "fwht_block_size": 0, "flags": flags | Q4_TFLAG_PROMOTED_F32,
            "region_hint": region_hint, "plane_off": plane_off, "plane_size": plane_size,
            "n_planes": 1, "scale_dtype": Q4_SCALE_FP32, "group_size": 1, "audit": None,
            "tensor_name": tname, "row_slice": None, "is_ftq2": False,
        }

    if xform == "ssm_a_neg_exp":
        arr = -np.exp(_exact_bytes_to_f32(raw_src, dt, shape).reshape(-1))
        if not np.all(np.isfinite(arr)) or not np.all(arr < 0.0):
            raise Fitq2FormatError(f"Invalid pre-negated ssm_a in {tname!r}")
        blob = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        plane_size[0] = len(blob)
        return {
            "layer_id": lid, "tid": tid, "raw": blob,
            "dims": (arr.size, 0, 0, 0), "n_dims": 1,
            "qtype": Q4_QT_F32, "layout_mode": Q4_LAYOUT_ROW_MAJOR,
            "fwht_block_size": 0, "flags": flags | Q4_TFLAG_PROMOTED_F32,
            "region_hint": region_hint, "plane_off": plane_off, "plane_size": plane_size,
            "n_planes": 1, "scale_dtype": Q4_SCALE_FP32, "group_size": 1, "audit": None,
            "tensor_name": tname, "row_slice": None, "is_ftq2": False,
        }

    if xform in ("f32_1d", "direct_norm_f32"):
        arr = _exact_bytes_to_f32(raw_src, dt, shape).reshape(-1)
        if not np.all(np.isfinite(arr)):
            raise Fitq2FormatError(f"Non-finite values in 1D tensor {tname!r}")
        blob = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        plane_size[0] = len(blob)
        return {
            "layer_id": lid, "tid": tid, "raw": blob,
            "dims": (arr.size, 0, 0, 0), "n_dims": 1,
            "qtype": Q4_QT_F32, "layout_mode": Q4_LAYOUT_ROW_MAJOR,
            "fwht_block_size": 0, "flags": flags | Q4_TFLAG_PROMOTED_F32,
            "region_hint": region_hint, "plane_off": plane_off, "plane_size": plane_size,
            "n_planes": 1, "scale_dtype": Q4_SCALE_FP32, "group_size": 1, "audit": None,
            "tensor_name": tname, "row_slice": None, "is_ftq2": False,
        }

    if xform == "conv1d_f32":
        arr = _exact_bytes_to_f32(raw_src, dt, shape)
        if arr.ndim == 3 and arr.shape[1] == 1:
            arr = arr[:, 0, :]
        if arr.ndim != 2:
            raise Fitq2FormatError(f"Expected 2D/3D conv1d weight for {tname!r}, got shape={shape}")
        n_c, k_w = int(arr.shape[0]), int(arr.shape[1])
        blob = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        plane_size[0] = len(blob)
        return {
            "layer_id": lid, "tid": tid, "raw": blob,
            "dims": (k_w, n_c, 0, 0), "n_dims": 2,
            "qtype": Q4_QT_F32, "layout_mode": Q4_LAYOUT_ROW_MAJOR,
            "fwht_block_size": 0, "flags": flags | Q4_TFLAG_PROMOTED_F32,
            "region_hint": region_hint, "plane_off": plane_off, "plane_size": plane_size,
            "n_planes": 1, "scale_dtype": Q4_SCALE_FP32, "group_size": 1, "audit": None,
            "tensor_name": tname, "row_slice": None, "is_ftq2": False,
        }

    if xform == "f16_fastpath":
        arr = _exact_bytes_to_f32(raw_src, dt, shape)
        if arr.ndim != 2:
            raise Fitq2FormatError(f"Expected 2D matrix for {tname!r}, got shape={shape}")
        n_r, k_c = int(arr.shape[0]), int(arr.shape[1])
        f16 = arr.astype("<f2")
        if np.all(np.isfinite(f16)):
            blob = np.ascontiguousarray(f16, dtype="<f2").tobytes()
            qt_out = Q4_QT_F16
        else:
            blob = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            qt_out = Q4_QT_F32
        plane_size[0] = len(blob)
        return {
            "layer_id": lid, "tid": tid, "raw": blob,
            "dims": (k_c, n_r, 0, 0), "n_dims": 2,
            "qtype": qt_out, "layout_mode": Q4_LAYOUT_ROW_MAJOR,
            "fwht_block_size": 0, "flags": flags,
            "region_hint": region_hint, "plane_off": plane_off, "plane_size": plane_size,
            "n_planes": 1, "scale_dtype": Q4_SCALE_FP16, "group_size": 1, "audit": None,
            "tensor_name": tname, "row_slice": None, "is_ftq2": False,
        }

    # Exact 2D matrix (router, exact dense, exact lm_head, exact embed_tokens, or sliced exact index_qk_proj)
    qt_map = {"F32": Q4_QT_F32, "F16": Q4_QT_F16, "BF16": Q4_QT_BF16}
    if dt not in qt_map:
        arr_f = _exact_bytes_to_f32(raw_src, dt, shape)
        raw_use = np.ascontiguousarray(arr_f, dtype="<f4").tobytes()
        qt_use = Q4_QT_F32
        bpe = 4
    else:
        raw_use = raw_src
        qt_use = qt_map[dt]
        bpe = 4 if dt == "F32" else 2

    if len(shape) != 2:
        raise Fitq2FormatError(f"Expected 2D exact tensor for {tname!r}, got shape={shape}")
    n_r, k_c = int(shape[0]), int(shape[1])
    if slice_tag is not None:
        lo, hi = _resolve_index_qk_slice(n_r, slice_tag)
        row_b = k_c * bpe
        raw_use = raw_use[lo * row_b : hi * row_b]
        n_r = hi - lo

    if tid in (Q4_TID_OUTPUT_LM_HEAD, Q4_TID_TOKEN_EMBD):
        tot_b = align_up(len(raw_use), Q4_ALIGN_PAGE)
        blob = raw_use + (b"\x00" * (tot_b - len(raw_use)))
    else:
        blob = raw_use
    plane_size[0] = len(raw_use)
    return {
        "layer_id": lid, "tid": tid, "raw": blob,
        "dims": (k_c, n_r, 0, 0), "n_dims": 2,
        "qtype": qt_use, "layout_mode": Q4_LAYOUT_ROW_MAJOR,
        "fwht_block_size": 0, "flags": flags,
        "region_hint": region_hint, "plane_off": plane_off, "plane_size": plane_size,
        "n_planes": 1, "scale_dtype": Q4_SCALE_FP16, "group_size": 1, "audit": None,
        "tensor_name": tname, "row_slice": None, "is_ftq2": False,
    }


def project_expert_bytes(reader: Fitq2CheckpointReader, exp_inv: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute exact 4 KiB-aligned routed expert bytes & slab histogram without reading tile payloads."""
    layers = exp_inv["layers"]
    slab_hist_kib: Dict[int, int] = {}
    total_exp_bytes = 0
    total_pay_bytes = 0
    max_exp_b = 0
    total_params = 0

    for lid in exp_inv["layer_ids"]:
        for eid in range(exp_inv["n_experts"]):
            ed = layers[lid][eid]
            if "gate_up" in ed:
                r_gu = reader.tensors[ed["gate_up"]]
                n_half, k_gu = int(r_gu["shape"][0]) // 2, int(r_gu["shape"][1])
                c_gu = r_gu["code"] if r_gu["kind"] == "packed" else "plain8"
                has_in_gu = r_gu["sign_in"] is not None
                has_out_gu = "out_signs" in r_gu["parts"]
                gb = ftq2_matrix_layout(n_half, k_gu, c_gu, has_in_gu, has_out_gu)[4]
                ub = gb
                total_params += 2 * n_half * k_gu
            else:
                r_g = reader.tensors[ed["gate"]]
                r_u = reader.tensors[ed["up"]]
                gb = ftq2_matrix_layout(
                    int(r_g["shape"][0]), int(r_g["shape"][1]),
                    r_g["code"] if r_g["kind"] == "packed" else "plain8",
                    r_g["sign_in"] is not None, "out_signs" in r_g["parts"],
                )[4]
                ub = ftq2_matrix_layout(
                    int(r_u["shape"][0]), int(r_u["shape"][1]),
                    r_u["code"] if r_u["kind"] == "packed" else "plain8",
                    r_u["sign_in"] is not None, "out_signs" in r_u["parts"],
                )[4]
                total_params += int(r_g["shape"][0]) * int(r_g["shape"][1])
                total_params += int(r_u["shape"][0]) * int(r_u["shape"][1])

            r_d = reader.tensors[ed["down"]]
            db = ftq2_matrix_layout(
                int(r_d["shape"][0]), int(r_d["shape"][1]),
                r_d["code"] if r_d["kind"] == "packed" else "plain8",
                r_d["sign_in"] is not None, "out_signs" in r_d["parts"],
            )[4]
            total_params += int(r_d["shape"][0]) * int(r_d["shape"][1])

            pay = gb + ub + db
            tot = align_up(pay, Q4_ALIGN_PAGE)
            total_exp_bytes += tot
            total_pay_bytes += pay
            max_exp_b = max(max_exp_b, tot)
            slab_hist_kib[tot // 1024] = slab_hist_kib.get(tot // 1024, 0) + 1

    avg_bpw = (total_exp_bytes * 8.0) / max(1, total_params)
    return {
        "total_expert_bytes": total_exp_bytes,
        "total_expert_payload_bytes": total_pay_bytes,
        "max_expert_bytes": max_exp_b,
        "max_expert_kib": max_exp_b // 1024,
        "avg_expert_bpw": round(avg_bpw, 4),
        "slab_hist_kib": {str(k): v for k, v in sorted(slab_hist_kib.items())},
        "total_expert_params": total_params,
    }


# =============================================================================
# 4. Pack FITQ 2.0 -> `.q4rm` (Full-Trunk Standalone & Guarded Base-Splice Modes)
# =============================================================================

_GEOM_FMT = "<28IQd4f4I"
_PLE_HDR_FMT = "<8I2Q4Q16Q16Q"
assert struct.calcsize(_GEOM_FMT) == 160
assert struct.calcsize(_PLE_HDR_FMT) == 336


def _load_optional_model_config(
    reader: Fitq2CheckpointReader,
    source_model_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load `config.json` from FITQ 2.0 checkpoint dir or optional `--source-model-dir`."""
    candidates: List[Path] = [reader.root / "config.json"]
    if source_model_dir is not None:
        candidates.append(source_model_dir / "config.json")
    for p in candidates:
        if p.is_file():
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return {}


def _detect_checkpoint_healed(reader: Fitq2CheckpointReader) -> bool:
    """Return True if the FITQ 2.0 checkpoint metadata indicates `fitq heal` modified dense/norm/router weights."""
    if (reader.root / "heal_report.json").is_file():
        return True
    meta = reader.manifest.get("meta", {})
    if not isinstance(meta, dict):
        return False
    for key in ("healed", "heal", "fitq_heal"):
        val = meta.get(key)
        if isinstance(val, bool) and val:
            return True
        if isinstance(val, dict) and val:
            return True
    for container in (meta.get("source_files"), reader.manifest.get("source_files")):
        if isinstance(container, dict):
            for fname in container.keys():
                if "heal" in str(fname).lower():
                    return True
    cmd = str(meta.get("command", "") or "")
    if "--heal" in cmd:
        return True
    return False


def _extract_model_name_from_config(cfg: Mapping[str, Any], parent_model: Optional[str]) -> str:
    if parent_model:
        return parent_model.strip()
    name_or_path = str(cfg.get("_name_or_path") or "").strip()
    if name_or_path:
        return Path(name_or_path).name or name_or_path
    return "Qwen4-35B-A3B-FITQ2"


def pack_fitq2_to_q4rm(
    fitq2_dir: Path,
    out_q4rm: Optional[Path],
    *,
    base_q4rm: Optional[Path] = None,
    source_model_dir: Optional[Path] = None,
    max_expert_codes: int = 3,
    ban_codes: Sequence[str] = (),
    max_q4rm_bytes: int = V7_MAX_Q4RM_BYTES,
    profile_label: str = "Q4-RM11-FITQ2-V7",
    pin_budget_gib: float = 8.0,
    compute_crc: bool = True,
    tile_inmajor: bool = False,
    dry_run: bool = False,
    verify_bitexact: bool = False,
    allow_partial: bool = False,
    allow_experts_only: bool = False,
    allow_unsafe_base_splice: bool = False,
    parent_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify FITQ 2.0 checkpoint and pack into a Harmony `.q4rm` container (or dry-run plan)."""
    t0 = time.time()
    reader = Fitq2CheckpointReader(fitq2_dir, allow_partial=allow_partial, verify_all_tensors=True)
    exp_inv = discover_fitq2_experts(reader, max_expert_codes=max_expert_codes, ban_codes=ban_codes)
    proj = project_expert_bytes(reader, exp_inv)

    if base_q4rm is not None:
        return _pack_with_base(
            reader=reader,
            exp_inv=exp_inv,
            proj=proj,
            base_q4rm=base_q4rm,
            source_model_dir=source_model_dir,
            out_q4rm=out_q4rm,
            max_expert_codes=max_expert_codes,
            max_q4rm_bytes=max_q4rm_bytes,
            profile_label=profile_label,
            pin_budget_gib=pin_budget_gib,
            compute_crc=compute_crc,
            tile_inmajor=tile_inmajor,
            dry_run=dry_run,
            verify_bitexact=verify_bitexact,
            allow_unsafe_base_splice=allow_unsafe_base_splice,
            parent_model=parent_model,
            t0=t0,
        )
    return _pack_standalone(
        reader=reader,
        exp_inv=exp_inv,
        proj=proj,
        source_model_dir=source_model_dir,
        out_q4rm=out_q4rm,
        max_expert_codes=max_expert_codes,
        ban_codes=ban_codes,
        max_q4rm_bytes=max_q4rm_bytes,
        profile_label=profile_label,
        compute_crc=compute_crc,
        tile_inmajor=tile_inmajor,
        dry_run=dry_run,
        verify_bitexact=verify_bitexact,
        allow_experts_only=allow_experts_only,
        parent_model=parent_model,
        t0=t0,
    )


def _pack_with_base(
    *,
    reader: Fitq2CheckpointReader,
    exp_inv: Mapping[str, Any],
    proj: Mapping[str, Any],
    base_q4rm: Path,
    source_model_dir: Optional[Path],
    out_q4rm: Optional[Path],
    max_expert_codes: int,
    max_q4rm_bytes: int,
    profile_label: str,
    pin_budget_gib: float,
    compute_crc: bool,
    tile_inmajor: bool,
    dry_run: bool,
    verify_bitexact: bool,
    allow_unsafe_base_splice: bool,
    parent_model: Optional[str],
    t0: float,
) -> Dict[str, Any]:
    with base_q4rm.open("rb") as fb:
        hdr = bytearray(fb.read(Q4_HEADER_BYTES))
        magic, ver, hbytes, mflags, _old_tot, _, _ = struct.unpack_from("<4IQII", hdr, 0)
        if magic != Q4_MAGIC_RM or ver != Q4_FORMAT_VERSION or hbytes != Q4_HEADER_BYTES:
            raise Fitq2FormatError(f"Invalid base .q4rm header: {base_q4rm}")
        n_layers, n_mtp, _hid, _voc, n_experts, _top_k = struct.unpack_from("<6I", hdr, 32)
        if n_layers != exp_inv["n_layers"] or n_experts != exp_inv["n_experts"]:
            raise Fitq2FormatError(
                f"Base .q4rm geometry (L={n_layers}, E={n_experts}) != FITQ 2.0 checkpoint "
                f"(L={exp_inv['n_layers']}, E={exp_inv['n_experts']})"
            )

        # P0-2 safety guard: refuse splicing stale dense weights onto healed or mismatched-parent FITQ 2.0 checkpoints!
        if not allow_unsafe_base_splice:
            base_model_name = hdr[656:784].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            cfg = _load_optional_model_config(reader, source_model_dir)
            ckpt_name = _extract_model_name_from_config(cfg, parent_model)
            ckpt_is_venus = "venus" in ckpt_name.lower() or "venus" in profile_label.lower()
            base_is_venus = "venus" in base_model_name.lower()
            if ckpt_is_venus != base_is_venus:
                raise Fitq2FormatError(
                    f"Refusing unsafe --base splice: checkpoint parent ({ckpt_name!r}, profile={profile_label!r}) "
                    f"does not match base .q4rm model ({base_model_name!r}). Splicing mismatched dense backbone "
                    f"weights destroys model quality; omit --base to pack the complete standalone FITQ 2.0 trunk "
                    f"(or pass --allow-unsafe-base-splice strictly for diagnostics)."
                )
            if _detect_checkpoint_healed(reader):
                raise Fitq2FormatError(
                    "Refusing unsafe --base splice on a `fitq heal`-modified FITQ 2.0 checkpoint: splicing "
                    "routed experts into an older base .q4rm discards all dense/norm/router healing updates. "
                    "Omit --base to pack the complete standalone FITQ 2.0 trunk (or pass --allow-unsafe-base-splice)."
                )

        segs = list(struct.unpack_from("<16Q", hdr, 192))
        (
            tdir_off, tcnt, edir_off, ecnt, old_meta_off, old_meta_b,
            d_off, d_b, lm_off, lm_b, e_off, e_b, old_exp_off, _old_exp_b,
            old_mtp_off, old_mtp_b,
        ) = segs
        new_exp_off = old_exp_off
        est_meta_b = 8192
        projected_total = align_up(new_exp_off + proj["total_expert_bytes"] + old_mtp_b + est_meta_b, Q4_ALIGN_PAGE)
        cap_ok = projected_total <= max_q4rm_bytes

        if dry_run:
            rep = {
                "mode": "dry_run_base_splice",
                "passed": cap_ok,
                "fitq2_summary": reader.summary,
                "n_layers": n_layers,
                "n_experts": n_experts,
                "max_expert_codes_cap": max_expert_codes,
                "max_codes_observed_in_any_layer": exp_inv["max_codes_observed_in_any_layer"],
                "per_layer_codes": exp_inv["per_layer_codes"],
                "code_hist": exp_inv["code_hist"],
                "proj_code_hist": exp_inv["proj_code_hist"],
                "projected_expert_bytes": proj["total_expert_bytes"],
                "projected_q4rm_bytes": projected_total,
                "max_q4rm_bytes_cap": max_q4rm_bytes,
                "within_cap": cap_ok,
                "headroom_bytes": max_q4rm_bytes - projected_total,
                "slab_hist_kib": proj["slab_hist_kib"],
                "avg_expert_bpw": proj["avg_expert_bpw"],
            }
            if not cap_ok:
                raise Fitq2FormatError(
                    f"Projected V7 .q4rm ({projected_total:,} B) exceeds hard cap ({max_q4rm_bytes:,} B)!"
                )
            return rep

        if out_q4rm is None:
            raise ValueError("--out is required unless --dry-run is set")
        _check_not_immutable(out_q4rm)

        fb.seek(tdir_off)
        new_traw = bytearray(fb.read(tcnt * 128))
        fb.seek(edir_off)
        new_eraw = bytearray(fb.read(ecnt * 128))
        old_aud = list(struct.unpack_from(_AUDIT_FMT, hdr, 880))
        old_meta = {}
        if old_meta_b > 0:
            fb.seek(old_meta_off)
            try:
                old_meta = json.loads(fb.read(old_meta_b).decode("utf-8"))
            except Exception:
                old_meta = {}

        out_q4rm.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_q4rm.with_suffix(".q4rm.tmp")
        nan_c = inf_c = ovf_c = sub_c = zero_c = 0
        min_nz = float(old_aud[6]) if old_aud[6] > 0 else float("inf")
        max_sc = float(old_aud[7])
        max_exp_b = 0
        new_exp_bytes = 0
        exp_sizes: List[int] = [0] * (n_layers * n_experts)
        zeros5 = (0, 0, 0, 0, 0)

        with tmp_out.open("wb") as fo:
            copy_range(fb, fo, 0, new_exp_off)
            assert fo.tell() == new_exp_off

            for li, lid in enumerate(exp_inv["layer_ids"]):
                for eid in range(n_experts):
                    ed = exp_inv["layers"][lid][eid]
                    if "gate_up" in ed:
                        bg, gq, ri_g, ag, mg = _pack_one_matrix_from_reader(
                            reader, ed["gate_up"], slice_half=0, tile_inmajor=tile_inmajor
                        )
                        bu, uq, ri_u, au, mu = _pack_one_matrix_from_reader(
                            reader, ed["gate_up"], slice_half=1, tile_inmajor=tile_inmajor
                        )
                    else:
                        bg, gq, ri_g, ag, mg = _pack_one_matrix_from_reader(
                            reader, ed["gate"], tile_inmajor=tile_inmajor
                        )
                        bu, uq, ri_u, au, mu = _pack_one_matrix_from_reader(
                            reader, ed["up"], tile_inmajor=tile_inmajor
                        )
                    if ri_u != ri_g:
                        raise Fitq2FormatError(
                            f"Expert L{lid} E{eid} gate/up rot_in mismatch: gate={ri_g} != up={ri_u}"
                        )
                    if mg["rot_out"] != mu["rot_out"]:
                        raise Fitq2FormatError(
                            f"Expert L{lid} E{eid} gate/up rot_out mismatch (Morrowmake/fitq#53): "
                            f"gate={mg['rot_out']} != up={mu['rot_out']}"
                        )
                    bd, dq, _ri_d, ad, md = _pack_one_matrix_from_reader(
                        reader, ed["down"], tile_inmajor=tile_inmajor
                    )
                    gb, ub, db = len(bg), len(bu), len(bd)
                    pay = gb + ub + db
                    tot = align_up(pay, Q4_ALIGN_PAGE)
                    rec_bytes = bg + bu + bd + (b"\x00" * (tot - pay))
                    cur_off = fo.tell()
                    fo.write(rec_bytes)
                    ecrc = (zlib.crc32(rec_bytes) & 0xFFFFFFFF) if compute_crc else 0

                    idx = li * n_experts + eid
                    old_et = struct.unpack_from(_EDESC_FMT, new_eraw, idx * 128)
                    frank, fprob = old_et[30], old_et[33]
                    eflags = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN
                    if (
                        mg["has_in_signs"] or mg["has_out_signs"]
                        or mu["has_in_signs"] or mu["has_out_signs"]
                        or md["has_in_signs"] or md["has_out_signs"]
                    ):
                        eflags |= Q4_EFLAG_FWHT_SIGNS
                    struct.pack_into(
                        _EDESC_FMT,
                        new_eraw,
                        idx * 128,
                        cur_off, tot, pay,
                        0, gb, gb, ub, gb + ub, db,
                        *zeros5, *zeros5, *zeros5,
                        gq, uq, dq, ri_g, Q4_LAYOUT_HVX_FITQ2_32, 0,
                        frank, eflags, 0, fprob, ecrc,
                    )
                    new_exp_bytes += tot
                    exp_sizes[idx] = tot
                    max_exp_b = max(max_exp_b, tot)
                    nan_c += ag[0] + au[0] + ad[0]
                    inf_c += ag[1] + au[1] + ad[1]
                    ovf_c += ag[2] + au[2] + ad[2]
                    sub_c += ag[3] + au[3] + ad[3]
                    zero_c += ag[4] + au[4] + ad[4]
                    min_nz = min(min_nz, ag[5], au[5], ad[5])
                    max_sc = max(max_sc, ag[6], au[6], ad[6])

            # Preserve hot pin hints up to pin_budget_gib
            order = sorted(
                range(n_layers * n_experts),
                key=lambda i: -struct.unpack_from("<f", new_eraw, i * 128 + 120)[0],
            )
            pin_acc = 0
            pin_lim = int(pin_budget_gib * (1024 ** 3))
            pinned = 0
            for idx in order:
                if pin_acc + exp_sizes[idx] <= pin_lim:
                    fl = struct.unpack_from("<I", new_eraw, idx * 128 + 112)[0] | Q4_EFLAG_PIN_HINT
                    struct.pack_into("<I", new_eraw, idx * 128 + 112, fl)
                    pin_acc += exp_sizes[idx]
                    pinned += 1

            # Copy & shift optional blk.40 MTP region
            new_mtp_off = align_up(fo.tell(), Q4_ALIGN_PAGE) if old_mtp_b > 0 else 0
            new_mtp_b = old_mtp_b
            if old_mtp_b > 0:
                if new_mtp_off > fo.tell():
                    fo.write(b"\x00" * (new_mtp_off - fo.tell()))
                delta_mtp = new_mtp_off - old_mtp_off
                for i in range(tcnt):
                    t_fo = struct.unpack_from("<Q", new_traw, i * 128)[0]
                    if t_fo >= old_mtp_off:
                        struct.pack_into("<Q", new_traw, i * 128, t_fo + delta_mtp)
                copy_range(fb, fo, old_mtp_off, old_mtp_b)
                for i in range(n_layers * n_experts, ecnt):
                    e_fo, e_tot = struct.unpack_from("<QI", new_eraw, i * 128)
                    struct.pack_into("<Q", new_eraw, i * 128, e_fo + delta_mtp)
                    max_exp_b = max(max_exp_b, e_tot)

            old_meta.update({
                "harmony_version": "v7.0",
                "codec": "fitq_2.0",
                "layout": "HVX_FITQ2_32",
                "base_q4rm": base_q4rm.name,
                "fitq2_snapshot": reader.summary["snapshot"],
                "fitq2_a8_block_size": reader.a8_block_size,
                "fitq2_weights_sha256": reader.summary["weights_sha256"],
                "fitq2_signature": reader.summary["signature"],
                "max_expert_codes_cap": max_expert_codes,
                "per_layer_codes": exp_inv["per_layer_codes"],
                "code_hist": exp_inv["code_hist"],
                "proj_code_hist": exp_inv["proj_code_hist"],
                "slab_hist_kib": proj["slab_hist_kib"],
                "avg_expert_bpw": proj["avg_expert_bpw"],
            })
            meta_bytes = json.dumps(old_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
            new_meta_off = align_up(fo.tell(), Q4_ALIGN_PAGE)
            if new_meta_off > fo.tell():
                fo.write(b"\x00" * (new_meta_off - fo.tell()))
            fo.write(meta_bytes)
            new_total = align_up(fo.tell(), Q4_ALIGN_PAGE)
            if new_total > fo.tell():
                fo.write(b"\x00" * (new_total - fo.tell()))

            if new_total > max_q4rm_bytes:
                fo.close()
                tmp_out.unlink(missing_ok=True)
                raise Fitq2FormatError(
                    f"Packed V7 .q4rm ({new_total:,} B) exceeds hard 16 GB RAM cap ({max_q4rm_bytes:,} B)!"
                )

            struct.pack_into("<I", hdr, 12, mflags | (Q4_MODEL_FLAG_HAS_CRC32 if compute_crc else 0))
            struct.pack_into("<Q", hdr, 16, new_total)
            struct.pack_into("<I", hdr, 140, max_exp_b)
            struct.pack_into("<f", hdr, 172, float(proj["avg_expert_bpw"]))
            segs[4], segs[5] = new_meta_off, len(meta_bytes)
            segs[12], segs[13] = new_exp_off, new_exp_bytes
            segs[14], segs[15] = new_mtp_off, new_mtp_b
            struct.pack_into("<16Q", hdr, 192, *segs)
            qp_b = profile_label.encode("utf-8")[:63]
            hdr[784 : 784 + 64] = qp_b + b"\x00" * (64 - len(qp_b))
            hdr[848 : 880] = bytes.fromhex(reader.summary["weights_sha256"])
            struct.pack_into(
                _AUDIT_FMT,
                hdr,
                880,
                nan_c, inf_c, ovf_c, sub_c, zero_c,
                3 if (nan_c == 0 and inf_c == 0 and sub_c == 0) else 1,
                0.0 if not math.isfinite(min_nz) else float(min_nz),
                float(max_sc),
            )
            recompute_header_crc32(hdr)
            fo.seek(0); fo.write(hdr)
            fo.seek(tdir_off); fo.write(new_traw)
            fo.seek(edir_off); fo.write(new_eraw)

        os.replace(tmp_out, out_q4rm)

    return _finalize_pack_report(
        reader=reader,
        exp_inv=exp_inv,
        proj=proj,
        dense_inv=None,
        out_q4rm=out_q4rm,
        max_expert_codes=max_expert_codes,
        max_q4rm_bytes=max_q4rm_bytes,
        verify_bitexact=verify_bitexact,
        tile_inmajor=tile_inmajor,
        require_complete_trunk=False,
        t0=t0,
        mode="base_splice",
    )


def _pack_standalone(
    *,
    reader: Fitq2CheckpointReader,
    exp_inv: Mapping[str, Any],
    proj: Mapping[str, Any],
    source_model_dir: Optional[Path],
    out_q4rm: Optional[Path],
    max_expert_codes: int,
    ban_codes: Sequence[str],
    max_q4rm_bytes: int,
    profile_label: str,
    compute_crc: bool,
    tile_inmajor: bool,
    dry_run: bool,
    verify_bitexact: bool,
    allow_experts_only: bool,
    parent_model: Optional[str],
    t0: float,
) -> Dict[str, Any]:
    """Pack a complete standalone `.q4rm` directly from a FITQ 2.0 checkpoint (+ optional source BF16/config).

    Packs ALL dense backbone tensors (HC, GDN, QSA, shared_expert, Layer-1 PLE dense projections),
    1D norms/biases/routers (folding Gemma `(1+w)`, pre-negating `ssm_a`, keeping `linear_attn.norm`
    direct), `lm_head`, `embed_tokens` (native 2-plane `int8row` or BF16), and routed experts.
    Fails closed if any required dense tensor is missing unless `allow_experts_only=True`.
    """
    n_layers = exp_inv["n_layers"]
    n_experts = exp_inv["n_experts"]
    ecnt = n_layers * n_experts

    src_lookup = _SourceSafetensorsLookup(source_model_dir) if source_model_dir is not None else None
    dense_inv = discover_fitq2_dense_trunk(
        reader,
        exp_inv,
        source_lookup=src_lookup,
        require_complete_trunk=not allow_experts_only,
        ban_codes=ban_codes,
    )
    cfg = _load_optional_model_config(reader, source_model_dir)
    tc = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    if not isinstance(tc, dict):
        tc = {}

    dense_entries: List[Dict[str, Any]] = dense_inv["dense_entries"]
    lm_head_entry: Optional[Dict[str, Any]] = dense_inv["lm_head_entry"]
    embd_entry: Optional[Dict[str, Any]] = dense_inv["embd_entry"]
    tcnt = len(dense_entries) + (1 if lm_head_entry is not None else 0) + (1 if embd_entry is not None else 0)

    tdir_off = Q4_HEADER_BYTES
    edir_off = align_up(tdir_off + max(1, tcnt) * 128, Q4_ALIGN_PAGE)
    dense_off = align_up(edir_off + ecnt * 128, Q4_ALIGN_PAGE)

    # Project exact dense / lm_head / embed_tokens segment sizes without loading tile payloads
    cur_d = dense_off
    for ent in dense_entries:
        cur_d = align_up(cur_d, Q4_ALIGN_VEC)
        cur_d += _project_dense_entry_bytes(reader, ent, src_lookup)
    dense_b_proj = align_up(cur_d - dense_off, Q4_ALIGN_PAGE) if dense_entries else 0

    lm_off_proj = align_up(dense_off + dense_b_proj, Q4_ALIGN_PAGE)
    lm_b_proj = align_up(_project_dense_entry_bytes(reader, lm_head_entry, src_lookup), Q4_ALIGN_PAGE) if lm_head_entry else 0

    embd_off_proj = align_up(lm_off_proj + lm_b_proj, Q4_ALIGN_PAGE)
    embd_b_proj = align_up(_project_dense_entry_bytes(reader, embd_entry, src_lookup), Q4_ALIGN_PAGE) if embd_entry else 0

    exp_off_proj = align_up(embd_off_proj + embd_b_proj, Q4_ALIGN_PAGE)
    est_meta_b = 12288
    est_total = align_up(exp_off_proj + proj["total_expert_bytes"] + est_meta_b, Q4_ALIGN_PAGE)
    cap_ok = est_total <= max_q4rm_bytes

    if dry_run:
        rep = {
            "mode": "dry_run_standalone_experts_only" if allow_experts_only else "dry_run_standalone_full_trunk",
            "passed": cap_ok,
            "complete_trunk": not allow_experts_only,
            "fitq2_summary": reader.summary,
            "n_layers": n_layers,
            "n_experts": n_experts,
            "dense_tensors_found": len(dense_entries),
            "has_lm_head": lm_head_entry is not None,
            "has_embed_tokens": embd_entry is not None,
            "routers_found": sum(1 for e in dense_entries if e["tid"] == Q4_TID_FFN_GATE_INP),
            "max_expert_codes_cap": max_expert_codes,
            "max_codes_observed_in_any_layer": exp_inv["max_codes_observed_in_any_layer"],
            "per_layer_codes": exp_inv["per_layer_codes"],
            "code_hist": exp_inv["code_hist"],
            "proj_code_hist": exp_inv["proj_code_hist"],
            "projected_dense_bytes": dense_b_proj,
            "projected_lm_head_bytes": lm_b_proj,
            "projected_embed_tokens_bytes": embd_b_proj,
            "projected_expert_bytes": proj["total_expert_bytes"],
            "projected_q4rm_bytes": est_total,
            "max_q4rm_bytes_cap": max_q4rm_bytes,
            "within_cap": cap_ok,
            "headroom_bytes": max_q4rm_bytes - est_total,
            "slab_hist_kib": proj["slab_hist_kib"],
            "avg_expert_bpw": proj["avg_expert_bpw"],
        }
        if not cap_ok:
            raise Fitq2FormatError(f"Projected .q4rm ({est_total:,} B) exceeds hard cap ({max_q4rm_bytes:,} B)!")
        return rep

    if out_q4rm is None:
        raise ValueError("--out is required unless --dry-run is set")
    _check_not_immutable(out_q4rm)

    # Infer model geometry from tensors + config.json (with canonical Qwen4-35B-A3B defaults)
    e0 = exp_inv["layers"][exp_inv["layer_ids"][0]][0]
    r_d0 = reader.tensors[e0["down"]]
    hidden_size = int(tc.get("hidden_size", r_d0["shape"][0]))
    inter_size = int(tc.get("moe_intermediate_size", r_d0["shape"][1]))
    shared_inter_size = int(tc.get("shared_expert_intermediate_size", inter_size))
    vocab_size = int(tc.get("vocab_size", 248320))
    n_experts_used = int(tc.get("num_experts_per_tok", min(8, n_experts)))

    out_q4rm.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_q4rm.with_suffix(".q4rm.tmp")
    traw = bytearray(tcnt * 128)
    eraw = bytearray(ecnt * 128)
    nan_c = inf_c = ovf_c = sub_c = zero_c = 0
    min_nz, max_sc = float("inf"), 0.0
    max_exp_b = 0
    new_exp_bytes = 0
    zeros5 = (0, 0, 0, 0, 0)
    td_idx = 0
    dense_ftq2_meta: List[Dict[str, Any]] = []

    def _accumulate_audit(aud: Optional[Tuple[int, int, int, int, int, float, float]]) -> None:
        nonlocal nan_c, inf_c, ovf_c, sub_c, zero_c, min_nz, max_sc
        if aud is None:
            return
        nan_c += aud[0]
        inf_c += aud[1]
        ovf_c += aud[2]
        sub_c += aud[3]
        zero_c += aud[4]
        min_nz = min(min_nz, aud[5])
        max_sc = max(max_sc, aud[6])

    def _write_td_entry(fo, cur_off: int, enc: Mapping[str, Any]) -> int:
        nonlocal td_idx
        raw = enc["raw"]
        fo.seek(cur_off)
        fo.write(raw)
        rcrc = (zlib.crc32(raw) & 0xFFFFFFFF) if compute_crc else 0
        d0, d1, d2, d3 = enc["dims"]
        po = enc["plane_off"]
        ps = enc["plane_size"]
        fwht_bs_u16 = int(enc["fwht_block_size"])
        fwht_bs_u16 = fwht_bs_u16 if fwht_bs_u16 > 1 else 0
        struct.pack_into(
            _TDESC_FMT,
            traw,
            td_idx * 128,
            cur_off, len(raw),
            d0, d1, d2, d3,
            po[0], po[1], po[2], po[3], po[4], po[5],
            ps[0], ps[1], ps[2], ps[3], ps[4], ps[5],
            enc["flags"], 0, rcrc, enc["region_hint"],
            enc["tid"], enc["layer_id"], enc["qtype"], fwht_bs_u16,
            enc["layout_mode"], enc["n_dims"], enc["n_planes"], enc["scale_dtype"],
            enc["group_size"], 0, *([0] * 15),
        )
        if enc["is_ftq2"]:
            dense_ftq2_meta.append({
                "td_idx": td_idx,
                "layer_id": enc["layer_id"],
                "tid": enc["tid"],
                "tensor_name": enc["tensor_name"],
                "row_slice": enc["row_slice"],
            })
        _accumulate_audit(enc["audit"])
        td_idx += 1
        return cur_off + len(raw)

    with tmp_out.open("wb") as fo:
        fo.write(b"\x00" * dense_off)

        # 1. Dense trunk tensors (128B-aligned inside dense segment)
        cur_pos = dense_off
        for ent in dense_entries:
            enc = _encode_dense_entry(reader, ent, source_lookup=src_lookup, tile_inmajor=tile_inmajor)
            cur_pos = align_up(cur_pos, Q4_ALIGN_VEC)
            cur_pos = _write_td_entry(fo, cur_pos, enc)
            if ent["tid"] == Q4_TID_FFN_GATE_SHEXP:
                shared_inter_size = int(enc["dims"][1])
        dense_b = align_up(cur_pos - dense_off, Q4_ALIGN_PAGE) if dense_entries else 0
        cur_pos = align_up(dense_off + dense_b, Q4_ALIGN_PAGE)

        # 2. lm_head segment (4 KiB-aligned)
        lm_off = 0
        lm_b = 0
        if lm_head_entry is not None:
            enc_lm = _encode_dense_entry(reader, lm_head_entry, source_lookup=src_lookup, tile_inmajor=tile_inmajor)
            lm_off = align_up(cur_pos, Q4_ALIGN_PAGE)
            cur_pos = _write_td_entry(fo, lm_off, enc_lm)
            lm_b = align_up(cur_pos - lm_off, Q4_ALIGN_PAGE)
            cur_pos = lm_off + lm_b
            vocab_size = int(enc_lm["dims"][1])

        # 3. embed_tokens segment (4 KiB-aligned, O_DIRECT-ready)
        embd_off = 0
        embd_b = 0
        if embd_entry is not None:
            enc_em = _encode_dense_entry(reader, embd_entry, source_lookup=src_lookup, tile_inmajor=tile_inmajor)
            embd_off = align_up(cur_pos, Q4_ALIGN_PAGE)
            cur_pos = _write_td_entry(fo, embd_off, enc_em)
            embd_b = align_up(cur_pos - embd_off, Q4_ALIGN_PAGE)
            cur_pos = embd_off + embd_b
            vocab_size = int(enc_em["dims"][1])

        # 4. Routed experts segment (4 KiB-aligned per expert)
        exp_off = align_up(cur_pos, Q4_ALIGN_PAGE)
        fo.seek(exp_off)
        for li, lid in enumerate(exp_inv["layer_ids"]):
            for eid in range(n_experts):
                ed = exp_inv["layers"][lid][eid]
                if "gate_up" in ed:
                    bg, gq, ri_g, ag, mg = _pack_one_matrix_from_reader(
                        reader, ed["gate_up"], slice_half=0, tile_inmajor=tile_inmajor
                    )
                    bu, uq, ri_u, au, mu = _pack_one_matrix_from_reader(
                        reader, ed["gate_up"], slice_half=1, tile_inmajor=tile_inmajor
                    )
                else:
                    bg, gq, ri_g, ag, mg = _pack_one_matrix_from_reader(
                        reader, ed["gate"], tile_inmajor=tile_inmajor
                    )
                    bu, uq, ri_u, au, mu = _pack_one_matrix_from_reader(
                        reader, ed["up"], tile_inmajor=tile_inmajor
                    )
                if ri_u != ri_g:
                    raise Fitq2FormatError(
                        f"Expert L{lid} E{eid} gate/up rot_in mismatch: gate={ri_g} != up={ri_u}"
                    )
                if mg["rot_out"] != mu["rot_out"]:
                    raise Fitq2FormatError(
                        f"Expert L{lid} E{eid} gate/up rot_out mismatch (Morrowmake/fitq#53): "
                        f"gate={mg['rot_out']} != up={mu['rot_out']}"
                    )
                bd, dq, _ri_d, ad, md = _pack_one_matrix_from_reader(
                    reader, ed["down"], tile_inmajor=tile_inmajor
                )
                gb, ub, db = len(bg), len(bu), len(bd)
                pay = gb + ub + db
                tot = align_up(pay, Q4_ALIGN_PAGE)
                rec_bytes = bg + bu + bd + (b"\x00" * (tot - pay))
                cur_off = fo.tell()
                fo.write(rec_bytes)
                ecrc = (zlib.crc32(rec_bytes) & 0xFFFFFFFF) if compute_crc else 0

                idx = li * n_experts + eid
                eflags = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN
                if (
                    mg["has_in_signs"] or mg["has_out_signs"]
                    or mu["has_in_signs"] or mu["has_out_signs"]
                    or md["has_in_signs"] or md["has_out_signs"]
                ):
                    eflags |= Q4_EFLAG_FWHT_SIGNS
                struct.pack_into(
                    _EDESC_FMT,
                    eraw,
                    idx * 128,
                    cur_off, tot, pay,
                    0, gb, gb, ub, gb + ub, db,
                    *zeros5, *zeros5, *zeros5,
                    gq, uq, dq, ri_g, Q4_LAYOUT_HVX_FITQ2_32, 0,
                    eid, eflags, 0, float(1.0 / max(1, n_experts)), ecrc,
                )
                new_exp_bytes += tot
                max_exp_b = max(max_exp_b, tot)
                _accumulate_audit(ag)
                _accumulate_audit(au)
                _accumulate_audit(ad)

        model_name_str = _extract_model_name_from_config(cfg, parent_model)
        meta_obj = {
            "harmony_version": "v7.0",
            "codec": "fitq_2.0",
            "layout": "HVX_FITQ2_32",
            "standalone": True,
            "complete_trunk": not allow_experts_only,
            "model_name": model_name_str,
            "dense_tensors_count": len(dense_entries),
            "dense_ftq2_count": len(dense_ftq2_meta),
            "has_lm_head": lm_head_entry is not None,
            "has_embed_tokens": embd_entry is not None,
            "fitq2_snapshot": reader.summary["snapshot"],
            "fitq2_a8_block_size": reader.a8_block_size,
            "fitq2_weights_sha256": reader.summary["weights_sha256"],
            "fitq2_signature": reader.summary["signature"],
            "max_expert_codes_cap": max_expert_codes,
            "per_layer_codes": exp_inv["per_layer_codes"],
            "code_hist": exp_inv["code_hist"],
            "proj_code_hist": exp_inv["proj_code_hist"],
            "slab_hist_kib": proj["slab_hist_kib"],
            "avg_expert_bpw": proj["avg_expert_bpw"],
        }
        meta_bytes = json.dumps(meta_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        meta_off = align_up(fo.tell(), Q4_ALIGN_PAGE)
        if meta_off > fo.tell():
            fo.write(b"\x00" * (meta_off - fo.tell()))
        fo.write(meta_bytes)
        new_total = align_up(fo.tell(), Q4_ALIGN_PAGE)
        if new_total > fo.tell():
            fo.write(b"\x00" * (new_total - fo.tell()))

        if new_total > max_q4rm_bytes:
            fo.close()
            tmp_out.unlink(missing_ok=True)
            raise Fitq2FormatError(
                f"Packed V7 .q4rm ({new_total:,} B) exceeds hard 16 GB RAM cap ({max_q4rm_bytes:,} B)!"
            )

        hdr = bytearray(Q4_HEADER_BYTES)
        mflags = (
            Q4_MODEL_FLAG_GDN_PAIR_GROUPED
            | Q4_MODEL_FLAG_SSM_A_NEGATED
            | Q4_MODEL_FLAG_HAS_SPLIT_HC
            | Q4_MODEL_FLAG_HAS_SPLIT_QKVZ
            | Q4_MODEL_FLAG_HAS_SPLIT_BA
            | (Q4_MODEL_FLAG_HAS_TOKEN_EMBD if embd_b > 0 else 0)
            | (Q4_MODEL_FLAG_HAS_CRC32 if compute_crc else 0)
        )
        struct.pack_into(
            "<4IQII",
            hdr,
            0,
            Q4_MAGIC_RM, Q4_FORMAT_VERSION, Q4_HEADER_BYTES, mflags, new_total, 0, Q4_LAYOUT_HVX_FITQ2_32,
        )

        # [32..191] Complete Qwen4-35B-A3B geometry header
        qsa_head_dim = int(tc.get("head_dim", 256))
        mrope_raw = tc.get("rope_scaling", {}).get("mrope_section", [11, 11, 10]) if isinstance(tc.get("rope_scaling"), dict) else [11, 11, 10]
        mrope = [int(mrope_raw[i]) if i < len(mrope_raw) else 0 for i in range(4)]
        rms_eps = float(tc.get("rms_norm_eps", 1e-6))
        rope_theta = float(tc.get("rope_theta", 10_000_000.0))
        qsa_attn_scale = float(1.0 / math.sqrt(float(max(1, qsa_head_dim))))
        struct.pack_into(
            _GEOM_FMT,
            hdr,
            32,
            n_layers, 0, hidden_size, vocab_size,
            n_experts, n_experts_used, inter_size, shared_inter_size,
            int(tc.get("hc_streams", 4)), int(tc.get("hc_lowrank", 256)),
            int(tc.get("linear_num_key_heads", 16)), int(tc.get("linear_num_value_heads", 32)),
            int(tc.get("linear_key_head_dim", 128)), int(tc.get("linear_conv_kernel_dim", 4)),
            int(tc.get("num_attention_heads", 16)), int(tc.get("num_key_value_heads", 2)),
            qsa_head_dim, int(tc.get("qsa_rotary_dim", 64)),
            int(tc.get("qsa_idx_heads", 4)), int(tc.get("qsa_idx_dim", 128)),
            int(tc.get("qsa_idx_block_ratio", 4)), int(tc.get("qsa_top_k_tokens", 2048)),
            mrope[0], mrope[1], mrope[2], mrope[3],
            int(tc.get("max_position_embeddings", 262144)),
            max_exp_b,
            int(dense_inv["qsa_layer_mask"]),
            rope_theta,
            rms_eps, qsa_attn_scale, 1.0, float(proj["avg_expert_bpw"]),
            0, 0, 0, 0,
        )

        # [192..319] Directory & Segment Offsets
        struct.pack_into(
            "<16Q",
            hdr,
            192,
            tdir_off, tcnt, edir_off, ecnt, meta_off, len(meta_bytes),
            dense_off if dense_b > 0 else 0, dense_b,
            lm_off, lm_b,
            embd_off, embd_b,
            exp_off, new_exp_bytes,
            0, 0,
        )

        # [320..655] Embedded PLE / Engram Hash Parameters
        ple_consts = dense_inv["ple_consts"]
        ple_mults_in = ple_consts.get("layer_multipliers", list(Q4_PLE_MULTIPLIERS_DEF))
        ple_mults = [int(ple_mults_in[i]) if i < len(ple_mults_in) else 0 for i in range(4)]
        ple_hv_in = ple_consts.get("ngram_heads_vocab_sizes", list(Q4_PLE_HEAD_VOCAB_DEF))
        ple_hv = [int(ple_hv_in[i]) if i < len(ple_hv_in) else int(Q4_PLE_HEAD_VOCAB_DEF[i]) for i in range(16)]
        if "ngram_heads_offsets" in ple_consts and len(ple_consts["ngram_heads_offsets"]) >= 16:
            ple_ho = [int(ple_consts["ngram_heads_offsets"][i]) for i in range(16)]
        else:
            ple_ho = []
            acc_o = 0
            for hv in ple_hv:
                ple_ho.append(acc_o)
                acc_o += hv
        ple_rows_active = sum(ple_hv)
        ple_rows_padded = align_up(ple_rows_active, 512)
        struct.pack_into(
            _PLE_HDR_FMT,
            hdr,
            320,
            1, 3, 8, 128, 4, 3, 248044, 248056,
            ple_rows_active, ple_rows_padded,
            *ple_mults,
            *ple_hv,
            *ple_ho,
        )

        mn_b = model_name_str.encode("utf-8")[:127]
        hdr[656 : 656 + len(mn_b)] = mn_b
        qp_b = profile_label.encode("utf-8")[:63]
        hdr[784 : 784 + 64] = qp_b + b"\x00" * (64 - len(qp_b))
        hdr[848 : 880] = bytes.fromhex(reader.summary["weights_sha256"])
        struct.pack_into(
            _AUDIT_FMT,
            hdr,
            880,
            nan_c, inf_c, ovf_c, sub_c, zero_c,
            3 if (nan_c == 0 and inf_c == 0 and sub_c == 0) else 1,
            0.0 if not math.isfinite(min_nz) else float(min_nz),
            float(max_sc),
        )
        recompute_header_crc32(hdr)
        fo.seek(0); fo.write(hdr)
        if tcnt > 0:
            fo.seek(tdir_off); fo.write(traw)
        fo.seek(edir_off); fo.write(eraw)

    os.replace(tmp_out, out_q4rm)
    return _finalize_pack_report(
        reader=reader,
        exp_inv=exp_inv,
        proj=proj,
        dense_inv=dense_inv,
        out_q4rm=out_q4rm,
        max_expert_codes=max_expert_codes,
        max_q4rm_bytes=max_q4rm_bytes,
        verify_bitexact=verify_bitexact,
        tile_inmajor=tile_inmajor,
        require_complete_trunk=not allow_experts_only,
        t0=t0,
        mode="standalone_experts_only" if allow_experts_only else "standalone_full_trunk",
    )


def _finalize_pack_report(
    *,
    reader: Fitq2CheckpointReader,
    exp_inv: Mapping[str, Any],
    proj: Mapping[str, Any],
    dense_inv: Optional[Mapping[str, Any]],
    out_q4rm: Path,
    max_expert_codes: int,
    max_q4rm_bytes: int,
    verify_bitexact: bool,
    tile_inmajor: bool,
    require_complete_trunk: bool,
    t0: float,
    mode: str,
) -> Dict[str, Any]:
    h = hashlib.sha256()
    with out_q4rm.open("rb") as f:
        for ch in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(ch)
    hx = h.hexdigest()
    (out_q4rm.parent / f"{out_q4rm.name}.sha256").write_text(
        f"{hx}  {out_q4rm.name}\n", encoding="utf-8", newline="\n"
    )
    vr = verify_fitq2_q4rm(
        out_q4rm,
        max_q4rm_bytes=max_q4rm_bytes,
        max_expert_codes=max_expert_codes,
        sample_crc=True,
        require_complete_trunk=require_complete_trunk,
    )
    if not vr["passed"]:
        raise Fitq2FormatError(f"Post-pack verification failed: {vr['issues']}")

    bitexact_checked = 0
    if verify_bitexact:
        bitexact_checked = verify_q4rm_bitexact_vs_fitq2(
            out_q4rm, reader, exp_inv, dense_inv=dense_inv, tile_inmajor=tile_inmajor
        )

    fsz = out_q4rm.stat().st_size
    return {
        "mode": mode,
        "passed": True,
        "complete_trunk": require_complete_trunk or (mode == "base_splice"),
        "out_q4rm": str(out_q4rm),
        "bytes": fsz,
        "max_q4rm_bytes_cap": max_q4rm_bytes,
        "within_cap": fsz <= max_q4rm_bytes,
        "headroom_bytes": max_q4rm_bytes - fsz,
        "sha256": hx,
        "fitq2_weights_sha256": reader.summary["weights_sha256"],
        "n_layers": exp_inv["n_layers"],
        "n_experts": exp_inv["n_experts"],
        "dense_tensors_packed": dense_inv["dense_count"] if dense_inv else 0,
        "has_lm_head": dense_inv["has_lm_head"] if dense_inv else True,
        "has_embed_tokens": dense_inv["has_embed_tokens"] if dense_inv else True,
        "max_expert_codes_cap": max_expert_codes,
        "per_layer_codes": exp_inv["per_layer_codes"],
        "code_hist": exp_inv["code_hist"],
        "proj_code_hist": exp_inv["proj_code_hist"],
        "slab_hist_kib": proj["slab_hist_kib"],
        "avg_expert_bpw": proj["avg_expert_bpw"],
        "bitexact_matrices_checked": bitexact_checked,
        "verify": vr,
        "elapsed_sec": round(time.time() - t0, 3),
    }


# =============================================================================
# 5. Streaming `.q4rm` FITQ 2.0 Structural & 0-ULP Bit-Exact Verifier
# =============================================================================

def _verify_ftq2_blob_at(
    f,
    file_off: int,
    expected_bytes: int,
    expected_qtype: int,
    label: str,
    banned: set[str],
    issues: List[str],
    expected_fwht_block_size: Optional[int] = None,
    out_rot_meta: Optional[List[Tuple[int, int, int]]] = None,
) -> Optional[str]:
    cname = FITQ2_QT_TO_NAME.get(expected_qtype)
    if cname is None:
        issues.append(f"{label} invalid FITQ2 qtype={expected_qtype}")
        return None
    if cname in banned:
        issues.append(f"{label} uses banned FITQ2 code {cname!r} (banned={sorted(banned)})")
    f.seek(file_off)
    mh = struct.unpack(_FTQ2_HDR_FMT, f.read(128))
    if mh[0] != Q4_FITQ2_MAT_MAGIC or mh[1] != Q4_FITQ2_MAT_VERSION:
        issues.append(f"{label} bad FTQ2 magic/ver: {mh[0]:#x}/{mh[1]}")
        return cname
    cid, flg, a8b, ri, ro, nr, nc, _unit_f, centre_f, tw, toff, soff, ioff, ooff, tb, res = mh[2:]
    if expected_fwht_block_size is not None:
        exp_fbs = int(ri) if int(ri) > 1 else 0
        if int(expected_fwht_block_size) != exp_fbs:
            issues.append(
                f"{label} td.fwht_block_size={expected_fwht_block_size} != FTQ2 rot_in-derived {exp_fbs} (rot_in={ri})"
            )
    if ro == 0 or (ro & (ro - 1)) != 0 or (ro > 1 and (ro < 16 or (nr % ro) != 0)):
        issues.append(f"{label} FTQ2 invalid rot_out={ro} for n_rows={nr}")
    has_out_signs = bool(flg & Q4_FITQ2_FLAG_OUT_SIGNS)
    if (ro > 1) != has_out_signs:
        issues.append(f"{label} FTQ2 rot_out={ro} inconsistent with OUT_SIGNS flag={has_out_signs}")
    if out_rot_meta is not None:
        out_rot_meta.append((int(ri), int(ro), int(flg)))
    if Q4_QT_HVX_FITQ2_BASE + cid != expected_qtype:
        issues.append(f"{label} FTQ2 code_id={cid} != qtype={expected_qtype}")
    if (flg & Q4_FITQ2_FLAG_SROW_FP32) == 0:
        issues.append(f"{label} FTQ2 missing mandatory SROW_FP32 flag")
    if a8b != 0 and (a8b < 16 or (a8b & (a8b - 1)) != 0):
        issues.append(f"{label} FTQ2 invalid a8_block_size={a8b}")
    if any(res):
        issues.append(f"{label} FTQ2 reserved bytes non-zero")
    exp_lay = ftq2_matrix_layout(
        nr, nc, cname, bool(flg & Q4_FITQ2_FLAG_IN_SIGNS), bool(flg & Q4_FITQ2_FLAG_OUT_SIGNS)
    )
    if (toff, soff, ioff, ooff, tb) != exp_lay or tb != expected_bytes:
        issues.append(f"{label} FTQ2 layout {(toff, soff, ioff, ooff, tb)} != {exp_lay} (bytes={expected_bytes})")
    f.seek(file_off + soff)
    sr = np.frombuffer(f.read(nr * 4), dtype="<f4")
    if not np.all(np.isfinite(sr)) or np.any(np.abs(sr) < FP32_MIN_NORMAL):
        issues.append(f"{label} FTQ2 FP32 s_row has invalid/subnormal value")
    if cname != "plain8":
        spec = FQ2_CODE_BY_ID[cid]
        if tw != spec.W or abs(centre_f - spec.centre) > 0.0:
            issues.append(f"{label} FTQ2 tile_words/centre mismatch")
    return cname


def verify_fitq2_q4rm(
    q4rm_path: Path,
    *,
    max_q4rm_bytes: int = V7_MAX_Q4RM_BYTES,
    max_expert_codes: int = 3,
    ban_codes: Sequence[str] = (),
    sample_crc: bool = True,
    crc_stride: int = 1,
    require_complete_trunk: bool = False,
) -> Dict[str, Any]:
    """Stream-verify a packed Harmony V7 FITQ 2.0 `.q4rm` container (dense trunk + lm_head + embd + experts)."""
    banned = set(ban_codes)
    for bc in banned:
        if bc != "plain8":
            get_fq2_code(bc)
    issues: List[str] = []
    fsz = q4rm_path.stat().st_size
    if fsz > max_q4rm_bytes:
        issues.append(f"Container size {fsz} B exceeds hard cap {max_q4rm_bytes} B")

    with q4rm_path.open("rb") as f:
        hdr = bytearray(f.read(Q4_HEADER_BYTES))
        if len(hdr) != Q4_HEADER_BYTES:
            return {"passed": False, "issues": ["File < 4096 B"]}
        magic, ver, hbytes, mflags, tot_b, hdr_crc, _ = struct.unpack_from("<4IQII", hdr, 0)
        if magic != Q4_MAGIC_RM or ver != Q4_FORMAT_VERSION or hbytes != Q4_HEADER_BYTES:
            issues.append(f"Bad header magic/ver/bytes: {magic:#x}/{ver:#x}/{hbytes}")
        if tot_b != fsz:
            issues.append(f"total_file_bytes={tot_b} != stat={fsz}")
        chk = bytearray(hdr)
        struct.pack_into("<I", chk, 24, 0)
        if (zlib.crc32(chk) & 0xFFFFFFFF) != hdr_crc:
            issues.append("Header CRC32 mismatch")

        n_layers, n_mtp, _hid, _voc, n_experts, _ = struct.unpack_from("<6I", hdr, 32)
        max_exp_hdr = struct.unpack_from("<I", hdr, 140)[0]
        qsa_mask = struct.unpack_from("<Q", hdr, 144)[0]
        avg_bpw = struct.unpack_from("<f", hdr, 172)[0]
        segs = struct.unpack_from("<16Q", hdr, 192)
        (
            tdir_off, tcnt, edir_off, ecnt, meta_off, meta_b,
            d_off, d_b, lm_off, lm_b, e_off, e_b, exp_off, exp_b, mtp_off, mtp_b,
        ) = segs

        for name, off, sz in (
            ("dense", d_off, d_b), ("lm_head", lm_off, lm_b), ("embd", e_off, e_b),
            ("exp", exp_off, exp_b), ("mtp", mtp_off, mtp_b),
        ):
            if sz > 0:
                if off % Q4_ALIGN_PAGE != 0:
                    issues.append(f"segment {name} off={off} not 4 KiB aligned")
                if off + sz > fsz:
                    issues.append(f"segment {name} overflows file ({off + sz} > {fsz})")

        if sample_crc and (mflags & Q4_MODEL_FLAG_HAS_CRC32) == 0:
            issues.append("Q4RM missing Q4_MODEL_FLAG_HAS_CRC32 flag")

        # Verify dense / lm_head / embed_tokens tensor directory entries
        present_tids: set[Tuple[int, int]] = set()
        dense_ftq2_checked = 0
        dense_qtype_hist: Dict[str, int] = {}
        if tcnt > 0:
            f.seek(tdir_off)
            traw = f.read(tcnt * 128)
            for ti in range(tcnt):
                td = struct.unpack_from(_TDESC_FMT, traw, ti * 128)
                t_fo, t_bs = td[0], td[1]
                t_flags, t_fseed, t_crc, _t_rhint = td[18], td[19], td[20], td[21]
                t_tid, t_lid, t_qt, t_fwht_bs = td[22], td[23], td[24], td[25]
                t_lm = td[26]
                present_tids.add((t_lid, t_tid))
                if t_fo + t_bs > fsz:
                    issues.append(f"tensor {ti} (L={t_lid}, tid={t_tid}) overflows file")
                    continue
                if t_lm == Q4_LAYOUT_HVX_FITQ2_32:
                    if t_fseed != 0:
                        issues.append(f"dense FTQ2 tensor {ti} (L={t_lid}, tid={t_tid}) non-zero fwht_seed={t_fseed}")
                    if t_tid != Q4_TID_TOKEN_EMBD and (t_flags & Q4_TFLAG_ODIRECT_STREAM) != 0:
                        issues.append(
                            f"dense FTQ2 tensor {ti} (L={t_lid}, tid={t_tid}) erroneously tagged Q4_TFLAG_ODIRECT_STREAM (flags={t_flags:#x})"
                        )
                    if (t_flags & Q4_TFLAG_NORM_PLUS_ONE) != 0:
                        issues.append(
                            f"dense FTQ2 tensor {ti} (L={t_lid}, tid={t_tid}) erroneously tagged Q4_TFLAG_NORM_PLUS_ONE (flags={t_flags:#x})"
                        )
                    cname = _verify_ftq2_blob_at(
                        f, t_fo, t_bs, t_qt, f"dense tensor {ti} (L={t_lid}, tid={t_tid})", banned, issues,
                        expected_fwht_block_size=t_fwht_bs,
                    )
                    if cname is not None:
                        dense_qtype_hist[cname] = dense_qtype_hist.get(cname, 0) + 1
                    dense_ftq2_checked += 1
                if t_tid == Q4_TID_TOKEN_EMBD:
                    req_emb_flags = Q4_TFLAG_PAGE_ALIGNED | Q4_TFLAG_ODIRECT_STREAM
                    if (t_flags & req_emb_flags) != req_emb_flags:
                        issues.append(
                            f"embed_tokens tensor {ti} missing PAGE_ALIGNED|ODIRECT_STREAM (flags={t_flags:#x})"
                        )
                    if t_fseed != 0 or t_fwht_bs != 0:
                        issues.append(
                            f"embed_tokens tensor {ti} invalid fwht_seed={t_fseed} or fwht_block_size={t_fwht_bs}"
                        )
                elif t_tid == Q4_TID_OUTPUT_LM_HEAD:
                    if (t_flags & Q4_TFLAG_PAGE_ALIGNED) == 0:
                        issues.append(f"lm_head tensor {ti} missing Q4_TFLAG_PAGE_ALIGNED (flags={t_flags:#x})")
                elif require_complete_trunk:
                    if t_fseed != 0:
                        issues.append(f"standalone tensor {ti} (L={t_lid}, tid={t_tid}) non-zero fwht_seed={t_fseed}")
                    if t_qt == Q4_QT_F32 and (td[27] == 1 or t_tid in (Q4_TID_SSM_CONV1D, Q4_TID_PLE_CONV1D)) and (t_flags & Q4_TFLAG_PROMOTED_F32) == 0:
                        issues.append(
                            f"F32 norm/1D/conv1d tensor {ti} (L={t_lid}, tid={t_tid}) missing Q4_TFLAG_PROMOTED_F32 (flags={t_flags:#x})"
                        )
                    if t_lm != Q4_LAYOUT_HVX_FITQ2_32 and t_fwht_bs != 0:
                        issues.append(
                            f"non-FTQ2 tensor {ti} (L={t_lid}, tid={t_tid}) non-zero fwht_block_size={t_fwht_bs}"
                        )
                if sample_crc and t_crc != 0 and (ti % max(1, int(crc_stride)) == 0 or ti == tcnt - 1):
                    f.seek(t_fo)
                    if (zlib.crc32(f.read(t_bs)) & 0xFFFFFFFF) != t_crc:
                        issues.append(f"tensor {ti} (L={t_lid}, tid={t_tid}) CRC32 mismatch")

        if require_complete_trunk:
            if d_b == 0 or lm_b == 0 or e_b == 0:
                issues.append(
                    f"Incomplete standalone .q4rm segments: dense={d_b} B, lm_head={lm_b} B, embd={e_b} B"
                )
            for gtid in REQUIRED_GLOBAL_TIDS:
                if (Q4_LAYER_GLOBAL, gtid) not in present_tids:
                    issues.append(f"Missing required global tensor tid={gtid}")
            for lid in range(n_layers):
                for ctid in REQUIRED_COMMON_LAYER_TIDS:
                    if (lid, ctid) not in present_tids:
                        issues.append(f"Missing required L{lid} common tensor tid={ctid}")
                is_qsa = bool((qsa_mask >> lid) & 1) if lid < 64 else (lid % 4 == 3)
                req_mix = REQUIRED_QSA_LAYER_TIDS if is_qsa else REQUIRED_GDN_LAYER_TIDS
                for mtid in req_mix:
                    if (lid, mtid) not in present_tids:
                        issues.append(f"Missing required L{lid} {'QSA' if is_qsa else 'GDN'} tensor tid={mtid}")
                if lid == 1:
                    for ptid in REQUIRED_PLE_LAYER_TIDS:
                        if (1, ptid) not in present_tids:
                            issues.append(f"Missing required L1 PLE tensor tid={ptid}")

        f.seek(edir_off)
        eraw = f.read(ecnt * 128)
        qtype_hist: Dict[str, int] = {}
        layer_codes: Dict[int, set[str]] = {}
        max_seen = 0
        ftq2_checked = 0
        stride = max(1, int(crc_stride))

        for i in range(ecnt):
            et = struct.unpack_from(_EDESC_FMT, eraw, i * 128)
            fo, tot, pay, go, gb, uo, ub, do, db = et[0:9]
            gq, uq, dq, _fwht_bs, lmode, _ebias, _frank, _eflags, _fseed, _fprob, ecrc = et[24:35]
            if fo % Q4_ALIGN_PAGE != 0 or tot % Q4_ALIGN_PAGE != 0:
                issues.append(f"expert {i} unaligned fo={fo} tot={tot}")
            if go != 0 or uo != gb or do != gb + ub or pay != gb + ub + db or pay > tot:
                issues.append(f"expert {i} invalid sub-matrix offsets/sizes")
            if fo + tot > fsz:
                issues.append(f"expert {i} overflows file")
            max_seen = max(max_seen, tot)

            is_trunk = i < n_layers * n_experts
            if is_trunk:
                lid = i // n_experts
                if lmode != Q4_LAYOUT_HVX_FITQ2_32:
                    issues.append(f"trunk expert {i} layout_mode={lmode} != Q4_LAYOUT_HVX_FITQ2_32 ({Q4_LAYOUT_HVX_FITQ2_32})")
                rot_meta: List[Tuple[int, int, int]] = []
                for m_off, m_b, m_q in ((go, gb, gq), (uo, ub, uq), (do, db, dq)):
                    cname = _verify_ftq2_blob_at(
                        f, fo + m_off, m_b, m_q, f"expert {i}", banned, issues,
                        out_rot_meta=rot_meta,
                    )
                    if cname is not None:
                        qtype_hist[cname] = qtype_hist.get(cname, 0) + 1
                        layer_codes.setdefault(lid, set()).add(cname)
                        ftq2_checked += 1
                if len(rot_meta) == 3:
                    (g_ri, g_ro, g_fl), (u_ri, u_ro, u_fl), (_d_ri, _d_ro, d_fl) = rot_meta
                    if g_ri != u_ri:
                        issues.append(f"expert {i} gate/up rot_in mismatch: {g_ri} != {u_ri}")
                    if g_ro != u_ro:
                        issues.append(f"expert {i} gate/up rot_out mismatch (fitq#53): {g_ro} != {u_ro}")
                    any_signs = bool((g_fl | u_fl | d_fl) & (Q4_FITQ2_FLAG_IN_SIGNS | Q4_FITQ2_FLAG_OUT_SIGNS))
                    if any_signs and (_eflags & Q4_EFLAG_FWHT_SIGNS) == 0:
                        issues.append(f"expert {i} has FTQ2 in/out signs but eflags missing Q4_EFLAG_FWHT_SIGNS")

            if sample_crc and (i % stride == 0 or i == ecnt - 1):
                if ecrc == 0:
                    issues.append(f"expert {i} missing CRC32")
                elif fo + tot <= fsz:
                    f.seek(fo)
                    if (zlib.crc32(f.read(tot)) & 0xFFFFFFFF) != ecrc:
                        issues.append(f"expert {i} CRC32 mismatch")

        for lid, cset in sorted(layer_codes.items()):
            if max_expert_codes > 0 and len(cset) > max_expert_codes:
                issues.append(
                    f"layer {lid} has {len(cset)} distinct expert codes {sorted(cset)} > cap {max_expert_codes}"
                )

        if max_seen != max_exp_hdr:
            issues.append(f"max_expert_bytes hdr={max_exp_hdr} != actual={max_seen}")
        if meta_b > 0:
            f.seek(meta_off)
            json.loads(f.read(meta_b).decode("utf-8"))
        aud = struct.unpack_from(_AUDIT_FMT, hdr, 880)
        if aud[0] != 0 or aud[1] != 0:
            issues.append(f"global scale audit nan={aud[0]} inf={aud[1]}")

    return {
        "passed": len(issues) == 0,
        "bytes": fsz,
        "max_q4rm_bytes_cap": max_q4rm_bytes,
        "within_cap": fsz <= max_q4rm_bytes,
        "n_layers": n_layers,
        "n_mtp": n_mtp,
        "n_experts": n_experts,
        "tensor_count": tcnt,
        "dense_bytes": d_b,
        "lm_head_bytes": lm_b,
        "embd_bytes": e_b,
        "max_expert_kib": max_seen // 1024,
        "avg_expert_bpw": round(avg_bpw, 4),
        "ftq2_headers_checked": ftq2_checked,
        "dense_ftq2_headers_checked": dense_ftq2_checked,
        "dense_qtype_hist": dict(sorted(dense_qtype_hist.items())),
        "qtype_hist": dict(sorted(qtype_hist.items())),
        "per_layer_codes": {str(k): sorted(v) for k, v in sorted(layer_codes.items())},
        "issues": issues,
    }


def _verify_one_ftq2_blob_bitexact(
    f,
    file_off: int,
    reader: Fitq2CheckpointReader,
    tname: str,
    *,
    half: Optional[int] = None,
    row_slice: Optional[Tuple[int, int]] = None,
) -> None:
    f.seek(file_off)
    mh = struct.unpack(_FTQ2_HDR_FMT, f.read(128))
    cid, flg, _a8b, _ri, _ro, nr, nc, unit_f, _cf, tw, toff, soff, ioff, ooff, _tb, _res = mh[2:]
    rec = reader.tensors[tname]
    kind = rec["kind"]
    src_sr = reader.read_part_numpy(tname, "s_row")
    if row_slice is not None:
        r0, r1 = row_slice
        src_sr = src_sr[r0:r1]
    elif half is not None:
        h_rows = src_sr.shape[0] // 2
        src_sr = src_sr[:h_rows] if half == 0 else src_sr[h_rows:]

    if kind == "packed":
        src_st = reader.read_part_numpy(tname, "streams")
        if row_slice is not None:
            r0, r1 = row_slice
            src_st = src_st[:, r0 // 16 : r1 // 16, :]
        elif half is not None:
            h_tiles = src_st.shape[1] // 2
            src_st = src_st[:, :h_tiles, :] if half == 0 else src_st[:, h_tiles:, :]
        r_bands = (nr + 511) // 512
        kt = nc // 16
        f.seek(file_off + toff)
        t32_raw = np.frombuffer(f.read(r_bands * kt * tw * 32 * 4), dtype="<u4")
        recov = untranspose_fitq2_tile32_to_input_major(
            t32_raw, nr, nc, tw, tile_inmajor=bool(flg & Q4_FITQ2_FLAG_TILE_INMAJOR)
        )
        if not np.array_equal(recov, src_st):
            raise Fitq2FormatError(f"Bit-exact TILE32 mismatch on {tname} (half={half}, slice={row_slice})")
        cname = FQ2_CODE_BY_ID[cid].name
        q_src = decode_ring_u8(cname, src_st[0, 0], 256)
        q_rec = decode_ring_u8(cname, recov[0, 0], 256)
        if not np.array_equal(q_src, q_rec):
            raise Fitq2FormatError(f"Decoded q mismatch on {tname}")
        if struct.pack("<f", unit_f) != struct.pack("<f", float(rec["unit"])):
            raise Fitq2FormatError(f"unit_f32 bit mismatch on {tname}")
    elif kind == "plain8":
        if cid != Q4_FITQ2_PLAIN8_CODE_ID or tw != Q4_FITQ2_PLAIN8_TILE_WORDS:
            raise Fitq2FormatError(
                f"plain8 FTQ2 header cid/tw mismatch on {tname}: cid={cid} tw={tw}"
            )
        src_u8 = reader.read_part_numpy(tname, "u8")
        if row_slice is not None:
            r0, r1 = row_slice
            src_u8 = src_u8[r0:r1, :]
        elif half is not None:
            h_rows = src_u8.shape[0] // 2
            src_u8 = src_u8[:h_rows, :] if half == 0 else src_u8[h_rows:, :]
        f.seek(file_off + toff)
        got_u8 = np.frombuffer(f.read(nr * nc), dtype=np.uint8).reshape(nr, nc)
        if not np.array_equal(got_u8, src_u8):
            raise Fitq2FormatError(f"Bit-exact plain8 u8 mismatch on {tname} (half={half}, slice={row_slice})")
        if struct.pack("<f", unit_f) != struct.pack("<f", 1.0):
            raise Fitq2FormatError(f"plain8 unit_f32 bit mismatch on {tname}: {unit_f!r}")
    else:
        raise Fitq2FormatError(f"Unsupported matrix kind={kind!r} in bit-exact check for {tname!r}")

    f.seek(file_off + soff)
    got_sr = np.frombuffer(f.read(nr * 4), dtype="<f4")
    if not np.array_equal(got_sr.view("<u4"), src_sr.astype("<f4").view("<u4")):
        raise Fitq2FormatError(f"FP32 s_row bit mismatch on {tname}")

    if rec["sign_in"] is not None:
        if (flg & Q4_FITQ2_FLAG_IN_SIGNS) == 0 or ioff < 128:
            raise Fitq2FormatError(f"Missing IN_SIGNS flag/offset on {tname}: flg={flg:#x} ioff={ioff}")
        src_in = reader.read_part_numpy(rec["sign_in"], "bits").astype("<u4", copy=False)
        n_in_w = (nc + 31) // 32
        f.seek(file_off + ioff)
        got_in = np.frombuffer(f.read(n_in_w * 4), dtype="<u4")
        if not np.array_equal(got_in, src_in):
            raise Fitq2FormatError(f"Bit-exact in_signs mismatch on {tname} (half={half})")
    elif (flg & Q4_FITQ2_FLAG_IN_SIGNS) != 0 or ioff != 0:
        raise Fitq2FormatError(f"Unexpected IN_SIGNS on {tname}: flg={flg:#x} ioff={ioff}")

    if "out_signs" in rec["parts"]:
        if (flg & Q4_FITQ2_FLAG_OUT_SIGNS) == 0 or ooff < 128:
            raise Fitq2FormatError(f"Missing OUT_SIGNS flag/offset on {tname}: flg={flg:#x} ooff={ooff}")
        src_out = reader.read_part_numpy(tname, "out_signs").astype("<u4", copy=False)
        if row_slice is not None:
            r0, r1 = row_slice
            src_out = src_out[r0 // 32 : r1 // 32]
        elif half is not None:
            h_w = nr // 32
            src_out = src_out[:h_w] if half == 0 else src_out[h_w : 2 * h_w]
        n_out_w = (nr + 31) // 32
        f.seek(file_off + ooff)
        got_out = np.frombuffer(f.read(n_out_w * 4), dtype="<u4")
        if not np.array_equal(got_out, src_out):
            raise Fitq2FormatError(f"Bit-exact out_signs mismatch on {tname} (half={half})")
    elif (flg & Q4_FITQ2_FLAG_OUT_SIGNS) != 0 or ooff != 0:
        raise Fitq2FormatError(f"Unexpected OUT_SIGNS on {tname}: flg={flg:#x} ooff={ooff}")


def verify_q4rm_bitexact_vs_fitq2(
    q4rm_path: Path,
    reader: Fitq2CheckpointReader,
    exp_inv: Mapping[str, Any],
    *,
    dense_inv: Optional[Mapping[str, Any]] = None,
    tile_inmajor: bool = False,
) -> int:
    """Verify 0-ULP bit-exact `TILE32` round-trip & decoded `q` parity against source FITQ 2.0 shards."""
    checked = 0
    with q4rm_path.open("rb") as f:
        hdr = f.read(Q4_HEADER_BYTES)
        n_layers, _, _, _, n_experts, _ = struct.unpack_from("<6I", hdr, 32)
        segs = struct.unpack_from("<16Q", hdr, 192)
        tdir_off, tcnt, edir_off = segs[0], segs[1], segs[2]

        # 1. Verify dense / lm_head FTQ2 blobs and embed_tokens int8row bit-exact when standalone dense_inv is known
        if dense_inv is not None and tcnt > 0:
            f.seek(tdir_off)
            traw = f.read(tcnt * 128)
            entries_map = dense_inv["entries"]
            for ti in range(tcnt):
                td = struct.unpack_from(_TDESC_FMT, traw, ti * 128)
                t_fo = td[0]
                t_tid, t_lid, t_qt, t_lm = td[22], td[23], td[24], td[26]
                ent = entries_map.get((t_lid, t_tid))
                if ent is None or ent["source"] != "fitq2":
                    continue
                tname = ent["tensor_name"]
                rec = reader.tensors[tname]
                if t_lm == Q4_LAYOUT_HVX_FITQ2_32 and rec["kind"] in ("packed", "plain8"):
                    rslice = (
                        _resolve_index_qk_slice(int(rec["shape"][0]), ent["slice_tag"])
                        if ent.get("slice_tag") is not None else None
                    )
                    _verify_one_ftq2_blob_bitexact(f, t_fo, reader, tname, row_slice=rslice)
                    checked += 1
                elif t_tid == Q4_TID_TOKEN_EMBD and rec["kind"] == "int8row" and t_qt == Q4_QT_HVX_Q8_G64:
                    p0_off, p1_off = td[6], td[7]
                    p0_sz, p1_sz = td[12], td[13]
                    src_u8 = reader.read_part_numpy(tname, "u8")
                    src_sc = reader.read_part_numpy(tname, "scale").astype("<f2", copy=False)
                    f.seek(t_fo + p0_off)
                    got_i8 = np.frombuffer(f.read(p0_sz), dtype=np.uint8).reshape(src_u8.shape)
                    f.seek(t_fo + p1_off)
                    got_sc = np.frombuffer(f.read(p1_sz), dtype="<f2").reshape(src_sc.shape)
                    if not np.array_equal(got_i8, src_u8 ^ np.uint8(0x80)):
                        raise Fitq2FormatError(f"Bit-exact embed_tokens int8row u8 mismatch on {tname}")
                    if not np.array_equal(got_sc.view("<u2"), src_sc.view("<u2")):
                        raise Fitq2FormatError(f"Bit-exact embed_tokens int8row scale mismatch on {tname}")
                    checked += 1

        # 2. Verify every routed expert matrix bit-exact
        f.seek(edir_off)
        eraw = f.read(n_layers * n_experts * 128)
        for li, lid in enumerate(exp_inv["layer_ids"]):
            for eid in range(n_experts):
                ed = exp_inv["layers"][lid][eid]
                et = struct.unpack_from(_EDESC_FMT, eraw, (li * n_experts + eid) * 128)
                fo = et[0]
                sub_specs = (
                    (et[3], ed["gate_up"], 0) if "gate_up" in ed else (et[3], ed["gate"], None),
                    (et[5], ed["gate_up"], 1) if "gate_up" in ed else (et[5], ed["up"], None),
                    (et[7], ed["down"], None),
                )
                for m_off, tname, half in sub_specs:
                    _verify_one_ftq2_blob_bitexact(f, fo + m_off, reader, tname, half=half)
                    checked += 1
    return checked


CORE_PACK_REQUIRED_ROLES: Tuple[Tuple[str, str], ...] = (
    ("trunk_q4rm", "llm_trunk"),
    ("engram_q4e2", "engram_table"),
    ("vision_q4v", "vision_vit"),
    ("ocr_q4ocr", "arabic_ocr"),
    ("drafter_q4d", "speculative_drafter"),
    ("tokenizer_q4t", "tokenizer"),
    ("lm_head_overlay_q4sc", "lm_head_overlay"),
    ("reflex_q4rf", "reflex"),
)


def _sha256_file_stream(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def emit_v7_core_pack_manifest(
    out_path: Optional[Path],
    *,
    trunk_q4rm: Optional[Path] = None,
    engram_q4e2: Optional[Path] = None,
    vision_q4v: Optional[Path] = None,
    ocr_q4ocr: Optional[Path] = None,
    drafter_q4d: Optional[Path] = None,
    tokenizer_q4t: Optional[Path] = None,
    lm_head_overlay_q4sc: Optional[Path] = None,
    reflex_q4rf: Optional[Path] = None,
    vocab_q4vp: Optional[Path] = None,
    expert_perm_q4ep: Optional[Path] = None,
    hf_repo: str = "MidhatN/Qwen4-35B-A3B-HexagonV81",
    hf_revision: str = "main",
    remote_prefix: str = "",
    version: str = "v7.0-fitq2",
    fitq2_weights_sha256: Optional[str] = None,
    max_q4rm_bytes: int = V7_MAX_Q4RM_BYTES,
    strict: bool = False,
) -> Dict[str, Any]:
    """Emit `harmony_v7_core_pack.json` with full `HarmonyPackCatalog.kt` (`harmony-android#147`) parity.

    Hashes real artifact files and any sibling `.json` companion metadata files on disk (zero fabricated
    hashes/sizes), enforces the hard `<= 12,168,454,144 B` `.q4rm` trunk cap, records ALL 8 mandatory
    Core AI roles (`llm_trunk`, `engram_table`, `vision_vit`, `arabic_ocr`, `speculative_drafter`,
    `tokenizer`, `lm_head_overlay`, `reflex`) plus optional V7 sidecars (`.q4vp`, `.q4ep`), avoids
    JSON `null` strings (`""` instead of `null`), and defaults `remote_prefix=""` (flat HF repo root).
    """
    specs: List[Tuple[str, str, bool, Optional[Path], str]] = [
        ("trunk_q4rm", "llm_trunk", True, trunk_q4rm, "Harmony V7 FITQ 2.0 quantized LLM trunk (.q4rm)"),
        ("engram_q4e2", "engram_table", True, engram_q4e2, "Layer-1 PLE / Engram 4 KiB super-page table (.q4e2)"),
        ("vision_q4v", "vision_vit", True, vision_q4v, "Multimodal Vision ViT encoder (.q4v)"),
        ("ocr_q4ocr", "arabic_ocr", True, ocr_q4ocr, "Arabic & English OCR model (.q4ocr)"),
        ("drafter_q4d", "speculative_drafter", True, drafter_q4d, "Bilingual DFlash2 speculative drafter (.q4d)"),
        ("tokenizer_q4t", "tokenizer", True, tokenizer_q4t, "Qwen4 BPE tokenizer container (.q4t)"),
        ("lm_head_overlay_q4sc", "lm_head_overlay", True, lm_head_overlay_q4sc, "Hot lm_head overlay sidecar (.q4sc)"),
        ("reflex_q4rf", "reflex", True, reflex_q4rf, "Reflex intent/safety classifier (.q4rf)"),
        ("vocab_perm_q4vp", "frspec_vocab", False, vocab_q4vp, "Stratified 64K FR-Spec vocab permutation pinning 8,829 Arabic+Bidi tokens (.q4vp)"),
        ("expert_perm_q4ep", "expert_perm", False, expert_perm_q4ep, "2 MiB SMMU/TLB PMI expert permutation table (.q4ep)"),
    ]

    artifacts: List[Dict[str, Any]] = []
    missing_required: List[str] = []
    total_bytes = 0
    prefix_clean = remote_prefix.strip("/")

    for aid, role, required, path, desc in specs:
        if path is None or not path.is_file():
            if required:
                missing_required.append(role)
            continue
        fbytes = path.stat().st_size
        if role == "llm_trunk" and fbytes > max_q4rm_bytes:
            raise Fitq2FormatError(
                f"Core pack trunk .q4rm ({fbytes:,} B) exceeds hard 16 GB RAM cap ({max_q4rm_bytes:,} B)!"
            )
        fsha = _sha256_file_stream(path)
        rel_remote = f"{prefix_clean}/{path.name}" if prefix_clean else path.name

        # Auto-discover optional sibling `<filename>.json` companion (e.g. .q4ocr.json / .q4t.json)
        comp_path = path.parent / f"{path.name}.json"
        if comp_path.is_file():
            comp_name = comp_path.name
            comp_bytes = comp_path.stat().st_size
            comp_sha = _sha256_file_stream(comp_path)
            total_bytes += comp_bytes
        else:
            comp_name = ""
            comp_bytes = 0
            comp_sha = ""

        artifacts.append({
            "id": aid,
            "role": role,
            "required": required,
            "filename": path.name,
            "bytes": fbytes,
            "sha256": fsha,
            "relative_path": rel_remote,
            "companion_filename": comp_name,
            "companion_size_bytes": comp_bytes,
            "companion_sha256": comp_sha,
            "description": desc,
        })
        total_bytes += fbytes

    if strict and missing_required:
        raise Fitq2FormatError(
            f"Strict core pack manifest emission failed; missing required Core AI role(s): {missing_required}"
        )

    resolved_w_sha = str(fitq2_weights_sha256 or "")
    if not resolved_w_sha and trunk_q4rm is not None and trunk_q4rm.is_file():
        try:
            with trunk_q4rm.open("rb") as ft:
                hdr_b = ft.read(880)
            if len(hdr_b) == 880 and struct.unpack_from("<I", hdr_b, 0)[0] == Q4_MAGIC_RM:
                raw_sha = hdr_b[848:880]
                if any(raw_sha):
                    resolved_w_sha = raw_sha.hex()
        except Exception:
            pass

    manifest: Dict[str, Any] = {
        "schema": "harmony_core_pack_manifest_v1",
        "pack_id": "core_ai_v7",
        "pack_tier": "mandatory_core",
        "display_name": "Core AI (Harmony V7)",
        "version": version,
        "fitq_version": "2.0.0",
        "hf_repo": hf_repo,
        "hf_revision": hf_revision,
        "max_trunk_q4rm_bytes": max_q4rm_bytes,
        "total_bytes": total_bytes,
        "fitq2_weights_sha256": resolved_w_sha,
        "artifacts": artifacts,
        "missing_required_roles": missing_required,
        "ready_for_1click_download": len(missing_required) == 0,
    }

    if out_path is not None:
        _check_not_immutable(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, out_path)
    return manifest


# =============================================================================
# 6. Built-In Self-Test & CLI
# =============================================================================

def _build_synthetic_full_trunk_qwen4_exp_records(
    *,
    n_layers: int = 2,
    n_experts: int = 4,
    hidden: int = 64,
    inter: int = 32,
    vocab: int = 128,
    codes_cycle: Sequence[str] = ("fq1p5", "fq3", "fq4", "fq1p5"),
    canonical_qwen4_exp_names: bool = True,
    seed: int = 20261225,
) -> List[Dict[str, Any]]:
    """Build a complete synthetic Qwen4 `qwen4_exp` FITQ 2.0 checkpoint (GDN + QSA + PLE + HC + LM + Embd + Experts)."""
    rng = np.random.default_rng(seed)
    recs: List[Dict[str, Any]] = []

    def _add_exact(name: str, layer: int, role: str, arr: np.ndarray, dt: str = "F32") -> None:
        if dt == "BF16":
            raw = _f32_to_bf16_u16(arr.astype(np.float32)).tobytes()
        elif dt == "F16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        else:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        recs.append({
            "name": name,
            "record": {"kind": "exact", "layer": layer, "role": role, "shape": list(arr.shape), "dtype": dt},
            "part_blobs": {"data": (name, dt, tuple(arr.shape), raw)},
        })

    def _add_packed(name: str, layer: int, role: str, n_r: int, k_c: int, cname: str, sin_k: Optional[str], r_in: int = 32, r_out: int = 1) -> None:
        spec = FQ2_CODES[cname]
        st = rng.integers(0, 1 << 32, size=(k_c // 16, n_r // 16, spec.W), dtype=np.uint64).astype("<u4")
        sr = np.linspace(0.02, 0.12, n_r, dtype="<f4")
        pblobs = {
            "streams": (f"{name}.streams", "U32", st.shape, st.tobytes()),
            "s_row": (f"{name}.s_row", "F32", sr.shape, sr.tobytes()),
        }
        if r_out > 1:
            osig = rng.integers(0, 1 << 32, size=(n_r // 32,), dtype=np.uint64).astype("<u4")
            pblobs["out_signs"] = (f"{name}.out_signs", "U32", osig.shape, osig.tobytes())
        recs.append({
            "name": name,
            "record": {
                "kind": "packed", "layer": layer, "role": role, "shape": [n_r, k_c],
                "code": cname, "effort": "1x", "rot_in": r_in, "rot_out": r_out,
                "sign_in": sin_k, "tile_order": "input_major", "unit": spec.default_unit_f32,
            },
            "part_blobs": pblobs,
        })

    # Global tensors: embed_tokens (int8row), lm_head (packed fq4), output hyper_connection_mixer
    emb_u8 = rng.integers(0, 256, size=(vocab, hidden), dtype=np.uint8)
    emb_sc = np.linspace(0.03, 0.11, vocab, dtype="<f2")
    recs.append({
        "name": "model.language_model.embed_tokens.weight",
        "record": {"kind": "int8row", "layer": -1, "role": "embedding", "shape": [vocab, hidden]},
        "part_blobs": {
            "u8": ("model.language_model.embed_tokens.weight.q", "U8", emb_u8.shape, emb_u8.tobytes()),
            "scale": ("model.language_model.embed_tokens.weight.scales", "F16", emb_sc.shape, emb_sc.tobytes()),
        },
    })
    _add_packed("lm_head.weight", -1, "lm_head", vocab, hidden, "fq4", None, r_in=1, r_out=1)
    _add_exact("model.language_model.hyper_connection_mixer.hc_norm.weight", -1, "norms", np.zeros((hidden,), dtype=np.float32))
    _add_packed("model.language_model.hyper_connection_mixer.input_mix_weight_down", -1, "core", 16, hidden, "fq4", None, r_in=1)
    _add_packed("model.language_model.hyper_connection_mixer.input_mix_weight_up", -1, "core", 16, 16, "fq4", None, r_in=1)

    for lid in range(n_layers):
        sig_in_mlp = rng.integers(0, 1 << 32, size=(hidden // 32,), dtype=np.uint64).astype("<u4")
        recs.append({
            "name": f"L{lid}.in.mlp",
            "record": {"kind": "signs", "layer": lid, "role": "signs", "shape": [hidden], "block": 32, "n": hidden},
            "part_blobs": {"bits": (f"L{lid}.in.mlp.signs", "U32", sig_in_mlp.shape, sig_in_mlp.tobytes())},
        })
        # Hyper-connection attn + mlp (canonical Qwen4 HF / fitq qwen4_exp names!)
        for hc_sub in ("attn_hyper_connection", "mlp_hyper_connection"):
            _add_exact(f"model.language_model.layers.{lid}.{hc_sub}.hc_norm.weight", lid, "norms", np.zeros((hidden,), dtype=np.float32))
            _add_packed(f"model.language_model.layers.{lid}.{hc_sub}.input_mix_weight_down", lid, "core", 16, hidden, "fq4", None, r_in=1)
            _add_exact(f"model.language_model.layers.{lid}.{hc_sub}.block_inject_weight", lid, "core", rng.standard_normal((4, hidden)).astype(np.float32) * 0.1, dt="BF16")
            _add_packed(f"model.language_model.layers.{lid}.{hc_sub}.input_mix_weight_up", lid, "core", 32, 16, "fq4", None, r_in=1)

        # Alternate GDN (even layer) and QSA (odd layer) so both mixers are verified!
        if lid % 2 == 0:
            _add_packed(f"model.language_model.layers.{lid}.linear_attn.in_proj_qkv.weight", lid, "core", 64, hidden, "fq4", None, r_in=1)
            _add_packed(f"model.language_model.layers.{lid}.linear_attn.in_proj_z.weight", lid, "core", 32, hidden, "fq4", None, r_in=1)
            _add_exact(f"model.language_model.layers.{lid}.linear_attn.in_proj_b.weight", lid, "core", rng.standard_normal((16, hidden)).astype(np.float32) * 0.1, dt="BF16")
            _add_exact(f"model.language_model.layers.{lid}.linear_attn.in_proj_a.weight", lid, "core", rng.standard_normal((16, hidden)).astype(np.float32) * 0.1, dt="BF16")
            _add_exact(f"model.language_model.layers.{lid}.linear_attn.A_log", lid, "norms", np.full((16,), -1.5, dtype=np.float32))
            _add_exact(f"model.language_model.layers.{lid}.linear_attn.dt_bias", lid, "norms", np.full((16,), 0.25, dtype=np.float32))
            _add_exact(f"model.language_model.layers.{lid}.linear_attn.conv1d.weight", lid, "norms", rng.standard_normal((64, 1, 4)).astype(np.float32) * 0.1)
            _add_exact(f"model.language_model.layers.{lid}.linear_attn.norm.weight", lid, "norms", np.ones((16,), dtype=np.float32))
            _add_packed(f"model.language_model.layers.{lid}.linear_attn.out_proj.weight", lid, "core", hidden, 32, "fq5", None, r_in=1)
        else:
            _add_packed(f"model.language_model.layers.{lid}.self_attn.q_proj.weight", lid, "core", 64, hidden, "fq4", None, r_in=1)
            _add_packed(f"model.language_model.layers.{lid}.self_attn.k_proj.weight", lid, "core", 32, hidden, "fq4", None, r_in=1)
            _add_packed(f"model.language_model.layers.{lid}.self_attn.v_proj.weight", lid, "core", 32, hidden, "fq4", None, r_in=1)
            _add_exact(f"model.language_model.layers.{lid}.self_attn.q_norm.weight", lid, "norms", np.zeros((32,), dtype=np.float32))
            _add_exact(f"model.language_model.layers.{lid}.self_attn.k_norm.weight", lid, "norms", np.zeros((32,), dtype=np.float32))
            _add_packed(f"model.language_model.layers.{lid}.self_attn.o_proj.weight", lid, "core", hidden, 64, "fq6", None, r_in=1)
            # Fused index_qk_proj (5:1 split = 640 -> 512 + 128, scaled 80 -> 64 + 16 here!)
            _add_packed(f"model.language_model.layers.{lid}.self_attn.indexer.index_qk_proj.weight", lid, "core", 80, hidden, "fq4", None, r_in=1)
            _add_exact(f"model.language_model.layers.{lid}.self_attn.indexer.q_layernorm.weight", lid, "norms", np.zeros((16,), dtype=np.float32))
            _add_exact(f"model.language_model.layers.{lid}.self_attn.indexer.k_layernorm.weight", lid, "norms", np.zeros((16,), dtype=np.float32))

        if lid == 1:
            _add_packed("model.language_model.layers.1.ple.key_proj.weight", 1, "core", hidden, 32, "fq4", None, r_in=1)
            _add_packed("model.language_model.layers.1.ple.value_proj.weight", 1, "core", hidden, 32, "fq4", None, r_in=1)
            _add_exact("model.language_model.layers.1.ple.norm_key.weight", 1, "norms", np.zeros((hidden,), dtype=np.float32))
            _add_exact("model.language_model.layers.1.ple.norm_query.weight", 1, "norms", np.zeros((hidden,), dtype=np.float32))
            _add_exact("model.language_model.layers.1.ple.conv1d.weight", 1, "norms", rng.standard_normal((hidden, 1, 4)).astype(np.float32) * 0.1)
            _add_exact("model.language_model.layers.1.ple.norm_conv.weight", 1, "norms", np.zeros((hidden,), dtype=np.float32))

        # Router + Shared expert (gate_proj uses rot_in=32 to exercise non-trivial td.fwht_block_size!)
        _add_exact(f"model.language_model.layers.{lid}.mlp.gate.weight", lid, "router", rng.standard_normal((n_experts, hidden)).astype(np.float32) * 0.1)
        _add_exact(f"model.language_model.layers.{lid}.mlp.shared_expert_gate.weight", lid, "router", rng.standard_normal((1, hidden)).astype(np.float32) * 0.1)
        _add_packed(f"model.language_model.layers.{lid}.mlp.shared_expert.gate_proj.weight", lid, "core", inter, hidden, "fq4", f"L{lid}.in.mlp", r_in=32)
        _add_packed(f"model.language_model.layers.{lid}.mlp.shared_expert.up_proj.weight", lid, "core", inter, hidden, "fq4", None, r_in=1)
        _add_packed(f"model.language_model.layers.{lid}.mlp.shared_expert.down_proj.weight", lid, "core", hidden, inter, "fq4", None, r_in=1)

        # Routed experts using canonical FITQ 2.0 `qwen4_exp` `.gate_up` + `.down` (or legacy names)
        for e in range(n_experts):
            cname = codes_cycle[e % len(codes_cycle)]
            sig_dn = rng.integers(0, 1 << 32, size=(inter // 32,), dtype=np.uint64).astype("<u4")
            recs.append({
                "name": f"L{lid}.in.e{e}.dn",
                "record": {"kind": "signs", "layer": lid, "role": "signs", "shape": [inter], "block": 32, "n": inter},
                "part_blobs": {"bits": (f"L{lid}.in.e{e}.dn.signs", "U32", sig_dn.shape, sig_dn.tobytes())},
            })
            if canonical_qwen4_exp_names:
                _add_packed(f"model.language_model.layers.{lid}.mlp.experts.{e}.gate_up", lid, "experts", 2 * inter, hidden, cname, f"L{lid}.in.mlp", r_in=32, r_out=1)
                _add_packed(f"model.language_model.layers.{lid}.mlp.experts.{e}.down", lid, "experts", hidden, inter, cname, f"L{lid}.in.e{e}.dn", r_in=32, r_out=32)
            else:
                _add_packed(f"model.language_model.layers.{lid}.mlp.experts.{e}.gate_proj.weight", lid, "experts", inter, hidden, cname, f"L{lid}.in.mlp", r_in=32, r_out=1)
                _add_packed(f"model.language_model.layers.{lid}.mlp.experts.{e}.up_proj.weight", lid, "experts", inter, hidden, cname, f"L{lid}.in.mlp", r_in=32, r_out=1)
                _add_packed(f"model.language_model.layers.{lid}.mlp.experts.{e}.down_proj.weight", lid, "experts", hidden, inter, cname, f"L{lid}.in.e{e}.dn", r_in=32, r_out=32)

    return recs


def run_self_test() -> Dict[str, Any]:
    """Run normative FORMAT.md §1.2 vector + full-trunk canonical `qwen4_exp` multi-shard -> `.q4rm` round-trip."""
    vec_res = verify_normative_weights_sha256_vector()
    with tempfile.TemporaryDirectory(prefix="fitq2_pack_st_") as td:
        tdp = Path(td)
        ckpt_dir = tdp / "fitq2_full_trunk_ckpt"
        out_q4rm = tdp / "v7_fitq2_full_trunk_test.q4rm"
        recs = _build_synthetic_full_trunk_qwen4_exp_records(
            n_layers=2, n_experts=4, hidden=64, inter=32, vocab=128,
            codes_cycle=("fq1p5", "fq3", "fq4", "fq1p5"),
            canonical_qwen4_exp_names=True,
        )
        write_fitq2_checkpoint(ckpt_dir, recs, max_shard_bytes=4096)
        dry_rep = pack_fitq2_to_q4rm(
            ckpt_dir, None, max_expert_codes=3, ban_codes=("fq2p5",), dry_run=True
        )
        pack_rep = pack_fitq2_to_q4rm(
            ckpt_dir, out_q4rm, max_expert_codes=3, ban_codes=("fq2p5",), verify_bitexact=True
        )
        assert dry_rep["passed"] and pack_rep["passed"]
        assert pack_rep["complete_trunk"]
        assert pack_rep["dense_tensors_packed"] > 0 and pack_rep["has_lm_head"] and pack_rep["has_embed_tokens"]
        assert pack_rep["bitexact_matrices_checked"] > 2 * 4 * 3  # experts + dense FTQ2 + lm_head + embed_tokens

    return {
        "passed": True,
        "normative_weights_sha256": vec_res["weights_sha256"],
        "expected_normative_weights_sha256": NORMATIVE_WEIGHTS_SHA256_V2,
        "complete_trunk": pack_rep["complete_trunk"],
        "dense_tensors_packed": pack_rep["dense_tensors_packed"],
        "bitexact_matrices_checked": pack_rep["bitexact_matrices_checked"],
        "code_hist": pack_rep["code_hist"],
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Harmony V7 FITQ 2.0 sharded safetensors -> .q4rm packer & verifier (zero PyTorch)."
    )
    ap.add_argument("--fitq2-dir", type=Path, default=None, help="Input FITQ 2.0 sharded safetensors checkpoint directory")
    ap.add_argument("--source-model-dir", type=Path, default=None, help="Optional source BF16/config dir for omitted exact tensors (embed_tokens/lm_head/config.json)")
    ap.add_argument("--base", type=Path, default=None, help="Optional base .q4rm to splice trunk experts into (omit for full-trunk standalone mode)")
    ap.add_argument("--out", type=Path, default=None, help="Output V7 .q4rm file path")
    ap.add_argument("--verify-only", type=Path, default=None, help="Verify a FITQ 2.0 checkpoint dir OR packed V7 .q4rm file and exit")
    ap.add_argument("--dry-run", action="store_true", help="Verify FITQ 2.0 checkpoint and project exact .q4rm size without writing")
    ap.add_argument("--verify-bitexact", action="store_true", help="Verify 0-ULP TILE32 round-trip & decoded weights after packing")
    ap.add_argument("--require-complete-trunk", action="store_true", help="When used with --verify-only on .q4rm, fail closed if any dense/PLE/lm_head/embed tensor is missing")
    ap.add_argument("--allow-experts-only", action="store_true", help="Diagnostic only: allow standalone packing without full dense backbone/lm_head/embed_tokens")
    ap.add_argument("--allow-unsafe-base-splice", action="store_true", help="Diagnostic only: bypass --base mismatch / healed-checkpoint splice refusal")
    ap.add_argument("--parent-model", type=str, default=None, help="Parent HF model ID/name for provenance and base-splice mismatch verification")
    ap.add_argument("--max-expert-codes", type=int, default=3, help="Max distinct routed-expert codes per MoE layer (default 3; 0=unlimited)")
    ap.add_argument("--ban-codes", type=str, default="", help="Comma-separated FITQ 2.0 codes to reject fail-closed (e.g. fq2p5)")
    ap.add_argument("--max-q4rm-bytes", type=int, default=V7_MAX_Q4RM_BYTES, help=f"Hard .q4rm byte ceiling (default {V7_MAX_Q4RM_BYTES})")
    ap.add_argument("--profile-label", type=str, default="Q4-RM11-FITQ2-V7", help="Quant profile string in .q4rm header")
    ap.add_argument("--pin-budget-gib", type=float, default=8.0, help="Hot expert pin hint budget in GiB (base-splice mode)")
    ap.add_argument("--tile-inmajor", action="store_true", help="Store TILE32 as [kt][r_bands][W][32] instead of default [r_bands][kt][W][32]")
    ap.add_argument("--no-crc", action="store_true", help="Skip per-expert CRC32 computation")
    ap.add_argument("--allow-partial", action="store_true", help="Allow partial FITQ 2.0 checkpoints (default: refuse)")
    ap.add_argument("--self-test", action="store_true", help="Run normative weights_sha256 vector & synthetic full-trunk qwen4_exp multi-shard pack self-test")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional path to write JSON report")
    ap.add_argument("--emit-core-pack-manifest", type=Path, default=None, help="Emit harmony_v7_core_pack.json for Harmony Android 1-click Core AI pack")
    ap.add_argument("--trunk-q4rm", type=Path, default=None, help="Core pack trunk .q4rm path (defaults to --out when packing)")
    ap.add_argument("--engram-q4e2", type=Path, default=None, help="Core pack Engram .q4e2 path")
    ap.add_argument("--vision-q4v", type=Path, default=None, help="Core pack Vision ViT .q4v path")
    ap.add_argument("--ocr-q4ocr", type=Path, default=None, help="Core pack Arabic OCR .q4ocr path")
    ap.add_argument("--drafter-q4d", type=Path, default=None, help="Core pack DFlash2 drafter .q4d path")
    ap.add_argument("--tokenizer-q4t", type=Path, default=None, help="Core pack tokenizer .q4t path")
    ap.add_argument("--lm-head-overlay-q4sc", type=Path, default=None, help="Core pack lm_head overlay .q4sc path")
    ap.add_argument("--reflex-q4rf", type=Path, default=None, help="Core pack Reflex classifier .q4rf path")
    ap.add_argument("--vocab-q4vp", type=Path, default=None, help="Optional FR-Spec 64K vocab .q4vp path")
    ap.add_argument("--expert-perm-q4ep", type=Path, default=None, help="Optional PMI expert perm .q4ep path")
    ap.add_argument("--hf-repo", type=str, default="MidhatN/Qwen4-35B-A3B-HexagonV81", help="Target Hugging Face repo for core pack manifest")
    ap.add_argument("--hf-revision", type=str, default="main", help="Target Hugging Face revision for core pack manifest")
    ap.add_argument("--remote-prefix", type=str, default="", help="Optional HF repo subdirectory prefix (default empty = repo root)")
    ap.add_argument("--strict-core-pack", action="store_true", help="Fail closed if any of the 8 mandatory Core AI roles is missing")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.emit_core_pack_manifest is not None and args.fitq2_dir is None:
        m = emit_v7_core_pack_manifest(
            args.emit_core_pack_manifest,
            trunk_q4rm=args.trunk_q4rm or args.out,
            engram_q4e2=args.engram_q4e2,
            vision_q4v=args.vision_q4v,
            ocr_q4ocr=args.ocr_q4ocr,
            drafter_q4d=args.drafter_q4d,
            tokenizer_q4t=args.tokenizer_q4t,
            lm_head_overlay_q4sc=args.lm_head_overlay_q4sc,
            reflex_q4rf=args.reflex_q4rf,
            vocab_q4vp=args.vocab_q4vp,
            expert_perm_q4ep=args.expert_perm_q4ep,
            hf_repo=args.hf_repo,
            hf_revision=args.hf_revision,
            remote_prefix=args.remote_prefix,
            max_q4rm_bytes=args.max_q4rm_bytes,
            strict=args.strict_core_pack,
        )
        print(json.dumps(m, indent=2, sort_keys=True))
        return 0 if (m["ready_for_1click_download"] or not args.strict_core_pack) else 1

    banned_codes = _parse_code_csv(args.ban_codes)
    if args.verify_only is not None:
        vp = args.verify_only
        if vp.is_dir() or vp.name == "fitq_manifest.json":
            reader = Fitq2CheckpointReader(vp, allow_partial=args.allow_partial, verify_all_tensors=True)
            exp_inv = discover_fitq2_experts(
                reader, max_expert_codes=args.max_expert_codes, ban_codes=banned_codes
            )
            proj = project_expert_bytes(reader, exp_inv)
            res = {
                "target": "fitq2_checkpoint",
                "passed": True,
                "summary": reader.summary,
                "max_expert_codes_cap": args.max_expert_codes,
                "ban_codes": list(banned_codes),
                "per_layer_codes": exp_inv["per_layer_codes"],
                "code_hist": exp_inv["code_hist"],
                "projected_expert_bytes": proj["total_expert_bytes"],
                "avg_expert_bpw": proj["avg_expert_bpw"],
            }
        else:
            res = verify_fitq2_q4rm(
                vp,
                max_q4rm_bytes=args.max_q4rm_bytes,
                max_expert_codes=args.max_expert_codes,
                ban_codes=banned_codes,
                sample_crc=not args.no_crc,
                require_complete_trunk=args.require_complete_trunk,
            )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res.get("passed", False) else 1

    if args.fitq2_dir is None:
        build_parser().print_help()
        return 2

    res = pack_fitq2_to_q4rm(
        args.fitq2_dir,
        args.out,
        base_q4rm=args.base,
        source_model_dir=args.source_model_dir,
        max_expert_codes=args.max_expert_codes,
        ban_codes=banned_codes,
        max_q4rm_bytes=args.max_q4rm_bytes,
        profile_label=args.profile_label,
        pin_budget_gib=args.pin_budget_gib,
        compute_crc=not args.no_crc,
        tile_inmajor=args.tile_inmajor,
        dry_run=args.dry_run,
        verify_bitexact=args.verify_bitexact,
        allow_partial=args.allow_partial,
        allow_experts_only=args.allow_experts_only,
        allow_unsafe_base_splice=args.allow_unsafe_base_splice,
        parent_model=args.parent_model,
    )
    if args.emit_core_pack_manifest is not None and not args.dry_run:
        res["core_pack_manifest"] = emit_v7_core_pack_manifest(
            args.emit_core_pack_manifest,
            trunk_q4rm=args.trunk_q4rm or args.out,
            engram_q4e2=args.engram_q4e2,
            vision_q4v=args.vision_q4v,
            ocr_q4ocr=args.ocr_q4ocr,
            drafter_q4d=args.drafter_q4d,
            tokenizer_q4t=args.tokenizer_q4t,
            lm_head_overlay_q4sc=args.lm_head_overlay_q4sc,
            reflex_q4rf=args.reflex_q4rf,
            vocab_q4vp=args.vocab_q4vp,
            expert_perm_q4ep=args.expert_perm_q4ep,
            hf_repo=args.hf_repo,
            hf_revision=args.hf_revision,
            remote_prefix=args.remote_prefix,
            fitq2_weights_sha256=res.get("fitq2_weights_sha256"),
            max_q4rm_bytes=args.max_q4rm_bytes,
            strict=args.strict_core_pack,
        )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.report_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, args.report_json)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
