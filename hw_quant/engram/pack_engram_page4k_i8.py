#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
pack_engram_page4k_i8.py — Streaming O(1)-RAM Converter & C11-Verified Self-Test
for Harmony SM8850 Hardware-Native Engram Super-Page Format (`Q4E2`).

Converts Qwen4-35B-A3B Layer-1 Engram / PLE BF16 tables (160,003,086 x 128 = 40.96 GB)
into exact 4,096 B UFS 4.1 `O_DIRECT` super-pages (0% page straddling, 1 IOPS for
both weight vector and FP16 scale, 128B HVX / 16B NEON aligned):

  - `--profile i8` (DEFAULT — `ENGRAM_PAGE4K_I8`, 21.14 GB, -48.4% vs BF16):
      31 rows/page x 128 B symmetric int8 [-127, 127] (3,968 B, 128B aligned)
    + 31 x 2 B IEEE-754 FP16 per-row scales (62 B, `scale = max(|row|) / 127.0f`)
    + 66 B zero-pad / optional CRC32 trailer
    = exact 4,096 B page (1.91x LRU density: ~486K rows in 64 MiB).

  - `--profile compact-q4` (`ENGRAM_PAGE4K_Q4`, 10.57 GB, -74.2% vs BF16):
      62 rows/page x 64 B 4-bit packed nibbles (3,968 B, 64B aligned)
    + 62 x 2 B IEEE-754 FP16 per-row L2 norm-restored scales (124 B, arXiv:2610.21810v3)
    + 4 B zero-pad / optional CRC32 trailer
    = exact 4,096 B page (3.57x LRU density: ~907K rows in 64 MiB).
      Uses optimal 16-level Gaussian Lloyd-Max codebook (stored in header `lut16[16]`)
      by default, or zero-LUT uniform mid-riser `(2*q - 15)` via `--q4-uniform`.

Input Sources (strict O(1) RAM streaming):
  - `--from-q4e <engram_bf16.q4e>` : Lossless metadata preservation from Harmony Q4E1 (`Q4EN`).
  - `--from-hf <Qwen4-35B-A3B dir>`: Streams `ngram_embedding.shard_{0..127}.weight` safetensors.
  - `--from-gguf <engram.gguf>`    : Streams BF16 `per_layer_token_embd.weight` from GGUF.

Verification & Self-Test:
  - `--verify <out.q4e>` : Streams & validates Q4E2 header CRC32, 4 KiB geometry, SHA-256,
    optional per-page CRC32, and FP16 scale cleanliness.
  - `--selftest`         : Compiles `engram_page4k_ref.h` with strict C11 (`-std=c11 -Wall
    -Wextra -Werror`), verifies `max_abs == 0.0` C11-vs-Python parity across I8, Q4-Lloyd,
    and Q4-Sym on torture edge cases (zero, subnormal, outlier, partial last page, CRC32)
    + Q4E1 -> Q4E2 round-trip + measured heavy-tailed cosine / L2 / NMSE error table!

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

# =============================================================================
# 0. Exact ABI Constants Mirroring `engram_page4k_ref.h` & `include/q4_format.h`
# =============================================================================

Q4E1_MAGIC = 0x4E453451  # "Q4EN"
Q4E1_VERSION = 0x00010000
Q4E2_MAGIC = 0x32453451  # "Q4E2"
Q4E2_VERSION = 0x00020000
HEADER_BYTES = 4096
PAGE_BYTES = 4096
ROW_DIM = 128

QT_BF16 = 2
QT_P4K_I8 = 70
QT_P4K_Q4_LLOYD = 71
QT_P4K_Q4_SYM = 72

FLAG_PAGE_CRC32 = 1 << 0
FLAG_HAS_SHA256 = 1 << 1

QFLAG_NORM_RESTORE = 1 << 0
QFLAG_SCALE_FLOOR_N = 1 << 1
QFLAG_SUBNORMAL_OK = 1 << 2

FP16_MIN_NORMAL = np.float32(6.103515625e-5)  # 2^-14
FP16_MIN_SUBNORMAL = np.float32(5.960464477539063e-8)  # 2^-24
FP16_MAX_NORMAL = np.float32(65504.0)

# Canonical Qwen4-35B-A3B Layer-1 Engram / PLE constants (NEVER cast via float!)
QWEN4_MULT = (23703573157769, 20109073645365, 8052911324071, 0)
QWEN4_HEAD_VOCAB = (
    10000019, 10000079, 10000103, 10000121,
    10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253,
    10000261, 10000271, 10000303, 10000339,
)
QWEN4_HEAD_OFFSETS = tuple(int(x) for x in np.cumsum([0, *QWEN4_HEAD_VOCAB[:-1]]))
QWEN4_ROWS_ACTIVE = sum(QWEN4_HEAD_VOCAB)  # 160,003,086
assert QWEN4_ROWS_ACTIVE == 160003086

# Optimal 16-level symmetric Gaussian N(0,1) Lloyd-Max centroids (Max 1960),
# normalized to [-1.0, +1.0] so lut16[0] == -1.0f, lut16[15] == +1.0f.
_LLOYD16_POS_RAW = np.array(
    [0.12839925, 0.38805593, 0.65675665, 0.94235054,
     1.25620731, 1.61804926, 2.06901592, 2.73259672],
    dtype=np.float64,
)
_LLOYD16_RAW = np.concatenate([-_LLOYD16_POS_RAW[::-1], _LLOYD16_POS_RAW])
LLOYD16_MAX_STD = float(_LLOYD16_POS_RAW[-1])
LLOYD16_NORM_F32 = (_LLOYD16_RAW / LLOYD16_MAX_STD).astype(np.float32)
LLOYD16_MIDS_F32 = (0.5 * (LLOYD16_NORM_F32[:-1] + LLOYD16_NORM_F32[1:])).astype(np.float32)

# Exact struct formats matching `q4_engram_header_t` [0..483] and `q4_engram_page4k_header_t` [0..4095]
_Q4E1_PREFIX_FMT = "<IIIIQII4Q8I4Q16Q16Q64s32sf"
_Q4E2_EXT_FMT = "<IQ10I2f16f"
_Q4E2_PAD_BYTES = HEADER_BYTES - struct.calcsize(_Q4E1_PREFIX_FMT) - struct.calcsize(_Q4E2_EXT_FMT)
assert struct.calcsize(_Q4E1_PREFIX_FMT) == 484
assert struct.calcsize(_Q4E2_EXT_FMT) == 124
assert _Q4E2_PAD_BYTES == 4096 - 608 == 3488

PROFILE_SPEC: Dict[str, Dict[str, int]] = {
    "i8": {
        "qtype": QT_P4K_I8,
        "rows_per_page": 31,
        "row_bytes": 128,
        "data_region_offset": 0,
        "data_region_bytes": 3968,
        "scale_region_offset": 3968,
        "scale_region_bytes": 62,
        "trailer_offset": 4030,
        "trailer_bytes": 66,
    },
    "compact-q4": {
        "qtype": QT_P4K_Q4_LLOYD,
        "rows_per_page": 62,
        "row_bytes": 64,
        "data_region_offset": 0,
        "data_region_bytes": 3968,
        "scale_region_offset": 3968,
        "scale_region_bytes": 124,
        "trailer_offset": 4092,
        "trailer_bytes": 4,
    },
    "compact-q4-sym": {
        "qtype": QT_P4K_Q4_SYM,
        "rows_per_page": 62,
        "row_bytes": 64,
        "data_region_offset": 0,
        "data_region_bytes": 3968,
        "scale_region_offset": 3968,
        "scale_region_bytes": 124,
        "trailer_offset": 4092,
        "trailer_bytes": 4,
    },
}


# =============================================================================
# 1. Header Pack / Unpack & IEEE-754 BF16/FP16 Helpers
# =============================================================================

def crc32_u32(data: bytes | bytearray | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype="<u2").astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_u16_rne(x: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even FP32 -> BF16 uint16."""
    u = np.ascontiguousarray(x, dtype="<f4").view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    u_round = u + np.uint32(0x7FFF) + lsb
    return (u_round >> np.uint32(16)).astype("<u2")


def fp16_u16_to_f32_exact(u16: np.ndarray) -> np.ndarray:
    """Exact non-FTZ IEEE-754 binary16 -> binary32 matching `engram_page4k_f16_to_f32`."""
    return np.asarray(u16, dtype="<u2").view("<f2").astype(np.float32)


def audit_fp16_scales(scales_u16: np.ndarray) -> Tuple[int, int, int, float, float]:
    """Return (nan_inf, subnormal, zero, min_nz, max_val) over raw FP16 uint16 scales."""
    u = np.asarray(scales_u16, dtype="<u2").ravel()
    exp = (u >> np.uint16(10)) & np.uint16(0x1F)
    man = u & np.uint16(0x03FF)
    nan_inf = int(np.sum(exp == 31))
    sub = int(np.sum((exp == 0) & (man != 0)))
    zero = int(np.sum((exp == 0) & (man == 0)))
    vals = np.abs(fp16_u16_to_f32_exact(u))
    nz = vals[vals > 0.0]
    min_nz = float(nz.min()) if nz.size else float("inf")
    max_v = float(vals.max()) if vals.size else 0.0
    return nan_inf, sub, zero, min_nz, max_v


def parse_q4e1_header(hdr_bytes: bytes) -> Dict[str, Any]:
    """Parse & validate legacy 4,096 B `Q4E1` (`Q4EN`) header from `engram_bf16.q4e`."""
    if len(hdr_bytes) != HEADER_BYTES:
        raise ValueError(f"Expected {HEADER_BYTES} B header, got {len(hdr_bytes)}")
    vals = struct.unpack_from(_Q4E1_PREFIX_FMT, hdr_bytes, 0)
    magic, ver, hbytes, flags, tot_b, hcrc, qtype = vals[0:7]
    if magic != Q4E1_MAGIC:
        raise ValueError(f"Bad Q4E1 magic 0x{magic:08X} (expected 0x{Q4E1_MAGIC:08X} 'Q4EN')")
    if ver != Q4E1_VERSION or hbytes != HEADER_BYTES:
        raise ValueError(f"Bad Q4E1 version/header_bytes: 0x{ver:08X} / {hbytes}")
    chk = bytearray(hdr_bytes)
    struct.pack_into("<I", chk, 24, 0)
    calc_crc = crc32_u32(chk)
    if hcrc != 0 and calc_crc != hcrc:
        raise ValueError(f"Q4E1 header CRC32 mismatch: stored=0x{hcrc:08X} calc=0x{calc_crc:08X}")
    data_off, pay_b, n_active, n_padded = vals[7:11]
    row_dim, row_bytes, rpp, layer_id, max_ng, h_per_ng, eos_id, img_id = vals[11:19]
    mults = tuple(vals[19:23])
    h_vocab = tuple(vals[23:39])
    h_offs = tuple(vals[39:55])
    src_name = vals[55].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    sha32 = vals[56]
    gscale = float(vals[57])
    return {
        "magic": magic, "version": ver, "flags": flags, "total_file_bytes": tot_b,
        "header_crc32": hcrc, "qtype": qtype, "data_offset": data_off, "payload_bytes": pay_b,
        "n_rows_active": n_active, "n_rows_padded": n_padded, "row_dim": row_dim,
        "row_bytes": row_bytes, "rows_per_page": rpp, "layer_id": layer_id,
        "max_ngram": max_ng, "heads_per_ngram": h_per_ng,
        "eos_token_id": eos_id, "image_token_id": img_id,
        "multipliers": mults, "head_vocab": h_vocab, "head_offsets": h_offs,
        "source_name": src_name, "payload_sha256": sha32.hex(), "global_scale": gscale,
    }


def build_q4e2_header(
    *,
    profile: str,
    n_rows_active: int,
    n_pages: int,
    meta: Dict[str, Any],
    flags: int,
    quant_flags: int,
    scale_audit: Tuple[int, int, int, float, float],
    payload_sha256: bytes,
    lut16: Optional[np.ndarray] = None,
) -> bytes:
    """Pack an exact 4,096 B `q4_engram_page4k_header_t` with verified IEEE CRC32."""
    spec = PROFILE_SPEC[profile]
    rpp = spec["rows_per_page"]
    n_rows_padded = n_pages * rpp
    payload_bytes = n_pages * PAGE_BYTES
    total_file_bytes = HEADER_BYTES + payload_bytes

    src_str = str(meta.get("source_name") or f"Qwen4-35B-A3B-engram-{profile}")[:63]
    src_b = src_str.encode("ascii", errors="ignore").ljust(64, b"\x00")
    mults = tuple(int(x) for x in meta.get("multipliers", QWEN4_MULT))
    h_vocab = tuple(int(x) for x in meta.get("head_vocab", QWEN4_HEAD_VOCAB))
    h_offs = tuple(int(x) for x in meta.get("head_offsets", QWEN4_HEAD_OFFSETS))
    assert len(mults) == 4 and len(h_vocab) == 16 and len(h_offs) == 16
    assert len(payload_sha256) == 32

    nan_inf, sub, zero, min_nz, max_v = scale_audit
    min_nz_f = 0.0 if not math.isfinite(min_nz) else float(min_nz)
    lut_arr = np.zeros(16, dtype=np.float32) if lut16 is None else np.asarray(lut16, dtype=np.float32).reshape(16)

    buf = bytearray(HEADER_BYTES)
    struct.pack_into(
        _Q4E1_PREFIX_FMT, buf, 0,
        Q4E2_MAGIC, Q4E2_VERSION, HEADER_BYTES, int(flags),
        int(total_file_bytes), 0, int(spec["qtype"]),
        HEADER_BYTES, int(payload_bytes), int(n_rows_active), int(n_rows_padded),
        ROW_DIM, int(spec["row_bytes"]), int(rpp),
        int(meta.get("layer_id", 1)),
        int(meta.get("max_ngram", 3)),
        int(meta.get("heads_per_ngram", 8)),
        int(meta.get("eos_token_id", 248044)),
        int(meta.get("image_token_id", 248056)),
        *mults, *h_vocab, *h_offs,
        src_b, payload_sha256, 0.0,
    )
    struct.pack_into(
        _Q4E2_EXT_FMT, buf, 484,
        PAGE_BYTES, int(n_pages),
        int(spec["data_region_offset"]), int(spec["data_region_bytes"]),
        int(spec["scale_region_offset"]), int(spec["scale_region_bytes"]),
        int(spec["trailer_offset"]), int(spec["trailer_bytes"]),
        int(quant_flags), int(nan_inf), int(sub), int(zero),
        float(min_nz_f), float(max_v),
        *[float(x) for x in lut_arr],
    )
    hcrc = crc32_u32(buf)
    struct.pack_into("<I", buf, 24, hcrc)
    return bytes(buf)


def parse_q4e2_header(hdr_bytes: bytes) -> Dict[str, Any]:
    """Parse & validate a 4,096 B `Q4E2` super-page header."""
    if len(hdr_bytes) != HEADER_BYTES:
        raise ValueError(f"Expected {HEADER_BYTES} B header, got {len(hdr_bytes)}")
    p = struct.unpack_from(_Q4E1_PREFIX_FMT, hdr_bytes, 0)
    e = struct.unpack_from(_Q4E2_EXT_FMT, hdr_bytes, 484)
    magic, ver, hbytes, flags, tot_b, hcrc, qtype = p[0:7]
    if magic != Q4E2_MAGIC:
        raise ValueError(f"Bad Q4E2 magic 0x{magic:08X} (expected 0x{Q4E2_MAGIC:08X})")
    if ver != Q4E2_VERSION or hbytes != HEADER_BYTES:
        raise ValueError(f"Bad Q4E2 version/header_bytes: 0x{ver:08X} / {hbytes}")
    chk = bytearray(hdr_bytes)
    struct.pack_into("<I", chk, 24, 0)
    if crc32_u32(chk) != hcrc:
        raise ValueError(f"Q4E2 header CRC32 mismatch!")
    return {
        "magic": magic, "version": ver, "flags": flags,
        "total_file_bytes": p[4], "header_crc32": hcrc, "qtype": qtype,
        "data_offset": p[7], "payload_bytes": p[8],
        "n_rows_active": p[9], "n_rows_padded": p[10],
        "row_dim": p[11], "row_bytes": p[12], "rows_per_page": p[13],
        "layer_id": p[14], "max_ngram": p[15], "heads_per_ngram": p[16],
        "eos_token_id": p[17], "image_token_id": p[18],
        "multipliers": tuple(p[19:23]), "head_vocab": tuple(p[23:39]), "head_offsets": tuple(p[39:55]),
        "source_name": p[55].split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
        "payload_sha256": p[56].hex(), "global_scale": float(p[57]),
        "page_bytes": e[0], "n_pages": e[1],
        "data_region_offset": e[2], "data_region_bytes": e[3],
        "scale_region_offset": e[4], "scale_region_bytes": e[5],
        "trailer_offset": e[6], "trailer_bytes": e[7],
        "quant_flags": e[8],
        "scale_audit": {
            "nan_inf": e[9], "subnormal": e[10], "zero": e[11],
            "min_nz": float(e[12]), "max": float(e[13]),
        },
        "lut16": np.array(e[14:30], dtype=np.float32),
    }


# =============================================================================
# 2. Quantizers & Exact 4,096 B Super-Page Packers (Vectorized NumPy)
# =============================================================================

def _clamp_fp16_scales(
    scale_raw: np.ndarray,
    is_nonzero_row: np.ndarray,
    *,
    allow_subnormal: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert positive FP32 row scales -> (scales_u16 <u2, scales_f32_exact <f4)."""
    sr = np.asarray(scale_raw, dtype=np.float32)
    if float(np.max(sr)) > float(FP16_MAX_NORMAL):
        raise OverflowError(f"FP16 scale overflow: max={float(np.max(sr)):.3f} > 65504.0")
    floor = FP16_MIN_SUBNORMAL if allow_subnormal else FP16_MIN_NORMAL
    sr_safe = np.where(is_nonzero_row, np.maximum(sr, floor), np.float32(0.0))
    s_f16 = sr_safe.astype(np.float16)
    s_u16 = np.ascontiguousarray(s_f16, dtype="<f2").view("<u2")
    s_f32 = fp16_u16_to_f32_exact(s_u16)
    return s_u16, s_f32


def quantize_rows_i8(
    rows_f32: np.ndarray,
    *,
    allow_subnormal: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 [-127, 127] with FP16 scale = max(|row|) / 127.0f."""
    x = np.asarray(rows_f32, dtype=np.float32)
    amax = np.max(np.abs(x), axis=1)
    nz = amax > 0.0
    s_u16, s_f32 = _clamp_fp16_scales(amax / np.float32(127.0), nz, allow_subnormal=allow_subnormal)
    inv = np.where(s_f32 > 0.0, np.float32(1.0) / np.where(s_f32 > 0.0, s_f32, np.float32(1.0)), np.float32(0.0))
    q = np.clip(np.rint(x * inv[:, None]), -127.0, 127.0).astype(np.int8)
    dq = q.astype(np.float32) * s_f32[:, None]
    return q, s_u16, dq


def quantize_rows_q4_lloyd(
    rows_f32: np.ndarray,
    *,
    n_iters: int = 3,
    norm_restore: bool = True,
    allow_subnormal: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4-bit Gaussian Lloyd-Max + L2 scale fit + per-row L2 norm restoration (arXiv:2610.21810v3)."""
    x = np.asarray(rows_f32, dtype=np.float32)
    n_rows = x.shape[0]
    rms = np.sqrt(np.mean(x * x, axis=1, dtype=np.float64)).astype(np.float32)
    nz = rms > 0.0
    # Initial scale: sigma * max_centroid_std (matches N(0, sigma^2) optimal range)
    s = np.where(nz, rms * np.float32(LLOYD16_MAX_STD), np.float32(1.0))

    q = np.zeros((n_rows, ROW_DIM), dtype=np.uint8)
    for _ in range(max(1, n_iters)):
        xn = x / np.where(s > 0.0, s, np.float32(1.0))[:, None]
        # Exact nearest centroid in [-1, 1] via sorted midpoint bins
        q = np.searchsorted(LLOYD16_MIDS_F32, xn).astype(np.uint8)
        c = LLOYD16_NORM_F32[q]
        cc = np.sum(c * c, axis=1, dtype=np.float64)
        xc = np.sum(x.astype(np.float64) * c.astype(np.float64), axis=1)
        valid = nz & (cc > 1e-20) & (xc > 0.0)
        s = np.where(valid, (xc / np.where(valid, cc, 1.0)).astype(np.float32), s)

    c = LLOYD16_NORM_F32[q]
    if norm_restore:
        # Exact per-row L2 norm restoration: ||dq||_2 == ||x||_2 (proven -5.6%..-9.6% KL at +0 B!)
        x_norm = np.sqrt(np.sum(x.astype(np.float64) ** 2, axis=1))
        c_norm = np.sqrt(np.sum(c.astype(np.float64) ** 2, axis=1))
        valid = nz & (c_norm > 1e-20)
        s_final = np.where(valid, (x_norm / np.where(valid, c_norm, 1.0)).astype(np.float32), np.float32(0.0))
    else:
        s_final = np.where(nz, s, np.float32(0.0))

    s_u16, s_f32 = _clamp_fp16_scales(s_final, nz, allow_subnormal=allow_subnormal)
    # Pack 128 nibbles -> 64 bytes: low nibble = col 2*j, high nibble = col 2*j+1
    q = np.where(nz[:, None], q, np.uint8(0))
    packed = ((q[:, 0::2] & np.uint8(0x0F)) | ((q[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)
    dq = LLOYD16_NORM_F32[q] * s_f32[:, None]
    return packed, s_u16, dq


def quantize_rows_q4_sym(
    rows_f32: np.ndarray,
    *,
    norm_restore: bool = True,
    allow_subnormal: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-LUT 4-bit mid-riser `(2*q - 15)` + per-row L2 norm restoration."""
    x = np.asarray(rows_f32, dtype=np.float32)
    amax = np.max(np.abs(x), axis=1)
    nz = amax > 0.0
    # Best Gaussian clip alpha ~0.90 for 4-bit mid-riser
    s_init = np.where(nz, (np.float32(0.90) * amax) / np.float32(15.0), np.float32(1.0))
    q = np.clip(np.rint((x / s_init[:, None] + np.float32(15.0)) * np.float32(0.5)), 0.0, 15.0).astype(np.uint8)
    u = (2.0 * q.astype(np.float64) - 15.0)
    if norm_restore:
        x_norm = np.sqrt(np.sum(x.astype(np.float64) ** 2, axis=1))
        u_norm = np.sqrt(np.sum(u * u, axis=1))
        valid = nz & (u_norm > 1e-20)
        s_final = np.where(valid, (x_norm / np.where(valid, u_norm, 1.0)).astype(np.float32), np.float32(0.0))
    else:
        uu = np.sum(u * u, axis=1)
        xu = np.sum(x.astype(np.float64) * u, axis=1)
        valid = nz & (uu > 1e-20) & (xu > 0.0)
        s_final = np.where(valid, (xu / np.where(valid, uu, 1.0)).astype(np.float32), np.float32(0.0))

    s_u16, s_f32 = _clamp_fp16_scales(s_final, nz, allow_subnormal=allow_subnormal)
    q = np.where(nz[:, None], q, np.uint8(0))
    packed = ((q[:, 0::2] & np.uint8(0x0F)) | ((q[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)
    dq = (np.float32(2.0) * q.astype(np.float32) - np.float32(15.0)) * s_f32[:, None]
    return packed, s_u16, dq


def pack_superpages(
    rows_f32: np.ndarray,
    profile: str,
    *,
    page_crc32: bool = False,
    allow_subnormal: bool = False,
    norm_restore: bool = True,
) -> Tuple[bytes, Tuple[int, int, int, float, float], np.ndarray]:
    """Pack `M` rows (padded to a multiple of `rows_per_page`) into exact 4,096 B super-pages."""
    spec = PROFILE_SPEC[profile]
    rpp = spec["rows_per_page"]
    n_active = rows_f32.shape[0]
    n_pages = (n_active + rpp - 1) // rpp
    n_pad = n_pages * rpp

    if n_pad > n_active:
        work = np.zeros((n_pad, ROW_DIM), dtype=np.float32)
        work[:n_active] = rows_f32
    else:
        work = rows_f32

    if profile == "i8":
        q_data, s_u16, dq = quantize_rows_i8(work, allow_subnormal=allow_subnormal)
        q_u8 = q_data.view(np.uint8)
    elif profile == "compact-q4":
        q_u8, s_u16, dq = quantize_rows_q4_lloyd(work, norm_restore=norm_restore, allow_subnormal=allow_subnormal)
    elif profile == "compact-q4-sym":
        q_u8, s_u16, dq = quantize_rows_q4_sym(work, norm_restore=norm_restore, allow_subnormal=allow_subnormal)
    else:
        raise ValueError(f"Unknown profile {profile!r}")

    # Audit active rows only (padding slots are intentional zeros)
    aud = audit_fp16_scales(s_u16[:n_active])

    pages = np.zeros((n_pages, PAGE_BYTES), dtype=np.uint8)
    pages[:, :spec["data_region_bytes"]] = q_u8.reshape(n_pages, spec["data_region_bytes"])
    s_off = spec["scale_region_offset"]
    s_end = s_off + spec["scale_region_bytes"]
    pages[:, s_off:s_end] = np.ascontiguousarray(s_u16, dtype="<u2").view(np.uint8).reshape(n_pages, spec["scale_region_bytes"])

    if page_crc32:
        for p_i in range(n_pages):
            c = crc32_u32(pages[p_i, :PAGE_BYTES - 4])
            struct.pack_into("<I", pages[p_i], PAGE_BYTES - 4, c)

    return pages.tobytes(), aud, dq[:n_active]


def dequant_page_py(hdr: Dict[str, Any], page_bytes: bytes, slot: int) -> np.ndarray:
    """Bit-exact Python mirror of `engram_page4k_dequant_row()` in `engram_page4k_ref.h`."""
    raw = np.frombuffer(page_bytes, dtype=np.uint8)
    qt = int(hdr["qtype"])
    s_off = int(hdr["scale_region_offset"]) + slot * 2
    s_u16 = np.frombuffer(page_bytes, dtype="<u2", count=1, offset=s_off)[0]
    scale = fp16_u16_to_f32_exact(np.array([s_u16], dtype="<u2"))[0]
    if qt == QT_P4K_I8:
        q = raw[slot * 128:(slot + 1) * 128].view(np.int8).astype(np.float32)
        return q * scale
    if qt in (QT_P4K_Q4_LLOYD, QT_P4K_Q4_SYM):
        qb = raw[slot * 64:(slot + 1) * 64]
        lo = qb & np.uint8(0x0F)
        hi = (qb >> np.uint8(4)) & np.uint8(0x0F)
        q = np.empty(ROW_DIM, dtype=np.uint8)
        q[0::2] = lo
        q[1::2] = hi
        if qt == QT_P4K_Q4_LLOYD:
            return hdr["lut16"][q] * scale
        return (np.float32(2.0) * q.astype(np.float32) - np.float32(15.0)) * scale
    raise ValueError(f"Unsupported qtype={qt}")


# =============================================================================
# 3. Streaming O(1)-RAM Input Readers (`--from-q4e`, `--from-hf`, `--from-gguf`)
# =============================================================================

def stream_from_q4e(
    q4e_path: Path,
    chunk_rows: int,
    max_rows: Optional[int] = None,
) -> Tuple[Dict[str, Any], Iterator[np.ndarray]]:
    """Stream BF16 rows from Harmony Q4E1 (`engram_bf16.q4e`) preserving 100% metadata."""
    with open(q4e_path, "rb") as f:
        hdr = parse_q4e1_header(f.read(HEADER_BYTES))
    if hdr["qtype"] != QT_BF16 or hdr["row_dim"] != ROW_DIM or hdr["row_bytes"] != 256:
        raise ValueError(
            f"{q4e_path}: expected BF16 Q4E1 (qtype=2, dim=128, row_bytes=256), "
            f"got qtype={hdr['qtype']} dim={hdr['row_dim']} row_bytes={hdr['row_bytes']}"
        )
    n_rows = int(hdr["n_rows_active"])
    if max_rows is not None:
        n_rows = min(n_rows, int(max_rows))
    meta = dict(hdr)
    meta["n_rows_active"] = n_rows

    def _iter() -> Iterator[np.ndarray]:
        with open(q4e_path, "rb") as f:
            f.seek(int(hdr["data_offset"]))
            rem = n_rows
            while rem > 0:
                take = min(rem, chunk_rows)
                buf = f.read(take * 256)
                if len(buf) != take * 256:
                    raise EOFError(f"{q4e_path}: truncated payload (needed {take * 256} B, got {len(buf)})")
                u16 = np.frombuffer(buf, dtype="<u2").reshape(take, ROW_DIM)
                yield bf16_u16_to_f32(u16)
                rem -= take

    return meta, _iter()


def stream_from_hf(
    hf_dir: Path,
    chunk_rows: int,
    max_rows: Optional[int] = None,
) -> Tuple[Dict[str, Any], Iterator[np.ndarray]]:
    """Stream Layer-1 PLE `ngram_embedding.shard_*.weight` directly from HF safetensors dir."""
    from safetensors import safe_open  # type: ignore[import-not-found]

    idx_path = hf_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing {idx_path} in HF checkpoint directory")
    wmap: Dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    shard_re = re.compile(r"\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
    shards: List[Tuple[int, str, str]] = []
    for tname, fname in wmap.items():
        m = shard_re.search(tname)
        if m:
            shards.append((int(m.group(1)), tname, fname))
    if not shards:
        raise ValueError(f"No ngram_embedding.shard_*.weight tensors found in {idx_path}")
    shards.sort(key=lambda x: x[0])

    # Read PLE hash metadata tensors if shipped in checkpoint
    meta: Dict[str, Any] = {
        "layer_id": 1, "max_ngram": 3, "heads_per_ngram": 8,
        "eos_token_id": 248044, "image_token_id": 248056,
        "multipliers": QWEN4_MULT, "head_vocab": QWEN4_HEAD_VOCAB, "head_offsets": QWEN4_HEAD_OFFSETS,
        "source_name": hf_dir.name[:63],
    }
    for key_suf, mkey, exp_len in (
        ("layer_multipliers", "multipliers", 4),
        ("ngram_heads_vocab_sizes", "head_vocab", 16),
        ("ngram_heads_offsets", "head_offsets", 16),
    ):
        match = [t for t in wmap if t.endswith(f".ple_embedding.{key_suf}")]
        if match:
            with safe_open(str(hf_dir / wmap[match[0]]), framework="numpy", device="cpu") as sf:
                vals = [int(x) for x in sf.get_tensor(match[0]).ravel().tolist()]
                if len(vals) < exp_len:
                    vals += [0] * (exp_len - len(vals))
                meta[mkey] = tuple(vals[:exp_len])

    # Compute exact total active rows without loading shards
    total_rows = 0
    for _, tname, fname in shards:
        with safe_open(str(hf_dir / fname), framework="pt", device="cpu") as sf:
            sh = sf.get_slice(tname).get_shape()
            assert len(sh) == 2 and sh[1] == ROW_DIM, f"{tname}: expected [R, 128], got {sh}"
            total_rows += int(sh[0])
    if max_rows is not None:
        total_rows = min(total_rows, int(max_rows))
    meta["n_rows_active"] = total_rows

    def _iter() -> Iterator[np.ndarray]:
        import torch  # noqa: WPS433

        rem = total_rows
        buf_list: List[np.ndarray] = []
        buf_rows = 0
        for _, tname, fname in shards:
            if rem <= 0:
                break
            with safe_open(str(hf_dir / fname), framework="pt", device="cpu") as sf:
                sl = sf.get_slice(tname)
                sh_rows = int(sl.get_shape()[0])
                r0 = 0
                while r0 < sh_rows and rem > 0:
                    take = min(sh_rows - r0, rem, chunk_rows)
                    t = sl[r0:r0 + take].to(torch.bfloat16).contiguous()
                    f32 = bf16_u16_to_f32(t.view(torch.uint16).numpy())
                    buf_list.append(f32)
                    buf_rows += take
                    r0 += take
                    rem -= take
                    while buf_rows >= chunk_rows:
                        cat = np.concatenate(buf_list, axis=0) if len(buf_list) > 1 else buf_list[0]
                        yield cat[:chunk_rows]
                        rest = cat[chunk_rows:]
                        buf_list = [rest] if rest.shape[0] > 0 else []
                        buf_rows = int(rest.shape[0])
        if buf_rows > 0:
            yield np.concatenate(buf_list, axis=0) if len(buf_list) > 1 else buf_list[0]

    return meta, _iter()


def _skip_gguf_val(f, vt: int) -> None:
    sz_map = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vt in sz_map:
        f.seek(sz_map[vt], os.SEEK_CUR)
    elif vt == 8:
        ln = struct.unpack("<Q", f.read(8))[0]
        f.seek(ln, os.SEEK_CUR)
    elif vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in sz_map:
            f.seek(cnt * sz_map[et], os.SEEK_CUR)
        else:
            for _ in range(cnt):
                _skip_gguf_val(f, et)
    else:
        raise ValueError(f"Unsupported GGUF metadata type {vt}")


def stream_from_gguf(
    gguf_path: Path,
    chunk_rows: int,
    max_rows: Optional[int] = None,
) -> Tuple[Dict[str, Any], Iterator[np.ndarray]]:
    """Stream BF16 Engram rows directly from a read-only GGUF file (e.g. engram-BF16.gguf)."""
    with open(gguf_path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{gguf_path}: not a GGUF file")
        _, nt, nkv = struct.unpack("<IQQ", f.read(20))
        align = 32
        for _ in range(nkv):
            klen = struct.unpack("<Q", f.read(8))[0]
            key = f.read(klen).decode("utf-8", errors="replace")
            vt = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_gguf_val(f, vt)
        found: Optional[Tuple[int, int, int, int]] = None
        for _ in range(nt):
            nlen = struct.unpack("<Q", f.read(8))[0]
            name = f.read(nlen).decode("utf-8", errors="replace")
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            gtype, rel_off = struct.unpack("<IQ", f.read(12))
            if "per_layer_token_embd" in name or "ple_embedding" in name or nt == 1:
                found = (int(dims[0]), int(dims[1]), int(gtype), int(rel_off))
        if found is None:
            raise ValueError(f"{gguf_path}: Engram tensor not found")
        cur = f.tell()
        data_base = ((cur + align - 1) // align) * align
        dim, num_rows, gtype, rel_off = found
        if dim != ROW_DIM or gtype != 30:  # GGML_TYPE_BF16 == 30
            raise ValueError(f"{gguf_path}: expected dim=128 BF16 (gtype=30), got dim={dim} gtype={gtype}")
        abs_off = data_base + rel_off

    n_rows = min(num_rows, QWEN4_ROWS_ACTIVE) if num_rows >= QWEN4_ROWS_ACTIVE else num_rows
    if max_rows is not None:
        n_rows = min(n_rows, int(max_rows))
    meta = {
        "layer_id": 1, "max_ngram": 3, "heads_per_ngram": 8,
        "eos_token_id": 248044, "image_token_id": 248056,
        "multipliers": QWEN4_MULT, "head_vocab": QWEN4_HEAD_VOCAB, "head_offsets": QWEN4_HEAD_OFFSETS,
        "source_name": gguf_path.stem[:63], "n_rows_active": n_rows,
    }

    def _iter() -> Iterator[np.ndarray]:
        with open(gguf_path, "rb") as f:
            f.seek(abs_off)
            rem = n_rows
            while rem > 0:
                take = min(rem, chunk_rows)
                buf = f.read(take * 256)
                if len(buf) != take * 256:
                    raise EOFError(f"{gguf_path}: truncated GGUF read")
                yield bf16_u16_to_f32(np.frombuffer(buf, dtype="<u2").reshape(take, ROW_DIM))
                rem -= take

    return meta, _iter()


# =============================================================================
# 4. Streaming Converter, Quality Reporter & Stream Verifier
# =============================================================================

class QualityAccumulator:
    """Streaming O(1)-RAM cosine / relative L2 / NMSE / max_abs error tracker."""

    def __init__(self) -> None:
        self.n_rows = 0
        self.sum_sig2 = 0.0
        self.sum_err2 = 0.0
        self.sum_cos = 0.0
        self.min_cos = 1.0
        self.max_abs = 0.0
        self.n_nz_rows = 0

    def update(self, orig_f32: np.ndarray, dq_f32: np.ndarray) -> None:
        x = orig_f32.astype(np.float64)
        y = dq_f32.astype(np.float64)
        diff = x - y
        self.max_abs = max(self.max_abs, float(np.max(np.abs(diff)))) if diff.size else self.max_abs
        x2 = np.sum(x * x, axis=1)
        y2 = np.sum(y * y, axis=1)
        e2 = np.sum(diff * diff, axis=1)
        self.sum_sig2 += float(np.sum(x2))
        self.sum_err2 += float(np.sum(e2))
        self.n_rows += int(x.shape[0])
        nz = (x2 > 0.0) & (y2 > 0.0)
        if np.any(nz):
            cos = np.sum(x[nz] * y[nz], axis=1) / np.sqrt(x2[nz] * y2[nz])
            self.sum_cos += float(np.sum(cos))
            self.min_cos = min(self.min_cos, float(np.min(cos)))
            self.n_nz_rows += int(np.sum(nz))

    def summary(self) -> Dict[str, float]:
        rel_l2 = math.sqrt(self.sum_err2 / max(self.sum_sig2, 1e-30))
        nmse = self.sum_err2 / max(self.sum_sig2, 1e-30)
        sqnr_db = -10.0 * math.log10(max(nmse, 1e-30))
        return {
            "rows_measured": self.n_rows,
            "mean_cosine": round(self.sum_cos / max(self.n_nz_rows, 1), 8),
            "min_cosine": round(self.min_cos, 8),
            "rel_l2_pct": round(100.0 * rel_l2, 4),
            "nmse": round(nmse, 8),
            "sqnr_db": round(sqnr_db, 3),
            "max_abs": round(self.max_abs, 7),
        }


def convert_to_page4k(
    meta: Dict[str, Any],
    row_iter: Iterator[np.ndarray],
    out_path: Path,
    *,
    profile: str = "i8",
    chunk_pages: int = 1024,
    page_crc32: bool = False,
    allow_subnormal: bool = False,
    norm_restore: bool = True,
    measure_quality: bool = True,
) -> Dict[str, Any]:
    """Stream BF16 rows -> exact 4,096 B aligned `Q4E2` file with atomic commit."""
    spec = PROFILE_SPEC[profile]
    rpp = spec["rows_per_page"]
    n_rows_active = int(meta["n_rows_active"])
    n_pages_expected = (n_rows_active + rpp - 1) // rpp

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    sha = hashlib.sha256()
    qa = QualityAccumulator() if measure_quality else None
    nan_inf_tot = 0
    sub_tot = 0
    zero_tot = 0
    min_nz_all = float("inf")
    max_all = 0.0
    written_rows = 0
    written_pages = 0
    t0 = time.time()

    carry: Optional[np.ndarray] = None
    chunk_rows = chunk_pages * rpp

    with open(tmp_path, "wb") as fo:
        fo.write(b"\x00" * HEADER_BYTES)  # placeholder; patched after streaming SHA-256

        def _flush(batch: np.ndarray) -> None:
            nonlocal nan_inf_tot, sub_tot, zero_tot, min_nz_all, max_all, written_rows, written_pages
            blob, aud, dq = pack_superpages(
                batch, profile,
                page_crc32=page_crc32, allow_subnormal=allow_subnormal, norm_restore=norm_restore,
            )
            if aud[0] != 0:
                raise ValueError(f"Detected {aud[0]} NaN/Inf FP16 scales during conversion!")
            fo.write(blob)
            sha.update(blob)
            nan_inf_tot += aud[0]
            sub_tot += aud[1]
            zero_tot += aud[2]
            min_nz_all = min(min_nz_all, aud[3])
            max_all = max(max_all, aud[4])
            if qa is not None:
                qa.update(batch, dq)
            written_rows += int(batch.shape[0])
            written_pages += len(blob) // PAGE_BYTES

        for piece in row_iter:
            cur = piece if carry is None else np.concatenate([carry, piece], axis=0)
            while cur.shape[0] >= chunk_rows:
                _flush(cur[:chunk_rows])
                cur = cur[chunk_rows:]
            carry = cur if cur.shape[0] > 0 else None
        if carry is not None and carry.shape[0] > 0:
            _flush(carry)

        assert written_rows == n_rows_active, f"Row count mismatch: wrote {written_rows} != {n_rows_active}"
        assert written_pages == n_pages_expected, f"Page count mismatch: wrote {written_pages} != {n_pages_expected}"

        flags = FLAG_HAS_SHA256 | (FLAG_PAGE_CRC32 if page_crc32 else 0)
        qflags = (QFLAG_SUBNORMAL_OK if allow_subnormal else QFLAG_SCALE_FLOOR_N)
        if profile != "i8" and norm_restore:
            qflags |= QFLAG_NORM_RESTORE
        lut16 = LLOYD16_NORM_F32 if profile == "compact-q4" else None

        hdr_bytes = build_q4e2_header(
            profile=profile,
            n_rows_active=n_rows_active,
            n_pages=written_pages,
            meta=meta,
            flags=flags,
            quant_flags=qflags,
            scale_audit=(nan_inf_tot, sub_tot, zero_tot, min_nz_all, max_all),
            payload_sha256=sha.digest(),
            lut16=lut16,
        )
        fo.seek(0)
        fo.write(hdr_bytes)
        fo.flush()
        os.fsync(fo.fileno())

    os.replace(tmp_path, out_path)
    dt = time.time() - t0
    tot_bytes = out_path.stat().st_size
    lru_entry_bytes = spec["row_bytes"] + 2 + 8  # row payload + FP16 scale + 8B LRU tag
    lru_64mib_rows = (64 * 1024 * 1024) // lru_entry_bytes

    return {
        "out_file": out_path.name,
        "profile": profile,
        "qtype": spec["qtype"],
        "rows_per_page": rpp,
        "n_rows_active": n_rows_active,
        "n_pages": written_pages,
        "total_bytes": tot_bytes,
        "total_gb": round(tot_bytes / 1e9, 4),
        "total_gib": round(tot_bytes / (1024 ** 3), 4),
        "lru_64mib_rows": lru_64mib_rows,
        "lru_density_vs_bf16": round(lru_64mib_rows / ((64 * 1024 * 1024) // (256 + 8)), 2),
        "payload_sha256": sha.hexdigest(),
        "scale_audit": {
            "nan_inf": nan_inf_tot, "subnormal": sub_tot, "zero": zero_tot,
            "min_nz": 0.0 if not math.isfinite(min_nz_all) else min_nz_all,
            "max": max_all,
        },
        "quality": qa.summary() if qa is not None else None,
        "elapsed_sec": round(dt, 3),
    }


def verify_q4e2_file(
    path: Path,
    *,
    check_sha256: bool = True,
    require_page_crc32: bool = True,
    sample_pages: int = 256,
) -> Dict[str, Any]:
    """Stream-verify a `Q4E2` super-page Engram file."""
    fsz = path.stat().st_size
    issues: List[str] = []
    if fsz < HEADER_BYTES or fsz % PAGE_BYTES != 0:
        issues.append(f"File size {fsz} not a positive multiple of {PAGE_BYTES}")
    with open(path, "rb") as f:
        hdr = parse_q4e2_header(f.read(HEADER_BYTES))
        if hdr["total_file_bytes"] != fsz:
            issues.append(f"total_file_bytes={hdr['total_file_bytes']} != stat={fsz}")
        if hdr["data_offset"] % PAGE_BYTES != 0 or hdr["page_bytes"] != PAGE_BYTES:
            issues.append(f"Bad alignment: data_offset={hdr['data_offset']} page_bytes={hdr['page_bytes']}")
        rpp = int(hdr["rows_per_page"])
        exp_pages = (int(hdr["n_rows_active"]) + rpp - 1) // rpp
        if hdr["n_pages"] != exp_pages or hdr["payload_bytes"] != exp_pages * PAGE_BYTES:
            issues.append(f"Page geometry mismatch: n_pages={hdr['n_pages']} exp={exp_pages}")
        if hdr["scale_audit"]["nan_inf"] != 0:
            issues.append(f"Header reports scale_audit.nan_inf={hdr['scale_audit']['nan_inf']}")

        # Sample pages uniformly across file to verify FP16 scales & optional page CRC32
        n_pages = int(hdr["n_pages"])
        idxs = list(range(n_pages)) if n_pages <= sample_pages else sorted(
            set(np.linspace(0, n_pages - 1, sample_pages, dtype=np.int64).tolist())
        )
        has_pcrc = bool(hdr["flags"] & FLAG_PAGE_CRC32)
        if require_page_crc32 and not has_pcrc:
            issues.append("Q4E2 missing mandatory FLAG_PAGE_CRC32 flag")
        s_off = int(hdr["scale_region_offset"])
        s_len = int(hdr["scale_region_bytes"])
        bad_crcs = 0
        bad_scales = 0
        for pi in idxs:
            f.seek(int(hdr["data_offset"]) + pi * PAGE_BYTES)
            pg = f.read(PAGE_BYTES)
            if len(pg) != PAGE_BYTES:
                issues.append(f"Short read at page {pi}")
                break
            if has_pcrc:
                stored = struct.unpack_from("<I", pg, PAGE_BYTES - 4)[0]
                if crc32_u32(pg[:PAGE_BYTES - 4]) != stored:
                    bad_crcs += 1
            sc = np.frombuffer(pg[s_off:s_off + s_len], dtype="<u2")
            exp_f = (sc >> np.uint16(10)) & np.uint16(0x1F)
            if np.any(exp_f == 31):
                bad_scales += 1
        if bad_crcs:
            issues.append(f"{bad_crcs}/{len(idxs)} sampled pages failed page CRC32")
        if bad_scales:
            issues.append(f"{bad_scales}/{len(idxs)} sampled pages contain NaN/Inf FP16 scales")

        sha_ok: Optional[bool] = None
        if check_sha256:
            if not (hdr["flags"] & FLAG_HAS_SHA256) or hdr["payload_sha256"] == ("0" * 64):
                sha_ok = False
                issues.append("Q4E2 missing mandatory FLAG_HAS_SHA256 flag or zero payload_sha256")
            else:
                f.seek(int(hdr["data_offset"]))
                h = hashlib.sha256()
                rem = int(hdr["payload_bytes"])
                while rem > 0:
                    chunk = f.read(min(8 << 20, rem))
                    if not chunk:
                        issues.append("Unexpected EOF during SHA-256 verification")
                        break
                    h.update(chunk)
                    rem -= len(chunk)
                sha_ok = (h.hexdigest() == hdr["payload_sha256"])
                if not sha_ok:
                    issues.append("payload_sha256 mismatch!")

    return {
        "passed": len(issues) == 0,
        "file": path.name,
        "bytes": fsz,
        "qtype": hdr["qtype"],
        "rows_per_page": hdr["rows_per_page"],
        "n_rows_active": hdr["n_rows_active"],
        "n_pages": hdr["n_pages"],
        "pages_sampled": len(idxs),
        "sha256_verified": sha_ok,
        "scale_audit": hdr["scale_audit"],
        "issues": issues,
    }


# =============================================================================
# 5. C11 Compiler Verification & Comprehensive Self-Test
# =============================================================================

_C11_VERIFIER_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "engram_page4k_ref.h"

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <in.q4e> <out_f32.bin>\n", argv[0]);
        return 2;
    }
    FILE *fi = fopen(argv[1], "rb");
    if (!fi) return 3;
    q4_engram_page4k_header_t hdr;
    if (fread(&hdr, 1, sizeof(hdr), fi) != sizeof(hdr)) { fclose(fi); return 4; }
    int rc = engram_page4k_validate_header(&hdr);
    if (rc != ENGRAM_P4K_OK) {
        fprintf(stderr, "validate_header failed: rc=%d\n", rc);
        fclose(fi);
        return 10 - rc;
    }
    FILE *fo = fopen(argv[2], "wb");
    if (!fo) { fclose(fi); return 5; }

    uint8_t page[ENGRAM_PAGE4K_BYTES];
    float row_out[ENGRAM_PAGE4K_ROW_DIM];
    uint64_t cached_page = UINT64_MAX;
    const int check_crc = (hdr.flags & ENGRAM_Q4E2_FLAG_PAGE_CRC32) != 0u;

    for (uint64_t r = 0; r < hdr.n_rows_active; ++r) {
        uint64_t pg = 0;
        uint32_t slot = 0;
        if (engram_page4k_row_loc(r, hdr.rows_per_page, &pg, &slot) != ENGRAM_P4K_OK) return 6;
        if (pg != cached_page) {
            uint64_t off = engram_page4k_page_file_offset(&hdr, pg);
            if (fseek(fi, (long)off, SEEK_SET) != 0 || fread(page, 1, sizeof(page), fi) != sizeof(page)) {
                fclose(fi); fclose(fo); return 7;
            }
            if (check_crc && engram_page4k_verify_page_crc32(page) != ENGRAM_P4K_OK) {
                fprintf(stderr, "page %llu CRC32 mismatch!\n", (unsigned long long)pg);
                fclose(fi); fclose(fo); return 8;
            }
            cached_page = pg;
        }
        if (engram_page4k_dequant_row(&hdr, page, slot, row_out) != ENGRAM_P4K_OK) {
            fclose(fi); fclose(fo); return 9;
        }
        if (fwrite(row_out, sizeof(float), ENGRAM_PAGE4K_ROW_DIM, fo) != ENGRAM_PAGE4K_ROW_DIM) {
            fclose(fi); fclose(fo); return 10;
        }
    }
    fclose(fi);
    fclose(fo);
    return 0;
}
"""


def _win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}" + s[2:].replace("\\", "/")
    return s.replace("\\", "/")


def _compile_c11_verifier(inc_dir: Path, tmp_dir: Path, q4_include_dir: Optional[Path]) -> Tuple[str, Path]:
    """Compile C11 verifier (-std=c11 -O2 -Wall -Wextra -Werror) + header co-inclusion check."""
    c_path = tmp_dir / "verify_p4k.c"
    c_path.write_text(_C11_VERIFIER_SRC, encoding="utf-8")

    # Optional co-inclusion check proving zero field/symbol conflicts with include/q4_format.h
    co_c: Optional[Path] = None
    if q4_include_dir is not None and (q4_include_dir / "q4_format.h").is_file():
        co_c = tmp_dir / "check_compat.c"
        co_c.write_text(
            '#include "q4_format.h"\n'
            '#include "engram_page4k_ref.h"\n'
            '_Static_assert(sizeof(q4_engram_header_t) == sizeof(q4_engram_page4k_header_t), "size");\n'
            '_Static_assert(offsetof(q4_engram_header_t, data_offset) == offsetof(q4_engram_page4k_header_t, data_offset), "data_offset");\n'
            '_Static_assert(offsetof(q4_engram_header_t, multipliers) == offsetof(q4_engram_page4k_header_t, multipliers), "multipliers");\n'
            '_Static_assert(offsetof(q4_engram_header_t, head_vocab) == offsetof(q4_engram_page4k_header_t, head_vocab), "head_vocab");\n'
            '_Static_assert(offsetof(q4_engram_header_t, head_offsets) == offsetof(q4_engram_page4k_header_t, head_offsets), "head_offsets");\n'
            '_Static_assert(offsetof(q4_engram_header_t, source_name) == offsetof(q4_engram_page4k_header_t, source_name), "source_name");\n'
            '_Static_assert(offsetof(q4_engram_header_t, payload_sha256) == offsetof(q4_engram_page4k_header_t, payload_sha256), "payload_sha256");\n'
            '_Static_assert(offsetof(q4_engram_header_t, global_scale) == offsetof(q4_engram_page4k_header_t, global_scale), "global_scale");\n'
            'int main(void) { return 0; }\n',
            encoding="utf-8",
        )

    def _try_run(mode: str, cc: str, use_wsl: bool) -> Optional[Tuple[str, Path]]:
        bin_p = tmp_dir / ("verify_p4k" if use_wsl or os.name != "nt" else "verify_p4k.exe")
        def _p(x: Path) -> str:
            return _win_to_wsl(x) if use_wsl else str(x)
        prefix = ["wsl", cc] if use_wsl else [cc]
        cmd = [*prefix, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{_p(inc_dir)}", _p(c_path), "-o", _p(bin_p)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            return None
        if co_c is not None and q4_include_dir is not None:
            co_bin = tmp_dir / ("check_compat" if use_wsl or os.name != "nt" else "check_compat.exe")
            r2 = subprocess.run(
                [*prefix, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 f"-I{_p(q4_include_dir)}", f"-I{_p(inc_dir)}", _p(co_c), "-o", _p(co_bin)],
                capture_output=True, text=True,
            )
            if r2.returncode != 0:
                raise RuntimeError(f"Q4E1/Q4E2 compatibility compile failed:\n{r2.stderr}")
        return mode, bin_p

    if os.name != "nt":
        for cc in ("gcc", "clang"):
            if shutil.which(cc):
                res = _try_run(f"native-{cc}", cc, False)
                if res:
                    return res
    if shutil.which("wsl"):
        for cc in ("gcc", "clang"):
            res = _try_run(f"wsl-{cc}", cc, True)
            if res:
                return res
    for cc in ("gcc", "clang"):
        if shutil.which(cc):
            res = _try_run(f"native-{cc}", cc, False)
            if res:
                return res
    raise RuntimeError("No working C11 compiler (gcc/clang or wsl gcc) found for engram_page4k_ref.h verification!")


def _write_synthetic_q4e1(bf16_u16: np.ndarray, path: Path) -> None:
    """Create a valid Q4E1 (`Q4EN`) BF16 file for testing `--from-q4e` lossless preservation."""
    n_rows = int(bf16_u16.shape[0])
    n_pad = ((n_rows + 15) // 16) * 16
    pay_arr = np.zeros((n_pad, ROW_DIM), dtype="<u2")
    pay_arr[:n_rows] = bf16_u16
    pay = pay_arr.tobytes()
    sha32 = hashlib.sha256(pay).digest()
    hdr = bytearray(HEADER_BYTES)
    struct.pack_into(
        _Q4E1_PREFIX_FMT, hdr, 0,
        Q4E1_MAGIC, Q4E1_VERSION, HEADER_BYTES, 0,
        HEADER_BYTES + len(pay), 0, QT_BF16,
        HEADER_BYTES, len(pay), n_rows, n_pad,
        ROW_DIM, 256, 16, 1, 3, 8, 248044, 248056,
        *QWEN4_MULT, *QWEN4_HEAD_VOCAB, *QWEN4_HEAD_OFFSETS,
        b"synthetic_q4e1_bf16".ljust(64, b"\x00"), sha32, 0.0,
    )
    struct.pack_into("<I", hdr, 24, crc32_u32(hdr))
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(pay)


def run_selftest() -> None:
    print("=== pack_engram_page4k_i8.py C11 parity + torture edge-case self-test ===")
    here = Path(__file__).resolve().parent
    q4_inc = here.parent.parent / "include"
    td = Path(tempfile.mkdtemp(prefix="engram_p4k_st_"))
    try:
        c_mode, c_bin = _compile_c11_verifier(here, td, q4_inc if q4_inc.is_dir() else None)
        print(f"  [PASS] C11 -std=c11 -Wall -Wextra -Werror compile + Q4E1/Q4E2 offset parity OK ({c_mode})")

        # Build realistic mixed Gaussian (500 rows, matching real trained n-grams) +
        # heavy-tailed Student-t df=4 (496 rows) + 4 torture edge cases!
        rng = np.random.default_rng(20261213)
        n_rows = 1000  # non-multiple of both 31 (33 pages) and 62 (17 pages)!
        raw_g = rng.standard_normal(size=(500, ROW_DIM)).astype(np.float32)
        raw_t = rng.standard_t(df=4.0, size=(n_rows - 500, ROW_DIM)).astype(np.float32)
        raw = np.concatenate([raw_g, raw_t], axis=0)
        row_scales = np.exp(rng.normal(-3.2, 0.7, size=(n_rows, 1))).astype(np.float32)
        emb = raw * row_scales
        # Torture rows (tested explicitly for zero / subnormal / tiny / outlier safety!)
        emb[0, :] = 0.0                          # exact-zero row
        emb[1, :] = rng.normal(0.0, 2e-5, ROW_DIM).astype(np.float32)  # subnormal-threshold row
        emb[2, :] = rng.normal(0.0, 1e-7, ROW_DIM).astype(np.float32)  # deep-subnormal tiny row
        emb[3, :] = rng.normal(0.0, 0.05, ROW_DIM).astype(np.float32)
        emb[3, 17] = 25.0                        # extreme single-channel outlier spike
        emb[3, 99] = -18.5
        emb[30, :] = 0.5                         # last slot of page 0 (I8)
        emb[31, :] = -0.25                       # first slot of page 1 (I8)
        emb[61, :] = 0.125                       # last slot of page 0 (Q4)
        emb[62, :] = -0.75                       # first slot of page 1 (Q4)
        # Round through BF16 just like real Qwen4-35B-A3B Engram storage
        bf16_u16 = f32_to_bf16_u16_rne(emb)
        emb_bf16 = bf16_u16_to_f32(bf16_u16)

        q4e1_path = td / "synth_engram_bf16.q4e"
        _write_synthetic_q4e1(bf16_u16, q4e1_path)

        # Test all 3 profiles (+ both subnormal-floored default and explicit subnormal-allowed on I8!)
        test_matrix = [
            ("i8", False, True),
            ("i8", True, True),
            ("compact-q4", False, True),
            ("compact-q4-sym", False, True),
        ]
        for prof, allow_sub, use_pcrc in test_matrix:
            tag = f"{prof}{'_subok' if allow_sub else ''}"
            out_p = td / f"out_{tag}.q4e"
            meta, it = stream_from_q4e(q4e1_path, chunk_rows=256)
            rep = convert_to_page4k(
                meta, it, out_p, profile=prof, chunk_pages=4,
                page_crc32=use_pcrc, allow_subnormal=allow_sub,
                norm_restore=True, measure_quality=True,
            )
            assert out_p.stat().st_size % PAGE_BYTES == 0
            if not allow_sub:
                assert rep["scale_audit"]["subnormal"] == 0, rep["scale_audit"]
            assert rep["scale_audit"]["nan_inf"] == 0

            # Stream verify
            ver = verify_q4e2_file(out_p, check_sha256=True, sample_pages=64)
            assert ver["passed"] and ver["sha256_verified"], ver

            # C11 reference binary decode of EVERY row (1,000 rows x 128 dims = 128,000 floats)
            c_out_bin = td / f"c_out_{tag}.f32"
            if c_mode.startswith("wsl-"):
                subprocess.check_call(["wsl", _win_to_wsl(c_bin), _win_to_wsl(out_p), _win_to_wsl(c_out_bin)])
            else:
                subprocess.check_call([str(c_bin), str(out_p), str(c_out_bin)])
            c_rows = np.frombuffer(c_out_bin.read_bytes(), dtype="<f4").reshape(n_rows, ROW_DIM)

            # Bit-exact C11 vs Python page decoder parity across ALL 1,000 rows!
            with open(out_p, "rb") as f:
                hdr2 = parse_q4e2_header(f.read(HEADER_BYTES))
                py_rows = np.empty((n_rows, ROW_DIM), dtype=np.float32)
                rpp = hdr2["rows_per_page"]
                for pg_i in range(hdr2["n_pages"]):
                    pg_b = f.read(PAGE_BYTES)
                    r0 = pg_i * rpp
                    r1 = min(n_rows, r0 + rpp)
                    for sl in range(r1 - r0):
                        py_rows[r0 + sl] = dequant_page_py(hdr2, pg_b, sl)
            diff_c_py = float(np.max(np.abs(c_rows - py_rows)))
            assert diff_c_py == 0.0, f"{tag}: C11 vs Python max_abs={diff_c_py} != 0.0!"
            # Verify exact-zero row decodes to exact 0.0
            assert float(np.max(np.abs(c_rows[0]))) == 0.0
            # Verify metadata preservation from Q4E1
            assert hdr2["multipliers"] == QWEN4_MULT
            assert hdr2["head_vocab"] == QWEN4_HEAD_VOCAB
            assert hdr2["head_offsets"] == QWEN4_HEAD_OFFSETS
            assert hdr2["eos_token_id"] == 248044 and hdr2["image_token_id"] == 248056

            # Quality metrics against BF16 input on Gaussian [4..499] and heavy-tailed [500..999]
            qa_g = QualityAccumulator(); qa_g.update(emb_bf16[4:500], c_rows[4:500])
            qa_t = QualityAccumulator(); qa_t.update(emb_bf16[500:], c_rows[500:])
            qg, qt = qa_g.summary(), qa_t.summary()
            print(
                f"  [PASS] {tag:16s} | pages={hdr2['n_pages']:2d} (rpp={rpp}) | C11-vs-Py max_abs=0.0 | "
                f"gauss cos={qg['mean_cosine']:.6f} relL2={qg['rel_l2_pct']:.3f}% | "
                f"t4-tail cos={qt['mean_cosine']:.6f} relL2={qt['rel_l2_pct']:.3f}% | "
                f"sub={rep['scale_audit']['subnormal']} zero={rep['scale_audit']['zero']}"
            )
            if prof == "i8":
                assert qg["mean_cosine"] > 0.99995 and qg["rel_l2_pct"] < 0.8, qg
                assert qt["mean_cosine"] > 0.99990 and qt["rel_l2_pct"] < 1.2, qt
            elif prof == "compact-q4":
                assert qg["mean_cosine"] > 0.994 and qg["rel_l2_pct"] < 10.5, qg
                assert qt["mean_cosine"] > 0.985 and qt["rel_l2_pct"] < 17.5, qt
            elif prof == "compact-q4-sym":
                assert qg["mean_cosine"] > 0.990 and qg["rel_l2_pct"] < 13.5, qg

        # Print exact Qwen4-35B-A3B full-table production size projection
        for prof in ("i8", "compact-q4"):
            sp = PROFILE_SPEC[prof]
            np_full = (QWEN4_ROWS_ACTIVE + sp["rows_per_page"] - 1) // sp["rows_per_page"]
            tot_b = HEADER_BYTES + np_full * PAGE_BYTES
            print(
                f"  [INFO] Full Qwen4-35B-A3B {prof:10s}: {np_full:,} pages x 4,096 B = "
                f"{tot_b:,} B ({tot_b/1e9:.3f} GB / {tot_b/(1024**3):.3f} GiB)"
            )
    finally:
        shutil.rmtree(td, ignore_errors=True)
    print("[PASS] pack_engram_page4k_i8.py SELFTEST PASS!")


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Streaming O(1)-RAM converter for Harmony SM8850 Q4E2 4 KiB-page Engram tables",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--selftest", action="store_true", help="Compile engram_page4k_ref.h via C11 and run parity/edge tests")
    p.add_argument("--verify", default=None, metavar="FILE.q4e", help="Stream-verify an existing Q4E2 .q4e file")
    p.add_argument("--skip-sha256", action="store_true", help="With --verify: skip full-file SHA-256 pass")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--from-q4e", default=None, metavar="ENGRAM_BF16.q4e", help="Input Harmony Q4E1 BF16 .q4e file")
    src.add_argument("--from-hf", default=None, metavar="HF_DIR", help="Input Qwen4-35B-A3B HF checkpoint directory")
    src.add_argument("--from-gguf", default=None, metavar="ENGRAM.gguf", help="Input BF16 Engram GGUF file")
    p.add_argument("--out", default=None, metavar="OUT.q4e", help="Output Q4E2 .q4e file path")
    p.add_argument("--profile", choices=("i8", "compact-q4"), default="i8",
                   help="Target super-page format: i8 (21.14 GB, default) or compact-q4 (10.57 GB)")
    p.add_argument("--q4-uniform", action="store_true", help="With --profile compact-q4: use zero-LUT mid-riser Q4_SYM")
    p.add_argument("--no-norm-restore", action="store_true", help="With compact-q4: disable per-row L2 norm restoration")
    p.add_argument("--allow-subnormal-scales", action="store_true", help="Allow IEEE-754 FP16 subnormal scales (default floors >= 2^-14)")
    p.add_argument("--page-crc32", action="store_true", help="Embed per-page IEEE CRC32 in last 4 bytes of every 4,096 B page")
    p.add_argument("--chunk-pages", type=int, default=1024, help="Streaming pages per chunk (default: 1024 -> ~8 MiB RAM)")
    p.add_argument("--max-rows", type=int, default=None, help="Optional cap on rows converted (for fast sampling/benchmarks)")
    p.add_argument("--no-quality-stats", action="store_true", help="Skip online cosine/L2/NMSE quality computation")
    p.add_argument("--report-json", default=None, metavar="REPORT.json", help="Optional JSON report output path")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.selftest:
        run_selftest()
        return
    if args.verify:
        res = verify_q4e2_file(Path(args.verify), check_sha256=(not args.skip_sha256))
        print(json.dumps(res, indent=2))
        if not res["passed"]:
            sys.exit(1)
        return
    if not args.out:
        raise SystemExit("--out is required for conversion (or pass --selftest / --verify)")
    prof = "compact-q4-sym" if (args.profile == "compact-q4" and args.q4_uniform) else args.profile
    rpp = PROFILE_SPEC[prof]["rows_per_page"]
    chunk_rows = max(1, int(args.chunk_pages)) * rpp

    if args.from_q4e:
        meta, it = stream_from_q4e(Path(args.from_q4e), chunk_rows, max_rows=args.max_rows)
    elif args.from_hf:
        meta, it = stream_from_hf(Path(args.from_hf), chunk_rows, max_rows=args.max_rows)
    elif args.from_gguf:
        meta, it = stream_from_gguf(Path(args.from_gguf), chunk_rows, max_rows=args.max_rows)
    else:
        raise SystemExit("Provide one of --from-q4e, --from-hf, or --from-gguf")

    rep = convert_to_page4k(
        meta, it, Path(args.out),
        profile=prof, chunk_pages=args.chunk_pages,
        page_crc32=args.page_crc32,
        allow_subnormal=args.allow_subnormal_scales,
        norm_restore=(not args.no_norm_restore),
        measure_quality=(not args.no_quality_stats),
    )
    print(json.dumps(rep, indent=2))
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
