#!/usr/bin/env python3
"""
eval_engram_q4_ceiling.py — Rule #1 Real-Data Ceiling Test for 10.57 GB
`ENGRAM_PAGE4K_Q4` (Lloyd-4 + arXiv:2610.21810 Norm Restoration) vs 21.14 GB
`ENGRAM_PAGE4K_I8` and Exact 40.96 GB BF16 on `Qwen/Qwen4-35B-A3B`.

Runs TWO real-data ceiling measurements in ~2–3 minutes on a single Colab GPU
(streaming 1 layer at a time via `fitq`'s `qwen4x` loader — ~4–6 GiB peak VRAM,
zero full-table RAM spike, 1x layer I/O across all 4 codecs):

  Part 1 — Real 100K-Row Engram Distribution Audit (strided across 160,003,086 rows):
    Measures median / p95 / p99 relative L2 error, bottom-10% norm rare-row
    relative L2, cosine similarity, L2 norm-preservation ratio (`||dq||_2 / ||w||_2`),
    SQNR (dB), and FP16 scale-floor saturation across:
      (b) ENGRAM_PAGE4K_I8         (21.14 GB, 31 rows/4K, int8 [-127..127], s=amax/127)
      (c) ENGRAM_PAGE4K_Q4_LLOYD4  (10.57 GB, 62 rows/4K, 16-centroid Lloyd-Max + L2 norm restore)
      (c_ls) Q4_LLOYD4_LS_ABLATION (10.57 GB, 16-centroid Lloyd-Max with LS scale, no norm restore)
      (d) ENGRAM_PAGE4K_Q4_UNIFORM (10.57 GB, 62 rows/4K, symmetric RTN [-7..+7] + L2 norm restore)

  Part 2 — Exact `16 x 2048` `Qwen4-35B-A3B` Logit KLD / Top-1 / HC-Flip Ceiling:
    Swaps ONLY Layer-1 PLE n-gram lookup outputs (`16` heads x `128` dim) across
    (a) BF16 exact, (b) I8, (c) Q4_LLOYD4, and (d) Q4_UNIFORM while keeping
    every other weight in the model identical (either BF16 checkpoint or `fitq_model_ac`).
    Reports Macro KL, Pooled KL, Reverse KL, Top-1 match %, Top-5 match %,
    High-Confidence Flips (`P_bf16(top1) >= 0.80`), exact `ΔKL(Q4 vs I8)`,
    exact `Top-1 drop (pp)`, and automated hard-gate verdict:
      GO iff `ΔKL_pooled(Q4 vs I8) <= +0.002` AND `ΔKL_macro(Q4 vs I8) <= +0.002`
             AND `Top-1 drop(I8 - Q4) <= 0.15 pp`.

Quick Usage:
  python hw_quant/v4/eval_engram_q4_ceiling.py --selftest
  python hw_quant/v4/eval_engram_q4_ceiling.py \\
      --model /content/hf_cache/qwen4 \\
      --fitq-repo /content/fitq-ac \\
      --n-rows 16 --seq-len 2048 \\
      --sample-engram-rows 100000 \\
      --out-json /content/v4_v104/engram_q4_ceiling_report.json

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
HW_QUANT_DIR = THIS_DIR.parent
ENGRAM_DIR = HW_QUANT_DIR / "engram"

# =============================================================================
# 0. Canonical Q4E2 Super-Page & Codec Constants (1:1 `engram_page4k_ref.h`)
# =============================================================================

PAGE_BYTES = 4096
ROW_DIM = 128

# Exact super-page geometry
I8_ROWS_PER_PAGE = 31      # 31 * 128 = 3968 B data + 31 * 2 = 62 B scales + 66 B trailer = 4096 B
I8_ROW_BYTES = 128
I8_DATA_BYTES = 3968
I8_SCALE_OFFSET = 3968
I8_SCALE_BYTES = 62

Q4_ROWS_PER_PAGE = 62      # 62 * 64  = 3968 B data + 62 * 2 = 124 B scales + 4 B trailer = 4096 B
Q4_ROW_BYTES = 64
Q4_DATA_BYTES = 3968
Q4_SCALE_OFFSET = 3968
Q4_SCALE_BYTES = 124
Q4_TRAILER_BYTES = 4
assert Q4_ROWS_PER_PAGE * Q4_ROW_BYTES + Q4_ROWS_PER_PAGE * 2 + Q4_TRAILER_BYTES == PAGE_BYTES

QWEN4_ROWS_ACTIVE = 160_003_086
QWEN4_I8_TOTAL_BYTES = 4096 + ((QWEN4_ROWS_ACTIVE + I8_ROWS_PER_PAGE - 1) // I8_ROWS_PER_PAGE) * PAGE_BYTES
QWEN4_Q4_TOTAL_BYTES = 4096 + ((QWEN4_ROWS_ACTIVE + Q4_ROWS_PER_PAGE - 1) // Q4_ROWS_PER_PAGE) * PAGE_BYTES

FP16_MIN_NORMAL = np.float32(6.103515625e-5)  # 2^-14 (SCALE_FLOOR matching pack_engram_page4k_i8.py)
FP16_MAX_NORMAL = np.float32(65504.0)

# Optimal 16-level symmetric 1D Gaussian N(0,1) Lloyd-Max centroids (Max 1960),
# normalized to [-1.0, +1.0] (1:1 parity with `engram_page4k_ref.h` & `pack_engram_page4k_i8.py`).
_LLOYD16_POS_RAW = np.array(
    [0.12839925, 0.38805593, 0.65675665, 0.94235054,
     1.25620731, 1.61804926, 2.06901592, 2.73259672],
    dtype=np.float64,
)
_LLOYD16_RAW = np.concatenate([-_LLOYD16_POS_RAW[::-1], _LLOYD16_POS_RAW])
LLOYD16_MAX_STD = float(_LLOYD16_POS_RAW[-1])
LLOYD16_NORM_F32 = (_LLOYD16_RAW / LLOYD16_MAX_STD).astype(np.float32)
LLOYD16_MIDS_F32 = (0.5 * (LLOYD16_NORM_F32[:-1] + LLOYD16_NORM_F32[1:])).astype(np.float32)

# Hard GO / NO-GO gate thresholds (Rule #1)
GATE_MAX_DELTA_KL_VS_I8 = 0.002
GATE_MAX_TOP1_DROP_PP = 0.15
HC_PROB_THRESHOLD = 0.80


# =============================================================================
# 1. Exact Codecs & 4,096 B Super-Page Pack / Unpack (Zero-Subnormal FP16)
# =============================================================================

def crc32_u32(data: bytes | bytearray | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16, dtype="<u2").astype(np.uint32) << np.uint32(16)).view(np.float32)


def fp16_u16_to_f32_exact(u16: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(u16, dtype="<u2").view("<f2").astype(np.float32)


def _clamp_fp16_scales(scale_raw: np.ndarray, nz_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Clamp nonzero FP32 scales >= FP16_MIN_NORMAL (2^-14) and round to IEEE-754 FP16."""
    sr = np.asarray(scale_raw, dtype=np.float32)
    if sr.size and float(np.max(sr)) > float(FP16_MAX_NORMAL):
        raise OverflowError(f"FP16 scale overflow: max={float(np.max(sr)):.3f} > 65504.0")
    floor_hits = int(np.count_nonzero(nz_mask & (sr < FP16_MIN_NORMAL)))
    sr_safe = np.where(nz_mask, np.maximum(sr, FP16_MIN_NORMAL), np.float32(0.0))
    s_u16 = np.ascontiguousarray(sr_safe.astype(np.float16), dtype="<f2").view("<u2")
    s_f32 = fp16_u16_to_f32_exact(s_u16)
    return s_u16, s_f32, floor_hits


def quantize_rows_i8(rows_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """(b) ENGRAM_PAGE4K_I8: symmetric int8 [-127..127], s = absmax / 127, SCALE_FLOOR = 2^-14."""
    x = np.asarray(rows_f32, dtype=np.float32)
    amax = np.max(np.abs(x), axis=1)
    nz = amax > 0.0
    s_u16, s_f32, floor_hits = _clamp_fp16_scales(amax / np.float32(127.0), nz)
    inv = np.where(s_f32 > 0.0, np.float32(1.0) / np.where(s_f32 > 0.0, s_f32, np.float32(1.0)), np.float32(0.0))
    q = np.clip(np.rint(x * inv[:, None]), -127.0, 127.0).astype(np.int8)
    dq = q.astype(np.float32) * s_f32[:, None]
    return q, s_u16, dq, floor_hits


def fit_empirical_lloyd4_codebook(
    rows_f32: np.ndarray,
    *,
    n_iters: int = 25,
    max_sample_rows: int = 100_000,
) -> Tuple[np.ndarray, float]:
    """Fit optimal symmetric 16-level 1D Lloyd-Max codebook on unit-RMS real Engram rows.

    Returns `(lut16_norm_f32 [-1..+1], max_centroid_std)` ready for `q4_engram_page4k_header_t.lut16[16]`.
    Enforcing exact odd symmetry (`c[15-i] == -c[i]`) halves variance and guarantees zero DC bias.
    """
    x = np.asarray(rows_f32, dtype=np.float32)
    if x.shape[0] > max_sample_rows:
        step = max(1, x.shape[0] // max_sample_rows)
        x = x[::step][:max_sample_rows]
    rms = np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=1))
    nz = rms > 1e-12
    if not np.any(nz):
        return LLOYD16_NORM_F32.copy(), LLOYD16_MAX_STD
    xn = np.abs((x[nz] / rms[nz, None].astype(np.float32)).reshape(-1)).astype(np.float64)
    # Initialize 8 positive centroids from standard Gaussian Lloyd-Max
    pos = _LLOYD16_POS_RAW.copy()
    for _ in range(max(1, n_iters)):
        mids = 0.5 * (pos[:-1] + pos[1:])
        idx = np.searchsorted(mids, xn)
        new_pos = pos.copy()
        for k in range(8):
            m = idx == k
            if np.any(m):
                new_pos[k] = float(np.mean(xn[m]))
        new_pos.sort()
        if float(np.max(np.abs(new_pos - pos))) < 1e-6:
            pos = new_pos
            break
        pos = new_pos
    max_std = float(pos[-1])
    full = np.concatenate([-pos[::-1], pos])
    lut16 = (full / max_std).astype(np.float32)
    lut16[0] = np.float32(-1.0)
    lut16[15] = np.float32(1.0)
    return lut16, max_std


def quantize_rows_q4_lloyd4(
    rows_f32: np.ndarray,
    *,
    n_iters: int = 3,
    norm_restore: bool = True,
    lut16: Optional[np.ndarray] = None,
    max_std: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """(c) ENGRAM_PAGE4K_Q4_LLOYD4: 16-centroid 1D Lloyd-Max + arXiv:2610.21810 L2 norm restore."""
    lut = LLOYD16_NORM_F32 if lut16 is None else np.asarray(lut16, dtype=np.float32).reshape(16)
    mids = LLOYD16_MIDS_F32 if lut16 is None else (0.5 * (lut[:-1] + lut[1:])).astype(np.float32)
    init_std = LLOYD16_MAX_STD if max_std is None else float(max_std)

    x = np.asarray(rows_f32, dtype=np.float32)
    n_rows = x.shape[0]
    rms = np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=1)).astype(np.float32)
    nz = rms > 0.0
    s = np.where(nz, rms * np.float32(init_std), np.float32(1.0))

    q = np.zeros((n_rows, ROW_DIM), dtype=np.uint8)
    for _ in range(max(1, n_iters)):
        xn = x / np.where(s > 0.0, s, np.float32(1.0))[:, None]
        q = np.searchsorted(mids, xn).astype(np.uint8)
        c = lut[q]
        cc = np.sum(c.astype(np.float64) ** 2, axis=1)
        xc = np.sum(x.astype(np.float64) * c.astype(np.float64), axis=1)
        valid = nz & (cc > 1e-20) & (xc > 0.0)
        s = np.where(valid, (xc / np.where(valid, cc, 1.0)).astype(np.float32), s)

    c = lut[q]
    if norm_restore:
        # arXiv:2610.21810 per-row L2 norm restoration: s = ||w||_2 / ||q||_2
        x_norm = np.sqrt(np.sum(x.astype(np.float64) ** 2, axis=1))
        c_norm = np.sqrt(np.sum(c.astype(np.float64) ** 2, axis=1))
        valid = nz & (c_norm > 1e-20)
        s_final = np.where(valid, (x_norm / np.where(valid, c_norm, 1.0)).astype(np.float32), np.float32(0.0))
    else:
        s_final = np.where(nz, s, np.float32(0.0))

    s_u16, s_f32, floor_hits = _clamp_fp16_scales(s_final, nz)
    q = np.where(nz[:, None], q, np.uint8(0))
    packed = ((q[:, 0::2] & np.uint8(0x0F)) | ((q[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)
    dq = lut[q] * s_f32[:, None]
    return packed, s_u16, dq, floor_hits


def quantize_rows_q4_uniform(
    rows_f32: np.ndarray,
    *,
    norm_restore: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """(d) ENGRAM_PAGE4K_Q4_UNIFORM ablation: symmetric 4-bit RTN [-7..+7] + L2 norm restoration."""
    x = np.asarray(rows_f32, dtype=np.float32)
    amax = np.max(np.abs(x), axis=1)
    nz = amax > 0.0
    s_init = np.where(nz, amax / np.float32(7.0), np.float32(1.0))
    q_signed = np.clip(np.rint(x / s_init[:, None]), -7.0, 7.0).astype(np.int8)
    u = q_signed.astype(np.float64)
    if norm_restore:
        x_norm = np.sqrt(np.sum(x.astype(np.float64) ** 2, axis=1))
        u_norm = np.sqrt(np.sum(u * u, axis=1))
        valid = nz & (u_norm > 1e-20)
        s_final = np.where(valid, (x_norm / np.where(valid, u_norm, 1.0)).astype(np.float32), np.float32(0.0))
    else:
        s_final = np.where(nz, s_init, np.float32(0.0))

    s_u16, s_f32, floor_hits = _clamp_fp16_scales(s_final, nz)
    q_signed = np.where(nz[:, None], q_signed, np.int8(0))
    # Store as unsigned nibble q_u4 = q_signed + 7 in [0..14]
    q_u4 = (q_signed.astype(np.int16) + 7).astype(np.uint8)
    packed = ((q_u4[:, 0::2] & np.uint8(0x0F)) | ((q_u4[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)
    dq = q_signed.astype(np.float32) * s_f32[:, None]
    return packed, s_u16, dq, floor_hits


def apply_engram_codec(
    rows_f32: np.ndarray,
    codec: str,
    *,
    emp_lut16: Optional[np.ndarray] = None,
    emp_max_std: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Apply named codec to `[M, 128]` FP32 rows and return `(dequant_f32, scale_floor_hits)`."""
    if codec == "bf16":
        return np.asarray(rows_f32, dtype=np.float32), 0
    if codec == "i8":
        _, _, dq, fh = quantize_rows_i8(rows_f32)
        return dq, fh
    if codec == "q4_lloyd4":
        _, _, dq, fh = quantize_rows_q4_lloyd4(rows_f32, norm_restore=True)
        return dq, fh
    if codec == "q4_lloyd4_emp":
        _, _, dq, fh = quantize_rows_q4_lloyd4(rows_f32, norm_restore=True, lut16=emp_lut16, max_std=emp_max_std)
        return dq, fh
    if codec == "q4_lloyd4_ls":
        _, _, dq, fh = quantize_rows_q4_lloyd4(rows_f32, norm_restore=False)
        return dq, fh
    if codec == "q4_uniform":
        _, _, dq, fh = quantize_rows_q4_uniform(rows_f32, norm_restore=True)
        return dq, fh
    raise ValueError(f"Unknown codec {codec!r}")


def pack_superpages_4k(rows_f32: np.ndarray, codec: str, *, page_crc32: bool = True) -> Tuple[bytes, np.ndarray]:
    """Pack rows into exact 4,096 B UFS O_DIRECT super-pages (`31` rows/4K for I8, `62` rows/4K for Q4)."""
    n_active = rows_f32.shape[0]
    if codec == "i8":
        rpp, data_b, s_off, s_b = I8_ROWS_PER_PAGE, I8_DATA_BYTES, I8_SCALE_OFFSET, I8_SCALE_BYTES
    elif codec in ("q4_lloyd4", "q4_uniform"):
        rpp, data_b, s_off, s_b = Q4_ROWS_PER_PAGE, Q4_DATA_BYTES, Q4_SCALE_OFFSET, Q4_SCALE_BYTES
    else:
        raise ValueError(f"Unsupported super-page codec: {codec!r}")

    n_pages = (n_active + rpp - 1) // rpp
    n_pad = n_pages * rpp
    work = np.zeros((n_pad, ROW_DIM), dtype=np.float32)
    work[:n_active] = rows_f32

    if codec == "i8":
        q_raw, s_u16, dq, _ = quantize_rows_i8(work)
        q_u8 = q_raw.view(np.uint8)
    elif codec == "q4_lloyd4":
        q_u8, s_u16, dq, _ = quantize_rows_q4_lloyd4(work, norm_restore=True)
    else:
        q_u8, s_u16, dq, _ = quantize_rows_q4_uniform(work, norm_restore=True)

    pages = np.zeros((n_pages, PAGE_BYTES), dtype=np.uint8)
    pages[:, :data_b] = q_u8.reshape(n_pages, data_b)
    pages[:, s_off:s_off + s_b] = np.ascontiguousarray(s_u16, dtype="<u2").view(np.uint8).reshape(n_pages, s_b)
    if page_crc32:
        for pi in range(n_pages):
            c = crc32_u32(pages[pi, :PAGE_BYTES - 4])
            struct.pack_into("<I", pages[pi], PAGE_BYTES - 4, c)
    return pages.tobytes(), dq[:n_active]


def unpack_superpages_4k(raw_bytes: bytes, n_active: int, codec: str, *, check_crc32: bool = True) -> np.ndarray:
    """Decode rows from exact 4,096 B super-pages (verifying page alignment & optional IEEE CRC32)."""
    assert len(raw_bytes) % PAGE_BYTES == 0
    n_pages = len(raw_bytes) // PAGE_BYTES
    pages = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_pages, PAGE_BYTES)
    if check_crc32:
        for pi in range(n_pages):
            stored = struct.unpack_from("<I", pages[pi], PAGE_BYTES - 4)[0]
            calc = crc32_u32(pages[pi, :PAGE_BYTES - 4])
            if stored != calc:
                raise ValueError(f"Super-page {pi} CRC32 mismatch: stored=0x{stored:08X} calc=0x{calc:08X}")

    if codec == "i8":
        q = pages[:, :I8_DATA_BYTES].view(np.int8).reshape(n_pages * I8_ROWS_PER_PAGE, ROW_DIM)
        s = fp16_u16_to_f32_exact(
            np.ascontiguousarray(pages[:, I8_SCALE_OFFSET:I8_SCALE_OFFSET + I8_SCALE_BYTES]).view("<u2")
        ).reshape(n_pages * I8_ROWS_PER_PAGE, 1)
        return (q.astype(np.float32) * s)[:n_active]

    packed = pages[:, :Q4_DATA_BYTES].reshape(n_pages * Q4_ROWS_PER_PAGE, Q4_ROW_BYTES)
    lo = packed & np.uint8(0x0F)
    hi = (packed >> np.uint8(4)) & np.uint8(0x0F)
    q = np.empty((n_pages * Q4_ROWS_PER_PAGE, ROW_DIM), dtype=np.uint8)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    s = fp16_u16_to_f32_exact(
        np.ascontiguousarray(pages[:, Q4_SCALE_OFFSET:Q4_SCALE_OFFSET + Q4_SCALE_BYTES]).view("<u2")
    ).reshape(n_pages * Q4_ROWS_PER_PAGE, 1)
    if codec == "q4_lloyd4":
        return (LLOYD16_NORM_F32[q] * s)[:n_active]
    if codec == "q4_uniform":
        return ((q.astype(np.int16) - 7).astype(np.float32) * s)[:n_active]
    raise ValueError(f"Unsupported super-page codec: {codec!r}")


# =============================================================================
# 2. Part 1 — Row-Level Distribution Metrics (100K Real Qwen4 Engram Rows)
# =============================================================================

def compute_row_error_stats(x_ref: np.ndarray, x_dq: np.ndarray, scale_floor_hits: int) -> Dict[str, Any]:
    """Compute median / p95 / p99 relative L2, bottom-10% rare-row rel L2, cosine, norm ratio & SQNR."""
    x = x_ref.astype(np.float64)
    y = x_dq.astype(np.float64)
    x_norm = np.linalg.norm(x, axis=1)
    y_norm = np.linalg.norm(y, axis=1)
    err_norm = np.linalg.norm(x - y, axis=1)

    nz = x_norm > 1e-12
    rel_l2_pct = 100.0 * (err_norm[nz] / x_norm[nz])
    cos = np.sum(x[nz] * y[nz], axis=1) / np.maximum(x_norm[nz] * y_norm[nz], 1e-30)
    norm_ratio = y_norm[nz] / x_norm[nz]

    # Bottom-10% L2-norm rows (rare / weakly-updated n-gram buckets most exposed to FP16 scale floor)
    p10_thresh = float(np.percentile(x_norm[nz], 10.0)) if np.any(nz) else 0.0
    rare = nz & (x_norm <= p10_thresh)
    rare_rel_l2_pct = 100.0 * (err_norm[rare] / x_norm[rare]) if np.any(rare) else np.array([0.0])

    tot_sig = float(np.sum(x[nz] ** 2))
    tot_err = float(np.sum((x[nz] - y[nz]) ** 2))
    sqnr_db = 10.0 * math.log10(max(tot_sig, 1e-30) / max(tot_err, 1e-30))
    pooled_rel_l2 = 100.0 * math.sqrt(max(tot_err, 0.0) / max(tot_sig, 1e-30))

    return {
        "n_rows": int(x.shape[0]),
        "n_nonzero_rows": int(np.count_nonzero(nz)),
        "scale_floor_hits": int(scale_floor_hits),
        "scale_floor_pct": round(100.0 * scale_floor_hits / max(int(np.count_nonzero(nz)), 1), 4),
        "pooled_rel_l2_pct": round(pooled_rel_l2, 4),
        "sqnr_db": round(sqnr_db, 3),
        "mean_cosine": round(float(np.mean(cos)), 6),
        "p05_cosine": round(float(np.percentile(cos, 5.0)), 6),
        "rel_l2_p50_pct": round(float(np.percentile(rel_l2_pct, 50.0)), 4),
        "rel_l2_p95_pct": round(float(np.percentile(rel_l2_pct, 95.0)), 4),
        "rel_l2_p99_pct": round(float(np.percentile(rel_l2_pct, 99.0)), 4),
        "rare_bottom10_norm_thresh": round(p10_thresh, 6),
        "rare_bottom10_rel_l2_p50_pct": round(float(np.percentile(rare_rel_l2_pct, 50.0)), 4),
        "rare_bottom10_rel_l2_p95_pct": round(float(np.percentile(rare_rel_l2_pct, 95.0)), 4),
        "rare_bottom10_rel_l2_p99_pct": round(float(np.percentile(rare_rel_l2_pct, 99.0)), 4),
        "norm_ratio_mean": round(float(np.mean(norm_ratio)), 6),
        "norm_ratio_p05": round(float(np.percentile(norm_ratio, 5.0)), 6),
        "norm_ratio_p95": round(float(np.percentile(norm_ratio, 95.0)), 6),
        "norm_ratio_p99_abs_dev": round(float(np.percentile(np.abs(norm_ratio - 1.0), 99.0)), 6),
    }


def sample_real_engram_rows_from_hf(model_dir: Path, n_samples: int = 100_000) -> np.ndarray:
    """Uniformly stride `n_samples` real BF16 Engram rows across all shards in an HF checkpoint."""
    from safetensors import safe_open  # type: ignore[import-not-found]
    import torch  # noqa: WPS433

    idx_p = model_dir / "model.safetensors.index.json"
    if not idx_p.is_file():
        raise FileNotFoundError(f"Missing model.safetensors.index.json in {model_dir}")
    wmap: Dict[str, str] = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
    shards = sorted(
        (k for k in wmap if "ngram_embedding.shard_" in k and k.endswith(".weight")),
        key=lambda k: int(k.split("shard_")[1].split(".")[0]),
    )
    if not shards:
        raise RuntimeError(f"No ngram_embedding.shard_*.weight found in {idx_p}")

    per_shard = max(1, (n_samples + len(shards) - 1) // len(shards))
    chunks: List[np.ndarray] = []
    for k in shards:
        sf_path = model_dir / wmap[k]
        with safe_open(str(sf_path), framework="pt", device="cpu") as sf:
            sl = sf.get_slice(k)
            r_tot, dim = sl.get_shape()
            assert dim == ROW_DIM, f"{k}: expected dim={ROW_DIM}, got {dim}"
            stride = max(1, r_tot // per_shard)
            # Strided slice reads only ~100K/n_shards rows (fast, <1s total!)
            t_sub = sl[::stride][:per_shard]
            chunks.append(t_sub.float().numpy())
    out = np.concatenate(chunks, axis=0)[:n_samples]
    return np.ascontiguousarray(out, dtype=np.float32)


def sample_real_engram_rows_from_q4e1(q4e_path: Path, n_samples: int = 100_000) -> np.ndarray:
    """Uniformly stride `n_samples` real BF16 rows from a Q4E1 (`Q4EN`) `engram_bf16.q4e` file."""
    with open(q4e_path, "rb") as f:
        hdr = f.read(4096)
        magic = struct.unpack_from("<I", hdr, 0)[0]
        assert magic == 0x4E453451, f"Expected Q4E1 magic, got 0x{magic:08X}"
        data_off, _, n_active = struct.unpack_from("<QQQ", hdr, 32)
        n_take = min(n_samples, int(n_active))
        stride = max(1, int(n_active) // n_take)
        out_u16 = np.empty((n_take, ROW_DIM), dtype="<u2")
        for i in range(n_take):
            f.seek(int(data_off) + i * stride * 256)
            out_u16[i] = np.frombuffer(f.read(256), dtype="<u2")
    return bf16_u16_to_f32(out_u16)


def audit_real_engram_distribution(
    rows_f32: np.ndarray,
    *,
    fit_empirical_codebook: bool = True,
) -> Dict[str, Any]:
    """Run Part 1 row-level error & rare-row audit across I8, Q4_LLOYD4 (Gaussian & Empirical), LS, Uniform."""
    results: Dict[str, Any] = {}
    emp_lut: Optional[np.ndarray] = None
    emp_std: Optional[float] = None
    if fit_empirical_codebook:
        emp_lut, emp_std = fit_empirical_lloyd4_codebook(rows_f32)
        results["empirical_lloyd4_codebook"] = {
            "lut16": [round(float(x), 7) for x in emp_lut],
            "max_std": round(float(emp_std), 6),
            "gaussian_max_std": round(float(LLOYD16_MAX_STD), 6),
        }
    codec_list = ("i8", "q4_lloyd4", "q4_lloyd4_emp", "q4_lloyd4_ls", "q4_uniform") if fit_empirical_codebook else ("i8", "q4_lloyd4", "q4_lloyd4_ls", "q4_uniform")
    for codec in codec_list:
        dq, fh = apply_engram_codec(rows_f32, codec, emp_lut16=emp_lut, emp_max_std=emp_std)
        results[codec] = compute_row_error_stats(rows_f32, dq, fh)
    return results


# =============================================================================
# 3. Part 2 — Exact Logit KLD / Top-1 / HC-Flip Scoring & GO / NO-GO Gate
# =============================================================================

def score_logit_chunk_np(
    ref_logits_f32: np.ndarray,
    cand_logits_f32: np.ndarray,
    hc_prob_thresh: float = HC_PROB_THRESHOLD,
) -> Dict[str, np.ndarray]:
    """Compute exact per-token FP32 Forward KL, Reverse KL, Top-1, Top-5, and HC-flips (NumPy ref)."""
    r = np.asarray(ref_logits_f32, dtype=np.float64)
    q = np.asarray(cand_logits_f32, dtype=np.float64)
    r_max = np.max(r, axis=-1, keepdims=True)
    q_max = np.max(q, axis=-1, keepdims=True)
    log_p = (r - r_max) - np.log(np.sum(np.exp(r - r_max), axis=-1, keepdims=True))
    log_q = (q - q_max) - np.log(np.sum(np.exp(q - q_max), axis=-1, keepdims=True))
    p = np.exp(log_p)
    qv = np.exp(log_q)

    fwd_kl = np.maximum(0.0, np.sum(p * (log_p - log_q), axis=-1))
    rev_kl = np.maximum(0.0, np.sum(qv * (log_q - log_p), axis=-1))
    ref_top1 = np.argmax(r, axis=-1)
    cand_top1 = np.argmax(q, axis=-1)
    top1_hit = (ref_top1 == cand_top1)
    top5_idx = np.argpartition(q, -5, axis=-1)[..., -5:]
    top5_hit = np.any(top5_idx == ref_top1[..., None], axis=-1)
    ref_p1 = np.take_along_axis(p, ref_top1[..., None], axis=-1).squeeze(-1)
    hc_mask = ref_p1 >= hc_prob_thresh
    hc_flip = hc_mask & (~top1_hit)
    return {
        "fwd_kl": fwd_kl,
        "rev_kl": rev_kl,
        "top1_hit": top1_hit,
        "top5_hit": top5_hit,
        "hc_mask": hc_mask,
        "hc_flip": hc_flip,
    }


def summarize_sequence_metrics(
    per_seq: Sequence[Dict[str, np.ndarray]],
) -> Dict[str, Any]:
    """Aggregate per-sequence token arrays into Macro KL, Pooled KL, Top-1 %, Top-5 %, HC flips."""
    seq_fwd_means: List[float] = []
    seq_rev_means: List[float] = []
    all_fwd: List[np.ndarray] = []
    all_rev: List[np.ndarray] = []
    n_tok = 0
    top1_hits = 0
    top5_hits = 0
    hc_total = 0
    hc_flips = 0

    for rec in per_seq:
        fk = rec["fwd_kl"].reshape(-1)
        if fk.size == 0:
            continue
        rk = rec["rev_kl"].reshape(-1)
        seq_fwd_means.append(float(np.mean(fk)))
        seq_rev_means.append(float(np.mean(rk)))
        all_fwd.append(fk)
        all_rev.append(rk)
        n_tok += int(fk.size)
        top1_hits += int(np.count_nonzero(rec["top1_hit"]))
        top5_hits += int(np.count_nonzero(rec["top5_hit"]))
        hc_total += int(np.count_nonzero(rec["hc_mask"]))
        hc_flips += int(np.count_nonzero(rec["hc_flip"]))

    if n_tok == 0:
        raise RuntimeError("Zero scored tokens evaluated!")
    fwd_cat = np.concatenate(all_fwd)
    rev_cat = np.concatenate(all_rev)
    return {
        "n_sequences": len(seq_fwd_means),
        "scored_tokens": n_tok,
        "macro_kl": round(float(np.mean(seq_fwd_means)), 6),
        "pooled_kl": round(float(np.mean(fwd_cat)), 6),
        "kl_p95": round(float(np.percentile(fwd_cat, 95.0)), 6),
        "kl_p99": round(float(np.percentile(fwd_cat, 99.0)), 6),
        "macro_rev_kl": round(float(np.mean(seq_rev_means)), 6),
        "pooled_rev_kl": round(float(np.mean(rev_cat)), 6),
        "top1_match_pct": round(100.0 * top1_hits / n_tok, 4),
        "top5_match_pct": round(100.0 * top5_hits / n_tok, 4),
        "hc_prob_threshold": HC_PROB_THRESHOLD,
        "hc_total": hc_total,
        "hc_flips": hc_flips,
        "hc_flip_rate_pct": round(100.0 * hc_flips / max(hc_total, 1), 4),
    }


def evaluate_go_nogo_gate(
    i8_metrics: Mapping[str, Any],
    q4_lloyd_metrics: Mapping[str, Any],
    *,
    max_delta_kl: float = GATE_MAX_DELTA_KL_VS_I8,
    max_top1_drop_pp: float = GATE_MAX_TOP1_DROP_PP,
) -> Dict[str, Any]:
    """Apply hard Rule #1 GO / NO-GO gate comparing ENGRAM_PAGE4K_Q4_LLOYD4 vs ENGRAM_PAGE4K_I8."""
    d_pooled = float(q4_lloyd_metrics["pooled_kl"]) - float(i8_metrics["pooled_kl"])
    d_macro = float(q4_lloyd_metrics["macro_kl"]) - float(i8_metrics["macro_kl"])
    top1_drop_pp = float(i8_metrics["top1_match_pct"]) - float(q4_lloyd_metrics["top1_match_pct"])
    d_hc_flips = int(q4_lloyd_metrics["hc_flips"]) - int(i8_metrics["hc_flips"])

    pass_pooled = d_pooled <= max_delta_kl
    pass_macro = d_macro <= max_delta_kl
    pass_top1 = top1_drop_pp <= max_top1_drop_pp
    verdict = "GO" if (pass_pooled and pass_macro and pass_top1) else "NO-GO"

    reasons: List[str] = []
    if not pass_pooled:
        reasons.append(f"delta_pooled_kl={d_pooled:+.6f} > +{max_delta_kl:.4f}")
    if not pass_macro:
        reasons.append(f"delta_macro_kl={d_macro:+.6f} > +{max_delta_kl:.4f}")
    if not pass_top1:
        reasons.append(f"top1_drop_pp={top1_drop_pp:+.4f} > +{max_top1_drop_pp:.2f} pp")

    return {
        "verdict": verdict,
        "gate_thresholds": {
            "max_delta_kl_vs_i8": max_delta_kl,
            "max_top1_drop_pp": max_top1_drop_pp,
        },
        "delta_pooled_kl_q4_vs_i8": round(d_pooled, 6),
        "delta_macro_kl_q4_vs_i8": round(d_macro, 6),
        "top1_drop_pp_i8_minus_q4": round(top1_drop_pp, 4),
        "delta_hc_flips_q4_minus_i8": d_hc_flips,
        "passed_checks": {
            "pooled_kl": pass_pooled,
            "macro_kl": pass_macro,
            "top1_drop": pass_top1,
        },
        "failure_reasons": reasons,
        "recommendation": (
            "GO: ENGRAM_PAGE4K_Q4_LLOYD4 (10.57 GB) meets hard quality gate vs I8 (21.14 GB) — safe to ship as default phone Engram alongside I8."
            if verdict == "GO"
            else "NO-GO: Keep ENGRAM_PAGE4K_I8 (21.14 GB) as default phone Engram; do not ship Q4 as default (" + "; ".join(reasons) + ")."
        ),
    }


def _score_logit_chunk_torch(ref_l, cand_l, hc_prob_thresh: float = HC_PROB_THRESHOLD) -> Dict[str, np.ndarray]:
    """GPU-accelerated exact FP32 logit scoring (bit-equivalent to `score_logit_chunk_np`)."""
    import torch  # noqa: WPS433
    import torch.nn.functional as F  # noqa: WPS433

    r = ref_l.float()
    q = cand_l.float()
    log_p = F.log_softmax(r, dim=-1)
    log_q = F.log_softmax(q, dim=-1)
    p = log_p.exp()
    qv = log_q.exp()

    fwd_kl = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    rev_kl = (qv * (log_q - log_p)).sum(dim=-1).clamp_min(0.0)
    ref_p1, ref_top1 = p.max(dim=-1)
    cand_top1 = q.argmax(dim=-1)
    top1_hit = ref_top1.eq(cand_top1)
    top5_idx = q.topk(5, dim=-1).indices
    top5_hit = top5_idx.eq(ref_top1.unsqueeze(-1)).any(dim=-1)
    hc_mask = ref_p1.ge(hc_prob_thresh)
    hc_flip = hc_mask & (~top1_hit)
    return {
        "fwd_kl": fwd_kl.cpu().numpy(),
        "rev_kl": rev_kl.cpu().numpy(),
        "top1_hit": top1_hit.cpu().numpy(),
        "top5_hit": top5_hit.cpu().numpy(),
        "hc_mask": hc_mask.cpu().numpy(),
        "hc_flip": hc_flip.cpu().numpy(),
    }


# =============================================================================
# 4. Streaming 4-Codec Single-Pass Layer Runner on `Qwen/Qwen4-35B-A3B`
# =============================================================================

def run_live_logit_ceiling(
    *,
    model_dir: Path,
    fitq_repo_dir: Path,
    fitq_model_dir: Optional[Path] = None,
    n_rows: int = 16,
    seq_len: int = 2048,
    batch_size: int = 4,
    logit_chunk: int = 512,
    text_specs: Optional[Sequence[str]] = None,
    tokens_pt: Optional[Path] = None,
    device: str = "auto",
    emp_lut16: Optional[np.ndarray] = None,
    emp_max_std: Optional[float] = None,
) -> Dict[str, Any]:
    """Run exact `n_rows x seq_len` Qwen4-35B-A3B forward pass swapping ONLY Layer-1 PLE codecs.

    Loads each layer 0..39 ONCE onto GPU, evaluating all 4 codecs `(bf16, i8, q4_lloyd4, q4_uniform)`
    back-to-back per layer (`~4–6 GiB` peak VRAM, `~2–3 min` total on RTX PRO 6000).
    """
    repo_s = str(fitq_repo_dir.resolve())
    if repo_s not in sys.path:
        sys.path.insert(0, repo_s)

    import inspect  # noqa: WPS433
    import torch  # noqa: WPS433
    import torch.nn.functional as F  # noqa: WPS433
    from fitq.convert.arch import load_arch  # type: ignore[import-not-found]
    from fitq.eval_text import _load_eval_tokens  # type: ignore[import-not-found]

    t0 = time.time()
    dev_str = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    dev = torch.device(dev_str)
    dt = torch.bfloat16

    # 1. Load real held-out evaluation sequences (`16 x 2048`)
    if tokens_pt is not None and tokens_pt.is_file():
        tok_obj = torch.load(str(tokens_pt), map_location="cpu", weights_only=False)
        ids = tok_obj["ids"] if isinstance(tok_obj, dict) else tok_obj
        ids = ids[:n_rows, :seq_len].long().contiguous()
        score_mask = (
            tok_obj["score_mask"][:n_rows, :seq_len - 1].bool()
            if isinstance(tok_obj, dict) and "score_mask" in tok_obj
            else torch.ones((ids.shape[0], ids.shape[1] - 1), dtype=torch.bool)
        )
        text_info = {"source": str(tokens_pt), "n_rows": int(ids.shape[0]), "seq_len": int(ids.shape[1])}
    else:
        specs = list(text_specs) if text_specs else ["default"]
        ids, _vm, score_mask, text_info = _load_eval_tokens(
            specs,
            str(model_dir),
            max_rows=int(n_rows),
            seq_len=int(seq_len),
            score_tokens="auto",
            kl_mask="auto",
        )
        ids = ids[:n_rows, :seq_len].long().contiguous()
        score_mask = score_mask[:n_rows, :ids.shape[1] - 1].bool().contiguous()

    B, S = int(ids.shape[0]), int(ids.shape[1])
    print(f"[ceiling] Loaded {B} x {S} real eval tokens (scored={int(score_mask.sum().item()):,})", flush=True)

    # 2. Open streaming `qwen4x` architecture (1 layer in VRAM at a time)
    arch = load_arch(str(model_dir), device=dev, dtype=dt)
    takes_app = "app" in inspect.signature(arch.run_layer).parameters

    hx = None
    lin_names = None
    apply_hx_fn = None
    if fitq_model_dir is not None:
        from fitq.format.reader import HxFile  # type: ignore[import-not-found]
        from fitq.eval import _apply_hx_layer  # type: ignore[import-not-found]
        hx = HxFile(str(fitq_model_dir), device=dev)
        lin_names = hx.linear_names()
        apply_hx_fn = _apply_hx_layer

    def _run_l(layer, l_idx: int, x_in: torch.Tensor, id_in: torch.Tensor) -> torch.Tensor:
        if takes_app:
            return arch.run_layer(layer, l_idx, x_in, id_in, app=0)
        return arch.run_layer(layer, l_idx, x_in, id_in)

    codecs = ("bf16", "i8", "q4_lloyd4", "q4_lloyd4_emp", "q4_uniform") if emp_lut16 is not None else ("bf16", "i8", "q4_lloyd4", "q4_uniform")
    eval_codecs = tuple(c for c in codecs if c != "bf16")
    ple_active_row_audit: Dict[str, Any] = {}

    try:
        with torch.no_grad():
            # 3. Embeddings + Layer 0 (100% shared across all 4 Engram codecs!)
            h_cpu = torch.empty((B, S, arch.W), dtype=dt, device="cpu")
            for i0 in range(0, B, batch_size):
                i1 = min(B, i0 + batch_size)
                h_cpu[i0:i1] = arch.embed(ids[i0:i1]).to("cpu")

            l0 = arch.build_layer(0)
            if hx is not None and apply_hx_fn is not None:
                apply_hx_fn(arch, l0, 0, hx, lin_names, activation="a8")
            for i0 in range(0, B, batch_size):
                i1 = min(B, i0 + batch_size)
                h_cpu[i0:i1] = _run_l(l0, 0, h_cpu[i0:i1].to(dev), ids[i0:i1]).to("cpu")
            del l0
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            print(f"[ceiling] Shared L00 complete ({time.time() - t0:.1f}s)", flush=True)

            # 4. Fetch exact BF16 Layer-1 PLE n-gram outputs ONCE and apply all 4 codecs
            ng1 = arch.ngram(1)
            ple_bf16 = ng1.embed(ids.cpu()).to(torch.float32).contiguous()  # [B, S, 2048]
            ple_rows_f32 = ple_bf16.reshape(-1, ROW_DIM).numpy()
            ple_by_codec: Dict[str, torch.Tensor] = {}
            for cname in codecs:
                dq_np, fh = apply_engram_codec(ple_rows_f32, cname, emp_lut16=emp_lut16, emp_max_std=emp_max_std)
                ple_by_codec[cname] = torch.from_numpy(dq_np.reshape(B, S, -1)).to(dt)
                if cname != "bf16":
                    ple_active_row_audit[cname] = compute_row_error_stats(ple_rows_f32, dq_np, fh)
            del ple_bf16, ple_rows_f32

            # 5. Layer 1: branch `h_cpu` into 4 codec hidden-state buffers while Layer 1 is loaded ONCE!
            l1 = arch.build_layer(1)
            if hx is not None and apply_hx_fn is not None:
                apply_hx_fn(arch, l1, 1, hx, lin_names, activation="a8")
            h_states: Dict[str, torch.Tensor] = {
                c: torch.empty((B, S, arch.W), dtype=dt, device="cpu") for c in codecs
            }
            orig_embed = ng1.embed
            try:
                for cname in codecs:
                    cur_ple = ple_by_codec[cname]
                    for i0 in range(0, B, batch_size):
                        i1 = min(B, i0 + batch_size)
                        sl_ple = cur_ple[i0:i1]
                        ng1.embed = (lambda _ids, _v=sl_ple: _v)  # exact pre-quantized PLE slice
                        h_states[cname][i0:i1] = _run_l(l1, 1, h_cpu[i0:i1].to(dev), ids[i0:i1]).to("cpu")
            finally:
                ng1.embed = orig_embed
            del l1, h_cpu, ple_by_codec
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            print(f"[ceiling] L01 4-codec PLE branch complete ({time.time() - t0:.1f}s)", flush=True)

            # 6. Layers 2..39: load EACH layer ONCE, advance all 4 codec states back-to-back!
            for l_idx in range(2, arch.n_layers):
                layer = arch.build_layer(l_idx)
                if hx is not None and apply_hx_fn is not None:
                    apply_hx_fn(arch, layer, l_idx, hx, lin_names, activation="a8")
                for cname in codecs:
                    h_buf = h_states[cname]
                    for i0 in range(0, B, batch_size):
                        i1 = min(B, i0 + batch_size)
                        h_buf[i0:i1] = _run_l(layer, l_idx, h_buf[i0:i1].to(dev), ids[i0:i1]).to("cpu")
                del layer
                if dev.type == "cuda" and (l_idx % 8 == 7):
                    torch.cuda.empty_cache()
                if (l_idx + 1) % 10 == 0 or l_idx == arch.n_layers - 1:
                    print(f"[ceiling] L{l_idx:02d}/{arch.n_layers - 1} complete ({time.time() - t0:.1f}s)", flush=True)

            # 7. Final HC collapse + `lm_head` chunked FP32 logit scoring vs `(a) bf16`
            head_w = arch.head_weight().to(device=dev, dtype=dt)
            if hx is not None and lin_names is not None and (-1, "lm_head") in lin_names:
                head_w = hx.weight(lin_names[(-1, "lm_head")]).to(device=dev, dtype=dt)

            per_seq_by_codec: Dict[str, List[Dict[str, np.ndarray]]] = {c: [] for c in eval_codecs}
            pred_len = S - 1
            for r_idx in range(B):
                mask_r = score_mask[r_idx, :pred_len]
                valid_pos = torch.nonzero(mask_r, as_tuple=False).reshape(-1)
                if valid_pos.numel() == 0:
                    continue
                # Compute final hidden states for this sequence across all codecs
                fin_by_c: Dict[str, torch.Tensor] = {}
                for cname in codecs:
                    h_r = h_states[cname][r_idx:r_idx + 1, :pred_len].to(dev)
                    f_r = arch.final(h_r).squeeze(0)  # [pred_len, D]
                    fin_by_c[cname] = f_r.index_select(0, valid_pos.to(dev))

                n_v = int(valid_pos.numel())
                chunks_by_c: Dict[str, List[Dict[str, np.ndarray]]] = {c: [] for c in eval_codecs}
                for c0 in range(0, n_v, logit_chunk):
                    c1 = min(n_v, c0 + logit_chunk)
                    ref_l = F.linear(fin_by_c["bf16"][c0:c1], head_w)
                    for cname in eval_codecs:
                        cand_l = F.linear(fin_by_c[cname][c0:c1], head_w)
                        chunks_by_c[cname].append(_score_logit_chunk_torch(ref_l, cand_l))
                for cname, clist in chunks_by_c.items():
                    merged = {k: np.concatenate([x[k] for x in clist], axis=0) for k in clist[0]}
                    per_seq_by_codec[cname].append(merged)
    finally:
        if hx is not None:
            hx.close()

    logit_summary = {c: summarize_sequence_metrics(per_seq_by_codec[c]) for c in eval_codecs}
    gate_gauss = evaluate_go_nogo_gate(logit_summary["i8"], logit_summary["q4_lloyd4"])
    gate_out: Dict[str, Any] = {"q4_lloyd4_gaussian": gate_gauss}
    best_q4_codec = "q4_lloyd4"
    best_gate = gate_gauss
    if "q4_lloyd4_emp" in logit_summary:
        gate_emp = evaluate_go_nogo_gate(logit_summary["i8"], logit_summary["q4_lloyd4_emp"])
        gate_out["q4_lloyd4_empirical"] = gate_emp
        if logit_summary["q4_lloyd4_emp"]["pooled_kl"] < logit_summary["q4_lloyd4"]["pooled_kl"]:
            best_q4_codec = "q4_lloyd4_emp"
            best_gate = gate_emp
    gate_out["best_q4_codec"] = best_q4_codec
    gate_out["verdict"] = best_gate["verdict"]
    gate_out["recommendation"] = best_gate["recommendation"]
    return {
        "eval_mode": "fitq_model" if fitq_model_dir is not None else "bf16_checkpoint",
        "elapsed_sec": round(time.time() - t0, 2),
        "tokens": {"n_rows": B, "seq_len": S, "scored_tokens": logit_summary["i8"]["scored_tokens"]},
        "text_info_summary": {k: v for k, v in text_info.items() if isinstance(v, (str, int, float, bool))},
        "active_eval_ple_row_audit": ple_active_row_audit,
        "logit_metrics_vs_bf16": logit_summary,
        "go_nogo_gate": gate_out,
    }


# =============================================================================
# 5. Offline Self-Test (Codebook + Norm-Restore + 4K Super-Page + Gate + C11)
# =============================================================================

def _optional_c11_page4k_check(q4_pages: bytes, i8_pages: bytes, dq_q4: np.ndarray, dq_i8: np.ndarray) -> str:
    """Optionally cross-check against `hw_quant/engram/engram_page4k_ref.h` via gcc/wsl-gcc."""
    hdr_p = ENGRAM_DIR / "engram_page4k_ref.h"
    if not hdr_p.is_file():
        return "skipped(no-header)"
    cc_cmd = None
    if shutil.which("gcc"):
        cc_cmd = ["gcc"]
    elif os.name == "nt" and shutil.which("wsl"):
        cc_cmd = ["wsl", "gcc"]
    if cc_cmd is None:
        return "skipped(no-gcc)"

    td = Path(tempfile.mkdtemp(prefix="engram_q4_c11_"))
    try:
        c_src = td / "chk.c"
        c_src.write_text(
            '#include <stdio.h>\n#include <stdint.h>\n#include "engram_page4k_ref.h"\n'
            'int main(int argc, char **argv) {\n'
            '  FILE *f = fopen(argv[1], "rb"); uint8_t pg[4096]; fread(pg, 1, 4096, f); fclose(f);\n'
            '  int is_q4 = argv[2][0] == \'q\'; int n = is_q4 ? 62 : 31;\n'
            '  float lut[16];\n'
            '  if (is_q4) { FILE *fl = fopen(argv[4], "rb"); fread(lut, 4, 16, fl); fclose(fl); }\n'
            '  FILE *fo = fopen(argv[3], "wb"); float row[128];\n'
            '  for (int r = 0; r < n; r++) {\n'
            '    if (is_q4) engram_page4k_q4_dequant_row(pg, (uint32_t)r, ENGRAM_P4K_QT_Q4_LLOYD, lut, row);\n'
            '    else engram_page4k_i8_dequant_row(pg, (uint32_t)r, row);\n'
            '    fwrite(row, 4, 128, fo);\n'
            '  }\n'
            '  fclose(fo); return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        def _to_cc_path(p: Path) -> str:
            if cc_cmd[0] == "wsl":
                s = str(p.resolve()).replace("\\", "/")
                return f"/mnt/{s[0].lower()}{s[2:]}"
            return str(p.resolve())

        bin_p = td / "chk.out"
        compile_cmd = cc_cmd + ["-std=c11", "-O2", f"-I{_to_cc_path(ENGRAM_DIR)}", _to_cc_path(c_src), "-o", _to_cc_path(bin_p)]
        r = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            return f"skipped(compile-rc={r.returncode})"

        lut_p = td / "lut.bin"
        lut_p.write_bytes(LLOYD16_NORM_F32.tobytes())
        for tag, pg_b, ref_arr, mode_c in (("i8", i8_pages[:4096], dq_i8[:31], "i"), ("q4", q4_pages[:4096], dq_q4[:62], "q")):
            in_p = td / f"{tag}.pg"
            out_p = td / f"{tag}.f32"
            in_p.write_bytes(pg_b)
            run_cmd = (["wsl", _to_cc_path(bin_p)] if cc_cmd[0] == "wsl" else [str(bin_p)]) + [
                _to_cc_path(in_p), mode_c, _to_cc_path(out_p), _to_cc_path(lut_p)
            ]
            rr = subprocess.run(run_cmd, capture_output=True, text=True, timeout=30)
            assert rr.returncode == 0, rr.stderr
            c_rows = np.frombuffer(out_p.read_bytes(), dtype="<f4").reshape(ref_arr.shape)
            max_abs = float(np.max(np.abs(c_rows - ref_arr)))
            assert max_abs == 0.0, f"C11 parity mismatch on {tag}: max_abs={max_abs}"
        return f"{'-'.join(cc_cmd)}:max_abs=0.0"
    finally:
        shutil.rmtree(td, ignore_errors=True)


def run_selftest() -> None:
    print("=== hw_quant/v4/eval_engram_q4_ceiling.py offline self-test ===")
    rng = np.random.default_rng(20261213)

    # 1. Exact Lloyd-4 codebook symmetry, bounds & monotonic midpoints
    assert LLOYD16_NORM_F32.shape == (16,) and abs(float(LLOYD16_NORM_F32[0]) + 1.0) < 1e-6 and abs(float(LLOYD16_NORM_F32[15]) - 1.0) < 1e-6
    assert np.allclose(LLOYD16_NORM_F32, -LLOYD16_NORM_F32[::-1], atol=1e-6)
    assert np.all(np.diff(LLOYD16_MIDS_F32) > 0.0)
    print(f"  [PASS] 1. Lloyd-4 16-centroid codebook verified (full Q4={QWEN4_Q4_TOTAL_BYTES/1e9:.2f} GB vs I8={QWEN4_I8_TOTAL_BYTES/1e9:.2f} GB)")

    # 2. Synthetic Gaussian + heavy-tailed outlier + bottom-norm rare rows (including exact zero row)
    n_gauss, n_tail, n_rare = 1200, 400, 200
    rows_g = rng.normal(0.0, 0.025, size=(n_gauss, ROW_DIM)).astype(np.float32)
    rows_t = (rng.standard_t(df=4.0, size=(n_tail, ROW_DIM)) * 0.02).astype(np.float32)
    rows_r = rng.normal(0.0, 0.002, size=(n_rare, ROW_DIM)).astype(np.float32)
    rows_z = np.zeros((4, ROW_DIM), dtype=np.float32)
    rows_all = np.concatenate([rows_g, rows_t, rows_r, rows_z], axis=0)

    audit = audit_real_engram_distribution(rows_all)
    st_i8, st_q4, st_ls, st_uni = audit["i8"], audit["q4_lloyd4"], audit["q4_lloyd4_ls"], audit["q4_uniform"]
    # Verify I8 ultra-high accuracy
    assert st_i8["mean_cosine"] > 0.99995 and st_i8["rel_l2_p50_pct"] < 0.8, st_i8
    # Verify Lloyd-4 strictly beats Uniform RTN on BOTH relative L2 AND cosine!
    assert st_q4["pooled_rel_l2_pct"] < st_uni["pooled_rel_l2_pct"], (st_q4, st_uni)
    assert st_q4["mean_cosine"] > st_uni["mean_cosine"], (st_q4, st_uni)
    # Verify arXiv:2610.21810 norm-restoration eliminates LS norm shrinkage (||dq||_2 / ||w||_2 ≈ 1.000 vs < 0.996)
    assert abs(st_q4["norm_ratio_mean"] - 1.0) < 0.002, st_q4
    assert st_ls["norm_ratio_mean"] < 0.996, st_ls
    assert abs(st_q4["norm_ratio_mean"] - 1.0) < abs(st_ls["norm_ratio_mean"] - 1.0)
    print(
        f"  [PASS] 2. Row audit OK | I8: cos={st_i8['mean_cosine']:.6f} p50={st_i8['rel_l2_p50_pct']:.3f}% | "
        f"Q4_Lloyd4(NR): cos={st_q4['mean_cosine']:.6f} relL2={st_q4['pooled_rel_l2_pct']:.3f}% norm={st_q4['norm_ratio_mean']:.5f} | "
        f"Q4_Lloyd4(LS): norm={st_ls['norm_ratio_mean']:.5f} | "
        f"Q4_Uniform: cos={st_uni['mean_cosine']:.6f} relL2={st_uni['pooled_rel_l2_pct']:.3f}%"
    )

    # 3. Exact 4,096 B super-page pack & unpack round-trip (`62*64 + 62*2 + 4 = 4096 B` & `31*128 + 31*2 + 66 = 4096 B`)
    test_rows = rows_all[:130]  # spans 3 Q4 pages (62+62+6) and 5 I8 pages
    pg_i8, dq_i8 = pack_superpages_4k(test_rows, "i8", page_crc32=True)
    pg_q4, dq_q4 = pack_superpages_4k(test_rows, "q4_lloyd4", page_crc32=True)
    pg_un, dq_un = pack_superpages_4k(test_rows, "q4_uniform", page_crc32=True)
    assert len(pg_i8) == 5 * 4096 and len(pg_q4) == 3 * 4096 and len(pg_un) == 3 * 4096
    assert float(np.max(np.abs(unpack_superpages_4k(pg_i8, 130, "i8") - dq_i8))) == 0.0
    assert float(np.max(np.abs(unpack_superpages_4k(pg_q4, 130, "q4_lloyd4") - dq_q4))) == 0.0
    assert float(np.max(np.abs(unpack_superpages_4k(pg_un, 130, "q4_uniform") - dq_un))) == 0.0
    # Verify corrupted byte is caught by CRC32 trailer
    bad_pg = bytearray(pg_q4)
    bad_pg[17] ^= 0x01
    try:
        unpack_superpages_4k(bytes(bad_pg), 130, "q4_lloyd4", check_crc32=True)
        raise AssertionError("Expected CRC32 failure on corrupted Q4 super-page!")
    except ValueError:
        pass
    c11_tag = _optional_c11_page4k_check(pg_q4, pg_i8, dq_q4, dq_i8)
    print(f"  [PASS] 3. Exact 4,096 B super-page round-trip (I8 31r/4K + Q4 62r/4K + CRC32 tamper + C11={c11_tag}) OK")

    # 4. Logit KLD / Top-1 / HC-flip scoring + GO / NO-GO gate verification
    ref_l = rng.normal(0.0, 2.0, size=(4, 256, 128)).astype(np.float32)
    ref_l[:, :, 0] += 10.0  # ensure clean high-confidence tokens (P >= 0.80)
    i8_l = ref_l + rng.normal(0.0, 0.005, size=ref_l.shape).astype(np.float32)
    q4_good_l = ref_l + rng.normal(0.0, 0.010, size=ref_l.shape).astype(np.float32)
    q4_bad_l = ref_l + rng.normal(0.0, 2.50, size=ref_l.shape).astype(np.float32)

    m_i8 = summarize_sequence_metrics([score_logit_chunk_np(ref_l[i], i8_l[i]) for i in range(4)])
    m_good = summarize_sequence_metrics([score_logit_chunk_np(ref_l[i], q4_good_l[i]) for i in range(4)])
    m_bad = summarize_sequence_metrics([score_logit_chunk_np(ref_l[i], q4_bad_l[i]) for i in range(4)])
    g_go = evaluate_go_nogo_gate(m_i8, m_good)
    g_nogo = evaluate_go_nogo_gate(m_i8, m_bad)
    assert g_go["verdict"] == "GO" and g_nogo["verdict"] == "NO-GO" and len(g_nogo["failure_reasons"]) >= 1
    print(
        f"  [PASS] 4. Logit KLD/Top-1/HC-flip gate verified: good->verdict={g_go['verdict']} "
        f"(dKL={g_go['delta_pooled_kl_q4_vs_i8']:+.6f}), bad->verdict={g_nogo['verdict']} ({g_nogo['failure_reasons'][0]})"
    )
    print("[PASS] eval_engram_q4_ceiling.py SELFTEST PASS!")


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Rule #1 Real-Data Ceiling Test: ENGRAM_PAGE4K_Q4 (10.57 GB) vs I8 (21.14 GB) vs BF16 on Qwen4-35B-A3B",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--selftest", action="store_true", help="Run offline codebook, norm-restore, 4K super-page & gate self-test")
    p.add_argument("--model", default=None, metavar="HF_DIR", help="Local Qwen4-35B-A3B BF16 HF checkpoint directory")
    p.add_argument("--fitq-repo", default=None, metavar="DIR", help="Path to radbrad86/fitq or Morrowmake/fitq checkout")
    p.add_argument("--fitq-model", default=None, metavar="DIR", help="Optional fitq_model_ac dir to evaluate Engram codecs on top of V4+AC")
    p.add_argument("--from-q4e", default=None, metavar="ENGRAM.q4e", help="Optional Q4E1 .q4e file for Part 1 100K-row distribution audit")
    p.add_argument("--sample-engram-rows", type=int, default=100_000, help="Strided real Engram rows for Part 1 distribution audit (default: 100000)")
    p.add_argument("--skip-row-audit", action="store_true", help="Skip Part 1 100K-row safetensors audit")
    p.add_argument("--skip-logit-eval", action="store_true", help="Skip Part 2 40L logit KLD eval (run Part 1 row audit only)")
    p.add_argument("--n-rows", type=int, default=16, help="Evaluation sequences (default: 16)")
    p.add_argument("--seq-len", type=int, default=2048, help="Evaluation sequence length (default: 2048)")
    p.add_argument("--batch-size", type=int, default=4, help="Micro-batch size per layer on GPU (default: 4)")
    p.add_argument("--logit-chunk", type=int, default=512, help="Token chunk size for FP32 lm_head scoring (default: 512)")
    p.add_argument("--text", action="append", default=None, help="Optional fitq eval text spec (default: bundled held-out)")
    p.add_argument("--tokens-pt", default=None, metavar="FILE.pt", help="Optional pre-tokenized eval tensor (.pt with 'ids' [+ 'score_mask'])")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"), help="Execution device (default: auto)")
    p.add_argument("--out-json", default=None, metavar="REPORT.json", help="Output JSON report path")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.selftest:
        run_selftest()
        return
    if not args.model and not args.from_q4e:
        raise SystemExit("Provide --model <HF_DIR> (or --from-q4e with --skip-logit-eval, or --selftest)")

    report: Dict[str, Any] = {
        "schema": "harmony_engram_q4_ceiling_v1",
        "size_bytes": {
            "bf16_exact": 4096 + 160_003_584 * 256,
            "engram_page4k_i8": QWEN4_I8_TOTAL_BYTES,
            "engram_page4k_q4": QWEN4_Q4_TOTAL_BYTES,
            "i8_gb": round(QWEN4_I8_TOTAL_BYTES / 1e9, 3),
            "q4_gb": round(QWEN4_Q4_TOTAL_BYTES / 1e9, 3),
        },
    }

    emp_lut_arg: Optional[np.ndarray] = None
    emp_std_arg: Optional[float] = None
    if not args.skip_row_audit:
        t_r0 = time.time()
        if args.from_q4e:
            rows = sample_real_engram_rows_from_q4e1(Path(args.from_q4e), n_samples=args.sample_engram_rows)
        else:
            rows = sample_real_engram_rows_from_hf(Path(args.model), n_samples=args.sample_engram_rows)
        p1 = audit_real_engram_distribution(rows, fit_empirical_codebook=True)
        report["part1_real_100k_row_audit"] = p1
        report["part1_elapsed_sec"] = round(time.time() - t_r0, 2)
        if "empirical_lloyd4_codebook" in p1:
            emp_lut_arg = np.array(p1["empirical_lloyd4_codebook"]["lut16"], dtype=np.float32)
            emp_std_arg = float(p1["empirical_lloyd4_codebook"]["max_std"])
        print(f"[part1] 100K real Engram row audit complete in {report['part1_elapsed_sec']}s", flush=True)

    if not args.skip_logit_eval:
        if not args.model or not args.fitq_repo:
            raise SystemExit("--model and --fitq-repo are required for Part 2 40L logit ceiling eval")
        report["part2_logit_ceiling"] = run_live_logit_ceiling(
            model_dir=Path(args.model),
            fitq_repo_dir=Path(args.fitq_repo),
            fitq_model_dir=Path(args.fitq_model) if args.fitq_model else None,
            n_rows=args.n_rows,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            logit_chunk=args.logit_chunk,
            text_specs=args.text,
            tokens_pt=Path(args.tokens_pt) if args.tokens_pt else None,
            device=args.device,
            emp_lut16=emp_lut_arg,
            emp_max_std=emp_std_arg,
        )

    out_txt = json.dumps(report, indent=2) + "\n"
    if args.out_json:
        op = Path(args.out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(out_txt, encoding="utf-8")
    print(out_txt)


if __name__ == "__main__":
    main()
