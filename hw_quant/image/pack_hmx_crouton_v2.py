#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""pack_hmx_crouton_v2.py — Offline Pre-Croutonized HMX-Native Storage Packer (Q4C2)
for Qualcomm Hexagon v81/v79 (SM8850 / SM8750).

Emits exact `Q4C2` blobs matching `include/q4_hmx_crouton_v2.h` and
`dsp_img/img_hmx_crouton_v2.c` byte-for-byte:
  - `Q4_HMX_CV2_FMT_S8_CHAINED (1)`: Pre-croutonized 32x64 HMX `weight.b` S8 tiles
    (`64 * k_tile` B per `(blk64, k_chunk)`) + precomputed `bias_hilo` (`1024 B`) +
    precomputed `sc_eff` (`256 B`) + optional raw `[sum_w, l1_w, s_row]` (`768 B`)
    for direct 1D `uDMA (srcbypass=1) -> VTCM wgt_crot` (0 `vbuf`, 0 online `vlut32`,
    0 4-stage `vdeal` transpose, 0 `sum_w/l1_w` reduction).
  - `Q4_HMX_CV2_FMT_S8_G64 (2)`: Per-group-64 pre-croutonized S8 tiles (`4096 B`) +
    precomputed `bias_hilo` (`1024 B`) + `sc_eff` (`256 B`) for direct `uDMA` into
    `q4_hmx_gemm_64x64_g64_u8s8_dual_v81`.
  - `Q4_HMX_CV2_FMT_W4_G64_CROT (3)`: Compact `4.50 bpw` pre-croutonized W4 nibbles
    (`2048 B` per `64x64` group, consecutive `k4` croton vectors packed in lo4/hi4) +
    compact `256 B` `(s_f16[64], packed(p, sum_w)[64])` + optional fused FP16/BF16
    `SVD-r32/64/128` factors `A[N, r]` & `B[r, K]`.

All operations preserve 0-ULP layout bijection, non-FTZ scale hygiene (`0` NaN,
`0` Inf, `0` FP16 subnormals), and IEEE 802.3 CRC32 payload integrity.

Usage:
  python3 hw_quant/image/pack_hmx_crouton_v2.py --self-test
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


# =============================================================================
# 1. Exact ABI Constants (`include/q4_hmx_crouton_v2.h`)
# =============================================================================

Q4_HMX_CV2_MAGIC = 0x32433451        # "Q4C2" little-endian
Q4_HMX_CV2_VERSION = 2
Q4_HMX_CV2_HDR_BYTES = 128

Q4_LAYOUT_HMX_CROTON_V2 = 11
Q4_SWZ_HMX_CROTON_V2_S8 = 6
Q4_SWZ_HMX_CROTON_V2_W4 = 7

Q4_HMX_CV2_FMT_S8_CHAINED = 1
Q4_HMX_CV2_FMT_S8_G64 = 2
Q4_HMX_CV2_FMT_W4_G64_CROT = 3

Q4_HMX_CV2_FLAG_HAS_BIAS_HILO = 1 << 0
Q4_HMX_CV2_FLAG_HAS_SC_EFF = 1 << 1
Q4_HMX_CV2_FLAG_HAS_RAW_STATS = 1 << 2
Q4_HMX_CV2_FLAG_HAS_SVD = 1 << 3
Q4_HMX_CV2_FLAG_FWHT64 = 1 << 4
Q4_HMX_CV2_FLAG_FROM_FP8 = 1 << 5
Q4_HMX_CV2_FLAG_HAS_CRC32 = 1 << 6
Q4_HMX_CV2_FLAG_NON_FTZ_AUDIT = 1 << 7
Q4_HMX_CV2_FLAG_HAS_W4_COMPACT = 1 << 8

Q4_HMX_CV2_CROT_32X64_BYTES = 2048
Q4_HMX_CV2_CROT_64X64_BYTES = 4096
Q4_HMX_CV2_W4_64X64_BYTES = 2048
Q4_HMX_CV2_BIAS_HILO_BYTES = 1024
Q4_HMX_CV2_SCEFF_BYTES = 256
Q4_HMX_CV2_STATS_BYTES = 768
Q4_HMX_CV2_W4_META_BYTES = 256

Q4_QT_F16 = 1
Q4_QT_BF16 = 2
Q4_CANONICAL_EXP_BIAS = 7
Q4_FWHT_SEED_CANONICAL = 0x5134524D
Q4_FWHT_SIGN_LO = 0x9D36C6A3596AC534

FP16_MIN_NORMAL = math.ldexp(1.0, -14)
FP16_MAX_NORMAL = 65504.0
FP8_E4M3_MAX = 448.0

_CV2_HDR_FMT = "<IHH16IHHbBH4I32s"
assert struct.calcsize(_CV2_HDR_FMT) == Q4_HMX_CV2_HDR_BYTES
assert struct.calcsize("<IHH6I") == 32   # wgt_off @ 32
assert struct.calcsize("<IHH14I") == 64  # svd_a_off @ 64
assert struct.calcsize("<IHH16IHHbBHI") == 84  # total_bytes @ 84
assert struct.calcsize("<IHH16IHHbBH4I") == 96  # reserved @ 96


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


# =============================================================================
# 2. Canonical FWHT-64, FP8 LUT & Non-FTZ FP16 Scale Helpers (Pure NumPy)
# =============================================================================

def _make_hadamard64() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < 64:
        h = np.block([[h, h], [h, -h]])
    return h * np.float32(0.125)


_H64_NP = _make_hadamard64()
_S64_NP = np.array(
    [-1.0 if ((Q4_FWHT_SIGN_LO >> i) & 1) else 1.0 for i in range(64)],
    dtype=np.float32,
)


def apply_fwht64_np(w: np.ndarray, *, inverse: bool = False, use_signs: bool = True) -> np.ndarray:
    orig_shape = w.shape
    k = int(orig_shape[-1])
    if k % 64 != 0:
        raise ValueError(f"FWHT-64 requires last dim % 64 == 0, got {k}")
    x = np.asarray(w, dtype=np.float32).reshape(-1, k // 64, 64)
    if not inverse:
        y = ((x * _S64_NP) @ _H64_NP) if use_signs else (x @ _H64_NP)
    else:
        y = ((x @ _H64_NP) * _S64_NP) if use_signs else (x @ _H64_NP)
    return y.reshape(orig_shape)


def _build_fp8_e4m3_to_s8_lut() -> np.ndarray:
    """Exact 256-entry E4M3FN -> S8 [-127..127] LUT matching dsp_img/img_gemm.c."""
    lut = np.zeros(256, dtype=np.int8)
    scale = 127.0 / FP8_E4M3_MAX
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp4 = (b >> 3) & 0x0F
        man3 = b & 0x07
        if exp4 == 15 and man3 == 7:
            val = 0.0
        elif exp4 == 0:
            val = sign * (float(man3) / 512.0)
        else:
            val = sign * math.ldexp(1.0 + float(man3) / 8.0, exp4 - 7)
        q = int(math.floor(val * scale + 0.5)) if val >= 0.0 else -int(math.floor(-val * scale + 0.5))
        q = max(-127, min(127, q))
        lut[b] = np.int8(q)
    return lut


_FP8_TO_S8_LUT = _build_fp8_e4m3_to_s8_lut()


def _scales_to_nonftz_f16_np(d_raw: np.ndarray, exp_bias: int = Q4_CANONICAL_EXP_BIAS) -> Tuple[np.ndarray, np.ndarray]:
    """Convert non-negative FP32 scales -> biased non-FTZ FP16 uint16 + reconstructed true FP32."""
    d = np.asarray(d_raw, dtype=np.float32)
    if not np.all(np.isfinite(d)):
        raise ValueError("Non-finite scale encountered in Q4_HMX_CROTON_V2")
    shift = math.ldexp(1.0, int(exp_bias))
    inv_sh = math.ldexp(1.0, -int(exp_bias))
    s_shifted = d * np.float32(shift)
    if s_shifted.size > 0 and float(np.max(s_shifted)) >= FP16_MAX_NORMAL:
        raise OverflowError(f"FP16 scale overflow ({float(np.max(s_shifted)):.2f}) at exp_bias={exp_bias}")
    s_clean = np.where((s_shifted > 0.0) & (s_shifted < FP16_MIN_NORMAL), np.float32(0.0), s_shifted)
    s_f16 = s_clean.astype(np.float16)
    u16 = s_f16.view(np.uint16).copy()
    sub = ((u16 & 0x7C00) == 0) & ((u16 & 0x03FF) != 0)
    if np.any(sub):
        u16[sub] = 0
        s_f16 = u16.view(np.float16)
    d_true = s_f16.astype(np.float32) * np.float32(inv_sh)
    return u16, d_true


def audit_fp16_scales_nonftz(scales_u16: np.ndarray) -> Dict[str, int]:
    u16 = np.asarray(scales_u16, dtype=np.uint16)
    exp = (u16 >> 10) & 0x1F
    mant = u16 & 0x03FF
    return {
        "total": int(u16.size),
        "nan": int(np.sum((exp == 31) & (mant != 0))),
        "inf": int(np.sum((exp == 31) & (mant == 0))),
        "subnormal": int(np.sum((exp == 0) & (mant != 0))),
        "zero": int(np.sum((exp == 0) & (mant == 0))),
    }


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even FP32 -> BF16
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


# =============================================================================
# 3. Exact 32x64 HMX weight.b Croton Bijection & Precomputed Bias Builder
# =============================================================================

def pack_wgt_32x64_s8_croton(w_32x64_s8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact bijection matching `q4_hmx_pack_wgt_32x64_s8_v81`:
      `dst[k4 * 128 + c * 4 + kb] = src[c, k4 * 4 + kb]` for `c in 0..31, k4 in 0..15, kb in 0..3`.
    Returns `(crot_2048_i8, sum_w_32_i32, l1_w_32_u32)`.
    """
    arr = np.asarray(w_32x64_s8, dtype=np.int8)
    if arr.shape != (32, 64):
        raise ValueError(f"Expected (32, 64) int8 tile, got {arr.shape}")
    # [32, 16, 4] -> transpose to [16, 32, 4] -> contiguous 2048 B!
    crot = np.ascontiguousarray(arr.reshape(32, 16, 4).transpose(1, 0, 2)).reshape(2048)
    arr_i32 = arr.astype(np.int32)
    sum_w = arr_i32.sum(axis=1, dtype=np.int32)
    l1_w = np.abs(arr_i32).sum(axis=1, dtype=np.int64).astype(np.uint32)
    return crot, sum_w, l1_w


def unpack_wgt_32x64_s8_croton(crot_2048: np.ndarray) -> np.ndarray:
    """Exact inverse of `pack_wgt_32x64_s8_croton` -> `(32, 64)` int8."""
    arr = np.asarray(crot_2048, dtype=np.int8).reshape(16, 32, 4)
    return np.ascontiguousarray(arr.transpose(1, 0, 2)).reshape(32, 64)


def calc_p_shift_vec(l1_w: np.ndarray) -> np.ndarray:
    """Exact vectorized match to `q4_hmx_cv2_calc_p_shift` / `q4_hvx_fill_i8_bias_hilo_f32_v81`:
      `p = max(0, 17 - clz(l1_w << 7))`.
    """
    l1_u = np.asarray(l1_w, dtype=np.uint32)
    out = np.zeros(l1_u.shape, dtype=np.uint32)
    for idx, val in np.ndenumerate(l1_u):
        mag = (int(val) << 7) & 0xFFFFFFFF
        if mag == 0:
            out[idx] = 0
        else:
            clz = 32 - mag.bit_length()
            p = 17 - clz
            out[idx] = p if p > 0 else 0
    return out


def compute_hmx_bias_hilo_half(
    sum_w_32: np.ndarray,
    l1_w_32: np.ndarray,
    s_row_32: np.ndarray,
    scale_f32: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 512 B (128 u32) HMX hilo bias + 32 FP32 sc_eff for one 32-col half.

    Matches `dsp_img/asm/hvx_img_ops_v81.S:q4_hvx_fill_i8_bias_hilo_f32_v81` bit-for-bit!
    """
    sw = np.asarray(sum_w_32, dtype=np.int32).reshape(32)
    l1 = np.asarray(l1_w_32, dtype=np.uint32).reshape(32)
    sr = np.asarray(s_row_32, dtype=np.float32).reshape(32)
    p = calc_p_shift_vec(l1)

    exp_hi = ((np.uint32(16) - p) << np.uint32(10)).astype(np.uint32)
    exp_lo = ((np.uint32(24) - p) << np.uint32(10)).astype(np.uint32)
    half_r = ((np.uint32(1) << p) >> np.uint32(1)).astype(np.int64)
    ib_i64 = ((np.int64(32768) << p.astype(np.int64)) + half_r - (sw.astype(np.int64) << 7))
    ib = (ib_i64 & 0xFFFFFFFF).astype(np.uint32)

    bias_128 = np.empty(128, dtype=np.uint32)
    bias_128[0:32] = exp_hi
    bias_128[32:64] = ib
    bias_128[64:96] = exp_lo
    bias_128[96:128] = ib

    pow2_p = np.ldexp(np.ones(32, dtype=np.float32), p.astype(np.int32))
    sc_eff = (sr * np.float32(scale_f32) * pow2_p).astype(np.float32)
    return bias_128, sc_eff, p


def pack_w4_meta_u16(p_shift: np.ndarray, sum_w: np.ndarray) -> np.ndarray:
    p_u = np.asarray(p_shift, dtype=np.uint32)
    sw_i = np.asarray(sum_w, dtype=np.int32)
    if np.any(p_u > 3):
        raise ValueError(f"W4 p_shift out of [0..3] range: max={int(np.max(p_u))}")
    if np.any((sw_i < -8192) | (sw_i > 8191)):
        raise ValueError("W4 sum_w out of signed 14-bit range")
    return (((p_u & 3) << 14) | (sw_i.astype(np.uint32) & 0x3FFF)).astype(np.uint16)


def unpack_w4_meta_u16(meta_u16: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    m = np.asarray(meta_u16, dtype=np.uint16).astype(np.uint32)
    p = (m >> 14).astype(np.uint32)
    sw = ((m << 18).astype(np.int32) >> 18).astype(np.int32)
    return p, sw


def pack_cv2_header(
    *,
    fmt: int,
    flags: int,
    n_rows: int,
    k_cols: int,
    k_tile: int,
    wgt_off: int,
    wgt_bytes: int,
    bias_off: int,
    bias_bytes: int,
    sceff_off: int,
    sceff_bytes: int,
    stats_off: int,
    stats_bytes: int,
    svd_a_off: int,
    svd_b_off: int,
    svd_rank: int,
    svd_qtype: int,
    scale_exp_bias: int,
    group_size: int,
    fwht_seed: int,
    total_bytes: int,
    crc32_payload: int,
    blk_wgt_stride: int,
) -> bytes:
    return struct.pack(
        _CV2_HDR_FMT,
        Q4_HMX_CV2_MAGIC,
        Q4_HMX_CV2_VERSION,
        int(fmt),
        int(flags),
        int(n_rows),
        int(k_cols),
        int(k_tile),
        int(n_rows // 64),
        int(k_cols // k_tile),
        int(wgt_off),
        int(wgt_bytes),
        int(bias_off),
        int(bias_bytes),
        int(sceff_off),
        int(sceff_bytes),
        int(stats_off),
        int(stats_bytes),
        int(svd_a_off),
        int(svd_b_off),
        int(svd_rank),
        int(svd_qtype),
        int(scale_exp_bias),
        int(group_size),
        0,  # reserved0
        int(fwht_seed),
        int(total_bytes),
        int(crc32_payload),
        int(blk_wgt_stride),
        b"\x00" * 32,
    )


def unpack_cv2_header(buf: bytes) -> Dict[str, Any]:
    if len(buf) < Q4_HMX_CV2_HDR_BYTES:
        raise ValueError(f"Q4C2 buffer too small: {len(buf)} < {Q4_HMX_CV2_HDR_BYTES}")
    vals = struct.unpack_from(_CV2_HDR_FMT, buf, 0)
    keys = (
        "magic", "version", "fmt", "flags", "n_rows", "k_cols", "k_tile",
        "n_blk64", "n_k_chunks", "wgt_off", "wgt_bytes", "bias_off", "bias_bytes",
        "sceff_off", "sceff_bytes", "stats_off", "stats_bytes",
        "svd_a_off", "svd_b_off", "svd_rank", "svd_qtype",
        "scale_exp_bias", "group_size", "reserved0", "fwht_seed",
        "total_bytes", "crc32_payload", "blk_wgt_stride", "reserved",
    )
    return dict(zip(keys, vals))


def _finalize_cv2_blob(hdr_kwargs: Dict[str, Any], payload_parts: Tuple[Tuple[int, bytes], ...], total_bytes: int) -> bytes:
    buf = bytearray(total_bytes)
    for off, data in payload_parts:
        buf[off:off + len(data)] = data
    crc = zlib.crc32(memoryview(buf)[Q4_HMX_CV2_HDR_BYTES:]) & 0xFFFFFFFF
    hdr_kwargs = dict(hdr_kwargs)
    hdr_kwargs["flags"] = int(hdr_kwargs["flags"]) | Q4_HMX_CV2_FLAG_HAS_CRC32
    hdr_kwargs["total_bytes"] = total_bytes
    hdr_kwargs["crc32_payload"] = crc
    buf[:Q4_HMX_CV2_HDR_BYTES] = pack_cv2_header(**hdr_kwargs)
    return bytes(buf)


def _compute_metrics_np(ref: np.ndarray, hat: np.ndarray) -> Tuple[float, float]:
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    q = np.asarray(hat, dtype=np.float64).reshape(-1)
    r2 = float(np.dot(r, r))
    q2 = float(np.dot(q, q))
    d2 = float(np.dot(r - q, r - q))
    cos_sim = float(np.dot(r, q)) / math.sqrt(max(r2 * q2, 1e-30)) if (r2 > 0.0 and q2 > 0.0) else 1.0
    sqnr_db = 10.0 * math.log10(max(r2, 1e-30) / max(d2, 1e-30)) if d2 > 0.0 else 100.0
    return cos_sim, sqnr_db


# =============================================================================
# 4. Offline Q4C2 Packers (S8_CHAINED, S8_G64, W4_G64_CROT + SVD-r32/64/128)
# =============================================================================

def choose_chained_k_tile(k_cols: int, max_k_tile: int = 4096) -> int:
    if k_cols % 128 != 0:
        raise ValueError(f"S8_CHAINED requires K % 128 == 0, got K={k_cols}")
    if k_cols <= max_k_tile:
        return k_cols
    for kt in (4096, 3072, 2048, 1536, 1024, 512, 256, 128):
        if kt <= max_k_tile and (k_cols % kt) == 0:
            return kt
    return 128


def pack_crouton_v2_s8_chained(
    w_f32: np.ndarray,
    *,
    k_tile: int = 0,
    fwht64: bool = False,
    from_fp8_u8: Optional[np.ndarray] = None,
    fp8_row_scales: Optional[np.ndarray] = None,
    include_raw_stats: bool = True,
) -> Tuple[bytes, float, float]:
    """Pack `[N, K]` matrix into `Q4_HMX_CV2_FMT_S8_CHAINED` (direct uDMA -> VTCM wgt_crot!).

    If `from_fp8_u8` & `fp8_row_scales` are provided, converts FP8_E4M3 offline via the
    exact `dsp_img` `vlut32` table so runtime skips 100% of online FP8->S8 + transpose + stats!
    """
    wf = np.asarray(w_f32, dtype=np.float32)
    if wf.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {wf.shape}")
    n_rows, k_cols = int(wf.shape[0]), int(wf.shape[1])
    if (n_rows % 64) != 0 or (k_cols % 128) != 0:
        raise ValueError(f"S8_CHAINED requires N%64==0 and K%128==0, got {(n_rows, k_cols)}")
    kt = choose_chained_k_tile(k_cols) if k_tile == 0 else int(k_tile)
    if kt <= 0 or (kt % 128) != 0 or (k_cols % kt) != 0 or kt > 6144:
        raise ValueError(f"Invalid k_tile={kt} for K={k_cols}")

    flags = Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_NON_FTZ_AUDIT
    if include_raw_stats:
        flags |= Q4_HMX_CV2_FLAG_HAS_RAW_STATS
    fwht_seed = 0
    if from_fp8_u8 is not None:
        if fp8_row_scales is None:
            raise ValueError("fp8_row_scales required when from_fp8_u8 is provided")
        w_s8 = _FP8_TO_S8_LUT[np.asarray(from_fp8_u8, dtype=np.uint8)].reshape(n_rows, k_cols)
        s_row = (np.asarray(fp8_row_scales, dtype=np.float32).reshape(n_rows) *
                 np.float32(FP8_E4M3_MAX / 127.0))
        flags |= Q4_HMX_CV2_FLAG_FROM_FP8
    else:
        w_work = apply_fwht64_np(wf, inverse=False, use_signs=True) if fwht64 else wf
        if fwht64:
            flags |= Q4_HMX_CV2_FLAG_FWHT64
            fwht_seed = Q4_FWHT_SEED_CANONICAL
        amax = np.max(np.abs(w_work), axis=1)
        s_row = np.where(amax > 1e-30, amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
        inv_s = np.where(s_row > 0.0, np.float32(1.0) / np.maximum(s_row, np.float32(1e-30)), np.float32(0.0))
        q = np.rint(w_work * inv_s[:, None]).clip(-127.0, 127.0).astype(np.int8)
        w_s8 = q

    n_blk64 = n_rows // 64
    n_k_chunks = k_cols // kt
    n_units = n_blk64 * n_k_chunks
    n_g = kt // 64
    stride = 64 * kt

    wgt_arr = np.empty((n_units, stride), dtype=np.int8)
    bias_arr = np.empty((n_units, 256), dtype=np.uint32)
    sceff_arr = np.empty((n_units, 64), dtype=np.float32)
    stats_buf = bytearray(n_units * Q4_HMX_CV2_STATS_BYTES) if include_raw_stats else bytearray()

    for b in range(n_blk64):
        for ki in range(n_k_chunks):
            unit = b * n_k_chunks + ki
            k0 = ki * kt
            for half in range(2):
                r0 = b * 64 + half * 32
                sum_tot = np.zeros(32, dtype=np.int32)
                l1_tot = np.zeros(32, dtype=np.uint32)
                h_off = half * 32 * kt
                for g in range(n_g):
                    tile = w_s8[r0:r0 + 32, k0 + g * 64:k0 + (g + 1) * 64]
                    crot, sw, l1 = pack_wgt_32x64_s8_croton(tile)
                    wgt_arr[unit, h_off + g * 2048:h_off + (g + 1) * 2048] = crot
                    sum_tot += sw
                    l1_tot += l1
                sr_h = s_row[r0:r0 + 32]
                b_h, sc_h, _ = compute_hmx_bias_hilo_half(sum_tot, l1_tot, sr_h, 1.0)
                bias_arr[unit, half * 128:(half + 1) * 128] = b_h
                sceff_arr[unit, half * 32:(half + 1) * 32] = sc_h
                if include_raw_stats:
                    so = unit * Q4_HMX_CV2_STATS_BYTES
                    stats_buf[so + half * 128:so + (half + 1) * 128] = sum_tot.tobytes()
                    stats_buf[so + 256 + half * 128:so + 256 + (half + 1) * 128] = l1_tot.tobytes()
                    stats_buf[so + 512 + half * 128:so + 512 + (half + 1) * 128] = sr_h.tobytes()

    wgt_raw = wgt_arr.tobytes()
    bias_raw = bias_arr.tobytes()
    sc_raw = sceff_arr.tobytes()
    wgt_off = Q4_HMX_CV2_HDR_BYTES
    bias_off = align_up(wgt_off + len(wgt_raw), 256)
    sceff_off = align_up(bias_off + len(bias_raw), 128)
    parts = [(wgt_off, wgt_raw), (bias_off, bias_raw), (sceff_off, sc_raw)]
    if include_raw_stats:
        stats_off = align_up(sceff_off + len(sc_raw), 128)
        stats_bytes = len(stats_buf)
        parts.append((stats_off, bytes(stats_buf)))
        total_bytes = align_up(stats_off + stats_bytes, 128)
    else:
        stats_off = 0
        stats_bytes = 0
        total_bytes = align_up(sceff_off + len(sc_raw), 128)

    blob = _finalize_cv2_blob(
        dict(
            fmt=Q4_HMX_CV2_FMT_S8_CHAINED,
            flags=flags,
            n_rows=n_rows,
            k_cols=k_cols,
            k_tile=kt,
            wgt_off=wgt_off,
            wgt_bytes=len(wgt_raw),
            bias_off=bias_off,
            bias_bytes=len(bias_raw),
            sceff_off=sceff_off,
            sceff_bytes=len(sc_raw),
            stats_off=stats_off,
            stats_bytes=stats_bytes,
            svd_a_off=0,
            svd_b_off=0,
            svd_rank=0,
            svd_qtype=0,
            scale_exp_bias=0,
            group_size=0,
            fwht_seed=fwht_seed,
            blk_wgt_stride=stride,
        ),
        tuple(parts),
        total_bytes,
    )
    dq = dequant_crouton_v2_blob(blob)
    cos_sim, sqnr_db = _compute_metrics_np(wf, dq)
    return blob, cos_sim, sqnr_db


def pack_crouton_v2_s8_g64(
    w_f32: np.ndarray,
    *,
    fwht64: bool = False,
) -> Tuple[bytes, float, float]:
    """Pack `[N, K]` matrix into `Q4_HMX_CV2_FMT_S8_G64` (per-G64 pre-croutonized S8)."""
    wf = np.asarray(w_f32, dtype=np.float32)
    if wf.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {wf.shape}")
    n_rows, k_cols = int(wf.shape[0]), int(wf.shape[1])
    if (n_rows % 64) != 0 or (k_cols % 256) != 0:
        raise ValueError(f"S8_G64 requires N%64==0 and K%256==0, got {(n_rows, k_cols)}")

    w_work = apply_fwht64_np(wf, inverse=False, use_signs=True) if fwht64 else wf
    flags = Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_NON_FTZ_AUDIT
    fwht_seed = Q4_FWHT_SEED_CANONICAL if fwht64 else 0
    if fwht64:
        flags |= Q4_HMX_CV2_FLAG_FWHT64

    n_blk64 = n_rows // 64
    ng = k_cols // 64
    n_units = n_blk64 * ng

    wg = w_work.reshape(n_rows, ng, 64)
    amax = np.max(np.abs(wg), axis=-1)
    scales_u16, d_true = _scales_to_nonftz_f16_np(amax / np.float32(127.0), Q4_CANONICAL_EXP_BIAS)
    sa = audit_fp16_scales_nonftz(scales_u16)
    if sa["nan"] + sa["inf"] + sa["subnormal"] != 0:
        raise ValueError(f"Non-FTZ audit failed: {sa}")
    inv_d = np.where(d_true > 0.0, np.float32(1.0) / np.maximum(d_true, np.float32(1e-30)), np.float32(0.0))
    q_s8 = np.rint(wg * inv_d[..., None]).clip(-127.0, 127.0).astype(np.int8)

    wgt_arr = np.empty((n_units, 4096), dtype=np.int8)
    bias_arr = np.empty((n_units, 256), dtype=np.uint32)
    sceff_arr = np.empty((n_units, 64), dtype=np.float32)

    for b in range(n_blk64):
        for g in range(ng):
            unit = b * ng + g
            for half in range(2):
                r0 = b * 64 + half * 32
                crot, sw, l1 = pack_wgt_32x64_s8_croton(q_s8[r0:r0 + 32, g, :])
                wgt_arr[unit, half * 2048:(half + 1) * 2048] = crot
                b_h, sc_h, _ = compute_hmx_bias_hilo_half(sw, l1, d_true[r0:r0 + 32, g], 1.0)
                bias_arr[unit, half * 128:(half + 1) * 128] = b_h
                sceff_arr[unit, half * 32:(half + 1) * 32] = sc_h

    wgt_raw = wgt_arr.tobytes()
    bias_raw = bias_arr.tobytes()
    sc_raw = sceff_arr.tobytes()
    wgt_off = Q4_HMX_CV2_HDR_BYTES
    bias_off = align_up(wgt_off + len(wgt_raw), 256)
    sceff_off = align_up(bias_off + len(bias_raw), 128)
    total_bytes = align_up(sceff_off + len(sc_raw), 128)

    blob = _finalize_cv2_blob(
        dict(
            fmt=Q4_HMX_CV2_FMT_S8_G64,
            flags=flags,
            n_rows=n_rows,
            k_cols=k_cols,
            k_tile=64,
            wgt_off=wgt_off,
            wgt_bytes=len(wgt_raw),
            bias_off=bias_off,
            bias_bytes=len(bias_raw),
            sceff_off=sceff_off,
            sceff_bytes=len(sc_raw),
            stats_off=0,
            stats_bytes=0,
            svd_a_off=0,
            svd_b_off=0,
            svd_rank=0,
            svd_qtype=0,
            scale_exp_bias=Q4_CANONICAL_EXP_BIAS,
            group_size=64,
            fwht_seed=fwht_seed,
            blk_wgt_stride=4096,
        ),
        ((wgt_off, wgt_raw), (bias_off, bias_raw), (sceff_off, sc_raw)),
        total_bytes,
    )
    dq = dequant_crouton_v2_blob(blob)
    cos_sim, sqnr_db = _compute_metrics_np(wf, dq)
    return blob, cos_sim, sqnr_db


def _compute_svd_factors_np(
    wf: np.ndarray, rank: int, svd_qtype: int
) -> Tuple[bytes, bytes, np.ndarray]:
    """Compute truncated SVD `A[N, r], B[r, K]` (PyTorch fast path when available, NumPy fallback)."""
    n_rows, k_cols = wf.shape
    eff_r = min(int(rank), n_rows, k_cols)
    if torch is not None:
        with torch.no_grad():
            wt = torch.from_numpy(wf).float()
            if min(n_rows, k_cols) <= 1024:
                u, s, vh = torch.linalg.svd(wt, full_matrices=False)
                u_r, s_r, vh_r = u[:, :eff_r], s[:eff_r], vh[:eff_r, :]
            else:
                st = torch.get_rng_state()
                try:
                    torch.manual_seed(20261225)
                    q_ov = min(eff_r + 16, min(n_rows, k_cols))
                    u_q, s_q, v_q = torch.svd_lowrank(wt, q=q_ov, niter=4)
                    u_r = u_q[:, :eff_r]
                    s_r = s_q[:eff_r]
                    vh_r = v_q[:, :eff_r].transpose(0, 1).contiguous()
                finally:
                    torch.set_rng_state(st)
            sqrt_s = torch.sqrt(s_r.clamp_min(0.0))
            a_f32 = (u_r * sqrt_s.unsqueeze(0)).cpu().numpy()
            b_f32 = (sqrt_s.unsqueeze(1) * vh_r).cpu().numpy()
    else:
        u, s, vh = np.linalg.svd(wf, full_matrices=False)
        sqrt_s = np.sqrt(np.maximum(s[:eff_r], 0.0)).astype(np.float32)
        a_f32 = (u[:, :eff_r] * sqrt_s[None, :]).astype(np.float32)
        b_f32 = (sqrt_s[:, None] * vh[:eff_r, :]).astype(np.float32)

    if svd_qtype == Q4_QT_BF16:
        a_u16 = f32_to_bf16_u16(a_f32)
        b_u16 = f32_to_bf16_u16(b_f32)
        low_rank = bf16_u16_to_f32(a_u16) @ bf16_u16_to_f32(b_u16)
        return a_u16.tobytes(), b_u16.tobytes(), low_rank
    a_f16 = a_f32.astype(np.float16)
    b_f16 = b_f32.astype(np.float16)
    low_rank = a_f16.astype(np.float32) @ b_f16.astype(np.float32)
    return a_f16.tobytes(), b_f16.tobytes(), low_rank


def pack_crouton_v2_w4_g64_svd(
    w_f32: np.ndarray,
    *,
    svd_rank: int = 32,
    svd_qtype: int = Q4_QT_F16,
    fwht64: bool = False,
) -> Tuple[bytes, float, float]:
    """Pack `[N, K]` matrix into compact `4.50 bpw` `Q4_HMX_CV2_FMT_W4_G64_CROT` + optional SVD!

    Pre-transposes 4-bit mid-riser codes offline into exact HMX `weight.b` croton order
    and packs consecutive `k4` croton vectors into lo4/hi4 nibbles + compact `256 B/group`
    `(s_f16[64], packed(p, sum_w)[64])` — eliminating 100% of online transpose & sum_w/l1_w!
    """
    wf = np.asarray(w_f32, dtype=np.float32)
    if wf.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {wf.shape}")
    n_rows, k_cols = int(wf.shape[0]), int(wf.shape[1])
    if (n_rows % 64) != 0 or (k_cols % 256) != 0:
        raise ValueError(f"W4_G64_CROT requires N%64==0 and K%256==0, got {(n_rows, k_cols)}")
    if svd_rank not in (0, 32, 64, 128):
        raise ValueError(f"svd_rank must be 0/32/64/128, got {svd_rank}")
    if svd_rank > 0 and svd_qtype not in (Q4_QT_F16, Q4_QT_BF16):
        raise ValueError(f"Unsupported svd_qtype={svd_qtype}")

    flags = Q4_HMX_CV2_FLAG_HAS_W4_COMPACT | Q4_HMX_CV2_FLAG_NON_FTZ_AUDIT
    a_bytes = b""
    b_bytes = b""
    if svd_rank > 0:
        a_bytes, b_bytes, low_rank = _compute_svd_factors_np(wf, svd_rank, svd_qtype)
        residual = wf - low_rank
        flags |= Q4_HMX_CV2_FLAG_HAS_SVD
    else:
        residual = wf

    w_work = apply_fwht64_np(residual, inverse=False, use_signs=True) if fwht64 else residual
    fwht_seed = Q4_FWHT_SEED_CANONICAL if fwht64 else 0
    if fwht64:
        flags |= Q4_HMX_CV2_FLAG_FWHT64

    n_blk64 = n_rows // 64
    ng = k_cols // 64
    n_units = n_blk64 * ng

    wg = w_work.reshape(n_rows, ng, 64)
    amax = np.max(np.abs(wg), axis=-1)

    # 5-point MSE-optimal per-group alpha search matching pack_image_q4img.py
    best_err: Optional[np.ndarray] = None
    best_s_u16: Optional[np.ndarray] = None
    best_q: Optional[np.ndarray] = None
    for alpha in (1.00, 0.95, 0.90, 0.85, 0.80):
        s_u16, d_true = _scales_to_nonftz_f16_np((np.float32(alpha) * amax) / np.float32(15.0), Q4_CANONICAL_EXP_BIAS)
        inv_d = np.where(d_true > 0.0, np.float32(1.0) / np.maximum(d_true, np.float32(1e-30)), np.float32(0.0))
        q_c = np.where(
            d_true[..., None] > 0.0,
            np.rint((wg * inv_d[..., None] + np.float32(15.0)) * np.float32(0.5)).clip(0.0, 15.0),
            np.float32(0.0),
        ).astype(np.uint8)
        dq_c = np.where(d_true[..., None] > 0.0, (2.0 * q_c.astype(np.float32) - 15.0) * d_true[..., None], 0.0)
        err = np.sum((wg - dq_c) ** 2, axis=-1)
        if best_err is None:
            best_err, best_s_u16, best_q = err, s_u16, q_c
        else:
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_s_u16 = np.where(better, s_u16, best_s_u16)
            best_q = np.where(better[..., None], q_c, best_q)

    assert best_s_u16 is not None and best_q is not None
    sa = audit_fp16_scales_nonftz(best_s_u16)
    if sa["nan"] + sa["inf"] + sa["subnormal"] != 0:
        raise ValueError(f"Non-FTZ audit failed: {sa}")

    wgt_arr = np.empty((n_units, 2048), dtype=np.uint8)
    meta_arr = np.empty((n_units, 128), dtype=np.uint16)

    for b in range(n_blk64):
        for g in range(ng):
            unit = b * ng + g
            for half in range(2):
                r0 = b * 64 + half * 32
                q_tile = best_q[r0:r0 + 32, g, :]  # [32, 64] uint8 in 0..15
                s8_tile = (2 * q_tile.astype(np.int16) - 15).astype(np.int8)
                _, sw, l1 = pack_wgt_32x64_s8_croton(s8_tile)
                p_sh = calc_p_shift_vec(l1)

                # Pre-croutonize uint8 nibbles: [32, 16, 4] -> [16, 32, 4] -> [16, 128]
                q_crot = np.ascontiguousarray(q_tile.reshape(32, 16, 4).transpose(1, 0, 2)).reshape(16, 128)
                # Pack consecutive k4 croton vectors (2*i in lo4, 2*i+1 in hi4) -> [8, 128] = 1024 B!
                packed = ((q_crot[0::2] & 0x0F) | ((q_crot[1::2] & 0x0F) << 4)).astype(np.uint8).reshape(1024)
                wgt_arr[unit, half * 1024:(half + 1) * 1024] = packed

                meta_arr[unit, half * 32:(half + 1) * 32] = best_s_u16[r0:r0 + 32, g]
                meta_arr[unit, 64 + half * 32:64 + (half + 1) * 32] = pack_w4_meta_u16(p_sh, sw)

    wgt_raw = wgt_arr.tobytes()
    meta_raw = meta_arr.tobytes()
    wgt_off = Q4_HMX_CV2_HDR_BYTES
    sceff_off = align_up(wgt_off + len(wgt_raw), 128)
    parts = [(wgt_off, wgt_raw), (sceff_off, meta_raw)]
    if svd_rank > 0:
        svd_a_off = align_up(sceff_off + len(meta_raw), 128)
        svd_b_off = align_up(svd_a_off + len(a_bytes), 128)
        parts.extend([(svd_a_off, a_bytes), (svd_b_off, b_bytes)])
        total_bytes = align_up(svd_b_off + len(b_bytes), 128)
    else:
        svd_a_off = 0
        svd_b_off = 0
        total_bytes = align_up(sceff_off + len(meta_raw), 128)

    blob = _finalize_cv2_blob(
        dict(
            fmt=Q4_HMX_CV2_FMT_W4_G64_CROT,
            flags=flags,
            n_rows=n_rows,
            k_cols=k_cols,
            k_tile=64,
            wgt_off=wgt_off,
            wgt_bytes=len(wgt_raw),
            bias_off=0,
            bias_bytes=0,
            sceff_off=sceff_off,
            sceff_bytes=len(meta_raw),
            stats_off=0,
            stats_bytes=0,
            svd_a_off=svd_a_off,
            svd_b_off=svd_b_off,
            svd_rank=svd_rank,
            svd_qtype=svd_qtype if svd_rank > 0 else 0,
            scale_exp_bias=Q4_CANONICAL_EXP_BIAS,
            group_size=64,
            fwht_seed=fwht_seed,
            blk_wgt_stride=2048,
        ),
        tuple(parts),
        total_bytes,
    )
    dq = dequant_crouton_v2_blob(blob)
    cos_sim, sqnr_db = _compute_metrics_np(wf, dq)
    return blob, cos_sim, sqnr_db


# =============================================================================
# 5. Fail-Closed Verifier & Exact Mathematical Decoder
# =============================================================================

def verify_crouton_v2_blob(blob: bytes) -> Dict[str, Any]:
    """Fail-closed verifier checking magic, version, alignment, bounds, CRC32 & non-FTZ audit."""
    h = unpack_cv2_header(blob)
    if h["magic"] != Q4_HMX_CV2_MAGIC or h["version"] != Q4_HMX_CV2_VERSION:
        raise ValueError(f"Bad Q4C2 magic/version: {h['magic']:#x} v{h['version']}")
    if h["total_bytes"] != len(blob) or (h["total_bytes"] % 128) != 0:
        raise ValueError(f"Bad Q4C2 total_bytes: hdr={h['total_bytes']} actual={len(blob)}")
    if h["reserved0"] != 0 or h["reserved"] != b"\x00" * 32:
        raise ValueError("Non-zero reserved bytes in Q4C2 header")
    if (h["flags"] & Q4_HMX_CV2_FLAG_HAS_CRC32) != 0:
        calc_crc = zlib.crc32(memoryview(blob)[Q4_HMX_CV2_HDR_BYTES:]) & 0xFFFFFFFF
        if calc_crc != h["crc32_payload"]:
            raise ValueError(f"Q4C2 CRC32 mismatch: calc={calc_crc:#010x} hdr={h['crc32_payload']:#010x}")
    if h["n_rows"] == 0 or (h["n_rows"] % 64) != 0 or h["k_cols"] == 0 or (h["k_cols"] % 128) != 0:
        raise ValueError(f"Invalid Q4C2 dims: ({h['n_rows']}, {h['k_cols']})")
    if h["n_blk64"] != h["n_rows"] // 64 or h["k_tile"] == 0 or (h["k_cols"] % h["k_tile"]) != 0:
        raise ValueError("Invalid Q4C2 tiling metadata")
    if h["n_k_chunks"] != h["k_cols"] // h["k_tile"]:
        raise ValueError("Invalid Q4C2 n_k_chunks")
    n_units = h["n_blk64"] * h["n_k_chunks"]
    if h["fmt"] == Q4_HMX_CV2_FMT_S8_CHAINED:
        if (h["k_tile"] % 128) != 0 or h["k_tile"] > 6144 or h["group_size"] != 0:
            raise ValueError("Invalid Q4C2 S8_CHAINED tiling/group_size")
        exp_stride = 64 * h["k_tile"]
    elif h["fmt"] == Q4_HMX_CV2_FMT_S8_G64:
        if (h["k_cols"] % 256) != 0 or h["k_tile"] != 64 or h["group_size"] != 64:
            raise ValueError("Invalid Q4C2 S8_G64 tiling/group_size")
        exp_stride = Q4_HMX_CV2_CROT_64X64_BYTES
    elif h["fmt"] == Q4_HMX_CV2_FMT_W4_G64_CROT:
        if (h["k_cols"] % 256) != 0 or h["k_tile"] != 64 or h["group_size"] != 64:
            raise ValueError("Invalid Q4C2 W4_G64_CROT tiling/group_size")
        exp_stride = Q4_HMX_CV2_W4_64X64_BYTES
    else:
        raise ValueError(f"Unsupported Q4C2 fmt={h['fmt']}")
    if h["blk_wgt_stride"] != exp_stride or h["wgt_bytes"] != n_units * exp_stride:
        raise ValueError("Q4C2 blk_wgt_stride / wgt_bytes mismatch")
    if h["wgt_off"] < Q4_HMX_CV2_HDR_BYTES or (h["wgt_off"] % 128) != 0 or h["wgt_off"] + h["wgt_bytes"] > h["total_bytes"]:
        raise ValueError("Q4C2 weight section out of bounds")
    if (h["flags"] & Q4_HMX_CV2_FLAG_HAS_BIAS_HILO) != 0:
        exp_b = n_units * Q4_HMX_CV2_BIAS_HILO_BYTES
        if h["bias_off"] < Q4_HMX_CV2_HDR_BYTES or (h["bias_off"] % 256) != 0 or h["bias_bytes"] != exp_b or h["bias_off"] + exp_b > h["total_bytes"]:
            raise ValueError("Q4C2 bias_hilo bounds invalid")
        b_u32 = np.frombuffer(blob, dtype=np.uint32, offset=h["bias_off"], count=n_units * 256).reshape(n_units, 2, 128)
        exp_hi = b_u32[:, :, 0:32]
        ib_hi = b_u32[:, :, 32:64]
        exp_lo = b_u32[:, :, 64:96]
        ib_lo = b_u32[:, :, 96:128]
        if np.any((exp_hi & 0x3FF) != 0) or np.any((exp_hi >> 10) > 16):
            raise ValueError("Q4C2 bias_hilo corrupt exp_hi")
        p_sh = 16 - (exp_hi >> 10)
        if np.any(exp_lo != ((24 - p_sh) << 10)) or np.any(ib_hi != ib_lo):
            raise ValueError("Q4C2 bias_hilo corrupt exp_lo / ib")
    elif h["bias_off"] != 0 or h["bias_bytes"] != 0:
        raise ValueError("Q4C2 unexpected bias_off/bias_bytes")

    if (h["flags"] & (Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_HAS_W4_COMPACT)) != 0:
        exp_s = n_units * Q4_HMX_CV2_SCEFF_BYTES
        if h["sceff_off"] < Q4_HMX_CV2_HDR_BYTES or (h["sceff_off"] % 128) != 0 or h["sceff_bytes"] != exp_s or h["sceff_off"] + exp_s > h["total_bytes"]:
            raise ValueError("Q4C2 sceff / W4 meta bounds invalid")
        if (h["flags"] & Q4_HMX_CV2_FLAG_HAS_SC_EFF) != 0:
            sc_f = np.frombuffer(blob, dtype=np.float32, offset=h["sceff_off"], count=n_units * 64)
            if not np.all(np.isfinite(sc_f)):
                raise ValueError("Q4C2 non-finite sc_eff")
    elif h["sceff_off"] != 0 or h["sceff_bytes"] != 0:
        raise ValueError("Q4C2 unexpected sceff_off/sceff_bytes")

    if (h["flags"] & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0:
        exp_st = n_units * Q4_HMX_CV2_STATS_BYTES
        if h["stats_off"] < Q4_HMX_CV2_HDR_BYTES or (h["stats_off"] % 128) != 0 or h["stats_bytes"] != exp_st or h["stats_off"] + exp_st > h["total_bytes"]:
            raise ValueError("Q4C2 raw stats bounds invalid")
        st_u8 = np.frombuffer(blob, dtype=np.uint8, offset=h["stats_off"], count=exp_st).reshape(n_units, Q4_HMX_CV2_STATS_BYTES)
        sr_f = np.frombuffer(st_u8[:, 512:768].tobytes(), dtype=np.float32)
        if not np.all(np.isfinite(sr_f)):
            raise ValueError("Q4C2 non-finite raw stats s_row")
    elif h["stats_off"] != 0 or h["stats_bytes"] != 0:
        raise ValueError("Q4C2 unexpected stats_off/stats_bytes")

    if h["fmt"] == Q4_HMX_CV2_FMT_W4_G64_CROT:
        if (h["flags"] & Q4_HMX_CV2_FLAG_HAS_W4_COMPACT) == 0 or (h["flags"] & Q4_HMX_CV2_FLAG_HAS_SC_EFF) != 0:
            raise ValueError("Q4C2 W4_G64_CROT flag mismatch")
        meta = np.frombuffer(blob, dtype=np.uint16, offset=h["sceff_off"], count=n_units * 128).reshape(n_units, 128)
        sa = audit_fp16_scales_nonftz(meta[:, :64])
        if sa["nan"] + sa["inf"] + sa["subnormal"] != 0:
            raise ValueError(f"Q4C2 W4 non-FTZ scale audit failed: {sa}")
    else:
        if (h["flags"] & Q4_HMX_CV2_FLAG_HAS_W4_COMPACT) != 0:
            raise ValueError("Q4C2 S8 format must not set HAS_W4_COMPACT")
        if (h["flags"] & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) == 0 and (
            (h["flags"] & (Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_HAS_BIAS_HILO)) !=
            (Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_HAS_BIAS_HILO)
        ):
            raise ValueError("Q4C2 S8 format missing scale/bias metadata")

    # Pairwise non-overlap check across all present sections
    spans = [(h["wgt_off"], h["wgt_off"] + h["wgt_bytes"])]
    if h["bias_bytes"] > 0:
        spans.append((h["bias_off"], h["bias_off"] + h["bias_bytes"]))
    if h["sceff_bytes"] > 0:
        spans.append((h["sceff_off"], h["sceff_off"] + h["sceff_bytes"]))
    if h["stats_bytes"] > 0:
        spans.append((h["stats_off"], h["stats_off"] + h["stats_bytes"]))
    if (h["flags"] & Q4_HMX_CV2_FLAG_HAS_SVD) != 0:
        if h["svd_rank"] not in (32, 64, 128) or h["svd_qtype"] not in (Q4_QT_F16, Q4_QT_BF16):
            raise ValueError("Q4C2 invalid SVD rank/qtype")
        a_b = h["n_rows"] * h["svd_rank"] * 2
        b_b = h["svd_rank"] * h["k_cols"] * 2
        if h["svd_a_off"] < Q4_HMX_CV2_HDR_BYTES or (h["svd_a_off"] % 128) != 0 or h["svd_a_off"] + a_b > h["total_bytes"]:
            raise ValueError("Q4C2 SVD A out of bounds")
        if h["svd_b_off"] < Q4_HMX_CV2_HDR_BYTES or (h["svd_b_off"] % 128) != 0 or h["svd_b_off"] + b_b > h["total_bytes"]:
            raise ValueError("Q4C2 SVD B out of bounds")
        if h["svd_qtype"] == Q4_QT_BF16:
            a_f = bf16_u16_to_f32(np.frombuffer(blob, dtype=np.uint16, offset=h["svd_a_off"], count=h["n_rows"] * h["svd_rank"]))
            b_f = bf16_u16_to_f32(np.frombuffer(blob, dtype=np.uint16, offset=h["svd_b_off"], count=h["svd_rank"] * h["k_cols"]))
        else:
            a_f = np.frombuffer(blob, dtype=np.float16, offset=h["svd_a_off"], count=h["n_rows"] * h["svd_rank"]).astype(np.float32)
            b_f = np.frombuffer(blob, dtype=np.float16, offset=h["svd_b_off"], count=h["svd_rank"] * h["k_cols"]).astype(np.float32)
        if not (np.all(np.isfinite(a_f)) and np.all(np.isfinite(b_f))):
            raise ValueError("Q4C2 non-finite SVD factor")
        spans.append((h["svd_a_off"], h["svd_a_off"] + a_b))
        spans.append((h["svd_b_off"], h["svd_b_off"] + b_b))
    elif h["svd_rank"] != 0 or h["svd_qtype"] != 0 or h["svd_a_off"] != 0 or h["svd_b_off"] != 0:
        raise ValueError("Q4C2 unexpected SVD metadata")
    spans.sort()
    for i in range(1, len(spans)):
        if spans[i][0] < spans[i - 1][1]:
            raise ValueError(f"Q4C2 overlapping sections: {spans[i - 1]} vs {spans[i]}")
    return h


def dequant_crouton_v2_blob(blob: bytes) -> np.ndarray:
    """Exact decoder reconstructing `[N, K]` FP32 matrix (including inverse FWHT-64 & SVD!)."""
    h = verify_crouton_v2_blob(blob)
    n_rows, k_cols = int(h["n_rows"]), int(h["k_cols"])
    n_blk64, n_kc = int(h["n_blk64"]), int(h["n_k_chunks"])
    fmt = int(h["fmt"])
    out = np.zeros((n_rows, k_cols), dtype=np.float32)

    if fmt == Q4_HMX_CV2_FMT_S8_CHAINED:
        kt = int(h["k_tile"])
        n_g = kt // 64
        stride = int(h["blk_wgt_stride"])
        wgt = np.frombuffer(blob, dtype=np.int8, offset=h["wgt_off"], count=h["wgt_bytes"]).reshape(n_blk64, n_kc, stride)
        bias = np.frombuffer(blob, dtype=np.uint32, offset=h["bias_off"], count=h["bias_bytes"] // 4).reshape(n_blk64, n_kc, 256)
        sc = np.frombuffer(blob, dtype=np.float32, offset=h["sceff_off"], count=h["sceff_bytes"] // 4).reshape(n_blk64, n_kc, 64)
        for b in range(n_blk64):
            for ki in range(n_kc):
                k0 = ki * kt
                for half in range(2):
                    r0 = b * 64 + half * 32
                    p_sh = 16 - (bias[b, ki, half * 128:half * 128 + 32] >> 10)
                    s_row = sc[b, ki, half * 32:(half + 1) * 32] * np.ldexp(np.ones(32, dtype=np.float32), -p_sh.astype(np.int32))
                    h_off = half * 32 * kt
                    for g in range(n_g):
                        tile = unpack_wgt_32x64_s8_croton(wgt[b, ki, h_off + g * 2048:h_off + (g + 1) * 2048])
                        out[r0:r0 + 32, k0 + g * 64:k0 + (g + 1) * 64] = tile.astype(np.float32) * s_row[:, None]
    elif fmt == Q4_HMX_CV2_FMT_S8_G64:
        wgt = np.frombuffer(blob, dtype=np.int8, offset=h["wgt_off"], count=h["wgt_bytes"]).reshape(n_blk64, n_kc, 4096)
        bias = np.frombuffer(blob, dtype=np.uint32, offset=h["bias_off"], count=h["bias_bytes"] // 4).reshape(n_blk64, n_kc, 256)
        sc = np.frombuffer(blob, dtype=np.float32, offset=h["sceff_off"], count=h["sceff_bytes"] // 4).reshape(n_blk64, n_kc, 64)
        for b in range(n_blk64):
            for g in range(n_kc):
                for half in range(2):
                    r0 = b * 64 + half * 32
                    p_sh = 16 - (bias[b, g, half * 128:half * 128 + 32] >> 10)
                    s_g = sc[b, g, half * 32:(half + 1) * 32] * np.ldexp(np.ones(32, dtype=np.float32), -p_sh.astype(np.int32))
                    tile = unpack_wgt_32x64_s8_croton(wgt[b, g, half * 2048:(half + 1) * 2048])
                    out[r0:r0 + 32, g * 64:(g + 1) * 64] = tile.astype(np.float32) * s_g[:, None]
    elif fmt == Q4_HMX_CV2_FMT_W4_G64_CROT:
        inv_sh = np.float32(math.ldexp(1.0, -int(h["scale_exp_bias"])))
        wgt = np.frombuffer(blob, dtype=np.uint8, offset=h["wgt_off"], count=h["wgt_bytes"]).reshape(n_blk64, n_kc, 2048)
        meta = np.frombuffer(blob, dtype=np.uint16, offset=h["sceff_off"], count=h["sceff_bytes"] // 2).reshape(n_blk64, n_kc, 128)
        for b in range(n_blk64):
            for g in range(n_kc):
                for half in range(2):
                    r0 = b * 64 + half * 32
                    pk = wgt[b, g, half * 1024:(half + 1) * 1024].reshape(8, 128)
                    q_crot = np.empty((16, 128), dtype=np.uint8)
                    q_crot[0::2] = pk & 0x0F
                    q_crot[1::2] = pk >> 4
                    s8_crot = (2 * q_crot.astype(np.int16) - 15).astype(np.int8).reshape(2048)
                    tile = unpack_wgt_32x64_s8_croton(s8_crot)
                    s_g = meta[b, g, half * 32:(half + 1) * 32].view(np.float16).astype(np.float32) * inv_sh
                    out[r0:r0 + 32, g * 64:(g + 1) * 64] = tile.astype(np.float32) * s_g[:, None]
    else:
        raise ValueError(f"Unsupported Q4C2 fmt={fmt}")

    if (h["flags"] & Q4_HMX_CV2_FLAG_FWHT64) != 0:
        use_signs = (h["fwht_seed"] == Q4_FWHT_SEED_CANONICAL)
        out = apply_fwht64_np(out, inverse=True, use_signs=use_signs)

    if (h["flags"] & Q4_HMX_CV2_FLAG_HAS_SVD) != 0 and h["svd_rank"] > 0:
        r = int(h["svd_rank"])
        if h["svd_qtype"] == Q4_QT_BF16:
            a_u16 = np.frombuffer(blob, dtype=np.uint16, offset=h["svd_a_off"], count=n_rows * r).reshape(n_rows, r)
            b_u16 = np.frombuffer(blob, dtype=np.uint16, offset=h["svd_b_off"], count=r * k_cols).reshape(r, k_cols)
            out = out + bf16_u16_to_f32(a_u16) @ bf16_u16_to_f32(b_u16)
        else:
            a_f16 = np.frombuffer(blob, dtype=np.float16, offset=h["svd_a_off"], count=n_rows * r).reshape(n_rows, r)
            b_f16 = np.frombuffer(blob, dtype=np.float16, offset=h["svd_b_off"], count=r * k_cols).reshape(r, k_cols)
            out = out + a_f16.astype(np.float32) @ b_f16.astype(np.float32)

    return out


# =============================================================================
# 6. CLI & Self-Test (Unit-Test Verification Only — Rule #1)
# =============================================================================

def run_self_test() -> int:
    rng = np.random.default_rng(20261225)
    w = rng.normal(0.0, 0.05, size=(128, 512)).astype(np.float32)
    # Inject a low-rank spike so SVD-r32 clearly beats raw W4!
    u_sp = rng.normal(0.0, 0.4, size=(128, 8)).astype(np.float32)
    v_sp = rng.normal(0.0, 0.4, size=(8, 512)).astype(np.float32)
    w_spike = w + u_sp @ v_sp

    # 1. Exact 32x64 croton round-trip
    raw_i8 = rng.integers(-127, 128, size=(32, 64), dtype=np.int8)
    crot, sw, l1 = pack_wgt_32x64_s8_croton(raw_i8)
    rt_i8 = unpack_wgt_32x64_s8_croton(crot)
    assert np.array_equal(raw_i8, rt_i8), "32x64 croton round-trip mismatch"
    assert np.array_equal(sw, raw_i8.astype(np.int32).sum(axis=1))
    assert np.array_equal(l1, np.abs(raw_i8.astype(np.int32)).sum(axis=1))

    # 2. S8_CHAINED round-trip + CRC32 tamper detection
    b_s8c, cos_s8c, sqnr_s8c = pack_crouton_v2_s8_chained(w, k_tile=256, fwht64=True)
    assert cos_s8c >= 0.9999 and sqnr_s8c >= 42.0, f"S8_CHAINED accuracy fail: cos={cos_s8c} sqnr={sqnr_s8c}"
    tampered = bytearray(b_s8c)
    tampered[-1] ^= 0xFF
    try:
        verify_crouton_v2_blob(bytes(tampered))
        raise AssertionError("Tampered CRC32 was not rejected")
    except ValueError:
        pass

    # 3. S8_G64 round-trip
    b_s8g, cos_s8g, sqnr_s8g = pack_crouton_v2_s8_g64(w)
    assert cos_s8g >= 0.9999 and sqnr_s8g >= 43.0, f"S8_G64 accuracy fail: cos={cos_s8g} sqnr={sqnr_s8g}"

    # 4. W4_G64_CROT + SVD-r32 vs raw W4
    b_w4_0, cos_w4_0, sqnr_w4_0 = pack_crouton_v2_w4_g64_svd(w_spike, svd_rank=0)
    b_w4_s, cos_w4_s, sqnr_w4_s = pack_crouton_v2_w4_g64_svd(w_spike, svd_rank=32)
    assert cos_w4_s >= 0.997 and sqnr_w4_s > sqnr_w4_0 + 4.0, (
        f"W4+SVD-r32 did not beat raw W4: svd={sqnr_w4_s:.2f}dB raw={sqnr_w4_0:.2f}dB"
    )
    assert len(b_w4_0) < len(b_s8g), "W4_G64_CROT must be smaller than S8_G64"

    print(
        f"[pack_hmx_crouton_v2 --self-test] PASS | "
        f"S8_CHAINED cos={cos_s8c:.6f} ({sqnr_s8c:.1f}dB) | "
        f"S8_G64 cos={cos_s8g:.6f} ({sqnr_s8g:.1f}dB) | "
        f"W4+SVD-r32 cos={cos_w4_s:.6f} ({sqnr_w4_s:.1f}dB vs raw {sqnr_w4_0:.1f}dB)"
    )
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Harmony V8 Q4_HMX_CROTON_V2 offline packer & verifier.")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit round-trip tests.")
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
