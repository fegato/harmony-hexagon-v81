#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""pack_ltx2b_q4vid.py — Deterministic LTX-Video-2B W4_G64 (.q4vid / "Q4VD") Packer & Verifier.

Packs Lightricks `LTX-Video-2B` (28 DiT blocks, D=2048, 32x64 heads, FFN=8192, 4-step
distilled checkpoint; both Diffusers `transformer/` and single-file `ltxv-2b-*.safetensors`
schemas) into a deterministic, 128B-aligned, `mmap` + `posix_fadvise` + `dma40` compatible
`.q4vid` (`Q4VD`) binary container targeting Hexagon v81/v79 `W4_G64` `U8xS8` HMX (`54.8 TOPS`).

Exact Hexagon `dsp_img` ABI parity (verified against `include/q4_format.h`,
`include/q4_img_format.h`, `dsp_img/img_gemm.c`, and `dsp_img/tests_sim/test_img_kernels.c`):
  - `Q4_QT_HVX_W4_G64` (`qtype=42`, `Q4_LAYOUT_HVX_TILE32=5`, `scale_exp_bias=+7`):
      * Mid-riser symmetric odd INT4 grid `s8 = 2*q - 15` in `{-15,-13,...,-1,+1,...,+13,+15}`.
      * 32-row tiles (`17 * K` bytes per tile, requiring `K % 256 == 0`, strictly 128B-aligned):
          - Plane 0 `[0 .. 16*K)`: per row `r`, each 256-col chunk `c` packs into 128B:
              `blk[i]      = (q[c + i]      & 0x0F) | ((q[c + 128 + i] & 0x0F) << 4)`
              `blk[i + 64] = (q[c + 64 + i] & 0x0F) | ((q[c + 192 + i] & 0x0F) << 4)`
          - Plane 1 `[16*K .. 17*K)`: `32 x (K/64)` FP16 scales pre-multiplied by `2^7`
            (eliminates Hexagon FP16 FTZ subnormal flush).
      * Exact group-64 `sum_w` (`int32`, `[-960..+960]`) and `l1_w` (`uint32`, `[64..960]`)
        HMX `U8xS8` bias-cancellation metadata audited per tensor (with optional 128B-aligned
        sidecar plane).
  - `Q4_QT_HVX_Q8_G64` (`qtype=40`, `Q4_LAYOUT_HVX_TILE32=5`, `33 * K` B / 32-row tile,
    `scale_exp_bias=+7`) for high-sensitivity global conditioning (`time_embed.linear`,
    `caption_projection.*`), with global boundary projections (`proj_in`, `proj_out`,
    `time_embed.emb.*`) in BF16 and all norms/biases/`scale_shift_table` in FP32 — keeping
    total 28-layer `LTX-Video-2B` DiT size at `~1.052 GB` (`<= 1.10 GB`).
  - Optional activation-matched `FWHT-64` orthogonal weight rotation (`Q4_FWHT_SEED_CANONICAL`,
    `Q4_FWHT_SIGN_LO`, bit-exact with `dsp_img/img_gemm.c:348-395`) + per-group MSE outlier
    clipping for sensitive `to_q`/`to_k`/`to_v`/`to_out`/`proj_out` layers.

Zero external dependencies beyond Python 3 stdlib + NumPy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# =============================================================================
# 1. Exact Hexagon dsp_img & Q4VD Binary Container ABI Constants
# =============================================================================

Q4_VID_MAGIC = 0x44563451  # "Q4VD" little-endian
Q4_VID_FMT_VERSION = 1
Q4_VID_HEADER_BYTES = 4096
Q4_VID_TENSOR_DESC_BYTES = 128
Q4_VID_ALIGN_HVX = 128
Q4_VID_ALIGN_PAGE = 4096

Q4_VID_ARCH_LTX_VIDEO_2B = 101
Q4_VID_COMP_DIT = 1

# Header flags
Q4_VID_FLAG_COMMERCIAL_OK = 1 << 0
Q4_VID_FLAG_IS_DISTILLED = 1 << 1
Q4_VID_FLAG_FP32_ADALN = 1 << 2
Q4_VID_FLAG_HAS_PAYLOAD_SHA256 = 1 << 3
Q4_VID_FLAG_HAS_FWHT64 = 1 << 4
Q4_VID_FLAG_HAS_MSE_CLIP = 1 << 5
Q4_VID_FLAG_FUSED_QKV = 1 << 6
Q4_VID_FLAG_HAS_MANIFEST = 1 << 7

# Exact q4_format.h quantization type IDs
Q4_QT_F32 = 0
Q4_QT_F16 = 1
Q4_QT_BF16 = 2
Q4_QT_HVX_Q8_G64 = 40
Q4_QT_HVX_W6_G64 = 41
Q4_QT_HVX_W4_G64 = 42

QTYPE_NAMES: dict[int, str] = {
    Q4_QT_F32: "F32",
    Q4_QT_F16: "F16",
    Q4_QT_BF16: "BF16",
    Q4_QT_HVX_Q8_G64: "Q8_G64",
    Q4_QT_HVX_W6_G64: "W6_G64",
    Q4_QT_HVX_W4_G64: "W4_G64",
}

# Exact q4_format.h layout & swizzle IDs
Q4_LAYOUT_ROW_MAJOR = 3
Q4_LAYOUT_HVX_TILE32 = 5
Q4_SWZ_NONE = 0
Q4_SWZ_HVX_TILE32 = 5

# Per-tensor flags (compatible with include/q4_img_format.h Q4_IMG_TFLAG_*)
Q4_VID_TFLAG_BF16_PINNED = 1 << 0
Q4_VID_TFLAG_FP32_ACCUM_REQ = 1 << 1
Q4_VID_TFLAG_FWHT64 = 1 << 2
Q4_VID_TFLAG_MSE_CLIP = 1 << 3
Q4_VID_TFLAG_HAS_SUM_L1 = 1 << 4

# Canonical balanced Rademacher FWHT-64 constants (exact match to include/q4_format.h:157-159)
Q4_FWHT_SEED_CANONICAL = 0x5134524D  # "Q4RM"
Q4_FWHT_SIGN_LO = 0x9D36C6A3596AC534
Q4_SCALE_EXP_BIAS_DEFAULT = 7

# Canonical LTX-Video-2B role IDs
Q4_VID_ROLE_UNKNOWN = 0
Q4_VID_ROLE_PROJ_IN = 1
Q4_VID_ROLE_PROJ_OUT = 2
Q4_VID_ROLE_FINAL_SCALE_SHIFT = 3
Q4_VID_ROLE_TIME_EMB_L1 = 4
Q4_VID_ROLE_TIME_EMB_L2 = 5
Q4_VID_ROLE_TIME_LINEAR = 6
Q4_VID_ROLE_CAPTION_L1 = 7
Q4_VID_ROLE_CAPTION_L2 = 8
Q4_VID_ROLE_BLK_ATTN1_QKV = 20
Q4_VID_ROLE_BLK_ATTN1_Q = 21
Q4_VID_ROLE_BLK_ATTN1_K = 22
Q4_VID_ROLE_BLK_ATTN1_V = 23
Q4_VID_ROLE_BLK_ATTN1_OUT = 24
Q4_VID_ROLE_BLK_ATTN1_QNORM = 25
Q4_VID_ROLE_BLK_ATTN1_KNORM = 26
Q4_VID_ROLE_BLK_ATTN2_Q = 30
Q4_VID_ROLE_BLK_ATTN2_KV = 31
Q4_VID_ROLE_BLK_ATTN2_K = 32
Q4_VID_ROLE_BLK_ATTN2_V = 33
Q4_VID_ROLE_BLK_ATTN2_OUT = 34
Q4_VID_ROLE_BLK_ATTN2_QNORM = 35
Q4_VID_ROLE_BLK_ATTN2_KNORM = 36
Q4_VID_ROLE_BLK_FF_UP = 40
Q4_VID_ROLE_BLK_FF_DOWN = 41
Q4_VID_ROLE_BLK_SCALE_SHIFT = 42
Q4_VID_ROLE_BIAS = 50

# Canonical LTX-Video-2B architecture defaults (verified against Lightricks/LTX-Video-0.9.5 & 0.9.8-distilled)
LTX2B_NUM_LAYERS = 28
LTX2B_HIDDEN_SIZE = 2048
LTX2B_FFN_DIM = 8192
LTX2B_NUM_HEADS = 32
LTX2B_HEAD_DIM = 64
LTX2B_IN_CHANNELS = 128
LTX2B_OUT_CHANNELS = 128
LTX2B_CAPTION_CHANNELS = 4096
LTX2B_CROSS_ATTN_DIM = 2048
LTX2B_TIME_EMB_DIM = 256
LTX2B_DEFAULT_STEPS = 4
LTX2B_NORM_EPS = 1e-6
LTX2B_ROPE_THETA = 10000.0

# Exact binary struct layouts (little-endian, explicit natural alignment)
# Header prefix [0..368) covered by header_crc32:
#   6I      (24B)  magic, version, header_bytes, arch_id, component_kind, flags
#   12I     (48B)  num_layers, hidden_size, ffn_dim, n_heads, head_dim, in_channels,
#                  out_channels, caption_channels, cross_attn_dim, patch_size, patch_size_t, default_steps
#   3f      (12B)  norm_eps, rope_theta, xattn_default_keep_ratio
#   i       (4B)   scale_exp_bias_default
#   2I      (8B)   tensor_count, reserved0  -> total 96B (8B aligned!)
#   5Q      (40B)  tensor_table_off, data_off, total_file_bytes, manifest_off, manifest_bytes -> 136B
#   6I2f    (32B)  q4_scale_audit_t (nan, inf, overflow, subnormal, zero, flags, min_abs_nz, max_abs) -> 168B
#   32s     (32B)  license_spdx -> 200B
#   64s     (64B)  quant_profile -> 264B
#   32s     (32B)  source_sha256 -> 296B
#   32s     (32B)  payload_sha256 -> 328B
#   I       (4B)   header_crc32 at offset 328 -> 332B, zero-padded to 4096B.
HEADER_PREFIX_FMT = "<6I12I3fi2I5Q6I2f32s64s32s32s"
HEADER_CRC_OFF = struct.calcsize(HEADER_PREFIX_FMT)
assert HEADER_CRC_OFF == 328, f"Expected HEADER_CRC_OFF == 328, got {HEADER_CRC_OFF}"

# Tensor descriptor (128B exact):
#   48s     (48B)  name[48]
#   IhH     (8B)   role_id, block_id, qtype
#   BBbB    (4B)   layout_mode, swizzle_id, scale_exp_bias, flags -> 60B
#   4II     (20B)  dims[4], reserved0 -> 80B (8B aligned!)
#   2Q      (16B)  file_offset, byte_size -> 96B
#   4I      (16B)  plane_off[4] -> 112B
#   3I      (12B)  fwht_block_size, fwht_seed, tensor_crc32 -> 124B
#   2H      (4B)   max_abs_group_sum_w, max_group_l1_w -> 128B
TENSOR_DESC_FMT = "<48sIhHBBbB4II2Q4I3I2H"
assert struct.calcsize(TENSOR_DESC_FMT) == Q4_VID_TENSOR_DESC_BYTES


# =============================================================================
# 2. Helpers: Alignment, FP16/BF16 Exact Conversions, FWHT-64 & ScaleAudit
# =============================================================================

def align_up(n: int, align: int = Q4_VID_ALIGN_HVX) -> int:
    return (n + align - 1) & ~(align - 1)


def crc32_ieee(data: bytes | bytearray | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> uint16 BF16."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype("<u2")


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(u16, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _splitmix64(st: int) -> tuple[int, int]:
    st = (st + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = st
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return st, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def fwht64_build_signs(seed: int) -> np.ndarray:
    """Exact Rademacher sign vector matching img_fwht64_build_signs() in dsp_img/img_gemm.c:348-359."""
    if seed == 0:
        return np.ones(64, dtype=np.float32)
    if seed == Q4_FWHT_SEED_CANONICAL:
        return np.array(
            [-1.0 if ((Q4_FWHT_SIGN_LO >> i) & 1) else 1.0 for i in range(64)],
            dtype=np.float32,
        )
    st = int(seed) & 0xFFFFFFFFFFFFFFFF
    out = np.empty(64, dtype=np.float32)
    for i in range(64):
        st, z = _splitmix64(st)
        out[i] = -1.0 if (z & 1) else 1.0
    return out


def _sylvester_h64() -> np.ndarray:
    """Normalized 64x64 Sylvester Hadamard matrix H_64 / 8 (symmetric & orthogonal)."""
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    return (h * 0.125).astype(np.float32)


_H64_NORM = _sylvester_h64()


def fwht64_forward_rows(mat_f32: np.ndarray, seed: int = Q4_FWHT_SEED_CANONICAL) -> np.ndarray:
    """Apply `y = (x * signs) @ H_64 / 8` per 64-col block, exact match to img_fwht64_row_ref().

    Because `R = (H_64 / 8) @ diag(signs)` is orthogonal (`R^T R = I`), transforming both
    activations `x' = R x` and weight rows `w' = R w` preserves inner products `x' . w' == x . w`.
    """
    arr = np.ascontiguousarray(mat_f32, dtype=np.float32)
    if arr.ndim != 2 or (arr.shape[1] % 64) != 0:
        raise ValueError(f"FWHT-64 requires 2D [N, K] with K % 64 == 0, got {arr.shape}")
    rows, cols = arr.shape
    ng = cols // 64
    blocks = arr.reshape(rows, ng, 64)
    if seed != 0:
        signs = fwht64_build_signs(seed)
        blocks = blocks * signs[None, None, :]
    rot = np.einsum("rng,gh->rnh", blocks, _H64_NORM, optimize=True).astype(np.float32)
    return rot.reshape(rows, cols)


def fwht64_inverse_rows(rot_f32: np.ndarray, seed: int = Q4_FWHT_SEED_CANONICAL) -> np.ndarray:
    """Exact inverse of `fwht64_forward_rows`: `x = (y @ H_64 / 8) * signs`."""
    arr = np.ascontiguousarray(rot_f32, dtype=np.float32)
    if arr.ndim != 2 or (arr.shape[1] % 64) != 0:
        raise ValueError(f"Inverse FWHT-64 requires 2D [N, K] with K % 64 == 0, got {arr.shape}")
    rows, cols = arr.shape
    ng = cols // 64
    blocks = arr.reshape(rows, ng, 64)
    unrot = np.einsum("rng,gh->rnh", blocks, _H64_NORM, optimize=True).astype(np.float32)
    if seed != 0:
        signs = fwht64_build_signs(seed)
        unrot = unrot * signs[None, None, :]
    return unrot.reshape(rows, cols)


def _fast_round_away_from_zero(x: np.ndarray) -> np.ndarray:
    """Exact match to C `fast_round_i32(v) = (int)(v >= 0 ? v + 0.5f : v - 0.5f)`."""
    return np.trunc(np.where(x >= 0.0, x + 0.5, x - 0.5)).astype(np.int32)


class ScaleAuditAccumulator:
    """Accumulates Diamond v3 ScaleAuditStats (32B q4_scale_audit_t) across all group scales."""

    def __init__(self) -> None:
        self.nan_count = 0
        self.inf_count = 0
        self.overflow_count = 0
        self.subnormal_count = 0
        self.zero_count = 0
        self.min_abs_nonzero = float("inf")
        self.max_abs_scale = 0.0

    def observe(self, raw_scales_f32: np.ndarray, stored_f16: np.ndarray) -> None:
        raw = np.abs(raw_scales_f32.astype(np.float32, copy=False).ravel())
        st_f32 = stored_f16.astype(np.float32).ravel()
        self.nan_count += int(np.sum(np.isnan(st_f32)))
        self.inf_count += int(np.sum(np.isinf(st_f32)))
        self.overflow_count += int(np.sum(np.abs(st_f32) >= 65504.0))
        abs_st = np.abs(st_f32)
        self.subnormal_count += int(np.sum((abs_st > 0.0) & (abs_st < 6.103515625e-5)))
        self.zero_count += int(np.sum(abs_st == 0.0))
        nz = raw[(raw > 0.0) & np.isfinite(raw)]
        if nz.size > 0:
            self.min_abs_nonzero = min(self.min_abs_nonzero, float(nz.min()))
            self.max_abs_scale = max(self.max_abs_scale, float(nz.max()))

    def to_tuple(self) -> tuple[int, int, int, int, int, int, float, float]:
        flags = 1 | (2 if (self.nan_count == 0 and self.inf_count == 0 and self.subnormal_count == 0) else 0)
        min_nz = 0.0 if not math.isfinite(self.min_abs_nonzero) else float(self.min_abs_nonzero)
        return (
            self.nan_count,
            self.inf_count,
            self.overflow_count,
            self.subnormal_count,
            self.zero_count,
            flags,
            min_nz,
            float(self.max_abs_scale),
        )

    def to_dict(self) -> dict[str, Any]:
        t = self.to_tuple()
        return {
            "nan_count": t[0],
            "inf_count": t[1],
            "overflow_count": t[2],
            "subnormal_count": t[3],
            "zero_count": t[4],
            "flags": t[5],
            "non_ftz_verified": bool(t[5] & 2),
            "min_abs_nonzero": t[6],
            "max_abs_scale": t[7],
        }


# =============================================================================
# 3. Exact dsp_img TILE32 W4_G64 / Q8_G64 Quantizers, Dequantizers & Sum/L1 Audit
# =============================================================================

def tile32_expected_bytes(qtype: int, n_rows: int, k_cols: int) -> int:
    """Exact byte length matching img_tile32_bytes() in dsp_img/img_gemm.c:79-86."""
    if n_rows <= 0 or k_cols <= 0:
        return 0
    n_tiles = (n_rows + 31) // 32
    if qtype == Q4_QT_HVX_W4_G64:
        if (k_cols % 256) != 0:
            return 0
        return n_tiles * 17 * k_cols
    if qtype == Q4_QT_HVX_Q8_G64:
        if (k_cols % 256) != 0:
            return 0
        return n_tiles * 33 * k_cols
    if qtype == Q4_QT_HVX_W6_G64:
        if (k_cols % 512) != 0:
            return 0
        return n_tiles * 25 * k_cols
    return 0


def _select_w4_g64_scales(
    blocks: np.ndarray,
    exp_bias: int,
    clip_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-group-64 `(raw_scale, fp16_stored_scale, s_eff)` for mid-riser 2*q-15."""
    sh_mul = float(math.ldexp(1.0, int(exp_bias)))
    inv_sh_mul = float(math.ldexp(1.0, -int(exp_bias)))
    amax = np.max(np.abs(blocks), axis=2)  # [N_pad, ng]
    base_scale = np.where(amax > np.float32(1e-12), amax / np.float32(15.0), np.float32(0.0)).astype(np.float32)

    if clip_mode == "absmax":
        sh = np.clip(base_scale * np.float32(sh_mul), np.float32(0.0), np.float32(65504.0)).astype("<f2")
        s_eff = (sh.astype(np.float32) * np.float32(inv_sh_mul)).astype(np.float32)
        return base_scale, sh, s_eff

    if clip_mode != "mse":
        raise ValueError(f"Unsupported clip_mode '{clip_mode}'; expected 'absmax' or 'mse'")

    # Vectorized AWQ/MSE grid search over shrinkage ratios to minimize group reconstruction MSE
    ratios = (1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60)
    best_err = np.full(amax.shape, np.inf, dtype=np.float32)
    best_raw = base_scale.copy()
    best_sh = np.zeros(amax.shape, dtype="<f2")
    best_seff = np.zeros(amax.shape, dtype=np.float32)

    for ratio in ratios:
        cand_raw = (base_scale * np.float32(ratio)).astype(np.float32)
        cand_sh = np.clip(cand_raw * np.float32(sh_mul), np.float32(0.0), np.float32(65504.0)).astype("<f2")
        cand_seff = (cand_sh.astype(np.float32) * np.float32(inv_sh_mul)).astype(np.float32)
        safe_s = np.where(cand_seff > np.float32(0.0), cand_seff, np.float32(1.0))
        inv_s = np.where(cand_seff > np.float32(0.0), np.float32(1.0) / safe_s, np.float32(0.0))
        q = np.clip(_fast_round_away_from_zero((blocks * inv_s[:, :, None] + np.float32(15.0)) * np.float32(0.5)), 0, 15)
        w_hat = cand_seff[:, :, None] * (2.0 * q.astype(np.float32) - 15.0)
        err = np.mean((blocks - w_hat) ** 2, axis=2)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_raw = np.where(better, cand_raw, best_raw)
        best_sh = np.where(better, cand_sh, best_sh)
        best_seff = np.where(better, cand_seff, best_seff)

    return best_raw, best_sh, best_seff


def pack_w4_g64_tile32(
    w_f32: np.ndarray,
    *,
    scale_exp_bias: int = Q4_SCALE_EXP_BIAS_DEFAULT,
    clip_mode: str = "absmax",
    fwht_seed: int = 0,
    audit: ScaleAuditAccumulator | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Pack `[N, K]` FP32 weights into bit-exact Hexagon `dsp_img` `W4_G64` `TILE32` layout.

    Exact match to `pack_tile32_weights(Q4_QT_HVX_W4_G64, ...)` in
    `dsp_img/tests_sim/test_img_kernels.c:434-462` and `img_dequant_tile32_row()` in
    `dsp_img/img_gemm.c:485-502`.
    """
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"W4_G64 TILE32 requires 2D matrix, got shape {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("Non-finite weights detected in pack_w4_g64_tile32")
    n_rows, k_cols = w.shape
    if k_cols <= 0 or (k_cols % 256) != 0:
        raise ValueError(f"W4_G64 TILE32 requires K % 256 == 0, got K={k_cols}")

    w_work = fwht64_forward_rows(w, seed=fwht_seed) if fwht_seed != 0 else w

    n_tiles = (n_rows + 31) // 32
    n_pad = n_tiles * 32
    ng = k_cols // 64
    n_chunks256 = k_cols // 256
    tbytes = 17 * k_cols

    if n_pad > n_rows:
        w_pad = np.zeros((n_pad, k_cols), dtype=np.float32)
        w_pad[:n_rows, :] = w_work
    else:
        w_pad = w_work

    blocks = w_pad.reshape(n_pad, ng, 64)
    raw_sc, sh_f16, s_eff = _select_w4_g64_scales(blocks, scale_exp_bias, clip_mode)
    if audit is not None:
        audit.observe(raw_sc[:n_rows], sh_f16[:n_rows])

    safe_s = np.where(s_eff > np.float32(0.0), s_eff, np.float32(1.0))
    inv_s = np.where(s_eff > np.float32(0.0), np.float32(1.0) / safe_s, np.float32(0.0))
    q_u8 = np.clip(
        _fast_round_away_from_zero((blocks * inv_s[:, :, None] + np.float32(15.0)) * np.float32(0.5)),
        0,
        15,
    ).astype(np.uint8)
    # Zero out padded tail rows to match C memset(dst, 0, ...)
    if n_pad > n_rows:
        q_u8[n_rows:, :, :] = 0
        sh_f16[n_rows:, :] = np.float16(0.0)

    # Exact HVX 256-col nibble interleave:
    #   blk[0..63]   = q[g0] | (q[g2] << 4)
    #   blk[64..127] = q[g1] | (q[g3] << 4)
    q_chunks = q_u8.reshape(n_tiles, 32, n_chunks256, 4, 64)
    b0 = (q_chunks[:, :, :, 0, :] | (q_chunks[:, :, :, 2, :] << np.uint8(4))).astype(np.uint8)
    b1 = (q_chunks[:, :, :, 1, :] | (q_chunks[:, :, :, 3, :] << np.uint8(4))).astype(np.uint8)
    packed_chunks = np.concatenate([b0, b1], axis=3)  # [n_tiles, 32, n_chunks256, 128]
    q_plane = packed_chunks.reshape(n_tiles, 16 * k_cols)
    s_plane = np.ascontiguousarray(sh_f16.reshape(n_tiles, 32, ng), dtype="<f2").view(np.uint8).reshape(n_tiles, k_cols)

    tiles = np.concatenate([q_plane, s_plane], axis=1)
    assert tiles.shape == (n_tiles, tbytes)
    raw = tiles.tobytes(order="C")

    # Compute exact group-64 centered odd S8 sum_w & l1_w (matching dsp_img/img_gemm.c:3771)
    s8_active = (2 * q_u8[:n_rows].astype(np.int32) - 15)
    # Padded/zero-scale groups have s_eff==0; actual HW unpacks nibbles verbatim: 2*q - 15
    sum_w = np.sum(s8_active, axis=2, dtype=np.int32)  # [n_rows, ng] in [-960..+960]
    l1_w = np.sum(np.abs(s8_active), axis=2, dtype=np.uint32)  # [n_rows, ng] in [64..960]
    meta = {
        "n_tiles": n_tiles,
        "tile_bytes": tbytes,
        "plane_off": (0, 16 * k_cols, 0, tbytes),
        "max_abs_group_sum_w": int(np.max(np.abs(sum_w))) if sum_w.size else 0,
        "max_group_l1_w": int(np.max(l1_w)) if l1_w.size else 0,
        "sum_w": sum_w,
        "l1_w": l1_w,
    }
    return raw, meta


def dequant_w4_g64_tile32(
    raw: bytes | memoryview,
    n_rows: int,
    k_cols: int,
    *,
    scale_exp_bias: int = Q4_SCALE_EXP_BIAS_DEFAULT,
    fwht_seed: int = 0,
) -> np.ndarray:
    """Exact bit-for-bit dequantizer matching img_dequant_tile32_row(Q4_QT_HVX_W4_G64)."""
    exp = tile32_expected_bytes(Q4_QT_HVX_W4_G64, n_rows, k_cols)
    if exp == 0 or len(raw) != exp:
        raise ValueError(f"Invalid W4_G64 TILE32 size {len(raw)} != expected {exp}")
    n_tiles = (n_rows + 31) // 32
    ng = k_cols // 64
    n_chunks256 = k_cols // 256
    tbytes = 17 * k_cols
    inv_sh = float(math.ldexp(1.0, -int(scale_exp_bias)))

    tiles = np.frombuffer(raw, dtype=np.uint8).reshape(n_tiles, tbytes)
    q_plane = tiles[:, : 16 * k_cols].reshape(n_tiles, 32, n_chunks256, 128)
    s_plane = tiles[:, 16 * k_cols :].copy().view("<f2").reshape(n_tiles, 32, ng).astype(np.float32) * np.float32(inv_sh)

    b0 = q_plane[:, :, :, :64]
    b1 = q_plane[:, :, :, 64:]
    q0 = (b0 & np.uint8(0x0F)).astype(np.int32)
    q1 = (b1 & np.uint8(0x0F)).astype(np.int32)
    q2 = (b0 >> np.uint8(4)).astype(np.int32)
    q3 = (b1 >> np.uint8(4)).astype(np.int32)

    q_all = np.stack([q0, q1, q2, q3], axis=3).reshape(n_tiles * 32, ng, 64)
    s_all = s_plane.reshape(n_tiles * 32, ng, 1)
    w_rot = (s_all * (2.0 * q_all.astype(np.float32) - 15.0)).reshape(n_tiles * 32, k_cols)[:n_rows]
    if fwht_seed != 0:
        return fwht64_inverse_rows(w_rot, seed=fwht_seed)
    return w_rot.copy()


def unpack_w4_g64_tile32_s8_and_sum_l1(
    raw: bytes | memoryview,
    n_rows: int,
    k_cols: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack exact Hexagon HMX centered odd S8 weights `[-15..+15]` plus `(sum_w, l1_w)` per `(row, group)`.

    Matches `dsp_img/img_gemm.c:3758-3782` (`q4_hvx_unpack_tile32_w4_u8_v81` ->
    `q4_hvx_u8_to_sym_s8_v81(..., 15, 2)` -> `q4_hmx_pack_wgt_32x64_s8_v81(..., sum_w, l1_w)`).
    """
    exp = tile32_expected_bytes(Q4_QT_HVX_W4_G64, n_rows, k_cols)
    if exp == 0 or len(raw) != exp:
        raise ValueError(f"Invalid W4_G64 TILE32 size {len(raw)} != expected {exp}")
    n_tiles = (n_rows + 31) // 32
    ng = k_cols // 64
    n_chunks256 = k_cols // 256
    tbytes = 17 * k_cols

    tiles = np.frombuffer(raw, dtype=np.uint8).reshape(n_tiles, tbytes)
    q_plane = tiles[:, : 16 * k_cols].reshape(n_tiles, 32, n_chunks256, 128)
    b0 = q_plane[:, :, :, :64]
    b1 = q_plane[:, :, :, 64:]
    q_all = np.stack(
        [
            b0 & np.uint8(0x0F),
            b1 & np.uint8(0x0F),
            b0 >> np.uint8(4),
            b1 >> np.uint8(4),
        ],
        axis=3,
    ).reshape(n_tiles * 32, ng, 64)[:n_rows]
    s8 = (2 * q_all.astype(np.int16) - 15).astype(np.int8)
    sum_w = np.sum(s8.astype(np.int32), axis=2, dtype=np.int32)
    l1_w = np.sum(np.abs(s8.astype(np.int32)), axis=2, dtype=np.uint32)
    return s8.reshape(n_rows, k_cols), sum_w, l1_w


def pack_q8_g64_tile32(
    w_f32: np.ndarray,
    *,
    scale_exp_bias: int = Q4_SCALE_EXP_BIAS_DEFAULT,
    fwht_seed: int = 0,
    audit: ScaleAuditAccumulator | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Pack `[N, K]` FP32 weights into bit-exact Hexagon `dsp_img` `Q8_G64` `TILE32` layout."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Q8_G64 TILE32 requires 2D matrix, got shape {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("Non-finite weights detected in pack_q8_g64_tile32")
    n_rows, k_cols = w.shape
    if k_cols <= 0 or (k_cols % 256) != 0:
        raise ValueError(f"Q8_G64 TILE32 requires K % 256 == 0, got K={k_cols}")

    w_work = fwht64_forward_rows(w, seed=fwht_seed) if fwht_seed != 0 else w
    n_tiles = (n_rows + 31) // 32
    n_pad = n_tiles * 32
    ng = k_cols // 64
    tbytes = 33 * k_cols
    sh_mul = float(math.ldexp(1.0, int(scale_exp_bias)))
    inv_sh_mul = float(math.ldexp(1.0, -int(scale_exp_bias)))

    if n_pad > n_rows:
        w_pad = np.zeros((n_pad, k_cols), dtype=np.float32)
        w_pad[:n_rows, :] = w_work
    else:
        w_pad = w_work

    blocks = w_pad.reshape(n_pad, ng, 64)
    amax = np.max(np.abs(blocks), axis=2)
    raw_sc = np.where(amax > np.float32(1e-12), amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    sh_f16 = np.clip(raw_sc * np.float32(sh_mul), np.float32(0.0), np.float32(65504.0)).astype("<f2")
    if audit is not None:
        audit.observe(raw_sc[:n_rows], sh_f16[:n_rows])

    s_eff = (sh_f16.astype(np.float32) * np.float32(inv_sh_mul)).astype(np.float32)
    safe_s = np.where(s_eff > np.float32(0.0), s_eff, np.float32(1.0))
    inv_s = np.where(s_eff > np.float32(0.0), np.float32(1.0) / safe_s, np.float32(0.0))
    q_i8 = np.clip(_fast_round_away_from_zero(blocks * inv_s[:, :, None]), -127, 127).astype(np.int8)
    if n_pad > n_rows:
        q_i8[n_rows:, :, :] = 0
        sh_f16[n_rows:, :] = np.float16(0.0)

    q_plane = q_i8.view(np.uint8).reshape(n_tiles, 32 * k_cols)
    s_plane = np.ascontiguousarray(sh_f16.reshape(n_tiles, 32, ng), dtype="<f2").view(np.uint8).reshape(n_tiles, k_cols)
    tiles = np.concatenate([q_plane, s_plane], axis=1)
    assert tiles.shape == (n_tiles, tbytes)

    sum_w = np.sum(q_i8[:n_rows].astype(np.int32), axis=2, dtype=np.int32)
    l1_w = np.sum(np.abs(q_i8[:n_rows].astype(np.int32)), axis=2, dtype=np.uint32)
    meta = {
        "n_tiles": n_tiles,
        "tile_bytes": tbytes,
        "plane_off": (0, 32 * k_cols, 0, tbytes),
        "max_abs_group_sum_w": min(65535, int(np.max(np.abs(sum_w)))) if sum_w.size else 0,
        "max_group_l1_w": min(65535, int(np.max(l1_w))) if l1_w.size else 0,
        "sum_w": sum_w,
        "l1_w": l1_w,
    }
    return tiles.tobytes(order="C"), meta


def dequant_q8_g64_tile32(
    raw: bytes | memoryview,
    n_rows: int,
    k_cols: int,
    *,
    scale_exp_bias: int = Q4_SCALE_EXP_BIAS_DEFAULT,
    fwht_seed: int = 0,
) -> np.ndarray:
    """Exact dequantizer matching img_dequant_tile32_row(Q4_QT_HVX_Q8_G64)."""
    exp = tile32_expected_bytes(Q4_QT_HVX_Q8_G64, n_rows, k_cols)
    if exp == 0 or len(raw) != exp:
        raise ValueError(f"Invalid Q8_G64 TILE32 size {len(raw)} != expected {exp}")
    n_tiles = (n_rows + 31) // 32
    ng = k_cols // 64
    tbytes = 33 * k_cols
    inv_sh = float(math.ldexp(1.0, -int(scale_exp_bias)))

    tiles = np.frombuffer(raw, dtype=np.uint8).reshape(n_tiles, tbytes)
    q_i8 = tiles[:, : 32 * k_cols].view(np.int8).reshape(n_tiles * 32, ng, 64)
    s_f32 = tiles[:, 32 * k_cols :].copy().view("<f2").reshape(n_tiles * 32, ng, 1).astype(np.float32) * np.float32(inv_sh)
    w_rot = (q_i8.astype(np.float32) * s_f32).reshape(n_tiles * 32, k_cols)[:n_rows]
    if fwht_seed != 0:
        return fwht64_inverse_rows(w_rot, seed=fwht_seed)
    return w_rot.copy()


def compute_parity_metrics(ref_f32: np.ndarray, deq_f32: np.ndarray) -> dict[str, float]:
    """Compute exact reconstruction parity metrics: max_abs_err, rmse, sqnr_db, cos_sim."""
    r = ref_f32.astype(np.float64).ravel()
    d = deq_f32.astype(np.float64).ravel()
    diff = r - d
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    mse = float(np.mean(diff * diff)) if diff.size else 0.0
    rmse = math.sqrt(mse)
    sig_pow = float(np.mean(r * r)) if r.size else 0.0
    if mse <= 1e-30:
        sqnr_db = 99.0
    elif sig_pow <= 1e-30:
        sqnr_db = 0.0
    else:
        sqnr_db = 10.0 * math.log10(sig_pow / mse)
    nr = float(np.linalg.norm(r))
    nd = float(np.linalg.norm(d))
    cos = float(np.dot(r, d) / (nr * nd)) if (nr > 0.0 and nd > 0.0) else 1.0
    return {
        "max_abs_err": round(max_abs, 7),
        "rmse": round(rmse, 7),
        "sqnr_db": round(sqnr_db, 3),
        "cos_sim": round(cos, 6),
    }


# =============================================================================
# 4. Pure-Python + NumPy Safetensors Reader & Writer (Single-File & Diffusers)
# =============================================================================

def _decode_st_bytes(raw: bytes | memoryview, dtype: str, shape: Sequence[int]) -> np.ndarray:
    dims = tuple(int(d) for d in shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(dims).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(dims).copy()
    if dtype == "BF16":
        return bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2")).reshape(dims).copy()
    if dtype == "F64":
        return np.frombuffer(raw, dtype="<f8").astype(np.float32).reshape(dims).copy()
    raise ValueError(f"Unsupported safetensors dtype '{dtype}'")


def write_safetensors_file(path: Path, tensors: Mapping[str, np.ndarray]) -> None:
    """Write deterministic little-endian `.safetensors` file (pure NumPy)."""
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    chunks: list[bytes] = []
    cur = 0
    for key in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[key], dtype=np.float32)
        raw = arr.astype("<f4", copy=False).tobytes()
        header[key] = {
            "dtype": "F32",
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [cur, cur + len(raw)],
        }
        chunks.append(raw)
        cur += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * ((8 - (len(hdr_bytes) % 8)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    os.replace(tmp, path)


class LtxSafetensorsStore:
    """Lazy reader accepting a single `.safetensors` file OR a Diffusers `transformer/` directory."""

    def __init__(self, src: Path) -> None:
        self.src = Path(src)
        self._index: dict[str, tuple[Path, int, str, tuple[int, ...], int, int]] = {}
        self.shard_paths: list[Path] = []
        self._load_index()

    def _index_shard(self, shard_path: Path) -> None:
        with shard_path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"Truncated safetensors file: {shard_path}")
            hlen = struct.unpack("<Q", raw_len)[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        data_base = 8 + hlen
        self.shard_paths.append(shard_path)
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
        if self.src.is_file():
            self._index_shard(self.src)
            return
        if not self.src.is_dir():
            raise FileNotFoundError(f"Checkpoint path does not exist: {self.src}")
        sub = self.src / "transformer" if (self.src / "transformer").is_dir() else self.src
        idx_files = sorted(sub.glob("*.safetensors.index.json"))
        if idx_files:
            idx = json.loads(idx_files[0].read_text(encoding="utf-8"))
            for rel in sorted(set(idx.get("weight_map", {}).values())):
                p = sub / rel
                if not p.is_file():
                    raise FileNotFoundError(f"Missing shard referenced by index: {p}")
                self._index_shard(p)
            return
        st_files = sorted(sub.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found under {sub}")
        for p in st_files:
            self._index_shard(p)

    def has(self, key: str) -> bool:
        return key in self._index

    def keys(self) -> list[str]:
        return sorted(self._index.keys())

    def shape(self, key: str) -> tuple[int, ...]:
        return self._index[key][3]

    def read_f32(self, key: str) -> np.ndarray:
        shard_path, data_base, dtype, shape, s_off, e_off = self._index[key]
        with shard_path.open("rb") as f:
            f.seek(data_base + s_off)
            raw = f.read(e_off - s_off)
        return _decode_st_bytes(raw, dtype, shape).astype(np.float32, copy=False)

    def source_manifest_sha256(self) -> bytes:
        h = hashlib.sha256()
        for k in self.keys():
            _, _, dtype, shape, s_off, e_off = self._index[k]
            h.update(f"{k}:{dtype}:{shape}:{e_off - s_off}\n".encode("utf-8"))
        return h.digest()


# =============================================================================
# 5. LTX-Video-2B Canonical Schema Mapping & Full 28-Layer Byte Budget Estimator
# =============================================================================

def _detect_ltx_schema(store: LtxSafetensorsStore) -> dict[str, Any]:
    """Auto-detect Diffusers vs single-file Lightricks `model.diffusion_model.` schema and geometry."""
    keys = store.keys()
    prefix = "model.diffusion_model." if any(k.startswith("model.diffusion_model.") for k in keys) else ""
    proj_in_name = "patchify_proj" if store.has(f"{prefix}patchify_proj.weight") else "proj_in"
    time_name = "adaln_single" if store.has(f"{prefix}adaln_single.linear.weight") else "time_embed"

    # Count transformer_blocks.{i}
    blk_indices: set[int] = set()
    blk_pfx = f"{prefix}transformer_blocks."
    for k in keys:
        if k.startswith(blk_pfx):
            rest = k[len(blk_pfx) :]
            dot = rest.find(".")
            if dot > 0 and rest[:dot].isdigit():
                blk_indices.add(int(rest[:dot]))
    if not blk_indices:
        raise ValueError("No 'transformer_blocks.*' tensors found in checkpoint")
    num_layers = max(blk_indices) + 1
    if blk_indices != set(range(num_layers)):
        raise ValueError(f"Non-contiguous transformer block indices: {sorted(blk_indices)}")

    q0_shape = store.shape(f"{blk_pfx}0.attn1.to_q.weight")
    ff0_shape = store.shape(f"{blk_pfx}0.ff.net.0.proj.weight")
    pi_shape = store.shape(f"{prefix}{proj_in_name}.weight")
    po_shape = store.shape(f"{prefix}proj_out.weight")
    cap_shape = store.shape(f"{prefix}caption_projection.linear_1.weight")

    hidden_size = int(q0_shape[0])
    ffn_dim = int(ff0_shape[0])
    in_channels = int(pi_shape[1])
    out_channels = int(po_shape[0])
    caption_channels = int(cap_shape[1])
    cross_attn_dim = int(store.shape(f"{blk_pfx}0.attn2.to_k.weight")[1])
    head_dim = LTX2B_HEAD_DIM if (hidden_size % LTX2B_HEAD_DIM) == 0 else hidden_size
    n_heads = hidden_size // head_dim
    qk_norm_style = "q_norm" if store.has(f"{blk_pfx}0.attn1.q_norm.weight") else "norm_q"

    return {
        "prefix": prefix,
        "proj_in_name": proj_in_name,
        "time_name": time_name,
        "qk_norm_style": qk_norm_style,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "ffn_dim": ffn_dim,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "in_channels": in_channels,
        "out_channels": out_channels,
        "caption_channels": caption_channels,
        "cross_attn_dim": cross_attn_dim,
    }


def estimate_ltx2b_q4vid_bytes(
    *,
    num_layers: int = LTX2B_NUM_LAYERS,
    hidden_size: int = LTX2B_HIDDEN_SIZE,
    ffn_dim: int = LTX2B_FFN_DIM,
    in_channels: int = LTX2B_IN_CHANNELS,
    out_channels: int = LTX2B_OUT_CHANNELS,
    caption_channels: int = LTX2B_CAPTION_CHANNELS,
    global_policy: str = "mixed_q8_bf16",
    fuse_qkv: bool = True,
    emit_sum_l1_plane: bool = False,
) -> dict[str, Any]:
    """Exact byte-level `.q4vid` size accounting for full 28-layer `LTX-Video-2B`."""
    D, F = hidden_size, ffn_dim
    C_in, C_out, C_cap = in_channels, out_channels, caption_channels

    # Per-block heavy W4_G64 TILE32 weights (10 matrices: attn1 Q/K/V/O, attn2 Q/K/V/O, ff up/down)
    w4_blk_bytes = (
        (
            tile32_expected_bytes(Q4_QT_HVX_W4_G64, 3 * D, D)
            if fuse_qkv
            else 3 * tile32_expected_bytes(Q4_QT_HVX_W4_G64, D, D)
        )
        + tile32_expected_bytes(Q4_QT_HVX_W4_G64, D, D)  # attn1 out
        + tile32_expected_bytes(Q4_QT_HVX_W4_G64, D, D)  # attn2 q
        + (
            tile32_expected_bytes(Q4_QT_HVX_W4_G64, 2 * D, D)
            if fuse_qkv
            else 2 * tile32_expected_bytes(Q4_QT_HVX_W4_G64, D, D)
        )
        + tile32_expected_bytes(Q4_QT_HVX_W4_G64, D, D)  # attn2 out
        + tile32_expected_bytes(Q4_QT_HVX_W4_G64, F, D)  # ff up
        + tile32_expected_bytes(Q4_QT_HVX_W4_G64, D, F)  # ff down
    )
    # Per-block FP32 biases, QK RMSNorms & scale_shift_table[6, D]
    blk_aux_floats = (
        (3 * D + D)  # attn1 biases
        + (2 * D)    # attn1 q/k norm
        + (D + 2 * D + D)  # attn2 biases
        + (2 * D)    # attn2 q/k norm
        + (F + D)    # ff biases
        + (6 * D)    # scale_shift_table
    )
    blk_aux_bytes = blk_aux_floats * 4

    # Global conditioning & boundary weights
    #   proj_in [D, C_in] (BF16), proj_out [C_out, D] (BF16), scale_shift [2, D] (FP32)
    #   time_emb.l1 [D, 256] (BF16), time_emb.l2 [D, D] (BF16), time_linear [6*D, D]
    #   caption.l1 [D, C_cap], caption.l2 [D, D]
    glob_pin_bf16 = (D * C_in + C_out * D + D * LTX2B_TIME_EMB_DIM + D * D) * 2
    glob_aux_fp32 = (D + C_out + 2 * D + D + D + 6 * D + D + D) * 4

    if global_policy == "mixed_q8_bf16":
        glob_cond_bytes = (
            tile32_expected_bytes(Q4_QT_HVX_Q8_G64, 6 * D, D)
            + tile32_expected_bytes(Q4_QT_HVX_Q8_G64, D, C_cap)
            + tile32_expected_bytes(Q4_QT_HVX_Q8_G64, D, D)
        )
    elif global_policy == "all_bf16":
        glob_cond_bytes = (6 * D * D + D * C_cap + D * D) * 2
    elif global_policy == "all_w4":
        glob_cond_bytes = (
            tile32_expected_bytes(Q4_QT_HVX_W4_G64, 6 * D, D)
            + tile32_expected_bytes(Q4_QT_HVX_W4_G64, D, C_cap)
            + tile32_expected_bytes(Q4_QT_HVX_W4_G64, D, D)
        )
    else:
        raise ValueError(f"Unsupported global_policy '{global_policy}'")

    n_blk_tensors = 22 if fuse_qkv else 25
    tensor_count = 15 + num_layers * n_blk_tensors
    sum_l1_extra = 0
    if emit_sum_l1_plane:
        # 4 B per group-64 across all W4_G64 block weights
        blk_w4_params = 8 * D * D + 2 * D * F
        sum_l1_extra = num_layers * (blk_w4_params // 64) * 4

    header_and_dir = align_up(Q4_VID_HEADER_BYTES + tensor_count * Q4_VID_TENSOR_DESC_BYTES, Q4_VID_ALIGN_PAGE)
    pad_overhead = tensor_count * 64  # average 128B alignment padding
    manifest_est = tensor_count * 160
    payload_bytes = num_layers * (w4_blk_bytes + blk_aux_bytes) + glob_pin_bf16 + glob_aux_fp32 + glob_cond_bytes + sum_l1_extra
    total_bytes = header_and_dir + payload_bytes + pad_overhead + manifest_est
    total_params = (
        num_layers * (8 * D * D + 2 * D * F + blk_aux_floats)
        + D * C_in + C_out * D + D * LTX2B_TIME_EMB_DIM + D * D + 6 * D * D + D * C_cap + D * D
        + (glob_aux_fp32 // 4)
    )
    return {
        "model": "Lightricks/LTX-Video-2B",
        "num_layers": num_layers,
        "hidden_size": D,
        "ffn_dim": F,
        "global_policy": global_policy,
        "fuse_qkv": fuse_qkv,
        "emit_sum_l1_plane": emit_sum_l1_plane,
        "total_params": total_params,
        "tensor_count": tensor_count,
        "blocks_w4_g64_bytes": num_layers * w4_blk_bytes,
        "blocks_w4_g64_mb": round(num_layers * w4_blk_bytes / 1e6, 2),
        "blocks_aux_fp32_mb": round(num_layers * blk_aux_bytes / 1e6, 2),
        "globals_bytes": glob_pin_bf16 + glob_aux_fp32 + glob_cond_bytes,
        "globals_mb": round((glob_pin_bf16 + glob_aux_fp32 + glob_cond_bytes) / 1e6, 2),
        "est_total_bytes": total_bytes,
        "est_total_gb": round(total_bytes / 1e9, 4),
        "est_total_gib": round(total_bytes / float(1 << 30), 4),
        "within_1_10_gb_budget": total_bytes <= 1_100_000_000,
    }


# =============================================================================
# 6. Q4VD Container Packer & Strict Fail-Closed Verifier
# =============================================================================

def _pad_bytes(s: str, width: int) -> bytes:
    return s.encode("utf-8")[: width - 1].ljust(width, b"\x00")


def pack_ltx2b_to_q4vid(
    src_path: Path,
    out_path: Path,
    *,
    fwht_mode: str = "all",
    clip_mode: str = "mse",
    global_policy: str = "mixed_q8_bf16",
    fuse_qkv: bool = True,
    scale_exp_bias: int = Q4_SCALE_EXP_BIAS_DEFAULT,
    emit_sum_l1_plane: bool = False,
    license_spdx: str = "Apache-2.0",
    default_steps: int = LTX2B_DEFAULT_STEPS,
) -> dict[str, Any]:
    """Deterministically pack an LTX-Video-2B checkpoint into `.q4vid` (`Q4VD`) + parity report."""
    if fwht_mode not in ("sensitive", "all", "none"):
        raise ValueError(f"Invalid fwht_mode '{fwht_mode}'; expected sensitive|all|none")
    if clip_mode not in ("mse", "absmax"):
        raise ValueError(f"Invalid clip_mode '{clip_mode}'; expected mse|absmax")
    if global_policy not in ("mixed_q8_bf16", "all_bf16", "all_w4"):
        raise ValueError(f"Invalid global_policy '{global_policy}'; expected mixed_q8_bf16|all_bf16|all_w4")

    store = LtxSafetensorsStore(Path(src_path))
    schema = _detect_ltx_schema(store)
    pfx = schema["prefix"]
    pi_name = schema["proj_in_name"]
    tm_name = schema["time_name"]
    qn_key = schema["qk_norm_style"]
    kn_key = "k_norm" if qn_key == "q_norm" else "norm_k"

    audit = ScaleAuditAccumulator()
    entries: list[dict[str, Any]] = []
    parity_rows: list[dict[str, Any]] = []
    bytes_by_qtype: dict[str, int] = {}

    def _add_fp32(name: str, role_id: int, block_id: int, arr: np.ndarray, *, extra_flags: int = 0) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.all(np.isfinite(a)):
            raise ValueError(f"Non-finite values in FP32 tensor '{name}'")
        raw = a.astype("<f4", copy=False).tobytes()
        dims = [int(d) for d in a.shape] + [1] * (4 - a.ndim)
        entries.append(
            {
                "name": name,
                "role_id": role_id,
                "block_id": block_id,
                "qtype": Q4_QT_F32,
                "layout_mode": Q4_LAYOUT_ROW_MAJOR,
                "swizzle_id": Q4_SWZ_NONE,
                "scale_exp_bias": 0,
                "flags": extra_flags | Q4_VID_TFLAG_FP32_ACCUM_REQ,
                "dims": dims[:4],
                "plane_off": (0, 0, 0, 0),
                "fwht_block_size": 0,
                "fwht_seed": 0,
                "max_abs_group_sum_w": 0,
                "max_group_l1_w": 0,
                "raw": raw,
            }
        )
        bytes_by_qtype["F32"] = bytes_by_qtype.get("F32", 0) + len(raw)

    def _add_bf16(name: str, role_id: int, block_id: int, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.all(np.isfinite(a)):
            raise ValueError(f"Non-finite values in BF16 tensor '{name}'")
        u16 = f32_to_bf16_u16(a)
        raw = u16.tobytes()
        deq = bf16_u16_to_f32(u16).reshape(a.shape)
        pm = compute_parity_metrics(a, deq)
        dims = [int(d) for d in a.shape] + [1] * (4 - a.ndim)
        entries.append(
            {
                "name": name,
                "role_id": role_id,
                "block_id": block_id,
                "qtype": Q4_QT_BF16,
                "layout_mode": Q4_LAYOUT_ROW_MAJOR,
                "swizzle_id": Q4_SWZ_NONE,
                "scale_exp_bias": 0,
                "flags": Q4_VID_TFLAG_BF16_PINNED,
                "dims": dims[:4],
                "plane_off": (0, 0, 0, 0),
                "fwht_block_size": 0,
                "fwht_seed": 0,
                "max_abs_group_sum_w": 0,
                "max_group_l1_w": 0,
                "raw": raw,
            }
        )
        bytes_by_qtype["BF16"] = bytes_by_qtype.get("BF16", 0) + len(raw)
        parity_rows.append(
            {
                "name": name,
                "qtype": "BF16",
                "shape": list(a.shape),
                "packed_bytes": len(raw),
                "fwht64": False,
                "clip_mode": "none",
                **pm,
            }
        )

    def _add_tile32(
        name: str,
        role_id: int,
        block_id: int,
        arr: np.ndarray,
        *,
        qtype: int,
        sensitive: bool,
    ) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if a.ndim != 2:
            raise ValueError(f"TILE32 tensor '{name}' must be 2D, got {a.shape}")
        n_rows, k_cols = a.shape
        use_fwht = (qtype == Q4_QT_HVX_W4_G64) and (
            fwht_mode == "all" or (fwht_mode == "sensitive" and sensitive)
        )
        seed = Q4_FWHT_SEED_CANONICAL if use_fwht else 0
        eff_clip = clip_mode if (qtype == Q4_QT_HVX_W4_G64 and (sensitive or clip_mode == "mse")) else "absmax"

        if qtype == Q4_QT_HVX_W4_G64:
            raw_main, meta = pack_w4_g64_tile32(
                a,
                scale_exp_bias=scale_exp_bias,
                clip_mode=eff_clip,
                fwht_seed=seed,
                audit=audit,
            )
            deq = dequant_w4_g64_tile32(
                raw_main, n_rows, k_cols, scale_exp_bias=scale_exp_bias, fwht_seed=seed
            )
        elif qtype == Q4_QT_HVX_Q8_G64:
            raw_main, meta = pack_q8_g64_tile32(
                a, scale_exp_bias=scale_exp_bias, fwht_seed=0, audit=audit
            )
            deq = dequant_q8_g64_tile32(
                raw_main, n_rows, k_cols, scale_exp_bias=scale_exp_bias, fwht_seed=0
            )
        else:
            raise ValueError(f"Unsupported TILE32 qtype={qtype}")

        tflags = 0
        if use_fwht:
            tflags |= Q4_VID_TFLAG_FWHT64
        if qtype == Q4_QT_HVX_W4_G64 and eff_clip == "mse":
            tflags |= Q4_VID_TFLAG_MSE_CLIP

        plane_off = list(meta["plane_off"])
        raw_full = raw_main
        if emit_sum_l1_plane and qtype == Q4_QT_HVX_W4_G64:
            pad_len = align_up(len(raw_main), Q4_VID_ALIGN_HVX) - len(raw_main)
            sum_l1_off = len(raw_main) + pad_len
            sum_i16 = np.ascontiguousarray(meta["sum_w"], dtype="<i2").tobytes()
            l1_u16 = np.ascontiguousarray(meta["l1_w"], dtype="<u2").tobytes()
            raw_full = raw_main + (b"\x00" * pad_len) + sum_i16 + l1_u16
            plane_off[2] = sum_l1_off
            tflags |= Q4_VID_TFLAG_HAS_SUM_L1

        pm = compute_parity_metrics(a, deq)
        entries.append(
            {
                "name": name,
                "role_id": role_id,
                "block_id": block_id,
                "qtype": qtype,
                "layout_mode": Q4_LAYOUT_HVX_TILE32,
                "swizzle_id": Q4_SWZ_HVX_TILE32,
                "scale_exp_bias": int(scale_exp_bias),
                "flags": tflags,
                "dims": [n_rows, k_cols, 1, 1],
                "plane_off": tuple(plane_off),
                "fwht_block_size": 64 if use_fwht else 0,
                "fwht_seed": seed,
                "max_abs_group_sum_w": meta["max_abs_group_sum_w"],
                "max_group_l1_w": meta["max_group_l1_w"],
                "raw": raw_full,
            }
        )
        qname = QTYPE_NAMES[qtype]
        bytes_by_qtype[qname] = bytes_by_qtype.get(qname, 0) + len(raw_full)
        parity_rows.append(
            {
                "name": name,
                "qtype": qname,
                "shape": [n_rows, k_cols],
                "packed_bytes": len(raw_full),
                "fwht64": use_fwht,
                "clip_mode": eff_clip if qtype == Q4_QT_HVX_W4_G64 else "absmax",
                "max_abs_group_sum_w": meta["max_abs_group_sum_w"],
                "max_group_l1_w": meta["max_group_l1_w"],
                **pm,
            }
        )

    def _add_global_linear(name: str, role_id: int, w_arr: np.ndarray, *, pin_bf16: bool) -> None:
        if pin_bf16 or (w_arr.shape[1] % 256) != 0 or global_policy == "all_bf16":
            _add_bf16(name, role_id, -1, w_arr)
        elif global_policy == "all_w4":
            _add_tile32(name, role_id, -1, w_arr, qtype=Q4_QT_HVX_W4_G64, sensitive=True)
        else:
            _add_tile32(name, role_id, -1, w_arr, qtype=Q4_QT_HVX_Q8_G64, sensitive=False)

    # 1. Global boundary & conditioning tensors (strictly deterministic order)
    _add_global_linear("global.proj_in.w", Q4_VID_ROLE_PROJ_IN, store.read_f32(f"{pfx}{pi_name}.weight"), pin_bf16=True)
    _add_fp32("global.proj_in.b", Q4_VID_ROLE_BIAS, -1, store.read_f32(f"{pfx}{pi_name}.bias"))
    _add_global_linear("global.proj_out.w", Q4_VID_ROLE_PROJ_OUT, store.read_f32(f"{pfx}proj_out.weight"), pin_bf16=True)
    _add_fp32("global.proj_out.b", Q4_VID_ROLE_BIAS, -1, store.read_f32(f"{pfx}proj_out.bias"))
    _add_fp32("global.scale_shift_table", Q4_VID_ROLE_FINAL_SCALE_SHIFT, -1, store.read_f32(f"{pfx}scale_shift_table"))

    _add_global_linear(
        "global.time_emb.l1.w",
        Q4_VID_ROLE_TIME_EMB_L1,
        store.read_f32(f"{pfx}{tm_name}.emb.timestep_embedder.linear_1.weight"),
        pin_bf16=True,
    )
    _add_fp32("global.time_emb.l1.b", Q4_VID_ROLE_BIAS, -1, store.read_f32(f"{pfx}{tm_name}.emb.timestep_embedder.linear_1.bias"))
    _add_global_linear(
        "global.time_emb.l2.w",
        Q4_VID_ROLE_TIME_EMB_L2,
        store.read_f32(f"{pfx}{tm_name}.emb.timestep_embedder.linear_2.weight"),
        pin_bf16=True,
    )
    _add_fp32("global.time_emb.l2.b", Q4_VID_ROLE_BIAS, -1, store.read_f32(f"{pfx}{tm_name}.emb.timestep_embedder.linear_2.bias"))
    _add_global_linear(
        "global.time_linear.w",
        Q4_VID_ROLE_TIME_LINEAR,
        store.read_f32(f"{pfx}{tm_name}.linear.weight"),
        pin_bf16=False,
    )
    _add_fp32("global.time_linear.b", Q4_VID_ROLE_BIAS, -1, store.read_f32(f"{pfx}{tm_name}.linear.bias"))

    _add_global_linear(
        "global.caption.l1.w",
        Q4_VID_ROLE_CAPTION_L1,
        store.read_f32(f"{pfx}caption_projection.linear_1.weight"),
        pin_bf16=False,
    )
    _add_fp32("global.caption.l1.b", Q4_VID_ROLE_BIAS, -1, store.read_f32(f"{pfx}caption_projection.linear_1.bias"))
    _add_global_linear(
        "global.caption.l2.w",
        Q4_VID_ROLE_CAPTION_L2,
        store.read_f32(f"{pfx}caption_projection.linear_2.weight"),
        pin_bf16=False,
    )
    _add_fp32("global.caption.l2.b", Q4_VID_ROLE_BIAS, -1, store.read_f32(f"{pfx}caption_projection.linear_2.bias"))

    # 2. Per-block LTX-Video-2B DiT tensors (28 blocks, W4_G64 TILE32 + FP32 norms/biases/AdaLN)
    for b in range(schema["num_layers"]):
        bp = f"{pfx}transformer_blocks.{b}."
        tag = f"blk.{b:02d}"

        _add_fp32(f"{tag}.scale_shift_table", Q4_VID_ROLE_BLK_SCALE_SHIFT, b, store.read_f32(f"{bp}scale_shift_table"))
        _add_fp32(f"{tag}.attn1.norm_q", Q4_VID_ROLE_BLK_ATTN1_QNORM, b, store.read_f32(f"{bp}attn1.{qn_key}.weight"))
        _add_fp32(f"{tag}.attn1.norm_k", Q4_VID_ROLE_BLK_ATTN1_KNORM, b, store.read_f32(f"{bp}attn1.{kn_key}.weight"))

        a1_q = store.read_f32(f"{bp}attn1.to_q.weight")
        a1_k = store.read_f32(f"{bp}attn1.to_k.weight")
        a1_v = store.read_f32(f"{bp}attn1.to_v.weight")
        a1_qb = store.read_f32(f"{bp}attn1.to_q.bias")
        a1_kb = store.read_f32(f"{bp}attn1.to_k.bias")
        a1_vb = store.read_f32(f"{bp}attn1.to_v.bias")
        if fuse_qkv:
            _add_tile32(
                f"{tag}.attn1.to_qkv.w",
                Q4_VID_ROLE_BLK_ATTN1_QKV,
                b,
                np.concatenate([a1_q, a1_k, a1_v], axis=0),
                qtype=Q4_QT_HVX_W4_G64,
                sensitive=True,
            )
            _add_fp32(f"{tag}.attn1.to_qkv.b", Q4_VID_ROLE_BIAS, b, np.concatenate([a1_qb, a1_kb, a1_vb], axis=0))
        else:
            _add_tile32(f"{tag}.attn1.to_q.w", Q4_VID_ROLE_BLK_ATTN1_Q, b, a1_q, qtype=Q4_QT_HVX_W4_G64, sensitive=True)
            _add_fp32(f"{tag}.attn1.to_q.b", Q4_VID_ROLE_BIAS, b, a1_qb)
            _add_tile32(f"{tag}.attn1.to_k.w", Q4_VID_ROLE_BLK_ATTN1_K, b, a1_k, qtype=Q4_QT_HVX_W4_G64, sensitive=True)
            _add_fp32(f"{tag}.attn1.to_k.b", Q4_VID_ROLE_BIAS, b, a1_kb)
            _add_tile32(f"{tag}.attn1.to_v.w", Q4_VID_ROLE_BLK_ATTN1_V, b, a1_v, qtype=Q4_QT_HVX_W4_G64, sensitive=True)
            _add_fp32(f"{tag}.attn1.to_v.b", Q4_VID_ROLE_BIAS, b, a1_vb)

        _add_tile32(
            f"{tag}.attn1.to_out.w",
            Q4_VID_ROLE_BLK_ATTN1_OUT,
            b,
            store.read_f32(f"{bp}attn1.to_out.0.weight"),
            qtype=Q4_QT_HVX_W4_G64,
            sensitive=True,
        )
        _add_fp32(f"{tag}.attn1.to_out.b", Q4_VID_ROLE_BIAS, b, store.read_f32(f"{bp}attn1.to_out.0.bias"))

        # Cross-Attention (attn2)
        _add_fp32(f"{tag}.attn2.norm_q", Q4_VID_ROLE_BLK_ATTN2_QNORM, b, store.read_f32(f"{bp}attn2.{qn_key}.weight"))
        _add_fp32(f"{tag}.attn2.norm_k", Q4_VID_ROLE_BLK_ATTN2_KNORM, b, store.read_f32(f"{bp}attn2.{kn_key}.weight"))
        _add_tile32(
            f"{tag}.attn2.to_q.w",
            Q4_VID_ROLE_BLK_ATTN2_Q,
            b,
            store.read_f32(f"{bp}attn2.to_q.weight"),
            qtype=Q4_QT_HVX_W4_G64,
            sensitive=True,
        )
        _add_fp32(f"{tag}.attn2.to_q.b", Q4_VID_ROLE_BIAS, b, store.read_f32(f"{bp}attn2.to_q.bias"))

        a2_k = store.read_f32(f"{bp}attn2.to_k.weight")
        a2_v = store.read_f32(f"{bp}attn2.to_v.weight")
        a2_kb = store.read_f32(f"{bp}attn2.to_k.bias")
        a2_vb = store.read_f32(f"{bp}attn2.to_v.bias")
        if fuse_qkv:
            _add_tile32(
                f"{tag}.attn2.to_kv.w",
                Q4_VID_ROLE_BLK_ATTN2_KV,
                b,
                np.concatenate([a2_k, a2_v], axis=0),
                qtype=Q4_QT_HVX_W4_G64,
                sensitive=True,
            )
            _add_fp32(f"{tag}.attn2.to_kv.b", Q4_VID_ROLE_BIAS, b, np.concatenate([a2_kb, a2_vb], axis=0))
        else:
            _add_tile32(f"{tag}.attn2.to_k.w", Q4_VID_ROLE_BLK_ATTN2_K, b, a2_k, qtype=Q4_QT_HVX_W4_G64, sensitive=True)
            _add_fp32(f"{tag}.attn2.to_k.b", Q4_VID_ROLE_BIAS, b, a2_kb)
            _add_tile32(f"{tag}.attn2.to_v.w", Q4_VID_ROLE_BLK_ATTN2_V, b, a2_v, qtype=Q4_QT_HVX_W4_G64, sensitive=True)
            _add_fp32(f"{tag}.attn2.to_v.b", Q4_VID_ROLE_BIAS, b, a2_vb)

        _add_tile32(
            f"{tag}.attn2.to_out.w",
            Q4_VID_ROLE_BLK_ATTN2_OUT,
            b,
            store.read_f32(f"{bp}attn2.to_out.0.weight"),
            qtype=Q4_QT_HVX_W4_G64,
            sensitive=True,
        )
        _add_fp32(f"{tag}.attn2.to_out.b", Q4_VID_ROLE_BIAS, b, store.read_f32(f"{bp}attn2.to_out.0.bias"))

        # FFN (GELU-approx)
        _add_tile32(
            f"{tag}.ff.up.w",
            Q4_VID_ROLE_BLK_FF_UP,
            b,
            store.read_f32(f"{bp}ff.net.0.proj.weight"),
            qtype=Q4_QT_HVX_W4_G64,
            sensitive=False,
        )
        _add_fp32(f"{tag}.ff.up.b", Q4_VID_ROLE_BIAS, b, store.read_f32(f"{bp}ff.net.0.proj.bias"))
        _add_tile32(
            f"{tag}.ff.down.w",
            Q4_VID_ROLE_BLK_FF_DOWN,
            b,
            store.read_f32(f"{bp}ff.net.2.weight"),
            qtype=Q4_QT_HVX_W4_G64,
            sensitive=False,
        )
        _add_fp32(f"{tag}.ff.down.b", Q4_VID_ROLE_BIAS, b, store.read_f32(f"{bp}ff.net.2.bias"))

    # 3. Assign 128B-aligned tensor offsets (starting at 4096B page-aligned data_off)
    tensor_table_off = Q4_VID_HEADER_BYTES
    tbl_bytes = len(entries) * Q4_VID_TENSOR_DESC_BYTES
    data_off = align_up(tensor_table_off + tbl_bytes, Q4_VID_ALIGN_PAGE)

    cur = data_off
    descs_packed: list[bytes] = []
    manifest_tensors: list[dict[str, Any]] = []
    for ent in entries:
        cur = align_up(cur, Q4_VID_ALIGN_HVX)
        raw = ent["raw"]
        tcrc = crc32_ieee(raw)
        tsha = hashlib.sha256(raw).hexdigest()
        ent["file_offset"] = cur
        ent["byte_size"] = len(raw)
        ent["tensor_crc32"] = tcrc
        descs_packed.append(
            struct.pack(
                TENSOR_DESC_FMT,
                _pad_bytes(ent["name"], 48),
                ent["role_id"],
                ent["block_id"],
                ent["qtype"],
                ent["layout_mode"],
                ent["swizzle_id"],
                ent["scale_exp_bias"],
                ent["flags"],
                ent["dims"][0],
                ent["dims"][1],
                ent["dims"][2],
                ent["dims"][3],
                0,
                cur,
                len(raw),
                ent["plane_off"][0],
                ent["plane_off"][1],
                ent["plane_off"][2],
                ent["plane_off"][3],
                ent["fwht_block_size"],
                ent["fwht_seed"],
                tcrc,
                ent["max_abs_group_sum_w"],
                ent["max_group_l1_w"],
            )
        )
        manifest_tensors.append(
            {
                "name": ent["name"],
                "qtype": QTYPE_NAMES[ent["qtype"]],
                "dims": ent["dims"][:2],
                "file_offset": cur,
                "byte_size": len(raw),
                "sha256": tsha,
                "crc32": f"0x{tcrc:08x}",
            }
        )
        cur += len(raw)

    # Embedded deterministic JSON SHA-256 manifest (128B aligned at tail)
    manifest_off = align_up(cur, Q4_VID_ALIGN_HVX)
    manifest_obj = {
        "schema": "harmony_q4vid_manifest_v1",
        "arch": "ltx-video-2b",
        "num_layers": schema["num_layers"],
        "hidden_size": schema["hidden_size"],
        "ffn_dim": schema["ffn_dim"],
        "n_heads": schema["n_heads"],
        "head_dim": schema["head_dim"],
        "fwht_mode": fwht_mode,
        "clip_mode": clip_mode,
        "global_policy": global_policy,
        "fuse_qkv": fuse_qkv,
        "scale_exp_bias": scale_exp_bias,
        "scale_audit": audit.to_dict(),
        "tensors": manifest_tensors,
    }
    manifest_bytes = (json.dumps(manifest_obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    total_file_bytes = manifest_off + len(manifest_bytes)

    # Compute FIPS 180-4 payload SHA-256 over [tensor_table_off .. total_file_bytes)
    payload_sha = hashlib.sha256()
    pos = tensor_table_off

    def _sha_pad_to(target: int) -> None:
        nonlocal pos
        if target > pos:
            payload_sha.update(b"\x00" * (target - pos))
            pos = target

    for d in descs_packed:
        payload_sha.update(d)
        pos += len(d)
    _sha_pad_to(data_off)
    for ent in entries:
        _sha_pad_to(ent["file_offset"])
        payload_sha.update(ent["raw"])
        pos += ent["byte_size"]
    _sha_pad_to(manifest_off)
    payload_sha.update(manifest_bytes)
    pos += len(manifest_bytes)
    assert pos == total_file_bytes

    payload_digest = payload_sha.digest()
    source_digest = store.source_manifest_sha256()

    flags = Q4_VID_FLAG_IS_DISTILLED | Q4_VID_FLAG_FP32_ADALN | Q4_VID_FLAG_HAS_PAYLOAD_SHA256 | Q4_VID_FLAG_HAS_MANIFEST
    if license_spdx in ("Apache-2.0", "MIT"):
        flags |= Q4_VID_FLAG_COMMERCIAL_OK
    if fwht_mode != "none":
        flags |= Q4_VID_FLAG_HAS_FWHT64
    if clip_mode == "mse":
        flags |= Q4_VID_FLAG_HAS_MSE_CLIP
    if fuse_qkv:
        flags |= Q4_VID_FLAG_FUSED_QKV

    qprof = f"ltx2b-w4g64-fwht_{fwht_mode}-clip_{clip_mode}-{global_policy}"
    sa = audit.to_tuple()
    hdr_prefix = struct.pack(
        HEADER_PREFIX_FMT,
        Q4_VID_MAGIC,
        Q4_VID_FMT_VERSION,
        Q4_VID_HEADER_BYTES,
        Q4_VID_ARCH_LTX_VIDEO_2B,
        Q4_VID_COMP_DIT,
        flags,
        schema["num_layers"],
        schema["hidden_size"],
        schema["ffn_dim"],
        schema["n_heads"],
        schema["head_dim"],
        schema["in_channels"],
        schema["out_channels"],
        schema["caption_channels"],
        schema["cross_attn_dim"],
        1,
        1,
        int(default_steps),
        float(LTX2B_NORM_EPS),
        float(LTX2B_ROPE_THETA),
        0.25,
        int(scale_exp_bias),
        len(entries),
        0,
        tensor_table_off,
        data_off,
        total_file_bytes,
        manifest_off,
        len(manifest_bytes),
        sa[0],
        sa[1],
        sa[2],
        sa[3],
        sa[4],
        sa[5],
        sa[6],
        sa[7],
        _pad_bytes(license_spdx, 32),
        _pad_bytes(qprof, 64),
        source_digest,
        payload_digest,
    )
    assert len(hdr_prefix) == HEADER_CRC_OFF
    hdr_crc = crc32_ieee(hdr_prefix)
    header_full = hdr_prefix + struct.pack("<I", hdr_crc) + b"\x00" * (Q4_VID_HEADER_BYTES - HEADER_CRC_OFF - 4)
    assert len(header_full) == Q4_VID_HEADER_BYTES

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    file_sha = hashlib.sha256()
    written = 0

    def _emit(f: Any, chunk: bytes) -> None:
        nonlocal written
        if chunk:
            f.write(chunk)
            file_sha.update(chunk)
            written += len(chunk)

    def _pad_to(f: Any, target: int) -> None:
        if target < written:
            raise AssertionError(f"Overlapping section: target={target} < written={written}")
        if target > written:
            _emit(f, b"\x00" * (target - written))

    with tmp_path.open("wb") as f:
        _emit(f, header_full)
        _pad_to(f, tensor_table_off)
        for d in descs_packed:
            _emit(f, d)
        _pad_to(f, data_off)
        for ent in entries:
            _pad_to(f, ent["file_offset"])
            _emit(f, ent["raw"])
        _pad_to(f, manifest_off)
        _emit(f, manifest_bytes)

    assert written == total_file_bytes
    os.replace(tmp_path, out_path)

    # Aggregate parity stats across all W4_G64 layers
    w4_rows = [r for r in parity_rows if r["qtype"] == "W4_G64"]
    w4_summary = {
        "count": len(w4_rows),
        "min_cos_sim": min((r["cos_sim"] for r in w4_rows), default=1.0),
        "mean_cos_sim": round(sum(r["cos_sim"] for r in w4_rows) / max(1, len(w4_rows)), 6),
        "min_sqnr_db": min((r["sqnr_db"] for r in w4_rows), default=99.0),
        "mean_sqnr_db": round(sum(r["sqnr_db"] for r in w4_rows) / max(1, len(w4_rows)), 3),
        "max_abs_err": max((r["max_abs_err"] for r in w4_rows), default=0.0),
    }

    ver = verify_q4vid_file(out_path, check_sha256=True, check_tensor_crc32=True)
    return {
        "out_path": str(out_path),
        "verified": ver["verified"],
        "total_bytes": total_file_bytes,
        "total_mb": round(total_file_bytes / 1e6, 3),
        "total_gb": round(total_file_bytes / 1e9, 4),
        "header_crc32": f"0x{hdr_crc:08x}",
        "payload_sha256": payload_digest.hex(),
        "file_sha256": file_sha.hexdigest(),
        "tensor_count": len(entries),
        "num_layers": schema["num_layers"],
        "hidden_size": schema["hidden_size"],
        "ffn_dim": schema["ffn_dim"],
        "bytes_by_qtype": bytes_by_qtype,
        "scale_audit": audit.to_dict(),
        "w4_g64_parity": w4_summary,
        "parity_tensors": parity_rows,
    }


def verify_q4vid_file(
    path: Path,
    *,
    check_sha256: bool = True,
    check_tensor_crc32: bool = True,
    check_manifest_hashes: bool = True,
) -> dict[str, Any]:
    """Fail-closed Q4VD binary verifier checking header CRC32, 128B align, SHA-256, & manifest."""
    p = Path(path)
    fsize = p.stat().st_size
    if fsize < Q4_VID_HEADER_BYTES:
        raise ValueError(f"Q4VD file truncated: {fsize} B < {Q4_VID_HEADER_BYTES} B")

    with p.open("rb") as f:
        hdr_raw = f.read(Q4_VID_HEADER_BYTES)
        prefix = hdr_raw[:HEADER_CRC_OFF]
        stored_crc = struct.unpack_from("<I", hdr_raw, HEADER_CRC_OFF)[0]
        calc_crc = crc32_ieee(prefix)
        if calc_crc != stored_crc:
            raise ValueError(f"Q4VD header CRC32 mismatch: calc=0x{calc_crc:08x} stored=0x{stored_crc:08x}")

        vals = struct.unpack(HEADER_PREFIX_FMT, prefix)
        magic, version, hdr_bytes, arch_id, comp_kind, flags = vals[0:6]
        (
            num_layers, hidden_size, ffn_dim, n_heads, head_dim,
            in_ch, out_ch, cap_ch, cross_dim, patch_sz, patch_t, def_steps,
        ) = vals[6:18]
        norm_eps, rope_theta, xattn_keep = vals[18:21]
        exp_bias = vals[21]
        tensor_count = vals[22]
        tensor_table_off, data_off, total_file_bytes, manifest_off, manifest_bytes = vals[24:29]
        sa_nan, sa_inf, sa_ovf, sa_sub, sa_zero, sa_flags, sa_min, sa_max = vals[29:37]
        license_b, qprof_b, src_sha, payload_sha_stored = vals[37:41]

        if magic != Q4_VID_MAGIC or version != Q4_VID_FMT_VERSION or hdr_bytes != Q4_VID_HEADER_BYTES:
            raise ValueError(f"Invalid Q4VD header: magic=0x{magic:08x} ver={version} hdr={hdr_bytes}")
        if total_file_bytes != fsize:
            raise ValueError(f"Q4VD file size mismatch: header={total_file_bytes} actual={fsize}")
        if (data_off % Q4_VID_ALIGN_PAGE) != 0 or data_off < Q4_VID_HEADER_BYTES or data_off > fsize:
            raise ValueError(f"Q4VD data_off={data_off} is not 4096B-aligned or out of bounds")
        if sa_nan != 0 or sa_inf != 0:
            raise ValueError(f"Q4VD scale_audit reports nan={sa_nan}, inf={sa_inf}")

        tbl_bytes = tensor_count * Q4_VID_TENSOR_DESC_BYTES
        if tensor_table_off != Q4_VID_HEADER_BYTES or tensor_table_off + tbl_bytes > data_off:
            raise ValueError("Q4VD tensor table out of bounds")

        # Full payload SHA-256 over [tensor_table_off .. total_file_bytes) — fail closed when check_sha256=True
        sha_ok = False
        if check_sha256:
            if (flags & Q4_VID_FLAG_HAS_PAYLOAD_SHA256) == 0 or payload_sha_stored == b"\x00" * 32:
                raise ValueError("Q4VD missing mandatory Q4_VID_FLAG_HAS_PAYLOAD_SHA256 flag or zero payload_sha256")
            f.seek(tensor_table_off)
            h = hashlib.sha256()
            rem = total_file_bytes - tensor_table_off
            while rem > 0:
                chunk = f.read(min(4 * 1024 * 1024, rem))
                if not chunk:
                    raise ValueError("Unexpected EOF during Q4VD payload SHA-256 verification")
                h.update(chunk)
                rem -= len(chunk)
            if h.digest() != payload_sha_stored:
                raise ValueError("Q4VD payload SHA-256 mismatch")
            sha_ok = True

        # Parse & validate manifest (fail closed if check_manifest_hashes=True and flag/manifest is absent)
        manifest_map: dict[str, dict[str, Any]] = {}
        if check_manifest_hashes and (flags & Q4_VID_FLAG_HAS_MANIFEST) == 0:
            raise ValueError("Q4VD missing mandatory Q4_VID_FLAG_HAS_MANIFEST flag")
        if flags & Q4_VID_FLAG_HAS_MANIFEST:
            if manifest_off < data_off or manifest_bytes == 0 or manifest_off + manifest_bytes > total_file_bytes:
                raise ValueError("Q4VD manifest out of bounds")
            if (manifest_off % Q4_VID_ALIGN_HVX) != 0:
                raise ValueError(f"Q4VD manifest_off={manifest_off} not 128B-aligned")
            f.seek(manifest_off)
            mobj = json.loads(f.read(manifest_bytes).decode("utf-8"))
            for mt in mobj.get("tensors", []):
                manifest_map[mt["name"]] = mt

        # Parse & validate every 128B tensor descriptor
        f.seek(tensor_table_off)
        tbl_raw = f.read(tbl_bytes)
        descs: list[dict[str, Any]] = []
        for i in range(tensor_count):
            td = struct.unpack_from(TENSOR_DESC_FMT, tbl_raw, i * Q4_VID_TENSOR_DESC_BYTES)
            name = td[0].split(b"\x00", 1)[0].decode("utf-8")
            role_id, block_id, qtype = td[1], td[2], td[3]
            layout_mode, swizzle_id, t_bias, t_flags = td[4], td[5], td[6], td[7]
            dims = list(td[8:12])
            foff, bsz = td[13], td[14]
            plane_off = list(td[15:19])
            fwht_bs, fwht_seed, tcrc = td[19], td[20], td[21]
            max_sum, max_l1 = td[22], td[23]

            if (foff % Q4_VID_ALIGN_HVX) != 0:
                raise ValueError(f"Tensor '{name}' file_offset={foff} is not 128B-aligned")
            if foff < data_off or foff + bsz > total_file_bytes:
                raise ValueError(f"Tensor '{name}' payload [{foff}, {foff + bsz}) out of bounds")
            if qtype in (Q4_QT_HVX_W4_G64, Q4_QT_HVX_Q8_G64):
                min_tile_b = tile32_expected_bytes(qtype, dims[0], dims[1])
                if min_tile_b == 0 or bsz < min_tile_b:
                    raise ValueError(f"TILE32 tensor '{name}' byte_size={bsz} < expected {min_tile_b}")

            if check_manifest_hashes and name not in manifest_map:
                raise ValueError(f"Tensor '{name}' missing from embedded Q4VD manifest")
            if check_tensor_crc32 or check_manifest_hashes:
                f.seek(foff)
                raw = f.read(bsz)
                if check_tensor_crc32 and crc32_ieee(raw) != tcrc:
                    raise ValueError(f"Tensor '{name}' CRC32 mismatch")
                if check_manifest_hashes:
                    if hashlib.sha256(raw).hexdigest() != manifest_map[name]["sha256"]:
                        raise ValueError(f"Tensor '{name}' manifest SHA-256 mismatch")

            descs.append(
                {
                    "name": name,
                    "role_id": role_id,
                    "block_id": block_id,
                    "qtype": qtype,
                    "layout_mode": layout_mode,
                    "swizzle_id": swizzle_id,
                    "scale_exp_bias": t_bias,
                    "flags": t_flags,
                    "dims": dims,
                    "file_offset": foff,
                    "byte_size": bsz,
                    "plane_off": plane_off,
                    "fwht_block_size": fwht_bs,
                    "fwht_seed": fwht_seed,
                    "crc32": tcrc,
                    "max_abs_group_sum_w": max_sum,
                    "max_group_l1_w": max_l1,
                }
            )

    return {
        "verified": True,
        "sha256_verified": sha_ok,
        "arch_id": arch_id,
        "component_kind": comp_kind,
        "flags": flags,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "ffn_dim": ffn_dim,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "in_channels": in_ch,
        "out_channels": out_ch,
        "caption_channels": cap_ch,
        "cross_attn_dim": cross_dim,
        "default_steps": def_steps,
        "norm_eps": norm_eps,
        "rope_theta": rope_theta,
        "xattn_default_keep_ratio": xattn_keep,
        "scale_exp_bias_default": exp_bias,
        "tensor_count": tensor_count,
        "total_bytes": total_file_bytes,
        "license_spdx": license_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
        "quant_profile": qprof_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
        "source_sha256": src_sha.hex(),
        "payload_sha256": payload_sha_stored.hex(),
        "header_crc32": f"0x{stored_crc:08x}",
        "tensors": descs,
    }


def read_q4vid_tensor_bytes(path: Path, desc: Mapping[str, Any]) -> bytes:
    with Path(path).open("rb") as f:
        f.seek(int(desc["file_offset"]))
        return f.read(int(desc["byte_size"]))


# =============================================================================
# 7. Synthetic Mini LTX-Video-2B Checkpoint Generator (Heavy-Tailed Realistic)
# =============================================================================

def build_synthetic_ltx2b_checkpoint(
    out_path: Path,
    *,
    num_layers: int = 2,
    hidden_size: int = 256,
    ffn_dim: int = 512,
    in_channels: int = 128,
    out_channels: int = 128,
    caption_channels: int = 512,
    single_file_schema: bool = False,
    seed: int = 20260417,
) -> Path:
    """Create a realistic heavy-tailed synthetic mini LTX-Video-2B `.safetensors` checkpoint."""
    rng = np.random.default_rng(seed)
    D, F = hidden_size, ffn_dim
    pfx = "model.diffusion_model." if single_file_schema else ""
    pi_name = "patchify_proj" if single_file_schema else "proj_in"
    tm_name = "adaln_single" if single_file_schema else "time_embed"
    qn = "q_norm" if single_file_schema else "norm_q"
    kn = "k_norm" if single_file_schema else "norm_k"

    def _heavy_w(shape: tuple[int, ...], scale: float) -> np.ndarray:
        # Realistic DiT weight distribution: Gaussian core + 2% heavy-tailed channel outliers
        base = rng.normal(0.0, scale, size=shape).astype(np.float32)
        if len(shape) == 2:
            mask = rng.random(shape) < 0.015
            outliers = rng.normal(0.0, scale * 4.5, size=shape).astype(np.float32)
            base = np.where(mask, outliers, base).astype(np.float32)
        return base

    tensors: dict[str, np.ndarray] = {
        f"{pfx}{pi_name}.weight": _heavy_w((D, in_channels), 0.04),
        f"{pfx}{pi_name}.bias": rng.normal(0.0, 0.01, size=(D,)).astype(np.float32),
        f"{pfx}proj_out.weight": _heavy_w((out_channels, D), 0.04),
        f"{pfx}proj_out.bias": rng.normal(0.0, 0.01, size=(out_channels,)).astype(np.float32),
        f"{pfx}scale_shift_table": rng.normal(0.0, 0.05, size=(2, D)).astype(np.float32),
        f"{pfx}{tm_name}.emb.timestep_embedder.linear_1.weight": _heavy_w((D, LTX2B_TIME_EMB_DIM), 0.04),
        f"{pfx}{tm_name}.emb.timestep_embedder.linear_1.bias": rng.normal(0.0, 0.01, size=(D,)).astype(np.float32),
        f"{pfx}{tm_name}.emb.timestep_embedder.linear_2.weight": _heavy_w((D, D), 0.04),
        f"{pfx}{tm_name}.emb.timestep_embedder.linear_2.bias": rng.normal(0.0, 0.01, size=(D,)).astype(np.float32),
        f"{pfx}{tm_name}.linear.weight": _heavy_w((6 * D, D), 0.04),
        f"{pfx}{tm_name}.linear.bias": rng.normal(0.0, 0.01, size=(6 * D,)).astype(np.float32),
        f"{pfx}caption_projection.linear_1.weight": _heavy_w((D, caption_channels), 0.03),
        f"{pfx}caption_projection.linear_1.bias": rng.normal(0.0, 0.01, size=(D,)).astype(np.float32),
        f"{pfx}caption_projection.linear_2.weight": _heavy_w((D, D), 0.04),
        f"{pfx}caption_projection.linear_2.bias": rng.normal(0.0, 0.01, size=(D,)).astype(np.float32),
    }

    for b in range(num_layers):
        bp = f"{pfx}transformer_blocks.{b}."
        tensors[f"{bp}scale_shift_table"] = rng.normal(0.0, 0.05, size=(6, D)).astype(np.float32)
        for attn in ("attn1", "attn2"):
            tensors[f"{bp}{attn}.{qn}.weight"] = rng.uniform(0.85, 1.15, size=(D,)).astype(np.float32)
            tensors[f"{bp}{attn}.{kn}.weight"] = rng.uniform(0.85, 1.15, size=(D,)).astype(np.float32)
            for proj in ("to_q", "to_k", "to_v"):
                tensors[f"{bp}{attn}.{proj}.weight"] = _heavy_w((D, D), 0.04)
                tensors[f"{bp}{attn}.{proj}.bias"] = rng.normal(0.0, 0.01, size=(D,)).astype(np.float32)
            tensors[f"{bp}{attn}.to_out.0.weight"] = _heavy_w((D, D), 0.035)
            tensors[f"{bp}{attn}.to_out.0.bias"] = rng.normal(0.0, 0.01, size=(D,)).astype(np.float32)
        tensors[f"{bp}ff.net.0.proj.weight"] = _heavy_w((F, D), 0.04)
        tensors[f"{bp}ff.net.0.proj.bias"] = rng.normal(0.0, 0.01, size=(F,)).astype(np.float32)
        tensors[f"{bp}ff.net.2.weight"] = _heavy_w((D, F), 0.03)
        tensors[f"{bp}ff.net.2.bias"] = rng.normal(0.0, 0.01, size=(D,)).astype(np.float32)

    out_path = Path(out_path)
    write_safetensors_file(out_path, tensors)
    return out_path


# =============================================================================
# 8. CLI Entry Point
# =============================================================================

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic LTX-Video-2B W4_G64 (.q4vid / Q4VD) packer & verifier for Hexagon v81/v79."
    )
    parser.add_argument("--src", type=Path, default=None, help="LTX-Video-2B .safetensors file or Diffusers transformer/ dir")
    parser.add_argument("--out", type=Path, default=None, help="Output .q4vid file path")
    parser.add_argument(
        "--fwht64",
        choices=("all", "sensitive", "none"),
        default="all",
        help="FWHT-64 activation-matched weight rotation policy (default: all; fused in dsp_img U8 quant)",
    )
    parser.add_argument(
        "--clip-mode",
        choices=("mse", "absmax"),
        default="mse",
        help="Per-group-64 scale clipping mode (default: mse)",
    )
    parser.add_argument(
        "--global-policy",
        choices=("mixed_q8_bf16", "all_bf16", "all_w4"),
        default="mixed_q8_bf16",
        help="Precision policy for global conditioning layers (default: mixed_q8_bf16 -> ~1.052 GB)",
    )
    parser.add_argument("--no-fuse-qkv", action="store_true", help="Keep attn1 Q/K/V and attn2 K/V unfused")
    parser.add_argument("--emit-sum-l1-plane", action="store_true", help="Append 128B-aligned int16/uint16 group sum/L1 plane")
    parser.add_argument("--scale-exp-bias", type=int, default=Q4_SCALE_EXP_BIAS_DEFAULT, help="Non-FTZ scale exponent bias (default: 7)")
    parser.add_argument("--license-spdx", default="Apache-2.0", help="SPDX license tag embedded in header")
    parser.add_argument("--verify-only", type=Path, default=None, help="Verify an existing .q4vid file and exit")
    parser.add_argument("--estimate-ltx2b", action="store_true", help="Print exact 28-layer LTX-Video-2B byte budget and exit")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional JSON path for full per-tensor parity report")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.verify_only is not None:
        res = verify_q4vid_file(args.verify_only, check_sha256=True, check_tensor_crc32=True)
        out_res = {k: v for k, v in res.items() if k != "tensors"}
        print(json.dumps(out_res, indent=2))
        return 0

    if args.estimate_ltx2b:
        est = estimate_ltx2b_q4vid_bytes(
            global_policy=args.global_policy,
            fuse_qkv=not args.no_fuse_qkv,
            emit_sum_l1_plane=args.emit_sum_l1_plane,
        )
        print(json.dumps(est, indent=2))
        return 0

    if args.src is None or args.out is None:
        parser.error("Provide --src and --out (or --verify-only / --estimate-ltx2b)")

    summary = pack_ltx2b_to_q4vid(
        args.src,
        args.out,
        fwht_mode=args.fwht64,
        clip_mode=args.clip_mode,
        global_policy=args.global_policy,
        fuse_qkv=not args.no_fuse_qkv,
        scale_exp_bias=args.scale_exp_bias,
        emit_sum_l1_plane=args.emit_sum_l1_plane,
        license_spdx=args.license_spdx,
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    brief = {k: v for k, v in summary.items() if k != "parity_tensors"}
    print(json.dumps(brief, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
