#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""pack_image_q4img.py — Maximum-Quality Q4IM (.q4img) Image Packer & Verifier
for Qualcomm Hexagon v81/v79 (SM8850 / SM8750).

Emits exact `Q4IM` binary containers matching `include/q4_img_format.h` byte-for-byte:
  - `4096 B` `q4_img_header_t` (magic `"Q4IM"`, version 1, arch/geometry metadata,
    `q4_scale_audit_t` @176, `license_spdx` @208, `quant_profile` @240,
    `source_sha256` @304, `payload_sha256` @336, zero-filled `reserved[3728]` @368)
  - `128 B` `q4_img_tensor_desc_t` entries starting at `tensor_table_off = 4096`
  - `4096 B`-aligned auxiliary blobs (`preview_proj_off` 128x12 FP32 HexAnima x0->RGB
    matrix = 6 KiB; `vae_bn_off` contiguous FP32 `running_mean[C]` + `running_var[C]`)
  - `4096 B`-aligned tensor payloads for zero-copy `O_DIRECT` / `dma40` streaming
  - FIPS 180-4 `payload_sha256` covering `[tensor_table_off .. total_file_bytes)`

Hardware-native TILE32 `G=64` quantization (0-ULP parity with `dsp/q4_dequant_ref.c`
and `dsp/q4_matmul.c`, uniform Diamond-v2 `scale_exp_bias = +7`, zero FP16 subnormals):
  - `Q8_G64` (`Q4_QT_HVX_Q8_G64 = 40`): 33*K B/tile (`N % 32 == 0, K % 256 == 0`)
  - `W6_G64` (`Q4_QT_HVX_W6_G64 = 41`): 25*K B/tile (`N % 32 == 0, K % 512 == 0`)
  - `W4_G64` (`Q4_QT_HVX_W4_G64 = 42`): 17*K B/tile (`N % 32 == 0, K % 256 == 0`)
    with canonical balanced Rademacher `FWHT-64` (`seed=0x5134524D`,
    `Q4_FWHT_SIGN_LO=0x9D36C6A3596AC534`)
  - `BF16` (`Q4_QT_BF16 = 2`) & `F32` (`Q4_QT_F32 = 0`) row-major for pinned globals,
    norms, `O_DIRECT_ROW` `embed_tokens`, and full lossless `AutoencoderKLFlux2` VAE

Commercial License Guard (#1450 Commercial-First Future-Proofing):
  - Unlimited commercial builds (`Q4_IMG_FLAG_COMMERCIAL_OK = 1`) are ONLY permitted for
    verified Apache-2.0 / MIT architectures (`z_image`, `z_image_turbo`, `flux2_klein_4b`,
    `qwen3_4b_te`, `qwen3_vl_4b_te`, `vae_flux2`, `ming_image_02`, `ming_bailing_te`,
    `vae_qwen_wan`, `qwen_image_2512`, `firered_edit_11`).
  - Revenue-capped commercial builds (`flux3_klein_5b`) are tagged
    `"FLUX-Kommunity-v1.0 (<5M ARR)"` (`commercial_tier = "capped_5m_arr"`,
    `Q4_IMG_FLAG_COMMERCIAL_OK = 0` to keep cleanly distinguished from unlimited Apache-2.0).
  - Non-commercial BYOM architectures (`qwen_image_21`, `qwen_image_21_byom`) are ALWAYS
    tagged `"BYOM-RESEARCH-NC"` with `Q4_IMG_FLAG_COMMERCIAL_OK = 0` and refuse to pack
    unless `--allow-byom-noncommercial` is explicitly passed.

Usage:
  # Pack FLUX.2-klein-4B DiT (Q-Max W8_G64 + BF16 9 globals + FP32 AdaLN + HexAnima preview):
  python3 hw_quant/image/pack_image_q4img.py \\
      --arch flux2_klein_4b --profile q_max_w8 \\
      --src /path/to/flux2_klein_4b/transformer \\
      --out /path/to/flux2_klein_4b_dit_qmax.q4img

  # Pack Qwen3-4B Text Encoder (27L-only for FLUX.2-klein-4B, O_DIRECT BF16 embed_tokens):
  python3 hw_quant/image/pack_image_q4img.py \\
      --arch qwen3_4b_te --profile q_max_w8 --tap-layers 9,18,27 \\
      --src /path/to/qwen3_4b \\
      --out /path/to/qwen3_4b_te27_qmax.q4img

  # Pack AutoencoderKLFlux2 / FLUX.2-small-decoder VAE (full BF16 + FP32 BN stats):
  python3 hw_quant/image/pack_image_q4img.py \\
      --arch vae_flux2 --src /path/to/vae --out /path/to/vae_flux2_bf16.q4img

  # Verify an existing .q4img container (header, SHA-256, license guard, scale audit, dequant):
  python3 hw_quant/image/pack_image_q4img.py --verify /path/to/model.q4img
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open


# =============================================================================
# 1. Exact ABI Constants (`include/q4_format.h` & `include/q4_img_format.h`)
# =============================================================================

Q4_MAGIC_IMG = 0x4D493451        # "Q4IM" little-endian
Q4_IMG_FMT_VERSION = 1
Q4_IMG_ABI_VERSION = 1
Q4_IMG_HEADER_BYTES = 4096
Q4_IMG_DESC_BYTES = 128
Q4_ALIGN_PAGE = 4096
Q4_ALIGN_HVX = 128

# Canonical TILE32 & FWHT-64 constants (exact match to include/q4_format.h)
Q4_GROUP_SIZE = 64
Q4_TILE_ROWS = 32
Q4_CANONICAL_EXP_BIAS = 7        # 2^7 = 128x Diamond-v2 shift
Q4_CANONICAL_SHIFT = 128.0
Q4_FWHT_SEED_CANONICAL = 0x5134524D          # "Q4RM"
Q4_FWHT_SIGN_LO = 0x9D36C6A3596AC534         # popcount == 32 (lanes 0..63)
Q4_FWHT_SIGN_HI = 0x6A953C5AC356995A         # popcount == 32 (lanes 64..127)

FP16_MIN_NORMAL = math.ldexp(1.0, -14)       # 6.103515625e-5 (0x0400)
FP16_MAX_NORMAL = 65504.0
FP8_E4M3_MAX = 448.0                         # IEEE/OCP FP8 E4M3FN max finite value

# q4_qtype_t (include/q4_format.h & include/q4_img_format.h)
Q4_QT_F32 = 0
Q4_QT_F16 = 1
Q4_QT_BF16 = 2
Q4_QT_HVX_Q8_G64 = 40
Q4_QT_HVX_W6_G64 = 41
Q4_QT_HVX_W4_G64 = 42
Q4_QT_HVX_W3_G64 = 43
Q4_QT_HVX_W2_G64 = 44
Q4_QT_HVX_FP8_E4M3 = 48
Q4_IMG_QT_FP8_E4M3 = Q4_QT_HVX_FP8_E4M3
Q4_QT_HVX_FITQ_T4 = 63

# q4_layout_mode_t & q4_swizzle_id_t (include/q4_format.h)
Q4_LAYOUT_GGML_RAW = 0
Q4_LAYOUT_HVX_PLANAR = 1
Q4_LAYOUT_ROW_MAJOR = 3
Q4_LAYOUT_HVX_TILE32 = 5
Q4_LAYOUT_HVX_FITQ32 = 7

Q4_SWZ_NONE = 0
Q4_SWZ_HVX_TILE32 = 5

# q4_img_arch_t (include/q4_img_format.h + #1449 additive IDs 7 & 13)
Q4_IMG_ARCH_FLUX2_KLEIN_4B = 1
Q4_IMG_ARCH_Z_IMAGE_TURBO = 2
Q4_IMG_ARCH_QWEN_IMAGE_21 = 3
Q4_IMG_ARCH_MING_IMAGE_02 = 4
Q4_IMG_ARCH_QWEN_IMAGE_2512 = 5
Q4_IMG_ARCH_FIRERED_EDIT_11 = 6
Q4_IMG_ARCH_FLUX3_KLEIN_5B = 7
Q4_IMG_ARCH_QWEN3_4B_TE = 10
Q4_IMG_ARCH_QWEN3_VL_8B_TE = 11
Q4_IMG_ARCH_MING_BAILING_TE = 12
Q4_IMG_ARCH_QWEN3_VL_4B_TE = 13
Q4_IMG_ARCH_VAE_FLUX2 = 20
Q4_IMG_ARCH_VAE_FLUX1 = 21
Q4_IMG_ARCH_VAE_QWEN21_RGBA = 22
Q4_IMG_ARCH_VAE_QWEN_WAN = 23

# q4_img_component_t
Q4_IMG_COMP_DIT = 1
Q4_IMG_COMP_TE = 2
Q4_IMG_COMP_VAE = 3
Q4_IMG_COMP_BUNDLE = 4

# Header flags (q4_img_header_t.flags)
Q4_IMG_FLAG_COMMERCIAL_OK = 1 << 0
Q4_IMG_FLAG_IS_DISTILLED = 1 << 1
Q4_IMG_FLAG_HAS_PREVIEW_PROJ = 1 << 2
Q4_IMG_FLAG_HAS_VAE_BN = 1 << 3
Q4_IMG_FLAG_FP32_ADALN = 1 << 4

# Per-tensor flags (q4_img_tensor_desc_t.flags, uint8_t)
Q4_IMG_TFLAG_BF16_PINNED = 1 << 0
Q4_IMG_TFLAG_FP32_ACCUM_REQ = 1 << 1
Q4_IMG_TFLAG_FWHT64 = 1 << 2
Q4_IMG_TFLAG_O_DIRECT_ROW = 1 << 3
Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16 = 1 << 4
Q4_IMG_TFLAG_HAS_SVD_LOWRANK = 1 << 5
Q4_IMG_TFLAG_SVD_FACTOR_A = 1 << 6
Q4_IMG_TFLAG_SVD_FACTOR_B = 1 << 7

# Canonical tensor role IDs (q4_img_role_t, exact match to include/q4_img_format.h)
Q4_IMG_ROLE_UNKNOWN = 0
Q4_IMG_ROLE_IMG_IN = 1
Q4_IMG_ROLE_TXT_IN = 2
Q4_IMG_ROLE_TIME_IN_0 = 3
Q4_IMG_ROLE_TIME_IN_1 = 4
Q4_IMG_ROLE_MOD_DOUBLE_IMG = 5
Q4_IMG_ROLE_MOD_DOUBLE_TXT = 6
Q4_IMG_ROLE_MOD_SINGLE = 7
Q4_IMG_ROLE_FINAL_ADALN = 8
Q4_IMG_ROLE_FINAL_LINEAR = 9

Q4_IMG_ROLE_DBL_IMG_QKV = 20
Q4_IMG_ROLE_DBL_IMG_PROJ = 21
Q4_IMG_ROLE_DBL_IMG_MLP_UP = 22
Q4_IMG_ROLE_DBL_IMG_MLP_DOWN = 23
Q4_IMG_ROLE_DBL_IMG_Q_NORM = 24
Q4_IMG_ROLE_DBL_IMG_K_NORM = 25
Q4_IMG_ROLE_DBL_TXT_QKV = 30
Q4_IMG_ROLE_DBL_TXT_PROJ = 31
Q4_IMG_ROLE_DBL_TXT_MLP_UP = 32
Q4_IMG_ROLE_DBL_TXT_MLP_DOWN = 33
Q4_IMG_ROLE_DBL_TXT_Q_NORM = 34
Q4_IMG_ROLE_DBL_TXT_K_NORM = 35

Q4_IMG_ROLE_SGL_LINEAR1 = 40
Q4_IMG_ROLE_SGL_LINEAR2 = 41
Q4_IMG_ROLE_SGL_Q_NORM = 42
Q4_IMG_ROLE_SGL_K_NORM = 43
Q4_IMG_ROLE_SGL_ADALN = 44
Q4_IMG_ROLE_SGL_QKV = 45
Q4_IMG_ROLE_SGL_ATTN_OUT = 46
Q4_IMG_ROLE_SGL_MLP_GATE = 47
Q4_IMG_ROLE_SGL_MLP_UP = 48
Q4_IMG_ROLE_SGL_MLP_DOWN = 49

Q4_IMG_ROLE_TE_EMBED_TOKENS = 60
Q4_IMG_ROLE_TE_INPUT_NORM = 61
Q4_IMG_ROLE_TE_Q_PROJ = 62
Q4_IMG_ROLE_TE_K_PROJ = 63
Q4_IMG_ROLE_TE_V_PROJ = 64
Q4_IMG_ROLE_TE_O_PROJ = 65
Q4_IMG_ROLE_TE_Q_NORM = 66
Q4_IMG_ROLE_TE_K_NORM = 67
Q4_IMG_ROLE_TE_POST_NORM = 68
Q4_IMG_ROLE_TE_GATE_PROJ = 69
Q4_IMG_ROLE_TE_UP_PROJ = 70
Q4_IMG_ROLE_TE_DOWN_PROJ = 71
Q4_IMG_ROLE_TE_FINAL_NORM = 72
Q4_IMG_ROLE_TE_MOE_ROUTER = 73
Q4_IMG_ROLE_TE_MOE_EXPERTS = 74
Q4_IMG_ROLE_TE_MOE_SHARED = 75
Q4_IMG_ROLE_TE_CONNECTOR = 76
Q4_IMG_ROLE_TE_VISION = 77

Q4_IMG_ROLE_VAE_GENERIC = 80
Q4_IMG_ROLE_VAE_BN_MEAN = 81
Q4_IMG_ROLE_VAE_BN_VAR = 82

# Commercial License Guard sets (#1450 Commercial-First Future-Proofing)
PERMISSIVE_COMMERCIAL_SPDX = frozenset({"Apache-2.0", "MIT"})
FLUX_KOMMUNITY_SPDX = "FLUX-Kommunity-v1.0 (<5M ARR)"
COMMERCIAL_CAPPED_SPDX = frozenset({FLUX_KOMMUNITY_SPDX})
COMMERCIAL_CAPPED_ARCH_IDS = frozenset({
    Q4_IMG_ARCH_FLUX3_KLEIN_5B,
})
NONCOMMERCIAL_BYOM_SPDX = "BYOM-RESEARCH-NC"
NONCOMMERCIAL_ARCH_IDS = frozenset({
    Q4_IMG_ARCH_QWEN_IMAGE_21,
    Q4_IMG_ARCH_QWEN3_VL_8B_TE,
    Q4_IMG_ARCH_VAE_QWEN21_RGBA,
})

# Exact binary struct layouts verified against include/q4_img_format.h _Static_asserts
_IMG_TDESC_FMT = "<IhHBBbB4I4xQQII4I56s"
assert struct.calcsize(_IMG_TDESC_FMT) == Q4_IMG_DESC_BYTES
assert struct.calcsize("<IhHBBbB4I4x") == 32   # file_offset @ 32
assert struct.calcsize("<IhHBBbB4I4xQQII4I") == 72  # reserved @ 72

_IMG_HDR_FMT = "<17I4IffIff4IQIIQQQIIQ6I2f32s64s32s32s3728s"
assert struct.calcsize(_IMG_HDR_FMT) == Q4_IMG_HEADER_BYTES
assert struct.calcsize("<17I4IffIff4I") == 120  # tensor_table_off @ 120
assert struct.calcsize("<17I4IffIff4IQIIQQQIIQ") == 176  # scale_audit @ 176
assert struct.calcsize("<17I4IffIff4IQIIQQQIIQ6I2f32s64s32s") == 336  # payload_sha256 @ 336
assert struct.calcsize("<17I4IffIff4IQIIQQQIIQ6I2f32s64s32s32s") == 368  # reserved @ 368

# HexAnima x0 -> RGB linear preview projection geometry: 128 latent ch -> 12 (2x2 RGB patch)
PREVIEW_PROJ_SHAPE = (128, 12)
PREVIEW_PROJ_BYTES = PREVIEW_PROJ_SHAPE[0] * PREVIEW_PROJ_SHAPE[1] * 4  # 6,144 B (6 KiB)


class LicenseGuardError(RuntimeError):
    """Raised when a non-commercial/BYOM pack violates the Commercial License Guard."""


class VerifyError(RuntimeError):
    """Raised when a .q4img container fails structural, SHA-256, or audit verification."""


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def qtype_name(qtype: int) -> str:
    return {
        Q4_QT_F32: "F32",
        Q4_QT_F16: "F16",
        Q4_QT_BF16: "BF16",
        Q4_QT_HVX_Q8_G64: "Q8_G64",
        Q4_QT_HVX_W6_G64: "W6_G64",
        Q4_QT_HVX_W4_G64: "W4_G64",
        Q4_QT_HVX_W3_G64: "W3_G64",
        Q4_QT_HVX_W2_G64: "W2_G64",
        Q4_IMG_QT_FP8_E4M3: "FP8_E4M3",
        Q4_QT_HVX_FITQ_T4: "FITQ_T4",
    }.get(int(qtype), f"QT_{qtype}")


def q4_tile32_bytes(qtype: int, k_cols: int) -> int:
    """Exact mirror of `q4_tile32_bytes()` in `dsp/q4_dequant_ref.c:251`."""
    if qtype == Q4_QT_HVX_Q8_G64:
        return 0 if (k_cols % 256) else 33 * k_cols
    if qtype == Q4_QT_HVX_W6_G64:
        return 0 if (k_cols % 512) else 25 * k_cols
    if qtype == Q4_QT_HVX_W4_G64:
        return 0 if (k_cols % 256) else 17 * k_cols
    if qtype == Q4_QT_HVX_W3_G64:
        return 0 if (k_cols % 512) else 13 * k_cols
    if qtype == Q4_QT_HVX_W2_G64:
        return 0 if (k_cols % 512) else 9 * k_cols
    return 0


def q4_tile32_plane_off(qtype: int, k_cols: int) -> Tuple[int, int, int, int]:
    """Intra-tile offsets `[lo, hi, scales, bias]` matching `dsp/q4_dequant_ref.c`."""
    if qtype == Q4_QT_HVX_Q8_G64:
        return (0, 32 * k_cols, 0, 0)
    if qtype == Q4_QT_HVX_W6_G64:
        return (0, 16 * k_cols, 24 * k_cols, 0)
    if qtype == Q4_QT_HVX_W4_G64:
        return (0, 16 * k_cols, 0, 0)
    if qtype == Q4_QT_HVX_W3_G64:
        return (0, 8 * k_cols, 12 * k_cols, 0)
    if qtype == Q4_QT_HVX_W2_G64:
        return (0, 8 * k_cols, 0, 0)
    return (0, 0, 0, 0)


# =============================================================================
# 2. Architecture & Profile Registry
# =============================================================================

@dataclasses.dataclass(frozen=True)
class ArchSpec:
    cli_name: str
    arch_id: int
    component_kind: int
    license_spdx: str
    commercial_ok: bool
    is_distilled: bool
    fp32_adaln: bool
    hidden_size: int
    mlp_dim: int
    n_double_layers: int
    n_single_layers: int
    n_refiner_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    in_channels: int
    txt_dim: int
    n_rope_axes: int
    rope_axes_dims: Tuple[int, int, int, int]
    rope_theta: float
    norm_eps: float
    default_steps: int
    default_cfg: float
    flow_base_shift: float
    default_tap_layers: Tuple[int, int, int, int]
    profile_prefix: str
    embed_preview_default: bool


ARCH_SPECS: Dict[str, ArchSpec] = {
    "flux2_klein_4b": ArchSpec(
        cli_name="flux2_klein_4b",
        arch_id=Q4_IMG_ARCH_FLUX2_KLEIN_4B,
        component_kind=Q4_IMG_COMP_DIT,
        license_spdx="Apache-2.0",
        commercial_ok=True,
        is_distilled=True,
        fp32_adaln=True,
        hidden_size=3072,
        mlp_dim=9216,
        n_double_layers=5,
        n_single_layers=20,
        n_refiner_layers=0,
        n_heads=24,
        n_kv_heads=24,
        head_dim=128,
        in_channels=128,
        txt_dim=7680,
        n_rope_axes=4,
        rope_axes_dims=(32, 32, 32, 32),
        rope_theta=2000.0,
        norm_eps=1e-6,
        default_steps=4,
        default_cfg=1.0,
        flow_base_shift=0.5,
        default_tap_layers=(9, 18, 27, 0),
        profile_prefix="flux2-klein-4b",
        embed_preview_default=True,
    ),
    "qwen3_4b_te": ArchSpec(
        cli_name="qwen3_4b_te",
        arch_id=Q4_IMG_ARCH_QWEN3_4B_TE,
        component_kind=Q4_IMG_COMP_TE,
        license_spdx="Apache-2.0",
        commercial_ok=True,
        is_distilled=False,
        fp32_adaln=False,
        hidden_size=2560,
        mlp_dim=9728,
        n_double_layers=0,
        n_single_layers=35,
        n_refiner_layers=0,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        in_channels=0,
        txt_dim=2560,
        n_rope_axes=1,
        rope_axes_dims=(128, 0, 0, 0),
        rope_theta=1000000.0,
        norm_eps=1e-6,
        default_steps=0,
        default_cfg=0.0,
        flow_base_shift=0.0,
        default_tap_layers=(9, 18, 27, 35),
        profile_prefix="qwen3-4b-te",
        embed_preview_default=False,
    ),
    "vae_flux2": ArchSpec(
        cli_name="vae_flux2",
        arch_id=Q4_IMG_ARCH_VAE_FLUX2,
        component_kind=Q4_IMG_COMP_VAE,
        license_spdx="Apache-2.0",
        commercial_ok=True,
        is_distilled=False,
        fp32_adaln=False,
        hidden_size=128,
        mlp_dim=512,
        n_double_layers=0,
        n_single_layers=0,
        n_refiner_layers=0,
        n_heads=1,
        n_kv_heads=1,
        head_dim=0,
        in_channels=128,
        txt_dim=0,
        n_rope_axes=0,
        rope_axes_dims=(0, 0, 0, 0),
        rope_theta=0.0,
        norm_eps=1e-6,
        default_steps=0,
        default_cfg=0.0,
        flow_base_shift=0.0,
        default_tap_layers=(0, 0, 0, 0),
        profile_prefix="vae-flux2",
        embed_preview_default=False,
    ),
    "z_image_turbo": ArchSpec(
        cli_name="z_image_turbo",
        arch_id=Q4_IMG_ARCH_Z_IMAGE_TURBO,
        component_kind=Q4_IMG_COMP_DIT,
        license_spdx="Apache-2.0",
        commercial_ok=True,
        is_distilled=True,
        fp32_adaln=True,
        hidden_size=3840,
        mlp_dim=10240,
        n_double_layers=0,
        n_single_layers=30,
        n_refiner_layers=2,
        n_heads=30,
        n_kv_heads=30,
        head_dim=128,
        in_channels=64,
        txt_dim=2560,
        n_rope_axes=3,
        rope_axes_dims=(32, 48, 48, 0),
        rope_theta=256.0,
        norm_eps=1e-5,
        default_steps=8,
        default_cfg=0.0,
        flow_base_shift=0.5,
        default_tap_layers=(35, 0, 0, 0),
        profile_prefix="z-image-turbo",
        embed_preview_default=False,
    ),
    "qwen_image_21_byom": ArchSpec(
        cli_name="qwen_image_21_byom",
        arch_id=Q4_IMG_ARCH_QWEN_IMAGE_21,
        component_kind=Q4_IMG_COMP_DIT,
        license_spdx=NONCOMMERCIAL_BYOM_SPDX,
        commercial_ok=False,
        is_distilled=True,
        fp32_adaln=True,
        hidden_size=3072,
        mlp_dim=12288,
        n_double_layers=0,
        n_single_layers=32,
        n_refiner_layers=0,
        n_heads=24,
        n_kv_heads=24,
        head_dim=128,
        in_channels=64,
        txt_dim=3584,
        n_rope_axes=3,
        rope_axes_dims=(16, 56, 56, 0),
        rope_theta=10000.0,
        norm_eps=1e-6,
        default_steps=8,
        default_cfg=1.0,
        flow_base_shift=0.5,
        default_tap_layers=(35, 0, 0, 0),
        profile_prefix="qwen-image-21-byom",
        embed_preview_default=False,
    ),
    "ming_image_02": ArchSpec(
        cli_name="ming_image_02",
        arch_id=Q4_IMG_ARCH_MING_IMAGE_02,
        component_kind=Q4_IMG_COMP_DIT,
        license_spdx="MIT",
        commercial_ok=True,
        is_distilled=True,
        fp32_adaln=True,
        hidden_size=3840,
        mlp_dim=10240,
        n_double_layers=0,
        n_single_layers=30,
        n_refiner_layers=2,
        n_heads=30,
        n_kv_heads=30,
        head_dim=128,
        in_channels=64,
        txt_dim=2048,
        n_rope_axes=3,
        rope_axes_dims=(32, 48, 48, 0),
        rope_theta=256.0,
        norm_eps=1e-5,
        default_steps=12,
        default_cfg=1.0,
        flow_base_shift=6.0,
        default_tap_layers=(5, 12, 20, 0),
        profile_prefix="ming-image-02",
        embed_preview_default=False,
    ),
    "ming_bailing_te": ArchSpec(
        cli_name="ming_bailing_te",
        arch_id=Q4_IMG_ARCH_MING_BAILING_TE,
        component_kind=Q4_IMG_COMP_TE,
        license_spdx="MIT",
        commercial_ok=True,
        is_distilled=False,
        fp32_adaln=False,
        hidden_size=2048,
        mlp_dim=512,
        n_double_layers=0,
        n_single_layers=20,
        n_refiner_layers=0,
        n_heads=16,
        n_kv_heads=4,
        head_dim=128,
        in_channels=0,
        txt_dim=2048,
        n_rope_axes=1,
        rope_axes_dims=(128, 0, 0, 0),
        rope_theta=600000.0,
        norm_eps=1e-6,
        default_steps=0,
        default_cfg=0.0,
        flow_base_shift=0.0,
        default_tap_layers=(5, 12, 20, 0),
        profile_prefix="ming-bailing-te",
        embed_preview_default=False,
    ),
    "vae_qwen_wan": ArchSpec(
        cli_name="vae_qwen_wan",
        arch_id=Q4_IMG_ARCH_VAE_QWEN_WAN,
        component_kind=Q4_IMG_COMP_VAE,
        license_spdx="Apache-2.0",
        commercial_ok=True,
        is_distilled=False,
        fp32_adaln=False,
        hidden_size=96,
        mlp_dim=384,
        n_double_layers=0,
        n_single_layers=0,
        n_refiner_layers=0,
        n_heads=1,
        n_kv_heads=1,
        head_dim=0,
        in_channels=16,
        txt_dim=0,
        n_rope_axes=0,
        rope_axes_dims=(0, 0, 0, 0),
        rope_theta=0.0,
        norm_eps=1e-6,
        default_steps=0,
        default_cfg=0.0,
        flow_base_shift=0.0,
        default_tap_layers=(0, 0, 0, 0),
        profile_prefix="vae-qwen-wan",
        embed_preview_default=False,
    ),
    "qwen_image_2512": ArchSpec(
        cli_name="qwen_image_2512",
        arch_id=Q4_IMG_ARCH_QWEN_IMAGE_2512,
        component_kind=Q4_IMG_COMP_DIT,
        license_spdx="Apache-2.0",
        commercial_ok=True,
        is_distilled=True,
        fp32_adaln=True,
        hidden_size=3072,
        mlp_dim=12288,
        n_double_layers=60,
        n_single_layers=0,
        n_refiner_layers=0,
        n_heads=24,
        n_kv_heads=24,
        head_dim=128,
        in_channels=64,
        txt_dim=3584,
        n_rope_axes=3,
        rope_axes_dims=(16, 56, 56, 0),
        rope_theta=10000.0,
        norm_eps=1e-6,
        default_steps=8,
        default_cfg=1.0,
        flow_base_shift=3.0,
        default_tap_layers=(35, 0, 0, 0),
        profile_prefix="qwen-image-2512",
        embed_preview_default=False,
    ),
    "firered_edit_11": ArchSpec(
        cli_name="firered_edit_11",
        arch_id=Q4_IMG_ARCH_FIRERED_EDIT_11,
        component_kind=Q4_IMG_COMP_DIT,
        license_spdx="Apache-2.0",
        commercial_ok=True,
        is_distilled=True,
        fp32_adaln=True,
        hidden_size=3072,
        mlp_dim=12288,
        n_double_layers=60,
        n_single_layers=0,
        n_refiner_layers=0,
        n_heads=24,
        n_kv_heads=24,
        head_dim=128,
        in_channels=64,
        txt_dim=3584,
        n_rope_axes=3,
        rope_axes_dims=(16, 56, 56, 0),
        rope_theta=10000.0,
        norm_eps=1e-6,
        default_steps=8,
        default_cfg=1.0,
        flow_base_shift=3.0,
        default_tap_layers=(35, 0, 0, 0),
        profile_prefix="firered-edit-11",
        embed_preview_default=False,
    ),
    "flux3_klein_5b": ArchSpec(
        cli_name="flux3_klein_5b",
        arch_id=Q4_IMG_ARCH_FLUX3_KLEIN_5B,
        component_kind=Q4_IMG_COMP_DIT,
        license_spdx=FLUX_KOMMUNITY_SPDX,
        commercial_ok=False,
        is_distilled=True,
        fp32_adaln=True,
        hidden_size=3072,
        mlp_dim=9216,
        n_double_layers=5,
        n_single_layers=28,
        n_refiner_layers=0,
        n_heads=24,
        n_kv_heads=24,
        head_dim=128,
        in_channels=128,
        txt_dim=20480,
        n_rope_axes=4,
        rope_axes_dims=(32, 32, 32, 32),
        rope_theta=2000.0,
        norm_eps=1e-6,
        default_steps=4,
        default_cfg=1.0,
        flow_base_shift=0.5,
        default_tap_layers=(9, 18, 27, 36),
        profile_prefix="flux3-klein-5b",
        embed_preview_default=True,
    ),
    "qwen3_vl_4b_te": ArchSpec(
        cli_name="qwen3_vl_4b_te",
        arch_id=Q4_IMG_ARCH_QWEN3_VL_4B_TE,
        component_kind=Q4_IMG_COMP_TE,
        license_spdx="Apache-2.0",
        commercial_ok=True,
        is_distilled=False,
        fp32_adaln=False,
        hidden_size=2560,
        mlp_dim=9728,
        n_double_layers=0,
        n_single_layers=36,
        n_refiner_layers=0,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        in_channels=0,
        txt_dim=2560,
        n_rope_axes=1,
        rope_axes_dims=(128, 0, 0, 0),
        rope_theta=5000000.0,
        norm_eps=1e-6,
        default_steps=0,
        default_cfg=0.0,
        flow_base_shift=0.0,
        default_tap_layers=(9, 18, 27, 36),
        profile_prefix="qwen3-vl-4b-te",
        embed_preview_default=False,
    ),
    "qwen_image_21": ArchSpec(
        cli_name="qwen_image_21",
        arch_id=Q4_IMG_ARCH_QWEN_IMAGE_21,
        component_kind=Q4_IMG_COMP_DIT,
        license_spdx=NONCOMMERCIAL_BYOM_SPDX,
        commercial_ok=False,
        is_distilled=True,
        fp32_adaln=True,
        hidden_size=4096,
        mlp_dim=12288,
        n_double_layers=0,
        n_single_layers=32,
        n_refiner_layers=0,
        n_heads=32,
        n_kv_heads=32,
        head_dim=128,
        in_channels=64,
        txt_dim=4096,
        n_rope_axes=3,
        rope_axes_dims=(16, 56, 56, 0),
        rope_theta=10000.0,
        norm_eps=1e-6,
        default_steps=8,
        default_cfg=1.0,
        flow_base_shift=0.5,
        default_tap_layers=(35, 0, 0, 0),
        profile_prefix="qwen-image-21",
        embed_preview_default=False,
    ),
    "z_image": ArchSpec(
        cli_name="z_image",
        arch_id=Q4_IMG_ARCH_Z_IMAGE_TURBO,
        component_kind=Q4_IMG_COMP_DIT,
        license_spdx="Apache-2.0",
        commercial_ok=True,
        is_distilled=False,
        fp32_adaln=True,
        hidden_size=3840,
        mlp_dim=10240,
        n_double_layers=0,
        n_single_layers=30,
        n_refiner_layers=2,
        n_heads=30,
        n_kv_heads=30,
        head_dim=128,
        in_channels=64,
        txt_dim=2560,
        n_rope_axes=3,
        rope_axes_dims=(32, 48, 48, 0),
        rope_theta=256.0,
        norm_eps=1e-5,
        default_steps=28,
        default_cfg=4.0,
        flow_base_shift=0.5,
        default_tap_layers=(35, 0, 0, 0),
        profile_prefix="z-image",
        embed_preview_default=False,
    ),
}

PROFILE_SPECS: Dict[str, Dict[str, Any]] = {
    "q_max_w8": {
        "base_fmt": "Q8_G64",
        "sens_fmt": "Q8_G64",
        "tag_suffix": "w8g64-bf16glob-v1",
    },
    "q_max_w8_row": {
        "base_fmt": "Q8_ROW",
        "sens_fmt": "Q8_ROW",
        "tag_suffix": "w8row-bf16glob-v1",
    },
    "fp8_e4m3": {
        "base_fmt": "FP8_E4M3",
        "sens_fmt": "FP8_E4M3",
        "tag_suffix": "fp8e4m3-bf16glob-v1",
    },
    "q_high_w6": {
        "base_fmt": "W6_G64",
        "sens_fmt": "Q8_G64",
        "tag_suffix": "w6g64-q8sens-bf16glob-v1",
    },
    "w4_svd_r128": {
        "base_fmt": "W4_SVD_R128",
        "sens_fmt": "Q8_G64",
        "tag_suffix": "w4g64-svdr128-bf16glob-v1",
    },
    "w4_svd_r64": {
        "base_fmt": "W4_SVD_R64",
        "sens_fmt": "Q8_G64",
        "tag_suffix": "w4g64-svdr64-bf16glob-v1",
    },
    "q_hadamard_w4_byom": {
        "base_fmt": "W4_FWHT",
        "sens_fmt": "Q8_G64",
        "tag_suffix": "w4fwht64-q8sens-bf16glob-v1",
    },
    # Peak-Photorealism Profiles (#1449):
    # - photo_fp8:       16 GB Near-Lossless (FP8_E4M3 bulk + BF16 boundaries & edge-2 attn/fused + Q8 edge-2 FFN + FP32 AdaLN)
    # - photo_w6:        12-16 GB Sweet Spot (W6_G64 bulk + Q8_G64 attn & edge-2 blocks + BF16 boundaries & FP32 AdaLN)
    # - photo_mixed_svd: 12 GB Peak Realism/Byte (Q8_G64 attn & edge-2 blocks + W4_G64+SVD-r32 FFN; 0 naive uniform W4!)
    "photo_fp8": {
        "base_fmt": "FP8_E4M3",
        "sens_fmt": "FP8_E4M3",
        "edge_attn_fmt": "BF16",
        "edge_ffn_fmt": "Q8_G64",
        "refiner_fmt": "Q8_G64",
        "adaln_bf16": True,
        "is_photo_profile": True,
        "tag_suffix": "photo-fp8-bf16edge-v1",
    },
    "photo_w6": {
        "base_fmt": "W6_G64",
        "sens_fmt": "Q8_G64",
        "edge_attn_fmt": "Q8_G64",
        "edge_ffn_fmt": "Q8_G64",
        "refiner_fmt": "Q8_G64",
        "adaln_bf16": True,
        "is_photo_profile": True,
        "tag_suffix": "photo-w6g64-edgeq8-v1",
    },
    "photo_mixed_svd": {
        "base_fmt": "W4_SVD_R32",
        "sens_fmt": "Q8_G64",
        "edge_attn_fmt": "Q8_G64",
        "edge_ffn_fmt": "Q8_G64",
        "refiner_fmt": "Q8_G64",
        "adaln_bf16": True,
        "is_photo_profile": True,
        "tag_suffix": "photo-mixed-q8attn-w4svdr32-v1",
    },
}


# =============================================================================
# 3. Canonical FWHT-64, Non-FTZ Scale Audit & Exact TILE32 Bit-Packer / Decoder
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
_H64_CACHE: Dict[str, torch.Tensor] = {}
_S64_CACHE: Dict[str, torch.Tensor] = {}


def _get_h64_s64(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = str(device)
    if key not in _H64_CACHE:
        _H64_CACHE[key] = torch.from_numpy(_H64_NP).to(device=device, dtype=torch.float32)
        _S64_CACHE[key] = torch.from_numpy(_S64_NP).to(device=device, dtype=torch.float32)
    return _H64_CACHE[key], _S64_CACHE[key]


def apply_fwht64(w: torch.Tensor, *, inverse: bool = False, use_signs: bool = True) -> torch.Tensor:
    """Apply canonical orthogonal Harmony FWHT-64 (`M = D * H_64 / 8`) along the last dim.

    Forward (`inverse=False`): `W @ M = (W * s64) @ H64`
    Inverse (`inverse=True`):  `W @ M^T = (W @ H64) * s64`
    """
    orig_shape = w.shape
    k = int(orig_shape[-1])
    if k % 64 != 0:
        raise ValueError(f"FWHT-64 requires last dim % 64 == 0, got {k}")
    h64, s64 = _get_h64_s64(w.device)
    x = w.float().reshape(-1, k // 64, 64)
    if not inverse:
        y = ((x * s64) @ h64) if use_signs else (x @ h64)
    else:
        y = ((x @ h64) * s64) if use_signs else (x @ h64)
    return y.reshape(orig_shape)


def apply_fwht64_np(w: np.ndarray, *, inverse: bool = False, use_signs: bool = True) -> np.ndarray:
    """NumPy equivalent of `apply_fwht64` for fast CPU verification."""
    orig_shape = w.shape
    k = int(orig_shape[-1])
    if k % 64 != 0:
        raise ValueError(f"FWHT-64 requires last dim % 64 == 0, got {k}")
    x = w.astype(np.float32, copy=False).reshape(-1, k // 64, 64)
    if not inverse:
        y = ((x * _S64_NP) @ _H64_NP) if use_signs else (x @ _H64_NP)
    else:
        y = ((x @ _H64_NP) * _S64_NP) if use_signs else (x @ _H64_NP)
    return y.reshape(orig_shape)


class ScaleAuditAccumulator:
    """Exact Python mirror of `q4_scale_audit_t` (`include/q4_format.h:284`)."""

    def __init__(self) -> None:
        self.total = 0
        self.nan_count = 0
        self.inf_count = 0
        self.overflow_count = 0
        self.subnormal_count = 0
        self.zero_count = 0
        self.min_abs_nonzero = float("inf")
        self.max_abs_scale = 0.0

    def update(self, rec: Dict[str, Any]) -> None:
        self.total += int(rec.get("total", 0))
        self.nan_count += int(rec.get("nan", 0))
        self.inf_count += int(rec.get("inf", 0))
        self.overflow_count += int(rec.get("overflow", 0))
        self.subnormal_count += int(rec.get("subnormal", 0))
        self.zero_count += int(rec.get("zero", 0))
        mn = float(rec.get("true_nz_min", 0.0))
        mx = float(rec.get("true_nz_max", 0.0))
        if mn > 0.0 and mn < self.min_abs_nonzero:
            self.min_abs_nonzero = mn
        if mx > self.max_abs_scale:
            self.max_abs_scale = mx

    def pack_tuple(self) -> Tuple[int, int, int, int, int, int, float, float]:
        mn = 0.0 if not math.isfinite(self.min_abs_nonzero) else float(self.min_abs_nonzero)
        flags = 0x3 if (self.nan_count == 0 and self.inf_count == 0 and self.subnormal_count == 0) else 0x1
        return (
            min(self.nan_count, 0xFFFFFFFF),
            min(self.inf_count, 0xFFFFFFFF),
            min(self.overflow_count, 0xFFFFFFFF),
            min(self.subnormal_count, 0xFFFFFFFF),
            min(self.zero_count, 0xFFFFFFFF),
            flags,
            mn,
            float(self.max_abs_scale),
        )

    def to_dict(self) -> Dict[str, Any]:
        tup = self.pack_tuple()
        return {
            "total": self.total,
            "nan_count": tup[0],
            "inf_count": tup[1],
            "overflow_count": tup[2],
            "subnormal_count": tup[3],
            "zero_count": tup[4],
            "flags": tup[5],
            "min_abs_nonzero": tup[6],
            "max_abs_scale": tup[7],
        }


def audit_fp16_scales(
    scales_u16: np.ndarray,
    *,
    label: str = "",
    fail_closed: bool = True,
    exp_bias: int = Q4_CANONICAL_EXP_BIAS,
) -> Dict[str, Any]:
    """Diamond-v3 ScaleAuditStats over raw IEEE-754 binary16 `uint16` scale words."""
    u16 = np.asarray(scales_u16, dtype=np.uint16)
    exp = (u16 >> 10) & 0x1F
    mant = u16 & 0x03FF
    n_nan = int(np.sum((exp == 31) & (mant != 0)))
    n_inf = int(np.sum((exp == 31) & (mant == 0)))
    n_ovf = int(np.sum((u16 & 0x7FFF) == 0x7BFF))
    n_zero = int(np.sum((exp == 0) & (mant == 0)))
    n_sub = int(np.sum((exp == 0) & (mant != 0)))
    if fail_closed and (n_nan + n_inf + n_sub) > 0:
        raise ValueError(
            f"ScaleAudit FAIL-CLOSED on {label}: nan={n_nan}, inf={n_inf}, subnormal={n_sub}"
        )
    fv = np.abs(u16.view(np.float16).astype(np.float32))
    nz = (fv > 0.0) & np.isfinite(fv)
    inv_sh = math.ldexp(1.0, -int(exp_bias))
    s_min = float(fv[nz].min()) if np.any(nz) else 0.0
    s_max = float(fv[nz].max()) if np.any(nz) else 0.0
    return {
        "total": int(u16.size),
        "nan": n_nan,
        "inf": n_inf,
        "overflow": n_ovf,
        "subnormal": n_sub,
        "zero": n_zero,
        "true_nz_min": s_min * inv_sh,
        "true_nz_max": s_max * inv_sh,
    }


def _scales_to_nonftz_f16(
    d_raw: torch.Tensor,
    *,
    exp_bias: int = Q4_CANONICAL_EXP_BIAS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert true positive scales `d_raw` -> biased non-FTZ FP16 `(s_f16, d_true_q)`.

    Flushes any FP16 subnormal (`0 < d_raw * 2^bias < 2^-14`) cleanly to `0.0` so
    `subnormal_count == 0` on both FTZ and non-FTZ Hexagon units, and fails closed
    on overflow (`>= 65504.0`) or non-finite values.
    """
    if not bool(torch.isfinite(d_raw).all().item()):
        raise ValueError("Non-finite scale encountered during quantization")
    shift = math.ldexp(1.0, int(exp_bias))
    inv_sh = math.ldexp(1.0, -int(exp_bias))
    s_shifted = d_raw.float() * shift
    if s_shifted.numel() > 0:
        mx = float(s_shifted.max().item())
        if mx >= FP16_MAX_NORMAL:
            raise OverflowError(f"FP16 scale overflow ({mx:.2f} >= {FP16_MAX_NORMAL}) at exp_bias={exp_bias}")
    sub_mask = (s_shifted > 0.0) & (s_shifted < FP16_MIN_NORMAL)
    s_clean = torch.where(sub_mask, torch.zeros_like(s_shifted), s_shifted)
    s_f16 = s_clean.to(torch.float16)
    # Bit-level guarantee against any edge-case rounding into subnormal range
    # (use int16 view since PyTorch CUDA does not implement bitwise_and for uint16)
    i16 = s_f16.view(torch.int16)
    sub_bits = ((i16 & 0x7C00) == 0) & ((i16 & 0x03FF) != 0)
    if bool(sub_bits.any().item()):
        i16 = torch.where(sub_bits, torch.zeros_like(i16), i16)
        s_f16 = i16.view(torch.float16)
    d_true_q = s_f16.float() * inv_sh
    return s_f16, d_true_q


def quantize_tile32_tensor(
    w: torch.Tensor,
    fmt: str,
    *,
    exp_bias: int = Q4_CANONICAL_EXP_BIAS,
    chunk_rows: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Quantize 2D `[N, K]` matrix to exact Harmony TILE32 `G=64` codes + biased FP16 scales.

    Returns `(q_np, scales_u16 [N, K//64], cos_sim, sqnr_db)` where `cos_sim` & `sqnr_db`
    are measured in original (unrotated) weight space against FP32 `w`.
    """
    if w.ndim != 2:
        raise ValueError(f"TILE32 requires 2D tensor, got shape {tuple(w.shape)}")
    n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
    if n_rows % Q4_TILE_ROWS != 0 or k_cols % Q4_GROUP_SIZE != 0:
        raise ValueError(f"TILE32 requires N%32==0 and K%64==0, got ({n_rows}, {k_cols})")
    ng = k_cols // Q4_GROUP_SIZE
    use_fwht = fmt.endswith("_FWHT")
    base_fmt = {
        "Q8_FWHT": "Q8_G64",
        "W6_FWHT": "W6_G64",
        "W4_FWHT": "W4_G64",
    }.get(fmt, fmt)

    if base_fmt == "Q8_G64":
        if k_cols % 256 != 0:
            raise ValueError(f"Q8_G64 TILE32 requires K%256==0, got K={k_cols}")
        q_out = np.empty((n_rows, k_cols), dtype=np.int8)
    elif base_fmt == "W6_G64":
        if k_cols % 512 != 0:
            raise ValueError(f"W6_G64 TILE32 requires K%512==0, got K={k_cols}")
        q_out = np.empty((n_rows, k_cols), dtype=np.uint8)
    elif base_fmt == "W4_G64":
        if k_cols % 256 != 0:
            raise ValueError(f"W4_G64 TILE32 requires K%256==0, got K={k_cols}")
        q_out = np.empty((n_rows, k_cols), dtype=np.uint8)
    else:
        raise ValueError(f"Unsupported TILE32 format: {fmt!r}")

    scales_out = np.empty((n_rows, ng), dtype=np.uint16)
    dot_sum = 0.0
    w_norm2 = 0.0
    wq_norm2 = 0.0
    diff_norm2 = 0.0

    # Round chunk_rows to multiple of 32
    step = max(32, (chunk_rows // 32) * 32)
    with torch.no_grad():
        for r0 in range(0, n_rows, step):
            r1 = min(n_rows, r0 + step)
            rc = r1 - r0
            wf = w[r0:r1].float()
            w_work = apply_fwht64(wf, inverse=False, use_signs=True) if use_fwht else wf
            wg = w_work.reshape(rc, ng, Q4_GROUP_SIZE)
            amax = wg.abs().amax(dim=-1)  # [rc, ng]

            if base_fmt == "Q8_G64":
                s_f16, d_q = _scales_to_nonftz_f16(amax / 127.0, exp_bias=exp_bias)
                d3 = d_q.unsqueeze(-1)
                nz = d3 > 0.0
                inv_d = torch.where(nz, 1.0 / d3.clamp_min(1e-30), torch.zeros_like(d3))
                q_t = torch.where(nz, torch.round(wg * inv_d).clamp(-127.0, 127.0), torch.zeros_like(wg))
                dq_work = (q_t * d3).reshape(rc, k_cols)
                q_out[r0:r1] = q_t.to(torch.int8).reshape(rc, k_cols).cpu().numpy()
                scales_out[r0:r1] = s_f16.view(torch.uint16).cpu().numpy()
            else:
                bits = 6 if base_fmt == "W6_G64" else 4
                nlev = 1 << bits
                bias = float(nlev - 1)
                alphas = (1.00, 0.97, 0.94) if bits == 6 else (1.00, 0.95, 0.90, 0.85, 0.80)
                best_err: Optional[torch.Tensor] = None
                best_s_f16: Optional[torch.Tensor] = None
                best_q: Optional[torch.Tensor] = None
                best_dq: Optional[torch.Tensor] = None
                for alpha in alphas:
                    s_f16, d_q = _scales_to_nonftz_f16((alpha * amax) / bias, exp_bias=exp_bias)
                    d3 = d_q.unsqueeze(-1)
                    nz = d3 > 0.0
                    inv_d = torch.where(nz, 1.0 / d3.clamp_min(1e-30), torch.zeros_like(d3))
                    q_t = torch.where(
                        nz,
                        torch.round((wg * inv_d + bias) * 0.5).clamp(0.0, float(nlev - 1)),
                        torch.zeros_like(wg),
                    )
                    dq_t = torch.where(nz, (2.0 * q_t - bias) * d3, torch.zeros_like(wg))
                    err = (wg - dq_t).pow(2).sum(dim=-1)  # [rc, ng]
                    if best_err is None:
                        best_err = err
                        best_s_f16 = s_f16
                        best_q = q_t
                        best_dq = dq_t
                    else:
                        better = err < best_err
                        best_err = torch.where(better, err, best_err)
                        best_s_f16 = torch.where(better, s_f16, best_s_f16)
                        m3 = better.unsqueeze(-1)
                        best_q = torch.where(m3, q_t, best_q)
                        best_dq = torch.where(m3, dq_t, best_dq)
                assert best_q is not None and best_s_f16 is not None and best_dq is not None
                dq_work = best_dq.reshape(rc, k_cols)
                q_out[r0:r1] = best_q.to(torch.uint8).reshape(rc, k_cols).cpu().numpy()
                scales_out[r0:r1] = best_s_f16.view(torch.uint16).cpu().numpy()

            # Compare in original weight space (for FWHT, orthogonal transform preserves inner products
            # & L2 error, and inverse-rotating verifies round-trip identity as well)
            dq_orig = apply_fwht64(dq_work, inverse=True, use_signs=True) if use_fwht else dq_work
            w_flat = wf.reshape(-1).double()
            dq_flat = dq_orig.reshape(-1).double()
            dot_sum += float(torch.dot(w_flat, dq_flat).item())
            w_norm2 += float(torch.dot(w_flat, w_flat).item())
            wq_norm2 += float(torch.dot(dq_flat, dq_flat).item())
            diff = w_flat - dq_flat
            diff_norm2 += float(torch.dot(diff, diff).item())

    denom = math.sqrt(max(w_norm2, 1e-30) * max(wq_norm2, 1e-30))
    cos_sim = float(dot_sum / denom) if denom > 0.0 else 1.0
    sqnr_db = 10.0 * math.log10(max(w_norm2, 1e-30) / max(diff_norm2, 1e-30)) if diff_norm2 > 0.0 else 100.0
    return q_out, scales_out, cos_sim, sqnr_db


def pack_tile32_q8_g64(q_i8: np.ndarray, scales_u16: np.ndarray) -> bytes:
    """Pack `Q8_G64` TILE32 payload (`33 * K` bytes per 32-row tile)."""
    n_rows, k_cols = q_i8.shape
    if n_rows % 32 != 0 or k_cols % 256 != 0:
        raise ValueError(f"Q8_G64 TILE32 bad shape {(n_rows, k_cols)}")
    nt = n_rows // 32
    qt = np.ascontiguousarray(q_i8.reshape(nt, 32, k_cols)).view(np.uint8).reshape(nt, 32 * k_cols)
    st = np.ascontiguousarray(scales_u16.reshape(nt, 32, k_cols // 64)).view(np.uint8).reshape(nt, k_cols)
    return np.concatenate([qt, st], axis=1).tobytes()


def pack_tile32_w6_g64(q_u8: np.ndarray, scales_u16: np.ndarray) -> bytes:
    """Pack `W6_G64` TILE32 payload (`25 * K` bytes per 32-row tile)."""
    n_rows, k_cols = q_u8.shape
    if n_rows % 32 != 0 or k_cols % 512 != 0:
        raise ValueError(f"W6_G64 TILE32 bad shape {(n_rows, k_cols)}")
    nt = n_rows // 32
    qc4 = (q_u8 & 0x0F).reshape(nt, 32, k_cols // 256, 2, 128)
    lo4 = (qc4[..., 0, :] | (qc4[..., 1, :] << 4)).astype(np.uint8).reshape(nt, 16 * k_cols)
    qc2 = ((q_u8 >> 4) & 0x03).reshape(nt, 32, k_cols // 512, 4, 128)
    hi2 = (
        qc2[..., 0, :]
        | (qc2[..., 1, :] << 2)
        | (qc2[..., 2, :] << 4)
        | (qc2[..., 3, :] << 6)
    ).astype(np.uint8).reshape(nt, 8 * k_cols)
    sp = np.ascontiguousarray(scales_u16.reshape(nt, 32, k_cols // 64)).view(np.uint8).reshape(nt, k_cols)
    return np.concatenate([lo4, hi2, sp], axis=1).tobytes()


def pack_tile32_w4_g64(q_u8: np.ndarray, scales_u16: np.ndarray) -> bytes:
    """Pack `W4_G64` TILE32 payload (`17 * K` bytes per 32-row tile)."""
    n_rows, k_cols = q_u8.shape
    if n_rows % 32 != 0 or k_cols % 256 != 0:
        raise ValueError(f"W4_G64 TILE32 bad shape {(n_rows, k_cols)}")
    nt = n_rows // 32
    qc = q_u8.reshape(nt, 32, k_cols // 256, 2, 128)
    lo4 = ((qc[..., 0, :] & 0x0F) | ((qc[..., 1, :] & 0x0F) << 4)).astype(np.uint8).reshape(nt, 16 * k_cols)
    sp = np.ascontiguousarray(scales_u16.reshape(nt, 32, k_cols // 64)).view(np.uint8).reshape(nt, k_cols)
    return np.concatenate([lo4, sp], axis=1).tobytes()


def pack_tile32(qtype: int, q_arr: np.ndarray, scales_u16: np.ndarray) -> bytes:
    if qtype == Q4_QT_HVX_Q8_G64:
        return pack_tile32_q8_g64(q_arr, scales_u16)
    if qtype == Q4_QT_HVX_W6_G64:
        return pack_tile32_w6_g64(q_arr, scales_u16)
    if qtype == Q4_QT_HVX_W4_G64:
        return pack_tile32_w4_g64(q_arr, scales_u16)
    raise ValueError(f"Unsupported TILE32 qtype: {qtype}")


def extract_tile32_scales_u16(qtype: int, blob: bytes, n_rows: int, k_cols: int) -> np.ndarray:
    """Extract raw FP16 `uint16` scales `[N, K//64]` directly from a packed TILE32 blob."""
    tbytes = q4_tile32_bytes(qtype, k_cols)
    if tbytes == 0 or (n_rows % 32) != 0:
        raise ValueError(f"Invalid TILE32 geometry qtype={qtype} shape=({n_rows}, {k_cols})")
    nt = n_rows // 32
    if len(blob) != nt * tbytes:
        raise ValueError(f"TILE32 size mismatch: got {len(blob)}, expected {nt * tbytes}")
    raw = np.frombuffer(blob, dtype=np.uint8).reshape(nt, tbytes)
    scale_off = tbytes - k_cols
    return np.ascontiguousarray(raw[:, scale_off:]).view(np.uint16).reshape(n_rows, k_cols // 64)


def dequant_tile32(
    qtype: int,
    blob: bytes,
    n_rows: int,
    k_cols: int,
    *,
    exp_bias: int = Q4_CANONICAL_EXP_BIAS,
    fwht_block_size: int = 0,
    fwht_seed: int = 0,
) -> np.ndarray:
    """Reference Python decoder mirroring `dequant_row_tile32()` in `dsp/q4_dequant_ref.c`."""
    tbytes = q4_tile32_bytes(qtype, k_cols)
    if tbytes == 0 or (n_rows % 32) != 0:
        raise ValueError(f"Invalid TILE32 geometry qtype={qtype} shape=({n_rows}, {k_cols})")
    nt = n_rows // 32
    if len(blob) != nt * tbytes:
        raise ValueError(f"TILE32 size mismatch: got {len(blob)}, expected {nt * tbytes}")
    raw = np.frombuffer(blob, dtype=np.uint8).reshape(nt, tbytes)
    inv_sh = np.float32(math.ldexp(1.0, -int(exp_bias)))
    ng = k_cols // 64

    if qtype == Q4_QT_HVX_Q8_G64:
        q = raw[:, :32 * k_cols].view(np.int8).reshape(n_rows, ng, 64).astype(np.float32)
        s = (np.ascontiguousarray(raw[:, 32 * k_cols:]).view(np.float16).astype(np.float32) * inv_sh).reshape(n_rows, ng, 1)
        out = (q * s).reshape(n_rows, k_cols)
    elif qtype == Q4_QT_HVX_W6_G64:
        l4 = raw[:, :16 * k_cols].reshape(nt, 32, k_cols // 256, 128)
        lo = np.stack([l4 & 0x0F, l4 >> 4], axis=3).reshape(n_rows, k_cols)
        h2 = raw[:, 16 * k_cols:24 * k_cols].reshape(nt, 32, k_cols // 512, 128)
        hi = np.stack([(h2 >> (2 * i)) & 3 for i in range(4)], axis=3).reshape(n_rows, k_cols)
        q = (lo | (hi << 4)).reshape(n_rows, ng, 64).astype(np.float32)
        s = (np.ascontiguousarray(raw[:, 24 * k_cols:]).view(np.float16).astype(np.float32) * inv_sh).reshape(n_rows, ng, 1)
        out = ((2.0 * q - 63.0) * s).reshape(n_rows, k_cols)
    elif qtype == Q4_QT_HVX_W4_G64:
        l4 = raw[:, :16 * k_cols].reshape(nt, 32, k_cols // 256, 128)
        q = np.stack([l4 & 0x0F, l4 >> 4], axis=3).reshape(n_rows, ng, 64).astype(np.float32)
        s = (np.ascontiguousarray(raw[:, 16 * k_cols:]).view(np.float16).astype(np.float32) * inv_sh).reshape(n_rows, ng, 1)
        out = ((2.0 * q - 15.0) * s).reshape(n_rows, k_cols)
    else:
        raise ValueError(f"Unsupported TILE32 qtype={qtype}")

    if fwht_block_size == 64:
        use_signs = (fwht_seed == Q4_FWHT_SEED_CANONICAL)
        out = apply_fwht64_np(out, inverse=True, use_signs=use_signs)
    elif fwht_block_size != 0:
        raise ValueError(f"Unsupported fwht_block_size={fwht_block_size}")
    return out


def tensor_to_bf16_bytes(t: torch.Tensor) -> bytes:
    """Convert tensor cleanly to raw little-endian BF16 bytes (0 copy when already CPU BF16)."""
    bf = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return bf.view(torch.uint16).numpy().tobytes()


def bf16_bytes_to_f32_np(blob: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode raw little-endian BF16 bytes into FP32 NumPy array."""
    u16 = np.frombuffer(blob, dtype=np.uint16).astype(np.uint32)
    f32 = (u16 << 16).view(np.float32)
    return f32.reshape(shape)


def tensor_to_f16_bytes(t: torch.Tensor) -> bytes:
    f16 = t.detach().to(device="cpu", dtype=torch.float16).contiguous()
    return f16.view(torch.uint16).numpy().tobytes()


def f16_bytes_to_f32_np(blob: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float16).astype(np.float32).reshape(shape)


def tensor_to_f32_bytes(t: torch.Tensor) -> bytes:
    f32 = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return f32.numpy().tobytes()


# =============================================================================
# 3B. Exact IEEE/OCP FP8 E4M3FN (`Q4_IMG_QT_FP8_E4M3 = 48`) & SVDQuant (A16)
# =============================================================================

def _build_fp8_e4m3_lut() -> np.ndarray:
    """Exact 256-entry IEEE/OCP FP8 E4M3FN LUT matching `dsp/q4_dequant_ref.c:q4_fp8_e4m3_to_f32`."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp4 = (b >> 3) & 0x0F
        man3 = b & 0x07
        if exp4 == 0:
            lut[b] = sign * (float(man3) / 512.0)
        elif exp4 == 15 and man3 == 7:
            lut[b] = np.nan
        else:
            lut[b] = sign * math.ldexp(1.0 + float(man3) / 8.0, exp4 - 7)
    return lut


_FP8_E4M3_LUT = _build_fp8_e4m3_lut()


def fp8_e4m3_plane_off(n_rows: int, k_cols: int, scale_group: int = 0) -> Tuple[int, int, int, int]:
    """Exact `include/q4_img_format.h` `Q4_IMG_QT_FP8_E4M3` plane offsets."""
    if scale_group not in (0, 64):
        raise ValueError(f"FP8_E4M3 scale_group must be 0 (per-row) or 64, got {scale_group}")
    if scale_group == 64 and (k_cols % 64) != 0:
        raise ValueError(f"FP8_E4M3 per-group-64 requires K%64==0, got K={k_cols}")
    return (0, align_up(n_rows * k_cols, Q4_ALIGN_HVX), scale_group, 0)


def fp8_e4m3_expected_bytes(n_rows: int, k_cols: int, scale_group: int = 0) -> int:
    po = fp8_e4m3_plane_off(n_rows, k_cols, scale_group)
    n_scales = n_rows if scale_group == 0 else (n_rows * (k_cols // scale_group))
    return po[1] + n_scales * 4


def quantize_pack_fp8_e4m3(
    w: torch.Tensor,
    *,
    scale_group: int = 0,
) -> Tuple[bytes, Tuple[int, int, int, int], float, float]:
    """Quantize 2D `[N, K]` matrix to exact `Q4_IMG_QT_FP8_E4M3` (`ROW_MAJOR` + FP32 scales)."""
    if w.ndim != 2:
        raise ValueError(f"FP8_E4M3 requires 2D tensor, got {tuple(w.shape)}")
    n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
    po = fp8_e4m3_plane_off(n_rows, k_cols, scale_group)

    with torch.no_grad():
        wf = w.float()
        if scale_group == 0:
            amax = wf.abs().amax(dim=-1, keepdim=True)  # [N, 1]
            scale = (amax / FP8_E4M3_MAX).clamp_min(1e-30)
            scaled = torch.where(amax > 0.0, wf / scale, torch.zeros_like(wf)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
            scales_f32 = torch.where(amax > 0.0, scale, torch.zeros_like(scale)).squeeze(-1).cpu().numpy().astype(np.float32)
        else:
            ng = k_cols // scale_group
            wg = wf.reshape(n_rows, ng, scale_group)
            amax = wg.abs().amax(dim=-1, keepdim=True)  # [N, ng, 1]
            scale = (amax / FP8_E4M3_MAX).clamp_min(1e-30)
            scaled = torch.where(amax > 0.0, wg / scale, torch.zeros_like(wg)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).reshape(n_rows, k_cols)
            scales_f32 = torch.where(amax > 0.0, scale, torch.zeros_like(scale)).squeeze(-1).cpu().numpy().astype(np.float32)

        if hasattr(torch, "float8_e4m3fn"):
            fp8_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy().astype(np.uint8, copy=True)
        else:
            # Exact nearest-LUT fallback (excludes NaN codes 0x7F and 0xFF)
            pos_lut = _FP8_E4M3_LUT[:127]
            s_np = scaled.cpu().numpy()
            sign_bit = (s_np < 0.0).astype(np.uint8) << 7
            idx = np.argmin(np.abs(np.abs(s_np)[..., None] - pos_lut), axis=-1).astype(np.uint8)
            fp8_u8 = sign_bit | idx

        # Strict NaN guard: 0x7F and 0xFF are FP8 E4M3FN NaN -> clamp to +/-448.0 (0x7E/0xFE)
        fp8_u8 = np.where((fp8_u8 & 0x7F) == 0x7F, (fp8_u8 & 0x80) | 0x7E, fp8_u8).astype(np.uint8)

        # Build aligned payload: uint8[N*K] + zero-pad to align128(N*K) + float32 scales
        pad_b = po[1] - (n_rows * k_cols)
        payload = np.ascontiguousarray(fp8_u8).tobytes() + (b"\x00" * pad_b) + np.ascontiguousarray(scales_f32).tobytes()
        assert len(payload) == fp8_e4m3_expected_bytes(n_rows, k_cols, scale_group)

        # Exact cosine & SQNR against FP32 reference using bit-exact LUT decode
        dq = dequant_fp8_e4m3(payload, n_rows, k_cols, po)
        ref = wf.cpu().numpy().reshape(-1).astype(np.float64)
        dqf = dq.reshape(-1).astype(np.float64)
        w2 = float(np.dot(ref, ref))
        q2 = float(np.dot(dqf, dqf))
        d2 = float(np.dot(ref - dqf, ref - dqf))
        cos_sim = float(np.dot(ref, dqf)) / math.sqrt(max(w2 * q2, 1e-30)) if (w2 > 0.0 and q2 > 0.0) else 1.0
        sqnr_db = 10.0 * math.log10(max(w2, 1e-30) / max(d2, 1e-30)) if d2 > 0.0 else 100.0
    return payload, po, cos_sim, sqnr_db


def dequant_fp8_e4m3(
    blob: bytes,
    n_rows: int,
    k_cols: int,
    plane_off: Sequence[int],
) -> np.ndarray:
    """Bit-exact decoder for `Q4_IMG_QT_FP8_E4M3` matching `dsp/q4_dequant_ref.c:q4_fp8_e4m3_to_f32`."""
    scale_group = int(plane_off[2])
    exp_po = fp8_e4m3_plane_off(n_rows, k_cols, scale_group)
    if tuple(plane_off[:3]) != exp_po[:3]:
        raise VerifyError(f"FP8_E4M3 plane_off mismatch: got {tuple(plane_off)}, expected {exp_po}")
    exp_len = fp8_e4m3_expected_bytes(n_rows, k_cols, scale_group)
    if len(blob) != exp_len:
        raise VerifyError(f"FP8_E4M3 byte_size mismatch: got {len(blob)}, expected {exp_len}")
    u8 = np.frombuffer(blob, dtype=np.uint8, count=n_rows * k_cols)
    if bool(np.any((u8 & 0x7F) == 0x7F)):
        raise VerifyError("FP8_E4M3 payload contains forbidden NaN code (0x7F/0xFF)")
    vals = _FP8_E4M3_LUT[u8].reshape(n_rows, k_cols)
    scales = np.frombuffer(blob, dtype=np.float32, offset=exp_po[1])
    if not np.all(np.isfinite(scales)) or bool(np.any(scales < 0.0)):
        raise VerifyError("FP8_E4M3 scales contain NaN/Inf/negative values")
    if scale_group == 0:
        return vals * scales.reshape(n_rows, 1)
    ng = k_cols // scale_group
    return (vals.reshape(n_rows, ng, scale_group) * scales.reshape(n_rows, ng, 1)).reshape(n_rows, k_cols)


def q8_row_plane_off(n_rows: int, k_cols: int) -> Tuple[int, int, int, int]:
    """Exact per-row INT8 (`Q8_ROW`) plane offsets (`qtype=Q8_G64, layout=ROW_MAJOR, scale_group=0`)."""
    return (0, align_up(n_rows * k_cols, Q4_ALIGN_HVX), 0, 0)


def q8_row_expected_bytes(n_rows: int, k_cols: int) -> int:
    po = q8_row_plane_off(n_rows, k_cols)
    return po[1] + n_rows * 4


def quantize_pack_q8_row(
    w: torch.Tensor,
    *,
    use_fwht: bool = False,
    device: Optional[torch.device] = None,
    chunk_rows: int = 4096,
) -> Tuple[bytes, Tuple[int, int, int, int], float, float]:
    """Quantize 2D `[N, K]` matrix to per-row signed `int8_t[N, K]` + `float32[N]` scales (`Q8_ROW`).

    Designed for chained-`K` `54.8 TOPS` `W8A8` (`U8xS8`) HMX (`#1199`/`#1200`), optionally with
    canonical Harmony `FWHT-64` (`ConvRot`) pre-rotation along `K` and 4-point per-row MSE clipping.
    """
    if w.ndim != 2:
        raise ValueError(f"Q8_ROW requires 2D tensor, got {tuple(w.shape)}")
    n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
    if use_fwht and (k_cols % Q4_GROUP_SIZE) != 0:
        raise ValueError(f"Q8_ROW+FWHT64 requires K%64==0, got K={k_cols}")
    po = q8_row_plane_off(n_rows, k_cols)
    eff_dev = device if device is not None else w.device

    q_out = np.empty((n_rows, k_cols), dtype=np.int8)
    scales_out = np.empty((n_rows,), dtype=np.float32)
    dot_sum = 0.0
    w_norm2 = 0.0
    wq_norm2 = 0.0
    diff_norm2 = 0.0

    step = max(32, (chunk_rows // 32) * 32)
    with torch.no_grad():
        for r0 in range(0, n_rows, step):
            r1 = min(n_rows, r0 + step)
            wf = w[r0:r1].to(device=eff_dev, dtype=torch.float32)
            w_work = apply_fwht64(wf, inverse=False, use_signs=True) if use_fwht else wf
            amax = w_work.abs().amax(dim=-1, keepdim=True)  # [rc, 1]
            nz = amax > 0.0

            best_err: Optional[torch.Tensor] = None
            best_sc: Optional[torch.Tensor] = None
            best_q: Optional[torch.Tensor] = None
            best_dq: Optional[torch.Tensor] = None
            for alpha in (1.00, 0.95, 0.90, 0.85):
                sc = torch.where(nz, (alpha * amax) / 127.0, torch.zeros_like(amax))
                inv_sc = torch.where(nz, 1.0 / sc.clamp_min(1e-30), torch.zeros_like(sc))
                q_t = torch.where(nz, torch.round(w_work * inv_sc).clamp(-127.0, 127.0), torch.zeros_like(w_work))
                dq_t = q_t * sc
                err = (w_work - dq_t).pow(2).sum(dim=-1, keepdim=True)
                if best_err is None:
                    best_err, best_sc, best_q, best_dq = err, sc, q_t, dq_t
                else:
                    better = err < best_err
                    best_err = torch.where(better, err, best_err)
                    best_sc = torch.where(better, sc, best_sc)
                    best_q = torch.where(better, q_t, best_q)
                    best_dq = torch.where(better, dq_t, best_dq)

            assert best_q is not None and best_sc is not None and best_dq is not None
            q_out[r0:r1] = best_q.to(torch.int8).cpu().numpy()
            scales_out[r0:r1] = best_sc.squeeze(-1).cpu().numpy().astype(np.float32)

            dq_orig = apply_fwht64(best_dq, inverse=True, use_signs=True) if use_fwht else best_dq
            w_flat = wf.reshape(-1).double()
            dq_flat = dq_orig.reshape(-1).double()
            dot_sum += float(torch.dot(w_flat, dq_flat).item())
            w_norm2 += float(torch.dot(w_flat, w_flat).item())
            wq_norm2 += float(torch.dot(dq_flat, dq_flat).item())
            diff = w_flat - dq_flat
            diff_norm2 += float(torch.dot(diff, diff).item())

    pad_b = po[1] - (n_rows * k_cols)
    payload = np.ascontiguousarray(q_out).tobytes() + (b"\x00" * pad_b) + np.ascontiguousarray(scales_out).tobytes()
    assert len(payload) == q8_row_expected_bytes(n_rows, k_cols)

    denom = math.sqrt(max(w_norm2, 1e-30) * max(wq_norm2, 1e-30))
    cos_sim = float(dot_sum / denom) if denom > 0.0 else 1.0
    sqnr_db = 10.0 * math.log10(max(w_norm2, 1e-30) / max(diff_norm2, 1e-30)) if diff_norm2 > 0.0 else 100.0
    return payload, po, cos_sim, sqnr_db


def dequant_q8_row(
    blob: bytes,
    n_rows: int,
    k_cols: int,
    plane_off: Sequence[int],
    *,
    fwht_block_size: int = 0,
    fwht_seed: int = 0,
) -> np.ndarray:
    """Bit-exact decoder for per-row INT8 (`Q8_ROW`, optional canonical `FWHT-64`)."""
    exp_po = q8_row_plane_off(n_rows, k_cols)
    if tuple(plane_off) != exp_po:
        raise VerifyError(f"Q8_ROW plane_off mismatch: got {tuple(plane_off)}, expected {exp_po}")
    exp_len = q8_row_expected_bytes(n_rows, k_cols)
    if len(blob) != exp_len:
        raise VerifyError(f"Q8_ROW byte_size mismatch: got {len(blob)}, expected {exp_len}")
    q_i8 = np.frombuffer(blob, dtype=np.int8, count=n_rows * k_cols).reshape(n_rows, k_cols)
    scales = np.frombuffer(blob, dtype=np.float32, offset=exp_po[1])
    if not np.all(np.isfinite(scales)) or bool(np.any(scales < 0.0)):
        raise VerifyError("Q8_ROW scales contain NaN/Inf/negative values")
    out = q_i8.astype(np.float32) * scales.reshape(n_rows, 1)
    if fwht_block_size == 64:
        use_signs = (fwht_seed == Q4_FWHT_SEED_CANONICAL)
        out = apply_fwht64_np(out, inverse=True, use_signs=use_signs)
    elif fwht_block_size != 0:
        raise VerifyError(f"Unsupported Q8_ROW fwht_block_size={fwht_block_size}")
    return out


def quantize_w4_svdquant_a16(
    w: torch.Tensor,
    *,
    rank: int,
    svd_qtype: int = Q4_QT_F16,
    exp_bias: int = Q4_CANONICAL_EXP_BIAS,
) -> Tuple[np.ndarray, np.ndarray, bytes, bytes, int, float, float]:
    """Exact Harmony `W4_G64 + r32/r64/r128 FP16/BF16 SVDQuant (A16)` encoder.

    Computes truncated FP32 SVD `U[:,:r] S[:r] Vh[:r,:]`, encodes companion `A [N, r]` and
    `B [r, K]` in FP16/BF16, subtracts `L = A @ B` from `W`, and quantizes residual `W - L`
    into exact `W4_G64` (`TILE32`, non-FTZ `exp_bias=+7`).
    Returns `(q_w4, scales_u16, a_bytes, b_bytes, eff_rank, cos_sim, sqnr_db)`.
    """
    if w.ndim != 2:
        raise ValueError(f"SVDQuant requires 2D matrix, got {tuple(w.shape)}")
    n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
    eff_r = min(int(rank), n_rows, k_cols)
    with torch.no_grad():
        wf = w.float()
        if min(n_rows, k_cols) <= 1024:
            u, s, vh = torch.linalg.svd(wf, full_matrices=False)
            u_r, s_r, vh_r = u[:, :eff_r], s[:eff_r], vh[:eff_r, :]
        else:
            cpu_st = torch.get_rng_state()
            cuda_st = torch.cuda.get_rng_state(wf.device) if wf.is_cuda else None
            try:
                torch.manual_seed(20261215)
                q_ov = min(eff_r + 16, min(n_rows, k_cols))
                u_q, s_q, v_q = torch.svd_lowrank(wf, q=q_ov, niter=4)
                u_r = u_q[:, :eff_r]
                s_r = s_q[:eff_r]
                vh_r = v_q[:, :eff_r].transpose(0, 1).contiguous()
            finally:
                torch.set_rng_state(cpu_st)
                if cuda_st is not None:
                    torch.cuda.set_rng_state(cuda_st, wf.device)

        sqrt_s = torch.sqrt(s_r.clamp_min(0.0))
        a_f32 = u_r * sqrt_s.unsqueeze(0)
        b_f32 = sqrt_s.unsqueeze(1) * vh_r
        if svd_qtype == Q4_QT_BF16:
            a_q = a_f32.to(torch.bfloat16)
            b_q = b_f32.to(torch.bfloat16)
            a_bytes = tensor_to_bf16_bytes(a_q)
            b_bytes = tensor_to_bf16_bytes(b_q)
        else:
            a_q = a_f32.to(torch.float16)
            b_q = b_f32.to(torch.float16)
            a_bytes = tensor_to_f16_bytes(a_q)
            b_bytes = tensor_to_f16_bytes(b_q)

        low_rank = a_q.float() @ b_q.float()
        residual = wf - low_rank
        q_w4, s_u16, _, _ = quantize_tile32_tensor(residual, "W4_G64", exp_bias=exp_bias)
        blob_w4 = pack_tile32(Q4_QT_HVX_W4_G64, q_w4, s_u16)
        res_dq = dequant_tile32(Q4_QT_HVX_W4_G64, blob_w4, n_rows, k_cols, exp_bias=exp_bias)
        w_hat = (low_rank.cpu().numpy() + res_dq).reshape(-1).astype(np.float64)
        ref = wf.cpu().numpy().reshape(-1).astype(np.float64)
        w2 = float(np.dot(ref, ref))
        q2 = float(np.dot(w_hat, w_hat))
        d2 = float(np.dot(ref - w_hat, ref - w_hat))
        cos_sim = float(np.dot(ref, w_hat)) / math.sqrt(max(w2 * q2, 1e-30)) if (w2 > 0.0 and q2 > 0.0) else 1.0
        sqnr_db = 10.0 * math.log10(max(w2, 1e-30) / max(d2, 1e-30)) if d2 > 0.0 else 100.0
    return q_w4, s_u16, a_bytes, b_bytes, eff_r, cos_sim, sqnr_db


# =============================================================================
# 4. Calibrated HexAnima `x0 -> RGB` Linear Preview Matrix (128x12 FP32 = 6 KiB)
# =============================================================================

def build_default_flux2_preview_proj() -> np.ndarray:
    """Build a deterministic, well-conditioned `128x12 FP32` HexAnima `x0 -> RGB` preview matrix.

    Maps a `FLUX.2` 128-channel 2x2-patchified latent token (`32` base VAE channels x `4`
    spatial 2x2 sub-pixels) to a `2x2x3 = 12`-element RGB patch in `[-1, 1]`.
    Uses an orthogonalized spectral RGB basis over the 32 base channels per 2x2 sub-pixel
    so live progressive step previews on steps 1..4 remain smooth, finite, and color-balanced
    even before running an optional `--preview-proj` VAE least-squares calibration file.
    """
    # 32 base channels -> 3 RGB channels per 2x2 sub-pixel (4 quadrants x 32 = 128 -> 4 x 3 = 12)
    # Deterministic low-frequency luminance + chrominance basis (matches FLUX latent PCA structure)
    base = np.zeros((32, 3), dtype=np.float32)
    # Luminance & R-G / Y-B opponent channel weights (normalized to preserve [-1, 1] dynamic range)
    lum = np.array([
        0.24, -0.18, 0.16, -0.14, 0.12, -0.10, 0.09, -0.08,
        0.07, -0.06, 0.05, -0.05, 0.04, -0.04, 0.03, -0.03,
        0.025, -0.025, 0.02, -0.02, 0.018, -0.018, 0.015, -0.015,
        0.012, -0.012, 0.01, -0.01, 0.008, -0.008, 0.006, -0.006,
    ], dtype=np.float32)
    rg = np.array([
        0.10, 0.22, -0.15, 0.12, -0.11, 0.09, -0.08, 0.07,
        -0.06, 0.05, -0.05, 0.04, -0.04, 0.03, -0.03, 0.025,
        -0.02, 0.02, -0.018, 0.015, -0.012, 0.012, -0.01, 0.01,
        -0.008, 0.008, -0.006, 0.006, -0.005, 0.005, -0.004, 0.004,
    ], dtype=np.float32)
    yb = np.array([
        -0.08, 0.11, 0.21, -0.14, 0.10, -0.09, 0.08, -0.07,
        0.06, -0.05, 0.05, -0.04, 0.04, -0.03, 0.03, -0.025,
        0.02, -0.02, 0.018, -0.015, 0.012, -0.012, 0.01, -0.01,
        0.008, -0.008, 0.006, -0.006, 0.005, -0.005, 0.004, -0.004,
    ], dtype=np.float32)
    # Convert opponent (Y, RG, YB) to RGB and scale each column to unit L2 = 0.55 (unit-std latent -> [-1,1])
    base[:, 0] = lum + 0.70 * rg + 0.20 * yb
    base[:, 1] = lum - 0.55 * rg + 0.25 * yb
    base[:, 2] = lum - 0.15 * rg - 0.85 * yb
    for c in range(3):
        nrm = float(np.linalg.norm(base[:, c]))
        if nrm > 0.0:
            base[:, c] *= np.float32(0.55 / nrm)

    proj = np.zeros(PREVIEW_PROJ_SHAPE, dtype=np.float32)
    for q in range(4):
        # Diagonal quadrant block (strongest) + subtle cross-quadrant smoothing (anti-checkerboard)
        for q2 in range(4):
            w = np.float32(0.85 if q == q2 else 0.05)
            proj[q * 32:(q + 1) * 32, q2 * 3:(q2 + 1) * 3] = base * w
    return np.ascontiguousarray(proj, dtype=np.float32)


def load_preview_proj(path: Optional[Path]) -> np.ndarray:
    """Load user-supplied `128x12 FP32` preview projection (`.npy`, `.pt`, `.bin`) or calibrated default."""
    if path is None:
        return build_default_flux2_preview_proj()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Preview projection file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".npy":
        arr = np.load(str(p))
    elif suf in (".pt", ".pth"):
        obj = torch.load(str(p), map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            arr = next(iter(obj.values())).detach().float().cpu().numpy()
        else:
            arr = obj.detach().float().cpu().numpy()
    elif suf == ".bin":
        raw = p.read_bytes()
        if len(raw) != PREVIEW_PROJ_BYTES:
            raise ValueError(f"Raw preview proj must be {PREVIEW_PROJ_BYTES} B, got {len(raw)} B")
        arr = np.frombuffer(raw, dtype=np.float32).reshape(PREVIEW_PROJ_SHAPE).copy()
    else:
        raise ValueError(f"Unsupported preview projection extension: {suf}")
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if arr.shape != PREVIEW_PROJ_SHAPE:
        raise ValueError(f"Preview projection shape must be {PREVIEW_PROJ_SHAPE}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Preview projection contains NaN/Inf values")
    return arr


# =============================================================================
# 5. Streaming Shard-by-Shard Safetensors Reader (Low Host RAM)
# =============================================================================

def _is_ming_vision_or_linear_proj_key(key: str) -> bool:
    """True for Stage-1 Qwen2_5_VisionTransformer (`role=77`) or `linear_proj.*` (`role=76`) keys."""
    return bool(
        re.match(r"^(?:model\.)*(?:vision|visual|vision_model|vision_tower|vision_proj|linear_proj)\.", key)
    )


class StreamingSafetensorsSource:
    """Header-only indexed safetensors source supporting single files, multi-shard dirs,
    and Ming-Image multi-subdir TE roots (`mllm/` + `connector/` + `mlp/`)."""

    def __init__(
        self,
        src_path: Path,
        *,
        allow_ming_te_subdirs: bool = True,
        shard_key_filter: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self.src_path = Path(src_path)
        if not self.src_path.exists():
            raise FileNotFoundError(f"Source path does not exist: {self.src_path}")

        self._shard_key_filter = shard_key_filter
        self.shard_paths: List[Path] = []
        self.key_to_shard: Dict[str, Path] = {}
        self.key_to_raw_key: Dict[str, str] = {}
        self.key_shapes: Dict[str, Tuple[int, ...]] = {}
        self.key_dtypes: Dict[str, str] = {}
        self.config: Dict[str, Any] = {}
        self.ingested_subdirs: List[str] = []

        if self.src_path.is_file():
            if self.src_path.suffix == ".json" and self.src_path.name.endswith(".index.json"):
                shards = self._shards_from_index(self.src_path, key_filter=shard_key_filter)
                self._ingest_shards(shards, key_prefix="")
            else:
                self._ingest_shards([self.src_path], key_prefix="")
        else:
            # Directory: check direct safetensors/index first; if absent and Ming TE root,
            # auto-ingest mllm/ (raw keys), connector/ ("connector."), and mlp/ ("projector.")
            shards = self._discover_dir_shards(self.src_path)
            if shards:
                self._load_config_from_dir(self.src_path)
                self._ingest_shards(shards, key_prefix="")
            elif allow_ming_te_subdirs and (self.src_path / "mllm").is_dir():
                mllm_dir = self.src_path / "mllm"
                mllm_shards = self._discover_dir_shards(mllm_dir)
                if not mllm_shards:
                    raise FileNotFoundError(f"No .safetensors files found in {mllm_dir}")
                self._load_config_from_dir(mllm_dir)
                self._ingest_shards(mllm_shards, key_prefix="")
                self.ingested_subdirs.append("mllm")

                if shard_key_filter is None:
                    for sub_name, key_pfx in (("connector", "connector."), ("mlp", "projector.")):
                        sub_dir = self.src_path / sub_name
                        if sub_dir.is_dir():
                            sub_shards = self._discover_dir_shards(sub_dir)
                            if sub_shards:
                                self._ingest_shards(sub_shards, key_prefix=key_pfx)
                                self.ingested_subdirs.append(sub_name)
            else:
                raise FileNotFoundError(f"No .safetensors files found in {self.src_path}")

        self._cached_shard: Optional[Path] = None
        self._cached_handle: Any = None

    @staticmethod
    def _shards_from_index(
        idx_path: Path,
        *,
        key_filter: Optional[Callable[[str], bool]] = None,
    ) -> List[Path]:
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = data.get("weight_map", {})
        if key_filter is not None:
            shard_names = sorted({sn for k, sn in wmap.items() if key_filter(k)})
        else:
            shard_names = sorted(set(wmap.values()))
        shards = [idx_path.parent / sn for sn in shard_names]
        for sp in shards:
            if not sp.is_file():
                raise FileNotFoundError(f"Missing shard referenced by index: {sp}")
        return shards

    def _discover_dir_shards(self, dir_path: Path) -> List[Path]:
        idx_files = sorted(dir_path.glob("*.safetensors.index.json"))
        if idx_files:
            return self._shards_from_index(idx_files[0], key_filter=self._shard_key_filter)
        st_files = sorted(dir_path.glob("*.safetensors"))
        # Repos like black-forest-labs/FLUX.2-small-decoder ship Diffusers diffusion_pytorch_model.safetensors
        # alongside alternate non-shard single-file checkpoints (e.g. small_decoder.safetensors) in one dir.
        if len(st_files) > 1:
            canonical = dir_path / "diffusion_pytorch_model.safetensors"
            has_numbered = any(re.search(r"-\d{5}-of-\d{5}\.safetensors$", p.name) for p in st_files)
            if canonical.is_file() and not has_numbered:
                return [canonical]
        return st_files

    def _load_config_from_dir(self, dir_path: Path) -> None:
        cfg_path = dir_path / "config.json"
        if cfg_path.is_file():
            try:
                raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(raw_cfg, dict):
                    merged = dict(raw_cfg)
                    # Multimodal checkpoints (e.g. Ming BailingMM) nest LLM fields under llm_config/text_config
                    for nested_k in ("llm_config", "text_config"):
                        sub = raw_cfg.get(nested_k)
                        if isinstance(sub, dict):
                            for k, v in sub.items():
                                if merged.get(k) is None and v is not None:
                                    merged[k] = v
                    self.config = merged
            except Exception:
                self.config = {}

    def _ingest_shards(self, shards: Sequence[Path], *, key_prefix: str = "") -> None:
        for sp in shards:
            self.shard_paths.append(sp)
            with safe_open(str(sp), framework="pt", device="cpu") as f:
                for raw_k in f.keys():
                    exposed_k = raw_k if (not key_prefix or raw_k.startswith(key_prefix)) else f"{key_prefix}{raw_k}"
                    if exposed_k in self.key_to_shard:
                        raise ValueError(
                            f"Duplicate exposed tensor key {exposed_k!r} across shards "
                            f"{self.key_to_shard[exposed_k]} and {sp}"
                        )
                    sl = f.get_slice(raw_k)
                    self.key_to_shard[exposed_k] = sp
                    self.key_to_raw_key[exposed_k] = raw_k
                    self.key_shapes[exposed_k] = tuple(int(d) for d in sl.get_shape())
                    self.key_dtypes[exposed_k] = str(sl.get_dtype())

    def keys(self) -> List[str]:
        return list(self.key_to_shard.keys())

    def close(self) -> None:
        if self._cached_handle is not None:
            self._cached_handle.__exit__(None, None, None)
            self._cached_handle = None
            self._cached_shard = None

    def get_tensor(self, key: str) -> torch.Tensor:
        sp = self.key_to_shard[key]
        raw_k = self.key_to_raw_key[key]
        if self._cached_shard != sp:
            self.close()
            handle = safe_open(str(sp), framework="pt", device="cpu")
            handle.__enter__()
            self._cached_handle = handle
            self._cached_shard = sp
        return self._cached_handle.get_tensor(raw_k)

    def _shard_label(self, sp: Path) -> str:
        if self.src_path.is_dir():
            try:
                return sp.relative_to(self.src_path).as_posix()
            except ValueError:
                return sp.name
        return sp.name

    def compute_source_sha256(self) -> bytes:
        """Deterministic streaming FIPS 180-4 digest across all source safetensors shards."""
        h_all = hashlib.sha256()
        for sp in sorted(self.shard_paths, key=self._shard_label):
            h_file = hashlib.sha256()
            with open(sp, "rb") as f:
                for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                    h_file.update(chunk)
            h_all.update(self._shard_label(sp).encode("utf-8"))
            h_all.update(b":")
            h_all.update(h_file.digest())
        return h_all.digest()


class LoraAdapterSource:
    """Streaming LoRA adapter loader for offline full-BF16/FP32 merge BEFORE quantization (`#1076`).

    Supports Diffusers PEFT (`.lora_A.weight`/`.lora_B.weight`), Kohya/LightX2V/ComfyUI
    (`.lora_down.weight`/`.lora_up.weight`), and `.lora.down.weight`/`.lora.up.weight`,
    automatically stripping common `transformer.`/`diffusion_model.`/`base_model.model.` prefixes.
    """

    def __init__(self, lora_path: Path, *, lora_scale: float = 1.0) -> None:
        self.lora_path = Path(lora_path)
        if not self.lora_path.is_file():
            raise FileNotFoundError(f"LoRA safetensors file not found: {self.lora_path}")
        self.lora_scale = float(lora_scale)
        self.entries: Dict[str, Dict[str, str]] = {}
        self.merged_targets: List[str] = []

        with safe_open(str(self.lora_path), framework="pt", device="cpu") as f:
            keys = list(f.keys())

        for k in keys:
            norm_k = self._normalize_prefix(k)
            for pat, kind in (
                (r"^(.+)\.lora_A(?:\.default)?\.weight$", "down"),
                (r"^(.+)\.lora_B(?:\.default)?\.weight$", "up"),
                (r"^(.+)\.lora_down\.weight$", "down"),
                (r"^(.+)\.lora_up\.weight$", "up"),
                (r"^(.+)\.lora\.down\.weight$", "down"),
                (r"^(.+)\.lora\.up\.weight$", "up"),
                (r"^(.+)\.alpha$", "alpha"),
            ):
                m = re.match(pat, norm_k)
                if m:
                    base_stem = m.group(1)
                    self.entries.setdefault(base_stem, {})[kind] = k
                    break

        # Keep only complete (down, up) pairs
        self.entries = {stem: d for stem, d in self.entries.items() if "down" in d and "up" in d}
        self._handle: Any = None

    @staticmethod
    def _normalize_prefix(key: str) -> str:
        k = key
        for pfx in ("base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer."):
            if k.startswith(pfx):
                k = k[len(pfx):]
        return k

    def _stem_for_base_key(self, base_key: str) -> Optional[str]:
        if not base_key.endswith(".weight"):
            return None
        stem = self._normalize_prefix(base_key[:-7])
        if stem in self.entries:
            return stem
        # Also allow dot-to-underscore Kohya mapping if present
        alt = stem.replace(".", "_")
        for cand in (alt, f"lora_unet_{alt}"):
            if cand in self.entries:
                return cand
        return None

    def close(self) -> None:
        if self._handle is not None:
            self._handle.__exit__(None, None, None)
            self._handle = None

    def _get(self, key: str) -> torch.Tensor:
        if self._handle is None:
            h = safe_open(str(self.lora_path), framework="pt", device="cpu")
            h.__enter__()
            self._handle = h
        return self._handle.get_tensor(key)

    def apply_if_present(self, base_key: str, weight: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        """Merge LoRA delta `scale * (alpha / r) * (up @ down)` in FP32 BEFORE quantization."""
        stem = self._stem_for_base_key(base_key)
        if stem is None:
            return weight, False
        rec = self.entries[stem]
        down = self._get(rec["down"]).float()  # [r, K]
        up = self._get(rec["up"]).float()      # [N, r]
        r = int(down.shape[0])
        if "alpha" in rec:
            alpha = float(self._get(rec["alpha"]).float().item())
        else:
            alpha = float(r)
        scale = self.lora_scale * (alpha / max(float(r), 1.0))
        delta = up @ down
        if tuple(delta.shape) != tuple(weight.shape):
            raise ValueError(
                f"LoRA shape mismatch on {base_key}: base={tuple(weight.shape)} vs delta={tuple(delta.shape)}"
            )
        merged = (weight.float() + scale * delta).to(torch.bfloat16)
        self.merged_targets.append(base_key)
        return merged, True

    def sha256(self) -> bytes:
        h = hashlib.sha256()
        with open(self.lora_path, "rb") as f:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        return h.digest()


# =============================================================================
# 6. Architecture-Specific Tensor Role Mapping, QKV Fusion & Quant Classification
# =============================================================================

@dataclasses.dataclass
class LogicalTensorPlan:
    logical_name: str
    source_keys: Tuple[str, ...]      # 1 key normally, or 3 keys (Q, K, V) when fused along dim 0
    role_id: int
    block_id: int                     # -1 for global/boundary, 0..N-1 for block
    shape: Tuple[int, ...]
    qtype: int
    layout_mode: int
    swizzle_id: int
    scale_exp_bias: int
    flags: int
    fwht_block_size: int
    fwht_seed: int
    quant_fmt_label: str
    reason: str
    fuse_dim0: bool = False
    svd_rank: int = 0
    fp8_scale_group: int = 0


_ADALN_FP32_ROLES = frozenset({
    Q4_IMG_ROLE_TIME_IN_0,
    Q4_IMG_ROLE_TIME_IN_1,
    Q4_IMG_ROLE_MOD_DOUBLE_IMG,
    Q4_IMG_ROLE_MOD_DOUBLE_TXT,
    Q4_IMG_ROLE_MOD_SINGLE,
    Q4_IMG_ROLE_FINAL_ADALN,
    Q4_IMG_ROLE_SGL_ADALN,
})

_GLOBAL_PINNED_BF16_ROLES = frozenset({
    Q4_IMG_ROLE_IMG_IN,
    Q4_IMG_ROLE_TXT_IN,
    Q4_IMG_ROLE_TIME_IN_0,
    Q4_IMG_ROLE_TIME_IN_1,
    Q4_IMG_ROLE_MOD_DOUBLE_IMG,
    Q4_IMG_ROLE_MOD_DOUBLE_TXT,
    Q4_IMG_ROLE_MOD_SINGLE,
    Q4_IMG_ROLE_FINAL_ADALN,
    Q4_IMG_ROLE_FINAL_LINEAR,
    Q4_IMG_ROLE_TE_EMBED_TOKENS,
})

_SENSITIVE_Q8_ROLES = frozenset({
    Q4_IMG_ROLE_DBL_IMG_QKV,
    Q4_IMG_ROLE_DBL_IMG_PROJ,
    Q4_IMG_ROLE_DBL_TXT_QKV,
    Q4_IMG_ROLE_DBL_TXT_PROJ,
    Q4_IMG_ROLE_SGL_ADALN,
    Q4_IMG_ROLE_SGL_QKV,
    Q4_IMG_ROLE_SGL_ATTN_OUT,
    Q4_IMG_ROLE_TE_V_PROJ,
    Q4_IMG_ROLE_TE_O_PROJ,
})

_ATTN_ROLES = frozenset({
    Q4_IMG_ROLE_DBL_IMG_QKV,
    Q4_IMG_ROLE_DBL_IMG_PROJ,
    Q4_IMG_ROLE_DBL_TXT_QKV,
    Q4_IMG_ROLE_DBL_TXT_PROJ,
    Q4_IMG_ROLE_SGL_QKV,
    Q4_IMG_ROLE_SGL_ATTN_OUT,
    Q4_IMG_ROLE_TE_Q_PROJ,
    Q4_IMG_ROLE_TE_K_PROJ,
    Q4_IMG_ROLE_TE_V_PROJ,
    Q4_IMG_ROLE_TE_O_PROJ,
})


def _strip_common_prefix(key: str) -> str:
    k = key
    for pfx in ("model.diffusion_model.", "transformer.", "diffusion_model."):
        if k.startswith(pfx):
            k = k[len(pfx):]
            break
    while k.startswith("model."):
        k = k[6:]
    return k


def _map_flux2_role(key: str) -> Tuple[int, int]:
    k = _strip_common_prefix(key)
    # 9 Global boundary & modulation tensors (both Diffusers & native BFL naming)
    global_exact = {
        "x_embedder.weight": Q4_IMG_ROLE_IMG_IN,
        "img_in.weight": Q4_IMG_ROLE_IMG_IN,
        "context_embedder.weight": Q4_IMG_ROLE_TXT_IN,
        "txt_in.weight": Q4_IMG_ROLE_TXT_IN,
        "time_guidance_embed.timestep_embedder.linear_1.weight": Q4_IMG_ROLE_TIME_IN_0,
        "time_in.in_layer.weight": Q4_IMG_ROLE_TIME_IN_0,
        "time_guidance_embed.timestep_embedder.linear_2.weight": Q4_IMG_ROLE_TIME_IN_1,
        "time_in.out_layer.weight": Q4_IMG_ROLE_TIME_IN_1,
        "double_stream_modulation_img.linear.weight": Q4_IMG_ROLE_MOD_DOUBLE_IMG,
        "double_stream_modulation_img.lin.weight": Q4_IMG_ROLE_MOD_DOUBLE_IMG,
        "double_stream_modulation_txt.linear.weight": Q4_IMG_ROLE_MOD_DOUBLE_TXT,
        "double_stream_modulation_txt.lin.weight": Q4_IMG_ROLE_MOD_DOUBLE_TXT,
        "single_stream_modulation.linear.weight": Q4_IMG_ROLE_MOD_SINGLE,
        "single_stream_modulation.lin.weight": Q4_IMG_ROLE_MOD_SINGLE,
        "norm_out.linear.weight": Q4_IMG_ROLE_FINAL_ADALN,
        "final_layer.adaLN_modulation.1.weight": Q4_IMG_ROLE_FINAL_ADALN,
        "proj_out.weight": Q4_IMG_ROLE_FINAL_LINEAR,
        "final_layer.linear.weight": Q4_IMG_ROLE_FINAL_LINEAR,
    }
    if k in global_exact:
        return global_exact[k], -1

    # Double-stream blocks (0..4)
    m = re.match(r"^(?:transformer_blocks|double_blocks)\.(\d+)\.(.+)$", k)
    if m:
        bid, sub = int(m.group(1)), m.group(2)
        dbl_map = {
            "img_attn.qkv.weight": Q4_IMG_ROLE_DBL_IMG_QKV,
            "attn.to_out.0.weight": Q4_IMG_ROLE_DBL_IMG_PROJ,
            "img_attn.proj.weight": Q4_IMG_ROLE_DBL_IMG_PROJ,
            "ff.linear_in.weight": Q4_IMG_ROLE_DBL_IMG_MLP_UP,
            "img_mlp.0.weight": Q4_IMG_ROLE_DBL_IMG_MLP_UP,
            "ff.linear_out.weight": Q4_IMG_ROLE_DBL_IMG_MLP_DOWN,
            "img_mlp.2.weight": Q4_IMG_ROLE_DBL_IMG_MLP_DOWN,
            "attn.norm_q.weight": Q4_IMG_ROLE_DBL_IMG_Q_NORM,
            "img_attn.norm.query_norm.scale": Q4_IMG_ROLE_DBL_IMG_Q_NORM,
            "attn.norm_k.weight": Q4_IMG_ROLE_DBL_IMG_K_NORM,
            "img_attn.norm.key_norm.scale": Q4_IMG_ROLE_DBL_IMG_K_NORM,
            "txt_attn.qkv.weight": Q4_IMG_ROLE_DBL_TXT_QKV,
            "attn.to_add_out.weight": Q4_IMG_ROLE_DBL_TXT_PROJ,
            "txt_attn.proj.weight": Q4_IMG_ROLE_DBL_TXT_PROJ,
            "ff_context.linear_in.weight": Q4_IMG_ROLE_DBL_TXT_MLP_UP,
            "txt_mlp.0.weight": Q4_IMG_ROLE_DBL_TXT_MLP_UP,
            "ff_context.linear_out.weight": Q4_IMG_ROLE_DBL_TXT_MLP_DOWN,
            "txt_mlp.2.weight": Q4_IMG_ROLE_DBL_TXT_MLP_DOWN,
            "attn.norm_added_q.weight": Q4_IMG_ROLE_DBL_TXT_Q_NORM,
            "txt_attn.norm.query_norm.scale": Q4_IMG_ROLE_DBL_TXT_Q_NORM,
            "attn.norm_added_k.weight": Q4_IMG_ROLE_DBL_TXT_K_NORM,
            "txt_attn.norm.key_norm.scale": Q4_IMG_ROLE_DBL_TXT_K_NORM,
        }
        return dbl_map.get(sub, Q4_IMG_ROLE_UNKNOWN), bid

    # Single-stream blocks (0..19)
    m = re.match(r"^(?:single_transformer_blocks|single_blocks)\.(\d+)\.(.+)$", k)
    if m:
        bid, sub = int(m.group(1)), m.group(2)
        sgl_map = {
            "attn.to_qkv_mlp_proj.weight": Q4_IMG_ROLE_SGL_LINEAR1,
            "linear1.weight": Q4_IMG_ROLE_SGL_LINEAR1,
            "attn.to_out.weight": Q4_IMG_ROLE_SGL_LINEAR2,
            "attn.to_out.0.weight": Q4_IMG_ROLE_SGL_LINEAR2,
            "linear2.weight": Q4_IMG_ROLE_SGL_LINEAR2,
            "attn.norm_q.weight": Q4_IMG_ROLE_SGL_Q_NORM,
            "norm.query_norm.scale": Q4_IMG_ROLE_SGL_Q_NORM,
            "attn.norm_k.weight": Q4_IMG_ROLE_SGL_K_NORM,
            "norm.key_norm.scale": Q4_IMG_ROLE_SGL_K_NORM,
        }
        return sgl_map.get(sub, Q4_IMG_ROLE_UNKNOWN), bid

    return Q4_IMG_ROLE_UNKNOWN, -1


def _map_flux3_role(key: str) -> Tuple[int, int]:
    """Dual-schema role mapper for FLUX 3 Image Klein 5.6B (Diffusers Flux3 + BFL/ComfyUI keys)."""
    role_id, bid = _map_flux2_role(key)
    if role_id != Q4_IMG_ROLE_UNKNOWN:
        return role_id, bid

    k = _strip_common_prefix(key)
    # Flux3 Diffusers & BFL/ComfyUI additional global keys
    if k.startswith(("x_embedders.", "emb_in.")) and k.endswith(".weight"):
        return Q4_IMG_ROLE_IMG_IN, -1
    if k.startswith(("context_embedder.", "txt_in.")) and k.endswith(".weight"):
        return Q4_IMG_ROLE_TXT_IN, -1
    if k in (
        "timestep_embedder.linear_1.weight",
        "target_timestep_embedder.linear_1.weight",
        "ref_time_in.in_layer.weight",
    ):
        return Q4_IMG_ROLE_TIME_IN_0, -1
    if k in (
        "timestep_embedder.linear_2.weight",
        "target_timestep_embedder.linear_2.weight",
        "ref_time_in.out_layer.weight",
    ):
        return Q4_IMG_ROLE_TIME_IN_1, -1
    if k.startswith(("early_stream_modulations.0.", "early_stream_modulations.img.")) and k.endswith(".weight"):
        return Q4_IMG_ROLE_MOD_DOUBLE_IMG, -1
    if k.startswith(("early_stream_modulations.1.", "early_stream_modulations.txt.")) and k.endswith(".weight"):
        return Q4_IMG_ROLE_MOD_DOUBLE_TXT, -1
    if k.startswith(("single_stream_modulations.", "single_stream_modulation.")) and k.endswith(".weight"):
        return Q4_IMG_ROLE_MOD_SINGLE, -1

    # Flux3 per-mode image blocks (`mode_blocks.{b}.*` / `content_mode_blocks.{b}.*`)
    m = re.match(r"^(?:mode_blocks|content_mode_blocks)\.(\d+)\.(.+)$", k)
    if m:
        bid, sub = int(m.group(1)), m.group(2)
        img_mode_map = {
            "attn.qkv.weight": Q4_IMG_ROLE_DBL_IMG_QKV,
            "img_attn.qkv.weight": Q4_IMG_ROLE_DBL_IMG_QKV,
            "attn.to_out.0.weight": Q4_IMG_ROLE_DBL_IMG_PROJ,
            "attn.proj.weight": Q4_IMG_ROLE_DBL_IMG_PROJ,
            "img_attn.proj.weight": Q4_IMG_ROLE_DBL_IMG_PROJ,
            "ff.linear_in.weight": Q4_IMG_ROLE_DBL_IMG_MLP_UP,
            "mlp.linear_in.weight": Q4_IMG_ROLE_DBL_IMG_MLP_UP,
            "mlp.0.weight": Q4_IMG_ROLE_DBL_IMG_MLP_UP,
            "img_mlp.0.weight": Q4_IMG_ROLE_DBL_IMG_MLP_UP,
            "ff.linear_out.weight": Q4_IMG_ROLE_DBL_IMG_MLP_DOWN,
            "mlp.linear_out.weight": Q4_IMG_ROLE_DBL_IMG_MLP_DOWN,
            "mlp.2.weight": Q4_IMG_ROLE_DBL_IMG_MLP_DOWN,
            "img_mlp.2.weight": Q4_IMG_ROLE_DBL_IMG_MLP_DOWN,
            "attn.norm_q.weight": Q4_IMG_ROLE_DBL_IMG_Q_NORM,
            "norm.query_norm.scale": Q4_IMG_ROLE_DBL_IMG_Q_NORM,
            "attn.norm_k.weight": Q4_IMG_ROLE_DBL_IMG_K_NORM,
            "norm.key_norm.scale": Q4_IMG_ROLE_DBL_IMG_K_NORM,
        }
        return img_mode_map.get(sub, Q4_IMG_ROLE_UNKNOWN), bid

    # Flux3 per-mode text blocks (`txt_mode_blocks.{b}.*` / `context_mode_blocks.{b}.*`)
    m = re.match(r"^(?:txt_mode_blocks|context_mode_blocks)\.(\d+)\.(.+)$", k)
    if m:
        bid, sub = int(m.group(1)), m.group(2)
        txt_mode_map = {
            "attn.qkv.weight": Q4_IMG_ROLE_DBL_TXT_QKV,
            "txt_attn.qkv.weight": Q4_IMG_ROLE_DBL_TXT_QKV,
            "attn.to_out.0.weight": Q4_IMG_ROLE_DBL_TXT_PROJ,
            "attn.to_add_out.weight": Q4_IMG_ROLE_DBL_TXT_PROJ,
            "attn.proj.weight": Q4_IMG_ROLE_DBL_TXT_PROJ,
            "txt_attn.proj.weight": Q4_IMG_ROLE_DBL_TXT_PROJ,
            "ff.linear_in.weight": Q4_IMG_ROLE_DBL_TXT_MLP_UP,
            "ff_context.linear_in.weight": Q4_IMG_ROLE_DBL_TXT_MLP_UP,
            "mlp.linear_in.weight": Q4_IMG_ROLE_DBL_TXT_MLP_UP,
            "mlp.0.weight": Q4_IMG_ROLE_DBL_TXT_MLP_UP,
            "txt_mlp.0.weight": Q4_IMG_ROLE_DBL_TXT_MLP_UP,
            "ff.linear_out.weight": Q4_IMG_ROLE_DBL_TXT_MLP_DOWN,
            "ff_context.linear_out.weight": Q4_IMG_ROLE_DBL_TXT_MLP_DOWN,
            "mlp.linear_out.weight": Q4_IMG_ROLE_DBL_TXT_MLP_DOWN,
            "mlp.2.weight": Q4_IMG_ROLE_DBL_TXT_MLP_DOWN,
            "txt_mlp.2.weight": Q4_IMG_ROLE_DBL_TXT_MLP_DOWN,
            "attn.norm_q.weight": Q4_IMG_ROLE_DBL_TXT_Q_NORM,
            "attn.norm_added_q.weight": Q4_IMG_ROLE_DBL_TXT_Q_NORM,
            "norm.query_norm.scale": Q4_IMG_ROLE_DBL_TXT_Q_NORM,
            "attn.norm_k.weight": Q4_IMG_ROLE_DBL_TXT_K_NORM,
            "attn.norm_added_k.weight": Q4_IMG_ROLE_DBL_TXT_K_NORM,
            "norm.key_norm.scale": Q4_IMG_ROLE_DBL_TXT_K_NORM,
        }
        return txt_mode_map.get(sub, Q4_IMG_ROLE_UNKNOWN), bid

    # Flux3 split single-block fallback (`single_transformer_blocks.{b}.*` / `single_blocks.{b}.*`)
    m = re.match(r"^(?:single_transformer_blocks|single_blocks)\.(\d+)\.(.+)$", k)
    if m:
        bid, sub = int(m.group(1)), m.group(2)
        sgl_extra = {
            "attn.qkv.weight": Q4_IMG_ROLE_SGL_QKV,
            "attn.to_qkv.weight": Q4_IMG_ROLE_SGL_QKV,
            "attn.proj.weight": Q4_IMG_ROLE_SGL_ATTN_OUT,
            "ff.linear_in.weight": Q4_IMG_ROLE_SGL_MLP_UP,
            "mlp.linear_in.weight": Q4_IMG_ROLE_SGL_MLP_UP,
            "mlp.0.weight": Q4_IMG_ROLE_SGL_MLP_UP,
            "mlp.gate_proj.weight": Q4_IMG_ROLE_SGL_MLP_GATE,
            "mlp.up_proj.weight": Q4_IMG_ROLE_SGL_MLP_UP,
            "ff.linear_out.weight": Q4_IMG_ROLE_SGL_MLP_DOWN,
            "mlp.linear_out.weight": Q4_IMG_ROLE_SGL_MLP_DOWN,
            "mlp.2.weight": Q4_IMG_ROLE_SGL_MLP_DOWN,
            "mlp.down_proj.weight": Q4_IMG_ROLE_SGL_MLP_DOWN,
        }
        return sgl_extra.get(sub, Q4_IMG_ROLE_UNKNOWN), bid

    return Q4_IMG_ROLE_UNKNOWN, -1


def _map_qwen3_vl_4b_te_role(key: str) -> Tuple[int, int]:
    """Dual-schema role mapper for Qwen3-VL-4B-Instruct TE (HF language_model.* & ComfyUI model.layers.*)."""
    if re.match(r"^(?:model\.)*(?:visual|vision|vision_model|vision_tower|vision_proj)\.", key):
        m = re.search(r"(?:blocks|layers)\.(\d+)\.", key)
        return Q4_IMG_ROLE_TE_VISION, (int(m.group(1)) if m else -1)
    k = _strip_common_prefix(key)
    for pfx in ("language_model.model.", "language_model."):
        if k.startswith(pfx):
            k = k[len(pfx):]
            break
    return _map_qwen3_te_role(k)


def _map_qwen3_te_role(key: str) -> Tuple[int, int]:
    k = _strip_common_prefix(key)
    if k == "embed_tokens.weight":
        return Q4_IMG_ROLE_TE_EMBED_TOKENS, -1
    if k == "norm.weight":
        return Q4_IMG_ROLE_TE_FINAL_NORM, -1
    m = re.match(r"^layers\.(\d+)\.(.+)$", k)
    if m:
        bid, sub = int(m.group(1)), m.group(2)
        lmap = {
            "input_layernorm.weight": Q4_IMG_ROLE_TE_INPUT_NORM,
            "self_attn.q_proj.weight": Q4_IMG_ROLE_TE_Q_PROJ,
            "self_attn.k_proj.weight": Q4_IMG_ROLE_TE_K_PROJ,
            "self_attn.v_proj.weight": Q4_IMG_ROLE_TE_V_PROJ,
            "self_attn.o_proj.weight": Q4_IMG_ROLE_TE_O_PROJ,
            "self_attn.q_norm.weight": Q4_IMG_ROLE_TE_Q_NORM,
            "self_attn.k_norm.weight": Q4_IMG_ROLE_TE_K_NORM,
            "post_attention_layernorm.weight": Q4_IMG_ROLE_TE_POST_NORM,
            "mlp.gate_proj.weight": Q4_IMG_ROLE_TE_GATE_PROJ,
            "mlp.up_proj.weight": Q4_IMG_ROLE_TE_UP_PROJ,
            "mlp.down_proj.weight": Q4_IMG_ROLE_TE_DOWN_PROJ,
        }
        return lmap.get(sub, Q4_IMG_ROLE_UNKNOWN), bid
    return Q4_IMG_ROLE_UNKNOWN, -1


def _map_zimage_role(key: str) -> Tuple[int, int]:
    k = _strip_common_prefix(key)
    if "x_embedder" in k and k.endswith(".weight"):
        return Q4_IMG_ROLE_IMG_IN, -1
    if "cap_embedder" in k and k.endswith(".weight"):
        return Q4_IMG_ROLE_TXT_IN, -1
    if "t_embedder.mlp.0" in k and k.endswith(".weight"):
        return Q4_IMG_ROLE_TIME_IN_0, -1
    if "t_embedder.mlp.2" in k and k.endswith(".weight"):
        return Q4_IMG_ROLE_TIME_IN_1, -1
    if "final_layer" in k and "adaLN" in k and k.endswith(".weight"):
        return Q4_IMG_ROLE_FINAL_ADALN, -1
    if "final_layer" in k and "linear" in k and k.endswith(".weight"):
        return Q4_IMG_ROLE_FINAL_LINEAR, -1

    m = re.match(r"^(layers|context_refiner|noise_refiner)\.(\d+)\.(.+)$", k)
    if m:
        kind, idx, sub = m.group(1), int(m.group(2)), m.group(3)
        bid = idx if kind == "layers" else (1000 + idx if kind == "context_refiner" else 2000 + idx)
        if "adaLN" in sub:
            return Q4_IMG_ROLE_SGL_ADALN, bid
        if sub in ("attention.qkv.weight", "attention.to_qkv.weight"):
            return Q4_IMG_ROLE_SGL_QKV, bid
        if sub in ("attention.to_out.0.weight", "attention.out.weight"):
            return Q4_IMG_ROLE_SGL_ATTN_OUT, bid
        if sub in ("attention.norm_q.weight", "attention.q_norm.weight"):
            return Q4_IMG_ROLE_SGL_Q_NORM, bid
        if sub in ("attention.norm_k.weight", "attention.k_norm.weight"):
            return Q4_IMG_ROLE_SGL_K_NORM, bid
        if sub in ("feed_forward.w1.weight", "mlp.gate_proj.weight"):
            return Q4_IMG_ROLE_SGL_MLP_GATE, bid
        if sub in ("feed_forward.w3.weight", "mlp.up_proj.weight"):
            return Q4_IMG_ROLE_SGL_MLP_UP, bid
        if sub in ("feed_forward.w2.weight", "mlp.down_proj.weight"):
            return Q4_IMG_ROLE_SGL_MLP_DOWN, bid
        return Q4_IMG_ROLE_UNKNOWN, bid
    return Q4_IMG_ROLE_UNKNOWN, -1


def _map_qwen_image_21_role(key: str) -> Tuple[int, int]:
    k = _strip_common_prefix(key)
    if k in ("img_in.weight", "x_embedder.weight"):
        return Q4_IMG_ROLE_IMG_IN, -1
    if k in ("txt_in.weight", "context_embedder.weight") or k.startswith("txt_in."):
        return Q4_IMG_ROLE_TXT_IN, -1
    if k.startswith("modulation.") and k.endswith(".weight"):
        return Q4_IMG_ROLE_MOD_SINGLE, -1
    if "time_text_embed" in k and "linear_1" in k:
        return Q4_IMG_ROLE_TIME_IN_0, -1
    if "time_text_embed" in k and "linear_2" in k:
        return Q4_IMG_ROLE_TIME_IN_1, -1
    if ("norm_out" in k or "final_layer" in k) and ("linear" in k or "adaLN" in k):
        return (Q4_IMG_ROLE_FINAL_ADALN if ("norm_out" in k or "adaLN" in k) else Q4_IMG_ROLE_FINAL_LINEAR), -1
    if k == "proj_out.weight":
        return Q4_IMG_ROLE_FINAL_LINEAR, -1

    m = re.match(r"^(?:transformer_blocks|single_blocks|layers)\.(\d+)\.(.+)$", k)
    if m:
        bid, sub = int(m.group(1)), m.group(2)
        if "mod" in sub or "adaLN" in sub:
            return Q4_IMG_ROLE_SGL_ADALN, bid
        if sub in ("attn.qkv.weight", "attn.to_qkv.weight"):
            return Q4_IMG_ROLE_SGL_QKV, bid
        if sub in ("attn.to_out.0.weight", "attn.out.weight"):
            return Q4_IMG_ROLE_SGL_ATTN_OUT, bid
        if sub in ("attn.norm_q.weight", "attn.q_norm.weight"):
            return Q4_IMG_ROLE_SGL_Q_NORM, bid
        if sub in ("attn.norm_k.weight", "attn.k_norm.weight"):
            return Q4_IMG_ROLE_SGL_K_NORM, bid
        if "mlp" in sub and "gate_layer" in sub:
            return Q4_IMG_ROLE_SGL_MLP_GATE, bid
        if "mlp" in sub and ("gate_up" in sub or "net.0" in sub or "w1" in sub or "up" in sub or "proj" in sub):
            return Q4_IMG_ROLE_SGL_MLP_UP, bid
        if "mlp" in sub and ("out" in sub or "net.2" in sub or "w2" in sub or "down" in sub):
            return Q4_IMG_ROLE_SGL_MLP_DOWN, bid
        return Q4_IMG_ROLE_UNKNOWN, bid
    return Q4_IMG_ROLE_UNKNOWN, -1


def _map_vae_role(key: str) -> Tuple[int, int]:
    if key == "bn.running_mean" or key.endswith(".bn.running_mean"):
        return Q4_IMG_ROLE_VAE_BN_MEAN, -1
    if key == "bn.running_var" or key.endswith(".bn.running_var"):
        return Q4_IMG_ROLE_VAE_BN_VAR, -1
    m = re.search(r"(?:up_blocks|down_blocks|resnets|attentions)\.(\d+)", key)
    bid = int(m.group(1)) if m else -1
    return Q4_IMG_ROLE_VAE_GENERIC, bid


def _map_ming_bailing_te_role(key: str) -> Tuple[int, int]:
    """Map BailingMoeV2 (Ling-Mini-2.0) MoE TE + Qwen2-1.5B connector + mlp projector + optional vision tower."""
    if re.match(r"^(?:model\.)*(?:vision|visual|vision_model|vision_tower|vision_proj)\.", key):
        m = re.search(r"(?:blocks|layers)\.(\d+)\.", key)
        return Q4_IMG_ROLE_TE_VISION, (int(m.group(1)) if m else -1)
    if re.match(r"^(?:model\.)*(?:connector|conditioning|mlp_projector|projector|linear_proj)\.", key):
        m = re.search(r"(?:layers|blocks)\.(\d+)\.", key)
        return Q4_IMG_ROLE_TE_CONNECTOR, (int(m.group(1)) if m else -1)
    k = _strip_common_prefix(key)
    if k == "embed_tokens.weight" or k == "word_embeddings.weight":
        return Q4_IMG_ROLE_TE_EMBED_TOKENS, -1
    if k == "norm.weight" or k == "final_layernorm.weight":
        return Q4_IMG_ROLE_TE_FINAL_NORM, -1
    m = re.match(r"^layers\.(\d+)\.(.+)$", k)
    if m:
        bid, sub = int(m.group(1)), m.group(2)
        if "experts." in sub and "shared_experts" not in sub:
            return Q4_IMG_ROLE_TE_MOE_EXPERTS, bid
        if "shared_experts" in sub:
            return Q4_IMG_ROLE_TE_MOE_SHARED, bid
        if re.search(r"(?:^|\.)mlp\.(?:gate|audio_gate|image_gate)\.(?:weight|bias|expert_bias)$", sub) or "router" in sub:
            return Q4_IMG_ROLE_TE_MOE_ROUTER, bid
        if "input_layernorm" in sub:
            return Q4_IMG_ROLE_TE_INPUT_NORM, bid
        if "post_attention_layernorm" in sub:
            return Q4_IMG_ROLE_TE_POST_NORM, bid
        if "q_proj" in sub or "query_key_value" in sub:
            return Q4_IMG_ROLE_TE_Q_PROJ, bid
        if "k_proj" in sub:
            return Q4_IMG_ROLE_TE_K_PROJ, bid
        if "v_proj" in sub:
            return Q4_IMG_ROLE_TE_V_PROJ, bid
        if "o_proj" in sub or re.search(r"(?:^|\.)dense\.(?:weight|bias)$", sub):
            return Q4_IMG_ROLE_TE_O_PROJ, bid
        if "q_norm" in sub or "query_layernorm" in sub:
            return Q4_IMG_ROLE_TE_Q_NORM, bid
        if "k_norm" in sub or "key_layernorm" in sub:
            return Q4_IMG_ROLE_TE_K_NORM, bid
        if "gate_proj" in sub:
            return Q4_IMG_ROLE_TE_GATE_PROJ, bid
        if "up_proj" in sub:
            return Q4_IMG_ROLE_TE_UP_PROJ, bid
        if "down_proj" in sub:
            return Q4_IMG_ROLE_TE_DOWN_PROJ, bid
        return Q4_IMG_ROLE_UNKNOWN, bid
    return Q4_IMG_ROLE_UNKNOWN, -1


def _map_qwen_mmdit_role(key: str) -> Tuple[int, int]:
    """Map QwenImageTransformer2DModel (`Qwen-Image-2512` & `FireRed-Image-Edit-1.1`, 60L MMDiT)."""
    k = _strip_common_prefix(key)
    if k in ("img_in.weight", "x_embedder.weight"):
        return Q4_IMG_ROLE_IMG_IN, -1
    if k in ("txt_in.weight", "context_embedder.weight") or k.startswith("txt_in."):
        return Q4_IMG_ROLE_TXT_IN, -1
    if "time_text_embed" in k and "linear_1" in k:
        return Q4_IMG_ROLE_TIME_IN_0, -1
    if "time_text_embed" in k and "linear_2" in k:
        return Q4_IMG_ROLE_TIME_IN_1, -1
    if ("norm_out" in k or "final_layer" in k) and ("linear" in k or "adaLN" in k):
        return (Q4_IMG_ROLE_FINAL_ADALN if ("norm_out" in k or "adaLN" in k) else Q4_IMG_ROLE_FINAL_LINEAR), -1
    if k == "proj_out.weight":
        return Q4_IMG_ROLE_FINAL_LINEAR, -1

    m = re.match(r"^(?:transformer_blocks|double_blocks)\.(\d+)\.(.+)$", k)
    if m:
        bid, sub = int(m.group(1)), m.group(2)
        if sub.startswith("img_mod"):
            return Q4_IMG_ROLE_MOD_DOUBLE_IMG, bid
        if sub.startswith("txt_mod"):
            return Q4_IMG_ROLE_MOD_DOUBLE_TXT, bid
        if sub in ("attn.qkv.weight", "attn.to_qkv.weight"):
            return Q4_IMG_ROLE_DBL_IMG_QKV, bid
        if sub in ("attn.to_out.0.weight", "attn.to_out.weight"):
            return Q4_IMG_ROLE_DBL_IMG_PROJ, bid
        if sub in ("attn.add_qkv_proj.weight",):
            return Q4_IMG_ROLE_DBL_TXT_QKV, bid
        if sub in ("attn.to_add_out.weight",):
            return Q4_IMG_ROLE_DBL_TXT_PROJ, bid
        if sub in ("attn.norm_q.weight",):
            return Q4_IMG_ROLE_DBL_IMG_Q_NORM, bid
        if sub in ("attn.norm_k.weight",):
            return Q4_IMG_ROLE_DBL_IMG_K_NORM, bid
        if sub in ("attn.norm_added_q.weight",):
            return Q4_IMG_ROLE_DBL_TXT_Q_NORM, bid
        if sub in ("attn.norm_added_k.weight",):
            return Q4_IMG_ROLE_DBL_TXT_K_NORM, bid
        if sub.startswith("img_mlp.") and ("net.0" in sub or "gate_up" in sub or "fc1" in sub or "linear_in" in sub):
            return Q4_IMG_ROLE_DBL_IMG_MLP_UP, bid
        if sub.startswith("img_mlp.") and ("net.2" in sub or "out" in sub or "fc2" in sub or "linear_out" in sub):
            return Q4_IMG_ROLE_DBL_IMG_MLP_DOWN, bid
        if sub.startswith("txt_mlp.") and ("net.0" in sub or "gate_up" in sub or "fc1" in sub or "linear_in" in sub):
            return Q4_IMG_ROLE_DBL_TXT_MLP_UP, bid
        if sub.startswith("txt_mlp.") and ("net.2" in sub or "out" in sub or "fc2" in sub or "linear_out" in sub):
            return Q4_IMG_ROLE_DBL_TXT_MLP_DOWN, bid
        return Q4_IMG_ROLE_UNKNOWN, bid
    return Q4_IMG_ROLE_UNKNOWN, -1


def _select_quant_format(
    *,
    arch_name: str,
    profile_name: str,
    logical_name: str,
    role_id: int,
    block_id: int,
    shape: Tuple[int, ...],
    fp8_scale_group: int = 0,
    fwht64: bool = False,
    total_double_layers: int = 0,
    total_single_layers: int = 0,
) -> Tuple[int, int, int, int, int, int, int, str, str, int, int]:
    """Choose `(qtype, layout, swizzle, exp_bias, tflags, fwht_bs, fwht_seed, fmt_label, reason, svd_rank, fp8_sg)`."""
    tflags = 0
    if role_id in _ADALN_FP32_ROLES:
        tflags |= Q4_IMG_TFLAG_FP32_ACCUM_REQ
    # sd.cpp#2074: Z-Image (Base & Turbo) & Ming-Image attention o_proj needs 1/16 pre-scale + 16x epilogue guard
    if arch_name in ("ming_image_02", "z_image_turbo", "z_image") and role_id == Q4_IMG_ROLE_SGL_ATTN_OUT:
        tflags |= Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16

    # VAEs (`vae_flux2` & `vae_qwen_wan`): 100% lossless BF16 weights + FP32 GroupNorm/BN/residual flags
    if arch_name in ("vae_flux2", "vae_qwen_wan"):
        if role_id in (Q4_IMG_ROLE_VAE_BN_MEAN, Q4_IMG_ROLE_VAE_BN_VAR):
            return (Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0,
                    Q4_IMG_TFLAG_FP32_ACCUM_REQ, 0, 0, "F32", "vae_bn_fp32", 0, 0)
        vf = Q4_IMG_TFLAG_BF16_PINNED | Q4_IMG_TFLAG_FP32_ACCUM_REQ
        return (Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, vf, 0, 0, "BF16", "vae_lossless_bf16", 0, 0)

    # TE embed_tokens: 4096B-aligned O_DIRECT BF16 row lookup (0 MB RAM resident!)
    if role_id == Q4_IMG_ROLE_TE_EMBED_TOKENS:
        ef = Q4_IMG_TFLAG_BF16_PINNED | Q4_IMG_TFLAG_O_DIRECT_ROW
        return (Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, ef, 0, 0, "BF16", "te_embed_odirect_bf16", 0, 0)

    # BailingMoeV2 router stays strictly BF16
    if role_id == Q4_IMG_ROLE_TE_MOE_ROUTER:
        tflags |= Q4_IMG_TFLAG_BF16_PINNED | Q4_IMG_TFLAG_FP32_ACCUM_REQ
        return (Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, tflags, 0, 0, "BF16", "moe_router_bf16", 0, 0)

    # Pinned global boundary & modulation tensors stay strictly BF16 (note: per-block img_mod/txt_mod in MMDiT
    # have block_id >= 0 and stay BF16 or Q8 depending on alignment; global block_id == -1 ALWAYS BF16!)
    if role_id in _GLOBAL_PINNED_BF16_ROLES and block_id < 0:
        tflags |= Q4_IMG_TFLAG_BF16_PINNED
        return (Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, tflags, 0, 0, "BF16", "global_boundary_bf16", 0, 0)

    prof = PROFILE_SPECS[profile_name]

    # Peak-Photorealism profiles (#1449) & ConvRot --fwht64: keep ALL per-block AdaLN modulation linears
    # strictly BF16 with FP32 accumulation required (zero AdaLN quantization drift!).
    if (fwht64 or prof.get("adaln_bf16", False)) and role_id in _ADALN_FP32_ROLES:
        tflags |= Q4_IMG_TFLAG_BF16_PINNED | Q4_IMG_TFLAG_FP32_ACCUM_REQ
        reason_ad = "photo_adaln_bf16_fp32accum" if prof.get("adaln_bf16", False) else "adaln_convrot_bf16"
        return (Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, tflags, 0, 0, "BF16", reason_ad, 0, 0)

    # Non-2D tensors (norms, biases, convs) stay BF16
    if len(shape) != 2:
        tflags |= Q4_IMG_TFLAG_BF16_PINNED
        return (Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, tflags, 0, 0, "BF16", "non_2d_bf16", 0, 0)

    n_rows, k_cols = int(shape[0]), int(shape[1])
    if (n_rows * k_cols) < 65536:
        tflags |= Q4_IMG_TFLAG_BF16_PINNED
        return (Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, tflags, 0, 0, "BF16", "small_tensor_bf16", 0, 0)

    # Asymmetric BailingMoeV2 TE rule (#1073, #1104, #1129):
    #   - Learned query token embeddings (e.g. projector.query_tokens_dict.16x16) -> BF16
    #   - Sparse routed MoE experts -> W4_G64 (TILE32) or W4_SVD_R32 under photo_mixed_svd
    #   - Shared experts / attn / Qwen2-1.5B connector / projectors -> Q8_G64 (or W4_FWHT under q_hadamard_w4_byom)
    if arch_name == "ming_bailing_te":
        if "query_tokens" in logical_name:
            tflags |= Q4_IMG_TFLAG_BF16_PINNED
            return (Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, tflags, 0, 0, "BF16", "query_tokens_bf16", 0, 0)
        if (n_rows % 32) != 0 or (k_cols % 256) != 0:
            tflags |= Q4_IMG_TFLAG_BF16_PINNED
            return (Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, tflags, 0, 0, "BF16", "unaligned_bf16", 0, 0)
        if role_id == Q4_IMG_ROLE_TE_MOE_EXPERTS:
            if profile_name == "photo_mixed_svd":
                tflags |= Q4_IMG_TFLAG_HAS_SVD_LOWRANK
                return (Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                        Q4_CANONICAL_EXP_BIAS, tflags, 0, 0, "W4_SVD_R32", "moe_routed_expert_w4_svd_r32", 32, 0)
            if profile_name == "q_hadamard_w4_byom" or fwht64:
                tflags |= Q4_IMG_TFLAG_FWHT64
                return (Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                        Q4_CANONICAL_EXP_BIAS, tflags, 64, Q4_FWHT_SEED_CANONICAL, "W4_FWHT", "moe_routed_expert_w4", 0, 0)
            return (Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                    Q4_CANONICAL_EXP_BIAS, tflags, 0, 0, "W4_G64", "moe_routed_expert_w4", 0, 0)
        if role_id == Q4_IMG_ROLE_TE_CONNECTOR and profile_name == "q_hadamard_w4_byom":
            tflags |= Q4_IMG_TFLAG_FWHT64
            return (Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                    Q4_CANONICAL_EXP_BIAS, tflags, 64, Q4_FWHT_SEED_CANONICAL, "W4_FWHT", "moe_connector_w4", 0, 0)
        if profile_name == "q_max_w8_row":
            if fwht64:
                tflags |= Q4_IMG_TFLAG_FWHT64
                return (Q4_QT_HVX_Q8_G64, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE,
                        0, tflags, 64, Q4_FWHT_SEED_CANONICAL, "Q8_ROW_FWHT", "moe_shared_or_connector_w8_row", 0, 0)
            return (Q4_QT_HVX_Q8_G64, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE,
                    0, tflags, 0, 0, "Q8_ROW", "moe_shared_or_connector_w8_row", 0, 0)
        if fwht64:
            tflags |= Q4_IMG_TFLAG_FWHT64
            return (Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                    Q4_CANONICAL_EXP_BIAS, tflags, 64, Q4_FWHT_SEED_CANONICAL, "Q8_FWHT", "moe_shared_or_connector_w8", 0, 0)
        return (Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                Q4_CANONICAL_EXP_BIAS, tflags, 0, 0, "Q8_G64", "moe_shared_or_connector_w8", 0, 0)

    if prof.get("is_photo_profile", False):
        # Peak-Photorealism block sensitivity classification (#1449):
        #   - First-2 & Last-2 transformer blocks (`is_edge_block`)
        #   - Z-Image / Ming refiner blocks (`block_id >= 1000`)
        #   - All Attention projections (`_ATTN_ROLES`)
        is_refiner = block_id >= 1000
        if total_double_layers > 0 and total_single_layers > 0:
            is_first2 = (20 <= role_id <= 35) and (0 <= block_id < 2)
            is_last2 = (40 <= role_id <= 49) and (0 <= block_id < 1000) and (block_id >= max(0, total_single_layers - 2))
            is_edge_block = is_first2 or is_last2
        elif total_double_layers > 0:
            is_edge_block = (0 <= block_id < 2) or (
                0 <= block_id < 1000 and block_id >= max(0, total_double_layers - 2)
            )
        elif total_single_layers > 0:
            is_edge_block = (0 <= block_id < 2) or (
                0 <= block_id < 1000 and block_id >= max(0, total_single_layers - 2)
            )
        else:
            is_edge_block = (block_id == 0)

        is_attn = role_id in _ATTN_ROLES
        is_fused_sgl = role_id in (Q4_IMG_ROLE_SGL_LINEAR1, Q4_IMG_ROLE_SGL_LINEAR2)

        if is_edge_block:
            if is_attn or is_fused_sgl:
                fmt = prof["edge_attn_fmt"]
                reason = "photo_edge_block_bf16" if fmt == "BF16" else "photo_edge_block_q8"
            else:
                fmt = prof["edge_ffn_fmt"]
                reason = "photo_edge_ffn_bf16" if fmt == "BF16" else "photo_edge_ffn_q8"
        elif is_refiner:
            fmt = prof["refiner_fmt"]
            reason = "photo_refiner_q8"
        elif is_attn:
            fmt = prof["sens_fmt"]
            reason = "photo_attn_q8" if fmt == "Q8_G64" else "photo_attn_fp8"
        else:
            fmt = prof["base_fmt"]
            reason = "photo_bulk_linear"

        if fmt == "BF16":
            tflags |= Q4_IMG_TFLAG_BF16_PINNED
            return (Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, tflags, 0, 0, "BF16", reason, 0, 0)
    else:
        is_sensitive = (
            role_id in _SENSITIVE_Q8_ROLES
            or role_id in (Q4_IMG_ROLE_MOD_DOUBLE_IMG, Q4_IMG_ROLE_MOD_DOUBLE_TXT)
            or block_id == 0
            or block_id >= 1000  # Z-Image / Ming context_refiner / noise_refiner blocks
            or (arch_name in ("qwen3_4b_te", "qwen3_vl_4b_te") and block_id in (0, 26, 34, 35))
        )
        fmt = prof["sens_fmt"] if is_sensitive else prof["base_fmt"]
        reason = "sensitive_block_proj" if is_sensitive else "bulk_block_linear"

    # FP8_E4M3 uses ROW_MAJOR (requires only K%64==0 when group=64, or any 2D when group=0)
    if fmt == "FP8_E4M3":
        sg = fp8_scale_group if (fp8_scale_group == 64 and (k_cols % 64) == 0) else 0
        if (n_rows % 32) != 0 or (k_cols % 64) != 0:
            tflags |= Q4_IMG_TFLAG_BF16_PINNED
            return (Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, tflags, 0, 0, "BF16", "unaligned_fp8_bf16", 0, 0)
        return (Q4_IMG_QT_FP8_E4M3, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, tflags, 0, 0, "FP8_E4M3", reason, 0, sg)

    # Per-row INT8 (`Q8_ROW`, chained-K 54.8 TOPS W8A8 HMX): ROW_MAJOR int8[N,K] + float32[N] scales
    if fmt == "Q8_ROW":
        if (n_rows % 32) != 0 or (k_cols % 64) != 0:
            tflags |= Q4_IMG_TFLAG_BF16_PINNED
            return (Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, tflags, 0, 0, "BF16", "unaligned_q8row_bf16", 0, 0)
        if fwht64:
            tflags |= Q4_IMG_TFLAG_FWHT64
            return (Q4_QT_HVX_Q8_G64, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE,
                    0, tflags, 64, Q4_FWHT_SEED_CANONICAL, "Q8_ROW_FWHT", reason, 0, 0)
        return (Q4_QT_HVX_Q8_G64, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE,
                0, tflags, 0, 0, "Q8_ROW", reason, 0, 0)

    # TILE32 formats require N%32==0 and K%256==0
    if (n_rows % 32) != 0 or (k_cols % 256) != 0:
        tflags |= Q4_IMG_TFLAG_BF16_PINNED
        return (Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, Q4_SWZ_NONE, 0, tflags, 0, 0, "BF16", "small_or_unaligned_bf16", 0, 0)

    # Hardware ABI check: W6_G64 TILE32 requires K % 512 == 0 (dsp/q4_dequant_ref.c:254)
    if fmt == "W6_G64" and (k_cols % 512) != 0:
        fmt = "Q8_G64"
        reason = "k_mod_512_promote_q8"

    if fmt == "Q8_G64":
        if fwht64:
            tflags |= Q4_IMG_TFLAG_FWHT64
            return (Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                    Q4_CANONICAL_EXP_BIAS, tflags, 64, Q4_FWHT_SEED_CANONICAL, "Q8_FWHT", reason, 0, 0)
        return (Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                Q4_CANONICAL_EXP_BIAS, tflags, 0, 0, "Q8_G64", reason, 0, 0)
    if fmt == "W6_G64":
        if fwht64:
            tflags |= Q4_IMG_TFLAG_FWHT64
            return (Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                    Q4_CANONICAL_EXP_BIAS, tflags, 64, Q4_FWHT_SEED_CANONICAL, "W6_FWHT", reason, 0, 0)
        return (Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                Q4_CANONICAL_EXP_BIAS, tflags, 0, 0, "W6_G64", reason, 0, 0)
    if fmt == "W4_G64":
        if fwht64:
            tflags |= Q4_IMG_TFLAG_FWHT64
            return (Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                    Q4_CANONICAL_EXP_BIAS, tflags, 64, Q4_FWHT_SEED_CANONICAL, "W4_FWHT", reason, 0, 0)
        return (Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                Q4_CANONICAL_EXP_BIAS, tflags, 0, 0, "W4_G64", reason, 0, 0)
    if fmt == "W4_FWHT":
        tflags |= Q4_IMG_TFLAG_FWHT64
        return (Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                Q4_CANONICAL_EXP_BIAS, tflags, 64, Q4_FWHT_SEED_CANONICAL, "W4_FWHT", reason, 0, 0)
    if fmt in ("W4_SVD_R32", "W4_SVD_R64", "W4_SVD_R128"):
        rank = 128 if fmt == "W4_SVD_R128" else (64 if fmt == "W4_SVD_R64" else 32)
        tflags |= Q4_IMG_TFLAG_HAS_SVD_LOWRANK
        return (Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32, Q4_SWZ_HVX_TILE32,
                Q4_CANONICAL_EXP_BIAS, tflags, 0, 0, fmt, reason, rank, 0)
    raise ValueError(f"Unexpected quant format {fmt!r}")


def build_pack_plan(
    src: StreamingSafetensorsSource,
    *,
    arch_name: str,
    profile_name: str,
    tap_layers: Optional[Sequence[int]] = None,
    keep_all_te_layers: bool = False,
    keep_vision: bool = False,
    vision_only: bool = False,
    fp8_scale_group: int = 0,
    fwht64: bool = False,
) -> Tuple[List[LogicalTensorPlan], Dict[str, Any]]:
    """Inspect header-only safetensors metadata and build an ordered streaming pack plan."""
    if vision_only:
        if arch_name != "ming_bailing_te":
            raise ValueError(f"--vision-only is only supported for arch='ming_bailing_te', got {arch_name!r}")
        keep_vision = True
    all_keys = sorted(src.keys())
    key_set = set(all_keys)
    consumed: set = set()
    raw_entries: List[Tuple[str, Tuple[str, ...], int, int, Tuple[int, ...], bool]] = []
    meta_notes: Dict[str, Any] = {
        "dropped_keys": [],
        "fused_qkv_count": 0,
        "detected_double_layers": 0,
        "detected_single_layers": 0,
        "detected_refiner_layers": 0,
    }

    # Determine max layer cutoff for Qwen3-4B / Qwen3-VL-4B TE (--tap-layers 9,18,27 => 27L = layers 0..26)
    te_max_layers: Optional[int] = None
    if arch_name in ("qwen3_4b_te", "qwen3_vl_4b_te") and not keep_all_te_layers:
        if tap_layers:
            te_max_layers = max(int(x) for x in tap_layers if int(x) > 0)
        else:
            te_max_layers = ARCH_SPECS[arch_name].n_single_layers  # 35 for qwen3_4b_te, 36 for qwen3_vl_4b_te

    def _stage_entry(
        logical_name: str,
        source_keys: Tuple[str, ...],
        role_id: int,
        block_id: int,
        shape: Tuple[int, ...],
        fuse_dim0: bool = False,
    ) -> None:
        raw_entries.append((logical_name, source_keys, role_id, block_id, shape, fuse_dim0))

    # Pass 1: Detect & fuse split Diffusers Q/K/V triples into canonical fused QKV weights
    if arch_name in ("flux2_klein_4b", "flux3_klein_5b", "qwen_image_2512", "firered_edit_11"):
        for k in all_keys:
            m = re.match(
                r"^((?:model\.diffusion_model\.|transformer\.)?(?:transformer_blocks|mode_blocks|content_mode_blocks)\.(\d+)\.attn\.)to_q\.weight$",
                k,
            )
            if m:
                pfx, bid = m.group(1), int(m.group(2))
                kq, kk, kv = f"{pfx}to_q.weight", f"{pfx}to_k.weight", f"{pfx}to_v.weight"
                if kk in key_set and kv in key_set:
                    sq, sk, sv = src.key_shapes[kq], src.key_shapes[kk], src.key_shapes[kv]
                    if len(sq) == 2 and sq[1] == sk[1] == sv[1]:
                        fused_shape = (sq[0] + sk[0] + sv[0], sq[1])
                        _stage_entry(
                            f"double_blocks.{bid}.img_attn.qkv.weight",
                            (kq, kk, kv),
                            Q4_IMG_ROLE_DBL_IMG_QKV,
                            bid,
                            fused_shape,
                            fuse_dim0=True,
                        )
                        consumed.update((kq, kk, kv))
                        meta_notes["fused_qkv_count"] += 1
            m2 = re.match(r"^((?:model\.diffusion_model\.|transformer\.)?transformer_blocks\.(\d+)\.attn\.)add_q_proj\.weight$", k)
            if m2:
                pfx, bid = m2.group(1), int(m2.group(2))
                kq, kk, kv = f"{pfx}add_q_proj.weight", f"{pfx}add_k_proj.weight", f"{pfx}add_v_proj.weight"
                if kk in key_set and kv in key_set:
                    sq, sk, sv = src.key_shapes[kq], src.key_shapes[kk], src.key_shapes[kv]
                    if len(sq) == 2 and sq[1] == sk[1] == sv[1]:
                        fused_shape = (sq[0] + sk[0] + sv[0], sq[1])
                        _stage_entry(
                            f"double_blocks.{bid}.txt_attn.qkv.weight",
                            (kq, kk, kv),
                            Q4_IMG_ROLE_DBL_TXT_QKV,
                            bid,
                            fused_shape,
                            fuse_dim0=True,
                        )
                        consumed.update((kq, kk, kv))
                        meta_notes["fused_qkv_count"] += 1
            if arch_name == "flux3_klein_5b":
                m3 = re.match(
                    r"^((?:model\.diffusion_model\.|transformer\.)?(?:txt_mode_blocks|context_mode_blocks)\.(\d+)\.attn\.)to_q\.weight$",
                    k,
                )
                if m3:
                    pfx, bid = m3.group(1), int(m3.group(2))
                    kq, kk, kv = f"{pfx}to_q.weight", f"{pfx}to_k.weight", f"{pfx}to_v.weight"
                    if kk in key_set and kv in key_set:
                        sq, sk, sv = src.key_shapes[kq], src.key_shapes[kk], src.key_shapes[kv]
                        if len(sq) == 2 and sq[1] == sk[1] == sv[1]:
                            fused_shape = (sq[0] + sk[0] + sv[0], sq[1])
                            _stage_entry(
                                f"double_blocks.{bid}.txt_attn.qkv.weight",
                                (kq, kk, kv),
                                Q4_IMG_ROLE_DBL_TXT_QKV,
                                bid,
                                fused_shape,
                                fuse_dim0=True,
                            )
                            consumed.update((kq, kk, kv))
                            meta_notes["fused_qkv_count"] += 1
                m4 = re.match(
                    r"^((?:model\.diffusion_model\.|transformer\.)?(?:single_transformer_blocks|single_blocks)\.(\d+)\.attn\.)to_q\.weight$",
                    k,
                )
                if m4:
                    pfx, bid = m4.group(1), int(m4.group(2))
                    kq, kk, kv = f"{pfx}to_q.weight", f"{pfx}to_k.weight", f"{pfx}to_v.weight"
                    if kk in key_set and kv in key_set:
                        sq, sk, sv = src.key_shapes[kq], src.key_shapes[kk], src.key_shapes[kv]
                        if len(sq) == 2 and sq[1] == sk[1] == sv[1]:
                            fused_shape = (sq[0] + sk[0] + sv[0], sq[1])
                            _stage_entry(
                                f"single_blocks.{bid}.attn.qkv.weight",
                                (kq, kk, kv),
                                Q4_IMG_ROLE_SGL_QKV,
                                bid,
                                fused_shape,
                                fuse_dim0=True,
                            )
                            consumed.update((kq, kk, kv))
                            meta_notes["fused_qkv_count"] += 1

    elif arch_name in ("z_image_turbo", "z_image", "ming_image_02", "qwen_image_21_byom", "qwen_image_21"):
        for k in all_keys:
            m = re.match(
                r"^((?:model\.diffusion_model\.|transformer\.)?(layers|context_refiner|noise_refiner|transformer_blocks)\.(\d+)\.(?:attention|attn)\.)to_q\.weight$",
                k,
            )
            if m:
                pfx, kind, idx = m.group(1), m.group(2), int(m.group(3))
                kq, kk, kv = f"{pfx}to_q.weight", f"{pfx}to_k.weight", f"{pfx}to_v.weight"
                if kk in key_set and kv in key_set:
                    sq, sk, sv = src.key_shapes[kq], src.key_shapes[kk], src.key_shapes[kv]
                    if len(sq) == 2 and sq[1] == sk[1] == sv[1]:
                        bid = idx if kind in ("layers", "transformer_blocks") else (1000 + idx if kind == "context_refiner" else 2000 + idx)
                        fused_shape = (sq[0] + sk[0] + sv[0], sq[1])
                        _stage_entry(
                            f"{kind}.{idx}.attn.qkv.weight",
                            (kq, kk, kv),
                            Q4_IMG_ROLE_SGL_QKV,
                            bid,
                            fused_shape,
                            fuse_dim0=True,
                        )
                        consumed.update((kq, kk, kv))
                        meta_notes["fused_qkv_count"] += 1

    # Pass 2: Map all remaining non-dropped tensors
    role_mapper: Callable[[str], Tuple[int, int]] = {
        "flux2_klein_4b": _map_flux2_role,
        "flux3_klein_5b": _map_flux3_role,
        "qwen3_4b_te": _map_qwen3_te_role,
        "qwen3_vl_4b_te": _map_qwen3_vl_4b_te_role,
        "vae_flux2": _map_vae_role,
        "vae_qwen_wan": _map_vae_role,
        "z_image_turbo": _map_zimage_role,
        "z_image": _map_zimage_role,
        "ming_image_02": _map_zimage_role,  # Identical 30L+2 refiner S3-DiT structure (#1071/#1081)
        "ming_bailing_te": _map_ming_bailing_te_role,
        "qwen_image_2512": _map_qwen_mmdit_role,
        "firered_edit_11": _map_qwen_mmdit_role,
        "qwen_image_21_byom": _map_qwen_image_21_role,
        "qwen_image_21": _map_qwen_image_21_role,
    }[arch_name]

    for k in all_keys:
        if k in consumed:
            continue
        # Drop lm_head for text encoders
        if arch_name in ("qwen3_4b_te", "qwen3_vl_4b_te", "ming_bailing_te") and (
            k == "lm_head.weight" or k.endswith(".lm_head.weight")
        ):
            meta_notes["dropped_keys"].append(k)
            continue
        # Drop integer batch-norm tracking counter for VAEs
        if arch_name in ("vae_flux2", "vae_qwen_wan") and k.endswith("num_batches_tracked"):
            meta_notes["dropped_keys"].append(k)
            continue

        role_id, block_id = role_mapper(k)
        # Standalone Stage-1 ViT + linear_proj mode for Ming BailingMoeV2 TE (IMG-02b)
        if vision_only:
            is_lp = (
                role_id == Q4_IMG_ROLE_TE_CONNECTOR
                and block_id < 0
                and bool(re.match(r"^(?:model\.)*linear_proj\.", k))
            )
            if role_id != Q4_IMG_ROLE_TE_VISION and not is_lp:
                meta_notes["dropped_keys"].append(k)
                continue
        # Strip unused vision tower from multimodal TEs unless --keep-vision is explicitly set
        if arch_name in ("ming_bailing_te", "qwen3_vl_4b_te") and role_id == Q4_IMG_ROLE_TE_VISION and not keep_vision:
            meta_notes["dropped_keys"].append(k)
            continue
        # Drop pruned TE layers above tap cutoff
        if arch_name in ("qwen3_4b_te", "qwen3_vl_4b_te") and te_max_layers is not None and block_id >= te_max_layers:
            meta_notes["dropped_keys"].append(k)
            continue

        shape = src.key_shapes[k]
        _stage_entry(k, (k,), role_id, block_id, shape, fuse_dim0=False)

    # Track detected block counts BEFORE selecting quant formats (enables exact first-2 / last-2 edge detection!)
    dbl_ids = {bid for _, _, rid, bid, _, _ in raw_entries if 20 <= rid <= 35 and bid >= 0}
    sgl_ids = {bid for _, _, rid, bid, _, _ in raw_entries if (40 <= rid <= 49 or 61 <= rid <= 75) and 0 <= bid < 1000}
    ref_ids = {bid - 1000 for _, _, _, bid, _, _ in raw_entries if 1000 <= bid < 2000}
    n_dbl_det = (max(dbl_ids) + 1) if dbl_ids else 0
    n_sgl_det = (max(sgl_ids) + 1) if sgl_ids else 0
    n_ref_det = (max(ref_ids) + 1) if ref_ids else 0
    meta_notes["detected_double_layers"] = n_dbl_det
    meta_notes["detected_single_layers"] = n_sgl_det
    meta_notes["detected_refiner_layers"] = n_ref_det

    # Pass 3: Resolve per-tensor quantization format with exact full-depth awareness
    plans: List[LogicalTensorPlan] = []
    for logical_name, source_keys, role_id, block_id, shape, fuse_dim0 in raw_entries:
        qt, lay, swz, ebias, tflags, fbs, fseed, flbl, reason, svd_r, fp8_sg = _select_quant_format(
            arch_name=arch_name,
            profile_name=profile_name,
            logical_name=logical_name,
            role_id=role_id,
            block_id=block_id,
            shape=shape,
            fp8_scale_group=fp8_scale_group,
            fwht64=fwht64,
            total_double_layers=n_dbl_det,
            total_single_layers=n_sgl_det,
        )
        plans.append(LogicalTensorPlan(
            logical_name=logical_name,
            source_keys=source_keys,
            role_id=role_id,
            block_id=block_id,
            shape=shape,
            qtype=qt,
            layout_mode=lay,
            swizzle_id=swz,
            scale_exp_bias=ebias,
            flags=tflags,
            fwht_block_size=fbs,
            fwht_seed=fseed,
            quant_fmt_label=flbl,
            reason=reason,
            fuse_dim0=fuse_dim0,
            svd_rank=svd_r,
            fp8_scale_group=fp8_sg,
        ))

    # Sort deterministically: globals first (block_id == -1), then by (block_id, role_id, logical_name)
    plans.sort(key=lambda p: (0 if p.block_id < 0 else 1, p.block_id, p.role_id, p.logical_name))
    return plans, meta_notes


# =============================================================================
# 7. Exact Struct Pack / Unpack Helpers (`q4_img_header_t` & `q4_img_tensor_desc_t`)
# =============================================================================

def pack_img_tensor_desc(
    *,
    role_id: int,
    block_id: int,
    qtype: int,
    layout_mode: int,
    swizzle_id: int,
    scale_exp_bias: int,
    flags: int,
    dims: Sequence[int],
    file_offset: int,
    byte_size: int,
    fwht_block_size: int,
    fwht_seed: int,
    plane_off: Sequence[int],
) -> bytes:
    d4 = [int(dims[i]) if i < len(dims) else 0 for i in range(4)]
    p4 = [int(plane_off[i]) if i < len(plane_off) else 0 for i in range(4)]
    rec = struct.pack(
        _IMG_TDESC_FMT,
        int(role_id),
        int(block_id),
        int(qtype),
        int(layout_mode),
        int(swizzle_id),
        int(scale_exp_bias),
        int(flags),
        d4[0], d4[1], d4[2], d4[3],
        int(file_offset),
        int(byte_size),
        int(fwht_block_size),
        int(fwht_seed),
        p4[0], p4[1], p4[2], p4[3],
        b"\x00" * 56,
    )
    assert len(rec) == Q4_IMG_DESC_BYTES
    return rec


def unpack_img_tensor_desc(buf: bytes) -> Dict[str, Any]:
    if len(buf) != Q4_IMG_DESC_BYTES:
        raise VerifyError(f"Tensor desc must be {Q4_IMG_DESC_BYTES} B, got {len(buf)}")
    vals = struct.unpack(_IMG_TDESC_FMT, buf)
    return {
        "role_id": vals[0],
        "block_id": vals[1],
        "qtype": vals[2],
        "layout_mode": vals[3],
        "swizzle_id": vals[4],
        "scale_exp_bias": vals[5],
        "flags": vals[6],
        "dims": (vals[7], vals[8], vals[9], vals[10]),
        "file_offset": vals[11],
        "byte_size": vals[12],
        "fwht_block_size": vals[13],
        "fwht_seed": vals[14],
        "plane_off": (vals[15], vals[16], vals[17], vals[18]),
        "reserved": vals[19],
    }


def pack_img_header(
    *,
    arch_id: int,
    component_kind: int,
    flags: int,
    hidden_size: int,
    mlp_dim: int,
    n_double_layers: int,
    n_single_layers: int,
    n_refiner_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    in_channels: int,
    txt_dim: int,
    n_rope_axes: int,
    rope_axes_dims: Sequence[int],
    rope_theta: float,
    norm_eps: float,
    default_steps: int,
    default_cfg: float,
    flow_base_shift: float,
    te_tap_layers: Sequence[int],
    tensor_table_off: int,
    tensor_count: int,
    data_off: int,
    total_file_bytes: int,
    preview_proj_off: int,
    preview_proj_bytes: int,
    vae_bn_channels: int,
    vae_bn_off: int,
    scale_audit_tuple: Tuple[int, int, int, int, int, int, float, float],
    license_spdx: str,
    quant_profile: str,
    source_sha256: bytes,
    payload_sha256: bytes,
) -> bytes:
    ra4 = [int(rope_axes_dims[i]) if i < len(rope_axes_dims) else 0 for i in range(4)]
    tp4 = [int(te_tap_layers[i]) if i < len(te_tap_layers) else 0 for i in range(4)]
    lic_b = license_spdx.encode("ascii")[:31].ljust(32, b"\x00")
    qpr_b = quant_profile.encode("ascii")[:63].ljust(64, b"\x00")
    src_b = (bytes(source_sha256) + b"\x00" * 32)[:32]
    pay_b = (bytes(payload_sha256) + b"\x00" * 32)[:32]
    hdr = struct.pack(
        _IMG_HDR_FMT,
        Q4_MAGIC_IMG,
        Q4_IMG_FMT_VERSION,
        Q4_IMG_HEADER_BYTES,
        int(arch_id),
        int(component_kind),
        int(flags),
        int(hidden_size),
        int(mlp_dim),
        int(n_double_layers),
        int(n_single_layers),
        int(n_refiner_layers),
        int(n_heads),
        int(n_kv_heads),
        int(head_dim),
        int(in_channels),
        int(txt_dim),
        int(n_rope_axes),
        ra4[0], ra4[1], ra4[2], ra4[3],
        float(rope_theta),
        float(norm_eps),
        int(default_steps),
        float(default_cfg),
        float(flow_base_shift),
        tp4[0], tp4[1], tp4[2], tp4[3],
        int(tensor_table_off),
        int(tensor_count),
        0,  # reserved0
        int(data_off),
        int(total_file_bytes),
        int(preview_proj_off),
        int(preview_proj_bytes),
        int(vae_bn_channels),
        int(vae_bn_off),
        *scale_audit_tuple,
        lic_b,
        qpr_b,
        src_b,
        pay_b,
        b"\x00" * (Q4_IMG_HEADER_BYTES - 368),
    )
    assert len(hdr) == Q4_IMG_HEADER_BYTES
    return hdr


def unpack_img_header(buf: bytes) -> Dict[str, Any]:
    if len(buf) != Q4_IMG_HEADER_BYTES:
        raise VerifyError(f"Header must be {Q4_IMG_HEADER_BYTES} B, got {len(buf)}")
    v = struct.unpack(_IMG_HDR_FMT, buf)
    return {
        "magic": v[0],
        "version": v[1],
        "header_bytes": v[2],
        "arch_id": v[3],
        "component_kind": v[4],
        "flags": v[5],
        "hidden_size": v[6],
        "mlp_dim": v[7],
        "n_double_layers": v[8],
        "n_single_layers": v[9],
        "n_refiner_layers": v[10],
        "n_heads": v[11],
        "n_kv_heads": v[12],
        "head_dim": v[13],
        "in_channels": v[14],
        "txt_dim": v[15],
        "n_rope_axes": v[16],
        "rope_axes_dims": (v[17], v[18], v[19], v[20]),
        "rope_theta": v[21],
        "norm_eps": v[22],
        "default_steps": v[23],
        "default_cfg": v[24],
        "flow_base_shift": v[25],
        "te_tap_layers": (v[26], v[27], v[28], v[29]),
        "tensor_table_off": v[30],
        "tensor_count": v[31],
        "reserved0": v[32],
        "data_off": v[33],
        "total_file_bytes": v[34],
        "preview_proj_off": v[35],
        "preview_proj_bytes": v[36],
        "vae_bn_channels": v[37],
        "vae_bn_off": v[38],
        "scale_audit": {
            "nan_count": v[39],
            "inf_count": v[40],
            "overflow_count": v[41],
            "subnormal_count": v[42],
            "zero_count": v[43],
            "flags": v[44],
            "min_abs_nonzero": v[45],
            "max_abs_scale": v[46],
        },
        "license_spdx": v[47].split(b"\x00", 1)[0].decode("ascii", errors="replace"),
        "quant_profile": v[48].split(b"\x00", 1)[0].decode("ascii", errors="replace"),
        "source_sha256": v[49],
        "payload_sha256": v[50],
        "reserved": v[51],
    }


def _check_license_guard_for_pack(arch: ArchSpec, allow_byom_noncommercial: bool) -> Tuple[str, bool]:
    """Fail-closed Commercial License Guard during packing (#1450 Commercial-First Future-Proofing).

    Tiers:
      - Unlimited commercial (`Apache-2.0` / `MIT`): `Q4_IMG_FLAG_COMMERCIAL_OK = 1`
      - Capped commercial (`FLUX-Kommunity-v1.0 (<5M ARR)`): commercial-eligible under $5M ARR
        without `--allow-byom-noncommercial`, `Q4_IMG_FLAG_COMMERCIAL_OK = 0` to keep cleanly
        distinguished from unlimited Apache-2.0/MIT
      - Non-commercial BYOM (`BYOM-RESEARCH-NC`): refused unless `--allow-byom-noncommercial`
        is passed, ALWAYS tagged `Q4_IMG_FLAG_COMMERCIAL_OK = 0`
    """
    if arch.arch_id in COMMERCIAL_CAPPED_ARCH_IDS or arch.license_spdx in COMMERCIAL_CAPPED_SPDX:
        return FLUX_KOMMUNITY_SPDX, False
    if not arch.commercial_ok or arch.arch_id in NONCOMMERCIAL_ARCH_IDS:
        if not allow_byom_noncommercial:
            raise LicenseGuardError(
                f"Commercial License Guard REFUSED to pack non-commercial BYOM arch "
                f"'{arch.cli_name}' ({NONCOMMERCIAL_BYOM_SPDX}) without explicit "
                f"--allow-byom-noncommercial flag!"
            )
        # ALWAYS enforce non-commercial SPDX and COMMERCIAL_OK=0
        return NONCOMMERCIAL_BYOM_SPDX, False
    if arch.license_spdx not in PERMISSIVE_COMMERCIAL_SPDX:
        raise LicenseGuardError(
            f"Unsupported commercial license_spdx={arch.license_spdx!r} for '{arch.cli_name}'"
        )
    return arch.license_spdx, True


def _check_license_guard_header(hdr: Dict[str, Any]) -> None:
    """Fail-closed Commercial License Guard during verification (catches forged flags)."""
    arch_id = int(hdr["arch_id"])
    lic = str(hdr["license_spdx"])
    comm_flag = bool(int(hdr["flags"]) & Q4_IMG_FLAG_COMMERCIAL_OK)
    if arch_id in COMMERCIAL_CAPPED_ARCH_IDS:
        if comm_flag:
            raise VerifyError(
                f"Commercial License Guard VIOLATION: capped-ARR arch_id={arch_id} "
                f"has forged unlimited Q4_IMG_FLAG_COMMERCIAL_OK=1!"
            )
        if lic not in COMMERCIAL_CAPPED_SPDX:
            raise VerifyError(
                f"Commercial License Guard VIOLATION: capped-ARR arch_id={arch_id} "
                f"must carry license_spdx='{FLUX_KOMMUNITY_SPDX}', got {lic!r}"
            )
    if arch_id in NONCOMMERCIAL_ARCH_IDS:
        if comm_flag:
            raise VerifyError(
                f"Commercial License Guard VIOLATION: non-commercial arch_id={arch_id} "
                f"has forged Q4_IMG_FLAG_COMMERCIAL_OK=1!"
            )
        if lic != NONCOMMERCIAL_BYOM_SPDX:
            raise VerifyError(
                f"Commercial License Guard VIOLATION: non-commercial arch_id={arch_id} "
                f"must carry license_spdx='{NONCOMMERCIAL_BYOM_SPDX}', got {lic!r}"
            )
    if comm_flag and lic not in PERMISSIVE_COMMERCIAL_SPDX:
        raise VerifyError(
            f"Commercial License Guard VIOLATION: Q4_IMG_FLAG_COMMERCIAL_OK=1 requires "
            f"Apache-2.0 or MIT license_spdx, got {lic!r}"
        )


# =============================================================================
# 8. Streaming `.q4img` Packer
# =============================================================================

def _write_page_aligned(f, blob: bytes) -> Tuple[int, int]:
    pos = f.tell()
    pad = (-pos) & (Q4_ALIGN_PAGE - 1)
    if pad:
        f.write(b"\x00" * pad)
    off = f.tell()
    f.write(blob)
    return off, len(blob)


def _stream_sha256_range(path: Path, start_off: int, end_off: int) -> bytes:
    """Compute FIPS 180-4 SHA-256 over `[start_off .. end_off)` in 4 MiB streaming chunks."""
    h = hashlib.sha256()
    remaining = max(0, end_off - start_off)
    with open(path, "rb") as f:
        f.seek(start_off)
        while remaining > 0:
            chunk = f.read(min(4 * 1024 * 1024, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.digest()


def _parse_tap_layers(raw: Optional[str], default: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    if not raw:
        return default
    parts = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not parts or len(parts) > 4 or any(x <= 0 for x in parts):
        raise ValueError(f"--tap-layers must specify 1..4 positive layer indices, got {raw!r}")
    padded = (parts + [0, 0, 0, 0])[:4]
    return (padded[0], padded[1], padded[2], padded[3])


def _cfg_int(cfg: Dict[str, Any], key: str, default: int) -> int:
    val = cfg.get(key)
    return default if val is None else int(val)


def _cfg_float(cfg: Dict[str, Any], key: str, default: float) -> float:
    val = cfg.get(key)
    return default if val is None else float(val)


def pack_q4img(
    *,
    arch_name: str,
    profile_name: str,
    src_path: Path,
    out_path: Path,
    allow_byom_noncommercial: bool = False,
    tap_layers: Optional[Sequence[int]] = None,
    keep_all_te_layers: bool = False,
    keep_vision: bool = False,
    vision_only: bool = False,
    merge_lora_path: Optional[Path] = None,
    lora_scale: float = 1.0,
    fp8_scale_group: int = 0,
    svd_dtype: str = "fp16",
    fwht64: bool = False,
    preview_proj_path: Optional[Path] = None,
    disable_preview_proj: bool = False,
    device_str: str = "auto",
    write_manifest: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Stream-pack a safetensors checkpoint into a spec-exact `Q4IM` `.q4img` container."""
    if arch_name not in ARCH_SPECS:
        raise ValueError(f"Unknown --arch {arch_name!r}; expected one of {sorted(ARCH_SPECS)}")
    if profile_name not in PROFILE_SPECS:
        raise ValueError(f"Unknown --profile {profile_name!r}; expected one of {sorted(PROFILE_SPECS)}")
    if fp8_scale_group not in (0, 64):
        raise ValueError(f"--fp8-scale-group must be 0 or 64, got {fp8_scale_group}")
    if svd_dtype not in ("fp16", "bf16"):
        raise ValueError(f"--svd-dtype must be 'fp16' or 'bf16', got {svd_dtype!r}")
    if vision_only and arch_name != "ming_bailing_te":
        raise ValueError(f"--vision-only is only supported for arch='ming_bailing_te', got {arch_name!r}")
    if vision_only:
        keep_vision = True
    svd_qtype = Q4_QT_BF16 if svd_dtype == "bf16" else Q4_QT_F16

    arch = ARCH_SPECS[arch_name]
    license_spdx, commercial_ok = _check_license_guard_for_pack(arch, allow_byom_noncommercial)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    t0 = time.perf_counter()
    src = StreamingSafetensorsSource(
        src_path,
        allow_ming_te_subdirs=(arch_name == "ming_bailing_te"),
        shard_key_filter=(_is_ming_vision_or_linear_proj_key if vision_only else None),
    )
    lora_src: Optional[LoraAdapterSource] = (
        LoraAdapterSource(merge_lora_path, lora_scale=lora_scale) if merge_lora_path is not None else None
    )
    try:
        src_sha256 = src.compute_source_sha256()
        lora_sha_hex: Optional[str] = None
        if lora_src is not None:
            lsha = lora_src.sha256()
            lora_sha_hex = lsha.hex()
            # Combine base + LoRA digest deterministically into source_sha256
            src_sha256 = hashlib.sha256(src_sha256 + b"+lora:" + lsha).digest()

        eff_taps = tuple(tap_layers) if tap_layers is not None else arch.default_tap_layers
        eff_taps4 = tuple((list(eff_taps) + [0, 0, 0, 0])[:4])

        plans, meta_notes = build_pack_plan(
            src,
            arch_name=arch_name,
            profile_name=profile_name,
            tap_layers=eff_taps4 if arch_name in ("qwen3_4b_te", "qwen3_vl_4b_te") else None,
            keep_all_te_layers=keep_all_te_layers,
            keep_vision=keep_vision,
            vision_only=vision_only,
            fp8_scale_group=fp8_scale_group,
            fwht64=fwht64,
        )
        if not plans:
            raise ValueError(f"No tensors planned for arch={arch_name} from {src_path}")

        tensor_table_off = Q4_IMG_HEADER_BYTES
        # Each SVDQuant tensor emits 3 descriptors: main W4_G64 + companion A[N,r] + companion B[r,K]
        tensor_count = sum(3 if (p.flags & Q4_IMG_TFLAG_HAS_SVD_LOWRANK) else 1 for p in plans)
        data_off = align_up(tensor_table_off + tensor_count * Q4_IMG_DESC_BYTES, Q4_ALIGN_PAGE)

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

        audit_acc = ScaleAuditAccumulator()
        desc_blobs: List[bytes] = []
        manifest_tensors: List[Dict[str, Any]] = []
        vae_bn_mean: Optional[np.ndarray] = None
        vae_bn_var: Optional[np.ndarray] = None
        q_cos_list: List[float] = []
        q_sqnr_list: List[float] = []
        counts_by_fmt: Dict[str, int] = {}
        bytes_by_fmt: Dict[str, int] = {}
        svd_tensor_count = 0

        def _load_with_optional_lora(sk: str) -> torch.Tensor:
            tw = src.get_tensor(sk)
            if lora_src is not None:
                tw, _ = lora_src.apply_if_present(sk, tw)
            return tw

        with open(tmp_path, "wb") as f:
            # Reserve header + tensor table region
            f.write(b"\x00" * data_off)

            # Optional HexAnima x0 -> RGB 128x12 FP32 preview projection
            preview_proj_off = 0
            preview_proj_bytes = 0
            embed_preview = (not disable_preview_proj) and (
                preview_proj_path is not None or arch.embed_preview_default
            )
            if embed_preview:
                proj_arr = load_preview_proj(preview_proj_path)
                preview_proj_off, preview_proj_bytes = _write_page_aligned(f, proj_arr.tobytes())
                assert preview_proj_bytes == PREVIEW_PROJ_BYTES

            # Stream every planned tensor one at a time
            for plan in plans:
                if plan.fuse_dim0:
                    parts = [_load_with_optional_lora(sk) for sk in plan.source_keys]
                    t = torch.cat(parts, dim=0)
                    del parts
                else:
                    t = _load_with_optional_lora(plan.source_keys[0])

                # Capture VAE BN FP32 stats for dedicated vae_bn_off section
                if arch_name in ("vae_flux2", "vae_qwen_wan") and plan.role_id == Q4_IMG_ROLE_VAE_BN_MEAN:
                    vae_bn_mean = t.detach().float().cpu().contiguous().numpy()
                elif arch_name in ("vae_flux2", "vae_qwen_wan") and plan.role_id == Q4_IMG_ROLE_VAE_BN_VAR:
                    vae_bn_var = t.detach().float().cpu().contiguous().numpy()

                cos_sim = 1.0
                sqnr_db = 100.0
                svd_companions: Optional[Tuple[bytes, bytes, int]] = None

                if plan.flags & Q4_IMG_TFLAG_HAS_SVD_LOWRANK:
                    w_dev = t.to(device=device, dtype=torch.float32)
                    q_w4, s_u16, a_bytes, b_bytes, eff_r, cos_sim, sqnr_db = quantize_w4_svdquant_a16(
                        w_dev,
                        rank=plan.svd_rank,
                        svd_qtype=svd_qtype,
                        exp_bias=plan.scale_exp_bias,
                    )
                    del w_dev
                    sa = audit_fp16_scales(
                        s_u16,
                        label=plan.logical_name,
                        fail_closed=True,
                        exp_bias=plan.scale_exp_bias,
                    )
                    audit_acc.update(sa)
                    payload = pack_tile32(Q4_QT_HVX_W4_G64, q_w4, s_u16)
                    base_po = q4_tile32_plane_off(Q4_QT_HVX_W4_G64, int(plan.shape[1]))
                    plane_off = (base_po[0], base_po[1], base_po[2], eff_r)
                    svd_companions = (a_bytes, b_bytes, eff_r)
                    q_cos_list.append(cos_sim)
                    q_sqnr_list.append(sqnr_db)
                    svd_tensor_count += 1
                    del q_w4, s_u16
                elif plan.qtype == Q4_IMG_QT_FP8_E4M3:
                    w_dev = t.to(device=device, dtype=torch.float32)
                    payload, plane_off, cos_sim, sqnr_db = quantize_pack_fp8_e4m3(
                        w_dev, scale_group=plan.fp8_scale_group
                    )
                    del w_dev
                    q_cos_list.append(cos_sim)
                    q_sqnr_list.append(sqnr_db)
                elif plan.qtype == Q4_QT_HVX_Q8_G64 and plan.layout_mode == Q4_LAYOUT_ROW_MAJOR:
                    payload, plane_off, cos_sim, sqnr_db = quantize_pack_q8_row(
                        t, use_fwht=(plan.fwht_block_size == 64), device=device
                    )
                    q_cos_list.append(cos_sim)
                    q_sqnr_list.append(sqnr_db)
                elif plan.layout_mode == Q4_LAYOUT_HVX_TILE32:
                    w_dev = t.to(device=device, dtype=torch.float32)
                    q_arr, s_u16, cos_sim, sqnr_db = quantize_tile32_tensor(
                        w_dev,
                        plan.quant_fmt_label,
                        exp_bias=plan.scale_exp_bias,
                    )
                    del w_dev
                    sa = audit_fp16_scales(
                        s_u16,
                        label=plan.logical_name,
                        fail_closed=True,
                        exp_bias=plan.scale_exp_bias,
                    )
                    audit_acc.update(sa)
                    payload = pack_tile32(plan.qtype, q_arr, s_u16)
                    plane_off = q4_tile32_plane_off(plan.qtype, int(plan.shape[1]))
                    q_cos_list.append(cos_sim)
                    q_sqnr_list.append(sqnr_db)
                    del q_arr, s_u16
                elif plan.qtype == Q4_QT_F32:
                    payload = tensor_to_f32_bytes(t)
                    plane_off = (0, 0, 0, 0)
                else:
                    payload = tensor_to_bf16_bytes(t)
                    plane_off = (0, 0, 0, 0)

                del t
                file_off, byte_size = _write_page_aligned(f, payload)
                del payload

                # Support 5D WanVAE Conv3d weights [C_out, C_in, K_t, K_h, K_w] by folding (C_in * K_t)
                if len(plan.shape) == 5:
                    dims4 = (int(plan.shape[0]), int(plan.shape[1]) * int(plan.shape[2]), int(plan.shape[3]), int(plan.shape[4]))
                elif len(plan.shape) <= 4:
                    dims4 = tuple(int(plan.shape[i]) if i < len(plan.shape) else 0 for i in range(4))
                else:
                    raise ValueError(f"Tensor {plan.logical_name} has >5 dims: {plan.shape}")

                main_desc_idx = len(desc_blobs)
                desc_blobs.append(pack_img_tensor_desc(
                    role_id=plan.role_id,
                    block_id=plan.block_id,
                    qtype=plan.qtype,
                    layout_mode=plan.layout_mode,
                    swizzle_id=plan.swizzle_id,
                    scale_exp_bias=plan.scale_exp_bias,
                    flags=plan.flags,
                    dims=dims4,
                    file_offset=file_off,
                    byte_size=byte_size,
                    fwht_block_size=plan.fwht_block_size,
                    fwht_seed=plan.fwht_seed,
                    plane_off=plane_off,
                ))

                counts_by_fmt[plan.quant_fmt_label] = counts_by_fmt.get(plan.quant_fmt_label, 0) + 1
                bytes_by_fmt[plan.quant_fmt_label] = bytes_by_fmt.get(plan.quant_fmt_label, 0) + byte_size
                manifest_tensors.append({
                    "index": main_desc_idx,
                    "name": plan.logical_name,
                    "source_keys": list(plan.source_keys),
                    "role_id": plan.role_id,
                    "block_id": plan.block_id,
                    "qtype": plan.qtype,
                    "qtype_name": qtype_name(plan.qtype),
                    "format": plan.quant_fmt_label,
                    "reason": plan.reason,
                    "dims": list(dims4),
                    "orig_shape": list(plan.shape),
                    "file_offset": file_off,
                    "byte_size": byte_size,
                    "flags": plan.flags,
                    "fwht_block_size": plan.fwht_block_size,
                    "plane_off": list(plane_off),
                    "cos": round(cos_sim, 6),
                    "sqnr_db": round(sqnr_db, 2),
                })

                # Emit companion SVDQuant A[N, r] and B[r, K] descriptors immediately after main W4_G64
                if svd_companions is not None:
                    a_bytes, b_bytes, eff_r = svd_companions
                    n_rows, k_cols = int(plan.shape[0]), int(plan.shape[1])
                    a_off, a_sz = _write_page_aligned(f, a_bytes)
                    b_off, b_sz = _write_page_aligned(f, b_bytes)
                    a_idx = len(desc_blobs)
                    desc_blobs.append(pack_img_tensor_desc(
                        role_id=plan.role_id,
                        block_id=plan.block_id,
                        qtype=svd_qtype,
                        layout_mode=Q4_LAYOUT_ROW_MAJOR,
                        swizzle_id=Q4_SWZ_NONE,
                        scale_exp_bias=0,
                        flags=Q4_IMG_TFLAG_SVD_FACTOR_A,
                        dims=(n_rows, eff_r, 0, 0),
                        file_offset=a_off,
                        byte_size=a_sz,
                        fwht_block_size=0,
                        fwht_seed=0,
                        plane_off=(0, 0, 0, 0),
                    ))
                    b_idx = len(desc_blobs)
                    desc_blobs.append(pack_img_tensor_desc(
                        role_id=plan.role_id,
                        block_id=plan.block_id,
                        qtype=svd_qtype,
                        layout_mode=Q4_LAYOUT_ROW_MAJOR,
                        swizzle_id=Q4_SWZ_NONE,
                        scale_exp_bias=0,
                        flags=Q4_IMG_TFLAG_SVD_FACTOR_B,
                        dims=(eff_r, k_cols, 0, 0),
                        file_offset=b_off,
                        byte_size=b_sz,
                        fwht_block_size=0,
                        fwht_seed=0,
                        plane_off=(0, 0, 0, 0),
                    ))
                    bytes_by_fmt[plan.quant_fmt_label] += (a_sz + b_sz)
                    manifest_tensors.append({
                        "index": a_idx,
                        "name": f"{plan.logical_name}.svd_a",
                        "source_keys": [],
                        "role_id": plan.role_id,
                        "block_id": plan.block_id,
                        "qtype": svd_qtype,
                        "qtype_name": qtype_name(svd_qtype),
                        "format": "SVD_A",
                        "reason": "svd_lowrank_a",
                        "dims": [n_rows, eff_r, 0, 0],
                        "file_offset": a_off,
                        "byte_size": a_sz,
                        "flags": Q4_IMG_TFLAG_SVD_FACTOR_A,
                    })
                    manifest_tensors.append({
                        "index": b_idx,
                        "name": f"{plan.logical_name}.svd_b",
                        "source_keys": [],
                        "role_id": plan.role_id,
                        "block_id": plan.block_id,
                        "qtype": svd_qtype,
                        "qtype_name": qtype_name(svd_qtype),
                        "format": "SVD_B",
                        "reason": "svd_lowrank_b",
                        "dims": [eff_r, k_cols, 0, 0],
                        "file_offset": b_off,
                        "byte_size": b_sz,
                        "flags": Q4_IMG_TFLAG_SVD_FACTOR_B,
                    })

            assert len(desc_blobs) == tensor_count, f"desc count mismatch: {len(desc_blobs)} != {tensor_count}"
            if lora_src is not None and len(lora_src.merged_targets) == 0:
                raise ValueError(
                    f"--merge-lora {merge_lora_path} matched 0 weights in {src_path} (fail-closed guard!)"
                )

            # Optional contiguous VAE FP32 BN stats block at vae_bn_off
            vae_bn_off = 0
            vae_bn_channels = 0
            if vae_bn_mean is not None and vae_bn_var is not None:
                if vae_bn_mean.shape != vae_bn_var.shape or vae_bn_mean.ndim != 1:
                    raise ValueError(
                        f"VAE BN stats must be matching 1D vectors, got {vae_bn_mean.shape} vs {vae_bn_var.shape}"
                    )
                if not (np.all(np.isfinite(vae_bn_mean)) and np.all(np.isfinite(vae_bn_var))):
                    raise ValueError("VAE BN stats contain NaN/Inf")
                if bool(np.any(vae_bn_var < 0.0)):
                    raise ValueError("VAE BN running_var contains negative entries")
                vae_bn_channels = int(vae_bn_mean.shape[0])
                bn_blob = np.ascontiguousarray(vae_bn_mean, dtype=np.float32).tobytes() + \
                    np.ascontiguousarray(vae_bn_var, dtype=np.float32).tobytes()
                vae_bn_off, _ = _write_page_aligned(f, bn_blob)

            # Finalize file to 4096 B page boundary
            end_pos = f.tell()
            end_pad = (-end_pos) & (Q4_ALIGN_PAGE - 1)
            if end_pad:
                f.write(b"\x00" * end_pad)
            total_file_bytes = f.tell()

            # Write descriptor table at offset 4096
            f.seek(tensor_table_off)
            for db in desc_blobs:
                f.write(db)
            f.flush()

        # Stream FIPS 180-4 payload_sha256 over [tensor_table_off .. total_file_bytes)
        payload_sha256 = _stream_sha256_range(tmp_path, tensor_table_off, total_file_bytes)

        # Build header flags
        hdr_flags = 0
        if commercial_ok:
            hdr_flags |= Q4_IMG_FLAG_COMMERCIAL_OK
        if arch.is_distilled:
            hdr_flags |= Q4_IMG_FLAG_IS_DISTILLED
        if preview_proj_off > 0 and preview_proj_bytes == PREVIEW_PROJ_BYTES:
            hdr_flags |= Q4_IMG_FLAG_HAS_PREVIEW_PROJ
        if vae_bn_off > 0 and vae_bn_channels > 0:
            hdr_flags |= Q4_IMG_FLAG_HAS_VAE_BN
        if arch.fp32_adaln:
            hdr_flags |= Q4_IMG_FLAG_FP32_ADALN

        # Resolve effective layer counts (respect detected mock/pruned counts when present)
        n_dbl = meta_notes["detected_double_layers"] or arch.n_double_layers
        n_sgl = meta_notes["detected_single_layers"] or arch.n_single_layers
        n_ref = meta_notes["detected_refiner_layers"] or arch.n_refiner_layers
        if arch_name in ("vae_flux2", "vae_qwen_wan"):
            qprof_str = f"{arch.profile_prefix}-bf16-fp32-v1" if arch_name == "vae_qwen_wan" else f"{arch.profile_prefix}-bf16-fp32bn-v1"
        else:
            prof_pfx = f"{arch.profile_prefix}-vit" if vision_only else arch.profile_prefix
            qprof_str = f"{prof_pfx}-{PROFILE_SPECS[profile_name]['tag_suffix']}"
            if fwht64 and "fwht64" not in qprof_str:
                qprof_str = f"{qprof_str}-fwht64"

        eff_n_heads = _cfg_int(
            src.config, "num_attention_heads", _cfg_int(src.config, "n_heads", arch.n_heads)
        )
        eff_n_kv_heads = _cfg_int(
            src.config, "num_key_value_heads", _cfg_int(src.config, "n_kv_heads", arch.n_kv_heads)
        )
        eff_head_dim = _cfg_int(
            src.config, "head_dim", _cfg_int(src.config, "attention_head_dim", arch.head_dim)
        )
        eff_hidden = _cfg_int(
            src.config,
            "hidden_size",
            _cfg_int(
                src.config,
                "dim",
                (eff_n_heads * eff_head_dim)
                if ("attention_head_dim" in src.config and "num_attention_heads" in src.config)
                else arch.hidden_size,
            ),
        )
        if arch_name == "ming_bailing_te":
            eff_mlp_dim = _cfg_int(
                src.config, "moe_intermediate_size", _cfg_int(src.config, "intermediate_size", arch.mlp_dim)
            )
        elif src.config.get("intermediate_size") is not None:
            eff_mlp_dim = int(src.config["intermediate_size"])
        elif src.config.get("mlp_ratio") is not None:
            eff_mlp_dim = int(round(eff_hidden * float(src.config["mlp_ratio"])))
        else:
            eff_mlp_dim = arch.mlp_dim

        # For VAEs, Diffusers config.json sets "in_channels": 3 (RGB encoder input), whereas
        # q4_img_header_t.in_channels stores latent channel count (128 for patchified Flux2 VAE, 16 for WanVAE).
        # For Ming-Image-0.2-Design & Design-Layer, src_img/q4_img_dit_ming.c strictly requires raw latent
        # in_channels == 16 (matching shipped ming_image_02_dit_fp8.q4img).
        # For Z-Image, config.json sets "in_channels": 16 + "all_patch_size": [2] => 64 patchified channels.
        if arch.component_kind == Q4_IMG_COMP_VAE:
            lat_ch = src.config.get("latent_channels")
            psize = src.config.get("patch_size")
            if lat_ch is not None and isinstance(psize, (list, tuple)) and len(psize) == 2:
                eff_in_channels = int(lat_ch) * int(psize[0]) * int(psize[1])
            elif src.config.get("z_dim") is not None:
                eff_in_channels = int(src.config["z_dim"])
            else:
                eff_in_channels = arch.in_channels
        elif arch_name == "ming_image_02":
            eff_in_channels = _cfg_int(src.config, "in_channels", 16)
        else:
            raw_in_ch = src.config.get("in_channels")
            aps = src.config.get("all_patch_size")
            if raw_in_ch is not None and isinstance(aps, (list, tuple)) and len(aps) >= 1 and int(aps[0]) > 1:
                p0 = int(aps[0])
                eff_in_channels = int(raw_in_ch) * p0 * p0
            else:
                eff_in_channels = _cfg_int(src.config, "in_channels", arch.in_channels)

        eff_txt_dim = _cfg_int(
            src.config,
            "joint_attention_dim",
            _cfg_int(
                src.config,
                "context_in_dim",
                _cfg_int(src.config, "cap_feat_dim", arch.txt_dim),
            ),
        )
        eff_norm_eps = _cfg_float(
            src.config,
            "rms_norm_eps",
            _cfg_float(src.config, "norm_eps", _cfg_float(src.config, "eps", arch.norm_eps)),
        )

        hdr_bytes = pack_img_header(
            arch_id=arch.arch_id,
            component_kind=arch.component_kind,
            flags=hdr_flags,
            hidden_size=eff_hidden,
            mlp_dim=eff_mlp_dim,
            n_double_layers=n_dbl,
            n_single_layers=n_sgl,
            n_refiner_layers=n_ref,
            n_heads=eff_n_heads,
            n_kv_heads=eff_n_kv_heads,
            head_dim=eff_head_dim,
            in_channels=eff_in_channels,
            txt_dim=eff_txt_dim,
            n_rope_axes=arch.n_rope_axes,
            rope_axes_dims=arch.rope_axes_dims,
            rope_theta=_cfg_float(src.config, "rope_theta", arch.rope_theta),
            norm_eps=eff_norm_eps,
            default_steps=arch.default_steps,
            default_cfg=arch.default_cfg,
            flow_base_shift=arch.flow_base_shift,
            te_tap_layers=eff_taps4,
            tensor_table_off=tensor_table_off,
            tensor_count=tensor_count,
            data_off=data_off,
            total_file_bytes=total_file_bytes,
            preview_proj_off=preview_proj_off,
            preview_proj_bytes=preview_proj_bytes,
            vae_bn_channels=vae_bn_channels,
            vae_bn_off=vae_bn_off,
            scale_audit_tuple=audit_acc.pack_tuple(),
            license_spdx=license_spdx,
            quant_profile=qprof_str,
            source_sha256=src_sha256,
            payload_sha256=payload_sha256,
        )

        # Write final 4096 B header at offset 0 and atomically rename into place
        with open(tmp_path, "r+b") as f:
            f.seek(0)
            f.write(hdr_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)

        file_sha256 = _stream_sha256_range(out_path, 0, total_file_bytes).hex()
        elapsed = round(time.perf_counter() - t0, 3)

        commercial_tier = (
            "unlimited"
            if commercial_ok
            else ("capped_5m_arr" if arch.arch_id in COMMERCIAL_CAPPED_ARCH_IDS else "byom_noncommercial")
        )
        summary: Dict[str, Any] = {
            "schema": "harmony_q4img_manifest_v1",
            "format": "Q4IM_v1",
            "arch": arch_name,
            "arch_id": arch.arch_id,
            "component_kind": arch.component_kind,
            "profile": profile_name,
            "quant_profile": qprof_str,
            "license": license_spdx,
            "license_spdx": license_spdx,
            "commercial_ok": commercial_ok,
            "commercial_tier": commercial_tier,
            "flags": hdr_flags,
            "n_double_layers": n_dbl,
            "n_single_layers": n_sgl,
            "n_refiner_layers": n_ref,
            "te_tap_layers": list(eff_taps4),
            "tensor_count": tensor_count,
            "fused_qkv_count": meta_notes["fused_qkv_count"],
            "svd_tensor_count": svd_tensor_count,
            "lora_merged_layers": len(lora_src.merged_targets) if lora_src is not None else 0,
            "lora_sha256": lora_sha_hex,
            "dropped_count": len(meta_notes["dropped_keys"]),
            "ingested_subdirs": list(src.ingested_subdirs),
            "total_file_bytes": total_file_bytes,
            "preview_proj_off": preview_proj_off,
            "preview_proj_bytes": preview_proj_bytes,
            "vae_bn_off": vae_bn_off,
            "vae_bn_channels": vae_bn_channels,
            "vae_bn_eps": _cfg_float(src.config, "batch_norm_eps", 1e-4) if vae_bn_channels > 0 else None,
            "source_sha256": src_sha256.hex(),
            "payload_sha256": payload_sha256.hex(),
            "file_sha256": file_sha256,
            "scale_audit": audit_acc.to_dict(),
            "counts_by_fmt": dict(sorted(counts_by_fmt.items())),
            "bytes_by_fmt": dict(sorted(bytes_by_fmt.items())),
            "quant_weight_cos_min": round(min(q_cos_list), 6) if q_cos_list else 1.0,
            "quant_weight_cos_mean": round(float(np.mean(q_cos_list)), 6) if q_cos_list else 1.0,
            "quant_weight_sqnr_min_db": round(min(q_sqnr_list), 2) if q_sqnr_list else 100.0,
            "quant_weight_sqnr_mean_db": round(float(np.mean(q_sqnr_list)), 2) if q_sqnr_list else 100.0,
            "has_cap_pad_token": any(
                t["block_id"] == -1 and t["role_id"] == Q4_IMG_ROLE_UNKNOWN and t["name"].endswith("cap_pad_token")
                for t in manifest_tensors
            ),
            "has_x_pad_token": any(
                t["block_id"] == -1 and t["role_id"] == Q4_IMG_ROLE_UNKNOWN and t["name"].endswith("x_pad_token")
                for t in manifest_tensors
            ),
            "vision_tensor_count": sum(1 for t in manifest_tensors if t["role_id"] == Q4_IMG_ROLE_TE_VISION),
            "elapsed_s": elapsed,
            "tensors": manifest_tensors,
        }

        if write_manifest:
            man_path = Path(str(out_path) + ".json")
            man_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        if verbose:
            print(
                f"[pack_q4img] OK arch={arch_name} profile={profile_name} "
                f"license={license_spdx} commercial_ok={commercial_ok} "
                f"tensors={tensor_count} bytes={total_file_bytes:,} "
                f"cos_min={summary['quant_weight_cos_min']:.6f} "
                f"sqnr_min={summary['quant_weight_sqnr_min_db']:.2f}dB "
                f"payload_sha256={summary['payload_sha256'][:16]}... "
                f"({elapsed:.2f}s)"
            )
        return summary
    finally:
        if lora_src is not None:
            lora_src.close()
        src.close()
        gc.collect()


def merge_vision_into_te_q4img(
    *,
    base_te_path: Path,
    vision_path: Path,
    out_path: Path,
    write_manifest: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Splice verified Stage-1 `Q4_IMG_ROLE_TE_VISION (77)` tensors into an existing
    `Q4_IMG_ARCH_MING_BAILING_TE (12)` `.q4img` pack in canonical sorted descriptor order.

    Preserves indices `[0..15]` and all O_DIRECT per-layer slabs untouched (`role=77` sorts
    strictly after `role=76` within every block), recomputes TILE32 `scale_audit` & FIPS 180-4
    `payload_sha256`, and produces a drop-in `--te` pack for `src_img/q4_img_runtime.c`.
    """
    t0 = time.perf_counter()
    base_p = Path(base_te_path)
    vis_p = Path(vision_path)
    out_p = Path(out_path)
    if not base_p.is_file():
        raise FileNotFoundError(f"Base TE .q4img not found: {base_p}")
    if not vis_p.is_file():
        raise FileNotFoundError(f"Vision .q4img not found: {vis_p}")

    with open(base_p, "rb") as fb:
        hdr_b = unpack_img_header(fb.read(Q4_IMG_HEADER_BYTES))
        _check_license_guard_header(hdr_b)
        if int(hdr_b["arch_id"]) != Q4_IMG_ARCH_MING_BAILING_TE:
            raise ValueError(f"Base TE must have arch_id={Q4_IMG_ARCH_MING_BAILING_TE}, got {hdr_b['arch_id']}")
        fb.seek(int(hdr_b["tensor_table_off"]))
        descs_b = [unpack_img_tensor_desc(fb.read(Q4_IMG_DESC_BYTES)) for _ in range(int(hdr_b["tensor_count"]))]

    if any(int(d["role_id"]) == Q4_IMG_ROLE_TE_VISION for d in descs_b):
        raise ValueError(f"Base TE {base_p} already contains Q4_IMG_ROLE_TE_VISION tensors")

    with open(vis_p, "rb") as fv:
        hdr_v = unpack_img_header(fv.read(Q4_IMG_HEADER_BYTES))
        _check_license_guard_header(hdr_v)
        if int(hdr_v["arch_id"]) != Q4_IMG_ARCH_MING_BAILING_TE:
            raise ValueError(f"Vision pack must have arch_id={Q4_IMG_ARCH_MING_BAILING_TE}, got {hdr_v['arch_id']}")
        fv.seek(int(hdr_v["tensor_table_off"]))
        descs_v = [unpack_img_tensor_desc(fv.read(Q4_IMG_DESC_BYTES)) for _ in range(int(hdr_v["tensor_count"]))]

    vis_only_descs = [(idx, d) for idx, d in enumerate(descs_v) if int(d["role_id"]) == Q4_IMG_ROLE_TE_VISION]
    if not vis_only_descs:
        raise ValueError(f"Vision pack {vis_p} contains 0 Q4_IMG_ROLE_TE_VISION (77) tensors")

    # Build canonical merged descriptor list: globals (block_id < 0) first, then (block_id, role_id, src_ord)
    merged_items: List[Tuple[int, int, int, int, int, Dict[str, Any]]] = []
    for i, d in enumerate(descs_b):
        bid = int(d["block_id"])
        rid = int(d["role_id"])
        merged_items.append((0 if bid < 0 else 1, bid, rid, 0, i, d))
    for i, d in vis_only_descs:
        bid = int(d["block_id"])
        rid = int(d["role_id"])
        merged_items.append((0 if bid < 0 else 1, bid, rid, 1, i, d))
    merged_items.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4]))

    tensor_table_off = Q4_IMG_HEADER_BYTES
    tensor_count = len(merged_items)
    data_off = align_up(tensor_table_off + tensor_count * Q4_IMG_DESC_BYTES, Q4_ALIGN_PAGE)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    audit_acc = ScaleAuditAccumulator()
    desc_blobs: List[bytes] = []

    with open(base_p, "rb") as fb, open(vis_p, "rb") as fv, open(tmp_p, "wb") as fout:
        fout.write(b"\x00" * data_off)
        for _, _, _, src_tag, _, d in merged_items:
            src_f = fb if src_tag == 0 else fv
            src_f.seek(int(d["file_offset"]))
            bsz = int(d["byte_size"])
            # Stream-copy in 4 MiB chunks for large O_DIRECT tables (e.g. 644 MB embed_tokens)
            pos = fout.tell()
            pad = (-pos) & (Q4_ALIGN_PAGE - 1)
            if pad:
                fout.write(b"\x00" * pad)
            new_off = fout.tell()
            if int(d["layout_mode"]) == Q4_LAYOUT_HVX_TILE32:
                blob = src_f.read(bsz)
                if len(blob) != bsz:
                    raise VerifyError(f"Truncated read from source container ({len(blob)} != {bsz})")
                fout.write(blob)
                s_u16 = extract_tile32_scales_u16(int(d["qtype"]), blob, int(d["dims"][0]), int(d["dims"][1]))
                sa = audit_fp16_scales(
                    s_u16,
                    label=f"merge_role{d['role_id']}_blk{d['block_id']}",
                    fail_closed=True,
                    exp_bias=int(d["scale_exp_bias"]),
                )
                audit_acc.update(sa)
            else:
                rem = bsz
                while rem > 0:
                    chunk = src_f.read(min(4 * 1024 * 1024, rem))
                    if not chunk:
                        raise VerifyError("Unexpected EOF during stream copy")
                    fout.write(chunk)
                    rem -= len(chunk)

            desc_blobs.append(pack_img_tensor_desc(
                role_id=int(d["role_id"]),
                block_id=int(d["block_id"]),
                qtype=int(d["qtype"]),
                layout_mode=int(d["layout_mode"]),
                swizzle_id=int(d["swizzle_id"]),
                scale_exp_bias=int(d["scale_exp_bias"]),
                flags=int(d["flags"]),
                dims=d["dims"],
                file_offset=new_off,
                byte_size=bsz,
                fwht_block_size=int(d["fwht_block_size"]),
                fwht_seed=int(d["fwht_seed"]),
                plane_off=d["plane_off"],
            ))

        end_pos = fout.tell()
        end_pad = (-end_pos) & (Q4_ALIGN_PAGE - 1)
        if end_pad:
            fout.write(b"\x00" * end_pad)
        total_file_bytes = fout.tell()

        fout.seek(tensor_table_off)
        for db in desc_blobs:
            fout.write(db)
        fout.flush()

    payload_sha256 = _stream_sha256_range(tmp_p, tensor_table_off, total_file_bytes)
    src_sha256 = hashlib.sha256(hdr_b["source_sha256"] + b"+vit:" + hdr_v["source_sha256"]).digest()
    base_qprof = str(hdr_b["quant_profile"])
    qprof_str = base_qprof if "-vit" in base_qprof else f"{base_qprof}-vit"

    hdr_flags_merged = int(hdr_b["flags"]) & ~(Q4_IMG_FLAG_HAS_PREVIEW_PROJ | Q4_IMG_FLAG_HAS_VAE_BN)
    hdr_bytes = pack_img_header(
        arch_id=int(hdr_b["arch_id"]),
        component_kind=int(hdr_b["component_kind"]),
        flags=hdr_flags_merged,
        hidden_size=int(hdr_b["hidden_size"]),
        mlp_dim=int(hdr_b["mlp_dim"]),
        n_double_layers=int(hdr_b["n_double_layers"]),
        n_single_layers=int(hdr_b["n_single_layers"]),
        n_refiner_layers=int(hdr_b["n_refiner_layers"]),
        n_heads=int(hdr_b["n_heads"]),
        n_kv_heads=int(hdr_b["n_kv_heads"]),
        head_dim=int(hdr_b["head_dim"]),
        in_channels=int(hdr_b["in_channels"]),
        txt_dim=int(hdr_b["txt_dim"]),
        n_rope_axes=int(hdr_b["n_rope_axes"]),
        rope_axes_dims=hdr_b["rope_axes_dims"],
        rope_theta=float(hdr_b["rope_theta"]),
        norm_eps=float(hdr_b["norm_eps"]),
        default_steps=int(hdr_b["default_steps"]),
        default_cfg=float(hdr_b["default_cfg"]),
        flow_base_shift=float(hdr_b["flow_base_shift"]),
        te_tap_layers=hdr_b["te_tap_layers"],
        tensor_table_off=tensor_table_off,
        tensor_count=tensor_count,
        data_off=data_off,
        total_file_bytes=total_file_bytes,
        preview_proj_off=0,
        preview_proj_bytes=0,
        vae_bn_channels=0,
        vae_bn_off=0,
        scale_audit_tuple=audit_acc.pack_tuple(),
        license_spdx=str(hdr_b["license_spdx"]),
        quant_profile=qprof_str,
        source_sha256=src_sha256,
        payload_sha256=payload_sha256,
    )
    with open(tmp_p, "r+b") as f:
        f.seek(0)
        f.write(hdr_bytes)
        f.flush()
    os.replace(tmp_p, out_p)

    file_sha256 = _stream_sha256_range(out_p, 0, total_file_bytes).hex()
    elapsed = round(time.perf_counter() - t0, 3)
    summary: Dict[str, Any] = {
        "schema_version": 1,
        "arch": "ming_bailing_te",
        "arch_id": int(hdr_b["arch_id"]),
        "license": str(hdr_b["license_spdx"]),
        "commercial_ok": bool(int(hdr_b["flags"]) & Q4_IMG_FLAG_COMMERCIAL_OK),
        "quant_profile": qprof_str,
        "base_tensor_count": len(descs_b),
        "vision_tensor_count": len(vis_only_descs),
        "tensor_count": tensor_count,
        "total_file_bytes": total_file_bytes,
        "payload_sha256": payload_sha256.hex(),
        "file_sha256": file_sha256,
        "scale_audit": audit_acc.to_dict(),
        "elapsed_s": elapsed,
    }
    if write_manifest:
        man_path = Path(str(out_p) + ".json")
        man_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    if verbose:
        print(
            f"[merge_vision_te] OK tensors={tensor_count} (base={len(descs_b)} + vit={len(vis_only_descs)}) "
            f"bytes={total_file_bytes:,} payload_sha256={summary['payload_sha256'][:16]}... ({elapsed:.2f}s)"
        )
    return summary


# =============================================================================
# 9. Built-In `--verify` Round-Trip Validator (Header, SHA-256, License, Dequant)
# =============================================================================

def verify_q4img(
    q4img_path: Path,
    *,
    ref_weights: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
    ref_src_path: Optional[Path] = None,
    ref_lora_path: Optional[Path] = None,
    ref_lora_scale: float = 1.0,
    check_dequant: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Validate a `.q4img` binary container fail-closed.

    Checks:
      1. Magic `"Q4IM"`, version `1`, `header_bytes == 4096`, `total_file_bytes == file size`.
      2. `4096 B` alignment on `tensor_table_off`, `data_off`, `preview_proj_off`, `vae_bn_off`,
         and every tensor `file_offset`, with zero overlapping byte ranges.
      3. Commercial License Guard consistency (`license_spdx` vs `COMMERCIAL_OK` vs `arch_id`).
      4. FIPS 180-4 `payload_sha256` exact match over `[tensor_table_off .. total_file_bytes)`.
      5. Header `q4_scale_audit_t` hygiene (`nan=0, inf=0, subnormal=0, overflow=0`).
      6. Auxiliary blobs (`preview_proj` 128x12 FP32 finite; `vae_bn` FP32 finite & var >= 0).
      7. Per-tensor TILE32 size, `plane_off`, scale audit, and full dequant finiteness
         (plus optional cosine/SQNR check against `ref_weights[(role_id, block_id)]`).
    """
    p = Path(q4img_path)
    if not p.is_file():
        raise VerifyError(f"File not found: {p}")
    actual_size = p.stat().st_size
    if actual_size < Q4_IMG_HEADER_BYTES:
        raise VerifyError(f"File too small ({actual_size} B < {Q4_IMG_HEADER_BYTES} B)")

    with open(p, "rb") as f:
        hdr_raw = f.read(Q4_IMG_HEADER_BYTES)
    hdr = unpack_img_header(hdr_raw)

    if hdr["magic"] != Q4_MAGIC_IMG:
        raise VerifyError(f"Bad magic: 0x{hdr['magic']:08X} != 0x{Q4_MAGIC_IMG:08X}")
    if hdr["version"] != Q4_IMG_FMT_VERSION:
        raise VerifyError(f"Unsupported version: {hdr['version']}")
    if hdr["header_bytes"] != Q4_IMG_HEADER_BYTES:
        raise VerifyError(f"Bad header_bytes: {hdr['header_bytes']}")
    if hdr["total_file_bytes"] != actual_size:
        raise VerifyError(f"total_file_bytes mismatch: header={hdr['total_file_bytes']} actual={actual_size}")
    if hdr["tensor_table_off"] != Q4_IMG_HEADER_BYTES:
        raise VerifyError(f"tensor_table_off must be {Q4_IMG_HEADER_BYTES}, got {hdr['tensor_table_off']}")
    tcount = int(hdr["tensor_count"])
    min_data_off = align_up(hdr["tensor_table_off"] + tcount * Q4_IMG_DESC_BYTES, Q4_ALIGN_PAGE)
    if hdr["data_off"] < min_data_off or (hdr["data_off"] % Q4_ALIGN_PAGE) != 0:
        raise VerifyError(f"Bad data_off={hdr['data_off']} (min_aligned={min_data_off})")

    # Commercial License Guard check (rejects forged COMMERCIAL_OK flags!)
    _check_license_guard_header(hdr)

    # FIPS 180-4 payload SHA-256 verification
    calc_sha = _stream_sha256_range(p, int(hdr["tensor_table_off"]), actual_size)
    if calc_sha != hdr["payload_sha256"]:
        raise VerifyError(
            f"payload_sha256 MISMATCH (corrupt container!): "
            f"expected={hdr['payload_sha256'].hex()} actual={calc_sha.hex()}"
        )

    # Header scale audit hygiene
    sa_hdr = hdr["scale_audit"]
    if sa_hdr["nan_count"] != 0 or sa_hdr["inf_count"] != 0 or sa_hdr["subnormal_count"] != 0:
        raise VerifyError(f"Header scale_audit failed hygiene: {sa_hdr}")

    # Read descriptors & verify payloads
    used_ranges: List[Tuple[int, int, str]] = []
    recomputed_audit = ScaleAuditAccumulator()
    ref_cos_vals: List[float] = []
    ref_sqnr_vals: List[float] = []
    quant_tensor_count = 0
    tile32_tensor_count = 0

    # Optional reference source loading via sibling manifest when --verify-ref is passed
    ref_src: Optional[StreamingSafetensorsSource] = None
    ref_lora: Optional[LoraAdapterSource] = None
    manifest_by_idx: Dict[int, Dict[str, Any]] = {}
    if ref_src_path is not None:
        is_vit_only_hdr = (
            int(hdr["arch_id"]) == Q4_IMG_ARCH_MING_BAILING_TE
            and "-vit-" in str(hdr.get("quant_profile", ""))
        )
        ref_src = StreamingSafetensorsSource(
            ref_src_path,
            allow_ming_te_subdirs=(int(hdr["arch_id"]) == Q4_IMG_ARCH_MING_BAILING_TE),
            shard_key_filter=(_is_ming_vision_or_linear_proj_key if is_vit_only_hdr else None),
        )
        if ref_lora_path is not None:
            ref_lora = LoraAdapterSource(ref_lora_path, lora_scale=ref_lora_scale)
        man_path = Path(str(p) + ".json")
        if man_path.is_file():
            man_data = json.loads(man_path.read_text(encoding="utf-8"))
            for item in man_data.get("tensors", []):
                manifest_by_idx[int(item["index"])] = item

    def _load_ref_for_desc(idx_i: int, desc_d: Dict[str, Any]) -> Optional[torch.Tensor]:
        if ref_weights is not None and (desc_d["role_id"], desc_d["block_id"]) in ref_weights:
            return ref_weights[(desc_d["role_id"], desc_d["block_id"])]
        if ref_src is not None and idx_i in manifest_by_idx:
            skeys = manifest_by_idx[idx_i].get("source_keys", [])
            if not skeys:
                return None
            parts = []
            for sk in skeys:
                tw = ref_src.get_tensor(sk)
                if ref_lora is not None:
                    tw, _ = ref_lora.apply_if_present(sk, tw)
                parts.append(tw)
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        return None

    def _record_ref_accuracy(dq_np: np.ndarray, ref_t: Optional[torch.Tensor]) -> None:
        if ref_t is None:
            return
        ref = ref_t.detach().float().cpu().numpy().reshape(-1).astype(np.float64)
        dqf = dq_np.reshape(-1).astype(np.float64)
        w2 = float(np.dot(ref, ref))
        q2 = float(np.dot(dqf, dqf))
        d2 = float(np.dot(ref - dqf, ref - dqf))
        cos = float(np.dot(ref, dqf)) / math.sqrt(max(w2 * q2, 1e-30)) if (w2 > 0.0 and q2 > 0.0) else 1.0
        sqnr = 10.0 * math.log10(max(w2, 1e-30) / max(d2, 1e-30)) if d2 > 0.0 else 100.0
        ref_cos_vals.append(cos)
        ref_sqnr_vals.append(sqnr)

    try:
      with open(p, "rb") as f:
        # Check optional preview projection (bidirectional flag consistency)
        if hdr["flags"] & Q4_IMG_FLAG_HAS_PREVIEW_PROJ:
            poff, pbytes = int(hdr["preview_proj_off"]), int(hdr["preview_proj_bytes"])
            if poff < hdr["data_off"] or (poff % Q4_ALIGN_PAGE) != 0 or pbytes != PREVIEW_PROJ_BYTES:
                raise VerifyError(f"Invalid preview_proj region: off={poff} bytes={pbytes}")
            if poff + pbytes > actual_size:
                raise VerifyError("preview_proj out of file bounds")
            used_ranges.append((poff, poff + pbytes, "preview_proj"))
            f.seek(poff)
            parr = np.frombuffer(f.read(pbytes), dtype=np.float32)
            if not np.all(np.isfinite(parr)):
                raise VerifyError("preview_proj contains NaN/Inf")
        else:
            if hdr["preview_proj_off"] != 0 or hdr["preview_proj_bytes"] != 0:
                raise VerifyError("preview_proj offset/bytes nonzero without HAS_PREVIEW_PROJ flag")

        # Check optional VAE BN stats (bidirectional flag consistency)
        if hdr["flags"] & Q4_IMG_FLAG_HAS_VAE_BN:
            boff, bch = int(hdr["vae_bn_off"]), int(hdr["vae_bn_channels"])
            bbytes = bch * 2 * 4
            if boff < hdr["data_off"] or (boff % Q4_ALIGN_PAGE) != 0 or bch <= 0 or boff + bbytes > actual_size:
                raise VerifyError(f"Invalid vae_bn region: off={boff} channels={bch}")
            used_ranges.append((boff, boff + bbytes, "vae_bn"))
            f.seek(boff)
            bn_arr = np.frombuffer(f.read(bbytes), dtype=np.float32)
            if not np.all(np.isfinite(bn_arr)):
                raise VerifyError("vae_bn stats contain NaN/Inf")
            if bool(np.any(bn_arr[bch:] < 0.0)):
                raise VerifyError("vae_bn running_var has negative values")
        else:
            if hdr["vae_bn_off"] != 0 or hdr["vae_bn_channels"] != 0:
                raise VerifyError("vae_bn offset/channels nonzero without HAS_VAE_BN flag")

        f.seek(int(hdr["tensor_table_off"]))
        descs = [unpack_img_tensor_desc(f.read(Q4_IMG_DESC_BYTES)) for _ in range(tcount)]

        for i, d in enumerate(descs):
            foff, bsz = int(d["file_offset"]), int(d["byte_size"])
            if foff < hdr["data_off"] or (foff % Q4_ALIGN_PAGE) != 0:
                raise VerifyError(f"Tensor #{i} unaligned/invalid offset {foff}")
            if bsz == 0 or foff + bsz > actual_size:
                raise VerifyError(f"Tensor #{i} invalid byte_size={bsz} at off={foff}")
            used_ranges.append((foff, foff + bsz, f"tensor[{i}]"))

            dims = [x for x in d["dims"] if x > 0]
            if not dims:
                raise VerifyError(f"Tensor #{i} has empty dims {d['dims']}")

            if d["layout_mode"] == Q4_LAYOUT_HVX_TILE32:
                quant_tensor_count += 1
                tile32_tensor_count += 1
                if len(dims) != 2:
                    raise VerifyError(f"TILE32 tensor #{i} must be 2D, got {dims}")
                n_rows, k_cols = dims[0], dims[1]
                tbytes = q4_tile32_bytes(d["qtype"], k_cols)
                if tbytes == 0 or (n_rows % 32) != 0 or bsz != (n_rows // 32) * tbytes:
                    raise VerifyError(
                        f"TILE32 tensor #{i} size mismatch: qtype={d['qtype']} dims={dims} bsz={bsz}"
                    )
                has_svd = bool(d["flags"] & Q4_IMG_TFLAG_HAS_SVD_LOWRANK)
                exp_poff = q4_tile32_plane_off(d["qtype"], k_cols)
                if has_svd:
                    svd_r = int(d["plane_off"][3])
                    if svd_r <= 0 or tuple(d["plane_off"][:3]) != exp_poff[:3]:
                        raise VerifyError(f"SVD TILE32 tensor #{i} bad plane_off={d['plane_off']}")
                    if i + 2 >= tcount:
                        raise VerifyError(f"SVD TILE32 tensor #{i} missing companion A/B descriptors")
                    da, db = descs[i + 1], descs[i + 2]
                    if not (da["flags"] & Q4_IMG_TFLAG_SVD_FACTOR_A) or not (db["flags"] & Q4_IMG_TFLAG_SVD_FACTOR_B):
                        raise VerifyError(f"SVD TILE32 tensor #{i} companion flags invalid")
                    if (da["role_id"], da["block_id"]) != (d["role_id"], d["block_id"]) or (db["role_id"], db["block_id"]) != (d["role_id"], d["block_id"]):
                        raise VerifyError(f"SVD TILE32 tensor #{i} companion role/block mismatch")
                    if tuple(da["dims"][:2]) != (n_rows, svd_r) or tuple(db["dims"][:2]) != (svd_r, k_cols):
                        raise VerifyError(f"SVD TILE32 tensor #{i} companion dims mismatch: A={da['dims']} B={db['dims']}")
                    for comp_lbl, comp_d, comp_shape in (("A", da, (n_rows, svd_r)), ("B", db, (svd_r, k_cols))):
                        c_foff, c_bsz, c_qt = int(comp_d["file_offset"]), int(comp_d["byte_size"]), int(comp_d["qtype"])
                        if c_qt not in (Q4_QT_BF16, Q4_QT_F16):
                            raise VerifyError(f"SVD TILE32 tensor #{i} companion {comp_lbl} invalid qtype={c_qt}")
                        exp_cb = comp_shape[0] * comp_shape[1] * 2
                        if c_foff < hdr["data_off"] or (c_foff % Q4_ALIGN_PAGE) != 0 or c_bsz != exp_cb or c_foff + c_bsz > actual_size:
                            raise VerifyError(
                                f"SVD TILE32 tensor #{i} companion {comp_lbl} invalid offset/size: off={c_foff} bsz={c_bsz} exp={exp_cb}"
                            )
                else:
                    if tuple(d["plane_off"]) != exp_poff:
                        raise VerifyError(f"TILE32 tensor #{i} plane_off={d['plane_off']} != {exp_poff}")
                has_fwht = bool(d["flags"] & Q4_IMG_TFLAG_FWHT64)
                if has_fwht:
                    if int(d["fwht_block_size"]) != 64 or int(d["fwht_seed"]) != Q4_FWHT_SEED_CANONICAL:
                        raise VerifyError(
                            f"TILE32 tensor #{i} has FWHT64 flag with invalid params "
                            f"bs={d['fwht_block_size']} seed=0x{d['fwht_seed']:08X}"
                        )
                elif int(d["fwht_block_size"]) != 0:
                    raise VerifyError(f"TILE32 tensor #{i} has fwht_block_size={d['fwht_block_size']} without FWHT64 flag")
                f.seek(foff)
                blob = f.read(bsz)
                s_u16 = extract_tile32_scales_u16(d["qtype"], blob, n_rows, k_cols)
                sa = audit_fp16_scales(
                    s_u16, label=f"tensor[{i}]", fail_closed=True, exp_bias=int(d["scale_exp_bias"])
                )
                recomputed_audit.update(sa)
                if check_dequant:
                    dq = dequant_tile32(
                        d["qtype"],
                        blob,
                        n_rows,
                        k_cols,
                        exp_bias=int(d["scale_exp_bias"]),
                        fwht_block_size=int(d["fwht_block_size"]),
                        fwht_seed=int(d["fwht_seed"]),
                    )
                    if has_svd:
                        da, db = descs[i + 1], descs[i + 2]
                        svd_r = int(d["plane_off"][3])
                        f.seek(int(da["file_offset"]))
                        a_raw = f.read(int(da["byte_size"]))
                        f.seek(int(db["file_offset"]))
                        b_raw = f.read(int(db["byte_size"]))
                        a_mat = bf16_bytes_to_f32_np(a_raw, (n_rows, svd_r)) if da["qtype"] == Q4_QT_BF16 else f16_bytes_to_f32_np(a_raw, (n_rows, svd_r))
                        b_mat = bf16_bytes_to_f32_np(b_raw, (svd_r, k_cols)) if db["qtype"] == Q4_QT_BF16 else f16_bytes_to_f32_np(b_raw, (svd_r, k_cols))
                        dq = dq + (a_mat @ b_mat)
                    if not np.all(np.isfinite(dq)):
                        raise VerifyError(f"TILE32 tensor #{i} dequant produced NaN/Inf")
                    _record_ref_accuracy(dq, _load_ref_for_desc(i, d))
            elif d["qtype"] == Q4_QT_HVX_Q8_G64 and d["layout_mode"] == Q4_LAYOUT_ROW_MAJOR:
                quant_tensor_count += 1
                if len(dims) != 2:
                    raise VerifyError(f"Q8_ROW tensor #{i} must be 2D, got dims={dims}")
                if d["swizzle_id"] != Q4_SWZ_NONE or int(d["scale_exp_bias"]) != 0:
                    raise VerifyError(
                        f"Q8_ROW tensor #{i} invalid swz={d['swizzle_id']} exp_bias={d['scale_exp_bias']}"
                    )
                has_fwht = bool(d["flags"] & Q4_IMG_TFLAG_FWHT64)
                if has_fwht:
                    if int(d["fwht_block_size"]) != 64 or int(d["fwht_seed"]) != Q4_FWHT_SEED_CANONICAL:
                        raise VerifyError(
                            f"Q8_ROW tensor #{i} has FWHT64 flag with invalid params "
                            f"bs={d['fwht_block_size']} seed=0x{d['fwht_seed']:08X}"
                        )
                elif int(d["fwht_block_size"]) != 0:
                    raise VerifyError(f"Q8_ROW tensor #{i} has fwht_block_size={d['fwht_block_size']} without FWHT64 flag")
                n_rows, k_cols = dims[0], dims[1]
                if check_dequant:
                    f.seek(foff)
                    blob = f.read(bsz)
                    dq = dequant_q8_row(
                        blob,
                        n_rows,
                        k_cols,
                        d["plane_off"],
                        fwht_block_size=int(d["fwht_block_size"]),
                        fwht_seed=int(d["fwht_seed"]),
                    )
                    if not np.all(np.isfinite(dq)):
                        raise VerifyError(f"Q8_ROW tensor #{i} dequant produced NaN/Inf")
                    _record_ref_accuracy(dq, _load_ref_for_desc(i, d))
            elif d["qtype"] == Q4_IMG_QT_FP8_E4M3:
                quant_tensor_count += 1
                if d["layout_mode"] != Q4_LAYOUT_ROW_MAJOR or len(dims) != 2:
                    raise VerifyError(f"FP8_E4M3 tensor #{i} must be 2D ROW_MAJOR, got lay={d['layout_mode']} dims={dims}")
                n_rows, k_cols = dims[0], dims[1]
                if check_dequant:
                    f.seek(foff)
                    blob = f.read(bsz)
                    dq = dequant_fp8_e4m3(blob, n_rows, k_cols, d["plane_off"])
                    if not np.all(np.isfinite(dq)):
                        raise VerifyError(f"FP8_E4M3 tensor #{i} dequant produced NaN/Inf")
                    _record_ref_accuracy(dq, _load_ref_for_desc(i, d))
            elif d["qtype"] == Q4_QT_F16:
                numel = math.prod(dims)
                if bsz != numel * 2:
                    raise VerifyError(f"F16 tensor #{i} size mismatch: {bsz} != {numel * 2}")
                if check_dequant:
                    f.seek(foff)
                    arr = f16_bytes_to_f32_np(f.read(bsz), tuple(dims))
                    if not np.all(np.isfinite(arr)):
                        raise VerifyError(f"F16 tensor #{i} contains NaN/Inf")
            elif d["qtype"] == Q4_QT_BF16:
                numel = math.prod(dims)
                if bsz != numel * 2:
                    raise VerifyError(f"BF16 tensor #{i} size mismatch: {bsz} != {numel * 2}")
                if check_dequant:
                    f.seek(foff)
                    arr = bf16_bytes_to_f32_np(f.read(bsz), tuple(dims))
                    if not np.all(np.isfinite(arr)):
                        raise VerifyError(f"BF16 tensor #{i} contains NaN/Inf")
            elif d["qtype"] == Q4_QT_F32:
                numel = math.prod(dims)
                if bsz != numel * 4:
                    raise VerifyError(f"F32 tensor #{i} size mismatch: {bsz} != {numel * 4}")
                if check_dequant:
                    f.seek(foff)
                    arr = np.frombuffer(f.read(bsz), dtype=np.float32)
                    if not np.all(np.isfinite(arr)):
                        raise VerifyError(f"F32 tensor #{i} contains NaN/Inf")
            else:
                raise VerifyError(f"Unsupported qtype={d['qtype']} on tensor #{i}")
    finally:
        if ref_lora is not None:
            ref_lora.close()
        if ref_src is not None:
            ref_src.close()

    # Verify zero overlapping payload byte ranges
    used_ranges.sort(key=lambda r: r[0])
    for prev, cur in zip(used_ranges, used_ranges[1:]):
        if prev[1] > cur[0]:
            raise VerifyError(f"Overlapping payload ranges: {prev} vs {cur}")

    # Cross-check recomputed scale audit against header scale audit
    rec_tup = recomputed_audit.pack_tuple()
    if tile32_tensor_count > 0:
        if (sa_hdr["flags"] & 0x3) != 0x3:
            raise VerifyError(f"Header scale_audit flags missing populated/non-FTZ bits: {sa_hdr['flags']}")
        if (
            sa_hdr["nan_count"] != rec_tup[0]
            or sa_hdr["inf_count"] != rec_tup[1]
            or sa_hdr["overflow_count"] != rec_tup[2]
            or sa_hdr["subnormal_count"] != rec_tup[3]
            or sa_hdr["zero_count"] != rec_tup[4]
        ):
            raise VerifyError(f"Header scale_audit mismatch vs payload scales: hdr={sa_hdr} vs rec={rec_tup}")

    result: Dict[str, Any] = {
        "status": "PASS",
        "arch_id": hdr["arch_id"],
        "component_kind": hdr["component_kind"],
        "license_spdx": hdr["license_spdx"],
        "commercial_ok": bool(hdr["flags"] & Q4_IMG_FLAG_COMMERCIAL_OK),
        "quant_profile": hdr["quant_profile"],
        "tensor_count": tcount,
        "quant_tensor_count": quant_tensor_count,
        "total_file_bytes": actual_size,
        "payload_sha256": hdr["payload_sha256"].hex(),
        "scale_audit": recomputed_audit.to_dict(),
        "has_preview_proj": bool(hdr["flags"] & Q4_IMG_FLAG_HAS_PREVIEW_PROJ),
        "has_vae_bn": bool(hdr["flags"] & Q4_IMG_FLAG_HAS_VAE_BN),
        "ref_cos_min": round(min(ref_cos_vals), 6) if ref_cos_vals else None,
        "ref_sqnr_min_db": round(min(ref_sqnr_vals), 2) if ref_sqnr_vals else None,
    }
    if verbose:
        print(
            f"[verify_q4img] PASS arch_id={result['arch_id']} license={result['license_spdx']} "
            f"commercial_ok={result['commercial_ok']} tensors={tcount} "
            f"quant_tensors={quant_tensor_count} bytes={actual_size:,} "
            f"payload_sha256={result['payload_sha256'][:16]}..."
        )
    return result


# =============================================================================
# 9B. Exact Analytical Byte-Budget Estimator (Full-Scale Staged RAM Verification)
# =============================================================================

def _canonical_full_tensors(arch_name: str) -> Tuple[List[Tuple[str, int, int, Tuple[int, ...]]], int, int]:
    """Return canonical full-model `(logical_name, role_id, block_id, shape)` list + `(n_dbl, n_sgl)`."""
    if arch_name not in ARCH_SPECS:
        raise ValueError(f"Unknown arch_name={arch_name!r}")
    arch = ARCH_SPECS[arch_name]
    h, mlp = arch.hidden_size, arch.mlp_dim
    out: List[Tuple[str, int, int, Tuple[int, ...]]] = []

    if arch_name in ("qwen_image_21", "qwen_image_21_byom"):
        # Verified live against Qwen/Qwen-Image-2.1 (32L single blocks, h=4096, mlp=12288)
        out.extend([
            ("img_in.weight", Q4_IMG_ROLE_IMG_IN, -1, (h, arch.in_channels)),
            ("txt_in.in_layer.weight", Q4_IMG_ROLE_TXT_IN, -1, (h, arch.txt_dim)),
            ("txt_in.out_layer.weight", Q4_IMG_ROLE_TXT_IN, -1, (h, h)),
            ("txt_in.text_norm.weight", Q4_IMG_ROLE_TXT_IN, -1, (h,)),
            ("modulation.1.weight", Q4_IMG_ROLE_MOD_SINGLE, -1, (4 * h, h)),
            ("time_text_embed.timestep_embedder.linear_1.weight", Q4_IMG_ROLE_TIME_IN_0, -1, (h, 256)),
            ("time_text_embed.timestep_embedder.linear_2.weight", Q4_IMG_ROLE_TIME_IN_1, -1, (h, h)),
            ("norm_out.linear.weight", Q4_IMG_ROLE_FINAL_ADALN, -1, (2 * h, h)),
            ("proj_out.weight", Q4_IMG_ROLE_FINAL_LINEAR, -1, (arch.in_channels, h)),
        ])
        for b in range(arch.n_single_layers):
            out.extend([
                (f"transformer_blocks.{b}.attn.qkv.weight", Q4_IMG_ROLE_SGL_QKV, b, (3 * h, h)),
                (f"transformer_blocks.{b}.attn.to_out.0.weight", Q4_IMG_ROLE_SGL_ATTN_OUT, b, (h, h)),
                (f"transformer_blocks.{b}.attn.norm_q.weight", Q4_IMG_ROLE_SGL_Q_NORM, b, (arch.head_dim,)),
                (f"transformer_blocks.{b}.attn.norm_k.weight", Q4_IMG_ROLE_SGL_K_NORM, b, (arch.head_dim,)),
                (f"transformer_blocks.{b}.img_mlp.gate_layer.weight", Q4_IMG_ROLE_SGL_MLP_GATE, b, (mlp, h)),
                (f"transformer_blocks.{b}.img_mlp.proj.weight", Q4_IMG_ROLE_SGL_MLP_UP, b, (mlp, h)),
                (f"transformer_blocks.{b}.img_mlp.out.weight", Q4_IMG_ROLE_SGL_MLP_DOWN, b, (h, mlp)),
            ])
        return out, 0, arch.n_single_layers

    if arch_name in ("flux3_klein_5b", "flux2_klein_4b"):
        out.extend([
            ("x_embedder.weight", Q4_IMG_ROLE_IMG_IN, -1, (h, arch.in_channels)),
            ("context_embedder.weight", Q4_IMG_ROLE_TXT_IN, -1, (h, arch.txt_dim)),
            ("time_guidance_embed.timestep_embedder.linear_1.weight", Q4_IMG_ROLE_TIME_IN_0, -1, (h, 256)),
            ("time_guidance_embed.timestep_embedder.linear_2.weight", Q4_IMG_ROLE_TIME_IN_1, -1, (h, h)),
            ("double_stream_modulation_img.linear.weight", Q4_IMG_ROLE_MOD_DOUBLE_IMG, -1, (6 * h, h)),
            ("double_stream_modulation_txt.linear.weight", Q4_IMG_ROLE_MOD_DOUBLE_TXT, -1, (6 * h, h)),
            ("single_stream_modulation.linear.weight", Q4_IMG_ROLE_MOD_SINGLE, -1, (3 * h, h)),
            ("norm_out.linear.weight", Q4_IMG_ROLE_FINAL_ADALN, -1, (2 * h, h)),
            ("proj_out.weight", Q4_IMG_ROLE_FINAL_LINEAR, -1, (arch.in_channels, h)),
        ])
        for b in range(arch.n_double_layers):
            out.extend([
                (f"double_blocks.{b}.img_attn.qkv.weight", Q4_IMG_ROLE_DBL_IMG_QKV, b, (3 * h, h)),
                (f"double_blocks.{b}.img_attn.proj.weight", Q4_IMG_ROLE_DBL_IMG_PROJ, b, (h, h)),
                (f"double_blocks.{b}.img_mlp.0.weight", Q4_IMG_ROLE_DBL_IMG_MLP_UP, b, (2 * mlp, h)),
                (f"double_blocks.{b}.img_mlp.2.weight", Q4_IMG_ROLE_DBL_IMG_MLP_DOWN, b, (h, mlp)),
                (f"double_blocks.{b}.txt_attn.qkv.weight", Q4_IMG_ROLE_DBL_TXT_QKV, b, (3 * h, h)),
                (f"double_blocks.{b}.txt_attn.proj.weight", Q4_IMG_ROLE_DBL_TXT_PROJ, b, (h, h)),
                (f"double_blocks.{b}.txt_mlp.0.weight", Q4_IMG_ROLE_DBL_TXT_MLP_UP, b, (2 * mlp, h)),
                (f"double_blocks.{b}.txt_mlp.2.weight", Q4_IMG_ROLE_DBL_TXT_MLP_DOWN, b, (h, mlp)),
            ])
        for b in range(arch.n_single_layers):
            out.extend([
                (f"single_blocks.{b}.linear1.weight", Q4_IMG_ROLE_SGL_LINEAR1, b, (3 * h + 2 * mlp, h)),
                (f"single_blocks.{b}.linear2.weight", Q4_IMG_ROLE_SGL_LINEAR2, b, (h, h + mlp)),
            ])
        return out, arch.n_double_layers, arch.n_single_layers

    if arch_name in ("z_image", "z_image_turbo", "ming_image_02"):
        out.extend([
            ("all_x_embedder.2-1.weight", Q4_IMG_ROLE_IMG_IN, -1, (h, arch.in_channels)),
            ("cap_embedder.1.weight", Q4_IMG_ROLE_TXT_IN, -1, (h, arch.txt_dim)),
            ("t_embedder.mlp.0.weight", Q4_IMG_ROLE_TIME_IN_0, -1, (h, 256)),
            ("t_embedder.mlp.2.weight", Q4_IMG_ROLE_TIME_IN_1, -1, (h, h)),
            ("all_final_layer.2-1.adaLN_modulation.1.weight", Q4_IMG_ROLE_FINAL_ADALN, -1, (2 * h, h)),
            ("all_final_layer.2-1.linear.weight", Q4_IMG_ROLE_FINAL_LINEAR, -1, (arch.in_channels, h)),
        ])
        for base_bid, pfx in ((1000, "context_refiner"), (2000, "noise_refiner")):
            for r in range(arch.n_refiner_layers):
                bid = base_bid + r
                out.extend([
                    (f"{pfx}.{r}.attn.qkv.weight", Q4_IMG_ROLE_SGL_QKV, bid, (3 * h, h)),
                    (f"{pfx}.{r}.attention.to_out.0.weight", Q4_IMG_ROLE_SGL_ATTN_OUT, bid, (h, h)),
                    (f"{pfx}.{r}.feed_forward.w1.weight", Q4_IMG_ROLE_SGL_MLP_GATE, bid, (mlp, h)),
                    (f"{pfx}.{r}.feed_forward.w3.weight", Q4_IMG_ROLE_SGL_MLP_UP, bid, (mlp, h)),
                    (f"{pfx}.{r}.feed_forward.w2.weight", Q4_IMG_ROLE_SGL_MLP_DOWN, bid, (h, mlp)),
                ])
        for b in range(arch.n_single_layers):
            out.extend([
                (f"layers.{b}.adaLN_modulation.0.weight", Q4_IMG_ROLE_SGL_ADALN, b, (4 * h, 256)),
                (f"layers.{b}.attn.qkv.weight", Q4_IMG_ROLE_SGL_QKV, b, (3 * h, h)),
                (f"layers.{b}.attention.to_out.0.weight", Q4_IMG_ROLE_SGL_ATTN_OUT, b, (h, h)),
                (f"layers.{b}.feed_forward.w1.weight", Q4_IMG_ROLE_SGL_MLP_GATE, b, (mlp, h)),
                (f"layers.{b}.feed_forward.w3.weight", Q4_IMG_ROLE_SGL_MLP_UP, b, (mlp, h)),
                (f"layers.{b}.feed_forward.w2.weight", Q4_IMG_ROLE_SGL_MLP_DOWN, b, (h, mlp)),
            ])
        return out, 0, arch.n_single_layers

    if arch_name in ("qwen3_vl_4b_te", "qwen3_4b_te"):
        q_dim = arch.n_heads * arch.head_dim
        kv_dim = arch.n_kv_heads * arch.head_dim
        out.extend([
            ("embed_tokens.weight", Q4_IMG_ROLE_TE_EMBED_TOKENS, -1, (151936, h)),
            ("norm.weight", Q4_IMG_ROLE_TE_FINAL_NORM, -1, (h,)),
        ])
        for b in range(arch.n_single_layers):
            out.extend([
                (f"layers.{b}.self_attn.q_proj.weight", Q4_IMG_ROLE_TE_Q_PROJ, b, (q_dim, h)),
                (f"layers.{b}.self_attn.k_proj.weight", Q4_IMG_ROLE_TE_K_PROJ, b, (kv_dim, h)),
                (f"layers.{b}.self_attn.v_proj.weight", Q4_IMG_ROLE_TE_V_PROJ, b, (kv_dim, h)),
                (f"layers.{b}.self_attn.o_proj.weight", Q4_IMG_ROLE_TE_O_PROJ, b, (h, q_dim)),
                (f"layers.{b}.mlp.gate_proj.weight", Q4_IMG_ROLE_TE_GATE_PROJ, b, (mlp, h)),
                (f"layers.{b}.mlp.up_proj.weight", Q4_IMG_ROLE_TE_UP_PROJ, b, (mlp, h)),
                (f"layers.{b}.mlp.down_proj.weight", Q4_IMG_ROLE_TE_DOWN_PROJ, b, (h, mlp)),
            ])
        return out, 0, arch.n_single_layers

    raise ValueError(f"Analytical byte estimator not configured for arch={arch_name!r}")


def estimate_q4img_profile_bytes(
    arch_name: str,
    profile_name: str,
    *,
    fp8_scale_group: int = 0,
    fwht64: bool = False,
    activation_workspace_bytes: int = 350 * 1024 * 1024,
) -> Dict[str, Any]:
    """Compute exact full-scale `.q4img` file & staged RAM byte budget using live `_select_quant_format`."""
    if profile_name not in PROFILE_SPECS:
        raise ValueError(f"Unknown profile_name={profile_name!r}")
    tensors, n_dbl, n_sgl = _canonical_full_tensors(arch_name)
    arch = ARCH_SPECS[arch_name]
    desc_count = 0
    payload_bytes = 0
    odirect_bytes = 0
    counts_by_fmt: Dict[str, int] = {}
    bytes_by_fmt: Dict[str, int] = {}
    naive_w4_count = 0
    svd_w4_count = 0

    for name, rid, bid, shape in tensors:
        qt, lay, _, _, tflags, _, _, flbl, _, svd_r, fp8_sg = _select_quant_format(
            arch_name=arch_name,
            profile_name=profile_name,
            logical_name=name,
            role_id=rid,
            block_id=bid,
            shape=shape,
            fp8_scale_group=fp8_scale_group,
            fwht64=fwht64,
            total_double_layers=n_dbl,
            total_single_layers=n_sgl,
        )
        if qt == Q4_QT_HVX_W4_G64:
            if tflags & Q4_IMG_TFLAG_HAS_SVD_LOWRANK:
                svd_w4_count += 1
            else:
                naive_w4_count += 1

        if lay == Q4_LAYOUT_HVX_TILE32:
            n_rows, k_cols = int(shape[0]), int(shape[1])
            bsz = align_up((n_rows // Q4_TILE_ROWS) * q4_tile32_bytes(qt, k_cols), Q4_ALIGN_PAGE)
            if tflags & Q4_IMG_TFLAG_HAS_SVD_LOWRANK:
                eff_r = min(svd_r, n_rows, k_cols)
                bsz += align_up(n_rows * eff_r * 2, Q4_ALIGN_PAGE) + align_up(eff_r * k_cols * 2, Q4_ALIGN_PAGE)
                desc_count += 3
            else:
                desc_count += 1
        elif qt == Q4_IMG_QT_FP8_E4M3:
            n_rows, k_cols = int(shape[0]), int(shape[1])
            sc_bytes = (n_rows * (k_cols // fp8_sg) * 4) if fp8_sg == 64 else (n_rows * 4)
            bsz = align_up(align_up(n_rows * k_cols, Q4_ALIGN_HVX) + sc_bytes, Q4_ALIGN_PAGE)
            desc_count += 1
        elif qt == Q4_QT_HVX_Q8_G64 and lay == Q4_LAYOUT_ROW_MAJOR:
            n_rows, k_cols = int(shape[0]), int(shape[1])
            bsz = align_up(align_up(n_rows * k_cols, Q4_ALIGN_HVX) + n_rows * 4, Q4_ALIGN_PAGE)
            desc_count += 1
        elif qt == Q4_QT_F32:
            bsz = align_up(math.prod(shape) * 4, Q4_ALIGN_PAGE)
            desc_count += 1
        else:
            bsz = align_up(math.prod(shape) * 2, Q4_ALIGN_PAGE)
            desc_count += 1

        payload_bytes += bsz
        if tflags & Q4_IMG_TFLAG_O_DIRECT_ROW:
            odirect_bytes += bsz
        counts_by_fmt[flbl] = counts_by_fmt.get(flbl, 0) + 1
        bytes_by_fmt[flbl] = bytes_by_fmt.get(flbl, 0) + bsz

    header_and_table = align_up(Q4_IMG_HEADER_BYTES + desc_count * Q4_IMG_DESC_BYTES, Q4_ALIGN_PAGE)
    preview_pad = align_up(PREVIEW_PROJ_BYTES, Q4_ALIGN_PAGE) if arch.embed_preview_default else 0
    total_file_bytes = header_and_table + preview_pad + payload_bytes
    resident_ram_bytes = total_file_bytes - odirect_bytes
    staged_ram_bytes = resident_ram_bytes + int(activation_workspace_bytes)
    return {
        "arch": arch_name,
        "arch_id": arch.arch_id,
        "profile": profile_name,
        "license": arch.license_spdx,
        "commercial_ok": arch.commercial_ok,
        "tensor_descs": desc_count,
        "total_file_bytes": total_file_bytes,
        "total_file_gib": round(total_file_bytes / (1024 ** 3), 3),
        "resident_ram_bytes": resident_ram_bytes,
        "resident_ram_gib": round(resident_ram_bytes / (1024 ** 3), 3),
        "odirect_bytes": odirect_bytes,
        "activation_workspace_bytes": int(activation_workspace_bytes),
        "staged_ram_bytes": staged_ram_bytes,
        "staged_ram_gib": round(staged_ram_bytes / (1024 ** 3), 3),
        "counts_by_fmt": dict(sorted(counts_by_fmt.items())),
        "bytes_by_fmt": dict(sorted(bytes_by_fmt.items())),
        "naive_w4_count": naive_w4_count,
        "svd_w4_count": svd_w4_count,
    }


# =============================================================================
# 10. CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Harmony Maximum-Quality Q4IM (.q4img) Image Packer & Verifier (Hexagon v81/v79)"
    )
    ap.add_argument(
        "--arch",
        choices=sorted(ARCH_SPECS.keys()),
        help="Target model architecture to pack",
    )
    ap.add_argument(
        "--profile",
        choices=list(PROFILE_SPECS.keys()),
        default="q_max_w8",
        help="Quantization profile (default: q_max_w8 for Play Store maximum quality)",
    )
    ap.add_argument(
        "--src",
        type=Path,
        help="Source safetensors file, index.json, shard dir, or Ming-Image repo root (mllm/+connector/+mlp/)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        help="Output .q4img container path",
    )
    ap.add_argument(
        "--tap-layers",
        type=str,
        default=None,
        help="Comma-separated TE tap layers (e.g. '9,18,27' for 27L-only Qwen3-4B TE)",
    )
    ap.add_argument(
        "--keep-all-te-layers",
        action="store_true",
        help="Keep all 36 TE layers instead of pruning layers above max(tap_layers)",
    )
    ap.add_argument(
        "--keep-vision",
        action="store_true",
        help="Keep Ming-Image BailingMoeV2 vision tower (default strips unused vision tower)",
    )
    ap.add_argument(
        "--vision-only",
        action="store_true",
        help="Pack ONLY Ming-Image Stage-1 Qwen2_5_VisionTransformer (role=77) + linear_proj (role=76)",
    )
    ap.add_argument(
        "--merge-vision-into",
        type=Path,
        default=None,
        help="Splice role=77 vision tensors from --src (.q4img) into existing base TE .q4img -> --out",
    )
    ap.add_argument(
        "--merge-lora",
        type=Path,
        default=None,
        help="Optional Lightning/edit LoRA safetensors to merge in full BF16/FP32 BEFORE quantization",
    )
    ap.add_argument(
        "--lora-scale",
        type=float,
        default=1.0,
        help="Multiplier for --merge-lora delta (default: 1.0)",
    )
    ap.add_argument(
        "--fp8-scale-group",
        type=int,
        choices=(0, 64),
        default=0,
        help="FP8_E4M3 scale granularity: 0 = per-row FP32 scales (default), 64 = per-group-64 FP32 scales",
    )
    ap.add_argument(
        "--svd-dtype",
        type=str,
        choices=("fp16", "bf16"),
        default="fp16",
        help="Storage dtype for SVDQuant companion A[N,r] and B[r,K] matrices (default: fp16)",
    )
    ap.add_argument(
        "--fwht64",
        action="store_true",
        help="Enable ConvRot canonical group-64 Hadamard pre-rotation on TILE32 weights (Q8/W6/W4) for W8A8 INT8 HMX; pins AdaLN modulation to BF16",
    )
    ap.add_argument(
        "--preview-proj",
        type=Path,
        default=None,
        help="Optional 128x12 FP32 HexAnima x0->RGB preview matrix (.npy/.pt/.bin)",
    )
    ap.add_argument(
        "--no-preview-proj",
        action="store_true",
        help="Do not embed HexAnima x0->RGB preview projection matrix",
    )
    ap.add_argument(
        "--allow-byom-noncommercial",
        action="store_true",
        help="Explicit opt-in required to pack non-commercial BYOM models (ALWAYS tags COMMERCIAL_OK=0)",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Quantization compute device ('auto', 'cpu', 'cuda')",
    )
    ap.add_argument(
        "--no-manifest",
        action="store_true",
        help="Skip emitting sibling .q4img.json manifest",
    )
    ap.add_argument(
        "--verify",
        type=Path,
        default=None,
        help="Verify an existing .q4img file (header, SHA-256, license guard, scale audit, dequant)",
    )
    ap.add_argument(
        "--verify-ref",
        type=Path,
        default=None,
        help="Optional reference safetensors source for --verify cosine/SQNR check",
    )
    ap.add_argument(
        "--verify-ref-lora",
        type=Path,
        default=None,
        help="Optional LoRA safetensors merged into --verify-ref during --verify check",
    )
    ap.add_argument(
        "--post-verify",
        action="store_true",
        help="Run built-in round-trip verifier immediately after packing",
    )
    ap.add_argument(
        "--estimate-bytes",
        action="store_true",
        help="Print exact full-scale .q4img file & staged RAM byte budget JSON for --arch + --profile and exit",
    )
    ap.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress prints",
    )
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.estimate_bytes:
        if not args.arch:
            print("Error: --arch is required with --estimate-bytes.", file=sys.stderr)
            return 2
        est = estimate_q4img_profile_bytes(
            args.arch,
            args.profile,
            fp8_scale_group=args.fp8_scale_group,
            fwht64=args.fwht64,
        )
        print(json.dumps(est, indent=2))
        return 0
    if args.verify is not None:
        try:
            verify_q4img(
                args.verify,
                ref_src_path=args.verify_ref,
                ref_lora_path=args.verify_ref_lora,
                ref_lora_scale=args.lora_scale,
                check_dequant=True,
                verbose=not args.quiet,
            )
            return 0
        except VerifyError as exc:
            print(f"[verify_q4img] FAIL: {exc}", file=sys.stderr)
            return 2

    if args.merge_vision_into is not None:
        if not args.src or not args.out:
            print("Error: --src <vision.q4img> and --out <merged.q4img> are required with --merge-vision-into.", file=sys.stderr)
            return 2
        try:
            merge_vision_into_te_q4img(
                base_te_path=args.merge_vision_into,
                vision_path=args.src,
                out_path=args.out,
                write_manifest=not args.no_manifest,
                verbose=not args.quiet,
            )
            if args.post_verify:
                verify_q4img(args.out, check_dequant=True, verbose=not args.quiet)
            return 0
        except (ValueError, FileNotFoundError, VerifyError) as exc:
            print(f"[merge_vision_te] ERROR: {exc}", file=sys.stderr)
            return 1

    if not args.arch or not args.src or not args.out:
        print("Error: --arch, --src, and --out are required unless --verify is used.", file=sys.stderr)
        return 2

    arch = ARCH_SPECS[args.arch]
    taps = _parse_tap_layers(args.tap_layers, arch.default_tap_layers) if args.tap_layers else None
    try:
        pack_q4img(
            arch_name=args.arch,
            profile_name=args.profile,
            src_path=args.src,
            out_path=args.out,
            allow_byom_noncommercial=args.allow_byom_noncommercial,
            tap_layers=taps,
            keep_all_te_layers=args.keep_all_te_layers,
            keep_vision=args.keep_vision,
            vision_only=args.vision_only,
            merge_lora_path=args.merge_lora,
            lora_scale=args.lora_scale,
            fp8_scale_group=args.fp8_scale_group,
            svd_dtype=args.svd_dtype,
            fwht64=args.fwht64,
            preview_proj_path=args.preview_proj,
            disable_preview_proj=args.no_preview_proj,
            device_str=args.device,
            write_manifest=not args.no_manifest,
            verbose=not args.quiet,
        )
        if args.post_verify:
            verify_q4img(args.out, check_dequant=True, verbose=not args.quiet)
        return 0
    except LicenseGuardError as exc:
        print(f"[pack_q4img] LICENSE GUARD BLOCKED: {exc}", file=sys.stderr)
        return 3
    except (ValueError, OverflowError, FileNotFoundError, VerifyError) as exc:
        print(f"[pack_q4img] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
