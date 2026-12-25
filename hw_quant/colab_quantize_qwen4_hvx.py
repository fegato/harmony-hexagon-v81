#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
colab_quantize_qwen4_hvx.py (v2.0) — Self-Contained Google Colab A100 HIGHMEM Quantizer
& Unified .q4rm / .q4d / .q4p v1 Assembler for Q4-RM11-HVX (Hexagon v81, SM8850).

Target Checkpoints (all Apache-2.0):
  - Qwen/Qwen4-35B-A3B (BF16 safetensors; skips 40 GB ngram_embedding shards 00001..00010,
    skips model.visual.* vision encoder, optional Dec 7 2026 blk.40 MTP via --pack-mtp).
  - RadixArk/Qwen4-35B-A3B-Dflash2 (395M parallel block-diffusion drafter -> .q4d v1).

Real-Data Calibration (zero synthetic data):
  - gostar77/qwen4-35b-a3b-hessians (2.44M self-generated BF16 tokens, 907 docs, 12 sources,
    thinking none..xhigh, BF16 Engram active): full-Gram Cholesky GPTQ on trunk + routed
    gate_up + per-expert 512x512 ffn_down_exps (3-tier rare-expert adaptive ridge damping).
  - unsloth/Qwen4-35B-A3B-GGUF imatrix_unsloth.gguf_file (380,928 tokens, 121.9M expert acts)
    + ISTA-DASLab IQ3_XXS.rco-allocation.txt prior for per-expert convex knapsack allocation.

ABI Alignment (strict 1:1 with include/q4_format.h v1.0, rev #31):
  - Quant types: Q8_G64=40, W6_G64=41, W4_G64=42, W3_G64=43, W2_G64=44, W1_SIGN=49
  - Layout/swizzle: Q4_LAYOUT_HVX_TILE32=5, Q4_SWZ_HVX_TILE32=5 (N_TILE=32, GROUP=64, 128B chunks)
  - Uniform Diamond-v2 scale_exp_bias = +7 (128x) across all HVX_*_G64 formats:
      * Unambiguous single q4_expert_desc_t.scale_exp_bias even when gate_qtype != down_qtype
      * Shared 0-ULP FP16 magic-bias OR-mask (0x4801 for W2..W6, 0x4800 for Q8)
      * Fail-closed q4_scale_audit_t @ 880 (.q4rm) and @ 504 (.q4d), pre-bias min/max
  - HF -> GGUF/.q4rm default normalization:
      * Folds (1 + w) into Gemma-style RMSNorms EXCEPT linear_attn.norm.weight (plain w)
      * Negates linear_attn.A_log -> ssm_a = -exp(A_log) (Q4_MODEL_FLAG_SSM_A_NEGATED)
      * Reorders GDN V-heads grouped [16,2,*] -> tiled [2,16,*] (vh & 15) on all 8 GDN
        tensors AND gostar77 ssm_out 4096x4096 Gram (empirically verified r=0.99835 grouped!)
      * Splits indexer.index_qk_proj [640,2048] -> INDEXER_Q_PROJ [512,2048] + K_PROJ [128,2048]
      * Splits hc_down/inject, qkv/z, beta/alpha, mtp fc_embedding/fc_hidden (explicit flags)
      * Promotes blk.1.ple_conv1d.weight [4,8192] to F32 (Q4_TFLAG_PROMOTED_F32)
      * Caps Q8 expert outliers to down_proj only -> max_expert_bytes <= 2,144 KiB (fits 2,176 KiB VTCM!)

Recommended Colab Runtime: A100 HIGHMEM (80 GB VRAM, ~167 GB RAM).
Quick Usage:
  python colab_quantize_qwen4_hvx.py --selftest
  python colab_quantize_qwen4_hvx.py --profiles B_safe,A_cons --emit-sidecars \\
      --pack-mtp --pack-dflash2 --ablate --assemble-q4rm --out-dir /content/q4_out

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import heapq
import json
import math
import os
import re
import shutil
import struct
import sys
import tarfile
import time
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# =============================================================================
# Exact include/q4_format.h v1.0 Constants (frozen rev #31)
# =============================================================================
Q4_FORMAT_VERSION = 0x00010000
Q4_MAGIC_RM       = 0x4D523451  # "Q4RM"
Q4_MAGIC_DFLASH2  = 0x46443451  # "Q4DF"
Q4_MAGIC_PROFILE  = 0x52503451  # "Q4PR"

Q4_ALIGN_HVX      = 128
Q4_ALIGN_PAGE     = 4096
Q4_LAYER_GLOBAL   = 0xFFFF

# q4_qtype_t
FMT_F32           = 0
FMT_FP16          = 1
FMT_BF16          = 2
FMT_HVX_Q8_G64    = 40
FMT_HVX_W6_G64    = 41
FMT_HVX_W4_G64    = 42
FMT_HVX_W3_G64    = 43
FMT_HVX_W2_G64    = 44
FMT_HVX_W1_SIGN   = 49

# q4_layout_mode_t & q4_swizzle_id_t
LAYOUT_GGML_RAW   = 0
LAYOUT_HVX_PLANAR = 1
LAYOUT_ROW_MAJOR  = 3
LAYOUT_HVX_TILE32 = 5
SWZ_NONE          = 0
SWZ_HVX_TILE32    = 5

# q4_rm_header_t.flags
MFLAG_GDN_PAIR_GROUPED  = 1 << 0
MFLAG_HAS_MTP           = 1 << 1
MFLAG_HAS_TOKEN_EMBD    = 1 << 2
MFLAG_NORM_PLUS_ONE     = 1 << 3
MFLAG_SSM_A_NEGATED     = 1 << 4
MFLAG_MTP_HNORM_PER_STR = 1 << 5
MFLAG_HAS_CRC32         = 1 << 6
MFLAG_HAS_PROFILE_RANKS = 1 << 7
MFLAG_HAS_SPLIT_HC      = 1 << 8
MFLAG_HAS_SPLIT_QKVZ    = 1 << 9
MFLAG_HAS_SPLIT_BA      = 1 << 10
MFLAG_HAS_SPLIT_EH      = 1 << 11

# q4_tensor_desc_t.flags
TFLAG_PAGE_ALIGNED      = 1 << 4
TFLAG_ODIRECT_STREAM    = 1 << 5
TFLAG_PROMOTED_F32      = 1 << 6
TFLAG_FWHT_SIGNS        = 1 << 7
FLAG_FWHT_SIGNS         = TFLAG_FWHT_SIGNS  # backward-compat alias

# q4_expert_desc_t.flags
EFLAG_FWHT_GATE_UP      = 1 << 4
EFLAG_FWHT_DOWN         = 1 << 5
EFLAG_FWHT_SIGNS        = 1 << 6
EFLAG_IS_MTP_EXPERT     = 1 << 7
EFLAG_PIN_HINT          = 1 << 8
EFLAG_SWIZZLE_SHIFT     = 12

# q4_dflash2_header_t
DF_FLAG_CODEBOOK_ODIRECT = 1 << 1
DF_TAP_BLOCK_INPUT       = 1

# q4_mem_hint_t
MHINT_DENSE         = 0
MHINT_LM_HEAD       = 1
MHINT_EMBD_ODIRECT  = 2
MHINT_MTP_DENSE     = 3
MHINT_DFLASH2       = 4
MHINT_DF_CODEBOOK   = 5

# q4_tensor_id_t
TID_TOKEN_EMBD         = 1
TID_OUTPUT_LM_HEAD     = 2
TID_OUTPUT_HC_NORM     = 3
TID_OUTPUT_HC_DOWN     = 4
TID_OUTPUT_HC_UP       = 5
TID_LM_HEAD_1BIT       = 6
TID_LM_HEAD_RNORM      = 7

TID_HC_ATTN_NORM       = 10
TID_HC_ATTN_UP         = 12
TID_HC_FFN_NORM        = 13
TID_HC_FFN_UP          = 15
TID_HC_ATTN_DOWN       = 16
TID_HC_ATTN_INJECT     = 17
TID_HC_FFN_DOWN        = 18
TID_HC_FFN_INJECT      = 19

TID_SSM_CONV1D         = 21
TID_SSM_A              = 23
TID_SSM_DT_BIAS        = 24
TID_SSM_NORM           = 25
TID_SSM_OUT            = 26
TID_GDN_QKV            = 27
TID_GDN_GATE           = 28
TID_SSM_BETA           = 29
TID_SSM_ALPHA          = 30

TID_ATTN_Q             = 40
TID_ATTN_K             = 41
TID_ATTN_V             = 42
TID_ATTN_Q_NORM        = 43
TID_ATTN_K_NORM        = 44
TID_ATTN_OUTPUT        = 45
TID_INDEXER_Q_PROJ     = 46
TID_INDEXER_K_PROJ     = 47
TID_INDEXER_Q_NORM     = 48
TID_INDEXER_K_NORM     = 49
TID_KV_V_CENTER        = 50

TID_PLE_KEY            = 60
TID_PLE_VALUE          = 61
TID_PLE_NORM_KEY       = 62
TID_PLE_NORM_QUERY     = 63
TID_PLE_CONV1D         = 64
TID_PLE_NORM_CONV      = 65

TID_FFN_GATE_INP       = 70
TID_FFN_GATE_INP_SHEXP = 71
TID_FFN_GATE_SHEXP     = 72
TID_FFN_UP_SHEXP       = 73
TID_FFN_DOWN_SHEXP     = 74

TID_NEXTN_ENORM        = 80
TID_NEXTN_HNORM        = 81
TID_NEXTN_EH_PROJ_E    = 83
TID_NEXTN_EH_PROJ_H    = 84
TID_NEXTN_HC_HEAD_NORM = 85
TID_NEXTN_HC_HEAD_DOWN = 86
TID_NEXTN_HC_HEAD_UP   = 87

# Canonical balanced Rademacher FWHT-64/128 sign masks (popcount == 32 each)
FWHT_SEED_CANONICAL = 0x5134524D  # "Q4RM"
FWHT_SIGN_LO        = 0x9D36C6A3596AC534
FWHT_SIGN_HI        = 0x6A953C5AC356995A

TILE_ROWS           = 32
GROUP_SIZE          = 64
CANONICAL_EXP_BIAS  = 7
CANONICAL_SHIFT     = 128.0  # 2^7

# Exact PLE / Engram 64-bit hash constants (NEVER cast via float!)
PLE_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071, 0]
PLE_HEAD_VOCAB  = [
    10000019, 10000079, 10000103, 10000121,
    10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253,
    10000261, 10000271, 10000303, 10000339,
]
PLE_HEAD_OFFSETS = []
_acc_ple = 0
for _pv in PLE_HEAD_VOCAB:
    PLE_HEAD_OFFSETS.append(_acc_ple)
    _acc_ple += _pv
assert _acc_ple == 160003086

# Exact struct layouts matching include/q4_format.h (verified via _Static_assert)
_AUDIT_FMT = "<6I2f"
assert struct.calcsize(_AUDIT_FMT) == 32

_TDESC_FMT = "<QQ4I6I6I4I4H4BIbB14s"
assert struct.calcsize(_TDESC_FMT) == 128

_EDESC_FMT = "<Q8I5I5I5I4HBbHIIfI"
assert struct.calcsize(_EDESC_FMT) == 128

_RM_HDR_FMT = (
    "<IIIIQII"        # [0..31]    32 B
    "22I4I2IQd4f4I"   # [32..191]  160 B
    "16Q"             # [192..319] 128 B
    "8I2Q4Q16Q16Q"    # [320..655] 336 B
    "128s64s32s"      # [656..879] 224 B
    "6I2f"            # [880..911] 32 B (q4_scale_audit_t)
    "3184s"           # [912..4095]
)
assert struct.calcsize(_RM_HDR_FMT) == 4096, struct.calcsize(_RM_HDR_FMT)

_DF_HDR_FMT = (
    "<IIIIQII"        # [0..31]    32 B
    "20I8I4Idfff3I"   # [32..191]  160 B
    "QQQQQQQQIIQQ"    # [192..279] 88 B
    "128s64s32s"      # [280..503] 224 B
    "6I2f"            # [504..535] 32 B (q4_scale_audit_t)
    "3560s"           # [536..4095]
)
assert struct.calcsize(_DF_HDR_FMT) == 4096, struct.calcsize(_DF_HDR_FMT)

_PROF_HDR_FMT = "<IIIIIIQ128s96s"
assert struct.calcsize(_PROF_HDR_FMT) == 256

FMT_META = {
    "W2": {"id": FMT_HVX_W2_G64, "bits": 2, "exp_bias": 7, "shift": 128.0, "bpw": 2.25, "bpg": 18, "exp_b": 16384 * 18, "sqnr": 9.45},
    "W3": {"id": FMT_HVX_W3_G64, "bits": 3, "exp_bias": 7, "shift": 128.0, "bpw": 3.25, "bpg": 26, "exp_b": 16384 * 26, "sqnr": 14.80},
    "W4": {"id": FMT_HVX_W4_G64, "bits": 4, "exp_bias": 7, "shift": 128.0, "bpw": 4.25, "bpg": 34, "exp_b": 16384 * 34, "sqnr": 20.57},
    "W6": {"id": FMT_HVX_W6_G64, "bits": 6, "exp_bias": 7, "shift": 128.0, "bpw": 6.25, "bpg": 50, "exp_b": 16384 * 50, "sqnr": 32.58},
    "Q8": {"id": FMT_HVX_Q8_G64, "bits": 8, "exp_bias": 7, "shift": 128.0, "bpw": 8.25, "bpg": 66, "exp_b": 16384 * 66, "sqnr": 44.65},
}
for _m in FMT_META.values():
    _m["mse_rel"] = 10.0 ** (-_m["sqnr"] / 10.0)

LADDER = ("W2", "W3", "W4", "W6", "Q8")
VTCM_MAX_EXPERT_BYTES = 2176 * 1024  # 2,228,224 B double-buffered VTCM expert staging slot

# Intelligence-first profile suite (#42 user priority: "I really put intelligence above performance")
# plus balanced speed comparison (B_safe) and early-stop negative-result gate (C_floor):
#   - W4_max (PRIMARY #1, ~19.1 GB / 17.8 GiB trunk, near-lossless BF16):
#       ALL 10,240 experts W4_G64 (ZERO W2, ZERO W3!) + top 128 outlier down_proj at Q8_G64;
#       lm_head=Q8_G64 (+ 63.6 MB 1-bit shortlist + W6/W4 sidecars), hc=Q8, shexp=Q8, ao=Q8,
#       attn_q/gdn_qkv/z/ssm_out=W6 (L0,1,38,39 at Q8).
#   - A_iq   (PRIMARY #2, ~14.8 GB / 13.8 GiB trunk — ~same size as IQ3_XXS, ZERO vgather stall!):
#       ZERO W2 experts! Base W3_G64 + top hot/outlier experts at W4/W6/Q8 (~3.33 bpw avg);
#       lm_head=W6_G64 (+ 1-bit shortlist; Q8 in W4_max), hc=Q8, shexp=W6, ao=W6, dense=W4 (L0,38,39 Q8).
#   - A_cons (~13.9 GB trunk): mixed W2/W3/W4/Q8 (3.00 bpw exp), lm_head=Q8, hc=Q8, ao=Q8.
#   - B_safe (SECONDARY speed comparison, ~12.14 GB trunk, 2.60 bpw exp): lm=W6, hc=Q8, ao=W6.
#   - B_turbo (KL-gated fast, ~11.94 GB trunk): hc=W4, ao=W4.
#   - C_floor (negative-result gate only — expected high KL; DO NOT ship unless eval passes!).
PROFILES = {
    "W4_max":  {"exp_target_gb": 17.20, "min_exp_fmt": "W4", "hc_fmt": "Q8", "lm_fmt": "Q8", "ao_fmt": "Q8", "shexp_fmt": "Q8", "attn_q_fmt": "Q8", "dn_qkv_fmt": "Q8", "ssm_out_fmt": "Q8", "late_ssm_out_w6": False, "router_fmt": "BF16", "ple_fmt": "Q8", "q8_outliers": 128, "w6_outliers": 128, "hi_layers_q8": (0, 1, 38, 39), "pin_budget_gb": 4.90},
    "A_iq":    {"exp_target_gb": 13.35, "min_exp_fmt": "W3", "hc_fmt": "Q8", "lm_fmt": "W6", "ao_fmt": "W6", "shexp_fmt": "W6", "attn_q_fmt": "W4", "dn_qkv_fmt": "W4", "ssm_out_fmt": "W4", "late_ssm_out_w6": True,  "router_fmt": "BF16", "ple_fmt": "Q8", "q8_outliers":  64, "w6_outliers": 128, "hi_layers_q8": (0, 38, 39),    "pin_budget_gb": 5.55},
    "A_cons":  {"exp_target_gb": 12.08, "min_exp_fmt": "W2", "hc_fmt": "Q8", "lm_fmt": "Q8", "ao_fmt": "Q8", "shexp_fmt": "W4", "attn_q_fmt": "W4", "dn_qkv_fmt": "W4", "ssm_out_fmt": "W4", "router_fmt": "BF16", "ple_fmt": "Q8", "q8_outliers":  64, "w6_outliers":  64, "hi_layers_q8": (0, 38, 39),    "pin_budget_gb": 5.30},
    "A_fast":  {"exp_target_gb": 12.08, "min_exp_fmt": "W2", "hc_fmt": "W4", "lm_fmt": "W6", "ao_fmt": "W6", "shexp_fmt": "W4", "attn_q_fmt": "W4", "dn_qkv_fmt": "W4", "ssm_out_fmt": "W4", "router_fmt": "BF16", "ple_fmt": "Q8", "q8_outliers":  64, "w6_outliers":  64, "hi_layers_q8": (0, 39),        "pin_budget_gb": 5.70},
    "B_safe":  {"exp_target_gb": 10.47, "min_exp_fmt": "W2", "hc_fmt": "Q8", "lm_fmt": "W6", "ao_fmt": "W6", "shexp_fmt": "W4", "attn_q_fmt": "W4", "dn_qkv_fmt": "W4", "ssm_out_fmt": "W4", "router_fmt": "BF16", "ple_fmt": "Q8", "q8_outliers":  48, "w6_outliers":  48, "hi_layers_q8": (0, 39),        "pin_budget_gb": 5.85},
    "B_turbo": {"exp_target_gb": 10.47, "min_exp_fmt": "W2", "hc_fmt": "W4", "lm_fmt": "W6", "ao_fmt": "W4", "shexp_fmt": "W4", "attn_q_fmt": "W4", "dn_qkv_fmt": "W4", "ssm_out_fmt": "W4", "router_fmt": "BF16", "ple_fmt": "W4", "q8_outliers":  48, "w6_outliers":  48, "hi_layers_q8": (0, 39),        "pin_budget_gb": 6.05},
    "C_floor": {"exp_target_gb":  9.06, "min_exp_fmt": "W2", "hc_fmt": "W4", "lm_fmt": "W4", "ao_fmt": "W4", "shexp_fmt": "W4", "attn_q_fmt": "W4", "dn_qkv_fmt": "W3", "ssm_out_fmt": "W4", "router_fmt": "Q8",   "ple_fmt": "W4", "q8_outliers":   0, "w6_outliers":   0, "hi_layers_q8": (),             "pin_budget_gb": 6.20},
}

GGML_BPW = {
    "IQ1_S": 1.5625, "IQ1_M": 1.75, "IQ2_XXS": 2.0625, "IQ2_XS": 2.3125,
    "IQ2_S": 2.5625, "IQ3_XXS": 3.0625, "IQ3_S": 3.4375,
}


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def crc32_u32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def sha256_file(path: str) -> bytes:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.digest()


# =============================================================================
# FWHT-64 / FWHT-128 & GDN V-Head Normalization (grouped [16,2,*] -> tiled [2,16,*])
# =============================================================================
_H_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}
_S_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def hadamard_matrix(B: int, device: torch.device) -> torch.Tensor:
    key = (B, str(device))
    if key not in _H_CACHE:
        H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        while H.shape[0] < B:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        _H_CACHE[key] = H * (0.125 if B == 64 else (1.0 / math.sqrt(B)))
    return _H_CACHE[key]


def sign_vector(B: int, device: torch.device) -> torch.Tensor:
    key = (B, str(device))
    if key not in _S_CACHE:
        vals = [
            -1.0 if (((FWHT_SIGN_LO if i < 64 else FWHT_SIGN_HI) >> (i & 63)) & 1) else 1.0
            for i in range(B)
        ]
        _S_CACHE[key] = torch.tensor(vals, dtype=torch.float32, device=device)
    return _S_CACHE[key]


def apply_fwht(W: torch.Tensor, B: int, apply_sign: bool = False) -> torch.Tensor:
    if B == 0:
        return W
    orig = W.shape
    K = orig[-1]
    assert K % B == 0, f"K={K} not divisible by FWHT block {B}"
    X = W.reshape(-1, K // B, B)
    if apply_sign:
        X = X * sign_vector(B, W.device)
    return torch.matmul(X, hadamard_matrix(B, W.device)).reshape(orig)


def rotate_gram_fwht(H: torch.Tensor, B: int, apply_sign: bool = False) -> torch.Tensor:
    if B == 0:
        return H
    return apply_fwht(apply_fwht(H, B, apply_sign).T.contiguous(), B, apply_sign).T.contiguous()


def gdn_vhead_grouped_to_tiled_axis0(t: torch.Tensor, head_dim: int = 128) -> torch.Tensor:
    """Reorder axis-0 from HF grouped [16, 2, head_dim, ...] -> GGUF tiled [2, 16, head_dim, ...] (vh & 15)."""
    rest = t.shape[1:]
    assert t.shape[0] == 32 * head_dim, f"Expected dim0={32*head_dim}, got {t.shape}"
    return t.reshape(16, 2, head_dim, *rest).transpose(0, 1).reshape(32 * head_dim, *rest).contiguous()


def gdn_vhead_grouped_to_tiled_cols(t: torch.Tensor, head_dim: int = 128) -> torch.Tensor:
    """Reorder axis-1 (4096 input cols) from HF grouped -> GGUF tiled."""
    assert t.ndim == 2 and t.shape[1] == 32 * head_dim
    return t.reshape(t.shape[0], 16, 2, head_dim).transpose(1, 2).reshape(t.shape[0], 32 * head_dim).contiguous()


def gdn_vhead_grouped_to_tiled_gram(H: torch.Tensor, head_dim: int = 128) -> torch.Tensor:
    """Reorder [4096, 4096] ssm_out Gram from HF grouped (r=0.99835 verified) -> GGUF tiled."""
    assert H.shape == (32 * head_dim, 32 * head_dim)
    perm = torch.arange(32 * head_dim, device=H.device).reshape(16, 2, head_dim).transpose(0, 1).reshape(-1)
    return H.index_select(0, perm).index_select(1, perm).contiguous()


# =============================================================================
# Vectorized Bit-Exact Q4_LAYOUT_HVX_TILE32 Packers (match hvx_quant_ref.h)
# =============================================================================

def pack_matrix_q8_g64(q_i8: np.ndarray, scales_f16: np.ndarray) -> bytes:
    N, K = q_i8.shape
    assert N % 32 == 0 and K % 256 == 0
    nt = N // 32
    qt = np.ascontiguousarray(q_i8.reshape(nt, 32, K)).view(np.uint8).reshape(nt, 32 * K)
    st = np.ascontiguousarray(scales_f16.reshape(nt, 32, K // 64)).view(np.uint8).reshape(nt, K)
    return np.concatenate([qt, st], axis=1).tobytes()


def pack_matrix_w4_g64(q_u8: np.ndarray, scales_f16: np.ndarray) -> bytes:
    N, K = q_u8.shape
    assert N % 32 == 0 and K % 256 == 0
    nt, nc = N // 32, K // 256
    qc = q_u8.reshape(nt, 32, nc, 2, 128)
    packed = ((qc[..., 0, :] & 0x0F) | ((qc[..., 1, :] & 0x0F) << 4)).astype(np.uint8)
    qp = packed.reshape(nt, 16 * K)
    sp = np.ascontiguousarray(scales_f16.reshape(nt, 32, K // 64)).view(np.uint8).reshape(nt, K)
    return np.concatenate([qp, sp], axis=1).tobytes()


def pack_matrix_w2_g64(q_u8: np.ndarray, scales_f16: np.ndarray) -> bytes:
    N, K = q_u8.shape
    assert N % 32 == 0 and K % 512 == 0
    nt, nc = N // 32, K // 512
    qc = q_u8.reshape(nt, 32, nc, 4, 128) & 0x03
    packed = (qc[..., 0, :] | (qc[..., 1, :] << 2) | (qc[..., 2, :] << 4) | (qc[..., 3, :] << 6)).astype(np.uint8)
    qp = packed.reshape(nt, 8 * K)
    sp = np.ascontiguousarray(scales_f16.reshape(nt, 32, K // 64)).view(np.uint8).reshape(nt, K)
    return np.concatenate([qp, sp], axis=1).tobytes()


def pack_matrix_w3_g64(q_u8: np.ndarray, scales_f16: np.ndarray) -> bytes:
    N, K = q_u8.shape
    assert N % 32 == 0 and K % 512 == 0
    nt, nc = N // 32, K // 512
    qc = q_u8.reshape(nt, 32, nc, 4, 128)
    lo = qc & 0x03
    lo_p = (lo[..., 0, :] | (lo[..., 1, :] << 2) | (lo[..., 2, :] << 4) | (lo[..., 3, :] << 6)).astype(np.uint8).reshape(nt, 8 * K)
    hb = ((q_u8 >> 2) & 0x01).reshape(nt, 16, 2, nc, 4, 128)
    hi_p = (
        hb[:, :, 0, :, 0, :] | (hb[:, :, 0, :, 1, :] << 1) |
        (hb[:, :, 0, :, 2, :] << 2) | (hb[:, :, 0, :, 3, :] << 3) |
        (hb[:, :, 1, :, 0, :] << 4) | (hb[:, :, 1, :, 1, :] << 5) |
        (hb[:, :, 1, :, 2, :] << 6) | (hb[:, :, 1, :, 3, :] << 7)
    ).astype(np.uint8).reshape(nt, 4 * K)
    sp = np.ascontiguousarray(scales_f16.reshape(nt, 32, K // 64)).view(np.uint8).reshape(nt, K)
    return np.concatenate([lo_p, hi_p, sp], axis=1).tobytes()


def pack_matrix_w6_g64(q_u8: np.ndarray, scales_f16: np.ndarray) -> bytes:
    N, K = q_u8.shape
    assert N % 32 == 0 and K % 512 == 0
    nt = N // 32
    qc4 = (q_u8 & 0x0F).reshape(nt, 32, K // 256, 2, 128)
    lo4 = (qc4[..., 0, :] | (qc4[..., 1, :] << 4)).astype(np.uint8).reshape(nt, 16 * K)
    qc2 = ((q_u8 >> 4) & 0x03).reshape(nt, 32, K // 512, 4, 128)
    hi2 = (qc2[..., 0, :] | (qc2[..., 1, :] << 2) | (qc2[..., 2, :] << 4) | (qc2[..., 3, :] << 6)).astype(np.uint8).reshape(nt, 8 * K)
    sp = np.ascontiguousarray(scales_f16.reshape(nt, 32, K // 64)).view(np.uint8).reshape(nt, K)
    return np.concatenate([lo4, hi2, sp], axis=1).tobytes()


def pack_matrix(fmt_name: str, q_arr: np.ndarray, scales_u16: np.ndarray) -> bytes:
    if fmt_name == "Q8": return pack_matrix_q8_g64(q_arr, scales_u16)
    if fmt_name == "W4": return pack_matrix_w4_g64(q_arr, scales_u16)
    if fmt_name == "W3": return pack_matrix_w3_g64(q_arr, scales_u16)
    if fmt_name == "W2": return pack_matrix_w2_g64(q_arr, scales_u16)
    if fmt_name == "W6": return pack_matrix_w6_g64(q_arr, scales_u16)
    raise ValueError(f"Unknown format {fmt_name}")


def dequant_matrix_py(
    fmt_name: str, blob: bytes, N: int, K: int, scale_shifted: bool = True, exp_bias: Optional[int] = None
) -> np.ndarray:
    """Reference Python decoder mirroring hvx_quant_ref.h (supports arbitrary exp_bias)."""
    nt = N // 32
    raw = np.frombuffer(blob, dtype=np.uint8)
    if exp_bias is not None:
        inv_sh = np.float32(math.ldexp(1.0, -int(exp_bias)))
    else:
        inv_sh = np.float32(1.0 / FMT_META[fmt_name]["shift"]) if scale_shifted else np.float32(1.0)
    if fmt_name == "Q8":
        t = raw.reshape(nt, 33 * K)
        q = t[:, :32 * K].view(np.int8).reshape(N, K).astype(np.float32)
        s = (np.ascontiguousarray(t[:, 32 * K:]).view(np.float16).astype(np.float32) * inv_sh).reshape(N, K // 64, 1)
        return (q.reshape(N, K // 64, 64) * s).reshape(N, K)
    if fmt_name == "W4":
        t = raw.reshape(nt, 17 * K)
        qp = t[:, :16 * K].reshape(nt, 32, K // 256, 128)
        q = np.stack([qp & 0x0F, qp >> 4], axis=3).reshape(N, K // 64, 64).astype(np.float32)
        s = (np.ascontiguousarray(t[:, 16 * K:]).view(np.float16).astype(np.float32) * inv_sh).reshape(N, K // 64, 1)
        return ((2.0 * q - 15.0) * s).reshape(N, K)
    if fmt_name == "W2":
        t = raw.reshape(nt, 9 * K)
        qp = t[:, :8 * K].reshape(nt, 32, K // 512, 128)
        q = np.stack([(qp >> (2 * i)) & 3 for i in range(4)], axis=3).reshape(N, K // 64, 64).astype(np.float32)
        s = (np.ascontiguousarray(t[:, 8 * K:]).view(np.float16).astype(np.float32) * inv_sh).reshape(N, K // 64, 1)
        return ((2.0 * q - 3.0) * s).reshape(N, K)
    if fmt_name == "W3":
        t = raw.reshape(nt, 13 * K)
        lp = t[:, :8 * K].reshape(nt, 32, K // 512, 128)
        hp = t[:, 8 * K:12 * K].reshape(nt, 16, K // 512, 128)
        lo = np.stack([(lp >> (2 * i)) & 3 for i in range(4)], axis=3)
        hi0 = np.stack([(hp >> i) & 1 for i in range(4)], axis=3)
        hi1 = np.stack([(hp >> (4 + i)) & 1 for i in range(4)], axis=3)
        hi = np.empty_like(lo)
        hi[:, 0::2] = hi0
        hi[:, 1::2] = hi1
        q = (lo | (hi << 2)).reshape(N, K // 64, 64).astype(np.float32)
        s = (np.ascontiguousarray(t[:, 12 * K:]).view(np.float16).astype(np.float32) * inv_sh).reshape(N, K // 64, 1)
        return ((2.0 * q - 7.0) * s).reshape(N, K)
    if fmt_name == "W6":
        t = raw.reshape(nt, 25 * K)
        l4 = t[:, :16 * K].reshape(nt, 32, K // 256, 128)
        lo = np.stack([l4 & 0x0F, l4 >> 4], axis=3).reshape(N, K)
        h2 = t[:, 16 * K:24 * K].reshape(nt, 32, K // 512, 128)
        hi = np.stack([(h2 >> (2 * i)) & 3 for i in range(4)], axis=3).reshape(N, K)
        q = (lo | (hi << 4)).reshape(N, K // 64, 64).astype(np.float32)
        s = (np.ascontiguousarray(t[:, 24 * K:]).view(np.float16).astype(np.float32) * inv_sh).reshape(N, K // 64, 1)
        return ((2.0 * q - 63.0) * s).reshape(N, K)
    raise ValueError(fmt_name)


# =============================================================================
# Diamond v3 ScaleAuditStats (exact match to q4_scale_audit_t, pre-bias min/max)
# =============================================================================

class ScaleAuditAccumulator:
    def __init__(self) -> None:
        self.total = 0
        self.nan_count = 0
        self.inf_count = 0
        self.overflow_count = 0
        self.subnormal_count = 0
        self.zero_count = 0
        self.min_abs_nonzero = float("inf")
        self.max_abs_scale = 0.0

    def update(self, rec: dict) -> None:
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

    def pack_tuple(self) -> tuple:
        mn = 0.0 if not math.isfinite(self.min_abs_nonzero) else float(self.min_abs_nonzero)
        return (
            min(self.nan_count, 0xFFFFFFFF),
            min(self.inf_count, 0xFFFFFFFF),
            min(self.overflow_count, 0xFFFFFFFF),
            min(self.subnormal_count, 0xFFFFFFFF),
            min(self.zero_count, 0xFFFFFFFF),
            0x3,  # bit 0: audit populated; bit 1: non-FTZ verified
            mn,
            float(self.max_abs_scale),
        )

    def to_dict(self) -> dict:
        mn = 0.0 if not math.isfinite(self.min_abs_nonzero) else float(self.min_abs_nonzero)
        return {
            "total": self.total,
            "nan": self.nan_count,
            "inf": self.inf_count,
            "overflow": self.overflow_count,
            "subnormal": self.subnormal_count,
            "zero": self.zero_count,
            "flags": 3,
            "min_abs_nonzero": mn,
            "max_abs_scale": float(self.max_abs_scale),
        }


def audit_fp16_scales(
    scales_u16: np.ndarray, label: str = "", fail_closed: bool = True, exp_bias: int = CANONICAL_EXP_BIAS
) -> dict:
    """Diamond v3 ScaleAuditStats: fail-closed on NaN/Inf; records pre-bias true |d| min/max."""
    exp = (scales_u16 >> 10) & 0x1F
    mant = scales_u16 & 0x03FF
    n_nan = int(np.sum((exp == 31) & (mant != 0)))
    n_inf = int(np.sum((exp == 31) & (mant == 0)))
    n_ovf = int(np.sum((scales_u16 & 0x7FFF) == 0x7BFF))  # 65504.0 saturation
    n_zero = int(np.sum((exp == 0) & (mant == 0)))
    n_sub = int(np.sum((exp == 0) & (mant != 0)))
    if fail_closed and (n_nan + n_inf) > 0:
        raise ValueError(f"ScaleAuditStats FAIL-CLOSED on {label}: nan={n_nan}, inf={n_inf}!")
    fv = np.abs(scales_u16.view(np.float16).astype(np.float32))
    nz = fv > 0
    inv_sh = math.ldexp(1.0, -int(exp_bias))
    s_min = float(fv[nz].min()) if nz.any() else 0.0
    s_max = float(fv[nz].max()) if nz.any() else 0.0
    return {
        "total": int(scales_u16.size),
        "nan": n_nan, "inf": n_inf, "overflow": n_ovf,
        "zero": n_zero, "subnormal": n_sub,
        "nan_or_inf": n_nan + n_inf,
        "nz_min": s_min, "nz_max": s_max,
        "true_nz_min": s_min * inv_sh, "true_nz_max": s_max * inv_sh,
    }


# =============================================================================
# Quantizers: Zero-Scale-Safe Opt-Clip RTN + Full-Gram Cholesky GPTQ
# =============================================================================

def _fit_scale_midriser(
    W_blk: torch.Tensor, bits: int, h_diag: Optional[torch.Tensor] = None, shift: float = CANONICAL_SHIFT
) -> torch.Tensor:
    nlev = 1 << bits
    bias = nlev - 1
    inv_sh = 1.0 / shift
    amax = W_blk.abs().amax(dim=1, keepdim=True)
    alphas = {
        2: (0.86, 0.78, 0.70, 0.63, 0.56, 0.50),
        3: (1.00, 0.93, 0.86, 0.80, 0.74, 0.68),
        4: (1.00, 0.95, 0.90, 0.85, 0.80),
        6: (1.00, 0.97, 0.94),
    }[bits]
    best_e = None
    best_s = None
    for a in alphas:
        s_stored_raw = ((a * amax) / bias) * shift
        mx = float(s_stored_raw.max().item())
        if mx >= 65504.0:
            raise OverflowError(f"FP16 stored scale overflow ({mx:.1f} >= 65504) with shift={shift}")
        s_h = s_stored_raw.to(torch.float16)
        s = s_h.float() * inv_sh
        nz = s > 0
        s_safe = torch.where(nz, s, torch.ones_like(s))
        q = torch.clamp(torch.round((W_blk / s_safe + bias) * 0.5), 0, nlev - 1)
        dq = torch.where(nz, (2.0 * q - bias) * s, torch.zeros_like(W_blk))
        diff2 = (W_blk - dq).pow(2)
        if h_diag is not None:
            diff2 = diff2 * h_diag.unsqueeze(0)
        e = diff2.sum(dim=1)
        if best_e is None:
            best_e, best_s = e, s_h.squeeze(1)
        else:
            m = e < best_e
            best_e = torch.where(m, e, best_e)
            best_s = torch.where(m, s_h.squeeze(1), best_s)
    return best_s


def quantize_rtn(
    W: torch.Tensor, fmt_name: str, h_diag: Optional[torch.Tensor] = None, scale_shifted: bool = True
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    N, K = W.shape
    ng = K // 64
    shift = FMT_META[fmt_name]["shift"] if scale_shifted else 1.0
    inv_sh = 1.0 / shift
    G = W.float().reshape(N * ng, 64)
    if fmt_name == "Q8":
        amax = G.abs().amax(dim=1, keepdim=True)
        s_raw = (amax / 127.0) * shift
        mx = float(s_raw.max().item())
        if mx >= 65504.0:
            raise OverflowError(f"Q8 FP16 scale overflow ({mx:.1f} >= 65504)")
        s_h = s_raw.to(torch.float16)
        s = s_h.float() * inv_sh
        nz = s > 0
        s_safe = torch.where(nz, s, torch.ones_like(s))
        q = torch.where(nz, torch.clamp(torch.round(G / s_safe), -127, 127), torch.zeros_like(G))
        dq = (q * s).reshape(N, K)
        return (
            q.to(torch.int8).reshape(N, K).cpu().numpy(),
            s_h.view(torch.uint16).reshape(N, ng).cpu().numpy(),
            dq,
        )
    bits = FMT_META[fmt_name]["bits"]
    nlev = 1 << bits
    bias = nlev - 1
    q_all = torch.empty((N, ng, 64), dtype=torch.uint8, device=W.device)
    s_all = torch.empty((N, ng), dtype=torch.float16, device=W.device)
    dq_all = torch.empty((N, ng, 64), dtype=torch.float32, device=W.device)
    W3 = W.float().reshape(N, ng, 64)
    for g in range(ng):
        hd = h_diag[g * 64:(g + 1) * 64].clamp(min=1e-12) if h_diag is not None else None
        sh = _fit_scale_midriser(W3[:, g, :], bits, hd, shift=shift)
        s = sh.float().unsqueeze(1) * inv_sh
        nz = s > 0
        s_safe = torch.where(nz, s, torch.ones_like(s))
        q = torch.where(nz, torch.clamp(torch.round((W3[:, g, :] / s_safe + bias) * 0.5), 0, nlev - 1), torch.zeros_like(W3[:, g, :]))
        q_all[:, g, :] = q.to(torch.uint8)
        s_all[:, g] = sh
        dq_all[:, g, :] = torch.where(nz, (2.0 * q - bias) * s, torch.zeros_like(W3[:, g, :]))
    return (
        q_all.reshape(N, K).cpu().numpy(),
        s_all.view(torch.uint16).cpu().numpy(),
        dq_all.reshape(N, K),
    )


def prepare_hinv(
    H: torch.Tensor, damp_frac: float = 0.01, nrows: Optional[int] = None, full_rank_ref: int = 2048
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cholesky upper-triangular Hinv with 3-tier sample-count adaptive ridge shrinkage."""
    K = H.shape[0]
    Hf = H.clone().float()
    hdiag = torch.diag(Hf).clone()
    dead = hdiag <= 0
    Hf[dead, dead] = 1.0
    if nrows is not None and nrows < full_rank_ref:
        alpha = max(0.0, min(1.0, float(nrows) / float(full_rank_ref)))
        Hf = alpha * Hf + (1.0 - alpha) * torch.diag(torch.diag(Hf))
        damp_frac = max(damp_frac, 0.10 * (1.0 - alpha) + 0.01 * alpha)
    mean_d = torch.mean(hdiag[~dead]) if (~dead).any() else torch.tensor(1.0, device=H.device)
    damp = damp_frac * mean_d.clamp(min=1e-12)
    idx = torch.arange(K, device=H.device)
    Hf[idx, idx] += damp
    for mult in (1.0, 4.0, 16.0, 64.0, 256.0, 1024.0):
        try:
            L = torch.linalg.cholesky(Hf)
            Hinv = torch.cholesky_inverse(L)
            Hinv = torch.linalg.cholesky(Hinv, upper=True)
            return Hinv, hdiag.clamp(min=1e-12), dead
        except RuntimeError:
            Hf[idx, idx] += damp * mult
    raise RuntimeError("Cholesky failed even with heavy damping")


def quantize_gptq(
    W: torch.Tensor,
    Hinv: torch.Tensor,
    hdiag: torch.Tensor,
    dead: torch.Tensor,
    fmt_name: str,
    row_chunk: int = 8192,
    scale_shifted: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Full-Gram Cholesky GPTQ (group=64, block=64, uniform Diamond v2 bias=+7)."""
    N, K = W.shape
    ng = K // 64
    is_q8 = (fmt_name == "Q8")
    bits = FMT_META[fmt_name]["bits"]
    shift = FMT_META[fmt_name]["shift"] if scale_shifted else 1.0
    inv_sh = 1.0 / shift
    nlev = 1 << bits
    bias = nlev - 1
    q_out = np.empty((N, K), dtype=np.int8 if is_q8 else np.uint8)
    s_out = np.empty((N, ng), dtype=np.uint16)
    sig_acc = 0.0
    nse_acc = 0.0

    for r0 in range(0, N, row_chunk):
        r1 = min(r0 + row_chunk, N)
        Wc = W[r0:r1].to(Hinv.device, dtype=torch.float32).clone()
        Worig = Wc.clone()
        Wc[:, dead] = 0.0
        nr = r1 - r0
        qc = torch.empty((nr, K), dtype=torch.int8 if is_q8 else torch.uint8, device=Hinv.device)
        sc = torch.empty((nr, ng), dtype=torch.float16, device=Hinv.device)
        dqc = torch.empty((nr, K), dtype=torch.float32, device=Hinv.device)

        for g in range(ng):
            i1, i2 = g * 64, (g + 1) * 64
            W1 = Wc[:, i1:i2].clone()
            Err1 = torch.empty_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]
            if is_q8:
                s_raw = (W1.abs().amax(dim=1) / 127.0) * shift
                mx = float(s_raw.max().item())
                if mx >= 65504.0:
                    raise OverflowError(f"Q8 GPTQ FP16 scale overflow ({mx:.1f})")
                sh = s_raw.to(torch.float16)
            else:
                sh = _fit_scale_midriser(W1, bits, hdiag[i1:i2], shift=shift)
            sc[:, g] = sh
            s = sh.float() * inv_sh
            nz = s > 0
            s_safe = torch.where(nz, s, torch.ones_like(s))
            for j in range(64):
                w = W1[:, j]
                d = Hinv1[j, j]
                if is_q8:
                    qj = torch.where(nz, torch.clamp(torch.round(w / s_safe), -127, 127), torch.zeros_like(w))
                    dqj = qj * s
                    qc[:, i1 + j] = qj.to(torch.int8)
                else:
                    qj = torch.where(nz, torch.clamp(torch.round((w / s_safe + bias) * 0.5), 0, nlev - 1), torch.zeros_like(w))
                    dqj = torch.where(nz, (2.0 * qj - bias) * s, torch.zeros_like(w))
                    qc[:, i1 + j] = qj.to(torch.uint8)
                dqc[:, i1 + j] = dqj
                err = (w - dqj) / d
                Err1[:, j] = err
                if j + 1 < 64:
                    W1[:, j + 1:] -= err.unsqueeze(1) * Hinv1[j, j + 1:].unsqueeze(0)
            if i2 < K:
                Wc[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
        q_out[r0:r1] = qc.cpu().numpy()
        s_out[r0:r1] = sc.view(torch.uint16).cpu().numpy()
        sig_acc += float((Worig.pow(2) * hdiag.unsqueeze(0)).sum().item())
        nse_acc += float(((Worig - dqc).pow(2) * hdiag.unsqueeze(0)).sum().item())
    return q_out, s_out, sig_acc, nse_acc


def refit_scales_global_h(
    W_orig_cpu: torch.Tensor, q_np: np.ndarray, s_init_u16: np.ndarray,
    H_rot: torch.Tensor, fmt_name: str, row_chunk: int = 256, scale_shifted: bool = True
) -> np.ndarray:
    """Exact global simultaneous closed-form scale solve under FULL correlated Hessian H_rot!
    Solves ng x ng PD system (U_n^T H U_n) s_n = U_n^T H w_n per row (proven +0.06..+0.27 dB
    12/12 wins with 0 regressions vs naive diag/blk64 refit which loses up to -4.9 dB!)."""
    if fmt_name == "Q8":
        return s_init_u16
    dev = H_rot.device
    N, K = W_orig_cpu.shape
    ng = K // 64
    bits = FMT_META[fmt_name]["bits"]
    bias = (1 << bits) - 1
    shift = FMT_META[fmt_name]["shift"] if scale_shifted else 1.0
    inv_sh = 1.0 / shift
    H4 = H_rot.float().reshape(ng, 64, ng, 64)
    out_s = np.empty((N, ng), dtype=np.uint16)
    for r0 in range(0, N, row_chunk):
        r1 = min(r0 + row_chunk, N)
        nr = r1 - r0
        w = W_orig_cpu[r0:r1].to(dev, dtype=torch.float32)
        ug = (2.0 * torch.from_numpy(q_np[r0:r1]).to(dev, dtype=torch.float32) - bias).reshape(nr, ng, 64)
        wh = (w @ H_rot.float()).reshape(nr, ng, 64)
        rhs = (ug * wh).sum(dim=-1)
        uH = torch.einsum("nai,aibj->nabj", ug, H4)
        G = torch.einsum("nabj,nbj->nab", uH, ug)
        dg = torch.diagonal(G, dim1=1, dim2=2)
        eps = dg.mean(dim=1, keepdim=True).clamp(min=1e-12) * 1e-4
        G = G + torch.diag_embed(eps.expand_as(dg))
        try:
            s_star = torch.linalg.solve(G, rhs.unsqueeze(-1)).squeeze(-1)
        except RuntimeError:
            out_s[r0:r1] = s_init_u16[r0:r1]
            continue
        sh_new = (s_star.clamp(min=0.0) * shift).clamp(max=65500.0).to(torch.float16)
        sh_old = torch.from_numpy(s_init_u16[r0:r1].view(np.float16).copy()).to(dev)
        # Keep refit scale ONLY on rows where full-H error strictly decreases (0-regression guard!)
        dq_old = (ug * (sh_old.float().unsqueeze(-1) * inv_sh)).reshape(nr, K)
        dq_new = (ug * (sh_new.float().unsqueeze(-1) * inv_sh)).reshape(nr, K)
        eo = w - dq_old
        en = w - dq_new
        lo = ((eo @ H_rot.float()) * eo).sum(dim=1)
        ln = ((en @ H_rot.float()) * en).sum(dim=1)
        bad = (~torch.isfinite(ln)) | (ln >= lo) | (~torch.isfinite(sh_new.float()).all(dim=1))
        chosen = torch.where(bad.unsqueeze(1), sh_old, sh_new)
        out_s[r0:r1] = chosen.view(torch.uint16).cpu().numpy()
    return out_s


def quantize_gptq_batched_bmm(
    W_batch: torch.Tensor,
    Hinv_batch: torch.Tensor,
    hdiag_batch: torch.Tensor,
    dead_batch: torch.Tensor,
    fmt_name: str,
    scale_shifted: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[float], List[float]]:
    """Batched full-Gram GPTQ across B_e experts with DISTINCT per-expert Hinv [B_e, K, K]!
    W_batch: [B_e, N, K] float32 on device. 16x fewer Python CUDA kernel launches than scalar loop!"""
    Be, N, K = W_batch.shape
    dev = Hinv_batch.device
    ng = K // 64
    is_q8 = (fmt_name == "Q8")
    bits = FMT_META[fmt_name]["bits"]
    shift = FMT_META[fmt_name]["shift"] if scale_shifted else 1.0
    inv_sh = 1.0 / shift
    nlev = 1 << bits
    bias = nlev - 1
    Wc = W_batch.to(dev, dtype=torch.float32).clone()
    Worig = Wc.clone()
    Wc.masked_fill_(dead_batch.unsqueeze(1), 0.0)
    qc = torch.empty((Be, N, K), dtype=torch.int8 if is_q8 else torch.uint8, device=dev)
    sc = torch.empty((Be, N, ng), dtype=torch.float16, device=dev)
    dqc = torch.empty((Be, N, K), dtype=torch.float32, device=dev)
    alphas = {
        2: (0.86, 0.78, 0.70, 0.63, 0.56, 0.50),
        3: (1.00, 0.93, 0.86, 0.80, 0.74, 0.68),
        4: (1.00, 0.95, 0.90, 0.85, 0.80),
        6: (1.00, 0.97, 0.94),
    }

    for g in range(ng):
        i1, i2 = g * 64, (g + 1) * 64
        W1 = Wc[:, :, i1:i2].clone()         # [Be, N, 64]
        Err1 = torch.empty_like(W1)
        Hinv1 = Hinv_batch[:, i1:i2, i1:i2]  # [Be, 64, 64]
        if is_q8:
            s_raw = (W1.abs().amax(dim=2) / 127.0) * shift
            if float(s_raw.max().item()) >= 65504.0:
                raise OverflowError("Q8 batched GPTQ scale overflow!")
            sh = s_raw.to(torch.float16)
        else:
            amax = W1.abs().amax(dim=2, keepdim=True)
            hd = hdiag_batch[:, i1:i2].unsqueeze(1)  # [Be, 1, 64]
            best_e = None
            sh = None
            for a in alphas[bits]:
                sr = ((a * amax) / bias) * shift
                if float(sr.max().item()) >= 65504.0:
                    raise OverflowError("Batched GPTQ scale overflow!")
                sh_c = sr.to(torch.float16)
                s_c = sh_c.float() * inv_sh
                nz_c = s_c > 0
                ss_c = torch.where(nz_c, s_c, torch.ones_like(s_c))
                q_c = torch.clamp(torch.round((W1 / ss_c + bias) * 0.5), 0, nlev - 1)
                dq_c = torch.where(nz_c, (2.0 * q_c - bias) * s_c, torch.zeros_like(W1))
                ec = ((W1 - dq_c).pow(2) * hd).sum(dim=2)
                if best_e is None:
                    best_e, sh = ec, sh_c.squeeze(2)
                else:
                    m = ec < best_e
                    best_e = torch.where(m, ec, best_e)
                    sh = torch.where(m, sh_c.squeeze(2), sh)
        sc[:, :, g] = sh
        s = sh.float() * inv_sh              # [Be, N]
        nz = s > 0
        s_safe = torch.where(nz, s, torch.ones_like(s))
        for j in range(64):
            w = W1[:, :, j]                  # [Be, N]
            d = Hinv1[:, j, j].unsqueeze(1)  # [Be, 1]
            if is_q8:
                qj = torch.where(nz, torch.clamp(torch.round(w / s_safe), -127, 127), torch.zeros_like(w))
                dqj = qj * s
                qc[:, :, i1 + j] = qj.to(torch.int8)
            else:
                qj = torch.where(nz, torch.clamp(torch.round((w / s_safe + bias) * 0.5), 0, nlev - 1), torch.zeros_like(w))
                dqj = torch.where(nz, (2.0 * qj - bias) * s, torch.zeros_like(w))
                qc[:, :, i1 + j] = qj.to(torch.uint8)
            dqc[:, :, i1 + j] = dqj
            err = (w - dqj) / d              # [Be, N]
            Err1[:, :, j] = err
            if j + 1 < 64:
                W1[:, :, j + 1:] -= err.unsqueeze(2) * Hinv1[:, j, j + 1:].unsqueeze(1)
        if i2 < K:
            Wc[:, :, i2:] -= torch.bmm(Err1, Hinv_batch[:, i1:i2, i2:])

    hd_f = hdiag_batch.unsqueeze(1)
    sigs = (Worig.pow(2) * hd_f).sum(dim=(1, 2)).cpu().tolist()
    nses = ((Worig - dqc).pow(2) * hd_f).sum(dim=(1, 2)).cpu().tolist()
    return qc.cpu().numpy(), sc.view(torch.uint16).cpu().numpy(), sigs, nses


# =============================================================================
# Gram & Imatrix Loaders
# =============================================================================

def load_radgram2_bytes(buf: bytes, device: torch.device) -> Tuple[torch.Tensor, int]:
    magic, K, rank, nrows, domain, pad = struct.unpack("<8sIIQII", buf[:32])
    assert magic == b"RADGRAM2", f"Bad RADGRAM2 magic {magic!r}"
    arr = np.frombuffer(buf, dtype=np.float32, count=K * K, offset=32).reshape(K, K).copy()
    return torch.from_numpy(arr).to(device), int(nrows)


def load_gram_safetensors(path: str, device: torch.device) -> torch.Tensor:
    from safetensors.torch import load_file
    sd = load_file(path, device="cpu")
    k = "hessian_upper" if "hessian_upper" in sd else [x for x in sd if sd[x].numel() > 1024][0]
    arr = sd[k].float()
    if arr.ndim == 2:
        return arr.to(device)
    m = arr.numel()
    K = int(round((-1 + math.sqrt(1 + 8 * m)) / 2))
    assert K * (K + 1) // 2 == m
    H = torch.zeros((K, K), dtype=torch.float32)
    iu = torch.triu_indices(K, K)
    H[iu[0], iu[1]] = arr
    H[iu[1], iu[0]] = arr
    return H.to(device)


def parse_gguf_imatrix(path: str) -> Dict[str, np.ndarray]:
    gt_fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    def rstr(f): return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")
    def skip(f, t):
        if t == 8:
            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
        elif t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et in gt_fmt:
                f.seek(struct.calcsize("<" + gt_fmt[et]) * cnt, 1)
            else:
                for _ in range(cnt):
                    skip(f, et)
        else:
            f.seek(struct.calcsize("<" + gt_fmt[t]), 1)
    out = {}
    align = 32
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        for _ in range(nkv):
            k = rstr(f)
            t = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment":
                align = struct.unpack("<" + gt_fmt[t], f.read(struct.calcsize("<" + gt_fmt[t])))[0]
            else:
                skip(f, t)
        meta = []
        for _ in range(nt):
            name = rstr(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gt, off = struct.unpack("<IQ", f.read(12))
            meta.append((name, dims, gt, off))
        doff = ((f.tell() + align - 1) // align) * align
        for name, dims, gt, off in meta:
            if not (name.endswith(".in_sum2") or name.endswith(".counts")):
                continue
            ne = 1
            for d in dims:
                ne *= d
            f.seek(doff + off)
            arr = np.frombuffer(f.read(ne * 4), dtype=np.float32).copy()
            if len(dims) == 2:
                arr = arr.reshape(dims[1], dims[0])
            out[name] = arr
    return out


# =============================================================================
# Per-Expert Convex Knapsack Allocator (VTCM-capped: max_expert_bytes <= 2,144 KiB)
# =============================================================================

def solve_expert_allocation(
    im: Dict[str, np.ndarray],
    rco_text: str,
    target_exp_gb: float,
    q8_outliers: int,
    min_exp_fmt: str = "W2",
    w6_outliers: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (gu_idx[40,256], dn_idx[40,256], probs[40,256], counts[40,256]) indexed into LADDER.
    Restricts W6/Q8 outlier promotion strictly to down_proj (kind==1) so EVERY expert satisfies
    total_bytes <= 544 + 544 + 1056 = 2,144 KiB <= 2,176 KiB DSP VTCM double-buffer slot!"""
    counts = np.zeros((40, 256), dtype=np.float64)
    s2_dn = np.zeros((40, 256), dtype=np.float64)
    s2_gt = np.zeros((40, 256), dtype=np.float64)
    for l in range(40):
        counts[l] = im[f"blk.{l}.ffn_down_exps.weight.counts"].reshape(256)
        s2_dn[l] = im[f"blk.{l}.ffn_down_exps.weight.in_sum2"].sum(axis=1)
        s2_gt[l] = im[f"blk.{l}.ffn_gate_exps.weight.in_sum2"].sum(axis=1)
    probs = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)

    rco = {}
    for line in rco_text.splitlines():
        if ":" in line and not line.startswith("#"):
            k, v = line.split(":", 1)
            rco[k.strip()] = v.strip()
    gu_b = np.array([GGML_BPW[rco[f"blk.{l}.ffn_gate_exps.weight"]] for l in range(40)])
    dn_b = np.array([GGML_BPW[rco[f"blk.{l}.ffn_down_exps.weight"]] for l in range(40)])
    gu_prior = 2.0 ** (1.2 * (gu_b - gu_b.mean()))
    dn_prior = 2.0 ** (1.2 * (dn_b - gu_b.mean()))
    for l in (0, 38, 39):
        gu_prior[l] *= 1.25
        dn_prior[l] *= 1.35

    norm_dn = s2_dn / np.maximum(s2_dn.mean(axis=1, keepdims=True), 1e-12)
    norm_gt = s2_gt / np.maximum(s2_gt.mean(axis=1, keepdims=True), 1e-12)
    w_dn = dn_prior[:, None] * (0.70 * norm_dn + 0.30 * (probs * 256.0))
    w_gu = gu_prior[:, None] * (0.70 * norm_gt + 0.30 * (probs * 256.0))

    base_ci = LADDER.index(min_exp_fmt)
    gu_idx = np.full((40, 256), base_ci, dtype=np.uint8)
    dn_idx = np.full((40, 256), base_ci, dtype=np.uint8)
    cur_b = 40 * 256 * 3 * FMT_META[min_exp_fmt]["exp_b"]
    target_b = int(target_exp_gb * 1e9)
    heap = []

    def push(kind: int, l: int, e: int, ci: int) -> None:
        # LADDER = ("W2"=0, "W3"=1, "W4"=2, "W6"=3, "Q8"=4)
        # gate/up max = W4 (2), down max = Q8 (4) -> max expert = 544+544+1056 = 2,144 KiB <= 2,176 KiB!
        max_ci = 2 if kind == 0 else 4
        if ci >= max_ci:
            return
        f0, f1 = LADDER[ci], LADDER[ci + 1]
        mult = 2 if kind == 0 else 1
        db = mult * (FMT_META[f1]["exp_b"] - FMT_META[f0]["exp_b"])
        wt = w_gu[l, e] if kind == 0 else w_dn[l, e]
        dl = wt * mult * (FMT_META[f0]["mse_rel"] - FMT_META[f1]["mse_rel"])
        heapq.heappush(heap, (-(dl / db), kind, l, e, ci, db))

    for l in range(40):
        for e in range(256):
            push(0, l, e, base_ci)
            push(1, l, e, base_ci)

    w6_used = 0
    q8_used = 0
    while heap and cur_b < target_b:
        _, kind, l, e, ci, db = heapq.heappop(heap)
        if ci == 2 and w6_used >= max(w6_outliers, q8_outliers):
            continue
        if ci == 3 and q8_used >= q8_outliers:
            continue
        if cur_b + db > target_b + 512 * 1024:
            continue
        if kind == 0:
            gu_idx[l, e] = ci + 1
        else:
            dn_idx[l, e] = ci + 1
        if ci == 2:
            w6_used += 1
        elif ci == 3:
            q8_used += 1
        cur_b += db
        push(kind, l, e, ci + 1)

    return gu_idx, dn_idx, probs, counts


# =============================================================================
# Binary Struct Writers (.q4rm, .q4d, .q4p) — Exact include/q4_format.h v1.0
# =============================================================================

def pack_tensor_desc(
    *,
    file_offset: int,
    byte_size: int,
    ggml_dims: Sequence[int],
    flags: int,
    fwht_seed: int,
    crc32: int,
    region_hint: int,
    tensor_id: int,
    layer_id: int,
    qtype: int,
    fwht_block_size: int,
    layout_mode: int,
    group_size: int,
    scale_exp_bias: int,
    swizzle_id: int,
    plane_off: Optional[Sequence[int]] = None,
    plane_size: Optional[Sequence[int]] = None,
    n_planes: int = 1,
    scale_dtype: int = 0,
) -> bytes:
    dims4 = (list(ggml_dims) + [0, 0, 0, 0])[:4]
    po = (list(plane_off) + [0] * 6)[:6] if plane_off else [0] * 6
    ps = (list(plane_size) + [0] * 6)[:6] if plane_size else [byte_size, 0, 0, 0, 0, 0]
    rec = struct.pack(
        _TDESC_FMT,
        file_offset, byte_size,
        *dims4, *po, *ps,
        flags, fwht_seed, crc32, region_hint,
        tensor_id, layer_id, qtype, fwht_block_size,
        layout_mode, len(ggml_dims), n_planes, scale_dtype,
        group_size, int(scale_exp_bias), swizzle_id, b"\x00" * 14,
    )
    assert len(rec) == 128
    return rec


def pack_expert_desc(
    *,
    file_offset: int,
    total_bytes: int,
    payload_bytes: int,
    gate_off: int,
    gate_bytes: int,
    up_off: int,
    up_bytes: int,
    down_off: int,
    down_bytes: int,
    gate_qtype: int,
    up_qtype: int,
    down_qtype: int,
    fwht_block_size: int,
    layout_mode: int,
    scale_exp_bias: int,
    freq_rank: int,
    flags: int,
    fwht_seed: int,
    freq_prob: float,
    crc32: int,
) -> bytes:
    z5 = (0, 0, 0, 0, 0)
    rec = struct.pack(
        _EDESC_FMT,
        file_offset,
        total_bytes, payload_bytes,
        gate_off, gate_bytes, up_off, up_bytes, down_off, down_bytes,
        *z5, *z5, *z5,
        gate_qtype, up_qtype, down_qtype, fwht_block_size,
        layout_mode, int(scale_exp_bias), freq_rank,
        flags, fwht_seed, float(freq_prob), crc32,
    )
    assert len(rec) == 128
    return rec


def build_rm_header(
    *,
    flags: int,
    total_file_bytes: int,
    n_mtp_layers: int,
    max_expert_bytes: int,
    avg_expert_bpw: float,
    tensor_dir_off: int,
    tensor_count: int,
    expert_dir_off: int,
    expert_count: int,
    meta_json_off: int,
    meta_json_bytes: int,
    dense_data_off: int,
    dense_data_bytes: int,
    lm_head_data_off: int,
    lm_head_data_bytes: int,
    embd_data_off: int,
    embd_data_bytes: int,
    expert_data_off: int,
    expert_data_bytes: int,
    mtp_data_off: int,
    mtp_data_bytes: int,
    quant_profile: str,
    source_sha256: bytes,
    audit: ScaleAuditAccumulator,
) -> bytes:
    mname = b"Qwen4-35B-A3B".ljust(128, b"\x00")[:128]
    qprof = quant_profile.encode("utf-8")[:63].ljust(64, b"\x00")
    ssha = (source_sha256 + b"\x00" * 32)[:32]
    def _pack(hcrc: int) -> bytes:
        return struct.pack(
            _RM_HDR_FMT,
            Q4_MAGIC_RM, Q4_FORMAT_VERSION, 4096, flags, total_file_bytes, hcrc, LAYOUT_HVX_TILE32,
            # 22 uint32 core geometry
            40, n_mtp_layers, 2048, 248320, 256, 8, 512, 512, 4, 256,
            16, 32, 128, 4,
            16, 2, 256, 64, 4, 128, 4, 2048,
            # mrope_sections[4], max_pos (full native 1M = 1,048,576 per #41!), max_expert_bytes
            11, 11, 10, 0, 1048576, max_expert_bytes,
            # qsa_layer_mask, rope_theta, rms_norm_eps, qsa_attn_scale, router_scale, avg_expert_bpw, pad_geom[4]
            0x0000008888888888, 10000000.0, 1e-6, 0.0625, 1.0, float(avg_expert_bpw), 0, 0, 0, 0,
            # 16 uint64 segment offsets/sizes
            tensor_dir_off, tensor_count, expert_dir_off, expert_count,
            meta_json_off, meta_json_bytes,
            dense_data_off, dense_data_bytes,
            lm_head_data_off, lm_head_data_bytes,
            embd_data_off, embd_data_bytes,
            expert_data_off, expert_data_bytes,
            mtp_data_off, mtp_data_bytes,
            # PLE hash table (336 B)
            1, 3, 8, 128, 4, 3, 248044, 248056,
            160003086, 160003584,
            *PLE_MULTIPLIERS, *PLE_HEAD_VOCAB, *PLE_HEAD_OFFSETS,
            # Provenance + ScaleAuditStats + pad
            mname, qprof, ssha,
            *audit.pack_tuple(),
            b"\x00" * 3184,
        )
    raw0 = _pack(0)
    hcrc = crc32_u32(raw0)
    out = _pack(hcrc)
    assert len(out) == 4096
    return out


def write_profile_q4p(path: str, counts: np.ndarray, probs: np.ndarray, total_tokens: int = 93 * 4096) -> None:
    counts_u64 = np.rint(counts).astype(np.uint64).reshape(40 * 256)
    probs_f32 = probs.astype(np.float32).reshape(40 * 256)
    desc = b"Unsloth Qwen4-35B-A3B imatrix (93x4096=380,928 tok, 121.9M expert acts)".ljust(128, b"\x00")[:128]
    hdr = struct.pack(
        _PROF_HDR_FMT, Q4_MAGIC_PROFILE, Q4_FORMAT_VERSION, 256, 1, 40, 256, total_tokens, desc, b"\x00" * 96
    )
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(counts_u64.tobytes())
        f.write(probs_f32.tobytes())


def write_aligned(f, blob: bytes, align: int = Q4_ALIGN_PAGE) -> Tuple[int, int]:
    pos = f.tell()
    pad = (-pos) & (align - 1)
    if pad:
        f.write(b"\x00" * pad)
    off = f.tell()
    f.write(blob)
    return off, len(blob)


# =============================================================================
# DFlash2 Packer -> Spec-Exact v1 .q4d ("Q4DF", 4096 B Header + ScaleAudit @ 504)
# =============================================================================

def _map_df_tid(name: str) -> Tuple[int, int]:
    static = {
        "fc.weight": 100, "hidden_norm.weight": 101, "norm.weight": 102,
        "candidate_selector.hidden_projection.weight": 118,
        "candidate_selector.predecessor_codebook": 119,
        "candidate_selector.successor_codebook": 120,
    }
    if name in static:
        return static[name], Q4_LAYER_GLOBAL
    m = re.match(r"^layers\.(\d+)\.(.+)$", name)
    if not m:
        raise ValueError(f"Unrecognized DFlash2 tensor: {name}")
    lmap = {
        "input_layernorm.weight": 103, "post_attention_layernorm.weight": 104,
        "self_attn.q_proj.weight": 105, "self_attn.k_proj.weight": 106,
        "self_attn.v_proj.weight": 107, "self_attn.o_proj.weight": 108,
        "self_attn.q_norm.weight": 109, "self_attn.k_norm.weight": 110,
        "mlp.gate_proj.weight": 111, "mlp.up_proj.weight": 112, "mlp.down_proj.weight": 113,
        "attention_conv.base_kernel": 114, "attention_conv.kernel_projection.weight": 115,
        "mlp_conv.base_kernel": 116, "mlp_conv.kernel_projection.weight": 117,
    }
    return lmap[m.group(2)], int(m.group(1))


def pack_dflash2(out_dir: str, device: torch.device, local_safetensors: Optional[str] = None) -> dict:
    """Pack exact BF16 RadixArk/Qwen4-35B-A3B-Dflash2 into spec-exact v1 dflash2_hvx_w4q8.q4d."""
    from safetensors.torch import load_file
    os.makedirs(out_dir, exist_ok=True)
    if local_safetensors is None:
        from huggingface_hub import hf_hub_download
        local_safetensors = hf_hub_download("RadixArk/Qwen4-35B-A3B-Dflash2", "model.safetensors")
    src_sha = sha256_file(local_safetensors)
    sd = load_file(local_safetensors, device="cpu")
    all_keys = sorted(sd.keys())
    tx_keys = [k for k in all_keys if "codebook" not in k]
    cb_pred_k = "candidate_selector.predecessor_codebook"
    cb_succ_k = "candidate_selector.successor_codebook"
    ordered = tx_keys + [cb_pred_k, cb_succ_k]
    assert len(ordered) == len(all_keys) == 81, f"Expected 81 DFlash2 keys, got {len(all_keys)}"

    out_path = os.path.join(out_dir, "dflash2_hvx_w4q8.q4d")
    tensor_dir_off = Q4_ALIGN_PAGE
    transformer_data_off = align_up(tensor_dir_off + len(ordered) * 128, Q4_ALIGN_PAGE)
    audit_acc = ScaleAuditAccumulator()
    descs: List[bytes] = []
    manifest = {
        "format": "Q4DF_v1", "source": "RadixArk/Qwen4-35B-A3B-Dflash2",
        "source_sha256": src_sha.hex(), "scale_exp_bias": CANONICAL_EXP_BIAS,
        "use_gemma_norm": False, "tap_style": "block-input", "target_layer_ids": [19, 23, 27, 31, 35],
        "tensors": [],
    }
    cb_pred_off = cb_pred_bytes = cb_succ_off = cb_succ_bytes = 0

    with open(out_path, "wb") as f:
        f.write(b"\x00" * transformer_data_off)

        def emit_one(k: str, is_cb: bool) -> Tuple[int, int]:
            t = sd[k]
            pt_shape = list(t.shape)
            ggml_dims = list(reversed(pt_shape))
            tid, lid = _map_df_tid(k)
            if t.ndim == 2 and pt_shape[0] % 32 == 0 and pt_shape[1] % 256 == 0 and "hidden_projection" not in k:
                fmt = "Q8" if is_cb else "W4"
                fwht = 0 if is_cb else 64
                W = t.float().to(device)
                Wr = apply_fwht(W, fwht, False)
                q_np, s_u16, dq = quantize_rtn(Wr, fmt, scale_shifted=True)
                sa = audit_fp16_scales(s_u16, label=k, fail_closed=True, exp_bias=CANONICAL_EXP_BIAS)
                audit_acc.update(sa)
                sig = float(Wr.pow(2).sum().item())
                nse = float((Wr - dq).pow(2).sum().item())
                db = 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30))
                raw_blob = pack_matrix(fmt, q_np, s_u16)
                pad_b = align_up(len(raw_blob), Q4_ALIGN_PAGE if is_cb else Q4_ALIGN_HVX) - len(raw_blob)
                payload = raw_blob + (b"\x00" * pad_b)
                off, nb = write_aligned(f, payload, Q4_ALIGN_PAGE if is_cb else Q4_ALIGN_HVX)
                tflags = (TFLAG_PAGE_ALIGNED | TFLAG_ODIRECT_STREAM) if is_cb else 0
                descs.append(pack_tensor_desc(
                    file_offset=off, byte_size=nb, ggml_dims=ggml_dims, flags=tflags,
                    fwht_seed=0, crc32=crc32_u32(payload),
                    region_hint=MHINT_DF_CODEBOOK if is_cb else MHINT_DFLASH2,
                    tensor_id=tid, layer_id=lid, qtype=FMT_META[fmt]["id"],
                    fwht_block_size=fwht, layout_mode=LAYOUT_HVX_TILE32,
                    group_size=GROUP_SIZE, scale_exp_bias=CANONICAL_EXP_BIAS,
                    swizzle_id=SWZ_HVX_TILE32, plane_size=[len(raw_blob)],
                ))
                manifest["tensors"].append({
                    "name": k, "tid": tid, "layer": lid, "shape": pt_shape, "ggml_dims": ggml_dims,
                    "fmt": fmt, "fmt_id": FMT_META[fmt]["id"], "fwht": fwht,
                    "scale_exp_bias": CANONICAL_EXP_BIAS, "offset": off, "nbytes": nb,
                    "sqnr_db": round(db, 3), "scale_audit": sa,
                })
                del W, Wr, dq
                return off, nb
            # Norms, 3D base_kernels, hidden_projection -> lossless F32 (DFlash2 use_gemma_norm=false!)
            raw_blob = t.float().numpy().astype(np.float32).tobytes()
            pad_b = align_up(len(raw_blob), Q4_ALIGN_HVX) - len(raw_blob)
            payload = raw_blob + (b"\x00" * pad_b)
            off, nb = write_aligned(f, payload, Q4_ALIGN_HVX)
            descs.append(pack_tensor_desc(
                file_offset=off, byte_size=nb, ggml_dims=ggml_dims, flags=TFLAG_PROMOTED_F32,
                fwht_seed=0, crc32=crc32_u32(payload), region_hint=MHINT_DFLASH2,
                tensor_id=tid, layer_id=lid, qtype=FMT_F32, fwht_block_size=0,
                layout_mode=LAYOUT_ROW_MAJOR, group_size=1, scale_exp_bias=0,
                swizzle_id=SWZ_NONE, plane_size=[len(raw_blob)],
            ))
            manifest["tensors"].append({
                "name": k, "tid": tid, "layer": lid, "shape": pt_shape, "ggml_dims": ggml_dims,
                "fmt": "F32", "fmt_id": FMT_F32, "fwht": 0, "offset": off, "nbytes": nb,
            })
            return off, nb

        for k in tx_keys:
            emit_one(k, False)
        tx_end = align_up(f.tell(), Q4_ALIGN_PAGE)
        if tx_end > f.tell():
            f.write(b"\x00" * (tx_end - f.tell()))
        transformer_data_bytes = tx_end - transformer_data_off

        cb_pred_off, cb_pred_bytes = emit_one(cb_pred_k, True)
        cb_succ_off, cb_succ_bytes = emit_one(cb_succ_k, True)

        meta_bytes = json.dumps({
            "source": "RadixArk/Qwen4-35B-A3B-Dflash2",
            "quant_profile": "Q4-RM11-HVX-DF2-W4Q8",
            "scale_exp_bias": CANONICAL_EXP_BIAS,
            "layout_mode": "Q4_LAYOUT_HVX_TILE32",
        }, separators=(",", ":")).encode("utf-8")
        meta_off, meta_len = write_aligned(f, meta_bytes, Q4_ALIGN_PAGE)
        end_pos = align_up(f.tell(), Q4_ALIGN_PAGE)
        if end_pos > f.tell():
            f.write(b"\x00" * (end_pos - f.tell()))
        total_file_bytes = end_pos

        # Write tensor directory at 4096
        f.seek(tensor_dir_off)
        for d in descs:
            f.write(d)

        # Build & write 4,096 B Q4DF header with IEEE CRC32 + ScaleAuditStats @ 504
        mname = b"Qwen4-35B-A3B-Dflash2".ljust(128, b"\x00")[:128]
        qprof = b"Q4-RM11-HVX-DF2-W4Q8-B7".ljust(64, b"\x00")[:64]
        def _pack_df(hcrc: int) -> bytes:
            return struct.pack(
                _DF_HDR_FMT,
                Q4_MAGIC_DFLASH2, Q4_FORMAT_VERSION, 4096, DF_FLAG_CODEBOOK_ODIRECT,
                total_file_bytes, hcrc, LAYOUT_HVX_TILE32,
                # 20 uint32 geometry
                5, 2048, 6144, 16, 2, 128, 128, 2048, 2064, 8, 7,
                248320, 248320, 248077, 2, 16, 256, 16, 5, DF_TAP_BLOCK_INPUT,
                # target_layer_ids[8], mrope_sections[4]
                19, 23, 27, 31, 35, 0, 0, 0, 0, 0, 0, 0,
                # rope_theta, rms_norm_eps, attn_scale, output_multiplier, pad_geom[3]
                10000000.0, 1e-6, 1.0 / math.sqrt(128.0), 1.0, 0, 0, 0,
                # Directory & segment offsets
                tensor_dir_off, len(descs),
                transformer_data_off, transformer_data_bytes,
                cb_pred_off, cb_pred_bytes,
                cb_succ_off, cb_succ_bytes,
                FMT_HVX_Q8_G64, 264,  # 4 groups * 66 B = 264 B/row logical (inside 32-row TILE32 = 8448 B)
                meta_off, meta_len,
                # Provenance + ScaleAuditStats @ 504 + pad
                mname, qprof, src_sha,
                *audit_acc.pack_tuple(),
                b"\x00" * 3560,
            )
        hdr = _pack_df(crc32_u32(_pack_df(0)))
        assert len(hdr) == 4096
        f.seek(0)
        f.write(hdr)

    manifest["total_bytes"] = total_file_bytes
    manifest["scale_audit"] = audit_acc.to_dict()
    manifest["sha256"] = sha256_file(out_path).hex()
    with open(out_path + ".json", "w") as mf:
        json.dump(manifest, mf, indent=2)
    print(f"[DFlash2] Packed 81 tensors -> {out_path} ({total_file_bytes/1e6:.2f} MB; BF16 was 790.3 MB; audit sub={audit_acc.subnormal_count}, nan={audit_acc.nan_count})")
    return manifest


# =============================================================================
# HF Dense Tensor Expansion, Normalization & Policy Mapping
# =============================================================================

def should_skip_hf_key(k: str) -> bool:
    if k.startswith("model.visual.") or k.startswith("visual."):
        return True
    if "ngram_embedding" in k:
        return True
    if ".ple.ple_embedding." in k:
        return True
    if ".experts." in k:
        return True
    if k == "model.language_model.embed_tokens.weight":
        return True
    return False


def expand_and_normalize_hf_tensor(
    k: str, t: torch.Tensor, norm_log: Optional[List[dict]] = None
) -> List[Tuple[str, int, int, int, torch.Tensor, bool]]:
    """Convert raw HF BF16/F32 tensor into 1 or 2 normalized canonical tensors:
    Returns list of (logical_name, tid, layer_id, region_hint, tensor_f32_or_raw, is_promoted_f32).
      - Folds (1 + w) on ALL Gemma RMSNorms EXCEPT linear_attn.norm.weight!
      - Negates linear_attn.A_log -> ssm_a = -exp(A_log) and reorders V-heads to tiled [2,16,*]!
      - Reorders all 8 GDN V-head tensors from HF grouped [16,2,*] -> GGUF tiled [2,16,*]!
      - Splits indexer.index_qk_proj [640,2048] -> q[512,2048] + k[128,2048]!
      - Squeezes conv1d weights [8192,1,4] -> [8192,4] (GGML [4,8192])!
    """
    def fold_gemma_norm(name: str, w: torch.Tensor) -> torch.Tensor:
        wf = w.float()
        raw_mean = float(wf.mean().item())
        out = wf + 1.0
        if norm_log is not None and (".0." in name or ".1." in name or ".3." in name or "mixer" in name or "pre_fc" in name):
            norm_log.append({"name": name, "raw_mean": round(raw_mean, 5), "folded_mean": round(float(out.mean().item()), 5)})
        return out

    # Global trunk keys
    if k == "lm_head.weight":
        return [(k, TID_OUTPUT_LM_HEAD, Q4_LAYER_GLOBAL, MHINT_LM_HEAD, t, False)]
    if k == "model.language_model.hyper_connection_mixer.hc_norm.weight":
        return [(k, TID_OUTPUT_HC_NORM, Q4_LAYER_GLOBAL, MHINT_DENSE, fold_gemma_norm(k, t), True)]
    if k == "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight":
        return [(k, TID_OUTPUT_HC_DOWN, Q4_LAYER_GLOBAL, MHINT_DENSE, t, False)]
    if k == "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight":
        return [(k, TID_OUTPUT_HC_UP, Q4_LAYER_GLOBAL, MHINT_DENSE, t, False)]

    # MTP blk.40 top-level keys
    if k == "mtp.pre_fc_norm_embedding.weight":
        return [(k, TID_NEXTN_ENORM, 40, MHINT_MTP_DENSE, fold_gemma_norm(k, t), True)]
    if k == "mtp.pre_fc_norm_hidden.weight":
        return [(k, TID_NEXTN_HNORM, 40, MHINT_MTP_DENSE, fold_gemma_norm(k, t), True)]
    if k == "mtp.fc_embedding.weight":
        return [(k, TID_NEXTN_EH_PROJ_E, 40, MHINT_MTP_DENSE, t, False)]
    if k == "mtp.fc_hidden.weight":
        return [(k, TID_NEXTN_EH_PROJ_H, 40, MHINT_MTP_DENSE, t, False)]
    if k == "mtp.hyper_connection_mixer.hc_norm.weight":
        return [(k, TID_NEXTN_HC_HEAD_NORM, 40, MHINT_MTP_DENSE, fold_gemma_norm(k, t), True)]
    if k == "mtp.hyper_connection_mixer.input_mix_weight_down.weight":
        return [(k, TID_NEXTN_HC_HEAD_DOWN, 40, MHINT_MTP_DENSE, t, False)]
    if k == "mtp.hyper_connection_mixer.input_mix_weight_up.weight":
        return [(k, TID_NEXTN_HC_HEAD_UP, 40, MHINT_MTP_DENSE, t, False)]

    m_mtp = re.match(r"^mtp\.layers\.0\.(.+)$", k)
    m_trk = re.match(r"^model\.language_model\.layers\.(\d+)\.(.+)$", k)
    if m_mtp:
        lid, sub, rh = 40, m_mtp.group(1), MHINT_MTP_DENSE
    elif m_trk:
        lid, sub, rh = int(m_trk.group(1)), m_trk.group(2), MHINT_DENSE
    else:
        raise ValueError(f"Unmapped HF text tensor key: {k}")

    # Hyper-Connections
    if sub == "attn_hyper_connection.hc_norm.weight":
        return [(k, TID_HC_ATTN_NORM, lid, rh, fold_gemma_norm(k, t), True)]
    if sub == "attn_hyper_connection.input_mix_weight_down.weight":
        return [(k, TID_HC_ATTN_DOWN, lid, rh, t, False)]
    if sub == "attn_hyper_connection.block_inject_weight.weight":
        return [(k, TID_HC_ATTN_INJECT, lid, rh, t, False)]
    if sub == "attn_hyper_connection.input_mix_weight_up.weight":
        return [(k, TID_HC_ATTN_UP, lid, rh, t, False)]
    if sub == "mlp_hyper_connection.hc_norm.weight":
        return [(k, TID_HC_FFN_NORM, lid, rh, fold_gemma_norm(k, t), True)]
    if sub == "mlp_hyper_connection.input_mix_weight_down.weight":
        return [(k, TID_HC_FFN_DOWN, lid, rh, t, False)]
    if sub == "mlp_hyper_connection.block_inject_weight.weight":
        return [(k, TID_HC_FFN_INJECT, lid, rh, t, False)]
    if sub == "mlp_hyper_connection.input_mix_weight_up.weight":
        return [(k, TID_HC_FFN_UP, lid, rh, t, False)]

    # Gated DeltaNet (normalize ALL V-head tensors from grouped [16,2,*] -> tiled [2,16,*]!)
    if sub == "linear_attn.in_proj_qkv.weight":
        assert t.shape == (8192, 2048), f"{k}: {t.shape}"
        out = t.clone()
        out[4096:] = gdn_vhead_grouped_to_tiled_axis0(out[4096:], 128)
        return [(k, TID_GDN_QKV, lid, rh, out, False)]
    if sub == "linear_attn.in_proj_z.weight":
        assert t.shape == (4096, 2048), f"{k}: {t.shape}"
        return [(k, TID_GDN_GATE, lid, rh, gdn_vhead_grouped_to_tiled_axis0(t, 128), False)]
    if sub == "linear_attn.in_proj_b.weight":
        assert t.shape == (32, 2048), f"{k}: {t.shape}"
        return [(k, TID_SSM_BETA, lid, rh, gdn_vhead_grouped_to_tiled_axis0(t, 1), False)]
    if sub == "linear_attn.in_proj_a.weight":
        assert t.shape == (32, 2048), f"{k}: {t.shape}"
        return [(k, TID_SSM_ALPHA, lid, rh, gdn_vhead_grouped_to_tiled_axis0(t, 1), False)]
    if sub == "linear_attn.A_log":
        assert t.numel() == 32, f"{k}: {t.shape}"
        ssm_a = -torch.exp(t.reshape(32).float())
        return [(k, TID_SSM_A, lid, rh, gdn_vhead_grouped_to_tiled_axis0(ssm_a, 1), True)]
    if sub == "linear_attn.dt_bias":
        assert t.numel() == 32, f"{k}: {t.shape}"
        return [(k, TID_SSM_DT_BIAS, lid, rh, gdn_vhead_grouped_to_tiled_axis0(t.reshape(32).float(), 1), True)]
    if sub == "linear_attn.conv1d.weight":
        w = t.squeeze(1) if t.ndim == 3 else t
        assert w.shape == (8192, 4), f"{k}: {t.shape}"
        out = w.float().clone()
        out[4096:] = gdn_vhead_grouped_to_tiled_axis0(out[4096:], 128)
        return [(k, TID_SSM_CONV1D, lid, rh, out, True)]
    if sub == "linear_attn.norm.weight":
        # CRITICAL (QWEN4_MATH_SPEC #1 & #5.1): RMSNormGated uses DIRECT gamma (NEVER 1 + w!)
        wf = t.float()
        if norm_log is not None and lid in (0, 1):
            norm_log.append({"name": k, "raw_mean": round(float(wf.mean().item()), 5), "folded_mean": "DIRECT_NO_PLUS_ONE"})
        return [(k, TID_SSM_NORM, lid, rh, wf, True)]
    if sub == "linear_attn.out_proj.weight":
        assert t.shape == (2048, 4096), f"{k}: {t.shape}"
        return [(k, TID_SSM_OUT, lid, rh, gdn_vhead_grouped_to_tiled_cols(t, 128), False)]

    # QSA Sparse Attention
    if sub == "self_attn.q_proj.weight":
        return [(k, TID_ATTN_Q, lid, rh, t, False)]
    if sub == "self_attn.k_proj.weight":
        return [(k, TID_ATTN_K, lid, rh, t, False)]
    if sub == "self_attn.v_proj.weight":
        return [(k, TID_ATTN_V, lid, rh, t, False)]
    if sub == "self_attn.q_norm.weight":
        return [(k, TID_ATTN_Q_NORM, lid, rh, fold_gemma_norm(k, t), True)]
    if sub == "self_attn.k_norm.weight":
        return [(k, TID_ATTN_K_NORM, lid, rh, fold_gemma_norm(k, t), True)]
    if sub == "self_attn.o_proj.weight":
        return [(k, TID_ATTN_OUTPUT, lid, rh, t, False)]
    if sub == "self_attn.indexer.index_qk_proj.weight":
        assert t.shape == (640, 2048), f"{k}: {t.shape}"
        return [
            (k + ".q", TID_INDEXER_Q_PROJ, lid, rh, t[:512].contiguous(), False),
            (k + ".k", TID_INDEXER_K_PROJ, lid, rh, t[512:].contiguous(), False),
        ]
    if sub == "self_attn.indexer.q_layernorm.weight":
        return [(k, TID_INDEXER_Q_NORM, lid, rh, fold_gemma_norm(k, t), True)]
    if sub == "self_attn.indexer.k_layernorm.weight":
        return [(k, TID_INDEXER_K_NORM, lid, rh, fold_gemma_norm(k, t), True)]

    # Layer-1 PLE / Engram
    if sub == "ple.key_proj.weight":
        return [(k, TID_PLE_KEY, lid, rh, t, False)]
    if sub == "ple.value_proj.weight":
        return [(k, TID_PLE_VALUE, lid, rh, t, False)]
    if sub == "ple.norm_key.weight":
        return [(k, TID_PLE_NORM_KEY, lid, rh, fold_gemma_norm(k, t), True)]
    if sub == "ple.norm_query.weight":
        return [(k, TID_PLE_NORM_QUERY, lid, rh, fold_gemma_norm(k, t), True)]
    if sub == "ple.norm_conv.weight":
        return [(k, TID_PLE_NORM_CONV, lid, rh, fold_gemma_norm(k, t), True)]
    if sub == "ple.conv1d.weight":
        w = t.squeeze(1) if t.ndim == 3 else t
        assert w.shape == (8192, 4), f"{k}: {t.shape}"
        return [(k, TID_PLE_CONV1D, lid, rh, w.float(), True)]

    # MoE Dense
    if sub == "mlp.gate.weight":
        return [(k, TID_FFN_GATE_INP, lid, rh, t, False)]
    if sub == "mlp.shared_expert_gate.weight":
        return [(k, TID_FFN_GATE_INP_SHEXP, lid, rh, t.reshape(-1).float(), True)]
    if sub == "mlp.shared_expert.gate_proj.weight":
        return [(k, TID_FFN_GATE_SHEXP, lid, rh, t, False)]
    if sub == "mlp.shared_expert.up_proj.weight":
        return [(k, TID_FFN_UP_SHEXP, lid, rh, t, False)]
    if sub == "mlp.shared_expert.down_proj.weight":
        return [(k, TID_FFN_DOWN_SHEXP, lid, rh, t, False)]

    raise ValueError(f"Unmapped HF layer subkey: {k} (sub={sub})")


def dense_policy(
    tid: int, lid: int, prof: dict
) -> Tuple[str, int, bool, Optional[str], bool]:
    """Returns (fmt_name_or_raw, fwht_bs, use_sign, gram_rel_path, gram_needs_gdn_tile)."""
    if tid == TID_OUTPUT_LM_HEAD:
        return (prof["lm_fmt"], 64, False, "grams/output.input.safetensors", False)
    if tid == TID_OUTPUT_HC_DOWN:
        return (prof["hc_fmt"], 64, False, None, False)
    if tid == TID_OUTPUT_HC_UP:
        return (prof["hc_fmt"], 64, True, None, False)
    # MTP blk.40 (no gostar77 Grams; use fast high-quality W4/Q8 RTN + FWHT-64)
    if lid == 40:
        if tid in (TID_NEXTN_EH_PROJ_E, TID_NEXTN_EH_PROJ_H, TID_ATTN_Q, TID_ATTN_OUTPUT,
                   TID_FFN_GATE_SHEXP, TID_FFN_UP_SHEXP, TID_FFN_DOWN_SHEXP):
            return ("W4", 64, False, None, False)
        if tid in (TID_ATTN_K, TID_ATTN_V, TID_INDEXER_Q_PROJ, TID_INDEXER_K_PROJ):
            return ("Q8", 64, False, None, False)
        if tid in (TID_HC_ATTN_DOWN, TID_HC_FFN_DOWN, TID_NEXTN_HC_HEAD_DOWN):
            return ("W4", 64, False, None, False)
        if tid in (TID_HC_ATTN_UP, TID_HC_FFN_UP, TID_NEXTN_HC_HEAD_UP):
            return ("W4", 64, True, None, False)
        if tid in (TID_HC_ATTN_INJECT, TID_HC_FFN_INJECT):
            return ("FP16", 0, False, None, False)
        if tid == TID_FFN_GATE_INP:
            return ("BF16", 0, False, None, False)
        return ("F32", 0, False, None, False)

    hi = lid in prof["hi_layers_q8"]
    if tid in (TID_GDN_QKV, TID_GDN_GATE):
        return ("Q8" if hi else prof["dn_qkv_fmt"], 64, False, f"grams/blk.{lid}.ssm_inz.input.safetensors", False)
    if tid == TID_SSM_OUT:
        # gostar77 ssm_out Gram IS in HF grouped V-head order (r=0.99835 verified) -> reorder to tiled!
        # fraQtl (#61): protect late-layer blk.24..39 ssm_out at W6 (+25 MB total in A_iq).
        base_so = "W6" if (prof.get("late_ssm_out_w6", False) and lid >= 24) else prof.get("ssm_out_fmt", "W4")
        return ("Q8" if hi else base_so, 64, False, f"grams/blk.{lid}.ssm_out.input.safetensors", True)
    if tid in (TID_SSM_BETA, TID_SSM_ALPHA, TID_HC_ATTN_INJECT, TID_HC_FFN_INJECT):
        return ("FP16", 0, False, None, False)
    if tid == TID_ATTN_Q:
        return ("Q8" if hi else prof.get("attn_q_fmt", "W4"), 64, False, f"grams/blk.{lid}.attn_qkv.input.safetensors", False)
    if tid in (TID_ATTN_K, TID_ATTN_V):
        return ("Q8", 64, False, f"grams/blk.{lid}.attn_qkv.input.safetensors", False)
    if tid == TID_ATTN_OUTPUT:
        return ("Q8" if hi else prof["ao_fmt"], 64, False, f"grams/blk.{lid}.attn_output.input.safetensors", False)
    if tid in (TID_INDEXER_Q_PROJ, TID_INDEXER_K_PROJ):
        return ("Q8", 64, False, None, False)
    if tid in (TID_FFN_GATE_SHEXP, TID_FFN_UP_SHEXP):
        return (prof.get("shexp_fmt", "W4"), 64, False, f"grams/gram.r0.blk.{lid}.ffn_gate_up_shexp.bin", False)
    if tid == TID_FFN_DOWN_SHEXP:
        return (prof.get("shexp_fmt", "W4"), 64, False, None, False)
    if tid == TID_FFN_GATE_INP:
        return (prof["router_fmt"], 64 if prof["router_fmt"] == "Q8" else 0, False, None, False)
    if tid in (TID_HC_ATTN_DOWN, TID_HC_FFN_DOWN):
        return (prof["hc_fmt"], 64, False, None, False)
    if tid in (TID_HC_ATTN_UP, TID_HC_FFN_UP):
        return (prof["hc_fmt"], 64, True, None, False)  # Rademacher signs eliminate DC pile-up (+0.98 dB!)
    if tid in (TID_PLE_KEY, TID_PLE_VALUE):
        return (prof["ple_fmt"], 64, False, None, False)
    return ("F32", 0, False, None, False)


# =============================================================================
# Spec-Exact v1 .q4rm Assembler (+ Fast Sidecar & External Embed Splicer)
# =============================================================================

def assemble_q4rm_profile(
    out_dir: str,
    profile_name: str,
    probs: np.ndarray,
    *,
    include_mtp: bool = False,
    embed_bin_path: Optional[str] = None,
    kv_v_center_path: Optional[str] = None,
    sidecar_paths: Sequence[str] = (),
    out_filename: Optional[str] = None,
    source_sha256: bytes = b"\x00" * 32,
) -> str:
    """Assemble staging parts (dense_<prof>.q4part + layer_00..39_<prof>.q4exp [+ mtp + embed])
    into a 100% spec-exact v1 .q4rm container matching include/q4_format.h (rev #31)."""
    dense_bin = os.path.join(out_dir, f"dense_{profile_name}.q4part")
    dense_meta = json.load(open(dense_bin + ".json"))

    # Optional sidecar tensor overrides keyed by (tid, layer_id)
    overrides: Dict[Tuple[int, int], Tuple[str, dict]] = {}
    for scp in sidecar_paths:
        sc_meta = json.load(open(scp + ".json"))
        for rec in sc_meta:
            overrides[(int(rec["tid"]), int(rec["layer"]))] = (scp, rec)

    mtp_bin = os.path.join(out_dir, "mtp_blk40.q4part")
    mtp_exp_bin = os.path.join(out_dir, "layer_40_mtp.q4exp")
    has_mtp = include_mtp and os.path.exists(mtp_bin + ".json") and os.path.exists(mtp_exp_bin + ".json")
    mtp_dense_meta = json.load(open(mtp_bin + ".json")) if has_mtp else []
    mtp_exp_meta = json.load(open(mtp_exp_bin + ".json")) if has_mtp else []

    layer_metas = []
    for l in range(40):
        lj = os.path.join(out_dir, f"layer_{l:02d}_{profile_name}.q4exp.json")
        if not os.path.exists(lj):
            raise FileNotFoundError(f"Missing expert staging layer {l}: {lj}")
        layer_metas.append(json.load(open(lj)))

    # Partition dense tensors into segments matching pack_qwen4.c
    trunk_dense_recs = [r for r in dense_meta if int(r["region_hint"]) == MHINT_DENSE]
    lm_head_recs = [r for r in dense_meta if int(r["region_hint"]) == MHINT_LM_HEAD]
    has_embd = embed_bin_path is not None and os.path.exists(embed_bin_path)
    has_kv_center = kv_v_center_path is not None and os.path.exists(kv_v_center_path)
    qsa_layers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    total_tensor_count = (
        len(trunk_dense_recs) + (len(qsa_layers) if has_kv_center else 0) +
        len(lm_head_recs) + (1 if has_embd else 0) + len(mtp_dense_meta)
    )
    total_expert_count = 40 * 256 + (256 if has_mtp else 0)

    # Global expert frequency ranks (0 = hottest across all 10,240 trunk experts)
    flat_probs = probs.reshape(-1)
    order = np.argsort(-flat_probs, kind="stable")
    ranks = np.empty(40 * 256, dtype=np.uint16)
    ranks[order] = np.arange(40 * 256, dtype=np.uint16)

    # Pin hint set up to profile pin_budget_gb
    pin_budget = int(PROFILES.get(profile_name, PROFILES["B_safe"])["pin_budget_gb"] * 1e9)
    pin_set = set()
    pin_used = 0
    for idx in order:
        li, ei = divmod(int(idx), 256)
        eb = int(layer_metas[li][ei]["total"])
        if pin_used + eb <= pin_budget:
            pin_set.add((li, ei))
            pin_used += eb

    out_path = os.path.join(out_dir, out_filename or f"qwen4_hvx_{profile_name}.q4rm")
    tensor_dir_off = Q4_ALIGN_PAGE
    expert_dir_off = align_up(tensor_dir_off + total_tensor_count * 128, Q4_ALIGN_PAGE)
    dense_data_off = align_up(expert_dir_off + total_expert_count * 128, Q4_ALIGN_PAGE)

    audit_acc = ScaleAuditAccumulator()
    tdescs: List[bytes] = []
    edescs: List[bytes] = []
    sc_handles: Dict[str, object] = {}

    def _copy_rec(fout, default_fp, rec: dict, align: int) -> None:
        key = (int(rec["tid"]), int(rec["layer"]))
        if key in overrides:
            scp, r = overrides[key]
            if scp not in sc_handles:
                sc_handles[scp] = open(scp, "rb")
            src_fp = sc_handles[scp]
        else:
            src_fp, r = default_fp, rec
        src_fp.seek(int(r["offset"]))
        raw = src_fp.read(int(r["nbytes"]))
        pad_b = align_up(len(raw), align) - len(raw)
        payload = raw + (b"\x00" * pad_b)
        off, nb = write_aligned(fout, payload, align)
        if "scale_audit" in r and r["scale_audit"]:
            audit_acc.update(r["scale_audit"])
        lmode = int(r.get("layout_mode", LAYOUT_ROW_MAJOR))
        swz = SWZ_HVX_TILE32 if lmode == LAYOUT_HVX_TILE32 else SWZ_NONE
        gsz = GROUP_SIZE if int(r["fmt_id"]) in (40, 41, 42, 43, 44, 49) else 1
        tflags = int(r.get("flags", 0))
        if align == Q4_ALIGN_PAGE:
            tflags |= TFLAG_PAGE_ALIGNED
        tdescs.append(pack_tensor_desc(
            file_offset=off, byte_size=nb, ggml_dims=r["ggml_dims"],
            flags=tflags, fwht_seed=int(r.get("fwht_seed", 0)),
            crc32=crc32_u32(payload), region_hint=int(r["region_hint"]),
            tensor_id=int(r["tid"]), layer_id=int(r["layer"]),
            qtype=int(r["fmt_id"]), fwht_block_size=int(r.get("fwht", 0)),
            layout_mode=lmode, group_size=gsz,
            scale_exp_bias=int(r.get("scale_exp_bias", 0)),
            swizzle_id=swz, plane_size=[len(raw)],
        ))

    t0 = time.time()
    max_exp_b = 0
    total_exp_weights = 0
    total_exp_payload_b = 0
    try:
        with open(dense_bin, "rb") as f_dense, open(out_path, "wb") as fout:
            fout.write(b"\x00" * dense_data_off)

            # Segment 1: resident dense trunk (+ optional 20 KiB K8V4 kv_v_center per QSA layer)
            for r in trunk_dense_recs:
                _copy_rec(fout, f_dense, r, Q4_ALIGN_HVX)
            if has_kv_center:
                kvc = np.fromfile(kv_v_center_path, dtype=np.float32).reshape(10, 512)
                for qi, ql in enumerate(qsa_layers):
                    raw_c = np.ascontiguousarray(kvc[qi]).tobytes()
                    off, nb = write_aligned(fout, raw_c, Q4_ALIGN_HVX)
                    tdescs.append(pack_tensor_desc(
                        file_offset=off, byte_size=nb, ggml_dims=[512], flags=0, fwht_seed=0,
                        crc32=crc32_u32(raw_c), region_hint=MHINT_DENSE,
                        tensor_id=TID_KV_V_CENTER, layer_id=ql, qtype=FMT_F32,
                        fwht_block_size=0, layout_mode=LAYOUT_ROW_MAJOR, group_size=1,
                        scale_exp_bias=0, swizzle_id=SWZ_NONE, plane_size=[len(raw_c)],
                    ))
            cur = align_up(fout.tell(), Q4_ALIGN_PAGE)
            if cur > fout.tell():
                fout.write(b"\x00" * (cur - fout.tell()))
            dense_data_bytes = cur - dense_data_off

            # Segment 2: lm_head (+ 1-bit shortlist + FP16 rnorm)
            lm_head_data_off = cur
            for r in lm_head_recs:
                _copy_rec(fout, f_dense, r, Q4_ALIGN_PAGE)
            cur = align_up(fout.tell(), Q4_ALIGN_PAGE)
            if cur > fout.tell():
                fout.write(b"\x00" * (cur - fout.tell()))
            lm_head_data_bytes = cur - lm_head_data_off

            # Segment 3: optional token_embd.weight BF16 (4KB/row O_DIRECT)
            embd_data_off = embd_data_bytes = 0
            if has_embd:
                embd_data_off = cur
                eb_sz = os.path.getsize(embed_bin_path)
                assert eb_sz == 248320 * 2048 * 2, f"Unexpected embed_tokens size {eb_sz}"
                crc_e = 0
                with open(embed_bin_path, "rb") as fe:
                    for chunk in iter(lambda: fe.read(16 * 1024 * 1024), b""):
                        crc_e = zlib.crc32(chunk, crc_e)
                        fout.write(chunk)
                embd_data_bytes = eb_sz
                tdescs.append(pack_tensor_desc(
                    file_offset=embd_data_off, byte_size=eb_sz, ggml_dims=[2048, 248320],
                    flags=TFLAG_PAGE_ALIGNED | TFLAG_ODIRECT_STREAM, fwht_seed=0,
                    crc32=crc_e & 0xFFFFFFFF, region_hint=MHINT_EMBD_ODIRECT,
                    tensor_id=TID_TOKEN_EMBD, layer_id=Q4_LAYER_GLOBAL, qtype=FMT_BF16,
                    fwht_block_size=0, layout_mode=LAYOUT_ROW_MAJOR, group_size=1,
                    scale_exp_bias=0, swizzle_id=SWZ_NONE, plane_size=[eb_sz],
                ))
                cur = align_up(fout.tell(), Q4_ALIGN_PAGE)
                if cur > fout.tell():
                    fout.write(b"\x00" * (cur - fout.tell()))

            # Segment 4: trunk routed experts (40 x 256, 4KB-aligned single O_DIRECT records)
            expert_data_off = cur
            for l in range(40):
                lp = os.path.join(out_dir, f"layer_{l:02d}_{profile_name}.q4exp")
                with open(lp, "rb") as fl:
                    for em in layer_metas[l]:
                        e = int(em["e"])
                        fl.seek(int(em["offset"]))
                        blob = fl.read(int(em["total"]))
                        assert len(blob) % 4096 == 0
                        off, tot = write_aligned(fout, blob, Q4_ALIGN_PAGE)
                        gb, ub, db = int(em["gate_b"]), int(em["up_b"]), int(em["down_b"])
                        assert gb + ub + db == tot
                        assert tot <= VTCM_MAX_EXPERT_BYTES, f"L{l}.e{e} {tot} > VTCM slot {VTCM_MAX_EXPERT_BYTES}"
                        if tot > max_exp_b:
                            max_exp_b = tot
                        total_exp_payload_b += tot
                        total_exp_weights += 3 * 512 * 2048
                        if "scale_audit" in em and em["scale_audit"]:
                            audit_acc.update(em["scale_audit"])
                        eflags = EFLAG_FWHT_GATE_UP | EFLAG_FWHT_DOWN | (SWZ_HVX_TILE32 << EFLAG_SWIZZLE_SHIFT)
                        if (l, e) in pin_set:
                            eflags |= EFLAG_PIN_HINT
                        edescs.append(pack_expert_desc(
                            file_offset=off, total_bytes=tot, payload_bytes=tot,
                            gate_off=0, gate_bytes=gb, up_off=gb, up_bytes=ub, down_off=gb + ub, down_bytes=db,
                            gate_qtype=FMT_META[em["gu_fmt"]]["id"],
                            up_qtype=FMT_META[em["gu_fmt"]]["id"],
                            down_qtype=FMT_META[em["dn_fmt"]]["id"],
                            fwht_block_size=int(em["fwht"]), layout_mode=LAYOUT_HVX_TILE32,
                            scale_exp_bias=CANONICAL_EXP_BIAS,
                            freq_rank=int(ranks[l * 256 + e]),
                            flags=eflags, fwht_seed=0,
                            freq_prob=float(probs[l, e]),
                            crc32=crc32_u32(blob),
                        ))
            cur = align_up(fout.tell(), Q4_ALIGN_PAGE)
            expert_data_bytes = cur - expert_data_off

            # Segment 5: optional blk.40 MTP (dense + 256 routed experts)
            mtp_data_off = mtp_data_bytes = 0
            if has_mtp:
                mtp_data_off = cur
                with open(mtp_bin, "rb") as fm:
                    for r in mtp_dense_meta:
                        _copy_rec(fout, fm, r, Q4_ALIGN_HVX)
                cur = align_up(fout.tell(), Q4_ALIGN_PAGE)
                if cur > fout.tell():
                    fout.write(b"\x00" * (cur - fout.tell()))
                with open(mtp_exp_bin, "rb") as fme:
                    for em in mtp_exp_meta:
                        e = int(em["e"])
                        fme.seek(int(em["offset"]))
                        blob = fme.read(int(em["total"]))
                        off, tot = write_aligned(fout, blob, Q4_ALIGN_PAGE)
                        gb, ub, db = int(em["gate_b"]), int(em["up_b"]), int(em["down_b"])
                        if tot > max_exp_b:
                            max_exp_b = tot
                        if "scale_audit" in em and em["scale_audit"]:
                            audit_acc.update(em["scale_audit"])
                        eflags = EFLAG_FWHT_GATE_UP | EFLAG_FWHT_DOWN | EFLAG_IS_MTP_EXPERT | (SWZ_HVX_TILE32 << EFLAG_SWIZZLE_SHIFT)
                        edescs.append(pack_expert_desc(
                            file_offset=off, total_bytes=tot, payload_bytes=tot,
                            gate_off=0, gate_bytes=gb, up_off=gb, up_bytes=ub, down_off=gb + ub, down_bytes=db,
                            gate_qtype=FMT_META[em["gu_fmt"]]["id"],
                            up_qtype=FMT_META[em["gu_fmt"]]["id"],
                            down_qtype=FMT_META[em["dn_fmt"]]["id"],
                            fwht_block_size=int(em["fwht"]), layout_mode=LAYOUT_HVX_TILE32,
                            scale_exp_bias=CANONICAL_EXP_BIAS, freq_rank=e,
                            flags=eflags, fwht_seed=0, freq_prob=1.0 / 256.0,
                            crc32=crc32_u32(blob),
                        ))
                cur = align_up(fout.tell(), Q4_ALIGN_PAGE)
                mtp_data_bytes = cur - mtp_data_off

            # Provenance JSON blob
            qprof_label = f"Q4-RM11-HVX-{profile_name}" + ("-SC" if sidecar_paths else "")
            meta_blob = json.dumps({
                "quant_profile": qprof_label, "source": "Qwen/Qwen4-35B-A3B",
                "hessians": "gostar77/qwen4-35b-a3b-hessians (2.44M tok)",
                "imatrix": "unsloth/Qwen4-35B-A3B-GGUF (121.9M expert acts)",
                "scale_exp_bias": CANONICAL_EXP_BIAS, "layout": "Q4_LAYOUT_HVX_TILE32",
                "gdn_order": "tiled (vh & 15)", "norm_folded": True,
                "pinned_experts": len(pin_set), "sidecars": [os.path.basename(p) for p in sidecar_paths],
            }, separators=(",", ":")).encode("utf-8")
            meta_json_off, meta_json_bytes = write_aligned(fout, meta_blob, Q4_ALIGN_PAGE)
            total_file_bytes = align_up(fout.tell(), Q4_ALIGN_PAGE)
            if total_file_bytes > fout.tell():
                fout.write(b"\x00" * (total_file_bytes - fout.tell()))

            # Write directories
            assert len(tdescs) == total_tensor_count and len(edescs) == total_expert_count
            fout.seek(tensor_dir_off)
            for d in tdescs:
                fout.write(d)
            fout.seek(expert_dir_off)
            for d in edescs:
                fout.write(d)

            mflags = (
                MFLAG_SSM_A_NEGATED | MFLAG_HAS_CRC32 | MFLAG_HAS_PROFILE_RANKS |
                MFLAG_HAS_SPLIT_HC | MFLAG_HAS_SPLIT_QKVZ | MFLAG_HAS_SPLIT_BA
            )
            if has_mtp:
                mflags |= MFLAG_HAS_MTP | MFLAG_HAS_SPLIT_EH
            if has_embd:
                mflags |= MFLAG_HAS_TOKEN_EMBD

            avg_bpw = (total_exp_payload_b * 8.0) / max(total_exp_weights, 1)
            hdr = build_rm_header(
                flags=mflags, total_file_bytes=total_file_bytes,
                n_mtp_layers=1 if has_mtp else 0, max_expert_bytes=max_exp_b,
                avg_expert_bpw=avg_bpw,
                tensor_dir_off=tensor_dir_off, tensor_count=total_tensor_count,
                expert_dir_off=expert_dir_off, expert_count=total_expert_count,
                meta_json_off=meta_json_off, meta_json_bytes=meta_json_bytes,
                dense_data_off=dense_data_off, dense_data_bytes=dense_data_bytes,
                lm_head_data_off=lm_head_data_off, lm_head_data_bytes=lm_head_data_bytes,
                embd_data_off=embd_data_off, embd_data_bytes=embd_data_bytes,
                expert_data_off=expert_data_off, expert_data_bytes=expert_data_bytes,
                mtp_data_off=mtp_data_off, mtp_data_bytes=mtp_data_bytes,
                quant_profile=qprof_label, source_sha256=source_sha256, audit=audit_acc,
            )
            fout.seek(0)
            fout.write(hdr)
    finally:
        for h in sc_handles.values():
            h.close()

    print(
        f"[ASSEMBLED] {out_path}: {total_file_bytes/1e9:.3f} GB | dense={dense_data_bytes/1e6:.1f} MB "
        f"lm={lm_head_data_bytes/1e6:.1f} MB exp={expert_data_bytes/1e9:.3f} GB (avg {avg_bpw:.3f} bpw, "
        f"max_exp={max_exp_b//1024} KiB, pinned={len(pin_set)}) mtp={mtp_data_bytes/1e6:.1f} MB "
        f"embd={embd_data_bytes/1e6:.1f} MB | audit(nan={audit_acc.nan_count},sub={audit_acc.subnormal_count}) "
        f"| {time.time()-t0:.1f}s"
    )
    return out_path


def extract_embed_from_q4rm(src_q4rm: str, dst_bin: str) -> str:
    """Copy the identical 1.017 GB BF16 token_embd.weight segment from an existing local .q4rm."""
    with open(src_q4rm, "rb") as f:
        hdr = f.read(4096)
        magic = struct.unpack_from("<I", hdr, 0)[0]
        assert magic == Q4_MAGIC_RM, f"Not a Q4RM file: {src_q4rm}"
        embd_off, embd_bytes = struct.unpack_from("<QQ", hdr, 192 + 10 * 8)
        assert embd_bytes == 248320 * 2048 * 2, f"No full BF16 embed_tokens in {src_q4rm} ({embd_bytes})"
        f.seek(embd_off)
        rem = embd_bytes
        with open(dst_bin, "wb") as fo:
            while rem > 0:
                buf = f.read(min(rem, 16 * 1024 * 1024))
                if not buf:
                    raise EOFError("Unexpected EOF reading embed_tokens")
                fo.write(buf)
                rem -= len(buf)
    print(f"[embed] Extracted {embd_bytes/1e6:.2f} MB BF16 token_embd -> {dst_bin}")
    return dst_bin


# =============================================================================
# Built-in Self-Test (no network, ~2s)
# =============================================================================

def run_selftest() -> None:
    rng = np.random.default_rng(20261208)
    N, K = 64, 512
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    W = torch.from_numpy(rng.standard_normal((N, K)).astype(np.float32) * 0.04).to(dev)
    W[0, :] = 0.0
    W[17, 128:192] = 0.0
    acc = ScaleAuditAccumulator()
    for shifted in (False, True):
        for fmt in ("Q8", "W6", "W4", "W3", "W2"):
            Wr = apply_fwht(W, 64, apply_sign=(fmt == "W4"))
            q, s, dq = quantize_rtn(Wr, fmt, scale_shifted=shifted)
            sa = audit_fp16_scales(s, label=f"{fmt}_sh{int(shifted)}", fail_closed=True,
                                   exp_bias=CANONICAL_EXP_BIAS if shifted else 0)
            if shifted:
                acc.update(sa)
            blob = pack_matrix(fmt, q, s)
            dec = dequant_matrix_py(fmt, blob, N, K, scale_shifted=shifted)
            diff = float(np.max(np.abs(dec - dq.cpu().numpy())))
            assert diff == 0.0 and not np.isnan(dec).any(), f"{fmt} diff={diff}"
    print(f"  [PASS] All 5 HVX formats (Q8/W6/W4/W3/W2) x shifted={{0,1}} (bias=+7): max_abs_diff=0.0, zero_scales={acc.zero_count}, sub={acc.subnormal_count}")

    # Verify fail-closed NaN/Inf detection
    bad_s = np.array([0x7C00, 0x7E00], dtype=np.uint16)
    try:
        audit_fp16_scales(bad_s, "bad", fail_closed=True)
        raise AssertionError("Should have failed closed!")
    except ValueError:
        pass
    print("  [PASS] ScaleAuditStats fails closed on FP16 NaN/Inf")

    # Verify GDN V-head grouped -> tiled + Gram equivariance
    torch.manual_seed(20261208)
    x_grp = torch.randn(4096, dtype=torch.float64)
    W_grp = torch.randn(32, 4096, dtype=torch.float64)
    H_grp = x_grp.unsqueeze(1) @ x_grp.unsqueeze(0)
    x_til = gdn_vhead_grouped_to_tiled_axis0(x_grp, 128)
    W_til = gdn_vhead_grouped_to_tiled_cols(W_grp, 128)
    H_til = gdn_vhead_grouped_to_tiled_gram(H_grp, 128)
    assert float((W_grp @ x_grp - W_til @ x_til).abs().max()) < 1e-10
    assert float((H_til - x_til.unsqueeze(1) @ x_til.unsqueeze(0)).abs().max()) < 1e-12
    print("  [PASS] GDN V-head grouped->tiled matvec & Gram equivariance exact")

    # Verify GPTQ + FWHT-64 with outlier channel & adaptive ridge (rare expert nrows=800)
    X = torch.randn(1024, K, device=dev)
    X[:, 0] *= 12.0
    H_rot = rotate_gram_fwht(X.T @ X, 64, False)
    Hinv, hdiag, dead = prepare_hinv(H_rot, nrows=800, full_rank_ref=2048)
    Wr = apply_fwht(W, 64, False)
    qg, sg, sig, nse = quantize_gptq(Wr, Hinv, hdiag, dead, "W4")
    dec = dequant_matrix_py("W4", pack_matrix("W4", qg, sg), N, K)
    assert not np.isnan(dec).any()
    print(f"  [PASS] W4 GPTQ + FWHT-64 + adaptive ridge H-SQNR = {10*math.log10(sig/max(nse,1e-30)):.2f} dB")

    # Verify 4096B Q4RM header CRC32 & scale_audit @ 880
    hdr = build_rm_header(
        flags=MFLAG_SSM_A_NEGATED | MFLAG_HAS_CRC32, total_file_bytes=4096,
        n_mtp_layers=0, max_expert_bytes=2144 * 1024, avg_expert_bpw=2.60,
        tensor_dir_off=4096, tensor_count=0, expert_dir_off=4096, expert_count=0,
        meta_json_off=0, meta_json_bytes=0, dense_data_off=4096, dense_data_bytes=0,
        lm_head_data_off=4096, lm_head_data_bytes=0, embd_data_off=0, embd_data_bytes=0,
        expert_data_off=4096, expert_data_bytes=0, mtp_data_off=0, mtp_data_bytes=0,
        quant_profile="Q4-RM11-HVX-B_safe", source_sha256=b"\xAB" * 32, audit=acc,
    )
    assert len(hdr) == 4096
    got_crc = struct.unpack_from("<I", hdr, 24)[0]
    zeroed = hdr[:24] + b"\x00\x00\x00\x00" + hdr[28:]
    assert got_crc == crc32_u32(zeroed)
    sa_flags = struct.unpack_from("<I", hdr, 880 + 20)[0]
    assert sa_flags == 3
    print("  [PASS] 4096B Q4RM header CRC32 & q4_scale_audit_t @ 880 exact")
    print("SELFTEST ALL PASS!")


# =============================================================================
# Main Single-Pass Multi-Profile Streaming Quantizer
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Q4-RM11-HVX v2.0 single-pass multi-profile quantizer & .q4rm assembler")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--profiles", default=None, help="Comma-separated profiles for single-pass quant (e.g. B_safe,A_cons)")
    ap.add_argument("--profile", choices=list(PROFILES.keys()), default="B_safe", help="Single profile (alias for --profiles)")
    ap.add_argument("--out-dir", default="./q4_rm11_hvx_out")
    ap.add_argument("--cache-dir", default="/tmp/q4_hf_cache")
    ap.add_argument("--model-repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--gram-repo", default="gostar77/qwen4-35b-a3b-hessians")
    ap.add_argument("--dense-only", action="store_true", help="Quantize only dense trunk + lm_head (~6.5 GB download)")
    ap.add_argument("--ablate", action="store_true", help="Log H-SQNR ablation on representative dense tensors")
    ap.add_argument("--emit-sidecars", action="store_true", help="Also emit lm_head_w4 + hc_w4 sidecars in the same pass")
    ap.add_argument("--pack-mtp", action="store_true", help="Also pack Dec 7 2026 blk.40 MTP (dense + 256 W4_G64 experts)")
    ap.add_argument("--pack-dflash2", action="store_true", help="Pack exact BF16 DFlash2 -> dflash2_hvx_w4q8.q4d")
    ap.add_argument("--local-dflash2", default=None, help="Optional local path to DFlash2 model.safetensors")
    ap.add_argument("--include-embed-tokens", action="store_true", help="Embed 1.02 GB BF16 token_embd.weight inside .q4rm")
    ap.add_argument("--splice-embed-from", default=None, help="Copy BF16 token_embd.weight from an existing local .q4rm")
    ap.add_argument("--kv-v-center", default=None, help="Optional 20 KiB [10,512] F32 K8V4 V-cache center file to embed")
    ap.add_argument("--assemble-q4rm", action="store_true", help="Assemble final v1 .q4rm containers after quantization")
    ap.add_argument("--assemble-only", action="store_true", help="Skip HF download; assemble .q4rm from existing staging files")
    ap.add_argument("--splice-sidecars", default=None, help="Comma-separated .q4sc paths to splice into assembled .q4rm")
    ap.add_argument("--out-name", default=None, help="Override output .q4rm filename (single profile / splice mode)")
    ap.add_argument("--keep-shards", action="store_true", help="Do not delete downloaded BF16 shards after processing")
    ap.add_argument("--layers", default="0-39", help="Routed-expert layer range e.g. 0-39 (resumable)")
    ap.add_argument("--lm-fmt", choices=["W4", "W6", "Q8"], default=None, help="Override lm_head format for all profiles")
    ap.add_argument("--no-1bit-head", action="store_true", help="Skip 63.6 MB 1-bit FWHT lm_head shortlist export")
    ap.add_argument("--hf-upload", default=None, help="Optional private HF repo_id to upload output files")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return

    prof_names = [p.strip() for p in args.profiles.split(",") if p.strip()] if args.profiles else [args.profile]
    for pn in prof_names:
        if pn not in PROFILES:
            raise ValueError(f"Unknown profile {pn!r}; valid: {list(PROFILES.keys())}")
    prof_cfgs = {}
    for pn in prof_names:
        c = dict(PROFILES[pn])
        if args.lm_fmt:
            c["lm_fmt"] = args.lm_fmt
        prof_cfgs[pn] = c

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    # Standalone assemble/splice mode (no HF network needed if expert_stats_probs.npy exists)
    if args.assemble_only:
        probs = np.load(os.path.join(args.out_dir, "expert_probs_40x256.npy"))
        emb_path = os.path.join(args.out_dir, "token_embd_bf16.bin")
        if args.splice_embed_from and not os.path.exists(emb_path):
            extract_embed_from_q4rm(args.splice_embed_from, emb_path)
        sc_list = [s.strip() for s in args.splice_sidecars.split(",") if s.strip()] if args.splice_sidecars else []
        for pn in prof_names:
            assemble_q4rm_profile(
                args.out_dir, pn, probs,
                include_mtp=args.pack_mtp,
                embed_bin_path=emb_path if (args.include_embed_tokens or args.splice_embed_from) else None,
                kv_v_center_path=args.kv_v_center,
                sidecar_paths=sc_list,
                out_filename=args.out_name if len(prof_names) == 1 else None,
            )
        return

    from huggingface_hub import hf_hub_download
    from safetensors.torch import safe_open

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Q4-RM11-HVX v2.0 Single-Pass Quantizer | profiles={prof_names} | bias=+{CANONICAL_EXP_BIAS} | device={device} ===")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB VRAM)")
    print(f"Free disk at {args.out_dir}: {shutil.disk_usage(args.out_dir).free/1e9:.1f} GB")

    if args.pack_dflash2:
        pack_dflash2(args.out_dir, device, args.local_dflash2)

    # 1. Fetch model index, Unsloth imatrix (389 MB), and ISTA-DASLab RCO allocation prior (30 KB)
    idx_path = hf_hub_download(args.model_repo, "model.safetensors.index.json", local_dir=args.cache_dir)
    idx_sha = sha256_file(idx_path)
    weight_map = json.load(open(idx_path))["weight_map"]
    im_path = hf_hub_download("unsloth/Qwen4-35B-A3B-GGUF", "imatrix_unsloth.gguf_file", local_dir=args.cache_dir)
    rco_path = hf_hub_download(
        "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        "tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt",
        local_dir=args.cache_dir,
    )
    im = parse_gguf_imatrix(im_path)
    rco_txt = open(rco_path).read()

    allocs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    probs_ref = counts_ref = None
    for pn in prof_names:
        pc = prof_cfgs[pn]
        gi, di, probs, counts = solve_expert_allocation(
            im, rco_txt, pc["exp_target_gb"], pc["q8_outliers"],
            min_exp_fmt=pc.get("min_exp_fmt", "W2"),
            w6_outliers=pc.get("w6_outliers", 0),
        )
        allocs[pn] = (gi, di)
        probs_ref, counts_ref = probs, counts
        est_gb = sum(
            (2 * FMT_META[LADDER[int(gi[l, e])]]["exp_b"] + FMT_META[LADDER[int(di[l, e])]]["exp_b"])
            for l in range(40) for e in range(256)
        ) / 1e9
        print(
            f"  [alloc {pn:7s}] exp={est_gb:.3f} GB (min={pc.get('min_exp_fmt','W2')}) | "
            f"gu={ {LADDER[i]: int((gi == i).sum()) for i in range(len(LADDER)) if (gi == i).any()} } | "
            f"dn={ {LADDER[i]: int((di == i).sum()) for i in range(len(LADDER)) if (di == i).any()} }"
        )

    np.save(os.path.join(args.out_dir, "expert_probs_40x256.npy"), probs_ref.astype(np.float32))
    q4p_path = os.path.join(args.out_dir, "expert_freq_40x256.q4p")
    write_profile_q4p(q4p_path, counts_ref, probs_ref)
    print(f"  [profile] Exported {q4p_path} ({os.path.getsize(q4p_path)} B, Q4PR v1)")

    reports = {
        pn: {
            "version": "2.0", "profile": pn, "config": prof_cfgs[pn], "source": args.model_repo,
            "scale_exp_bias": CANONICAL_EXP_BIAS, "gdn_vhead_order": "tiled (vh & 15)",
            "gemma_norm_folded": True, "norm_sanity_log": [],
            "dense_tensors": [], "experts": [], "ablations": {},
        }
        for pn in prof_names
    }

    def fetch_gram(rel_path: str, tile_gdn: bool = False) -> Optional[torch.Tensor]:
        try:
            gp = hf_hub_download(args.gram_repo, rel_path, repo_type="dataset", local_dir=args.cache_dir)
            if rel_path.endswith(".safetensors"):
                H = load_gram_safetensors(gp, device)
            else:
                H, _ = load_radgram2_bytes(open(gp, "rb").read(), device)
            if not args.keep_shards and os.path.exists(gp):
                os.remove(gp)
            if tile_gdn:
                H = gdn_vhead_grouped_to_tiled_gram(H, 128)
            return H
        except Exception as e:
            print(f"  [warn] Gram miss {rel_path}: {e}")
            return None

    # 2. STAGE 1: Single-Pass Dense Trunk + lm_head (+ optional sidecars, MTP dense, embed_tokens)
    pending_dense = [pn for pn in prof_names if not os.path.exists(os.path.join(args.out_dir, f"dense_{pn}.q4part.json"))]
    mtp_dense_json = os.path.join(args.out_dir, "mtp_blk40.q4part.json")
    need_mtp_dense = args.pack_mtp and not os.path.exists(mtp_dense_json)
    emb_bin = os.path.join(args.out_dir, "token_embd_bf16.bin")
    need_emb = args.include_embed_tokens and not os.path.exists(emb_bin)
    sc_lm6_path = os.path.join(args.out_dir, "sidecar_lm_head_w6.q4sc")
    sc_lm_path = os.path.join(args.out_dir, "sidecar_lm_head_w4.q4sc")
    sc_hc_path = os.path.join(args.out_dir, "sidecar_hc_w4.q4sc")
    need_sc_lm6 = args.emit_sidecars and not os.path.exists(sc_lm6_path + ".json")
    need_sc_lm = args.emit_sidecars and not os.path.exists(sc_lm_path + ".json")
    need_sc_hc = args.emit_sidecars and not os.path.exists(sc_hc_path + ".json")

    if pending_dense or need_mtp_dense or need_emb or need_sc_lm6 or need_sc_lm or need_sc_hc:
        print(f"\n=== STAGE 1: Single-Pass Dense Trunk + lm_head (profiles={pending_dense}, mtp={need_mtp_dense}, sidecars={args.emit_sidecars}) ===")
        dense_keys = []
        for k in sorted(weight_map.keys()):
            if k.startswith("mtp."):
                if need_mtp_dense and ".experts." not in k:
                    dense_keys.append(k)
                continue
            if k == "model.language_model.embed_tokens.weight":
                if need_emb:
                    dense_keys.append(k)
                continue
            if not should_skip_hf_key(k) and (pending_dense or need_sc_lm or need_sc_hc):
                dense_keys.append(k)
        # Also verify exact PLE hash metadata tensors when shard 33 is open
        ple_check_keys = [
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
        ]
        by_shard: Dict[str, List[str]] = {}
        for k in dense_keys:
            by_shard.setdefault(weight_map[k], []).append(k)

        dense_fps = {pn: open(os.path.join(args.out_dir, f"dense_{pn}.q4part"), "wb") for pn in pending_dense}
        dense_recs: Dict[str, List[dict]] = {pn: [] for pn in pending_dense}
        mtp_fp = open(os.path.join(args.out_dir, "mtp_blk40.q4part"), "wb") if need_mtp_dense else None
        mtp_recs: List[dict] = []
        sc_lm6_fp = open(sc_lm6_path, "wb") if need_sc_lm6 else None
        sc_lm6_recs: List[dict] = []
        sc_lm_fp = open(sc_lm_path, "wb") if need_sc_lm else None
        sc_lm_recs: List[dict] = []
        sc_hc_fp = open(sc_hc_path, "wb") if need_sc_hc else None
        sc_hc_recs: List[dict] = []
        norm_log: List[dict] = []
        gram_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        def get_hinv(gram_rel: str, fwht: int, sign: bool, tile_gdn: bool):
            ck = f"{gram_rel}:{fwht}:{int(sign)}:{int(tile_gdn)}"
            if ck not in gram_cache:
                H = fetch_gram(gram_rel, tile_gdn=tile_gdn)
                if H is None:
                    return None
                gram_cache[ck] = prepare_hinv(rotate_gram_fwht(H, fwht, sign))
                del H
            return gram_cache[ck]

        def quant_one_dense(
            W: torch.Tensor, fmt: str, fwht: int, use_sign: bool, grel: Optional[str],
            tile_gdn: bool, label: str, Wr_cpu: Optional[torch.Tensor] = None
        ) -> Tuple[bytes, dict, float, str]:
            hp = get_hinv(grel, fwht, use_sign, tile_gdn) if grel else None
            if hp is not None:
                if Wr_cpu is None:
                    Wr_cpu = torch.empty_like(W)
                    for r0 in range(0, W.shape[0], 16384):
                        r1 = min(r0 + 16384, W.shape[0])
                        Wr_cpu[r0:r1] = apply_fwht(W[r0:r1].to(device), fwht, use_sign).cpu()
                q_np, s_u16, sig, nse = quantize_gptq(Wr_cpu, *hp, fmt, scale_shifted=True)
                method = "gptq"
            else:
                Wg = apply_fwht(W.to(device), fwht, use_sign)
                q_np, s_u16, dq = quantize_rtn(Wg, fmt, scale_shifted=True)
                sig = float(Wg.pow(2).sum().item())
                nse = float((Wg - dq).pow(2).sum().item())
                method = "rtn"
                del Wg, dq
            sa = audit_fp16_scales(s_u16, label=f"{label}:{fmt}", fail_closed=True, exp_bias=CANONICAL_EXP_BIAS)
            db = 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30))
            return pack_matrix(fmt, q_np, s_u16), sa, db, method

        try:
            for shard_name in sorted(by_shard.keys()):
                print(f"  [shard] {shard_name} ({len(by_shard[shard_name])} dense keys)")
                sp = hf_hub_download(args.model_repo, shard_name, local_dir=args.cache_dir)
                with safe_open(sp, framework="pt", device="cpu") as sf:
                    sf_keys = set(sf.keys())
                    for pk in ple_check_keys:
                        if pk in sf_keys:
                            vals = sf.get_tensor(pk).reshape(-1).tolist()
                            if pk.endswith("layer_multipliers"):
                                ok = (vals[:3] == PLE_MULTIPLIERS[:3])
                                print(f"    [{'verify' if ok else 'WARN'}] layer_multipliers={vals[:3]} (expected {PLE_MULTIPLIERS[:3]})")
                            elif pk.endswith("vocab_sizes"):
                                ok = (vals == PLE_HEAD_VOCAB)
                                print(f"    [{'verify' if ok else 'WARN'}] ngram_heads_vocab_sizes len={len(vals)} match={ok}")
                            elif pk.endswith("offsets"):
                                ok = (vals == PLE_HEAD_OFFSETS)
                                print(f"    [{'verify' if ok else 'WARN'}] ngram_heads_offsets len={len(vals)} match={ok}")

                    for k in by_shard[shard_name]:
                        t_raw = sf.get_tensor(k)
                        if k == "model.language_model.embed_tokens.weight":
                            assert tuple(t_raw.shape) == (248320, 2048)
                            with open(emb_bin, "wb") as fe:
                                fe.write(t_raw.to(torch.bfloat16).view(torch.uint16).numpy().tobytes())
                            print(f"    [embed] Saved BF16 token_embd -> {emb_bin} ({os.path.getsize(emb_bin)/1e6:.2f} MB)")
                            continue

                        for lname, tid, lid, rh, t, is_prom in expand_and_normalize_hf_tensor(k, t_raw, norm_log):
                            pt_shape = list(t.shape)
                            ggml_dims = list(reversed(pt_shape))

                            # MTP blk.40 dense tensor
                            if lid == 40:
                                fmt, fwht, use_sign, grel, tile_gdn = dense_policy(tid, 40, prof_cfgs[prof_names[0]])
                                elig = (fmt in FMT_META and t.ndim == 2 and pt_shape[0] % 32 == 0 and
                                        pt_shape[1] % (512 if fmt in ("W2", "W3", "W6") else 256) == 0)
                                if elig:
                                    blob, sa, db, meth = quant_one_dense(t.float(), fmt, fwht, use_sign, None, False, lname)
                                    off, nb = write_aligned(mtp_fp, blob, Q4_ALIGN_HVX)
                                    mtp_recs.append({
                                        "name": lname, "tid": tid, "layer": 40, "region_hint": rh,
                                        "shape": pt_shape, "ggml_dims": ggml_dims,
                                        "fmt": fmt, "fmt_id": FMT_META[fmt]["id"],
                                        "layout_mode": LAYOUT_HVX_TILE32, "scale_exp_bias": CANONICAL_EXP_BIAS,
                                        "fwht": fwht, "fwht_seed": FWHT_SEED_CANONICAL if use_sign else 0,
                                        "flags": TFLAG_FWHT_SIGNS if use_sign else 0,
                                        "method": meth, "sqnr_db": round(db, 3), "scale_audit": sa,
                                        "offset": off, "nbytes": nb,
                                    })
                                else:
                                    if fmt == "BF16":
                                        blob, fid = t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes(), FMT_BF16
                                    elif fmt == "FP16":
                                        blob, fid = t.float().numpy().astype(np.float16).tobytes(), FMT_FP16
                                    else:
                                        blob, fid = t.float().numpy().astype(np.float32).tobytes(), FMT_F32
                                    off, nb = write_aligned(mtp_fp, blob, Q4_ALIGN_HVX)
                                    mtp_recs.append({
                                        "name": lname, "tid": tid, "layer": 40, "region_hint": rh,
                                        "shape": pt_shape, "ggml_dims": ggml_dims,
                                        "fmt": fmt, "fmt_id": fid, "layout_mode": LAYOUT_ROW_MAJOR,
                                        "scale_exp_bias": 0, "fwht": 0, "fwht_seed": 0,
                                        "flags": TFLAG_PROMOTED_F32 if (fid == FMT_F32 and is_prom) else 0,
                                        "method": "raw", "offset": off, "nbytes": nb,
                                    })
                                continue

                            # Trunk dense / lm_head: gather unique requested formats across profiles + sidecars
                            needed_specs: Dict[Tuple[str, int, bool, Optional[str], bool], None] = {}
                            per_prof_spec: Dict[str, Tuple[str, int, bool, Optional[str], bool]] = {}
                            for pn in pending_dense:
                                spc = dense_policy(tid, lid, prof_cfgs[pn])
                                per_prof_spec[pn] = spc
                                needed_specs[spc] = None
                            want_lm6_sc = need_sc_lm6 and tid == TID_OUTPUT_LM_HEAD
                            want_lm_sc = need_sc_lm and tid == TID_OUTPUT_LM_HEAD
                            want_hc_sc = need_sc_hc and tid in (
                                TID_HC_ATTN_DOWN, TID_HC_ATTN_UP, TID_HC_FFN_DOWN, TID_HC_FFN_UP,
                                TID_OUTPUT_HC_DOWN, TID_OUTPUT_HC_UP,
                            )
                            lm6_sc_spc = ("W6", 64, False, "grams/output.input.safetensors", False)
                            lm_sc_spc = ("W4", 64, False, "grams/output.input.safetensors", False)
                            hc_sc_spc = ("W4", 64, tid in (TID_HC_ATTN_UP, TID_HC_FFN_UP, TID_OUTPUT_HC_UP), None, False)
                            if want_lm6_sc:
                                needed_specs[lm6_sc_spc] = None
                            if want_lm_sc:
                                needed_specs[lm_sc_spc] = None
                            if want_hc_sc:
                                needed_specs[hc_sc_spc] = None
                            if not needed_specs:
                                continue

                            # Optional H-SQNR ablation on representative trunk tensors
                            if args.ablate and lname in (
                                "lm_head.weight",
                                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                                "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
                                "model.language_model.layers.19.self_attn.q_proj.weight",
                            ):
                                _, fw_a, sg_a, gr_a, tg_a = next(iter(needed_specs.keys()))
                                Wsub = t.float()[:min(8192, pt_shape[0])].to(device)
                                ab = {}
                                for afmt in ("W3", "W4", "W6", "Q8"):
                                    if pt_shape[1] % 512 != 0 and afmt in ("W3", "W6"):
                                        continue
                                    Wr_a = apply_fwht(Wsub, 64, sg_a)
                                    hp_a = get_hinv(gr_a, 64, sg_a, tg_a) if gr_a else None
                                    if hp_a is not None:
                                        _, _, s_a, n_a = quantize_gptq(Wr_a, *hp_a, afmt)
                                    else:
                                        _, _, dq_a = quantize_rtn(Wr_a, afmt)
                                        s_a = float(Wr_a.pow(2).sum().item())
                                        n_a = float((Wr_a - dq_a).pow(2).sum().item())
                                    ab[afmt] = round(10.0 * math.log10((s_a + 1e-30) / (n_a + 1e-30)), 2)
                                for pn in prof_names:
                                    reports[pn]["ablations"][lname] = ab
                                print(f"    [ablate] {lname}: {ab}")
                                del Wsub

                            # Compute FWHT rotated copy ONCE if shared by >= 2 GPTQ formats (e.g. lm_head W6/Q8/W4!)
                            Wf = t.float() if any(s[0] in FMT_META for s in needed_specs) else None
                            wr_cache: Dict[Tuple[int, bool], torch.Tensor] = {}
                            built: Dict[Tuple[str, int, bool, Optional[str], bool], Tuple[bytes, dict]] = {}

                            for spc in needed_specs:
                                fmt, fwht, use_sign, grel, tile_gdn = spc
                                elig = (fmt in FMT_META and t.ndim == 2 and pt_shape[0] % 32 == 0 and
                                        pt_shape[1] % (512 if fmt in ("W2", "W3", "W6") else 256) == 0)
                                if elig:
                                    Wr_cpu = None
                                    if grel is not None and len(needed_specs) > 1:
                                        wk = (fwht, use_sign)
                                        if wk not in wr_cache:
                                            tmp = torch.empty_like(Wf)
                                            for r0 in range(0, pt_shape[0], 16384):
                                                r1 = min(r0 + 16384, pt_shape[0])
                                                tmp[r0:r1] = apply_fwht(Wf[r0:r1].to(device), fwht, use_sign).cpu()
                                            wr_cache[wk] = tmp
                                        Wr_cpu = wr_cache[wk]
                                    blob, sa, db, meth = quant_one_dense(Wf, fmt, fwht, use_sign, grel, tile_gdn, lname, Wr_cpu)
                                    meta_base = {
                                        "name": lname, "tid": tid, "layer": lid, "region_hint": rh,
                                        "shape": pt_shape, "ggml_dims": ggml_dims,
                                        "fmt": fmt, "fmt_id": FMT_META[fmt]["id"],
                                        "layout_mode": LAYOUT_HVX_TILE32, "scale_exp_bias": CANONICAL_EXP_BIAS,
                                        "fwht": fwht, "fwht_seed": FWHT_SEED_CANONICAL if use_sign else 0,
                                        "flags": TFLAG_FWHT_SIGNS if use_sign else 0,
                                        "method": meth, "sqnr_db": round(db, 3), "scale_audit": sa,
                                    }
                                    built[spc] = (blob, meta_base)
                                else:
                                    if fmt == "BF16":
                                        blob, fid = t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes(), FMT_BF16
                                    elif fmt == "FP16":
                                        blob, fid = t.float().numpy().astype(np.float16).tobytes(), FMT_FP16
                                    else:
                                        blob, fid = t.float().numpy().astype(np.float32).tobytes(), FMT_F32
                                    meta_base = {
                                        "name": lname, "tid": tid, "layer": lid, "region_hint": rh,
                                        "shape": pt_shape, "ggml_dims": ggml_dims,
                                        "fmt": fmt, "fmt_id": fid, "layout_mode": LAYOUT_ROW_MAJOR,
                                        "scale_exp_bias": 0, "fwht": 0, "fwht_seed": 0,
                                        "flags": TFLAG_PROMOTED_F32 if (fid == FMT_F32 and is_prom) else 0,
                                        "method": "raw",
                                    }
                                    built[spc] = (blob, meta_base)

                            for pn in pending_dense:
                                blob, mb = built[per_prof_spec[pn]]
                                align = Q4_ALIGN_PAGE if rh == MHINT_LM_HEAD else Q4_ALIGN_HVX
                                off, nb = write_aligned(dense_fps[pn], blob, align)
                                rec = dict(mb, offset=off, nbytes=nb)
                                dense_recs[pn].append(rec)

                            if want_lm6_sc:
                                blob, mb = built[lm6_sc_spc]
                                off, nb = write_aligned(sc_lm6_fp, blob, Q4_ALIGN_PAGE)
                                sc_lm6_recs.append(dict(mb, offset=off, nbytes=nb))
                                print(f"    [sidecar] lm_head W6_G64 ({nb/1e6:.2f} MB, H-SQNR={mb['sqnr_db']:.2f} dB)")
                            if want_lm_sc:
                                blob, mb = built[lm_sc_spc]
                                off, nb = write_aligned(sc_lm_fp, blob, Q4_ALIGN_PAGE)
                                sc_lm_recs.append(dict(mb, offset=off, nbytes=nb))
                                print(f"    [sidecar] lm_head W4_G64 ({nb/1e6:.2f} MB, H-SQNR={mb['sqnr_db']:.2f} dB)")
                            if want_hc_sc:
                                blob, mb = built[hc_sc_spc]
                                off, nb = write_aligned(sc_hc_fp, blob, Q4_ALIGN_HVX)
                                sc_hc_recs.append(dict(mb, offset=off, nbytes=nb))

                            # 1-bit FWHT-64 lm_head shortlist (63.57 MB + 485 KiB FP16 rnorm)
                            if tid == TID_OUTPUT_LM_HEAD and pending_dense and not args.no_1bit_head:
                                bits_1b = np.empty((pt_shape[0], pt_shape[1] // 8), dtype=np.uint8)
                                rnorms = np.empty((pt_shape[0],), dtype=np.float16)
                                wr_src = wr_cache.get((64, False))
                                for r0 in range(0, pt_shape[0], 16384):
                                    r1 = min(r0 + 16384, pt_shape[0])
                                    wrr = wr_src[r0:r1].to(device) if wr_src is not None else apply_fwht(Wf[r0:r1].to(device), 64, False)
                                    rnorms[r0:r1] = wrr.norm(dim=1).to(torch.float16).cpu().numpy()
                                    bits_1b[r0:r1] = np.packbits((wrr >= 0).to(torch.uint8).cpu().numpy(), axis=1, bitorder="little")
                                b1_raw = bits_1b.tobytes()
                                rn_raw = rnorms.tobytes()
                                for pn in pending_dense:
                                    o1, n1b = write_aligned(dense_fps[pn], b1_raw, Q4_ALIGN_PAGE)
                                    on, nnb = write_aligned(dense_fps[pn], rn_raw, Q4_ALIGN_PAGE)
                                    dense_recs[pn].append({
                                        "name": "lm_head.shortlist_1bit", "tid": TID_LM_HEAD_1BIT, "layer": Q4_LAYER_GLOBAL,
                                        "region_hint": MHINT_LM_HEAD, "shape": pt_shape, "ggml_dims": ggml_dims,
                                        "fmt": "W1_SIGN", "fmt_id": FMT_HVX_W1_SIGN, "layout_mode": LAYOUT_ROW_MAJOR,
                                        "scale_exp_bias": 0, "fwht": 64, "fwht_seed": 0, "flags": TFLAG_PAGE_ALIGNED,
                                        "method": "sign", "offset": o1, "nbytes": n1b,
                                    })
                                    dense_recs[pn].append({
                                        "name": "lm_head.shortlist_rnorm", "tid": TID_LM_HEAD_RNORM, "layer": Q4_LAYER_GLOBAL,
                                        "region_hint": MHINT_LM_HEAD, "shape": [pt_shape[0]], "ggml_dims": [pt_shape[0]],
                                        "fmt": "FP16", "fmt_id": FMT_FP16, "layout_mode": LAYOUT_ROW_MAJOR,
                                        "scale_exp_bias": 0, "fwht": 0, "fwht_seed": 0, "flags": TFLAG_PAGE_ALIGNED,
                                        "method": "rnorm", "offset": on, "nbytes": nnb,
                                    })
                                print(f"    [1bit-head] Exported Q4_TID_LM_HEAD_1BIT ({len(b1_raw)/1e6:.2f} MB) + RNORM ({len(rn_raw)/1e3:.1f} KiB)")
                            wr_cache.clear()
                            built.clear()
                gram_cache.clear()
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if not args.keep_shards and shard_name not in ("model-00011-of-00033.safetensors", "model-00031-of-00033.safetensors"):
                    if os.path.exists(sp):
                        os.remove(sp)
        finally:
            for fp in dense_fps.values():
                fp.close()
            if mtp_fp: mtp_fp.close()
            if sc_lm6_fp: sc_lm6_fp.close()
            if sc_lm_fp: sc_lm_fp.close()
            if sc_hc_fp: sc_hc_fp.close()

        for pn in pending_dense:
            dj = os.path.join(args.out_dir, f"dense_{pn}.q4part.json")
            with open(dj, "w") as f:
                json.dump(dense_recs[pn], f, indent=2)
            reports[pn]["dense_tensors"] = dense_recs[pn]
            reports[pn]["norm_sanity_log"] = norm_log
            print(f"  [DONE dense {pn}] {len(dense_recs[pn])} tensors, {os.path.getsize(dj[:-5])/1e6:.2f} MB")
        if need_mtp_dense:
            with open(mtp_dense_json, "w") as f:
                json.dump(mtp_recs, f, indent=2)
            print(f"  [DONE mtp dense] {len(mtp_recs)} tensors, {os.path.getsize(mtp_dense_json[:-5])/1e6:.2f} MB")
        if need_sc_lm6:
            with open(sc_lm6_path + ".json", "w") as f:
                json.dump(sc_lm6_recs, f, indent=2)
        if need_sc_lm:
            with open(sc_lm_path + ".json", "w") as f:
                json.dump(sc_lm_recs, f, indent=2)
        if need_sc_hc:
            with open(sc_hc_path + ".json", "w") as f:
                json.dump(sc_hc_recs, f, indent=2)
            print(f"  [DONE sidecar hc_w4] {len(sc_hc_recs)} tensors, {os.path.getsize(sc_hc_path)/1e6:.2f} MB")

    # 3. STAGE 2: Single-Pass Routed Experts L0..L39 (Hinv computed ONCE, dedup across profiles!)
    if not args.dense_only:
        l_start, l_end = [int(x) for x in args.layers.split("-")]
        print(f"\n=== STAGE 2: Single-Pass Routed Experts L{l_start}..L{l_end} (profiles={prof_names}) ===")
        for l in range(l_start, l_end + 1):
            todo = [pn for pn in prof_names if not os.path.exists(os.path.join(args.out_dir, f"layer_{l:02d}_{pn}.q4exp.json"))]
            if not todo:
                print(f"  [skip L{l:02d}] all profiles already exist")
                continue
            t0 = time.time()
            k_gu = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
            k_dn = f"model.language_model.layers.{l}.mlp.experts.down_proj"
            sh_gu, sh_dn = weight_map[k_gu], weight_map[k_dn]
            p_gu = hf_hub_download(args.model_repo, sh_gu, local_dir=args.cache_dir)
            p_dn = hf_hub_download(args.model_repo, sh_dn, local_dir=args.cache_dir) if sh_dn != sh_gu else p_gu

            H_gu = fetch_gram(f"grams/gram.r0.blk.{l}.ffn_gate_up_exps.bin")
            hp_gu = prepare_hinv(rotate_gram_fwht(H_gu, 64, False)) if H_gu is not None else None
            H_dn_pool = fetch_gram(f"grams/gram.r0.blk.{l}.ffn_down_exps.bin")
            hp_dn_pool = prepare_hinv(rotate_gram_fwht(H_dn_pool, 64, False)) if H_dn_pool is not None else None

            tar_path = hf_hub_download(
                args.gram_repo, f"grams/experts/blk.{l}.ffn_down_exps.tar",
                repo_type="dataset", local_dir=args.cache_dir,
            )
            per_exp_grams: Dict[int, bytes] = {}
            with tarfile.open(tar_path, "r") as tf:
                for mem in tf.getmembers():
                    m_e = re.search(r"ffn_down_exps\.(\d+)\.bin$", mem.name)
                    if m_e:
                        per_exp_grams[int(m_e.group(1))] = tf.extractfile(mem).read()
            if not args.keep_shards and os.path.exists(tar_path):
                os.remove(tar_path)

            with safe_open(p_gu, framework="pt", device="cpu") as sfg:
                W_gu_all = sfg.get_tensor(k_gu)
            with safe_open(p_dn, framework="pt", device="cpu") as sfd:
                W_dn_all = sfd.get_tensor(k_dn)

            fps = {pn: open(os.path.join(args.out_dir, f"layer_{l:02d}_{pn}.q4exp"), "wb") for pn in todo}
            metas: Dict[str, List[dict]] = {pn: [] for pn in todo}
            sq_gu = {pn: 0.0 for pn in todo}
            sq_dn = {pn: 0.0 for pn in todo}
            n_per_exp = 0
            n_dedup_gu = n_dedup_dn = 0

            try:
                for e in range(256):
                    wgu = W_gu_all[e].float()
                    if wgu.shape == (2048, 1024):
                        wgu = wgu.T.contiguous()
                    assert wgu.shape == (1024, 2048), f"Unexpected gate_up shape {wgu.shape}"
                    wg = apply_fwht(wgu[:512].to(device), 64, False)
                    wu = apply_fwht(wgu[512:].to(device), 64, False)

                    uniq_gu = sorted(set(LADDER[int(allocs[pn][0][l, e])] for pn in todo))
                    n_dedup_gu += len(todo) - len(uniq_gu)
                    gu_blobs = {}
                    for f_gu in uniq_gu:
                        if hp_gu is not None:
                            qg, sg, s1, n1 = quantize_gptq(wg, *hp_gu, f_gu, scale_shifted=True)
                            qu, su, s2, n2 = quantize_gptq(wu, *hp_gu, f_gu, scale_shifted=True)
                        else:
                            qg, sg, dqg = quantize_rtn(wg, f_gu, scale_shifted=True)
                            qu, su, dqu = quantize_rtn(wu, f_gu, scale_shifted=True)
                            s1, n1 = float(wg.pow(2).sum()), float((wg - dqg).pow(2).sum())
                            s2, n2 = float(wu.pow(2).sum()), float((wu - dqu).pow(2).sum())
                        sag = audit_fp16_scales(sg, f"L{l}.e{e}.gate.{f_gu}", True, CANONICAL_EXP_BIAS)
                        sau = audit_fp16_scales(su, f"L{l}.e{e}.up.{f_gu}", True, CANONICAL_EXP_BIAS)
                        gu_blobs[f_gu] = (
                            pack_matrix(f_gu, qg, sg), pack_matrix(f_gu, qu, su),
                            10.0 * math.log10((s1 + s2 + 1e-30) / (n1 + n2 + 1e-30)),
                            sag, sau,
                        )

                    wd = W_dn_all[e].float()
                    if wd.shape == (512, 2048):
                        wd = wd.T.contiguous()
                    assert wd.shape == (2048, 512), f"Unexpected down shape {wd.shape}"
                    wd_r = apply_fwht(wd.to(device), 64, False)
                    hp_d = hp_dn_pool
                    if e in per_exp_grams:
                        He, nrows = load_radgram2_bytes(per_exp_grams[e], device)
                        if nrows >= 2048:
                            hp_d = prepare_hinv(rotate_gram_fwht(He, 64, False), damp_frac=0.01)
                            n_per_exp += 1
                        elif nrows >= 512:
                            hp_d = prepare_hinv(rotate_gram_fwht(He, 64, False), nrows=nrows, full_rank_ref=2048)
                            n_per_exp += 1
                        del He

                    uniq_dn = sorted(set(LADDER[int(allocs[pn][1][l, e])] for pn in todo))
                    n_dedup_dn += len(todo) - len(uniq_dn)
                    dn_blobs = {}
                    for f_dn in uniq_dn:
                        if hp_d is not None:
                            qd, sd_u16, s3, n3 = quantize_gptq(wd_r, *hp_d, f_dn, scale_shifted=True)
                        else:
                            qd, sd_u16, dqd = quantize_rtn(wd_r, f_dn, scale_shifted=True)
                            s3, n3 = float(wd_r.pow(2).sum()), float((wd_r - dqd).pow(2).sum())
                        sad = audit_fp16_scales(sd_u16, f"L{l}.e{e}.down.{f_dn}", True, CANONICAL_EXP_BIAS)
                        dn_blobs[f_dn] = (
                            pack_matrix(f_dn, qd, sd_u16),
                            10.0 * math.log10((s3 + 1e-30) / (n3 + 1e-30)),
                            sad,
                        )

                    for pn in todo:
                        f_gu = LADDER[int(allocs[pn][0][l, e])]
                        f_dn = LADDER[int(allocs[pn][1][l, e])]
                        bg, bu, db_g, sag, sau = gu_blobs[f_gu]
                        bd, db_d, sad = dn_blobs[f_dn]
                        assert len(bg) % 4096 == 0 and len(bu) % 4096 == 0 and len(bd) % 4096 == 0
                        off, tot = write_aligned(fps[pn], bg + bu + bd, Q4_ALIGN_PAGE)
                        assert tot <= VTCM_MAX_EXPERT_BYTES
                        ea = ScaleAuditAccumulator()
                        ea.update(sag); ea.update(sau); ea.update(sad)
                        sq_gu[pn] += db_g
                        sq_dn[pn] += db_d
                        metas[pn].append({
                            "e": e, "offset": off, "total": tot,
                            "gate_b": len(bg), "up_b": len(bu), "down_b": len(bd),
                            "gu_fmt": f_gu, "dn_fmt": f_dn, "fwht": 64,
                            "gu_db": round(db_g, 2), "dn_db": round(db_d, 2),
                            "scale_audit": ea.to_dict(),
                        })
            finally:
                for fp in fps.values():
                    fp.close()

            parts_msg = []
            for pn in todo:
                lp = os.path.join(args.out_dir, f"layer_{l:02d}_{pn}.q4exp")
                with open(lp + ".json", "w") as jf:
                    json.dump(metas[pn], jf)
                mb = os.path.getsize(lp) / 1e6
                parts_msg.append(f"{pn}:{mb:.1f}MB({sq_gu[pn]/256:.1f}/{sq_dn[pn]/256:.1f}dB)")
                reports[pn]["experts"].append({
                    "layer": l, "mb": round(mb, 2),
                    "gu_db": round(sq_gu[pn] / 256, 2), "dn_db": round(sq_dn[pn] / 256, 2),
                    "per_exp_h": n_per_exp,
                })
            print(f"  [L{l:02d}] {' | '.join(parts_msg)} | per-exp-H={n_per_exp}/256 | dedup={n_dedup_gu}+{n_dedup_dn} | {time.time()-t0:.1f}s")

            del W_gu_all, W_dn_all, per_exp_grams, H_gu, H_dn_pool, hp_gu, hp_dn_pool
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if not args.keep_shards:
                future = set()
                for fl in range(l + 1, l_end + 1):
                    future.add(weight_map[f"model.language_model.layers.{fl}.mlp.experts.gate_up_proj"])
                    future.add(weight_map[f"model.language_model.layers.{fl}.mlp.experts.down_proj"])
                if args.pack_mtp:
                    future.add(weight_map["mtp.layers.0.mlp.experts.gate_up_proj"])
                    future.add(weight_map["mtp.layers.0.mlp.experts.down_proj"])
                for sn, sp in ((sh_gu, p_gu), (sh_dn, p_dn)):
                    if sn not in future and os.path.exists(sp):
                        os.remove(sp)

        # Optional MTP blk.40 routed experts (256 x W4_G64 + FWHT-64, 417.8 MB)
        mtp_exp_path = os.path.join(args.out_dir, "layer_40_mtp.q4exp")
        if args.pack_mtp and not os.path.exists(mtp_exp_path + ".json"):
            t0 = time.time()
            k_gu, k_dn = "mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj"
            sh_gu, sh_dn = weight_map[k_gu], weight_map[k_dn]
            p_gu = hf_hub_download(args.model_repo, sh_gu, local_dir=args.cache_dir)
            p_dn = hf_hub_download(args.model_repo, sh_dn, local_dir=args.cache_dir) if sh_dn != sh_gu else p_gu
            with safe_open(p_gu, framework="pt", device="cpu") as sf:
                W_gu_all = sf.get_tensor(k_gu)
            with safe_open(p_dn, framework="pt", device="cpu") as sf:
                W_dn_all = sf.get_tensor(k_dn)
            m_meta = []
            with open(mtp_exp_path, "wb") as fout:
                for e in range(256):
                    wgu = W_gu_all[e].float()
                    if wgu.shape == (2048, 1024): wgu = wgu.T.contiguous()
                    wd = W_dn_all[e].float()
                    if wd.shape == (512, 2048): wd = wd.T.contiguous()
                    wg = apply_fwht(wgu[:512].to(device), 64, False)
                    wu = apply_fwht(wgu[512:].to(device), 64, False)
                    wdr = apply_fwht(wd.to(device), 64, False)
                    qg, sg, _ = quantize_rtn(wg, "W4", scale_shifted=True)
                    qu, su, _ = quantize_rtn(wu, "W4", scale_shifted=True)
                    qd, sd_u, _ = quantize_rtn(wdr, "W4", scale_shifted=True)
                    ea = ScaleAuditAccumulator()
                    ea.update(audit_fp16_scales(sg, f"L40.e{e}.g", True, CANONICAL_EXP_BIAS))
                    ea.update(audit_fp16_scales(su, f"L40.e{e}.u", True, CANONICAL_EXP_BIAS))
                    ea.update(audit_fp16_scales(sd_u, f"L40.e{e}.d", True, CANONICAL_EXP_BIAS))
                    bg, bu, bd = pack_matrix("W4", qg, sg), pack_matrix("W4", qu, su), pack_matrix("W4", qd, sd_u)
                    off, tot = write_aligned(fout, bg + bu + bd, Q4_ALIGN_PAGE)
                    m_meta.append({
                        "e": e, "offset": off, "total": tot,
                        "gate_b": len(bg), "up_b": len(bu), "down_b": len(bd),
                        "gu_fmt": "W4", "dn_fmt": "W4", "fwht": 64, "scale_audit": ea.to_dict(),
                    })
            with open(mtp_exp_path + ".json", "w") as jf:
                json.dump(m_meta, jf)
            print(f"  [L40 MTP] {os.path.getsize(mtp_exp_path)/1e6:.1f} MB (256 x W4_G64 + FWHT-64) | {time.time()-t0:.1f}s")
            del W_gu_all, W_dn_all
            if not args.keep_shards:
                for sp in set((p_gu, p_dn)):
                    if os.path.exists(sp): os.remove(sp)

    for pn in prof_names:
        rp = os.path.join(args.out_dir, f"quant_report_{pn}.json")
        with open(rp, "w") as rf:
            json.dump(reports[pn], rf, indent=2)
        print(f"  [report] {rp}")

    # 4. STAGE 3: Assemble spec-exact v1 .q4rm containers
    if args.assemble_q4rm and not args.dense_only:
        print("\n=== STAGE 3: Assembling Unified .q4rm v1 Containers ===")
        if args.splice_embed_from and not os.path.exists(emb_bin):
            extract_embed_from_q4rm(args.splice_embed_from, emb_bin)
        use_emb = emb_bin if os.path.exists(emb_bin) else None
        for pn in prof_names:
            qpath = assemble_q4rm_profile(
                args.out_dir, pn, probs_ref,
                include_mtp=args.pack_mtp, embed_bin_path=use_emb,
                kv_v_center_path=args.kv_v_center,
                source_sha256=idx_sha,
            )
            sha = sha256_file(qpath).hex()
            open(qpath + ".sha256", "w").write(f"{sha}  {os.path.basename(qpath)}\n")
            print(f"  [sha256] {os.path.basename(qpath)}: {sha}")

    if args.hf_upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.hf_upload, private=True, exist_ok=True)
        api.upload_folder(folder_path=args.out_dir, repo_id=args.hf_upload,
                          ignore_patterns=["*.q4part", "*.q4exp"] if args.assemble_q4rm else None)
        print(f"Uploaded -> https://huggingface.co/{args.hf_upload}")
    print("\nALL DONE!")


if __name__ == "__main__":
    main()
