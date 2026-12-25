#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
export_ac_dense_sidecars.py — Export ALL AlphaCentauri Distilled Dense, Control,
PLE & lm_head Parameters from `fitq_model_ac` into Harmony `.q4sc` Sidecars.

Captures 100% of AlphaCentauri's ~191M distilled non-expert parameters stored in
`radbrad86/fitq@c913cf2e22` (`exact_control` + `exact_dense` + `s_row_dense` +
`s_row_head` + Layer-1 `ple_proj`) — 899 trunk dense/control tensors + `lm_head`
= 900 exact `(tid, layer_id)` entries matching `V2_base` (`qwen4_rm11_A_iq_v2.q4rm`)
1:1 — and emits atomic, verified sidecars ready for `merge_v4_fitq_q4rm.py` +
lossless 0-ULP `tools/pack_p12_q4rm.py` (`HVX_P12_BF16`):

  1. `<out-dir>/ac_dense_all.q4sc` + `.q4sc.json`
       All 899 trunk dense & control tensors (`layer in 0..39` + global `tid=3,4,5`),
       preserving every Harmony v1.0 / Hexagon v81 fast-path contract:
         - Gemma RMSNorm `(1 + w)` folding on all 13 Gemma norm types
         - Direct gamma (NO `+1.0`) on `linear_attn.norm.weight` (`TID_SSM_NORM=25`)
         - `-exp(A_log)` pre-negation (`TID_SSM_A=23`) + GDN V-head grouped->tiled
           reordering across all 8 GDN V-head tensors (`in_proj_qkv[4096:]`,
           `in_proj_z`, `in_proj_b`, `in_proj_a`, `A_log`, `dt_bias`,
           `conv1d[4096:]`, `out_proj` cols)
         - `self_attn.indexer.index_qk_proj` `[640,2048]` split -> `tid=46` + `tid=47`
         - `conv1d` `[8192,1,4]` -> `[8192,4]` F32 promoted (`tid=21, 64`)
         - `hc_*_inject` (`tid=17,19`) & `ssm_beta`/`ssm_alpha` (`tid=29,30`) in `Q4_QT_F16`
           for live `arm23a` fused mHC & GDN fast paths
         - `hc_*_up` (`tid=5,12,15`) in `Q8_G64 TILE32` with `Q4_TFLAG_FWHT_SIGNS` +
           `fwht_seed=0x5134524D` for live `arm23a` 32-ch fused mHC (`-26%`)
         - LookAtMyQuant v4 exact BF16 pins (`v4-hybrid` default): `ple_proj` +
           `indexer` + `routers` in exact `BF16` (`105 MiB` raw -> `~79 MiB` post-P12),
           yielding `1,594.34 MiB` total dense post-P12 (`-13.93 MiB` vs `V4_base`!)
  2. `<out-dir>/lm_head_w6_g64.q4sc` + `.q4sc.json`
       Distilled `lm_head.weight` (`tid=2`, dequantized via `HxFile.weight()` with
       AlphaCentauri's updated `s_row_head`) quantized to `W6_G64 TILE32`
       (`378.91 MiB`, `FWHT-64`, `flags=Q4_TFLAG_PAGE_ALIGNED|Q4_TFLAG_FWHT_SIGNS`,
       `fwht_seed=0x5134524D`, `scale_exp_bias=+7`, `subnormal=0`).
  3. `<out-dir>/ple_proj_bf16.q4sc` + `.q4sc.json`
       Standalone Layer-1 `ple.{key,value}_proj.weight` (`tid=60,61`, `40.00 MiB` BF16).
  4. Optional `--extract-experts-dir <layers_pt_ac>` invoking
     `colab_v4_v104_driver.extract_all_layers_from_fitq()` on `fitq_model_ac`.

Quick Usage:
  python hw_quant/v4/export_ac_dense_sidecars.py --selftest
  python hw_quant/v4/export_ac_dense_sidecars.py \\
      --fitq-model /content/v4_v104/fitq_model_ac \\
      --fitq-repo /content/fitq-ac \\
      --out-dir /content/v4_v104/sidecars_ac \\
      --dense-policy v4-hybrid \\
      --extract-experts-dir /content/v4_v104/layers_pt_ac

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
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
HW_QUANT_DIR = THIS_DIR.parent
REPO_ROOT = HW_QUANT_DIR.parent

# =============================================================================
# 0. Canonical Harmony ABI Constants (1:1 Parity with `include/q4_format.h`)
# =============================================================================

Q4_MAGIC_RM = 0x4D523451
Q4_FORMAT_VERSION = 0x00010000
Q4_ALIGN_VEC = 128
Q4_ALIGN_PAGE = 4096
Q4_LAYER_GLOBAL = 0xFFFF

Q4_FWHT_SEED_CANONICAL = 0x5134524D  # "Q4RM"
Q4_FWHT_SIGN_LO = 0x9D36C6A3596AC534  # popcount == 32

# Quantization types (`q4_qtype_t`)
Q4_QT_F32 = 0
Q4_QT_F16 = 1
Q4_QT_BF16 = 2
Q4_QT_HVX_Q8_G64 = 40
Q4_QT_HVX_W6_G64 = 41
Q4_QT_HVX_FITQ_T2 = 60
Q4_QT_HVX_FITQ_T2P5 = 61
Q4_QT_HVX_FITQ_T3 = 62
Q4_QT_HVX_FITQ_T4 = 63

# Layout & swizzle modes
Q4_LAYOUT_ROW_MAJOR = 3
Q4_LAYOUT_HVX_TILE32 = 5
Q4_LAYOUT_HVX_FITQ32 = 7
Q4_SWZ_NONE = 0
Q4_SWZ_HVX_TILE32 = 5

# FITQ FTQ1 header constants (1:1 with include/q4_format.h & merge_v4_fitq_q4rm.py)
Q4_FITQ_MAT_MAGIC = 0x31515446  # "FTQ1" LE
Q4_FITQ_FLAG_IN_SIGNS = 1 << 0
Q4_FITQ_FLAG_OUT_SIGNS = 1 << 1
Q4_FITQ_FLAG_POST_SV = 1 << 2
_FTQ1_HDR_FMT = "<I4H2IfI4I84s"
assert struct.calcsize(_FTQ1_HDR_FMT) == 128
FITQ_T4_WC = 32
FITQ_T4_CODE_ID = 3
FITQ_T4_C256 = 7296
FITQ_T4_UNIT_F32 = 0.120198838412761690  # 0x3DF62ACF (0-ULP vs fitq_ref.h)
_FITQ_SYA_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
_FITQ_Q3_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
_FITQ_Q3_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

# Tensor flags (`q4_tensor_desc_t.flags`)
Q4_TFLAG_PAGE_ALIGNED = 1 << 4   # 0x010
Q4_TFLAG_PROMOTED_F32 = 1 << 6   # 0x040
Q4_TFLAG_FWHT_SIGNS = 1 << 7     # 0x080

# Region hints (`q4_mem_hint_t`)
Q4_MHINT_DENSE = 0
Q4_MHINT_LM_HEAD = 1

# Tensor IDs (`q4_tensor_id_t`)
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
Q4_TID_KV_V_CENTER = 50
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

QSA_LAYERS = frozenset(range(3, 40, 4))  # {3,7,11,15,19,23,27,31,35,39}
GDN_LAYERS = frozenset(l for l in range(40) if l not in QSA_LAYERS)

# V2_base (`qwen4_rm11_A_iq_v2.q4rm`) canonical per-layer Q8 vs W6 split
V2_HI_LAYERS_Q8 = frozenset((0, 1, 38, 39))
V2_SSM_OUT_W6_LAYERS = frozenset((2, 4, 5, 6, 8, 9, 10, 14, 16, 18, 20))  # other 19 GDN layers = Q8_G64

# Scale shift (`scale_exp_bias = +7`, exact match with V2_base & dsp/q4_dequant_ref.c)
Q4_TILE32_EXP_BIAS = 7
Q4_TILE32_SHIFT = float(1 << Q4_TILE32_EXP_BIAS)  # 128.0
FP16_MIN_NORMAL = 6.103515625e-5                  # 2^-14
FP16_MAX_NORMAL = 65504.0

_TDESC_FMT = "<QQ4I6I6I4I4H4BIbB14s"
assert struct.calcsize(_TDESC_FMT) == 128

# Dense encoding policies: which 2D dense TIDs stay exact BF16 (compressed -25% 0-ULP by pack_p12_q4rm.py)
DENSE_POLICY_BF16_TIDS: Dict[str, frozenset] = {
    "match-v2":        frozenset({Q4_TID_FFN_GATE_INP, Q4_TID_PLE_KEY, Q4_TID_PLE_VALUE}),
    "v4-hybrid":       frozenset({Q4_TID_FFN_GATE_INP, Q4_TID_PLE_KEY, Q4_TID_PLE_VALUE,
                                  Q4_TID_INDEXER_Q_PROJ, Q4_TID_INDEXER_K_PROJ}),
    "v4-exact-kv":     frozenset({Q4_TID_FFN_GATE_INP, Q4_TID_PLE_KEY, Q4_TID_PLE_VALUE,
                                  Q4_TID_INDEXER_Q_PROJ, Q4_TID_INDEXER_K_PROJ,
                                  Q4_TID_ATTN_K, Q4_TID_ATTN_V}),
    "exact-bf16-safe": frozenset({Q4_TID_FFN_GATE_INP, Q4_TID_PLE_KEY, Q4_TID_PLE_VALUE,
                                  Q4_TID_INDEXER_Q_PROJ, Q4_TID_INDEXER_K_PROJ,
                                  Q4_TID_ATTN_K, Q4_TID_ATTN_V,
                                  Q4_TID_FFN_GATE_SHEXP, Q4_TID_FFN_UP_SHEXP, Q4_TID_FFN_DOWN_SHEXP}),
    "exact-bf16-all":  frozenset({Q4_TID_FFN_GATE_INP, Q4_TID_PLE_KEY, Q4_TID_PLE_VALUE,
                                  Q4_TID_INDEXER_Q_PROJ, Q4_TID_INDEXER_K_PROJ,
                                  Q4_TID_ATTN_K, Q4_TID_ATTN_V,
                                  Q4_TID_FFN_GATE_SHEXP, Q4_TID_FFN_UP_SHEXP, Q4_TID_FFN_DOWN_SHEXP,
                                  Q4_TID_OUTPUT_HC_DOWN, Q4_TID_OUTPUT_HC_UP,
                                  Q4_TID_HC_ATTN_DOWN, Q4_TID_HC_ATTN_UP,
                                  Q4_TID_HC_FFN_DOWN, Q4_TID_HC_FFN_UP}),
}

# Tensors that MUST stay Q4_QT_F16 (`ROW_MAJOR`, `fwht=0`) for live arm23a fused mHC / GDN fast paths
F16_FASTPATH_TIDS = frozenset({
    Q4_TID_HC_ATTN_INJECT, Q4_TID_HC_FFN_INJECT,
    Q4_TID_SSM_BETA, Q4_TID_SSM_ALPHA,
})

# Tensors requiring Rademacher FWHT-64 signs (`Q4_TFLAG_FWHT_SIGNS` + `Q4_FWHT_SEED_CANONICAL`)
SIGNED_FWHT_TIDS = frozenset({
    Q4_TID_OUTPUT_HC_UP, Q4_TID_HC_ATTN_UP, Q4_TID_HC_FFN_UP, Q4_TID_OUTPUT_LM_HEAD,
})

# Wave-12: Dense attention/GDN matrices eligible for native zero-dequant FTQ1 (FITQ-t4) packing
NATIVE_FITQ_T4_DENSE_TIDS = frozenset({
    Q4_TID_GDN_QKV,      # 27: linear_attn.in_proj_qkv [8192, 2048]
    Q4_TID_GDN_GATE,     # 28: linear_attn.in_proj_z   [4096, 2048]
    Q4_TID_SSM_OUT,      # 26: linear_attn.out_proj    [2048, 4096]
    Q4_TID_ATTN_Q,       # 40: self_attn.q_proj        [8192, 2048]
    Q4_TID_ATTN_OUTPUT,  # 45: self_attn.o_proj        [2048, 4096]
})
_NATIVE_FITQ_SUBKEY_TO_TID: Dict[str, int] = {
    "linear_attn.in_proj_qkv.weight": Q4_TID_GDN_QKV,
    "linear_attn.in_proj_z.weight":   Q4_TID_GDN_GATE,
    "linear_attn.out_proj.weight":    Q4_TID_SSM_OUT,
    "self_attn.q_proj.weight":        Q4_TID_ATTN_Q,
    "self_attn.o_proj.weight":        Q4_TID_ATTN_OUTPUT,
}

# Exact canonical shapes `(tid -> (expected_shape_tuple, is_f32_control))` in row-major PyTorch/NumPy order
CANONICAL_TID_SHAPES: Dict[int, Tuple[Tuple[int, ...], bool]] = {
    Q4_TID_OUTPUT_LM_HEAD:     ((248320, 2048), False),
    Q4_TID_OUTPUT_HC_NORM:     ((8192,),        True),
    Q4_TID_OUTPUT_HC_DOWN:     ((256, 8192),    False),
    Q4_TID_OUTPUT_HC_UP:       ((8192, 256),    False),
    Q4_TID_HC_ATTN_NORM:       ((8192,),        True),
    Q4_TID_HC_ATTN_DOWN:       ((256, 8192),    False),
    Q4_TID_HC_ATTN_INJECT:     ((4, 8192),      False),
    Q4_TID_HC_ATTN_UP:         ((8192, 256),    False),
    Q4_TID_HC_FFN_NORM:        ((8192,),        True),
    Q4_TID_HC_FFN_DOWN:        ((256, 8192),    False),
    Q4_TID_HC_FFN_INJECT:      ((4, 8192),      False),
    Q4_TID_HC_FFN_UP:          ((8192, 256),    False),
    Q4_TID_SSM_CONV1D:         ((8192, 4),      True),
    Q4_TID_SSM_A:              ((32,),          True),
    Q4_TID_SSM_DT_BIAS:        ((32,),          True),
    Q4_TID_SSM_NORM:           ((128,),         True),
    Q4_TID_SSM_OUT:            ((2048, 4096),   False),
    Q4_TID_GDN_QKV:            ((8192, 2048),   False),
    Q4_TID_GDN_GATE:           ((4096, 2048),   False),
    Q4_TID_SSM_BETA:           ((32, 2048),     False),
    Q4_TID_SSM_ALPHA:          ((32, 2048),     False),
    Q4_TID_ATTN_Q:             ((8192, 2048),   False),
    Q4_TID_ATTN_K:             ((512, 2048),    False),
    Q4_TID_ATTN_V:             ((512, 2048),    False),
    Q4_TID_ATTN_Q_NORM:        ((256,),         True),
    Q4_TID_ATTN_K_NORM:        ((256,),         True),
    Q4_TID_ATTN_OUTPUT:        ((2048, 4096),   False),
    Q4_TID_INDEXER_Q_PROJ:     ((512, 2048),    False),
    Q4_TID_INDEXER_K_PROJ:     ((128, 2048),    False),
    Q4_TID_INDEXER_Q_NORM:     ((128,),         True),
    Q4_TID_INDEXER_K_NORM:     ((128,),         True),
    Q4_TID_PLE_KEY:            ((8192, 2048),   False),
    Q4_TID_PLE_VALUE:          ((2048, 2048),   False),
    Q4_TID_PLE_NORM_KEY:       ((8192,),        True),
    Q4_TID_PLE_NORM_QUERY:     ((8192,),        True),
    Q4_TID_PLE_CONV1D:         ((8192, 4),      True),
    Q4_TID_PLE_NORM_CONV:      ((8192,),        True),
    Q4_TID_FFN_GATE_INP:       ((256, 2048),    False),
    Q4_TID_FFN_GATE_INP_SHEXP: ((2048,),        True),
    Q4_TID_FFN_GATE_SHEXP:     ((512, 2048),    False),
    Q4_TID_FFN_UP_SHEXP:       ((512, 2048),    False),
    Q4_TID_FFN_DOWN_SHEXP:     ((2048, 512),    False),
}

# =============================================================================
# 1. Exact Math & Packing Primitives (NumPy + Optional PyTorch GPU Acceleration)
# =============================================================================

def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return sha256_bytes(data)


def atomic_write_json(path: Path, obj: Any) -> None:
    raw = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
    atomic_write_bytes(path, raw)


def write_ok_sidecar(path: Path, sha_hex: str) -> None:
    ok_p = Path(str(path) + ".ok")
    tmp = Path(str(path) + ".ok.tmp")
    tmp.write_text(f"{sha_hex}  {path.name}\n", encoding="utf-8")
    os.replace(tmp, ok_p)


def f32_to_bf16_u16_np(arr: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even FP32 -> BF16 uint16 (matches PyTorch .to(torch.bfloat16))."""
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    # Preserve NaN quiet bit; apply RNE rounding on finite values
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    out = ((u32 + rb) >> np.uint32(16)).astype("<u2")
    if np.any(is_nan):
        out = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype("<u2"), out)
    return out


def bf16_u16_to_f32_np(u16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16, dtype="<u2").astype("<u4") << np.uint32(16)).view("<f4")


def _hadamard64_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < 64:
        h = np.block([[h, h], [h, -h]])
    return h * np.float32(0.125)


def _fwht64_signs_np() -> np.ndarray:
    return np.array(
        [-1.0 if ((Q4_FWHT_SIGN_LO >> i) & 1) else 1.0 for i in range(64)],
        dtype=np.float32,
    )


_H64_NP = _hadamard64_np()
_S64_NP = _fwht64_signs_np()


def apply_fwht64_np(w_f32: np.ndarray, *, apply_sign: bool = False) -> np.ndarray:
    """Apply orthonormal Sylvester H_64 / 8 (with optional Rademacher Q4_FWHT_SIGN_LO) along last dim."""
    orig = w_f32.shape
    k = orig[-1]
    assert k % 64 == 0, f"FWHT-64 requires K % 64 == 0, got K={k}"
    x = np.asarray(w_f32, dtype=np.float32).reshape(-1, k // 64, 64)
    if apply_sign:
        x = x * _S64_NP
    return (x @ _H64_NP).reshape(orig)


def gdn_vhead_grouped_to_tiled_axis0_np(arr: np.ndarray, head_dim: int = 128) -> np.ndarray:
    """Reorder axis-0 from HF grouped [16, 2, head_dim, ...] -> Harmony tiled [2, 16, head_dim, ...]."""
    rest = arr.shape[1:]
    assert arr.shape[0] == 32 * head_dim, f"Expected dim0={32 * head_dim}, got {arr.shape}"
    return np.ascontiguousarray(
        np.swapaxes(arr.reshape(16, 2, head_dim, *rest), 0, 1).reshape(32 * head_dim, *rest)
    )


def gdn_vhead_grouped_to_tiled_cols_np(arr: np.ndarray, head_dim: int = 128) -> np.ndarray:
    """Reorder axis-1 (4096 input cols) from HF grouped [N, 16, 2, 128] -> Harmony tiled [N, 2, 16, 128]."""
    assert arr.ndim == 2 and arr.shape[1] == 32 * head_dim, f"Expected shape [N,{32 * head_dim}], got {arr.shape}"
    return np.ascontiguousarray(
        arr.reshape(arr.shape[0], 16, 2, head_dim).transpose(0, 2, 1, 3).reshape(arr.shape[0], 32 * head_dim)
    )


def audit_fp16_scales_strict(scales_f16: np.ndarray, label: str) -> Dict[str, Any]:
    """Audit FP16 scales for NaN/Inf/subnormal/zero (Diamond v3 ScaleAuditStats)."""
    u16 = np.ascontiguousarray(scales_f16, dtype="<f2").view("<u2").reshape(-1)
    exp = (u16 >> np.uint16(10)) & np.uint16(0x1F)
    mant = u16 & np.uint16(0x03FF)
    nan_cnt = int(np.count_nonzero((exp == 31) & (mant != 0)))
    inf_cnt = int(np.count_nonzero((exp == 31) & (mant == 0)))
    sub_cnt = int(np.count_nonzero((exp == 0) & (mant != 0)))
    zero_cnt = int(np.count_nonzero((exp == 0) & (mant == 0)))
    if nan_cnt or inf_cnt:
        raise ValueError(f"{label}: scale audit FAILED (nan={nan_cnt}, inf={inf_cnt})")
    sf = scales_f16.astype(np.float32).reshape(-1)
    abs_nz = np.abs(sf[sf != 0.0])
    return {
        "nan": nan_cnt,
        "inf": inf_cnt,
        "subnormal": sub_cnt,
        "zero": zero_cnt,
        "min_abs_nonzero": float(abs_nz.min()) if abs_nz.size else 0.0,
        "max_abs": float(abs_nz.max()) if abs_nz.size else 0.0,
    }


def pack_matrix_q8_g64_tile32(q_i8: np.ndarray, scales_u16: np.ndarray) -> bytes:
    """Bit-exact `Q4_QT_HVX_Q8_G64` `Q4_LAYOUT_HVX_TILE32` packer (matches `dsp/q4_dequant_ref.c:273`)."""
    n_rows, n_cols = q_i8.shape
    assert n_rows % 32 == 0 and n_cols % 256 == 0, f"Q8_G64 TILE32 requires N%32==0, K%256==0 (got {n_rows}x{n_cols})"
    nt = n_rows // 32
    qt = np.ascontiguousarray(q_i8.reshape(nt, 32, n_cols), dtype=np.int8).view(np.uint8).reshape(nt, 32 * n_cols)
    st = np.ascontiguousarray(scales_u16.reshape(nt, 32, n_cols // 64), dtype="<u2").view(np.uint8).reshape(nt, n_cols)
    return np.concatenate([qt, st], axis=1).tobytes()


def dequant_matrix_q8_g64_tile32(blob: bytes, n_rows: int, n_cols: int, exp_bias: int = Q4_TILE32_EXP_BIAS) -> np.ndarray:
    """Bit-exact reference dequantizer for `Q4_QT_HVX_Q8_G64` `TILE32`."""
    nt = n_rows // 32
    inv_sh = np.float32(math.ldexp(1.0, -int(exp_bias)))
    raw = np.frombuffer(blob, dtype=np.uint8).reshape(nt, 33 * n_cols)
    q = raw[:, :32 * n_cols].view(np.int8).astype(np.float32).reshape(n_rows, n_cols // 64, 64)
    s = (np.ascontiguousarray(raw[:, 32 * n_cols:]).view("<f2").astype(np.float32) * inv_sh).reshape(n_rows, n_cols // 64, 1)
    return (q * s).reshape(n_rows, n_cols)


def pack_matrix_w6_g64_tile32(q_u8: np.ndarray, scales_u16: np.ndarray) -> bytes:
    """Bit-exact `Q4_QT_HVX_W6_G64` `Q4_LAYOUT_HVX_TILE32` packer (matches `dsp/q4_dequant_ref.c:345`)."""
    n_rows, n_cols = q_u8.shape
    assert n_rows % 32 == 0 and n_cols % 512 == 0, f"W6_G64 TILE32 requires N%32==0, K%512==0 (got {n_rows}x{n_cols})"
    nt = n_rows // 32
    qc4 = (q_u8 & np.uint8(0x0F)).reshape(nt, 32, n_cols // 256, 2, 128)
    lo4 = (qc4[..., 0, :] | (qc4[..., 1, :] << np.uint8(4))).astype(np.uint8).reshape(nt, 16 * n_cols)
    qc2 = ((q_u8 >> np.uint8(4)) & np.uint8(0x03)).reshape(nt, 32, n_cols // 512, 4, 128)
    hi2 = (
        qc2[..., 0, :]
        | (qc2[..., 1, :] << np.uint8(2))
        | (qc2[..., 2, :] << np.uint8(4))
        | (qc2[..., 3, :] << np.uint8(6))
    ).astype(np.uint8).reshape(nt, 8 * n_cols)
    sp = np.ascontiguousarray(scales_u16.reshape(nt, 32, n_cols // 64), dtype="<u2").view(np.uint8).reshape(nt, n_cols)
    return np.concatenate([lo4, hi2, sp], axis=1).tobytes()


def dequant_matrix_w6_g64_tile32(blob: bytes, n_rows: int, n_cols: int, exp_bias: int = Q4_TILE32_EXP_BIAS) -> np.ndarray:
    """Bit-exact reference dequantizer for `Q4_QT_HVX_W6_G64` `TILE32`."""
    nt = n_rows // 32
    inv_sh = np.float32(math.ldexp(1.0, -int(exp_bias)))
    raw = np.frombuffer(blob, dtype=np.uint8).reshape(nt, 25 * n_cols)
    l4 = raw[:, :16 * n_cols].reshape(nt, 32, n_cols // 256, 128)
    lo = np.stack([l4 & np.uint8(0x0F), l4 >> np.uint8(4)], axis=3).reshape(n_rows, n_cols)
    h2 = raw[:, 16 * n_cols:24 * n_cols].reshape(nt, 32, n_cols // 512, 128)
    hi = np.stack([(h2 >> np.uint8(2 * i)) & np.uint8(0x03) for i in range(4)], axis=3).reshape(n_rows, n_cols)
    q = (lo | (hi << np.uint8(4))).reshape(n_rows, n_cols // 64, 64).astype(np.float32)
    s = (np.ascontiguousarray(raw[:, 24 * n_cols:]).view("<f2").astype(np.float32) * inv_sh).reshape(n_rows, n_cols // 64, 1)
    return ((np.float32(2.0) * q - np.float32(63.0)) * s).reshape(n_rows, n_cols)


def quantize_q8_g64_tile32(
    w_f32: np.ndarray,
    *,
    apply_sign: bool = False,
    label: str = "Q8_G64",
    torch_device: Optional[str] = None,
) -> Tuple[bytes, Dict[str, Any], float]:
    """Quantize [N, K] FP32 -> FWHT-64 Q8_G64 TILE32 (scale_exp_bias=+7, zero subnormals).
    Returns `(blob, scale_audit, sqnr_db)`."""
    n_rows, n_cols = w_f32.shape
    assert n_rows % 32 == 0 and n_cols % 256 == 0, f"{label}: shape {w_f32.shape} incompatible with Q8_G64 TILE32"
    ng = n_cols // 64
    shift = np.float32(Q4_TILE32_SHIFT)
    inv_sh = np.float32(1.0 / Q4_TILE32_SHIFT)

    if torch_device is not None and torch_device.startswith("cuda"):
        import torch  # noqa: WPS433
        dev = torch.device(torch_device)
        h64 = torch.from_numpy(_H64_NP).to(dev)
        wt = torch.from_numpy(np.ascontiguousarray(w_f32, dtype=np.float32)).to(dev)
        x = wt.reshape(-1, ng, 64)
        if apply_sign:
            x = x * torch.from_numpy(_S64_NP).to(dev)
        w_rot = (x @ h64).reshape(n_rows, ng, 64)
        amax = w_rot.abs().amax(dim=2)
        s_raw = (amax / 127.0) * float(Q4_TILE32_SHIFT)
        if float(s_raw.max().item()) >= FP16_MAX_NORMAL:
            raise OverflowError(f"{label}: Q8_G64 stored FP16 scale overflow ({float(s_raw.max().item()):.1f})")
        sh = s_raw.to(torch.float16)
        tiny_nz = (amax > 0.0) & (sh.float() < FP16_MIN_NORMAL)
        if bool(tiny_nz.any().item()):
            sh = torch.where(tiny_nz, torch.tensor(FP16_MIN_NORMAL, dtype=torch.float16, device=dev), sh)
        s = sh.float() * float(inv_sh)
        nz = s > 0.0
        s_safe = torch.where(nz, s, torch.ones_like(s)).unsqueeze(2)
        q = torch.where(nz.unsqueeze(2), torch.clamp(torch.round(w_rot / s_safe), -127.0, 127.0), torch.zeros_like(w_rot))
        dq = q * s.unsqueeze(2)
        sig_e = float(w_rot.square().sum().item())
        err_e = float((w_rot - dq).square().sum().item())
        q_i8 = q.to(torch.int8).reshape(n_rows, n_cols).cpu().numpy()
        sh_u16 = sh.view(torch.uint16).reshape(n_rows, ng).cpu().numpy()
    else:
        w_rot = apply_fwht64_np(w_f32, apply_sign=apply_sign).reshape(n_rows, ng, 64)
        amax = np.max(np.abs(w_rot), axis=2)
        s_raw = (amax / np.float32(127.0)) * shift
        if float(np.max(s_raw)) >= FP16_MAX_NORMAL:
            raise OverflowError(f"{label}: Q8_G64 stored FP16 scale overflow ({float(np.max(s_raw)):.1f})")
        sh = s_raw.astype(np.float16)
        tiny_nz = (amax > 0.0) & (sh.astype(np.float32) < FP16_MIN_NORMAL)
        if np.any(tiny_nz):
            sh = np.where(tiny_nz, np.float16(FP16_MIN_NORMAL), sh)
        s = sh.astype(np.float32) * inv_sh
        nz = s > 0.0
        s_safe = np.where(nz, s, np.float32(1.0))[:, :, None]
        q = np.where(nz[:, :, None], np.clip(np.rint(w_rot / s_safe), -127.0, 127.0), np.float32(0.0))
        dq = q * s[:, :, None]
        sig_e = float(np.sum(w_rot.astype(np.float64) ** 2))
        err_e = float(np.sum((w_rot - dq).astype(np.float64) ** 2))
        q_i8 = q.astype(np.int8).reshape(n_rows, n_cols)
        sh_u16 = np.ascontiguousarray(sh, dtype="<f2").view("<u2").reshape(n_rows, ng)

    sqnr_db = 10.0 * math.log10(max(sig_e, 1e-30) / max(err_e, 1e-30))
    aud = audit_fp16_scales_strict(sh_u16.view("<f2"), label)
    if aud["subnormal"] != 0:
        raise ValueError(f"{label}: Q8_G64 produced {aud['subnormal']} subnormal scales")
    blob = pack_matrix_q8_g64_tile32(q_i8, sh_u16)
    return blob, aud, sqnr_db


def quantize_w6_g64_tile32(
    w_f32: np.ndarray,
    *,
    apply_sign: bool = False,
    label: str = "W6_G64",
    row_chunk: int = 4096,
    torch_device: Optional[str] = None,
) -> Tuple[bytes, Dict[str, Any], float]:
    """Quantize [N, K] FP32 -> FWHT-64 W6_G64 TILE32 (scale_exp_bias=+7, 3-alpha search, zero subnormals).
    Returns `(blob, scale_audit, sqnr_db)`."""
    n_rows, n_cols = w_f32.shape
    assert n_rows % 32 == 0 and n_cols % 512 == 0, f"{label}: shape {w_f32.shape} incompatible with W6_G64 TILE32"
    ng = n_cols // 64
    shift = np.float32(Q4_TILE32_SHIFT)
    inv_sh = np.float32(1.0 / Q4_TILE32_SHIFT)
    bias = np.float32(63.0)
    alphas = (1.00, 0.97, 0.94)

    out_chunks: List[bytes] = []
    all_s_u16 = np.empty((n_rows, ng), dtype="<u2")
    sig_tot = 0.0
    err_tot = 0.0

    use_cuda = torch_device is not None and torch_device.startswith("cuda")
    if use_cuda:
        import torch  # noqa: WPS433
        dev = torch.device(torch_device)
        h64_t = torch.from_numpy(_H64_NP).to(dev)
        s64_t = torch.from_numpy(_S64_NP).to(dev)
        min_norm_t = torch.tensor(FP16_MIN_NORMAL, dtype=torch.float16, device=dev)

    for r0 in range(0, n_rows, row_chunk):
        r1 = min(r0 + row_chunk, n_rows)
        nr = r1 - r0
        if use_cuda:
            wt = torch.from_numpy(np.ascontiguousarray(w_f32[r0:r1], dtype=np.float32)).to(dev)
            x = wt.reshape(nr, ng, 64)
            if apply_sign:
                x = x * s64_t
            w3 = x @ h64_t
            amax = w3.abs().amax(dim=2)
            best_e = best_sh = best_q = None
            for a in alphas:
                s_raw = (float(a) * amax / 63.0) * float(Q4_TILE32_SHIFT)
                if float(s_raw.max().item()) >= FP16_MAX_NORMAL:
                    raise OverflowError(f"{label}: W6_G64 stored FP16 scale overflow ({float(s_raw.max().item()):.1f})")
                sh = s_raw.to(torch.float16)
                tiny_nz = (amax > 0.0) & (sh.float() < FP16_MIN_NORMAL)
                if bool(tiny_nz.any().item()):
                    sh = torch.where(tiny_nz, min_norm_t, sh)
                s = sh.float() * float(inv_sh)
                nz = s > 0.0
                s_safe = torch.where(nz, s, torch.ones_like(s)).unsqueeze(2)
                q = torch.where(nz.unsqueeze(2), torch.clamp(torch.round((w3 / s_safe + 63.0) * 0.5), 0.0, 63.0), torch.zeros_like(w3))
                dq = torch.where(nz.unsqueeze(2), (2.0 * q - 63.0) * s.unsqueeze(2), torch.zeros_like(w3))
                err = (w3 - dq).square().sum(dim=2)
                if best_e is None:
                    best_e, best_sh, best_q = err, sh, q
                else:
                    m = err < best_e
                    best_e = torch.where(m, err, best_e)
                    best_sh = torch.where(m, sh, best_sh)
                    best_q = torch.where(m.unsqueeze(2), q, best_q)
            assert best_e is not None and best_sh is not None and best_q is not None
            sig_tot += float(w3.square().sum().item())
            err_tot += float(best_e.sum().item())
            q_u8 = best_q.to(torch.uint8).reshape(nr, n_cols).cpu().numpy()
            sh_u16 = best_sh.view(torch.uint16).reshape(nr, ng).cpu().numpy()
        else:
            w3 = apply_fwht64_np(w_f32[r0:r1], apply_sign=apply_sign).reshape(nr, ng, 64)
            amax = np.max(np.abs(w3), axis=2)
            best_e = best_sh = best_q = None
            for a in alphas:
                s_raw = (np.float32(a) * amax / bias) * shift
                if float(np.max(s_raw)) >= FP16_MAX_NORMAL:
                    raise OverflowError(f"{label}: W6_G64 stored FP16 scale overflow ({float(np.max(s_raw)):.1f})")
                sh = s_raw.astype(np.float16)
                tiny_nz = (amax > 0.0) & (sh.astype(np.float32) < FP16_MIN_NORMAL)
                if np.any(tiny_nz):
                    sh = np.where(tiny_nz, np.float16(FP16_MIN_NORMAL), sh)
                s = sh.astype(np.float32) * inv_sh
                nz = s > 0.0
                s_safe = np.where(nz, s, np.float32(1.0))[:, :, None]
                q = np.where(nz[:, :, None], np.clip(np.rint((w3 / s_safe + bias) * np.float32(0.5)), 0.0, 63.0), np.float32(0.0)).astype(np.uint8)
                dq = np.where(nz[:, :, None], (np.float32(2.0) * q.astype(np.float32) - bias) * s[:, :, None], np.float32(0.0))
                err = np.sum((w3 - dq) ** 2, axis=2)
                if best_e is None:
                    best_e, best_sh, best_q = err, sh, q
                else:
                    m = err < best_e
                    best_e = np.where(m, err, best_e)
                    best_sh = np.where(m, sh, best_sh)
                    best_q = np.where(m[:, :, None], q, best_q)
            assert best_e is not None and best_sh is not None and best_q is not None
            sig_tot += float(np.sum(w3.astype(np.float64) ** 2))
            err_tot += float(np.sum(best_e.astype(np.float64)))
            q_u8 = best_q.reshape(nr, n_cols)
            sh_u16 = np.ascontiguousarray(best_sh, dtype="<f2").view("<u2").reshape(nr, ng)

        all_s_u16[r0:r1] = sh_u16
        out_chunks.append(pack_matrix_w6_g64_tile32(q_u8, sh_u16))

    blob = b"".join(out_chunks)
    sqnr_db = 10.0 * math.log10(max(sig_tot, 1e-30) / max(err_tot, 1e-30))
    aud = audit_fp16_scales_strict(all_s_u16.view("<f2"), label)
    if aud["subnormal"] != 0:
        raise ValueError(f"{label}: W6_G64 produced {aud['subnormal']} subnormal scales")
    return blob, aud, sqnr_db


# =============================================================================
# 1b. Wave-12 Native Dense FTQ1 (`FITQ-t4`) Zero-Dequant Packing & Math Verifier
# =============================================================================

def ftq1_dense_layout(n_rows: int, n_cols: int, w_c: int, has_in: bool, has_out: bool) -> Tuple[int, int, int, int, int]:
    """Return exact 128B-aligned `(tiles_off, srow_off, insign_off, outsign_off, total_bytes)`."""
    if n_rows <= 0 or (n_rows % 512) != 0:
        raise ValueError(f"FTQ1 requires n_rows % 512 == 0, got {n_rows}")
    if n_cols <= 0 or (n_cols % 16) != 0:
        raise ValueError(f"FTQ1 requires n_cols % 16 == 0, got {n_cols}")
    tiles_off = 128
    tiles_bytes = (n_rows // 16) * (n_cols // 16) * w_c * 4
    srow_off = align_up(tiles_off + tiles_bytes, Q4_ALIGN_VEC)
    cur = srow_off + n_rows * 2
    if has_in:
        insign_off = align_up(cur, Q4_ALIGN_VEC)
        cur = insign_off + (n_cols // 8)
    else:
        insign_off = 0
    if has_out:
        outsign_off = align_up(cur, Q4_ALIGN_VEC)
        cur = outsign_off + (n_rows // 8)
    else:
        outsign_off = 0
    return tiles_off, srow_off, insign_off, outsign_off, align_up(cur, Q4_ALIGN_VEC)


def pack_fitq_sign_bits(arr: np.ndarray, expected_len: int) -> np.ndarray:
    """Normalize packed uint8 bitmask `[expected_len/8]` or +-1 vector `[expected_len]` -> uint8[expected_len/8]."""
    a = np.asarray(arr)
    n_bytes = expected_len // 8
    if a.dtype == np.uint8 and a.size == n_bytes:
        return np.ascontiguousarray(a.ravel(), dtype=np.uint8)
    if a.size == expected_len:
        bits = (a.ravel().astype(np.float32) < 0.0).astype(np.uint8)
        return np.ascontiguousarray(np.packbits(bits, bitorder="little"), dtype=np.uint8)
    raise ValueError(f"Bad FITQ sign array shape={a.shape} dtype={a.dtype} for expected_len={expected_len}")


def permute_fitq_dense_gdn_vhead(
    tid: int,
    tiles_u32: np.ndarray,
    s_row_f16: np.ndarray,
    in_signs_u8: Optional[np.ndarray],
    out_signs_u8: Optional[np.ndarray],
    *,
    rot_in: int,
    rot_out: int,
    src_vhead_order: str = "grouped",
) -> Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]:
    """Permute raw FITQ-t4 tiles, s_row, and sign bitmasks from HF grouped [16,2,128] -> Harmony tiled [2,16,128]
    with ZERO dequantization / requantization.

    Returns `(tiles_out, s_row_out, in_signs_out, out_signs_out)`, or `None` if the source
    uses HF grouped columns on `linear_attn.out_proj` with `rot_in > 128` (since block-diagonal
    H_512 mixes non-adjacent grouped V-heads and cannot commute with 128-col V-head permutation).
    """
    nt_r, nt_c, w_c = tiles_u32.shape
    n_rows, n_cols = nt_r * 16, nt_c * 16
    if src_vhead_order not in ("grouped", "tiled"):
        raise ValueError(f"Unsupported src_vhead_order={src_vhead_order!r}")
    if src_vhead_order == "tiled" or tid in (Q4_TID_ATTN_Q, Q4_TID_ATTN_OUTPUT):
        return (
            np.ascontiguousarray(tiles_u32, dtype="<u4"),
            np.ascontiguousarray(s_row_f16, dtype="<f2"),
            None if in_signs_u8 is None else np.ascontiguousarray(in_signs_u8, dtype=np.uint8),
            None if out_signs_u8 is None else np.ascontiguousarray(out_signs_u8, dtype=np.uint8),
        )

    if tid == Q4_TID_GDN_QKV:
        if n_rows != 8192 or rot_out > 128 or (128 % max(rot_out, 1)) != 0:
            return None
        t_out = np.ascontiguousarray(tiles_u32, dtype="<u4").copy()
        t_out[256:] = gdn_vhead_grouped_to_tiled_axis0_np(t_out[256:], 8)
        sr_out = np.ascontiguousarray(s_row_f16, dtype="<f2").copy()
        sr_out[4096:] = gdn_vhead_grouped_to_tiled_axis0_np(sr_out[4096:], 128)
        os_out = None
        if out_signs_u8 is not None:
            os_out = np.ascontiguousarray(out_signs_u8, dtype=np.uint8).copy()
            os_out[512:] = gdn_vhead_grouped_to_tiled_axis0_np(os_out[512:], 16)
        return t_out, sr_out, (None if in_signs_u8 is None else np.ascontiguousarray(in_signs_u8, dtype=np.uint8)), os_out

    if tid == Q4_TID_GDN_GATE:
        if n_rows != 4096 or rot_out > 128 or (128 % max(rot_out, 1)) != 0:
            return None
        t_out = np.ascontiguousarray(gdn_vhead_grouped_to_tiled_axis0_np(tiles_u32, 8), dtype="<u4")
        sr_out = np.ascontiguousarray(gdn_vhead_grouped_to_tiled_axis0_np(s_row_f16, 128), dtype="<f2")
        os_out = (
            np.ascontiguousarray(gdn_vhead_grouped_to_tiled_axis0_np(out_signs_u8, 16), dtype=np.uint8)
            if out_signs_u8 is not None else None
        )
        return t_out, sr_out, (None if in_signs_u8 is None else np.ascontiguousarray(in_signs_u8, dtype=np.uint8)), os_out

    if tid == Q4_TID_SSM_OUT:
        # Column permutation of 128-col V-heads commutes with H_{rot_in} iff rot_in divides 128!
        if n_cols != 4096 or rot_in > 128 or (128 % max(rot_in, 1)) != 0:
            return None
        t_out = np.ascontiguousarray(
            tiles_u32.reshape(nt_r, 16, 2, 8, w_c).transpose(0, 2, 1, 3, 4).reshape(nt_r, nt_c, w_c),
            dtype="<u4",
        )
        is_out = (
            np.ascontiguousarray(gdn_vhead_grouped_to_tiled_axis0_np(in_signs_u8, 16), dtype=np.uint8)
            if in_signs_u8 is not None else None
        )
        return (
            t_out,
            np.ascontiguousarray(s_row_f16, dtype="<f2"),
            is_out,
            None if out_signs_u8 is None else np.ascontiguousarray(out_signs_u8, dtype=np.uint8),
        )

    return None


def build_dense_ftq1_t4_blob(
    tiles_u32: np.ndarray,
    s_row_f16: np.ndarray,
    *,
    in_signs_u8: Optional[np.ndarray],
    out_signs_u8: Optional[np.ndarray],
    rot_in: int,
    rot_out: int,
    unit_f32: float = FITQ_T4_UNIT_F32,
    post_sv: bool = True,
    label: str = "FTQ1_T4",
) -> Tuple[bytes, Dict[str, Any]]:
    """Build a self-contained 128B-aligned dense `FTQ1` (`Q4_QT_HVX_FITQ_T4`) blob (bit-exact vs `merge_v4_fitq_q4rm`)."""
    nt_r, kt, w_c = tiles_u32.shape
    if w_c != FITQ_T4_WC:
        raise ValueError(f"{label}: expected FITQ-t4 W_c=32, got {w_c}")
    n_rows, n_cols = nt_r * 16, kt * 16
    if n_rows % 512 != 0 or n_cols % 16 != 0:
        raise ValueError(f"{label}: incompatible FTQ1 shape ({n_rows}, {n_cols})")
    sr_f16 = np.ascontiguousarray(s_row_f16, dtype="<f2").reshape(n_rows)
    aud = audit_fp16_scales_strict(sr_f16, label)

    in_b = pack_fitq_sign_bits(in_signs_u8, n_cols).tobytes() if in_signs_u8 is not None else None
    out_b = pack_fitq_sign_bits(out_signs_u8, n_rows).tobytes() if out_signs_u8 is not None else None
    flags = 0
    if in_b is not None:
        flags |= Q4_FITQ_FLAG_IN_SIGNS
    if out_b is not None:
        flags |= Q4_FITQ_FLAG_OUT_SIGNS
    if post_sv:
        flags |= Q4_FITQ_FLAG_POST_SV

    tiles_off, srow_off, insign_off, outsign_off, total_b = ftq1_dense_layout(
        n_rows, n_cols, w_c, in_b is not None, out_b is not None,
    )
    arr_u32 = tiles_u32.view(np.uint32) if tiles_u32.dtype == np.int32 else np.asarray(tiles_u32, dtype=np.uint32)
    t32 = np.ascontiguousarray(
        arr_u32.reshape(nt_r // 32, 32, kt, w_c).transpose(0, 2, 3, 1),
        dtype="<u4",
    ).tobytes()

    buf = bytearray(total_b)
    struct.pack_into(
        _FTQ1_HDR_FMT, buf, 0,
        Q4_FITQ_MAT_MAGIC, FITQ_T4_CODE_ID, flags, int(rot_in), int(rot_out),
        n_rows, n_cols, float(unit_f32), FITQ_T4_C256,
        tiles_off, srow_off, insign_off, outsign_off,
        b"\x00" * 84,
    )
    buf[tiles_off:tiles_off + len(t32)] = t32
    sr_bytes = sr_f16.view("<u2").tobytes()
    buf[srow_off:srow_off + len(sr_bytes)] = sr_bytes
    if in_b is not None:
        buf[insign_off:insign_off + len(in_b)] = in_b
    if out_b is not None:
        buf[outsign_off:outsign_off + len(out_b)] = out_b
    return bytes(buf), aud


def _hadamard_block_np(size: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < size:
        h = np.block([[h, h], [h, -h]])
    return h * np.float32(1.0 / math.sqrt(float(size)))


def decode_ftq1_blob_f32_np(blob: bytes) -> np.ndarray:
    """Pure-NumPy exact reference decoder for `FTQ1` (`t2`/`t2p5`/`t3`/`t4`) blobs -> unrotated FP32 `[N, K]`."""
    mh = struct.unpack_from(_FTQ1_HDR_FMT, blob, 0)
    magic, cid, flg, rot_in, rot_out, n_rows, n_cols, unit_f32, c256, toff, soff, ioff, ooff, _ = mh
    if magic != Q4_FITQ_MAT_MAGIC:
        raise ValueError(f"Bad FTQ1 magic {magic:#x}")
    wc_map = {0: (16, 8, 16), 1: (20, 10, 20), 2: (24, 12, 24), 3: (32, 8, 16)}
    if cid not in wc_map:
        raise ValueError(f"Unsupported FTQ1 code_id={cid}")
    w_c, k_s, n_coarse = wc_map[cid]
    nt_r, kt = n_rows // 16, n_cols // 16
    r_bands = nt_r // 32
    t32 = np.frombuffer(blob, dtype="<u4", count=r_bands * kt * w_c * 32, offset=toff)
    tiles = t32.reshape(r_bands, kt, w_c, 32).transpose(0, 3, 1, 2).reshape(nt_r * kt, w_c)

    out_u8 = np.empty((nt_r * kt, 256), dtype=np.uint8)
    total_bits = n_coarse * 32
    for t in range(64):
        end_bit = ((t + 1) * k_s) % total_bits
        start_bit = (end_bit + total_bits - 32) % total_bits
        wi, bo = start_bit >> 5, start_bit & 31
        if bo == 0:
            x = tiles[:, wi]
        else:
            x = ((tiles[:, wi] << np.uint32(bo)) | (tiles[:, (wi + 1) % n_coarse] >> np.uint32(32 - bo))).astype(np.uint32)
        ph = t & 3
        if cid == 3:
            a = (x.astype(np.uint64) * np.uint64(_FITQ_Q3_K0[ph])) & np.uint64(0xFFFFFFFF)
            b = (x.astype(np.uint64) * np.uint64(_FITQ_Q3_K1[ph])) & np.uint64(0xFFFFFFFF)
            c = (a & np.uint64(0x0F0F0F0F)) + ((a >> np.uint64(4)) & np.uint64(0x0F0F0F0F)) + (b & np.uint64(0x0F0F0F0F))
            fw = (tiles[:, 16 + (t >> 2)].astype(np.uint64) >> np.uint64(2 * ph)) & np.uint64(0x03030303)
            packed = ((c + (fw << np.uint64(2))) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        else:
            r1 = (x.astype(np.uint64) * np.uint64(_FITQ_SYA_K[ph])) & np.uint64(0xFFFFFFFF)
            y = r1 & np.uint64(0x87878787)
            packed = ((r1 + y + (y << np.uint64(4))) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        out_u8[:, t * 4 + 0] = (packed & np.uint32(0xFF)).astype(np.uint8)
        out_u8[:, t * 4 + 1] = ((packed >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
        out_u8[:, t * 4 + 2] = ((packed >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
        out_u8[:, t * 4 + 3] = ((packed >> np.uint32(24)) & np.uint32(0xFF)).astype(np.uint8)

    w = (out_u8.astype(np.float32) - np.float32(c256 / 256.0)) * np.float32(unit_f32)
    w = w.reshape(nt_r, kt, 16, 16).transpose(0, 2, 1, 3).reshape(n_rows, n_cols)
    sr = np.frombuffer(blob, dtype="<f2", count=n_rows, offset=soff).astype(np.float32)
    w = w * sr[:, None]

    # W = D_out * H_{rot_out} * diag(s_row) * W_tilde * H_{rot_in} * D_in
    if rot_in > 1:
        h_in = _hadamard_block_np(rot_in)
        w = (w.reshape(n_rows, n_cols // rot_in, rot_in) @ h_in).reshape(n_rows, n_cols)
    if flg & Q4_FITQ_FLAG_IN_SIGNS:
        ib = np.frombuffer(blob, dtype=np.uint8, count=n_cols // 8, offset=ioff)
        s_in = np.where(np.unpackbits(ib, bitorder="little")[:n_cols], -1.0, 1.0).astype(np.float32)
        w = w * s_in[None, :]
    if rot_out > 1:
        h_out = _hadamard_block_np(rot_out)
        w = np.einsum("ab,gbk->gak", h_out, w.reshape(n_rows // rot_out, rot_out, n_cols)).reshape(n_rows, n_cols)
    if flg & Q4_FITQ_FLAG_OUT_SIGNS:
        ob = np.frombuffer(blob, dtype=np.uint8, count=n_rows // 8, offset=ooff)
        s_out = np.where(np.unpackbits(ob, bitorder="little")[:n_rows], -1.0, 1.0).astype(np.float32)
        w = w * s_out[:, None]
    return np.ascontiguousarray(w, dtype=np.float32)


def _resolve_native_fitq_key(raw_key: str) -> Optional[Tuple[str, int, int]]:
    """If `raw_key` is one of the 5 FITQ-t4 eligible dense attention/GDN projections, return `(canonical, tid, lid)`."""
    k = _canonical_hf_key(raw_key)
    m = _LAYER_RE.match(k)
    if not m:
        return None
    lid = int(m.group(1))
    sub = m.group(2)
    tid = _NATIVE_FITQ_SUBKEY_TO_TID.get(sub)
    if tid is None or not (0 <= lid < 40):
        return None
    return k, tid, lid


def _try_extract_native_fitq_t4_from_hx(
    hx: Any,
    raw_key: str,
    tid: int,
    *,
    src_vhead_order: str = "grouped",
) -> Tuple[Optional[Tuple[bytes, Dict[str, Any], Tuple[int, int], Dict[str, Any]]], Optional[str]]:
    """Try zero-dequant raw `FTQ1` (`FITQ-t4`) extraction from an open `HxFile` (or mock).

    Returns `((blob, scale_audit, shape, fitq_meta), None)` on native pack, or
    `(None, reason_str)` when the tensor is not `t4` or cannot be permuted losslessly.
    """
    ent = hx.entry(raw_key) if hasattr(hx, "entry") else hx.tensors[raw_key]
    if str(ent.get("kind", "")) != "packed":
        return None, "not_packed"
    code = str(ent.get("code", ""))
    if code != "t4":
        return None, f"code_{code or 'unknown'}"
    shape_raw = ent.get("shape")
    if not shape_raw or len(shape_raw) != 2:
        return None, "bad_shape"
    n_rows, n_cols = int(shape_raw[0]), int(shape_raw[1])
    if (n_rows % 512) != 0 or (n_cols % 16) != 0:
        return None, "unaligned_shape"
    rot_in = int(ent.get("rot_in", 512))
    rot_out = int(ent.get("rot_out", 1))
    if rot_in > 512 or (rot_in > 1 and ((rot_in & (rot_in - 1)) != 0 or (n_cols % rot_in) != 0)):
        return None, f"rot_in_{rot_in}"
    if rot_out > 128 or (rot_out > 1 and ((rot_out & (rot_out - 1)) != 0 or (n_rows % rot_out) != 0)):
        return None, f"rot_out_{rot_out}"

    if not hasattr(hx, "_raw"):
        return None, "no_raw_accessor"
    streams = np.ascontiguousarray(hx._raw(raw_key, "streams")).view("<u4").reshape(n_rows // 16, n_cols // 16, FITQ_T4_WC)
    s_row = np.ascontiguousarray(hx._raw(raw_key, "s_row")).view("<f2").reshape(n_rows)
    in_signs = None
    if ent.get("sign_in") is not None:
        in_signs = pack_fitq_sign_bits(hx._raw(ent["sign_in"], "bits"), n_cols)
    elif ent.get("has_in_signs"):
        in_signs = pack_fitq_sign_bits(hx._raw(raw_key, "in_signs"), n_cols)
    out_signs = None
    if rot_out > 1:
        out_signs = pack_fitq_sign_bits(hx._raw(raw_key, "out_signs"), n_rows)

    perm = permute_fitq_dense_gdn_vhead(
        tid, streams, s_row, in_signs, out_signs,
        rot_in=rot_in, rot_out=rot_out, src_vhead_order=src_vhead_order,
    )
    if perm is None:
        return None, f"rot_in_gt_128_grouped_out_proj(rot_in={rot_in})"
    t_perm, sr_perm, is_perm, os_perm = perm
    unit_v = float(ent.get("unit", FITQ_T4_UNIT_F32))
    blob, aud = build_dense_ftq1_t4_blob(
        t_perm, sr_perm,
        in_signs_u8=is_perm, out_signs_u8=os_perm,
        rot_in=rot_in, rot_out=rot_out,
        unit_f32=unit_v, post_sv=True, label=raw_key,
    )
    fitq_meta = {
        "code": "t4",
        "code_id": FITQ_T4_CODE_ID,
        "rot_in": rot_in,
        "rot_out": rot_out,
        "has_in_signs": is_perm is not None,
        "has_out_signs": os_perm is not None,
        "src_vhead_order": src_vhead_order,
    }
    return (blob, aud, (n_rows, n_cols), fitq_meta), None


# =============================================================================
# 2. Exact HF Key -> Harmony `(tid, layer_id)` Normalization & Transform Table
# =============================================================================

_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")


def should_skip_fitq_key(key: str, entry_kind: str = "") -> bool:
    """Skip non-trunk-dense keys (`signs`, visual, embeddings, Engram tables, routed experts, MTP)."""
    if entry_kind == "signs":
        return True
    if key.startswith(("model.visual.", "visual.", "vision_tower.", "mtp.", "language_model.mtp.")):
        return True
    if ".experts." in key or "ngram_embedding" in key or ".ple.ple_embedding." in key:
        return True
    if key in ("model.language_model.embed_tokens.weight", "model.language_model.embed_tokens"):
        return True
    return False


def _canonical_hf_key(raw_key: str) -> str:
    """Normalize optional stripped `.weight` suffixes (defensive against FITQ short-key aliases)."""
    if raw_key == "lm_head":
        return "lm_head.weight"
    if raw_key.endswith((".A_log", ".dt_bias", ".weight")):
        return raw_key
    if raw_key.startswith("model.language_model."):
        return raw_key + ".weight"
    return raw_key


def expand_and_normalize_qwen4_tensor(
    raw_key: str,
    arr_f32: np.ndarray,
    *,
    strict_value_checks: bool = True,
) -> List[Tuple[str, int, int, np.ndarray, bool]]:
    """Transform a raw original-basis Qwen4 HF tensor into 1 or 2 canonical Harmony tensors.

    Returns list of `(logical_name, tid, layer_id, array_f32, is_promoted_f32)`.
    Matches `hw_quant/colab_quantize_qwen4_hvx.py:expand_and_normalize_hf_tensor()` 1:1.
    """
    k = _canonical_hf_key(raw_key)
    w = np.asarray(arr_f32, dtype=np.float32)

    def _fold_gemma_norm(name: str, x: np.ndarray) -> np.ndarray:
        xf = np.ascontiguousarray(x.reshape(-1), dtype=np.float32)
        out = xf + np.float32(1.0)
        if strict_value_checks:
            if not np.all(np.isfinite(out)):
                raise ValueError(f"{name}: non-finite values in Gemma norm")
        return out

    # Global trunk tensors
    if k == "lm_head.weight":
        assert w.shape == (248320, 2048), f"{k}: expected (248320, 2048), got {w.shape}"
        return [(k, Q4_TID_OUTPUT_LM_HEAD, Q4_LAYER_GLOBAL, w, False)]
    if k == "model.language_model.hyper_connection_mixer.hc_norm.weight":
        assert w.size == 8192, f"{k}: expected 8192, got {w.shape}"
        return [(k, Q4_TID_OUTPUT_HC_NORM, Q4_LAYER_GLOBAL, _fold_gemma_norm(k, w), True)]
    if k == "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight":
        assert w.shape == (256, 8192), f"{k}: expected (256, 8192), got {w.shape}"
        return [(k, Q4_TID_OUTPUT_HC_DOWN, Q4_LAYER_GLOBAL, w, False)]
    if k == "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight":
        assert w.shape == (8192, 256), f"{k}: expected (8192, 256), got {w.shape}"
        return [(k, Q4_TID_OUTPUT_HC_UP, Q4_LAYER_GLOBAL, w, False)]

    m = _LAYER_RE.match(k)
    if not m:
        raise ValueError(f"Unmapped HF trunk tensor key: {raw_key!r} (canonical={k!r})")
    lid = int(m.group(1))
    sub = m.group(2)
    if not (0 <= lid < 40):
        raise ValueError(f"Unexpected trunk layer id {lid} for {k}")

    # Hyper-Connections (40 layers)
    if sub == "attn_hyper_connection.hc_norm.weight":
        return [(k, Q4_TID_HC_ATTN_NORM, lid, _fold_gemma_norm(k, w), True)]
    if sub == "attn_hyper_connection.input_mix_weight_down.weight":
        assert w.shape == (256, 8192), f"{k}: {w.shape}"
        return [(k, Q4_TID_HC_ATTN_DOWN, lid, w, False)]
    if sub == "attn_hyper_connection.block_inject_weight.weight":
        assert w.shape == (4, 8192), f"{k}: {w.shape}"
        return [(k, Q4_TID_HC_ATTN_INJECT, lid, w, False)]
    if sub == "attn_hyper_connection.input_mix_weight_up.weight":
        assert w.shape == (8192, 256), f"{k}: {w.shape}"
        return [(k, Q4_TID_HC_ATTN_UP, lid, w, False)]
    if sub == "mlp_hyper_connection.hc_norm.weight":
        return [(k, Q4_TID_HC_FFN_NORM, lid, _fold_gemma_norm(k, w), True)]
    if sub == "mlp_hyper_connection.input_mix_weight_down.weight":
        assert w.shape == (256, 8192), f"{k}: {w.shape}"
        return [(k, Q4_TID_HC_FFN_DOWN, lid, w, False)]
    if sub == "mlp_hyper_connection.block_inject_weight.weight":
        assert w.shape == (4, 8192), f"{k}: {w.shape}"
        return [(k, Q4_TID_HC_FFN_INJECT, lid, w, False)]
    if sub == "mlp_hyper_connection.input_mix_weight_up.weight":
        assert w.shape == (8192, 256), f"{k}: {w.shape}"
        return [(k, Q4_TID_HC_FFN_UP, lid, w, False)]

    # Gated DeltaNet (30 layers; ALL 8 V-head tensors reordered HF grouped [16,2,*] -> Harmony tiled [2,16,*])
    if sub == "linear_attn.in_proj_qkv.weight":
        assert w.shape == (8192, 2048), f"{k}: {w.shape}"
        out = w.copy()
        out[4096:] = gdn_vhead_grouped_to_tiled_axis0_np(out[4096:], 128)
        return [(k, Q4_TID_GDN_QKV, lid, out, False)]
    if sub == "linear_attn.in_proj_z.weight":
        assert w.shape == (4096, 2048), f"{k}: {w.shape}"
        return [(k, Q4_TID_GDN_GATE, lid, gdn_vhead_grouped_to_tiled_axis0_np(w, 128), False)]
    if sub == "linear_attn.in_proj_b.weight":
        assert w.shape == (32, 2048), f"{k}: {w.shape}"
        return [(k, Q4_TID_SSM_BETA, lid, gdn_vhead_grouped_to_tiled_axis0_np(w, 1), False)]
    if sub == "linear_attn.in_proj_a.weight":
        assert w.shape == (32, 2048), f"{k}: {w.shape}"
        return [(k, Q4_TID_SSM_ALPHA, lid, gdn_vhead_grouped_to_tiled_axis0_np(w, 1), False)]
    if sub == "linear_attn.A_log":
        assert w.size == 32, f"{k}: {w.shape}"
        ssm_a = -np.exp(w.reshape(32).astype(np.float32))
        tiled = gdn_vhead_grouped_to_tiled_axis0_np(ssm_a, 1)
        if strict_value_checks and not np.all(tiled < 0.0):
            raise ValueError(f"{k}: pre-negated ssm_a must be strictly < 0")
        return [(k, Q4_TID_SSM_A, lid, tiled, True)]
    if sub == "linear_attn.dt_bias":
        assert w.size == 32, f"{k}: {w.shape}"
        return [(k, Q4_TID_SSM_DT_BIAS, lid, gdn_vhead_grouped_to_tiled_axis0_np(w.reshape(32), 1), True)]
    if sub == "linear_attn.conv1d.weight":
        wc = w.squeeze(1) if w.ndim == 3 else w
        assert wc.shape == (8192, 4), f"{k}: {w.shape}"
        out = wc.astype(np.float32).copy()
        out[4096:] = gdn_vhead_grouped_to_tiled_axis0_np(out[4096:], 128)
        return [(k, Q4_TID_SSM_CONV1D, lid, out, True)]
    if sub == "linear_attn.norm.weight":
        # CRITICAL: RMSNormGated uses DIRECT gamma — NEVER fold (1 + w)!
        wf = np.ascontiguousarray(w.reshape(128), dtype=np.float32)
        if strict_value_checks:
            mu = float(wf.mean())
            if not (0.15 <= mu <= 2.2):
                raise ValueError(f"{k}: suspicious linear_attn.norm mean={mu:.4f} (expected direct gamma ~0.95)")
        return [(k, Q4_TID_SSM_NORM, lid, wf, True)]
    if sub == "linear_attn.out_proj.weight":
        assert w.shape == (2048, 4096), f"{k}: {w.shape}"
        return [(k, Q4_TID_SSM_OUT, lid, gdn_vhead_grouped_to_tiled_cols_np(w, 128), False)]

    # QSA Sparse Attention (10 layers)
    if sub == "self_attn.q_proj.weight":
        assert w.shape == (8192, 2048), f"{k}: {w.shape}"
        return [(k, Q4_TID_ATTN_Q, lid, w, False)]
    if sub == "self_attn.k_proj.weight":
        assert w.shape == (512, 2048), f"{k}: {w.shape}"
        return [(k, Q4_TID_ATTN_K, lid, w, False)]
    if sub == "self_attn.v_proj.weight":
        assert w.shape == (512, 2048), f"{k}: {w.shape}"
        return [(k, Q4_TID_ATTN_V, lid, w, False)]
    if sub == "self_attn.q_norm.weight":
        assert w.size == 256, f"{k}: {w.shape}"
        return [(k, Q4_TID_ATTN_Q_NORM, lid, _fold_gemma_norm(k, w), True)]
    if sub == "self_attn.k_norm.weight":
        assert w.size == 256, f"{k}: {w.shape}"
        return [(k, Q4_TID_ATTN_K_NORM, lid, _fold_gemma_norm(k, w), True)]
    if sub == "self_attn.o_proj.weight":
        assert w.shape == (2048, 4096), f"{k}: {w.shape}"
        return [(k, Q4_TID_ATTN_OUTPUT, lid, w, False)]
    if sub == "self_attn.indexer.index_qk_proj.weight":
        assert w.shape == (640, 2048), f"{k}: {w.shape}"
        return [
            (k + ".q", Q4_TID_INDEXER_Q_PROJ, lid, np.ascontiguousarray(w[:512]), False),
            (k + ".k", Q4_TID_INDEXER_K_PROJ, lid, np.ascontiguousarray(w[512:]), False),
        ]
    if sub == "self_attn.indexer.q_layernorm.weight":
        assert w.size == 128, f"{k}: {w.shape}"
        return [(k, Q4_TID_INDEXER_Q_NORM, lid, _fold_gemma_norm(k, w), True)]
    if sub == "self_attn.indexer.k_layernorm.weight":
        assert w.size == 128, f"{k}: {w.shape}"
        return [(k, Q4_TID_INDEXER_K_NORM, lid, _fold_gemma_norm(k, w), True)]

    # Layer-1 PLE / Engram (layer 1 only)
    if sub == "ple.key_proj.weight":
        assert lid == 1 and w.shape == (8192, 2048), f"{k}: lid={lid} {w.shape}"
        return [(k, Q4_TID_PLE_KEY, lid, w, False)]
    if sub == "ple.value_proj.weight":
        assert lid == 1 and w.shape == (2048, 2048), f"{k}: lid={lid} {w.shape}"
        return [(k, Q4_TID_PLE_VALUE, lid, w, False)]
    if sub == "ple.norm_key.weight":
        assert lid == 1 and w.size == 8192, f"{k}: lid={lid} {w.shape}"
        return [(k, Q4_TID_PLE_NORM_KEY, lid, _fold_gemma_norm(k, w), True)]
    if sub == "ple.norm_query.weight":
        assert lid == 1 and w.size == 8192, f"{k}: lid={lid} {w.shape}"
        return [(k, Q4_TID_PLE_NORM_QUERY, lid, _fold_gemma_norm(k, w), True)]
    if sub == "ple.norm_conv.weight":
        assert lid == 1 and w.size == 8192, f"{k}: lid={lid} {w.shape}"
        return [(k, Q4_TID_PLE_NORM_CONV, lid, _fold_gemma_norm(k, w), True)]
    if sub == "ple.conv1d.weight":
        wc = w.squeeze(1) if w.ndim == 3 else w
        assert lid == 1 and wc.shape == (8192, 4), f"{k}: lid={lid} {w.shape}"
        return [(k, Q4_TID_PLE_CONV1D, lid, np.ascontiguousarray(wc, dtype=np.float32), True)]

    # MoE Dense (40 layers)
    if sub == "mlp.gate.weight":
        assert w.shape == (256, 2048), f"{k}: {w.shape}"
        return [(k, Q4_TID_FFN_GATE_INP, lid, w, False)]
    if sub == "mlp.shared_expert_gate.weight":
        assert w.size == 2048, f"{k}: {w.shape}"
        return [(k, Q4_TID_FFN_GATE_INP_SHEXP, lid, np.ascontiguousarray(w.reshape(2048), dtype=np.float32), True)]
    if sub == "mlp.shared_expert.gate_proj.weight":
        assert w.shape == (512, 2048), f"{k}: {w.shape}"
        return [(k, Q4_TID_FFN_GATE_SHEXP, lid, w, False)]
    if sub == "mlp.shared_expert.up_proj.weight":
        assert w.shape == (512, 2048), f"{k}: {w.shape}"
        return [(k, Q4_TID_FFN_UP_SHEXP, lid, w, False)]
    if sub == "mlp.shared_expert.down_proj.weight":
        assert w.shape == (2048, 512), f"{k}: {w.shape}"
        return [(k, Q4_TID_FFN_DOWN_SHEXP, lid, w, False)]

    raise ValueError(f"Unmapped HF trunk subkey: {k} (sub={sub!r})")


def select_target_encoding(
    tid: int,
    layer_id: int,
    is_promoted_f32: bool,
    *,
    dense_policy: str = "v4-hybrid",
    upgrade_w6_to_q8: bool = False,
) -> Dict[str, Any]:
    """Choose exact Harmony `(fmt, fmt_id, layout_mode, swizzle_id, fwht, fwht_seed, group_size, scale_exp_bias, flags)`."""
    if dense_policy not in DENSE_POLICY_BF16_TIDS:
        raise ValueError(f"Unknown --dense-policy {dense_policy!r}; choose from {sorted(DENSE_POLICY_BF16_TIDS)}")

    if is_promoted_f32:
        return {
            "fmt": "F32", "fmt_id": Q4_QT_F32, "layout_mode": Q4_LAYOUT_ROW_MAJOR,
            "swizzle_id": Q4_SWZ_NONE, "fwht": 0, "fwht_seed": 0,
            "group_size": 1, "scale_exp_bias": 0, "flags": Q4_TFLAG_PROMOTED_F32,
        }

    if tid in F16_FASTPATH_TIDS:
        return {
            "fmt": "F16", "fmt_id": Q4_QT_F16, "layout_mode": Q4_LAYOUT_ROW_MAJOR,
            "swizzle_id": Q4_SWZ_NONE, "fwht": 0, "fwht_seed": 0,
            "group_size": 1, "scale_exp_bias": 0, "flags": 0,
        }

    if tid == Q4_TID_OUTPUT_LM_HEAD:
        return {
            "fmt": "W6_G64", "fmt_id": Q4_QT_HVX_W6_G64, "layout_mode": Q4_LAYOUT_HVX_TILE32,
            "swizzle_id": Q4_SWZ_HVX_TILE32, "fwht": 64, "fwht_seed": Q4_FWHT_SEED_CANONICAL,
            "group_size": 64, "scale_exp_bias": Q4_TILE32_EXP_BIAS,
            "flags": Q4_TFLAG_PAGE_ALIGNED | Q4_TFLAG_FWHT_SIGNS,
        }

    if tid in DENSE_POLICY_BF16_TIDS[dense_policy]:
        return {
            "fmt": "BF16", "fmt_id": Q4_QT_BF16, "layout_mode": Q4_LAYOUT_ROW_MAJOR,
            "swizzle_id": Q4_SWZ_NONE, "fwht": 0, "fwht_seed": 0,
            "group_size": 1, "scale_exp_bias": 0, "flags": 0,
        }

    # TILE32 quantized dense matrix (matching V2_base per-layer Q8 vs W6 budget exactly unless --upgrade-w6-to-q8)
    use_w6 = False
    if not upgrade_w6_to_q8:
        if tid in (Q4_TID_GDN_QKV, Q4_TID_GDN_GATE) and layer_id not in V2_HI_LAYERS_Q8:
            use_w6 = True
        elif tid == Q4_TID_SSM_OUT and layer_id in V2_SSM_OUT_W6_LAYERS:
            use_w6 = True
        elif tid == Q4_TID_ATTN_Q and layer_id not in V2_HI_LAYERS_Q8:
            use_w6 = True

    use_sign = tid in SIGNED_FWHT_TIDS
    return {
        "fmt": "W6_G64" if use_w6 else "Q8_G64",
        "fmt_id": Q4_QT_HVX_W6_G64 if use_w6 else Q4_QT_HVX_Q8_G64,
        "layout_mode": Q4_LAYOUT_HVX_TILE32,
        "swizzle_id": Q4_SWZ_HVX_TILE32,
        "fwht": 64,
        "fwht_seed": Q4_FWHT_SEED_CANONICAL if use_sign else 0,
        "group_size": 64,
        "scale_exp_bias": Q4_TILE32_EXP_BIAS,
        "flags": Q4_TFLAG_FWHT_SIGNS if use_sign else 0,
    }


def encode_harmony_tensor(
    name: str,
    tid: int,
    layer_id: int,
    arr_f32: np.ndarray,
    enc: Mapping[str, Any],
    *,
    torch_device: Optional[str] = None,
) -> Tuple[bytes, Dict[str, Any], Optional[float]]:
    """Encode a normalized Harmony tensor into its exact binary payload + scale audit + optional SQNR."""
    fmt_id = int(enc["fmt_id"])
    if fmt_id == Q4_QT_F32:
        raw = np.ascontiguousarray(arr_f32, dtype="<f4").tobytes()
        if not np.all(np.isfinite(arr_f32)):
            raise ValueError(f"{name}: non-finite values in F32 tensor")
        return raw, {"nan": 0, "inf": 0, "subnormal": 0, "zero": 0}, None

    if fmt_id == Q4_QT_F16:
        mx = float(np.max(np.abs(arr_f32)))
        if mx >= FP16_MAX_NORMAL:
            raise OverflowError(f"{name}: F16 overflow ({mx:.2f} >= 65504)")
        f16 = np.ascontiguousarray(arr_f32, dtype="<f2")
        return f16.tobytes(), {"nan": 0, "inf": 0, "subnormal": 0, "zero": 0}, None

    if fmt_id == Q4_QT_BF16:
        u16 = f32_to_bf16_u16_np(arr_f32)
        return u16.tobytes(), {"nan": 0, "inf": 0, "subnormal": 0, "zero": 0}, None

    apply_sign = bool(int(enc["flags"]) & Q4_TFLAG_FWHT_SIGNS)
    if fmt_id == Q4_QT_HVX_Q8_G64:
        return quantize_q8_g64_tile32(arr_f32, apply_sign=apply_sign, label=name, torch_device=torch_device)
    if fmt_id == Q4_QT_HVX_W6_G64:
        return quantize_w6_g64_tile32(arr_f32, apply_sign=apply_sign, label=name, torch_device=torch_device)
    raise ValueError(f"Unsupported target fmt_id={fmt_id} for {name}")


# =============================================================================
# 3. `V2_base` `.q4rm` Contract Reader & Cosine Auditor
# =============================================================================

def read_q4rm_tensor_directory(q4rm_path: Path) -> Dict[str, Any]:
    """Read header segment bounds & all dense/lm_head tensor descriptors from a Harmony `.q4rm`."""
    with open(q4rm_path, "rb") as f:
        hdr = f.read(4096)
        magic, ver, hbytes, mflags, tot_b = struct.unpack_from("<4IQ", hdr, 0)
        assert magic == Q4_MAGIC_RM and ver == Q4_FORMAT_VERSION and hbytes == 4096
        segs = struct.unpack_from("<16Q", hdr, 192)
        (tdir_off, tcnt, edir_off, ecnt, meta_off, meta_b,
         d_off, d_b, lm_off, lm_b, e_off, e_b, exp_off, exp_b, mtp_off, mtp_b) = segs
        f.seek(tdir_off)
        traw = f.read(tcnt * 128)

    dense_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
    lm_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for i in range(tcnt):
        td = struct.unpack_from(_TDESC_FMT, traw, i * 128)
        fo, bs, d0, d1, d2, d3 = td[0:6]
        flags, fseed, crc, hint, tid, lid, qt, fwht, lmode, ndims, npl, sdt, gs, ebias, swz = td[18:33]
        rec = {
            "index": i, "file_offset": fo, "byte_size": bs,
            "dims": [d0, d1, d2, d3], "n_dims": ndims,
            "tid": tid, "layer": lid, "qtype": qt, "fwht": fwht,
            "layout_mode": lmode, "flags": flags, "fwht_seed": fseed,
            "group_size": gs, "scale_exp_bias": ebias, "swizzle_id": swz,
            "region_hint": hint,
        }
        if d_b > 0 and d_off <= fo < d_off + d_b:
            dense_map[(tid, lid)] = rec
        elif lm_b > 0 and lm_off <= fo < lm_off + lm_b:
            lm_map[(tid, lid)] = rec

    return {
        "mflags": mflags,
        "dense_off": d_off, "dense_bytes": d_b,
        "lm_off": lm_off, "lm_bytes": lm_b,
        "dense_map": dense_map,
        "lm_map": lm_map,
    }


def _expected_ggml_dims_from_shape(shape: Sequence[int]) -> Tuple[List[int], int]:
    """Convert row-major NumPy shape `[N, K]` or `[D]` -> Harmony/GGML `dims=[K, N, 0, 0]` & `n_dims`."""
    if len(shape) == 1:
        return [int(shape[0]), 0, 0, 0], 1
    if len(shape) == 2:
        return [int(shape[1]), int(shape[0]), 0, 0], 2
    raise ValueError(f"Unsupported tensor rank for sidecar: {shape}")


def validate_entries_against_base_q4rm(
    dense_entries: Sequence[Mapping[str, Any]],
    lm_entry: Optional[Mapping[str, Any]],
    base_dir: Mapping[str, Any],
) -> Dict[str, Any]:
    """Assert 1:1 `(tid, layer_id, dims, n_dims)` parity against a real Harmony base `.q4rm`."""
    dense_map = base_dir["dense_map"]
    lm_map = base_dir["lm_map"]
    checked = 0
    for e in dense_entries:
        key = (int(e["tid"]), int(e["layer"]))
        if key not in dense_map:
            raise AssertionError(f"Sidecar dense key {key} ({e['name']}) not found in base .q4rm dense segment!")
        b = dense_map[key]
        exp_dims, exp_nd = _expected_ggml_dims_from_shape(e["shape"])
        if b["dims"] != exp_dims or b["n_dims"] != exp_nd:
            raise AssertionError(
                f"Shape mismatch on {key} ({e['name']}): sidecar dims={exp_dims} (nd={exp_nd}) != base dims={b['dims']} (nd={b['n_dims']})"
            )
        checked += 1

    if lm_entry is not None:
        key = (int(lm_entry["tid"]), int(lm_entry["layer"]))
        if key not in lm_map:
            raise AssertionError(f"lm_head key {key} not found in base .q4rm lm_head segment!")
        b = lm_map[key]
        exp_dims, exp_nd = _expected_ggml_dims_from_shape(lm_entry["shape"])
        if b["dims"] != exp_dims or b["n_dims"] != exp_nd:
            raise AssertionError(f"lm_head shape mismatch: sidecar={exp_dims} != base={b['dims']}")

    covered_keys = {(int(e["tid"]), int(e["layer"])) for e in dense_entries}
    uncovered = sorted(set(dense_map.keys()) - covered_keys)
    # Only Q4_TID_KV_V_CENTER (tid=50, 10 QSA layers) is expected uncovered (not an HF parameter)
    unexpected_uncovered = [k for k in uncovered if k[0] != Q4_TID_KV_V_CENTER]
    if unexpected_uncovered:
        raise AssertionError(f"Uncovered non-KV_V_CENTER dense tensors in base .q4rm: {unexpected_uncovered[:10]}")

    return {
        "dense_checked": checked,
        "lm_head_checked": lm_entry is not None,
        "uncovered_kv_v_center": len(uncovered),
        "unexpected_uncovered": 0,
    }


def _read_base_f32_tensor(q4rm_path: Path, desc: Mapping[str, Any]) -> Optional[np.ndarray]:
    if int(desc["qtype"]) != Q4_QT_F32:
        return None
    with open(q4rm_path, "rb") as f:
        f.seek(int(desc["file_offset"]))
        raw = f.read(int(desc["byte_size"]))
    return np.frombuffer(raw, dtype="<f4").copy()


def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return float(np.dot(af, bf) / (na * nb))


# =============================================================================
# 4. Main Export Pipeline (`fitq_model_ac` -> `.q4sc` Sidecars + RAM Audit)
# =============================================================================

def estimate_p12_bytes(tid: int, fmt_id: int, shape: Sequence[int], raw_bytes: int) -> int:
    """Estimate post-`pack_p12_q4rm.py` (`HVX_P12_BF16`) size (`~0.752x` on qualifying 2D BF16)."""
    if fmt_id == Q4_QT_BF16 and len(shape) == 2 and (int(shape[1]) % 256 == 0) and raw_bytes >= 65536:
        return int(round(raw_bytes * 0.752))
    return raw_bytes


def export_sidecars_from_source(
    hx: Any,
    out_dir: Path,
    *,
    dense_policy: str = "v4-hybrid",
    upgrade_w6_to_q8: bool = False,
    native_fitq_t4_dense: bool = False,
    src_vhead_order: str = "grouped",
    base_q4rm: Optional[Path] = None,
    audit_vs_base: bool = False,
    torch_device: Optional[str] = None,
    strict_value_checks: bool = True,
) -> Dict[str, Any]:
    """Stream EVERY dense/control + `lm_head` + `ple_proj` tensor from an open `HxFile` (or mock)
    and emit `ac_dense_all.q4sc`, `lm_head_w6_g64.q4sc`, `ple_proj_bf16.q4sc`, and JSON reports.

    When `native_fitq_t4_dense=True`, eligible `FITQ-t4` dense attention/GDN matrices
    (`in_proj_qkv`, `in_proj_z`, `out_proj`, `q_proj`, `o_proj`) are packed directly as raw
    `"FTQ1"` blobs (`Q4_QT_HVX_FITQ_T4=63`, `Q4_LAYOUT_HVX_FITQ32=7`) with ZERO dequant/requant.
    """
    t0 = time.time()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_info = read_q4rm_tensor_directory(base_q4rm) if (base_q4rm is not None and base_q4rm.is_file()) else None

    dense_q4sc_path = out_dir / "ac_dense_all.q4sc"
    lm_q4sc_path = out_dir / "lm_head_w6_g64.q4sc"
    ple_q4sc_path = out_dir / "ple_proj_bf16.q4sc"

    # Sort keys deterministically so output `.q4sc` files are reproducible byte-for-byte
    all_keys = sorted(hx.tensors.keys())
    dense_entries: List[Dict[str, Any]] = []
    ple_blobs: Dict[int, Tuple[Dict[str, Any], bytes]] = {}
    lm_entry: Optional[Dict[str, Any]] = None

    by_source_kind: Dict[str, int] = {}
    by_target_fmt: Dict[str, Dict[str, Any]] = {}
    sqnr_samples: Dict[str, List[float]] = {}
    base_cos_audit: List[Dict[str, Any]] = []
    skipped_keys: List[str] = []
    native_fitq_packed: List[str] = []
    native_fitq_fallbacks: Dict[str, List[str]] = {}

    dense_tmp = dense_q4sc_path.with_suffix(".q4sc.tmp")
    dense_cursor = 0
    dense_hasher = hashlib.sha256()

    with open(dense_tmp, "wb") as f_dense:
        for raw_key in all_keys:
            ent = hx.tensors[raw_key]
            ekind = str(ent.get("kind", ""))
            if should_skip_fitq_key(raw_key, ekind):
                skipped_keys.append(raw_key)
                continue

            # Wave-12: Zero-dequant raw FTQ1-t4 fast path for eligible packed t4 dense mats!
            if native_fitq_t4_dense:
                resolved_nf = _resolve_native_fitq_key(raw_key)
                if resolved_nf is not None:
                    logical_name, tid, lid = resolved_nf
                    nf_res, nf_reason = _try_extract_native_fitq_t4_from_hx(
                        hx, raw_key, tid, src_vhead_order=src_vhead_order
                    )
                    if nf_res is not None:
                        blob, aud, oshape, fitq_meta = nf_res
                        exp_shape, exp_is_f32 = CANONICAL_TID_SHAPES[tid]
                        if oshape != exp_shape or exp_is_f32:
                            raise AssertionError(f"{logical_name}: native FTQ1 shape {oshape} != {exp_shape}")
                        by_source_kind[ekind] = by_source_kind.get(ekind, 0) + 1
                        fstats = by_target_fmt.setdefault("HVX_FITQ_T4", {"count": 0, "raw_bytes": 0, "est_p12_bytes": 0})
                        fstats["count"] += 1
                        fstats["raw_bytes"] += len(blob)
                        fstats["est_p12_bytes"] += len(blob)
                        aligned_off = align_up(dense_cursor, Q4_ALIGN_VEC)
                        if aligned_off > dense_cursor:
                            pad = b"\x00" * (aligned_off - dense_cursor)
                            f_dense.write(pad)
                            dense_hasher.update(pad)
                            dense_cursor = aligned_off
                        meta_rec: Dict[str, Any] = {
                            "name": logical_name,
                            "source_fitq_kind": ekind,
                            "tid": int(tid),
                            "layer": int(lid),
                            "fmt": "HVX_FITQ_T4",
                            "fmt_id": Q4_QT_HVX_FITQ_T4,
                            "layout_mode": Q4_LAYOUT_HVX_FITQ32,
                            "swizzle_id": Q4_SWZ_NONE,
                            "fwht": 0,
                            "fwht_block": 0,
                            "fwht_seed": 0,
                            "group_size": 1,
                            "scale_exp_bias": 0,
                            "scale_dtype": 0,
                            "n_planes": 1,
                            "flags": 0,
                            "mem_hint": Q4_MHINT_DENSE,
                            "shape": [int(oshape[0]), int(oshape[1])],
                            "offset": dense_cursor,
                            "nbytes": len(blob),
                            "sha256": sha256_bytes(blob),
                            "scale_audit": aud,
                            "fitq_meta": fitq_meta,
                        }
                        f_dense.write(blob)
                        dense_hasher.update(blob)
                        dense_cursor += len(blob)
                        dense_entries.append(meta_rec)
                        native_fitq_packed.append(logical_name)
                        continue
                    if nf_reason is not None:
                        native_fitq_fallbacks.setdefault(nf_reason, []).append(logical_name)

            # Pull exact original-basis FP32 tensor (automatically applies AlphaCentauri s_row + V^T W~ U!)
            w_raw = hx.weight(raw_key)
            if hasattr(w_raw, "detach"):
                w_np = w_raw.detach().float().cpu().numpy()
            else:
                w_np = np.asarray(w_raw, dtype=np.float32)

            expanded = expand_and_normalize_qwen4_tensor(
                raw_key, w_np, strict_value_checks=strict_value_checks
            )
            by_source_kind[ekind] = by_source_kind.get(ekind, 0) + len(expanded)

            for logical_name, tid, lid, arr_f32, is_f32 in expanded:
                # Verify exact canonical shape
                exp_shape, exp_is_f32 = CANONICAL_TID_SHAPES[tid]
                if tuple(arr_f32.shape) != exp_shape or is_f32 != exp_is_f32:
                    raise AssertionError(
                        f"{logical_name} (tid={tid}, L={lid}): got shape={arr_f32.shape} is_f32={is_f32}, "
                        f"expected shape={exp_shape} is_f32={exp_is_f32}"
                    )

                enc = select_target_encoding(
                    tid, lid, is_f32,
                    dense_policy=dense_policy,
                    upgrade_w6_to_q8=upgrade_w6_to_q8,
                )
                blob, aud, sqnr = encode_harmony_tensor(
                    logical_name, tid, lid, arr_f32, enc, torch_device=torch_device
                )

                # Optional real-value cosine guard vs V2_base for F32 control tensors!
                if audit_vs_base and base_info is not None and is_f32 and (tid, lid) in base_info["dense_map"]:
                    ref_f32 = _read_base_f32_tensor(base_q4rm, base_info["dense_map"][(tid, lid)])
                    if ref_f32 is not None and ref_f32.size == arr_f32.size:
                        c = _cosine_np(arr_f32, ref_f32)
                        base_cos_audit.append({"tid": tid, "layer": lid, "name": logical_name, "cos_vs_base": round(c, 6)})
                        if c < 0.85:
                            raise RuntimeError(
                                f"PARITY GUARD FAILED on {logical_name} (tid={tid}, L={lid}): "
                                f"cosine vs V2_base = {c:.4f} (< 0.85; check norm +1 fold / A_log / V-head tiling!)"
                            )

                if sqnr is not None:
                    sqnr_samples.setdefault(enc["fmt"], []).append(sqnr)

                # Track target format byte stats
                fstats = by_target_fmt.setdefault(enc["fmt"], {"count": 0, "raw_bytes": 0, "est_p12_bytes": 0})
                fstats["count"] += 1
                fstats["raw_bytes"] += len(blob)
                fstats["est_p12_bytes"] += estimate_p12_bytes(tid, int(enc["fmt_id"]), arr_f32.shape, len(blob))

                meta_rec: Dict[str, Any] = {
                    "name": logical_name,
                    "source_fitq_kind": ekind,
                    "tid": int(tid),
                    "layer": int(lid),
                    "fmt": str(enc["fmt"]),
                    "fmt_id": int(enc["fmt_id"]),
                    "layout_mode": int(enc["layout_mode"]),
                    "swizzle_id": int(enc["swizzle_id"]),
                    "fwht": int(enc["fwht"]),           # read directly by merge_v4_fitq_q4rm._apply_sidecar_to_tdesc!
                    "fwht_block": int(enc["fwht"]),     # compatibility alias
                    "fwht_seed": int(enc["fwht_seed"]), # explicit 0x5134524D on signed FWHT, 0 otherwise!
                    "group_size": int(enc["group_size"]),
                    "scale_exp_bias": int(enc["scale_exp_bias"]),
                    "n_planes": 1,
                    "flags": int(enc["flags"]),
                    "mem_hint": Q4_MHINT_LM_HEAD if tid == Q4_TID_OUTPUT_LM_HEAD else Q4_MHINT_DENSE,
                    "shape": [int(x) for x in arr_f32.shape],
                    "offset": 0,
                    "nbytes": len(blob),
                    "sha256": sha256_bytes(blob),
                    "scale_audit": aud,
                }

                if tid == Q4_TID_OUTPUT_LM_HEAD:
                    lm_sha = atomic_write_bytes(lm_q4sc_path, blob)
                    meta_rec["offset"] = 0
                    atomic_write_json(Path(str(lm_q4sc_path) + ".json"), meta_rec)
                    write_ok_sidecar(lm_q4sc_path, lm_sha)
                    lm_entry = meta_rec
                else:
                    # 128B-align every tensor inside ac_dense_all.q4sc
                    aligned_off = align_up(dense_cursor, Q4_ALIGN_VEC)
                    if aligned_off > dense_cursor:
                        pad = b"\x00" * (aligned_off - dense_cursor)
                        f_dense.write(pad)
                        dense_hasher.update(pad)
                        dense_cursor = aligned_off
                    meta_rec["offset"] = dense_cursor
                    f_dense.write(blob)
                    dense_hasher.update(blob)
                    dense_cursor += len(blob)
                    dense_entries.append(meta_rec)

                    if lid == 1 and tid in (Q4_TID_PLE_KEY, Q4_TID_PLE_VALUE):
                        ple_blobs[tid] = (dict(meta_rec), blob)

        # Pad ac_dense_all.q4sc tail to 128B
        end_off = align_up(dense_cursor, Q4_ALIGN_VEC)
        if end_off > dense_cursor:
            pad = b"\x00" * (end_off - dense_cursor)
            f_dense.write(pad)
            dense_hasher.update(pad)
            dense_cursor = end_off

    os.replace(dense_tmp, dense_q4sc_path)
    dense_sha = dense_hasher.hexdigest()
    atomic_write_json(Path(str(dense_q4sc_path) + ".json"), dense_entries)
    write_ok_sidecar(dense_q4sc_path, dense_sha)

    # Emit standalone ple_proj_bf16.q4sc + .json (compatible with merge_v4_fitq_q4rm.py --ple-proj-bf16)
    ple_entries_out: List[Dict[str, Any]] = []
    if Q4_TID_PLE_KEY in ple_blobs and Q4_TID_PLE_VALUE in ple_blobs:
        k_meta, k_blob = ple_blobs[Q4_TID_PLE_KEY]
        v_meta, v_blob = ple_blobs[Q4_TID_PLE_VALUE]
        off_k = 0
        off_v = align_up(len(k_blob), Q4_ALIGN_VEC)
        ple_buf = bytearray(align_up(off_v + len(v_blob), Q4_ALIGN_VEC))
        ple_buf[off_k:off_k + len(k_blob)] = k_blob
        ple_buf[off_v:off_v + len(v_blob)] = v_blob
        ple_sha = atomic_write_bytes(ple_q4sc_path, bytes(ple_buf))
        k_meta["offset"] = off_k
        v_meta["offset"] = off_v
        ple_entries_out = [k_meta, v_meta]
        atomic_write_json(Path(str(ple_q4sc_path) + ".json"), ple_entries_out)
        write_ok_sidecar(ple_q4sc_path, ple_sha)

    # Optional strict 1:1 contract check against real base .q4rm
    base_validation = (
        validate_entries_against_base_q4rm(dense_entries, lm_entry, base_info)
        if base_info is not None
        else {"validated": False}
    )

    # Exact dense RAM budget accounting (excluding lm_head, adding untouched 10x KV_V_CENTER = 20 KiB)
    kv_v_center_bytes = 10 * 512 * 4  # 20,480 B kept from V2_base
    dense_raw_bytes = sum(int(e["nbytes"]) for e in dense_entries) + kv_v_center_bytes
    dense_p12_bytes = sum(
        estimate_p12_bytes(int(e["tid"]), int(e["fmt_id"]), e["shape"], int(e["nbytes"]))
        for e in dense_entries
    ) + kv_v_center_bytes
    v2_base_dense_mib = 1588.90
    v4_base_dense_mib = 1608.28

    report = {
        "schema": "harmony_ac_dense_sidecar_export_v1",
        "dense_policy": dense_policy,
        "upgrade_w6_to_q8": bool(upgrade_w6_to_q8),
        "native_fitq_t4_dense": bool(native_fitq_t4_dense),
        "src_vhead_order": src_vhead_order,
        "elapsed_sec": round(time.time() - t0, 2),
        "counts": {
            "dense_exported": len(dense_entries),
            "lm_head_exported": 1 if lm_entry is not None else 0,
            "ple_proj_standalone": len(ple_entries_out),
            "total_exported": len(dense_entries) + (1 if lm_entry is not None else 0),
            "native_fitq_t4_dense_packed": len(native_fitq_packed),
            "native_fitq_t4_dense_fallbacks": {k: len(v) for k, v in sorted(native_fitq_fallbacks.items())},
            "skipped_keys": len(skipped_keys),
            "by_source_fitq_kind": by_source_kind,
        },
        "dense_ram_budget_mib": {
            "raw_mib": round(dense_raw_bytes / 1048576.0, 2),
            "post_p12_est_mib": round(dense_p12_bytes / 1048576.0, 2),
            "delta_vs_v2_base_raw_mib": round(dense_raw_bytes / 1048576.0 - v2_base_dense_mib, 2),
            "delta_vs_v4_base_raw_mib": round(dense_raw_bytes / 1048576.0 - v4_base_dense_mib, 2),
            "delta_vs_v4_base_post_p12_mib": round(dense_p12_bytes / 1048576.0 - v4_base_dense_mib, 2),
        },
        "by_target_format": {
            k: {
                "count": v["count"],
                "raw_mib": round(v["raw_bytes"] / 1048576.0, 2),
                "est_p12_mib": round(v["est_p12_bytes"] / 1048576.0, 2),
                "min_sqnr_db": round(min(sqnr_samples[k]), 2) if k in sqnr_samples else None,
                "mean_sqnr_db": round(float(np.mean(sqnr_samples[k])), 2) if k in sqnr_samples else None,
            }
            for k, v in sorted(by_target_fmt.items())
        },
        "artifacts": {
            "ac_dense_all": {"path": str(dense_q4sc_path), "bytes": dense_cursor, "sha256": dense_sha},
            "lm_head_w6_g64": {
                "path": str(lm_q4sc_path),
                "bytes": int(lm_entry["nbytes"]) if lm_entry else 0,
                "fwht_seed": hex(int(lm_entry["fwht_seed"])) if lm_entry else None,
                "sha256": lm_entry["sha256"] if lm_entry else None,
            },
            "ple_proj_bf16": {
                "path": str(ple_q4sc_path),
                "entries": len(ple_entries_out),
                "bytes": ple_q4sc_path.stat().st_size if ple_q4sc_path.is_file() else 0,
            },
        },
        "base_q4rm_validation": base_validation,
        "base_f32_cosine_audit_min": min((x["cos_vs_base"] for x in base_cos_audit), default=None),
    }
    atomic_write_json(out_dir / "ac_export_report.json", report)
    return report


# =============================================================================
# 5. Offline Self-Test (Real `V2_base` Contract + C11/Merge/P12 Parity!)
# =============================================================================

def _build_full_40l_mock_hf_keys() -> Dict[str, Tuple[Tuple[int, ...], str]]:
    """Build exact 40-layer Qwen4-35B-A3B HF tensor catalog (all 890 HF keys -> 900 Harmony tids)."""
    specs: Dict[str, Tuple[Tuple[int, ...], str]] = {
        "lm_head.weight": ((248320, 2048), "plain8"),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": ((8192,), "exact"),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": ((256, 8192), "exact"),
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": ((8192, 256), "exact"),
        # Skipped keys to verify filter
        "model.language_model.embed_tokens.weight": ((248320, 2048), "int8row"),
        "model.language_model.layers.0.mlp.experts.0.gate_up": ((1024, 2048), "packed"),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": ((1024, 128), "exact"),
        "model.visual.patch_embed.proj.weight": ((1152, 3, 2, 14, 14), "exact"),
        "mtp.fc_embedding.weight": ((2048, 2048), "packed"),
        "sign_vec_0": ((2048,), "signs"),
    }
    for l in range(40):
        p = f"model.language_model.layers.{l}."
        # Hyper-connections
        specs[p + "attn_hyper_connection.hc_norm.weight"] = ((8192,), "exact")
        specs[p + "attn_hyper_connection.input_mix_weight_down.weight"] = ((256, 8192), "plain8")
        specs[p + "attn_hyper_connection.block_inject_weight.weight"] = ((4, 8192), "exact")
        specs[p + "attn_hyper_connection.input_mix_weight_up.weight"] = ((8192, 256), "plain8")
        specs[p + "mlp_hyper_connection.hc_norm.weight"] = ((8192,), "exact")
        specs[p + "mlp_hyper_connection.input_mix_weight_down.weight"] = ((256, 8192), "plain8")
        specs[p + "mlp_hyper_connection.block_inject_weight.weight"] = ((4, 8192), "exact")
        specs[p + "mlp_hyper_connection.input_mix_weight_up.weight"] = ((8192, 256), "plain8")
        # MoE dense
        specs[p + "mlp.gate.weight"] = ((256, 2048), "exact")
        specs[p + "mlp.shared_expert_gate.weight"] = ((1, 2048), "exact")
        specs[p + "mlp.shared_expert.gate_proj.weight"] = ((512, 2048), "plain8")
        specs[p + "mlp.shared_expert.up_proj.weight"] = ((512, 2048), "plain8")
        specs[p + "mlp.shared_expert.down_proj.weight"] = ((2048, 512), "plain8")
        # Layer-1 PLE
        if l == 1:
            specs[p + "ple.key_proj.weight"] = ((8192, 2048), "exact")
            specs[p + "ple.value_proj.weight"] = ((2048, 2048), "exact")
            specs[p + "ple.norm_key.weight"] = ((8192,), "exact")
            specs[p + "ple.norm_query.weight"] = ((8192,), "exact")
            specs[p + "ple.norm_conv.weight"] = ((8192,), "exact")
            specs[p + "ple.conv1d.weight"] = ((8192, 1, 4), "exact")
        # Token mixer: QSA vs GDN
        if l in QSA_LAYERS:
            specs[p + "self_attn.q_proj.weight"] = ((8192, 2048), "packed")
            specs[p + "self_attn.k_proj.weight"] = ((512, 2048), "exact")
            specs[p + "self_attn.v_proj.weight"] = ((512, 2048), "exact")
            specs[p + "self_attn.q_norm.weight"] = ((256,), "exact")
            specs[p + "self_attn.k_norm.weight"] = ((256,), "exact")
            specs[p + "self_attn.o_proj.weight"] = ((2048, 4096), "packed")
            specs[p + "self_attn.indexer.index_qk_proj.weight"] = ((640, 2048), "exact")
            specs[p + "self_attn.indexer.q_layernorm.weight"] = ((128,), "exact")
            specs[p + "self_attn.indexer.k_layernorm.weight"] = ((128,), "exact")
        else:
            specs[p + "linear_attn.in_proj_qkv.weight"] = ((8192, 2048), "packed")
            specs[p + "linear_attn.in_proj_z.weight"] = ((4096, 2048), "packed")
            specs[p + "linear_attn.in_proj_b.weight"] = ((32, 2048), "exact")
            specs[p + "linear_attn.in_proj_a.weight"] = ((32, 2048), "exact")
            specs[p + "linear_attn.A_log"] = ((32,), "exact")
            specs[p + "linear_attn.dt_bias"] = ((32,), "exact")
            specs[p + "linear_attn.conv1d.weight"] = ((8192, 1, 4), "exact")
            specs[p + "linear_attn.norm.weight"] = ((128,), "exact")
            specs[p + "linear_attn.out_proj.weight"] = ((2048, 4096), "packed")
    return specs


def run_selftest(base_q4rm_override: Optional[Path] = None) -> None:
    print("=== hw_quant/v4/export_ac_dense_sidecars.py offline self-test ===")
    rng = np.random.default_rng(20261213)

    # 1. Verify Q8_G64 & W6_G64 TILE32 bit-exact pack -> dequant round-trip (signed & unsigned FWHT-64)
    for apply_sign in (False, True):
        w_test = rng.normal(0.0, 0.04, size=(64, 512)).astype(np.float32)
        b_q8, a_q8, sq_q8 = quantize_q8_g64_tile32(w_test, apply_sign=apply_sign, label="st_q8")
        assert len(b_q8) == (64 // 32) * 33 * 512 and a_q8["subnormal"] == 0 and sq_q8 > 40.0
        dq_q8 = dequant_matrix_q8_g64_tile32(b_q8, 64, 512)
        w_rot = apply_fwht64_np(w_test, apply_sign=apply_sign)
        assert _cosine_np(dq_q8, w_rot) > 0.9999

        b_w6, a_w6, sq_w6 = quantize_w6_g64_tile32(w_test, apply_sign=apply_sign, label="st_w6")
        assert len(b_w6) == (64 // 32) * 25 * 512 and a_w6["subnormal"] == 0 and sq_w6 > 31.0
        dq_w6 = dequant_matrix_w6_g64_tile32(b_w6, 64, 512)
        assert _cosine_np(dq_w6, w_rot) > 0.9995
    print("  [PASS] 1. Q8_G64 & W6_G64 TILE32 (signed & unsigned FWHT-64, bias=+7, sub=0) round-trip OK")

    # 2. Verify GDN V-head grouped <-> tiled permutation + norm +1 fold + direct linear_attn.norm + -exp(A_log)
    v_in = np.arange(32 * 128, dtype=np.float32).reshape(32 * 128, 1)
    v_tiled = gdn_vhead_grouped_to_tiled_axis0_np(v_in, 128)
    # In HF grouped [16, 2, 128], head 0 is pair 0 elem 0, head 1 is pair 0 elem 1 -> tiled places pair0 elem1 at vh=16!
    assert float(v_tiled[0, 0]) == 0.0 and float(v_tiled[16 * 128, 0]) == 128.0 and float(v_tiled[128, 0]) == 256.0
    a_log = np.linspace(-2.0, 2.0, 32, dtype=np.float32)
    exp_a = expand_and_normalize_qwen4_tensor("model.language_model.layers.0.linear_attn.A_log", a_log)[0][3]
    assert np.all(exp_a < 0.0) and abs(float(exp_a[16]) - (-math.exp(float(a_log[1])))) < 1e-5
    ssm_n = np.full((128,), 0.95, dtype=np.float32)
    out_sn = expand_and_normalize_qwen4_tensor("model.language_model.layers.0.linear_attn.norm.weight", ssm_n)[0][3]
    assert np.allclose(out_sn, 0.95)  # NEVER +1.0!
    q_n = np.full((256,), 0.25, dtype=np.float32)
    out_qn = expand_and_normalize_qwen4_tensor("model.language_model.layers.3.self_attn.q_norm.weight", q_n)[0][3]
    assert np.allclose(out_qn, 1.25)  # Folded +1.0!
    print("  [PASS] 2. GDN V-head tiling, -exp(A_log), direct linear_attn.norm (no +1), and Gemma (+1) folds OK")

    # 3. Verify ALL 899 trunk dense/control tensors + lm_head (900 total) against REAL V2_base .q4rm!
    base_q4rm = base_q4rm_override or (HW_QUANT_DIR / "out_v2" / "qwen4_rm11_A_iq_v2.q4rm")
    full_specs = _build_full_40l_mock_hf_keys()
    # Validate all 900 logical mappings & shapes (zero allocation for huge tensors by testing exact metadata + policy math)
    mapped_dense: List[Dict[str, Any]] = []
    mapped_lm: Optional[Dict[str, Any]] = None
    policy_raw: Dict[str, int] = {pol: 10 * 512 * 4 for pol in DENSE_POLICY_BF16_TIDS}
    policy_p12: Dict[str, int] = {pol: 10 * 512 * 4 for pol in DENSE_POLICY_BF16_TIDS}

    for k, (sh, ekind) in sorted(full_specs.items()):
        if should_skip_fitq_key(k, ekind):
            continue
        if k == "lm_head.weight":
            exp_list = [(k, Q4_TID_OUTPUT_LM_HEAD, Q4_LAYER_GLOBAL, (248320, 2048), False)]
        elif k.endswith("indexer.index_qk_proj.weight"):
            lid = int(_LAYER_RE.match(k).group(1))
            exp_list = [
                (k + ".q", Q4_TID_INDEXER_Q_PROJ, lid, (512, 2048), False),
                (k + ".k", Q4_TID_INDEXER_K_PROJ, lid, (128, 2048), False),
            ]
        else:
            if int(np.prod(sh)) <= 65536:
                arr = np.full(sh, 0.95 if "linear_attn.norm" in k else 0.05, dtype=np.float32)
                res_e = expand_and_normalize_qwen4_tensor(k, arr)
                exp_list = [(nm, tid, lid, tuple(a.shape), is_f32) for nm, tid, lid, a, is_f32 in res_e]
            else:
                dummy = np.broadcast_to(np.float32(0.05), sh)
                if "in_proj_qkv" in k or "conv1d" in k:
                    dummy = np.zeros(sh, dtype=np.float32)
                res_e = expand_and_normalize_qwen4_tensor(k, dummy)
                exp_list = [(nm, tid, lid, tuple(a.shape), is_f32) for nm, tid, lid, a, is_f32 in res_e]

        for nm, tid, lid, osh, is_f32 in exp_list:
            rec = {"name": nm, "tid": tid, "layer": lid, "shape": list(osh)}
            if tid == Q4_TID_OUTPUT_LM_HEAD:
                mapped_lm = rec
                continue
            mapped_dense.append(rec)
            for pol in DENSE_POLICY_BF16_TIDS:
                enc = select_target_encoding(tid, lid, is_f32, dense_policy=pol)
                fid = int(enc["fmt_id"])
                if fid == Q4_QT_F32:
                    nb = int(np.prod(osh)) * 4
                elif fid in (Q4_QT_F16, Q4_QT_BF16):
                    nb = int(np.prod(osh)) * 2
                elif fid == Q4_QT_HVX_Q8_G64:
                    nb = (osh[0] // 32) * 33 * osh[1]
                elif fid == Q4_QT_HVX_W6_G64:
                    nb = (osh[0] // 32) * 25 * osh[1]
                else:
                    raise AssertionError(fid)
                policy_raw[pol] += nb
                policy_p12[pol] += estimate_p12_bytes(tid, fid, osh, nb)

    assert len(mapped_dense) == 899 and mapped_lm is not None, f"Expected 899+1, got {len(mapped_dense)}"
    if base_q4rm.is_file():
        b_info = read_q4rm_tensor_directory(base_q4rm)
        val_rep = validate_entries_against_base_q4rm(mapped_dense, mapped_lm, b_info)
        assert val_rep["dense_checked"] == 899 and val_rep["lm_head_checked"] and val_rep["unexpected_uncovered"] == 0
        # Real-value F32 transform parity against live V2_base F32 control tensors
        def _untile0(a: np.ndarray, hd: int) -> np.ndarray:
            return np.ascontiguousarray(np.swapaxes(a.reshape(2, 16, hd, *a.shape[1:]), 0, 1).reshape(32 * hd, *a.shape[1:]))
        for tid_chk, lid_chk, hf_key, mode in (
            (Q4_TID_OUTPUT_HC_NORM, Q4_LAYER_GLOBAL, "model.language_model.hyper_connection_mixer.hc_norm.weight", "gemma"),
            (Q4_TID_HC_ATTN_NORM, 0, "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", "gemma"),
            (Q4_TID_SSM_A, 0, "model.language_model.layers.0.linear_attn.A_log", "ssm_a"),
            (Q4_TID_SSM_DT_BIAS, 0, "model.language_model.layers.0.linear_attn.dt_bias", "tile1"),
            (Q4_TID_SSM_NORM, 0, "model.language_model.layers.0.linear_attn.norm.weight", "direct"),
            (Q4_TID_SSM_CONV1D, 0, "model.language_model.layers.0.linear_attn.conv1d.weight", "ssm_conv"),
            (Q4_TID_ATTN_Q_NORM, 3, "model.language_model.layers.3.self_attn.q_norm.weight", "gemma"),
            (Q4_TID_PLE_CONV1D, 1, "model.language_model.layers.1.ple.conv1d.weight", "ple_conv"),
            (Q4_TID_PLE_NORM_KEY, 1, "model.language_model.layers.1.ple.norm_key.weight", "gemma"),
            (Q4_TID_FFN_GATE_INP_SHEXP, 0, "model.language_model.layers.0.mlp.shared_expert_gate.weight", "shexp_gate"),
        ):
            ref = _read_base_f32_tensor(base_q4rm, b_info["dense_map"][(tid_chk, lid_chk)])
            assert ref is not None
            if mode == "gemma":
                hf_raw = ref - np.float32(1.0)
            elif mode == "ssm_a":
                hf_raw = np.log(-_untile0(ref, 1).astype(np.float64)).astype(np.float32)
            elif mode == "tile1":
                hf_raw = _untile0(ref, 1)
            elif mode == "direct":
                hf_raw = ref.copy()
            elif mode == "ssm_conv":
                c2 = ref.reshape(8192, 4).copy()
                c2[4096:] = _untile0(c2[4096:], 128)
                hf_raw = c2[:, None, :]
            elif mode == "ple_conv":
                hf_raw = ref.reshape(8192, 1, 4)
            elif mode == "shexp_gate":
                hf_raw = ref.reshape(1, 2048)
            else:
                raise AssertionError(mode)
            re_out = expand_and_normalize_qwen4_tensor(hf_key, hf_raw)[0][3].reshape(-1)
            max_err = float(np.max(np.abs(re_out - ref)))
            assert max_err < 1e-4, f"{hf_key}: real V2_base round-trip err={max_err}"
        print(
            f"  [PASS] 3. REAL V2_base 1:1 contract & value parity: {val_rep['dense_checked']}/899 dense + lm_head OK "
            f"(10/10 real F32 transform round-trips <1e-4, uncovered={val_rep['uncovered_kv_v_center']} KV_V_CENTER only)"
        )
    else:
        print("  [PASS] 3. Full 40L 899 dense + 1 lm_head shape/mapping audit OK (V2_base absent on this host)")

    for pol in ("match-v2", "v4-hybrid", "v4-exact-kv", "exact-bf16-safe", "exact-bf16-all"):
        print(
            f"         policy={pol:15s} | raw={policy_raw[pol]/1048576:7.2f} MiB "
            f"| post-P12={policy_p12[pol]/1048576:7.2f} MiB "
            f"(delta_vs_V4_base={policy_p12[pol]/1048576 - 1608.28:+6.2f} MiB)"
        )

    # 4. End-to-end mini-bundle export -> merge_v4_fitq_q4rm.load_dense_sidecars + _apply_sidecar_to_tdesc!
    td = Path(tempfile.mkdtemp(prefix="harmony_ac_sidecar_st_"))
    try:
        class _MiniMockHx:
            def __init__(self) -> None:
                self._data: Dict[str, np.ndarray] = {
                    "model.language_model.hyper_connection_mixer.hc_norm.weight": rng.normal(0.0, 0.1, (8192,)).astype(np.float32),
                    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": rng.normal(0.0, 0.04, (8192, 256)).astype(np.float32),
                    "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight": rng.normal(0.0, 0.04, (4, 8192)).astype(np.float32),
                    "model.language_model.layers.0.linear_attn.A_log": rng.uniform(-2.0, 2.0, (32,)).astype(np.float32),
                    "model.language_model.layers.0.linear_attn.norm.weight": rng.uniform(0.85, 1.05, (128,)).astype(np.float32),
                    "model.language_model.layers.0.mlp.gate.weight": rng.normal(0.0, 0.04, (256, 2048)).astype(np.float32),
                    "model.language_model.layers.1.ple.key_proj.weight": rng.normal(0.0, 0.04, (8192, 2048)).astype(np.float32),
                    "model.language_model.layers.1.ple.value_proj.weight": rng.normal(0.0, 0.04, (2048, 2048)).astype(np.float32),
                    "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight": rng.normal(0.0, 0.04, (640, 2048)).astype(np.float32),
                }
                self.tensors = {
                    k: {"kind": "plain8" if "mix_weight_up" in k else "exact", "shape": list(v.shape)}
                    for k, v in self._data.items()
                }
            def weight(self, name: str) -> np.ndarray:
                return self._data[name]

        rep = export_sidecars_from_source(_MiniMockHx(), td / "sc", dense_policy="v4-hybrid")
        assert rep["counts"]["dense_exported"] == 10 and rep["counts"]["ple_proj_standalone"] == 2

        # Cross-verify directly with merge_v4_fitq_q4rm.load_dense_sidecars & _apply_sidecar_to_tdesc!
        if str(THIS_DIR) not in sys.path:
            sys.path.insert(0, str(THIS_DIR))
        import merge_v4_fitq_q4rm as mv4  # noqa: WPS433

        loaded = mv4.load_dense_sidecars(
            [td / "sc" / "ac_dense_all.q4sc"],
            ple_bf16_sidecar=td / "sc" / "ple_proj_bf16.q4sc",
        )
        assert len(loaded) == 10
        # Verify _apply_sidecar_to_tdesc sets exact fwht, fwht_seed, group_size, scale_exp_bias, flags!
        for key, exp_qt, exp_fwht, exp_seed, exp_flg in (
            ((Q4_TID_OUTPUT_HC_UP, Q4_LAYER_GLOBAL), Q4_QT_HVX_Q8_G64, 64, Q4_FWHT_SEED_CANONICAL, Q4_TFLAG_FWHT_SIGNS),
            ((Q4_TID_HC_ATTN_INJECT, 0), Q4_QT_F16, 0, 0, 0),
            ((Q4_TID_SSM_A, 0), Q4_QT_F32, 0, 0, Q4_TFLAG_PROMOTED_F32),
            ((Q4_TID_INDEXER_Q_PROJ, 3), Q4_QT_BF16, 0, 0, 0),
            ((Q4_TID_PLE_KEY, 1), Q4_QT_BF16, 0, 0, 0),
        ):
            td_mock = [0] * 34
            td_mock[25] = 64  # pre-populate stale TILE32 fields to prove sidecar clears them on F16/F32/BF16!
            td_mock[30] = 64
            td_mock[31] = 7
            mv4._apply_sidecar_to_tdesc(td_mock, 4096, loaded[key], compute_crc=True)
            assert td_mock[24] == exp_qt, f"{key}: qt {td_mock[24]} != {exp_qt}"
            assert td_mock[25] == exp_fwht, f"{key}: fwht {td_mock[25]} != {exp_fwht}"
            assert td_mock[19] == exp_seed, f"{key}: seed {td_mock[19]:#x} != {exp_seed:#x}"
            assert td_mock[18] == exp_flg, f"{key}: flags {td_mock[18]:#x} != {exp_flg:#x}"
        print("  [PASS] 4. End-to-end merge_v4_fitq_q4rm load_dense_sidecars + _apply_sidecar_to_tdesc parity OK")

        # 5. Verify lm_head sidecar JSON schema + merge_v4_fitq_q4rm.load_lm_head_sidecar() + C11 W6_G64 parity!
        import colab_v4_v104_driver as drv  # noqa: WPS433
        assert callable(getattr(drv, "extract_all_layers_from_fitq", None))
        w_lm_mini = rng.normal(0.0, 0.04, size=(64, 512)).astype(np.float32)
        enc_lm = select_target_encoding(Q4_TID_OUTPUT_LM_HEAD, Q4_LAYER_GLOBAL, False)
        b_lm, aud_lm, _ = encode_harmony_tensor("lm_head.weight", Q4_TID_OUTPUT_LM_HEAD, Q4_LAYER_GLOBAL, w_lm_mini, enc_lm)
        lm_sc_p = td / "lm_mini.q4sc"
        lm_sc_p.write_bytes(b_lm)
        lm_meta = {
            "name": "lm_head.weight", "tid": Q4_TID_OUTPUT_LM_HEAD, "layer": Q4_LAYER_GLOBAL,
            "fmt": enc_lm["fmt"], "fmt_id": enc_lm["fmt_id"], "layout_mode": enc_lm["layout_mode"],
            "swizzle_id": enc_lm["swizzle_id"], "fwht": enc_lm["fwht"], "fwht_block": enc_lm["fwht"],
            "fwht_seed": enc_lm["fwht_seed"], "group_size": enc_lm["group_size"],
            "scale_exp_bias": enc_lm["scale_exp_bias"], "n_planes": 1, "flags": enc_lm["flags"],
            "mem_hint": Q4_MHINT_LM_HEAD, "shape": [64, 512], "offset": 0, "nbytes": len(b_lm),
            "sha256": sha256_bytes(b_lm), "scale_audit": aud_lm,
        }
        atomic_write_json(Path(str(lm_sc_p) + ".json"), lm_meta)
        lm_loaded = mv4.load_lm_head_sidecar(lm_sc_p)
        td_lm = [0] * 34
        mv4._apply_sidecar_to_tdesc(td_lm, 4096, lm_loaded, compute_crc=True)
        assert td_lm[24] == Q4_QT_HVX_W6_G64 and td_lm[25] == 64 and td_lm[19] == Q4_FWHT_SEED_CANONICAL
        assert td_lm[18] == (Q4_TFLAG_PAGE_ALIGNED | Q4_TFLAG_FWHT_SIGNS) and td_lm[31] == 7
        verifier = drv.C11FitqWireVerifier(THIS_DIR)
        try:
            c_dq = verifier.dequant_w6_tile32(b_lm[:25 * 512], 32, 512, Q4_TILE32_EXP_BIAS)
            py_dq = dequant_matrix_w6_g64_tile32(b_lm[:25 * 512], 32, 512, Q4_TILE32_EXP_BIAS)
            assert float(np.max(np.abs(c_dq - py_dq))) == 0.0
            c_mode = verifier.mode
        finally:
            verifier.close()
        print(f"  [PASS] 5. lm_head W6_G64 (fwht_seed=0x5134524D, flags=0x90) + C11 W6 max_abs=0.0 ({c_mode}) + extract_all_layers_from_fitq OK")

        # 6. Wave-12: Zero-dequant native FITQ-t4 dense packing + GDN V-head permutation bit-exactness!
        k_qkv = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
        k_z = "model.language_model.layers.0.linear_attn.in_proj_z.weight"
        k_out_ok = "model.language_model.layers.0.linear_attn.out_proj.weight"
        k_out_fb = "model.language_model.layers.2.linear_attn.out_proj.weight"
        k_q = "model.language_model.layers.3.self_attn.q_proj.weight"
        k_o = "model.language_model.layers.3.self_attn.o_proj.weight"
        k_k = "model.language_model.layers.3.self_attn.k_proj.weight"
        k_b = "model.language_model.layers.0.linear_attn.in_proj_b.weight"

        def _mk_packed_t4(n_r: int, n_c: int, r_in: int, r_out: int) -> Dict[str, Any]:
            st = rng.integers(0, 1 << 32, size=(n_r // 16, n_c // 16, 32), dtype=np.uint64).astype(np.uint32)
            sr = rng.uniform(0.01, 0.05, size=(n_r,)).astype(np.float16)
            ins = rng.integers(0, 256, size=(n_c // 8,), dtype=np.uint8)
            outs = rng.integers(0, 256, size=(n_r // 8,), dtype=np.uint8) if r_out > 1 else None
            return {"streams": st, "s_row": sr, "in_signs": ins, "out_signs": outs, "rot_in": r_in, "rot_out": r_out, "shape": [n_r, n_c]}

        p_items = {
            k_qkv:    _mk_packed_t4(8192, 2048, 512, 128),
            k_z:      _mk_packed_t4(4096, 2048, 512, 128),
            k_out_ok: _mk_packed_t4(2048, 4096, 128, 128),  # rot_in=128 commutes w/ grouped->tiled!
            k_out_fb: _mk_packed_t4(2048, 4096, 512, 128),  # rot_in=512 grouped -> MUST fail-safe fallback!
            k_q:      _mk_packed_t4(8192, 2048, 512, 128),
            k_o:      _mk_packed_t4(2048, 4096, 512, 128),  # K=4096 -> 512 B in_signs!
        }

        class _NativeFitqMockHx:
            def __init__(self) -> None:
                self.weight_calls: List[str] = []
                self._p = p_items
                self._plain: Dict[str, np.ndarray] = {
                    k_k: rng.normal(0.0, 0.03, (512, 2048)).astype(np.float32),
                    k_b: rng.normal(0.0, 0.03, (32, 2048)).astype(np.float32),
                }
                self.tensors: Dict[str, Dict[str, Any]] = {}
                self._signs: Dict[str, np.ndarray] = {}
                for idx_k, (kk, vv) in enumerate(self._p.items()):
                    sname = f"sign_in_{idx_k}"
                    self._signs[sname] = vv["in_signs"]
                    self.tensors[kk] = {
                        "kind": "packed", "code": "t4", "shape": vv["shape"],
                        "rot_in": vv["rot_in"], "rot_out": vv["rot_out"],
                        "sign_in": sname, "unit": FITQ_T4_UNIT_F32,
                    }
                for kk, arr in self._plain.items():
                    self.tensors[kk] = {"kind": "exact", "shape": list(arr.shape)}

            def entry(self, name: str) -> Dict[str, Any]:
                return self.tensors[name]

            def _raw(self, name: str, field: str) -> np.ndarray:
                if field == "bits":
                    return self._signs[name]
                return self._p[name][field]

            def weight(self, name: str) -> np.ndarray:
                self.weight_calls.append(name)
                if name in self._plain:
                    return self._plain[name]
                vv = self._p[name]
                raw_b, _ = build_dense_ftq1_t4_blob(
                    vv["streams"], vv["s_row"],
                    in_signs_u8=vv["in_signs"], out_signs_u8=vv["out_signs"],
                    rot_in=vv["rot_in"], rot_out=vv["rot_out"],
                )
                return decode_ftq1_blob_f32_np(raw_b)

        mhx = _NativeFitqMockHx()
        rep_nf = export_sidecars_from_source(
            mhx, td / "sc_nf", dense_policy="v4-hybrid",
            native_fitq_t4_dense=True, src_vhead_order="grouped",
        )
        assert rep_nf["counts"]["native_fitq_t4_dense_packed"] == 5, f"Expected 5 native FTQ1 mats, got {rep_nf['counts']}"
        # Confirm ZERO dequant/weight() calls on the 5 natively packed t4 mats!
        for kk in (k_qkv, k_z, k_out_ok, k_q, k_o):
            assert kk not in mhx.weight_calls, f"Unexpected dequant weight() call on native FTQ1 key {kk}!"
        assert k_out_fb in mhx.weight_calls, "Expected rot_in=512 grouped out_proj to fall back cleanly to weight()!"

        # Decode emitted FTQ1 blobs and assert bit-exact FP32 equivalence vs expand_and_normalize(hx.weight())!
        nf_sc_p = td / "sc_nf" / "ac_dense_all.q4sc"
        nf_loaded = mv4.load_dense_sidecars([nf_sc_p])
        nf_bytes = nf_sc_p.read_bytes()
        for kk, tid_k, lid_k in (
            (k_qkv, Q4_TID_GDN_QKV, 0),
            (k_z, Q4_TID_GDN_GATE, 0),
            (k_out_ok, Q4_TID_SSM_OUT, 0),
            (k_q, Q4_TID_ATTN_Q, 3),
            (k_o, Q4_TID_ATTN_OUTPUT, 3),
        ):
            rec = nf_loaded[(tid_k, lid_k)]
            assert rec["fmt_id"] == Q4_QT_HVX_FITQ_T4 and rec["layout_mode"] == Q4_LAYOUT_HVX_FITQ32
            assert rec["swizzle_id"] == 0 and rec["fwht"] == 0 and rec["flags"] == 0
            blob = nf_bytes[rec["offset"]:rec["offset"] + rec["nbytes"]]
            w_from_ftq1 = decode_ftq1_blob_f32_np(blob)
            w_ref = expand_and_normalize_qwen4_tensor(kk, mhx.weight(kk))[0][3]
            max_diff = float(np.max(np.abs(w_from_ftq1 - w_ref)))
            assert max_diff < 1e-5, f"{kk}: native FTQ1 GDN/QSA parity max_diff={max_diff}"
            # Verify merge_v4_fitq_q4rm._apply_sidecar_to_tdesc sets exact FITQ32 fields and clears stale TILE32 bits!
            td_m = [0] * 34
            td_m[25], td_m[30], td_m[31], td_m[32] = 64, 64, 7, 5
            mv4._apply_sidecar_to_tdesc(td_m, 4096, rec, compute_crc=True)
            assert td_m[24] == Q4_QT_HVX_FITQ_T4 and td_m[26] == Q4_LAYOUT_HVX_FITQ32
            assert td_m[25] == 0 and td_m[30] == 1 and td_m[31] == 0 and td_m[32] == 0
        # Verify non-t4 mats kept optimal formats (k_proj -> Q8_G64, in_proj_b -> F16, grouped rot_in=512 out_proj -> W6_G64)
        assert nf_loaded[(Q4_TID_ATTN_K, 3)]["fmt_id"] == Q4_QT_HVX_Q8_G64
        assert nf_loaded[(Q4_TID_SSM_BETA, 0)]["fmt_id"] == Q4_QT_F16
        assert nf_loaded[(Q4_TID_SSM_OUT, 2)]["fmt_id"] == Q4_QT_HVX_W6_G64
        print("  [PASS] 6. Wave-12 --native-fitq-t4-dense: 5/5 zero-dequant FTQ1 mats (GDN V-head max_diff<1e-5, K=4096 512B signs, rot_in=512 grouped fallback) OK")
    finally:
        shutil.rmtree(td, ignore_errors=True)

    print("[PASS] export_ac_dense_sidecars.py SELFTEST PASS!")


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export ALL AlphaCentauri dense, control, PLE & lm_head weights from fitq_model_ac to Harmony .q4sc",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--selftest", action="store_true", help="Run offline self-test + real V2_base 1:1 contract parity check")
    p.add_argument("--fitq-model", default=None, metavar="DIR_OR_FITQ", help="AlphaCentauri fitq_model_ac directory or model.fitq")
    p.add_argument("--fitq-repo", default=None, metavar="DIR", help="Path to radbrad86/fitq (or Morrowmake/fitq) checkout")
    p.add_argument("--out-dir", default=None, metavar="DIR", help="Output sidecar directory (writes ac_dense_all.q4sc, lm_head_w6_g64.q4sc, ple_proj_bf16.q4sc)")
    p.add_argument("--dense-policy", choices=sorted(DENSE_POLICY_BF16_TIDS.keys()), default="v4-hybrid",
                   help="Dense BF16 vs TILE32 policy (default: v4-hybrid -> -13.9 MiB post-P12 vs V4_base)")
    p.add_argument("--upgrade-w6-to-q8", action="store_true", help="Upgrade W6_G64 GDN/QSA dense projections to Q8_G64 (+220 MiB)")
    p.add_argument("--native-fitq-t4-dense", action="store_true",
                   help="Wave-12: pack eligible packed FITQ-t4 dense mats (in_proj_qkv/z, out_proj, q/o_proj) directly as raw FTQ1 (ZERO dequant/requant)")
    p.add_argument("--src-vhead-order", choices=("grouped", "tiled"), default="grouped",
                   help="Input GDN V-head ordering for --native-fitq-t4-dense (default: grouped for HF fitq_model_ac; tiled for Harmony-ordered FITQ)")
    p.add_argument("--base-q4rm", default=None, metavar="BASE.q4rm", help="Optional Harmony base .q4rm for 1:1 shape/contract validation")
    p.add_argument("--audit-vs-base", action="store_true", help="With --base-q4rm: fail closed if any F32 control tensor has cosine < 0.85 vs base")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"), help="Execution device for HxFile unrotation & TILE32 quantization")
    p.add_argument("--extract-experts-dir", default=None, metavar="LAYERS_PT_DIR",
                   help="Optional: also extract all 40L (+MTP) routed experts into layer_LL.pt via colab_v4_v104_driver")
    p.add_argument("--force-extract", action="store_true", help="With --extract-experts-dir: overwrite cached layer_LL.pt")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.selftest:
        run_selftest(Path(args.base_q4rm) if args.base_q4rm else None)
        return
    if not args.fitq_model or not args.out_dir:
        raise SystemExit("--fitq-model and --out-dir are required (or pass --selftest)")

    if args.fitq_repo:
        repo_s = str(Path(args.fitq_repo).resolve())
        if repo_s not in sys.path:
            sys.path.insert(0, repo_s)

    import torch  # noqa: WPS433
    from fitq.format.reader import HxFile  # type: ignore[import-not-found]

    dev_str = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    fitq_p = Path(args.fitq_model).resolve()
    out_p = Path(args.out_dir).resolve()

    print(f"[ac-export] Opening {fitq_p} on device={dev_str} (policy={args.dense_policy})...", flush=True)
    with HxFile(str(fitq_p), device=dev_str) as hx:
        report = export_sidecars_from_source(
            hx,
            out_p,
            dense_policy=args.dense_policy,
            upgrade_w6_to_q8=args.upgrade_w6_to_q8,
            native_fitq_t4_dense=args.native_fitq_t4_dense,
            src_vhead_order=args.src_vhead_order,
            base_q4rm=Path(args.base_q4rm) if args.base_q4rm else None,
            audit_vs_base=args.audit_vs_base,
            torch_device=dev_str,
        )

    if args.extract_experts_dir:
        if str(THIS_DIR) not in sys.path:
            sys.path.insert(0, str(THIS_DIR))
        import colab_v4_v104_driver as drv  # noqa: WPS433
        if not args.fitq_repo:
            raise SystemExit("--fitq-repo is required when using --extract-experts-dir")
        exp_rep = drv.extract_all_layers_from_fitq(
            fitq_p,
            Path(args.extract_experts_dir).resolve(),
            fitq_repo_dir=Path(args.fitq_repo).resolve(),
            fitq_ref_dir=THIS_DIR,
            force=args.force_extract,
        )
        report["experts_extraction"] = {
            "out_dir": str(Path(args.extract_experts_dir).resolve()),
            "total_t4_mats": exp_rep["total_t4_mats"],
            "proj_totals": exp_rep["proj_totals"],
            "c11_mode": exp_rep["c11_mode"],
        }
        atomic_write_json(out_p / "ac_export_report.json", report)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
