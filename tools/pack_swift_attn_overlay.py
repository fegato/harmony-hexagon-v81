#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
#
# Upstream attributions:
#   - Swift-Qwen4-35B-A3B (`ukisai/Swift-Qwen4-35B-A3B`, Apache-2.0):
#     attention-only fine-tuned weights (130 dense GDN/QSA attention matrices).
#   - q4x (`lxe/q4x`, MIT): Qwen4 GDN/QSA tensor mapping & attention overlay inspiration.
#   - Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`, Apache-2.0): base model architecture.
"""
tools/pack_swift_attn_overlay.py
================================

Extract the exact **130 dense attention projection matrices** from a
`ukisai/Swift-Qwen4-35B-A3B` checkpoint — either `Q8_0` (multi-shard) GGUF
(`ukisai/Swift-Qwen4-35B-A3B-GGUF`) or Hugging Face safetensors — and pack them
into a verified Harmony Hexagon v81 `.q4sc` + `.q4sc.json` + `.q4sc.ok` dense
overlay sidecar ready for:

  python hw_quant/v4/merge_v4_fitq_q4rm.py \
      --base <trunk.q4rm> --v4-dir <fitq_dir> \
      --dense-sidecar <swift_attn_overlay.q4sc> \
      --out <merged.q4rm>

Exact 130 Attention Projection Matrices (layers 0..39; MTP layer 40 untouched):
  - 30 GDN layers (`l in 0..39, l % 4 != 3`, 90 tensors):
      * `linear_attn.in_proj_qkv.weight` -> `TID_GDN_QKV=27`    `[8192, 2048]`
      * `linear_attn.in_proj_z.weight`   -> `TID_GDN_GATE=28`   `[4096, 2048]`
      * `linear_attn.out_proj.weight`    -> `TID_SSM_OUT=26`    `[2048, 4096]`
  - 10 QSA layers (`l in 0..39, l % 4 == 3`, 40 tensors):
      * `self_attn.q_proj.weight`        -> `TID_ATTN_Q=40`     `[8192, 2048]`
      * `self_attn.k_proj.weight`        -> `TID_ATTN_K=41`     `[512, 2048]`
      * `self_attn.v_proj.weight`        -> `TID_ATTN_V=42`     `[512, 2048]`
      * `self_attn.o_proj.weight`        -> `TID_ATTN_OUTPUT=45` `[2048, 4096]`

Harmony v1.0 / Hexagon v81 Contract (1:1 with `export_ac_dense_sidecars.py`):
  - GDN V-head ordering:
      * HF safetensors use grouped `[16, 2, 128]` order and MUST be converted to
        Harmony tiled `[2, 16, 128]` order (`gdn_vhead_grouped_to_tiled_*`).
      * GGUF (`llama.cpp`) ALREADY stores GDN V-heads in tiled `[2, 16, 128]`
        order — do NOT double-reorder GGUF (`--vhead-order auto` handles both).
  - Quantization (`--fmt q8` default):
      * `Q4_QT_HVX_Q8_G64` (`fmt_id=40`), `Q4_LAYOUT_HVX_TILE32` (`layout=5`,
        `swizzle=5`), unsigned `FWHT-64` (`fwht=64`, `flags=0`, `fwht_seed=0`),
        `group_size=64`, `scale_exp_bias=+7` (128x), strict zero-subnormal FTZ
        flush (`nan=0, inf=0, subnormal=0`), `128B`-aligned offsets.
      * Optional `--fmt match-v2` applies the V2/V4 per-layer `Q8_G64`/`W6_G64`
        budget split (saving ~250 MiB dense RAM).
  - Rule #1 Real-Data Verification (`--verify-diff-against <base>`):
      * Compares all 130 extracted matrices against a baseline `.q4rm`, `.gguf`
        (file/dir), or HF safetensors directory, auditing cosine similarity,
        relative L2 delta, max abs diff, and **fail-closed GDN V-head orientation**
        (comparing both current and swapped V-head orderings).

Examples:
  # 1. Self-test (synthetic GGUF Q8_0 + GDN tiling parity + .q4sc round-trip)
  python tools/pack_swift_attn_overlay.py --selftest

  # 2. Pack 130-tensor Q8_G64 sidecar from Swift Q8_0 GGUF & audit against base trunk
  python tools/pack_swift_attn_overlay.py \
      --input /path/to/Swift-Qwen4-35B-A3B-GGUF \
      --out swift_attn_overlay.q4sc \
      --verify-diff-against /path/to/Qwen4-35B-A3B-Harmony-V4_fitq_10g_base.q4rm \
      --diff-report swift_attn_diff_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# =============================================================================
# 0. Exact Harmony v1.0 / Hexagon v81 Constants (1:1 with `include/q4_format.h`)
# =============================================================================

Q4_MAGIC_RM = 0x4D523451          # "Q4RM"
Q4_FORMAT_VERSION = 0x00010000
Q4_ALIGN_VEC = 128

Q4_QT_F32 = 0
Q4_QT_F16 = 1
Q4_QT_BF16 = 2
Q4_QT_HVX_Q8_G64 = 40
Q4_QT_HVX_W6_G64 = 41
Q4_QT_HVX_P12_BF16 = 70

Q4_LAYOUT_ROW_MAJOR = 0
Q4_LAYOUT_HVX_TILE32 = 5
Q4_SWZ_NONE = 0
Q4_SWZ_HVX_TILE32 = 5
Q4_MHINT_DENSE = 0

Q4_TFLAG_FWHT_SIGNS = 1 << 7
Q4_FWHT_SIGN_LO = 0xA9F526CB8D1E4739

# Exact 7 Attention Projection TIDs (none are in SIGNED_FWHT_TIDS -> flags=0, fwht_seed=0)
Q4_TID_SSM_OUT = 26
Q4_TID_GDN_QKV = 27
Q4_TID_GDN_GATE = 28
Q4_TID_ATTN_Q = 40
Q4_TID_ATTN_K = 41
Q4_TID_ATTN_V = 42
Q4_TID_ATTN_OUTPUT = 45

Q4_TILE32_EXP_BIAS = 7
Q4_TILE32_SHIFT = float(1 << Q4_TILE32_EXP_BIAS)  # 128.0
FP16_MIN_NORMAL = 6.103515625e-5                  # 2^-14
FP16_MAX_NORMAL = 65504.0

NUM_TRUNK_LAYERS = 40
QSA_LAYERS = frozenset(range(3, NUM_TRUNK_LAYERS, 4))  # {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
GDN_LAYERS = frozenset(l for l in range(NUM_TRUNK_LAYERS) if l not in QSA_LAYERS)

# Canonical V2_base / V4 per-layer Q8 vs W6 split (for optional `--fmt match-v2`)
V2_HI_LAYERS_Q8 = frozenset((0, 1, 38, 39))
V2_SSM_OUT_W6_LAYERS = frozenset((2, 4, 5, 6, 8, 9, 10, 14, 16, 18, 20))

_TDESC_FMT = "<QQ4I6I6I4I4H4BIbB14s"
assert struct.calcsize(_TDESC_FMT) == 128

# GGUF constants
GGUF_MAGIC = b"GGUF"
GGUF_TYPE_F32 = 0
GGUF_TYPE_F16 = 1
GGUF_TYPE_Q8_0 = 8
GGUF_TYPE_BF16 = 30
_GGUF_SCALAR_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}

# Canonical attention tensor specs per layer type: (tid, short_tag, hf_subkey, expected_shape)
GDN_ATTN_SPECS: Tuple[Tuple[int, str, str, Tuple[int, int]], ...] = (
    (Q4_TID_GDN_QKV,  "GDN_QKV",  "linear_attn.in_proj_qkv.weight", (8192, 2048)),
    (Q4_TID_GDN_GATE, "GDN_GATE", "linear_attn.in_proj_z.weight",   (4096, 2048)),
    (Q4_TID_SSM_OUT,  "SSM_OUT",  "linear_attn.out_proj.weight",    (2048, 4096)),
)
QSA_ATTN_SPECS: Tuple[Tuple[int, str, str, Tuple[int, int]], ...] = (
    (Q4_TID_ATTN_Q,      "ATTN_Q",      "self_attn.q_proj.weight", (8192, 2048)),
    (Q4_TID_ATTN_K,      "ATTN_K",      "self_attn.k_proj.weight", (512, 2048)),
    (Q4_TID_ATTN_V,      "ATTN_V",      "self_attn.v_proj.weight", (512, 2048)),
    (Q4_TID_ATTN_OUTPUT, "ATTN_OUTPUT", "self_attn.o_proj.weight", (2048, 4096)),
)
ATTN_TID_TO_TAG: Dict[int, str] = {
    tid: tag for tid, tag, _, _ in (GDN_ATTN_SPECS + QSA_ATTN_SPECS)
}


# =============================================================================
# 1. Exact Math, GDN V-Head Reordering & TILE32 Packing Primitives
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
    """Apply orthonormal Sylvester H_64 / 8 (optionally preceded by Rademacher signs) along last dim."""
    orig = w_f32.shape
    k = orig[-1]
    if k % 64 != 0:
        raise ValueError(f"FWHT-64 requires K % 64 == 0, got K={k}")
    x = np.asarray(w_f32, dtype=np.float32).reshape(-1, k // 64, 64)
    if apply_sign:
        x = x * _S64_NP
    return (x @ _H64_NP).reshape(orig)


def invert_fwht64_np(w_rot: np.ndarray, *, apply_sign: bool = False) -> np.ndarray:
    """Exact inverse of `apply_fwht64_np`: H_64/8 is symmetric orthonormal, then undo signs."""
    orig = w_rot.shape
    k = orig[-1]
    x = np.asarray(w_rot, dtype=np.float32).reshape(-1, k // 64, 64)
    y = x @ _H64_NP
    if apply_sign:
        y = y * _S64_NP
    return y.reshape(orig)


def gdn_vhead_grouped_to_tiled_axis0_np(arr: np.ndarray, head_dim: int = 128) -> np.ndarray:
    """Reorder axis-0 from HF grouped `[16, 2, head_dim, ...]` -> Harmony tiled `[2, 16, head_dim, ...]`."""
    rest = arr.shape[1:]
    if arr.shape[0] != 32 * head_dim:
        raise ValueError(f"Expected dim0={32 * head_dim}, got {arr.shape}")
    return np.ascontiguousarray(
        np.swapaxes(arr.reshape(16, 2, head_dim, *rest), 0, 1).reshape(32 * head_dim, *rest)
    )


def gdn_vhead_tiled_to_grouped_axis0_np(arr: np.ndarray, head_dim: int = 128) -> np.ndarray:
    """Inverse of `gdn_vhead_grouped_to_tiled_axis0_np`: `[2, 16, head_dim, ...]` -> `[16, 2, head_dim, ...]`."""
    rest = arr.shape[1:]
    if arr.shape[0] != 32 * head_dim:
        raise ValueError(f"Expected dim0={32 * head_dim}, got {arr.shape}")
    return np.ascontiguousarray(
        np.swapaxes(arr.reshape(2, 16, head_dim, *rest), 0, 1).reshape(32 * head_dim, *rest)
    )


def gdn_vhead_grouped_to_tiled_cols_np(arr: np.ndarray, head_dim: int = 128) -> np.ndarray:
    """Reorder axis-1 (4096 input cols) from HF grouped `[N, 16, 2, 128]` -> Harmony tiled `[N, 2, 16, 128]`."""
    if arr.ndim != 2 or arr.shape[1] != 32 * head_dim:
        raise ValueError(f"Expected shape [N, {32 * head_dim}], got {arr.shape}")
    return np.ascontiguousarray(
        arr.reshape(arr.shape[0], 16, 2, head_dim).transpose(0, 2, 1, 3).reshape(arr.shape[0], 32 * head_dim)
    )


def gdn_vhead_tiled_to_grouped_cols_np(arr: np.ndarray, head_dim: int = 128) -> np.ndarray:
    """Inverse of `gdn_vhead_grouped_to_tiled_cols_np`: `[N, 2, 16, 128]` -> `[N, 16, 2, 128]`."""
    if arr.ndim != 2 or arr.shape[1] != 32 * head_dim:
        raise ValueError(f"Expected shape [N, {32 * head_dim}], got {arr.shape}")
    return np.ascontiguousarray(
        arr.reshape(arr.shape[0], 2, 16, head_dim).transpose(0, 2, 1, 3).reshape(arr.shape[0], 32 * head_dim)
    )


def normalize_gdn_vhead_to_harmony_tiled(tid: int, w_f32: np.ndarray, src_vhead_order: str) -> np.ndarray:
    """Convert GDN attention projection weight to Harmony tiled `[2, 16, 128]` V-head order."""
    if src_vhead_order == "tiled":
        return np.ascontiguousarray(w_f32, dtype=np.float32)
    if src_vhead_order != "grouped":
        raise ValueError(f"Unsupported src_vhead_order={src_vhead_order!r}")
    if tid == Q4_TID_GDN_QKV:
        out = np.ascontiguousarray(w_f32, dtype=np.float32).copy()
        out[4096:] = gdn_vhead_grouped_to_tiled_axis0_np(out[4096:], 128)
        return out
    if tid == Q4_TID_GDN_GATE:
        return gdn_vhead_grouped_to_tiled_axis0_np(np.ascontiguousarray(w_f32, dtype=np.float32), 128)
    if tid == Q4_TID_SSM_OUT:
        return gdn_vhead_grouped_to_tiled_cols_np(np.ascontiguousarray(w_f32, dtype=np.float32), 128)
    return np.ascontiguousarray(w_f32, dtype=np.float32)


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
    if n_rows % 32 != 0 or n_cols % 256 != 0:
        raise ValueError(f"Q8_G64 TILE32 requires N%32==0, K%256==0 (got {n_rows}x{n_cols})")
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
    if n_rows % 32 != 0 or n_cols % 512 != 0:
        raise ValueError(f"W6_G64 TILE32 requires N%32==0, K%512==0 (got {n_rows}x{n_cols})")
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
    """Quantize `[N, K]` FP32 -> FWHT-64 `Q8_G64 TILE32` (`scale_exp_bias=+7`, zero subnormals)."""
    n_rows, n_cols = w_f32.shape
    if n_rows % 32 != 0 or n_cols % 256 != 0:
        raise ValueError(f"{label}: shape {w_f32.shape} incompatible with Q8_G64 TILE32")
    if not np.all(np.isfinite(w_f32)):
        raise ValueError(f"{label}: non-finite weights detected before Q8_G64 packing")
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
    torch_device: Optional[str] = None,
) -> Tuple[bytes, Dict[str, Any], float]:
    """Quantize `[N, K]` FP32 -> FWHT-64 `W6_G64 TILE32` (`scale_exp_bias=+7`, 3-alpha search, zero subnormals)."""
    n_rows, n_cols = w_f32.shape
    if n_rows % 32 != 0 or n_cols % 512 != 0:
        raise ValueError(f"{label}: shape {w_f32.shape} incompatible with W6_G64 TILE32")
    if not np.all(np.isfinite(w_f32)):
        raise ValueError(f"{label}: non-finite weights detected before W6_G64 packing")
    ng = n_cols // 64
    shift = np.float32(Q4_TILE32_SHIFT)
    inv_sh = np.float32(1.0 / Q4_TILE32_SHIFT)
    bias = np.float32(63.0)
    alphas = (1.00, 0.97, 0.94)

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
        min_norm = torch.tensor(FP16_MIN_NORMAL, dtype=torch.float16, device=dev)
        best_err = torch.full((n_rows, ng), float("inf"), dtype=torch.float32, device=dev)
        best_q = torch.zeros((n_rows, ng, 64), dtype=torch.uint8, device=dev)
        best_sh = torch.zeros((n_rows, ng), dtype=torch.float16, device=dev)
        for alpha in alphas:
            s_raw = (amax * alpha / 63.0) * float(Q4_TILE32_SHIFT)
            if float(s_raw.max().item()) >= FP16_MAX_NORMAL:
                raise OverflowError(f"{label}: W6_G64 scale overflow ({float(s_raw.max().item()):.1f})")
            sh = s_raw.to(torch.float16)
            tiny_nz = (amax > 0.0) & (sh.float() < FP16_MIN_NORMAL)
            if bool(tiny_nz.any().item()):
                sh = torch.where(tiny_nz, min_norm, sh)
            s = sh.float() * float(inv_sh)
            nz = s > 0.0
            s_safe = torch.where(nz, s, torch.ones_like(s)).unsqueeze(2)
            q_f = torch.where(
                nz.unsqueeze(2),
                torch.clamp(torch.round((w_rot / s_safe + 63.0) * 0.5), 0.0, 63.0),
                torch.full_like(w_rot, 31.0),
            )
            dq = (2.0 * q_f - 63.0) * s.unsqueeze(2)
            err = (w_rot - dq).square().sum(dim=2)
            imp = err < best_err
            best_err = torch.where(imp, err, best_err)
            best_q = torch.where(imp.unsqueeze(2), q_f.to(torch.uint8), best_q)
            best_sh = torch.where(imp, sh, best_sh)
        sig_e = float(w_rot.square().sum().item())
        err_e = float(best_err.sum().item())
        q_u8 = best_q.reshape(n_rows, n_cols).cpu().numpy()
        sh_u16 = best_sh.view(torch.uint16).reshape(n_rows, ng).cpu().numpy()
    else:
        w_rot = apply_fwht64_np(w_f32, apply_sign=apply_sign).reshape(n_rows, ng, 64)
        amax = np.max(np.abs(w_rot), axis=2)
        best_err = np.full((n_rows, ng), np.inf, dtype=np.float32)
        best_q = np.zeros((n_rows, ng, 64), dtype=np.uint8)
        best_sh = np.zeros((n_rows, ng), dtype="<f2")
        for alpha in alphas:
            s_raw = (amax * np.float32(alpha) / bias) * shift
            if float(np.max(s_raw)) >= FP16_MAX_NORMAL:
                raise OverflowError(f"{label}: W6_G64 scale overflow ({float(np.max(s_raw)):.1f})")
            sh = s_raw.astype("<f2")
            tiny_nz = (amax > 0.0) & (sh.astype(np.float32) < FP16_MIN_NORMAL)
            if np.any(tiny_nz):
                sh = np.where(tiny_nz, np.float16(FP16_MIN_NORMAL), sh)
            s = sh.astype(np.float32) * inv_sh
            nz = s > 0.0
            s_safe = np.where(nz, s, np.float32(1.0))[:, :, None]
            q_f = np.where(
                nz[:, :, None],
                np.clip(np.rint((w_rot / s_safe + bias) * np.float32(0.5)), 0.0, 63.0),
                np.float32(31.0),
            )
            dq = (np.float32(2.0) * q_f - bias) * s[:, :, None]
            err = np.sum((w_rot - dq) ** 2, axis=2)
            imp = err < best_err
            best_err = np.where(imp, err, best_err)
            best_q = np.where(imp[:, :, None], q_f.astype(np.uint8), best_q)
            best_sh = np.where(imp, sh, best_sh)
        sig_e = float(np.sum(w_rot.astype(np.float64) ** 2))
        err_e = float(np.sum(best_err.astype(np.float64)))
        q_u8 = best_q.reshape(n_rows, n_cols)
        sh_u16 = np.ascontiguousarray(best_sh, dtype="<f2").view("<u2").reshape(n_rows, ng)

    sqnr_db = 10.0 * math.log10(max(sig_e, 1e-30) / max(err_e, 1e-30))
    aud = audit_fp16_scales_strict(sh_u16.view("<f2"), label)
    if aud["subnormal"] != 0:
        raise ValueError(f"{label}: W6_G64 produced {aud['subnormal']} subnormal scales")
    blob = pack_matrix_w6_g64_tile32(q_u8, sh_u16)
    return blob, aud, sqnr_db


# =============================================================================
# 2. Zero-Dependency Multi-Shard Readers (GGUF, HF Safetensors, Harmony .q4rm)
# =============================================================================

def _gguf_read_str(f) -> str:
    raw_len = f.read(8)
    if len(raw_len) != 8:
        raise EOFError("Unexpected EOF reading GGUF string length")
    n = struct.unpack("<Q", raw_len)[0]
    data = f.read(n)
    if len(data) != n:
        raise EOFError(f"Unexpected EOF reading GGUF string ({len(data)}/{n})")
    return data.decode("utf-8", errors="replace")


def _gguf_read_or_skip_value(f, vtype: int, *, capture: bool = False) -> Any:
    if vtype == 8:  # STRING
        s = _gguf_read_str(f)
        return s if capture else None
    if vtype == 9:  # ARRAY
        hdr = f.read(12)
        if len(hdr) != 12:
            raise EOFError("Unexpected EOF reading GGUF array header")
        etype, arr_len = struct.unpack("<IQ", hdr)
        if not capture and etype in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[etype] * arr_len, os.SEEK_CUR)
            return None
        vals = [] if capture else None
        for _ in range(arr_len):
            v = _gguf_read_or_skip_value(f, etype, capture=capture)
            if capture:
                vals.append(v)
        return vals
    sz = _GGUF_SCALAR_SIZES.get(vtype)
    if sz is None:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")
    if not capture:
        f.seek(sz, os.SEEK_CUR)
        return None
    raw = f.read(sz)
    fmt_map = {
        0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
        6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
    }
    return struct.unpack(fmt_map[vtype], raw)[0]


def decode_gguf_q8_0(buf: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode GGML `Q8_0` (`ttype=8`, 34 B per 32 weights: fp16 d + 32 int8) -> FP32."""
    n_elem = int(np.prod(shape))
    if n_elem % 32 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by 32, got shape={shape}")
    n_blocks = n_elem // 32
    expected_bytes = n_blocks * 34
    if len(buf) != expected_bytes:
        raise ValueError(f"Q8_0 byte count mismatch: got {len(buf)}, expected {expected_bytes}")
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(n_blocks, 34)
    d = np.ascontiguousarray(raw[:, :2]).view("<f2").astype(np.float32)
    qs = raw[:, 2:].view(np.int8).astype(np.float32)
    return np.ascontiguousarray((d * qs).reshape(shape), dtype=np.float32)


def encode_gguf_q8_0(arr_f32: np.ndarray) -> bytes:
    """Encode FP32 tensor into GGML `Q8_0` (used by `--selftest`)."""
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
    if flat.size % 32 != 0:
        raise ValueError(f"Q8_0 requires size % 32 == 0, got {flat.size}")
    blks = flat.reshape(-1, 32)
    amax = np.max(np.abs(blks), axis=1, keepdims=True)
    d_f16 = (amax / np.float32(127.0)).astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    inv = np.where(d_f32 > 0.0, np.float32(1.0) / np.where(d_f32 > 0.0, d_f32, np.float32(1.0)), np.float32(0.0))
    qs = np.clip(np.rint(blks * inv), -127.0, 127.0).astype(np.int8)
    d_bytes = np.ascontiguousarray(d_f16, dtype="<f2").view(np.uint8)
    q_bytes = qs.view(np.uint8)
    return np.concatenate([d_bytes, q_bytes], axis=1).tobytes()


class MultiShardGGUFReader:
    """Zero-dependency reader for single or multi-shard GGUF v2/v3 files (`F32/F16/Q8_0/BF16`)."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.paths: List[Path] = sorted(Path(p).resolve() for p in paths)
        if not self.paths:
            raise FileNotFoundError("No GGUF files supplied to MultiShardGGUFReader")
        # name -> (shard_path, shape_rowmajor, ttype, abs_byte_offset)
        self.index: Dict[str, Tuple[Path, Tuple[int, ...], int, int]] = {}
        self.alignment_by_shard: Dict[Path, int] = {}
        self._scan_all()

    def _scan_all(self) -> None:
        for sp in self.paths:
            with open(sp, "rb") as f:
                magic = f.read(4)
                if magic != GGUF_MAGIC:
                    raise ValueError(f"{sp}: bad GGUF magic {magic!r}")
                ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
                if ver not in (2, 3):
                    raise ValueError(f"{sp}: unsupported GGUF version {ver} (expected 2 or 3)")
                alignment = 32
                for _ in range(n_kv):
                    key = _gguf_read_str(f)
                    vtype = struct.unpack("<I", f.read(4))[0]
                    if key == "general.alignment":
                        val = _gguf_read_or_skip_value(f, vtype, capture=True)
                        if isinstance(val, int) and val > 0:
                            alignment = int(val)
                    else:
                        _gguf_read_or_skip_value(f, vtype, capture=False)
                self.alignment_by_shard[sp] = alignment
                raw_infos: List[Tuple[str, Tuple[int, ...], int, int]] = []
                for _ in range(n_tensors):
                    tname = _gguf_read_str(f)
                    ndims = struct.unpack("<I", f.read(4))[0]
                    dims_gguf = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
                    ttype, rel_off = struct.unpack("<IQ", f.read(12))
                    # GGUF dims are reversed relative to PyTorch/NumPy row-major [N, K]
                    shape_rm = tuple(int(d) for d in reversed(dims_gguf))
                    raw_infos.append((tname, shape_rm, int(ttype), int(rel_off)))
                data_start = align_up(f.tell(), alignment)
                for tname, shape_rm, ttype, rel_off in raw_infos:
                    self.index[tname] = (sp, shape_rm, ttype, data_start + rel_off)

    def has(self, name: str) -> bool:
        return name in self.index

    def shape(self, name: str) -> Tuple[int, ...]:
        return self.index[name][1]

    def read_f32(self, name: str) -> np.ndarray:
        sp, shape_rm, ttype, abs_off = self.index[name]
        n_elem = int(np.prod(shape_rm))
        if ttype == GGUF_TYPE_F32:
            nbytes = n_elem * 4
        elif ttype == GGUF_TYPE_F16:
            nbytes = n_elem * 2
        elif ttype == GGUF_TYPE_BF16:
            nbytes = n_elem * 2
        elif ttype == GGUF_TYPE_Q8_0:
            if n_elem % 32 != 0:
                raise ValueError(f"{name}: Q8_0 requires elem % 32 == 0, got {shape_rm}")
            nbytes = (n_elem // 32) * 34
        else:
            raise ValueError(
                f"{name}: unsupported GGUF ttype={ttype} in {sp.name} "
                f"(supported: F32=0, F16=1, Q8_0=8, BF16=30)"
            )
        with open(sp, "rb") as f:
            f.seek(abs_off)
            buf = f.read(nbytes)
        if len(buf) != nbytes:
            raise EOFError(f"{sp.name}:{name}: read {len(buf)}/{nbytes} bytes at offset {abs_off}")
        if ttype == GGUF_TYPE_F32:
            return np.ascontiguousarray(np.frombuffer(buf, dtype="<f4").reshape(shape_rm), dtype=np.float32)
        if ttype == GGUF_TYPE_F16:
            return np.ascontiguousarray(np.frombuffer(buf, dtype="<f2").astype(np.float32).reshape(shape_rm), dtype=np.float32)
        if ttype == GGUF_TYPE_BF16:
            return np.ascontiguousarray(bf16_u16_to_f32_np(np.frombuffer(buf, dtype="<u2")).reshape(shape_rm), dtype=np.float32)
        return decode_gguf_q8_0(buf, shape_rm)


class MultiShardSafetensorsReader:
    """Zero-dependency reader for single or sharded Hugging Face `.safetensors` checkpoints."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.paths: List[Path] = sorted(Path(p).resolve() for p in paths)
        if not self.paths:
            raise FileNotFoundError("No .safetensors files supplied to MultiShardSafetensorsReader")
        # key -> (shard_path, dtype_str, shape_tuple, abs_start, nbytes)
        self.index: Dict[str, Tuple[Path, str, Tuple[int, ...], int, int]] = {}
        self._scan_all()

    def _scan_all(self) -> None:
        for sp in self.paths:
            with open(sp, "rb") as f:
                raw_hlen = f.read(8)
                if len(raw_hlen) != 8:
                    raise EOFError(f"{sp}: truncated safetensors header length")
                hlen = struct.unpack("<Q", raw_hlen)[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
                data_base = 8 + hlen
                for k, meta in hdr.items():
                    if k == "__metadata__":
                        continue
                    dtype_s = str(meta["dtype"])
                    shape = tuple(int(x) for x in meta["shape"])
                    s_off, e_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                    self.index[k] = (sp, dtype_s, shape, data_base + s_off, e_off - s_off)

    def resolve_layer_key(self, layer_id: int, subkey: str) -> Optional[str]:
        for pref in (
            f"model.language_model.layers.{layer_id}.",
            f"model.layers.{layer_id}.",
            f"language_model.model.layers.{layer_id}.",
        ):
            cand = pref + subkey
            if cand in self.index:
                return cand
        return None

    def read_f32(self, key: str) -> np.ndarray:
        sp, dtype_s, shape, abs_start, nbytes = self.index[key]
        with open(sp, "rb") as f:
            f.seek(abs_start)
            buf = f.read(nbytes)
        if len(buf) != nbytes:
            raise EOFError(f"{sp.name}:{key}: read {len(buf)}/{nbytes} bytes")
        if dtype_s == "F32":
            return np.ascontiguousarray(np.frombuffer(buf, dtype="<f4").reshape(shape), dtype=np.float32)
        if dtype_s == "F16":
            return np.ascontiguousarray(np.frombuffer(buf, dtype="<f2").astype(np.float32).reshape(shape), dtype=np.float32)
        if dtype_s == "BF16":
            return np.ascontiguousarray(bf16_u16_to_f32_np(np.frombuffer(buf, dtype="<u2")).reshape(shape), dtype=np.float32)
        raise ValueError(f"{sp.name}:{key}: unsupported safetensors dtype {dtype_s!r} (expected F32/F16/BF16)")


class HarmonyQ4RMReader:
    """Read and dequantize dense attention matrices from a Harmony `.q4rm` trunk (for `--verify-diff-against`)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()
        # (tid, layer) -> dict(fo, bs, shape_rm, qt, fwht, lmode, flags, ebias)
        self.entries: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._p12_decode_fn = None
        self._scan()

    def _scan(self) -> None:
        with open(self.path, "rb") as f:
            hdr = f.read(4096)
            if len(hdr) != 4096:
                raise ValueError(f"{self.path}: file shorter than 4096 B")
            magic, ver, hbytes = struct.unpack_from("<III", hdr, 0)
            if magic != Q4_MAGIC_RM or ver != Q4_FORMAT_VERSION or hbytes != 4096:
                raise ValueError(f"{self.path}: invalid Q4RM header magic={magic:#x} ver={ver:#x} hbytes={hbytes}")
            segs = struct.unpack_from("<16Q", hdr, 192)
            tdir_off, tcnt = int(segs[0]), int(segs[1])
            f.seek(tdir_off)
            traw = f.read(tcnt * 128)
        for i in range(tcnt):
            td = struct.unpack_from(_TDESC_FMT, traw, i * 128)
            fo, bs = int(td[0]), int(td[1])
            ne0, ne1 = int(td[2]), int(td[3])
            flags = int(td[18])
            tid, lid = int(td[22]), int(td[23])
            qt, fwht, lmode = int(td[24]), int(td[25]), int(td[26])
            ebias = int(td[31])
            self.entries[(tid, lid)] = {
                "fo": fo,
                "bs": bs,
                "shape": (ne1, ne0) if ne1 > 0 else (ne0,),
                "qt": qt,
                "fwht": fwht,
                "lmode": lmode,
                "flags": flags,
                "ebias": ebias,
            }

    def _get_p12_decoder(self):
        if self._p12_decode_fn is None:
            p12_path = Path(__file__).resolve().parent / "pack_p12_q4rm.py"
            if not p12_path.is_file():
                raise RuntimeError(f"Cannot decode P12_BF16 tensor: missing sibling {p12_path}")
            spec = importlib.util.spec_from_file_location("_pack_p12_q4rm", str(p12_path))
            mod = importlib.util.module_from_spec(spec)
            assert spec is not None and spec.loader is not None
            spec.loader.exec_module(mod)
            self._p12_decode_fn = mod.decode_p12_bf16
        return self._p12_decode_fn

    def has(self, tid: int, layer_id: int) -> bool:
        return (tid, layer_id) in self.entries

    def read_unrotated_f32(self, tid: int, layer_id: int) -> np.ndarray:
        """Read tensor `(tid, layer_id)` from `.q4rm` and return unrotated FP32 weight in Harmony tiled order."""
        info = self.entries[(tid, layer_id)]
        with open(self.path, "rb") as f:
            f.seek(info["fo"])
            blob = f.read(info["bs"])
        qt = info["qt"]
        shape = info["shape"]
        if qt == Q4_QT_HVX_Q8_G64:
            w = dequant_matrix_q8_g64_tile32(blob, shape[0], shape[1], exp_bias=info["ebias"])
        elif qt == Q4_QT_HVX_W6_G64:
            w = dequant_matrix_w6_g64_tile32(blob, shape[0], shape[1], exp_bias=info["ebias"])
        elif qt == Q4_QT_BF16:
            w = bf16_u16_to_f32_np(np.frombuffer(blob, dtype="<u2")).reshape(shape)
        elif qt == Q4_QT_F16:
            w = np.frombuffer(blob, dtype="<f2").astype(np.float32).reshape(shape)
        elif qt == Q4_QT_F32:
            w = np.frombuffer(blob, dtype="<f4").astype(np.float32).reshape(shape)
        elif qt == Q4_QT_HVX_P12_BF16:
            decode_p12 = self._get_p12_decoder()
            u16 = decode_p12(blob)
            w = bf16_u16_to_f32_np(u16).reshape(shape)
        else:
            raise ValueError(f"Unsupported .q4rm baseline qtype={qt} for (tid={tid}, layer={layer_id})")

        if info["fwht"] == 64:
            apply_sign = bool(info["flags"] & Q4_TFLAG_FWHT_SIGNS)
            w = invert_fwht64_np(w, apply_sign=apply_sign)
        elif info["fwht"] not in (0, 1):
            raise ValueError(f"Unsupported fwht={info['fwht']} on .q4rm baseline (tid={tid}, layer={layer_id})")
        return np.ascontiguousarray(w, dtype=np.float32)


# =============================================================================
# 3. Unified Attention Weight Source Abstraction (GGUF / Safetensors / .q4rm)
# =============================================================================

class AttentionWeightSource:
    """Unified loader yielding the 130 Qwen4 attention matrices in Harmony tiled FP32 order."""

    def __init__(self, inputs: Sequence[Path], vhead_order: str = "auto") -> None:
        resolved = [Path(p).resolve() for p in inputs]
        if not resolved:
            raise ValueError("No input paths provided")
        self.kind: str
        self.gguf: Optional[MultiShardGGUFReader] = None
        self.st: Optional[MultiShardSafetensorsReader] = None
        self.q4rm: Optional[HarmonyQ4RMReader] = None
        self._gdn_fused_cache: Tuple[int, Optional[np.ndarray]] = (-1, None)

        if len(resolved) == 1 and resolved[0].is_file() and resolved[0].suffix.lower() == ".q4rm":
            self.kind = "q4rm"
            self.q4rm = HarmonyQ4RMReader(resolved[0])
            self.src_vhead_order = "tiled" if vhead_order == "auto" else vhead_order
            return

        gguf_files: List[Path] = []
        st_files: List[Path] = []
        for p in resolved:
            if p.is_dir():
                idx_p = p / "model.safetensors.index.json"
                if idx_p.is_file():
                    idx = json.loads(idx_p.read_text(encoding="utf-8"))
                    wmap = idx.get("weight_map", {})
                    shards = sorted({p / fn for fn in wmap.values()})
                    st_files.extend(shards)
                else:
                    st_files.extend(sorted(p.glob("*.safetensors")))
                gguf_files.extend(sorted(p.glob("*.gguf")))
            elif p.is_file():
                suf = p.suffix.lower()
                if suf == ".gguf":
                    gguf_files.append(p)
                elif suf == ".safetensors":
                    st_files.append(p)
                elif p.name == "model.safetensors.index.json":
                    idx = json.loads(p.read_text(encoding="utf-8"))
                    wmap = idx.get("weight_map", {})
                    st_files.extend(sorted({p.parent / fn for fn in wmap.values()}))
                else:
                    raise ValueError(f"Unsupported input file type: {p}")
            else:
                raise FileNotFoundError(f"Input path does not exist: {p}")

        if gguf_files and st_files:
            raise ValueError("Mixed .gguf and .safetensors inputs detected; specify one checkpoint format")
        if gguf_files:
            self.kind = "gguf"
            self.gguf = MultiShardGGUFReader(gguf_files)
            self.src_vhead_order = "tiled" if vhead_order == "auto" else vhead_order
        elif st_files:
            self.kind = "safetensors"
            self.st = MultiShardSafetensorsReader(st_files)
            self.src_vhead_order = "grouped" if vhead_order == "auto" else vhead_order
        else:
            raise FileNotFoundError(f"No .gguf, .safetensors, or .q4rm files found in {[str(p) for p in resolved]}")

    def _read_gguf_fused_qkv_gate(self, layer_id: int) -> np.ndarray:
        if self._gdn_fused_cache[0] == layer_id and self._gdn_fused_cache[1] is not None:
            return self._gdn_fused_cache[1]
        assert self.gguf is not None
        key = f"blk.{layer_id}.attn_qkv_gate.weight"
        arr = self.gguf.read_f32(key)
        if arr.shape != (12288, 2048):
            raise ValueError(f"{key}: expected shape (12288, 2048), got {arr.shape}")
        self._gdn_fused_cache = (layer_id, arr)
        return arr

    def clear_cache(self) -> None:
        self._gdn_fused_cache = (-1, None)

    def read_harmony_attention_f32(self, layer_id: int, tid: int, expected_shape: Tuple[int, int], hf_subkey: str) -> np.ndarray:
        """Read one attention projection matrix, verify shape, and normalize GDN V-heads to Harmony tiled order."""
        if self.kind == "q4rm":
            assert self.q4rm is not None
            w = self.q4rm.read_unrotated_f32(tid, layer_id)
            if tuple(w.shape) != expected_shape:
                raise ValueError(f"Q4RM (tid={tid}, L={layer_id}): shape {w.shape} != expected {expected_shape}")
            return normalize_gdn_vhead_to_harmony_tiled(tid, w, self.src_vhead_order)

        if self.kind == "safetensors":
            assert self.st is not None
            key = self.st.resolve_layer_key(layer_id, hf_subkey)
            if key is None:
                raise KeyError(f"Missing HF safetensors key for layer {layer_id}: {hf_subkey}")
            w = self.st.read_f32(key)
            if tuple(w.shape) != expected_shape:
                raise ValueError(f"{key}: shape {w.shape} != expected {expected_shape}")
            return normalize_gdn_vhead_to_harmony_tiled(tid, w, self.src_vhead_order)

        assert self.gguf is not None
        if tid == Q4_TID_GDN_QKV:
            k_split = f"blk.{layer_id}.attn_qkv.weight"
            k_fused = f"blk.{layer_id}.attn_qkv_gate.weight"
            if self.gguf.has(k_split):
                w = self.gguf.read_f32(k_split)
            elif self.gguf.has(k_fused):
                w = np.ascontiguousarray(self._read_gguf_fused_qkv_gate(layer_id)[:8192])
            else:
                raise KeyError(f"Missing GGUF GDN QKV key for layer {layer_id} (tried {k_split}, {k_fused})")
        elif tid == Q4_TID_GDN_GATE:
            k_split = f"blk.{layer_id}.attn_gate.weight"
            k_fused = f"blk.{layer_id}.attn_qkv_gate.weight"
            if self.gguf.has(k_split):
                w = self.gguf.read_f32(k_split)
            elif self.gguf.has(k_fused):
                w = np.ascontiguousarray(self._read_gguf_fused_qkv_gate(layer_id)[8192:])
            else:
                raise KeyError(f"Missing GGUF GDN gate key for layer {layer_id} (tried {k_split}, {k_fused})")
        elif tid == Q4_TID_SSM_OUT:
            k = f"blk.{layer_id}.ssm_out.weight"
            if not self.gguf.has(k):
                raise KeyError(f"Missing GGUF GDN out key: {k}")
            w = self.gguf.read_f32(k)
        elif tid == Q4_TID_ATTN_Q:
            k = f"blk.{layer_id}.attn_q.weight"
            w = self.gguf.read_f32(k)
        elif tid == Q4_TID_ATTN_K:
            k = f"blk.{layer_id}.attn_k.weight"
            w = self.gguf.read_f32(k)
        elif tid == Q4_TID_ATTN_V:
            k = f"blk.{layer_id}.attn_v.weight"
            w = self.gguf.read_f32(k)
        elif tid == Q4_TID_ATTN_OUTPUT:
            k = f"blk.{layer_id}.attn_output.weight"
            w = self.gguf.read_f32(k)
        else:
            raise ValueError(f"Unsupported attention tid={tid}")

        if tuple(w.shape) != expected_shape:
            raise ValueError(f"GGUF (tid={tid}, L={layer_id}): shape {w.shape} != expected {expected_shape}")
        return normalize_gdn_vhead_to_harmony_tiled(tid, w, self.src_vhead_order)


# =============================================================================
# 4. Target Encoding, Diff Audit (Rule #1) & Sidecar Emitter
# =============================================================================

def parse_layer_spec(spec: Optional[str]) -> List[int]:
    if not spec or spec.strip().lower() == "all":
        return list(range(NUM_TRUNK_LAYERS))
    out: set[int] = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo < 0 or hi >= NUM_TRUNK_LAYERS or lo > hi:
                raise ValueError(f"Layer range {tok!r} out of [0..{NUM_TRUNK_LAYERS - 1}]")
            out.update(range(lo, hi + 1))
        else:
            v = int(tok)
            if v < 0 or v >= NUM_TRUNK_LAYERS:
                raise ValueError(f"Layer index {v} out of [0..{NUM_TRUNK_LAYERS - 1}]")
            out.add(v)
    return sorted(out)


def iter_attention_plan(layers: Sequence[int]) -> List[Tuple[int, int, str, str, Tuple[int, int]]]:
    """Return ordered list of `(layer_id, tid, short_tag, hf_subkey, shape)` (130 items for layers 0..39)."""
    plan: List[Tuple[int, int, str, str, Tuple[int, int]]] = []
    for lid in layers:
        specs = QSA_ATTN_SPECS if lid in QSA_LAYERS else GDN_ATTN_SPECS
        for tid, tag, subkey, shape in specs:
            plan.append((lid, tid, tag, subkey, shape))
    return plan


def select_overlay_encoding(tid: int, layer_id: int, fmt_mode: str) -> Dict[str, Any]:
    """Select exact Harmony encoding descriptor for an attention projection matrix.
    All 130 attention matrices use unsigned `FWHT-64` (`flags=0`, `fwht_seed=0`)."""
    use_w6 = False
    if fmt_mode == "match-v2":
        if tid in (Q4_TID_GDN_QKV, Q4_TID_GDN_GATE, Q4_TID_ATTN_Q) and layer_id not in V2_HI_LAYERS_Q8:
            use_w6 = True
        elif tid == Q4_TID_SSM_OUT and layer_id in V2_SSM_OUT_W6_LAYERS:
            use_w6 = True
    elif fmt_mode != "q8":
        raise ValueError(f"Unsupported --fmt {fmt_mode!r}; expected 'q8' or 'match-v2'")
    return {
        "fmt": "W6_G64" if use_w6 else "Q8_G64",
        "fmt_id": Q4_QT_HVX_W6_G64 if use_w6 else Q4_QT_HVX_Q8_G64,
        "layout_mode": Q4_LAYOUT_HVX_TILE32,
        "swizzle_id": Q4_SWZ_HVX_TILE32,
        "fwht": 64,
        "fwht_seed": 0,
        "group_size": 64,
        "scale_exp_bias": Q4_TILE32_EXP_BIAS,
        "scale_dtype": 0,
        "n_planes": 1,
        "flags": 0,
        "mem_hint": Q4_MHINT_DENSE,
    }


def _cosine_f64(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64, copy=False)
    bf = b.reshape(-1).astype(np.float64, copy=False)
    dot = float(np.dot(af, bf))
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def compute_diff_metrics(
    tid: int,
    layer_id: int,
    w_new: np.ndarray,
    w_base: np.ndarray,
    *,
    min_cos: float = 0.50,
    diff_threshold_pct: float = 1.0,
    allow_low_cos: bool = False,
) -> Dict[str, Any]:
    """Rule #1 weight-delta audit + fail-closed GDN V-head orientation guard."""
    if w_new.shape != w_base.shape:
        raise ValueError(f"Shape mismatch on (tid={tid}, L={layer_id}): new={w_new.shape} vs base={w_base.shape}")
    cos_val = _cosine_f64(w_new, w_base)
    diff = w_new.astype(np.float32) - w_base.astype(np.float32)
    diff_norm = float(np.linalg.norm(diff.astype(np.float64)))
    base_norm = float(np.linalg.norm(w_base.astype(np.float64)))
    rel_l2_pct = 100.0 * diff_norm / max(base_norm, 1e-30)
    max_abs = float(np.max(np.abs(diff)))
    rms_new = float(math.sqrt(float(np.mean(w_new.astype(np.float64) ** 2))))
    rms_base = float(math.sqrt(float(np.mean(w_base.astype(np.float64) ** 2))))

    # Fail-closed GDN V-head orientation check: compare both current and swapped V-head order!
    vhead_cos_cur: Optional[float] = None
    vhead_cos_swapped: Optional[float] = None
    if tid == Q4_TID_GDN_QKV:
        v_cur = w_new[4096:]
        v_ref = w_base[4096:]
        vhead_cos_cur = _cosine_f64(v_cur, v_ref)
        vhead_cos_swapped = _cosine_f64(gdn_vhead_tiled_to_grouped_axis0_np(v_cur, 128), v_ref)
    elif tid == Q4_TID_GDN_GATE:
        vhead_cos_cur = cos_val
        vhead_cos_swapped = _cosine_f64(gdn_vhead_tiled_to_grouped_axis0_np(w_new, 128), w_base)
    elif tid == Q4_TID_SSM_OUT:
        vhead_cos_cur = cos_val
        vhead_cos_swapped = _cosine_f64(gdn_vhead_tiled_to_grouped_cols_np(w_new, 128), w_base)

    tag = ATTN_TID_TO_TAG.get(tid, f"TID{tid}")
    if vhead_cos_cur is not None and vhead_cos_swapped is not None:
        if (vhead_cos_swapped > vhead_cos_cur + 0.15) and not allow_low_cos:
            raise RuntimeError(
                f"GDN V-HEAD ORIENTATION MISMATCH on L{layer_id:02d} {tag} (tid={tid}): "
                f"current_vhead_cos={vhead_cos_cur:.6f} vs swapped_vhead_cos={vhead_cos_swapped:.6f}! "
                f"Input V-head ordering is inverted — check --vhead-order (GGUF=tiled, HF=grouped)."
            )
    if cos_val < min_cos and not allow_low_cos:
        raise RuntimeError(
            f"DIFF PARITY GUARD FAILED on L{layer_id:02d} {tag} (tid={tid}): "
            f"cos={cos_val:.6f} < --min-cos={min_cos:.3f} (rel_l2={rel_l2_pct:.2f}%). "
            f"Verify checkpoint compatibility or pass --allow-low-cos explicitly."
        )

    rec: Dict[str, Any] = {
        "layer": int(layer_id),
        "tid": int(tid),
        "tag": tag,
        "shape": [int(x) for x in w_new.shape],
        "cos": round(cos_val, 6),
        "rel_l2_pct": round(rel_l2_pct, 4),
        "max_abs": round(max_abs, 6),
        "rms_new": round(rms_new, 6),
        "rms_base": round(rms_base, 6),
        "modified": bool(rel_l2_pct >= diff_threshold_pct),
    }
    if vhead_cos_cur is not None:
        rec["vhead_cos_cur"] = round(vhead_cos_cur, 6)
        rec["vhead_cos_swapped"] = round(vhead_cos_swapped, 6)
    return rec


def pack_swift_attn_overlay(
    *,
    inputs: Sequence[Path],
    out_q4sc: Optional[Path],
    fmt_mode: str = "q8",
    vhead_order: str = "auto",
    verify_diff_against: Optional[Sequence[Path]] = None,
    base_vhead_order: str = "auto",
    min_cos: float = 0.50,
    diff_threshold_pct: float = 1.0,
    allow_low_cos: bool = False,
    diff_report_path: Optional[Path] = None,
    verify_only: bool = False,
    layers: Optional[Sequence[int]] = None,
    torch_device: Optional[str] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Extract, optionally diff-audit, and pack the 130 Swift attention matrices into `.q4sc`."""
    t0 = time.monotonic()
    if not verify_only and out_q4sc is None:
        raise ValueError("--out <file.q4sc> is required unless --verify-only is specified")
    if verify_only and not verify_diff_against:
        raise ValueError("--verify-only requires --verify-diff-against <base_path>")

    src = AttentionWeightSource(inputs, vhead_order=vhead_order)
    base_src = AttentionWeightSource(verify_diff_against, vhead_order=base_vhead_order) if verify_diff_against else None

    layer_list = list(layers) if layers is not None else list(range(NUM_TRUNK_LAYERS))
    plan = iter_attention_plan(layer_list)

    if not quiet:
        print(
            f"[swift-attn] source={src.kind} (vhead={src.src_vhead_order}) | "
            f"tensors={len(plan)} ({len(layer_list)} layers) | fmt={fmt_mode}"
            + (f" | diff-vs={base_src.kind} (vhead={base_src.src_vhead_order})" if base_src else "")
        )

    entries: List[Dict[str, Any]] = []
    diff_rows: List[Dict[str, Any]] = []
    sqnr_by_fmt: Dict[str, List[float]] = {}
    total_params = 0
    total_payload_bytes = 0
    scale_audit_totals = {"nan": 0, "inf": 0, "subnormal": 0, "zero": 0}

    q4sc_tmp: Optional[Path] = None
    f_out = None
    hasher = hashlib.sha256()
    cursor = 0

    try:
        if not verify_only:
            assert out_q4sc is not None
            out_q4sc = out_q4sc.resolve()
            out_q4sc.parent.mkdir(parents=True, exist_ok=True)
            q4sc_tmp = out_q4sc.with_suffix(out_q4sc.suffix + ".tmp")
            f_out = open(q4sc_tmp, "wb")

        last_layer = -1
        for idx, (lid, tid, tag, hf_subkey, exp_shape) in enumerate(plan):
            if lid != last_layer:
                src.clear_cache()
                if base_src is not None:
                    base_src.clear_cache()
                last_layer = lid

            w_f32 = src.read_harmony_attention_f32(lid, tid, exp_shape, hf_subkey)
            logical_name = f"model.language_model.layers.{lid}.{hf_subkey}"
            total_params += int(w_f32.size)

            if base_src is not None:
                w_base = base_src.read_harmony_attention_f32(lid, tid, exp_shape, hf_subkey)
                drec = compute_diff_metrics(
                    tid, lid, w_f32, w_base,
                    min_cos=min_cos,
                    diff_threshold_pct=diff_threshold_pct,
                    allow_low_cos=allow_low_cos,
                )
                diff_rows.append(drec)

            if not verify_only:
                assert f_out is not None
                enc = select_overlay_encoding(tid, lid, fmt_mode)
                if enc["fmt_id"] == Q4_QT_HVX_Q8_G64:
                    blob, aud, sqnr_db = quantize_q8_g64_tile32(
                        w_f32, apply_sign=False, label=f"L{lid:02d}.{tag}", torch_device=torch_device
                    )
                else:
                    blob, aud, sqnr_db = quantize_w6_g64_tile32(
                        w_f32, apply_sign=False, label=f"L{lid:02d}.{tag}", torch_device=torch_device
                    )
                sqnr_by_fmt.setdefault(enc["fmt"], []).append(sqnr_db)
                for k_sa in ("nan", "inf", "subnormal", "zero"):
                    scale_audit_totals[k_sa] += int(aud[k_sa])

                aligned_off = align_up(cursor, Q4_ALIGN_VEC)
                if aligned_off > cursor:
                    pad = b"\x00" * (aligned_off - cursor)
                    f_out.write(pad)
                    hasher.update(pad)
                    cursor = aligned_off

                f_out.write(blob)
                hasher.update(blob)
                rec: Dict[str, Any] = {
                    "name": logical_name,
                    "source_kind": f"swift_attn_overlay:{src.kind}",
                    "tid": int(tid),
                    "layer": int(lid),
                    "fmt": str(enc["fmt"]),
                    "fmt_id": int(enc["fmt_id"]),
                    "layout_mode": int(enc["layout_mode"]),
                    "swizzle_id": int(enc["swizzle_id"]),
                    "fwht": int(enc["fwht"]),
                    "fwht_block": int(enc["fwht"]),
                    "fwht_seed": int(enc["fwht_seed"]),
                    "group_size": int(enc["group_size"]),
                    "scale_exp_bias": int(enc["scale_exp_bias"]),
                    "scale_dtype": int(enc["scale_dtype"]),
                    "n_planes": int(enc["n_planes"]),
                    "flags": int(enc["flags"]),
                    "mem_hint": int(enc["mem_hint"]),
                    "shape": [int(x) for x in w_f32.shape],
                    "offset": int(cursor),
                    "nbytes": int(len(blob)),
                    "sha256": sha256_bytes(blob),
                    "scale_audit": aud,
                }
                entries.append(rec)
                cursor += len(blob)
                total_payload_bytes += len(blob)

            if not quiet and ((idx + 1) % 26 == 0 or idx + 1 == len(plan)):
                dt = time.monotonic() - t0
                print(f"  [{idx + 1:3d}/{len(plan)}] L{lid:02d} {tag:11s} ({dt:.1f}s)")

        if not verify_only:
            assert f_out is not None and out_q4sc is not None and q4sc_tmp is not None
            end_off = align_up(cursor, Q4_ALIGN_VEC)
            if end_off > cursor:
                pad = b"\x00" * (end_off - cursor)
                f_out.write(pad)
                hasher.update(pad)
                cursor = end_off
            f_out.close()
            f_out = None
            os.replace(q4sc_tmp, out_q4sc)
            q4sc_sha = hasher.hexdigest()
            atomic_write_json(Path(str(out_q4sc) + ".json"), entries)
            write_ok_sidecar(out_q4sc, q4sc_sha)
        else:
            q4sc_sha = None
    finally:
        if f_out is not None:
            f_out.close()
        if q4sc_tmp is not None and q4sc_tmp.exists():
            try:
                q4sc_tmp.unlink()
            except OSError:
                pass

    diff_summary: Optional[Dict[str, Any]] = None
    if diff_rows:
        cos_vals = [r["cos"] for r in diff_rows]
        rel_vals = [r["rel_l2_pct"] for r in diff_rows]
        mod_rows = [r for r in diff_rows if r["modified"]]
        mod_layers = sorted({r["layer"] for r in mod_rows})
        by_tag: Dict[str, Dict[str, Any]] = {}
        for tag in sorted({r["tag"] for r in diff_rows}):
            sub = [r for r in diff_rows if r["tag"] == tag]
            by_tag[tag] = {
                "count": len(sub),
                "modified_count": sum(1 for r in sub if r["modified"]),
                "min_cos": round(min(r["cos"] for r in sub), 6),
                "mean_cos": round(sum(r["cos"] for r in sub) / len(sub), 6),
                "mean_rel_l2_pct": round(sum(r["rel_l2_pct"] for r in sub) / len(sub), 4),
                "max_rel_l2_pct": round(max(r["rel_l2_pct"] for r in sub), 4),
            }
        diff_summary = {
            "n_compared": len(diff_rows),
            "diff_threshold_pct": float(diff_threshold_pct),
            "n_modified": len(mod_rows),
            "modified_layers": mod_layers,
            "min_cos": round(min(cos_vals), 6),
            "mean_cos": round(sum(cos_vals) / len(cos_vals), 6),
            "max_cos": round(max(cos_vals), 6),
            "min_rel_l2_pct": round(min(rel_vals), 4),
            "mean_rel_l2_pct": round(sum(rel_vals) / len(rel_vals), 4),
            "max_rel_l2_pct": round(max(rel_vals), 4),
            "by_tag": by_tag,
            "tensors": diff_rows,
        }
        if diff_report_path is not None:
            atomic_write_json(diff_report_path.resolve(), diff_summary)

    sqnr_summary = {
        fmt: {
            "count": len(vals),
            "min_db": round(min(vals), 3),
            "mean_db": round(sum(vals) / len(vals), 3),
        }
        for fmt, vals in sqnr_by_fmt.items()
    }

    result: Dict[str, Any] = {
        "source_kind": src.kind,
        "source_vhead_order": src.src_vhead_order,
        "fmt_mode": fmt_mode,
        "verify_only": bool(verify_only),
        "n_tensors": len(plan),
        "n_layers": len(layer_list),
        "total_params": int(total_params),
        "out_q4sc": str(out_q4sc.name) if (out_q4sc is not None and not verify_only) else None,
        "out_bytes": int(cursor) if not verify_only else 0,
        "out_mib": round(cursor / (1024.0 * 1024.0), 3) if not verify_only else 0.0,
        "out_sha256": q4sc_sha,
        "scale_audit_totals": scale_audit_totals,
        "sqnr_db": sqnr_summary,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    if diff_summary is not None:
        result["diff_audit"] = {k: v for k, v in diff_summary.items() if k != "tensors"}
    return result


# =============================================================================
# 5. Offline Self-Test (GGUF Q8_0 + GDN V-Head Parity + .q4sc Round-Trip)
# =============================================================================

def _write_synthetic_gguf_v3(path: Path, tensors: Sequence[Tuple[str, np.ndarray, int]], alignment: int = 32) -> None:
    """Write a valid GGUF v3 file with F32/F16/Q8_0/BF16 tensors (for `--selftest`)."""
    def _pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    encoded: List[Tuple[str, Tuple[int, ...], int, bytes]] = []
    for name, arr, ttype in tensors:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if ttype == GGUF_TYPE_Q8_0:
            raw = encode_gguf_q8_0(a)
        elif ttype == GGUF_TYPE_F32:
            raw = a.astype("<f4").tobytes()
        elif ttype == GGUF_TYPE_F16:
            raw = a.astype("<f2").tobytes()
        elif ttype == GGUF_TYPE_BF16:
            u32 = a.astype("<f4").view("<u4")
            rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
            raw = ((u32 + rb) >> np.uint32(16)).astype("<u2").tobytes()
        else:
            raise ValueError(f"Unsupported test ttype={ttype}")
        # GGUF dims are reversed relative to NumPy row-major [N, K]
        dims_gguf = tuple(int(d) for d in reversed(a.shape))
        encoded.append((name, dims_gguf, ttype, raw))

    rel_offsets: List[int] = []
    cur = 0
    for _, _, _, raw in encoded:
        cur = align_up(cur, alignment)
        rel_offsets.append(cur)
        cur += len(raw)

    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", 3, len(encoded), 2)
    # Metadata KV 1: general.architecture = "qwen4"
    buf += _pstr("general.architecture") + struct.pack("<I", 8) + _pstr("qwen4")
    # Metadata KV 2: general.alignment = alignment (UINT32)
    buf += _pstr("general.alignment") + struct.pack("<II", 4, alignment)

    for (name, dims_gguf, ttype, _), rel_off in zip(encoded, rel_offsets):
        buf += _pstr(name)
        buf += struct.pack("<I", len(dims_gguf))
        buf += struct.pack(f"<{len(dims_gguf)}Q", *dims_gguf)
        buf += struct.pack("<IQ", ttype, rel_off)

    data_start = align_up(len(buf), alignment)
    buf += b"\x00" * (data_start - len(buf))
    for (_, _, _, raw), rel_off in zip(encoded, rel_offsets):
        target = data_start + rel_off
        if len(buf) < target:
            buf += b"\x00" * (target - len(buf))
        buf += raw
    path.write_bytes(bytes(buf))


def _write_synthetic_safetensors(path: Path, tensors: Mapping[str, np.ndarray]) -> None:
    """Write a valid `.safetensors` file (F32/BF16) for `--selftest`."""
    hdr: Dict[str, Any] = {}
    blobs: List[bytes] = []
    cur = 0
    for k, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        hdr[k] = {"dtype": "F32", "shape": [int(x) for x in arr.shape], "data_offsets": [cur, cur + len(raw)]}
        blobs.append(raw)
        cur += len(raw)
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def run_selftest() -> None:
    print("[SELFTEST] Running tools/pack_swift_attn_overlay.py verification suite...")
    rng = np.random.default_rng(20261213)
    repo_root = Path(__file__).resolve().parent.parent

    # 1. Exact plan count = 130 tensors (30 GDN * 3 + 10 QSA * 4), 1,279,262,720 params
    full_plan = iter_attention_plan(list(range(NUM_TRUNK_LAYERS)))
    assert len(full_plan) == 130, f"Expected 130 attention matrices, got {len(full_plan)}"
    gdn_cnt = sum(1 for lid, _, _, _, _ in full_plan if lid in GDN_LAYERS)
    qsa_cnt = sum(1 for lid, _, _, _, _ in full_plan if lid in QSA_LAYERS)
    assert gdn_cnt == 90 and qsa_cnt == 40, f"Expected 90 GDN + 40 QSA, got {gdn_cnt} + {qsa_cnt}"
    tot_params = sum(s[0] * s[1] for _, _, _, _, s in full_plan)
    assert tot_params == 1_279_262_720, f"Unexpected param count {tot_params}"
    print(f"  [PASS] 130-tensor plan verified: 90 GDN + 40 QSA = {tot_params:,} params ({tot_params * 33 // 32:,} B Q8_G64)")

    # 2. Exact GDN V-head tiling & Q8_G64 TILE32 bit parity against hw_quant/v4/export_ac_dense_sidecars.py
    export_py = repo_root / "hw_quant" / "v4" / "export_ac_dense_sidecars.py"
    assert export_py.is_file(), f"Missing reference module: {export_py}"
    spec_exp = importlib.util.spec_from_file_location("_ref_export_ac", str(export_py))
    assert spec_exp is not None and spec_exp.loader is not None
    mod_exp = importlib.util.module_from_spec(spec_exp)
    spec_exp.loader.exec_module(mod_exp)

    a_v = rng.standard_normal((4096, 64)).astype(np.float32)
    b_o = rng.standard_normal((64, 4096)).astype(np.float32)
    t_axis0_ours = gdn_vhead_grouped_to_tiled_axis0_np(a_v, 128)
    t_axis0_ref = mod_exp.gdn_vhead_grouped_to_tiled_axis0_np(a_v, 128)
    assert np.array_equal(t_axis0_ours, t_axis0_ref), "GDN axis0 V-head tiling drift vs export_ac_dense_sidecars.py!"
    assert np.array_equal(gdn_vhead_tiled_to_grouped_axis0_np(t_axis0_ours, 128), a_v), "axis0 inverse mismatch!"

    t_cols_ours = gdn_vhead_grouped_to_tiled_cols_np(b_o, 128)
    t_cols_ref = mod_exp.gdn_vhead_grouped_to_tiled_cols_np(b_o, 128)
    assert np.array_equal(t_cols_ours, t_cols_ref), "GDN cols V-head tiling drift vs export_ac_dense_sidecars.py!"
    assert np.array_equal(gdn_vhead_tiled_to_grouped_cols_np(t_cols_ours, 128), b_o), "cols inverse mismatch!"

    w_probe = (rng.standard_normal((64, 512)) * 0.05).astype(np.float32)
    w_probe[0, :64] = 1e-8  # force near-subnormal FTZ flush path
    blob_ours, aud_ours, sqnr_ours = quantize_q8_g64_tile32(w_probe, apply_sign=False, label="probe_q8")
    blob_ref, aud_ref, _ = mod_exp.quantize_q8_g64_tile32(w_probe, apply_sign=False, label="probe_q8")
    assert blob_ours == blob_ref, "Q8_G64 TILE32 byte drift vs export_ac_dense_sidecars.py!"
    assert aud_ours["subnormal"] == 0 and aud_ours["nan"] == 0 and aud_ours["inf"] == 0
    dq_rot = dequant_matrix_q8_g64_tile32(blob_ours, 64, 512, exp_bias=Q4_TILE32_EXP_BIAS)
    dq_unrot = invert_fwht64_np(dq_rot, apply_sign=False)
    cos_rt = _cosine_f64(w_probe, dq_unrot)
    assert cos_rt > 0.9999 and sqnr_ours > 42.0, f"Q8_G64 round-trip degraded: cos={cos_rt} sqnr={sqnr_ours}"

    blob_w6_ours, aud_w6, sqnr_w6 = quantize_w6_g64_tile32(w_probe, apply_sign=False, label="probe_w6")
    blob_w6_ref, _, _ = mod_exp.quantize_w6_g64_tile32(w_probe, apply_sign=False, label="probe_w6")
    assert blob_w6_ours == blob_w6_ref, "W6_G64 TILE32 byte drift vs export_ac_dense_sidecars.py!"
    assert aud_w6["subnormal"] == 0 and sqnr_w6 > 31.0
    print(f"  [PASS] Bit-exact parity vs export_ac_dense_sidecars.py (GDN tiling + Q8_G64 SQNR={sqnr_ours:.2f} dB + W6_G64 SQNR={sqnr_w6:.2f} dB, sub=0)")

    # 3. Synthetic multi-shard GGUF v3 Q8_0 (fused L0 + split L1 + QSA L3) vs HF Safetensors & .q4sc round-trip
    merge_py = repo_root / "hw_quant" / "v4" / "merge_v4_fitq_q4rm.py"
    assert merge_py.is_file(), f"Missing merge module: {merge_py}"
    spec_mrg = importlib.util.spec_from_file_location("_ref_merge_v4", str(merge_py))
    assert spec_mrg is not None and spec_mrg.loader is not None
    mod_mrg = importlib.util.module_from_spec(spec_mrg)
    spec_mrg.loader.exec_module(mod_mrg)

    td = Path(tempfile.mkdtemp(prefix="swift_attn_selftest_"))
    try:
        # Build synthetic base matrices in HF grouped order for layers 0 (GDN fused), 1 (GDN split), 3 (QSA)
        def _mk(shape: Tuple[int, int]) -> np.ndarray:
            return (rng.standard_normal(shape) * 0.03).astype(np.float32)

        l0_qkv_hf = _mk((8192, 2048))
        l0_z_hf = _mk((4096, 2048))
        l0_o_hf = _mk((2048, 4096))
        l1_qkv_hf = _mk((8192, 2048))
        l1_z_hf = _mk((4096, 2048))
        l1_o_hf = _mk((2048, 4096))
        l3_q_hf = _mk((8192, 2048))
        l3_k_hf = _mk((512, 2048))
        l3_v_hf = _mk((512, 2048))
        l3_o_hf = _mk((2048, 4096))

        # Write HF safetensors baseline (grouped V-heads)
        hf_dir = td / "base_hf"
        hf_dir.mkdir()
        _write_synthetic_safetensors(hf_dir / "model.safetensors", {
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": l0_qkv_hf,
            "model.language_model.layers.0.linear_attn.in_proj_z.weight": l0_z_hf,
            "model.language_model.layers.0.linear_attn.out_proj.weight": l0_o_hf,
            "model.language_model.layers.1.linear_attn.in_proj_qkv.weight": l1_qkv_hf,
            "model.language_model.layers.1.linear_attn.in_proj_z.weight": l1_z_hf,
            "model.language_model.layers.1.linear_attn.out_proj.weight": l1_o_hf,
            "model.language_model.layers.3.self_attn.q_proj.weight": l3_q_hf,
            "model.language_model.layers.3.self_attn.k_proj.weight": l3_k_hf,
            "model.language_model.layers.3.self_attn.v_proj.weight": l3_v_hf,
            "model.language_model.layers.3.self_attn.o_proj.weight": l3_o_hf,
        })

        # Apply surgical Swift-style perturbation (~5% rel L2 on L0 & L3, ~0% on L1) & tile V-heads for GGUF Q8_0
        l0_qkv_t = normalize_gdn_vhead_to_harmony_tiled(Q4_TID_GDN_QKV, l0_qkv_hf, "grouped") + 0.05 * _mk((8192, 2048))
        l0_z_t = normalize_gdn_vhead_to_harmony_tiled(Q4_TID_GDN_GATE, l0_z_hf, "grouped") + 0.05 * _mk((4096, 2048))
        l0_o_t = normalize_gdn_vhead_to_harmony_tiled(Q4_TID_SSM_OUT, l0_o_hf, "grouped") + 0.05 * _mk((2048, 4096))
        l0_fused_t = np.concatenate([l0_qkv_t, l0_z_t], axis=0)

        l1_qkv_t = normalize_gdn_vhead_to_harmony_tiled(Q4_TID_GDN_QKV, l1_qkv_hf, "grouped")
        l1_z_t = normalize_gdn_vhead_to_harmony_tiled(Q4_TID_GDN_GATE, l1_z_hf, "grouped")
        l1_o_t = normalize_gdn_vhead_to_harmony_tiled(Q4_TID_SSM_OUT, l1_o_hf, "grouped")

        l3_q_s = l3_q_hf + 0.06 * _mk((8192, 2048))
        l3_k_s = l3_k_hf + 0.04 * _mk((512, 2048))
        l3_v_s = l3_v_hf + 0.04 * _mk((512, 2048))
        l3_o_s = l3_o_hf + 0.06 * _mk((2048, 4096))

        # Write 2-shard GGUF v3 Q8_0 directory (shard 1: L0 fused + L1 split; shard 2: L3 QSA)
        gguf_dir = td / "swift_gguf"
        gguf_dir.mkdir()
        _write_synthetic_gguf_v3(gguf_dir / "swift-00001-of-00002.gguf", [
            ("blk.0.attn_qkv_gate.weight", l0_fused_t, GGUF_TYPE_Q8_0),
            ("blk.0.ssm_out.weight", l0_o_t, GGUF_TYPE_Q8_0),
            ("blk.1.attn_qkv.weight", l1_qkv_t, GGUF_TYPE_Q8_0),
            ("blk.1.attn_gate.weight", l1_z_t, GGUF_TYPE_Q8_0),
            ("blk.1.ssm_out.weight", l1_o_t, GGUF_TYPE_Q8_0),
        ])
        _write_synthetic_gguf_v3(gguf_dir / "swift-00002-of-00002.gguf", [
            ("blk.3.attn_q.weight", l3_q_s, GGUF_TYPE_Q8_0),
            ("blk.3.attn_k.weight", l3_k_s, GGUF_TYPE_Q8_0),
            ("blk.3.attn_v.weight", l3_v_s, GGUF_TYPE_Q8_0),
            ("blk.3.attn_output.weight", l3_o_s, GGUF_TYPE_Q8_0),
        ])

        out_sc = td / "swift_overlay_test.q4sc"
        diff_json = td / "swift_diff.json"
        res = pack_swift_attn_overlay(
            inputs=[gguf_dir],
            out_q4sc=out_sc,
            fmt_mode="q8",
            vhead_order="auto",
            verify_diff_against=[hf_dir],
            base_vhead_order="auto",
            diff_threshold_pct=1.0,
            diff_report_path=diff_json,
            layers=[0, 1, 3],
            quiet=True,
        )
        assert res["n_tensors"] == 10, f"Expected 10 test tensors, got {res['n_tensors']}"
        assert res["scale_audit_totals"]["nan"] == 0 and res["scale_audit_totals"]["inf"] == 0
        assert res["scale_audit_totals"]["subnormal"] == 0
        assert out_sc.is_file() and Path(str(out_sc) + ".json").is_file() and Path(str(out_sc) + ".ok").is_file()

        # Verify diff audit caught modified layers [0, 3] vs unmodified layer [1]
        da = res["diff_audit"]
        assert da["n_compared"] == 10 and da["n_modified"] == 7 and da["modified_layers"] == [0, 3], f"Unexpected diff_audit: {da}"
        assert da["min_cos"] > 0.99, f"Unexpected min_cos: {da['min_cos']}"

        # Verify merge_v4_fitq_q4rm.load_dense_sidecars() accepts our .q4sc seamlessly + 128B alignment + dequant round-trip
        merged_map = mod_mrg.load_dense_sidecars([out_sc])
        assert len(merged_map) == 10, f"load_dense_sidecars returned {len(merged_map)} entries"
        raw_sc = out_sc.read_bytes()
        for (tid, lid), rec in merged_map.items():
            assert rec["offset"] % Q4_ALIGN_VEC == 0, f"Unaligned offset {rec['offset']}"
            assert rec["fmt_id"] == Q4_QT_HVX_Q8_G64 and rec["layout_mode"] == Q4_LAYOUT_HVX_TILE32
            assert rec["swizzle_id"] == Q4_SWZ_HVX_TILE32 and rec["fwht"] == 64
            assert rec["flags"] == 0 and rec["fwht_seed"] == 0 and rec["scale_exp_bias"] == 7
            blob = raw_sc[rec["offset"]:rec["offset"] + rec["nbytes"]]
            assert sha256_bytes(blob) == rec["sha256"], f"SHA-256 mismatch on (tid={tid}, L={lid})"
            if lid == 0 and tid == Q4_TID_SSM_OUT:
                dq = invert_fwht64_np(dequant_matrix_q8_g64_tile32(blob, 2048, 4096), apply_sign=False)
                c_rt = _cosine_f64(dq, l0_o_t)
                assert c_rt > 0.9999, f"Round-trip decode cos={c_rt} on L0 SSM_OUT"

        # Negative test: deliberately invert --vhead-order=grouped on GGUF (which is already tiled!) -> MUST FAIL CLOSED!
        inverted_caught = False
        try:
            pack_swift_attn_overlay(
                inputs=[gguf_dir],
                out_q4sc=None,
                vhead_order="grouped",
                verify_diff_against=[hf_dir],
                base_vhead_order="auto",
                verify_only=True,
                layers=[0],
                quiet=True,
            )
        except RuntimeError as exc:
            if "GDN V-HEAD ORIENTATION MISMATCH" in str(exc):
                inverted_caught = True
        assert inverted_caught, "Fail-closed GDN V-head orientation guard did NOT trigger on inverted GGUF!"
        print(
            f"  [PASS] Multi-shard GGUF Q8_0 (fused+split GDN + QSA) -> .q4sc round-trip + "
            f"merge_v4_fitq_q4rm.load_dense_sidecars() + fail-closed V-head guard OK!"
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)

    print("[PASS] tools/pack_swift_attn_overlay.py SELFTEST PASS!")


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pack 130 Swift-Qwen4-35B-A3B dense attention matrices into a Harmony Hexagon v81 .q4sc sidecar",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--selftest", action="store_true", help="Run synthetic GGUF Q8_0 + GDN tiling parity + .q4sc round-trip self-test")
    p.add_argument("--input", nargs="+", default=None, metavar="PATH",
                   help="Input Swift checkpoint: .gguf shard(s)/dir OR HF .safetensors file(s)/dir")
    p.add_argument("--out", default=None, metavar="FILE.q4sc",
                   help="Output Harmony sidecar .q4sc path (writes .q4sc, .q4sc.json, .q4sc.ok)")
    p.add_argument("--fmt", choices=("q8", "match-v2"), default="q8",
                   help="Target TILE32 quantization format: 'q8' (all 130 Q8_G64, default) or 'match-v2' (V2/V4 Q8/W6 split)")
    p.add_argument("--vhead-order", choices=("auto", "tiled", "grouped"), default="auto",
                   help="Input GDN V-head layout: 'auto' (GGUF=tiled, HF=grouped), 'tiled', or 'grouped'")
    p.add_argument("--verify-diff-against", nargs="+", default=None, metavar="BASE_PATH",
                   help="Rule #1 baseline (.q4rm, .gguf file/dir, or HF safetensors dir) for per-tensor delta & V-head audit")
    p.add_argument("--base-vhead-order", choices=("auto", "tiled", "grouped"), default="auto",
                   help="Baseline GDN V-head layout for --verify-diff-against (default: auto)")
    p.add_argument("--min-cos", type=float, default=0.50,
                   help="Fail-closed minimum cosine similarity vs baseline (default: 0.50)")
    p.add_argument("--diff-threshold-pct", type=float, default=1.0,
                   help="Relative L2 percent threshold to flag a matrix as modified vs quant noise (default: 1.0)")
    p.add_argument("--allow-low-cos", action="store_true",
                   help="Override fail-closed cosine / V-head orientation guard (debug only)")
    p.add_argument("--diff-report", default=None, metavar="REPORT.json",
                   help="Optional JSON path to write full 130-tensor diff audit metrics")
    p.add_argument("--verify-only", action="store_true",
                   help="Run --verify-diff-against audit without writing a .q4sc sidecar")
    p.add_argument("--layers", default=None,
                   help="Optional subset of trunk layers (e.g. '0,3' or '0-3'); default all 0-39 (130 tensors)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                   help="Quantization compute device (default: cpu; optional 'cuda' via PyTorch)")
    p.add_argument("--quiet", action="store_true", help="Suppress progress lines; print JSON summary only")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.selftest:
        run_selftest()
        return
    if not args.input:
        raise SystemExit("--input <path> is required (or pass --selftest)")

    layers = parse_layer_spec(args.layers)
    torch_dev = "cuda:0" if args.device == "cuda" else None
    res = pack_swift_attn_overlay(
        inputs=[Path(p) for p in args.input],
        out_q4sc=Path(args.out) if args.out else None,
        fmt_mode=args.fmt,
        vhead_order=args.vhead_order,
        verify_diff_against=[Path(p) for p in args.verify_diff_against] if args.verify_diff_against else None,
        base_vhead_order=args.base_vhead_order,
        min_cos=args.min_cos,
        diff_threshold_pct=args.diff_threshold_pct,
        allow_low_cos=args.allow_low_cos,
        diff_report_path=Path(args.diff_report) if args.diff_report else None,
        verify_only=args.verify_only,
        layers=layers,
        torch_device=torch_dev,
        quiet=args.quiet,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
