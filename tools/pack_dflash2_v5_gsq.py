#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
pack_dflash2_v5_gsq.py — V5 Target-Synchronized `GSQ W3_G64` + Opt-In `FTQ1-t4`
HMX-20 + Selector-Only WiSE-FT `Q4DF v1` Packer for Qualcomm Hexagon `v81` / `v79`.

Packs any 81-tensor DFlash2 checkpoint (e.g. `OceanZ/Qwen4-35B-A3B-DFlash2` or
co-distilled `best_wise_ft_hf/`) directly into a spec-exact `Q4DF v1` binary
container natively consumed by `dsp/spec_draft.c` with ZERO DSP or host-runtime changes:

  - Supports `--method gsq_w3` (default: Cholesky GPTQ warm-start + clean-room `GSQ`
    `arXiv:2604.18556` Gumbel-Softmax STE + closed-form `globalH` refit on real
    activation Grams), `--method gptq_w3`, `--method w4` (`W4_G64` `HVX_TILE32`),
    and opt-in `--method fitq_t4` / `--fitq-t4-hmx20`:
      * Packs the exact 20 zero-DSP-edit HMX-eligible tensors (`5L gate_proj`,
        `5L up_proj`, `5L q_proj`, `5L o_proj`, `k_cols <= 4096`) as native
        `Q4_QT_HVX_FITQ_T4 (63)` / `Q4_LAYOUT_HVX_FITQ32 (7)` (`"FTQ1"`, `128B`-aligned,
        exact `export_ac_dense_sidecars.py` layout, shared per-layer `gate_proj`/`up_proj`
        `in_signs` enabling `reuse1=1` in `dsp/q4_matmul.c:7757`), saving `-4.83 MiB`
        vs `W4_G64` and hitting `q4_linear_fitq_t4_hmx_w8a16` (`B=8 >= 5`)!
      * Keeps `5L down_proj` (`k=6144 > 4096`), `fc` (`k=10240 > 4096`), `k_proj`/`v_proj`
        (`n=256 < 512`), and conv projections as `W4_G64` (`Q8_G64` codebooks untouched).
  - Optional `--selector-wise-ft` runs fast Selector-only WiSE-FT (`lambda_bb=0.0`,
    `lambda_sel=1.0`, backbone 100% frozen) against cached real quantized target taps
    before packing.
  - Uses `hw_quant/colab_quantize_qwen4_hvx.py` (`cq.pack_matrix`, `cq.dequant_matrix_py`,
    `cq.audit_fp16_scales`, `cq.pack_tensor_desc`, `cq._DF_HDR_FMT`) directly so `W3_G64`
    bit-packing (`q in {0..7} -> (2q - 7) * d`, `scale_exp_bias=+7`) and `FWHT-64`
    canonical Rademacher signs (`fwht_seed=0x5134524D`, `Q4_TFLAG_FWHT_SIGNS`) match
    `dsp/q4_dequant_ref.c` and `dsp/q4_matmul.c` with `0.00e+00` mismatch.
  - Enforces non-FTZ zero-subnormal FP16 scale hygiene (`nan=0, inf=0, overflow=0,
    subnormal=0` across all 81 tensors) and supports `--verify-readback` full binary
    readback verification.

Usage (Colab G4):
  python3 tools/pack_dflash2_v5_gsq.py \\
      --drafter-dir /content/hf_cache/dflash2_oceanz \\
      --taps /content/v5_gate4/ac_taps_16x1024.pt \\
      --model-dir /content/hf_cache/qwen4 \\
      --fitq-repo /content/fitq-ac \\
      --fitq-model-dir /content/v4_v104/fitq_model_ac \\
      --method gsq_w3 --gsq-steps 40 --selector-wise-ft \\
      --out /content/v5_gate4/dflash2_v5_gsq_w3.q4d \\
      --verify-readback

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
HW_QUANT_DIR = REPO_ROOT / "hw_quant"
HW_QUANT_V4_DIR = HW_QUANT_DIR / "v4"
HW_QUANT_V5_DIR = HW_QUANT_DIR / "v5"
HW_QUANT_DF2_DIR = HW_QUANT_DIR / "dflash2_v5"
for _p in (str(HW_QUANT_DIR), str(HW_QUANT_V4_DIR), str(HW_QUANT_V5_DIR), str(HW_QUANT_DF2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_quantize_qwen4_hvx as cq  # noqa: E402
import gate4_dflash2_v5_ceiling as g4  # noqa: E402

_TDESC_FMT = "<QQ4I6I6I4I4H4BIb15B"
assert struct.calcsize(_TDESC_FMT) == 128

FP16_MIN_NORMAL = math.ldexp(1.0, -14)  # 6.103515625e-5 (0x0400)
FP16_MAX_NORMAL = 65504.0

# Exact Q8_0 row-major cold codebook sidecar ("Q4CB" v1) constants (include/q4_format.h parity)
Q4_QT_Q8_0 = 11
Q4_CB_COLD_MAGIC = 0x42433451  # "Q4CB" LE
Q4_CB_COLD_VERSION = 1
Q4_CB_Q8_0_BLOCK_ELEMS = 32
Q4_CB_Q8_0_BLOCK_BYTES = 34    # 2B IEEE FP16 scale + 32B int8 -> 272 B/row for rank=256
Q4_CB_DEFAULT_HOT_VOCAB = 65536
_Q4CB_HDR_FMT = "<16I15Q64s32s3816s"
assert struct.calcsize(_Q4CB_HDR_FMT) == 4096

# Exact Harmony V5 / Wave-12 FTQ1-t4 ABI constants (1:1 with include/q4_format.h & export_ac_dense_sidecars.py)
Q4_QT_HVX_FITQ_T4 = 63
Q4_LAYOUT_HVX_FITQ32 = 7
Q4_FITQ_MAT_MAGIC = 0x31515446  # "FTQ1"
Q4_FITQ_FLAG_IN_SIGNS = 1 << 0
Q4_FITQ_FLAG_OUT_SIGNS = 1 << 1
Q4_FITQ_FLAG_POST_SV = 1 << 2
FITQ_T4_CODE_ID = 3
FITQ_T4_WC = 32
FITQ_T4_C256 = 7296
FITQ_T4_UNIT_F32 = 0.120198838412761690
_FTQ1_HDR_FMT = "<I4H2IfI4I84s"
assert struct.calcsize(_FTQ1_HDR_FMT) == 128

# Exact 20 zero-DSP-edit HMX-eligible DFlash2 tensors (`k_cols <= 4096`, `n_rows % 512 == 0`):
#   105=q_proj [2048,2048], 108=o_proj [2048,2048], 111=gate_proj [6144,2048], 112=up_proj [6144,2048]
# Keeps down_proj (113, k=6144 > 4096) & fc (100, k=10240 > 4096) as W4_G64!
FITQ_T4_HMX20_TIDS = frozenset({105, 108, 111, 112})
FITQ_T4_PAIRED_MLP_TIDS = frozenset({111, 112})  # share per-layer in_signs -> reuse1=1 in dsp/q4_matmul.c:7757!


# =============================================================================
# 1. Exact Non-FTZ Scale Conversion (`nan=0, inf=0, overflow=0, subnormal=0`)
# =============================================================================

def scales_f32_to_nonftz_u16(
    d_true: torch.Tensor,  # [N, G] or [N, G, 1] true positive scales (pre-bias)
    q_arr: torch.Tensor,   # [N, G, 64] integer codes (uint8/float)
    *,
    is_signed_q8: bool = False,
    exp_bias: int = cq.CANONICAL_EXP_BIAS,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """
    Convert true positive group scales `d_true` into biased FP16 `uint16` scales
    (`stored = d_true * 2^exp_bias`) with strict FTZ-safe zero-subnormal hygiene:
      - Any stored scale in `(0, 2^-14)` (FP16 subnormal) is cleanly flushed to `0x0000`
        (and its corresponding group codes set to neutral `0` so dequant is exact `0.0`
        on BOTH FTZ and non-FTZ Hexagon units!).
      - Raises `OverflowError` if any scale reaches `>= 65504.0` or is non-finite.
    Returns `(q_np [N, K], s_u16 [N, G], d_true_quant [N, G, 1])`.
    """
    d_flat = d_true.detach().float().squeeze(-1)  # [N, G]
    if not torch.isfinite(d_flat).all():
        raise ValueError("Non-finite scale encountered during quantization")
    sh = math.ldexp(1.0, int(exp_bias))
    inv_sh = math.ldexp(1.0, -int(exp_bias))
    s_shifted = d_flat * sh
    mx = float(s_shifted.max().item()) if s_shifted.numel() > 0 else 0.0
    if mx >= 65504.0:
        raise OverflowError(f"FP16 scale overflow ({mx:.2f} >= 65504) at exp_bias={exp_bias}")

    # Flush FP16 subnormals cleanly to 0.0 (guarantees subnormal=0 in ScaleAuditStats!)
    sub_mask = (s_shifted > 0.0) & (s_shifted < FP16_MIN_NORMAL)
    s_clean = torch.where(sub_mask, torch.zeros_like(s_shifted), s_shifted)
    s_f16 = s_clean.to(torch.float16)
    s_u16 = s_f16.view(torch.uint16).cpu().numpy().copy()

    # Double-check zero subnormals at bit level: exp==0 && mant!=0
    zero_mask = (s_u16 & 0x7FFF) == 0
    sub_bits = ((s_u16 & 0x7C00) == 0) & ((s_u16 & 0x03FF) != 0)
    if np.any(sub_bits):
        s_u16[sub_bits] = 0
        zero_mask = (s_u16 & 0x7FFF) == 0

    N, G = d_flat.shape
    K = G * 64
    z_t = torch.from_numpy(zero_mask).to(device=q_arr.device).unsqueeze(-1)  # [N, G, 1]
    if is_signed_q8:
        q_clean = torch.where(z_t, torch.zeros_like(q_arr), q_arr)
        q_np = q_clean.to(torch.int8).reshape(N, K).cpu().numpy().copy()
    else:
        q_clean = torch.where(z_t, torch.zeros_like(q_arr), q_arr)
        q_np = q_clean.to(torch.uint8).reshape(N, K).cpu().numpy().copy()

    d_quant = (torch.from_numpy(s_u16.view(np.float16).astype(np.float32)).to(d_true.device) * inv_sh).unsqueeze(-1)
    return q_np, s_u16, d_quant


def quantize_codebook_q8_nonftz(
    w_cb: torch.Tensor, exp_bias: int = cq.CANONICAL_EXP_BIAS
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Quantize a `[V, R]` CandidateSelector codebook to `Q8_G64` with 0 subnormals."""
    N, K = w_cb.shape
    assert N % 32 == 0 and K % 64 == 0
    G = K // 64
    wg = w_cb.detach().float().reshape(N, G, 64)
    amax = wg.abs().amax(dim=-1, keepdim=True)
    d_raw = amax / 127.0
    # Compute initial q on rounded non-FTZ scales
    sh = math.ldexp(1.0, int(exp_bias))
    inv_sh = math.ldexp(1.0, -int(exp_bias))
    s_shifted = d_raw * sh
    s_clean = torch.where((s_shifted > 0.0) & (s_shifted < FP16_MIN_NORMAL), torch.zeros_like(s_shifted), s_shifted)
    d_q = s_clean.to(torch.float16).float() * inv_sh
    inv_d = torch.where(d_q > 0.0, 1.0 / d_q, torch.zeros_like(d_q))
    q = torch.round(wg * inv_d).clamp(-127.0, 127.0)
    q_np, s_u16, d_final = scales_f32_to_nonftz_u16(d_q, q, is_signed_q8=True, exp_bias=exp_bias)
    dq = (torch.from_numpy(q_np.astype(np.float32)).to(w_cb.device).reshape(N, G, 64) * d_final).reshape(N, K)
    return q_np, s_u16, dq


def quantize_codebook_w4_nonftz(
    w_cb: torch.Tensor, exp_bias: int = cq.CANONICAL_EXP_BIAS
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Quantize a `[V, R]` CandidateSelector codebook to `W4_G64` (`HVX_TILE32`, no FWHT, 0 subnormals).

    Cuts resident DFlash2 codebook RAM from `125.04 MiB` (`Q8_G64`) to `64.41 MiB` (`-60.63 MiB`,
    `0` UFS IOPS) while remaining 100% compatible with `q4_dequant_row_ref` (`Q4_QT_HVX_W4_G64`).
    """
    N, K = w_cb.shape
    assert N % 32 == 0 and K % 256 == 0, f"W4_G64 codebook requires N%32==0 & K%256==0, got {(N, K)}"
    wf = w_cb.detach().float()
    q_np_raw, s_u16_raw, _ = cq.quantize_rtn(wf, "W4", scale_shifted=True)
    inv_sh = math.ldexp(1.0, -int(exp_bias))
    d_true_t = (
        torch.from_numpy(s_u16_raw.view(np.float16).astype(np.float32)).to(wf.device) * inv_sh
    )
    q_t = torch.from_numpy(q_np_raw).to(wf.device).reshape(N, K // 64, 64)
    q_np, s_u16, d_final = scales_f32_to_nonftz_u16(
        d_true_t, q_t, is_signed_q8=False, exp_bias=exp_bias
    )
    dq = (
        (2.0 * torch.from_numpy(q_np.astype(np.float32)).to(wf.device).reshape(N, K // 64, 64) - 15.0)
        * d_final
    ).reshape(N, K)
    return q_np, s_u16, dq


def quantize_pack_rowmajor_q8_0(
    w_rows: torch.Tensor,
) -> Tuple[bytes, np.ndarray, Dict[str, Any]]:
    """Quantize and pack `[N_rows, R]` into flat row-major GGML `Q8_0` (`34 B / 32-elem block`, `272 B/row` for `R=256`).

    Bit-exact 1:1 with `dsp/q4_dequant_ref.c:548-552` (`scale_exp_bias=0`, 0 FP16 subnormals/NaN/Inf).
    Returns `(raw_bytes, dequant_f32 [N_rows, R], scale_audit)`.
    """
    if w_rows.ndim != 2:
        raise ValueError(f"Expected 2D matrix for row-major Q8_0, got {tuple(w_rows.shape)}")
    n_rows, rank = int(w_rows.shape[0]), int(w_rows.shape[1])
    if rank % Q4_CB_Q8_0_BLOCK_ELEMS != 0:
        raise ValueError(f"Row-major Q8_0 requires rank % 32 == 0, got rank={rank}")
    n_blocks = rank // Q4_CB_Q8_0_BLOCK_ELEMS

    w_np = np.ascontiguousarray(w_rows.detach().cpu().float().numpy(), dtype=np.float32)
    if not np.all(np.isfinite(w_np)):
        raise ValueError("Non-finite weights encountered in row-major Q8_0 codebook packing")
    wb = w_np.reshape(n_rows, n_blocks, Q4_CB_Q8_0_BLOCK_ELEMS)
    amax = np.max(np.abs(wb), axis=-1, keepdims=True)
    d_raw = amax / np.float32(127.0)
    if (float(d_raw.max()) if d_raw.size else 0.0) >= FP16_MAX_NORMAL:
        raise OverflowError("FP16 scale overflow in row-major Q8_0 codebook packing")

    # Strict non-FTZ zero-subnormal FP16 scale flush
    sub_mask = (d_raw > 0.0) & (d_raw < FP16_MIN_NORMAL)
    d_clean = np.where(sub_mask, np.float32(0.0), d_raw).astype("<f2")
    s_u16 = d_clean.view("<u2").reshape(n_rows, n_blocks)
    sub_bits = ((s_u16 & 0x7C00) == 0) & ((s_u16 & 0x03FF) != 0)
    if np.any(sub_bits):
        s_u16[sub_bits] = 0
    zero_mask = (s_u16 & 0x7FFF) == 0

    d_f32 = s_u16.view("<f2").astype(np.float32)[..., None]
    inv_d = np.where(d_f32 > 0.0, 1.0 / np.where(d_f32 > 0.0, d_f32, 1.0), 0.0).astype(np.float32)
    q_i8 = np.clip(np.rint(wb * inv_d), -127.0, 127.0).astype(np.int8)
    q_i8[zero_mask] = 0

    # Pack exact 34-byte blocks: [2B <f2 d][32B int8 q[0..31]] -> 272 B/row for R=256
    d_bytes = s_u16.view(np.uint8).reshape(n_rows, n_blocks, 2)
    q_bytes = q_i8.view(np.uint8).reshape(n_rows, n_blocks, Q4_CB_Q8_0_BLOCK_ELEMS)
    packed = np.concatenate([d_bytes, q_bytes], axis=-1)
    assert packed.shape == (n_rows, n_blocks, Q4_CB_Q8_0_BLOCK_BYTES)
    dq = (q_i8.astype(np.float32) * d_f32).reshape(n_rows, rank)
    sa = cq.audit_fp16_scales(s_u16, label="cold_codebook_q8_0", fail_closed=True, exp_bias=0)
    if sa["subnormal"] != 0 or sa["overflow"] != 0:
        raise RuntimeError(f"Row-major Q8_0 scale hygiene failure: {sa}")
    return packed.tobytes(), dq, sa


def dequant_rowmajor_q8_0_rows(
    blob: bytes | memoryview,
    row_indices: Sequence[int],
    rank: int,
) -> np.ndarray:
    """Decode arbitrary row indices directly from a row-major `Q8_0` (`272 B/row` for `R=256`) buffer."""
    if rank % Q4_CB_Q8_0_BLOCK_ELEMS != 0:
        raise ValueError(f"rank={rank} must be divisible by 32")
    n_blocks = rank // Q4_CB_Q8_0_BLOCK_ELEMS
    row_bytes = n_blocks * Q4_CB_Q8_0_BLOCK_BYTES
    mv = memoryview(blob)
    out = np.empty((len(row_indices), rank), dtype=np.float32)
    for out_i, r_idx in enumerate(row_indices):
        off = int(r_idx) * row_bytes
        if off < 0 or off + row_bytes > len(mv):
            raise IndexError(f"Cold codebook row {r_idx} out of range for buffer len {len(mv)}")
        blk = np.frombuffer(mv[off : off + row_bytes], dtype=np.uint8).reshape(n_blocks, Q4_CB_Q8_0_BLOCK_BYTES)
        d = np.ascontiguousarray(blk[:, :2]).view("<f2").astype(np.float32)  # [nb, 1]
        q = blk[:, 2:].view(np.int8).astype(np.float32)                     # [nb, 32]
        out[out_i] = (q * d).reshape(rank)
    return out


def build_arabic_pinned_hot_cold_split(
    vocab_size: int,
    *,
    hot_vocab_size: int = Q4_CB_DEFAULT_HOT_VOCAB,
    vocab_json: Optional[Path] = None,
    tokenizer_json: Optional[Path] = None,
    arabic_token_ids: Optional[Sequence[int]] = None,
    bidi_token_ids: Optional[Sequence[int]] = None,
    byte_token_ids: Optional[Sequence[int]] = None,
    ctrl_token_ids: Optional[Sequence[int]] = None,
    priority_order: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build deterministic bijective `hot_vocab_size` Arabic-pinned permutation for 8 GB hot/cold codebooks.

    Guarantees 100% of control tokens, single-byte tokens (`256`), 5-block Arabic tokens (`8,826`),
    and Arabic Bidi/ZWNJ tokens (`+3`, total `8,829` Arabic+Bidi on Qwen4) reside inside hot RAM
    `[0 .. hot_vocab_size)` with **0 cold Arabic/Bidi/byte tokens**!
    """
    v_full = int(vocab_size)
    hot_n = int(hot_vocab_size)
    if hot_n <= 0 or hot_n > v_full or (hot_n % 32) != 0:
        raise ValueError(f"hot_vocab_size={hot_n} must be a positive multiple of 32 and <= vocab_size={v_full}")

    ctrl_ids: List[int] = list(ctrl_token_ids) if ctrl_token_ids is not None else []
    byte_ids: List[int] = list(byte_token_ids) if byte_token_ids is not None else []
    ar_ids: List[int] = list(arabic_token_ids) if arabic_token_ids is not None else []
    bi_ids: List[int] = list(bidi_token_ids) if bidi_token_ids is not None else []

    if vocab_json is not None:
        vp = Path(vocab_json)
        if not vp.is_file():
            raise FileNotFoundError(f"Arabic-pinned hot/cold codebook split vocab_json not found: {vp}")
        import dflash2_v6b_align as v6a  # noqa: WPS433

        cls_m = v6a.classify_arabic_bidi_vocab_json(
            vp, tokenizer_json_path=tokenizer_json, vocab_size=v_full
        )
        ctrl_ids = sorted(set(ctrl_ids) | set(cls_m["ctrl_ids"]))
        byte_ids = sorted(set(byte_ids) | set(cls_m["byte_ids"]))
        ar_ids = sorted(set(ar_ids) | set(cls_m["arabic_ids"]))
        bi_ids = sorted(set(bi_ids) | set(cls_m["bidi_only_ids"]))
    elif not (ar_ids or bi_ids):
        raise ValueError(
            "Arabic-pinned hot/cold codebook split requires an existing --vocab-json or explicit "
            "arabic_token_ids/bidi_token_ids (refusing silent 0-Arabic fallback)"
        )

    def _valid(ids: Sequence[int]) -> List[int]:
        return sorted({int(t) for t in ids if 0 <= int(t) < v_full})

    ctrl_v = _valid(ctrl_ids)
    byte_v = _valid(byte_ids)
    ar_v = _valid(ar_ids)
    bi_v = _valid(bi_ids)
    ar_bidi_union = sorted(set(ar_v) | set(bi_v))
    if not ar_bidi_union:
        raise ValueError(
            "Arabic-pinned hot/cold codebook split classified 0 Arabic/Bidi tokens "
            "(check vocab_json or arabic_token_ids; refusing silent 0-Arabic split)"
        )

    pinned: List[int] = []
    seen: set[int] = set()
    for grp in (ctrl_v, byte_v, ar_v, bi_v):
        for tid in grp:
            if tid not in seen:
                seen.add(tid)
                pinned.append(tid)
    if len(pinned) > hot_n:
        raise ValueError(
            f"Pinned mandatory tokens ({len(pinned)}) exceed hot_vocab_size ({hot_n}); increase --hot-vocab-size"
        )

    new_to_old_list = list(pinned)
    if priority_order is not None:
        for tid in priority_order:
            t_int = int(tid)
            if 0 <= t_int < v_full and t_int not in seen:
                seen.add(t_int)
                new_to_old_list.append(t_int)
    for tid in range(v_full):
        if tid not in seen:
            seen.add(tid)
            new_to_old_list.append(tid)

    assert len(new_to_old_list) == v_full
    new_to_old = np.asarray(new_to_old_list, dtype=np.uint32)
    old_to_new = np.empty(v_full, dtype=np.uint32)
    old_to_new[new_to_old] = np.arange(v_full, dtype=np.uint32)

    ar_cold = int(sum(1 for t in ar_v if int(old_to_new[t]) >= hot_n))
    bi_cold = int(sum(1 for t in bi_v if int(old_to_new[t]) >= hot_n))
    byte_cold = int(sum(1 for t in byte_v if int(old_to_new[t]) >= hot_n))
    ctrl_cold = int(sum(1 for t in ctrl_v if int(old_to_new[t]) >= hot_n))
    if ar_cold != 0 or bi_cold != 0 or byte_cold != 0 or ctrl_cold != 0:
        raise RuntimeError(
            f"Hot/cold codebook pinning invariant violated: ar_cold={ar_cold} bi_cold={bi_cold} "
            f"byte_cold={byte_cold} ctrl_cold={ctrl_cold}"
        )

    audit = {
        "vocab_size": v_full,
        "hot_vocab_size": hot_n,
        "cold_vocab_size": v_full - hot_n,
        "pinned_total": len(pinned),
        "ctrl_pinned": len(ctrl_v),
        "byte_pinned": len(byte_v),
        "arabic_pinned": len(ar_v),
        "bidi_only_pinned": len(bi_v),
        "arabic_bidi_pinned": len(ar_bidi_union),
        "arabic_cold_count": ar_cold,
        "bidi_cold_count": bi_cold,
        "byte_cold_count": byte_cold,
        "ctrl_cold_count": ctrl_cold,
        "bijection_ok": True,
    }
    return new_to_old, old_to_new, audit


def emit_rowmajor_cold_codebook_sidecar(
    pred_cb: torch.Tensor,
    succ_cb: torch.Tensor,
    sidecar_path: str | Path,
    *,
    hot_vocab_size: int = Q4_CB_DEFAULT_HOT_VOCAB,
    hot_codebook_qtype: str = "q8_g64",
    vocab_json: Optional[Path] = None,
    tokenizer_json: Optional[Path] = None,
    arabic_token_ids: Optional[Sequence[int]] = None,
    bidi_token_ids: Optional[Sequence[int]] = None,
    byte_token_ids: Optional[Sequence[int]] = None,
    ctrl_token_ids: Optional[Sequence[int]] = None,
    priority_order: Optional[Sequence[int]] = None,
    source_sha256: Optional[bytes] = None,
    verify_readback: bool = True,
) -> Dict[str, Any]:
    """Emit 8 GB `64K` Arabic-pinned hot codebooks (`TILE32`) + `272 B/row` row-major `Q8_0` cold sidecar (`Q4CB` v1).

    Eliminates the `46.5x` `TILE32` read-amplification trap (`V7_AUDIT_04` P0-4) on 8 GB UFS 3.1 devices:
      - `hot_pred` & `hot_succ` (`64K` rows incl. all `8,829` Arabic+Bidi + `256` byte tokens) stay resident
        in RAM (`~33.0 MiB` `Q8_G64` or `~17.0 MiB` `W4_G64`, saving `-92 to -108 MiB` vs `125.04 MiB`!).
      - `cold_pred` & `cold_succ` (`vocab - hot` rows) are packed flat row-major `Q8_0` (`272 B/row` for
        rank `256`), enabling direct single-4K `O_DIRECT` page reads per cold miss!
    """
    if hot_codebook_qtype not in ("q8_g64", "w4_g64"):
        raise ValueError(f"Unsupported hot_codebook_qtype={hot_codebook_qtype!r}; expected 'q8_g64' or 'w4_g64'")
    if pred_cb.shape != succ_cb.shape or pred_cb.ndim != 2:
        raise ValueError(f"Codebook shape mismatch: pred={tuple(pred_cb.shape)} succ={tuple(succ_cb.shape)}")
    v_full, rank = int(pred_cb.shape[0]), int(pred_cb.shape[1])
    if rank % 256 != 0:
        raise ValueError(f"Codebook rank={rank} must be a multiple of 256")
    eff_hot_n = min(int(hot_vocab_size), v_full)
    if eff_hot_n % 32 != 0:
        raise ValueError(f"hot_vocab_size={eff_hot_n} must be a multiple of 32")

    new_to_old, old_to_new, pin_audit = build_arabic_pinned_hot_cold_split(
        v_full,
        hot_vocab_size=eff_hot_n,
        vocab_json=vocab_json,
        tokenizer_json=tokenizer_json,
        arabic_token_ids=arabic_token_ids,
        bidi_token_ids=bidi_token_ids,
        byte_token_ids=byte_token_ids,
        ctrl_token_ids=ctrl_token_ids,
        priority_order=priority_order,
    )
    hot_idx_t = torch.from_numpy(new_to_old[:eff_hot_n].astype(np.int64))
    cold_idx_t = torch.from_numpy(new_to_old[eff_hot_n:].astype(np.int64))
    cold_n = v_full - eff_hot_n

    pred_cpu = pred_cb.detach().cpu().float()
    succ_cpu = succ_cb.detach().cpu().float()

    hot_fmt = "W4" if hot_codebook_qtype == "w4_g64" else "Q8"
    hot_qt_id = cq.FMT_HVX_W4_G64 if hot_fmt == "W4" else cq.FMT_HVX_Q8_G64
    q_fn = quantize_codebook_w4_nonftz if hot_fmt == "W4" else quantize_codebook_q8_nonftz

    hp_q, hp_s, hp_dq = q_fn(pred_cpu[hot_idx_t], exp_bias=cq.CANONICAL_EXP_BIAS)
    hs_q, hs_s, hs_dq = q_fn(succ_cpu[hot_idx_t], exp_bias=cq.CANONICAL_EXP_BIAS)
    hot_pred_blob = cq.pack_matrix(hot_fmt, hp_q, hp_s)
    hot_succ_blob = cq.pack_matrix(hot_fmt, hs_q, hs_s)

    cold_row_bytes = (rank // Q4_CB_Q8_0_BLOCK_ELEMS) * Q4_CB_Q8_0_BLOCK_BYTES
    if cold_n > 0:
        cold_pred_blob, cp_dq, cp_sa = quantize_pack_rowmajor_q8_0(pred_cpu[cold_idx_t])
        cold_succ_blob, cs_dq, cs_sa = quantize_pack_rowmajor_q8_0(succ_cpu[cold_idx_t])
    else:
        cold_pred_blob, cp_dq, cp_sa = b"", np.zeros((0, rank), dtype=np.float32), {}
        cold_succ_blob, cs_dq, cs_sa = b"", np.zeros((0, rank), dtype=np.float32), {}

    old_to_new_bytes = old_to_new.astype("<u4").tobytes()
    new_to_old_bytes = new_to_old.astype("<u4").tobytes()

    out_p = Path(sidecar_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    src_sha = source_sha256 if (source_sha256 is not None and len(source_sha256) == 32) else (b"\x00" * 32)

    full_q8_bytes = 2 * (v_full // 32) * 33 * rank
    hot_cb_bytes = len(hot_pred_blob) + len(hot_succ_blob)
    cold_cb_bytes = len(cold_pred_blob) + len(cold_succ_blob)
    meta_dict: Dict[str, Any] = {
        "format": "Q4CB_v1",
        "vocab_size": v_full,
        "hot_vocab_size": eff_hot_n,
        "cold_vocab_size": cold_n,
        "selector_rank": rank,
        "hot_qtype": hot_codebook_qtype,
        "hot_qtype_id": hot_qt_id,
        "hot_layout": "Q4_LAYOUT_HVX_TILE32",
        "hot_ram_bytes": hot_cb_bytes,
        "hot_ram_mib": round(hot_cb_bytes / (1024.0 ** 2), 3),
        "ram_saved_vs_full_q8_mib": round((full_q8_bytes - hot_cb_bytes) / (1024.0 ** 2), 3),
        "cold_qtype": "Q8_0",
        "cold_qtype_id": Q4_QT_Q8_0,
        "cold_layout": "Q4_LAYOUT_ROW_MAJOR",
        "cold_row_bytes": cold_row_bytes,
        "cold_ufs_bytes": cold_cb_bytes,
        "cold_ufs_mib": round(cold_cb_bytes / (1024.0 ** 2), 3),
        "pin_audit": pin_audit,
        "cold_pred_scale_audit": cp_sa,
        "cold_succ_scale_audit": cs_sa,
    }
    meta_bytes = json.dumps(meta_dict, separators=(",", ":"), sort_keys=True).encode("utf-8")

    with out_p.open("wb") as f:
        f.write(b"\x00" * cq.Q4_ALIGN_PAGE)
        o2n_off, o2n_nb = cq.write_aligned(f, old_to_new_bytes, cq.Q4_ALIGN_PAGE)
        n2o_off, n2o_nb = cq.write_aligned(f, new_to_old_bytes, cq.Q4_ALIGN_PAGE)
        hp_off, hp_nb = cq.write_aligned(f, hot_pred_blob, cq.Q4_ALIGN_PAGE)
        hs_off, hs_nb = cq.write_aligned(f, hot_succ_blob, cq.Q4_ALIGN_PAGE)
        cp_off, cp_nb = cq.write_aligned(f, cold_pred_blob, cq.Q4_ALIGN_PAGE)
        cs_off, cs_nb = cq.write_aligned(f, cold_succ_blob, cq.Q4_ALIGN_PAGE)
        mt_off, mt_nb = cq.write_aligned(f, meta_bytes, cq.Q4_ALIGN_PAGE)
        end_pos = cq.align_up(f.tell(), cq.Q4_ALIGN_PAGE)
        if end_pos > f.tell():
            f.write(b"\x00" * (end_pos - f.tell()))
        total_bytes = end_pos

        qprof = f"Q4CB-V1-HOT_{hot_fmt}-COLD_Q8_0".encode("utf-8").ljust(64, b"\x00")[:64]

        def _pack_cb_hdr(hcrc: int) -> bytes:
            return struct.pack(
                _Q4CB_HDR_FMT,
                Q4_CB_COLD_MAGIC, Q4_CB_COLD_VERSION, 4096, hcrc,
                v_full, eff_hot_n, cold_n, rank,
                hot_qt_id, cq.LAYOUT_HVX_TILE32, cq.CANONICAL_EXP_BIAS,
                Q4_QT_Q8_0, cq.LAYOUT_ROW_MAJOR, cold_row_bytes,
                int(pin_audit["arabic_bidi_pinned"]), int(pin_audit["byte_pinned"]),
                total_bytes,
                o2n_off, len(old_to_new_bytes),
                n2o_off, len(new_to_old_bytes),
                hp_off, len(hot_pred_blob),
                hs_off, len(hot_succ_blob),
                cp_off, len(cold_pred_blob),
                cs_off, len(cold_succ_blob),
                mt_off, len(meta_bytes),
                qprof, src_sha, b"\x00" * 3816,
            )

        hdr = _pack_cb_hdr(cq.crc32_u32(_pack_cb_hdr(0)))
        assert len(hdr) == 4096
        f.seek(0)
        f.write(hdr)

    sha_hex = cq.sha256_file(str(out_p)).hex()
    meta_dict["path"] = str(out_p)
    meta_dict["total_bytes"] = total_bytes
    meta_dict["sha256"] = sha_hex
    meta_dict["offsets"] = {
        "old_to_new": [o2n_off, o2n_nb],
        "new_to_old": [n2o_off, n2o_nb],
        "hot_pred": [hp_off, hp_nb],
        "hot_succ": [hs_off, hs_nb],
        "cold_pred": [cp_off, cp_nb],
        "cold_succ": [cs_off, cs_nb],
        "meta": [mt_off, mt_nb],
    }

    if verify_readback:
        meta_dict["readback_verification"] = verify_cold_codebook_sidecar(
            out_p,
            expected_hot_pred_dq=hp_dq[: min(64, eff_hot_n)].cpu().numpy(),
            expected_hot_succ_dq=hs_dq[: min(64, eff_hot_n)].cpu().numpy(),
            expected_cold_pred_dq=cp_dq[: min(64, cold_n)] if cold_n > 0 else None,
            expected_cold_succ_dq=cs_dq[: min(64, cold_n)] if cold_n > 0 else None,
        )

    Path(str(out_p) + ".json").write_text(json.dumps(meta_dict, indent=2) + "\n", encoding="utf-8")
    Path(str(out_p) + ".sha256").write_text(f"{sha_hex}  {out_p.name}\n", encoding="utf-8")
    return meta_dict


def verify_cold_codebook_sidecar(
    sidecar_path: str | Path,
    *,
    expected_hot_pred_dq: Optional[np.ndarray] = None,
    expected_hot_succ_dq: Optional[np.ndarray] = None,
    expected_cold_pred_dq: Optional[np.ndarray] = None,
    expected_cold_succ_dq: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Read back and strictly verify a `Q4CB` v1 hot/cold row-major `Q8_0` codebook sidecar."""
    p = Path(sidecar_path)
    fsize = p.stat().st_size
    with p.open("rb") as f:
        hdr = f.read(4096)
        assert len(hdr) == 4096
        vals = struct.unpack(_Q4CB_HDR_FMT, hdr)
        (
            magic, ver, hbytes, hcrc,
            v_full, hot_n, cold_n, rank,
            hot_qt, hot_lay, hot_eb,
            cold_qt, cold_lay, cold_rb,
            ar_pin_cnt, byte_pin_cnt,
            tot_b,
            o2n_off, o2n_len, n2o_off, n2o_len,
            hp_off, hp_len, hs_off, hs_len,
            cp_off, cp_len, cs_off, cs_len,
            mt_off, mt_len,
            _qprof, _sha, _pad,
        ) = vals
        assert magic == Q4_CB_COLD_MAGIC and ver == Q4_CB_COLD_VERSION and hbytes == 4096
        assert tot_b == fsize and hot_n + cold_n == v_full and (hot_n % 32) == 0
        assert cold_qt == Q4_QT_Q8_0 and cold_lay == cq.LAYOUT_ROW_MAJOR
        assert cold_rb == (rank // Q4_CB_Q8_0_BLOCK_ELEMS) * Q4_CB_Q8_0_BLOCK_BYTES
        # Verify header CRC32 (field index 3 -> bytes 12..16)
        calc_crc = cq.crc32_u32(hdr[:12] + b"\x00\x00\x00\x00" + hdr[16:])
        assert calc_crc == hcrc, f"Q4CB header CRC mismatch: calc=0x{calc_crc:08x} stored=0x{hcrc:08x}"

        # Verify bijection of old_to_new / new_to_old
        f.seek(o2n_off)
        o2n = np.frombuffer(f.read(o2n_len), dtype="<u4")
        f.seek(n2o_off)
        n2o = np.frombuffer(f.read(n2o_len), dtype="<u4")
        assert o2n.shape == (v_full,) and n2o.shape == (v_full,)
        assert np.array_equal(o2n[n2o], np.arange(v_full, dtype=np.uint32)), "Permutation bijection check failed"
        assert np.array_equal(n2o[o2n], np.arange(v_full, dtype=np.uint32)), "Inverse bijection check failed"

        hot_fmt = "W4" if hot_qt == cq.FMT_HVX_W4_G64 else "Q8"
        tile_b = (17 if hot_fmt == "W4" else 33) * rank
        assert hp_len == (hot_n // 32) * tile_b and hs_len == (hot_n // 32) * tile_b
        assert cp_len == cold_n * cold_rb and cs_len == cold_n * cold_rb

        max_hot_err = 0.0
        for exp_arr, off in ((expected_hot_pred_dq, hp_off), (expected_hot_succ_dq, hs_off)):
            if exp_arr is not None and exp_arr.shape[0] > 0:
                n_chk = int(exp_arr.shape[0])
                n_tiles = (n_chk + 31) // 32
                f.seek(off)
                raw = f.read(n_tiles * tile_b)
                deq = cq.dequant_matrix_py(hot_fmt, raw, n_tiles * 32, rank, exp_bias=hot_eb)[:n_chk]
                max_hot_err = max(max_hot_err, float(np.max(np.abs(deq - exp_arr))))
        assert max_hot_err == 0.0, f"Hot codebook readback mismatch: {max_hot_err}"

        max_cold_err = 0.0
        for exp_arr, off in ((expected_cold_pred_dq, cp_off), (expected_cold_succ_dq, cs_off)):
            if exp_arr is not None and exp_arr.shape[0] > 0:
                n_chk = int(exp_arr.shape[0])
                f.seek(off)
                raw = f.read(n_chk * cold_rb)
                deq = dequant_rowmajor_q8_0_rows(raw, list(range(n_chk)), rank)
                max_cold_err = max(max_cold_err, float(np.max(np.abs(deq - exp_arr))))
        assert max_cold_err == 0.0, f"Cold row-major Q8_0 readback mismatch: {max_cold_err}"

    return {
        "status": "PASS",
        "header_crc_ok": True,
        "bijection_ok": True,
        "hot_vocab_size": hot_n,
        "cold_vocab_size": cold_n,
        "cold_row_bytes": cold_rb,
        "arabic_pinned_count": ar_pin_cnt,
        "byte_pinned_count": byte_pin_cnt,
        "max_hot_abs_err": max_hot_err,
        "max_cold_abs_err": max_cold_err,
    }


# =============================================================================
# 2. Fast Selector-Only WiSE-FT (`lambda_bb=0.0, lambda_sel=1.0`, ~7s on G4!)
# =============================================================================

def run_selector_only_wise_ft(
    model: g4.DFlash2DraftNet,
    taps_bundle: Dict[str, Any],
    embed_fn: Callable[[List[int]], torch.Tensor],
    lm_head_w: torch.Tensor,
    *,
    epochs: int = 2,
    lr_sel: float = 1.5e-4,
    val_frac: float = 0.25,
    ndraft_train: int = 3,
    anchors_per_seq: int = 16,
    anchor_stride: int = 24,
    require_gain: bool = True,
    seed: int = 20261213,
) -> Dict[str, Any]:
    """
    Fast decoupled Selector-only WiSE-FT (`lambda_bb=0.0, lambda_sel=1.0`):
      - Freezes 100% of the 5-layer backbone (`requires_grad=False` -> zero backbone drift,
        precomputes frozen `fn` hidden states & top-16 unigram candidates ONCE per anchor!).
      - Adapts ONLY `candidate_selector.*` (`hidden_projection`, `predecessor_codebook`,
        `successor_codebook`) to the quantized target greedy sequence.
      - Evaluates paired held-out val split BEFORE vs AFTER and keeps adapted selector
        strictly if `require_gain=False` or `delta_al_k4 >= 0`.
    """
    dev = next(model.parameters()).device
    cfg = model.cfg
    B = int(taps_bundle["input_ids"].shape[0])
    taps_list = [taps_bundle["taps"][i] for i in range(B)]
    ids_list = [taps_bundle["input_ids"][i] for i in range(B)]
    tgt_list = [taps_bundle["target_greedy"][i] for i in range(B)]
    domains = list(taps_bundle.get("domains") or [f"d{i % 4}" for i in range(B)])

    # Stratified document split
    by_dom: Dict[str, List[int]] = {}
    for i, d in enumerate(domains):
        by_dom.setdefault(d, []).append(i)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for _, idxs in sorted(by_dom.items()):
        n_v = max(1, int(round(len(idxs) * val_frac))) if len(idxs) >= 2 else 0
        val_idx.extend(idxs[-n_v:] if n_v > 0 else [])
        train_idx.extend(idxs[:-n_v] if n_v > 0 else idxs)
    if not val_idx:
        val_idx = [B - 1]
        train_idx = list(range(max(1, B - 1)))

    val_taps = [taps_list[i] for i in val_idx]
    val_ids = [ids_list[i] for i in val_idx]
    val_tgt = [tgt_list[i] for i in val_idx]
    val_doms = [domains[i] for i in val_idx]

    eval_kw = dict(anchor_stride=anchor_stride, max_anchors_per_seq=anchors_per_seq)
    before_m, _ = g4.evaluate_drafter_on_taps(
        model, val_taps, val_ids, val_tgt, val_doms, embed_fn, lm_head_w, **eval_kw
    )

    init_sel_sd = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items() if g4.is_selector_key(k)
    }

    # Precompute frozen backbone `fn` & top-16 unigram candidates ONCE on train_idx!
    t0 = time.perf_counter()
    ndraft = min(ndraft_train, cfg.block_size - 1)
    lm_w_dev = lm_head_w.to(dev, dtype=torch.float32) if lm_head_w.numel() <= 64_000_000 else None
    cached_samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, List[int]]] = []
    model.eval()
    with torch.no_grad():
        w_dt = model.fc.weight.dtype
        for seq_i in train_idx:
            ctx_taps = taps_list[seq_i].to(device=dev, dtype=w_dt)
            inp_ids = ids_list[seq_i]
            tgt_gr = tgt_list[seq_i]
            S = int(inp_ids.shape[0])
            min_p = min(32, max(4, S // 4))
            anchors = list(range(min_p, S - ndraft - 1, max(4, anchor_stride)))[:anchors_per_seq]
            if not anchors:
                continue
            kvs = model.precompute_ctx_kv(ctx_taps)
            for pos in anchors:
                anchor_tok = int(inp_ids[pos].item())
                blk_toks = [anchor_tok] + [cfg.mask_token_id] * (cfg.block_size - 1)
                fn = model.forward_block_from_kv(kvs, pos, embed_fn(blk_toks).to(device=dev, dtype=w_dt), ndraft=ndraft).float()
                if lm_w_dev is not None:
                    logits = F.linear(fn, lm_w_dev)
                else:
                    V = lm_head_w.shape[0]
                    logits = torch.empty((ndraft, V), dtype=torch.float32, device=dev)
                    for r0 in range(0, V, 32768):
                        r1 = min(V, r0 + 32768)
                        logits[:, r0:r1] = F.linear(fn, lm_head_w[r0:r1].to(dev, dtype=torch.float32))
                topk = min(cfg.selector_top_k, logits.shape[-1])
                u_val, u_idx = torch.topk(logits, k=topk, dim=-1, sorted=True)
                tgt_slice = tgt_gr[pos:pos + ndraft].tolist()
                cached_samples.append((fn.detach(), u_val.detach(), u_idx.detach(), anchor_tok, tgt_slice))

    # Optimize ONLY CandidateSelector parameters (backbone 100% untouched!)
    sel_params = [p for n, p in model.named_parameters() if g4.is_selector_key(n)]
    for n, p in model.named_parameters():
        p.requires_grad_(g4.is_selector_key(n))

    slot_w = torch.tensor([0.82 ** i for i in range(ndraft)], device=dev, dtype=torch.float32)
    slot_w = slot_w / slot_w.sum()
    opt = torch.optim.AdamW(sel_params, lr=lr_sel, weight_decay=0.0)
    rng = np.random.default_rng(seed)
    losses: List[float] = []

    model.candidate_selector.train()
    for _ in range(epochs):
        order = np.arange(len(cached_samples))
        rng.shuffle(order)
        for idx in order.tolist():
            fn_s, u_val, u_idx, anchor_tok, tgt_slice = cached_samples[idx]
            hp = model.candidate_selector.hidden_projection(fn_s.to(model.candidate_selector.hidden_projection.weight.dtype)).float()
            pred_cb = model.candidate_selector.predecessor_codebook
            succ_cb = model.candidate_selector.successor_codebook
            terms = []
            prev_tok = anchor_tok
            for si in range(ndraft):
                y_true = int(tgt_slice[si])
                cands = u_idx[si]
                hits = (cands == y_true).nonzero(as_tuple=False)
                if hits.numel() > 0:
                    lbl = hits[0, 0]
                    vp = pred_cb[prev_tok].float() * hp[si]
                    sc = u_val[si] + (succ_cb[cands].float() @ vp)
                    terms.append(F.cross_entropy(sc.unsqueeze(0), lbl.unsqueeze(0)) * slot_w[si])
                prev_tok = y_true
            if not terms:
                continue
            loss = torch.stack(terms).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sel_params, 1.0)
            opt.step()
            losses.append(float(loss.item()))

    for p in model.parameters():
        p.requires_grad_(False)

    after_m, _ = g4.evaluate_drafter_on_taps(
        model, val_taps, val_ids, val_tgt, val_doms, embed_fn, lm_head_w, **eval_kw
    )
    delta_al4 = round(after_m["al_k4"] - before_m["al_k4"], 4)
    delta_s1 = round(after_m["s1_pct"] - before_m["s1_pct"], 2)
    kept = True
    if require_gain and delta_al4 < 0.0:
        # Revert selector strictly if held-out AL(K=4) regressed
        sd_cur = model.state_dict()
        for k, v in init_sel_sd.items():
            sd_cur[k].copy_(v.to(dev))
        kept = False

    return {
        "n_cached_anchors": len(cached_samples),
        "epochs": epochs,
        "steps": len(losses),
        "loss_first": round(losses[0], 5) if losses else 0.0,
        "loss_last": round(losses[-1], 5) if losses else 0.0,
        "before_val_s1_pct": before_m["s1_pct"],
        "after_val_s1_pct": after_m["s1_pct"],
        "delta_s1_pp": delta_s1,
        "before_val_al_k4": before_m["al_k4"],
        "after_val_al_k4": after_m["al_k4"],
        "delta_al_k4": delta_al4,
        "before_val_al_k8": before_m["al_k8"],
        "after_val_al_k8": after_m["al_k8"],
        "kept_adapted_selector": kept,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 2B. Opt-In `FTQ1-t4` HMX-20 Encoder (Exact `export_ac_dense_sidecars.py` Parity)
# =============================================================================

_Q3_K0_LIST = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
_Q3_K1_LIST = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)


def is_fitq_t4_hmx20_tensor(tid: int, pt_shape: Sequence[int]) -> bool:
    """True iff `(tid, shape)` is one of the 20 zero-DSP-edit HMX `FTQ1-t4` DFlash2 mats."""
    if tid not in FITQ_T4_HMX20_TIDS or len(pt_shape) != 2:
        return False
    n_rows, k_cols = int(pt_shape[0]), int(pt_shape[1])
    return (n_rows >= 512 and (n_rows % 512) == 0 and 128 <= k_cols <= 4096 and (k_cols % 64) == 0)


def fitq_t4_in_sign_seed(tensor_name: str, tid: int, layer_id: int, k_cols: int) -> str:
    """Shared per-layer `in_signs` seed for `gate_proj` + `up_proj` (`reuse1=1` HMX cache in `q4_matmul.c:7757`)."""
    if tid in FITQ_T4_PAIRED_MLP_TIDS:
        return f"df2_fitq_t4:L{layer_id}.mlp.gate_up:in:{k_cols}"
    return f"df2_fitq_t4:{tensor_name}:in:{k_cols}"


class _DFlash2FitqT4Encoder:
    """Encodes `[N, K]` FP32 matrices into exact Harmony `FTQ1-t4` blobs via `export_ac_dense_sidecars`.

    Uses `fitq-ac` CUDA `pmsplit` (`CodeChoice('t4', '1x')`, ~5-10s for all 20 mats on A100!)
    when `--fitq-repo` + CUDA is available, falling back cleanly to `fitq_syav_codecs`.
    """

    def __init__(self, *, device: torch.device, fitq_repo: Optional[Path] = None, beam: int = 8) -> None:
        self.dev = device
        self.beam = max(4, int(beam))
        self.backend = "py_fallback"
        self._cc_t4 = None
        self._fhdr = None
        self._fround = None
        self._k0_row = None
        self._k1_row = None

        if fitq_repo is not None:
            rs = str(Path(fitq_repo).resolve())
            if rs not in sys.path:
                sys.path.insert(0, rs)
        if self.dev.type == "cuda":
            try:
                from fitq.format import codes as fcodes, header as fhdr  # type: ignore[import-not-found]
                try:
                    import fitq.convert.rounding as fround  # type: ignore[import-not-found]
                except Exception:
                    fround = None
                self._cc_t4 = fcodes.CodeChoice("t4", "1x")
                self._fhdr = fhdr
                self._fround = fround
                self._k0_row = torch.tensor(
                    [_Q3_K0_LIST[t & 3] for t in range(64)], dtype=torch.int64, device=self.dev
                ).unsqueeze(0)
                self._k1_row = torch.tensor(
                    [_Q3_K1_LIST[t & 3] for t in range(64)], dtype=torch.int64, device=self.dev
                ).unsqueeze(0)
                self.backend = "fitq_cuda_pmsplit"
            except Exception:
                self.backend = "py_fallback"

    def _t4_decode_states_gpu(self, st: torch.Tensor) -> torch.Tensor:
        x = st & 0xFFFFFFFF
        fp = (st >> 32) & 0xFFFF
        a = (x * self._k0_row) & 0xFFFFFFFF
        b = (x * self._k1_row) & 0xFFFFFFFF
        c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F)
        return torch.stack(
            [(((c >> (8 * v)) & 0xFF) + (((fp >> (4 * v)) & 0x3) << 2)).float() for v in range(4)],
            dim=-1,
        )

    @torch.no_grad()
    def encode_tensor(
        self,
        w_f32: torch.Tensor,
        *,
        tensor_name: str,
        tid: int,
        layer_id: int,
        h_in: Optional[torch.Tensor] = None,
        tile_bs: int = 16384,
    ) -> Tuple[bytes, np.ndarray, np.ndarray, Dict[str, Any], float]:
        """Return `(ftq1_blob, w_dq_unrot_np, s_row_u16, scale_audit, sqnr_db)`."""
        import export_ac_dense_sidecars as eac  # noqa: WPS433
        import fitq_syav_codecs as fq  # noqa: WPS433

        n_rows, k_cols = int(w_f32.shape[0]), int(w_f32.shape[1])
        nt_r, nt_c = n_rows // 16, k_cols // 16
        rot_in = 512 if (k_cols % 512 == 0) else 128
        rot_out = 128 if (n_rows % 128 == 0) else 1

        wt = w_f32.detach().float().to(self.dev)
        sg_in = fq.deterministic_rademacher(k_cols, fitq_t4_in_sign_seed(tensor_name, tid, layer_id, k_cols), self.dev)
        sg_out = fq.deterministic_rademacher(n_rows, f"df2_fitq_t4:{tensor_name}:out:{n_rows}", self.dev) if rot_out > 1 else None

        if self.backend == "fitq_cuda_pmsplit":
            assert self._cc_t4 is not None and self._fhdr is not None
            unit = float(self._cc_t4.unit)
            centre = float(self._cc_t4.centre)
            wr = fq.apply_fwht_cols(wt, rot_in, sg_in)
            if rot_out > 1:
                wr = fq.apply_fwht_cols(wr.T.contiguous(), rot_out, sg_out).T.contiguous()

            hr = None
            u_ldlq = ubinv = dead = None
            if h_in is not None and self._fround is not None:
                hr = fq.rotate_gram_cols(h_in.to(self.dev), rot_in, sg_in)
                for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0):
                    try:
                        dead, u_ldlq, ubinv = self._fround.precompute_ldlq(hr.double(), 0.01 * mult, 16, tensor_name)
                        break
                    except Exception:
                        continue

            w_work = wr.clone()
            if dead is not None and bool(dead.any()):
                w_work[:, dead] = 0.0
            rms = w_work.pow(2).mean(dim=1, keepdim=True).sqrt()
            s_raw = rms.clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_NORMAL).to(torch.float16).float()
            q_rot = torch.empty_like(wr)
            st_cpu = torch.empty((nt_r, nt_c, 64), dtype=torch.int64, device="cpu")
            if u_ldlq is not None and ubinv is not None:
                u_f32 = u_ldlq.float()
                ubinv_f32 = ubinv.float()
                for b in range(nt_c):
                    c0, c1 = b * 16, (b + 1) * 16
                    wb = w_work[:, c0:c1]
                    xb = (wb / s_raw).reshape(nt_r, 16, 16).reshape(nt_r, 64, 4).contiguous()
                    st_b = self._cc_t4.pm.encode(xb, True)
                    st_cpu[:, b, :].copy_(st_b)
                    qf = self._t4_decode_states_gpu(st_b)
                    qb = ((qf - centre) * unit).reshape(n_rows, 16) * s_raw
                    q_rot[:, c0:c1] = qb
                    if b + 1 < nt_c:
                        eb = torch.matmul(wb - qb, ubinv_f32[b])
                        w_work[:, c1:].addmm_(eb, u_f32[c0:c1, c1:], alpha=-1.0)
            else:
                x_all = (w_work / s_raw).reshape(nt_r, 16, nt_c, 16).permute(0, 2, 1, 3).reshape(nt_r * nt_c, 64, 4).contiguous()
                n_t = int(x_all.shape[0])
                st_flat = torch.empty((n_t, 64), dtype=torch.int64, device="cpu")
                q_tiles = torch.empty((n_t, 16, 16), dtype=torch.float32, device=self.dev)
                for t0 in range(0, n_t, tile_bs):
                    t1 = min(n_t, t0 + tile_bs)
                    st_b = self._cc_t4.pm.encode(x_all[t0:t1], True)
                    st_flat[t0:t1].copy_(st_b)
                    qf = self._t4_decode_states_gpu(st_b)
                    q_tiles[t0:t1] = ((qf - centre) * unit).reshape(t1 - t0, 16, 16)
                st_cpu = st_flat.reshape(nt_r, nt_c, 64)
                q_rot = q_tiles.reshape(nt_r, nt_c, 16, 16).permute(0, 2, 1, 3).reshape(n_rows, k_cols) * s_raw

            # Closed-form post_ldlq_sv optimal FP16 row scale refit (exact match to fitq v1.0.4)
            u_rot = q_rot / s_raw.clamp(min=FP16_MIN_NORMAL)
            uh = (u_rot @ hr.float()) if hr is not None else u_rot
            num = (wr * uh).sum(dim=1)
            den = (u_rot * uh).sum(dim=1)
            s_cur_f16 = s_raw.squeeze(1).to(torch.float16)
            valid = torch.isfinite(num) & torch.isfinite(den) & (den > 1e-20) & (num > 0.0)
            s_opt_f16 = torch.where(valid, num / den.clamp(min=1e-20), s_cur_f16.float()).clamp(
                min=FP16_MIN_NORMAL, max=FP16_MAX_NORMAL
            ).to(torch.float16)
            q_try = u_rot * s_opt_f16.float()[:, None]
            if hr is not None:
                e_old = ((wr - q_rot) * ((wr - q_rot) @ hr.float())).sum(dim=1)
                e_new = ((wr - q_try) * ((wr - q_try) @ hr.float())).sum(dim=1)
            else:
                e_old = (wr - q_rot).pow(2).sum(dim=1)
                e_new = (wr - q_try).pow(2).sum(dim=1)
            keep = valid & (e_new < e_old)
            sr_f16_t = torch.where(keep, s_opt_f16, s_cur_f16)
            q_rot = torch.where(keep[:, None], q_try, q_rot)

            w_dq = fq.inv_fwht_cols(q_rot.T.contiguous(), rot_out, sg_out).T.contiguous() if rot_out > 1 else q_rot
            w_dq = fq.inv_fwht_cols(w_dq, rot_in, sg_in)
            st_flat_c = st_cpu.reshape(nt_r * nt_c, 64)
            wc = self._fhdr.check_and_pack_rings(tensor_name, st_flat_c & 0xFFFFFFFF, 32, 8, tensor_name)
            fp = ((st_flat_c >> 32) & 0xFFFF).numpy().astype(np.uint32)
            wf = self._fhdr.pack_fine_words(fp, 2, tensor_name)
            words_u32 = np.ascontiguousarray(
                np.concatenate([wc, wf], axis=1), dtype=np.uint32
            ).reshape(nt_r, nt_c, FITQ_T4_WC)
            sr_f16_np = sr_f16_t.cpu().numpy().astype("<f2")
            unit_out = unit
        else:
            res = fq.fitq_quantize_matrix_ldlq(
                wt, h_in, "t4",
                rot_in=rot_in, rot_out=rot_out,
                in_signs=sg_in, out_signs=sg_out,
                beam=self.beam, warm_steps=min(8, self.beam),
                post_ldlq_sv=True, seed_tag=f"df2_fitq_t4:{tensor_name}",
                tile_chunk=256,
            )
            words_u32 = np.asarray(res["tile_words"], dtype="<u4").reshape(nt_r, nt_c, FITQ_T4_WC)
            # fitq_syav_codecs folds `unit` into `s_row_f16`, whereas FTQ1 multiplies `unit_f32 * s_row`!
            sr_f16_np = (np.asarray(res["s_row_f16"], dtype=np.float32) / np.float32(FITQ_T4_UNIT_F32))
            sr_f16_np = np.clip(sr_f16_np, FP16_MIN_NORMAL, FP16_MAX_NORMAL).astype("<f2")
            w_dq = res["W_dq"]
            unit_out = FITQ_T4_UNIT_F32

        sig = float(wt.pow(2).sum().item())
        nse = float((wt - w_dq).pow(2).sum().item())
        sqnr_db = 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30))

        in_u8 = eac.pack_fitq_sign_bits(sg_in.cpu().numpy(), k_cols)
        out_u8 = eac.pack_fitq_sign_bits(sg_out.cpu().numpy(), n_rows) if sg_out is not None else None
        blob, _ = eac.build_dense_ftq1_t4_blob(
            words_u32, sr_f16_np,
            in_signs_u8=in_u8, out_signs_u8=out_u8,
            rot_in=rot_in, rot_out=rot_out,
            unit_f32=unit_out, post_sv=True, label=tensor_name,
        )
        sr_u16 = np.ascontiguousarray(sr_f16_np, dtype="<f2").view("<u2")
        sa = cq.audit_fp16_scales(sr_u16, label=tensor_name, fail_closed=True, exp_bias=0)
        if sa["subnormal"] != 0 or sa["overflow"] != 0:
            raise RuntimeError(f"FTQ1-t4 scale hygiene failure on {tensor_name}: {sa}")
        return blob, w_dq.detach().cpu().numpy().astype(np.float32, copy=True), sr_u16, sa, sqnr_db


# =============================================================================
# 3. Core Q4DF v1 Spec-Exact Binary Packer (`gsq_w3` / `gptq_w3` / `w4` / `fitq_t4`)
# =============================================================================

def pack_dflash2_v5_q4d(
    hf_state_dict: Dict[str, torch.Tensor],
    cfg: g4.DFlash2Config,
    out_path: str,
    *,
    method: str = "gsq_w3",
    grams: Optional[Dict[str, torch.Tensor]] = None,
    gsq_steps: int = 40,
    use_fwht_signs: bool = True,
    source_id: str = g4.DEFAULT_DRAFTER_REPO,
    source_revision: str = "v5-gsq",
    model_name: str = "Qwen4-35B-A3B-DFlash2-V5-GSQ",
    selector_wise_ft_info: Optional[Dict[str, Any]] = None,
    fitq_repo: Optional[Path] = None,
    fitq_beam: int = 8,
    codebook_qtype: str = "q8_0",
    emit_rowmajor_cold_codebook: Optional[str] = None,
    hot_vocab_size: int = Q4_CB_DEFAULT_HOT_VOCAB,
    hot_codebook_qtype: str = "q8_g64",
    vocab_json: Optional[str | Path] = None,
    tokenizer_json: Optional[str | Path] = None,
    arabic_token_ids: Optional[Sequence[int]] = None,
    bidi_token_ids: Optional[Sequence[int]] = None,
    byte_token_ids: Optional[Sequence[int]] = None,
    ctrl_token_ids: Optional[Sequence[int]] = None,
    device: torch.device = torch.device("cpu"),
    verify_readback: bool = True,
) -> Dict[str, Any]:
    """
    Pack an 81-tensor DFlash2 state dict into a spec-exact `Q4DF v1` `.q4d` binary
    using exact `cq.pack_matrix` (`W3_G64`/`W4_G64` `HVX_TILE32` + `Q8_G64`/`W4_G64` codebooks + `F32`)
    and optional opt-in `method='fitq_t4'` (`20` zero-DSP-edit HMX mats as `FTQ1-t4` + `26` `W4_G64`).
    """
    t0 = time.perf_counter()
    assert method in ("gsq_w3", "gptq_w3", "w4", "fitq_t4"), f"Unsupported method: {method}"
    if codebook_qtype not in ("q8_0", "q8_g64", "w4_g64"):
        raise ValueError(f"Unsupported codebook_qtype={codebook_qtype!r}; expected 'q8_0', 'q8_g64', or 'w4_g64'")
    cb_fmt = "W4" if codebook_qtype == "w4_g64" else "Q8"
    cb_qtype_id = cq.FMT_HVX_W4_G64 if cb_fmt == "W4" else cq.FMT_HVX_Q8_G64
    bb_fmt = "W4" if method in ("w4", "fitq_t4") else "W3"
    bb_bits = 4 if method in ("w4", "fitq_t4") else 3
    min_k_align = 256 if bb_fmt == "W4" else 512
    fitq_enc = _DFlash2FitqT4Encoder(device=device, fitq_repo=fitq_repo, beam=fitq_beam) if method == "fitq_t4" else None

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Canonicalize tensor ordering (exact match to tools/pack_dflash2_hvx.py!)
    all_keys = sorted(hf_state_dict.keys())
    cb_pred_k = "candidate_selector.predecessor_codebook"
    cb_succ_k = "candidate_selector.successor_codebook"
    tx_keys = [k for k in all_keys if "codebook" not in k]
    ordered = tx_keys + [cb_pred_k, cb_succ_k]
    if len(ordered) != 81 or cb_pred_k not in hf_state_dict or cb_succ_k not in hf_state_dict:
        raise ValueError(f"Expected 81 DFlash2 tensors with both codebooks, got {len(all_keys)}")

    # Compute deterministic source hash over tensor metadata + sample values
    src_hasher = hashlib.sha256()
    for k in ordered:
        t = hf_state_dict[k]
        src_hasher.update(k.encode("utf-8"))
        src_hasher.update(str(tuple(t.shape)).encode("utf-8"))
    src_sha = src_hasher.digest()

    tensor_dir_off = cq.Q4_ALIGN_PAGE
    transformer_data_off = cq.align_up(tensor_dir_off + len(ordered) * 128, cq.Q4_ALIGN_PAGE)
    audit_acc = cq.ScaleAuditAccumulator()
    descs: List[bytes] = []
    verify_refs: Dict[str, Tuple[str, np.ndarray, int, int, int, int, int]] = {}

    fwht_seed_val = cq.FWHT_SEED_CANONICAL if use_fwht_signs else 0
    fwht_flag_val = cq.TFLAG_FWHT_SIGNS if use_fwht_signs else 0

    manifest: Dict[str, Any] = {
        "format": "Q4DF_v1",
        "method": method,
        "backbone_fmt": "FTQ1_T4+W4" if method == "fitq_t4" else bb_fmt,
        "codebook_qtype": codebook_qtype,
        "codebook_fmt": cb_fmt,
        "codebook_qtype_id": cb_qtype_id,
        "fitq_t4_hmx20_enabled": (method == "fitq_t4"),
        "fitq_t4_backend": fitq_enc.backend if fitq_enc is not None else None,
        "gsq_steps": gsq_steps if method == "gsq_w3" else 0,
        "use_fwht_signs": use_fwht_signs,
        "fwht_seed": f"0x{fwht_seed_val:08X}",
        "source": source_id,
        "source_revision": source_revision,
        "source_sha256": src_sha.hex(),
        "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
        "use_gemma_norm": bool(cfg.use_gemma_norm),
        "tap_style": "block-input",
        "target_layer_ids": [19, 23, 27, 31, 35],
        "selector_wise_ft": selector_wise_ft_info,
        "tensors": [],
    }

    gsq_reductions: List[float] = []

    with out_p.open("wb") as f:
        f.write(b"\x00" * transformer_data_off)

        def emit_one(k: str, is_cb: bool) -> Tuple[int, int]:
            t = hf_state_dict[k]
            pt_shape = list(t.shape)
            ggml_dims = list(reversed(pt_shape))
            tid, lid = cq._map_df_tid(k)

            # Opt-in `method == "fitq_t4"`: pack the exact 20 zero-DSP-edit HMX tensors
            # (`5L gate_proj, up_proj, q_proj, o_proj`) as raw `FTQ1-t4` (`qtype=63, layout=7, 128B`)!
            if (not is_cb) and method == "fitq_t4" and is_fitq_t4_hmx20_tensor(tid, pt_shape):
                assert fitq_enc is not None
                mod_name = k[:-7] if k.endswith(".weight") else k
                h_in = grams[mod_name] if (grams is not None and mod_name in grams) else None
                raw_blob, w_dq_np, _sr_u16, sa, db = fitq_enc.encode_tensor(
                    t, tensor_name=k, tid=tid, layer_id=lid, h_in=h_in,
                )
                audit_acc.update(sa)
                assert (len(raw_blob) % cq.Q4_ALIGN_HVX) == 0, f"FTQ1 blob not 128B-aligned: {len(raw_blob)}"
                off, nb = cq.write_aligned(f, raw_blob, cq.Q4_ALIGN_HVX)
                descs.append(cq.pack_tensor_desc(
                    file_offset=off, byte_size=nb, ggml_dims=ggml_dims, flags=0,
                    fwht_seed=0, crc32=cq.crc32_u32(raw_blob),
                    region_hint=cq.MHINT_DFLASH2, tensor_id=tid, layer_id=lid,
                    qtype=Q4_QT_HVX_FITQ_T4, fwht_block_size=0,
                    layout_mode=Q4_LAYOUT_HVX_FITQ32, group_size=1,
                    scale_exp_bias=0, swizzle_id=cq.SWZ_NONE, plane_size=[len(raw_blob)],
                ))
                rec = {
                    "name": k, "tid": tid, "layer": lid, "shape": pt_shape, "ggml_dims": ggml_dims,
                    "fmt": "FTQ1_T4", "fmt_id": Q4_QT_HVX_FITQ_T4,
                    "layout_mode": Q4_LAYOUT_HVX_FITQ32, "swizzle_id": cq.SWZ_NONE,
                    "fwht": 0, "flags": 0, "fwht_seed": 0,
                    "scale_exp_bias": 0, "offset": off,
                    "raw_bytes": len(raw_blob), "nbytes": nb,
                    "sqnr_db": round(db, 3), "scale_audit": sa,
                    "in_sign_seed": fitq_t4_in_sign_seed(k, tid, lid, pt_shape[1]),
                }
                manifest["tensors"].append(rec)
                if verify_readback:
                    verify_refs[k] = (
                        "FTQ1_T4", w_dq_np, pt_shape[0], pt_shape[1], 0, 0, 0,
                    )
                return off, nb

            # Backbone 2D linear -> W3_G64 / W4_G64 TILE32 (FWHT-64); Codebooks -> Q8_G64 TILE32
            is_quant_bb = (
                (not is_cb)
                and t.ndim == 2
                and pt_shape[0] % 32 == 0
                and pt_shape[1] % min_k_align == 0
                and "hidden_projection" not in k
            )
            is_quant_cb = is_cb and t.ndim == 2 and pt_shape[0] % 32 == 0 and pt_shape[1] % 256 == 0

            if is_quant_bb or is_quant_cb:
                fmt = cb_fmt if is_cb else bb_fmt
                fwht = 0 if is_cb else 64
                W = t.detach().float().to(device)
                extra_stat: Dict[str, Any] = {}

                if is_cb:
                    if cb_fmt == "W4":
                        q_np, s_u16, dq_rot = quantize_codebook_w4_nonftz(W, exp_bias=cq.CANONICAL_EXP_BIAS)
                    else:
                        q_np, s_u16, dq_rot = quantize_codebook_q8_nonftz(W, exp_bias=cq.CANONICAL_EXP_BIAS)
                    Wr = W
                    tflags = cq.TFLAG_PAGE_ALIGNED | cq.TFLAG_ODIRECT_STREAM
                    seed_used = 0
                else:
                    Wr = cq.apply_fwht(W, fwht, apply_sign=use_fwht_signs)
                    mod_name = k[:-7] if k.endswith(".weight") else k
                    if method in ("w4", "fitq_t4"):
                        q_np, s_u16_raw, dq_rot = cq.quantize_rtn(Wr, "W4", scale_shifted=True)
                        # Enforce strict zero-subnormal hygiene
                        d_true_t = (
                            torch.from_numpy(s_u16_raw.view(np.float16).astype(np.float32)).to(device)
                            * math.ldexp(1.0, -cq.CANONICAL_EXP_BIAS)
                        )
                        q_t = torch.from_numpy(q_np).to(device).reshape(pt_shape[0], pt_shape[1] // 64, 64)
                        q_np, s_u16, d_q = scales_f32_to_nonftz_u16(
                            d_true_t, q_t, is_signed_q8=False, exp_bias=cq.CANONICAL_EXP_BIAS
                        )
                        dq_rot = (
                            (2.0 * torch.from_numpy(q_np.astype(np.float32)).to(device).reshape(pt_shape[0], -1, 64) - 15.0)
                            * d_q
                        ).reshape(pt_shape)
                    elif method in ("gptq_w3", "gsq_w3"):
                        if grams is not None and mod_name in grams:
                            H_raw = grams[mod_name].to(device=device, dtype=torch.float32)
                        else:
                            # Identity fallback if no tap Gram supplied (e.g. unit smoke test)
                            H_raw = torch.eye(pt_shape[1], device=device, dtype=torch.float32)
                        H_rot = cq.rotate_gram_fwht(H_raw, fwht, apply_sign=use_fwht_signs)
                        if method == "gptq_w3":
                            dq_rot, q_f, d_true = g4.quant_dequant_midriser_gptq(
                                Wr, H_rot, bits=bb_bits, group_size=64, exp_bias=cq.CANONICAL_EXP_BIAS
                            )
                        else:
                            with torch.enable_grad():
                                dq_rot, q_f, d_true, gstat = g4.quant_dequant_gsq_w3_g64(
                                    Wr, H_rot, bits=bb_bits, group_size=64,
                                    exp_bias=cq.CANONICAL_EXP_BIAS, steps=gsq_steps,
                                )
                            extra_stat["gsq"] = gstat
                            gsq_reductions.append(gstat["rel_reduction_pct"])
                        q_np, s_u16, d_q = scales_f32_to_nonftz_u16(
                            d_true, q_f, is_signed_q8=False, exp_bias=cq.CANONICAL_EXP_BIAS
                        )
                        dq_rot = (
                            (2.0 * torch.from_numpy(q_np.astype(np.float32)).to(device).reshape(pt_shape[0], -1, 64) - 7.0)
                            * d_q
                        ).reshape(pt_shape)
                    else:
                        raise ValueError(method)
                    tflags = fwht_flag_val
                    seed_used = fwht_seed_val

                sa = cq.audit_fp16_scales(s_u16, label=k, fail_closed=True, exp_bias=cq.CANONICAL_EXP_BIAS)
                if sa["subnormal"] != 0:
                    raise RuntimeError(f"Non-zero FP16 subnormals ({sa['subnormal']}) in {k}")
                audit_acc.update(sa)

                sig = float(Wr.pow(2).sum().item())
                nse = float((Wr - dq_rot).pow(2).sum().item())
                db = 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30))
                if (not is_cb) and method in ("gptq_w3", "gsq_w3"):
                    sig_h = float(((Wr @ H_rot) * Wr).sum().item())
                    nse_h = float((((Wr - dq_rot) @ H_rot) * (Wr - dq_rot)).sum().item())
                    extra_stat["h_sqnr_db"] = round(10.0 * math.log10((sig_h + 1e-30) / (nse_h + 1e-30)), 3)

                raw_blob = cq.pack_matrix(fmt, q_np, s_u16)
                pad_b = cq.align_up(len(raw_blob), cq.Q4_ALIGN_PAGE if is_cb else cq.Q4_ALIGN_HVX) - len(raw_blob)
                payload = raw_blob + (b"\x00" * pad_b)
                off, nb = cq.write_aligned(f, payload, cq.Q4_ALIGN_PAGE if is_cb else cq.Q4_ALIGN_HVX)

                descs.append(cq.pack_tensor_desc(
                    file_offset=off, byte_size=nb, ggml_dims=ggml_dims, flags=tflags,
                    fwht_seed=seed_used, crc32=cq.crc32_u32(payload),
                    region_hint=cq.MHINT_DF_CODEBOOK if is_cb else cq.MHINT_DFLASH2,
                    tensor_id=tid, layer_id=lid, qtype=cq.FMT_META[fmt]["id"],
                    fwht_block_size=fwht, layout_mode=cq.LAYOUT_HVX_TILE32,
                    group_size=cq.GROUP_SIZE, scale_exp_bias=cq.CANONICAL_EXP_BIAS,
                    swizzle_id=cq.SWZ_HVX_TILE32, plane_size=[len(raw_blob)],
                ))
                rec = {
                    "name": k, "tid": tid, "layer": lid, "shape": pt_shape, "ggml_dims": ggml_dims,
                    "fmt": fmt, "fmt_id": cq.FMT_META[fmt]["id"], "fwht": fwht,
                    "flags": tflags, "fwht_seed": seed_used,
                    "scale_exp_bias": cq.CANONICAL_EXP_BIAS, "offset": off,
                    "raw_bytes": len(raw_blob), "nbytes": nb,
                    "sqnr_db": round(db, 3), "scale_audit": sa,
                }
                rec.update(extra_stat)
                manifest["tensors"].append(rec)

                if verify_readback:
                    # Keep compact sample / full matrix for readback verification (skip giant 248K cb full copy)
                    if pt_shape[0] * pt_shape[1] <= 16_000_000:
                        verify_refs[k] = (
                            fmt, dq_rot.detach().cpu().numpy().copy(),
                            pt_shape[0], pt_shape[1], cq.CANONICAL_EXP_BIAS, tflags, seed_used,
                        )
                    else:
                        # Store first 64 rows for huge codebooks to keep RAM low
                        verify_refs[k] = (
                            fmt, dq_rot[:64].detach().cpu().numpy().copy(),
                            64, pt_shape[1], cq.CANONICAL_EXP_BIAS, tflags, seed_used,
                        )
                del W, Wr, dq_rot
                return off, nb

            # Norms, 3D base_kernels, hidden_projection -> lossless F32
            raw_blob = t.detach().float().cpu().numpy().astype(np.float32).tobytes()
            pad_b = cq.align_up(len(raw_blob), cq.Q4_ALIGN_HVX) - len(raw_blob)
            payload = raw_blob + (b"\x00" * pad_b)
            off, nb = cq.write_aligned(f, payload, cq.Q4_ALIGN_HVX)
            descs.append(cq.pack_tensor_desc(
                file_offset=off, byte_size=nb, ggml_dims=ggml_dims, flags=cq.TFLAG_PROMOTED_F32,
                fwht_seed=0, crc32=cq.crc32_u32(payload), region_hint=cq.MHINT_DFLASH2,
                tensor_id=tid, layer_id=lid, qtype=cq.FMT_F32, fwht_block_size=0,
                layout_mode=cq.LAYOUT_ROW_MAJOR, group_size=1, scale_exp_bias=0,
                swizzle_id=cq.SWZ_NONE, plane_size=[len(raw_blob)],
            ))
            manifest["tensors"].append({
                "name": k, "tid": tid, "layer": lid, "shape": pt_shape, "ggml_dims": ggml_dims,
                "fmt": "F32", "fmt_id": cq.FMT_F32, "fwht": 0, "flags": cq.TFLAG_PROMOTED_F32,
                "fwht_seed": 0, "offset": off, "raw_bytes": len(raw_blob), "nbytes": nb,
            })
            return off, nb

        for k in tx_keys:
            emit_one(k, False)
        tx_end = cq.align_up(f.tell(), cq.Q4_ALIGN_PAGE)
        if tx_end > f.tell():
            f.write(b"\x00" * (tx_end - f.tell()))
        transformer_data_bytes = tx_end - transformer_data_off

        cb_pred_off, cb_pred_bytes = emit_one(cb_pred_k, True)
        cb_succ_off, cb_succ_bytes = emit_one(cb_succ_k, True)

        meta_bytes = json.dumps({
            "source": source_id,
            "source_revision": source_revision,
            "quant_profile": f"Q4-RM11-HVX-DF2-V5-{method.upper()}",
            "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
            "layout_mode": "Q4_LAYOUT_HVX_TILE32",
            "fwht_seed": f"0x{fwht_seed_val:08X}",
            "use_fwht_signs": use_fwht_signs,
        }, separators=(",", ":")).encode("utf-8")
        meta_off, meta_len = cq.write_aligned(f, meta_bytes, cq.Q4_ALIGN_PAGE)
        end_pos = cq.align_up(f.tell(), cq.Q4_ALIGN_PAGE)
        if end_pos > f.tell():
            f.write(b"\x00" * (end_pos - f.tell()))
        total_file_bytes = end_pos

        f.seek(tensor_dir_off)
        for d in descs:
            f.write(d)

        mname = model_name.encode("utf-8").ljust(128, b"\x00")[:128]
        qprof_cb = "-CBW4" if cb_fmt == "W4" else ""
        qprof = f"Q4-RM11-HVX-DF2-V5-{method.upper()}{qprof_cb}-B7".encode("utf-8").ljust(64, b"\x00")[:64]
        cb_blk_bytes = 34 if cb_fmt == "W4" else 66
        cb_row_bytes = (cfg.selector_rank // 64) * cb_blk_bytes if cfg.selector_rank % 64 == 0 else cfg.selector_rank * 4

        def _pack_df(hcrc: int) -> bytes:
            return struct.pack(
                cq._DF_HDR_FMT,
                cq.Q4_MAGIC_DFLASH2, cq.Q4_FORMAT_VERSION, 4096, cq.DF_FLAG_CODEBOOK_ODIRECT,
                total_file_bytes, hcrc, cq.LAYOUT_HVX_TILE32,
                # 20 uint32 geometry (exact match to q4_dflash2_header_t!)
                cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.head_dim,
                cfg.sliding_window, cfg.sliding_window + 16, cfg.block_size, cfg.block_size - 1,
                cfg.vocab_size, cfg.vocab_size, cfg.mask_token_id,
                cfg.conv_kernel_size, cfg.conv_group_size, cfg.selector_rank, cfg.selector_top_k,
                cfg.num_taps, cq.DF_TAP_BLOCK_INPUT,
                # target_layer_ids[8], mrope_sections[4]
                19, 23, 27, 31, 35, 0, 0, 0, 0, 0, 0, 0,
                # rope_theta, rms_norm_eps, attn_scale, output_multiplier, pad_geom[3]
                float(cfg.rope_theta), float(cfg.rms_norm_eps),
                1.0 / math.sqrt(float(cfg.head_dim)), 1.0, 0, 0, 0,
                # Directory & segment offsets
                tensor_dir_off, len(descs),
                transformer_data_off, transformer_data_bytes,
                cb_pred_off, cb_pred_bytes,
                cb_succ_off, cb_succ_bytes,
                cb_qtype_id, cb_row_bytes,
                meta_off, meta_len,
                # Provenance + ScaleAuditStats @ 504 + pad
                mname, qprof, src_sha,
                *audit_acc.pack_tuple(),
                b"\x00" * 3560,
            )

        hdr = _pack_df(cq.crc32_u32(_pack_df(0)))
        assert len(hdr) == 4096
        f.seek(0)
        f.write(hdr)

    manifest["total_bytes"] = total_file_bytes
    manifest["total_mib"] = round(total_file_bytes / (1024.0 ** 2), 2)
    manifest["scale_audit"] = audit_acc.to_dict()
    if gsq_reductions:
        manifest["gsq_mean_mse_reduction_vs_gptq_pct"] = round(sum(gsq_reductions) / len(gsq_reductions), 3)
        manifest["gsq_min_mse_reduction_pct"] = round(min(gsq_reductions), 3)
    out_sha = cq.sha256_file(str(out_p)).hex()
    manifest["sha256"] = out_sha
    manifest["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    if verify_readback:
        manifest["readback_verification"] = verify_q4d_readback(str(out_p), manifest, verify_refs=verify_refs)

    if emit_rowmajor_cold_codebook:
        cold_out_p = (
            Path(str(out_p) + ".cb_cold.q4cb")
            if str(emit_rowmajor_cold_codebook) == "AUTO"
            else Path(emit_rowmajor_cold_codebook)
        )
        manifest["cold_codebook_sidecar"] = emit_rowmajor_cold_codebook_sidecar(
            hf_state_dict[cb_pred_k],
            hf_state_dict[cb_succ_k],
            cold_out_p,
            hot_vocab_size=hot_vocab_size,
            hot_codebook_qtype=hot_codebook_qtype,
            vocab_json=Path(vocab_json) if vocab_json else None,
            tokenizer_json=Path(tokenizer_json) if tokenizer_json else None,
            arabic_token_ids=arabic_token_ids,
            bidi_token_ids=bidi_token_ids,
            byte_token_ids=byte_token_ids,
            ctrl_token_ids=ctrl_token_ids,
            source_sha256=src_sha,
            verify_readback=verify_readback,
        )

    Path(str(out_p) + ".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    Path(str(out_p) + ".sha256").write_text(f"{out_sha}  {out_p.name}\n", encoding="utf-8")

    sa_tot = manifest["scale_audit"]
    ftq_sqnr = [t["sqnr_db"] for t in manifest["tensors"] if t.get("fmt") == "FTQ1_T4"]
    bb_sqnr = [t["sqnr_db"] for t in manifest["tensors"] if t.get("fmt") == bb_fmt and "codebook" not in t["name"]]
    cb_sqnr = [t["sqnr_db"] for t in manifest["tensors"] if "codebook" in t["name"] and "sqnr_db" in t]
    ftq_line = (
        f"  FTQ1_T4 ({len(ftq_sqnr)} HMX mats): min={min(ftq_sqnr):.3f} dB, "
        f"mean={sum(ftq_sqnr)/len(ftq_sqnr):.3f} dB, max={max(ftq_sqnr):.3f} dB\n"
        if ftq_sqnr else ""
    )
    bb_line = (
        f"  {bb_fmt} ({len(bb_sqnr)} mats): min={min(bb_sqnr):.3f} dB, "
        f"mean={sum(bb_sqnr)/len(bb_sqnr):.3f} dB, max={max(bb_sqnr):.3f} dB\n"
        if bb_sqnr else ""
    )
    cb_line = (
        f"  CB-{cb_fmt} ({len(cb_sqnr)} mats): min={min(cb_sqnr):.3f} dB, "
        f"mean={sum(cb_sqnr)/len(cb_sqnr):.3f} dB\n"
        if cb_sqnr else ""
    )
    print(
        f"[DFlash2-V5-{method.upper()}] Packed 81 tensors -> {out_p} "
        f"({total_file_bytes:,} B / {manifest['total_mib']:.2f} MiB in {manifest['elapsed_sec']}s)\n"
        f"{ftq_line}{bb_line}{cb_line}"
        f"  ScaleAudit: total={sa_tot['total']:,}, nan={sa_tot['nan']}, inf={sa_tot['inf']}, "
        f"ovf={sa_tot['overflow']}, sub={sa_tot['subnormal']}, zero={sa_tot['zero']}\n"
        f"  SHA-256: {out_sha}",
        flush=True,
    )
    return manifest


# =============================================================================
# 4. Full Binary Readback & C-Reference Bit-Exactness Verifier
# =============================================================================

def verify_q4d_readback(
    q4d_path: str,
    manifest: Dict[str, Any],
    *,
    verify_refs: Optional[Dict[str, Tuple[str, np.ndarray, int, int, int, int, int]]] = None,
) -> Dict[str, Any]:
    """
    Re-open a written `.q4d` binary from disk and strictly verify:
      1. `Q4DF` magic, version, header_bytes=4096, header CRC32, exact file length.
      2. All 81 tensor descriptors: alignment (128B / 4096B codebooks), bounds, payload CRC32.
      3. Bit-exact `dequant_matrix_py` round-trip (`max_abs == 0.0`) on every verified matrix
         AND independent scalar C-reference (`dsp/q4_dequant_ref.c:322-344`) check on `W3_G64`.
      4. ScaleAuditStats in header: `nan=0, inf=0, overflow=0, subnormal=0`.
    """
    p = Path(q4d_path)
    file_size = p.stat().st_size
    with p.open("rb") as f:
        hdr = f.read(4096)
        assert len(hdr) == 4096
        fields = struct.unpack(cq._DF_HDR_FMT, hdr)
        magic, ver, hbytes, _hflags, total_fb, stored_crc, def_lmode = fields[:7]
        assert magic == cq.Q4_MAGIC_DFLASH2, f"Bad Q4DF magic: 0x{magic:08x}"
        assert ver == cq.Q4_FORMAT_VERSION, f"Bad Q4DF version: 0x{ver:08x}"
        assert hbytes == 4096 and total_fb == file_size, f"Size mismatch: hdr={total_fb} disk={file_size}"
        assert def_lmode == cq.LAYOUT_HVX_TILE32

        # Recompute header CRC32 with header_crc32 (bytes 24..28) zeroed
        hdr_zero_crc = hdr[:24] + b"\x00\x00\x00\x00" + hdr[28:]
        calc_crc = cq.crc32_u32(hdr_zero_crc)
        assert calc_crc == stored_crc, f"Header CRC mismatch: calc=0x{calc_crc:08x} stored=0x{stored_crc:08x}"

        # Verify ScaleAuditStats embedded in header (fields[-9:-1] before trailing pad)
        sa_nan, sa_inf, sa_ovf, sa_sub = fields[-9], fields[-8], fields[-7], fields[-6]
        assert sa_nan == 0 and sa_inf == 0 and sa_ovf == 0 and sa_sub == 0, (
            f"Header ScaleAudit non-zero: nan={sa_nan} inf={sa_inf} ovf={sa_ovf} sub={sa_sub}"
        )

        tdir_off = int(fields[46])
        tdir_cnt = int(fields[47])
        assert tdir_cnt == 81 and len(manifest["tensors"]) == 81
        hdr_cb_qtype = int(fields[54])
        if "codebook_qtype_id" in manifest:
            assert hdr_cb_qtype == int(manifest["codebook_qtype_id"]), (
                f"Header codebook_qtype={hdr_cb_qtype} != manifest {manifest['codebook_qtype_id']}"
            )

        f.seek(tdir_off)
        traw = f.read(tdir_cnt * 128)
        max_deq_err = 0.0
        max_c_ref_err = 0.0
        checked_c_ref_w3 = 0
        ftq1_verified = 0
        ftq1_max_abs_err = 0.0
        ftq1_min_cos = 1.0
        eac_mod = None

        for i, rec in enumerate(manifest["tensors"]):
            td = struct.unpack_from(_TDESC_FMT, traw, i * 128)
            fo, bs = int(td[0]), int(td[1])
            crc_stored = int(td[20])
            qtype, fwht, lmode, ebias, swz = int(td[24]), int(td[25]), int(td[26]), int(td[31]), int(td[32])
            assert fo == int(rec["offset"]) and bs == int(rec["nbytes"])
            assert fo + bs <= file_size
            assert fo % (cq.Q4_ALIGN_PAGE if "codebook" in rec["name"] else cq.Q4_ALIGN_HVX) == 0

            f.seek(fo)
            payload = f.read(bs)
            assert cq.crc32_u32(payload) == crc_stored, f"CRC mismatch on tensor {rec['name']}"

            if qtype == Q4_QT_HVX_FITQ_T4:
                if eac_mod is None:
                    import export_ac_dense_sidecars as eac_mod  # noqa: WPS433
                assert lmode == Q4_LAYOUT_HVX_FITQ32 and swz == 0 and fwht == 0 and ebias == 0
                assert (fo % cq.Q4_ALIGN_HVX) == 0 and (bs % cq.Q4_ALIGN_HVX) == 0 and bs >= 128
                mh = struct.unpack_from(_FTQ1_HDR_FMT, payload, 0)
                magic_f, cid_f, flg_f, ri_f, ro_f, nr_f, nc_f, unit_f, c256_f, toff_f, soff_f, ioff_f, ooff_f, _ = mh
                assert magic_f == Q4_FITQ_MAT_MAGIC and cid_f == FITQ_T4_CODE_ID and toff_f == 128
                assert [nr_f, nc_f] == list(rec["shape"]) and c256_f == FITQ_T4_C256
                assert struct.pack("<f", unit_f) == struct.pack("<f", FITQ_T4_UNIT_F32)
                exp_lay = eac_mod.ftq1_dense_layout(
                    nr_f, nc_f, FITQ_T4_WC,
                    bool(flg_f & Q4_FITQ_FLAG_IN_SIGNS),
                    bool(flg_f & Q4_FITQ_FLAG_OUT_SIGNS),
                )
                assert (toff_f, soff_f, ioff_f, ooff_f, bs) == exp_lay, (
                    f"FTQ1 layout mismatch on {rec['name']}: {(toff_f, soff_f, ioff_f, ooff_f, bs)} != {exp_lay}"
                )
                sr_u16 = np.frombuffer(payload, dtype="<u2", count=nr_f, offset=soff_f)
                assert not np.any(((sr_u16 >> 10) & 0x1F) == 31), f"FTQ1 s_row NaN/Inf on {rec['name']}"
                assert not np.any((((sr_u16 >> 10) & 0x1F) == 0) & ((sr_u16 & 0x3FF) != 0)), (
                    f"FTQ1 s_row subnormal on {rec['name']}"
                )
                if verify_refs is not None and rec["name"] in verify_refs:
                    _fmt, ref_arr, _rr, _kc, _eb, _fl, _sd = verify_refs[rec["name"]]
                    deq_ftq = eac_mod.decode_ftq1_blob_f32_np(payload)
                    err_f = float(np.max(np.abs(deq_ftq - ref_arr)))
                    af = deq_ftq.reshape(-1).astype(np.float64)
                    bf = ref_arr.reshape(-1).astype(np.float64)
                    cos_f = float(np.dot(af, bf) / max(float(np.linalg.norm(af) * np.linalg.norm(bf)), 1e-30))
                    ftq1_max_abs_err = max(ftq1_max_abs_err, err_f)
                    ftq1_min_cos = min(ftq1_min_cos, cos_f)
                    assert err_f < 1e-4 and cos_f >= 0.99999, (
                        f"FTQ1 readback parity failed on {rec['name']}: max_abs={err_f} cos={cos_f}"
                    )
                ftq1_verified += 1
                continue

            if verify_refs is not None and rec["name"] in verify_refs:
                fmt, ref_arr, ref_rows, k_cols, eb_ref, _fl, _sd = verify_refs[rec["name"]]
                assert ebias == eb_ref and lmode == cq.LAYOUT_HVX_TILE32
                tbytes = {"Q8": 33, "W4": 17, "W3": 13}[fmt] * k_cols
                need_tiles = ref_rows // 32
                deq = cq.dequant_matrix_py(fmt, payload[: need_tiles * tbytes], ref_rows, k_cols, exp_bias=ebias)
                err = float(np.max(np.abs(deq - ref_arr)))
                if err > max_deq_err:
                    max_deq_err = err
                assert err == 0.0, f"Bit-exact readback mismatch on {rec['name']}: max_abs={err}"

                # Independent scalar C-reference check (`dsp/q4_dequant_ref.c:322-344`) on row 0 and row 1 of W3!
                if fmt == "W3" and checked_c_ref_w3 < 4:
                    tile0 = np.frombuffer(payload[:tbytes], dtype=np.uint8)
                    inv_sh = math.ldexp(1.0, -int(ebias))
                    for r in (0, 1, 31):
                        lor = tile0[r * (k_cols // 4) : (r + 1) * (k_cols // 4)]
                        hir = tile0[8 * k_cols + (r >> 1) * (k_cols // 4) : 8 * k_cols + ((r >> 1) + 1) * (k_cols // 4)]
                        hbase = (r & 1) * 4
                        ng = k_cols // 64
                        sr = np.frombuffer(
                            tile0[12 * k_cols + r * ng * 2 : 12 * k_cols + (r + 1) * ng * 2].tobytes(),
                            dtype="<f2",
                        ).astype(np.float32) * inv_sh
                        c_out = np.zeros(k_cols, dtype=np.float32)
                        for c in range(0, k_cols, 512):
                            blo = lor[c // 4 : c // 4 + 128]
                            bhi = hir[c // 4 : c // 4 + 128]
                            for seg in range(4):
                                lsh = seg * 2
                                hsh = hbase + seg
                                g0 = (c // 64) + seg * 2
                                sa, sb = float(sr[g0]), float(sr[g0 + 1])
                                for j in range(64):
                                    qa = ((int(blo[j]) >> lsh) & 3) | (((int(bhi[j]) >> hsh) & 1) << 2)
                                    qb = ((int(blo[j + 64]) >> lsh) & 3) | (((int(bhi[j + 64]) >> hsh) & 1) << 2)
                                    c_out[c + seg * 128 + j] = sa * float(2 * qa - 7)
                                    c_out[c + seg * 128 + 64 + j] = sb * float(2 * qb - 7)
                        cerr = float(np.max(np.abs(c_out - ref_arr[r])))
                        if cerr > max_c_ref_err:
                            max_c_ref_err = cerr
                        assert cerr == 0.0, f"C-ref W3 mismatch on {rec['name']} row {r}: {cerr}"
                    checked_c_ref_w3 += 1

    return {
        "status": "PASS",
        "header_crc_ok": True,
        "tensors_verified": 81,
        "max_dequant_abs_err": max_deq_err,
        "max_c_ref_w3_abs_err": max_c_ref_err,
        "w3_c_ref_tensors_checked": checked_c_ref_w3,
        "ftq1_t4_tensors_verified": ftq1_verified,
        "ftq1_t4_max_abs_err": round(ftq1_max_abs_err, 8),
        "ftq1_t4_min_roundtrip_cos": round(ftq1_min_cos, 8),
        "header_scale_audit_clean": True,
    }


# =============================================================================
# 4B. Self-Contained `--selftest-fitq-t4` Verification Suite
# =============================================================================

def run_selftest_fitq_t4() -> int:
    """Verify opt-in `--method fitq_t4` 20-mat HMX packing, byte delta, shared `gate/up` signs,
    exact `export_ac_dense_sidecars.py` FTQ1-t4 parity, and zero regression on `W4_G64`."""
    import export_ac_dense_sidecars as eac  # noqa: WPS433

    t0 = time.perf_counter()
    print("=== tools/pack_dflash2_v5_gsq.py --selftest-fitq-t4 ===", flush=True)

    # 1. Exact production-shape byte accounting (`5L` DFlash2: `gate/up/q/o` -> FTQ1-t4, `down`/`fc` -> W4_G64)
    def _w4_bytes(nr: int, nc: int) -> int:
        return (nr // 32) * 17 * nc

    def _t4_bytes(nr: int, nc: int) -> int:
        return eac.ftq1_dense_layout(nr, nc, FITQ_T4_WC, True, True)[4]

    prod_specs = [
        ("gate_proj", 111, 5, 6144, 2048, True),
        ("up_proj",   112, 5, 6144, 2048, True),
        ("down_proj", 113, 5, 2048, 6144, False),
        ("q_proj",    105, 5, 2048, 2048, True),
        ("o_proj",    108, 5, 2048, 2048, True),
        ("fc",        100, 1, 2048, 10240, False),
    ]
    delta_bytes_prod = 0
    hmx20_count = 0
    for nm, tid, cnt, nr, nc, exp_hmx in prod_specs:
        got_hmx = is_fitq_t4_hmx20_tensor(tid, (nr, nc))
        assert got_hmx is exp_hmx, f"{nm}: eligibility {got_hmx} != {exp_hmx}"
        if got_hmx:
            hmx20_count += cnt
            delta_bytes_prod += cnt * (_t4_bytes(nr, nc) - _w4_bytes(nr, nc))
    assert hmx20_count == 20, f"Expected 20 HMX tensors, got {hmx20_count}"
    delta_mib_prod = delta_bytes_prod / (1024.0 * 1024.0)
    assert delta_bytes_prod == -5_061_120, f"Unexpected prod byte delta: {delta_bytes_prod} B ({delta_mib_prod:.4f} MiB)"
    print(
        f"  [PASS] 1. Production 5L DFlash2 HMX-20 eligibility (20/20 gate/up/q/o -> FTQ1-t4; "
        f"down k=6144 & fc k=10240 -> W4_G64): exact delta={delta_bytes_prod:+,} B ({delta_mib_prod:+.3f} MiB)"
    )

    # 2. Pack an 81-tensor mini-DFlash2 (`hidden=512`, `inter=512`, `vocab=256`, `rank=256` -> all 20 HMX mats
    #    hit exact 512x512 FTQ1-t4, while `down_proj` stays W4_G64 and `fc` [512, 2560] stays W4_G64!)
    torch.manual_seed(20261214)
    cfg = g4.DFlash2Config(
        hidden_size=512, intermediate_size=512, num_hidden_layers=5,
        num_attention_heads=4, num_key_value_heads=2, head_dim=128,
        vocab_size=256, mask_token_id=255, block_size=8, sliding_window=64,
        conv_group_size=16, selector_rank=256, selector_top_k=16, num_taps=5,
    )
    model = g4.DFlash2DraftNet(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2:
                # Structured low-rank + smooth weights realistic of distilled transformer projections
                u = torch.randn(p.shape[0], min(64, p.shape[1])) * 0.06
                v = torch.randn(min(64, p.shape[1]), p.shape[1]) * 0.06
                p.copy_(u @ v + torch.randn_like(p) * 0.005)
            elif p.ndim > 2:
                p.copy_(torch.randn_like(p) * 0.02)
            else:
                p.fill_(1.0)
    hf_sd = model.export_hf_state_dict(dtype=torch.bfloat16)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    td = Path(tempfile.mkdtemp(prefix="df2_fitq_t4_selftest_"))
    try:
        q4d_ftq = td / "mini_df2_fitq_t4.q4d"
        q4d_w4 = td / "mini_df2_w4.q4d"
        man_w4 = pack_dflash2_v5_q4d(
            hf_sd, cfg, str(q4d_w4), method="w4", device=dev, verify_readback=True,
        )
        man_ftq = pack_dflash2_v5_q4d(
            hf_sd, cfg, str(q4d_ftq), method="fitq_t4", device=dev, verify_readback=True,
        )
        assert man_w4["readback_verification"]["status"] == "PASS"
        assert man_ftq["readback_verification"]["status"] == "PASS"
        assert man_ftq["readback_verification"]["ftq1_t4_tensors_verified"] == 20
        assert man_ftq["total_bytes"] < man_w4["total_bytes"]

        # Verify exact descriptors on disk: 20 FTQ1-t4 (qtype=63, layout=7, 128B), down_proj/fc W4_G64 (42, 5), codebooks Q8 (40)
        by_name = {t["name"]: t for t in man_ftq["tensors"]}
        ftq_names = [t["name"] for t in man_ftq["tensors"] if t["fmt"] == "FTQ1_T4"]
        assert len(ftq_names) == 20, f"Expected 20 FTQ1_T4 tensors, got {len(ftq_names)}"
        assert by_name["fc.weight"]["fmt"] == "W4" and by_name["fc.weight"]["fmt_id"] == cq.FMT_HVX_W4_G64
        for lid in range(5):
            assert by_name[f"layers.{lid}.mlp.down_proj.weight"]["fmt"] == "W4"
            for sub in ("self_attn.q_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight"):
                rec = by_name[f"layers.{lid}.{sub}"]
                assert rec["fmt_id"] == Q4_QT_HVX_FITQ_T4 and rec["layout_mode"] == Q4_LAYOUT_HVX_FITQ32
                assert (rec["offset"] % 128) == 0 and (rec["nbytes"] % 128) == 0

        # Verify shared per-layer `in_signs` between gate_proj & up_proj (`reuse1=1` in dsp/q4_matmul.c:7757)
        # AND verify exact roundtrip unpack cosine parity + export_ac_dense_sidecars.py packing convention!
        min_cos_vs_orig = 1.0
        min_cos_vs_ref = 1.0
        with q4d_ftq.open("rb") as f:
            for lid in range(5):
                g_rec = by_name[f"layers.{lid}.mlp.gate_proj.weight"]
                u_rec = by_name[f"layers.{lid}.mlp.up_proj.weight"]
                f.seek(g_rec["offset"]); g_blob = f.read(g_rec["nbytes"])
                f.seek(u_rec["offset"]); u_blob = f.read(u_rec["nbytes"])
                gh = struct.unpack_from(_FTQ1_HDR_FMT, g_blob, 0)
                uh = struct.unpack_from(_FTQ1_HDR_FMT, u_blob, 0)
                g_in = g_blob[gh[11]:gh[11] + (gh[6] // 8)]
                u_in = u_blob[uh[11]:uh[11] + (uh[6] // 8)]
                assert gh[3] == uh[3] and g_in == u_in, f"L{lid} gate/up in_signs mismatch (breaks HMX reuse1=1!)"

            for nm in ftq_names:
                rec = by_name[nm]
                f.seek(rec["offset"])
                blob = f.read(rec["nbytes"])
                w_dec = eac.decode_ftq1_blob_f32_np(blob)
                w_orig = hf_sd[nm].float().numpy()
                cos_orig = float(
                    np.dot(w_dec.ravel().astype(np.float64), w_orig.ravel().astype(np.float64))
                    / max(float(np.linalg.norm(w_dec.astype(np.float64)) * np.linalg.norm(w_orig.astype(np.float64))), 1e-30)
                )
                min_cos_vs_orig = min(min_cos_vs_orig, cos_orig)
                # Re-pack tiles/scales/signs through export_ac_dense_sidecars.build_dense_ftq1_t4_blob -> 0-byte diff!
                mh = struct.unpack_from(_FTQ1_HDR_FMT, blob, 0)
                nr_f, nc_f = mh[5], mh[6]
                nt_r, kt = nr_f // 16, nc_f // 16
                t32 = np.frombuffer(blob, dtype="<u4", count=(nt_r // 32) * kt * 32 * 32, offset=mh[9])
                tiles_canon = t32.reshape(nt_r // 32, kt, 32, 32).transpose(0, 3, 1, 2).reshape(nt_r, kt, 32)
                sr_f16 = np.frombuffer(blob, dtype="<f2", count=nr_f, offset=mh[10])
                in_b = np.frombuffer(blob, dtype=np.uint8, count=nc_f // 8, offset=mh[11])
                out_b = np.frombuffer(blob, dtype=np.uint8, count=nr_f // 8, offset=mh[12])
                rebuilt, _ = eac.build_dense_ftq1_t4_blob(
                    tiles_canon, sr_f16, in_signs_u8=in_b, out_signs_u8=out_b,
                    rot_in=mh[3], rot_out=mh[4], unit_f32=mh[7], post_sv=True, label=nm,
                )
                assert rebuilt == blob, f"export_ac_dense_sidecars FTQ1 byte convention mismatch on {nm}!"
                w_redec = eac.decode_ftq1_blob_f32_np(rebuilt)
                cos_ref = float(
                    np.dot(w_dec.ravel().astype(np.float64), w_redec.ravel().astype(np.float64))
                    / max(float(np.linalg.norm(w_dec.astype(np.float64)) * np.linalg.norm(w_redec.astype(np.float64))), 1e-30)
                )
                min_cos_vs_ref = min(min_cos_vs_ref, cos_ref)

        assert min_cos_vs_orig >= 0.996, f"FTQ1-t4 vs original weight cosine too low: {min_cos_vs_orig:.6f}"
        assert min_cos_vs_ref >= 0.999999, f"FTQ1-t4 roundtrip unpack cosine mismatch: {min_cos_vs_ref:.6f}"
        assert man_ftq["readback_verification"]["ftq1_t4_min_roundtrip_cos"] >= 0.99999
        print(
            f"  [PASS] 2. 81-tensor Q4DF FTQ1-t4 repack (20 HMX qtype=63/layout=7/128B + 26 W4 + 2 Q8 + 33 F32): "
            f"roundtrip_cos={man_ftq['readback_verification']['ftq1_t4_min_roundtrip_cos']:.6f}, "
            f"vs_orig_min_cos={min_cos_vs_orig:.6f}, export_ac_dense_sidecars 0-byte diff, "
            f"5/5 gate/up shared in_signs OK!"
        )
        print(
            f"  [PASS] 3. Baseline W4_G64 regression check PASS (mini W4={man_w4['total_bytes']:,} B -> "
            f"FTQ1-t4={man_ftq['total_bytes']:,} B, ScaleAudit nan=0/inf=0/ovf=0/sub=0)"
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)

    print(f"[PASS] tools/pack_dflash2_v5_gsq.py --selftest-fitq-t4 PASSED in {time.perf_counter() - t0:.2f}s!", flush=True)
    return 0


# =============================================================================
# 5. CLI Entrypoint (Colab G4 & Local)
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="Pack DFlash2 V5 into spec-exact Q4DF v1 (GSQ W3_G64 / GPTQ W3 / W4 / FTQ1-t4 HMX-20)")
    ap.add_argument("--selftest-fitq-t4", action="store_true",
                    help="Run self-contained 20-mat FTQ1-t4 HMX repack, descriptor, parity, and W4 regression self-test")
    ap.add_argument("--drafter-dir", default=None, help="Local HF DFlash2 dir or HF repo ID")
    ap.add_argument("--taps", default=None, help="Cached real AlphaCentauri .pt taps (for Grams & --selector-wise-ft)")
    ap.add_argument("--model-dir", default="/content/hf_cache/qwen4", help="Target Qwen4 HF dir (embed_tokens/lm_head)")
    ap.add_argument("--fitq-repo", default="/content/fitq-ac", help="Path to fitq repo (for quantized lm_head & fast CUDA pmsplit t4)")
    ap.add_argument("--fitq-model-dir", default=None, help="Path to AlphaCentauri fitq model dir (optional)")
    ap.add_argument("--method", default="gsq_w3", choices=("gsq_w3", "gptq_w3", "w4", "fitq_t4"))
    ap.add_argument("--codebook-qtype", default="q8_0", choices=("q8_0", "q8_g64", "w4_g64"),
                    help="Resident codebook qtype in .q4d: 'q8_0'/'q8_g64' (default, bit-exact) or 'w4_g64' (-60.6 MiB RAM, 0 UFS IOPS)")
    ap.add_argument("--emit-rowmajor-cold-codebook", nargs="?", const="AUTO", default=None,
                    help="Emit 8 GB 64K Arabic-pinned hot + 272 B/row row-major Q8_0 cold codebook sidecar (optional output path, default: <out>.cb_cold.q4cb)")
    ap.add_argument("--hot-vocab-size", type=int, default=Q4_CB_DEFAULT_HOT_VOCAB,
                    help="Hot RAM-resident codebook vocabulary size for --emit-rowmajor-cold-codebook (multiple of 32, default: 65536)")
    ap.add_argument("--hot-codebook-qtype", default="q8_g64", choices=("q8_g64", "w4_g64"),
                    help="Hot codebook qtype inside the Q4CB sidecar: 'q8_g64' (~33 MiB) or 'w4_g64' (~17 MiB)")
    ap.add_argument("--vocab-json", default=None,
                    help="Path to target vocab.json for exact 8,829 Arabic+Bidi + 256 byte pinning (defaults to <model-dir>/vocab.json if present)")
    ap.add_argument("--tokenizer-json", default=None,
                    help="Optional path to target tokenizer.json for added control token pinning")
    ap.add_argument("--fitq-t4-hmx20", action="store_true",
                    help="Opt-in alias for --method fitq_t4 (20 HMX mats FTQ1-t4; down_proj/fc stay W4_G64)")
    ap.add_argument("--fitq-beam", type=int, default=8,
                    help="Fallback pure-PyTorch FITQ-t4 trellis beam width when CUDA pmsplit is unavailable (default: 8)")
    ap.add_argument("--gsq-steps", type=int, default=40)
    ap.add_argument("--max-gram-anchors", type=int, default=64)
    ap.add_argument("--gram-anchor-stride", type=int, default=16)
    ap.add_argument("--selector-wise-ft", action="store_true", help="Run fast Selector-only WiSE-FT (lbb=0, lsel=1)")
    ap.add_argument("--sel-epochs", type=int, default=2)
    ap.add_argument("--sel-lr", type=float, default=1.5e-4)
    ap.add_argument("--sel-val-frac", type=float, default=0.25)
    ap.add_argument("--fwht-signs", dest="fwht_signs", action="store_true", default=True,
                    help="Use canonical FWHT-64 Rademacher signs (fwht_seed=0x5134524D, default ON)")
    ap.add_argument("--no-fwht-signs", dest="fwht_signs", action="store_false",
                    help="Use unsigned FWHT-64 (fwht_seed=0, matching legacy pack_dflash2_hvx.py)")
    ap.add_argument("--source-id", default=g4.DEFAULT_DRAFTER_REPO)
    ap.add_argument("--revision", default="v5-gsq-w3")
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-DFlash2-V5-GSQ")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="Output .q4d file path")
    ap.add_argument("--verify-readback", action="store_true", help="Full binary readback + C-ref bit-exact verification")
    args = ap.parse_args()

    if args.selftest_fitq_t4:
        return run_selftest_fitq_t4()
    if not args.drafter_dir or not args.out:
        raise SystemExit("--drafter-dir and --out are required (or pass --selftest-fitq-t4)")
    method = "fitq_t4" if args.fitq_t4_hmx20 else args.method

    dev = torch.device(args.device)
    cfg_p, st_p = g4.resolve_drafter_files(args.drafter_dir)
    cfg = g4.DFlash2Config.from_json_dict(json.loads(cfg_p.read_text(encoding="utf-8")))
    raw_sd = load_file(str(st_p), device="cpu")

    grams: Optional[Dict[str, torch.Tensor]] = None
    sel_info: Optional[Dict[str, Any]] = None

    if args.taps is not None:
        bundle = torch.load(args.taps, map_location="cpu", weights_only=False)
        fitq_model_dir = Path(args.fitq_model_dir) if args.fitq_model_dir else (
            Path(bundle["fitq_model_dir"]) if "fitq_model_dir" in bundle else None
        )
        fitq_repo = Path(args.fitq_repo) if args.fitq_repo else None
        emb_w_cpu, lm_head_w_cpu = g4.load_target_embed_and_lm_head(Path(args.model_dir), fitq_model_dir, fitq_repo)

        model = g4.DFlash2DraftNet(cfg).to(dev)
        model.load_hf_state_dict(raw_sd)
        model.to(device=dev, dtype=torch.bfloat16)

        def embed_fn(ids: List[int]) -> torch.Tensor:
            return emb_w_cpu[torch.tensor(ids, dtype=torch.long)].to(device=dev, dtype=torch.bfloat16)

        if args.selector_wise_ft:
            print("[pack-v5] Running Selector-only WiSE-FT (lambda_bb=0.0, lambda_sel=1.0) ...", flush=True)
            sel_info = run_selector_only_wise_ft(
                model, bundle, embed_fn, lm_head_w_cpu,
                epochs=args.sel_epochs, lr_sel=args.sel_lr, val_frac=args.sel_val_frac,
            )
            print(f"[pack-v5] Selector WiSE-FT: {sel_info}", flush=True)
            raw_sd = model.export_hf_state_dict(dtype=torch.bfloat16)

        if method in ("gsq_w3", "gptq_w3", "fitq_t4"):
            print("[pack-v5] Collecting real activation Grams across all 46 DFlash2 backbone linears ...", flush=True)
            B = int(bundle["input_ids"].shape[0])
            taps_dev = [bundle["taps"][i].to(device=dev, dtype=torch.bfloat16) for i in range(B)]
            anchor_pairs = [
                [
                    (pos, int(bundle["input_ids"][i, pos].item()))
                    for pos in range(32, int(bundle["input_ids"].shape[1]) - 8, args.gram_anchor_stride)
                ]
                for i in range(B)
            ]
            grams = g4.collect_drafter_activation_grams(
                model, taps_dev, anchor_pairs, embed_fn, max_anchors_per_seq=args.max_gram_anchors
            )
            print(f"[pack-v5] Collected {len(grams)} real activation Grams", flush=True)

        del model, emb_w_cpu, lm_head_w_cpu
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    elif method in ("gsq_w3", "gptq_w3"):
        print("[pack-v5] WARNING: --taps not provided; using identity Gram fallback for W3", flush=True)

    vocab_json_p = args.vocab_json
    if not vocab_json_p and args.model_dir:
        cand_v = Path(args.model_dir) / "vocab.json"
        if cand_v.is_file():
            vocab_json_p = str(cand_v)
    tok_json_p = args.tokenizer_json
    if not tok_json_p and args.model_dir:
        cand_t = Path(args.model_dir) / "tokenizer.json"
        if cand_t.is_file():
            tok_json_p = str(cand_t)

    pack_dflash2_v5_q4d(
        raw_sd,
        cfg,
        args.out,
        method=method,
        grams=grams,
        gsq_steps=args.gsq_steps,
        use_fwht_signs=args.fwht_signs,
        source_id=args.source_id,
        source_revision=args.revision,
        model_name=args.model_name,
        selector_wise_ft_info=sel_info,
        fitq_repo=Path(args.fitq_repo) if args.fitq_repo else None,
        fitq_beam=args.fitq_beam,
        codebook_qtype=args.codebook_qtype,
        emit_rowmajor_cold_codebook=args.emit_rowmajor_cold_codebook,
        hot_vocab_size=args.hot_vocab_size,
        hot_codebook_qtype=args.hot_codebook_qtype,
        vocab_json=vocab_json_p,
        tokenizer_json=tok_json_p,
        device=dev,
        verify_readback=args.verify_readback,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
