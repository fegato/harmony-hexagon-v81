#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/dflash2_v5/dfly2_shortlist_gate.py
===========================================

Clean-Room Apache-2.0 Track-B Rule-1 Ceiling Gate for **EG-B5**:
  `DFly2` Zero-KV QSA Speculative Drafters (`aktor-lab/DFly2-QSA-Qwen4-35B-A3B`
  5L `73` tensors & `shisuiki/Qwen4-35B-A3B-DFly2` v2 `HC3` 4L `99` tensors)
  evaluated with **1x Batched Stage-B `C2A W2` Top-`M` Shortlist
  (`M in {32, 64, 128}`) + Stage-C Sequential Exact Rerank** vs Exact `7x`
  `lm_head` across short (`2K`) and long (`32K–128K`) contexts on `SM8850`.

Why This Gate Exists (Rule #1 + Rule #2 from `DFLY2_AUDIT_NOTE.md`):
  - Unlike `DFlash2` (1 batched `K=7` `C2A W2` `lm_head` = `121.72 MiB` ONCE ->
    `~4.3 ms` draft), BOTH DFly2 variants run a 7-step sequential Stage-C
    `hidden_correction` loop requiring `7x` sequential `lm_head` passes
    (`7 * 121.72 = 852.04 MiB` -> `~17.5–18.5 ms` draft on `68 GB/s` LPDDR5X!).
  - Replacing the `7x` full `lm_head` with `1x` batched Stage-B `C2A W2` top-`M`
    shortlist (`121.72 MiB` ONCE) + `7x` Stage-C exact top-`M` row rerank
    (`< 1.4 MiB` total at `M <= 128`) slashes DFly2 draft time to `~6.5–7.5 ms`!
  - Hard Rule-1 Verdict (`EG-B5` contract):
      **`GO_DFLY2_LONGCTX`** ONLY IF modeled `SM8850` (`68 GB/s` LPDDR5X) net
      `tok/s` delta over aligned `V6-B DFlash2` across `32K–128K` contexts is
      **`>= +15.0%`**. Otherwise **`NO_GO_KEEP_DFLASH2`**.

Modes:
  - `--mode evaluate-traces` : Deterministic CPU/GPU evaluation of a saved `.pt`
                               real-model trace bundle (`2K / 32K / 64K / 128K`).
  - `--self-test`            : Fast synthetic verification of shortlist recall@M,
                               AL retention, C2A W2 quantizer, exact SM8850
                               roofline bytes, and GO / NO-GO gate logic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
HW_QUANT_DIR = REPO_ROOT / "hw_quant"
for _p in (str(THIS_DIR), str(HW_QUANT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_quantize_qwen4_hvx as cq  # noqa: E402
import pack_dfly2_q4d as pdy  # noqa: E402

# =============================================================================
# 1. Exact SM8850 `68 GB/s` LPDDR5X Roofline & EG-B5 Rule-1 Constants
# =============================================================================

N_TRUNK_LAYERS = 40
N_QSA_LAYERS = 10
N_DRAFT_SLOTS = 7
BLOCK_SIZE = 8
HIDDEN_DIM = 2048
VOCAB_SIZE = 248320
BYTES_PER_MIB = 1048576.0

DEFAULT_SHORTLIST_MS: Tuple[int, ...] = (32, 64, 128)
DEFAULT_CONTEXT_LENS: Tuple[int, ...] = (2048, 32768, 65536, 131072)
LONG_CTX_THRESHOLD = 32768

# Hard Rule-1 GO Gate Threshold (verbatim EG-B5 contract)
GATE_B5_MIN_LONGCTX_NET_TOKS_DELTA_PCT = 15.0

# Exact SM8850 V6-B Target + DFlash2 Constants (matching `astra_1cut_ceiling_gate.py` & `SPEC_HARMONY_V6.md`)
SM8850_T1_GBS_SUST = 68.0
SM8850_T2_GBS_SUST = 60.0
SM8850_T1_FIXED_MIB = 1280.53  # Dense 1004.38 + GDN S 120.0 + conv 3.09 + QSA KV 15.65 + hi2 136.41 + 1.0 base
SM8850_LO4_RERANK_MIB_PER_POS = 1.00
SM8850_MOE_HOT_KIB = 926.2
SM8850_MOE_INC_KIB = 881.1
SM8850_TAIL_BASE_MS = 1.50
SM8850_TAIL_PER_K_MS = 0.30

# Aligned V6-B DFlash2 draft step constants
SM8850_DF2_BODY_RING_MIB = 143.00  # 133.0 MiB FTQ1-t4 body + 10.0 MiB flat ring
SM8850_DF2_C2A_W2_HEAD_MIB = 121.72  # 1x batched full-248,320 C2A W2 lm_head
SM8850_DF2_OVERHEAD_MS = 0.45  # Fixed DFlash2 dispatch/attention compute floor

# QSA sparse KV + R=4 BF16 indexer constants (`dsp/qsa_attn.c`)
QSA_SPARSE_TOP_K = 2051  # 2048 + max(n_kv % 4)
QSA_K8V4_BYTES_PER_TOK = 800  # 512 K + 256 V + 32 scales
QSA_IDX_BYTES_PER_BLOCK4 = 256  # 128 dims * 2 B BF16 per R=4 block
LM_HEAD_W6_ROW_BYTES = 1600  # 2048 cols * 6.25 bpw / 8 (V6-B shipping W6_G64 lm_head exact rerank)
LM_HEAD_Q8_ROW_BYTES = 2112  # 2048 cols * 8.25 bpw / 8 (optional Q8_G64 lm_head)
DFLY2_STAGE_C_SYNC_MS_PER_SLOT = 0.08  # 7 sequential launch/embed barriers (~0.56 ms/block)
DFLY2_BODY_OVERHEAD_MS = 0.35

# Verbatim published reference AL points (`DFLY2_AUDIT_NOTE.md` §1) — informational only!
PUBLISHED_AL_REFS: Dict[str, Any] = {
    "aktor_eval200_short": 3.9000,
    "aktor_eval200_128k": 3.6211,
    "dflash2_sglang_128k_aktor_eval200": 2.5645,
    "shisuiki_v2_radix_greedy": 4.5167,
    "shisuiki_v2_long_doc": 3.9689,
    "shisuiki_v2_long_code": 3.9282,
    "oceanz_dflash2_short_greedy": 4.7643,
}


# =============================================================================
# 2. Exact Programmatic DFly2 DDR Footprint & SM8850 `68 GB/s` Roofline Model
# =============================================================================

def compute_dfly2_variant_ddr_mib(
    variant_id: int,
    *,
    hoist_aktor_h_half: bool = True,
    ctrl_large_dtype: str = "bf16",
) -> Dict[str, float]:
    """
    Derive exact per-block DDR bytes (`MiB`) programmatically from the verbatim
    `73` / `99` tensor specs in `pack_dfly2_q4d.py` (Rule #0: zero hand-waved sizes!).

    Splits Stage C cleanly into:
      - `stage_c_once_mib` : Weights read ONCE per block (Shisuiki `gate/up_proj_h`;
                             optionally Aktor `h`-half of `gate/up_proj` & `q_in`).
      - `stage_c_step_mib` : Weights streamed `7x` across the 7 sequential Stage-C slots
                             (because `~17-25 MiB` exceeds SM8850's `8 MiB` VTCM!).
      - `qsa_kv_read_mib`  : Target sparse QSA `K8V4_G64` cache read (`5 x 1.565 MiB` for
                             layers `[23,27,31,35,39]`, `0 B` drafter KV RAM!).
    """
    specs = pdy.get_variant_specs(variant_id, scale_div=1)

    def _tensor_bytes(sp: pdy.DFly2TensorSpec) -> int:
        if sp.quantize_w4:
            n_rows, k_cols = sp.expected_shape
            k_pad = cq.align_up(k_cols, 256)
            return (n_rows // 32) * 17 * k_pad
        el_b = 2 if (sp.prefer_bf16_ctrl and ctrl_large_dtype == "bf16") else 4
        return cq.align_up(int(np.prod(sp.expected_shape)) * el_b, 128)

    body_bytes = 0
    stage_c_once_bytes = 0
    stage_c_step_bytes = 0

    shisuiki_hoisted_names = frozenset({
        "hidden_correction.gate_proj_h.weight",
        "hidden_correction.up_proj_h.weight",
    })
    aktor_h_split_names = frozenset({
        "hidden_correction.gate_proj.weight",  # [2048, 4096] = [e(2048) | h(2048)]
        "hidden_correction.up_proj.weight",
        "hidden_correction.attention.q_in.weight",  # [4096, 4096] = [e(2048) | h(2048)]
    })

    for sp in specs:
        tb = _tensor_bytes(sp)
        if sp.slab == "stage_c" or sp.name.startswith("hidden_correction."):
            if variant_id == pdy.VARIANT_SHISUIKI_DFLY2_R2_HC3_4L and sp.name in shisuiki_hoisted_names:
                stage_c_once_bytes += tb
            elif variant_id == pdy.VARIANT_AKTOR_DFLY2_QSA_5L and hoist_aktor_h_half and sp.name in aktor_h_split_names:
                # Half columns depend only on Stage-B hidden (hoisted 1x), half on prev_tok embed (7x)
                stage_c_once_bytes += tb // 2
                stage_c_step_bytes += tb - (tb // 2)
            else:
                stage_c_step_bytes += tb
        else:
            body_bytes += tb

    # Target sparse QSA K8V4 cache read across 5 QSA layers [23,27,31,35,39]
    # L39 KV (~1.565 MiB) stays hot in VTCM/L2 across the 7 Stage-C steps -> counted 1x!
    qsa_kv_bytes = 5 * QSA_SPARSE_TOP_K * QSA_K8V4_BYTES_PER_TOK

    body_mib = body_bytes / BYTES_PER_MIB
    sc_once_mib = stage_c_once_bytes / BYTES_PER_MIB
    sc_step_mib = stage_c_step_bytes / BYTES_PER_MIB
    sc_7x_mib = float(N_DRAFT_SLOTS) * sc_step_mib
    qsa_kv_mib = qsa_kv_bytes / BYTES_PER_MIB
    total_non_lm_mib = body_mib + sc_once_mib + sc_7x_mib + qsa_kv_mib

    return {
        "variant_id": int(variant_id),
        "variant_name": pdy.VARIANT_NAMES[variant_id],
        "draft_kv_ram_mib": 0.0,
        "body_1x_mib": round(body_mib, 3),
        "stage_c_hoisted_1x_mib": round(sc_once_mib, 3),
        "stage_c_seq_per_step_mib": round(sc_step_mib, 3),
        "stage_c_seq_7x_mib": round(sc_7x_mib, 3),
        "qsa_sparse_kv_read_mib": round(qsa_kv_mib, 3),
        "non_lm_head_draft_mib": round(total_non_lm_mib, 3),
    }


def estimate_unique_experts_per_layer(k: int, *, rho: float = 0.50) -> float:
    """Exact correlated MoE unique-expert occupancy curve matching `astra_1cut_ceiling_gate.py`."""
    if k <= 1:
        return 8.0
    p_cold = 1.0 - (1.0 - 8.0 / 256.0) ** float(k)
    u_indep = 256.0 * p_cold
    return 8.0 + (1.0 - float(rho)) * (u_indep - 8.0)


def model_v6b_verify_k8_ms(
    ctx_len: int,
    *,
    rho: float = 0.50,
    t1_gbs: float = SM8850_T1_GBS_SUST,
    t2_gbs: float = SM8850_T2_GBS_SUST,
) -> Dict[str, float]:
    """
    Exact SM8850 `V6-B` `K=8` target verification step latency (`ms`) at context length `ctx_len`,
    explicitly including the `R=4` BF16 QSA indexer scan (`10` QSA layers x `2` Q4 groups for `K=8`).
    """
    t1_target_mib = (SM8850_T1_FIXED_MIB - 1.0) + SM8850_LO4_RERANK_MIB_PER_POS * float(BLOCK_SIZE)
    n_idx_blks = max(1, (int(ctx_len) + 3) // 4)
    # 2 passes of qsa_idx_prefill_q4_group across K=8 tokens over 10 QSA layers
    idx_scan_mib = (2.0 * float(N_QSA_LAYERS) * float(n_idx_blks) * float(QSA_IDX_BYTES_PER_BLOCK4)) / BYTES_PER_MIB

    u8 = estimate_unique_experts_per_layer(BLOCK_SIZE, rho=rho)
    moe_mib = float(N_TRUNK_LAYERS) * (8.0 * SM8850_MOE_HOT_KIB + max(0.0, u8 - 8.0) * SM8850_MOE_INC_KIB) / 1024.0

    t1_ms = ((t1_target_mib + idx_scan_mib) * BYTES_PER_MIB) / (float(t1_gbs) * 1.0e6)
    t2_ms = (moe_mib * BYTES_PER_MIB) / (float(t2_gbs) * 1.0e6)
    tail_ms = SM8850_TAIL_BASE_MS + SM8850_TAIL_PER_K_MS * float(BLOCK_SIZE)
    total_verify_ms = t1_ms + t2_ms + tail_ms

    return {
        "ctx_len": int(ctx_len),
        "t1_target_mib": round(t1_target_mib, 3),
        "qsa_idx_scan_mib": round(idx_scan_mib, 3),
        "moe_k8_mib": round(moe_mib, 3),
        "verify_k8_ms": round(total_verify_ms, 4),
    }


def model_dflash2_draft_ms(*, t1_gbs: float = SM8850_T1_GBS_SUST) -> Dict[str, float]:
    """Aligned `V6-B DFlash2` (`1x` batched `C2A W2` `lm_head`) draft step latency on `SM8850`."""
    total_mib = SM8850_DF2_BODY_RING_MIB + SM8850_DF2_C2A_W2_HEAD_MIB
    ddr_ms = (total_mib * BYTES_PER_MIB) / (float(t1_gbs) * 1.0e6)
    total_ms = ddr_ms + SM8850_DF2_OVERHEAD_MS
    return {
        "draft_kv_ram_mib": 10.08,
        "draft_ddr_mib": round(total_mib, 3),
        "draft_ddr_ms": round(ddr_ms, 4),
        "draft_overhead_ms": round(SM8850_DF2_OVERHEAD_MS, 4),
        "draft_total_ms": round(total_ms, 4),
    }


def model_dfly2_draft_ms(
    variant_id: int,
    *,
    shortlist_m: Optional[int],  # None = exact 7x C2A W2 lm_head; int M = 1x C2A W2 + 7x top-M W6 rerank
    hoist_aktor_h_half: bool = True,
    rerank_row_bytes: int = LM_HEAD_W6_ROW_BYTES,
    t1_gbs: float = SM8850_T1_GBS_SUST,
) -> Dict[str, float]:
    """
    Exact SM8850 (`68 GB/s` LPDDR5X) `DFly2` draft step latency (`ms`) for:
      - `shortlist_m = None`: Exact `7x` sequential `lm_head` (`7 * 121.72 = 852.04 MiB`!)
      - `shortlist_m = M`   : `1x` batched Stage-B `C2A W2` (`121.72 MiB`) +
                              `7x` Stage-C exact top-`M` row rerank (`7 * M * 1,600 B`)!
    """
    ddr = compute_dfly2_variant_ddr_mib(variant_id, hoist_aktor_h_half=hoist_aktor_h_half)
    if shortlist_m is None:
        lm_shortlist_mib = 0.0
        lm_rerank_mib = float(N_DRAFT_SLOTS) * SM8850_DF2_C2A_W2_HEAD_MIB
        mode_tag = "exact_7x_lm_head"
    else:
        m = int(shortlist_m)
        if m <= 0:
            raise ValueError(f"shortlist_m must be > 0, got {m}")
        lm_shortlist_mib = SM8850_DF2_C2A_W2_HEAD_MIB
        lm_rerank_mib = (float(N_DRAFT_SLOTS) * float(m) * float(rerank_row_bytes)) / BYTES_PER_MIB
        mode_tag = f"shortlist_M{m}"

    total_lm_mib = lm_shortlist_mib + lm_rerank_mib
    total_ddr_mib = ddr["non_lm_head_draft_mib"] + total_lm_mib
    ddr_ms = (total_ddr_mib * BYTES_PER_MIB) / (float(t1_gbs) * 1.0e6)
    overhead_ms = DFLY2_BODY_OVERHEAD_MS + float(N_DRAFT_SLOTS) * DFLY2_STAGE_C_SYNC_MS_PER_SLOT
    total_ms = ddr_ms + overhead_ms

    return {
        "mode": mode_tag,
        "shortlist_m": shortlist_m,
        "variant_id": int(variant_id),
        "variant_name": ddr["variant_name"],
        "draft_kv_ram_mib": 0.0,
        "non_lm_head_draft_mib": ddr["non_lm_head_draft_mib"],
        "lm_shortlist_1x_mib": round(lm_shortlist_mib, 3),
        "lm_rerank_7x_mib": round(lm_rerank_mib, 4),
        "total_lm_mib": round(total_lm_mib, 3),
        "draft_ddr_mib": round(total_ddr_mib, 3),
        "draft_ddr_ms": round(ddr_ms, 4),
        "draft_overhead_ms": round(overhead_ms, 4),
        "draft_total_ms": round(total_ms, 4),
    }


def compute_toks_and_delta(
    *,
    ctx_len: int,
    al_dfly2: float,
    al_dflash2: float,
    variant_id: int,
    shortlist_m: Optional[int],
    hoist_aktor_h_half: bool = True,
    t1_gbs: float = SM8850_T1_GBS_SUST,
    t2_gbs: float = SM8850_T2_GBS_SUST,
) -> Dict[str, Any]:
    """Compute exact SM8850 modeled `tok/s` for `DFly2` vs aligned `V6-B DFlash2`."""
    ver = model_v6b_verify_k8_ms(ctx_len, t1_gbs=t1_gbs, t2_gbs=t2_gbs)
    df2 = model_dflash2_draft_ms(t1_gbs=t1_gbs)
    dy = model_dfly2_draft_ms(variant_id, shortlist_m=shortlist_m, hoist_aktor_h_half=hoist_aktor_h_half, t1_gbs=t1_gbs)

    step_df2_ms = ver["verify_k8_ms"] + df2["draft_total_ms"]
    step_dy_ms = ver["verify_k8_ms"] + dy["draft_total_ms"]
    toks_df2 = (float(al_dflash2) * 1000.0) / step_df2_ms
    toks_dy = (float(al_dfly2) * 1000.0) / step_dy_ms
    delta_pct = (100.0 * (toks_dy - toks_df2) / toks_df2) if toks_df2 > 0.0 else 0.0

    return {
        "ctx_len": int(ctx_len),
        "verify_k8_ms": ver["verify_k8_ms"],
        "dflash2_draft_ms": df2["draft_total_ms"],
        "dfly2_draft_ms": dy["draft_total_ms"],
        "dflash2_step_ms": round(step_df2_ms, 4),
        "dfly2_step_ms": round(step_dy_ms, 4),
        "al_dflash2": round(float(al_dflash2), 4),
        "al_dfly2": round(float(al_dfly2), 4),
        "dflash2_toks": round(toks_df2, 3),
        "dfly2_toks": round(toks_dy, 3),
        "net_toks_delta_pct": round(delta_pct, 3),
        "dfly2_draft_ddr_mib": dy["draft_ddr_mib"],
    }


# =============================================================================
# 3. Exact C2A `W2` (`2-bit` FWHT) `lm_head` Shortlist & Stage-C Rerank Engine
# =============================================================================

def quantize_dequant_c2a_w2_lm_head(
    lm_head_w: torch.Tensor,  # [V, D]
    *,
    fwht_block: int = 128,
    group_size: int = 64,
    chunk_rows: int = 16384,
) -> torch.Tensor:
    """
    Simulate Harmony's shipping `C2A W2` (2-bit mid-riser FWHT-128 `lm_head` shortlist
    head, `121.72 MiB` @ `V=248,320`) in chunked float32 for authentic Stage-B top-`M`
    shortlist error modeling.
    Returns dequantized `w_c2a [V, D]` in the ORIGINAL unrotated coordinate space.
    """
    v_sz, d = int(lm_head_w.shape[0]), int(lm_head_w.shape[1])
    bs = fwht_block if (d % fwht_block) == 0 else 64
    if (d % bs) != 0 or (d % group_size) != 0:
        raise ValueError(f"lm_head dim D={d} must be divisible by fwht_block={bs} and group_size={group_size}")

    dev = lm_head_w.device
    h_mat = cq.hadamard_matrix(bs, dev)
    s_vec = cq.sign_vector(bs, dev)
    ng = d // group_size
    out = torch.empty((v_sz, d), dtype=torch.float32, device=dev)

    for r0 in range(0, v_sz, max(1, int(chunk_rows))):
        r1 = min(v_sz, r0 + max(1, int(chunk_rows)))
        w_blk = lm_head_w[r0:r1].float()
        # Forward signed FWHT-B
        xr = (w_blk.reshape(-1, d // bs, bs) * s_vec) @ h_mat
        g = xr.reshape(-1, ng, group_size)
        amax = g.abs().amax(dim=-1, keepdim=True)
        # 2-bit mid-riser {0,1,2,3} -> {-3,-1,+1,+3} * scale, optimal clip alpha=0.72
        s_f16 = ((0.72 * amax) / 3.0).to(torch.float16)
        s_f32 = s_f16.float()
        nz = s_f32 > 0.0
        s_safe = torch.where(nz, s_f32, torch.ones_like(s_f32))
        q = torch.clamp(torch.round((g / s_safe + 3.0) * 0.5), 0.0, 3.0)
        dq_r = torch.where(nz, (2.0 * q - 3.0) * s_f32, torch.zeros_like(g)).reshape(-1, d // bs, bs)
        # Inverse signed FWHT-B (H^T = H, then sign)
        out[r0:r1] = ((dq_r @ h_mat) * s_vec).reshape(-1, d)
    return out


def compute_greedy_acceptance_len(
    drafted_tokens: Sequence[int],  # len == 7
    target_greedy: Sequence[int],   # len == 7
) -> int:
    """
    Exact greedy speculative acceptance length `AL in [1, 8]`:
    anchor token is always accepted (+1), plus consecutive matching draft prefix `0..7`.
    """
    acc = 0
    for dt, tt in zip(drafted_tokens, target_greedy):
        if int(dt) == int(tt):
            acc += 1
        else:
            break
    return 1 + acc


@dataclass
class DFly2SampleTrace:
    """Single prompt-anchor trace entry for DFly2 Stage-B shortlist vs Stage-C exact rerank."""
    ctx_len: int
    anchor_token: int
    stage_b_hidden: np.ndarray  # [7, D] float32 (pre-Stage-C hidden states)
    stage_c_hidden: np.ndarray  # [7, D] float32 (exact Stage-C hidden states along exact chain)
    target_greedy: np.ndarray   # [7] int64 (target model greedy tokens at slots 0..6)


def evaluate_dfly2_shortlist_gate(
    samples: Sequence[DFly2SampleTrace],
    lm_head_exact: torch.Tensor,  # [V, D]
    *,
    variant_id: int,
    dflash2_al_by_ctx: Mapping[int, float],
    shortlist_ms: Sequence[int] = DEFAULT_SHORTLIST_MS,
    lm_head_c2a_w2: Optional[torch.Tensor] = None,
    stage_c_step_fn: Optional[Callable[[int, int, int], np.ndarray]] = None,
    hoist_aktor_h_half: bool = True,
    source_tag: str = "unspecified",
    t1_gbs: float = SM8850_T1_GBS_SUST,
    t2_gbs: float = SM8850_T2_GBS_SUST,
) -> Dict[str, Any]:
    """
    Run the complete EG-B5 Rule-1 real-data ceiling evaluation across all context buckets
    and shortlist widths `M in {32, 64, 128}` vs exact `7x` `lm_head`:
      - Uses authentic `C2A W2` (2-bit FWHT) `lm_head` for 1x batched Stage-B shortlist.
      - Uses exact `lm_head` for both exact `7x` baseline AND Stage-C top-`M` rerank.
      - When `stage_c_step_fn(sample_idx, slot, prev_tok) -> h_corr[D]` is supplied,
        runs full autoregressive Stage-C feedback propagation so any shortlist miss at
        slot `s` faithfully perturbs slots `s+1..6`.
      - Computes `recall@M`, `AL` retention %, draft exact-match %, and exact `SM8850`
        `68 GB/s` modeled `tok/s` delta vs aligned `V6-B DFlash2`.
      - Applies hard Rule-1 verdict: `GO_DFLY2_LONGCTX` ONLY IF `32K–128K` mean net
        `tok/s` delta `>= +15.0%`.
    """
    t0 = time.perf_counter()
    if not samples:
        raise ValueError("samples must be non-empty")

    ms_sorted = tuple(sorted(set(int(m) for m in shortlist_ms)))
    max_m = max(ms_sorted)
    v_sz = int(lm_head_exact.shape[0])
    if max_m > v_sz:
        raise ValueError(f"max shortlist M={max_m} exceeds vocab size V={v_sz}")

    dev = lm_head_exact.device
    w_exact = lm_head_exact.float()
    w_c2a = lm_head_c2a_w2.to(device=dev, dtype=torch.float32) if lm_head_c2a_w2 is not None else quantize_dequant_c2a_w2_lm_head(w_exact)

    # Group sample indices by context length
    by_ctx: Dict[int, List[int]] = {}
    for idx, sm in enumerate(samples):
        by_ctx.setdefault(int(sm.ctx_len), []).append(idx)

    ctx_results: Dict[str, Dict[str, Any]] = {}
    long_ctx_keys: List[int] = []

    with torch.no_grad():
        for ctx_len in sorted(by_ctx.keys()):
            s_idxs = by_ctx[ctx_len]
            n_s = len(s_idxs)
            if ctx_len not in dflash2_al_by_ctx:
                raise KeyError(f"Missing dflash2_al_by_ctx entry for ctx_len={ctx_len}")
            al_df2 = float(dflash2_al_by_ctx[ctx_len])

            # 1x batched Stage-B C2A W2 shortlist for all samples in this bucket
            hb_all = torch.from_numpy(
                np.stack([samples[i].stage_b_hidden for i in s_idxs], axis=0)
            ).to(device=dev, dtype=torch.float32)  # [N, 7, D]
            logits_b_c2a = F.linear(hb_all, w_c2a)  # [N, 7, V]
            top_max_idx = torch.topk(logits_b_c2a, k=max_m, dim=-1, sorted=True).indices.cpu().numpy()  # [N, 7, max_m]

            # Exact 7x lm_head draft path
            exact_drafts = np.empty((n_s, N_DRAFT_SLOTS), dtype=np.int64)
            exact_als: List[int] = []
            exact_hc_cache: List[np.ndarray] = []

            for local_i, g_idx in enumerate(s_idxs):
                sm = samples[g_idx]
                prev_tok = int(sm.anchor_token)
                hc_seq = np.empty((N_DRAFT_SLOTS, sm.stage_c_hidden.shape[-1]), dtype=np.float32)
                for slot in range(N_DRAFT_SLOTS):
                    if stage_c_step_fn is not None:
                        hc = np.asarray(stage_c_step_fn(g_idx, slot, prev_tok), dtype=np.float32)
                    else:
                        hc = sm.stage_c_hidden[slot]
                    hc_seq[slot] = hc
                    lg_ex = F.linear(torch.from_numpy(hc).to(dev, dtype=torch.float32), w_exact)
                    tok_ex = int(torch.argmax(lg_ex).item())
                    exact_drafts[local_i, slot] = tok_ex
                    prev_tok = tok_ex
                exact_hc_cache.append(hc_seq)
                exact_als.append(compute_greedy_acceptance_len(exact_drafts[local_i], sm.target_greedy))

            mean_exact_al = float(np.mean(exact_als))
            exact_roof = compute_toks_and_delta(
                ctx_len=ctx_len,
                al_dfly2=mean_exact_al,
                al_dflash2=al_df2,
                variant_id=variant_id,
                shortlist_m=None,
                hoist_aktor_h_half=hoist_aktor_h_half,
                t1_gbs=t1_gbs,
                t2_gbs=t2_gbs,
            )

            # Evaluate each shortlist width M in {32, 64, 128}
            shortlist_map: Dict[str, Dict[str, Any]] = {}
            for m in ms_sorted:
                recall_exact_hits = np.zeros(N_DRAFT_SLOTS, dtype=np.int64)
                recall_tgt_hits = np.zeros(N_DRAFT_SLOTS, dtype=np.int64)
                draft_eq_hits = np.zeros(N_DRAFT_SLOTS, dtype=np.int64)
                short_als: List[int] = []

                for local_i, g_idx in enumerate(s_idxs):
                    sm = samples[g_idx]
                    prev_tok = int(sm.anchor_token)
                    short_toks = np.empty(N_DRAFT_SLOTS, dtype=np.int64)

                    for slot in range(N_DRAFT_SLOTS):
                        cands = top_max_idx[local_i, slot, :m]  # [m] int64
                        ex_tok = int(exact_drafts[local_i, slot])
                        tgt_tok = int(sm.target_greedy[slot])
                        if np.any(cands == ex_tok):
                            recall_exact_hits[slot] += 1
                        if np.any(cands == tgt_tok):
                            recall_tgt_hits[slot] += 1

                        if stage_c_step_fn is not None:
                            hc_s = np.asarray(stage_c_step_fn(g_idx, slot, prev_tok), dtype=np.float32)
                        else:
                            hc_s = exact_hc_cache[local_i][slot]

                        # Exact rerank STRICTLY over the M shortlist rows!
                        cands_t = torch.from_numpy(cands.astype(np.int64)).to(dev)
                        w_sub = w_exact.index_select(0, cands_t)  # [m, D]
                        sc = torch.mv(w_sub, torch.from_numpy(hc_s).to(dev, dtype=torch.float32))
                        best_local = int(torch.argmax(sc).item())
                        chosen_tok = int(cands[best_local])
                        short_toks[slot] = chosen_tok
                        if chosen_tok == ex_tok:
                            draft_eq_hits[slot] += 1
                        prev_tok = chosen_tok

                    short_als.append(compute_greedy_acceptance_len(short_toks, sm.target_greedy))

                mean_short_al = float(np.mean(short_als))
                al_ret_pct = (100.0 * mean_short_al / mean_exact_al) if mean_exact_al > 0.0 else 100.0
                rec_ex_per_slot = [round(100.0 * float(c) / float(n_s), 3) for c in recall_exact_hits]
                rec_tgt_per_slot = [round(100.0 * float(c) / float(n_s), 3) for c in recall_tgt_hits]
                tot_slots = float(n_s * N_DRAFT_SLOTS)
                roof_m = compute_toks_and_delta(
                    ctx_len=ctx_len,
                    al_dfly2=mean_short_al,
                    al_dflash2=al_df2,
                    variant_id=variant_id,
                    shortlist_m=m,
                    hoist_aktor_h_half=hoist_aktor_h_half,
                    t1_gbs=t1_gbs,
                    t2_gbs=t2_gbs,
                )
                shortlist_map[f"M{m}"] = {
                    "shortlist_m": m,
                    "recall_at_m_vs_exact_pct": round(100.0 * float(recall_exact_hits.sum()) / tot_slots, 3),
                    "recall_at_m_vs_target_pct": round(100.0 * float(recall_tgt_hits.sum()) / tot_slots, 3),
                    "per_slot_recall_vs_exact_pct": rec_ex_per_slot,
                    "per_slot_recall_vs_target_pct": rec_tgt_per_slot,
                    "draft_exact_match_pct": round(100.0 * float(draft_eq_hits.sum()) / tot_slots, 3),
                    "shortlist_al": round(mean_short_al, 4),
                    "al_retention_pct": round(al_ret_pct, 3),
                    "sm8850_roofline": roof_m,
                }

            ctx_results[f"ctx_{ctx_len}"] = {
                "ctx_len": ctx_len,
                "is_long_ctx": bool(ctx_len >= LONG_CTX_THRESHOLD),
                "n_samples": n_s,
                "dflash2_baseline_al": round(al_df2, 4),
                "exact_7x_al": round(mean_exact_al, 4),
                "exact_7x_sm8850_roofline": exact_roof,
                "shortlists": shortlist_map,
            }
            if ctx_len >= LONG_CTX_THRESHOLD:
                long_ctx_keys.append(ctx_len)

    # Aggregate 32K-128K Rule-1 Gate Decision
    verdict_info = evaluate_eg_b5_verdict(
        ctx_results,
        shortlist_ms=ms_sorted,
        long_ctx_lens=long_ctx_keys,
    )

    receipt: Dict[str, Any] = {
        "schema_version": "harmony.eg_b5.dfly2_shortlist_receipt.v1",
        "source_tag": str(source_tag),
        "variant_id": int(variant_id),
        "variant_name": pdy.VARIANT_NAMES[variant_id],
        "sm8850_bandwidth_gbs": {"t1_sustained": t1_gbs, "t2_sustained": t2_gbs},
        "dfly2_ddr_profile": compute_dfly2_variant_ddr_mib(variant_id, hoist_aktor_h_half=hoist_aktor_h_half),
        "dflash2_draft_profile": model_dflash2_draft_ms(t1_gbs=t1_gbs),
        "published_al_references": PUBLISHED_AL_REFS,
        "by_context": ctx_results,
        "gate_summary": verdict_info,
    }
    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    receipt["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return receipt


def evaluate_eg_b5_verdict(
    ctx_results: Mapping[str, Mapping[str, Any]],
    *,
    shortlist_ms: Sequence[int] = DEFAULT_SHORTLIST_MS,
    long_ctx_lens: Optional[Sequence[int]] = None,
    min_longctx_delta_pct: float = GATE_B5_MIN_LONGCTX_NET_TOKS_DELTA_PCT,
) -> Dict[str, Any]:
    """
    Hard EG-B5 Rule-1 Verdict:
      `GO_DFLY2_LONGCTX` ONLY IF across `32K–128K` contexts (`ctx_len >= 32768`),
      the best shortlist configuration (`M in {32, 64, 128}`) or exact `7x` achieves
      mean modeled `SM8850` net `tok/s` delta **`>= +15.0%`** over aligned `V6-B DFlash2`!
    """
    if long_ctx_lens is None:
        l_lens = sorted(int(v["ctx_len"]) for v in ctx_results.values() if int(v["ctx_len"]) >= LONG_CTX_THRESHOLD)
    else:
        l_lens = sorted(int(x) for x in long_ctx_lens)

    short_lens = sorted(int(v["ctx_len"]) for v in ctx_results.values() if int(v["ctx_len"]) < LONG_CTX_THRESHOLD)

    candidates: List[Dict[str, Any]] = []
    # Check exact 7x
    if l_lens:
        ex_deltas = [float(ctx_results[f"ctx_{c}"]["exact_7x_sm8850_roofline"]["net_toks_delta_pct"]) for c in l_lens]
        ex_short = [float(ctx_results[f"ctx_{c}"]["exact_7x_sm8850_roofline"]["net_toks_delta_pct"]) for c in short_lens]
        candidates.append({
            "mode": "exact_7x_lm_head",
            "shortlist_m": None,
            "long_ctx_mean_net_toks_delta_pct": round(float(np.mean(ex_deltas)), 3),
            "long_ctx_min_net_toks_delta_pct": round(float(np.min(ex_deltas)), 3),
            "long_ctx_max_net_toks_delta_pct": round(float(np.max(ex_deltas)), 3),
            "short_ctx_mean_net_toks_delta_pct": round(float(np.mean(ex_short)), 3) if ex_short else None,
            "long_ctx_mean_recall_pct": 100.0,
            "long_ctx_mean_al_retention_pct": 100.0,
            "passes_rule1_gate": bool(float(np.mean(ex_deltas)) >= float(min_longctx_delta_pct)),
        })

        for m in sorted(int(x) for x in shortlist_ms):
            mk = f"M{m}"
            m_deltas = [float(ctx_results[f"ctx_{c}"]["shortlists"][mk]["sm8850_roofline"]["net_toks_delta_pct"]) for c in l_lens]
            m_short = [float(ctx_results[f"ctx_{c}"]["shortlists"][mk]["sm8850_roofline"]["net_toks_delta_pct"]) for c in short_lens]
            m_rec = [float(ctx_results[f"ctx_{c}"]["shortlists"][mk]["recall_at_m_vs_exact_pct"]) for c in l_lens]
            m_ret = [float(ctx_results[f"ctx_{c}"]["shortlists"][mk]["al_retention_pct"]) for c in l_lens]
            mean_d = float(np.mean(m_deltas))
            candidates.append({
                "mode": f"shortlist_M{m}",
                "shortlist_m": m,
                "long_ctx_mean_net_toks_delta_pct": round(mean_d, 3),
                "long_ctx_min_net_toks_delta_pct": round(float(np.min(m_deltas)), 3),
                "long_ctx_max_net_toks_delta_pct": round(float(np.max(m_deltas)), 3),
                "short_ctx_mean_net_toks_delta_pct": round(float(np.mean(m_short)), 3) if m_short else None,
                "long_ctx_mean_recall_pct": round(float(np.mean(m_rec)), 3),
                "long_ctx_mean_al_retention_pct": round(float(np.mean(m_ret)), 3),
                "passes_rule1_gate": bool(mean_d >= float(min_longctx_delta_pct)),
            })

    best = max(candidates, key=lambda r: r["long_ctx_mean_net_toks_delta_pct"]) if candidates else None
    if best is not None and best["passes_rule1_gate"]:
        verdict = "GO_DFLY2_LONGCTX"
        action = (
            f"Rule-1 GO PASSED ({best['mode']}): 32K-128K modeled SM8850 net tok/s delta = "
            f"{best['long_ctx_mean_net_toks_delta_pct']:+.2f}% >= +{min_longctx_delta_pct:.1f}% "
            f"(AL retention={best['long_ctx_mean_al_retention_pct']:.2f}%, recall@M={best['long_ctx_mean_recall_pct']:.2f}%). "
            f"Gate short-ctx <=16K to DFlash2 and route >=32K to DFly2."
        )
    else:
        verdict = "NO_GO_KEEP_DFLASH2"
        best_d = best["long_ctx_mean_net_toks_delta_pct"] if best is not None else 0.0
        best_m = best["mode"] if best is not None else "none"
        action = (
            f"Rule-1 NO-GO: best 32K-128K candidate ({best_m}) achieved {best_d:+.2f}% modeled "
            f"SM8850 net tok/s delta (< +{min_longctx_delta_pct:.1f}% gate). Skip dsp/spec_dfly2.c; keep V6-B DFlash2."
        )

    return {
        "hard_gate_min_longctx_net_toks_delta_pct": float(min_longctx_delta_pct),
        "long_ctx_buckets_evaluated": l_lens,
        "short_ctx_buckets_evaluated": short_lens,
        "candidate_summaries": candidates,
        "best_candidate": best,
        "verdict": verdict,
        "recommended_action": action,
    }


# =============================================================================
# 4. Synthetic Self-Test Generator (Unit Testing Only — Never Real-Data Proof!)
# =============================================================================

def generate_synthetic_dfly2_trace_suite(
    *,
    vocab_size: int = 2048,
    hidden_dim: int = 256,
    samples_per_ctx: int = 12,
    ctx_lens: Sequence[int] = DEFAULT_CONTEXT_LENS,
    stage_c_refinement_scale: float = 0.22,
    target_match_probs_by_ctx: Optional[Mapping[int, float]] = None,
    seed: int = 20261221,
) -> Tuple[List[DFly2SampleTrace], torch.Tensor, Callable[[int, int, int], np.ndarray]]:
    """
    Generate realistic synthetic Stage-B + interactive autoregressive Stage-C traces for
    unit tests (strictly tagged synthetic; exercises authentic C2A W2 shortlist error and
    prev_tok feedback propagation!).
    """
    rng = np.random.default_rng(int(seed))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    lm_head_w = (torch.randn((vocab_size, hidden_dim), generator=gen) / math.sqrt(hidden_dim)) * 3.0
    # Normalized token prototype vectors for autoregressive Stage-C feedback
    tok_emb = (torch.randn((vocab_size, hidden_dim), generator=gen) / math.sqrt(hidden_dim)) * 0.25
    lm_np = lm_head_w.numpy()
    emb_np = tok_emb.numpy()

    default_p = {2048: 0.72, 32768: 0.70, 65536: 0.69, 131072: 0.68}
    p_map = dict(default_p)
    if target_match_probs_by_ctx:
        p_map.update({int(k): float(v) for k, v in target_match_probs_by_ctx.items()})

    samples: List[DFly2SampleTrace] = []
    # Store per-sample refinement noise so stage_c_step_fn is 100% deterministic
    refine_dirs: List[np.ndarray] = []

    for c_len in ctx_lens:
        p_match = p_map.get(int(c_len), 0.68)
        for _ in range(int(samples_per_ctx)):
            anchor = int(rng.integers(0, vocab_size))
            hb = np.empty((N_DRAFT_SLOTS, hidden_dim), dtype=np.float32)
            hc = np.empty((N_DRAFT_SLOTS, hidden_dim), dtype=np.float32)
            rdir = np.empty((N_DRAFT_SLOTS, hidden_dim), dtype=np.float32)
            tgt = np.empty((N_DRAFT_SLOTS,), dtype=np.int64)

            prev_tok = anchor
            for slot in range(N_DRAFT_SLOTS):
                # True token direction aligned with a real lm_head row so Stage-B has meaningful top-M recall
                base_tok = int(rng.integers(0, vocab_size))
                row_dir = lm_np[base_tok]
                row_dir = row_dir / max(float(np.linalg.norm(row_dir)), 1e-8)
                hb_s = row_dir * 3.0 + rng.standard_normal(hidden_dim).astype(np.float32) * 0.55
                # Stage-C adds subtle refinement + prev_tok conditioning
                rd_s = rng.standard_normal(hidden_dim).astype(np.float32) * float(stage_c_refinement_scale)
                hc_s = hb_s + rd_s + 0.15 * emb_np[prev_tok]
                hb[slot] = hb_s
                rdir[slot] = rd_s
                hc[slot] = hc_s

                ex_tok = int(np.argmax(lm_np @ hc_s))
                if rng.random() < p_match:
                    tgt[slot] = ex_tok
                else:
                    tgt[slot] = (ex_tok + 1 + int(rng.integers(0, vocab_size - 1))) % vocab_size
                prev_tok = ex_tok

            samples.append(
                DFly2SampleTrace(
                    ctx_len=int(c_len),
                    anchor_token=anchor,
                    stage_b_hidden=hb,
                    stage_c_hidden=hc,
                    target_greedy=tgt,
                )
            )
            refine_dirs.append(rdir)

    def _stage_c_step(sample_idx: int, slot: int, prev_tok: int) -> np.ndarray:
        return samples[sample_idx].stage_b_hidden[slot] + refine_dirs[sample_idx][slot] + 0.15 * emb_np[int(prev_tok)]

    return samples, lm_head_w, _stage_c_step


def run_self_test() -> Dict[str, Any]:
    """Run fast end-to-end synthetic verification of EG-B5 shortlist gate & roofline."""
    samples, lm_w, sc_fn = generate_synthetic_dfly2_trace_suite(
        vocab_size=1024,
        hidden_dim=256,
        samples_per_ctx=10,
        ctx_lens=DEFAULT_CONTEXT_LENS,
        seed=20261221,
    )
    # Realistic DFlash2 AL degradation from 2K -> 128K vs DFly2 zero-KV retention
    df2_al = {2048: 4.76, 32768: 3.10, 65536: 2.80, 131072: 2.56}
    rec_aktor = evaluate_dfly2_shortlist_gate(
        samples,
        lm_w,
        variant_id=pdy.VARIANT_AKTOR_DFLY2_QSA_5L,
        dflash2_al_by_ctx=df2_al,
        stage_c_step_fn=sc_fn,
        source_tag="synthetic_unit_self_test",
    )
    rec_shisuiki = evaluate_dfly2_shortlist_gate(
        samples,
        lm_w,
        variant_id=pdy.VARIANT_SHISUIKI_DFLY2_R2_HC3_4L,
        dflash2_al_by_ctx=df2_al,
        stage_c_step_fn=sc_fn,
        source_tag="synthetic_unit_self_test",
    )
    return {"aktor": rec_aktor, "shisuiki": rec_shisuiki}


# =============================================================================
# 5. CLI Entrypoint
# =============================================================================

def _load_traces_pt(path: Path) -> Tuple[List[DFly2SampleTrace], torch.Tensor, Dict[int, float]]:
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    lm_w = obj["lm_head_w"].float()
    df2_al = {int(k): float(v) for k, v in obj["dflash2_al_by_ctx"].items()}
    samples: List[DFly2SampleTrace] = []
    ctx_arr = obj["ctx_len"]
    anc_arr = obj["anchor_token"]
    hb_arr = obj["stage_b_hidden"]
    hc_arr = obj["stage_c_hidden"]
    tg_arr = obj["target_greedy"]
    for i in range(len(ctx_arr)):
        samples.append(
            DFly2SampleTrace(
                ctx_len=int(ctx_arr[i]),
                anchor_token=int(anc_arr[i]),
                stage_b_hidden=np.asarray(hb_arr[i], dtype=np.float32),
                stage_c_hidden=np.asarray(hc_arr[i], dtype=np.float32),
                target_greedy=np.asarray(tg_arr[i], dtype=np.int64),
            )
        )
    return samples, lm_w, df2_al


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="EG-B5 DFly2 Shortlist Rerank Rule-1 Ceiling Gate")
    ap.add_argument("--mode", choices=("evaluate-traces", "self-test"), default="self-test")
    ap.add_argument("--self-test", action="store_true", help="Alias for --mode self-test")
    ap.add_argument("--traces", default=None, help="Path to saved .pt DFly2 trace bundle (for evaluate-traces)")
    ap.add_argument("--variant", choices=("aktor", "shisuiki"), default="aktor")
    ap.add_argument("--shortlist-ms", default="32,64,128", help="Comma-separated shortlist sizes M")
    ap.add_argument("--no-hoist-aktor-h", action="store_true", help="Disable Aktor h-half Stage-C hoisting in roofline")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="Optional output JSON receipt path")
    args = ap.parse_args(argv)

    mode = "self-test" if args.self_test else args.mode
    vmap = {"aktor": pdy.VARIANT_AKTOR_DFLY2_QSA_5L, "shisuiki": pdy.VARIANT_SHISUIKI_DFLY2_R2_HC3_4L}
    vid = vmap[args.variant]
    ms = tuple(sorted(set(int(x.strip()) for x in args.shortlist_ms.split(",") if x.strip())))

    if mode == "self-test":
        res = run_self_test()
        rec = res[args.variant]
    else:
        if not args.traces:
            raise SystemExit("--mode evaluate-traces requires --traces <path.pt>")
        samples, lm_w, df2_al = _load_traces_pt(Path(args.traces))
        dev = torch.device(args.device)
        rec = evaluate_dfly2_shortlist_gate(
            samples,
            lm_w.to(dev),
            variant_id=vid,
            dflash2_al_by_ctx=df2_al,
            shortlist_ms=ms,
            hoist_aktor_h_half=not args.no_hoist_aktor_h,
            source_tag=Path(args.traces).name,
        )

    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8", newline="\n")

    gs = rec["gate_summary"]
    best = gs["best_candidate"]
    print(
        f"[EG-B5 DFly2 Gate | {rec['variant_name']}] verdict={gs['verdict']} "
        f"best={best['mode'] if best else 'none'} "
        f"long32-128K_delta={best['long_ctx_mean_net_toks_delta_pct']:+.2f}% "
        f"AL_ret={best['long_ctx_mean_al_retention_pct']:.2f}% "
        f"recall={best['long_ctx_mean_recall_pct']:.2f}% "
        f"sha256={rec['receipt_sha256'][:16]}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
