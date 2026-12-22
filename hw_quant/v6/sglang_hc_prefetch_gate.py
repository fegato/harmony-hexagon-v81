#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/v6/sglang_hc_prefetch_gate.py
======================================

Clean-Room Apache-2.0 Track-B Rule-1 Ceiling Gate for **EG-B4**:
  `sglang#59402`-style True Layer `L -> L+1` `hc_ffn` 4-Stream Router Lookahead
  MoE Prefetch Recall Check on `Harmony V6-B` (`Qwen4-35B-A3B`), targeted
  strictly at 12 GB phones where `V6-B` has partial UFS MoE spill.

Core Idea (`0 B` extra weights, zero training):
  In `Qwen4-35B-A3B`, the 4-stream Hyper-Connection residual `R in R^{4 x 2048}`
  propagates across layers. Right after Layer `L` completes MoE (`R_post_moe^(L)`
  = `R_in^(L+1)`), we run Layer `L+1`'s REAL `hc_ffn^(L+1)` (`mlp_hyper_connection`)
  + REAL `mlp.gate^(L+1)` (`[256, 2048]`) BEFORE Layer `L+1`'s GDN/QSA sequence
  mixer executes, predicting Layer `L+1`'s top-8 routed experts in time to overlap
  cold UFS 4.1 `O_DIRECT` expert fetches behind Layer `L+1` Attention.
  We also evaluate:
    - Early-window lookahead from `R_pre_moe^(L)` (overlaps BOTH Layer `L` MoE
      and Layer `L+1` Attention), and
    - Optional lightweight ridge-calibrated `x_ffn_hat -> x_ffn_true` correction.

Hard Rule-1 GO Gate:
  - Cold-miss `recall@16 >= 70.0%` (strictly beating rejected
    `NG-V5-ROUTING-ORACLE-8M` `cold_lr8_r16 = 38.87%` recorded in
    `hw_quant/v5/routing_oracle_ceiling.json` and `docs/NO_GO_GRAVEYARD.md`).
  - Explicitly accounts for Rule-2 UFS wasted-prefetch bandwidth & flash wear
    (false-positive non-resident experts per token) and separates the `L0 -> L1`
    PLE Engram boundary from `GDN -> GDN`, `GDN -> QSA`, and `QSA -> GDN`.

Modes:
  1. `--mode capture-and-gate` (Blackwell G4): streams a real `fitq` `V6-B`
     checkpoint 1 layer at a time (0 extra GPU VRAM), saves compact `.pt`
     routing trace bundle, and emits the deterministic JSON Rule-1 receipt.
  2. `--mode evaluate-traces` (CPU / GPU): evaluates a saved `.pt` routing
     trace bundle deterministically across 12 GB LRU & freq-tail regimes.
  3. `--self-test`: runs fast synthetic end-to-end verification locally.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import hashlib
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# 1. Frozen Qwen4 / Rule-1 Gate / NG-V5 Reference Constants
# =============================================================================

N_TRUNK_LAYERS = 40
N_EXPERTS = 256
MOE_TOP_K = 8
HC_COUNT = 4
HIDDEN_DIM = 2048
HC_LOW_RANK = 256
RMS_EPS = 1e-6

# Hard Rule-1 GO Threshold (verbatim from EG-B4 contract)
GATE_B4_COLD_RECALL16_MIN_PCT = 70.0

# Verbatim rejected baseline from `hw_quant/v5/routing_oracle_ceiling.json` (`NG-V5-ROUTING-ORACLE-8M`)
NG_V5_ORACLE_REF: Dict[str, Any] = {
    "id": "NG-V5-ROUTING-ORACLE-8M",
    "source": "hw_quant/v5/routing_oracle_ceiling.json",
    "oracle_ram_mib": 8.44,
    "L1_cold_lr8_r8_pct": 27.26,
    "L1_cold_lr8_r16_pct": 38.87,
    "L1_all_lr8_r8_pct": 40.81,
    "L1_all_lr8_r16_pct": 54.38,
    "L1_all_lin_r8_pct": 47.50,
    "L1_all_lin_r16_pct": 61.76,
}

# Rule-2 UFS 4.1 12 GB phone partial-spill latency constants (`docs/NO_GO_GRAVEYARD.md` & `SPEC_HARMONY_V6.md`)
V6B_AVG_EXPERT_MIB = 0.8811  # ~902 KiB avg V6-B expert (881.1 KiB incremental / 1024)
UFS41_QD8_MS_PER_EXPERT = 0.341  # live SM8850 UFS 4.1 QD8 cold expert fault (~341 us/exp)
GDN_ATTN_WINDOW_MS = 0.55  # Layer L+1 GDN attention compute window (overlap budget)
QSA_ATTN_WINDOW_MS = 0.65  # Layer L+1 QSA attention compute window (overlap budget)

DOMAINS: Tuple[str, ...] = ("code", "math", "json", "arabic", "general")


def classify_domain(meta: Any, idx: int) -> str:
    """Deterministically map metadata to 5 held-out domains."""
    s = str(meta).lower()
    if any(k in s for k in ("arabic", "ar_", "_ar", "saudi", "gulf", "msa", "turath")):
        return "arabic"
    if any(k in s for k in ("json", "tool", "agent", "func", "mcp", "schema", "bfcl", "api")):
        return "json"
    if any(k in s for k in ("code", "python", "cpp", "rust", "github", "swe", "humaneval", "mbpp", "bash")):
        return "code"
    if any(k in s for k in ("math", "gsm", "aime", "proof", "theorem", "calc", "olympiad", "algebra")):
        return "math"
    if any(k in s for k in ("general", "chat", "wiki", "prose", "reason", "instruct", "book", "news")):
        return "general"
    return DOMAINS[idx % len(DOMAINS)]


def layer_transition_kind(dst_layer: int) -> str:
    """Classify transition `(dst_layer - 1) -> dst_layer` for `Qwen4-35B-A3B` (`L % 4 == 3` is QSA)."""
    if dst_layer == 1:
        return "L0_to_L1_PLE_engram"
    src_is_qsa = ((dst_layer - 1) % 4) == 3
    dst_is_qsa = (dst_layer % 4) == 3
    if src_is_qsa and not dst_is_qsa:
        return "QSA_to_GDN"
    if (not src_is_qsa) and dst_is_qsa:
        return "GDN_to_QSA"
    return "GDN_to_GDN"


# =============================================================================
# 2. Exact Qwen4 4-Stream `hc_ffn` Math (`docs/QWEN4_MATH_SPEC.md` §3.1)
# =============================================================================

def hc_ffn_read_4stream(
    r_state: torch.Tensor,  # [..., HC * N]
    w_norm: torch.Tensor,  # [HC * N]
    w_down: torch.Tensor,  # [LR, HC * N]
    w_up: torch.Tensor,  # [HC * N, LR]
    *,
    hc_count: int = HC_COUNT,
    eps: float = RMS_EPS,
    gemma_plus_one: bool = True,
) -> torch.Tensor:
    """
    Exact Qwen4 4-stream Hyper-Connection Read (`HC_Read` without inject):
      1. Per-stream grouped RMSNorm over `hc_count` independent slices of width `N`.
      2. `lo = silu((W_down @ hn_flat) / hc_count)`.
      3. `u = (W_up @ lo).unflatten(-1, (hc_count, N))`.
      4. `mixed = (1 / hc_count) * sum_c sigmoid(u[c]) * hn[c]`.
    Matches `docs/QWEN4_MATH_SPEC.md` §3.1 verbatim.
    """
    orig_shape = r_state.shape[:-1]
    hc_dim = int(r_state.shape[-1])
    if hc_dim % hc_count != 0:
        raise ValueError(f"r_state last dim {hc_dim} not divisible by hc_count={hc_count}")
    n_dim = hc_dim // hc_count

    rf = r_state.float().reshape(*orig_shape, hc_count, n_dim)
    wn = w_norm.float().reshape(hc_count, n_dim)
    if gemma_plus_one:
        wn = wn + 1.0

    inv_rms = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    hn = rf * inv_rms * wn  # [..., HC, N]
    hn_flat = hn.reshape(*orig_shape, hc_dim)

    inv_hc = 1.0 / float(hc_count)
    lo = F.silu(F.linear(hn_flat, w_down.float()) * inv_hc)  # [..., LR]
    u = F.linear(lo, w_up.float()).reshape(*orig_shape, hc_count, n_dim)
    mixed = (torch.sigmoid(u) * hn).mean(dim=-2)  # [..., N]
    return mixed.to(r_state.dtype)


def invoke_layer_hc_ffn_and_router(
    layer: nn.Module,
    r_state: torch.Tensor,  # [B, S, 4*2048]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Execute a live Qwen4 `layer.mlp_hyper_connection` + `layer.mlp.gate` on an arbitrary
    4-stream residual `r_state` (`R_post_moe^(L-1)` or `R_pre_moe^(L-1)`) without mutating
    layer state. Falls back transparently to exact `hc_ffn_read_4stream` if the HF module
    returns a tuple or exposes raw weights.
    Returns `(x_ffn [B, S, 2048], router_logits [B, S, 256])` in float32.
    """
    hc_mod = getattr(layer, "mlp_hyper_connection", None)
    mlp_mod = getattr(layer, "mlp", None)
    gate_mod = getattr(mlp_mod, "gate", None) if mlp_mod is not None else None
    if hc_mod is None or gate_mod is None:
        raise AttributeError("Layer must expose both `mlp_hyper_connection` and `mlp.gate`")

    x_ffn: Optional[torch.Tensor] = None
    try:
        out_hc = hc_mod(r_state)
        if isinstance(out_hc, tuple):
            # HF Qwen4MoeTextGatedResidual returns `(mixed, inject)` or `(mixed, ...)`
            x_ffn = out_hc[0]
        elif isinstance(out_hc, torch.Tensor):
            x_ffn = out_hc
    except Exception:
        x_ffn = None

    if x_ffn is None or x_ffn.shape[-1] != r_state.shape[-1] // HC_COUNT:
        # Exact mathematical fallback using module parameters verbatim
        w_norm = hc_mod.hc_norm.weight
        w_down = hc_mod.input_mix_weight_down.weight
        w_up = hc_mod.input_mix_weight_up.weight
        # Detect Gemma +1 offset vs pre-folded norm by checking module class / attr
        plus_one = not bool(getattr(hc_mod.hc_norm, "is_prefolded", False))
        eps = float(getattr(hc_mod.hc_norm, "eps", RMS_EPS))
        x_ffn = hc_ffn_read_4stream(r_state, w_norm, w_down, w_up, eps=eps, gemma_plus_one=plus_one)

    gate_out = gate_mod(x_ffn)
    router_logits = gate_out[0] if isinstance(gate_out, tuple) else gate_out
    return x_ffn.float(), router_logits.float()


# =============================================================================
# 3. Exact Per-Layer LRU & Cold-Tail Recall Evaluators + Rule-2 UFS Accounting
# =============================================================================

class ExpertLRUCache:
    """Exact per-layer LRU cache over `256` MoE experts for 12 GB partial-spill simulation."""

    def __init__(self, capacity: int) -> None:
        self.capacity = max(0, int(capacity))
        self._od: OrderedDict[int, None] = OrderedDict()

    def contains(self, expert_id: int) -> bool:
        return int(expert_id) in self._od

    def touch_batch(self, expert_ids: Sequence[int]) -> Tuple[int, List[int]]:
        """
        Check membership BEFORE updating LRU for a single token's top-8 experts,
        then insert/promote all `expert_ids` into the LRU.
        Returns `(n_hits, missed_expert_ids)`.
        """
        misses: List[int] = []
        hits = 0
        for e in expert_ids:
            ei = int(e)
            if ei in self._od:
                hits += 1
            else:
                misses.append(ei)
        if self.capacity > 0:
            for e in expert_ids:
                ei = int(e)
                if ei in self._od:
                    self._od.move_to_end(ei)
                else:
                    self._od[ei] = None
                    if len(self._od) > self.capacity:
                        self._od.popitem(last=False)
        return hits, misses


def evaluate_layer_lookahead_recall(
    true_top8: np.ndarray,  # [N_tok, 8] int
    pred_top_k: np.ndarray,  # [N_tok, K_pred] int (K_pred >= 16)
    *,
    train_split_n: int,
    lru_capacity: int = 160,
    freq_hot_k: int = 128,
) -> Dict[str, Any]:
    """
    Evaluate exact all-expert & cold-miss recall (`@8`, `@12`, `@16`) plus Rule-2
    UFS wasted-prefetch count for a single layer transition `L -> L+1`.

    - Strictly warms the LRU cache and computes hot-frequency table on `[:train_split_n]`.
    - Measures ALL metrics strictly on held-out tokens `[train_split_n:]`.
    - Computes BOTH:
        (1) Raw `pred_topK` recall on cold misses (apples-to-apples with `NG-V5-ROUTING-ORACLE-8M`),
        (2) Cache-aware `non_resident_topK` recall (skipping predicted experts already in RAM LRU!),
        (3) `freq_tail_cold` recall on the cold frequency tail (`256 - freq_hot_k` rarest experts).
    """
    n_tok = int(true_top8.shape[0])
    k_pred = int(pred_top_k.shape[1])
    if k_pred < 16:
        raise ValueError(f"pred_top_k must provide at least top-16 predictions, got {k_pred}")
    n_tr = max(1, min(n_tok - 1, int(train_split_n)))

    # 1. Warm LRU cache & count train expert frequencies strictly on train prefix
    lru = ExpertLRUCache(capacity=lru_capacity)
    freq = np.zeros(N_EXPERTS, dtype=np.int64)
    for t in range(n_tr):
        row = true_top8[t]
        lru.touch_batch(row)
        for e in row:
            ei = int(e)
            if 0 <= ei < N_EXPERTS:
                freq[ei] += 1
    hot_freq_set = set(int(x) for x in np.argsort(-freq, kind="mergesort")[:freq_hot_k].tolist())

    # 2. Evaluate strictly on held-out tokens [n_tr .. n_tok)
    n_eval = n_tok - n_tr
    all_total = 0
    all_hits = {8: 0, 12: 0, 16: 0}

    lru_miss_total = 0
    lru_hit_total = 0
    lru_raw_hits = {8: 0, 12: 0, 16: 0}
    lru_filt_hits = {8: 0, 12: 0, 16: 0}
    wasted_prefetch_raw16 = 0
    wasted_prefetch_raw8 = 0
    issued_prefetch_raw16 = 0

    freq_cold_total = 0
    freq_cold_hits = {8: 0, 12: 0, 16: 0}

    for t in range(n_tr, n_tok):
        truth = [int(x) for x in true_top8[t].tolist()]
        truth_set = set(truth)
        preds = [int(x) for x in pred_top_k[t].tolist()]
        p8 = set(preds[:8])
        p12 = set(preds[:12])
        p16 = set(preds[:16])

        # All-expert recall
        all_total += len(truth)
        all_hits[8] += len(truth_set & p8)
        all_hits[12] += len(truth_set & p12)
        all_hits[16] += len(truth_set & p16)

        # Cache-aware non-resident predicted list (before LRU update!)
        non_res_preds = [e for e in preds if not lru.contains(e)]
        nr8 = set(non_res_preds[:8])
        nr12 = set(non_res_preds[:12])
        nr16 = set(non_res_preds[:16])

        # Wasted prefetches if prefetching all non-resident experts inside pred_top16 / pred_top8
        nr_in_p16 = [e for e in preds[:16] if not lru.contains(e)]
        nr_in_p8 = [e for e in preds[:8] if not lru.contains(e)]
        issued_prefetch_raw16 += len(nr_in_p16)
        wasted_prefetch_raw16 += sum(1 for e in nr_in_p16 if e not in truth_set)
        wasted_prefetch_raw8 += sum(1 for e in nr_in_p8 if e not in truth_set)

        # Check LRU hits/misses and advance LRU state
        n_hit, misses = lru.touch_batch(truth)
        lru_hit_total += n_hit
        if misses:
            mset = set(misses)
            lru_miss_total += len(misses)
            lru_raw_hits[8] += len(mset & p8)
            lru_raw_hits[12] += len(mset & p12)
            lru_raw_hits[16] += len(mset & p16)
            lru_filt_hits[8] += len(mset & nr8)
            lru_filt_hits[12] += len(mset & nr12)
            lru_filt_hits[16] += len(mset & nr16)

        # Frequency-tail cold misses
        fc = [e for e in truth if e not in hot_freq_set]
        if fc:
            fset = set(fc)
            freq_cold_total += len(fc)
            freq_cold_hits[8] += len(fset & p8)
            freq_cold_hits[12] += len(fset & p12)
            freq_cold_hits[16] += len(fset & p16)

    def _pct(num: int, den: int) -> float:
        return round(100.0 * float(num) / float(den), 4) if den > 0 else 0.0

    lru_hit_rate_pct = _pct(lru_hit_total, all_total)
    wasted_per_tok_16 = round(float(wasted_prefetch_raw16) / max(n_eval, 1), 4)
    wasted_per_tok_8 = round(float(wasted_prefetch_raw8) / max(n_eval, 1), 4)
    issued_per_tok_16 = round(float(issued_prefetch_raw16) / max(n_eval, 1), 4)
    misses_per_tok = round(float(lru_miss_total) / max(n_eval, 1), 4)

    return {
        "n_eval_tokens": n_eval,
        "lru_capacity": int(lru_capacity),
        "lru_hit_rate_pct": lru_hit_rate_pct,
        "lru_misses_total": int(lru_miss_total),
        "lru_misses_per_tok": misses_per_tok,
        "all_recall_8_pct": _pct(all_hits[8], all_total),
        "all_recall_12_pct": _pct(all_hits[12], all_total),
        "all_recall_16_pct": _pct(all_hits[16], all_total),
        "lru_cold_recall_8_pct": _pct(lru_raw_hits[8], lru_miss_total),
        "lru_cold_recall_12_pct": _pct(lru_raw_hits[12], lru_miss_total),
        "lru_cold_recall_16_pct": _pct(lru_raw_hits[16], lru_miss_total),
        "lru_filtered_cold_recall_8_pct": _pct(lru_filt_hits[8], lru_miss_total),
        "lru_filtered_cold_recall_12_pct": _pct(lru_filt_hits[12], lru_miss_total),
        "lru_filtered_cold_recall_16_pct": _pct(lru_filt_hits[16], lru_miss_total),
        "freq_cold_total": int(freq_cold_total),
        "freq_cold_recall_8_pct": _pct(freq_cold_hits[8], freq_cold_total),
        "freq_cold_recall_12_pct": _pct(freq_cold_hits[12], freq_cold_total),
        "freq_cold_recall_16_pct": _pct(freq_cold_hits[16], freq_cold_total),
        "ufs_issued_prefetch_per_tok_r16": issued_per_tok_16,
        "ufs_wasted_prefetch_per_tok_r16": wasted_per_tok_16,
        "ufs_wasted_prefetch_per_tok_r8": wasted_per_tok_8,
        "ufs_wasted_mib_per_tok_r16": round(wasted_per_tok_16 * V6B_AVG_EXPERT_MIB, 4),
    }


def _fit_ridge_x_corrector_and_predict(
    x_hat: np.ndarray,  # [N_tok, D]
    x_true: np.ndarray,  # [N_tok, D]
    w_router: np.ndarray,  # [256, D]
    train_split_n: int,
    *,
    ridge_lambda: float = 10.0,
    top_k_out: int = 32,
) -> np.ndarray:
    """
    Optional lightweight residual ridge calibration `x_corr = x_hat + (x_hat @ W_delta + b)`
    fitted strictly on `[:train_split_n]` and evaluated on all tokens `[0..N_tok)` so
    caller scores `[train_split_n:]` with zero leakage.
    """
    xh = np.asarray(x_hat, dtype=np.float64)
    xt = np.asarray(x_true, dtype=np.float64)
    wr = np.asarray(w_router, dtype=np.float64)
    n_tr = max(1, min(xh.shape[0] - 1, int(train_split_n)))
    d = xh.shape[1]

    # Fit residual delta = x_true - x_hat on train split with intercept
    xh_tr = np.concatenate([xh[:n_tr], np.ones((n_tr, 1), dtype=np.float64)], axis=1)
    res_tr = xt[:n_tr] - xh[:n_tr]
    reg = np.eye(d + 1, dtype=np.float64) * float(ridge_lambda)
    reg[-1, -1] = 1e-4
    gram = xh_tr.T @ xh_tr + reg
    rhs = xh_tr.T @ res_tr
    try:
        sol = np.linalg.solve(gram, rhs)  # [D+1, D]
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(gram, rhs, rcond=None)[0]

    xh_all = np.concatenate([xh, np.ones((xh.shape[0], 1), dtype=np.float64)], axis=1)
    x_corr = xh + xh_all @ sol
    logits = x_corr @ wr.T  # [N_tok, 256]
    k_eff = min(int(top_k_out), logits.shape[1])
    # Exact descending top-k per row
    part = np.argpartition(-logits, kth=k_eff - 1, axis=-1)[:, :k_eff]
    part_vals = np.take_along_axis(logits, part, axis=-1)
    order = np.argsort(-part_vals, axis=-1, kind="mergesort")
    return np.take_along_axis(part, order, axis=-1).astype(np.int16)


# =============================================================================
# 4. Complete EG-B4 Gate Evaluator (Traces -> Deterministic JSON Receipt)
# =============================================================================

def _aggregate_layer_metrics(layer_rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    """Compute micro-averaged cold-miss recall and macro-averaged all-expert metrics across layers."""
    if not layer_rows:
        return {}
    keys_macro = (
        "lru_hit_rate_pct",
        "lru_misses_per_tok",
        "all_recall_8_pct",
        "all_recall_12_pct",
        "all_recall_16_pct",
        "lru_cold_recall_8_pct",
        "lru_cold_recall_12_pct",
        "lru_cold_recall_16_pct",
        "lru_filtered_cold_recall_8_pct",
        "lru_filtered_cold_recall_16_pct",
        "freq_cold_recall_8_pct",
        "freq_cold_recall_16_pct",
        "ufs_issued_prefetch_per_tok_r16",
        "ufs_wasted_prefetch_per_tok_r16",
        "ufs_wasted_prefetch_per_tok_r8",
        "ufs_wasted_mib_per_tok_r16",
    )
    out = {k: round(float(np.mean([float(r[k]) for r in layer_rows])), 4) for k in keys_macro}
    # Micro-weighted cold recall weighted by actual cold miss counts per layer
    tot_miss = sum(int(r["lru_misses_total"]) for r in layer_rows)
    if tot_miss > 0:
        micro_r8 = sum(float(r["lru_cold_recall_8_pct"]) * int(r["lru_misses_total"]) for r in layer_rows) / tot_miss
        micro_r16 = sum(float(r["lru_cold_recall_16_pct"]) * int(r["lru_misses_total"]) for r in layer_rows) / tot_miss
        micro_fr16 = (
            sum(float(r["lru_filtered_cold_recall_16_pct"]) * int(r["lru_misses_total"]) for r in layer_rows)
            / tot_miss
        )
    else:
        micro_r8 = micro_r16 = micro_fr16 = 0.0
    out["lru_cold_recall_8_micro_pct"] = round(micro_r8, 4)
    out["lru_cold_recall_16_micro_pct"] = round(micro_r16, 4)
    out["lru_filtered_cold_recall_16_micro_pct"] = round(micro_fr16, 4)
    out["n_layers"] = len(layer_rows)
    return out


def evaluate_hc_prefetch_traces(
    trace_bundle: Mapping[str, Any],
    *,
    train_frac: float = 0.50,
    primary_lru_capacity: int = 160,
    lru_capacity_sweep: Sequence[int] = (128, 160, 192, 208),
    freq_hot_k: int = 128,
    eval_ridge_calibration: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate `L -> L+1` `hc_ffn` 4-stream router lookahead on a routing trace bundle:
      - `layers`: list of destination layer indices `dst_l` (`1..39`, predicting `dst_l` from `dst_l - 1`)
      - `true_top8`: dict `{dst_l: [N_tok, 8] int16}`
      - `pred_post_top32`: dict `{dst_l: [N_tok, K>=16] int16}` (`R_post_moe^(L)` -> `hc_ffn^(L+1)`)
      - `pred_pre_top32`: optional dict `{dst_l: [N_tok, K>=16] int16}` (`R_pre_moe^(L)` -> `hc_ffn^(L+1)`)
      - `x_ffn_hat_post`, `x_ffn_true`, `router_w`: optional dicts for lightweight ridge calibration ablation
      - `domains`: optional per-token domain labels (`[N_tok]`)
    Returns a deterministic JSON Rule-1 GO/NO-GO receipt.
    """
    def _to_np(x: Any, dtype: Any) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().float().numpy().astype(dtype) if dtype in (np.float32, np.float64) else x.detach().cpu().numpy().astype(dtype)
        return np.asarray(x, dtype=dtype)

    raw_true = trace_bundle["true_top8"]
    raw_post = trace_bundle["pred_post_top32"]
    raw_pre = trace_bundle.get("pred_pre_top32") or {}
    raw_xh = trace_bundle.get("x_ffn_hat_post") or {}
    raw_xt = trace_bundle.get("x_ffn_true") or {}
    raw_rw = trace_bundle.get("router_w") or {}

    dst_layers = sorted(int(k) for k in raw_true.keys())
    if not dst_layers:
        raise ValueError("trace_bundle['true_top8'] is empty")

    first_key = dst_layers[0] if dst_layers[0] in raw_true else str(dst_layers[0])
    n_tok = int(_to_np(raw_true[first_key], np.int16).shape[0])
    n_tr = max(1, min(n_tok - 1, int(round(n_tok * float(train_frac)))))
    n_eval = n_tok - n_tr

    def _get_l(d: Mapping[Any, Any], lid: int) -> Optional[Any]:
        if lid in d:
            return d[lid]
        if str(lid) in d:
            return d[str(lid)]
        return None

    # 1. Primary LRU capacity evaluation per layer for post_moe, pre_moe, and optional calibrated
    per_layer_post: List[Dict[str, Any]] = []
    per_layer_pre: List[Dict[str, Any]] = []
    per_layer_cal: List[Dict[str, Any]] = []

    for lid in dst_layers:
        t8 = _to_np(_get_l(raw_true, lid), np.int16)
        p_post = _to_np(_get_l(raw_post, lid), np.int16)
        kind = layer_transition_kind(lid)

        m_post = evaluate_layer_lookahead_recall(
            t8, p_post, train_split_n=n_tr, lru_capacity=primary_lru_capacity, freq_hot_k=freq_hot_k
        )
        m_post["dst_layer"] = int(lid)
        m_post["src_layer"] = int(lid - 1)
        m_post["transition_kind"] = kind
        per_layer_post.append(m_post)

        p_pre_obj = _get_l(raw_pre, lid)
        if p_pre_obj is not None:
            p_pre = _to_np(p_pre_obj, np.int16)
            m_pre = evaluate_layer_lookahead_recall(
                t8, p_pre, train_split_n=n_tr, lru_capacity=primary_lru_capacity, freq_hot_k=freq_hot_k
            )
            m_pre["dst_layer"] = int(lid)
            m_pre["src_layer"] = int(lid - 1)
            m_pre["transition_kind"] = kind
            per_layer_pre.append(m_pre)

        if eval_ridge_calibration:
            xh_o, xt_o, rw_o = _get_l(raw_xh, lid), _get_l(raw_xt, lid), _get_l(raw_rw, lid)
            if xh_o is not None and xt_o is not None and rw_o is not None:
                p_cal = _fit_ridge_x_corrector_and_predict(
                    _to_np(xh_o, np.float32),
                    _to_np(xt_o, np.float32),
                    _to_np(rw_o, np.float32),
                    train_split_n=n_tr,
                )
                m_cal = evaluate_layer_lookahead_recall(
                    t8, p_cal, train_split_n=n_tr, lru_capacity=primary_lru_capacity, freq_hot_k=freq_hot_k
                )
                m_cal["dst_layer"] = int(lid)
                m_cal["src_layer"] = int(lid - 1)
                m_cal["transition_kind"] = kind
                per_layer_cal.append(m_cal)

    agg_post_all = _aggregate_layer_metrics(per_layer_post)
    agg_post_no_ple = _aggregate_layer_metrics([r for r in per_layer_post if r["dst_layer"] != 1])
    agg_pre_all = _aggregate_layer_metrics(per_layer_pre) if per_layer_pre else None
    agg_cal_all = _aggregate_layer_metrics(per_layer_cal) if per_layer_cal else None

    # Transition-bucket breakdown (L0->L1 PLE vs GDN->GDN vs GDN->QSA vs QSA->GDN)
    by_transition: Dict[str, Dict[str, float]] = {}
    for kind in sorted(set(r["transition_kind"] for r in per_layer_post)):
        by_transition[kind] = _aggregate_layer_metrics([r for r in per_layer_post if r["transition_kind"] == kind])

    # 2. LRU capacity sweep (12 GB partial-spill sensitivity) on primary zero-shot post_moe
    lru_sweep_summary: Dict[str, Any] = {}
    for cap in sorted(set(list(lru_capacity_sweep) + [primary_lru_capacity])):
        rows_c: List[Dict[str, Any]] = []
        for lid in dst_layers:
            t8 = _to_np(_get_l(raw_true, lid), np.int16)
            p_post = _to_np(_get_l(raw_post, lid), np.int16)
            rows_c.append(
                evaluate_layer_lookahead_recall(t8, p_post, train_split_n=n_tr, lru_capacity=int(cap), freq_hot_k=freq_hot_k)
            )
        lru_sweep_summary[f"cap_{int(cap)}"] = _aggregate_layer_metrics(rows_c)

    # 3. Rule-2 UFS 4.1 Overlap & Wasted-Prefetch Accounting (12 GB phone)
    mean_miss_per_layer = float(agg_post_all["lru_misses_per_tok"])
    mean_r16_cold = float(agg_post_all["lru_cold_recall_16_micro_pct"])
    mean_r8_cold = float(agg_post_all["lru_cold_recall_8_micro_pct"])
    mean_wasted_per_layer = float(agg_post_all["ufs_wasted_prefetch_per_tok_r16"])
    mean_issued_per_layer = float(agg_post_all["ufs_issued_prefetch_per_tok_r16"])

    # Per-layer UFS stall without vs with overlap behind Layer L+1 GDN/QSA Attention (~0.575 ms avg window)
    avg_attn_window_ms = 0.75 * GDN_ATTN_WINDOW_MS + 0.25 * QSA_ATTN_WINDOW_MS
    ufs_stall_no_prefetch_ms_per_tok = len(dst_layers) * mean_miss_per_layer * UFS41_QD8_MS_PER_EXPERT
    hidden_hits_per_layer = mean_miss_per_layer * (mean_r16_cold / 100.0)
    # Overlap limited by attention window AND UFS queue saturation from wasted prefetches
    total_pref_time_per_layer = mean_issued_per_layer * UFS41_QD8_MS_PER_EXPERT
    overlap_eff = min(1.0, avg_attn_window_ms / max(total_pref_time_per_layer, 1e-6))
    saved_ms_per_tok = len(dst_layers) * hidden_hits_per_layer * UFS41_QD8_MS_PER_EXPERT * overlap_eff
    wasted_ufs_mib_per_tok = len(dst_layers) * mean_wasted_per_layer * V6B_AVG_EXPERT_MIB

    # 4. Hard Rule-1 GO / NO-GO Gate Check (strict primary micro-weighted cold_recall@16 >= 70.0%)
    primary_cold_r16_pct = mean_r16_cold
    primary_cold_r8_pct = mean_r8_cold
    delta_vs_ng_v5_r16_pp = round(primary_cold_r16_pct - NG_V5_ORACLE_REF["L1_cold_lr8_r16_pct"], 4)
    delta_vs_ng_v5_r8_pp = round(primary_cold_r8_pct - NG_V5_ORACLE_REF["L1_cold_lr8_r8_pct"], 4)

    zero_shot_post_pass = bool(primary_cold_r16_pct >= GATE_B4_COLD_RECALL16_MIN_PCT)
    zero_shot_pre_pass = bool(
        agg_pre_all is not None and float(agg_pre_all["lru_cold_recall_16_micro_pct"]) >= GATE_B4_COLD_RECALL16_MIN_PCT
    )
    cal_pass = bool(
        agg_cal_all is not None and float(agg_cal_all["lru_cold_recall_16_micro_pct"]) >= GATE_B4_COLD_RECALL16_MIN_PCT
    )

    if zero_shot_post_pass:
        verdict = "GO_ZERO_SHOT_HC_FFN_PREFETCH"
        recommended_action = (
            f"Rule-1 GO PASSED (0 B extra RAM): cold_recall@16 = {primary_cold_r16_pct:.2f}% >= 70.0% "
            f"(+{delta_vs_ng_v5_r16_pp:.2f} pp vs NG-V5-ROUTING-ORACLE-8M 38.87%). Wire 12 GB partial-spill UFS prefetch."
        )
    elif cal_pass:
        verdict = "CONDITIONAL_GO_CALIBRATED_ONLY"
        recommended_action = (
            f"Zero-shot cold_recall@16 = {primary_cold_r16_pct:.2f}% < 70.0%, but calibrated corrector passed "
            f"({agg_cal_all['lru_cold_recall_16_micro_pct']:.2f}%). Gate RAM overhead before enabling on 12 GB phones."
        )
    else:
        verdict = "NO_GO"
        recommended_action = (
            f"Rule-1 NO-GO: cold_recall@16 = {primary_cold_r16_pct:.2f}% < 70.0% gate "
            f"(vs NG-V5-ROUTING-ORACLE-8M 38.87%). Skip UFS lookahead prefetch; keep domain-LRU + .q4p pre-warm."
        )

    receipt: Dict[str, Any] = {
        "schema_version": "harmony.eg_b4.sglang_hc_prefetch_receipt.v1",
        "trace_source": str(trace_bundle.get("source_tag", "unspecified")),
        "n_tokens_total": n_tok,
        "n_tokens_train_warmup": n_tr,
        "n_tokens_eval": n_eval,
        "n_transitions_evaluated": len(dst_layers),
        "primary_lru_capacity": int(primary_lru_capacity),
        "freq_hot_k": int(freq_hot_k),
        "ng_v5_oracle_reference": NG_V5_ORACLE_REF,
        "hc_ffn_zero_shot_post_moe": {
            "extra_ram_mib": 0.0,
            "summary_all_layers": agg_post_all,
            "summary_excl_l0_to_l1_ple": agg_post_no_ple,
            "by_transition_kind": by_transition,
            "lru_capacity_sweep": lru_sweep_summary,
            "per_layer": per_layer_post,
        },
        "hc_ffn_zero_shot_pre_moe": (
            {"extra_ram_mib": 0.0, "summary_all_layers": agg_pre_all, "per_layer": per_layer_pre}
            if agg_pre_all is not None
            else None
        ),
        "hc_ffn_ridge_calibrated_post_moe": (
            {"summary_all_layers": agg_cal_all, "per_layer": per_layer_cal} if agg_cal_all is not None else None
        ),
        "rule2_ufs_12gb_accounting": {
            "ufs_stall_no_prefetch_ms_per_tok": round(ufs_stall_no_prefetch_ms_per_tok, 3),
            "modeled_overlap_saved_ms_per_tok": round(saved_ms_per_tok, 3),
            "modeled_overlap_efficiency": round(overlap_eff, 4),
            "wasted_ufs_read_mib_per_tok_r16": round(wasted_ufs_mib_per_tok, 3),
            "mean_issued_prefetch_per_layer_r16": round(mean_issued_per_layer, 4),
            "mean_wasted_prefetch_per_layer_r16": round(mean_wasted_per_layer, 4),
        },
        "gate_summary": {
            "hard_gate_cold_recall16_min_pct": GATE_B4_COLD_RECALL16_MIN_PCT,
            "primary_cold_recall_8_pct": primary_cold_r8_pct,
            "primary_cold_recall_16_pct": primary_cold_r16_pct,
            "delta_vs_ng_v5_oracle_r8_pp": delta_vs_ng_v5_r8_pp,
            "delta_vs_ng_v5_oracle_r16_pp": delta_vs_ng_v5_r16_pp,
            "zero_shot_post_moe_pass": zero_shot_post_pass,
            "zero_shot_pre_moe_pass": zero_shot_pre_pass,
            "calibrated_post_moe_pass": cal_pass,
            "verdict": verdict,
            "recommended_action": recommended_action,
        },
    }

    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    return receipt


# =============================================================================
# 5. Blackwell G4 Streaming Capture on Real `V6-B` `fitq` Checkpoint (O(1) VRAM)
# =============================================================================

def _open_hx_file(fitq_model_dir: Path, device: torch.device):
    dev_str = str(device)
    try:
        from fitq.format.reader import HxFile  # type: ignore[import-not-found]
        return HxFile(str(fitq_model_dir), device=dev_str)
    except ImportError:
        from fitq.format.container import HxFile, resolve_weights_path  # type: ignore[import-not-found]
        return HxFile(str(resolve_weights_path(str(fitq_model_dir))), device=dev_str)


def capture_v6b_hc_prefetch_traces(
    fitq_repo_dir: Path,
    model_dir: Path,
    fitq_model_dir: Path,
    *,
    n_rows: int = 16,
    seq_len: int = 512,
    batch_size: int = 2,
    activation: str = "a8",
    tokens_pt: Optional[Path] = None,
    device: str = "cuda:0",
    top_k_save: int = 32,
    save_x_for_calib: bool = False,
    save_traces: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Stream a real `Harmony V6-B` (`fitq` `HxFile`) checkpoint 1 layer at a time on
    Blackwell G4 (`0` extra GPU VRAM):
      - At layer `l_idx >= 1`, `h_cpu` holds exact `R_post_moe^(l_idx - 1)` (`R_in^(l_idx)`),
        and `prev_r_pre_moe_cpu` holds exact `R_pre_moe^(l_idx - 1)` captured right before
        layer `l_idx - 1`'s `mlp_hyper_connection`.
      - Feeds BOTH directly into `layer.mlp_hyper_connection` + `layer.mlp.gate` of `l_idx`
        to record exact `pred_post_top32[l_idx]` and `pred_pre_top32[l_idx]`!
      - Runs `layer` normally while hooking `layer.mlp.gate` to capture exact ground-truth
        `true_top8[l_idx]` and `layer.mlp_hyper_connection` input for `l_idx + 1`.
    """
    repo_s = str(fitq_repo_dir.resolve())
    if repo_s not in sys.path:
        sys.path.insert(0, repo_s)

    from fitq.convert.arch import load_arch  # type: ignore[import-not-found]
    from fitq.eval import _apply_hx_layer  # type: ignore[import-not-found]
    from fitq.eval_text import _load_eval_tokens  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16

    if tokens_pt is not None and tokens_pt.is_file():
        obj = torch.load(str(tokens_pt), map_location="cpu", weights_only=False)
        ids = (obj["ids"] if isinstance(obj, dict) else obj)[:n_rows, :seq_len].long().contiguous()
    else:
        default_eval_gz = fitq_repo_dir / "fitq" / "text" / "default_eval.jsonl.gz"
        eval_src = [str(default_eval_gz)] if default_eval_gz.is_file() else ["default"]
        eval_sig = inspect.signature(_load_eval_tokens).parameters
        eval_kw: Dict[str, Any] = {"max_rows": int(n_rows), "seq_len": int(seq_len)}
        for opt_k, opt_v in (("score_tokens", "auto"), ("kl_mask", "auto"), ("trust_remote_code", True)):
            if opt_k in eval_sig:
                eval_kw[opt_k] = opt_v
        ids, _vm, _sm, _info = _load_eval_tokens(eval_src, str(model_dir), **eval_kw)
        ids = ids[:n_rows, :seq_len].long().contiguous()

    bsz, slen = int(ids.shape[0]), int(ids.shape[1])
    load_sig = inspect.signature(load_arch).parameters
    arch_kw: Dict[str, Any] = {"device": dev, "dtype": dt}
    if "expert_source" in load_sig:
        arch_kw["expert_source"] = "copy"
    arch = load_arch(str(model_dir), **arch_kw)
    if hasattr(arch, "expert_source"):
        arch.expert_source = "copy"
    takes_app = "app" in inspect.signature(arch.run_layer).parameters
    hx = _open_hx_file(fitq_model_dir, device=dev)
    lin_names = hx.linear_names()

    true_top8: Dict[int, torch.Tensor] = {}
    pred_post_top32: Dict[int, torch.Tensor] = {}
    pred_pre_top32: Dict[int, torch.Tensor] = {}
    x_hat_post_map: Dict[int, torch.Tensor] = {}
    x_true_map: Dict[int, torch.Tensor] = {}
    router_w_map: Dict[int, torch.Tensor] = {}

    try:
        with torch.no_grad():
            h_cpu = torch.empty((bsz, slen, arch.W), dtype=dt, device="cpu")
            for i0 in range(0, bsz, batch_size):
                i1 = min(bsz, i0 + batch_size)
                h_cpu[i0:i1] = arch.embed(ids[i0:i1]).to("cpu")

            prev_r_pre_moe_cpu: Optional[torch.Tensor] = None

            for l_idx in range(arch.n_layers):
                layer = arch.build_layer(l_idx)
                _apply_hx_layer(arch, layer, l_idx, hx, lin_names, activation=activation)

                # Step A: Evaluate L-1 -> L lookahead BEFORE mutating h_cpu!
                if l_idx >= 1:
                    post_chunks: List[torch.Tensor] = []
                    xh_chunks: List[torch.Tensor] = []
                    for i0 in range(0, bsz, batch_size):
                        i1 = min(bsz, i0 + batch_size)
                        xh_b, lg_b = invoke_layer_hc_ffn_and_router(layer, h_cpu[i0:i1].to(dev))
                        post_chunks.append(torch.topk(lg_b, k=top_k_save, dim=-1).indices.to("cpu", dtype=torch.int16))
                        if save_x_for_calib:
                            xh_chunks.append(xh_b.to("cpu", dtype=torch.float16))
                    pred_post_top32[l_idx] = torch.cat(post_chunks, dim=0).reshape(bsz * slen, top_k_save)
                    if save_x_for_calib:
                        x_hat_post_map[l_idx] = torch.cat(xh_chunks, dim=0).reshape(bsz * slen, HIDDEN_DIM)
                        router_w_map[l_idx] = layer.mlp.gate.weight.detach().to("cpu", dtype=torch.float16)

                    if prev_r_pre_moe_cpu is not None:
                        pre_chunks: List[torch.Tensor] = []
                        for i0 in range(0, bsz, batch_size):
                            i1 = min(bsz, i0 + batch_size)
                            _, lg_p = invoke_layer_hc_ffn_and_router(layer, prev_r_pre_moe_cpu[i0:i1].to(dev))
                            pre_chunks.append(torch.topk(lg_p, k=top_k_save, dim=-1).indices.to("cpu", dtype=torch.int16))
                        pred_pre_top32[l_idx] = torch.cat(pre_chunks, dim=0).reshape(bsz * slen, top_k_save)

                # Step B: Hook `mlp_hyper_connection` input (`R_pre_moe^(l_idx)`) & `mlp.gate` truth
                cur_r_pre_chunks: List[torch.Tensor] = []
                cur_true_chunks: List[torch.Tensor] = []
                cur_xtrue_chunks: List[torch.Tensor] = []

                def _pre_hc_hook(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
                    r_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                    cur_r_pre_chunks.append(r_in.detach().to("cpu", dtype=dt))

                def _gate_hook(_mod: nn.Module, args: Tuple[Any, ...], output: Any) -> None:
                    logits = output[0] if isinstance(output, tuple) else output
                    cur_true_chunks.append(torch.topk(logits.detach().float(), k=MOE_TOP_K, dim=-1).indices.to("cpu", dtype=torch.int16))
                    if save_x_for_calib and len(args) > 0:
                        cur_xtrue_chunks.append(args[0].detach().to("cpu", dtype=torch.float16))

                h_hc = layer.mlp_hyper_connection.register_forward_pre_hook(_pre_hc_hook, with_kwargs=True)
                h_gt = layer.mlp.gate.register_forward_hook(_gate_hook)
                try:
                    for i0 in range(0, bsz, batch_size):
                        i1 = min(bsz, i0 + batch_size)
                        x_in = h_cpu[i0:i1].to(dev)
                        y_out = (
                            arch.run_layer(layer, l_idx, x_in, ids[i0:i1], app=0)
                            if takes_app
                            else arch.run_layer(layer, l_idx, x_in, ids[i0:i1])
                        )
                        h_cpu[i0:i1] = y_out.to("cpu")
                finally:
                    h_hc.remove()
                    h_gt.remove()

                if l_idx >= 1 and cur_true_chunks:
                    true_top8[l_idx] = torch.cat(cur_true_chunks, dim=0).reshape(bsz * slen, MOE_TOP_K)
                    if save_x_for_calib and cur_xtrue_chunks:
                        x_true_map[l_idx] = torch.cat(cur_xtrue_chunks, dim=0).reshape(bsz * slen, HIDDEN_DIM)
                if cur_r_pre_chunks:
                    prev_r_pre_moe_cpu = torch.cat(cur_r_pre_chunks, dim=0)

                del layer
                if dev.type == "cuda" and (l_idx % 8 == 7):
                    torch.cuda.empty_cache()
    finally:
        hx.close()
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    bundle: Dict[str, Any] = {
        "source_tag": f"fitq_v6b_hc_prefetch_{bsz}x{slen}",
        "true_top8": true_top8,
        "pred_post_top32": pred_post_top32,
        "pred_pre_top32": pred_pre_top32,
        "capture_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    if save_x_for_calib:
        bundle["x_ffn_hat_post"] = x_hat_post_map
        bundle["x_ffn_true"] = x_true_map
        bundle["router_w"] = router_w_map
    if save_traces is not None:
        save_traces.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bundle, str(save_traces))
    return bundle


# =============================================================================
# 6. Synthetic Fixture Generator (Strictly for Unit Tests & --self-test Only)
# =============================================================================

def make_synthetic_hc_prefetch_bundle(
    *,
    n_tokens: int = 600,
    n_dst_layers: int = 8,
    hidden_dim: int = 64,
    hc_lowrank: int = 16,
    attn_perturbation_std: float = 0.25,
    moe_perturbation_std: float = 0.70,
    include_calib_tensors: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Generate a deterministic synthetic 4-stream `hc_ffn` routing trace bundle using exact
    `hc_ffn_read_4stream` math with controllable Attention (`post_moe`) and MoE (`pre_moe`)
    residual perturbation norms. Strictly for unit-testing gate & LRU mechanics!
    """
    g = torch.Generator().manual_seed(seed)
    hc_dim = HC_COUNT * hidden_dim

    # Build synthetic correlated Zipf-like token stream so LRU has realistic hits + cold misses
    n_clusters = 48
    cluster_centers = torch.randn(n_clusters, hc_dim, generator=g)
    # Zipf probabilities across clusters + periodic cold cluster bursts
    ranks = np.arange(1, n_clusters + 1, dtype=np.float64)
    probs = (ranks ** -0.85)
    probs /= probs.sum()
    rng = np.random.default_rng(seed)
    c_ids = rng.choice(n_clusters, size=n_tokens, p=probs)
    r_base = cluster_centers[torch.tensor(c_ids, dtype=torch.long)] + 0.35 * torch.randn(n_tokens, hc_dim, generator=g)

    true_top8: Dict[int, torch.Tensor] = {}
    pred_post_top32: Dict[int, torch.Tensor] = {}
    pred_pre_top32: Dict[int, torch.Tensor] = {}
    x_hat_map: Dict[int, torch.Tensor] = {}
    x_true_map: Dict[int, torch.Tensor] = {}
    router_w_map: Dict[int, torch.Tensor] = {}

    for dst_l in range(1, n_dst_layers + 1):
        w_norm = 0.1 * torch.randn(hc_dim, generator=g)
        w_down = torch.randn(hc_lowrank, hc_dim, generator=g) / math.sqrt(hc_dim)
        w_up = torch.randn(hc_dim, hc_lowrank, generator=g) / math.sqrt(hc_lowrank)
        w_router = torch.randn(N_EXPERTS, hidden_dim, generator=g) / math.sqrt(hidden_dim)

        r_post_prev = r_base + 0.1 * torch.randn(n_tokens, hc_dim, generator=g)
        # Layer L+1 attention adds a residual perturbation to R_post_prev -> R_pre_moe_cur
        # L0 -> L1 PLE Engram adds extra perturbation to mirror real Qwen4 Layer 1 behavior
        eff_attn_std = attn_perturbation_std * (1.8 if dst_l == 1 else 1.0)
        r_true_cur = r_post_prev + eff_attn_std * torch.randn(n_tokens, hc_dim, generator=g)
        r_pre_prev = r_post_prev - moe_perturbation_std * torch.randn(n_tokens, hc_dim, generator=g)

        x_true = hc_ffn_read_4stream(r_true_cur, w_norm, w_down, w_up, gemma_plus_one=True)
        x_hat_post = hc_ffn_read_4stream(r_post_prev, w_norm, w_down, w_up, gemma_plus_one=True)
        x_hat_pre = hc_ffn_read_4stream(r_pre_prev, w_norm, w_down, w_up, gemma_plus_one=True)

        lg_true = F.linear(x_true, w_router)
        lg_post = F.linear(x_hat_post, w_router)
        lg_pre = F.linear(x_hat_pre, w_router)

        true_top8[dst_l] = torch.topk(lg_true, k=MOE_TOP_K, dim=-1).indices.to(torch.int16)
        pred_post_top32[dst_l] = torch.topk(lg_post, k=32, dim=-1).indices.to(torch.int16)
        pred_pre_top32[dst_l] = torch.topk(lg_pre, k=32, dim=-1).indices.to(torch.int16)
        if include_calib_tensors:
            x_hat_map[dst_l] = x_hat_post.to(torch.float32)
            x_true_map[dst_l] = x_true.to(torch.float32)
            router_w_map[dst_l] = w_router.to(torch.float32)

    out: Dict[str, Any] = {
        "source_tag": "synthetic_hc_prefetch_self_test",
        "true_top8": true_top8,
        "pred_post_top32": pred_post_top32,
        "pred_pre_top32": pred_pre_top32,
    }
    if include_calib_tensors:
        out["x_ffn_hat_post"] = x_hat_map
        out["x_ffn_true"] = x_true_map
        out["router_w"] = router_w_map
    return out


def run_self_test() -> int:
    """Fast built-in synthetic self-test verifying 4-stream hc_ffn math, LRU cold recall, and GO/NO-GO gates."""
    b_go = make_synthetic_hc_prefetch_bundle(
        n_tokens=400, n_dst_layers=5, attn_perturbation_std=0.20, moe_perturbation_std=0.90, seed=11
    )
    r1 = evaluate_hc_prefetch_traces(b_go, primary_lru_capacity=128)
    r2 = evaluate_hc_prefetch_traces(b_go, primary_lru_capacity=128)
    assert r1["receipt_sha256"] == r2["receipt_sha256"], "receipt must be bit-deterministic"
    assert r1["gate_summary"]["verdict"] == "GO_ZERO_SHOT_HC_FFN_PREFETCH", f"expected GO: {r1['gate_summary']}"

    b_nogo = make_synthetic_hc_prefetch_bundle(
        n_tokens=400, n_dst_layers=5, attn_perturbation_std=3.0, moe_perturbation_std=4.0, seed=19
    )
    rn = evaluate_hc_prefetch_traces(b_nogo, primary_lru_capacity=128)
    assert rn["gate_summary"]["verdict"] == "NO_GO", f"expected NO_GO: {rn['gate_summary']}"
    print(
        f"[self-test PASS] GO cold_r16={r1['gate_summary']['primary_cold_recall_16_pct']:.2f}% "
        f"(cold_r8={r1['gate_summary']['primary_cold_recall_8_pct']:.2f}%) | "
        f"NO_GO cold_r16={rn['gate_summary']['primary_cold_recall_16_pct']:.2f}% | "
        f"sha={r1['receipt_sha256'][:16]}"
    )
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="EG-B4 Rule-1 Ceiling Gate: sglang#59402 L->L+1 hc_ffn 4-Stream Router Lookahead Recall."
    )
    ap.add_argument("--mode", choices=("capture-and-gate", "evaluate-traces"), default="evaluate-traces")
    ap.add_argument("--self-test", action="store_true", help="Run built-in synthetic self-test.")
    ap.add_argument("--traces", type=Path, default=None, help="Input .pt routing trace bundle.")
    ap.add_argument("--save-traces", type=Path, default=None, help="Save captured .pt routing traces.")
    ap.add_argument("--fitq-repo", type=Path, default=None, help="Path to fitq repo checkout.")
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to base Qwen4-35B-A3B HF dir.")
    ap.add_argument("--fitq-model-dir", type=Path, default=None, help="Path to V6-B fitq HxFile model dir.")
    ap.add_argument("--tokens-pt", type=Path, default=None, help="Optional held-out tokenized prompts .pt.")
    ap.add_argument("--rows", type=int, default=16, help="Prompt rows for streaming capture.")
    ap.add_argument("--seq-len", type=int, default=512, help="Tokens per prompt row.")
    ap.add_argument("--batch-size", type=int, default=2, help="Microbatch size during layer streaming.")
    ap.add_argument("--activation", type=str, default="a8", help="fitq activation mode (default: a8).")
    ap.add_argument("--device", type=str, default="cuda:0", help="Compute device.")
    ap.add_argument("--save-x-for-calib", action="store_true", help="Also save x_ffn tensors for ridge calibration ablation.")
    ap.add_argument("--train-frac", type=float, default=0.50, help="Warmup/train prefix fraction (default: 0.50).")
    ap.add_argument("--primary-lru-cap", type=int, default=160, help="Primary 12 GB per-layer LRU capacity (out of 256).")
    ap.add_argument("--freq-hot-k", type=int, default=128, help="Hot expert count for freq-tail cold split.")
    ap.add_argument("--no-ridge-calib", action="store_true", help="Skip optional ridge calibration ablation.")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON Rule-1 receipt path.")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.mode == "capture-and-gate":
        for req_name in ("fitq_repo", "model_dir", "fitq_model_dir"):
            if getattr(args, req_name) is None:
                raise SystemExit(f"--{req_name.replace('_', '-')} is required for --mode capture-and-gate")
        bundle = capture_v6b_hc_prefetch_traces(
            args.fitq_repo,
            args.model_dir,
            args.fitq_model_dir,
            n_rows=args.rows,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            activation=args.activation,
            tokens_pt=args.tokens_pt,
            device=args.device,
            save_x_for_calib=args.save_x_for_calib,
            save_traces=args.save_traces,
        )
    else:
        if args.traces is None or not args.traces.is_file():
            raise SystemExit("--traces <path.pt> is required for --mode evaluate-traces")
        bundle = torch.load(str(args.traces), map_location="cpu", weights_only=False)

    receipt = evaluate_hc_prefetch_traces(
        bundle,
        train_frac=args.train_frac,
        primary_lru_capacity=args.primary_lru_cap,
        freq_hot_k=args.freq_hot_k,
        eval_ridge_calibration=not args.no_ridge_calib,
    )
    rendered = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="\n") as f:
            f.write(rendered)
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
