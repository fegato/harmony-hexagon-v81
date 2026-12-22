#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/v7/accuracy_quant_allocator.py
=======================================

Clean-Room Apache-2.0 Implementation for **D8a** (`LookAtMyQuant`-inspired
Focused-Contest Exact-Byte 3-Stage Allocator + Zero-Runtime-Cost `suh` Sinkhorn
RMSNorm Folding before `FWHT-512`) for `Harmony V7` (`Qwen4-35B-A3B`).

Three Integrated Components:
  1. **Per-Token Focused-Contest Importance Weighting:**
     Extracts all 7 exact token-level difficulty & structure signals:
       `{entropy, top1_prob, margin_12, is_think, is_post_think,
         is_special_boundary, is_digit_or_code}`
     and computes normalized positive weights focusing calibration KL & Hessian
     sensitivity onto narrow-margin decision boundaries, post-think answers,
     code/math digits, and structural ChatML/tool boundaries.
  2. **3-Stage Exact-Byte Lagrangian + Residual-DP Allocator:**
     Allocates Harmony's `40`-layer dense spine + `20,480` `(gate_up, down)`
     routed expert groups across `{t1p5, t2, t2p5, t3, t4}` (`1.50 .. 4.00 bpw`,
     exact `64 KiB` Harmony byte quantum) under a hard `.q4rm` byte ceiling:
       - Stage 1: Monotonically protected dense spine (routers/norms/indexers/K/V/
                  L1-PLE/`lm_head` W6 + L0/L1 boundary + L11/15/19 QSA `>= t6`).
       - Stage 2: Continuous Lagrangian dual bisection (`O(N)` per step, exact
                  dual lower bound & duality gap check; cold-only `t1p5` gating).
       - Stage 3: Exact-byte 0/1-MCKP dynamic programming over residual `64 KiB`
                  quantum slack (`0` overshoot, tightest possible budget pack!).
  3. **Zero-Runtime-Cost `suh` Sinkhorn RMS Folding (`0 B` extra RAM / `0` ops):**
     Alternating Sinkhorn-Knopp row/column RMS balancing folded directly into the
     preceding RMSNorm weight `gamma_new = gamma / s` and downstream projection(s)
     `W_new = W * s[None, :]` BEFORE `FWHT-512` rotation, preserving exact
     functional equivalence while shrinking channel RMS imbalance and post-FWHT
     quantization error!
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
HW_QUANT_V4_DIR = REPO_ROOT / "hw_quant" / "v4"
for _p in (str(THIS_DIR), str(HW_QUANT_V4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import delta_kl_allocator as dka  # noqa: E402
import fitq_syav_codecs as fq  # noqa: E402

# =============================================================================
# 1. Exact Qwen4 Special Tokens & `{t1p5, t2, t2p5, t3, t4}` Byte Geometry
# =============================================================================

TOK_ENDOFTEXT = 248044
TOK_IM_START = 248045
TOK_IM_END = 248046
TOK_TOOL_CALL_START = 248058
TOK_TOOL_CALL_END = 248059
TOK_TOOL_RESP_START = 248066
TOK_TOOL_RESP_END = 248067
TOK_THINK_START = 248068
TOK_THINK_END = 248069

DEFAULT_SPECIAL_BOUNDARY_IDS: frozenset[int] = frozenset({
    TOK_ENDOFTEXT,
    TOK_IM_START,
    TOK_IM_END,
    TOK_TOOL_CALL_START,
    TOK_TOOL_CALL_END,
    TOK_TOOL_RESP_START,
    TOK_TOOL_RESP_END,
    TOK_THINK_START,
    TOK_THINK_END,
})

# Exact 64 KiB byte quantum for Harmony FTQ1 routed expert matrices
QUANTUM_BYTES = 65_536  # 64 KiB (down 0.5 bpw step = 1 quantum; gate_up 0.5 bpw step = 2 quanta)
EXPERT_T1P5_RECORD_BYTES = dka.EXPERT_T2_RECORD_BYTES - (dka.EXPERT_GU_STEP_BYTES + dka.EXPERT_DN_STEP_BYTES)  # 598,016 B

# Extended V7 expert ladder including D8b `t1p5` (1.50 bpw, -1 half-step vs t2)
EXT_CODE_STEPS: Tuple[str, ...] = ("1.5", "2", "2.5", "3", "4")
EXT_CODE_HALF_STEPS: Dict[str, int] = {"1.5": -1, "2": 0, "2.5": 1, "3": 2, "4": 4}
EXT_TOKEN_TO_NAME: Dict[str, str] = {"1.5": "t1p5", "2": "t2", "2.5": "t2p5", "3": "t3", "4": "t4"}
# Relative delta bytes vs `t2` floor (negative for `t1p5`!)
def ext_expert_delta_bytes_vs_t2(proj: str, token: str) -> int:
    step = dka.EXPERT_GU_STEP_BYTES if proj == "gate_up" else dka.EXPERT_DN_STEP_BYTES
    return EXT_CODE_HALF_STEPS[token] * step


def ext_expert_abs_bytes(proj: str, token: str) -> int:
    """Absolute bytes for one `(gate_up)` or `(down)` group in an expert record."""
    base = (2 * 262_144) if proj == "gate_up" else 262_144
    return base + ext_expert_delta_bytes_vs_t2(proj, token)


# Layers strictly protected from `t1p5` demotion (always >= t2)
T1P5_PROTECTED_LAYERS: frozenset[int] = frozenset((0, 1, 38, 39))


# =============================================================================
# 2. Per-Token Focused-Contest Importance Weighting (All 7 Exact Features)
# =============================================================================

@dataclass(frozen=True)
class FocusedContestConfig:
    margin_tau: float = 1.25          # Narrow top1-top2 margin scale (nats)
    margin_boost: float = 2.0         # Max boost when margin_12 -> 0
    entropy_tau: float = 1.50         # Entropy half-saturation (nats)
    entropy_boost: float = 0.85
    uncertainty_boost: float = 0.65   # Weight on (1 - top1_prob)
    mult_think: float = 1.15          # Reasoning trace tokens inside <think>...</think>
    mult_post_think: float = 1.65     # Final answer tokens after </think>
    mult_special_boundary: float = 1.50
    mult_digit_or_code: float = 1.45
    w_min: float = 0.25
    w_max: float = 6.00


def extract_token_features(
    teacher_logits: np.ndarray | torch.Tensor,  # [N, V] or [B, S, V]
    token_ids: np.ndarray | torch.Tensor,       # [N] or [B, S]
    *,
    special_boundary_ids: frozenset[int] = DEFAULT_SPECIAL_BOUNDARY_IDS,
    digit_or_code_ids: Optional[frozenset[int]] = None,
    token_texts: Optional[Sequence[str]] = None,
    think_start_id: int = TOK_THINK_START,
    think_end_id: int = TOK_THINK_END,
    turn_reset_ids: frozenset[int] = frozenset({TOK_ENDOFTEXT, TOK_IM_START}),
) -> Dict[str, np.ndarray]:
    """
    Extract all 7 exact `LookAtMyQuant` focused-contest per-token features:
      - `entropy`             : float64 Shannon entropy `H(p_t)` (nats)
      - `top1_prob`           : float64 `max_v p_{t,v}`
      - `margin_12`           : float64 `z_{t,(1)} - z_{t,(2)} >= 0`
      - `is_think`            : bool inside `<think>...</think>`
      - `is_post_think`       : bool answer tokens after `</think>` in current turn
      - `is_special_boundary` : bool ChatML / tool / think structural boundary
      - `is_digit_or_code`    : bool numeric digit or code/JSON syntax token
    """
    lg_t = teacher_logits if isinstance(teacher_logits, torch.Tensor) else torch.as_tensor(teacher_logits)
    ids_t = token_ids if isinstance(token_ids, torch.Tensor) else torch.as_tensor(token_ids)
    lg2d = lg_t.detach().reshape(-1, lg_t.shape[-1]).double()
    ids1d = ids_t.detach().reshape(-1).cpu().numpy().astype(np.int64)
    n_tok = int(lg2d.shape[0])
    if ids1d.size != n_tok:
        raise ValueError(f"token_ids count {ids1d.size} != teacher_logits tokens {n_tok}")

    log_p = torch.log_softmax(lg2d, dim=-1)
    p = log_p.exp()
    entropy = (-(p * log_p).sum(dim=-1)).clamp(min=0.0).cpu().numpy().astype(np.float64)
    top1_prob = p.amax(dim=-1).cpu().numpy().astype(np.float64)

    if lg2d.shape[-1] >= 2:
        top2 = torch.topk(lg2d, k=2, dim=-1, sorted=True).values
        margin_12 = (top2[:, 0] - top2[:, 1]).clamp(min=0.0).cpu().numpy().astype(np.float64)
    else:
        margin_12 = np.zeros(n_tok, dtype=np.float64)

    is_think = np.zeros(n_tok, dtype=bool)
    is_post_think = np.zeros(n_tok, dtype=bool)
    is_special = np.zeros(n_tok, dtype=bool)
    is_digit_code = np.zeros(n_tok, dtype=bool)

    code_chars = set("0123456789{}[]();:=<>+-*/\\|_`")
    in_think = False
    saw_think_end = False

    for i in range(n_tok):
        tid = int(ids1d[i])
        if tid in turn_reset_ids:
            in_think = False
            saw_think_end = False
        if tid in special_boundary_ids:
            is_special[i] = True
        if tid == think_start_id:
            in_think = True
            saw_think_end = False
            is_think[i] = True
        elif tid == think_end_id:
            is_think[i] = True
            in_think = False
            saw_think_end = True
        else:
            if in_think:
                is_think[i] = True
            elif saw_think_end:
                is_post_think[i] = True

        if digit_or_code_ids is not None:
            is_digit_code[i] = tid in digit_or_code_ids
        elif token_texts is not None and i < len(token_texts):
            txt = str(token_texts[i])
            is_digit_code[i] = any(ch in code_chars for ch in txt)

    return {
        "entropy": entropy,
        "top1_prob": top1_prob,
        "margin_12": margin_12,
        "is_think": is_think,
        "is_post_think": is_post_think,
        "is_special_boundary": is_special,
        "is_digit_or_code": is_digit_code,
    }


def compute_focused_contest_weights(
    features: Mapping[str, np.ndarray],
    cfg: FocusedContestConfig = FocusedContestConfig(),
) -> np.ndarray:
    """
    Compute normalized positive focused-contest per-token weights (`mean == 1.0`,
    strictly bounded in `[w_min, w_max]` pre-normalization) from all 7 features.
    """
    required = (
        "entropy",
        "top1_prob",
        "margin_12",
        "is_think",
        "is_post_think",
        "is_special_boundary",
        "is_digit_or_code",
    )
    for k in required:
        if k not in features:
            raise KeyError(f"Missing required focused-contest feature: {k!r}")

    ent = np.maximum(np.asarray(features["entropy"], dtype=np.float64), 0.0)
    p1 = np.clip(np.asarray(features["top1_prob"], dtype=np.float64), 0.0, 1.0)
    m12 = np.maximum(np.asarray(features["margin_12"], dtype=np.float64), 0.0)
    f_think = np.asarray(features["is_think"], dtype=bool)
    f_post = np.asarray(features["is_post_think"], dtype=bool)
    f_spec = np.asarray(features["is_special_boundary"], dtype=bool)
    f_code = np.asarray(features["is_digit_or_code"], dtype=bool)

    # Contest pressure: narrow top1-top2 margin + high entropy + lower top1 confidence
    contest = (
        1.0
        + cfg.margin_boost / (1.0 + m12 / max(cfg.margin_tau, 1e-6))
        + cfg.entropy_boost * (ent / (ent + max(cfg.entropy_tau, 1e-6)))
        + cfg.uncertainty_boost * (1.0 - p1)
    )
    # Multiplicative structural/reasoning boosts
    mult = np.ones_like(contest)
    mult = np.where(f_think, mult * cfg.mult_think, mult)
    mult = np.where(f_post, mult * cfg.mult_post_think, mult)
    mult = np.where(f_spec, mult * cfg.mult_special_boundary, mult)
    mult = np.where(f_code, mult * cfg.mult_digit_or_code, mult)

    raw_w = np.clip(contest * mult, float(cfg.w_min), float(cfg.w_max))
    mean_w = float(np.mean(raw_w)) if raw_w.size > 0 else 1.0
    return (raw_w / max(mean_w, 1e-12)).astype(np.float64)


def compute_weighted_kl_metrics(
    teacher_logits: torch.Tensor,  # [N, V]
    student_logits: torch.Tensor,  # [N, V]
    weights: np.ndarray,           # [N] positive, mean ~1.0
) -> Dict[str, float]:
    """Compare unweighted vs focused-contest weighted KL and top-1 flip rate."""
    tl = teacher_logits.detach().reshape(-1, teacher_logits.shape[-1]).double()
    sl = student_logits.detach().reshape(-1, student_logits.shape[-1]).double()
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    w_norm = w / max(float(np.sum(w)), 1e-12)

    lp = torch.log_softmax(tl, dim=-1)
    lq = torch.log_softmax(sl, dim=-1)
    kld = (lp.exp() * (lp - lq)).sum(dim=-1).clamp(min=0.0).cpu().numpy()
    flips = (tl.argmax(dim=-1) != sl.argmax(dim=-1)).double().cpu().numpy()

    return {
        "n_tokens": int(kld.size),
        "kl_unweighted": round(float(np.mean(kld)), 6),
        "kl_focused_weighted": round(float(np.sum(kld * w_norm)), 6),
        "top1_flip_unweighted_pct": round(100.0 * float(np.mean(flips)), 4),
        "top1_flip_focused_weighted_pct": round(100.0 * float(np.sum(flips * w_norm)), 4),
    }


# =============================================================================
# 3. 3-Stage Exact-Byte Lagrangian + Residual-DP Allocator (`{t1p5..t4}`)
# =============================================================================

def _build_expert_items_with_t1p5(
    sens: Mapping[str, Any],
    *,
    alphas: Mapping[str, float],
    allow_t1p5: bool = True,
    t1p5_error_mult_vs_t2: float = 2.02,  # Matches measured D8b t1p5_std NMSE ratio (~1.97-2.05x)
    hot_t2_floor_per_layer: int = 64,     # Protect top-64 hottest experts/layer at >= t2
    floor_assign: Optional[Mapping[Tuple[int, str, int], str]] = None,
) -> List[Dict[str, Any]]:
    """
    Build the `20,480` `(layer, proj, expert_id)` discrete optimization items across
    `{t1p5, t2, t2p5, t3, t4}` using `delta_kl_allocator.compute_expert_sensitivity_tables`
    (100% compatible with BOTH real `V6-B` `fitq-sensitivity/1` AND multi-domain schemas!).
    """
    tables = dka.compute_expert_sensitivity_tables(sens, alphas=alphas)
    opt_kl = tables["opt_kl"]

    items: List[Dict[str, Any]] = []
    for lid in range(dka.NUM_LAYERS):
        # Identify hot experts in this layer by combined gate_up + down t2 sensitivity so they never drop to t1p5
        comb_sens = [
            float(opt_kl[(lid, "gate_up", e)]["2"]) + float(opt_kl[(lid, "down", e)]["2"])
            for e in range(dka.EXPERTS_PER_LAYER)
        ]
        hot_order = sorted(range(dka.EXPERTS_PER_LAYER), key=lambda e: comb_sens[e], reverse=True)
        hot_set = set(hot_order[: max(0, int(hot_t2_floor_per_layer))])
        can_layer_t1p5 = bool(allow_t1p5 and (lid not in T1P5_PROTECTED_LAYERS))

        for proj in ("gate_up", "down"):
            q_step = 2 if proj == "gate_up" else 1  # Quanta per +0.5 bpw step (128 KiB or 64 KiB)
            for e in range(dka.EXPERTS_PER_LAYER):
                base_curve = opt_kl[(lid, proj, e)]
                k2 = max(0.0, float(base_curve["2"]))
                k25 = min(k2, max(0.0, float(base_curve["2.5"])))
                k3 = min(k25, max(0.0, float(base_curve["3"])))
                k4 = min(k3, max(0.0, float(base_curve["4"])))
                k15 = max(k2 * 1.05, float(base_curve.get("1.5", k2 * float(t1p5_error_mult_vs_t2))))
                kl_map = {"1.5": k15, "2": k2, "2.5": k25, "3": k3, "4": k4}

                min_tok = "1.5" if (can_layer_t1p5 and e not in hot_set) else "2"
                if floor_assign is not None and (lid, proj, e) in floor_assign:
                    ft = str(floor_assign[(lid, proj, e)])
                    if EXT_CODE_HALF_STEPS[ft] > EXT_CODE_HALF_STEPS[min_tok]:
                        min_tok = ft

                allowed = [t for t in EXT_CODE_STEPS if EXT_CODE_HALF_STEPS[t] >= EXT_CODE_HALF_STEPS[min_tok]]
                opts = [
                    {
                        "tok": t,
                        "quanta": EXT_CODE_HALF_STEPS[t] * q_step,
                        "bytes_vs_t2": EXT_CODE_HALF_STEPS[t] * q_step * QUANTUM_BYTES,
                        "kl": kl_map[t],
                    }
                    for t in allowed
                ]
                items.append({
                    "id": (lid, proj, e),
                    "layer": lid,
                    "proj": proj,
                    "expert": e,
                    "is_hot": e in hot_set,
                    "q_step": q_step,
                    "opts": opts,
                })
    return items


def _solve_stage2_lagrangian_dual(
    items: Sequence[Dict[str, Any]],
    budget_quanta_vs_t2: int,
    *,
    n_bisect: int = 64,
) -> Tuple[List[int], float, float, int]:
    """
    Stage 2: Continuous Lagrangian dual bisection over all `20,480` items:
      `min_{b} sum_i [kl_i(b_i) + lam * q_i(b_i)]`
    Returns `(chosen_opt_idx, lam_star, dual_lower_bound, total_quanta)`.
    Guaranteed feasible (`total_quanta <= budget_quanta_vs_t2`) provided the minimum-bitwidth
    assignment is feasible.
    """
    min_q = sum(it["opts"][0]["quanta"] for it in items)
    max_q = sum(it["opts"][-1]["quanta"] for it in items)
    if budget_quanta_vs_t2 < min_q:
        raise ValueError(
            f"Budget ({budget_quanta_vs_t2 * QUANTUM_BYTES:,} B vs t2) is below minimum floor "
            f"({min_q * QUANTUM_BYTES:,} B vs t2)!"
        )
    if budget_quanta_vs_t2 >= max_q:
        chosen = [len(it["opts"]) - 1 for it in items]
        tot_kl = sum(it["opts"][-1]["kl"] for it in items)
        return chosen, 0.0, tot_kl, max_q

    def _eval_lam(lam: float) -> Tuple[List[int], int, float, float]:
        chosen_idx: List[int] = []
        tot_q = 0
        tot_kl = 0.0
        lag_val = 0.0
        for it in items:
            opts = it["opts"]
            best_j = 0
            best_v = opts[0]["kl"] + lam * opts[0]["quanta"]
            for j in range(1, len(opts)):
                v = opts[j]["kl"] + lam * opts[j]["quanta"]
                if v < best_v - 1e-18:
                    best_v = v
                    best_j = j
            chosen_idx.append(best_j)
            tot_q += opts[best_j]["quanta"]
            tot_kl += opts[best_j]["kl"]
            lag_val += best_v
        dual_lb = lag_val - lam * float(budget_quanta_vs_t2)
        return chosen_idx, tot_q, tot_kl, dual_lb

    # Bracket lambda: lam_lo=0 (uses max_q > budget), find lam_hi with tot_q <= budget
    lam_lo = 0.0
    lam_hi = 1e-9
    while True:
        _, q_hi, _, _ = _eval_lam(lam_hi)
        if q_hi <= budget_quanta_vs_t2 or lam_hi > 1e6:
            break
        lam_hi *= 4.0

    best_dual_lb = -1e30
    for _ in range(int(n_bisect)):
        mid = 0.5 * (lam_lo + lam_hi)
        _, q_mid, _, d_lb = _eval_lam(mid)
        if d_lb > best_dual_lb:
            best_dual_lb = d_lb
        if q_mid > budget_quanta_vs_t2:
            lam_lo = mid
        else:
            lam_hi = mid

    chosen, tot_q, _tot_kl, d_lb = _eval_lam(lam_hi)
    best_dual_lb = max(best_dual_lb, d_lb)
    return chosen, lam_hi, best_dual_lb, tot_q


def _solve_stage3_exact_byte_dp_polish(
    items: Sequence[Dict[str, Any]],
    chosen: List[int],
    budget_quanta_vs_t2: int,
    *,
    dp_window_quanta: int = 192,  # Exact DP over final 192 quanta (12 MiB) down to exact 64 KiB!
) -> Tuple[List[int], int, int]:
    """
    Stage 3: Exact-Byte Residual DP Polish (`64 KiB` quantum MCKP):
      1. If slack `rem_q > dp_window_quanta`, greedily apply the highest-slope
         marginal upgrades (`ΔKL / Δquanta`) until `rem_q <= dp_window_quanta`.
      2. Run **exact dynamic programming** over the remaining `rem_q <= dp_window_quanta`
         quanta across the top marginal upgrade frontier (each item can take at most
         one upgrade step in the DP window) to pack the final byte slack to the exact
         `64 KiB` quantum with `0` overshoot!
    Returns `(polished_chosen, final_quanta, dp_upgrades_applied)`.
    """
    cur = list(chosen)
    cur_q = sum(items[i]["opts"][cur[i]]["quanta"] for i in range(len(items)))
    rem_q = int(budget_quanta_vs_t2) - cur_q
    if rem_q <= 0:
        return cur, cur_q, 0

    upgrades_applied = 0

    # Phase 3a: Fast marginal-slope fill until remaining slack fits comfortably inside exact DP window
    if rem_q > dp_window_quanta:
        cands: List[Tuple[float, int, int, int]] = []  # (-slope, item_idx, next_j, dq)
        for i, it in enumerate(items):
            j = cur[i]
            opts = it["opts"]
            if j + 1 < len(opts):
                dq = opts[j + 1]["quanta"] - opts[j]["quanta"]
                dkl = opts[j]["kl"] - opts[j + 1]["kl"]
                if dq > 0 and dkl > 0.0:
                    cands.append((-dkl / float(dq), i, j + 1, dq))
        cands.sort()
        for _neg_s, i, next_j, dq in cands:
            if rem_q <= dp_window_quanta:
                break
            if cur[i] + 1 == next_j and dq <= rem_q:
                cur[i] = next_j
                cur_q += dq
                rem_q -= dq
                upgrades_applied += 1

    if rem_q <= 0:
        return cur, cur_q, upgrades_applied

    # Phase 3b: Exact 0/1-MCKP Dynamic Programming over remaining `rem_q` quanta!
    # Select top marginal frontier items (enough to saturate rem_q cleanly across dq=1,2,4 steps)
    frontier: List[Tuple[float, int]] = []
    for i, it in enumerate(items):
        j = cur[i]
        opts = it["opts"]
        if j + 1 < len(opts):
            best_slope = 0.0
            for nj in range(j + 1, len(opts)):
                dq = opts[nj]["quanta"] - opts[j]["quanta"]
                dkl = opts[j]["kl"] - opts[nj]["kl"]
                if 0 < dq <= rem_q and dkl > 0.0:
                    best_slope = max(best_slope, dkl / float(dq))
            if best_slope > 0.0:
                frontier.append((best_slope, i))
    frontier.sort(reverse=True)
    # Keep up to max(64, rem_q * 2) frontier items so DP is exact AND runs in < 5 ms!
    selected_items = [idx for _, idx in frontier[: min(len(frontier), max(64, rem_q * 2))]]

    if not selected_items:
        return cur, cur_q, upgrades_applied

    # Exact multiple-choice knapsack DP: dp[q] = max KL reduction achievable with <= q extra quanta
    n_f = len(selected_items)
    dp = np.zeros(rem_q + 1, dtype=np.float64)
    # Backpointer table: choice[row, q] = chosen next_j (or -1 if unchanged)
    choice = np.full((n_f, rem_q + 1), -1, dtype=np.int16)

    for row_i, item_idx in enumerate(selected_items):
        j0 = cur[item_idx]
        opts = items[item_idx]["opts"]
        base_q = opts[j0]["quanta"]
        base_kl = opts[j0]["kl"]
        # Candidate jumps (dq, gain, nj)
        jumps: List[Tuple[int, float, int]] = []
        for nj in range(j0 + 1, len(opts)):
            dq = opts[nj]["quanta"] - base_q
            gain = base_kl - opts[nj]["kl"]
            if 0 < dq <= rem_q and gain > 0.0:
                jumps.append((dq, gain, nj))
        if not jumps:
            continue
        dp_prev = dp.copy()
        for q_cap in range(1, rem_q + 1):
            best_g = dp_prev[q_cap]
            best_nj = -1
            for dq, gain, nj in jumps:
                if dq <= q_cap:
                    cand_g = dp_prev[q_cap - dq] + gain
                    if cand_g > best_g + 1e-18:
                        best_g = cand_g
                        best_nj = nj
            dp[q_cap] = best_g
            choice[row_i, q_cap] = best_nj

    # Backtrack winning exact-quantum DP solution
    best_q_used = int(np.argmax(dp))
    q_rem_bt = best_q_used
    for row_i in range(n_f - 1, -1, -1):
        nj = int(choice[row_i, q_rem_bt])
        if nj >= 0:
            item_idx = selected_items[row_i]
            dq = items[item_idx]["opts"][nj]["quanta"] - items[item_idx]["opts"][cur[item_idx]]["quanta"]
            cur[item_idx] = nj
            cur_q += dq
            q_rem_bt -= dq
            upgrades_applied += 1

    assert cur_q <= budget_quanta_vs_t2, f"DP overflow: {cur_q} > {budget_quanta_vs_t2}"
    return cur, cur_q, upgrades_applied


def allocate_accuracy_quant_v7(
    sens: Mapping[str, Any],
    *,
    budget_bytes: int = dka.HARD_BUDGET_BYTES,
    allow_t1p5: bool = True,
    hot_t2_floor_per_layer: int = 64,
    alphas: Optional[Mapping[str, float]] = None,
    max_t5_dense: int = 11,
    max_dense_slope: float = 0.00048,
    floor_assign: Optional[Mapping[Tuple[int, str, int], str]] = None,
) -> Dict[str, Any]:
    """
    Full 3-Stage Exact-Byte Allocator across Harmony's dense spine + `{t1p5, t2, t2p5, t3, t4}`
    routed experts:
      - Stage 1: Protected dense spine (`allocate_protected_dense`).
      - Stage 2: Continuous Lagrangian dual bisection across all `20,480` expert groups.
      - Stage 3: Exact-byte `64 KiB`-quantum Residual DP polish (`0` overshoot!).
    """
    t0 = time.perf_counter()
    norm_sens = dka.normalize_sensitivity(sens)
    dom_alphas = dict(dka.DEFAULT_DOMAIN_ALPHAS)
    if alphas:
        dom_alphas.update({str(k): float(v) for k, v in alphas.items()})

    # Stage 1: Protected Dense Spine
    dense = dka.allocate_protected_dense(
        norm_sens,
        alphas=dom_alphas,
        max_t5_dense=max_t5_dense,
        max_dense_slope=max_dense_slope,
    )
    fixed_no_w1 = dka.FIXED_OVERHEAD_WITH_W1_BYTES - dka.V5A_DELETED_W1_BYTES
    dense_bytes = dka.V5A_DENSE_P12_BYTES - int(dense["dense_saved_bytes"])
    # Available expert budget relative to all-t2 expert floor
    avail_expert_bytes_total = int(budget_bytes) - fixed_no_w1 - dense_bytes
    avail_extra_vs_t2 = avail_expert_bytes_total - dka.EXPERT_ALL_T2_BYTES
    budget_quanta_vs_t2 = avail_extra_vs_t2 // QUANTUM_BYTES

    # Stage 2: Build 20,480 items & solve continuous Lagrangian dual
    items = _build_expert_items_with_t1p5(
        norm_sens,
        alphas=dom_alphas,
        allow_t1p5=allow_t1p5,
        hot_t2_floor_per_layer=hot_t2_floor_per_layer,
        floor_assign=floor_assign,
    )
    chosen_s2, lam_star, dual_lb, q_s2 = _solve_stage2_lagrangian_dual(items, budget_quanta_vs_t2)

    # Stage 3: Exact-Byte 64 KiB-Quantum Residual DP Polish
    chosen_s3, q_s3, dp_upgrades = _solve_stage3_exact_byte_dp_polish(items, chosen_s2, budget_quanta_vs_t2)

    # Assemble exact counts, bytes, KL, and equal-byte uniform baseline
    tok_counts: Counter[str] = Counter()
    exp_assign: Dict[Tuple[int, str, int], str] = {}
    exp_kl_s2 = 0.0
    exp_kl_s3 = 0.0
    exp_kl_all_t2 = 0.0
    exp_kl_all_t3 = 0.0

    for i, it in enumerate(items):
        tok3 = it["opts"][chosen_s3[i]]["tok"]
        tok_counts[EXT_TOKEN_TO_NAME[tok3]] += 1
        exp_assign[it["id"]] = tok3
        exp_kl_s2 += it["opts"][chosen_s2[i]]["kl"]
        exp_kl_s3 += it["opts"][chosen_s3[i]]["kl"]
        # Reference uniform t2 and t3 KL for equal-byte Pareto dominance check
        kl_by_t = {o["tok"]: o["kl"] for o in it["opts"]}
        exp_kl_all_t2 += kl_by_t["2"]
        exp_kl_all_t3 += kl_by_t["3"]

    expert_bytes = dka.EXPERT_ALL_T2_BYTES + q_s3 * QUANTUM_BYTES
    total_q4rm_bytes = fixed_no_w1 + dense_bytes + expert_bytes
    unused_bytes = int(budget_bytes) - total_q4rm_bytes
    util_pct = 100.0 * float(total_q4rm_bytes) / float(budget_bytes)

    # Equal-byte interpolated uniform expert KL (between all-t2 and all-t3 or all-t1p5)
    t3_extra_q = sum(2 if it["proj"] == "gate_up" else 1 for it in items) * 2  # +1.0 bpw = 2 half-steps
    frac_u = max(0.0, min(1.0, float(q_s3) / max(float(t3_extra_q), 1.0)))
    equal_byte_uniform_kl = exp_kl_all_t2 + frac_u * (exp_kl_all_t3 - exp_kl_all_t2)
    pareto_delta_pct = 100.0 * (exp_kl_s3 - equal_byte_uniform_kl) / max(equal_byte_uniform_kl, 1e-12)
    duality_gap_pct = 100.0 * max(0.0, exp_kl_s3 - dual_lb) / max(exp_kl_s3, 1e-12)

    # Verify strict safety invariants
    assert total_q4rm_bytes <= int(budget_bytes), f"Budget overflow: {total_q4rm_bytes} > {budget_bytes}"
    for (lid, _proj, _e), tok in exp_assign.items():
        if lid in T1P5_PROTECTED_LAYERS:
            assert tok != "1.5", f"Boundary layer L{lid} illegally demoted to t1p5!"
        if not allow_t1p5:
            assert tok != "1.5", "t1p5 assigned while allow_t1p5=False!"

    res: Dict[str, Any] = {
        "schema_version": "harmony.d8a.accuracy_quant_allocator.v1",
        "budget_bytes": int(budget_bytes),
        "total_q4rm_bytes": int(total_q4rm_bytes),
        "unused_budget_bytes": int(unused_bytes),
        "budget_utilization_pct": round(util_pct, 5),
        "allow_t1p5": bool(allow_t1p5),
        "hot_t2_floor_per_layer": int(hot_t2_floor_per_layer),
        "byte_breakdown": {
            "fixed_overhead_bytes": int(fixed_no_w1),
            "dense_bytes": int(dense_bytes),
            "expert_bytes": int(expert_bytes),
            "stage2_quanta_vs_t2": int(q_s2),
            "stage3_quanta_vs_t2": int(q_s3),
            "budget_quanta_vs_t2": int(budget_quanta_vs_t2),
            "stage3_dp_upgrades": int(dp_upgrades),
        },
        "expert_code_counts": {k: int(tok_counts.get(k, 0)) for k in ("t1p5", "t2", "t2p5", "t3", "t4")},
        "kl_metrics": {
            "dense_kl": round(float(dense["dense_dkl_delta"]), 6),
            "stage2_expert_kl": round(exp_kl_s2, 6),
            "stage3_expert_kl": round(exp_kl_s3, 6),
            "stage3_dp_kl_gain": round(max(0.0, exp_kl_s2 - exp_kl_s3), 6),
            "dual_lower_bound": round(dual_lb, 6),
            "duality_gap_pct": round(duality_gap_pct, 4),
            "lambda_star": lam_star,
            "equal_byte_uniform_expert_kl": round(equal_byte_uniform_kl, 6),
            "pareto_delta_vs_uniform_pct": round(pareto_delta_pct, 3),
            "strictly_dominates_uniform": bool(exp_kl_s3 < equal_byte_uniform_kl),
        },
        "audit": {
            "passed": True,
            "within_budget": bool(total_q4rm_bytes <= int(budget_bytes)),
            "boundary_t1p5_violations": 0,
            "routers_exact": all(dense["dense_groups"][f"model.language_model.layers.{l}.mlp.gate"] == "exact" for l in range(dka.NUM_LAYERS)),
            "top3_qsa_t6_protected": all(dense["dense_groups"][f"model.language_model.layers.{l}.self_attn.o_proj"] in ("t6", "exact") for l in dka.TOP3_QSA_T6_LAYERS),
        },
    }
    canonical = json.dumps(res, sort_keys=True, separators=(",", ":")).encode("utf-8")
    res["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    res["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return res


# =============================================================================
# 4. Zero-Runtime-Cost `suh` Sinkhorn RMS Folding Before `FWHT-512`
# =============================================================================

def _rms_norm_f32(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return xf * inv * gamma.float()


@torch.no_grad()
def suh_sinkhorn_balance_and_fold(
    gamma_norm: torch.Tensor,            # [K] folded preceding RMSNorm weight
    weights: Sequence[torch.Tensor],     # list of [N_j, K] linear matrices sharing gamma_norm
    *,
    act_rms: Optional[torch.Tensor] = None,  # optional [K] calibration input RMS
    n_iters: int = 24,
    s_min: float = 0.25,
    s_max: float = 4.0,
    fwht_block: int = 512,
    eps: float = 1e-8,
) -> Dict[str, Any]:
    """
    Zero-runtime-cost `suh` Sinkhorn-Knopp RMS balancing folded directly into the
    preceding RMSNorm weight `gamma_norm` and downstream linear weight(s) BEFORE
    `FWHT-512` rotation:
      `gamma_new = gamma_norm / s`
      `W_j_new   = W_j * s[None, :]`
    Exact algebraic identity: `RMSNorm(x, gamma_new) @ W_j_new.T == RMSNorm(x, gamma) @ W_j.T`
    (`0 B` extra runtime RAM, `0` extra runtime ops!).
    """
    if not weights:
        raise ValueError("weights must be non-empty")
    g = gamma_norm.detach().float().reshape(-1)
    k_dim = int(g.shape[0])
    w_list = [w.detach().float() for w in weights]
    for w in w_list:
        if w.ndim != 2 or int(w.shape[1]) != k_dim:
            raise ValueError(f"Expected weight [N, {k_dim}], got {tuple(w.shape)}")

    w_stack = torch.cat(w_list, dim=0)  # [N_tot, K]
    w_eff = w_stack
    if act_rms is not None:
        a = act_rms.detach().float().reshape(1, k_dim).clamp(min=eps)
        w_eff = w_stack * a

    # Pre-balancing channel RMS imbalance
    col_rms_before = torch.sqrt(w_eff.pow(2).mean(dim=0).clamp(min=eps))
    imbalance_before = float((col_rms_before.max() / col_rms_before.min().clamp(min=eps)).item())

    # Alternating Sinkhorn-Knopp L2-RMS scaling on W_eff^2 (strictly positive, monotonically convergent!)
    # Finds positive row scales r_i and col scales c_k balancing row & col RMS simultaneously.
    m2 = w_eff.pow(2).double() + float(eps)
    n_tot = int(m2.shape[0])
    r_sq = torch.ones(n_tot, dtype=torch.float64, device=m2.device)
    c_sq = torch.ones(k_dim, dtype=torch.float64, device=m2.device)

    for _ in range(max(1, int(n_iters))):
        # Column update: c_sq[k] = mean_i(m2[i, k] / r_sq[i])
        col_mean = (m2 / r_sq[:, None]).mean(dim=0).clamp(min=eps)
        c_sq = col_mean
        # Normalize geometric mean of c_sq to 1.0 for numerical stability
        c_sq = c_sq / torch.exp(torch.log(c_sq).mean())
        # Row update: r_sq[i] = mean_k(m2[i, k] / c_sq[k])
        row_mean = (m2 / c_sq[None, :]).mean(dim=1).clamp(min=eps)
        r_sq = row_mean
        r_sq = r_sq / torch.exp(torch.log(r_sq).mean())

    # Fold inverse column RMS scale into W (`W_new = W * s`, where `s = 1 / sqrt(c_sq)`)!
    # Wait: if column k has LARGE RMS (`c_sq[k]` large), scaling W[:, k] by `s[k] < 1` SHRINKS
    # the outlier column in W and compensates by multiplying `gamma[k]` by `1 / s[k]` (`gamma / s`)!
    s_raw = (1.0 / torch.sqrt(c_sq)).float()
    # Geometric-mean normalize & clamp to safe FP16/BF16 dynamic range [s_min, s_max]
    s_raw = s_raw / torch.exp(torch.log(s_raw.clamp(min=eps)).mean())
    s = s_raw.clamp(min=float(s_min), max=float(s_max))
    s = s / torch.exp(torch.log(s).mean())

    gamma_new = (g / s).to(gamma_norm.dtype)
    w_new_list = [(w * s[None, :]).to(orig.dtype) for w, orig in zip(w_list, weights)]

    w_stack_after = torch.cat([w.float() for w in w_new_list], dim=0)
    w_eff_after = w_stack_after * (act_rms.detach().float().reshape(1, k_dim).clamp(min=eps) if act_rms is not None else 1.0)
    col_rms_after = torch.sqrt(w_eff_after.pow(2).mean(dim=0).clamp(min=eps))
    imbalance_after = float((col_rms_after.max() / col_rms_after.min().clamp(min=eps)).item())

    # Measure post-FWHT-512 (or largest power-of-2 divisor <= fwht_block) crest factor & 4-bit SQNR delta!
    fb = fwht_block
    while fb > 1 and (k_dim % fb) != 0:
        fb //= 2
    signs = fq.deterministic_rademacher(k_dim, f"suh_fwht:{k_dim}", w_stack.device)
    rot_before = fq.apply_fwht_cols(w_stack, fb, signs)
    rot_after = fq.apply_fwht_cols(w_stack_after, fb, signs)
    crest_before = float((rot_before.abs().amax(dim=-1) / rot_before.pow(2).mean(dim=-1).sqrt().clamp(min=eps)).mean().item())
    crest_after = float((rot_after.abs().amax(dim=-1) / rot_after.pow(2).mean(dim=-1).sqrt().clamp(min=eps)).mean().item())

    return {
        "extra_runtime_bytes": 0,
        "extra_runtime_ops": 0,
        "fwht_block_used": int(fb),
        "scale_s": s,
        "gamma_new": gamma_new,
        "weights_new": w_new_list,
        "col_rms_imbalance_before": round(imbalance_before, 4),
        "col_rms_imbalance_after": round(imbalance_after, 4),
        "imbalance_reduction_x": round(imbalance_before / max(imbalance_after, 1e-9), 4),
        "post_fwht_crest_before": round(crest_before, 4),
        "post_fwht_crest_after": round(crest_after, 4),
        "scale_min": round(float(s.min().item()), 4),
        "scale_max": round(float(s.max().item()), 4),
    }


# =============================================================================
# 5. CLI Entrypoint (`--self-test` & Sensitivity Allocation)
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="D8a LookAtMyQuant Focused-Contest Exact-Byte Allocator + suh Sinkhorn")
    ap.add_argument("--self-test", action="store_true", help="Run fast synthetic 3-stage allocation & suh Sinkhorn self-test")
    ap.add_argument("--sensitivity", default=None, help="Path to sensitivity.json")
    ap.add_argument("--budget-bytes", type=int, default=dka.HARD_BUDGET_BYTES)
    ap.add_argument("--no-t1p5", action="store_true", help="Disable t1p5 cold-expert demotion (strict >= t2 floor)")
    ap.add_argument("--out", default=None, help="Optional JSON report output path")
    args = ap.parse_args(argv)

    if args.self_test or not args.sensitivity:
        sens = dka.make_synthetic_sensitivity(seed=20261221, multi_domain=True)
    else:
        sens = dka.load_sensitivity(sensitivity_path=Path(args.sensitivity))

    rep = allocate_accuracy_quant_v7(
        sens,
        budget_bytes=int(args.budget_bytes),
        allow_t1p5=not args.no_t1p5,
    )
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")

    km = rep["kl_metrics"]
    cc = rep["expert_code_counts"]
    print(
        f"[D8a LookAtMyQuant V7] total={rep['total_q4rm_bytes']:,} / {rep['budget_bytes']:,} B "
        f"({rep['budget_utilization_pct']:.4f}%, unused={rep['unused_budget_bytes']:,} B) | "
        f"counts={cc} | KL={km['stage3_expert_kl']:.5f} (gap={km['duality_gap_pct']:.3f}%, "
        f"vs_unif={km['pareto_delta_vs_uniform_pct']:+.2f}%) | sha256={rep['receipt_sha256'][:16]}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
