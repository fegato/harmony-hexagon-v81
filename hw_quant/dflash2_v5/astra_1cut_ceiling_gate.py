#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/dflash2_v5/astra_1cut_ceiling_gate.py
==============================================

Clean-Room Apache-2.0 Track-B Rule-1 Ceiling Gate for **EG-B3**:
  VTCM-Resident `Astra-Tree` (`<= 4.00 MiB` in `[4..8 MiB)`) +
  **1-Cut Mid-Trunk Early Tree Pruning** (`L12` / `L16` / `L20` QSA seams)
  following `docs/specs/HARMONY_V6_100TPS_DECODE_SPEC.md` §§1-4.

Measures on real `Harmony V6-B` + `DFlash2` top-16 candidate traces across
held-out EN / AR / Code / Math / Tools prompts:
  (a) Offline `K = 8` and `K = 12` `Arbora` / `Astra-Tree` 100% lossless
      greedy acceptance-length (`AL`) lift over the `K = 8` `DFlash2` chain
      (Rule-1 GO gate: `>= +5.0%` at `K = 8` OR `>= +15.0%` at `K = 12`).
  (b) Closed-form ridge-regressed + `Q8_G64`-quantized `0.50 MiB` VTCM
      bilinear token-agreement probe (`W_cut1 [256, 2048]` + calibrated
      `(alpha, beta, gamma)`) at `L12`, `L16`, and `L20` QSA boundaries
      under the **Ancestor-Closed Subtree Invariant** (0.0 Total-Variation
      distance, zero re-verification, bit-identical greedy equivalence).
      (Rule-1 GO gate: `FP_loss < 4.0% @ L16` OR `< 2.5% @ L20`, plus
      spec §4 net `SM8850` speedup `>= 1.10x` and `FP_loss <= 0.5 * dT/T`.)
  (c) Outputs a deterministic canonical JSON Rule-1 GO/NO-GO receipt with
      `receipt_sha256`, Pareto sweep over `K_surv in {4, 5, 6, 8}`, per-domain
      breakdown, VTCM footprint audit, and `SM8850` Rule-2 DDR/latency model.

Modes:
  1. `--mode capture-and-gate` (Blackwell G4): streams a real `fitq` `V6-B`
     checkpoint + `DFlash2` model, saves compact `.pt` trace bundle, and runs
     the full Rule-1 ceiling gate.
  2. `--mode evaluate-traces` (CPU / GPU): evaluates a saved `.pt` trace
     bundle deterministically and emits the JSON Rule-1 receipt.
  3. `--self-test`: runs fast synthetic end-to-end invariant and gate checks.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import heapq
import inspect
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
HW_QUANT_DIR = REPO_ROOT / "hw_quant"
HW_QUANT_V5_DIR = HW_QUANT_DIR / "v5"
for _p in (str(HW_QUANT_DIR), str(HW_QUANT_V5_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# =============================================================================
# 1. Frozen Spec Constants (`HARMONY_V6_100TPS_DECODE_SPEC.md` §§1-4)
# =============================================================================

CUT_SEAM_LAYERS: Tuple[int, ...] = (12, 16, 20)
DFLASH2_TAP_LAYERS: Tuple[int, ...] = (20, 24, 28, 32, 36)
DOMAINS: Tuple[str, ...] = ("code", "math", "json", "arabic", "general")

N_TRUNK_LAYERS = 40
N_EXPERTS = 256
MOE_TOP_K = 8
DFLASH2_SLOTS = 7
DFLASH2_TOP_K = 16
SELECTOR_RANK = 256
HIDDEN_DIM = 2048
Q8_GROUP_SIZE = 64

# Rule-1 Hard GO/NO-GO Thresholds (verbatim from spec & EG-B3 contract)
GATE_A_K8_MIN_LIFT_PCT = 5.0
GATE_A_K12_MIN_LIFT_PCT = 15.0
GATE_B_L16_MAX_FP_LOSS_PCT = 4.0
GATE_B_L20_MAX_FP_LOSS_PCT = 2.5
GATE_B_L12_INFO_FP_LOSS_PCT = 6.0
GATE_SPEC4_MIN_NET_SPEEDUP = 1.10

# VTCM Budget Constants (`HARMONY_V6_100TPS_DECODE_SPEC.md` §1.1 & §1.3)
VTCM_ASTRA_CAP_BYTES = 4 * 1024 * 1024  # 4.00 MiB ([4096..8192 KiB))
VTCM_PROBE_MAX_BYTES = 560 * 1024  # 0.53 MiB sub-block budget (540,684 B exact Q8_G64)

# SM8850 V6-B Rule-2 Silicon Accounting Constants (spec §3.1-3.2 + NG-V21 C2A W2)
SM8850_T1_FIXED_MIB = 1280.53  # Dense 1004.38 + GDN S 120.0 + conv 3.09 + QSA KV 15.65 + hi2 136.41 + 1.0 base
SM8850_LO4_RERANK_MIB_PER_POS = 1.00
SM8850_MOE_HOT_KIB = 926.2  # V6-B hot B=1 expert avg KiB
SM8850_MOE_INC_KIB = 881.1  # V6-B incremental expert avg KiB
SM8850_DF2_BODY_RING_MIB = 143.0  # 133.0 MiB FTQ1-t4 body + 10.0 MiB ring
SM8850_DF2_C2A_W2_HEAD_MIB = 121.72  # Full-248,320 C2A 2-bit FWHT-128 draft head (NG-V21 winner)
SM8850_DF2_HI2_HEAD_MIB = 136.41  # Full-248,320 SPLIT_W6_hi2 draft head
SM8850_T1_GBS_SUST = 68.0
SM8850_T2_GBS_SUST = 60.0
SM8850_T1_GBS_PEAK = 75.36
SM8850_T2_GBS_PEAK = 62.46
SM8850_TAIL_BASE_MS_SUST = 1.50
SM8850_TAIL_PER_K_MS_SUST = 0.30
SM8850_ASTRA_TREE_MS = 0.35
SM8850_CUT_PROBE_MS = 0.12
BYTES_PER_MIB = 1048576.0


def classify_domain(meta: Any, idx: int) -> str:
    """Deterministically classify prompt metadata into 5 held-out evaluation domains."""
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


# =============================================================================
# 2. Ancestor-Closed Draft Tree Primitives & Exact 0-TV Verification
# =============================================================================

@dataclass(frozen=True)
class TreeNode:
    node_id: int
    parent_id: int  # -1 for root
    depth: int  # 0 for root (anchor), 1..7 for drafted slots
    token_id: int
    cand_rank: int  # -1 for root, 0..15 for DFlash2 candidate rank
    edge_prob: float
    edge_logp: float
    reach_prob: float


def verify_ancestor_closed_invariant(
    nodes: Sequence[TreeNode],
    surviving_ids: Sequence[int],
    *,
    max_surv: Optional[int] = None,
) -> Tuple[bool, str]:
    """
    Strictly verify the **Ancestor-Closed Subtree Invariant** (`HARMONY_V6_100TPS_DECODE_SPEC.md` §2.1):
      1. Root `0` is ALWAYS present (`0 in surviving_ids`).
      2. No duplicate or out-of-range node IDs.
      3. For every `v in surviving_ids` with `v != 0`, `nodes[v].parent_id in surviving_ids`.
      4. Optional budget bound: `len(surviving_ids) <= max_surv`.
    """
    if not nodes:
        return False, "empty tree"
    if nodes[0].node_id != 0 or nodes[0].parent_id != -1 or nodes[0].depth != 0:
        return False, "invalid root node at index 0"
    if len(surviving_ids) != len(set(surviving_ids)):
        return False, "duplicate surviving node IDs"
    if max_surv is not None and len(surviving_ids) > max_surv:
        return False, f"surviving count {len(surviving_ids)} > max_surv {max_surv}"
    surv_set = set(surviving_ids)
    if 0 not in surv_set:
        return False, "root node 0 was pruned (violates Theorem 2.1 condition 1)"
    n_nodes = len(nodes)
    for vid in surv_set:
        if vid < 0 or vid >= n_nodes:
            return False, f"node id {vid} out of range [0, {n_nodes})"
        if vid == 0:
            continue
        pid = nodes[vid].parent_id
        if pid not in surv_set:
            return False, f"node {vid} kept without parent {pid} (violates Ancestor-Closed Invariant)"
    return True, "ok"


def _transition_probs_for_parent(
    slot_idx: int,
    parent_rank: int,
    cand_log_probs: np.ndarray,
    trans_log_probs: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(edge_probs[top_k], edge_log_probs[top_k])` at `slot_idx` given `parent_rank`."""
    if trans_log_probs is not None:
        if slot_idx == 0:
            lp = trans_log_probs[0, 0].astype(np.float64)
        else:
            pr = max(0, min(int(parent_rank), trans_log_probs.shape[1] - 1))
            lp = trans_log_probs[slot_idx, pr].astype(np.float64)
    else:
        lp = cand_log_probs[slot_idx].astype(np.float64)
    # Re-normalize defensively in log space for exact probability semantics
    m = float(np.max(lp))
    lse = m + math.log(max(float(np.sum(np.exp(lp - m))), 1e-30))
    lp_norm = lp - lse
    p_norm = np.exp(lp_norm)
    return p_norm, lp_norm


def build_greedy_chain(
    anchor_tok: int,
    cand_ids: np.ndarray,  # [S, C] int
    cand_log_probs: np.ndarray,  # [S, C] float
    *,
    budget_k: int = 8,
    trans_log_probs: Optional[np.ndarray] = None,
) -> List[TreeNode]:
    """Build standard single-path greedy `DFlash2` chain of size `min(budget_k, S + 1)`."""
    n_slots = int(cand_ids.shape[0])
    k_lim = max(1, min(int(budget_k), n_slots + 1))
    nodes: List[TreeNode] = [
        TreeNode(
            node_id=0,
            parent_id=-1,
            depth=0,
            token_id=int(anchor_tok),
            cand_rank=-1,
            edge_prob=1.0,
            edge_logp=0.0,
            reach_prob=1.0,
        )
    ]
    prev_rank = 0
    reach = 1.0
    for d in range(k_lim - 1):
        p_vec, lp_vec = _transition_probs_for_parent(d, prev_rank, cand_log_probs, trans_log_probs)
        best_c = int(np.argmax(lp_vec))
        ep = float(p_vec[best_c])
        elp = float(lp_vec[best_c])
        reach = reach * ep
        nodes.append(
            TreeNode(
                node_id=d + 1,
                parent_id=d,
                depth=d + 1,
                token_id=int(cand_ids[d, best_c]),
                cand_rank=best_c,
                edge_prob=ep,
                edge_logp=elp,
                reach_prob=reach,
            )
        )
        prev_rank = best_c
    return nodes


def build_astra_tree(
    anchor_tok: int,
    cand_ids: np.ndarray,  # [S, C] int
    cand_log_probs: np.ndarray,  # [S, C] float
    *,
    budget_k: int = 12,
    trans_log_probs: Optional[np.ndarray] = None,
    max_branch: int = 8,
    temp_scale: float = 1.0,
) -> List[TreeNode]:
    """
    Build a cost-calibrated **Ancestor-Closed `Arbora` / `Astra-Tree`** of exact size
    `budget_k` (including root anchor `0`) via best-first cumulative reach expansion.
    Guarantees every parent is expanded strictly before its children (ancestor-closed
    by construction) and deduplicates sibling token IDs under the same parent.
    """
    n_slots, top_c = int(cand_ids.shape[0]), int(cand_ids.shape[1])
    k_lim = max(1, int(budget_k))
    b_lim = max(1, min(int(max_branch), top_c))
    inv_t = 1.0 / max(float(temp_scale), 1e-4)

    root = TreeNode(
        node_id=0,
        parent_id=-1,
        depth=0,
        token_id=int(anchor_tok),
        cand_rank=-1,
        edge_prob=1.0,
        edge_logp=0.0,
        reach_prob=1.0,
    )
    nodes: List[TreeNode] = [root]
    if k_lim == 1 or n_slots == 0:
        return nodes

    # Heap items: (-reach_prob, depth, parent_id, cand_rank, token_id, edge_prob, edge_logp)
    heap: List[Tuple[float, int, int, int, int, float, float]] = []

    def _push_children(parent: TreeNode) -> None:
        slot = parent.depth
        if slot >= n_slots:
            return
        p_vec, lp_vec = _transition_probs_for_parent(slot, parent.cand_rank, cand_log_probs, trans_log_probs)
        if abs(inv_t - 1.0) > 1e-6:
            scaled = lp_vec * inv_t
            mx = float(np.max(scaled))
            lse = mx + math.log(max(float(np.sum(np.exp(scaled - mx))), 1e-30))
            lp_vec = scaled - lse
            p_vec = np.exp(lp_vec)
        order = np.argsort(-lp_vec, kind="mergesort")[:b_lim]
        seen_toks: set[int] = set()
        for c_idx in order:
            c = int(c_idx)
            tok = int(cand_ids[slot, c])
            if tok in seen_toks:
                continue
            seen_toks.add(tok)
            ep = float(p_vec[c])
            elp = float(lp_vec[c])
            rp = parent.reach_prob * ep
            heapq.heappush(heap, (-rp, slot + 1, parent.node_id, c, tok, ep, elp))

    _push_children(root)
    while len(nodes) < k_lim and heap:
        neg_rp, depth, pid, c_rank, tok, ep, elp = heapq.heappop(heap)
        nid = len(nodes)
        node = TreeNode(
            node_id=nid,
            parent_id=pid,
            depth=depth,
            token_id=tok,
            cand_rank=c_rank,
            edge_prob=ep,
            edge_logp=elp,
            reach_prob=-neg_rp,
        )
        nodes.append(node)
        if len(nodes) < k_lim:
            _push_children(node)

    ok, msg = verify_ancestor_closed_invariant(nodes, list(range(len(nodes))))
    assert ok, f"build_astra_tree internal invariant error: {msg}"
    return nodes


def verify_tree_greedy_lossless(
    nodes: Sequence[TreeNode],
    target_greedy_next: Sequence[int],  # [S] ground-truth next tokens after anchor
    *,
    active_ids: Optional[Sequence[int]] = None,
) -> Tuple[int, List[int]]:
    """
    Exact 100% lossless (`0-TV`) greedy tree verification.
    Returns `(accepted_len, accepted_node_ids)`:
      - `accepted_len = 1 + matched_draft_depth` (includes the guaranteed target bonus token).
      - `accepted_node_ids` starts with `[0]` and appends every matched tree node ID along
        the exact greedy path.
    """
    if active_ids is None:
        active_set = set(range(len(nodes)))
    else:
        ok, msg = verify_ancestor_closed_invariant(nodes, active_ids)
        if not ok:
            raise ValueError(f"verify_tree_greedy_lossless invariant violation: {msg}")
        active_set = set(active_ids)

    children_by_parent: Dict[int, List[TreeNode]] = {}
    for nd in nodes:
        if nd.node_id in active_set and nd.parent_id >= 0:
            children_by_parent.setdefault(nd.parent_id, []).append(nd)

    cur = 0
    accepted_nodes = [0]
    matched = 0
    for d, tgt in enumerate(target_greedy_next):
        tgt_id = int(tgt)
        hit_node: Optional[TreeNode] = None
        for ch in children_by_parent.get(cur, ()):
            if ch.token_id == tgt_id:
                hit_node = ch
                break
        if hit_node is None:
            break
        matched += 1
        cur = hit_node.node_id
        accepted_nodes.append(cur)
    return 1 + matched, accepted_nodes


def prune_tree_ancestor_closed(
    nodes: Sequence[TreeNode],
    edge_scores: Mapping[int, float],  # node_id (v > 0) -> calibrated s_{L*}(parent(v) -> v) in (0, 1]
    k_surv: int,
) -> List[int]:
    """
    Hard-guaranteed Top-`k_surv` **Ancestor-Closed Subtree Pruner** (`spec §2.2`).
    Computes cumulative probe reach `R(v) = prod_{w in P(v)} s_{L*}(w)` and selects the
    highest-value ancestor-closed subtree containing root `0` of exact size `min(k_surv, len(nodes))`.
    """
    n_nodes = len(nodes)
    target_k = max(1, min(int(k_surv), n_nodes))
    if target_k == n_nodes:
        return list(range(n_nodes))

    # Build child adjacency list and cumulative reach scores in topological (index) order
    children: Dict[int, List[int]] = {}
    reach = [0.0] * n_nodes
    reach[0] = 1.0
    for nd in nodes:
        if nd.node_id == 0:
            continue
        children.setdefault(nd.parent_id, []).append(nd.node_id)
        s = float(edge_scores.get(nd.node_id, nd.edge_prob))
        s = max(1e-7, min(1.0, s))
        reach[nd.node_id] = reach[nd.parent_id] * s

    surviving: List[int] = [0]
    # Max-frontier heap: (-reach[v], depth, v)
    frontier: List[Tuple[float, int, int]] = []
    for ch in children.get(0, ()):
        heapq.heappush(frontier, (-reach[ch], nodes[ch].depth, ch))

    while len(surviving) < target_k and frontier:
        _neg_r, _dep, vid = heapq.heappop(frontier)
        surviving.append(vid)
        for ch in children.get(vid, ()):
            heapq.heappush(frontier, (-reach[ch], nodes[ch].depth, ch))

    surviving.sort()
    ok, msg = verify_ancestor_closed_invariant(nodes, surviving, max_surv=target_k)
    assert ok, f"prune_tree_ancestor_closed violated invariant: {msg}"
    return surviving


# =============================================================================
# 3. 0.50 MiB VTCM Q8_G64 Bilinear Token-Agreement Probe (`spec §2.2`)
# =============================================================================

def rms_norm_np(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Row-wise RMSNorm returning float64 array of identical shape."""
    xf = np.asarray(x, dtype=np.float64)
    ms = np.mean(xf * xf, axis=-1, keepdims=True)
    return xf / np.sqrt(ms + eps)


def quantize_q8_g64(w: np.ndarray, group_size: int = Q8_GROUP_SIZE) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Harmony `Q8_G64` symmetric quantization (`int8` [-127, 127] + non-FTZ FP16 scales).
    Returns `(w_deq_f32, q_i8, scales_f16)`.
    """
    wf = np.asarray(w, dtype=np.float32)
    rows, cols = wf.shape
    if cols % group_size != 0:
        raise ValueError(f"Q8_G64 requires cols ({cols}) % {group_size} == 0")
    n_grp = cols // group_size
    wg = wf.reshape(rows, n_grp, group_size)
    amax = np.max(np.abs(wg), axis=-1)  # [rows, n_grp]
    sc_f32 = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    # Non-FTZ guard: clamp tiny nonzero scales to min normal FP16 (2^-14)
    fp16_min_normal = np.float32(2.0 ** -14)
    sc_f32 = np.where(amax > 0.0, np.maximum(sc_f32, fp16_min_normal), np.float32(1.0))
    sc_f16 = sc_f32.astype(np.float16)
    sc_eff = sc_f16.astype(np.float32)
    q = np.clip(np.rint(wg / sc_eff[:, :, None]), -127, 127).astype(np.int8)
    w_deq = (q.astype(np.float32) * sc_eff[:, :, None]).reshape(rows, cols)
    return w_deq, q.reshape(rows, cols), sc_f16


def fit_logistic_3param_irls(
    align: np.ndarray,
    log_q: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 1e-2,
    max_iter: int = 40,
) -> Tuple[float, float, float]:
    """
    Deterministic L2-regularized Newton-Raphson / IRLS fit for:
      `s = sigmoid(alpha * align + beta * log_q + gamma)`
    Zero external ML dependencies (pure NumPy float64).
    """
    x_mat = np.stack(
        [
            np.asarray(align, dtype=np.float64),
            np.asarray(log_q, dtype=np.float64),
            np.ones(len(y), dtype=np.float64),
        ],
        axis=1,
    )
    yv = np.asarray(y, dtype=np.float64)
    theta = np.array([2.0, 0.5, 0.0], dtype=np.float64)
    reg = np.diag([float(l2), float(l2), 1e-6])

    for _ in range(max_iter):
        z = np.clip(x_mat @ theta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(p * (1.0 - p), 1e-9)
        grad = x_mat.T @ (p - yv) + reg @ theta
        hess = (x_mat.T * w) @ x_mat + reg
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        theta_next = theta - step
        if float(np.max(np.abs(step))) < 1e-7:
            theta = theta_next
            break
        theta = theta_next
    return float(theta[0]), float(theta[1]), float(theta[2])


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney / rank AUROC without external libraries."""
    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y > 0.5))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Assign average ranks for ties (1-indexed)
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[y_sorted > 0.5]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over `n_bins` uniform probability bins."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    n = len(p)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        mask = (p >= lo) & (p < hi if b < n_bins - 1 else p <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


@dataclass
class BilinearCutProbe:
    cut_layer: int
    w_cut1_fp32: np.ndarray  # [R, D] float32 (256 x 2048)
    w_cut1_q8_deq: np.ndarray  # [R, D] float32 dequantized Q8_G64
    q8_bytes: int
    scale_bytes: int
    total_vtcm_bytes: int
    ridge_lambda: float
    alpha: float
    beta: float
    gamma: float
    alpha_fp32: float
    beta_fp32: float
    gamma_fp32: float
    sqnr_db: float

    def score_edges(
        self,
        parent_hidden: np.ndarray,  # [E, D]
        cand_succ_emb: np.ndarray,  # [E, R]
        edge_log_q: np.ndarray,  # [E]
        *,
        use_q8: bool = True,
    ) -> np.ndarray:
        """Compute calibrated `s_{L*}(u -> v) in (0, 1)` for `E` candidate tree edges."""
        w = self.w_cut1_q8_deq if use_q8 else self.w_cut1_fp32
        a, b, g = (self.alpha, self.beta, self.gamma) if use_q8 else (self.alpha_fp32, self.beta_fp32, self.gamma_fp32)
        proj = rms_norm_np(np.asarray(parent_hidden, dtype=np.float64) @ w.astype(np.float64).T)
        succ = rms_norm_np(np.asarray(cand_succ_emb, dtype=np.float64))
        align = np.mean(proj * succ, axis=-1)  # normalized inner product in [-1, 1]
        lq = np.clip(np.asarray(edge_log_q, dtype=np.float64), -20.0, 0.0)
        z = np.clip(a * align + b * lq + g, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))


def fit_bilinear_cut_probe(
    cut_layer: int,
    h_train: np.ndarray,  # [N_reg, D] parent cut-seam hidden states
    e_target_train: np.ndarray,  # [N_reg, R] successor embeddings of true next tokens
    edge_h_train: np.ndarray,  # [N_edges, D]
    edge_e_train: np.ndarray,  # [N_edges, R]
    edge_logq_train: np.ndarray,  # [N_edges]
    edge_y_train: np.ndarray,  # [N_edges] binary acceptance labels
    *,
    lambda_grid: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
    group_size: int = Q8_GROUP_SIZE,
) -> BilinearCutProbe:
    """
    Fit `W_cut1 [R, D]` via cross-validated closed-form ridge regression, quantize
    to exact Harmony `Q8_G64`, and calibrate `(alpha, beta, gamma)` via IRLS.
    """
    hf = np.asarray(h_train, dtype=np.float64)
    ef = rms_norm_np(np.asarray(e_target_train, dtype=np.float64))
    n_reg, d_in = hf.shape
    d_out = ef.shape[1]

    # Deterministic 80/20 internal CV split inside train set for lambda selection
    n_cv_tr = max(1, int(0.8 * n_reg))
    h_tr, e_tr = hf[:n_cv_tr], ef[:n_cv_tr]
    h_va, e_va = (hf[n_cv_tr:], ef[n_cv_tr:]) if n_cv_tr < n_reg else (hf, ef)

    gram_tr = h_tr.T @ h_tr
    rhs_tr = h_tr.T @ e_tr
    eye_d = np.eye(d_in, dtype=np.float64)

    best_lam = float(lambda_grid[0])
    best_cos = -1e9
    for lam in lambda_grid:
        lam_f = float(lam)
        try:
            w_t = np.linalg.solve(gram_tr + lam_f * eye_d, rhs_tr)
        except np.linalg.LinAlgError:
            w_t = np.linalg.lstsq(gram_tr + lam_f * eye_d, rhs_tr, rcond=None)[0]
        pred_va = rms_norm_np(h_va @ w_t)
        cos_va = float(np.mean(np.mean(pred_va * e_va, axis=-1)))
        if cos_va > best_cos:
            best_cos = cos_va
            best_lam = lam_f

    # Refit on 100% of train split using best_lam
    gram_full = hf.T @ hf
    rhs_full = hf.T @ ef
    try:
        w_full_t = np.linalg.solve(gram_full + best_lam * eye_d, rhs_full)
    except np.linalg.LinAlgError:
        w_full_t = np.linalg.lstsq(gram_full + best_lam * eye_d, rhs_full, rcond=None)[0]
    w_fp32 = w_full_t.T.astype(np.float32)  # [R, D]

    # Exact Q8_G64 quantization (zero surprise on Hexagon v81 VTCM!)
    w_q8_deq, q_i8, sc_f16 = quantize_q8_g64(w_fp32, group_size=group_size)
    sig_pow = float(np.mean(w_fp32.astype(np.float64) ** 2))
    err_pow = float(np.mean((w_fp32.astype(np.float64) - w_q8_deq.astype(np.float64)) ** 2))
    sqnr_db = 10.0 * math.log10(max(sig_pow, 1e-18) / max(err_pow, 1e-18))

    q8_bytes = int(q_i8.nbytes)
    scale_bytes = int(sc_f16.nbytes)
    total_vtcm_bytes = q8_bytes + scale_bytes + 12  # + 3 FP32 calibration scalars

    # Calibrate (alpha, beta, gamma) on train edges for both Q8_G64 and FP32
    eh = np.asarray(edge_h_train, dtype=np.float64)
    ee = rms_norm_np(np.asarray(edge_e_train, dtype=np.float64))
    lq = np.clip(np.asarray(edge_logq_train, dtype=np.float64), -20.0, 0.0)
    ey = np.asarray(edge_y_train, dtype=np.float64)

    align_q8 = np.mean(rms_norm_np(eh @ w_q8_deq.astype(np.float64).T) * ee, axis=-1)
    align_fp = np.mean(rms_norm_np(eh @ w_fp32.astype(np.float64).T) * ee, axis=-1)
    a_q8, b_q8, g_q8 = fit_logistic_3param_irls(align_q8, lq, ey)
    a_fp, b_fp, g_fp = fit_logistic_3param_irls(align_fp, lq, ey)

    return BilinearCutProbe(
        cut_layer=int(cut_layer),
        w_cut1_fp32=w_fp32,
        w_cut1_q8_deq=w_q8_deq,
        q8_bytes=q8_bytes,
        scale_bytes=scale_bytes,
        total_vtcm_bytes=total_vtcm_bytes,
        ridge_lambda=best_lam,
        alpha=a_q8,
        beta=b_q8,
        gamma=g_q8,
        alpha_fp32=a_fp,
        beta_fp32=b_fp,
        gamma_fp32=g_fp,
        sqnr_db=float(sqnr_db),
    )


# =============================================================================
# 4. SM8850 Rule-2 Full-System Cost & Throughput Model (`spec §§3.1-3.2`)
# =============================================================================

def estimate_unique_experts_per_layer(k: int, rho: float = 0.50) -> float:
    """
    Correlated MoE unique-expert expectation across `256` experts (`top-8`):
      `u(1) = 8.0`, `u(K) = 256 * (1 - (1 - 8/256) * (1 - 8*rho/256)^(K-1))`.
    Matches `HARMONY_V6_100TPS_DECODE_SPEC.md` §3.1 (`K=8 -> 30.2E` at `rho=0.45`, `37.7E` at `rho=0.60`).
    """
    kk = max(1, int(k))
    if kk == 1:
        return float(MOE_TOP_K)
    p0 = float(MOE_TOP_K) / float(N_EXPERTS)
    p_inc = (float(MOE_TOP_K) * float(rho)) / float(N_EXPERTS)
    return float(N_EXPERTS) * (1.0 - (1.0 - p0) * ((1.0 - p_inc) ** (kk - 1)))


def moe_mib_for_layers(u_per_layer: float, n_layers: int) -> float:
    """Exact V6-B Tier-2 MoE MiB across `n_layers` (`926.2 KiB` hot B=1 + `881.1 KiB` inc)."""
    hot_e = min(float(MOE_TOP_K), float(u_per_layer))
    inc_e = max(0.0, float(u_per_layer) - hot_e)
    per_layer_kib = hot_e * SM8850_MOE_HOT_KIB + inc_e * SM8850_MOE_INC_KIB
    return (per_layer_kib * float(n_layers)) / 1024.0


def model_sm8850_step_ms(
    k_init: int,
    *,
    cut_layer: Optional[int] = None,
    k_surv: Optional[int] = None,
    use_astra_tree: bool = False,
    rho: float = 0.50,
    empirical_u_by_k: Optional[Mapping[int, float]] = None,
    draft_head_mib: float = SM8850_DF2_C2A_W2_HEAD_MIB,
    peak: bool = False,
) -> Dict[str, float]:
    """
    Rule-2 full-system SM8850 step time (`ms`) and DDR accounting (`MiB`) for
    `V6-B` + `DFlash2` (`C2A W2` full-248K default per `NG-V21-DRAFT-VOCAB-PRUNE`)
    with optional `Astra-Tree` (`0 B` DDR, `+0.35 ms`) and 1-Cut pruning (`0 B` DDR, `+0.12 ms`).
    """
    t1_gbs = SM8850_T1_GBS_PEAK if peak else SM8850_T1_GBS_SUST
    t2_gbs = SM8850_T2_GBS_PEAK if peak else SM8850_T2_GBS_SUST

    def _u(k: int) -> float:
        if empirical_u_by_k and k in empirical_u_by_k:
            return float(empirical_u_by_k[k])
        return estimate_unique_experts_per_layer(k, rho=rho)

    k_final = int(k_surv) if (cut_layer is not None and k_surv is not None) else int(k_init)
    if cut_layer is not None and k_surv is not None:
        l_pre = max(0, min(N_TRUNK_LAYERS, int(cut_layer)))
        l_post = N_TRUNK_LAYERS - l_pre
        moe_mib = moe_mib_for_layers(_u(k_init), l_pre) + moe_mib_for_layers(_u(k_surv), l_post)
        k_eff = (l_pre * float(k_init) + l_post * float(k_surv)) / float(N_TRUNK_LAYERS)
        probe_ms = SM8850_CUT_PROBE_MS
    else:
        moe_mib = moe_mib_for_layers(_u(k_init), N_TRUNK_LAYERS)
        k_eff = float(k_init)
        probe_ms = 0.0

    # Tier-1 target (subtracting 1.0 base rerank already counted in SM8850_T1_FIXED_MIB -> add k_final * 1.0)
    t1_target_mib = (SM8850_T1_FIXED_MIB - 1.0) + SM8850_LO4_RERANK_MIB_PER_POS * float(k_final)
    draft_mib = SM8850_DF2_BODY_RING_MIB + float(draft_head_mib)
    t1_total_mib = t1_target_mib + draft_mib

    # Exact SI GB/s conversion (`1 MiB = 1,048,576 B`, `1 GB = 1e9 B`, matching spec §3.1)
    t1_ms = (t1_total_mib * BYTES_PER_MIB) / (t1_gbs * 1.0e6)
    t2_ms = (moe_mib * BYTES_PER_MIB) / (t2_gbs * 1.0e6)
    tail_ms = (1.00 + 0.20 * k_eff) if peak else (SM8850_TAIL_BASE_MS_SUST + SM8850_TAIL_PER_K_MS_SUST * k_eff)
    astra_ms = SM8850_ASTRA_TREE_MS if use_astra_tree else 0.0
    total_ms = t1_ms + t2_ms + tail_ms + astra_ms + probe_ms

    return {
        "t1_target_mib": round(t1_target_mib, 3),
        "draft_mib": round(draft_mib, 3),
        "moe_mib": round(moe_mib, 3),
        "total_ddr_mib": round(t1_total_mib + moe_mib, 3),
        "t1_ms": round(t1_ms, 4),
        "t2_ms": round(t2_ms, 4),
        "tail_ms": round(tail_ms, 4),
        "astra_ms": round(astra_ms, 4),
        "probe_ms": round(probe_ms, 4),
        "total_step_ms": round(total_ms, 4),
    }


# =============================================================================
# 5. End-to-End Rule-1 Ceiling Evaluator (Offline Traces -> Deterministic Receipt)
# =============================================================================

def _extract_node_hidden_and_succ(
    anchor_idx: int,
    nodes: Sequence[TreeNode],
    cut_hidden: np.ndarray,  # [N_anchors, S+1, D]
    succ_cb: np.ndarray,  # [V_or_local, R]
    token_to_succ_idx: Optional[Mapping[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """
    Gather per-edge `(parent_h[E, D], child_succ[E, R], edge_logq[E], child_node_ids)`
    for all non-root edges `(parent(v) -> v)` in `nodes`.
    """
    d_hid = cut_hidden.shape[-1]
    d_rank = succ_cb.shape[-1]
    s_cap = cut_hidden.shape[1] - 1
    edges = [nd for nd in nodes if nd.node_id > 0]
    if not edges:
        return (
            np.zeros((0, d_hid), dtype=np.float32),
            np.zeros((0, d_rank), dtype=np.float32),
            np.zeros((0,), dtype=np.float64),
            [],
        )
    ph = np.empty((len(edges), d_hid), dtype=np.float32)
    se = np.empty((len(edges), d_rank), dtype=np.float32)
    lq = np.empty((len(edges),), dtype=np.float64)
    nids: List[int] = []
    for i, nd in enumerate(edges):
        p_depth = min(nodes[nd.parent_id].depth, s_cap)
        ph[i] = cut_hidden[anchor_idx, p_depth]
        s_idx = token_to_succ_idx[nd.token_id] if token_to_succ_idx is not None else nd.token_id
        se[i] = succ_cb[s_idx]
        lq[i] = nd.edge_logp
        nids.append(nd.node_id)
    return ph, se, lq, nids


def _stratified_train_val_split(domains: Sequence[str], train_frac: float = 0.60) -> Tuple[List[int], List[int]]:
    """Deterministic contiguous-per-domain train/val split (zero leakage, zero shuffling drift)."""
    by_dom: Dict[str, List[int]] = {}
    for i, dom in enumerate(domains):
        by_dom.setdefault(str(dom), []).append(i)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for dom in sorted(by_dom.keys()):
        idxs = by_dom[dom]
        n = len(idxs)
        if n <= 1:
            train_idx.extend(idxs)
            val_idx.extend(idxs)
        else:
            split = max(1, min(n - 1, int(round(n * train_frac))))
            train_idx.extend(idxs[:split])
            val_idx.extend(idxs[split:])
    return sorted(train_idx), sorted(val_idx)


def evaluate_astra_1cut_traces(
    trace_bundle: Mapping[str, Any],
    *,
    train_frac: float = 0.60,
    k_surv_grid: Sequence[int] = (4, 5, 6, 8),
    primary_k_surv: int = 5,
    max_branch: int = 8,
    rho_fallback: float = 0.50,
    cut_layers: Sequence[int] = CUT_SEAM_LAYERS,
) -> Dict[str, Any]:
    """
    Run the complete EG-B3 Rule-1 ceiling gate over a trace bundle containing:
      - `anchor_ids`: `[N]` int64
      - `target_greedy`: `[N, 7]` int64 (exact ground-truth next 7 tokens)
      - `cand_ids`: `[N, 7, 16]` int64 (`DFlash2` top-16 candidate IDs)
      - `cand_log_probs`: `[N, 7, 16]` float32
      - `trans_log_probs`: optional `[N, 7, 16, 16]` float32 (predecessor-conditioned Markov scores)
      - `cut_hidden`: dict `{layer_id: [N, 8, D] float32/bf16}` for `L* in {12, 16, 20}`
      - `succ_embeddings`: `[V_local, R]` float32 (`CandidateSelector` successor codebook rows)
      - `token_to_succ_idx`: optional dict `{token_id: row_idx}` (if local table instead of full vocab)
      - `domains`: list of `N` domain labels
      - `empirical_u_by_k`: optional dict `{k: mean_unique_experts_per_layer}`
    Returns a deterministic Rule-1 GO/NO-GO receipt dictionary.
    """
    def _to_np(x: Any, dtype: Any) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().float().numpy().astype(dtype) if dtype in (np.float32, np.float64) else x.detach().cpu().numpy().astype(dtype)
        return np.asarray(x, dtype=dtype)

    anchor_ids = _to_np(trace_bundle["anchor_ids"], np.int64)
    target_greedy = _to_np(trace_bundle["target_greedy"], np.int64)
    cand_ids = _to_np(trace_bundle["cand_ids"], np.int64)
    cand_log_probs = _to_np(trace_bundle["cand_log_probs"], np.float32)
    trans_raw = trace_bundle.get("trans_log_probs")
    trans_log_probs = _to_np(trans_raw, np.float32) if trans_raw is not None else None
    succ_cb = _to_np(trace_bundle["succ_embeddings"], np.float32)
    tok_map_raw = trace_bundle.get("token_to_succ_idx")
    tok_map: Optional[Dict[int, int]] = (
        {int(k): int(v) for k, v in tok_map_raw.items()} if tok_map_raw is not None else None
    )

    n_anchors = int(anchor_ids.shape[0])
    domains = [str(d) for d in trace_bundle.get("domains", [classify_domain("", i) for i in range(n_anchors)])]
    if len(domains) != n_anchors:
        raise ValueError(f"domains len {len(domains)} != n_anchors {n_anchors}")

    raw_cut = trace_bundle["cut_hidden"]
    cut_hidden: Dict[int, np.ndarray] = {}
    for l_req in cut_layers:
        key = l_req if l_req in raw_cut else str(l_req)
        if key in raw_cut:
            cut_hidden[int(l_req)] = _to_np(raw_cut[key], np.float32)
    if not cut_hidden:
        raise ValueError(f"trace_bundle['cut_hidden'] has none of requested cut_layers {cut_layers}")

    emp_u_raw = trace_bundle.get("empirical_u_by_k") or {}
    emp_u: Dict[int, float] = {int(k): float(v) for k, v in emp_u_raw.items()}

    train_idx, val_idx = _stratified_train_val_split(domains, train_frac=train_frac)
    val_set = set(val_idx)

    # -------------------------------------------------------------------------
    # Part (a): Offline K=8 & K=12 Arbora / Astra-Tree Lossless AL Lift
    # -------------------------------------------------------------------------
    chains_k8: List[List[TreeNode]] = []
    trees_k8: List[List[TreeNode]] = []
    trees_k12: List[List[TreeNode]] = []
    al_chain_all = np.zeros(n_anchors, dtype=np.float64)
    al_k8_all = np.zeros(n_anchors, dtype=np.float64)
    al_k12_all = np.zeros(n_anchors, dtype=np.float64)
    tree_k12_accepted_sets: List[set[int]] = []

    for i in range(n_anchors):
        tr_i = trans_log_probs[i] if trans_log_probs is not None else None
        ch8 = build_greedy_chain(int(anchor_ids[i]), cand_ids[i], cand_log_probs[i], budget_k=8, trans_log_probs=tr_i)
        tk8 = build_astra_tree(
            int(anchor_ids[i]), cand_ids[i], cand_log_probs[i], budget_k=8, trans_log_probs=tr_i, max_branch=max_branch
        )
        tk12 = build_astra_tree(
            int(anchor_ids[i]), cand_ids[i], cand_log_probs[i], budget_k=12, trans_log_probs=tr_i, max_branch=max_branch
        )
        chains_k8.append(ch8)
        trees_k8.append(tk8)
        trees_k12.append(tk12)

        alc, _ = verify_tree_greedy_lossless(ch8, target_greedy[i])
        al8, _ = verify_tree_greedy_lossless(tk8, target_greedy[i])
        al12, acc12 = verify_tree_greedy_lossless(tk12, target_greedy[i])
        al_chain_all[i] = float(alc)
        al_k8_all[i] = float(al8)
        al_k12_all[i] = float(al12)
        tree_k12_accepted_sets.append(set(acc12))

    # Measure Part (a) strictly on held-out val split (also report full-trace summary)
    val_arr = np.asarray(val_idx, dtype=np.int64)
    mean_al_chain = float(np.mean(al_chain_all[val_arr]))
    mean_al_k8 = float(np.mean(al_k8_all[val_arr]))
    mean_al_k12 = float(np.mean(al_k12_all[val_arr]))
    lift_k8_pct = 100.0 * (mean_al_k8 - mean_al_chain) / max(mean_al_chain, 1e-9)
    lift_k12_pct = 100.0 * (mean_al_k12 - mean_al_chain) / max(mean_al_chain, 1e-9)

    per_domain_a: Dict[str, Dict[str, Any]] = {}
    for dom in sorted(set(domains[i] for i in val_idx)):
        d_idxs = np.asarray([i for i in val_idx if domains[i] == dom], dtype=np.int64)
        c_m = float(np.mean(al_chain_all[d_idxs]))
        k8_m = float(np.mean(al_k8_all[d_idxs]))
        k12_m = float(np.mean(al_k12_all[d_idxs]))
        per_domain_a[dom] = {
            "n_val_anchors": int(len(d_idxs)),
            "al_chain_k8": round(c_m, 4),
            "al_tree_k8": round(k8_m, 4),
            "al_tree_k12": round(k12_m, 4),
            "lift_k8_pct": round(100.0 * (k8_m - c_m) / max(c_m, 1e-9), 3),
            "lift_k12_pct": round(100.0 * (k12_m - c_m) / max(c_m, 1e-9), 3),
        }

    gate_a_k8_pass = bool(lift_k8_pct >= GATE_A_K8_MIN_LIFT_PCT)
    gate_a_k12_pass = bool(lift_k12_pct >= GATE_A_K12_MIN_LIFT_PCT)
    gate_a_pass = bool(gate_a_k8_pass or gate_a_k12_pass)

    # -------------------------------------------------------------------------
    # Part (b): 0.50 MiB VTCM Q8_G64 Bilinear Cut Probe at L12 / L16 / L20
    # -------------------------------------------------------------------------
    step_chain_c2a = model_sm8850_step_ms(
        8, use_astra_tree=False, rho=rho_fallback, empirical_u_by_k=emp_u, draft_head_mib=SM8850_DF2_C2A_W2_HEAD_MIB
    )
    step_k8_tree_c2a = model_sm8850_step_ms(
        8, use_astra_tree=True, rho=rho_fallback, empirical_u_by_k=emp_u, draft_head_mib=SM8850_DF2_C2A_W2_HEAD_MIB
    )
    step_k12_nocut_c2a = model_sm8850_step_ms(
        12, use_astra_tree=True, rho=rho_fallback, empirical_u_by_k=emp_u, draft_head_mib=SM8850_DF2_C2A_W2_HEAD_MIB
    )
    toks_chain_c2a = mean_al_chain / (step_chain_c2a["total_step_ms"] / 1000.0)
    toks_k8_tree_c2a = mean_al_k8 / (step_k8_tree_c2a["total_step_ms"] / 1000.0)
    toks_k12_nocut_c2a = mean_al_k12 / (step_k12_nocut_c2a["total_step_ms"] / 1000.0)

    seam_results: Dict[str, Any] = {}
    invariant_checks_passed = 0
    invariant_checks_total = 0

    for cut_l in sorted(cut_hidden.keys()):
        ch_mat = cut_hidden[cut_l]  # [N, S+1, D]
        n_slots = int(target_greedy.shape[1])

        # Build ridge regression training set from train_idx (all parent positions 0..n_slots-1)
        h_reg_list: List[np.ndarray] = []
        e_reg_list: List[np.ndarray] = []
        for idx in train_idx:
            for d in range(min(n_slots, ch_mat.shape[1])):
                tgt_tok = int(target_greedy[idx, d])
                s_row = tok_map[tgt_tok] if tok_map is not None else tgt_tok
                h_reg_list.append(ch_mat[idx, d])
                e_reg_list.append(succ_cb[s_row])
        h_reg = np.stack(h_reg_list, axis=0)
        e_reg = np.stack(e_reg_list, axis=0)

        # Build binary edge acceptance dataset over K=12 trees on train_idx
        eh_tr_list: List[np.ndarray] = []
        ee_tr_list: List[np.ndarray] = []
        lq_tr_list: List[np.ndarray] = []
        ey_tr_list: List[np.ndarray] = []
        for idx in train_idx:
            ph, se, lq, nids = _extract_node_hidden_and_succ(idx, trees_k12[idx], ch_mat, succ_cb, tok_map)
            if len(nids) == 0:
                continue
            acc_set = tree_k12_accepted_sets[idx]
            y_vec = np.asarray([1.0 if nid in acc_set else 0.0 for nid in nids], dtype=np.float64)
            eh_tr_list.append(ph)
            ee_tr_list.append(se)
            lq_tr_list.append(lq)
            ey_tr_list.append(y_vec)

        probe = fit_bilinear_cut_probe(
            cut_l,
            h_reg,
            e_reg,
            np.concatenate(eh_tr_list, axis=0),
            np.concatenate(ee_tr_list, axis=0),
            np.concatenate(lq_tr_list, axis=0),
            np.concatenate(ey_tr_list, axis=0),
        )

        # Evaluate probe edge AUROC / ECE on held-out val_idx (both Q8_G64 and FP32!)
        val_scores_q8: List[np.ndarray] = []
        val_scores_fp32: List[np.ndarray] = []
        val_labels: List[np.ndarray] = []
        val_edge_score_maps_q8: Dict[int, Dict[int, float]] = {}
        val_edge_score_maps_fp32: Dict[int, Dict[int, float]] = {}

        for idx in val_idx:
            ph, se, lq, nids = _extract_node_hidden_and_succ(idx, trees_k12[idx], ch_mat, succ_cb, tok_map)
            if len(nids) == 0:
                val_edge_score_maps_q8[idx] = {}
                val_edge_score_maps_fp32[idx] = {}
                continue
            sc_q8 = probe.score_edges(ph, se, lq, use_q8=True)
            sc_fp = probe.score_edges(ph, se, lq, use_q8=False)
            acc_set = tree_k12_accepted_sets[idx]
            y_vec = np.asarray([1.0 if nid in acc_set else 0.0 for nid in nids], dtype=np.float64)
            val_scores_q8.append(sc_q8)
            val_scores_fp32.append(sc_fp)
            val_labels.append(y_vec)
            val_edge_score_maps_q8[idx] = {nid: float(sc_q8[j]) for j, nid in enumerate(nids)}
            val_edge_score_maps_fp32[idx] = {nid: float(sc_fp[j]) for j, nid in enumerate(nids)}

        all_sc_q8 = np.concatenate(val_scores_q8, axis=0)
        all_sc_fp = np.concatenate(val_scores_fp32, axis=0)
        all_y_val = np.concatenate(val_labels, axis=0)
        auroc_q8 = compute_auroc(all_sc_q8, all_y_val)
        auroc_fp32 = compute_auroc(all_sc_fp, all_y_val)
        ece_q8 = compute_ece(all_sc_q8, all_y_val)

        # Sweep K_surv in k_surv_grid for K=12 -> K_surv under strict Ancestor-Closed Invariant
        pareto_k12: Dict[str, Any] = {}
        for ks in k_surv_grid:
            ks_i = int(ks)
            pruned_al_q8 = np.zeros(len(val_idx), dtype=np.float64)
            pruned_al_fp = np.zeros(len(val_idx), dtype=np.float64)
            draft_only_al = np.zeros(len(val_idx), dtype=np.float64)
            dom_al_pruned: Dict[str, List[float]] = {}
            dom_al_unpruned: Dict[str, List[float]] = {}

            for pos, idx in enumerate(val_idx):
                nd_list = trees_k12[idx]
                surv_q8 = prune_tree_ancestor_closed(nd_list, val_edge_score_maps_q8[idx], ks_i)
                surv_fp = prune_tree_ancestor_closed(nd_list, val_edge_score_maps_fp32[idx], ks_i)
                # Baseline ablation: prune using draft probability alone (no cut-seam hidden probe)
                draft_only_scores = {nd.node_id: nd.edge_prob for nd in nd_list if nd.node_id > 0}
                surv_dr = prune_tree_ancestor_closed(nd_list, draft_only_scores, ks_i)

                ok_q8, _ = verify_ancestor_closed_invariant(nd_list, surv_q8, max_surv=ks_i)
                invariant_checks_total += 1
                if ok_q8:
                    invariant_checks_passed += 1

                al_q8_i, acc_q8_i = verify_tree_greedy_lossless(nd_list, target_greedy[idx], active_ids=surv_q8)
                al_fp_i, _ = verify_tree_greedy_lossless(nd_list, target_greedy[idx], active_ids=surv_fp)
                al_dr_i, _ = verify_tree_greedy_lossless(nd_list, target_greedy[idx], active_ids=surv_dr)

                # Hard 0-TV lossless safety assertion: pruning can NEVER alter or exceed exact greedy path!
                assert al_q8_i <= int(al_k12_all[idx]), "0-TV violation: pruned AL exceeded unpruned AL"
                assert set(acc_q8_i).issubset(tree_k12_accepted_sets[idx]), "0-TV violation: accepted node diverged"

                pruned_al_q8[pos] = float(al_q8_i)
                pruned_al_fp[pos] = float(al_fp_i)
                draft_only_al[pos] = float(al_dr_i)
                dom = domains[idx]
                dom_al_pruned.setdefault(dom, []).append(float(al_q8_i))
                dom_al_unpruned.setdefault(dom, []).append(float(al_k12_all[idx]))

            m_q8 = float(np.mean(pruned_al_q8))
            m_fp = float(np.mean(pruned_al_fp))
            m_dr = float(np.mean(draft_only_al))
            fp_loss_q8_pct = 100.0 * (mean_al_k12 - m_q8) / max(mean_al_k12, 1e-9)
            fp_loss_fp32_pct = 100.0 * (mean_al_k12 - m_fp) / max(mean_al_k12, 1e-9)
            fp_loss_draft_only_pct = 100.0 * (mean_al_k12 - m_dr) / max(mean_al_k12, 1e-9)

            step_cut = model_sm8850_step_ms(
                12,
                cut_layer=cut_l,
                k_surv=ks_i,
                use_astra_tree=True,
                rho=rho_fallback,
                empirical_u_by_k=emp_u,
                draft_head_mib=SM8850_DF2_C2A_W2_HEAD_MIB,
            )
            dt_saved_ms = step_k12_nocut_c2a["total_step_ms"] - step_cut["total_step_ms"]
            dt_over_t_pct = 100.0 * dt_saved_ms / max(step_k12_nocut_c2a["total_step_ms"], 1e-9)
            toks_cut = m_q8 / (step_cut["total_step_ms"] / 1000.0)
            net_speedup_vs_chain = toks_cut / max(toks_chain_c2a, 1e-9)
            net_speedup_vs_k12_nocut = toks_cut / max(toks_k12_nocut_c2a, 1e-9)

            per_dom_fp: Dict[str, float] = {}
            for dom in sorted(dom_al_pruned.keys()):
                u_m = float(np.mean(dom_al_unpruned[dom]))
                p_m = float(np.mean(dom_al_pruned[dom]))
                per_dom_fp[dom] = round(100.0 * (u_m - p_m) / max(u_m, 1e-9), 3)

            pareto_k12[f"12_to_{ks_i}"] = {
                "k_init": 12,
                "k_surv": ks_i,
                "al_pruned_q8": round(m_q8, 4),
                "al_pruned_fp32": round(m_fp, 4),
                "al_pruned_draft_only": round(m_dr, 4),
                "fp_loss_q8_pct": round(fp_loss_q8_pct, 4),
                "fp_loss_fp32_pct": round(fp_loss_fp32_pct, 4),
                "fp_loss_draft_only_pct": round(fp_loss_draft_only_pct, 4),
                "per_domain_fp_loss_q8_pct": per_dom_fp,
                "sm8850_step_ms": step_cut["total_step_ms"],
                "sm8850_moe_saved_mib": round(step_k12_nocut_c2a["moe_mib"] - step_cut["moe_mib"], 3),
                "sm8850_dt_saved_ms": round(dt_saved_ms, 4),
                "sm8850_dt_over_t_pct": round(dt_over_t_pct, 3),
                "sm8850_toks_c2a": round(toks_cut, 3),
                "net_speedup_vs_k8_chain": round(net_speedup_vs_chain, 4),
                "net_speedup_vs_k12_nocut": round(net_speedup_vs_k12_nocut, 4),
                "passes_half_dt_rule": bool(fp_loss_q8_pct <= 0.5 * dt_over_t_pct),
            }

        prim_key = f"12_to_{primary_k_surv}"
        prim_entry = pareto_k12[prim_key]
        fp_thresh = (
            GATE_B_L16_MAX_FP_LOSS_PCT
            if cut_l == 16
            else (GATE_B_L20_MAX_FP_LOSS_PCT if cut_l == 20 else GATE_B_L12_INFO_FP_LOSS_PCT)
        )
        seam_fp_pass = bool(prim_entry["fp_loss_q8_pct"] < fp_thresh)
        seam_vtcm_pass = bool(probe.total_vtcm_bytes <= VTCM_PROBE_MAX_BYTES)
        seam_results[f"L{cut_l}"] = {
            "cut_layer": int(cut_l),
            "remaining_moe_layers": int(N_TRUNK_LAYERS - cut_l),
            "probe_shape": list(probe.w_cut1_fp32.shape),
            "probe_q8_bytes": probe.q8_bytes,
            "probe_scale_bytes": probe.scale_bytes,
            "probe_total_vtcm_bytes": probe.total_vtcm_bytes,
            "probe_total_vtcm_mib": round(probe.total_vtcm_bytes / BYTES_PER_MIB, 5),
            "probe_vtcm_cap_pass": seam_vtcm_pass,
            "probe_q8_sqnr_db": round(probe.sqnr_db, 3),
            "ridge_lambda": probe.ridge_lambda,
            "calib_q8": {
                "alpha": round(probe.alpha, 5),
                "beta": round(probe.beta, 5),
                "gamma": round(probe.gamma, 5),
            },
            "val_edge_auroc_q8": round(auroc_q8, 5),
            "val_edge_auroc_fp32": round(auroc_fp32, 5),
            "val_edge_ece_q8": round(ece_q8, 5),
            "primary_key": prim_key,
            "primary_fp_loss_q8_pct": prim_entry["fp_loss_q8_pct"],
            "fp_loss_gate_max_pct": fp_thresh,
            "fp_loss_gate_pass": seam_fp_pass,
            "pareto_k12": pareto_k12,
        }

    # -------------------------------------------------------------------------
    # Part (c): Combined Rule-1 GO / NO-GO Decision Logic
    # -------------------------------------------------------------------------
    l16_pass = bool(seam_results.get("L16", {}).get("fp_loss_gate_pass", False))
    l20_pass = bool(seam_results.get("L20", {}).get("fp_loss_gate_pass", False))
    gate_b_pass = bool(l16_pass or l20_pass)

    # Pick winning seam in {L16, L20} maximizing net speedup vs K=8 chain
    best_seam_name: Optional[str] = None
    best_seam_speedup = 0.0
    for sname in ("L16", "L20"):
        srec = seam_results.get(sname)
        if not srec or not srec["fp_loss_gate_pass"] or not srec["probe_vtcm_cap_pass"]:
            continue
        p_ent = srec["pareto_k12"][srec["primary_key"]]
        sp = float(p_ent["net_speedup_vs_k8_chain"])
        if sp > best_seam_speedup:
            best_seam_speedup = sp
            best_seam_name = sname

    spec_sec4_net_pass = bool(best_seam_name is not None and best_seam_speedup >= GATE_SPEC4_MIN_NET_SPEEDUP)

    if gate_a_k12_pass and gate_b_pass and best_seam_name is not None:
        verdict = f"GO_K12_1CUT_{best_seam_name}" if spec_sec4_net_pass else f"CONDITIONAL_GO_K12_1CUT_{best_seam_name}_BELOW_110X"
        recommended_action = (
            f"Proceed to Gate 2 DSP implementation: Astra-Tree K=12 + 1-Cut@{best_seam_name} (12->{primary_k_surv})"
            if spec_sec4_net_pass
            else f"Probe & AL gates passed at {best_seam_name}, but net speedup {best_seam_speedup:.3f}x < 1.10x; verify real u(K) before DSP."
        )
    elif gate_a_k8_pass:
        verdict = "GO_K8_ASTRA_TREE_ONLY"
        recommended_action = "K=8 Astra-Tree passed (>= +5% AL); 1-Cut@L16/L20 did not pass — implement K=8 tree without mid-trunk cut."
    else:
        verdict = "NO_GO"
        recommended_action = "Rule-1 ceiling NOT met; DO NOT write Hexagon .S kernels for EG-B3. Record negative result in docs/NO_GO_GRAVEYARD.md."

    receipt: Dict[str, Any] = {
        "schema_version": "harmony.eg_b3.astra_1cut_receipt.v1",
        "spec_reference": "docs/specs/HARMONY_V6_100TPS_DECODE_SPEC.md",
        "trace_source": str(trace_bundle.get("source_tag", "unspecified")),
        "hidden_state_mode": str(trace_bundle.get("hidden_state_mode", "prefix_replay")),
        "n_anchors_total": n_anchors,
        "n_anchors_train": len(train_idx),
        "n_anchors_val": len(val_idx),
        "ancestor_closed_invariant_checks": {
            "passed": invariant_checks_passed,
            "total": invariant_checks_total,
            "all_passed": bool(invariant_checks_passed == invariant_checks_total and invariant_checks_total > 0),
        },
        "vtcm_budget_audit": {
            "astra_partition_cap_bytes": VTCM_ASTRA_CAP_BYTES,
            "probe_subblock_cap_bytes": VTCM_PROBE_MAX_BYTES,
            "all_probes_fit_vtcm": all(v["probe_vtcm_cap_pass"] for v in seam_results.values()),
        },
        "part_a_astra_tree": {
            "al_chain_k8_val": round(mean_al_chain, 4),
            "al_tree_k8_val": round(mean_al_k8, 4),
            "al_tree_k12_val": round(mean_al_k12, 4),
            "lift_k8_pct": round(lift_k8_pct, 4),
            "lift_k12_pct": round(lift_k12_pct, 4),
            "gate_k8_min_lift_pct": GATE_A_K8_MIN_LIFT_PCT,
            "gate_k12_min_lift_pct": GATE_A_K12_MIN_LIFT_PCT,
            "gate_a_k8_pass": gate_a_k8_pass,
            "gate_a_k12_pass": gate_a_k12_pass,
            "gate_a_pass": gate_a_pass,
            "per_domain_val": per_domain_a,
        },
        "part_b_1cut_probes": {
            "primary_k_surv": int(primary_k_surv),
            "gate_b_l16_pass": l16_pass,
            "gate_b_l20_pass": l20_pass,
            "gate_b_pass": gate_b_pass,
            "best_passing_seam": best_seam_name,
            "best_passing_net_speedup_vs_k8_chain": round(best_seam_speedup, 4),
            "seams": seam_results,
        },
        "sm8850_baselines_c2a_w2": {
            "draft_head_mib": SM8850_DF2_C2A_W2_HEAD_MIB,
            "rho_fallback": rho_fallback,
            "empirical_u_by_k": {str(k): round(v, 3) for k, v in sorted(emp_u.items())},
            "k8_chain": {**step_chain_c2a, "toks": round(toks_chain_c2a, 3)},
            "k8_astra_tree": {**step_k8_tree_c2a, "toks": round(toks_k8_tree_c2a, 3)},
            "k12_astra_tree_no_cut": {**step_k12_nocut_c2a, "toks": round(toks_k12_nocut_c2a, 3)},
        },
        "gate_summary": {
            "gate_a_pass": gate_a_pass,
            "gate_b_pass": gate_b_pass,
            "spec_sec4_net_speedup_pass": spec_sec4_net_pass,
            "verdict": verdict,
            "recommended_action": recommended_action,
        },
    }

    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    return receipt


# =============================================================================
# 6. Blackwell G4 Real `V6-B` + `DFlash2` Trace Capture (`fitq` Streaming)
# =============================================================================

def _open_hx_file(fitq_model_dir: Path, device: torch.device):
    dev_str = str(device)
    try:
        from fitq.format.reader import HxFile  # type: ignore[import-not-found]
        return HxFile(str(fitq_model_dir), device=dev_str)
    except ImportError:
        from fitq.format.container import HxFile, resolve_weights_path  # type: ignore[import-not-found]
        return HxFile(str(resolve_weights_path(str(fitq_model_dir))), device=dev_str)


def _attach_block_input_hook(layer: nn.Module, out_list: List[torch.Tensor], hidden_dim: int = HIDDEN_DIM):
    target_mod: Optional[nn.Module] = None
    la = getattr(layer, "linear_attn", None)
    sa = getattr(layer, "self_attn", None)
    if la is not None:
        target_mod = getattr(la, "in_proj_qkv", None) or la
    elif sa is not None:
        target_mod = getattr(sa, "q_proj", None) or sa
    if target_mod is None:
        raise AttributeError("Layer has neither linear_attn nor self_attn for block_input tap capture")

    def _hook(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        x_blk = args[0] if len(args) > 0 else kwargs["hidden_states"]
        t = x_blk.detach().to(device="cpu", dtype=torch.bfloat16)
        if t.shape[-1] != hidden_dim:
            raise ValueError(f"Expected block_input last dim {hidden_dim}, got {tuple(t.shape)}")
        out_list.append(t)

    return target_mod.register_forward_pre_hook(_hook, with_kwargs=True)


def _attach_router_top8_hook(layer: nn.Module, out_list: List[torch.Tensor]):
    mlp = getattr(layer, "mlp", None)
    gate = getattr(mlp, "gate", None) if mlp is not None else None
    if gate is None:
        return None

    def _hook(_mod: nn.Module, _args: Tuple[Any, ...], output: Any) -> None:
        logits = output[0] if isinstance(output, tuple) else output
        topi = torch.topk(logits.detach().float(), k=MOE_TOP_K, dim=-1).indices
        out_list.append(topi.to(device="cpu", dtype=torch.int16))

    return gate.register_forward_hook(_hook)


def capture_v6b_astra_traces(
    fitq_repo_dir: Path,
    model_dir: Path,
    fitq_model_dir: Path,
    drafter_repo: str,
    *,
    n_rows: int = 20,
    seq_len: int = 1024,
    batch_size: int = 2,
    activation: str = "a8",
    tokens_pt: Optional[Path] = None,
    anchors_per_row: int = 60,
    device: str = "cuda:0",
    save_traces: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Stream a real `Harmony V6-B` (`fitq` `HxFile`) checkpoint + `DFlash2` drafter on
    Blackwell G4 to capture:
      - Exact `L12`, `L16`, `L20` QSA-boundary `block_input` hidden states,
      - Exact `[20, 24, 28, 32, 36]` `DFlash2` `block_input` taps,
      - Exact empirical per-layer `u(K)` unique routed experts (`K in {1,4,5,6,8,12,16}`),
      - Exact `DFlash2` `7 x 16` candidate IDs, unary log-probs, and predecessor-conditioned
        `CandidateSelector` Markov transition log-probs (`[N, 7, 16, 16]`),
      - Exact quantized `V6-B` target greedy tokens (`target_greedy[N, 7]`),
      - Compact local `succ_embeddings` table (only referenced token IDs -> tiny `.pt` file!).
    """
    import gate4_dflash2_v5_ceiling as g4  # noqa: E402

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
        raw_doms = obj.get("domains") if isinstance(obj, dict) else None
        row_domains = (
            [classify_domain(raw_doms[i], i) for i in range(ids.shape[0])]
            if raw_doms is not None
            else [classify_domain("", i) for i in range(ids.shape[0])]
        )
    else:
        default_eval_gz = fitq_repo_dir / "fitq" / "text" / "default_eval.jsonl.gz"
        eval_src = [str(default_eval_gz)] if default_eval_gz.is_file() else ["default"]
        eval_sig = inspect.signature(_load_eval_tokens).parameters
        eval_kw: Dict[str, Any] = {"max_rows": int(n_rows), "seq_len": int(seq_len)}
        for opt_k, opt_v in (("score_tokens", "auto"), ("kl_mask", "auto"), ("trust_remote_code", True)):
            if opt_k in eval_sig:
                eval_kw[opt_k] = opt_v
        ids, _vm, _sm, text_info = _load_eval_tokens(eval_src, str(model_dir), **eval_kw)
        ids = ids[:n_rows, :seq_len].long().contiguous()
        raw_meta = (
            text_info.get("row_domains")
            or text_info.get("row_meta")
            or text_info.get("sources")
            or text_info.get("rows")
            or []
        )
        doc_meta = raw_meta if isinstance(raw_meta, (list, tuple)) else []
        row_domains = [classify_domain(doc_meta[i] if i < len(doc_meta) else "", i) for i in range(ids.shape[0])]

    bsz, slen = int(ids.shape[0]), int(ids.shape[1])
    capture_layers = sorted(set(CUT_SEAM_LAYERS) | set(DFLASH2_TAP_LAYERS))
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

    captured_h: Dict[int, torch.Tensor] = {}
    target_greedy_seq = torch.empty((bsz, slen), dtype=torch.long, device="cpu")
    u_sums_by_k: Dict[int, float] = {k: 0.0 for k in (1, 4, 5, 6, 8, 12, 16)}
    u_counts_by_k: Dict[int, int] = {k: 0 for k in (1, 4, 5, 6, 8, 12, 16)}

    try:
        with torch.no_grad():
            h_cpu = torch.empty((bsz, slen, arch.W), dtype=dt, device="cpu")
            for i0 in range(0, bsz, batch_size):
                i1 = min(bsz, i0 + batch_size)
                h_cpu[i0:i1] = arch.embed(ids[i0:i1]).to("cpu")

            for l_idx in range(arch.n_layers):
                layer = arch.build_layer(l_idx)
                _apply_hx_layer(arch, layer, l_idx, hx, lin_names, activation=activation)

                h_chunks: List[torch.Tensor] = []
                r_chunks: List[torch.Tensor] = []
                h_handle = _attach_block_input_hook(layer, h_chunks, HIDDEN_DIM) if l_idx in capture_layers else None
                r_handle = _attach_router_top8_hook(layer, r_chunks)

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
                    if h_handle is not None:
                        h_handle.remove()
                    if r_handle is not None:
                        r_handle.remove()

                if l_idx in capture_layers:
                    captured_h[l_idx] = torch.cat(h_chunks, dim=0)
                if r_chunks:
                    top8_all = torch.cat(r_chunks, dim=0).reshape(bsz, slen, MOE_TOP_K).numpy()
                    # Measure empirical unique expert union across contiguous K-token windows
                    for k_win in u_sums_by_k.keys():
                        step = max(k_win, 16)
                        for b_i in range(bsz):
                            for s0 in range(0, slen - k_win + 1, step):
                                uniq = int(np.unique(top8_all[b_i, s0 : s0 + k_win]).size)
                                u_sums_by_k[k_win] += float(uniq)
                                u_counts_by_k[k_win] += 1

                del layer
                if dev.type == "cuda" and (l_idx % 8 == 7 or l_idx in capture_layers):
                    torch.cuda.empty_cache()

            head_w = arch.head_weight().to(device=dev, dtype=dt)
            if (-1, "lm_head") in lin_names:
                head_w = hx.weight(lin_names[(-1, "lm_head")]).to(device=dev, dtype=dt)
            for r_idx in range(bsz):
                fin_r = arch.final(h_cpu[r_idx : r_idx + 1].to(dev)).squeeze(0)
                for c0 in range(0, slen, 128):
                    c1 = min(slen, c0 + 128)
                    lgs = F.linear(fin_r[c0:c1], head_w).float()
                    target_greedy_seq[r_idx, c0:c1] = torch.argmax(lgs, dim=-1).cpu()
    finally:
        hx.close()
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    empirical_u_by_k = {
        k: (u_sums_by_k[k] / max(u_counts_by_k[k], 1)) for k in sorted(u_sums_by_k.keys())
    }

    # Assemble DFlash2 taps & run DFlash2 over stratified anchors
    taps_cat = torch.cat([captured_h[lid] for lid in DFLASH2_TAP_LAYERS], dim=-1)  # [B, S, 5*2048]
    cfg_p, st_p = g4.resolve_drafter_files(drafter_repo)
    df_cfg = g4.DFlash2Config.from_json_dict(json.loads(cfg_p.read_text(encoding="utf-8")))
    from safetensors.torch import load_file as st_load_file  # type: ignore[import-not-found]

    df_net = g4.DFlash2DraftNet(df_cfg).to(device=dev, dtype=dt)
    df_net.load_hf_state_dict(st_load_file(str(st_p), device="cpu"))
    df_net.eval()

    emb_w, lm_head_w = g4.load_target_embed_and_lm_head(
        model_dir, fitq_model_dir=fitq_model_dir, fitq_repo_dir=fitq_repo_dir
    )
    emb_w = emb_w.to(device=dev, dtype=dt)
    lm_head_w = lm_head_w.to(device=dev, dtype=dt)

    # Extract CandidateSelector codebooks on CPU for compact local indexing
    sel_pred_cb = df_net.candidate_selector.predecessor_codebook.detach().float().cpu()
    sel_succ_cb = df_net.candidate_selector.successor_codebook.detach().float().cpu()

    anchor_ids_list: List[int] = []
    target_greedy_list: List[np.ndarray] = []
    cand_ids_list: List[np.ndarray] = []
    cand_lp_list: List[np.ndarray] = []
    trans_lp_list: List[np.ndarray] = []
    cut_h_lists: Dict[int, List[np.ndarray]] = {lid: [] for lid in CUT_SEAM_LAYERS}
    dom_list: List[str] = []
    used_tokens: set[int] = set()

    max_pos = slen - DFLASH2_SLOTS - 2
    stride = max(1, (max_pos - 16) // max(1, anchors_per_row))
    anchor_positions = list(range(16, max_pos, stride))[:anchors_per_row]

    with torch.no_grad():
        for b_i in range(bsz):
            seq_taps = taps_cat[b_i].to(dev)  # [S, 5*2048]
            ctx_kvs = df_net.precompute_ctx_kv(seq_taps)
            for pos in anchor_positions:
                anchor_tok = int(ids[b_i, pos].item())
                tgt_7 = target_greedy_seq[b_i, pos : pos + DFLASH2_SLOTS].numpy().astype(np.int64)
                # Build DFlash2 block input: [anchor_tok, MASK, ..., MASK] (shape [8])
                blk_ids = torch.full((DFLASH2_SLOTS + 1,), df_cfg.mask_token_id, dtype=torch.long, device=dev)
                blk_ids[0] = anchor_tok
                blk_emb = F.embedding(blk_ids, emb_w)  # [8, 2048]
                draft_h = df_net.forward_block_from_kv(
                    ctx_kvs, anchor_pos=pos, blk_embs=blk_emb, ndraft=DFLASH2_SLOTS
                )  # [7, 2048]
                logits_7 = F.linear(draft_h, lm_head_w).float()  # [7, V]
                top_v, top_i = torch.topk(logits_7, k=DFLASH2_TOP_K, dim=-1, sorted=True)
                unary_lp = F.log_softmax(top_v, dim=-1)  # [7, 16]

                # Predecessor-conditioned CandidateSelector transition log-probs [7, 16, 16]
                hp = df_net.candidate_selector.hidden_projection(draft_h).float().cpu()  # [7, 256]
                top_i_cpu = top_i.cpu()
                unary_lp_cpu = unary_lp.cpu()
                trans_7 = np.zeros((DFLASH2_SLOTS, DFLASH2_TOP_K, DFLASH2_TOP_K), dtype=np.float32)
                for s_idx in range(DFLASH2_SLOTS):
                    cands = top_i_cpu[s_idx]  # [16]
                    succ_e = sel_succ_cb[cands]  # [16, 256]
                    if s_idx == 0:
                        pred_e = sel_pred_cb[anchor_tok]  # [256]
                        bonus = succ_e @ (pred_e * hp[0])  # [16]
                        comb = F.log_softmax(unary_lp_cpu[0] + bonus, dim=-1).numpy()
                        trans_7[0, :, :] = comb[None, :]
                    else:
                        prev_cands = top_i_cpu[s_idx - 1]  # [16]
                        pred_mat = sel_pred_cb[prev_cands] * hp[s_idx].unsqueeze(0)  # [16, 256]
                        bonus_mat = pred_mat @ succ_e.T  # [16, 16]
                        comb_mat = F.log_softmax(unary_lp_cpu[s_idx].unsqueeze(0) + bonus_mat, dim=-1).numpy()
                        trans_7[s_idx] = comb_mat

                anchor_ids_list.append(anchor_tok)
                target_greedy_list.append(tgt_7)
                cand_ids_list.append(top_i_cpu.numpy().astype(np.int64))
                cand_lp_list.append(unary_lp_cpu.numpy().astype(np.float32))
                trans_lp_list.append(trans_7)
                dom_list.append(row_domains[b_i])
                used_tokens.add(anchor_tok)
                used_tokens.update(int(x) for x in tgt_7.tolist())
                used_tokens.update(int(x) for x in top_i_cpu.reshape(-1).tolist())
                for lid in CUT_SEAM_LAYERS:
                    cut_h_lists[lid].append(
                        captured_h[lid][b_i, pos : pos + DFLASH2_SLOTS + 1].float().numpy().astype(np.float16)
                    )

    sorted_toks = sorted(used_tokens)
    tok_to_local = {tok: idx for idx, tok in enumerate(sorted_toks)}
    succ_local = sel_succ_cb[torch.tensor(sorted_toks, dtype=torch.long)].to(torch.float16)

    bundle: Dict[str, Any] = {
        "source_tag": f"fitq_v6b+{drafter_repo}",
        "hidden_state_mode": "prefix_replay",
        "anchor_ids": torch.tensor(anchor_ids_list, dtype=torch.int64),
        "target_greedy": torch.tensor(np.stack(target_greedy_list, axis=0), dtype=torch.int64),
        "cand_ids": torch.tensor(np.stack(cand_ids_list, axis=0), dtype=torch.int64),
        "cand_log_probs": torch.tensor(np.stack(cand_lp_list, axis=0), dtype=torch.float32),
        "trans_log_probs": torch.tensor(np.stack(trans_lp_list, axis=0), dtype=torch.float32),
        "cut_hidden": {lid: torch.tensor(np.stack(cut_h_lists[lid], axis=0)) for lid in CUT_SEAM_LAYERS},
        "succ_embeddings": succ_local,
        "token_to_succ_idx": tok_to_local,
        "domains": dom_list,
        "empirical_u_by_k": empirical_u_by_k,
        "capture_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    if save_traces is not None:
        save_traces.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bundle, str(save_traces))
    return bundle


# =============================================================================
# 7. Deterministic Synthetic Fixture Generator (Unit Tests & --self-test Only)
# =============================================================================

def make_synthetic_astra_trace_bundle(
    *,
    n_anchors: int = 120,
    hidden_dim: int = 256,
    selector_rank: int = 64,
    vocab_size: int = 512,
    signal_strength_by_layer: Optional[Mapping[int, float]] = None,
    chain_top1_acc: float = 0.52,
    tree_fork_bonus: float = 0.32,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Generate a deterministic synthetic trace bundle strictly for unit testing
    edge cases, ancestor-closed invariants, Q8_G64 probe quantization, and
    GO/NO-GO gate plumbing (NEVER used as performance justification!).
    """
    rng = np.random.default_rng(seed)
    sig_map = dict(signal_strength_by_layer or {12: 0.45, 16: 0.85, 20: 0.95})
    succ_cb = rng.normal(0.0, 1.0, size=(vocab_size, selector_rank)).astype(np.float32)
    succ_cb /= np.maximum(np.linalg.norm(succ_cb, axis=-1, keepdims=True), 1e-6)

    # True linear map per cut seam: E -> H (embedded into hidden_dim with controllable SNR)
    proj_by_l: Dict[int, np.ndarray] = {}
    for lid in sorted(sig_map.keys()):
        q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(hidden_dim, selector_rank)))
        proj_by_l[lid] = q.astype(np.float32)

    anchor_ids = rng.integers(0, vocab_size, size=(n_anchors,), dtype=np.int64)
    target_greedy = np.zeros((n_anchors, DFLASH2_SLOTS), dtype=np.int64)
    cand_ids = np.zeros((n_anchors, DFLASH2_SLOTS, DFLASH2_TOP_K), dtype=np.int64)
    cand_lp = np.zeros((n_anchors, DFLASH2_SLOTS, DFLASH2_TOP_K), dtype=np.float32)
    cut_hidden: Dict[int, np.ndarray] = {
        lid: np.zeros((n_anchors, DFLASH2_SLOTS + 1, hidden_dim), dtype=np.float32) for lid in sig_map
    }
    domains = [DOMAINS[i % len(DOMAINS)] for i in range(n_anchors)]

    # Calibrated synthetic candidate distribution matching (chain_top1_acc, tree_fork_bonus)
    p0 = float(max(0.05, min(0.97, chain_top1_acc)))
    p_fork = float(max(0.0, min(0.95 - p0, tree_fork_bonus)))
    p_tail = max(1e-4, 1.0 - p0 - p_fork)
    base_probs = np.empty(DFLASH2_TOP_K, dtype=np.float64)
    base_probs[0] = p0
    base_probs[1] = 0.58 * p_fork
    base_probs[2] = 0.42 * p_fork
    tail_weights = np.geomspace(1.0, 0.15, DFLASH2_TOP_K - 3)
    base_probs[3:] = p_tail * (tail_weights / np.sum(tail_weights))
    base_probs /= np.sum(base_probs)
    base_logits = np.log(np.maximum(base_probs, 1e-9))

    for i in range(n_anchors):
        for s in range(DFLASH2_SLOTS):
            cands = rng.choice(vocab_size, size=DFLASH2_TOP_K, replace=False)
            cand_ids[i, s] = cands
            # Perturb calibrated logits slightly per slot and sample truth from true distribution
            slot_logits = base_logits + rng.normal(0.0, 0.15, size=DFLASH2_TOP_K)
            m = float(np.max(slot_logits))
            lp = slot_logits - (m + math.log(float(np.sum(np.exp(slot_logits - m)))))
            probs = np.exp(lp)
            probs /= np.sum(probs)
            true_rank = int(rng.choice(DFLASH2_TOP_K, p=probs))
            cand_lp[i, s] = lp.astype(np.float32)
            tgt = int(cands[true_rank])
            target_greedy[i, s] = tgt

            for lid, snr in sig_map.items():
                sig = succ_cb[tgt] @ proj_by_l[lid].T
                noise = rng.normal(0.0, 1.0, size=(hidden_dim,)).astype(np.float32)
                noise /= max(float(np.linalg.norm(noise)), 1e-6)
                cut_hidden[lid][i, s] = snr * sig + math.sqrt(max(0.0, 1.0 - snr * snr)) * noise
        for lid in sig_map:
            cut_hidden[lid][i, DFLASH2_SLOTS] = rng.normal(0.0, 0.1, size=(hidden_dim,)).astype(np.float32)

    return {
        "source_tag": "synthetic_self_test",
        "hidden_state_mode": "synthetic_prefix_replay",
        "anchor_ids": anchor_ids,
        "target_greedy": target_greedy,
        "cand_ids": cand_ids,
        "cand_log_probs": cand_lp,
        "cut_hidden": cut_hidden,
        "succ_embeddings": succ_cb,
        "domains": domains,
    }


def run_self_test() -> int:
    """Fast built-in synthetic self-test verifying invariants, Q8_G64 probe, and GO/NO-GO gates."""
    bundle_go = make_synthetic_astra_trace_bundle(n_anchors=100, hidden_dim=256, selector_rank=64, seed=7)
    r1 = evaluate_astra_1cut_traces(bundle_go, primary_k_surv=5)
    r2 = evaluate_astra_1cut_traces(bundle_go, primary_k_surv=5)
    assert r1["receipt_sha256"] == r2["receipt_sha256"], "receipt must be bit-deterministic"
    assert r1["ancestor_closed_invariant_checks"]["all_passed"], "ancestor-closed checks failed"
    assert r1["part_a_astra_tree"]["gate_a_k12_pass"], f"expected synthetic K=12 GO: {r1['part_a_astra_tree']}"
    assert r1["part_b_1cut_probes"]["gate_b_l20_pass"], f"expected synthetic L20 GO: {r1['part_b_1cut_probes']}"

    bundle_nogo = make_synthetic_astra_trace_bundle(
        n_anchors=80,
        hidden_dim=128,
        selector_rank=64,
        signal_strength_by_layer={12: 0.0, 16: 0.0, 20: 0.0},
        chain_top1_acc=0.95,
        tree_fork_bonus=0.01,
        seed=13,
    )
    rn = evaluate_astra_1cut_traces(bundle_nogo, primary_k_surv=5)
    assert rn["gate_summary"]["verdict"] == "NO_GO", f"expected NO_GO, got {rn['gate_summary']}"
    print(
        f"[self-test PASS] GO verdict={r1['gate_summary']['verdict']} "
        f"(lift12={r1['part_a_astra_tree']['lift_k12_pct']:+.2f}%, "
        f"L16_FP={r1['part_b_1cut_probes']['seams']['L16']['primary_fp_loss_q8_pct']:.2f}%, "
        f"L20_FP={r1['part_b_1cut_probes']['seams']['L20']['primary_fp_loss_q8_pct']:.2f}%) | "
        f"NO_GO verdict={rn['gate_summary']['verdict']} | sha={r1['receipt_sha256'][:16]}"
    )
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="EG-B3 Rule-1 Ceiling Gate: VTCM Astra-Tree + 1-Cut Mid-Trunk Pruning (L12/L16/L20)."
    )
    ap.add_argument(
        "--mode",
        choices=("capture-and-gate", "evaluate-traces"),
        default="evaluate-traces",
        help="Execution mode (use --self-test for local synthetic verification).",
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in synthetic invariant & gate self-test.")
    ap.add_argument("--traces", type=Path, default=None, help="Input .pt trace bundle for --mode evaluate-traces.")
    ap.add_argument("--save-traces", type=Path, default=None, help="Save captured .pt trace bundle in capture-and-gate.")
    ap.add_argument("--fitq-repo", type=Path, default=None, help="Path to fitq repo checkout (capture-and-gate).")
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to base Qwen4-35B-A3B HF dir.")
    ap.add_argument("--fitq-model-dir", type=Path, default=None, help="Path to V6-B fitq HxFile model dir.")
    ap.add_argument("--drafter-repo", type=str, default="OceanZ/Qwen4-35B-A3B-DFlash2", help="HF repo or local DFlash2 dir.")
    ap.add_argument("--tokens-pt", type=Path, default=None, help="Optional held-out EN/AR/Code/Math token .pt file.")
    ap.add_argument("--rows", type=int, default=20, help="Number of prompt sequences to capture.")
    ap.add_argument("--seq-len", type=int, default=1024, help="Tokens per prompt sequence.")
    ap.add_argument("--batch-size", type=int, default=2, help="Microbatch size during trunk streaming.")
    ap.add_argument("--anchors-per-row", type=int, default=60, help="Decode anchors sampled per prompt row.")
    ap.add_argument("--activation", type=str, default="a8", help="fitq activation mode (default: a8).")
    ap.add_argument("--device", type=str, default="cuda:0", help="Compute device for capture-and-gate.")
    ap.add_argument("--train-frac", type=float, default=0.60, help="Stratified train split fraction for probe fitting.")
    ap.add_argument("--primary-k-surv", type=int, default=5, help="Primary surviving tree size after 1-Cut (default: 5).")
    ap.add_argument("--max-branch", type=int, default=8, help="Max branching factor per node during tree expansion.")
    ap.add_argument("--rho-fallback", type=float, default=0.50, help="Fallback MoE routing overlap if u(K) absent.")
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
        bundle = capture_v6b_astra_traces(
            args.fitq_repo,
            args.model_dir,
            args.fitq_model_dir,
            args.drafter_repo,
            n_rows=args.rows,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            activation=args.activation,
            tokens_pt=args.tokens_pt,
            anchors_per_row=args.anchors_per_row,
            device=args.device,
            save_traces=args.save_traces,
        )
    else:
        if args.traces is None or not args.traces.is_file():
            raise SystemExit("--traces <path.pt> is required for --mode evaluate-traces")
        bundle = torch.load(str(args.traces), map_location="cpu", weights_only=False)

    receipt = evaluate_astra_1cut_traces(
        bundle,
        train_frac=args.train_frac,
        primary_k_surv=args.primary_k_surv,
        max_branch=args.max_branch,
        rho_fallback=args.rho_fallback,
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
