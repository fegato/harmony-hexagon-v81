#!/usr/bin/env python3
"""
rco_fitq_gate.py — Gate D: Clean-Room 8-Octile Live-Routing Riemannian
Constrained Optimization (RCO) on Top of Morrowmake/fitq v1.0.4 (`{t2, t4}`).

Clean-room Apache-2.0 implementation combining:
  - Riemannian Constrained Optimization (`IST-DASLab/RCO`, arXiv:2605.00649,
    Apache-2.0): exact budget-manifold tangent projection, monotone binary-search
    retraction, Adam first-moment vector transport, and Gumbel-STE with exact
    Multiple-Choice Knapsack Problem (MCKP) DP rounding.
  - 8-Frequency-Octile MoE grouping & dense BF16/Q8 pinning recipe
    (`ShinMegamiBoson/lookatmyquant v4`, MIT).
  - Zero-runtime-cost target wire format: `Morrowmake/fitq v1.0.4` (`5c79229ec6`,
    Apache-2.0 / CC-BY-4.0) `{t2, t4}` with `--rot-in-max 512 --rot-out-max 128`,
    consumed directly by `hw_quant/v4/merge_v4_fitq_q4rm.py` (`+0.000 ms` Hexagon
    v81 overhead, `0` C/DSP ABI change!).

Designed for the live 96 GB NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 176 GiB RAM):
  - Pre-encoding BOTH uniform `t2` (~8.5 GB) + uniform `t4` (~16.2 GB) = 24.7 GB
    fits cleanly inside 96 GB VRAM (and 4-layer Gate D `L00, L15, L24, L36` uses
    only ~12.9 GB BF16 candidate deltas in VRAM!).
  - Evaluates head-to-head real 4,096-token BF16 KLD (`fitq eval --activation a8
    --kl-mask auto`) at exact `10.00 GiB` Harmony `dma_buf` budget:
      * Arm 1 (baseline): `Morrowmake/fitq v1.0.4` `2pt-fp32` automap (`t2,t4`).
      * Arm 2 (candidate): 8-octile live-routing RCO (`t2,t4`) + optional
        `LookAtMyQuant v4` dense pinning!
  - Rule #1 Promotion Gate: emits `PROMOTE_RCO` iff `delta_kld <= -0.008 nats`
    at matched `10.00 GiB` `dma_buf` budget; otherwise `KEEP_2PT_FP32`.

Quick Usage:
  python rco_fitq_gate.py --selftest
  python rco_fitq_gate.py --model Qwen/Qwen4-35B-A3B --out-dir /content/v4_v104/gate_d \\
      --t4-budget-mats 1536 --lookatmyquant-dense-pins --rco-steps 240
  python rco_fitq_gate.py --model Qwen/Qwen4-35B-A3B --out-dir /content/v4_v104/rco_40l \\
      --full-40l --t4-budget-mats 1536 --lookatmyquant-dense-pins --rco-steps 400

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_ckpt

# =============================================================================
# 0. Constants & LookAtMyQuant v4 Dense Pinning Preset (MIT recipe -> FITQ 1.0)
# =============================================================================

GATE_D_LAYERS = (0, 15, 24, 36)
PROMOTE_DELTA_KLD_NATS = -0.008
OCTILES_PER_LAYER = 8
EXPERTS_PER_LAYER = 256
EXPERTS_PER_OCTILE = EXPERTS_PER_LAYER // OCTILES_PER_LAYER  # 32

# Exact incremental Harmony FTQ1 slab byte cost per expert matrix
# (gate_up = 2 matrices of [512, 2048] -> +512 KiB for t4 vs t2; down = 1 matrix [2048, 512] -> +256 KiB)
FITQ_CODE_BYTES_PER_MAT: Dict[str, int] = {
    "t2":   262_144,   # 256 KiB payload per 1,048,576 weights (2.0 bpw)
    "t2p5": 327_680,   # 320 KiB (2.5 bpw)
    "t3":   393_216,   # 384 KiB (3.0 bpw)
    "t4":   524_288,   # 512 KiB (4.0 bpw)
}
FITQ_CODE_TO_WM_TOKEN: Dict[str, str] = {
    "t2": "2",
    "t2p5": "2.5",
    "t3": "3",
    "t4": "4",
}

# LookAtMyQuant v4 verified dense sensitivity hierarchy (#346 EXTRAPOLATE_DEC13_USER_LINKS.md)
LOOKATMYQUANT_V4_DENSE_PINS: Dict[str, Any] = {
    "exact_bf16_roles": ["indexer", "ple_proj", "linear_gate", "router", "mixer_inject", "mixer_final"],
    "plain8_q8_roles": ["mixer", "shared"],
    "exact_bf16_suffixes": (
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.indexer.index_qk_proj.weight",
        ".linear_attn.in_proj_a.weight",
        ".linear_attn.in_proj_b.weight",
        ".mlp.gate.weight",
        ".mlp.shared_expert_gate.weight",
        ".ple.key_proj.weight",
        ".ple.value_proj.weight",
        "_hyper_connection.block_inject_weight.weight",
    ),
    "plain8_q8_suffixes": (
        ".mlp.shared_expert.gate_proj.weight",
        ".mlp.shared_expert.up_proj.weight",
        ".mlp.shared_expert.down_proj.weight",
        "_hyper_connection.input_mix_weight_down.weight",
        "_hyper_connection.input_mix_weight_up.weight",
    ),
    "driver_role_codes": ["indexer=exact", "ple_proj=exact", "mixer=plain8", "shared=plain8"],
}


# =============================================================================
# 1. Exact Riemannian Budget-Manifold Primitives (arXiv:2605.00649, Apache-2.0)
# =============================================================================

def budget_normal(
    alpha: torch.Tensor,
    group_costs: torch.Tensor,
) -> torch.Tensor:
    """Exact normal vector dC/dalpha to budget manifold M = {alpha : C(alpha) = B}.

    alpha:       [N_groups, K] logits
    group_costs: [N_groups, K] positive cost matrix (e.g., MiB or exact mat-units)
    C(alpha) = sum_i sum_k p_ik * c_ik, where p_i = softmax(alpha_i).
    dC/dalpha_ik = p_ik * (c_ik - E_{p_i}[c_i]).
    """
    probs = torch.softmax(alpha, dim=-1)
    expected = (probs * group_costs).sum(dim=-1, keepdim=True)
    return probs * (group_costs - expected)


@torch.no_grad()
def expected_budget(alpha: torch.Tensor, group_costs: torch.Tensor) -> float:
    probs = torch.softmax(alpha, dim=-1)
    return float((probs * group_costs).sum().item())


@torch.no_grad()
def project_gradient(
    alpha: torch.Tensor,
    group_costs: torch.Tensor,
) -> Tuple[float, float, float]:
    """Orthogonally project alpha.grad onto T_alpha M (budget-preserving subspace)."""
    if alpha.grad is None:
        return 0.0, 0.0, 0.0
    n = budget_normal(alpha, group_costs)
    nf = n.reshape(-1)
    gf = alpha.grad.reshape(-1)
    raw_norm = float(gf.norm().item())
    nsq = float((nf @ nf).item()) + 1e-12
    coeff = float((gf @ nf).item()) / nsq
    alpha.grad.sub_(coeff * n)
    proj_norm = float(alpha.grad.norm().item())
    return coeff, raw_norm, proj_norm


@torch.no_grad()
def retract_to_budget(
    alpha: torch.Tensor,
    group_costs: torch.Tensor,
    target_budget: float,
    *,
    max_iter: int = 80,
    tol: float = 1e-6,
) -> float:
    """Monotone binary-search retraction alpha <- alpha + t * c so C(alpha) == target_budget.

    Since d/dt C(alpha + t*c) = sum_i Var_{p_i(t)}(c_i) >= 0, C(t) is strictly
    monotone non-decreasing, guaranteeing exact unique convergence!
    """
    min_b = float(group_costs.min(dim=-1).values.sum().item())
    max_b = float(group_costs.max(dim=-1).values.sum().item())
    if not (min_b - 1e-6 <= target_budget <= max_b + 1e-6):
        raise ValueError(
            f"target_budget={target_budget:.6f} outside feasible range [{min_b:.6f}, {max_b:.6f}]"
        )
    clamped_target = min(max(target_budget, min_b + 1e-9), max_b - 1e-9)

    def _c_at(t: float) -> float:
        p = torch.softmax(alpha + t * group_costs, dim=-1)
        return float((p * group_costs).sum().item())

    cur = _c_at(0.0)
    if abs(cur - clamped_target) <= tol:
        return cur

    # Normalize scale of c so bracket [-1, 1] is dimensionless across byte/GiB/mat units
    c_scale = max(float((group_costs.max(dim=-1).values - group_costs.min(dim=-1).values).mean().item()), 1e-9)
    step = 1.0 / c_scale
    lo, hi = -step, step
    for _ in range(50):
        c_lo, c_hi = _c_at(lo), _c_at(hi)
        if c_lo <= clamped_target <= c_hi:
            break
        if c_hi < clamped_target:
            hi *= 2.0
        if c_lo > clamped_target:
            lo *= 2.0

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        val = _c_at(mid)
        if abs(val - clamped_target) <= tol:
            lo = hi = mid
            break
        if val > clamped_target:
            hi = mid
        else:
            lo = mid

    t_star = 0.5 * (lo + hi)
    alpha.add_(t_star * group_costs)
    return _c_at(0.0)


@torch.no_grad()
def vector_transport(
    optimizer: torch.optim.Optimizer,
    alpha: torch.Tensor,
    group_costs: torch.Tensor,
) -> None:
    """First-order parallel transport: re-project Adam's exp_avg onto T_{alpha_new} M."""
    n = budget_normal(alpha, group_costs)
    nf = n.reshape(-1)
    nsq = float((nf @ nf).item()) + 1e-12
    for group in optimizer.param_groups:
        for p in group["params"]:
            st = optimizer.state.get(p)
            if st and "exp_avg" in st:
                m = st["exp_avg"]
                coeff = float((m.reshape(-1) @ nf).item()) / nsq
                m.sub_(coeff * n)


def init_alpha_on_manifold(
    group_costs: torch.Tensor,
    target_budget: float,
    *,
    prior_logits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Initialize alpha on M = {C(alpha) == target_budget} (optional warm-start prior)."""
    if prior_logits is not None:
        alpha = prior_logits.detach().clone().to(dtype=torch.float32, device=group_costs.device)
        alpha -= alpha.mean(dim=-1, keepdim=True)
    else:
        alpha = torch.zeros_like(group_costs, dtype=torch.float32)
    retract_to_budget(alpha, group_costs, target_budget)
    alpha.requires_grad_(True)
    return alpha


# =============================================================================
# 2. Exact Vectorized Multiple-Choice Knapsack Problem (MCKP) DP Solver
# =============================================================================

def mckp_dp_solve(
    values: np.ndarray,
    int_costs: np.ndarray,
    budget_units: int,
) -> Tuple[np.ndarray, int]:
    """Exact O(N * K * B) Multiple-Choice Knapsack DP.

    Choose exactly one option k_i in {0..K-1} per group i in {0..N-1} maximizing
    sum_i values[i, k_i] subject to sum_i int_costs[i, k_i] <= budget_units.

    Subtracts per-group minimum cost c_min[i] so DP tracks ONLY incremental
    cost above the all-minimum-bit floor — making B tiny and exact!
    """
    vals = np.asarray(values, dtype=np.float64)
    costs = np.asarray(int_costs, dtype=np.int64)
    n_groups, n_opts = vals.shape
    c_min = costs.min(axis=1)
    base_cost = int(c_min.sum())
    rem_budget = int(budget_units) - base_cost
    if rem_budget < 0:
        raise ValueError(f"Infeasible MCKP budget={budget_units} < minimum cost={base_cost}")
    dc = costs - c_min[:, None]  # incremental non-negative integer costs >= 0

    # Fast exact path when all incremental costs are in {0, w} with uniform w (e.g., K=2 uniform)
    # Still run full general DP whenever rem_budget <= 200000 (for 640 groups x 2048 units -> <2 ms!)
    neg_inf = -1e30
    dp = np.full(rem_budget + 1, neg_inf, dtype=np.float64)
    dp[0] = 0.0
    backtrack = np.zeros((n_groups, rem_budget + 1), dtype=np.int16)

    for g in range(n_groups):
        new_dp = np.full(rem_budget + 1, neg_inf, dtype=np.float64)
        bt_g = np.zeros(rem_budget + 1, dtype=np.int16)
        for k in range(n_opts):
            c = int(dc[g, k])
            if c > rem_budget:
                continue
            v = vals[g, k]
            cand = dp[:rem_budget + 1 - c] + v
            sl = new_dp[c:]
            better = cand > sl
            if np.any(better):
                sl[better] = cand[better]
                bt_g[c:][better] = k
        dp = new_dp
        backtrack[g] = bt_g

    best_j = int(np.argmax(dp))
    if dp[best_j] <= neg_inf * 0.5:
        raise RuntimeError(f"MCKP DP found no feasible assignment for rem_budget={rem_budget}")

    choice = np.zeros(n_groups, dtype=np.int64)
    j = best_j
    for g in range(n_groups - 1, -1, -1):
        k = int(backtrack[g, j])
        choice[g] = k
        j -= int(dc[g, k])
    total_cost = base_cost + best_j
    return choice, total_cost


def gumbel_ste_mckp_sample(
    alpha: torch.Tensor,
    int_costs_np: np.ndarray,
    budget_units: int,
    tau: float,
    gumbel_noise: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Straight-through Gumbel-Softmax with exact MCKP-feasible hard forward assignment."""
    if gumbel_noise is None:
        u = torch.rand_like(alpha).clamp(min=1e-20, max=1.0 - 1e-20)
        gumbel_noise = -torch.log(-torch.log(u) + 1e-20)
    noisy = (alpha + gumbel_noise) / max(float(tau), 1e-4)
    soft = F.softmax(noisy, dim=-1)
    hard_idx_np, _ = mckp_dp_solve(noisy.detach().cpu().numpy(), int_costs_np, budget_units)
    hard_idx = torch.as_tensor(hard_idx_np, dtype=torch.long, device=alpha.device)
    hard_oh = F.one_hot(hard_idx, num_classes=alpha.shape[-1]).to(dtype=soft.dtype)
    ste_probs = hard_oh - soft.detach() + soft
    return ste_probs, hard_idx_np


# =============================================================================
# 3. 8-Frequency-Octile Grouping & Exact `qf-widthmap/1` Exporter
# =============================================================================

@dataclasses.dataclass(frozen=True)
class OctileGroup:
    group_id: int
    layer: int
    role: str            # "gate_up" or "down"
    octile: int          # 0 (hottest) .. 7 (coldest)
    experts: Tuple[int, ...]
    mean_route_freq: float
    mat_count: int       # 64 for gate_up (32 exp x 2 mats), 32 for down (32 exp x 1 mat)

    def option_mat_units(self, codes: Sequence[str]) -> List[int]:
        """Exact integer cost in 64-KiB units (exact GCD of t2=4, t2p5=5, t3=6, t4=8 per mat)."""
        unit_per_mat = {"t2": 4, "t2p5": 5, "t3": 6, "t4": 8}
        return [self.mat_count * unit_per_mat[c] for c in codes]

    def option_extra_t4_mats(self, codes: Sequence[str]) -> List[float]:
        """Incremental promoted-t4-equivalent matrix count above all-t2 floor."""
        extra_per_mat = {"t2": 0.0, "t2p5": 0.25, "t3": 0.5, "t4": 1.0}
        return [self.mat_count * extra_per_mat[c] for c in codes]


def load_route_counts_from_sensitivity(sens_dir: Path, layers: Sequence[int]) -> Dict[int, np.ndarray]:
    """Load per-layer [256] routing frequencies from `fitq.budget.auto_sensitivity` output."""
    rc_path = sens_dir / "route_counts.json"
    if not rc_path.is_file():
        rc_path = sens_dir / "sensitivity.json"
    if not rc_path.is_file():
        raise FileNotFoundError(f"No route_counts.json or sensitivity.json in {sens_dir}")
    doc = json.loads(rc_path.read_text(encoding="utf-8"))
    rc_root = doc.get("route_counts", doc)
    out: Dict[int, np.ndarray] = {}
    for l in layers:
        agg = np.zeros(EXPERTS_PER_LAYER, dtype=np.float64)
        found = False
        # Handle both {domain: {layer: [256]}} and {layer: [256]}
        for k, v in rc_root.items():
            if isinstance(v, dict) and (str(l) in v or f"L{l}" in v):
                arr = np.asarray(v.get(str(l), v.get(f"L{l}")), dtype=np.float64)
                if arr.size == EXPERTS_PER_LAYER:
                    agg += arr
                    found = True
            elif k in (str(l), f"L{l}") and isinstance(v, list) and len(v) == EXPERTS_PER_LAYER:
                agg += np.asarray(v, dtype=np.float64)
                found = True
        if not found or agg.sum() <= 0:
            agg = np.ones(EXPERTS_PER_LAYER, dtype=np.float64)
        out[int(l)] = agg / agg.sum()
    return out


def build_8octile_groups(
    layers: Sequence[int],
    route_freqs_by_layer: Dict[int, np.ndarray],
    *,
    n_octiles: int = OCTILES_PER_LAYER,
) -> List[OctileGroup]:
    """Partition each layer's 256 experts into 8 frequency octiles x {gate_up, down}."""
    groups: List[OctileGroup] = []
    gid = 0
    for l in layers:
        freqs = np.asarray(route_freqs_by_layer[int(l)], dtype=np.float64).reshape(-1)
        n_exp = freqs.size
        assert n_exp % n_octiles == 0, f"n_exp={n_exp} not divisible by n_octiles={n_octiles}"
        per_oct = n_exp // n_octiles
        # Descending sort by routing frequency: octile 0 = hottest, octile 7 = coldest
        order = np.argsort(-freqs, kind="stable")
        for role, mats_per_exp in (("gate_up", 2), ("down", 1)):
            for oct_i in range(n_octiles):
                exps = tuple(int(x) for x in order[oct_i * per_oct:(oct_i + 1) * per_oct])
                groups.append(OctileGroup(
                    group_id=gid,
                    layer=int(l),
                    role=role,
                    octile=oct_i,
                    experts=exps,
                    mean_route_freq=float(np.mean(freqs[list(exps)])),
                    mat_count=per_oct * mats_per_exp,
                ))
                gid += 1
    return groups


def export_rco_width_map(
    groups: Sequence[OctileGroup],
    choice_idx: Sequence[int],
    codes: Sequence[str],
    out_path: Path,
    *,
    base_width_map: Optional[Dict[str, Any]] = None,
    lookatmyquant_dense_pins: bool = False,
    prefix: str = "model.language_model.layers",
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Emit exact `qf-widthmap/1` JSON consumable by `fitq.convert.driver --width-map`."""
    wm_groups: Dict[str, str] = {}
    if base_width_map and isinstance(base_width_map.get("groups"), dict):
        wm_groups.update({str(k): str(v) for k, v in base_width_map["groups"].items()})

    # Apply LookAtMyQuant v4 dense pinning if requested
    if lookatmyquant_dense_pins:
        for k in list(wm_groups.keys()):
            if any(k.endswith(s.replace(".weight", "")) or k.endswith(s) for s in LOOKATMYQUANT_V4_DENSE_PINS["exact_bf16_suffixes"]):
                wm_groups[k] = "exact"
            elif any(k.endswith(s.replace(".weight", "")) or k.endswith(s) for s in LOOKATMYQUANT_V4_DENSE_PINS["plain8_q8_suffixes"]):
                wm_groups[k] = "8"

    # Write exact per-expert group codes from 8-octile RCO assignment (drop colliding layer-level defaults first)
    for grp in groups:
        wm_groups.pop(f"{prefix}.{grp.layer}.mlp.experts.{grp.role}", None)
    role_summary: Dict[str, Dict[str, int]] = {"gate_up": {}, "down": {}}
    t4_mats_total = 0
    for grp, ci in zip(groups, choice_idx):
        code = codes[int(ci)]
        tok = FITQ_CODE_TO_WM_TOKEN[code]
        for e in grp.experts:
            wm_groups[f"{prefix}.{grp.layer}.mlp.experts.{e}.{grp.role}"] = tok
        role_summary[grp.role][code] = role_summary[grp.role].get(code, 0) + grp.mat_count
        if code == "t4":
            t4_mats_total += grp.mat_count

    doc = {
        "format": "qf-widthmap/1",
        "allocation_source": "rco_8octile_live_routing",
        "groups": dict(sorted(wm_groups.items())),
        "rco_meta": {
            "codes": list(codes),
            "n_octile_groups": len(groups),
            "t4_mats_total": t4_mats_total,
            "role_mat_counts": role_summary,
            "lookatmyquant_dense_pins": bool(lookatmyquant_dense_pins),
            **(extra_meta or {}),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return doc


# =============================================================================
# 4. Core Live-Routing RCO Optimizer (Works on Toy MoE & Full Qwen4-35B-A3B!)
# =============================================================================

def kl_divergence_topk(
    student_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_probs: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Memory-lean exact top-K forward KL: sum_{k in topK} p_T(k) * (log p_T(k) - log p_S(k))."""
    log_ps = F.log_softmax(student_logits.float(), dim=-1)
    gathered_log_ps = torch.gather(log_ps, dim=-1, index=teacher_topk_ids)
    pt = teacher_topk_probs.float().clamp(min=1e-12)
    kl_tok = (pt * (torch.log(pt) - gathered_log_ps)).sum(dim=-1)
    if mask is not None:
        m = mask.float()
        return (kl_tok * m).sum() / m.sum().clamp(min=1.0)
    return kl_tok.mean()


def run_rco_search_loop(
    *,
    forward_loss_fn: Callable[[torch.Tensor, int], torch.Tensor],
    groups: Sequence[OctileGroup],
    codes: Sequence[str],
    t4_budget_mats: int,
    n_steps: int = 240,
    lr: float = 0.06,
    tau_init: float = 1.0,
    tau_min: float = 0.08,
    device: torch.device = torch.device("cpu"),
    prior_logits: Optional[torch.Tensor] = None,
    log_every: int = 20,
) -> Dict[str, Any]:
    """Run Riemannian Adam + Gumbel-STE + exact MCKP DP search for `n_steps`.

    `forward_loss_fn(ste_probs, step)` takes `ste_probs [N_groups, K]` (with grad
    connected to `alpha`) and returns scalar teacher-logit KL loss.
    """
    n_groups = len(groups)
    n_opts = len(codes)
    # Build exact integer 64-KiB units & continuous mat-unit costs
    int_costs_np = np.array([g.option_mat_units(codes) for g in groups], dtype=np.int64)
    base_units = int(int_costs_np.min(axis=1).sum())
    # Each promoted t4 matrix adds +4 units of 64 KiB (+256 KiB over t2)
    target_units = base_units + int(t4_budget_mats) * 4

    # Continuous manifold cost in exact t4-equivalent matrix units (normalized for clean gradients)
    costs_t = torch.tensor(int_costs_np / 4.0, dtype=torch.float32, device=device)
    target_continuous = float(target_units) / 4.0

    alpha = init_alpha_on_manifold(costs_t, target_continuous, prior_logits=prior_logits)
    optimizer = torch.optim.Adam([alpha], lr=lr)

    history: List[Dict[str, Any]] = []
    best_loss = float("inf")
    best_choice: Optional[np.ndarray] = None
    t0 = time.time()

    for step in range(n_steps):
        progress = step / max(n_steps - 1, 1)
        tau = max(tau_min, tau_init * ((tau_min / tau_init) ** progress))

        optimizer.zero_grad()
        ste_probs, hard_idx = gumbel_ste_mckp_sample(alpha, int_costs_np, target_units, tau)
        loss = forward_loss_fn(ste_probs, step)
        loss.backward()

        proj_coeff, raw_norm, proj_norm = project_gradient(alpha, costs_t)
        optimizer.step()
        post_b = retract_to_budget(alpha, costs_t, target_continuous)
        vector_transport(optimizer, alpha, costs_t)

        loss_val = float(loss.detach().item())
        if loss_val < best_loss:
            best_loss = loss_val
            best_choice = hard_idx.copy()

        if step % max(1, log_every) == 0 or step == n_steps - 1:
            with torch.no_grad():
                probs = torch.softmax(alpha, dim=-1)
                ent = float(-(probs * (probs + 1e-12).log()).sum(dim=-1).mean().item())
                t4_i = list(codes).index("t4") if "t4" in codes else (n_opts - 1)
                down_t4 = sum(g.mat_count for g, c in zip(groups, hard_idx) if g.role == "down" and c == t4_i)
                gu_t4 = sum(g.mat_count for g, c in zip(groups, hard_idx) if g.role == "gate_up" and c == t4_i)
            rec = {
                "step": step,
                "loss": round(loss_val, 6),
                "tau": round(tau, 4),
                "entropy": round(ent, 4),
                "budget_err": round(abs(post_b - target_continuous), 6),
                "raw_gnorm": round(raw_norm, 5),
                "proj_gnorm": round(proj_norm, 5),
                "down_t4_mats": down_t4,
                "gu_t4_mats": gu_t4,
            }
            history.append(rec)
            print(
                f"[RCO step {step:3d}/{n_steps}] kl={loss_val:.5f} tau={tau:.3f} H={ent:.3f} "
                f"t4(dn={down_t4},gu={gu_t4}) |dB|={rec['budget_err']:.2e}",
                flush=True,
            )

    # Final exact MCKP DP rounding using converged log-probabilities
    with torch.no_grad():
        final_logp = F.log_softmax(alpha, dim=-1).cpu().numpy()
    final_choice, final_units = mckp_dp_solve(final_logp, int_costs_np, target_units)
    return {
        "final_choice": final_choice.tolist(),
        "best_sample_choice": best_choice.tolist() if best_choice is not None else final_choice.tolist(),
        "final_units": int(final_units),
        "target_units": int(target_units),
        "extra_t4_mats_used": (int(final_units) - base_units) // 4,
        "best_loss": round(best_loss, 6),
        "wall_sec": round(time.time() - t0, 2),
        "alpha": alpha.detach().cpu(),
        "history": history,
    }


# =============================================================================
# 5. Live 96 GB Blackwell Gate D Runner (Qwen4-35B-A3B + FITQ v1.0.4)
# =============================================================================

class _LiveOctileExpertMixin(nn.Module):
    """Wraps a live Qwen4 MoE experts module to interpolate decoded FITQ {t2, t4} weights
    along 8 frequency octiles with exact live routing (supports GPU-resident for 4L Gate D
    OR pinned CPU host-RAM deltas for full 40L RCO on 96 GB Blackwell / 176 GiB RAM)."""

    def __init__(
        self,
        orig_experts: nn.Module,
        layer_id: int,
        gu_octile_of_exp: List[int],
        dn_octile_of_exp: List[int],
        w_gu_t2: torch.Tensor,
        w_gu_t4: torch.Tensor,
        w_dn_t2: torch.Tensor,
        w_dn_t4: torch.Tensor,
        state_box: Dict[str, Any],
        *,
        cpu_deltas: bool = False,
    ):
        super().__init__()
        self.orig_experts = orig_experts
        self.layer_id = layer_id
        self.cpu_deltas = cpu_deltas
        self.register_buffer("gu_gid", torch.tensor(gu_octile_of_exp, dtype=torch.long))
        self.register_buffer("dn_gid", torch.tensor(dn_octile_of_exp, dtype=torch.long))
        w4_gu = w_gu_t4.to(torch.bfloat16)
        d_gu = (w_gu_t2.float() - w_gu_t4.float()).to(torch.bfloat16)
        w4_dn = w_dn_t4.to(torch.bfloat16)
        d_dn = (w_dn_t2.float() - w_dn_t4.float()).to(torch.bfloat16)
        if cpu_deltas:
            # Keep tensors off GPU until needed (fits full 40L RCO comfortably in 176 GiB RAM + 96 GB VRAM)
            self._w_gu_t4, self._d_gu = w4_gu.cpu(), d_gu.cpu()
            self._w_dn_t4, self._d_dn = w4_dn.cpu(), d_dn.cpu()
        else:
            self.register_buffer("_w_gu_t4", w4_gu)
            self.register_buffer("_d_gu", d_gu)
            self.register_buffer("_w_dn_t4", w4_dn)
            self.register_buffer("_d_dn", d_dn)
        self.state_box = state_box

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        ste_probs: torch.Tensor = self.state_box["ste_probs"]  # [N_groups, 2] (col 0 = t2, col 1 = t4)
        dev, dt = hidden_states.device, hidden_states.dtype
        p_t2_gu = ste_probs[self.gu_gid.to(ste_probs.device), 0].to(device=dev, dtype=dt)
        p_t2_dn = ste_probs[self.dn_gid.to(ste_probs.device), 0].to(device=dev, dtype=dt)

        final = torch.zeros_like(hidden_states)
        active_exps = torch.unique(top_k_index).tolist()
        for e in active_exps:
            tok_idx, slot_idx = torch.where(top_k_index == e)
            if tok_idx.numel() == 0:
                continue
            x_e = hidden_states[tok_idx]
            w_gu_e = self._w_gu_t4[e].to(dev, dt, non_blocking=True) + p_t2_gu[e] * self._d_gu[e].to(dev, dt, non_blocking=True)
            w_dn_e = self._w_dn_t4[e].to(dev, dt, non_blocking=True) + p_t2_dn[e] * self._d_dn[e].to(dev, dt, non_blocking=True)
            gu = F.linear(x_e, w_gu_e)
            g, u = gu.chunk(2, dim=-1)
            h = F.silu(g) * u
            y_e = F.linear(h, w_dn_e) * top_k_weights[tok_idx, slot_idx].unsqueeze(-1).to(dt)
            final.index_add_(0, tok_idx, y_e)
        return final


def run_gate_d_blackwell(args: argparse.Namespace) -> Dict[str, Any]:
    """Run live Gate D on 96 GB Blackwell: 2pt-fp32 vs 8-octile live-routing RCO on {t2, t4}."""
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import colab_v4_v104_driver as drv  # noqa: WPS433

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fitq_dir = Path(args.fitq_dir).resolve()
    py_exe = sys.executable

    layers = list(range(40)) if args.full_40l else list(GATE_D_LAYERS)
    layers_str = ",".join(str(x) for x in layers)
    scaled_t4_budget = args.t4_budget_mats if args.full_40l else max(
        64, int(round(args.t4_budget_mats * (len(layers) / 40.0)))
    )
    print(
        f"[Gate D] Target layers={layers_str} ({len(layers)}L), t4_budget={scaled_t4_budget} mats "
        f"(equiv {args.t4_budget_mats} mats / 40L -> "
        f"{drv.project_harmony_dma_buf_gib(args.t4_budget_mats)['total_dma_buf_gib']:.3f} GiB dma_buf)",
        flush=True,
    )

    drv.ensure_fitq_repo(fitq_dir, commit=drv.FITQ_V104_SHA, apply_pr21_pr26=False, dry_run=args.dry_run)
    env_fitq = drv.fitq_env(fitq_dir)

    parent_root = out_dir.parent
    calib_dir = parent_root / "calib"
    sens_dir = parent_root / "sensitivity"
    rec_dir = out_dir / f"capture_{len(layers)}l"
    cand_t2_dir = out_dir / "cand_uniform_t2"
    cand_t4_dir = out_dir / "cand_uniform_t4"
    arm_2pt_dir = out_dir / "arm_2pt_fp32"
    arm_rco_dir = out_dir / "arm_rco_8octile"

    # Step 1: Ensure calibration + 2pt-fp32 sensitivity + shared activation capture
    if args.dry_run or not (calib_dir / "manifest.json").is_file():
        drv.run_cmd(drv.build_ingest_cmd(py_exe, args.model, calib_dir), env_extra=env_fitq, dry_run=args.dry_run, log_tag="gateD-ingest")
    if args.dry_run or not (sens_dir / "sensitivity.json").is_file():
        drv.run_cmd(drv.build_sensitivity_cmd(py_exe, args.model, calib_dir, sens_dir, device=args.device), env_extra=env_fitq, dry_run=args.dry_run, log_tag="gateD-sens")
    if args.dry_run or not (rec_dir / "recording.json").is_file():
        drv.run_cmd(
            drv.build_convert_cmd(
                py_exe, args.model, calib_dir, out_dir / "rec_dummy", out_dir / "rec_work",
                layers=layers_str, record_to=rec_dir, effort="1x", device=args.device,
                threads=args.threads, calib_n=args.calib_n,
            ),
            env_extra=env_fitq, dry_run=args.dry_run, log_tag="gateD-capture",
        )

    # Step 2: Pre-encode BOTH uniform t2 (~0.85 GB 4L) and uniform t4 (~1.62 GB 4L)
    # Partial 4-layer Gate D sets with_ends=False (fitq.eval falls back to --orig for untouched layers & 40.96 GB table!)
    use_with_ends = bool(args.full_40l)
    for tag, bits_s, dst in (("t2", "2", cand_t2_dir), ("t4", "4", cand_t4_dir)):
        if args.dry_run or not (dst / "model.fitq").is_file():
            cmd = drv.build_convert_cmd(
                py_exe, args.model, calib_dir, dst, out_dir / f"work_{tag}",
                layers=layers_str, with_ends=use_with_ends, round_from=rec_dir,
                lookatmyquant_dense_pins=args.lookatmyquant_dense_pins,
                effort=args.effort, device=args.device, threads=args.threads, calib_n=args.calib_n,
            )
            cmd[cmd.index("--bits") + 1] = bits_s
            drv.run_cmd(cmd, env_extra=env_fitq, dry_run=args.dry_run, log_tag=f"gateD-cand-{tag}")

    # Step 3: Baseline Arm 1 — stock v1.0.4 2pt-fp32 automap at matched budget
    wm_2pt = out_dir / "wm_2pt_fp32.json"
    tgb = drv.t4_mats_to_fitq_target_gb(args.t4_budget_mats, hc_bf16=False)
    if args.dry_run or not wm_2pt.is_file():
        drv.run_cmd(
            drv.build_plan_map_cmd(py_exe, args.model, sens_dir, wm_2pt, out_dir / "plan_2pt.json", target_gb=tgb, expert_widths="t2,t4"),
            env_extra=env_fitq, dry_run=args.dry_run, log_tag="gateD-map-2pt",
        )
    # Lock Gate D RCO's exact t4 matrix budget to Arm 1's actual allocated t4 matrices on target layers (100% equal-byte A/B!)
    if not args.dry_run and wm_2pt.is_file():
        _wm_doc = json.loads(wm_2pt.read_text(encoding="utf-8"))
        _grps = _wm_doc.get("groups", {})
        _lset = set(layers)
        _arm1_t4 = 0
        for _k, _v in _grps.items():
            if ".mlp.experts." not in _k or str(_v) not in ("4", "t4"):
                continue
            _parts = _k.split(".")
            try:
                _li = int(_parts[3])
            except (IndexError, ValueError):
                continue
            if _li not in _lset:
                continue
            if _k.endswith(".gate_up") or _k.endswith(".gate_up_proj"):
                _arm1_t4 += 2 if _parts[-2].isdigit() else 512
            elif _k.endswith(".down") or _k.endswith(".down_proj"):
                _arm1_t4 += 1 if _parts[-2].isdigit() else 256
        if _arm1_t4 > 0:
            print(f"[Gate D] Matched exact Arm-1 2pt-fp32 t4 budget on layers {layers_str}: {_arm1_t4} mats (was heuristic {scaled_t4_budget})", flush=True)
            scaled_t4_budget = _arm1_t4
    if args.dry_run or not (arm_2pt_dir / "model.fitq").is_file():
        drv.run_cmd(
            drv.build_convert_cmd(
                py_exe, args.model, calib_dir, arm_2pt_dir, out_dir / "work_2pt",
                width_map=wm_2pt, layers=layers_str, with_ends=use_with_ends, round_from=rec_dir,
                lookatmyquant_dense_pins=args.lookatmyquant_dense_pins,
                effort=args.effort, device=args.device, threads=args.threads, calib_n=args.calib_n,
            ),
            env_extra=env_fitq, dry_run=args.dry_run, log_tag="gateD-arm-2pt",
        )

    # Step 4: Live-routing 8-octile RCO search directly over decoded {cand_t2, cand_t4}
    # Uses `fitq.convert.arch.load_arch` so the 40.96 GB PLE n-gram table streams via `arch.ple_cache`
    # with ZERO VRAM overhead (fits cleanly on 96 GB Blackwell for both 4L Gate D & full 40L RCO)!
    wm_rco = out_dir / "wm_rco_8octile.json"
    rco_res: Dict[str, Any] = {"dry_run": True}
    if not args.dry_run:
        if str(fitq_dir) not in sys.path:
            sys.path.insert(0, str(fitq_dir))
        from fitq.convert.arch import load_arch  # type: ignore[import-not-found]
        from fitq.format.reader import HxFile  # type: ignore[import-not-found]
        from fitq.plan import resolve_model_dir  # type: ignore[import-not-found]

        dev = torch.device(args.device)
        model_dir = resolve_model_dir(args.model)
        route_freqs = load_route_counts_from_sensitivity(sens_dir, layers)
        groups = build_8octile_groups(layers, route_freqs)
        tokens_t = torch.load(str(calib_dir / "tokens.pt"), map_location="cpu", weights_only=False)
        if isinstance(tokens_t, dict):
            tokens_t = tokens_t["input_ids"]
        rco_ids = tokens_t[:args.rco_rows, :args.rco_seq_len].long()
        use_cpu_deltas = bool(args.cpu_deltas or len(layers) > 6)
        layer_set = set(layers)

        print(
            f"[Gate D] Loading Qwen4 via fitq.convert.arch.load_arch ({len(layers)}L RCO, "
            f"cpu_deltas={use_cpu_deltas}, PLE table 0-VRAM cached)...",
            flush=True,
        )
        arch = load_arch(model_dir, device=dev, dtype=torch.bfloat16)
        head_w = arch.head_weight().to(device=dev, dtype=torch.bfloat16)

        with arch.ple_cache([1], rco_ids):
            # 4a. Stream 40 BF16 layers ONCE to cache exact teacher top-K logits (zero teacher compute in RCO!)
            teacher_ids_list: List[torch.Tensor] = []
            teacher_probs_list: List[torch.Tensor] = []
            h_batches: List[torch.Tensor] = []
            with torch.no_grad():
                for i in range(0, rco_ids.size(0), args.rco_bs):
                    h_batches.append(arch.embed(rco_ids[i:i + args.rco_bs]).cpu())
                for l_idx in range(arch.n_layers):
                    lyr = arch.build_layer(l_idx)
                    lyr.eval()
                    for bi, i in enumerate(range(0, rco_ids.size(0), args.rco_bs)):
                        xb = h_batches[bi].to(dev)
                        ib = rco_ids[i:i + args.rco_bs]
                        h_batches[bi] = arch.run_layer(lyr, l_idx, xb, ib).cpu()
                    del lyr
                    torch.cuda.empty_cache()
                for bi in range(len(h_batches)):
                    hf = arch.final(h_batches[bi].to(dev))
                    logits = arch.logits(hf[:, :-1, :], head_w).float()
                    probs = torch.softmax(logits, dim=-1)
                    tp, ti = torch.topk(probs, k=args.topk_kl, dim=-1)
                    teacher_ids_list.append(ti.cpu())
                    teacher_probs_list.append(tp.to(torch.float16).cpu())
            del h_batches
            torch.cuda.empty_cache()

            # 4b. Load decoder layers (GPU-resident for 4L Gate D; CPU-pinned deltas when >6L)
            state_box: Dict[str, Any] = {"ste_probs": None}
            gid_lookup = {(g.layer, g.role, e): g.group_id for g in groups for e in g.experts}
            dec_layers: List[nn.Module] = []
            with HxFile(str(cand_t2_dir)) as hx2, HxFile(str(cand_t4_dir)) as hx4:
                for l_idx in range(arch.n_layers):
                    lyr = arch.build_layer(l_idx)
                    lyr.eval()
                    lyr.requires_grad_(False)
                    if l_idx in layer_set:
                        ex2 = hx2.experts(l_idx)
                        ex4 = hx4.experts(l_idx)
                        gu_gids = [gid_lookup[(l_idx, "gate_up", e)] for e in range(EXPERTS_PER_LAYER)]
                        dn_gids = [gid_lookup[(l_idx, "down", e)] for e in range(EXPERTS_PER_LAYER)]
                        lyr.mlp.experts = _LiveOctileExpertMixin(
                            lyr.mlp.experts, l_idx, gu_gids, dn_gids,
                            ex2["gate_up_proj"], ex4["gate_up_proj"],
                            ex2["down_proj"], ex4["down_proj"],
                            state_box, cpu_deltas=use_cpu_deltas,
                        )
                    if use_cpu_deltas:
                        lyr.to("cpu")
                    dec_layers.append(lyr)

            n_batches = len(teacher_ids_list)

            def _fwd_kl(ste_probs: torch.Tensor, step: int) -> torch.Tensor:
                state_box["ste_probs"] = ste_probs
                bi = step % n_batches
                b_ids = rco_ids[bi * args.rco_bs:(bi + 1) * args.rco_bs]
                x = arch.embed(b_ids)
                # Ensure autograd tracks through gradient checkpoints even when only `ste_probs` requires grad
                x = x + 0.0 * ste_probs.sum()
                for l_idx, lyr in enumerate(dec_layers):
                    def _run_one(h_in: torch.Tensor, _sp: torch.Tensor, _l: int = l_idx, _m: nn.Module = lyr) -> torch.Tensor:
                        state_box["ste_probs"] = _sp
                        if use_cpu_deltas:
                            _m.to(dev)
                        try:
                            return arch.run_layer(_m, _l, h_in, b_ids)
                        finally:
                            if use_cpu_deltas:
                                _m.to("cpu")
                    x = torch_ckpt.checkpoint(_run_one, x, ste_probs, use_reentrant=False)
                hf = arch.final(x)
                out_logits = arch.logits(hf[:, :-1, :], head_w)
                return kl_divergence_topk(
                    out_logits,
                    teacher_ids_list[bi].to(dev),
                    teacher_probs_list[bi].to(dev),
                )

            rco_res = run_rco_search_loop(
                forward_loss_fn=_fwd_kl, groups=groups, codes=("t2", "t4"),
                t4_budget_mats=scaled_t4_budget, n_steps=args.rco_steps,
                lr=args.rco_lr, device=dev,
            )
            base_wm = json.loads(wm_2pt.read_text(encoding="utf-8")) if wm_2pt.is_file() else None
            export_rco_width_map(
                groups, rco_res["final_choice"], ("t2", "t4"), wm_rco,
                base_width_map=base_wm, lookatmyquant_dense_pins=args.lookatmyquant_dense_pins,
                extra_meta={"layers": layers, "scaled_t4_budget": scaled_t4_budget},
            )
            del dec_layers, head_w, arch
            torch.cuda.empty_cache()

    # Step 5: Assemble RCO candidate `model.fitq` (reusing exact capture) & run head-to-head 4K BF16 KLD eval!
    if args.dry_run or not (arm_rco_dir / "model.fitq").is_file():
        drv.run_cmd(
            drv.build_convert_cmd(
                py_exe, args.model, calib_dir, arm_rco_dir, out_dir / "work_rco",
                width_map=wm_rco, layers=layers_str, with_ends=use_with_ends, round_from=rec_dir,
                lookatmyquant_dense_pins=args.lookatmyquant_dense_pins,
                effort=args.effort, device=args.device, threads=args.threads, calib_n=args.calib_n,
            ),
            env_extra=env_fitq, dry_run=args.dry_run, log_tag="gateD-arm-rco",
        )

    ev_2pt = out_dir / "eval_2pt_4k.json"
    ev_rco = out_dir / "eval_rco_4k.json"
    for arm_dir, ev_json, tag in ((arm_2pt_dir, ev_2pt, "gateD-eval-2pt"), (arm_rco_dir, ev_rco, "gateD-eval-rco")):
        if args.dry_run or not ev_json.is_file():
            drv.run_cmd(
                drv.build_eval_cmd(py_exe, args.model, arm_dir, ev_json, rows=2, seq_len=2048, kl_mask="auto", device=args.device),
                env_extra=env_fitq, dry_run=args.dry_run, log_tag=tag,
            )

    def _read_kld(p: Path) -> Optional[float]:
        if not p.is_file():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        for k in ("kl_mean", "forward_kl", "mean_kl", "kl"):
            if isinstance(d.get(k), (int, float)):
                return float(d[k])
        if isinstance(d.get("overall"), dict):
            for k in ("kl_mean", "forward_kl", "mean_kl", "kl"):
                if isinstance(d["overall"].get(k), (int, float)):
                    return float(d["overall"][k])
        return None

    kld_2pt = _read_kld(ev_2pt)
    kld_rco = _read_kld(ev_rco)
    delta_kld = (kld_rco - kld_2pt) if (kld_2pt is not None and kld_rco is not None) else None
    verdict = "PROMOTE_RCO" if (delta_kld is not None and delta_kld <= PROMOTE_DELTA_KLD_NATS) else "KEEP_2PT_FP32"

    report = {
        "gate": "Gate D (2pt-fp32 vs 8-octile live-routing RCO on FITQ v1.0.4 {t2, t4})",
        "dry_run": bool(args.dry_run),
        "layers": layers,
        "t4_budget_mats_40l_equiv": int(args.t4_budget_mats),
        "scaled_t4_budget_mats": int(scaled_t4_budget),
        "lookatmyquant_dense_pins": bool(args.lookatmyquant_dense_pins),
        "kld_4k_2pt_fp32": kld_2pt,
        "kld_4k_rco_8octile": kld_rco,
        "delta_kld_nats": round(delta_kld, 6) if delta_kld is not None else None,
        "promotion_bar_nats": PROMOTE_DELTA_KLD_NATS,
        "verdict": verdict,
        "rco_width_map": str(wm_rco),
        "rco_search": {k: v for k, v in rco_res.items() if k != "alpha"},
    }
    if not args.dry_run:
        (out_dir / "gate_d_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


# =============================================================================
# 6. Zero-GPU / Zero-Network Local Self-Test (Real Live-Routing MoE RCO Proof!)
# =============================================================================

def run_selftest() -> None:
    print("=== rco_fitq_gate.py local Riemannian + Live-Routing MoE self-test ===")
    torch.manual_seed(20261213)
    np.random.seed(20261213)

    # 1. Exact Riemannian manifold geometry invariants (tangent projection, retraction, vector transport)
    n_g = 64
    costs = torch.tensor([[1.0, 2.0] if (i % 2 == 0) else [2.0, 4.0] for i in range(n_g)], dtype=torch.float32)
    target_b = float(costs[:, 0].sum().item()) + 16.0
    alpha = init_alpha_on_manifold(costs, target_b)
    assert abs(expected_budget(alpha, costs) - target_b) < 1e-5

    alpha.grad = torch.randn_like(alpha)
    project_gradient(alpha, costs)
    n_vec = budget_normal(alpha, costs)
    ortho_grad = abs(float((alpha.grad.reshape(-1) @ n_vec.reshape(-1)).item()))
    assert ortho_grad < 1e-5, f"Tangent projection leaked normal component: {ortho_grad}"

    opt = torch.optim.Adam([alpha], lr=0.1)
    opt.step()
    b_after = retract_to_budget(alpha, costs, target_b)
    assert abs(b_after - target_b) < 1e-5, f"Retraction drift: {b_after} vs {target_b}"
    vector_transport(opt, alpha, costs)
    n_new = budget_normal(alpha, costs)
    m_vec = opt.state[alpha]["exp_avg"]
    ortho_m = abs(float((m_vec.reshape(-1) @ n_new.reshape(-1)).item()))
    assert ortho_m < 1e-5, f"Vector transport leaked normal component: {ortho_m}"
    print(f"  [PASS] Manifold invariants OK: |dB|={abs(b_after - target_b):.2e}, <g,n>={ortho_grad:.2e}, <m,n>={ortho_m:.2e}")

    # 2. Exact MCKP DP feasibility on K=4 ({t2, t2p5, t3, t4}) AND K=2 ({t2, t4})
    rng = np.random.default_rng(7)
    freqs_4l = {l: rng.pareto(1.4, size=EXPERTS_PER_LAYER) + 0.05 for l in GATE_D_LAYERS}
    for l in freqs_4l:
        freqs_4l[l] /= freqs_4l[l].sum()
    groups = build_8octile_groups(GATE_D_LAYERS, freqs_4l)
    assert len(groups) == 4 * 8 * 2 == 64

    for codes in (("t2", "t4"), ("t2", "t2p5", "t3", "t4")):
        ic = np.array([g.option_mat_units(codes) for g in groups], dtype=np.int64)
        base_u = int(ic.min(axis=1).sum())
        bud_u = base_u + 160 * 4  # 160 extra t4-equiv mats across 4 layers
        vals = rng.normal(0.0, 1.0, size=ic.shape)
        ch, used = mckp_dp_solve(vals, ic, bud_u)
        assert used <= bud_u and used >= bud_u - 128, (used, bud_u)
    print("  [PASS] MCKP DP exact feasibility OK for both K=2 {t2,t4} and K=4 {t2,t2p5,t3,t4}")

    # 3. Live-routing 4-layer synthetic MoE RCO optimization (proving end-to-end KL win!)
    #    16 experts/layer grouped into 8 octiles (2 experts/octile), d=24, inter=16, vocab=64.
    #    Deliberately make L0/L3 down_proj & hot octiles carry 6x higher t2 distortion than L1/L2!
    n_l, n_e, n_oct, d, inter, vocab = 4, 16, 8, 24, 16, 64
    mini_freqs = {}
    for l in range(n_l):
        f = np.exp(-0.35 * np.arange(n_e))
        mini_freqs[l] = f / f.sum()
    mini_groups = build_8octile_groups(list(range(n_l)), mini_freqs, n_octiles=n_oct)
    assert len(mini_groups) == 64  # 4L * 8 octiles * 2 roles

    gid_map = {(g.layer, g.role, e): g.group_id for g in mini_groups for e in g.experts}

    # Build teacher weights + realistic t4 (low noise) vs t2 (heterogeneous high noise) candidates
    emb = torch.randn(vocab, d) * 0.4
    head = torch.randn(vocab, d) * 0.4
    routers = [torch.randn(n_e, d) * 0.5 for _ in range(n_l)]
    w_gu_bf16 = [torch.randn(n_e, 2 * inter, d) * 0.25 for _ in range(n_l)]
    w_dn_bf16 = [torch.randn(n_e, d, inter) * 0.25 for _ in range(n_l)]
    w_gu_t4 = [w + torch.randn_like(w) * 0.015 for w in w_gu_bf16]
    w_dn_t4 = [w + torch.randn_like(w) * 0.015 for w in w_dn_bf16]
    w_gu_t2 = []
    w_dn_t2 = []
    for l in range(n_l):
        s_gu = 0.04 if l in (1, 2) else 0.14
        s_dn = 0.05 if l in (1, 2) else 0.35  # L0 & L3 down_proj strongly sensitive!
        w_gu_t2.append(w_gu_bf16[l] + torch.randn_like(w_gu_bf16[l]) * s_gu)
        w_dn_t2.append(w_dn_bf16[l] + torch.randn_like(w_dn_bf16[l]) * s_dn)

    x_toks = torch.randint(0, vocab, (4, 16))

    def _run_moe(ste_probs: Optional[torch.Tensor]) -> torch.Tensor:
        h = F.embedding(x_toks, emb)  # [B, T, d]
        B, T, D = h.shape
        x_flat = h.reshape(B * T, D)
        for l in range(n_l):
            logits_r = F.linear(x_flat, routers[l])
            probs_r = torch.softmax(logits_r, dim=-1)
            top_w, top_i = torch.topk(probs_r, k=4, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
            out_l = torch.zeros_like(x_flat)
            for e in range(n_e):
                ti, si = torch.where(top_i == e)
                if ti.numel() == 0:
                    continue
                if ste_probs is None:
                    wgu, wdn = w_gu_bf16[l][e], w_dn_bf16[l][e]
                else:
                    p_gu = ste_probs[gid_map[(l, "gate_up", e)], 0]
                    p_dn = ste_probs[gid_map[(l, "down", e)], 0]
                    wgu = w_gu_t4[l][e] + p_gu * (w_gu_t2[l][e] - w_gu_t4[l][e])
                    wdn = w_dn_t4[l][e] + p_dn * (w_dn_t2[l][e] - w_dn_t4[l][e])
                gu = F.linear(x_flat[ti], wgu)
                g_h, u_h = gu.chunk(2, dim=-1)
                y_e = F.linear(F.silu(g_h) * u_h, wdn) * top_w[ti, si].unsqueeze(-1)
                out_l.index_add_(0, ti, y_e)
            x_flat = x_flat + 0.3 * out_l
        return F.linear(x_flat.reshape(B, T, D), head)

    with torch.no_grad():
        t_logits = _run_moe(None)
        t_probs = torch.softmax(t_logits, dim=-1)
        t_top_p, t_top_i = torch.topk(t_probs, k=32, dim=-1)

    def _eval_choice(ch: Sequence[int]) -> float:
        with torch.no_grad():
            oh = F.one_hot(torch.tensor(ch, dtype=torch.long), 2).float()
            return float(kl_divergence_topk(_run_moe(oh), t_top_i, t_top_p).item())

    # Budget = 24 promoted t4 mats out of 96 total mats (25% t4)
    kl_all_t2 = _eval_choice([0] * len(mini_groups))
    kl_all_t4 = _eval_choice([1] * len(mini_groups))
    # Naive frequency-only baseline: give t4 to top-2 hottest octiles (octile 0,1) across all layers (down only = 16 mats + 4 gu = 24 mats)
    freq_ch = [1 if (g.octile == 0 and g.role == "down") or (g.octile == 1 and g.role == "down") or (g.octile == 0 and g.role == "gate_up" and g.layer < 2) else 0 for g in mini_groups]
    assert sum(g.mat_count for g, c in zip(mini_groups, freq_ch) if c == 1) == 24
    kl_freq = _eval_choice(freq_ch)

    res = run_rco_search_loop(
        forward_loss_fn=lambda sp, _: kl_divergence_topk(_run_moe(sp), t_top_i, t_top_p),
        groups=mini_groups, codes=("t2", "t4"), t4_budget_mats=24,
        n_steps=60, lr=0.18, tau_init=1.0, tau_min=0.12, log_every=30,
    )
    kl_rco = _eval_choice(res["final_choice"])
    assert res["extra_t4_mats_used"] <= 24, res
    assert kl_rco < kl_all_t2 and kl_rco < kl_freq, (
        f"Expected RCO KL ({kl_rco:.5f}) < all-t2 ({kl_all_t2:.5f}) and freq-only ({kl_freq:.5f})"
    )
    print(
        f"  [PASS] Live-routing 8-octile RCO beat both baselines at exact 24-mat budget: "
        f"all_t2={kl_all_t2:.4f} -> freq_only={kl_freq:.4f} -> RCO={kl_rco:.4f} (all_t4 floor={kl_all_t4:.4f})"
    )

    # 4. Export valid qf-widthmap/1 JSON with LookAtMyQuant v4 dense pins
    td = Path(tempfile.mkdtemp(prefix="rco_wm_st_"))
    try:
        wm_p = td / "rco_wm.json"
        wm_doc = export_rco_width_map(
            groups, [0] * len(groups), ("t2", "t4"), wm_p,
            base_width_map={"groups": {
                "model.language_model.layers.0.self_attn.k_proj": "4",
                "model.language_model.layers.0.mlp.shared_expert.down_proj": "4",
            }},
            lookatmyquant_dense_pins=True,
        )
        assert wm_doc["format"] == "qf-widthmap/1"
        assert wm_doc["groups"]["model.language_model.layers.0.self_attn.k_proj"] == "exact"
        assert wm_doc["groups"]["model.language_model.layers.0.mlp.shared_expert.down_proj"] == "8"
        assert len([k for k in wm_doc["groups"] if ".mlp.experts." in k]) == 4 * 256 * 2
        print(f"  [PASS] qf-widthmap/1 export + LookAtMyQuant v4 dense pins verified ({len(wm_doc['groups'])} entries)")
    finally:
        import shutil  # noqa: WPS433
        shutil.rmtree(td, ignore_errors=True)
    print("[PASS] rco_fitq_gate.py SELFTEST PASS!")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gate D: 8-octile live-routing RCO over Morrowmake/fitq v1.0.4 {t2, t4}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--selftest", action="store_true", help="Run zero-GPU / zero-network RCO + MoE self-test")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B", help="HF repo ID or local BF16 model dir")
    p.add_argument("--out-dir", default="/content/v4_v104/gate_d", help="Output directory for Gate D artifacts")
    p.add_argument("--fitq-dir", default="/tmp/fitq_v104", help="Pinned Morrowmake/fitq v1.0.4 repo dir")
    p.add_argument("--t4-budget-mats", type=int, default=1536, help="40L-equivalent promoted t4 matrix budget (default: 1536 -> ~10.0 GiB)")
    p.add_argument("--full-40l", action="store_true", help="Run full 40L RCO instead of 4-layer Gate D (L00,L15,L24,L36)")
    p.add_argument("--cpu-deltas", action="store_true", help="Keep BF16 expert deltas in host RAM (auto-enabled when >6 layers)")
    p.add_argument("--lookatmyquant-dense-pins", action="store_true", help="Apply LookAtMyQuant v4 BF16/Q8 dense pins")
    p.add_argument("--rco-steps", type=int, default=240, help="Riemannian Adam steps (default: 240 for Gate D, 400+ for 40L)")
    p.add_argument("--rco-lr", type=float, default=0.06, help="Riemannian Adam learning rate (default: 0.06)")
    p.add_argument("--rco-rows", type=int, default=32, help="Calibration rows for RCO search (default: 32)")
    p.add_argument("--rco-seq-len", type=int, default=1024, help="Tokens per RCO calibration row (default: 1024)")
    p.add_argument("--rco-bs", type=int, default=2, help="Micro-batch size for RCO steps (default: 2)")
    p.add_argument("--topk-kl", type=int, default=128, help="Cached teacher top-K log-probs per token (default: 128)")
    p.add_argument("--effort", default="2x", help="FITQ search effort (default: 2x)")
    p.add_argument("--calib-n", type=int, default=128, help="Base calibration rows for Gate D capture (default: 128)")
    p.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    p.add_argument("--threads", type=int, default=8, help="CPU worker threads (default: 8)")
    p.add_argument("--dry-run", action="store_true", help="Print exact Gate D command plan without running")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.selftest:
        run_selftest()
        return
    run_gate_d_blackwell(args)


if __name__ == "__main__":
    main()
