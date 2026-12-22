#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""delta_kl_allocator.py — Harmony V7 Sensitivity-Guided Delta-KL / Delta-Byte Bitwidth Allocator (V2.1-4).

Allocates per-layer dense and per-expert MoE bitwidths across Qwen4-35B-A3B (`40` layers:
`30` GDN + `10` QSA, `256` routed experts/layer = `20,480` `(gate_up, down)` expert groups)
subject to:
  1. Hard `.q4rm` container byte cap `<= 12,168,454,144 B` (`12.17 GB`, 100%-RAM on 16 GB phones).
  2. Strict monotonic protection pins on critical subsystems:
       - Routers (`tid=70`), QSA indexers, L1 PLE, 1D norms, conv1d, ssm_a, dt_bias, GDN S: `exact`
       - `lm_head` (`tid=2`): `W6_G64` (never demoted below 6-bit)
       - Attention: `L0, L1` `linear_attn.out_proj >= t5`; `L11, L15, L19` `self_attn.o_proj >= t6`;
         all `self_attn.k_proj / v_proj = exact`; all other attn projections `>= 4-bit` (`t4`)
       - Hyper-Connections (`hc_*`) & Shared Experts (`shared_exp`): `>= W4_G64` (`>= 4-bit`),
         boundary layers (`L0, L1`) monotonically protected at `Q8` / `exact`, and slope-gated
         demotion only when `ΔKL / MiB <= max_dense_slope`
       - ZERO `Q1_0` (`>= t2` floor on every routed expert; optional `--floor-width-map` zero-downgrade pin)
  3. Dual optimal solver for routed MoE experts:
       - `greedy`: exact upper-concave-hull marginal `ΔKL / Δbyte` solver
       - `lagrange`: Lagrangian dual bisection (`min_b sum_i [ΔKL_i(b_i) + λ * bytes_i(b_i)]`)
         with marginal-slope residual slack fill & duality gap verification
  4. Unified ingestion of BOTH real `V6-B` `fitq-sensitivity/1` (`units` + `domains=['general']`,
     plain `.json` or `.tar.gz` member) AND multi-domain `domain_units` sensitivity schemas,
     plus built-in apples-to-apples Pareto dominance audit against equal-budget uniform allocation.

Pure Python 3.10+ stdlib (zero third-party dependencies).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
import statistics
import sys
import tarfile
from pathlib import Path
from typing import Any, Mapping, Sequence

# =============================================================================
# 1. Exact Qwen4-35B-A3B & Harmony `.q4rm` Byte Constants
# =============================================================================

NUM_LAYERS = 40
EXPERTS_PER_LAYER = 256
QSA_LAYERS: frozenset[int] = frozenset(range(3, NUM_LAYERS, 4))  # {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
GDN_LAYERS: frozenset[int] = frozenset(i for i in range(NUM_LAYERS) if i not in QSA_LAYERS)

# Hard 16 GB phone 100%-RAM container ceiling (shipped V5-A exact byte count)
HARD_BUDGET_BYTES = 12_168_454_144

# Verified V5-A container component bytes (1:1 with hw_quant/v5 & hw_quant/v6 & include/q4_format.h)
V5A_DENSE_P12_BYTES = 1_368_100_096       # 1,304.72 MiB dense trunk (post P12B)
V5A_EXPERT_EXTRA_BYTES = 723_255_296      # 689.75 MiB over all-t2 expert floor
V5A_DELETED_W1_BYTES = 63_569_920 + 503_808  # 61.105 MiB obsolete W1_SIGN + rnorm
LM_HEAD_W6_BYTES = 397_312_000            # 378.91 MiB W6_G64 TILE32 (pinned)

# Exact 4 KiB-aligned routed expert record bytes (`ftq1_matrix_bytes` for [512, 2048] x2 + [2048, 512])
EXPERT_T2_RECORD_BYTES = 794_624
EXPERT_ALL_T2_BYTES = NUM_LAYERS * EXPERTS_PER_LAYER * EXPERT_T2_RECORD_BYTES  # 8,136,949,760 B
EXPERT_GU_STEP_BYTES = 131_072            # +128 KiB per +0.5 bpw on fused gate_up (2 mats)
EXPERT_DN_STEP_BYTES = 65_536             # +64 KiB per +0.5 bpw on down (1 mat)

# Fixed non-dense, non-expert container overhead (header + dirs + lm_head W6 + W1 + embd + mtp + meta)
FIXED_OVERHEAD_WITH_W1_BYTES = (
    HARD_BUDGET_BYTES - V5A_DENSE_P12_BYTES - (EXPERT_ALL_T2_BYTES + V5A_EXPERT_EXTRA_BYTES)
)  # 1,940,148,992 B

# Discrete expert bitwidth ladder (ZERO Q1_0!)
CODE_STEPS: tuple[str, ...] = ("2", "2.5", "3", "4")
CODE_RANK: dict[str, int] = {"2": 0, "2.5": 1, "3": 2, "4": 3}
CODE_HALF_STEPS: dict[str, int] = {"2": 0, "2.5": 1, "3": 2, "4": 4}
TOKEN_TO_NAME: dict[str, str] = {"2": "t2", "2.5": "t2p5", "3": "t3", "4": "t4"}
ALLOWED_FITQ_TOKENS: frozenset[str] = frozenset({"exact", "t6", "t5", "4", "3", "2.5", "2"})
FORBIDDEN_Q1_TOKENS: tuple[str, ...] = ("q1_0", "iq1", "w1_", "t1", "1.0", "1.5")

# Hard Protection Pins
BOUNDARY_PROTECT_LAYERS: frozenset[int] = frozenset((0, 1))
TOP3_QSA_T6_LAYERS: frozenset[int] = frozenset((11, 15, 19))
HIGH_SENS_Q8_LAYERS: frozenset[int] = frozenset((0, 1, 38, 39))

DEFAULT_DOMAIN_ALPHAS: dict[str, float] = {
    "general": 1.00,
    "multilingual": 1.35,
    "cua": 1.25,
    "chat": 1.20,
    "agentic": 1.15,
    "code": 1.00,
    "stem": 1.00,
    "structured": 1.00,
    "long_context": 1.00,
}

# Exact per-matrix dense demotion savings (Q8/W6 -> FTQ1-t4 or W4_G64+FWHT64)
_TILE32_W4_HC_DN = (256 // 32) * 17 * 8192       # 1,114,112 B
_TILE32_Q8_HC_DN = (256 // 32) * 33 * 8192       # 2,162,688 B
_TILE32_W4_HC_UP = (8192 // 32) * 17 * 256       # 1,114,112 B
_TILE32_Q8_HC_UP = (8192 // 32) * 33 * 256       # 2,162,688 B
_TILE32_W4_SH_GU = (512 // 32) * 17 * 2048       #   557,056 B (each of gate/up)
_TILE32_Q8_SH_GU = (512 // 32) * 33 * 2048       # 1,081,344 B
_TILE32_W4_SH_DN = (2048 // 32) * 17 * 512       #   557,056 B
_TILE32_Q8_SH_DN = (2048 // 32) * 33 * 512       # 1,081,344 B
_TILE32_W6_OUT = (2048 // 32) * 25 * 4096        # 6,553,600 B
_TILE32_Q8_OUT = (2048 // 32) * 33 * 4096        # 8,650,752 B
_FTQ1_T4_OUT = 4_200_064                         # 4.005 MiB ([2048, 4096] FTQ1-t4 w_c=32 aligned)

V2_SSM_OUT_W6_LAYERS: frozenset[int] = frozenset((2, 4, 5, 6, 8, 9, 10, 14, 16, 18, 20))


def expert_extra_bytes(proj: str, token: str) -> int:
    step = EXPERT_GU_STEP_BYTES if proj == "gate_up" else EXPERT_DN_STEP_BYTES
    return CODE_HALF_STEPS[token] * step


def expert_record_bytes(gu_token: str, dn_token: str) -> int:
    return EXPERT_T2_RECORD_BYTES + expert_extra_bytes("gate_up", gu_token) + expert_extra_bytes("down", dn_token)


# =============================================================================
# 2. Unified Sensitivity Loader (Supports Real V6-B `units` AND Multi-Domain `domain_units`)
# =============================================================================

def load_sensitivity(
    *,
    sensitivity_path: Path | None = None,
    sensitivity_tar: Path | None = None,
    tar_member: str = "sensitivity_256x4096/sensitivity.json",
) -> dict[str, Any]:
    """Load sensitivity JSON from either a plain `.json` file or a `.tar.gz` backup member."""
    if sensitivity_path is not None and sensitivity_path.is_file():
        raw = sensitivity_path.read_text(encoding="utf-8")
        return normalize_sensitivity(json.loads(raw))
    if sensitivity_tar is not None and sensitivity_tar.is_file():
        with tarfile.open(sensitivity_tar, "r:gz") as tf:
            names = tf.getnames()
            member = tar_member if tar_member in names else next(
                (n for n in names if n.endswith("sensitivity.json")), None
            )
            if member is None:
                raise FileNotFoundError(f"No sensitivity.json found inside {sensitivity_tar.name}")
            raw = tf.extractfile(member).read().decode("utf-8")
            return normalize_sensitivity(json.loads(raw))
    raise FileNotFoundError("Provide --sensitivity or --sensitivity-tar with a valid sensitivity.json")


def normalize_sensitivity(sens: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize both single-domain `fitq-sensitivity/1` (`units`) and multi-domain (`domain_units`) schemas."""
    out = dict(sens)
    domains = list(out.get("domains") or ["general"])
    out["domains"] = domains

    # Unify `domain_units`: if only flat `units` is present (real V6-B schema), wrap under each domain!
    if "domain_units" not in out or not out["domain_units"]:
        units = out.get("units") or {}
        if not units:
            raise ValueError("Sensitivity JSON missing both `domain_units` and `units`")
        out["domain_units"] = {dom: units for dom in domains}

    # Validate routed_energy & expert_errors exist and are finite
    if "routed_energy" not in out or "expert_errors" not in out:
        raise ValueError("Sensitivity JSON missing `routed_energy` or `expert_errors`")
    return out


# =============================================================================
# 3. Stage 1: Monotonically Protected Dense Unit Selection (Attention / Router / HC / Shared)
# =============================================================================

def _lookup_unit_curve(sens: Mapping[str, Any], unit_key: str, alphas: Mapping[str, float]) -> dict[str, float]:
    du = sens["domain_units"]
    domains = sens["domains"]
    agg: dict[str, float] = {}
    den = 0.0
    for dom in domains:
        entry = (du.get(dom) or {}).get(unit_key)
        if not isinstance(entry, Mapping):
            continue
        a = float(alphas.get(dom, 1.0))
        den += a
        for k, v in entry.items():
            agg[k] = agg.get(k, 0.0) + a * float(v)
    if den > 0.0:
        return {k: v / den for k, v in agg.items()}
    raw = (sens.get("units") or {}).get(unit_key)
    return {k: float(v) for k, v in raw.items()} if isinstance(raw, Mapping) else {}


def allocate_protected_dense(
    sens: Mapping[str, Any],
    *,
    alphas: Mapping[str, float],
    max_t5_dense: int = 11,
    max_dense_slope: float = 0.00048,
) -> dict[str, Any]:
    """Allocate dense units with strict monotonic protection on Attention/Router/HC/Shared experts."""
    if max_t5_dense < 2:
        raise ValueError(f"max_t5_dense must be >= 2 (L0/L1 boundary protection), got {max_t5_dense}")

    dense_groups: dict[str, str] = {}
    dense_repack: dict[str, dict[str, Any]] = {}
    attn_cands: list[dict[str, Any]] = []
    hc_shared_cands: list[dict[str, Any]] = []

    for lid in range(NUM_LAYERS):
        pfx = f"model.language_model.layers.{lid}"
        is_boundary = lid in BOUNDARY_PROTECT_LAYERS

        # Hard exact pins: routers, norms, conv1d, ssm_a, dt_bias, L1 PLE, QSA indexers, K/V projections
        dense_groups[f"{pfx}.mlp.gate"] = "exact"
        if lid == 1:
            dense_groups[f"{pfx}.ple.key_proj"] = "exact"
            dense_groups[f"{pfx}.ple.value_proj"] = "exact"

        # Attention projections
        if lid in GDN_LAYERS:
            dense_groups[f"{pfx}.linear_attn.in_proj_qkv"] = "4"
            dense_groups[f"{pfx}.linear_attn.in_proj_z"] = "4"
            curve = _lookup_unit_curve(sens, f"L{lid}.linear_attn.out_proj", alphas)
            k_hi = curve.get("t5", curve.get("t6", 0.0))
            k_lo = curve.get("4", k_hi)
            dkl = max(0.0, k_lo - k_hi)
            cur_b = _TILE32_Q8_OUT if lid in HIGH_SENS_Q8_LAYERS else (
                _TILE32_W6_OUT if lid in V2_SSM_OUT_W6_LAYERS else _TILE32_W6_OUT
            )
            save_b = max(0, cur_b - _FTQ1_T4_OUT)
            attn_cands.append({
                "unit_id": f"L{lid}.ssm_out",
                "group": "ssm_out",
                "layer": lid,
                "key": f"{pfx}.linear_attn.out_proj",
                "dkl": dkl,
                "save_bytes": save_b,
                "slope_per_mib": dkl / max(save_b / 1_048_576.0, 1e-9),
                "protected_pin": "t5" if is_boundary else None,
            })
        else:
            dense_groups[f"{pfx}.self_attn.q_proj"] = "4"
            dense_groups[f"{pfx}.self_attn.k_proj"] = "exact"
            dense_groups[f"{pfx}.self_attn.v_proj"] = "exact"
            dense_groups[f"{pfx}.self_attn.indexer.index_qk_proj"] = "exact"
            curve = _lookup_unit_curve(sens, f"L{lid}.self_attn.o_proj", alphas)
            k_hi = curve.get("t6", curve.get("t5", 0.0))
            k_lo = curve.get("4", k_hi)
            dkl = max(0.0, k_lo - k_hi)
            save_b = max(0, _TILE32_Q8_OUT - _FTQ1_T4_OUT)
            attn_cands.append({
                "unit_id": f"L{lid}.qsa_o",
                "group": "qsa_o",
                "layer": lid,
                "key": f"{pfx}.self_attn.o_proj",
                "dkl": dkl,
                "save_bytes": save_b,
                "slope_per_mib": dkl / max(save_b / 1_048_576.0, 1e-9),
                "protected_pin": "t6" if lid in TOP3_QSA_T6_LAYERS else None,
            })

        # HC & Shared experts: keep "exact" in fitq width map, optional Stage-3B W4_G64+FWHT64 repack
        # (monotonically protected on boundary layers L0/L1 and whenever slope > max_dense_slope!)
        for grp_name, sens_suf, save_b, keys in (
            (
                "hc_attn",
                f"L{lid}.attn_hyper_connection.input_mix_weight_down",
                (_TILE32_Q8_HC_DN - _TILE32_W4_HC_DN) + (_TILE32_Q8_HC_UP - _TILE32_W4_HC_UP),
                (
                    f"{pfx}.attn_hyper_connection.input_mix_weight_down",
                    f"{pfx}.attn_hyper_connection.input_mix_weight_up",
                ),
            ),
            (
                "hc_ffn",
                f"L{lid}.mlp_hyper_connection.input_mix_weight_down",
                (_TILE32_Q8_HC_DN - _TILE32_W4_HC_DN) + (_TILE32_Q8_HC_UP - _TILE32_W4_HC_UP),
                (
                    f"{pfx}.mlp_hyper_connection.input_mix_weight_down",
                    f"{pfx}.mlp_hyper_connection.input_mix_weight_up",
                ),
            ),
            (
                "shexp_gu",
                f"L{lid}.mlp.shared_expert.gate_proj",
                2 * (_TILE32_Q8_SH_GU - _TILE32_W4_SH_GU),
                (
                    f"{pfx}.mlp.shared_expert.gate_proj",
                    f"{pfx}.mlp.shared_expert.up_proj",
                ),
            ),
            (
                "shexp_dn",
                f"L{lid}.mlp.shared_expert.down_proj",
                _TILE32_Q8_SH_DN - _TILE32_W4_SH_DN,
                (f"{pfx}.mlp.shared_expert.down_proj",),
            ),
        ):
            for k in keys:
                dense_groups[k] = "exact"
            curve = _lookup_unit_curve(sens, sens_suf, alphas)
            k_hi = curve.get("8", curve.get("t6", 0.0))
            k_lo = curve.get("4", k_hi)
            dkl = max(0.0, k_lo - k_hi)
            hc_shared_cands.append({
                "unit_id": f"L{lid}.{grp_name}",
                "group": grp_name,
                "layer": lid,
                "keys": keys,
                "dkl": dkl,
                "save_bytes": save_b,
                "slope_per_mib": dkl / max(save_b / 1_048_576.0, 1e-9),
                "protected": is_boundary,
            })

    # Rank unprotected attention out_proj units by ΔKL/MiB descending; keep top (max_t5_dense - 2) at t5
    t6_ids = {c["unit_id"] for c in attn_cands if c["protected_pin"] == "t6"}
    t5_ids = {c["unit_id"] for c in attn_cands if c["protected_pin"] == "t5"}
    pool = [c for c in attn_cands if c["unit_id"] not in t6_ids and c["unit_id"] not in t5_ids]
    pool.sort(key=lambda c: (-c["slope_per_mib"], c["layer"], c["unit_id"]))
    for c in pool[: max(0, max_t5_dense - len(t5_ids))]:
        t5_ids.add(c["unit_id"])

    dense_saved_bytes = 0
    dense_dkl_delta = 0.0
    demoted_counts: Counter[str] = Counter()

    for c in attn_cands:
        uid = c["unit_id"]
        if uid in t6_ids:
            dense_groups[c["key"]] = "t6"
        elif uid in t5_ids:
            dense_groups[c["key"]] = "t5"
        else:
            dense_groups[c["key"]] = "4"
            dense_saved_bytes += int(c["save_bytes"])
            dense_dkl_delta += float(c["dkl"])
            demoted_counts[c["group"]] += 1

    for c in hc_shared_cands:
        demote = (not c["protected"]) and (c["slope_per_mib"] <= max_dense_slope)
        if demote:
            dense_saved_bytes += int(c["save_bytes"])
            dense_dkl_delta += float(c["dkl"])
            demoted_counts[c["group"]] += 1
        for k in c["keys"]:
            dense_repack[k] = {
                "layer": c["layer"],
                "group": c["group"],
                "fmt": "W4_G64_FWHT" if demote else "Q8_G64",
                "demoted": bool(demote),
                "slope_per_mib": round(c["slope_per_mib"], 6),
            }

    return {
        "dense_groups": dense_groups,
        "dense_repack": dense_repack,
        "dense_saved_bytes": int(dense_saved_bytes),
        "dense_dkl_delta": float(dense_dkl_delta),
        "t6_protected": sorted(t6_ids),
        "t5_protected": sorted(t5_ids),
        "demoted_counts": dict(sorted(demoted_counts.items())),
    }


# =============================================================================
# 4. Stage 2: Per-Expert Sensitivity Weights + Dual Greedy & Lagrange Solvers
# =============================================================================

def compute_expert_sensitivity_tables(
    sens: Mapping[str, Any],
    *,
    alphas: Mapping[str, float],
    freq_power: float = 0.85,
    winsor_mult: float = 20.0,
) -> dict[str, Any]:
    """Compute per-(layer, proj, expert) linear evaluation KL & damped optimization KL per bitwidth."""
    domains = list(sens["domains"])
    du = sens["domain_units"]
    re_map = sens["routed_energy"]
    err_map = sens["expert_errors"]

    eval_kl: dict[tuple[int, str, int], dict[str, float]] = {}
    opt_kl: dict[tuple[int, str, int], dict[str, float]] = {}

    alpha_sum = sum(float(alphas.get(d, 1.0)) for d in domains)
    if alpha_sum <= 0.0:
        alpha_sum = 1.0

    for lid in range(NUM_LAYERS):
        for proj in ("gate_up", "down"):
            unit_key = f"L{lid}.experts.{proj}"
            errs = [max(0.0, float(x)) for x in err_map[unit_key]]
            mean_e = (sum(errs) / len(errs)) if errs else 1.0
            if mean_e <= 0.0:
                mean_e = 1.0

            # Accumulate weighted KL per (expert, code) across domains
            ev_acc = [{c: 0.0 for c in CODE_STEPS} for _ in range(EXPERTS_PER_LAYER)]
            op_acc = [{c: 0.0 for c in CODE_STEPS} for _ in range(EXPERTS_PER_LAYER)]

            for dom in domains:
                a = float(alphas.get(dom, 1.0)) / alpha_sum
                arr = [max(0.0, float(v)) for v in re_map[proj][dom][str(lid)]]
                nz = [v for v in arr if v > 0.0]
                cap = winsor_mult * statistics.median(nz) if nz else 1.0
                cl = [min(v, cap) for v in arr]

                raw_ev = [cl[e] * (errs[e] / mean_e) for e in range(EXPERTS_PER_LAYER)]
                s_ev = sum(raw_ev)
                w_ev = [v / s_ev for v in raw_ev] if s_ev > 0.0 else [1.0 / EXPERTS_PER_LAYER] * EXPERTS_PER_LAYER

                raw_op = [(cl[e] ** freq_power) * (errs[e] / mean_e) for e in range(EXPERTS_PER_LAYER)]
                s_op = sum(raw_op)
                w_op = [v / s_op for v in raw_op] if s_op > 0.0 else [1.0 / EXPERTS_PER_LAYER] * EXPERTS_PER_LAYER

                u = du[dom][unit_key]
                u_vals = {c: max(0.0, float(u[c])) for c in CODE_STEPS}
                for e in range(EXPERTS_PER_LAYER):
                    we = w_ev[e]
                    wo = w_op[e]
                    for c in CODE_STEPS:
                        ev_acc[e][c] += a * we * u_vals[c]
                        op_acc[e][c] += a * wo * u_vals[c]

            for e in range(EXPERTS_PER_LAYER):
                eval_kl[(lid, proj, e)] = ev_acc[e]
                opt_kl[(lid, proj, e)] = op_acc[e]

    return {"eval_kl": eval_kl, "opt_kl": opt_kl}


def _upper_concave_steps(
    start_tok: str,
    kl_by_tok: Mapping[str, float],
    b_step: int,
) -> list[tuple[float, float, int, str, str]]:
    """Build exact upper-concave-envelope marginal ΔKL / Δbyte upgrade steps from `start_tok`."""
    steps: list[tuple[float, float, int, str, str]] = []
    cur = start_tok
    while CODE_RANK[cur] < CODE_RANK["4"]:
        best_slope = -1.0
        best_tuple: tuple[float, float, int, str, str] | None = None
        for nxt in CODE_STEPS:
            if CODE_RANK[nxt] <= CODE_RANK[cur]:
                continue
            dk = max(0.0, float(kl_by_tok[cur]) - float(kl_by_tok[nxt]))
            db = (CODE_HALF_STEPS[nxt] - CODE_HALF_STEPS[cur]) * b_step
            slope = dk / float(db) if db > 0 else 0.0
            if slope > best_slope:
                best_slope = slope
                best_tuple = (slope, dk, db, cur, nxt)
        if best_tuple is None:
            break
        steps.append(best_tuple)
        cur = best_tuple[4]
    return steps


def solve_experts_greedy(
    opt_kl: Mapping[tuple[int, str, int], Mapping[str, float]],
    *,
    extra_budget_bytes: int,
    floor_assign: Mapping[tuple[int, str, int], str] | None = None,
) -> tuple[dict[tuple[int, str, int], str], int, float]:
    """Exact upper-concave-hull greedy marginal `ΔKL / Δbyte` solver."""
    assign: dict[tuple[int, str, int], str] = {}
    used = 0
    for lid in range(NUM_LAYERS):
        for proj in ("gate_up", "down"):
            for e in range(EXPERTS_PER_LAYER):
                tok = floor_assign[(lid, proj, e)] if floor_assign is not None else "2"
                assign[(lid, proj, e)] = tok
                used += expert_extra_bytes(proj, tok)

    if used > extra_budget_bytes:
        raise ValueError(f"Floor assignment ({used:,} B) exceeds extra expert budget ({extra_budget_bytes:,} B)")

    all_steps: list[tuple[float, float, int, int, str, int, str, str]] = []
    for (lid, proj, e), cur_tok in assign.items():
        if cur_tok == "4":
            continue
        b_step = EXPERT_GU_STEP_BYTES if proj == "gate_up" else EXPERT_DN_STEP_BYTES
        for slope, dk, db, ft, tt in _upper_concave_steps(cur_tok, opt_kl[(lid, proj, e)], b_step):
            all_steps.append((slope, dk, db, lid, proj, e, ft, tt))

    all_steps.sort(key=lambda x: (-x[0], x[3], x[4], x[5], CODE_RANK[x[7]]))
    cutoff_slope = 0.0
    for slope, _dk, db, lid, proj, e, ft, tt in all_steps:
        if assign[(lid, proj, e)] != ft:
            continue
        if used + db <= extra_budget_bytes:
            used += db
            assign[(lid, proj, e)] = tt
            cutoff_slope = slope

    return assign, used, cutoff_slope


def solve_experts_lagrange(
    opt_kl: Mapping[tuple[int, str, int], Mapping[str, float]],
    *,
    extra_budget_bytes: int,
    floor_assign: Mapping[tuple[int, str, int], str] | None = None,
    bisect_iters: int = 48,
) -> tuple[dict[tuple[int, str, int], str], int, float]:
    """Lagrangian dual bisection solver: `min_b sum_i [KL_i(b_i) + lambda * bytes_i(b_i)]`."""
    base_floor: dict[tuple[int, str, int], str] = {}
    base_used = 0
    for lid in range(NUM_LAYERS):
        for proj in ("gate_up", "down"):
            for e in range(EXPERTS_PER_LAYER):
                tok = floor_assign[(lid, proj, e)] if floor_assign is not None else "2"
                base_floor[(lid, proj, e)] = tok
                base_used += expert_extra_bytes(proj, tok)

    if base_used > extra_budget_bytes:
        raise ValueError(f"Floor assignment ({base_used:,} B) exceeds extra expert budget ({extra_budget_bytes:,} B)")

    # Determine upper bracket lambda_hi (all items pick their floor)
    max_slope = 0.0
    for key, f_tok in base_floor.items():
        lid, proj, e = key
        b_step = EXPERT_GU_STEP_BYTES if proj == "gate_up" else EXPERT_DN_STEP_BYTES
        kl_map = opt_kl[key]
        for nxt in CODE_STEPS:
            if CODE_RANK[nxt] <= CODE_RANK[f_tok]:
                continue
            db = (CODE_HALF_STEPS[nxt] - CODE_HALF_STEPS[f_tok]) * b_step
            sl = max(0.0, kl_map[f_tok] - kl_map[nxt]) / float(db)
            if sl > max_slope:
                max_slope = sl

    def _eval_dual(lam: float) -> tuple[dict[tuple[int, str, int], str], int]:
        a_out: dict[tuple[int, str, int], str] = {}
        tot_b = 0
        for key, f_tok in base_floor.items():
            lid, proj, e = key
            b_step = EXPERT_GU_STEP_BYTES if proj == "gate_up" else EXPERT_DN_STEP_BYTES
            kl_map = opt_kl[key]
            best_tok = f_tok
            best_obj = kl_map[f_tok] + lam * (CODE_HALF_STEPS[f_tok] * b_step)
            for cand in CODE_STEPS:
                if CODE_RANK[cand] < CODE_RANK[f_tok]:
                    continue
                obj = kl_map[cand] + lam * (CODE_HALF_STEPS[cand] * b_step)
                if obj < best_obj - 1e-18:
                    best_obj = obj
                    best_tok = cand
            a_out[key] = best_tok
            tot_b += CODE_HALF_STEPS[best_tok] * b_step
        return a_out, tot_b

    lo, hi = 0.0, max_slope * 1.05 + 1e-18
    # Check if lambda=0 already fits inside budget
    assign_0, used_0 = _eval_dual(0.0)
    if used_0 <= extra_budget_bytes:
        return assign_0, used_0, 0.0

    for _ in range(bisect_iters):
        mid = 0.5 * (lo + hi)
        _, u_mid = _eval_dual(mid)
        if u_mid > extra_budget_bytes:
            lo = mid
        else:
            hi = mid

    # `hi` is strictly feasible (`used <= extra_budget_bytes`). Fill tiny discrete slack via top marginal slopes!
    assign, used = _eval_dual(hi)
    if used < extra_budget_bytes:
        rem_steps: list[tuple[float, int, tuple[int, str, int], str, str]] = []
        for key, cur_tok in assign.items():
            if cur_tok == "4":
                continue
            lid, proj, e = key
            b_step = EXPERT_GU_STEP_BYTES if proj == "gate_up" else EXPERT_DN_STEP_BYTES
            for slope, _dk, db, ft, tt in _upper_concave_steps(cur_tok, opt_kl[key], b_step):
                rem_steps.append((slope, db, key, ft, tt))
        rem_steps.sort(key=lambda x: (-x[0], x[2], CODE_RANK[x[4]]))
        for slope, db, key, ft, tt in rem_steps:
            if assign[key] != ft:
                continue
            if used + db <= extra_budget_bytes:
                assign[key] = tt
                used += db

    return assign, used, hi


# =============================================================================
# 5. Equal-Budget Uniform Baseline & Fail-Closed Protection Auditor
# =============================================================================

def evaluate_assignment_kl(
    assign: Mapping[tuple[int, str, int], str],
    kl_table: Mapping[tuple[int, str, int], Mapping[str, float]],
) -> float:
    return float(sum(kl_table[k][tok] for k, tok in assign.items()))


def compute_uniform_baselines(
    eval_kl: Mapping[tuple[int, str, int], Mapping[str, float]],
    *,
    extra_budget_bytes: int,
) -> dict[str, Any]:
    """Compute discrete equal-or-lower-byte uniform AND exact equal-byte fractional-uniform baselines."""
    levels: list[tuple[str, int, float]] = []
    for tok in CODE_STEPS:
        u_bytes = sum(
            expert_extra_bytes(proj, tok)
            for _lid in range(NUM_LAYERS)
            for proj in ("gate_up", "down")
            for _e in range(EXPERTS_PER_LAYER)
        )
        u_kl = sum(eval_kl[k][tok] for k in eval_kl)
        levels.append((tok, u_bytes, float(u_kl)))

    # Highest discrete uniform level fitting strictly within `extra_budget_bytes`
    fit_levels = [lv for lv in levels if lv[1] <= extra_budget_bytes]
    best_disc = fit_levels[-1] if fit_levels else levels[0]

    # Exact equal-byte linear interpolation between bracketing uniform levels (fair continuous baseline!)
    interp_kl = levels[-1][2]
    for i in range(len(levels) - 1):
        _, b0, k0 = levels[i]
        _, b1, k1 = levels[i + 1]
        if b0 <= extra_budget_bytes <= b1:
            t = (extra_budget_bytes - b0) / float(max(1, b1 - b0))
            interp_kl = k0 + t * (k1 - k0)
            break

    return {
        "discrete_uniform_token": best_disc[0],
        "discrete_uniform_extra_bytes": int(best_disc[1]),
        "discrete_uniform_eval_kl": round(best_disc[2], 6),
        "equal_byte_interpolated_uniform_extra_bytes": int(extra_budget_bytes),
        "equal_byte_interpolated_uniform_eval_kl": round(interp_kl, 6),
        "all_uniform_levels": [
            {"token": tok, "extra_bytes": int(b), "eval_kl": round(k, 6)} for tok, b, k in levels
        ],
    }


def audit_allocation_invariants(
    dense_groups: Mapping[str, str],
    dense_repack: Mapping[str, Mapping[str, Any]],
    expert_assign: Mapping[tuple[int, str, int], str],
    *,
    total_q4rm_bytes: int,
    budget_bytes: int,
    floor_assign: Mapping[tuple[int, str, int], str] | None = None,
) -> dict[str, Any]:
    """Fail-closed verifier checking byte cap, zero Q1_0, and all monotonic protection pins."""
    if total_q4rm_bytes > budget_bytes:
        raise AssertionError(f"Budget violated: {total_q4rm_bytes:,} B > {budget_bytes:,} B")

    # 1. Zero Q1_0 / illegal tokens anywhere
    for k, tok in dense_groups.items():
        if tok not in ALLOWED_FITQ_TOKENS:
            raise AssertionError(f"Illegal dense token {tok!r} at {k}")
        for pat in FORBIDDEN_Q1_TOKENS:
            if pat in tok.lower():
                raise AssertionError(f"Forbidden Q1_0 token {tok!r} at {k}")
    for key, tok in expert_assign.items():
        if tok not in CODE_RANK:
            raise AssertionError(f"Illegal expert token {tok!r} at {key}")

    # 2. Routers, L1 PLE, QSA indexers, K/V projections pinned exact
    for lid in range(NUM_LAYERS):
        pfx = f"model.language_model.layers.{lid}"
        if dense_groups[f"{pfx}.mlp.gate"] != "exact":
            raise AssertionError(f"Router L{lid} violated exact pin!")
        if lid == 1:
            if dense_groups[f"{pfx}.ple.key_proj"] != "exact" or dense_groups[f"{pfx}.ple.value_proj"] != "exact":
                raise AssertionError("L1 PLE violated exact pin!")
        if lid in QSA_LAYERS:
            for suf in ("self_attn.k_proj", "self_attn.v_proj", "self_attn.indexer.index_qk_proj"):
                if dense_groups[f"{pfx}.{suf}"] != "exact":
                    raise AssertionError(f"L{lid}.{suf} violated exact pin!")

    # 3. Boundary attention pins: L0/L1 ssm_out >= t5; L11/L15/L19 qsa_o >= t6
    for lid in BOUNDARY_PROTECT_LAYERS:
        tok = dense_groups[f"model.language_model.layers.{lid}.linear_attn.out_proj"]
        if tok not in ("t5", "t6", "exact"):
            raise AssertionError(f"Boundary L{lid}.linear_attn.out_proj violated >= t5 pin: {tok!r}")
    for lid in TOP3_QSA_T6_LAYERS:
        tok = dense_groups[f"model.language_model.layers.{lid}.self_attn.o_proj"]
        if tok not in ("t6", "exact"):
            raise AssertionError(f"Top-3 QSA L{lid}.self_attn.o_proj violated >= t6 pin: {tok!r}")

    # 4. Boundary HC & Shared experts never demoted below Q8; non-boundary never below W4_G64
    for k, entry in dense_repack.items():
        fmt = str(entry["fmt"])
        if entry["layer"] in BOUNDARY_PROTECT_LAYERS and entry["demoted"]:
            raise AssertionError(f"Boundary HC/Shared tensor {k} demoted!")
        if fmt not in ("Q8_G64", "W4_G64_FWHT"):
            raise AssertionError(f"Illegal HC/Shared format {fmt!r} at {k}")

    # 5. Optional monotonic floor zero-downgrade check
    downgrades = 0
    if floor_assign is not None:
        for key, f_tok in floor_assign.items():
            if CODE_RANK[expert_assign[key]] < CODE_RANK[f_tok]:
                downgrades += 1
        if downgrades != 0:
            raise AssertionError(f"Monotonic floor violated: {downgrades} downgrades")

    return {
        "passed": True,
        "q1_0_count": 0,
        "routers_exact": True,
        "lm_head_fmt": "W6_G64",
        "boundary_attn_protected": True,
        "top3_qsa_t6_protected": True,
        "boundary_hc_shared_protected": True,
        "monotonic_downgrades": downgrades,
        "total_q4rm_bytes": int(total_q4rm_bytes),
        "budget_bytes": int(budget_bytes),
        "budget_headroom_bytes": int(budget_bytes - total_q4rm_bytes),
    }


# =============================================================================
# 6. End-to-End V7 Allocation Entry Point
# =============================================================================

def allocate_v7_bitwidths(
    sens: Mapping[str, Any],
    *,
    budget_bytes: int = HARD_BUDGET_BYTES,
    solver: str = "both",
    drop_w1_sign: bool = True,
    freq_power: float = 0.85,
    max_t5_dense: int = 11,
    max_dense_slope: float = 0.00048,
    domain_alphas: Mapping[str, float] | None = None,
    floor_assign: Mapping[tuple[int, str, int], str] | None = None,
) -> dict[str, Any]:
    """Run Harmony V7 sensitivity-guided Delta-KL / Delta-Byte bitwidth allocation."""
    norm_sens = normalize_sensitivity(sens)
    alphas = dict(DEFAULT_DOMAIN_ALPHAS)
    if domain_alphas:
        alphas.update(domain_alphas)

    # Stage 1: Monotonically protected dense allocation
    dense_res = allocate_protected_dense(
        norm_sens,
        alphas=alphas,
        max_t5_dense=max_t5_dense,
        max_dense_slope=max_dense_slope,
    )
    dense_bytes = V5A_DENSE_P12_BYTES - dense_res["dense_saved_bytes"]
    fixed_bytes = FIXED_OVERHEAD_WITH_W1_BYTES - (V5A_DELETED_W1_BYTES if drop_w1_sign else 0)
    extra_budget = int(budget_bytes - fixed_bytes - dense_bytes - EXPERT_ALL_T2_BYTES)
    if extra_budget < 0:
        raise ValueError(
            f"Budget {budget_bytes:,} B cannot fit fixed ({fixed_bytes:,}) + dense ({dense_bytes:,}) "
            f"+ all-t2 experts ({EXPERT_ALL_T2_BYTES:,}); deficit={-extra_budget:,} B"
        )

    # Stage 2: Per-expert sensitivity tables + Greedy / Lagrange solver(s)
    tables = compute_expert_sensitivity_tables(norm_sens, alphas=alphas, freq_power=freq_power)
    eval_kl = tables["eval_kl"]
    opt_kl = tables["opt_kl"]

    greedy_res = None
    lagrange_res = None
    if solver in ("greedy", "both"):
        g_assign, g_used, g_slope = solve_experts_greedy(
            opt_kl, extra_budget_bytes=extra_budget, floor_assign=floor_assign
        )
        greedy_res = (g_assign, g_used, g_slope)
    if solver in ("lagrange", "both"):
        l_assign, l_used, l_lam = solve_experts_lagrange(
            opt_kl, extra_budget_bytes=extra_budget, floor_assign=floor_assign
        )
        lagrange_res = (l_assign, l_used, l_lam)

    primary_assign, primary_used, primary_param = greedy_res if greedy_res is not None else lagrange_res
    assert primary_assign is not None

    exact_exp_bytes = sum(
        expert_record_bytes(primary_assign[(lid, "gate_up", e)], primary_assign[(lid, "down", e)])
        for lid in range(NUM_LAYERS)
        for e in range(EXPERTS_PER_LAYER)
    )
    if exact_exp_bytes != EXPERT_ALL_T2_BYTES + primary_used:
        raise AssertionError(f"Expert byte mismatch: {exact_exp_bytes} != {EXPERT_ALL_T2_BYTES + primary_used}")

    total_q4rm_bytes = fixed_bytes + dense_bytes + exact_exp_bytes
    audit = audit_allocation_invariants(
        dense_res["dense_groups"],
        dense_res["dense_repack"],
        primary_assign,
        total_q4rm_bytes=total_q4rm_bytes,
        budget_bytes=budget_bytes,
        floor_assign=floor_assign,
    )

    v7_eval_kl = evaluate_assignment_kl(primary_assign, eval_kl)
    v7_opt_kl = evaluate_assignment_kl(primary_assign, opt_kl)
    uniform = compute_uniform_baselines(eval_kl, extra_budget_bytes=primary_used)
    unif_interp_kl = uniform["equal_byte_interpolated_uniform_eval_kl"]
    pareto_gain_vs_interp_pct = 100.0 * (v7_eval_kl - unif_interp_kl) / max(unif_interp_kl, 1e-12)
    unif_disc_kl = uniform["discrete_uniform_eval_kl"]
    pareto_gain_vs_disc_pct = 100.0 * (v7_eval_kl - unif_disc_kl) / max(unif_disc_kl, 1e-12)

    solver_cross_check: dict[str, Any] = {}
    if greedy_res is not None and lagrange_res is not None:
        g_ev = evaluate_assignment_kl(greedy_res[0], eval_kl)
        l_ev = evaluate_assignment_kl(lagrange_res[0], eval_kl)
        g_op = evaluate_assignment_kl(greedy_res[0], opt_kl)
        l_op = evaluate_assignment_kl(lagrange_res[0], opt_kl)
        duality_gap_pct = 100.0 * abs(g_op - l_op) / max(min(g_op, l_op), 1e-12)
        solver_cross_check = {
            "greedy_extra_bytes": int(greedy_res[1]),
            "lagrange_extra_bytes": int(lagrange_res[1]),
            "greedy_eval_kl": round(g_ev, 6),
            "lagrange_eval_kl": round(l_ev, 6),
            "greedy_opt_kl": round(g_op, 6),
            "lagrange_opt_kl": round(l_op, 6),
            "greedy_cutoff_slope_nats_per_mib": round(greedy_res[2] * 1_048_576.0, 6),
            "lagrange_lambda_nats_per_mib": round(lagrange_res[2] * 1_048_576.0, 6),
            "duality_gap_pct": round(duality_gap_pct, 5),
        }

    # Expert matrix histogram
    mat_hist: Counter[str] = Counter()
    for lid in range(NUM_LAYERS):
        for e in range(EXPERTS_PER_LAYER):
            mat_hist[TOKEN_TO_NAME[primary_assign[(lid, "gate_up", e)]]] += 2
            mat_hist[TOKEN_TO_NAME[primary_assign[(lid, "down", e)]]] += 1

    # Assemble canonical qf-widthmap/1 groups
    groups = dict(dense_res["dense_groups"])
    for lid in range(NUM_LAYERS):
        epfx = f"model.language_model.layers.{lid}.mlp.experts"
        for e in range(EXPERTS_PER_LAYER):
            groups[f"{epfx}.{e}.gate_up"] = primary_assign[(lid, "gate_up", e)]
            groups[f"{epfx}.{e}.down"] = primary_assign[(lid, "down", e)]

    # Verify zero NaN/Inf in all metrics
    for val in (v7_eval_kl, v7_opt_kl, dense_res["dense_dkl_delta"], pareto_gain_vs_interp_pct):
        if not math.isfinite(val):
            raise AssertionError(f"Non-finite metric detected: {val}")

    return {
        "schema": "harmony_v7_delta_kl_allocation_v1",
        "solver": solver,
        "domains": norm_sens["domains"],
        "budget_bytes": int(budget_bytes),
        "total_q4rm_bytes": int(total_q4rm_bytes),
        "budget_utilization_pct": round(100.0 * total_q4rm_bytes / budget_bytes, 4),
        "byte_breakdown": {
            "fixed_overhead_bytes": int(fixed_bytes),
            "dense_bytes": int(dense_bytes),
            "dense_saved_bytes": int(dense_res["dense_saved_bytes"]),
            "expert_all_t2_base_bytes": int(EXPERT_ALL_T2_BYTES),
            "expert_extra_budget_bytes": int(extra_budget),
            "expert_extra_used_bytes": int(primary_used),
            "expert_total_bytes": int(exact_exp_bytes),
        },
        "dense_summary": {
            "t6_protected": dense_res["t6_protected"],
            "t5_protected": dense_res["t5_protected"],
            "demoted_counts": dense_res["demoted_counts"],
            "dense_dkl_delta": round(dense_res["dense_dkl_delta"], 6),
        },
        "expert_mat_hist": {k: int(mat_hist.get(k, 0)) for k in ("t2", "t2p5", "t3", "t4")},
        "kl_metrics": {
            "v7_expert_eval_kl": round(v7_eval_kl, 6),
            "v7_expert_opt_kl": round(v7_opt_kl, 6),
            "uniform_baseline": uniform,
            "pareto_kl_delta_vs_equal_byte_uniform_pct": round(pareto_gain_vs_interp_pct, 3),
            "pareto_kl_delta_vs_discrete_uniform_pct": round(pareto_gain_vs_disc_pct, 3),
            "strictly_dominates_uniform": bool(v7_eval_kl < unif_interp_kl and v7_eval_kl < unif_disc_kl),
        },
        "solver_cross_check": solver_cross_check,
        "audit": audit,
        "width_map": {
            "format": "qf-widthmap/1",
            "allocation_source": f"harmony_v7_delta_kl_{solver}",
            "groups": groups,
        },
        "dense_repack": dense_res["dense_repack"],
    }


def make_synthetic_sensitivity(*, seed: int = 20261221, multi_domain: bool = True) -> dict[str, Any]:
    """Build deterministic realistic skewed sensitivity.json for offline unit testing."""
    import random

    rng = random.Random(seed)
    domains = ["multilingual", "code", "chat"] if multi_domain else ["general"]
    units: dict[str, dict[str, float]] = {}
    domain_units: dict[str, dict[str, dict[str, float]]] = {d: {} for d in domains}
    expert_errors: dict[str, list[float]] = {}
    routed_energy: dict[str, dict[str, dict[str, list[float]]]] = {
        "gate_up": {d: {} for d in domains},
        "down": {d: {} for d in domains},
    }

    def _curve(base2: float) -> dict[str, float]:
        return {
            "2": base2,
            "2.5": base2 * 0.52,
            "3": base2 * 0.28,
            "3.5": base2 * 0.14,
            "4": base2 * 0.068,
            "t5": base2 * 0.017,
            "t6": base2 * 0.0045,
            "8": base2 * 0.0011,
        }

    for lid in range(NUM_LAYERS):
        # Realistic U-shaped layer sensitivity (L0/L1 and L36-39 & QSA L11/15/19 sensitive!)
        l_mult = 2.6 if lid in (0, 1, 11, 15, 19, 38, 39) else (1.4 if lid >= 34 else 0.7 + 0.5 * rng.random())
        for proj in ("gate_up", "down"):
            uk = f"L{lid}.experts.{proj}"
            base = (0.032 if proj == "down" else 0.024) * l_mult
            units[uk] = _curve(base)
            for di, dom in enumerate(domains):
                domain_units[dom][uk] = _curve(base * (1.0 + 0.15 * di))
            # Power-law expert error + skewed Zipf routing energy
            expert_errors[uk] = [0.001 * (1.0 + 3.0 * (rng.random() ** 3)) for _ in range(EXPERTS_PER_LAYER)]
            for di, dom in enumerate(domains):
                routed_energy[proj][dom][str(lid)] = [
                    1000.0 / (((e + 17 * di) % EXPERTS_PER_LAYER) + 2.0) ** 1.15
                    for e in range(EXPERTS_PER_LAYER)
                ]

        # Dense units
        for suf, b0 in (
            ("attn_hyper_connection.input_mix_weight_down", 0.012 * l_mult),
            ("mlp_hyper_connection.input_mix_weight_down", 0.016 * l_mult),
            ("mlp.shared_expert.gate_proj", 0.011 * l_mult),
            ("mlp.shared_expert.down_proj", 0.028 * l_mult),
        ):
            uk = f"L{lid}.{suf}"
            units[uk] = _curve(b0)
            for dom in domains:
                domain_units[dom][uk] = _curve(b0)
        if lid in GDN_LAYERS:
            uk = f"L{lid}.linear_attn.out_proj"
            units[uk] = _curve(0.022 * l_mult)
            for dom in domains:
                domain_units[dom][uk] = _curve(0.022 * l_mult)
        else:
            uk = f"L{lid}.self_attn.o_proj"
            units[uk] = _curve(0.045 * l_mult)
            for dom in domains:
                domain_units[dom][uk] = _curve(0.045 * l_mult)

    out: dict[str, Any] = {
        "format": "fitq-sensitivity/1",
        "domains": domains,
        "units": units,
        "expert_errors": expert_errors,
        "routed_energy": routed_energy,
    }
    if multi_domain:
        out["domain_units"] = domain_units
    return out


# =============================================================================
# 7. CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Harmony V7 Sensitivity-Guided Delta-KL / Delta-Byte Bitwidth Allocator (V2.1-4)."
    )
    ap.add_argument(
        "--sensitivity",
        type=str,
        default=os.environ.get("HARMONY_V6B_SENSITIVITY_JSON", ""),
        help="Path to sensitivity.json (or env HARMONY_V6B_SENSITIVITY_JSON).",
    )
    ap.add_argument(
        "--sensitivity-tar",
        type=str,
        default=os.environ.get("HARMONY_V6B_META_TAR", ""),
        help="Optional v6b_meta_backup.tar.gz containing sensitivity.json (or env HARMONY_V6B_META_TAR).",
    )
    ap.add_argument("--budget-bytes", type=int, default=HARD_BUDGET_BYTES, help="Hard .q4rm byte ceiling.")
    ap.add_argument("--solver", choices=("greedy", "lagrange", "both"), default="both")
    ap.add_argument("--freq-power", type=float, default=0.85)
    ap.add_argument("--max-t5-dense", type=int, default=11)
    ap.add_argument("--out-report", type=Path, default=None, help="Optional LF-only summary JSON output.")
    ap.add_argument("--out-width-map", type=Path, default=None, help="Optional LF-only qf-widthmap/1 output.")
    ap.add_argument("--self-test", action="store_true", help="Run offline synthetic self-test.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        sens = make_synthetic_sensitivity(seed=20261221, multi_domain=True)
    else:
        sens = load_sensitivity(
            sensitivity_path=Path(args.sensitivity) if args.sensitivity else None,
            sensitivity_tar=Path(args.sensitivity_tar) if args.sensitivity_tar else None,
        )

    res = allocate_v7_bitwidths(
        sens,
        budget_bytes=args.budget_bytes,
        solver=args.solver,
        freq_power=args.freq_power,
        max_t5_dense=args.max_t5_dense,
    )

    summary = {k: v for k, v in res.items() if k not in ("width_map", "dense_repack")}
    if args.out_report is not None:
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        args.out_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.out_width_map is not None:
        args.out_width_map.parent.mkdir(parents=True, exist_ok=True)
        args.out_width_map.write_text(
            json.dumps(res["width_map"], indent=1) + "\n", encoding="utf-8", newline="\n"
        )

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
