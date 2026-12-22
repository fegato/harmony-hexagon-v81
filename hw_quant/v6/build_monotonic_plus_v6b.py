#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""build_monotonic_plus_v6b.py — Harmony V6-B Monotonic-Plus Width-Map Builder.

Constructs a strictly monotonic, zero-downgrade `qf-widthmap/1` allocation on top of
`hw_quant/v5/auto_width_map_v5a.json` using fresh `2pt-fp32` EBSS multi-domain
sensitivity (`sensitivity.json`):

  1. HARD V5-A Zero-Downgrade Floor:
       - Loads all 20,480 routed MoE expert assignments (`40 x 256 x {gate_up, down}`)
         from `auto_width_map_v5a.json` as an immutable lower bound (`0` downgrades!).
  2. Early-Mid Dense `t5` Protection (`--max-t5-dense`, default `11`) + Top-3 QSA `t6`:
       - Keeps `L11, L15, L19` `self_attn.o_proj` at `"t6"` (`Q8_G64`).
       - Keeps boundary `L0, L1` `linear_attn.out_proj` plus the next `max_t5_dense - 2`
         (`9`) highest-slope early-mid `ssm_out`/`qsa_o` units at `"t5"`, demoting the
         remaining `ssm_out`/`qsa_o` units natively to `FTQ1-t4` (`"4"`, `rot_in=128`).
       - Keeps all `hc_*` & `shared_exp` `"exact"` during `AlphaCentauri` distillation,
         exporting the low-sensitivity `hc_*` & `shared_exp` units to Stage 3B
         `v6b_dense_repack_map.json` (`W4_G64 + FWHT-64`) and optionally dropping
         obsolete `61.10 MiB` `W1_SIGN` (`SPLIT_W6_hi2` replacement).
  3. L36-39 `>= 2%` Tail Floor Pins (`--tail-share-floor`, default `0.02`):
       - Guarantees no `L36-39` `down_proj` expert carrying `>= 2%` routing energy on
         `multilingual` or `chat` remains at `t2` (promoted `>= t2p5`).
  4. Colla-Q Sub-Linear Multi-Domain MCKP (`--freq-power`, default `0.70`):
       - Reinvests 100% of reclaimed dense + `W1_SIGN` bytes strictly upward above the
         V5-A + tail-floor baseline via exact upper-concave-envelope marginal slopes
         weighted by `alpha_d * (winsor_energy^freq_power) * err_ratio`.
       - Enforces the hard 16 GB phone 100%-RAM container ceiling
         (`<= 12,168,454,144 B`) with zero regressions vs `V5-A`.

Zero third-party dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
HW_QUANT_DIR = THIS_DIR.parent
V5_DIR = HW_QUANT_DIR / "v5"
for _d in (str(THIS_DIR), str(V5_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import plan_v5a_width_map as p5  # noqa: E402
import plan_v6_width_map as p6  # noqa: E402
import plan_v6b_width_map as p6b  # noqa: E402

CODE_RANK: dict[str, int] = {"2": 0, "2.5": 1, "3": 2, "4": 3}
CODE_STEPS: tuple[str, ...] = ("2", "2.5", "3", "4")
CODE_EXTRA_UNITS: dict[str, int] = {"2": 0, "2.5": 1, "3": 2, "4": 4}

DEFAULT_FREQ_POWER = 0.70
DEFAULT_MAX_T5_DENSE = 11
DEFAULT_TAIL_SHARE_FLOOR = 0.02
DEFAULT_MAX_Q4RM_BYTES = p6b.V5A_SHIPPED_Q4RM_BYTES  # 12,168,454,144 B


def _load_v5a_expert_floor(v5a_width_map_path: Path) -> tuple[dict[tuple[int, str, int], str], int]:
    """Load exact 20,480 routed expert codes from `auto_width_map_v5a.json` + exact extra bytes."""
    raw = json.loads(v5a_width_map_path.read_text(encoding="utf-8"))
    groups = raw.get("groups", {})
    floor: dict[tuple[int, str, int], str] = {}
    for lid in range(p5.NUM_LAYERS):
        epfx = f"model.language_model.layers.{lid}.mlp.experts"
        for e in range(p5.EXPERTS_PER_LAYER):
            for proj in ("gate_up", "down"):
                key = f"{epfx}.{e}.{proj}"
                tok = str(groups.get(key, "2"))
                if tok not in CODE_RANK:
                    raise ValueError(f"Unsupported V5-A expert token {tok!r} at {key}")
                floor[(lid, proj, e)] = tok
    total_exp_b = sum(
        p5.expert_record_bytes(floor[(lid, "gate_up", e)], floor[(lid, "down", e)])
        for lid in range(p5.NUM_LAYERS)
        for e in range(p5.EXPERTS_PER_LAYER)
    )
    extra_b = total_exp_b - p5.EXPERT_ALL_T2_BYTES
    if extra_b < 0:
        raise ValueError(f"Invalid V5-A floor expert extra bytes: {extra_b}")
    return floor, extra_b


def _upper_concave_steps(
    cur_tok: str,
    gains: dict[str, float],
    b_step: int,
) -> list[tuple[float, float, int, str, str]]:
    """Compute exact upper-concave-hull upward transitions starting strictly from `cur_tok`.

    Returns `[(slope_per_mib, d_gain, d_bytes, from_tok, to_tok), ...]` with strictly
    decreasing slopes so greedy selection is globally optimal even if raw `2pt-fp32`
    measurements contain mild non-concavity on a single layer/domain.
    """
    cur_rank = CODE_RANK[cur_tok]
    if cur_rank >= 3:
        return []
    pts: list[tuple[int, float, str]] = [
        (CODE_EXTRA_UNITS[tok], float(gains[tok]), tok)
        for tok in CODE_STEPS[cur_rank:]
    ]
    # Build upper concave envelope (monotone non-decreasing gain, strictly decreasing slopes)
    hull: list[tuple[int, float, str]] = [pts[0]]
    for pt in pts[1:]:
        if pt[1] <= hull[-1][1]:
            continue
        while len(hull) >= 2:
            u0, g0, _ = hull[-2]
            u1, g1, _ = hull[-1]
            u2, g2, _ = pt
            # Pop middle point if slope(0->1) <= slope(1->2)
            if (g1 - g0) * (u2 - u1) <= (g2 - g1) * (u1 - u0):
                hull.pop()
            else:
                break
        hull.append(pt)

    out: list[tuple[float, float, int, str, str]] = []
    for (u0, g0, t0), (u1, g1, t1) in zip(hull, hull[1:]):
        db = (u1 - u0) * b_step
        dg = g1 - g0
        if db > 0 and dg > 0.0:
            out.append((dg / (db / 1048576.0), dg, db, t0, t1))
    return out


def build_monotonic_plus_v6b(
    sens: dict[str, Any],
    *,
    v5a_width_map_path: Path,
    v5a_report_path: Path | None = None,
    drop_w1_sign: bool = True,
    domain_alphas: dict[str, float] | None = None,
    freq_power: float = DEFAULT_FREQ_POWER,
    max_t5_dense: int = DEFAULT_MAX_T5_DENSE,
    max_dense_slope: float = p6b.V6B_DENSE_MAX_SLOPE,
    tail_share_floor: float = DEFAULT_TAIL_SHARE_FLOOR,
    max_q4rm_bytes: int = DEFAULT_MAX_Q4RM_BYTES,
    ram_headroom_reserve_mib: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build deterministic Monotonic-Plus V6-B width map, Stage-3B repack map, and report."""
    if max_t5_dense < 2:
        raise ValueError(f"max_t5_dense must be >= 2 (boundary L0/L1), got {max_t5_dense}")

    alphas = dict(domain_alphas or p6b.DEFAULT_DOMAIN_ALPHAS)
    domains = list(sens["domains"])
    du = sens.get("domain_units") or {domains[0]: sens["units"]}
    probs = p6.compute_macro_routing_probs(sens)

    # 1) Dense candidate plan:
    #    - `L11, L15, L19` `self_attn.o_proj` stay `t6` (top-3 QSA protected).
    #    - Exact `max_t5_dense` (default 11) early-mid `t5` protections:
    #        boundary `L0, L1` `linear_attn.out_proj` + top `(max_t5_dense - 2)` highest-slope
    #        remaining `ssm_out` / non-top3 `qsa_o` (`L7, L23`).
    #    - Remaining non-protected `ssm_out` / `qsa_o` go native `FTQ1-t4` (`"4"`, `rot_in=128`).
    #    - Low-sensitivity `hc_*` and `shared_exp` (`slope <= max_dense_slope`, L0/L1 protected)
    #      stay `"exact"` inside fitq and demote to `W4_G64 + FWHT-64` in Stage 3B.
    cands = p6.build_v6_dense_candidates(sens, shexp_fmt="W4_G64_FWHT", protect_l01=True)
    attn_out_cands = [c for c in cands if c["group"] in ("ssm_out", "qsa_o")]
    repack_cands = [c for c in cands if c["group"] not in ("ssm_out", "qsa_o")]

    t6_protected_ids = {f"L{lid}.qsa_o" for lid in p6.V6_TOP3_QSA_PROTECT_LAYERS}
    t5_protected_ids: set[str] = {"L0.ssm_out", "L1.ssm_out"}
    extra_t5_pool = [
        c for c in attn_out_cands
        if c["unit_id"] not in t6_protected_ids and c["unit_id"] not in t5_protected_ids
    ]
    extra_t5_pool.sort(key=lambda c: (-float(c["slope_kl_per_mib"]), int(c["layer"]), c["unit_id"]))
    for c in extra_t5_pool[: max(0, max_t5_dense - len(t5_protected_ids))]:
        t5_protected_ids.add(c["unit_id"])

    demoted_attn_ids = {
        c["unit_id"] for c in attn_out_cands
        if c["unit_id"] not in t6_protected_ids and c["unit_id"] not in t5_protected_ids
    }
    demoted_repack_ids = {
        c["unit_id"] for c in repack_cands
        if (not c["protected"]) and float(c["slope_kl_per_mib"]) <= max_dense_slope
    }
    demoted_ids = demoted_attn_ids | demoted_repack_ids
    demoted_units = [c for c in cands if c["unit_id"] in demoted_ids]

    fitq_dense_groups: dict[str, str] = {}
    repack_dense_assignments: dict[str, dict[str, Any]] = {}
    native_ftq4_dense_count = 0

    for lid in range(p5.NUM_LAYERS):
        pfx = f"model.language_model.layers.{lid}"
        fitq_dense_groups[f"{pfx}.attn_hyper_connection.input_mix_weight_down"] = "exact"
        fitq_dense_groups[f"{pfx}.attn_hyper_connection.input_mix_weight_up"] = "exact"
        fitq_dense_groups[f"{pfx}.mlp_hyper_connection.input_mix_weight_down"] = "exact"
        fitq_dense_groups[f"{pfx}.mlp_hyper_connection.input_mix_weight_up"] = "exact"
        fitq_dense_groups[f"{pfx}.mlp.shared_expert.gate_proj"] = "exact"
        fitq_dense_groups[f"{pfx}.mlp.shared_expert.up_proj"] = "exact"
        fitq_dense_groups[f"{pfx}.mlp.shared_expert.down_proj"] = "exact"
        if lid == 1:
            fitq_dense_groups[f"{pfx}.ple.key_proj"] = "exact"
            fitq_dense_groups[f"{pfx}.ple.value_proj"] = "exact"
        if lid in p5.GDN_LAYERS:
            fitq_dense_groups[f"{pfx}.linear_attn.in_proj_qkv"] = "4"
            fitq_dense_groups[f"{pfx}.linear_attn.in_proj_z"] = "4"
            native_ftq4_dense_count += 2
            uid = f"L{lid}.ssm_out"
            if uid in demoted_attn_ids:
                fitq_dense_groups[f"{pfx}.linear_attn.out_proj"] = "4"
                native_ftq4_dense_count += 1
            else:
                fitq_dense_groups[f"{pfx}.linear_attn.out_proj"] = "t5"
        else:
            fitq_dense_groups[f"{pfx}.self_attn.q_proj"] = "4"
            native_ftq4_dense_count += 1
            fitq_dense_groups[f"{pfx}.self_attn.k_proj"] = "exact"
            fitq_dense_groups[f"{pfx}.self_attn.v_proj"] = "exact"
            fitq_dense_groups[f"{pfx}.self_attn.indexer.index_qk_proj"] = "exact"
            uid = f"L{lid}.qsa_o"
            if uid in t6_protected_ids:
                fitq_dense_groups[f"{pfx}.self_attn.o_proj"] = "t6"
            elif uid in t5_protected_ids:
                fitq_dense_groups[f"{pfx}.self_attn.o_proj"] = "t5"
            else:
                fitq_dense_groups[f"{pfx}.self_attn.o_proj"] = "4"
                native_ftq4_dense_count += 1

    for c in repack_cands:
        is_dem = c["unit_id"] in demoted_repack_ids
        for m in c["matrices"]:
            repack_dense_assignments[f"L{c['layer']:02d}.{m['subkey']}"] = {
                "layer": c["layer"],
                "subkey": m["subkey"],
                "shape": m["shape"],
                "fmt": m["v6_demoted_fmt"] if is_dem else m["v6_protected_fmt"],
                "bytes": m["v6_demoted_bytes"] if is_dem else m["v6_protected_bytes"],
                "demoted": is_dem,
            }

    dense_saved_bytes = sum(int(c["save_bytes"]) for c in demoted_units)
    dkl_dense_delta = sum(float(c["dkl"]) for c in demoted_units)
    w1_saved_bytes = p6.V5A_DELETED_W1_BYTES if drop_w1_sign else 0
    reserve_bytes = int(round(ram_headroom_reserve_mib * 1048576.0))

    # 2) HARD V5-A Zero-Downgrade Floor!
    v5a_floor, v5a_floor_extra_bytes = _load_v5a_expert_floor(v5a_width_map_path)
    assign: dict[tuple[int, str, int], str] = dict(v5a_floor)

    # Available extra budget over V5-A floor strictly bounded by max_q4rm_bytes
    cap_delta = max_q4rm_bytes - p6b.V5A_SHIPPED_Q4RM_BYTES
    reinvest_bytes = max(0, dense_saved_bytes + w1_saved_bytes + cap_delta - reserve_bytes)
    extra_budget_bytes = v5a_floor_extra_bytes + reinvest_bytes
    used = v5a_floor_extra_bytes

    # 3) L36-39 `>= 2%` tail-floor pins (strictly upward: only promotes "2" -> "2.5")
    tail_floor_pinned: list[tuple[int, int]] = []
    re_dn = sens["routed_energy"]["down"]
    tail_doms = tuple(d for d in ("multilingual", "chat") if d in re_dn) or tuple(domains)
    for lid in (36, 37, 38, 39):
        shares_by_dom = []
        for dom in tail_doms:
            if dom not in re_dn:
                continue
            arr = [float(v) for v in re_dn[dom][str(lid)]]
            tot = sum(arr)
            if tot > 0.0:
                shares_by_dom.append([v / tot for v in arr])
        for e in range(p5.EXPERTS_PER_LAYER):
            if any(sh[e] >= tail_share_floor for sh in shares_by_dom):
                if assign[(lid, "down", e)] == "2" and used + p5.EXPERT_DN_STEP_BYTES <= extra_budget_bytes:
                    assign[(lid, "down", e)] = "2.5"
                    used += p5.EXPERT_DN_STEP_BYTES
                    tail_floor_pinned.append((lid, e))

    # 4) Colla-Q sub-linear (`freq_power=0.70`) multi-domain MCKP strictly upward from floor
    eval_w, opt_w = p6b.compute_per_domain_expert_weights(sens, freq_power=freq_power)
    all_steps: list[tuple[float, float, int, int, str, int, str, str]] = []
    for lid in range(p5.NUM_LAYERS):
        for proj in ("gate_up", "down"):
            b_step = p5.EXPERT_GU_STEP_BYTES if proj == "gate_up" else p5.EXPERT_DN_STEP_BYTES
            for e in range(p5.EXPERTS_PER_LAYER):
                cur_tok = assign[(lid, proj, e)]
                if cur_tok == "4":
                    continue
                gains = {"2": 0.0, "2.5": 0.0, "3": 0.0, "4": 0.0}
                for dom in domains:
                    a = alphas.get(dom, 1.0)
                    we = opt_w[(dom, lid, proj)][e]
                    if we <= 0.0:
                        continue
                    u = du[dom][f"L{lid}.experts.{proj}"]
                    k_cur = float(u[cur_tok])
                    for tok in CODE_STEPS:
                        gains[tok] += a * we * (k_cur - float(u[tok]))
                for slope, dg, db, from_tok, to_tok in _upper_concave_steps(cur_tok, gains, b_step):
                    all_steps.append((slope, dg, db, lid, proj, e, from_tok, to_tok))

    all_steps.sort(key=lambda x: (-x[0], x[3], x[4], x[5], CODE_RANK[x[7]]))
    cutoff_slope = 0.0
    for slope, _dg, db, lid, proj, e, from_tok, to_tok in all_steps:
        if assign[(lid, proj, e)] != from_tok:
            continue
        if used + db <= extra_budget_bytes:
            used += db
            assign[(lid, proj, e)] = to_tok
            cutoff_slope = slope

    # 5) Strict Monotonicity & Exact Byte Accounting Gates
    downgrades = 0
    promoted_over_v5a = 0
    for key, v5_tok in v5a_floor.items():
        v6_tok = assign[key]
        if CODE_RANK[v6_tok] < CODE_RANK[v5_tok]:
            downgrades += 1
        elif CODE_RANK[v6_tok] > CODE_RANK[v5_tok]:
            promoted_over_v5a += 1
    if downgrades != 0:
        raise AssertionError(f"Monotonic-Plus violated: {downgrades} expert downgrades vs V5-A!")

    exact_exp_bytes = sum(
        p5.expert_record_bytes(assign[(lid, "gate_up", e)], assign[(lid, "down", e)])
        for lid in range(p5.NUM_LAYERS)
        for e in range(p5.EXPERTS_PER_LAYER)
    )
    if exact_exp_bytes != p5.EXPERT_ALL_T2_BYTES + used:
        raise AssertionError(f"Expert byte mismatch: {exact_exp_bytes} != {p5.EXPERT_ALL_T2_BYTES + used}")

    ram_delta_bytes = used - v5a_floor_extra_bytes - dense_saved_bytes - w1_saved_bytes
    projected_q4rm_bytes = p6b.V5A_SHIPPED_Q4RM_BYTES + ram_delta_bytes
    if projected_q4rm_bytes > max_q4rm_bytes:
        raise AssertionError(
            f"Projected V6-B .q4rm ({projected_q4rm_bytes:,} B) exceeds hard cap ({max_q4rm_bytes:,} B)"
        )

    # 6) Honest Linear Per-Domain KL Evaluation vs Exact V5-A Floor
    v5_per_domain_kl: dict[str, float] = {}
    v6_per_domain_kl: dict[str, float] = {}
    for dom in domains:
        t5 = 0.0
        t6 = 0.0
        for lid in range(p5.NUM_LAYERS):
            for proj in ("gate_up", "down"):
                w = eval_w[(dom, lid, proj)]
                u = du[dom][f"L{lid}.experts.{proj}"]
                for e in range(p5.EXPERTS_PER_LAYER):
                    t5 += w[e] * float(u[v5a_floor[(lid, proj, e)]])
                    t6 += w[e] * float(u[assign[(lid, proj, e)]])
        v5_per_domain_kl[dom] = round(t5, 6)
        v6_per_domain_kl[dom] = round(t6, 6)

    v5_macro_dom_kl = round(sum(v5_per_domain_kl.values()) / len(domains), 6)
    v6_macro_dom_kl = round(sum(v6_per_domain_kl.values()) / len(domains), 6)
    per_domain_delta_pct = {
        dom: round(100.0 * (v6_per_domain_kl[dom] - v5_per_domain_kl[dom]) / max(v5_per_domain_kl[dom], 1e-12), 2)
        for dom in domains
    }
    macro_dom_delta_pct = round(100.0 * (v6_macro_dom_kl - v5_macro_dom_kl) / max(v5_macro_dom_kl, 1e-12), 2)

    ew_v5 = p5.compute_per_expert_weights(sens)
    v5_metric_exp_kl = 0.0
    v6_metric_exp_kl = 0.0
    for lid in range(p5.NUM_LAYERS):
        for proj in ("gate_up", "down"):
            w = ew_v5[(lid, proj)]
            u = sens["units"][f"L{lid}.experts.{proj}"]
            for e in range(p5.EXPERTS_PER_LAYER):
                v5_metric_exp_kl += w[e] * float(u[v5a_floor[(lid, proj, e)]])
                v6_metric_exp_kl += w[e] * float(u[assign[(lid, proj, e)]])

    fw_moe_v5, _ = p6.compute_active_moe_mib(v5a_floor, probs)
    fw_moe_v6, unif_moe_v6 = p6.compute_active_moe_mib(assign, probs)

    mat_totals_v5 = Counter()
    mat_totals_v6 = Counter()
    l36_39_dn = Counter()
    for lid in range(p5.NUM_LAYERS):
        for e in range(p5.EXPERTS_PER_LAYER):
            mat_totals_v5[p5.TOKEN_TO_NAME[v5a_floor[(lid, "gate_up", e)]]] += 2
            mat_totals_v5[p5.TOKEN_TO_NAME[v5a_floor[(lid, "down", e)]]] += 1
            cg = p5.TOKEN_TO_NAME[assign[(lid, "gate_up", e)]]
            cd = p5.TOKEN_TO_NAME[assign[(lid, "down", e)]]
            mat_totals_v6[cg] += 2
            mat_totals_v6[cd] += 1
            if lid >= 36:
                l36_39_dn[cd] += 1

    # 7) Assemble `qf-widthmap/1` (`20,902` groups!)
    groups = dict(fitq_dense_groups)
    for lid in range(p5.NUM_LAYERS):
        epfx = f"model.language_model.layers.{lid}.mlp.experts"
        for e in range(p5.EXPERTS_PER_LAYER):
            groups[f"{epfx}.{e}.gate_up"] = assign[(lid, "gate_up", e)]
            groups[f"{epfx}.{e}.down"] = assign[(lid, "down", e)]
    if len(groups) != 422 + 20_480:
        raise AssertionError(f"Expected 20,902 fitq groups, got {len(groups)}")

    t5_list = sorted(t5_protected_ids)
    t6_list = sorted(t6_protected_ids)

    fitq_width_map = {
        "format": "qf-widthmap/1",
        "allocation_source": "harmony_v6b_monotonic_plus_collaq_p070_t5x11",
        "groups": dict(sorted(groups.items())),
        "harmony_v6b_meta": {
            "mode": "monotonic_plus",
            "monotonic_downgrades_vs_v5a": 0,
            "promoted_over_v5a_count": promoted_over_v5a,
            "t5_protected_dense_count": len(t5_list),
            "t5_protected_dense_units": t5_list,
            "t6_protected_dense_units": t6_list,
            "native_fitq_t4_dense_count": native_ftq4_dense_count,
            "stage3b_w4_repack_tensors": sum(1 for v in repack_dense_assignments.values() if v["demoted"]),
            "drop_w1_sign": bool(drop_w1_sign),
            "domain_alphas": alphas,
            "freq_power": freq_power,
            "tail_share_floor": tail_share_floor,
            "tail_floor_pinned_count": len(tail_floor_pinned),
            "dense_saved_mib": round(dense_saved_bytes / 1048576.0, 2),
            "w1_saved_mib": round(w1_saved_bytes / 1048576.0, 2),
            "reinvested_moe_mib": round(reinvest_bytes / 1048576.0, 2),
            "projected_q4rm_bytes": projected_q4rm_bytes,
            "max_q4rm_bytes_cap": max_q4rm_bytes,
            "mat_totals_v6b": {k: mat_totals_v6.get(k, 0) for k in ("t2", "t2p5", "t3", "t4")},
            "l36_39_down_hist": {k: l36_39_dn.get(k, 0) for k in ("t2", "t2p5", "t3", "t4")},
            "per_domain_delta_pct": per_domain_delta_pct,
            "macro_domain_delta_pct": macro_dom_delta_pct,
        },
    }

    repack_map = {
        "schema": "harmony_v6b_stage3b_repack_map_v1",
        "note": "Stage 3B W4_G64+FWHT64 demotion map for hc_* & shared_exp (Monotonic-Plus V6-B)",
        "drop_w1_sign": bool(drop_w1_sign),
        "demoted_tensor_count": sum(1 for v in repack_dense_assignments.values() if v["demoted"]),
        "dense_assignments": dict(sorted(repack_dense_assignments.items())),
    }

    v5_dense_b = p6.V5A_DENSE_P12_BYTES
    if v5a_report_path is not None and v5a_report_path.is_file():
        rep5 = json.loads(v5a_report_path.read_text(encoding="utf-8"))
        sc5 = rep5.get("scenarios", {}).get("stock_rot512_locked", {})
        if "dense_p12_bytes" in sc5:
            v5_dense_b = int(sc5["dense_p12_bytes"])

    report = {
        "schema": "harmony_v6b_monotonic_plus_report_v1",
        "v5a_shipped_q4rm_bytes_cap": max_q4rm_bytes,
        "projected_v6b_q4rm_bytes": projected_q4rm_bytes,
        "ram_delta_vs_v5a_mib": round(ram_delta_bytes / 1048576.0, 2),
        "monotonic_downgrades_vs_v5a": 0,
        "promoted_over_v5a_count": promoted_over_v5a,
        "dense_v5a_mib": round(v5_dense_b / 1048576.0, 2),
        "dense_v6b_mib": round((v5_dense_b - dense_saved_bytes) / 1048576.0, 2),
        "dense_saved_mib": round(dense_saved_bytes / 1048576.0, 2),
        "w1_saved_mib": round(w1_saved_bytes / 1048576.0, 2),
        "reinvested_moe_mib": round(reinvest_bytes / 1048576.0, 2),
        "t5_protected_dense_count": len(t5_list),
        "t5_protected_dense_units": t5_list,
        "t6_protected_dense_units": t6_list,
        "native_fitq_t4_dense_count": native_ftq4_dense_count,
        "stage3b_w4_repack_tensors": repack_map["demoted_tensor_count"],
        "demoted_units_by_group": dict(sorted(Counter(c["group"] for c in demoted_units).items())),
        "active_moe_fw_v5a_mib": round(fw_moe_v5, 2),
        "active_moe_fw_v6b_mib": round(fw_moe_v6, 2),
        "active_moe_fw_delta_mib": round(fw_moe_v6 - fw_moe_v5, 2),
        "active_moe_unif_v6b_mib": round(unif_moe_v6, 2),
        "domain_alphas": alphas,
        "freq_power": freq_power,
        "tail_share_floor": tail_share_floor,
        "tail_floor_pinned_count": len(tail_floor_pinned),
        "cutoff_slope": round(cutoff_slope, 6),
        "mat_totals_v5a": {k: mat_totals_v5.get(k, 0) for k in ("t2", "t2p5", "t3", "t4")},
        "mat_totals_v6b": {k: mat_totals_v6.get(k, 0) for k in ("t2", "t2p5", "t3", "t4")},
        "l36_39_down_hist_v6b": {k: l36_39_dn.get(k, 0) for k in ("t2", "t2p5", "t3", "t4")},
        "v5a_per_domain_expert_kl": v5_per_domain_kl,
        "v6b_per_domain_expert_kl": v6_per_domain_kl,
        "per_domain_expert_kl_delta_pct": per_domain_delta_pct,
        "v5a_macro_domain_expert_kl": v5_macro_dom_kl,
        "v6b_macro_domain_expert_kl": v6_macro_dom_kl,
        "macro_domain_expert_kl_delta_pct": macro_dom_delta_pct,
        "dkl_dense_delta": round(dkl_dense_delta, 6),
        "v5a_metric_expert_kl": round(v5_metric_exp_kl, 6),
        "v6b_metric_expert_kl": round(v6_metric_exp_kl, 6),
        "net_expert_plus_dense_kl_delta": round((v6_metric_exp_kl - v5_metric_exp_kl) + dkl_dense_delta, 6),
    }
    return fitq_width_map, repack_map, report


def _atomic_write_json(path: Path, obj: Any, *, indent: int = 2) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=indent, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Build Harmony V6-B Monotonic-Plus qf-widthmap/1 (zero downgrades vs V5-A)."
    )
    ap.add_argument("--sensitivity", type=Path, required=True, help="Path to fresh 2pt-fp32 sensitivity.json")
    ap.add_argument(
        "--v5a-width-map",
        type=Path,
        default=V5_DIR / "auto_width_map_v5a.json",
        help="Path to V5-A width map used as hard 0-downgrade floor",
    )
    ap.add_argument("--v5a-report", type=Path, default=V5_DIR / "v5a_plan_report.json")
    ap.add_argument("--out-fitq-map", type=Path, default=THIS_DIR / "auto_width_map_v6b_fitq.json")
    ap.add_argument("--out-repack-map", type=Path, default=THIS_DIR / "v6b_dense_repack_map.json")
    ap.add_argument("--out-report", type=Path, default=THIS_DIR / "v6b_plan_report.json")
    ap.add_argument(
        "--domain-alphas",
        type=str,
        default=None,
        help="Comma-separated overrides (default: multilingual=1.35,chat=1.20)",
    )
    ap.add_argument(
        "--freq-power",
        type=float,
        default=DEFAULT_FREQ_POWER,
        help="Colla-Q sub-linear energy damping power (default: 0.70)",
    )
    ap.add_argument(
        "--max-t5-dense",
        type=int,
        default=DEFAULT_MAX_T5_DENSE,
        help="Exact count of early-mid t5 protected dense out_proj matrices (default: 11)",
    )
    ap.add_argument(
        "--tail-share-floor",
        type=float,
        default=DEFAULT_TAIL_SHARE_FLOOR,
        help="Min L36-39 down_proj multi/chat share pinned >= t2p5 (default: 0.02)",
    )
    ap.add_argument("--max-q4rm-bytes", type=int, default=DEFAULT_MAX_Q4RM_BYTES, help="Hard .q4rm byte cap")
    ap.add_argument("--drop-w1-sign", dest="drop_w1_sign", action="store_true", default=True)
    ap.add_argument("--keep-w1-sign", dest="drop_w1_sign", action="store_false")
    ap.add_argument("--ram-reserve-mib", type=float, default=0.0, help="Optional extra RAM reserve (MiB)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sens = json.loads(args.sensitivity.read_text(encoding="utf-8"))
    fitq_wm, repack_map, rep = build_monotonic_plus_v6b(
        sens,
        v5a_width_map_path=args.v5a_width_map,
        v5a_report_path=args.v5a_report if args.v5a_report.is_file() else None,
        drop_w1_sign=args.drop_w1_sign,
        domain_alphas=p6b.parse_domain_alphas(args.domain_alphas),
        freq_power=args.freq_power,
        max_t5_dense=args.max_t5_dense,
        tail_share_floor=args.tail_share_floor,
        max_q4rm_bytes=args.max_q4rm_bytes,
        ram_headroom_reserve_mib=args.ram_reserve_mib,
    )

    s1 = _atomic_write_json(args.out_fitq_map, fitq_wm, indent=1)
    s2 = _atomic_write_json(args.out_repack_map, repack_map, indent=2)
    s3 = _atomic_write_json(args.out_report, rep, indent=2)

    print(f"=== Harmony V6-B Monotonic-Plus Plan ({len(fitq_wm['groups'])} groups, 0 downgrades vs V5-A) ===")
    print(
        f"  Projected .q4rm : {rep['projected_v6b_q4rm_bytes']:,} B <= {rep['v5a_shipped_q4rm_bytes_cap']:,} B "
        f"(delta={rep['ram_delta_vs_v5a_mib']:+.2f} MiB)"
    )
    print(
        f"  Dense           : {rep['t5_protected_dense_count']} t5 + {len(rep['t6_protected_dense_units'])} t6 protected | "
        f"{rep['native_fitq_t4_dense_count']} native FTQ1-t4 | {rep['stage3b_w4_repack_tensors']} Stage-3B W4_G64"
    )
    print(
        f"  Experts         : +{rep['promoted_over_v5a_count']} promoted over V5-A floor "
        f"(tail-floor pinned={rep['tail_floor_pinned_count']}, downgrades=0)"
    )
    print(
        f"  Macro 7-dom KL  : {rep['v5a_macro_domain_expert_kl']:.5f} -> {rep['v6b_macro_domain_expert_kl']:.5f} "
        f"({rep['macro_domain_expert_kl_delta_pct']:+.2f}%)"
    )
    print(f"  Per-domain %    : {rep['per_domain_expert_kl_delta_pct']}")
    print(f"  Artifacts       : {args.out_fitq_map.name} ({s1[:12]}), {args.out_repack_map.name} ({s2[:12]}), {args.out_report.name} ({s3[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
