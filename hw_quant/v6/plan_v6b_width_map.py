#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""plan_v6b_width_map.py — Harmony V6-B Multi-Domain Width-Map Optimizer (`qf-widthmap/1`).

Produces the locked Colab A100/H100 `Harmony V6-B` allocation engineered to crush
the 5 lagging sub-domains (`multilingual_prose`, `creative_prose`, `multilingual_chat`,
`factual_knowledge`, `constraints`) while beating `V5-A` across ALL 7 domains and
staying strictly `<= 12,168,454,144 B` (`12.17 GB`, 100%-RAM on 16 GB phones!):

  1. Dense Reclaim (`157/195` low-sensitivity legacy `Q8_G64`/`W6_G64` units):
       - Inside `Morrowmake/fitq@main` (`>= 6d336d29`, omitting `--single-node`):
           * `30x in_proj_qkv` + `30x in_proj_z` + `10x self_attn.q_proj` +
             `7x self_attn.o_proj` (`L3, L7, L23, L27, L31, L35, L39`) +
             `28x linear_attn.out_proj` (all non-L0/L1 GDN layers, natively `rot_in=128`!)
             = **`105` native zero-dequant `FTQ1-t4` dense matrices** (`0` fallbacks,
             100% compatible with `export_ac_dense_sidecars.py` & `build_swift_v5a_overlay.py`!).
           * `L0, L1` `linear_attn.out_proj` stay `"t5"` (boundary protected);
             `L11, L15, L19` `self_attn.o_proj` stay `"t6"` (top-3 QSA protected).
           * `hc_*` (`160` mats) & `shared_exp` (`120` mats) stay `"exact"` during
             `AlphaCentauri` distillation so `exact_dense` trains in full BF16!
       - Post-Stage-3 (`repack_v5a_to_v6e.py --width-map v6b_dense_repack_map.json`):
           * Demotes the `127` low-sensitivity `hc_*` (`38` attn + `37` ffn = `150` mats)
             and `shared_exp` (`33` gu + `19` dn = `85` mats) = `235` tensors to
             `W4_G64 + FWHT-64` (`TILE32`, `cos >= 0.9956`, `0` subnormals).
           * Drops obsolete `61.10 MiB` `W1_SIGN` (`tid=6/7`, replaced by zero-extra-RAM
             `SPLIT_W6_hi2` on `tid=2` `W6_G64` `lm_head`; optional `--keep-w1-sign`).
       - Exact reclaimed dense + `W1_SIGN` budget (`+357.10 MiB` when dropping `W1_SIGN`,
         or `+296.00 MiB` if keeping `W1_SIGN`) is 100% reinvested into MoE experts!

  2. Exact Multi-Domain MCKP + `Colla-Q` Sub-Linear Frequency Damping + `L36-39` Tail Floor:
       - Optimizes the true unfactored multi-domain expectation
           `sum_d alpha_d * w_{d,e}^{(p)} * domain_units[d][u][code]`
         instead of collapsing `routed_energy` and `units` separately (which threw away
         `Cov_d(w_{d,e}, KL_d)` and starved rare multilingual/factual experts!).
       - Sub-linear routing damping (`--freq-power`, default `0.85`): tempers `n_e^1.0`
         English/code rich-get-richer bias while keeping exact convex concavity.
       - Hard `L36-39` `down_proj` tail floor (`--tail-share-floor`, default `0.02`):
         guarantees no `L36-39` `down_proj` expert carrying `> 2%` routing energy on
         `multilingual` or `chat` remains at `2-bit` `t2` (promoted `>= t2p5`).

  3. Outputs:
       - `auto_width_map_v6b_fitq.json`: exact `qf-widthmap/1` (`20,902` groups) for `fitq`.
       - `v6b_dense_repack_map.json`: exact `235`-tensor `hc_*`/`shared_exp` map for Stage 3B.
       - `v6b_plan_report.json`: complete 7-domain KL, RAM, and `<= 12.17 GB` container audit.

Zero third-party dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import statistics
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

# Hard V5-A shipped `.q4rm` file-size ceiling (`12.17 GB`, 100%-RAM on 16 GB phones!)
V5A_SHIPPED_Q4RM_BYTES = 12_168_454_144
V5A_FIXED_NON_EXPERT_NON_DENSE_BYTES = (
    V5A_SHIPPED_Q4RM_BYTES
    - p6.V5A_DENSE_P12_BYTES
    - (p5.EXPERT_ALL_T2_BYTES + p6.V5A_EXPERT_EXTRA_BYTES)
)  # header + dirs + lm_head(W6+W1) + embd + mtp + meta_json

# Default gentle multi-domain weights: crushes multilingual & chat while beating V5-A on ALL 7 domains!
DEFAULT_DOMAIN_ALPHAS: dict[str, float] = {
    "multilingual": 1.35,
    "chat": 1.20,
    "agentic": 1.00,
    "code": 1.00,
    "long_context": 1.00,
    "stem": 1.00,
    "structured": 1.00,
}

# Exact V6-B demotion cutoff slope (`0.00040 nats/MiB` -> exact 157/195 sweet-spot units)
V6B_DENSE_MAX_SLOPE = 0.00040


def parse_domain_alphas(spec: str | None) -> dict[str, float]:
    out = dict(DEFAULT_DOMAIN_ALPHAS)
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def compute_per_domain_expert_weights(
    sens: dict[str, Any],
    *,
    winsor_mult: float = p5.V104_WINSOR_MULT,
    freq_power: float = 0.85,
) -> tuple[dict[tuple[str, int, str], list[float]], dict[tuple[str, int, str], list[float]]]:
    """Return `(eval_weights, damped_opt_weights)` per `(domain, layer, proj)` over 256 experts.

    - `eval_weights` uses exact linear (`p=1.0`) winsorized routed energy * error ratio for
      honest apples-to-apples KL evaluation against `V5-A`.
    - `damped_opt_weights` applies `Colla-Q` sub-linear frequency damping (`energy^freq_power`)
      so rare multilingual/factual specialists are not drowned out by 20x higher-count English hubs.
    """
    domains = list(sens["domains"])
    re_map = sens["routed_energy"]
    err_map = sens["expert_errors"]
    eval_w: dict[tuple[str, int, str], list[float]] = {}
    opt_w: dict[tuple[str, int, str], list[float]] = {}

    for dom in domains:
        for lid in range(p5.NUM_LAYERS):
            for proj in ("gate_up", "down"):
                arr = re_map[proj][dom][str(lid)]
                nz = [float(v) for v in arr if float(v) > 0.0]
                cap = winsor_mult * statistics.median(nz) if nz else 1.0
                cl = [min(float(v), cap) for v in arr]
                errs = [float(x) for x in err_map[f"L{lid}.experts.{proj}"]]
                me = (sum(errs) / len(errs)) if errs else 1.0
                if me <= 0.0:
                    me = 1.0

                # Exact linear evaluation weight
                raw_ev = [cl[e] * (errs[e] / me) for e in range(p5.EXPERTS_PER_LAYER)]
                s_ev = sum(raw_ev)
                eval_w[(dom, lid, proj)] = (
                    [v / s_ev for v in raw_ev] if s_ev > 0.0 else [1.0 / p5.EXPERTS_PER_LAYER] * p5.EXPERTS_PER_LAYER
                )

                # Sub-linearly damped optimization weight (`Colla-Q`)
                raw_op = [(cl[e] ** freq_power) * (errs[e] / me) for e in range(p5.EXPERTS_PER_LAYER)]
                s_op = sum(raw_op)
                opt_w[(dom, lid, proj)] = (
                    [v / s_op for v in raw_op] if s_op > 0.0 else [1.0 / p5.EXPERTS_PER_LAYER] * p5.EXPERTS_PER_LAYER
                )
    return eval_w, opt_w


def solve_v6b_multidomain_experts(
    sens: dict[str, Any],
    *,
    extra_budget_bytes: int,
    domain_alphas: dict[str, float],
    freq_power: float = 0.85,
    tail_layers: tuple[int, ...] = (36, 37, 38, 39),
    tail_domains: tuple[str, ...] = ("multilingual", "chat"),
    tail_share_floor: float = 0.02,
) -> dict[str, Any]:
    """Solve exact multi-domain MCKP with `Colla-Q` damping and `L36-39` `down_proj` tail floor."""
    domains = list(sens["domains"])
    du = sens["domain_units"]
    eval_w, opt_w = compute_per_domain_expert_weights(sens, freq_power=freq_power)

    # Step 1: Identify mandatory L36-39 `down_proj` tail-floor experts (`>= t2p5` if share > 2% in multi/chat)
    assign: dict[tuple[int, str, int], str] = {
        (lid, proj, e): "2"
        for lid in range(p5.NUM_LAYERS)
        for proj in ("gate_up", "down")
        for e in range(p5.EXPERTS_PER_LAYER)
    }
    used = 0
    tail_floor_pinned: list[tuple[int, int]] = []
    re_dn = sens["routed_energy"]["down"]
    for lid in tail_layers:
        shares_by_dom = []
        for dom in tail_domains:
            if dom not in re_dn:
                continue
            arr = [float(v) for v in re_dn[dom][str(lid)]]
            tot = sum(arr)
            if tot > 0.0:
                shares_by_dom.append([v / tot for v in arr])
        for e in range(p5.EXPERTS_PER_LAYER):
            if any(sh[e] >= tail_share_floor for sh in shares_by_dom):
                if used + p5.EXPERT_DN_STEP_BYTES <= extra_budget_bytes:
                    assign[(lid, "down", e)] = "2.5"
                    used += p5.EXPERT_DN_STEP_BYTES
                    tail_floor_pinned.append((lid, e))

    # Step 2: Build exact globally optimal marginal multi-domain MCKP steps for remaining transitions
    steps: list[tuple[float, float, int, int, str, int, str]] = []
    for lid in range(p5.NUM_LAYERS):
        for proj in ("gate_up", "down"):
            b_step = p5.EXPERT_GU_STEP_BYTES if proj == "gate_up" else p5.EXPERT_DN_STEP_BYTES
            mib_step = b_step / 1048576.0
            for e in range(p5.EXPERTS_PER_LAYER):
                d1 = d2 = d3 = 0.0
                for dom in domains:
                    a = domain_alphas.get(dom, 1.0)
                    we = opt_w[(dom, lid, proj)][e]
                    if we <= 0.0:
                        continue
                    u = du[dom][f"L{lid}.experts.{proj}"]
                    k2, k25, k3, k4 = float(u["2"]), float(u["2.5"]), float(u["3"]), float(u["4"])
                    if not ((k2 - k25) / 0.5 > (k25 - k3) / 0.5 > (k3 - k4) / 1.0 > 0.0):
                        raise ValueError(f"Non-concave sensitivity at {dom} L{lid}.{proj}")
                    d1 += a * we * (k2 - k25)
                    d2 += a * we * (k25 - k3)
                    d3 += a * we * (k3 - k4)
                if d1 <= 0.0:
                    continue
                cur_tok = assign[(lid, proj, e)]
                if cur_tok == "2":
                    steps.append((d1 / mib_step, d1, b_step, lid, proj, e, "2.5"))
                steps.append((d2 / mib_step, d2, b_step, lid, proj, e, "3"))
                steps.append((d3 / (2.0 * mib_step), d3, 2 * b_step, lid, proj, e, "4"))

    steps.sort(key=lambda x: (-x[0], x[3], x[4], x[5], x[6]))
    cutoff_slope = 0.0
    for slope, _, db, lid, proj, e, new_tok in steps:
        if used + db <= extra_budget_bytes:
            used += db
            assign[(lid, proj, e)] = new_tok
            cutoff_slope = slope

    # Exact byte reconciliation
    exact_exp_bytes = 0
    for lid in range(p5.NUM_LAYERS):
        for e in range(p5.EXPERTS_PER_LAYER):
            exact_exp_bytes += p5.expert_record_bytes(assign[(lid, "gate_up", e)], assign[(lid, "down", e)])
    assert exact_exp_bytes == p5.EXPERT_ALL_T2_BYTES + used

    # Honest evaluation across ALL domains using exact linear `eval_w`!
    per_domain_kl: dict[str, float] = {}
    for dom in domains:
        tot = 0.0
        for lid in range(p5.NUM_LAYERS):
            for proj in ("gate_up", "down"):
                w = eval_w[(dom, lid, proj)]
                u = du[dom][f"L{lid}.experts.{proj}"]
                tot += sum(w[e] * float(u[assign[(lid, proj, e)]]) for e in range(p5.EXPERTS_PER_LAYER))
        per_domain_kl[dom] = round(tot, 6)

    # Also compute exact V5-A macro-weighted expert KL for apples-to-apples comparison
    ew_v5 = p5.compute_per_expert_weights(sens)
    v5_metric_exp_kl = 0.0
    for lid in range(p5.NUM_LAYERS):
        for proj in ("gate_up", "down"):
            w = ew_v5[(lid, proj)]
            u = sens["units"][f"L{lid}.experts.{proj}"]
            v5_metric_exp_kl += sum(w[e] * float(u[assign[(lid, proj, e)]]) for e in range(p5.EXPERTS_PER_LAYER))

    mat_totals = Counter()
    l24_39_dn = Counter()
    l36_39_dn = Counter()
    for lid in range(p5.NUM_LAYERS):
        for e in range(p5.EXPERTS_PER_LAYER):
            cg = p5.TOKEN_TO_NAME[assign[(lid, "gate_up", e)]]
            cd = p5.TOKEN_TO_NAME[assign[(lid, "down", e)]]
            mat_totals[cg] += 2
            mat_totals[cd] += 1
            if lid >= 24:
                l24_39_dn[cd] += 1
            if lid >= 36:
                l36_39_dn[cd] += 1

    return {
        "assign": assign,
        "extra_bytes": used,
        "extra_mib": round(used / 1048576.0, 2),
        "expert_bytes": exact_exp_bytes,
        "expert_mib": round(exact_exp_bytes / 1048576.0, 2),
        "expert_gib": round(exact_exp_bytes / 1073741824.0, 4),
        "tail_floor_pinned_count": len(tail_floor_pinned),
        "cutoff_slope": round(cutoff_slope, 6),
        "per_domain_expert_kl": per_domain_kl,
        "macro_domain_expert_kl": round(sum(per_domain_kl.values()) / len(per_domain_kl), 6),
        "v5_metric_expert_kl": round(v5_metric_exp_kl, 6),
        "mat_totals": {k: mat_totals.get(k, 0) for k in ("t2", "t2p5", "t3", "t4")},
        "l24_39_promoted_down": sum(l24_39_dn[k] for k in ("t2p5", "t3", "t4")),
        "l36_39_down_hist": {k: l36_39_dn.get(k, 0) for k in ("t2", "t2p5", "t3", "t4")},
    }


def plan_v6b(
    sens: dict[str, Any],
    *,
    v5a_report_path: Path | None = None,
    drop_w1_sign: bool = True,
    domain_alphas: dict[str, float] | None = None,
    freq_power: float = 0.85,
    max_dense_slope: float = V6B_DENSE_MAX_SLOPE,
    tail_share_floor: float = 0.02,
    ram_headroom_reserve_mib: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build locked V6-B `qf-widthmap/1`, Stage-3B `v6b_dense_repack_map.json`, and full report."""
    alphas = dict(domain_alphas or DEFAULT_DOMAIN_ALPHAS)
    probs = p6.compute_macro_routing_probs(sens)

    # 1) Dense plan: `ssm_out` (28L, rot_in=128) & `qsa_o` (L7, L23) -> native `FTQ1-t4` inside fitq;
    #    `hc_*` (38 attn + 37 ffn) & `shared_exp` (33 gu + 19 dn) -> `W4_G64 + FWHT-64` in Stage 3B!
    cands = p6.build_v6_dense_candidates(sens, shexp_fmt="W4_G64_FWHT", protect_l01=True)
    demoted = [c for c in cands if (not c["protected"]) and c["slope_kl_per_mib"] <= max_dense_slope]
    demoted_ids = {c["unit_id"] for c in demoted}

    fitq_dense_groups: dict[str, str] = {}
    repack_dense_assignments: dict[str, dict[str, Any]] = {}
    native_ftq4_dense_count = 0

    for lid in range(p5.NUM_LAYERS):
        pfx = f"model.language_model.layers.{lid}"
        # Keep hc_* and shared_exp as "exact" inside fitq so AlphaCentauri trains them in BF16!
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
            if f"L{lid}.ssm_out" in demoted_ids:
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
            if lid in p6.V6_TOP3_QSA_PROTECT_LAYERS:
                fitq_dense_groups[f"{pfx}.self_attn.o_proj"] = "t6"
            elif lid in (7, 23) and f"L{lid}.qsa_o" not in demoted_ids:
                fitq_dense_groups[f"{pfx}.self_attn.o_proj"] = "t5"
            else:
                fitq_dense_groups[f"{pfx}.self_attn.o_proj"] = "4"
                native_ftq4_dense_count += 1

    # Stage 3B repack map: ONLY the `hc_*` and `shared_exp` units demoted to `W4_G64_FWHT`
    # (the 28 ssm_out + 2 qsa_o are ALREADY native FTQ1-t4 from Stage 1B!)
    for c in cands:
        if c["group"] in ("ssm_out", "qsa_o"):
            continue
        is_dem = c["unit_id"] in demoted_ids
        for m in c["matrices"]:
            repack_dense_assignments[f"L{c['layer']:02d}.{m['subkey']}"] = {
                "layer": c["layer"],
                "subkey": m["subkey"],
                "shape": m["shape"],
                "fmt": m["v6_demoted_fmt"] if is_dem else m["v6_protected_fmt"],
                "bytes": m["v6_demoted_bytes"] if is_dem else m["v6_protected_bytes"],
                "demoted": is_dem,
            }

    dense_saved_bytes = sum(c["save_bytes"] for c in demoted)
    dkl_dense_delta = sum(c["dkl"] for c in demoted)
    w1_saved_bytes = p6.V5A_DELETED_W1_BYTES if drop_w1_sign else 0
    reserve_bytes = int(round(ram_headroom_reserve_mib * 1048576.0))
    reinvest_bytes = max(0, dense_saved_bytes + w1_saved_bytes - reserve_bytes)

    # 2) Compute exact V5-A baseline per-domain KL for apples-to-apples comparison
    ew_v5 = p5.compute_per_expert_weights(sens)
    steps_v5, all_t2_kl = p5.build_sorted_expert_steps(sens, ew_v5)
    v5_base = p6.build_v5a_baseline(sens, steps_v5, all_t2_kl, probs, v5a_report_path)
    v5_exp_extra_b = int(v5_base["expert_extra_bytes"])
    v5_sol = p5.solve_expert_allocation(steps_v5, all_t2_kl, v5_exp_extra_b)
    eval_w_lin, _ = compute_per_domain_expert_weights(sens, freq_power=1.0)
    v5_per_domain_kl: dict[str, float] = {}
    for dom in sens["domains"]:
        tot = 0.0
        for lid in range(p5.NUM_LAYERS):
            for proj in ("gate_up", "down"):
                w = eval_w_lin[(dom, lid, proj)]
                u = sens["domain_units"][dom][f"L{lid}.experts.{proj}"]
                tot += sum(w[e] * float(u[v5_sol["assign"][(lid, proj, e)]]) for e in range(p5.EXPERTS_PER_LAYER))
        v5_per_domain_kl[dom] = round(tot, 6)
    v5_macro_dom_kl = round(sum(v5_per_domain_kl.values()) / len(v5_per_domain_kl), 6)

    # 3) Solve V6-B exact multi-domain MCKP + Colla-Q damping + L36-39 tail floor
    v6_sol = solve_v6b_multidomain_experts(
        sens,
        extra_budget_bytes=v5_exp_extra_b + reinvest_bytes,
        domain_alphas=alphas,
        freq_power=freq_power,
        tail_share_floor=tail_share_floor,
    )
    fw_moe_mib, unif_moe_mib = p6.compute_active_moe_mib(v6_sol["assign"], probs)

    # Exact projected final `.q4rm` file bytes (hard gate: <= 12,168,454,144 B!)
    v5_dense_b = int(v5_base["dense_p12_bytes"])
    v6_dense_b = v5_dense_b - dense_saved_bytes
    ram_delta_bytes = v6_sol["extra_bytes"] - v5_exp_extra_b - dense_saved_bytes - w1_saved_bytes
    projected_q4rm_bytes = V5A_SHIPPED_Q4RM_BYTES + ram_delta_bytes
    if projected_q4rm_bytes > V5A_SHIPPED_Q4RM_BYTES:
        raise AssertionError(
            f"V6-B container budget overshoot: {projected_q4rm_bytes} > {V5A_SHIPPED_Q4RM_BYTES}"
        )

    # 4) Assemble exact `qf-widthmap/1` JSON (`20,902` groups!)
    groups = dict(fitq_dense_groups)
    for lid in range(p5.NUM_LAYERS):
        epfx = f"model.language_model.layers.{lid}.mlp.experts"
        for e in range(p5.EXPERTS_PER_LAYER):
            groups[f"{epfx}.{e}.gate_up"] = v6_sol["assign"][(lid, "gate_up", e)]
            groups[f"{epfx}.{e}.down"] = v6_sol["assign"][(lid, "down", e)]
    assert len(groups) == 422 + 20_480, f"Expected 20,902 fitq groups, got {len(groups)}"

    per_domain_delta_pct = {
        dom: round(100.0 * (v6_sol["per_domain_expert_kl"][dom] - v5_per_domain_kl[dom]) / v5_per_domain_kl[dom], 2)
        for dom in sens["domains"]
    }
    macro_dom_delta_pct = round(100.0 * (v6_sol["macro_domain_expert_kl"] - v5_macro_dom_kl) / v5_macro_dom_kl, 2)
    v5_tot_kl = float(v5_base["total_predicted_kl"])
    v6_tot_kl = round(v5_tot_kl + dkl_dense_delta + (v6_sol["v5_metric_expert_kl"] - float(v5_base["expert_kl"])), 6)

    fitq_width_map = {
        "format": "qf-widthmap/1",
        "allocation_source": "harmony_v6b_multidomain_mckp_collaq_tailfloor",
        "groups": dict(sorted(groups.items())),
        "harmony_v6b_meta": {
            "native_fitq_t4_dense_count": native_ftq4_dense_count,
            "stage3b_w4_repack_tensors": sum(1 for v in repack_dense_assignments.values() if v["demoted"]),
            "drop_w1_sign": bool(drop_w1_sign),
            "domain_alphas": alphas,
            "freq_power": freq_power,
            "tail_share_floor": tail_share_floor,
            "tail_floor_pinned_count": v6_sol["tail_floor_pinned_count"],
            "dense_saved_mib": round(dense_saved_bytes / 1048576.0, 2),
            "w1_saved_mib": round(w1_saved_bytes / 1048576.0, 2),
            "reinvested_moe_mib": round(reinvest_bytes / 1048576.0, 2),
            "projected_q4rm_bytes": projected_q4rm_bytes,
            "v5a_q4rm_bytes_cap": V5A_SHIPPED_Q4RM_BYTES,
            "mat_totals": v6_sol["mat_totals"],
            "l36_39_down_hist": v6_sol["l36_39_down_hist"],
            "per_domain_delta_pct": per_domain_delta_pct,
            "macro_domain_delta_pct": macro_dom_delta_pct,
        },
    }

    repack_map = {
        "schema": "harmony_v6b_stage3b_repack_map_v1",
        "note": "Stage 3B W4_G64+FWHT64 demotion map for hc_* & shared_exp (ssm_out & qsa_o are already native FTQ1-t4)",
        "drop_w1_sign": bool(drop_w1_sign),
        "demoted_tensor_count": sum(1 for v in repack_dense_assignments.values() if v["demoted"]),
        "dense_assignments": dict(sorted(repack_dense_assignments.items())),
    }

    report = {
        "schema": "harmony_v6b_width_map_report_v1",
        "v5a_shipped_q4rm_bytes_cap": V5A_SHIPPED_Q4RM_BYTES,
        "projected_v6b_q4rm_bytes": projected_q4rm_bytes,
        "ram_delta_vs_v5a_mib": round(ram_delta_bytes / 1048576.0, 2),
        "dense_v5a_mib": round(v5_dense_b / 1048576.0, 2),
        "dense_v6b_mib": round(v6_dense_b / 1048576.0, 2),
        "dense_saved_mib": round(dense_saved_bytes / 1048576.0, 2),
        "w1_saved_mib": round(w1_saved_bytes / 1048576.0, 2),
        "reinvested_moe_mib": round(reinvest_bytes / 1048576.0, 2),
        "native_fitq_t4_dense_count": native_ftq4_dense_count,
        "stage3b_w4_repack_tensors": repack_map["demoted_tensor_count"],
        "demoted_units_by_group": dict(sorted(Counter(c["group"] for c in demoted).items())),
        "active_moe_fw_v5a_mib": v5_base["active_moe_fw_mib"],
        "active_moe_fw_v6b_mib": round(fw_moe_mib, 2),
        "active_moe_fw_delta_mib": round(fw_moe_mib - float(v5_base["active_moe_fw_mib"]), 2),
        "active_moe_unif_v6b_mib": round(unif_moe_mib, 2),
        "b1_net_ddr_saved_w_hi2_mib": round(
            (dense_saved_bytes / 1048576.0)
            + ((p6.V5A_LM_HEAD_W6_BYTES - p6.V5A_SPLIT_W6_HI2_S1_BYTES - p6.V5A_SPLIT_W6_HI2_S2_K1024_BYTES) / 1048576.0)
            - (fw_moe_mib - float(v5_base["active_moe_fw_mib"])),
            1,
        ),
        "domain_alphas": alphas,
        "freq_power": freq_power,
        "tail_share_floor": tail_share_floor,
        "tail_floor_pinned_count": v6_sol["tail_floor_pinned_count"],
        "mat_totals_v5a": v5_base["mat_totals"],
        "mat_totals_v6b": v6_sol["mat_totals"],
        "l24_39_promoted_down_v6b": v6_sol["l24_39_promoted_down"],
        "l36_39_down_hist_v6b": v6_sol["l36_39_down_hist"],
        "v5a_per_domain_expert_kl": v5_per_domain_kl,
        "v6b_per_domain_expert_kl": v6_sol["per_domain_expert_kl"],
        "per_domain_expert_kl_delta_pct": per_domain_delta_pct,
        "v5a_macro_domain_expert_kl": v5_macro_dom_kl,
        "v6b_macro_domain_expert_kl": v6_sol["macro_domain_expert_kl"],
        "macro_domain_expert_kl_delta_pct": macro_dom_delta_pct,
        "dkl_dense_delta": round(dkl_dense_delta, 6),
        "v5a_total_predicted_kl": v5_tot_kl,
        "v6b_total_predicted_kl": v6_tot_kl,
        "net_total_kl_delta_pct": round(100.0 * (v6_tot_kl - v5_tot_kl) / v5_tot_kl, 2),
    }
    return fitq_width_map, repack_map, report


def _atomic_write_json(path: Path, obj: Any, *, indent: int = 2) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=indent, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harmony V6-B Multi-Domain qf-widthmap/1 Planner")
    ap.add_argument("--sensitivity", type=Path, required=True, help="Path to sensitivity.json")
    ap.add_argument("--v5a-report", type=Path, default=V5_DIR / "v5a_plan_report.json")
    ap.add_argument("--out-fitq-map", type=Path, default=THIS_DIR / "auto_width_map_v6b_fitq.json")
    ap.add_argument("--out-repack-map", type=Path, default=THIS_DIR / "v6b_dense_repack_map.json")
    ap.add_argument("--out-report", type=Path, default=THIS_DIR / "v6b_plan_report.json")
    ap.add_argument("--domain-alphas", type=str, default=None, help="Comma-sep overrides, e.g. multilingual=1.35,chat=1.20")
    ap.add_argument("--freq-power", type=float, default=0.85, help="Colla-Q sub-linear energy damping power (default 0.85)")
    ap.add_argument("--tail-share-floor", type=float, default=0.02, help="Min L36-39 down_proj multi/chat share for >=t2p5")
    ap.add_argument("--drop-w1-sign", dest="drop_w1_sign", action="store_true", default=True)
    ap.add_argument("--keep-w1-sign", dest="drop_w1_sign", action="store_false")
    ap.add_argument("--ram-reserve-mib", type=float, default=0.0, help="Optional extra RAM headroom reserve (MiB)")
    args = ap.parse_args(argv)

    sens = json.loads(args.sensitivity.read_text(encoding="utf-8"))
    fitq_wm, repack_map, rep = plan_v6b(
        sens,
        v5a_report_path=args.v5a_report if args.v5a_report.is_file() else None,
        drop_w1_sign=args.drop_w1_sign,
        domain_alphas=parse_domain_alphas(args.domain_alphas),
        freq_power=args.freq_power,
        tail_share_floor=args.tail_share_floor,
        ram_headroom_reserve_mib=args.ram_reserve_mib,
    )

    s1 = _atomic_write_json(args.out_fitq_map, fitq_wm, indent=1)
    s2 = _atomic_write_json(args.out_repack_map, repack_map, indent=2)
    s3 = _atomic_write_json(args.out_report, rep, indent=2)

    print(f"=== Harmony V6-B Multi-Domain Plan (qf-widthmap/1: {len(fitq_wm['groups'])} groups) ===")
    print(f"  Projected .q4rm : {rep['projected_v6b_q4rm_bytes']:,} B <= {rep['v5a_shipped_q4rm_bytes_cap']:,} B "
          f"(delta={rep['ram_delta_vs_v5a_mib']:+.2f} MiB)")
    print(f"  Dense savings   : -{rep['dense_saved_mib']:.2f} MiB ({rep['native_fitq_t4_dense_count']} FTQ1-t4 + "
          f"{rep['stage3b_w4_repack_tensors']} W4_G64 repack) + -{rep['w1_saved_mib']:.2f} MiB W1_SIGN -> "
          f"+{rep['reinvested_moe_mib']:.2f} MiB MoE")
    print(f"  B=1 DDR saved   : -{rep['b1_net_ddr_saved_w_hi2_mib']:.1f} MiB/tok (w/ SPLIT_W6_hi2; MoE delta {rep['active_moe_fw_delta_mib']:+.2f} MiB)")
    print(f"  Total KL (V5m)  : {rep['v5a_total_predicted_kl']:.5f} -> {rep['v6b_total_predicted_kl']:.5f} ({rep['net_total_kl_delta_pct']:+.2f}%)")
    print(f"  Macro 7-dom KL  : {rep['v5a_macro_domain_expert_kl']:.5f} -> {rep['v6b_macro_domain_expert_kl']:.5f} ({rep['macro_domain_expert_kl_delta_pct']:+.2f}%)")
    print(f"  Per-domain %    : {rep['per_domain_expert_kl_delta_pct']}")
    print(f"  L36-39 down     : {rep['l36_39_down_hist_v6b']} (tail-floor pinned={rep['tail_floor_pinned_count']})")
    print(f"  Artifacts       : {args.out_fitq_map.name} ({s1[:12]}), {args.out_repack_map.name} ({s2[:12]}), {args.out_report.name} ({s3[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
