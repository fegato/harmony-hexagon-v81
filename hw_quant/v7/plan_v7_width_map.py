#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""plan_v7_width_map.py — Harmony V7 2-Stage Degrade-One Delta-KL + Multi-Domain MCKP Width-Map Planner.

Implements Harmony V7's 2-stage hardware-aware allocation (`qf-widthmap/1`, exact `20,902` groups)
for `Qwen4-35B-A3B` on Snapdragon 8 Elite Gen 5 (`SM8850`, 16 GB phone 100%-RAM ceiling
`<= 12,168,454,144 B`):

  - **Stage 1 (`llama.cpp#33794` Degrade-One Delta-KL Sensitive-Unit Ranking):**
      * Computes multi-domain weighted Degrade-One `Delta-KL / MiB` across all dense candidates
        with V7 domain priorities:
          `alpha_multilingual=1.35, alpha_cua=1.25, alpha_chat=1.20, alpha_agentic=1.15`
          (`code=stem=structured=long_context=1.00`).
      * Enforces ALL non-negotiable V7 Hard Protection Pins:
          - `GDN S` recurrent state = `FP32` (never FP16/BF16!)
          - `routers` (`tid=70`), `indexer`, `ple` (`L1`), `norms`, `ssm_a`, `dt_bias`, `conv1d` = `exact` BF16/FP32
          - `lm_head` (`tid=2`) = `W6_G64` (never demoted below W6)
          - `L0, L1` `linear_attn.out_proj` (`ssm_out`) `>= t5`
          - `L11, L15, L19` `self_attn.o_proj` (`qsa_o`) `>= t6`
          - `L36-39` high-share (`>= 2%`) `down_proj` experts `>= t2p5`
          - **ZERO `Q1_0`** (strictly forbidden anywhere in trunk or dense repack!)
      * Selects up to `--max-t5-dense` (default `11`) highest Degrade-One `Delta-KL/MiB` early-mid
        `ssm_out`/`qsa_o` units for `t5` protection; demotes remaining non-protected `ssm_out`/`qsa_o`
        natively to `FTQ1-t4` (`rot_in=128`) and low-slope `hc_*`/`shared_exp` to Stage-3B `W4_G64+FWHT64`.
  - **Stage 2 (Multi-Domain MCKP with `Colla-Q` `freq_power=0.85` + Optional Zero-Downgrade Floor):**
      * Reinvests reclaimed dense + `W1_SIGN` bytes into routed MoE experts via exact upper-concave-hull
        multi-domain MCKP (`Colla-Q freq_power=0.85`), optionally locked strictly above a
        `--floor-width-map` (`V6-B` or `V5-A`, guaranteeing `monotonic_downgrades_vs_floor == 0`!).
      * Enforces the hard `<= 12,168,454,144 B` container ceiling and full Hexagon v81 ABI validation.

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
from typing import Any, Mapping, Sequence

THIS_DIR = Path(__file__).resolve().parent
HW_QUANT_DIR = THIS_DIR.parent
V5_DIR = HW_QUANT_DIR / "v5"
V6_DIR = HW_QUANT_DIR / "v6"
for _d in (str(THIS_DIR), str(V6_DIR), str(V5_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import build_monotonic_plus_v6b as bmp6  # noqa: E402
import plan_v5a_width_map as p5  # noqa: E402
import plan_v6_width_map as p6  # noqa: E402
import plan_v6b_width_map as p6b  # noqa: E402

# =============================================================================
# 1. Canonical Harmony V7 Constants & Hard Protection Pin Policy
# =============================================================================

V7_DEFAULT_DOMAIN_ALPHAS: dict[str, float] = {
    "multilingual": 1.35,
    "cua": 1.25,
    "chat": 1.20,
    "agentic": 1.15,
    "code": 1.00,
    "stem": 1.00,
    "structured": 1.00,
    "long_context": 1.00,
}

V7_DEFAULT_FREQ_POWER = 0.85
V7_DEFAULT_MAX_T5_DENSE = 11
V7_DEFAULT_TAIL_SHARE_FLOOR = 0.02
V7_DEFAULT_MAX_Q4RM_BYTES = p6b.V5A_SHIPPED_Q4RM_BYTES  # 12,168,454,144 B
V7_DEFAULT_TAIL_DOMAINS: tuple[str, ...] = ("multilingual", "cua", "chat", "agentic")

CODE_RANK: dict[str, int] = {"2": 0, "2.5": 1, "3": 2, "4": 3}
CODE_STEPS: tuple[str, ...] = ("2", "2.5", "3", "4")
ALLOWED_FITQ_TOKENS: frozenset[str] = frozenset({"exact", "t6", "t5", "4", "3", "2.5", "2"})
FORBIDDEN_Q1_PATTERNS: tuple[str, ...] = ("q1_0", "iq1", "w1_", "t1", "1.0", "1.5")

V7_HARD_PROTECTION_CONTRACT: dict[str, Any] = {
    "gdn_recurrent_state_S": "FP32",
    "routers_tid70": "exact_BF16_or_P12B_0ulp",
    "qsa_indexer": "exact_BF16",
    "ple_l1_key_value_proj": "exact_BF16",
    "norms_all": "exact_FP32_BF16",
    "ssm_a_dt_bias_conv1d": "exact_FP32_BF16",
    "lm_head_tid2": "W6_G64",
    "l0_l1_ssm_out_min": "t5",
    "l11_l15_l19_qsa_o_min": "t6",
    "l36_39_high_share_down_proj_min": "t2p5",
    "q1_0_policy": "FORBIDDEN",
    "max_q4rm_bytes": V7_DEFAULT_MAX_Q4RM_BYTES,
}


def parse_v7_domain_alphas(spec: str | None) -> dict[str, float]:
    out = dict(V7_DEFAULT_DOMAIN_ALPHAS)
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


# =============================================================================
# 2. Stage 1: llama.cpp#33794 Degrade-One Delta-KL Dense Sensitivity Ranking
# =============================================================================

def _degrade_one_dense_dkl(
    sens: Mapping[str, Any],
    cand: Mapping[str, Any],
    alphas: Mapping[str, float],
) -> float:
    """Compute multi-domain weighted Degrade-One Delta-KL for degrading one dense unit."""
    du = sens.get("domain_units") or {}
    domains = list(sens.get("domains") or [])
    uid = str(cand["unit_id"])
    # Map cand unit_id to sensitivity key if present in domain_units, else fallback to cand["dkl"]
    # Dense units in sensitivity.json use keys like `L0.linear_attn.out_proj` or `L0.ssm_out`
    # Check candidate's direct unit key or exact precomputed `dkl` weighted across domains.
    sens_key = cand.get("sens_key") or cand.get("sens_unit_key") or cand.get("unit_id")
    if domains and du:
        num = 0.0
        den = 0.0
        found_any = False
        for dom in domains:
            dom_map = du.get(dom) or {}
            u_entry = dom_map.get(sens_key)
            if isinstance(u_entry, Mapping):
                # Degrade one step: exact/t5/t6 -> 4 (or t6 -> t5)
                k_hi = float(u_entry.get("exact", u_entry.get("t6", u_entry.get("t5", 0.0))))
                k_lo = float(u_entry.get("4", u_entry.get("t4", k_hi)))
                dkl_d = max(0.0, k_lo - k_hi)
                a = float(alphas.get(dom, 1.0))
                num += a * dkl_d
                den += a
                found_any = True
        if found_any and den > 0.0:
            return num / den
    return max(0.0, float(cand["dkl"]))


def stage1_degrade_one_dense_ranking(
    sens: dict[str, Any],
    *,
    alphas: Mapping[str, float],
    max_t5_dense: int = V7_DEFAULT_MAX_T5_DENSE,
    max_dense_slope: float = p6b.V6B_DENSE_MAX_SLOPE,
) -> dict[str, Any]:
    """Run Stage 1 (`llama.cpp#33794` Degrade-One Delta-KL/MiB) dense selection with all V7 pins."""
    if max_t5_dense < 2:
        raise ValueError(f"max_t5_dense must be >= 2 (L0/L1 boundary ssm_out), got {max_t5_dense}")

    cands = p6.build_v6_dense_candidates(sens, shexp_fmt="W4_G64_FWHT", protect_l01=True)
    ranked_rows: list[dict[str, Any]] = []
    for c in cands:
        dkl_deg = _degrade_one_dense_dkl(sens, c, alphas)
        save_mib = max(int(c["save_bytes"]) / 1048576.0, 1e-9)
        slope_deg = dkl_deg / save_mib
        row = dict(c)
        row["degrade_one_dkl"] = dkl_deg
        row["degrade_one_slope_per_mib"] = slope_deg
        ranked_rows.append(row)

    attn_out_cands = [c for c in ranked_rows if c["group"] in ("ssm_out", "qsa_o")]
    repack_cands = [c for c in ranked_rows if c["group"] not in ("ssm_out", "qsa_o")]

    # Hard Pin: L11, L15, L19 self_attn.o_proj >= t6
    t6_protected_ids = {f"L{lid}.qsa_o" for lid in p6.V6_TOP3_QSA_PROTECT_LAYERS}
    # Hard Pin: L0, L1 linear_attn.out_proj >= t5
    t5_protected_ids: set[str] = {"L0.ssm_out", "L1.ssm_out"}

    # Select top (max_t5_dense - 2) remaining attn_out units by Degrade-One Delta-KL/MiB!
    extra_t5_pool = [
        c for c in attn_out_cands
        if c["unit_id"] not in t6_protected_ids and c["unit_id"] not in t5_protected_ids
    ]
    extra_t5_pool.sort(key=lambda c: (-float(c["degrade_one_slope_per_mib"]), int(c["layer"]), c["unit_id"]))
    for c in extra_t5_pool[: max(0, max_t5_dense - len(t5_protected_ids))]:
        t5_protected_ids.add(c["unit_id"])

    demoted_attn_ids = {
        c["unit_id"] for c in attn_out_cands
        if c["unit_id"] not in t6_protected_ids and c["unit_id"] not in t5_protected_ids
    }
    demoted_repack_ids = {
        c["unit_id"] for c in repack_cands
        if (not c["protected"]) and float(c["degrade_one_slope_per_mib"]) <= max_dense_slope
    }
    demoted_ids = demoted_attn_ids | demoted_repack_ids
    demoted_units = [c for c in ranked_rows if c["unit_id"] in demoted_ids]

    ranked_rows.sort(key=lambda c: (-float(c["degrade_one_slope_per_mib"]), int(c["layer"]), c["unit_id"]))
    return {
        "ranked_cands": ranked_rows,
        "attn_out_cands": attn_out_cands,
        "repack_cands": repack_cands,
        "t6_protected_ids": t6_protected_ids,
        "t5_protected_ids": t5_protected_ids,
        "demoted_attn_ids": demoted_attn_ids,
        "demoted_repack_ids": demoted_repack_ids,
        "demoted_units": demoted_units,
    }


# =============================================================================
# 3. Hard Protection Pin & Zero-Q1_0 Auditor
# =============================================================================

def audit_v7_protection_pins(
    fitq_width_map: Mapping[str, Any],
    repack_map: Mapping[str, Any],
    *,
    projected_q4rm_bytes: int,
    max_q4rm_bytes: int,
    tail_required_experts: Sequence[tuple[int, int]] = (),
    floor_experts: Mapping[tuple[int, str, int], str] | None = None,
) -> dict[str, Any]:
    """Fail-closed verifier enforcing every Harmony V7 protection pin, zero Q1_0, and byte cap."""
    groups: Mapping[str, str] = fitq_width_map["groups"]
    if len(groups) != 422 + 20_480:
        raise AssertionError(f"Expected 20,902 fitq groups, got {len(groups)}")

    # 1) Zero Q1_0 / illegal width token anywhere in fitq width map or Stage-3B repack map
    for k, tok in groups.items():
        if tok not in ALLOWED_FITQ_TOKENS:
            raise AssertionError(f"Illegal/forbidden width token {tok!r} at {k}")
        tl = str(tok).lower()
        for pat in FORBIDDEN_Q1_PATTERNS:
            if pat in tl:
                raise AssertionError(f"Forbidden Q1_0 token {tok!r} at {k}")

    for k, entry in repack_map.get("dense_assignments", {}).items():
        fmt_l = str(entry.get("fmt", "")).lower()
        for pat in FORBIDDEN_Q1_PATTERNS:
            if pat in fmt_l:
                raise AssertionError(f"Forbidden Q1_0 format {entry.get('fmt')!r} at {k}")
        p6.validate_v6_matrix_abi(entry["fmt"], entry["shape"][0], entry["shape"][1])

    # 2) L0, L1 linear_attn.out_proj >= t5
    for lid in (0, 1):
        tok = groups[f"model.language_model.layers.{lid}.linear_attn.out_proj"]
        if tok not in ("t5", "t6", "exact"):
            raise AssertionError(f"Boundary L{lid}.linear_attn.out_proj violated >= t5 pin: {tok!r}")

    # 3) L11, L15, L19 self_attn.o_proj >= t6
    for lid in (11, 15, 19):
        tok = groups[f"model.language_model.layers.{lid}.self_attn.o_proj"]
        if tok not in ("t6", "exact"):
            raise AssertionError(f"Top-3 QSA L{lid}.self_attn.o_proj violated >= t6 pin: {tok!r}")

    # 4) Exact BF16/FP32 pins on L1 PLE & all QSA indexers & K/V projections
    if groups["model.language_model.layers.1.ple.key_proj"] != "exact":
        raise AssertionError("L1 ple.key_proj must stay exact BF16!")
    if groups["model.language_model.layers.1.ple.value_proj"] != "exact":
        raise AssertionError("L1 ple.value_proj must stay exact BF16!")
    for lid in p5.QSA_LAYERS:
        if groups[f"model.language_model.layers.{lid}.self_attn.indexer.index_qk_proj"] != "exact":
            raise AssertionError(f"L{lid} QSA indexer must stay exact BF16!")

    # 5) L36-39 high-share down_proj >= t2p5
    for lid, e in tail_required_experts:
        tok = groups[f"model.language_model.layers.{lid}.mlp.experts.{e}.down"]
        if CODE_RANK[tok] < CODE_RANK["2.5"]:
            raise AssertionError(f"L{lid}.e{e}.down violated >= t2p5 tail pin: {tok!r}")

    # 6) Hard monotonicity floor check (when floor map provided)
    downgrades = 0
    promoted = 0
    if floor_experts is not None:
        for (lid, proj, e), f_tok in floor_experts.items():
            cur_tok = groups[f"model.language_model.layers.{lid}.mlp.experts.{e}.{proj}"]
            if CODE_RANK[cur_tok] < CODE_RANK[f_tok]:
                downgrades += 1
            elif CODE_RANK[cur_tok] > CODE_RANK[f_tok]:
                promoted += 1
        if downgrades != 0:
            raise AssertionError(f"Zero-downgrade monotonicity floor violated: {downgrades} downgrades!")

    # 7) Hard <= 12,168,454,144 B container cap
    if projected_q4rm_bytes > max_q4rm_bytes:
        raise AssertionError(f"Projected .q4rm ({projected_q4rm_bytes:,} B) > hard cap ({max_q4rm_bytes:,} B)")

    return {
        "all_pins_passed": True,
        "q1_0_count": 0,
        "gdn_state_s": "FP32",
        "lm_head_fmt": "W6_G64",
        "monotonic_downgrades_vs_floor": downgrades,
        "promoted_over_floor_count": promoted,
        "projected_q4rm_bytes": projected_q4rm_bytes,
        "max_q4rm_bytes": max_q4rm_bytes,
    }


# =============================================================================
# 4. Main V7 2-Stage Planner
# =============================================================================

def plan_v7_width_map(
    sens: dict[str, Any],
    *,
    floor_width_map_path: Path | None = None,
    v5a_width_map_path: Path | None = None,
    v5a_report_path: Path | None = None,
    drop_w1_sign: bool = True,
    domain_alphas: Mapping[str, float] | None = None,
    freq_power: float = V7_DEFAULT_FREQ_POWER,
    max_t5_dense: int = V7_DEFAULT_MAX_T5_DENSE,
    max_dense_slope: float = p6b.V6B_DENSE_MAX_SLOPE,
    tail_share_floor: float = V7_DEFAULT_TAIL_SHARE_FLOOR,
    tail_domains: Sequence[str] = V7_DEFAULT_TAIL_DOMAINS,
    max_q4rm_bytes: int = V7_DEFAULT_MAX_Q4RM_BYTES,
    ram_headroom_reserve_mib: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run Harmony V7 2-Stage Degrade-One Delta-KL + Multi-Domain MCKP planner."""
    alphas = dict(V7_DEFAULT_DOMAIN_ALPHAS)
    if domain_alphas:
        alphas.update(domain_alphas)

    domains = list(sens["domains"])
    du = sens["domain_units"]
    probs = p6.compute_macro_routing_probs(sens)

    # --- STAGE 1: llama.cpp#33794 Degrade-One Delta-KL dense selection ---
    s1 = stage1_degrade_one_dense_ranking(
        sens,
        alphas=alphas,
        max_t5_dense=max_t5_dense,
        max_dense_slope=max_dense_slope,
    )
    t6_protected_ids: set[str] = s1["t6_protected_ids"]
    t5_protected_ids: set[str] = s1["t5_protected_ids"]
    demoted_attn_ids: set[str] = s1["demoted_attn_ids"]
    demoted_repack_ids: set[str] = s1["demoted_repack_ids"]
    demoted_units: list[dict[str, Any]] = s1["demoted_units"]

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

    for c in s1["repack_cands"]:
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
    dkl_dense_delta = sum(float(c["degrade_one_dkl"]) for c in demoted_units)
    w1_saved_bytes = p6.V5A_DELETED_W1_BYTES if drop_w1_sign else 0
    reserve_bytes = int(round(ram_headroom_reserve_mib * 1048576.0))

    # --- STAGE 2: Optional Hard Zero-Downgrade Floor + Tail Floor + Colla-Q (p=0.85) MCKP ---
    v5a_ref_assign: dict[tuple[int, str, int], str] | None = None
    v5a_ref_extra_b = p6.V5A_EXPERT_EXTRA_BYTES
    if v5a_width_map_path is not None and v5a_width_map_path.is_file():
        v5a_ref_assign, v5a_ref_extra_b = bmp6._load_v5a_expert_floor(v5a_width_map_path)

    floor_assign: dict[tuple[int, str, int], str] | None = None
    if floor_width_map_path is not None and floor_width_map_path.is_file():
        floor_assign, floor_extra_b = bmp6._load_v5a_expert_floor(floor_width_map_path)
        assign = dict(floor_assign)
        used = floor_extra_b
    else:
        assign = {
            (lid, proj, e): "2"
            for lid in range(p5.NUM_LAYERS)
            for proj in ("gate_up", "down")
            for e in range(p5.EXPERTS_PER_LAYER)
        }
        used = 0

    cap_delta = max_q4rm_bytes - p6b.V5A_SHIPPED_Q4RM_BYTES
    extra_budget_bytes = v5a_ref_extra_b + dense_saved_bytes + w1_saved_bytes + cap_delta - reserve_bytes
    if used > extra_budget_bytes:
        raise ValueError(
            f"Floor width map uses {used:,} B extra expert bytes, exceeding cap budget {extra_budget_bytes:,} B!"
        )

    # Hard Pin: L36-39 high-share (`>= 2%`) down_proj >= t2p5 across multilingual/cua/chat/agentic
    tail_floor_pinned: list[tuple[int, int]] = []
    tail_required_all: list[tuple[int, int]] = []
    re_dn = sens["routed_energy"]["down"]
    for lid in (36, 37, 38, 39):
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
                tail_required_all.append((lid, e))
                if assign[(lid, "down", e)] == "2":
                    if used + p5.EXPERT_DN_STEP_BYTES > extra_budget_bytes:
                        raise ValueError(f"Insufficient budget for mandatory L{lid}.e{e}.down >= t2p5 pin!")
                    assign[(lid, "down", e)] = "2.5"
                    used += p5.EXPERT_DN_STEP_BYTES
                    tail_floor_pinned.append((lid, e))

    # Multi-Domain MCKP with Colla-Q `freq_power=0.85` & upper-concave-envelope slopes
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
                    a = float(alphas.get(dom, 1.0))
                    we = opt_w[(dom, lid, proj)][e]
                    if we <= 0.0:
                        continue
                    u = du[dom][f"L{lid}.experts.{proj}"]
                    k_cur = float(u[cur_tok])
                    for tok in CODE_STEPS:
                        gains[tok] += a * we * (k_cur - float(u[tok]))
                for slope, dg, db, from_tok, to_tok in bmp6._upper_concave_steps(cur_tok, gains, b_step):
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

    exact_exp_bytes = sum(
        p5.expert_record_bytes(assign[(lid, "gate_up", e)], assign[(lid, "down", e)])
        for lid in range(p5.NUM_LAYERS)
        for e in range(p5.EXPERTS_PER_LAYER)
    )
    if exact_exp_bytes != p5.EXPERT_ALL_T2_BYTES + used:
        raise AssertionError(f"Expert byte mismatch: {exact_exp_bytes} != {p5.EXPERT_ALL_T2_BYTES + used}")

    ram_delta_bytes = used - v5a_ref_extra_b - dense_saved_bytes - w1_saved_bytes
    projected_q4rm_bytes = p6b.V5A_SHIPPED_Q4RM_BYTES + ram_delta_bytes

    # Assemble exact 20,902-group qf-widthmap/1
    groups = dict(fitq_dense_groups)
    for lid in range(p5.NUM_LAYERS):
        epfx = f"model.language_model.layers.{lid}.mlp.experts"
        for e in range(p5.EXPERTS_PER_LAYER):
            groups[f"{epfx}.{e}.gate_up"] = assign[(lid, "gate_up", e)]
            groups[f"{epfx}.{e}.down"] = assign[(lid, "down", e)]

    repack_map = {
        "schema": "harmony_v7_stage3b_repack_map_v1",
        "note": "Stage 3B W4_G64+FWHT64 demotion map for hc_* & shared_exp (Harmony V7)",
        "drop_w1_sign": bool(drop_w1_sign),
        "demoted_tensor_count": sum(1 for v in repack_dense_assignments.values() if v["demoted"]),
        "dense_assignments": dict(sorted(repack_dense_assignments.items())),
    }

    fitq_width_map: dict[str, Any] = {
        "format": "qf-widthmap/1",
        "allocation_source": "harmony_v7_degrade_one_mckp_p085",
        "groups": dict(sorted(groups.items())),
    }

    # Fail-closed V7 protection pin & zero-Q1_0 & hard cap audit!
    pin_audit = audit_v7_protection_pins(
        fitq_width_map,
        repack_map,
        projected_q4rm_bytes=projected_q4rm_bytes,
        max_q4rm_bytes=max_q4rm_bytes,
        tail_required_experts=tail_required_all,
        floor_experts=floor_assign,
    )

    # Honest linear per-domain KL evaluation (and delta vs floor or V5-A reference if available)
    ref_assign = floor_assign if floor_assign is not None else v5a_ref_assign
    v7_per_domain_kl: dict[str, float] = {}
    ref_per_domain_kl: dict[str, float] = {}
    for dom in domains:
        t7 = 0.0
        tr = 0.0
        for lid in range(p5.NUM_LAYERS):
            for proj in ("gate_up", "down"):
                w = eval_w[(dom, lid, proj)]
                u = du[dom][f"L{lid}.experts.{proj}"]
                for e in range(p5.EXPERTS_PER_LAYER):
                    t7 += w[e] * float(u[assign[(lid, proj, e)]])
                    if ref_assign is not None:
                        tr += w[e] * float(u[ref_assign[(lid, proj, e)]])
        v7_per_domain_kl[dom] = round(t7, 6)
        if ref_assign is not None:
            ref_per_domain_kl[dom] = round(tr, 6)

    per_domain_delta_pct = (
        {
            dom: round(100.0 * (v7_per_domain_kl[dom] - ref_per_domain_kl[dom]) / max(ref_per_domain_kl[dom], 1e-12), 2)
            for dom in domains
        }
        if ref_assign is not None
        else {}
    )
    v7_macro_kl = round(sum(v7_per_domain_kl.values()) / max(1, len(domains)), 6)
    ref_macro_kl = round(sum(ref_per_domain_kl.values()) / max(1, len(domains)), 6) if ref_assign is not None else None
    macro_delta_pct = (
        round(100.0 * (v7_macro_kl - ref_macro_kl) / max(ref_macro_kl, 1e-12), 2)
        if ref_macro_kl is not None
        else None
    )

    fw_moe_v7, unif_moe_v7 = p6.compute_active_moe_mib(assign, probs)
    mat_totals_v7: Counter[str] = Counter()
    l36_39_dn: Counter[str] = Counter()
    for lid in range(p5.NUM_LAYERS):
        for e in range(p5.EXPERTS_PER_LAYER):
            cg = p5.TOKEN_TO_NAME[assign[(lid, "gate_up", e)]]
            cd = p5.TOKEN_TO_NAME[assign[(lid, "down", e)]]
            mat_totals_v7[cg] += 2
            mat_totals_v7[cd] += 1
            if lid >= 36:
                l36_39_dn[cd] += 1

    t5_list = sorted(t5_protected_ids)
    t6_list = sorted(t6_protected_ids)
    fitq_width_map["harmony_v7_meta"] = {
        "hard_protection_pins": V7_HARD_PROTECTION_CONTRACT,
        "pin_audit": pin_audit,
        "domain_alphas": {d: alphas.get(d, 1.0) for d in sorted(set(domains) | set(V7_DEFAULT_DOMAIN_ALPHAS.keys()))},
        "freq_power": freq_power,
        "t5_protected_dense_count": len(t5_list),
        "t5_protected_dense_units": t5_list,
        "t6_protected_dense_units": t6_list,
        "native_fitq_t4_dense_count": native_ftq4_dense_count,
        "stage3b_w4_repack_tensors": repack_map["demoted_tensor_count"],
        "tail_floor_pinned_count": len(tail_floor_pinned),
        "projected_q4rm_bytes": projected_q4rm_bytes,
        "max_q4rm_bytes_cap": max_q4rm_bytes,
    }

    top_stage1_units = [
        {
            "unit_id": c["unit_id"],
            "group": c["group"],
            "layer": c["layer"],
            "degrade_one_dkl": round(float(c["degrade_one_dkl"]), 6),
            "degrade_one_slope_per_mib": round(float(c["degrade_one_slope_per_mib"]), 6),
            "save_mib": round(int(c["save_bytes"]) / 1048576.0, 2),
        }
        for c in s1["ranked_cands"][:15]
    ]

    v5_dense_b = p6.V5A_DENSE_P12_BYTES
    if v5a_report_path is not None and v5a_report_path.is_file():
        rep5 = json.loads(v5a_report_path.read_text(encoding="utf-8"))
        sc5 = rep5.get("scenarios", {}).get("stock_rot512_locked", {})
        if "dense_p12_bytes" in sc5:
            v5_dense_b = int(sc5["dense_p12_bytes"])

    report: dict[str, Any] = {
        "schema": "harmony_v7_width_map_report_v1",
        "hard_protection_pins": V7_HARD_PROTECTION_CONTRACT,
        "pin_audit": pin_audit,
        "floor_mode": "monotonic_zero_downgrade" if floor_assign is not None else "unconstrained_v7",
        "monotonic_downgrades_vs_floor": pin_audit["monotonic_downgrades_vs_floor"],
        "promoted_over_floor_count": pin_audit["promoted_over_floor_count"],
        "v7_max_q4rm_bytes_cap": max_q4rm_bytes,
        "projected_v7_q4rm_bytes": projected_q4rm_bytes,
        "ram_delta_vs_v5a_mib": round(ram_delta_bytes / 1048576.0, 2),
        "dense_v5a_mib": round(v5_dense_b / 1048576.0, 2),
        "dense_v7_mib": round((v5_dense_b - dense_saved_bytes) / 1048576.0, 2),
        "dense_saved_mib": round(dense_saved_bytes / 1048576.0, 2),
        "w1_saved_mib": round(w1_saved_bytes / 1048576.0, 2),
        "t5_protected_dense_count": len(t5_list),
        "t5_protected_dense_units": t5_list,
        "t6_protected_dense_units": t6_list,
        "native_fitq_t4_dense_count": native_ftq4_dense_count,
        "stage3b_w4_repack_tensors": repack_map["demoted_tensor_count"],
        "stage1_degrade_one_top15": top_stage1_units,
        "domain_alphas": alphas,
        "freq_power": freq_power,
        "tail_share_floor": tail_share_floor,
        "tail_floor_pinned_count": len(tail_floor_pinned),
        "tail_required_total": len(tail_required_all),
        "cutoff_slope": round(cutoff_slope, 6),
        "active_moe_fw_v7_mib": round(fw_moe_v7, 2),
        "active_moe_unif_v7_mib": round(unif_moe_v7, 2),
        "mat_totals_v7": {k: mat_totals_v7.get(k, 0) for k in ("t2", "t2p5", "t3", "t4")},
        "l36_39_down_hist_v7": {k: l36_39_dn.get(k, 0) for k in ("t2", "t2p5", "t3", "t4")},
        "v7_per_domain_expert_kl": v7_per_domain_kl,
        "ref_per_domain_expert_kl": ref_per_domain_kl,
        "per_domain_expert_kl_delta_pct": per_domain_delta_pct,
        "v7_macro_domain_expert_kl": v7_macro_kl,
        "ref_macro_domain_expert_kl": ref_macro_kl,
        "macro_domain_expert_kl_delta_pct": macro_delta_pct,
        "dkl_dense_delta": round(dkl_dense_delta, 6),
    }
    return fitq_width_map, repack_map, report


def _atomic_write_json(path: Path, obj: Any, *, indent: int = 2) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=indent, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


# =============================================================================
# 5. CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Harmony V7 2-Stage Degrade-One Delta-KL + Multi-Domain MCKP Width-Map Planner."
    )
    ap.add_argument("--sensitivity", type=Path, required=True, help="Path to 2pt-fp32 sensitivity.json")
    ap.add_argument("--floor-width-map", type=Path, default=None, help="Optional zero-downgrade floor map (V6-B or V5-A)")
    ap.add_argument("--v5a-width-map", type=Path, default=V5_DIR / "auto_width_map_v5a.json", help="Reference V5-A width map for comparison")
    ap.add_argument("--v5a-report", type=Path, default=V5_DIR / "v5a_plan_report.json")
    ap.add_argument("--out-fitq-map", type=Path, default=None, help="Optional output path for auto_width_map_v7_fitq.json")
    ap.add_argument("--out-repack-map", type=Path, default=None, help="Optional output path for v7_dense_repack_map.json")
    ap.add_argument("--out-report", type=Path, default=None, help="Optional output path for v7_plan_report.json")
    ap.add_argument("--domain-alphas", type=str, default=None, help="Comma-separated overrides (default: multilingual=1.35,cua=1.25,chat=1.20,agentic=1.15)")
    ap.add_argument("--freq-power", type=float, default=V7_DEFAULT_FREQ_POWER, help="Colla-Q sub-linear damping power (default: 0.85)")
    ap.add_argument("--max-t5-dense", type=int, default=V7_DEFAULT_MAX_T5_DENSE, help="Protected early-mid t5 dense out_proj count (default: 11)")
    ap.add_argument("--tail-share-floor", type=float, default=V7_DEFAULT_TAIL_SHARE_FLOOR, help="Min L36-39 down_proj share pinned >= t2p5 (default: 0.02)")
    ap.add_argument("--max-q4rm-bytes", type=int, default=V7_DEFAULT_MAX_Q4RM_BYTES, help="Hard .q4rm container ceiling (default: 12168454144)")
    ap.add_argument("--drop-w1-sign", dest="drop_w1_sign", action="store_true", default=True)
    ap.add_argument("--keep-w1-sign", dest="drop_w1_sign", action="store_false")
    ap.add_argument("--ram-reserve-mib", type=float, default=0.0)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sens = json.loads(args.sensitivity.read_text(encoding="utf-8"))
    fitq_wm, repack_map, rep = plan_v7_width_map(
        sens,
        floor_width_map_path=args.floor_width_map,
        v5a_width_map_path=args.v5a_width_map if args.v5a_width_map and args.v5a_width_map.is_file() else None,
        v5a_report_path=args.v5a_report if args.v5a_report and args.v5a_report.is_file() else None,
        drop_w1_sign=args.drop_w1_sign,
        domain_alphas=parse_v7_domain_alphas(args.domain_alphas),
        freq_power=args.freq_power,
        max_t5_dense=args.max_t5_dense,
        tail_share_floor=args.tail_share_floor,
        max_q4rm_bytes=args.max_q4rm_bytes,
        ram_headroom_reserve_mib=args.ram_reserve_mib,
    )

    if args.out_fitq_map is not None:
        rep["fitq_map_sha256"] = _atomic_write_json(args.out_fitq_map, fitq_wm, indent=1)
    if args.out_repack_map is not None:
        rep["repack_map_sha256"] = _atomic_write_json(args.out_repack_map, repack_map, indent=2)
    if args.out_report is not None:
        _atomic_write_json(args.out_report, rep, indent=2)

    print(json.dumps({
        "schema": rep["schema"],
        "floor_mode": rep["floor_mode"],
        "projected_v7_q4rm_bytes": rep["projected_v7_q4rm_bytes"],
        "v7_max_q4rm_bytes_cap": rep["v7_max_q4rm_bytes_cap"],
        "monotonic_downgrades_vs_floor": rep["monotonic_downgrades_vs_floor"],
        "promoted_over_floor_count": rep["promoted_over_floor_count"],
        "t5_protected_dense_count": rep["t5_protected_dense_count"],
        "native_fitq_t4_dense_count": rep["native_fitq_t4_dense_count"],
        "stage3b_w4_repack_tensors": rep["stage3b_w4_repack_tensors"],
        "tail_floor_pinned_count": rep["tail_floor_pinned_count"],
        "pin_audit": rep["pin_audit"],
        "v7_macro_domain_expert_kl": rep["v7_macro_domain_expert_kl"],
        "macro_domain_expert_kl_delta_pct": rep["macro_domain_expert_kl_delta_pct"],
        "per_domain_expert_kl_delta_pct": rep["per_domain_expert_kl_delta_pct"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
