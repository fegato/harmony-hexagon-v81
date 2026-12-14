#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""plan_v5a_width_map.py — Locked Harmony V5-A Width-Map Optimizer & Exact On-Device RAM Planner.

Computes exact on-device Harmony `.q4rm` Tier-1 RAM bytes for V4 vs V5-A on
Qwen4-35B-A3B (`40` layers: `30` GDN + `10` QSA, `256` routed experts/layer),
audits Pareto dominance of protected `t5`/`t6` attention output matrices against
marginal expert upgrades on real `sensitivity.json` (`2pt-fp32`, `20.0x`
nonzero-median routed-energy winsorization matching `fitq v1.0.4`), and
reinvests 100% of reclaimed native `FTQ1-t4` dense RAM into MoE experts
(`t2 -> t2.5 -> t3 -> t4`) across all 40 layers (rescuing starved `L24-L39`
`down_proj` & `gate_up` experts) while keeping total Tier-1 RAM strictly
`<=` shipped V4 (`10.1606 GiB`, `+0.839 GiB` headroom below `11.0 GiB`).

Key Hardware Contract Handled Explicitly (`export_ac_dense_sidecars.py:725-728`):
  - Under unmodified `fitq v1.0.4 --rot-in-max 512` (HF grouped GDN V-heads),
    `30x in_proj_qkv`, `30x in_proj_z`, `10x self_attn.q_proj`, and ALL `t4`
    `self_attn.o_proj` pack natively as zero-dequant `FTQ1-t4` (`0` fallbacks).
  - `linear_attn.out_proj` (`[2048, 4096]`) requires `rot_in <= 128` to commute
    with 128-col grouped->tiled GDN V-head permutation; with stock `rot_in=512`
    it safely falls back to `W6_G64`/`Q8_G64`.
  - Therefore:
      * `--mode stock-rot512` (LOCKED SAFE DEFAULT): guarantees `0` RAM
        overshoot under unmodified `fitq v1.0.4` (`+289.78 MiB` reclaimed on
        `75` zero-fallback native `FTQ1-t4` mats, keeping all `30` GDN
        `out_proj` at `t5` for free `-0.00213` dense KL gain).
      * `--mode out-proj-rot128`: full `86`/`90`-mat native `FTQ1-t4` plan
        when `linear_attn.out_proj` is encoded with `rot_in=128` (reclaiming
        `+334.49` to `+351.47 MiB`, including strictly Pareto-dominated
        `L21/L22/L25 linear_attn.out_proj` at `0.000072-0.000074 KL/MiB`).
  - Both modes (plus V4 baseline and ablations) are compared side-by-side in
    `v5a_plan_report.json`.

Zero third-party dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import statistics
from typing import Any

# ---------------------------------------------------------------------------
# Exact Harmony Qwen4-35B-A3B & `.q4rm` Binary Constants
# ---------------------------------------------------------------------------

NUM_LAYERS = 40
EXPERTS_PER_LAYER = 256
QSA_LAYERS = frozenset(range(3, NUM_LAYERS, 4))  # {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
GDN_LAYERS = frozenset(i for i in range(NUM_LAYERS) if i not in QSA_LAYERS)

# Exact V2/V4 dense TILE32 split matching `hw_quant/v4/export_ac_dense_sidecars.py:178-179`
V2_HI_LAYERS_Q8 = frozenset((0, 1, 38, 39))
V2_SSM_OUT_W6_LAYERS = frozenset((2, 4, 5, 6, 8, 9, 10, 14, 16, 18, 20))

# Exact shipped V4 AC (`Qwen4-35B-A3B-Harmony-V4_fitq_10g_ac.q4rm`) verified byte totals
# (re-verified dynamically when local V4 artifacts exist; exact fallback for remote hosts)
V4_DENSE_RAW_BYTES_FALLBACK = 1_699_098_624   # 1,620.39 MiB (ac_dense_all.q4sc + 20 KiB kv_v_center)
V4_DENSE_P12_BYTES_FALLBACK = 1_671_958_528   # 1,594.50 MiB (post lossless HVX_P12_BF16)
V4_LM_HEAD_W6_BYTES = 397_312_000             # 378.91 MiB (`[248320, 2048]` W6_G64 TILE32)
V4_RUNTIME_FIXED_BYTES = 271 * 1024 * 1024    # 271.00 MiB (60M GDN FP32 + 62M KV@4K + 149M scratch)
RM11_MEM_AVAIL_GIB = 11.0

# Exact FITQ v1.0.4 winsorization & code-word parameters
V104_WINSOR_MULT = 20.0
PARETO_SAFETY_MARGIN = 0.85  # Only demote protected t5 mat if dKL/MiB < 0.85 * marginal expert slope
BOUNDARY_PROTECT_LAYERS = frozenset((0, 1))  # Protect L0 & L1 (Engram PLE boundary) from dense demotion

WC_BY_TOKEN: dict[str, int] = {
    "2": 16,
    "2.5": 20,
    "3": 24,
    "4": 32,
}
TOKEN_TO_NAME: dict[str, str] = {
    "2": "t2",
    "2.5": "t2p5",
    "3": "t3",
    "4": "t4",
}

Q4_ALIGN_VEC = 128
Q4_ALIGN_PAGE = 4096

# Protected top-4 QSA o_proj layers that remain `t6` in `model.fitq` (Q8_G64 on device)
TOP4_QSA_T6_LAYERS = frozenset((7, 11, 15, 19))


def align_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def ftq1_matrix_bytes(
    n_rows: int,
    n_cols: int,
    w_c: int,
    *,
    has_in_signs: bool = True,
    has_out_signs: bool = True,
) -> int:
    """Bit-exact 128B-aligned FTQ1 matrix blob size matching `export_ac_dense_sidecars.py:636`."""
    if n_rows <= 0 or (n_rows % 512) != 0:
        raise ValueError(f"FTQ1 requires n_rows % 512 == 0, got {n_rows}")
    if n_cols <= 0 or (n_cols % 16) != 0:
        raise ValueError(f"FTQ1 requires n_cols % 16 == 0, got {n_cols}")
    tiles_off = 128
    tiles_bytes = (n_rows // 16) * (n_cols // 16) * w_c * 4
    srow_off = align_up(tiles_off + tiles_bytes, Q4_ALIGN_VEC)
    cur = srow_off + n_rows * 2
    if has_in_signs:
        cur = align_up(cur, Q4_ALIGN_VEC) + (n_cols // 8)
    if has_out_signs:
        cur = align_up(cur, Q4_ALIGN_VEC) + (n_rows // 8)
    return align_up(cur, Q4_ALIGN_VEC)


def expert_record_bytes(gu_token: str, dn_token: str) -> int:
    """Exact 4 KiB page-aligned Harmony `.q4rm` expert record size."""
    bg = ftq1_matrix_bytes(512, 2048, WC_BY_TOKEN[gu_token], has_in_signs=True, has_out_signs=True)
    bu = bg
    bd = ftq1_matrix_bytes(2048, 512, WC_BY_TOKEN[dn_token], has_in_signs=True, has_out_signs=True)
    return align_up(bg + bu + bd, Q4_ALIGN_PAGE)


EXPERT_T2_RECORD_BYTES = expert_record_bytes("2", "2")      # 794,624 B (776 KiB)
EXPERT_ALL_T2_BYTES = NUM_LAYERS * EXPERTS_PER_LAYER * EXPERT_T2_RECORD_BYTES  # 8,136,949,760 B (7,760 MiB)
EXPERT_GU_STEP_BYTES = 131_072  # +128 KiB per +0.5 bpw on fused gate_up (2 mats)
EXPERT_DN_STEP_BYTES = 65_536   # +64 KiB per +0.5 bpw on down (1 mat)

# Sanity-check exact additivity at import time
assert EXPERT_T2_RECORD_BYTES == 794_624
assert expert_record_bytes("2.5", "2") == EXPERT_T2_RECORD_BYTES + EXPERT_GU_STEP_BYTES
assert expert_record_bytes("3", "2") == EXPERT_T2_RECORD_BYTES + 2 * EXPERT_GU_STEP_BYTES
assert expert_record_bytes("4", "2") == EXPERT_T2_RECORD_BYTES + 4 * EXPERT_GU_STEP_BYTES
assert expert_record_bytes("2", "2.5") == EXPERT_T2_RECORD_BYTES + EXPERT_DN_STEP_BYTES
assert expert_record_bytes("2", "3") == EXPERT_T2_RECORD_BYTES + 2 * EXPERT_DN_STEP_BYTES
assert expert_record_bytes("2", "4") == EXPERT_T2_RECORD_BYTES + 4 * EXPERT_DN_STEP_BYTES


def tile32_q8_bytes(n_rows: int, n_cols: int) -> int:
    return (n_rows // 32) * 33 * n_cols


def tile32_w6_bytes(n_rows: int, n_cols: int) -> int:
    return (n_rows // 32) * 25 * n_cols


def v4_dense_attn_matrix_spec(layer: int, subkey: str) -> dict[str, Any]:
    """Return exact V4 on-device format, bytes, and native FTQ1-t4 bytes for an attn/GDN mat."""
    if subkey in ("linear_attn.in_proj_qkv", "self_attn.q_proj"):
        n_rows, n_cols = 8192, 2048
        use_w6 = layer not in V2_HI_LAYERS_Q8
    elif subkey == "linear_attn.in_proj_z":
        n_rows, n_cols = 4096, 2048
        use_w6 = layer not in V2_HI_LAYERS_Q8
    elif subkey == "linear_attn.out_proj":
        n_rows, n_cols = 2048, 4096
        use_w6 = layer in V2_SSM_OUT_W6_LAYERS
    elif subkey == "self_attn.o_proj":
        n_rows, n_cols = 2048, 4096
        use_w6 = False
    else:
        raise ValueError(f"Unsupported attn/GDN dense subkey: {subkey}")

    v4_fmt = "W6_G64" if use_w6 else "Q8_G64"
    v4_bytes = tile32_w6_bytes(n_rows, n_cols) if use_w6 else tile32_q8_bytes(n_rows, n_cols)
    ftq_bytes = ftq1_matrix_bytes(n_rows, n_cols, WC_BY_TOKEN["4"], has_in_signs=True, has_out_signs=True)
    return {
        "layer": layer,
        "subkey": subkey,
        "name": f"model.language_model.layers.{layer}.{subkey}",
        "shape": [n_rows, n_cols],
        "v4_fmt": v4_fmt,
        "v4_bytes": v4_bytes,
        "ftq1_t4_bytes": ftq_bytes,
        "reclaim_bytes": v4_bytes - ftq_bytes,
        "reclaim_mib": round((v4_bytes - ftq_bytes) / 1048576.0, 4),
    }


def build_all_110_attn_specs() -> list[dict[str, Any]]:
    """Return exact specs for all 110 dense attention/GDN projections across 40 layers."""
    out: list[dict[str, Any]] = []
    for lid in range(NUM_LAYERS):
        if lid in GDN_LAYERS:
            for sk in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"):
                out.append(v4_dense_attn_matrix_spec(lid, sk))
        else:
            for sk in ("self_attn.q_proj", "self_attn.o_proj"):
                out.append(v4_dense_attn_matrix_spec(lid, sk))
    assert len(out) == 110
    return out


# ---------------------------------------------------------------------------
# Real `sensitivity.json` Per-Expert Winsorized Weighting & Concave MCKP Solver
# ---------------------------------------------------------------------------

def compute_per_expert_weights(
    sens: dict[str, Any],
    *,
    winsor_mult: float = V104_WINSOR_MULT,
) -> dict[tuple[int, str], list[float]]:
    """Compute per-(layer, proj) normalized 256-expert importance weights with 20x winsorization.

    Matches `fitq v1.0.4` (`_ROUTED_ENERGY_MAX_MEDIAN_MULT = 20.0`):
      1. For each domain, cap routed_energy at `20.0 * median(nonzero)` and normalize to sum 1.
      2. Average domain-normalized energy evenly across all 7 domains (domain-balanced macro).
      3. Modulate by per-expert quantization error ratio `err_e / mean(err)`.
      4. Apply `20.0x` nonzero-median winsorization on the combined profile and normalize to sum 1
         so `sum_e w_e * KL_unit(code) == KL_unit(code)` when all 256 experts share `code`.
    """
    domains: list[str] = list(sens["domains"])
    re_map = sens["routed_energy"]
    err_map = sens["expert_errors"]
    weights: dict[tuple[int, str], list[float]] = {}

    for lid in range(NUM_LAYERS):
        for proj in ("gate_up", "down"):
            tot_e = [0.0] * EXPERTS_PER_LAYER
            for dom in domains:
                arr = re_map[proj][dom][str(lid)]
                nz = [float(v) for v in arr if float(v) > 0.0]
                if not nz:
                    continue
                cap = winsor_mult * statistics.median(nz)
                cl = [min(float(v), cap) for v in arr]
                s = sum(cl)
                if s > 0.0:
                    inv_s = 1.0 / s
                    for e in range(EXPERTS_PER_LAYER):
                        tot_e[e] += cl[e] * inv_s

            errs = [float(x) for x in err_map[f"L{lid}.experts.{proj}"]]
            mean_err = (sum(errs) / len(errs)) if errs else 1.0
            if mean_err <= 0.0:
                mean_err = 1.0
            raw = [tot_e[e] * (errs[e] / mean_err) for e in range(EXPERTS_PER_LAYER)]
            nz2 = [v for v in raw if v > 0.0]
            if nz2:
                cap2 = winsor_mult * statistics.median(nz2)
                raw = [min(v, cap2) for v in raw]
            s_raw = sum(raw)
            if s_raw <= 0.0:
                weights[(lid, proj)] = [1.0 / EXPERTS_PER_LAYER] * EXPERTS_PER_LAYER
            else:
                inv_r = 1.0 / s_raw
                weights[(lid, proj)] = [v * inv_r for v in raw]
    return weights


def build_sorted_expert_steps(
    sens: dict[str, Any],
    expert_weights: dict[tuple[int, str], list[float]],
) -> tuple[list[tuple[float, float, int, int, str, int, str]], float]:
    """Build globally optimal marginal `dKL / dMiB` steps across all 20,480 expert items.

    Verifies strict concavity `(KL(2)-KL(2.5))/0.5 > (KL(2.5)-KL(3))/0.5 > (KL(3)-KL(4))/1.0`
    on every `(layer, proj)` unit so greedy marginal selection equals the exact continuous
    MCKP global optimum (within <= 128 KiB integer granularity).
    """
    units = sens["units"]
    steps: list[tuple[float, float, int, int, str, int, str]] = []
    all_t2_kl = 0.0

    for lid in range(NUM_LAYERS):
        for proj in ("gate_up", "down"):
            u = units[f"L{lid}.experts.{proj}"]
            k2, k25, k3, k4 = float(u["2"]), float(u["2.5"]), float(u["3"]), float(u["4"])
            s1, s2, s3 = (k2 - k25) / 0.5, (k25 - k3) / 0.5, (k3 - k4) / 1.0
            if not (s1 > s2 > s3 > 0.0):
                raise ValueError(f"Non-concave sensitivity curve at L{lid}.{proj}: {s1}, {s2}, {s3}")
            all_t2_kl += k2
            b_step = EXPERT_GU_STEP_BYTES if proj == "gate_up" else EXPERT_DN_STEP_BYTES
            mib_step = b_step / 1048576.0
            w_arr = expert_weights[(lid, proj)]
            for e in range(EXPERTS_PER_LAYER):
                we = w_arr[e]
                if we <= 0.0:
                    continue
                d1 = we * (k2 - k25)
                d2 = we * (k25 - k3)
                d3 = we * (k3 - k4)
                steps.append((d1 / mib_step, d1, b_step, lid, proj, e, "2.5"))
                steps.append((d2 / mib_step, d2, b_step, lid, proj, e, "3"))
                steps.append((d3 / (2.0 * mib_step), d3, 2 * b_step, lid, proj, e, "4"))

    # Deterministic tie-breaking by (-slope, layer, proj, expert, code)
    steps.sort(key=lambda x: (-x[0], x[3], x[4], x[5], x[6]))
    return steps, all_t2_kl


def solve_expert_allocation(
    steps: list[tuple[float, float, int, int, str, int, str]],
    all_t2_kl: float,
    extra_budget_bytes: int,
) -> dict[str, Any]:
    """Solve optimal `{2, 2.5, 3, 4}` expert allocation within `extra_budget_bytes` over all-t2."""
    assign: dict[tuple[int, str, int], str] = {
        (lid, proj, e): "2"
        for lid in range(NUM_LAYERS)
        for proj in ("gate_up", "down")
        for e in range(EXPERTS_PER_LAYER)
    }
    used = 0
    saved_kl = 0.0
    cutoff_slope = 0.0

    for slope, dkl, db, lid, proj, e, new_tok in steps:
        if used + db <= extra_budget_bytes:
            used += db
            saved_kl += dkl
            assign[(lid, proj, e)] = new_tok
            cutoff_slope = slope

    # Verify exact byte sum via independent 4 KiB record accounting!
    exact_exp_bytes = 0
    for lid in range(NUM_LAYERS):
        for e in range(EXPERTS_PER_LAYER):
            exact_exp_bytes += expert_record_bytes(assign[(lid, "gate_up", e)], assign[(lid, "down", e)])
    assert exact_exp_bytes == EXPERT_ALL_T2_BYTES + used, (
        f"Byte reconciliation mismatch: {exact_exp_bytes} != {EXPERT_ALL_T2_BYTES + used}"
    )

    proj_counts: dict[str, dict[str, int]] = {
        "gate": {"t2": 0, "t2p5": 0, "t3": 0, "t4": 0},
        "up": {"t2": 0, "t2p5": 0, "t3": 0, "t4": 0},
        "down": {"t2": 0, "t2p5": 0, "t3": 0, "t4": 0},
    }
    mat_totals: dict[str, int] = {"t2": 0, "t2p5": 0, "t3": 0, "t4": 0}
    l24_39_down: dict[str, int] = {"t2": 0, "t2p5": 0, "t3": 0, "t4": 0}
    l24_39_gate_up: dict[str, int] = {"t2": 0, "t2p5": 0, "t3": 0, "t4": 0}
    per_layer: dict[str, dict[str, dict[str, int]]] = {}

    for lid in range(NUM_LAYERS):
        lg = Counter(TOKEN_TO_NAME[assign[(lid, "gate_up", e)]] for e in range(EXPERTS_PER_LAYER))
        ld = Counter(TOKEN_TO_NAME[assign[(lid, "down", e)]] for e in range(EXPERTS_PER_LAYER))
        per_layer[f"L{lid:02d}"] = {
            "gate_up": {k: lg.get(k, 0) for k in ("t2", "t2p5", "t3", "t4")},
            "down": {k: ld.get(k, 0) for k in ("t2", "t2p5", "t3", "t4")},
        }
        for cname in ("t2", "t2p5", "t3", "t4"):
            ng = lg.get(cname, 0)
            nd = ld.get(cname, 0)
            proj_counts["gate"][cname] += ng
            proj_counts["up"][cname] += ng
            proj_counts["down"][cname] += nd
            mat_totals[cname] += 2 * ng + nd
            if lid >= 24:
                l24_39_down[cname] += nd
                l24_39_gate_up[cname] += 2 * ng

    non_starved_layers_dn = sum(
        1 for lid in range(24, NUM_LAYERS) if per_layer[f"L{lid:02d}"]["down"]["t2"] < EXPERTS_PER_LAYER
    )
    non_starved_layers_gu = sum(
        1 for lid in range(24, NUM_LAYERS) if per_layer[f"L{lid:02d}"]["gate_up"]["t2"] < EXPERTS_PER_LAYER
    )

    return {
        "assign": assign,
        "extra_bytes": used,
        "extra_mib": round(used / 1048576.0, 3),
        "expert_bytes": exact_exp_bytes,
        "expert_mib": round(exact_exp_bytes / 1048576.0, 2),
        "expert_gib": round(exact_exp_bytes / 1073741824.0, 4),
        "expert_kl": round(all_t2_kl - saved_kl, 6),
        "expert_kl_saved_vs_t2": round(saved_kl, 6),
        "cutoff_slope_kl_per_mib": round(cutoff_slope, 6),
        "mat_totals": mat_totals,
        "proj_counts": proj_counts,
        "l24_39_down_mats": l24_39_down,
        "l24_39_gate_up_mats": l24_39_gate_up,
        "l24_39_promoted_down": sum(l24_39_down[k] for k in ("t2p5", "t3", "t4")),
        "l24_39_promoted_gate_up": sum(l24_39_gate_up[k] for k in ("t2p5", "t3", "t4")),
        "l24_39_non_starved_layers_down": non_starved_layers_dn,
        "l24_39_non_starved_layers_gate_up": non_starved_layers_gu,
        "per_layer": per_layer,
    }


# ---------------------------------------------------------------------------
# V4 Baseline & V5-A Joint Dense + Expert Pareto Planning
# ---------------------------------------------------------------------------

def load_v4_baseline_metrics(
    sens: dict[str, Any],
    expert_weights: dict[tuple[int, str], list[float]],
    *,
    p12_report_path: Path | None = None,
    extract_report_path: Path | None = None,
    dense_sidecar_json_path: Path | None = None,
) -> dict[str, Any]:
    """Compute exact V4 AC shipped Tier-1 RAM & predicted KL on `sensitivity.json`."""
    units = sens["units"]
    dense_p12_bytes = V4_DENSE_P12_BYTES_FALLBACK
    dense_raw_bytes = V4_DENSE_RAW_BYTES_FALLBACK
    if p12_report_path and p12_report_path.is_file():
        p12 = json.loads(p12_report_path.read_text(encoding="utf-8"))
        dense_p12_bytes = int(p12["dense_new_bytes"])
        dense_raw_bytes = int(p12["dense_old_bytes"])

    # Verify our analytical 110-matrix V4 table matches shipped ac_dense_all.q4sc.json if present
    attn_110 = build_all_110_attn_specs()
    if dense_sidecar_json_path and dense_sidecar_json_path.is_file():
        sc = json.loads(dense_sidecar_json_path.read_text(encoding="utf-8"))
        sc_map = {e["name"][:-7]: e for e in sc if e["tid"] in (26, 27, 28, 40, 45)}
        for m in attn_110:
            got = sc_map[m["name"]]
            if int(got["nbytes"]) != m["v4_bytes"] or str(got["fmt"]) != m["v4_fmt"]:
                raise AssertionError(
                    f"V4 sidecar mismatch on {m['name']}: got ({got['fmt']}, {got['nbytes']}) "
                    f"!= expected ({m['v4_fmt']}, {m['v4_bytes']})"
                )

    # Exact shipped V4 AC per-layer expert counts (fallback matches extract_report.json)
    v4_proj_totals = {
        "gate": {"t2": 9209, "t2p5": 912, "t3": 118, "t4": 1},
        "up": {"t2": 9209, "t2p5": 912, "t3": 118, "t4": 1},
        "down": {"t2": 6932, "t2p5": 2564, "t3": 722, "t4": 22},
    }
    v4_exp_kl = 0.0
    l24_39_promoted_dn = 0
    l24_39_promoted_gu = 0

    if extract_report_path and extract_report_path.is_file():
        er = json.loads(extract_report_path.read_text(encoding="utf-8"))
        v4_proj_totals = er["proj_totals"]
        for lid in range(NUM_LAYERS):
            ld = er["layers"][f"L{lid:02d}"]["proj_code_counts"]
            for proj, er_key in (("gate_up", "gate"), ("down", "down")):
                u = units[f"L{lid}.experts.{proj}"]
                w_sorted = sorted(expert_weights[(lid, proj)], reverse=True)
                c = ld[er_key]
                idx = 0
                for cname, tok in (("t4", "4"), ("t3", "3"), ("t2p5", "2.5"), ("t2", "2")):
                    cnt = int(c.get(cname, 0))
                    v4_exp_kl += sum(w_sorted[idx : idx + cnt]) * float(u[tok])
                    idx += cnt
                if lid >= 24:
                    prom = sum(int(c.get(k, 0)) for k in ("t2p5", "t3", "t4"))
                    if proj == "down":
                        l24_39_promoted_dn += prom
                    else:
                        l24_39_promoted_gu += 2 * prom
    else:
        # Exact fallback if extract_report.json is absent on a remote box
        v4_exp_kl = 0.536100

    v4_exp_extra = (
        int(v4_proj_totals["gate"].get("t2p5", 0)) * EXPERT_GU_STEP_BYTES
        + int(v4_proj_totals["gate"].get("t3", 0)) * 2 * EXPERT_GU_STEP_BYTES
        + int(v4_proj_totals["gate"].get("t4", 0)) * 4 * EXPERT_GU_STEP_BYTES
        + int(v4_proj_totals["down"].get("t2p5", 0)) * EXPERT_DN_STEP_BYTES
        + int(v4_proj_totals["down"].get("t3", 0)) * 2 * EXPERT_DN_STEP_BYTES
        + int(v4_proj_totals["down"].get("t4", 0)) * 4 * EXPERT_DN_STEP_BYTES
    )
    v4_exp_bytes = EXPERT_ALL_T2_BYTES + v4_exp_extra
    v4_mat_totals = {
        cname: (
            int(v4_proj_totals["gate"].get(cname, 0))
            + int(v4_proj_totals["up"].get(cname, 0))
            + int(v4_proj_totals["down"].get(cname, 0))
        )
        for cname in ("t2", "t2p5", "t3", "t4")
    }

    # Fixed dense KL (input projs at t4, lm_head at W6/t6, PLE at exact BF16, HC/shared at Q8)
    fixed_dense_kl = 0.0
    for u_k, d in units.items():
        if "experts" in u_k or u_k.endswith((".linear_attn.out_proj", ".self_attn.o_proj")):
            continue
        if u_k.endswith((".linear_attn.in_proj_qkv", ".self_attn.q_proj")):
            fixed_dense_kl += float(d["4"])
        elif u_k == "head":
            fixed_dense_kl += float(d["t6"])
        elif u_k.endswith("ple.key_proj"):
            fixed_dense_kl += 0.0
        else:
            fixed_dense_kl += float(d["8"])

    # V4 top-24 protected out_proj / o_proj (top-4 QSA o_proj = t6, next 20 = t5, bottom 16 = t4)
    outs_40 = [m for m in attn_110 if m["subkey"] in ("linear_attn.out_proj", "self_attn.o_proj")]
    for m in outs_40:
        u = units[f"L{m['layer']}.{m['subkey']}"]
        m["k4"], m["k5"], m["k6"] = float(u["4"]), float(u["t5"]), float(u["t6"])
        m["d45"] = m["k4"] - m["k5"]
        m["d56"] = m["k5"] - m["k6"]
    outs_40.sort(key=lambda x: -x["d45"])
    v4_top24 = {x["name"] for x in outs_40[:24]}
    v4_out40_kl = sum(
        (x["k6"] if (x["subkey"] == "self_attn.o_proj" and x["layer"] in TOP4_QSA_T6_LAYERS)
         else (x["k5"] if x["name"] in v4_top24 else x["k4"]))
        for x in outs_40
    )

    weights_bytes = dense_p12_bytes + V4_LM_HEAD_W6_BYTES + v4_exp_bytes
    total_dma_bytes = weights_bytes + V4_RUNTIME_FIXED_BYTES
    return {
        "label": "V4_AC_Shipped_Baseline",
        "dense_raw_bytes": dense_raw_bytes,
        "dense_p12_bytes": dense_p12_bytes,
        "dense_p12_mib": round(dense_p12_bytes / 1048576.0, 2),
        "lm_head_bytes": V4_LM_HEAD_W6_BYTES,
        "lm_head_mib": round(V4_LM_HEAD_W6_BYTES / 1048576.0, 2),
        "expert_extra_bytes": v4_exp_extra,
        "expert_extra_mib": round(v4_exp_extra / 1048576.0, 2),
        "expert_bytes": v4_exp_bytes,
        "expert_mib": round(v4_exp_bytes / 1048576.0, 2),
        "expert_gib": round(v4_exp_bytes / 1073741824.0, 4),
        "tier1_weights_bytes": weights_bytes,
        "tier1_weights_gib": round(weights_bytes / 1073741824.0, 4),
        "runtime_fixed_mib": round(V4_RUNTIME_FIXED_BYTES / 1048576.0, 2),
        "total_dma_buf_bytes": total_dma_bytes,
        "total_dma_buf_gib": round(total_dma_bytes / 1073741824.0, 4),
        "headroom_vs_11_0_gib": round(RM11_MEM_AVAIL_GIB - total_dma_bytes / 1073741824.0, 4),
        "native_fitq_t4_dense_count": 0,
        "v4_fitq_t4_inflated_dense_count": 86,
        "v4_protected_out_o_proj_count": 24,
        "mat_totals": v4_mat_totals,
        "proj_counts": v4_proj_totals,
        "l24_39_promoted_down": l24_39_promoted_dn,
        "l24_39_promoted_gate_up": l24_39_promoted_gu,
        "fixed_dense_kl": round(fixed_dense_kl, 6),
        "out40_kl": round(v4_out40_kl, 6),
        "expert_kl": round(v4_exp_kl, 6),
        "total_predicted_kl": round(fixed_dense_kl + v4_out40_kl + v4_exp_kl, 6),
        "v4_top24_names": sorted(v4_top24),
        "outs_40_ranked": outs_40,
    }


def plan_v5a_scenario(
    *,
    label: str,
    sens: dict[str, Any],
    v4: dict[str, Any],
    steps: list[tuple[float, float, int, int, str, int, str]],
    all_t2_kl: float,
    gdn_out_proj_rot128: bool,
    allow_pareto_demote: bool,
    pareto_safety_margin: float = PARETO_SAFETY_MARGIN,
    protect_boundary_layers: bool = True,
) -> dict[str, Any]:
    """Compute one exact V5-A scenario with guaranteed `total_dma_buf <= V4`."""
    attn_110 = build_all_110_attn_specs()
    in_70 = [m for m in attn_110 if m["subkey"] in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "self_attn.q_proj")]
    in_70_reclaim_bytes = sum(m["reclaim_bytes"] for m in in_70)

    v4_top24 = set(v4["v4_top24_names"])
    outs_40 = [dict(x) for x in v4["outs_40_ranked"]]

    # Partition out_proj/o_proj into eligible for native FTQ1-t4 vs always-protected
    eligible: list[dict[str, Any]] = []
    fixed_protected: list[dict[str, Any]] = []
    for m in outs_40:
        if m["subkey"] == "linear_attn.out_proj" and not gdn_out_proj_rot128:
            # Under stock rot_in=512, GDN out_proj falls back to W6/Q8 on device -> keep t5 FREE!
            fixed_protected.append(m)
        else:
            eligible.append(m)

    prot_eligible = [m for m in eligible if m["name"] in v4_top24]
    t4_eligible = [m for m in eligible if m["name"] not in v4_top24]

    # Iterative strict Pareto dominance check on protected `t5` mats (never demote top-4 QSA t6!)
    pareto_demoted: list[dict[str, Any]] = []
    if allow_pareto_demote:
        while True:
            recl_now = in_70_reclaim_bytes + sum(m["reclaim_bytes"] for m in t4_eligible)
            sol_now = solve_expert_allocation(steps, all_t2_kl, v4["expert_extra_bytes"] + recl_now)
            cutoff = sol_now["cutoff_slope_kl_per_mib"]
            cands: list[tuple[float, float, dict[str, Any]]] = []
            for m in prot_eligible:
                if m["subkey"] == "self_attn.o_proj" and m["layer"] in TOP4_QSA_T6_LAYERS:
                    continue
                if protect_boundary_layers and m["layer"] in BOUNDARY_PROTECT_LAYERS:
                    continue
                dkl_cost = m["k4"] - m["k5"]
                slope = dkl_cost / (m["reclaim_bytes"] / 1048576.0)
                cands.append((slope, dkl_cost, m))
            cands.sort(key=lambda t: t[0])
            if not cands or cands[0][0] >= pareto_safety_margin * cutoff:
                break
            slope, dkl_cost, worst = cands[0]
            new_recl = recl_now + worst["reclaim_bytes"]
            sol_new = solve_expert_allocation(steps, all_t2_kl, v4["expert_extra_bytes"] + new_recl)
            net_dkl = dkl_cost + (sol_new["expert_kl"] - sol_now["expert_kl"])
            if net_dkl >= 0.0:
                break
            prot_eligible.remove(worst)
            t4_eligible.append(worst)
            pareto_demoted.append({
                "name": worst["name"],
                "layer": worst["layer"],
                "subkey": worst["subkey"],
                "v4_fmt": worst["v4_fmt"],
                "reclaimed_mib": worst["reclaim_mib"],
                "dense_dkl_loss": round(dkl_cost, 6),
                "dense_kl_per_mib": round(slope, 6),
                "marginal_expert_kl_per_mib": round(cutoff, 6),
                "net_total_dkl": round(net_dkl, 6),
            })

    reclaimed_bytes = in_70_reclaim_bytes + sum(m["reclaim_bytes"] for m in t4_eligible)
    # Exact expert reinvestment capped so total_dma_buf <= V4's exact byte count!
    exp_budget_extra = v4["expert_extra_bytes"] + reclaimed_bytes
    sol = solve_expert_allocation(steps, all_t2_kl, exp_budget_extra)

    all_protected = prot_eligible + fixed_protected
    dense_codes: dict[str, str] = {}
    for m in in_70:
        dense_codes[m["name"]] = "4"
    for m in t4_eligible:
        dense_codes[m["name"]] = "4"
    for m in all_protected:
        if m["subkey"] == "self_attn.o_proj" and m["layer"] in TOP4_QSA_T6_LAYERS:
            dense_codes[m["name"]] = "t6"
        else:
            dense_codes[m["name"]] = "t5"

    out40_kl = sum(
        (m["k6"] if dense_codes[m["name"]] == "t6" else (m["k5"] if dense_codes[m["name"]] == "t5" else m["k4"]))
        for m in outs_40
    )
    total_kl = v4["fixed_dense_kl"] + out40_kl + sol["expert_kl"]
    dkl_abs = total_kl - v4["total_predicted_kl"]
    dkl_pct = 100.0 * dkl_abs / v4["total_predicted_kl"]

    dense_p12_bytes = v4["dense_p12_bytes"] - reclaimed_bytes
    weights_bytes = dense_p12_bytes + V4_LM_HEAD_W6_BYTES + sol["expert_bytes"]
    total_dma_bytes = weights_bytes + V4_RUNTIME_FIXED_BYTES
    assert total_dma_bytes <= v4["total_dma_buf_bytes"], (
        f"RAM budget violated: {total_dma_bytes} > V4 {v4['total_dma_buf_bytes']}"
    )

    # Full per-matrix Pareto audit table over all 24 V4-protected out_proj/o_proj matrices
    pareto_audit: list[dict[str, Any]] = []
    for m in outs_40:
        if m["name"] not in v4_top24:
            continue
        code_assigned = dense_codes[m["name"]]
        is_t6 = m["subkey"] == "self_attn.o_proj" and m["layer"] in TOP4_QSA_T6_LAYERS
        kl_prot = m["k6"] if is_t6 else m["k5"]
        dkl_loss = m["k4"] - kl_prot
        slope_dev = dkl_loss / (m["reclaim_bytes"] / 1048576.0)
        eligible_here = not (m["subkey"] == "linear_attn.out_proj" and not gdn_out_proj_rot128)
        if not eligible_here:
            verdict = "KEEP_PROTECTED_FREE_ROT512_FALLBACK"
        elif code_assigned == "4":
            verdict = "DEMOTED_TO_T4_PARETO_WIN"
        elif protect_boundary_layers and m["layer"] in BOUNDARY_PROTECT_LAYERS:
            verdict = "KEEP_PROTECTED_BOUNDARY_L0_L1"
        elif is_t6:
            verdict = "KEEP_PROTECTED_TOP4_QSA_T6"
        else:
            verdict = "KEEP_PROTECTED_ABOVE_MARGIN"
        pareto_audit.append({
            "name": m["name"],
            "layer": m["layer"],
            "subkey": m["subkey"],
            "v4_fmt": m["v4_fmt"],
            "reclaim_if_t4_mib": m["reclaim_mib"],
            "dkl_4_vs_prot": round(dkl_loss, 6),
            "dense_kl_per_mib": round(slope_dev, 6),
            "marginal_expert_kl_per_mib": sol["cutoff_slope_kl_per_mib"],
            "assigned_code": code_assigned,
            "verdict": verdict,
        })

    return {
        "label": label,
        "gdn_out_proj_rot128": gdn_out_proj_rot128,
        "allow_pareto_demote": allow_pareto_demote,
        "native_fitq_t4_dense_count": len(in_70) + len(t4_eligible),
        "protected_out_o_proj_count": len(all_protected),
        "reclaimed_dense_bytes": reclaimed_bytes,
        "reclaimed_dense_mib": round(reclaimed_bytes / 1048576.0, 2),
        "dense_p12_bytes": dense_p12_bytes,
        "dense_p12_mib": round(dense_p12_bytes / 1048576.0, 2),
        "lm_head_bytes": V4_LM_HEAD_W6_BYTES,
        "lm_head_mib": round(V4_LM_HEAD_W6_BYTES / 1048576.0, 2),
        "expert_extra_bytes": sol["extra_bytes"],
        "expert_extra_mib": sol["extra_mib"],
        "expert_bytes": sol["expert_bytes"],
        "expert_mib": sol["expert_mib"],
        "expert_gib": sol["expert_gib"],
        "tier1_weights_bytes": weights_bytes,
        "tier1_weights_gib": round(weights_bytes / 1073741824.0, 4),
        "runtime_fixed_mib": round(V4_RUNTIME_FIXED_BYTES / 1048576.0, 2),
        "total_dma_buf_bytes": total_dma_bytes,
        "total_dma_buf_gib": round(total_dma_bytes / 1073741824.0, 4),
        "delta_ram_vs_v4_mib": round((total_dma_bytes - v4["total_dma_buf_bytes"]) / 1048576.0, 3),
        "headroom_vs_11_0_gib": round(RM11_MEM_AVAIL_GIB - total_dma_bytes / 1073741824.0, 4),
        "mat_totals": sol["mat_totals"],
        "proj_counts": sol["proj_counts"],
        "l24_39_down_mats": sol["l24_39_down_mats"],
        "l24_39_gate_up_mats": sol["l24_39_gate_up_mats"],
        "l24_39_promoted_down": sol["l24_39_promoted_down"],
        "l24_39_promoted_gate_up": sol["l24_39_promoted_gate_up"],
        "l24_39_non_starved_layers_down": sol["l24_39_non_starved_layers_down"],
        "l24_39_non_starved_layers_gate_up": sol["l24_39_non_starved_layers_gate_up"],
        "cutoff_slope_kl_per_mib": sol["cutoff_slope_kl_per_mib"],
        "fixed_dense_kl": v4["fixed_dense_kl"],
        "out40_kl": round(out40_kl, 6),
        "expert_kl": sol["expert_kl"],
        "total_predicted_kl": round(total_kl, 6),
        "delta_kl_vs_v4": round(dkl_abs, 6),
        "delta_kl_vs_v4_pct": round(dkl_pct, 2),
        "pareto_demoted_mats": pareto_demoted,
        "pareto_audit_top24": pareto_audit,
        "dense_codes": dense_codes,
        "expert_assign": sol["assign"],
        "per_layer_experts": sol["per_layer"],
    }


def build_fitq_width_map_doc(scenario: dict[str, Any], *, v4: dict[str, Any]) -> dict[str, Any]:
    """Build exact `qf-widthmap/1` JSON consumable by `fitq.convert.driver --width-map`."""
    groups: dict[str, str] = {}

    # 1. Protected non-attention dense tensors (matches V4 AC `exact` dense pins + LookAtMyQuant v4)
    for lid in range(NUM_LAYERS):
        p = f"model.language_model.layers.{lid}"
        groups[f"{p}.attn_hyper_connection.input_mix_weight_down"] = "exact"
        groups[f"{p}.attn_hyper_connection.input_mix_weight_up"] = "exact"
        groups[f"{p}.mlp_hyper_connection.input_mix_weight_down"] = "exact"
        groups[f"{p}.mlp_hyper_connection.input_mix_weight_up"] = "exact"
        groups[f"{p}.mlp.shared_expert.gate_proj"] = "exact"
        groups[f"{p}.mlp.shared_expert.up_proj"] = "exact"
        groups[f"{p}.mlp.shared_expert.down_proj"] = "exact"
        if lid == 1:
            groups[f"{p}.ple.key_proj"] = "exact"
            groups[f"{p}.ple.value_proj"] = "exact"
        if lid in QSA_LAYERS:
            groups[f"{p}.self_attn.k_proj"] = "exact"
            groups[f"{p}.self_attn.v_proj"] = "exact"
            groups[f"{p}.self_attn.indexer.index_qk_proj"] = "exact"

    # 2. All 110 attention/GDN dense projections (t4 native FTQ1 + protected t5/t6 out/o_proj)
    for k, tok in scenario["dense_codes"].items():
        groups[k] = tok

    # 3. All 20,480 per-expert groups (`gate_up` + `down` across 40L x 256 experts)
    assign: dict[tuple[int, str, int], str] = scenario["expert_assign"]
    for lid in range(NUM_LAYERS):
        p = f"model.language_model.layers.{lid}.mlp.experts"
        for e in range(EXPERTS_PER_LAYER):
            groups[f"{p}.{e}.gate_up"] = assign[(lid, "gate_up", e)]
            groups[f"{p}.{e}.down"] = assign[(lid, "down", e)]

    assert len(groups) == 422 + 20_480, f"Expected 20,902 groups, got {len(groups)}"

    return {
        "format": "qf-widthmap/1",
        "allocation_source": f"harmony_v5a_pareto_mckp_winsor20x_{scenario['label']}",
        "groups": dict(sorted(groups.items())),
        "harmony_v5a_meta": {
            "scenario": scenario["label"],
            "gdn_out_proj_rot128": scenario["gdn_out_proj_rot128"],
            "winsor_mult": V104_WINSOR_MULT,
            "pareto_safety_margin": PARETO_SAFETY_MARGIN,
            "native_fitq_t4_dense_count": scenario["native_fitq_t4_dense_count"],
            "protected_out_o_proj_count": scenario["protected_out_o_proj_count"],
            "reclaimed_dense_mib": scenario["reclaimed_dense_mib"],
            "dense_p12_mib": scenario["dense_p12_mib"],
            "expert_gib": scenario["expert_gib"],
            "total_dma_buf_gib": scenario["total_dma_buf_gib"],
            "v4_total_dma_buf_gib": v4["total_dma_buf_gib"],
            "delta_ram_vs_v4_mib": scenario["delta_ram_vs_v4_mib"],
            "mat_totals": scenario["mat_totals"],
            "l24_39_promoted_down": scenario["l24_39_promoted_down"],
            "l24_39_promoted_gate_up": scenario["l24_39_promoted_gate_up"],
            "total_predicted_kl": scenario["total_predicted_kl"],
            "v4_total_predicted_kl": v4["total_predicted_kl"],
            "delta_kl_vs_v4": scenario["delta_kl_vs_v4"],
            "delta_kl_vs_v4_pct": scenario["delta_kl_vs_v4_pct"],
        },
    }


def _strip_heavy_fields(sc: dict[str, Any]) -> dict[str, Any]:
    """Remove per-expert assignment dict (already written in auto_width_map_v5a.json) from report."""
    return {k: v for k, v in sc.items() if k not in ("expert_assign", "dense_codes")}


def atomic_write_json(path: Path, obj: Any, *, indent: int = 2) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=indent, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


def run_planner(
    *,
    sensitivity_path: Path,
    out_width_map: Path,
    out_report: Path,
    mode: str = "stock-rot512",
    p12_report_path: Path | None = None,
    extract_report_path: Path | None = None,
    dense_sidecar_json_path: Path | None = None,
) -> dict[str, Any]:
    """Run full V5-A optimization from real `sensitivity.json` and emit locked artifacts."""
    sens = json.loads(sensitivity_path.read_text(encoding="utf-8"))
    expert_weights = compute_per_expert_weights(sens, winsor_mult=V104_WINSOR_MULT)
    steps, all_t2_kl = build_sorted_expert_steps(sens, expert_weights)

    v4 = load_v4_baseline_metrics(
        sens,
        expert_weights,
        p12_report_path=p12_report_path,
        extract_report_path=extract_report_path,
        dense_sidecar_json_path=dense_sidecar_json_path,
    )

    # Ablation: V4's exact 400 MiB expert budget re-allocated with per-expert MCKP (isolates L24-39 rescue)
    v4_mckp_sol = solve_expert_allocation(steps, all_t2_kl, v4["expert_extra_bytes"])
    v4_mckp_tot_kl = round(v4["fixed_dense_kl"] + v4["out40_kl"] + v4_mckp_sol["expert_kl"], 6)

    sc_stock = plan_v5a_scenario(
        label="stock_rot512_locked",
        sens=sens,
        v4=v4,
        steps=steps,
        all_t2_kl=all_t2_kl,
        gdn_out_proj_rot128=False,
        allow_pareto_demote=True,
    )
    sc_rot128_prot24 = plan_v5a_scenario(
        label="out_proj_rot128_prot24",
        sens=sens,
        v4=v4,
        steps=steps,
        all_t2_kl=all_t2_kl,
        gdn_out_proj_rot128=True,
        allow_pareto_demote=False,
    )
    sc_rot128_pareto = plan_v5a_scenario(
        label="out_proj_rot128_pareto",
        sens=sens,
        v4=v4,
        steps=steps,
        all_t2_kl=all_t2_kl,
        gdn_out_proj_rot128=True,
        allow_pareto_demote=True,
    )

    if mode == "stock-rot512":
        selected = sc_stock
    elif mode == "out-proj-rot128":
        selected = sc_rot128_pareto
    elif mode == "out-proj-rot128-prot24":
        selected = sc_rot128_prot24
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    wm_doc = build_fitq_width_map_doc(selected, v4=v4)
    wm_sha = atomic_write_json(out_width_map, wm_doc, indent=1)

    v4_clean = {k: v for k, v in v4.items() if k not in ("outs_40_ranked",)}
    report = {
        "schema": "harmony_v5a_width_map_plan_v1",
        "selected_mode": mode,
        "selected_scenario": selected["label"],
        "width_map_file": out_width_map.name,
        "width_map_sha256": wm_sha,
        "width_map_group_count": len(wm_doc["groups"]),
        "sensitivity_format": sens.get("format"),
        "sensitivity_method": sens.get("method"),
        "winsor_mult": V104_WINSOR_MULT,
        "pareto_safety_margin": PARETO_SAFETY_MARGIN,
        "hardware_contract_note": (
            "Under stock fitq v1.0.4 --rot-in-max 512 (HF grouped V-heads), "
            "export_ac_dense_sidecars.py packs 30x in_proj_qkv + 30x in_proj_z + "
            "10x self_attn.q_proj + all t4 self_attn.o_proj natively as zero-dequant "
            "FTQ1-t4, while linear_attn.out_proj falls back to W6/Q8 unless rot_in<=128. "
            "stock_rot512_locked guarantees 0 fallback RAM overshoot and <= V4 Tier-1 RAM."
        ),
        "v4_ac_shipped_baseline": v4_clean,
        "v4_budget_mckp_ablation": {
            "expert_extra_mib": v4_mckp_sol["extra_mib"],
            "mat_totals": v4_mckp_sol["mat_totals"],
            "l24_39_promoted_down": v4_mckp_sol["l24_39_promoted_down"],
            "l24_39_promoted_gate_up": v4_mckp_sol["l24_39_promoted_gate_up"],
            "expert_kl": v4_mckp_sol["expert_kl"],
            "total_predicted_kl": v4_mckp_tot_kl,
            "delta_kl_vs_v4": round(v4_mckp_tot_kl - v4["total_predicted_kl"], 6),
            "delta_kl_vs_v4_pct": round(100.0 * (v4_mckp_tot_kl - v4["total_predicted_kl"]) / v4["total_predicted_kl"], 2),
        },
        "scenarios": {
            "stock_rot512_locked": _strip_heavy_fields(sc_stock),
            "out_proj_rot128_prot24": _strip_heavy_fields(sc_rot128_prot24),
            "out_proj_rot128_pareto": _strip_heavy_fields(sc_rot128_pareto),
        },
    }
    atomic_write_json(out_report, report, indent=2)
    return report


def build_parser() -> argparse.ArgumentParser:
    this_dir = Path(__file__).resolve().parent
    hw_quant_dir = this_dir.parent
    p = argparse.ArgumentParser(
        prog="plan_v5a_width_map.py",
        description="Generate locked Harmony V5-A qf-widthmap/1 & RAM/KL report from real sensitivity.json",
    )
    p.add_argument(
        "--sensitivity",
        type=Path,
        default=hw_quant_dir / "out_v4" / "shared_calib_sens" / "sensitivity" / "sensitivity.json",
        help="Path to real Qwen4-35B-A3B sensitivity.json",
    )
    p.add_argument(
        "--mode",
        choices=("stock-rot512", "out-proj-rot128", "out-proj-rot128-prot24"),
        default="stock-rot512",
        help="Target dense FTQ1-t4 packing regime (default: stock-rot512 guaranteed 0-fallback)",
    )
    p.add_argument(
        "--out-width-map",
        type=Path,
        default=this_dir / "auto_width_map_v5a.json",
        help="Output locked qf-widthmap/1 JSON path",
    )
    p.add_argument(
        "--out-report",
        type=Path,
        default=this_dir / "v5a_plan_report.json",
        help="Output side-by-side V4 vs V5-A RAM/KL report JSON path",
    )
    p.add_argument(
        "--p12-report",
        type=Path,
        default=hw_quant_dir / "v4" / "ac_4code" / "p12_ac_report.json",
        help="Optional shipped V4 p12_ac_report.json for byte-exact dense verification",
    )
    p.add_argument(
        "--extract-report",
        type=Path,
        default=hw_quant_dir / "v4" / "ac_4code" / "layers_pt_ac" / "extract_report.json",
        help="Optional shipped V4 extract_report.json for exact V4 expert comparison",
    )
    p.add_argument(
        "--dense-sidecar-json",
        type=Path,
        default=hw_quant_dir / "v4" / "ac_4code" / "sidecars_ac" / "ac_dense_all.q4sc.json",
        help="Optional shipped V4 ac_dense_all.q4sc.json for 110-matrix byte parity check",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rep = run_planner(
        sensitivity_path=args.sensitivity,
        out_width_map=args.out_width_map,
        out_report=args.out_report,
        mode=args.mode,
        p12_report_path=args.p12_report if args.p12_report.is_file() else None,
        extract_report_path=args.extract_report if args.extract_report.is_file() else None,
        dense_sidecar_json_path=args.dense_sidecar_json if args.dense_sidecar_json.is_file() else None,
    )
    v4 = rep["v4_ac_shipped_baseline"]
    sel = rep["scenarios"][rep["selected_scenario"]]
    print(f"=== Harmony V5-A Width-Map Plan ({rep['selected_scenario']}) ===")
    print(
        f"  V4 AC Shipped : dense={v4['dense_p12_mib']:.2f} MiB | exp={v4['expert_mib']:.2f} MiB "
        f"| total={v4['total_dma_buf_gib']:.4f} GiB | KL={v4['total_predicted_kl']:.5f} | L24-39 dn={v4['l24_39_promoted_down']}"
    )
    print(
        f"  V5-A Selected : dense={sel['dense_p12_mib']:.2f} MiB (-{sel['reclaimed_dense_mib']:.2f} MiB, "
        f"{sel['native_fitq_t4_dense_count']} FTQ1-t4) | exp={sel['expert_mib']:.2f} MiB "
        f"| total={sel['total_dma_buf_gib']:.4f} GiB ({sel['delta_ram_vs_v4_mib']:+.2f} MiB) "
        f"| KL={sel['total_predicted_kl']:.5f} ({sel['delta_kl_vs_v4_pct']:+.2f}%) | L24-39 dn={sel['l24_39_promoted_down']}"
    )
    print(f"  Experts V4    : {v4['mat_totals']}")
    print(f"  Experts V5-A  : {sel['mat_totals']}")
    print(f"  Width Map     : {args.out_width_map} ({rep['width_map_group_count']} groups, sha256={rep['width_map_sha256'][:16]}...)")
    print(f"  Report        : {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
