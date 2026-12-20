#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""plan_v6_width_map.py — Harmony V6 Joint Dense + MoE Width-Map Optimizer & RAM Planner.

Extends `hw_quant/v5/plan_v5a_width_map.py` across ALL 195 non-MoE dense upgradeable
units (`hc_attn`, `hc_ffn`, `shared_expert.gate_up`, `shared_expert.down`,
`linear_attn.out_proj` with `rot_in=128`, and remaining `Q8_G64` `self_attn.o_proj`)
plus deletion of unused `W1_SIGN` `lm_head_1bit` + `rnorm` (`61.10 MiB`, superseded
by zero-extra-RAM `SPLIT_W6_hi2` / `SPLIT_W6_hi3` on `W6_G64` TILE32).

Every assigned format is verified against Hexagon v81 DSP hardware ABI contracts:
  - `hc_*_down` (`[256, 8192]`): `N=256` (`N % 512 != 0`), so NOT eligible for
    `FITQ32`; uses `W4_G64 + FWHT-64` (`TILE32`, zero DSP changes) or
    `Q8_G64`/`Q8_ROW+FWHT64` on protected boundary layers (`L0, L1`).
  - `hc_*_up` (`[8192, 256]`): `K=256` (`K % 512 != 0`), so NOT eligible for
    `W6_G64`; uses `W4_G64 + FWHT-64` (`TILE32`, natively supported in fused
    32-ch mHC fast-path `dsp/q4_engine.c:683`) or `Q8_G64`/`Q8_ROW+FWHT64`.
  - `shared_expert.{gate,up,down}` (`[512, 2048]` / `[2048, 512]`): `N % 512 == 0`
    and `K % 16 == 0`; eligible for native `FTQ1-t4` (`FITQ32`, `54.8 TOPS`
    chained-K `W8A8` HMX) or `W4_G64 + FWHT-64` (`TILE32`).
  - `linear_attn.out_proj` (`[2048, 4096]`): requires `rot_in=128` to commute with
    128-col grouped->tiled GDN V-head permutation; eligible for native `FTQ1-t4`
    (already supported in `export_ac_dense_sidecars.py` and `dsp/q4_matmul.c`).
  - `self_attn.o_proj` (`[2048, 4096]`): top-3 QSA layers (`L11, L15, L19` = 68%
    of QSA `o_proj` KL) remain protected (`Q8_G64` or `Q8_ROW+FWHT64`); `L7, L23`
    are Pareto-eligible for `FTQ1-t4`.
  - Boundary protection: `L0` and `L1` (`L1` Engram PLE boundary, `layer_gain=157x`)
    stay protected across `hc_*`, `ssm_out`, and `shared_exp`.
  - Control/precision pins: `router` (`P12`), `indexer` (`P12`), `ple.{key,value}`
    (`P12`), `attn_k/v` (`Q8_G64`/`Q8_ROW`), `hc_*_inject`/`ssm_{beta,alpha}`
    (`F16`), and norms/conv (`F32`) are NEVER demoted to 4-bit.

Zero third-party dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
HW_QUANT_DIR = THIS_DIR.parent
V5_DIR = HW_QUANT_DIR / "v5"
if str(V5_DIR) not in sys.path:
    sys.path.insert(0, str(V5_DIR))

import plan_v5a_width_map as p5  # noqa: E402

# ---------------------------------------------------------------------------
# Exact Harmony V5-A -> V6 Binary Byte Constants (1:1 with include/q4_format.h)
# ---------------------------------------------------------------------------

# Unused V5-A `W1_SIGN` `lm_head_1bit` (`tid=6`) + `rnorm` (`tid=7`) exact bytes.
# Deleted in V6 because `SPLIT_W6_hi2` uses `W6_G64`'s own `[hi2 | scales]` sub-plane!
V5A_LM_HEAD_W1_SIGN_BYTES = 63_569_920  # 60.625 MiB (`[248320, 2048]` 1-bit)
V5A_LM_HEAD_RNORM_BYTES = 503_808       # 0.480 MiB (`[248320]` FP16 norms, aligned)
V5A_DELETED_W1_BYTES = V5A_LM_HEAD_W1_SIGN_BYTES + V5A_LM_HEAD_RNORM_BYTES  # 61.105 MiB

# Exact `V5-A` (`stock_rot512_locked`) verified bytes & KL (fallback if report absent)
V5A_DENSE_P12_BYTES = 1_368_100_096     # 1,304.72 MiB
V5A_EXPERT_EXTRA_BYTES = 723_255_296    # 689.75 MiB (over all-t2 7,760 MiB)
V5A_LM_HEAD_W6_BYTES = p5.V4_LM_HEAD_W6_BYTES  # 397,312,000 B (378.91 MiB)
V5A_SPLIT_W6_HI2_S1_BYTES = (248_320 // 32) * (9 * 2048)  # 143,032,320 B (136.41 MiB)
V5A_SPLIT_W6_HI2_S2_K1024_BYTES = 1024 * 1024             # 1.00 MiB `lo4` rerank @ K=1024

# Protected QSA `o_proj` top-3 layers (68% of all QSA `o_proj` KL)
V6_TOP3_QSA_PROTECT_LAYERS = frozenset((11, 15, 19))
# Boundary layers protected from 4-bit dense demotion (`L1` = Engram PLE boundary)
V6_BOUNDARY_PROTECT_LAYERS = frozenset((0, 1))


def tile32_w4_bytes(n_rows: int, n_cols: int) -> int:
    if n_rows % 32 != 0 or n_cols % 256 != 0:
        raise ValueError(f"W4_G64 TILE32 requires N%32==0, K%256==0; got ({n_rows}, {n_cols})")
    return (n_rows // 32) * 17 * n_cols


def q8_row_bytes(n_rows: int, n_cols: int) -> int:
    """Exact `Q8_ROW + FWHT-64` (`Q4_QT_HVX_Q8_G64` + `Q4_LAYOUT_ROW_MAJOR`) payload bytes."""
    if n_cols % 64 != 0:
        raise ValueError(f"Q8_ROW+FWHT64 requires K%64==0; got ({n_rows}, {n_cols})")
    return p5.align_up(n_rows * n_cols, p5.Q4_ALIGN_VEC) + p5.align_up(n_rows * 4, p5.Q4_ALIGN_VEC)


def validate_v6_matrix_abi(fmt: str, n_rows: int, n_cols: int) -> None:
    """Fail-closed Hexagon v81 hardware ABI validator for every V6 dense matrix."""
    if fmt == "FITQ_T4":
        if n_rows % 512 != 0 or n_cols % 16 != 0:
            raise ValueError(f"FITQ_T4 requires N%512==0 and K%16==0; got ({n_rows}, {n_cols})")
    elif fmt == "W4_G64_FWHT":
        if n_rows % 32 != 0 or n_cols % 256 != 0:
            raise ValueError(f"W4_G64 TILE32 requires N%32==0 and K%256==0; got ({n_rows}, {n_cols})")
    elif fmt == "W6_G64_FWHT":
        if n_rows % 32 != 0 or n_cols % 512 != 0:
            raise ValueError(f"W6_G64 TILE32 requires N%32==0 and K%512==0; got ({n_rows}, {n_cols})")
    elif fmt == "Q8_G64":
        if n_rows % 32 != 0 or n_cols % 256 != 0:
            raise ValueError(f"Q8_G64 TILE32 requires N%32==0 and K%256==0; got ({n_rows}, {n_cols})")
    elif fmt == "Q8_ROW_FWHT":
        if n_cols % 64 != 0:
            raise ValueError(f"Q8_ROW_FWHT requires K%64==0; got ({n_rows}, {n_cols})")
    else:
        raise ValueError(f"Unknown V6 dense format: {fmt!r}")


def compute_macro_routing_probs(sens: dict[str, Any]) -> list[list[float]]:
    """Compute exact domain-balanced routing probabilities `p[layer][expert]` (`sum_e = 8.0`)."""
    rc = sens["route_counts"]
    domains = list(sens["domains"])
    probs: list[list[float]] = []
    for lid in range(p5.NUM_LAYERS):
        p = [0.0] * p5.EXPERTS_PER_LAYER
        for dom in domains:
            arr = rc[dom][str(lid)]
            s = float(sum(arr))
            if s > 0.0:
                scale = 8.0 / (s * len(domains))
                for e in range(p5.EXPERTS_PER_LAYER):
                    p[e] += float(arr[e]) * scale
        probs.append(p)
    return probs


def compute_active_moe_mib(
    assign: dict[tuple[int, str, int], str],
    probs: list[list[float]],
) -> tuple[float, float]:
    """Return `(freq_weighted_mib, uniform_mib)` active routed MoE bytes per B=1 decode token."""
    fw_b = 0.0
    unif_b = 0.0
    unif_p = 8.0 / float(p5.EXPERTS_PER_LAYER)
    for lid in range(p5.NUM_LAYERS):
        p_l = probs[lid]
        for e in range(p5.EXPERTS_PER_LAYER):
            rb = p5.expert_record_bytes(assign[(lid, "gate_up", e)], assign[(lid, "down", e)])
            fw_b += p_l[e] * rb
            unif_b += unif_p * rb
    return fw_b / 1048576.0, unif_b / 1048576.0


def build_v6_dense_candidates(
    sens: dict[str, Any],
    *,
    shexp_fmt: str = "FITQ_T4",
    protect_l01: bool = True,
    protected_q8_fmt: str = "Q8_G64",
) -> list[dict[str, Any]]:
    """Build exact ABI-checked candidate specs for all 195 demotable V5-A dense units.

    Each unit matches `sensitivity.json` 1:1 and stores exact V5-A bytes, V6 bytes,
    exact `dKL`, exact `dKL / MiB`, and exact per-matrix ABI-validated shapes.
    """
    units = sens["units"]
    cands: list[dict[str, Any]] = []

    def add_unit(
        unit_id: str,
        sens_key: str,
        lid: int,
        group: str,
        matrices: list[tuple[str, int, int, str, str]],  # (subkey, N, K, v5_fmt, v6_fmt)
        v5_kl_key: str,
        v6_kl_key: str,
        protected: bool,
        rot_in: int = 64,
    ) -> None:
        v5_b = 0
        v6_b = 0
        prot_b = 0
        mat_specs = []
        for sk, nr, nc, f5, f6 in matrices:
            validate_v6_matrix_abi(f5, nr, nc)
            validate_v6_matrix_abi(f6, nr, nc)
            pf = protected_q8_fmt if f5 == "Q8_G64" else f5
            validate_v6_matrix_abi(pf, nr, nc)

            def _fmt_bytes(fmt_name: str, r: int, c: int) -> int:
                if fmt_name == "Q8_G64":
                    return p5.tile32_q8_bytes(r, c)
                if fmt_name == "W6_G64_FWHT":
                    return p5.tile32_w6_bytes(r, c)
                if fmt_name == "W4_G64_FWHT":
                    return tile32_w4_bytes(r, c)
                if fmt_name == "Q8_ROW_FWHT":
                    return q8_row_bytes(r, c)
                if fmt_name == "FITQ_T4":
                    return p5.ftq1_matrix_bytes(r, c, 32, has_in_signs=True, has_out_signs=True)
                raise ValueError(fmt_name)

            b5 = _fmt_bytes(f5, nr, nc)
            b6 = _fmt_bytes(f6, nr, nc)
            bp = _fmt_bytes(pf, nr, nc)
            v5_b += b5
            v6_b += b6
            prot_b += bp
            mat_specs.append({
                "subkey": sk,
                "shape": [nr, nc],
                "v5_fmt": f5,
                "v6_demoted_fmt": f6,
                "v6_protected_fmt": pf,
                "v5_bytes": b5,
                "v6_demoted_bytes": b6,
                "v6_protected_bytes": bp,
            })

        u = units[sens_key]
        kl5 = float(u[v5_kl_key])
        kl6 = float(u[v6_kl_key])
        save_b = v5_b - v6_b
        if save_b <= 0:
            raise AssertionError(f"Non-positive byte saving on {unit_id}: {save_b}")
        cands.append({
            "unit_id": unit_id,
            "sens_key": sens_key,
            "layer": lid,
            "group": group,
            "protected": protected,
            "rot_in": rot_in,
            "v5_bytes": v5_b,
            "v6_demoted_bytes": v6_b,
            "v6_protected_bytes": prot_b,
            "save_bytes": save_b,
            "save_mib": round(save_b / 1048576.0, 4),
            "v5_kl": kl5,
            "v6_kl": kl6,
            "dkl": kl6 - kl5,
            "slope_kl_per_mib": (kl6 - kl5) / (save_b / 1048576.0),
            "matrices": mat_specs,
        })

    for lid in range(p5.NUM_LAYERS):
        is_l01 = protect_l01 and (lid in V6_BOUNDARY_PROTECT_LAYERS)
        # 1) hc_attn (down [256,8192] + up [8192,256]) -> W4_G64_FWHT (0 DSP changes!)
        add_unit(
            f"L{lid}.hc_attn",
            f"L{lid}.attn_hyper_connection.input_mix_weight_down",
            lid,
            "hc_attn",
            [
                ("hc_attn_down", 256, 8192, "Q8_G64", "W4_G64_FWHT"),
                ("hc_attn_up", 8192, 256, "Q8_G64", "W4_G64_FWHT"),
            ],
            "8",
            "4",
            is_l01,
            rot_in=64,
        )
        # 2) hc_ffn (down [256,8192] + up [8192,256]) -> W4_G64_FWHT (0 DSP changes!)
        add_unit(
            f"L{lid}.hc_ffn",
            f"L{lid}.mlp_hyper_connection.input_mix_weight_down",
            lid,
            "hc_ffn",
            [
                ("hc_ffn_down", 256, 8192, "Q8_G64", "W4_G64_FWHT"),
                ("hc_ffn_up", 8192, 256, "Q8_G64", "W4_G64_FWHT"),
            ],
            "8",
            "4",
            is_l01,
            rot_in=64,
        )
        # 3) shared_expert gate+up ([512,2048] x 2) -> FITQ_T4 (or W4_G64_FWHT)
        add_unit(
            f"L{lid}.shexp_gu",
            f"L{lid}.mlp.shared_expert.gate_proj",
            lid,
            "shexp_gu",
            [
                ("ffn_gate_shexp", 512, 2048, "Q8_G64", shexp_fmt),
                ("ffn_up_shexp", 512, 2048, "Q8_G64", shexp_fmt),
            ],
            "8",
            "4",
            is_l01,
            rot_in=512 if shexp_fmt == "FITQ_T4" else 64,
        )
        # 4) shared_expert down ([2048,512]) -> FITQ_T4 (or W4_G64_FWHT)
        add_unit(
            f"L{lid}.shexp_dn",
            f"L{lid}.mlp.shared_expert.down_proj",
            lid,
            "shexp_dn",
            [
                ("ffn_down_shexp", 2048, 512, "Q8_G64", shexp_fmt),
            ],
            "8",
            "4",
            is_l01,
            rot_in=512 if shexp_fmt == "FITQ_T4" else 64,
        )
        # 5) linear_attn.out_proj ([2048,4096], 30 GDN layers) -> FITQ_T4 (rot_in=128)
        if lid in p5.GDN_LAYERS:
            f5 = "W6_G64_FWHT" if lid in p5.V2_SSM_OUT_W6_LAYERS else "Q8_G64"
            add_unit(
                f"L{lid}.ssm_out",
                f"L{lid}.linear_attn.out_proj",
                lid,
                "ssm_out",
                [("ssm_out", 2048, 4096, f5, "FITQ_T4")],
                "t5",
                "4",
                is_l01,
                rot_in=128,
            )
        # 6) remaining 5 Q8_G64 self_attn.o_proj ([2048,4096]) -> FITQ_T4 (protect L11, L15, L19)
        elif lid in (7, 11, 15, 19, 23):
            kl5_k = "t6" if lid in p5.TOP4_QSA_T6_LAYERS else "t5"
            add_unit(
                f"L{lid}.qsa_o",
                f"L{lid}.self_attn.o_proj",
                lid,
                "qsa_o",
                [("attn_output", 2048, 4096, "Q8_G64", "FITQ_T4")],
                kl5_k,
                "4",
                lid in V6_TOP3_QSA_PROTECT_LAYERS,
                rot_in=512,
            )

    assert len(cands) == 195, f"Expected 195 demotable dense units, got {len(cands)}"
    return cands


def solve_v6_scenario(
    *,
    label: str,
    sens: dict[str, Any],
    steps: list[tuple[float, float, int, int, str, int, str]],
    all_t2_kl: float,
    probs: list[list[float]],
    v5_baseline: dict[str, Any],
    max_dense_slope: float,
    reinvest_dense_frac: float,
    reinvest_w1_sign: bool,
    delete_w1_sign: bool = True,
    shexp_fmt: str = "FITQ_T4",
    protected_q8_fmt: str = "Q8_G64",
) -> dict[str, Any]:
    """Solve one complete Harmony V6 dense + MoE scenario with exact Rule #2 accounting."""
    cands = build_v6_dense_candidates(
        sens,
        shexp_fmt=shexp_fmt,
        protect_l01=True,
        protected_q8_fmt=protected_q8_fmt,
    )

    demoted: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    for c in cands:
        if (not c["protected"]) and c["slope_kl_per_mib"] <= max_dense_slope:
            demoted.append(c)
        else:
            kept.append(c)

    dense_save_from_demote_b = sum(c["save_bytes"] for c in demoted)
    # Optional Q8_G64 -> Q8_ROW_FWHT scale-overhead savings on kept protected units
    kept_q8row_save_b = sum(c["v5_bytes"] - c["v6_protected_bytes"] for c in kept)
    total_dense_save_b = dense_save_from_demote_b + kept_q8row_save_b
    dkl_dense = sum(c["dkl"] for c in demoted)

    w1_save_b = V5A_DELETED_W1_BYTES if delete_w1_sign else 0
    reinvest_b = int(round(total_dense_save_b * reinvest_dense_frac)) + (w1_save_b if reinvest_w1_sign else 0)

    v5_exp_extra_b = int(v5_baseline["expert_extra_bytes"])
    sol = p5.solve_expert_allocation(steps, all_t2_kl, v5_exp_extra_b + reinvest_b)
    fw_moe_mib, unif_moe_mib = compute_active_moe_mib(sol["assign"], probs)

    v5_dense_b = int(v5_baseline["dense_p12_bytes"])
    v6_dense_b = v5_dense_b - total_dense_save_b
    ram_delta_b = sol["extra_bytes"] - v5_exp_extra_b - total_dense_save_b - w1_save_b

    # Exact total Tier-1 DMA-BUF (incl. lm_head W6 + V5-A deleted W1_SIGN accounting + 271 MiB runtime)
    v5_tier1_bytes = v5_dense_b + V5A_LM_HEAD_W6_BYTES + V5A_DELETED_W1_BYTES + int(v5_baseline["expert_bytes"]) + p5.V4_RUNTIME_FIXED_BYTES
    v6_tier1_bytes = v5_tier1_bytes + ram_delta_b

    dkl_exp = sol["expert_kl"] - float(v5_baseline["expert_kl"])
    net_dkl = dkl_dense + dkl_exp
    v5_tot_kl = float(v5_baseline["total_predicted_kl"])
    v6_tot_kl = v5_tot_kl + net_dkl

    # Active single-token (B=1) DDR traffic accounting (MiB/tok, FP32 GDN S 120 MiB + K8V4 KV 15.63 MiB)
    state_kv_mib = 135.63
    v5_b1_active_mib = (
        v5_dense_b / 1048576.0
        + V5A_LM_HEAD_W6_BYTES / 1048576.0
        + float(v5_baseline["active_moe_fw_mib"])
        + state_kv_mib
    )
    v6_lm_split_mib = (V5A_SPLIT_W6_HI2_S1_BYTES + V5A_SPLIT_W6_HI2_S2_K1024_BYTES) / 1048576.0
    v6_b1_active_w6_mib = v6_dense_b / 1048576.0 + V5A_LM_HEAD_W6_BYTES / 1048576.0 + fw_moe_mib + state_kv_mib
    v6_b1_active_hi2_mib = v6_dense_b / 1048576.0 + v6_lm_split_mib + fw_moe_mib + state_kv_mib

    # Active K=8 verify cycle DDR accounting (27.86 unique experts/layer out of 256, scaled by MoE ratio)
    moe_ratio = fw_moe_mib / float(v5_baseline["active_moe_fw_mib"])
    v5_k8_moe_mib = 919.0
    v6_k8_moe_mib = v5_k8_moe_mib * moe_ratio
    v5_k8_active_mib = v5_dense_b / 1048576.0 + V5A_LM_HEAD_W6_BYTES / 1048576.0 + v5_k8_moe_mib + 200.0
    v6_k8_lm_hi2_mib = (V5A_SPLIT_W6_HI2_S1_BYTES + 4 * 1024 * 1024) / 1048576.0  # ~4 MiB union lo4 for K=8
    v6_k8_active_hi2_mib = v6_dense_b / 1048576.0 + v6_k8_lm_hi2_mib + v6_k8_moe_mib + 200.0

    # SM8850 bus floor: dense+lm+state @ 75.36 GB/s (uDMA), MoE @ 62.46 GB/s (dma40)
    def _k8_floor_ms(dense_mib: float, lm_mib: float, moe_mib: float, state_mib: float = 200.0) -> float:
        t_u = ((dense_mib + lm_mib + state_mib) * 1.048576) / 75.36
        t_m = (moe_mib * 1.048576) / 62.46
        return t_u + t_m

    by_group = Counter(c["group"] for c in demoted)
    # Count native FTQ1-t4 dense matrices (75 existing in V5-A + newly demoted FITQ_T4 mats)
    new_ftq4_mats = sum(
        1 for c in demoted for m in c["matrices"] if m["v6_demoted_fmt"] == "FITQ_T4"
    )
    new_w4_mats = sum(
        1 for c in demoted for m in c["matrices"] if m["v6_demoted_fmt"] == "W4_G64_FWHT"
    )

    return {
        "label": label,
        "shexp_fmt": shexp_fmt,
        "protected_q8_fmt": protected_q8_fmt,
        "zero_dsp_changes": (protected_q8_fmt == "Q8_G64"),
        "max_dense_slope": max_dense_slope,
        "demoted_units_count": len(demoted),
        "kept_units_count": len(kept),
        "demoted_by_group": dict(sorted(by_group.items())),
        "new_ftq4_dense_mats": new_ftq4_mats,
        "total_ftq4_dense_mats": 75 + new_ftq4_mats,
        "new_w4_tile32_dense_mats": new_w4_mats,
        "dense_v5a_mib": round(v5_dense_b / 1048576.0, 2),
        "dense_v6_mib": round(v6_dense_b / 1048576.0, 2),
        "dense_saved_mib": round(total_dense_save_b / 1048576.0, 2),
        "deleted_w1_sign_mib": round(w1_save_b / 1048576.0, 2),
        "reinvested_moe_mib": round(reinvest_b / 1048576.0, 2),
        "tier1_ram_delta_vs_v5a_mib": round(ram_delta_b / 1048576.0, 2),
        "tier1_total_gib": round(v6_tier1_bytes / 1073741824.0, 4),
        "headroom_vs_11_0_gib": round(p5.RM11_MEM_AVAIL_GIB - v6_tier1_bytes / 1073741824.0, 4),
        "dkl_dense": round(dkl_dense, 6),
        "dkl_expert": round(dkl_exp, 6),
        "net_dkl_vs_v5a": round(net_dkl, 6),
        "net_dkl_vs_v5a_pct": round((net_dkl / v5_tot_kl) * 100.0, 2),
        "total_predicted_kl": round(v6_tot_kl, 6),
        "expert_cutoff_slope": sol["cutoff_slope_kl_per_mib"],
        "expert_mat_totals": sol["mat_totals"],
        "l24_39_promoted_down": sol["l24_39_promoted_down"],
        "l24_39_promoted_gate_up": sol["l24_39_promoted_gate_up"],
        "active_moe_fw_mib": round(fw_moe_mib, 2),
        "active_moe_fw_delta_mib": round(fw_moe_mib - float(v5_baseline["active_moe_fw_mib"]), 2),
        "active_moe_unif_mib": round(unif_moe_mib, 2),
        "b1_active_v5a_mib": round(v5_b1_active_mib, 1),
        "b1_active_v6_w6_mib": round(v6_b1_active_w6_mib, 1),
        "b1_active_v6_hi2_mib": round(v6_b1_active_hi2_mib, 1),
        "b1_net_saved_hi2_mib": round(v5_b1_active_mib - v6_b1_active_hi2_mib, 1),
        "k8_active_v5a_mib": round(v5_k8_active_mib, 1),
        "k8_active_v6_hi2_mib": round(v6_k8_active_hi2_mib, 1),
        "k8_net_saved_hi2_mib": round(v5_k8_active_mib - v6_k8_active_hi2_mib, 1),
        "k8_ddr_floor_v5a_ms": round(_k8_floor_ms(v5_dense_b / 1048576.0, V5A_LM_HEAD_W6_BYTES / 1048576.0, v5_k8_moe_mib), 2),
        "k8_ddr_floor_v6_hi2_ms": round(_k8_floor_ms(v6_dense_b / 1048576.0, v6_k8_lm_hi2_mib, v6_k8_moe_mib), 2),
        "demoted_units": [c["unit_id"] for c in sorted(demoted, key=lambda x: (x["layer"], x["group"]))],
        "kept_units": [c["unit_id"] for c in sorted(kept, key=lambda x: (x["layer"], x["group"]))],
        "_assign": sol["assign"],
        "_cands": cands,
    }


def export_v6_width_map(scenario: dict[str, Any]) -> dict[str, Any]:
    """Export machine-readable `auto_width_map_v6.json` for `fitq-ac` & V6 dense repacker."""
    assign = scenario["_assign"]
    demoted_set = set(scenario["demoted_units"])
    dense_map: dict[str, dict[str, Any]] = {}
    for c in scenario["_cands"]:
        is_dem = c["unit_id"] in demoted_set
        for m in c["matrices"]:
            fmt = m["v6_demoted_fmt"] if is_dem else m["v6_protected_fmt"]
            dense_map[f"L{c['layer']:02d}.{m['subkey']}"] = {
                "layer": c["layer"],
                "subkey": m["subkey"],
                "shape": m["shape"],
                "fmt": fmt,
                "bytes": m["v6_demoted_bytes"] if is_dem else m["v6_protected_bytes"],
                "rot_in": c["rot_in"] if is_dem else 64,
                "demoted": is_dem,
            }

    expert_map: dict[str, dict[str, list[str]]] = {}
    for lid in range(p5.NUM_LAYERS):
        expert_map[f"L{lid:02d}"] = {
            "gate_up": [assign[(lid, "gate_up", e)] for e in range(p5.EXPERTS_PER_LAYER)],
            "down": [assign[(lid, "down", e)] for e in range(p5.EXPERTS_PER_LAYER)],
        }

    return {
        "schema": "harmony_v6_width_map_v1",
        "scenario": scenario["label"],
        "zero_dsp_changes": scenario["zero_dsp_changes"],
        "delete_lm_head_w1_sign": True,
        "lm_head_stage1": "SPLIT_W6_hi2_K1024",
        "summary": {k: v for k, v in scenario.items() if not k.startswith("_") and k not in ("demoted_units", "kept_units")},
        "dense_assignments": dense_map,
        "expert_assignments": expert_map,
    }


def build_v5a_baseline(
    sens: dict[str, Any],
    steps: list[tuple[float, float, int, int, str, int, str]],
    all_t2_kl: float,
    probs: list[list[float]],
    v5a_report_path: Path | None = None,
) -> dict[str, Any]:
    """Compute exact V5-A baseline metrics synchronized with `v5a_plan_report.json`."""
    dense_b = V5A_DENSE_P12_BYTES
    exp_extra_b = V5A_EXPERT_EXTRA_BYTES
    fixed_dense_kl = 0.016061
    out40_kl = 0.007027

    if v5a_report_path and v5a_report_path.is_file():
        v5 = json.loads(v5a_report_path.read_text(encoding="utf-8"))["scenarios"]["stock_rot512_locked"]
        dense_b = int(v5["dense_p12_bytes"])
        exp_extra_b = int(v5["expert_extra_bytes"])
        fixed_dense_kl = float(v5["fixed_dense_kl"])
        out40_kl = float(v5["out40_kl"])

    sol5 = p5.solve_expert_allocation(steps, all_t2_kl, exp_extra_b)
    fw5, unif5 = compute_active_moe_mib(sol5["assign"], probs)
    tot_kl = sol5["expert_kl"] + fixed_dense_kl + out40_kl
    return {
        "label": "V5-A_stock_rot512_locked",
        "dense_p12_bytes": dense_b,
        "dense_p12_mib": round(dense_b / 1048576.0, 2),
        "expert_extra_bytes": sol5["extra_bytes"],
        "expert_extra_mib": sol5["extra_mib"],
        "expert_bytes": sol5["expert_bytes"],
        "expert_kl": sol5["expert_kl"],
        "fixed_dense_kl": fixed_dense_kl,
        "out40_kl": out40_kl,
        "total_predicted_kl": round(tot_kl, 6),
        "cutoff_slope_kl_per_mib": sol5["cutoff_slope_kl_per_mib"],
        "mat_totals": sol5["mat_totals"],
        "active_moe_fw_mib": round(fw5, 2),
        "active_moe_unif_mib": round(unif5, 2),
    }


def run_all_v6_scenarios(
    sens: dict[str, Any],
    *,
    v5a_report_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    ew = p5.compute_per_expert_weights(sens)
    steps, all_t2_kl = p5.build_sorted_expert_steps(sens, ew)
    probs = compute_macro_routing_probs(sens)
    v5_base = build_v5a_baseline(sens, steps, all_t2_kl, probs, v5a_report_path)

    raw_scenarios = {
        "v6_a_pareto_strict": solve_v6_scenario(
            label="V6-A_Pareto_Strict_MaxIQ",
            sens=sens, steps=steps, all_t2_kl=all_t2_kl, probs=probs, v5_baseline=v5_base,
            max_dense_slope=0.85 * 0.00018, reinvest_dense_frac=1.0, reinvest_w1_sign=True,
        ),
        "v6_b_sweet_spot_locked": solve_v6_scenario(
            label="V6-B_Sweet_Spot_Locked",
            sens=sens, steps=steps, all_t2_kl=all_t2_kl, probs=probs, v5_baseline=v5_base,
            max_dense_slope=0.00040, reinvest_dense_frac=1.0, reinvest_w1_sign=True,
        ),
        "v6_b_q8row_full_w8a8": solve_v6_scenario(
            label="V6-B_Sweet_Spot_Q8Row_W8A8",
            sens=sens, steps=steps, all_t2_kl=all_t2_kl, probs=probs, v5_baseline=v5_base,
            max_dense_slope=0.00040, reinvest_dense_frac=1.0, reinvest_w1_sign=True,
            protected_q8_fmt="Q8_ROW_FWHT",
        ),
        "v6_c_sweet_spot_lean_12g": solve_v6_scenario(
            label="V6-C_Sweet_Spot_Lean_12G",
            sens=sens, steps=steps, all_t2_kl=all_t2_kl, probs=probs, v5_baseline=v5_base,
            max_dense_slope=0.00040, reinvest_dense_frac=0.5, reinvest_w1_sign=True,
        ),
        "v6_d_max_speed": solve_v6_scenario(
            label="V6-D_Max_Speed",
            sens=sens, steps=steps, all_t2_kl=all_t2_kl, probs=probs, v5_baseline=v5_base,
            max_dense_slope=999.0, reinvest_dense_frac=1.0, reinvest_w1_sign=True,
        ),
        "v6_e_local_zero_a100_lite": solve_v6_scenario(
            label="V6-E_Local_Zero_A100_Lite",
            sens=sens, steps=steps, all_t2_kl=all_t2_kl, probs=probs, v5_baseline=v5_base,
            max_dense_slope=0.00040, reinvest_dense_frac=0.0, reinvest_w1_sign=False,
            shexp_fmt="W4_G64_FWHT",
        ),
    }

    report = {
        "schema": "harmony_v6_plan_report_v1",
        "recommended_scenario": "v6_b_sweet_spot_locked",
        "v5a_baseline": v5_base,
        "scenarios": {
            k: {sk: sv for sk, sv in sc.items() if not sk.startswith("_")}
            for k, sc in raw_scenarios.items()
        },
    }
    return report, raw_scenarios


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harmony V6 Joint Dense + MoE Width-Map Planner")
    ap.add_argument("--sensitivity", type=Path, required=True, help="Path to real Qwen4-35B-A3B sensitivity.json")
    ap.add_argument("--v5a-report", type=Path, default=V5_DIR / "v5a_plan_report.json", help="Optional V5-A plan report JSON")
    ap.add_argument("--out-report", type=Path, default=THIS_DIR / "v6_plan_report.json", help="Output V6 report JSON path")
    ap.add_argument("--out-width-map", type=Path, default=THIS_DIR / "auto_width_map_v6.json", help="Output locked V6 width map JSON")
    ap.add_argument("--scenario", type=str, default="v6_b_sweet_spot_locked", help="Scenario key to export as width map")
    args = ap.parse_args(argv)

    sens = json.loads(args.sensitivity.read_text(encoding="utf-8"))
    report, raw = run_all_v6_scenarios(sens, v5a_report_path=args.v5a_report)
    if args.scenario not in raw:
        raise ValueError(f"Unknown scenario {args.scenario!r}; expected one of {sorted(raw)}")

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    rep_bytes = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
    args.out_report.write_bytes(rep_bytes)

    wmap = export_v6_width_map(raw[args.scenario])
    wmap_bytes = (json.dumps(wmap, indent=2, sort_keys=True) + "\n").encode("utf-8")
    args.out_width_map.write_bytes(wmap_bytes)

    v5b = report["v5a_baseline"]
    print(f"V5-A baseline: dense={v5b['dense_p12_mib']:.1f} MiB, exp_extra={v5b['expert_extra_mib']:.1f} MiB, "
          f"active_moe={v5b['active_moe_fw_mib']:.2f} MiB, KL={v5b['total_predicted_kl']:.5f}")
    for k, sc in report["scenarios"].items():
        print(
            f"  {k:28s} | dense={sc['dense_v6_mib']:6.1f}M (-{sc['dense_saved_mib']:5.1f}M) | "
            f"RAM={sc['tier1_ram_delta_vs_v5a_mib']:+6.1f}M | MoE={sc['active_moe_fw_mib']:6.2f}M ({sc['active_moe_fw_delta_mib']:+5.2f}M) | "
            f"B1_save=-{sc['b1_net_saved_hi2_mib']:5.1f}M | K8_floor={sc['k8_ddr_floor_v6_hi2_ms']:5.2f}ms | "
            f"NET_dKL={sc['net_dkl_vs_v5a']:+.5f} ({sc['net_dkl_vs_v5a_pct']:+.2f}%)"
        )
    print(f"Wrote {args.out_report} (sha256={hashlib.sha256(rep_bytes).hexdigest()[:16]})")
    print(f"Wrote {args.out_width_map} (sha256={hashlib.sha256(wmap_bytes).hexdigest()[:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
