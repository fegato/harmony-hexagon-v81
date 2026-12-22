#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/lm_head_sketch_ceiling.py
==================================

Mandatory Rule-1 Real-Data Ceiling Check for `Qwen4-35B-A3B` 2-Stage `lm_head`
Shortlist Sketching (`248,320 x 2,048` `W6_G64 TILE32` from Harmony V5-A `.q4rm`).

Attribution:
  The Top-8 exact `|h|` outlier channel residual decomposition and 2-bit FWHT-128
  nibble-LUT sketch candidates evaluated here are inspired by `abdelkareemkobo/hexengine`
  (MIT License). All code below is 100% clean-room Apache-2.0 evaluation tooling.

Compares side-by-side across `top_m in {64, 128, 256, 512, 1024, 2048}`:
  1. **Harmony Current Baseline (`B0_W1_SIGN_STORED_DSP` / `B1_W1_SIGN_ASYM`):**
     `W1_SIGN` FWHT-64 + row-norm (`61.10 MiB` / `64.07 MB`).
  2. **Upgrade Candidate 1 (`C1_W1_FWHT64_TOP8`):**
     `W1_SIGN` FWHT-64 + Top-8 exact `|h|` unrotated outlier channels (scored in exact
     INT8 column-major format — evaluating BOTH full-2048 oracle bank and practical
     Static Top-64 Gram bank at `+15.16 MiB` RAM / `+1.89 MiB`/tok DRAM read!).
  3. **Upgrade Candidate 2 (`C2_W2_FWHT128_TOP8`):**
     2-bit FWHT-128 nibble-LUT sketch (`121.72 MiB` per-row / `128.83 MiB` per-G128;
     both uniform mid-riser `{-3,-1,+1,+3}` and optimal Gaussian Lloyd-Max centroids)
     + Top-8 exact `|h|` outlier channels!

Reports verbatim:
  - Real `Qwen4-35B-A3B` hidden-state outlier energy distribution (unrotated vs FWHT-64/128),
  - Exact greedy argmax match %, Top-16 recall %, mean logit regret,
  - Exact DRAM bytes read per token (`M=1` decode and `M=6` verify) & static RAM delta,
  - Hard Rule-1 **GO / NO-GO** verdict grounded strictly in observed measurements.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
V4_DIR = THIS_DIR / "v4"
if str(V4_DIR) not in sys.path:
    sys.path.insert(0, str(V4_DIR))

import test_lm_head_w1_ceiling as lm_v4  # noqa: E402

TOP_M_GRID: Tuple[int, ...] = (64, 128, 256, 512, 1024, 2048)

# Optimal 4-level Gaussian Lloyd-Max centroids and thresholds (Max 1960):
#   levels:    +/-0.45278003, +/-1.51041761  (ratio 3.33587 vs uniform 3.0)
#   threshold: 0.98159882 * sigma
_LLOYDMAX_C_LO = 0.45278003
_LLOYDMAX_C_HI = 1.51041761
_LLOYDMAX_THRESH = 0.98159882
_Q4_W6_ROW_BYTES = 2048 * 6 // 8 + (2048 // 64) * 2  # 1,536 + 64 = 1,600 B/row exact W6_G64


def _make_hadamard_np(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / np.float32(math.sqrt(float(n)))).astype(np.float32)


_H128_NP = _make_hadamard_np(128)


def apply_fwht128_torch(x: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    k = orig[-1]
    assert k % 128 == 0
    return (x.reshape(-1, k // 128, 128) @ h128).reshape(orig)


def apply_fwht64_torch(
    x: torch.Tensor,
    h64: torch.Tensor,
    s64: Optional[torch.Tensor],
) -> torch.Tensor:
    orig = x.shape
    k = orig[-1]
    assert k % 64 == 0
    y = x.reshape(-1, k // 64, 64)
    if s64 is not None:
        y = y * s64
    return (y @ h64).reshape(orig)


def inverse_fwht64_torch(
    x_rot: torch.Tensor,
    h64: torch.Tensor,
    s64: Optional[torch.Tensor],
) -> torch.Tensor:
    orig = x_rot.shape
    k = orig[-1]
    assert k % 64 == 0
    y = x_rot.reshape(-1, k // 64, 64) @ h64
    if s64 is not None:
        y = y * s64
    return y.reshape(orig)


@torch.no_grad()
def _quantize_w2_row_midriser(w: torch.Tensor) -> torch.Tensor:
    """2-bit mid-riser {-3,-1,+1,+3} * d_row (per-row FP16 scale, 121.72 MiB for 248320x2048)."""
    # Empirically optimal Gaussian clip: sigma * 2.15 / 3 -> scale ~ 0.717 * rms
    rms = torch.sqrt(w.pow(2).mean(dim=1, keepdim=True).clamp(min=1e-12))
    d = (rms * 0.50).to(torch.float16).to(torch.float32)  # levels +/-0.5*rms, +/-1.5*rms!
    d_safe = torch.where(d > 0.0, d, torch.ones_like(d))
    q = torch.clamp(torch.round((w / d_safe + 3.0) * 0.5), 0.0, 3.0)
    return (2.0 * q - 3.0) * d


@torch.no_grad()
def _quantize_w2_row_lloydmax(w: torch.Tensor) -> torch.Tensor:
    """2-bit Gaussian Lloyd-Max optimal 4-level centroids per row (FREE in nibble-LUT!)."""
    sigma = torch.sqrt(w.pow(2).mean(dim=1, keepdim=True).clamp(min=1e-12)).to(torch.float16).to(torch.float32)
    sgn = torch.where(w >= 0.0, 1.0, -1.0)
    hi = w.abs() >= (_LLOYDMAX_THRESH * sigma)
    mag = torch.where(hi, torch.full_like(w, _LLOYDMAX_C_HI), torch.full_like(w, _LLOYDMAX_C_LO))
    return sgn * mag * sigma


@torch.no_grad()
def _quantize_w2_g128_lloydmax(w: torch.Tensor) -> torch.Tensor:
    """2-bit Gaussian Lloyd-Max per 128-element FWHT block (128.83 MiB for 248320x2048)."""
    b, k = w.shape
    wg = w.view(b, k // 128, 128)
    sigma = torch.sqrt(wg.pow(2).mean(dim=2, keepdim=True).clamp(min=1e-12)).to(torch.float16).to(torch.float32)
    sgn = torch.where(wg >= 0.0, 1.0, -1.0)
    hi = wg.abs() >= (_LLOYDMAX_THRESH * sigma)
    mag = torch.where(hi, torch.full_like(wg, _LLOYDMAX_C_HI), torch.full_like(wg, _LLOYDMAX_C_LO))
    return (sgn * mag * sigma).view(b, k)


def analyze_outlier_distribution(
    suites: Dict[str, np.ndarray],
    gram_cov: np.ndarray,
    apply_sign: bool,
) -> Dict[str, Any]:
    """Measure unrotated vs FWHT-64 vs FWHT-128 top-k activation energy & static Gram coverage."""
    diag_c = np.diag(gram_cov)
    gram_top = np.argsort(diag_c)[::-1]
    out: Dict[str, Any] = {
        "gram_top16_channels": [int(i) for i in gram_top[:16]],
        "gram_diag_top_k_energy_pct": {
            f"top{k}": round(float(diag_c[gram_top[:k]].sum() / max(float(diag_c.sum()), 1e-12) * 100.0), 2)
            for k in (1, 4, 8, 16, 32, 64)
        },
        "suites": {},
    }
    for sname, arr in suites.items():
        sq_orig = arr.astype(np.float64) ** 2
        tot = np.maximum(sq_orig.sum(axis=1, keepdims=True), 1e-12)
        ss_orig = np.sort(sq_orig, axis=1)[:, ::-1]
        arr_f64 = lm_v4.apply_fwht64_np(arr, apply_sign=apply_sign).astype(np.float64) ** 2
        ss_f64 = np.sort(arr_f64, axis=1)[:, ::-1]
        arr_f128 = ((arr.reshape(-1, 2048 // 128, 128) @ _H128_NP).reshape(arr.shape).astype(np.float64)) ** 2
        ss_f128 = np.sort(arr_f128, axis=1)[:, ::-1]

        dyn_top8 = np.argsort(sq_orig, axis=1)[:, -8:]
        cov_stats: Dict[str, float] = {}
        for c_pool in (8, 16, 32, 64):
            pool = set(int(i) for i in gram_top[:c_pool])
            cov_stats[f"recall_in_static_top{c_pool}_pct"] = round(
                float(np.mean([sum(1 for j in row if int(j) in pool) / 8.0 for row in dyn_top8]) * 100.0), 2
            )

        out["suites"][sname] = {
            "n_vecs": int(arr.shape[0]),
            "unrotated_top8_energy_pct": round(float((ss_orig[:, :8].sum(axis=1) / tot[:, 0]).mean() * 100.0), 2),
            "unrotated_top32_energy_pct": round(float((ss_orig[:, :32].sum(axis=1) / tot[:, 0]).mean() * 100.0), 2),
            "fwht64_top8_energy_pct": round(float((ss_f64[:, :8].sum(axis=1) / tot[:, 0]).mean() * 100.0), 2),
            "fwht128_top8_energy_pct": round(float((ss_f128[:, :8].sum(axis=1) / tot[:, 0]).mean() * 100.0), 2),
            **cov_stats,
        }
    return out


def compute_memory_and_bandwidth_table(
    v_rows: int = 248320,
    k_cols: int = 2048,
    top_m_grid: Sequence[int] = TOP_M_GRID,
) -> Dict[str, Any]:
    """Rule #2 Full-System Cost Accounting: static RAM + per-token DRAM reads (M=1 & M=6)."""
    full_w6_bytes = v_rows * _Q4_W6_ROW_BYTES  # 397,312,000 B (378.91 MiB)
    w1_bytes = v_rows * (k_cols // 8) + v_rows * 2  # 64,066,560 B (61.10 MiB)
    w2_row_bytes = v_rows * (k_cols // 4) + v_rows * 2  # 127,636,480 B (121.72 MiB)
    w2_g128_bytes = v_rows * (k_cols // 4) + v_rows * (k_cols // 128) * 2  # 135,086,080 B (128.83 MiB)
    top8_col_read_bytes = 8 * v_rows  # 1,986,560 B (1.89 MiB) contiguous INT8 column reads
    static64_col_ram_bytes = 64 * v_rows + 64 * 4  # 15,892,736 B (15.16 MiB)
    full2048_col_ram_bytes = k_cols * v_rows + k_cols * 4  # 508,567,552 B (485.01 MiB!)

    specs = {
        "B0_W1_SIGN_STORED_DSP": (w1_bytes, w1_bytes),
        "B1_W1_SIGN_ASYM_FWHT64": (w1_bytes, w1_bytes),
        "C1A_W1_FWHT64_TOP8_ORACLE2048": (w1_bytes + full2048_col_ram_bytes, w1_bytes + top8_col_read_bytes),
        "C1B_W1_FWHT64_TOP8_STATIC64": (w1_bytes + static64_col_ram_bytes, w1_bytes + top8_col_read_bytes),
        "C1C_W1_SYM_FWHT64_TOP8_STATIC64": (w1_bytes + static64_col_ram_bytes, w1_bytes + top8_col_read_bytes),
        "C2A_W2_ROW_FWHT128_ONLY": (w2_row_bytes, w2_row_bytes),
        "C2B_W2_ROW_FWHT128_TOP8_ORACLE2048": (w2_row_bytes + full2048_col_ram_bytes, w2_row_bytes + top8_col_read_bytes),
        "C2C_W2_ROW_FWHT128_TOP8_STATIC64": (w2_row_bytes + static64_col_ram_bytes, w2_row_bytes + top8_col_read_bytes),
        "C2D_W2_G128_FWHT128_TOP8_STATIC64": (w2_g128_bytes + static64_col_ram_bytes, w2_g128_bytes + top8_col_read_bytes),
        "C2E_W2_MIDRISER_FWHT128_TOP8_STATIC64": (w2_row_bytes + static64_col_ram_bytes, w2_row_bytes + top8_col_read_bytes),
    }

    table: Dict[str, Any] = {
        "full_exact_w6_lm_head_bytes": full_w6_bytes,
        "full_exact_w6_lm_head_mib": round(full_w6_bytes / (1024.0 ** 2), 2),
        "w6_row_bytes": _Q4_W6_ROW_BYTES,
        "methods": {},
    }
    for mname, (extra_ram_b, stage1_read_b) in specs.items():
        by_m: Dict[str, Any] = {}
        for tm in top_m_grid:
            stage2_m1_b = tm * _Q4_W6_ROW_BYTES
            tot_m1_b = stage1_read_b + stage2_m1_b
            # On M=6 speculative verify: stage1 sketch read once for all 6 rows (amortized!), stage2 worst-case 6*top_m
            tot_m6_per_tok_b = (stage1_read_b + 6 * stage2_m1_b) / 6.0
            full_m6_per_tok_b = full_w6_bytes / 6.0
            by_m[str(tm)] = {
                "m1_total_read_bytes": int(tot_m1_b),
                "m1_total_read_mib": round(tot_m1_b / (1024.0 ** 2), 2),
                "m1_bw_speedup_vs_full_w6_x": round(full_w6_bytes / float(tot_m1_b), 2),
                "m6_per_tok_read_mib": round(tot_m6_per_tok_b / (1024.0 ** 2), 2),
                "m6_bw_speedup_vs_full_w6_x": round(full_m6_per_tok_b / float(tot_m6_per_tok_b), 2),
            }
        table["methods"][mname] = {
            "extra_ram_bytes": int(extra_ram_b),
            "extra_ram_mib": round(extra_ram_b / (1024.0 ** 2), 2),
            "stage1_read_bytes": int(stage1_read_b),
            "stage1_read_mib": round(stage1_read_b / (1024.0 ** 2), 2),
            "by_top_m": by_m,
        }
    return table


@torch.no_grad()
def evaluate_sketch_candidates_streaming(
    w_rot_f16: np.ndarray,
    suites: Dict[str, np.ndarray],
    gram_cov: np.ndarray,
    *,
    apply_sign: bool,
    tid6_w1_packed: Optional[np.ndarray],
    tid7_rnorm: Optional[np.ndarray],
    device: torch.device,
    top_m_grid: Sequence[int] = TOP_M_GRID,
) -> Dict[str, Any]:
    """Stream real `248,320 x 2,048` `lm_head` ONCE on CUDA across all candidate sketch methods."""
    v_rows, k_cols = w_rot_f16.shape
    max_m = max(top_m_grid)
    chunk_v = 8192

    # Build unified X_all [N_tot, 2048]
    suite_slices: List[Tuple[str, int, int]] = []
    x_list: List[np.ndarray] = []
    cur = 0
    for sname, arr in suites.items():
        x_list.append(arr)
        suite_slices.append((sname, cur, cur + int(arr.shape[0])))
        cur += int(arr.shape[0])
    x_orig_np = np.concatenate(x_list, axis=0).astype(np.float32)
    n_tot = int(x_orig_np.shape[0])

    h64 = torch.from_numpy(lm_v4._H64_NP).to(device=device, dtype=torch.float32)
    s64 = torch.from_numpy(lm_v4._S64_NP).to(device=device, dtype=torch.float32) if apply_sign else None
    h128 = torch.from_numpy(_H128_NP).to(device=device, dtype=torch.float32)

    x_orig = torch.from_numpy(x_orig_np).to(device=device, dtype=torch.float32)  # [N_tot, 2048]
    x_rot64_signed = apply_fwht64_torch(x_orig, h64, s64)
    x_rot64_unsigned = apply_fwht64_torch(x_orig, h64, None)
    x_sign64_unsigned = torch.where(x_rot64_unsigned >= 0.0, 1.0, -1.0)
    x_rot128 = apply_fwht128_torch(x_orig, h128)

    # Dynamic Top-8 outlier masks in UNROTATED space:
    #   1) Oracle-2048: unconstrained top-8 |h_orig| out of all 2048 channels
    #   2) Static-64:   top-8 |h_orig| restricted to the 64 static Gram-diagonal channels (+15.16 MiB RAM!)
    diag_c = np.diag(gram_cov)
    static64_idx = torch.from_numpy(np.argsort(diag_c)[::-1][:64].copy()).to(device=device, dtype=torch.long)

    _, idx_top8_oracle = torch.topk(x_orig.abs(), k=8, dim=1)  # [N_tot, 8]
    x_top8_oracle = torch.zeros_like(x_orig).scatter(1, idx_top8_oracle, x_orig.gather(1, idx_top8_oracle))
    x_res_oracle = x_orig - x_top8_oracle
    x_res_oracle_rot64 = apply_fwht64_torch(x_res_oracle, h64, s64)
    x_res_oracle_rot128 = apply_fwht128_torch(x_res_oracle, h128)

    x_sub64 = x_orig.index_select(1, static64_idx)  # [N_tot, 64]
    _, local_top8_s64 = torch.topk(x_sub64.abs(), k=8, dim=1)
    idx_top8_static64 = static64_idx[local_top8_s64]  # [N_tot, 8]
    x_top8_static64 = torch.zeros_like(x_orig).scatter(1, idx_top8_static64, x_orig.gather(1, idx_top8_static64))
    x_res_static64 = x_orig - x_top8_static64
    x_res_static64_rot64 = apply_fwht64_torch(x_res_static64, h64, s64)
    x_res_static64_sign64 = torch.where(x_res_static64_rot64 >= 0.0, 1.0, -1.0)
    x_res_static64_rot128 = apply_fwht128_torch(x_res_static64, h128)

    # Pre-compute per-column INT8 scales for W_orig across ALL 248,320 rows in one tiny pass!
    col_amax = torch.zeros((k_cols,), dtype=torch.float32, device=device)
    for r0 in range(0, v_rows, chunk_v):
        r1 = min(r0 + chunk_v, v_rows)
        wc_rot = torch.from_numpy(w_rot_f16[r0:r1]).to(device=device, dtype=torch.float32)
        wc_orig = inverse_fwht64_torch(wc_rot, h64, s64)
        col_amax = torch.maximum(col_amax, wc_orig.abs().amax(dim=0))
    col_q8_scale = (col_amax / 127.0).clamp(min=1e-8)  # [2048]

    methods: List[str] = [
        "B1_W1_SIGN_ASYM_FWHT64",
        "C1A_W1_FWHT64_TOP8_ORACLE2048",
        "C1B_W1_FWHT64_TOP8_STATIC64",
        "C1C_W1_SYM_FWHT64_TOP8_STATIC64",
        "C2A_W2_ROW_FWHT128_ONLY",
        "C2B_W2_ROW_FWHT128_TOP8_ORACLE2048",
        "C2C_W2_ROW_FWHT128_TOP8_STATIC64",
        "C2D_W2_G128_FWHT128_TOP8_STATIC64",
        "C2E_W2_MIDRISER_FWHT128_TOP8_STATIC64",
    ]
    if tid6_w1_packed is not None and tid7_rnorm is not None:
        methods.insert(0, "B0_W1_SIGN_STORED_DSP")

    exact_top16_vals = torch.full((n_tot, 16), -1e30, dtype=torch.float32, device=device)
    exact_top16_ids = torch.zeros((n_tot, 16), dtype=torch.int64, device=device)

    top_scores = {m: torch.full((n_tot, max_m), -1e30, dtype=torch.float32, device=device) for m in methods}
    top_ids = {m: torch.zeros((n_tot, max_m), dtype=torch.int64, device=device) for m in methods}
    top_exact_z = {m: torch.full((n_tot, max_m), -1e30, dtype=torch.float32, device=device) for m in methods}

    t0 = time.perf_counter()
    for r0 in range(0, v_rows, chunk_v):
        r1 = min(r0 + chunk_v, v_rows)
        nv = r1 - r0
        wc_rot64 = torch.from_numpy(w_rot_f16[r0:r1]).to(device=device, dtype=torch.float32)  # [nv, 2048]
        wc_orig = inverse_fwht64_torch(wc_rot64, h64, s64)
        wc_rot128 = apply_fwht128_torch(wc_orig, h128)

        # Exact W6_G64 logits [N_tot, nv]
        z_exact = x_rot64_signed @ wc_rot64.T
        c_v16, c_i16 = torch.topk(z_exact, k=min(16, nv), dim=1)
        cat_v = torch.cat([exact_top16_vals, c_v16], dim=1)
        cat_i = torch.cat([exact_top16_ids, c_i16 + r0], dim=1)
        mv, mp = torch.topk(cat_v, k=16, dim=1)
        exact_top16_vals = mv
        exact_top16_ids = torch.gather(cat_i, 1, mp)

        # Exact INT8 column-quantized W_orig for Top-8 outlier residual scoring!
        wc_orig_q8 = torch.round(wc_orig / col_q8_scale[None, :]).clamp(-127.0, 127.0) * col_q8_scale[None, :]
        z_top8_oracle = x_top8_oracle @ wc_orig_q8.T
        z_top8_static64 = x_top8_static64 @ wc_orig_q8.T

        def _merge(mname: str, sc_mat: torch.Tensor) -> None:
            tk = min(max_m, nv)
            cv, ci_loc = torch.topk(sc_mat, k=tk, dim=1)
            cz = torch.gather(z_exact, 1, ci_loc)
            ci = ci_loc + r0
            ns, pos = torch.topk(torch.cat([top_scores[mname], cv], dim=1), k=max_m, dim=1)
            top_scores[mname] = ns
            top_ids[mname] = torch.gather(torch.cat([top_ids[mname], ci], dim=1), 1, pos)
            top_exact_z[mname] = torch.gather(torch.cat([top_exact_z[mname], cz], dim=1), 1, pos)

        # B0: Harmony current stored tid=6 W1_SIGN (unsigned FWHT-64) + tid=7 rnorm
        if tid6_w1_packed is not None and tid7_rnorm is not None:
            bits = np.unpackbits(tid6_w1_packed[r0:r1], axis=1, bitorder="little")
            w1_t = torch.from_numpy(bits).to(device=device, dtype=torch.float32) * 2.0 - 1.0
            rn_t = torch.from_numpy(tid7_rnorm[r0:r1]).to(device=device, dtype=torch.float32)
            _merge("B0_W1_SIGN_STORED_DSP", (x_sign64_unsigned @ w1_t.T) * rn_t[None, :])

        # B1 / C1: W1_SIGN FWHT-64 (asymmetric optimal per-row alpha = mean(|w_v|))
        w1_sgn = torch.where(wc_rot64 >= 0.0, 1.0, -1.0)
        w1_alpha = wc_rot64.abs().mean(dim=1, keepdim=True).to(torch.float16).to(torch.float32)
        w1_hat = w1_sgn * w1_alpha
        _merge("B1_W1_SIGN_ASYM_FWHT64", x_rot64_signed @ w1_hat.T)
        _merge("C1A_W1_FWHT64_TOP8_ORACLE2048", z_top8_oracle + (x_res_oracle_rot64 @ w1_hat.T))
        _merge("C1B_W1_FWHT64_TOP8_STATIC64", z_top8_static64 + (x_res_static64_rot64 @ w1_hat.T))

        # C1C: Symmetric 1-bit popcount W1_SIGN + exact Top-8 (calibrated scaling by sqrt(pi/2)*||h_res||/sqrt(K))
        h_res_scale = x_res_static64_rot64.abs().mean(dim=1, keepdim=True)  # exact E[|x_res|] scale match!
        _merge("C1C_W1_SYM_FWHT64_TOP8_STATIC64", z_top8_static64 + (x_res_static64_sign64 @ w1_hat.T) * h_res_scale)

        # C2: 2-bit FWHT-128 nibble-LUT sketches (Lloyd-Max per-row, Lloyd-Max per-G128, mid-riser per-row)
        w2_lm_row = _quantize_w2_row_lloydmax(wc_rot128)
        w2_lm_g128 = _quantize_w2_g128_lloydmax(wc_rot128)
        w2_mr_row = _quantize_w2_row_midriser(wc_rot128)

        _merge("C2A_W2_ROW_FWHT128_ONLY", x_rot128 @ w2_lm_row.T)
        _merge("C2B_W2_ROW_FWHT128_TOP8_ORACLE2048", z_top8_oracle + (x_res_oracle_rot128 @ w2_lm_row.T))
        _merge("C2C_W2_ROW_FWHT128_TOP8_STATIC64", z_top8_static64 + (x_res_static64_rot128 @ w2_lm_row.T))
        _merge("C2D_W2_G128_FWHT128_TOP8_STATIC64", z_top8_static64 + (x_res_static64_rot128 @ w2_lm_g128.T))
        _merge("C2E_W2_MIDRISER_FWHT128_TOP8_STATIC64", z_top8_static64 + (x_res_static64_rot128 @ w2_mr_row.T))

    elapsed_s = time.perf_counter() - t0

    # Aggregate metrics per suite and per top_m
    ex_top1_id = exact_top16_ids[:, 0].cpu().numpy()
    ex_top1_val = exact_top16_vals[:, 0].cpu().numpy()
    ex_top16_np = exact_top16_ids.cpu().numpy()

    results: Dict[str, Any] = {"stream_elapsed_s": round(elapsed_s, 2), "suites": {}}
    for sname, i0, i1 in suite_slices:
        ns = i1 - i0
        s_res: Dict[str, Any] = {"n_vecs": ns, "methods": {}}
        for mname in methods:
            m_ids = top_ids[mname][i0:i1].cpu().numpy()      # [ns, max_m]
            m_ez = top_exact_z[mname][i0:i1].cpu().numpy()   # [ns, max_m]
            m_out: Dict[str, Any] = {}
            for tm in top_m_grid:
                sub_ids = m_ids[:, :tm]
                sub_ez = m_ez[:, :tm]
                # Exact greedy argmax match: stage-2 picks argmax exact logit inside shortlist!
                best_pos = np.argmax(sub_ez, axis=1)
                pred_top1 = sub_ids[np.arange(ns), best_pos]
                pred_top1_z = sub_ez[np.arange(ns), best_pos]
                top1_match_pct = float(np.mean(pred_top1 == ex_top1_id[i0:i1]) * 100.0)
                regret = float(np.mean(np.maximum(0.0, ex_top1_val[i0:i1] - pred_top1_z)))

                # Exact Top-16 recall: fraction of true top-16 tokens present in shortlist[:tm]
                rec16_list = []
                for r in range(ns):
                    short_set = set(sub_ids[r].tolist())
                    hits = sum(1 for tid in ex_top16_np[i0 + r].tolist() if tid in short_set)
                    rec16_list.append(hits / 16.0)
                top16_rec_pct = float(np.mean(rec16_list) * 100.0)

                m_out[str(tm)] = {
                    "greedy_top1_match_pct": round(top1_match_pct, 2),
                    "top16_recall_pct": round(top16_rec_pct, 2),
                    "mean_top1_logit_regret": round(regret, 5),
                }
            s_res["methods"][mname] = m_out
        results["suites"][sname] = s_res
    return results


def build_rule1_verdict(
    eval_res: Dict[str, Any],
    bw_table: Dict[str, Any],
) -> Dict[str, Any]:
    """Derive transparent Rule-1 GO / NO-GO verdict from measured real-data numbers."""
    # Check primary real golden + realistic peaked + hard unconditioned regimes at top_m=256 and top_m=1024
    g_all = eval_res["suites"].get("golden_all28", {}).get("methods", {})
    g_tr = eval_res["suites"].get("golden_trunk4", {}).get("methods", {})
    g_pk = eval_res["suites"].get("gram_peaked", {}).get("methods", {})
    g_uc = eval_res["suites"].get("gram_uncond", {}).get("methods", {})

    def _pick(suite_m: Dict[str, Any], method: str, tm: str) -> Dict[str, float]:
        return suite_m.get(method, {}).get(tm, {"greedy_top1_match_pct": 0.0, "top16_recall_pct": 0.0})

    summary_rows: Dict[str, Any] = {}
    for mname in (
        "B0_W1_SIGN_STORED_DSP",
        "B1_W1_SIGN_ASYM_FWHT64",
        "C1B_W1_FWHT64_TOP8_STATIC64",
        "C2A_W2_ROW_FWHT128_ONLY",
        "C2C_W2_ROW_FWHT128_TOP8_STATIC64",
        "C2D_W2_G128_FWHT128_TOP8_STATIC64",
    ):
        if mname not in g_all:
            continue
        bw = bw_table["methods"][mname]
        summary_rows[mname] = {
            "extra_ram_mib": bw["extra_ram_mib"],
            "m1_read_mib_at_512": bw["by_top_m"]["512"]["m1_total_read_mib"],
            "m1_bw_speedup_at_512_x": bw["by_top_m"]["512"]["m1_bw_speedup_vs_full_w6_x"],
            "golden_all28_top256": _pick(g_all, mname, "256"),
            "golden_all28_top512": _pick(g_all, mname, "512"),
            "golden_trunk4_top512": _pick(g_tr, mname, "512"),
            "gram_peaked_top512": _pick(g_pk, mname, "512"),
            "gram_uncond_top512": _pick(g_uc, mname, "512"),
        }

    c1_pk = _pick(g_pk, "C1B_W1_FWHT64_TOP8_STATIC64", "512")["greedy_top1_match_pct"]
    c1_g28 = _pick(g_all, "C1B_W1_FWHT64_TOP8_STATIC64", "512")["greedy_top1_match_pct"]
    c2_pk = _pick(g_pk, "C2C_W2_ROW_FWHT128_TOP8_STATIC64", "512")["greedy_top1_match_pct"]
    c2_g28 = _pick(g_all, "C2C_W2_ROW_FWHT128_TOP8_STATIC64", "512")["greedy_top1_match_pct"]
    c2_uc = _pick(g_uc, "C2C_W2_ROW_FWHT128_TOP8_STATIC64", "512")["greedy_top1_match_pct"]
    b0_g28 = _pick(g_all, "B0_W1_SIGN_STORED_DSP", "512")["greedy_top1_match_pct"]
    b0_pk = _pick(g_pk, "B0_W1_SIGN_STORED_DSP", "512")["greedy_top1_match_pct"]

    # Hard Rule-1 bar: lossless-grade shortlist needs >=99.0% greedy match on BOTH real golden AND gram_peaked
    # AND >=95% on hard unconditioned gram_uncond (or else uncertified flips hurt coding/math accuracy!)
    if c2_g28 >= 99.0 and c2_pk >= 99.0 and c2_uc >= 95.0:
        verdict = "GO_CANDIDATE2_W2_FWHT128_TOP8"
    elif c1_g28 >= 99.0 and c1_pk >= 99.0:
        verdict = "CONDITIONAL_GO_CANDIDATE1_W1_TOP8"
    elif c2_g28 >= 96.0 and c2_pk >= 98.0:
        verdict = "CONDITIONAL_GO_OPTIN_ONLY_W2_FWHT128_TOP8"
    else:
        verdict = "NO_GO_KEEP_FULL_W6_OR_OPTIN_ONLY"

    return {
        "verdict": verdict,
        "b0_baseline_top512_greedy_pct": {"golden_all28": b0_g28, "gram_peaked": b0_pk},
        "c1_w1_top8_static64_top512_greedy_pct": {"golden_all28": c1_g28, "gram_peaked": c1_pk},
        "c2_w2_fwht128_top8_static64_top512_greedy_pct": {
            "golden_all28": c2_g28, "gram_peaked": c2_pk, "gram_uncond": c2_uc,
        },
        "comparison_at_top512": summary_rows,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Rule-1 Real-Data Qwen4-35B-A3B LM-Head Top-8 Outlier + 2-bit FWHT-128 Sketch Ceiling Check."
    )
    ap.add_argument("--q4rm", type=Path, required=True, help="Path to real Harmony .q4rm trunk containing W6 lm_head")
    ap.add_argument("--golden-dir", type=Path, required=True, help="Dir containing real Qwen4 models/golden/*.f32 files")
    ap.add_argument("--gram", type=Path, required=True, help="Path to real 2.44M-token output.input.safetensors Gram")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON report output path")
    ap.add_argument("--device", type=str, default="auto", help="Compute device: auto/cuda/cpu")
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args(argv)

    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    t_start = time.perf_counter()
    print(f"[lm_head_sketch_ceiling] Loading real lm_head descriptors from {args.q4rm} (dev={dev}) ...", flush=True)
    descs = lm_v4.read_lm_head_descriptors(args.q4rm)
    d2 = descs[2]
    apply_sign = bool((d2["flags"] & 0x80) != 0)
    w_rot_f16 = lm_v4.load_real_lm_head_w_rot(args.q4rm, d2)
    tid6_w1, tid7_rnorm = lm_v4.load_tid6_w1_and_tid7_rnorm(args.q4rm, descs)
    print(
        f"[lm_head_sketch_ceiling] Loaded W_rot={w_rot_f16.shape} f16 (apply_sign={apply_sign}, "
        f"tid6={'yes' if tid6_w1 is not None else 'no'}) in {time.perf_counter() - t_start:.1f}s",
        flush=True,
    )

    suites_raw, paired_logits, suite_meta = lm_v4.build_real_data_suites(
        args.golden_dir, args.gram, None, w_rot_f16, apply_sign,
        n_gram_uncond=512, n_gram_peaked=1024, n_golden_perturb=256, seed=args.seed,
    )
    # Split golden_real into exact 40L trunk (tok1+seq4+mtp=4) vs DFlash2 (24) + combined all28
    g_all = suites_raw["golden_real"]
    suites: Dict[str, np.ndarray] = {
        "golden_trunk4": g_all[:4],
        "golden_dflash2_24": g_all[4:],
        "golden_all28": g_all,
        "golden_perturb": suites_raw["golden_perturb"],
        "gram_peaked": suites_raw["gram_peaked"],
        "gram_uncond": suites_raw["gram_uncond"],
    }
    gram_cov, n_gram_toks = lm_v4.load_gram_covariance(args.gram)

    print("[lm_head_sketch_ceiling] Verifying golden logit parity vs models/golden/*logits*.f32 ...", flush=True)
    golden_parity = lm_v4.verify_golden_logit_parity(w_rot_f16, paired_logits, apply_sign, dev)

    print("[lm_head_sketch_ceiling] Measuring real hidden-state outlier channel distribution ...", flush=True)
    outlier_report = analyze_outlier_distribution(suites, gram_cov, apply_sign)

    print("[lm_head_sketch_ceiling] Streaming 248,320 x 2,048 lm_head across all sketch candidates ...", flush=True)
    eval_res = evaluate_sketch_candidates_streaming(
        w_rot_f16, suites, gram_cov,
        apply_sign=apply_sign,
        tid6_w1_packed=tid6_w1,
        tid7_rnorm=tid7_rnorm,
        device=dev,
        top_m_grid=TOP_M_GRID,
    )
    bw_table = compute_memory_and_bandwidth_table(w_rot_f16.shape[0], w_rot_f16.shape[1], TOP_M_GRID)
    verdict = build_rule1_verdict(eval_res, bw_table)

    report = {
        "schema": "harmony_lm_head_sketch_ceiling_v1",
        "attribution": "Top-8 outlier residual & 2-bit FWHT-128 nibble-LUT candidates inspired by abdelkareemkobo/hexengine (MIT).",
        "lm_head_shape": list(w_rot_f16.shape),
        "lm_head_apply_sign": apply_sign,
        "gram_tokens": n_gram_toks,
        "suite_meta": suite_meta,
        "golden_logit_parity": golden_parity,
        "outlier_distribution": outlier_report,
        "bandwidth_and_memory": bw_table,
        "evaluation": eval_res,
        "rule1_verdict": verdict,
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Compact console summary table
    print("\n=== REAL-DATA LM-HEAD SKETCH CEILING SUMMARY ===")
    for sname in ("golden_trunk4", "golden_all28", "gram_peaked", "gram_uncond"):
        print(f"\nSuite: {sname} (N={eval_res['suites'][sname]['n_vecs']})")
        hdr = f"{'Method':38s} | {'RAM':>6s} | " + " | ".join(f"M={m:<4d} (g1/r16)" for m in TOP_M_GRID)
        print(hdr)
        print("-" * len(hdr))
        for mname, by_m in eval_res["suites"][sname]["methods"].items():
            ram = bw_table["methods"][mname]["extra_ram_mib"]
            cols = " | ".join(
                f"{by_m[str(m)]['greedy_top1_match_pct']:5.1f}/{by_m[str(m)]['top16_recall_pct']:5.1f}"
                for m in TOP_M_GRID
            )
            print(f"{mname:38s} | {ram:5.1f}M | {cols}")
    print(f"\nRULE-1 VERDICT: {verdict['verdict']} (elapsed={report['total_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
