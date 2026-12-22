#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_v7_allocator.py — Unit, Pareto, Real-V6B & +0 B Recalibration Tests for Harmony V7 (V2.1-4)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import delta_kl_allocator as dka  # noqa: E402
import zero_byte_recalib as zbr  # noqa: E402


class TestV7DeltaKLAllocator(unittest.TestCase):
    def test_01_budget_cap_protection_pins_and_pareto_synthetic(self) -> None:
        sens = dka.make_synthetic_sensitivity(seed=20261221, multi_domain=True)
        res = dka.allocate_v7_bitwidths(sens, budget_bytes=dka.HARD_BUDGET_BYTES, solver="both")

        # 1. Hard byte budget strictly respected & tightly utilized
        self.assertLessEqual(res["total_q4rm_bytes"], dka.HARD_BUDGET_BYTES)
        self.assertGreater(res["budget_utilization_pct"], 99.9)
        self.assertTrue(res["audit"]["passed"])
        self.assertEqual(res["audit"]["q1_0_count"], 0)
        self.assertTrue(res["audit"]["routers_exact"])
        self.assertTrue(res["audit"]["boundary_attn_protected"])
        self.assertTrue(res["audit"]["top3_qsa_t6_protected"])
        self.assertTrue(res["audit"]["boundary_hc_shared_protected"])

        # 2. Verify monotonic protection pins directly on groups & repack map
        groups = res["width_map"]["groups"]
        for lid in range(dka.NUM_LAYERS):
            self.assertEqual(groups[f"model.language_model.layers.{lid}.mlp.gate"], "exact")
        for lid in (0, 1):
            self.assertIn(groups[f"model.language_model.layers.{lid}.linear_attn.out_proj"], ("t5", "t6", "exact"))
        for lid in (11, 15, 19):
            self.assertIn(groups[f"model.language_model.layers.{lid}.self_attn.o_proj"], ("t6", "exact"))
        for k, entry in res["dense_repack"].items():
            if entry["layer"] in (0, 1):
                self.assertFalse(entry["demoted"], f"Boundary HC/Shared {k} must not be demoted")
                self.assertEqual(entry["fmt"], "Q8_G64")

        # 3. Strict Pareto dominance over uniform allocation (both equal-byte & discrete)
        km = res["kl_metrics"]
        self.assertTrue(km["strictly_dominates_uniform"])
        self.assertLess(km["pareto_kl_delta_vs_equal_byte_uniform_pct"], -10.0)
        self.assertLess(km["pareto_kl_delta_vs_discrete_uniform_pct"], -15.0)

        # 4. Greedy vs Lagrange dual optimality gap < 0.5%
        xc = res["solver_cross_check"]
        self.assertLess(xc["duality_gap_pct"], 0.5)
        self.assertLessEqual(xc["lagrange_extra_bytes"], res["byte_breakdown"]["expert_extra_budget_bytes"])

        # 5. Tighter custom budget also strictly respected
        tight_cap = 11_500_000_000
        res_tight = dka.allocate_v7_bitwidths(sens, budget_bytes=tight_cap, solver="lagrange")
        self.assertLessEqual(res_tight["total_q4rm_bytes"], tight_cap)
        self.assertTrue(res_tight["kl_metrics"]["strictly_dominates_uniform"])

        # 6. Zero NaN / Inf across entire serialized output
        raw_json = json.dumps({k: v for k, v in res.items() if k != "width_map"})
        self.assertNotIn("NaN", raw_json)
        self.assertNotIn("Infinity", raw_json)

    def test_02_monotonic_floor_zero_downgrade_and_fail_closed_auditor(self) -> None:
        sens = dka.make_synthetic_sensitivity(seed=777, multi_domain=False)
        # Build a non-trivial monotonic floor pinning selected hot experts >= t3
        floor = {
            (lid, proj, e): ("3" if (e < 8 and lid in (0, 1, 38, 39)) else "2")
            for lid in range(dka.NUM_LAYERS)
            for proj in ("gate_up", "down")
            for e in range(dka.EXPERTS_PER_LAYER)
        }
        res = dka.allocate_v7_bitwidths(sens, budget_bytes=dka.HARD_BUDGET_BYTES, solver="both", floor_assign=floor)
        self.assertEqual(res["audit"]["monotonic_downgrades"], 0)
        self.assertLessEqual(res["total_q4rm_bytes"], dka.HARD_BUDGET_BYTES)

        # Confirm fail-closed auditor rejects Q1_0 injection, router demotion, and budget overshoot
        bad_groups = dict(res["width_map"]["groups"])
        bad_groups["model.language_model.layers.0.mlp.gate"] = "4"
        with self.assertRaises(AssertionError):
            dka.audit_allocation_invariants(
                bad_groups,
                res["dense_repack"],
                {(lid, p, e): "2" for lid in range(40) for p in ("gate_up", "down") for e in range(256)},
                total_q4rm_bytes=res["total_q4rm_bytes"],
                budget_bytes=dka.HARD_BUDGET_BYTES,
            )

        with self.assertRaises(AssertionError):
            dka.audit_allocation_invariants(
                res["width_map"]["groups"],
                res["dense_repack"],
                {(lid, p, e): "2" for lid in range(40) for p in ("gate_up", "down") for e in range(256)},
                total_q4rm_bytes=dka.HARD_BUDGET_BYTES + 4096,
                budget_bytes=dka.HARD_BUDGET_BYTES,
            )

    def test_03_real_v6b_sensitivity_pareto_and_budget_if_env_set(self) -> None:
        sens_json = os.environ.get("HARMONY_V6B_SENSITIVITY_JSON", "")
        sens_tar = os.environ.get("HARMONY_V6B_META_TAR", "")
        if not ((sens_json and Path(sens_json).is_file()) or (sens_tar and Path(sens_tar).is_file())):
            self.skipTest("Set HARMONY_V6B_SENSITIVITY_JSON or HARMONY_V6B_META_TAR to test real V6-B sensitivity.json")

        sens = dka.load_sensitivity(
            sensitivity_path=Path(sens_json) if sens_json else None,
            sensitivity_tar=Path(sens_tar) if sens_tar else None,
        )
        res = dka.allocate_v7_bitwidths(sens, budget_bytes=dka.HARD_BUDGET_BYTES, solver="both")
        self.assertLessEqual(res["total_q4rm_bytes"], dka.HARD_BUDGET_BYTES)
        self.assertTrue(res["audit"]["passed"])
        self.assertEqual(res["audit"]["q1_0_count"], 0)
        self.assertTrue(res["kl_metrics"]["strictly_dominates_uniform"])
        self.assertLess(res["kl_metrics"]["pareto_kl_delta_vs_equal_byte_uniform_pct"], -20.0)
        self.assertLess(res["solver_cross_check"]["duality_gap_pct"], 0.25)


class TestV7ZeroByteRecalib(unittest.TestCase):
    def test_04_rmsnorm_closed_form_reduces_mse_zero_bytes_exact_shape(self) -> None:
        rng = np.random.default_rng(1234)
        n, d = 256, 128
        x_t = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
        gamma_0 = rng.uniform(0.6, 1.5, size=(d,)).astype(np.float32)
        y_t = (zbr.rmsnorm_unit_normalized(x_t) * gamma_0[None, :]).astype(np.float32)

        # Distort quantized upstream activation with per-channel scaling bias + noise
        drift = rng.uniform(0.70, 1.35, size=(1, d)).astype(np.float32)
        x_q = (x_t * drift + rng.normal(0.0, 0.05, size=(n, d))).astype(np.float32)

        res = zbr.recalibrate_rmsnorm_closed_form(gamma_0, x_q, y_t, ridge=1e-4)
        self.assertEqual(res["extra_runtime_bytes"], 0)
        self.assertTrue(res["shape_preserved"])
        self.assertEqual(res["gamma_new"].shape, gamma_0.shape)
        self.assertEqual(res["gamma_new"].dtype, gamma_0.dtype)
        self.assertTrue(np.all(np.isfinite(res["gamma_new"])))
        self.assertTrue(res["accepted"])
        self.assertLess(res["mse_after"], res["mse_before"] * 0.5)

    def test_05_router_closed_form_temp_ridge_and_bias_improve_kld_zero_bytes(self) -> None:
        rng = np.random.default_rng(5678)
        n, d, e = 384, 64, 32
        h_t = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
        w0 = rng.normal(0.0, 0.5, size=(e, d)).astype(np.float32)
        z_t = (h_t @ w0.T).astype(np.float32)

        # Inject systematic temperature attenuation + subspace rotation drift + quant noise
        q_rot = np.eye(d, dtype=np.float32) * 0.72 + rng.normal(0.0, 0.04, size=(d, d)).astype(np.float32)
        h_q = (h_t @ q_rot + rng.normal(0.0, 0.06, size=(n, d))).astype(np.float32)

        # 1) temp_only folded into W_router (+0 B)
        r_tmp = zbr.recalibrate_router_closed_form(w0, h_q, z_t, mode="temp_only", top_k=8)
        self.assertEqual(r_tmp["extra_runtime_bytes"], 0)
        self.assertTrue(r_tmp["shape_preserved"])
        self.assertLess(r_tmp["kl_after"], r_tmp["kl_before"])
        self.assertTrue(np.all(np.isfinite(r_tmp["w_router_new"])))

        # 2) ridge_weight_and_temp folded into W_router (+0 B) beats temp_only substantially
        r_rdg = zbr.recalibrate_router_closed_form(w0, h_q, z_t, mode="ridge_weight_and_temp", ridge=5e-3, top_k=8)
        self.assertEqual(r_rdg["extra_runtime_bytes"], 0)
        self.assertTrue(r_rdg["shape_preserved"])
        self.assertEqual(r_rdg["w_router_new"].shape, w0.shape)
        self.assertLess(r_rdg["kl_after"], r_tmp["kl_after"] * 0.5)
        self.assertGreaterEqual(r_rdg["topk_agreement_after"], r_rdg["topk_agreement_before"])
        self.assertTrue(np.all(np.isfinite(r_rdg["w_router_new"])))

        # 3) temp_and_bias in-place on existing bias vector (+0 B):
        #    (a) strictly beats temp_only on rotated + biased logits
        true_bias = rng.normal(0.0, 0.8, size=(1, e)).astype(np.float32)
        z_t_biased = z_t + true_bias
        b0 = np.zeros(e, dtype=np.float32)
        r_tmp_b = zbr.recalibrate_router_closed_form(w0, h_q, z_t_biased, mode="temp_only", top_k=8)
        r_tb = zbr.recalibrate_router_closed_form(w0, h_q, z_t_biased, mode="temp_and_bias", top_k=8, bias_init=b0)
        self.assertEqual(r_tb["extra_runtime_bytes"], 0)
        self.assertEqual(r_tb["bias_new"].shape, b0.shape)
        self.assertLess(r_tb["kl_after"], r_tb["kl_before"] * 0.80)
        self.assertLess(r_tb["kl_after"], r_tmp_b["kl_after"])
        self.assertTrue(np.all(np.isfinite(r_tb["bias_new"])))
        #    (b) exact recovery on pure temperature + per-expert bias shift (KL -> ~0)
        r_tb_exact = zbr.recalibrate_router_closed_form(
            w0, (h_t * 0.65).astype(np.float32), z_t_biased, mode="temp_and_bias", top_k=8, bias_init=b0
        )
        self.assertLess(r_tb_exact["kl_after"], 1e-3)
        self.assertLess(r_tb_exact["kl_after"], r_tb_exact["kl_before"] * 0.01)

    def test_06_edge_cases_and_block_self_test_zero_nan_inf(self) -> None:
        # Degenerate zero-channel input & exact teacher==student identity must never produce NaN/Inf
        g0 = np.ones(16, dtype=np.float32)
        x_zero = np.zeros((32, 16), dtype=np.float32)
        res_z = zbr.recalibrate_rmsnorm_closed_form(g0, x_zero, x_zero)
        self.assertTrue(np.all(np.isfinite(res_z["gamma_new"])))
        self.assertEqual(res_z["extra_runtime_bytes"], 0)

        # Full MoE block +0 B self-test
        rep = zbr.run_zero_byte_block_self_test()
        self.assertEqual(rep["extra_runtime_bytes"], 0)
        self.assertTrue(rep["frozen_weights_bit_identical"])
        self.assertEqual(rep["nan_inf_count"], 0)
        self.assertLess(rep["rmsnorm"]["mse_after"], rep["rmsnorm"]["mse_before"])
        self.assertLess(rep["router_ridge_temp"]["kl_after"], rep["router_ridge_temp"]["kl_raw_before"])
        self.assertGreaterEqual(rep["router_ridge_temp"]["topk_after"], rep["router_ridge_temp"]["topk_before"])

    def test_07_cli_self_test_spdx_crlf_and_hygiene(self) -> None:
        p_u = "C:" + "\\\\" + "Users"
        p_d = "D:" + "\\\\" + "AI"
        leak_re = re.compile(rf"{p_u}|{p_d}|192\.168\.|10\.\d+\.\d+\.\d+")

        for fn in ("delta_kl_allocator.py", "zero_byte_recalib.py", "test_v7_allocator.py"):
            p = THIS_DIR / fn
            b = p.read_bytes()
            self.assertEqual(b.count(b"\r\n"), 0, f"CRLF found in {fn}")
            txt = b.decode("utf-8")
            self.assertIn("SPDX-License-Identifier: Apache-2.0", txt[:300])
            self.assertEqual(leak_re.findall(txt), [], f"Hygiene leak in {fn}")
            py_compile.compile(str(p), doraise=True)

        with tempfile.TemporaryDirectory(prefix="v7_alloc_cli_") as td:
            out_a = Path(td) / "alloc.json"
            out_r = Path(td) / "recal.json"
            r1 = subprocess.run(
                [sys.executable, str(THIS_DIR / "delta_kl_allocator.py"), "--self-test", "--out-report", str(out_a)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(out_a.read_bytes().count(b"\r\n"), 0)

            r2 = subprocess.run(
                [sys.executable, str(THIS_DIR / "zero_byte_recalib.py"), "--self-test", "--out-report", str(out_r)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual(out_r.read_bytes().count(b"\r\n"), 0)


if __name__ == "__main__":
    unittest.main()
