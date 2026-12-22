#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/v7/test_accuracy_quant_allocator.py
============================================

Unit tests for `hw_quant/v7/accuracy_quant_allocator.py` (D8a `LookAtMyQuant`
Focused-Contest Exact-Byte 3-Stage Allocator + Zero-Runtime-Cost `suh` Sinkhorn
RMSNorm Folding before `FWHT-512`):
  1. Per-token focused-contest extraction of all 7 features (`entropy`, `top1_prob`,
     `margin_12`, `is_think`, `is_post_think`, `is_special_boundary`, `is_digit_or_code`)
     and normalized weighting behavior.
  2. 3-stage exact-byte Lagrangian + Residual-DP allocation across Harmony's dense spine
     + `{t1p5, t2, t2p5, t3, t4}` experts (zero overshoot, tight `64 KiB` quantum pack,
     strict Pareto dominance, `{t1p5..t4}` beats `{t2..t4}` at equal bytes, boundary pins intact).
  3. Direct proof that Stage-3 exact-quantum DP beats greedy on a 0/1-knapsack trap.
  4. Zero-runtime-cost `suh` Sinkhorn RMSNorm folding: exact functional equivalence
     (`0 B`, `0` ops), strong column RMS imbalance reduction, and post-`FWHT-512` quant gain!
  5. CLI `--self-test` deterministic `receipt_sha256` & LF line endings.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import accuracy_quant_allocator as aqa  # noqa: E402
import delta_kl_allocator as dka  # noqa: E402
import fitq_syav_codecs as fq  # noqa: E402


class TestD8aAccuracyQuantAllocator(unittest.TestCase):
    def test_01_focused_contest_all_7_features_and_weighting(self) -> None:
        # Construct 8 tokens with explicit roles:
        #  0: <|im_start|> (special boundary)
        #  1: easy high-margin prose token
        #  2: <think> (special + think)
        #  3: narrow-margin reasoning token inside <think>
        #  4: </think> (special + think end)
        #  5: post-think answer digit "42" (post_think + digit_or_code + narrow margin)
        #  6: post-think easy word
        #  7: <|im_end|> (special boundary)
        v_sz = 16
        logits = torch.zeros((8, v_sz), dtype=torch.float32)
        for i in range(8):
            logits[i, 0] = 6.0  # default high margin (6.0 nats)
        # Narrow margin (0.15 nats) on tokens 3 and 5
        logits[3, 0] = 2.15; logits[3, 1] = 2.00; logits[3, 2] = 1.60
        logits[5, 0] = 2.15; logits[5, 1] = 2.00; logits[5, 2] = 1.80

        tok_ids = np.array([
            aqa.TOK_IM_START,
            100,
            aqa.TOK_THINK_START,
            200,
            aqa.TOK_THINK_END,
            300,
            400,
            aqa.TOK_IM_END,
        ], dtype=np.int64)
        texts = ["<|im_start|>", "hello", "<think>", "check", "</think>", "42", "done", "<|im_end|>"]

        feats = aqa.extract_token_features(logits, tok_ids, token_texts=texts)
        for k in ("entropy", "top1_prob", "margin_12", "is_think", "is_post_think", "is_special_boundary", "is_digit_or_code"):
            self.assertIn(k, feats)
            self.assertEqual(len(feats[k]), 8)

        self.assertTrue(feats["is_special_boundary"][0] and feats["is_special_boundary"][7])
        self.assertTrue(feats["is_think"][2] and feats["is_think"][3] and feats["is_think"][4])
        self.assertFalse(feats["is_think"][5] or feats["is_think"][1])
        self.assertTrue(feats["is_post_think"][5] and feats["is_post_think"][6])
        self.assertFalse(feats["is_post_think"][1] or feats["is_post_think"][3])
        self.assertTrue(feats["is_digit_or_code"][5])
        self.assertFalse(feats["is_digit_or_code"][1])
        self.assertAlmostEqual(float(feats["margin_12"][5]), 0.15, places=4)
        self.assertGreater(float(feats["entropy"][5]), float(feats["entropy"][1]))

        weights = aqa.compute_focused_contest_weights(feats)
        self.assertAlmostEqual(float(np.mean(weights)), 1.0, places=6)
        self.assertTrue(np.all(weights > 0.0))
        # Post-think narrow-margin digit (idx 5) MUST outweigh easy prose (idx 1) and post-think easy word (idx 6)
        self.assertGreater(weights[5], weights[1] * 2.5)
        self.assertGreater(weights[5], weights[6])
        self.assertGreater(weights[3], weights[1])
        self.assertGreater(weights[0], weights[1])

        # Verify focused-contest weighted KL penalizes flips on contested token 5 more than on easy token 1
        stud_bad_5 = logits.clone(); stud_bad_5[5, 1] = 2.50  # flips contested post-think digit!
        stud_bad_1 = logits.clone(); stud_bad_1[1, 1] = 6.35  # flips easy prose token!
        m5 = aqa.compute_weighted_kl_metrics(logits, stud_bad_5, weights)
        m1 = aqa.compute_weighted_kl_metrics(logits, stud_bad_1, weights)
        self.assertGreater(m5["top1_flip_focused_weighted_pct"], m1["top1_flip_focused_weighted_pct"])

    def test_02_3stage_exact_byte_allocator_with_t1p5_vs_t2_floor(self) -> None:
        sens = dka.make_synthetic_sensitivity(seed=20261221, multi_domain=True)

        rep_t2 = aqa.allocate_accuracy_quant_v7(sens, budget_bytes=dka.HARD_BUDGET_BYTES, allow_t1p5=False)
        rep_t15 = aqa.allocate_accuracy_quant_v7(sens, budget_bytes=dka.HARD_BUDGET_BYTES, allow_t1p5=True)

        for rep in (rep_t2, rep_t15):
            self.assertLessEqual(rep["total_q4rm_bytes"], dka.HARD_BUDGET_BYTES)
            self.assertGreater(rep["budget_utilization_pct"], 99.95)
            self.assertLess(rep["unused_budget_bytes"], 2 * aqa.QUANTUM_BYTES)
            self.assertTrue(rep["audit"]["passed"])
            self.assertTrue(rep["audit"]["routers_exact"])
            self.assertTrue(rep["audit"]["top3_qsa_t6_protected"])
            self.assertEqual(rep["audit"]["boundary_t1p5_violations"], 0)
            self.assertLess(rep["kl_metrics"]["duality_gap_pct"], 0.5)
            self.assertTrue(rep["kl_metrics"]["strictly_dominates_uniform"])
            self.assertLessEqual(rep["kl_metrics"]["stage3_expert_kl"], rep["kl_metrics"]["stage2_expert_kl"] + 1e-12)

        self.assertEqual(rep_t2["expert_code_counts"]["t1p5"], 0)
        self.assertGreater(rep_t15["expert_code_counts"]["t1p5"], 0)
        # Reinvesting cold-expert t1p5 savings into hot experts MUST strictly lower total expert KL!
        self.assertLess(rep_t15["kl_metrics"]["stage3_expert_kl"], rep_t2["kl_metrics"]["stage3_expert_kl"])

        # Tighter 10.2 GB budget (below all-t2 floor!) MUST succeed cleanly when allow_t1p5=True
        tight_budget = 10_500_000_000
        rep_tight = aqa.allocate_accuracy_quant_v7(sens, budget_bytes=tight_budget, allow_t1p5=True)
        self.assertLessEqual(rep_tight["total_q4rm_bytes"], tight_budget)
        self.assertGreater(rep_tight["expert_code_counts"]["t1p5"], 1000)

    def test_03_exact_residual_dp_beats_greedy_on_knapsack_trap(self) -> None:
        # Classic 0/1-knapsack trap with rem_q = 4:
        #   item 0: dq=3, gain=4.0 (slope=1.333) -> greedy picks item 0 alone (total gain=4.0, 1 quantum wasted)
        #   item 1: dq=2, gain=2.6 (slope=1.300)
        #   item 2: dq=2, gain=2.6 (slope=1.300) -> exact DP picks items 1+2 (total gain=5.2, 0 quanta wasted!)
        items = [
            {"opts": [{"tok": "2", "quanta": 0, "kl": 10.0}, {"tok": "3", "quanta": 3, "kl": 6.0}]},
            {"opts": [{"tok": "2", "quanta": 0, "kl": 10.0}, {"tok": "2.5", "quanta": 2, "kl": 7.4}]},
            {"opts": [{"tok": "2", "quanta": 0, "kl": 10.0}, {"tok": "2.5", "quanta": 2, "kl": 7.4}]},
        ]
        polished, final_q, n_up = aqa._solve_stage3_exact_byte_dp_polish(items, [0, 0, 0], budget_quanta_vs_t2=4)
        self.assertEqual(polished, [0, 1, 1], "Stage-3 exact DP must beat greedy on 0/1 knapsack trap!")
        self.assertEqual(final_q, 4)
        self.assertEqual(n_up, 2)

    def test_04_suh_sinkhorn_zero_runtime_cost_exact_invariance_and_fwht512_gain(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(2026)
        k_dim = 512
        gamma = (torch.ones(k_dim, dtype=torch.float32) + torch.randn(k_dim, generator=gen) * 0.15)
        # Create heavy-tailed channel outliers (16 outlier channels 12x larger!) across paired gate & up matrices
        col_scale = torch.ones(k_dim, dtype=torch.float32)
        col_scale[:16] = 12.0
        col_scale[16:32] = 0.25
        w_gate = torch.randn((256, k_dim), generator=gen, dtype=torch.float32) * 0.04 * col_scale[None, :]
        w_up = torch.randn((256, k_dim), generator=gen, dtype=torch.float32) * 0.04 * col_scale[None, :]

        res = aqa.suh_sinkhorn_balance_and_fold(gamma, [w_gate, w_up], n_iters=24, s_min=0.2, s_max=5.0, fwht_block=512)
        self.assertEqual(res["extra_runtime_bytes"], 0)
        self.assertEqual(res["extra_runtime_ops"], 0)
        self.assertEqual(res["fwht_block_used"], 512)
        self.assertEqual(res["gamma_new"].shape, gamma.shape)
        self.assertEqual(res["weights_new"][0].shape, w_gate.shape)
        self.assertEqual(res["weights_new"][1].shape, w_up.shape)
        self.assertTrue(torch.isfinite(res["gamma_new"]).all())

        # 1. Exact functional equivalence before quantization (0 runtime error!)
        x = torch.randn((32, k_dim), generator=gen, dtype=torch.float32)
        y_g_orig = aqa._rms_norm_f32(x, gamma) @ w_gate.T
        y_g_fold = aqa._rms_norm_f32(x, res["gamma_new"]) @ res["weights_new"][0].T
        y_u_orig = aqa._rms_norm_f32(x, gamma) @ w_up.T
        y_u_fold = aqa._rms_norm_f32(x, res["gamma_new"]) @ res["weights_new"][1].T
        self.assertLess(float((y_g_orig - y_g_fold).abs().max().item()), 1e-4)
        self.assertLess(float((y_u_orig - y_u_fold).abs().max().item()), 1e-4)

        # 2. Dramatically reduces channel RMS imbalance
        self.assertGreater(res["imbalance_reduction_x"], 3.0)
        self.assertLess(res["col_rms_imbalance_after"], res["col_rms_imbalance_before"] * 0.35)

        # 3. Verify post-FWHT-512 group-64 W4 quantization MSE improves under activation-weighted error!
        def _w4_g64_quant_mse(w_mat: torch.Tensor, g_vec: torch.Tensor) -> float:
            signs = fq.deterministic_rademacher(k_dim, "test_suh_q", w_mat.device)
            wr = fq.apply_fwht_cols(w_mat, 512, signs)
            wg = wr.reshape(w_mat.shape[0], k_dim // 64, 64)
            s = (wg.abs().amax(dim=-1, keepdim=True) / 7.5).clamp(min=1e-7)
            q = torch.round(wg / s + 7.5).clamp(0.0, 15.0)
            dq = fq.inv_fwht_cols(((2.0 * q - 15.0) * (0.5 * s)).reshape_as(wr), 512, signs)
            y_ref = aqa._rms_norm_f32(x, g_vec) @ w_mat.T
            y_q = aqa._rms_norm_f32(x, g_vec) @ dq.T
            return float((y_ref - y_q).pow(2).mean().item())

        mse_before = _w4_g64_quant_mse(w_gate, gamma)
        mse_after = _w4_g64_quant_mse(res["weights_new"][0], res["gamma_new"])
        self.assertLess(mse_after, mse_before * 0.65, f"suh Sinkhorn must reduce post-FWHT-512 quant MSE ({mse_after} vs {mse_before})")

    def test_05_cli_self_test_deterministic_sha_and_lf(self) -> None:
        with tempfile.TemporaryDirectory(prefix="d8a_cli_") as td:
            o1 = Path(td) / "a1.json"
            o2 = Path(td) / "a2.json"
            rc1 = aqa.main(["--self-test", "--out", str(o1)])
            rc2 = aqa.main(["--self-test", "--out", str(o2)])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            raw1 = o1.read_bytes()
            self.assertNotIn(b"\r\n", raw1)
            r1 = json.loads(raw1.decode("utf-8"))
            r2 = json.loads(o2.read_text(encoding="utf-8"))
            self.assertEqual(r1["schema_version"], "harmony.d8a.accuracy_quant_allocator.v1")
            self.assertEqual(r1["receipt_sha256"], r2["receipt_sha256"])
            check = dict(r1)
            stored = check.pop("receipt_sha256")
            check.pop("elapsed_sec", None)
            calc = hashlib.sha256(json.dumps(check, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            self.assertEqual(stored, calc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
