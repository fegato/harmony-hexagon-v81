#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Unit tests for hw_quant/v6/sglang_hc_prefetch_gate.py (EG-B4 Rule-1 Ceiling Gate)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import sglang_hc_prefetch_gate as hp  # noqa: E402


class _MockQwen4HC(nn.Module):
    """Exact mock of HF Qwen4 `mlp_hyper_connection` module for live hook parity test."""

    def __init__(self, hidden: int = 32, hc: int = 4, lr: int = 8) -> None:
        super().__init__()
        self.hc = hc
        self.hidden = hidden
        self.hc_norm = nn.Module()
        self.hc_norm.weight = nn.Parameter(torch.randn(hc * hidden) * 0.1)
        self.hc_norm.eps = 1e-6
        self.input_mix_weight_down = nn.Linear(hc * hidden, lr, bias=False)
        self.input_mix_weight_up = nn.Linear(lr, hc * hidden, bias=False)
        self.block_inject_weight = nn.Linear(hc * hidden, hc, bias=False)

    def forward(self, r: torch.Tensor):
        mixed = hp.hc_ffn_read_4stream(
            r,
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            hc_count=self.hc,
            eps=1e-6,
            gemma_plus_one=True,
        )
        inject = torch.zeros(*r.shape[:-1], self.hc, device=r.device, dtype=r.dtype)
        return mixed, inject


class _MockQwen4Layer(nn.Module):
    def __init__(self, hidden: int = 32, hc: int = 4, lr: int = 8) -> None:
        super().__init__()
        self.mlp_hyper_connection = _MockQwen4HC(hidden=hidden, hc=hc, lr=lr)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden, hp.N_EXPERTS, bias=False)


class TestSglangHcPrefetchGate(unittest.TestCase):
    def test_01_hc_ffn_4stream_exact_math_and_module_parity(self) -> None:
        """Verify `hc_ffn_read_4stream` matches manual scalar Qwen4 §3.1 equations and mock HF layer."""
        torch.manual_seed(1234)
        layer = _MockQwen4Layer(hidden=32, hc=4, lr=8)
        r = torch.randn(2, 5, 128, dtype=torch.float32)

        x_mod, lg_mod = hp.invoke_layer_hc_ffn_and_router(layer, r)

        # Manual scalar reference per `docs/QWEN4_MATH_SPEC.md` §3.1
        wn = (layer.mlp_hyper_connection.hc_norm.weight + 1.0).view(4, 32)
        rf = r.view(2, 5, 4, 32)
        hn = torch.empty_like(rf)
        for c in range(4):
            rms = torch.sqrt(rf[:, :, c, :].pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            hn[:, :, c, :] = (rf[:, :, c, :] / rms) * wn[c]
        lo = F.silu(F.linear(hn.reshape(2, 5, 128), layer.mlp_hyper_connection.input_mix_weight_down.weight) * 0.25)
        u = F.linear(lo, layer.mlp_hyper_connection.input_mix_weight_up.weight).view(2, 5, 4, 32)
        x_ref = 0.25 * (torch.sigmoid(u) * hn).sum(dim=2)
        lg_ref = F.linear(x_ref, layer.mlp.gate.weight)

        self.assertLess(float((x_mod - x_ref).abs().max().item()), 1e-5)
        self.assertLess(float((lg_mod - lg_ref).abs().max().item()), 1e-5)

    def test_02_lru_cache_exact_eviction_and_cold_miss_accounting(self) -> None:
        """Verify ExpertLRUCache eviction order, zero-leakage cold recall, and wasted-prefetch math."""
        lru = hp.ExpertLRUCache(capacity=4)
        h0, m0 = lru.touch_batch([0, 1, 2, 3])
        self.assertEqual((h0, m0), (0, [0, 1, 2, 3]))
        # Touching [0, 4] -> 0 hits (promoted), 4 misses (evicts LRU=1!)
        h1, m1 = lru.touch_batch([0, 4])
        self.assertEqual((h1, m1), (1, [4]))
        self.assertTrue(lru.contains(0))
        self.assertFalse(lru.contains(1))
        self.assertTrue(lru.contains(4))

        # Controlled trace: 20 train tokens hit experts 0..7; 10 eval tokens hit experts 8..15 (100% cold!)
        true_t8 = np.zeros((30, 8), dtype=np.int16)
        true_t8[:20] = np.arange(0, 8, dtype=np.int16)
        true_t8[20:] = np.arange(8, 16, dtype=np.int16)
        # Predictor predicts [0..7, 8..15] -> top-8 misses all cold experts (0% r@8), top-16 catches all (100% r@16)!
        pred_t16 = np.tile(np.arange(0, 16, dtype=np.int16), (30, 1))
        res = hp.evaluate_layer_lookahead_recall(true_t8, pred_t16, train_split_n=20, lru_capacity=8, freq_hot_k=8)
        self.assertEqual(res["lru_misses_total"], 8)  # First eval token misses all 8; then 8..15 stay cached!
        self.assertAlmostEqual(res["lru_cold_recall_8_pct"], 0.0, places=4)
        self.assertAlmostEqual(res["lru_cold_recall_16_pct"], 100.0, places=4)
        # Cache-filtered top-8 skips resident 0..7 -> hits 100% of cold misses in top-8!
        self.assertAlmostEqual(res["lru_filtered_cold_recall_8_pct"], 100.0, places=4)
        self.assertAlmostEqual(res["freq_cold_recall_16_pct"], 100.0, places=4)

    def test_03_synthetic_go_regime_and_deterministic_receipt(self) -> None:
        """Low-perturbation 4-stream lookahead passes hard >= 70% cold_recall@16 GO gate deterministically."""
        bundle = hp.make_synthetic_hc_prefetch_bundle(
            n_tokens=500,
            n_dst_layers=6,
            hidden_dim=64,
            hc_lowrank=16,
            attn_perturbation_std=0.18,
            moe_perturbation_std=0.95,
            seed=2026,
        )
        r1 = hp.evaluate_hc_prefetch_traces(bundle, primary_lru_capacity=128)
        r2 = hp.evaluate_hc_prefetch_traces(bundle, primary_lru_capacity=128)
        self.assertEqual(r1["receipt_sha256"], r2["receipt_sha256"])
        self.assertEqual(r1["gate_summary"]["verdict"], "GO_ZERO_SHOT_HC_FFN_PREFETCH")
        self.assertTrue(r1["gate_summary"]["zero_shot_post_moe_pass"])
        self.assertGreaterEqual(r1["gate_summary"]["primary_cold_recall_16_pct"], 70.0)
        self.assertGreater(r1["gate_summary"]["delta_vs_ng_v5_oracle_r16_pp"], 31.0)
        # Post-MoE lookahead MUST beat noisier pre-MoE lookahead
        post_r16 = r1["hc_ffn_zero_shot_post_moe"]["summary_all_layers"]["lru_cold_recall_16_micro_pct"]
        pre_r16 = r1["hc_ffn_zero_shot_pre_moe"]["summary_all_layers"]["lru_cold_recall_16_micro_pct"]
        self.assertGreater(post_r16, pre_r16)
        # Transition buckets must isolate L0->L1 PLE Engram jump
        self.assertIn("L0_to_L1_PLE_engram", r1["hc_ffn_zero_shot_post_moe"]["by_transition_kind"])
        self.assertIn("GDN_to_QSA", r1["hc_ffn_zero_shot_post_moe"]["by_transition_kind"])

    def test_04_synthetic_nogo_regime_below_70pct(self) -> None:
        """High-perturbation regime (< 70% cold_recall@16) MUST strictly return NO_GO."""
        bundle = hp.make_synthetic_hc_prefetch_bundle(
            n_tokens=400,
            n_dst_layers=5,
            hidden_dim=64,
            hc_lowrank=16,
            attn_perturbation_std=2.8,
            moe_perturbation_std=3.5,
            seed=77,
        )
        rn = hp.evaluate_hc_prefetch_traces(bundle, primary_lru_capacity=128)
        self.assertEqual(rn["gate_summary"]["verdict"], "NO_GO")
        self.assertFalse(rn["gate_summary"]["zero_shot_post_moe_pass"])
        self.assertLess(rn["gate_summary"]["primary_cold_recall_16_pct"], 70.0)

    def test_05_ridge_calibration_recovers_systematic_linear_shift(self) -> None:
        """Verify optional ridge residual corrector recovers a deterministic shift without train leakage."""
        rng = np.random.default_rng(314)
        n_tok, d = 400, 32
        w_router = rng.normal(0.0, 1.0 / np.sqrt(d), size=(hp.N_EXPERTS, d)).astype(np.float32)
        x_hat = rng.normal(0.0, 1.0, size=(n_tok, d)).astype(np.float32)
        # Systematic rotation/shift between L and L+1 destroys zero-shot but is linearly recoverable
        q_rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, d)))
        shift = rng.normal(0.0, 0.5, size=(1, d))
        x_true = (x_hat @ q_rot.T + shift + rng.normal(0.0, 0.05, size=(n_tok, d))).astype(np.float32)

        def _top(x, k):
            lg = x @ w_router.T
            idx = np.argsort(-lg, axis=-1)[:, :k]
            return idx.astype(np.int16)

        bundle = {
            "source_tag": "synthetic_shift_calib_test",
            "true_top8": {4: _top(x_true, 8)},
            "pred_post_top32": {4: _top(x_hat, 32)},
            "x_ffn_hat_post": {4: x_hat},
            "x_ffn_true": {4: x_true},
            "router_w": {4: w_router},
        }
        rec = hp.evaluate_hc_prefetch_traces(bundle, primary_lru_capacity=128, eval_ridge_calibration=True)
        zs_r16 = rec["hc_ffn_zero_shot_post_moe"]["summary_all_layers"]["lru_cold_recall_16_micro_pct"]
        cal_r16 = rec["hc_ffn_ridge_calibrated_post_moe"]["summary_all_layers"]["lru_cold_recall_16_micro_pct"]
        self.assertLess(zs_r16, 40.0)
        self.assertGreater(cal_r16, 90.0)
        self.assertEqual(rec["gate_summary"]["verdict"], "CONDITIONAL_GO_CALIBRATED_ONLY")

    def test_06_cli_self_test_and_pt_roundtrip(self) -> None:
        """Verify CLI --self-test, --help, and --mode evaluate-traces .pt -> LF JSON receipt."""
        script_path = SCRIPT_DIR / "sglang_hc_prefetch_gate.py"
        cp_help = subprocess.run([sys.executable, str(script_path), "--help"], capture_output=True, text=True, check=False)
        self.assertEqual(cp_help.returncode, 0, cp_help.stderr)

        cp_st = subprocess.run([sys.executable, str(script_path), "--self-test"], capture_output=True, text=True, check=False)
        self.assertEqual(cp_st.returncode, 0, cp_st.stderr)
        self.assertIn("[self-test PASS]", cp_st.stdout)

        with tempfile.TemporaryDirectory(prefix="eg_b4_test_") as td:
            tr_p = Path(td) / "hc_traces.pt"
            out_p = Path(td) / "hc_receipt.json"
            bundle = hp.make_synthetic_hc_prefetch_bundle(n_tokens=300, n_dst_layers=4, seed=55)
            torch.save(bundle, str(tr_p))
            cp_ev = subprocess.run(
                [sys.executable, str(script_path), "--mode", "evaluate-traces", "--traces", str(tr_p), "--out", str(out_p)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cp_ev.returncode, 0, cp_ev.stderr)
            raw_bytes = out_p.read_bytes()
            self.assertNotIn(b"\r\n", raw_bytes)
            rec = json.loads(raw_bytes.decode("utf-8"))
            self.assertEqual(rec["schema_version"], "harmony.eg_b4.sglang_hc_prefetch_receipt.v1")
            self.assertEqual(len(rec["receipt_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
