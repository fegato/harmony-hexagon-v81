#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/v6/test_w17cs064_lmhead_gate.py
========================================

Unit tests for `hw_quant/v6/w17cs064_lmhead_gate.py` (D2a `W17CS064` `17.03 MiB`
0-ULP Exact Rank-64 `INT8` Cauchy-Schwarz `lm_head` Certificate):
  1. Exact Qwen4 `248,320 x 2,048` byte accounting (`~17.05 MiB`, `7.1x` vs `121.72 MiB` `W2`)
     and strict IEEE FP16 outward rounding (`fp16_ceil_f64 >= x` on every edge value).
  2. 100.00% 0-ULP exactness on EN, Arabic, Code, JSON, Math (`0.00%` Arabic OOV,
     `cold_winner_exact_pct == 100.0%`) for BOTH `top_k=1` and `top_k=16` (`fp16` & `fp32` U).
  3. Adversarial zero-false-prune stress test: purely orthogonal hidden states (`h_perp == h`),
     near-tie cold logits (`1e-5` margin), and zero rows -> 0-ULP exact!
  4. Binary sidecar (`CS64`) round-trip & SHA-256 tamper rejection.
  5. Hard Rule-1 GO vs NO-GO verdicts (low-rank -> `GO_W17CS064`; isotropic high-noise -> `NO_GO_W17CS064`).
  6. CLI `--mode synthetic_unit` deterministic `receipt_sha256` & LF endings.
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

import w17cs064_lmhead_gate as cs  # noqa: E402


class TestD2aW17CS064LmHeadGate(unittest.TestCase):
    def test_01_qwen4_17mib_footprint_and_fp16_outward_rounding(self) -> None:
        # Verify exact FP16 outward rounding across tiny, subnormal, normal, and large values
        vals = np.array(
            [0.0, 1e-12, 1e-8, 5.9604644775e-8, 6.103515625e-5, 0.123456789, 1.0001, 3.1415926535, 1023.7, 65500.0],
            dtype=np.float64,
        )
        ceiled = cs.fp16_ceil_f64(vals)
        self.assertEqual(ceiled.dtype, np.float16)
        self.assertTrue(np.all(ceiled.astype(np.float64) >= vals))
        self.assertEqual(float(ceiled[0]), 0.0)
        # Ensure we didn't over-round wildly (within 2 ULPs of exact)
        for v, c in zip(vals[4:], ceiled[4:].astype(np.float64)):
            self.assertLessEqual(c - v, max(1e-4, v * 0.002))

        with self.assertRaises(OverflowError):
            cs.fp16_ceil_f64(np.array([70000.0], dtype=np.float64))
        with self.assertRaises(ValueError):
            cs.fp16_ceil_f64(np.array([-1.0], dtype=np.float64))

        # Verify exact full Qwen4 248,320 x 2,048 certificate size (~17.05 MiB total, 17.02 MiB core U+q+cert4)
        w_mini, hot_mini, _ = cs.generate_synthetic_lmhead_problem(vocab_size=1024, hidden_dim=128, hot_size=64, tokens_per_domain=2)
        cert = cs.build_w17cs064_certificate(w_mini, hot_ids=hot_mini, rank=32, basis_dtype="fp16")
        sz_q4 = cert.size_breakdown(full_vocab_model_bytes=True)
        core_mib = (sz_q4["u_basis_bytes"] + sz_q4["q_cold_i8_bytes"] + sz_q4["cert4_f16_bytes"]) / 1048576.0
        self.assertAlmostEqual(core_mib, 17.02, places=2)
        self.assertAlmostEqual(sz_q4["total_cert_mib"], 17.053, places=2)
        self.assertGreater(sz_q4["compression_vs_w2_lmhead_x"], 7.1)

        lat = cs.model_sm8850_w17cs064_latency_ms(hot_size=4096, mean_survivors=256.0, cert_mib=sz_q4["total_cert_mib"])
        self.assertLess(lat["modeled_ms_per_tok"], 0.65)
        self.assertGreater(lat["speedup_vs_w2_x"], 7.5)

    def test_02_exact_0ulp_five_domains_and_zero_arabic_oov(self) -> None:
        w, hot_ids, h_dom = cs.generate_synthetic_lmhead_problem(
            vocab_size=4096, hidden_dim=256, hot_size=256, intrinsic_rank=48, residual_std=0.03, tokens_per_domain=15, seed=101
        )
        for btype in ("fp16", "fp32"):
            cert = cs.build_w17cs064_certificate(w, hot_ids=hot_ids, rank=64, basis_dtype=btype, seed=101)
            for top_k in (1, 16):
                rec = cs.evaluate_w17cs064_gate(cert, w, h_dom, top_k=top_k, source_tag=f"unit_{btype}_k{top_k}")
                ov = rec["overall"]
                self.assertEqual(ov["exact_top1_match_pct"], 100.0)
                self.assertEqual(ov["exact_topk_match_pct"], 100.0)
                self.assertEqual(ov["max_logit_abs_err"], 0.0)
                # Confirm Arabic cold winners were actually tested and hit 100% exact (0.00% OOV!)
                ar = rec["by_domain"]["arabic"]
                self.assertGreater(ar["cold_winner_tokens"], 5)
                self.assertEqual(ar["cold_winner_exact_pct"], 100.0)
                self.assertEqual(ar["exact_top1_match_pct"], 100.0)
                if top_k == 1:
                    self.assertLess(ov["survivors_mean"], 200.0)
                    self.assertEqual(rec["gate_summary"]["verdict"], "GO_W17CS064")

    def test_03_adversarial_orthogonal_near_tie_and_zero_rows_0ulp(self) -> None:
        torch.manual_seed(999)
        v_sz, d = 2048, 256
        w = torch.randn((v_sz, d), dtype=torch.float32) * 0.2
        # Inject exact zero row and near-tie cold rows (differ by 2e-5)
        w[500] = 0.0
        w[1501] = w[1500] + 1e-5
        hot_ids = np.arange(128, dtype=np.int32)
        cert = cs.build_w17cs064_certificate(w, hot_ids=hot_ids, rank=64, basis_dtype="fp16", seed=999)

        # Construct adversarial queries:
        #  (a) purely orthogonal to U (h_perp == h),
        #  (b) aligned directly with near-tie cold row 1501,
        #  (c) extreme norm scales (1e-3 and 1e2)
        u_t = torch.from_numpy(cert.u_basis_f32)
        raw_rand = torch.randn((10, d), dtype=torch.float32)
        h_orth = raw_rand - (raw_rand @ u_t) @ u_t.T  # strictly orthogonal to span(U)!
        h_tie = (w[1501] / torch.linalg.vector_norm(w[1501])).unsqueeze(0) * 5.0
        h_scales = torch.stack([w[1000] * 1e-3, w[1001] * 50.0, torch.zeros(d)], dim=0)
        h_adv = torch.cat([h_orth, h_tie, h_scales], dim=0)

        rec = cs.evaluate_w17cs064_gate(cert, w, {"adversarial": h_adv}, top_k=8, source_tag="adversarial_stress")
        self.assertEqual(rec["overall"]["exact_top1_match_pct"], 100.0)
        self.assertEqual(rec["overall"]["exact_topk_match_pct"], 100.0)
        self.assertEqual(rec["overall"]["max_logit_abs_err"], 0.0)

        # Explicit platform-invariant tie-break regression check on h == 0 (all-zero logits)
        # where unstable torch.topk() drops token_id 0 on Linux libstdc++ std::nth_element.
        res_zero = cs.query_w17cs064_exact_topk(cert, w, torch.zeros(d, dtype=torch.float32), top_k=8)
        np.testing.assert_array_equal(res_zero["top_ids"], np.arange(8, dtype=np.int64))
        np.testing.assert_array_equal(res_zero["top_vals"], np.zeros(8, dtype=np.float32))

    def test_04_binary_sidecar_roundtrip_and_tamper_detection(self) -> None:
        w, hot_ids, h_dom = cs.generate_synthetic_lmhead_problem(vocab_size=1024, hidden_dim=128, hot_size=64, tokens_per_domain=4)
        cert = cs.build_w17cs064_certificate(w, hot_ids=hot_ids, rank=32, basis_dtype="fp16")
        with tempfile.TemporaryDirectory(prefix="w17cs_sidecar_") as td:
            sp = Path(td) / "test.w17cs"
            meta = cs.save_w17cs064_sidecar(cert, sp)
            self.assertEqual(meta["bytes"], sp.stat().st_size)
            loaded = cs.load_w17cs064_sidecar(sp)
            np.testing.assert_array_equal(loaded.hot_ids, cert.hot_ids)
            np.testing.assert_array_equal(loaded.cold_ids, cert.cold_ids)
            np.testing.assert_array_equal(loaded.q_cold_i8, cert.q_cold_i8)
            np.testing.assert_array_equal(loaded.cert4_f16.view(np.uint16), cert.cert4_f16.view(np.uint16))
            np.testing.assert_array_equal(loaded.u_basis_f16.view(np.uint16), cert.u_basis_f16.view(np.uint16))

            rec = cs.evaluate_w17cs064_gate(loaded, w, h_dom, top_k=1)
            self.assertEqual(rec["overall"]["exact_top1_match_pct"], 100.0)

            # Corrupt 1 payload byte -> SHA-256 fail-closed!
            corrupt = bytearray(sp.read_bytes())
            corrupt[-17] ^= 0xFF
            bad_p = Path(td) / "bad.w17cs"
            bad_p.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                cs.load_w17cs064_sidecar(bad_p)

    def test_05_isotropic_high_noise_triggers_nogo_honestly(self) -> None:
        # Full-rank isotropic white noise lm_head has huge residual -> survivors >> 512 -> honest NO_GO!
        torch.manual_seed(42)
        w = torch.randn((4096, 256), dtype=torch.float32)
        hot_ids = np.arange(128, dtype=np.int32)
        cert = cs.build_w17cs064_certificate(w, hot_ids=hot_ids, rank=64, basis_dtype="fp16", seed=42)
        h_dom = {"en": torch.randn((10, 256), dtype=torch.float32)}
        rec = cs.evaluate_w17cs064_gate(cert, w, h_dom, top_k=1)
        # Even on isotropic white noise, 0-ULP exactness MUST STILL BE 100.00%, while survivors trigger NO_GO!
        self.assertEqual(rec["overall"]["exact_top1_match_pct"], 100.0)
        self.assertGreater(rec["overall"]["survivors_mean"], 512.0)
        self.assertEqual(rec["gate_summary"]["verdict"], "NO_GO_W17CS064")

    def test_06_cli_synthetic_unit_deterministic_sha_and_lf(self) -> None:
        with tempfile.TemporaryDirectory(prefix="w17cs_cli_") as td:
            o1 = Path(td) / "r1.json"
            o2 = Path(td) / "r2.json"
            sc = Path(td) / "out.w17cs"
            rc1 = cs.main(["--mode", "synthetic_unit", "--seed", "7", "--save-cert", str(sc), "--out", str(o1)])
            rc2 = cs.main(["--mode", "synthetic_unit", "--seed", "7", "--out", str(o2)])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            self.assertTrue(sc.is_file())

            raw1 = o1.read_bytes()
            self.assertNotIn(b"\r\n", raw1)
            r1 = json.loads(raw1.decode("utf-8"))
            r2 = json.loads(o2.read_text(encoding="utf-8"))
            self.assertEqual(r1["receipt_sha256"], r2["receipt_sha256"])
            check = dict(r1)
            stored = check.pop("receipt_sha256")
            check.pop("elapsed_sec", None)
            calc = hashlib.sha256(json.dumps(check, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            self.assertEqual(stored, calc)
            self.assertEqual(r1["overall"]["exact_top1_match_pct"], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
