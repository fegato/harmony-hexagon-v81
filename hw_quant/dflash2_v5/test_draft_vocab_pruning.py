#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_draft_vocab_pruning.py — Unit, Analytical & Real-Data Gate Tests for V2.1-2 Draft Vocab Pruning."""

from __future__ import annotations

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

import draft_vocab_pruning_ceiling as dvp  # noqa: E402


class TestDraftVocabPruningCeiling(unittest.TestCase):
    def test_01_analytical_logits_top1_top8_and_regret(self) -> None:
        logits = np.full((3, 64), -10.0, dtype=np.float32)
        # Row 0: top-1 = 5 (val=10.0), top-2..8 = 6..12 (vals 9..3)
        for j, tid in enumerate(range(5, 13)):
            logits[0, tid] = 10.0 - j
        # Row 1: top-1 = 50 (val=8.0), second = 4 (val=6.5)
        logits[1, 50] = 8.0
        logits[1, 4] = 6.5
        for j, tid in enumerate(range(51, 57)):
            logits[1, tid] = 5.0 - 0.1 * j
        # Row 2: top-1 = 1 (val=7.0), top-2..8 = 2..8
        for j, tid in enumerate(range(1, 9)):
            logits[2, tid] = 7.0 - 0.5 * j

        # Mask covers [0..32): misses row 1's top-1 (50) and 6 of its top-8 (50..56 except 4)
        mask = np.zeros(64, dtype=bool)
        mask[:32] = True
        res = dvp.eval_logits_pruning(logits, mask)
        self.assertEqual(res["rows"], 3)
        self.assertAlmostEqual(res["top1_match_pct"], 200.0 / 3.0, places=2)
        # Top-8 hits: row 0 -> 8/8, row 1 -> 1/8 (only id 4), row 2 -> 8/8 => 17/24 = 70.833%
        self.assertAlmostEqual(res["top8_recall_pct"], 100.0 * 17.0 / 24.0, places=2)
        # Regret: row 0 -> 0.0, row 1 -> 8.0 - 6.5 = 1.5, row 2 -> 0.0 => mean = 0.5
        self.assertAlmostEqual(res["mean_top1_logit_regret"], 0.5, places=5)

    def test_02_arabic_high_id_trap_and_bilingual_recovery(self) -> None:
        bundle = dvp.build_synthetic_self_test_bundle(vocab_size=4_096, seed=42)
        rep = dvp.evaluate_pruning_ceiling(bundle, sweep_sizes=(512, 1024, 1536, 2048))
        self.assertEqual(rep["mode"], "synthetic_self_test")

        # Naive prefix at 1024 misses ALL high-ID Arabic tokens (placed at [3764..4064))
        pols_1024 = rep["sweep_results"]["1024"]["policies"]
        self.assertEqual(pols_1024["naive_bpe_prefix"]["domains"]["arabic"]["coverage_pct"], 0.0)
        # Bilingual policies recover Arabic dramatically
        self.assertGreater(pols_1024["bilingual_stratified_freq"]["domains"]["arabic"]["coverage_pct"], 90.0)
        self.assertEqual(pols_1024["bilingual_pin_all_arabic"]["domains"]["arabic"]["coverage_pct"], 100.0)
        self.assertEqual(pols_1024["bilingual_pin_all_arabic"]["arabic_teacher_top1_recall_pct"], 100.0)

        # Monotonicity across V_draft for naive_bpe_prefix and oracle_static_upper_bound
        prev_en = -1.0
        for vs in ("512", "1024", "1536", "2048"):
            cur_en = rep["sweep_results"][vs]["policies"]["oracle_static_upper_bound"]["domains"]["english"]["coverage_pct"]
            self.assertGreaterEqual(cur_en, prev_en - 1e-6)
            prev_en = cur_en

    def test_03_hardware_accounting_and_amdahl_invariants(self) -> None:
        prev_w2 = 0.0
        for vd in dvp.DEFAULT_SWEEP_SIZES:
            hw = dvp.compute_hardware_accounting(
                vd,
                min_domain_recall_pct=90.0,
                mean_domain_recall_pct=93.0,
            )
            w2_mib = hw["head_size_mib"]["W2_LMHEAD_C2A"]
            self.assertGreater(w2_mib, prev_w2)
            prev_w2 = w2_mib
            self.assertAlmostEqual(
                hw["head_size_mib"]["W6_G64"],
                vd * dvp.ROW_BYTES_W6_G64 / 1_048_576.0,
                places=2,
            )
            # Check exact zero NaN/Inf across all numeric hardware fields
            flat = json.dumps(hw)
            self.assertNotIn("NaN", flat)
            self.assertNotIn("Infinity", flat)
            # At 90% recall, Amdahl net tok/s must be negative (AL collapse > DDR savings)
            self.assertLess(hw["amdahl_k8_speculative"]["worst_dom"]["net_tps_delta_vs_hi2_pct"], 0.0)

        # At 100% recall, trimming 248K -> 32K must yield strictly positive net tok/s speedup
        hw100 = dvp.compute_hardware_accounting(32_768, min_domain_recall_pct=100.0, mean_domain_recall_pct=100.0)
        self.assertGreater(hw100["amdahl_k8_speculative"]["mean_4dom"]["net_tps_delta_vs_hi2_pct"], 0.0)
        self.assertAlmostEqual(hw100["amdahl_k8_speculative"]["mean_4dom"]["al_delta_pct"], 0.0, places=5)

    def test_04_rule1_verdict_honesty_and_cli_self_test(self) -> None:
        script = THIS_DIR / "draft_vocab_pruning_ceiling.py"
        r_help = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
        self.assertEqual(r_help.returncode, 0, r_help.stderr)

        with tempfile.TemporaryDirectory(prefix="dvp_test_") as td:
            out_j = Path(td) / "self_test_report.json"
            r_st = subprocess.run(
                [sys.executable, str(script), "--self-test", "--out-json", str(out_j)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_st.returncode, 0, r_st.stderr)
            self.assertTrue(out_j.is_file())
            raw_bytes = out_j.read_bytes()
            self.assertEqual(raw_bytes.count(b"\r\n"), 0, "JSON output must be LF-only")
            rep = json.loads(raw_bytes.decode("utf-8"))
            self.assertEqual(rep["schema"], "harmony_v21_draft_vocab_pruning_ceiling_v1")
            self.assertEqual(rep["rule1_verdict"]["lossless_target_verification_vocab"], 4096)

    def test_05_spdx_crlf_hygiene_and_py_compile(self) -> None:
        p_u = "C:" + "\\\\" + "Users"
        p_d = "D:" + "\\\\" + "AI"
        leak_re = re.compile(rf"{p_u}|{p_d}|192\.168\.|10\.\d+\.\d+\.\d+")
        for fn in ("draft_vocab_pruning_ceiling.py", "test_draft_vocab_pruning.py"):
            p = THIS_DIR / fn
            b = p.read_bytes()
            self.assertEqual(b.count(b"\r\n"), 0, f"CRLF found in {fn}")
            txt = b.decode("utf-8")
            self.assertIn("SPDX-License-Identifier: Apache-2.0", txt[:300])
            self.assertEqual(leak_re.findall(txt), [], f"Local path/IP leak in {fn}")
            py_compile.compile(str(p), doraise=True)

    def test_06_optional_real_qwen4_data_integration(self) -> None:
        tok_env = os.environ.get("HARMONY_QWEN4_TOKENIZER_JSON", "")
        gdir_env = os.environ.get("HARMONY_GOLDEN_DIR", "")
        tar_env = os.environ.get("HARMONY_V6B_META_TAR", "")
        if not (tok_env and Path(tok_env).is_file() and gdir_env and Path(gdir_env).is_dir() and tar_env and Path(tar_env).is_file()):
            self.skipTest("Set HARMONY_QWEN4_TOKENIZER_JSON, HARMONY_GOLDEN_DIR, HARMONY_V6B_META_TAR to run live real-data gate")

        bundle = dvp.load_real_evaluation_bundle(
            tokenizer_json=Path(tok_env),
            golden_dir=Path(gdir_env),
            calib_tar=Path(tar_env),
            calib_npz=Path(os.environ["HARMONY_CALIB_NPZ"]) if os.environ.get("HARMONY_CALIB_NPZ") else None,
            eval_npz=Path(os.environ["HARMONY_EVAL_NPZ"]) if os.environ.get("HARMONY_EVAL_NPZ") else None,
        )
        rep = dvp.evaluate_pruning_ceiling(bundle, sweep_sizes=dvp.DEFAULT_SWEEP_SIZES)
        self.assertEqual(rep["mode"], "real_qwen4_data")
        self.assertEqual(rep["vocab_summary"]["vocab_size"], 248_320)
        self.assertEqual(rep["golden_counts"]["dflash2_logit_rows"], 21)
        self.assertEqual(rep["golden_counts"]["trunk_logit_rows"], 4)
        # Verify honest Rule-1 NO-GO on 16K (~7.6 MiB VTCM-hot)
        self.assertEqual(rep["rule1_verdict"]["target_7p6mib_vtcm_16k_verdict"], "HARD_NO_GO")
        # Verify naive prefix < 35% on Arabic even at 65,536 while bilingual_pin_all_arabic >= 99%
        p65 = rep["sweep_results"]["65536"]["policies"]
        self.assertLess(p65["naive_bpe_prefix"]["domains"]["arabic"]["coverage_pct"], 35.0)
        self.assertGreaterEqual(p65["bilingual_pin_all_arabic"]["domains"]["arabic"]["coverage_pct"], 99.0)


if __name__ == "__main__":
    unittest.main()
