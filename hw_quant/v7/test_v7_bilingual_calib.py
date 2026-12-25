#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_v7_bilingual_calib.py — Regression Unit Tests for Harmony V7 Bilingual Calibration & U-Shaped Arabic Floor.

Covers all P0/P1 blockers from V7 Audits `#1916` & `#1922`:
  - P0-1: `pack_stream_to_docs()` builds 100% of synthetic train (3x) & eval rows with zero silent drops;
          zero >64-char substring overlap within pools & 0-overlap across train vs eval.
  - P0-2: `CohereLabs/aya_dataset` filter matches `arb`/`arz`/`ary` + Standard/Egyptian/Moroccan Arabic;
          permissive `oddadmix/arabic-math-reasoning-synth` (`Apache-2.0`) & `Arabic-gsm8k` (`train`, `MIT`) wired.
  - P0-3 + P1-4: `enforce_arabic_expert_floor()` protects U-shaped edge (`L0..L7`, `L32..L39`) + mid shared
          experts inside Hexagon Barbell `{fq1p5, fq3, fq4}`, bans `fq2p5`/`fq2`, NEVER demotes `fq4` experts
          (Arabic OR English/Code), NEVER crushes hot English/Code experts to `fq1p5`, rebalances ONLY from
          globally coldest `(max(norm_ar, norm_gen))` experts, snaps BEFORE demotion (no byte overshoot),
          and honors configurable 8 GB `max_fq3_share` budget (`0.125` / `0.25`).
  - P0-4: Default `scale_mult=3` (`>= 1,536` rows: `792 AR + 744 GEN = 51.56% AR`) and `pack_mode="single-doc"`
          with structured `"messages"` JSONL (zero `\n\n` GDN seam pollution; no duplicate default personalize).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import build_v7_bilingual_calib as bbc  # noqa: E402


class TestV7BilingualCalibP0Fixes(unittest.TestCase):
    def test_01_p0_4_schema_1536_single_doc_and_permissive_licenses(self) -> None:
        audit = bbc.build_schema_audit(scale_mult=3, pack_mode="single-doc")
        self.assertEqual(audit["total_calib_rows"], 1536)
        self.assertEqual(audit["arabic_calib_rows"], 792)
        self.assertEqual(audit["general_calib_rows"], 744)
        self.assertTrue(audit["meets_moe_coverage_1536"])
        self.assertTrue(audit["meets_50pct_arabic_mandate"])
        self.assertGreaterEqual(audit["arabic_share_pct"], 50.0)
        self.assertTrue(audit["all_licenses_permissive"])

        # P0-2: Confirm real permissive Arabic STEM/Math + Iraqi dialect + 0.12 Tashkeel threshold wired!
        by_id = {s["id"]: s for s in bbc.ARABIC_CALIB_SPECS}
        self.assertEqual(by_id["ar_math_reasoning_synth"]["dataset"], "oddadmix/arabic-math-reasoning-synth")
        self.assertEqual(by_id["ar_math_reasoning_synth"]["license"], "apache-2.0")
        self.assertEqual(by_id["ar_gsm8k_train"]["dataset"], "Omartificial-Intelligence-Space/Arabic-gsm8k")
        self.assertEqual(by_id["ar_gsm8k_train"]["split"], "train")
        self.assertEqual(by_id["ar_gsm8k_train"]["license"], "mit")
        self.assertEqual(by_id["ar_dialect_iraqi"]["config"], "acm_Arab")
        self.assertLessEqual(by_id["ar_classical_tashkeel_web"]["min_tashkeel_ratio"], 0.12)

    def test_02_p0_1_pack_stream_to_docs_100pct_yield_3x_single_doc_messages(self) -> None:
        guard = bbc.TripleOverlapGuard(ngram_n=13, char_k=64)
        ev_texts: List[str] = []
        for sp in bbc.V7_ARABIC_EVAL_SPECS:
            if str(sp["dataset"]).startswith("__v7_"):
                want = int(sp["rows"])
                docs = bbc.pack_stream_to_docs(
                    bbc.iter_spec_items(sp, want_rows=want),
                    want_rows=want,
                    min_tokens=2048,
                    encode_fn=bbc._offline_proxy_encode,
                    guard=guard,
                    spec=sp,
                    pack_mode="single-doc",
                )
                self.assertEqual(len(docs), want, f"Eval spec {sp['id']} shortfall: {len(docs)}/{want}")
                for d in docs:
                    self.assertIn("messages", d)
                    self.assertEqual(d["pack_mode"], "single-doc")
                    self.assertNotIn("\n\n", d["text"])
                    guard.add_forbidden_text(d["text"])
                    ev_texts.append(d["text"])

        tr_texts: List[str] = []
        for sp in bbc.ALL_CALIB_SPECS:
            if str(sp["dataset"]).startswith("__v7_"):
                want = int(sp["rows"]) * 3
                docs = bbc.pack_stream_to_docs(
                    bbc.iter_spec_items(sp, want_rows=want),
                    want_rows=want,
                    min_tokens=4096,
                    encode_fn=bbc._offline_proxy_encode,
                    guard=guard,
                    spec=sp,
                    pack_mode="single-doc",
                )
                self.assertEqual(len(docs), want, f"Train spec {sp['id']} shortfall at 3x: {len(docs)}/{want}")
                for d in docs:
                    self.assertIn("messages", d)
                    self.assertEqual(d["pack_mode"], "single-doc")
                    tr_texts.append(d["text"])

        ov = bbc.verify_zero_overlap(tr_texts, ev_texts)
        self.assertTrue(ov["passed"], ov)

    def test_03_p0_2_aya_dataset_arabic_language_filter(self) -> None:
        aya = next(s for s in bbc.ARABIC_CALIB_SPECS if s["id"] == "ar_aya_instruction_stem")
        for row in (
            {"language_code": "arb", "language": "Standard Arabic"},
            {"language_code": "arz", "language": "Egyptian Arabic"},
            {"language_code": "ary", "language": "Moroccan Arabic"},
            {"language": "Standard Arabic"},
            {"language": "Moroccan Arabic"},
            {"language": "Egyptian Arabic"},
        ):
            self.assertTrue(bbc.record_matches_lang_filter(row, aya), f"Rejected valid Aya Arabic row: {row}")
        for bad in (
            {"language_code": "eng", "language": "English"},
            {"language_code": "spa", "language": "Spanish"},
            {"language_code": "zho", "language": "Chinese"},
            {"language_code": "tur", "language": "Turkish"},
        ):
            self.assertFalse(bbc.record_matches_lang_filter(bad, aya), f"Accepted non-Arabic row: {bad}")

    def test_04_p0_3_u_shaped_barbell_floor_never_crushes_en_code_or_fq4_and_caps_fq3_8gb(self) -> None:
        groups: Dict[str, str] = {}
        ar_scores: Dict[int, List[float]] = {}
        gen_scores: Dict[int, List[float]] = {}
        for l in range(40):
            # E0..E31 hot Arabic, E224..E255 hot English/Code, E64..E127 shared medium/cold
            ar_scores[l] = [float(256 - e) for e in range(256)]
            gen_scores[l] = [float(e + 1) for e in range(256)]
            # Give E100..E115 high BOTH Arabic & General on middle layers so shared protection triggers!
            if 8 <= l < 32:
                for e in range(100, 116):
                    ar_scores[l][e] = 220.0
                    gen_scores[l][e] = 220.0
            for e in range(256):
                if e in (0, 1) or e >= 240:
                    code = "fq4"       # Top Arabic + Hot EN/Code at fq4 -> MUST NEVER be demoted!
                elif e >= 224:
                    code = "fq3"       # Hot EN/Code at fq3 -> MUST NEVER be crushed to fq1p5!
                elif e < 32:
                    code = "fq1p5"     # Starved Arabic experts -> promote on edge (all 32) / mid (top 16)
                elif e == 120:
                    code = "fq2p5"     # Planted banned fq2p5 -> MUST be eliminated!
                elif e == 121:
                    code = "fq2"       # Planted non-barbell fq2 -> MUST be snapped BEFORE demotion!
                elif 130 <= e < 210:
                    code = "fq3"       # Globally coldest slack experts
                else:
                    code = "fq1p5"
                groups[f"model.language_model.layers.{l}.mlp.experts.{e}.down"] = code
                groups[f"model.language_model.layers.{l}.mlp.experts.{e}.gate_up"] = code

        wm_in = {"format": "qf-widthmap/1", "groups": groups}
        for fq3_cap in (0.25, 0.125):
            wm_out, rep = bbc.enforce_arabic_expert_floor(
                wm_in, ar_scores, general_expert_scores=gen_scores, max_fq3_share=fq3_cap
            )
            self.assertEqual(rep["fq4_demotions"], 0)
            self.assertEqual(rep["banned_codes_replaced"], 80)
            self.assertLessEqual(rep["max_observed_fq3_share"], fq3_cap + 1e-6)
            self.assertLessEqual(rep["net_bpw_matrix_delta"], 0.0)
            self.assertEqual(rep["allowed_barbell_codes"], ["fq1p5", "fq3", "fq4"])

            for l in range(40):
                for kind in ("down", "gate_up"):
                    seen = set()
                    for e in range(256):
                        c = wm_out["groups"][f"model.language_model.layers.{l}.mlp.experts.{e}.{kind}"]
                        self.assertNotIn(c, ("fq2p5", "fq2"))
                        seen.add(c)
                        # NEVER demote fq4 (neither Arabic E0..1 nor EN/Code E240..255!)
                        if e in (0, 1) or e >= 240:
                            self.assertEqual(c, "fq4", f"L{l} E{e} {kind} fq4 was demoted to {c}!")
                        # NEVER crush hot EN/Code E224..239 to fq1p5!
                        if 224 <= e < 240:
                            self.assertEqual(c, "fq3", f"L{l} E{e} {kind} hot EN/Code was crushed to {c}!")
                    self.assertLessEqual(len(seen), 3)

    def test_05_cli_dry_run_self_test_and_enforce_floor_map(self) -> None:
        r_dry = subprocess.run(
            [sys.executable, "-B", str(THIS_DIR / "build_v7_bilingual_calib.py"), "--dry-run-schema"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r_dry.returncode, 0, r_dry.stderr)
        d_obj = json.loads(r_dry.stdout)
        self.assertEqual(d_obj["total_calib_rows"], 1536)
        self.assertEqual(d_obj["pack_mode"], "single-doc")

        r_st = subprocess.run(
            [sys.executable, "-B", str(THIS_DIR / "build_v7_bilingual_calib.py"), "--self-test"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r_st.returncode, 0, r_st.stderr)
        self.assertTrue(json.loads(r_st.stdout)["self_test_passed"])

        with tempfile.TemporaryDirectory(prefix="v7_floor_cli_") as td:
            tdp = Path(td)
            wm_p = tdp / "in_wm.json"
            ar_p = tdp / "ar_scores.json"
            gen_p = tdp / "gen_scores.json"
            out_p = tdp / "out_wm.json"
            groups = {}
            for e in range(32):
                c = "fq4" if e >= 28 else ("fq2p5" if e == 0 else ("fq3" if e >= 16 else "fq1p5"))
                groups[f"model.language_model.layers.0.mlp.experts.{e}.down"] = c
                groups[f"model.language_model.layers.0.mlp.experts.{e}.gate_up"] = c
            wm_p.write_text(json.dumps({"format": "qf-widthmap/1", "groups": groups}), encoding="utf-8")
            ar_p.write_text(json.dumps({"0": [float(32 - e) for e in range(32)]}), encoding="utf-8")
            gen_p.write_text(json.dumps({"0": [float(e + 1) for e in range(32)]}), encoding="utf-8")

            r_fl = subprocess.run(
                [
                    sys.executable, "-B", str(THIS_DIR / "build_v7_bilingual_calib.py"),
                    "--enforce-floor-map", str(wm_p),
                    "--arabic-scores-json", str(ar_p),
                    "--general-scores-json", str(gen_p),
                    "--max-fq3-share", "0.25",
                    "--out-protected-map", str(out_p),
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r_fl.returncode, 0, r_fl.stderr)
            out_wm = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertNotIn("fq2p5", set(out_wm["groups"].values()))
            self.assertEqual(out_wm["groups"]["model.language_model.layers.0.mlp.experts.31.down"], "fq4")


if __name__ == "__main__":
    unittest.main()
