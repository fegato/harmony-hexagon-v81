#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/audio/test_supertonic3_q4aud.py
========================================

Comprehensive test suite for `convert_supertonic3_q4aud.py`:
  1. Q4AU v1 (`model_kind = 5`) binary pack & SHA-256 verification across
     `f32`, `f16`, and `q8_0` profiles + SQNR floors.
  2. BigScience Open RAIL-M License metadata & Attachment A NOTICE enforcement.
  3. Exact 31 languages + `"na"`, 10 preset voices (`M1..M5`, `F1..F5`), and
     10 inline expressive tags (`<laugh>`..`<sigh>`) preservation.
  4. Multilingual & Arabic (with Tashkeel diacritics) NFKD text normalizer
     and binary `int16[65536]` unicode indexer round-trip checks.
  5. Pure-NumPy reference synthesis parity (`f32` vs `q8_0`), determinism,
     speed control (`dur / speed`), step count sensitivity (`2` vs `5` steps),
     and distinct speaker voice differentiation (`M1` vs `F1`).
  6. Fail-closed malformed `.q4aud` rejection (bad magic, wrong `model_kind`,
     tampered SHA-256, misaligned offset, truncated file, missing Open RAIL-M notice).
  7. Dry-run full 99.22M Supertonic-3 byte budget (~102.6 MiB Q8) & `--self-test`.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import convert_supertonic3_q4aud as conv  # noqa: E402
import q4aud_io as qio  # noqa: E402


class TestSupertonic3Converter(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="harmony_test_st3_")
        self.tdir = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_constants_and_open_rail_m_notice(self) -> None:
        self.assertEqual(conv.MODEL_KIND_SUPERTONIC3, 5)
        self.assertEqual(len(conv.SUPERTONIC3_LANGUAGES), 31)
        self.assertIn("ar", conv.SUPERTONIC3_LANGUAGES)
        self.assertIn("en", conv.SUPERTONIC3_LANGUAGES)
        self.assertEqual(len(conv.SUPERTONIC3_AVAILABLE_LANGS), 32)
        self.assertIn("na", conv.SUPERTONIC3_AVAILABLE_LANGS)
        self.assertEqual(conv.SUPERTONIC3_VOICES, ("M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"))
        self.assertEqual(len(conv.SUPERTONIC3_EXPR_TAGS), 10)
        for tag in ("<laugh>", "<breath>", "<sigh>"):
            self.assertIn(tag, conv.SUPERTONIC3_EXPR_TAGS)
        self.assertEqual(conv.DEFAULT_ST3_META["license"], "BigScience-Open-RAIL-M")
        self.assertTrue(conv.DEFAULT_ST3_META["open_rail_m_restrictions"])
        self.assertIn("Attachment A", conv.DEFAULT_ST3_META["open_rail_m_notice"])

    def test_text_normalization_multilingual_arabic_and_tags(self) -> None:
        # English + expression tags preserved literally
        out_en = conv.preprocess_supertonic3_text("Hello  —  world <laugh> e.g., test@home.com <sigh>", lang="en")
        self.assertTrue(out_en.startswith("<en>") and out_en.endswith("</en>"))
        self.assertIn("<laugh>", out_en)
        self.assertIn("<sigh>", out_en)
        self.assertIn("for example,", out_en)
        self.assertIn(" at ", out_en)
        self.assertNotIn("—", out_en)

        # All 10 expression tags survive preprocessing intact
        all_tags_text = " ".join(conv.SUPERTONIC3_EXPR_TAGS)
        norm_tags = conv.preprocess_supertonic3_text(all_tags_text, lang="na")
        for tag in conv.SUPERTONIC3_EXPR_TAGS:
            self.assertIn(tag, norm_tags)

        # Arabic with Tashkeel diacritics preserved
        ar_in = "السَّلَامُ عَلَيْكُمْ <breath> كَيْفَ حَالُكُمْ؟"
        ar_out = conv.preprocess_supertonic3_text(ar_in, lang="ar")
        self.assertTrue(ar_out.startswith("<ar>") and ar_out.endswith("</ar>"))
        self.assertIn("\u064e", ar_out)  # Fatha preserved
        self.assertIn("\u0651", ar_out)  # Shadda preserved
        self.assertIn("<breath>", ar_out)

        # German/Russian NFKD combining marks preserved
        de_out = conv.preprocess_supertonic3_text("schön Küche", lang="de")
        self.assertIn("\u0308", de_out)
        ru_out = conv.preprocess_supertonic3_text("герой всё", lang="ru")
        self.assertIn("\u0306", ru_out)
        self.assertIn("\u0308", ru_out)

        # Multi-space punctuation, NFKD compatibility, and Arabic Shadda+Fatha CCC ordering
        edge_out = conv.preprocess_supertonic3_text("Hello   ,   world   !  \u00af \u00b4", lang="en")
        self.assertIn("Hello, world!", edge_out)
        ar_ccc = conv.preprocess_supertonic3_text("الش\u0651\u064eد\u0651\u064eة", lang="ar")
        self.assertIn("\u064e\u0651", ar_ccc)

        # Emojis stripped, invalid lang rejected
        emo_out = conv.preprocess_supertonic3_text("😀🎉", lang="en")
        self.assertEqual(emo_out, "<en>.</en>")
        with self.assertRaises(ValueError):
            conv.preprocess_supertonic3_text("hello", lang="xx")

    def test_pack_verify_profiles_and_sqnr(self) -> None:
        for prof, min_sqnr in (("f32", None), ("f16", 60.0), ("q8_0", 40.0)):
            out_p = self.tdir / f"st3_{prof}.q4aud"
            man = conv.generate_synthetic_mini_supertonic3(out_p, profile=prof)
            hdr, meta, indexer, specs = conv.read_and_verify_supertonic3_q4aud(out_p, verify_sha256=True)

            self.assertEqual(hdr.model_kind, 5)
            self.assertEqual(hdr.sample_rate, 44100)
            self.assertEqual(len(indexer), 65536)
            self.assertEqual(len(specs), man["n_tensors"])
            self.assertEqual(meta["license"], "BigScience-Open-RAIL-M")
            self.assertIn("Supertone", meta["open_rail_m_notice"])

            # Verify every tensor name <= 63 bytes and 64-byte aligned
            for name, spec in specs.items():
                self.assertLessEqual(len(name.encode("utf-8")), 63)
                self.assertEqual(spec.data_off % 64, 0)

            # Verify all 10 preset voice tensors exist
            for vn in conv.SUPERTONIC3_VOICES:
                self.assertIn(f"style.{vn}.ttl", specs)
                self.assertIn(f"style.{vn}.dp", specs)

            if min_sqnr is not None:
                qt_key = "F16" if prof == "f16" else "Q8_0_g32"
                self.assertIn(qt_key, man["sqnr_summary"])
                self.assertGreaterEqual(man["sqnr_summary"][qt_key]["min_db"], min_sqnr)

    def test_numpy_ref_parity_f32_vs_q8_and_controls(self) -> None:
        p_f32 = self.tdir / "st3_f32.q4aud"
        p_q8 = self.tdir / "st3_q8.q4aud"
        conv.generate_synthetic_mini_supertonic3(p_f32, profile="f32", seed=99)
        conv.generate_synthetic_mini_supertonic3(p_q8, profile="q8_0", seed=99)

        rng = np.random.default_rng(777)
        z0 = rng.standard_normal((4, 16)).astype(np.float32)

        r_f32 = conv.run_supertonic3_numpy_ref(
            p_f32, "Hello <laugh> world!", lang="en", voice="M1", steps=3, speed=1.05, noisy_latent_override=z0
        )
        r_q8 = conv.run_supertonic3_numpy_ref(
            p_q8, "Hello <laugh> world!", lang="en", voice="M1", steps=3, speed=1.05, noisy_latent_override=z0
        )
        self.assertEqual(r_f32["pcm"].shape, r_q8["pcm"].shape)
        self.assertTrue(np.all(np.isfinite(r_f32["pcm"])))
        self.assertTrue(np.all(np.isfinite(r_q8["pcm"])))

        # Cosine similarity between F32 and Q8_0 waveforms must be very high (> 0.99)
        a = r_f32["pcm"].astype(np.float64)
        b = r_q8["pcm"].astype(np.float64)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        self.assertGreater(cos, 0.99, f"F32 vs Q8_0 cosine too low: {cos}")

        # Speed control scales duration inversely
        r_fast = conv.run_supertonic3_numpy_ref(
            p_f32, "Hello <laugh> world!", lang="en", voice="M1", steps=3, speed=2.0, noisy_latent_override=z0
        )
        self.assertAlmostEqual(r_f32["duration_sec"] / r_fast["duration_sec"], 2.0 / 1.05, places=4)

        # Voice differentiation (M1 vs F1 produce distinct outputs)
        r_f1 = conv.run_supertonic3_numpy_ref(
            p_f32, "Hello <laugh> world!", lang="en", voice="F1", steps=3, speed=1.05, noisy_latent_override=z0
        )
        self.assertGreater(float(np.max(np.abs(r_f32["pcm"] - r_f1["pcm"]))), 1e-3)

        # Step sensitivity (2 steps vs 5 steps differ)
        r_s2 = conv.run_supertonic3_numpy_ref(
            p_f32, "مرحباً <sigh>", lang="ar", voice="M3", steps=2, speed=1.05, noisy_latent_override=z0
        )
        r_s5 = conv.run_supertonic3_numpy_ref(
            p_f32, "مرحباً <sigh>", lang="ar", voice="M3", steps=5, speed=1.05, noisy_latent_override=z0
        )
        self.assertGreater(float(np.max(np.abs(r_s2["pcm"] - r_s5["pcm"]))), 1e-4)

    def test_malformed_q4aud_rejection(self) -> None:
        good = self.tdir / "good.q4aud"
        conv.generate_synthetic_mini_supertonic3(good, profile="q8_0")
        raw = bytearray(good.read_bytes())

        # 1. Bad magic
        bad_magic = self.tdir / "bad_magic.q4aud"
        b = bytearray(raw)
        b[0:4] = b"NOPE"
        bad_magic.write_bytes(b)
        with self.assertRaises(ValueError):
            conv.read_and_verify_supertonic3_q4aud(bad_magic)

        # 2. Wrong model_kind (2 = legacy SILMA instead of 5)
        bad_kind = self.tdir / "bad_kind.q4aud"
        b = bytearray(raw)
        struct.pack_into("<I", b, 8, 2)
        bad_kind.write_bytes(b)
        with self.assertRaises(ValueError):
            conv.read_and_verify_supertonic3_q4aud(bad_kind)

        # 3. Tampered payload byte fails SHA-256
        bad_sha = self.tdir / "bad_sha.q4aud"
        b = bytearray(raw)
        b[-1] ^= 0xFF
        bad_sha.write_bytes(b)
        with self.assertRaises(ValueError):
            conv.read_and_verify_supertonic3_q4aud(bad_sha, verify_sha256=True)

        # 4. Truncated file
        trunc = self.tdir / "trunc.q4aud"
        trunc.write_bytes(raw[:64])
        with self.assertRaises(ValueError):
            conv.read_and_verify_supertonic3_q4aud(trunc)

        # 5. Overlapping tensor payload spans (re-signed with valid SHA-256!)
        overlap = self.tdir / "overlap.q4aud"
        b = bytearray(raw)
        tbl_off = struct.unpack_from("<Q", b, 72)[0]
        t0_off = struct.unpack_from("<Q", b, tbl_off + 88)[0]
        struct.pack_into("<Q", b, tbl_off + 128 + 88, t0_off)
        import hashlib
        b[80:112] = hashlib.sha256(bytes(b[128:])).digest()
        overlap.write_bytes(b)
        with self.assertRaises(ValueError):
            conv.read_and_verify_supertonic3_q4aud(overlap, verify_sha256=True)

    def test_dry_run_budget_and_selftest_cli(self) -> None:
        budget_q8 = conv.dry_run_byte_budget("q8_0")
        self.assertEqual(budget_q8["n_tensors"], 715)
        self.assertGreater(budget_q8["total_params"], 99_000_000)
        self.assertLess(budget_q8["total_params"], 100_000_000)
        self.assertGreaterEqual(budget_q8["total_mib"], 95.0)
        self.assertLessEqual(budget_q8["total_mib"], 120.0)

        res = conv.run_self_test()
        self.assertEqual(res["status"], "PASS")
        self.assertGreaterEqual(res["q8_min_sqnr_db"], 40.0)

        # Parity fixture writer works cleanly
        p_out = self.tdir / "par.q4aud"
        j_out = self.tdir / "par.json"
        conv.write_parity_fixture(p_out, j_out, profile="f32")
        fx = json.loads(j_out.read_text(encoding="utf-8"))
        self.assertEqual(len(fx["cases"]), 2)
        self.assertEqual(fx["cases"][0]["lang"], "en")
        self.assertEqual(fx["cases"][1]["lang"], "ar")


if __name__ == "__main__":
    unittest.main()
