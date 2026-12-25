#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Unit tests for audit_image_tokcache_roofline.py (Rule 0 / Rule 1 / Rule 2)."""

from __future__ import annotations

import unittest
from pathlib import Path
import sys

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import audit_image_tokcache_roofline as ar  # noqa: E402


class TestImageTokCacheRoofline(unittest.TestCase):
    def test_ming_and_flux2_roofline_invariants(self) -> None:
        r512 = ar.model_tokcache_roofline(ar.MING_SPEC, 512)
        r1024 = ar.model_tokcache_roofline(ar.MING_SPEC, 1024)
        self.assertEqual(r512["n_img_tokens"], 1024)
        self.assertEqual(r1024["n_img_tokens"], 4096)
        self.assertEqual(r512["max_selective_steps"], 3)
        # 1024x1024 attention + GEMM scaling yields strictly larger speedup than 512x512 at 70% bg
        sp_512_70 = next(x for x in r512["sweep"] if x["bg_reuse_ratio"] == 0.7)["modeled_dit_speedup_x"]
        sp_1024_70 = next(x for x in r1024["sweep"] if x["bg_reuse_ratio"] == 0.7)["modeled_dit_speedup_x"]
        self.assertGreater(sp_1024_70, sp_512_70)
        self.assertGreater(sp_1024_70, 1.15)

        # 4-step FLUX.2-klein-4B keeps TokCache strictly disabled (0 selective steps!)
        rf512 = ar.model_tokcache_roofline(ar.FLUX2_SPEC, 512)
        self.assertEqual(rf512["max_selective_steps"], 0)
        for row in rf512["sweep"]:
            self.assertEqual(row["selective_steps"], 0)
            self.assertEqual(row["modeled_dit_speedup_x"], 1.0)

    def test_synthetic_arabic_glyph_zero_drift_and_dense_fail_closed(self) -> None:
        res = ar.run_synthetic_arabic_glyph_audit()
        card = res["eid_card_arabic_glyphs"]
        doc = res["dense_fullpage_arabic_doc"]

        # Eid card: 0 missed glyph/diacritic patches, exact 0.0 max_abs_diff, >70% bg cacheable
        self.assertEqual(card["missed_glyph_patches"], 0)
        self.assertEqual(card["glyph_max_abs_diff"], 0.0)
        self.assertFalse(card["fail_closed"])
        self.assertGreater(card["cacheable_bg_ratio"], 0.70)

        # Dense 30-line full-page Arabic doc: MUST fail-closed (edge_ratio > 0.65)!
        self.assertTrue(doc["fail_closed"])
        self.assertEqual(doc["cacheable_bg_ratio"], 0.0)
        self.assertEqual(doc["glyph_max_abs_diff"], 0.0)
        self.assertGreater(doc["edge_ratio"], 0.65)


if __name__ == "__main__":
    unittest.main()
