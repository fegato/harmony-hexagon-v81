#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""tests/test_arabic_lora_pipeline.py — Built-in Verification Gates for the
Commercial-Safe Real Arabic Typography Dataset & LoRA Pipeline (#1468).

Verifies:
  1. `raqm=True` passes raw logical UTF-8 Arabic (`"طريق الملك فهد"`) with
     `direction="rtl", language="ar"` (ZERO Presentation Forms / ZERO double-reversal!),
     while `raqm=False` warns and falls back cleanly to manual Presentation Forms-B + BiDi.
  2. Zero-tofu glyph coverage gate passes on Latin (`A-Z/a-z/0-9`), Arabic, and Eastern
     digits `٠١٢٣٤٥٦٧٨٩`, AND actively rejects missing/`.notdef` tofu glyphs (`MissingGlyphError`).
  3. Commercial-safe license allowlist strictly REJECTS `cc-by-nc-nd-4.0`
     (`freococo/ocr_arabic_books`), `cc-by-nc-4.0`, `gpl-3.0`, and `unknown`, while
     ACCEPTING `bsd-3-clause`, `mit`, `apache-2.0`, `cc-by-4.0`, and `ofl-1.1`.
  4. Real PNG pixel verification confirms non-empty rendered glyphs on BOTH Arabic and
     English subtitle lines (using separate Latin bold font), real `--bg-dir` background
     compositing, aspect-preserved EvArEST/book framing (0 stretching!), and `20-30%`
     `--anchor-dir` non-Arabic anchor mixing in `train_ming02_arabic_lora.py`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

ARABIC_LORA_DIR = Path(__file__).resolve().parent.parent
if str(ARABIC_LORA_DIR) not in sys.path:
    sys.path.insert(0, str(ARABIC_LORA_DIR))

import build_arabic_real_dataset as real_ds  # noqa: E402
import gen_arabic_typo_dataset as gen_ds  # noqa: E402
import train_ming02_arabic_lora as tr_lora  # noqa: E402


class TestArabicLoraPipelineGates(unittest.TestCase):
    """Strict verification gates for #1468 rendering fixes & commercial-safe real dataset pipeline."""

    def test_01_raqm_passes_logical_utf8_no_double_reversal(self) -> None:
        """Gate 1: raqm=True MUST pass raw logical UTF-8 (no Presentation Forms, no manual reversal)."""
        sample = "طريق الملك فهد"
        draw_txt, kwargs, backend = gen_ds.prepare_arabic_draw_spec(sample, use_raqm=True)
        self.assertEqual(draw_txt, sample)
        self.assertEqual(kwargs, {"direction": "rtl", "language": "ar"})
        self.assertEqual(backend, "raqm_harfbuzz_logical_utf8")
        # Strictly zero Unicode Presentation Forms-A/B when libraqm is active!
        self.assertFalse(any(gen_ds.is_arabic_presentation_form(ch) for ch in draw_txt))
        self.assertNotEqual(draw_txt, gen_ds.arabic_visual_order(sample))

        # raqm=False fallback MUST warn loudly and produce shaped visual order
        gen_ds._RAQM_FALLBACK_WARNED = False
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fb_txt, fb_kwargs, fb_backend = gen_ds.prepare_arabic_draw_spec(sample, use_raqm=False, warn_on_fallback=True)
        self.assertEqual(fb_kwargs, {})
        self.assertEqual(fb_backend, "manual_presentation_forms_fallback")
        self.assertEqual(fb_txt, gen_ds.arabic_visual_order(sample))
        self.assertTrue(any("libraqm" in str(w.message) for w in caught))

    def test_02_zero_tofu_glyph_gate_latin_arabic_and_eastern_digits(self) -> None:
        """Gate 2: Zero tofu/missing glyphs on Latin + Arabic + Eastern digits, and rejects .notdef."""
        ar_fonts = gen_ds.discover_arabic_fonts()
        latin_font_p = gen_ds.discover_latin_font()
        self.assertGreater(len(ar_fonts), 0, "Expected at least one installed Arabic-capable TTF font")
        self.assertIsNotNone(latin_font_p, "Expected at least one installed Latin bold TTF font")
        assert latin_font_p is not None

        # Check full Latin alphabet + Western digits on dedicated Latin font
        lf = ImageFont.truetype(str(latin_font_p), size=28)
        gen_ds.verify_font_glyphs_no_tofu(
            lf,
            "King Fahd Rd Arabic Coffee Riyadh Harmony 0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
            font_path=latin_font_p,
            label="latin_full",
        )

        # Check Arabic signage + Eastern Arabic-Indic digits ٠١٢٣٤٥٦٧٨٩ on Arabic font
        af = ImageFont.truetype(str(ar_fonts[0]), size=28)
        ar_probe, _, _ = gen_ds.prepare_arabic_draw_spec(
            "طريق الملك فهد قهوة عربية الرياض ٢٠٢٦ هارموني ٠١٢٣٤٥٦٧٨٩ 0123456789 لا",
            warn_on_fallback=False,
        )
        gen_ds.verify_font_glyphs_no_tofu(af, ar_probe, font_path=ar_fonts[0], label="arabic_and_digits")

        # Negative test: missing CJK/unmapped Private Use glyph MUST trigger MissingGlyphError (zero silent tofu!)
        with self.assertRaises(gen_ds.MissingGlyphError):
            gen_ds.verify_font_glyphs_no_tofu(lf, "King \uE876 Fahd", font_path=latin_font_p, label="missing_pua")

    def test_03_commercial_safe_license_allowlist_gate(self) -> None:
        """Gate 3: Reject cc-by-nc-nd-4.0 & non-commercial datasets; accept BSD-3-Clause/MIT/Apache-2.0/CC-BY-4.0/OFL-1.1."""
        for ok_lic in ("bsd-3-clause", "BSD-3-Clause", "mit", "MIT", "apache-2.0", "cc-by-4.0", "OFL-1.1", "license:mit"):
            norm = real_ds.validate_dataset_license(ok_lic, dataset_name="verified/commercial-ds")
            self.assertIn(norm, real_ds.COMMERCIAL_SAFE_LICENSES)

        for bad_lic, ds_name in (
            ("cc-by-nc-nd-4.0", "freococo/ocr_arabic_books"),
            ("license:cc-by-nc-nd-4.0", "some/books"),
            ("cc-by-nc-4.0", "some/nc-dataset"),
            ("cc-by-nd-4.0", "some/nd-dataset"),
            ("byom-research-nc", "some/byom"),
            ("gpl-3.0", "some/copyleft"),
            ("unknown", "some/unlicensed"),
            (None, "some/null-license"),
            ("mit", "freococo/ocr_arabic_books"),  # explicitly blocked dataset cannot bypass even if mistagged!
        ):
            with self.assertRaises(real_ds.LicensePolicyError, msg=f"Should reject {bad_lic!r} / {ds_name!r}"):
                real_ds.validate_dataset_license(bad_lic, dataset_name=ds_name)

        # CLI --dry-run succeeds cleanly with commercial allowlist report
        self.assertEqual(real_ds.main(["--dry-run"]), 0)

    def test_04_real_png_pixels_arabic_english_bg_dir_framing_and_anchors(self) -> None:
        """Gate 4: Non-empty pixels on Arabic & English lines, --bg-dir compositing, aspect framing, 20-30% anchors."""
        rng = np.random.default_rng(1468)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1. Create a realistic photorealistic background dir (`--bg-dir`)
            bg_dir = td_p / "real_bgs"
            bg_dir.mkdir()
            bg_arr = rng.integers(80, 180, size=(384, 512, 3), dtype=np.uint8)
            Image.fromarray(bg_arr, mode="RGB").save(bg_dir / "street_bg_01.png")

            # Render bilingual highway sign ("طريق الملك فهد" + "King Fahd Rd") onto real background
            ar_font = gen_ds.discover_arabic_font()
            lat_font = gen_ds.discover_latin_font()
            img, rmeta = gen_ds.render_arabic_typography_sample(
                arabic_text="طريق الملك فهد",
                english_text="King Fahd Rd",
                scene_type="highway_blue_sign",
                resolution=512,
                seed=1468,
                font_path=ar_font,
                latin_font_path=lat_font,
                bg_image_path=bg_dir / "street_bg_01.png",
            )
            self.assertEqual(img.size, (512, 512))
            self.assertGreater(rmeta["arabic_ink_pixels"], 200)
            self.assertGreater(rmeta["english_ink_pixels"], 100)
            self.assertEqual(rmeta["bg_source"], "street_bg_01.png")
            self.assertIsNotNone(rmeta["latin_font_used"])

            # Verify saved PNG pixels show clear high-contrast ink in BOTH upper (Arabic) & lower (English) panel halves
            png_path = td_p / "bilingual_sign.png"
            img.save(png_path)
            with Image.open(png_path) as loaded:
                arr = np.asarray(loaded, dtype=np.float32)
            # Upper panel strip (Arabic line) & lower panel strip (English line) must both have crisp bright ink
            upper_strip = arr[165:255, 90:420]
            lower_strip = arr[255:345, 90:420]
            self.assertGreater(float(upper_strip.max() - upper_strip.min()), 140.0)
            self.assertGreater(float(lower_strip.max() - lower_strip.min()), 140.0)

            # 2. Mock local EvArEST (wide street sign 400x120) + printed book page (300x450) + non-Arabic anchor dir
            ev_dir = td_p / "evarest_mock"
            ev_dir.mkdir()
            Image.fromarray(rng.integers(30, 220, size=(120, 400, 3), dtype=np.uint8)).save(ev_dir / "sign1.png")
            (ev_dir / "metadata.jsonl").write_text(
                json.dumps({"image_path": "sign1.png", "full_text": "شارع الملك عبدالعزيز ٣٥"}, ensure_ascii=False) + "\n"
                + json.dumps({"image_path": "sign1.png", "full_text": "ab"}, ensure_ascii=False) + "\n",  # filtered out!
                encoding="utf-8",
            )

            bk_dir = td_p / "books_mock"
            bk_dir.mkdir()
            Image.fromarray(rng.integers(180, 250, size=(450, 300, 3), dtype=np.uint8)).save(bk_dir / "page1.png")
            (bk_dir / "metadata.jsonl").write_text(
                json.dumps({"image_path": "page1.png", "text": "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ ٢٠٢٦\nسطر ثاني"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            anc_dir = td_p / "anchors"
            anc_dir.mkdir()
            for k, cap in enumerate((
                "Close-up photorealistic portrait of a person holding a coffee cup with five natural fingers.",
                "Photorealistic English street sign reading 'Main Street 2026' in daylight.",
            )):
                Image.fromarray(rng.integers(40, 210, size=(256, 256, 3), dtype=np.uint8)).save(anc_dir / f"anc_{k}.png")
                (anc_dir / f"anc_{k}.txt").write_text(cap, encoding="utf-8")

            # Build unified commercial-safe dataset with 25% anchor preservation ratio!
            out_unified = td_p / "unified_out"
            summ = real_ds.build_unified_arabic_dataset(
                out_dir=out_unified,
                resolution=512,
                seed=1468,
                num_composited=6,
                evarest_max=10,
                books_max=10,
                books_source="loay_scans",
                evarest_local=ev_dir,
                books_local=bk_dir,
                bg_dir=bg_dir,
                anchor_dir=anc_dir,
                anchor_ratio=0.25,
                pull_hf=False,
            )
            self.assertEqual(summ["counts_by_source"]["composited_signage"], 6)
            self.assertEqual(summ["counts_by_source"]["evarest"], 1)
            self.assertEqual(summ["counts_by_source"]["loay_scans"], 1)
            self.assertGreaterEqual(summ["effective_anchor_ratio"], 0.20)
            self.assertLessEqual(summ["effective_anchor_ratio"], 0.30)
            self.assertGreaterEqual(summ["tashkeel_samples"], 1)
            self.assertGreaterEqual(summ["eastern_digit_samples"], 2)
            for lic in summ["licenses_by_source"].values():
                self.assertIn(lic, real_ds.COMMERCIAL_SAFE_LICENSES)

            # Confirm aspect-preserved framing kept 0 stretching on wide 400x120 EvArEST crop!
            rows = [json.loads(ln) for ln in (out_unified / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            ev_rows = [r for r in rows if r["source"] == "evarest"]
            self.assertEqual(len(ev_rows), 1)
            self.assertLess(ev_rows[0]["aspect_error"], 0.01)

            # Confirm train_ming02_arabic_lora.py --anchor-dir --dry-run loads anchors cleanly!
            self.assertEqual(
                tr_lora.main(["--anchor-dir", str(anc_dir), "--anchor-ratio", "0.25", "--dry-run"]),
                0,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
