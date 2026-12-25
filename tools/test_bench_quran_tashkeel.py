#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_bench_quran_tashkeel.py — Unit, Invariant & Hygiene Tests for Quranic Uthmani OCR & Vocab Guard.

Covers:
  1. `tools/bench_quran_tashkeel.py`:
     - Arabic grapheme decomposition & stacked-diacritic canonical order invariance (`Shadda+Fatha` == `Fatha+Shadda`)
     - Exact Base-CER, Full-CER, aligned DER, Harakat Precision/Recall/F1, invented/dropped per 100 letters
     - Exact Uthmani feature recall: Dagger Alef (`U+0670`), Alef Wasla (`U+0671`), Shadda (`U+0651`),
       Small High Waw/Yeh (`U+06E5/U+06E6`), and Waqf Pause Marks (`U+06D6..U+06DC`)
     - `MushafStripTiler`: dark smartphone background crop, skew estimation & correction, illumination
       normalization, 15-line whitespace-valley slicing, strict 32px alignment, `>= 32px` diacritic
       height guarantee, and `stitch_strip_transcriptions` zero-duplication / zero-drop stitching
     - Deterministic Quranic comprehension rubric scorer (Gharib al-Quran, I'rab, Tajweed, Pixel Grounding)
  2. `hw_quant/v7/uthmani_vocab_guard.py`:
     - Unicode 14.0 Arabic Extended-B (`U+0870..U+089F`) coverage in `is_arabic_extended_char` and
       `build_stratified_frspec_vocab.is_arabic_char`
     - Direct + multi-byte UTF-8 continuation token collection & FR-Spec P1/Static audit
     - Fail-closed normalizer Uthmani preservation guard (NFC passes; diacritic-stripping fails!)
     - Zero-overlap Quranic Uthmani calibration/eval pack verification
  3. Repo hygiene (`CRLF=0`, Apache-2.0 SPDX, `py_compile`, zero leaked local paths/IPs).
"""

from __future__ import annotations

import json
import math
import py_compile
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
V7_DIR = REPO_ROOT / "hw_quant" / "v7"
for _p in (str(TOOLS_DIR), str(V7_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_quran_tashkeel as bqt  # noqa: E402
import build_stratified_frspec_vocab as frv  # noqa: E402
import uthmani_vocab_guard as uvg  # noqa: E402


def _make_synthetic_dense_mushaf(n_lines: int = 15, w: int = 1080, h: int = 1620, tilt_deg: float = 0.0, dark_border: bool = False) -> Image.Image:
    """Create a deterministic synthetic multi-line Mushaf-geometry page image for unit testing."""
    page = Image.new("RGB", (w, h), (250, 245, 232))
    draw = ImageDraw.Draw(page)
    # Decorative Mushaf double border
    draw.rectangle([38, 38, w - 38, h - 38], outline=(26, 77, 54), width=4)
    draw.rectangle([50, 50, w - 50, h - 50], outline=(182, 145, 65), width=2)

    # Render n_lines distinct horizontal ink bands with realistic inter-line valleys + small diacritic marks
    y_top = 180
    y_bot = h - 140
    pitch = (y_bot - y_top) / float(n_lines)
    for li in range(n_lines):
        yc = int(round(y_top + (li + 0.5) * pitch))
        # Base line strokes (segmented words)
        for seg in range(7):
            x0 = 110 + seg * 124
            x1 = x0 + 96
            draw.rectangle([x0, yc - 6, x1, yc + 8], fill=(18, 18, 18))
            # Simulated stacked diacritics above & kasra below
            draw.rectangle([x0 + 18, yc - 18, x0 + 36, yc - 13], fill=(22, 22, 22))
            draw.rectangle([x0 + 52, yc + 13, x0 + 68, yc + 17], fill=(22, 22, 22))

    if abs(tilt_deg) > 1e-3:
        page = page.rotate(-tilt_deg, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(248, 242, 228))

    if dark_border:
        pad = 90
        canvas = Image.new("RGB", (w + 2 * pad, h + 2 * pad), (42, 48, 56))
        # Subtle desk-lamp gradient across page
        arr = np.asarray(page, dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = (1.06 - 0.24 * (xx / w) - 0.10 * (yy / h))[:, :, None]
        arr = np.clip(arr * grad, 0, 255).astype(np.uint8)
        canvas.paste(Image.fromarray(arr), (pad, pad))
        return canvas

    return page


class TestUthmaniMetrics(unittest.TestCase):
    def test_exact_match_and_stacked_order_invariance(self) -> None:
        # Shadda+Fatha vs Fatha+Shadda and Tatweel+Dagger-Alef vs direct Dagger-Alef must score 0.000 error!
        ref = "بِسْمِ ٱلل\u0651\u064eهِ ٱلر\u0651\u064eحْمَـٰنِ ٱلر\u0651\u064eحِيمِ ۚ"
        hyp = "بِسْمِ ٱلل\u064e\u0651هِ ٱلر\u064e\u0651حْمَٰنِ ٱلر\u064e\u0651حِيمِ ۚ"
        sc = bqt.score_uthmani_ocr(ref, hyp)
        self.assertEqual(sc["base_cer_strict"], 0.0)
        self.assertEqual(sc["base_cer_relaxed"], 0.0)
        self.assertEqual(sc["full_cer"], 0.0)
        self.assertEqual(sc["der"], 0.0)
        self.assertEqual(sc["harakat_f1"], 1.0)
        self.assertEqual(sc["uthmani_features"]["dagger_alef_0670"]["recall"], 1.0)
        self.assertEqual(sc["uthmani_features"]["alef_wasla_0671"]["recall"], 1.0)
        self.assertEqual(sc["uthmani_features"]["waqf_marks_06d6_06dc"]["recall"], 1.0)

    def test_dropped_dagger_alef_and_waqf_detected_precisely(self) -> None:
        ref = "مَـٰلِكِ يَوْمِ ٱلدِّينِ ۚ لَا تَأْخُذُهُۥ سِنَةٌ ۗ"
        # Simulate Waraqa-style failure: drops Dagger Alef, drops Waqf signs, turns Alef Wasla -> plain Alef
        hyp = "مَلِكِ يَوْمِ الدِّينِ لَا تَأْخُذُهُ سِنَةٌ"
        sc = bqt.score_uthmani_ocr(ref, hyp)
        self.assertEqual(sc["base_cer_relaxed"], 0.0)
        self.assertGreater(sc["base_cer_strict"], 0.0)  # Caught ٱ -> ا
        self.assertGreater(sc["der"], 0.0)              # Caught dropped Dagger Alef & Small Waw
        self.assertEqual(sc["uthmani_features"]["dagger_alef_0670"]["recall"], 0.0)
        self.assertEqual(sc["uthmani_features"]["alef_wasla_0671"]["recall"], 0.0)
        self.assertEqual(sc["uthmani_features"]["waqf_marks_06d6_06dc"]["recall"], 0.0)
        self.assertEqual(sc["uthmani_features"]["small_waw_yeh_06e5_06e6"]["recall"], 0.0)
        self.assertGreater(sc["dropped_diacritics_per_100"], 0.0)
        self.assertEqual(sc["invented_diacritics_per_100"], 0.0)

    def test_diacritic_invention_and_substitution_counted(self) -> None:
        ref = "ٱلْحَمْدُ لِلَّهِ"
        hyp = "ٱلْحَمْدِ لِلَّهُّ"  # Damma->Kasra + Kasra->Damma + invented Shadda
        sc = bqt.score_uthmani_ocr(ref, hyp)
        self.assertEqual(sc["base_cer_strict"], 0.0)
        self.assertGreater(sc["der"], 0.15)
        self.assertGreater(sc["invented_diacritics_per_100"], 0.0)

    def test_open_tanween_canonical_equivalence(self) -> None:
        # Arabic Extended-A sequential/open Tanween (U+08F0/08F1/08F2) emitted by Nuqta on Madinah Mushaf
        ref = "عَمَلًا ۚ سَمَـٰوَٰتٍ طِبَاقًا ۖ"
        hyp = "عَمَل\u08f0ا ۚ سَمَٰوَٰت\u08f2 طِبَاق\u08f0ا ۖ"
        sc = bqt.score_uthmani_ocr(ref, hyp)
        self.assertEqual(sc["base_cer_relaxed"], 0.0)
        self.assertEqual(sc["der"], 0.0)
        self.assertEqual(sc["harakat_f1"], 1.0)

    def test_comprehension_rubric_bilingual(self) -> None:
        ans = (
            "الكلمة الثالثة في السطر الثاني هي «ٱلْأَرْضَ» وعلامة آخرها الفتحة الظاهرة لأنها مفعول به منصوب. "
            "معنى «قَضْبًا»: علف رطب يُقضب للدواب، و«غُلْبًا»: بساتين غليظة الأشجار ملتفة، و«أَبًّا»: الكلأ والمرعى."
        )
        rubric = [
            {"id": "word_3_line_2", "any_of": ["الأرض", "ٱلْأَرْضَ"]},
            {"id": "irab_mansub", "any_of": ["مفعول به", "منصوب", "direct object", "accusative"]},
            {"id": "gharib_qadban", "any_of": ["علف", "رطب", "برسيم", "fodder", "herbs"]},
            {"id": "gharib_ghulban", "any_of": ["غليظة", "ملتفة", "عظيمة", "dense", "thick"]},
            {"id": "gharib_abban", "any_of": ["الكلأ", "المرعى", "pasture", "grass"]},
        ]
        res = bqt.score_quran_comprehension(ans, rubric)
        self.assertEqual(res["score_pct"], 100.0)
        self.assertTrue(all(it["matched"] for it in res["items"]))


class TestMushafStripTiler(unittest.TestCase):
    def test_dense_15line_triggers_tiling_and_preserves_32px_diacritics(self) -> None:
        img = _make_synthetic_dense_mushaf(n_lines=15, w=1080, h=1620)
        tiler = bqt.MushafStripTiler(lines_per_strip=5, overlap_lines=1, target_line_height_px=120, min_diacritic_px=32)
        res = tiler.preprocess(img)
        self.assertTrue(res.triggered_strip_tiling)
        self.assertGreaterEqual(len(res.detected_lines), 13)
        self.assertGreaterEqual(len(res.strips), 3)
        for st in res.strips:
            sw, sh = st.image.size
            self.assertEqual(sw % 32, 0, f"Strip width {sw} not 32px-aligned")
            self.assertEqual(sh % 32, 0, f"Strip height {sh} not 32px-aligned")
            self.assertGreaterEqual(st.est_diacritic_height_px, 32.0)

    def test_phone_photo_crop_deskew_and_illumination_norm(self) -> None:
        img = _make_synthetic_dense_mushaf(n_lines=6, w=960, h=1280, tilt_deg=2.5, dark_border=True)
        tiler = bqt.MushafStripTiler(lines_per_strip=5, overlap_lines=1, min_lines_to_tile=9)
        res = tiler.preprocess(img)
        self.assertTrue(res.was_photo_cropped)
        self.assertGreater(abs(res.skew_angle_deg), 1.0)
        self.assertLess(abs(res.skew_angle_deg - 2.5), 1.0)
        self.assertTrue(res.metadata["illum_normalized"])
        # Sparse 6-line photo does NOT need multi-strip slicing (avoids unnecessary boundary cuts)
        self.assertFalse(res.triggered_strip_tiling)

    def test_stitch_strip_transcriptions_deduplicates_overlap_and_prefers_richer_tashkeel(self) -> None:
        s1 = "\n".join([
            "تَبَـٰرَكَ ٱلَّذِى بِيَدِهِ ٱلْمُلْكُ",
            "ٱلَّذِى خَلَقَ ٱلْمَوْتَ وَٱلْحَيَوٰةَ",
            "الذي خلق سبع سموات طباقا",  # Undiacritized boundary line on strip 1
        ])
        s2 = "\n".join([
            "ٱلَّذِى خَلَقَ سَبْعَ سَمَـٰوَٰتٍ طِبَاقًا",  # Richly diacritized same overlap line on strip 2!
            "فَٱرْجِعِ ٱلْبَصَرَ هَلْ تَرَىٰ مِن فُطُورٍ",
        ])
        stitched = bqt.stitch_strip_transcriptions([s1, s2])
        lines = [ln for ln in stitched.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 4)
        self.assertIn("سَمَـٰوَٰتٍ", lines[2])  # Richer diacritized boundary version won!
        self.assertIn("فُطُورٍ", lines[3])

    def test_stitch_continuous_paragraph_word_overlap(self) -> None:
        # Regression test: anchored overlap preserves boundary word `مِّنْ` AND handles ayah-number drift!
        s1 = "بِإِذْنِهِۦۚ يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْۖ وَلَا يُحِيطُونَ بِشَيْءٍ"
        s2 = "بِإِذْنِهِۦۚ يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْۖ وَلَا يُحِيطُونَ بِشَىْءٍ مِّنْ عِلْمِهِۦٓ"
        stitched = bqt.stitch_strip_transcriptions([s1, s2])
        self.assertEqual(stitched.count("يَعْلَمُ"), 1)
        self.assertIn("مِّنْ", stitched)
        self.assertIn("عِلْمِهِۦٓ", stitched)

        # Variable-width overlap across ayah rosette digit drift + trailing page-number strip
        m1 = "ٱلرَّحْمَٰنِ مِن تَفَلُوتٍۖ فَٱرْجِعِ ٱلْبَصَرَ هَلْ تَرَىٰ مِن فُطُورٍ ٣ ثُمَّ ٱرْجِعِ ٱلْبَصَرَ كَزَّتَيْنِ"
        m2 = "ٱلرَّحْمَٰنِ مِن تَفَـٰوُتٍۖ فَٱرْجِعِ ٱلْبَصَرَ هَلْ تَرَىٰ مِن فُطُورٍ ٢٠ ثُمَّ ٱرْجِعِ ٱلْبَصَرَ كَرَّتَيْنِ يَنقَلِبْ"
        stitched2 = bqt.stitch_strip_transcriptions([m1, m2, "٥٦٢"])
        self.assertEqual(stitched2.count("فَٱرْجِعِ"), 1)
        self.assertIn("يَنقَلِبْ", stitched2)
        self.assertFalse(stitched2.endswith("٥٦٢"))


class TestUthmaniVocabGuard(unittest.TestCase):
    def test_unicode_14_arabic_ext_b_pinned_in_frspec_classifier(self) -> None:
        for cp in (0x0670, 0x0671, 0x06D6, 0x06DA, 0x06DD, 0x06E1, 0x06E2, 0x0870, 0x0898, 0x089F, 0xFD3E, 0xFD3F):
            ch = chr(cp)
            self.assertTrue(uvg.is_arabic_extended_char(ch), f"uvg missing U+{cp:04X}")
            self.assertTrue(frv.is_arabic_char(ch), f"frv missing U+{cp:04X}")

    def test_frspec_uthmani_pinning_audit_catches_unpinned_tokens(self) -> None:
        # Build synthetic vocab containing all 256 bytes + high-ID Uthmani tokens (>60K style)
        vocab: dict[str, int] = {}
        for b in range(256):
            vocab[uvg.encode_bytes_to_bpe_piece(bytes([b]))] = b
        # Place Dagger Alef (0670), Alef Wasla (0671), Shadda (0651), and Ext-B Al-Juz (0898) at high IDs
        high_cps = [0x0651, 0x0670, 0x0671, 0x0898, 0xFD3E, 0xFD3F]
        high_ids: list[int] = []
        for idx, cp in enumerate(high_cps, start=1000):
            vocab[uvg.encode_bytes_to_bpe_piece(chr(cp).encode("utf-8"))] = idx
            high_ids.append(idx)

        all_pinned = list(range(256)) + high_ids
        ok = uvg.audit_frspec_uthmani_pinning(vocab, all_pinned, all_pinned)
        self.assertTrue(ok["p1_pass"], ok)
        self.assertTrue(ok["static_pass"], ok)

        # Now drop Dagger Alef (ID 1001) -> guard MUST fail!
        broken_p1 = [t for t in all_pinned if t != 1001]
        bad = uvg.audit_frspec_uthmani_pinning(vocab, broken_p1, broken_p1)
        self.assertFalse(bad["p1_pass"])
        self.assertIn(1001, bad["missing_in_p1"])

    def test_normalizer_preservation_guard(self) -> None:
        ok = uvg.audit_normalizer_preserves_uthmani(uvg.preserve_uthmani_nfc)
        self.assertTrue(ok["passed"], ok)
        # Specifically prove U+0653 Maddah Above over Alef (`آ`) is NOT collapsed to U+0622 (`آ`)!
        madd_sample = "لَآ إِلَـٰهَ وَحَدَآئِقَ"
        canon = uvg.preserve_uthmani_nfc(madd_sample)
        self.assertEqual(canon.count("\u0653"), 2)
        self.assertEqual(canon.count("\u0622"), 0)
        # Verify combining order canonicalization still works (Shadda+Fatha == Fatha+Shadda)
        self.assertEqual(
            uvg.preserve_uthmani_nfc("ب\u064e\u0651"),
            uvg.preserve_uthmani_nfc("ب\u0651\u064e"),
        )
        # Stripping Dagger Alef / Harakat MUST fail!
        bad = uvg.audit_normalizer_preserves_uthmani(lambda s: s.replace("\u0670", ""))
        self.assertFalse(bad["passed"])

    def test_arabic_ext_utf8_cont_bytes_pinned_in_static(self) -> None:
        # Verify 2-byte UTF-8 continuation tokens for U+0870, U+0874, U+08FC are detected and pinned in V_static
        self.assertTrue(frv.is_arabic_ext_utf8_cont_bytes(bytes([0xA1, 0xB0])))   # U+0870
        self.assertTrue(frv.is_arabic_ext_utf8_cont_bytes(bytes([0xA1, 0xB4])))   # U+0874
        self.assertTrue(frv.is_arabic_ext_utf8_cont_bytes(bytes([0xA3, 0xBC])))   # U+08FC
        self.assertFalse(frv.is_arabic_ext_utf8_cont_bytes(bytes([0xA0, 0x80])))  # U+0800 (Samaritan, not Arabic!)
        self.assertFalse(frv.is_arabic_ext_utf8_cont_bytes(bytes([0xD9, 0x8E])))  # 2-byte Fatha, not continuation!

    def test_uthmani_calibration_pack_zero_overlap(self) -> None:
        pack = uvg.build_uthmani_calibration_pack()
        self.assertTrue(pack["zero_overlap_verified"])
        self.assertGreaterEqual(len(pack["train_rows"]), 3)
        self.assertGreaterEqual(len(pack["eval_rows"]), 2)
        self.assertIn("U+0670", pack["critical_uthmani_mark_counts"])
        self.assertIn("U+0671", pack["critical_uthmani_mark_counts"])
        self.assertIn("U+06DA", pack["critical_uthmani_mark_counts"])


class TestRepoHygiene(unittest.TestCase):
    def test_spdx_lf_pycompile_and_zero_leaks(self) -> None:
        files = [
            TOOLS_DIR / "bench_quran_tashkeel.py",
            TOOLS_DIR / "test_bench_quran_tashkeel.py",
            V7_DIR / "uthmani_vocab_guard.py",
            V7_DIR / "build_stratified_frspec_vocab.py",
        ]
        leak_re = re.compile(
            r"(?:" + "C:" + r"\\Users\\" + r"|" + r"192\.168\." + r"|" + r"100\.112\." + r"|" + "D:" + r"\\AI\\" + r")",
            re.I,
        )
        for p in files:
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF detected in {p}")
            txt = raw.decode("utf-8")
            self.assertIn("SPDX-License-Identifier: Apache-2.0", txt[:300], f"Missing SPDX in {p}")
            self.assertIsNone(leak_re.search(txt), f"Local path/IP leak detected in {p}")
            py_compile.compile(str(p), doraise=True)

    def test_audit_regressions_edge_cases(self) -> None:
        # 1. Leading combining marks MUST be canonicalized by CCC without NFC collapse
        self.assertEqual(uvg.preserve_uthmani_nfc("\u0651\u064e"), "\u064e\u0651")
        self.assertEqual(bqt.preserve_uthmani_canonical("\u0651\u064e"), "\u064e\u0651")
        self.assertIn("\u0653", uvg.preserve_uthmani_nfc("لَا\u0653"))
        # 2. Substituted base letter with invented diacritics MUST count fp_marks and DER > 0
        m_sub = bqt.score_uthmani_ocr("ب", "ت\u064b\u0651")
        self.assertEqual(m_sub["fp_marks"], 2)
        self.assertEqual(m_sub["der"], 1.0)
        self.assertEqual(m_sub["harakat_precision"], 0.0)
        # 3. smart_resize_32 MUST honor max_pixels on extreme aspect ratios
        rw, rh = bqt.smart_resize_32(50_000, 10, 786_432)
        self.assertLessEqual(rw * rh, 786_432)
        self.assertEqual(rw % 32, 0)
        self.assertEqual(rh % 32, 0)
        # 4. MushafStripTiler MUST handle tiny 1x1 images cleanly without IndexError
        res_tiny = bqt.MushafStripTiler().preprocess(Image.new("RGB", (1, 1), (255, 255, 255)))
        self.assertEqual(len(res_tiny.strips), 1)
        # 5. Digit-padded 1-word boundary MUST NOT falsely stitch & drop real Arabic words
        stitched = bqt.stitch_strip_transcriptions(["بِسْمِ ٱللَّهِ ١ ٢", "١ ٢ ٱللَّهِ ٱلرَّحْمَٰنِ"])
        self.assertEqual(stitched.count("ٱللَّهِ"), 2)
        # 6. CLI --tokenizer-json without --vocab-json MUST NOT crash
        with tempfile.TemporaryDirectory() as td:
            tok_p = Path(td) / "tokenizer.json"
            tok_p.write_text(
                json.dumps({"model": {"vocab": {"a": 0, "b": 1}}, "added_tokens": [{"id": 2, "content": "<|im_end|>"}]}),
                encoding="utf-8",
            )
            meta = frv.load_vocab_metadata(None, tokenizer_json_path=tok_p, vocab_size=3)
            self.assertEqual(meta["vocab_size"], 3)
            self.assertIn(2, meta["ctrl_ids"])
            self.assertEqual(uvg.main(["--tokenizer-json", str(tok_p), "--m-static", "3"]), 0)
            # 7. Non-dict "model" metadata JSON MUST raise ValueError (not AttributeError)
            bad_tok = Path(td) / "meta_tokenizer.json"
            bad_tok.write_text(json.dumps({"model": "gpt2"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                uvg._extract_vocab_map(None, bad_tok)
            with self.assertRaises(ValueError):
                frv.load_vocab_metadata(None, tokenizer_json_path=bad_tok)
        # 8. score_quran_comprehension MUST preserve Uthmani Maddah (U+0653) and Hamza above (U+0654) without NFC collapse
        c_madd = bqt.score_quran_comprehension("كلمة لَا\u0653 فيها مد لازم", [{"id": "madd_mark", "any_of": ["\u0653"]}])
        self.assertEqual(c_madd["score_pct"], 100.0)
        self.assertTrue(c_madd["items"][0]["matched"])
        c_hamza = bqt.score_quran_comprehension("ا\u0654", [{"id": "hamza_above", "any_of": ["\u0654"]}])
        self.assertEqual(c_hamza["score_pct"], 100.0)
        self.assertTrue(c_hamza["items"][0]["matched"])


if __name__ == "__main__":
    unittest.main()
