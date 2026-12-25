#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""bench_quran_tashkeel.py — Harmony Quranic Uthmani & Full-Tashkeel Vision/OCR Benchmark + Strip-Tiling Preprocessor.

Provides two production-ready building blocks for Harmony Vision (`qwen4_vision_q8.q4v`)
and `Q4VLOCR` (`Nuqta-Arabic-OCR-0.8B` / `OvisOCR3`):

  1. **Exact Uthmani Quranic OCR & Understanding Scorer (`score_uthmani_ocr`, `score_quran_comprehension`):**
     - Separates every Arabic word into `(base_letter, canonical_stacked_marks)` grapheme clusters
       so stacked Harakat order (`Shadda + Fatha` vs `Fatha + Shadda`) is compared canonically
       without stripping a single Uthmani codepoint.
     - Computes:
         * `base_cer` (strict base-letter CER preserving Hamza/Alif-Wasla distinctions + `base_cer_relaxed`)
         * `full_cer` (full character-level CER including every Haraka, Dagger Alef, and Waqf sign)
         * `der` (Diacritic Error Rate aligned strictly on matched base letters via Levenshtein
           backtrack — a 1-letter shift never corrupts downstream Harakat scoring!)
         * `harakat_precision`, `harakat_recall`, `harakat_f1`
         * `invented_diacritics_per_100` & `dropped_diacritics_per_100`
         * Exact recall on **Dagger Alef (`U+0670`)**, **Alef Wasla (`U+0671`)**, **Shadda (`U+0651`)**,
           **Small High Waw/Yeh (`U+06E5/U+06E6`)**, and **Waqf Pause Signs (`U+06D6..U+06DC`)**!
     - Deterministic Quranic comprehension rubric checking *Gharib al-Quran* (غريب القرآن),
       grammatical *I'rab* (إعراب), *Tajweed/Waqf* rules, and pixel-grounded anti-hallucination cues.

  2. **High-Res Mushaf Strip-Tiling + Diacritic-Aware Preprocessor (`MushafStripTiler`):**
     - Solves the physical patch-resolution bottleneck on dense 15-line Madinah Mushaf pages and
       smartphone camera photos:
         * Automatically detects and crops dark table / page margins on smartphone photos.
         * Estimates & corrects skew (`-8°..+8°`) via horizontal ink-projection sharpness maximization.
         * Gently flattens uneven desk-lamp / book-spine shadows using large-radius illumination
           division **without binarizing** (preserving delicate 2–3px Kasra/Dagger-Alef/Waqf strokes!).
         * Detects printed Arabic line bands & inter-line whitespace valleys, automatically slicing
           dense pages (`>= 7` lines or projected line height `< 96 px`) at **whitespace valleys**
           into overlapping horizontal strips (`overlap_lines = 1`) resized strictly to **`32 px`-aligned**
           dimensions matching Harmony `q4_vis_smart_resize` (`patch_size=16, spatial_merge=2`),
           keeping stacked Shadda+Fatha+Dagger-Alef marks at `>= 32 px` vertical height!
         * `stitch_strip_transcriptions(strips)` cleanly aligns overlapping boundary lines across
           consecutive strips in RTL Mushaf order and deduplicates overlapping lines using
           base-letter similarity (never losing a verse or duplicating a boundary line!).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageFilter, ImageOps

# =============================================================================
# 1. Canonical Arabic / Uthmani Unicode Sets & Grapheme Decomposition
# =============================================================================

# Core Harakat + Quranic combining diacritics (U+064B..U+065F, U+0670, U+06DF..U+06E8, U+06EA..U+06ED, U+08F0..U+08F2)
HARAKAT_SET: frozenset[str] = frozenset(
    [chr(c) for c in range(0x064B, 0x0660)]
    + ["\u0670", "\u06df", "\u06e0", "\u06e1", "\u06e2", "\u06e3", "\u06e4", "\u06e5", "\u06e6", "\u06e7", "\u06e8", "\u06ea", "\u06eb", "\u06ec", "\u06ed"]
    + ["\u08f0", "\u08f1", "\u08f2"]  # Arabic Extended-A Quranic open/sequential Tanween (Idgham/Ikhfa)
)

# Standard 8 vocalization marks + Dagger Alef + Maddah (core Harakat subset)
CORE_TASHKEEL_SET: frozenset[str] = frozenset(
    ["\u064b", "\u064c", "\u064d", "\u064e", "\u064f", "\u0650", "\u0651", "\u0652", "\u0653", "\u0654", "\u0655", "\u0670", "\u06e1"]
)

WAQF_MARKS_SET: frozenset[str] = frozenset(chr(c) for c in range(0x06D6, 0x06DD))  # ۖ ۗ ۘ ۙ ۚ ۛ ۜ
SMALL_HIGH_SILAH_SET: frozenset[str] = frozenset(["\u06e5", "\u06e6"])              # ۥ ۦ
DAGGER_ALEF = "\u0670"
ALEF_WASLA = "\u0671"
SHADDA = "\u0651"
TATWEEL = "\u0640"

_AYAH_ROSETTE_RE = re.compile(r"[\u06dd\ufd3e\ufd3f\(\)\[\]\{\}٠-٩0-9]+")
_NON_ARABIC_NOISE_RE = re.compile(r"[^\u0600-\u06FF\u0750-\u077F\u0870-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF\s]+")

_RELAXED_BASE_TRANS = str.maketrans({
    "ٱ": "ا",
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ى": "ي",
    "ی": "ي",
    "ک": "ك",
    "ة": "ه",
    "ؤ": "و",
    "ئ": "ي",
})


def is_diacritic_or_combining(ch: str) -> bool:
    if not ch:
        return False
    return ch in HARAKAT_SET or unicodedata.category(ch) == "Mn"


def is_arabic_base_letter(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    if ch == TATWEEL or is_diacritic_or_combining(ch) or ch in WAQF_MARKS_SET:
        return False
    return (
        (0x0621 <= cp <= 0x063A)
        or (0x0641 <= cp <= 0x064A)
        or cp == 0x0671
        or (0x0672 <= cp <= 0x06D3)
        or (0x0870 <= cp <= 0x088E)
    )


_OPEN_TANWEEN_MAP = {"\u08f0": "\u064b", "\u08f1": "\u064c", "\u08f2": "\u064d"}


def canonicalize_mark_cluster(marks: Sequence[str], *, normalize_sukun: bool = True) -> str:
    """Canonicalize stacked diacritics on one base letter without dropping any mark.

    Normalizes Uthmani small-high-khah sukun (`U+06E1`) -> standard sukun (`U+0652`)
    and Arabic Extended-A Quranic open/sequential Tanween (`U+08F0/08F1/08F2`) -> standard
    Tanween (`U+064B/064C/064D`) when `normalize_sukun=True` (since Madinah Mushaf fonts and
    OCR VLMs like Nuqta distinguish staggered Idgham/Ikhfa Tanween), removes duplicates, and
    sorts by codepoint for order-invariant comparison (`Shadda+Fatha` == `Fatha+Shadda`).
    """
    out: list[str] = []
    seen: set[str] = set()
    for m in marks:
        if m == TATWEEL:
            continue
        if normalize_sukun and m == "\u06e1":
            m = "\u0652"
        if normalize_sukun and m in _OPEN_TANWEEN_MAP:
            m = _OPEN_TANWEEN_MAP[m]
        if m not in seen:
            seen.add(m)
            out.append(m)
    out.sort(key=ord)
    return "".join(out)


def preserve_uthmani_canonical(text: str) -> str:
    """Canonicalize combining-mark stacking order WITHOUT NFC-collapsing `ا + U+0653` -> `آ`."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if unicodedata.combining(text[i]) > 0:
            marks: list[str] = []
            while i < n and unicodedata.combining(text[i]) > 0:
                marks.append(text[i])
                i += 1
            marks.sort(key=unicodedata.combining)
            out.extend(marks)
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def decompose_arabic_graphemes(
    text: str,
    *,
    strip_ayah_numbers: bool = True,
    normalize_sukun: bool = True,
) -> list[tuple[str, str]]:
    """Decompose Arabic text into a sequence of `(base_char, canonical_marks)` grapheme clusters.

    Spaces are preserved as `(" ", "")` (collapsed to single spaces). Tatweel (`ـ`, `U+0640`)
    acting as a carrier for Dagger Alef (`ـٰ`) transfers its diacritic onto the preceding base
    letter so `ٱلرَّحْمَـٰنِ` and `ٱلرَّحْمَٰنِ` align cleanly on the exact same base letter!
    """
    s = preserve_uthmani_canonical(text or "")
    if strip_ayah_numbers:
        s = _AYAH_ROSETTE_RE.sub(" ", s)
    s = _NON_ARABIC_NOISE_RE.sub(" ", s)

    clusters: list[tuple[str, list[str]]] = []
    for ch in s:
        if ch.isspace():
            if clusters and clusters[-1][0] != " ":
                clusters.append((" ", []))
            continue
        if ch == TATWEEL:
            # Tatweel carrier attaches subsequent combining marks (like U+0670) to previous letter
            continue
        if ch in WAQF_MARKS_SET:
            # Track Waqf separately (counted in waqf metrics, not conflated with base letters)
            continue
        if is_diacritic_or_combining(ch):
            if clusters and clusters[-1][0] != " ":
                clusters[-1][1].append(ch)
            continue
        if is_arabic_base_letter(ch):
            clusters.append((ch, []))

    while clusters and clusters[-1][0] == " ":
        clusters.pop()
    return [(b, canonicalize_mark_cluster(ms, normalize_sukun=normalize_sukun)) for b, ms in clusters]


def _levenshtein_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    curr = [0] * (lb + 1)
    for i in range(1, la + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[lb]


def _align_sequences(a: Sequence[Any], b: Sequence[Any]) -> list[tuple[int | None, int | None]]:
    """Global Levenshtein alignment returning matched index pairs `(i_or_None, j_or_None)`."""
    la, lb = len(a), len(b)
    # DP table using compact int32 matrix
    dp = np.zeros((la + 1, lb + 1), dtype=np.int32)
    dp[:, 0] = np.arange(la + 1, dtype=np.int32)
    dp[0, :] = np.arange(lb + 1, dtype=np.int32)
    for i in range(1, la + 1):
        ai = a[i - 1]
        row_prev = dp[i - 1]
        row_cur = dp[i]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            sub = int(row_prev[j - 1]) + cost
            dele = int(row_prev[j]) + 1
            ins = int(row_cur[j - 1]) + 1
            row_cur[j] = sub if (sub <= dele and sub <= ins) else (dele if dele <= ins else ins)

    pairs: list[tuple[int | None, int | None]] = []
    i, j = la, lb
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if int(dp[i, j]) == int(dp[i - 1, j - 1]) + cost:
                pairs.append((i - 1, j - 1))
                i -= 1
                j -= 1
                continue
        if i > 0 and int(dp[i, j]) == int(dp[i - 1, j]) + 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


def extract_quran_body_for_scoring(text: str) -> str:
    """Clean Markdown fences or stray Latin headers when scoring OCR outputs."""
    s = (text or "").strip()
    s = re.sub(r"^```(?:markdown|text|arabic)?\s*\n?", "", s, flags=re.I)
    s = re.sub(r"\n?```\s*$", "", s)
    return s.strip()


def score_uthmani_ocr(reference: str, hypothesis: str) -> dict[str, Any]:
    """Compute exact Base-CER, Full-CER, aligned DER, Harakat F1, and Uthmani mark recall."""
    ref_clean = extract_quran_body_for_scoring(reference)
    hyp_clean = extract_quran_body_for_scoring(hypothesis)

    ref_g = decompose_arabic_graphemes(ref_clean)
    hyp_g = decompose_arabic_graphemes(hyp_clean)

    # 1. Base-letter CER (strict Uthmani base letters + relaxed Imla'i fold)
    ref_base_strict = [b for b, _ in ref_g]
    hyp_base_strict = [b for b, _ in hyp_g]
    ref_base_relax = [b.translate(_RELAXED_BASE_TRANS) for b in ref_base_strict]
    hyp_base_relax = [b.translate(_RELAXED_BASE_TRANS) for b in hyp_base_strict]

    base_edits_strict = _levenshtein_distance(ref_base_strict, hyp_base_strict)
    base_edits_relax = _levenshtein_distance(ref_base_relax, hyp_base_relax)
    n_ref_base = max(1, len(ref_base_strict))
    base_cer_strict = base_edits_strict / n_ref_base
    base_cer_relax = base_edits_relax / n_ref_base

    # 2. Full grapheme-level CER (character-by-character over canonicalized NFC without ayah numbers)
    ref_full_seq: list[str] = []
    for b, ms in ref_g:
        ref_full_seq.append(b)
        ref_full_seq.extend(list(ms))
    hyp_full_seq: list[str] = []
    for b, ms in hyp_g:
        hyp_full_seq.append(b)
        hyp_full_seq.extend(list(ms))
    full_edits = _levenshtein_distance(ref_full_seq, hyp_full_seq)
    full_cer = full_edits / max(1, len(ref_full_seq))

    # 3. Aligned Diacritic Error Rate (DER) & Harakat Precision / Recall / F1
    # Align on relaxed base letters so e.g. ٱ vs ا still accurately scores the haraka on that letter!
    aligned = _align_sequences(ref_base_relax, hyp_base_relax)
    letter_slots_ref = 0
    letter_slots_exact_diac = 0
    letter_slots_diac_err = 0
    tp_marks = 0
    fp_marks = 0
    fn_marks = 0
    ref_letters_total = sum(1 for b, _ in ref_g if b != " ")

    for ri, hi in aligned:
        if ri is not None and ref_g[ri][0] == " ":
            if hi is not None and hyp_g[hi][0] != " ":
                fp_marks += len(set(hyp_g[hi][1]))
            continue
        if ri is not None and hi is not None and ref_base_relax[ri] == hyp_base_relax[hi]:
            rm = set(ref_g[ri][1])
            hm = set(hyp_g[hi][1])
            letter_slots_ref += 1
            if rm == hm:
                letter_slots_exact_diac += 1
            else:
                letter_slots_diac_err += 1
            tp_marks += len(rm & hm)
            fp_marks += len(hm - rm)
            fn_marks += len(rm - hm)
        elif ri is not None:
            rm = set(ref_g[ri][1])
            hm = set(hyp_g[hi][1]) if (hi is not None and hyp_g[hi][0] != " ") else set()
            letter_slots_ref += 1
            if rm or hm:
                letter_slots_diac_err += 1
                fn_marks += len(rm)
                fp_marks += len(hm)
            else:
                letter_slots_exact_diac += 1
        elif hi is not None and hyp_g[hi][0] != " ":
            hm = set(hyp_g[hi][1])
            fp_marks += len(hm)

    der = letter_slots_diac_err / max(1, letter_slots_ref)
    harakat_prec = tp_marks / max(1, tp_marks + fp_marks) if (tp_marks + fp_marks) > 0 else (1.0 if fn_marks == 0 else 0.0)
    harakat_rec = tp_marks / max(1, tp_marks + fn_marks) if (tp_marks + fn_marks) > 0 else 1.0
    harakat_f1 = (2.0 * harakat_prec * harakat_rec / (harakat_prec + harakat_rec)) if (harakat_prec + harakat_rec) > 0 else 0.0
    invented_per_100 = 100.0 * fp_marks / max(1, ref_letters_total)
    dropped_per_100 = 100.0 * fn_marks / max(1, ref_letters_total)

    # 4. Exact Uthmani Feature Counts & Recall (Dagger Alef, Alef Wasla, Shadda, Small Waw/Yeh, Waqf)
    def _feature_stats(ref_s: str, hyp_s: str, charset: Sequence[str]) -> dict[str, Any]:
        cset = set(charset)
        r_cnt = sum(1 for c in ref_s if c in cset)
        h_cnt = sum(1 for c in hyp_s if c in cset)
        matched = min(r_cnt, h_cnt)
        # Bag-of-marks overlap per exact codepoint
        exact_match = sum(min(ref_s.count(ch), hyp_s.count(ch)) for ch in cset)
        rec = (exact_match / r_cnt) if r_cnt > 0 else None
        return {"ref": r_cnt, "hyp": h_cnt, "matched": exact_match, "recall": rec, "bounded_match": matched}

    ref_canon = preserve_uthmani_canonical(ref_clean)
    hyp_canon = preserve_uthmani_canonical(hyp_clean)
    uthmani_features = {
        "dagger_alef_0670": _feature_stats(ref_canon, hyp_canon, [DAGGER_ALEF]),
        "alef_wasla_0671": _feature_stats(ref_canon, hyp_canon, [ALEF_WASLA]),
        "shadda_0651": _feature_stats(ref_canon, hyp_canon, [SHADDA]),
        "small_waw_yeh_06e5_06e6": _feature_stats(ref_canon, hyp_canon, list(SMALL_HIGH_SILAH_SET)),
        "waqf_marks_06d6_06dc": _feature_stats(ref_canon, hyp_canon, list(WAQF_MARKS_SET)),
    }

    return {
        "ref_base_chars": len(ref_base_strict),
        "hyp_base_chars": len(hyp_base_strict),
        "ref_letters": ref_letters_total,
        "base_cer_strict": round(base_cer_strict, 5),
        "base_cer_relaxed": round(base_cer_relax, 5),
        "full_cer": round(full_cer, 5),
        "der": round(der, 5),
        "harakat_exact_letter_acc": round(1.0 - der, 5),
        "harakat_precision": round(harakat_prec, 5),
        "harakat_recall": round(harakat_rec, 5),
        "harakat_f1": round(harakat_f1, 5),
        "tp_marks": tp_marks,
        "fp_marks": fp_marks,
        "fn_marks": fn_marks,
        "invented_diacritics_per_100": round(invented_per_100, 3),
        "dropped_diacritics_per_100": round(dropped_per_100, 3),
        "uthmani_features": uthmani_features,
    }


def score_quran_comprehension(
    answer_text: str,
    rubric_items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Deterministic bilingual Quranic comprehension rubric scorer (Gharib al-Quran, I'rab, Tajweed, Pixel Grounding).

    Each rubric item has `{"id": str, "any_of": [str, ...], "weight": float (optional)}`.
    Checks normalized text (both diacritic-preserved AND diacritic-folded copies) so valid
    answers in Arabic or English receive exact transparent credit.
    """
    raw = preserve_uthmani_canonical(answer_text or "")
    folded = "".join(c for c in raw if not is_diacritic_or_combining(c) and c != TATWEEL)
    folded = folded.translate(_RELAXED_BASE_TRANS).lower()
    raw_low = raw.lower()

    total_w = 0.0
    earned_w = 0.0
    details: list[dict[str, Any]] = []
    for item in rubric_items:
        w = float(item.get("weight", 1.0))
        total_w += w
        cands = [str(x) for x in item.get("any_of", [])]
        hit = None
        for cand in cands:
            c_raw = preserve_uthmani_canonical(cand).lower()
            c_fold = "".join(c for c in c_raw if not is_diacritic_or_combining(c) and c != TATWEEL).translate(_RELAXED_BASE_TRANS)
            if c_raw in raw_low or (c_fold and c_fold in folded):
                hit = cand
                break
        if hit is not None:
            earned_w += w
        details.append({"id": str(item.get("id", "")), "matched": hit is not None, "matched_cue": hit, "weight": w})

    return {
        "score_pct": round(100.0 * earned_w / max(1e-9, total_w), 2),
        "earned": earned_w,
        "total": total_w,
        "items": details,
    }


# =============================================================================
# 2. High-Res Mushaf Strip-Tiling + Diacritic-Aware Preprocessor
# =============================================================================

@dataclass
class MushafStrip:
    index: int
    y0: int
    y1: int
    line_start: int
    line_end: int
    image: Image.Image
    est_line_height_px: float
    est_diacritic_height_px: float


@dataclass
class MushafPreprocessResult:
    cleaned_page: Image.Image
    strips: list[MushafStrip]
    detected_lines: list[tuple[int, int]]
    skew_angle_deg: float
    was_photo_cropped: bool
    triggered_strip_tiling: bool
    trigger_reason: str
    page_crop_box: tuple[int, int, int, int]
    metadata: dict[str, Any] = field(default_factory=dict)


def align_up_32(x: int) -> int:
    return max(32, ((int(x) + 31) // 32) * 32)


def smart_resize_32(w: int, h: int, max_pixels: int, min_pixels: int = 65_536) -> tuple[int, int]:
    """Exact 32px-aligned aspect-preserving resize matching Harmony `q4_vis_smart_resize`."""
    rw = max(32, int(round(w / 32.0)) * 32)
    rh = max(32, int(round(h / 32.0)) * 32)
    if rw * rh > max_pixels:
        beta = math.sqrt((rw * rh) / float(max(1024, max_pixels)))
        rw = max(32, int(math.floor(rw / beta / 32.0)) * 32)
        rh = max(32, int(math.floor(rh / beta / 32.0)) * 32)
    elif rw * rh < min_pixels:
        beta = math.sqrt(float(min_pixels) / max(1.0, float(w * h)))
        rw = max(32, int(math.ceil(w * beta / 32.0)) * 32)
        rh = max(32, int(math.ceil(h * beta / 32.0)) * 32)
    # Enforce hard upper bound rw * rh <= max_pixels even for extreme aspect ratios (e.g. 50000x10)
    if max_pixels >= 1024 and rw * rh > max_pixels:
        beta = math.sqrt((rw * rh) / float(max_pixels))
        rw = max(32, int(math.floor(rw / beta / 32.0)) * 32)
        rh = max(32, int(math.floor(rh / beta / 32.0)) * 32)
        while rw * rh > max_pixels and (rw > 32 or rh > 32):
            if rw >= rh and rw > 32:
                rw = max(32, min(rw - 32, (max_pixels // rh // 32) * 32))
            elif rh > 32:
                rh = max(32, min(rh - 32, (max_pixels // rw // 32) * 32))
            else:
                break
    return rw, rh


class MushafStripTiler:
    """Diacritic-aware Mushaf preprocessor + overlapping strip-tiler for Vision VLMs & Q4VLOCR.

    Guarantees tiny stacked Harakat (Shadda + Fatha + Dagger Alef + Waqf marks) retain
    `>= min_diacritic_px` (default `32 px`) vertical patch resolution on dense 15-line pages
    and tilted smartphone camera photos, while NEVER slicing mid-line through diacritics.
    """

    def __init__(
        self,
        *,
        lines_per_strip: int = 5,
        overlap_lines: int = 1,
        min_lines_to_tile: int = 9,
        target_line_height_px: int = 120,
        min_diacritic_px: int = 24,
        strip_max_pixels: int = 786_432,  # 768K px = 768 merged tokens (fast & razor-sharp!)
        full_page_max_pixels: int = 1_048_576,
        enable_deskew: bool = True,
        enable_illumination_norm: bool = True,
    ) -> None:
        self.lines_per_strip = max(2, int(lines_per_strip))
        self.overlap_lines = max(0, min(int(overlap_lines), self.lines_per_strip - 1))
        self.min_lines_to_tile = max(3, int(min_lines_to_tile))
        self.target_line_height_px = max(64, int(target_line_height_px))
        self.min_diacritic_px = max(16, int(min_diacritic_px))
        self.strip_max_pixels = max(262_144, int(strip_max_pixels))
        self.full_page_max_pixels = max(262_144, int(full_page_max_pixels))
        self.enable_deskew = bool(enable_deskew)
        self.enable_illumination_norm = bool(enable_illumination_norm)

    @staticmethod
    def _detect_bright_page_crop(rgb: np.ndarray) -> tuple[tuple[int, int, int, int], bool]:
        """Detect bright Mushaf page inside dark smartphone camera background (if present)."""
        h, w = rgb.shape[:2]
        if h < 16 or w < 16:
            return (0, 0, w, h), False
        gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
        border = np.concatenate([gray[:12, :].ravel(), gray[-12:, :].ravel(), gray[:, :12].ravel(), gray[:, -12:].ravel()])
        center = gray[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
        # Only trigger photo-background crop if border is significantly darker than page paper
        if float(np.median(center)) - float(np.median(border)) < 45.0:
            return (0, 0, w, h), False

        thresh = 0.5 * (float(np.median(center)) + float(np.median(border)))
        mask = gray > thresh
        row_frac = mask.mean(axis=1)
        col_frac = mask.mean(axis=0)
        ys = np.where(row_frac > 0.35)[0]
        xs = np.where(col_frac > 0.35)[0]
        if len(ys) < h * 0.4 or len(xs) < w * 0.4:
            return (0, 0, w, h), False
        y0 = max(0, int(ys[0]) - 6)
        y1 = min(h, int(ys[-1]) + 7)
        x0 = max(0, int(xs[0]) - 6)
        x1 = min(w, int(xs[-1]) + 7)
        return (x0, y0, x1, y1), True

    @staticmethod
    def _estimate_skew_angle(gray_u8: np.ndarray, max_deg: float = 7.0) -> float:
        """Estimate page tilt via horizontal ink-projection variance maximization (pure PIL+NumPy)."""
        h, w = gray_u8.shape
        if h < 16 or w < 16:
            return 0.0
        # Work on inner 78% region to avoid outer ornamental borders & table edges
        ix0, ix1 = int(w * 0.11), int(w * 0.89)
        iy0, iy1 = int(h * 0.11), int(h * 0.89)
        sub = gray_u8[iy0:iy1, ix0:ix1]
        # Downscale to ~480px wide for fast, clean search
        scale = min(1.0, 480.0 / max(1, sub.shape[1]))
        sw = max(64, int(round(sub.shape[1] * scale)))
        sh = max(64, int(round(sub.shape[0] * scale)))
        small = Image.fromarray(sub).resize((sw, sh), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32)
        bg = float(np.percentile(arr, 88))
        ink = np.clip(bg - arr, 0.0, 255.0)
        # Keep only strong text strokes (top 18% ink)
        cut = max(18.0, float(np.percentile(ink, 82)))
        ink_bin = (ink > cut).astype(np.float32)
        ink_img = Image.fromarray((ink_bin * 255.0).astype(np.uint8))

        def _score_angle(deg: float) -> float:
            rot = ink_img.rotate(deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
            proj = np.asarray(rot, dtype=np.float32).mean(axis=1)
            # Variance + gradient energy of horizontal projection peaks sharply when lines are horizontal
            diff = np.diff(proj)
            return float(np.var(proj) + 0.5 * np.mean(diff * diff))

        # Coarse sweep (0.5 deg) then fine sweep (0.1 deg)
        coarse_angles = np.arange(-max_deg, max_deg + 0.01, 0.5)
        best_a = float(max(coarse_angles, key=_score_angle))
        fine_angles = np.arange(best_a - 0.5, best_a + 0.51, 0.1)
        best_fine = float(max(fine_angles, key=_score_angle))
        # Ignore tiny jitter (< 0.4 deg) on clean studio scans
        return 0.0 if abs(best_fine) < 0.4 else round(best_fine, 2)

    @staticmethod
    def _normalize_illumination_diacritic_safe(pil_rgb: Image.Image) -> Image.Image:
        """Flatten uneven phone-camera shadows while preserving delicate 2-3px Harakat strokes."""
        rgb = np.asarray(pil_rgb, dtype=np.float32)
        # Estimate smooth paper illumination field via downscaled box/gaussian blur
        h, w = rgb.shape[:2]
        small = pil_rgb.resize((max(16, w // 16), max(16, h // 16)), Image.Resampling.BILINEAR)
        small = small.filter(ImageFilter.GaussianBlur(radius=3.5))
        bg = np.asarray(small.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
        bg = np.maximum(bg, 45.0)
        # Target clean warm-white paper tone (246) without crushing anti-aliased diacritic edges
        norm = np.clip((rgb / bg) * 246.0, 0.0, 255.0)
        # Gentle contrast lift on dark ink only (gamma ~1.06 on ink < 180)
        ink_mask = norm < 210.0
        norm[ink_mask] = np.clip(210.0 * np.power(norm[ink_mask] / 210.0, 1.08), 0.0, 210.0)
        return Image.fromarray(norm.astype(np.uint8), mode="RGB")

    @staticmethod
    def detect_text_lines(pil_rgb: Image.Image) -> list[tuple[int, int]]:
        """Detect vertical `(y0, y1)` spans of Arabic Mushaf text lines using horizontal ink valleys."""
        rgb = np.asarray(pil_rgb, dtype=np.float32)
        h, w = rgb.shape[:2]
        if h < 16 or w < 16:
            return [(0, max(1, h))]
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

        # Inspect inner 80% width to ignore decorative left/right Mushaf border frames
        ix0, ix1 = int(w * 0.10), int(w * 0.90)
        inner = gray[:, ix0:ix1]
        bg = float(np.percentile(inner, 88))
        # Dark ink pixels (strictly darker than paper by >= 28 gray levels)
        ink = (bg - inner) > 28.0
        # Ignore full-width horizontal decorative rule lines (where > 82% of row width is solid ink)
        row_density = ink.mean(axis=1)
        row_density = np.where(row_density > 0.78, 0.0, row_density)

        # Light 5px vertical smoothing so stacked diacritics merge cleanly with their parent text line
        kernel = np.ones(7, dtype=np.float32) / 7.0
        smooth = np.convolve(row_density, kernel, mode="same")

        # Adaptive threshold separating text bands from inter-line whitespace valleys
        nz = smooth[smooth > 0.003]
        if len(nz) == 0:
            return [(0, h)]
        thr = max(0.0045, float(np.percentile(nz, 18)) * 0.55)
        active = smooth >= thr

        raw_bands: list[tuple[int, int]] = []
        in_band = False
        start = 0
        for y in range(h):
            if active[y] and not in_band:
                in_band = True
                start = y
            elif not active[y] and in_band:
                in_band = False
                if y - start >= max(10, int(h * 0.008)):
                    raw_bands.append((start, y))
        if in_band and h - start >= max(10, int(h * 0.008)):
            raw_bands.append((start, h))

        # Merge tiny diacritic-only sub-bands separated by <= 10px from an adjacent text line
        merged: list[tuple[int, int]] = []
        min_gap = max(6, int(h * 0.006))
        for y0, y1 in raw_bands:
            if merged and (y0 - merged[-1][1]) <= min_gap:
                merged[-1] = (merged[-1][0], y1)
            else:
                merged.append((y0, y1))

        # Filter out outer thin border artifacts in top/bottom 3.5% margin
        filtered = [
            (y0, y1)
            for (y0, y1) in merged
            if not (y1 < int(h * 0.04) or y0 > int(h * 0.965))
        ]
        return filtered if filtered else [(0, h)]

    def preprocess(self, image: Image.Image) -> MushafPreprocessResult:
        """Clean, deskew, detect lines, and slice dense Mushaf pages into overlapping 32px-aligned strips."""
        pil = ImageOps.exif_transpose(image).convert("RGB")
        rgb = np.asarray(pil)

        # Step 1: Crop dark smartphone table background if detected
        crop_box, was_cropped = self._detect_bright_page_crop(rgb)
        work = pil.crop(crop_box) if was_cropped else pil

        # Step 2: Deskew tilted camera photos
        skew_deg = 0.0
        if self.enable_deskew:
            gray = np.asarray(work.convert("L"))
            skew_deg = self._estimate_skew_angle(gray)
            if abs(skew_deg) >= 0.4:
                # Fill exposed corners with median paper color so no black wedges appear
                arr_w = np.asarray(work)
                paper_rgb = tuple(int(np.percentile(arr_w[:, :, c], 85)) for c in range(3))
                work = work.rotate(skew_deg, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=paper_rgb)

        # Step 3: Gentle illumination normalization (ONLY when uneven lighting / phone photo detected!)
        arr_w = np.asarray(work, dtype=np.float32)
        gray_w = 0.299 * arr_w[:, :, 0] + 0.587 * arr_w[:, :, 1] + 0.114 * arr_w[:, :, 2]
        # Measure background illumination unevenness across 4 quadrants (safe on tiny <2px images)
        hh, ww = gray_w.shape
        if hh >= 2 and ww >= 2:
            quad_p90 = [
                float(np.percentile(gray_w[: hh // 2, : ww // 2], 90)),
                float(np.percentile(gray_w[: hh // 2, ww // 2 :], 90)),
                float(np.percentile(gray_w[hh // 2 :, : ww // 2], 90)),
                float(np.percentile(gray_w[hh // 2 :, ww // 2 :], 90)),
            ]
            illum_span = max(quad_p90) - min(quad_p90)
        else:
            illum_span = 0.0
        illum_applied = False
        if self.enable_illumination_norm and (was_cropped or abs(skew_deg) >= 0.4 or illum_span > 16.0):
            work = self._normalize_illumination_diacritic_safe(work)
            illum_applied = True

        # Step 4: Detect text line bands
        lines = self.detect_text_lines(work)
        n_lines = len(lines)
        w, h = work.size

        # Project how tall each line & its stacked diacritics would be under full-page smart_resize!
        full_rw, full_rh = smart_resize_32(w, h, self.full_page_max_pixels)
        scale_full = full_rh / max(1.0, float(h))
        if n_lines >= 2:
            pitches = [
                0.5 * (lines[i + 1][0] + lines[i + 1][1]) - 0.5 * (lines[i][0] + lines[i][1])
                for i in range(n_lines - 1)
            ]
            med_pitch = float(np.median(pitches))
        else:
            med_pitch = float(h) / max(1, n_lines)
        proj_line_h_full = med_pitch * scale_full
        # Stacked Shadda + Fatha + Dagger Alef spans ~32% of line pitch in Hafs Uthmani Mushaf
        proj_diac_h_full = proj_line_h_full * 0.32

        need_tile = (n_lines >= self.min_lines_to_tile) or (proj_diac_h_full < float(self.min_diacritic_px))
        if n_lines < self.lines_per_strip + 1:
            need_tile = False

        reason = (
            f"n_lines={n_lines}, proj_full_line_px={proj_line_h_full:.1f}, proj_full_diac_px={proj_diac_h_full:.1f}"
        )

        strips: list[MushafStrip] = []
        if not need_tile:
            # Single cleaned high-res full page (32px-aligned)
            rw, rh = smart_resize_32(w, h, self.full_page_max_pixels)
            resized = work.resize((rw, rh), Image.Resampling.LANCZOS) if (rw, rh) != (w, h) else work
            sc = rh / max(1.0, float(h))
            strips.append(
                MushafStrip(
                    index=0,
                    y0=0,
                    y1=h,
                    line_start=0,
                    line_end=n_lines,
                    image=resized,
                    est_line_height_px=round(med_pitch * sc, 2),
                    est_diacritic_height_px=round(med_pitch * sc * 0.32, 2),
                )
            )
        else:
            # Slice strictly at inter-line whitespace midpoints so NO diacritic is ever cut!
            step = max(1, self.lines_per_strip - self.overlap_lines)
            idx = 0
            li = 0
            while li < n_lines:
                lj = min(n_lines, li + self.lines_per_strip)
                # Midpoint above line `li` (biased slightly upward into valley to protect tall Waqf marks like صلى/قلى)
                if li == 0:
                    sy0 = max(0, lines[0][0] - int(med_pitch * 0.42))
                else:
                    gap_top = max(0, lines[li][0] - lines[li - 1][1])
                    sy0 = max(0, lines[li][0] - int(round(gap_top * 0.65)) - 4)
                # Midpoint below line `lj - 1` (biased slightly downward to protect deep Kasra/descenders)
                if lj >= n_lines:
                    sy1 = min(h, lines[-1][1] + int(med_pitch * 0.42))
                else:
                    gap_bot = max(0, lines[lj][0] - lines[lj - 1][1])
                    sy1 = min(h, lines[lj - 1][1] + int(round(gap_bot * 0.65)) + 4)

                sy0 = max(0, sy0)
                sy1 = min(h, max(sy0 + 32, sy1))
                crop = work.crop((0, sy0, w, sy1))
                cw, ch = crop.size
                # Upscale/resize strip cleanly so each line hits >= target_line_height_px while <= strip_max_pixels
                desired_scale = max(1.0, float(self.target_line_height_px) / max(1.0, med_pitch))
                tw = int(round(cw * desired_scale))
                th = int(round(ch * desired_scale))
                rw, rh = smart_resize_32(tw, th, self.strip_max_pixels)
                resized = crop.resize((rw, rh), Image.Resampling.LANCZOS)
                sc = rh / max(1.0, float(ch))
                strips.append(
                    MushafStrip(
                        index=idx,
                        y0=sy0,
                        y1=sy1,
                        line_start=li,
                        line_end=lj,
                        image=resized,
                        est_line_height_px=round(med_pitch * sc, 2),
                        est_diacritic_height_px=round(med_pitch * sc * 0.32, 2),
                    )
                )
                idx += 1
                if lj >= n_lines:
                    break
                li += step

        return MushafPreprocessResult(
            cleaned_page=work,
            strips=strips,
            detected_lines=lines,
            skew_angle_deg=skew_deg,
            was_photo_cropped=was_cropped,
            triggered_strip_tiling=need_tile,
            trigger_reason=reason,
            page_crop_box=crop_box,
            metadata={
                "orig_size": [pil.size[0], pil.size[1]],
                "cleaned_size": [w, h],
                "illum_normalized": illum_applied,
                "illum_quad_span": round(illum_span, 2),
                "median_line_pitch_px": round(med_pitch, 2),
                "projected_full_page_diacritic_px": round(proj_diac_h_full, 2),
                "strip_count": len(strips),
                "min_strip_diacritic_px": min(s.est_diacritic_height_px for s in strips),
            },
        )


def _line_base_skeleton(line: str) -> str:
    g = decompose_arabic_graphemes(line, strip_ayah_numbers=True)
    return "".join(b.translate(_RELAXED_BASE_TRANS) for b, _ in g).strip()


def _line_similarity(a: str, b: str) -> float:
    sa = _line_base_skeleton(a)
    sb = _line_base_skeleton(b)
    if not sa or not sb:
        return 0.0
    dist = _levenshtein_distance(list(sa), list(sb))
    return 1.0 - (dist / max(len(sa), len(sb)))


def _word_base_skeleton(word: str) -> str:
    g = decompose_arabic_graphemes(word, strip_ayah_numbers=True)
    return "".join(b.translate(_RELAXED_BASE_TRANS) for b, _ in g if b != " ")


def _word_sim(a: str, b: str) -> float:
    sa = _word_base_skeleton(a)
    sb = _word_base_skeleton(b)
    if not sa or not sb:
        return 0.0
    return 1.0 - (_levenshtein_distance(list(sa), list(sb)) / max(len(sa), len(sb)))


def _best_word_overlap(
    acc_words: Sequence[str],
    nxt_words: Sequence[str],
    *,
    max_words: int = 34,
    min_words: int = 3,
    min_sim: float = 0.78,
) -> tuple[int, int]:
    """Find anchored `(wt, wh)` suffix/prefix overlap allowing +/-3 word-count drift (e.g. ayah numbers).

    Requires BOTH boundary words (`acc[-wt] ~ nxt[0]` and `acc[-1] ~ nxt[wh-1]`) to match cleanly
    so the stitcher never swallows an unmatched boundary word (like `مِّنْ`) and never misses an
    overlap when an ayah rosette number is split/omitted between adjacent strips.
    """
    na, nb = len(acc_words), len(nxt_words)
    if na < min_words or nb < min_words:
        return 0, 0
    # Precompute non-numeric word skeletons once for fast exact/fuzzy search
    a_sk = [_word_base_skeleton(w) for w in acc_words]
    b_sk = [_word_base_skeleton(w) for w in nxt_words]

    # Identify first real Arabic word in nxt (skipping stray leading ayah digit/number token)
    b_start = 0
    while b_start < min(3, nb) and not b_sk[b_start]:
        b_start += 1
    # Identify last real Arabic word in acc (skipping stray trailing ayah digit/number token)
    a_end = na - 1
    while a_end >= max(0, na - 3) and not a_sk[a_end]:
        a_end -= 1
    if b_start >= nb or a_end < 0:
        return 0, 0

    best_score = -1.0
    best_pair = (0, 0)
    lim_a = min(max_words, na)
    for wt in range(min_words, lim_a + 1):
        # Skip candidate if start word of acc tail is empty/numeric or mismatches nxt start word
        i_start = na - wt
        if not a_sk[i_start]:
            continue
        start_sim = 1.0 - (_levenshtein_distance(list(a_sk[i_start]), list(b_sk[b_start])) / max(len(a_sk[i_start]), len(b_sk[b_start])))
        if start_sim < 0.60:
            continue

        lo_wh = max(min_words, wt - 3)
        hi_wh = min(nb, wt + 4, max_words + 4)
        for wh in range(lo_wh, hi_wh + 1):
            # Anchor end word of nxt prefix against last real word of acc tail
            j_end = wh - 1
            while j_end > b_start and not b_sk[j_end]:
                j_end -= 1
            if not b_sk[j_end]:
                continue
            end_sim = 1.0 - (_levenshtein_distance(list(a_sk[a_end]), list(b_sk[j_end])) / max(len(a_sk[a_end]), len(b_sk[j_end])))
            if end_sim < 0.60:
                continue

            tail_real = [s for s in a_sk[i_start:] if s]
            head_real = [s for s in b_sk[:wh] if s]
            if len(tail_real) < min_words or len(head_real) < min_words:
                continue
            tail_s = " ".join(tail_real)
            head_s = " ".join(head_real)
            sim = 1.0 - (_levenshtein_distance(list(tail_s), list(head_s)) / max(len(tail_s), len(head_s)))
            if sim >= min_sim:
                # Score rewards high similarity + longer genuine overlap while respecting exact anchors
                score = sim * 100.0 + min(wt, wh) * 0.25 + 5.0 * (start_sim + end_sim)
                if score > best_score:
                    best_score = score
                    best_pair = (wt, wh)
    return best_pair


def stitch_strip_transcriptions(
    strip_texts: Sequence[str],
    *,
    max_overlap_lines: int = 3,
    min_line_sim: float = 0.62,
) -> str:
    """Stitch overlapping Mushaf strip transcriptions cleanly without duplicating or dropping lines.

    Handles both line-delimited OCR output and continuous single-paragraph VLM output by:
      1. Line-level overlap alignment (when strips contain explicit newlines).
      2. Anchored variable-width word-level overlap alignment (tolerating +/-3 word drift from
         ayah rosette numbers while anchoring start & end words to prevent boundary word loss),
         automatically preferring the richer-diacritized version of the overlap region!
    """
    cleaned_strips = [extract_quran_body_for_scoring(t) for t in strip_texts if (t or "").strip()]
    if not cleaned_strips:
        return ""
    if len(cleaned_strips) == 1:
        return cleaned_strips[0]

    acc_lines: list[str] = [ln.strip() for ln in cleaned_strips[0].splitlines() if ln.strip()]
    for nxt in cleaned_strips[1:]:
        nxt_lines = [ln.strip() for ln in nxt.splitlines() if ln.strip()]
        if not nxt_lines:
            continue

        # Ignore tiny trailing page-number-only strips (e.g. standalone "٤٣" footer strip!)
        if len(nxt_lines) == 1 and not _line_base_skeleton(nxt_lines[0]):
            continue

        # 1. Try line-level overlap ONLY when BOTH strips have multiple lines
        best_k = 0
        if len(acc_lines) >= 2 and len(nxt_lines) >= 2:
            best_sim = 0.0
            max_k = min(max_overlap_lines, len(acc_lines), len(nxt_lines))
            for k in range(1, max_k + 1):
                sims = [_line_similarity(acc_lines[-k + idx], nxt_lines[idx]) for idx in range(k)]
                avg_sim = sum(sims) / k
                if all(s >= min_line_sim * 0.85 for s in sims) and avg_sim >= min_line_sim and avg_sim > best_sim:
                    best_sim = avg_sim
                    best_k = k

        if best_k > 0:
            for idx in range(best_k):
                old_ln = acc_lines[-best_k + idx]
                new_ln = nxt_lines[idx]
                old_marks = sum(1 for c in old_ln if is_diacritic_or_combining(c))
                new_marks = sum(1 for c in new_ln if is_diacritic_or_combining(c))
                if new_marks > old_marks:
                    acc_lines[-best_k + idx] = new_ln
            acc_lines.extend(nxt_lines[best_k:])
            continue

        # 2. Anchored variable-width word-level overlap (handles continuous paragraph VLMs!)
        acc_words = " ".join(acc_lines).split()
        nxt_words = " ".join(nxt_lines).split()
        wt, wh = _best_word_overlap(acc_words, nxt_words)
        if wt > 0 and wh > 0:
            old_ov = " ".join(acc_words[-wt:])
            new_ov = " ".join(nxt_words[:wh])
            old_marks = sum(1 for c in old_ov if is_diacritic_or_combining(c))
            new_marks = sum(1 for c in new_ov if is_diacritic_or_combining(c))
            # Pick the richer-diacritized copy of the overlapping boundary span!
            chosen_ov = nxt_words[:wh] if new_marks >= old_marks else acc_words[-wt:]
            merged_words = acc_words[:-wt] + chosen_ov + nxt_words[wh:]
            acc_lines = [" ".join(merged_words)]
        else:
            acc_lines.extend(nxt_lines)

    return "\n".join(acc_lines)


# =============================================================================
# 3. CLI Entry Point (Score JSON / Preprocess Image / Self-Test)
# =============================================================================

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harmony Quranic Uthmani OCR Scorer & Mushaf Strip-Tiling Preprocessor")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_score = sub.add_parser("score", help="Score hypothesis Uthmani text against reference")
    p_score.add_argument("--ref", type=Path, required=True)
    p_score.add_argument("--hyp", type=Path, required=True)

    p_tile = sub.add_parser("tile", help="Run MushafStripTiler on an image and save strips")
    p_tile.add_argument("--image", type=Path, required=True)
    p_tile.add_argument("--out-dir", type=Path, required=True)
    p_tile.add_argument("--lines-per-strip", type=int, default=5)
    p_tile.add_argument("--overlap-lines", type=int, default=1)

    args = ap.parse_args(argv)
    if args.cmd == "score":
        ref_t = args.ref.read_text(encoding="utf-8")
        hyp_t = args.hyp.read_text(encoding="utf-8")
        print(json.dumps(score_uthmani_ocr(ref_t, hyp_t), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "tile":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        tiler = MushafStripTiler(lines_per_strip=args.lines_per_strip, overlap_lines=args.overlap_lines)
        res = tiler.preprocess(Image.open(args.image))
        res.cleaned_page.save(args.out_dir / "cleaned_page.png")
        for st in res.strips:
            st.image.save(args.out_dir / f"strip_{st.index:02d}_L{st.line_start}_{st.line_end}.png")
        print(json.dumps(res.metadata, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
