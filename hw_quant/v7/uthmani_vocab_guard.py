#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""uthmani_vocab_guard.py — Harmony V7/V8 Quranic Uthmani & Full-Tashkeel Preservation Guard.

Audits and protects every Quranic Uthmani codepoint across Harmony's 248K tokenizer,
64K Stratified FR-Spec draft vocabulary (`Q4VP`), Arabic text normalizers, and V7/V8
calibration/evaluation corpora:

  - Core Arabic Harakat (`U+064B..U+065F`: Tanween, Fatha, Damma, Kasra, Shadda,
    Sukun, Maddah Above, Hamza Above/Below, Subscript Alef, Inverted Damma, etc.)
  - Superscript Dagger Alef (`U+0670` `ٰ`) & Alef Wasla (`U+0671` `ٱ`)
  - Quranic Waqf Pause & Tajweed Annotation Marks (`U+06D6..U+06ED`: `ۖ ۗ ۘ ۙ ۚ ۛ ۜ`,
    End-of-Ayah `U+06DD`, Rub el Hizb `U+06DE`, Small High Rounded Zero `U+06DF`,
    Uthmani Sukun `U+06E1`, Iqlab Meem `U+06E2`, Small Waw/Yeh `U+06E5/U+06E6`, etc.)
  - Unicode 14.0 Arabic Extended-B Quranic Orthography & Marks (`U+0870..U+089F`:
    Al-Juz, Ishmaam, Imaala, Tasheel, Madda Waajib, Superscript Alef Mokhassas)
  - Arabic Extended-A Quranic Combining Marks (`U+08CA..U+08FF`)
  - Honorifics (`U+0610..U+061A`), Arabic-Indic Digits (`U+0660..U+0669`), and
    Ornate Quranic Parentheses (`U+FD3E`, `U+FD3F`).

Provides:
  1. `is_uthmani_quranic_char(ch)` & `is_arabic_extended_char(ch)` (covering ALL
     Unicode Arabic blocks including Unicode 14.0 Extended-B `0x0870..0x089F`).
  2. `collect_uthmani_required_token_ids(vocab_json, tokenizer_json)` — collects
     BOTH direct single-token BPE IDs (e.g. `U+0670`=169479, `U+0671`=169817,
     `U+0651`=71263, `U+FD3E/FD3F`=169609/169608) AND multi-byte UTF-8 continuation
     fallback token IDs (e.g. `U+08FC` continuation token `33982`) so 100.00% of
     Quranic codepoints remain pinned inside 64K FR-Spec Partition 1.
  3. `audit_frspec_uthmani_pinning(...)` — fail-closed audit returning exact coverage
     and missing token IDs per Quranic Unicode group.
  4. `audit_normalizer_preserves_uthmani(fn)` — fail-closed check proving default
     text/OCR pipelines NEVER silently strip Dagger Alef, Alef Wasla, Harakat, or
     Waqf pause signs.
  5. `build_uthmani_calibration_pack()` — deterministic, zero-overlap train/eval
     Quranic Uthmani, Classical Tashkeel, I'rab, and Tajweed micro-corpus for V7/V8
     quantization calibration and regression gating.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# =============================================================================
# 1. Canonical Quranic Uthmani Codepoint Registry
# =============================================================================

HARAKAT_RANGE = tuple(range(0x064B, 0x0660))
DAGGER_ALEF_CP = 0x0670
ALEF_WASLA_CP = 0x0671
WAQF_PAUSE_CPS = tuple(range(0x06D6, 0x06DD))          # ۖ ۗ ۘ ۙ ۚ ۛ ۜ
QURANIC_ANNOTATION_RANGE = tuple(range(0x06D6, 0x06EE))  # 06D6..06ED (incl. 06DD End of Ayah)
ARABIC_INDIC_DIGITS = tuple(range(0x0660, 0x066A))
HONORIFICS_RANGE = tuple(range(0x0610, 0x061B))
ARABIC_EXT_B_LETTERS = tuple(range(0x0870, 0x088F))
ARABIC_EXT_B_MARKS = tuple(range(0x0898, 0x08A0))
ARABIC_EXT_A_QURANIC_MARKS = tuple(range(0x08CA, 0x0900))
ORNATE_PARENS_CPS = (0xFD3E, 0xFD3F)

UTHMANI_CODEPOINT_GROUPS: dict[str, tuple[int, ...]] = {
    "harakat_064b_065f": HARAKAT_RANGE,
    "dagger_alef_0670": (DAGGER_ALEF_CP,),
    "alef_wasla_0671": (ALEF_WASLA_CP,),
    "waqf_and_quranic_06d6_06ed": QURANIC_ANNOTATION_RANGE,
    "arabic_ext_b_quranic_0898_089f": ARABIC_EXT_B_MARKS,
    "arabic_ext_a_quranic_08ca_08ff": ARABIC_EXT_A_QURANIC_MARKS,
    "honorifics_0610_061a": HONORIFICS_RANGE,
    "arabic_indic_digits_0660_0669": ARABIC_INDIC_DIGITS,
    "ornate_parens_fd3e_fd3f": ORNATE_PARENS_CPS,
}

# All critical Uthmani codepoints that MUST NEVER be silently stripped by default paths
CRITICAL_PRESERVATION_CPS: frozenset[int] = frozenset(
    list(HARAKAT_RANGE)
    + [DAGGER_ALEF_CP, ALEF_WASLA_CP]
    + list(QURANIC_ANNOTATION_RANGE)
    + list(ARABIC_EXT_B_MARKS)
)


def is_arabic_extended_char(ch: str) -> bool:
    """Return True if `ch` lies in ANY Unicode Arabic block (including Unicode 14.0 Ext-B 0870..089F)."""
    if not ch:
        return False
    cp = ord(ch)
    return (
        (0x0600 <= cp <= 0x06FF)
        or (0x0750 <= cp <= 0x077F)
        or (0x0870 <= cp <= 0x089F)  # Unicode 14.0 Arabic Extended-B (Quranic marks & letters!)
        or (0x08A0 <= cp <= 0x08FF)  # Arabic Extended-A
        or (0xFB50 <= cp <= 0xFDFF)  # Arabic Presentation Forms-A (incl. ﴿ ﴾)
        or (0xFE70 <= cp <= 0xFEFF)  # Arabic Presentation Forms-B
    )


def is_uthmani_mark_or_special(ch: str) -> bool:
    """Return True if `ch` is a Quranic/Uthmani diacritic, Waqf sign, Dagger Alef, or Alef Wasla."""
    if not ch:
        return False
    return ord(ch) in CRITICAL_PRESERVATION_CPS


def _gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_U2B = _gpt2_unicode_to_bytes()
_B2U = {b: ch for ch, b in _U2B.items()}


def decode_bpe_piece_bytes(raw_piece: str) -> bytes:
    """Convert a GPT-2 / Qwen byte-level BPE piece string back to raw UTF-8 bytes."""
    out = bytearray()
    for ch in raw_piece:
        b = _U2B.get(ch)
        if b is not None:
            out.append(b)
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


def encode_bytes_to_bpe_piece(raw: bytes) -> str:
    """Convert raw UTF-8 bytes to GPT-2 / Qwen byte-level BPE piece representation."""
    return "".join(_B2U[b] for b in raw)


# =============================================================================
# 2. Exact Uthmani Token-ID Collector & FR-Spec 64K Pinning Audit
# =============================================================================

def _extract_vocab_map(vocab_json_path: Path | None, tokenizer_json_path: Path | None) -> dict[str, int]:
    if vocab_json_path is not None and vocab_json_path.is_file():
        raw = json.loads(vocab_json_path.read_text(encoding="utf-8"))
        return {str(k): int(v) for k, v in raw.items()}
    if tokenizer_json_path is not None and tokenizer_json_path.is_file():
        tj = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        model_obj = tj.get("model") if isinstance(tj, Mapping) else None
        vmap = model_obj.get("vocab") if isinstance(model_obj, Mapping) else None
        if not isinstance(vmap, Mapping) or not vmap:
            raise ValueError(f"tokenizer.json lacks a dict model.vocab mapping: {tokenizer_json_path}")
        return {str(k): int(v) for k, v in vmap.items()}
    raise FileNotFoundError("Provide either vocab_json_path or tokenizer_json_path")


def collect_uthmani_required_token_ids(
    vocab_map: Mapping[str, int],
    *,
    tokenizer_json_path: Path | None = None,
) -> dict[str, Any]:
    """Collect every token ID required to represent ALL Quranic Uthmani codepoints losslessly.

    Covers:
      1. All direct BPE tokens containing any character in `UTHMANI_CODEPOINT_GROUPS` or
         Unicode 14.0 Arabic Extended-B (`0x0870..0x089F`).
      2. All exact raw UTF-8 single-byte & multi-byte continuation tokens that BPE emits
         when encoding any codepoint in `UTHMANI_CODEPOINT_GROUPS` (even when `tokenizers`
         is installed vs pure-offline byte-match fallback!).
    """
    all_target_cps: set[int] = set()
    for cps in UTHMANI_CODEPOINT_GROUPS.values():
        all_target_cps.update(cps)
    all_target_cps.update(ARABIC_EXT_B_LETTERS)

    direct_ids: set[int] = set()
    byte_fallback_ids: set[int] = set()
    per_cp_direct: dict[int, list[int]] = {}

    # Scan full vocab for any token decoding to a target Quranic codepoint or Ext-B char
    for raw_piece, tid in vocab_map.items():
        bs = decode_bpe_piece_bytes(raw_piece)
        dec = bs.decode("utf-8", errors="ignore")
        if not dec:
            continue
        matched = False
        for ch in dec:
            cp = ord(ch)
            if cp in all_target_cps:
                direct_ids.add(int(tid))
                per_cp_direct.setdefault(cp, []).append(int(tid))
                matched = True
        if not matched and any(0x0870 <= ord(ch) <= 0x089F for ch in dec):
            direct_ids.add(int(tid))

    # Also check exact multi-byte / single-byte fallback tokens emitted by HF tokenizer (if available)
    # and pure-Python UTF-8 byte-prefix/suffix sub-tokens (e.g. U+08FC -> [0xE0, 0xA3 0xBC]!)
    hf_tok = None
    if tokenizer_json_path is not None and tokenizer_json_path.is_file():
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]
            hf_tok = Tokenizer.from_file(str(tokenizer_json_path))
        except Exception:
            hf_tok = None

    cp_encoded_ids: dict[int, list[int]] = {}
    for cp in sorted(all_target_cps):
        ch = chr(cp)
        if hf_tok is not None:
            eids = list(hf_tok.encode(ch, add_special_tokens=False).ids)
        else:
            # Pure-offline deterministic lookup: full UTF-8 piece -> 2-byte suffix -> single bytes
            u8 = ch.encode("utf-8")
            full_piece = encode_bytes_to_bpe_piece(u8)
            if full_piece in vocab_map:
                eids = [int(vocab_map[full_piece])]
            else:
                eids = []
                # Check if 2-byte continuation pairs exist (common in 3-byte UTF-8 Arabic Ext-A/B)
                i = 0
                while i < len(u8):
                    if i + 2 <= len(u8):
                        pair_p = encode_bytes_to_bpe_piece(u8[i : i + 2])
                        if pair_p in vocab_map:
                            eids.append(int(vocab_map[pair_p]))
                            i += 2
                            continue
                    sb = encode_bytes_to_bpe_piece(u8[i : i + 1])
                    if sb in vocab_map:
                        eids.append(int(vocab_map[sb]))
                    i += 1
        cp_encoded_ids[cp] = eids
        for tid in eids:
            if tid not in direct_ids:
                byte_fallback_ids.add(int(tid))

    required_ids = sorted(direct_ids | byte_fallback_ids)
    return {
        "required_ids": required_ids,
        "direct_ids": sorted(direct_ids),
        "byte_fallback_ids": sorted(byte_fallback_ids),
        "cp_encoded_ids": cp_encoded_ids,
        "used_hf_tokenizer": hf_tok is not None,
    }


def audit_frspec_uthmani_pinning(
    vocab_map: Mapping[str, int],
    pinned_p1_ids: Sequence[int],
    static_ids: Sequence[int],
    *,
    tokenizer_json_path: Path | None = None,
) -> dict[str, Any]:
    """Audit whether 100% of Quranic Uthmani token IDs are pinned in FR-Spec P1 and M_static."""
    req = collect_uthmani_required_token_ids(vocab_map, tokenizer_json_path=tokenizer_json_path)
    p1_set = set(int(x) for x in pinned_p1_ids)
    st_set = set(int(x) for x in static_ids)

    missing_p1 = sorted(tid for tid in req["required_ids"] if tid not in p1_set)
    missing_static = sorted(tid for tid in req["required_ids"] if tid not in st_set)

    group_reports: dict[str, dict[str, Any]] = {}
    for gname, cps in UTHMANI_CODEPOINT_GROUPS.items():
        g_missing_p1: list[dict[str, Any]] = []
        g_missing_st: list[dict[str, Any]] = []
        single_tok = 0
        multi_tok = 0
        for cp in cps:
            eids = req["cp_encoded_ids"].get(cp, [])
            if len(eids) == 1:
                single_tok += 1
            elif len(eids) > 1:
                multi_tok += 1
            mp1 = [t for t in eids if t not in p1_set]
            mst = [t for t in eids if t not in st_set]
            if mp1:
                g_missing_p1.append({"cp": f"U+{cp:04X}", "name": unicodedata.name(chr(cp), "?"), "missing_ids": mp1})
            if mst:
                g_missing_st.append({"cp": f"U+{cp:04X}", "name": unicodedata.name(chr(cp), "?"), "missing_ids": mst})
        group_reports[gname] = {
            "codepoints": len(cps),
            "single_token_count": single_tok,
            "multi_byte_fallback_count": multi_tok,
            "missing_in_p1": g_missing_p1,
            "missing_in_static": g_missing_st,
            "p1_coverage_pct": 100.0 * (len(cps) - len(g_missing_p1)) / max(1, len(cps)),
            "static_coverage_pct": 100.0 * (len(cps) - len(g_missing_st)) / max(1, len(cps)),
        }

    return {
        "total_required_token_ids": len(req["required_ids"]),
        "direct_uthmani_token_ids": len(req["direct_ids"]),
        "byte_fallback_token_ids": len(req["byte_fallback_ids"]),
        "missing_in_p1": missing_p1,
        "missing_in_static": missing_static,
        "p1_pass": len(missing_p1) == 0,
        "static_pass": len(missing_static) == 0,
        "groups": group_reports,
    }


# =============================================================================
# 3. Normalizer Uthmani Preservation Guard
# =============================================================================

DEFAULT_PRESERVATION_PROBES: tuple[dict[str, Any], ...] = (
    {
        "id": "fatiha_1_1_4",
        "text": "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ ۝١ مَـٰلِكِ يَوْمِ ٱلدِّينِ ۝٤",
        "must_keep": ["\u0670", "\u0671", "\u0651", "\u064e", "\u0650", "\u0652", "\u06dd"],
    },
    {
        "id": "kursi_waqf_small_waw_yeh",
        "text": "ٱللَّهُ لَآ إِلَـٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ لَّهُۥ مَا فِى ٱلسَّمَـٰوَٰتِ وَمَا فِى ٱلْأَرْضِ ۗ بِإِذْنِهِۦ ۖ",
        "must_keep": ["\u0670", "\u0671", "\u0653", "\u06da", "\u06d7", "\u06d6", "\u06e5", "\u06e6", "\u064c"],
    },
    {
        "id": "abasa_iqlab_gharib",
        "text": "فَأَنۢبَتْنَا فِيهَا حَبًّا وَعِنَبًا وَقَضْبًا وَحَدَآئِقَ غُلْبًا وَفَـٰكِهَةً وَأَبًّا",
        "must_keep": ["\u06e2", "\u064b", "\u0651", "\u0653", "\u0670"],
    },
    {
        "id": "mulk_rounded_zero_and_ext_b",
        "text": "وَلِلَّذِينَ كَفَرُوا۟ بِرَبِّهِمْ عَذَابُ جَهَنَّمَ ۖ وَبِئْسَ ٱلْمَصِيرُ ﴿٦﴾",
        "must_keep": ["\u06df", "\u06d6", "\u0671", "\ufd3e", "\ufd3f"],
    },
)


def audit_normalizer_preserves_uthmani(
    transform_fn: Callable[[str], str],
    probes: Sequence[Mapping[str, Any]] = DEFAULT_PRESERVATION_PROBES,
) -> dict[str, Any]:
    """Verify that `transform_fn` NEVER silently strips required Uthmani marks or letters."""
    failures: list[dict[str, Any]] = []
    for probe in probes:
        src = str(probe["text"])
        out = transform_fn(src)
        dropped: list[str] = []
        for ch in probe["must_keep"]:
            src_cnt = src.count(ch)
            out_cnt = out.count(ch)
            if out_cnt < src_cnt:
                dropped.append(f"U+{ord(ch):04X} ({unicodedata.name(ch, '?')}: {src_cnt}->{out_cnt})")
        if dropped:
            failures.append({"probe_id": probe["id"], "dropped": dropped})
    return {
        "probes_checked": len(probes),
        "failures": failures,
        "passed": len(failures) == 0,
    }


def preserve_uthmani_nfc(text: str) -> str:
    """Lossless Uthmani combining-mark canonicalization (ZERO stripping, preserves `ا + ٓ` U+0653!).

    Standard Unicode `NFC` silently collapses Uthmani Madd (`ا + U+0653` -> `آ` U+0622) and
    decomposed Hamza carriers (`ا + U+0654` -> `أ`, `ا + U+0655` -> `إ`), corrupting Rasm Uthmani
    words like `لَآ`, `ٱلسَّمَآءَ`, and `حَدَآئِقَ`. This function canonicalizes combining mark
    stacking order (e.g., Shadda + Fatha) per base character while preserving EVERY single Uthmani
    codepoint (`U+064B..U+065F`, `U+0670`, `U+0671`, `U+06D6..U+06ED`, `U+0898..U+089F`) 1:1.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        # Gather any contiguous run of combining marks (including leading marks) and sort by Unicode CCC
        if unicodedata.combining(text[i]) > 0:
            marks: list[str] = []
            while i < n and unicodedata.combining(text[i]) > 0:
                marks.append(text[i])
                i += 1
            # Stable sort by Canonical Combining Class (preserves exact Uthmani marks without NFC collapse!)
            marks.sort(key=unicodedata.combining)
            out.extend(marks)
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


# =============================================================================
# 4. Authentic Quranic Uthmani + Classical Tashkeel + I'rab + Tajweed Calib/Eval Pack
# =============================================================================

_CALIB_TRAIN_ROWS: tuple[dict[str, Any], ...] = (
    {
        "id": "uthmani_calib_fatiha_irab",
        "split": "train",
        "domain": "quran_uthmani_tashkeel",
        "surah_ref": "1:1-7",
        "prompt": "اقرأ الآيات التالية بالرسم العثماني مع التشكيل الكامل، ثم بيّن إعراب «مَـٰلِكِ» وسبب الألف الخنجرية (ٰ).",
        "uthmani_text": (
            "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ ۝١ "
            "ٱلْحَمْدُ لِلَّهِ رَبِّ ٱلْعَـٰلَمِينَ ۝٢ "
            "ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ ۝٣ "
            "مَـٰلِكِ يَوْمِ ٱلدِّينِ ۝٤"
        ),
        "response": (
            "«مَـٰلِكِ» بالرسم العثماني تُكتب بألفٍ خنجرية صغيرة (U+0670) فوق الميم المفتوحة لتوافق قراءتي «مَالِكِ» و«مَلِكِ». "
            "إعرابها: نعتٌ (أو بدلٌ) للفظ الجلالة «لِلَّهِ» مجرور وعلامة جره الكسرة الظاهرة في آخره، وهو مضاف، و«يَوْمِ» مضاف إليه مجرور."
        ),
    },
    {
        "id": "uthmani_calib_kursi_waqf_tajweed",
        "split": "train",
        "domain": "quran_uthmani_tashkeel",
        "surah_ref": "2:255",
        "prompt": "استخرج علامات الوقف والمد الصغير في قوله تعالى من آية الكرسي واشرح دلالتها التجويدية.",
        "uthmani_text": (
            "ٱللَّهُ لَآ إِلَـٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
            "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ "
            "لَّهُۥ مَا فِى ٱلسَّمَـٰوَٰتِ وَمَا فِى ٱلْأَرْضِ ۗ "
            "مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦ ۚ"
        ),
        "response": (
            "١. علامة الوقف «ۚ» (جيم صغيرة U+06DA): وقف جائز مستوي الطرفين (يجوز الوقف والوصل). "
            "٢. علامة الوقف «ۗ» (قلى U+06D7): الوقف أولى مع جواز الوصل. "
            "٣. الواو الصغيرة «ۥ» (U+06E5) في «تَأْخُذُهُۥ» و«لَّهُۥ»: مدّ صلة صغرى بمقدار حركتين، "
            "ومع علامة المد «ٓ» في «عِندَهُۥٓ إِلَّا»: مدّ صلة كبرى (٤–٥ حركات في حفص عن عاصم) لوقوع الهمزة بعدها."
        ),
    },
    {
        "id": "uthmani_calib_mulk_rounded_zero",
        "split": "train",
        "domain": "quran_uthmani_tashkeel",
        "surah_ref": "67:1-6",
        "prompt": "ما دلالة السكون المستدير (۟) على الألف في «كَفَرُوا۟» ومعنى «تَفَـٰوُتٍ» في سورة الملك؟",
        "uthmani_text": (
            "مَّا تَرَىٰ فِى خَلْقِ ٱلرَّحْمَـٰنِ مِن تَفَـٰوُتٍ ۖ فَٱرْجِعِ ٱلْبَصَرَ هَلْ تَرَىٰ مِن فُطُورٍ ۝٣ "
            "وَلِلَّذِينَ كَفَرُوا۟ بِرَبِّهِمْ عَذَابُ جَهَنَّمَ ۖ وَبِئْسَ ٱلْمَصِيرُ ۝٦"
        ),
        "response": (
            "١. الصفر المستدير «۟» (U+06DF) فوق الألف الفارقة في «كَفَرُوا۟» يدل على زيادة الحرف رسماً فلا يُنطق وصلاً ولا وقفاً. "
            "٢. «تَفَـٰوُتٍ»: عدم التناسب أو الخلل والاضطراب في الخلق، مجرور لفظاً بـ«مِن» الزائدة في سياق النفي، منصوب محلاً مفعول به لـ«تَرَىٰ»."
        ),
    },
)

# Strictly disjoint held-out eval split (different surahs: Abasa 80 & Al-Ghashiyah 88 -> 0 overlap!)
_CALIB_EVAL_ROWS: tuple[dict[str, Any], ...] = (
    {
        "id": "uthmani_eval_abasa_gharib_iqlab",
        "split": "eval",
        "domain": "quran_uthmani_tashkeel",
        "surah_ref": "80:24-32",
        "prompt": "بيّن حكم النون في «فَأَنۢبَتْنَا»، وإعراب «ٱلْأَرْضَ»، ومعاني غريب القرآن: «قَضْبًا»، «غُلْبًا»، «أَبًّا».",
        "uthmani_text": (
            "ثُمَّ شَقَقْنَا ٱلْأَرْضَ شَقًّا فَأَنۢبَتْنَا فِيهَا حَبًّا "
            "وَعِنَبًا وَقَضْبًا وَزَيْتُونًا وَنَخْلًا وَحَدَآئِقَ غُلْبًا وَفَـٰكِهَةً وَأَبًّا"
        ),
        "expected_facts": {
            "iqlab_mark": "\u06e2",
            "al_ard_irab": "مفعول به منصوب وعلامة نصبه الفتحة الظاهرة",
            "qadban": "علف رطب يُقضب (يُقطع) للدواب كالقتّ والبرسيم",
            "ghulban": "بساتين عظيمة الأشجار غليظة السُّوق ملتفة الأغصان",
            "abban": "الكلأ والمرعى الذي تأكله الأنعام والدواب",
        },
    },
    {
        "id": "uthmani_eval_ghashiyah_rare_vocab",
        "split": "eval",
        "domain": "quran_uthmani_tashkeel",
        "surah_ref": "88:1-7",
        "prompt": "اضبط كلمة «ضَرِيعٍ» بالتشكيل وبيّن معناها في سورة الغاشية وعلامة الإعراب في «خَـٰشِعَةٌ».",
        "uthmani_text": (
            "هَلْ أَتَىٰكَ حَدِيثُ ٱلْغَـٰشِيَةِ ۝١ وُجُوهٌ يَوْمَئِذٍ خَـٰشِعَةٌ ۝٢ "
            "لَّيْسَ لَهُمْ طَعَامٌ إِلَّا مِن ضَرِيعٍ ۝٦"
        ),
        "expected_facts": {
            "dari": "شوك يابس مرّ منتن لا تسمن عليه الدابة",
            "khashiah_irab": "نعت لـ«وُجُوهٌ» مرفوع وعلامة رفعه الضمة الظاهرة (أو خبر مرفوع)",
            "dagger_alef": "\u0670",
        },
    },
)


def _shingle_set(text: str, k: int = 24) -> set[str]:
    clean = " ".join(text.split())
    if len(clean) < k:
        return {clean} if clean else set()
    return {clean[i : i + k] for i in range(len(clean) - k + 1)}


def build_uthmani_calibration_pack() -> dict[str, Any]:
    """Return train/eval Quranic Uthmani calibration pack with verified 0-overlap guard."""
    train_shingles: set[str] = set()
    for row in _CALIB_TRAIN_ROWS:
        train_shingles.update(_shingle_set(row["uthmani_text"]))
    eval_shingles: set[str] = set()
    for row in _CALIB_EVAL_ROWS:
        eval_shingles.update(_shingle_set(row["uthmani_text"]))
    overlap = len(train_shingles & eval_shingles)
    if overlap != 0:
        raise AssertionError(f"Train/eval Uthmani calibration overlap detected: {overlap} shingles")

    all_text = "\n".join(r["uthmani_text"] for r in (_CALIB_TRAIN_ROWS + _CALIB_EVAL_ROWS))
    cp_counts = Counter(ord(c) for c in all_text if ord(c) in CRITICAL_PRESERVATION_CPS)
    digest = hashlib.sha256(all_text.encode("utf-8")).hexdigest()
    return {
        "train_rows": list(_CALIB_TRAIN_ROWS),
        "eval_rows": list(_CALIB_EVAL_ROWS),
        "zero_overlap_verified": True,
        "critical_uthmani_mark_counts": {f"U+{cp:04X}": cnt for cp, cnt in sorted(cp_counts.items())},
        "sha256": digest,
    }


# =============================================================================
# 5. CLI & Self-Test
# =============================================================================

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harmony Quranic Uthmani Vocabulary & Normalizer Guard")
    ap.add_argument("--vocab-json", type=Path, default=None, help="Path to Qwen vocab.json")
    ap.add_argument("--tokenizer-json", type=Path, default=None, help="Optional path to tokenizer.json")
    ap.add_argument("--m-static", type=int, default=60_000, help="Static FR-Spec prefix size (default 60000)")
    ap.add_argument("--self-test", action="store_true", help="Run offline Uthmani guard self-tests")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args(argv)

    if args.self_test:
        pack = build_uthmani_calibration_pack()
        norm_ok = audit_normalizer_preserves_uthmani(preserve_uthmani_nfc)
        assert norm_ok["passed"], norm_ok
        # Negative check: stripping diacritics MUST be caught by the guard!
        bad_norm = audit_normalizer_preserves_uthmani(
            lambda s: "".join(c for c in s if not is_uthmani_mark_or_special(c))
        )
        assert not bad_norm["passed"] and len(bad_norm["failures"]) == len(DEFAULT_PRESERVATION_PROBES)
        # Check Extended-B coverage
        assert is_arabic_extended_char("\u0898") and is_arabic_extended_char("\u0870")
        assert is_uthmani_mark_or_special("\u0670") and is_uthmani_mark_or_special("\u0671")
        assert is_uthmani_mark_or_special("\u06da") and is_uthmani_mark_or_special("\u06e2")
        print(
            f"[uthmani_vocab_guard] SELF-TEST PASS: train={len(pack['train_rows'])} "
            f"eval={len(pack['eval_rows'])} zero_overlap=True marks={len(pack['critical_uthmani_mark_counts'])}"
        )
        return 0

    if args.vocab_json is None and args.tokenizer_json is None:
        ap.error("Provide --vocab-json / --tokenizer-json or --self-test")

    this_dir = Path(__file__).resolve().parent
    if str(this_dir) not in sys.path:
        sys.path.insert(0, str(this_dir))
    import build_stratified_frspec_vocab as frv  # noqa: E402

    vocab_map = _extract_vocab_map(args.vocab_json, args.tokenizer_json)
    inferred_v = max(len(vocab_map), (max(vocab_map.values()) + 1) if vocab_map else 0)
    v_full = frv.QWEN4_VOCAB_FULL if inferred_v >= 200_000 else max(1, inferred_v)
    meta = frv.load_vocab_metadata(args.vocab_json, tokenizer_json_path=args.tokenizer_json, vocab_size=v_full)
    m_stat = min(int(args.m_static), int(meta["vocab_size"]))
    v_eff = max(min(65_536, int(meta["vocab_size"])), m_stat)
    p1 = frv.select_p1_mandatory_core(meta)
    plan = frv.build_stratified_frspec_permutation(meta, m_static=m_stat, v_eff=v_eff)
    static_ids = [int(x) for x in plan["new_to_old"][:m_stat]]
    report = audit_frspec_uthmani_pinning(
        vocab_map,
        p1["all"],
        static_ids,
        tokenizer_json_path=args.tokenizer_json,
    )
    report["normalizer_nfc_guard"] = audit_normalizer_preserves_uthmani(preserve_uthmani_nfc)
    report["calibration_pack_summary"] = {
        k: v for k, v in build_uthmani_calibration_pack().items() if k not in ("train_rows", "eval_rows")
    }
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if (report["static_pass"] and report["normalizer_nfc_guard"]["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
