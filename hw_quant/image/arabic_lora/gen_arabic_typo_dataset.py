#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""gen_arabic_typo_dataset.py — Deterministic Arabic Signage & Calligraphy Dataset Generator
for `Ming-Image-0.2-Design` Arabic Typography LoRA Training.

Key capabilities:
  1. Native HarfBuzz/FriBidi (`libraqm`) First — Zero Double-Reversal:
     Checks `PIL.features.check("raqm")`. When `True`, passes raw logical UTF-8 Arabic
     (`"طريق الملك فهد"`) directly with `direction="rtl", language="ar"` (ZERO manual
     reversal, ZERO Presentation Forms-B). Only falls back to the pure-Python Unicode
     Contextual Form Shaper + UAX#9 visual RTL BiDi when `libraqm` is unavailable (with
     an explicit loud warning).
  2. Separate Arabic Multi-Font + Dedicated Latin Bold Font & Zero-Tofu Gate:
     Resolves Arabic-capable fonts (`NotoSansArabic`, `Amiri`, `Cairo`, `Scheherazade`,
     `Tajawal`, `DejaVuSans`, `arialbd`, `tahomabd`, etc.) independently from a dedicated
     Latin bold font (`NotoSans-Bold`, `DejaVuSans-Bold`, `LiberationSans-Bold`, `arialbd`)
     so English subtitle lines NEVER render tofu boxes (`□□□□`). Enforces both TrueType
     `cmap` glyph lookup AND non-empty non-`.notdef` bitmap mask verification before
     saving any PNG!
  3. Six photorealistic scene templates (`highway_blue_sign`, `wood_cafe_sign`,
     `riyadh_street_sign`, `book_cover`, `ceramic_cup`, `modern_poster`) PLUS optional
     `--bg-dir` compositing onto real photorealistic background scenes with 4-corner
     perspective homography warp, ambient lighting harmonization, surface grain, and
     oversampled Eastern Arabic-Indic digits `٣–٩`.
  4. Emits PNG samples + exact `(image_path, prompt_en_ar, expected_arabic_text, ...)`
     metadata JSONL with deterministic FIPS 180-4 SHA-256 digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from PIL import features as pil_features


class MissingGlyphError(ValueError):
    """Raised when a font is missing a glyph (tofu / `.notdef` box detected) before saving."""


# =============================================================================
# 1. Pure-Python Unicode Arabic Contextual Shaping Table & BiDi Fallback
# =============================================================================

# Joining classes:
#   "U" = Non-joining (e.g. Hamza U+0621)
#   "R" = Right-joining only (joins to preceding left-joining char; never joins to next)
#   "D" = Dual-joining (joins on both right and left)
# Format: base_cp -> (joining_class, isolated, final, initial, medial)
ARABIC_SHAPING_TABLE: Dict[int, Tuple[str, int, int, Optional[int], Optional[int]]] = {
    0x0621: ("U", 0xFE80, 0xFE80, None, None),      # HAMZA ء
    0x0622: ("R", 0xFE81, 0xFE82, None, None),      # ALEF WITH MADDA آ
    0x0623: ("R", 0xFE83, 0xFE84, None, None),      # ALEF WITH HAMZA ABOVE أ
    0x0624: ("R", 0xFE85, 0xFE86, None, None),      # WAW WITH HAMZA ABOVE ؤ
    0x0625: ("R", 0xFE87, 0xFE88, None, None),      # ALEF WITH HAMZA BELOW إ
    0x0626: ("D", 0xFE89, 0xFE8A, 0xFE8B, 0xFE8C),  # YEH WITH HAMZA ABOVE ئ
    0x0627: ("R", 0xFE8D, 0xFE8E, None, None),      # ALEF ا
    0x0628: ("D", 0xFE8F, 0xFE90, 0xFE91, 0xFE92),  # BEH ب
    0x0629: ("R", 0xFE93, 0xFE94, None, None),      # TEH MARBUTA ة
    0x062A: ("D", 0xFE95, 0xFE96, 0xFE97, 0xFE98),  # TEH ت
    0x062B: ("D", 0xFE99, 0xFE9A, 0xFE9B, 0xFE9C),  # THEH ث
    0x062C: ("D", 0xFE9D, 0xFE9E, 0xFE9F, 0xFEA0),  # JEEM ج
    0x062D: ("D", 0xFEA1, 0xFEA2, 0xFEA3, 0xFEA4),  # HAH ح
    0x062E: ("D", 0xFEA5, 0xFEA6, 0xFEA7, 0xFEA8),  # KHAH خ
    0x062F: ("R", 0xFEA9, 0xFEAA, None, None),      # DAL د
    0x0630: ("R", 0xFEAB, 0xFEAC, None, None),      # THAL ذ
    0x0631: ("R", 0xFEAD, 0xFEAE, None, None),      # REH ر
    0x0632: ("R", 0xFEAF, 0xFEB0, None, None),      # ZAIN ز
    0x0633: ("D", 0xFEB1, 0xFEB2, 0xFEB3, 0xFEB4),  # SEEN س
    0x0634: ("D", 0xFEB5, 0xFEB6, 0xFEB7, 0xFEB8),  # SHEEN ش
    0x0635: ("D", 0xFEB9, 0xFEBA, 0xFEBB, 0xFEBC),  # SAD ص
    0x0636: ("D", 0xFEBD, 0xFEBE, 0xFEBF, 0xFEC0),  # DAD ض
    0x0637: ("D", 0xFEC1, 0xFEC2, 0xFEC3, 0xFEC4),  # TAH ط
    0x0638: ("D", 0xFEC5, 0xFEC6, 0xFEC7, 0xFEC8),  # ZAH ظ
    0x0639: ("D", 0xFEC9, 0xFECA, 0xFECB, 0xFECC),  # AIN ع
    0x063A: ("D", 0xFECD, 0xFECE, 0xFECF, 0xFED0),  # GHAIN غ
    0x0640: ("D", 0x0640, 0x0640, 0x0640, 0x0640),  # TATWEEL ـ (connects both sides)
    0x0641: ("D", 0xFED1, 0xFED2, 0xFED3, 0xFED4),  # FEH ف
    0x0642: ("D", 0xFED5, 0xFED6, 0xFED7, 0xFED8),  # QAF ق
    0x0643: ("D", 0xFED9, 0xFEDA, 0xFEDB, 0xFEDC),  # KAF ك
    0x0644: ("D", 0xFEDD, 0xFEDE, 0xFEDF, 0xFEE0),  # LAM ل
    0x0645: ("D", 0xFEE1, 0xFEE2, 0xFEE3, 0xFEE4),  # MEEM م
    0x0646: ("D", 0xFEE5, 0xFEE6, 0xFEE7, 0xFEE8),  # NOON ن
    0x0647: ("D", 0xFEE9, 0xFEEA, 0xFEEB, 0xFEEC),  # HEH ه
    0x0648: ("R", 0xFEED, 0xFEEE, None, None),      # WAW و
    0x0649: ("R", 0xFEEF, 0xFEF0, None, None),      # ALEF MAKSURA ى
    0x064A: ("D", 0xFEF1, 0xFEF2, 0xFEF3, 0xFEF4),  # YEH ي
    0x0671: ("R", 0xFB50, 0xFB51, None, None),      # ALEF WASLA ٱ
}

# Mandatory Lam + Alef ligatures: alef_cp -> (isolated_lig, final_lig)
LAM_ALEF_LIGATURES: Dict[int, Tuple[int, int]] = {
    0x0622: (0xFEF5, 0xFEF6),  # لآ -> ﻵ / ﻶ
    0x0623: (0xFEF7, 0xFEF8),  # لأ -> ﻷ / ﻸ
    0x0625: (0xFEF9, 0xFEFA),  # لإ -> ﻹ / ﻺ
    0x0627: (0xFEFB, 0xFEFC),  # لا -> لا / ﻼ
}

_RAQM_FALLBACK_WARNED = False


def has_pil_raqm() -> bool:
    """Return True when Pillow was compiled with HarfBuzz + FriBidi (`libraqm`)."""
    try:
        return bool(pil_features.check("raqm"))
    except Exception:
        return False


def is_arabic_diacritic(ch: str) -> bool:
    cp = ord(ch)
    return (0x064B <= cp <= 0x065F) or cp == 0x0670 or (0x06D6 <= cp <= 0x06ED)


def is_arabic_presentation_form(ch: str) -> bool:
    cp = ord(ch)
    return (0xFB50 <= cp <= 0xFDFF) or (0xFE70 <= cp <= 0xFEFF)


def is_arabic_letter(ch: str) -> bool:
    cp = ord(ch)
    return (cp in ARABIC_SHAPING_TABLE) or is_arabic_presentation_form(ch)


def is_eastern_digit(ch: str) -> bool:
    cp = ord(ch)
    return (0x0660 <= cp <= 0x0669) or (0x06F0 <= cp <= 0x06F9)


def is_western_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _joins_left(cp: int) -> bool:
    entry = ARABIC_SHAPING_TABLE.get(cp)
    return entry is not None and entry[0] == "D"


def _joins_right(cp: int) -> bool:
    entry = ARABIC_SHAPING_TABLE.get(cp)
    return entry is not None and entry[0] in ("D", "R")


def shape_arabic_logical(text: str) -> str:
    """Shape logical Arabic text into exact Unicode Presentation Forms-B + mandatory Lam-Alef ligatures.

    Used ONLY when `PIL.features.check("raqm")` is `False` (never passed to HarfBuzz/raqm!).
    Output remains in LOGICAL order; call `arabic_visual_order()` for non-raqm bitmap rendering.
    """
    if not text:
        return ""

    tokens: List[Tuple[str, int, Optional[Tuple[int, int]], str]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        cp = ord(ch)
        if cp == 0x0644:  # LAM ل
            j = i + 1
            diac = []
            while j < n and is_arabic_diacritic(text[j]):
                diac.append(text[j])
                j += 1
            if j < n and ord(text[j]) in LAM_ALEF_LIGATURES:
                lig_iso, lig_fin = LAM_ALEF_LIGATURES[ord(text[j])]
                j += 1
                while j < n and is_arabic_diacritic(text[j]):
                    diac.append(text[j])
                    j += 1
                tokens.append(("LIG", 0x0627, (lig_iso, lig_fin), "".join(diac)))
                i = j
                continue
        if is_arabic_diacritic(ch):
            if tokens:
                k0, b0, l0, d0 = tokens[-1]
                tokens[-1] = (k0, b0, l0, d0 + ch)
            else:
                tokens.append(("RAW", cp, None, ""))
            i += 1
            continue
        if cp in ARABIC_SHAPING_TABLE:
            tokens.append(("AR", cp, None, ""))
        else:
            tokens.append(("RAW", cp, None, ""))
        i += 1

    out_chars: List[str] = []
    m = len(tokens)
    for idx, (kind, cp, lig_pair, diac) in enumerate(tokens):
        if kind == "RAW":
            out_chars.append(chr(cp))
            if diac:
                out_chars.append(diac)
            continue

        prev_joins_left = False
        if idx > 0:
            pk, pcp, _, _ = tokens[idx - 1]
            if pk == "AR" and _joins_left(pcp):
                prev_joins_left = True

        next_joins_right = False
        if idx + 1 < m:
            nk, ncp, _, _ = tokens[idx + 1]
            if nk == "LIG":
                next_joins_right = True
            elif nk == "AR" and _joins_right(ncp):
                next_joins_right = True

        if kind == "LIG":
            assert lig_pair is not None
            shaped_cp = lig_pair[1] if prev_joins_left else lig_pair[0]
            out_chars.append(chr(shaped_cp))
            if diac:
                out_chars.append(diac)
            continue

        jclass, iso_cp, fin_cp, init_cp, med_cp = ARABIC_SHAPING_TABLE[cp]
        if jclass == "U":
            shaped_cp = iso_cp
        elif jclass == "R":
            shaped_cp = fin_cp if prev_joins_left else iso_cp
        else:
            if prev_joins_left and next_joins_right and med_cp is not None:
                shaped_cp = med_cp
            elif prev_joins_left:
                shaped_cp = fin_cp
            elif next_joins_right and init_cp is not None:
                shaped_cp = init_cp
            else:
                shaped_cp = iso_cp
        out_chars.append(chr(shaped_cp))
        if diac:
            out_chars.append(diac)

    return "".join(out_chars)


def _bidi_char_dir(ch: str) -> str:
    if is_arabic_letter(ch) or is_arabic_diacritic(ch):
        return "R"
    if is_eastern_digit(ch) or is_western_digit(ch):
        return "N"
    if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
        return "L"
    return "W"


def arabic_visual_order(text: str) -> str:
    """Shape Arabic letters AND reorder into visual left-to-right order for non-raqm bitmap drawing.

    WARNING: ONLY call this when `PIL.features.check("raqm") == False`! Calling this when
    HarfBuzz/FriBidi (`raqm`) is enabled causes double-reversal into backwards gibberish.
    """
    shaped = shape_arabic_logical(text)
    if not shaped:
        return ""

    clusters: List[str] = []
    for ch in shaped:
        if is_arabic_diacritic(ch) and clusters:
            clusters[-1] += ch
        else:
            clusters.append(ch)

    base_dir = "L"
    for cl in clusters:
        d = _bidi_char_dir(cl[0])
        if d in ("R", "L"):
            base_dir = d
            break

    if base_dir == "L" and not any(_bidi_char_dir(cl[0]) == "R" for cl in clusters):
        return shaped

    runs: List[Tuple[str, List[str]]] = []
    for cl in clusters:
        d = _bidi_char_dir(cl[0])
        if d == "W" and cl in (".", ",", "/", "-", ":") and runs and runs[-1][0] == "N":
            runs[-1][1].append(cl)
            continue
        if runs and runs[-1][0] == d:
            runs[-1][1].append(cl)
        else:
            runs.append((d, [cl]))

    fixed_runs: List[Tuple[str, List[str]]] = []
    for rdir, rcls in runs:
        if rdir == "N" and len(rcls) > 1 and _bidi_char_dir(rcls[-1][0]) == "W":
            fixed_runs.append(("N", rcls[:-1]))
            fixed_runs.append(("W", [rcls[-1]]))
        else:
            fixed_runs.append((rdir, rcls))
    runs = fixed_runs

    merged: List[Tuple[str, List[str]]] = []
    idx = 0
    while idx < len(runs):
        rdir, rcls = runs[idx]
        if rdir == "L":
            acc = list(rcls)
            while (
                idx + 2 < len(runs)
                and runs[idx + 1][0] == "W"
                and runs[idx + 2][0] in ("L", "N")
            ):
                acc.extend(runs[idx + 1][1])
                acc.extend(runs[idx + 2][1])
                idx += 2
            merged.append(("L", acc))
        else:
            merged.append((rdir, rcls))
        idx += 1
    runs = merged

    mirror_map = {"(": ")", ")": "(", "[": "]", "]": "[", "{": "}", "}": "{"}

    def _render_run(rdir: str, rcls: List[str]) -> str:
        if rdir == "R":
            return "".join(reversed(rcls))
        if rdir == "W" and base_dir == "R":
            return "".join(mirror_map.get(c, c) for c in reversed(rcls))
        return "".join(rcls)

    if base_dir == "R":
        return "".join(_render_run(rd, rc) for rd, rc in reversed(runs))
    return "".join(_render_run(rd, rc) for rd, rc in runs)


def prepare_arabic_draw_spec(
    arabic_text: str,
    *,
    use_raqm: Optional[bool] = None,
    warn_on_fallback: bool = True,
) -> Tuple[str, Dict[str, Any], str]:
    """Select exact text payload + Pillow draw kwargs without double-reversing Arabic (#1468).

    Returns `(draw_text, pil_text_kwargs, shaper_backend)`:
      - When `raqm` is True (HarfBuzz + FriBidi built into Pillow): passes RAW logical UTF-8
        (`"طريق الملك فهد"`) directly with `{"direction": "rtl", "language": "ar"}` — ZERO
        Presentation Forms, ZERO manual BiDi reversal!
      - When `raqm` is False: warns loudly and falls back to `arabic_visual_order(arabic_text)`
        with `{}`.
    """
    global _RAQM_FALLBACK_WARNED
    eff_raqm = has_pil_raqm() if use_raqm is None else bool(use_raqm)
    if eff_raqm:
        return arabic_text, {"direction": "rtl", "language": "ar"}, "raqm_harfbuzz_logical_utf8"

    if warn_on_fallback and not _RAQM_FALLBACK_WARNED:
        _RAQM_FALLBACK_WARNED = True
        msg = (
            "[WARN] PIL libraqm (HarfBuzz/FriBidi) is NOT enabled in this Pillow build; "
            "falling back to pure-Python Presentation Forms-B + manual RTL BiDi. "
            "Install Pillow with libraqm on Linux/GPU hosts for native HarfBuzz shaping."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        print(msg, file=sys.stderr)
    return arabic_visual_order(arabic_text), {}, "manual_presentation_forms_fallback"


# =============================================================================
# 2. Pure-Python TrueType `cmap` Parser, Multi-Font Discovery & Zero-Tofu Gate
# =============================================================================

_CMAP_CACHE: Dict[str, FrozenSet[int]] = {}


def load_ttf_cmap_codepoints(font_path: Path) -> Optional[FrozenSet[int]]:
    """Parse TrueType/OpenType `cmap` (format 4 & 12) in pure Python -> set of supported codepoints.

    Only codepoints mapping to `glyph_id != 0` (non-`.notdef`) are included.
    Returns `None` if `font_path` is not a readable standalone SFNT `.ttf`/`.otf` file.
    """
    key = str(font_path.resolve())
    if key in _CMAP_CACHE:
        return _CMAP_CACHE[key]
    try:
        raw = font_path.read_bytes()
    except OSError:
        return None
    if len(raw) < 12:
        return None
    sfnt_tag = raw[:4]
    if sfnt_tag not in (b"\x00\x01\x00\x00", b"OTTO", b"true"):
        return None

    num_tables = struct.unpack_from(">H", raw, 4)[0]
    cmap_off = None
    for i in range(num_tables):
        rec_off = 12 + i * 16
        if rec_off + 16 > len(raw):
            break
        tag, _csum, offset, _length = struct.unpack_from(">4sIII", raw, rec_off)
        if tag == b"cmap":
            cmap_off = offset
            break
    if cmap_off is None or cmap_off + 4 > len(raw):
        return None

    _ver, num_sub = struct.unpack_from(">HH", raw, cmap_off)
    subtables: List[Tuple[int, int, int]] = []
    for i in range(num_sub):
        soff = cmap_off + 4 + i * 8
        if soff + 8 > len(raw):
            break
        pid, eid, rel_off = struct.unpack_from(">HHI", raw, soff)
        subtables.append((pid, eid, cmap_off + rel_off))

    cps: set = set()
    # Prefer Unicode / Windows Unicode subtables (platform 0 or 3)
    for pid, eid, off in subtables:
        if pid not in (0, 3) or off + 4 > len(raw):
            continue
        fmt = struct.unpack_from(">H", raw, off)[0]
        if fmt == 4 and off + 14 <= len(raw):
            seg_count = struct.unpack_from(">H", raw, off + 6)[0] // 2
            end_arr = off + 14
            start_arr = end_arr + 2 * seg_count + 2
            delta_arr = start_arr + 2 * seg_count
            range_arr = delta_arr + 2 * seg_count
            if range_arr + 2 * seg_count > len(raw):
                continue
            for s in range(seg_count):
                end_c = struct.unpack_from(">H", raw, end_arr + 2 * s)[0]
                start_c = struct.unpack_from(">H", raw, start_arr + 2 * s)[0]
                if start_c == 0xFFFF and end_c == 0xFFFF:
                    continue
                id_delta = struct.unpack_from(">h", raw, delta_arr + 2 * s)[0]
                id_roff = struct.unpack_from(">H", raw, range_arr + 2 * s)[0]
                for cp in range(start_c, end_c + 1):
                    if id_roff == 0:
                        gid = (cp + id_delta) & 0xFFFF
                    else:
                        g_pos = (range_arr + 2 * s) + id_roff + 2 * (cp - start_c)
                        if g_pos + 2 > len(raw):
                            continue
                        gid = struct.unpack_from(">H", raw, g_pos)[0]
                        if gid != 0:
                            gid = (gid + id_delta) & 0xFFFF
                    if gid != 0:
                        cps.add(cp)
        elif fmt == 12 and off + 16 <= len(raw):
            n_groups = struct.unpack_from(">I", raw, off + 12)[0]
            g_off = off + 16
            for g in range(n_groups):
                pos = g_off + g * 12
                if pos + 12 > len(raw):
                    break
                start_c, end_c, start_gid = struct.unpack_from(">III", raw, pos)
                for cp in range(start_c, end_c + 1):
                    gid = start_gid + (cp - start_c)
                    if gid != 0:
                        cps.add(cp)

    frozen = frozenset(cps)
    _CMAP_CACHE[key] = frozen
    return frozen


def verify_font_glyphs_no_tofu(
    font: ImageFont.ImageFont,
    text: str,
    *,
    font_path: Optional[Path] = None,
    label: str = "",
) -> None:
    """Fail-closed zero-tofu gate: asserts EVERY non-space char renders a real non-`.notdef` glyph.

    Checks:
      1. TrueType `cmap` table membership (`glyph_id != 0`) whenever `font_path` is a `.ttf`/`.otf`.
      2. `font.getmask(ch).getbbox() is not None` for every non-space, non-combining character.
      3. Rendered mask does NOT match the font's `.notdef` tofu box (`font.getmask("\\uFFFF")`).
    """
    cmap: Optional[FrozenSet[int]] = None
    if font_path is not None and font_path.is_file():
        cmap = load_ttf_cmap_codepoints(font_path)
    elif hasattr(font, "path") and isinstance(getattr(font, "path"), str):
        p = Path(getattr(font, "path"))
        if p.is_file():
            cmap = load_ttf_cmap_codepoints(p)

    # Probe font's `.notdef` tofu glyph bitmap once (FreeType renders tofu box for U+FFFF)
    notdef_bytes: Optional[bytes] = None
    try:
        nd_mask = font.getmask("\uFFFF")
        if nd_mask.getbbox() is not None:
            notdef_bytes = bytes(nd_mask)
    except Exception:
        notdef_bytes = None

    missing: List[str] = []
    seen: set = set()
    for ch in text:
        if ch.isspace() or ch in seen:
            continue
        seen.add(ch)
        cp = ord(ch)

        if cmap is not None and cp not in cmap:
            missing.append(f"U+{cp:04X}({ch!r})")
            continue

        # Combining diacritics can have zero advance / empty standalone mask in some fonts
        if is_arabic_diacritic(ch):
            continue

        try:
            mask = font.getmask(ch)
            bbox = mask.getbbox()
        except Exception:
            bbox = None
        if bbox is None:
            missing.append(f"U+{cp:04X}({ch!r}:empty_mask)")
            continue
        if notdef_bytes is not None and bytes(mask) == notdef_bytes:
            missing.append(f"U+{cp:04X}({ch!r}:tofu_notdef)")

    if missing:
        fname = font_path.name if font_path is not None else getattr(font, "path", "PIL_font")
        raise MissingGlyphError(
            f"Zero-tofu gate REJECTED font {fname!r} for {label or 'text'} — missing/tofu glyphs: "
            f"{', '.join(missing[:12])}"
        )


_ARABIC_FONT_CANDIDATES: Tuple[str, ...] = (
    # Linux / WS1 / Colab high-quality multi-font Arabic pool
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoKufiArabic-Bold.ttf",
    "/usr/share/fonts/truetype/cairo/Cairo-Bold.ttf",
    "/usr/share/fonts/truetype/tajawal/Tajawal-Bold.ttf",
    "/usr/share/fonts/truetype/amiri/Amiri-Bold.ttf",
    "/usr/share/fonts/truetype/scheherazade/ScheherazadeNew-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    # Windows Arabic-capable fonts
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/tahomabd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "C:/Windows/Fonts/andlso.ttf",
    "C:/Windows/Fonts/arabtype.ttf",
)

_LATIN_FONT_CANDIDATES: Tuple[str, ...] = (
    # Dedicated Latin bold fonts (NEVER Arabic-only fonts like NotoSansArabic!)
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "C:/Windows/Fonts/arial.ttf",
)

_ARABIC_PROBE_LOGICAL = "طريق الملك فهد قهوة عربية الرياض هارموني ٠١٢٣٤٥٦٧٨٩ 0123456789 لا"
_LATIN_PROBE_TEXT = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def _font_supports_text(font_path: Path, text: str) -> bool:
    try:
        font = ImageFont.truetype(str(font_path), size=28)
        verify_font_glyphs_no_tofu(font, text, font_path=font_path)
        return True
    except Exception:
        return False


def discover_arabic_fonts(
    font_override: Optional[Path] = None,
    *,
    use_raqm: Optional[bool] = None,
) -> List[Path]:
    """Return all installed Arabic-capable fonts passing zero-tofu check on Arabic + Eastern digits."""
    probe_text, _, _ = prepare_arabic_draw_spec(_ARABIC_PROBE_LOGICAL, use_raqm=use_raqm, warn_on_fallback=False)
    if font_override is not None:
        if not font_override.is_file():
            raise FileNotFoundError(f"Requested Arabic font not found: {font_override}")
        return [font_override]

    found: List[Path] = []
    seen: set = set()
    for cand in _ARABIC_FONT_CANDIDATES:
        p = Path(cand)
        if not p.is_file():
            continue
        rp = str(p.resolve())
        if rp in seen:
            continue
        if _font_supports_text(p, probe_text):
            seen.add(rp)
            found.append(p)
    return found


def discover_arabic_font(font_override: Optional[Path] = None, *, use_raqm: Optional[bool] = None) -> Optional[Path]:
    """Return primary Arabic-capable TrueType font (backward-compatible helper)."""
    fonts = discover_arabic_fonts(font_override, use_raqm=use_raqm)
    return fonts[0] if fonts else None


def discover_latin_font(latin_font_override: Optional[Path] = None) -> Optional[Path]:
    """Find a dedicated Latin bold font passing zero-tofu check on A-Z, a-z, 0-9."""
    if latin_font_override is not None:
        if not latin_font_override.is_file():
            raise FileNotFoundError(f"Requested Latin font not found: {latin_font_override}")
        return latin_font_override
    for cand in _LATIN_FONT_CANDIDATES:
        p = Path(cand)
        if p.is_file() and _font_supports_text(p, _LATIN_PROBE_TEXT):
            return p
    return None


def _load_font(font_path: Optional[Path], size: int) -> ImageFont.ImageFont:
    if font_path is not None and font_path.is_file():
        return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


# =============================================================================
# 3. Curated Arabic Signage, Calligraphy & Oversampled Eastern-Digit Corpus
# =============================================================================

SCENE_TYPES: Tuple[str, ...] = (
    "highway_blue_sign",
    "wood_cafe_sign",
    "riyadh_street_sign",
    "book_cover",
    "ceramic_cup",
    "modern_poster",
)

# Each entry: (arabic_text, optional_english_text, scene_type)
# Explicitly includes canonical signage targets + oversampled Eastern digits ٣-٩!
CANONICAL_CORPUS: Tuple[Tuple[str, str, str], ...] = (
    ("طريق الملك فهد", "King Fahd Rd", "highway_blue_sign"),
    ("قهوة عربية", "Arabic Coffee", "wood_cafe_sign"),
    ("الرياض ٢٠٢٦", "Riyadh 2026", "riyadh_street_sign"),
    ("هارموني", "Harmony", "modern_poster"),
    ("٠١٢٣٤٥٦٧٨٩", "", "modern_poster"),
    ("0123456789", "", "modern_poster"),
    ("مخرج ٣٥ الرياض", "Exit 35 Riyadh", "highway_blue_sign"),
    ("طريق الملك سلمان ٤٨", "King Salman Rd 48", "highway_blue_sign"),
    ("مخرج ٦٧ جدة", "Exit 67 Jeddah", "highway_blue_sign"),
    ("المطار الدولي ٨٩", "Int Airport 89", "highway_blue_sign"),
    ("مقهى الدرعية", "Diriyah Cafe", "wood_cafe_sign"),
    ("قهوة سعودية ٣٥ ريال", "", "wood_cafe_sign"),
    ("شاي كرك ٤٩ ريال", "", "wood_cafe_sign"),
    ("محمصة الأصالة", "", "wood_cafe_sign"),
    ("شارع التحلية", "Tahlia St", "riyadh_street_sign"),
    ("حي العليا ١٤٤٧", "", "riyadh_street_sign"),
    ("طريق العروبة ٥٦", "", "riyadh_street_sign"),
    ("جادة النخيل ٧٨", "", "riyadh_street_sign"),
    ("تاريخ العلوم العربية", "", "book_cover"),
    ("ديوان السلام والوفاء", "", "book_cover"),
    ("موسوعة الخط العربي ١٤٤٧", "", "book_cover"),
    ("الأندلس ٣٤٥", "", "book_cover"),
    ("قهوة الصباح", "", "ceramic_cup"),
    ("أهلا وسهلا", "", "ceramic_cup"),
    ("الرياض ٣٧", "", "ceramic_cup"),
    ("كرم الضيافة ٦٨", "", "ceramic_cup"),
    ("معرض الرياض للكتاب ٢٠٢٦", "Riyadh Book Fair 2026", "modern_poster"),
    ("مؤتمر الذكاء الاصطناعي ١٤٤٧", "", "modern_poster"),
    ("إصدار ٣٤٥٦٧٨٩", "", "modern_poster"),
    ("سلام وأمان", "", "book_cover"),
    ("لا إله إلا الله", "", "book_cover"),
    ("الإبداع بلا حدود", "", "modern_poster"),
)

_PROMPT_TEMPLATES: Dict[str, str] = {
    "highway_blue_sign": (
        'A crisp photorealistic photograph of a Saudi blue metallic highway overhead sign against a bright sky, '
        'displaying clear white Arabic lettering reading "{ar}"{en_clause}, sharp focus, natural daylight.'
    ),
    "wood_cafe_sign": (
        'A warm photorealistic close-up photograph of a handcrafted wooden cafe signboard with warm lighting, '
        'carved ivory Arabic typography reading "{ar}"{en_clause}, shallow depth of field, natural wood grain.'
    ),
    "riyadh_street_sign": (
        'A photorealistic photograph of a Riyadh municipal enamel street nameplate mounted on a sandstone wall, '
        'crisp Arabic lettering reading "{ar}"{en_clause}, realistic shadows and daylight.'
    ),
    "book_cover": (
        'A photorealistic studio photograph of a luxury hardcover Arabic book resting on a wooden desk, '
        'embossed gold Arabic calligraphy title reading "{ar}"{en_clause}, cloth texture, soft side lighting.'
    ),
    "ceramic_cup": (
        'A photorealistic close-up photograph of an artisan ceramic coffee cup on a cafe table, '
        'clean printed Arabic calligraphy on the cup reading "{ar}"{en_clause}, warm morning light.'
    ),
    "modern_poster": (
        'A photorealistic photograph of a framed modern graphic design poster on a gallery wall, '
        'bold legible Arabic typography reading "{ar}"{en_clause}, subtle paper texture, gallery lighting.'
    ),
}


# =============================================================================
# 4. 4-Corner Perspective Homography, Real `--bg-dir` Compositing & Renderer
# =============================================================================

def solve_perspective_coeffs(
    src_quad: Sequence[Tuple[float, float]],
    dst_quad: Sequence[Tuple[float, float]],
) -> Tuple[float, ...]:
    """Solve exact 8-parameter projective homography mapping `dst -> src` for `PIL.Image.transform`."""
    mat = []
    rhs = []
    for (sx, sy), (dx, dy) in zip(src_quad, dst_quad):
        mat.append([dx, dy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sx * dy])
        rhs.append(sx)
        mat.append([0.0, 0.0, 0.0, dx, dy, 1.0, -sy * dx, -sy * dy])
        rhs.append(sy)
    a = np.asarray(mat, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    sol = np.linalg.solve(a, b)
    return tuple(float(x) for x in sol)


def _scene_palette(scene_type: str, rng: np.random.Generator) -> Dict[str, Tuple[int, int, int]]:
    j = int(rng.integers(-10, 11))

    def _clip(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
        return (
            max(0, min(255, rgb[0] + j)),
            max(0, min(255, rgb[1] + j)),
            max(0, min(255, rgb[2] + j)),
        )

    palettes = {
        "highway_blue_sign": {
            "bg_top": _clip((120, 175, 225)),
            "bg_bot": _clip((205, 225, 240)),
            "panel": _clip((13, 79, 139)),
            "border": (244, 246, 250),
            "ink": (250, 252, 255),
            "shadow": (6, 36, 68),
        },
        "wood_cafe_sign": {
            "bg_top": _clip((72, 54, 42)),
            "bg_bot": _clip((46, 34, 26)),
            "panel": _clip((98, 62, 36)),
            "border": _clip((194, 152, 98)),
            "ink": (248, 236, 210),
            "shadow": (44, 24, 12),
        },
        "riyadh_street_sign": {
            "bg_top": _clip((214, 198, 172)),
            "bg_bot": _clip((188, 170, 144)),
            "panel": _clip((12, 92, 66)),
            "border": (238, 240, 236),
            "ink": (252, 252, 248),
            "shadow": (6, 46, 32),
        },
        "book_cover": {
            "bg_top": _clip((88, 66, 48)),
            "bg_bot": _clip((58, 42, 30)),
            "panel": _clip((32, 48, 76)),
            "border": (218, 184, 108),
            "ink": (236, 206, 132),
            "shadow": (14, 22, 38),
        },
        "ceramic_cup": {
            "bg_top": _clip((164, 138, 114)),
            "bg_bot": _clip((122, 98, 78)),
            "panel": _clip((236, 228, 214)),
            "border": _clip((178, 146, 104)),
            "ink": (44, 28, 20),
            "shadow": (196, 186, 170),
        },
        "modern_poster": {
            "bg_top": _clip((224, 222, 218)),
            "bg_bot": _clip((198, 196, 192)),
            "panel": _clip((246, 244, 238)),
            "border": (32, 38, 48),
            "ink": (22, 28, 38),
            "shadow": (200, 198, 192),
        },
    }
    return palettes[scene_type]


def _load_real_bg_canvas(bg_image_path: Path, resolution: int) -> Image.Image:
    """Aspect-preserving center-crop + Lanczos resize of a real background photo (zero stretching)."""
    with Image.open(bg_image_path) as im:
        rgb = im.convert("RGB")
        iw, ih = rgb.size
        side = min(iw, ih)
        left = (iw - side) // 2
        top = (ih - side) // 2
        cropped = rgb.crop((left, top, left + side, top + side))
        return cropped.resize((resolution, resolution), resample=Image.Resampling.LANCZOS)


def discover_bg_images(bg_dir: Optional[Path]) -> List[Path]:
    if bg_dir is None:
        return []
    if not bg_dir.is_dir():
        raise FileNotFoundError(f"--bg-dir directory not found: {bg_dir}")
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted(p for p in bg_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)


def render_arabic_typography_sample(
    *,
    arabic_text: str,
    english_text: str,
    scene_type: str,
    resolution: int,
    seed: int,
    font_path: Optional[Path] = None,
    latin_font_path: Optional[Path] = None,
    bg_image_path: Optional[Path] = None,
    use_raqm: Optional[bool] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Render a deterministic photorealistic Arabic signage sample with zero-tofu & pixel verification gates."""
    rng = np.random.default_rng(seed)
    pal = _scene_palette(scene_type, rng)
    w = h = int(resolution)

    # 1. Background: real photorealistic photo (`--bg-dir`) OR synthesized scene backdrop
    if bg_image_path is not None and bg_image_path.is_file():
        canvas = _load_real_bg_canvas(bg_image_path, resolution)
        bg_mean_rgb = np.asarray(canvas, dtype=np.float32).mean(axis=(0, 1))
        ambient_tint = np.clip(bg_mean_rgb / np.maximum(bg_mean_rgb.mean(), 1.0), 0.90, 1.10)
    else:
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        bg_top = np.asarray(pal["bg_top"], dtype=np.float32)
        bg_bot = np.asarray(pal["bg_bot"], dtype=np.float32)
        bg_arr = bg_top[None, None, :] * (1.0 - yy[:, :, None]) + bg_bot[None, None, :] * yy[:, :, None]
        bg_arr = bg_arr + rng.normal(0.0, 2.5, size=(h, w, 3)).astype(np.float32)
        canvas = Image.fromarray(np.clip(bg_arr, 0, 255).astype(np.uint8), mode="RGB")
        ambient_tint = np.ones(3, dtype=np.float32)

    # 2. Build planar sign / cover / poster surface in canonical coordinates
    pw = int(w * 0.78)
    ph = int(h * (0.72 if scene_type in ("book_cover", "modern_poster") else 0.44))
    panel_arr = np.full((ph, pw, 3), pal["panel"], dtype=np.float32)
    if scene_type == "wood_cafe_sign":
        xg = np.linspace(0.0, 6.0 * math.pi, ph, dtype=np.float32)[:, None]
        grain = 7.0 * np.sin(xg + rng.uniform(0.0, 6.28)) + 3.0 * np.sin(2.7 * xg)
        panel_arr += grain[:, :, None]
    elif scene_type == "ceramic_cup":
        cx = np.linspace(-1.0, 1.0, pw, dtype=np.float32)[None, :]
        cyl = -22.0 * (cx ** 2) + 8.0 * np.exp(-((cx + 0.3) ** 2) / 0.12)
        panel_arr += cyl[:, :, None]
    panel_arr = panel_arr * ambient_tint[None, None, :]
    panel_arr += rng.normal(0.0, 1.8, size=(ph, pw, 3)).astype(np.float32)
    panel = Image.fromarray(np.clip(panel_arr, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(panel)

    bw = max(3, w // 128)
    pad_b = max(6, w // 64)
    draw.rounded_rectangle(
        [pad_b, pad_b, pw - pad_b - 1, ph - pad_b - 1],
        radius=max(8, w // 48),
        outline=pal["border"] + (255,),
        width=bw,
    )

    # 3. Prepare Arabic draw payload (raqm logical UTF-8 vs manual fallback — NEVER double-reversed!)
    ar_draw_text, ar_draw_kwargs, shaper_backend = prepare_arabic_draw_spec(arabic_text, use_raqm=use_raqm)
    max_tw = int(pw * 0.84)
    font_size = max(18, int(ph * (0.28 if english_text else 0.36)))
    ar_font = _load_font(font_path, font_size)
    # Fail-closed zero-tofu check on Arabic line BEFORE rendering!
    verify_font_glyphs_no_tofu(ar_font, ar_draw_text, font_path=font_path, label="arabic_line")

    while font_size > 14:
        bbox = draw.textbbox((0, 0), ar_draw_text, font=ar_font, **ar_draw_kwargs)
        if (bbox[2] - bbox[0]) <= max_tw:
            break
        font_size -= 2
        ar_font = _load_font(font_path, font_size)

    ab = draw.textbbox((0, 0), ar_draw_text, font=ar_font, **ar_draw_kwargs)
    aw, ah = ab[2] - ab[0], ab[3] - ab[1]
    ax = (pw - aw) // 2 - ab[0]
    ay = int(ph * (0.28 if english_text else 0.50)) - ah // 2 - ab[1]

    # Render Arabic line onto dedicated overlay to assert non-empty ink pixels!
    ar_layer = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    ar_draw = ImageDraw.Draw(ar_layer)
    sh_off = max(1, font_size // 22)
    ar_draw.text((ax + sh_off, ay + sh_off), ar_draw_text, font=ar_font, fill=pal["shadow"] + (210,), **ar_draw_kwargs)
    ar_draw.text((ax, ay), ar_draw_text, font=ar_font, fill=pal["ink"] + (255,), **ar_draw_kwargs)
    ar_ink_pixels = int(np.count_nonzero(np.asarray(ar_layer)[:, :, 3] > 32))
    if ar_ink_pixels < 16:
        raise MissingGlyphError(f"Arabic line rendered empty/invisible ({ar_ink_pixels} px) for {arabic_text!r}")
    panel.alpha_composite(ar_layer)

    # 4. Dedicated Latin bold font for English subtitle line (ZERO tofu boxes on Latin!)
    en_ink_pixels = 0
    en_font_used = None
    if english_text:
        eff_latin_font_path = latin_font_path or discover_latin_font()
        en_size = max(14, int(font_size * 0.62))
        en_font = _load_font(eff_latin_font_path, en_size)
        verify_font_glyphs_no_tofu(en_font, english_text, font_path=eff_latin_font_path, label="english_subtitle")
        while en_size > 12:
            eb = draw.textbbox((0, 0), english_text, font=en_font)
            if (eb[2] - eb[0]) <= max_tw:
                break
            en_size -= 2
            en_font = _load_font(eff_latin_font_path, en_size)
        eb = draw.textbbox((0, 0), english_text, font=en_font)
        ew, eh = eb[2] - eb[0], eb[3] - eb[1]
        ex = (pw - ew) // 2 - eb[0]
        ey = int(ph * 0.72) - eh // 2 - eb[1]

        en_layer = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        en_draw = ImageDraw.Draw(en_layer)
        en_draw.text((ex + 1, ey + 1), english_text, font=en_font, fill=pal["shadow"] + (190,))
        en_draw.text((ex, ey), english_text, font=en_font, fill=pal["ink"] + (245,))
        en_ink_pixels = int(np.count_nonzero(np.asarray(en_layer)[:, :, 3] > 32))
        if en_ink_pixels < 16:
            raise MissingGlyphError(f"English subtitle rendered empty ({en_ink_pixels} px) for {english_text!r}")
        panel.alpha_composite(en_layer)
        en_font_used = eff_latin_font_path.name if eff_latin_font_path is not None else "PIL_default"

    # 5. Deterministic 4-corner perspective homography warp onto canvas
    x0 = (w - pw) * 0.5
    y0 = (h - ph) * 0.5
    jx = float(w) * 0.045
    jy = float(h) * 0.035
    dst_quad = [
        (x0 + float(rng.uniform(-jx, jx)), y0 + float(rng.uniform(-jy, jy))),
        (x0 + pw + float(rng.uniform(-jx, jx)), y0 + float(rng.uniform(-jy, jy))),
        (x0 + pw + float(rng.uniform(-jx, jx)), y0 + ph + float(rng.uniform(-jy, jy))),
        (x0 + float(rng.uniform(-jx, jx)), y0 + ph + float(rng.uniform(-jy, jy))),
    ]
    src_quad = [(0.0, 0.0), (float(pw - 1), 0.0), (float(pw - 1), float(ph - 1)), (0.0, float(ph - 1))]
    coeffs = solve_perspective_coeffs(src_quad, dst_quad)
    warped = panel.transform((w, h), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BICUBIC)
    canvas.paste(warped, (0, 0), warped)

    # 6. Directional lighting gradient + subtle camera sensor noise + gentle optical AA
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    gx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    illum = 1.0 + 0.09 * (math.cos(angle) * gx + math.sin(angle) * gy)
    out_arr = np.asarray(canvas, dtype=np.float32) * illum[:, :, None]
    out_arr += rng.normal(0.0, 1.6, size=(h, w, 3)).astype(np.float32)
    out_img = Image.fromarray(np.clip(out_arr, 0, 255).astype(np.uint8), mode="RGB")
    out_img = out_img.filter(ImageFilter.GaussianBlur(radius=0.35))

    xs = [p[0] for p in dst_quad]
    ys = [p[1] for p in dst_quad]
    bbox_norm = [
        round(max(0.0, min(xs)) / w, 4),
        round(max(0.0, min(ys)) / h, 4),
        round(min(float(w), max(xs)) / w, 4),
        round(min(float(h), max(ys)) / h, 4),
    ]
    return out_img, {
        "draw_text": ar_draw_text,
        "shaped_visual_text": ar_draw_text,
        "shaper_backend": shaper_backend,
        "raqm_enabled": shaper_backend == "raqm_harfbuzz_logical_utf8",
        "panel_bbox_norm": bbox_norm,
        "font_used": font_path.name if font_path is not None else "PIL_default",
        "latin_font_used": en_font_used,
        "bg_source": bg_image_path.name if bg_image_path is not None else "synthetic_scene",
        "arabic_ink_pixels": ar_ink_pixels,
        "english_ink_pixels": en_ink_pixels,
    }


def build_prompt_en_ar(arabic_text: str, english_text: str, scene_type: str) -> str:
    en_clause = f' alongside English text "{english_text}"' if english_text else ""
    return _PROMPT_TEMPLATES[scene_type].format(ar=arabic_text, en_clause=en_clause)


def generate_dataset(
    *,
    out_dir: Path,
    num_samples: int = 64,
    resolution: int = 512,
    seed: int = 20261220,
    font_override: Optional[Path] = None,
    latin_font_override: Optional[Path] = None,
    bg_dir: Optional[Path] = None,
    use_raqm: Optional[bool] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Generate deterministic multi-font Arabic signage dataset + `metadata.jsonl`."""
    arabic_fonts = discover_arabic_fonts(font_override, use_raqm=use_raqm)
    latin_font = discover_latin_font(latin_font_override)
    bg_images = discover_bg_images(bg_dir)
    records: List[Dict[str, Any]] = []
    out_dir = Path(out_dir)
    img_dir = out_dir / "images"

    if not dry_run:
        img_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(num_samples):
        ar_text, en_text, scene_type = CANONICAL_CORPUS[idx % len(CANONICAL_CORPUS)]
        sample_seed = int(seed + idx * 7919)
        prompt = build_prompt_en_ar(ar_text, en_text, scene_type)
        rel_img = f"images/ar_typo_{idx:05d}.png"
        has_ed = any(is_eastern_digit(c) for c in ar_text)
        has_wd = any(is_western_digit(c) for c in ar_text)
        ar_font_p = arabic_fonts[idx % len(arabic_fonts)] if arabic_fonts else None
        bg_p = bg_images[idx % len(bg_images)] if bg_images else None
        draw_text, _, shaper_backend = prepare_arabic_draw_spec(ar_text, use_raqm=use_raqm, warn_on_fallback=not dry_run)

        rec: Dict[str, Any] = {
            "id": f"ar_typo_{idx:05d}",
            "image_path": rel_img,
            "source": "composited_signage",
            "license": "apache-2.0",
            "is_anchor": False,
            "scene_type": scene_type,
            "prompt_en_ar": prompt,
            "expected_arabic_text": ar_text,
            "expected_english_text": en_text,
            "shaped_visual_text": draw_text,
            "shaper_backend": shaper_backend,
            "contains_eastern_digits": has_ed,
            "contains_western_digits": has_wd,
            "width": int(resolution),
            "height": int(resolution),
            "seed": sample_seed,
        }

        if not dry_run:
            img, rmeta = render_arabic_typography_sample(
                arabic_text=ar_text,
                english_text=en_text,
                scene_type=scene_type,
                resolution=resolution,
                seed=sample_seed,
                font_path=ar_font_p,
                latin_font_path=latin_font,
                bg_image_path=bg_p,
                use_raqm=use_raqm,
            )
            img_file = out_dir / rel_img
            img.save(img_file, format="PNG", compress_level=6, optimize=False)
            rec["panel_bbox_norm"] = rmeta["panel_bbox_norm"]
            rec["font_used"] = rmeta["font_used"]
            rec["latin_font_used"] = rmeta["latin_font_used"]
            rec["bg_source"] = rmeta["bg_source"]
            rec["arabic_ink_pixels"] = rmeta["arabic_ink_pixels"]
            rec["english_ink_pixels"] = rmeta["english_ink_pixels"]
            rec["sha256"] = hashlib.sha256(img_file.read_bytes()).hexdigest()
        records.append(rec)

    meta_path = out_dir / "metadata.jsonl"
    if not dry_run:
        with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    scene_counts: Dict[str, int] = {}
    for rec in records:
        st = str(rec["scene_type"])
        scene_counts[st] = scene_counts.get(st, 0) + 1

    return {
        "schema": "harmony_arabic_typo_dataset_v2",
        "dry_run": dry_run,
        "out_dir": str(out_dir),
        "metadata_jsonl": str(meta_path),
        "num_samples": len(records),
        "resolution": int(resolution),
        "seed": int(seed),
        "raqm_available": has_pil_raqm(),
        "arabic_fonts_used": [p.name for p in arabic_fonts] if arabic_fonts else ["PIL_default"],
        "font_used": arabic_fonts[0].name if arabic_fonts else "PIL_default",
        "latin_font_used": latin_font.name if latin_font is not None else "PIL_default",
        "bg_images_count": len(bg_images),
        "eastern_digit_samples": sum(1 for r in records if r["contains_eastern_digits"]),
        "western_digit_samples": sum(1 for r in records if r["contains_western_digits"]),
        "scene_counts": dict(sorted(scene_counts.items())),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Deterministic Arabic Signage & Calligraphy Dataset Generator for Ming-Image-0.2-Design LoRA."
    )
    ap.add_argument("--out-dir", type=Path, default=Path("arabic_typo_dataset"), help="Output dataset directory")
    ap.add_argument("--num-samples", type=int, default=64, help="Number of training samples to generate")
    ap.add_argument("--resolution", type=int, default=512, help="Square PNG image resolution (default: 512)")
    ap.add_argument("--seed", type=int, default=20261220, help="Deterministic RNG seed")
    ap.add_argument("--font", type=Path, default=None, help="Optional explicit Arabic TTF/OTF font path")
    ap.add_argument("--latin-font", type=Path, default=None, help="Optional explicit Latin bold TTF/OTF font path")
    ap.add_argument(
        "--bg-dir",
        type=Path,
        default=None,
        help="Optional directory of real photorealistic background scenes (e.g. Ming-0.2 blank signs/cafes/posters)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Plan dataset metadata without writing PNGs")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    summary = generate_dataset(
        out_dir=args.out_dir,
        num_samples=args.num_samples,
        resolution=args.resolution,
        seed=args.seed,
        font_override=args.font,
        latin_font_override=args.latin_font,
        bg_dir=args.bg_dir,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
