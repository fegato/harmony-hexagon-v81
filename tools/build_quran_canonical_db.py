#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Build & verify Harmony V8 offline canonical Hafs Uthmani Quran pack (HQUR v1).

Downloads strictly from permissive Tanzil Uthmani XML (CC BY 3.0, verbatim text
with attribution to https://tanzil.net) and Tanzil metadata XML, enforces strict
fail-closed corpus integrity assertions (114 Surahs, 6,236 Ayahs, U+06D9 Waqf La
present, exact 15 Sajdahs including 22:77, zero legacy KFGQPC font hacks, zero
Basmalah-prepended Ayah-1 rows on Surahs 2..114), and writes a SHA-256 verified
zlib-compressed HQUR v1 binary pack (< 350 KiB) plus JSON attribution manifest.

Do NOT commit generated `.q4qr` binary packs to git (TRACKED_BINARIES=0 hygiene).

Usage:
  python3 tools/build_quran_canonical_db.py --out /tmp/hqur_v1.q4qr
  python3 tools/build_quran_canonical_db.py --uthmani-xml u.xml --metadata-xml m.xml --out /tmp/hqur_v1.q4qr
  python3 tools/build_quran_canonical_db.py --verify /tmp/hqur_v1.q4qr
  python3 tools/build_quran_canonical_db.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HQUR_MAGIC = b"HQUR"
HQUR_VERSION = 1
HQUR_FLAG_ZLIB = 0x0001
HQUR_HEADER_SIZE = 64
HQUR_MAX_RAW_BYTES = 16 * 1024 * 1024
HQUR_MAX_PACK_BYTES = 350 * 1024  # < 350 KiB budget for full 6,236-ayah Quran

TANZIL_UTHMANI_XML_URL = (
    "https://tanzil.net/pub/download/index.php"
    "?quranType=uthmani&outType=xml&marks=true&sajdah=true&pause=true&agree=true"
)
TANZIL_METADATA_XML_URL = "https://tanzil.net/res/text/metadata/quran-data.xml"
TANZIL_ATTRIBUTION = (
    "Tanzil Quran Text (Uthmani, CC BY 3.0, verbatim) - https://tanzil.net"
)

# Canonical Hafs 'an 'Asim Surah ayah counts (114 Surahs, exact sum = 6,236)
CANONICAL_SURAH_AYAH_COUNTS: Tuple[int, ...] = (
    7, 286, 200, 176, 120, 165, 206, 75, 129, 109,
    123, 111, 43, 52, 99, 128, 111, 110, 98, 135,
    112, 78, 118, 64, 77, 227, 93, 88, 69, 60,
    34, 30, 73, 54, 45, 83, 182, 88, 75, 85,
    54, 53, 89, 59, 37, 35, 38, 29, 18, 45,
    60, 49, 62, 55, 78, 96, 29, 22, 24, 13,
    14, 11, 11, 18, 12, 12, 30, 52, 52, 44,
    28, 28, 20, 56, 40, 31, 50, 40, 46, 42,
    29, 19, 36, 25, 22, 17, 19, 26, 30, 20,
    15, 21, 11, 8, 8, 19, 5, 8, 8, 11,
    11, 8, 3, 9, 5, 4, 7, 3, 6, 3,
    5, 4, 5, 6,
)

# All 15 classical Hafs Sajdah locations (including 22:77!)
CANONICAL_SAJDAHS: Tuple[Tuple[int, int], ...] = (
    (7, 206), (13, 15), (16, 50), (17, 109), (19, 58),
    (22, 18), (22, 77), (25, 60), (27, 26), (32, 15),
    (38, 24), (41, 38), (53, 62), (84, 21), (96, 19),
)

BASMALAH_PREFIX = "\u0628\u0650\u0633\u0652\u0645\u0650 \u0671\u0644\u0644\u0651\u064e\u0647\u0650"


def _fetch_url_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "HarmonyV8-QuranBuilder/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8-sig")


def _encode_fixed_utf8(s: str, cap: int) -> bytes:
    """Encode string into fixed `cap`-byte NUL-terminated buffer without splitting UTF-8."""
    raw = s.encode("utf-8")
    if len(raw) >= cap:
        # Trim back cleanly to valid UTF-8 boundary within cap - 1 bytes
        trimmed = raw[: cap - 1]
        while trimmed and (trimmed[-1] & 0xC0) == 0x80:
            trimmed = trimmed[:-1]
        if trimmed:
            # Verify decoding
            while trimmed:
                try:
                    trimmed.decode("utf-8")
                    break
                except UnicodeDecodeError:
                    trimmed = trimmed[:-1]
        raw = trimmed
    return raw + (b"\x00" * (cap - len(raw)))


def _count_arabic_words(text: str) -> int:
    count = 0
    for tok in text.split():
        if any(
            (0x0621 <= ord(c) <= 0x063A)
            or (0x0641 <= ord(c) <= 0x064A)
            or ord(c) == 0x0671
            for c in tok
        ):
            count += 1
    return count


def parse_tanzil_corpus(
    uthmani_xml_text: str,
    metadata_xml_text: str,
) -> Dict[str, Any]:
    """Parse Tanzil Uthmani XML + metadata XML and enforce fail-closed corpus invariants."""
    u_root = ET.fromstring(uthmani_xml_text)
    m_root = ET.fromstring(metadata_xml_text)

    # Parse metadata suras
    meta_suras: Dict[int, Dict[str, Any]] = {}
    suras_el = m_root.find("suras")
    if suras_el is None:
        raise ValueError("Metadata XML missing <suras>")
    for el in suras_el.findall("sura"):
        idx = int(el.attrib["index"])
        meta_suras[idx] = {
            "surah_num": idx,
            "ayah_count": int(el.attrib["ayas"]),
            "name_ar": el.attrib.get("name", ""),
            "name_en": el.attrib.get("tname", ""),
            "revelation_place": 1 if el.attrib.get("type", "").lower() == "medinan" else 0,
            "revelation_order": int(el.attrib.get("order", "0")),
            "bismillah_pre": 0 if idx in (1, 9) else 1,
        }

    # Parse 604 Madani page starts
    pages: List[Tuple[int, int]] = []
    pages_el = m_root.find("pages")
    if pages_el is not None:
        for el in sorted(pages_el.findall("page"), key=lambda e: int(e.attrib["index"])):
            pages.append((int(el.attrib["sura"]), int(el.attrib["aya"])))

    # Parse 30 Juz starts
    juzs: List[Tuple[int, int]] = []
    juzs_el = m_root.find("juzs")
    if juzs_el is not None:
        for el in sorted(juzs_el.findall("juz"), key=lambda e: int(e.attrib["index"])):
            juzs.append((int(el.attrib["sura"]), int(el.attrib["aya"])))

    # Parse Sajdah metadata
    sajdahs_meta: List[Tuple[int, int, int]] = []
    sajdas_el = m_root.find("sajdas")
    if sajdas_el is not None:
        for el in sorted(sajdas_el.findall("sajda"), key=lambda e: int(e.attrib["index"])):
            stype = 2 if el.attrib.get("type", "").lower() == "obligatory" else 1
            sajdahs_meta.append((int(el.attrib["sura"]), int(el.attrib["aya"]), stype))

    # Build lookup helpers for page & juz per (surah, ayah)
    def find_bucket(starts: Sequence[Tuple[int, int]], s: int, a: int) -> int:
        if not starts:
            return 0
        lo, hi = 0, len(starts) - 1
        ans = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if starts[mid] <= (s, a):
                ans = mid + 1
                lo = mid + 1
            else:
                hi = mid - 1
        return ans

    # Parse verbatim Uthmani ayahs
    surah_els = sorted(u_root.findall("sura"), key=lambda e: int(e.attrib["index"]))
    ayahs: List[Dict[str, Any]] = []
    surah_list: List[Dict[str, Any]] = []
    sajdah_text_coords: List[Tuple[int, int]] = []

    counts = {
        "u06d9_waqf_la": 0,
        "u06e9_sajdah": 0,
        "u06df_rounded_zero": 0,
        "u0652_sukun": 0,
        "u06e1_uthmani_sukun": 0,
        "u065e_legacy_dammatan": 0,
        "u0656_legacy_kasratan": 0,
        "u0657_legacy_fathatan": 0,
        "bismillah_prepended_ayah1": 0,
        "arabic_words": 0,
    }

    for sel in surah_els:
        snum = int(sel.attrib["index"])
        aya_els = sorted(sel.findall("aya"), key=lambda e: int(e.attrib["index"]))
        first_idx = len(ayahs)
        s_start_page = 0
        s_end_page = 0
        for ael in aya_els:
            anum = int(ael.attrib["index"])
            txt = ael.attrib["text"]
            if not txt:
                raise ValueError(f"Empty ayah text at {snum}:{anum}")
            # Strictly preserve verbatim text; verify valid UTF-8
            txt.encode("utf-8").decode("utf-8")

            counts["u06d9_waqf_la"] += txt.count("\u06d9")
            c_saj = txt.count("\u06e9")
            counts["u06e9_sajdah"] += c_saj
            if c_saj > 0:
                sajdah_text_coords.append((snum, anum))
            counts["u06df_rounded_zero"] += txt.count("\u06df")
            counts["u0652_sukun"] += txt.count("\u0652")
            counts["u06e1_uthmani_sukun"] += txt.count("\u06e1")
            counts["u065e_legacy_dammatan"] += txt.count("\u065e")
            counts["u0656_legacy_kasratan"] += txt.count("\u0656")
            counts["u0657_legacy_fathatan"] += txt.count("\u0657")
            counts["arabic_words"] += _count_arabic_words(txt)

            if snum != 1 and anum == 1 and txt.startswith(BASMALAH_PREFIX):
                counts["bismillah_prepended_ayah1"] += 1

            pg = find_bucket(pages, snum, anum)
            jz = find_bucket(juzs, snum, anum)
            if s_start_page == 0:
                s_start_page = pg
            s_end_page = pg

            ayahs.append(
                {
                    "surah": snum,
                    "ayah": anum,
                    "page": pg,
                    "juz": jz,
                    "has_sajdah": c_saj > 0,
                    "text": txt,
                }
            )

        sm = meta_suras.get(
            snum,
            {
                "surah_num": snum,
                "ayah_count": len(aya_els),
                "name_ar": sel.attrib.get("name", ""),
                "name_en": f"Surah {snum}",
                "revelation_place": 0,
                "revelation_order": 0,
                "bismillah_pre": 0 if snum in (1, 9) else 1,
            },
        )
        sm = dict(sm)
        sm["ayah_count"] = len(aya_els)
        sm["first_ayah_idx"] = first_idx
        sm["start_page"] = s_start_page
        sm["end_page"] = s_end_page
        surah_list.append(sm)

    return {
        "surahs": surah_list,
        "pages": pages,
        "sajdahs": sajdahs_meta,
        "sajdah_text_coords": sajdah_text_coords,
        "juzs": juzs,
        "ayahs": ayahs,
        "counts": counts,
    }


def assert_full_quran_integrity(corpus: Dict[str, Any]) -> None:
    """Fail-closed canonical Hafs Uthmani integrity assertions."""
    surahs = corpus["surahs"]
    ayahs = corpus["ayahs"]
    pages = corpus["pages"]
    sajdahs = corpus["sajdahs"]
    sajdah_text = corpus["sajdah_text_coords"]
    juzs = corpus["juzs"]
    c = corpus["counts"]

    if len(surahs) != 114:
        raise ValueError(f"Expected 114 surahs, got {len(surahs)}")
    if len(ayahs) != 6236:
        raise ValueError(f"Expected 6,236 ayahs, got {len(ayahs)}")
    for i, expected_n in enumerate(CANONICAL_SURAH_AYAH_COUNTS, start=1):
        actual_n = surahs[i - 1]["ayah_count"]
        if actual_n != expected_n:
            raise ValueError(f"Surah {i} ayah count mismatch: expected {expected_n}, got {actual_n}")
    if len(pages) != 604:
        raise ValueError(f"Expected 604 Madani pages, got {len(pages)}")
    if len(juzs) != 30:
        raise ValueError(f"Expected 30 Juz entries, got {len(juzs)}")

    # Waqf La (U+06D9) completeness check (disqualifies quran.ar.uthmani.v2.db!)
    if c["u06d9_waqf_la"] <= 0:
        raise ValueError(f"FAIL-CLOSED: U+06D9 (Waqf La) count is {c['u06d9_waqf_la']} (must be > 0)")

    # Exact 15 Sajdahs (including 22:77!)
    if c["u06e9_sajdah"] != 15:
        raise ValueError(f"FAIL-CLOSED: expected 15 U+06E9 Sajdah marks, got {c['u06e9_sajdah']}")
    if tuple(sajdah_text) != CANONICAL_SAJDAHS:
        raise ValueError(f"FAIL-CLOSED: Sajdah coordinates mismatch: {sajdah_text}")
    if (22, 77) not in sajdah_text:
        raise ValueError("FAIL-CLOSED: 15th Sajdah at 22:77 missing!")
    if len(sajdahs) != 15 or tuple((s, a) for s, a, _ in sajdahs) != CANONICAL_SAJDAHS:
        raise ValueError(f"FAIL-CLOSED: Metadata Sajdah table mismatch: {sajdahs}")

    # Zero legacy KFGQPC font hacks
    if c["u065e_legacy_dammatan"] != 0:
        raise ValueError(f"FAIL-CLOSED: Legacy KFGQPC U+065E detected ({c['u065e_legacy_dammatan']})")
    if c["u0656_legacy_kasratan"] != 0:
        raise ValueError(f"FAIL-CLOSED: Legacy KFGQPC U+0656 detected ({c['u0656_legacy_kasratan']})")
    if c["u0657_legacy_fathatan"] != 0:
        raise ValueError(f"FAIL-CLOSED: Legacy KFGQPC U+0657 detected ({c['u0657_legacy_fathatan']})")
    if c["u06df_rounded_zero"] < 3900:
        raise ValueError(f"FAIL-CLOSED: Missing U+06DF rounded zero ({c['u06df_rounded_zero']})")
    if c["u06e1_uthmani_sukun"] > 0 and c["u0652_sukun"] > 0:
        raise ValueError("FAIL-CLOSED: Mixed U+06E1 and U+0652 legacy KFGQPC hack detected")

    # Zero Basmalah-prepended Ayah-1 rows on Surahs 2..114
    if c["bismillah_prepended_ayah1"] != 0:
        raise ValueError(
            f"FAIL-CLOSED: {c['bismillah_prepended_ayah1']} Ayah-1 rows have Basmalah prepended"
        )


def pack_hqur_v1(
    corpus: Dict[str, Any],
    attribution: str = TANZIL_ATTRIBUTION,
    compress: bool = True,
) -> Tuple[bytes, Dict[str, Any]]:
    """Serialize parsed corpus into exact HQUR v1 binary format."""
    surahs = corpus["surahs"]
    pages = corpus["pages"]
    sajdahs = corpus["sajdahs"]
    juzs = corpus["juzs"]
    ayahs = corpus["ayahs"]

    # Section 1: Surah Table (surah_count * 64 B)
    sec1 = bytearray()
    for sm in surahs:
        sec1 += struct.pack(
            "<HHIBBBBHH",
            int(sm["surah_num"]),
            int(sm["ayah_count"]),
            int(sm["first_ayah_idx"]),
            int(sm["revelation_place"]),
            int(sm["bismillah_pre"]),
            int(sm["revelation_order"]),
            0,
            int(sm["start_page"]),
            int(sm["end_page"]),
        )
        sec1 += _encode_fixed_utf8(sm["name_en"], 24)
        sec1 += _encode_fixed_utf8(sm["name_ar"], 24)

    # Section 2: Madani Page Starts (page_count * 4 B)
    sec2 = bytearray()
    for s, a in pages:
        sec2 += struct.pack("<HH", int(s), int(a))

    # Section 3: Sajdah Table (sajdah_count * 6 B)
    sec3 = bytearray()
    for s, a, st in sajdahs:
        sec3 += struct.pack("<HHBB", int(s), int(a), int(st), 0)

    # Section 4: Juz Starts (juz_count * 4 B)
    sec4 = bytearray()
    for s, a in juzs:
        sec4 += struct.pack("<HH", int(s), int(a))

    # Section 6: String Pool (attribution + verbatim NUL-terminated UTF-8 ayahs)
    attr_bytes = attribution.encode("utf-8")
    sec6 = bytearray()
    sec6 += struct.pack("<I", len(attr_bytes))
    sec6 += attr_bytes + b"\x00"

    # Section 5: Ayah Index Table (ayah_count * 16 B)
    sec5 = bytearray()
    for ay in ayahs:
        tb = ay["text"].encode("utf-8")
        off = len(sec6)
        sec6 += tb + b"\x00"
        flags = 0x01 if ay.get("has_sajdah", False) else 0x00
        sec5 += struct.pack(
            "<HHHBBII",
            int(ay["surah"]),
            int(ay["ayah"]),
            int(ay.get("page", 0)),
            int(ay.get("juz", 0)),
            flags,
            off,
            len(tb),
        )

    raw_payload = bytes(sec1 + sec2 + sec3 + sec4 + sec5 + sec6)
    if len(raw_payload) > HQUR_MAX_RAW_BYTES:
        raise ValueError(f"Raw payload too large: {len(raw_payload)} > {HQUR_MAX_RAW_BYTES}")

    raw_sha = hashlib.sha256(raw_payload).digest()
    if compress:
        stored_payload = zlib.compress(raw_payload, level=9)
        hdr_flags = HQUR_FLAG_ZLIB
    else:
        stored_payload = raw_payload
        hdr_flags = 0

    header = struct.pack(
        "<4sHHIIHIHHHI32s",
        HQUR_MAGIC,
        HQUR_VERSION,
        hdr_flags,
        len(raw_payload),
        len(stored_payload),
        len(surahs),
        len(ayahs),
        len(pages),
        len(sajdahs),
        len(juzs),
        0,
        raw_sha,
    )
    assert len(header) == HQUR_HEADER_SIZE
    pack_bytes = header + stored_payload
    info = {
        "format": "HQUR_V1",
        "compressed": compress,
        "file_bytes": len(pack_bytes),
        "raw_payload_bytes": len(raw_payload),
        "stored_payload_bytes": len(stored_payload),
        "sha256_file": hashlib.sha256(pack_bytes).hexdigest(),
        "sha256_raw_payload": raw_sha.hex(),
        "surah_count": len(surahs),
        "ayah_count": len(ayahs),
        "page_count": len(pages),
        "sajdah_count": len(sajdahs),
        "juz_count": len(juzs),
        "attribution": attribution,
    }
    return pack_bytes, info


def unpack_and_verify_hqur_v1(pack_bytes: bytes) -> Dict[str, Any]:
    """Unpack and verify SHA-256 + every table boundary of an HQUR v1 binary pack."""
    if len(pack_bytes) < HQUR_HEADER_SIZE:
        raise ValueError("Pack truncated (< 64-byte header)")
    (
        magic,
        version,
        flags,
        raw_len,
        stored_len,
        surah_count,
        ayah_count,
        page_count,
        sajdah_count,
        juz_count,
        reserved,
        expected_sha,
    ) = struct.unpack("<4sHHIIHIHHHI32s", pack_bytes[:HQUR_HEADER_SIZE])

    if magic != HQUR_MAGIC:
        raise ValueError(f"Bad HQUR magic: {magic!r}")
    if version != HQUR_VERSION:
        raise ValueError(f"Unsupported HQUR version: {version}")
    if reserved != 0:
        raise ValueError(f"Non-zero reserved header field: {reserved}")
    if raw_len == 0 or raw_len > HQUR_MAX_RAW_BYTES:
        raise ValueError(f"Invalid raw_payload_len: {raw_len}")
    if HQUR_HEADER_SIZE + stored_len != len(pack_bytes):
        raise ValueError("stored_payload_len mismatch with file length")

    stored = pack_bytes[HQUR_HEADER_SIZE:]
    if flags & HQUR_FLAG_ZLIB:
        raw = zlib.decompress(stored)
    else:
        raw = stored
    if len(raw) != raw_len:
        raise ValueError(f"Decompressed length {len(raw)} != header raw_payload_len {raw_len}")
    actual_sha = hashlib.sha256(raw).digest()
    if actual_sha != expected_sha:
        raise ValueError("SHA-256 verification FAILED on raw payload!")

    off = 0
    sec1_sz = surah_count * 64
    sec2_sz = page_count * 4
    sec3_sz = sajdah_count * 6
    sec4_sz = juz_count * 4
    sec5_sz = ayah_count * 16
    if off + sec1_sz + sec2_sz + sec3_sz + sec4_sz + sec5_sz + 5 > len(raw):
        raise ValueError("Section sizes exceed raw_payload_len")

    surahs = []
    for i in range(surah_count):
        base = off + i * 64
        snum, acnt, fidx, rpl, bpre, rord, _, spg, epg = struct.unpack(
            "<HHIBBBBHH", raw[base : base + 16]
        )
        name_en = raw[base + 16 : base + 40].split(b"\x00", 1)[0].decode("utf-8")
        name_ar = raw[base + 40 : base + 64].split(b"\x00", 1)[0].decode("utf-8")
        surahs.append(
            {
                "surah_num": snum,
                "ayah_count": acnt,
                "first_ayah_idx": fidx,
                "revelation_place": rpl,
                "bismillah_pre": bpre,
                "revelation_order": rord,
                "start_page": spg,
                "end_page": epg,
                "name_en": name_en,
                "name_ar": name_ar,
            }
        )
    off += sec1_sz

    pages = [struct.unpack("<HH", raw[off + i * 4 : off + i * 4 + 4]) for i in range(page_count)]
    off += sec2_sz

    sajdahs = [
        struct.unpack("<HHBB", raw[off + i * 6 : off + i * 6 + 6])[:3]
        for i in range(sajdah_count)
    ]
    off += sec3_sz

    juzs = [struct.unpack("<HH", raw[off + i * 4 : off + i * 4 + 4]) for i in range(juz_count)]
    off += sec4_sz

    ayah_rows = []
    sec6_off = off + sec5_sz
    sec6 = raw[sec6_off:]
    (attr_len,) = struct.unpack("<I", sec6[:4])
    if 4 + attr_len >= len(sec6) or sec6[4 + attr_len] != 0:
        raise ValueError("Invalid attribution string in Section 6")
    attribution = sec6[4 : 4 + attr_len].decode("utf-8")

    for i in range(ayah_count):
        base = off + i * 16
        s, a, pg, jz, fl, toff, tlen = struct.unpack("<HHHBBII", raw[base : base + 16])
        if toff < 4 + attr_len + 1 or toff + tlen >= len(sec6) or sec6[toff + tlen] != 0:
            raise ValueError(f"Out-of-bounds ayah text offset at index {i}")
        txt = sec6[toff : toff + tlen].decode("utf-8")
        ayah_rows.append(
            {
                "surah": s,
                "ayah": a,
                "page": pg,
                "juz": jz,
                "has_sajdah": bool(fl & 1),
                "text": txt,
            }
        )

    return {
        "version": version,
        "flags": flags,
        "sha256_raw_payload": actual_sha.hex(),
        "attribution": attribution,
        "surahs": surahs,
        "pages": pages,
        "sajdahs": sajdahs,
        "juzs": juzs,
        "ayahs": ayah_rows,
    }


def run_selftest() -> int:
    """Offline synthetic roundtrip & fail-closed corruption test."""
    synth_u = (
        '<?xml version="1.0" encoding="utf-8"?><quran>'
        '<sura index="1" name="الفاتحة">'
        '<aya index="1" text="بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ"/>'
        '</sura>'
        '<sura index="22" name="الحج">'
        '<aya index="77" text="يَٰٓأَيُّهَا ٱلَّذِينَ ءَامَنُوا۟ ٱرْكَعُوا۟ وَٱسْجُدُوا۟ ۩"/>'
        '</sura></quran>'
    )
    synth_m = (
        '<?xml version="1.0" encoding="utf-8"?><quran>'
        '<suras>'
        '<sura index="1" ayas="1" start="0" name="الفاتحة" tname="Al-Faatiha" type="Meccan" order="5"/>'
        '<sura index="22" ayas="1" start="1" name="الحج" tname="Al-Hajj" type="Medinan" order="103"/>'
        '</suras>'
        '<pages><page index="1" sura="1" aya="1"/><page index="2" sura="22" aya="77"/></pages>'
        '<juzs><juz index="1" sura="1" aya="1"/></juzs>'
        '<sajdas><sajda index="1" sura="22" aya="77" type="recommended"/></sajdas>'
        '</quran>'
    )
    corpus = parse_tanzil_corpus(synth_u, synth_m)
    for comp in (True, False):
        blob, info = pack_hqur_v1(corpus, compress=comp)
        unpacked = unpack_and_verify_hqur_v1(blob)
        assert len(unpacked["ayahs"]) == 2
        assert unpacked["ayahs"][0]["text"] == "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ"
        assert unpacked["ayahs"][1]["has_sajdah"] is True
        assert unpacked["sajdahs"] == [(22, 77, 1)]
        assert info["sha256_raw_payload"] == unpacked["sha256_raw_payload"]

        # Flip 1 bit in payload -> MUST fail closed on SHA-256 / zlib!
        bad = bytearray(blob)
        bad[-1] ^= 0x01
        failed = False
        try:
            unpack_and_verify_hqur_v1(bytes(bad))
        except Exception:
            failed = True
        assert failed, "Corrupted pack MUST fail closed!"

    # Verify fail-closed assertion rejects incomplete corpus
    rejected = False
    try:
        assert_full_quran_integrity(corpus)
    except ValueError:
        rejected = True
    assert rejected, "Incomplete corpus MUST fail full-Quran integrity check!"

    print("[build_quran_canonical_db] selftest PASS (compressed + raw + tamper fail-closed)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build & verify Harmony V8 offline canonical Hafs Uthmani Quran pack (HQUR v1)."
    )
    ap.add_argument("--out", type=Path, help="Output .q4qr pack path (do NOT place inside git repo!)")
    ap.add_argument("--manifest", type=Path, help="Optional output manifest JSON path (default: <out>.manifest.json)")
    ap.add_argument("--uthmani-xml", type=Path, help="Optional local Tanzil Uthmani XML path")
    ap.add_argument("--metadata-xml", type=Path, help="Optional local Tanzil quran-data.xml path")
    ap.add_argument("--raw", action="store_true", help="Write uncompressed HQUR v1 payload")
    ap.add_argument("--verify", type=Path, help="Verify an existing .q4qr pack file")
    ap.add_argument("--selftest", action="store_true", help="Run offline unit self-test")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()

    if args.verify:
        blob = args.verify.read_bytes()
        unpacked = unpack_and_verify_hqur_v1(blob)
        print(
            f"[OK] {args.verify}: {len(blob)} B | surahs={len(unpacked['surahs'])} "
            f"ayahs={len(unpacked['ayahs'])} pages={len(unpacked['pages'])} "
            f"sajdahs={len(unpacked['sajdahs'])} sha256_raw={unpacked['sha256_raw_payload'][:16]}..."
        )
        return 0

    if not args.out:
        ap.error("--out is required unless --verify or --selftest is specified")

    u_xml = (
        args.uthmani_xml.read_text(encoding="utf-8-sig")
        if args.uthmani_xml
        else _fetch_url_text(TANZIL_UTHMANI_XML_URL)
    )
    m_xml = (
        args.metadata_xml.read_text(encoding="utf-8-sig")
        if args.metadata_xml
        else _fetch_url_text(TANZIL_METADATA_XML_URL)
    )

    corpus = parse_tanzil_corpus(u_xml, m_xml)
    assert_full_quran_integrity(corpus)

    pack_bytes, info = pack_hqur_v1(corpus, compress=(not args.raw))
    if (not args.raw) and len(pack_bytes) >= HQUR_MAX_PACK_BYTES:
        raise ValueError(
            f"Compressed pack size {len(pack_bytes)} B exceeds 350 KiB budget ({HQUR_MAX_PACK_BYTES} B)"
        )

    # Roundtrip self-verification before writing!
    verified = unpack_and_verify_hqur_v1(pack_bytes)
    assert len(verified["ayahs"]) == 6236
    assert verified["ayahs"][0]["text"] == corpus["ayahs"][0]["text"]
    assert verified["ayahs"][-1]["text"] == corpus["ayahs"][-1]["text"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, delete=False) as tf:
        tf.write(pack_bytes)
        tmp_path = Path(tf.name)
    os.replace(tmp_path, args.out)

    manifest_path = args.manifest or Path(str(args.out) + ".manifest.json")
    manifest = {
        **info,
        "license": "CC BY 3.0",
        "license_url": "https://creativecommons.org/licenses/by/3.0/",
        "source_project": "Tanzil Project (https://tanzil.net)",
        "source_urls": {
            "uthmani_xml": TANZIL_UTHMANI_XML_URL,
            "metadata_xml": TANZIL_METADATA_XML_URL,
        },
        "integrity_counts": corpus["counts"],
        "sajdah_ayahs": [f"{s}:{a}" for s, a in corpus["sajdah_text_coords"]],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[PASS] Wrote {args.out} ({len(pack_bytes):,} B = {len(pack_bytes)/1024:.1f} KiB, "
        f"raw={info['raw_payload_bytes']:,} B) + {manifest_path}"
    )
    print(
        f"       114 surahs | 6,236 ayahs | {corpus['counts']['arabic_words']:,} words | "
        f"604 pages | 15 sajdahs (incl. 22:77) | U+06D9={corpus['counts']['u06d9_waqf_la']} | "
        f"0 legacy hacks | 0 Basmalah-prepended Ayah-1"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
