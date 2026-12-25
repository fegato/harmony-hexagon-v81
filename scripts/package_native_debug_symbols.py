#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Verify & deterministically package ARM64 Play Console native debug symbols.

Inspects all 5 Play Store ARM64 JNI `.so` libraries alongside their companion
`llvm-objcopy --only-keep-debug` `.so.dbg` files, enforces:
  1. Shipped `.so` is ELF64 AArch64 ET_DYN, stripped of `.symtab` and all
     `.debug_*` sections, and carries a non-empty `.note.gnu.build-id`.
  2. Companion `.so.dbg` is ELF64 AArch64 ET_DYN, contains non-empty `.symtab`,
     `.debug_line`, and `.debug_info`, and carries an identical GNU Build-ID.
  3. Output archive uses Google Play Console & AGP `FULL` exact layout
     (`arm64-v8a/libharmony_*.so.dbg`) with deterministic ZIP metadata
     (sorted entries, fixed mtime/permissions) so CI release parity checks
     match bit-for-bit.

Usage:
  python3 -B scripts/package_native_debug_symbols.py --selftest
  python3 -B scripts/package_native_debug_symbols.py --out dist/harmony-native-debug-symbols-arm64-v8a.zip
  python3 -B scripts/package_native_debug_symbols.py --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
ET_DYN = 3
EM_AARCH64 = 183
SHT_SYMTAB = 2
SHT_NOTE = 7
NT_GNU_BUILD_ID = 3

FIXED_ZIP_DATE_TIME = (2026, 1, 1, 0, 0, 0)
FIXED_UNIX_MODE = 0o100644 << 16

JNI_SYMBOL_TARGETS: Tuple[Tuple[str, str, str], ...] = (
    (
        "libharmony_audio_engine.so",
        "src_audio/build/libharmony_audio_engine.so",
        "src_audio/build/symbols/arm64-v8a/libharmony_audio_engine.so.dbg",
    ),
    (
        "libharmony_engine.so",
        "src/build/libharmony_engine.so",
        "src/build/symbols/arm64-v8a/libharmony_engine.so.dbg",
    ),
    (
        "libharmony_image_engine.so",
        "src_img/build/libharmony_image_engine.so",
        "src_img/build/symbols/arm64-v8a/libharmony_image_engine.so.dbg",
    ),
    (
        "libharmony_ocr_engine.so",
        "src_ocr/build/libharmony_ocr_engine.so",
        "src_ocr/build/symbols/arm64-v8a/libharmony_ocr_engine.so.dbg",
    ),
    (
        "libharmony_reflex_engine.so",
        "src_reflex/build/libharmony_reflex_engine.so",
        "src_reflex/build/symbols/arm64-v8a/libharmony_reflex_engine.so.dbg",
    ),
)


def _align4(val: int) -> int:
    return (val + 3) & ~3


def _parse_gnu_build_id(note_bytes: bytes) -> Optional[str]:
    pos = 0
    n = len(note_bytes)
    while pos + 12 <= n:
        namesz, descsz, ntype = struct.unpack_from("<III", note_bytes, pos)
        pos += 12
        name_end = pos + _align4(namesz)
        desc_end = name_end + _align4(descsz)
        if desc_end > n:
            break
        name = note_bytes[pos : pos + namesz]
        desc = note_bytes[name_end : name_end + descsz]
        if ntype == NT_GNU_BUILD_ID and name.rstrip(b"\x00") == b"GNU" and descsz > 0:
            return desc.hex()
        pos = desc_end
    return None


def inspect_elf64_debug_info(data: bytes) -> Dict[str, object]:
    """Parse ELF64 little-endian section headers and extract debug/Build-ID metadata."""
    if len(data) < 64 or data[:4] != ELF_MAGIC:
        raise ValueError("Not an ELF binary")
    if data[4] != ELFCLASS64 or data[5] != ELFDATA2LSB:
        raise ValueError(f"Expected ELF64 little-endian, got class={data[4]} data={data[5]}")

    (
        e_type,
        e_machine,
        _e_version,
        _e_entry,
        _e_phoff,
        e_shoff,
        _e_flags,
        _e_ehsize,
        _e_phentsize,
        _e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)

    if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64:
        raise ValueError("ELF binary has no section header table")
    if e_shstrndx >= e_shnum:
        raise ValueError(f"Invalid e_shstrndx={e_shstrndx} (e_shnum={e_shnum})")

    raw_sections: List[Tuple[int, ...]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        if off + 64 > len(data):
            raise ValueError(f"Truncated section header {i}")
        raw_sections.append(struct.unpack_from("<IIQQQQIIQQ", data, off))

    shstr_off = raw_sections[e_shstrndx][4]
    shstr_size = raw_sections[e_shstrndx][5]
    if shstr_off + shstr_size > len(data):
        raise ValueError("Truncated .shstrtab section")
    shstr = data[shstr_off : shstr_off + shstr_size]

    def sec_name(idx: int) -> str:
        if idx >= len(shstr):
            return ""
        end = shstr.find(b"\x00", idx)
        if end < 0:
            end = len(shstr)
        return shstr[idx:end].decode("utf-8", "replace")

    sections: Dict[str, Tuple[int, int]] = {}
    build_id: Optional[str] = None
    for sh_name, sh_type, _flags, _addr, sh_offset, sh_size, _link, _info, _align, _entsz in raw_sections:
        name = sec_name(sh_name)
        if name:
            sections[name] = (sh_type, sh_size)
        if sh_type == SHT_NOTE and name == ".note.gnu.build-id":
            if sh_offset + sh_size <= len(data):
                build_id = _parse_gnu_build_id(data[sh_offset : sh_offset + sh_size])

    if build_id is None:
        for _sh_name, sh_type, _flags, _addr, sh_offset, sh_size, _link, _info, _align, _entsz in raw_sections:
            if sh_type == SHT_NOTE and sh_offset + sh_size <= len(data):
                cand = _parse_gnu_build_id(data[sh_offset : sh_offset + sh_size])
                if cand:
                    build_id = cand
                    break

    debug_sections = sorted(k for k in sections if k.startswith(".debug_"))
    has_symtab = ".symtab" in sections and sections[".symtab"][0] == SHT_SYMTAB and sections[".symtab"][1] > 0
    return {
        "e_type": e_type,
        "e_machine": e_machine,
        "sections": sections,
        "debug_sections": debug_sections,
        "has_symtab": has_symtab,
        "symtab_bytes": sections[".symtab"][1] if has_symtab else 0,
        "debug_line_bytes": sections[".debug_line"][1] if ".debug_line" in sections else 0,
        "debug_info_bytes": sections[".debug_info"][1] if ".debug_info" in sections else 0,
        "build_id": build_id,
    }


def verify_pair_bytes(lib_name: str, stripped_bytes: bytes, dbg_bytes: bytes) -> Dict[str, object]:
    """Validate stripped `.so` + companion `.so.dbg` pair invariants."""
    s_info = inspect_elf64_debug_info(stripped_bytes)
    d_info = inspect_elf64_debug_info(dbg_bytes)

    errors: List[str] = []
    for tag, info in (("stripped .so", s_info), ("companion .so.dbg", d_info)):
        if info["e_machine"] != EM_AARCH64:
            errors.append(f"{lib_name} {tag}: expected EM_AARCH64 (183), got {info['e_machine']}")
        if info["e_type"] != ET_DYN:
            errors.append(f"{lib_name} {tag}: expected ET_DYN (3), got {info['e_type']}")

    if s_info["debug_sections"]:
        errors.append(f"{lib_name} stripped .so still contains debug sections: {s_info['debug_sections']}")
    if s_info["has_symtab"]:
        errors.append(f"{lib_name} stripped .so still contains .symtab ({s_info['symtab_bytes']} B)")
    if not s_info["build_id"]:
        errors.append(f"{lib_name} stripped .so missing .note.gnu.build-id")

    if not d_info["has_symtab"]:
        errors.append(f"{lib_name} companion .so.dbg missing non-empty .symtab")
    if int(d_info["debug_line_bytes"]) <= 0:
        errors.append(f"{lib_name} companion .so.dbg missing non-empty .debug_line")
    if int(d_info["debug_info_bytes"]) <= 0:
        errors.append(f"{lib_name} companion .so.dbg missing non-empty .debug_info")
    if not d_info["build_id"]:
        errors.append(f"{lib_name} companion .so.dbg missing .note.gnu.build-id")

    if s_info["build_id"] and d_info["build_id"] and s_info["build_id"] != d_info["build_id"]:
        errors.append(
            f"{lib_name} GNU Build-ID mismatch: stripped={s_info['build_id']} vs dbg={d_info['build_id']}"
        )

    if errors:
        raise ValueError("; ".join(errors))

    return {
        "lib_name": lib_name,
        "stripped_bytes": len(stripped_bytes),
        "dbg_bytes": len(dbg_bytes),
        "symtab_bytes": d_info["symtab_bytes"],
        "debug_line_bytes": d_info["debug_line_bytes"],
        "build_id": s_info["build_id"],
    }


def write_deterministic_symbols_zip(entries: Sequence[Tuple[str, bytes]], out_path: Path) -> str:
    """Write a bit-for-bit reproducible Play Console debug symbols ZIP archive."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    try:
        with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for arcname, payload in sorted(entries, key=lambda item: item[0]):
                zi = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_DATE_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = FIXED_UNIX_MODE
                zi.create_system = 3  # Unix
                zf.writestr(zi, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    h = hashlib.sha256()
    with out_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_repo_symbols(
    repo_root: Path,
    out_path: Optional[Path],
    verify_only: bool = False,
) -> Tuple[List[Dict[str, object]], Optional[str]]:
    reports: List[Dict[str, object]] = []
    zip_entries: List[Tuple[str, bytes]] = []

    for lib_name, so_rel, dbg_rel in JNI_SYMBOL_TARGETS:
        so_path = repo_root / so_rel
        dbg_path = repo_root / dbg_rel
        if not so_path.is_file():
            raise FileNotFoundError(f"Missing stripped JNI library: {so_path}")
        if not dbg_path.is_file():
            raise FileNotFoundError(f"Missing companion debug symbols: {dbg_path}")
        so_bytes = so_path.read_bytes()
        dbg_bytes = dbg_path.read_bytes()
        rep = verify_pair_bytes(lib_name, so_bytes, dbg_bytes)
        reports.append(rep)
        zip_entries.append((f"arm64-v8a/{lib_name}.dbg", dbg_bytes))

    zip_sha: Optional[str] = None
    if not verify_only:
        assert out_path is not None
        zip_sha = write_deterministic_symbols_zip(zip_entries, out_path)
    return reports, zip_sha


def _build_synthetic_elf64(
    extra_sections: Sequence[Tuple[str, int, bytes]],
    build_id_hex: Optional[str] = "0123456789abcdef0123456789abcdef01234567",
) -> bytes:
    """Build a minimal valid ELF64 AArch64 ET_DYN image for unit self-testing."""
    sec_defs: List[Tuple[str, int, bytes]] = [("", 0, b"")]
    if build_id_hex is not None:
        desc = bytes.fromhex(build_id_hex)
        name = b"GNU\x00"
        note = struct.pack("<III", len(name), len(desc), NT_GNU_BUILD_ID) + name + desc
        if len(note) % 4:
            note += b"\x00" * (4 - (len(note) % 4))
        sec_defs.append((".note.gnu.build-id", SHT_NOTE, note))
    sec_defs.extend(extra_sections)

    shstr_chunks = [b"\x00"]
    name_offsets: List[int] = []
    cur = 1
    for nm, _, _ in sec_defs:
        if not nm:
            name_offsets.append(0)
        else:
            name_offsets.append(cur)
            raw = nm.encode("ascii") + b"\x00"
            shstr_chunks.append(raw)
            cur += len(raw)
    shstr_name_off = cur
    shstr_chunks.append(b".shstrtab\x00")
    shstr_bytes = b"".join(shstr_chunks)
    sec_defs.append((".shstrtab", 3, shstr_bytes))
    name_offsets.append(shstr_name_off)

    body = bytearray(64)
    sec_headers: List[bytes] = []
    for (nm, stype, payload), noff in zip(sec_defs, name_offsets):
        if stype == 0:
            off = 0
            size = 0
        else:
            while len(body) % 8:
                body.append(0)
            off = len(body)
            body.extend(payload)
            size = len(payload)
        sec_headers.append(struct.pack("<IIQQQQIIQQ", noff, stype, 0, 0, off, size, 0, 0, 8, 0))

    while len(body) % 8:
        body.append(0)
    e_shoff = len(body)
    for hdr in sec_headers:
        body.extend(hdr)

    e_ident = ELF_MAGIC + bytes([ELFCLASS64, ELFDATA2LSB, 1]) + bytes(9)
    ehdr = e_ident + struct.pack(
        "<HHIQQQIHHHHHH",
        ET_DYN,
        EM_AARCH64,
        1,
        0,
        0,
        e_shoff,
        0,
        64,
        56,
        0,
        64,
        len(sec_headers),
        len(sec_headers) - 1,
    )
    body[:64] = ehdr
    return bytes(body)


def run_selftest() -> int:
    # 1. Valid stripped .so + valid .so.dbg pair passes
    stripped_ok = _build_synthetic_elf64([])
    dbg_ok = _build_synthetic_elf64(
        [
            (".symtab", SHT_SYMTAB, b"\x00" * 48),
            (".debug_info", 1, b"\x01\x02\x03\x04"),
            (".debug_line", 1, b"\x05\x06\x07\x08"),
        ]
    )
    rep = verify_pair_bytes("libharmony_test.so", stripped_ok, dbg_ok)
    assert rep["build_id"] == "0123456789abcdef0123456789abcdef01234567"
    assert rep["symtab_bytes"] == 48
    assert rep["debug_line_bytes"] == 4

    # 2. Stripped .so still containing .debug_line fails
    unstripped_bad = _build_synthetic_elf64([(".debug_line", 1, b"\x01\x02")])
    try:
        verify_pair_bytes("libharmony_test.so", unstripped_bad, dbg_ok)
        raise AssertionError("Expected failure when stripped .so retains .debug_line")
    except ValueError as exc:
        assert ".debug_line" in str(exc)

    # 3. Companion .so.dbg missing .debug_line fails
    dbg_no_line = _build_synthetic_elf64([(".symtab", SHT_SYMTAB, b"\x00" * 24), (".debug_info", 1, b"\x01")])
    try:
        verify_pair_bytes("libharmony_test.so", stripped_ok, dbg_no_line)
        raise AssertionError("Expected failure when .so.dbg lacks .debug_line")
    except ValueError as exc:
        assert ".debug_line" in str(exc)

    # 4. Mismatched Build-ID fails
    dbg_diff_id = _build_synthetic_elf64(
        [
            (".symtab", SHT_SYMTAB, b"\x00" * 24),
            (".debug_info", 1, b"\x01"),
            (".debug_line", 1, b"\x02"),
        ],
        build_id_hex="fedcba9876543210fedcba9876543210fedcba98",
    )
    try:
        verify_pair_bytes("libharmony_test.so", stripped_ok, dbg_diff_id)
        raise AssertionError("Expected failure on mismatched GNU Build-ID")
    except ValueError as exc:
        assert "Build-ID mismatch" in str(exc)

    # 5. Deterministic ZIP output matches bit-for-bit across runs and input orderings
    with tempfile.TemporaryDirectory(prefix="harmony-sym-selftest-") as td:
        p1 = Path(td) / "a.zip"
        p2 = Path(td) / "b.zip"
        sha1 = write_deterministic_symbols_zip(
            [("arm64-v8a/libb.so.dbg", dbg_ok), ("arm64-v8a/liba.so.dbg", dbg_ok)], p1
        )
        sha2 = write_deterministic_symbols_zip(
            [("arm64-v8a/liba.so.dbg", dbg_ok), ("arm64-v8a/libb.so.dbg", dbg_ok)], p2
        )
        assert sha1 == sha2, f"Non-deterministic ZIP digest: {sha1} vs {sha2}"
        with zipfile.ZipFile(p1, "r") as zf:
            assert zf.namelist() == ["arm64-v8a/liba.so.dbg", "arm64-v8a/libb.so.dbg"]

    print("package_native_debug_symbols.py --selftest: ALL 5 CHECKS PASS")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to harmony-hexagon-v81 repository root",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output Play Console debug symbols ZIP path (default: <repo>/dist/harmony-native-debug-symbols-arm64-v8a.zip)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify stripped .so <-> .so.dbg pairs without writing a ZIP archive",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run built-in synthetic ELF64 & deterministic ZIP self-tests",
    )
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest()

    repo_root = args.repo_root.resolve()
    out_path = args.out
    if out_path is None and not args.verify_only:
        out_path = repo_root / "dist" / "harmony-native-debug-symbols-arm64-v8a.zip"

    reports, zip_sha = package_repo_symbols(repo_root, out_path, verify_only=args.verify_only)
    for r in reports:
        print(
            f"[symbols] OK  {r['lib_name']:30s}  "
            f"stripped={int(r['stripped_bytes']):>9,d} B  "
            f"dbg={int(r['dbg_bytes']):>9,d} B  "
            f"symtab={int(r['symtab_bytes']):>7,d} B  "
            f"debug_line={int(r['debug_line_bytes']):>8,d} B  "
            f"build_id={r['build_id']}"
        )
    if zip_sha is not None and out_path is not None:
        print(
            f"[symbols] Packaged Play Console symbols -> {out_path} "
            f"({out_path.stat().st_size:,d} B, SHA256={zip_sha})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
