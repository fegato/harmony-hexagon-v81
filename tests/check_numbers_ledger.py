#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Schema, integrity, and verbatim-doc cross-check auditor for docs/benchmarks/numbers.json.

Validates the single-source-of-truth machine-readable benchmark receipt ledger:
  1. Strict schema validation on every entry:
     verified_date, hw_target, model_pack, metric, value, unit, condition, source_doc
  2. Rejects NaN, Inf, null, TBD, TODO, unverified, estimated, or placeholder
     strings in live verified entries.
  3. Rejects invalid ISO-8601 dates, duplicate entries, path-traversal / missing
     source_doc paths, CRLF endings, and local-path/secret hygiene leaks.
  4. Cross-checks that every cited numeric value actually exists verbatim (with
     exact digit-boundary matching, supporting comma-grouped integers and
     trailing-zero table formatting) inside its referenced source_doc.

Usage:
  py -3.12 -B tests/check_numbers_ledger.py --self-test
  py -3.12 -B tests/check_numbers_ledger.py
  py -3.12 -B tests/check_numbers_ledger.py --ledger docs/benchmarks/numbers.json --json out.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REQUIRED_FIELDS: Tuple[str, ...] = (
    "verified_date",
    "hw_target",
    "model_pack",
    "metric",
    "value",
    "unit",
    "condition",
    "source_doc",
)

ALLOWED_STATUSES: Set[str] = {
    "verified_live_silicon",
    "verified_ci_gate",
    "verified",
    "measured",
    "live_verified",
    "pass",
}

ALLOWED_CATEGORIES: Set[str] = {
    "llm_prefill",
    "llm_decode",
    "llm_startup",
    "vision",
    "voice_asr",
    "voice_tts",
    "image_gen",
    "ocr",
    "hardware_ceiling",
    "verification_gate",
}

_RE_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RE_PLACEHOLDER_TOKEN = re.compile(
    r"(?:^|[\s,;:/(\[])(?:tbd|todo|fixme|unverified|placeholder|pending|unknown|n/a|nan|inf|\?\?\?)(?:$|[\s,;:/)\]])",
    re.IGNORECASE,
)
_RE_APPROX_PREFIX = re.compile(r"^\s*(?:~|\u2248|approx\.?)\s*", re.IGNORECASE)


def _build_leak_patterns() -> List[Tuple[str, re.Pattern[str]]]:
    p_win = r"[A-Za-z]:\\Us" + r"ers\\|/mnt/[a-z]/Us" + r"ers/"
    p_dai = r"(?i)D:(?:\\|/)A" + r"I(?:\\|/)|/mnt/d/A" + r"I/"
    p_ip192 = r"\b192\." + r"168\.\d{1,3}\.\d{1,3}\b"
    p_hf = r"\bh" + r"f_[A-Za-z0-9]{20,}\b"
    return [
        ("win_user_path", re.compile(p_win, re.IGNORECASE)),
        ("local_d_ai_path", re.compile(p_dai)),
        ("priv_ip_192", re.compile(p_ip192)),
        ("hf_token", re.compile(p_hf)),
    ]


_LEAK_PATTERNS = _build_leak_patterns()


@dataclass
class LedgerAuditReport:
    passed: bool
    ledger_path: str
    entry_count: int
    verified_count: int
    source_docs_checked: int
    failures: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _is_valid_iso_date(val: Any) -> bool:
    if not isinstance(val, str) or not _RE_ISO_DATE.match(val):
        return False
    try:
        datetime.date.fromisoformat(val)
        return True
    except ValueError:
        return False


def _has_placeholder(val: str) -> bool:
    if not val or not val.strip():
        return True
    if _RE_PLACEHOLDER_TOKEN.search(val):
        return True
    if _RE_APPROX_PREFIX.match(val):
        return True
    return False


def _format_number_candidates(val: Any) -> List[str]:
    """Build exact string representations a verified numeric value may take in Markdown."""
    cands: List[str] = []

    def add(s: str) -> None:
        if s and s not in cands:
            cands.append(s)

    if isinstance(val, bool):
        return []

    if isinstance(val, int):
        add(str(val))
        add(f"{val:,}")
        add(f"{val}.0")
        add(f"{val}.00")
        return cands

    if isinstance(val, float):
        if not math.isfinite(val):
            return []
        s = repr(val)
        add(s)
        if val.is_integer():
            iv = int(val)
            add(str(iv))
            add(f"{iv:,}")
        for dec in (1, 2, 3, 4):
            fmt = f"{val:.{dec}f}"
            add(fmt)
            # Also add comma-grouped float (e.g. 1,635.9)
            if abs(val) >= 1000.0:
                add(f"{val:,.{dec}f}")
        # Trim trailing decimal zeros (e.g., 40.10 -> 40.1)
        trimmed = f"{val:.6f}".rstrip("0").rstrip(".")
        add(trimmed)
        if abs(val) >= 1000.0 and "." in trimmed:
            ip, fp = trimmed.split(".", 1)
            add(f"{int(ip):,}.{fp}")
        return cands

    if isinstance(val, str):
        s = val.strip()
        add(s)
        # Support exact numeric range strings like "15.5-16.1" or "15.5–16.1"
        m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(?:-|\u2013|\u2014|\.\.)\s*([+-]?\d+(?:\.\d+)?)\s*$", s)
        if m:
            lo, hi = m.group(1), m.group(2)
            for dash in ("-", "\u2013", "\u2014", ".."):
                add(f"{lo}{dash}{hi}")
                add(f"{lo} {dash} {hi}")
        return cands

    return cands


def _token_present_in_doc(doc_text: str, token: str) -> bool:
    """Verify token appears in doc_text on clean numeric boundaries (so '4' never matches '40')."""
    if not token:
        return False
    esc = re.escape(token)
    starts_num = token[0].isdigit() or token[0] in "+-"
    ends_num = token[-1].isdigit()
    prefix = r"(?<![0-9.])" if starts_num else ""
    suffix = r"(?![0-9])" if ends_num else ""
    pat = re.compile(prefix + esc + suffix)
    return pat.search(doc_text) is not None


def _extract_entries(payload: Any) -> Tuple[Optional[List[Any]], Optional[str]]:
    if isinstance(payload, list):
        return payload, None
    if isinstance(payload, dict):
        for key in ("entries", "benchmarks", "records", "metrics"):
            if key in payload:
                val = payload[key]
                if isinstance(val, list):
                    return val, None
                return None, f"top-level '{key}' must be a JSON array"
        return None, "top-level JSON object missing 'entries' (or 'benchmarks'/'records') array"
    return None, "ledger root must be a JSON object or array"


def _resolve_source_doc(repo_root: Path, source_doc: str) -> Tuple[Optional[Path], Optional[str]]:
    """Resolve repo-relative source_doc path safely (rejecting traversal/absolute paths)."""
    # Strip optional #anchor or :line suffix
    clean = source_doc.split("#", 1)[0].split(":", 1)[0].strip()
    if not clean:
        return None, "empty source_doc path"
    if clean.startswith("/") or clean.startswith("\\") or re.match(r"^[A-Za-z]:", clean):
        return None, f"source_doc must be repo-relative, got {source_doc!r}"
    parts = Path(clean.replace("\\", "/")).parts
    if ".." in parts:
        return None, f"source_doc contains path traversal '..': {source_doc!r}"
    resolved = (repo_root / clean).resolve()
    try:
        resolved.relative_to(repo_root.resolve())
    except ValueError:
        return None, f"source_doc escapes repo root: {source_doc!r}"
    if not resolved.is_file():
        return None, f"referenced source_doc does not exist: {clean!r}"
    return resolved, None


def audit_numbers_ledger(
    ledger_path: Path,
    repo_root: Path,
    check_doc_verbatim: bool = True,
) -> LedgerAuditReport:
    failures: List[str] = []
    warnings: List[str] = []

    if not ledger_path.is_file():
        return LedgerAuditReport(
            passed=False,
            ledger_path=str(ledger_path),
            entry_count=0,
            verified_count=0,
            source_docs_checked=0,
            failures=[f"ledger file not found: {ledger_path}"],
        )

    raw = ledger_path.read_bytes()
    if b"\r\n" in raw:
        failures.append("CRLF line endings detected in ledger JSON (must be LF)")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return LedgerAuditReport(
            passed=False,
            ledger_path=str(ledger_path),
            entry_count=0,
            verified_count=0,
            source_docs_checked=0,
            failures=[f"ledger is not valid UTF-8: {exc}"],
        )

    for lname, rx in _LEAK_PATTERNS:
        m = rx.search(text)
        if m:
            failures.append(f"hygiene leak [{lname}] in ledger: {m.group(0)!r}")

    # Strict JSON parse rejecting non-standard NaN / Infinity tokens
    def _reject_constant(tok: str) -> Any:
        raise ValueError(f"forbidden JSON constant {tok!r} (NaN/Infinity not allowed)")

    try:
        payload = json.loads(text, parse_constant=_reject_constant)
    except Exception as exc:
        return LedgerAuditReport(
            passed=False,
            ledger_path=str(ledger_path),
            entry_count=0,
            verified_count=0,
            source_docs_checked=0,
            failures=[f"invalid JSON in ledger: {exc}"],
        )

    entries, err = _extract_entries(payload)
    if err or entries is None:
        failures.append(err or "failed to extract entries")
        return LedgerAuditReport(
            passed=False,
            ledger_path=str(ledger_path),
            entry_count=0,
            verified_count=0,
            source_docs_checked=0,
            failures=failures,
        )

    if len(entries) == 0:
        failures.append("ledger contains 0 benchmark entries")

    doc_cache: Dict[Path, str] = {}
    seen_ids: Set[str] = set()
    seen_keys: Set[Tuple[str, str, str, str, str]] = set()
    verified_count = 0

    for idx, item in enumerate(entries):
        tag = f"entry[{idx}]"
        if not isinstance(item, dict):
            failures.append(f"{tag}: must be a JSON object")
            continue

        eid = item.get("id")
        if eid is not None:
            if not isinstance(eid, str) or not eid.strip():
                failures.append(f"{tag}: 'id' must be a non-empty string")
            else:
                tag = f"entry[{idx}:{eid}]"
                if eid in seen_ids:
                    failures.append(f"{tag}: duplicate entry id {eid!r}")
                seen_ids.add(eid)

        # Optional status & category field checks: reject unverified/placeholder statuses
        status_val = item.get("status")
        if status_val is not None:
            if not isinstance(status_val, str) or status_val.strip().lower() not in ALLOWED_STATUSES:
                failures.append(f"{tag}: invalid non-verified status {status_val!r}")

        cat_val = item.get("category")
        if cat_val is not None:
            if not isinstance(cat_val, str) or cat_val.strip() not in ALLOWED_CATEGORIES:
                failures.append(f"{tag}: unknown category {cat_val!r}")

        missing = [k for k in REQUIRED_FIELDS if k not in item or item[k] is None]
        if missing:
            failures.append(f"{tag}: missing required field(s): {missing}")
            continue

        # Validate string fields & reject placeholders
        str_ok = True
        for sf in ("hw_target", "model_pack", "metric", "unit", "condition", "source_doc"):
            sv = item[sf]
            if not isinstance(sv, str) or not sv.strip():
                failures.append(f"{tag}: field '{sf}' must be a non-empty string")
                str_ok = False
            elif _has_placeholder(sv):
                failures.append(f"{tag}: field '{sf}' contains forbidden placeholder/unverified token: {sv!r}")
                str_ok = False

        if not _is_valid_iso_date(item["verified_date"]):
            failures.append(f"{tag}: invalid ISO-8601 verified_date {item['verified_date']!r}")
            str_ok = False

        # Validate value (strict finite JSON int/float only — rejects bool/NaN/Inf/string/TBD)
        val = item["value"]
        val_ok = True
        if isinstance(val, bool):
            failures.append(f"{tag}: 'value' cannot be boolean")
            val_ok = False
        elif isinstance(val, (int, float)):
            if not math.isfinite(float(val)):
                failures.append(f"{tag}: 'value' must be finite, got {val!r}")
                val_ok = False
        else:
            failures.append(
                f"{tag}: 'value' must be a finite JSON number (int/float), got {type(val).__name__} ({val!r})"
            )
            val_ok = False

        # Duplicate semantic key check
        if str_ok:
            skey = (
                item["model_pack"].strip(),
                item["hw_target"].strip(),
                item["metric"].strip(),
                item["unit"].strip(),
                item["condition"].strip(),
            )
            if skey in seen_keys:
                failures.append(f"{tag}: duplicate benchmark key {skey}")
            seen_keys.add(skey)

        if not (str_ok and val_ok):
            continue

        # Resolve source_doc and cross-check cited value verbatim
        src_path, path_err = _resolve_source_doc(repo_root, item["source_doc"])
        if path_err or src_path is None:
            failures.append(f"{tag}: {path_err}")
            continue

        if check_doc_verbatim:
            if src_path not in doc_cache:
                doc_cache[src_path] = src_path.read_text(encoding="utf-8", errors="replace")
            doc_txt = doc_cache[src_path]

            # If entry specifies an explicit verbatim token, verify BOTH that it
            # appears verbatim in source_doc AND that it contains the cited value!
            cands = _format_number_candidates(val)
            explicit_tok = (
                item.get("verbatim_token")
                or item.get("source_text")
                or item.get("display_value")
                or item.get("verbatim")
            )
            if isinstance(explicit_tok, str) and explicit_tok.strip():
                if re.fullmatch(r"[+-]?\d+", explicit_tok.strip()):
                    failures.append(
                        f"{tag}: verbatim_token {explicit_tok!r} is a bare integer without unit/context"
                    )
                    continue
                if explicit_tok not in doc_txt:
                    failures.append(
                        f"{tag}: verbatim_token {explicit_tok!r} not found verbatim in {item['source_doc']}"
                    )
                    continue
                if not any(_token_present_in_doc(explicit_tok, c) for c in cands):
                    failures.append(
                        f"{tag}: verbatim_token {explicit_tok!r} does not match numeric value {val!r}"
                    )
                    continue

            if not any(_token_present_in_doc(doc_txt, c) for c in cands):
                failures.append(
                    f"{tag}: cited value {val!r} (checked {cands[:6]}) not found verbatim in {item['source_doc']}"
                )
                continue

        verified_count += 1

    return LedgerAuditReport(
        passed=(len(failures) == 0),
        ledger_path=str(ledger_path),
        entry_count=len(entries),
        verified_count=verified_count,
        source_docs_checked=len(doc_cache),
        failures=failures,
        warnings=warnings,
    )


def run_self_test() -> int:
    passed = 0

    def expect(cond: bool, msg: str) -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"CHECK_NUMBERS_LEDGER SELF-TEST FAILED: {msg}")
        passed += 1

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "docs" / "benchmarks").mkdir(parents=True)
        doc = root / "docs" / "SCORECARD.md"
        doc.write_text(
            "# Scorecard\n"
            "- P=2000 Solo NPU prefill: **514.62 tok/s** (3.886 s)\n"
            "- DFlash2 K=8 + W2 decode: **40.1 tok/s** zero-miss, **33.9 tok/s** wall\n"
            "- Preload ioctls coalesced: 8,135 -> 82\n"
            "- Audio pack size: 294,189,952 B\n"
            "- M=1 decode range: 15.5\u201316.1 tok/s\n"
            "- Vision ViT DSP: 873.15 ms\n",
            encoding="utf-8",
            newline="\n",
        )

        # 1. Clean valid ledger -> PASS
        good_ledger = root / "docs" / "benchmarks" / "numbers.json"
        good_data = {
            "schema_version": 1,
            "license": "Apache-2.0",
            "entries": [
                {
                    "id": "prefill_p2000",
                    "verified_date": "2026-12-21",
                    "hw_target": "SM8850",
                    "model_pack": "Qwen4-35B-A3B-V5A",
                    "metric": "prefill_tok_s",
                    "value": 514.62,
                    "unit": "tok/s",
                    "condition": "P=2000 solo NPU two-pass",
                    "source_doc": "docs/SCORECARD.md",
                },
                {
                    "id": "preload_syncs_before",
                    "verified_date": "2026-12-21",
                    "hw_target": "SM8850",
                    "model_pack": "Qwen4-35B-A3B-V5A",
                    "metric": "preload_dmabuf_syncs_before",
                    "value": 8135,
                    "unit": "ioctls",
                    "condition": "pre-coalesce baseline",
                    "source_doc": "docs/SCORECARD.md",
                },
                {
                    "id": "cohere_size",
                    "verified_date": "2026-12-21",
                    "hw_target": "SM8850",
                    "model_pack": "Cohere-Transcribe-2.0-Nano",
                    "metric": "pack_bytes",
                    "value": 294189952,
                    "unit": "B",
                    "condition": "Q4_0 enc + Q8_0 dec",
                    "source_doc": "docs/SCORECARD.md",
                },
                {
                    "id": "m1_wall_low",
                    "category": "llm_decode",
                    "status": "verified_live_silicon",
                    "verified_date": "2026-12-21",
                    "hw_target": "SM8850",
                    "model_pack": "Qwen4-35B-A3B-V5A",
                    "metric": "decode_m1_wall_tok_s_low",
                    "value": 15.5,
                    "unit": "tok/s",
                    "condition": "M=1 solo decode + W2",
                    "source_doc": "docs/SCORECARD.md",
                    "verbatim_token": "15.5\u201316.1 tok/s",
                },
                {
                    "id": "vision_vit_dsp_ms",
                    "category": "vision",
                    "status": "verified_live_silicon",
                    "verified_date": "2026-12-25",
                    "hw_target": "SM8850",
                    "model_pack": "qwen4_vision_q8.q4v",
                    "metric": "vision_vit_dsp_ms",
                    "value": 873.15,
                    "unit": "ms",
                    "condition": "Vision ViT NPU HTP",
                    "source_doc": "docs/SCORECARD.md",
                    "verbatim_token": "873.15 ms",
                },
            ],
        }
        good_ledger.write_text(json.dumps(good_data, indent=2) + "\n", encoding="utf-8", newline="\n")
        r_ok = audit_numbers_ledger(good_ledger, root)
        expect(r_ok.passed and r_ok.verified_count == 5, f"clean ledger failed: {r_ok}")

        # 2. Missing required field -> FAIL
        bad_missing = dict(good_data, entries=[{k: v for k, v in good_data["entries"][0].items() if k != "condition"}])
        p2 = root / "bad_missing.json"
        p2.write_text(json.dumps(bad_missing) + "\n", encoding="utf-8", newline="\n")
        r2 = audit_numbers_ledger(p2, root)
        expect(not r2.passed and any("missing required" in f for f in r2.failures), f"missing field not caught: {r2}")

        # 3. Forbidden placeholder (TBD / unverified / ~approx) -> FAIL
        e_tbd = dict(good_data["entries"][0], value="TBD")
        e_unv = dict(good_data["entries"][0], id="u2", condition="unverified run")
        p3 = root / "bad_tbd.json"
        p3.write_text(json.dumps({"entries": [e_tbd, e_unv]}) + "\n", encoding="utf-8", newline="\n")
        r3 = audit_numbers_ledger(p3, root)
        expect(not r3.passed and len(r3.failures) >= 2, f"placeholders not caught: {r3}")

        # 4. Forbidden JSON NaN constant -> FAIL
        p4 = root / "bad_nan.json"
        p4.write_text('{"entries":[{"value": NaN}]}\n', encoding="utf-8", newline="\n")
        r4 = audit_numbers_ledger(p4, root)
        expect(not r4.passed and any("NaN" in f for f in r4.failures), f"NaN not caught: {r4}")

        # 5. Fabricated number not in source_doc (plus boundary trap: 4 must NOT match 40.1!) -> FAIL
        e_fab = dict(good_data["entries"][0], value=999.99)
        e_bnd = dict(good_data["entries"][0], id="bnd", metric="fake_4", value=4)
        p5 = root / "bad_fab.json"
        p5.write_text(json.dumps({"entries": [e_fab, e_bnd]}) + "\n", encoding="utf-8", newline="\n")
        r5 = audit_numbers_ledger(p5, root)
        expect(not r5.passed and len(r5.failures) == 2, f"fabricated/boundary numbers not caught: {r5}")

        # 6. Missing source_doc & path traversal -> FAIL
        e_nosrc = dict(good_data["entries"][0], source_doc="docs/DOES_NOT_EXIST.md")
        e_trav = dict(good_data["entries"][0], id="trav", metric="trav_metric", source_doc="../outside.md")
        p6 = root / "bad_src.json"
        p6.write_text(json.dumps({"entries": [e_nosrc, e_trav]}) + "\n", encoding="utf-8", newline="\n")
        r6 = audit_numbers_ledger(p6, root)
        expect(not r6.passed and len(r6.failures) == 2, f"bad source_doc not caught: {r6}")

        # 6b. Non-verified status, mismatched verbatim_token, & bare-integer verbatim_token -> FAIL
        e_badst = dict(good_data["entries"][0], id="st1", metric="m_st", status="projected")
        e_badvt = dict(good_data["entries"][0], id="vt1", metric="m_vt", verbatim_token="514.62 NOT_IN_DOC")
        e_barevt = dict(good_data["entries"][1], id="vt2", metric="m_bare_vt", value=82, verbatim_token="82")
        p6b = root / "bad_st_vt.json"
        p6b.write_text(json.dumps({"entries": [e_badst, e_badvt, e_barevt]}) + "\n", encoding="utf-8", newline="\n")
        r6b = audit_numbers_ledger(p6b, root)
        expect(
            not r6b.passed
            and len(r6b.failures) >= 3
            and any("bare integer" in f for f in r6b.failures),
            f"bad status/verbatim_token not caught: {r6b}",
        )

        # 7. Invalid ISO date & duplicate id -> FAIL
        e_date = dict(good_data["entries"][0], verified_date="2026-02-30")
        p7 = root / "bad_dup.json"
        p7.write_text(
            json.dumps({"entries": [good_data["entries"][0], good_data["entries"][0], e_date]}) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        r7 = audit_numbers_ledger(p7, root)
        expect(
            not r7.passed
            and any("duplicate" in f for f in r7.failures)
            and any("verified_date" in f for f in r7.failures),
            f"dup/date not caught: {r7}",
        )

        # 8. CRLF rejection -> FAIL
        p8 = root / "bad_crlf.json"
        p8.write_bytes((json.dumps(good_data) + "\r\n").encode("utf-8"))
        r8 = audit_numbers_ledger(p8, root)
        expect(not r8.passed and any("CRLF" in f for f in r8.failures), f"CRLF not caught: {r8}")

    # 9. Self-hygiene check on this script
    self_raw = Path(__file__).resolve().read_bytes()
    expect(b"\r\n" not in self_raw, "CRLF detected in check_numbers_ledger.py")
    expect(b"SPDX-License-Identifier: Apache-2.0" in self_raw[:512], "SPDX missing")

    print(f"CHECK_NUMBERS_LEDGER SELF-TEST PASS: {passed}/{passed} checks passed.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    repo_default = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Validate docs/benchmarks/numbers.json schema & verbatim doc parity.")
    ap.add_argument("--repo-root", default=str(repo_default), help="Path to repo root")
    ap.add_argument("--ledger", default="docs/benchmarks/numbers.json", help="Path to numbers.json (relative or abs)")
    ap.add_argument("--no-doc-check", action="store_true", help="Skip verbatim source_doc number cross-check")
    ap.add_argument("--json", dest="json_out", help="Optional path to write JSON audit report")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    repo_root = Path(args.repo_root).resolve()
    lp = Path(args.ledger)
    if not lp.is_absolute():
        lp = (repo_root / lp).resolve()

    rep = audit_numbers_ledger(lp, repo_root, check_doc_verbatim=(not args.no_doc_check))
    status = "PASS" if rep.passed else "FAIL"
    print(
        f"[{status}] numbers_ledger ({rep.ledger_path}): "
        f"verified={rep.verified_count}/{rep.entry_count} docs={rep.source_docs_checked} "
        f"failures={len(rep.failures)}"
    )
    for f in rep.failures:
        print(f"  - {f}")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(asdict(rep), indent=2) + "\n", encoding="utf-8", newline="\n")

    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
