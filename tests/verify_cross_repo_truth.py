#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Canonical 4-Repo Source-of-Truth Cryptographic, License & Link Verifier.

Independently verifies consistency across all four cross-connected Harmony
repositories strictly read-only:
  1. midhatn/harmony-hexagon-v81          (Bare-Metal Engine & Quant Toolchain)
  2. midhatn/harmony-android              (Android Play & Sideload App)
  3. MidhatN/Qwen4-35B-A3B-HexagonV81     (Hugging Face Model Weights Hub)
  4. midhatn/harmony_mcp                  (Zero-Cloud Go MCP Server & Hub)

Checks:
  (a) ENGINE_VERSION.json engine_commit and 11/11 artifact SHA-256s match
      harmony-hexagon-v81 release assets / SHA256SUMS.txt (or local builds).
  (b) All Android Kotlin catalog SHA-256 & byte-size pins (ModelCatalog.kt,
      ImageModelCatalog.kt, AudioModelCatalog.kt) match live HF tree,
      manifest.json, and SHA256SUMS.
  (c) harmony_mcp release checksums.txt matches GitHub Release asset digests.
  (d) Canonical Apache-2.0 LICENSE and AUDARAI_OPEN_LICENSE_1_0.txt byte-parity
      across Engine, Android, and HF repositories.
  (e) Zero broken local Markdown links/anchors (and optional --check-urls
      live HTTP 200 verification for core external URLs).

Usage:
  python3 tests/verify_cross_repo_truth.py --self-test
  python3 tests/verify_cross_repo_truth.py --live
  python3 tests/verify_cross_repo_truth.py --live --check-urls
  python3 tests/verify_cross_repo_truth.py --local
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ENGINE_REPO = "midhatn/harmony-hexagon-v81"
ANDROID_REPO = "midhatn/harmony-android"
MCP_REPO = "midhatn/harmony_mcp"
HF_REPO = "MidhatN/Qwen4-35B-A3B-HexagonV81"

DEFAULT_ENGINE_TAG = "v3.0.1"
DEFAULT_ANDROID_TAG = "v3.0.1"
DEFAULT_MCP_TAG = "v1.2.0"

CANONICAL_APACHE2_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
CANONICAL_AUDARAI_SHA256 = "c7e7c38af48d7750bc2afba214d7b4e6d769fd7887ec4d9bffcfbfaf1766d16e"

USER_AGENT = "Harmony-CrossRepo-Truth-Verifier/1.0 (+https://github.com/midhatn/harmony-hexagon-v81)"


@dataclass
class CheckResult:
    name: str
    passed: bool
    summary: str
    failures: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Hashing, HTTP & Git Helpers
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> Tuple[int, str]:
    h = hashlib.sha256()
    n = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            n += len(chunk)
            h.update(chunk)
    return n, h.hexdigest()


def _http_headers(url: str) -> Dict[str, str]:
    hdrs = {"User-Agent": USER_AGENT}
    if "api.github.com" in url:
        hdrs["Accept"] = "application/vnd.github+json"
        tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
        if tok.strip():
            hdrs["Authorization"] = f"Bearer {tok.strip()}"
    elif "huggingface.co" in url:
        tok = os.environ.get("HF_TOKEN") or ""
        if tok.strip():
            hdrs["Authorization"] = f"Bearer {tok.strip()}"
    return hdrs


def http_get_bytes(url: str, timeout: int = 25, retries: int = 2) -> Tuple[int, bytes, str]:
    last_err = ""
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers=_http_headers(url))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read(), resp.geturl()
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503, 504) and attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            return e.code, b"", getattr(e, "url", url)
        except Exception as e:
            last_err = str(e)
            if attempt < retries:
                time.sleep(1.0)
                continue
    return -1, last_err.encode("utf-8", errors="replace"), url


def http_get_json(url: str, timeout: int = 25) -> Tuple[int, Any]:
    st, data, _ = http_get_bytes(url, timeout=timeout)
    if st != 200:
        return st, None
    try:
        return st, json.loads(data.decode("utf-8"))
    except Exception:
        return -2, None


def http_probe_url(url: str, timeout: int = 18, retries: int = 2) -> Dict[str, Any]:
    for attempt in range(retries + 1):
        for method in ("HEAD", "GET"):
            hdrs = _http_headers(url)
            if method == "GET":
                hdrs["Range"] = "bytes=0-1023"
            req = urllib.request.Request(url, headers=hdrs, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return {
                        "url": url,
                        "status": resp.status,
                        "final_url": resp.geturl(),
                        "method": method,
                        "error": "",
                    }
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
                    break
                if method == "HEAD" and e.code in (400, 403, 405, 501, 503):
                    continue
                return {
                    "url": url,
                    "status": e.code,
                    "final_url": getattr(e, "url", url),
                    "method": method,
                    "error": str(e),
                }
            except Exception as e:
                if method == "HEAD":
                    continue
                if attempt < retries:
                    time.sleep(1.0)
                    break
                return {
                    "url": url,
                    "status": -1,
                    "final_url": url,
                    "method": method,
                    "error": str(e),
                }
    return {"url": url, "status": -1, "final_url": url, "method": "GET", "error": "exhausted"}


def git_rev_parse(repo_dir: Path, ref: str = "HEAD") -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", ref],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def git_ls_files(repo_dir: Path) -> List[str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "ls-files"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        return []


def parse_sha256sums_text(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line.strip())
        if m:
            out[m.group(2).strip()] = m.group(1).lower()
    return out


# ---------------------------------------------------------------------------
# Markdown Link & Anchor Verifier
# ---------------------------------------------------------------------------

def slugify_gfm(heading: str) -> str:
    s = re.sub(r"`([^`]*)`", r"\1", heading)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"[*_~]", "", s)
    s = s.strip().lower()
    out = [ch for ch in s if ch.isalnum() or ch in (" ", "-", "_")]
    return re.sub(r" ", "-", "".join(out))


def extract_gfm_anchors(md_text: str) -> Set[str]:
    anchors: Set[str] = set()
    counts: Dict[str, int] = {}
    in_fence = False
    for line in md_text.splitlines():
        st = line.strip()
        if st.startswith("```") or st.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", line)
        if m:
            base = slugify_gfm(m.group(1))
            idx = counts.get(base, 0)
            counts[base] = idx + 1
            anchors.add(base if idx == 0 else f"{base}-{idx}")
    return anchors


def extract_markdown_link_targets(line: str) -> List[str]:
    """Extract targets from normal `[text](target)` and badge `[![alt](img)](target)` links.

    Uses linear-time regexes and ignores inline backtick code spans.
    """
    targets: List[str] = []
    clean = re.sub(r"`[^`]*`", "", line)
    badge_re = re.compile(r"\[!\[[^\]]*\]\([^()]*(?:\([^()]*\)[^()]*)*\)\]\(([^)]+)\)")
    for m in badge_re.finditer(clean):
        targets.append(m.group(1).strip().split()[0].strip("<>"))
    stripped = badge_re.sub("", clean)
    for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", stripped):
        targets.append(m.group(1).strip().split()[0].strip("<>"))
    return targets


def clean_url(raw: str) -> str:
    u = raw.strip()
    while u and u[-1] in ".,;:!?'\"`>]}":
        u = u[:-1]
    while u.endswith(")") and u.count(")") > u.count("("):
        u = u[:-1]
    return u


def is_placeholder_or_local_url(url: str) -> bool:
    low = url.lower()
    if any(
        tok in low
        for tok in (
            "<", ">", "${", "{{", "127.0.0.1", "localhost", "192.168.", "10.0.",
            "your-host.example", "pc.tail.ts.net", "example.com", "example.org",
            "[a-za-z", "%s", "...", "\\s+",
            "schemas.android.com/apk/res/android", "www.w3.org/2000/svg",
        )
    ):
        return True
    parsed = urllib.parse.urlparse(url)
    return (not parsed.netloc) or ("." not in parsed.netloc) or ("*" in parsed.netloc)


def audit_markdown_files(
    repo_label: str,
    root: Optional[Path],
    md_items: Sequence[Tuple[str, str]],
    hf_tree_paths: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, str]], Dict[str, List[str]]]:
    """Audit (relpath, text) markdown documents for broken local links and extract external URLs."""
    url_re = re.compile(r"https?://[^\s<>\"'`\)\]]+")
    broken_local: List[Dict[str, str]] = []
    ext_urls: Dict[str, List[str]] = defaultdict(list)
    anchor_cache: Dict[str, Set[str]] = {}

    def get_anchors_text(key: str, text: str) -> Set[str]:
        if key not in anchor_cache:
            anchor_cache[key] = extract_gfm_anchors(text)
        return anchor_cache[key]

    def get_anchors_file(p: Path) -> Set[str]:
        key = str(p.resolve())
        if key not in anchor_cache:
            try:
                anchor_cache[key] = extract_gfm_anchors(p.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                anchor_cache[key] = set()
        return anchor_cache[key]

    for rel, txt in md_items:
        in_fence = False
        for lineno, line in enumerate(txt.splitlines(), 1):
            st = line.strip()
            if st.startswith("```") or st.startswith("~~~"):
                in_fence = not in_fence
            loc = f"{repo_label}:{rel}:{lineno}"
            for m in url_re.finditer(line):
                u = clean_url(m.group(0))
                if u and not is_placeholder_or_local_url(u):
                    ext_urls[u].append(loc)
            if in_fence:
                continue
            for target in extract_markdown_link_targets(line):
                if not target or target.startswith(("http://", "https://", "mailto:", "data:")):
                    continue
                if target.startswith("#"):
                    anc = target[1:]
                    if anc and anc not in get_anchors_text(rel, txt):
                        broken_local.append({"loc": loc, "target": target, "reason": "missing_same_file_anchor"})
                    continue
                path_part, _, frag = target.partition("#")
                unq = urllib.parse.unquote(path_part)
                if hf_tree_paths is not None:
                    norm = unq.lstrip("./").rstrip("/")
                    exists = (norm in hf_tree_paths) or any(p.startswith(norm + "/") for p in hf_tree_paths)
                    if not exists:
                        broken_local.append({"loc": loc, "target": target, "reason": "missing_in_hf_tree"})
                    continue
                if root is None:
                    continue
                dest = ((root / rel).parent / unq).resolve()
                if not dest.exists():
                    broken_local.append({"loc": loc, "target": target, "reason": "missing_file"})
                elif frag and not re.fullmatch(r"L\d+(?:-L\d+)?", frag):
                    if dest.is_file() and dest.suffix.lower() == ".md":
                        if frag not in get_anchors_file(dest):
                            broken_local.append({"loc": loc, "target": target, "reason": "missing_target_anchor"})
    return broken_local, ext_urls


# ---------------------------------------------------------------------------
# Kotlin Catalog Parser (ModelCatalog.kt / ImageModelCatalog.kt / AudioModelCatalog.kt)
# ---------------------------------------------------------------------------

def parse_kotlin_catalog_texts(texts: Dict[str, str]) -> List[Dict[str, Any]]:
    """Extract all pinned (filename, size_bytes, sha256) entries from Kotlin catalog sources."""
    consts: Dict[str, Any] = {}
    str_const_re = re.compile(
        r'const\s+val\s+([A-Z0-9_]+)(?:\s*:\s*String)?\s*=\s*\n?\s*"([^"]*)"',
        re.MULTILINE,
    )
    num_const_re = re.compile(
        r"const\s+val\s+([A-Z0-9_]+)(?:\s*:\s*(?:Long|Int))?\s*=\s*\n?\s*([0-9_]+)L?\b",
        re.MULTILINE,
    )
    for txt in texts.values():
        for m in str_const_re.finditer(txt):
            consts[m.group(1)] = m.group(2)
        for m in num_const_re.finditer(txt):
            consts[m.group(1)] = int(m.group(2).replace("_", ""))

    pack_props: Dict[str, str] = {}
    pack_re = re.compile(r"val\s+([A-Z0-9_]+)\s*=\s*ImageModelPack\s*\((.*?)\n\s*\)", re.DOTALL)
    for txt in texts.values():
        for pm in pack_re.finditer(txt):
            pname, pbody = pm.group(1), pm.group(2)
            for field_name in ("ditFilename", "teFilename", "vaeFilename", "tokenizerFilename"):
                fm = re.search(rf'\b{field_name}\s*=\s*(?:"([^"]*)"|([A-Z0-9_]+))', pbody)
                if fm:
                    val = fm.group(1) if fm.group(1) is not None else str(consts.get(fm.group(2), fm.group(2)))
                    pack_props[f"{pname}.{field_name}"] = val

    def expand_template(s: str) -> str:
        def repl(m: re.Match[str]) -> str:
            k = m.group(1) or m.group(2)
            return str(consts.get(k, m.group(0)))
        return re.sub(r"\$\{([A-Z0-9_]+)\}|\$([A-Z0-9_]+)", repl, s)

    def resolve_val(expr: str) -> Any:
        expr = expr.strip()
        if expr in pack_props:
            return pack_props[expr]
        if expr.startswith('"') and expr.endswith('"'):
            return expand_template(expr[1:-1])
        if re.fullmatch(r"[0-9_]+L?", expr):
            return int(expr.rstrip("L").replace("_", ""))
        short = expr.split(".")[-1]
        if short in consts:
            return consts[short]
        return expr

    pins: List[Dict[str, Any]] = []
    block_re = re.compile(r"(ModelArtifact|AudioModelPack)\s*\((.*?)\n\s*\)", re.DOTALL)
    for fname, txt in texts.items():
        for m in block_re.finditer(txt):
            kind, body = m.group(1), m.group(2)
            fields: Dict[str, Any] = {}
            for key in (
                "id", "filename", "sizeBytes", "sha256", "expectedSha256",
                "companionFilename", "companionSizeBytes", "companionSha256",
            ):
                fm = re.search(rf"\b{key}\s*=\s*\n?\s*([^\n,]+)", body)
                if fm:
                    fields[key] = resolve_val(fm.group(1))
            fn = fields.get("filename")
            if not isinstance(fn, str) or "." not in fn or "${" in fn:
                continue
            pins.append({
                "source": fname,
                "kind": kind,
                "id": fields.get("id", ""),
                "filename": fn,
                "size_bytes": fields.get("sizeBytes"),
                "sha256": str(fields.get("sha256") or fields.get("expectedSha256") or "").lower(),
            })
            cfn = fields.get("companionFilename")
            if isinstance(cfn, str) and "." in cfn and "${" not in cfn:
                pins.append({
                    "source": fname,
                    "kind": kind + ".companion",
                    "id": f"{fields.get('id', '')}_manifest",
                    "filename": cfn,
                    "size_bytes": fields.get("companionSizeBytes"),
                    "sha256": str(fields.get("companionSha256") or "").lower(),
                })
    return pins


# ---------------------------------------------------------------------------
# Core Verification Checks (a) - (e)
# ---------------------------------------------------------------------------

def verify_engine_version_pins(
    ev_root: Dict[str, Any],
    ev_asset: Optional[Dict[str, Any]],
    expected_engine_commit: Optional[str],
    engine_release_assets: Optional[Dict[str, Dict[str, Any]]],
    engine_release_sums: Optional[Dict[str, str]],
    engine_dir: Optional[Path],
    android_dir: Optional[Path],
) -> CheckResult:
    failures: List[str] = []
    checked = 0

    if ev_asset is not None and ev_root != ev_asset:
        failures.append("ENGINE_VERSION.json differs from app/src/main/assets/ENGINE_VERSION.json")

    pinned_commit = str(ev_root.get("engine_commit") or "")
    if expected_engine_commit and pinned_commit != expected_engine_commit:
        failures.append(
            f"engine_commit drift: ENGINE_VERSION.json={pinned_commit} != engine={expected_engine_commit}"
        )

    artifacts = ev_root.get("artifacts") or {}
    for key, art in artifacts.items():
        checked += 1
        fn = art["filename"]
        exp_sz = int(art["size_bytes"])
        exp_sha = str(art["sha256"]).lower()

        # Check local staged file in Android repo if available
        if android_dir is not None:
            sp = android_dir / art["stage_relpath"]
            if sp.is_file():
                sz, dig = sha256_file(sp)
                if sz != exp_sz or dig != exp_sha:
                    failures.append(f"android staged {fn}: expected ({exp_sz}, {exp_sha[:12]}), got ({sz}, {dig[:12]})")

        # Check local built artifact in Engine repo if available
        if engine_dir is not None:
            ep = engine_dir / art["local_relpath"]
            if ep.is_file():
                sz, dig = sha256_file(ep)
                if sz != exp_sz or dig != exp_sha:
                    failures.append(f"engine build {fn}: expected ({exp_sz}, {exp_sha[:12]}), got ({sz}, {dig[:12]})")

        # Check GitHub Release asset digest & SHA256SUMS.txt if available (live mode)
        if engine_release_assets is not None:
            if not engine_release_assets:
                failures.append("harmony-hexagon-v81 GitHub Release has 0 attached assets")
                engine_release_assets = None  # report once
            else:
                asset = engine_release_assets.get(fn)
                if asset is None:
                    failures.append(f"engine release missing asset: {fn}")
                else:
                    api_dig = str(asset.get("digest") or "").replace("sha256:", "").lower()
                    api_sz = int(asset.get("size", -1))
                    if api_sz != exp_sz:
                        failures.append(f"engine release asset {fn} size={api_sz} != {exp_sz}")
                    if api_dig:
                        if api_dig != exp_sha:
                            failures.append(f"engine release asset {fn} sha256={api_dig[:12]} != {exp_sha[:12]}")
                    elif engine_release_sums and fn in engine_release_sums:
                        if engine_release_sums[fn] != exp_sha:
                            failures.append(
                                f"engine release SHA256SUMS.txt {fn} sha256={engine_release_sums[fn][:12]} != {exp_sha[:12]}"
                            )
                    else:
                        failures.append(
                            f"engine release asset {fn} missing GitHub API digest and SHA256SUMS.txt fallback"
                        )
        if engine_release_sums:
            sum_dig = engine_release_sums.get(fn)
            if sum_dig is not None and sum_dig != exp_sha:
                failures.append(f"engine release SHA256SUMS.txt {fn} sha256={sum_dig[:12]} != {exp_sha[:12]}")

    return CheckResult(
        name="engine_version_pins",
        passed=(len(failures) == 0),
        summary=f"artifacts={checked} engine_commit={pinned_commit[:12]} failures={len(failures)}",
        failures=failures,
        details={"pinned_commit": pinned_commit, "expected_commit": expected_engine_commit, "artifacts_checked": checked},
    )


def verify_kotlin_and_hf_parity(
    kotlin_pins: List[Dict[str, Any]],
    hf_tree: Dict[str, Dict[str, Any]],
    hf_manifest: Dict[str, Any],
    hf_sums: Dict[str, str],
    hf_non_lfs_hashes: Dict[str, Tuple[int, str]],
) -> CheckResult:
    failures: List[str] = []

    def gt(fn: str) -> Tuple[bool, Optional[int], Optional[str]]:
        if fn not in hf_tree:
            return False, None, None
        item = hf_tree[fn]
        sz = item.get("size")
        lfs = item.get("lfs") or {}
        if lfs.get("oid"):
            return True, int(sz), str(lfs["oid"]).lower()
        if fn in hf_non_lfs_hashes and hf_non_lfs_hashes[fn][0] >= 0:
            return True, int(sz), hf_non_lfs_hashes[fn][1]
        return True, int(sz), None

    # 1. HF SHA256SUMS vs live HF tree
    for fn, exp_sha in hf_sums.items():
        exists, _, live_sha = gt(fn)
        if not exists:
            failures.append(f"HF SHA256SUMS file missing from live tree: {fn}")
        elif live_sha and live_sha != exp_sha:
            failures.append(f"HF SHA256SUMS mismatch for {fn}: sums={exp_sha[:12]} live={live_sha[:12]}")

    # 2. HF manifest.json vs live HF tree & SHA256SUMS (always cross-check manifest vs SHA256SUMS even when live_sha is None!)
    manifest_files: Set[str] = set()
    manifest_sha_map: Dict[str, str] = {}
    manifest_sz_map: Dict[str, int] = {}
    for entry in hf_manifest.get("files") or []:
        pairs = [(entry.get("filename"), entry.get("size_bytes"), entry.get("sha256"))]
        if entry.get("companion_filename"):
            pairs.append((
                entry.get("companion_filename"),
                entry.get("companion_size_bytes"),
                entry.get("companion_sha256"),
            ))
        for fn, sz, sha in pairs:
            if not fn:
                continue
            manifest_files.add(fn)
            sha_l = str(sha).lower() if sha else ""
            if sha_l:
                manifest_sha_map[fn] = sha_l
            if sz is not None:
                manifest_sz_map[fn] = int(sz)
            exists, live_sz, live_sha = gt(fn)
            if not exists:
                failures.append(f"HF manifest.json file missing from live tree: {fn}")
                continue
            if sz is not None and live_sz is not None and int(sz) != live_sz:
                failures.append(f"HF manifest.json size mismatch for {fn}: manifest={sz} live={live_sz}")
            if sha_l and live_sha and sha_l != live_sha:
                failures.append(f"HF manifest.json sha256 mismatch for {fn}: manifest={sha_l[:12]} live={live_sha[:12]}")
            if fn not in hf_sums:
                failures.append(f"HF manifest.json file missing from SHA256SUMS: {fn}")
            elif sha_l and hf_sums[fn] != sha_l:
                failures.append(
                    f"HF manifest.json vs SHA256SUMS mismatch for {fn}: manifest={sha_l[:12]} sums={hf_sums[fn][:12]}"
                )

    # 3. Android Kotlin catalog pins vs live HF tree, SHA256SUMS & manifest.json
    kt_ok = 0
    for pin in kotlin_pins:
        fn = pin["filename"]
        exists, live_sz, live_sha = gt(fn)
        if not exists:
            failures.append(f"Kotlin pin {pin['source']}:{pin['id']} ({fn}) missing from live HF tree")
            continue
        bad = False
        if isinstance(pin.get("size_bytes"), int):
            if live_sz is not None and pin["size_bytes"] != live_sz:
                failures.append(f"Kotlin pin {fn} size={pin['size_bytes']} != HF {live_sz}")
                bad = True
            if fn in manifest_sz_map and pin["size_bytes"] != manifest_sz_map[fn]:
                failures.append(f"Kotlin pin {fn} size={pin['size_bytes']} != manifest {manifest_sz_map[fn]}")
                bad = True
        sha = str(pin.get("sha256") or "").lower()
        if len(sha) != 64:
            failures.append(f"Kotlin pin {pin['source']}:{pin['id']} ({fn}) missing 64-hex SHA-256")
            bad = True
        else:
            if live_sha and sha != live_sha:
                failures.append(f"Kotlin pin {fn} sha256={sha[:12]} != HF {live_sha[:12]}")
                bad = True
            if fn in hf_sums and sha != hf_sums[fn]:
                failures.append(f"Kotlin pin {fn} sha256={sha[:12]} != SHA256SUMS {hf_sums[fn][:12]}")
                bad = True
            if fn in manifest_sha_map and sha != manifest_sha_map[fn]:
                failures.append(f"Kotlin pin {fn} sha256={sha[:12]} != manifest {manifest_sha_map[fn][:12]}")
                bad = True
        if not bad:
            kt_ok += 1

    return CheckResult(
        name="kotlin_and_hf_parity",
        passed=(len(failures) == 0),
        summary=(
            f"kotlin_pins={kt_ok}/{len(kotlin_pins)} hf_sums={len(hf_sums)} "
            f"hf_manifest_files={len(manifest_files)} failures={len(failures)}"
        ),
        failures=failures,
        details={
            "kotlin_pins_ok": kt_ok,
            "kotlin_pins_total": len(kotlin_pins),
            "hf_sums_count": len(hf_sums),
            "hf_manifest_files": len(manifest_files),
        },
    )


def verify_mcp_release_checksums(
    sums_map: Dict[str, str],
    release_assets: Dict[str, Dict[str, Any]],
) -> CheckResult:
    failures: List[str] = []
    if not sums_map:
        failures.append("harmony_mcp checksums.txt empty or unavailable")
    matched = 0
    for fn, exp_sha in sums_map.items():
        asset = release_assets.get(fn)
        if asset is None:
            failures.append(f"harmony_mcp checksums.txt entry missing from release assets: {fn}")
            continue
        api_dig = str(asset.get("digest") or "").replace("sha256:", "").lower()
        if not api_dig:
            failures.append(f"harmony_mcp {fn}: missing GitHub API sha256 digest on release asset")
        elif api_dig != exp_sha:
            failures.append(f"harmony_mcp {fn}: checksums.txt={exp_sha[:12]} != release={api_dig[:12]}")
        else:
            matched += 1
    return CheckResult(
        name="mcp_release_checksums",
        passed=(len(failures) == 0),
        summary=f"matched={matched}/{len(sums_map)} failures={len(failures)}",
        failures=failures,
    )


def verify_license_parity(
    apache_files: Dict[str, Optional[bytes]],
    audar_files: Dict[str, Optional[bytes]],
    mcp_license: Optional[bytes] = None,
) -> CheckResult:
    failures: List[str] = []
    details: Dict[str, Any] = {}

    for label, data in apache_files.items():
        if data is None:
            failures.append(f"{label} LICENSE missing or unreachable")
            continue
        dig = sha256_bytes(data)
        details[f"{label}:LICENSE"] = {"size": len(data), "sha256": dig}
        if dig != CANONICAL_APACHE2_SHA256:
            failures.append(
                f"{label} LICENSE sha256={dig[:12]} (size={len(data)}) != canonical Apache-2.0 {CANONICAL_APACHE2_SHA256[:12]}"
            )

    for label, data in audar_files.items():
        if data is None:
            failures.append(f"{label} AUDARAI_OPEN_LICENSE_1_0.txt missing or unreachable")
            continue
        dig = sha256_bytes(data)
        details[f"{label}:AUDAR"] = {"size": len(data), "sha256": dig}
        if dig != CANONICAL_AUDARAI_SHA256:
            failures.append(
                f"{label} AUDARAI_OPEN_LICENSE_1_0.txt sha256={dig[:12]} != canonical {CANONICAL_AUDARAI_SHA256[:12]}"
            )

    if mcp_license is not None:
        txt = mcp_license.decode("utf-8", errors="replace")
        details["mcp:LICENSE"] = {"size": len(mcp_license), "sha256": sha256_bytes(mcp_license)}
        if "MIT License" not in txt:
            failures.append("harmony_mcp LICENSE does not contain 'MIT License'")

    return CheckResult(
        name="license_byte_parity",
        passed=(len(failures) == 0),
        summary=f"apache={len(apache_files)} audar={len(audar_files)} failures={len(failures)}",
        failures=failures,
        details=details,
    )


# ---------------------------------------------------------------------------
# Auto-Discovery & Orchestration (--local / --live)
# ---------------------------------------------------------------------------

def _discover_sibling(parent: Path, names: Sequence[str]) -> Optional[Path]:
    for n in names:
        cand = parent / n
        if cand.is_dir():
            return cand
    return None


def _github_tag_commit(repo: str, tag: str) -> Optional[str]:
    st, data = http_get_json(f"https://api.github.com/repos/{repo}/git/ref/tags/{tag}")
    if st != 200 or not isinstance(data, dict):
        return None
    obj = data.get("object") or {}
    sha = obj.get("sha")
    if obj.get("type") == "tag" and sha:
        st2, tag_obj = http_get_json(f"https://api.github.com/repos/{repo}/git/tags/{sha}")
        if st2 == 200 and isinstance(tag_obj, dict):
            return (tag_obj.get("object") or {}).get("sha")
    return sha


def _github_release_assets(repo: str, tag: str) -> Tuple[Optional[Dict[str, Dict[str, Any]]], Optional[Dict[str, str]]]:
    st, rel = http_get_json(f"https://api.github.com/repos/{repo}/releases/tags/{tag}")
    if st != 200 or not isinstance(rel, dict):
        return None, None
    assets = {a["name"]: a for a in (rel.get("assets") or [])}
    sums: Optional[Dict[str, str]] = None
    for sname in ("SHA256SUMS.txt", "checksums.txt"):
        if sname in assets and assets[sname].get("browser_download_url"):
            s_st, s_bytes, _ = http_get_bytes(assets[sname]["browser_download_url"])
            if s_st == 200:
                sums = parse_sha256sums_text(s_bytes.decode("utf-8", errors="replace"))
            break
    return assets, sums


def run_verification(args: argparse.Namespace) -> List[CheckResult]:
    results: List[CheckResult] = []
    live = bool(args.live)

    engine_dir = Path(args.engine_dir).resolve() if args.engine_dir else (
        None if live else Path(__file__).resolve().parent.parent
    )
    parent = engine_dir.parent if engine_dir is not None else None
    android_dir = Path(args.android_dir).resolve() if args.android_dir else (
        _discover_sibling(parent, ("harmony-android", "harmony-android-stage")) if (parent and not live) else None
    )
    mcp_dir = Path(args.mcp_dir).resolve() if args.mcp_dir else (
        _discover_sibling(parent, ("harmony_mcp", "harmony-mcp")) if (parent and not live) else None
    )
    hf_dir = Path(args.hf_dir).resolve() if args.hf_dir else (
        _discover_sibling(parent, ("harmony-hf-stage", "Qwen4-35B-A3B-HexagonV81")) if (parent and not live) else None
    )

    def read_repo_file(local_dir: Optional[Path], gh_repo: str, ref: str, rel: str) -> Optional[bytes]:
        if local_dir is not None and (local_dir / rel).is_file():
            return (local_dir / rel).read_bytes()
        if args.offline:
            return None
        url = f"https://raw.githubusercontent.com/{gh_repo}/{ref}/{rel}"
        st, data, _ = http_get_bytes(url)
        return data if st == 200 else None

    # 1. Load HF live tree, manifest.json, SHA256SUMS
    hf_tree: Dict[str, Dict[str, Any]] = {}
    if args.hf_tree_json and Path(args.hf_tree_json).is_file():
        items = json.loads(Path(args.hf_tree_json).read_text(encoding="utf-8"))
        hf_tree = {i["path"]: i for i in items if i.get("type") == "file"}
    elif not args.offline:
        st, items = http_get_json(f"https://huggingface.co/api/models/{HF_REPO}/tree/main?recursive=true")
        if st == 200 and isinstance(items, list):
            hf_tree = {i["path"]: i for i in items if i.get("type") == "file"}

    def read_hf_file(rel: str) -> Optional[bytes]:
        if hf_dir is not None and (hf_dir / rel).is_file():
            return (hf_dir / rel).read_bytes()
        if args.offline:
            return None
        url = f"https://huggingface.co/{HF_REPO}/resolve/main/{urllib.parse.quote(rel)}"
        st, data, _ = http_get_bytes(url)
        return data if st == 200 else None

    hf_manifest_b = read_hf_file("manifest.json")
    hf_sums_b = read_hf_file("SHA256SUMS")
    hf_manifest = json.loads(hf_manifest_b.decode("utf-8")) if hf_manifest_b else {}
    hf_sums = parse_sha256sums_text(hf_sums_b.decode("utf-8", errors="replace")) if hf_sums_b else {}

    # Compute exact hashes for small non-LFS files referenced by HF SHA256SUMS/manifest
    non_lfs_targets: Set[str] = set()
    for fn in hf_sums:
        if fn in hf_tree and "lfs" not in hf_tree[fn] and int(hf_tree[fn].get("size", 0)) <= 2_000_000:
            non_lfs_targets.add(fn)
    hf_non_lfs_hashes: Dict[str, Tuple[int, str]] = {}
    if non_lfs_targets and not args.offline:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(read_hf_file, fn): fn for fn in sorted(non_lfs_targets)}
            for fut in concurrent.futures.as_completed(futs):
                fn = futs[fut]
                raw = fut.result()
                if raw is not None:
                    hf_non_lfs_hashes[fn] = (len(raw), sha256_bytes(raw))

    # 2. Check (a): ENGINE_VERSION.json vs Engine commit + release assets / local builds
    ev_root_b = read_repo_file(android_dir, ANDROID_REPO, args.android_ref, "ENGINE_VERSION.json")
    ev_asset_b = read_repo_file(android_dir, ANDROID_REPO, args.android_ref, "app/src/main/assets/ENGINE_VERSION.json")
    if ev_root_b is None:
        results.append(CheckResult("engine_version_pins", False, "could not load ENGINE_VERSION.json", ["missing ENGINE_VERSION.json"]))
    else:
        ev_root = json.loads(ev_root_b.decode("utf-8"))
        ev_asset = json.loads(ev_asset_b.decode("utf-8")) if ev_asset_b else None
        if engine_dir is not None:
            expected_commit = (
                git_rev_parse(engine_dir, f"{args.engine_tag}^{{commit}}")
                or git_rev_parse(engine_dir, "HEAD")
            )
        else:
            expected_commit = _github_tag_commit(ENGINE_REPO, args.engine_tag)
        eng_assets, eng_sums = (_github_release_assets(ENGINE_REPO, args.engine_tag) if (live and not args.offline) else (None, None))
        results.append(
            verify_engine_version_pins(
                ev_root=ev_root,
                ev_asset=ev_asset,
                expected_engine_commit=expected_commit,
                engine_release_assets=eng_assets,
                engine_release_sums=eng_sums,
                engine_dir=engine_dir,
                android_dir=android_dir,
            )
        )

    # 3. Check (b): Kotlin catalog SHA-256s vs live HF tree + manifest.json + SHA256SUMS
    kt_texts: Dict[str, str] = {}
    for kt_name in ("ModelCatalog.kt", "ImageModelCatalog.kt", "AudioModelCatalog.kt"):
        rel = f"app/src/main/java/com/harmony/qwen4/models/{kt_name}"
        raw = read_repo_file(android_dir, ANDROID_REPO, args.android_ref, rel)
        if raw is not None:
            kt_texts[kt_name] = raw.decode("utf-8", errors="replace")
    kt_pins = parse_kotlin_catalog_texts(kt_texts)
    if not hf_tree:
        results.append(CheckResult("kotlin_and_hf_parity", False, "HF file tree unavailable", ["HF live tree empty"]))
    else:
        results.append(verify_kotlin_and_hf_parity(kt_pins, hf_tree, hf_manifest, hf_sums, hf_non_lfs_hashes))

    # 4. Check (c): harmony_mcp live release checksums.txt vs GitHub Release assets
    if not args.offline:
        mcp_assets, mcp_sums = _github_release_assets(MCP_REPO, args.mcp_tag)
        if mcp_assets is None or mcp_sums is None:
            results.append(CheckResult("mcp_release_checksums", False, "could not fetch harmony_mcp release", ["GitHub API fetch failed"]))
        else:
            results.append(verify_mcp_release_checksums(mcp_sums, mcp_assets))

    # 5. Check (d): Canonical Apache-2.0 LICENSE & AUDARAI_OPEN_LICENSE_1_0.txt byte-parity
    apache_files = {
        "engine": read_repo_file(engine_dir, ENGINE_REPO, args.engine_ref, "LICENSE"),
        "android": read_repo_file(android_dir, ANDROID_REPO, args.android_ref, "LICENSE"),
        "hf": read_hf_file("LICENSE"),
    }
    audar_files = {
        "engine": read_repo_file(engine_dir, ENGINE_REPO, args.engine_ref, "LICENSES/AUDARAI_OPEN_LICENSE_1_0.txt"),
        "android": read_repo_file(android_dir, ANDROID_REPO, args.android_ref, "app/src/main/assets/licenses/AUDARAI_OPEN_LICENSE_1_0.txt"),
        "hf": read_hf_file("AUDARAI_OPEN_LICENSE_1_0.txt"),
    }
    mcp_lic = read_repo_file(mcp_dir, MCP_REPO, args.mcp_ref, "LICENSE")
    results.append(verify_license_parity(apache_files, audar_files, mcp_license=mcp_lic))

    # 6. Check (e): Local markdown links + optional live external URL audit
    local_broken: List[Dict[str, str]] = []
    ext_urls: Dict[str, List[str]] = defaultdict(list)

    def scan_local_repo_mds(label: str, rdir: Optional[Path], skip_prefixes: Tuple[str, ...] = ()) -> None:
        if rdir is None:
            return
        files = git_ls_files(rdir)
        md_items: List[Tuple[str, str]] = []
        for rel in files:
            if not (rel.endswith(".md") or rel == "NOTICE"):
                continue
            if skip_prefixes and rel.startswith(skip_prefixes):
                continue
            p = rdir / rel
            if p.is_file():
                md_items.append((rel, p.read_text(encoding="utf-8", errors="replace")))
        bl, eu = audit_markdown_files(label, rdir, md_items)
        local_broken.extend(bl)
        for u, locs in eu.items():
            ext_urls[u].extend(locs)

    scan_local_repo_mds("engine", engine_dir, skip_prefixes=("docs/research/", ".agents/", "docs/hf_release/"))
    scan_local_repo_mds("android", android_dir)
    scan_local_repo_mds("mcp", mcp_dir)
    hf_readme_b = read_hf_file("README.md")
    if hf_readme_b is not None and hf_tree:
        bl, eu = audit_markdown_files("hf", None, [("README.md", hf_readme_b.decode("utf-8", errors="replace"))], hf_tree_paths=set(hf_tree.keys()))
        local_broken.extend(bl)
        for u, locs in eu.items():
            ext_urls[u].extend(locs)

    # Audit tracked local files listed in hw_quant/hf_stage/SHA256SUMS.txt
    if engine_dir is not None:
        stage_dir = engine_dir / "hw_quant" / "hf_stage"
        stage_sums_p = stage_dir / "SHA256SUMS.txt"
        if stage_sums_p.is_file():
            stage_sums = parse_sha256sums_text(stage_sums_p.read_text(encoding="utf-8", errors="replace"))
            stage_fails: List[str] = []
            checked_stage = 0
            for fn, exp_sha in stage_sums.items():
                fp = stage_dir / fn
                if fp.is_file():
                    checked_stage += 1
                    _, got_sha = sha256_file(fp)
                    if got_sha != exp_sha:
                        stage_fails.append(f"hw_quant/hf_stage/{fn}: SHA256SUMS={exp_sha[:12]} != disk={got_sha[:12]}")
            results.append(
                CheckResult(
                    name="hf_stage_local_checksums",
                    passed=(len(stage_fails) == 0),
                    summary=f"checked={checked_stage} failures={len(stage_fails)}",
                    failures=stage_fails,
                )
            )

    results.append(
        CheckResult(
            name="local_markdown_links",
            passed=(len(local_broken) == 0),
            summary=f"broken_local={len(local_broken)}",
            failures=[f"{b['loc']} -> {b['target']} ({b['reason']})" for b in local_broken[:25]],
            details={"broken": local_broken},
        )
    )

    if args.check_urls and not args.offline:
        url_failures: List[str] = []
        ok_cnt = 0
        warn_cnt = 0
        hf_tree_set = set(hf_tree.keys())
        non_hf = sorted(u for u in ext_urls if "huggingface.co" not in u.lower())
        hf_u = sorted(u for u in ext_urls if "huggingface.co" in u.lower())
        url_res: Dict[str, Dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(http_probe_url, u): u for u in non_hf}
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                url_res[r["url"]] = r
        for u in hf_u:
            m_hf = re.match(rf"^https://huggingface\.co/{re.escape(HF_REPO)}/(?:resolve|blob)/main/(.+)$", u)
            if m_hf and hf_tree_set:
                rel_p = urllib.parse.unquote(m_hf.group(1)).split("?")[0].rstrip("/")
                exists = (rel_p in hf_tree_set) or any(p.startswith(rel_p + "/") for p in hf_tree_set)
                url_res[u] = {"url": u, "status": 200 if exists else 404, "error": "" if exists else "missing in HF tree"}
                continue
            time.sleep(0.25)
            url_res[u] = http_probe_url(u)
        for u, r in sorted(url_res.items()):
            st = int(r["status"])
            if 200 <= st < 400:
                ok_cnt += 1
            elif st in (403, 429):
                warn_cnt += 1
            else:
                url_failures.append(f"[{st}] {u} (refs={ext_urls[u][:2]})")
        results.append(
            CheckResult(
                name="external_urls_live",
                passed=(len(url_failures) == 0),
                summary=f"ok={ok_cnt}/{len(url_res)} warn_403_429={warn_cnt} broken={len(url_failures)}",
                failures=url_failures,
            )
        )

    return results


# ---------------------------------------------------------------------------
# Hermetic Self-Test (--self-test)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    passed = 0

    def expect(cond: bool, msg: str) -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"SELF-TEST FAILED: {msg}")
        passed += 1

    # 1. Kotlin catalog parser (const strings, Longs, template interpolation, ImageModelPack properties)
    sample_kt = {
        "ModelCatalog.kt": '''
            const val TRUNK_FN = "model_v6b.q4rm"
            const val TRUNK_SZ = 1_024L
            const val TRUNK_SHA =
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            val x = ModelArtifact(
                id = "trunk",
                filename = TRUNK_FN,
                sizeBytes = TRUNK_SZ,
                sha256 = TRUNK_SHA,
                companionFilename = "${TRUNK_FN}.json",
                companionSizeBytes = 128L,
                companionSha256 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            )
        ''',
        "ImageModelCatalog.kt": '''
            const val IMG_SHA = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
            val PACK = ImageModelPack(
                ditFilename = "dit.q4img",
            )
            val a = ModelArtifact(
                id = "dit",
                filename = PACK.ditFilename,
                sizeBytes = 2048L,
                sha256 = IMG_SHA,
            )
        ''',
    }
    pins = parse_kotlin_catalog_texts(sample_kt)
    expect(len(pins) == 3, f"expected 3 parsed Kotlin pins, got {len(pins)}")
    by_fn = {p["filename"]: p for p in pins}
    expect(by_fn["model_v6b.q4rm"]["size_bytes"] == 1024, "ModelCatalog Long size parsed")
    expect(by_fn["model_v6b.q4rm.json"]["sha256"] == "b" * 64, "Template companion filename & sha256 parsed")
    expect(by_fn["dit.q4img"]["sha256"] == "c" * 64, "ImageModelPack property resolved")

    # 2. HF parity check (positive & mismatch catch)
    hf_tree = {
        "model_v6b.q4rm": {"type": "file", "size": 1024, "lfs": {"oid": "a" * 64}},
        "model_v6b.q4rm.json": {"type": "file", "size": 128},
        "dit.q4img": {"type": "file", "size": 2048, "lfs": {"oid": "c" * 64}},
    }
    hf_manifest = {
        "files": [{
            "id": "trunk", "filename": "model_v6b.q4rm", "size_bytes": 1024, "sha256": "a" * 64,
            "companion_filename": "model_v6b.q4rm.json", "companion_size_bytes": 128, "companion_sha256": "b" * 64,
        }]
    }
    hf_sums = {"model_v6b.q4rm": "a" * 64, "model_v6b.q4rm.json": "b" * 64, "dit.q4img": "c" * 64}
    non_lfs = {"model_v6b.q4rm.json": (128, "b" * 64)}
    r_ok = verify_kotlin_and_hf_parity(pins, hf_tree, hf_manifest, hf_sums, non_lfs)
    expect(r_ok.passed, f"HF+Kotlin parity positive PASS: {r_ok.failures}")

    bad_sums = dict(hf_sums, **{"dit.q4img": "d" * 64})
    r_bad = verify_kotlin_and_hf_parity(pins, hf_tree, hf_manifest, bad_sums, non_lfs)
    expect(not r_bad.passed, "HF SHA256SUMS mismatch caught")

    # 2b. Non-LFS >2MB (live_sha=None) conflicting SHAs across Kotlin vs manifest vs SHA256SUMS MUST fail closed!
    big_tree = {"big.json": {"type": "file", "size": 3_000_000}}
    big_pins = [{"source": "ModelCatalog.kt", "kind": "ModelArtifact", "id": "big", "filename": "big.json", "size_bytes": 3_000_000, "sha256": "a" * 64}]
    big_manifest = {"files": [{"id": "big", "filename": "big.json", "size_bytes": 3_000_000, "sha256": "b" * 64}]}
    big_sums = {"big.json": "c" * 64}
    r_big_conflict = verify_kotlin_and_hf_parity(big_pins, big_tree, big_manifest, big_sums, {})
    expect(not r_big_conflict.passed and len(r_big_conflict.failures) >= 2, f"Conflicting non-LFS >2MB SHAs not caught: {r_big_conflict}")

    # 3. ENGINE_VERSION.json pin, commit drift & missing GitHub API digest fail-closed checks
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        so = tp / "libharmony_engine.so"
        so.write_bytes(b"\x7fELFtest")
        so_sz, so_sha = sha256_file(so)
        ev = {
            "engine_commit": "1111111111111111111111111111111111111111",
            "artifacts": {
                "jni": {
                    "filename": "libharmony_engine.so",
                    "local_relpath": "libharmony_engine.so",
                    "stage_relpath": "libharmony_engine.so",
                    "size_bytes": so_sz,
                    "sha256": so_sha,
                }
            },
        }
        r_ev_ok = verify_engine_version_pins(ev, ev, ev["engine_commit"], None, None, tp, tp)
        expect(r_ev_ok.passed, f"ENGINE_VERSION positive PASS: {r_ev_ok.failures}")
        r_ev_drift = verify_engine_version_pins(ev, ev, "2" * 40, None, None, tp, tp)
        expect(not r_ev_drift.passed, "ENGINE_VERSION commit drift caught")
        r_ev_nodig = verify_engine_version_pins(
            ev, ev, ev["engine_commit"],
            {"libharmony_engine.so": {"size": so_sz, "digest": ""}},
            None, None, None,
        )
        expect(not r_ev_nodig.passed, "ENGINE_VERSION missing GitHub API digest must fail closed")

    # 4. harmony_mcp checksums verification (including missing digest fail-closed!)
    mcp_ok = verify_mcp_release_checksums(
        {"a.tar.gz": "e" * 64},
        {"a.tar.gz": {"digest": "sha256:" + "e" * 64, "size": 100}},
    )
    expect(mcp_ok.passed, "MCP checksum positive PASS")
    mcp_bad = verify_mcp_release_checksums(
        {"a.tar.gz": "e" * 64},
        {"a.tar.gz": {"digest": "sha256:" + "f" * 64, "size": 100}},
    )
    expect(not mcp_bad.passed, "MCP checksum mismatch caught")
    mcp_nodig = verify_mcp_release_checksums(
        {"a.tar.gz": "e" * 64},
        {"a.tar.gz": {"digest": "", "size": 100}},
    )
    expect(not mcp_nodig.passed, "MCP missing GitHub API digest must fail closed")

    # 5. License byte parity (catches corrupted Apache-2.0 text)
    r_lic_bad = verify_license_parity(
        {"engine": b"corrupted apache text"},
        {"engine": b"corrupted audar text"},
        mcp_license=b"MIT License\n",
    )
    expect(not r_lic_bad.passed and len(r_lic_bad.failures) == 2, "Corrupted licenses caught")

    # 6. Markdown nested-parens badge & code-span link auditing
    md = (
        "[![Zero CGo](https://img.shields.io/badge/CGo-0%20(pure%20Go)-16a34a)](#build-from-source)\n"
        "Code span `mixer_layers[8](32)` must be ignored.\n"
        "### 1. Build from source\n"
    )
    bl, _ = audit_markdown_files("test", None, [("README.md", md)])
    expect(len(bl) == 1 and bl[0]["target"] == "#build-from-source", f"Broken badge anchor caught: {bl}")

    print(f"CROSS-REPO TRUTH VERIFIER SELF-TEST PASS: {passed}/{passed} assertions passed.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Harmony 4-Repo Source-of-Truth Verifier (read-only).")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic offline self-test and exit")
    ap.add_argument("--live", action="store_true", help="Verify live GitHub & Hugging Face APIs with zero local paths")
    ap.add_argument("--local", action="store_true", help="Verify local sibling checkouts (default when --live not set)")
    ap.add_argument("--offline", action="store_true", help="Disable all network fetches (requires local checkouts)")
    ap.add_argument("--check-urls", action="store_true", help="Also live-probe external HTTP/HTTPS URLs")
    ap.add_argument("--engine-dir", help="Local path to harmony-hexagon-v81 checkout")
    ap.add_argument("--android-dir", help="Local path to harmony-android checkout")
    ap.add_argument("--mcp-dir", help="Local path to harmony_mcp checkout")
    ap.add_argument("--hf-dir", help="Local path to HF metadata staging directory")
    ap.add_argument("--hf-tree-json", help="Optional pre-fetched HF recursive tree JSON")
    ap.add_argument("--engine-tag", default=DEFAULT_ENGINE_TAG)
    ap.add_argument("--android-tag", default=DEFAULT_ANDROID_TAG)
    ap.add_argument("--mcp-tag", default=DEFAULT_MCP_TAG)
    ap.add_argument("--engine-ref", default="main")
    ap.add_argument("--android-ref", default="main")
    ap.add_argument("--mcp-ref", default="main")
    ap.add_argument("--json", dest="json_out", help="Write JSON report path")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    t0 = time.monotonic()
    results = run_verification(args)
    elapsed = time.monotonic() - t0
    passed = bool(results) and all(r.passed for r in results)

    print(f"=== Harmony 4-Repo Cross-Truth Verification ({'PASS' if passed else 'FAIL'}, {elapsed:.2f}s) ===")
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"  [{tag}] {r.name:24s} | {r.summary}")
        for f in r.failures[:10]:
            print(f"         - {f}")
        if len(r.failures) > 10:
            print(f"         ... ({len(r.failures) - 10} more)")

    if args.json_out:
        out = {
            "passed": passed,
            "elapsed_seconds": round(elapsed, 2),
            "checks_passed": sum(1 for r in results if r.passed),
            "checks_total": len(results),
            "results": [asdict(r) for r in results],
        }
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
