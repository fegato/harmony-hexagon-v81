#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
build_hf_release_bundle.py — Standalone Hugging Face Release Bundle Builder
for `MidhatN/Qwen4-35B-A3B-HexagonV81` & `Harmony: Offline Private AI` Android 16 APK.

Note (`v3.0.0`): Full 5-pillar `v3.0.0` HF Hub releases (V6-B AC + W2 LM-head + DFly2 +
Waraqa OCR + Reflex + Voice + Ming Image) are audited end-to-end via
`tests/verify_cross_repo_truth.py`. This tool remains supported for standalone LLM/V4
bundle assembly and offline `manifest.json` / `ModelCatalog.kt` schema self-testing.

Assembles an upload-ready staging directory containing:
  1. All binary release artifacts (hardlinked, symlinked via `--symlink`, or copied
     so 35+ GB of weights are never duplicated unnecessarily on disk):
       - Primary trunk `.q4rm` (e.g., `V4_fitq_10g_base.q4rm`)
       - Optional extra trunks `--extra-trunk <path>`
       - `engram_page4k_i8.q4e2` (Q4E2 4 KiB O_DIRECT Engram super-page table)
       - `qwen4_vision_q8.q4v` (27L ViT Vision encoder)
       - `dflash2_oceanz_hvx_w4q8.q4d` (OceanZ 5L DFlash2 speculative drafter)
       - `tokenizer.q4t` (248,320-token binary BPE + chat/tool templates)
       - Optional routing profile `.q4p`
  2. Exact APK-compatible `manifest.json` verified 1:1 against
     `android/harmony-app/.../models/ModelCatalog.kt` (`parseManifestJson`):
       - Exclusively targets `https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/resolve/main/`
       - Streaming O(1)-RAM SHA-256 digests + exact `size_bytes`
       - Strict `sanitizeFilename` + `isAllowedDownloadUrl` compliance
  3. `recipe/` reproducible quantization & packing kit:
       - Clean copies of `colab_v4_v104_driver.py`, `merge_v4_fitq_q4rm.py`,
         `fitq_ref.h`, `pack_p12_q4rm.py`, `engram_page4k_ref.h`,
         `pack_engram_page4k_i8.py`, `eval_kld.json`, and `REPRODUCE.md`
  4. Publication-grade Hugging Face model card `README.md` with YAML frontmatter,
     architecture summary, auto-filled KLD & Redmagic 11 Pro stock-clock tables,
     1-click APK / Hermes / Termux instructions, and full Apache-2.0/MIT attributions.
  5. Fail-closed hygiene scanner blocking any local paths, secrets, tokens, or PII.

Zero third-party dependencies: Python 3.10+ stdlib only. Never uploads or touches ADB.

Quick Usage:
  python tools/build_hf_release_bundle.py --selftest
  python tools/build_hf_release_bundle.py \\
      --trunk path/to/V4_fitq_10g_base.q4rm \\
      --engram path/to/engram_page4k_i8.q4e2 \\
      --vision path/to/qwen4_vision_q8.q4v \\
      --dflash2 path/to/dflash2_oceanz_hvx_w4q8.q4d \\
      --tokenizer path/to/tokenizer.q4t \\
      --eval-json path/to/eval_kld.json \\
      --out-dir path/to/hf_stage --symlink

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import errno
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# =============================================================================
# 0. Canonical Release Constants (1:1 Parity with Kotlin `ModelCatalog.kt`)
# =============================================================================

HF_REPO_ID = "MidhatN/Qwen4-35B-A3B-HexagonV81"
HF_BASE_URL = f"https://huggingface.co/{HF_REPO_ID}/resolve/main/"
HF_MANIFEST_URL = f"{HF_BASE_URL}manifest.json"
GITHUB_REPO_URL = "https://github.com/midhatn/harmony-hexagon-v81"
ANDROID_REPO_URL = "https://github.com/midhatn/harmony-android"
ENGINE_RELEASE_TAG = "v0.4.0-arm24a"
ENGINE_RELEASE_URL = f"{GITHUB_REPO_URL}/releases/tag/{ENGINE_RELEASE_TAG}"
ANDROID_RELEASE_TAG = "v0.1.0"
ANDROID_RELEASE_URL = f"{ANDROID_REPO_URL}/releases/tag/{ANDROID_RELEASE_TAG}"
BASE_MODEL_ID = "Qwen/Qwen4-35B-A3B"

ALLOWED_HTTPS_PREFIXES: Tuple[str, ...] = (
    HF_BASE_URL,
    "https://github.com/midhatn/harmony-hexagon-v81/releases/download/",
    "https://github.com/midhatn/harmony-android/releases/download/",
)

FITQ_V104_COMMIT = "5c79229ec6"
ALPHACENTAURI_COMMIT = "c913cf2e22"

VALID_ROLES = ("trunk", "engram", "vision", "dflash2", "tokenizer", "profile", "other")
ROLE_BY_EXT = {
    ".q4rm": "trunk",
    ".q4e2": "engram",
    ".q4e": "engram",
    ".q4v": "vision",
    ".q4d": "dflash2",
    ".q4t": "tokenizer",
    ".q4p": "profile",
}

DEFAULT_CANONICAL_NAMES = {
    "trunk": "V4_fitq_10g_base.q4rm",
    "engram_q4": "engram_page4k_q4.q4e2",
    "engram_i8": "engram_page4k_i8.q4e2",
    "engram": "engram_page4k_q4.q4e2",
    "vision": "qwen4_vision_q8.q4v",
    "dflash2": "dflash2_oceanz_hvx_w4q8.q4d",
    "tokenizer": "tokenizer.q4t",
    "profile": "expert_profile_40x256.q4p",
}

# Exact recipe scripts packaged under `<out-dir>/recipe/` (relative to repo root)
RECIPE_SOURCES: Tuple[Tuple[str, str, bool], ...] = (
    ("hw_quant/v4/colab_v4_v104_driver.py", "colab_v4_v104_driver.py", True),
    ("hw_quant/v4/merge_v4_fitq_q4rm.py", "merge_v4_fitq_q4rm.py", True),
    ("hw_quant/v4/fitq_ref.h", "fitq_ref.h", True),
    ("hw_quant/v4/export_ac_dense_sidecars.py", "export_ac_dense_sidecars.py", True),
    ("hw_quant/v4/eval_engram_q4_ceiling.py", "eval_engram_q4_ceiling.py", True),
    ("tools/pack_p12_q4rm.py", "pack_p12_q4rm.py", True),
    ("hw_quant/engram/pack_engram_page4k_q4.py", "pack_engram_page4k_q4.py", True),
    ("hw_quant/v4/rco_fitq_gate.py", "rco_fitq_gate.py", False),
    ("hw_quant/engram/engram_page4k_ref.h", "engram_page4k_ref.h", False),
    ("hw_quant/engram/pack_engram_page4k_i8.py", "pack_engram_page4k_i8.py", False),
)

# Fail-closed hygiene patterns (zero local paths, private tokens, private IPs, ADB serials, or user homes)
HYGIENE_FORBIDDEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("windows_drive_path", re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[/\\](?:Users|AI|Work|Dev|Temp|Windows|Strata)[/\\]", re.IGNORECASE)),
    ("wsl_mount_path", re.compile(r"/mnt/[a-z]/", re.IGNORECASE)),
    ("unix_home_path", re.compile(r"(?:/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_or_api_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("private_lan_ip", re.compile(r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b")),
    ("adb_device_serial", re.compile(r"\badb\s+-s\s+[A-Za-z0-9:._-]{6,}\b")),
)


@dataclasses.dataclass
class BundleArtifactSpec:
    id: str
    name: str
    src_path: Path
    filename: str
    role: str
    description: str
    required: bool
    recommended: bool
    min_ram_mib: int
    fmt_label: str
    mirrors: Tuple[str, ...] = ()


# =============================================================================
# 1. Exact Kotlin `ModelCatalog.kt` Parity Helpers & Streaming SHA-256
# =============================================================================

def kotlin_sanitize_filename(raw: str) -> str:
    """Exact Python mirror of `ModelCatalog.sanitizeFilename(raw)`."""
    base = raw.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not cleaned or cleaned in (".", ".."):
        return "model.bin"
    return cleaned


def kotlin_is_allowed_download_url(url: str) -> bool:
    """Exact Python mirror of `ModelCatalog.isAllowedDownloadUrl(url)`."""
    if not url.startswith("https://"):
        return False
    matched = next((pfx for pfx in ALLOWED_HTTPS_PREFIXES if url.startswith(pfx)), None)
    if matched is None:
        return False
    rel = url[len(matched):]
    if not rel.strip() or ".." in rel or "://" in rel or rel.startswith("/"):
        return False
    return True


def kotlin_parse_manifest_sim(manifest_json: str) -> List[Dict[str, Any]]:
    """Exact behavioral mirror of `ModelCatalog.parseManifestJson(json)` in Kotlin."""
    root = json.loads(manifest_json)
    arr = root.get("files") if isinstance(root.get("files"), list) else root.get("artifacts")
    if not isinstance(arr, list):
        raise ValueError("Manifest missing 'files' or 'artifacts' array")
    parsed: List[Dict[str, Any]] = []
    for item in arr:
        if not isinstance(item, dict):
            continue
        raw_path = str(item.get("filename", item.get("path", ""))).strip()
        if not raw_path:
            continue
        safe_rel = raw_path.lstrip("/")
        url = f"{HF_BASE_URL}{safe_rel}"
        if not kotlin_is_allowed_download_url(url):
            raise ValueError(f"Manifest entry rejected by Kotlin isAllowedDownloadUrl: {url!r}")
        filename = kotlin_sanitize_filename(safe_rel)
        if filename != safe_rel:
            raise ValueError(f"Filename {safe_rel!r} mutated by Kotlin sanitizeFilename -> {filename!r}")
        role_raw = str(item.get("role", "")).strip().lower()
        if role_raw not in VALID_ROLES:
            ext = Path(filename).suffix.lower()
            role = ROLE_BY_EXT.get(ext, "other")
        else:
            role = role_raw
        size = max(0, int(item.get("size_bytes", item.get("size", 0))))
        sha = str(item.get("sha256", "")).strip().lower()
        if len(sha) != 64 or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError(f"Manifest entry {filename!r} has invalid sha256: {sha!r}")
        req = bool(item.get("required", role in ("trunk", "tokenizer")))
        rec = bool(item.get("recommended", req))
        mirrors_out: List[str] = []
        raw_mirrors = item.get("mirrors")
        if raw_mirrors is not None:
            if not isinstance(raw_mirrors, list):
                raise ValueError(f"Manifest entry {filename!r} 'mirrors' must be a list")
            for m_url in raw_mirrors:
                ms = str(m_url).strip()
                if not kotlin_is_allowed_download_url(ms):
                    raise ValueError(f"Manifest entry {filename!r} disallowed mirror URL: {ms!r}")
                mirrors_out.append(ms)
        parsed.append({
            "id": str(item.get("id") or filename.rsplit(".", 1)[0]),
            "name": str(item.get("name") or filename),
            "filename": filename,
            "role": role,
            "sizeBytes": size,
            "sha256": sha,
            "description": str(item.get("description") or role),
            "required": req,
            "recommended": rec,
            "mirrors": mirrors_out,
            "downloadUrl": url,
        })
    if not parsed:
        raise ValueError("Manifest parsed to zero valid artifacts")
    return parsed


def kotlin_resolve_onboarding_sim(
    catalog: Sequence[Dict[str, Any]],
    engram_choice: str = "Q4_FAST",
    include_dflash2: bool = True,
    include_vision: bool = True,
) -> List[Dict[str, Any]]:
    """Exact Python mirror of `ModelCatalog.resolveOnboardingBundle()` in Kotlin."""
    out: List[Dict[str, Any]] = []
    trunk = next((a for a in catalog if a["role"] == "trunk" and a["recommended"]), None) or next(
        (a for a in catalog if a["role"] == "trunk"), None
    )
    tok = next((a for a in catalog if a["role"] == "tokenizer"), None)
    if trunk is not None:
        out.append(trunk)
    if tok is not None:
        out.append(tok)
    if engram_choice == "Q4_FAST":
        q4 = (
            next(
                (a for a in catalog if a["role"] == "engram" and "q4" in a["filename"].lower() and "i8" not in a["filename"].lower()),
                None,
            )
            or next((a for a in catalog if a["role"] == "engram" and a["recommended"]), None)
            or next((a for a in catalog if a["role"] == "engram"), None)
        )
        if q4 is not None:
            out.append(q4)
    elif engram_choice == "I8_MAX":
        i8 = next((a for a in catalog if a["role"] == "engram" and "i8" in a["filename"].lower()), None) or next(
            (a for a in catalog if a["role"] == "engram"), None
        )
        if i8 is not None:
            out.append(i8)
    if include_dflash2:
        df = next((a for a in catalog if a["role"] == "dflash2"), None)
        if df is not None:
            out.append(df)
    if include_vision:
        vs = next((a for a in catalog if a["role"] == "vision"), None)
        if vs is not None:
            out.append(vs)
    return out


def streaming_sha256(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    """Compute SHA-256 in O(1) RAM regardless of file size (safe for 21+ GB files)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def maybe_read_sha256_sidecar(path: Path) -> Optional[str]:
    """Read sibling `<file>.sha256` if present and well-formed (only when trusted)."""
    sidecar = Path(str(path) + ".sha256")
    if not sidecar.is_file():
        return None
    toks = sidecar.read_text(encoding="utf-8").strip().split()
    if toks and len(toks[0]) == 64 and re.fullmatch(r"[0-9a-fA-F]{64}", toks[0]):
        return toks[0].lower()
    return None


def stage_binary_file(src: Path, dst: Path, mode: str) -> str:
    """Place binary artifact in staging dir using symlink, hardlink, or copy."""
    src_res = src.resolve()
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        try:
            rel = os.path.relpath(src_res, dst.parent.resolve())
            os.symlink(rel, dst)
            return "symlink"
        except (OSError, ValueError):
            # Windows without Developer Mode or cross-drive relpath: fall back to hardlink then copy
            try:
                os.link(src_res, dst)
                return "hardlink-fallback"
            except OSError:
                shutil.copy2(src_res, dst)
                return "copy-fallback"
    if mode == "hardlink":
        try:
            os.link(src_res, dst)
            return "hardlink"
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.EOPNOTSUPP):
                raise
            shutil.copy2(src_res, dst)
            return "copy-fallback"
    shutil.copy2(src_res, dst)
    return "copy"


def human_size(n_bytes: int) -> str:
    gb = n_bytes / 1e9
    gib = n_bytes / (1024 ** 3)
    if n_bytes >= 1024 ** 3:
        return f"{gb:.2f} GB ({gib:.2f} GiB)"
    if n_bytes >= 1024 ** 2:
        return f"{n_bytes / (1024 ** 2):.1f} MiB"
    return f"{n_bytes / 1024:.1f} KiB"


def scan_text_hygiene(text: str, label: str) -> List[str]:
    """Return list of hygiene violations (local paths, secrets, private IPs)."""
    hits: List[str] = []
    for pname, pat in HYGIENE_FORBIDDEN_PATTERNS:
        for m in pat.finditer(text):
            hits.append(f"{label}: matched {pname} -> {m.group(0)!r}")
    return hits


def scan_directory_hygiene(root: Path, text_exts: Tuple[str, ...] = (".md", ".json", ".py", ".h", ".txt")) -> List[str]:
    hits: List[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if p.suffix.lower() not in text_exts:
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        hits.extend(scan_text_hygiene(txt, str(p.relative_to(root))))
    return hits


# =============================================================================
# 2. Eval / Benchmark Extractors & Publication-Grade Markdown Generators
# =============================================================================

def parse_eval_metrics(eval_doc: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract standard KLD / top-1 / PPL metrics from `fitq eval` or Harmony JSON."""
    if not isinstance(eval_doc, dict):
        return {}
    overall = eval_doc.get("overall") if isinstance(eval_doc.get("overall"), dict) else eval_doc
    out: Dict[str, Any] = {}
    for dest, keys in (
        ("kl_forward", ("kl_mean", "forward_kl", "mean_kl", "kl", "pooled_kl")),
        ("kl_reverse", ("rev_kl_mean", "reverse_kl", "rev_kl")),
        ("top1_agree", ("top1_agree", "top1", "top1_match", "top1_pct")),
        ("ppl_quant", ("ppl_quant", "quant_ppl", "ppl")),
        ("ppl_orig", ("ppl_orig", "orig_ppl", "ref_ppl")),
        ("tokens_scored", ("tokens_scored", "n_tokens", "scored_tokens")),
    ):
        for k in keys:
            v = overall.get(k) if isinstance(overall, dict) else None
            if v is None:
                v = eval_doc.get(k)
            if isinstance(v, (int, float)):
                out[dest] = v
                break
    if isinstance(eval_doc.get("domains"), dict):
        out["domains"] = eval_doc["domains"]
    return out


def render_reproduce_md(
    *,
    trunk_filename: str,
    engram_q4_filename: Optional[str],
    engram_i8_filename: Optional[str],
    vision_filename: Optional[str],
    dflash2_filename: Optional[str],
    eval_metrics: Dict[str, Any],
) -> str:
    kl_note = (
        f"Measured held-out BF16 forward KL: **`{eval_metrics['kl_forward']:.5f}` nats**"
        if "kl_forward" in eval_metrics
        else "Run `fitq eval --activation a8 --kl-mask auto` to record held-out BF16 KL."
    )
    engram_q4_name = engram_q4_filename or DEFAULT_CANONICAL_NAMES["engram_q4"]
    engram_i8_name = engram_i8_filename or DEFAULT_CANONICAL_NAMES["engram_i8"]
    dflash_name = dflash2_filename or DEFAULT_CANONICAL_NAMES["dflash2"]
    vision_name = vision_filename or DEFAULT_CANONICAL_NAMES["vision"]

    return f"""# Reproducing `{HF_REPO_ID}` from Official BF16 Weights

Every artifact in this repository is 100% reproducible from Apache-2.0 / MIT open-source checkpoints and code using the scripts bundled in `recipe/`.

- **Bare-Metal Engine Repository:** [`harmony-hexagon-v81`]({GITHUB_REPO_URL})
- **Android 16 App (`Harmony: Chat with Qwen4`):** [`harmony-android`]({ANDROID_REPO_URL})

> **Quality Checkpoint:** {kl_note}

---

## 0. Pinned Upstream Sources & Licenses

| Component | Upstream Repository / Checkpoint | Pinned Ref / Commit | License |
| :--- | :--- | :---: | :---: |
| Base BF16 Model | `{BASE_MODEL_ID}` | `main` | Apache-2.0 |
| Trellis Quantizer (`FITQ 1.0`) | `https://github.com/Morrowmake/fitq` | `{FITQ_V104_COMMIT}` (`v1.0.4`) | Apache-2.0 / CC-BY-4.0 (`FORMAT.md`) |
| Post-Quant KL Micro-Distillation (`AlphaCentauri`) | `https://github.com/radbrad86/fitq` | `{ALPHACENTAURI_COMMIT}` (`feat/v104-work`) | Apache-2.0 |
| Speculative Drafter (`OceanZ DFlash2`) | `OceanZ/Qwen4-35B-A3B-DFlash2` | `main` | Apache-2.0 |
| Lossless BF16 Dense Repack (`LLM-Fold12`) | `https://github.com/05yuki/LLM-Fold12` | `p12` (`pack_p12_q4rm.py`) | Apache-2.0 |
| Dense Pinning & RCO Reference | `ShinMegamiBoson/lookatmyquant` (`v4`), `IST-DASLab/RCO` | — | MIT / Apache-2.0 |

---

## 1. Stage 1 — `Morrowmake/fitq v1.0.4` (`{FITQ_V104_COMMIT}`) Quantization

Hard-locks **`--rot-in-max 512 --rot-out-max 128`** (mandatory for Qualcomm Hexagon v81/v79 HVX `FTQ1` kernels), `--pack-mode single-doc`, `2pt-fp32` sensitivity, `20.0x` nonzero-median per-expert routed-energy winsorization, and `LookAtMyQuant v4` dense pinning (`indexer=exact`, `ple_proj=exact`, `mixer=plain8`, `shared=plain8`):

```bash
# Optional 4-layer ceiling gates (L00, L15, L24, L36) before full 40L run
python recipe/colab_v4_v104_driver.py \\
  --mode gate \\
  --model {BASE_MODEL_ID} \\
  --out-dir ./work_v4_v104 \\
  --t4-budget-mats 1536

# Full 40L (+ blk.40 MTP) quantization + W6_G64 lm_head + BF16 ple_proj sidecars
python recipe/colab_v4_v104_driver.py \\
  --mode full \\
  --model {BASE_MODEL_ID} \\
  --out-dir ./work_v4_v104 \\
  --t4-budget-mats 1536 \\
  --lookatmyquant-dense-pins \\
  --eval-also-unmasked
```

---

## 2. Stage 2 — `AlphaCentauri` Post-Quant KL Micro-Distillation (`radbrad86/fitq@{ALPHACENTAURI_COMMIT}`)

Refines continuous FP16 row scales (`s_row`) and exact control/dense weights against BF16 teacher logits with **zero trellis bit changes**, **`+0 B` file size**, and **`0%` Hexagon DSP runtime overhead**:

```bash
git clone --branch feat/v104-work --single-branch https://github.com/radbrad86/fitq.git fitq-ac
cd fitq-ac && git checkout {ALPHACENTAURI_COMMIT}
pip install --no-build-isolation -e ".[cuda]"
cd ..

fitq distill \\
  --orig {BASE_MODEL_ID} \\
  --quant-in ./work_v4_v104/fitq_model \\
  --quant-out ./work_v4_v104/fitq_model_ac \\
  --recipe tail-focus \\
  --device cuda:0 \\
  --train-4k 160 --train-long 0 --val-4k 20 --val-long 0 \\
  --epochs 1 --grad-accum 4 --eval-every 8 \\
  --lr-srow-experts 3e-4 --lr-srow-dense 1.2e-4 --lr-srow-head 5e-5 \\
  --lr-exact-control 1.5e-5 --lr-exact-dense 1e-5 \\
  --rev-kl-weight 0.20 --hid-start 0.05 --hid-end 0.0 --srow-reg 0.02 \\
  --guard-rev-kl --guard-flips --swa-top-k 3 --patience 5 \\
  --eval-after --eval-args "--kl-mask auto"

fitq verify ./work_v4_v104/fitq_model_ac --check-payloads
```

---

## 3. Stage 3 — Export All 900 Distilled Dense/Control/`lm_head` Sidecars + `.q4rm` Splice + Lossless `P12B` Repack

Exports all 899 trunk dense/control tensors + `lm_head` (`W6_G64 TILE32`, `fwht_seed=0x5134524D`) + 40L `layers_pt_ac` experts, splices into the 4 KiB-aligned `.q4rm` container, and applies lossless 12-bit `HVX_P12_BF16` (`LLM-Fold12`) dense repacking (`ΔKL = 0.000000`, `0-ULP` bit-exact):

```bash
# 3a. Export ALL 900 AlphaCentauri distilled dense/control/lm_head tensors + 40L experts
python recipe/export_ac_dense_sidecars.py \\
  --fitq-model ./work_v4_v104/fitq_model_ac \\
  --fitq-repo ./fitq-ac \\
  --out-dir ./work_v4_v104/sidecars_ac \\
  --dense-policy v4-hybrid \\
  --extract-experts-dir ./work_v4_v104/layers_pt_ac

# 3b. Assemble & stream-verify V4 FITQ .q4rm (0 C/DSP ABI change)
python recipe/merge_v4_fitq_q4rm.py \\
  --base ./base_trunk.q4rm \\
  --v4-dir ./work_v4_v104/layers_pt_ac \\
  --dense-sidecar ./work_v4_v104/sidecars_ac/ac_dense_all.q4sc \\
  --lm-head-sidecar ./work_v4_v104/sidecars_ac/lm_head_w6_g64.q4sc \\
  --out ./out/{trunk_filename}.raw \\
  --profile-label V4_fitq_v104_ac

# 3c. Lossless HVX_P12_BF16 (LLM-Fold12) repacking of qualifying RAM-resident BF16 matrices
python recipe/pack_p12_q4rm.py \\
  --in ./out/{trunk_filename}.raw \\
  --out ./out/{trunk_filename} \\
  --verify-bitexact
```

---

## 4. Stage 4 — Engram Ceiling Gate + Companion Artifacts (`10.57 GB Q4` Default, `21.14 GB I8`, `DFlash2`, `27L ViT`)

```bash
# 4a. Rule #1 Real-Data Ceiling Test: Q4_LLOYD4 (10.57 GB) vs I8 (21.14 GB) vs BF16
python recipe/eval_engram_q4_ceiling.py \\
  --model ./Qwen4-35B-A3B --fitq-repo ./fitq-ac \\
  --n-rows 16 --seq-len 2048 --sample-engram-rows 100000 \\
  --out-json ./out/engram_q4_ceiling_report.json

# 4b. Default 10.57 GB ENGRAM_PAGE4K_Q4 (Q4_LLOYD=71, 62 rows/4 KiB page, 0% straddle, 0-ULP C11 check)
python recipe/pack_engram_page4k_q4.py \\
  --hf-dir ./Qwen4-35B-A3B \\
  --out ./out/{engram_q4_name} \\
  --fit-codebook --page-crc32 --verify-c-ref

# 4c. Optional 21.14 GB Max-Fidelity ENGRAM_PAGE4K_I8 (31 rows/4 KiB page, 0% straddle)
python recipe/pack_engram_page4k_i8.py \\
  --from-hf ./Qwen4-35B-A3B \\
  --out ./out/{engram_i8_name} \\
  --profile i8 --page-crc32
python recipe/pack_engram_page4k_i8.py --verify ./out/{engram_i8_name}

# 4d. Verify bundled C11 reference decoders & packers locally (zero GPU required)
python recipe/merge_v4_fitq_q4rm.py --selftest
python recipe/export_ac_dense_sidecars.py --selftest
python recipe/eval_engram_q4_ceiling.py --selftest
python recipe/pack_p12_q4rm.py --selftest
python recipe/pack_engram_page4k_q4.py --selftest
python recipe/pack_engram_page4k_i8.py --selftest
```

- **Vision (`{vision_name}`):** 27-layer `Qwen4` ViT packed at `Q8_0` (`cos >= 0.99989` vs FP16 golden, `~451 MB`, `0 MB` resident during text-only chats; supports single-image and 4-frame video M-RoPE).
- **Speculative Drafter (`{dflash_name}`):** `OceanZ/Qwen4-35B-A3B-DFlash2` (`Apache-2.0`, drop-in `5L` parallel block-diffusion drafter) quantized to Harmony `HVX W4/Q8` (`~263 MiB`, flat `10.1 MiB` KV ring up to 1M context).
"""


def render_hf_readme(
    *,
    manifest_files: Sequence[Dict[str, Any]],
    eval_metrics: Dict[str, Any],
    bench_doc: Optional[Dict[str, Any]],
    release_tag: str,
    engine_tag: str = ENGINE_RELEASE_TAG,
    android_tag: str = ANDROID_RELEASE_TAG,
) -> str:
    engine_release_url = f"{GITHUB_REPO_URL}/releases/tag/{engine_tag}"
    android_release_url = f"{ANDROID_REPO_URL}/releases/tag/{android_tag}"
    trunk_entry = next((f for f in manifest_files if f["role"] == "trunk"), None)
    engram_q4_entry = next(
        (f for f in manifest_files if f["role"] == "engram" and "q4" in f["filename"].lower() and "i8" not in f["filename"].lower()),
        None,
    )
    engram_i8_entry = next(
        (f for f in manifest_files if f["role"] == "engram" and "i8" in f["filename"].lower()),
        None,
    )
    vision_entry = next((f for f in manifest_files if f["role"] == "vision"), None)
    dflash_entry = next((f for f in manifest_files if f["role"] == "dflash2"), None)
    tok_entry = next((f for f in manifest_files if f["role"] == "tokenizer"), None)

    trunk_fn = trunk_entry["filename"] if trunk_entry else DEFAULT_CANONICAL_NAMES["trunk"]
    engram_q4_fn = engram_q4_entry["filename"] if engram_q4_entry else DEFAULT_CANONICAL_NAMES["engram_q4"]
    engram_i8_fn = engram_i8_entry["filename"] if engram_i8_entry else DEFAULT_CANONICAL_NAMES["engram_i8"]
    vision_fn = vision_entry["filename"] if vision_entry else DEFAULT_CANONICAL_NAMES["vision"]
    dflash_fn = dflash_entry["filename"] if dflash_entry else DEFAULT_CANONICAL_NAMES["dflash2"]
    tok_fn = tok_entry["filename"] if tok_entry else DEFAULT_CANONICAL_NAMES["tokenizer"]

    # Build artifact markdown table
    art_rows: List[str] = []
    for f in manifest_files:
        req_str = "**Required**" if f["required"] else ("Recommended" if f["recommended"] else "Optional")
        art_rows.append(
            f"| `{f['filename']}` | `{f['role']}` | {human_size(int(f['size_bytes']))} | "
            f"{req_str} | `{f['sha256'][:16]}...` | {f['description']} |"
        )
    art_table = "\n".join(art_rows)

    # Quality / KLD evaluation table
    kl_fwd = f"`{eval_metrics['kl_forward']:.5f}`" if "kl_forward" in eval_metrics else "*Pending `fitq eval` JSON*"
    kl_rev = f"`{eval_metrics['kl_reverse']:.5f}`" if "kl_reverse" in eval_metrics else "—"
    top1 = f"`{eval_metrics['top1_agree']:.2f}%`" if "top1_agree" in eval_metrics else "—"
    ppl_q = f"`{eval_metrics['ppl_quant']:.4f}`" if "ppl_quant" in eval_metrics else "—"
    ppl_o = f"`{eval_metrics['ppl_orig']:.4f}`" if "ppl_orig" in eval_metrics else "—"
    toks_s = f"`{int(eval_metrics['tokens_scored']):,}`" if "tokens_scored" in eval_metrics else "—"

    # Live Redmagic 11 Pro stock-clock benchmark table (auto-fill from --bench-json or clean template)
    b = bench_doc if isinstance(bench_doc, dict) else {}
    def _bv(key: str, default: str) -> str:
        val = b.get(key)
        return f"`{val}`" if val is not None else default

    return f"""---
base_model: {BASE_MODEL_ID}
base_model_relation: quantized
license: apache-2.0
library_name: harmony-hexagon-v81
pipeline_tag: image-text-to-text
language:
  - en
  - zh
  - multilingual
tags:
  - qwen4
  - hexagon-v81
  - snapdragon
  - sm8850
  - fitq
  - alphacentauri
  - android
  - mobile
  - moe
  - quantization
  - dflash2
  - engram
---

# Qwen4-35B-A3B — Hexagon v81 Hardware-Specific Release (`Harmony {release_tag}`)

Self-contained hardware-specific quantization pack of **`{BASE_MODEL_ID}`** engineered for **Qualcomm Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon v81 — Verified)** and **Snapdragon 8 Elite (`SM8750`, Hexagon v79 — Beta / Community-Tested)** on **16 GB Android 16 flagships** (tested on **Redmagic 11 Pro**, stock clocks, unrooted).

### Harmony 3-Pillar Open-Source Ecosystem
- **Android 16 App (`Harmony: Chat with Qwen4`):** [`midhatn/harmony-android`]({ANDROID_REPO_URL}) · Release [`{android_tag}`]({android_release_url}) (Play `.aab` & sideload APK pinned to `{engine_tag}`, 1-tap `~21 GB` Compact Q4 vs `~32 GB` Max-Intelligence INT8 onboarding, Hermes localhost OpenAI API)
- **Bare-Metal Hexagon Engine:** [`midhatn/harmony-hexagon-v81`]({GITHUB_REPO_URL}) · Release [`{engine_tag}`]({engine_release_url}) (Wave-7 4-code native HVX FITQ `{{t2, t2p5, t3, t4}}` with `0` scalar fallbacks on `v81`/`v79`, Deep-HMX ASM, 16 KB Play-aligned ARM64 C11/NEON runtime & quantization toolchain)
- **Self-Contained Weights & Recipes (This Repo):** [`{HF_REPO_ID}`](https://huggingface.co/{HF_REPO_ID})

> **Single Source of Truth for `Harmony: Chat with Qwen4`:** The Android app downloads exclusively from [`{HF_MANIFEST_URL}`]({HF_MANIFEST_URL}) (plus strictly allowlisted official GitHub release mirrors verifying the exact same SHA-256) with resumable transfer, streaming SHA-256 verification, and open-time `O_DIRECT` FUSE integrity guards. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full Apache-2.0 licensing and upstream attributions.

---

## Hardware-Specific Architecture Summary

- **100% RAM-Resident 4-Code Zero-LUT `FITQ v1.0.4` Trunk (`{trunk_fn}`):** Per-expert mixed `FTQ1` (`HVX_FITQ32`) spanning all 4 native HVX codes **`{{t2, t2p5, t3, t4}}`** (`0` scalar fallbacks in [`{engine_tag}`]({engine_release_url}); `t2p5`/`t3` `10.94 pcyc/128w` `k1` / `3.90` `k4` = `1.55×` faster than `t4`), locked to **`rot_in = 512`, `rot_out = 128`** for zero-`vgather` Hexagon v81 HVX ALU decode (`>320 GB/s` ALU ceiling vs `16.6–22.7 GB/s` for IQ codebook `vgather`), refined via `AlphaCentauri` post-quant KL micro-distillation (`radbrad86/fitq@{ALPHACENTAURI_COMMIT}` — exporting all 900 distilled dense/control/`lm_head` tensors), `W6_G64 TILE32` `lm_head` (`378.91 MiB`, `FWHT-64`, `fwht_seed=0x5134524D`), lossless 12-bit `HVX_P12_BF16` (`LLM-Fold12`, `0-ULP`, `ΔKL = 0.000000`) dense repacking, and `LookAtMyQuant v4` dense precision pins.
- **Default Compact Zero-RAM `ENGRAM_PAGE4K_Q4` (`{engram_q4_fn}`, `Q4E2`, `10.57 GB`):** Recommended default cutting total phone download to **`~21 GB`**! Packed at exact **`62` rows × `64 B` empirical 16-level Lloyd-Max nibbles + `62 × 2 B` FP16 L2 norm-restored scales + `4 B` CRC32 = `4,096 B` UFS 4.1 `O_DIRECT` super-page** (`0%` page straddling, bare-metal AArch64 NEON `tbl` `0-ULP` decode, **`906,876` cached rows in `64 MiB` RAM = `1.87×` denser** than `INT8`).
- **Optional Max-Intelligence `ENGRAM_PAGE4K_I8` (`{engram_i8_fn}`, `Q4E2`, `21.14 GB`):** Optional 8-bit tier (`31` rows/4 KiB super-page, `0%` straddle, `43.9 dB` SQNR / `96.02%` Top-1 on real 40-layer Qwen4 evaluation, `~32 GB` total bundle).
- **Drop-In `OceanZ DFlash2` Speculative Drafter (`{dflash_fn}`):** 5-layer parallel block-diffusion drafter (`OceanZ/Qwen4-35B-A3B-DFlash2`, HVX `W4/Q8`, `~263 MiB`, flat `10.1 MiB` KV ring up to 1M context).
- **27-Layer Native Vision & Video Encoder (`{vision_fn}`):** `Q8_0` ViT (`~451 MB`, `0 MB` RAM when unused) running on Hexagon Deep-HMX / Oryon `i8mm`.
- **Zero-Dependency Binary Tokenizer (`{tok_fn}`):** Full `248,320`-vocab BPE with exact `Qwen4` chat, reasoning-effort, image/video, and native XML tool-calling templates.

### Real-Data `A100` `16×2048` 40-Layer Engram Ceiling (`18,809` Scored Tokens, `524K` Active Real Rows)

| Engram Tier (`Q4E2` `O_DIRECT`) | File Size (`Total Bundle`) | Macro KL | Pooled KL | Top-1 vs BF16 | SQNR (`Rel L2`) | HC Flips | `64 MiB` RAM Cache |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`{engram_q4_fn}`** (*Compact Default · `Lloyd-4`*) | `10.57 GB` (`~21 GB`) | `0.0151` | `0.0192` | **`95.49%`** | `20.6 dB` (`9.32%`) | `3 / 11,573` | **`906,876` rows (`1.87×`)** |
| **`{engram_i8_fn}`** (*Max Intelligence · `INT8`*) | `21.14 GB` (`~32 GB`) | **`0.0104`** | **`0.0131`** | **`96.02%`** | **`43.9 dB`** (`0.64%`) | `4 / 11,573` | `484,966` rows (`1.00×`) |

### Verified Live `SM8850` Silicon Roofline (Redmagic 11 Pro, Stock Clocks, Android 16)

| Subsystem / Kernel (Live Hexagon v81 + Oryon Gen 3) | Measured Throughput | Why It Matters |
| :--- | ---: | :--- |
| Hardware `uDMA srcbypass=1` (LPDDR5X → 8 MiB VTCM) | **`75.36 GB/s`** | `0%` HVX ALU cycles; byte-exact (`512/512`) |
| Deep-HMX FP16 `:deep` (`K=2048` chained) | **`26.89–26.97 TFLOPS`** | `0/2048` mismatches; drives prefill & batch verify |
| Zero-LUT HVX Planar (`W3`/`W4` → `i8`) vs IQ `vgather` | **`163–320 GB/s`** vs `16.6–22.7 GB/s` | Zero-LUT formats hide decode behind `uDMA` |
| UFS 4.1 `O_DIRECT` (4 KiB rand QD16 / 1.18 MiB QD8) | **`528.9 MB/s`** / **`3,551.4 MB/s`** | 16 `Q4E2` Engram rows in `~0.12 ms` (`0 MB` `dma_buf`) |

---

## Release Artifacts (`manifest.json` & `SHA256SUMS.txt`)

Full 64-character SHA-256 digests and exact byte sizes are machine-verified in [`manifest.json`](manifest.json) and [`SHA256SUMS.txt`](SHA256SUMS.txt).

| File | Role | Size | Tier | SHA-256 (prefix) | Description |
| :--- | :---: | ---: | :---: | :---: | :--- |
{art_table}

---

## Quality & Live Silicon Benchmarks

### Held-Out BF16 Quality (`fitq eval --activation a8 --kl-mask auto`)

| Metric | Value | Notes |
| :--- | ---: | :--- |
| Forward KL vs BF16 | {kl_fwd} | Held-out `fitq eval` (`recipe/eval_kld.json`) |
| Reverse KL vs BF16 | {kl_rev} | Mode-collapse guard (`AlphaCentauri`) |
| Top-1 Agreement | {top1} | Against untouched BF16 teacher |
| Quant / Ref PPL | {ppl_q} / {ppl_o} | Lower is better |
| Scored Tokens | {toks_s} | Masked assistant + raw text |

### Live Redmagic 11 Pro (`SM8850`, 16 GB LPDDR5X, Unrooted Android 16, Stock Clocks)

Measured with daily-driver contention normalization (`tools/q4_bench_norm.py`, interleaved `A-B-B-A`, `IDLE`-filtered):

| Mode | Throughput / Latency | Peak `dma_buf` RAM | Notes |
| :--- | :---: | :---: | :--- |
| Zero-Miss Decode (`K=1` + `DFlash2` / `MTP`) | {_bv('decode_zero_miss_tps', '*TBD (record on stock RM11 Pro)*')} | {_bv('dma_buf_gib', '~10.0–10.16 GiB')} | 100% RAM-resident `V4` trunk |
| Decode + `Q4E2` `O_DIRECT` Engram (`64 MiB` LRU) | {_bv('decode_engram_tps', '*TBD (record on stock RM11 Pro)*')} | {_bv('dma_buf_engram_gib', '~10.0–10.16 GiB')} | `0 MB` `dma_buf` added by Engram |
| Prompt Prefill (`pp512` Deep-HMX / HVX) | {_bv('prefill_pp512_tps', '*TBD (record on stock RM11 Pro)*')} | {_bv('dma_buf_gib', '~10.0–10.16 GiB')} | `K8V4_G64` KV cache |
| 27L ViT Vision (`224×224` / `384×384`) | {_bv('vision_latency_ms', '*TBD (record on stock RM11 Pro)*')} | `0 MB` idle | On-demand NPU / `i8mm` encode |

---

## 1-Click Quickstart

### 1. `Harmony: Chat with Qwen4` (Android 16 APK — Recommended)
1. Install **`Harmony: Chat with Qwen4`** (`com.harmony.qwen4`, Play Store or sideload APK from [`midhatn/harmony-android` `{android_tag}`]({android_release_url})).
2. Open the **Welcome** / **Models** tab — the app automatically fetches [`manifest.json`]({HF_MANIFEST_URL}) and lets you pick in 1 tap between **Compact (`~21 GB` default, `{engram_q4_fn}`)** or **Max Intelligence (`~32 GB`, `{engram_i8_fn}`)** directly into native F2FS storage (`noBackupFilesDir/models/`, zero FUSE `O_DIRECT` hazards).
3. Tap **Start Engine** to launch the zero-overhead native Hexagon `{engine_tag}` engine on **`http://127.0.0.1:8080/v1`**.

### 2. Hermes APK / Any Local OpenAI-Compatible Client
While **Harmony**'s background `:engine` service is running, point **Hermes** (or any OpenAI client on-device) at:
- **Base URL:** `http://127.0.0.1:8080/v1`
- **Health / Telemetry:** `GET http://127.0.0.1:8080/v1/health`
- **Model ID:** `qwen4-35b-a3b-harmony`
- Supports streaming SSE, `reasoning_effort` (`low`/`high`/`xhigh`), `thinking_budget`, native `tools`, image `image_url`, and video frames with **0.0% JNI overhead**.

### 3. Termux / CLI (Native F2FS `$HOME/harmony/models` via [`midhatn/harmony-hexagon-v81`]({GITHUB_REPO_URL}))
```bash
mkdir -p "$HOME/harmony/models" && cd "$HOME/harmony/models"
BASE="{HF_BASE_URL}"
curl -L -C - -O "${{BASE}}{trunk_fn}"
curl -L -C - -O "${{BASE}}{tok_fn}"
curl -L -C - -O "${{BASE}}{engram_q4_fn}"  # recommended 10.57 GB Q4 Engram (default)
curl -L -C - -O "${{BASE}}{dflash_fn}"     # recommended speculative drafter
curl -L -C - -O "${{BASE}}{vision_fn}"     # recommended 27L ViT vision
# Optional max-fidelity 21.14 GB INT8 Engram instead of Q4:
# curl -L -C - -O "${{BASE}}{engram_i8_fn}"

# Launch native OpenAI-compatible server via Harmony Termux wrapper
bash scripts/termux_launch.sh
```

---

## Reproducibility

Complete quantization scripts, C11 wire-format reference headers (`fitq_ref.h`, `engram_page4k_ref.h`), `pack_p12_q4rm.py`, evaluation JSONs, and exact commands are included verbatim under [`recipe/`](recipe/) — start with [`recipe/REPRODUCE.md`](recipe/REPRODUCE.md).

---

## Attributions & Licenses

This release is distributed under the **Apache License 2.0** (`SPDX-License-Identifier: Apache-2.0`). We gratefully acknowledge the following open-source upstream projects:

- **Qwen Team** — [`{BASE_MODEL_ID}`](https://huggingface.co/{BASE_MODEL_ID}) (*Apache-2.0*).
- **Morrowmake** — [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) (`v1.0.4`, commit `{FITQ_V104_COMMIT}`, *Apache-2.0* code / *CC-BY-4.0* `FORMAT.md`).
- **AlphaCentauri / radbrad86** — [`radbrad86/fitq`](https://github.com/radbrad86/fitq) (`feat/v104-work`, commit `{ALPHACENTAURI_COMMIT}`, *Apache-2.0*) post-quant KL distillation.
- **OceanZ & RadixArk** — [`OceanZ/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2) & [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (*Apache-2.0*).
- **LLM-Fold12 (`05yuki`)** — [`05yuki/LLM-Fold12`](https://github.com/05yuki/LLM-Fold12) (*Apache-2.0*) lossless 12-bit BF16 plane encoding (`HVX_P12_BF16`).
- **LookAtMyQuant (`ShinMegamiBoson`) & ISTA-DASLab (`RCO`)** — [`ShinMegamiBoson/lookatmyquant`](https://github.com/ShinMegamiBoson/lookatmyquant) (*MIT*) & [`IST-DASLab/RCO`](https://github.com/IST-DASLab/RCO) (*Apache-2.0*) for dense precision pinning and budget allocation research.
- **Qualcomm Hexagon v81** — Snapdragon 8 Elite Gen 5 (`SM8850`) HVX / Deep-HMX hardware target.
"""


# =============================================================================
# 3. Bundle Assembly Pipeline
# =============================================================================

def assemble_hf_release_bundle(
    *,
    artifacts: Sequence[BundleArtifactSpec],
    out_dir: Path,
    repo_root: Path,
    eval_json_path: Optional[Path] = None,
    bench_json_path: Optional[Path] = None,
    link_mode: str = "hardlink",
    trust_sha256_sidecar: bool = False,
    release_tag: str = "v4.2-arm24a",
    engine_tag: str = ENGINE_RELEASE_TAG,
    android_tag: str = ANDROID_RELEASE_TAG,
) -> Dict[str, Any]:
    """Assemble self-contained HF staging dir + APK `manifest.json` + `recipe/` + `README.md`."""
    if not artifacts:
        raise ValueError("At least one release artifact must be provided")
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe_dir = out_dir / "recipe"
    recipe_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage binary artifacts & compute exact streaming SHA-256 + byte sizes
    manifest_files: List[Dict[str, Any]] = []
    seen_filenames: set[str] = set()
    link_results: Dict[str, str] = {}

    for spec in artifacts:
        if not spec.src_path.is_file():
            raise FileNotFoundError(f"Missing artifact source ({spec.role}): {spec.src_path}")
        clean_name = kotlin_sanitize_filename(spec.filename)
        if clean_name != spec.filename:
            raise ValueError(f"Non-canonical artifact filename {spec.filename!r} (sanitized={clean_name!r})")
        if spec.role != "other":
            inferred_role = ROLE_BY_EXT.get(Path(clean_name).suffix.lower(), "other")
            if inferred_role != spec.role:
                raise ValueError(
                    f"Filename extension of {clean_name!r} maps to Kotlin ModelRole={inferred_role!r}, "
                    f"expected {spec.role!r} (required for ModelRepository.listLocalFiles discovery)"
                )
        if clean_name in seen_filenames:
            raise ValueError(f"Duplicate artifact filename in bundle: {clean_name!r}")
        seen_filenames.add(clean_name)

        url = f"{HF_BASE_URL}{clean_name}"
        if not kotlin_is_allowed_download_url(url):
            raise ValueError(f"Disallowed HF URL: {url!r}")

        size_bytes = spec.src_path.stat().st_size
        sha = maybe_read_sha256_sidecar(spec.src_path) if trust_sha256_sidecar else None
        if sha is None:
            sha = streaming_sha256(spec.src_path)

        dst_bin = out_dir / clean_name
        used_mode = stage_binary_file(spec.src_path, dst_bin, link_mode)
        link_results[clean_name] = used_mode

        clean_mirrors: List[str] = []
        for m_url in spec.mirrors:
            ms = str(m_url).strip()
            if not kotlin_is_allowed_download_url(ms):
                raise ValueError(f"Disallowed mirror URL for {clean_name!r}: {ms!r}")
            clean_mirrors.append(ms)

        manifest_files.append({
            "id": spec.id,
            "name": spec.name,
            "filename": clean_name,
            "role": spec.role,
            "size_bytes": int(size_bytes),
            "sha256": sha,
            "description": spec.description,
            "required": bool(spec.required),
            "recommended": bool(spec.recommended),
            "mirrors": clean_mirrors,
            "min_ram_mib": int(spec.min_ram_mib),
            "format": spec.fmt_label,
            "license": "apache-2.0",
        })

    # 2. Emit exact APK-compatible `manifest.json` & verify via Kotlin parser mirror!
    now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_doc = {
        "schema_version": 1,
        "repo_id": HF_REPO_ID,
        "base_url": HF_BASE_URL,
        "engine_repo_url": GITHUB_REPO_URL,
        "android_repo_url": ANDROID_REPO_URL,
        "base_model": BASE_MODEL_ID,
        "release_tag": release_tag,
        "engine_release_tag": engine_tag,
        "android_release_tag": android_tag,
        "generated_utc": now_utc,
        "license": "apache-2.0",
        "files": manifest_files,
    }
    manifest_text = json.dumps(manifest_doc, indent=2) + "\n"
    kotlin_parsed = kotlin_parse_manifest_sim(manifest_text)
    assert len(kotlin_parsed) == len(manifest_files), "Kotlin manifest parser dropped an entry!"
    (out_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")

    # Emit standard `SHA256SUMS.txt` alongside `manifest.json` + copy Apache-2.0 LICENSE/NOTICE
    sha_lines = [f"{f['sha256']}  {f['filename']}" for f in manifest_files]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    for legal_name in ("LICENSE", "NOTICE"):
        legal_src = repo_root / legal_name
        if not legal_src.is_file():
            legal_src = repo_root / "docs" / "hf_release" / legal_name
        if legal_src.is_file():
            shutil.copy2(legal_src, out_dir / legal_name)

    # 3. Copy clean reproducible recipe scripts + eval JSON + REPRODUCE.md
    copied_recipes: List[str] = []
    for rel_src, dst_name, is_required in RECIPE_SOURCES:
        src_p = repo_root / rel_src
        if not src_p.is_file():
            if is_required:
                raise FileNotFoundError(f"Required recipe file missing in repo: {src_p}")
            continue
        shutil.copy2(src_p, recipe_dir / dst_name)
        copied_recipes.append(dst_name)

    eval_doc: Optional[Dict[str, Any]] = None
    if eval_json_path is not None:
        if not eval_json_path.is_file():
            raise FileNotFoundError(f"--eval-json not found: {eval_json_path}")
        eval_raw = eval_json_path.read_text(encoding="utf-8")
        eval_doc = json.loads(eval_raw)
        (recipe_dir / "eval_kld.json").write_text(json.dumps(eval_doc, indent=2) + "\n", encoding="utf-8")
        copied_recipes.append("eval_kld.json")

    bench_doc: Optional[Dict[str, Any]] = None
    if bench_json_path is not None:
        if not bench_json_path.is_file():
            raise FileNotFoundError(f"--bench-json not found: {bench_json_path}")
        bench_doc = json.loads(bench_json_path.read_text(encoding="utf-8"))
        (recipe_dir / "bench_rm11_stock.json").write_text(json.dumps(bench_doc, indent=2) + "\n", encoding="utf-8")
        copied_recipes.append("bench_rm11_stock.json")

    eval_metrics = parse_eval_metrics(eval_doc)

    trunk_fn = next((f["filename"] for f in manifest_files if f["role"] == "trunk"), DEFAULT_CANONICAL_NAMES["trunk"])
    engram_q4_fn = next(
        (f["filename"] for f in manifest_files if f["role"] == "engram" and "q4" in f["filename"].lower() and "i8" not in f["filename"].lower()),
        None,
    )
    engram_i8_fn = next(
        (f["filename"] for f in manifest_files if f["role"] == "engram" and "i8" in f["filename"].lower()),
        None,
    )
    vision_fn = next((f["filename"] for f in manifest_files if f["role"] == "vision"), None)
    dflash_fn = next((f["filename"] for f in manifest_files if f["role"] == "dflash2"), None)

    reproduce_md = render_reproduce_md(
        trunk_filename=trunk_fn,
        engram_q4_filename=engram_q4_fn,
        engram_i8_filename=engram_i8_fn,
        vision_filename=vision_fn,
        dflash2_filename=dflash_fn,
        eval_metrics=eval_metrics,
    )
    (recipe_dir / "REPRODUCE.md").write_text(reproduce_md, encoding="utf-8")
    copied_recipes.append("REPRODUCE.md")

    # 4. Generate publication-grade Hugging Face model card README.md
    readme_md = render_hf_readme(
        manifest_files=manifest_files,
        eval_metrics=eval_metrics,
        bench_doc=bench_doc,
        release_tag=release_tag,
        engine_tag=engine_tag,
        android_tag=android_tag,
    )
    (out_dir / "README.md").write_text(readme_md, encoding="utf-8")

    # 5. Fail-closed hygiene check across ALL staged text/JSON/recipe files!
    hygiene_hits = scan_directory_hygiene(out_dir)
    if hygiene_hits:
        raise RuntimeError(
            "Hygiene gate FAILED on staged HF bundle (local paths/secrets detected):\n  "
            + "\n  ".join(hygiene_hits[:20])
        )

    return {
        "repo_id": HF_REPO_ID,
        "manifest_url": HF_MANIFEST_URL,
        "out_dir": str(out_dir),
        "n_binary_artifacts": len(manifest_files),
        "total_binary_bytes": sum(int(f["size_bytes"]) for f in manifest_files),
        "link_modes": link_results,
        "recipe_files": sorted(copied_recipes),
        "kotlin_manifest_entries_verified": len(kotlin_parsed),
        "hygiene_hits": 0,
    }


def verify_staged_bundle(
    stage_dir: Path,
    *,
    repo_root: Optional[Path] = None,
    check_sha256: bool = False,
    catalog_kt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Offline pre-upload verifier for an assembled HF release directory."""
    stage_dir = stage_dir.resolve()
    manifest_p = stage_dir / "manifest.json"
    readme_p = stage_dir / "README.md"
    recipe_dir = stage_dir / "recipe"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {stage_dir}")
    if not readme_p.is_file():
        raise FileNotFoundError(f"Missing README.md in {stage_dir}")
    if not recipe_dir.is_dir():
        raise FileNotFoundError(f"Missing recipe/ directory in {stage_dir}")

    m_text = manifest_p.read_text(encoding="utf-8")
    m_doc = json.loads(m_text)
    parsed = kotlin_parse_manifest_sim(m_text)

    verified_files: List[Dict[str, Any]] = []
    for item in parsed:
        fn = item["filename"]
        fp = stage_dir / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Manifest entry missing on disk: {fp}")
        st_size = fp.stat().st_size
        if st_size != item["sizeBytes"]:
            raise ValueError(f"Size mismatch for {fn}: manifest={item['sizeBytes']}, disk={st_size}")
        if item["role"] != "other":
            ext_role = ROLE_BY_EXT.get(Path(fn).suffix.lower(), "other")
            if ext_role != item["role"]:
                raise ValueError(f"Extension/role mismatch for {fn}: ext->{ext_role}, role={item['role']}")
        sha_ok = False
        if check_sha256:
            actual_sha = streaming_sha256(fp)
            if actual_sha != item["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {fn}: manifest={item['sha256']}, actual={actual_sha}")
            sha_ok = True
        verified_files.append({"filename": fn, "role": item["role"], "size_bytes": st_size, "sha256_checked": sha_ok})

    readme_txt = readme_p.read_text(encoding="utf-8")
    if not readme_txt.startswith("---\nbase_model: " + BASE_MODEL_ID + "\nbase_model_relation: quantized\nlicense: apache-2.0\n"):
        raise ValueError("README.md missing canonical YAML frontmatter (base_model + base_model_relation + apache-2.0)")
    sha_sums_p = stage_dir / "SHA256SUMS.txt"
    if not sha_sums_p.is_file():
        raise FileNotFoundError(f"Missing SHA256SUMS.txt in {stage_dir}")
    sums_lines = [ln.strip() for ln in sha_sums_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_sums = [f"{it['sha256']}  {it['filename']}" for it in parsed]
    if sums_lines != expected_sums:
        raise ValueError("SHA256SUMS.txt does not match manifest.json entries 1:1")
    for req_rec in (
        "colab_v4_v104_driver.py", "merge_v4_fitq_q4rm.py", "fitq_ref.h",
        "export_ac_dense_sidecars.py", "eval_engram_q4_ceiling.py",
        "pack_p12_q4rm.py", "pack_engram_page4k_q4.py", "REPRODUCE.md",
    ):
        if not (recipe_dir / req_rec).is_file():
            raise FileNotFoundError(f"Missing required recipe file: recipe/{req_rec}")

    kt_audit = (
        verify_kotlin_source_field_parity(repo_root, m_doc, catalog_kt_path=catalog_kt_path)
        if (repo_root is not None or catalog_kt_path is not None)
        else {"kotlin_source_checked": False}
    )
    hygiene_hits = scan_directory_hygiene(stage_dir)
    if hygiene_hits:
        raise RuntimeError("Hygiene check FAILED:\n  " + "\n  ".join(hygiene_hits[:20]))

    return {
        "passed": True,
        "stage_dir": str(stage_dir),
        "n_artifacts": len(verified_files),
        "total_bytes": sum(f["size_bytes"] for f in verified_files),
        "sha256_checked": bool(check_sha256),
        "kotlin_parity": kt_audit,
        "hygiene_hits": 0,
    }


# =============================================================================
# 4. Offline Self-Test (Kotlin `ModelCatalog.kt` Parity + Hygiene Gate)
# =============================================================================

def _resolve_android_catalog_kt(
    repo_root: Path,
    catalog_kt_path: Optional[Path] = None,
) -> Optional[Path]:
    """Locate sibling `harmony-android` `ModelCatalog.kt` (or explicit override)."""
    if catalog_kt_path is not None:
        return catalog_kt_path if catalog_kt_path.is_file() else None
    env_override = os.environ.get("HARMONY_ANDROID_CATALOG_KT", "").strip()
    if env_override:
        p = Path(env_override)
        if p.is_file():
            return p
    rel_kt = Path("app") / "src" / "main" / "java" / "com" / "harmony" / "qwen4" / "models" / "ModelCatalog.kt"
    candidates = (
        repo_root.parent / "harmony-android" / rel_kt,
        repo_root.parent / "harmony-android-stage" / rel_kt,
        repo_root / "android" / "harmony-app" / rel_kt,
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def verify_kotlin_source_field_parity(
    repo_root: Path,
    manifest_doc: Dict[str, Any],
    *,
    catalog_kt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Cross-check emitted `manifest.json` keys directly against live `ModelCatalog.kt`."""
    kt_path = _resolve_android_catalog_kt(repo_root, catalog_kt_path=catalog_kt_path)
    if kt_path is None:
        return {"kotlin_source_checked": False}
    kt_txt = kt_path.read_text(encoding="utf-8")

    # Verify HF_REPO_ID, HF_BASE_URL, GITHUB_REPO_URL & ANDROID_REPO_URL constants match 1:1
    assert f'HF_REPO_ID = "{HF_REPO_ID}"' in kt_txt, "HF_REPO_ID drift vs ModelCatalog.kt!"
    assert f'HF_BASE_URL = "{HF_BASE_URL}"' in kt_txt, "HF_BASE_URL drift vs ModelCatalog.kt!"
    assert f'GITHUB_REPO_URL = "{GITHUB_REPO_URL}"' in kt_txt, "GITHUB_REPO_URL drift vs ModelCatalog.kt!"
    assert f'ANDROID_REPO_URL = "{ANDROID_REPO_URL}"' in kt_txt, "ANDROID_REPO_URL drift vs ModelCatalog.kt!"

    # Extract every JSON key read inside parseManifestJson() in ModelCatalog.kt
    parse_idx = kt_txt.index("fun parseManifestJson")
    parse_body = kt_txt[parse_idx:]
    kt_keys = set(re.findall(r'opt(?:String|Long|Boolean|JSONArray)\("([a-z0-9_]+)"', parse_body))
    # Required primary keys (excluding fallback aliases & optional v3.0.0 sidecar companion fields)
    optional_keys = {
        "files", "artifacts", "path", "size",
        "companion_filename", "companion_size_bytes", "companion_sha256",
    }
    primary_item_keys = kt_keys - optional_keys
    assert "files" in manifest_doc and isinstance(manifest_doc["files"], list)
    for entry in manifest_doc["files"]:
        missing = primary_item_keys - set(entry.keys())
        assert not missing, f"manifest.json entry {entry.get('filename')} missing Kotlin keys: {missing}"

    # Verify every role in manifest is declared in Kotlin enum ModelRole
    kt_roles = set(re.findall(r'\("([a-z0-9_]+)",\s*"[^"]+"\)', kt_txt))
    for entry in manifest_doc["files"]:
        assert entry["role"] in kt_roles, f"Role {entry['role']!r} not in ModelCatalog.kt ModelRole {kt_roles}"

    return {
        "kotlin_source_checked": True,
        "kotlin_keys_verified": sorted(primary_item_keys),
        "kotlin_roles_verified": sorted(kt_roles),
    }


def run_selftest() -> None:
    print("=== tools/build_hf_release_bundle.py end-to-end self-test ===")
    repo_root = Path(__file__).resolve().parent.parent
    td = Path(tempfile.mkdtemp(prefix="harmony_hf_bundle_st_"))
    try:
        src_dir = td / "src_bins"
        out_dir = td / "hf_stage"
        src_dir.mkdir(parents=True, exist_ok=True)

        # Create synthetic binary files matching all 6 canonical artifacts (incl. Q4 default + I8 optional Engram)
        synth_payloads = {
            "V4_fitq_10g_base.q4rm": b"Q4RM" + os.urandom(4092),
            "engram_page4k_q4.q4e2": b"Q4E2" + os.urandom(4092),
            "engram_page4k_i8.q4e2": b"Q4E2" + os.urandom(8188),
            "qwen4_vision_q8.q4v": b"Q4VS" + os.urandom(2044),
            "dflash2_oceanz_hvx_w4q8.q4d": b"Q4DF" + os.urandom(2044),
            "tokenizer.q4t": b"Q4TK" + os.urandom(1020),
        }
        expected_shas: Dict[str, str] = {}
        for fn, data in synth_payloads.items():
            p = src_dir / fn
            p.write_bytes(data)
            expected_shas[fn] = hashlib.sha256(data).hexdigest()

        eval_p = src_dir / "eval_kld.json"
        eval_p.write_text(json.dumps({
            "overall": {
                "kl_mean": 0.04582,
                "rev_kl_mean": 0.04119,
                "top1_agree": 94.85,
                "ppl_quant": 6.412,
                "ppl_orig": 6.235,
                "tokens_scored": 4096,
            }
        }, indent=2) + "\n", encoding="utf-8")

        bench_p = src_dir / "bench.json"
        bench_p.write_text(json.dumps({
            "decode_zero_miss_tps": "24.0 tok/s (MTP) / 29.6 read",
            "decode_engram_tps": "23.5 tok/s (Q4E2 907K LRU)",
            "prefill_pp512_tps": "66.0 tok/s",
            "vision_latency_ms": "78 ms / 142 ms",
            "dma_buf_gib": "10.12 GiB",
        }, indent=2) + "\n", encoding="utf-8")

        gh_mirror_tok = f"https://github.com/midhatn/harmony-hexagon-v81/releases/download/{ENGINE_RELEASE_TAG}/tokenizer.q4t"
        specs = [
            BundleArtifactSpec(
                id="trunk_v4_fitq_10g", name="Qwen4-35B-A3B V4 FitQ 10G (Recommended)",
                src_path=src_dir / "V4_fitq_10g_base.q4rm", filename="V4_fitq_10g_base.q4rm",
                role="trunk", description="100%-RAM Hexagon NPU FitQ v1.0.4 + AlphaCentauri trunk (~10.15 GiB).",
                required=True, recommended=True, min_ram_mib=11000, fmt_label="Q4RM_FITQ_V4",
            ),
            BundleArtifactSpec(
                id="tokenizer", name="Qwen4 Binary Tokenizer",
                src_path=src_dir / "tokenizer.q4t", filename="tokenizer.q4t",
                role="tokenizer", description="248,320-token BPE tokenizer with chat, reasoning & tool templates.",
                required=True, recommended=True, min_ram_mib=32, fmt_label="Q4T_V1",
                mirrors=(gh_mirror_tok,),
            ),
            BundleArtifactSpec(
                id="engram_q4", name="Engram Q4 Lloyd-4 — Compact / Fast Download (10.57 GB • Default)",
                src_path=src_dir / "engram_page4k_q4.q4e2", filename="engram_page4k_q4.q4e2",
                role="engram", description="Compact 0-RAM UFS 4.1 O_DIRECT Engram (~21 GB bundle): 95.5% Top-1, 0.015 Macro KL, 1.87x denser 906K-row RAM cache.",
                required=False, recommended=True, min_ram_mib=64, fmt_label="Q4E2_PAGE4K_Q4_LLOYD",
            ),
            BundleArtifactSpec(
                id="dflash2_drafter", name="OceanZ DFlash2 Speculative Drafter (HVX W4/Q8)",
                src_path=src_dir / "dflash2_oceanz_hvx_w4q8.q4d", filename="dflash2_oceanz_hvx_w4q8.q4d",
                role="dflash2", description="5-layer OceanZ DFlash2 parallel speculative drafter (~263 MiB).",
                required=False, recommended=True, min_ram_mib=320, fmt_label="Q4DF_HVX_W4Q8",
            ),
            BundleArtifactSpec(
                id="vision_27l", name="Qwen4 27L Vision Encoder (Q8)",
                src_path=src_dir / "qwen4_vision_q8.q4v", filename="qwen4_vision_q8.q4v",
                role="vision", description="On-device Hexagon NPU 27L ViT for image & video understanding (~451 MiB).",
                required=False, recommended=True, min_ram_mib=512, fmt_label="Q4V_Q8_0",
            ),
            BundleArtifactSpec(
                id="engram_q4e2", name="Engram INT8 — Max Intelligence (21.14 GB)",
                src_path=src_dir / "engram_page4k_i8.q4e2", filename="engram_page4k_i8.q4e2",
                role="engram", description="Max-Intelligence 0-RAM UFS 4.1 O_DIRECT Engram (~32 GB bundle): 96.0% Top-1, 0.010 Macro KL (43.9 dB SQNR).",
                required=False, recommended=False, min_ram_mib=64, fmt_label="Q4E2_PAGE4K_I8",
            ),
        ]

        res = assemble_hf_release_bundle(
            artifacts=specs, out_dir=out_dir, repo_root=repo_root,
            eval_json_path=eval_p, bench_json_path=bench_p, link_mode="symlink",
        )
        assert res["hygiene_hits"] == 0 and res["n_binary_artifacts"] == 6

        # Verify manifest.json content, SHA-256 parity, mirrors allowlist, resolveOnboardingBundle, and Kotlin ModelCatalog.kt parity
        m_text = (out_dir / "manifest.json").read_text(encoding="utf-8")
        m_doc = json.loads(m_text)
        k_parsed = kotlin_parse_manifest_sim(m_text)
        assert len(k_parsed) == 6
        for item in k_parsed:
            fn = item["filename"]
            assert item["sha256"] == expected_shas[fn], f"SHA mismatch for {fn}"
            assert item["sizeBytes"] == len(synth_payloads[fn]), f"Size mismatch for {fn}"
            assert item["downloadUrl"] == f"{HF_BASE_URL}{fn}"
            if fn == "tokenizer.q4t":
                assert item["mirrors"] == [gh_mirror_tok]
        # Verify Kotlin ModelCatalog.resolveOnboardingBundle selects exact Q4_FAST vs I8_MAX vs NONE!
        q4_bundle = [x["filename"] for x in kotlin_resolve_onboarding_sim(k_parsed, "Q4_FAST")]
        i8_bundle = [x["filename"] for x in kotlin_resolve_onboarding_sim(k_parsed, "I8_MAX")]
        no_bundle = [x["filename"] for x in kotlin_resolve_onboarding_sim(k_parsed, "NONE")]
        assert "engram_page4k_q4.q4e2" in q4_bundle and "engram_page4k_i8.q4e2" not in q4_bundle
        assert "engram_page4k_i8.q4e2" in i8_bundle and "engram_page4k_q4.q4e2" not in i8_bundle
        assert "engram_page4k_q4.q4e2" not in no_bundle and "engram_page4k_i8.q4e2" not in no_bundle

        # Verify disallowed third-party mirror URL is strictly rejected!
        assert not kotlin_is_allowed_download_url("https://evil.example.com/tokenizer.q4t")
        assert kotlin_is_allowed_download_url(gh_mirror_tok)
        assert kotlin_is_allowed_download_url(f"https://github.com/midhatn/harmony-android/releases/download/{ANDROID_RELEASE_TAG}/tokenizer.q4t")

        kt_audit = verify_kotlin_source_field_parity(repo_root, m_doc)
        if kt_audit.get("kotlin_source_checked"):
            assert "mirrors" in kt_audit["kotlin_keys_verified"], f"Expected mirrors key in {kt_audit}"
            print(f"  [PASS] Kotlin ModelCatalog.kt 1:1 field, role & Q4/I8 resolveOnboardingBundle parity OK: keys={kt_audit['kotlin_keys_verified']}")
        else:
            print("  [INFO] Standalone engine checkout (no sibling harmony-android ModelCatalog.kt); skipped live Kotlin source check")

        # Verify ALL required recipe/ files, LICENSE, NOTICE, SHA256SUMS.txt, and YAML frontmatter in README.md
        for req_recipe in (
            "colab_v4_v104_driver.py", "merge_v4_fitq_q4rm.py", "fitq_ref.h",
            "export_ac_dense_sidecars.py", "eval_engram_q4_ceiling.py",
            "pack_p12_q4rm.py", "pack_engram_page4k_q4.py", "eval_kld.json", "REPRODUCE.md",
        ):
            assert (out_dir / "recipe" / req_recipe).is_file(), f"Missing recipe/{req_recipe}"
        for legal_f in ("LICENSE", "NOTICE", "SHA256SUMS.txt"):
            assert (out_dir / legal_f).is_file(), f"Missing staged {legal_f}"
        readme_txt = (out_dir / "README.md").read_text(encoding="utf-8")
        assert readme_txt.startswith("---\nbase_model: Qwen/Qwen4-35B-A3B\nbase_model_relation: quantized\nlicense: apache-2.0\n")
        assert GITHUB_REPO_URL in readme_txt and ANDROID_REPO_URL in readme_txt
        assert ENGINE_RELEASE_URL in readme_txt and ANDROID_RELEASE_URL in readme_txt
        assert "engram_page4k_q4.q4e2" in readme_txt and "engram_page4k_i8.q4e2" in readme_txt
        assert "95.49%" in readme_txt and "96.02%" in readme_txt and "43.9 dB" in readme_txt
        for tag in ("qwen4", "hexagon-v81", "snapdragon", "fitq", "alphacentauri", "android", "mobile"):
            assert f"  - {tag}\n" in readme_txt, f"Missing YAML tag: {tag}"
        assert "0.04582" in readme_txt and "24.0 tok/s" in readme_txt

        # Verify offline pre-upload verifier (--verify-only --check-sha256)
        v_rep = verify_staged_bundle(out_dir, repo_root=repo_root, check_sha256=True)
        assert v_rep["passed"] and v_rep["n_artifacts"] == 6 and v_rep["hygiene_hits"] == 0

        # Verify hygiene scanner actively catches injected local paths, tokens, and private IPs
        # (constructed dynamically so this source file itself contains 0 literal matches)
        probe_win = "leaked path " + "C:" + "\\" + "Users" + "\\" + "sample" + "\\" + "file.bin"
        probe_fwd = "leaked path " + "D:" + "/AI" + "/sample/file.bin"
        probe_tok = "token " + "hf" + "_" + ("A" * 24)
        probe_ip = "host " + "192" + ".168.1.42"
        probe_adb = "run " + "adb" + " -s " + "DEADBEEF01 shell"
        assert len(scan_text_hygiene(probe_win, "test")) == 1
        assert len(scan_text_hygiene(probe_fwd, "test")) == 1
        assert len(scan_text_hygiene(probe_tok, "test")) == 1
        assert len(scan_text_hygiene(probe_ip, "test")) == 1
        assert len(scan_text_hygiene(probe_adb, "test")) == 1
        assert scan_directory_hygiene(out_dir) == []
        # Also verify this builder script itself passes hygiene scan with 0 hits
        assert scan_text_hygiene(Path(__file__).read_text(encoding="utf-8"), "self") == []
        # Also verify CLI tag & trunk-name override path (`--trunk-name`, `--engine-tag`, `--android-tag`)
        import contextlib, io  # noqa: WPS433
        out_dir_ov = td / "hf_stage_override"
        with contextlib.redirect_stdout(io.StringIO()):
            main([
                "--trunk", str(src_dir / "V4_fitq_10g_base.q4rm"),
                "--trunk-name", "Qwen4-35B-A3B-Harmony-V4_fitq_10g_ac.q4rm",
                "--tokenizer", str(src_dir / "tokenizer.q4t"),
                "--engram-q4", str(src_dir / "engram_page4k_q4.q4e2"),
                "--out-dir", str(out_dir_ov),
                "--symlink",
                "--release-tag", "v4.3-arm28a",
                "--engine-tag", "v0.5.0-arm28a",
                "--android-tag", "v0.2.0",
                "--repo-root", str(repo_root),
            ])
        m_ov = json.loads((out_dir_ov / "manifest.json").read_text(encoding="utf-8"))
        assert m_ov["release_tag"] == "v4.3-arm28a"
        assert m_ov["engine_release_tag"] == "v0.5.0-arm28a"
        assert m_ov["android_release_tag"] == "v0.2.0"
        assert m_ov["files"][0]["filename"] == "Qwen4-35B-A3B-Harmony-V4_fitq_10g_ac.q4rm"
        rm_ov = (out_dir_ov / "README.md").read_text(encoding="utf-8")
        assert f"{GITHUB_REPO_URL}/releases/tag/v0.5.0-arm28a" in rm_ov
        assert f"{ANDROID_REPO_URL}/releases/tag/v0.2.0" in rm_ov
        assert "Qwen4-35B-A3B-Harmony-V4_fitq_10g_ac.q4rm" in rm_ov
        v_ov = verify_staged_bundle(out_dir_ov, repo_root=repo_root, check_sha256=True)
        assert v_ov["passed"] and v_ov["hygiene_hits"] == 0

        print(
            f"  [PASS] Staged bundle verified: 6 binaries ({res['link_modes']}), "
            f"{len(res['recipe_files'])} recipe files, README.md YAML + 3-repo links + Q4/I8 Engram + mirrors + "
            f"CLI --trunk-name/--engine-tag/--android-tag override OK, hygiene=0 leaks"
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)
    print("[PASS] tools/build_hf_release_bundle.py SELFTEST PASS!")


# =============================================================================
# 5. CLI Entrypoint
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build self-contained MidhatN/Qwen4-35B-A3B-HexagonV81 Hugging Face release bundle",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--selftest", action="store_true", help="Run synthetic bundle + Kotlin ModelCatalog.kt parity self-test")
    p.add_argument("--verify-only", default=None, metavar="STAGE_DIR", help="Verify an already-staged HF release directory offline")
    p.add_argument("--check-sha256", action="store_true", help="With --verify-only: re-hash every binary artifact to verify SHA-256")
    p.add_argument("--trunk", default=None, metavar="FILE.q4rm", help="Winning V4 trunk .q4rm artifact (required unless --selftest)")
    p.add_argument("--trunk-name", default=None, help="Optional canonical HF filename override for --trunk (default: source basename)")
    p.add_argument("--extra-trunk", action="append", default=[], metavar="FILE.q4rm", help="Optional additional .q4rm profile trunk (repeatable)")
    p.add_argument("--engram-q4", default=None, metavar="FILE.q4e2",
                   help="Default compact 10.57 GB ENGRAM_PAGE4K_Q4 (Q4_LLOYD=71) artifact (recommended=true, required=false 1:1 w/ ModelCatalog.kt)")
    p.add_argument("--engram-q4-required", action="store_true",
                   help="Optional override: mark --engram-q4 as required=true (default is required=false so I8_MAX / NONE onboarding stays selectable)")
    p.add_argument("--engram-q4-optional", action="store_true",
                   help="Backward-compatible flag (engram-q4 is already required=false, recommended=true by default)")
    p.add_argument("--engram-i8", "--engram", dest="engram_i8", default=None, metavar="FILE.q4e2",
                   help="Optional Max-Intelligence 21.14 GB ENGRAM_PAGE4K_I8 artifact")
    p.add_argument("--vision", default=None, metavar="FILE.q4v", help="Qwen4 27L Vision encoder .q4v artifact")
    p.add_argument("--dflash2", default=None, metavar="FILE.q4d", help="OceanZ DFlash2 drafter .q4d artifact")
    p.add_argument("--tokenizer", default=None, metavar="FILE.q4t", help="Binary Qwen4 tokenizer .q4t artifact")
    p.add_argument("--profile", default=None, metavar="FILE.q4p", help="Optional expert routing profile .q4p artifact")
    p.add_argument("--mirror", action="append", default=[], metavar="FILENAME=HTTPS_URL",
                   help="Optional allowlisted HTTPS mirror URL for a staged filename (repeatable)")
    p.add_argument("--eval-json", default=None, metavar="EVAL.json", help="Held-out BF16 KLD evaluation JSON (copied to recipe/eval_kld.json)")
    p.add_argument("--bench-json", default=None, metavar="BENCH.json", help="Optional live Redmagic 11 Pro stock-clock benchmark JSON")
    p.add_argument("--out-dir", default=None, metavar="DIR", help="Output HF upload staging directory")
    p.add_argument("--symlink", action="store_true", help="Symlink large binary artifacts instead of hardlinking/copying")
    p.add_argument("--copy", action="store_true", help="Copy binary artifacts instead of hardlinking/symlinking")
    p.add_argument("--trust-sha256-sidecar", action="store_true", help="Reuse sibling <file>.sha256 digest if present")
    p.add_argument("--release-tag", default="v4.2-arm24a", help="Release tag embedded in manifest.json and README.md")
    p.add_argument("--engine-tag", default=ENGINE_RELEASE_TAG, help=f"Engine release tag embedded in manifest.json and README.md (default: {ENGINE_RELEASE_TAG})")
    p.add_argument("--android-tag", default=ANDROID_RELEASE_TAG, help=f"Android app release tag embedded in manifest.json and README.md (default: {ANDROID_RELEASE_TAG})")
    p.add_argument("--android-catalog-kt", default=None, metavar="ModelCatalog.kt", help="Optional external ModelCatalog.kt path for --verify-only parity check")
    p.add_argument("--repo-root", default=str(Path(__file__).resolve().parent.parent), help="Harmony repository root containing recipe scripts")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.selftest:
        run_selftest()
        return
    if args.verify_only:
        rep = verify_staged_bundle(
            Path(args.verify_only),
            repo_root=Path(args.repo_root),
            check_sha256=args.check_sha256,
            catalog_kt_path=Path(args.android_catalog_kt) if args.android_catalog_kt else None,
        )
        print(json.dumps(rep, indent=2))
        return
    if not args.out_dir or not args.trunk:
        raise SystemExit("--trunk and --out-dir are required (or pass --selftest)")

    link_mode = "symlink" if args.symlink else ("copy" if args.copy else "hardlink")
    mirrors_by_fn: Dict[str, List[str]] = {}
    for raw_m in args.mirror:
        if "=" not in raw_m:
            raise SystemExit(f"Invalid --mirror {raw_m!r}; expected FILENAME=HTTPS_URL")
        m_fn, m_url = raw_m.split("=", 1)
        mirrors_by_fn.setdefault(m_fn.strip(), []).append(m_url.strip())

    def _m(fn: str) -> Tuple[str, ...]:
        return tuple(mirrors_by_fn.get(fn, ()))

    artifacts: List[BundleArtifactSpec] = []

    trunk_p = Path(args.trunk)
    trunk_fn = args.trunk_name or trunk_p.name
    artifacts.append(BundleArtifactSpec(
        id="trunk_v4_fitq_10g",
        name="Qwen4-35B-A3B V4 FitQ 10G (Recommended)",
        src_path=trunk_p,
        filename=trunk_fn,
        role="trunk",
        description="100%-RAM Hexagon NPU FitQ v1.0.4 + AlphaCentauri trunk (~10.15 GiB) for 16 GB Snapdragon flagships.",
        required=True,
        recommended=True,
        min_ram_mib=11000,
        fmt_label="Q4RM_FITQ_V4",
        mirrors=_m(trunk_fn),
    ))

    if args.tokenizer:
        tp = Path(args.tokenizer)
        artifacts.append(BundleArtifactSpec(
            id="tokenizer",
            name="Qwen4 Binary Tokenizer",
            src_path=tp,
            filename=tp.name,
            role="tokenizer",
            description="Zero-dependency 248,320-token BPE binary tokenizer with chat, reasoning & native tool templates.",
            required=True,
            recommended=True,
            min_ram_mib=32,
            fmt_label="Q4T_V1",
            mirrors=_m(tp.name),
        ))

    if args.engram_q4:
        eq4 = Path(args.engram_q4)
        artifacts.append(BundleArtifactSpec(
            id="engram_q4",
            name="Engram Q4 Lloyd-4 — Compact / Fast Download (10.57 GB • Default)",
            src_path=eq4,
            filename=eq4.name,
            role="engram",
            description="Compact 0-RAM UFS 4.1 O_DIRECT Engram (~21 GB bundle): 95.5% Top-1, 0.015 Macro KL, 1.87x denser 906K-row RAM cache.",
            required=(bool(args.engram_q4_required) and not bool(args.engram_q4_optional)),
            recommended=True,
            min_ram_mib=64,
            fmt_label="Q4E2_PAGE4K_Q4_LLOYD",
            mirrors=_m(eq4.name),
        ))

    if args.dflash2:
        dp = Path(args.dflash2)
        artifacts.append(BundleArtifactSpec(
            id="dflash2_drafter",
            name="OceanZ DFlash2 Speculative Drafter (HVX W4/Q8)",
            src_path=dp,
            filename=dp.name,
            role="dflash2",
            description="5-layer OceanZ DFlash2 parallel speculative drafter (~263 MiB) boosting decode throughput.",
            required=False,
            recommended=True,
            min_ram_mib=320,
            fmt_label="Q4DF_HVX_W4Q8",
            mirrors=_m(dp.name),
        ))

    if args.vision:
        vp = Path(args.vision)
        artifacts.append(BundleArtifactSpec(
            id="vision_27l",
            name="Qwen4 27L Vision Encoder (Q8)",
            src_path=vp,
            filename=vp.name,
            role="vision",
            description="On-device Hexagon NPU 27L Vision Transformer for image & video understanding (~451 MiB, 0 MB idle).",
            required=False,
            recommended=True,
            min_ram_mib=512,
            fmt_label="Q4V_Q8_0",
            mirrors=_m(vp.name),
        ))

    if args.engram_i8:
        ep = Path(args.engram_i8)
        artifacts.append(BundleArtifactSpec(
            id="engram_q4e2",
            name="Engram INT8 — Max Intelligence (21.14 GB)",
            src_path=ep,
            filename=ep.name,
            role="engram",
            description="Max-Intelligence 0-RAM UFS 4.1 O_DIRECT Engram (~32 GB bundle): 96.0% Top-1, 0.010 Macro KL (43.9 dB SQNR).",
            required=False,
            recommended=False,
            min_ram_mib=64,
            fmt_label="Q4E2_PAGE4K_I8",
            mirrors=_m(ep.name),
        ))

    if args.profile:
        pp = Path(args.profile)
        artifacts.append(BundleArtifactSpec(
            id="routing_profile",
            name="Expert Routing Profile (40x256)",
            src_path=pp,
            filename=pp.name,
            role="profile",
            description="Calibrated 40x256 expert activation frequency profile for hot-cache pinning.",
            required=False,
            recommended=False,
            min_ram_mib=1,
            fmt_label="Q4PR_V1",
            mirrors=_m(pp.name),
        ))

    for idx, extra_t in enumerate(args.extra_trunk):
        xp = Path(extra_t)
        artifacts.append(BundleArtifactSpec(
            id=f"trunk_extra_{idx + 1}_{kotlin_sanitize_filename(xp.stem).lower()}",
            name=f"Qwen4-35B-A3B Optional Trunk ({xp.stem})",
            src_path=xp,
            filename=xp.name,
            role="trunk",
            description=f"Optional Harmony .q4rm trunk profile ({xp.name}).",
            required=False,
            recommended=False,
            min_ram_mib=11000,
            fmt_label="Q4RM_OPTIONAL",
        ))

    res = assemble_hf_release_bundle(
        artifacts=artifacts,
        out_dir=Path(args.out_dir),
        repo_root=Path(args.repo_root),
        eval_json_path=Path(args.eval_json) if args.eval_json else None,
        bench_json_path=Path(args.bench_json) if args.bench_json else None,
        link_mode=link_mode,
        trust_sha256_sidecar=args.trust_sha256_sidecar,
        release_tag=args.release_tag,
        engine_tag=args.engine_tag,
        android_tag=args.android_tag,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
