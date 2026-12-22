#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""build_arabic_real_dataset.py — Multi-Source Commercial-Safe Real Arabic Typography
Dataset Builder for `Ming-Image-0.2-Design` Arabic LoRA Training (#1468).

Strict Commercial-Safe License Allowlist (fail-closed):
  - ALLOWED ONLY: `mit`, `apache-2.0`, `bsd-3-clause`, `cc-by-4.0`, `ofl-1.1`.
  - EXPLICITLY BLOCKED: any `nc` / `nd` / `cc-by-nc-nd-4.0` (e.g. `freococo/ocr_arabic_books`),
    `byom-research-nc`, `gpl`, `agpl`, `proprietary`, or `unknown` license!

Supported Sources (mixed into a unified 512x512 or 672x672 `metadata.jsonl`):
  1. `evarest` (`Melaraby/EvArEST-dataset-for-Arabic-scene-text-recognition`, `bsd-3-clause`):
     Real-world Arabic street signs & storefronts (`image_bytes` / `full_text`), filtered by
     min resolution and clean Arabic length `3..64` chars, aspect-preserved framed (0 stretching!).
  2. `seemorg_books` (`seemorg/books-ocr`, `mit` — Waraqa v1 MIT book source) &
     `loay_scans` (`loay/arabic-ocr-synthetic-scans-faker-300k`, `cc-by-4.0`):
     Real/scanned printed Arabic book typography with *tashkeel* & Eastern numerals (`٠–٩`).
  3. `composited_signage` (`gen_arabic_typo_dataset.py`, `apache-2.0`):
     Multi-font HarfBuzz (`libraqm`) Arabic + dedicated Latin bold signage composited onto
     real photorealistic backgrounds (`--bg-dir`) or procedural templates.
  4. `anchor_preservation` (`--anchor-dir`, `20–30%` mix, default `25%`):
     Non-Arabic photorealistic anchor pairs (hands/fingers, portraits, English signage) so
     LoRA fine-tuning NEVER degrades `#1` Elo photorealism or hand anatomy.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import gen_arabic_typo_dataset as gen_ds  # noqa: E402
import train_ming02_arabic_lora as tr_lora  # noqa: E402


class LicensePolicyError(ValueError):
    """Raised when a dataset or source fails the fail-closed commercial-safe license allowlist."""


# =============================================================================
# 1. Fail-Closed Commercial-Safe License Allowlist (#1468)
# =============================================================================

COMMERCIAL_SAFE_LICENSES = frozenset({
    "mit",
    "apache-2.0",
    "bsd-3-clause",
    "cc-by-4.0",
    "ofl-1.1",
})

EXPLICITLY_BLOCKED_DATASETS = frozenset({
    "freococo/ocr_arabic_books",
})

# Verified Hugging Face commercial-safe Arabic typography source registry
COMMERCIAL_ARABIC_SOURCES: Dict[str, Dict[str, Any]] = {
    "evarest": {
        "hf_id": "Melaraby/EvArEST-dataset-for-Arabic-scene-text-recognition",
        "license": "bsd-3-clause",
        "default_split": "train",
        "image_cols": ("image_bytes", "image"),
        "text_cols": ("full_text", "text"),
        "kind": "scene_text",
        "description": "Real-world Arabic street signs & storefronts (EvArEST BSD-3-Clause).",
    },
    "seemorg_books": {
        "hf_id": "seemorg/books-ocr",
        "license": "mit",
        "default_split": "train",
        "image_cols": ("image", "url"),
        "text_cols": ("reviewedContent", "ocrOutput", "text"),
        "kind": "printed_book",
        "description": "Waraqa v1 MIT printed Arabic book OCR corpus.",
    },
    "loay_scans": {
        "hf_id": "loay/arabic-ocr-synthetic-scans-faker-300k",
        "license": "cc-by-4.0",
        "default_split": "train",
        "image_cols": ("image",),
        "text_cols": ("text",),
        "kind": "printed_book",
        "description": "Printed Arabic book scans with tashkeel & Eastern Arabic numerals (CC-BY-4.0).",
    },
    "composited_signage": {
        "hf_id": None,
        "license": "apache-2.0",
        "default_split": "local",
        "kind": "composited_signage",
        "description": "Multi-font HarfBuzz Arabic + Latin signage composited onto real/synthetic scenes.",
    },
}


def normalize_license_id(raw_license: Any) -> str:
    """Normalize an SPDX / HF license field into canonical lowercase string."""
    if raw_license is None:
        return "unknown"
    if isinstance(raw_license, (list, tuple)):
        if len(raw_license) == 1:
            raw_license = raw_license[0]
        else:
            return "multi:" + ",".join(str(x).strip().lower() for x in raw_license)
    s = str(raw_license).strip().lower()
    if s.startswith("license:"):
        s = s[len("license:"):].strip()
    return s


def validate_dataset_license(license_id: Any, *, dataset_name: str = "") -> str:
    """Fail-closed commercial license gate: allows ONLY MIT/Apache-2.0/BSD-3-Clause/CC-BY-4.0/OFL-1.1."""
    ds_norm = dataset_name.strip().lower()
    if ds_norm in EXPLICITLY_BLOCKED_DATASETS:
        raise LicensePolicyError(
            f"Commercial License Gate BLOCKED explicitly non-commercial dataset '{dataset_name}' (CC-BY-NC-ND)!"
        )
    lic = normalize_license_id(license_id)
    if ("-nc" in lic) or ("-nd" in lic) or ("noncommercial" in lic) or ("byom" in lic):
        raise LicensePolicyError(
            f"Commercial License Gate BLOCKED non-commercial/no-derivatives license {lic!r} "
            f"for dataset '{dataset_name or 'unnamed'}'!"
        )
    if lic not in COMMERCIAL_SAFE_LICENSES:
        raise LicensePolicyError(
            f"Commercial License Gate REJECTED license {lic!r} for dataset '{dataset_name or 'unnamed'}'; "
            f"allowed commercial-safe licenses: {sorted(COMMERCIAL_SAFE_LICENSES)}"
        )
    return lic


def verify_hf_dataset_license_live(hf_id: str, timeout_s: float = 15.0) -> str:
    """Query Hugging Face dataset metadata API and enforce `validate_dataset_license` fail-closed."""
    url = f"https://huggingface.co/api/datasets/{hf_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "harmony-license-gate/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    card_lic = (info.get("cardData") or {}).get("license")
    if card_lic is None:
        tags = info.get("tags") or []
        lic_tags = [t for t in tags if isinstance(t, str) and t.startswith("license:")]
        card_lic = lic_tags[0] if lic_tags else "unknown"
    return validate_dataset_license(card_lic, dataset_name=hf_id)


# =============================================================================
# 2. Clean Arabic Text Filtering & Aspect-Preserved Framing (Zero Stretching!)
# =============================================================================

_WS_RE = re.compile(r"\s+")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671]")


def filter_clean_arabic_text(
    raw_text: Any,
    *,
    min_chars: int = 3,
    max_chars: int = 64,
    allow_line_slice: bool = False,
) -> Optional[str]:
    """Validate and clean Arabic text for LoRA captioning (`3..64` chars by default)."""
    if raw_text is None:
        return None
    s = str(raw_text).strip()
    if not s:
        return None

    # For multi-line book pages, optionally pick the cleanest short line within [min_chars, max_chars]
    if allow_line_slice and ("\n" in s or len(s) > max_chars):
        candidates = [
            _WS_RE.sub(" ", ln).strip()
            for ln in s.splitlines()
            if ln.strip()
        ]
        for cand in candidates:
            if min_chars <= len(cand) <= max_chars and _ARABIC_LETTER_RE.search(cand):
                s = cand
                break
        else:
            s = _WS_RE.sub(" ", s).strip()
            if len(s) > max_chars:
                # Cut cleanly on a word boundary <= max_chars
                cut = s[:max_chars].rsplit(" ", 1)[0].strip()
                s = cut if len(cut) >= min_chars else ""

    s = _WS_RE.sub(" ", s).strip()
    if len(s) < min_chars or len(s) > max_chars:
        return None
    if not _ARABIC_LETTER_RE.search(s):
        return None
    # Reject control characters or replacement U+FFFD corruption
    if "\ufffd" in s or any(ord(ch) < 32 for ch in s):
        return None
    return s


def frame_aspect_preserved(
    img: Image.Image,
    *,
    target_size: int = 512,
    pad_mode: str = "edge_blur",
    margin_frac: float = 0.06,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Resize and frame an arbitrary-aspect real photo into `target_size x target_size` with 0 stretching.

    Preserves exact `w/h` aspect ratio of the real Arabic signage/page crop inside a clean
    blurred-context or natural-border square frame (`512x512` or `672x672`).
    """
    if target_size <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}")
    rgb = img.convert("RGB")
    sw, sh = rgb.size
    if sw <= 0 or sh <= 0:
        raise ValueError(f"Invalid source image size: {(sw, sh)}")

    inner = max(16, int(round(target_size * (1.0 - 2.0 * margin_frac))))
    scale = min(float(inner) / float(sw), float(inner) / float(sh))
    nw = max(1, int(round(sw * scale)))
    nh = max(1, int(round(sh * scale)))
    resized = rgb.resize((nw, nh), resample=Image.Resampling.LANCZOS)

    if pad_mode == "edge_blur":
        # Natural defocused ambient backdrop derived from the photo's own colors
        bg = rgb.resize((target_size, target_size), resample=Image.Resampling.BILINEAR)
        bg = bg.filter(ImageFilter.GaussianBlur(radius=max(8.0, target_size / 24.0)))
        bg_arr = (np.asarray(bg, dtype=np.float32) * 0.88).clip(0, 255).astype(np.uint8)
        canvas = Image.fromarray(bg_arr, mode="RGB")
    else:
        border_rgb = tuple(int(x) for x in np.asarray(rgb, dtype=np.float32).mean(axis=(0, 1)))
        canvas = Image.new("RGB", (target_size, target_size), border_rgb)

    ox = (target_size - nw) // 2
    oy = (target_size - nh) // 2
    canvas.paste(resized, (ox, oy))

    orig_aspect = float(sw) / float(sh)
    framed_aspect = float(nw) / float(nh)
    return canvas, {
        "orig_width": sw,
        "orig_height": sh,
        "framed_width": nw,
        "framed_height": nh,
        "aspect_error": round(abs(orig_aspect - framed_aspect) / max(orig_aspect, 1e-6), 6),
        "panel_bbox_norm": [
            round(ox / target_size, 4),
            round(oy / target_size, 4),
            round((ox + nw) / target_size, 4),
            round((oy + nh) / target_size, 4),
        ],
    }


def make_ming02_caption(kind: str, arabic_text: str) -> str:
    """Format rich natural captions matching `Ming-Image-0.2-Design` prompt style."""
    if kind == "scene_text":
        return (
            f'A crisp real-world photograph of an Arabic street sign or storefront '
            f'displaying clear Arabic text reading "{arabic_text}", natural lighting, sharp focus.'
        )
    if kind == "printed_book":
        return (
            f'A sharp photograph of a printed Arabic book page reading "{arabic_text}", '
            f'crisp printed Arabic typography, natural paper texture.'
        )
    return f'A sharp photorealistic image containing clear Arabic text reading "{arabic_text}".'


def _coerce_pil_image(val: Any) -> Optional[Image.Image]:
    if isinstance(val, Image.Image):
        return val
    if isinstance(val, (bytes, bytearray)):
        return Image.open(io.BytesIO(val))
    if isinstance(val, dict) and isinstance(val.get("bytes"), (bytes, bytearray)):
        return Image.open(io.BytesIO(val["bytes"]))
    if isinstance(val, (str, Path)):
        p = Path(val)
        if p.is_file():
            return Image.open(p)
    return None


def ingest_real_records(
    records: Iterable[Dict[str, Any]],
    *,
    source_name: str,
    license_id: str,
    kind: str,
    out_dir: Path,
    resolution: int = 512,
    max_samples: int = 500,
    min_dim: int = 48,
    min_chars: int = 3,
    max_chars: int = 64,
    start_index: int = 0,
    base_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Validate license, filter clean Arabic text, aspect-preserve frame, and emit PNG + metadata rows."""
    verified_lic = validate_dataset_license(license_id, dataset_name=source_name)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    emitted: List[Dict[str, Any]] = []
    idx = start_index
    for row in records:
        if len(emitted) >= max_samples:
            break
        raw_txt = None
        for tk in ("full_text", "expected_arabic_text", "reviewedContent", "text", "ocrOutput"):
            if row.get(tk):
                raw_txt = row[tk]
                break
        clean_ar = filter_clean_arabic_text(
            raw_txt,
            min_chars=min_chars,
            max_chars=max_chars,
            allow_line_slice=(kind == "printed_book"),
        )
        if clean_ar is None:
            continue

        img_obj = None
        for ik in ("image_bytes", "image", "image_path"):
            if ik in row and row[ik] is not None:
                cand = row[ik]
                if isinstance(cand, str) and base_dir is not None and not Path(cand).is_absolute():
                    cand = base_dir / cand
                img_obj = _coerce_pil_image(cand)
                if img_obj is not None:
                    break
        if img_obj is None:
            continue
        if min(img_obj.size) < min_dim:
            continue

        framed, fmeta = frame_aspect_preserved(img_obj, target_size=resolution)
        rel_img = f"images/{source_name}_{idx:05d}.png"
        out_file = out_dir / rel_img
        framed.save(out_file, format="PNG", compress_level=6, optimize=False)

        emitted.append({
            "id": f"{source_name}_{idx:05d}",
            "image_path": rel_img,
            "source": source_name,
            "license": verified_lic,
            "is_anchor": False,
            "scene_type": kind,
            "prompt_en_ar": make_ming02_caption(kind, clean_ar),
            "expected_arabic_text": clean_ar,
            "expected_english_text": "",
            "contains_eastern_digits": any(gen_ds.is_eastern_digit(c) for c in clean_ar),
            "contains_western_digits": any(gen_ds.is_western_digit(c) for c in clean_ar),
            "contains_tashkeel": any(gen_ds.is_arabic_diacritic(c) for c in clean_ar),
            "panel_bbox_norm": fmeta["panel_bbox_norm"],
            "aspect_error": fmeta["aspect_error"],
            "width": int(resolution),
            "height": int(resolution),
            "sha256": hashlib.sha256(out_file.read_bytes()).hexdigest(),
        })
        idx += 1

    return emitted


def _load_local_jsonl_dir(local_path: Path) -> Tuple[List[Dict[str, Any]], Path]:
    local_path = Path(local_path)
    meta = local_path / "metadata.jsonl" if local_path.is_dir() else local_path
    if not meta.is_file():
        raise FileNotFoundError(f"Expected metadata.jsonl at {meta}")
    rows = [json.loads(ln) for ln in meta.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows, meta.parent


def _stream_hf_source(source_key: str, *, max_scan: int = 5000) -> Iterable[Dict[str, Any]]:
    spec = COMMERCIAL_ARABIC_SOURCES[source_key]
    hf_id = spec["hf_id"]
    assert hf_id is not None
    # Verify both registry license AND live HF API license fail-closed before pulling a single byte!
    validate_dataset_license(spec["license"], dataset_name=hf_id)
    verify_hf_dataset_license_live(hf_id)
    from datasets import load_dataset  # lazy import so offline mode works without HF datasets pkg

    ds_stream = load_dataset(hf_id, split=spec["default_split"], streaming=True)
    for idx, item in enumerate(ds_stream):
        if idx >= max_scan:
            break
        yield dict(item)


def build_unified_arabic_dataset(
    *,
    out_dir: Path,
    resolution: int = 512,
    seed: int = 20261220,
    num_composited: int = 32,
    evarest_max: int = 500,
    books_max: int = 300,
    books_source: str = "loay_scans",
    evarest_local: Optional[Path] = None,
    books_local: Optional[Path] = None,
    bg_dir: Optional[Path] = None,
    anchor_dir: Optional[Path] = None,
    anchor_ratio: float = 0.25,
    pull_hf: bool = False,
    font_override: Optional[Path] = None,
    latin_font_override: Optional[Path] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Build a unified, commercial-safe real+composited Arabic LoRA training manifest + anchors."""
    if books_source not in ("seemorg_books", "loay_scans"):
        raise ValueError(f"books_source must be 'seemorg_books' or 'loay_scans', got {books_source!r}")
    if not (0.0 <= float(anchor_ratio) <= 0.5):
        raise ValueError(f"anchor_ratio must be in [0.0, 0.5], got {anchor_ratio}")

    # Validate every enabled source license up front (fail-closed!)
    verified_sources = {
        "evarest": validate_dataset_license(
            COMMERCIAL_ARABIC_SOURCES["evarest"]["license"],
            dataset_name=COMMERCIAL_ARABIC_SOURCES["evarest"]["hf_id"],
        ),
        books_source: validate_dataset_license(
            COMMERCIAL_ARABIC_SOURCES[books_source]["license"],
            dataset_name=COMMERCIAL_ARABIC_SOURCES[books_source]["hf_id"],
        ),
        "composited_signage": validate_dataset_license(
            COMMERCIAL_ARABIC_SOURCES["composited_signage"]["license"],
            dataset_name="composited_signage",
        ),
    }

    out_dir = Path(out_dir)
    if dry_run:
        return {
            "schema": "harmony_arabic_real_dataset_v1",
            "mode": "dry_run",
            "out_dir": str(out_dir),
            "resolution": int(resolution),
            "allowed_commercial_licenses": sorted(COMMERCIAL_SAFE_LICENSES),
            "blocked_datasets": sorted(EXPLICITLY_BLOCKED_DATASETS),
            "verified_sources": verified_sources,
            "plan": {
                "num_composited": int(num_composited),
                "evarest_max": int(evarest_max),
                "books_source": books_source,
                "books_max": int(books_max),
                "bg_dir": str(bg_dir) if bg_dir else None,
                "anchor_dir": str(anchor_dir) if anchor_dir else None,
                "anchor_ratio": float(anchor_ratio),
                "pull_hf": bool(pull_hf),
            },
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    arabic_rows: List[Dict[str, Any]] = []

    # 1. Composited multi-font signage (HarfBuzz + dedicated Latin font + optional --bg-dir)
    if num_composited > 0:
        comp_dir = out_dir / "composited"
        gen_ds.generate_dataset(
            out_dir=comp_dir,
            num_samples=num_composited,
            resolution=resolution,
            seed=seed,
            font_override=font_override,
            latin_font_override=latin_font_override,
            bg_dir=bg_dir,
            dry_run=False,
        )
        for ln in (comp_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            r["image_path"] = f"composited/{r['image_path']}"
            r["source"] = "composited_signage"
            r["license"] = "apache-2.0"
            r["is_anchor"] = False
            arabic_rows.append(r)

    # 2. Real Arabic street signs & storefronts (EvArEST BSD-3-Clause)
    if evarest_local is not None:
        loc_rows, loc_base = _load_local_jsonl_dir(evarest_local)
        arabic_rows.extend(
            ingest_real_records(
                loc_rows,
                source_name="evarest",
                license_id=COMMERCIAL_ARABIC_SOURCES["evarest"]["license"],
                kind="scene_text",
                out_dir=out_dir,
                resolution=resolution,
                max_samples=evarest_max,
                base_dir=loc_base,
            )
        )
    elif pull_hf and evarest_max > 0:
        arabic_rows.extend(
            ingest_real_records(
                _stream_hf_source("evarest", max_scan=max(evarest_max * 5, 2000)),
                source_name="evarest",
                license_id=COMMERCIAL_ARABIC_SOURCES["evarest"]["license"],
                kind="scene_text",
                out_dir=out_dir,
                resolution=resolution,
                max_samples=evarest_max,
            )
        )

    # 3. Printed Arabic book typography (MIT seemorg/books-ocr or CC-BY-4.0 loay scans)
    if books_local is not None:
        loc_rows, loc_base = _load_local_jsonl_dir(books_local)
        arabic_rows.extend(
            ingest_real_records(
                loc_rows,
                source_name=books_source,
                license_id=COMMERCIAL_ARABIC_SOURCES[books_source]["license"],
                kind="printed_book",
                out_dir=out_dir,
                resolution=resolution,
                max_samples=books_max,
                base_dir=loc_base,
            )
        )
    elif pull_hf and books_max > 0:
        arabic_rows.extend(
            ingest_real_records(
                _stream_hf_source(books_source, max_scan=max(books_max * 5, 2000)),
                source_name=books_source,
                license_id=COMMERCIAL_ARABIC_SOURCES[books_source]["license"],
                kind="printed_book",
                out_dir=out_dir,
                resolution=resolution,
                max_samples=books_max,
            )
        )

    # 4. Self-distilled photorealistic anchor preservation set (20-30% non-Arabic mix!)
    anchor_rows_framed: List[Dict[str, Any]] = []
    if anchor_dir is not None and anchor_dir.is_dir():
        raw_anchors = tr_lora.load_anchor_dir(anchor_dir)
        img_dir = out_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        for idx, anc in enumerate(raw_anchors):
            img_p = Path(anc["image_path"])
            if not img_p.is_absolute():
                img_p = anchor_dir / img_p
            if not img_p.is_file():
                continue
            with Image.open(img_p) as im:
                framed, _ = frame_aspect_preserved(im, target_size=resolution)
            rel_img = f"images/anchor_{idx:05d}.png"
            out_file = out_dir / rel_img
            framed.save(out_file, format="PNG", compress_level=6, optimize=False)
            anchor_rows_framed.append({
                "id": f"anchor_{idx:05d}",
                "image_path": rel_img,
                "source": "anchor_preservation",
                "license": "mit",
                "is_anchor": True,
                "scene_type": "anchor_photorealism",
                "prompt_en_ar": str(anc.get("prompt_en_ar", "A crisp photorealistic photograph.")),
                "expected_arabic_text": "",
                "expected_english_text": "",
                "contains_eastern_digits": False,
                "contains_western_digits": False,
                "width": int(resolution),
                "height": int(resolution),
                "sha256": hashlib.sha256(out_file.read_bytes()).hexdigest(),
            })

    final_rows = (
        tr_lora.build_anchor_mixed_schedule(arabic_rows, anchor_rows_framed, anchor_ratio=anchor_ratio)
        if (arabic_rows and anchor_rows_framed and anchor_ratio > 0.0)
        else arabic_rows
    )

    meta_path = out_dir / "metadata.jsonl"
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts_by_source: Dict[str, int] = {}
    licenses_used: Dict[str, str] = {}
    for r in final_rows:
        src = str(r.get("source", "unknown"))
        counts_by_source[src] = counts_by_source.get(src, 0) + 1
        licenses_used[src] = str(r.get("license", "unknown"))

    n_total = len(final_rows)
    n_anchor = sum(1 for r in final_rows if r.get("is_anchor"))
    summary = {
        "schema": "harmony_arabic_real_dataset_v1",
        "out_dir": str(out_dir),
        "metadata_jsonl": str(meta_path),
        "resolution": int(resolution),
        "total_samples": n_total,
        "arabic_samples": n_total - n_anchor,
        "anchor_samples": n_anchor,
        "effective_anchor_ratio": round(n_anchor / max(n_total, 1), 4),
        "counts_by_source": dict(sorted(counts_by_source.items())),
        "licenses_by_source": dict(sorted(licenses_used.items())),
        "eastern_digit_samples": sum(1 for r in final_rows if r.get("contains_eastern_digits")),
        "tashkeel_samples": sum(1 for r in final_rows if r.get("contains_tashkeel")),
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Commercial-safe multi-source real Arabic typography dataset builder (EvArEST + Waraqa/MIT books + HarfBuzz signage + anchors)."
    )
    ap.add_argument("--out-dir", type=Path, default=Path("arabic_real_dataset"), help="Output unified dataset directory")
    ap.add_argument("--resolution", type=int, default=512, choices=(512, 672, 768, 1024), help="Square target resolution")
    ap.add_argument("--seed", type=int, default=20261220, help="Deterministic RNG seed")
    ap.add_argument("--num-composited", type=int, default=64, help="Number of HarfBuzz composited signage samples")
    ap.add_argument("--evarest-max", type=int, default=500, help="Max real Arabic scene-text samples from EvArEST")
    ap.add_argument("--books-max", type=int, default=300, help="Max printed Arabic book samples")
    ap.add_argument("--books-source", choices=("seemorg_books", "loay_scans"), default="loay_scans", help="Commercial-safe printed book source")
    ap.add_argument("--evarest-local", type=Path, default=None, help="Optional local EvArEST metadata.jsonl / dir")
    ap.add_argument("--books-local", type=Path, default=None, help="Optional local printed books metadata.jsonl / dir")
    ap.add_argument("--bg-dir", type=Path, default=None, help="Optional real photorealistic background scenes dir")
    ap.add_argument("--anchor-dir", type=Path, default=None, help="Optional non-Arabic photorealistic anchor dir (20-30%% mix)")
    ap.add_argument("--anchor-ratio", type=float, default=0.25, help="Anchor preservation mix fraction (default: 0.25)")
    ap.add_argument("--pull-hf", action="store_true", help="Stream EvArEST & printed book sources live from Hugging Face")
    ap.add_argument("--font", type=Path, default=None, help="Optional Arabic font override")
    ap.add_argument("--latin-font", type=Path, default=None, help="Optional Latin bold font override")
    ap.add_argument("--dry-run", action="store_true", help="Audit commercial license allowlist and print plan without writing files")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        summary = build_unified_arabic_dataset(
            out_dir=args.out_dir,
            resolution=args.resolution,
            seed=args.seed,
            num_composited=args.num_composited,
            evarest_max=args.evarest_max,
            books_max=args.books_max,
            books_source=args.books_source,
            evarest_local=args.evarest_local,
            books_local=args.books_local,
            bg_dir=args.bg_dir,
            anchor_dir=args.anchor_dir,
            anchor_ratio=args.anchor_ratio,
            pull_hf=args.pull_hf,
            font_override=args.font,
            latin_font_override=args.latin_font,
            dry_run=args.dry_run,
        )
    except LicensePolicyError as exc:
        print(f"[build_arabic_real_dataset] LICENSE BLOCKED: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
