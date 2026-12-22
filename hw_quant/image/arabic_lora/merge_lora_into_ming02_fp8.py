#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""merge_lora_into_ming02_fp8.py — Offline `+0 B` Arabic LoRA Merger into `Ming-Image-0.2-Design`
+ `FP8_E4M3` `.q4img` Packer Hook + Automated `Waraqa` OCR CER Verification Hook.

Features:
  1. Streams `Ming-Image-0.2-Design` safetensors shards one tensor at a time and computes exact
     FP32 offline fold: `W_merged = W_base + lora_scale * (alpha / r) * (B @ A)` before
     re-saving in BF16 (or FP32) or streaming directly into `pack_image_q4img.py --arch ming_image_02
     --profile fp8_e4m3` (`+0 B` runtime RAM, `+0.0 ms` inference latency!).
  2. Fail-closed merge audit: refuses if 0 LoRA weights match, verifies finite outputs, and records
     exact `max_delta_l2`, `max_rel_delta`, and FIPS 180-4 SHA-256 digests.
  3. Automated `Waraqa` OCR CER Verification Hook (`normalize_arabic_for_cer`, `compute_cer`,
     `verify_arabic_signage_cer`): evaluates generated Arabic signage images via Waraqa OCR
     (`--waraqa-bin` + `--waraqa-model` `.q4ocr`, Python callable, or pre-recorded predictions JSONL)
     and gates acceptance on exact Arabic Character Error Rate (`CER <= max_cer`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Import existing Harmony image packer read-only for seamless FP8_E4M3 .q4img integration
_IMAGE_DIR = Path(__file__).resolve().parent.parent
if str(_IMAGE_DIR) not in sys.path:
    sys.path.insert(0, str(_IMAGE_DIR))


# =============================================================================
# 1. LoRA Key Parser & Exact Offline FP32 Weight Folder (`+0 B` Runtime Cost)
# =============================================================================

_PREFIXES_TO_STRIP = (
    "base_model.model.",
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
)

_LORA_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"^(.+)\.lora_A(?:\.default)?\.weight$", "down"),
    (r"^(.+)\.lora_B(?:\.default)?\.weight$", "up"),
    (r"^(.+)\.lora_down\.weight$", "down"),
    (r"^(.+)\.lora_up\.weight$", "up"),
    (r"^(.+)\.lora\.down\.weight$", "down"),
    (r"^(.+)\.lora\.up\.weight$", "up"),
    (r"^(.+)\.alpha$", "alpha"),
)


def _normalize_stem(key: str) -> str:
    k = key
    for pfx in _PREFIXES_TO_STRIP:
        if k.startswith(pfx):
            k = k[len(pfx):]
    return k


def load_lora_index(lora_path: Path) -> Dict[str, Dict[str, str]]:
    """Index all `(down, up, optional alpha)` LoRA entries in a safetensors adapter file."""
    lora_path = Path(lora_path)
    if not lora_path.is_file():
        raise FileNotFoundError(f"LoRA safetensors file not found: {lora_path}")
    entries: Dict[str, Dict[str, str]] = {}
    with safe_open(str(lora_path), framework="pt", device="cpu") as f:
        for raw_k in f.keys():
            nk = _normalize_stem(raw_k)
            for pat, kind in _LORA_PATTERNS:
                m = re.match(pat, nk)
                if m:
                    entries.setdefault(m.group(1), {})[kind] = raw_k
                    break
    return {stem: d for stem, d in entries.items() if "down" in d and "up" in d}


def compute_exact_lora_merge_fp32(
    w_base: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    *,
    alpha: Optional[float] = None,
    lora_scale: float = 1.0,
) -> Tuple[torch.Tensor, float, float]:
    """Compute exact FP32 fold `W_merged = W_base + lora_scale * (alpha/r) * (B @ A)`.

    Returns `(w_merged_fp32, delta_l2, rel_delta)`.
    """
    a_f = lora_a.detach().to(device="cpu", dtype=torch.float32)  # [r, K]
    b_f = lora_b.detach().to(device="cpu", dtype=torch.float32)  # [N, r]
    if a_f.ndim != 2 or b_f.ndim != 2 or a_f.shape[0] != b_f.shape[1]:
        raise ValueError(f"Incompatible LoRA shapes: A={tuple(a_f.shape)} B={tuple(b_f.shape)}")
    rank = int(a_f.shape[0])
    eff_alpha = float(rank) if alpha is None else float(alpha)
    scale = float(lora_scale) * (eff_alpha / max(float(rank), 1.0))
    delta = scale * (b_f @ a_f)
    base_f = w_base.detach().to(device="cpu", dtype=torch.float32)
    if tuple(delta.shape) != tuple(base_f.shape):
        raise ValueError(f"LoRA delta shape {tuple(delta.shape)} != base weight shape {tuple(base_f.shape)}")
    merged = base_f + delta
    if not bool(torch.isfinite(merged).all().item()):
        raise ValueError("Merged weight contains NaN/Inf")
    delta_l2 = float(torch.linalg.norm(delta).item())
    base_l2 = float(torch.linalg.norm(base_f).item())
    rel_delta = delta_l2 / max(base_l2, 1e-12)
    return merged, delta_l2, rel_delta


def _discover_source_shards(src_path: Path) -> Tuple[List[Path], Optional[Path]]:
    src_path = Path(src_path)
    if src_path.is_file():
        if src_path.name.endswith(".safetensors.index.json"):
            data = json.loads(src_path.read_text(encoding="utf-8"))
            names = sorted(set(data.get("weight_map", {}).values()))
            return [src_path.parent / n for n in names], src_path
        return [src_path], None
    if src_path.is_dir():
        idxs = sorted(src_path.glob("*.safetensors.index.json"))
        if idxs:
            data = json.loads(idxs[0].read_text(encoding="utf-8"))
            names = sorted(set(data.get("weight_map", {}).values()))
            return [src_path / n for n in names], idxs[0]
        sts = sorted(src_path.glob("*.safetensors"))
        if sts:
            return sts, None
    raise FileNotFoundError(f"No .safetensors found at {src_path}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_lora_into_checkpoint(
    *,
    base_src: Path,
    lora_path: Path,
    out_dir: Path,
    lora_scale: float = 1.0,
    out_dtype: str = "bf16",
) -> Dict[str, Any]:
    """Stream-merge a Rank-r LoRA offline into a `Ming-Image-0.2-Design` safetensors checkpoint."""
    if out_dtype not in ("bf16", "fp32", "fp16"):
        raise ValueError(f"Unsupported out_dtype={out_dtype!r}")
    torch_dt = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[out_dtype]

    shards, index_path = _discover_source_shards(base_src)
    lora_entries = load_lora_index(lora_path)
    if not lora_entries:
        raise ValueError(f"No complete (down, up) LoRA entries found in {lora_path}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy config.json & index.json if present so merged dir is directly packable by pack_image_q4img.py
    src_dir = base_src if base_src.is_dir() else base_src.parent
    cfg_src = src_dir / "config.json"
    if cfg_src.is_file():
        shutil.copy2(cfg_src, out_dir / "config.json")
    if index_path is not None and index_path.is_file():
        shutil.copy2(index_path, out_dir / index_path.name)

    matched_stems: set = set()
    merged_layers: List[Dict[str, Any]] = []
    max_delta_l2 = 0.0
    max_rel_delta = 0.0
    out_shard_hashes: Dict[str, str] = {}

    with safe_open(str(lora_path), framework="pt", device="cpu") as lf:
        for sp in shards:
            merged_tensors: Dict[str, torch.Tensor] = {}
            with safe_open(str(sp), framework="pt", device="cpu") as bf:
                for k in bf.keys():
                    w = bf.get_tensor(k)
                    stem = _normalize_stem(k[:-7]) if k.endswith(".weight") else None
                    if stem is not None and stem in lora_entries:
                        rec = lora_entries[stem]
                        a_t = lf.get_tensor(rec["down"])
                        b_t = lf.get_tensor(rec["up"])
                        alpha_val = float(lf.get_tensor(rec["alpha"]).float().item()) if "alpha" in rec else None
                        m_f32, dl2, rdel = compute_exact_lora_merge_fp32(
                            w, a_t, b_t, alpha=alpha_val, lora_scale=lora_scale
                        )
                        merged_tensors[k] = m_f32.to(dtype=torch_dt).contiguous()
                        matched_stems.add(stem)
                        max_delta_l2 = max(max_delta_l2, dl2)
                        max_rel_delta = max(max_rel_delta, rdel)
                        merged_layers.append({
                            "key": k,
                            "stem": stem,
                            "shape": list(w.shape),
                            "delta_l2": round(dl2, 6),
                            "rel_delta": round(rdel, 6),
                        })
                    else:
                        merged_tensors[k] = w.detach().cpu().contiguous()

            out_sp = out_dir / sp.name
            save_file(merged_tensors, str(out_sp))
            out_shard_hashes[sp.name] = _sha256_file(out_sp)

    if not matched_stems:
        raise ValueError(
            f"Offline LoRA merge fail-closed: 0 / {len(lora_entries)} LoRA stems matched {base_src}"
        )

    unmatched = sorted(set(lora_entries.keys()) - matched_stems)
    report: Dict[str, Any] = {
        "schema": "harmony_ming02_lora_merge_report_v1",
        "base_src": str(base_src),
        "lora_path": str(lora_path),
        "out_dir": str(out_dir),
        "out_dtype": out_dtype,
        "lora_scale": float(lora_scale),
        "lora_sha256": _sha256_file(lora_path),
        "merged_layer_count": len(merged_layers),
        "unmatched_lora_count": len(unmatched),
        "unmatched_lora_stems": unmatched,
        "max_delta_l2": round(max_delta_l2, 6),
        "max_rel_delta": round(max_rel_delta, 6),
        "runtime_ram_overhead_bytes": 0,
        "runtime_latency_overhead_ms": 0.0,
        "out_shards_sha256": out_shard_hashes,
        "merged_layers": merged_layers,
    }
    (out_dir / "merge_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def pack_merged_ming02_fp8(
    *,
    src_path: Path,
    out_q4img: Path,
    lora_path: Optional[Path] = None,
    lora_scale: float = 1.0,
    fp8_scale_group: int = 0,
    device_str: str = "cpu",
    post_verify: bool = True,
) -> Dict[str, Any]:
    """Pack merged (or on-the-fly merged) `Ming-Image-0.2-Design` into `FP8_E4M3` `.q4img`."""
    import pack_image_q4img as pk

    summary = pk.pack_q4img(
        arch_name="ming_image_02",
        profile_name="fp8_e4m3",
        src_path=src_path,
        out_path=out_q4img,
        merge_lora_path=lora_path,
        lora_scale=lora_scale,
        fp8_scale_group=fp8_scale_group,
        device_str=device_str,
        verbose=False,
    )
    vres = None
    if post_verify:
        vres = pk.verify_q4img(
            out_q4img,
            ref_src_path=src_path,
            ref_lora_path=lora_path,
            ref_lora_scale=lora_scale,
            check_dequant=True,
            verbose=False,
        )
    return {
        "q4img_path": str(out_q4img),
        "pack_summary": {
            "arch": summary["arch"],
            "profile": summary["profile"],
            "license": summary["license"],
            "commercial_ok": summary["commercial_ok"],
            "total_file_bytes": summary["total_file_bytes"],
            "lora_merged_layers": summary["lora_merged_layers"],
            "payload_sha256": summary["payload_sha256"],
            "quant_weight_cos_min": summary["quant_weight_cos_min"],
        },
        "verify": vres,
    }


# =============================================================================
# 2. Automated `Waraqa` OCR CER Verification Hook (Arabic Signage Quality Gate)
# =============================================================================

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_arabic_for_cer(text: str, *, strip_diacritics: bool = True, strict_alef: bool = True) -> str:
    """Normalize Unicode Arabic presentation forms (`NFKC`) & whitespace for exact CER comparison.

    Preserves Eastern (`٠-٩`) vs Western (`0-9`) digits distinctly so digit regressions are caught!
    """
    s = unicodedata.normalize("NFKC", text)
    if strip_diacritics:
        s = _ARABIC_DIACRITICS_RE.sub("", s)
    if not strict_alef:
        s = s.replace("\u0622", "\u0627").replace("\u0623", "\u0627").replace("\u0625", "\u0627")
        s = s.replace("\u0649", "\u064A").replace("\u0629", "\u0647")
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def levenshtein_distance(a: str, b: str) -> int:
    """Exact Wagner-Fischer character edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def compute_cer(expected: str, predicted: str, *, strip_diacritics: bool = True, strict_alef: bool = True) -> Dict[str, Any]:
    """Compute exact Character Error Rate (`edits / max(len(ref), 1)`) on normalized Arabic text."""
    ref = normalize_arabic_for_cer(expected, strip_diacritics=strip_diacritics, strict_alef=strict_alef)
    hyp = normalize_arabic_for_cer(predicted, strip_diacritics=strip_diacritics, strict_alef=strict_alef)
    edits = levenshtein_distance(ref, hyp)
    denom = max(len(ref), 1)
    cer = float(edits) / float(denom)
    return {
        "expected_norm": ref,
        "predicted_norm": hyp,
        "edits": edits,
        "ref_len": len(ref),
        "cer": round(cer, 6),
        "exact_match": ref == hyp,
    }


def make_waraqa_cli_ocr_fn(waraqa_bin: Path, waraqa_model: Path) -> Callable[[Path], str]:
    """Create an OCR callable invoking a compiled Harmony `Waraqa` CLI binary against a `.q4ocr` pack."""
    waraqa_bin = Path(waraqa_bin)
    waraqa_model = Path(waraqa_model)
    if not waraqa_bin.is_file():
        raise FileNotFoundError(f"Waraqa OCR binary not found: {waraqa_bin}")
    if not waraqa_model.is_file():
        raise FileNotFoundError(f"Waraqa .q4ocr model not found: {waraqa_model}")

    def _run(image_path: Path) -> str:
        proc = subprocess.run(
            [str(waraqa_bin), "--model", str(waraqa_model), "--image", str(image_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return proc.stdout.strip()

    return _run


def verify_arabic_signage_cer(
    samples: Sequence[Dict[str, Any]],
    *,
    ocr_fn: Optional[Callable[[Path], str]] = None,
    base_dir: Optional[Path] = None,
    max_cer: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate a batch of generated Arabic signage samples with Waraqa OCR and enforce `CER <= max_cer`."""
    results: List[Dict[str, Any]] = []
    total_edits = 0
    total_ref_chars = 0
    exact_matches = 0

    for item in samples:
        expected = str(item["expected_arabic_text"])
        if "predicted_arabic_text" in item and ocr_fn is None:
            predicted = str(item["predicted_arabic_text"])
        elif ocr_fn is not None:
            img_p = Path(item["image_path"])
            if base_dir is not None and not img_p.is_absolute():
                img_p = base_dir / img_p
            predicted = ocr_fn(img_p)
        else:
            raise ValueError("Sample lacks 'predicted_arabic_text' and no ocr_fn was supplied")

        m = compute_cer(expected, predicted)
        total_edits += m["edits"]
        total_ref_chars += m["ref_len"]
        if m["exact_match"]:
            exact_matches += 1
        passed = m["cer"] <= float(max_cer)
        results.append({
            "id": item.get("id", ""),
            "image_path": str(item.get("image_path", "")),
            "expected": expected,
            "predicted": predicted,
            "cer": m["cer"],
            "exact_match": m["exact_match"],
            "pass": passed,
        })

    corpus_cer = round(float(total_edits) / float(max(total_ref_chars, 1)), 6)
    n = len(results)
    exact_rate = round(float(exact_matches) / float(max(n, 1)), 6)
    overall_pass = (n > 0) and (corpus_cer <= float(max_cer)) and all(r["pass"] for r in results)
    return {
        "schema": "harmony_waraqa_arabic_cer_report_v1",
        "status": "PASS" if overall_pass else "FAIL",
        "sample_count": n,
        "exact_match_count": exact_matches,
        "exact_match_rate": exact_rate,
        "corpus_cer": corpus_cer,
        "max_cer_threshold": float(max_cer),
        "samples": results,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Offline +0 B Arabic LoRA merger into Ming-Image-0.2-Design FP8_E4M3 + Waraqa OCR CER hook."
    )
    ap.add_argument("--base-src", type=Path, default=None, help="Base Ming-Image-0.2-Design transformer dir or file")
    ap.add_argument("--lora", type=Path, default=None, help="Trained Arabic LoRA .safetensors adapter")
    ap.add_argument("--lora-scale", type=float, default=1.0, help="LoRA merge multiplier (default: 1.0)")
    ap.add_argument("--out-merged-dir", type=Path, default=None, help="Output directory for merged safetensors")
    ap.add_argument("--out-dtype", choices=("bf16", "fp32", "fp16"), default="bf16", help="Merged tensor dtype")
    ap.add_argument("--pack-q4img-out", type=Path, default=None, help="Optional output FP8_E4M3 .q4img container path")
    ap.add_argument("--fp8-scale-group", type=int, choices=(0, 64), default=0, help="FP8_E4M3 scale group (0 or 64)")
    ap.add_argument("--device", type=str, default="cpu", help="Quantization compute device (cpu/cuda/auto)")
    ap.add_argument("--verify-ocr-jsonl", type=Path, default=None, help="JSONL of generated images/predictions for Waraqa CER")
    ap.add_argument("--waraqa-bin", type=Path, default=None, help="Optional compiled Waraqa OCR CLI binary")
    ap.add_argument("--waraqa-model", type=Path, default=None, help="Optional Waraqa .q4ocr model pack")
    ap.add_argument("--max-cer", type=float, default=0.0, help="Maximum allowed Arabic CER (default: 0.0)")
    ap.add_argument("--dry-run", action="store_true", help="Print merge/pack/OCR pipeline plan and exit")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        plan = {
            "mode": "dry_run",
            "arch": "ming_image_02",
            "profile": "fp8_e4m3",
            "base_src": str(args.base_src) if args.base_src else None,
            "lora": str(args.lora) if args.lora else None,
            "lora_scale": float(args.lora_scale),
            "out_merged_dir": str(args.out_merged_dir) if args.out_merged_dir else None,
            "pack_q4img_out": str(args.pack_q4img_out) if args.pack_q4img_out else None,
            "runtime_ram_overhead_bytes": 0,
            "runtime_latency_overhead_ms": 0.0,
            "waraqa_cer_gate_max_cer": float(args.max_cer),
        }
        print(json.dumps(plan, indent=2))
        return 0

    output: Dict[str, Any] = {}
    if args.base_src is not None and args.lora is not None:
        if args.out_merged_dir is not None:
            output["merge"] = merge_lora_into_checkpoint(
                base_src=args.base_src,
                lora_path=args.lora,
                out_dir=args.out_merged_dir,
                lora_scale=args.lora_scale,
                out_dtype=args.out_dtype,
            )
            if args.pack_q4img_out is not None:
                output["pack_fp8"] = pack_merged_ming02_fp8(
                    src_path=args.out_merged_dir,
                    out_q4img=args.pack_q4img_out,
                    lora_path=None,
                    fp8_scale_group=args.fp8_scale_group,
                    device_str=args.device,
                    post_verify=True,
                )
        elif args.pack_q4img_out is not None:
            # Zero-intermediate-disk direct streaming merge into FP8_E4M3 .q4img!
            output["pack_fp8"] = pack_merged_ming02_fp8(
                src_path=args.base_src,
                out_q4img=args.pack_q4img_out,
                lora_path=args.lora,
                lora_scale=args.lora_scale,
                fp8_scale_group=args.fp8_scale_group,
                device_str=args.device,
                post_verify=True,
            )

    if args.verify_ocr_jsonl is not None:
        rows = [
            json.loads(line)
            for line in args.verify_ocr_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ocr_fn = (
            make_waraqa_cli_ocr_fn(args.waraqa_bin, args.waraqa_model)
            if (args.waraqa_bin is not None and args.waraqa_model is not None)
            else None
        )
        cer_rep = verify_arabic_signage_cer(
            rows,
            ocr_fn=ocr_fn,
            base_dir=args.verify_ocr_jsonl.parent,
            max_cer=args.max_cer,
        )
        output["waraqa_cer"] = cer_rep
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if cer_rep["status"] == "PASS" else 2

    if not output:
        print("Error: supply (--base-src + --lora) and/or --verify-ocr-jsonl, or use --dry-run.", file=sys.stderr)
        return 2

    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
