#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real-weights numerical parity verifier for qwen4-rm11-npu.

Compares golden FP32 reference tensors (produced by `tools/extract_golden.py` in
`models/golden/`) against actual outputs dumped by `q4-npu --verify-golden <dir>`
(either locally under `-DQ4_CPU_REF` or executed on real Redmagic 11 Pro Hexagon v81
silicon and pulled via ADB).

Checks:
  - Layer 0 Gated DeltaNet output & recurrent state (`cosine >= 0.999`, 0 NaN/Inf)
  - Layer 1 Engram PLE n-gram hash IDs (exact match) & output (`cosine >= 0.999`)
  - Layer 3 QSA sparse attention output (`cosine >= 0.999`) & indexer top-k overlap
  - MoE router top-8 expert indices/weights & combined output (`cosine >= 0.999`)
  - Final logits (`cosine >= 0.999`, `top-1` match, `top-5` overlap >= 4/5, KL/JS div)
  - Multi-token greedy sequence parity (exact generated token ID match)
  - Dec 7 2026 `blk.40` MTP logits parity (`cosine >= 0.999`, top-1 / top-5)
  - `DFlash2` draft logits parity (Q8_0 `cosine >= 0.995`, Q4_0 `cosine >= 0.985`)
  - **DeltaNet rollback bit-exactness** after rejected speculative draft tokens
    (`max_abs_diff == 0.0` AND `byte_diffs == 0`!)
  - Adversarial edge cases: all-zero input/state, boundary token IDs (`0`, `248044`,
    `248045`, `248046`, `248068`, `248069`, `248319`), repeated single token,
    empty `<think></think>`, and long-context (`>=2048` QSA indexer / DFlash2 wrap).

Supported tensor file formats inside `<ref_dir>` and `<got_dir>`:
  - `.npy` (NumPy binary with shape & dtype)
  - `.f32` / `.bin` (raw little-endian float32; paired with optional `manifest.json`)
  - `.f16` (raw IEEE float16) / `.bf16` (raw bfloat16)
  - `.i32` / `.u32` / `.i64` / `.u64` (exact integer arrays: token IDs, hash IDs, top-k indices)
  - `.json` (token sequences / metadata like `greedy_tokens.json`)

Usage:
  <HOME_PATH> tests\\test_parity.py --self-test
  <HOME_PATH> tests\\test_parity.py --ref models\\golden --got tests\\results\\phone_golden --json tests\\results\\parity.json --markdown tests\\results\\parity.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_ADB = "adb"
DEFAULT_USB_SERIAL = "<DEVICE_SERIAL>"
DEFAULT_WIFI_SERIAL = "adb-<DEVICE_SERIAL>-<ADB_TLS_ID>._adb-tls-connect._tcp"
DEFAULT_SERIAL = DEFAULT_USB_SERIAL

DTYPE_MAP = {
    "f32": np.float32,
    "fp32": np.float32,
    "float32": np.float32,
    "f16": np.float16,
    "fp16": np.float16,
    "float16": np.float16,
    "f64": np.float64,
    "float64": np.float64,
    "i32": np.int32,
    "int32": np.int32,
    "u32": np.uint32,
    "uint32": np.uint32,
    "i64": np.int64,
    "int64": np.int64,
    "u64": np.uint64,
    "uint64": np.uint64,
    "i8": np.int8,
    "u8": np.uint8,
    "uint8": np.uint8,
}


@dataclass
class StageRule:
    name: str
    pattern: str
    kind: str  # "float", "logits", "exact_bytes", "exact_int", "topk_set"
    min_cosine: float = 0.999
    max_abs_err: Optional[float] = None
    max_rel_l2: Optional[float] = None
    require_top1: bool = True
    min_top5_overlap: int = 4
    min_set_overlap_frac: float = 0.75
    owner_hint: str = "@dsp-kernels"


DEFAULT_STAGE_RULES: List[StageRule] = [
    StageRule("deltanet_rollback", r"rollback|checkpoint_diff|state_after_reject", "exact_bytes",
              min_cosine=1.0, max_abs_err=0.0, owner_hint="@dsp-kernels (deltanet_hmx.c) / @host-runtime (spec_decode.c)"),
    StageRule("engram_hash_ids", r"(?:engram|ple).*hash|ngram_id", "exact_int",
              owner_hint="@host-runtime (engram_ufs.c)"),
    StageRule("greedy_sequence", r"greedy.*tok|seq.*tok|tokens_out", "exact_int",
              owner_hint="@dsp-kernels / @host-runtime (sampler.c)"),
    StageRule("moe_topk_idx", r"moe.*(?:idx|indices|topk_id)|router_idx", "topk_set",
              min_set_overlap_frac=0.875, owner_hint="@dsp-kernels (moe_fused.c)"),
    StageRule("qsa_indexer_idx", r"(?:qsa|indexer).*(?:idx|indices|topk)", "topk_set",
              min_set_overlap_frac=0.95, owner_hint="@dsp-kernels (qsa_attn.c)"),
    StageRule("dflash2_q4_logits", r"dflash2?_q4.*logit", "logits",
              min_cosine=0.985, require_top1=False, min_top5_overlap=3, owner_hint="@dsp-kernels (spec_draft.c)"),
    StageRule("dflash2_logits", r"dflash2?.*logit", "logits",
              min_cosine=0.995, require_top1=True, min_top5_overlap=4, owner_hint="@dsp-kernels (spec_draft.c)"),
    StageRule("mtp_logits", r"(?:mtp|blk40|blk\.40|nextn).*logit", "logits",
              min_cosine=0.999, require_top1=True, min_top5_overlap=4, owner_hint="@dsp-kernels (spec_draft.c)"),
    StageRule("final_logits", r"logit", "logits",
              min_cosine=0.999, require_top1=True, min_top5_overlap=4, owner_hint="@dsp-kernels"),
    StageRule("layer0_deltanet", r"(?:l0|layer_?0|blk\.?0).*delta|deltanet", "float",
              min_cosine=0.999, owner_hint="@dsp-kernels (deltanet_hmx.c)"),
    StageRule("layer1_engram", r"(?:l1|layer_?1|blk\.?1).*(?:engram|ple)|engram|ple", "float",
              min_cosine=0.999, owner_hint="@host-runtime (engram_ufs.c) / @dsp-kernels"),
    StageRule("layer3_qsa", r"(?:l3|layer_?3|blk\.?3).*qsa|qsa|sparse_attn", "float",
              min_cosine=0.999, owner_hint="@dsp-kernels (qsa_attn.c)"),
    StageRule("moe_output", r"moe|ffn_exp|shared_exp", "float",
              min_cosine=0.999, owner_hint="@dsp-kernels (moe_fused.c)"),
    StageRule("edge_zero", r"zero|empty", "float",
              min_cosine=0.999, max_abs_err=1e-4, owner_hint="@dsp-kernels"),
    StageRule("default_float", r".*", "float",
              min_cosine=0.999, owner_hint="@dsp-kernels"),
]


def load_tensor(path: Path, meta: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, bytes]:
    """Load tensor from .npy/.bin/.f32/.f16/.bf16/.i32/.u32/.i64/.u64/.json -> (ndarray, raw_bytes)."""
    suf = path.suffix.lower()
    raw = path.read_bytes()
    if suf == ".npy":
        arr = np.load(path, allow_pickle=False)
        return arr, arr.tobytes()
    if suf == ".json":
        obj = json.loads(raw.decode("utf-8"))
        if isinstance(obj, dict):
            for k in ("tokens", "ids", "token_ids", "data", "values"):
                if k in obj:
                    obj = obj[k]
                    break
        arr = np.asarray(obj)
        return arr, arr.tobytes()

    dtype_str = (meta or {}).get("dtype")
    if dtype_str is None:
        ext = suf.lstrip(".")
        if ext in ("bf16", "bfloat16"):
            dtype_str = "bf16"
        elif ext in DTYPE_MAP:
            dtype_str = ext
        else:
            dtype_str = "f32"

    dtype_str = str(dtype_str).lower()
    if dtype_str in ("bf16", "bfloat16"):
        u16 = np.frombuffer(raw, dtype=np.uint16)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    else:
        dt = DTYPE_MAP.get(dtype_str, np.float32)
        arr = np.frombuffer(raw, dtype=dt)

    shape = (meta or {}).get("shape")
    if shape:
        arr = arr.reshape(tuple(int(d) for d in shape))
    return arr, raw


def _log_softmax_f64(x: np.ndarray) -> np.ndarray:
    m = np.max(x)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted)))


def compare_logits_1d(ref_f64: np.ndarray, got_f64: np.ndarray) -> Dict[str, Any]:
    n = ref_f64.size
    k10 = min(10, n)
    k5 = min(5, n)
    ref_order = np.argsort(-ref_f64)[:k10]
    got_order = np.argsort(-got_f64)[:k10]

    ref_top1 = int(ref_order[0])
    got_top1 = int(got_order[0])
    ref_margin = float(ref_f64[ref_order[0]] - ref_f64[ref_order[1]]) if n >= 2 else float("inf")
    got_margin = float(got_f64[got_order[0]] - got_f64[got_order[1]]) if n >= 2 else float("inf")

    ref_top5 = [int(i) for i in ref_order[:k5]]
    got_top5 = [int(i) for i in got_order[:k5]]
    top5_overlap = len(set(ref_top5) & set(got_top5))
    top10_overlap = len(set(int(i) for i in ref_order) & set(int(i) for i in got_order))

    log_p = _log_softmax_f64(ref_f64)
    log_q = _log_softmax_f64(got_f64)
    p = np.exp(log_p)
    q = np.exp(log_q)
    kl_pq = float(np.sum(np.where(p > 0, p * (log_p - log_q), 0.0)))
    m_prob = 0.5 * (p + q)
    log_m = np.log(np.maximum(m_prob, 1e-300))
    js = float(0.5 * np.sum(np.where(p > 0, p * (log_p - log_m), 0.0))
               + 0.5 * np.sum(np.where(q > 0, q * (log_q - log_m), 0.0)))

    return {
        "ref_top1": ref_top1,
        "got_top1": got_top1,
        "top1_match": (ref_top1 == got_top1),
        "ref_top1_val": float(ref_f64[ref_top1]),
        "got_top1_val": float(got_f64[got_top1]),
        "ref_top1_margin": ref_margin,
        "got_top1_margin": got_margin,
        "ref_top5": ref_top5,
        "got_top5": got_top5,
        "top5_overlap": top5_overlap,
        "top5_k": k5,
        "top5_order_match": (ref_top5 == got_top5),
        "top10_overlap": top10_overlap,
        "kl_div": kl_pq,
        "js_div": js,
    }


def match_rule(name: str, rules: Sequence[StageRule], override_kind: Optional[str] = None) -> StageRule:
    for r in rules:
        if re.search(r.pattern, name, re.IGNORECASE):
            if override_kind and r.kind != override_kind:
                return StageRule(
                    name=r.name, pattern=r.pattern, kind=override_kind,
                    min_cosine=r.min_cosine, max_abs_err=r.max_abs_err,
                    max_rel_l2=r.max_rel_l2, require_top1=r.require_top1,
                    min_top5_overlap=r.min_top5_overlap,
                    min_set_overlap_frac=r.min_set_overlap_frac,
                    owner_hint=r.owner_hint,
                )
            return r
    return rules[-1]


def compare_pair(
    name: str,
    ref_arr: np.ndarray,
    ref_raw: bytes,
    got_arr: np.ndarray,
    got_raw: bytes,
    rule: StageRule,
    custom_thresholds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ct = custom_thresholds or {}
    min_cos = float(ct.get("min_cosine", rule.min_cosine))
    max_abs_lim = ct.get("max_abs_err", rule.max_abs_err)
    max_rel_lim = ct.get("max_rel_l2", rule.max_rel_l2)
    req_top1 = bool(ct.get("require_top1", rule.require_top1))
    min_top5 = int(ct.get("min_top5_overlap", rule.min_top5_overlap))

    res: Dict[str, Any] = {
        "name": name,
        "rule": rule.name,
        "kind": rule.kind,
        "owner_hint": rule.owner_hint,
        "ref_shape": list(ref_arr.shape),
        "got_shape": list(got_arr.shape),
        "ref_dtype": str(ref_arr.dtype),
        "got_dtype": str(got_arr.dtype),
        "numel": int(ref_arr.size),
        "issues": [],
        "warnings": [],
        "status": "PASS",
    }

    if ref_arr.size != got_arr.size:
        res["issues"].append(f"Element count mismatch: ref={ref_arr.size} vs got={got_arr.size}")
        res["status"] = "FAIL"
        return res

    if rule.kind == "exact_bytes":
        rb = np.frombuffer(ref_raw, dtype=np.uint8)
        gb = np.frombuffer(got_raw, dtype=np.uint8)
        if rb.size != gb.size:
            res["issues"].append(f"Byte size mismatch: ref={rb.size} vs got={gb.size}")
        else:
            byte_diffs = int(np.sum(rb != gb))
            res["byte_diffs"] = byte_diffs
            if byte_diffs > 0:
                first_b = int(np.argmax(rb != gb))
                res["first_diff_byte"] = first_b
                res["issues"].append(
                    f"NOT bit-exact: {byte_diffs} differing bytes (first at byte {first_b}: "
                    f"ref=0x{rb[first_b]:02x} vs got=0x{gb[first_b]:02x})"
                )
        if np.issubdtype(ref_arr.dtype, np.floating) and np.issubdtype(got_arr.dtype, np.floating):
            rf = ref_arr.astype(np.float64).ravel()
            gf = got_arr.astype(np.float64).ravel()
            res["max_abs_err"] = float(np.max(np.abs(rf - gf))) if rf.size else 0.0
            res["cosine"] = 1.0 if res.get("byte_diffs", 1) == 0 else _safe_cosine(rf, gf)
        res["status"] = "FAIL" if res["issues"] else "PASS"
        return res

    if rule.kind == "exact_int":
        ri = ref_arr.ravel().astype(np.int64)
        gi = got_arr.ravel().astype(np.int64)
        mism = int(np.sum(ri != gi))
        res["mismatches"] = mism
        if mism > 0:
            idx = int(np.argmax(ri != gi))
            res["first_mismatch_idx"] = idx
            res["issues"].append(
                f"{mism}/{ri.size} integer mismatches (first @ {idx}: ref={int(ri[idx])} vs got={int(gi[idx])})"
            )
        res["status"] = "FAIL" if res["issues"] else "PASS"
        return res

    if rule.kind == "topk_set":
        # Compare row-wise if 2D, else flat set
        r2 = ref_arr.reshape(-1, ref_arr.shape[-1]) if ref_arr.ndim >= 2 else ref_arr.reshape(1, -1)
        g2 = got_arr.reshape(-1, got_arr.shape[-1]) if got_arr.ndim >= 2 else got_arr.reshape(1, -1)
        overlaps = []
        exact_rows = 0
        for row_r, row_g in zip(r2, g2):
            sr = set(int(x) for x in row_r)
            sg = set(int(x) for x in row_g)
            frac = len(sr & sg) / max(1, len(sr))
            overlaps.append(frac)
            if sr == sg:
                exact_rows += 1
        mean_ov = float(np.mean(overlaps)) if overlaps else 1.0
        min_ov = float(np.min(overlaps)) if overlaps else 1.0
        res["mean_overlap"] = mean_ov
        res["min_overlap"] = min_ov
        res["exact_rows"] = exact_rows
        res["total_rows"] = int(r2.shape[0])
        if min_ov < rule.min_set_overlap_frac:
            res["issues"].append(
                f"Top-k set overlap {min_ov:.3f} < {rule.min_set_overlap_frac:.3f} "
                f"(mean={mean_ov:.3f}, exact={exact_rows}/{r2.shape[0]})"
            )
        elif exact_rows < r2.shape[0]:
            res["warnings"].append(f"Non-exact boundary swap: exact={exact_rows}/{r2.shape[0]} (mean_ov={mean_ov:.3f})")
        res["status"] = "FAIL" if res["issues"] else "PASS"
        return res

    # Float or Logits comparison (FP64 accumulation to avoid cancellation errors)
    rf = ref_arr.astype(np.float64).ravel()
    gf = got_arr.astype(np.float64).ravel()

    ref_nan = int(np.sum(np.isnan(rf)))
    ref_inf = int(np.sum(np.isinf(rf)))
    got_nan = int(np.sum(np.isnan(gf)))
    got_inf = int(np.sum(np.isinf(gf)))
    res["ref_nan"] = ref_nan
    res["ref_inf"] = ref_inf
    res["got_nan"] = got_nan
    res["got_inf"] = got_inf
    if got_nan > 0 or got_inf > 0:
        res["issues"].append(f"Output contains {got_nan} NaN and {got_inf} Inf values!")
    if ref_nan > 0 or ref_inf > 0:
        res["issues"].append(f"Reference golden contains {ref_nan} NaN and {ref_inf} Inf values! (Check @model-ops)")

    if rf.size == 0:
        res["cosine"] = 1.0
        res["max_abs_err"] = 0.0
        res["status"] = "PASS"
        return res

    if got_nan == 0 and got_inf == 0 and ref_nan == 0 and ref_inf == 0:
        diff = np.abs(gf - rf)
        worst_i = int(np.argmax(diff))
        max_abs = float(diff[worst_i])
        mean_abs = float(np.mean(diff))
        p99_abs = float(np.percentile(diff, 99))
        rmse = float(np.sqrt(np.mean((gf - rf) ** 2)))
        ref_norm = float(np.linalg.norm(rf))
        got_norm = float(np.linalg.norm(gf))
        rel_l2 = float(np.linalg.norm(gf - rf) / ref_norm) if ref_norm > 0 else (0.0 if got_norm == 0 else float("inf"))
        cos = _safe_cosine(rf, gf)

        res.update({
            "cosine": cos,
            "max_abs_err": max_abs,
            "mean_abs_err": mean_abs,
            "p99_abs_err": p99_abs,
            "rmse": rmse,
            "rel_l2": rel_l2,
            "ref_norm": ref_norm,
            "got_norm": got_norm,
            "worst_idx": worst_i,
            "worst_ref": float(rf[worst_i]),
            "worst_got": float(gf[worst_i]),
        })

        # Special zero-vector handling
        if ref_norm == 0.0 and got_norm == 0.0:
            pass
        elif ref_norm == 0.0:
            lim = float(max_abs_lim) if max_abs_lim is not None else 1e-5
            if max_abs > lim:
                res["issues"].append(f"Zero reference expected, got max_abs_err={max_abs:.3e} > {lim:.3e}")
        else:
            if cos < min_cos:
                res["issues"].append(f"Cosine similarity {cos:.6f} < {min_cos:.6f}")
            if max_abs_lim is not None and max_abs > float(max_abs_lim):
                res["issues"].append(f"max_abs_err {max_abs:.4e} > {float(max_abs_lim):.4e}")
            if max_rel_lim is not None and rel_l2 > float(max_rel_lim):
                res["issues"].append(f"rel_l2 {rel_l2:.4e} > {float(max_rel_lim):.4e}")

        if rule.kind == "logits":
            # Support 1D [vocab] or 2D [seq, vocab] logits
            if ref_arr.ndim >= 2 and ref_arr.shape[-1] > 1:
                r_rows = rf.reshape(-1, ref_arr.shape[-1])
                g_rows = gf.reshape(-1, ref_arr.shape[-1])
                per_pos = [compare_logits_1d(rr, gg) for rr, gg in zip(r_rows, g_rows)]
                res["logits_positions"] = len(per_pos)
                res["logits"] = per_pos[-1]  # summary = last position
                res["all_top1_match"] = all(p["top1_match"] for p in per_pos)
                res["min_top5_overlap"] = min(p["top5_overlap"] for p in per_pos)
                res["max_kl_div"] = max(p["kl_div"] for p in per_pos)
                for pi, lp in enumerate(per_pos):
                    if req_top1 and not lp["top1_match"]:
                        res["issues"].append(
                            f"Logits pos {pi}: top-1 mismatch ref={lp['ref_top1']} vs got={lp['got_top1']} "
                            f"(ref_margin={lp['ref_top1_margin']:.4f})"
                        )
                    if lp["top5_overlap"] < min(min_top5, lp["top5_k"]):
                        res["issues"].append(
                            f"Logits pos {pi}: top-5 overlap {lp['top5_overlap']}/{lp['top5_k']} < {min_top5}"
                        )
            else:
                lp = compare_logits_1d(rf, gf)
                res["logits"] = lp
                if req_top1 and not lp["top1_match"]:
                    res["issues"].append(
                        f"Logits top-1 mismatch: ref={lp['ref_top1']} ({lp['ref_top1_val']:.4f}) vs "
                        f"got={lp['got_top1']} ({lp['got_top1_val']:.4f}), ref_margin={lp['ref_top1_margin']:.4f}"
                    )
                if lp["top5_overlap"] < min(min_top5, lp["top5_k"]):
                    res["issues"].append(
                        f"Logits top-5 overlap {lp['top5_overlap']}/{lp['top5_k']} < {min_top5} "
                        f"(ref={lp['ref_top5']} vs got={lp['got_top5']})"
                    )
                elif lp["top5_overlap"] < lp["top5_k"]:
                    res["warnings"].append(
                        f"Top-5 overlap {lp['top5_overlap']}/{lp['top5_k']} (ref={lp['ref_top5']} vs got={lp['got_top5']})"
                    )

    res["status"] = "FAIL" if res["issues"] else "PASS"
    return res


def _safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def discover_and_compare(
    ref_dir: Path,
    got_dir: Path,
    required_stages: Optional[Sequence[str]] = None,
    allow_missing_got: bool = False,
) -> Tuple[bool, Dict[str, Any], str]:
    manifest: Dict[str, Any] = {}
    man_path = ref_dir / "manifest.json"
    if man_path.exists():
        manifest = json.loads(man_path.read_text(encoding="utf-8"))

    tensor_meta: Dict[str, Dict[str, Any]] = {}
    meta_src = manifest.get("files") or manifest.get("tensors")
    if isinstance(meta_src, dict):
        tensor_meta = meta_src
    elif isinstance(meta_src, list):
        for item in meta_src:
            if "file" in item:
                tensor_meta[item["file"]] = item
            elif "name" in item:
                tensor_meta[item["name"]] = item

    valid_exts = {".npy", ".bin", ".f32", ".f16", ".bf16", ".i32", ".u32", ".i64", ".u64", ".json"}
    skip_names = {"manifest.json", "inputs.json", "prompt.json", "config.json"}
    ref_files = sorted(
        p for p in ref_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in valid_exts and p.name.lower() not in skip_names
    )

    comparisons: List[Dict[str, Any]] = []
    missing_in_got: List[str] = []

    for rp in ref_files:
        rel = rp.relative_to(ref_dir).as_posix()
        stem = rp.stem
        # Locate matching file in got_dir (exact relative path first, then same stem with any tensor ext)
        gp = got_dir / rel
        if not gp.exists():
            cands = [got_dir / rp.with_suffix(ext).relative_to(ref_dir) for ext in valid_exts]
            gp = next((c for c in cands if c.exists()), gp)
        if not gp.exists():
            missing_in_got.append(rel)
            if not allow_missing_got:
                comparisons.append({
                    "name": rel,
                    "rule": "missing",
                    "kind": "missing",
                    "status": "FAIL",
                    "issues": [f"Missing output file in {got_dir}: {rel}"],
                    "warnings": [],
                    "owner_hint": "@host-runtime (--verify-golden)",
                })
            continue

        meta = tensor_meta.get(rel) or tensor_meta.get(rp.name) or tensor_meta.get(stem) or {}
        override_kind = meta.get("compare_kind")
        if rp.suffix.lower() in (".i32", ".u32", ".i64", ".u64") and override_kind is None:
            if not re.search(r"idx|indices|topk", rel, re.IGNORECASE):
                override_kind = "exact_int"
        rule = match_rule(rel, DEFAULT_STAGE_RULES, override_kind=override_kind)

        ref_arr, ref_raw = load_tensor(rp, meta)
        exp_sha = meta.get("sha256")
        if exp_sha and hashlib.sha256(rp.read_bytes()).hexdigest().lower() != str(exp_sha).lower():
            comparisons.append({
                "name": rel,
                "rule": "ref_sha256",
                "kind": "integrity",
                "status": "FAIL",
                "issues": [f"Golden reference file SHA-256 mismatch vs manifest.json (expected {exp_sha[:16]}...)"],
                "warnings": [],
                "owner_hint": "@model-ops (models/golden)",
            })
            continue
        got_arr, got_raw = load_tensor(gp, meta)
        c = compare_pair(rel, ref_arr, ref_raw, got_arr, got_raw, rule, custom_thresholds=meta.get("thresholds"))
        comparisons.append(c)

    # Also handle explicit rollback self-comparison inside got_dir if two files exist
    # (e.g. `deltanet_state_before_spec.bin` vs `deltanet_state_after_rollback.bin`)
    rb_pairs = [
        ("deltanet_state_clean", "deltanet_state_rollback"),
        ("deltanet_state_before", "deltanet_state_after_rollback"),
        ("conv_state_clean", "conv_state_rollback"),
    ]
    for a_stem, b_stem in rb_pairs:
        a_f = next((p for p in got_dir.glob(f"{a_stem}.*") if p.suffix.lower() in valid_exts), None)
        b_f = next((p for p in got_dir.glob(f"{b_stem}.*") if p.suffix.lower() in valid_exts), None)
        if a_f and b_f:
            aa, ar = load_tensor(a_f)
            ba, br = load_tensor(b_f)
            c = compare_pair(
                f"rollback:{a_stem}=={b_stem}", aa, ar, ba, br,
                StageRule("deltanet_rollback", "", "exact_bytes",
                          owner_hint="@dsp-kernels (deltanet_hmx.c)"),
            )
            comparisons.append(c)

    missing_req: List[str] = []
    if required_stages:
        matched_names = [c["name"] for c in comparisons if c["status"] != "MISSING"]
        for req in required_stages:
            if not any(re.search(req, n, re.IGNORECASE) for n in matched_names):
                missing_req.append(req)

    n_pass = sum(1 for c in comparisons if c["status"] == "PASS")
    n_fail = sum(1 for c in comparisons if c["status"] == "FAIL")
    passed = (n_fail == 0 and len(missing_req) == 0 and len(comparisons) > 0)

    md_lines = [
        f"## Real-Weights Numerical Parity Report — `{'PASS' if passed else 'FAIL'}`",
        "",
        f"- **Reference:** `{ref_dir}`",
        f"- **Target:** `{got_dir}`",
        f"- **Checks:** {n_pass} PASS / {n_fail} FAIL (total {len(comparisons)})",
        "",
        "| Tensor / Stage | Kind | Status | Cosine | Max Abs Err | Rel L2 | Extra (Top-1 / Top-5 / Diffs) |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for c in comparisons:
        cos_s = f"{c['cosine']:.6f}" if "cosine" in c else "-"
        mae_s = f"{c['max_abs_err']:.3e}" if "max_abs_err" in c else "-"
        rl2_s = f"{c['rel_l2']:.3e}" if "rel_l2" in c else "-"
        extra = ""
        if "logits" in c:
            lp = c["logits"]
            extra = (f"top1={'OK' if lp['top1_match'] else 'MISS'} "
                     f"({lp['got_top1']}), top5={lp['top5_overlap']}/{lp['top5_k']}, "
                     f"KL={lp['kl_div']:.2e}")
        elif "byte_diffs" in c:
            extra = f"byte_diffs={c['byte_diffs']}"
        elif "mismatches" in c:
            extra = f"mismatches={c['mismatches']}/{c['numel']}"
        elif "mean_overlap" in c:
            extra = f"overlap={c['min_overlap']:.3f} (exact {c['exact_rows']}/{c['total_rows']})"
        elif c["issues"]:
            extra = c["issues"][0][:60]
        md_lines.append(
            f"| `{c['name']}` | {c['kind']} | **{c['status']}** | {cos_s} | {mae_s} | {rl2_s} | {extra} |"
        )
    if missing_req:
        md_lines += ["", "### Missing Required Stages", ""]
        for r in missing_req:
            md_lines.append(f"- `{r}`")

    md = "\n".join(md_lines) + "\n"
    report = {
        "passed": passed,
        "ref_dir": str(ref_dir),
        "got_dir": str(got_dir),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "missing_in_got": missing_in_got,
        "missing_required_stages": missing_req,
        "comparisons": comparisons,
    }
    return passed, report, md


def resolve_adb_serial(adb: str, preferred: str) -> str:
    """Prefer USB serial <DEVICE_SERIAL>; fall back to Wireless ADB / mDNS (#46). Never calls kill-server!"""
    for cand in (DEFAULT_USB_SERIAL, preferred, DEFAULT_WIFI_SERIAL):
        p = subprocess.run([adb, "-s", cand, "get-state"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if p.returncode == 0 and p.stdout.strip() == "device":
            return cand
    env = dict(**__import__("os").environ, ADB_MDNS_OPENSCREEN="1")
    md = subprocess.run([adb, "mdns", "services"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, check=False)
    for ln in md.stdout.splitlines():
        m = re.search(r"_adb-tls-connect\._tcp\s+(\d+\.\d+\.\d+\.\d+:\d+)", ln)
        if m:
            ep = m.group(1)
            subprocess.run([adb, "connect", ep], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            p2 = subprocess.run([adb, "-s", ep, "get-state"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            if p2.returncode == 0 and p2.stdout.strip() == "device":
                return ep
    return preferred


def pull_from_adb(adb: str, serial: str, remote_dir: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    active = resolve_adb_serial(adb, serial)
    cmd = [adb, "-s", active, "pull", f"{remote_dir}/.", str(local_dir)]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if p.returncode != 0:
        # One failover retry in case USB was unplugged mid-pull (#46)
        active2 = resolve_adb_serial(adb, DEFAULT_WIFI_SERIAL)
        if active2 != active:
            p = subprocess.run([adb, "-s", active2, "pull", f"{remote_dir}/.", str(local_dir)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"adb pull failed (rc={p.returncode}): {p.stderr.strip()}")


def verify_rope_1m_precision(
    got_cos_sin: np.ndarray,
    pos: int = 1_000_000,
    rotary_dim: int = 64,
    theta: float = 10_000_000.0,
    max_abs_tol: float = 1e-5,
) -> Tuple[bool, Dict[str, Any]]:
    """Verify 1M-context RoPE cos/sin matches FP64 modular-reduced angles (#41)."""
    half = rotary_dim // 2
    idx = np.arange(half, dtype=np.float64)
    inv_freq = 1.0 / (theta ** (2.0 * idx / float(rotary_dim)))
    two_pi = 2.0 * math.pi
    angles = np.fmod(float(pos) * inv_freq, two_pi)
    ref_cos = np.cos(angles).astype(np.float32)
    ref_sin = np.sin(angles).astype(np.float32)
    ref = np.concatenate([ref_cos, ref_sin])
    got = got_cos_sin.astype(np.float32).ravel()
    max_err = float(np.max(np.abs(got - ref))) if got.size == ref.size else float("inf")
    return (got.size == ref.size and max_err <= max_abs_tol), {
        "pos": pos, "rotary_dim": rotary_dim, "max_abs_err": max_err, "tol": max_abs_tol,
    }


def run_self_test() -> int:
    import tempfile
    rng = np.random.default_rng(123)
    with tempfile.TemporaryDirectory() as td:
        ref = Path(td) / "ref"
        got = Path(td) / "got"
        ref.mkdir(); got.mkdir()

        # 1. Layer 0 DeltaNet (tiny FP16 quantization noise -> cos > 0.9999)
        dn = rng.standard_normal(4096).astype(np.float32)
        np.save(ref / "layer0_deltanet.npy", dn)
        np.save(got / "layer0_deltanet.npy", (dn + rng.normal(0, 1e-3, dn.shape)).astype(np.float32))

        # 2. Layer 1 Engram hash IDs (exact int) + output
        hids = np.array([12, 999999, 160003583, 0, 42], dtype=np.int64)
        np.save(ref / "layer1_engram_hash_ids.npy", hids)
        np.save(got / "layer1_engram_hash_ids.npy", hids.copy())

        # 3. MoE top-8 indices
        moe_idx = np.array([[1, 5, 19, 44, 88, 102, 200, 255]], dtype=np.int32)
        np.save(ref / "layer0_moe_topk_idx.npy", moe_idx)
        np.save(got / "layer0_moe_topk_idx.npy", moe_idx[:, ::-1].copy())  # same set, reversed order

        # 4. Final logits (strong top-1, tiny noise)
        logits = rng.standard_normal(1024).astype(np.float32)
        logits[777] = 12.0
        logits[123] = 9.5
        np.save(ref / "final_logits.npy", logits)
        np.save(got / "final_logits.npy", (logits + rng.normal(0, 0.01, logits.shape)).astype(np.float32))

        # 5. Rollback bit-exact check inside got_dir
        state = rng.standard_normal((16, 128, 128)).astype(np.float32)
        (got / "deltanet_state_clean.f32").write_bytes(state.tobytes())
        (got / "deltanet_state_rollback.f32").write_bytes(state.tobytes())

        # 6. Zero edge case
        z = np.zeros(256, dtype=np.float32)
        np.save(ref / "edge_zero.npy", z)
        np.save(got / "edge_zero.npy", z.copy())

        ok, rep, _ = discover_and_compare(ref, got)
        assert ok and rep["n_pass"] == 6, f"Expected all 6 PASS, got {rep}"

        # Break rollback by 1 single ULP bit -> MUST FAIL!
        bad_state = state.view(np.uint32).copy()
        bad_state[0, 0, 0] ^= 1
        (got / "deltanet_state_rollback.f32").write_bytes(bad_state.tobytes())
        ok_rb, rep_rb, _ = discover_and_compare(ref, got)
        assert not ok_rb and rep_rb["n_fail"] == 1, f"1-bit rollback diff MUST fail: {rep_rb}"

        # Restore rollback, inject NaN in DeltaNet -> MUST FAIL!
        (got / "deltanet_state_rollback.f32").write_bytes(state.tobytes())
        bad_dn = dn.copy(); bad_dn[10] = np.nan
        np.save(got / "layer0_deltanet.npy", bad_dn)
        ok_nan, rep_nan, _ = discover_and_compare(ref, got)
        assert not ok_nan, "NaN injection MUST fail!"

        # Restore DeltaNet, flip top-1 logit -> MUST FAIL!
        np.save(got / "layer0_deltanet.npy", dn)
        bad_l = logits.copy(); bad_l[123] = 15.0
        np.save(got / "final_logits.npy", bad_l)
        ok_l, _, _ = discover_and_compare(ref, got)
        assert not ok_l, "Top-1 logit flip MUST fail!"

    print("[PASS] test_parity.py self-test: all 4 assertions passed (clean, 1-ULP rollback, NaN, top-1 flip).")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Compare q4-npu golden dump against FP32 reference fixtures.")
    ap.add_argument("--ref", type=Path, help="Reference golden directory (models/golden)")
    ap.add_argument("--got", type=Path, help="Actual output dump directory")
    ap.add_argument("--adb-pull-remote", help="If set, pull remote phone dump dir into --got before comparing")
    ap.add_argument("--adb", default=DEFAULT_ADB, help="Path to adb.exe (never calls kill-server)")
    ap.add_argument("--serial", default=DEFAULT_SERIAL, help="ADB device serial")
    ap.add_argument("--require-stage", action="append", default=[], help="Regex of required tensor stage")
    ap.add_argument("--allow-missing", action="store_true", help="Skip reference files absent from --got (incremental bring-up)")
    ap.add_argument("--json", type=Path, dest="json_out", help="Write full JSON report")
    ap.add_argument("--markdown", type=Path, dest="md_out", help="Write Markdown table")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.ref or not args.got:
        ap.error("Provide --ref <dir> and --got <dir> (or --self-test).")

    if args.adb_pull_remote:
        print(f"Pulling {args.adb_pull_remote} from {args.serial} -> {args.got}...")
        pull_from_adb(args.adb, args.serial, args.adb_pull_remote, args.got)

    passed, report, md = discover_and_compare(
        args.ref,
        args.got,
        required_stages=args.require_stage or None,
        allow_missing_got=args.allow_missing,
    )
    print(md)
    if not passed:
        print("=== PARITY FAILURES (with owner hints) ===")
        for c in report["comparisons"]:
            if c["status"] == "FAIL":
                print(f"  [FAIL] {c['name']} -> {c.get('owner_hint', '')}")
                for iss in c["issues"]:
                    print(f"         {iss}")
        for r in report["missing_required_stages"]:
            print(f"  [FAIL] Missing required stage matching /{r}/")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
