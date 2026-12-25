#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
generate_v7_comparison_charts.py — Strictly real-receipt 3-way publication chart
and verified comparison summary pipeline for:

  Original BF16 vs. Harmony V6-B (FITQ 1.0) vs. Harmony V7 (FITQ 2.0)

Zero fabricated, interpolated, or placeholder numbers are ever permitted:
every plotted accuracy, perplexity, KL divergence, Top-1 agreement, and pack
size is read directly from real JSON receipt files on disk, validated against
NaN/Inf/TBD/placeholder sentinels, and stamped with SHA-256 receipt provenance.

Supported real receipt input modes:
  1) Master v3.0.0 receipt (`intelligence_benchmark_v300.json`, providing BF16 +
     V6-B) + V7 `eval_qwen4_lm_eval.py` JSON(s) + optional V7/V6-B KLD JSON(s).
  2) Standalone 3-way `eval_qwen4_lm_eval.py` JSON(s) (`--bf16-lm-eval`,
     `--v6b-lm-eval`, `--v7-lm-eval`) + KLD JSON(s) (`--v6b-kld`, `--v7-kld`).
  3) Unified 3-way receipt JSON (`--receipt-3way`).

Outputs:
  - `v7_01_llm_3way_intelligence_comparison.{png,svg}` (if lm_eval receipts given)
  - `v7_02_kld_and_top1_3way_comparison.{png,svg}`     (if KLD receipts given)
  - Optional `--summary-json` with exact computed deltas, retention %, and
    Phase E pass/fail checks against V6-B.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

V7_TRUNK_BYTE_CAP = 12_168_454_144  # Hard Harmony 16 GB phone RAM residency cap

PLACEHOLDER_TOKENS = frozenset({
    "tbd", "todo", "placeholder", "n/a", "na", "pending", "estimated", "dummy", "fake", "mock",
})

# Exact canonical task ordering & primary metric keys matching eval_qwen4_lm_eval.py / v3.0.0
# Core 9 EN+AR tasks plus optional extended V7 Arabic benchmarks (plotted iff present in real receipts).
BENCHMARK_SPECS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("mmlu", "MMLU 57-Subj (EN)", "en", ("acc,none", "acc")),
    ("winogrande", "WinoGrande (EN)", "en", ("acc,none", "acc")),
    ("arc_challenge", "ARC-Challenge (EN)", "en", ("acc_norm,none", "acc,none", "acc_norm", "acc")),
    ("truthfulqa_mc2", "TruthfulQA MC2 (EN)", "en", ("acc,none", "mc2,none", "acc")),
    ("arabic_mt_arc_challenge", "Arabic ARC-C (AR)", "ar", ("acc_norm,none", "acc,none", "acc_norm", "acc")),
    ("arabic_leaderboard_alghafa_meta_ar_msa", "AlGhafa MSA (AR)", "ar", ("acc_norm,none", "acc,none", "acc_norm", "acc")),
    ("include_base_44_arabic", "INCLUDE-44 Arabic (AR)", "ar", ("acc,none", "acc")),
    ("arabic_leaderboard_alghafa_meta_ar_dialects", "AlGhafa Dialects (AR)", "ar", ("acc_norm,none", "acc,none", "acc_norm", "acc")),
    ("arabic_leaderboard_arabic_mmlu", "Arabic-MMLU 57-Subj (AR)", "ar", ("acc,none", "acc")),
    ("arabic_exams", "Arabic EXAMS (AR)", "ar", ("acc_norm,none", "acc,none", "acc")),
    ("mgsm_direct_ar", "Arabic MGSM Math (AR)", "ar", ("exact_match,strict-match", "exact_match,none", "acc,none", "acc")),
    ("arabic_gsm8k", "Arabic GSM8K Math (AR)", "ar", ("exact_match,strict-match", "exact_match,none", "acc,none", "acc")),
    ("arabic_tashkeel", "Arabic Tashkeel / Classical (AR)", "ar", ("acc,none", "acc")),
    ("arabic_tool_call", "Arabic JSON Tool-Call (AR)", "ar", ("acc,none", "pass_rate", "acc")),
)

CORE_9_TASKS: frozenset[str] = frozenset(spec[0] for spec in BENCHMARK_SPECS[:9])

MATH_CODE_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("en_coding_cs", "EN Coding & CS Mean"),
    ("en_math", "EN Math Mean"),
    ("ar_coding_cs", "AR Coding & CS Mean"),
    ("ar_math", "AR Math Mean"),
)

PALETTE = {
    "bf16": "#64748b",     # Slate gray (Original BF16 reference)
    "v6b": "#2563eb",      # Royal blue (Harmony V6-B FITQ 1.0)
    "v7": "#059669",       # Emerald (Harmony V7 FITQ 2.0)
    "v7_macro": "#047857", # Deep emerald (Macro highlight)
    "v6b_macro": "#1d4ed8",
    "win": "#047857",
    "regress": "#b91c1c",
}
HALO = dict(facecolor="#ffffff", alpha=0.86, edgecolor="none", pad=0.5)


class ReceiptValidationError(ValueError):
    """Raised when a receipt is missing required real data or contains invalid sentinels."""


def configure_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#fafbfd",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#d8dee9",
        "axes.linewidth": 0.9,
        "grid.color": "#e5e9f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.family": "DejaVu Sans",
        "text.color": "#1e293b",
        "axes.labelcolor": "#1e293b",
        "xtick.color": "#334155",
        "ytick.color": "#1e293b",
    })


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_real_float(val: Any, context: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ReceiptValidationError(f"Missing or boolean numeric value at {context}: {val!r}")
    if isinstance(val, str):
        tok = val.strip().lower()
        if tok in PLACEHOLDER_TOKENS or not tok:
            raise ReceiptValidationError(f"Placeholder/non-real string at {context}: {val!r}")
        raise ReceiptValidationError(f"Expected numeric value (not string) at {context}: {val!r}")
    if not isinstance(val, (int, float)):
        raise ReceiptValidationError(f"Non-numeric value at {context}: {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ReceiptValidationError(f"Non-finite value (NaN/Inf) at {context}: {val!r}")
    return fv


def _reject_placeholders_recursive(obj: Any, path: str = "$") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _reject_placeholders_recursive(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _reject_placeholders_recursive(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        norm = obj.strip().lower()
        if norm in PLACEHOLDER_TOKENS:
            raise ReceiptValidationError(f"Forbidden placeholder sentinel {obj!r} found at {path}")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise ReceiptValidationError(f"Non-finite float {obj!r} found at {path}")


def load_verified_json(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if not path.is_file():
        raise ReceiptValidationError(f"Receipt file does not exist: {path}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ReceiptValidationError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ReceiptValidationError(f"Top-level JSON must be an object in {path}")
    _reject_placeholders_recursive(parsed, path.name)
    prov = {"file": path.name, "sha256": digest, "sha256_short": digest[:12], "bytes": len(raw)}
    return parsed, prov


def _extract_lm_eval_pct(task_metrics: dict[str, Any], preferred_keys: tuple[str, ...], ctx: str) -> float:
    for key in preferred_keys:
        if key in task_metrics:
            v = _require_real_float(task_metrics[key], f"{ctx}.{key}")
            return v * 100.0 if v <= 1.0 else v
    raise ReceiptValidationError(
        f"None of expected metric keys {preferred_keys} found at {ctx} (available: {sorted(task_metrics.keys())})"
    )


def merge_lm_eval_receipts(paths: list[Path]) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]], list[dict[str, Any]]]:
    """Merge 1+ `eval_qwen4_lm_eval.py` receipts into canonical task_pct, wikitext, math_code, provenance."""
    merged_results: dict[str, dict[str, Any]] = {}
    provs: list[dict[str, Any]] = []
    for p in paths:
        doc, prov = load_verified_json(p)
        provs.append(prov)
        res = doc.get("results")
        if not isinstance(res, dict):
            raise ReceiptValidationError(f"Missing 'results' object in lm_eval receipt {p.name}")
        for task_name, metrics in res.items():
            if isinstance(metrics, dict):
                merged_results[task_name] = metrics

    task_pct: dict[str, float] = {}
    for task_key, _label, _lang, metric_keys in BENCHMARK_SPECS:
        if task_key in merged_results:
            task_pct[task_key] = _extract_lm_eval_pct(merged_results[task_key], metric_keys, f"results.{task_key}")

    wt: dict[str, float] = {}
    if "wikitext" in merged_results:
        wm = merged_results["wikitext"]
        for k_ppl in ("word_perplexity,none", "perplexity,none", "word_perplexity", "ppl"):
            if k_ppl in wm:
                wt["ppl"] = _require_real_float(wm[k_ppl], f"results.wikitext.{k_ppl}")
                break
        for k_bpb in ("bits_per_byte,none", "bits_per_byte"):
            if k_bpb in wm:
                wt["bpb"] = _require_real_float(wm[k_bpb], f"results.wikitext.{k_bpb}")
                break

    # Optional MMLU math/coding category aggregation if individual subjects exist
    math_code: dict[str, dict[str, float]] = {}
    en_cs_subjs = (
        "mmlu_high_school_computer_science",
        "mmlu_computer_security",
        "mmlu_college_computer_science",
        "mmlu_machine_learning",
    )
    en_math_subjs = (
        "mmlu_high_school_statistics",
        "mmlu_elementary_mathematics",
        "mmlu_abstract_algebra",
        "mmlu_college_mathematics",
        "mmlu_high_school_mathematics",
        "mmlu_econometrics",
    )
    ar_cs_prefix = "arabic_leaderboard_arabic_mmlu_"
    for cat_key, subj_list in (("en_coding_cs", en_cs_subjs), ("en_math", en_math_subjs)):
        vals = [
            _extract_lm_eval_pct(merged_results[s], ("acc,none", "acc"), f"results.{s}")
            for s in subj_list
            if s in merged_results
        ]
        if vals:
            math_code[cat_key] = {"mean_pct": float(np.mean(vals)), "n_subjects": float(len(vals))}
    ar_cs_vals = [
        _extract_lm_eval_pct(merged_results[k], ("acc,none", "acc"), f"results.{k}")
        for k in sorted(merged_results.keys())
        if k.startswith(ar_cs_prefix) and any(tok in k for tok in ("computer", "security", "programming"))
    ]
    if ar_cs_vals:
        math_code["ar_coding_cs"] = {"mean_pct": float(np.mean(ar_cs_vals)), "n_subjects": float(len(ar_cs_vals))}
    ar_math_vals = [
        _extract_lm_eval_pct(merged_results[k], ("acc,none", "acc"), f"results.{k}")
        for k in sorted(merged_results.keys())
        if k.startswith(ar_cs_prefix) and any(tok in k for tok in ("math", "algebra", "statistics"))
    ]
    if ar_math_vals:
        math_code["ar_math"] = {"mean_pct": float(np.mean(ar_math_vals)), "n_subjects": float(len(ar_math_vals))}

    return task_pct, wt, math_code, provs


def parse_v300_master_for_3way(
    master_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Extract BF16 + V6-B intelligence and KLD baselines from intelligence_benchmark_v300.json."""
    doc, prov = load_verified_json(master_path)
    ta = doc.get("track_a_core_llm")
    if not isinstance(ta, dict):
        raise ReceiptValidationError(f"Missing track_a_core_llm in {master_path.name}")
    by_task = {b["task"]: b for b in ta.get("benchmarks", []) if isinstance(b, dict) and "task" in b}

    bf16_tasks: dict[str, float] = {}
    v6b_tasks: dict[str, float] = {}
    for task_key, _label, _lang, _mkeys in BENCHMARK_SPECS:
        if task_key not in by_task:
            if task_key in CORE_9_TASKS:
                raise ReceiptValidationError(f"Missing core task {task_key!r} in {master_path.name}")
            continue
        rec = by_task[task_key]
        bf16_tasks[task_key] = _require_real_float(rec.get("original_pct"), f"{task_key}.original_pct")
        v6b_tasks[task_key] = _require_real_float(rec.get("harmony_pct"), f"{task_key}.harmony_pct")

    wt_bf16: dict[str, float] = {}
    wt_v6b: dict[str, float] = {}
    if "wikitext" in by_task:
        wt = by_task["wikitext"]
        wt_bf16["ppl"] = _require_real_float(wt.get("original_ppl"), "wikitext.original_ppl")
        wt_v6b["ppl"] = _require_real_float(wt.get("harmony_ppl"), "wikitext.harmony_ppl")
        if isinstance(wt.get("original_raw"), dict) and "bits_per_byte,none" in wt["original_raw"]:
            wt_bf16["bpb"] = _require_real_float(wt["original_raw"]["bits_per_byte,none"], "wikitext.original_raw.bpb")
        if isinstance(wt.get("harmony_raw"), dict) and "bits_per_byte,none" in wt["harmony_raw"]:
            wt_v6b["bpb"] = _require_real_float(wt["harmony_raw"]["bits_per_byte,none"], "wikitext.harmony_raw.bpb")

    mc_bf16: dict[str, float] = {}
    mc_v6b: dict[str, float] = {}
    mc_raw = ta.get("math_and_coding_breakdown")
    if isinstance(mc_raw, dict):
        for cat_key, _lbl in MATH_CODE_CATEGORIES:
            if cat_key in mc_raw and isinstance(mc_raw[cat_key], dict):
                mc_bf16[cat_key] = _require_real_float(mc_raw[cat_key].get("original_mean_pct"), f"mc.{cat_key}.orig")
                mc_v6b[cat_key] = _require_real_float(mc_raw[cat_key].get("harmony_mean_pct"), f"mc.{cat_key}.harm")

    kld_v6b: dict[str, dict[str, float]] = {}
    klg = ta.get("bilingual_kl_parity_gate")
    if isinstance(klg, dict):
        for split_name, rec in klg.items():
            if isinstance(rec, dict) and "kl_div" in rec:
                entry: dict[str, float] = {
                    "kl_div": _require_real_float(rec["kl_div"], f"bilingual_kl.{split_name}.kl_div"),
                }
                if "top1_match_pct" in rec:
                    entry["top1_match_pct"] = _require_real_float(
                        rec["top1_match_pct"], f"bilingual_kl.{split_name}.top1_match_pct"
                    )
                if "orig_ppl" in rec:
                    entry["orig_ppl"] = _require_real_float(rec["orig_ppl"], f"bilingual_kl.{split_name}.orig_ppl")
                if "harm_ppl" in rec:
                    entry["harm_ppl"] = _require_real_float(rec["harm_ppl"], f"bilingual_kl.{split_name}.harm_ppl")
                kld_v6b[split_name] = entry

    bf16_bundle = {"tasks": bf16_tasks, "wikitext": wt_bf16, "math_code": mc_bf16}
    v6b_bundle = {"tasks": v6b_tasks, "wikitext": wt_v6b, "math_code": mc_v6b, "kld": kld_v6b}
    return bf16_bundle, v6b_bundle, prov


def parse_kld_receipt(path: Path, *, allow_in_sample_warning: bool = False) -> tuple[dict[str, dict[str, float]], dict[str, Any], dict[str, Any]]:
    """Parse KLD receipt from `verify_q4rm_kl_gate.py`, 420-doc harness, or FITQ 2.0 `eval_report.json`."""
    doc, prov = load_verified_json(path)
    if doc.get("in_sample_warning") is True and not allow_in_sample_warning:
        raise ReceiptValidationError(
            f"Refusing KLD receipt {path.name} with in_sample_warning=true (pass --allow-in-sample-warning to override)"
        )

    meta_out: dict[str, Any] = {}
    for k in (
        "trunk_bytes", "pack_bytes", "a8_block_size", "eval_set", "model_tag", "code_profile",
        "arabic_tashkeel_der_pct", "arabic_think_loop_count",
    ):
        if k in doc and doc[k] is not None:
            meta_out[k] = doc[k]

    splits: dict[str, dict[str, float]] = {}

    def _add_split(name: str, rec: dict[str, Any], ctx: str) -> None:
        kl_key = next((k for k in ("kl_div", "kl", "kld", "mean_kl") if k in rec), None)
        if kl_key is None:
            return
        entry: dict[str, float] = {"kl_div": _require_real_float(rec[kl_key], f"{ctx}.{kl_key}")}
        for tk in ("top1_match_pct", "top1_pct", "top1_agreement_pct", "top1"):
            if tk in rec and rec[tk] is not None:
                v = _require_real_float(rec[tk], f"{ctx}.{tk}")
                entry["top1_match_pct"] = v * 100.0 if (tk == "top1" and v <= 1.0) else v
                break
        for pk in ("orig_ppl", "bf16_ppl", "ref_ppl"):
            if pk in rec and rec[pk] is not None:
                entry["orig_ppl"] = _require_real_float(rec[pk], f"{ctx}.{pk}")
                break
        for pk in ("harm_ppl", "quant_ppl", "v7_ppl", "v6b_ppl", "ppl"):
            if pk in rec and rec[pk] is not None:
                entry["harm_ppl"] = _require_real_float(rec[pk], f"{ctx}.{pk}")
                break
        splits[name] = entry

    # Case 1: nested "domains" or "splits" dict (420-doc / FITQ 2.0 eval_report.json)
    for container_key in ("domains", "splits", "by_domain"):
        if isinstance(doc.get(container_key), dict):
            for sname, srec in doc[container_key].items():
                if isinstance(srec, dict):
                    _add_split(sname, srec, f"{path.name}.{container_key}.{sname}")

    # Case 2: top-level "pooled" / "ALL" / "en_eval" / "ar_msa_gulf" / etc.
    for k, v in doc.items():
        if k in ("domains", "splits", "by_domain", "metadata", "meta"):
            continue
        if isinstance(v, dict) and any(kk in v for kk in ("kl_div", "kl", "kld", "mean_kl")):
            _add_split(k, v, f"{path.name}.{k}")

    # Case 3: flat single-split receipt (top-level kl_div)
    if not splits and any(kk in doc for kk in ("kl_div", "kl", "kld", "mean_kl")):
        _add_split("ALL", doc, path.name)

    if not splits:
        raise ReceiptValidationError(f"No valid KLD split metrics found in {path.name}")
    return splits, meta_out, prov


def save_pair(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_png = out_dir / f"{stem}.png"
    p_svg = out_dir / f"{stem}.svg"
    fig.savefig(p_png, dpi=180, facecolor=fig.get_facecolor())
    fig.savefig(p_svg, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"SAVED: {p_png} & {p_svg}")
    return p_png, p_svg


def compute_intelligence_summary(
    bf16_tasks: dict[str, float],
    v6b_tasks: dict[str, float],
    v7_tasks: dict[str, float],
) -> dict[str, Any]:
    common = [spec for spec in BENCHMARK_SPECS if spec[0] in bf16_tasks and spec[0] in v6b_tasks and spec[0] in v7_tasks]
    if not common:
        raise ReceiptValidationError("No overlapping benchmark tasks across BF16, V6-B, and V7 receipts")

    per_task = []
    en_o, en_6, en_7 = [], [], []
    ar_o, ar_6, ar_7 = [], [], []
    for task_key, label, lang, _mkeys in common:
        o = bf16_tasks[task_key]
        h6 = v6b_tasks[task_key]
        h7 = v7_tasks[task_key]
        row = {
            "task": task_key,
            "label": label,
            "lang": lang,
            "bf16_pct": round(o, 4),
            "v6b_pct": round(h6, 4),
            "v7_pct": round(h7, 4),
            "v6b_vs_bf16_pp": round(h6 - o, 4),
            "v7_vs_bf16_pp": round(h7 - o, 4),
            "v7_vs_v6b_pp": round(h7 - h6, 4),
            "v6b_retention_pct": round((h6 / o) * 100.0, 3) if o > 0.0 else 0.0,
            "v7_retention_pct": round((h7 / o) * 100.0, 3) if o > 0.0 else 0.0,
        }
        per_task.append(row)
        if lang == "en":
            en_o.append(o); en_6.append(h6); en_7.append(h7)
        else:
            ar_o.append(o); ar_6.append(h6); ar_7.append(h7)

    def _agg(o_l: list[float], h6_l: list[float], h7_l: list[float]) -> dict[str, float] | None:
        if not o_l:
            return None
        mo, m6, m7 = float(np.mean(o_l)), float(np.mean(h6_l)), float(np.mean(h7_l))
        return {
            "n_tasks": len(o_l),
            "bf16_mean_pct": round(mo, 4),
            "v6b_mean_pct": round(m6, 4),
            "v7_mean_pct": round(m7, 4),
            "v6b_vs_bf16_pp": round(m6 - mo, 4),
            "v7_vs_bf16_pp": round(m7 - mo, 4),
            "v7_vs_v6b_pp": round(m7 - m6, 4),
            "v6b_retention_pct": round((m6 / mo) * 100.0, 3) if mo > 0.0 else 0.0,
            "v7_retention_pct": round((m7 / mo) * 100.0, 3) if mo > 0.0 else 0.0,
        }

    all_o = en_o + ar_o
    all_6 = en_6 + ar_6
    all_7 = en_7 + ar_7
    ar_agg = _agg(ar_o, ar_6, ar_7)
    all_agg = _agg(all_o, all_6, all_7)
    return {
        "tasks": per_task,
        "aggregates": {
            "english": _agg(en_o, en_6, en_7),
            "arabic": ar_agg,
            "all_matched": all_agg,
        },
        "arabic_macro_pass": (ar_agg["v7_mean_pct"] >= ar_agg["v6b_mean_pct"]) if ar_agg is not None else None,
        "all_macro_pass": (all_agg["v7_mean_pct"] >= all_agg["v6b_mean_pct"]) if all_agg is not None else None,
    }


def make_chart_3way_intelligence(
    intel_summary: dict[str, Any],
    *,
    wikitext: dict[str, dict[str, float]],
    math_code_3way: dict[str, tuple[float, float, float]],
    labels: dict[str, str],
    provenance: list[dict[str, Any]],
    out_dir: Path,
    stem: str = "v7_01_llm_3way_intelligence_comparison",
) -> tuple[Path, Path]:
    rows_a: list[tuple[str, float, float, float, bool]] = []
    for t in intel_summary["tasks"]:
        rows_a.append((t["label"], t["bf16_pct"], t["v6b_pct"], t["v7_pct"], False))
    n_individual = len(rows_a)
    agg = intel_summary["aggregates"]
    if agg["english"] is not None:
        a = agg["english"]
        rows_a.append((f"English {a['n_tasks']}-Task Mean", a["bf16_mean_pct"], a["v6b_mean_pct"], a["v7_mean_pct"], True))
    if agg["arabic"] is not None:
        a = agg["arabic"]
        rows_a.append((f"Arabic {a['n_tasks']}-Task Mean", a["bf16_mean_pct"], a["v6b_mean_pct"], a["v7_mean_pct"], True))
    if agg["all_matched"] is not None:
        a = agg["all_matched"]
        rows_a.append((f"ALL {a['n_tasks']}-Task Macro Mean", a["bf16_mean_pct"], a["v6b_mean_pct"], a["v7_mean_pct"], True))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20.6, 9.2), gridspec_kw={"width_ratios": [1.22, 0.98]})
    fig.suptitle(
        f"3-Way Core LLM Intelligence: {labels['bf16']} vs {labels['v6b']} vs {labels['v7']}",
        fontsize=14.4, fontweight="bold", y=0.976, color="#0f172a",
    )
    prov_str = " · ".join(f"{p['file']} (sha256:{p['sha256_short']})" for p in provenance[:4])
    fig.text(
        0.5, 0.938,
        f"100% real-receipt evaluation · EleutherAI lm-evaluation-harness (0-shot) · Receipts: {prov_str}",
        ha="center", fontsize=8.8, color="#64748b",
    )

    # Panel A: 3-way horizontal grouped bars
    ya = np.arange(len(rows_a))
    bh = 0.25
    bf16_v = [r[1] for r in rows_a]
    v6b_v = [r[2] for r in rows_a]
    v7_v = [r[3] for r in rows_a]

    if n_individual < len(rows_a):
        ax1.axhline(n_individual - 0.5, color="#94a3b8", linestyle="-", linewidth=1.1, zorder=1)
    ax1.barh(ya - bh, bf16_v, height=bh, color=PALETTE["bf16"], label=labels["bf16"], zorder=3)
    ax1.barh(
        ya, v6b_v, height=bh,
        color=[PALETTE["v6b_macro"] if r[4] else PALETTE["v6b"] for r in rows_a],
        label=labels["v6b"], zorder=3,
    )
    ax1.barh(
        ya + bh, v7_v, height=bh,
        color=[PALETTE["v7_macro"] if r[4] else PALETTE["v7"] for r in rows_a],
        label=labels["v7"], zorder=3,
    )

    all_vals = bf16_v + v6b_v + v7_v
    xmin = max(0.0, min(all_vals) - 10.0)
    xmax = min(132.0, max(all_vals) + 27.0)
    for yi, (_, o, h6, h7, is_macro) in enumerate(rows_a):
        d76 = h7 - h6
        ret7 = (h7 / o) * 100.0 if o > 0.0 else 0.0
        ax1.text(o + 0.45, yi - bh, f"{o:.2f}%", va="center", fontsize=7.3, color="#334155")
        ax1.text(h6 + 0.45, yi, f"{h6:.2f}%", va="center", fontsize=7.3, color="#1d4ed8")
        ax1.text(
            h7 + 0.45, yi + bh,
            f"{h7:.2f}% ({d76:+.2f} pp vs V6-B | {ret7:.1f}% ret)",
            va="center", fontsize=7.5,
            fontweight="bold" if is_macro else "semibold",
            color=PALETTE["win"] if d76 >= 0.0 else PALETTE["regress"],
            bbox=HALO, zorder=5,
        )

    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=8.6, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(xmin, xmax)
    ax1.set_xlabel("0-Shot Accuracy (%) — Higher is Better", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Official English & Arabic Benchmarks + Macro Retention", fontsize=11.6, fontweight="bold", pad=10)
    ax1.grid(axis="x", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.19), ncol=1, frameon=True, fontsize=8.3, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel B: Math & Coding/CS 3-way if available, else Accuracy Delta vs Original BF16 (pp)
    if math_code_3way:
        mc_rows = [(lbl, *math_code_3way[k]) for k, lbl in MATH_CODE_CATEGORIES if k in math_code_3way]
        yb = np.arange(len(mc_rows))
        ax2.barh(yb - bh, [r[1] for r in mc_rows], height=bh, color=PALETTE["bf16"], label=labels["bf16"], zorder=3)
        ax2.barh(yb, [r[2] for r in mc_rows], height=bh, color=PALETTE["v6b"], label=labels["v6b"], zorder=3)
        ax2.barh(yb + bh, [r[3] for r in mc_rows], height=bh, color=PALETTE["v7"], label=labels["v7"], zorder=3)
        for yi, (_, o, h6, h7) in enumerate(mc_rows):
            d76 = h7 - h6
            ax2.text(o + 0.5, yi - bh, f"{o:.1f}%", va="center", fontsize=7.8, color="#334155")
            ax2.text(h6 + 0.5, yi, f"{h6:.1f}%", va="center", fontsize=7.8, color="#1d4ed8")
            ax2.text(
                h7 + 0.5, yi + bh,
                f"{h7:.1f}% ({d76:+.1f} pp vs V6-B)",
                va="center", fontsize=8.0, fontweight="bold",
                color=PALETTE["win"] if d76 >= 0.0 else PALETTE["regress"],
                bbox=HALO, zorder=5,
            )
        ax2.set_yticks(yb)
        ax2.set_yticklabels([r[0] for r in mc_rows], fontsize=8.8, fontweight="bold")
        ax2.invert_yaxis()
        mc_vals = [v for r in mc_rows for v in r[1:4]]
        ax2.set_xlim(max(0.0, min(mc_vals) - 10.0), min(126.0, max(mc_vals) + 24.0))
        ax2.set_xlabel("0-Shot Accuracy (%) — Higher is Better", fontsize=9.8, fontweight="bold")
        ax2.set_title("B. Math & Coding / CS 3-Way Breakdown", fontsize=11.6, fontweight="bold", pad=10)
    else:
        yb = np.arange(len(rows_a))
        d6 = [r[2] - r[1] for r in rows_a]
        d7 = [r[3] - r[1] for r in rows_a]
        bh2 = 0.34
        ax2.axvline(0.0, color="#0f172a", linestyle="-", linewidth=1.1, zorder=2)
        if n_individual < len(rows_a):
            ax2.axhline(n_individual - 0.5, color="#94a3b8", linestyle="-", linewidth=1.0, zorder=1)
        ax2.barh(yb - bh2 / 2, d6, height=bh2, color=PALETTE["v6b"], label=f"{labels['v6b']} − BF16 (pp)", zorder=3)
        ax2.barh(yb + bh2 / 2, d7, height=bh2, color=PALETTE["v7"], label=f"{labels['v7']} − BF16 (pp)", zorder=3)
        lim = max(1.5, max(abs(x) for x in d6 + d7) * 1.48)
        for yi, (v6, v7) in enumerate(zip(d6, d7)):
            ax2.text(
                v6 + (0.06 if v6 >= 0 else -0.06), yi - bh2 / 2, f"{v6:+.2f}",
                va="center", ha="left" if v6 >= 0 else "right", fontsize=7.5, color="#1d4ed8",
            )
            ax2.text(
                v7 + (0.06 if v7 >= 0 else -0.06), yi + bh2 / 2, f"{v7:+.2f}",
                va="center", ha="left" if v7 >= 0 else "right", fontsize=7.7, fontweight="bold",
                color=PALETTE["win"] if v7 >= v6 else PALETTE["regress"],
            )
        ax2.set_yticks(yb)
        ax2.set_yticklabels([r[0] for r in rows_a], fontsize=8.4, fontweight="bold")
        ax2.invert_yaxis()
        ax2.set_xlim(-lim, lim)
        ax2.set_xlabel("Accuracy Delta vs Original BF16 (pp) — Closer to 0 or Higher is Better", fontsize=9.5, fontweight="bold")
        ax2.set_title("B. BF16 Gap Closure: Harmony V6-B vs Harmony V7 (FITQ 2.0)", fontsize=11.6, fontweight="bold", pad=10)

    ax2.grid(axis="x", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.19), ncol=1, frameon=True, fontsize=8.3, facecolor="#ffffff", edgecolor="#cbd5e1")

    footer_lines = []
    if all(k in wikitext and "ppl" in wikitext[k] for k in ("bf16", "v6b", "v7")):
        wo, w6, w7 = wikitext["bf16"], wikitext["v6b"], wikitext["v7"]
        wt_line = (
            f"WikiText-2 PPL (Lower = Better):  BF16 {wo['ppl']:.3f}  →  V6-B {w6['ppl']:.3f} ({w6['ppl']-wo['ppl']:+.3f})  "
            f"→  V7 {w7['ppl']:.3f} ({w7['ppl']-wo['ppl']:+.3f} vs BF16, {w7['ppl']-w6['ppl']:+.3f} vs V6-B)"
        )
        if all("bpb" in d for d in (wo, w6, w7)):
            wt_line += f"   |   bpb: {wo['bpb']:.4f} / {w6['bpb']:.4f} / {w7['bpb']:.4f}"
        footer_lines.append(wt_line)
    if agg["all_matched"] is not None:
        am = agg["all_matched"]
        verdict = "PASS (V7 >= V6-B)" if am["v7_mean_pct"] >= am["v6b_mean_pct"] else "FAIL (V7 < V6-B)"
        macro_line = (
            f"Macro Gate ({am['n_tasks']} matched tasks):  BF16 {am['bf16_mean_pct']:.2f}%  |  "
            f"V6-B {am['v6b_mean_pct']:.2f}% ({am['v6b_retention_pct']:.2f}% ret)  |  "
            f"V7 {am['v7_mean_pct']:.2f}% ({am['v7_retention_pct']:.2f}% ret, {am['v7_vs_v6b_pp']:+.2f} pp vs V6-B)  ·  {verdict}"
        )
        if agg["arabic"] is not None:
            ar = agg["arabic"]
            ar_v = "PASS" if ar["v7_mean_pct"] >= ar["v6b_mean_pct"] else "FAIL"
            macro_line += (
                f"   ||   Arabic ({ar['n_tasks']} tasks): BF16 {ar['bf16_mean_pct']:.2f}% · "
                f"V6-B {ar['v6b_mean_pct']:.2f}% · V7 {ar['v7_mean_pct']:.2f}% ({ar['v7_vs_v6b_pp']:+.2f} pp, {ar_v})"
            )
        footer_lines.append(macro_line)
    if footer_lines:
        fig.text(
            0.5, 0.014, "\n".join(footer_lines), ha="center", va="bottom",
            fontsize=8.3, fontweight="semibold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#ecfdf5", edgecolor="#059669", linewidth=1.1),
        )

    plt.tight_layout(rect=[0, 0.095, 1, 0.915])
    return save_pair(fig, out_dir, stem)


def compute_kld_summary(
    v6b_kld: dict[str, dict[str, float]],
    v7_kld: dict[str, dict[str, float]],
    v7_meta: dict[str, Any],
) -> dict[str, Any]:
    common = [k for k in v6b_kld.keys() if k in v7_kld]
    if not common:
        raise ReceiptValidationError(
            f"No overlapping KLD splits between V6-B ({sorted(v6b_kld.keys())}) and V7 ({sorted(v7_kld.keys())})"
        )
    splits_out = []
    all_kl_improved = True
    for s in common:
        r6 = v6b_kld[s]
        r7 = v7_kld[s]
        kl6 = r6["kl_div"]
        kl7 = r7["kl_div"]
        rel_red = ((kl7 - kl6) / kl6) * 100.0 if kl6 > 0.0 else 0.0
        if kl7 >= kl6:
            all_kl_improved = False
        row: dict[str, Any] = {
            "split": s,
            "bf16_kl_div": 0.0,
            "v6b_kl_div": round(kl6, 6),
            "v7_kl_div": round(kl7, 6),
            "delta_kl": round(kl7 - kl6, 6),
            "kl_change_pct": round(rel_red, 2),
        }
        if "top1_match_pct" in r6 and "top1_match_pct" in r7:
            t6, t7 = r6["top1_match_pct"], r7["top1_match_pct"]
            row["bf16_top1_pct"] = 100.0
            row["v6b_top1_pct"] = round(t6, 3)
            row["v7_top1_pct"] = round(t7, 3)
            row["delta_top1_pp"] = round(t7 - t6, 3)
        if "orig_ppl" in r6 and "harm_ppl" in r6 and "harm_ppl" in r7:
            row["bf16_ppl"] = round(r6["orig_ppl"], 4)
            row["v6b_ppl"] = round(r6["harm_ppl"], 4)
            row["v7_ppl"] = round(r7["harm_ppl"], 4)
            row["delta_ppl_v7_vs_v6b"] = round(r7["harm_ppl"] - r6["harm_ppl"], 4)
        splits_out.append(row)

    trunk_bytes = v7_meta.get("trunk_bytes") or v7_meta.get("pack_bytes")
    cap_ok = None
    if trunk_bytes is not None:
        tb_int = int(_require_real_float(trunk_bytes, "v7_meta.trunk_bytes"))
        cap_ok = tb_int <= V7_TRUNK_BYTE_CAP

    ar_splits = [
        r for r in splits_out
        if r["split"].lower().startswith("ar") or "arabic" in r["split"].lower()
    ]
    ar_kl_improved = all(r["v7_kl_div"] < r["v6b_kl_div"] for r in ar_splits) if ar_splits else None

    ar_der = v7_meta.get("arabic_tashkeel_der_pct")
    ar_der_val = _require_real_float(ar_der, "v7_meta.arabic_tashkeel_der_pct") if ar_der is not None else None
    ar_loops = v7_meta.get("arabic_think_loop_count")
    ar_loops_int = int(_require_real_float(ar_loops, "v7_meta.arabic_think_loop_count")) if ar_loops is not None else None

    return {
        "splits": splits_out,
        "all_splits_lower_kl_than_v6b": all_kl_improved,
        "arabic_splits": [r["split"] for r in ar_splits],
        "arabic_splits_lower_kl_than_v6b": ar_kl_improved,
        "v7_trunk_bytes": int(trunk_bytes) if trunk_bytes is not None else None,
        "v7_trunk_within_cap": cap_ok,
        "v7_trunk_cap_bytes": V7_TRUNK_BYTE_CAP,
        "v7_a8_block_size": v7_meta.get("a8_block_size"),
        "v7_arabic_tashkeel_der_pct": round(ar_der_val, 3) if ar_der_val is not None else None,
        "v7_arabic_think_loop_count": ar_loops_int,
        "v7_arabic_think_loops_zero": (ar_loops_int == 0) if ar_loops_int is not None else None,
    }


def make_chart_3way_kld(
    kld_summary: dict[str, Any],
    *,
    labels: dict[str, str],
    provenance: list[dict[str, Any]],
    out_dir: Path,
    stem: str = "v7_02_kld_and_top1_3way_comparison",
) -> tuple[Path, Path]:
    splits = kld_summary["splits"]
    has_top1 = all("v6b_top1_pct" in r and "v7_top1_pct" in r for r in splits)
    has_ppl = all("bf16_ppl" in r and "v6b_ppl" in r and "v7_ppl" in r for r in splits)

    n_panels = 2 if (has_top1 or has_ppl) else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(19.6 if n_panels == 2 else 11.5, 7.6))
    if n_panels == 1:
        ax1, ax2 = axes, None
    else:
        ax1, ax2 = axes

    fig.suptitle(
        f"3-Way Logit Fidelity (KLD & Top-1 vs Original BF16): {labels['v6b']} vs {labels['v7']}",
        fontsize=14.2, fontweight="bold", y=0.972, color="#0f172a",
    )
    prov_str = " · ".join(f"{p['file']} (sha256:{p['sha256_short']})" for p in provenance[:4])
    fig.text(
        0.5, 0.930,
        f"Reference baseline: {labels['bf16']} (KL = 0.0000, Top-1 = 100.00%) · Receipts: {prov_str}",
        ha="center", fontsize=8.8, color="#64748b",
    )

    y = np.arange(len(splits))
    bh = 0.34
    kl6 = [r["v6b_kl_div"] for r in splits]
    kl7 = [r["v7_kl_div"] for r in splits]
    split_labels = [r["split"] for r in splits]

    ax1.axvline(0.0, color=PALETTE["bf16"], linestyle="--", linewidth=1.2, label=f"{labels['bf16']} (KL = 0.0000)", zorder=2)
    ax1.barh(y - bh / 2, kl6, height=bh, color=PALETTE["v6b"], label=labels["v6b"], zorder=3)
    ax1.barh(y + bh / 2, kl7, height=bh, color=PALETTE["v7"], label=labels["v7"], zorder=3)

    max_kl = max(kl6 + kl7) if (kl6 or kl7) else 0.1
    pad_kl = max(0.003, max_kl * 0.025)
    for yi, r in enumerate(splits):
        ax1.text(r["v6b_kl_div"] + pad_kl, yi - bh / 2, f"{r['v6b_kl_div']:.4f}", va="center", fontsize=8.2, color="#1d4ed8")
        ax1.text(
            r["v7_kl_div"] + pad_kl, yi + bh / 2,
            f"{r['v7_kl_div']:.4f} ({r['kl_change_pct']:+.1f}%)",
            va="center", fontsize=8.3, fontweight="bold",
            color=PALETTE["win"] if r["v7_kl_div"] < r["v6b_kl_div"] else PALETTE["regress"],
            bbox=HALO, zorder=5,
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels(split_labels, fontsize=9.2, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, max_kl * 1.42)
    ax1.set_xlabel("Forward KL Divergence vs Original BF16 — Lower is Better", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. KL Divergence vs Original BF16 (V6-B FITQ 1.0 vs V7 FITQ 2.0)", fontsize=11.4, fontweight="bold", pad=10)
    ax1.grid(axis="x", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.4, facecolor="#ffffff", edgecolor="#cbd5e1")

    if ax2 is not None and has_top1:
        t6 = [r["v6b_top1_pct"] for r in splits]
        t7 = [r["v7_top1_pct"] for r in splits]
        ax2.axvline(100.0, color=PALETTE["bf16"], linestyle="--", linewidth=1.2, label=f"{labels['bf16']} (100.00%)", zorder=2)
        ax2.barh(y - bh / 2, t6, height=bh, color=PALETTE["v6b"], label=labels["v6b"], zorder=3)
        ax2.barh(y + bh / 2, t7, height=bh, color=PALETTE["v7"], label=labels["v7"], zorder=3)
        min_t = max(0.0, min(t6 + t7) - 5.0)
        for yi, r in enumerate(splits):
            ppl_note = f" · PPL {r['v7_ppl']:.2f}" if "v7_ppl" in r else ""
            ax2.text(r["v6b_top1_pct"] + 0.25, yi - bh / 2, f"{r['v6b_top1_pct']:.2f}%", va="center", fontsize=8.2, color="#1d4ed8")
            ax2.text(
                r["v7_top1_pct"] + 0.25, yi + bh / 2,
                f"{r['v7_top1_pct']:.2f}% ({r['delta_top1_pp']:+.2f} pp{ppl_note})",
                va="center", fontsize=8.2, fontweight="bold",
                color=PALETTE["win"] if r["v7_top1_pct"] >= r["v6b_top1_pct"] else PALETTE["regress"],
                bbox=HALO, zorder=5,
            )
        ax2.set_yticks(y)
        ax2.set_yticklabels(split_labels, fontsize=9.2, fontweight="bold")
        ax2.invert_yaxis()
        ax2.set_xlim(min_t, 108.5)
        ax2.set_xlabel("Top-1 Argmax Agreement vs Original BF16 (%) — Higher is Better", fontsize=9.8, fontweight="bold")
        ax2.set_title("B. Top-1 Argmax Agreement vs Original BF16", fontsize=11.4, fontweight="bold", pad=10)
        ax2.grid(axis="x", zorder=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(loc="lower right", frameon=True, fontsize=8.4, facecolor="#ffffff", edgecolor="#cbd5e1")
    elif ax2 is not None and has_ppl:
        bh3 = 0.25
        po = [r["bf16_ppl"] for r in splits]
        p6 = [r["v6b_ppl"] for r in splits]
        p7 = [r["v7_ppl"] for r in splits]
        ax2.barh(y - bh3, po, height=bh3, color=PALETTE["bf16"], label=labels["bf16"], zorder=3)
        ax2.barh(y, p6, height=bh3, color=PALETTE["v6b"], label=labels["v6b"], zorder=3)
        ax2.barh(y + bh3, p7, height=bh3, color=PALETTE["v7"], label=labels["v7"], zorder=3)
        max_p = max(po + p6 + p7)
        for yi, r in enumerate(splits):
            ax2.text(r["bf16_ppl"] + max_p * 0.015, yi - bh3, f"{r['bf16_ppl']:.2f}", va="center", fontsize=7.9, color="#334155")
            ax2.text(r["v6b_ppl"] + max_p * 0.015, yi, f"{r['v6b_ppl']:.2f}", va="center", fontsize=7.9, color="#1d4ed8")
            ax2.text(
                r["v7_ppl"] + max_p * 0.015, yi + bh3,
                f"{r['v7_ppl']:.2f} ({r['delta_ppl_v7_vs_v6b']:+.2f} vs V6-B)",
                va="center", fontsize=8.0, fontweight="bold",
                color=PALETTE["win"] if r["v7_ppl"] <= r["v6b_ppl"] else PALETTE["regress"],
                bbox=HALO, zorder=5,
            )
        ax2.set_yticks(y)
        ax2.set_yticklabels(split_labels, fontsize=9.2, fontweight="bold")
        ax2.invert_yaxis()
        ax2.set_xlim(0.0, max_p * 1.38)
        ax2.set_xlabel("Perplexity (PPL) — Lower is Better", fontsize=9.8, fontweight="bold")
        ax2.set_title("B. 3-Way Perplexity Comparison (BF16 vs V6-B vs V7)", fontsize=11.4, fontweight="bold", pad=10)
        ax2.grid(axis="x", zorder=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(loc="lower right", frameon=True, fontsize=8.4, facecolor="#ffffff", edgecolor="#cbd5e1")

    gate_bits = [
        f"KL Gate: {'PASS (all splits strictly lower than V6-B)' if kld_summary['all_splits_lower_kl_than_v6b'] else 'CHECK (not all splits strictly lower than V6-B)'}"
    ]
    if kld_summary.get("arabic_splits"):
        ar_ok = "PASS" if kld_summary["arabic_splits_lower_kl_than_v6b"] else "CHECK"
        gate_bits.append(f"Arabic KLD ({','.join(kld_summary['arabic_splits'])}): {ar_ok}")
    if kld_summary.get("v7_trunk_bytes") is not None:
        tb = int(kld_summary["v7_trunk_bytes"])
        cap_s = "PASS" if kld_summary["v7_trunk_within_cap"] else "EXCEEDS CAP"
        gate_bits.append(f"V7 Trunk: {tb:,} B vs {V7_TRUNK_BYTE_CAP:,} B cap ({cap_s})")
    if kld_summary.get("v7_a8_block_size") is not None:
        gate_bits.append(f"V7 A8 Block: {kld_summary['v7_a8_block_size']}")
    if kld_summary.get("v7_arabic_tashkeel_der_pct") is not None:
        gate_bits.append(f"AR Tashkeel DER: {kld_summary['v7_arabic_tashkeel_der_pct']:.2f}%")
    if kld_summary.get("v7_arabic_think_loop_count") is not None:
        lp = int(kld_summary["v7_arabic_think_loop_count"])
        gate_bits.append(f"AR <think> loops: {lp} ({'PASS' if lp == 0 else 'FAIL'})")
    fig.text(
        0.5, 0.018, "   |   ".join(gate_bits), ha="center", va="bottom",
        fontsize=8.5, fontweight="semibold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ecfdf5", edgecolor="#059669", linewidth=1.1),
    )

    plt.tight_layout(rect=[0, 0.085, 1, 0.905])
    return save_pair(fig, out_dir, stem)


def run_v7_comparison(
    *,
    out_dir: Path,
    v300_master: Path | None = None,
    bf16_lm_eval: list[Path] | None = None,
    v6b_lm_eval: list[Path] | None = None,
    v7_lm_eval: list[Path] | None = None,
    v6b_kld: Path | None = None,
    v7_kld: Path | None = None,
    receipt_3way: Path | None = None,
    bf16_label: str = "Original Qwen4-35B-A3B (BF16/FP16)",
    v6b_label: str = "Harmony V6-B (FITQ 1.0 + Q4E2)",
    v7_label: str = "Harmony V7 (FITQ 2.0 + Q4E2)",
    summary_json: Path | None = None,
    allow_in_sample_warning: bool = False,
) -> dict[str, Any]:
    configure_style()
    labels = {"bf16": bf16_label, "v6b": v6b_label, "v7": v7_label}
    all_prov: list[dict[str, Any]] = []

    bf16_tasks: dict[str, float] = {}
    v6b_tasks: dict[str, float] = {}
    v7_tasks: dict[str, float] = {}
    wikitext: dict[str, dict[str, float]] = {}
    mc_bf16: dict[str, float] = {}
    mc_v6b: dict[str, float] = {}
    mc_v7: dict[str, float] = {}
    v6b_kld_splits: dict[str, dict[str, float]] = {}
    v7_kld_splits: dict[str, dict[str, float]] = {}
    v7_kld_meta: dict[str, Any] = {}

    if receipt_3way is not None:
        doc, prov = load_verified_json(receipt_3way)
        all_prov.append(prov)
        if "benchmarks" in doc and isinstance(doc["benchmarks"], dict):
            b = doc["benchmarks"]
            for mkey, target in (("bf16", bf16_tasks), ("v6b", v6b_tasks), ("v7", v7_tasks)):
                if isinstance(b.get(mkey), dict):
                    for tk, val in b[mkey].items():
                        target[tk] = _require_real_float(val, f"benchmarks.{mkey}.{tk}")
        if "wikitext" in doc and isinstance(doc["wikitext"], dict):
            for mkey in ("bf16", "v6b", "v7"):
                if isinstance(doc["wikitext"].get(mkey), dict):
                    wikitext[mkey] = {
                        k: _require_real_float(v, f"wikitext.{mkey}.{k}")
                        for k, v in doc["wikitext"][mkey].items()
                    }
        if "kld" in doc and isinstance(doc["kld"], dict):
            kdoc = doc["kld"]
            if kdoc.get("in_sample_warning") is True and not allow_in_sample_warning:
                raise ReceiptValidationError("Refusing 3-way receipt with kld.in_sample_warning=true")
            for mkey, target in (("v6b", v6b_kld_splits), ("v7", v7_kld_splits)):
                if isinstance(kdoc.get(mkey), dict):
                    for sname, srec in kdoc[mkey].items():
                        if isinstance(srec, dict) and "kl_div" in srec:
                            target[sname] = {
                                k: _require_real_float(v, f"kld.{mkey}.{sname}.{k}")
                                for k, v in srec.items()
                            }
            if isinstance(kdoc.get("v7_meta"), dict):
                v7_kld_meta.update(kdoc["v7_meta"])

    if v300_master is not None:
        b_bf16, b_v6b, prov = parse_v300_master_for_3way(v300_master)
        all_prov.append(prov)
        bf16_tasks.update(b_bf16["tasks"])
        v6b_tasks.update(b_v6b["tasks"])
        if b_bf16["wikitext"]:
            wikitext["bf16"] = b_bf16["wikitext"]
        if b_v6b["wikitext"]:
            wikitext["v6b"] = b_v6b["wikitext"]
        mc_bf16.update(b_bf16["math_code"])
        mc_v6b.update(b_v6b["math_code"])
        if b_v6b["kld"] and v6b_kld is None:
            v6b_kld_splits.update(b_v6b["kld"])

    if bf16_lm_eval:
        t, wt, mc, ps = merge_lm_eval_receipts(bf16_lm_eval)
        all_prov.extend(ps)
        bf16_tasks.update(t)
        if wt:
            wikitext["bf16"] = wt
        mc_bf16.update({k: v["mean_pct"] for k, v in mc.items()})

    if v6b_lm_eval:
        t, wt, mc, ps = merge_lm_eval_receipts(v6b_lm_eval)
        all_prov.extend(ps)
        v6b_tasks.update(t)
        if wt:
            wikitext["v6b"] = wt
        mc_v6b.update({k: v["mean_pct"] for k, v in mc.items()})

    if v7_lm_eval:
        t, wt, mc, ps = merge_lm_eval_receipts(v7_lm_eval)
        all_prov.extend(ps)
        v7_tasks.update(t)
        if wt:
            wikitext["v7"] = wt
        mc_v7.update({k: v["mean_pct"] for k, v in mc.items()})

    if v6b_kld is not None:
        splits, _meta, prov = parse_kld_receipt(v6b_kld, allow_in_sample_warning=allow_in_sample_warning)
        all_prov.append(prov)
        v6b_kld_splits = splits

    if v7_kld is not None:
        splits, meta, prov = parse_kld_receipt(v7_kld, allow_in_sample_warning=allow_in_sample_warning)
        all_prov.append(prov)
        v7_kld_splits = splits
        v7_kld_meta.update(meta)

    generated_files: list[str] = []
    report: dict[str, Any] = {
        "schema": "harmony_v7_3way_comparison_v1",
        "labels": labels,
        "provenance": all_prov,
    }

    did_any = False
    if bf16_tasks and v6b_tasks and v7_tasks:
        intel_sum = compute_intelligence_summary(bf16_tasks, v6b_tasks, v7_tasks)
        mc_3way = {
            k: (mc_bf16[k], mc_v6b[k], mc_v7[k])
            for k, _ in MATH_CODE_CATEGORIES
            if k in mc_bf16 and k in mc_v6b and k in mc_v7
        }
        p_png, p_svg = make_chart_3way_intelligence(
            intel_sum,
            wikitext=wikitext,
            math_code_3way=mc_3way,
            labels=labels,
            provenance=all_prov,
            out_dir=out_dir,
        )
        generated_files.extend([str(p_png), str(p_svg)])
        report["intelligence"] = intel_sum
        if wikitext:
            report["wikitext"] = wikitext
        did_any = True

    if v6b_kld_splits and v7_kld_splits:
        kld_sum = compute_kld_summary(v6b_kld_splits, v7_kld_splits, v7_kld_meta)
        p_png, p_svg = make_chart_3way_kld(
            kld_sum,
            labels=labels,
            provenance=all_prov,
            out_dir=out_dir,
        )
        generated_files.extend([str(p_png), str(p_svg)])
        report["kld"] = kld_sum
        did_any = True

    if not did_any:
        raise ReceiptValidationError(
            "Insufficient real receipts provided to generate 3-way intelligence or KLD charts. "
            "Provide (--v300-master or --bf16-lm-eval + --v6b-lm-eval) with --v7-lm-eval, "
            "and/or --v6b-kld + --v7-kld, or --receipt-3way."
        )

    report["generated_charts"] = generated_files
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate 3-way Original BF16 vs Harmony V6-B vs Harmony V7 (FITQ 2.0) charts from real JSON receipts."
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for PNG + SVG charts")
    ap.add_argument("--v300-master", type=Path, default=None, help="Optional intelligence_benchmark_v300.json for BF16 + V6-B baseline")
    ap.add_argument("--bf16-lm-eval", type=Path, nargs="+", default=None, help="Original BF16 eval_qwen4_lm_eval.py JSON receipt(s)")
    ap.add_argument("--v6b-lm-eval", type=Path, nargs="+", default=None, help="Harmony V6-B eval_qwen4_lm_eval.py JSON receipt(s)")
    ap.add_argument("--v7-lm-eval", type=Path, nargs="+", default=None, help="Harmony V7 (FITQ 2.0) eval_qwen4_lm_eval.py JSON receipt(s)")
    ap.add_argument("--v6b-kld", type=Path, default=None, help="Harmony V6-B KLD gate / multi-domain KLD JSON receipt")
    ap.add_argument("--v7-kld", type=Path, default=None, help="Harmony V7 (FITQ 2.0) KLD gate / multi-domain KLD JSON receipt")
    ap.add_argument("--receipt-3way", type=Path, default=None, help="Unified 3-way comparison receipt JSON")
    ap.add_argument("--bf16-label", default="Original Qwen4-35B-A3B (BF16/FP16)")
    ap.add_argument("--v6b-label", default="Harmony V6-B (FITQ 1.0 + Q4E2)")
    ap.add_argument("--v7-label", default="Harmony V7 (FITQ 2.0 + Q4E2)")
    ap.add_argument("--summary-json", type=Path, default=None, help="Optional path to write verified 3-way summary JSON")
    ap.add_argument("--allow-in-sample-warning", action="store_true", help="Allow KLD receipts with in_sample_warning=true")
    args = ap.parse_args(argv)

    run_v7_comparison(
        out_dir=args.out_dir,
        v300_master=args.v300_master,
        bf16_lm_eval=args.bf16_lm_eval,
        v6b_lm_eval=args.v6b_lm_eval,
        v7_lm_eval=args.v7_lm_eval,
        v6b_kld=args.v6b_kld,
        v7_kld=args.v7_kld,
        receipt_3way=args.receipt_3way,
        bf16_label=args.bf16_label,
        v6b_label=args.v6b_label,
        v7_label=args.v7_label,
        summary_json=args.summary_json,
        allow_in_sample_warning=args.allow_in_sample_warning,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
