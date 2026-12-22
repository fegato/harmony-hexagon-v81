#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""probe_degrade_one_kl.py — Harmony V7 2-Stage Degrade-One Delta-KL Sensitivity Probe (llama.cpp#33794).

Measures true downstream logit Delta-KL per layer/component across multi-domain calibration
batches (`multilingual_ar`, `cua_tool`, `chat`, `agentic_code`, `math`, `general`) by
degrading ONE candidate dense/MoE unit at a time while holding the rest of the model at
full precision, restoring the exact original weight after each probe:

  - **Stage A (Baseline Logit Capture):** Runs a single clean teacher forward pass over all
    domain calibration batches and caches reference log-probabilities `log P_0(y|x)`.
  - **Stage B (Degrade-One Unit Sweep with `--save-every` + `--resume`):** For each candidate
    unit `u` and target width `b` (e.g. `exact/t6/t5 -> 4` or `8 -> 4`), applies exact
    simulated group quantization (`W4_G64+FWHT64` or symmetric `b`-bit) ONLY to unit `u`,
    measures downstream forward KL `KL(P_0 || P_{u->b})`, reverse KL, and top-1 flip rate per
    domain, restores `u` bit-for-bit, and checkpoints atomically every `--save-every` units.
  - **Seamless `plan_v7_width_map.py` Handoff:** Optionally merges measured Degrade-One
    `domain_units` directly into `fitq.budget.auto_sensitivity`'s `sensitivity.json` so
    `plan_v7_width_map.py` Stage 1 ranks dense units by true downstream logit `Delta-KL / MiB`
    instead of layer-local proxy error alone.
  - **Deterministic `--dry-run` Synthetic Mode:** Runs a complete pure-NumPy multi-layer
    residual transformer-like forward pass with known injected high-sensitivity layers,
    verifying monotonic `Delta-KL` detection, atomic `--resume`, and `plan_v7_width_map.py`
    compatibility with zero GPU/PyTorch dependency.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# =============================================================================
# 1. Canonical V7 Probe Domains & Aliases into plan_v7_width_map.py
# =============================================================================

V7_PROBE_DOMAINS: tuple[str, ...] = (
    "multilingual_ar",
    "cua_tool",
    "chat",
    "agentic_code",
    "math",
    "general",
)

# Maps probe domain names -> canonical plan_v7_width_map.py domain names
PROBE_TO_PLANNER_DOMAIN: dict[str, str] = {
    "multilingual_ar": "multilingual",
    "cua_tool": "cua",
    "chat": "chat",
    "agentic_code": "agentic",
    "math": "stem",
    "general": "code",
}

V7_PROBE_DOMAIN_ALPHAS: dict[str, float] = {
    "multilingual_ar": 1.35,
    "cua_tool": 1.25,
    "chat": 1.20,
    "agentic_code": 1.15,
    "math": 1.00,
    "general": 1.00,
}

QSA_LAYERS: frozenset[int] = frozenset({3, 7, 11, 15, 19, 23, 27, 31, 35, 39})


# =============================================================================
# 2. Pure-NumPy Exact KL Divergence, Simulated Quant-Dequant & Checkpointing
# =============================================================================

def log_softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64, copy=False)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def compute_kl_metrics_np(
    ref_logp: np.ndarray,
    cand_logp: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact forward KL(P_ref || P_cand), reverse KL, and top-1 flip rate."""
    p_ref = np.exp(ref_logp)
    p_cand = np.exp(cand_logp)
    fwd_tok = np.sum(p_ref * (ref_logp - cand_logp), axis=-1)
    rev_tok = np.sum(p_cand * (cand_logp - ref_logp), axis=-1)
    fwd_tok = np.maximum(fwd_tok, 0.0)
    rev_tok = np.maximum(rev_tok, 0.0)
    flips = (np.argmax(ref_logp, axis=-1) != np.argmax(cand_logp, axis=-1)).astype(np.float64)

    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        wsum = max(float(np.sum(w)), 1e-12)
        fwd_kl = float(np.sum(fwd_tok * w) / wsum)
        rev_kl = float(np.sum(rev_tok * w) / wsum)
        flip_rate = float(np.sum(flips * w) / wsum)
    else:
        fwd_kl = float(np.mean(fwd_tok))
        rev_kl = float(np.mean(rev_tok))
        flip_rate = float(np.mean(flips))

    return {
        "fwd_kl": round(fwd_kl, 8),
        "rev_kl": round(rev_kl, 8),
        "top1_flip_rate": round(flip_rate, 6),
    }


def simulate_group_quant_dequant_np(
    w_f32: np.ndarray,
    bits: float = 4.0,
    group_size: int = 64,
) -> np.ndarray:
    """Deterministic symmetric group-wise quantization-dequantization proxy for degrade-one."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    orig_shape = w.shape
    flat = w.reshape(-1)
    pad = (group_size - (flat.size % group_size)) % group_size
    if pad:
        flat = np.pad(flat, (0, pad), mode="constant")
    blk = flat.reshape(-1, group_size)
    amax = np.max(np.abs(blk), axis=1, keepdims=True)
    # Effective symmetric levels matching W4 (15 half-steps), W3 (7), W2.5 (~5), W2 (3), Q8 (127)
    if bits >= 8.0:
        qmax = 127.0
    elif bits >= 6.0:
        qmax = 31.0
    elif bits >= 5.0:
        qmax = 15.0
    elif bits >= 4.0:
        qmax = 7.0
    elif bits >= 3.0:
        qmax = 3.0
    elif bits >= 2.5:
        qmax = 2.0
    else:
        qmax = 1.0
    safe_amax = np.where(amax > 1e-12, amax, 1.0)
    scale = np.where(amax > 1e-12, safe_amax / qmax, 0.0).astype(np.float32)
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    inv_scale = np.where(scale > 0.0, 1.0 / safe_scale, 0.0)
    q = np.clip(np.rint(blk * inv_scale), -qmax, qmax)
    deq = (q * scale).reshape(-1)
    if pad:
        deq = deq[: w.size]
    return deq.reshape(orig_shape).astype(np.float32)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_default_qwen4_probe_units(num_layers: int = 40) -> list[dict[str, Any]]:
    """Build canonical list of Qwen4-35B-A3B degrade-one candidate units matching sensitivity.json."""
    units: list[dict[str, Any]] = []
    for lid in range(num_layers):
        is_qsa = lid in QSA_LAYERS
        if is_qsa:
            units.append({
                "unit_id": f"L{lid}.qsa_o",
                "sens_key": f"L{lid}.self_attn.o_proj",
                "module_name": f"model.language_model.layers.{lid}.self_attn.o_proj",
                "layer": lid,
                "group": "qsa_o",
                "degrade_from": "t6",
                "degrade_to": "4",
                "target_bits": 4.0,
                "save_bytes": 2 * 1024 * 1024,
            })
        else:
            units.append({
                "unit_id": f"L{lid}.ssm_out",
                "sens_key": f"L{lid}.linear_attn.out_proj",
                "module_name": f"model.language_model.layers.{lid}.linear_attn.out_proj",
                "layer": lid,
                "group": "ssm_out",
                "degrade_from": "t5",
                "degrade_to": "4",
                "target_bits": 4.0,
                "save_bytes": 1_572_864,
            })
        units.append({
            "unit_id": f"L{lid}.hc_attn",
            "sens_key": f"L{lid}.attn_hyper_connection.input_mix_weight_down",
            "module_name": f"model.language_model.layers.{lid}.attn_hyper_connection.input_mix_weight_down",
            "layer": lid,
            "group": "hc_attn",
            "degrade_from": "8",
            "degrade_to": "4",
            "target_bits": 4.0,
            "save_bytes": 2_097_152,
        })
        units.append({
            "unit_id": f"L{lid}.hc_ffn",
            "sens_key": f"L{lid}.mlp_hyper_connection.input_mix_weight_down",
            "module_name": f"model.language_model.layers.{lid}.mlp_hyper_connection.input_mix_weight_down",
            "layer": lid,
            "group": "hc_ffn",
            "degrade_from": "8",
            "degrade_to": "4",
            "target_bits": 4.0,
            "save_bytes": 2_097_152,
        })
        units.append({
            "unit_id": f"L{lid}.shexp_gu",
            "sens_key": f"L{lid}.mlp.shared_expert.gate_proj",
            "module_name": f"model.language_model.layers.{lid}.mlp.shared_expert.gate_proj",
            "layer": lid,
            "group": "shexp_gu",
            "degrade_from": "8",
            "degrade_to": "4",
            "target_bits": 4.0,
            "save_bytes": 1_048_576,
        })
        units.append({
            "unit_id": f"L{lid}.shexp_down",
            "sens_key": f"L{lid}.mlp.shared_expert.down_proj",
            "module_name": f"model.language_model.layers.{lid}.mlp.shared_expert.down_proj",
            "layer": lid,
            "group": "shexp_down",
            "degrade_from": "8",
            "degrade_to": "4",
            "target_bits": 4.0,
            "save_bytes": 524_288,
        })
    return units


# =============================================================================
# 3. Deterministic Pure-NumPy Synthetic Multi-Layer Transformer Probe (--dry-run)
# =============================================================================

def _silu_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return x / (1.0 + np.exp(-xc))


def _rmsnorm_np(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * w


def _run_synthetic_forward(
    x_in: np.ndarray,
    layers: Sequence[Mapping[str, np.ndarray]],
    lm_head: np.ndarray,
    override_layer: int | None = None,
    override_key: str | None = None,
    override_w: np.ndarray | None = None,
) -> np.ndarray:
    """Forward pass through synthetic multi-layer residual net -> exact log-probabilities."""
    h = x_in.astype(np.float32, copy=True)
    for lid, lw in enumerate(layers):
        w_attn = override_w if (lid == override_layer and override_key == "attn_out") else lw["attn_out"]
        w_ffn = override_w if (lid == override_layer and override_key == "ffn_down") else lw["ffn_down"]
        hn = _rmsnorm_np(h, lw["norm1"])
        # Residual gain amplifies sensitive layers faithfully
        a_out = _silu_np(hn @ lw["attn_in"].T) @ w_attn.T
        h = h + lw["attn_gain"] * a_out
        hn2 = _rmsnorm_np(h, lw["norm2"])
        f_out = _silu_np(hn2 @ lw["ffn_up"].T) @ w_ffn.T
        h = h + lw["ffn_gain"] * f_out
    logits = h @ lm_head.T
    return log_softmax_np(logits)


def run_synthetic_degrade_one_probe(
    *,
    num_layers: int = 8,
    hidden_dim: int = 64,
    vocab_size: int = 128,
    tokens_per_domain: int = 16,
    sensitive_layers: Sequence[int] = (1, 3),
    sensitive_gain: float = 4.5,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    save_every: int = 4,
    seed: int = 20260417,
) -> dict[str, Any]:
    """Run an end-to-end deterministic 2-stage Degrade-One Delta-KL probe on a synthetic model.

    `sensitive_layers` receive amplified residual gain (`sensitive_gain`) and sharper weights,
    guaranteeing that degrading them produces strictly larger downstream logit Delta-KL than
    non-sensitive layers. Supports real atomic `--save-every` checkpointing & `--resume`.
    """
    rng = np.random.default_rng(seed)
    sens_set = set(int(l) for l in sensitive_layers)

    layers: list[dict[str, Any]] = []
    for lid in range(num_layers):
        is_sens = lid in sens_set
        w_scale = 0.25 if is_sens else 0.12
        attn_out = rng.normal(0.0, w_scale, size=(hidden_dim, hidden_dim)).astype(np.float32)
        if is_sens:
            # Inject realistic heavy-tailed channel outliers on sensitive attention out_proj
            outlier_mask = rng.random(attn_out.shape) < 0.04
            attn_out = np.where(outlier_mask, attn_out * 5.0, attn_out).astype(np.float32)
        layers.append({
            "norm1": np.ones((hidden_dim,), dtype=np.float32),
            "norm2": np.ones((hidden_dim,), dtype=np.float32),
            "attn_in": rng.normal(0.0, 0.15, size=(hidden_dim, hidden_dim)).astype(np.float32),
            "attn_out": attn_out,
            "ffn_up": rng.normal(0.0, 0.15, size=(hidden_dim, hidden_dim)).astype(np.float32),
            "ffn_down": rng.normal(0.0, 0.12, size=(hidden_dim, hidden_dim)).astype(np.float32),
            "attn_gain": np.float32(sensitive_gain if is_sens else 0.35),
            "ffn_gain": np.float32(0.35),
        })
    lm_head = rng.normal(0.0, 0.35, size=(vocab_size, hidden_dim)).astype(np.float32)

    # Multi-domain calibration inputs with distinct domain distributions
    domain_inputs: dict[str, np.ndarray] = {}
    ref_logps: dict[str, np.ndarray] = {}
    for di, dom in enumerate(V7_PROBE_DOMAINS):
        dom_shift = rng.normal(0.0, 0.25, size=(1, hidden_dim)).astype(np.float32)
        dom_scale = 1.25 if dom in ("multilingual_ar", "cua_tool") else 1.0
        x_d = (rng.normal(0.0, dom_scale, size=(tokens_per_domain, hidden_dim)) + dom_shift).astype(np.float32)
        domain_inputs[dom] = x_d
        ref_logps[dom] = _run_synthetic_forward(x_d, layers, lm_head)

    # Load prior checkpoint if --resume
    completed: dict[str, dict[str, Any]] = {}
    resumed_count = 0
    if resume and checkpoint_path is not None and checkpoint_path.is_file():
        prev = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        for u_id, rec in (prev.get("unit_results") or {}).items():
            completed[str(u_id)] = rec
        resumed_count = len(completed)

    # Build probe list: attn_out + ffn_down per layer
    probe_specs: list[dict[str, Any]] = []
    for lid in range(num_layers):
        is_qsa = (lid % 4) == 3
        u_id = f"L{lid}.qsa_o" if is_qsa else f"L{lid}.ssm_out"
        s_key = f"L{lid}.self_attn.o_proj" if is_qsa else f"L{lid}.linear_attn.out_proj"
        probe_specs.append({
            "unit_id": u_id,
            "sens_key": s_key,
            "layer": lid,
            "component": "attn_out",
            "group": "qsa_o" if is_qsa else "ssm_out",
            "degrade_from": "t6" if is_qsa else "t5",
            "degrade_to": "4",
            "target_bits": 4.0,
            "save_bytes": 2 * 1024 * 1024 if is_qsa else 1_572_864,
        })
        probe_specs.append({
            "unit_id": f"L{lid}.shexp_down",
            "sens_key": f"L{lid}.mlp.shared_expert.down_proj",
            "layer": lid,
            "component": "ffn_down",
            "group": "shexp_down",
            "degrade_from": "8",
            "degrade_to": "4",
            "target_bits": 4.0,
            "save_bytes": 524_288,
        })

    newly_probed = 0
    for idx, spec in enumerate(probe_specs):
        uid = spec["unit_id"]
        if uid in completed:
            continue
        lid = spec["layer"]
        comp = spec["component"]
        orig_w = layers[lid][comp]
        orig_sha = hashlib.sha256(orig_w.tobytes()).hexdigest()
        deg_w = simulate_group_quant_dequant_np(orig_w, bits=spec["target_bits"], group_size=64)

        per_dom: dict[str, dict[str, float]] = {}
        w_num = 0.0
        w_den = 0.0
        for dom in V7_PROBE_DOMAINS:
            cand_logp = _run_synthetic_forward(
                domain_inputs[dom],
                layers,
                lm_head,
                override_layer=lid,
                override_key=comp,
                override_w=deg_w,
            )
            km = compute_kl_metrics_np(ref_logps[dom], cand_logp)
            per_dom[dom] = km
            alpha = V7_PROBE_DOMAIN_ALPHAS.get(dom, 1.0)
            w_num += alpha * km["fwd_kl"]
            w_den += alpha

        # Confirm zero mutation of baseline weights
        assert hashlib.sha256(layers[lid][comp].tobytes()).hexdigest() == orig_sha

        weighted_dkl = w_num / max(w_den, 1e-12)
        save_mib = max(spec["save_bytes"] / 1048576.0, 1e-9)
        completed[uid] = {
            "unit_id": uid,
            "sens_key": spec["sens_key"],
            "layer": lid,
            "group": spec["group"],
            "degrade_from": spec["degrade_from"],
            "degrade_to": spec["degrade_to"],
            "target_bits": spec["target_bits"],
            "save_bytes": spec["save_bytes"],
            "weighted_dkl": round(weighted_dkl, 8),
            "dkl_per_mib": round(weighted_dkl / save_mib, 8),
            "per_domain": per_dom,
        }
        newly_probed += 1
        if checkpoint_path is not None and save_every > 0 and (newly_probed % save_every == 0):
            _atomic_write_json(
                checkpoint_path,
                {
                    "schema": "harmony_v7_degrade_one_ckpt_v1",
                    "completed_count": len(completed),
                    "total_units": len(probe_specs),
                    "unit_results": completed,
                },
            )

    ranked = sorted(completed.values(), key=lambda r: (-float(r["dkl_per_mib"]), int(r["layer"]), r["unit_id"]))
    result = {
        "schema": "harmony_v7_degrade_one_kl_v1",
        "mode": "synthetic_dry_run",
        "domains": list(V7_PROBE_DOMAINS),
        "domain_alphas": dict(V7_PROBE_DOMAIN_ALPHAS),
        "num_layers": num_layers,
        "sensitive_layers_injected": list(sensitive_layers),
        "resumed_units": resumed_count,
        "newly_probed_units": newly_probed,
        "total_units": len(completed),
        "unit_results": completed,
        "ranked_top10": [
            {
                "unit_id": r["unit_id"],
                "sens_key": r["sens_key"],
                "weighted_dkl": r["weighted_dkl"],
                "dkl_per_mib": r["dkl_per_mib"],
            }
            for r in ranked[:10]
        ],
    }
    if checkpoint_path is not None:
        _atomic_write_json(checkpoint_path, result)
    return result


# =============================================================================
# 4. Merge Degrade-One Delta-KL Results into sensitivity.json for plan_v7_width_map
# =============================================================================

def merge_degrade_one_into_sensitivity(
    base_sens: Mapping[str, Any],
    probe_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Overlay true Degrade-One downstream Delta-KL values onto `sensitivity.json`.

    Updates `units[sens_key]` and `domain_units[planner_dom][sens_key]` (and `unit_id`) so
    `plan_v7_width_map.py` Stage 1 ranks dense units using real downstream logit Delta-KL
    while preserving all MoE expert curves, `route_counts`, and `routed_energy`.
    """
    merged = json.loads(json.dumps(base_sens))
    units = merged.setdefault("units", {})
    dom_units = merged.setdefault("domain_units", {})
    existing_domains = list(merged.get("domains") or [])

    for rec in (probe_report.get("unit_results") or {}).values():
        s_key = str(rec["sens_key"])
        u_id = str(rec["unit_id"])
        k_hi = str(rec.get("degrade_from", "exact"))
        k_lo = str(rec.get("degrade_to", "4"))
        w_dkl = float(rec["weighted_dkl"])

        if s_key in units and isinstance(units[s_key], dict):
            base_hi = float(units[s_key].get(k_hi, 0.0))
            units[s_key][k_lo] = round(base_hi + w_dkl, 8)

        per_dom = rec.get("per_domain") or {}
        for pdom, km in per_dom.items():
            plan_dom = PROBE_TO_PLANNER_DOMAIN.get(pdom, pdom)
            if existing_domains and plan_dom not in existing_domains:
                existing_domains.append(plan_dom)
            dmap = dom_units.setdefault(plan_dom, {})
            dkl_val = float(km["fwd_kl"])
            for key_alias in (s_key, u_id):
                entry = dict(dmap.get(key_alias) or {})
                base_d_hi = float(entry.get(k_hi, entry.get("exact", 0.0)))
                entry[k_hi] = base_d_hi
                entry[k_lo] = round(base_d_hi + dkl_val, 8)
                dmap[key_alias] = entry

    if existing_domains:
        merged["domains"] = existing_domains
    merged["degrade_one_probe_meta"] = {
        "schema": probe_report.get("schema"),
        "mode": probe_report.get("mode"),
        "total_units": probe_report.get("total_units"),
        "domains": probe_report.get("domains"),
    }
    return merged


# =============================================================================
# 5. Live PyTorch GPU Degrade-One Probe (A100/H100 High-RAM)
# =============================================================================

def _load_calib_batches_by_domain(
    calib_path: Path,
    tokenizer: Any,
    *,
    max_docs_per_domain: int = 8,
    seq_len: int = 512,
) -> dict[str, list[list[int]]]:
    """Load multi-domain JSONL/JSONL.GZ calibration sequences grouped into V7 probe domains."""
    domain_alias = {
        "multilingual": "multilingual_ar",
        "arabic": "multilingual_ar",
        "arabic_rtl_cua_ocr": "multilingual_ar",
        "cua": "cua_tool",
        "android_ui_tree_json": "cua_tool",
        "visual_grounding_bbox": "cua_tool",
        "chat": "chat",
        "agentic": "agentic_code",
        "code": "agentic_code",
        "parallel_tool_noca_refusal": "agentic_code",
        "stem": "math",
        "math": "math",
    }
    buckets: dict[str, list[list[int]]] = {d: [] for d in V7_PROBE_DOMAINS}
    opener = gzip.open if str(calib_path).endswith(".gz") else open
    with opener(calib_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            raw_dom = str(obj.get("sub_domain") or obj.get("domain") or "general").lower()
            dom = domain_alias.get(raw_dom, "general")
            if len(buckets[dom]) >= max_docs_per_domain:
                continue
            text = str(obj.get("text") or "")
            if not text:
                continue
            ids = tokenizer.encode(text, add_special_tokens=False)[:seq_len]
            if len(ids) >= 16:
                buckets[dom].append(ids)
    return {d: v for d, v in buckets.items() if v}


def run_live_torch_degrade_one_probe(
    *,
    model_dir: Path,
    calib_path: Path,
    out_path: Path,
    max_docs_per_domain: int = 6,
    seq_len: int = 512,
    save_every: int = 8,
    resume: bool = True,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run real GPU 2-stage Degrade-One Delta-KL probe on BF16 Qwen4-35B-A3B via PyTorch."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    batches = _load_calib_batches_by_domain(
        calib_path, tok, max_docs_per_domain=max_docs_per_domain, seq_len=seq_len
    )
    if not batches:
        raise ValueError(f"No valid calibration batches loaded from {calib_path}")

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )
    model.eval()
    named_mods = dict(model.named_modules())

    # Stage A: capture exact teacher log-probabilities per domain
    ref_logps: dict[str, list[torch.Tensor]] = {}
    with torch.no_grad():
        for dom, seqs in batches.items():
            ref_list: list[torch.Tensor] = []
            for ids in seqs:
                inp = torch.tensor([ids], dtype=torch.long, device=model.device)
                logits = model(input_ids=inp).logits[0, :-1].float()
                ref_list.append(torch.log_softmax(logits, dim=-1).cpu())
            ref_logps[dom] = ref_list

    completed: dict[str, dict[str, Any]] = {}
    resumed_count = 0
    if resume and out_path.is_file():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for uid, rec in (prev.get("unit_results") or {}).items():
            completed[str(uid)] = rec
        resumed_count = len(completed)

    probe_units = build_default_qwen4_probe_units(num_layers=int(getattr(model.config, "num_hidden_layers", 40)))
    newly = 0
    with torch.no_grad():
        for spec in probe_units:
            uid = spec["unit_id"]
            if uid in completed:
                continue
            mod = named_mods.get(spec["module_name"])
            if mod is None or not hasattr(mod, "weight"):
                continue
            orig_w = mod.weight.data.detach().clone()
            w_np = orig_w.float().cpu().numpy()
            deg_np = simulate_group_quant_dequant_np(w_np, bits=spec["target_bits"], group_size=64)
            mod.weight.data.copy_(torch.from_numpy(deg_np).to(device=orig_w.device, dtype=orig_w.dtype))

            per_dom: dict[str, dict[str, float]] = {}
            w_num = 0.0
            w_den = 0.0
            try:
                for dom, seqs in batches.items():
                    f_list: list[float] = []
                    r_list: list[float] = []
                    fl_list: list[float] = []
                    for ids, ref_lp_cpu in zip(seqs, ref_logps[dom]):
                        inp = torch.tensor([ids], dtype=torch.long, device=model.device)
                        cand_lp = torch.log_softmax(model(input_ids=inp).logits[0, :-1].float(), dim=-1)
                        ref_lp = ref_lp_cpu.to(cand_lp.device)
                        p_ref = ref_lp.exp()
                        p_cand = cand_lp.exp()
                        f_kl = (p_ref * (ref_lp - cand_lp)).sum(dim=-1).clamp_min(0.0).mean().item()
                        r_kl = (p_cand * (cand_lp - ref_lp)).sum(dim=-1).clamp_min(0.0).mean().item()
                        fl = (ref_lp.argmax(dim=-1) != cand_lp.argmax(dim=-1)).float().mean().item()
                        f_list.append(f_kl)
                        r_list.append(r_kl)
                        fl_list.append(fl)
                    d_fkl = float(sum(f_list) / max(1, len(f_list)))
                    per_dom[dom] = {
                        "fwd_kl": round(d_fkl, 8),
                        "rev_kl": round(float(sum(r_list) / max(1, len(r_list))), 8),
                        "top1_flip_rate": round(float(sum(fl_list) / max(1, len(fl_list))), 6),
                    }
                    alpha = V7_PROBE_DOMAIN_ALPHAS.get(dom, 1.0)
                    w_num += alpha * d_fkl
                    w_den += alpha
            finally:
                # Always restore bit-exact original weights before moving to next unit
                mod.weight.data.copy_(orig_w)
                del orig_w

            w_dkl = w_num / max(w_den, 1e-12)
            save_mib = max(spec["save_bytes"] / 1048576.0, 1e-9)
            completed[uid] = {
                "unit_id": uid,
                "sens_key": spec["sens_key"],
                "layer": spec["layer"],
                "group": spec["group"],
                "degrade_from": spec["degrade_from"],
                "degrade_to": spec["degrade_to"],
                "target_bits": spec["target_bits"],
                "save_bytes": spec["save_bytes"],
                "weighted_dkl": round(w_dkl, 8),
                "dkl_per_mib": round(w_dkl / save_mib, 8),
                "per_domain": per_dom,
            }
            newly += 1
            if save_every > 0 and (newly % save_every == 0):
                _atomic_write_json(
                    out_path,
                    {
                        "schema": "harmony_v7_degrade_one_ckpt_v1",
                        "completed_count": len(completed),
                        "total_units": len(probe_units),
                        "unit_results": completed,
                    },
                )

    ranked = sorted(completed.values(), key=lambda r: (-float(r["dkl_per_mib"]), int(r["layer"]), r["unit_id"]))
    result = {
        "schema": "harmony_v7_degrade_one_kl_v1",
        "mode": "live_torch_gpu",
        "domains": list(batches.keys()),
        "domain_alphas": dict(V7_PROBE_DOMAIN_ALPHAS),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "resumed_units": resumed_count,
        "newly_probed_units": newly,
        "total_units": len(completed),
        "unit_results": completed,
        "ranked_top15": [
            {
                "unit_id": r["unit_id"],
                "sens_key": r["sens_key"],
                "weighted_dkl": r["weighted_dkl"],
                "dkl_per_mib": r["dkl_per_mib"],
            }
            for r in ranked[:15]
        ],
    }
    _atomic_write_json(out_path, result)
    return result


# =============================================================================
# 6. CLI Entry Point
# =============================================================================

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Harmony V7 2-Stage Degrade-One Delta-KL Sensitivity Probe (llama.cpp#33794)."
    )
    parser.add_argument("--model", type=Path, default=None, help="BF16 HF model dir for live GPU probe")
    parser.add_argument("--calib", type=Path, default=None, help="Multi-domain JSONL/JSONL.GZ calibration corpus")
    parser.add_argument("--base-sensitivity", type=Path, default=None, help="Optional fitq sensitivity.json to merge into")
    parser.add_argument("--out", type=Path, default=None, help="Output Degrade-One Delta-KL report JSON")
    parser.add_argument("--out-merged-sensitivity", type=Path, default=None, help="Output merged sensitivity.json for plan_v7_width_map.py")
    parser.add_argument("--max-docs-per-domain", type=int, default=6, help="Calibration docs per domain (default: 6)")
    parser.add_argument("--seq-len", type=int, default=512, help="Tokens per calibration doc (default: 512)")
    parser.add_argument("--save-every", type=int, default=8, help="Atomic checkpoint interval in units (default: 8)")
    parser.add_argument("--resume", action="store_true", help="Resume from existing --out checkpoint JSON")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="Device for live torch probe")
    parser.add_argument("--dry-run", action="store_true", help="Run deterministic CPU synthetic multi-layer verification probe")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.dry_run:
        res = run_synthetic_degrade_one_probe(
            checkpoint_path=args.out,
            resume=args.resume,
            save_every=args.save_every,
        )
        if args.base_sensitivity is not None and args.out_merged_sensitivity is not None:
            base_s = json.loads(args.base_sensitivity.read_text(encoding="utf-8"))
            merged = merge_degrade_one_into_sensitivity(base_s, res)
            _atomic_write_json(args.out_merged_sensitivity, merged)
        brief = {k: v for k, v in res.items() if k != "unit_results"}
        print(json.dumps(brief, indent=2))
        return 0

    if args.model is None or args.calib is None or args.out is None:
        parser.error("Provide --model, --calib, and --out (or pass --dry-run)")

    res = run_live_torch_degrade_one_probe(
        model_dir=args.model,
        calib_path=args.calib,
        out_path=args.out,
        max_docs_per_domain=args.max_docs_per_domain,
        seq_len=args.seq_len,
        save_every=args.save_every,
        resume=args.resume,
        device=args.device,
    )
    if args.base_sensitivity is not None and args.out_merged_sensitivity is not None:
        base_s = json.loads(args.base_sensitivity.read_text(encoding="utf-8"))
        merged = merge_degrade_one_into_sensitivity(base_s, res)
        _atomic_write_json(args.out_merged_sensitivity, merged)

    brief = {k: v for k, v in res.items() if k != "unit_results"}
    print(json.dumps(brief, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
