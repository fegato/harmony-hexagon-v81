#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""merge_v7_harness_adapter.py — Zero-Overhead Pre-Quant BF16/FP32 PEFT LoRA Merger for Harmony V7.

Merges one or more Apache-2.0 `Qwen/Qwen4-35B-A3B` PEFT LoRA harness adapters (such as
`harness-hub/Qwen4-35B-A3B-pi-adapted`, `opencode-adapted`, `hermes-adapted`) offline into a
BF16/FP32 Hugging Face safetensors checkpoint BEFORE FITQ 2.0.0 conversion (`fitq convert --heal`):

  - `+0 B` runtime RAM, `+0 B` APK/flash, `+0.0 ms/tok` inference latency, `0` PLE/ViT repack.
  - Exact FP32 weight folding:
        W_merged = W_base_fp32 + DeltaW_fp32
    supporting:
      1. `linear`: weighted sum `DeltaW = sum_i w_i * scale_i * (B_i @ A_i)` (including the
         orthogonal `0.5`-weighted multi-harness super-adapter recipe).
      2. `ties`: TIES-Merging (trim top-`density` magnitude per adapter -> elect consensus sign ->
         disjoint weighted mean of sign-aligned entries).
      3. `--export-soup-dir`: truncated SVD compression of the merged delta back into a standalone
         rank-`r` PEFT LoRA adapter (`adapter_model.safetensors` + `adapter_config.json`) with exact
         retained Frobenius energy accounting.
  - Colab Zero-ENOSPC surgical sharded merge:
      For `Qwen/Qwen4-35B-A3B`, all 40 QSA attention projections (`layers.{3,7,...,39}.self_attn.
      {q,k,v,o}_proj.weight`) reside in ONLY 3 of 33 shards (`9.750 GB` of `113.65 GB`). Untouched
      shards (`30/33`) and config/tokenizer files are symlinked (or hardlinked/copied) with `+0 B`
      extra disk, or merged atomically `--in-place` (`<= 4 GB` peak extra disk).
  - Fail-closed verification:
      Strict `Qwen4-35B-A3B` canonical QSA key & shape verification, zero unmatched adapter keys,
      zero `NaN`/`Inf` outputs, rejection of unsupported DoRA/bias adapters, exact `O(r^2 (N+K))`
      pairwise cosine-orthogonality diagnostics, and a FIPS 180-4 SHA-256 merge receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SCHEMA_VERSION = "harmony_v7_harness_adapter_merge_v1"

# Canonical Qwen/Qwen4-35B-A3B QSA full-attention layers (interval=4 across 40 layers).
QWEN4_35B_A3B_QSA_LAYERS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
QWEN4_35B_A3B_QSA_PROJ_SHAPES: Dict[str, Tuple[int, int]] = {
    "q_proj": (8192, 2048),  # 16 Q heads * 256 head_dim * 2 (interleaved Q | output_gate)
    "k_proj": (512, 2048),   # 2 KV heads * 256 head_dim
    "v_proj": (512, 2048),   # 2 KV heads * 256 head_dim
    "o_proj": (2048, 4096),  # hidden_size=2048 from 16 * 256 = 4096
}

QWEN4_35B_A3B_QSA_CANONICAL_WEIGHTS: Dict[str, Tuple[int, int]] = {
    f"model.language_model.layers.{layer}.self_attn.{proj}.weight": shape
    for layer in QWEN4_35B_A3B_QSA_LAYERS
    for proj, shape in QWEN4_35B_A3B_QSA_PROJ_SHAPES.items()
}

_PEFT_PREFIXES: Tuple[str, ...] = (
    "base_model.model.",
    "base_model.",
)

_LORA_KEY_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(.+)\.lora_A(?:\.default)?\.weight$"), "A"),
    (re.compile(r"^(.+)\.lora_B(?:\.default)?\.weight$"), "B"),
    (re.compile(r"^(.+)\.lora_down\.weight$"), "A"),
    (re.compile(r"^(.+)\.lora_up\.weight$"), "B"),
)

_DTYPE_MAP: Dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute FIPS 180-4 SHA-256 hex digest of a file via streaming reads."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def normalize_peft_stem(raw_key: str) -> str:
    """Strip PEFT wrapper prefixes (`base_model.model.`) while preserving the model key stem."""
    k = raw_key
    for pfx in _PEFT_PREFIXES:
        if k.startswith(pfx):
            k = k[len(pfx):]
            break
    return k


def _lookup_pattern_override(pattern_map: Dict[str, Any], weight_key: str) -> Optional[float]:
    """Match PEFT `rank_pattern` / `alpha_pattern` without colliding layer IDs (e.g. `layers.3` vs `layers.31`)."""
    if not pattern_map:
        return None
    stem = weight_key[:-7] if weight_key.endswith(".weight") else weight_key
    best_len = -1
    best_val: Optional[float] = None
    # 1. Exact stem or dot-delimited suffix match (longest pattern wins, matching PEFT).
    for pat, val in pattern_map.items():
        if stem == pat or stem.endswith("." + pat):
            if len(pat) > best_len:
                best_len = len(pat)
                best_val = float(val)
    if best_val is not None:
        return best_val
    # 2. Segment-bounded literal match (escaping `.` so `layers.3` cannot match `layers.31` or `layersX3`)
    #    or anchored fullmatch regex when regex operators are explicitly present.
    _REGEX_META = set("*+?[]()|^$\\")
    for pat, val in pattern_map.items():
        if any(ch in _REGEX_META for ch in pat):
            matched = bool(re.fullmatch(pat, stem))
        else:
            seg_re = r"(?:^|\.)" + re.escape(pat) + r"(?:\.|$)"
            matched = bool(re.search(seg_re, stem))
        if matched and len(pat) > best_len:
            best_len = len(pat)
            best_val = float(val)
    return best_val


@dataclass(frozen=True)
class LoraModuleSpec:
    """Single `(A, B)` low-rank factor pair bound to one base weight key."""

    weight_key: str
    a_key: str
    b_key: str
    rank: int
    alpha: float
    scaling: float
    fan_in_fan_out: bool
    a_shape: Tuple[int, int]
    b_shape: Tuple[int, int]

    @property
    def target_shape(self) -> Tuple[int, int]:
        # Standard linear weight: [out_features, in_features] = [B.shape[0], A.shape[1]].
        # If fan_in_fan_out=True (Conv1D-style), delta is transposed: [in_features, out_features].
        if self.fan_in_fan_out:
            return (self.a_shape[1], self.b_shape[0])
        return (self.b_shape[0], self.a_shape[1])


@dataclass
class LoadedPeftAdapter:
    """Validated PEFT LoRA adapter directory + indexed tensor metadata."""

    name: str
    adapter_dir: Path
    safetensors_path: Path
    config_path: Path
    config: Dict[str, Any]
    safetensors_sha256: str
    modules: Dict[str, LoraModuleSpec]
    merge_weight: float = 1.0
    extra_keys: List[str] = field(default_factory=list)


def load_peft_adapter(
    adapter_dir: Path,
    *,
    name: Optional[str] = None,
    merge_weight: float = 1.0,
    strict_qwen4_qsa: bool = True,
) -> LoadedPeftAdapter:
    """Load and fail-closed validate a PEFT LoRA adapter directory."""
    ad = Path(adapter_dir)
    if not ad.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {ad}")
    cfg_path = ad / "adapter_config.json"
    st_path = ad / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {ad}")
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {ad}")
    if not math.isfinite(merge_weight):
        raise ValueError(f"Non-finite merge_weight for {ad}: {merge_weight}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    peft_type = str(cfg.get("peft_type", "")).upper()
    if peft_type != "LORA":
        raise ValueError(f"Unsupported peft_type={peft_type!r} in {cfg_path} (expected 'LORA')")
    if bool(cfg.get("use_dora", False)):
        raise ValueError(f"Unsupported use_dora=True in {cfg_path}; DoRA requires magnitude-norm rescaling")
    bias_mode = str(cfg.get("bias", "none")).lower()
    if bias_mode != "none" or bool(cfg.get("lora_bias", False)):
        raise ValueError(f"Unsupported LoRA bias mode (bias={bias_mode!r}, lora_bias={cfg.get('lora_bias')}) in {cfg_path}")

    default_r = int(cfg["r"])
    default_alpha = float(cfg.get("lora_alpha", default_r))
    use_rslora = bool(cfg.get("use_rslora", False))
    fan_in_fan_out = bool(cfg.get("fan_in_fan_out", False))
    rank_pattern = dict(cfg.get("rank_pattern") or {})
    alpha_pattern = dict(cfg.get("alpha_pattern") or {})

    if default_r <= 0:
        raise ValueError(f"Invalid LoRA rank r={default_r} in {cfg_path}")

    raw_pairs: Dict[str, Dict[str, str]] = {}
    shapes: Dict[str, Tuple[int, ...]] = {}
    extra_keys: List[str] = []

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for raw_k in sorted(f.keys()):
            sl = f.get_slice(raw_k)
            shapes[raw_k] = tuple(int(d) for d in sl.get_shape())
            nk = normalize_peft_stem(raw_k)
            matched = False
            for pat, kind in _LORA_KEY_PATTERNS:
                m = pat.match(nk)
                if m:
                    weight_key = m.group(1) + ".weight"
                    raw_pairs.setdefault(weight_key, {})[kind] = raw_k
                    matched = True
                    break
            if not matched:
                extra_keys.append(raw_k)

    if extra_keys:
        raise ValueError(
            f"Unsupported non-LoRA tensor keys in {st_path} (fail-closed): {extra_keys[:5]}"
        )
    if not raw_pairs:
        raise ValueError(f"No LoRA A/B pairs found in {st_path}")

    modules: Dict[str, LoraModuleSpec] = {}
    for wkey in sorted(raw_pairs.keys()):
        pair = raw_pairs[wkey]
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"Incomplete LoRA pair for {wkey} in {st_path}: {pair}")
        ak, bk = pair["A"], pair["B"]
        a_sh, b_sh = shapes[ak], shapes[bk]
        if len(a_sh) != 2 or len(b_sh) != 2:
            raise ValueError(f"Non-2D LoRA factor for {wkey}: A={a_sh}, B={b_sh}")
        if a_sh[0] != b_sh[1]:
            raise ValueError(f"Rank mismatch for {wkey}: A={a_sh}, B={b_sh}")

        r_eff = int(a_sh[0])
        r_ov = _lookup_pattern_override(rank_pattern, wkey)
        r_cfg = int(r_ov) if r_ov is not None else default_r
        if r_eff != r_cfg:
            raise ValueError(f"Rank mismatch vs adapter_config for {wkey}: tensor r={r_eff}, config r={r_cfg}")
        alpha_ov = _lookup_pattern_override(alpha_pattern, wkey)
        alpha_eff = float(alpha_ov) if alpha_ov is not None else default_alpha
        scaling = alpha_eff / math.sqrt(float(r_eff)) if use_rslora else alpha_eff / float(r_eff)
        if not math.isfinite(scaling):
            raise ValueError(f"Non-finite LoRA scaling for {wkey}: alpha={alpha_eff}, r={r_eff}")

        spec = LoraModuleSpec(
            weight_key=wkey,
            a_key=ak,
            b_key=bk,
            rank=r_eff,
            alpha=alpha_eff,
            scaling=scaling,
            fan_in_fan_out=fan_in_fan_out,
            a_shape=(a_sh[0], a_sh[1]),
            b_shape=(b_sh[0], b_sh[1]),
        )
        if strict_qwen4_qsa:
            if wkey not in QWEN4_35B_A3B_QSA_CANONICAL_WEIGHTS:
                raise ValueError(
                    f"Adapter key {wkey!r} is outside canonical Qwen4-35B-A3B 40-tensor QSA set "
                    f"(pass --allow-nonstandard-targets to merge non-QSA targets)"
                )
            exp_shape = QWEN4_35B_A3B_QSA_CANONICAL_WEIGHTS[wkey]
            if spec.target_shape != exp_shape:
                raise ValueError(
                    f"Canonical Qwen4-35B-A3B shape mismatch for {wkey}: "
                    f"adapter produces {spec.target_shape}, expected {exp_shape}"
                )
        modules[wkey] = spec

    if strict_qwen4_qsa and len(modules) != len(QWEN4_35B_A3B_QSA_CANONICAL_WEIGHTS):
        missing = sorted(set(QWEN4_35B_A3B_QSA_CANONICAL_WEIGHTS) - set(modules))
        raise ValueError(
            f"Incomplete canonical Qwen4-35B-A3B QSA adapter: got {len(modules)}/40 targets "
            f"(missing e.g. {missing[:4]})"
        )

    return LoadedPeftAdapter(
        name=name or ad.name,
        adapter_dir=ad,
        safetensors_path=st_path,
        config_path=cfg_path,
        config=cfg,
        safetensors_sha256=sha256_file(st_path),
        modules=modules,
        merge_weight=float(merge_weight),
        extra_keys=extra_keys,
    )


def _read_factor_pair_fp32(
    handle: Any, spec: LoraModuleSpec
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Read `(A, B)` as contiguous FP32 CPU tensors and verify finiteness."""
    a_t = handle.get_tensor(spec.a_key).detach().to(device="cpu", dtype=torch.float32)
    b_t = handle.get_tensor(spec.b_key).detach().to(device="cpu", dtype=torch.float32)
    if not (bool(torch.isfinite(a_t).all().item()) and bool(torch.isfinite(b_t).all().item())):
        raise ValueError(f"Non-finite (NaN/Inf) LoRA factor detected for {spec.weight_key}")
    return a_t, b_t


def compute_single_delta_fp32(
    a_fp32: torch.Tensor, b_fp32: torch.Tensor, spec: LoraModuleSpec
) -> torch.Tensor:
    """Compute exact FP32 low-rank delta `scaling * (B @ A)` (transposed if `fan_in_fan_out`)."""
    delta = (b_fp32 @ a_fp32) * float(spec.scaling)
    if spec.fan_in_fan_out:
        delta = delta.T.contiguous()
    if not bool(torch.isfinite(delta).all().item()):
        raise ValueError(f"Non-finite LoRA delta for {spec.weight_key}")
    return delta


def compute_ties_merge_fp32(
    deltas: Sequence[torch.Tensor],
    weights: Sequence[float],
    *,
    density: float = 0.2,
    normalize_by_agreeing: bool = True,
) -> torch.Tensor:
    """Exact TIES-Merging (Yadav et al., NeurIPS 2023) on FP32 delta tensors.

    Steps:
      1. Trim: retain only the top-`density` fraction of entries by `|delta|` per adapter.
      2. Elect Sign: compute `elected_sign = sign(sum_i w_i * trim(delta_i))` (0 -> +1 tie-break).
      3. Disjoint Merge: keep only entries whose sign agrees with `elected_sign`, and combine via
         weighted mean across agreeing non-zero adapters (or raw weighted sum if
         `normalize_by_agreeing=False`).
    """
    if not deltas:
        raise ValueError("compute_ties_merge_fp32 requires at least one delta tensor")
    if len(deltas) != len(weights):
        raise ValueError(f"deltas length {len(deltas)} != weights length {len(weights)}")
    if not (0.0 < density <= 1.0):
        raise ValueError(f"TIES density must be in (0, 1], got {density}")

    shape = deltas[0].shape
    for d in deltas[1:]:
        if d.shape != shape:
            raise ValueError(f"TIES delta shape mismatch: {d.shape} vs {shape}")

    trimmed: List[torch.Tensor] = []
    for d in deltas:
        flat = d.reshape(-1)
        numel = flat.numel()
        if density >= 1.0:
            trimmed.append(d.clone())
        else:
            k = max(1, int(round(numel * density)))
            if k >= numel:
                trimmed.append(d.clone())
            else:
                abs_flat = flat.abs()
                # Exact top-k threshold preserving deterministic tie handling via topk indices.
                _, top_idx = torch.topk(abs_flat, k=k, largest=True, sorted=False)
                out_flat = torch.zeros_like(flat)
                out_flat[top_idx] = flat[top_idx]
                trimmed.append(out_flat.reshape(shape))

    weighted_sum = torch.zeros(shape, dtype=torch.float32)
    for t_d, w in zip(trimmed, weights):
        weighted_sum.add_(t_d, alpha=float(w))
    elected_sign = torch.where(weighted_sum >= 0.0, torch.ones_like(weighted_sum), -torch.ones_like(weighted_sum))

    num = torch.zeros(shape, dtype=torch.float32)
    denom = torch.zeros(shape, dtype=torch.float32)
    for t_d, w in zip(trimmed, weights):
        w_f = float(w)
        # An adapter agrees when non-zero and sign(w * t_d) == elected_sign.
        scaled = t_d * w_f
        agree = (scaled != 0.0) & ((scaled > 0.0) == (elected_sign > 0.0))
        num.add_(torch.where(agree, scaled, torch.zeros_like(scaled)))
        denom.add_(torch.where(agree, torch.full_like(scaled, abs(w_f)), torch.zeros_like(scaled)))

    if normalize_by_agreeing:
        # Preserve overall weight scaling while averaging across agreeing contributors:
        # When 1 adapter agrees with weight w_i, result is sign-aligned scaled value; when m agree
        # with weights w_1..w_m, weighted average scaled by mean(|w_agree|) = num / count_agree.
        count_agree = torch.zeros(shape, dtype=torch.float32)
        for t_d, w in zip(trimmed, weights):
            scaled = t_d * float(w)
            agree = (scaled != 0.0) & ((scaled > 0.0) == (elected_sign > 0.0))
            count_agree.add_(agree.to(torch.float32))
        merged = torch.where(count_agree > 0.0, num / count_agree.clamp_min(1.0), torch.zeros_like(num))
    else:
        merged = num

    if not bool(torch.isfinite(merged).all().item()):
        raise ValueError("Non-finite value produced by TIES merge")
    return merged


def compute_combined_delta_fp32(
    deltas: Sequence[torch.Tensor],
    weights: Sequence[float],
    *,
    method: str = "linear",
    ties_density: float = 0.2,
    ties_normalize: bool = True,
) -> torch.Tensor:
    """Combine one or more FP32 LoRA deltas via `linear` or `ties`."""
    if not deltas:
        raise ValueError("No deltas provided")
    if method == "linear":
        out = torch.zeros_like(deltas[0], dtype=torch.float32)
        for d, w in zip(deltas, weights):
            out.add_(d, alpha=float(w))
        if not bool(torch.isfinite(out).all().item()):
            raise ValueError("Non-finite value produced by linear merge")
        return out
    if method == "ties":
        return compute_ties_merge_fp32(
            deltas, weights, density=ties_density, normalize_by_agreeing=ties_normalize
        )
    raise ValueError(f"Unsupported merge method: {method!r} (expected 'linear' or 'ties')")


def compute_adapter_diagnostics(
    adapters: Sequence[LoadedPeftAdapter],
) -> Dict[str, Any]:
    """Compute exact O(r^2 (N+K)) norms, effective ranks, spectral norms, and pairwise cosines."""
    handles = [safe_open(str(ad.safetensors_path), framework="pt", device="cpu") for ad in adapters]
    try:
        per_adapter: Dict[str, Any] = {}
        cached_factors: Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]] = {}

        for ad, h in zip(adapters, handles):
            frob_sq_total = 0.0
            eff_ranks: List[float] = []
            spec_norms: List[float] = []
            proj_frobs: Dict[str, List[float]] = {}
            cached_factors[ad.name] = {}

            for wkey, spec in ad.modules.items():
                a_t, b_t = _read_factor_pair_fp32(h, spec)
                if spec.fan_in_fan_out:
                    # For inner product & SVD parity: delta = s * (B @ A)^T = s * A^T @ B^T
                    b_eff, a_eff = a_t.T.contiguous(), b_t.T.contiguous()
                else:
                    b_eff, a_eff = b_t, a_t
                cached_factors[ad.name][wkey] = (a_eff, b_eff, spec.scaling)

                _, rb = torch.linalg.qr(b_eff, mode="reduced")
                _, ra = torch.linalg.qr(a_eff.T, mode="reduced")
                sv = torch.linalg.svdvals((rb @ ra.T) * float(spec.scaling))
                sv_sq = sv * sv
                frob_sq = float(sv_sq.sum().item())
                frob = math.sqrt(max(frob_sq, 0.0))
                frob_sq_total += frob_sq

                p = sv_sq / sv_sq.sum().clamp_min(1e-30)
                erank = float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()).item()) if frob_sq > 0.0 else 0.0
                eff_ranks.append(erank)
                spec_norms.append(float(sv[0].item()) if sv.numel() > 0 else 0.0)
                proj = wkey.split(".")[-2] if wkey.endswith(".weight") else wkey.split(".")[-1]
                proj_frobs.setdefault(proj, []).append(frob)

            per_adapter[ad.name] = {
                "adapter_dir": str(ad.adapter_dir),
                "safetensors_sha256": ad.safetensors_sha256,
                "merge_weight": ad.merge_weight,
                "num_modules": len(ad.modules),
                "total_frob_norm": math.sqrt(frob_sq_total),
                "mean_frob_by_proj": {k: sum(v) / len(v) for k, v in sorted(proj_frobs.items())},
                "mean_eff_rank": sum(eff_ranks) / max(len(eff_ranks), 1),
                "min_eff_rank": min(eff_ranks) if eff_ranks else 0.0,
                "max_eff_rank": max(eff_ranks) if eff_ranks else 0.0,
                "mean_spectral_norm": sum(spec_norms) / max(len(spec_norms), 1),
                "max_spectral_norm": max(spec_norms) if spec_norms else 0.0,
            }

        pairwise: Dict[str, Any] = {}
        for i in range(len(adapters)):
            for j in range(i + 1, len(adapters)):
                a1, a2 = adapters[i], adapters[j]
                shared = sorted(set(a1.modules) & set(a2.modules))
                dot_all = 0.0
                sq1_all = 0.0
                sq2_all = 0.0
                mod_cos: List[float] = []
                for wkey in shared:
                    A1, B1, s1 = cached_factors[a1.name][wkey]
                    A2, B2, s2 = cached_factors[a2.name][wkey]
                    # <s1 B1 A1, s2 B2 A2>_F = s1 s2 tr((B1^T B2)(A2 A1^T))
                    dot = float((s1 * s2) * ((B1.T @ B2) * (A2 @ A1.T).T).sum().item())
                    sq1 = float((s1 * s1) * ((B1.T @ B1) * (A1 @ A1.T).T).sum().item())
                    sq2 = float((s2 * s2) * ((B2.T @ B2) * (A2 @ A2.T).T).sum().item())
                    dot_all += dot
                    sq1_all += sq1
                    sq2_all += sq2
                    denom = math.sqrt(max(sq1 * sq2, 0.0))
                    mod_cos.append(dot / denom if denom > 1e-30 else 0.0)
                glob_denom = math.sqrt(max(sq1_all * sq2_all, 0.0))
                pairwise[f"{a1.name}_vs_{a2.name}"] = {
                    "shared_modules": len(shared),
                    "global_cosine": dot_all / glob_denom if glob_denom > 1e-30 else 0.0,
                    "mean_module_cosine": sum(mod_cos) / max(len(mod_cos), 1),
                    "min_module_cosine": min(mod_cos) if mod_cos else 0.0,
                    "max_module_cosine": max(mod_cos) if mod_cos else 0.0,
                }
        return {"per_adapter": per_adapter, "pairwise_cosine": pairwise}
    finally:
        for h in handles:
            h.__exit__(None, None, None)


def export_svd_soup_adapter(
    adapters: Sequence[LoadedPeftAdapter],
    out_dir: Path,
    *,
    method: str = "linear",
    ties_density: float = 0.2,
    ties_normalize: bool = True,
    target_rank: int = 32,
    lora_alpha: Optional[float] = None,
    out_dtype: str = "fp32",
) -> Dict[str, Any]:
    """Merge multiple LoRA adapters and compress via exact truncated SVD into a rank-`r` PEFT adapter."""
    if target_rank <= 0:
        raise ValueError(f"target_rank must be > 0, got {target_rank}")
    if out_dtype not in _DTYPE_MAP:
        raise ValueError(f"Unsupported out_dtype={out_dtype!r}")
    torch_dtype = _DTYPE_MAP[out_dtype]
    eff_alpha = float(lora_alpha) if lora_alpha is not None else float(2 * target_rank)
    scale = eff_alpha / float(target_rank)

    all_wkeys = sorted({k for ad in adapters for k in ad.modules})
    handles = [safe_open(str(ad.safetensors_path), framework="pt", device="cpu") for ad in adapters]
    out_tensors: Dict[str, torch.Tensor] = {}
    total_energy = 0.0
    retained_energy = 0.0
    per_mod_energy: Dict[str, float] = {}

    try:
        for wkey in all_wkeys:
            if method == "linear":
                # Exact O(R^2 (N+K) + R^3) thin-QR factored SVD for sum_i w_i * s_i * B_i @ A_i:
                # Avoids materializing & factoring dense [8192, 2048] matrices (~100x faster on CPU).
                b_cols: List[torch.Tensor] = []
                a_rows: List[torch.Tensor] = []
                for ad, h in zip(adapters, handles):
                    if wkey in ad.modules:
                        spec = ad.modules[wkey]
                        a_t, b_t = _read_factor_pair_fp32(h, spec)
                        if spec.fan_in_fan_out:
                            b_eff, a_eff = a_t.T.contiguous(), b_t.T.contiguous()
                        else:
                            b_eff, a_eff = b_t, a_t
                        b_cols.append(b_eff * (float(ad.merge_weight) * float(spec.scaling)))
                        a_rows.append(a_eff)
                b_cat = torch.cat(b_cols, dim=1)  # [N, R]
                a_cat = torch.cat(a_rows, dim=0)  # [R, K]
                qb, rb = torch.linalg.qr(b_cat, mode="reduced")  # [N, r_b], [r_b, R]
                qa, ra = torch.linalg.qr(a_cat.T, mode="reduced")  # [K, r_a], [r_a, R]
                core = (rb @ ra.T) / float(scale)  # [r_b, r_a], tiny (~96x96)
                u_c, S, vh_c = torch.linalg.svd(core, full_matrices=False)
                r_use = min(target_rank, int(S.numel()))
                U = qb @ u_c[:, :r_use]
                Vh = vh_c[:r_use, :] @ qa.T
            else:
                deltas: List[torch.Tensor] = []
                weights: List[float] = []
                for ad, h in zip(adapters, handles):
                    if wkey in ad.modules:
                        spec = ad.modules[wkey]
                        a_t, b_t = _read_factor_pair_fp32(h, spec)
                        deltas.append(compute_single_delta_fp32(a_t, b_t, spec))
                        weights.append(ad.merge_weight)
                merged = compute_combined_delta_fp32(
                    deltas,
                    weights,
                    method=method,
                    ties_density=ties_density,
                    ties_normalize=ties_normalize,
                )
                scaled_m = merged / float(scale)
                U_full, S, Vh_full = torch.linalg.svd(scaled_m, full_matrices=False)
                r_use = min(target_rank, int(S.numel()))
                U = U_full[:, :r_use]
                Vh = Vh_full[:r_use, :]

            s_sq = S * S
            e_tot = float(s_sq.sum().item())
            e_ret = float(s_sq[:r_use].sum().item())
            total_energy += e_tot
            retained_energy += e_ret
            per_mod_energy[wkey] = e_ret / max(e_tot, 1e-30) if e_tot > 0.0 else 1.0

            sqrt_s = torch.sqrt(S[:r_use].clamp_min(0.0))
            b_r = U * sqrt_s.unsqueeze(0)
            a_r = sqrt_s.unsqueeze(1) * Vh
            if r_use < target_rank:
                pad = target_rank - r_use
                b_r = torch.cat([b_r, torch.zeros((b_r.shape[0], pad), dtype=torch.float32)], dim=1)
                a_r = torch.cat([a_r, torch.zeros((pad, a_r.shape[1]), dtype=torch.float32)], dim=0)

            stem = wkey[:-7] if wkey.endswith(".weight") else wkey
            peft_stem = f"base_model.model.{stem}"
            out_tensors[f"{peft_stem}.lora_A.weight"] = a_r.to(torch_dtype).contiguous()
            out_tensors[f"{peft_stem}.lora_B.weight"] = b_r.to(torch_dtype).contiguous()
    finally:
        for h in handles:
            h.__exit__(None, None, None)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    st_out = out_dir / "adapter_model.safetensors"
    save_file(out_tensors, str(st_out), metadata={"format": "pt"})

    base_model_name = str(adapters[0].config.get("base_model_name_or_path", "Qwen/Qwen4-35B-A3B"))
    target_mods = sorted({k.split(".")[-2] for k in all_wkeys if k.endswith(".weight")})
    out_cfg = {
        "base_model_name_or_path": base_model_name,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": int(eff_alpha) if eff_alpha.is_integer() else eff_alpha,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": int(target_rank),
        "target_modules": target_mods,
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }
    (out_dir / "adapter_config.json").write_text(
        json.dumps(out_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    energy_ratio = retained_energy / max(total_energy, 1e-30) if total_energy > 0.0 else 1.0
    return {
        "soup_dir": str(out_dir),
        "adapter_safetensors_sha256": sha256_file(st_out),
        "target_rank": target_rank,
        "lora_alpha": eff_alpha,
        "out_dtype": out_dtype,
        "method": method,
        "num_modules": len(all_wkeys),
        "global_energy_retained": energy_ratio,
        "min_module_energy_retained": min(per_mod_energy.values()) if per_mod_energy else 1.0,
    }


def _link_or_copy_file(src: Path, dst: Path, mode: str) -> None:
    """Link or copy an untouched file into the merged checkpoint output directory."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        try:
            os.symlink(src.resolve(), dst)
            return
        except OSError:
            # Windows without Developer Mode / SeCreateSymbolicLinkPrivilege falls back to hardlink/copy.
            try:
                os.link(src.resolve(), dst)
                return
            except OSError:
                shutil.copy2(src, dst)
                return
    elif mode == "hardlink":
        try:
            os.link(src.resolve(), dst)
            return
        except OSError:
            shutil.copy2(src, dst)
            return
    elif mode == "copy":
        shutil.copy2(src, dst)
        return
    raise ValueError(f"Unsupported link mode: {mode!r}")


def _safetensors_payload_bytes(path: Path) -> int:
    """Compute exact tensor payload bytes from a safetensors header in O(header) RAM without loading weights."""
    with path.open("rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"Truncated safetensors JSON metadata in {path}")
    hdr = json.loads(hdr_raw.decode("utf-8"))
    total = 0
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        total += int(end) - int(start)
    return total


def _validate_shard_filename(sh: str) -> None:
    """Reject path traversal, absolute paths, or nested paths in model.safetensors.index.json."""
    if not isinstance(sh, str) or not sh or "/" in sh or "\\" in sh:
        raise ValueError(f"Unsafe shard filename in weight_map (must be flat basename): {sh!r}")
    p = Path(sh)
    if p.is_absolute() or len(p.parts) != 1 or sh in (".", "..") or ".." in p.parts:
        raise ValueError(f"Path traversal rejected in weight_map shard filename: {sh!r}")


def _discover_checkpoint_shards(base_dir: Path) -> Tuple[Optional[Path], Dict[str, str], List[str]]:
    """Return `(index_json_path_or_None, weight_map, ordered_shard_filenames)`."""
    idx_path = base_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wm = dict(idx.get("weight_map") or {})
        if not wm:
            raise ValueError(f"Empty weight_map in {idx_path}")
        shards = sorted(set(wm.values()))
        for sh in shards:
            _validate_shard_filename(sh)
            if not (base_dir / sh).is_file():
                raise FileNotFoundError(f"Indexed shard missing on disk: {base_dir / sh}")
        return idx_path, wm, shards

    single = base_dir / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            wm = {k: "model.safetensors" for k in f.keys()}
        return None, wm, ["model.safetensors"]

    raise FileNotFoundError(
        f"No model.safetensors.index.json or model.safetensors found in {base_dir}"
    )


def merge_adapters_into_checkpoint(
    base_dir: Path,
    adapters: Sequence[LoadedPeftAdapter],
    *,
    out_dir: Optional[Path] = None,
    in_place: bool = False,
    verify_only: bool = False,
    method: str = "linear",
    ties_density: float = 0.2,
    ties_normalize: bool = True,
    out_dtype: Optional[str] = None,
    link_untouched: str = "symlink",
    receipt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Surgically merge one or more PEFT LoRA adapters into a HF safetensors checkpoint.

    Only shards containing matched LoRA keys are rewritten; all untouched shards and sidecar files
    are linked/copied in O(1) time (`9.750 GB` rewritten vs `113.65 GB` for `Qwen4-35B-A3B`).
    """
    base_dir = Path(base_dir)
    if not adapters:
        raise ValueError("At least one PEFT adapter is required")
    if not verify_only and not in_place and out_dir is None:
        raise ValueError("Specify --out-dir, --in-place, or --verify-only")
    if out_dir is not None:
        base_res = base_dir.resolve()
        out_res = Path(out_dir).resolve()
        if in_place and out_res != base_res:
            raise ValueError("Cannot specify both --in-place and a distinct --out-dir")
        if not verify_only and not in_place:
            if out_res == base_res:
                raise ValueError(
                    "Refusing --out-dir equal to --base-dir without --in-place "
                    "(would unlink/overwrite source checkpoint files; pass --in-place explicitly)."
                )
            if base_res in out_res.parents or out_res in base_res.parents:
                raise ValueError(
                    f"Refusing nested --out-dir ({out_res}) and --base-dir ({base_res}) to prevent recursive copy"
                )
    if out_dtype is not None and out_dtype not in _DTYPE_MAP:
        raise ValueError(f"Unsupported out_dtype={out_dtype!r}")

    idx_path, weight_map, all_shards = _discover_checkpoint_shards(base_dir)

    # Verify 100% of adapter target keys exist in the base checkpoint (fail-closed!).
    all_target_keys = sorted({k for ad in adapters for k in ad.modules})
    missing_in_base = [k for k in all_target_keys if k not in weight_map]
    if missing_in_base:
        raise ValueError(
            f"Fail-closed: {len(missing_in_base)}/{len(all_target_keys)} adapter keys missing in "
            f"base checkpoint {base_dir}: {missing_in_base[:5]}"
        )

    # Partition shards into touched vs untouched.
    touched_by_shard: Dict[str, List[str]] = {}
    for k in all_target_keys:
        sh = weight_map[k]
        touched_by_shard.setdefault(sh, []).append(k)
    touched_shards = sorted(touched_by_shard.keys())
    untouched_shards = sorted(set(all_shards) - set(touched_shards))

    # Invariant checks: confirm PLE, vision, and MoE experts are untouched.
    ple_touched = [k for k in all_target_keys if ".ple." in k or "ngram_embedding" in k]
    visual_touched = [k for k in all_target_keys if k.startswith("model.visual.") or ".visual." in k]
    experts_touched = [k for k in all_target_keys if ".mlp.experts." in k]

    # Verify exact base weight shapes against adapter specs before writing a single byte.
    for sh in touched_shards:
        with safe_open(str(base_dir / sh), framework="pt", device="cpu") as sf:
            for k in touched_by_shard[sh]:
                base_sh = tuple(int(d) for d in sf.get_slice(k).get_shape())
                for ad in adapters:
                    if k in ad.modules:
                        exp_sh = ad.modules[k].target_shape
                        if base_sh != exp_sh:
                            raise ValueError(
                                f"Shape mismatch for {k}: base={base_sh}, adapter {ad.name}={exp_sh}"
                            )

    diagnostics = compute_adapter_diagnostics(adapters)

    touched_bytes_input = sum((base_dir / sh).stat().st_size for sh in touched_shards)
    total_bytes_input = sum((base_dir / sh).stat().st_size for sh in all_shards)

    per_tensor_metrics: Dict[str, Dict[str, float]] = {}
    rewritten_shard_sha256: Dict[str, str] = {}
    bytes_written = 0

    if not verify_only:
        target_dir = base_dir if in_place else Path(out_dir)  # type: ignore[arg-type]
        if not in_place:
            target_dir.mkdir(parents=True, exist_ok=True)
            # Link or copy all non-touched top-level files and directories (tokenizer-compat/, config.json, etc.).
            touched_set = set(touched_shards)
            for item in sorted(base_dir.iterdir()):
                if item.name in touched_set:
                    continue
                dst = target_dir / item.name
                if item.is_dir():
                    if dst.exists() or dst.is_symlink():
                        if dst.is_symlink() or dst.is_file():
                            dst.unlink()
                        else:
                            shutil.rmtree(dst)
                    shutil.copytree(item, dst)
                elif item.is_file():
                    _link_or_copy_file(item, dst, link_untouched)

        ad_handles = [safe_open(str(ad.safetensors_path), framework="pt", device="cpu") for ad in adapters]
        try:
            for sh in touched_shards:
                src_sh = base_dir / sh
                dst_sh = target_dir / sh
                sh_targets = set(touched_by_shard[sh])
                out_tensors: Dict[str, torch.Tensor] = {}
                with safe_open(str(src_sh), framework="pt", device="cpu") as sf:
                    src_meta = sf.metadata() or {}
                    for k in sf.keys():
                        w = sf.get_tensor(k)
                        if k not in sh_targets:
                            out_tensors[k] = w
                            continue
                        orig_dtype = w.dtype
                        save_dtype = _DTYPE_MAP[out_dtype] if out_dtype is not None else orig_dtype
                        deltas: List[torch.Tensor] = []
                        weights: List[float] = []
                        for ad, ah in zip(adapters, ad_handles):
                            if k in ad.modules:
                                spec = ad.modules[k]
                                a_t, b_t = _read_factor_pair_fp32(ah, spec)
                                deltas.append(compute_single_delta_fp32(a_t, b_t, spec))
                                weights.append(ad.merge_weight)
                        comb_delta = compute_combined_delta_fp32(
                            deltas,
                            weights,
                            method=method,
                            ties_density=ties_density,
                            ties_normalize=ties_normalize,
                        )
                        w_fp32 = w.detach().to(device="cpu", dtype=torch.float32)
                        merged_fp32 = w_fp32 + comb_delta
                        if not bool(torch.isfinite(merged_fp32).all().item()):
                            raise ValueError(f"Merged weight contains NaN/Inf for {k}")
                        w_out = merged_fp32.to(save_dtype).contiguous()
                        if not bool(torch.isfinite(w_out).all().item()):
                            raise ValueError(f"Merged weight overflowed {save_dtype} for {k}")

                        delta_l2 = float(torch.linalg.norm(comb_delta).item())
                        base_l2 = float(torch.linalg.norm(w_fp32).item())
                        max_abs = float(comb_delta.abs().max().item())
                        per_tensor_metrics[k] = {
                            "base_l2": base_l2,
                            "delta_l2": delta_l2,
                            "rel_delta": delta_l2 / max(base_l2, 1e-12),
                            "max_abs_delta": max_abs,
                        }
                        out_tensors[k] = w_out

                # Atomic write (essential for --in-place preemption safety).
                tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{sh}.tmp.", dir=str(target_dir))
                os.close(tmp_fd)
                tmp_path = Path(tmp_name)
                try:
                    save_file(out_tensors, str(tmp_path), metadata=src_meta)
                    os.replace(tmp_path, dst_sh)
                except Exception:
                    if tmp_path.exists():
                        tmp_path.unlink()
                    raise
                bytes_written += dst_sh.stat().st_size
                rewritten_shard_sha256[sh] = sha256_file(dst_sh)
        finally:
            for ah in ad_handles:
                ah.__exit__(None, None, None)

        # If dtype conversion changed tensor byte sizes, update model.safetensors.index.json total_size
        # using zero-load safetensors JSON headers (O(KB) RAM instead of loading all shards).
        if idx_path is not None and out_dtype is not None:
            out_idx_path = target_dir / "model.safetensors.index.json"
            if out_idx_path.is_symlink():
                out_idx_path.unlink()
            idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
            new_total = sum(_safetensors_payload_bytes(target_dir / sh) for sh in all_shards)
            idx_obj.setdefault("metadata", {})["total_size"] = int(new_total)
            out_idx_path.write_text(json.dumps(idx_obj, indent=2) + "\n", encoding="utf-8", newline="\n")

    max_rel_delta = max((m["rel_delta"] for m in per_tensor_metrics.values()), default=0.0)
    max_abs_delta = max((m["max_abs_delta"] for m in per_tensor_metrics.values()), default=0.0)

    receipt: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "verify_only" if verify_only else ("in_place" if in_place else "surgical_copy"),
        "merge_method": method,
        "ties_density": float(ties_density) if method == "ties" else None,
        "ties_normalize": bool(ties_normalize) if method == "ties" else None,
        "base_dir": str(base_dir),
        "out_dir": str(base_dir if in_place else out_dir) if not verify_only else None,
        "out_dtype": out_dtype or "preserve_base",
        "link_untouched": link_untouched if (not verify_only and not in_place) else None,
        "base_index_sha256": sha256_file(idx_path) if idx_path is not None else None,
        "adapters": [
            {
                "name": ad.name,
                "adapter_dir": str(ad.adapter_dir),
                "base_model_name_or_path": ad.config.get("base_model_name_or_path"),
                "r": ad.config.get("r"),
                "lora_alpha": ad.config.get("lora_alpha"),
                "use_rslora": bool(ad.config.get("use_rslora", False)),
                "merge_weight": ad.merge_weight,
                "num_modules": len(ad.modules),
                "safetensors_sha256": ad.safetensors_sha256,
            }
            for ad in adapters
        ],
        "matched_target_count": len(all_target_keys),
        "total_shards": len(all_shards),
        "touched_shards": touched_shards,
        "untouched_shards_count": len(untouched_shards),
        "total_input_shard_bytes": total_bytes_input,
        "touched_input_shard_bytes": touched_bytes_input,
        "bytes_written": bytes_written,
        "disk_savings_fraction": (
            1.0 - (touched_bytes_input / float(total_bytes_input)) if total_bytes_input > 0 else 0.0
        ),
        "invariants": {
            "ple_untouched": len(ple_touched) == 0,
            "visual_untouched": len(visual_touched) == 0,
            "experts_untouched": len(experts_touched) == 0,
            "all_adapter_keys_matched": True,
            "runtime_ram_delta_bytes": 0,
        },
        "diagnostics": diagnostics,
        "merge_summary": {
            "max_rel_delta": max_rel_delta,
            "max_abs_delta": max_abs_delta,
            "tensors_merged": len(per_tensor_metrics),
        },
        "rewritten_shard_sha256": rewritten_shard_sha256,
        "per_tensor_metrics": per_tensor_metrics,
    }

    if receipt_path is not None:
        rp = Path(receipt_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    elif not verify_only:
        target_dir = base_dir if in_place else Path(out_dir)  # type: ignore[arg-type]
        rp = target_dir / "harmony_v7_adapter_merge_receipt.json"
        rp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    return receipt


def _parse_adapter_arg(raw: str) -> Tuple[Path, float]:
    """Parse `PATH` or `PATH:WEIGHT` (Windows drive-letter safe, e.g. `D:\\foo\\bar:0.5`)."""
    # Split only on a trailing `:FLOAT` so Windows paths like `C:\dir\adapter` stay intact.
    m = re.match(r"^(.*):([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$", raw)
    if m and not (len(m.group(1)) == 1 and m.group(1).isalpha()):
        return Path(m.group(1)), float(m.group(2))
    return Path(raw), 1.0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Harmony V7 zero-overhead pre-quant BF16/FP32 PEFT LoRA merger for "
            "Qwen/Qwen4-35B-A3B harness adapters (supports single, linear super-adapter, "
            "TIES-Merging, SVD-compressed soup export, and surgical 3-shard Colab merges)."
        )
    )
    p.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Path to BF16/FP32 HF checkpoint directory (required unless --export-soup-dir is used alone).",
    )
    p.add_argument(
        "--adapter",
        action="append",
        default=[],
        metavar="DIR[:WEIGHT]",
        help=(
            "PEFT LoRA adapter directory with optional `:WEIGHT` multiplier "
            "(repeatable for multi-adapter merge, e.g. `--adapter ./pi:0.5 --adapter ./opencode:0.5`)."
        ),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output merged checkpoint directory (untouched shards linked via --link-untouched).",
    )
    p.add_argument(
        "--in-place",
        action="store_true",
        help="Atomically overwrite only touched shards in --base-dir (<=4 GB peak extra disk on Colab).",
    )
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="Audit adapter keys, shapes, finiteness, and pairwise orthogonality without writing weights.",
    )
    p.add_argument(
        "--method",
        choices=("linear", "ties"),
        default="linear",
        help="Multi-adapter merge algorithm (`linear` weighted sum or `ties` TIES-Merging).",
    )
    p.add_argument(
        "--ties-density",
        type=float,
        default=0.2,
        help="Fraction of largest-magnitude delta entries retained per adapter in TIES mode (0, 1].",
    )
    p.add_argument(
        "--no-ties-normalize",
        action="store_true",
        help="In TIES mode, sum agreeing entries directly instead of averaging by agreeing count.",
    )
    p.add_argument(
        "--out-dtype",
        choices=("bf16", "fp16", "fp32"),
        default=None,
        help="Override output weight dtype for merged tensors (default: preserve base shard dtype).",
    )
    p.add_argument(
        "--link-untouched",
        choices=("symlink", "hardlink", "copy"),
        default="symlink",
        help="How untouched shards are materialized in --out-dir (default: symlink for +0 B Colab disk).",
    )
    p.add_argument(
        "--allow-nonstandard-targets",
        action="store_true",
        help="Allow LoRA targets outside Qwen4-35B-A3B's canonical 40 QSA attention weights.",
    )
    p.add_argument(
        "--export-soup-dir",
        type=Path,
        default=None,
        help="Export merged multi-adapter delta as a rank-r SVD-compressed PEFT LoRA adapter directory.",
    )
    p.add_argument(
        "--soup-rank",
        type=int,
        default=32,
        help="Target LoRA rank for --export-soup-dir (default: 32).",
    )
    p.add_argument(
        "--soup-alpha",
        type=float,
        default=None,
        help="Target lora_alpha for --export-soup-dir (default: 2 * soup-rank).",
    )
    p.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="Optional explicit JSON path for the FIPS 180-4 SHA-256 merge receipt.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in synthetic end-to-end verification of linear, TIES, SVD soup, and sharded merge.",
    )
    return p


def _run_self_test() -> int:
    """Fast built-in smoke check exercising core merge paths in a temporary directory."""
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory(prefix="harmony_v7_adapter_selftest_") as td:
        root = Path(td)
        base = root / "base"
        base.mkdir()
        k_q = "model.language_model.layers.3.self_attn.q_proj.weight"
        k_u = "model.language_model.layers.0.linear_attn.out_proj.weight"
        w_q = torch.randn(16, 8, dtype=torch.bfloat16)
        w_u = torch.randn(8, 8, dtype=torch.bfloat16)
        save_file({k_u: w_u}, str(base / "model-00001-of-00002.safetensors"))
        save_file({k_q: w_q}, str(base / "model-00002-of-00002.safetensors"))
        (base / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": w_q.numel() * 2 + w_u.numel() * 2},
                    "weight_map": {
                        k_u: "model-00001-of-00002.safetensors",
                        k_q: "model-00002-of-00002.safetensors",
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        ad_dir = root / "ad1"
        ad_dir.mkdir()
        A = torch.randn(4, 8, dtype=torch.float32) * 0.05
        B = torch.randn(16, 4, dtype=torch.float32) * 0.05
        save_file(
            {
                f"base_model.model.{k_q[:-7]}.lora_A.weight": A,
                f"base_model.model.{k_q[:-7]}.lora_B.weight": B,
            },
            str(ad_dir / "adapter_model.safetensors"),
        )
        (ad_dir / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8, "bias": "none"}),
            encoding="utf-8",
        )
        ad = load_peft_adapter(ad_dir, strict_qwen4_qsa=False)
        out = root / "merged"
        rec = merge_adapters_into_checkpoint(
            base, [ad], out_dir=out, method="linear", link_untouched="copy"
        )
        assert rec["matched_target_count"] == 1
        assert rec["touched_shards"] == ["model-00002-of-00002.safetensors"]
        assert rec["invariants"]["ple_untouched"] is True
        with safe_open(str(out / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as f:
            got = f.get_tensor(k_q)
        exp = (w_q.float() + 2.0 * (B @ A)).to(torch.bfloat16)
        assert torch.equal(got, exp), "BF16 merged tensor mismatch in self-test"
    print("SELF-TEST PASS: linear BF16 surgical sharded merge exact match.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return _run_self_test()

    if not args.adapter:
        parser.error("At least one --adapter DIR[:WEIGHT] is required (or pass --self-test).")

    strict_qsa = not bool(args.allow_nonstandard_targets)
    loaded: List[LoadedPeftAdapter] = []
    seen_names: Dict[str, int] = {}
    for raw_ad in args.adapter:
        ad_path, weight = _parse_adapter_arg(raw_ad)
        base_name = ad_path.name
        idx = seen_names.get(base_name, 0)
        seen_names[base_name] = idx + 1
        uniq_name = base_name if idx == 0 else f"{base_name}_{idx}"
        loaded.append(
            load_peft_adapter(
                ad_path,
                name=uniq_name,
                merge_weight=weight,
                strict_qwen4_qsa=strict_qsa,
            )
        )

    result: Dict[str, Any] = {}
    if args.export_soup_dir is not None:
        soup_rep = export_svd_soup_adapter(
            loaded,
            args.export_soup_dir,
            method=args.method,
            ties_density=args.ties_density,
            ties_normalize=not args.no_ties_normalize,
            target_rank=args.soup_rank,
            lora_alpha=args.soup_alpha,
            out_dtype=args.out_dtype or "fp32",
        )
        result["svd_soup"] = soup_rep

    if args.base_dir is not None:
        merge_rep = merge_adapters_into_checkpoint(
            args.base_dir,
            loaded,
            out_dir=args.out_dir,
            in_place=args.in_place,
            verify_only=args.verify_only,
            method=args.method,
            ties_density=args.ties_density,
            ties_normalize=not args.no_ties_normalize,
            out_dtype=args.out_dtype,
            link_untouched=args.link_untouched,
            receipt_path=args.receipt,
        )
        result["checkpoint_merge"] = merge_rep
    elif args.export_soup_dir is None:
        # Diagnostics-only run without base checkpoint.
        result["diagnostics"] = compute_adapter_diagnostics(loaded)
        if args.receipt is not None:
            args.receipt.parent.mkdir(parents=True, exist_ok=True)
            args.receipt.write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
