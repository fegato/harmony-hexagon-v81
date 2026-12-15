#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""measure_image_quant_ceiling.py — Rule-1 Real-Data Maximum-Quality Image Quantization Ceiling Gate.

Evaluates Harmony Hexagon v81/v79 hardware-native quantization tiers (`Q8_G64`, `W6_G64`,
`W4_G64 + FWHT-64`, exact `include/q4_format.h` TILE32 `G=64` + `scale_exp_bias=+7`) on
100% commercial / Play-Store-legal Apache-2.0 mobile image models BEFORE authoring any
Hexagon image ASM kernels:
  - Primary unified T2I + Multi-Ref Edit: `black-forest-labs/FLUX.2-klein-4B`
      * DiT (`3.876B`, 5 dual + 20 single, `h=3072`), TE (`Qwen3-4B`, `4.022B`),
        VAE (`AutoencoderKLFlux2`, `168 MB`) + optional `FLUX.2-small-decoder` (`110 MB`)
      * 4 steps, `CFG=1.0`, `12` T2I prompts + `4` single-reference Edit prompts
  - Optional T2I Add-On: `Tongyi-MAI/Z-Image-Turbo`
      * DiT (`6.155B`, 30 single + 4 refiner, `dim=3840`), TE (`Qwen3-4B`), FLUX VAE
      * 8 NFEs, `CFG=0.0`, `12` T2I prompts

Hardware-Specific Protection Rules (extrapolated from Unsloth / BFL / Comfy-Org / LiteRT audits):
  1. ALL global boundary & modulation tensors (`img_in`, `txt_in`, `x_embedder`, `t_embedder`,
     `cap_embedder`, `time_in`, `time_text_embed`, `*modulation*`, `final_layer`, `proj_out`,
     `norm_out`, plus any non-TILE32-aligned or `< 64K`-param linear) stay strictly `BF16`!
  2. AdaLN modulation & residual accumulation remain strictly `FP32` (prevents FP16 NaN).
  3. Sensitive block projections (`to_v`, `to_out`, `add_v_proj`, `to_add_out`, `adaLN`,
     `context_refiner`, `noise_refiner`, first block `0`) stay `Q8_G64` in `Q-High` & `Q-Hadamard`.

Maximum-Quality Pass Bar (#1019):
  - `LPIPS (AlexNet) <= 0.03` vs exact BF16 ground truth
  - `PSNR >= 34.0 dB` vs exact BF16 ground truth
  - `SSIM >= 0.96` vs exact BF16 ground truth
  - Sequential `peak_stage_ram_gb <= 5.2 GB` (fits 12 GB Android phones cleanly!)

Usage (Colab A100 80 GB):
  # Primary Apache-2.0 unified T2I + Edit ceiling check (FLUX.2-klein-4B + small-decoder check):
  python3 hw_quant/image/measure_image_quant_ceiling.py \\
      --model black-forest-labs/FLUX.2-klein-4B \\
      --small-decoder black-forest-labs/FLUX.2-small-decoder \\
      --resolutions 512,1024 \\
      --out-dir /content/v5a/image_ceiling_flux2_klein4b

  # Optional T2I add-on ceiling check (Z-Image-Turbo):
  python3 hw_quant/image/measure_image_quant_ceiling.py \\
      --model Tongyi-MAI/Z-Image-Turbo \\
      --resolutions 512,1024 \\
      --out-dir /content/v5a/image_ceiling_z_image_turbo

  # Self-contained unit-test dry run (UNIT-TEST ONLY — NEVER performance justification!):
  python3 hw_quant/image/measure_image_quant_ceiling.py --dry-run
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import inspect
import json
import math
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from PIL import Image, ImageDraw
except Exception:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]


# =============================================================================
# 1. Exact Harmony Hexagon v81/v79 TILE32 Constants & #1019 Pass Bars
# =============================================================================

Q4_GROUP_SIZE = 64
Q4_TILE32_EXP_BIAS = 7                       # Diamond-v2 canonical scale shift (2^7 = 128x)
Q4_FWHT_SIGN_LO = 0xD2A96C53B4E1782D         # Canonical Harmony FWHT-64 sign bitmask
FP16_MIN_NORMAL = float(2.0 ** -14)          # 6.103515625e-5 (subnormal-free scale audit)
FP16_MAX_NORMAL = 65504.0

# Exact TILE32 packed bits-per-weight (including FP16 per-group-64 scales, zero padding loss)
BPW_BY_FMT: Dict[str, float] = {
    "BF16": 16.00,
    "FP32": 32.00,
    "Q8_G64": 8.25,                          # 8b weight + 16b/64 scale
    "W6_G64": 6.25,                          # 6b weight + 16b/64 scale
    "W4_G64": 4.25,                          # 4b weight + 16b/64 scale
    "W4_FWHT": 4.25,                         # 4b FWHT-64 rotated weight + 16b/64 scale
}

# Exact #1019 Maximum-Quality Pass Bar (near-lossless vs BF16, fits 12 GB Android!)
PASS_BAR_MAX_LPIPS = 0.03
PASS_BAR_MIN_PSNR_DB = 34.0
PASS_BAR_MIN_SSIM = 0.96
PASS_BAR_MAX_PEAK_STAGE_RAM_GB = 5.20

# Sequential stage runtime / activation / KV overhead budgets (Rule #2 accounting, #1005)
STAGE_OVERHEAD_GB: Dict[str, float] = {
    "stage1_te": 0.55,                       # Qwen3-4B KV + activations + runtime scratch
    "stage2_dit_t2i": 0.65,                  # Tiled activations + static prefix KV (T2I)
    "stage2_dit_edit": 0.95,                 # Tiled activations + 1-ref INT8 KV (Edit)
    "stage3_vae": 0.55,                      # Tiled 256x256 FP32-accum VAE scratch
}

# Hardware-native tier definitions
TIER_SPECS: Dict[str, Dict[str, str]] = {
    "q_max_w8_te8": {
        "label": "Q-Max (DiT W8_G64 + TE W8_G64)",
        "dit_base": "Q8_G64",
        "dit_sens": "Q8_G64",
        "te_base": "Q8_G64",
        "te_sens": "Q8_G64",
    },
    "q_max_w8_te6": {
        "label": "Q-Max-12G (DiT W8_G64 + TE W6_G64/Q8)",
        "dit_base": "Q8_G64",
        "dit_sens": "Q8_G64",
        "te_base": "W6_G64",
        "te_sens": "Q8_G64",
    },
    "q_high_w6_te6": {
        "label": "Q-High (DiT W6_G64/Q8 + TE W6_G64/Q8)",
        "dit_base": "W6_G64",
        "dit_sens": "Q8_G64",
        "te_base": "W6_G64",
        "te_sens": "Q8_G64",
    },
    "q_hadamard_w4_te6": {
        "label": "Q-Hadamard (DiT W4_FWHT/Q8 + TE W6_G64/Q8)",
        "dit_base": "W4_FWHT",
        "dit_sens": "Q8_G64",
        "te_base": "W6_G64",
        "te_sens": "Q8_G64",
    },
}

DEFAULT_TIER_ORDER: Tuple[str, ...] = (
    "q_max_w8_te8",
    "q_max_w8_te6",
    "q_high_w6_te6",
    "q_hadamard_w4_te6",
)


# =============================================================================
# 2. Curated 12-Prompt T2I Benchmark + 4 Single-Ref Edit Prompts (Real Eval)
# =============================================================================

@dataclasses.dataclass(frozen=True)
class EvalPrompt:
    prompt_id: str
    category: str
    prompt: str


CURATED_T2I_PROMPTS: Tuple[EvalPrompt, ...] = (
    # 1. Photorealistic Portraits (skin micro-texture, natural eyes, studio & golden-hour)
    EvalPrompt(
        "p01_portrait_golden",
        "portrait",
        "Close-up editorial portrait of an elderly craftsman in a sunlit workshop, natural skin pores and fine wrinkles, "
        "sharp catchlights in brown eyes, linen shirt texture, shallow depth of field, 85mm lens, natural warm golden hour light.",
    ),
    EvalPrompt(
        "p02_portrait_studio",
        "portrait",
        "Medium studio portrait of a young female aerospace engineer holding a brushed aluminum satellite sensor, crisp fabric weave, "
        "subtle rim lighting against a soft slate-gray backdrop, true-to-life skin tones, high-resolution documentary photography.",
    ),
    # 2. Riyadh / Saudi Architectural & Cultural Scenes
    EvalPrompt(
        "p03_riyadh_diriyah",
        "saudi_culture",
        "Wide architectural photograph of Historic Diriyah At-Turaif mud-brick palaces in Riyadh at sunset, intricate Najdi triangular "
        "wall carvings, date palms silhouetted against a warm amber and violet desert sky, realistic stone courtyard shadows.",
    ),
    EvalPrompt(
        "p04_saudi_coffee",
        "saudi_culture",
        "Overhead photorealistic still life of a gleaming brass Saudi dallah coffee pot pouring golden spiced Arabic coffee into a "
        "decorated ceramic finjan cup, beside Medjool dates on a woven Sadu textile mat, warm afternoon window light in Riyadh.",
    ),
    # 3. Crisp English Signage & Typography
    EvalPrompt(
        "p05_signage_cafe",
        "typography",
        "Front-facing photograph of a cozy artisan coffee shop wooden signboard reading 'ROAST & BLOOM' in crisp cream serif letters "
        "and a smaller chalkboard underneath reading 'ESPRESSO 4.50 - MATCHA 5.00', clean legible lettering, natural morning daylight.",
    ),
    EvalPrompt(
        "p06_signage_book",
        "typography",
        "Studio product photo of a minimalist hardcover book resting on a travertine stone table, navy linen cover with clean gold "
        "embossed title 'SILICON ARCHITECTS' centered on top and '2026 EDITION' at the bottom, sharp paper edges, soft side light.",
    ),
    # 4. Complex Multi-Object Spatial Scenes
    EvalPrompt(
        "p07_spatial_desk",
        "multi_object",
        "Organized oak architect desk photographed at a 35-degree angle: a silver laptop on the left displaying a wireframe blueprint, "
        "a matte emerald ceramic mug in the center, three brass drafting compasses and a terracotta notebook stacked neatly on the right.",
    ),
    EvalPrompt(
        "p08_spatial_market",
        "multi_object",
        "Lively Mediterranean harbor promenade at late afternoon, stacked crates of bright oranges and green olives under striped canvas "
        "awnings in the foreground, white fishing boats moored in calm turquoise water midground, limestone lighthouse in the distance.",
    ),
    # 5. Macro Textures & Materials
    EvalPrompt(
        "p09_macro_watch",
        "macro_texture",
        "Extreme macro product photograph of a mechanical skeleton wristwatch, fine circular Geneva stripes on brushed titanium bridges, "
        "blued steel screws, ruby jewel bearings, sapphire crystal edge glint, razor-sharp metal grain.",
    ),
    EvalPrompt(
        "p10_macro_leaf",
        "macro_texture",
        "Ultra-detailed macro photograph of crystal-clear morning dew droplets clinging to the fine veins of a velvety emerald fern leaf, "
        "refractives miniature forest highlights inside each droplet, soft bokeh woodland background.",
    ),
    # 6. Lighting, Glass & Reflections
    EvalPrompt(
        "p11_lighting_rain",
        "lighting_reflection",
        "Cinematic night photograph of a rain-slicked Tokyo side street after a storm, wet asphalt reflecting crisp warm paper lanterns "
        "and cool cyan shop windows, translucent vinyl umbrella in the foreground, realistic specular highlights, zero oversaturation.",
    ),
    EvalPrompt(
        "p12_lighting_prism",
        "lighting_reflection",
        "Clean studio still life of a precision optical glass triangular prism resting on polished white Carrara marble, a direct beam "
        "of sunlight splitting into a crisp smooth spectral rainbow caustic across the veined stone surface.",
    ),
)


@dataclasses.dataclass(frozen=True)
class EditPrompt:
    edit_id: str
    source_prompt_id: str
    category: str
    instruction: str


CURATED_EDIT_PROMPTS: Tuple[EditPrompt, ...] = (
    EditPrompt(
        "e01_diriyah_twilight",
        "p03_riyadh_diriyah",
        "edit_lighting",
        "Transform the scene from sunset into crisp twilight blue hour with warm glowing architectural uplights along the mud-brick walls, "
        "preserving every building edge, palm tree, and camera perspective exactly.",
    ),
    EditPrompt(
        "e02_coffee_copper",
        "p04_saudi_coffee",
        "edit_object_material",
        "Change the ceramic finjan cup into an ornate hammered copper cup while keeping the brass dallah, dates, woven Sadu mat, "
        "and lighting direction completely unchanged.",
    ),
    EditPrompt(
        "e03_sign_text",
        "p05_signage_cafe",
        "edit_typography",
        "Change the top wooden signboard text to read 'HARMONY STUDIO' in crisp warm gold serif letters while preserving the wood grain, "
        "lower chalkboard, and storefront lighting identically.",
    ),
    EditPrompt(
        "e04_desk_night_lamp",
        "p07_spatial_desk",
        "edit_relight",
        "Shift the room to evening with a warm brass desk lamp illuminating the right side of the oak desk and subtle cool monitor glow "
        "on the left, preserving every object position and color.",
    ),
)


# =============================================================================
# 3. Exact Harmony Hexagon Quantizers (`Q8_G64`, `W6_G64`, `W4_G64 + FWHT-64`)
# =============================================================================

def _make_hadamard64() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < 64:
        h = np.block([[h, h], [h, -h]])
    return h * np.float32(0.125)


_H64_NP = _make_hadamard64()
_S64_NP = np.array(
    [-1.0 if ((Q4_FWHT_SIGN_LO >> i) & 1) else 1.0 for i in range(64)],
    dtype=np.float32,
)
_H64_CACHE: Dict[str, torch.Tensor] = {}
_S64_CACHE: Dict[str, torch.Tensor] = {}


def _get_h64_s64(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = str(device)
    if key not in _H64_CACHE:
        _H64_CACHE[key] = torch.from_numpy(_H64_NP).to(device=device, dtype=torch.float32)
        _S64_CACHE[key] = torch.from_numpy(_S64_NP).to(device=device, dtype=torch.float32)
    return _H64_CACHE[key], _S64_CACHE[key]


def _quantize_fp16_scale_bias7(raw_scale: torch.Tensor, amax: torch.Tensor) -> torch.Tensor:
    """Apply exact Harmony Diamond-v2 `scale_exp_bias=+7` FP16 scale quantization (subnormal-free)."""
    shift = float(2 ** Q4_TILE32_EXP_BIAS)
    inv_sh = 1.0 / shift
    sh = (raw_scale * shift).clamp(max=FP16_MAX_NORMAL).to(torch.float16)
    tiny_nz = (amax > 0.0) & (sh.float() < FP16_MIN_NORMAL)
    if bool(tiny_nz.any().item()):
        sh = torch.where(tiny_nz, torch.tensor(FP16_MIN_NORMAL, dtype=torch.float16, device=raw_scale.device), sh)
    return sh.float() * inv_sh


def fake_quant_q8_g64(w: torch.Tensor, *, chunk_rows: int = 4096) -> torch.Tensor:
    """Bit-exact Harmony `Q4_QT_HVX_Q8_G64` (`q in [-127, 127]`, `G=64`, `exp_bias=+7`) fake quantizer."""
    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    assert n_cols % Q4_GROUP_SIZE == 0, f"Q8_G64 requires K % 64 == 0, got K={n_cols}"
    ng = n_cols // Q4_GROUP_SIZE
    out = torch.empty_like(w, dtype=torch.float32)
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        x = w[r0:r1].float().reshape(-1, ng, Q4_GROUP_SIZE)
        amax = x.abs().amax(dim=2)
        sc = _quantize_fp16_scale_bias7(amax / 127.0, amax)
        inv_sc = torch.where(sc > 0.0, 1.0 / sc.clamp_min(1e-30), torch.zeros_like(sc))
        q = torch.round(x * inv_sc.unsqueeze(-1)).clamp(-127.0, 127.0)
        out[r0:r1] = (q * sc.unsqueeze(-1)).reshape(r1 - r0, n_cols)
    return out


def fake_quant_w6_g64(w: torch.Tensor, *, chunk_rows: int = 4096) -> torch.Tensor:
    """Bit-exact Harmony `Q4_QT_HVX_W6_G64` (`2*q - 63`, `q in [0, 63]`, `G=64`, `exp_bias=+7`) fake quantizer."""
    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    assert n_cols % Q4_GROUP_SIZE == 0, f"W6_G64 requires K % 64 == 0, got K={n_cols}"
    ng = n_cols // Q4_GROUP_SIZE
    out = torch.empty_like(w, dtype=torch.float32)
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        x = w[r0:r1].float().reshape(-1, ng, Q4_GROUP_SIZE)
        amax = x.abs().amax(dim=2)
        sc = _quantize_fp16_scale_bias7(amax / 63.0, amax)
        inv_sc = torch.where(sc > 0.0, 1.0 / sc.clamp_min(1e-30), torch.zeros_like(sc))
        q = torch.round((x * inv_sc.unsqueeze(-1) + 63.0) * 0.5).clamp(0.0, 63.0)
        out[r0:r1] = ((2.0 * q - 63.0) * sc.unsqueeze(-1)).reshape(r1 - r0, n_cols)
    return out


def fake_quant_w4_g64(
    w: torch.Tensor,
    *,
    use_fwht: bool = True,
    use_signs: bool = True,
    chunk_rows: int = 4096,
) -> torch.Tensor:
    """Bit-exact Harmony `Q4_QT_HVX_W4_G64` (`2*q - 15`, `q in [0, 15]`, `G=64`, `exp_bias=+7`) + FWHT-64.

    Because `M = D H_64 / 8` is strictly orthogonal (`M M^T = I`), rotating weights by `M`,
    quantizing, and inverse-rotating by `M^T` produces the exact effective weight matrix
    matching runtime activation rotation `(x M) @ Q(W M)^T`!
    """
    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    assert n_cols % Q4_GROUP_SIZE == 0, f"W4_G64 requires K % 64 == 0, got K={n_cols}"
    ng = n_cols // Q4_GROUP_SIZE
    h64, s64 = _get_h64_s64(w.device)
    out = torch.empty_like(w, dtype=torch.float32)
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        x = w[r0:r1].float().reshape(-1, ng, Q4_GROUP_SIZE)
        if use_fwht:
            w_rot = (x * s64) @ h64 if use_signs else (x @ h64)
        else:
            w_rot = x
        amax = w_rot.abs().amax(dim=2)
        sc = _quantize_fp16_scale_bias7(amax / 15.0, amax)
        inv_sc = torch.where(sc > 0.0, 1.0 / sc.clamp_min(1e-30), torch.zeros_like(sc))
        q = torch.round((w_rot * inv_sc.unsqueeze(-1) + 15.0) * 0.5).clamp(0.0, 15.0)
        dq_rot = (2.0 * q - 15.0) * sc.unsqueeze(-1)
        if use_fwht:
            dq = (dq_rot @ h64) * s64 if use_signs else (dq_rot @ h64)
        else:
            dq = dq_rot
        out[r0:r1] = dq.reshape(r1 - r0, n_cols)
    return out


def fake_quant_matrix(w: torch.Tensor, fmt: str) -> torch.Tensor:
    if fmt == "BF16":
        return w.to(torch.bfloat16).float()
    if fmt == "Q8_G64":
        return fake_quant_q8_g64(w)
    if fmt == "W6_G64":
        return fake_quant_w6_g64(w)
    if fmt == "W4_G64":
        return fake_quant_w4_g64(w, use_fwht=False, use_signs=False)
    if fmt == "W4_FWHT":
        return fake_quant_w4_g64(w, use_fwht=True, use_signs=True)
    raise ValueError(f"Unsupported format: {fmt!r}")


# =============================================================================
# 4. Per-Tensor Protection Rules (FLUX.2-klein-4B, Z-Image-Turbo, Qwen3-4B)
# =============================================================================

# Global boundary & modulation tensors pinned strictly to BF16 (#1015 / #1018 / #1019)
_BOUNDARY_BF16_RE = re.compile(
    r"(^|\.)("
    r"img_in|txt_in|x_embedder|t_embedder|cap_embedder|time_in|time_text_embed|time_guidance_embed|"
    r"context_embedder|timestep_embedder|pos_embed|patch_embed|"
    r"double_stream_modulation\w*|single_stream_modulation\w*|modulation|"
    r"final_layer|proj_out|norm_out|norm_final|lm_head|embed_tokens"
    r")(\.|$)",
    re.IGNORECASE,
)

# Sensitive block projections protected at Q8_G64 in Q-High & Q-Hadamard tiers (#1015)
_SENSITIVE_Q8_RE = re.compile(
    r"(^|\.)("
    r"to_v|to_out|add_v_proj|to_add_out|v_proj|o_proj|"
    r"adaLN_modulation|adaln|img_mod|txt_mod|"
    r"context_refiner|noise_refiner|"
    r"(double_blocks|single_blocks|transformer_blocks|layers)\.0"
    r")(\.|$)",
    re.IGNORECASE,
)

# AdaLN / modulation modules whose forward compute must stay FP32 (#1015 LiteRT NaN guard)
_ADALN_FP32_RE = re.compile(r"(modulation|adaLN|adaln|norm_out|final_layer)", re.IGNORECASE)


def classify_linear_tensor(
    module_name: str,
    weight_shape: Tuple[int, int],
    *,
    role: str,                 # "dit" or "te"
    base_fmt: str,
    sens_fmt: str,
) -> Tuple[str, str]:
    """Return `(quant_fmt, reason)` for a 2D `nn.Linear` module under a Harmony image tier."""
    n_out, n_in = int(weight_shape[0]), int(weight_shape[1])
    if n_in % Q4_GROUP_SIZE != 0 or n_out % 32 != 0:
        return "BF16", "unaligned_tile32"
    if (n_out * n_in) < 65536:
        return "BF16", "small_tensor_lt64k"
    if _BOUNDARY_BF16_RE.search(module_name):
        return "BF16", "boundary_or_global_mod"
    if role == "te" and re.search(r"(^|\.)layers\.(0|35)(\.|$)", module_name):
        return sens_fmt, "te_edge_layer"
    if _SENSITIVE_Q8_RE.search(module_name):
        return sens_fmt, "sensitive_block_proj"
    return base_fmt, "bulk_block_linear"


def estimate_module_packed_bytes(
    module: nn.Module,
    *,
    role: str,
    base_fmt: str,
    sens_fmt: str,
    drop_lm_head: bool = True,
) -> Dict[str, Any]:
    """Compute exact Hexagon TILE32 packed byte footprint for a DiT, TE, or VAE module."""
    total_bytes = 0.0
    total_params = 0
    by_fmt_bytes: Dict[str, float] = {}
    by_fmt_count: Dict[str, int] = {}

    linear_weight_ids: Dict[int, Tuple[str, str]] = {}
    for name, mod in module.named_modules():
        if isinstance(mod, nn.Linear):
            if drop_lm_head and role == "te" and (name == "lm_head" or name.endswith(".lm_head")):
                continue
            fmt, _ = classify_linear_tensor(
                name, (int(mod.weight.shape[0]), int(mod.weight.shape[1])),
                role=role, base_fmt=base_fmt, sens_fmt=sens_fmt,
            )
            linear_weight_ids[id(mod.weight)] = (fmt, name)

    seen_ids: set = set()
    for pname, param in module.named_parameters():
        if id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        if drop_lm_head and role == "te" and (pname.startswith("lm_head") or ".lm_head." in pname):
            continue
        ne = int(param.numel())
        total_params += ne
        if role == "vae":
            fmt = "BF16"
        elif id(param) in linear_weight_ids:
            fmt = linear_weight_ids[id(param)][0]
        else:
            # Norms, embeddings, biases, Conv2d weights stay BF16 (or FP32 for tiny norms)
            fmt = "BF16"
        n_bytes = float(ne) * (BPW_BY_FMT[fmt] / 8.0)
        total_bytes += n_bytes
        by_fmt_bytes[fmt] = by_fmt_bytes.get(fmt, 0.0) + n_bytes
        by_fmt_count[fmt] = by_fmt_count.get(fmt, 0) + 1

    return {
        "params": total_params,
        "bytes": int(round(total_bytes)),
        "gb": round(total_bytes / float(1024 ** 3), 4),
        "by_fmt_gb": {k: round(v / float(1024 ** 3), 4) for k, v in sorted(by_fmt_bytes.items())},
        "by_fmt_tensors": dict(sorted(by_fmt_count.items())),
    }


def compute_sequential_ram_budget(
    dit_est: Dict[str, Any],
    te_est: Dict[str, Any],
    vae_est: Dict[str, Any],
    *,
    has_edit: bool = True,
) -> Dict[str, float]:
    """Compute Rule-2 sequential stage-swapped peak RAM (Stage 1 TE -> Stage 2 DiT -> Stage 3 VAE)."""
    # Note: Qwen3-4B embed_tokens (151,936 * 2560 * 2 B = 0.725 GiB) can stream O_DIRECT during token lookup;
    # we conservatively keep full TE weight footprint in stage1_te_ram_gb so 12 GB fit has extra safety margin!
    s1 = te_est["gb"] + STAGE_OVERHEAD_GB["stage1_te"]
    s2_t2i = dit_est["gb"] + STAGE_OVERHEAD_GB["stage2_dit_t2i"]
    s2_edit = dit_est["gb"] + (STAGE_OVERHEAD_GB["stage2_dit_edit"] if has_edit else STAGE_OVERHEAD_GB["stage2_dit_t2i"])
    s3 = vae_est["gb"] + STAGE_OVERHEAD_GB["stage3_vae"]
    disk_total = dit_est["gb"] + te_est["gb"] + vae_est["gb"]
    return {
        "disk_total_gb": round(disk_total, 3),
        "stage1_te_ram_gb": round(s1, 3),
        "stage2_dit_t2i_ram_gb": round(s2_t2i, 3),
        "stage2_dit_edit_ram_gb": round(s2_edit, 3),
        "stage3_vae_ram_gb": round(s3, 3),
        "peak_stage_ram_t2i_gb": round(max(s1, s2_t2i, s3), 3),
        "peak_stage_ram_gb": round(max(s1, s2_edit, s3), 3),
    }


# =============================================================================
# 5. In-Place Fake-Quantization Manager + FP32 AdaLN Guard (Zero VRAM Duplicate)
# =============================================================================

class ModuleQuantSession:
    """Snapshots original BF16 `nn.Linear` weights to CPU RAM, applies fake-quant in-place, and restores bit-exactly."""

    def __init__(self, module: nn.Module, *, role: str) -> None:
        self.module = module
        self.role = role
        self._orig_cpu: Dict[str, torch.Tensor] = {}
        self._orig_dtype: Dict[str, torch.dtype] = {}
        self._adaln_handles: List[Any] = []
        for name, mod in module.named_modules():
            if isinstance(mod, nn.Linear):
                self._orig_cpu[name] = mod.weight.detach().to(device="cpu").clone()
                self._orig_dtype[name] = mod.weight.dtype

    def install_fp32_adaln_guards(self) -> int:
        """Keep AdaLN / modulation modules strictly in FP32 to match LiteRT / Hexagon QF32 guardrail."""
        if self._adaln_handles:
            return len(self._adaln_handles) // 2
        n_guarded = 0
        for name, mod in self.module.named_modules():
            if isinstance(mod, nn.Linear) and _ADALN_FP32_RE.search(name):
                mod.to(dtype=torch.float32)
                in_dt_box: List[torch.dtype] = [self._orig_dtype[name]]

                def _pre(_m: nn.Module, args: Tuple[Any, ...], _box: List[torch.dtype] = in_dt_box):
                    if args and isinstance(args[0], torch.Tensor) and args[0].is_floating_point():
                        _box[0] = args[0].dtype
                        return (args[0].float(),) + args[1:]
                    return args

                def _post(_m: nn.Module, _args: Tuple[Any, ...], out: Any, _box: List[torch.dtype] = in_dt_box):
                    if isinstance(out, torch.Tensor) and out.is_floating_point():
                        return out.to(dtype=_box[0])
                    return out

                self._adaln_handles.append(mod.register_forward_pre_hook(_pre))
                self._adaln_handles.append(mod.register_forward_hook(_post))
                n_guarded += 1
        return n_guarded

    def remove_fp32_adaln_guards(self) -> None:
        for h in self._adaln_handles:
            h.remove()
        self._adaln_handles.clear()

    @torch.no_grad()
    def apply_tier(self, *, base_fmt: str, sens_fmt: str) -> Dict[str, Any]:
        """Quantize all eligible `nn.Linear` layers in-place from CPU originals and collect weight cosine/SQNR stats."""
        cos_vals: List[float] = []
        sqnr_vals: List[float] = []
        per_layer_worst: List[Tuple[float, str, str, float]] = []
        counts_by_fmt: Dict[str, int] = {}

        for name, mod in self.module.named_modules():
            if not isinstance(mod, nn.Linear) or name not in self._orig_cpu:
                continue
            orig_cpu = self._orig_cpu[name]
            dev = mod.weight.device
            target_dt = self._orig_dtype[name]
            fmt, _ = classify_linear_tensor(
                name, (int(orig_cpu.shape[0]), int(orig_cpu.shape[1])),
                role=self.role, base_fmt=base_fmt, sens_fmt=sens_fmt,
            )
            counts_by_fmt[fmt] = counts_by_fmt.get(fmt, 0) + 1
            w_dev = orig_cpu.to(device=dev, dtype=torch.float32)
            if fmt == "BF16":
                w_q = w_dev.to(torch.bfloat16).float()
            else:
                w_q = fake_quant_matrix(w_dev, fmt)
                # Compute exact cosine similarity & SQNR (dB) on quantized layers
                w_norm = float(w_dev.norm().item())
                wq_norm = float(w_q.norm().item())
                diff_norm = float((w_dev - w_q).norm().item())
                cos = float(torch.dot(w_dev.reshape(-1), w_q.reshape(-1)).item()) / max(w_norm * wq_norm, 1e-12)
                sqnr = 20.0 * math.log10(max(w_norm, 1e-12) / max(diff_norm, 1e-12)) if diff_norm > 0.0 else 100.0
                cos_vals.append(cos)
                sqnr_vals.append(sqnr)
                per_layer_worst.append((cos, name, fmt, sqnr))

            mod.weight.data.copy_(w_q.to(dtype=mod.weight.dtype))
            del w_dev, w_q

        per_layer_worst.sort(key=lambda t: t[0])
        return {
            "role": self.role,
            "n_quantized_linears": len(cos_vals),
            "counts_by_fmt": dict(sorted(counts_by_fmt.items())),
            "weight_cos_min": round(min(cos_vals), 6) if cos_vals else 1.0,
            "weight_cos_mean": round(float(np.mean(cos_vals)), 6) if cos_vals else 1.0,
            "weight_sqnr_min_db": round(min(sqnr_vals), 2) if sqnr_vals else 100.0,
            "weight_sqnr_mean_db": round(float(np.mean(sqnr_vals)), 2) if sqnr_vals else 100.0,
            "worst_5_layers": [
                {"name": nm, "fmt": fm, "cos": round(c, 6), "sqnr_db": round(sq, 2)}
                for c, nm, fm, sq in per_layer_worst[:5]
            ],
        }

    @torch.no_grad()
    def restore_bf16(self) -> None:
        """Restore exact original BF16 weights bit-for-bit from CPU snapshots."""
        self.remove_fp32_adaln_guards()
        for name, mod in self.module.named_modules():
            if isinstance(mod, nn.Linear) and name in self._orig_cpu:
                orig_dt = self._orig_dtype[name]
                if mod.weight.dtype != orig_dt:
                    mod.to(dtype=orig_dt)
                mod.weight.data.copy_(self._orig_cpu[name].to(device=mod.weight.device, dtype=orig_dt))


# =============================================================================
# 6. Exact Image Quality Metrics (PSNR, Wang-SSIM, LPIPS AlexNet/VGG, Contact Sheets)
# =============================================================================

def image_to_chw_f32(img: Any) -> torch.Tensor:
    """Convert PIL Image, numpy `[H, W, 3]` uint8/float, or `[3, H, W]` tensor -> `[3, H, W]` FP32 in `[0, 1]`."""
    if isinstance(img, torch.Tensor):
        t = img.detach().float().cpu()
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[0] not in (1, 3, 4) and t.shape[-1] in (1, 3, 4):
            t = t.permute(2, 0, 1)
        if t.max().item() > 1.5:
            t = t / 255.0
        return t[:3].clamp(0.0, 1.0).contiguous()
    if isinstance(img, np.ndarray):
        arr = img
    else:
        arr = np.asarray(img.convert("RGB"))
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        arr = arr[:, :, :3].transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(arr)).clamp(0.0, 1.0)


def chw_f32_to_pil(t: torch.Tensor) -> Any:
    if Image is None:
        return None
    arr = (t.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def compute_psnr_db(ref_chw: torch.Tensor, test_chw: torch.Tensor) -> float:
    """Exact PSNR (dB) on `[3, H, W]` FP32 images in `[0, 1]` (clamped to `100.0 dB` on zero error)."""
    mse = float(F.mse_loss(ref_chw.float(), test_chw.float()).item())
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def _gaussian_window_2d(win_size: int = 11, sigma: float = 1.5, channels: int = 3, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    coords = torch.arange(win_size, dtype=torch.float32, device=device) - float(win_size // 2)
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, win_size, win_size).repeat(channels, 1, 1, 1)


def compute_ssim(ref_chw: torch.Tensor, test_chw: torch.Tensor, *, win_size: int = 11, sigma: float = 1.5) -> float:
    """Exact Wang et al. Gaussian-windowed SSIM on `[3, H, W]` FP32 images in `[0, 1]`."""
    x = ref_chw.float().unsqueeze(0)
    y = test_chw.float().unsqueeze(0)
    c = int(x.shape[1])
    w = min(win_size, int(x.shape[2]), int(x.shape[3]))
    if w % 2 == 0:
        w = max(1, w - 1)
    kern = _gaussian_window_2d(w, sigma, c, x.device)
    pad = w // 2
    mu_x = F.conv2d(x, kern, padding=pad, groups=c)
    mu_y = F.conv2d(y, kern, padding=pad, groups=c)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x2 = F.conv2d(x * x, kern, padding=pad, groups=c) - mu_x2
    sig_y2 = F.conv2d(y * y, kern, padding=pad, groups=c) - mu_y2
    sig_xy = F.conv2d(x * y, kern, padding=pad, groups=c) - mu_xy
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2.clamp_min(0.0) + sig_y2.clamp_min(0.0) + c2)
    return float((num / den.clamp_min(1e-12)).mean().item())


class LPIPSEvaluator:
    """Evaluates official AlexNet & VGG LPIPS when `lpips` is installed; transparently reports if unavailable."""

    def __init__(self, device: torch.device, *, enable_vgg: bool = True) -> None:
        self.device = device
        self.backend = "unavailable"
        self._alex: Optional[nn.Module] = None
        self._vgg: Optional[nn.Module] = None
        try:
            import lpips  # type: ignore[import-not-found]
            self._alex = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
            if enable_vgg:
                self._vgg = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
            self.backend = "lpips_official"
        except Exception:
            self.backend = "unavailable_install_lpips"

    @torch.inference_mode()
    def score(self, ref_chw: torch.Tensor, test_chw: torch.Tensor) -> Tuple[Optional[float], Optional[float]]:
        if self._alex is None:
            return None, None
        a = (ref_chw.to(self.device, dtype=torch.float32) * 2.0 - 1.0).unsqueeze(0)
        b = (test_chw.to(self.device, dtype=torch.float32) * 2.0 - 1.0).unsqueeze(0)
        v_alex = float(self._alex(a, b).item())
        v_vgg = float(self._vgg(a, b).item()) if self._vgg is not None else None
        return v_alex, v_vgg


def save_contact_sheet(
    images_by_label: Sequence[Tuple[str, torch.Tensor]],
    out_path: Path,
    *,
    thumb_max: int = 512,
) -> Optional[Path]:
    """Save a crisp side-by-side PNG contact sheet (`BF16 | Q-Max W8 | Q-High W6 | Q-Hadamard W4`)."""
    if Image is None or not images_by_label:
        return None
    tiles: List[Tuple[str, Any]] = []
    for lbl, chw in images_by_label:
        im = chw_f32_to_pil(chw)
        if im is None:
            return None
        w, h = im.size
        if max(w, h) > thumb_max:
            sc = float(thumb_max) / float(max(w, h))
            im = im.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.Resampling.LANCZOS)
        tiles.append((lbl, im))

    pad = 12
    hdr_h = 34
    tw = max(im.size[0] for _, im in tiles)
    th = max(im.size[1] for _, im in tiles)
    canvas = Image.new("RGB", (pad + len(tiles) * (tw + pad), hdr_h + th + pad), (20, 22, 28))
    draw = ImageDraw.Draw(canvas) if ImageDraw is not None else None
    for idx, (lbl, im) in enumerate(tiles):
        x0 = pad + idx * (tw + pad)
        if draw is not None:
            draw.text((x0 + 4, 8), lbl[:44], fill=(235, 240, 245))
        canvas.paste(im, (x0, hdr_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path), format="PNG")
    return out_path


def evaluate_pass_bar(
    *,
    lpips_alex_mean: Optional[float],
    psnr_mean: float,
    ssim_mean: float,
    peak_stage_ram_gb: float,
) -> Dict[str, Any]:
    """Evaluate exact #1019 Maximum-Quality Pass Bar."""
    lpips_ok = (lpips_alex_mean is not None) and (lpips_alex_mean <= PASS_BAR_MAX_LPIPS)
    psnr_ok = psnr_mean >= PASS_BAR_MIN_PSNR_DB
    ssim_ok = ssim_mean >= PASS_BAR_MIN_SSIM
    ram_ok = peak_stage_ram_gb <= PASS_BAR_MAX_PEAK_STAGE_RAM_GB
    if lpips_alex_mean is None:
        verdict = "PASS_NO_LPIPS_PKG" if (psnr_ok and ssim_ok and ram_ok) else "FAIL"
    else:
        verdict = "PASS" if (lpips_ok and psnr_ok and ssim_ok and ram_ok) else "FAIL"
    return {
        "verdict": verdict,
        "bars": {
            "lpips_le_003": lpips_ok if lpips_alex_mean is not None else None,
            "psnr_ge_34db": psnr_ok,
            "ssim_ge_096": ssim_ok,
            "peak_ram_le_52gb": ram_ok,
        },
    }


# =============================================================================
# 7. Real Diffusers Pipeline Runner (FLUX.2-klein-4B & Z-Image-Turbo)
# =============================================================================

def detect_model_family(model_id: str) -> str:
    low = model_id.lower()
    if "flux.2" in low or "flux2" in low or "klein" in low:
        return "flux2_klein"
    if "z-image" in low or "z_image" in low or "zimage" in low:
        return "z_image_turbo"
    return "generic_dit"


def _load_diffusers_pipeline(model_id: str, device: torch.device) -> Any:
    """Load FLUX.2-klein-4B or Z-Image-Turbo cleanly in BF16 via diffusers."""
    import diffusers  # type: ignore[import-not-found]

    fam = detect_model_family(model_id)
    cls_candidates: List[str] = []
    if fam == "flux2_klein":
        cls_candidates = ["Flux2KleinPipeline", "Flux2Pipeline", "DiffusionPipeline"]
    elif fam == "z_image_turbo":
        cls_candidates = ["ZImagePipeline", "DiffusionPipeline"]
    else:
        cls_candidates = ["DiffusionPipeline"]

    last_err: Optional[Exception] = None
    for cls_name in cls_candidates:
        pipe_cls = getattr(diffusers, cls_name, None)
        if pipe_cls is None:
            continue
        try:
            pipe = pipe_cls.from_pretrained(model_id, torch_dtype=torch.bfloat16)
            pipe.to(device)
            return pipe
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to load diffusers pipeline for {model_id!r}: {last_err}")


def _extract_pipe_components(pipe: Any) -> Tuple[nn.Module, nn.Module, nn.Module]:
    """Return `(transformer, text_encoder, vae)` from a loaded diffusers pipeline."""
    dit = getattr(pipe, "transformer", None)
    te = getattr(pipe, "text_encoder", None)
    vae = getattr(pipe, "vae", None)
    if dit is None or te is None or vae is None:
        raise AttributeError(
            f"Pipeline {type(pipe).__name__} missing required components (transformer={dit is not None}, "
            f"text_encoder={te is not None}, vae={vae is not None})"
        )
    return dit, te, vae


def _run_pipe_single(
    pipe: Any,
    *,
    family: str,
    prompt: str,
    height: int,
    width: int,
    seed: int,
    device: torch.device,
    ref_image: Optional[Any] = None,
    return_latents: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run one deterministic T2I or Edit inference and return `(chw_f32 [3,H,W], optional_latents)`."""
    sig = inspect.signature(pipe.__call__).parameters
    gen = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(int(seed))
    kw: Dict[str, Any] = {
        "prompt": prompt,
        "height": int(height),
        "width": int(width),
        "generator": gen,
    }
    if family == "flux2_klein":
        if "num_inference_steps" in sig:
            kw["num_inference_steps"] = 4
        if "guidance_scale" in sig:
            kw["guidance_scale"] = 1.0
    elif family == "z_image_turbo":
        if "num_inference_steps" in sig:
            kw["num_inference_steps"] = 9   # 8 NFEs in Z-Image-Turbo diffusers convention
        if "guidance_scale" in sig:
            kw["guidance_scale"] = 0.0
    else:
        if "num_inference_steps" in sig:
            kw["num_inference_steps"] = 8
        if "guidance_scale" in sig:
            kw["guidance_scale"] = 1.0

    if ref_image is not None:
        if "image" in sig:
            kw["image"] = ref_image
        elif "images" in sig:
            kw["images"] = [ref_image]
        else:
            raise RuntimeError(f"Pipeline {type(pipe).__name__} does not accept `image`/`images` for edit prompts")

    latents_out: Optional[torch.Tensor] = None
    if return_latents and "output_type" in sig:
        kw_lat = dict(kw)
        kw_lat["output_type"] = "latent"
        kw_lat["generator"] = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(int(seed))
        res_lat = pipe(**kw_lat)
        latents_out = res_lat.images.detach().clone() if hasattr(res_lat, "images") else res_lat[0].detach().clone()

    res = pipe(**kw)
    img0 = res.images[0] if hasattr(res, "images") else res[0]
    return image_to_chw_f32(img0), latents_out


def evaluate_small_decoder_vae(
    pipe: Any,
    *,
    family: str,
    small_decoder_repo: str,
    bf16_ref_samples: Sequence[Tuple[int, EvalPrompt, int, torch.Tensor]],
    lpips_eval: LPIPSEvaluator,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    """Compare full `AutoencoderKLFlux2` (`BF16/FP32`) vs `FLUX.2-small-decoder` (`110 MB`) with same-seed BF16 DiT."""
    import diffusers  # type: ignore[import-not-found]
    from diffusers import AutoencoderKL  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    small_vae = None
    for cls_name in ("AutoencoderKLFlux2", "AutoencoderKL"):
        cls = getattr(diffusers, cls_name, None)
        if cls is None:
            continue
        try:
            small_vae = cls.from_pretrained(small_decoder_repo, torch_dtype=torch.bfloat16).to(device).eval()
            break
        except Exception:
            continue
    if small_vae is None:
        small_vae = AutoencoderKL.from_pretrained(small_decoder_repo, torch_dtype=torch.bfloat16).to(device).eval()

    small_est = estimate_module_packed_bytes(small_vae, role="vae", base_fmt="BF16", sens_fmt="BF16")
    psnrs, ssims, lp_a, lp_v = [], [], [], []
    per_sample: List[Dict[str, Any]] = []
    orig_vae = pipe.vae

    try:
        # Swap pipe.vae to small_vae and run with exact same deterministic seed so Flux2 native
        # latent unpatchify + BN denormalization + postprocess execute 100% identically!
        pipe.vae = small_vae
        for res_sz, ep, s_seed, ref_chw in bf16_ref_samples:
            dec_chw, _ = _run_pipe_single(
                pipe, family=family, prompt=ep.prompt,
                height=res_sz, width=res_sz, seed=s_seed, device=device,
                ref_image=None, return_latents=False,
            )
            p_val = compute_psnr_db(ref_chw, dec_chw)
            s_val = compute_ssim(ref_chw, dec_chw)
            la, lv = lpips_eval.score(ref_chw, dec_chw)
            psnrs.append(p_val)
            ssims.append(s_val)
            if la is not None:
                lp_a.append(la)
            if lv is not None:
                lp_v.append(lv)
            per_sample.append({
                "id": ep.prompt_id, "res": res_sz,
                "psnr_db": round(p_val, 3), "ssim": round(s_val, 5),
                "lpips_alex": round(la, 5) if la is not None else None,
                "lpips_vgg": round(lv, 5) if lv is not None else None,
            })
            if len(per_sample) <= 4:
                save_contact_sheet(
                    [("Full AutoencoderKLFlux2", ref_chw), ("FLUX.2-small-decoder (110MB)", dec_chw)],
                    out_dir / "contact_sheets" / f"vae_compare_{ep.prompt_id}_{res_sz}.png",
                )
    finally:
        pipe.vae = orig_vae
        del small_vae
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "small_decoder_repo": small_decoder_repo,
        "small_decoder_packed": small_est,
        "n_samples": len(per_sample),
        "psnr_mean_db": round(float(np.mean(psnrs)), 3) if psnrs else 0.0,
        "psnr_min_db": round(float(np.min(psnrs)), 3) if psnrs else 0.0,
        "ssim_mean": round(float(np.mean(ssims)), 5) if ssims else 0.0,
        "lpips_alex_mean": round(float(np.mean(lp_a)), 5) if lp_a else None,
        "lpips_vgg_mean": round(float(np.mean(lp_v)), 5) if lp_v else None,
        "samples": per_sample,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_benchmark_sweep(
    *,
    model_id: str,
    pipe: Any,
    tiers: Sequence[str],
    resolutions: Sequence[int],
    t2i_prompts: Sequence[EvalPrompt],
    edit_prompts: Sequence[EditPrompt],
    seed: int,
    device: torch.device,
    out_dir: Path,
    small_decoder_repo: Optional[str] = None,
    run_fn: Optional[Callable[..., Tuple[torch.Tensor, Optional[torch.Tensor]]]] = None,
    enable_lpips_vgg: bool = True,
) -> Dict[str, Any]:
    """Execute full BF16 vs Harmony quantization tier sweep with exact LPIPS/PSNR/SSIM + contact sheets."""
    t_start = time.perf_counter()
    family = detect_model_family(model_id)
    dit, te, vae = _extract_pipe_components(pipe)
    exec_single = run_fn if run_fn is not None else _run_pipe_single
    out_dir.mkdir(parents=True, exist_ok=True)

    lpips_eval = LPIPSEvaluator(device, enable_vgg=enable_lpips_vgg)
    dit_sess = ModuleQuantSession(dit, role="dit")
    te_sess = ModuleQuantSession(te, role="te")
    n_adaln = dit_sess.install_fp32_adaln_guards()

    vae_est = estimate_module_packed_bytes(vae, role="vae", base_fmt="BF16", sens_fmt="BF16")
    bf16_dit_est = estimate_module_packed_bytes(dit, role="dit", base_fmt="BF16", sens_fmt="BF16")
    bf16_te_est = estimate_module_packed_bytes(te, role="te", base_fmt="BF16", sens_fmt="BF16")

    # 1. Capture exact BF16 reference images (+ latents for small-decoder VAE comparison)
    has_edit = bool(edit_prompts) and (family == "flux2_klein" or run_fn is not None)
    bf16_t2i: Dict[Tuple[int, str], torch.Tensor] = {}
    bf16_edit: Dict[Tuple[int, str], torch.Tensor] = {}
    bf16_samples_for_vae: List[Tuple[int, EvalPrompt, int, torch.Tensor]] = []

    print(
        f"[image-ceiling] Model={model_id} (family={family}, adaln_fp32_guards={n_adaln}, "
        f"lpips={lpips_eval.backend}) | resolutions={list(resolutions)} | "
        f"T2I={len(t2i_prompts)} | Edit={len(edit_prompts) if has_edit else 0}",
        flush=True,
    )
    t_bf = time.perf_counter()
    for res_sz in resolutions:
        for idx, ep in enumerate(t2i_prompts):
            s_seed = seed + idx
            img_chw, _ = exec_single(
                pipe, family=family, prompt=ep.prompt,
                height=res_sz, width=res_sz, seed=s_seed, device=device,
                ref_image=None, return_latents=False,
            )
            bf16_t2i[(res_sz, ep.prompt_id)] = img_chw
            if small_decoder_repo and idx < 4:
                bf16_samples_for_vae.append((res_sz, ep, s_seed, img_chw))
        if has_edit:
            for eidx, ed in enumerate(edit_prompts):
                src_chw = bf16_t2i[(res_sz, ed.source_prompt_id)]
                src_in = chw_f32_to_pil(src_chw) if Image is not None else src_chw
                img_chw, _ = exec_single(
                    pipe, family=family, prompt=ed.instruction,
                    height=res_sz, width=res_sz, seed=seed + 1000 + eidx, device=device,
                    ref_image=src_in, return_latents=False,
                )
                bf16_edit[(res_sz, ed.edit_id)] = img_chw
    print(f"  [bf16] Captured {len(bf16_t2i)} T2I + {len(bf16_edit)} Edit references in {time.perf_counter() - t_bf:.1f}s", flush=True)

    # Optional: compare full AutoencoderKLFlux2 vs FLUX.2-small-decoder on same-seed BF16 DiT
    vae_cmp_report: Optional[Dict[str, Any]] = None
    if small_decoder_repo and bf16_samples_for_vae and run_fn is None:
        vae_cmp_report = evaluate_small_decoder_vae(
            pipe, family=family, small_decoder_repo=small_decoder_repo,
            bf16_ref_samples=bf16_samples_for_vae, lpips_eval=lpips_eval, device=device, out_dir=out_dir,
        )

    # 2. Evaluate each Harmony hardware quantization tier against exact BF16 ground truth
    tier_results: Dict[str, Any] = {}
    sheet_t2i: Dict[Tuple[int, str], List[Tuple[str, torch.Tensor]]] = {
        k: [("BF16 Ref", v)] for k, v in bf16_t2i.items()
    }
    sheet_edit: Dict[Tuple[int, str], List[Tuple[str, torch.Tensor]]] = {
        k: [("BF16 Edit Ref", v)] for k, v in bf16_edit.items()
    }

    try:
        for tier_key in tiers:
            spec = TIER_SPECS[tier_key]
            t_q0 = time.perf_counter()
            dit_q_stats = dit_sess.apply_tier(base_fmt=spec["dit_base"], sens_fmt=spec["dit_sens"])
            te_q_stats = te_sess.apply_tier(base_fmt=spec["te_base"], sens_fmt=spec["te_sens"])

            dit_est = estimate_module_packed_bytes(dit, role="dit", base_fmt=spec["dit_base"], sens_fmt=spec["dit_sens"])
            te_est = estimate_module_packed_bytes(te, role="te", base_fmt=spec["te_base"], sens_fmt=spec["te_sens"])
            ram_budget = compute_sequential_ram_budget(dit_est, te_est, vae_est, has_edit=has_edit)

            per_res: Dict[str, Any] = {}
            all_psnr: List[float] = []
            all_ssim: List[float] = []
            all_lp_a: List[float] = []
            all_lp_v: List[float] = []

            for res_sz in resolutions:
                t2i_rows: List[Dict[str, Any]] = []
                edit_rows: List[Dict[str, Any]] = []
                for idx, ep in enumerate(t2i_prompts):
                    img_chw, _ = exec_single(
                        pipe, family=family, prompt=ep.prompt,
                        height=res_sz, width=res_sz, seed=seed + idx, device=device,
                        ref_image=None, return_latents=False,
                    )
                    ref_chw = bf16_t2i[(res_sz, ep.prompt_id)]
                    p_db = compute_psnr_db(ref_chw, img_chw)
                    s_val = compute_ssim(ref_chw, img_chw)
                    la, lv = lpips_eval.score(ref_chw, img_chw)
                    all_psnr.append(p_db)
                    all_ssim.append(s_val)
                    if la is not None:
                        all_lp_a.append(la)
                    if lv is not None:
                        all_lp_v.append(lv)
                    t2i_rows.append({
                        "id": ep.prompt_id, "category": ep.category,
                        "psnr_db": round(p_db, 3), "ssim": round(s_val, 5),
                        "lpips_alex": round(la, 5) if la is not None else None,
                        "lpips_vgg": round(lv, 5) if lv is not None else None,
                    })
                    sheet_t2i[(res_sz, ep.prompt_id)].append((f"{tier_key} ({p_db:.1f}dB)", img_chw))

                if has_edit:
                    for eidx, ed in enumerate(edit_prompts):
                        src_chw = bf16_t2i[(res_sz, ed.source_prompt_id)]
                        src_in = chw_f32_to_pil(src_chw) if Image is not None else src_chw
                        img_chw, _ = exec_single(
                            pipe, family=family, prompt=ed.instruction,
                            height=res_sz, width=res_sz, seed=seed + 1000 + eidx, device=device,
                            ref_image=src_in, return_latents=False,
                        )
                        ref_chw = bf16_edit[(res_sz, ed.edit_id)]
                        p_db = compute_psnr_db(ref_chw, img_chw)
                        s_val = compute_ssim(ref_chw, img_chw)
                        la, lv = lpips_eval.score(ref_chw, img_chw)
                        all_psnr.append(p_db)
                        all_ssim.append(s_val)
                        if la is not None:
                            all_lp_a.append(la)
                        if lv is not None:
                            all_lp_v.append(lv)
                        edit_rows.append({
                            "id": ed.edit_id, "category": ed.category,
                            "psnr_db": round(p_db, 3), "ssim": round(s_val, 5),
                            "lpips_alex": round(la, 5) if la is not None else None,
                            "lpips_vgg": round(lv, 5) if lv is not None else None,
                        })
                        sheet_edit[(res_sz, ed.edit_id)].append((f"{tier_key} ({p_db:.1f}dB)", img_chw))

                def _agg(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
                    if not rows:
                        return {}
                    la_r = [r["lpips_alex"] for r in rows if r["lpips_alex"] is not None]
                    lv_r = [r["lpips_vgg"] for r in rows if r["lpips_vgg"] is not None]
                    return {
                        "n": len(rows),
                        "psnr_mean_db": round(float(np.mean([r["psnr_db"] for r in rows])), 3),
                        "psnr_min_db": round(float(np.min([r["psnr_db"] for r in rows])), 3),
                        "ssim_mean": round(float(np.mean([r["ssim"] for r in rows])), 5),
                        "lpips_alex_mean": round(float(np.mean(la_r)), 5) if la_r else None,
                        "lpips_alex_max": round(float(np.max(la_r)), 5) if la_r else None,
                        "lpips_vgg_mean": round(float(np.mean(lv_r)), 5) if lv_r else None,
                    }

                per_res[f"{res_sz}x{res_sz}"] = {
                    "t2i_summary": _agg(t2i_rows),
                    "edit_summary": _agg(edit_rows),
                    "t2i_samples": t2i_rows,
                    "edit_samples": edit_rows,
                }

            psnr_m = float(np.mean(all_psnr)) if all_psnr else 0.0
            ssim_m = float(np.mean(all_ssim)) if all_ssim else 0.0
            lp_a_m = float(np.mean(all_lp_a)) if all_lp_a else None
            lp_v_m = float(np.mean(all_lp_v)) if all_lp_v else None
            bar_eval = evaluate_pass_bar(
                lpips_alex_mean=lp_a_m,
                psnr_mean=psnr_m,
                ssim_mean=ssim_m,
                peak_stage_ram_gb=ram_budget["peak_stage_ram_gb"],
            )

            tier_results[tier_key] = {
                "label": spec["label"],
                "spec": spec,
                "dit_weight_stats": dit_q_stats,
                "te_weight_stats": te_q_stats,
                "packed_sizes": {"dit": dit_est, "te": te_est, "vae": vae_est},
                "ram_budget": ram_budget,
                "overall": {
                    "n_images": len(all_psnr),
                    "psnr_mean_db": round(psnr_m, 3),
                    "psnr_min_db": round(float(np.min(all_psnr)), 3) if all_psnr else 0.0,
                    "ssim_mean": round(ssim_m, 5),
                    "ssim_min": round(float(np.min(all_ssim)), 5) if all_ssim else 0.0,
                    "lpips_alex_mean": round(lp_a_m, 5) if lp_a_m is not None else None,
                    "lpips_alex_max": round(float(np.max(all_lp_a)), 5) if all_lp_a else None,
                    "lpips_vgg_mean": round(lp_v_m, 5) if lp_v_m is not None else None,
                },
                "by_resolution": per_res,
                "pass_bar": bar_eval,
                "elapsed_s": round(time.perf_counter() - t_q0, 2),
            }
            print(
                f"  [{tier_key:<17}] {bar_eval['verdict']:<17} | PSNR={psnr_m:.2f}dB SSIM={ssim_m:.4f} "
                f"LPIPS={f'{lp_a_m:.4f}' if lp_a_m is not None else 'N/A':>6} | "
                f"Disk={ram_budget['disk_total_gb']:.2f}GB PeakRAM={ram_budget['peak_stage_ram_gb']:.2f}GB | "
                f"DiT_cos={dit_q_stats['weight_cos_mean']:.5f} TE_cos={te_q_stats['weight_cos_mean']:.5f}",
                flush=True,
            )
    finally:
        dit_sess.restore_bf16()
        te_sess.restore_bf16()

    # 3. Export side-by-side PNG contact sheets for visual QA
    sheet_paths: List[str] = []
    cs_dir = out_dir / "contact_sheets"
    for (res_sz, pid), items in sorted(sheet_t2i.items()):
        sp = save_contact_sheet(items, cs_dir / f"t2i_{res_sz}_{pid}.png")
        if sp is not None:
            sheet_paths.append(str(sp))
    for (res_sz, eid), items in sorted(sheet_edit.items()):
        sp = save_contact_sheet(items, cs_dir / f"edit_{res_sz}_{eid}.png")
        if sp is not None:
            sheet_paths.append(str(sp))

    report = {
        "schema": "harmony_image_quant_ceiling_v1",
        "model_id": model_id,
        "family": family,
        "resolutions": list(resolutions),
        "seed": int(seed),
        "lpips_backend": lpips_eval.backend,
        "adaln_fp32_guards": n_adaln,
        "pass_bar_thresholds": {
            "max_lpips_alex": PASS_BAR_MAX_LPIPS,
            "min_psnr_db": PASS_BAR_MIN_PSNR_DB,
            "min_ssim": PASS_BAR_MIN_SSIM,
            "max_peak_stage_ram_gb": PASS_BAR_MAX_PEAK_STAGE_RAM_GB,
        },
        "bf16_baseline_sizes": {
            "dit": bf16_dit_est,
            "te": bf16_te_est,
            "vae": vae_est,
        },
        "small_decoder_comparison": vae_cmp_report,
        "tiers": tier_results,
        "contact_sheets": sheet_paths,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    rep_path = out_dir / "image_quant_ceiling_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[image-ceiling] Wrote report ({len(sheet_paths)} contact sheets) -> {rep_path}", flush=True)
    return report


# =============================================================================
# 8. Self-Contained `--dry-run` Synthetic Unit-Test Suite (UNIT-TEST ONLY!)
# =============================================================================

class _MockFLUX2DiT(nn.Module):
    """Tiny synthetic DiT mirroring exact FLUX.2-klein-4B tensor names (UNIT-TEST ONLY!)."""

    def __init__(self, h: int = 256) -> None:
        super().__init__()
        self.img_in = nn.Linear(64, h, bias=False)
        self.txt_in = nn.Linear(h, h, bias=False)
        self.time_in = nn.Sequential(nn.Linear(h, h, bias=False), nn.SiLU(), nn.Linear(h, h, bias=False))
        self.double_stream_modulation_img = nn.Linear(h, h * 2, bias=False)
        self.single_stream_modulation = nn.Linear(h, h * 2, bias=False)
        # Double blocks (0 = sensitive edge block, 1 = bulk block)
        self.double_blocks = nn.ModuleList()
        for _ in range(2):
            blk = nn.Module()
            blk.to_q = nn.Linear(h, h, bias=False)
            blk.to_k = nn.Linear(h, h, bias=False)
            blk.to_v = nn.Linear(h, h, bias=False)
            blk.to_out = nn.Linear(h, h, bias=False)
            blk.img_mlp_up = nn.Linear(h, h * 2, bias=False)
            blk.img_mlp_down = nn.Linear(h * 2, h, bias=False)
            self.double_blocks.append(blk)
        self.single_blocks = nn.ModuleList([nn.Linear(h, h, bias=False) for _ in range(2)])
        self.final_layer = nn.Linear(h, 64, bias=False)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.img_in(x) + self.txt_in(c) + 0.05 * self.time_in(c)
        mod_scale = torch.tanh(self.double_stream_modulation_img(c)[..., : h.shape[-1]]) * 0.1
        h = h * (1.0 + mod_scale)
        for blk in self.double_blocks:
            h = h + 0.1 * blk.to_out(blk.to_v(h) + 0.25 * blk.to_q(h) + 0.25 * blk.to_k(h))
            h = h + 0.1 * blk.img_mlp_down(F.silu(blk.img_mlp_up(h)))
        for sb in self.single_blocks:
            h = h + 0.1 * sb(h)
        return self.final_layer(h)


class _MockQwen3TE(nn.Module):
    """Tiny synthetic TE mirroring Qwen3-4B layer & projection names (UNIT-TEST ONLY!)."""

    def __init__(self, h: int = 256) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(512, h)
        self.layers = nn.ModuleList()
        for _ in range(2):
            lay = nn.Module()
            lay.q_proj = nn.Linear(h, h, bias=False)
            lay.k_proj = nn.Linear(h, h, bias=False)
            lay.v_proj = nn.Linear(h, h, bias=False)
            lay.o_proj = nn.Linear(h, h, bias=False)
            lay.mlp_up = nn.Linear(h, h * 2, bias=False)
            lay.mlp_down = nn.Linear(h * 2, h, bias=False)
            self.layers.append(lay)
        self.lm_head = nn.Linear(h, 512, bias=False)

    def forward(self, tok_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(tok_ids)
        for lay in self.layers:
            h = h + 0.1 * lay.o_proj(lay.v_proj(h) + 0.2 * lay.q_proj(h))
            h = h + 0.1 * lay.mlp_down(F.silu(lay.mlp_up(h)))
        return h


class _MockVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dec = nn.Conv2d(4, 3, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.dec(z))


class _MockPipeline:
    def __init__(self, h: int = 256) -> None:
        self.transformer = _MockFLUX2DiT(h=h)
        self.text_encoder = _MockQwen3TE(h=h)
        self.vae = _MockVAE()


def run_dry_run() -> int:
    """Self-contained unit-test dry run (UNIT-TEST ONLY — NEVER performance justification!)."""
    t0 = time.perf_counter()
    print("=== measure_image_quant_ceiling.py --dry-run (UNIT-TEST ONLY — NOT PERF DATA!) ===", flush=True)
    torch.manual_seed(20261215)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact Q8_G64 / W6_G64 / W4_FWHT fake-quantizer monotonicity & outlier suppression
    w_gauss = torch.randn(512, 512, device=dev) * 0.04
    w_out = w_gauss.clone()
    w_out[:, 7] *= 18.0   # realistic heavy-tailed channel outlier!
    w_out[:, 131] *= 15.0

    def _sqnr(orig: torch.Tensor, q: torch.Tensor) -> float:
        return 20.0 * math.log10(float(orig.norm().item()) / max(float((orig - q).norm().item()), 1e-12))

    sg_q8 = _sqnr(w_gauss, fake_quant_q8_g64(w_gauss))
    sg_w6 = _sqnr(w_gauss, fake_quant_w6_g64(w_gauss))
    assert sg_q8 > 43.0 and sg_w6 > 31.0, f"Unexpected Gaussian SQNR: Q8={sg_q8:.2f}, W6={sg_w6:.2f}"

    s_q8 = _sqnr(w_out, fake_quant_q8_g64(w_out))
    s_w6 = _sqnr(w_out, fake_quant_w6_g64(w_out))
    s_w4_rot = _sqnr(w_out, fake_quant_w4_g64(w_out, use_fwht=True, use_signs=True))
    s_w4_raw = _sqnr(w_out, fake_quant_w4_g64(w_out, use_fwht=False, use_signs=False))
    assert s_q8 > 35.0 and s_q8 > s_w6 > s_w4_rot > s_w4_raw + 8.0, (
        f"Unexpected outlier SQNR ladder: Q8={s_q8:.2f}, W6={s_w6:.2f}, W4_FWHT={s_w4_rot:.2f}, W4_raw={s_w4_raw:.2f}"
    )
    print(
        f"  [PASS] 1. Harmony TILE32 G=64 quantizers: Gaussian(Q8={sg_q8:.2f}dB, W6={sg_w6:.2f}dB) | "
        f"18x-Outlier(Q8={s_q8:.2f}dB > W6={s_w6:.2f}dB > W4+FWHT={s_w4_rot:.2f}dB > W4_raw={s_w4_raw:.2f}dB, "
        f"+{s_w4_rot - s_w4_raw:.2f}dB FWHT gain)!"
    )

    # 2. Boundary BF16 & Sensitive Q8 protection regexes across FLUX.2-klein-4B, Z-Image-Turbo & Qwen3-4B names
    bf16_names = [
        "img_in", "txt_in", "time_in.in_layer", "double_stream_modulation_img.lin",
        "single_stream_modulation.lin", "final_layer.linear", "x_embedder", "t_embedder.mlp.0",
        "cap_embedder.1", "proj_out", "norm_out.linear",
    ]
    for nm in bf16_names:
        fmt, _ = classify_linear_tensor(nm, (3072, 3072), role="dit", base_fmt="W4_FWHT", sens_fmt="Q8_G64")
        assert fmt == "BF16", f"Boundary tensor {nm} MUST stay BF16, got {fmt}"
    sens_names = [
        "double_blocks.2.img_attn.to_v", "double_blocks.2.img_attn.to_out.0",
        "layers.5.adaLN_modulation.0", "context_refiner.0.attention.to_q",
        "double_blocks.0.img_mlp.0", "layers.0.self_attn.q_proj",
    ]
    for nm in sens_names:
        fmt, _ = classify_linear_tensor(nm, (3072, 3072), role="dit", base_fmt="W4_FWHT", sens_fmt="Q8_G64")
        assert fmt == "Q8_G64", f"Sensitive tensor {nm} MUST stay Q8_G64, got {fmt}"
    bulk_names = [
        "double_blocks.3.img_attn.to_k", "double_blocks.3.img_mlp.2",
        "single_blocks.12.linear1", "layers.14.feed_forward.w2",
    ]
    for nm in bulk_names:
        fmt, _ = classify_linear_tensor(nm, (3072, 3072), role="dit", base_fmt="W4_FWHT", sens_fmt="Q8_G64")
        assert fmt == "W4_FWHT", f"Bulk tensor {nm} expected W4_FWHT, got {fmt}"
    print(
        f"  [PASS] 2. Protection regexes verified: {len(bf16_names)}/{len(bf16_names)} boundary->BF16, "
        f"{len(sens_names)}/{len(sens_names)} sensitive->Q8_G64, {len(bulk_names)}/{len(bulk_names)} bulk->W4_FWHT!"
    )

    # 3. Exact PSNR (dB) & Wang-SSIM math checks
    base_img = torch.rand(3, 64, 64)
    assert compute_psnr_db(base_img, base_img) == 100.0
    assert abs(compute_ssim(base_img, base_img) - 1.0) < 1e-6
    noisy = (base_img + 0.01 * torch.randn_like(base_img)).clamp(0.0, 1.0)
    p_n = compute_psnr_db(base_img, noisy)
    s_n = compute_ssim(base_img, noisy)
    assert 38.0 <= p_n <= 43.0 and 0.90 < s_n < 1.0, f"Unexpected noisy metrics: PSNR={p_n}, SSIM={s_n}"
    print(f"  [PASS] 3. Exact PSNR ({p_n:.2f} dB @ sigma=0.01) & Gaussian 11x11 SSIM ({s_n:.5f}, id=1.00000) OK!")

    # 4. Exact FLUX.2-klein-4B real-scale sequential RAM budget accounting (#1019 <= 5.2 GB check)
    # 3.876B DiT (3.76B Q8_G64 + 0.116B BF16 mod/boundary) + 4.022B TE (W6_G64/Q8) + 84M VAE BF16
    dit_real_w8 = {"gb": round((3.76e9 * 8.25 / 8.0 + 0.116e9 * 2.0) / (1024 ** 3), 4)}
    te_real_w6 = {"gb": round((3.20e9 * 6.25 / 8.0 + 0.822e9 * 8.25 / 8.0) / (1024 ** 3), 4)}
    vae_real = {"gb": round((84e6 * 2.0) / (1024 ** 3), 4)}
    rb = compute_sequential_ram_budget(dit_real_w8, te_real_w6, vae_real, has_edit=True)
    assert rb["peak_stage_ram_gb"] <= PASS_BAR_MAX_PEAK_STAGE_RAM_GB, f"Expected <= 5.2 GB peak RAM: {rb}"
    print(
        f"  [PASS] 4. Real-scale FLUX.2-klein-4B W8_G64/TE-W6 budget: Disk={rb['disk_total_gb']:.2f} GB, "
        f"PeakRAM={rb['peak_stage_ram_gb']:.2f} GB (<= 5.20 GB 12 GB phone bar)!"
    )

    # 5. End-to-end mock pipeline sweep + exact BF16 restoration + JSON & PNG contact sheet output
    pipe = _MockPipeline(h=256)
    pipe.transformer.to(device=dev, dtype=torch.bfloat16)
    pipe.text_encoder.to(device=dev, dtype=torch.bfloat16)
    pipe.vae.to(device=dev, dtype=torch.float32)
    orig_w_snap = pipe.transformer.double_blocks[1].img_mlp_up.weight.detach().cpu().clone()

    @torch.inference_mode()
    def _mock_run(
        mp: _MockPipeline, *, family: str, prompt: str, height: int, width: int,
        seed: int, device: torch.device, ref_image: Optional[Any] = None, return_latents: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        g = torch.Generator(device="cpu").manual_seed(seed)
        toks = torch.randint(0, 500, (1, 16), generator=g).to(device)
        c = mp.text_encoder(toks).to(torch.bfloat16)
        x = torch.randn(1, 16, 64, generator=g).to(device=device, dtype=torch.bfloat16)
        if ref_image is not None:
            x = x + 0.15
        y = mp.transformer(x, c).float()  # [1, 16, 64]
        z = y.reshape(1, 4, 16, 16)
        img = mp.vae(z)[0].cpu()          # [3, 16, 16]
        img_up = F.interpolate(img.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0]
        return img_up.clamp(0.0, 1.0), (z if return_latents else None)

    with tempfile.TemporaryDirectory(prefix="img_ceiling_dry_") as td:
        rep = run_benchmark_sweep(
            model_id="black-forest-labs/FLUX.2-klein-4B",
            pipe=pipe,
            tiers=DEFAULT_TIER_ORDER,
            resolutions=(64,),
            t2i_prompts=CURATED_T2I_PROMPTS[:2],
            edit_prompts=(EditPrompt("e01_mock", CURATED_T2I_PROMPTS[0].prompt_id, "edit_mock", "mock edit"),),
            seed=20261215,
            device=dev,
            out_dir=Path(td),
            small_decoder_repo=None,
            run_fn=_mock_run,
            enable_lpips_vgg=False,
        )
        assert rep["schema"] == "harmony_image_quant_ceiling_v1"
        assert set(rep["tiers"].keys()) == set(DEFAULT_TIER_ORDER)
        p_w8 = rep["tiers"]["q_max_w8_te8"]["overall"]["psnr_mean_db"]
        p_w4 = rep["tiers"]["q_hadamard_w4_te6"]["overall"]["psnr_mean_db"]
        assert p_w8 > p_w4 and p_w8 >= 35.0, f"Expected W8 ({p_w8:.2f}) > W4 ({p_w4:.2f})"
        assert (Path(td) / "image_quant_ceiling_report.json").is_file()
        if Image is not None:
            assert len(rep["contact_sheets"]) == 3  # 2 T2I + 1 Edit contact sheets!

    # Verify bit-exact BF16 weight restoration after sweep!
    after_w = pipe.transformer.double_blocks[1].img_mlp_up.weight.detach().cpu()
    assert torch.equal(orig_w_snap, after_w), "BF16 weight restoration was not bit-exact!"
    print(
        f"  [PASS] 5. Full 4-tier mock T2I+Edit sweep + JSON + contact sheets + bit-exact BF16 restore OK "
        f"(Q-Max W8 PSNR={p_w8:.2f}dB vs Q-Hadamard W4 PSNR={p_w4:.2f}dB)!"
    )
    print(f"[PASS] measure_image_quant_ceiling.py --dry-run PASSED in {time.perf_counter() - t0:.2f}s!", flush=True)
    return 0


# =============================================================================
# 9. CLI Entrypoint (Colab A100)
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Rule-1 real-data maximum-quality Hexagon image quantization ceiling evaluator."
    )
    ap.add_argument("--dry-run", action="store_true", help="Run unit-test-only synthetic self-test and exit")
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-4B",
                    help="HF Apache-2.0 model ID (black-forest-labs/FLUX.2-klein-4B or Tongyi-MAI/Z-Image-Turbo)")
    ap.add_argument("--small-decoder", default=None,
                    help="Optional small VAE repo to compare vs full VAE on identical BF16 latents (e.g. black-forest-labs/FLUX.2-small-decoder)")
    ap.add_argument("--tiers", default=",".join(DEFAULT_TIER_ORDER),
                    help=f"Comma-separated tiers from {list(TIER_SPECS.keys())}")
    ap.add_argument("--resolutions", default="512,1024", help="Comma-separated square resolutions (default: 512,1024)")
    ap.add_argument("--max-prompts", type=int, default=12, help="Number of curated T2I prompts (1..12, default: 12)")
    ap.add_argument("--max-edits", type=int, default=4, help="Number of curated single-ref Edit prompts (0..4, default: 4)")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--no-vgg-lpips", action="store_true", help="Skip VGG LPIPS (keep AlexNet LPIPS only for faster eval)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default="/content/v5a/image_quant_ceiling_out")
    args = ap.parse_args(argv)

    if args.dry_run:
        return run_dry_run()

    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    for t in tiers:
        if t not in TIER_SPECS:
            ap.error(f"Unknown tier {t!r}; choose from {list(TIER_SPECS.keys())}")
    resolutions = [int(x.strip()) for x in args.resolutions.split(",") if x.strip()]
    dev = torch.device(args.device)

    pipe = _load_diffusers_pipeline(args.model, dev)
    t2i_sel = CURATED_T2I_PROMPTS[: max(1, min(len(CURATED_T2I_PROMPTS), int(args.max_prompts)))]
    sel_ids = {p.prompt_id for p in t2i_sel}
    edit_sel = [e for e in CURATED_EDIT_PROMPTS if e.source_prompt_id in sel_ids][: max(0, int(args.max_edits))]

    rep = run_benchmark_sweep(
        model_id=args.model,
        pipe=pipe,
        tiers=tiers,
        resolutions=resolutions,
        t2i_prompts=t2i_sel,
        edit_prompts=edit_sel,
        seed=args.seed,
        device=dev,
        out_dir=Path(args.out_dir),
        small_decoder_repo=args.small_decoder,
        enable_lpips_vgg=(not args.no_vgg_lpips),
    )

    print("\n=== #1019 Maximum-Quality Pass Bar Summary (LPIPS<=0.03, PSNR>=34dB, SSIM>=0.96, PeakRAM<=5.2GB) ===")
    for tk, tr in rep["tiers"].items():
        ov = tr["overall"]
        rb = tr["ram_budget"]
        pb = tr["pass_bar"]
        lp_s = f"{ov['lpips_alex_mean']:.4f}" if ov["lpips_alex_mean"] is not None else "N/A"
        print(
            f"  {tk:<18}: {pb['verdict']:<17} | PSNR={ov['psnr_mean_db']:6.2f}dB "
            f"SSIM={ov['ssim_mean']:.4f} LPIPS={lp_s:>6} | "
            f"Disk={rb['disk_total_gb']:.2f}GB PeakRAM={rb['peak_stage_ram_gb']:.2f}GB | bars={pb['bars']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
