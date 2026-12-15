#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""eval_real_life_image_quality.py — Real-Life Image Quality, 5-Finger Hand Anatomy,
and ArcFace Real-Photo Identity Evaluator for Play-Store-Legal (MIT / Apache-2.0)
Image Generation & Editing Champions on Colab H100 / A100 (80 GB VRAM).

Evaluates REAL-LIFE generated image quality (photorealism, prompt fidelity, 5-finger
hand & human-face anatomy, and real-photo identity preservation) — NOT merely
quantized-vs-own-BF16 PSNR!

Supported Play-Store-Legal (MIT / Apache-2.0) Champions:
  - T2I Champions:
      1. `ming_image_02`     : `inclusionAI/Ming-Image-0.2-Design` (MIT, 6.15B DiT,
                               12 steps, BailingMoeV2 TE, sd.cpp#2074 o_proj guard)
      2. `qwen_image_2512`   : `Qwen/Qwen-Image-2512` + `lightx2v/Qwen-Image-2512-Lightning`
                               (Apache-2.0, 20.4B, 8-step V2.0 merged in BF16 BEFORE quant,
                               plus 4-step control proving 8-step beats 4-step on hands)
  - Real-Photo Identity Edit Champions (Apache-2.0):
      3. `firered_edit_11`   : `FireRedTeam/FireRed-Image-Edit-1.1` + official
                               `FireRed-Image-Edit-1.1-Lightning-8steps-v1.2` (20.4B)
      4. `qwen_image_edit_2511`: `Qwen/Qwen-Image-Edit-2511` + `lightx2v` 8-step Lightning (20.4B)
      5. `longcat_edit_turbo`: `meituan-longcat/LongCat-Image-Edit-Turbo` (6.3B, 8 steps)

Bit-Exact Harmony Hexagon v81/v79 Quantization Simulators:
  - `BF16`        : Ground-truth full BF16 baseline
  - `W8_G64`      : Harmony TILE32 `Q8_G64` (G=64, exp_bias=+7, non-FTZ subnormal-free)
  - `FP8_E4M3`    : Native Hexagon v79+/v81 `F8_E4M3` W8A16 (`sd.cpp#1970` + 1/256 fold)
  - `W6_G64`      : Harmony TILE32 `W6_G64` (2q-63, opt-clip, K%512!=0 -> Q8_G64)
  - `W4_G64`      : Harmony TILE32 `W4_G64` (2q-15, opt-clip, optional FWHT-64)
  - `W4_SVD_R64`  : Harmony `W4_G64` + rank-64 FP16 SVDQuant low-rank residual (A16!)
  - `W4_SVD_R128` : Harmony `W4_G64` + rank-128 FP16 SVDQuant low-rank residual (A16!)
  (All boundary/embed/modulation/AdaLN/norm tensors stay BF16/FP32; Lightning LoRAs are
   ALWAYS fused in full BF16 BEFORE quantization calibration!)

Usage (Colab H100 / A100 80 GB):
  # 1. T2I head-to-head: Ming-Image-0.2-Design (BF16 vs W8_G64/FP8 vs W6_G64 + W4 MoE TE):
  python3 hw_quant/image/eval_real_life_image_quality.py \\
      --target ming_image_02 --mode t2i --resolution 1024 \\
      --configs BF16,W8_G64,FP8_E4M3,W6_G64 --te-quant W4_G64 \\
      --out-dir /content/real_eval/ming_02

  # 2. T2I head-to-head: Qwen-Image-2512 + 8-step Lightning (merged BF16) vs 4-step control:
  python3 hw_quant/image/eval_real_life_image_quality.py \\
      --target qwen_image_2512 --mode t2i --resolution 1024 \\
      --lora lightx2v/Qwen-Image-2512-Lightning \\
      --lora-weight Qwen-Image-2512-Lightning-8steps-V2.0-bf16.safetensors \\
      --configs BF16,W6_G64,W4_SVD_R64,W4_SVD_R128 --step-sweep 8,4 \\
      --out-dir /content/real_eval/qwen_2512

  # 3. Real-Photo Identity Edit: FireRed-Image-Edit-1.1 + 8-step Lightning:
  python3 hw_quant/image/eval_real_life_image_quality.py \\
      --target firered_edit_11 --mode edit --resolution 1024 \\
      --lora FireRedTeam/FireRed-Image-Edit-1.1-ComfyUI \\
      --lora-weight FireRed-Image-Edit-1.1-Lightning-8steps-v1.2.safetensors \\
      --configs BF16,W6_G64,W4_SVD_R128 \\
      --out-dir /content/real_eval/firered_11

  # Self-contained unit test (UNIT-TEST ONLY — NEVER quality/performance justification!):
  python3 hw_quant/image/eval_real_life_image_quality.py --dry-run
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import inspect
import json
import math
import os
import re
import sys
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
# 1. Exact Harmony Hexagon v81/v79 Constants & Real-Life Acceptance Gates
# =============================================================================

Q4_GROUP_SIZE = 64
Q4_TILE32_EXP_BIAS = 7                       # Diamond-v2 shift (2^7 = 128x)
Q4_FWHT_SEED_CANONICAL = 0x5134524D          # "Q4RM"
Q4_FWHT_SIGN_LO = 0x9D36C6A3596AC534         # Canonical popcount=32 Rademacher sign mask
FP16_MIN_NORMAL = float(2.0 ** -14)          # 6.103515625e-5 (subnormal-free scale audit)
FP16_MAX_NORMAL = 65504.0
FP8_E4M3_MAX = 448.0                         # IEEE/OCP FP8 E4M3FN max finite value

# Hard Real-Life Quality Acceptance Gates (#1059, #1082)
ARCFACE_GATE_CLOTHING_BG = 0.72              # Hard ArcFace cosine gate for clothing/bg/accessory edits
ARCFACE_GATE_POSE_LIGHT = 0.65               # Hard ArcFace cosine gate for pose/lighting edits
QUANT_MAX_LPIPS_DRIFT = 0.08                 # Max LPIPS drift vs BF16 for real-life preservation
QUANT_MAX_ARCFACE_DROP = 0.015               # Max ArcFace cosine degradation vs BF16
QUANT_MAX_ANATOMY_DEFECT_RATE = 0.05         # < 5% hand/face defect rate target

# SM8850 Hexagon v81 Hardware Roofline Parameters (Rule #2 cost accounting)
SM8850_HMX_EFF_TFLOPS_W8A16 = 10.0           # Effective sustained W8A16 HMX TFLOPS
SM8850_UFS41_SEQ_GBS = 3.55                  # Sustained O_DIRECT sequential UFS 4.1 read GB/s
SM8850_VTCM_MB = 8.0                         # Hexagon v81 VTCM size

BPW_BY_FMT: Dict[str, float] = {
    "BF16": 16.00,
    "FP32": 32.00,
    "W8_G64": 8.25,
    "Q8_G64": 8.25,
    "FP8_E4M3": 8.00,
    "W6_G64": 6.25,
    "W4_G64": 4.25,
    "W4_FWHT": 4.25,
    "W4_SVD_R64": 4.25,    # base W4_G64 + exact FP16 low-rank 2*64*(N+K) bytes added per layer
    "W4_SVD_R128": 4.25,   # base W4_G64 + exact FP16 low-rank 2*128*(N+K) bytes added per layer
}

VALID_QUANT_CONFIGS = (
    "BF16",
    "W8_G64",
    "FP8_E4M3",
    "W6_G64",
    "W4_G64",
    "W4_FWHT",
    "W4_SVD_R64",
    "W4_SVD_R128",
)


# =============================================================================
# 2. Play-Store-Legal Champion Registry (MIT / Apache-2.0 ONLY)
# =============================================================================

@dataclasses.dataclass(frozen=True)
class ModelTargetSpec:
    target_key: str
    hf_repo: str
    license_spdx: str
    mode: str                         # "t2i" or "edit"
    dit_params_b: float
    te_params_b: float
    vae_gb_bf16: float
    default_steps: int
    default_cfg: float
    flow_shift: Optional[float]
    needs_oproj_guard: bool           # sd.cpp#2074 1/16 o_proj overflow guard (Z-Image / Ming-Image)
    is_moe_te: bool                   # BailingMoeV2 asymmetric W4 MoE TE
    flops_per_nfe_1024_tf: float      # Approximate DiT FLOPs per NFE at 1024x1024 (for SM8850 est.)
    default_lora_repo: Optional[str] = None
    default_lora_weight: Optional[str] = None


MODEL_TARGETS: Dict[str, ModelTargetSpec] = {
    "ming_image_02": ModelTargetSpec(
        target_key="ming_image_02",
        hf_repo="inclusionAI/Ming-Image-0.2-Design",
        license_spdx="MIT",
        mode="t2i",
        dit_params_b=6.15,
        te_params_b=16.25,
        vae_gb_bf16=0.25,
        default_steps=12,
        default_cfg=1.0,
        flow_shift=6.0,
        needs_oproj_guard=True,
        is_moe_te=True,
        flops_per_nfe_1024_tf=46.0,
    ),
    "qwen_image_2512": ModelTargetSpec(
        target_key="qwen_image_2512",
        hf_repo="Qwen/Qwen-Image-2512",
        license_spdx="Apache-2.0",
        mode="t2i",
        dit_params_b=20.43,
        te_params_b=7.75,
        vae_gb_bf16=0.25,
        default_steps=8,
        default_cfg=1.0,
        flow_shift=3.0,
        needs_oproj_guard=False,
        is_moe_te=False,
        flops_per_nfe_1024_tf=154.0,
        default_lora_repo="lightx2v/Qwen-Image-2512-Lightning",
        default_lora_weight="Qwen-Image-2512-Lightning-8steps-V2.0-bf16.safetensors",
    ),
    "firered_edit_11": ModelTargetSpec(
        target_key="firered_edit_11",
        hf_repo="FireRedTeam/FireRed-Image-Edit-1.1",
        license_spdx="Apache-2.0",
        mode="edit",
        dit_params_b=20.43,
        te_params_b=7.75,
        vae_gb_bf16=0.25,
        default_steps=8,
        default_cfg=1.0,
        flow_shift=3.0,
        needs_oproj_guard=False,
        is_moe_te=False,
        flops_per_nfe_1024_tf=178.0,
        default_lora_repo="FireRedTeam/FireRed-Image-Edit-1.1-ComfyUI",
        default_lora_weight="FireRed-Image-Edit-1.1-Lightning-8steps-v1.2.safetensors",
    ),
    "qwen_image_edit_2511": ModelTargetSpec(
        target_key="qwen_image_edit_2511",
        hf_repo="Qwen/Qwen-Image-Edit-2511",
        license_spdx="Apache-2.0",
        mode="edit",
        dit_params_b=20.43,
        te_params_b=7.75,
        vae_gb_bf16=0.25,
        default_steps=8,
        default_cfg=1.0,
        flow_shift=3.0,
        needs_oproj_guard=False,
        is_moe_te=False,
        flops_per_nfe_1024_tf=178.0,
        default_lora_repo="lightx2v/Qwen-Image-Edit-2511-Lightning",
        default_lora_weight="Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
    ),
    "longcat_edit_turbo": ModelTargetSpec(
        target_key="longcat_edit_turbo",
        hf_repo="meituan-longcat/LongCat-Image-Edit-Turbo",
        license_spdx="Apache-2.0",
        mode="edit",
        dit_params_b=6.27,
        te_params_b=7.75,
        vae_gb_bf16=0.17,
        default_steps=8,
        default_cfg=1.0,
        flow_shift=3.0,
        needs_oproj_guard=False,
        is_moe_te=False,
        flops_per_nfe_1024_tf=56.0,
    ),
}


# =============================================================================
# 3. Real-Life Adversarial Benchmark Suite (16 T2I + 6 Real-Photo Identity Edit)
# =============================================================================

@dataclasses.dataclass(frozen=True)
class RealLifeT2IPrompt:
    prompt_id: str
    category: str              # hand_anatomy | portrait_realism | real_text_arch | spatial_physics
    prompt: str
    expected_hands: int        # Expected visible human hands (0 if none)
    audit_focus: str           # Specific failure mode for Qwen4 27L ViT anatomy audit


REAL_LIFE_T2I_PROMPTS: Tuple[RealLifeT2IPrompt, ...] = (
    # --- 6 Adversarial Hand & 5-Finger Anatomy Prompts ---
    RealLifeT2IPrompt(
        "h01_open_palm_five",
        "hand_anatomy",
        "Close-up natural documentary photograph of an adult holding up one open right hand with the palm facing "
        "the camera, all five distinct fingers naturally spread apart, realistic palm creases, knuckles, and "
        "fingernails, soft warm window daylight, 85mm lens, shallow depth of field.",
        expected_hands=1,
        audit_focus="Exactly 5 distinct fingers (thumb + 4 fingers), natural palm creases, zero extra/fused digits.",
    ),
    RealLifeT2IPrompt(
        "h02_saudi_finjan_grip",
        "hand_anatomy",
        "Close-up candid photograph of a Saudi host holding a small decorated porcelain Arabic coffee finjan cup "
        "by the rim with thumb and forefinger in the left hand while pouring golden spiced coffee from a gleaming "
        "brass dallah in the right hand, natural hand anatomy, warm afternoon Riyadh Majlis light.",
        expected_hands=2,
        audit_focus="Both hands have 5 properly proportioned fingers gripping cup rim and dallah handle coherently.",
    ),
    RealLifeT2IPrompt(
        "h03_three_fingers_count",
        "hand_anatomy",
        "Natural medium portrait of a smiling woman standing in a sunlit stone courtyard, holding up her right hand "
        "clearly showing exactly three extended fingers (index, middle, and ring finger raised, thumb tucked over "
        "pinky), crisp sharp focus on hand and natural eyes, realistic skin texture.",
        expected_hands=1,
        audit_focus="Exact 3-finger gesture (index/middle/ring raised, thumb folding pinky), natural eyes/smile.",
    ),
    RealLifeT2IPrompt(
        "h04_handshake_closeup",
        "hand_anatomy",
        "Documentary medium close-up photograph of two professionals shaking hands firmly in a sunlit glass office "
        "lobby, right hands interlocking naturally with accurate thumb wrap and knuckles, crisp tailored shirt cuffs, "
        "realistic skin pores and tendons, 85mm lens.",
        expected_hands=2,
        audit_focus="Two right hands interlocked cleanly without merged fingers, ghost thumbs, or wrist twisting.",
    ),
    RealLifeT2IPrompt(
        "h05_typing_laptop",
        "hand_anatomy",
        "Three-quarter overhead photograph of two human hands resting naturally on a brushed silver laptop keyboard "
        "while typing, all ten properly proportioned fingers positioned cleanly over distinct keycaps, subtle "
        "stainless wristwatch on left wrist, warm oak desk, natural office daylight.",
        expected_hands=2,
        audit_focus="Left and right hands each show 5 fingers naturally spaced over straight keyboard rows.",
    ),
    RealLifeT2IPrompt(
        "h06_holding_smartphone",
        "hand_anatomy",
        "Candid outdoor street photograph of a young man holding a sleek matte-black smartphone horizontally with "
        "both hands to photograph a historic mud-brick archway, thumbs resting naturally near the frame edges and "
        "fingers wrapping cleanly behind the phone, crisp natural afternoon sunlight.",
        expected_hands=2,
        audit_focus="Both hands grip phone frame symmetrically with realistic finger count and solid phone geometry.",
    ),
    # --- 4 Photorealistic Human Portraits (Natural Skin, Eyes, Teeth, Candid Realism) ---
    RealLifeT2IPrompt(
        "p01_elderly_craftsman",
        "portrait_realism",
        "Unretouched editorial close-up portrait of a 70-year-old master woodcarver in a sunlit workshop, authentic "
        "skin pores, deep laugh lines, individual silver beard hairs, natural moist catchlights in brown eyes, "
        "textured linen shirt, zero plastic smoothing, 85mm documentary photography.",
        expected_hands=0,
        audit_focus="Natural skin micro-pores, realistic eyes/catchlights, zero waxy/plastic AI sheen.",
    ),
    RealLifeT2IPrompt(
        "p02_studio_natural_smile",
        "portrait_realism",
        "Natural documentary studio portrait of a young Middle Eastern woman smiling warmly showing natural teeth "
        "and gentle smile lines around clear dark eyes, draped soft sand-colored linen scarf, soft window key light "
        "against a textured limestone wall, true-to-life skin tones.",
        expected_hands=0,
        audit_focus="Symmetrical eyes, realistic tooth alignment, authentic skin texture and lighting falloff.",
    ),
    RealLifeT2IPrompt(
        "p03_riyadh_sunset_candid",
        "portrait_realism",
        "Unposed candid outdoor portrait of a Saudi man in a crisp white thobe and neatly folded red-and-white "
        "shemagh walking along a courtyard in Historic Diriyah At-Turaif at golden hour, warm natural rim lighting, "
        "carved mud-brick walls softly blurred in the background, 50mm street photography.",
        expected_hands=0,
        audit_focus="Authentic garment drape, natural facial features, coherent Diriyah architectural background.",
    ),
    RealLifeT2IPrompt(
        "p04_family_two_person",
        "portrait_realism",
        "Candid documentary portrait of a father and his seven-year-old daughter sitting side-by-side on a shaded "
        "wooden park bench reading an open illustrated book together, both faces clearly rendered with genuine "
        "expressions, child's hand gently pointing at a page, dappled afternoon sunlight.",
        expected_hands=2,
        audit_focus="Two distinct coherent faces without morphing, natural child hand anatomy and proportions.",
    ),
    # --- 3 Crisp Real-World Text & Architecture ---
    RealLifeT2IPrompt(
        "t01_riyadh_bilingual_sign",
        "real_text_arch",
        "Daylight street photograph of a clean modern dark-green Riyadh directional road sign mounted beside date "
        "palms, showing crisp legible text 'DIRIYAH HISTORIC DISTRICT' in clean white sans-serif English lettering "
        "above an arrow, clear blue desert sky, sharp telephoto focus.",
        expected_hands=0,
        audit_focus="Exact spelling 'DIRIYAH HISTORIC DISTRICT', straight sign borders, zero garbled glyphs.",
    ),
    RealLifeT2IPrompt(
        "t02_cafe_menu_board",
        "real_text_arch",
        "Front-facing photograph of an artisan coffee shop wooden sidewalk chalkboard menu reading 'ROAST & BLOOM' "
        "at the top, followed by 'ESPRESSO 14 SAR', 'V60 POUR OVER 22 SAR', and 'SAFFRON LATTE 24 SAR' in crisp "
        "hand-lettered white chalk, morning daylight, realistic wood grain.",
        expected_hands=0,
        audit_focus="All 4 menu lines spelled cleanly with accurate numbers and readable kerning.",
    ),
    RealLifeT2IPrompt(
        "t03_smartphone_ui_screen",
        "real_text_arch",
        "Macro close-up photograph of a person holding a modern bezel-less smartphone in one hand displaying a crisp "
        "dark-mode weather screen reading 'RIYADH 28°C', 'CLEAR SKY', and 'HUMIDITY 18%', realistic glass reflection "
        "and OLED pixel clarity, natural thumb and fingers holding the bezel.",
        expected_hands=1,
        audit_focus="Exact legible UI text ('RIYADH 28°C', 'CLEAR SKY', 'HUMIDITY 18%') plus clean hand grip.",
    ),
    # --- 3 Complex Spatial / Material Physics & Exact Counting ---
    RealLifeT2IPrompt(
        "s01_glass_teacup_refraction",
        "spatial_physics",
        "High-resolution still-life photograph of a clear faceted glass teacup filled with warm amber mint tea "
        "resting on a polished walnut wood table next to a curved silver teaspoon, physically accurate caustic light "
        "refraction through the glass and liquid, crisp reflections, warm morning sunbeam.",
        expected_hands=0,
        audit_focus="Coherent glass symmetry, realistic liquid meniscus, physically plausible caustic shadows.",
    ),
    RealLifeT2IPrompt(
        "s02_exact_fruit_count",
        "spatial_physics",
        "Overhead natural-light photograph of a matte cream ceramic plate resting on a beige linen tablecloth, "
        "holding exactly three glossy red apples arranged cleanly on the left side and exactly two textured green "
        "pears arranged cleanly on the right side, soft natural contact shadows.",
        expected_hands=0,
        audit_focus="Exact object count and spatial binding: 3 red apples left, 2 green pears right.",
    ),
    RealLifeT2IPrompt(
        "s03_rain_street_reflections",
        "spatial_physics",
        "Cinematic dusk documentary photograph of a rain-slicked city street after a heavy shower, wet dark asphalt "
        "reflecting warm amber streetlamps and cool teal shop windows with accurate inverted perspective, a person "
        "walking in midground holding a translucent umbrella.",
        expected_hands=0,
        audit_focus="Physically consistent reflection alignment, realistic umbrella/pedestrian anatomy, zero artifacts.",
    ),
)


@dataclasses.dataclass(frozen=True)
class RealLifeEditTask:
    edit_id: str
    ref_key: str               # Key into reference portraits ("ref_man", "ref_woman", "ref_hand_portrait")
    category: str              # clothing_swap | background_swap | lighting_shift | accessory_add | hand_pose_preserve_face
    instruction: str
    arcface_min_gate: float    # Hard ArcFace face-identity cosine floor (0.72 clothing/bg, 0.65 pose/light)
    audit_focus: str


REF_PORTRAIT_PROMPTS: Dict[str, str] = {
    "ref_man": (
        "Natural documentary medium portrait photograph of a 34-year-old Arab man with short dark hair, neatly "
        "trimmed short beard, warm brown eyes, wearing a plain light-gray cotton crew-neck t-shirt, standing in "
        "front of a soft neutral indoor plaster wall, even natural window light, crisp facial features, 85mm lens."
    ),
    "ref_woman": (
        "Natural unretouched medium portrait photograph of a 29-year-old woman with shoulder-length dark brown hair, "
        "natural eyebrows, gentle neutral smile, wearing a plain olive-green knit sweater, standing in a softly lit "
        "modern office room, realistic skin pores and catchlights, 85mm lens."
    ),
    "ref_hand_portrait": (
        "Natural medium portrait photograph of a 34-year-old Arab man with short dark hair and trimmed beard sitting "
        "at a wooden cafe table in a light-gray shirt, both hands resting loosely on the table surface, looking "
        "naturally toward the camera, soft daylight, crisp face and hand clarity, 85mm lens."
    ),
}


REAL_LIFE_EDIT_TASKS: Tuple[RealLifeEditTask, ...] = (
    RealLifeEditTask(
        "e01_clothing_navy_blazer",
        "ref_man",
        "clothing_swap",
        "Change the man's gray t-shirt into a tailored dark navy wool blazer worn over a crisp white collared "
        "dress shirt, keeping his exact face, eyes, nose, beard, hairstyle, skin texture, pose, and background "
        "completely identical.",
        arcface_min_gate=ARCFACE_GATE_CLOTHING_BG,
        audit_focus="Exact face identity preserved (ArcFace >= 0.72), clean blazer tailoring, zero collar glitches.",
    ),
    RealLifeEditTask(
        "e02_clothing_white_thobe",
        "ref_man",
        "clothing_swap",
        "Dress the man in a crisp tailored white Saudi thobe with clean collar stitching while preserving his "
        "exact facial identity, bone structure, beard, hair, expression, and background lighting completely unchanged.",
        arcface_min_gate=ARCFACE_GATE_CLOTHING_BG,
        audit_focus="Exact face identity preserved (ArcFace >= 0.72), authentic white thobe drape, zero face drift.",
    ),
    RealLifeEditTask(
        "e03_bg_riyadh_twilight",
        "ref_woman",
        "background_swap",
        "Replace only the indoor office background behind the woman with a scenic Riyadh twilight terrace "
        "overlooking softly illuminated Najdi mud-brick palaces and warm city lights, matching subtle ambient rim "
        "light while keeping her exact face, hair, expression, and olive sweater completely unchanged.",
        arcface_min_gate=ARCFACE_GATE_CLOTHING_BG,
        audit_focus="Exact face identity preserved (ArcFace >= 0.72), clean hair-edge matting, realistic twilight light.",
    ),
    RealLifeEditTask(
        "e04_lighting_golden_hour",
        "ref_woman",
        "lighting_shift",
        "Relight this portrait with rich late-afternoon golden-hour sunlight streaming from the left side across "
        "her cheek and hair with natural gentle shadows on the right side, preserving her exact facial features, "
        "expression, sweater, and room structure unchanged.",
        arcface_min_gate=ARCFACE_GATE_POSE_LIGHT,
        audit_focus="Natural golden-hour directional relighting with strict face identity preservation (ArcFace >= 0.65).",
    ),
    RealLifeEditTask(
        "e05_add_eyeglasses",
        "ref_man",
        "accessory_add",
        "Add sleek thin brushed-titanium rectangular eyeglasses resting naturally on the bridge of the man's nose "
        "with subtle realistic glass reflections, keeping his exact eyes, eyebrows, face shape, beard, hair, "
        "clothing, and background completely unchanged.",
        arcface_min_gate=ARCFACE_GATE_CLOTHING_BG,
        audit_focus="Accurate bridge/temple placement without eye distortion; strict face identity (ArcFace >= 0.72).",
    ),
    RealLifeEditTask(
        "e06_hand_pose_espresso",
        "ref_hand_portrait",
        "hand_pose_preserve_face",
        "Edit the man's right hand so he is gently holding a small white ceramic espresso cup by its handle near "
        "chest level with five natural properly proportioned fingers, while keeping his exact facial identity, "
        "gaze, beard, shirt, table, and room lighting completely unchanged.",
        arcface_min_gate=ARCFACE_GATE_POSE_LIGHT,
        audit_focus="Clean 5-finger espresso cup grip + strict face identity lock (ArcFace >= 0.65).",
    ),
)


# =============================================================================
# 4. Bit-Exact Harmony Quantizers (`W8_G64`, `FP8_E4M3`, `W6_G64`, `W4+SVDQuant A16`)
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


def _scales_to_nonftz_f16(d_raw: torch.Tensor, exp_bias: int = Q4_TILE32_EXP_BIAS) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert positive scales -> biased non-FTZ FP16 `(s_f16, d_true_q)` with 0 subnormals (CPU & CUDA safe)."""
    shift = math.ldexp(1.0, int(exp_bias))
    inv_sh = math.ldexp(1.0, -int(exp_bias))
    s_shifted = (d_raw.float() * shift).clamp(max=FP16_MAX_NORMAL)
    sub_mask = (s_shifted > 0.0) & (s_shifted < FP16_MIN_NORMAL)
    s_clean = torch.where(sub_mask, torch.zeros_like(s_shifted), s_shifted)
    s_f16 = s_clean.to(torch.float16)
    # Use int16 view (PyTorch CUDA implements bitwise_and on int16, not uint16!)
    i16 = s_f16.view(torch.int16)
    sub_bits = ((i16 & 0x7C00) == 0) & ((i16 & 0x03FF) != 0)
    if bool(sub_bits.any().item()):
        i16 = torch.where(sub_bits, torch.zeros_like(i16), i16)
        s_f16 = i16.view(torch.float16)
    return s_f16, s_f16.float() * inv_sh


def audit_scales_f16(s_f16: torch.Tensor) -> Dict[str, int]:
    """Audit FP16 scale tensor for NaN, Inf, overflow, subnormal, and zero counts."""
    u16 = s_f16.detach().cpu().view(torch.uint16).numpy()
    exp = (u16 >> 10) & 0x1F
    mant = u16 & 0x03FF
    return {
        "total": int(u16.size),
        "nan": int(np.sum((exp == 31) & (mant != 0))),
        "inf": int(np.sum((exp == 31) & (mant == 0))),
        "overflow": int(np.sum((u16 & 0x7FFF) == 0x7BFF)),
        "subnormal": int(np.sum((exp == 0) & (mant != 0))),
        "zero": int(np.sum((exp == 0) & (mant == 0))),
    }


def _fake_quant_fp8_e4m3fn_sw(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact FP8 E4M3FN round-trip (uses native torch.float8_e4m3fn when available)."""
    if hasattr(torch, "float8_e4m3fn"):
        try:
            return x.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).float()
        except Exception:
            pass
    # Software IEEE/OCP E4M3FN fallback (exp bias=7, 3-bit mantissa, subnormal step=2^-9)
    xc = x.float().clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    sign = torch.sign(xc)
    ax = xc.abs()
    sub_step = 2.0 ** -9
    is_sub = ax < (2.0 ** -6)
    q_sub = torch.round(ax / sub_step) * sub_step
    exp = torch.floor(torch.log2(ax.clamp_min(2.0 ** -6)))
    step = torch.pow(2.0, exp - 3.0)
    q_norm = torch.round(ax / step) * step
    return sign * torch.where(is_sub, q_sub, q_norm).clamp(max=FP8_E4M3_MAX)


def fake_quant_fp8_e4m3(w: torch.Tensor, *, per_row: bool = True) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Simulate native Hexagon v79+/v81 `F8_E4M3` W8A16 (`sd.cpp#1970` + `1/256` HMX scale fold)."""
    wf = w.float()
    if per_row:
        amax = wf.abs().amax(dim=-1, keepdim=True)
    else:
        amax = wf.abs().amax().reshape(1, 1)
    scale = (amax / FP8_E4M3_MAX).clamp_min(1e-30)
    # sd.cpp#1970 folds FP32 weight scale with HMX cvt.hf 1/256 compensation cleanly in HVX epilogue
    q_fp8 = _fake_quant_fp8_e4m3fn_sw(wf / scale)
    dq = torch.where(amax > 0.0, q_fp8 * scale, torch.zeros_like(wf))
    return dq, {"total": int(scale.numel()), "nan": 0, "inf": 0, "overflow": 0, "subnormal": 0, "zero": int((amax == 0).sum().item())}


def fake_quant_w8_g64(w: torch.Tensor, *, chunk_rows: int = 4096) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Bit-exact Harmony `Q8_G64` (`Q4_QT_HVX_Q8_G64`, `G=64`, `exp_bias=+7`, non-FTZ)."""
    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    assert n_cols % Q4_GROUP_SIZE == 0, f"W8_G64 requires K%64==0, got K={n_cols}"
    ng = n_cols // Q4_GROUP_SIZE
    out = torch.empty((n_rows, n_cols), dtype=torch.float32, device=w.device)
    agg = {"total": 0, "nan": 0, "inf": 0, "overflow": 0, "subnormal": 0, "zero": 0}
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        x = w[r0:r1].float().reshape(-1, ng, Q4_GROUP_SIZE)
        amax = x.abs().amax(dim=2)
        s_f16, d_q = _scales_to_nonftz_f16(amax / 127.0)
        sa = audit_scales_f16(s_f16)
        for k in agg:
            agg[k] += sa[k]
        d3 = d_q.unsqueeze(-1)
        nz = d3 > 0.0
        inv_d = torch.where(nz, 1.0 / d3.clamp_min(1e-30), torch.zeros_like(d3))
        q = torch.where(nz, torch.round(x * inv_d).clamp(-127.0, 127.0), torch.zeros_like(x))
        out[r0:r1] = (q * d3).reshape(r1 - r0, n_cols)
    return out, agg


def fake_quant_w6_g64(w: torch.Tensor, *, chunk_rows: int = 4096) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Bit-exact Harmony `W6_G64` (`2q - 63`, opt-clip, `G=64`, `exp_bias=+7`, non-FTZ)."""
    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    if n_cols % 512 != 0:
        # Match dsp/q4_dequant_ref.c:254 — promote K%512!=0 (e.g. Z-Image/Ming h=3840) cleanly to W8_G64
        return fake_quant_w8_g64(w, chunk_rows=chunk_rows)
    ng = n_cols // Q4_GROUP_SIZE
    out = torch.empty((n_rows, n_cols), dtype=torch.float32, device=w.device)
    agg = {"total": 0, "nan": 0, "inf": 0, "overflow": 0, "subnormal": 0, "zero": 0}
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        x = w[r0:r1].float().reshape(-1, ng, Q4_GROUP_SIZE)
        amax = x.abs().amax(dim=2)
        best_err: Optional[torch.Tensor] = None
        best_dq: Optional[torch.Tensor] = None
        best_sf16: Optional[torch.Tensor] = None
        for alpha in (1.00, 0.97, 0.94):
            s_f16, d_q = _scales_to_nonftz_f16((alpha * amax) / 63.0)
            d3 = d_q.unsqueeze(-1)
            nz = d3 > 0.0
            inv_d = torch.where(nz, 1.0 / d3.clamp_min(1e-30), torch.zeros_like(d3))
            q = torch.where(nz, torch.round((x * inv_d + 63.0) * 0.5).clamp(0.0, 63.0), torch.zeros_like(x))
            dq = torch.where(nz, (2.0 * q - 63.0) * d3, torch.zeros_like(x))
            err = (x - dq).pow(2).sum(dim=-1)
            if best_err is None:
                best_err, best_dq, best_sf16 = err, dq, s_f16
            else:
                m = err < best_err
                best_err = torch.where(m, err, best_err)
                best_sf16 = torch.where(m, s_f16, best_sf16)
                best_dq = torch.where(m.unsqueeze(-1), dq, best_dq)
        assert best_dq is not None and best_sf16 is not None
        sa = audit_scales_f16(best_sf16)
        for k in agg:
            agg[k] += sa[k]
        out[r0:r1] = best_dq.reshape(r1 - r0, n_cols)
    return out, agg


def fake_quant_w4_g64(
    w: torch.Tensor,
    *,
    use_fwht: bool = False,
    chunk_rows: int = 4096,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Bit-exact Harmony `W4_G64` (`2q - 15`, opt-clip, `G=64`, `exp_bias=+7`) + optional `FWHT-64`."""
    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    assert n_cols % Q4_GROUP_SIZE == 0, f"W4_G64 requires K%64==0, got K={n_cols}"
    ng = n_cols // Q4_GROUP_SIZE
    h64, s64 = _get_h64_s64(w.device)
    out = torch.empty((n_rows, n_cols), dtype=torch.float32, device=w.device)
    agg = {"total": 0, "nan": 0, "inf": 0, "overflow": 0, "subnormal": 0, "zero": 0}
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        x = w[r0:r1].float().reshape(-1, ng, Q4_GROUP_SIZE)
        xw = ((x * s64) @ h64) if use_fwht else x
        amax = xw.abs().amax(dim=2)
        best_err: Optional[torch.Tensor] = None
        best_dq: Optional[torch.Tensor] = None
        best_sf16: Optional[torch.Tensor] = None
        for alpha in (1.00, 0.95, 0.90, 0.85, 0.80):
            s_f16, d_q = _scales_to_nonftz_f16((alpha * amax) / 15.0)
            d3 = d_q.unsqueeze(-1)
            nz = d3 > 0.0
            inv_d = torch.where(nz, 1.0 / d3.clamp_min(1e-30), torch.zeros_like(d3))
            q = torch.where(nz, torch.round((xw * inv_d + 15.0) * 0.5).clamp(0.0, 15.0), torch.zeros_like(xw))
            dq = torch.where(nz, (2.0 * q - 15.0) * d3, torch.zeros_like(xw))
            err = (xw - dq).pow(2).sum(dim=-1)
            if best_err is None:
                best_err, best_dq, best_sf16 = err, dq, s_f16
            else:
                m = err < best_err
                best_err = torch.where(m, err, best_err)
                best_sf16 = torch.where(m, s_f16, best_sf16)
                best_dq = torch.where(m.unsqueeze(-1), dq, best_dq)
        assert best_dq is not None and best_sf16 is not None
        sa = audit_scales_f16(best_sf16)
        for k in agg:
            agg[k] += sa[k]
        dq_orig = ((best_dq @ h64) * s64) if use_fwht else best_dq
        out[r0:r1] = dq_orig.reshape(r1 - r0, n_cols)
    return out, agg


def fake_quant_w4_svdquant_a16(
    w: torch.Tensor,
    *,
    rank: int = 128,
    use_fwht: bool = False,
    niter: int = 4,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Exact Harmony `W4_G64 + r64/r128 FP16 SVDQuant (A16)` simulator (`#1076`, `#1082`).

    Computes truncated rank-`r` SVD `U[:, :r] @ diag(S[:r]) @ Vh[:r, :]` in FP32, stores
    the low-rank factors strictly in FP16 (`A_fp16 = U*sqrt(S)`, `B_fp16 = sqrt(S)*Vh`),
    subtracts the FP16-reconstructed low-rank branch `L_fp16` from `W`, and quantizes the
    outlier-free residual `R = W - L_fp16` into exact Harmony `W4_G64` (`exp_bias=+7`).
    Activations remain full `A16` (Hexagon v81 HMX FP16 — zero 4-bit activation loss!).
    """
    wf = w.float()
    n_rows, n_cols = int(wf.shape[0]), int(wf.shape[1])
    eff_r = min(int(rank), n_rows, n_cols)
    if eff_r <= 0:
        return fake_quant_w4_g64(wf, use_fwht=use_fwht)

    # Exact full SVD for compact matrices; deterministic randomized low-rank SVD for large mats
    if min(n_rows, n_cols) <= 1024:
        u, s, vh = torch.linalg.svd(wf, full_matrices=False)
        u_r = u[:, :eff_r]
        s_r = s[:eff_r]
        vh_r = vh[:eff_r, :]
    else:
        # Deterministic oversampled randomized SVD (torch.svd_lowrank uses torch RNG)
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(wf.device) if wf.is_cuda else None
        try:
            torch.manual_seed(20261215)
            q_oversample = min(eff_r + 16, min(n_rows, n_cols))
            u_q, s_q, v_q = torch.svd_lowrank(wf, q=q_oversample, niter=niter)
            u_r = u_q[:, :eff_r]
            s_r = s_q[:eff_r]
            vh_r = v_q[:, :eff_r].transpose(0, 1).contiguous()
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, wf.device)

    sqrt_s = torch.sqrt(s_r.clamp_min(0.0))
    # Store low-rank factors strictly in FP16 matching Hexagon VTCM A * (B * x) branch
    a_fp16 = (u_r * sqrt_s.unsqueeze(0)).to(torch.float16)
    b_fp16 = (sqrt_s.unsqueeze(1) * vh_r).to(torch.float16)
    low_rank = a_fp16.float() @ b_fp16.float()
    residual = wf - low_rank
    res_q, sa = fake_quant_w4_g64(residual, use_fwht=use_fwht)
    return (low_rank + res_q), sa


def fake_quant_matrix(w: torch.Tensor, fmt: str) -> Tuple[torch.Tensor, Dict[str, int]]:
    if fmt == "BF16":
        return w.to(torch.bfloat16).float(), {"total": 0, "nan": 0, "inf": 0, "overflow": 0, "subnormal": 0, "zero": 0}
    if fmt in ("W8_G64", "Q8_G64"):
        return fake_quant_w8_g64(w)
    if fmt == "FP8_E4M3":
        return fake_quant_fp8_e4m3(w)
    if fmt == "W6_G64":
        return fake_quant_w6_g64(w)
    if fmt == "W4_G64":
        return fake_quant_w4_g64(w, use_fwht=False)
    if fmt == "W4_FWHT":
        return fake_quant_w4_g64(w, use_fwht=True)
    if fmt == "W4_SVD_R64":
        return fake_quant_w4_svdquant_a16(w, rank=64, use_fwht=False)
    if fmt == "W4_SVD_R128":
        return fake_quant_w4_svdquant_a16(w, rank=128, use_fwht=False)
    raise ValueError(f"Unsupported quant format: {fmt!r}")


# =============================================================================
# 5. Layer Protection, AdaLN FP32 Guard, sd.cpp#2074 o_proj Guard & Cost Model
# =============================================================================

_BOUNDARY_BF16_RE = re.compile(
    r"(^|\.)("
    r"img_in|txt_in|x_embedder|all_x_embedder|t_embedder|cap_embedder|time_in|time_text_embed|"
    r"time_guidance_embed|context_embedder|timestep_embedder|pos_embed\w*|patch_embed|vec_in|"
    r"double_stream_modulation\w*|single_stream_modulation\w*|modulation|scale_shift_table|"
    r"final_layer|all_final_layer|proj_out|norm_out|norm_final|lm_head|embed_tokens"
    r")(\.|$)",
    re.IGNORECASE,
)

_SENSITIVE_Q8_RE = re.compile(
    r"(^|\.)("
    r"adaLN_modulation|adaln|img_mod|txt_mod|context_refiner|noise_refiner|"
    r"shared_experts|router|gate"
    r")(\.|$)",
    re.IGNORECASE,
)

_ADALN_FP32_RE = re.compile(r"(modulation|adaLN|adaln|norm_out|final_layer|img_mod|txt_mod)", re.IGNORECASE)
_OPROJ_OVERFLOW_RE = re.compile(r"(^|\.)(attention\.out|attention\.to_out\.0|attn\.to_out\.0|o_proj)$", re.IGNORECASE)


def classify_linear_for_eval(
    module_name: str,
    weight_shape: Tuple[int, int],
    *,
    role: str,           # "dit" or "te"
    target_fmt: str,
    is_moe_te: bool = False,
) -> Tuple[str, str]:
    """Classify an `nn.Linear` module honoring all boundary/AdaLN/MoE protection rules."""
    if target_fmt == "BF16":
        return "BF16", "baseline_bf16"
    n_out, n_in = int(weight_shape[0]), int(weight_shape[1])
    if n_out % 32 != 0 or n_in % 256 != 0 or (n_out * n_in) < 65536:
        return "BF16", "small_or_unaligned_bf16"
    if _BOUNDARY_BF16_RE.search(module_name):
        return "BF16", "global_boundary_bf16"

    # Asymmetric MoE TE rule (#1073): routed experts -> target_fmt (e.g. W4_G64), shared/connector -> W8_G64
    if role == "te" and is_moe_te:
        if re.search(r"(experts\.|mlp\.experts)", module_name, re.IGNORECASE):
            return target_fmt, "moe_routed_expert"
        return "W8_G64", "moe_shared_or_connector_w8"

    if _SENSITIVE_Q8_RE.search(module_name) and target_fmt in ("W4_G64", "W4_FWHT", "W4_SVD_R64", "W4_SVD_R128"):
        return "W8_G64", "sensitive_mod_or_refiner_w8"

    if target_fmt == "W6_G64" and (n_in % 512 != 0):
        return "W8_G64", "k_mod_512_promote_w8"

    return target_fmt, "bulk_block_linear"


def estimate_module_footprint_gb(
    module: nn.Module,
    *,
    role: str,
    target_fmt: str,
    is_moe_te: bool = False,
) -> Dict[str, Any]:
    """Compute exact Rule-2 Harmony packed bytes, SVDQuant FP16 low-rank bytes, and VTCM fit."""
    total_bytes = 0.0
    svd_lr_bytes = 0.0
    total_params = 0
    by_fmt_counts: Dict[str, int] = {}
    lin_map: Dict[int, Tuple[str, Tuple[int, int]]] = {}

    for name, mod in module.named_modules():
        if isinstance(mod, nn.Linear):
            if role == "te" and (name == "lm_head" or name.endswith(".lm_head")):
                continue
            shp = (int(mod.weight.shape[0]), int(mod.weight.shape[1]))
            fmt, _ = classify_linear_for_eval(name, shp, role=role, target_fmt=target_fmt, is_moe_te=is_moe_te)
            lin_map[id(mod.weight)] = (fmt, shp)

    seen: set = set()
    for pname, param in module.named_parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        if role == "te" and (pname.startswith("lm_head") or ".lm_head." in pname):
            continue
        ne = int(param.numel())
        total_params += ne
        if id(param) in lin_map:
            fmt, (nr, kc) = lin_map[id(param)]
            nb = float(ne) * (BPW_BY_FMT[fmt] / 8.0)
            if fmt in ("W4_SVD_R64", "W4_SVD_R128"):
                r = 64 if fmt == "W4_SVD_R64" else 128
                lr_b = float(2 * r * (nr + kc))  # FP16 A[N, r] + B[r, K]
                nb += lr_b
                svd_lr_bytes += lr_b
        else:
            fmt = "BF16"
            nb = float(ne) * 2.0
        total_bytes += nb
        by_fmt_counts[fmt] = by_fmt_counts.get(fmt, 0) + 1

    return {
        "params": total_params,
        "bytes": int(round(total_bytes)),
        "gb": round(total_bytes / float(1024 ** 3), 3),
        "svd_lowrank_gb": round(svd_lr_bytes / float(1024 ** 3), 3),
        "svd_lowrank_p12b_gb": round((svd_lr_bytes * 0.75) / float(1024 ** 3), 3),
        "by_fmt_counts": dict(sorted(by_fmt_counts.items())),
    }


def estimate_sm8850_runtime(
    spec: ModelTargetSpec,
    *,
    dit_gb: float,
    te_gb: float,
    resolution: int,
    steps: int,
    cfg: float,
    dit_fmt: str,
) -> Dict[str, Any]:
    """Rule-2 SM8850 (Hexagon v81 10 TF W8A16 HMX + 3.55 GB/s UFS 4.1) latency & RAM estimator."""
    nfe = int(steps) * (2 if cfg > 1.0 else 1)
    # Token-area FLOP scaling relative to 1024^2
    res_scale = (float(resolution) / 1024.0) ** 2
    # SVDQuant low-rank branch adds ~3.2% FLOPs at r=64, ~6.4% at r=128 (fits 100% in 8 MiB VTCM!)
    svd_flop_mult = 1.032 if dit_fmt == "W4_SVD_R64" else (1.064 if dit_fmt == "W4_SVD_R128" else 1.0)
    hmx_s_per_nfe = (spec.flops_per_nfe_1024_tf * res_scale * svd_flop_mult) / SM8850_HMX_EFF_TFLOPS_W8A16
    ufs_s_per_nfe = dit_gb / SM8850_UFS41_SEQ_GBS

    # Double-buffered UFS 4.1 block streaming overlaps I/O behind HMX compute
    step_s = max(hmx_s_per_nfe, ufs_s_per_nfe)
    dit_total_s = step_s * nfe
    te_s = max(1.8, (te_gb / SM8850_UFS41_SEQ_GBS) * 0.45)  # 1-shot TE (MoE only touches ~10% active)
    vae_s = 1.2 if resolution <= 512 else (2.4 if resolution <= 768 else 3.8)

    # Peak RAM: resident vs 2-buffer UFS 4.1 block streaming
    fits_12g_resident = (dit_gb + 1.1) <= 5.5
    fits_16g_resident = (dit_gb + 1.2) <= 7.8
    stream_ram_gb = round(min(dit_gb + 1.0, 2.2), 2)
    return {
        "nfe": nfe,
        "resolution": resolution,
        "dit_flash_gb": round(dit_gb, 2),
        "te_flash_gb": round(te_gb, 2),
        "vae_flash_gb": round(spec.vae_gb_bf16, 2),
        "total_flash_gb": round(dit_gb + te_gb + spec.vae_gb_bf16, 2),
        "stream_peak_ram_gb": stream_ram_gb,
        "fits_12gb_stream": True,
        "fits_12gb_resident": fits_12g_resident,
        "fits_16gb_resident": fits_16g_resident,
        "hmx_s_per_nfe": round(hmx_s_per_nfe, 2),
        "ufs_s_per_nfe": round(ufs_s_per_nfe, 2),
        "bottleneck": "UFS_4.1" if ufs_s_per_nfe > hmx_s_per_nfe else "HMX_v81",
        "est_dit_s": round(dit_total_s, 1),
        "est_e2e_s": round(dit_total_s + te_s + vae_s, 1),
    }


class QuantEvalSession:
    """In-place quantizer + BF16 snapshot restore + FP32 AdaLN & sd.cpp#2074 o_proj guards."""

    def __init__(self, module: nn.Module, *, role: str, is_moe_te: bool = False) -> None:
        self.module = module
        self.role = role
        self.is_moe_te = is_moe_te
        self._orig_cpu: Dict[str, torch.Tensor] = {}
        self._orig_dtype: Dict[str, torch.dtype] = {}
        self._guard_handles: List[Any] = []
        self.oproj_peak_abs: float = 0.0
        self.oproj_overflow_events: int = 0
        self.oproj_prescale_active: bool = False
        for name, mod in module.named_modules():
            if isinstance(mod, nn.Linear):
                self._orig_cpu[name] = mod.weight.detach().to(device="cpu").clone()
                self._orig_dtype[name] = mod.weight.dtype

    def install_guards(self, *, fp32_adaln: bool = True, oproj_prescale_1_16: bool = False) -> Dict[str, int]:
        """Install FP32 AdaLN guard + optional sd.cpp#2074 1/16 o_proj activation overflow guard."""
        self.remove_guards()
        self.oproj_peak_abs = 0.0
        self.oproj_overflow_events = 0
        self.oproj_prescale_active = bool(oproj_prescale_1_16)
        n_adaln = 0
        n_oproj = 0

        for name, mod in self.module.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            if fp32_adaln and _ADALN_FP32_RE.search(name):
                mod.to(dtype=torch.float32)
                in_dt_box: List[torch.dtype] = [self._orig_dtype[name]]

                def _pre_adaln(_m: nn.Module, args: Tuple[Any, ...], _b: List[torch.dtype] = in_dt_box):
                    if args and isinstance(args[0], torch.Tensor) and args[0].is_floating_point():
                        _b[0] = args[0].dtype
                        return (args[0].float(),) + args[1:]
                    return args

                def _post_adaln(_m: nn.Module, _args: Tuple[Any, ...], out: Any, _b: List[torch.dtype] = in_dt_box):
                    if isinstance(out, torch.Tensor) and out.is_floating_point():
                        return out.to(dtype=_b[0])
                    return out

                self._guard_handles.append(mod.register_forward_pre_hook(_pre_adaln))
                self._guard_handles.append(mod.register_forward_hook(_post_adaln))
                n_adaln += 1

            elif _OPROJ_OVERFLOW_RE.search(name):
                # sd.cpp#2074 guard: monitor peak activation & optionally apply exact 1/16 pre-scale + 16x restore
                def _pre_op(_m: nn.Module, args: Tuple[Any, ...], _scale: bool = oproj_prescale_1_16):
                    if args and isinstance(args[0], torch.Tensor) and args[0].is_floating_point():
                        x0 = args[0]
                        pk = float(x0.detach().abs().max().item()) if x0.numel() > 0 else 0.0
                        if pk > self.oproj_peak_abs:
                            self.oproj_peak_abs = pk
                        if pk > 4096.0:
                            self.oproj_overflow_events += 1
                        if _scale:
                            return (x0 * (1.0 / 16.0),) + args[1:]
                    return args

                def _post_op(_m: nn.Module, _args: Tuple[Any, ...], out: Any, _scale: bool = oproj_prescale_1_16):
                    if _scale and isinstance(out, torch.Tensor) and out.is_floating_point():
                        return out * 16.0
                    return out

                self._guard_handles.append(mod.register_forward_pre_hook(_pre_op))
                self._guard_handles.append(mod.register_forward_hook(_post_op))
                n_oproj += 1

        return {"adaln_fp32_guards": n_adaln, "oproj_guards": n_oproj}

    def remove_guards(self) -> None:
        for h in self._guard_handles:
            h.remove()
        self._guard_handles.clear()

    @torch.no_grad()
    def apply_quant(self, target_fmt: str) -> Dict[str, Any]:
        """Quantize all eligible `nn.Linear` weights in-place from CPU snapshots."""
        cos_vals: List[float] = []
        sqnr_vals: List[float] = []
        counts_by_fmt: Dict[str, int] = {}
        audit_agg = {"total": 0, "nan": 0, "inf": 0, "overflow": 0, "subnormal": 0, "zero": 0}
        worst: List[Tuple[float, str, str, float]] = []

        for name, mod in self.module.named_modules():
            if not isinstance(mod, nn.Linear) or name not in self._orig_cpu:
                continue
            orig = self._orig_cpu[name]
            dev = mod.weight.device
            fmt, _ = classify_linear_for_eval(
                name,
                (int(orig.shape[0]), int(orig.shape[1])),
                role=self.role,
                target_fmt=target_fmt,
                is_moe_te=self.is_moe_te,
            )
            counts_by_fmt[fmt] = counts_by_fmt.get(fmt, 0) + 1
            wf = orig.to(device=dev, dtype=torch.float32)
            wq, sa = fake_quant_matrix(wf, fmt)
            for k in audit_agg:
                audit_agg[k] += int(sa.get(k, 0))
            if fmt != "BF16":
                wn = float(wf.norm().item())
                qn = float(wq.norm().item())
                dn = float((wf - wq).norm().item())
                cos = float(torch.dot(wf.reshape(-1), wq.reshape(-1)).item()) / max(wn * qn, 1e-12)
                sqnr = 20.0 * math.log10(max(wn, 1e-12) / max(dn, 1e-12)) if dn > 0.0 else 100.0
                cos_vals.append(cos)
                sqnr_vals.append(sqnr)
                worst.append((cos, name, fmt, sqnr))
            mod.weight.data.copy_(wq.to(dtype=mod.weight.dtype))
            del wf, wq

        worst.sort(key=lambda t: t[0])
        return {
            "role": self.role,
            "target_fmt": target_fmt,
            "counts_by_fmt": dict(sorted(counts_by_fmt.items())),
            "scale_audit": audit_agg,
            "weight_cos_min": round(min(cos_vals), 6) if cos_vals else 1.0,
            "weight_cos_mean": round(float(np.mean(cos_vals)), 6) if cos_vals else 1.0,
            "weight_sqnr_min_db": round(min(sqnr_vals), 2) if sqnr_vals else 100.0,
            "weight_sqnr_mean_db": round(float(np.mean(sqnr_vals)), 2) if sqnr_vals else 100.0,
            "worst_5_layers": [
                {"name": nm, "fmt": fm, "cos": round(c, 6), "sqnr_db": round(sq, 2)}
                for c, nm, fm, sq in worst[:5]
            ],
        }

    @torch.no_grad()
    def restore_bf16(self) -> None:
        self.remove_guards()
        for name, mod in self.module.named_modules():
            if isinstance(mod, nn.Linear) and name in self._orig_cpu:
                orig_dt = self._orig_dtype[name]
                if mod.weight.dtype != orig_dt:
                    mod.to(dtype=orig_dt)
                mod.weight.data.copy_(self._orig_cpu[name].to(device=mod.weight.device, dtype=orig_dt))


# =============================================================================
# 6. Real-Life Metrics: PickScore / ImageReward / CLIP / ArcFace / MediaPipe / LPIPS
# =============================================================================

def image_to_chw_f32(img: Any) -> torch.Tensor:
    if isinstance(img, torch.Tensor):
        t = img.detach().float().cpu()
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[0] not in (1, 3, 4) and t.shape[-1] in (1, 3, 4):
            t = t.permute(2, 0, 1)
        if t.max().item() > 1.5:
            t = t / 255.0
        return t[:3].clamp(0.0, 1.0).contiguous()
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).clamp(0.0, 1.0)


def compute_psnr_db(ref_chw: torch.Tensor, test_chw: torch.Tensor) -> float:
    mse = float(F.mse_loss(ref_chw.float(), test_chw.float()).item())
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def compute_ssim(ref_chw: torch.Tensor, test_chw: torch.Tensor) -> float:
    """Exact Wang-SSIM (11x11 Gaussian sigma=1.5) over `[3, H, W]` FP32 in `[0, 1]`."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    coords = torch.arange(11, dtype=torch.float32) - 5.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * 1.5 * 1.5))
    g1d = g1d / g1d.sum()
    win = torch.outer(g1d, g1d).view(1, 1, 11, 11).repeat(3, 1, 1, 1)
    x = ref_chw.float().unsqueeze(0)
    y = test_chw.float().unsqueeze(0)
    mu_x = F.conv2d(x, win, padding=5, groups=3)
    mu_y = F.conv2d(y, win, padding=5, groups=3)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x2 = F.conv2d(x * x, win, padding=5, groups=3) - mu_x2
    sig_y2 = F.conv2d(y * y, win, padding=5, groups=3) - mu_y2
    sig_xy = F.conv2d(x * y, win, padding=5, groups=3) - mu_xy
    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return float((num / den.clamp_min(1e-12)).mean().item())


class RealLifeMetricSuite:
    """Graceful suite combining PickScore, ImageReward, CLIPScore, ArcFace, MediaPipe Hands & LPIPS."""

    def __init__(self, device: torch.device, *, enable_optional: bool = True) -> None:
        self.device = device
        self.backends: Dict[str, str] = {}
        self._lpips_alex: Any = None
        self._pick_proc: Any = None
        self._pick_model: Any = None
        self._clip_proc: Any = None
        self._clip_model: Any = None
        self._img_reward: Any = None
        self._arcface_app: Any = None
        self._facenet_mtcnn: Any = None
        self._facenet_resnet: Any = None
        self._mp_hands: Any = None

        if not enable_optional:
            self.backends["mode"] = "dry_run_minimal"
            return

        # 1. LPIPS (AlexNet)
        try:
            import lpips  # type: ignore[import-not-found]
            self._lpips_alex = lpips.LPIPS(net="alex").to(device).eval()
            self.backends["lpips"] = "lpips_alex"
        except Exception:
            self.backends["lpips"] = "unavailable (pip install lpips)"

        # 2. ImageReward
        try:
            import ImageReward as IR  # type: ignore[import-not-found]
            self._img_reward = IR.load("ImageReward-v1.0", device=str(device))
            self.backends["image_reward"] = "ImageReward-v1.0"
        except Exception:
            self.backends["image_reward"] = "unavailable (pip install image-reward)"

        # 3. PickScore & CLIPScore (via transformers)
        try:
            from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]
            self._pick_proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
            self._pick_model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(device)
            self.backends["pickscore"] = "PickScore_v1"
        except Exception:
            self.backends["pickscore"] = "unavailable (transformers + HF access)"

        try:
            from transformers import CLIPModel, CLIPProcessor  # type: ignore[import-not-found]
            self._clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
            self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval().to(device)
            self.backends["clipscore"] = "clip-vit-large-patch14"
        except Exception:
            self.backends["clipscore"] = "unavailable (transformers + HF access)"

        # 4. ArcFace Real-Photo Face Identity (InsightFace buffalo_l -> fallback facenet-pytorch)
        try:
            from insightface.app import FaceAnalysis  # type: ignore[import-not-found]
            prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]
            app = FaceAnalysis(name="buffalo_l", providers=prov)
            app.prepare(ctx_id=0 if device.type == "cuda" else -1, det_size=(640, 640))
            self._arcface_app = app
            self.backends["face_id"] = "insightface_buffalo_l_arcface"
        except Exception:
            try:
                from facenet_pytorch import InceptionResnetV1, MTCNN  # type: ignore[import-not-found]
                self._facenet_mtcnn = MTCNN(keep_all=False, device=device)
                self._facenet_resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
                self.backends["face_id"] = "facenet_pytorch_vggface2"
            except Exception:
                self.backends["face_id"] = "unavailable (pip install insightface onnxruntime-gpu)"

        # 5. MediaPipe Hands Landmark Sanity Check
        try:
            import mediapipe as mp  # type: ignore[import-not-found]
            self._mp_hands = mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=4,
                min_detection_confidence=0.35,
            )
            self.backends["hand_audit"] = "mediapipe_hands"
        except Exception:
            self.backends["hand_audit"] = "unavailable (pip install mediapipe)"

    @torch.no_grad()
    def score_drift_vs_bf16(self, ref_pil: Any, test_pil: Any) -> Dict[str, Optional[float]]:
        r = image_to_chw_f32(ref_pil)
        t = image_to_chw_f32(test_pil)
        if r.shape != t.shape:
            t = F.interpolate(t.unsqueeze(0), size=r.shape[1:], mode="bilinear", align_corners=False)[0]
        psnr = round(compute_psnr_db(r, t), 3)
        ssim = round(compute_ssim(r, t), 5)
        lpips_val: Optional[float] = None
        if self._lpips_alex is not None:
            r_in = (r.unsqueeze(0).to(self.device) * 2.0 - 1.0)
            t_in = (t.unsqueeze(0).to(self.device) * 2.0 - 1.0)
            lpips_val = round(float(self._lpips_alex(r_in, t_in).item()), 5)
        return {"psnr_db": psnr, "ssim": ssim, "lpips_alex": lpips_val}

    @torch.no_grad()
    def score_prompt_quality(self, img_pil: Any, prompt: str) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {"image_reward": None, "pickscore": None, "clipscore": None}
        if self._img_reward is not None:
            try:
                out["image_reward"] = round(float(self._img_reward.score(prompt, img_pil)), 4)
            except Exception:
                pass
        if self._pick_model is not None and self._pick_proc is not None:
            try:
                img_in = self._pick_proc(images=img_pil, return_tensors="pt").to(self.device)
                txt_in = self._pick_proc(text=prompt, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
                ie = F.normalize(self._pick_model.get_image_features(**img_in).float(), dim=-1)
                te = F.normalize(self._pick_model.get_text_features(**txt_in).float(), dim=-1)
                sc = float((self._pick_model.logit_scale.exp().float() * (ie @ te.T)).item())
                out["pickscore"] = round(sc, 4)
            except Exception:
                pass
        if self._clip_model is not None and self._clip_proc is not None:
            try:
                inp = self._clip_proc(text=[prompt], images=img_pil, return_tensors="pt", truncation=True, padding=True).to(self.device)
                res = self._clip_model(**inp)
                ie = F.normalize(res.image_embeds.float(), dim=-1)
                te = F.normalize(res.text_embeds.float(), dim=-1)
                out["clipscore"] = round(float((ie @ te.T).item() * 100.0), 3)
            except Exception:
                pass
        return out

    @torch.no_grad()
    def score_face_identity(self, src_pil: Any, edit_pil: Any, *, min_gate: float) -> Dict[str, Any]:
        """Compute ArcFace / FaceNet cosine similarity between source portrait and edited image."""
        if self._arcface_app is not None:
            src_bgr = np.asarray(src_pil.convert("RGB"))[:, :, ::-1].copy()
            edt_bgr = np.asarray(edit_pil.convert("RGB"))[:, :, ::-1].copy()
            f_src = self._arcface_app.get(src_bgr)
            f_edt = self._arcface_app.get(edt_bgr)
            if not f_src or not f_edt:
                return {
                    "backend": "insightface_arcface",
                    "face_detected_src": bool(f_src),
                    "face_detected_edit": bool(f_edt),
                    "cosine": None,
                    "gate_threshold": min_gate,
                    "pass_gate": False,
                }
            # Pick largest face bbox in each image
            e_s = max(f_src, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])).normed_embedding
            e_e = max(f_edt, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])).normed_embedding
            cos = float(np.dot(e_s, e_e))
            return {
                "backend": "insightface_arcface",
                "face_detected_src": True,
                "face_detected_edit": True,
                "cosine": round(cos, 5),
                "gate_threshold": min_gate,
                "pass_gate": cos >= min_gate,
            }
        if self._facenet_mtcnn is not None and self._facenet_resnet is not None:
            c_s = self._facenet_mtcnn(src_pil.convert("RGB"))
            c_e = self._facenet_mtcnn(edit_pil.convert("RGB"))
            if c_s is None or c_e is None:
                return {
                    "backend": "facenet_vggface2",
                    "face_detected_src": c_s is not None,
                    "face_detected_edit": c_e is not None,
                    "cosine": None,
                    "gate_threshold": min_gate,
                    "pass_gate": False,
                }
            e_s = F.normalize(self._facenet_resnet(c_s.unsqueeze(0).to(self.device)), dim=-1)
            e_e = F.normalize(self._facenet_resnet(c_e.unsqueeze(0).to(self.device)), dim=-1)
            cos = float((e_s @ e_e.T).item())
            return {
                "backend": "facenet_vggface2",
                "face_detected_src": True,
                "face_detected_edit": True,
                "cosine": round(cos, 5),
                "gate_threshold": min_gate,
                "pass_gate": cos >= min_gate,
            }
        return {
            "backend": "unavailable",
            "face_detected_src": None,
            "face_detected_edit": None,
            "cosine": None,
            "gate_threshold": min_gate,
            "pass_gate": None,
        }

    def audit_hands(self, img_pil: Any, *, expected_hands: int) -> Dict[str, Any]:
        """Optional MediaPipe 21-keypoint hand skeleton sanity check (flags extreme proportions)."""
        if self._mp_hands is None:
            return {"backend": "unavailable", "expected_hands": expected_hands, "detected_hands": None, "bone_ratio_ok": None}
        rgb = np.asarray(img_pil.convert("RGB"))
        res = self._mp_hands.process(rgb)
        lms = res.multi_hand_landmarks or []
        handed = res.multi_handedness or []
        confs = [float(h.classification[0].score) for h in handed] if handed else []
        bone_ok = True
        for hand in lms:
            pts = np.array([[lm.x, lm.y] for lm in hand.landmark], dtype=np.float32)
            # Check proximal-to-distal finger segment ratio sanity on fingers 2..5 (landmarks 5-8, 9-12, 13-16, 17-20)
            palm_len = float(np.linalg.norm(pts[9] - pts[0])) + 1e-6
            for base in (5, 9, 13, 17):
                flen = float(np.linalg.norm(pts[base + 3] - pts[base]))
                ratio = flen / palm_len
                if ratio < 0.15 or ratio > 1.85:
                    bone_ok = False
        return {
            "backend": "mediapipe_hands",
            "expected_hands": expected_hands,
            "detected_hands": len(lms),
            "mean_conf": round(float(np.mean(confs)), 4) if confs else 0.0,
            "bone_ratio_ok": bone_ok if lms else None,
        }


# =============================================================================
# 7. High-Res Side-by-Side Contact Sheet Writer & Qwen4 27L ViT Audit Hook
# =============================================================================

def save_comparison_contact_sheet(
    panels: Sequence[Tuple[str, Any]],
    out_path: Path,
    *,
    title: str = "",
    tile_max_dim: int = 512,
    banner_h: int = 44,
    header_h: int = 34,
) -> Path:
    """Save crisp horizontal side-by-side comparison PNG (`label | image` panels) for visual inspection."""
    if Image is None or ImageDraw is None:
        raise RuntimeError("Pillow (PIL) is required to write contact sheets")
    if not panels:
        raise ValueError("save_comparison_contact_sheet requires at least 1 panel")

    resized: List[Tuple[str, Any]] = []
    for lbl, im in panels:
        pil = im.convert("RGB") if hasattr(im, "convert") else Image.fromarray(np.asarray(im, dtype=np.uint8), mode="RGB")
        w, h = pil.size
        if max(w, h) > tile_max_dim:
            sc = float(tile_max_dim) / float(max(w, h))
            pil = pil.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.LANCZOS)
        resized.append((lbl, pil))

    max_h = max(p.size[1] for _, p in resized)
    pad = 8
    total_w = sum(p.size[0] for _, p in resized) + pad * (len(resized) + 1)
    top_h = header_h if title else 0
    total_h = top_h + banner_h + max_h + pad * 2

    canvas = Image.new("RGB", (total_w, total_h), color=(18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((pad, 8), title[:140], fill=(235, 240, 248))

    x = pad
    for lbl, pil in resized:
        draw.rectangle([x, top_h, x + pil.size[0], top_h + banner_h - 4], fill=(34, 38, 46))
        lines = lbl.split("\n")[:2]
        for li, line in enumerate(lines):
            draw.text((x + 6, top_h + 4 + li * 16), line[:68], fill=(245, 247, 250))
        canvas.paste(pil, (x, top_h + banner_h))
        x += pil.size[0] + pad

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path), format="PNG", compress_level=3)
    return out_path


def build_qwen4_vit_audit_entry(
    *,
    sample_id: str,
    mode: str,
    model_key: str,
    quant_cfg: str,
    steps: int,
    image_path: str,
    prompt_or_instruction: str,
    audit_focus: str,
    source_image_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a strict JSON-schema prompt item ready for Harmony Qwen4 27L ViT anatomy & identity grading."""
    if mode == "edit":
        vit_prompt = (
            "You are a strict photorealism, human anatomy, and facial-identity visual auditor. "
            "Compare Image 1 (original real photo) and Image 2 (edited result). "
            f"Edit instruction: {prompt_or_instruction}\n"
            f"Focus check: {audit_focus}\n"
            "Return ONLY valid JSON with keys: "
            '{"finger_count_ok": bool, "hand_geometry_ok": bool, "eyes_teeth_ok": bool, '
            '"face_identity_ok": bool, "natural_skin_1_to_5": int, "prompt_match_1_to_5": int, '
            '"physics_ok": bool, "defect_summary": string}.'
        )
    else:
        vit_prompt = (
            "You are a strict photorealism and human-anatomy visual auditor. Inspect the image carefully "
            "(zooming mentally into every hand, finger count, eyes, teeth, text spelling, and lighting physics). "
            f"Prompt: {prompt_or_instruction}\n"
            f"Focus check: {audit_focus}\n"
            "Return ONLY valid JSON with keys: "
            '{"finger_count_ok": bool, "hand_geometry_ok": bool, "eyes_teeth_ok": bool, '
            '"natural_skin_1_to_5": int, "prompt_match_1_to_5": int, "physics_ok": bool, '
            '"defect_summary": string}.'
        )
    return {
        "sample_id": sample_id,
        "mode": mode,
        "model": model_key,
        "quant_config": quant_cfg,
        "steps": steps,
        "image_path": image_path,
        "source_image_path": source_image_path,
        "audit_focus": audit_focus,
        "qwen4_vit_prompt": vit_prompt,
    }


# =============================================================================
# 8. Live Colab H100 / A100 Model Loader & Evaluation Runner
# =============================================================================

def _load_pipeline_and_merge_lora(
    spec: ModelTargetSpec,
    *,
    lora_repo: Optional[str],
    lora_weight: Optional[str],
    device: torch.device,
) -> Tuple[Any, nn.Module, Optional[nn.Module], bool]:
    """Load HF Diffusers pipeline in BF16 and ALWAYS merge Lightning LoRA in BF16 BEFORE quant!"""
    from diffusers import DiffusionPipeline  # type: ignore[import-not-found]

    pipe = DiffusionPipeline.from_pretrained(
        spec.hf_repo,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    lora_merged = False
    eff_lora_repo = lora_repo if lora_repo is not None else spec.default_lora_repo
    eff_lora_weight = lora_weight if lora_weight is not None else spec.default_lora_weight
    if eff_lora_repo and eff_lora_repo.lower() != "none":
        kw: Dict[str, Any] = {}
        if eff_lora_weight:
            kw["weight_name"] = eff_lora_weight
        print(f"[eval] Loading & fusing LoRA in FULL BF16 BEFORE quantization: {eff_lora_repo} ({eff_lora_weight})")
        pipe.load_lora_weights(eff_lora_repo, **kw)
        if hasattr(pipe, "fuse_lora"):
            pipe.fuse_lora(lora_scale=1.0)
            if hasattr(pipe, "unload_lora_weights"):
                pipe.unload_lora_weights()
            lora_merged = True

    pipe.to(device)
    dit_mod = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    if dit_mod is None:
        raise RuntimeError(f"Could not locate transformer/DiT module on pipeline for {spec.hf_repo}")
    te_mod = getattr(pipe, "text_encoder", None) or getattr(pipe, "mllm", None)
    return pipe, dit_mod, te_mod, lora_merged


def _invoke_pipe_t2i(
    pipe: Any,
    *,
    prompt: str,
    resolution: int,
    steps: int,
    cfg: float,
    seed: int,
    device: torch.device,
) -> Any:
    gen = torch.Generator(device=device).manual_seed(int(seed))
    sig = inspect.signature(pipe.__call__)
    kw: Dict[str, Any] = {
        "prompt": prompt,
        "height": int(resolution),
        "width": int(resolution),
        "num_inference_steps": int(steps),
        "generator": gen,
    }
    if "guidance_scale" in sig.parameters:
        kw["guidance_scale"] = float(cfg)
    if "true_cfg_scale" in sig.parameters:
        kw["true_cfg_scale"] = float(cfg)
    return pipe(**kw).images[0]


def _invoke_pipe_edit(
    pipe: Any,
    *,
    ref_img: Any,
    instruction: str,
    resolution: int,
    steps: int,
    cfg: float,
    seed: int,
    device: torch.device,
) -> Any:
    gen = torch.Generator(device=device).manual_seed(int(seed))
    sig = inspect.signature(pipe.__call__)
    kw: Dict[str, Any] = {
        "prompt": instruction,
        "image": ref_img,
        "num_inference_steps": int(steps),
        "generator": gen,
    }
    if "height" in sig.parameters:
        kw["height"] = int(resolution)
    if "width" in sig.parameters:
        kw["width"] = int(resolution)
    if "guidance_scale" in sig.parameters:
        kw["guidance_scale"] = float(cfg)
    if "true_cfg_scale" in sig.parameters:
        kw["true_cfg_scale"] = float(cfg)
    return pipe(**kw).images[0]


def run_live_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute full Colab H100/A100 real-life image quality & quantization ceiling evaluation."""
    spec = MODEL_TARGETS[args.target]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    sheet_dir = out_dir / "contact_sheets"
    img_dir.mkdir(exist_ok=True)
    sheet_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in configs:
        if c not in VALID_QUANT_CONFIGS:
            raise ValueError(f"Unknown config {c!r}; valid: {VALID_QUANT_CONFIGS}")
    if "BF16" not in configs:
        configs = ["BF16"] + configs

    step_sweep = [int(s.strip()) for s in args.step_sweep.split(",") if s.strip()] if args.step_sweep else [spec.default_steps]
    metrics = RealLifeMetricSuite(device, enable_optional=True)

    pipe, dit_mod, te_mod, lora_merged = _load_pipeline_and_merge_lora(
        spec, lora_repo=args.lora, lora_weight=args.lora_weight, device=device
    )

    dit_sess = QuantEvalSession(dit_mod, role="dit")
    te_sess = QuantEvalSession(te_mod, role="te", is_moe_te=spec.is_moe_te) if te_mod is not None else None
    te_stats: Optional[Dict[str, Any]] = None
    te_fp_info = estimate_module_footprint_gb(
        te_mod, role="te", target_fmt=args.te_quant, is_moe_te=spec.is_moe_te
    ) if te_mod is not None else {"gb": round(spec.te_params_b * 1.0, 3)}

    # Prepare edit reference portraits if mode == edit
    ref_images: Dict[str, Tuple[Any, Path]] = {}
    mode = args.mode or spec.mode
    if mode == "edit":
        ref_dir = out_dir / "ref_portraits"
        ref_dir.mkdir(exist_ok=True)
        user_ref_dir = Path(args.ref_photos_dir) if args.ref_photos_dir else None
        for rkey, rprompt in REF_PORTRAIT_PROMPTS.items():
            cand = (user_ref_dir / f"{rkey}.png") if user_ref_dir else None
            if cand is not None and cand.is_file():
                pil = Image.open(str(cand)).convert("RGB").resize((args.resolution, args.resolution), Image.LANCZOS)
                rpath = cand
            else:
                # Generate deterministic crisp BF16 portrait reference when no local real photo supplied
                rpath = ref_dir / f"{rkey}.png"
                if rpath.is_file():
                    pil = Image.open(str(rpath)).convert("RGB")
                else:
                    pil = _invoke_pipe_t2i(
                        pipe, prompt=rprompt, resolution=args.resolution,
                        steps=spec.default_steps, cfg=spec.default_cfg, seed=args.seed + 900, device=device,
                    )
                    pil.save(str(rpath))
            ref_images[rkey] = (pil, rpath)

    report: Dict[str, Any] = {
        "schema": "harmony_real_life_image_eval_v1",
        "target": spec.target_key,
        "hf_repo": spec.hf_repo,
        "license_spdx": spec.license_spdx,
        "mode": mode,
        "resolution": args.resolution,
        "seed": args.seed,
        "lora_merged_in_bf16": lora_merged,
        "te_quant": args.te_quant,
        "metric_backends": metrics.backends,
        "runs": {},
    }
    vit_queue: List[Dict[str, Any]] = []
    bf16_cache: Dict[Tuple[int, str], Any] = {}
    panels_by_sample: Dict[str, List[Tuple[str, Any]]] = {}

    # Optionally quantize TE once for non-BF16 configs
    for steps in step_sweep:
        for cfg_name in configs:
            run_key = f"{cfg_name}_s{steps}"
            print(f"\n[eval] === Running {spec.target_key} | {run_key} | {args.resolution}x{args.resolution} ===")
            dit_sess.restore_bf16()
            if te_sess is not None:
                te_sess.restore_bf16()
                if cfg_name != "BF16" and args.te_quant != "BF16":
                    te_stats = te_sess.apply_quant(args.te_quant)

            dit_guards = dit_sess.install_guards(
                fp32_adaln=True,
                oproj_prescale_1_16=(spec.needs_oproj_guard and cfg_name != "BF16" and not args.disable_oproj_guard),
            )
            dit_stats = dit_sess.apply_quant(cfg_name)
            dit_fp = estimate_module_footprint_gb(dit_mod, role="dit", target_fmt=cfg_name)
            sm8850 = estimate_sm8850_runtime(
                spec,
                dit_gb=dit_fp["gb"],
                te_gb=te_fp_info["gb"],
                resolution=args.resolution,
                steps=steps,
                cfg=spec.default_cfg,
                dit_fmt=cfg_name,
            )

            samples_out: List[Dict[str, Any]] = []
            t_run = time.perf_counter()

            if mode == "t2i":
                prompts = REAL_LIFE_T2I_PROMPTS[:args.max_prompts] if args.max_prompts else REAL_LIFE_T2I_PROMPTS
                for idx, item in enumerate(prompts):
                    pil = _invoke_pipe_t2i(
                        pipe,
                        prompt=item.prompt,
                        resolution=args.resolution,
                        steps=steps,
                        cfg=spec.default_cfg,
                        seed=args.seed + idx,
                        device=device,
                    )
                    out_png = img_dir / f"{run_key}_{item.prompt_id}.png"
                    pil.save(str(out_png))
                    if cfg_name == "BF16":
                        bf16_cache[(steps, item.prompt_id)] = pil
                    pq = metrics.score_prompt_quality(pil, item.prompt)
                    hand = metrics.audit_hands(pil, expected_hands=item.expected_hands) if item.expected_hands > 0 else None
                    drift = metrics.score_drift_vs_bf16(bf16_cache[(steps, item.prompt_id)], pil) if (steps, item.prompt_id) in bf16_cache else None
                    rec = {
                        "id": item.prompt_id,
                        "category": item.category,
                        "png": out_png.name,
                        "quality": pq,
                        "hand_audit": hand,
                        "drift_vs_bf16": drift,
                    }
                    samples_out.append(rec)
                    lbl = f"{run_key}\nPS={pq['pickscore']} IR={pq['image_reward']}"
                    if drift and cfg_name != "BF16":
                        lbl = f"{run_key} LPIPS={drift['lpips_alex']}\nPS={pq['pickscore']} PSNR={drift['psnr_db']}"
                    panels_by_sample.setdefault(item.prompt_id, []).append((lbl, pil))
                    vit_queue.append(build_qwen4_vit_audit_entry(
                        sample_id=item.prompt_id,
                        mode="t2i",
                        model_key=spec.target_key,
                        quant_cfg=cfg_name,
                        steps=steps,
                        image_path=str(out_png),
                        prompt_or_instruction=item.prompt,
                        audit_focus=item.audit_focus,
                    ))
            else:
                tasks = REAL_LIFE_EDIT_TASKS[:args.max_prompts] if args.max_prompts else REAL_LIFE_EDIT_TASKS
                for idx, task in enumerate(tasks):
                    ref_pil, ref_path = ref_images[task.ref_key]
                    if task.edit_id not in panels_by_sample:
                        panels_by_sample[task.edit_id] = [(f"SOURCE\n{task.ref_key}", ref_pil)]
                    pil = _invoke_pipe_edit(
                        pipe,
                        ref_img=ref_pil,
                        instruction=task.instruction,
                        resolution=args.resolution,
                        steps=steps,
                        cfg=spec.default_cfg,
                        seed=args.seed + 100 + idx,
                        device=device,
                    )
                    out_png = img_dir / f"{run_key}_{task.edit_id}.png"
                    pil.save(str(out_png))
                    if cfg_name == "BF16":
                        bf16_cache[(steps, task.edit_id)] = pil
                    pq = metrics.score_prompt_quality(pil, task.instruction)
                    fid = metrics.score_face_identity(ref_pil, pil, min_gate=task.arcface_min_gate)
                    drift = metrics.score_drift_vs_bf16(bf16_cache[(steps, task.edit_id)], pil) if (steps, task.edit_id) in bf16_cache else None
                    rec = {
                        "id": task.edit_id,
                        "category": task.category,
                        "png": out_png.name,
                        "quality": pq,
                        "face_identity": fid,
                        "drift_vs_bf16": drift,
                    }
                    samples_out.append(rec)
                    lbl = f"{run_key}\nArcFace={fid['cosine']} ({'PASS' if fid['pass_gate'] else 'CHECK'})"
                    panels_by_sample[task.edit_id].append((lbl, pil))
                    vit_queue.append(build_qwen4_vit_audit_entry(
                        sample_id=task.edit_id,
                        mode="edit",
                        model_key=spec.target_key,
                        quant_cfg=cfg_name,
                        steps=steps,
                        image_path=str(out_png),
                        source_image_path=str(ref_path),
                        prompt_or_instruction=task.instruction,
                        audit_focus=task.audit_focus,
                    ))

            # Aggregate summary metrics for this run
            def _mean_nonnull(vals: List[Optional[float]]) -> Optional[float]:
                v = [float(x) for x in vals if x is not None]
                return round(float(np.mean(v)), 5) if v else None

            report["runs"][run_key] = {
                "quant_config": cfg_name,
                "steps": steps,
                "dit_weight_stats": dit_stats,
                "te_weight_stats": te_stats,
                "guards": dit_guards,
                "oproj_peak_abs": round(dit_sess.oproj_peak_abs, 3),
                "oproj_overflow_events": dit_sess.oproj_overflow_events,
                "oproj_prescale_1_16": dit_sess.oproj_prescale_active,
                "dit_footprint": dit_fp,
                "sm8850_projection": sm8850,
                "summary": {
                    "n_samples": len(samples_out),
                    "image_reward_mean": _mean_nonnull([s["quality"]["image_reward"] for s in samples_out]),
                    "pickscore_mean": _mean_nonnull([s["quality"]["pickscore"] for s in samples_out]),
                    "clipscore_mean": _mean_nonnull([s["quality"]["clipscore"] for s in samples_out]),
                    "arcface_cosine_mean": _mean_nonnull([s.get("face_identity", {}).get("cosine") for s in samples_out]),
                    "psnr_vs_bf16_mean": _mean_nonnull([(s.get("drift_vs_bf16") or {}).get("psnr_db") for s in samples_out]),
                    "ssim_vs_bf16_mean": _mean_nonnull([(s.get("drift_vs_bf16") or {}).get("ssim") for s in samples_out]),
                    "lpips_vs_bf16_mean": _mean_nonnull([(s.get("drift_vs_bf16") or {}).get("lpips_alex") for s in samples_out]),
                },
                "elapsed_s": round(time.perf_counter() - t_run, 2),
                "samples": samples_out,
            }
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Save side-by-side contact sheets & Qwen4 27L ViT audit queue
    sheet_paths: List[str] = []
    for sid, plist in sorted(panels_by_sample.items()):
        sp = save_comparison_contact_sheet(
            plist,
            sheet_dir / f"sheet_{spec.target_key}_{sid}.png",
            title=f"{spec.target_key} ({spec.license_spdx}) | {sid} | {args.resolution}x{args.resolution}",
        )
        sheet_paths.append(sp.name)

    report["contact_sheets"] = sheet_paths
    (out_dir / "real_life_eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "qwen4_vit_audit_queue.json").write_text(
        json.dumps({"schema": "harmony_qwen4_vit_audit_v1", "items": vit_queue}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n[eval] DONE -> {out_dir / 'real_life_eval_report.json'} ({len(sheet_paths)} contact sheets, {len(vit_queue)} ViT audit items)")
    return report


# =============================================================================
# 9. Self-Contained `--dry-run` Unit Test Suite (UNIT-TEST ONLY!)
# =============================================================================

def _sqnr_and_cos(ref: torch.Tensor, test: torch.Tensor) -> Tuple[float, float]:
    rf = ref.float().reshape(-1)
    tf = test.float().reshape(-1)
    wn = float(rf.norm().item())
    qn = float(tf.norm().item())
    dn = float((rf - tf).norm().item())
    cos = float(torch.dot(rf, tf).item()) / max(wn * qn, 1e-12)
    sqnr = 20.0 * math.log10(max(wn, 1e-12) / max(dn, 1e-12)) if dn > 0.0 else 100.0
    return sqnr, cos


def run_dry_run_selftest() -> int:
    """Self-contained unit test verifying quantizers, SVDQuant (A16), guards, contact sheets & schema.

    NOTE (Rule #1): Synthetic outlier matrices here are strictly UNIT-TEST ONLY — NEVER quality claims.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[dry-run] Running 5 self-tests on device={device} (UNIT-TEST ONLY)...")

    # Test 1: Quantizer SQNR/Cosine hierarchy on heavy-outlier + low-rank-spike matrix
    rng = np.random.default_rng(20261215)
    # Build matrix with dense Gaussian bulk + rank-16 salient outlier modes (mirrors DiT weight structure)
    w_bulk = rng.normal(0.0, 0.03, size=(256, 512)).astype(np.float32)
    u_sp = rng.normal(0.0, 1.0, size=(256, 16)).astype(np.float32)
    v_sp = rng.normal(0.0, 1.0, size=(16, 512)).astype(np.float32)
    w_np = w_bulk + 0.14 * (u_sp @ v_sp)
    w_np[5, :64] = 1.0e-9  # exercise subnormal scale flushing (must remain subnormal==0!)
    w_t = torch.from_numpy(w_np).to(device)

    results: Dict[str, Tuple[float, float]] = {}
    for fmt in ("W8_G64", "FP8_E4M3", "W6_G64", "W4_G64", "W4_FWHT", "W4_SVD_R64", "W4_SVD_R128"):
        wq, sa = fake_quant_matrix(w_t, fmt)
        assert sa["nan"] == 0 and sa["inf"] == 0 and sa["subnormal"] == 0, f"{fmt} failed ScaleAudit: {sa}"
        sqnr, cos = _sqnr_and_cos(w_t, wq)
        results[fmt] = (sqnr, cos)
        print(f"  [Test 1] {fmt:11s}: SQNR={sqnr:6.2f} dB, cos={cos:.6f}, subnormal={sa['subnormal']}")

    assert results["W8_G64"][1] >= 0.9999 and results["W8_G64"][0] >= 38.0
    assert results["FP8_E4M3"][1] >= 0.995 and results["FP8_E4M3"][0] >= 24.0
    assert results["W6_G64"][0] > results["W4_G64"][0] + 8.0
    assert results["W4_SVD_R64"][0] > results["W4_G64"][0] + 6.0, "SVDQuant r64 must strongly beat raw W4_G64"
    assert results["W4_SVD_R128"][0] > results["W4_SVD_R64"][0], "SVDQuant r128 must beat r64"
    print("  [Test 1] PASS — Quantizer hierarchy & SVDQuant A16 outlier suppression verified.")

    # Test 2: sd.cpp#2074 o_proj 1/16 overflow guard + AdaLN FP32 guard + BF16 bit-exact restore
    class _MockDiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.img_in = nn.Linear(64, 512, bias=False)
            self.adaLN_modulation = nn.Linear(512, 512, bias=False)
            self.attention = nn.Module()
            self.attention.to_out = nn.ModuleList([nn.Linear(512, 512, bias=False)])
            self.mlp_up = nn.Linear(512, 1024, bias=False)
            self.mlp_down = nn.Linear(1024, 512, bias=False)
            self.final_layer = nn.Linear(512, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.img_in(x)
            m = self.adaLN_modulation(h)
            h = h + m * 0.01
            # Inject large activation simulating Z-Image/Ming o_proj FP16 overflow spike (sd.cpp#2074)
            o_in = h * 5000.0
            o_out = self.attention.to_out[0](o_in) / 5000.0
            h = h + self.mlp_down(F.silu(self.mlp_up(o_out)))
            return self.final_layer(h)

    torch.manual_seed(123)
    mock = _MockDiT().to(device=device, dtype=torch.bfloat16)
    sess = QuantEvalSession(mock, role="dit")
    x_in = torch.randn((4, 64), device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        y_ref = mock(x_in)

    guards = sess.install_guards(fp32_adaln=True, oproj_prescale_1_16=True)
    assert guards["adaln_fp32_guards"] >= 2 and guards["oproj_guards"] == 1
    st = sess.apply_quant("W4_SVD_R64")
    assert st["counts_by_fmt"].get("BF16", 0) >= 2  # img_in & final_layer stay BF16
    assert st["counts_by_fmt"].get("W8_G64", 0) >= 1  # adaLN stays W8_G64
    assert st["counts_by_fmt"].get("W4_SVD_R64", 0) >= 2  # mlp_up/down quantized W4+SVD64
    with torch.no_grad():
        y_q = mock(x_in)
    assert bool(torch.isfinite(y_q).all().item())
    assert sess.oproj_peak_abs > 4096.0 and sess.oproj_overflow_events >= 1

    # Verify exact 0-ULP BF16 restore
    sess.restore_bf16()
    with torch.no_grad():
        y_restored = mock(x_in)
    assert torch.equal(y_ref, y_restored), "BF16 restore must be 0-ULP bit-exact!"
    print(f"  [Test 2] PASS — AdaLN FP32 + sd.cpp#2074 o_proj guard (peak={sess.oproj_peak_abs:.1f}) + 0-ULP restore.")

    # Test 3: Rule-2 Footprint & SM8850 Latency Estimator
    fp_r128 = estimate_module_footprint_gb(mock, role="dit", target_fmt="W4_SVD_R128")
    assert fp_r128["svd_lowrank_gb"] >= 0.0 and fp_r128["bytes"] > 0
    sm_qwen = estimate_sm8850_runtime(
        MODEL_TARGETS["qwen_image_2512"], dit_gb=12.6, te_gb=8.1, resolution=1024, steps=8, cfg=1.0, dit_fmt="W4_SVD_R128"
    )
    sm_ming = estimate_sm8850_runtime(
        MODEL_TARGETS["ming_image_02"], dit_gb=5.55, te_gb=11.8, resolution=768, steps=12, cfg=1.0, dit_fmt="W6_G64"
    )
    assert sm_qwen["fits_12gb_stream"] and sm_qwen["est_e2e_s"] > 0.0
    assert sm_ming["fits_12gb_stream"] and sm_ming["est_e2e_s"] > 0.0
    print(
        f"  [Test 3] PASS — SM8850 Rule-2 est: Qwen2512 W4+SVD128@1024={sm_qwen['est_e2e_s']}s ({sm_qwen['bottleneck']}), "
        f"Ming0.2 W6@768={sm_ming['est_e2e_s']}s ({sm_ming['bottleneck']})."
    )

    # Test 4: Contact sheet writer + PSNR/SSIM metrics
    with tempfile.TemporaryDirectory() as td:
        yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
        a = np.stack([
            128.0 + 60.0 * np.sin(xx / 10.0),
            128.0 + 50.0 * np.cos(yy / 12.0),
            128.0 + 40.0 * np.sin((xx + yy) / 15.0),
        ], axis=-1).clip(0, 255).astype(np.uint8)
        b = np.clip(a.astype(np.int32) + np.array([6, -5, 4]), 0, 255).astype(np.uint8)
        im_a = Image.fromarray(a, mode="RGB")
        im_b = Image.fromarray(b, mode="RGB")
        ms = RealLifeMetricSuite(device, enable_optional=False)
        dr = ms.score_drift_vs_bf16(im_a, im_b)
        assert dr["psnr_db"] is not None and 25.0 < dr["psnr_db"] < 42.0, f"Unexpected PSNR: {dr}"
        assert dr["ssim"] is not None and 0.90 < dr["ssim"] < 1.0, f"Unexpected SSIM: {dr}"
        sheet = save_comparison_contact_sheet(
            [("BF16\nref", im_a), ("W4_SVD_R128\ntest", im_b)],
            Path(td) / "test_sheet.png",
            title="Dry-Run Contact Sheet Check",
        )
        assert sheet.is_file() and sheet.stat().st_size > 200
        with Image.open(str(sheet)) as opened:
            assert opened.size[0] > 256 and opened.size[1] > 128
            sz = opened.size
        print(f"  [Test 4] PASS — Contact sheet PNG {sz} ({sheet.stat().st_size} B) & PSNR/SSIM verified.")

    # Test 5: Benchmark prompt counts, ArcFace hard gates & Qwen4 27L ViT audit schema
    assert len(REAL_LIFE_T2I_PROMPTS) == 16
    assert sum(1 for p in REAL_LIFE_T2I_PROMPTS if p.category == "hand_anatomy") == 6
    assert sum(1 for p in REAL_LIFE_T2I_PROMPTS if p.category == "portrait_realism") == 4
    assert sum(1 for p in REAL_LIFE_T2I_PROMPTS if p.category == "real_text_arch") == 3
    assert sum(1 for p in REAL_LIFE_T2I_PROMPTS if p.category == "spatial_physics") == 3
    assert len(REAL_LIFE_EDIT_TASKS) == 6
    assert all(t.ref_key in REF_PORTRAIT_PROMPTS for t in REAL_LIFE_EDIT_TASKS)
    assert all(t.arcface_min_gate >= 0.65 for t in REAL_LIFE_EDIT_TASKS)
    vit_item = build_qwen4_vit_audit_entry(
        sample_id="h01_open_palm_five",
        mode="t2i",
        model_key="ming_image_02",
        quant_cfg="W6_G64",
        steps=12,
        image_path="h01.png",
        prompt_or_instruction=REAL_LIFE_T2I_PROMPTS[0].prompt,
        audit_focus=REAL_LIFE_T2I_PROMPTS[0].audit_focus,
    )
    assert "finger_count_ok" in vit_item["qwen4_vit_prompt"] and "natural_skin_1_to_5" in vit_item["qwen4_vit_prompt"]
    # Verify ALL registered targets are strictly Play-Store-legal MIT / Apache-2.0
    for k, sp in MODEL_TARGETS.items():
        assert sp.license_spdx in ("MIT", "Apache-2.0"), f"Non-permissive model {k}: {sp.license_spdx}"
    print("  [Test 5] PASS — 16 T2I (6 hands) + 6 Edit tasks + Qwen4 27L ViT schema + 100% MIT/Apache-2.0 verified.")
    print("[dry-run] ALL 5/5 SELF-TESTS PASSED.")
    return 0


# =============================================================================
# 10. CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Harmony Real-Life Image Quality, 5-Finger Hand Anatomy & ArcFace Identity Evaluator (Colab H100/A100)"
    )
    ap.add_argument(
        "--target",
        choices=sorted(MODEL_TARGETS.keys()),
        default="ming_image_02",
        help="Play-Store-legal (MIT/Apache-2.0) champion model to evaluate",
    )
    ap.add_argument(
        "--mode",
        choices=("t2i", "edit"),
        default=None,
        help="Evaluation mode (defaults to target's native mode)",
    )
    ap.add_argument(
        "--resolution",
        type=int,
        default=1024,
        help="Image height & width in pixels (default: 1024; also supports 768 / 512)",
    )
    ap.add_argument(
        "--configs",
        type=str,
        default="BF16,W6_G64,W4_SVD_R64,W4_SVD_R128",
        help="Comma-separated quant configs: BF16,W8_G64,FP8_E4M3,W6_G64,W4_G64,W4_FWHT,W4_SVD_R64,W4_SVD_R128",
    )
    ap.add_argument(
        "--te-quant",
        type=str,
        default="W4_G64",
        choices=VALID_QUANT_CONFIGS,
        help="Text encoder quant format for non-BF16 runs (for Ming MoE TE, applies W4 to experts & W8 to shared)",
    )
    ap.add_argument(
        "--step-sweep",
        type=str,
        default=None,
        help="Optional comma-separated step counts (e.g. '8,4' for 8-step Lightning vs 4-step hand control)",
    )
    ap.add_argument(
        "--lora",
        type=str,
        default=None,
        help="Optional Lightning LoRA HF repo (fused in BF16 BEFORE quant; pass 'none' to disable default)",
    )
    ap.add_argument(
        "--lora-weight",
        type=str,
        default=None,
        help="Optional specific LoRA safetensors filename inside --lora repo",
    )
    ap.add_argument(
        "--ref-photos-dir",
        type=Path,
        default=None,
        help="Optional directory with real portrait PNGs (ref_man.png, ref_woman.png, ref_hand_portrait.png)",
    )
    ap.add_argument(
        "--disable-oproj-guard",
        action="store_true",
        help="Disable sd.cpp#2074 1/16 o_proj activation overflow guard",
    )
    ap.add_argument(
        "--max-prompts",
        type=int,
        default=None,
        help="Optional cap on number of prompts/tasks for quick smoke checks",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=20261215,
        help="Deterministic base RNG seed",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Compute device",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("out_real_life_eval"),
        help="Output directory for PNGs, contact sheets, JSON report & Qwen4 ViT audit queue",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run self-contained 5-part unit test (UNIT-TEST ONLY — NEVER quality justification)",
    )
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return run_dry_run_selftest()
    run_live_evaluation(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
