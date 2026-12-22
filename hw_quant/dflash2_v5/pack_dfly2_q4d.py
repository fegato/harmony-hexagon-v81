#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/dflash2_v5/pack_dfly2_q4d.py
=====================================

Offline `Q4DY` `4,096 B`-Header Binary Packer & Readback Verifier for **EG-B5**
(`DFly2` Zero-KV QSA Speculative Drafters on Qualcomm Hexagon `v81` / `SM8850`).

Follows `hw_quant/dflash2_v5/DFLY2_AUDIT_NOTE.md` verbatim for BOTH verified
`Apache-2.0` DFly2 checkpoints:
  - `variant_id = 1` (`AKTOR_DFLY2_QSA_5L`):
      `aktor-lab/DFly2-QSA-Qwen4-35B-A3B` — `5L` flat QSA drafter (`73` tensors,
      `381,719,553` params, `qsa_layers = [23, 27, 31, 35, 39]`, `ConfidenceHead`).
  - `variant_id = 2` (`SHISUIKI_DFLY2_R2_HC3_4L`):
      `shisuiki/Qwen4-35B-A3B-DFly2` (`v2`) — `4L` native `HC3` drafter (`99` tensors,
      `447,341,584` params, `target_kv_layers = [23, 27, 31, 35]`,
      `correction_kv_layer = 39`, hoisted Stage-C `AttentiveCorrection`).

Hexagon v81 Binary ABI (`Q4DY` v1.0):
  - `4,096 B` header (`magic = "Q4DY"`, `header_crc32`, `payload_crc32`,
    `payload_sha256[32]`, embedded `32 B` `q4_scale_audit_t`).
  - Reuses Harmony's exact `128 B` `q4_tensor_desc_t` directory (`4 KiB`-aligned).
  - Separates payload into 3 strictly `4 KiB`-aligned slabs:
      1. `quant_slab`   : Stage-A/B heavy projections in `W4_G64 + FWHT-64 TILE32`
                          (`scale_exp_bias = +7`, canonical Rademacher signs
                          `fwht_seed = 0x5134524D`, non-FTZ zero-subnormal hygiene).
      2. `stage_c_slab` : Isolated Stage-C `hidden_correction` `W4_G64 + FWHT-64 TILE32`
                          projections for hot-RAM / VTCM pinning.
      3. `ctrl_slab`    : Pre-folded `+1.0` Gemma RMSNorms (`FP32`) & control tensors
                          (`FP32`/`BF16`), plus `4 KiB`-aligned UTF-8 provenance JSON.
  - Full disk readback verifier (`verify_q4dy_readback`): verifies header CRC32,
    payload SHA-256 & CRC32, `4 KiB` slab alignment, every per-tensor CRC32,
    `ScaleAuditStats` (`nan=0, inf=0, overflow=0, subnormal=0`), pre-folded `+1.0`
    norm invariance, and bit-exact `W4_G64` `TILE32` dequant round-trip (`max_abs=0.0`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
HW_QUANT_DIR = REPO_ROOT / "hw_quant"
if str(HW_QUANT_DIR) not in sys.path:
    sys.path.insert(0, str(HW_QUANT_DIR))

import colab_quantize_qwen4_hvx as cq  # noqa: E402

# =============================================================================
# 1. Exact `Q4DY` Container ABI Constants & Struct Layouts
# =============================================================================

Q4_MAGIC_DFLY2 = 0x59443451  # "Q4DY" little-endian
Q4DY_FORMAT_VERSION = 0x00010000  # v1.0
Q4DY_HEADER_BYTES = 4096

VARIANT_AKTOR_DFLY2_QSA_5L = 1
VARIANT_SHISUIKI_DFLY2_R2_HC3_4L = 2

VARIANT_NAMES: Dict[int, str] = {
    VARIANT_AKTOR_DFLY2_QSA_5L: "AKTOR_DFLY2_QSA_5L",
    VARIANT_SHISUIKI_DFLY2_R2_HC3_4L: "SHISUIKI_DFLY2_R2_HC3_4L",
}

# Header feature flags (`q4_dfly2_header_t.flags`)
Q4DY_FLAG_NORMS_PREFOLDED = 1 << 0
Q4DY_FLAG_HAS_CRC32 = 1 << 1
Q4DY_FLAG_HAS_PAYLOAD_SHA256 = 1 << 2
Q4DY_FLAG_USE_OUTPUT_GATE = 1 << 3
Q4DY_FLAG_HC3_NATIVE = 1 << 4
Q4DY_FLAG_STAGE_C_HOISTED = 1 << 5
Q4DY_FLAG_HAS_CONFIDENCE_HEAD = 1 << 6

# Per-tensor flag extension (`q4_tensor_desc_t.flags`, non-overlapping with include/q4_format.h)
TFLAG_K_ZERO_PADDED_256 = 1 << 11  # Logical K % 256 != 0; zero-padded to K_pad = align_up(K, 256)

# Region hints inside Q4DY container
Q4DY_HINT_QUANT_SLAB = 0
Q4DY_HINT_STAGE_C_SLAB = 1
Q4DY_HINT_CTRL_SLAB = 2

# Non-colliding DFly2 tensor IDs (150..219, disjoint from Q4_TID_DF_* 100..122)
TID_DY_MTP_EH_PROJ = 150
TID_DY_MTP_ENORM = 151
TID_DY_MTP_HNORM = 152
TID_DY_MTP_GATE = 153
TID_DY_PRE_CORR_NORM = 154
TID_DY_CONF_WEIGHT = 155
TID_DY_CONF_BIAS = 156

TID_DY_STAGE_A_PRE_NORM_H = 160
TID_DY_STAGE_A_PRE_NORM_E = 161
TID_DY_STAGE_A_FC_HIDDEN = 162
TID_DY_STAGE_A_FC_EMBED = 163
TID_DY_STAGE_A_B3_DOWN = 164
TID_DY_STAGE_A_B3_UP = 165
TID_DY_STAGE_A_SLOT0_GATE = 166
TID_DY_STAGE_A_MASK_EMB = 167
TID_DY_STAGE_A_SLOT_GATE = 168

TID_DY_LAYER_IN_LN = 170
TID_DY_LAYER_POST_LN = 171
TID_DY_LAYER_Q_PROJ = 172
TID_DY_LAYER_K_PROJ = 173
TID_DY_LAYER_V_PROJ = 174
TID_DY_LAYER_O_PROJ = 175
TID_DY_LAYER_Q_NORM = 176
TID_DY_LAYER_K_NORM = 177
TID_DY_LAYER_MLP_GATE = 178
TID_DY_LAYER_MLP_UP = 179
TID_DY_LAYER_MLP_DOWN = 180
TID_DY_LAYER_ATTN_HC_NORM = 181
TID_DY_LAYER_ATTN_HC_DOWN = 182
TID_DY_LAYER_ATTN_HC_UP = 183
TID_DY_LAYER_ATTN_HC_INJECT = 184
TID_DY_LAYER_MLP_HC_NORM = 185
TID_DY_LAYER_MLP_HC_DOWN = 186
TID_DY_LAYER_MLP_HC_UP = 187
TID_DY_LAYER_MLP_HC_INJECT = 188

TID_DY_FINAL_HC_NORM = 190
TID_DY_FINAL_HC_DOWN = 191
TID_DY_FINAL_HC_UP = 192
TID_DY_FINAL_OUT_NORM = 193

TID_DY_CORR_EMBED_NORM = 200
TID_DY_CORR_HIDDEN_NORM = 201
TID_DY_CORR_HIDDEN_HC_NORM = 202
TID_DY_CORR_GATE_PROJ = 203
TID_DY_CORR_UP_PROJ = 204
TID_DY_CORR_GATE_PROJ_H = 205
TID_DY_CORR_UP_PROJ_H = 206
TID_DY_CORR_GATE_PROJ_E = 207
TID_DY_CORR_UP_PROJ_E = 208
TID_DY_CORR_DOWN_PROJ = 209
TID_DY_CORR_Q_IN = 210
TID_DY_CORR_K_IN = 211
TID_DY_CORR_V_IN = 212
TID_DY_CORR_O_PROJ = 213
TID_DY_CORR_Q_NORM = 214
TID_DY_CORR_K_NORM = 215
TID_DY_CORR_BLOCK_GATE = 216
TID_DY_CORR_BLOCK_GATE_BIAS = 217
TID_DY_CORR_BLOCK_REL_BIAS = 218
TID_DY_CORR_BLOCK_SINK = 219

FP16_MIN_NORMAL = math.ldexp(1.0, -14)  # 6.103515625e-5 (0x0400)
FP16_MAX_NORMAL = 65504.0

# Exact 4,096 B Q4DY header layout
_Q4DY_HDR_FMT = (
    "<IIIIQII"         # [0..31]    32 B: magic, ver, header_bytes, flags, total_bytes, header_crc32, def_layout
    "18I8I4Idff6I"     # [32..191]  160 B: DFly2 geometry + QSA KV layer IDs + RoPE + FWHT metadata
    "10Q2I"            # [192..279] 88 B: dir & 4 KiB slab offsets + payload_crc32
    "128s64s32s32s"    # [280..535] 256 B: model_name, quant_profile, source_sha256, payload_sha256
    "6I2f"             # [536..567] 32 B: q4_scale_audit_t
    "3528s"            # [568..4095] 3,528 B: zero-padded reserved tail
)
assert struct.calcsize(_Q4DY_HDR_FMT) == Q4DY_HEADER_BYTES, struct.calcsize(_Q4DY_HDR_FMT)


@dataclass(frozen=True)
class DFly2TensorSpec:
    name: str
    tensor_id: int
    layer_id: int  # 0..4 or 0xFFFF global
    expected_shape: Tuple[int, ...]
    slab: str  # "quant", "stage_c", or "ctrl"
    quantize_w4: bool
    is_gemma_norm: bool
    prefer_bf16_ctrl: bool = False


# =============================================================================
# 2. Verbatim Tensor Inventories (`DFLY2_AUDIT_NOTE.md` §§2.1-2.2)
# =============================================================================

def build_aktor_5l_specs(scale_div: int = 1) -> List[DFly2TensorSpec]:
    """
    Exact `73`-tensor inventory for `aktor-lab/DFly2-QSA-Qwen4-35B-A3B` (`variant_id = 1`).
    With `scale_div = 1`: exact production shapes (`381,719,553` params).
    """
    if scale_div <= 0 or (2048 % scale_div) != 0 or (256 % scale_div) != 0:
        raise ValueError(f"Unsupported scale_div={scale_div}")
    h = 2048 // scale_div
    inter = 6144 // scale_div
    q_out = 8192 // scale_div
    kv_out = 512 // scale_div
    o_in = 4096 // scale_div
    hd = 256 // scale_div
    hc_inter = 2048 // scale_div
    G = cq.Q4_LAYER_GLOBAL

    specs: List[DFly2TensorSpec] = [
        # Anchor MTP fusion (4 tensors)
        DFly2TensorSpec("mtp_fusion.eh_proj.weight", TID_DY_MTP_EH_PROJ, G, (h, 2 * h), "quant", True, False),
        DFly2TensorSpec("mtp_fusion.enorm.weight", TID_DY_MTP_ENORM, G, (h,), "ctrl", False, True),
        DFly2TensorSpec("mtp_fusion.hnorm.weight", TID_DY_MTP_HNORM, G, (h,), "ctrl", False, True),
        DFly2TensorSpec("mtp_fusion.gate", TID_DY_MTP_GATE, G, (h,), "ctrl", False, False),
    ]

    # 5 Trunk Layers (11 tensors/layer = 55 tensors)
    for lid in range(5):
        p = f"layers.{lid}"
        specs.extend([
            DFly2TensorSpec(f"{p}.input_layernorm.weight", TID_DY_LAYER_IN_LN, lid, (h,), "ctrl", False, True),
            DFly2TensorSpec(f"{p}.post_attention_layernorm.weight", TID_DY_LAYER_POST_LN, lid, (h,), "ctrl", False, True),
            DFly2TensorSpec(f"{p}.self_attn.q_proj.weight", TID_DY_LAYER_Q_PROJ, lid, (q_out, h), "quant", True, False),
            DFly2TensorSpec(f"{p}.self_attn.k_proj.weight", TID_DY_LAYER_K_PROJ, lid, (kv_out, h), "quant", True, False),
            DFly2TensorSpec(f"{p}.self_attn.v_proj.weight", TID_DY_LAYER_V_PROJ, lid, (kv_out, h), "quant", True, False),
            DFly2TensorSpec(f"{p}.self_attn.o_proj.weight", TID_DY_LAYER_O_PROJ, lid, (h, o_in), "quant", True, False),
            DFly2TensorSpec(f"{p}.self_attn.q_norm.weight", TID_DY_LAYER_Q_NORM, lid, (hd,), "ctrl", False, True),
            DFly2TensorSpec(f"{p}.self_attn.k_norm.weight", TID_DY_LAYER_K_NORM, lid, (hd,), "ctrl", False, True),
            DFly2TensorSpec(f"{p}.mlp.gate_proj.weight", TID_DY_LAYER_MLP_GATE, lid, (inter, h), "quant", True, False),
            DFly2TensorSpec(f"{p}.mlp.up_proj.weight", TID_DY_LAYER_MLP_UP, lid, (inter, h), "quant", True, False),
            DFly2TensorSpec(f"{p}.mlp.down_proj.weight", TID_DY_LAYER_MLP_DOWN, lid, (h, inter), "quant", True, False),
        ])

    # Pre-correction norm (1 tensor)
    specs.append(DFly2TensorSpec("norm.weight", TID_DY_PRE_CORR_NORM, G, (h,), "ctrl", False, True))

    # Sequential HiddenStatesCorrectionQSA (11 tensors)
    specs.extend([
        DFly2TensorSpec("hidden_correction.embed_norm.weight", TID_DY_CORR_EMBED_NORM, G, (h,), "ctrl", False, True),
        DFly2TensorSpec("hidden_correction.hidden_norm.weight", TID_DY_CORR_HIDDEN_NORM, G, (h,), "ctrl", False, True),
        DFly2TensorSpec("hidden_correction.gate_proj.weight", TID_DY_CORR_GATE_PROJ, G, (hc_inter, 2 * h), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.up_proj.weight", TID_DY_CORR_UP_PROJ, G, (hc_inter, 2 * h), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.down_proj.weight", TID_DY_CORR_DOWN_PROJ, G, (h, hc_inter), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.attention.q_in.weight", TID_DY_CORR_Q_IN, G, (o_in, 2 * h), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.attention.k_in.weight", TID_DY_CORR_K_IN, G, (kv_out, h), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.attention.v_in.weight", TID_DY_CORR_V_IN, G, (kv_out, h), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.attention.o_proj.weight", TID_DY_CORR_O_PROJ, G, (h, o_in), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.attention.q_norm.weight", TID_DY_CORR_Q_NORM, G, (hd,), "ctrl", False, True),
        DFly2TensorSpec("hidden_correction.attention.k_norm.weight", TID_DY_CORR_K_NORM, G, (hd,), "ctrl", False, True),
    ])

    # Detached ConfidenceHead (2 tensors)
    specs.extend([
        DFly2TensorSpec("confidence_head.proj.weight", TID_DY_CONF_WEIGHT, G, (1, h), "ctrl", False, False),
        DFly2TensorSpec("confidence_head.proj.bias", TID_DY_CONF_BIAS, G, (1,), "ctrl", False, False),
    ])

    assert len(specs) == 73, f"Expected 73 Aktor tensors, got {len(specs)}"
    return specs


def build_shisuiki_hc3_4l_specs(scale_div: int = 1) -> List[DFly2TensorSpec]:
    """
    Exact `99`-tensor inventory for `shisuiki/Qwen4-35B-A3B-DFly2` (`v2`, `variant_id = 2`).
    With `scale_div = 1`: exact production shapes (`447,341,584` params).
    """
    if scale_div <= 0 or (2048 % scale_div) != 0 or (256 % scale_div) != 0:
        raise ValueError(f"Unsupported scale_div={scale_div}")
    h = 2048 // scale_div
    hc3 = 3 * h  # 6144 // scale_div
    hc4 = 4 * h  # 8192 // scale_div
    # Preserve K % 64 == 0 and non-256-multiple on hc_lowrank (`192` prod; `64` when scaled down by 8)
    hc_lr = max(64, (192 // scale_div) // 64 * 64) if scale_div > 1 else 192
    b3_r = max(32, 256 // scale_div)
    inter = 8192 // scale_div
    q_out = 8192 // scale_div
    kv_out = 512 // scale_div
    o_in = 4096 // scale_div
    hd = 256 // scale_div
    c_inter = 4096 // scale_div
    G = cq.Q4_LAYER_GLOBAL

    specs: List[DFly2TensorSpec] = [
        # Stage A Pre-Mixer 4 -> 3 HC3 ingress (9 tensors)
        DFly2TensorSpec("stage_a.pre_fc_norm_hidden.weight", TID_DY_STAGE_A_PRE_NORM_H, G, (hc4,), "ctrl", False, True),
        DFly2TensorSpec("stage_a.pre_fc_norm_embedding.weight", TID_DY_STAGE_A_PRE_NORM_E, G, (h,), "ctrl", False, True),
        DFly2TensorSpec("stage_a.fc_hidden.weight", TID_DY_STAGE_A_FC_HIDDEN, G, (h, h), "quant", True, False),
        DFly2TensorSpec("stage_a.fc_embedding.weight", TID_DY_STAGE_A_FC_EMBED, G, (h, h), "quant", True, False),
        DFly2TensorSpec("stage_a.b3_down.weight", TID_DY_STAGE_A_B3_DOWN, G, (b3_r, h), "ctrl", False, False, prefer_bf16_ctrl=True),
        DFly2TensorSpec("stage_a.b3_up.weight", TID_DY_STAGE_A_B3_UP, G, (hc3, b3_r), "ctrl", False, False, prefer_bf16_ctrl=True),
        DFly2TensorSpec("stage_a.slot0_gate", TID_DY_STAGE_A_SLOT0_GATE, G, (3, h), "ctrl", False, False, prefer_bf16_ctrl=True),
        DFly2TensorSpec("stage_a.mask_emb", TID_DY_STAGE_A_MASK_EMB, G, (7, 3, h), "ctrl", False, False, prefer_bf16_ctrl=True),
        DFly2TensorSpec("stage_a.slot_gate", TID_DY_STAGE_A_SLOT_GATE, G, (7, 3, h), "ctrl", False, False, prefer_bf16_ctrl=True),
    ]

    # Stage B 4 Native HC3 Layers (17 tensors/layer = 68 tensors)
    for lid in range(4):
        p = f"layers.{lid}"
        specs.extend([
            DFly2TensorSpec(f"{p}.attn_hc.hc_norm.weight", TID_DY_LAYER_ATTN_HC_NORM, lid, (hc3,), "ctrl", False, True),
            DFly2TensorSpec(f"{p}.attn_hc.input_mix_weight_down.weight", TID_DY_LAYER_ATTN_HC_DOWN, lid, (hc_lr, hc3), "quant", True, False),
            DFly2TensorSpec(f"{p}.attn_hc.input_mix_weight_up.weight", TID_DY_LAYER_ATTN_HC_UP, lid, (hc3, hc_lr), "quant", True, False),
            DFly2TensorSpec(f"{p}.attn_hc.block_inject_weight", TID_DY_LAYER_ATTN_HC_INJECT, lid, (3, hc3), "ctrl", False, False, prefer_bf16_ctrl=True),
            DFly2TensorSpec(f"{p}.mlp_hc.hc_norm.weight", TID_DY_LAYER_MLP_HC_NORM, lid, (hc3,), "ctrl", False, True),
            DFly2TensorSpec(f"{p}.mlp_hc.input_mix_weight_down.weight", TID_DY_LAYER_MLP_HC_DOWN, lid, (hc_lr, hc3), "quant", True, False),
            DFly2TensorSpec(f"{p}.mlp_hc.input_mix_weight_up.weight", TID_DY_LAYER_MLP_HC_UP, lid, (hc3, hc_lr), "quant", True, False),
            DFly2TensorSpec(f"{p}.mlp_hc.block_inject_weight", TID_DY_LAYER_MLP_HC_INJECT, lid, (3, hc3), "ctrl", False, False, prefer_bf16_ctrl=True),
            DFly2TensorSpec(f"{p}.self_attn.q_proj.weight", TID_DY_LAYER_Q_PROJ, lid, (q_out, h), "quant", True, False),
            DFly2TensorSpec(f"{p}.self_attn.k_proj.weight", TID_DY_LAYER_K_PROJ, lid, (kv_out, h), "quant", True, False),
            DFly2TensorSpec(f"{p}.self_attn.v_proj.weight", TID_DY_LAYER_V_PROJ, lid, (kv_out, h), "quant", True, False),
            DFly2TensorSpec(f"{p}.self_attn.o_proj.weight", TID_DY_LAYER_O_PROJ, lid, (h, o_in), "quant", True, False),
            DFly2TensorSpec(f"{p}.self_attn.q_norm.weight", TID_DY_LAYER_Q_NORM, lid, (hd,), "ctrl", False, True),
            DFly2TensorSpec(f"{p}.self_attn.k_norm.weight", TID_DY_LAYER_K_NORM, lid, (hd,), "ctrl", False, True),
            DFly2TensorSpec(f"{p}.mlp.gate_proj.weight", TID_DY_LAYER_MLP_GATE, lid, (inter, h), "quant", True, False),
            DFly2TensorSpec(f"{p}.mlp.up_proj.weight", TID_DY_LAYER_MLP_UP, lid, (inter, h), "quant", True, False),
            DFly2TensorSpec(f"{p}.mlp.down_proj.weight", TID_DY_LAYER_MLP_DOWN, lid, (h, inter), "quant", True, False),
        ])

    # Final HC3 Mixer + Shared Output Norm (4 tensors)
    specs.extend([
        DFly2TensorSpec("final_hc_mixer.hc_norm.weight", TID_DY_FINAL_HC_NORM, G, (hc3,), "ctrl", False, True),
        DFly2TensorSpec("final_hc_mixer.input_mix_weight_down.weight", TID_DY_FINAL_HC_DOWN, G, (hc_lr, hc3), "quant", True, False),
        DFly2TensorSpec("final_hc_mixer.input_mix_weight_up.weight", TID_DY_FINAL_HC_UP, G, (hc3, hc_lr), "quant", True, False),
        DFly2TensorSpec("final_out_norm.weight", TID_DY_FINAL_OUT_NORM, G, (h,), "ctrl", False, True),
    ])

    # Stage C Hoisted Sequential AttentiveCorrection (18 tensors)
    specs.extend([
        DFly2TensorSpec("hidden_correction.embed_norm.weight", TID_DY_CORR_EMBED_NORM, G, (h,), "ctrl", False, True),
        DFly2TensorSpec("hidden_correction.hidden_base_norm.weight", TID_DY_CORR_HIDDEN_NORM, G, (h,), "ctrl", False, True),
        DFly2TensorSpec("hidden_correction.hidden_hc_norm.weight", TID_DY_CORR_HIDDEN_HC_NORM, G, (hc3,), "ctrl", False, True),
        DFly2TensorSpec("hidden_correction.gate_proj_h.weight", TID_DY_CORR_GATE_PROJ_H, G, (c_inter, hc3), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.up_proj_h.weight", TID_DY_CORR_UP_PROJ_H, G, (c_inter, hc3), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.gate_proj_e.weight", TID_DY_CORR_GATE_PROJ_E, G, (c_inter, h), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.up_proj_e.weight", TID_DY_CORR_UP_PROJ_E, G, (c_inter, h), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.down_proj.weight", TID_DY_CORR_DOWN_PROJ, G, (h, c_inter), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.q_in.weight", TID_DY_CORR_Q_IN, G, (o_in, 2 * h), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.k_blk_proj.weight", TID_DY_CORR_K_IN, G, (kv_out, 2 * h), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.v_blk_proj.weight", TID_DY_CORR_V_IN, G, (kv_out, 2 * h), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.o_proj.weight", TID_DY_CORR_O_PROJ, G, (h, o_in), "stage_c", True, False),
        DFly2TensorSpec("hidden_correction.q_norm.weight", TID_DY_CORR_Q_NORM, G, (hd,), "ctrl", False, True),
        DFly2TensorSpec("hidden_correction.k_blk_norm.weight", TID_DY_CORR_K_NORM, G, (hd,), "ctrl", False, True),
        DFly2TensorSpec("hidden_correction.block_gate.weight", TID_DY_CORR_BLOCK_GATE, G, (16, 2 * h), "ctrl", False, False, prefer_bf16_ctrl=True),
        DFly2TensorSpec("hidden_correction.block_gate_bias", TID_DY_CORR_BLOCK_GATE_BIAS, G, (16, 16), "ctrl", False, False),
        DFly2TensorSpec("hidden_correction.block_rel_bias", TID_DY_CORR_BLOCK_REL_BIAS, G, (16, 16), "ctrl", False, False),
        DFly2TensorSpec("hidden_correction.block_sink", TID_DY_CORR_BLOCK_SINK, G, (16,), "ctrl", False, False),
    ])

    assert len(specs) == 99, f"Expected 99 Shisuiki v2 tensors, got {len(specs)}"
    return specs


_SHISUIKI_ATTN_CORR_SUFFIXES = frozenset(
    {
        "block_gate.weight",
        "block_gate_bias",
        "block_rel_bias",
        "block_sink",
        "k_blk_norm.weight",
        "k_blk_proj.weight",
        "o_proj.weight",
        "q_in.weight",
        "q_norm.weight",
        "v_blk_proj.weight",
    }
)


def normalize_dfly2_key(key: str, variant_id: int) -> str:
    """Normalize upstream HuggingFace checkpoint key aliases to canonical `Q4DY` spec names.

    Real `shisuiki/Qwen4-35B-A3B-DFly2` (`model.safetensors`, `99` tensors) uses:
      1. `hidden_correction.attention.<name>` for the 10 Stage-C attention tensors
         (`block_gate.weight`, `block_gate_bias`, `block_rel_bias`, `block_sink`,
          `k_blk_norm.weight`, `k_blk_proj.weight`, `o_proj.weight`, `q_in.weight`,
          `q_norm.weight`, `v_blk_proj.weight`) vs canonical `hidden_correction.<name>`.
      2. `layers.{0..3}.{attn_hc,mlp_hc}.block_inject_weight.weight` (trailing `.weight`)
         vs canonical `layers.{0..3}.{attn_hc,mlp_hc}.block_inject_weight`.
    Accepts BOTH canonical spec names and real upstream HF safetensors names cleanly.
    """
    if int(variant_id) == VARIANT_SHISUIKI_DFLY2_R2_HC3_4L:
        attn_pfx = "hidden_correction.attention."
        if key.startswith(attn_pfx):
            rest = key[len(attn_pfx) :]
            if rest in _SHISUIKI_ATTN_CORR_SUFFIXES:
                return f"hidden_correction.{rest}"
        if key.endswith(".block_inject_weight.weight"):
            return key[: -len(".weight")]
    return key


def normalize_dfly2_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    variant_id: int,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    """Normalize upstream HF DFly2 keys -> canonical spec keys, failing closed on collisions.

    Returns `(normalized_state_dict, alias_map)` where `alias_map[canonical] = original_key`
    for every key that was remapped.
    """
    out: Dict[str, torch.Tensor] = {}
    alias_map: Dict[str, str] = {}
    for raw_k, tensor in state_dict.items():
        canon_k = normalize_dfly2_key(raw_k, variant_id)
        if canon_k in out:
            raise KeyError(
                f"Duplicate DFly2 key collision onto canonical {canon_k!r} "
                f"(raw={raw_k!r}, previous={alias_map.get(canon_k, canon_k)!r})"
            )
        out[canon_k] = tensor
        if canon_k != raw_k:
            alias_map[canon_k] = raw_k
    return out, alias_map


def detect_dfly2_variant(state_dict: Mapping[str, torch.Tensor]) -> int:
    """Detect DFly2 variant strictly from exact tensor key signatures."""
    keys = set(state_dict.keys())
    if "stage_a.fc_hidden.weight" in keys or "final_hc_mixer.hc_norm.weight" in keys:
        return VARIANT_SHISUIKI_DFLY2_R2_HC3_4L
    if "mtp_fusion.eh_proj.weight" in keys or "confidence_head.proj.weight" in keys:
        return VARIANT_AKTOR_DFLY2_QSA_5L
    raise ValueError("Unable to identify DFly2 variant from state_dict keys (neither Aktor 5L nor Shisuiki v2 HC3 4L)")


def get_variant_specs(variant_id: int, scale_div: int = 1) -> List[DFly2TensorSpec]:
    if variant_id == VARIANT_AKTOR_DFLY2_QSA_5L:
        return build_aktor_5l_specs(scale_div=scale_div)
    if variant_id == VARIANT_SHISUIKI_DFLY2_R2_HC3_4L:
        return build_shisuiki_hc3_4l_specs(scale_div=scale_div)
    raise ValueError(f"Unsupported DFly2 variant_id: {variant_id}")


def build_synthetic_dfly2_state_dict(
    variant_id: int,
    *,
    scale_div: int = 8,
    seed: int = 20261221,
) -> Dict[str, torch.Tensor]:
    """Build a deterministic synthetic BF16 state dict matching exact DFly2 tensor names & shapes."""
    specs = get_variant_specs(variant_id, scale_div=scale_div)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(variant_id) * 997)
    sd: Dict[str, torch.Tensor] = {}
    for sp in specs:
        if sp.is_gemma_norm:
            # Gemma-style zero-centered RMSNorm weights (pre-folded +1.0 -> ~1.0)
            w = torch.randn(sp.expected_shape, generator=gen, dtype=torch.float32) * 0.08
            if sp.name == "final_out_norm.weight":
                w = w + 1.8  # mirrors shisuiki v2 initialized ~2.8 post-(1+w)
        elif sp.quantize_w4:
            # Structured realistic distribution with occasional zero group to exercise scale audit
            w = torch.randn(sp.expected_shape, generator=gen, dtype=torch.float32) * 0.04
        else:
            w = torch.randn(sp.expected_shape, generator=gen, dtype=torch.float32) * 0.05
        sd[sp.name] = w.to(torch.bfloat16).contiguous()
    return sd


# =============================================================================
# 3. Exact Non-FTZ `W4_G64 + FWHT-64 TILE32` Quantizer (`scale_exp_bias = +7`)
# =============================================================================

def quantize_w4_g64_fwht64_nonftz(
    w_f32: torch.Tensor,  # [N, K]
    *,
    use_fwht_signs: bool = True,
    exp_bias: int = cq.CANONICAL_EXP_BIAS,
    label: str = "",
) -> Tuple[bytes, np.ndarray, np.ndarray, Dict[str, Any], float, int]:
    """
    Quantize a `[N, K]` matrix into Harmony's exact `Q4_QT_HVX_W4_G64` / `Q4_LAYOUT_HVX_TILE32`
    format with `FWHT-64` (optional canonical Rademacher signs, `fwht_seed=0x5134524D`),
    `scale_exp_bias = +7`, and strict non-FTZ zero-subnormal hygiene (`nan=0, inf=0, ovf=0, sub=0`).

    If `K % 256 != 0` (e.g., Shisuiki `hc_up` `K = 192`), zero-pads columns to `K_pad = align_up(K, 256)`
    BEFORE `FWHT-64` (since `K % 64 == 0`, padded 64-col blocks stay exact zeros with `scale=0`!).

    Returns `(tile32_blob, w_dq_rot_pad_np [N, K_pad], s_u16 [N, K_pad//64], scale_audit_dict, sqnr_db, k_pad)`.
    """
    if w_f32.ndim != 2:
        raise ValueError(f"{label}: expected 2D tensor, got shape {tuple(w_f32.shape)}")
    wf = w_f32.detach().float()
    if not torch.isfinite(wf).all():
        raise ValueError(f"{label}: non-finite input weight detected")
    n_rows, k_cols = int(wf.shape[0]), int(wf.shape[1])
    if (n_rows % cq.TILE_ROWS) != 0:
        raise ValueError(f"{label}: N={n_rows} not divisible by TILE_ROWS={cq.TILE_ROWS}")
    if (k_cols % cq.GROUP_SIZE) != 0:
        raise ValueError(f"{label}: K={k_cols} not divisible by GROUP_SIZE={cq.GROUP_SIZE}")

    k_pad = cq.align_up(k_cols, 256)
    if k_pad != k_cols:
        w_pad = torch.zeros((n_rows, k_pad), dtype=torch.float32, device=wf.device)
        w_pad[:, :k_cols] = wf
    else:
        w_pad = wf

    # Forward FWHT-64 on padded matrix
    w_rot = cq.apply_fwht(w_pad, 64, apply_sign=use_fwht_signs)
    ng = k_pad // 64
    shift = math.ldexp(1.0, int(exp_bias))
    inv_sh = math.ldexp(1.0, -int(exp_bias))

    # 5-point MSE-optimal mid-riser scale fit (exact match to colab_quantize_qwen4_hvx._fit_scale_midriser)
    g_mat = w_rot.reshape(n_rows * ng, 64)
    amax = g_mat.abs().amax(dim=1, keepdim=True)
    best_e: Optional[torch.Tensor] = None
    best_s_h: Optional[torch.Tensor] = None
    for alpha in (1.00, 0.95, 0.90, 0.85, 0.80):
        s_raw = ((alpha * amax) / 15.0) * shift
        mx = float(s_raw.max().item()) if s_raw.numel() > 0 else 0.0
        if mx >= FP16_MAX_NORMAL:
            raise OverflowError(f"{label}: FP16 scale overflow ({mx:.2f} >= {FP16_MAX_NORMAL}) at exp_bias={exp_bias}")
        # Flush subnormals strictly to 0.0 BEFORE FP16 cast (non-FTZ hygiene!)
        s_clean = torch.where((s_raw > 0.0) & (s_raw < FP16_MIN_NORMAL), torch.zeros_like(s_raw), s_raw)
        s_h = s_clean.to(torch.float16)
        s_true = s_h.float() * inv_sh
        nz = s_true > 0.0
        s_safe = torch.where(nz, s_true, torch.ones_like(s_true))
        q_try = torch.clamp(torch.round((g_mat / s_safe + 15.0) * 0.5), 0.0, 15.0)
        dq_try = torch.where(nz, (2.0 * q_try - 15.0) * s_true, torch.zeros_like(g_mat))
        err = (g_mat - dq_try).pow(2).sum(dim=1)
        if best_e is None:
            best_e = err
            best_s_h = s_h.squeeze(1)
        else:
            better = err < best_e
            best_e = torch.where(better, err, best_e)
            best_s_h = torch.where(better, s_h.squeeze(1), best_s_h)

    assert best_s_h is not None
    s_u16 = best_s_h.view(torch.uint16).reshape(n_rows, ng).cpu().numpy().copy()
    # Belt-and-suspenders bit-level subnormal scrub
    sub_bits = ((s_u16 & 0x7C00) == 0) & ((s_u16 & 0x03FF) != 0)
    if np.any(sub_bits):
        s_u16[sub_bits] = 0

    s_true_final = torch.from_numpy(s_u16.view(np.float16).astype(np.float32)).to(w_rot.device).reshape(n_rows * ng, 1) * inv_sh
    nz_f = s_true_final > 0.0
    s_safe_f = torch.where(nz_f, s_true_final, torch.ones_like(s_true_final))
    q_final = torch.where(
        nz_f,
        torch.clamp(torch.round((g_mat / s_safe_f + 15.0) * 0.5), 0.0, 15.0),
        torch.zeros_like(g_mat),
    )
    dq_rot = torch.where(nz_f, (2.0 * q_final - 15.0) * s_true_final, torch.zeros_like(g_mat)).reshape(n_rows, k_pad)

    q_u8 = q_final.to(torch.uint8).reshape(n_rows, k_pad).cpu().numpy().copy()
    blob = cq.pack_matrix_w4_g64(q_u8, s_u16)
    audit = cq.audit_fp16_scales(s_u16, label=label, fail_closed=True, exp_bias=exp_bias)
    if audit["nan"] != 0 or audit["inf"] != 0 or audit["overflow"] != 0 or audit["subnormal"] != 0:
        raise ValueError(f"{label}: ScaleAuditStats violation: {audit}")

    # SQNR computed strictly over logical [N, K] columns in orthogonal FWHT space
    sig_pow = float(w_rot[:, :k_cols].pow(2).sum().item())
    err_pow = float((w_rot[:, :k_cols] - dq_rot[:, :k_cols]).pow(2).sum().item())
    sqnr_db = 99.0 if err_pow <= 1e-30 else (10.0 * math.log10(max(sig_pow, 1e-30) / err_pow))

    return blob, dq_rot.cpu().numpy(), s_u16, audit, float(sqnr_db), k_pad


def inverse_fwht64_np(w_rot: np.ndarray, *, use_fwht_signs: bool = True) -> np.ndarray:
    """Exact inverse of `cq.apply_fwht(W, 64, apply_sign=use_fwht_signs)` (`H^T = H`, then `sign`)."""
    t = torch.from_numpy(np.asarray(w_rot, dtype=np.float32))
    orig = t.shape
    k = orig[-1]
    x = t.reshape(-1, k // 64, 64)
    y = torch.matmul(x, cq.hadamard_matrix(64, t.device))
    if use_fwht_signs:
        y = y * cq.sign_vector(64, t.device)
    return y.reshape(orig).numpy()


def _encode_bf16_raw(t: torch.Tensor) -> bytes:
    u16 = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy()
    return u16.astype("<u2", copy=False).tobytes()


def _encode_f32_raw(t: torch.Tensor) -> bytes:
    arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite value encountered while packing FP32 control/norm tensor")
    return arr.astype("<f4", copy=False).tobytes()


def _decode_bf16_raw(buf: bytes, shape: Sequence[int]) -> np.ndarray:
    u16 = np.frombuffer(buf, dtype="<u2", count=int(np.prod(shape))).astype(np.uint32)
    f32 = (u16 << np.uint32(16)).view(np.float32)
    return f32.reshape(tuple(shape))


# =============================================================================
# 4. Offline `Q4DY` Packer (`pack_dfly2_q4dy`)
# =============================================================================

def pack_dfly2_q4dy(
    state_dict: Mapping[str, torch.Tensor],
    out_path: str | Path,
    *,
    variant_id: Optional[int] = None,
    scale_div: int = 1,
    prefold_norms_plus_one: bool = True,
    use_fwht_signs: bool = True,
    ctrl_large_dtype: str = "bf16",  # "bf16" or "fp32" for 2D/3D control tensors; 1D norms always FP32
    source_id: str = "unspecified",
    source_sha256_hex: Optional[str] = None,
    model_name: Optional[str] = None,
    quant_profile: str = "Q4DY-W4_G64-FWHT64-TILE32",
    verify_readback: bool = True,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Pack a `DFly2` checkpoint (`variant_id=1 AKTOR_DFLY2_QSA_5L` or
    `variant_id=2 SHISUIKI_DFLY2_R2_HC3_4L`) into a `4,096 B`-header `Q4DY` container
    with `4 KiB`-aligned slabs, `128 B` `q4_tensor_desc_t` directory, full CRC32/SHA-256
    integrity, non-FTZ `ScaleAuditStats`, and optional full disk readback verification.
    """
    t0 = time.perf_counter()
    vid = detect_dfly2_variant(state_dict) if variant_id is None else int(variant_id)
    specs = get_variant_specs(vid, scale_div=scale_div)
    dev = torch.device(device)

    norm_sd, alias_map = normalize_dfly2_state_dict(state_dict, vid)
    expected_names = {sp.name for sp in specs}
    actual_names = set(norm_sd.keys())
    missing = sorted(expected_names - actual_names)
    extra = sorted(actual_names - expected_names)
    if missing:
        raise KeyError(f"Missing {len(missing)} required tensors for {VARIANT_NAMES[vid]}: {missing[:5]}")
    if extra:
        raise KeyError(f"Unexpected {len(extra)} extra tensors for {VARIANT_NAMES[vid]}: {extra[:5]}")

    audit_acc = cq.ScaleAuditAccumulator()
    fwht_seed = cq.FWHT_SEED_CANONICAL if use_fwht_signs else 0

    # Group tensors cleanly into the 3 4 KiB-aligned slabs while preserving deterministic order
    slab_order = ("quant", "stage_c", "ctrl")
    slab_blobs: Dict[str, bytearray] = {s: bytearray() for s in slab_order}
    slab_entries: Dict[str, List[Dict[str, Any]]] = {s: [] for s in slab_order}
    verify_refs: Dict[str, Dict[str, Any]] = {}
    norm_fold_log: List[Dict[str, Any]] = []
    sqnr_list: List[float] = []

    for sp in specs:
        raw_t = norm_sd[sp.name]
        if tuple(raw_t.shape) != sp.expected_shape:
            raise ValueError(
                f"Shape mismatch on {sp.name}: got {tuple(raw_t.shape)}, expected {sp.expected_shape}"
            )
        t_f32 = raw_t.detach().to(device=dev, dtype=torch.float32)
        if not torch.isfinite(t_f32).all():
            raise ValueError(f"Non-finite values in tensor {sp.name}")

        if sp.quantize_w4:
            blob, dq_rot_pad, _s_u16, t_audit, sqnr_db, k_pad = quantize_w4_g64_fwht64_nonftz(
                t_f32,
                use_fwht_signs=use_fwht_signs,
                exp_bias=cq.CANONICAL_EXP_BIAS,
                label=sp.name,
            )
            audit_acc.update(t_audit)
            sqnr_list.append(sqnr_db)
            n_rows, k_orig = int(t_f32.shape[0]), int(t_f32.shape[1])
            tflags = cq.TFLAG_FWHT_SIGNS if use_fwht_signs else 0
            if k_pad != k_orig:
                tflags |= TFLAG_K_ZERO_PADDED_256
            qtype = cq.FMT_HVX_W4_G64
            layout_mode = cq.LAYOUT_HVX_TILE32
            swz = cq.SWZ_HVX_TILE32
            fwht_bs = 64
            gsize = cq.GROUP_SIZE
            ebias = cq.CANONICAL_EXP_BIAS
            ggml_dims = [k_orig, n_rows]
            verify_refs[sp.name] = {
                "kind": "W4",
                "dq_rot_pad": dq_rot_pad,
                "src_f32": t_f32.cpu().numpy(),
                "n_rows": n_rows,
                "k_orig": k_orig,
                "k_pad": k_pad,
                "exp_bias": ebias,
                "use_fwht_signs": use_fwht_signs,
            }
            fmt_label = "W4_G64_FWHT64"
        else:
            if sp.is_gemma_norm and prefold_norms_plus_one:
                raw_mean = float(t_f32.mean().item())
                t_pack = t_f32 + 1.0
                folded_mean = float(t_pack.mean().item())
                norm_fold_log.append(
                    {
                        "name": sp.name,
                        "raw_mean": round(raw_mean, 6),
                        "folded_mean": round(folded_mean, 6),
                    }
                )
            else:
                t_pack = t_f32

            use_bf16 = bool(sp.prefer_bf16_ctrl and ctrl_large_dtype == "bf16")
            if use_bf16:
                blob = _encode_bf16_raw(t_pack)
                qtype = cq.FMT_BF16
                fmt_label = "BF16"
            else:
                blob = _encode_f32_raw(t_pack)
                qtype = cq.FMT_F32
                fmt_label = "F32"

            tflags = 0
            layout_mode = cq.LAYOUT_ROW_MAJOR
            swz = cq.SWZ_NONE
            fwht_bs = 0
            gsize = 1
            ebias = 0
            # GGML dims order: innermost first
            ggml_dims = list(reversed(sp.expected_shape))
            verify_refs[sp.name] = {
                "kind": fmt_label,
                "expected_f32": (
                    _decode_bf16_raw(blob, sp.expected_shape)
                    if use_bf16
                    else t_pack.detach().cpu().numpy().astype(np.float32)
                ),
                "shape": list(sp.expected_shape),
                "is_prefolded_norm": bool(sp.is_gemma_norm and prefold_norms_plus_one),
            }
            sqnr_db = 99.0 if fmt_label == "F32" else 48.0
            k_pad = int(sp.expected_shape[-1])

        # Align each tensor to 128 B inside its slab
        sb = slab_blobs[sp.slab]
        cur_len = len(sb)
        pad_pre = cq.align_up(cur_len, cq.Q4_ALIGN_HVX) - cur_len
        if pad_pre:
            sb.extend(b"\x00" * pad_pre)
        rel_off = len(sb)
        raw_len = len(blob)
        padded_len = cq.align_up(raw_len, cq.Q4_ALIGN_HVX)
        padded_blob = blob + (b"\x00" * (padded_len - raw_len))
        sb.extend(padded_blob)

        slab_entries[sp.slab].append(
            {
                "spec": sp,
                "rel_off": rel_off,
                "raw_bytes": raw_len,
                "byte_size": padded_len,
                "crc32": cq.crc32_u32(padded_blob),
                "qtype": qtype,
                "fmt_label": fmt_label,
                "layout_mode": layout_mode,
                "swizzle_id": swz,
                "fwht_block_size": fwht_bs,
                "fwht_seed": fwht_seed if fwht_bs > 0 else 0,
                "group_size": gsize,
                "scale_exp_bias": ebias,
                "flags": tflags,
                "ggml_dims": ggml_dims,
                "k_pad": k_pad,
                "sqnr_db": round(sqnr_db, 4),
            }
        )

    # Pad each slab to a 4,096 B UFS O_DIRECT page boundary
    for s in slab_order:
        rem = cq.align_up(len(slab_blobs[s]), cq.Q4_ALIGN_PAGE) - len(slab_blobs[s])
        if rem:
            slab_blobs[s].extend(b"\x00" * rem)

    # Compute exact 4 KiB-aligned container offsets
    tensor_count = len(specs)
    tensor_dir_off = Q4DY_HEADER_BYTES
    tensor_dir_padded = cq.align_up(tensor_count * 128, cq.Q4_ALIGN_PAGE)

    quant_slab_off = tensor_dir_off + tensor_dir_padded
    quant_slab_bytes = len(slab_blobs["quant"])

    stage_c_slab_off = quant_slab_off + quant_slab_bytes
    stage_c_slab_bytes = len(slab_blobs["stage_c"])

    ctrl_slab_off = stage_c_slab_off + stage_c_slab_bytes
    ctrl_slab_bytes = len(slab_blobs["ctrl"])

    slab_base = {
        "quant": quant_slab_off,
        "stage_c": stage_c_slab_off,
        "ctrl": ctrl_slab_off,
    }
    slab_hint = {
        "quant": Q4DY_HINT_QUANT_SLAB,
        "stage_c": Q4DY_HINT_STAGE_C_SLAB,
        "ctrl": Q4DY_HINT_CTRL_SLAB,
    }

    # Build descriptors & manifest tensor table in deterministic canonical spec order
    entry_by_name: Dict[str, Dict[str, Any]] = {}
    for s in slab_order:
        for ent in slab_entries[s]:
            entry_by_name[ent["spec"].name] = ent

    descs_bytes = bytearray()
    manifest_tensors: List[Dict[str, Any]] = []
    for sp in specs:
        ent = entry_by_name[sp.name]
        abs_off = slab_base[sp.slab] + ent["rel_off"]
        desc = cq.pack_tensor_desc(
            file_offset=abs_off,
            byte_size=ent["byte_size"],
            ggml_dims=ent["ggml_dims"],
            flags=ent["flags"],
            fwht_seed=ent["fwht_seed"],
            crc32=ent["crc32"],
            region_hint=slab_hint[sp.slab],
            tensor_id=sp.tensor_id,
            layer_id=sp.layer_id,
            qtype=ent["qtype"],
            fwht_block_size=ent["fwht_block_size"],
            layout_mode=ent["layout_mode"],
            group_size=ent["group_size"],
            scale_exp_bias=ent["scale_exp_bias"],
            swizzle_id=ent["swizzle_id"],
        )
        descs_bytes.extend(desc)
        manifest_tensors.append(
            {
                "name": sp.name,
                "tensor_id": sp.tensor_id,
                "layer_id": sp.layer_id,
                "slab": sp.slab,
                "shape": list(sp.expected_shape),
                "k_pad": ent["k_pad"],
                "fmt": ent["fmt_label"],
                "qtype": ent["qtype"],
                "layout_mode": ent["layout_mode"],
                "fwht_block_size": ent["fwht_block_size"],
                "fwht_seed": ent["fwht_seed"],
                "scale_exp_bias": ent["scale_exp_bias"],
                "flags": ent["flags"],
                "offset": abs_off,
                "raw_bytes": ent["raw_bytes"],
                "nbytes": ent["byte_size"],
                "crc32": ent["crc32"],
                "is_prefolded_norm": bool(sp.is_gemma_norm and prefold_norms_plus_one),
                "sqnr_db": ent["sqnr_db"],
            }
        )

    dir_pad_tail = tensor_dir_padded - len(descs_bytes)
    if dir_pad_tail:
        descs_bytes.extend(b"\x00" * dir_pad_tail)

    meta_json_off = ctrl_slab_off + ctrl_slab_bytes
    meta_obj = {
        "format": "Q4DY",
        "version": "1.0",
        "variant_id": vid,
        "variant_name": VARIANT_NAMES[vid],
        "scale_div": int(scale_div),
        "source_id": str(source_id),
        "quant_profile": str(quant_profile),
        "prefold_norms_plus_one": bool(prefold_norms_plus_one),
        "use_fwht_signs": bool(use_fwht_signs),
        "tensor_count": tensor_count,
        "norm_fold_count": len(norm_fold_log),
        "norm_fold_sample": norm_fold_log[:6],
        "tensors": [
            {
                "name": t["name"],
                "tensor_id": t["tensor_id"],
                "layer_id": t["layer_id"],
                "slab": t["slab"],
                "shape": t["shape"],
                "k_pad": t["k_pad"],
                "fmt": t["fmt"],
                "offset": t["offset"],
                "nbytes": t["nbytes"],
                "is_prefolded_norm": t["is_prefolded_norm"],
            }
            for t in manifest_tensors
        ],
    }
    meta_raw = (json.dumps(meta_obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    meta_json_bytes = len(meta_raw)
    meta_padded = meta_raw + (b"\x00" * (cq.align_up(meta_json_bytes, cq.Q4_ALIGN_PAGE) - meta_json_bytes))

    # Concatenate full payload [4096 .. total_file_bytes) for SHA-256 & CRC32
    total_file_bytes = meta_json_off + len(meta_padded)
    assert (total_file_bytes % cq.Q4_ALIGN_PAGE) == 0

    payload_sha = hashlib.sha256()
    payload_crc = 0
    import zlib as _zlib
    for chunk in (descs_bytes, slab_blobs["quant"], slab_blobs["stage_c"], slab_blobs["ctrl"], meta_padded):
        payload_sha.update(chunk)
        payload_crc = _zlib.crc32(chunk, payload_crc) & 0xFFFFFFFF
    payload_sha_bytes = payload_sha.digest()

    # Geometry fields per variant
    h = 2048 // scale_div
    hd = 256 // scale_div
    if vid == VARIANT_AKTOR_DFLY2_QSA_5L:
        n_layers = 5
        inter = 6144 // scale_div
        corr_inter = 2048 // scale_div
        hc_count, hc_lr, sa_rank = 1, 0, 0
        mask_tok = 248077
        n_qsa_kv = 5
        qsa_ids = [23, 27, 31, 35, 39, 0, 0, 0]
        corr_kv_layer = 39
        has_conf = 1
        hflags = (
            Q4DY_FLAG_HAS_CRC32
            | Q4DY_FLAG_HAS_PAYLOAD_SHA256
            | Q4DY_FLAG_USE_OUTPUT_GATE
            | Q4DY_FLAG_HAS_CONFIDENCE_HEAD
        )
        default_mname = "aktor-lab/DFly2-QSA-Qwen4-35B-A3B"
    else:
        n_layers = 4
        inter = 8192 // scale_div
        corr_inter = 4096 // scale_div
        hc_count = 3
        hc_lr = max(64, (192 // scale_div) // 64 * 64) if scale_div > 1 else 192
        sa_rank = max(32, 256 // scale_div)
        mask_tok = 248319
        n_qsa_kv = 4
        qsa_ids = [23, 27, 31, 35, 0, 0, 0, 0]
        corr_kv_layer = 39
        has_conf = 0
        hflags = (
            Q4DY_FLAG_HAS_CRC32
            | Q4DY_FLAG_HAS_PAYLOAD_SHA256
            | Q4DY_FLAG_USE_OUTPUT_GATE
            | Q4DY_FLAG_HC3_NATIVE
            | Q4DY_FLAG_STAGE_C_HOISTED
        )
        default_mname = "shisuiki/Qwen4-35B-A3B-DFly2"

    if prefold_norms_plus_one:
        hflags |= Q4DY_FLAG_NORMS_PREFOLDED

    mname_b = (model_name or default_mname).encode("utf-8")[:127].ljust(128, b"\x00")
    qprof_b = quant_profile.encode("utf-8")[:63].ljust(64, b"\x00")
    if source_sha256_hex:
        src_sha_b = bytes.fromhex(source_sha256_hex)[:32].ljust(32, b"\x00")
    else:
        src_sha_b = hashlib.sha256(f"{source_id}:{VARIANT_NAMES[vid]}".encode("utf-8")).digest()

    def _pack_hdr(hcrc: int) -> bytes:
        return struct.pack(
            _Q4DY_HDR_FMT,
            # [0..31]
            Q4_MAGIC_DFLY2,
            Q4DY_FORMAT_VERSION,
            Q4DY_HEADER_BYTES,
            hflags,
            total_file_bytes,
            hcrc,
            cq.LAYOUT_HVX_TILE32,
            # [32..191]
            vid,
            n_layers,
            h,
            inter,
            corr_inter,
            16,
            2,
            hd,
            max(16, 64 // scale_div),
            hc_count,
            hc_lr,
            sa_rank,
            8,
            7,
            248320,
            mask_tok,
            n_qsa_kv,
            corr_kv_layer,
            *qsa_ids,
            11, 11, 10, 0,
            10000000.0,
            1e-6,
            1.0 / math.sqrt(float(hd)),
            has_conf,
            1 if prefold_norms_plus_one else 0,
            64,
            fwht_seed,
            0, 0,
            # [192..279]
            tensor_dir_off,
            tensor_count,
            quant_slab_off,
            quant_slab_bytes,
            ctrl_slab_off,
            ctrl_slab_bytes,
            stage_c_slab_off,
            stage_c_slab_bytes,
            meta_json_off,
            meta_json_bytes,
            payload_crc,
            0,
            # [280..535]
            mname_b,
            qprof_b,
            src_sha_b,
            payload_sha_bytes,
            # [536..567]
            *audit_acc.pack_tuple(),
            # [568..4095]
            b"\x00" * 3528,
        )

    hdr_bytes = _pack_hdr(cq.crc32_u32(_pack_hdr(0)))
    assert len(hdr_bytes) == Q4DY_HEADER_BYTES

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(hdr_bytes)
        f.write(descs_bytes)
        f.write(slab_blobs["quant"])
        f.write(slab_blobs["stage_c"])
        f.write(slab_blobs["ctrl"])
        f.write(meta_padded)

    file_sha256 = cq.sha256_file(str(out_p)).hex()
    manifest: Dict[str, Any] = {
        "schema_version": "harmony.eg_b5.q4dy_pack_manifest.v1",
        "magic": "Q4DY",
        "variant_id": vid,
        "variant_name": VARIANT_NAMES[vid],
        "scale_div": int(scale_div),
        "tensor_count": tensor_count,
        "total_bytes": total_file_bytes,
        "total_mib": round(total_file_bytes / 1048576.0, 4),
        "slabs": {
            "tensor_dir": {"offset": tensor_dir_off, "bytes": tensor_dir_padded},
            "quant_slab": {"offset": quant_slab_off, "bytes": quant_slab_bytes},
            "stage_c_slab": {"offset": stage_c_slab_off, "bytes": stage_c_slab_bytes},
            "ctrl_slab": {"offset": ctrl_slab_off, "bytes": ctrl_slab_bytes},
            "meta_json": {"offset": meta_json_off, "bytes": meta_json_bytes, "padded_bytes": len(meta_padded)},
        },
        "w4_sqnr_db": {
            "count": len(sqnr_list),
            "min": round(min(sqnr_list), 4) if sqnr_list else 0.0,
            "mean": round(sum(sqnr_list) / len(sqnr_list), 4) if sqnr_list else 0.0,
            "max": round(max(sqnr_list), 4) if sqnr_list else 0.0,
        },
        "norm_fold_count": len(norm_fold_log),
        "normalized_alias_count": len(alias_map),
        "scale_audit": audit_acc.to_dict(),
        "payload_crc32": payload_crc,
        "payload_sha256": payload_sha_bytes.hex(),
        "file_sha256": file_sha256,
        "tensors": manifest_tensors,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    if verify_readback:
        manifest["readback_verification"] = verify_q4dy_readback(
            out_p,
            verify_refs=verify_refs,
        )

    return manifest


# =============================================================================
# 5. Full Binary Disk Readback & Integrity Verifier (`verify_q4dy_readback`)
# =============================================================================

def parse_q4dy_header(hdr: bytes) -> Dict[str, Any]:
    """Parse and validate a `4,096 B` `Q4DY` header (including header CRC32)."""
    if len(hdr) != Q4DY_HEADER_BYTES:
        raise ValueError(f"Invalid Q4DY header length: {len(hdr)} != {Q4DY_HEADER_BYTES}")
    f = struct.unpack(_Q4DY_HDR_FMT, hdr)
    magic, ver, hbytes, hflags, total_fb, stored_crc, def_lmode = f[:7]
    if magic != Q4_MAGIC_DFLY2:
        raise ValueError(f"Bad Q4DY magic: 0x{magic:08x} (expected 0x{Q4_MAGIC_DFLY2:08x})")
    if ver != Q4DY_FORMAT_VERSION:
        raise ValueError(f"Unsupported Q4DY version: 0x{ver:08x}")
    if hbytes != Q4DY_HEADER_BYTES:
        raise ValueError(f"Invalid header_bytes: {hbytes}")
    hdr_zero_crc = hdr[:24] + b"\x00\x00\x00\x00" + hdr[28:]
    calc_crc = cq.crc32_u32(hdr_zero_crc)
    if calc_crc != stored_crc:
        raise ValueError(f"Q4DY header CRC32 mismatch: calc=0x{calc_crc:08x} != stored=0x{stored_crc:08x}")

    idx = 7
    vid = int(f[idx]); n_layers = int(f[idx + 1]); hidden = int(f[idx + 2])
    inter = int(f[idx + 3]); corr_inter = int(f[idx + 4])
    n_hq = int(f[idx + 5]); n_hkv = int(f[idx + 6]); hd = int(f[idx + 7]); rot_dim = int(f[idx + 8])
    hc_cnt = int(f[idx + 9]); hc_lr = int(f[idx + 10]); sa_rank = int(f[idx + 11])
    blk_sz = int(f[idx + 12]); n_draft = int(f[idx + 13]); vocab = int(f[idx + 14]); mask_tok = int(f[idx + 15])
    n_qsa_kv = int(f[idx + 16]); corr_kv = int(f[idx + 17])
    qsa_ids = [int(x) for x in f[idx + 18 : idx + 26]]
    mrope = [int(x) for x in f[idx + 26 : idx + 30]]
    rope_theta = float(f[idx + 30]); rms_eps = float(f[idx + 31]); attn_scale = float(f[idx + 32])
    has_conf = int(f[idx + 33]); norm_p1 = int(f[idx + 34]); fwht_bs = int(f[idx + 35]); fwht_seed = int(f[idx + 36])

    d0 = idx + 39
    tdir_off, tdir_cnt = int(f[d0]), int(f[d0 + 1])
    qslab_off, qslab_b = int(f[d0 + 2]), int(f[d0 + 3])
    cslab_off, cslab_b = int(f[d0 + 4]), int(f[d0 + 5])
    scslab_off, scslab_b = int(f[d0 + 6]), int(f[d0 + 7])
    meta_off, meta_b = int(f[d0 + 8]), int(f[d0 + 9])
    payload_crc = int(f[d0 + 10])

    p0 = d0 + 12
    mname = f[p0].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    qprof = f[p0 + 1].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    src_sha = f[p0 + 2].hex()
    pay_sha = f[p0 + 3].hex()

    a0 = p0 + 4
    sa = {
        "nan": int(f[a0]),
        "inf": int(f[a0 + 1]),
        "overflow": int(f[a0 + 2]),
        "subnormal": int(f[a0 + 3]),
        "zero": int(f[a0 + 4]),
        "flags": int(f[a0 + 5]),
        "min_abs_nonzero": float(f[a0 + 6]),
        "max_abs_scale": float(f[a0 + 7]),
    }

    return {
        "magic": magic,
        "version": ver,
        "header_bytes": hbytes,
        "flags": hflags,
        "total_file_bytes": int(total_fb),
        "header_crc32": int(stored_crc),
        "default_layout_mode": int(def_lmode),
        "variant_id": vid,
        "variant_name": VARIANT_NAMES.get(vid, f"UNKNOWN_{vid}"),
        "n_layers": n_layers,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "correction_inter_size": corr_inter,
        "n_heads_q": n_hq,
        "n_heads_kv": n_hkv,
        "head_dim": hd,
        "rotary_dim": rot_dim,
        "hc_count": hc_cnt,
        "hc_lowrank": hc_lr,
        "stage_a_rank": sa_rank,
        "block_size": blk_sz,
        "n_draft_tokens": n_draft,
        "vocab_size": vocab,
        "mask_token_id": mask_tok,
        "n_qsa_kv_layers": n_qsa_kv,
        "correction_kv_layer": corr_kv,
        "qsa_kv_layer_ids": qsa_ids[:n_qsa_kv],
        "mrope_sections": mrope,
        "rope_theta": rope_theta,
        "rms_norm_eps": rms_eps,
        "attn_scale": attn_scale,
        "has_confidence_head": bool(has_conf),
        "norms_prefolded_plus_one": bool(norm_p1),
        "fwht_block_size": fwht_bs,
        "fwht_seed": fwht_seed,
        "tensor_dir_off": tdir_off,
        "tensor_count": tdir_cnt,
        "quant_slab_off": qslab_off,
        "quant_slab_bytes": qslab_b,
        "ctrl_slab_off": cslab_off,
        "ctrl_slab_bytes": cslab_b,
        "stage_c_slab_off": scslab_off,
        "stage_c_slab_bytes": scslab_b,
        "meta_json_off": meta_off,
        "meta_json_bytes": meta_b,
        "payload_crc32": payload_crc,
        "model_name": mname,
        "quant_profile": qprof,
        "source_sha256": src_sha,
        "payload_sha256": pay_sha,
        "scale_audit": sa,
    }


def verify_q4dy_readback(
    q4dy_path: str | Path,
    *,
    verify_refs: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Re-open a `.q4dy` / `.q4d` binary from disk and strictly verify:
      1. `Q4DY` `4,096 B` header magic, version, header CRC32, exact file length (% 4096 == 0).
      2. Payload SHA-256 & payload CRC32 over `[4096 .. total_file_bytes)`.
      3. `4 KiB` alignment of directory & all slabs (`quant`, `stage_c`, `ctrl`, `meta_json`).
      4. `ScaleAuditStats` in header (`nan=0, inf=0, overflow=0, subnormal=0`).
      5. Every `q4_tensor_desc_t` alignment (`% 128 == 0`), bounds, and per-tensor CRC32.
      6. Embedded `meta_json` tensor table consistency AND (if `verify_refs` provided)
         bit-exact `W4_G64` `TILE32` dequant round-trip (`max_abs == 0.0`), inverse FWHT-64
         cosine vs original FP32 weights, and exact FP32/BF16 control/norm readback (`max_abs == 0.0`).
    """
    p = Path(q4dy_path)
    file_size = p.stat().st_size
    if (file_size % cq.Q4_ALIGN_PAGE) != 0 or file_size < Q4DY_HEADER_BYTES:
        raise ValueError(f"Q4DY file size {file_size} is not a valid 4 KiB multiple")

    with p.open("rb") as f:
        hdr_raw = f.read(Q4DY_HEADER_BYTES)
        hdr = parse_q4dy_header(hdr_raw)
        if hdr["total_file_bytes"] != file_size:
            raise ValueError(f"Header total_file_bytes={hdr['total_file_bytes']} != disk={file_size}")

        # Verify 4 KiB slab alignment
        for k in ("tensor_dir_off", "quant_slab_off", "stage_c_slab_off", "ctrl_slab_off", "meta_json_off"):
            if (hdr[k] % cq.Q4_ALIGN_PAGE) != 0:
                raise ValueError(f"Slab {k}={hdr[k]} is not 4 KiB aligned")
        for k in ("quant_slab_bytes", "stage_c_slab_bytes", "ctrl_slab_bytes"):
            if (hdr[k] % cq.Q4_ALIGN_PAGE) != 0:
                raise ValueError(f"Slab size {k}={hdr[k]} is not 4 KiB aligned")

        # Verify ScaleAuditStats clean
        sa = hdr["scale_audit"]
        if sa["nan"] != 0 or sa["inf"] != 0 or sa["overflow"] != 0 or sa["subnormal"] != 0:
            raise ValueError(f"Header ScaleAuditStats violation: {sa}")

        # Verify full payload SHA-256 & CRC32
        f.seek(Q4DY_HEADER_BYTES)
        payload_all = f.read(file_size - Q4DY_HEADER_BYTES)
        calc_sha = hashlib.sha256(payload_all).hexdigest()
        calc_crc = cq.crc32_u32(payload_all)
        if calc_sha != hdr["payload_sha256"]:
            raise ValueError(f"Payload SHA-256 mismatch: calc={calc_sha} != hdr={hdr['payload_sha256']}")
        if calc_crc != hdr["payload_crc32"]:
            raise ValueError(f"Payload CRC32 mismatch: calc=0x{calc_crc:08x} != hdr=0x{hdr['payload_crc32']:08x}")

        # Parse embedded meta_json
        meta_slice = payload_all[hdr["meta_json_off"] - Q4DY_HEADER_BYTES : hdr["meta_json_off"] - Q4DY_HEADER_BYTES + hdr["meta_json_bytes"]]
        meta = json.loads(meta_slice.decode("utf-8"))
        tcnt = hdr["tensor_count"]
        expected_tcnt = 73 if hdr["variant_id"] == VARIANT_AKTOR_DFLY2_QSA_5L else 99
        if tcnt != expected_tcnt or len(meta["tensors"]) != tcnt:
            raise ValueError(f"Tensor count mismatch: hdr={tcnt}, meta={len(meta['tensors'])}, exp={expected_tcnt}")

        # Verify every single 128 B tensor descriptor + CRC32 + dequant parity
        traw = payload_all[hdr["tensor_dir_off"] - Q4DY_HEADER_BYTES : hdr["tensor_dir_off"] - Q4DY_HEADER_BYTES + tcnt * 128]
        max_w4_deq_err = 0.0
        min_w4_unrot_cos = 1.0
        max_ctrl_err = 0.0
        w4_checked = 0
        ctrl_checked = 0
        scale_recheck = cq.ScaleAuditAccumulator()

        for i in range(tcnt):
            td = struct.unpack_from(cq._TDESC_FMT, traw, i * 128)
            fo, bs = int(td[0]), int(td[1])
            d0, d1 = int(td[2]), int(td[3])
            tflags, fwht_seed, crc_stored, _rhint = int(td[18]), int(td[19]), int(td[20]), int(td[21])
            tid, lid, qtype, fwht_bs = int(td[22]), int(td[23]), int(td[24]), int(td[25])
            lmode, _ndims, _npl, _sdtype = int(td[26]), int(td[27]), int(td[28]), int(td[29])
            _gsize, ebias, swz = int(td[30]), int(td[31]), int(td[32])

            mrec = meta["tensors"][i]
            if fo != int(mrec["offset"]) or bs != int(mrec["nbytes"]):
                raise ValueError(f"Meta/descriptor offset mismatch on {mrec['name']}")
            if (fo % cq.Q4_ALIGN_HVX) != 0 or (bs % cq.Q4_ALIGN_HVX) != 0:
                raise ValueError(f"Tensor {mrec['name']} not 128B aligned")
            if fo < Q4DY_HEADER_BYTES or fo + bs > file_size:
                raise ValueError(f"Tensor {mrec['name']} OOB: [{fo}, {fo + bs}) > {file_size}")

            blob = payload_all[fo - Q4DY_HEADER_BYTES : fo - Q4DY_HEADER_BYTES + bs]
            if cq.crc32_u32(blob) != crc_stored:
                raise ValueError(f"Per-tensor CRC32 mismatch on {mrec['name']}")

            if qtype == cq.FMT_HVX_W4_G64:
                if lmode != cq.LAYOUT_HVX_TILE32 or swz != cq.SWZ_HVX_TILE32 or fwht_bs != 64:
                    raise ValueError(f"Unexpected W4 ABI metadata on {mrec['name']}")
                n_rows, k_orig = d1, d0
                k_pad = cq.align_up(k_orig, 256)
                exp_bytes = (n_rows // 32) * 17 * k_pad
                if bs < exp_bytes:
                    raise ValueError(f"Truncated W4 tensor {mrec['name']}: {bs} < {exp_bytes}")
                # Extract raw FP16 scales straight from TILE32 payload & re-audit!
                raw_tiles = np.frombuffer(blob[:exp_bytes], dtype=np.uint8).reshape(n_rows // 32, 17 * k_pad)
                s_u16 = np.ascontiguousarray(raw_tiles[:, 16 * k_pad :]).view("<u2")
                sa_t = cq.audit_fp16_scales(s_u16, label=mrec["name"], fail_closed=True, exp_bias=ebias)
                if sa_t["subnormal"] != 0 or sa_t["overflow"] != 0:
                    raise ValueError(f"Readback non-FTZ scale violation on {mrec['name']}: {sa_t}")
                scale_recheck.update(sa_t)

                deq_rot = cq.dequant_matrix_py("W4", blob[:exp_bytes], n_rows, k_pad, exp_bias=ebias)
                if verify_refs is not None and mrec["name"] in verify_refs:
                    ref = verify_refs[mrec["name"]]
                    err = float(np.max(np.abs(deq_rot - ref["dq_rot_pad"])))
                    max_w4_deq_err = max(max_w4_deq_err, err)
                    if err != 0.0:
                        raise ValueError(f"Bit-exact W4 readback mismatch on {mrec['name']}: max_abs={err}")
                    w_rec = inverse_fwht64_np(deq_rot, use_fwht_signs=bool(tflags & cq.TFLAG_FWHT_SIGNS))[:, :k_orig]
                    w_src = ref["src_f32"]
                    a = w_rec.reshape(-1).astype(np.float64)
                    b = w_src.reshape(-1).astype(np.float64)
                    cos = float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-30))
                    min_w4_unrot_cos = min(min_w4_unrot_cos, cos)
                w4_checked += 1
            else:
                shape = tuple(mrec["shape"])
                n_el = int(np.prod(shape))
                if qtype == cq.FMT_F32:
                    arr = np.frombuffer(blob[: n_el * 4], dtype="<f4").reshape(shape)
                elif qtype == cq.FMT_BF16:
                    arr = _decode_bf16_raw(blob[: n_el * 2], shape)
                else:
                    raise ValueError(f"Unsupported control qtype={qtype} on {mrec['name']}")
                if not np.isfinite(arr).all():
                    raise ValueError(f"Non-finite control tensor on readback: {mrec['name']}")
                if verify_refs is not None and mrec["name"] in verify_refs:
                    ref = verify_refs[mrec["name"]]
                    err = float(np.max(np.abs(arr - ref["expected_f32"])))
                    max_ctrl_err = max(max_ctrl_err, err)
                    if err != 0.0:
                        raise ValueError(f"Control tensor readback mismatch on {mrec['name']}: max_abs={err}")
                ctrl_checked += 1

        if scale_recheck.to_dict()["nan"] != 0 or scale_recheck.to_dict()["subnormal"] != 0:
            raise ValueError(f"Global readback scale re-audit failed: {scale_recheck.to_dict()}")

    return {
        "status": "PASS",
        "variant_id": hdr["variant_id"],
        "variant_name": hdr["variant_name"],
        "header_crc_ok": True,
        "payload_sha256_ok": True,
        "payload_crc32_ok": True,
        "slabs_4k_aligned": True,
        "tensors_verified": tcnt,
        "w4_tensors_verified": w4_checked,
        "ctrl_tensors_verified": ctrl_checked,
        "max_w4_dequant_abs_err": max_w4_deq_err,
        "min_w4_unrotated_cos": round(min_w4_unrot_cos, 6),
        "max_ctrl_abs_err": max_ctrl_err,
        "scale_audit_clean": True,
        "norms_prefolded_plus_one": hdr["norms_prefolded_plus_one"],
    }


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="EG-B5 Offline Q4DY Packer (Aktor 5L & Shisuiki v2 HC3 4L)")
    ap.add_argument("--input", default=None, help="Input safetensors file or local HF checkpoint directory")
    ap.add_argument("--out", default=None, help="Output .q4dy / .q4d file path")
    ap.add_argument("--variant", choices=("auto", "aktor", "shisuiki"), default="auto")
    ap.add_argument("--synthetic-variant", choices=("aktor", "shisuiki"), default=None,
                    help="Build & pack a synthetic unit-test checkpoint (never for real-model eval)")
    ap.add_argument("--scale-div", type=int, default=1, help="Dimension divisor (1=production, 8=mini test)")
    ap.add_argument("--no-prefold-norms", action="store_true", help="Disable +1.0 Gemma norm pre-folding")
    ap.add_argument("--no-fwht-signs", action="store_true", help="Disable canonical Rademacher FWHT-64 signs")
    ap.add_argument("--ctrl-dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--verify-readback", action="store_true", default=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--manifest-out", default=None, help="Optional JSON manifest output path")
    args = ap.parse_args(argv)

    if not args.out:
        raise SystemExit("--out is required")

    vmap = {"aktor": VARIANT_AKTOR_DFLY2_QSA_5L, "shisuiki": VARIANT_SHISUIKI_DFLY2_R2_HC3_4L}
    if args.synthetic_variant:
        vid = vmap[args.synthetic_variant]
        sd = build_synthetic_dfly2_state_dict(vid, scale_div=int(args.scale_div))
        src_id = f"synthetic_{args.synthetic_variant}_div{args.scale_div}"
        src_sha = None
    else:
        if not args.input:
            raise SystemExit("Either --input or --synthetic-variant is required")
        from safetensors.torch import load_file  # noqa: WPS433

        inp = Path(args.input)
        if inp.is_dir():
            cands = sorted(inp.glob("*.safetensors"))
            if not cands:
                raise SystemExit(f"No .safetensors files found in {inp}")
            st_path = cands[0]
        else:
            st_path = inp
        sd = load_file(str(st_path), device="cpu")
        vid = None if args.variant == "auto" else vmap[args.variant]
        src_id = st_path.name
        src_sha = cq.sha256_file(str(st_path)).hex()

    manifest = pack_dfly2_q4dy(
        sd,
        args.out,
        variant_id=vid,
        scale_div=int(args.scale_div),
        prefold_norms_plus_one=not args.no_prefold_norms,
        use_fwht_signs=not args.no_fwht_signs,
        ctrl_large_dtype=args.ctrl_dtype,
        source_id=src_id,
        source_sha256_hex=src_sha,
        verify_readback=args.verify_readback,
        device=args.device,
    )
    if args.manifest_out:
        mp = Path(args.manifest_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    rb = manifest.get("readback_verification", {})
    print(
        f"[EG-B5 Q4DY] Packed {manifest['variant_name']} ({manifest['tensor_count']} tensors) -> "
        f"{manifest['total_bytes']:,} B ({manifest['total_mib']:.2f} MiB) | "
        f"W4 SQNR min/mean={manifest['w4_sqnr_db']['min']:.2f}/{manifest['w4_sqnr_db']['mean']:.2f} dB | "
        f"readback={rb.get('status', 'SKIP')} | sha256={manifest['file_sha256'][:16]}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
