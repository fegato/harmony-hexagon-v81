#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/dflash2_v5/eagle3_dflash_v8.py
=======================================

Harmony V8 `M=16..32` HMX Speculation Cliff Module:
  `EAGLE-3 x DFlash2` 5-Tap `{2, 11, 20, 29, 37}` `B=16` Wide / 2-Stage
  Cascaded `K=8+8` Bilingual Co-Distillation + `DSpark` Confidence-Head
  Calibration + `W4Q8` STE-QAT + Dead-Codebook Revival + `.q4d` v8 Export.

Key Architectural Components (0.000% Target-Distribution Distortion):
  1. **5-Tap Early+Mid+Late Feature Fusion (`Eagle3FiveTapFusion`):**
     - Fuses target `block_input` hidden states from layers `{2, 11, 20, 29, 37}`
       across the 40-layer `Qwen4-35B-A3B` trunk (replacing legacy late-only
       `{20, 24, 28, 32, 36}` taps).
     - Independent per-tap RMSNorm equalizes early-layer vs late-layer
       activation norms before learnable tap-gate scaling and SwiGLU-style
       RMSNorm-gated `5*D -> D` projection (`silu(gate_proj(x)) * fc(x)`).
  2. **`B=16` Wide Block-Diffusion & 2-Stage Cascaded `K=8+8` Drafting:**
     - **Wide `B=16` Mode:** Single bidirectional 5-layer diffusion pass over
       `[anchor, <MASK> x 15]` producing `15` draft slots (`K=16` verify batch
       hitting Hexagon v81 HMX `M=16` activation cliff!).
     - **2-Stage Cascaded `K=8+8` Mode:** Stage 1 drafts `7` tokens (`B=8`)
       in `4.3 ms`; when `DSpark` prefix survival exceeds `tau_hi`, Stage 2
       extends the KV context with Stage-1 states and drafts `8` additional
       tokens (`1 + 7 + 8 = 16`) verified in one fused `M=16` HMX trunk sweep.
  3. **Bilingual Arabic + English Composite Loss (`EAL + WTV + Skewed-RKL + CE`):**
     - Composes exact log-prefix Expected Accepted Length (`EAL`), Window Total
       Variation (`WTV`, arXiv:2609.24150 for `T > 0` coupled sampling parity),
       Skewed-Reverse KL, full-vocab CE, Top-1 margin, and `DSpark` binary
       acceptance calibration with explicit Arabic span up-weighting.
  4. **`DSpark` (`arXiv:2607.05147`) Confidence Head & `BigMoMo` Ragged `K`:**
     - Lightweight calibrated MLP predicting per-slot acceptance probability
       `p_hat[i] in (0, 1)` with Platt temperature/bias calibration and ECE/Brier
       diagnostics, feeding dynamic ragged `K in {1..16}` scheduling under
       SM8850 DDR + UFS `BigMoMo` marginal-cost pruning.
  5. **Harmony `W4Q8` STE-QAT + `--revive-dead-codebooks` + `.q4d` v8 Export:**
     - Exact bit-matched `W4_G64` (`FWHT-64`, `scale_exp_bias=+7`, zero
       subnormals) + per-token symmetric `Q8` activation STE across all 46+
       quantized linear layers.
     - Zero-mutation-on-healthy dead zero-scale Arabic codebook revival and
       CRC32-verified `.q4d` (`Q4DF`) v8 container + manifest export.

NOTE (Rule 0 / Rule 1): Synthetic inputs in `--self-test` verify tensor shapes,
gradient flow, quantization bit-exactness, and `.q4d` ABI integrity only —
real acceptance-length gains must always be gated on real quantized checkpoints.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
HW_QUANT_DIR = REPO_ROOT / "hw_quant"
HW_QUANT_V5_DIR = HW_QUANT_DIR / "v5"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(THIS_DIR), str(HW_QUANT_DIR), str(HW_QUANT_V5_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_quantize_qwen4_hvx as cq  # noqa: E402
import dflash2_v6b_align as v6a  # noqa: E402
import gate4_dflash2_v5_ceiling as g4  # noqa: E402
import pack_dflash2_v5_gsq as p_gsq  # noqa: E402

# =============================================================================
# 1. Canonical V8 Constants & `.q4d` Extension Flags
# =============================================================================

EAGLE3_TAP_LAYERS_0BASED: Tuple[int, ...] = (2, 11, 20, 29, 37)
V8_BLOCK_SIZE_WIDE: int = 16
V8_MAX_DRAFT_TOKENS: int = 15
V8_CASCADE_STAGE1_DRAFT: int = 7
V8_CASCADE_STAGE2_DRAFT: int = 8
V8_MFD_NUM_MODES: int = 3
V8_MFD_BRANCH_DEPTH: int = 5
V8_Q4D_MANIFEST_SCHEMA: str = "harmony_q4d_v8_eagle3_dflash2_manifest_v1"
V8_Q4D_ABI_REVISION: int = 8

# Additive `.q4d` header flags (bits 0..3 defined in include/q4_format.h)
Q4_DF_FLAG_EAGLE3_GATED_FUSION: int = 1 << 4
Q4_DF_FLAG_DSPARK_CONF_HEAD: int = 1 << 5
Q4_DF_FLAG_CASCADE_B16: int = 1 << 6
Q4_DF_FLAG_MFD_TREE_B16: int = 1 << 7

# Additive V8 tensor IDs for `.q4d` v8 directory (strictly disjoint from canonical
# colab_quantize_qwen4_hvx._map_df_tid core IDs 100..120!)
Q4_TID_DF_V8_TAP_NORMS: int = 121
Q4_TID_DF_V8_TAP_GATE_W: int = 122
Q4_TID_DF_V8_TAP_GATE_B: int = 123
Q4_TID_DF_V8_FUSION_GATE_PROJ: int = 124
Q4_TID_DF_V8_CONF_NORM: int = 125
Q4_TID_DF_V8_CONF_IN_W: int = 126
Q4_TID_DF_V8_CONF_IN_B: int = 127
Q4_TID_DF_V8_CONF_OUT_W: int = 128
Q4_TID_DF_V8_CONF_OUT_B: int = 129
Q4_TID_DF_V8_CONF_CAL_TEMP: int = 130
Q4_TID_DF_V8_CONF_CAL_BIAS: int = 131
Q4_TID_DF_V8_MODE_EMBD: int = 132  # M=3 learned mode embeddings [3, D] (12 KiB FP16)

# SM8850 V7 `fq1p5` (592 KiB/exp) real skewed unique-expert occupancy curve u(K)
# Verbatim anchors from MOONSHOT_100X_CLEAN_SLATE_ARCHITECTURE.md §2.2:
#   K=1 -> 8.0, K=4 -> 18.1, K=8 -> 30.2, K=16 -> 50.3
SM8850_UNIQUE_EXPERTS_BY_K: Tuple[float, ...] = (
    0.0,   # K=0 (unused)
    8.0,   # K=1
    11.8,  # K=2
    15.1,  # K=3
    18.1,  # K=4
    21.3,  # K=5
    24.4,  # K=6
    27.3,  # K=7
    30.2,  # K=8
    32.9,  # K=9
    35.5,  # K=10
    38.1,  # K=11
    40.6,  # K=12
    43.1,  # K=13
    45.5,  # K=14
    47.9,  # K=15
    50.3,  # K=16
)


@dataclasses.dataclass
class Eagle3DFlashV8Config:
    """Configuration for Harmony V8 `EAGLE-3 x DFlash2` 5-Tap `B=16` Drafter."""

    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    vocab_size: int = g4.DFLASH2_FULL_VOCAB
    mask_token_id: int = g4.DFLASH2_MASK_TOKEN_ID
    block_size: int = V8_BLOCK_SIZE_WIDE
    cascade_stage1_draft: int = V8_CASCADE_STAGE1_DRAFT
    cascade_stage2_draft: int = V8_CASCADE_STAGE2_DRAFT
    sliding_window: int = g4.DFLASH2_SLIDING_WINDOW
    rope_theta: float = g4.DFLASH2_ROPE_THETA
    rms_norm_eps: float = 1e-6
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = g4.DFLASH2_SELECTOR_TOP_K
    target_layer_ids: Tuple[int, ...] = EAGLE3_TAP_LAYERS_0BASED
    use_gemma_norm: bool = False
    conf_head_hidden: int = 256
    dspark_tau_hi: float = 0.85
    dspark_tau_lo: float = 0.45
    mfd_num_modes: int = V8_MFD_NUM_MODES
    mfd_branch_depth: int = V8_MFD_BRANCH_DEPTH

    def __post_init__(self) -> None:
        self.target_layer_ids = tuple(int(x) for x in self.target_layer_ids)
        if len(self.target_layer_ids) != 5:
            raise ValueError(f"V8 EAGLE-3 fusion requires exactly 5 tap layers, got {self.target_layer_ids}")
        if list(self.target_layer_ids) != sorted(set(self.target_layer_ids)):
            raise ValueError(f"target_layer_ids must be strictly ascending & unique: {self.target_layer_ids}")
        if self.block_size < 2 or self.block_size > 32:
            raise ValueError(f"block_size must be in [2, 32], got {self.block_size}")
        if self.cascade_stage1_draft < 1 or self.cascade_stage2_draft < 1:
            raise ValueError("cascade_stage1_draft and cascade_stage2_draft must be >= 1")
        if self.hidden_size % self.conv_group_size != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by conv_group_size ({self.conv_group_size})"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.conf_head_hidden < 16:
            raise ValueError(f"conf_head_hidden must be >= 16, got {self.conf_head_hidden}")
        if self.mfd_num_modes < 1 or self.mfd_num_modes > 8:
            raise ValueError(f"mfd_num_modes must be in [1, 8], got {self.mfd_num_modes}")
        if self.mfd_branch_depth < 1 or self.mfd_branch_depth > 15:
            raise ValueError(f"mfd_branch_depth must be in [1, 15], got {self.mfd_branch_depth}")

    @property
    def num_taps(self) -> int:
        return len(self.target_layer_ids)

    @property
    def n_draft_tokens(self) -> int:
        return self.block_size - 1

    def to_base_dflash2_config(self) -> g4.DFlash2Config:
        """Convert to legacy `DFlash2Config` for shared layer & selector reuse."""
        return g4.DFlash2Config(
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            vocab_size=self.vocab_size,
            mask_token_id=self.mask_token_id,
            block_size=self.block_size,
            sliding_window=self.sliding_window,
            rope_theta=self.rope_theta,
            rms_norm_eps=self.rms_norm_eps,
            conv_kernel_size=self.conv_kernel_size,
            conv_group_size=self.conv_group_size,
            selector_rank=self.selector_rank,
            selector_top_k=self.selector_top_k,
            num_taps=self.num_taps,
            use_gemma_norm=self.use_gemma_norm,
        )

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "architectures": ["Eagle3DFlashV8ForCausalLM"],
            "model_type": "eagle3_dflash2_v8",
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
            "sliding_window": self.sliding_window,
            "rope_theta": self.rope_theta,
            "rms_norm_eps": self.rms_norm_eps,
            "use_gemma_norm": self.use_gemma_norm,
            "dflash_config": {
                "target_layer_ids": list(self.target_layer_ids),
                "mask_token_id": self.mask_token_id,
                "block_size": self.block_size,
                "cascade_stage1_draft": self.cascade_stage1_draft,
                "cascade_stage2_draft": self.cascade_stage2_draft,
                "conv_kernel_size": self.conv_kernel_size,
                "conv_group_size": self.conv_group_size,
                "selector_rank": self.selector_rank,
                "selector_top_k": self.selector_top_k,
                "fusion_type": "eagle3_rmsnorm_gated_5tap",
                "conf_head_hidden": self.conf_head_hidden,
                "dspark_tau_hi": self.dspark_tau_hi,
                "dspark_tau_lo": self.dspark_tau_lo,
                "mfd_num_modes": self.mfd_num_modes,
                "mfd_branch_depth": self.mfd_branch_depth,
                "mfd_mode_embed_tid": Q4_TID_DF_V8_MODE_EMBD,
            },
        }


# =============================================================================
# 2. 5-Tap EAGLE-3 RMSNorm-Gated Feature Fusion (`5*D -> D`)
# =============================================================================

class Eagle3FiveTapFusion(nn.Module):
    """
    EAGLE-3 5-Tap RMSNorm-Gated Feature Fusion Projection (`5 x D -> D`):
      1. Accepts `[..., 5, D]` or `[..., 5*D]` tapped hidden states from target
         layers `{2, 11, 20, 29, 37}`.
      2. Applies independent per-tap RMSNorm (`tap_norms[t]`) so shallow
         (`L2`, `L11`) and deep (`L29`, `L37`) features enter on matched scales.
      3. Computes data-dependent tap importance gates `g = 2 * sigmoid(tap_gate(x_norm))`
         (`g ~= 1.0` at init) weighting each normalized tap slice.
      4. Fuses via SwiGLU-style RMSNorm-gated projection:
           `fused = rms_norm(silu(gate_proj(x_gated)) * fc(x_gated), hidden_norm)`
         preserving `fc.weight [D, 5*D]` and `hidden_norm [D]` 1:1 with the
         canonical `Q4DF` layout!
    """

    def __init__(self, cfg: Eagle3DFlashV8Config) -> None:
        super().__init__()
        self.num_taps = cfg.num_taps
        self.hidden_size = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        self.use_gemma_norm = cfg.use_gemma_norm

        fused_in = self.num_taps * self.hidden_size
        self.tap_norms = nn.Parameter(torch.ones(self.num_taps, self.hidden_size))
        self.tap_gate = nn.Linear(fused_in, self.num_taps, bias=True)
        self.fc = nn.Linear(fused_in, self.hidden_size, bias=False)
        self.gate_proj = nn.Linear(fused_in, self.hidden_size, bias=False)
        self.hidden_norm = nn.Parameter(torch.ones(self.hidden_size))

        # Neutral initialization: tap_gate outputs ~0 -> 2*sigmoid(0) == 1.0
        nn.init.zeros_(self.tap_gate.weight)
        nn.init.zeros_(self.tap_gate.bias)

    def forward(self, taps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
          taps: `[..., 5, D]` or `[..., 5*D]` target hidden-state taps.
        Returns:
          `(h_fused [..., D], tap_weights [..., 5])`.
        """
        if taps.ndim >= 2 and taps.shape[-2] == self.num_taps and taps.shape[-1] == self.hidden_size:
            lead_shape = taps.shape[:-2]
            x_5d = taps
        elif taps.shape[-1] == self.num_taps * self.hidden_size:
            lead_shape = taps.shape[:-1]
            x_5d = taps.reshape(*lead_shape, self.num_taps, self.hidden_size)
        else:
            raise ValueError(
                f"Expected taps shape [..., {self.num_taps}, {self.hidden_size}] or "
                f"[..., {self.num_taps * self.hidden_size}], got {tuple(taps.shape)}"
            )

        # Independent per-tap RMSNorm across early/mid/late layers
        xf = x_5d.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        w_t = (self.tap_norms.float() + 1.0) if self.use_gemma_norm else self.tap_norms.float()
        x_norm = (xf * inv_rms * w_t).to(dtype=taps.dtype)  # [..., 5, D]

        flat_norm = x_norm.reshape(*lead_shape, self.num_taps * self.hidden_size)
        tap_weights = 2.0 * torch.sigmoid(self.tap_gate(flat_norm).float())  # [..., 5] in (0, 2)
        x_gated = (x_norm.float() * tap_weights.unsqueeze(-1)).to(dtype=taps.dtype)
        flat_gated = x_gated.reshape(*lead_shape, self.num_taps * self.hidden_size)

        val = self.fc(flat_gated)
        gate = F.silu(self.gate_proj(flat_gated))
        fused = val * gate
        h_out = g4.rms_norm_df(fused, self.hidden_norm, self.eps, self.use_gemma_norm)
        return h_out, tap_weights


# =============================================================================
# 3. DSpark Confidence Head & BigMoMo Dynamic Ragged K in {1..16}
# =============================================================================

class DSparkConfidenceHead(nn.Module):
    """
    `DSpark` (`arXiv:2607.05147`) Confidence Head with Platt Calibration:
      Maps each draft hidden state `fn[i]` `[D]` to a calibrated acceptance
      probability `p_hat[i] = sigmoid((logit_i / cal_temp) + cal_bias)` in `(0, 1)`.
    """

    def __init__(self, cfg: Eagle3DFlashV8Config) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.conf_hidden = cfg.conf_head_hidden
        self.eps = cfg.rms_norm_eps
        self.use_gemma_norm = cfg.use_gemma_norm

        self.norm = nn.Parameter(torch.ones(cfg.hidden_size))
        self.proj_in = nn.Linear(cfg.hidden_size, cfg.conf_head_hidden, bias=True)
        self.proj_out = nn.Linear(cfg.conf_head_hidden, 1, bias=True)
        # Platt calibration parameters (temperature > 0 via softplus/clamp + scalar bias)
        self.cal_log_temp = nn.Parameter(torch.zeros(1))
        self.cal_bias = nn.Parameter(torch.zeros(1))

    @property
    def cal_temp(self) -> torch.Tensor:
        return torch.exp(self.cal_log_temp.clamp(-2.0, 2.0))

    def forward_logits(self, fn: torch.Tensor) -> torch.Tensor:
        """Compute calibrated pre-sigmoid acceptance logits `[..., N_draft]`."""
        xn = g4.rms_norm_df(fn, self.norm, self.eps, self.use_gemma_norm)
        h = F.silu(self.proj_in(xn))
        raw = self.proj_out(h).squeeze(-1).float()
        return raw / self.cal_temp + self.cal_bias

    def forward(self, fn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(conf_logits [..., N_draft], conf_probs [..., N_draft])`."""
        logits = self.forward_logits(fn)
        probs = torch.sigmoid(logits)
        return logits, probs


def compute_dspark_calibration_loss(
    conf_logits: torch.Tensor,         # [N_draft] or [B, N_draft] float32
    accept_targets: torch.Tensor,      # same shape, binary {0,1} or soft verifier prob in [0,1]
    *,
    brier_weight: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    `DSpark` confidence-head calibration loss:
      `L_conf = BCEWithLogits(conf_logits, accept_targets) + brier_weight * MSE(sigmoid(conf_logits), accept_targets)`
    Also reports Expected Calibration Error (ECE, 10 bins) and Brier score.
    """
    logits = conf_logits.float().reshape(-1)
    targets = accept_targets.float().reshape(-1).clamp(0.0, 1.0)
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    brier = F.mse_loss(probs, targets)
    loss = bce + float(brier_weight) * brier

    # 10-bin ECE diagnostic (detached)
    with torch.no_grad():
        p_d = probs.detach()
        t_d = targets.detach()
        n = max(int(p_d.numel()), 1)
        ece = 0.0
        for b in range(10):
            lo = 0.1 * b
            hi = 0.1 * (b + 1)
            mask = (p_d >= lo) & (p_d <= hi if b == 9 else p_d < hi)
            cnt = int(mask.sum().item())
            if cnt > 0:
                ece += (cnt / float(n)) * abs(float(p_d[mask].mean().item()) - float(t_d[mask].mean().item()))

    metrics = {
        "bce": float(bce.detach().item()),
        "brier": float(brier.detach().item()),
        "ece": float(ece),
        "mean_pred_conf": float(probs.detach().mean().item()),
        "mean_target_acc": float(targets.detach().mean().item()),
    }
    return loss, metrics


def schedule_dspark_bigmomo_k(
    conf_probs: Sequence[float],
    *,
    min_k: int = 1,
    max_k: int = 16,
    tau_lo: float = 0.45,
    tau_hi: float = 0.85,
    ram_hit_rate: float = 1.0,
    ufs_bw_gbps: float = 3.551,
    dense_verify_ms: float = 16.80,
    draft_stage1_ms: float = 4.30,
    draft_stage2_ms: float = 4.30,
    enable_cascade: bool = True,
) -> Dict[str, Any]:
    """
    Python mirror of the C11 `DSpark + BigMoMo` dynamic ragged `K in {1..16}` scheduler:
      - Computes cumulative prefix survival `S_j = prod_{i=0}^{j} p_hat[i]`.
      - Estimates SM8850 `Qwen4-35B-A3B` V7 `fq1p5` verify latency (`dense + MoE DDR + UFS miss`).
      - Maximizes `E[AL(K)] / T_step(K)` subject to `S_{K-2} >= tau_lo` (and Stage-2
        `K > 8` gated on Stage-1 survival >= `tau_hi` when `enable_cascade=True`).
    """
    p = [max(0.0, min(1.0, float(x))) for x in conf_probs]

    # Prefix survival probabilities S[j] = P(slots 0..j all accepted)
    surv: List[float] = []
    acc_p = 1.0
    for val in p:
        acc_p *= val
        surv.append(acc_p)

    stage1_surv = surv[min(6, len(surv) - 1)] if surv else 0.0
    allow_stage2 = bool(enable_cascade) and (stage1_surv >= float(tau_hi))
    cap_k = max(1, min(int(max_k), 16, len(surv) + 1))
    if not allow_stage2 and cap_k > 8:
        cap_k = 8
    lo_k = max(1, min(int(min_k), cap_k))
    hi_k = cap_k
    miss_frac = max(0.0, min(1.0, 1.0 - float(ram_hit_rate)))
    ufs_bw = max(float(ufs_bw_gbps), 0.25)

    best_k = lo_k
    best_rate = -1.0
    best_eal = 1.0
    best_ms = dense_verify_ms + (40.0 * 8.0 * (592.0 / 1024.0) * 1.048576 / 62.46)

    for k in range(lo_k, hi_k + 1):
        if k > 1:
            s_tail = surv[k - 2]
            if s_tail < float(tau_lo) and k > lo_k:
                break
        if k > 8 and not allow_stage2:
            break
        eal_k = 1.0 + sum(surv[: k - 1])
        u_k = SM8850_UNIQUE_EXPERTS_BY_K[k]
        moe_mib = 40.0 * u_k * (592.0 / 1024.0)
        t_ddr = float(dense_verify_ms) + (moe_mib * 1.048576 / 62.46)
        t_ufs = (moe_mib * miss_frac * 1.048576 / ufs_bw) if miss_frac > 0.0 else 0.0
        t_draft = 0.0 if k == 1 else (float(draft_stage1_ms) if k <= 8 else float(draft_stage1_ms + draft_stage2_ms))
        t_tot = max(t_ddr + t_ufs + t_draft, 1e-3)
        rate = eal_k / t_tot
        if rate > best_rate:
            best_rate = rate
            best_k = k
            best_eal = eal_k
            best_ms = t_tot

    return {
        "chosen_k": int(best_k),
        "n_draft": int(best_k - 1),
        "expected_al": round(best_eal, 4),
        "est_step_ms": round(best_ms, 4),
        "est_tok_per_s": round(best_rate * 1000.0, 2),
        "stage1_survival": round(stage1_surv, 4),
        "stage2_enabled": bool(best_k > 8),
        "hmx_cliff_hit": bool(best_k >= 16),
    }


# =============================================================================
# 4. Eagle3DFlashV8Net — Full B=16 Wide + 2-Stage Cascaded K=8+8 Drafter
# =============================================================================

@dataclasses.dataclass
class CascadeDraftOutput:
    """Outputs of a 2-stage cascaded `K=8+8` forward pass."""

    fn_stage1: torch.Tensor        # [stage1_draft, D]
    fn_stage2: Optional[torch.Tensor]  # [stage2_draft, D] or None if gated off
    fn_all: torch.Tensor           # [n_total_draft, D]
    conf_logits: torch.Tensor      # [n_total_draft]
    conf_probs: torch.Tensor       # [n_total_draft]
    stage1_survival: float
    stage2_triggered: bool
    recommended_k: int


@dataclasses.dataclass
class MfdTreeDraftOutput:
    """Outputs of a single-pass `1 + M*d` (`1 + 3x5 = 16`) Multi-Future Drafting pass."""

    fn_branches: torch.Tensor      # [M, d, D]
    fn_flat: torch.Tensor          # [M * d, D]
    conf_logits: torch.Tensor      # [M, d]
    conf_probs: torch.Tensor       # [M, d]
    parent: List[int]              # length 1 + M*d (-1 for root anchor)
    branch_ids: List[int]          # length 1 + M*d (-1 for root anchor)
    depth_offsets: List[int]       # length 1 + M*d (0 for root, 1..d per branch)
    attn_mask: torch.Tensor        # [1, 1, 1 + M*d, S_ctx + 1 + M*d] bool


def build_mfd_tree_layout(n_modes: int = V8_MFD_NUM_MODES, branch_depth: int = V8_MFD_BRANCH_DEPTH) -> Dict[str, Any]:
    """Build exact parent-indexed `1 + M*d` MFD tree layout (canonical `1 + 3x5 = 16`)."""
    m_cnt = int(n_modes)
    d_len = int(branch_depth)
    if m_cnt < 1 or d_len < 1 or (1 + m_cnt * d_len) > 32:
        raise ValueError(f"Invalid MFD tree geometry: n_modes={m_cnt}, branch_depth={d_len}")
    parent: List[int] = [-1]
    branch_ids: List[int] = [-1]
    depth_offsets: List[int] = [0]
    for m in range(m_cnt):
        for r in range(d_len):
            slot = 1 + m * d_len + r
            parent.append(0 if r == 0 else (slot - 1))
            branch_ids.append(m)
            depth_offsets.append(r + 1)
    return {
        "n_modes": m_cnt,
        "branch_depth": d_len,
        "block_size": 1 + m_cnt * d_len,
        "parent": parent,
        "branch_ids": branch_ids,
        "depth_offsets": depth_offsets,
    }


def build_mfd_branch_isolated_attn_mask(
    ctx_len: int,
    n_modes: int = V8_MFD_NUM_MODES,
    branch_depth: int = V8_MFD_BRANCH_DEPTH,
    *,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Build exact `[1, 1, B_blk, ctx_len + B_blk]` boolean branch-isolated attention mask for
    `1 + M*d` (`1 + 3x5 = 16`) Multi-Future Drafting:
      - Every slot attends to ALL strictly past target context KVs `[0 .. ctx_len - 1]`.
      - Anchor slot `0` attends ONLY to past context + itself (`slot 0`), NEVER to any draft
        branch (guarantees zero cross-branch leakage through anchor across layers!).
      - Each draft slot in branch `m` attends to past context + anchor `slot 0` + all slots
        in the SAME branch `m` (bidirectional within branch `m`, strictly `0` cross-branch
        attention to any sibling branch `m' != m`).
    """
    layout = build_mfd_tree_layout(n_modes, branch_depth)
    b_blk = int(layout["block_size"])
    branch_ids: List[int] = layout["branch_ids"]
    c_len = max(0, int(ctx_len))
    mask = torch.zeros((1, 1, b_blk, c_len + b_blk), dtype=torch.bool, device=device)
    if c_len > 0:
        mask[:, :, :, :c_len] = True
    # Anchor attends only to itself inside the block
    mask[:, :, 0, c_len + 0] = True
    # Each branch slot attends to anchor + all slots in its own branch only
    for i in range(1, b_blk):
        mask[:, :, i, c_len + 0] = True
        bm = branch_ids[i]
        for j in range(1, b_blk):
            if branch_ids[j] == bm:
                mask[:, :, i, c_len + j] = True
    return mask


def _df2_tree_dynamic_conv2(
    x: torch.Tensor,
    dyn: torch.Tensor,
    base_kernel: torch.Tensor,
    group_size: int,
    parent_idx: Sequence[int],
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Tree-parent dynamic causal conv2: lag-1 tap reads `x[parent_idx[i]]` (0 for root),
    preventing cross-branch conv leakage between sibling MFD futures!"""
    n_groups = x.shape[-1] // group_size
    k0 = base_kernel[0].unsqueeze(0) + dyn[:, :n_groups].repeat_interleave(group_size, dim=-1)
    k1 = base_kernel[1].unsqueeze(0) + dyn[:, n_groups : 2 * n_groups].repeat_interleave(group_size, dim=-1)
    out = k0 * x
    if x.shape[0] > 1:
        p_t = torch.tensor(parent_idx, device=x.device, dtype=torch.long)
        has_p = p_t >= 0
        safe_p = p_t.clamp(min=0)
        x_prev = x.index_select(0, safe_p) * has_p.unsqueeze(-1).to(dtype=x.dtype)
        out = out + k1 * x_prev
    return out if residual is None else (residual + out)


class Eagle3DFlashV8Net(nn.Module):
    """
    Harmony V8 `EAGLE-3 x DFlash2` 5-Tap `{2, 11, 20, 29, 37}` `B=16` Drafter:
      - `fusion`: 5-tap RMSNorm-gated feature fusion (`5*D -> D`)
      - `layers`: 5-layer bidirectional grouped dynamic-conv transformer
      - `norm`: final RMSNorm
      - `candidate_selector`: rank-256 top-16 predecessor/successor codebooks
      - `conf_head`: `DSpark` calibrated per-slot acceptance probability head
      - `mode_embed`: `M=3` learned Multi-Future Drafting mode embeddings (`[3, D]`, `12 KiB` FP16)
    """

    def __init__(self, cfg: Eagle3DFlashV8Config) -> None:
        super().__init__()
        self.cfg = cfg
        base_cfg = cfg.to_base_dflash2_config()
        self.fusion = Eagle3FiveTapFusion(cfg)
        self.layers = nn.ModuleList([g4.DFlash2Layer(base_cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = nn.Parameter(torch.ones(cfg.hidden_size))
        self.candidate_selector = g4.CandidateSelector(base_cfg)
        self.conf_head = DSparkConfidenceHead(cfg)
        # M=3 learned mode embeddings ([3, 2048] = 12 KiB FP16, Q4_TID_DF_V8_MODE_EMBD=132).
        # Deterministic small symmetry-breaking init prevents mode collapse without perturbing global RNG.
        _gen = torch.Generator().manual_seed(Q4_TID_DF_V8_MODE_EMBD)
        _init_me = torch.randn((cfg.mfd_num_modes, cfg.hidden_size), generator=_gen) * 0.02
        self.mode_embed = nn.Parameter(_init_me)

    def precompute_ctx_kv(
        self,
        ctx_taps: torch.Tensor,  # [S, 5, D] or [S, 5*D]
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        """Fuse 5-tap context features and precompute rotated K/V for all 5 drafter layers."""
        cfg = self.cfg
        S = int(ctx_taps.shape[0])
        h_ctx, tap_weights = self.fusion(ctx_taps)  # [S, D], [S, 5]
        pos_ctx = torch.arange(S, device=ctx_taps.device, dtype=torch.int64)
        kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            kc = layer.self_attn.k_proj(h_ctx).reshape(1, S, cfg.num_key_value_heads, cfg.head_dim)
            vc = layer.self_attn.v_proj(h_ctx).reshape(1, S, cfg.num_key_value_heads, cfg.head_dim)
            kc = g4.rms_norm_df(kc, layer.self_attn.k_norm, cfg.rms_norm_eps, cfg.use_gemma_norm)
            kc = g4.rope_neox_df(kc, pos_ctx, cfg.head_dim, cfg.rope_theta)
            kvs.append((kc, vc))
        return kvs, tap_weights

    def _run_block_layers(
        self,
        ctx_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        anchor_pos: int,
        blk_embs: torch.Tensor,  # [B_blk, D]
        extra_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        *,
        ctx_end_pos: Optional[int] = None,
        pos_offsets: Optional[Sequence[int]] = None,
        tree_parent: Optional[Sequence[int]] = None,
        blk_attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Run 5-layer bidirectional dynamic-conv diffusion block, returning `(H_out, blk_kvs)`.

        `ctx_end_pos` separates the causal target-context ceiling (strictly `< anchor_pos`
        for Stage 1, Stage 2, and MFD trees) from `blk_start_pos`, preventing future target
        KV leakage. When `tree_parent` and `blk_attn_mask` are provided (MFD `1 + 3x5` tree),
        both dynamic conv2 and self-attention strictly isolate sibling branches.
        """
        cfg = self.cfg
        B_blk = int(blk_embs.shape[0])
        H = blk_embs
        blk_start_pos = int(anchor_pos)
        eff_ctx_end = max(0, blk_start_pos if ctx_end_pos is None else int(ctx_end_pos))
        win_start = max(0, blk_start_pos - cfg.sliding_window)
        start_pos = min(eff_ctx_end, win_start)
        ek_start = max(0, win_start - eff_ctx_end)
        if pos_offsets is not None:
            pos_blk = blk_start_pos + torch.tensor(pos_offsets, device=H.device, dtype=torch.int64)
        else:
            pos_blk = torch.arange(blk_start_pos, blk_start_pos + B_blk, device=H.device, dtype=torch.int64)
        gqa_rep = cfg.num_attention_heads // cfg.num_key_value_heads
        scale = 1.0 / math.sqrt(float(cfg.head_dim))
        blk_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for l_idx, layer in enumerate(self.layers):
            kc_full, vc_full = ctx_kvs[l_idx]
            kc = kc_full[:, start_pos:eff_ctx_end]
            vc = vc_full[:, start_pos:eff_ctx_end]
            if extra_kvs is not None:
                ek, ev = extra_kvs[l_idx]
                if ek_start > 0:
                    ek = ek[:, ek_start:]
                    ev = ev[:, ek_start:]
                kc = torch.cat([kc, ek], dim=1)
                vc = torch.cat([vc, ev], dim=1)

            xn = g4.rms_norm_df(H, layer.input_layernorm, cfg.rms_norm_eps, cfg.use_gemma_norm)
            da_pre, da_post = layer.attention_conv.pre_post_dyn(xn)
            if tree_parent is not None:
                xc = _df2_tree_dynamic_conv2(
                    xn, da_pre, layer.attention_conv.base_kernel[0], cfg.conv_group_size, tree_parent, None
                )
            else:
                xc = g4.df2_dynamic_conv2(xn, da_pre, layer.attention_conv.base_kernel[0], cfg.conv_group_size, None)

            q = layer.self_attn.q_proj(xc).reshape(1, B_blk, cfg.num_attention_heads, cfg.head_dim)
            kb = layer.self_attn.k_proj(xc).reshape(1, B_blk, cfg.num_key_value_heads, cfg.head_dim)
            vb = layer.self_attn.v_proj(xc).reshape(1, B_blk, cfg.num_key_value_heads, cfg.head_dim)
            q = g4.rope_neox_df(
                g4.rms_norm_df(q, layer.self_attn.q_norm, cfg.rms_norm_eps, cfg.use_gemma_norm),
                pos_blk, cfg.head_dim, cfg.rope_theta,
            )
            kb = g4.rope_neox_df(
                g4.rms_norm_df(kb, layer.self_attn.k_norm, cfg.rms_norm_eps, cfg.use_gemma_norm),
                pos_blk, cfg.head_dim, cfg.rope_theta,
            )
            blk_kvs.append((kb, vb))

            K_cat = torch.cat([kc, kb], dim=1).repeat_interleave(gqa_rep, dim=2)
            V_cat = torch.cat([vc, vb], dim=1).repeat_interleave(gqa_rep, dim=2)
            ao = F.scaled_dot_product_attention(
                q.transpose(1, 2), K_cat.transpose(1, 2), V_cat.transpose(1, 2),
                attn_mask=blk_attn_mask,
                is_causal=False, scale=scale,
            ).transpose(1, 2).reshape(B_blk, cfg.num_attention_heads * cfg.head_dim)
            o = layer.self_attn.o_proj(ao)
            if tree_parent is not None:
                H = _df2_tree_dynamic_conv2(
                    o, da_post, layer.attention_conv.base_kernel[1], cfg.conv_group_size, tree_parent, H
                )
            else:
                H = g4.df2_dynamic_conv2(o, da_post, layer.attention_conv.base_kernel[1], cfg.conv_group_size, H)

            xn = g4.rms_norm_df(H, layer.post_attention_layernorm, cfg.rms_norm_eps, cfg.use_gemma_norm)
            dm_pre, dm_post = layer.mlp_conv.pre_post_dyn(xn)
            if tree_parent is not None:
                xc = _df2_tree_dynamic_conv2(
                    xn, dm_pre, layer.mlp_conv.base_kernel[0], cfg.conv_group_size, tree_parent, None
                )
            else:
                xc = g4.df2_dynamic_conv2(xn, dm_pre, layer.mlp_conv.base_kernel[0], cfg.conv_group_size, None)
            m_out = layer.mlp(xc)
            if tree_parent is not None:
                H = _df2_tree_dynamic_conv2(
                    m_out, dm_post, layer.mlp_conv.base_kernel[1], cfg.conv_group_size, tree_parent, H
                )
            else:
                H = g4.df2_dynamic_conv2(m_out, dm_post, layer.mlp_conv.base_kernel[1], cfg.conv_group_size, H)

        return H, blk_kvs

    def forward_mfd_tree_b16(
        self,
        ctx_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        anchor_pos: int,
        anchor_emb: torch.Tensor,               # [D] or [1, D]
        mask_emb: torch.Tensor,                 # [D] or [1, D] or [M, d, D]
        *,
        n_modes: Optional[int] = None,
        branch_depth: Optional[int] = None,
    ) -> MfdTreeDraftOutput:
        """
        Single-pass `1 + M*d` (`1 + 3x5 = 16`) Multi-Future Drafting forward pass:
          - Adds learned `mode_embed[m]` (`[M, D]`, `Q4_TID_DF_V8_MODE_EMBD=132`) to each
            branch `m`'s `<MASK>` slots.
          - Uses tree-aligned RoPE positions (`anchor_pos + 1..d` per branch), tree-parent
            dynamic conv2 (every branch root taps `anchor`), and branch-isolated attention
            mask (`0.000000e+00` cross-branch or future-target-KV leakage across all layers!).
        """
        cfg = self.cfg
        m_cnt = cfg.mfd_num_modes if n_modes is None else int(n_modes)
        d_len = cfg.mfd_branch_depth if branch_depth is None else int(branch_depth)
        if m_cnt < 1 or m_cnt > cfg.mfd_num_modes:
            raise ValueError(f"n_modes={m_cnt} out of range [1..{cfg.mfd_num_modes}]")
        layout = build_mfd_tree_layout(m_cnt, d_len)
        b_blk = int(layout["block_size"])
        if b_blk > cfg.block_size:
            raise ValueError(f"MFD tree size {b_blk} exceeds cfg.block_size={cfg.block_size}")

        anc = anchor_emb.reshape(1, cfg.hidden_size)
        if mask_emb.ndim == 3 and tuple(mask_emb.shape) == (m_cnt, d_len, cfg.hidden_size):
            branch_in = mask_emb + self.mode_embed[:m_cnt].to(dtype=mask_emb.dtype).unsqueeze(1)
        else:
            base_m = mask_emb.reshape(1, 1, cfg.hidden_size).expand(m_cnt, d_len, cfg.hidden_size)
            branch_in = base_m + self.mode_embed[:m_cnt].to(dtype=base_m.dtype).unsqueeze(1)

        blk_embs = torch.cat([anc, branch_in.reshape(m_cnt * d_len, cfg.hidden_size)], dim=0)
        eff_ctx_end = max(0, int(anchor_pos))
        avail_ctx = int(ctx_kvs[0][0].shape[1]) if ctx_kvs else 0
        actual_ctx_end = min(eff_ctx_end, avail_ctx)
        win_start = max(0, eff_ctx_end - cfg.sliding_window)
        start_pos = min(actual_ctx_end, win_start)
        ctx_len = max(0, actual_ctx_end - start_pos)
        attn_mask = build_mfd_branch_isolated_attn_mask(
            ctx_len, m_cnt, d_len, device=blk_embs.device
        )

        H, _ = self._run_block_layers(
            ctx_kvs,
            anchor_pos,
            blk_embs,
            extra_kvs=None,
            ctx_end_pos=eff_ctx_end,
            pos_offsets=layout["depth_offsets"],
            tree_parent=layout["parent"],
            blk_attn_mask=attn_mask,
        )
        fn_flat = g4.rms_norm_df(H[1:b_blk], self.norm, cfg.rms_norm_eps, cfg.use_gemma_norm)
        cl_flat, cp_flat = self.conf_head(fn_flat)
        return MfdTreeDraftOutput(
            fn_branches=fn_flat.reshape(m_cnt, d_len, cfg.hidden_size),
            fn_flat=fn_flat,
            conf_logits=cl_flat.reshape(m_cnt, d_len),
            conf_probs=cp_flat.reshape(m_cnt, d_len),
            parent=layout["parent"],
            branch_ids=layout["branch_ids"],
            depth_offsets=layout["depth_offsets"],
            attn_mask=attn_mask,
        )

    def forward_wide_b16(
        self,
        ctx_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        anchor_pos: int,
        blk_embs: torch.Tensor,       # [B_blk, D] (default B_blk=16: 1 anchor + 15 masks)
        *,
        ndraft: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single parallel wide `B=16` block-diffusion forward pass.
        Returns `(fn [ndraft, D], conf_logits [ndraft], conf_probs [ndraft])`.
        """
        n_d = int(blk_embs.shape[0] - 1) if ndraft is None else int(ndraft)
        if n_d < 1 or n_d >= int(blk_embs.shape[0]):
            raise ValueError(f"ndraft={n_d} out of bounds for blk_embs shape {tuple(blk_embs.shape)}")
        H, _ = self._run_block_layers(ctx_kvs, anchor_pos, blk_embs, extra_kvs=None)
        fn = g4.rms_norm_df(H[1 : 1 + n_d], self.norm, self.cfg.rms_norm_eps, self.cfg.use_gemma_norm)
        conf_logits, conf_probs = self.conf_head(fn)
        return fn, conf_logits, conf_probs

    def forward_cascaded_k8_plus_8(
        self,
        ctx_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        anchor_pos: int,
        stage1_embs: torch.Tensor,                # [1 + stage1_draft, D] (default [8, D])
        stage2_mask_embs: torch.Tensor,           # [stage2_draft, D] (default [8, D])
        *,
        stage2_anchor_emb: Optional[torch.Tensor] = None,  # [1, D]; if None uses last Stage-1 hidden state
        force_stage2: bool = False,
        ram_hit_rate: float = 1.0,
    ) -> CascadeDraftOutput:
        """
        2-Stage Cascaded `K=8+8` Block-Diffusion Forward:
          - Stage 1: processes `[anchor, mask x 7]` -> `7` draft hidden states (`fn_stage1`)
            plus Stage-1 KV cache and `DSpark` confidence probabilities.
          - Stage 2 (triggered when `force_stage2=True` or `stage1_survival >= dspark_tau_hi`):
            conditions on `ctx_kvs + stage1_kvs` starting at `anchor_pos + stage1_draft`,
            using `stage2_anchor_emb` (or Stage-1's final hidden state for differentiable
            end-to-end training!) followed by `stage2_mask_embs`, yielding `8` additional
            draft hidden states -> total `15` draft slots (`K=16` HMX verify batch!).
        """
        n1 = int(stage1_embs.shape[0] - 1)
        H1, s1_kvs = self._run_block_layers(ctx_kvs, anchor_pos, stage1_embs, extra_kvs=None)
        fn1 = g4.rms_norm_df(H1[1 : 1 + n1], self.norm, self.cfg.rms_norm_eps, self.cfg.use_gemma_norm)
        cl1, cp1 = self.conf_head(fn1)
        s1_surv = float(torch.prod(cp1.detach().clamp(0.0, 1.0)).item()) if n1 > 0 else 0.0

        trigger_s2 = bool(force_stage2 or (s1_surv >= self.cfg.dspark_tau_hi))
        if not trigger_s2:
            sched = schedule_dspark_bigmomo_k(
                cp1.detach().cpu().tolist(),
                max_k=min(n1 + 1, self.cfg.block_size),
                tau_lo=self.cfg.dspark_tau_lo,
                tau_hi=self.cfg.dspark_tau_hi,
                ram_hit_rate=ram_hit_rate,
                enable_cascade=False,
            )
            return CascadeDraftOutput(
                fn_stage1=fn1,
                fn_stage2=None,
                fn_all=fn1,
                conf_logits=cl1,
                conf_probs=cp1,
                stage1_survival=s1_surv,
                stage2_triggered=False,
                recommended_k=int(sched["chosen_k"]),
            )

        # Stage-2 anchor: explicit token embedding (inference) or differentiable Stage-1 tail hidden (training)
        s2_anc = (
            stage2_anchor_emb.reshape(1, self.cfg.hidden_size)
            if stage2_anchor_emb is not None
            else fn1[-1:].to(dtype=stage2_mask_embs.dtype)
        )
        s2_in = torch.cat([s2_anc, stage2_mask_embs], dim=0)  # [1 + n2, D]
        n2 = int(stage2_mask_embs.shape[0])
        # Slice Stage-1 KVs to positions [anchor_pos .. anchor_pos + n1 - 1] so pos_blk2 begins
        # at anchor_pos + n1, while keeping target ctx_kvs strictly clamped to < anchor_pos!
        s1_ctx_kvs = [(k[:, :n1], v[:, :n1]) for (k, v) in s1_kvs]
        H2, _ = self._run_block_layers(
            ctx_kvs, anchor_pos + n1, s2_in, extra_kvs=s1_ctx_kvs, ctx_end_pos=anchor_pos
        )
        fn2 = g4.rms_norm_df(H2[1 : 1 + n2], self.norm, self.cfg.rms_norm_eps, self.cfg.use_gemma_norm)
        cl2, cp2 = self.conf_head(fn2)

        fn_all = torch.cat([fn1, fn2], dim=0)
        cl_all = torch.cat([cl1, cl2], dim=0)
        cp_all = torch.cat([cp1, cp2], dim=0)
        sched = schedule_dspark_bigmomo_k(
            cp_all.detach().cpu().tolist(),
            max_k=min(n1 + n2 + 1, self.cfg.block_size),
            tau_lo=self.cfg.dspark_tau_lo,
            tau_hi=self.cfg.dspark_tau_hi,
            ram_hit_rate=ram_hit_rate,
            enable_cascade=True,
        )
        return CascadeDraftOutput(
            fn_stage1=fn1,
            fn_stage2=fn2,
            fn_all=fn_all,
            conf_logits=cl_all,
            conf_probs=cp_all,
            stage1_survival=s1_surv,
            stage2_triggered=True,
            recommended_k=int(sched["chosen_k"]),
        )

    def select_draft_tokens(
        self,
        fn: torch.Tensor,      # [ndraft, D]
        logits: torch.Tensor,  # [ndraft, V]
        anchor_tok: int,
    ) -> List[int]:
        """Exact sequential rank-256 top-16 CandidateSelector Markov walk."""
        ndraft = int(fn.shape[0])
        topk = min(self.cfg.selector_top_k, int(logits.shape[-1]))
        u_val, u_idx = torch.topk(logits.float(), k=topk, dim=-1, sorted=True)
        hp = self.candidate_selector.hidden_projection(fn).float()
        pred_cb = self.candidate_selector.predecessor_codebook
        succ_cb = self.candidate_selector.successor_codebook

        prev_tok = int(anchor_tok)
        out: List[int] = []
        for i in range(ndraft):
            cands = u_idx[i]
            vp = pred_cb[prev_tok].float() * hp[i]
            bi = succ_cb[cands].float() @ vp
            best_j = int(torch.argmax(u_val[i] + bi).item())
            prev_tok = int(cands[best_j].item())
            out.append(prev_tok)
        return out

    def export_hf_state_dict(self, dtype: torch.dtype = torch.bfloat16) -> Dict[str, torch.Tensor]:
        """Export full V8 state dict with canonical `.q4d` / HuggingFace key names."""
        out: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            # Map fusion.fc.weight -> fc.weight & fusion.hidden_norm -> hidden_norm.weight for core ABI parity
            if k == "fusion.fc.weight":
                hk = "fc.weight"
            elif k == "fusion.hidden_norm":
                hk = "hidden_norm.weight"
            elif k.endswith(("input_layernorm", "post_attention_layernorm", "q_norm", "k_norm", "norm")):
                hk = k + ".weight"
            else:
                hk = k
            out[hk] = v.detach().to(device="cpu", dtype=dtype).contiguous()
        return out


# =============================================================================
# 5. Bilingual EAL + WTV + DSpark Composite Loss
# =============================================================================

def compute_v8_bilingual_loss(
    student_logits: torch.Tensor,        # [ndraft, V] float32
    conf_logits: torch.Tensor,           # [ndraft] float32
    target_greedy_toks: torch.Tensor,    # [ndraft] int64
    target_top_ids: torch.Tensor,        # [ndraft, K_top] int64
    target_top_logits: torch.Tensor,     # [ndraft, K_top] float32
    *,
    is_arabic: bool = False,
    arabic_weight: float = 1.5,
    dpace_gamma: float = 4.0,
    ce_weight: float = 0.30,
    rkl_weight: float = 0.25,
    eal_weight: float = 0.35,
    wtv_weight: float = 0.35,
    margin_weight: float = 0.15,
    conf_weight: float = 0.25,
    skew_alpha: float = 0.10,
    temp: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Harmony V8 Bilingual Arabic+English Co-Distillation Composite Loss for `K <= 16`:
      - D-PACE exponential slot decay over `ndraft` (`1..15`) positions
      - Full-vocab CE + Skewed-Reverse KL + Differentiable `EAL` + `WTV` (`arXiv:2609.24150`)
      - Top-1 Margin (`W4Q8` argmax preservation)
      - `DSpark` (`arXiv:2607.05147`) Confidence Head calibration against on-policy acceptance
      - Bilingual domain scaling (`arabic_weight` applied cleanly to Arabic/Bidi spans)
    """
    ndraft = int(student_logits.shape[0])
    dev = student_logits.device
    idx_slots = torch.arange(ndraft, device=dev, dtype=torch.float32)
    w_raw = torch.exp(-idx_slots / max(float(dpace_gamma), 0.25))
    slot_weights = w_raw / w_raw.sum().clamp(min=1e-8)

    z_s = student_logits.float()
    log_q_full = F.log_softmax(z_s / max(float(temp), 1e-4), dim=-1)
    log_q_top = log_q_full.gather(-1, target_top_ids.long())
    log_p_t = F.log_softmax(target_top_logits.float() / max(float(temp), 1e-4), dim=-1)

    ce_slots = F.cross_entropy(z_s, target_greedy_toks.long(), reduction="none")
    loss_ce = (ce_slots * slot_weights).sum()

    rkl_slots = v6a.compute_skewed_reverse_kl_slot(log_q_top, log_p_t, skew_alpha=skew_alpha, temp=temp)
    loss_rkl = (rkl_slots * slot_weights).sum()

    loss_eal, eal_val = v6a.compute_eal_surrogate_loss(z_s, target_greedy_toks.long(), eal_temp=temp)
    loss_wtv, wtv_al = v6a.compute_wtv_loss(z_s, target_top_ids.long(), target_top_logits.float(), wtv_temp=temp)
    loss_margin, mean_gap = v6a.compute_top1_margin_loss(
        z_s, target_greedy_toks.long(), slot_weights, margin_delta=1.0
    )

    # Exact on-policy greedy match indicator + soft target prob for DSpark calibration
    with torch.no_grad():
        pred_ids = torch.argmax(z_s.detach(), dim=-1)
        hard_match = (pred_ids == target_greedy_toks.long()).float()
        soft_p_tgt = torch.exp(log_q_full.detach().gather(-1, target_greedy_toks.long().unsqueeze(-1)).squeeze(-1))
        accept_targets = 0.5 * hard_match + 0.5 * soft_p_tgt

    loss_conf, conf_metrics = compute_dspark_calibration_loss(conf_logits, accept_targets)

    domain_scale = float(arabic_weight) if is_arabic else 1.0
    total = domain_scale * (
        float(ce_weight) * loss_ce
        + float(rkl_weight) * loss_rkl
        + float(eal_weight) * loss_eal
        + float(wtv_weight) * loss_wtv
        + float(margin_weight) * loss_margin
        + float(conf_weight) * loss_conf
    )

    stats = {
        "total": float(total.detach().item()),
        "ce": float(loss_ce.detach().item()),
        "rkl": float(loss_rkl.detach().item()),
        "eal": float(loss_eal.detach().item()),
        "eal_tokens": float(eal_val),
        "wtv": float(loss_wtv.detach().item()),
        "wtv_stoch_al": float(wtv_al),
        "margin": float(loss_margin.detach().item()),
        "mean_gap": float(mean_gap),
        "conf": float(loss_conf.detach().item()),
        "conf_ece": float(conf_metrics["ece"]),
        "conf_brier": float(conf_metrics["brier"]),
        "domain_scale": domain_scale,
    }
    return total, stats


def compute_v8_mfd_mixture_tree_loss(
    branch_logits: torch.Tensor,         # [M, d, V] float32
    branch_conf_logits: torch.Tensor,    # [M, d] float32
    target_greedy_toks: torch.Tensor,    # [d] int64
    target_top_ids: torch.Tensor,        # [d, K_top] int64
    target_top_logits: torch.Tensor,     # [d, K_top] float32
    *,
    wta_tau: float = 0.25,
    min_resp_floor: float = 0.05,
    diversity_weight: float = 0.05,
    is_arabic: bool = False,
    arabic_weight: float = 1.5,
    dpace_gamma: float = 4.0,
    ce_weight: float = 0.30,
    rkl_weight: float = 0.25,
    eal_weight: float = 0.35,
    wtv_weight: float = 0.35,
    margin_weight: float = 0.15,
    conf_weight: float = 0.25,
    skew_alpha: float = 0.10,
    temp: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Winner-Takes-All Mixture-Tree `EAL + WTV` Loss (`MFD`, arXiv:2611.13017 §3.2):
      - Evaluates exact per-branch bilingual `EAL + WTV + CE + RKL + Margin + Conf`
        loss `L_m` across all `M` branches (e.g. `M=3`, `d=5` -> `1 + 3x5 = 16`).
      - Computes annealed relaxed-WTA responsibility weights:
          `r_m = (1 - eps) * softmax(-L_m.detach() / wta_tau)_m + eps / M`
        so the winning mode specializes sharply on the trajectory while non-winning
        modes retain bounded non-zero gradient (`eps / M`) preventing mode collapse.
      - Adds pairwise depth-0 root probability overlap regularizer
        `diversity_weight * mean_{m < m'} <P_m[0], P_{m'}[0]>` to keep sibling futures
        semantically distinct and chimera-free.
    """
    if branch_logits.ndim != 3:
        raise ValueError(f"Expected branch_logits [M, d, V], got {tuple(branch_logits.shape)}")
    m_cnt, d_len, _vocab = branch_logits.shape
    if tuple(branch_conf_logits.shape) != (m_cnt, d_len):
        raise ValueError(
            f"branch_conf_logits shape {tuple(branch_conf_logits.shape)} != ({m_cnt}, {d_len})"
        )

    mode_losses: List[torch.Tensor] = []
    mode_eals: List[float] = []
    mode_wtvs: List[float] = []
    for m in range(m_cnt):
        lm, sm = compute_v8_bilingual_loss(
            branch_logits[m],
            branch_conf_logits[m],
            target_greedy_toks,
            target_top_ids,
            target_top_logits,
            is_arabic=False,  # apply domain_scale once cleanly at mixture level
            arabic_weight=1.0,
            dpace_gamma=dpace_gamma,
            ce_weight=ce_weight,
            rkl_weight=rkl_weight,
            eal_weight=eal_weight,
            wtv_weight=wtv_weight,
            margin_weight=margin_weight,
            conf_weight=conf_weight,
            skew_alpha=skew_alpha,
            temp=temp,
        )
        mode_losses.append(lm)
        mode_eals.append(float(sm["eal_tokens"]))
        mode_wtvs.append(float(sm["wtv_stoch_al"]))

    losses_stack = torch.stack(mode_losses, dim=0)  # [M]
    tau = max(float(wta_tau), 1e-3)
    eps = max(0.0, min(0.5, float(min_resp_floor)))
    with torch.no_grad():
        soft_r = F.softmax(-losses_stack.detach() / tau, dim=0)
        resp = (1.0 - eps) * soft_r + (eps / float(m_cnt))
        winner_mode = int(torch.argmin(losses_stack.detach()).item())

    wta_loss = (resp * losses_stack).sum()

    # Cross-mode depth-0 root probability overlap regularizer (anti-mode-collapse)
    root_overlap = torch.zeros((), device=branch_logits.device, dtype=torch.float32)
    if m_cnt > 1 and diversity_weight > 0.0:
        p0 = F.softmax(branch_logits[:, 0, :].float() / max(float(temp), 1e-4), dim=-1)  # [M, V]
        pair_sum = torch.zeros((), device=branch_logits.device, dtype=torch.float32)
        n_pairs = 0
        for i in range(m_cnt):
            for j in range(i + 1, m_cnt):
                pair_sum = pair_sum + (p0[i] * p0[j]).sum()
                n_pairs += 1
        root_overlap = pair_sum / float(max(n_pairs, 1))

    domain_scale = float(arabic_weight) if is_arabic else 1.0
    total = domain_scale * (wta_loss + float(diversity_weight) * root_overlap)

    stats: Dict[str, Any] = {
        "total": float(total.detach().item()),
        "wta_loss": float(wta_loss.detach().item()),
        "root_overlap": float(root_overlap.detach().item()),
        "winner_mode": winner_mode,
        "responsibilities": [round(float(x), 4) for x in resp.detach().cpu().tolist()],
        "per_mode_loss": [round(float(x), 4) for x in losses_stack.detach().cpu().tolist()],
        "per_mode_eal": [round(x, 4) for x in mode_eals],
        "best_mode_eal": max(mode_eals),
        "best_mode_wtv_al": max(mode_wtvs),
        "domain_scale": domain_scale,
    }
    return total, stats


# =============================================================================
# 6. W4Q8 STE-QAT Session & Dead-Codebook Revival for V8 Net
# =============================================================================

def v8_w4q8_linear_names(model: Eagle3DFlashV8Net) -> List[str]:
    """Return all V8 2D linear modules eligible for Harmony `W4_G64` (`HVX_TILE32`, `N%32==0 & K%256==0`)."""
    names: List[str] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "hidden_projection" not in name and not name.startswith("conf_head."):
            w = mod.weight
            if w.ndim == 2 and (int(w.shape[0]) % 32 == 0) and (int(w.shape[1]) % 256 == 0):
                names.append(name)
    return names


class V8W4Q8QATSession:
    """
    Non-invasive Harmony `W4Q8` STE-QAT wrapper for `Eagle3DFlashV8Net`.
    Applies bit-exact `W4_G64 + FWHT-64` (`scale_exp_bias=+7`, zero subnormals)
    and per-token symmetric INT8 activation STE in rotated space while keeping
    `model.state_dict()` 100% invariant.
    """

    def __init__(
        self,
        model: Eagle3DFlashV8Net,
        *,
        use_fwht_signs: bool = True,
        quantize_activations: bool = True,
        exp_bias: int = cq.CANONICAL_EXP_BIAS,
    ) -> None:
        self.model = model
        self.use_fwht_signs = bool(use_fwht_signs)
        self.quantize_activations = bool(quantize_activations)
        self.exp_bias = int(exp_bias)
        self._saved_forwards: Dict[str, Any] = {}
        self.patched_modules: List[str] = []

    def enable(self) -> List[str]:
        if self._saved_forwards:
            return list(self.patched_modules)
        mod_map = dict(self.model.named_modules())
        for name in v8_w4q8_linear_names(self.model):
            mod = mod_map[name]
            assert isinstance(mod, nn.Linear)
            orig_fwd = mod.forward
            self._saved_forwards[name] = (mod, orig_fwd)
            use_signs = self.use_fwht_signs
            q_act = self.quantize_activations
            ebias = self.exp_bias

            def _qat_fwd(
                x: torch.Tensor,
                _m: nn.Linear = mod,
                _signs: bool = use_signs,
                _qact: bool = q_act,
                _eb: int = ebias,
            ) -> torch.Tensor:
                x_rot = cq.apply_fwht(x.float(), 64, apply_sign=_signs).to(dtype=x.dtype)
                if _qact:
                    x_rot = v6a.qat_a8_per_token_ste(x_rot)
                w_rot = v6a.qat_w4_g64_fwht_ste(_m.weight, use_fwht_signs=_signs, exp_bias=_eb).to(dtype=x_rot.dtype)
                b = _m.bias.to(dtype=x_rot.dtype) if _m.bias is not None else None
                return F.linear(x_rot, w_rot, b)

            mod.forward = _qat_fwd  # type: ignore[method-assign]
            self.patched_modules.append(name)
        return list(self.patched_modules)

    def disable(self) -> None:
        for _name, (mod, orig_fwd) in self._saved_forwards.items():
            mod.forward = orig_fwd  # type: ignore[method-assign]
        self._saved_forwards.clear()
        self.patched_modules.clear()

    def __enter__(self) -> "V8W4Q8QATSession":
        self.enable()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.disable()


def revive_v8_dead_codebooks(
    model: Eagle3DFlashV8Net,
    *,
    embed_weight: Optional[torch.Tensor] = None,
    arabic_token_ids: Optional[Sequence[int]] = None,
    init_mode: str = "auto",
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Revive dead zero-scale / near-zero codebook groups on `Eagle3DFlashV8Net`."""
    return v6a.revive_dead_codebook_groups(
        model,  # type: ignore[arg-type]
        embed_weight=embed_weight,
        arabic_token_ids=arabic_token_ids,
        init_mode=init_mode,
        seed=seed,
        unfreeze_codebooks=True,
    )


# =============================================================================
# 7. Exact `.q4d` v8 Binary Container & Manifest Export + Readback Verifier
# =============================================================================

_V8_EXTRA_TENSOR_META: Dict[str, Tuple[int, int, bool]] = {
    # key -> (tensor_id, layer_id, quantize_w4_if_eligible)
    "fusion.tap_norms": (Q4_TID_DF_V8_TAP_NORMS, cq.Q4_LAYER_GLOBAL, False),
    "fusion.tap_gate.weight": (Q4_TID_DF_V8_TAP_GATE_W, cq.Q4_LAYER_GLOBAL, False),
    "fusion.tap_gate.bias": (Q4_TID_DF_V8_TAP_GATE_B, cq.Q4_LAYER_GLOBAL, False),
    "fusion.gate_proj.weight": (Q4_TID_DF_V8_FUSION_GATE_PROJ, cq.Q4_LAYER_GLOBAL, True),
    "conf_head.norm.weight": (Q4_TID_DF_V8_CONF_NORM, cq.Q4_LAYER_GLOBAL, False),
    "conf_head.proj_in.weight": (Q4_TID_DF_V8_CONF_IN_W, cq.Q4_LAYER_GLOBAL, False),
    "conf_head.proj_in.bias": (Q4_TID_DF_V8_CONF_IN_B, cq.Q4_LAYER_GLOBAL, False),
    "conf_head.proj_out.weight": (Q4_TID_DF_V8_CONF_OUT_W, cq.Q4_LAYER_GLOBAL, False),
    "conf_head.proj_out.bias": (Q4_TID_DF_V8_CONF_OUT_B, cq.Q4_LAYER_GLOBAL, False),
    "conf_head.cal_log_temp": (Q4_TID_DF_V8_CONF_CAL_TEMP, cq.Q4_LAYER_GLOBAL, False),
    "conf_head.cal_bias": (Q4_TID_DF_V8_CONF_CAL_BIAS, cq.Q4_LAYER_GLOBAL, False),
    "mode_embed": (Q4_TID_DF_V8_MODE_EMBD, cq.Q4_LAYER_GLOBAL, False),
}


def _map_core_dflash2_tid_layer(name: str) -> Tuple[int, int]:
    """Map canonical DFlash2 + V8 extension key names to unique `(tensor_id, layer_id)` pairs."""
    if name in _V8_EXTRA_TENSOR_META:
        tid, lid, _ = _V8_EXTRA_TENSOR_META[name]
        return tid, lid
    return cq._map_df_tid(name)


def export_q4d_v8_bundle(
    model: Eagle3DFlashV8Net,
    out_q4d_path: Path | str,
    *,
    codebook_qtype: str = "q8_g64",
    use_fwht_signs: bool = True,
    revive_report: Optional[Dict[str, Any]] = None,
    model_name: str = "Qwen4-35B-A3B-EAGLE3-DFlash2-V8-B16",
    verify_readback: bool = True,
) -> Dict[str, Any]:
    """
    Export `Eagle3DFlashV8Net` to a CRC32-verified `.q4d` (`Q4DF`) v8 binary
    container + `<out>.v8_manifest.json` + `<out>.sha256`.

    Enforces:
      - `target_layer_ids = [2, 11, 20, 29, 37, 0, 0, 0]` in the 4096-byte `Q4DF` header
      - `block_size = cfg.block_size` (16), `n_draft_tokens = cfg.n_draft_tokens` (15)
      - Non-FTZ zero-subnormal `ScaleAuditStats` (`nan=0, inf=0, overflow=0, subnormal=0`)
      - 128B HVX alignment for all transformer/fusion tensors, 4096B page alignment for codebooks
      - Complete per-tensor CRC32 + header CRC32 + SHA-256 verification
    """
    if codebook_qtype not in ("q8_0", "q8_g64", "w4_g64"):
        raise ValueError(f"Unsupported codebook_qtype={codebook_qtype!r}")
    t0 = time.perf_counter()
    cfg = model.cfg
    out_p = Path(out_q4d_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hf_sd = model.export_hf_state_dict(dtype=torch.float32)

    cb_is_w4 = codebook_qtype == "w4_g64"
    cb_fmt_str = "W4" if cb_is_w4 else "Q8"
    cb_qtype_id = cq.FMT_META[cb_fmt_str]["id"]
    cb_row_bytes = ((cfg.selector_rank // 64) * 34) if cb_is_w4 else ((cfg.selector_rank // 64) * 66)

    audit_acc = cq.ScaleAuditAccumulator()
    packed_entries: List[Dict[str, Any]] = []
    cb_entries: List[Dict[str, Any]] = []

    for name in sorted(hf_sd.keys()):
        t = hf_sd[name].float()
        tid, lid = _map_core_dflash2_tid_layer(name)
        shape = [int(s) for s in t.shape]
        is_cb = "codebook" in name

        if is_cb:
            if cb_is_w4:
                q_np, s_u16, _dq = p_gsq.quantize_codebook_w4_nonftz(t)
            else:
                q_np, s_u16, _dq = p_gsq.quantize_codebook_q8_nonftz(t)
            sa = cq.audit_fp16_scales(s_u16, label=name, fail_closed=True, exp_bias=cq.CANONICAL_EXP_BIAS)
            if sa["subnormal"] != 0:
                raise RuntimeError(f"Non-zero FP16 subnormals ({sa['subnormal']}) in {name}")
            audit_acc.update(sa)
            raw = cq.pack_matrix(cb_fmt_str, q_np, s_u16)
            rec = {
                "name": name, "tid": tid, "lid": lid, "shape": shape,
                "fmt": cb_fmt_str, "qtype_id": cb_qtype_id, "layout": cq.LAYOUT_HVX_TILE32,
                "fwht": 0, "ebias": cq.CANONICAL_EXP_BIAS, "flags": 0, "raw": raw, "is_cb": True,
            }
            cb_entries.append(rec)
            continue

        quant_w4 = (
            t.ndim == 2
            and "hidden_projection" not in name
            and not name.startswith("conf_head.")
            and name not in ("fusion.tap_norms", "fusion.tap_gate.weight", "mode_embed")
            and (shape[0] % 32 == 0)
            and (shape[1] % 256 == 0)
        )
        if quant_w4:
            w_rot = cq.apply_fwht(t, 64, apply_sign=use_fwht_signs)
            _dq_rot, q_u8, s_u16_t = v6a.quantize_dequant_w4_g64_exact_no_grad(w_rot)
            q_np = q_u8.reshape(shape[0], shape[1]).cpu().numpy().copy()
            s_u16 = s_u16_t.cpu().numpy().copy()
            sa = cq.audit_fp16_scales(s_u16, label=name, fail_closed=True, exp_bias=cq.CANONICAL_EXP_BIAS)
            if sa["subnormal"] != 0:
                raise RuntimeError(f"Non-zero FP16 subnormals ({sa['subnormal']}) in {name}")
            audit_acc.update(sa)
            raw = cq.pack_matrix("W4", q_np, s_u16)
            tflags = cq.TFLAG_FWHT_SIGNS if use_fwht_signs else 0
            rec = {
                "name": name, "tid": tid, "lid": lid, "shape": shape,
                "fmt": "W4", "qtype_id": cq.FMT_META["W4"]["id"], "layout": cq.LAYOUT_HVX_TILE32,
                "fwht": 64, "ebias": cq.CANONICAL_EXP_BIAS, "flags": tflags, "raw": raw, "is_cb": False,
            }
        else:
            raw = np.ascontiguousarray(t.cpu().numpy(), dtype="<f4").tobytes()
            rec = {
                "name": name, "tid": tid, "lid": lid, "shape": shape,
                "fmt": "F32", "qtype_id": cq.FMT_F32, "layout": cq.LAYOUT_ROW_MAJOR,
                "fwht": 0, "ebias": 0, "flags": cq.TFLAG_PROMOTED_F32, "raw": raw, "is_cb": False,
            }
        packed_entries.append(rec)

    all_entries = packed_entries + cb_entries

    def _align_up(val: int, align: int) -> int:
        return (val + align - 1) & ~(align - 1)

    hdr_bytes = 4096
    tdir_off = _align_up(hdr_bytes, cq.Q4_ALIGN_PAGE)
    tdir_bytes = len(all_entries) * 128
    tr_data_off = _align_up(tdir_off + tdir_bytes, cq.Q4_ALIGN_PAGE)

    cur = tr_data_off
    for rec in packed_entries:
        cur = _align_up(cur, cq.Q4_ALIGN_HVX)
        rec["offset"] = cur
        rec["nbytes"] = len(rec["raw"])
        rec["crc32"] = cq.crc32_u32(rec["raw"])
        cur += rec["nbytes"]
    tr_data_bytes = cur - tr_data_off

    cb_pred_off = 0
    cb_pred_bytes = 0
    cb_succ_off = 0
    cb_succ_bytes = 0
    for rec in cb_entries:
        cur = _align_up(cur, cq.Q4_ALIGN_PAGE)
        rec["offset"] = cur
        rec["nbytes"] = len(rec["raw"])
        rec["crc32"] = cq.crc32_u32(rec["raw"])
        cur += rec["nbytes"]
        if "predecessor" in rec["name"]:
            cb_pred_off = rec["offset"]
            cb_pred_bytes = rec["nbytes"]
        elif "successor" in rec["name"]:
            cb_succ_off = rec["offset"]
            cb_succ_bytes = rec["nbytes"]

    meta_obj = {
        "schema": V8_Q4D_MANIFEST_SCHEMA,
        "abi_revision": V8_Q4D_ABI_REVISION,
        "tap_layers_0based": list(cfg.target_layer_ids),
        "block_size": cfg.block_size,
        "n_draft_tokens": cfg.n_draft_tokens,
        "cascade_stages": [cfg.cascade_stage1_draft + 1, cfg.cascade_stage2_draft],
        "fusion_type": "eagle3_rmsnorm_gated_5tap",
        "dspark_confidence_head": {
            "enabled": True,
            "hidden_dim": cfg.conf_head_hidden,
            "tau_hi": cfg.dspark_tau_hi,
            "tau_lo": cfg.dspark_tau_lo,
            "cal_temp": round(float(model.conf_head.cal_temp.detach().item()), 6),
            "cal_bias": round(float(model.conf_head.cal_bias.detach().item()), 6),
        },
        "mfd_tree": {
            "enabled": True,
            "num_modes": cfg.mfd_num_modes,
            "branch_depth": cfg.mfd_branch_depth,
            "tree_nodes": 1 + cfg.mfd_num_modes * cfg.mfd_branch_depth,
            "mode_embed_tid": Q4_TID_DF_V8_MODE_EMBD,
            "mode_embed_fp16_bytes": cfg.mfd_num_modes * cfg.hidden_size * 2,
        },
    }
    meta_bytes = json.dumps(meta_obj, sort_keys=True).encode("utf-8")
    meta_off = _align_up(cur, cq.Q4_ALIGN_HVX)
    total_file_bytes = _align_up(meta_off + len(meta_bytes), cq.Q4_ALIGN_HVX)

    # Pack tensor directory descriptors via canonical cq.pack_tensor_desc (exact 128 B each)
    tdesc_chunks: List[bytes] = []
    manifest_tensors: List[Dict[str, Any]] = []
    for rec in all_entries:
        sh = rec["shape"]
        ggml_dims = list(reversed(sh))
        n_rows = sh[0] if len(sh) >= 2 else 1
        n_cols = sh[1] if len(sh) >= 2 else sh[0]
        is_quant = rec["fmt"] in ("W4", "Q8")
        td_bytes = cq.pack_tensor_desc(
            file_offset=rec["offset"],
            byte_size=rec["nbytes"],
            ggml_dims=ggml_dims,
            flags=rec["flags"],
            fwht_seed=cq.FWHT_SEED_CANONICAL if (rec["flags"] & cq.TFLAG_FWHT_SIGNS) else 0,
            crc32=rec["crc32"],
            region_hint=cq.MHINT_DF_CODEBOOK if rec["is_cb"] else cq.MHINT_DFLASH2,
            tensor_id=rec["tid"],
            layer_id=rec["lid"],
            qtype=rec["qtype_id"],
            fwht_block_size=rec["fwht"],
            layout_mode=rec["layout"],
            group_size=cq.GROUP_SIZE if is_quant else 1,
            scale_exp_bias=rec["ebias"],
            swizzle_id=cq.SWZ_HVX_TILE32 if is_quant else cq.SWZ_NONE,
            plane_size=[rec["nbytes"]],
        )
        assert len(td_bytes) == 128
        tdesc_chunks.append(td_bytes)
        manifest_tensors.append({
            "name": rec["name"],
            "tensor_id": rec["tid"],
            "layer_id": rec["lid"],
            "shape": sh,
            "n_rows": n_rows,
            "n_cols": n_cols,
            "fmt": rec["fmt"],
            "qtype_id": rec["qtype_id"],
            "layout_mode": rec["layout"],
            "fwht_block": rec["fwht"],
            "scale_exp_bias": rec["ebias"],
            "offset": rec["offset"],
            "nbytes": rec["nbytes"],
            "crc32": rec["crc32"],
        })

    hflags = (
        cq.DF_FLAG_CODEBOOK_ODIRECT
        | Q4_DF_FLAG_EAGLE3_GATED_FUSION
        | Q4_DF_FLAG_DSPARK_CONF_HEAD
        | Q4_DF_FLAG_CASCADE_B16
        | Q4_DF_FLAG_MFD_TREE_B16
    )
    tids8 = list(cfg.target_layer_ids) + [0, 0, 0]
    mname_b = model_name.encode("utf-8")[:127].ljust(128, b"\x00")
    qprof_b = f"V8-EAGLE3-W4Q8-CB_{cb_fmt_str}".encode("utf-8")[:63].ljust(64, b"\x00")
    src_sha = hashlib.sha256(meta_bytes).digest()

    def _pack_hdr(hcrc: int) -> bytes:
        return struct.pack(
            cq._DF_HDR_FMT,
            cq.Q4_MAGIC_DFLASH2, cq.Q4_FORMAT_VERSION, 4096, hflags,
            total_file_bytes, hcrc, cq.LAYOUT_HVX_TILE32,
            cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size,
            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.head_dim,
            cfg.sliding_window, cfg.sliding_window + cfg.block_size, cfg.block_size, cfg.n_draft_tokens,
            cfg.vocab_size, cfg.vocab_size, cfg.mask_token_id,
            cfg.conv_kernel_size, cfg.conv_group_size, cfg.selector_rank, cfg.selector_top_k,
            cfg.num_taps, cq.DF_TAP_BLOCK_INPUT,
            tids8[0], tids8[1], tids8[2], tids8[3], tids8[4], tids8[5], tids8[6], tids8[7],
            0, 0, 0, 0,
            float(cfg.rope_theta), float(cfg.rms_norm_eps),
            1.0 / math.sqrt(float(cfg.head_dim)), 1.0, 0, 0, 0,
            tdir_off, len(all_entries),
            tr_data_off, tr_data_bytes,
            cb_pred_off, cb_pred_bytes,
            cb_succ_off, cb_succ_bytes,
            cb_qtype_id, cb_row_bytes,
            meta_off, len(meta_bytes),
            mname_b, qprof_b, src_sha,
            *audit_acc.pack_tuple(),
            b"\x00" * 3560,
        )

    hdr = _pack_hdr(cq.crc32_u32(_pack_hdr(0)))
    assert len(hdr) == 4096

    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    with tmp_p.open("wb") as f:
        f.write(hdr)
        f.seek(tdir_off)
        for chunk in tdesc_chunks:
            f.write(chunk)
        for rec in all_entries:
            f.seek(rec["offset"])
            f.write(rec["raw"])
        f.seek(meta_off)
        f.write(meta_bytes)
        if f.tell() < total_file_bytes:
            f.write(b"\x00" * (total_file_bytes - f.tell()))
    os.replace(tmp_p, out_p)

    out_sha = cq.sha256_file(str(out_p)).hex()
    manifest: Dict[str, Any] = {
        "schema": V8_Q4D_MANIFEST_SCHEMA,
        "format_magic": "Q4DF",
        "format_version": int(cq.Q4_FORMAT_VERSION),
        "q4d_v8_abi_revision": V8_Q4D_ABI_REVISION,
        "header_flags": int(hflags),
        "model_name": model_name,
        "tap_layers_0based": list(cfg.target_layer_ids),
        "block_size": cfg.block_size,
        "n_draft_tokens": cfg.n_draft_tokens,
        "cascade_stages": [cfg.cascade_stage1_draft + 1, cfg.cascade_stage2_draft],
        "fusion_type": "eagle3_rmsnorm_gated_5tap",
        "dspark_confidence_head": meta_obj["dspark_confidence_head"],
        "mfd_tree": meta_obj["mfd_tree"],
        "quantization": {
            "backbone_qtype": "HVX_W4_G64",
            "codebook_qtype": codebook_qtype,
            "codebook_qtype_id": cb_qtype_id,
            "fwht_signs": bool(use_fwht_signs),
            "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
            "scale_audit": audit_acc.to_dict(),
        },
        "dead_codebook_revival": revive_report,
        "tensor_count": len(manifest_tensors),
        "tensors": manifest_tensors,
        "total_bytes": total_file_bytes,
        "total_mib": round(total_file_bytes / (1024.0 * 1024.0), 4),
        "sha256": out_sha,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    manifest_p = Path(str(out_p) + ".v8_manifest.json")
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    Path(str(out_p) + ".sha256").write_text(f"{out_sha}  {out_p.name}\n", encoding="utf-8")

    if verify_readback:
        manifest["readback_verification"] = verify_q4d_v8_bundle(out_p, manifest_p)
        manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return manifest


def verify_q4d_v8_bundle(q4d_path: Path | str, manifest_path: Path | str) -> Dict[str, Any]:
    """Fail-closed binary readback & integrity verifier for a `.q4d` v8 bundle."""
    p = Path(q4d_path)
    mp = Path(manifest_path)
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("schema") != V8_Q4D_MANIFEST_SCHEMA:
        raise ValueError(f"Unexpected manifest schema: {manifest.get('schema')!r}")

    file_size = p.stat().st_size
    if file_size != int(manifest["total_bytes"]):
        raise ValueError(f"File size mismatch: disk={file_size} manifest={manifest['total_bytes']}")
    disk_sha = cq.sha256_file(str(p)).hex()
    if disk_sha != manifest["sha256"]:
        raise ValueError(f"SHA-256 mismatch: disk={disk_sha} manifest={manifest['sha256']}")

    with p.open("rb") as f:
        hdr = f.read(4096)
        if len(hdr) != 4096:
            raise ValueError("Truncated Q4DF v8 header")
        fields = struct.unpack(cq._DF_HDR_FMT, hdr)
        magic, ver, hbytes, hflags, total_fb, stored_crc, _def_lmode = fields[:7]
        if magic != cq.Q4_MAGIC_DFLASH2:
            raise ValueError(f"Bad Q4DF magic: 0x{magic:08x}")
        if ver != cq.Q4_FORMAT_VERSION or hbytes != 4096 or total_fb != file_size:
            raise ValueError(f"Header geometry invalid: ver=0x{ver:x} hbytes={hbytes} total={total_fb}")
        calc_crc = cq.crc32_u32(hdr[:24] + b"\x00\x00\x00\x00" + hdr[28:])
        if calc_crc != stored_crc:
            raise ValueError(f"Header CRC32 mismatch: calc=0x{calc_crc:08x} stored=0x{stored_crc:08x}")
        need_flags = (
            Q4_DF_FLAG_EAGLE3_GATED_FUSION
            | Q4_DF_FLAG_DSPARK_CONF_HEAD
            | Q4_DF_FLAG_CASCADE_B16
            | Q4_DF_FLAG_MFD_TREE_B16
        )
        if (hflags & need_flags) != need_flags:
            raise ValueError(f"Missing V8 header flags: got 0x{hflags:x}, need 0x{need_flags:x}")

        block_size = int(fields[16])
        n_draft = int(fields[17])
        n_taps = int(fields[25])
        tids = list(fields[27:32])
        if tids != list(manifest["tap_layers_0based"]):
            raise ValueError(f"Header target_layer_ids {tids} != manifest {manifest['tap_layers_0based']}")
        if block_size != int(manifest["block_size"]) or n_draft != int(manifest["n_draft_tokens"]):
            raise ValueError(f"Header block_size={block_size}/n_draft={n_draft} mismatch")
        if n_taps != 5:
            raise ValueError(f"Expected 5 taps, got {n_taps}")

        sa_nan, sa_inf, sa_ovf, sa_sub = fields[-9], fields[-8], fields[-7], fields[-6]
        if any(x != 0 for x in (sa_nan, sa_inf, sa_ovf, sa_sub)):
            raise ValueError(f"Non-zero ScaleAudit errors: nan={sa_nan} inf={sa_inf} ovf={sa_ovf} sub={sa_sub}")

        tdir_off = int(fields[46])
        tdir_cnt = int(fields[47])
        if tdir_cnt != len(manifest["tensors"]):
            raise ValueError(f"Tensor count mismatch: hdr={tdir_cnt} manifest={len(manifest['tensors'])}")
        f.seek(tdir_off)
        traw = f.read(tdir_cnt * 128)
        for idx, rec in enumerate(manifest["tensors"]):
            td = struct.unpack_from(p_gsq._TDESC_FMT, traw, idx * 128)
            fo, bs, crc_stored = int(td[0]), int(td[1]), int(td[20])
            if fo != int(rec["offset"]) or bs != int(rec["nbytes"]) or crc_stored != int(rec["crc32"]):
                raise ValueError(f"Descriptor mismatch on {rec['name']}")
            align_req = cq.Q4_ALIGN_PAGE if "codebook" in rec["name"] else cq.Q4_ALIGN_HVX
            if (fo % align_req) != 0 or fo + bs > file_size:
                raise ValueError(f"Alignment/bounds failure on {rec['name']}")
            f.seek(fo)
            payload = f.read(bs)
            if cq.crc32_u32(payload) != crc_stored:
                raise ValueError(f"Payload CRC32 mismatch on {rec['name']}")

    return {
        "status": "PASS",
        "header_crc_ok": True,
        "sha256_ok": True,
        "tap_layers_verified": tids,
        "block_size": block_size,
        "n_draft_tokens": n_draft,
        "tensors_verified": tdir_cnt,
        "scale_audit_clean": True,
    }


# =============================================================================
# 8. CLI Entrypoint (`--self-test`)
# =============================================================================

def run_cli_self_test() -> int:
    """Fast synthetic end-to-end smoke check (shapes, gradients, QAT, revival, .q4d v8 export)."""
    torch.manual_seed(20261225)
    cfg = Eagle3DFlashV8Config(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        mask_token_id=255,
        block_size=16,
        cascade_stage1_draft=7,
        cascade_stage2_draft=8,
        sliding_window=64,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        conf_head_hidden=64,
    )
    net = Eagle3DFlashV8Net(cfg)
    with torch.no_grad():
        net.candidate_selector.predecessor_codebook.normal_(0.0, 0.04)
        net.candidate_selector.successor_codebook.normal_(0.0, 0.04)
        net.candidate_selector.successor_codebook[:16].zero_()  # inject dead Arabic rows

    rev = revive_v8_dead_codebooks(net, arabic_token_ids=list(range(16)), init_mode="isotropic")
    assert rev["codebooks"]["successor_codebook"]["after"]["dead_groups"] == 0

    ctx_taps = torch.randn(20, 5, cfg.hidden_size)
    lm_head_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.05
    blk_embs = torch.randn(16, cfg.hidden_size)
    target_toks = torch.randint(0, cfg.vocab_size, (15,))
    target_top_ids = torch.randint(0, cfg.vocab_size, (15, 8))
    target_top_logits = torch.randn(15, 8)

    with V8W4Q8QATSession(net) as qat:
        assert len(qat.patched_modules) > 0
        kvs, _tw = net.precompute_ctx_kv(ctx_taps)
        fn, cl, _cp = net.forward_wide_b16(kvs, 16, blk_embs)
        logits = F.linear(fn, lm_head_w)
        loss, stats = compute_v8_bilingual_loss(
            logits, cl, target_toks, target_top_ids, target_top_logits, is_arabic=True
        )
        loss.backward()
        assert math.isfinite(stats["total"])

        # M=3 Multi-Future Drafting (1 + 3x5 = 16) forward, 0.0 cross-branch & future-KV leak, WTA EAL+WTV
        kvs_mfd, _ = net.precompute_ctx_kv(ctx_taps)
        mfd_out = net.forward_mfd_tree_b16(kvs_mfd, 16, blk_embs[0], blk_embs[1])
        assert tuple(mfd_out.fn_branches.shape) == (3, 5, cfg.hidden_size)
        mfd_logits = F.linear(mfd_out.fn_branches, lm_head_w)
        mfd_loss, mfd_stats = compute_v8_mfd_mixture_tree_loss(
            mfd_logits, mfd_out.conf_logits, target_toks[:5], target_top_ids[:5], target_top_logits[:5],
            is_arabic=True,
        )
        mfd_loss.backward()
        assert math.isfinite(mfd_stats["total"]) and net.mode_embed.grad is not None

    with torch.no_grad():
        # Verify 0.000000e+00 cross-branch leakage across sibling modes AND 0.0 future target KV leakage
        ctx_p = ctx_taps.clone()
        ctx_p[16:] += 50.0 * torch.randn_like(ctx_p[16:])
        kvs_ref, _ = net.precompute_ctx_kv(ctx_taps)
        kvs_p, _ = net.precompute_ctx_kv(ctx_p)
        m_ref = net.forward_mfd_tree_b16(kvs_ref, 16, blk_embs[0], blk_embs[1])
        m_fut = net.forward_mfd_tree_b16(kvs_p, 16, blk_embs[0], blk_embs[1])
        assert float((m_ref.fn_branches - m_fut.fn_branches).abs().max().item()) == 0.0

        saved_m1 = net.mode_embed[1].clone()
        net.mode_embed[1].add_(25.0)
        m_sib = net.forward_mfd_tree_b16(kvs_ref, 16, blk_embs[0], blk_embs[1])
        net.mode_embed[1].copy_(saved_m1)
        assert float((m_ref.fn_branches[0] - m_sib.fn_branches[0]).abs().max().item()) == 0.0
        assert float((m_ref.fn_branches[2] - m_sib.fn_branches[2]).abs().max().item()) == 0.0
        assert float((m_ref.fn_branches[1] - m_sib.fn_branches[1]).abs().max().item()) > 0.0

    with tempfile.TemporaryDirectory(prefix="eagle3_v8_selftest_") as td:
        q4d_p = Path(td) / "eagle3_dflash_v8.q4d"
        man = export_q4d_v8_bundle(net, q4d_p, revive_report=rev, verify_readback=True)
        assert man["readback_verification"]["status"] == "PASS"
        by_name = {t["name"]: t for t in man["tensors"]}
        assert by_name["mode_embed"]["tensor_id"] == Q4_TID_DF_V8_MODE_EMBD == 132
        print(
            f"[PASS] eagle3_dflash_v8 --self-test: taps={man['tap_layers_0based']}, "
            f"B={man['block_size']}, MFD=1+3x5 (TID={Q4_TID_DF_V8_MODE_EMBD}), "
            f"tensors={man['tensor_count']}, loss={stats['total']:.4f}, "
            f"mfd_loss={mfd_stats['total']:.4f}, ece={stats['conf_ece']:.4f}"
        )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Harmony V8 EAGLE-3 x DFlash2 5-Tap B=16 Co-Distillation & .q4d v8 Exporter"
    )
    ap.add_argument("--self-test", action="store_true", help="Run synthetic shape/grad/QAT/revival/.q4d v8 smoke test")
    ap.add_argument("--revive-dead-codebooks", action="store_true", help="Revive zero-scale codebook groups before export")
    ap.add_argument("--w4q8-qat", action="store_true", help="Enable W4Q8 STE-QAT during smoke test")
    args = ap.parse_args(argv)
    if args.self_test:
        return run_cli_self_test()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
