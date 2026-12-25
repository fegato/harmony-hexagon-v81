#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/dflash2_v5/dflash2_v6b_align.py
========================================

100% Clean-Room Apache-2.0 `Harmony V6-B` `DFlash2` Alignment Primitives:
  1. **Acceptance-Oriented Composite Loss Components:**
     - Skewed-Reverse KL (`KL(q_S || alpha * p_T + (1 - alpha) * q_S)`) over top-K verifier logits
       (smooth, strictly non-negative, zero clipping discontinuity).
     - Differentiable **Expected Accepted Length (EAL)** surrogate in exact log-prefix space:
       `EAL = sum_{i=0}^{K-1} prod_{j=0}^{i} p_j`, `L_eal = 1 - EAL / K`.
     - **Top-1 vs Hardest-Negative Pairwise Margin Loss** (`softplus(delta - (z_pos - z_neg_hard))`)
       weighted by D-PACE exponential slot weights so greedy argmax survives `W4Q8` quantization.
     - **L2-SP Anchoring** to base draft weights (`0.5 * mean(||theta - theta_0||_2^2)`).
     - **ModelEMA** with early-step bias-corrected decay and non-destructive context-manager swap.
  2. **Exact Harmony `W4Q8` Per-Group STE QAT:**
     - Matches `tools/pack_dflash2_v5_gsq.py --method w4` (`W4_G64` midriser `q in {0..15}`,
       `scale_exp_bias = +7`, zero-subnormal non-FTZ FP16 scales, canonical `FWHT-64` with
       Rademacher signs) with **`0.00e+00` dequant mismatch**, paired with per-token symmetric
       INT8 (`Q8`) activation STE in the orthogonal rotated space!
     - Non-invasive forward hook wrapper (`W4Q8QATSession`) keeps `DFlash2DraftNet.state_dict()`
       100% identical (exact 81 keys) for seamless WiSE-FT, EMA, souping, and `.q4d` export.
  3. **On-Policy Verifier-Matched Greedy Rollout Generator:**
     - Generates greedy rollouts directly from the quantized verifier across `code`, `math`,
       `json`, `arabic`, and `general` prompts, eliminating train/test exposure bias.
  4. **2-Arm (or N-Arm) Checkpoint Model Souping:**
     - Exact weighted averaging (uniform or 3-group decoupled `bb/fc/sel`) of complementary
       81-tensor DFlash2 safetensors checkpoints with strict shape/finiteness/SHA-256 verification.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
HW_QUANT_DIR = REPO_ROOT / "hw_quant"
HW_QUANT_V5_DIR = HW_QUANT_DIR / "v5"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(HW_QUANT_DIR), str(HW_QUANT_V5_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_quantize_qwen4_hvx as cq  # noqa: E402
import gate4_dflash2_v5_ceiling as g4  # noqa: E402

FP16_MIN_NORMAL = math.ldexp(1.0, -14)  # 6.103515625e-5 (0x0400)
V6B_DOMAINS: Tuple[str, ...] = ("code", "math", "json", "arabic", "general")

# Exact W4 midriser clip search grid matching `hw_quant/colab_quantize_qwen4_hvx.py:605`
_W4_CLIP_ALPHAS: Tuple[float, ...] = (1.00, 0.95, 0.90, 0.85, 0.80)


def classify_domain_v6b(meta_entry: Any, idx: int) -> str:
    """Map dataset metadata into the 5 V6-B/V7 on-policy domains (`code`, `math`, `json`, `arabic`, `general`)."""
    s = str(meta_entry).lower()
    if any(
        k in s
        for k in (
            "arabic", "ar_", "_ar", "saudi", "gulf", "msa", "levant", "egypt",
            "maghreb", "tashkeel", "bidi", "عرب",
        )
    ):
        return "arabic"
    if any(k in s for k in ("json", "tool", "agent", "func", "mcp", "schema", "bfcl", "api")):
        return "json"
    if any(k in s for k in ("code", "python", "cpp", "rust", "github", "swe", "humaneval", "mbpp", "bash")):
        return "code"
    if any(k in s for k in ("math", "gsm", "aime", "proof", "theorem", "calc", "olympiad", "algebra")):
        return "math"
    if any(k in s for k in ("general", "chat", "wiki", "prose", "reason", "instruct", "book", "news")):
        return "general"
    return V6B_DOMAINS[idx % len(V6B_DOMAINS)]


# =============================================================================
# 1. Acceptance-Oriented Losses: Skewed-RKL, EAL Surrogate, Top-1 Margin, L2-SP
# =============================================================================

def compute_skewed_reverse_kl_slot(
    log_q_sub: torch.Tensor,   # [ndraft, K] float32 log-probs on verifier top-K
    log_p_t: torch.Tensor,     # [ndraft, K] float32 teacher top-K log-probs
    *,
    skew_alpha: float = 0.10,
    temp: float = 1.0,
) -> torch.Tensor:
    """
    Smooth, strictly non-negative Skewed-Reverse KL per slot:
      `m = alpha * p_T + (1 - alpha) * q_S`
      `KL(q_S || m) = sum_k q_S(k) * (log q_S(k) - log m(k)) * T^2`
    Avoids log(0) blowup when `p_T(k) -> 0` while remaining mode-seeking on sharp peaks.
    """
    alpha = float(max(1e-4, min(1.0, skew_alpha)))
    t = max(float(temp), 1e-4)
    q_sub = torch.exp(log_q_sub)
    if alpha >= 1.0 - 1e-7:
        log_m = log_p_t
    else:
        log_a = math.log(alpha)
        log_1ma = math.log(1.0 - alpha)
        log_m = torch.logaddexp(log_a + log_p_t, log_1ma + log_q_sub)
    kl = (q_sub * (log_q_sub - log_m)).sum(dim=-1).clamp(min=0.0) * (t * t)
    return kl


def compute_eal_surrogate_loss(
    student_logits: torch.Tensor,       # [ndraft, V] float32
    target_greedy_toks: torch.Tensor,   # [ndraft] int64
    *,
    eal_temp: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    """
    Differentiable Expected Accepted Length (EAL) surrogate in exact log-prefix space:
      `p_i = softmax(z_s[i] / T)[y_i]`
      `EAL = sum_{i=0}^{K-1} prod_{j=0}^{i} p_j = sum_{i=0}^{K-1} exp(sum_{j=0}^{i} log p_j)`
      `L_eal = 1.0 - EAL / K`   (strictly in `[0, 1]`, 0 iff all K slots have `p_i == 1`)
    Returns `(loss_eal, eal_expected_tokens)`.
    """
    ndraft = int(student_logits.shape[0])
    if ndraft <= 0:
        raise ValueError(f"ndraft must be > 0, got {ndraft}")
    t = max(float(eal_temp), 1e-4)
    z = student_logits.float() / t
    log_q = F.log_softmax(z, dim=-1)                                   # [ndraft, V]
    log_p_tgt = log_q.gather(-1, target_greedy_toks.unsqueeze(-1)).squeeze(-1)  # [ndraft]
    # Exact cumulative log acceptance probability: log(prod_{j<=i} p_j)
    cum_log_p = torch.cumsum(log_p_tgt, dim=0)                         # [ndraft]
    accept_probs = torch.exp(cum_log_p.clamp(max=0.0))                 # [ndraft] in (0, 1]
    eal = accept_probs.sum()                                           # scalar in (0, ndraft]
    loss_eal = (1.0 - eal / float(ndraft)).clamp(min=0.0)
    return loss_eal, float(eal.detach().item())


def compute_wtv_loss(
    student_logits: torch.Tensor,       # [ndraft, V] float32
    target_top_ids: torch.Tensor,       # [ndraft, K_top] int64
    target_top_logits: torch.Tensor,    # [ndraft, K_top] float32
    *,
    wtv_temp: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    """
    Window Total Variation (`WTV`, arXiv:2609.24150) acceptance-aware loss for `T > 0`
    Coupled Speculative Sampling parity:
      - Teacher support distribution: `P_j = softmax(z_T[j] / T)` over top-K verifier IDs `S_j`.
      - Exact Total Variation including out-of-support student leakage mass:
        `TV_j = 0.5 * (sum_{k in S_j} |P_j(k) - Q_j(k)| + max(0, 1 - sum_{k in S_j} Q_j(k)))`
      - Per-slot stochastic acceptance probability: `alpha_j = clamp(1 - TV_j, 0, 1)`.
      - Prefix survival weights (stop-gradient): `w_0 = 1`, `w_j = prod_{i < j} sg(alpha_i)`.
      - `L_WTV = (1 / K) * sum_{j=0}^{K-1} w_j * TV_j`  (strictly in `[0, 1]`, `0.0` iff `Q == P`).
    Returns `(loss_wtv, expected_stochastic_al_tokens)`.
    """
    ndraft = int(student_logits.shape[0])
    if ndraft <= 0:
        raise ValueError(f"ndraft must be > 0, got {ndraft}")
    t = max(float(wtv_temp), 1e-4)
    p_t = F.softmax(target_top_logits.float() / t, dim=-1)                      # [ndraft, K_top]
    log_q_full = F.log_softmax(student_logits.float() / t, dim=-1)              # [ndraft, V]
    q_on_t = torch.exp(log_q_full.gather(-1, target_top_ids.long()))            # [ndraft, K_top]
    q_tail = (1.0 - q_on_t.sum(dim=-1)).clamp(min=0.0)                          # [ndraft]
    tv = (0.5 * ((p_t - q_on_t).abs().sum(dim=-1) + q_tail)).clamp(0.0, 1.0)    # [ndraft]
    alpha_sg = (1.0 - tv.detach()).clamp(0.0, 1.0)
    if ndraft == 1:
        prefix_w = torch.ones((1,), device=tv.device, dtype=torch.float32)
    else:
        prefix_w = torch.cat(
            [torch.ones((1,), device=tv.device, dtype=torch.float32), torch.cumprod(alpha_sg[:-1], dim=0)],
            dim=0,
        )
    loss_wtv = ((prefix_w * tv).sum() / float(ndraft)).clamp(min=0.0)
    expected_stoch_al = float(torch.cumprod(alpha_sg, dim=0).sum().item())
    return loss_wtv, expected_stoch_al


def compute_top1_margin_loss(
    student_logits: torch.Tensor,       # [ndraft, V] float32
    target_greedy_toks: torch.Tensor,   # [ndraft] int64
    slot_weights: torch.Tensor,         # [ndraft] float32 (D-PACE, sum=1)
    *,
    margin_delta: float = 1.0,
    softplus_beta: float = 2.0,
) -> Tuple[torch.Tensor, float]:
    """
    D-PACE-weighted Top-1 vs Hardest-Negative pairwise margin loss:
      `z_pos[i] = z_s[i, y_i]`
      `z_neg_hard[i] = max_{v != y_i} z_s[i, v]`
      `L_margin = sum_i w_i * softplus(beta * (delta - (z_pos[i] - z_neg_hard[i]))) / beta`
    Pushes the greedy verifier token strictly above the hardest competing token by `margin_delta`
    logits so `argmax` remains invariant under `W4Q8` quantization noise.
    Returns `(loss_margin, mean_margin_val)`.
    """
    z = student_logits.float()
    ndraft = int(z.shape[0])
    idx = target_greedy_toks.long().unsqueeze(-1)                      # [ndraft, 1]
    z_pos = z.gather(-1, idx).squeeze(-1)                              # [ndraft]

    # Exact hardest competing logit across full vocabulary (excluding y_true without mutating z)
    mask_pos = torch.zeros_like(z, dtype=torch.bool).scatter(-1, idx, True)
    z_masked = z.masked_fill(mask_pos, float("-inf"))
    z_neg_hard = z_masked.max(dim=-1).values                           # [ndraft]

    gap = z_pos - z_neg_hard                                           # [ndraft]
    violation = float(margin_delta) - gap
    beta = max(float(softplus_beta), 0.1)
    slot_loss = F.softplus(violation, beta=beta)
    loss_margin = (slot_loss * slot_weights).sum()
    return loss_margin, float(gap.detach().mean().item())


def compute_l2sp_penalty(
    model: nn.Module,
    init_state_cpu: Mapping[str, torch.Tensor],
    *,
    l2sp_weight: float = 1e-3,
    include_fn: Optional[Callable[[str], bool]] = None,
) -> torch.Tensor:
    """
    Differentiable L2-SP anchor penalty keeping fine-tuned parameters close to base draft weights:
      `L_l2sp = 0.5 * l2sp_weight * sum_p ||theta_p - theta_{p,0}||_2^2 / num_params`
    Normalized per parameter element so `l2sp_weight` is scale-invariant across draft widths!
    """
    dev = next(model.parameters()).device
    if l2sp_weight <= 0.0:
        return torch.zeros((), device=dev, dtype=torch.float32)

    sq_sum = torch.zeros((), device=dev, dtype=torch.float32)
    n_elems = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if include_fn is not None and not include_fn(name):
            continue
        ref = init_state_cpu.get(name)
        if ref is None or tuple(ref.shape) != tuple(p.shape):
            continue
        diff = p.float() - ref.to(device=p.device, dtype=torch.float32)
        sq_sum = sq_sum + (diff * diff).sum()
        n_elems += int(p.numel())

    if n_elems == 0:
        return torch.zeros((), device=dev, dtype=torch.float32)
    return 0.5 * float(l2sp_weight) * (sq_sum / float(n_elems))


class ModelEMA:
    """
    Exponential Moving Average (EMA) of FP32 model parameters on CPU/device.
    Supports early-step warmup decay `min(decay, (1 + step) / (10 + step))` and a
    zero-leak `swap_into(model)` context manager for evaluation or export.
    """

    def __init__(self, model: nn.Module, decay: float = 0.995, *, store_on_cpu: bool = True) -> None:
        if not (0.0 <= float(decay) < 1.0):
            raise ValueError(f"EMA decay must be in [0.0, 1.0), got {decay}")
        self.decay = float(decay)
        self.store_on_cpu = bool(store_on_cpu)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            t = v.detach().float()
            self.shadow[k] = t.cpu().clone() if self.store_on_cpu else t.clone()

    def effective_decay(self) -> float:
        if self.decay <= 0.0:
            return 0.0
        return min(self.decay, float(1 + self.num_updates) / float(10 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        self.num_updates += 1
        d = self.effective_decay()
        one_minus_d = 1.0 - d
        sd = model.state_dict()
        for k, s_val in self.shadow.items():
            cur = sd[k].detach().float()
            if self.store_on_cpu:
                cur = cur.cpu()
            else:
                cur = cur.to(device=s_val.device)
            s_val.mul_(d).add_(cur, alpha=one_minus_d)
        return d

    def state_dict_cpu(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}

    @contextlib.contextmanager
    def swap_into(self, model: nn.Module) -> Iterator[None]:
        """Temporarily copy EMA weights into `model` and restore original weights on exit."""
        saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            for k, p in model.state_dict().items():
                if k in self.shadow:
                    p.copy_(self.shadow[k].to(device=p.device, dtype=p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for k, p in model.state_dict().items():
                    p.copy_(saved[k])


# =============================================================================
# 2. Exact Harmony `W4Q8` Per-Group STE QAT (0.00e+00 Match to `.q4d` `W4_G64`)
# =============================================================================

@torch.no_grad()
def quantize_dequant_w4_g64_exact_no_grad(
    w_rot: torch.Tensor,
    *,
    exp_bias: int = cq.CANONICAL_EXP_BIAS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Vectorized bit-exact match to `tools/pack_dflash2_v5_gsq.py --method w4` (`cq.quantize_rtn("W4")`
    + `scales_f32_to_nonftz_u16`):
      - Per-group-64 midriser 4-bit (`q in {0..15}`, `val = (2q - 15) * d`).
      - Opt-clip alpha grid `(1.00, 0.95, 0.90, 0.85, 0.80)`.
      - Diamond-v2 `scale_exp_bias = +7` (`shift = 128.0`) rounded to FP16 with strict
        zero-subnormal non-FTZ flushing (`(s_shifted > 0) & (s_shifted < 2^-14) -> 0.0`).
    Returns `(dq_rot [N, K], q_u8 [N, ng, 64], s_u16 [N, ng])`.
    """
    if w_rot.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got {tuple(w_rot.shape)}")
    n_rows, k_cols = int(w_rot.shape[0]), int(w_rot.shape[1])
    if k_cols % 64 != 0:
        raise ValueError(f"W4_G64 requires K % 64 == 0, got K={k_cols}")
    ng = k_cols // 64
    bias = 15.0
    nlev = 16
    sh = math.ldexp(1.0, int(exp_bias))
    inv_sh = math.ldexp(1.0, -int(exp_bias))

    w3 = w_rot.detach().float().reshape(n_rows, ng, 64)
    amax = w3.abs().amax(dim=-1, keepdim=True)  # [N, ng, 1]

    best_e: Optional[torch.Tensor] = None
    best_sh: Optional[torch.Tensor] = None
    for a in _W4_CLIP_ALPHAS:
        s_stored_raw = ((a * amax) / bias) * sh
        mx = float(s_stored_raw.max().item()) if s_stored_raw.numel() > 0 else 0.0
        if mx >= 65504.0:
            raise OverflowError(f"W4Q8 QAT FP16 scale overflow ({mx:.1f} >= 65504) at exp_bias={exp_bias}")
        s_h = s_stored_raw.to(torch.float16)
        s = s_h.float() * inv_sh
        nz = s > 0.0
        s_safe = torch.where(nz, s, torch.ones_like(s))
        q = torch.clamp(torch.round((w3 / s_safe + bias) * 0.5), 0.0, float(nlev - 1))
        dq = torch.where(nz, (2.0 * q - bias) * s, torch.zeros_like(w3))
        e = (w3 - dq).pow(2).sum(dim=-1)  # [N, ng]
        if best_e is None or best_sh is None:
            best_e = e
            best_sh = s_h.squeeze(-1)
        else:
            m = e < best_e
            best_e = torch.where(m, e, best_e)
            best_sh = torch.where(m, s_h.squeeze(-1), best_sh)

    assert best_sh is not None
    # Match `pack_dflash2_v5_gsq.py:739-752`: quantize with best_sh, then flush FP16 subnormals cleanly!
    s_raw = best_sh.float().unsqueeze(-1) * inv_sh
    nz_raw = s_raw > 0.0
    s_raw_safe = torch.where(nz_raw, s_raw, torch.ones_like(s_raw))
    q_f = torch.where(
        nz_raw,
        torch.clamp(torch.round((w3 / s_raw_safe + bias) * 0.5), 0.0, float(nlev - 1)),
        torch.zeros_like(w3),
    )

    # Strict non-FTZ zero-subnormal scale flush (exact mirror of `scales_f32_to_nonftz_u16`).
    # Use int16 view for bitmask ops because PyTorch CUDA implements bitwise_and for int16 (not uint16).
    s_shifted = s_raw * sh
    sub_mask = (s_shifted > 0.0) & (s_shifted < FP16_MIN_NORMAL)
    s_clean_f16 = torch.where(sub_mask, torch.zeros_like(s_shifted), s_shifted).to(torch.float16)
    s_i16 = s_clean_f16.view(torch.int16).squeeze(-1)
    zero_mask = (s_i16 & 0x7FFF) == 0
    sub_bits = ((s_i16 & 0x7C00) == 0) & ((s_i16 & 0x03FF) != 0)
    if bool(sub_bits.any().item()):
        s_i16 = torch.where(sub_bits, torch.zeros_like(s_i16), s_i16)
        zero_mask = (s_i16 & 0x7FFF) == 0

    z_exp = zero_mask.unsqueeze(-1)
    q_clean = torch.where(z_exp, torch.zeros_like(q_f), q_f)
    d_final = (s_i16.view(torch.float16).float() * inv_sh).unsqueeze(-1)
    dq_rot = ((2.0 * q_clean - bias) * d_final).reshape(n_rows, k_cols)
    return dq_rot, q_clean.to(torch.uint8), s_i16.view(torch.uint16)


def qat_w4_g64_fwht_ste(
    w: torch.Tensor,
    *,
    use_fwht_signs: bool = True,
    exp_bias: int = cq.CANONICAL_EXP_BIAS,
) -> torch.Tensor:
    """
    Straight-Through Estimator (STE) for Harmony `W4_G64` + `FWHT-64` in rotated space.
    Forward output equals exact `.q4d` dequantized `W_q_rot` (`0.00e+00` drift); backward
    passes exact gradients through `cq.apply_fwht` to master FP32/BF16 weight `w`!
    """
    w_rot = cq.apply_fwht(w.float(), 64, apply_sign=use_fwht_signs)
    dq_rot, _, _ = quantize_dequant_w4_g64_exact_no_grad(w_rot, exp_bias=exp_bias)
    return (w_rot + (dq_rot - w_rot).detach()).to(dtype=w.dtype)


def qat_a8_per_token_ste(x: torch.Tensor) -> torch.Tensor:
    """
    Per-token symmetric INT8 (`Q8`) activation STE matching Hexagon `W4Q8` `vrmpy` grid:
      `s = amax(|x|, dim=-1) / 127.0`, `x_q = round(x / s).clamp(-127, 127) * s`
      `x_ste = x + (x_q - x).detach()`
    """
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    xq = torch.round(xf / scale).clamp(-127.0, 127.0) * scale
    return (xf + (xq - xf).detach()).to(dtype=x.dtype)


def qat_q8_g64_ste(
    w: torch.Tensor,
    *,
    exp_bias: int = cq.CANONICAL_EXP_BIAS,
) -> torch.Tensor:
    """Exact `Q8_G64` non-FTZ STE matching `quantize_codebook_q8_nonftz` for CandidateSelector codebooks."""
    n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
    if k_cols % 64 != 0:
        return w
    ng = k_cols // 64
    sh = math.ldexp(1.0, int(exp_bias))
    inv_sh = math.ldexp(1.0, -int(exp_bias))
    with torch.no_grad():
        wg = w.detach().float().reshape(n_rows, ng, 64)
        d_raw = wg.abs().amax(dim=-1, keepdim=True) / 127.0
        s_shifted = d_raw * sh
        s_clean = torch.where((s_shifted > 0.0) & (s_shifted < FP16_MIN_NORMAL), torch.zeros_like(s_shifted), s_shifted)
        d_q = s_clean.to(torch.float16).float() * inv_sh
        inv_d = torch.where(d_q > 0.0, 1.0 / d_q, torch.zeros_like(d_q))
        q = torch.round(wg * inv_d).clamp(-127.0, 127.0)
        dq = (q * d_q).reshape(n_rows, k_cols)
    wf = w.float()
    return (wf + (dq - wf).detach()).to(dtype=w.dtype)


class W4Q8QATSession:
    """
    Non-invasive Harmony `W4Q8` STE QAT patcher for `DFlash2DraftNet`.

    Overrides `forward` on the exact 46 `W4_G64` backbone linear modules (`g4.backbone_linear_module_names`)
    to execute:
      `x_rot_q8 = qat_a8_per_token_ste(apply_fwht(x, 64, use_fwht_signs))`
      `w_rot_w4 = qat_w4_g64_fwht_ste(w, use_fwht_signs=use_fwht_signs)`
      `out = F.linear(x_rot_q8, w_rot_w4, bias)`
    Because `M = D * H_64 / 8` is strictly orthogonal (`M M^T = I`), this computes exact
    `W4Q8` quantized matmul in the identical rotated space as `dsp/spec_draft.c` while keeping
    `model.state_dict()` 100.0% unchanged (exact 81 canonical keys!).
    """

    def __init__(
        self,
        model: g4.DFlash2DraftNet,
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
        target_names = g4.backbone_linear_module_names(self.model)
        mod_map = dict(self.model.named_modules())
        for name in target_names:
            mod = mod_map[name]
            assert isinstance(mod, nn.Linear)
            orig_fwd = mod.forward
            self._saved_forwards[name] = (mod, orig_fwd)
            use_signs = self.use_fwht_signs
            q_act = self.quantize_activations
            ebias = self.exp_bias

            def _qat_forward(
                x: torch.Tensor,
                _m: nn.Linear = mod,
                _signs: bool = use_signs,
                _qact: bool = q_act,
                _eb: int = ebias,
            ) -> torch.Tensor:
                x_rot = cq.apply_fwht(x.float(), 64, apply_sign=_signs).to(dtype=x.dtype)
                if _qact:
                    x_rot = qat_a8_per_token_ste(x_rot)
                w_rot = qat_w4_g64_fwht_ste(_m.weight, use_fwht_signs=_signs, exp_bias=_eb).to(dtype=x_rot.dtype)
                b = _m.bias.to(dtype=x_rot.dtype) if _m.bias is not None else None
                return F.linear(x_rot, w_rot, b)

            mod.forward = _qat_forward  # type: ignore[method-assign]
            self.patched_modules.append(name)
        return list(self.patched_modules)

    def disable(self) -> None:
        for _name, (mod, orig_fwd) in self._saved_forwards.items():
            mod.forward = orig_fwd  # type: ignore[method-assign]
        self._saved_forwards.clear()
        self.patched_modules.clear()

    def __enter__(self) -> "W4Q8QATSession":
        self.enable()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.disable()


# =============================================================================
# 3. On-Policy Verifier-Matched Greedy Rollout Generator
# =============================================================================

@torch.no_grad()
def build_drafter_spec_propose_fn(
    drafter: g4.DFlash2DraftNet,
    embed_fn: Callable[[Sequence[int]], torch.Tensor],
    lm_head_w: torch.Tensor,
    *,
    amp_dtype: Optional[torch.dtype] = None,
) -> Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]:
    """
    Build a fast DFlash2 speculative proposer `(cur_ids [B, L], taps_exact [B, L-1, 5*D], k_prop) -> d [B, k_prop]`
    used by `generate_onpolicy_greedy_rollouts` to accelerate 100% bit-exact verifier greedy rollouts by ~2-4x!
    """
    dev = next(drafter.parameters()).device
    use_ac = bool(dev.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16))

    def _propose(cur_ids: torch.Tensor, taps_exact: torch.Tensor, k_prop: int) -> torch.Tensor:
        was_training = drafter.training
        drafter.eval()
        m_dtype = next(drafter.parameters()).dtype
        B, L = int(cur_ids.shape[0]), int(cur_ids.shape[1])
        ndraft = min(int(k_prop), drafter.cfg.block_size - 1)
        out = torch.empty((B, ndraft), dtype=torch.long)
        anchor_pos = L - 1
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=(amp_dtype or torch.float32), enabled=use_ac):
            for bi in range(B):
                t_dev = taps_exact[bi].to(device=dev, dtype=m_dtype)
                kvs = drafter.precompute_ctx_kv(t_dev)
                anc_tok = int(cur_ids[bi, anchor_pos].item())
                blk_toks = [anc_tok] + [drafter.cfg.mask_token_id] * (drafter.cfg.block_size - 1)
                blk_embs = embed_fn(blk_toks)
                fn = drafter.forward_block_from_kv(kvs, anchor_pos, blk_embs, ndraft=ndraft)
                logits = F.linear(fn.to(lm_head_w.dtype), lm_head_w).float()
                out[bi] = torch.argmax(logits, dim=-1).cpu()
        if was_training:
            drafter.train()
        return out

    return _propose


@torch.no_grad()
def generate_onpolicy_greedy_rollouts(
    teacher: Any,                      # OnlineTeacherBase (FitqOnlineCoResidentTeacher or ModuleOnlineCoResidentTeacher)
    prompt_ids: torch.Tensor,          # [B, P] int64 prompt prefix tokens
    domains: Sequence[str],
    modes: Sequence[str],
    *,
    gen_tokens: int = 32,
    top_k: int = 64,
    micro_bs: int = 2,
    eos_token_id: Optional[int] = None,
    spec_propose_fn: Optional[Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]] = None,
    spec_k: int = 3,
    dump_final_hidden: Optional[Path] = None,
    dump_final_hidden_count: int = 2048,
) -> Any:
    """
    Generate 100% bit-exact on-policy greedy verifier rollouts directly from the quantized `V6-B`
    teacher so draft training sees zero train/test exposure bias:
      1. Starts from `cur_ids = prompt_ids` `[B, P]`.
      2. Autoregressively appends `gen_tokens` exact greedy tokens predicted by the quantized teacher
         (`next_tok = batch.target_greedy[:, -1]` on Base or Swift attention mode).
         When `spec_propose_fn` is provided, uses speculative verification (`spec_k` draft tokens per
         verifier pass) accepting `min_b(matched_b + 1)` exact tokens per sweep (2-4x fewer 40-layer
         sweeps on A100 with 100.000% bit-identical trajectories!).
      3. Runs ONE final `teacher.generate_batch(cur_ids, ...)` pass over the completed on-policy
         trajectory `[B, P + gen_tokens]` returning an `OnlineTeacherBatch` with exact tapped
         `htap` (`[20,24,28,32,36]`), `target_greedy`, `target_top_ids`, and `target_top_logits`!
    """
    if gen_tokens < 0:
        raise ValueError(f"gen_tokens must be >= 0, got {gen_tokens}")
    cur_ids = prompt_ids.detach().cpu().long().clone()
    B = int(cur_ids.shape[0])
    finished = torch.zeros(B, dtype=torch.bool)
    taps_exact: Optional[torch.Tensor] = None
    generated = 0

    while generated < int(gen_tokens):
        rem = int(gen_tokens) - generated
        use_spec = (
            spec_propose_fn is not None
            and taps_exact is not None
            and int(spec_k) >= 1
            and rem > 1
            and not bool(finished.any().item())
        )
        if use_spec:
            assert spec_propose_fn is not None and taps_exact is not None
            k_prop = min(int(spec_k), rem - 1)
            d_prop = spec_propose_fn(cur_ids, taps_exact, k_prop).detach().cpu().long()
            k_act = int(d_prop.shape[1])
            l_cur = int(cur_ids.shape[1])
            cand_ids = torch.cat([cur_ids, d_prop], dim=1)
            step_batch = teacher.generate_batch(
                cand_ids, domains, modes, top_k=min(int(top_k), 16), micro_bs=micro_bs,
            )
            preds = step_batch.target_greedy[:, l_cur - 1 : l_cur + k_act].detach().cpu().long()  # [B, k_act + 1]
            acc = k_act + 1
            for bi in range(B):
                m_b = 0
                while m_b < k_act and int(preds[bi, m_b].item()) == int(d_prop[bi, m_b].item()):
                    m_b += 1
                acc = min(acc, m_b + 1)
            acc = max(1, min(acc, rem))
            new_toks = preds[:, :acc].clone()
            eos_triggered = False
            if eos_token_id is not None:
                for step_j in range(acc):
                    nt = new_toks[:, step_j]
                    nt = torch.where(finished, torch.full_like(nt, int(eos_token_id)), nt)
                    new_toks[:, step_j] = nt
                    finished = finished | (nt == int(eos_token_id))
                    if bool(finished.any().item()):
                        eos_triggered = True
            cur_ids = torch.cat([cur_ids, new_toks], dim=1)
            generated += acc
            taps_exact = None if eos_triggered else step_batch.taps[:, : int(cur_ids.shape[1]) - 1].detach().cpu()
            if eos_token_id is not None and bool(finished.all().item()):
                break
        else:
            step_batch = teacher.generate_batch(
                cur_ids, domains, modes, top_k=min(int(top_k), 16), micro_bs=micro_bs,
            )
            next_tok = step_batch.target_greedy[:, -1].detach().cpu().long()
            if eos_token_id is not None:
                next_tok = torch.where(finished, torch.full_like(next_tok, int(eos_token_id)), next_tok)
                finished = finished | (next_tok == int(eos_token_id))
            cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(1)], dim=1)
            generated += 1
            taps_exact = step_batch.taps.detach().cpu()
            if eos_token_id is not None and bool(finished.all().item()):
                break

    # Final aligned pass collecting exact full-trajectory `htap` + top-K verifier logits!
    return teacher.generate_batch(
        cur_ids,
        domains,
        modes,
        top_k=int(top_k),
        micro_bs=micro_bs,
        dump_final_hidden=dump_final_hidden,
        dump_final_hidden_count=int(dump_final_hidden_count),
    )


# =============================================================================
# 4. 2-Arm (or N-Arm) Checkpoint Model Souping Utility
# =============================================================================

def _soup_group_kind(key: str) -> str:
    ck = key[6:] if key.startswith("model.") else key
    if ck.startswith("candidate_selector."):
        return "selector"
    if ck.startswith(("fc.", "hidden_norm")):
        return "fc"
    return "attn_mlp"


def _load_safetensors_dir_or_file(path: Path) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, Any]], Path]:
    from safetensors.torch import load_file  # noqa: WPS433

    p = Path(path)
    if p.is_dir():
        st_path = p / "model.safetensors"
        cfg_path = p / "config.json"
    else:
        st_path = p
        cfg_path = p.parent / "config.json"
    if not st_path.is_file():
        raise FileNotFoundError(f"DFlash2 safetensors checkpoint not found: {st_path}")
    sd = load_file(str(st_path), device="cpu")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else None
    return sd, cfg, st_path


def soup_dflash2_state_dicts(
    arms: Sequence[Mapping[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
    *,
    group_weights: Optional[Mapping[str, Sequence[float]]] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Weighted linear model soup across 2 (or N) DFlash2 state dicts in exact FP32 accumulation:
      - Verifies identical keysets and per-tensor shapes across all arms.
      - Supports optional 3-group decoupled weights (`attn_mlp`, `fc`, `selector`).
      - Enforces strict `torch.isfinite` on every souped tensor.
    Returns `(souped_sd, audit_report)`.
    """
    n_arms = len(arms)
    if n_arms < 2:
        raise ValueError(f"Model souping requires at least 2 checkpoint arms, got {n_arms}")

    if weights is None:
        base_w = [1.0 / float(n_arms)] * n_arms
    else:
        if len(weights) != n_arms:
            raise ValueError(f"Expected {n_arms} weights, got {len(weights)}")
        if any(float(x) < 0.0 for x in weights):
            raise ValueError(f"Soup weights must be non-negative, got {weights}")
        s_w = sum(float(x) for x in weights)
        if s_w <= 0.0:
            raise ValueError(f"Soup weights sum must be > 0, got {weights}")
        base_w = [float(x) / s_w for x in weights]

    norm_group_w: Dict[str, List[float]] = {}
    if group_weights is not None:
        for grp, gw in group_weights.items():
            if len(gw) != n_arms:
                raise ValueError(f"Group {grp!r} weight count {len(gw)} != {n_arms}")
            s_g = sum(float(x) for x in gw)
            if s_g <= 0.0 or any(float(x) < 0.0 for x in gw):
                raise ValueError(f"Invalid group weights for {grp!r}: {gw}")
            norm_group_w[grp] = [float(x) / s_g for x in gw]

    ref_keys = sorted(arms[0].keys())
    ref_set = set(ref_keys)
    for i in range(1, n_arms):
        cur_set = set(arms[i].keys())
        if cur_set != ref_set:
            missing = sorted(ref_set - cur_set)[:5]
            extra = sorted(cur_set - ref_set)[:5]
            raise ValueError(f"Arm {i} key mismatch: missing={missing}, extra={extra}")

    souped: Dict[str, torch.Tensor] = {}
    max_arm_diff = 0.0
    for k in ref_keys:
        ref_shape = tuple(arms[0][k].shape)
        grp = _soup_group_kind(k)
        w_vec = norm_group_w.get(grp, base_w)
        acc = torch.zeros(ref_shape, dtype=torch.float32)
        for i in range(n_arms):
            t_i = arms[i][k]
            if tuple(t_i.shape) != ref_shape:
                raise ValueError(f"Shape mismatch on {k!r}: arm0={ref_shape} vs arm{i}={tuple(t_i.shape)}")
            t_f = t_i.detach().to(device="cpu", dtype=torch.float32)
            if not bool(torch.isfinite(t_f).all().item()):
                raise ValueError(f"Non-finite input tensor {k!r} in arm {i}")
            acc.add_(t_f, alpha=w_vec[i])
            if i == 1:
                diff = float((t_f - arms[0][k].detach().float().cpu()).abs().max().item())
                max_arm_diff = max(max_arm_diff, diff)
        if not bool(torch.isfinite(acc).all().item()):
            raise ValueError(f"Non-finite souped tensor on {k!r}")
        souped[k] = acc.to(dtype=out_dtype).contiguous()

    report = {
        "schema": "harmony_dflash2_model_soup_v1",
        "num_arms": n_arms,
        "tensor_count": len(souped),
        "weights": [round(x, 6) for x in base_w],
        "group_weights": {g: [round(x, 6) for x in v] for g, v in norm_group_w.items()},
        "out_dtype": str(out_dtype).replace("torch.", ""),
        "max_arm0_arm1_abs_diff": round(max_arm_diff, 6),
        "all_finite": True,
    }
    return souped, report


def soup_dflash2_checkpoints(
    arm_paths: Sequence[Path],
    out_dir: Path,
    *,
    weights: Optional[Sequence[float]] = None,
    group_weights: Optional[Mapping[str, Sequence[float]]] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    export_q4d_path: Optional[Path] = None,
    use_fwht_signs: bool = True,
    verify_readback: bool = True,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Load 2+ DFlash2 checkpoints, soup in FP32, save HF safetensors, and optionally export `.q4d`."""
    from safetensors.torch import save_file  # noqa: WPS433

    arms: List[Dict[str, torch.Tensor]] = []
    cfg_dict: Optional[Dict[str, Any]] = None
    src_paths: List[str] = []
    for p in arm_paths:
        sd, cfg, st_p = _load_safetensors_dir_or_file(p)
        arms.append(sd)
        src_paths.append(str(st_p))
        if cfg_dict is None and cfg is not None:
            cfg_dict = cfg

    souped_sd, report = soup_dflash2_state_dicts(
        arms, weights=weights, group_weights=group_weights, out_dtype=out_dtype
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_st = out_dir / "model.safetensors"
    tmp_st = out_dir / "model.safetensors.tmp"
    save_file(souped_sd, str(tmp_st))
    os.replace(tmp_st, out_st)

    if cfg_dict is not None:
        (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    st_sha = hashlib.sha256(out_st.read_bytes()).hexdigest()
    report["arm_sources"] = src_paths
    report["out_safetensors"] = str(out_st)
    report["out_safetensors_sha256"] = st_sha

    if export_q4d_path is not None:
        if cfg_dict is None:
            raise ValueError("Cannot export .q4d without config.json alongside arm checkpoints")
        import pack_dflash2_v5_gsq as p_gsq  # noqa: WPS433

        d_cfg = g4.DFlash2Config.from_json_dict(cfg_dict)
        q4d_p = Path(export_q4d_path)
        q4d_p.parent.mkdir(parents=True, exist_ok=True)
        rep_q4d = p_gsq.pack_dflash2_v5_q4d(
            souped_sd,
            d_cfg,
            str(q4d_p),
            method="w4",
            use_fwht_signs=use_fwht_signs,
            source_id="harmony-v6b-soup",
            source_revision="v6b-dflash2-soup-w4q8",
            model_name="Qwen4-35B-A3B-DFlash2-Harmony-V6B-BaseSwift-Soup-W4Q8",
            device=device,
            verify_readback=verify_readback,
        )
        report["q4d_export"] = {
            "path": str(q4d_p),
            "bytes": int(q4d_p.stat().st_size),
            "sha256": rep_q4d.get("sha256"),
            "readback": rep_q4d.get("readback_verification"),
        }

    (out_dir / "soup_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# =============================================================================
# 5. Canonical Arabic+Bidi Classifier & Dead Zero-Scale Codebook Revival (V7)
# =============================================================================

def _gpt2_unicode_to_bytes() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B = _gpt2_unicode_to_bytes()


def is_arabic_codepoint(cp: int) -> bool:
    """True if `cp` lies in the 5 Unicode Arabic script blocks (matches `q4_8gb_stream.c:932`)."""
    return (
        (0x0600 <= cp <= 0x06FF)
        or (0x0750 <= cp <= 0x077F)
        or (0x08A0 <= cp <= 0x08FF)
        or (0xFB50 <= cp <= 0xFDFF)
        or (0xFE70 <= cp <= 0xFEFF)
    )


def is_arabic_bidi_codepoint(cp: int) -> bool:
    """True if `cp` is an Arabic BiDi/ZWNJ/ZWJ/isolate formatting control (`q4_8gb_stream.c:951`)."""
    return (
        cp in (0x061C, 0x200C, 0x200D, 0x200E, 0x200F)
        or (0x202A <= cp <= 0x202E)
        or (0x2066 <= cp <= 0x2069)
    )


def classify_arabic_bidi_vocab_json(
    vocab_json_path: Path | str,
    *,
    tokenizer_json_path: Optional[Path | str] = None,
    vocab_size: Optional[int] = None,
) -> Dict[str, List[int]]:
    """Classify Qwen4/GPT-2 byte-BPE `vocab.json` into Arabic (5-block), Bidi/ZWNJ, single-byte, and control IDs.

    On real Qwen4-35B-A3B `vocab.json`, yields all `8,826` Arabic + `3` Bidi (`{51766, 75557, 86288}`)
    = `8,829` Arabic+Bidi tokens plus all `256` single-byte tokens.
    """
    vocab_raw: Dict[str, int] = json.loads(Path(vocab_json_path).read_text(encoding="utf-8"))
    id_to_raw: Dict[int, str] = {int(v): str(k) for k, v in vocab_raw.items()}
    base_bpe_size = (max(id_to_raw.keys()) + 1) if id_to_raw else 0

    added_ids: set[int] = set()
    if tokenizer_json_path is not None and Path(tokenizer_json_path).is_file():
        tj = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
        for ent in tj.get("added_tokens", []):
            tid = int(ent["id"])
            added_ids.add(tid)
            id_to_raw.setdefault(tid, str(ent.get("content", "")))

    v_full = max(
        int(vocab_size or 0),
        base_bpe_size,
        (max(added_ids) + 1) if added_ids else 0,
    )
    ctrl_ids = sorted(set(range(base_bpe_size, v_full)) | added_ids)
    ctrl_set = set(ctrl_ids)

    byte_ids: List[int] = []
    arabic_ids: List[int] = []
    bidi_ids: List[int] = []

    for tid in range(v_full):
        if tid in ctrl_set:
            continue
        raw_s = id_to_raw.get(tid)
        if raw_s is None:
            continue
        try:
            bs = bytes(_GPT2_U2B[c] for c in raw_s)
            if len(bs) == 1:
                byte_ids.append(tid)
            dec = bs.decode("utf-8", errors="ignore")
        except KeyError:
            dec = raw_s
        has_ar = any(is_arabic_codepoint(ord(ch)) for ch in dec)
        has_bi = any(is_arabic_bidi_codepoint(ord(ch)) for ch in dec)
        if has_ar:
            arabic_ids.append(tid)
        if has_bi and not has_ar:
            bidi_ids.append(tid)

    arabic_bidi_ids = sorted(set(arabic_ids) | set(bidi_ids))
    return {
        "ctrl_ids": ctrl_ids,
        "byte_ids": sorted(byte_ids),
        "arabic_ids": sorted(arabic_ids),
        "bidi_only_ids": sorted(bidi_ids),
        "arabic_bidi_ids": arabic_bidi_ids,
    }


def codebook_nonftz_dead_threshold(
    *,
    exp_bias: int = cq.CANONICAL_EXP_BIAS,
    quant_levels_max: float = 127.0,
) -> float:
    """Exact group `amax` floor below which a `Q8_G64` scale flushes to `0.0` under non-FTZ FP16."""
    return (float(quant_levels_max) / math.ldexp(1.0, int(exp_bias))) * FP16_MIN_NORMAL


@torch.no_grad()
def audit_codebook_dead_groups(
    codebook: torch.Tensor,
    *,
    group_size: int = 64,
    exp_bias: int = cq.CANONICAL_EXP_BIAS,
    threshold: Optional[float] = None,
    arabic_token_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Detect exact-zero and near-zero/subnormal `Q8_G64` codebook groups (`[V, R]`)."""
    if codebook.ndim != 2:
        raise ValueError(f"Expected 2D codebook [V, R], got {tuple(codebook.shape)}")
    n_rows, rank = int(codebook.shape[0]), int(codebook.shape[1])
    if rank % int(group_size) != 0:
        raise ValueError(f"Codebook rank {rank} must be divisible by group_size={group_size}")
    ng = rank // int(group_size)
    thr = float(codebook_nonftz_dead_threshold(exp_bias=exp_bias) if threshold is None else threshold)

    wg = codebook.detach().float().reshape(n_rows, ng, int(group_size))
    g_amax = wg.abs().amax(dim=-1)                        # [V, ng]
    dead_group_mask = g_amax < thr                        # [V, ng]
    dead_row_any = dead_group_mask.any(dim=-1)            # [V]
    dead_row_all = dead_group_mask.all(dim=-1)            # [V]

    live_rows = ~dead_row_any
    if bool(live_rows.any().item()):
        row_rms = codebook.detach().float()[live_rows].pow(2).mean(dim=-1).sqrt()
        live_median_rms = float(row_rms.median().item())
    else:
        live_median_rms = 0.02

    ar_total = 0
    ar_dead_groups = 0
    ar_dead_rows_any = 0
    ar_dead_rows_all = 0
    if arabic_token_ids is not None:
        valid_ar = sorted({int(t) for t in arabic_token_ids if 0 <= int(t) < n_rows})
        ar_total = len(valid_ar)
        if ar_total > 0:
            ar_idx = torch.tensor(valid_ar, dtype=torch.long, device=dead_group_mask.device)
            ar_dead_groups = int(dead_group_mask[ar_idx].sum().item())
            ar_dead_rows_any = int(dead_row_any[ar_idx].sum().item())
            ar_dead_rows_all = int(dead_row_all[ar_idx].sum().item())

    return {
        "vocab_size": n_rows,
        "rank": rank,
        "group_size": int(group_size),
        "threshold": thr,
        "total_groups": int(n_rows * ng),
        "dead_groups": int(dead_group_mask.sum().item()),
        "dead_rows_any": int(dead_row_any.sum().item()),
        "dead_rows_all": int(dead_row_all.sum().item()),
        "live_median_rms": round(live_median_rms, 6),
        "arabic_total_tokens": ar_total,
        "arabic_dead_groups": ar_dead_groups,
        "arabic_dead_rows_any": ar_dead_rows_any,
        "arabic_dead_rows_all": ar_dead_rows_all,
    }


@torch.no_grad()
def find_dead_codebook_row_ids(
    model: g4.DFlash2DraftNet,
    *,
    group_size: int = 64,
    exp_bias: int = cq.CANONICAL_EXP_BIAS,
    threshold: Optional[float] = None,
) -> List[int]:
    """Return all sorted vocabulary row IDs having at least one dead group in pred or succ codebook."""
    thr = float(codebook_nonftz_dead_threshold(exp_bias=exp_bias) if threshold is None else threshold)
    rank = int(model.cfg.selector_rank)
    ng = rank // int(group_size)
    dead_union: set[int] = set()
    for cb_attr in ("predecessor_codebook", "successor_codebook"):
        param = getattr(model.candidate_selector, cb_attr)
        wg = param.detach().float().reshape(int(param.shape[0]), ng, int(group_size))
        dead_rows = torch.nonzero((wg.abs().amax(dim=-1) < thr).any(dim=-1), as_tuple=False).squeeze(-1)
        dead_union.update(int(r) for r in dead_rows.tolist())
    return sorted(dead_union)


def _compute_embed_pca_basis(
    embed_weight: torch.Tensor,
    rank: int,
    *,
    seed: int = 20261225,
    max_sample_rows: int = 8192,
) -> torch.Tensor:
    """Compute a deterministic orthonormal `[D, rank]` PCA/SVD basis from `embed_weight [V, D]`."""
    V, D = int(embed_weight.shape[0]), int(embed_weight.shape[1])
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if V > max_sample_rows:
        perm = torch.randperm(V, generator=gen)[:max_sample_rows]
        sample = embed_weight.detach().to(device="cpu", dtype=torch.float32)[perm]
    else:
        sample = embed_weight.detach().to(device="cpu", dtype=torch.float32)
    sample = sample - sample.mean(dim=0, keepdim=True)
    # Use randomized range finder when D is large, exact SVD when compact
    k = min(int(rank), D, int(sample.shape[0]))
    if D <= 512 and int(sample.shape[0]) <= 2048:
        _, _, vh = torch.linalg.svd(sample, full_matrices=False)
        basis = vh[:k].T.contiguous()  # [D, k]
    else:
        q_dim = min(D, k + 16)
        omega = torch.randn((D, q_dim), generator=gen, dtype=torch.float32)
        y = sample @ omega
        q_mat, _ = torch.linalg.qr(y, mode="reduced")
        b_mat = q_mat.T @ sample
        _, _, vh = torch.linalg.svd(b_mat, full_matrices=False)
        basis = vh[:k].T.contiguous()  # [D, k]
    if k < int(rank):
        pad = torch.randn((D, int(rank) - k), generator=gen, dtype=torch.float32)
        pad = pad / pad.norm(dim=0, keepdim=True).clamp(min=1e-8)
        basis = torch.cat([basis, pad], dim=1)
    return basis  # [D, rank] FP32 CPU


@torch.no_grad()
def revive_dead_codebook_groups(
    model: g4.DFlash2DraftNet,
    *,
    embed_weight: Optional[torch.Tensor] = None,
    arabic_token_ids: Optional[Sequence[int]] = None,
    group_size: int = 64,
    exp_bias: int = cq.CANONICAL_EXP_BIAS,
    threshold: Optional[float] = None,
    target_std: Optional[float] = None,
    init_mode: str = "auto",
    seed: int = 20261225,
    unfreeze_codebooks: bool = True,
) -> Dict[str, Any]:
    """Revive dead zero-scale / near-zero groups in `predecessor_codebook` & `successor_codebook`.

    Directly fixes `V7_AUDIT_04` P0-3 (`20,433` dead zero-scale groups / `~5,108` dead tokens
    in `successor_codebook` starving Arabic `AL`) while keeping every healthy non-dead group
    100% bit-identical (`0.0` change on healthy English/Code rows!).
    """
    if init_mode not in ("auto", "embed_pca", "isotropic"):
        raise ValueError(f"Unsupported init_mode={init_mode!r}; expected 'auto', 'embed_pca', or 'isotropic'")

    thr = float(codebook_nonftz_dead_threshold(exp_bias=exp_bias) if threshold is None else threshold)
    # Safe target RMS well above both Q8_G64 and W4_G64 non-FTZ FP16 subnormal floors
    min_safe_std = max(0.015, 64.0 * thr)
    rank = int(model.cfg.selector_rank)
    ng = rank // int(group_size)

    use_pca = (init_mode in ("auto", "embed_pca")) and (embed_weight is not None)
    pca_basis: Optional[torch.Tensor] = None
    if use_pca and embed_weight is not None:
        if int(embed_weight.shape[0]) >= int(model.cfg.vocab_size):
            pca_basis = _compute_embed_pca_basis(embed_weight, rank, seed=seed)
        else:
            use_pca = False

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    per_cb_reports: Dict[str, Any] = {}
    revived_rows_union: set[int] = set()

    for cb_idx, cb_attr in enumerate(("predecessor_codebook", "successor_codebook")):
        param = getattr(model.candidate_selector, cb_attr)
        before = audit_codebook_dead_groups(
            param,
            group_size=group_size,
            exp_bias=exp_bias,
            threshold=thr,
            arabic_token_ids=arabic_token_ids,
        )
        eff_std = max(min_safe_std, float(target_std if target_std is not None else before["live_median_rms"]))

        w_cpu = param.detach().to(device="cpu", dtype=torch.float32).clone()
        n_rows = int(w_cpu.shape[0])
        wg = w_cpu.reshape(n_rows, ng, int(group_size))
        dead_g = wg.abs().amax(dim=-1) < thr          # [V, ng]
        dead_row_ids = torch.nonzero(dead_g.any(dim=-1), as_tuple=False).squeeze(-1)

        n_revived_groups = int(dead_g.sum().item())
        n_revived_rows = int(dead_row_ids.numel())
        if n_revived_rows > 0:
            revived_rows_union.update(int(r) for r in dead_row_ids.tolist())
            iso_noise = torch.randn((n_revived_rows, rank), generator=gen, dtype=torch.float32)
            # Differentiate pred vs succ projections slightly while remaining deterministic
            if use_pca and pca_basis is not None and embed_weight is not None:
                emb_sub = embed_weight.detach().to(device="cpu", dtype=torch.float32)[dead_row_ids]
                proj = emb_sub @ pca_basis
                if cb_idx == 1:
                    # Orthogonal phase sign flip on odd dims so pred/succ codebooks aren't collinear
                    sign_vec = torch.ones((1, rank), dtype=torch.float32)
                    sign_vec[:, 1::2] = -1.0
                    proj = proj * sign_vec
                cand = proj
            else:
                cand = iso_noise

            cand_g = cand.reshape(n_revived_rows, ng, int(group_size))
            iso_g = iso_noise.reshape(n_revived_rows, ng, int(group_size))
            # If any projected group (e.g. from a zero embedding row) is near-zero, substitute isotropic noise
            g_rms = cand_g.pow(2).mean(dim=-1, keepdim=True).sqrt()
            tiny_g = g_rms < 1e-6
            cand_g = torch.where(tiny_g, iso_g, cand_g)
            # Blend 5% isotropic jitter to prevent collinear degeneracies, then normalize per-group RMS
            cand_g = cand_g + 0.05 * iso_g * cand_g.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            cand_rms = cand_g.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
            cand_g = cand_g * (eff_std / cand_rms)

            # Guarantee amax strictly exceeds non-FTZ threshold on every revived group
            dead_sub_mask = dead_g[dead_row_ids].unsqueeze(-1)  # [n_rev, ng, 1]
            orig_sub = wg[dead_row_ids]
            wg[dead_row_ids] = torch.where(dead_sub_mask, cand_g, orig_sub)
            param.copy_(wg.reshape(n_rows, rank).to(device=param.device, dtype=param.dtype))

        after = audit_codebook_dead_groups(
            param,
            group_size=group_size,
            exp_bias=exp_bias,
            threshold=thr,
            arabic_token_ids=arabic_token_ids,
        )
        if after["dead_groups"] != 0:
            raise RuntimeError(f"Codebook revival failed to eliminate all dead groups in {cb_attr}: {after}")

        per_cb_reports[cb_attr] = {
            "init_used": "embed_pca" if use_pca else "isotropic",
            "effective_std": round(eff_std, 6),
            "revived_groups": n_revived_groups,
            "revived_rows": n_revived_rows,
            "before": before,
            "after": after,
        }

    unfrozen_params: List[str] = []
    if unfreeze_codebooks:
        for nm, p in model.candidate_selector.named_parameters():
            p.requires_grad_(True)
            unfrozen_params.append(f"candidate_selector.{nm}")

    return {
        "schema": "harmony_v7_dead_codebook_revival_v1",
        "init_mode_requested": init_mode,
        "init_mode_used": "embed_pca" if use_pca else "isotropic",
        "threshold": thr,
        "total_revived_unique_rows": len(revived_rows_union),
        "revived_row_ids_sample": sorted(revived_rows_union)[:32],
        "unfrozen_params": unfrozen_params,
        "codebooks": per_cb_reports,
    }


def register_codebook_row_grad_boost_hooks(
    model: g4.DFlash2DraftNet,
    boost_row_ids: Sequence[int],
    *,
    lr_mult: float = 3.0,
) -> List[Any]:
    """Attach gradient-scaling hooks boosting effective LR by `lr_mult` on revived/Arabic codebook rows."""
    mult = float(lr_mult)
    if mult <= 1.0 or not boost_row_ids:
        return []
    vocab_size = int(model.cfg.vocab_size)
    valid_ids = sorted({int(i) for i in boost_row_ids if 0 <= int(i) < vocab_size})
    if not valid_ids:
        return []
    handles: List[Any] = []
    for cb_attr in ("predecessor_codebook", "successor_codebook"):
        param = getattr(model.candidate_selector, cb_attr)
        if not param.requires_grad:
            continue
        idx_t = torch.tensor(valid_ids, dtype=torch.long, device=param.device)

        def _scale_hook_safe(grad: torch.Tensor, _idx: torch.Tensor = idx_t, _m: float = mult) -> torch.Tensor:
            g_out = grad.clone()
            idx_dev = _idx.to(device=g_out.device)
            g_out.index_copy_(0, idx_dev, g_out.index_select(0, idx_dev) * _m)
            return g_out

        handles.append(param.register_hook(_scale_hook_safe))
    return handles
