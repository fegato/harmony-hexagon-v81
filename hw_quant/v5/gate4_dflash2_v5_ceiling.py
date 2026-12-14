#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
gate4_dflash2_v5_ceiling.py — V5-Gate-4 Rule #1 Ceiling & Target-Synchronized
WiSE-FT Script for `DFlash2` V5 on `AlphaCentauri` Quantized `Qwen4-35B-A3B`.

Runs cleanly on Colab G4 (96 GB Blackwell) or any CUDA/CPU host with two modes:

  1. `--mode tap-ceiling`:
     - Streams real `AlphaCentauri` quantized `Qwen4-35B-A3B` (`fitq` `HxFile` +
       `activation=a8`, `trust_remote_code=True`) over balanced multi-domain prompts
       (Code + Math + Agentic + Prose) to capture exact `[20, 24, 28, 32, 36]`
       `block_input` taps, quantized target greedy IDs, and top-16 target logits.
     - Saves a compact `.pt` tap cache (`--save-taps`) so WiSE-FT and repeat quant
       sweeps run in minutes with zero 35B trunk reloads (`--load-taps`).
     - Evaluates exact `s1`, `s1..s3`, `AL(K=4)` (`draft_n=3`), `AL(K=8)` (`draft_n=7`),
       logit cosine, KLD, and exact packed MiB across:
         (a) Full `248,320` vocab BF16 DFlash2 baseline
         (b) Top-`32,768` trimmed draft vocab (`llama.cpp#31031`, zero eval leakage)
         (c) Harmony `W4_G64` (`FWHT-64`, `scale_exp_bias=+7`)
         (d) Harmony `W3_G64` RTN & Hessian-weighted Cholesky GPTQ
         (e) Clean-room `GSQ` (`arXiv:2604.18556`) Gumbel-Softmax coordinate refinement
             on `W3_G64` (`FWHT-64`) with strict monotonic Gram-MSE guarantee.

  2. `--mode wise-ft`:
     - Loads the cached `.pt` real `AlphaCentauri` taps (<15 GB VRAM, no 35B model!).
     - Performs a deterministic stratified document-level train / held-out val split
       (zero leakage) and runs decoupled `OceanZ` WiSE-FT (`lambda_bb=0.74`,
       `lambda_sel=1.0`) adapting `CandidateSelector` + 5-layer backbone to exact
       quantized target distributions & greedy tokens.
     - Evaluates exact paired held-out BEFORE vs AFTER `s1` and `AL(K=4)` across
       Code, Math, Agentic, and Prose (both BF16 and `W4_G64` + `32K` trimmed vocab).
     - Saves the winning adapted HF checkpoint (`--out-ckpt`) ONLY if held-out
       `AL(K=4)` strictly improves.

Usage (Colab G4):
  python3 hw_quant/v5/gate4_dflash2_v5_ceiling.py --mode tap-ceiling \\
      --fitq-repo /content/fitq-ac \\
      --model-dir /content/hf_cache/qwen4 \\
      --fitq-model-dir /content/v4_v104/fitq_model_ac \\
      --drafter-repo OceanZ/Qwen4-35B-A3B-DFlash2 \\
      --rows 16 --seq-len 1024 \\
      --save-taps /content/v5_gate4/ac_taps_16x1024.pt \\
      --out /content/v5_gate4/tap_ceiling_report.json

  python3 hw_quant/v5/gate4_dflash2_v5_ceiling.py --mode wise-ft \\
      --taps /content/v5_gate4/ac_taps_16x1024.pt \\
      --model-dir /content/hf_cache/qwen4 \\
      --drafter-repo OceanZ/Qwen4-35B-A3B-DFlash2 \\
      --lambda-bb 0.74 --lambda-sel 1.0 \\
      --out /content/v5_gate4/wise_ft_report.json \\
      --out-ckpt /content/v5_gate4/dflash2_v5_wise_ft

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import copy
import gc
import gzip
import inspect
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# 1. Canonical Qwen4 / DFlash2 / Harmony Constants
# =============================================================================

TAP_LAYERS_0BASED: Tuple[int, ...] = (20, 24, 28, 32, 36)
DEFAULT_DRAFTER_REPO = "OceanZ/Qwen4-35B-A3B-DFlash2"
FALLBACK_DRAFTER_LOCAL_DIRS = (
    "/content/hf_cache/dflash2_oceanz",
    "/content/hf_cache/OceanZ_Qwen4-35B-A3B-DFlash2",
    "/content/hf_cache/dflash2",
)
CANONICAL_EXP_BIAS = 7
GROUP_SIZE = 64
FWHT_BLOCK = 64
DFLASH2_MASK_TOKEN_ID = 248077
DFLASH2_FULL_VOCAB = 248320
DFLASH2_TRIM_VOCAB = 32768
DFLASH2_BLOCK_SIZE = 8
DFLASH2_SLIDING_WINDOW = 2048
DFLASH2_ROPE_THETA = 1.0e7
DFLASH2_SELECTOR_TOP_K = 16

# V5-Gate-4 quantitative thresholds
GATE4_MIN_VOCAB32K_RETENTION_PCT = 99.0
GATE4_MIN_WISEFT_S1_GAIN_PP = 3.0
GATE4_MAX_FILE_MIB = 212.0


@dataclass
class DFlash2Config:
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    vocab_size: int = DFLASH2_FULL_VOCAB
    mask_token_id: int = DFLASH2_MASK_TOKEN_ID
    block_size: int = DFLASH2_BLOCK_SIZE
    sliding_window: int = DFLASH2_SLIDING_WINDOW
    rope_theta: float = DFLASH2_ROPE_THETA
    rms_norm_eps: float = 1e-6
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = DFLASH2_SELECTOR_TOP_K
    num_taps: int = 5
    use_gemma_norm: bool = False

    @classmethod
    def from_json_dict(cls, d: Dict[str, Any]) -> "DFlash2Config":
        dc = d.get("dflash_config", {}) or {}
        tids = dc.get("target_layer_ids") or list(TAP_LAYERS_0BASED)
        return cls(
            hidden_size=int(d.get("hidden_size", 2048)),
            intermediate_size=int(d.get("intermediate_size", 6144)),
            num_hidden_layers=int(d.get("num_hidden_layers", 5)),
            num_attention_heads=int(d.get("num_attention_heads", 16)),
            num_key_value_heads=int(d.get("num_key_value_heads", 2)),
            head_dim=int(d.get("head_dim", 128)),
            vocab_size=int(d.get("vocab_size", DFLASH2_FULL_VOCAB)),
            mask_token_id=int(dc.get("mask_token_id", DFLASH2_MASK_TOKEN_ID)),
            block_size=int(dc.get("block_size", d.get("block_size", DFLASH2_BLOCK_SIZE))),
            sliding_window=int(d.get("sliding_window", DFLASH2_SLIDING_WINDOW)),
            rope_theta=float(d.get("rope_theta", DFLASH2_ROPE_THETA)),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-6)),
            conv_kernel_size=int(dc.get("conv_kernel_size", 2)),
            conv_group_size=int(dc.get("conv_group_size", 16)),
            selector_rank=int(dc.get("selector_rank", 256)),
            selector_top_k=int(dc.get("selector_top_k", DFLASH2_SELECTOR_TOP_K)),
            num_taps=len(tids),
            use_gemma_norm=bool(d.get("use_gemma_norm", False)),
        )


# =============================================================================
# 2. Exact DFlash2 PyTorch Module (Matches 81-Tensor Safetensors & `dsp/spec_draft.c`)
# =============================================================================

def rms_norm_df(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, plus_one: bool = False) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    w = (weight.float() + 1.0) if plus_one else weight.float()
    return (xf * inv * w).to(x.dtype)


def rope_neox_df(x: torch.Tensor, pos: torch.Tensor, head_dim: int, theta: float = DFLASH2_ROPE_THETA) -> torch.Tensor:
    """Exact full NeoX RoPE on `x [..., head_dim]` with `pos [...]`."""
    half = head_dim // 2
    idx = torch.arange(half, device=x.device, dtype=torch.float64)
    inv_freq = theta ** (-2.0 * idx / float(head_dim))
    ang = pos.to(torch.float64).unsqueeze(-1) * inv_freq
    c = torch.cos(ang).to(torch.float32)
    s = torch.sin(ang).to(torch.float32)
    if x.ndim == 4 and pos.ndim == 1:
        # x: [B, T, H, D], pos: [T] -> broadcast [1, T, 1, half]
        t_len = int(pos.shape[0])
        c = c.view(1, t_len, 1, half)
        s = s.view(1, t_len, 1, half)
    else:
        while c.ndim < x.ndim:
            c = c.unsqueeze(0)
            s = s.unsqueeze(0)
    xf = x.float()
    x0 = xf[..., :half]
    x1 = xf[..., half:]
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).to(x.dtype)


def df2_dynamic_conv2(
    x: torch.Tensor,           # [B_blk, D]
    dyn: torch.Tensor,         # [B_blk, 2 * (D // g)]
    base_kernel: torch.Tensor, # [2, D]
    group_size: int = 16,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact 2-tap grouped dynamic causal conv (k=2, g=16) matching `colab_eval_qwen4_hvx.py:614`."""
    n_groups = x.shape[-1] // group_size
    k0 = base_kernel[0].unsqueeze(0) + dyn[:, :n_groups].repeat_interleave(group_size, dim=-1)
    k1 = base_kernel[1].unsqueeze(0) + dyn[:, n_groups:2 * n_groups].repeat_interleave(group_size, dim=-1)
    out = k0 * x
    if x.shape[0] > 1:
        shifted = torch.zeros_like(x)
        shifted[1:] = k1[1:] * x[:-1]
        out = out + shifted
    return out if residual is None else (residual + out)


class DFlash2ConvBlock(nn.Module):
    def __init__(self, hidden_size: int, conv_group_size: int = 16) -> None:
        super().__init__()
        self.conv_group_size = conv_group_size
        n_groups = hidden_size // conv_group_size
        # 2 sides (pre, post) x 2 taps (t, t-1) x n_groups
        self.base_kernel = nn.Parameter(torch.zeros(2, 2, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 4 * n_groups, bias=False)

    def pre_post_dyn(self, xn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        d = self.kernel_projection(xn)
        half = d.shape[-1] // 2
        return d[:, :half], d[:, half:]


class DFlash2SelfAttn(nn.Module):
    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, cfg.num_attention_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(h, cfg.num_key_value_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(h, cfg.num_key_value_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, h, bias=False)
        self.q_norm = nn.Parameter(torch.ones(cfg.head_dim))
        self.k_norm = nn.Parameter(torch.ones(cfg.head_dim))


class DFlash2MLP(nn.Module):
    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlash2Layer(nn.Module):
    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_layernorm = nn.Parameter(torch.ones(cfg.hidden_size))
        self.attention_conv = DFlash2ConvBlock(cfg.hidden_size, cfg.conv_group_size)
        self.self_attn = DFlash2SelfAttn(cfg)
        self.post_attention_layernorm = nn.Parameter(torch.ones(cfg.hidden_size))
        self.mlp_conv = DFlash2ConvBlock(cfg.hidden_size, cfg.conv_group_size)
        self.mlp = DFlash2MLP(cfg)


class CandidateSelector(nn.Module):
    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.hidden_projection = nn.Linear(cfg.hidden_size, cfg.selector_rank, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.selector_rank))
        self.successor_codebook = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.selector_rank))


class DFlash2DraftNet(nn.Module):
    """Exact 81-tensor DFlash2 drafter (parameter names match HuggingFace safetensors 1:1)."""

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.fc = nn.Linear(cfg.num_taps * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = nn.Parameter(torch.ones(cfg.hidden_size))
        self.layers = nn.ModuleList([DFlash2Layer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = nn.Parameter(torch.ones(cfg.hidden_size))
        self.candidate_selector = CandidateSelector(cfg)

    def load_hf_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        """Load safetensors dict cleanly (handling `model.` prefix or `.weight` norm keys)."""
        remapped: Dict[str, torch.Tensor] = {}
        own_keys = set(self.state_dict().keys())
        for k, v in sd.items():
            ck = k[6:] if k.startswith("model.") else k
            if ck in own_keys:
                remapped[ck] = v
            elif ck.endswith(".weight") and ck[:-7] in own_keys:
                remapped[ck[:-7]] = v
            else:
                raise KeyError(f"Unexpected DFlash2 tensor key: {k!r} (mapped={ck!r})")
        missing, unexpected = self.load_state_dict(remapped, strict=True)
        assert not missing and not unexpected

    def export_hf_state_dict(self, dtype: torch.dtype = torch.bfloat16) -> Dict[str, torch.Tensor]:
        """Export state dict using exact canonical 81-tensor HuggingFace DFlash2 key names."""
        out: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if k.endswith(("hidden_norm", "input_layernorm", "post_attention_layernorm", "q_norm", "k_norm", "norm")):
                hk = k + ".weight"
            else:
                hk = k
            out[hk] = v.detach().to(device="cpu", dtype=dtype).contiguous()
        return out

    def precompute_ctx_kv(
        self, ctx_taps: torch.Tensor
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Precompute rotated context K and V for all 5 layers ONCE for a sequence `[S, num_taps*D]`.
        Returns list of `(kc [1, S, n_kv, head_dim], vc [1, S, n_kv, head_dim])`.
        """
        cfg = self.cfg
        S = ctx_taps.shape[0]
        h_ctx = rms_norm_df(self.fc(ctx_taps), self.hidden_norm, cfg.rms_norm_eps, cfg.use_gemma_norm)
        pos_ctx = torch.arange(S, device=ctx_taps.device, dtype=torch.int64)
        kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            kc = layer.self_attn.k_proj(h_ctx).reshape(1, S, cfg.num_key_value_heads, cfg.head_dim)
            vc = layer.self_attn.v_proj(h_ctx).reshape(1, S, cfg.num_key_value_heads, cfg.head_dim)
            kc = rms_norm_df(kc, layer.self_attn.k_norm, cfg.rms_norm_eps, cfg.use_gemma_norm)
            kc = rope_neox_df(kc, pos_ctx, cfg.head_dim, cfg.rope_theta)
            kvs.append((kc, vc))
        return kvs

    def forward_block_from_kv(
        self,
        ctx_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        anchor_pos: int,
        blk_embs: torch.Tensor,   # [block_size, D]
        ndraft: int = 7,
    ) -> torch.Tensor:
        """
        Run 5-layer bidirectional block diffusion forward for a single anchor at `anchor_pos`
        using precomputed context KVs sliced to `[max(0, anchor_pos - W) : anchor_pos]`.
        Returns final normed hidden states `fn [ndraft, D]` for slots `1..ndraft`.
        """
        cfg = self.cfg
        B_blk = blk_embs.shape[0]
        H = blk_embs
        start_pos = max(0, anchor_pos - cfg.sliding_window)
        pos_blk = torch.arange(anchor_pos, anchor_pos + B_blk, device=H.device, dtype=torch.int64)
        gqa_rep = cfg.num_attention_heads // cfg.num_key_value_heads
        scale = 1.0 / math.sqrt(float(cfg.head_dim))

        for l_idx, layer in enumerate(self.layers):
            kc_full, vc_full = ctx_kvs[l_idx]
            kc = kc_full[:, start_pos:anchor_pos]
            vc = vc_full[:, start_pos:anchor_pos]

            xn = rms_norm_df(H, layer.input_layernorm, cfg.rms_norm_eps, cfg.use_gemma_norm)
            da_pre, da_post = layer.attention_conv.pre_post_dyn(xn)
            xc = df2_dynamic_conv2(xn, da_pre, layer.attention_conv.base_kernel[0], cfg.conv_group_size, None)

            q = layer.self_attn.q_proj(xc).reshape(1, B_blk, cfg.num_attention_heads, cfg.head_dim)
            kb = layer.self_attn.k_proj(xc).reshape(1, B_blk, cfg.num_key_value_heads, cfg.head_dim)
            vb = layer.self_attn.v_proj(xc).reshape(1, B_blk, cfg.num_key_value_heads, cfg.head_dim)
            q = rope_neox_df(rms_norm_df(q, layer.self_attn.q_norm, cfg.rms_norm_eps, cfg.use_gemma_norm),
                             pos_blk, cfg.head_dim, cfg.rope_theta)
            kb = rope_neox_df(rms_norm_df(kb, layer.self_attn.k_norm, cfg.rms_norm_eps, cfg.use_gemma_norm),
                              pos_blk, cfg.head_dim, cfg.rope_theta)

            K_cat = torch.cat([kc, kb], dim=1).repeat_interleave(gqa_rep, dim=2)
            V_cat = torch.cat([vc, vb], dim=1).repeat_interleave(gqa_rep, dim=2)
            ao = F.scaled_dot_product_attention(
                q.transpose(1, 2), K_cat.transpose(1, 2), V_cat.transpose(1, 2),
                is_causal=False, scale=scale,
            ).transpose(1, 2).reshape(B_blk, cfg.num_attention_heads * cfg.head_dim)
            o = layer.self_attn.o_proj(ao)
            H = df2_dynamic_conv2(o, da_post, layer.attention_conv.base_kernel[1], cfg.conv_group_size, H)

            xn = rms_norm_df(H, layer.post_attention_layernorm, cfg.rms_norm_eps, cfg.use_gemma_norm)
            dm_pre, dm_post = layer.mlp_conv.pre_post_dyn(xn)
            xc = df2_dynamic_conv2(xn, dm_pre, layer.mlp_conv.base_kernel[0], cfg.conv_group_size, None)
            m_out = layer.mlp(xc)
            H = df2_dynamic_conv2(m_out, dm_post, layer.mlp_conv.base_kernel[1], cfg.conv_group_size, H)

        return rms_norm_df(H[1:1 + ndraft], self.norm, cfg.rms_norm_eps, cfg.use_gemma_norm)

    def select_draft_tokens(
        self,
        fn: torch.Tensor,             # [ndraft, D]
        logits: torch.Tensor,         # [ndraft, V_eff]
        anchor_tok: int,
        trim_to_full: Optional[torch.Tensor] = None,  # [V_trim] long -> full vocab IDs
    ) -> List[int]:
        """
        Exact sequential rank-256 top-16 CandidateSelector walk.
        When `trim_to_full` is provided, `logits` has shape `[ndraft, V_trim]`, and
        selected indices are mapped losslessly back to full `248,320` token IDs.
        """
        ndraft = fn.shape[0]
        topk = min(self.cfg.selector_top_k, logits.shape[-1])
        u_val, u_idx = torch.topk(logits.float(), k=topk, dim=-1, sorted=True)
        hp = self.candidate_selector.hidden_projection(fn).float()  # [ndraft, R]
        pred_cb = self.candidate_selector.predecessor_codebook
        succ_cb = self.candidate_selector.successor_codebook

        prev_full = int(anchor_tok)
        draft_full: List[int] = []
        for i in range(ndraft):
            cands_local = u_idx[i]
            cands_full = trim_to_full[cands_local] if trim_to_full is not None else cands_local
            vp = pred_cb[prev_full].float() * hp[i]
            s_rows = succ_cb[cands_full].float()
            bi = s_rows @ vp
            sc = u_val[i] + bi
            best_j = int(torch.argmax(sc).item())
            prev_full = int(cands_full[best_j].item())
            draft_full.append(prev_full)
        return draft_full


def backbone_linear_module_names(model: DFlash2DraftNet) -> List[str]:
    """Return the exact 46 backbone 2D linear modules quantized in `Q4DF` (`W4_G64`/`W3_G64`)."""
    names: List[str] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "hidden_projection" not in name:
            w = mod.weight
            if w.ndim == 2 and w.shape[0] % 32 == 0 and w.shape[1] % 64 == 0:
                names.append(name)
    return names


# =============================================================================
# 3. Top-32K Trimmed Draft Vocab Builder (Zero Eval Leakage!)
# =============================================================================

def build_trimmed_vocab_ids(
    full_vocab_size: int,
    trim_size: int,
    *,
    calib_token_counts: Optional[np.ndarray] = None,
    must_include_ids: Sequence[int] = (),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build a lossless bidirectional mapping between `[0..trim_size-1]` and full vocab `[0..V-1]`.
    - If `calib_token_counts` (from calibration-only corpus, NEVER held-out eval!) is supplied,
      ranks tokens by calibration frequency with BPE-ID tie-breaking.
    - Otherwise uses Qwen BPE merge-order prefix `[0..trim_size-1]` (already frequency-ordered
      by BPE merges + full byte/ASCII coverage) plus `must_include_ids`.
    Returns `(trim_to_full [trim_size] int64, full_to_trim [full_vocab_size] int64)` where
    absent IDs map to `-1`.
    """
    assert 0 < trim_size <= full_vocab_size
    pinned: List[int] = []
    seen = set()
    # Always guarantee ASCII / byte base tokens [0..255] + explicit special tokens
    for tid in list(range(min(256, full_vocab_size))) + list(must_include_ids):
        t = int(tid)
        if 0 <= t < full_vocab_size and t not in seen:
            pinned.append(t)
            seen.add(t)

    if calib_token_counts is not None:
        assert len(calib_token_counts) == full_vocab_size
        # Sort descending by count, ascending by token ID (BPE frequency prior!)
        order = np.lexsort((np.arange(full_vocab_size, dtype=np.int64), -calib_token_counts.astype(np.int64)))
        chosen = list(pinned)
        for tid in order.tolist():
            if len(chosen) >= trim_size:
                break
            if tid not in seen:
                chosen.append(tid)
                seen.add(tid)
    else:
        chosen = list(pinned)
        for tid in range(full_vocab_size):
            if len(chosen) >= trim_size:
                break
            if tid not in seen:
                chosen.append(tid)
                seen.add(tid)

    chosen = sorted(chosen[:trim_size])
    trim_to_full = torch.tensor(chosen, dtype=torch.long)
    full_to_trim = torch.full((full_vocab_size,), -1, dtype=torch.long)
    full_to_trim[trim_to_full] = torch.arange(trim_size, dtype=torch.long)
    return trim_to_full, full_to_trim


# =============================================================================
# 4. Exact Harmony FWHT-64 + W4_G64 / W3_G64 (RTN, GPTQ, Clean-Room GSQ)
# =============================================================================

def make_hadamard(n: int, device: torch.device) -> torch.Tensor:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return torch.from_numpy((h / math.sqrt(float(n))).astype(np.float32)).to(device)


def apply_fwht_cols(w: torch.Tensor, block_size: int = FWHT_BLOCK) -> torch.Tensor:
    if block_size <= 0:
        return w
    orig = w.shape
    h = make_hadamard(block_size, w.device)
    return (w.float().reshape(-1, orig[-1] // block_size, block_size) @ h).reshape(orig)


def rotate_gram_fwht(h_mat: torch.Tensor, block_size: int = FWHT_BLOCK) -> torch.Tensor:
    """Compute block-diagonal `R^T H R` for `R = I_g (x) H_64` (symmetric orthogonal)."""
    if block_size <= 0:
        return h_mat.float()
    k = h_mat.shape[0]
    g = k // block_size
    h = make_hadamard(block_size, h_mat.device)
    # Left multiply rows by H, right multiply cols by H
    tmp = (h_mat.float().reshape(g, block_size, k).transpose(1, 2) @ h).transpose(1, 2).reshape(k, k)
    rot = (tmp.reshape(k, g, block_size) @ h).reshape(k, k)
    return 0.5 * (rot + rot.T)


def _fp16_biased_roundtrip(d: torch.Tensor, exp_bias: int = CANONICAL_EXP_BIAS) -> torch.Tensor:
    """Exact Harmony `scale_exp_bias=+7` FP16 scale round-trip (eliminates subnormals!)."""
    sh = math.ldexp(1.0, int(exp_bias))
    inv_sh = math.ldexp(1.0, -int(exp_bias))
    d_shifted = (d.float() * sh).clamp(0.0, 65504.0).to(torch.float16).to(torch.float32)
    return d_shifted * inv_sh


def quant_dequant_midriser_rtn(
    w_rot: torch.Tensor,
    bits: int,
    group_size: int = GROUP_SIZE,
    exp_bias: int = CANONICAL_EXP_BIAS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact Harmony mid-riser `(2q - qmax) * d` RTN quantization (`W4`: qmax=15, `W3`: qmax=7).
    Returns `(w_hat [M, K], q_int [M, G, g], d_q [M, G, 1])`.
    """
    M, K = w_rot.shape
    assert K % group_size == 0
    G = K // group_size
    qmax = float((1 << bits) - 1)
    wg = w_rot.float().reshape(M, G, group_size)
    amax = wg.abs().amax(dim=-1, keepdim=True)
    d = _fp16_biased_roundtrip(amax / qmax, exp_bias=exp_bias)
    inv_2d = torch.where(d > 1e-12, 0.5 / d, torch.zeros_like(d))
    q = torch.round(wg * inv_2d + 0.5 * qmax).clamp(0.0, qmax)
    w_hat = ((2.0 * q - qmax) * d).reshape(M, K)
    return w_hat, q, d


def quant_dequant_midriser_gptq(
    w_rot: torch.Tensor,
    h_rot: torch.Tensor,
    bits: int,
    group_size: int = GROUP_SIZE,
    exp_bias: int = CANONICAL_EXP_BIAS,
    damp_frac: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact Cholesky OBC GPTQ for Harmony mid-riser `W3_G64` / `W4_G64` in rotated space.
    Updates remaining unquantized columns in blocks of `group_size=64`.
    """
    M, K = w_rot.shape
    G = K // group_size
    qmax = float((1 << bits) - 1)
    dev = w_rot.device
    W = w_rot.float().clone()
    H = h_rot.float().clone()
    diag = torch.diagonal(H)
    dead = diag <= 0
    if dead.any():
        H[dead, dead] = 1.0
        W[:, dead] = 0.0
    damp = damp_frac * float(diag.mean().item())
    if damp <= 0.0:
        damp = 1e-4
    H.diagonal().add_(damp)

    # Robust Cholesky inverse (escalate damping if ill-conditioned)
    Hinv = None
    for scale_mult in (1.0, 5.0, 25.0, 100.0):
        try:
            H_try = H.clone()
            if scale_mult > 1.0:
                H_try.diagonal().add_(damp * (scale_mult - 1.0))
            L_chol = torch.linalg.cholesky(H_try)
            Hinv = torch.cholesky_inverse(L_chol)
            Hinv = torch.linalg.cholesky(Hinv, upper=True)
            break
        except RuntimeError:
            continue
    if Hinv is None:
        return quant_dequant_midriser_rtn(w_rot, bits=bits, group_size=group_size, exp_bias=exp_bias)

    Q_all = torch.zeros((M, G, group_size), device=dev, dtype=torch.float32)
    D_all = torch.zeros((M, G, 1), device=dev, dtype=torch.float32)
    W_hat = torch.zeros_like(W)

    for g_idx in range(G):
        c0 = g_idx * group_size
        c1 = c0 + group_size
        W_blk = W[:, c0:c1].clone()
        Hinv_blk = Hinv[c0:c1, c0:c1]

        # Compute group scale from current compensated block
        amax = W_blk.abs().amax(dim=-1, keepdim=True)
        d = _fp16_biased_roundtrip(amax / qmax, exp_bias=exp_bias)  # [M, 1]
        inv_2d = torch.where(d > 1e-12, 0.5 / d, torch.zeros_like(d))
        D_all[:, g_idx, :] = d

        Err = torch.zeros_like(W_blk)
        for j in range(group_size):
            w_col = W_blk[:, j]
            q_col = torch.round(w_col * inv_2d.squeeze(-1) + 0.5 * qmax).clamp(0.0, qmax)
            wh_col = (2.0 * q_col - qmax) * d.squeeze(-1)
            Q_all[:, g_idx, j] = q_col
            W_hat[:, c0 + j] = wh_col
            h_jj = Hinv_blk[j, j].clamp(min=1e-8)
            err_col = (w_col - wh_col) / h_jj
            Err[:, j] = err_col
            if j + 1 < group_size:
                W_blk[:, j + 1:] -= err_col.unsqueeze(1) * Hinv_blk[j, j + 1:].unsqueeze(0)

        if c1 < K:
            W[:, c1:] -= Err @ Hinv[c0:c1, c1:]

    return W_hat, Q_all, D_all


def gram_weighted_mse(w_ref: torch.Tensor, w_hat: torch.Tensor, h_mat: torch.Tensor) -> float:
    """Exact layer-output proxy loss `tr((W_hat - W) H (W_hat - W)^T) / (M * K)`."""
    e = (w_hat.float() - w_ref.float())
    return float(((e @ h_mat.float()) * e).sum().item() / max(float(w_ref.numel()), 1.0))


def _global_h_scale_refit(
    w_rot: torch.Tensor,
    q_int: torch.Tensor,
    d_cur: torch.Tensor,
    h_rot: torch.Tensor,
    bits: int,
    group_size: int = GROUP_SIZE,
    exp_bias: int = CANONICAL_EXP_BIAS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Closed-form correlated group-scale refit `(U^T H U) s = U^T H w` (row-batched),
    accepting each row's refit strictly iff it lowers Gram-weighted MSE.
    """
    M, K = w_rot.shape
    G = K // group_size
    qmax = float((1 << bits) - 1)
    u_int = (2.0 * q_int - qmax)  # [M, G, g]
    H_blk = h_rot.float().reshape(G, group_size, G, group_size)
    # Build per-row [G, G] system A_{g1, g2} = u_{g1}^T H_{g1,g2} u_{g2}, b_{g1} = u_{g1}^T (H w)_{g1}
    HW = (w_rot.float() @ h_rot.float()).reshape(M, G, group_size)
    b_vec = (u_int * HW).sum(dim=-1)  # [M, G]

    # Process in row chunks to keep VRAM bounded on large matrices (e.g. 6144x2048)
    d_new = d_cur.clone()
    w_hat_out = (u_int * d_cur).reshape(M, K)
    chunk = 256
    eye_g = torch.eye(G, device=w_rot.device, dtype=torch.float32).unsqueeze(0)
    for r0 in range(0, M, chunk):
        r1 = min(M, r0 + chunk)
        uc = u_int[r0:r1]  # [C, G, g]
        # [C, G, g] x [G, g, G, g] -> [C, G, G, g] -> [C, G, G]
        hu = torch.einsum("cga,gahb->cghb", uc, H_blk)
        A = torch.einsum("cghb,chb->cgh", hu, uc)
        tr_reg = (A.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp(min=1e-6) * 1e-4).unsqueeze(-1)
        A_reg = A + tr_reg * eye_g
        try:
            s_sol = torch.linalg.solve(A_reg, b_vec[r0:r1].unsqueeze(-1)).squeeze(-1)  # [C, G]
        except RuntimeError:
            continue
        s_sol = _fp16_biased_roundtrip(s_sol.clamp(min=0.0), exp_bias=exp_bias).unsqueeze(-1)
        wh_old = (uc * d_cur[r0:r1]).reshape(r1 - r0, K)
        wh_new = (uc * s_sol).reshape(r1 - r0, K)
        e_old = wh_old - w_rot[r0:r1]
        e_new = wh_new - w_rot[r0:r1]
        l_old = ((e_old @ h_rot) * e_old).sum(dim=-1)
        l_new = ((e_new @ h_rot) * e_new).sum(dim=-1)
        better = l_new < l_old
        if better.any():
            d_new[r0:r1] = torch.where(better.view(-1, 1, 1), s_sol, d_cur[r0:r1])
            w_hat_out[r0:r1] = torch.where(better.view(-1, 1), wh_new, wh_old)
    return w_hat_out, d_new


def quant_dequant_gsq_w3_g64(
    w_rot: torch.Tensor,
    h_rot: torch.Tensor,
    *,
    bits: int = 3,
    group_size: int = GROUP_SIZE,
    exp_bias: int = CANONICAL_EXP_BIAS,
    steps: int = 80,
    lr_alpha: float = 0.25,
    lr_scale: float = 0.03,
    tau_start: float = 1.0,
    tau_end: float = 0.1,
    row_chunk: int = 1024,
    seed: int = 20261213,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    Clean-room `GSQ` (`arXiv:2604.18556`, Apache-2.0) Gumbel-Softmax discrete coordinate
    refinement for Harmony `W3_G64` (`FWHT-64`, `q in {0..7}`).

    Warm-starts from Cholesky GPTQ, jointly optimizes per-weight categorical logits `alpha`
    and group-64 scales via annealed Gumbel-Softmax STE minimizing exact Gram-weighted MSE
    `tr(E H_rot E^T)`, followed by closed-form `globalH` scale refit and a strict per-row
    monotonicity guard (`loss_after <= loss_before` mathematically guaranteed!).
    """
    M, K = w_rot.shape
    G = K // group_size
    n_levels = 1 << bits
    qmax = float(n_levels - 1)
    dev = w_rot.device
    levels = torch.arange(n_levels, device=dev, dtype=torch.float32) * 2.0 - qmax  # [-7,-5,-3,-1,1,3,5,7]

    # Step 1: GPTQ warm-start
    w_gptq, q_gptq, d_gptq = quant_dequant_midriser_gptq(
        w_rot, h_rot, bits=bits, group_size=group_size, exp_bias=exp_bias
    )
    loss_before = gram_weighted_mse(w_rot, w_gptq, h_rot)

    w_best_all = w_gptq.clone()
    q_best_all = q_gptq.clone()
    d_best_all = d_gptq.clone()

    h_f = h_rot.float()
    # Normalize H for stable Adam step scale across layers
    h_scale = float(torch.diagonal(h_f).mean().item())
    h_norm = h_f / max(h_scale, 1e-8)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # Process rows in chunks so alpha [C, G, 64, 8] stays tiny in VRAM (< 80 MB even for 6144x2048!)
    for r0 in range(0, M, row_chunk):
        r1 = min(M, r0 + row_chunk)
        C = r1 - r0
        wc = w_rot[r0:r1].float()
        qc0 = q_gptq[r0:r1].long()   # [C, G, g]
        dc0 = d_gptq[r0:r1].float()  # [C, G, 1]

        # Initialize categorical logits sharply around GPTQ discrete codes
        alpha = torch.zeros((C, G, group_size, n_levels), device=dev, dtype=torch.float32)
        alpha.scatter_(-1, qc0.unsqueeze(-1), 3.0)
        alpha.requires_grad_(True)
        log_d = torch.log(dc0.clamp(min=1e-7)).clone().detach().requires_grad_(True)

        opt = torch.optim.Adam([
            {"params": [alpha], "lr": lr_alpha},
            {"params": [log_d], "lr": lr_scale},
        ])

        best_q = qc0.float().clone()
        best_d = dc0.clone()
        best_wh = w_gptq[r0:r1].clone()
        e0 = best_wh - wc
        best_row_loss = ((e0 @ h_f) * e0).sum(dim=-1)  # [C]

        for st in range(steps):
            frac = float(st) / float(max(1, steps - 1))
            tau = tau_start * ((tau_end / tau_start) ** frac)
            # Anneal Gumbel noise down to 0 in final 25% for deterministic convergence
            noise_amp = max(0.0, 1.0 - frac / 0.75) * 0.25
            if noise_amp > 0.0:
                u = torch.rand(alpha.shape, generator=gen, device=dev).clamp(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u)) * noise_amp
                logits_step = (alpha + gumbel) / tau
            else:
                logits_step = alpha / tau

            p_soft = F.softmax(logits_step, dim=-1)
            hard_idx = logits_step.argmax(dim=-1)
            p_hard = F.one_hot(hard_idx, num_classes=n_levels).to(torch.float32)
            p_ste = p_hard - p_soft.detach() + p_soft  # Straight-Through Estimator

            d_cur = torch.exp(log_d)
            w_hat_c = ((p_ste @ levels) * d_cur).reshape(C, K)
            err = w_hat_c - wc
            loss = ((err @ h_norm) * err).sum() / float(C * K)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            # Periodically evaluate exact FP16-scale hard candidate & keep row-wise best!
            if (st + 1) % max(1, steps // 8) == 0 or st == steps - 1:
                with torch.no_grad():
                    q_cand = alpha.argmax(dim=-1).float()
                    d_cand = _fp16_biased_roundtrip(torch.exp(log_d), exp_bias=exp_bias)
                    wh_cand = ((2.0 * q_cand - qmax) * d_cand).reshape(C, K)
                    ec = wh_cand - wc
                    rl = ((ec @ h_f) * ec).sum(dim=-1)
                    imp = rl < best_row_loss
                    if imp.any():
                        best_row_loss = torch.where(imp, rl, best_row_loss)
                        best_q = torch.where(imp.view(C, 1, 1), q_cand, best_q)
                        best_d = torch.where(imp.view(C, 1, 1), d_cand, best_d)
                        best_wh = torch.where(imp.view(C, 1), wh_cand, best_wh)

        w_best_all[r0:r1] = best_wh
        q_best_all[r0:r1] = best_q
        d_best_all[r0:r1] = best_d

    # Step 3: Closed-form correlated globalH scale refit (strictly row-monotonic!)
    w_refit, d_refit = _global_h_scale_refit(
        w_rot, q_best_all, d_best_all, h_f, bits=bits, group_size=group_size, exp_bias=exp_bias
    )
    loss_after = gram_weighted_mse(w_rot, w_refit, h_f)
    if loss_after > loss_before:
        w_refit, q_best_all, d_refit = w_gptq, q_gptq, d_gptq
        loss_after = loss_before

    stats = {
        "loss_before_gptq": loss_before,
        "loss_after_gsq": loss_after,
        "rel_reduction_pct": round(100.0 * (loss_before - loss_after) / max(loss_before, 1e-30), 3),
    }
    return w_refit, q_best_all, d_refit, stats


def collect_drafter_activation_grams(
    model: DFlash2DraftNet,
    taps_list: Sequence[torch.Tensor],
    anchor_list: Sequence[List[Tuple[int, int]]],
    embed_fn: Callable[[List[int]], torch.Tensor],
    *,
    max_anchors_per_seq: int = 12,
) -> Dict[str, torch.Tensor]:
    """
    Collect real activation Gram matrices `H = X^T X` for every quantizable 2D linear
    layer in `DFlash2DraftNet` by forwarding real `AlphaCentauri` taps through the model.
    """
    target_names = set(backbone_linear_module_names(model))
    grams: Dict[str, torch.Tensor] = {}
    hooks = []

    def _make_hook(mname: str):
        def _pre_hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            g = x.T @ x
            if mname not in grams:
                grams[mname] = g
            else:
                grams[mname].add_(g)
        return _pre_hook

    for name, mod in model.named_modules():
        if name in target_names:
            hooks.append(mod.register_forward_pre_hook(_make_hook(name)))

    cfg = model.cfg
    try:
        model.eval()
        with torch.no_grad():
            for ctx_taps, anchors in zip(taps_list, anchor_list):
                kvs = model.precompute_ctx_kv(ctx_taps)
                for pos, anchor_tok in anchors[:max_anchors_per_seq]:
                    blk_toks = [anchor_tok] + [cfg.mask_token_id] * (cfg.block_size - 1)
                    blk_embs = embed_fn(blk_toks)
                    _ = model.forward_block_from_kv(kvs, pos, blk_embs, ndraft=cfg.block_size - 1)
    finally:
        for h in hooks:
            h.remove()
    return grams


def quantize_drafter_clone(
    base_model: DFlash2DraftNet,
    method: str,
    grams: Optional[Dict[str, torch.Tensor]] = None,
    *,
    gsq_steps: int = 80,
) -> Tuple[DFlash2DraftNet, Dict[str, Any]]:
    """
    Clone `base_model` and quantize all 46 backbone 2D linear layers using:
      - `w4_g64_rtn`: Harmony W4_G64 FWHT-64 RTN (matches `tools/pack_dflash2_hvx.py`)
      - `w3_g64_rtn`: Harmony W3_G64 FWHT-64 RTN
      - `w3_g64_gptq`: Harmony W3_G64 FWHT-64 Cholesky GPTQ (real activation Grams)
      - `w3_g64_gsq`: Clean-room GSQ Gumbel-Softmax W3_G64 refinement + globalH refit
    Also quantizes `CandidateSelector` codebooks to exact Harmony `Q8_G64` (`exp_bias=+7`).
    """
    qmodel = copy.deepcopy(base_model)
    target_names = backbone_linear_module_names(qmodel)
    sqnrs: List[float] = []
    gsq_gains: List[float] = []
    t0 = time.perf_counter()

    with torch.no_grad():
        for name, mod in qmodel.named_modules():
            if name not in target_names:
                continue
            w_orig = mod.weight.data.float()
            w_rot = apply_fwht_cols(w_orig, FWHT_BLOCK)
            if method == "w4_g64_rtn":
                w_hat_rot, _, _ = quant_dequant_midriser_rtn(w_rot, bits=4)
            elif method == "w3_g64_rtn":
                w_hat_rot, _, _ = quant_dequant_midriser_rtn(w_rot, bits=3)
            elif method == "w3_g64_gptq":
                assert grams is not None and name in grams, f"Missing Gram for {name}"
                h_rot = rotate_gram_fwht(grams[name], FWHT_BLOCK)
                w_hat_rot, _, _ = quant_dequant_midriser_gptq(w_rot, h_rot, bits=3)
            elif method == "w3_g64_gsq":
                assert grams is not None and name in grams, f"Missing Gram for {name}"
                h_rot = rotate_gram_fwht(grams[name], FWHT_BLOCK)
                with torch.enable_grad():
                    w_hat_rot, _, _, gstat = quant_dequant_gsq_w3_g64(
                        w_rot, h_rot, bits=3, steps=gsq_steps
                    )
                gsq_gains.append(gstat["rel_reduction_pct"])
            else:
                raise ValueError(f"Unknown quant method: {method}")

            w_dq = apply_fwht_cols(w_hat_rot, FWHT_BLOCK)  # H is symmetric orthogonal
            sig = float(w_orig.pow(2).sum().item())
            nse = float((w_orig - w_dq).pow(2).sum().item())
            sqnrs.append(10.0 * math.log10((sig + 1e-30) / (nse + 1e-30)))
            mod.weight.data.copy_(w_dq.to(mod.weight.dtype))

        # Quantize CandidateSelector codebooks to Q8_G64 (exact match to pack_dflash2_hvx.py)
        for cb_attr in ("predecessor_codebook", "successor_codebook"):
            cb = getattr(qmodel.candidate_selector, cb_attr)
            if cb.shape[1] % GROUP_SIZE == 0:
                M, K = cb.shape
                G = K // GROUP_SIZE
                cg = cb.data.float().reshape(M, G, GROUP_SIZE)
                amax = cg.abs().amax(dim=-1, keepdim=True)
                d = _fp16_biased_roundtrip(amax / 127.0, exp_bias=CANONICAL_EXP_BIAS)
                inv_d = torch.where(d > 1e-12, 1.0 / d, torch.zeros_like(d))
                q = torch.round(cg * inv_d).clamp(-127.0, 127.0)
                cb.data.copy_((q * d).reshape(M, K).to(cb.dtype))

    info: Dict[str, Any] = {
        "method": method,
        "n_linear_quantized": len(sqnrs),
        "sqnr_min_db": round(min(sqnrs), 3) if sqnrs else 0.0,
        "sqnr_mean_db": round(sum(sqnrs) / len(sqnrs), 3) if sqnrs else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    if gsq_gains:
        info["gsq_mean_mse_reduction_vs_gptq_pct"] = round(sum(gsq_gains) / len(gsq_gains), 3)
        info["gsq_min_mse_reduction_pct"] = round(min(gsq_gains), 3)
    return qmodel, info


def estimate_packed_q4d_mib(
    cfg: DFlash2Config,
    backbone_bits: int,
    draft_vocab_size: int,
    *,
    include_draft_lm_head_w4: bool = True,
) -> Dict[str, float]:
    """Exact Q4DF / V5 packed byte accounting (MiB) for BF16, W4_G64, and W3_G64 + 32K vocab."""
    # Exact 46 linear backbone params: fc(2048*10240) + 5*(2*512*2048 + 2*2048*2048 + 2*256*2048 + 3*6144*2048)
    bb_params = (cfg.num_taps * cfg.hidden_size) * cfg.hidden_size + cfg.num_hidden_layers * (
        2 * (4 * (cfg.hidden_size // cfg.conv_group_size)) * cfg.hidden_size
        + 2 * (cfg.num_attention_heads * cfg.head_dim) * cfg.hidden_size
        + 2 * (cfg.num_key_value_heads * cfg.head_dim) * cfg.hidden_size
        + 3 * cfg.intermediate_size * cfg.hidden_size
    )
    f32_misc_params = (
        cfg.hidden_size * 2  # hidden_norm, norm
        + cfg.selector_rank * cfg.hidden_size  # hidden_projection
        + cfg.num_hidden_layers * (
            2 * cfg.hidden_size + 2 * cfg.head_dim + 2 * 4 * cfg.hidden_size
        )
    )
    bpe_bb = {16: 2.0, 4: 17.0 / 32.0, 3: 13.0 / 32.0}[backbone_bits]
    bb_mib = (bb_params * bpe_bb) / (1024.0 ** 2)
    f32_mib = (f32_misc_params * 4.0) / (1024.0 ** 2)
    # Q8_G64 codebooks (33/32 B/elem): 2 x [draft_vocab_size, selector_rank]
    cb_q8_mib = (2.0 * draft_vocab_size * cfg.selector_rank * (33.0 / 32.0)) / (1024.0 ** 2)
    lm_w4_mib = (
        (draft_vocab_size * cfg.hidden_size * (17.0 / 32.0)) / (1024.0 ** 2)
        if include_draft_lm_head_w4 else 0.0
    )
    return {
        "backbone_mib": round(bb_mib, 2),
        "f32_norms_conv_proj_mib": round(f32_mib, 2),
        "codebooks_q8_mib": round(cb_q8_mib, 2),
        "draft_lm_head_w4_mib": round(lm_w4_mib, 2),
        "q4d_without_lm_head_mib": round(bb_mib + f32_mib + cb_q8_mib, 2),
        "total_v5_resident_mib": round(bb_mib + f32_mib + cb_q8_mib + lm_w4_mib, 2),
    }


# =============================================================================
# 5. Exact Speculative Acceptance Evaluation (`s1`, `s1..s3`, `AL(K=4)`, `AL(K=8)`)
# =============================================================================

def acceptance_len_exact(draft_toks: Sequence[int], target_next: Sequence[int], max_draft: int) -> int:
    """Standard greedy speculative acceptance length in `[1, max_draft + 1]` (+1 bonus token)."""
    k = 0
    for d, t in zip(draft_toks[:max_draft], target_next[:max_draft]):
        if int(d) == int(t):
            k += 1
        else:
            break
    return 1 + k


def evaluate_drafter_on_taps(
    model: DFlash2DraftNet,
    taps_list: Sequence[torch.Tensor],
    input_ids_list: Sequence[torch.Tensor],
    target_greedy_list: Sequence[torch.Tensor],
    domains: Sequence[str],
    embed_fn: Callable[[List[int]], torch.Tensor],
    lm_head_w: torch.Tensor,                      # [V_full, D]
    *,
    trim_to_full: Optional[torch.Tensor] = None,  # [V_trim] or None for full vocab
    anchor_stride: int = 32,
    anchor_min_pos: int = 32,
    max_anchors_per_seq: int = 24,
    ref_logits_cache: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
    record_ref_logits: bool = False,
) -> Tuple[Dict[str, Any], Optional[Dict[Tuple[int, int], torch.Tensor]]]:
    """
    Evaluate exact `s1`, `s1..s3`, `AL(K=4)` (`draft_n=3`), `AL(K=8)` (`draft_n=7`),
    per-domain metrics, and (optionally) logit cosine / KLD against BF16 reference.
    """
    cfg = model.cfg
    ndraft_max = cfg.block_size - 1  # 7 (or smaller in mini unit test)
    ndraft_k4 = min(3, ndraft_max)
    dev = next(model.parameters()).device

    if trim_to_full is not None:
        t2f_dev = trim_to_full.to(dev)
        lm_eff = lm_head_w.index_select(0, t2f_dev.to(lm_head_w.device)).to(dev, dtype=torch.float32)
    else:
        t2f_dev = None
        lm_eff = lm_head_w.to(dev, dtype=torch.float32) if lm_head_w.numel() <= 64_000_000 else None

    def _lm_proj(fn: torch.Tensor) -> torch.Tensor:
        if lm_eff is not None:
            return F.linear(fn.float(), lm_eff)
        # Chunked exact projection for 248K full vocab if keeping VRAM ultra-low
        V = lm_head_w.shape[0]
        out = torch.empty((fn.shape[0], V), dtype=torch.float32, device=dev)
        for r0 in range(0, V, 32768):
            r1 = min(V, r0 + 32768)
            wg = lm_head_w[r0:r1].to(dev, dtype=torch.float32)
            out[:, r0:r1] = F.linear(fn.float(), wg)
        return out

    all_al4: List[int] = []
    all_al8: List[int] = []
    slot_hits = [[] for _ in range(ndraft_max)]
    by_dom: Dict[str, Dict[str, List[float]]] = {}
    cov_hits = 0
    cov_total = 0
    cos_vals: List[float] = []
    kld_vals: List[float] = []
    out_ref_logits: Optional[Dict[Tuple[int, int], torch.Tensor]] = {} if record_ref_logits else None

    if trim_to_full is not None:
        in_trim_mask = torch.zeros(cfg.vocab_size, dtype=torch.bool)
        in_trim_mask[trim_to_full.cpu()] = True
    else:
        in_trim_mask = None

    model.eval()
    with torch.no_grad():
        for seq_i, (ctx_taps, inp_ids, tgt_gr, dom) in enumerate(
            zip(taps_list, input_ids_list, target_greedy_list, domains)
        ):
            S = int(inp_ids.shape[0])
            start = min(anchor_min_pos, max(4, S // 4))
            anchors = list(range(start, S - ndraft_max - 1, anchor_stride))[:max_anchors_per_seq]
            if not anchors:
                continue
            kvs = model.precompute_ctx_kv(ctx_taps.to(dev))
            dom_rec = by_dom.setdefault(dom, {"al4": [], "al8": [], "s1": []})

            for pos in anchors:
                anchor_tok = int(inp_ids[pos].item())
                blk_toks = [anchor_tok] + [cfg.mask_token_id] * (cfg.block_size - 1)
                blk_embs = embed_fn(blk_toks).to(dev)
                fn = model.forward_block_from_kv(kvs, pos, blk_embs, ndraft=ndraft_max)
                logits = _lm_proj(fn)  # [ndraft_max, V_eff]
                draft_toks = model.select_draft_tokens(fn, logits, anchor_tok, trim_to_full=t2f_dev)

                # Quantized target greedy tokens for slots 1..ndraft_max start at `tgt_gr[pos]`
                # (because `tgt_gr[pos]` is the target's greedy prediction given `inp_ids[:pos+1]`).
                tgt_slice = tgt_gr[pos:pos + ndraft_max].tolist()
                al4 = acceptance_len_exact(draft_toks, tgt_slice, max_draft=ndraft_k4)
                al8 = acceptance_len_exact(draft_toks, tgt_slice, max_draft=ndraft_max)
                all_al4.append(al4)
                all_al8.append(al8)
                dom_rec["al4"].append(float(al4))
                dom_rec["al8"].append(float(al8))
                dom_rec["s1"].append(1.0 if int(draft_toks[0]) == int(tgt_slice[0]) else 0.0)
                for si in range(ndraft_max):
                    slot_hits[si].append(1.0 if int(draft_toks[si]) == int(tgt_slice[si]) else 0.0)

                if in_trim_mask is not None:
                    for t_id in tgt_slice[:ndraft_k4]:
                        cov_total += 1
                        if 0 <= int(t_id) < cfg.vocab_size and bool(in_trim_mask[int(t_id)]):
                            cov_hits += 1

                if record_ref_logits and out_ref_logits is not None and trim_to_full is None:
                    # Keep compact top-64 logit sketch on CPU for fast cos/KLD if full vocab is huge
                    if logits.shape[-1] <= 4096:
                        out_ref_logits[(seq_i, pos)] = logits[:ndraft_k4].cpu()
                    else:
                        v64, i64 = torch.topk(logits[:ndraft_k4], k=64, dim=-1)
                        out_ref_logits[(seq_i, pos)] = (v64.cpu(), i64.cpu())
                elif ref_logits_cache is not None and (seq_i, pos) in ref_logits_cache and trim_to_full is None:
                    ref_item = ref_logits_cache[(seq_i, pos)]
                    if isinstance(ref_item, tuple):
                        v_r, idx_r = ref_item
                        v_r = v_r.to(dev)
                        v_q = logits[:ndraft_k4].gather(-1, idx_r.to(dev))
                        cos_vals.append(float(F.cosine_similarity(v_r, v_q, dim=-1).mean().item()))
                        lpr = F.log_softmax(v_r, dim=-1)
                        lpq = F.log_softmax(v_q, dim=-1)
                        kld_vals.append(float((torch.exp(lpr) * (lpr - lpq)).sum(dim=-1).clamp(min=0.0).mean().item()))
                    else:
                        lr = ref_item.to(dev)
                        lq = logits[:ndraft_k4]
                        cos_vals.append(float(F.cosine_similarity(lr, lq, dim=-1).mean().item()))
                        lpr = F.log_softmax(lr, dim=-1)
                        lpq = F.log_softmax(lq, dim=-1)
                        kld_vals.append(float((torch.exp(lpr) * (lpr - lpq)).sum(dim=-1).clamp(min=0.0).mean().item()))

    per_slot_pct = [round(100.0 * float(np.mean(h)), 2) if h else 0.0 for h in slot_hits]
    per_domain_summary = {
        d: {
            "n_blocks": len(v["al4"]),
            "s1_pct": round(100.0 * float(np.mean(v["s1"])), 2),
            "al_k4": round(float(np.mean(v["al4"])), 4),
            "al_k8": round(float(np.mean(v["al8"])), 4),
        }
        for d, v in sorted(by_dom.items())
    }
    res: Dict[str, Any] = {
        "n_blocks": len(all_al4),
        "vocab_size_eff": int(trim_to_full.numel()) if trim_to_full is not None else cfg.vocab_size,
        "s1_pct": per_slot_pct[0] if per_slot_pct else 0.0,
        "per_slot_accept_pct": per_slot_pct,
        "al_k4": round(float(np.mean(all_al4)), 4) if all_al4 else 0.0,
        "al_k8": round(float(np.mean(all_al8)), 4) if all_al8 else 0.0,
        "per_domain": per_domain_summary,
    }
    if cov_total > 0:
        res["vocab_target_coverage_pct"] = round(100.0 * cov_hits / cov_total, 2)
    if cos_vals:
        res["logit_cos_mean"] = round(float(np.mean(cos_vals)), 6)
        res["logit_kld_mean"] = round(float(np.mean(kld_vals)), 5)
    return res, out_ref_logits


# =============================================================================
# 6. Decoupled OceanZ WiSE-FT (`lambda_bb=0.74`, `lambda_sel=1.0`)
# =============================================================================

def is_selector_key(param_name: str) -> bool:
    return param_name.startswith("candidate_selector.")


def apply_decoupled_wise_ft(
    init_state: Dict[str, torch.Tensor],
    ft_state: Dict[str, torch.Tensor],
    *,
    lambda_bb: float = 0.74,
    lambda_sel: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """
    Exact decoupled `OceanZ` WiSE-FT weight-space interpolation:
      - Backbone (`fc`, `hidden_norm`, `layers.*`, `norm`): `(1 - lambda_bb) * w0 + lambda_bb * w_ft`
      - `CandidateSelector` (`candidate_selector.*`):       `(1 - lambda_sel) * w0 + lambda_sel * w_ft`
    """
    blended: Dict[str, torch.Tensor] = {}
    for k, w0 in init_state.items():
        w1 = ft_state[k].to(device=w0.device, dtype=torch.float32)
        lam = float(lambda_sel) if is_selector_key(k) else float(lambda_bb)
        if lam == 0.0:
            blended[k] = w0.clone()
        elif lam == 1.0:
            blended[k] = w1.to(w0.dtype).clone()
        else:
            blended[k] = ((1.0 - lam) * w0.float() + lam * w1).to(w0.dtype)
    return blended


def train_wise_ft_on_taps(
    model: DFlash2DraftNet,
    train_indices: Sequence[int],
    taps_list: Sequence[torch.Tensor],
    input_ids_list: Sequence[torch.Tensor],
    target_greedy_list: Sequence[torch.Tensor],
    target_top_ids_list: Optional[Sequence[torch.Tensor]],
    target_top_logits_list: Optional[Sequence[torch.Tensor]],
    embed_fn: Callable[[List[int]], torch.Tensor],
    lm_head_w: torch.Tensor,
    *,
    epochs: int = 2,
    lr_bb: float = 1.5e-5,
    lr_sel: float = 1.5e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    kl_weight: float = 0.5,
    sel_weight: float = 0.5,
    ndraft_train: int = 3,
    anchors_per_seq: int = 16,
    anchor_stride: int = 24,
    seed: int = 20261213,
) -> Dict[str, Any]:
    """
    Train `DFlash2DraftNet` backbone + `CandidateSelector` directly on cached real
    `AlphaCentauri` quantized taps & quantized target greedy/top-16 distributions.
    """
    cfg = model.cfg
    dev = next(model.parameters()).device
    lm_w_dev = lm_head_w.to(dev, dtype=torch.float32)
    ndraft = min(ndraft_train, cfg.block_size - 1)
    # Decay slot weights gently so s1 (highest leverage for K=4 AL!) receives strongest signal
    slot_w = torch.tensor([0.82 ** i for i in range(ndraft)], device=dev, dtype=torch.float32)
    slot_w = slot_w / slot_w.sum()

    bb_params = [p for n, p in model.named_parameters() if not is_selector_key(n)]
    sel_params = [p for n, p in model.named_parameters() if is_selector_key(n)]
    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": lr_bb, "weight_decay": weight_decay},
            {"params": sel_params, "lr": lr_sel, "weight_decay": 0.0},
        ]
    )

    total_steps = max(1, epochs * len(train_indices))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=min(lr_bb, lr_sel) * 0.1)
    rng = np.random.default_rng(seed)

    loss_history: List[float] = []
    t0 = time.perf_counter()
    model.train()

    for ep in range(epochs):
        order = list(train_indices)
        rng.shuffle(order)
        for seq_i in order:
            ctx_taps = taps_list[seq_i].to(dev)
            inp_ids = input_ids_list[seq_i]
            tgt_gr = target_greedy_list[seq_i]
            S = int(inp_ids.shape[0])
            min_p = min(32, max(4, S // 4))
            all_pos = list(range(min_p, S - ndraft - 1, max(4, anchor_stride)))
            if not all_pos:
                continue
            if len(all_pos) > anchors_per_seq:
                chosen_idx = rng.choice(len(all_pos), size=anchors_per_seq, replace=False)
                anchors = [all_pos[int(i)] for i in sorted(chosen_idx)]
            else:
                anchors = all_pos

            opt.zero_grad(set_to_none=True)
            kvs = model.precompute_ctx_kv(ctx_taps)
            seq_loss = torch.zeros((), device=dev, dtype=torch.float32)
            n_used = 0

            for pos in anchors:
                anchor_tok = int(inp_ids[pos].item())
                blk_toks = [anchor_tok] + [cfg.mask_token_id] * (cfg.block_size - 1)
                blk_embs = embed_fn(blk_toks).to(dev)
                fn = model.forward_block_from_kv(kvs, pos, blk_embs, ndraft=ndraft)  # [ndraft, D]
                logits = F.linear(fn.float(), lm_w_dev)  # [ndraft, V]
                log_p = F.log_softmax(logits, dim=-1)

                tgt_toks = tgt_gr[pos:pos + ndraft].to(dev, dtype=torch.long)
                ce_per_slot = F.nll_loss(log_p, tgt_toks, reduction="none")  # [ndraft]
                loss_uni = (ce_per_slot * slot_w).sum()

                # Soft top-16 KL against cached quantized target distribution when available
                loss_kl = torch.zeros((), device=dev, dtype=torch.float32)
                if (
                    kl_weight > 0.0
                    and target_top_ids_list is not None
                    and target_top_logits_list is not None
                ):
                    t_ids = target_top_ids_list[seq_i][pos:pos + ndraft].to(dev, dtype=torch.long)
                    t_lgs = target_top_logits_list[seq_i][pos:pos + ndraft].to(dev, dtype=torch.float32)
                    p_tgt = F.softmax(t_lgs, dim=-1)
                    lp_s_sub = log_p.gather(-1, t_ids)
                    lp_t_sub = F.log_softmax(t_lgs, dim=-1)
                    kl_slot = (p_tgt * (lp_t_sub - lp_s_sub)).sum(dim=-1).clamp(min=0.0)
                    loss_kl = (kl_slot * slot_w).sum()

                # CandidateSelector conditional bigram CE over top-16 unigram candidates
                loss_sel = torch.zeros((), device=dev, dtype=torch.float32)
                if sel_weight > 0.0:
                    topk = min(cfg.selector_top_k, logits.shape[-1])
                    u_val, u_idx = torch.topk(logits.detach(), k=topk, dim=-1, sorted=True)
                    hp = model.candidate_selector.hidden_projection(fn).float()  # [ndraft, R]
                    pred_cb = model.candidate_selector.predecessor_codebook
                    succ_cb = model.candidate_selector.successor_codebook
                    sel_terms = []
                    prev_tok = anchor_tok
                    for si in range(ndraft):
                        y_true = int(tgt_toks[si].item())
                        cands = u_idx[si]
                        hits = (cands == y_true).nonzero(as_tuple=False)
                        if hits.numel() > 0:
                            lbl = hits[0, 0]
                            vp = pred_cb[prev_tok].float() * hp[si]
                            s_rows = succ_cb[cands].float()
                            sc = u_val[si] + (s_rows @ vp)
                            sel_terms.append(F.cross_entropy(sc.unsqueeze(0), lbl.unsqueeze(0)) * slot_w[si])
                        prev_tok = y_true
                    if sel_terms:
                        loss_sel = torch.stack(sel_terms).sum()

                blk_loss = loss_uni + kl_weight * loss_kl + sel_weight * loss_sel
                seq_loss = seq_loss + blk_loss
                n_used += 1

            if n_used == 0:
                continue
            avg_loss = seq_loss / float(n_used)
            avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()
            loss_history.append(float(avg_loss.item()))

    return {
        "epochs": epochs,
        "steps": len(loss_history),
        "loss_first": round(loss_history[0], 5) if loss_history else 0.0,
        "loss_last": round(loss_history[-1], 5) if loss_history else 0.0,
        "loss_min": round(min(loss_history), 5) if loss_history else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 7. Real AlphaCentauri Trunk Tap Capture (Colab G4 Streaming Hook)
# =============================================================================

def _classify_domain_from_meta(meta_entry: Any, idx: int) -> str:
    s = str(meta_entry).lower()
    if any(k in s for k in ("code", "python", "cpp", "rust", "github", "swe", "humaneval")):
        return "code"
    if any(k in s for k in ("math", "gsm", "aime", "proof", "theorem", "calc")):
        return "math"
    if any(k in s for k in ("tool", "agent", "json", "func", "mcp", "bash", "shell")):
        return "agentic"
    if any(k in s for k in ("wiki", "prose", "book", "news", "chat", "essay", "story")):
        return "prose"
    fallback = ("code", "math", "agentic", "prose")
    return fallback[idx % len(fallback)]


def _open_hx_file(fitq_model_dir: Path, device: torch.device):
    """Compat loader across `fitq` v1.0.4 branches (`fitq.format.reader` / `fitq.format.container`)."""
    dev_str = str(device)
    try:
        from fitq.format.reader import HxFile  # type: ignore[import-not-found]
        return HxFile(str(fitq_model_dir), device=dev_str)
    except ImportError:
        from fitq.format.container import HxFile, resolve_weights_path  # type: ignore[import-not-found]
        return HxFile(str(resolve_weights_path(str(fitq_model_dir))), device=dev_str)


def attach_block_input_tap_hook(
    layer: nn.Module,
    captured_chunks: List[torch.Tensor],
    *,
    store_dtype: torch.dtype = torch.bfloat16,
    hidden_dim: int = 2048,
):
    """
    Attach a forward pre-hook capturing the exact post-`attn_hyper_connection` `block_input`
    (`[B, S, hidden_dim]`) entering the attention block (`linear_attn.in_proj_qkv` on GDN layers
    `[20,24,28,32,36]`, `self_attn.q_proj` on QSA layers, falling back to `linear_attn`/`self_attn`).
    """
    target_mod: Optional[nn.Module] = None
    la = getattr(layer, "linear_attn", None)
    sa = getattr(layer, "self_attn", None)
    if la is not None:
        target_mod = getattr(la, "in_proj_qkv", None) or la
    elif sa is not None:
        target_mod = getattr(sa, "q_proj", None) or sa
    if target_mod is None:
        raise AttributeError("Layer has neither linear_attn nor self_attn for block_input tap capture")

    def _cap_pre_hook(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        x_blk = args[0] if len(args) > 0 else kwargs["hidden_states"]
        t = x_blk.detach().to(device="cpu", dtype=store_dtype)
        if t.shape[-1] != hidden_dim:
            raise ValueError(f"Expected block_input last dim {hidden_dim}, got {tuple(t.shape)}")
        captured_chunks.append(t)

    return target_mod.register_forward_pre_hook(_cap_pre_hook, with_kwargs=True)


def extract_block_input_taps_from_fitq_trunk(
    fitq_repo_dir: Path,
    model_dir: Path,
    fitq_model_dir: Path,
    *,
    n_rows: int = 16,
    seq_len: int = 1024,
    batch_size: int = 2,
    activation: str = "a8",
    tokens_pt: Optional[Path] = None,
    device: str = "cuda:0",
    top_k_save: int = 16,
) -> Dict[str, Any]:
    """
    Stream the real quantized `AlphaCentauri` `Qwen4-35B-A3B` trunk 1 layer at a time via
    `fitq.convert.arch.load_arch` + `HxFile` + `_apply_hx_layer(..., activation=a8)`,
    hooking `block_input` (pre-attention input `[B, S, 2048]`) at layers `[20, 24, 28, 32, 36]`,
    and computing exact quantized target greedy tokens & top-16 logits.
    """
    repo_s = str(fitq_repo_dir.resolve())
    if repo_s not in sys.path:
        sys.path.insert(0, repo_s)

    from fitq.convert.arch import load_arch  # type: ignore[import-not-found]
    from fitq.eval import _apply_hx_layer  # type: ignore[import-not-found]
    from fitq.eval_text import _load_eval_tokens  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16

    # 1. Load balanced real multi-domain prompts
    if tokens_pt is not None and tokens_pt.is_file():
        obj = torch.load(str(tokens_pt), map_location="cpu", weights_only=False)
        ids = (obj["ids"] if isinstance(obj, dict) else obj)[:n_rows, :seq_len].long().contiguous()
        raw_doms = obj.get("domains") if isinstance(obj, dict) else None
        domains = (
            [str(x) for x in raw_doms[: ids.shape[0]]]
            if raw_doms is not None
            else [_classify_domain_from_meta("", i) for i in range(ids.shape[0])]
        )
    else:
        default_eval_gz = fitq_repo_dir / "fitq" / "text" / "default_eval.jsonl.gz"
        eval_src = [str(default_eval_gz)] if default_eval_gz.is_file() else ["default"]
        eval_sig = inspect.signature(_load_eval_tokens).parameters
        eval_kw: Dict[str, Any] = {"max_rows": int(n_rows), "seq_len": int(seq_len)}
        if "score_tokens" in eval_sig:
            eval_kw["score_tokens"] = "auto"
        if "kl_mask" in eval_sig:
            eval_kw["kl_mask"] = "auto"
        if "trust_remote_code" in eval_sig:
            eval_kw["trust_remote_code"] = True
        ids, _vm, _sm, text_info = _load_eval_tokens(eval_src, str(model_dir), **eval_kw)
        ids = ids[:n_rows, :seq_len].long().contiguous()
        raw_meta = text_info.get("row_domains") or text_info.get("row_meta") or text_info.get("sources") or text_info.get("rows") or []
        doc_meta = raw_meta if isinstance(raw_meta, (list, tuple)) else []
        domains = [
            _classify_domain_from_meta(doc_meta[i] if i < len(doc_meta) else "", i)
            for i in range(ids.shape[0])
        ]

    B, S = int(ids.shape[0]), int(ids.shape[1])
    print(f"[tap-capture] Loaded {B} x {S} real eval sequences | domains={domains}", flush=True)

    # Force writable CPU copies in `fitq-ac` (`expert_source = "copy"`) to prevent PROT_READ mmap SIGSEGV!
    load_sig = inspect.signature(load_arch).parameters
    arch_kw: Dict[str, Any] = {"device": dev, "dtype": dt}
    if "expert_source" in load_sig:
        arch_kw["expert_source"] = "copy"
    arch = load_arch(str(model_dir), **arch_kw)
    if hasattr(arch, "expert_source"):
        arch.expert_source = "copy"
    takes_app = "app" in inspect.signature(arch.run_layer).parameters
    hx = _open_hx_file(fitq_model_dir, device=dev)
    lin_names = hx.linear_names()

    def _run_l(layer: nn.Module, l_idx: int, x_in: torch.Tensor, id_in: torch.Tensor) -> torch.Tensor:
        if takes_app:
            return arch.run_layer(layer, l_idx, x_in, id_in, app=0)
        return arch.run_layer(layer, l_idx, x_in, id_in)

    tap_map = {lid: i for i, lid in enumerate(TAP_LAYERS_0BASED)}
    # Store all 5 block_input taps concatenated: [B, S, 5 * 2048] BF16 on CPU (~335 MB for 16x1024)
    hidden_dim = 2048
    taps_cpu = torch.empty((B, S, len(TAP_LAYERS_0BASED) * hidden_dim), dtype=dt, device="cpu")
    target_greedy = torch.empty((B, S), dtype=torch.long, device="cpu")
    target_top_ids = torch.empty((B, S, top_k_save), dtype=torch.int32, device="cpu")
    target_top_logits = torch.empty((B, S, top_k_save), dtype=torch.float16, device="cpu")

    try:
        with torch.no_grad():
            h_cpu = torch.empty((B, S, arch.W), dtype=dt, device="cpu")
            for i0 in range(0, B, batch_size):
                i1 = min(B, i0 + batch_size)
                h_cpu[i0:i1] = arch.embed(ids[i0:i1]).to("cpu")

            for l_idx in range(arch.n_layers):
                layer = arch.build_layer(l_idx)
                _apply_hx_layer(arch, layer, l_idx, hx, lin_names, activation=activation)

                hook_handle = None
                captured_chunks: List[torch.Tensor] = []
                if l_idx in tap_map:
                    hook_handle = attach_block_input_tap_hook(
                        layer, captured_chunks, store_dtype=dt, hidden_dim=hidden_dim
                    )

                try:
                    for i0 in range(0, B, batch_size):
                        i1 = min(B, i0 + batch_size)
                        h_cpu[i0:i1] = _run_l(layer, l_idx, h_cpu[i0:i1].to(dev), ids[i0:i1]).to("cpu")
                finally:
                    if hook_handle is not None:
                        hook_handle.remove()

                if l_idx in tap_map:
                    slot = tap_map[l_idx]
                    cat_t = torch.cat(captured_chunks, dim=0)
                    assert cat_t.shape == (B, S, hidden_dim), f"L{l_idx} tap shape mismatch: {cat_t.shape}"
                    taps_cpu[:, :, slot * hidden_dim:(slot + 1) * hidden_dim] = cat_t
                    rms_val = float(cat_t.float().pow(2).mean().sqrt().item())
                    print(f"[tap-capture] Captured L{l_idx:02d} block_input tap rms={rms_val:.4f}", flush=True)

                del layer
                if dev.type == "cuda" and (l_idx % 8 == 7 or l_idx in tap_map):
                    torch.cuda.empty_cache()

            # Final HC collapse + quantized `lm_head` greedy & top-16 logits
            head_w = arch.head_weight().to(device=dev, dtype=dt)
            if (-1, "lm_head") in lin_names:
                head_w = hx.weight(lin_names[(-1, "lm_head")]).to(device=dev, dtype=dt)

            for r_idx in range(B):
                h_r = h_cpu[r_idx:r_idx + 1].to(dev)
                fin_r = arch.final(h_r).squeeze(0)  # [S, 2048]
                for c0 in range(0, S, 128):
                    c1 = min(S, c0 + 128)
                    lgs = F.linear(fin_r[c0:c1], head_w).float()
                    tv, ti = torch.topk(lgs, k=top_k_save, dim=-1, sorted=True)
                    target_greedy[r_idx, c0:c1] = ti[:, 0].cpu()
                    target_top_ids[r_idx, c0:c1] = ti.to(torch.int32).cpu()
                    target_top_logits[r_idx, c0:c1] = tv.to(torch.float16).cpu()
    finally:
        hx.close()
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    elapsed = round(time.perf_counter() - t0, 1)
    print(f"[tap-capture] Complete in {elapsed}s (taps={tuple(taps_cpu.shape)} bf16)", flush=True)
    return {
        "input_ids": ids,
        "domains": domains,
        "taps": taps_cpu,
        "target_greedy": target_greedy,
        "target_top_ids": target_top_ids,
        "target_top_logits": target_top_logits,
        "tap_layers": list(TAP_LAYERS_0BASED),
        "activation": activation,
        "model_dir": str(model_dir),
        "fitq_model_dir": str(fitq_model_dir),
        "capture_elapsed_sec": elapsed,
    }


# =============================================================================
# 8. HF Drafter & Target Embed / LM-Head Loaders
# =============================================================================

def resolve_drafter_files(drafter_repo: str) -> Tuple[Path, Path]:
    """Resolve `(config.json, model.safetensors)` from local dir or HuggingFace Hub."""
    p = Path(drafter_repo)
    if p.is_dir() and (p / "model.safetensors").is_file():
        return p / "config.json", p / "model.safetensors"
    if drafter_repo == DEFAULT_DRAFTER_REPO:
        for cand in FALLBACK_DRAFTER_LOCAL_DIRS:
            cp = Path(cand)
            if cp.is_dir() and (cp / "model.safetensors").is_file():
                return cp / "config.json", cp / "model.safetensors"
    from huggingface_hub import hf_hub_download
    cfg_p = Path(hf_hub_download(drafter_repo, "config.json"))
    st_p = Path(hf_hub_download(drafter_repo, "model.safetensors"))
    return cfg_p, st_p


def load_target_embed_and_lm_head(
    model_dir: Path,
    fitq_model_dir: Optional[Path] = None,
    fitq_repo_dir: Optional[Path] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load target `embed_tokens [V, D]` and `lm_head [V, D]` BF16 tensors onto CPU."""
    from safetensors import safe_open

    idx_p = model_dir / "model.safetensors.index.json"
    if idx_p.is_file():
        wmap = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
        emb_key = "model.language_model.embed_tokens.weight"
        if emb_key not in wmap:
            emb_key = "model.embed_tokens.weight"
        with safe_open(str(model_dir / wmap[emb_key]), framework="pt", device="cpu") as sf:
            emb_w = sf.get_tensor(emb_key).to(torch.bfloat16).contiguous()
        lm_w = None
        if fitq_model_dir is not None and fitq_model_dir.exists() and fitq_repo_dir is not None:
            repo_s = str(fitq_repo_dir.resolve())
            if repo_s not in sys.path:
                sys.path.insert(0, repo_s)
            hx = _open_hx_file(fitq_model_dir, device=torch.device("cpu"))
            try:
                ln = hx.linear_names()
                if (-1, "lm_head") in ln:
                    lm_w = hx.weight(ln[(-1, "lm_head")]).to(device="cpu", dtype=torch.bfloat16).contiguous()
            finally:
                hx.close()
        if lm_w is None:
            lm_key = "lm_head.weight"
            with safe_open(str(model_dir / wmap[lm_key]), framework="pt", device="cpu") as sf:
                lm_w = sf.get_tensor(lm_key).to(torch.bfloat16).contiguous()
        return emb_w, lm_w
    raise FileNotFoundError(f"Could not find model.safetensors.index.json in {model_dir}")


def compute_calib_token_counts(
    fitq_repo_dir: Optional[Path],
    model_dir: Path,
    vocab_size: int,
    max_docs: int = 256,
) -> Optional[np.ndarray]:
    """
    Build calibration-only token frequency counts from `default_calib.jsonl.gz` (strictly
    disjoint from `default_eval.jsonl.gz`!) for zero-leakage Top-32K draft vocab selection.
    """
    if fitq_repo_dir is None:
        return None
    cands = list(fitq_repo_dir.rglob("default_calib.jsonl.gz"))
    if not cands:
        return None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    counts = np.zeros(vocab_size, dtype=np.int64)
    with gzip.open(cands[0], "rt", encoding="utf-8") as gz:
        for i, line in enumerate(gz):
            if i >= max_docs:
                break
            rec = json.loads(line)
            txt = rec.get("text") or rec.get("content") or ""
            if not txt and "messages" in rec:
                txt = "\n".join(str(m.get("content", "")) for m in rec["messages"])
            for tid in tok.encode(txt[:8192], add_special_tokens=False):
                if 0 <= tid < vocab_size:
                    counts[tid] += 1
    return counts


# =============================================================================
# 9. CLI Orchestrator (`--mode tap-ceiling` and `--mode wise-ft`)
# =============================================================================

def run_tap_ceiling_mode(args: argparse.Namespace) -> Dict[str, Any]:
    from safetensors.torch import load_file

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    fitq_repo = Path(args.fitq_repo)
    model_dir = Path(args.model_dir)
    fitq_model_dir = Path(args.fitq_model_dir)

    if args.load_taps and Path(args.load_taps).is_file():
        print(f"[tap-ceiling] Loading cached taps from {args.load_taps} ...", flush=True)
        bundle = torch.load(args.load_taps, map_location="cpu", weights_only=False)
    else:
        bundle = extract_block_input_taps_from_fitq_trunk(
            fitq_repo,
            model_dir,
            fitq_model_dir,
            n_rows=args.rows,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            activation=args.activation,
            tokens_pt=Path(args.tokens_pt) if args.tokens_pt else None,
            device=args.device,
        )
        if args.save_taps:
            sp = Path(args.save_taps)
            sp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(bundle, str(sp))
            print(f"[tap-ceiling] Saved tap cache to {sp} ({sp.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Load OceanZ/DFlash2 drafter + target embed/lm_head
    cfg_p, st_p = resolve_drafter_files(args.drafter_repo)
    cfg = DFlash2Config.from_json_dict(json.loads(cfg_p.read_text(encoding="utf-8")))
    base_model = DFlash2DraftNet(cfg).to(dev)
    base_model.load_hf_state_dict(load_file(str(st_p), device="cpu"))
    base_model.to(device=dev, dtype=torch.bfloat16)

    emb_w_cpu, lm_head_w_cpu = load_target_embed_and_lm_head(model_dir, fitq_model_dir, fitq_repo)

    def embed_fn(ids: List[int]) -> torch.Tensor:
        return emb_w_cpu[torch.tensor(ids, dtype=torch.long)].to(device=dev, dtype=torch.bfloat16)

    B = int(bundle["input_ids"].shape[0])
    taps_list = [bundle["taps"][i] for i in range(B)]
    ids_list = [bundle["input_ids"][i] for i in range(B)]
    tgt_list = [bundle["target_greedy"][i] for i in range(B)]
    domains = list(bundle["domains"])

    # Build calibration-only Top-32K trimmed draft vocab (zero eval leakage!)
    calib_counts = compute_calib_token_counts(fitq_repo, model_dir, cfg.vocab_size)
    trim_to_full, _ = build_trimmed_vocab_ids(
        cfg.vocab_size,
        args.trim_vocab,
        calib_token_counts=calib_counts,
        must_include_ids=[cfg.mask_token_id, 248044, 248045],
    )

    eval_kw = dict(anchor_stride=args.anchor_stride, max_anchors_per_seq=args.max_anchors)

    # 1) BF16 full 248K baseline
    print("[tap-ceiling] (1/6) Evaluating BF16 full 248K vocab ...", flush=True)
    m_bf16_248k, ref_logits = evaluate_drafter_on_taps(
        base_model, taps_list, ids_list, tgt_list, domains, embed_fn, lm_head_w_cpu,
        trim_to_full=None, record_ref_logits=True, **eval_kw,
    )

    # 2) BF16 trimmed 32K vocab
    print(f"[tap-ceiling] (2/6) Evaluating BF16 trimmed {args.trim_vocab} vocab ...", flush=True)
    m_bf16_32k, _ = evaluate_drafter_on_taps(
        base_model, taps_list, ids_list, tgt_list, domains, embed_fn, lm_head_w_cpu,
        trim_to_full=trim_to_full, **eval_kw,
    )

    # Collect real drafter activation Grams for GPTQ & GSQ (strictly from real AlphaCentauri taps!)
    print("[tap-ceiling] Collecting real drafter activation Grams on AlphaCentauri taps ...", flush=True)
    anchor_pairs = [
        [(pos, int(ids_list[i][pos].item())) for pos in range(32, ids_list[i].shape[0] - 8, args.anchor_stride)]
        for i in range(B)
    ]
    grams = collect_drafter_activation_grams(
        base_model, [t.to(dev) for t in taps_list], anchor_pairs, embed_fn, max_anchors_per_seq=12
    )

    # 3..6) W4_G64 RTN, W3_G64 RTN, W3_G64 GPTQ, W3_G64 GSQ (evaluated on BOTH 248K & 32K!)
    quant_results: Dict[str, Any] = {}
    for step_i, qname in enumerate(("w4_g64_rtn", "w3_g64_rtn", "w3_g64_gptq", "w3_g64_gsq"), start=3):
        print(f"[tap-ceiling] ({step_i}/6) Quantizing & evaluating {qname} ...", flush=True)
        qmod, qinfo = quantize_drafter_clone(base_model, qname, grams=grams, gsq_steps=args.gsq_steps)
        m248, _ = evaluate_drafter_on_taps(
            qmod, taps_list, ids_list, tgt_list, domains, embed_fn, lm_head_w_cpu,
            trim_to_full=None, ref_logits_cache=ref_logits, **eval_kw,
        )
        m32, _ = evaluate_drafter_on_taps(
            qmod, taps_list, ids_list, tgt_list, domains, embed_fn, lm_head_w_cpu,
            trim_to_full=trim_to_full, **eval_kw,
        )
        bits = 4 if "w4" in qname else 3
        quant_results[qname] = {
            "quant_info": qinfo,
            "size_248k": estimate_packed_q4d_mib(cfg, bits, cfg.vocab_size, include_draft_lm_head_w4=False),
            "size_32k": estimate_packed_q4d_mib(cfg, bits, args.trim_vocab, include_draft_lm_head_w4=True),
            "eval_248k": m248,
            "eval_32k": m32,
        }
        del qmod
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    base_al4 = max(m_bf16_248k["al_k4"], 1e-6)
    v32_ret = round(100.0 * m_bf16_32k["al_k4"] / base_al4, 3)
    w4_ret = round(100.0 * quant_results["w4_g64_rtn"]["eval_32k"]["al_k4"] / base_al4, 3)
    gsq_w3_ret = round(100.0 * quant_results["w3_g64_gsq"]["eval_32k"]["al_k4"] / base_al4, 3)

    report = {
        "mode": "tap-ceiling",
        "drafter_repo": args.drafter_repo,
        "fitq_model_dir": str(fitq_model_dir),
        "n_sequences": B,
        "seq_len": int(bundle["input_ids"].shape[1]),
        "vocab32k_source": "default_calib_freq" if calib_counts is not None else "bpe_merge_prefix",
        "bf16_248k": m_bf16_248k,
        "bf16_32k": m_bf16_32k,
        "quant_variants": quant_results,
        "gate4_checks": {
            "vocab32k_al_k4_retention_pct": v32_ret,
            "vocab32k_pass_ge_99pct": v32_ret >= GATE4_MIN_VOCAB32K_RETENTION_PCT,
            "w4_g64_32k_al_k4_retention_pct": w4_ret,
            "w3_g64_gsq_32k_al_k4_retention_pct": gsq_w3_ret,
            "gsq_w3_vs_w4_al_k4_delta": round(
                quant_results["w3_g64_gsq"]["eval_32k"]["al_k4"] - quant_results["w4_g64_rtn"]["eval_32k"]["al_k4"], 4
            ),
            "gsq_w3_recommendation": (
                "GO_GSQ_W3" if (gsq_w3_ret >= w4_ret - 1.0 and gsq_w3_ret >= 97.5) else "KEEP_W4_G64"
            ),
        },
    }

    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[tap-ceiling] Saved report to {op}", flush=True)

    print(
        f"\n[tap-ceiling SUMMARY] BF16(248K) s1={m_bf16_248k['s1_pct']:.1f}% AL4={m_bf16_248k['al_k4']:.3f} | "
        f"32K ret={v32_ret:.2f}% | W4+32K ret={w4_ret:.2f}% | GSQ-W3+32K ret={gsq_w3_ret:.2f}% -> "
        f"{report['gate4_checks']['gsq_w3_recommendation']}",
        flush=True,
    )
    return report


def run_wise_ft_mode(args: argparse.Namespace) -> Dict[str, Any]:
    from safetensors.torch import load_file, save_file

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    bundle = torch.load(args.taps, map_location="cpu", weights_only=False)
    model_dir = Path(args.model_dir)
    fitq_repo = Path(args.fitq_repo) if args.fitq_repo else None
    fitq_model_dir = Path(args.fitq_model_dir) if args.fitq_model_dir else (
        Path(bundle["fitq_model_dir"]) if "fitq_model_dir" in bundle else None
    )

    cfg_p, st_p = resolve_drafter_files(args.drafter_repo)
    cfg_dict = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg = DFlash2Config.from_json_dict(cfg_dict)
    model = DFlash2DraftNet(cfg).to(dev)
    model.load_hf_state_dict(load_file(str(st_p), device="cpu"))
    model.to(device=dev, dtype=torch.bfloat16)

    emb_w_cpu, lm_head_w_cpu = load_target_embed_and_lm_head(model_dir, fitq_model_dir, fitq_repo)

    def embed_fn(ids: List[int]) -> torch.Tensor:
        return emb_w_cpu[torch.tensor(ids, dtype=torch.long)].to(device=dev, dtype=torch.bfloat16)

    B = int(bundle["input_ids"].shape[0])
    taps_list = [bundle["taps"][i] for i in range(B)]
    ids_list = [bundle["input_ids"][i] for i in range(B)]
    tgt_list = [bundle["target_greedy"][i] for i in range(B)]
    top_ids_list = [bundle["target_top_ids"][i] for i in range(B)] if "target_top_ids" in bundle else None
    top_lgs_list = [bundle["target_top_logits"][i] for i in range(B)] if "target_top_logits" in bundle else None
    domains = list(bundle["domains"])

    # Stratified document-level train / held-out val split (ZERO leakage!)
    by_dom_idx: Dict[str, List[int]] = {}
    for i, d in enumerate(domains):
        by_dom_idx.setdefault(d, []).append(i)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for d, idxs in sorted(by_dom_idx.items()):
        n_val = max(1, int(round(len(idxs) * args.val_frac))) if len(idxs) >= 2 else 0
        val_idx.extend(idxs[-n_val:] if n_val > 0 else [])
        train_idx.extend(idxs[:-n_val] if n_val > 0 else idxs)
    if not val_idx:
        val_idx = [B - 1]
        train_idx = list(range(B - 1))
    print(f"[wise-ft] Document split: train={train_idx} | held-out val={val_idx}", flush=True)

    val_taps = [taps_list[i] for i in val_idx]
    val_ids = [ids_list[i] for i in val_idx]
    val_tgt = [tgt_list[i] for i in val_idx]
    val_doms = [domains[i] for i in val_idx]

    calib_counts = compute_calib_token_counts(fitq_repo, model_dir, cfg.vocab_size)
    trim_to_full, _ = build_trimmed_vocab_ids(
        cfg.vocab_size, args.trim_vocab, calib_token_counts=calib_counts,
        must_include_ids=[cfg.mask_token_id, 248044, 248045],
    )
    eval_kw = dict(anchor_stride=args.anchor_stride, max_anchors_per_seq=args.max_anchors)

    # 1. Exact paired BEFORE metrics on held-out val
    print("[wise-ft] Evaluating BEFORE on held-out val ...", flush=True)
    before_bf16_248k, _ = evaluate_drafter_on_taps(
        model, val_taps, val_ids, val_tgt, val_doms, embed_fn, lm_head_w_cpu, trim_to_full=None, **eval_kw
    )
    before_bf16_32k, _ = evaluate_drafter_on_taps(
        model, val_taps, val_ids, val_tgt, val_doms, embed_fn, lm_head_w_cpu, trim_to_full=trim_to_full, **eval_kw
    )

    # Save exact frozen initial weights on CPU
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # 2. Train backbone + CandidateSelector on quantized AlphaCentauri taps (train split ONLY)
    print(
        f"[wise-ft] Training epochs={args.epochs} lr_bb={args.lr_bb} lr_sel={args.lr_sel} "
        f"lambda_bb={args.lambda_bb} lambda_sel={args.lambda_sel} ...",
        flush=True,
    )
    train_stats = train_wise_ft_on_taps(
        model,
        train_idx,
        taps_list,
        ids_list,
        tgt_list,
        top_ids_list,
        top_lgs_list,
        embed_fn,
        lm_head_w_cpu,
        epochs=args.epochs,
        lr_bb=args.lr_bb,
        lr_sel=args.lr_sel,
        ndraft_train=args.ndraft_train,
        anchors_per_seq=args.anchors_per_seq,
        anchor_stride=args.anchor_stride,
    )
    ft_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # 3. Decoupled WiSE-FT sweep over lambda_bb (always includes requested lambda_bb)
    cand_lambdas = sorted(set([0.0, 0.50, float(args.lambda_bb), 1.0]))
    sweep: Dict[str, Any] = {}
    best_lam = float(args.lambda_bb)
    best_al4 = -1.0
    best_blended = None

    for lam in cand_lambdas:
        blended = apply_decoupled_wise_ft(init_state, ft_state, lambda_bb=lam, lambda_sel=args.lambda_sel)
        model.load_state_dict({k: v.to(dev) for k, v in blended.items()}, strict=True)
        m248, _ = evaluate_drafter_on_taps(
            model, val_taps, val_ids, val_tgt, val_doms, embed_fn, lm_head_w_cpu, trim_to_full=None, **eval_kw
        )
        sweep[f"lbb_{lam:.2f}_lsel_{args.lambda_sel:.2f}"] = m248
        if lam == float(args.lambda_bb) or m248["al_k4"] > best_al4:
            if m248["al_k4"] > best_al4:
                best_al4 = m248["al_k4"]
                best_lam = lam
                best_blended = blended

    # Load requested canonical (lambda_bb, lambda_sel) blend for primary report & W4 check
    canon_blended = apply_decoupled_wise_ft(init_state, ft_state, lambda_bb=args.lambda_bb, lambda_sel=args.lambda_sel)
    model.load_state_dict({k: v.to(dev) for k, v in canon_blended.items()}, strict=True)
    after_bf16_248k, _ = evaluate_drafter_on_taps(
        model, val_taps, val_ids, val_tgt, val_doms, embed_fn, lm_head_w_cpu, trim_to_full=None, **eval_kw
    )
    after_bf16_32k, _ = evaluate_drafter_on_taps(
        model, val_taps, val_ids, val_tgt, val_doms, embed_fn, lm_head_w_cpu, trim_to_full=trim_to_full, **eval_kw
    )
    qmod_w4, _ = quantize_drafter_clone(model, "w4_g64_rtn")
    after_w4_32k, _ = evaluate_drafter_on_taps(
        qmod_w4, val_taps, val_ids, val_tgt, val_doms, embed_fn, lm_head_w_cpu, trim_to_full=trim_to_full, **eval_kw
    )
    del qmod_w4

    delta_s1_pp = round(after_bf16_248k["s1_pct"] - before_bf16_248k["s1_pct"], 2)
    delta_al4 = round(after_bf16_248k["al_k4"] - before_bf16_248k["al_k4"], 4)
    strictly_improved = delta_al4 > 0.0
    saved_ckpt = None

    if strictly_improved and args.out_ckpt:
        ckpt_dir = Path(args.out_ckpt)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        # Export winning blend (prefer canonical if within 0.005 of best_al4, else best_blended)
        win_state = canon_blended if (after_bf16_248k["al_k4"] >= best_al4 - 0.005) else best_blended
        assert win_state is not None
        model.load_state_dict({k: v.to(dev) for k, v in win_state.items()}, strict=True)
        save_file(model.export_hf_state_dict(dtype=torch.bfloat16), str(ckpt_dir / "model.safetensors"))
        (ckpt_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
        saved_ckpt = str(ckpt_dir)
        print(f"[wise-ft] STRICT IMPROVEMENT (dAL4={delta_al4:+.4f}, ds1={delta_s1_pp:+.2f} pp) -> saved {ckpt_dir}", flush=True)
    else:
        print(f"[wise-ft] HOLD (dAL4={delta_al4:+.4f}, ds1={delta_s1_pp:+.2f} pp) -> checkpoint NOT saved", flush=True)

    report = {
        "mode": "wise-ft",
        "drafter_repo": args.drafter_repo,
        "train_indices": train_idx,
        "val_indices": val_idx,
        "lambda_bb": args.lambda_bb,
        "lambda_sel": args.lambda_sel,
        "best_sweep_lambda_bb": best_lam,
        "train_stats": train_stats,
        "before_heldout_bf16_248k": before_bf16_248k,
        "before_heldout_bf16_32k": before_bf16_32k,
        "after_heldout_bf16_248k": after_bf16_248k,
        "after_heldout_bf16_32k": after_bf16_32k,
        "after_heldout_w4_32k": after_w4_32k,
        "lambda_sweep": sweep,
        "delta_s1_pp": delta_s1_pp,
        "delta_al_k4": delta_al4,
        "strictly_improved": strictly_improved,
        "verdict": (
            "PROMOTE_WISE_FT"
            if (strictly_improved and delta_s1_pp >= GATE4_MIN_WISEFT_S1_GAIN_PP)
            else ("MARGINAL_KEEP" if strictly_improved else "HOLD_NO_WISE_FT")
        ),
        "saved_ckpt": saved_ckpt,
    }

    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[wise-ft] Saved report to {op}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V5-Gate-4 DFlash2 Ceiling + Trimmed 32K Vocab + GSQ W3 + OceanZ WiSE-FT")
    p.add_argument("--mode", required=True, choices=("tap-ceiling", "wise-ft"))
    p.add_argument("--fitq-repo", default="/content/fitq-ac")
    p.add_argument("--model-dir", default="/content/hf_cache/qwen4")
    p.add_argument("--fitq-model-dir", default="/content/v4_v104/fitq_model_ac")
    p.add_argument("--drafter-repo", default=DEFAULT_DRAFTER_REPO)
    p.add_argument("--activation", default="a8")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--rows", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--tokens-pt", default=None)
    p.add_argument("--save-taps", default=None)
    p.add_argument("--load-taps", default=None)
    p.add_argument("--taps", default=None, help="Tap cache .pt path for --mode wise-ft")
    p.add_argument("--trim-vocab", type=int, default=DFLASH2_TRIM_VOCAB)
    p.add_argument("--anchor-stride", type=int, default=32)
    p.add_argument("--max-anchors", type=int, default=24)
    p.add_argument("--gsq-steps", type=int, default=80)
    p.add_argument("--lambda-bb", type=float, default=0.74)
    p.add_argument("--lambda-sel", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr-bb", type=float, default=1.5e-5)
    p.add_argument("--lr-sel", type=float, default=1.5e-4)
    p.add_argument("--ndraft-train", type=int, default=3)
    p.add_argument("--anchors-per-seq", type=int, default=16)
    p.add_argument("--val-frac", type=float, default=0.25)
    p.add_argument("--out", default=None)
    p.add_argument("--out-ckpt", default=None)
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.mode == "tap-ceiling":
        run_tap_ceiling_mode(args)
    else:
        if not args.taps:
            raise ValueError("--taps is required for --mode wise-ft")
        run_wise_ft_mode(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
