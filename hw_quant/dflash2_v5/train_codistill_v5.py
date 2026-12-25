#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
#
# Upstream attributions:
#   - DFlash2 (`OceanZ/Qwen4-35B-A3B-DFlash2` & `RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0)
#   - Swift-Qwen4-35B-A3B (`ukisai/Swift-Qwen4-35B-A3B`, Apache-2.0)
#   - Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`, Apache-2.0)
#   - FITQ v1.0.4 (`Morrowmake/fitq` & `radbrad86/fitq`, Apache-2.0)
"""
hw_quant/dflash2_v5/train_codistill_v5.py
=========================================

Track-2 Online Co-Resident Unified `Base + Swift` `DFlash2` Co-Distillation
Trainer engineered for a single NVIDIA A100 80 GB (`~28-32 GiB` peak VRAM,
`0 GiB` tap disk!).

Architecture & Training Innovations:
  1. **Track-2 Online Co-Resident `V5-A` Teacher + In-Place 130-Matrix Swift Swap:**
     - Streams the locked `Harmony V5-A` (`fitq` `HxFile` + `a8` activation) teacher
       layer-by-layer (`0..39`) once per online super-batch (`60%` V5-A Base / `40%`
       V5-A Swift by default), swapping ONLY the 3 GDN (`in_proj_qkv`, `in_proj_z`,
       `out_proj`) or 4 QSA (`q_proj`, `k_proj`, `v_proj`, `o_proj`) attention weights
       in-place between the Base and Swift slices (~5 ms, 0 model duplication, 0 GiB
       tap disk!). Also supports resident `nn.Module` teachers (BF16 + fake-quant
       hooks / CPU dry-run mock) and optional offline dual tap caches.
     - `SwiftOverlayBank` seamlessly loads the 130 Swift attention matrices from HF
       safetensors (`ukisai/Swift-Qwen4-35B-A3B`), multi-shard GGUF `Q8_0`
       (`ukisai/Swift-Qwen4-35B-A3B-GGUF`), OR a Harmony `.q4sc` overlay sidecar
       (`tools/pack_swift_attn_overlay.py`), automatically un-tiling GDN V-heads
       (`[2, 16, 128] -> [16, 2, 128]`) when loading tiled GGUF/`.q4sc` weights into
       PyTorch HF `linear_attn`.
  2. **Exact `OceanZ/Qwen4-35B-A3B-DFlash2` 5-Layer Drafter:**
     - Preserves exact 81-tensor `Q4DF v1` ABI (`fc` fusing `[20, 24, 28, 32, 36]`
       `block_input` taps, 5 bidirectional layers with 2-tap grouped dynamic conv,
       `block_size=8`, `draft-n=3` default training slots, rank-256 top-16
       `CandidateSelector`).
     - Supports BF16 autocast and `torch.utils.checkpoint(..., use_reentrant=False)`
       gradient checkpointing across the 5 drafter layers.
  3. **Algorithmic Stack (`dpace` + `AdaFlash` + `Draft-OPD`):**
     - **`dpace` exponential position decay (`gamma = 2.5`):**
       `w_i = exp(-i / gamma) / sum_j exp(-j / gamma)` matching the first-order
       acceptance-length gradient `p^i` (`exp(-1/2.5) = 0.670`).
     - **`AdaFlash` clipped reverse-KL + forward-KL hybrid loss:**
       Full-vocab CE + full-vocab forward KL + teacher-confidence-gated clipped
       reverse KL (`clip = 5.0`) + `CandidateSelector` top-16 conditional bigram CE.
     - **`Draft-OPD` online error-position replay:**
       Probes candidate anchors in `torch.no_grad()` to oversample positions where
       the drafter disagrees with the `V5-A` teacher (`opd_error_frac = 0.70`), plus
       a bounded in-RAM cross-step hard-anchor replay ring (`0 B` disk).
  4. **Decoupled 2D `WiSE-FT` Sweep & `.q4d` Export Gate:**
     - Sweeps `alpha_bb in {0.0, 0.25, 0.5, 0.75, 1.0}` (5-layer attn/MLP backbone)
       x `alpha_fc in {0.0, 0.25, 0.5, 0.75, 1.0}` (`fc` + `hidden_norm` fusion)
       (with `alpha_sel = 1.0` default), computes the Pareto frontier over held-out
       `(AL_base, AL_swift)` across all 5 domains (`code`, `math`, `reasoning`,
       `chat`, `agentic`), and auto-selects the Pareto-optimal winner maximizing
       `min(AL_base, AL_swift)` with `mean(AL_base, AL_swift)` tie-break.
     - Exports directly to `dflash2_harmony_v5_ac_swift_w4q8.q4d` (`W4Q8`, exact ABI
       match with `dflash2_oceanz_hvx_w4q8.q4d`) and optional `W3_G64 GPTQ/GSQ`
       (`~231 MiB`) comparison gate via `tools/pack_dflash2_v5_gsq.py`.

Example Colab A100 80 GB Launch Command:
  python3 hw_quant/dflash2_v5/train_codistill_v5.py \\
      --teacher-backend fitq \\
      --fitq-repo /content/fitq-ac \\
      --model-dir /content/hf_cache/qwen4 \\
      --fitq-model-dir /content/v5a/fitq_model_ac \\
      --swift-source /content/hf_cache/Swift-Qwen4-35B-A3B-GGUF \\
      --drafter-repo /content/hf_cache/dflash2_oceanz \\
      --prompts-jsonl /content/v5a/codistill_prompts_5dom.jsonl \\
      --out-dir /content/v5a/dflash2_codistill_out \\
      --steps 400 --grad-accum 8 --swift-ratio 0.40 \\
      --dpace-gamma 2.5 --rkl-weight 0.25 --rkl-clip 5.0 \\
      --opd-error-frac 0.70 --grad-checkpoint --bf16 \\
      --export-q4d /content/v5a/dflash2_codistill_out/dflash2_harmony_v5_ac_swift_w4q8.q4d \\
      --export-w3-gate /content/v5a/dflash2_codistill_out/dflash2_harmony_v5_ac_swift_w3_gptq.q4d
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import dataclasses
import gc
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_ckpt

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
HW_QUANT_DIR = REPO_ROOT / "hw_quant"
HW_QUANT_V5_DIR = HW_QUANT_DIR / "v5"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(HW_QUANT_DIR), str(HW_QUANT_V5_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gate4_dflash2_v5_ceiling as g4  # noqa: E402
import pack_swift_attn_overlay as swift_io  # noqa: E402

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
import dflash2_v6b_align as v6a  # noqa: E402
from fitq2_teacher import (  # noqa: E402
    Fitq2ContainerError,
    Fitq2ContainerV2,
    Fitq2OnlineCoResidentTeacher,
    detect_fitq_container_version,
)

# =============================================================================
# 1. Constants, Hyperparameters & Exact Gradient-Checkpointed DFlash2 Forward
# =============================================================================

TAP_LAYERS_0BASED: Tuple[int, ...] = g4.TAP_LAYERS_0BASED  # (20, 24, 28, 32, 36)
DEFAULT_DRAFTER_REPO = "OceanZ/Qwen4-35B-A3B-DFlash2"
DOMAINS_5: Tuple[str, ...] = ("code", "math", "reasoning", "chat", "agentic")
DEFAULT_WISE_GRID: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

# Exact 130 Swift attention projection module paths (30 GDN * 3 + 10 QSA * 4)
GDN_PYTORCH_ATTRS: Tuple[Tuple[int, str, str, Tuple[int, int]], ...] = (
    (swift_io.Q4_TID_GDN_QKV,  "linear_attn", "in_proj_qkv", (8192, 2048)),
    (swift_io.Q4_TID_GDN_GATE, "linear_attn", "in_proj_z",   (4096, 2048)),
    (swift_io.Q4_TID_SSM_OUT,  "linear_attn", "out_proj",    (2048, 4096)),
)
QSA_PYTORCH_ATTRS: Tuple[Tuple[int, str, str, Tuple[int, int]], ...] = (
    (swift_io.Q4_TID_ATTN_Q,      "self_attn", "q_proj", (8192, 2048)),
    (swift_io.Q4_TID_ATTN_K,      "self_attn", "k_proj", (512, 2048)),
    (swift_io.Q4_TID_ATTN_V,      "self_attn", "v_proj", (512, 2048)),
    (swift_io.Q4_TID_ATTN_OUTPUT, "self_attn", "o_proj", (2048, 4096)),
)


@dataclasses.dataclass
class CodistillConfig:
    """Complete hyperparameters for Track-2 Online Base+Swift DFlash2 Co-Distillation."""
    steps: int = 400
    grad_accum: int = 8
    seqs_per_sweep: int = 16
    swift_ratio: float = 0.40           # 60% V5-A Base / 40% V5-A Swift
    seq_len: int = 1024
    teacher_micro_bs: int = 2
    teacher_top_k: int = 64
    ndraft_train: int = 3               # 4-token / draft-n=3 block prediction
    anchors_per_seq: int = 16
    anchor_stride: int = 16
    val_anchors_per_seq: int = 24
    val_anchor_stride: int = 24
    # Optimizer & schedule
    lr_bb: float = 1.5e-5
    lr_fc: float = 4.0e-5
    lr_sel: float = 1.5e-4
    weight_decay: float = 0.01
    warmup_steps: int = 20
    min_lr_ratio: float = 0.10
    grad_clip: float = 1.0
    # Algorithmic stack: dpace + AdaFlash + Draft-OPD
    dpace_gamma: float = 2.5
    ce_weight: float = 0.35
    kl_weight: float = 0.65
    rkl_weight: float = 0.25            # fraction of KL allocated to AdaFlash clipped RKL
    rkl_clip: float = 5.0
    kl_temp: float = 1.0
    ada_conf_gate: bool = True
    sel_weight: float = 0.50
    opd_error_frac: float = 0.70        # 70% Draft-OPD disagreement positions, 30% retention
    opd_replay_cap: int = 64            # bounded cross-step hard-anchor ring in RAM (0 B disk)
    opd_replay_per_step: int = 4
    opd_ctx_window: int = 128           # compact context tap slice stored per replayed hard anchor
    # Runtime / Precision (supports A100 80 GB & Dual-V100 16 GB sm_70 FP16 + GradScaler!)
    amp_dtype: str = "bf16"             # "bf16" | "fp16" | "fp32" (auto-falls back bf16->fp16 on sm_<80)
    bf16: bool = True                   # backward-compatible alias synced with amp_dtype
    lm_chunk_tokens: int = 256          # strict <=256-tok chunked lm_head CE/KL backward (caps cuda:1 <= 14 GiB!)
    grad_checkpoint: bool = True
    eval_every: int = 50
    save_every: int = 100
    seed: int = 20261214
    # Decoupled WiSE-FT 2D sweep
    wise_alpha_bb: Tuple[float, ...] = DEFAULT_WISE_GRID
    wise_alpha_fc: Tuple[float, ...] = DEFAULT_WISE_GRID
    wise_alpha_sel: Tuple[float, ...] = (1.0,)
    wise_mean_tiebreak: float = 0.25    # score = min(AL_b, AL_s) + 0.25 * mean(AL_b, AL_s)
    # 1-Sweep Full-Dataset RAM Cache + Optional LPC1 Final-Hidden Dump (0 extra sweep!)
    cache_teacher_ram: bool = False
    dump_final_hidden: Optional[str] = None
    dump_final_hidden_count: int = 2048
    # Harmony V6-B Clean-Room Alignment Upgrades (#1488, all cleanly toggleable!)
    rkl_mode: str = "clipped"           # "clipped" | "skewed"
    skew_alpha: float = 0.10            # skewed-reverse KL mixture weight
    eal_weight: float = 0.0             # differentiable Expected Accepted Length surrogate weight
    eal_temp: float = 1.0
    margin_weight: float = 0.0          # top-1 vs hardest-negative pairwise margin weight
    margin_delta: float = 1.0
    l2sp_weight: float = 0.0            # L2-SP anchoring to base draft weights
    ema_decay: float = 0.0              # EMA shadow weights decay (0.0 disables, e.g. 0.995)
    w4q8_qat: bool = False              # exact Harmony W4Q8 per-group STE QAT
    qat_act_q8: bool = True
    qat_fwht_signs: bool = True
    on_policy_rollout: bool = False     # on-policy quantized verifier greedy rollouts
    on_policy_gen_tokens: int = 32
    on_policy_eos_id: Optional[int] = None
    on_policy_cache_pt: Optional[str] = None
    use_compile: bool = False           # optional torch.compile on A100
    resume_from: Optional[str] = None   # optional checkpoint dir to resume from
    # Harmony V7 Bilingual Co-Distillation Upgrades (WTV + Dead-Codebook Revival)
    wtv_weight: float = 0.0             # Window Total Variation (arXiv:2609.24150) for T > 0 Coupled Sampling
    wtv_temp: float = 1.0
    revive_dead_codebooks: bool = False  # detect & revive zero-scale / near-zero Arabic codebook groups
    revive_init_mode: str = "auto"      # "auto" | "embed_pca" | "isotropic"
    arabic_vocab_json: Optional[str] = None  # optional vocab.json for exact 8,829 Arabic+Bidi token targeting
    codebook_arabic_lr_mult: float = 3.0     # gradient boost multiplier on revived + Arabic codebook rows
    codebook_qtype: str = "q8_0"        # .q4d codebook qtype ("q8_0" | "q8_g64" | "w4_g64")
    emit_rowmajor_cold_codebook: Optional[str] = None  # optional 8 GB 64K hot + 272B/row Q8_0 cold sidecar path

    def __post_init__(self) -> None:
        if self.amp_dtype not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"Unsupported amp_dtype={self.amp_dtype!r}; expected 'bf16', 'fp16', or 'fp32'")
        if self.rkl_mode not in ("clipped", "skewed"):
            raise ValueError(f"Unsupported rkl_mode={self.rkl_mode!r}; expected 'clipped' or 'skewed'")
        if self.revive_init_mode not in ("auto", "embed_pca", "isotropic"):
            raise ValueError(
                f"Unsupported revive_init_mode={self.revive_init_mode!r}; expected 'auto', 'embed_pca', or 'isotropic'"
            )
        if not self.bf16 and self.amp_dtype == "bf16":
            self.amp_dtype = "fp32"


def resolve_amp_dtype(
    requested: str,
    device: torch.device,
    *,
    capability_override: Optional[Tuple[int, int]] = None,
    quiet: bool = False,
) -> Tuple[torch.dtype, str, bool]:
    """
    Resolve effective AMP compute dtype & GradScaler enablement for `device`:
      - On CUDA `sm_<80` (e.g. NVIDIA V100 `sm_70`, no hardware BF16): automatically
        falls back `bf16 -> fp16` with `use_scaler=True` (native FP16 Tensor Cores!).
      - On CUDA `sm_>=80` (A100/H100/Ada/Blackwell): honors `bf16` (`use_scaler=False`),
        `fp16` (`use_scaler=True`), or `fp32` (`use_scaler=False`).
      - On CPU: uses FP32 compute (`use_scaler=False`).
    Returns `(torch_dtype, canonical_name, use_grad_scaler)`.
    """
    req = str(requested).strip().lower()
    if req not in ("bf16", "fp16", "fp32"):
        raise ValueError(f"Unsupported --amp-dtype {requested!r}; expected 'bf16', 'fp16', or 'fp32'")

    if device.type != "cuda" and capability_override is None:
        if req == "bf16":
            return torch.bfloat16, "bf16", False
        if req == "fp16":
            return torch.float16, "fp16", False
        return torch.float32, "fp32", False

    major, minor = (
        capability_override
        if capability_override is not None
        else torch.cuda.get_device_capability(device)
    )
    if req == "bf16" and major < 8:
        if not quiet:
            print(
                f"[codistill] Device {device} compute capability sm_{major}{minor} (< sm_80, no hardware BF16); "
                f"auto-falling back --amp-dtype bf16 -> fp16 (native FP16 Tensor Cores + GradScaler)",
                flush=True,
            )
        return torch.float16, "fp16", True
    if req == "fp16":
        return torch.float16, "fp16", True
    if req == "bf16":
        return torch.bfloat16, "bf16", False
    return torch.float32, "fp32", False


def resolve_teacher_drafter_devices(
    *,
    device: Optional[str] = None,
    teacher_device: Optional[str] = None,
    drafter_device: Optional[str] = None,
    cuda_available: Optional[bool] = None,
) -> Tuple[torch.device, torch.device]:
    """Resolve `(teacher_device, drafter_device)`; defaults both to `cuda:0` (or `cpu`) when unspecified."""
    has_cuda = torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
    fallback = device if device else ("cuda:0" if has_cuda else "cpu")
    t_dev = torch.device(teacher_device if teacher_device else fallback)
    d_dev = torch.device(drafter_device if drafter_device else fallback)
    return t_dev, d_dev


def classify_domain_5(meta_entry: Any, idx: int) -> str:
    """Map dataset metadata cleanly into the 5 canonical Track-2 evaluation buckets."""
    s = str(meta_entry).lower()
    if any(k in s for k in ("code", "python", "cpp", "rust", "github", "swe", "humaneval", "mbpp", "livecode")):
        return "code"
    if any(k in s for k in ("math", "gsm", "aime", "proof", "theorem", "calc", "olympiad", "algebra")):
        return "math"
    if any(k in s for k in ("tool", "agent", "json", "func", "mcp", "bash", "shell", "bfcl", "api")):
        return "agentic"
    if any(k in s for k in ("reason", "gpqa", "mmlu", "arc", "logic", "science", "think", "r1", "stem")):
        return "reasoning"
    if any(k in s for k in ("chat", "wiki", "prose", "book", "news", "essay", "story", "dialog", "instruct", "general")):
        return "chat"
    return DOMAINS_5[idx % len(DOMAINS_5)]


def param_group_kind(param_name: str) -> str:
    """Partition DFlash2DraftNet parameters into 3 decoupled WiSE-FT / optimizer groups."""
    if param_name.startswith("candidate_selector."):
        return "selector"
    if param_name.startswith(("fc.", "hidden_norm")):
        return "fc"
    return "attn_mlp"


def _run_dflash2_layer(
    layer: g4.DFlash2Layer,
    H: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    pos_blk: torch.Tensor,
    cfg: g4.DFlash2Config,
) -> torch.Tensor:
    """Single DFlash2 bidirectional block-diffusion layer (matches `dsp/spec_draft.c` 1:1)."""
    B_blk = H.shape[0]
    gqa_rep = cfg.num_attention_heads // cfg.num_key_value_heads
    scale = 1.0 / math.sqrt(float(cfg.head_dim))

    xn = g4.rms_norm_df(H, layer.input_layernorm, cfg.rms_norm_eps, cfg.use_gemma_norm)
    da_pre, da_post = layer.attention_conv.pre_post_dyn(xn)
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

    K_cat = torch.cat([kc, kb], dim=1).repeat_interleave(gqa_rep, dim=2)
    V_cat = torch.cat([vc, vb], dim=1).repeat_interleave(gqa_rep, dim=2)
    ao = F.scaled_dot_product_attention(
        q.transpose(1, 2), K_cat.transpose(1, 2), V_cat.transpose(1, 2),
        is_causal=False, scale=scale,
    ).transpose(1, 2).reshape(B_blk, cfg.num_attention_heads * cfg.head_dim)
    o = layer.self_attn.o_proj(ao)
    H = g4.df2_dynamic_conv2(o, da_post, layer.attention_conv.base_kernel[1], cfg.conv_group_size, H)

    xn = g4.rms_norm_df(H, layer.post_attention_layernorm, cfg.rms_norm_eps, cfg.use_gemma_norm)
    dm_pre, dm_post = layer.mlp_conv.pre_post_dyn(xn)
    xc = g4.df2_dynamic_conv2(xn, dm_pre, layer.mlp_conv.base_kernel[0], cfg.conv_group_size, None)
    m_out = layer.mlp(xc)
    H = g4.df2_dynamic_conv2(m_out, dm_post, layer.mlp_conv.base_kernel[1], cfg.conv_group_size, H)
    return H


def forward_block_from_kv_train(
    model: g4.DFlash2DraftNet,
    ctx_kvs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    anchor_pos: int,
    blk_embs: torch.Tensor,
    *,
    ndraft: int = 3,
    grad_checkpoint: bool = False,
    layer_runner: Callable[..., torch.Tensor] = _run_dflash2_layer,
) -> torch.Tensor:
    """
    Gradient-checkpointed equivalent of `DFlash2DraftNet.forward_block_from_kv`.
    Always runs full `block_size` (`8`) matching `dsp/spec_draft.c:838`, returning `H[1 : 1 + ndraft]`.
    """
    cfg = model.cfg
    B_blk = blk_embs.shape[0]
    H = blk_embs
    start_pos = max(0, anchor_pos - cfg.sliding_window)
    pos_blk = torch.arange(anchor_pos, anchor_pos + B_blk, device=H.device, dtype=torch.int64)
    use_ckpt = bool(grad_checkpoint and torch.is_grad_enabled() and H.requires_grad)

    # Ensure checkpoint root carries requires_grad when parameters require grad
    if grad_checkpoint and torch.is_grad_enabled() and not H.requires_grad:
        use_ckpt = any(p.requires_grad for p in model.layers.parameters())

    for l_idx, layer in enumerate(model.layers):
        kc_full, vc_full = ctx_kvs[l_idx]
        kc = kc_full[:, start_pos:anchor_pos]
        vc = vc_full[:, start_pos:anchor_pos]
        if use_ckpt:
            def _fn(h_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, _l=layer) -> torch.Tensor:
                return layer_runner(_l, h_in, k_in, v_in, pos_blk, cfg)
            H = torch_ckpt(_fn, H, kc, vc, use_reentrant=False)
        else:
            H = layer_runner(layer, H, kc, vc, pos_blk, cfg)

    return g4.rms_norm_df(H[1:1 + ndraft], model.norm, cfg.rms_norm_eps, cfg.use_gemma_norm)


# =============================================================================
# 2. SwiftOverlayBank — Zero-Duplicate In-Place 130-Matrix Attention Swap
# =============================================================================

class _SwiftLinearWrapper(nn.Module):
    """Drop-in replacement linear wrapper for Swift attention swap (handles `a8` activation)."""

    def __init__(self, weight: torch.Tensor, activation: str = "bf16") -> None:
        super().__init__()
        self.register_buffer("weight", weight, persistent=False)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if w.device != x.device or w.dtype != x.dtype:
            w = w.to(device=x.device, dtype=x.dtype)
        if self.activation == "a8":
            # Per-token symmetric INT8 activation fake-quant matching `fitq --activation a8`
            xf = x.float()
            amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = amax / 127.0
            xq = (torch.round(xf / scale).clamp(-127.0, 127.0) * scale).to(x.dtype)
            return F.linear(xq, w)
        return F.linear(x, w)


def harmony_tiled_to_hf_grouped_gdn(tid: int, w_f32: np.ndarray) -> np.ndarray:
    """Convert Harmony/GGUF tiled `[2, 16, 128]` GDN V-heads back to PyTorch HF grouped `[16, 2, 128]`."""
    if tid == swift_io.Q4_TID_GDN_QKV:
        out = np.ascontiguousarray(w_f32, dtype=np.float32).copy()
        out[4096:] = swift_io.gdn_vhead_tiled_to_grouped_axis0_np(out[4096:], 128)
        return out
    if tid == swift_io.Q4_TID_GDN_GATE:
        return swift_io.gdn_vhead_tiled_to_grouped_axis0_np(np.ascontiguousarray(w_f32, dtype=np.float32), 128)
    if tid == swift_io.Q4_TID_SSM_OUT:
        return swift_io.gdn_vhead_tiled_to_grouped_cols_np(np.ascontiguousarray(w_f32, dtype=np.float32), 128)
    return np.ascontiguousarray(w_f32, dtype=np.float32)


class SwiftOverlayBank:
    """
    Holds the 130 `Swift-Qwen4` attention projection weights in pinned/CPU BF16
    (`~2.38 GiB` total for full 40L Qwen4 -> `0` duplication of the 35B MoE trunk!)
    and swaps ONLY the 3 GDN or 4 QSA attention submodules in-place on any layer.

    Supports:
      - HF safetensors (`ukisai/Swift-Qwen4-35B-A3B`) — already HF grouped
      - Multi-shard GGUF (`ukisai/Swift-Qwen4-35B-A3B-GGUF`, `Q8_0/F16/BF16/F32`) — auto un-tiled!
      - Harmony `.q4sc` sidecar (`swift_attn_overlay*.q4sc` + `.json`) — dequant + inv-FWHT64 + un-tiled!
      - Direct in-memory dict (for CPU dry-run tests & mock teachers)
    """

    def __init__(
        self,
        weights_by_key: Dict[Tuple[int, str, str], torch.Tensor],
        *,
        source_desc: str = "in-memory",
        activation: str = "a8",
    ) -> None:
        self.weights_by_key = weights_by_key  # (layer_id, parent_attr, child_attr) -> CPU BF16 Tensor
        self.source_desc = source_desc
        self.activation = activation
        self.layers_covered = sorted({k[0] for k in weights_by_key})

    @property
    def num_matrices(self) -> int:
        return len(self.weights_by_key)

    @property
    def ram_mib(self) -> float:
        return sum(t.numel() * t.element_size() for t in self.weights_by_key.values()) / (1024.0 * 1024.0)

    @classmethod
    def from_source(
        cls,
        swift_paths: Sequence[Path],
        *,
        activation: str = "a8",
        store_dtype: torch.dtype = torch.bfloat16,
        layers: Optional[Sequence[int]] = None,
        fitq_repo: Optional[Path] = None,
    ) -> "SwiftOverlayBank":
        resolved = [Path(p).resolve() for p in swift_paths]
        if not resolved:
            raise ValueError("Empty swift_paths passed to SwiftOverlayBank.from_source")
        layer_list = list(layers) if layers is not None else list(range(swift_io.NUM_TRUNK_LAYERS))
        weights: Dict[Tuple[int, str, str], torch.Tensor] = {}

        # Case 1: Harmony `.q4sc` sidecar (+ `.q4sc.json`), incl. Wave-12 native `HVX_FITQ_T4` (`FTQ1`)
        if len(resolved) == 1 and resolved[0].is_file() and resolved[0].suffix.lower() == ".q4sc":
            q4sc_p = resolved[0]
            json_p = Path(str(q4sc_p) + ".json")
            if not json_p.is_file():
                raise FileNotFoundError(f"Missing companion sidecar metadata JSON: {json_p}")
            entries = json.loads(json_p.read_text(encoding="utf-8"))
            if isinstance(entries, dict):
                entries = [entries]
            by_tl = {(int(e["tid"]), int(e["layer"])): e for e in entries}
            with open(q4sc_p, "rb") as f:
                for lid in layer_list:
                    specs = QSA_PYTORCH_ATTRS if lid in swift_io.QSA_LAYERS else GDN_PYTORCH_ATTRS
                    for tid, p_attr, c_attr, exp_shape in specs:
                        if (tid, lid) not in by_tl:
                            raise KeyError(f"Sidecar {q4sc_p.name} missing (tid={tid}, layer={lid})")
                        e = by_tl[(tid, lid)]
                        f.seek(int(e["offset"]))
                        blob = f.read(int(e["nbytes"]))
                        fid = int(e["fmt_id"])
                        ebias = int(e.get("scale_exp_bias", swift_io.Q4_TILE32_EXP_BIAS))
                        sh = tuple(int(x) for x in e["shape"])
                        if sh != exp_shape:
                            raise ValueError(f"Sidecar shape mismatch on L{lid} {c_attr}: {sh} != {exp_shape}")
                        if fid == swift_io.Q4_QT_HVX_Q8_G64:
                            w = swift_io.dequant_matrix_q8_g64_tile32(blob, sh[0], sh[1], exp_bias=ebias)
                        elif fid == swift_io.Q4_QT_HVX_W6_G64:
                            w = swift_io.dequant_matrix_w6_g64_tile32(blob, sh[0], sh[1], exp_bias=ebias)
                        elif swift_io.Q4_QT_HVX_FITQ_T2 <= fid <= swift_io.Q4_QT_HVX_FITQ_T4:
                            w = swift_io.decode_ftq1_blob_f32_np(blob)
                            if tuple(w.shape) != exp_shape:
                                raise ValueError(
                                    f"Sidecar FTQ1 shape mismatch on L{lid} {c_attr}: {w.shape} != {exp_shape}"
                                )
                        elif fid == swift_io.Q4_QT_BF16:
                            w = swift_io.bf16_u16_to_f32_np(np.frombuffer(blob, dtype="<u2")).reshape(sh)
                        else:
                            raise ValueError(f"Unsupported .q4sc fmt_id={fid} on L{lid} {c_attr}")
                        if int(e.get("fwht", 0)) == 64:
                            apply_sign = bool(int(e.get("flags", 0)) & swift_io.Q4_TFLAG_FWHT_SIGNS)
                            w = swift_io.invert_fwht64_np(w, apply_sign=apply_sign)
                        # Harmony .q4sc is tiled -> un-tile GDN V-heads back to PyTorch HF grouped!
                        w_hf = harmony_tiled_to_hf_grouped_gdn(tid, w)
                        weights[(lid, p_attr, c_attr)] = torch.from_numpy(w_hf).to(dtype=store_dtype).contiguous()
            return cls(weights, source_desc=f"q4sc:{q4sc_p.name}", activation=activation)

        # Case 2: HF safetensors, multi-shard GGUF, or native FITQ archive via AttentionWeightSource
        src = swift_io.AttentionWeightSource(resolved, vhead_order="auto", fitq_repo=fitq_repo)
        try:
            for lid in layer_list:
                src.clear_cache()
                is_qsa = lid in swift_io.QSA_LAYERS
                specs = QSA_PYTORCH_ATTRS if is_qsa else GDN_PYTORCH_ATTRS
                subkeys = {
                    tid: sub for tid, _, sub, _ in (swift_io.QSA_ATTN_SPECS if is_qsa else swift_io.GDN_ATTN_SPECS)
                }
                for tid, p_attr, c_attr, exp_shape in specs:
                    # read_harmony_attention_f32 normalizes into Harmony tiled order;
                    # un-tile GDN V-heads back into PyTorch HF grouped `[16, 2, 128]` order!
                    w_tiled = src.read_harmony_attention_f32(lid, tid, exp_shape, subkeys[tid])
                    w_hf = harmony_tiled_to_hf_grouped_gdn(tid, w_tiled)
                    weights[(lid, p_attr, c_attr)] = torch.from_numpy(w_hf).to(dtype=store_dtype).contiguous()
            src_kind = src.kind
        finally:
            src.close()
        return cls(weights, source_desc=f"{src_kind}:{resolved[0].name}", activation=activation)

    @contextlib.contextmanager
    def swap_layer_context(
        self,
        layer: nn.Module,
        layer_id: int,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Iterator[int]:
        """In-place context manager replacing ONLY the attention projections of `layer` with Swift weights."""
        saved: List[Tuple[nn.Module, str, Any]] = []
        swapped = 0
        try:
            for (lid, p_attr, c_attr), w_cpu in self.weights_by_key.items():
                if lid != layer_id:
                    continue
                parent = getattr(layer, p_attr, None)
                if parent is None:
                    raise AttributeError(f"Layer {layer_id} missing submodule {p_attr!r} for Swift swap")
                if not hasattr(parent, c_attr):
                    raise AttributeError(f"Layer {layer_id}.{p_attr} missing projection {c_attr!r} for Swift swap")
                orig_mod = getattr(parent, c_attr)
                saved.append((parent, c_attr, orig_mod))
                w_dev = w_cpu.to(device=device, dtype=dtype, non_blocking=(device.type == "cuda"))
                setattr(parent, c_attr, _SwiftLinearWrapper(w_dev, activation=self.activation))
                swapped += 1
            yield swapped
        finally:
            for parent, c_attr, orig_mod in reversed(saved):
                setattr(parent, c_attr, orig_mod)

    @contextlib.contextmanager
    def swap_model_context(
        self,
        layers_seq: Sequence[nn.Module],
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Iterator[int]:
        """In-place swap across all covered layers of a resident teacher model, restoring Base on exit."""
        saved: List[Tuple[nn.Module, str, Any]] = []
        swapped = 0
        try:
            for (lid, p_attr, c_attr), w_cpu in self.weights_by_key.items():
                if lid >= len(layers_seq):
                    continue
                parent = getattr(layers_seq[lid], p_attr, None)
                if parent is None or not hasattr(parent, c_attr):
                    raise AttributeError(f"Resident teacher layer {lid} missing {p_attr}.{c_attr}")
                orig_mod = getattr(parent, c_attr)
                saved.append((parent, c_attr, orig_mod))
                w_dev = w_cpu.to(device=device, dtype=dtype, non_blocking=(device.type == "cuda"))
                setattr(parent, c_attr, _SwiftLinearWrapper(w_dev, activation=self.activation))
                swapped += 1
            yield swapped
        finally:
            for parent, c_attr, orig_mod in reversed(saved):
                setattr(parent, c_attr, orig_mod)


# =============================================================================
# 3. Track-2 Online Co-Resident Teacher Backends (0 GiB Tap Disk!)
# =============================================================================

@dataclasses.dataclass
class OnlineTeacherBatch:
    """In-RAM online teacher tap + target distribution batch (0 GiB disk)."""
    input_ids: torch.Tensor          # [B, S] int64 (CPU)
    domains: List[str]               # len B
    modes: List[str]                 # len B, each in {"base", "swift"}
    taps: torch.Tensor               # [B, S, num_taps * D] BF16 (CPU)
    target_greedy: torch.Tensor      # [B, S] int64 (CPU)
    target_top_ids: torch.Tensor     # [B, S, K_top] int32 (CPU)
    target_top_logits: torch.Tensor  # [B, S, K_top] fp16 (CPU)
    elapsed_sec: float = 0.0


class OnlineTeacherBase:
    """Abstract interface yielding online Base + Swift teacher batches without writing taps to disk."""

    def embed_tokens(self, token_ids: Sequence[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        raise NotImplementedError

    def lm_head_weight(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        raise NotImplementedError

    def generate_batch(
        self,
        input_ids: torch.Tensor,
        domains: Sequence[str],
        modes: Sequence[str],
        *,
        top_k: int = 64,
        micro_bs: int = 2,
        dump_final_hidden: Optional[Path] = None,
        dump_final_hidden_count: int = 2048,
    ) -> OnlineTeacherBatch:
        raise NotImplementedError

    def release_trunk_weights(self) -> None:
        """Optionally free teacher layer/HxFile/Swift trunk memory while keeping embed_tokens & lm_head."""
        pass

    def close(self) -> None:
        pass


def slice_teacher_batch(batch: OnlineTeacherBatch, start: int, end: int) -> OnlineTeacherBatch:
    """Return a zero-copy contiguous row slice `[start:end]` of an `OnlineTeacherBatch`."""
    return OnlineTeacherBatch(
        input_ids=batch.input_ids[start:end],
        domains=list(batch.domains[start:end]),
        modes=list(batch.modes[start:end]),
        taps=batch.taps[start:end],
        target_greedy=batch.target_greedy[start:end],
        target_top_ids=batch.target_top_ids[start:end],
        target_top_logits=batch.target_top_logits[start:end],
        elapsed_sec=0.0,
    )


def _save_subsampled_final_hidden(
    dump_chunks: Sequence[torch.Tensor],
    dump_path: Path,
    target_cnt: int,
) -> None:
    """Save evenly subsampled FP32 V5-A base final hidden states `[N, D]` for `measure_v5a_lmhead_cert_ceiling.py`."""
    if not dump_chunks:
        return
    h_cat = torch.cat(list(dump_chunks), dim=0)
    if h_cat.shape[0] > target_cnt:
        sel = torch.linspace(0, h_cat.shape[0] - 1, steps=target_cnt).round().long()
        h_cat = h_cat.index_select(0, sel)
    h_cat = h_cat.float().contiguous()
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hidden": h_cat, "source": "v5a_base_final"}, str(dump_path))
    print(f"[codistill] Dumped {tuple(h_cat.shape)} FP32 V5-A base final hidden states -> {dump_path}", flush=True)


class FitqOnlineCoResidentTeacher(OnlineTeacherBase):
    """
    Production A100 80 GB Track-2 Co-Resident `V5-A` Teacher (`~20-25 GiB` flat VRAM, `0 GiB` tap disk).

    For every online super-batch containing BOTH Base (`60%`) and Swift (`40%`) prompts:
      - Streams layers `0..39` ONCE via `fitq.convert.arch.load_arch` + `LayerPrefetcher` +
        `ple_ctx` + `HxFile` + `_apply_hx_layer`, clearing `a8` memo + CUDA cache every layer.
      - Inside each layer `l`, runs the Base slice directly, swaps ONLY layer `l`'s 3 GDN or 4 QSA
        attention projections in-place via `SwiftOverlayBank` (`~5 ms`), runs the Swift slice, and
        immediately drops `layer` (`0` duplicate 35B MoE weights!).
      - Captures exact `[20, 24, 28, 32, 36]` `block_input` taps + quantized `lm_head` top-K logits!
    """

    def __init__(
        self,
        *,
        fitq_repo_dir: Path,
        model_dir: Path,
        fitq_model_dir: Path,
        swift_bank: Optional[SwiftOverlayBank],
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
        hx_device: Optional[torch.device] = None,
        lm_chunk_tokens: int = 128,
        activation: str = "a8",
        tap_layers: Tuple[int, ...] = TAP_LAYERS_0BASED,
        hidden_dim: int = 2048,
    ) -> None:
        repo_s = str(fitq_repo_dir.resolve())
        if repo_s not in sys.path:
            sys.path.insert(0, repo_s)
        from fitq.convert.arch import load_arch  # type: ignore[import-not-found]
        from fitq.eval import _apply_hx_layer  # type: ignore[import-not-found]
        try:
            from fitq.convert.a8 import clear_a8_memo as _clear_a8_memo  # type: ignore[import-not-found]
        except Exception:
            _clear_a8_memo = None
        try:
            from fitq.convert.runner import LayerPrefetcher as _LayerPrefetcher  # type: ignore[import-not-found]
        except Exception:
            _LayerPrefetcher = None
        try:
            from fitq.convert.runner import ple_ctx as _ple_ctx  # type: ignore[import-not-found]
        except Exception:
            _ple_ctx = None
        try:
            from fitq.convert.runner import free_cuda_mem as _free_cuda_mem  # type: ignore[import-not-found]
        except Exception:
            _free_cuda_mem = None

        self._apply_hx_layer = _apply_hx_layer
        self._clear_a8_memo = _clear_a8_memo
        self._LayerPrefetcher = _LayerPrefetcher
        self._ple_ctx = _ple_ctx
        self._free_cuda_mem = _free_cuda_mem
        self.device = device
        self.lm_chunk_tokens = max(16, int(lm_chunk_tokens))
        if dtype is None:
            resolved_dt, _, _ = resolve_amp_dtype("bf16", device, quiet=True)
            self.dtype = resolved_dt if resolved_dt in (torch.bfloat16, torch.float16) else torch.float32
        else:
            self.dtype = dtype
        self.activation = activation
        self.tap_layers = tap_layers
        self.tap_map = {lid: i for i, lid in enumerate(tap_layers)}
        self.hidden_dim = hidden_dim
        self.swift_bank = swift_bank

        # On 16 GB GPUs (e.g. V100 16 GB), keep HxFile backing store on CPU so cuda:0 stays strictly <= 14 GiB!
        if hx_device is None:
            if device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 20 * (1024 ** 3):
                hx_dev = torch.device("cpu")
            else:
                hx_dev = device
        else:
            hx_dev = hx_device
        self.hx_device = hx_dev

        # Force writable CPU copies in `fitq-ac` (`expert_source = "copy"`) to prevent
        # `PROT_READ` safetensors mmap SIGSEGV during layer build / `_apply_hx_layer`!
        load_sig = inspect.signature(load_arch).parameters
        arch_kw: Dict[str, Any] = {"device": device, "dtype": self.dtype}
        if "expert_source" in load_sig:
            arch_kw["expert_source"] = "copy"
        self.arch = load_arch(str(model_dir), **arch_kw)
        if hasattr(self.arch, "expert_source"):
            self.arch.expert_source = "copy"
        self.takes_app = "app" in inspect.signature(self.arch.run_layer).parameters
        self.hx = g4._open_hx_file(fitq_model_dir, device=hx_dev)
        self.lin_names = self.hx.linear_names()

        # Keep embed_tokens on CPU (~0.95 GiB), quantized V5-A lm_head on teacher GPU (~0.95 GiB),
        # and cache cross-GPU copies (e.g. cuda:1 drafter GPU) to avoid repeated PCIe transfers!
        self._emb_cpu, head_cpu = g4.load_target_embed_and_lm_head(model_dir, fitq_model_dir, fitq_repo_dir)
        self._lm_head_dev = head_cpu.to(device=device, dtype=self.dtype)
        self._lm_head_cache: Dict[Tuple[str, torch.dtype], torch.Tensor] = {
            (str(device), self.dtype): self._lm_head_dev,
        }
        del head_cpu

    def _run_l(self, layer: nn.Module, l_idx: int, x_in: torch.Tensor, id_in: torch.Tensor) -> torch.Tensor:
        if self.takes_app:
            return self.arch.run_layer(layer, l_idx, x_in, id_in, app=0)
        return self.arch.run_layer(layer, l_idx, x_in, id_in)

    def _cleanup_layer_mem(self) -> None:
        if self._clear_a8_memo is not None:
            self._clear_a8_memo()
        gc.collect()
        if self.device.type == "cuda":
            if self._free_cuda_mem is not None:
                try:
                    self._free_cuda_mem(self.device)
                    return
                except TypeError:
                    self._free_cuda_mem()
                    return
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    def embed_tokens(self, token_ids: Sequence[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        idx = torch.tensor(token_ids, dtype=torch.long)
        return self._emb_cpu[idx].to(device=device, dtype=dtype, non_blocking=(device.type == "cuda"))

    def lm_head_weight(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), dtype)
        cached = self._lm_head_cache.get(key)
        if cached is not None:
            return cached
        w = self._lm_head_dev.to(device=device, dtype=dtype)
        self._lm_head_cache[key] = w
        return w

    def generate_batch(
        self,
        input_ids: torch.Tensor,
        domains: Sequence[str],
        modes: Sequence[str],
        *,
        top_k: int = 64,
        micro_bs: int = 2,
        dump_final_hidden: Optional[Path] = None,
        dump_final_hidden_count: int = 2048,
    ) -> OnlineTeacherBatch:
        if self.arch is None or self.hx is None:
            raise RuntimeError("Teacher trunk weights were already released via release_trunk_weights()")
        t0 = time.perf_counter()
        B, S = int(input_ids.shape[0]), int(input_ids.shape[1])
        base_idxs = [i for i, m in enumerate(modes) if m == "base"]
        swift_idxs = [i for i, m in enumerate(modes) if m == "swift"]
        if swift_idxs and self.swift_bank is None:
            raise RuntimeError("Swift mode requested in batch but no SwiftOverlayBank was loaded")

        ids_cpu = input_ids.cpu().long()
        taps_cpu = torch.empty((B, S, len(self.tap_layers) * self.hidden_dim), dtype=self.dtype, device="cpu")
        target_greedy = torch.empty((B, S), dtype=torch.long, device="cpu")
        target_top_ids = torch.empty((B, S, top_k), dtype=torch.int32, device="cpu")
        target_top_logits = torch.empty((B, S, top_k), dtype=torch.float16, device="cpu")
        h_cpu = torch.empty((B, S, self.arch.W), dtype=self.dtype, device="cpu")

        n_layers = int(self.arch.n_layers)
        use_pf = (
            self._LayerPrefetcher is not None
            and hasattr(self.arch, "read_layer")
            and hasattr(self.arch, "build_layer")
            and "raw" in inspect.signature(self.arch.build_layer).parameters
        )

        with torch.no_grad():
            for i0 in range(0, B, micro_bs):
                i1 = min(B, i0 + micro_bs)
                h_cpu[i0:i1] = self.arch.embed(ids_cpu[i0:i1]).to("cpu")

            prefetcher = None
            if use_pf and self._LayerPrefetcher is not None:
                prefetcher = self._LayerPrefetcher(self.arch, read_threads=4, thread_prefix="codistill-teacher")
                prefetcher.prefetch(0)

            try:
                for l_idx in range(n_layers):
                    t_l0 = time.perf_counter()
                    p_cm = (
                        self._ple_ctx(self.arch, [l_idx], ids_cpu)
                        if self._ple_ctx is not None
                        else contextlib.nullcontext()
                    )
                    with p_cm:
                        nxt = (l_idx + 1) if (l_idx + 1) < n_layers else None
                        layer = prefetcher.build(l_idx, nxt) if prefetcher is not None else self.arch.build_layer(l_idx)
                        self._apply_hx_layer(self.arch, layer, l_idx, self.hx, self.lin_names, activation=self.activation)

                        def _run_subset(idxs: List[int]) -> None:
                            if not idxs:
                                return
                            hook_h = None
                            cap_chunks: List[torch.Tensor] = []
                            is_tap = l_idx in self.tap_map
                            slot = self.tap_map[l_idx] if is_tap else -1
                            if is_tap:
                                hook_h = g4.attach_block_input_tap_hook(
                                    layer, cap_chunks, store_dtype=self.dtype, hidden_dim=self.hidden_dim
                                )
                            try:
                                for j0 in range(0, len(idxs), micro_bs):
                                    sub = idxs[j0:j0 + micro_bs]
                                    sub_t = torch.tensor(sub, dtype=torch.long)
                                    x_dev = h_cpu[sub_t].to(self.device, non_blocking=True)
                                    out_dev = self._run_l(layer, l_idx, x_dev, ids_cpu[sub_t])
                                    h_cpu[sub_t] = out_dev.to("cpu")
                                    del x_dev, out_dev
                                    if is_tap and cap_chunks:
                                        mb_tap = cap_chunks[0] if len(cap_chunks) == 1 else torch.cat(cap_chunks, dim=0)
                                        cap_chunks.clear()
                                        for local_k, row_i in enumerate(sub):
                                            taps_cpu[row_i, :, slot * self.hidden_dim:(slot + 1) * self.hidden_dim] = mb_tap[local_k]
                                        del mb_tap
                            finally:
                                if hook_h is not None:
                                    hook_h.remove()

                        # Pass 1: V5-A Base slice (untouched fitq weights)
                        _run_subset(base_idxs)
                        if self._clear_a8_memo is not None:
                            self._clear_a8_memo()
                        # Pass 2: V5-A Swift slice (in-place 3/4 attention matrix swap, 0 MoE reload!)
                        if swift_idxs and self.swift_bank is not None:
                            with self.swift_bank.swap_layer_context(layer, l_idx, device=self.device, dtype=self.dtype):
                                _run_subset(swift_idxs)
                            if self._clear_a8_memo is not None:
                                self._clear_a8_memo()

                        del layer

                    # Clear a8 memo + reclaim layer VRAM EVERY layer (prevents +2.5 GiB/layer leak!)
                    self._cleanup_layer_mem()
                    if l_idx == 0 or (l_idx + 1) % 4 == 0 or l_idx == n_layers - 1:
                        vram_gib = (
                            torch.cuda.memory_allocated(self.device) / float(1024 ** 3)
                            if self.device.type == "cuda"
                            else 0.0
                        )
                        print(
                            f"  [codistill] teacher sweep layer {l_idx + 1}/{n_layers} "
                            f"({time.perf_counter() - t_l0:.1f}s, vram={vram_gib:.1f}GiB)",
                            flush=True,
                        )
            finally:
                if prefetcher is not None:
                    prefetcher.close()
                if self._clear_a8_memo is not None:
                    self._clear_a8_memo()

            head_w = self._lm_head_dev
            c_step = min(128, self.lm_chunk_tokens)
            base_set = set(base_idxs)
            want_dump = (
                dump_final_hidden is not None
                and len(base_idxs) > 0
                and int(dump_final_hidden_count) > 0
            )
            dump_chunks: List[torch.Tensor] = []
            target_dump_cnt = min(int(dump_final_hidden_count), len(base_idxs) * S) if want_dump else 0
            row_tok_idx: Optional[torch.Tensor] = None
            if want_dump:
                per_row_cnt = max(1, math.ceil(float(target_dump_cnt) / float(len(base_idxs))))
                row_tok_idx = torch.linspace(0, S - 1, steps=min(S, per_row_cnt)).round().long()

            for r_idx in range(B):
                fin_r = self.arch.final(h_cpu[r_idx:r_idx + 1].to(self.device)).squeeze(0)
                if want_dump and (r_idx in base_set) and row_tok_idx is not None:
                    dump_chunks.append(fin_r.index_select(0, row_tok_idx.to(fin_r.device)).detach().float().cpu())
                for c0 in range(0, S, c_step):
                    c1 = min(S, c0 + c_step)
                    lgs = F.linear(fin_r[c0:c1].to(head_w.dtype), head_w).float()
                    tv, ti = torch.topk(lgs, k=min(top_k, lgs.shape[-1]), dim=-1, sorted=True)
                    target_greedy[r_idx, c0:c1] = ti[:, 0].cpu()
                    target_top_ids[r_idx, c0:c1] = ti.to(torch.int32).cpu()
                    target_top_logits[r_idx, c0:c1] = tv.clamp(-65504.0, 65504.0).to(torch.float16).cpu()
                    del lgs, tv, ti
                del fin_r

            del h_cpu
            if want_dump and dump_final_hidden is not None:
                _save_subsampled_final_hidden(dump_chunks, Path(dump_final_hidden), target_dump_cnt)
                del dump_chunks

        self._cleanup_layer_mem()
        return OnlineTeacherBatch(
            input_ids=ids_cpu,
            domains=list(domains),
            modes=list(modes),
            taps=taps_cpu,
            target_greedy=target_greedy,
            target_top_ids=target_top_ids,
            target_top_logits=target_top_logits,
            elapsed_sec=round(time.perf_counter() - t0, 3),
        )

    def release_trunk_weights(self) -> None:
        """Free HxFile, arch, and SwiftOverlayBank after 1-sweep RAM cache; keep _emb_cpu & _lm_head_dev!"""
        if self.hx is not None:
            try:
                self.hx.close()
            except Exception:
                pass
            self.hx = None
        self.lin_names = {}
        self.arch = None
        self.swift_bank = None
        self._cleanup_layer_mem()

    def close(self) -> None:
        self.release_trunk_weights()
        self._lm_head_cache.clear()
        gc.collect()
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()


class ModuleOnlineCoResidentTeacher(OnlineTeacherBase):
    """
    Resident `nn.Module` Co-Resident Teacher (for BF16+fake-quantized teacher hooks OR
    fast CPU mock dry-runs). Swaps attention weights in-place via `SwiftOverlayBank`.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        layers_attr: Sequence[nn.Module],
        forward_fn: Callable[[torch.Tensor, Dict[int, List[torch.Tensor]]], torch.Tensor],
        swift_bank: Optional[SwiftOverlayBank],
        tap_layers: Tuple[int, ...],
        hidden_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self._emb = embed_weight.detach().to(device="cpu", dtype=dtype)
        self._lm_head = lm_head_weight.detach().to(device=device, dtype=dtype)
        self.layers_seq = layers_attr
        self.forward_fn = forward_fn
        self.swift_bank = swift_bank
        self.tap_layers = tap_layers
        self.hidden_dim = hidden_dim
        self.device = device
        self.dtype = dtype

    def embed_tokens(self, token_ids: Sequence[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self._emb[torch.tensor(token_ids, dtype=torch.long)].to(device=device, dtype=dtype)

    def lm_head_weight(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self._lm_head.to(device=device, dtype=dtype)

    def generate_batch(
        self,
        input_ids: torch.Tensor,
        domains: Sequence[str],
        modes: Sequence[str],
        *,
        top_k: int = 64,
        micro_bs: int = 4,
        dump_final_hidden: Optional[Path] = None,
        dump_final_hidden_count: int = 2048,
    ) -> OnlineTeacherBatch:
        t0 = time.perf_counter()
        B, S = int(input_ids.shape[0]), int(input_ids.shape[1])
        V = int(self._lm_head.shape[0])
        k_eff = min(top_k, V)
        taps_cpu = torch.empty((B, S, len(self.tap_layers) * self.hidden_dim), dtype=self.dtype, device="cpu")
        target_greedy = torch.empty((B, S), dtype=torch.long, device="cpu")
        target_top_ids = torch.empty((B, S, k_eff), dtype=torch.int32, device="cpu")
        target_top_logits = torch.empty((B, S, k_eff), dtype=torch.float16, device="cpu")

        base_idxs = [i for i, m in enumerate(modes) if m == "base"]
        swift_idxs = [i for i, m in enumerate(modes) if m == "swift"]

        want_dump = (
            dump_final_hidden is not None
            and len(base_idxs) > 0
            and int(dump_final_hidden_count) > 0
        )
        dump_chunks: List[torch.Tensor] = []
        target_dump_cnt = min(int(dump_final_hidden_count), len(base_idxs) * S) if want_dump else 0
        row_tok_idx: Optional[torch.Tensor] = None
        if want_dump:
            per_row_cnt = max(1, math.ceil(float(target_dump_cnt) / float(len(base_idxs))))
            row_tok_idx = torch.linspace(0, S - 1, steps=min(S, per_row_cnt)).round().long()

        def _eval_indices(idxs: List[int], *, collect_dump: bool = False) -> None:
            if not idxs:
                return
            with torch.no_grad():
                for j0 in range(0, len(idxs), micro_bs):
                    sub = idxs[j0:j0 + micro_bs]
                    sub_ids = input_ids[sub].to(self.device)
                    tap_store: Dict[int, List[torch.Tensor]] = {lid: [] for lid in self.tap_layers}
                    fin_h = self.forward_fn(sub_ids, tap_store)  # [mb, S, D]
                    lgs = F.linear(fin_h.float(), self._lm_head.float())  # [mb, S, V]
                    tv, ti = torch.topk(lgs, k=k_eff, dim=-1, sorted=True)
                    for local_k, row_i in enumerate(sub):
                        if collect_dump and row_tok_idx is not None:
                            dump_chunks.append(
                                fin_h[local_k].index_select(0, row_tok_idx.to(fin_h.device)).detach().float().cpu()
                            )
                        for slot, lid in enumerate(self.tap_layers):
                            t_blk = tap_store[lid][0][local_k].to(device="cpu", dtype=self.dtype)
                            taps_cpu[row_i, :, slot * self.hidden_dim:(slot + 1) * self.hidden_dim] = t_blk
                        target_greedy[row_i] = ti[local_k, :, 0].cpu()
                        target_top_ids[row_i] = ti[local_k].to(torch.int32).cpu()
                        target_top_logits[row_i] = tv[local_k].clamp(-65504.0, 65504.0).to(torch.float16).cpu()

        _eval_indices(base_idxs, collect_dump=want_dump)
        if want_dump and dump_final_hidden is not None:
            _save_subsampled_final_hidden(dump_chunks, Path(dump_final_hidden), target_dump_cnt)
        if swift_idxs:
            if self.swift_bank is None:
                raise RuntimeError("Swift mode requested without SwiftOverlayBank")
            with self.swift_bank.swap_model_context(self.layers_seq, device=self.device, dtype=self.dtype):
                _eval_indices(swift_idxs, collect_dump=False)

        return OnlineTeacherBatch(
            input_ids=input_ids.cpu().long(),
            domains=list(domains),
            modes=list(modes),
            taps=taps_cpu,
            target_greedy=target_greedy,
            target_top_ids=target_top_ids,
            target_top_logits=target_top_logits,
            elapsed_sec=round(time.perf_counter() - t0, 3),
        )


# =============================================================================
# 4. Algorithmic Core: `dpace` + `AdaFlash` Hybrid KL + `Draft-OPD` Replay
# =============================================================================

def compute_dpace_weights(ndraft: int, gamma: float = 2.5, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Exact `dpace` exponential position decay weights over draft slots `i in 0..ndraft-1`:
      w_i = exp(-i / gamma) / sum_j exp(-j / gamma)
    Note: `gamma = 2.5` gives decay ratio `exp(-1/2.5) = 0.6703` per slot, matching
    the exact first-order acceptance-length gradient `d(AL)/d(log p_i) ~ p^i`.
    """
    if ndraft <= 0:
        raise ValueError(f"ndraft must be > 0, got {ndraft}")
    if gamma <= 0.0:
        w = torch.ones(ndraft, dtype=torch.float32, device=device)
    else:
        idx = torch.arange(ndraft, dtype=torch.float32, device=device)
        w = torch.exp(-idx / float(gamma))
    return w / w.sum()


def compute_adaflash_hybrid_loss(
    student_logits: torch.Tensor,         # [ndraft, V] float32
    target_greedy_toks: torch.Tensor,     # [ndraft] int64
    target_top_ids: torch.Tensor,         # [ndraft, K_top] int64
    target_top_logits: torch.Tensor,      # [ndraft, K_top] float32
    slot_weights: torch.Tensor,           # [ndraft] float32 (dpace, sum=1)
    *,
    ce_weight: float = 0.35,
    kl_weight: float = 0.65,
    rkl_weight: float = 0.25,
    rkl_clip: float = 5.0,
    kl_temp: float = 1.0,
    ada_conf_gate: bool = True,
    rkl_mode: str = "clipped",
    skew_alpha: float = 0.10,
    eal_weight: float = 0.0,
    eal_temp: float = 1.0,
    wtv_weight: float = 0.0,
    wtv_temp: float = 1.0,
    margin_weight: float = 0.0,
    margin_delta: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute `dpace`-weighted acceptance-oriented composite loss:
      - `L_ce`:     full-vocab cross-entropy on exact verifier greedy token
      - `L_fkl`:    full-vocab forward KL `KL(p_T || q_S)` over teacher top-K support
      - `L_rkl`:    clipped reverse KL (`rkl_mode="clipped"`) OR smooth skewed-reverse KL
                    (`rkl_mode="skewed"`, `KL(q_S || alpha*p_T + (1-alpha)*q_S)`)
      - `L_eal`:    optional differentiable Expected Accepted Length surrogate (`eal_weight`)
      - `L_margin`: optional top-1 vs hardest-negative pairwise margin loss (`margin_weight`)
    """
    t = max(float(kl_temp), 1e-4)
    z_s = student_logits.float()
    log_q_full = F.log_softmax(z_s, dim=-1)  # [ndraft, V]

    # 1. Full-vocab exact greedy CE
    ce_slot = F.nll_loss(log_q_full, target_greedy_toks, reduction="none")  # [ndraft]
    loss_ce = (ce_slot * slot_weights).sum()

    # 2. Temperature-scaled teacher top-K distribution
    t_lgs = target_top_logits.float() / t
    log_p_t = F.log_softmax(t_lgs, dim=-1)    # [ndraft, K]
    p_t = torch.exp(log_p_t)                  # [ndraft, K]

    # Full-vocab student log-probs gathered at teacher top-K indices (penalizes leakage outside top-K!)
    log_q_full_t = F.log_softmax(z_s / t, dim=-1) if t != 1.0 else log_q_full
    log_q_on_t = log_q_full_t.gather(-1, target_top_ids)  # [ndraft, K]

    # Forward KL (mode-covering)
    fkl_slot = (p_t * (log_p_t - log_q_on_t)).sum(dim=-1).clamp(min=0.0) * (t * t)
    loss_fkl = (fkl_slot * slot_weights).sum()

    # 3. Reverse KL (`clipped` AdaFlash or smooth `skewed` reverse KL)
    z_s_sub = z_s.gather(-1, target_top_ids) / t
    log_q_sub = F.log_softmax(z_s_sub, dim=-1)
    if rkl_mode == "skewed":
        rkl_slot = v6a.compute_skewed_reverse_kl_slot(log_q_sub, log_p_t, skew_alpha=skew_alpha, temp=t)
    else:
        q_sub = torch.exp(log_q_sub)
        log_ratio = torch.clamp(log_q_sub - log_p_t, min=-float(rkl_clip), max=float(rkl_clip))
        rkl_raw = (q_sub * log_ratio).sum(dim=-1) * (t * t)
        rkl_slot = torch.where(rkl_raw > 0.0, rkl_raw, F.softplus(rkl_raw, beta=4.0))

    if ada_conf_gate:
        conf = p_t[:, 0].detach().clamp(0.10, 1.0)  # teacher top-1 confidence per slot
        beta_slot = float(rkl_weight) * conf
    else:
        beta_slot = torch.full_like(slot_weights, float(rkl_weight))

    hybrid_kl_slot = (1.0 - beta_slot) * fkl_slot + beta_slot * rkl_slot
    loss_kl = (hybrid_kl_slot * slot_weights).sum()
    loss_rkl = (rkl_slot * slot_weights).sum()

    total = float(ce_weight) * loss_ce + float(kl_weight) * loss_kl

    # 4. Optional Differentiable EAL Surrogate
    eal_val = 0.0
    eal_toks = 0.0
    if float(eal_weight) > 0.0:
        loss_eal, eal_toks = v6a.compute_eal_surrogate_loss(z_s, target_greedy_toks, eal_temp=eal_temp)
        total = total + float(eal_weight) * loss_eal
        eal_val = float(loss_eal.detach().item())

    # 4b. Optional Window Total Variation (WTV, arXiv:2609.24150) for T > 0 Coupled Sampling parity
    wtv_val = 0.0
    wtv_toks = 0.0
    if float(wtv_weight) > 0.0:
        loss_wtv, wtv_toks = v6a.compute_wtv_loss(z_s, target_top_ids, target_top_logits, wtv_temp=wtv_temp)
        total = total + float(wtv_weight) * loss_wtv
        wtv_val = float(loss_wtv.detach().item())

    # 5. Optional Top-1 vs Hardest-Negative Pairwise Margin Loss
    margin_val = 0.0
    gap_val = 0.0
    if float(margin_weight) > 0.0:
        loss_margin, gap_val = v6a.compute_top1_margin_loss(
            z_s, target_greedy_toks, slot_weights, margin_delta=margin_delta
        )
        total = total + float(margin_weight) * loss_margin
        margin_val = float(loss_margin.detach().item())

    metrics = {
        "loss_ce": float(loss_ce.detach().item()),
        "loss_fkl": float(loss_fkl.detach().item()),
        "loss_rkl": float(loss_rkl.detach().item()),
        "loss_eal": eal_val,
        "eal_tokens": eal_toks,
        "loss_wtv": wtv_val,
        "wtv_tokens": wtv_toks,
        "loss_margin": margin_val,
        "mean_margin": gap_val,
    }
    return total, metrics


def compute_selector_bigram_loss(
    model: g4.DFlash2DraftNet,
    fn: torch.Tensor,                      # [ndraft, D]
    student_logits: torch.Tensor,          # [ndraft, V] (detached for candidate selection)
    anchor_tok: int,
    target_greedy_toks: torch.Tensor,      # [ndraft] int64
    slot_weights: torch.Tensor,            # [ndraft] float32
) -> torch.Tensor:
    """Exact `CandidateSelector` top-16 conditional bigram CE matching `dsp/spec_draft.c`."""
    ndraft = fn.shape[0]
    topk = min(model.cfg.selector_top_k, student_logits.shape[-1])
    u_val, u_idx = torch.topk(student_logits.detach().float(), k=topk, dim=-1, sorted=True)
    hp_w_dtype = model.candidate_selector.hidden_projection.weight.dtype
    hp = model.candidate_selector.hidden_projection(fn.to(dtype=hp_w_dtype)).float()  # [ndraft, R]
    pred_cb = model.candidate_selector.predecessor_codebook
    succ_cb = model.candidate_selector.successor_codebook

    sel_terms: List[torch.Tensor] = []
    prev_tok = int(anchor_tok)
    for si in range(ndraft):
        y_true = int(target_greedy_toks[si].item())
        cands = u_idx[si]
        hits = (cands == y_true).nonzero(as_tuple=False)
        if hits.numel() > 0:
            lbl = hits[0, 0]
            vp = pred_cb[prev_tok].to(device=fn.device, dtype=torch.float32) * hp[si]
            s_rows = succ_cb[cands.to(device=succ_cb.device)].to(device=fn.device, dtype=torch.float32)
            sc = u_val[si] + (s_rows @ vp)
            sel_terms.append(F.cross_entropy(sc.unsqueeze(0), lbl.unsqueeze(0)) * slot_weights[si])
        prev_tok = y_true
    if not sel_terms:
        return torch.zeros((), device=fn.device, dtype=torch.float32)
    return torch.stack(sel_terms).sum()


@dataclasses.dataclass
class HardAnchorReplayItem:
    """Compact in-RAM Draft-OPD hard-anchor record (0 B disk!)."""
    mode: str                        # "base" or "swift"
    domain: str
    ctx_taps_win: torch.Tensor       # [win_len, 5*D] BF16 CPU (ends at local anchor_pos)
    local_anchor_pos: int            # == win_len
    anchor_tok: int
    target_greedy: torch.Tensor      # [ndraft] int64 CPU
    target_top_ids: torch.Tensor     # [ndraft, K_top] int32 CPU
    target_top_logits: torch.Tensor  # [ndraft, K_top] fp16 CPU
    disagreement_score: float        # higher = harder disagreement


class DraftOPDReplayBuffer:
    """
    Bounded in-RAM `Draft-OPD` online error-position replay buffer (`0 B` disk).
    Maintains balanced Base and Swift rings so cross-step replay never starves either mode.
    """

    def __init__(self, max_cap: int = 64) -> None:
        self.max_cap = max(2, int(max_cap))
        half = max(1, self.max_cap // 2)
        self.rings: Dict[str, Deque[HardAnchorReplayItem]] = {
            "base": collections.deque(maxlen=half),
            "swift": collections.deque(maxlen=self.max_cap - half),
        }

    def add(self, item: HardAnchorReplayItem) -> None:
        key = "swift" if item.mode == "swift" else "base"
        self.rings[key].append(item)

    def __len__(self) -> int:
        return len(self.rings["base"]) + len(self.rings["swift"])

    def sample(self, n: int, rng: np.random.Generator, swift_ratio: float = 0.40) -> List[HardAnchorReplayItem]:
        if n <= 0 or len(self) == 0:
            return []
        out: List[HardAnchorReplayItem] = []
        n_sw = min(len(self.rings["swift"]), int(round(n * swift_ratio)))
        n_ba = min(len(self.rings["base"]), n - n_sw)
        rem = n - (n_sw + n_ba)
        if rem > 0:
            add_ba = min(rem, len(self.rings["base"]) - n_ba)
            n_ba += add_ba
            rem -= add_ba
        if rem > 0:
            add_sw = min(rem, len(self.rings["swift"]) - n_sw)
            n_sw += add_sw

        for mode_k, cnt in (("base", n_ba), ("swift", n_sw)):
            pool = list(self.rings[mode_k])
            if cnt <= 0 or not pool:
                continue
            weights = np.array([max(0.1, it.disagreement_score) for it in pool], dtype=np.float64)
            probs = weights / weights.sum()
            chosen = rng.choice(len(pool), size=cnt, replace=False, p=probs)
            for idx in chosen:
                out.append(pool[int(idx)])
        return out


def select_draft_opd_anchors(
    model: g4.DFlash2DraftNet,
    ctx_taps: torch.Tensor,          # [S, 5*D] on device
    inp_ids: torch.Tensor,           # [S] CPU int64
    tgt_gr: torch.Tensor,            # [S] CPU int64
    embed_fn: Callable[[Sequence[int]], torch.Tensor],
    lm_w_dev: torch.Tensor,          # [V, D] on device
    cand_positions: Sequence[int],
    *,
    n_select: int,
    ndraft: int,
    error_frac: float,
    rng: np.random.Generator,
    lm_chunk_tokens: int = 256,
) -> Tuple[List[int], List[Tuple[int, float]], float]:
    """
    `Draft-OPD` online error-position scorer (strictly chunked to `<= lm_chunk_tokens`
    so `[T, 248320]` logits never spike VRAM on 16 GB GPUs!):
      - Probes `cand_positions` in `torch.no_grad()` using the current drafter.
      - Computes exact slot-wise disagreement score `(ndraft - matched_prefix) + (1 - s1_hit)`
        against the `V5-A` teacher greedy targets.
      - Selects `error_frac` hardest disagreement anchors + `(1 - error_frac)` diverse
        anchors (preventing catastrophic forgetting on already-aligned positions).
    Returns `(selected_positions, hard_scored_list[(pos, score)], probe_s1_error_rate)`.
    """
    if not cand_positions:
        return [], [], 0.0
    cfg = model.cfg
    was_training = model.training
    model.eval()

    scored: List[Tuple[int, float, bool]] = []  # (pos, disagreement_score, is_error)
    with torch.no_grad():
        kvs = model.precompute_ctx_kv(ctx_taps)
        fn_list: List[torch.Tensor] = []
        for pos in cand_positions:
            anchor_tok = int(inp_ids[pos].item())
            blk_toks = [anchor_tok] + [cfg.mask_token_id] * (cfg.block_size - 1)
            blk_embs = embed_fn(blk_toks)
            fn_list.append(model.forward_block_from_kv(kvs, pos, blk_embs, ndraft=ndraft))
        # Chunked lm_head GEMM strictly bounded to `<= lm_chunk_tokens` tokens!
        all_fn = torch.cat(fn_list, dim=0)  # [N_cand * ndraft, D]
        n_tot_toks = int(all_fn.shape[0])
        c_toks = max(ndraft, int(lm_chunk_tokens))
        top1_chunks: List[torch.Tensor] = []
        for c0 in range(0, n_tot_toks, c_toks):
            c1 = min(n_tot_toks, c0 + c_toks)
            lgs_c = F.linear(all_fn[c0:c1].to(lm_w_dev.dtype), lm_w_dev).float()
            top1_chunks.append(torch.argmax(lgs_c, dim=-1).cpu())
            del lgs_c
        all_top1 = torch.cat(top1_chunks, dim=0).reshape(len(cand_positions), ndraft)

        for idx, pos in enumerate(cand_positions):
            pred = all_top1[idx].tolist()
            tgt = tgt_gr[pos:pos + ndraft].tolist()
            matched = 0
            for a, b in zip(pred, tgt):
                if int(a) == int(b):
                    matched += 1
                else:
                    break
            s1_miss = 1.0 if int(pred[0]) != int(tgt[0]) else 0.0
            disagree = float(ndraft - matched) + s1_miss
            scored.append((pos, disagree, matched < ndraft))

    if was_training:
        model.train()

    s1_err_rate = float(np.mean([1.0 if sc >= float(ndraft) else 0.0 for _, sc, _ in scored]))
    hard = sorted([(p, sc) for p, sc, is_err in scored if is_err], key=lambda x: -x[1])
    easy = [p for p, _, is_err in scored if not is_err]

    k_tot = min(n_select, len(cand_positions))
    k_err = min(len(hard), int(round(k_tot * float(error_frac))))
    chosen_hard = [p for p, _ in hard[:k_err]]
    chosen_set = set(chosen_hard)

    rem_pool = easy + [p for p, _ in hard[k_err:]]
    k_rem = k_tot - len(chosen_hard)
    chosen_extra: List[int] = []
    if k_rem > 0 and rem_pool:
        take = min(k_rem, len(rem_pool))
        sel_idx = rng.choice(len(rem_pool), size=take, replace=False)
        chosen_extra = [rem_pool[int(i)] for i in sel_idx if rem_pool[int(i)] not in chosen_set]

    selected = sorted(chosen_hard + chosen_extra)
    return selected, hard, s1_err_rate


# =============================================================================
# 5. Dual Validation, Decoupled 2D `WiSE-FT` Sweep & `.q4d` Export Gate
# =============================================================================

def evaluate_dual_base_swift(
    model: g4.DFlash2DraftNet,
    val_base: OnlineTeacherBatch,
    val_swift: OnlineTeacherBatch,
    embed_fn: Callable[[Sequence[int]], torch.Tensor],
    lm_head_w: torch.Tensor,
    *,
    anchor_stride: int = 24,
    max_anchors_per_seq: int = 24,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, Any]:
    """Evaluate exact simulated Acceptance Length (`AL(K=4)`, `AL(K=8)`, `s1_pct`) on BOTH Base & Swift."""
    dev = next(model.parameters()).device
    m_dtype = next(model.parameters()).dtype
    use_ac = bool(dev.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16))

    def _eval_one(batch: OnlineTeacherBatch) -> Dict[str, Any]:
        B = int(batch.input_ids.shape[0])
        with torch.amp.autocast(device_type=dev.type, dtype=(amp_dtype or torch.float32), enabled=use_ac):
            m, _ = g4.evaluate_drafter_on_taps(
                model,
                [batch.taps[i].to(dtype=m_dtype) for i in range(B)],
                [batch.input_ids[i] for i in range(B)],
                [batch.target_greedy[i] for i in range(B)],
                batch.domains,
                embed_fn,
                lm_head_w,
                anchor_stride=anchor_stride,
                max_anchors_per_seq=max_anchors_per_seq,
            )
        return m

    m_base = _eval_one(val_base)
    m_swift = _eval_one(val_swift)
    al_b = float(m_base["al_k4"])
    al_s = float(m_swift["al_k4"])
    return {
        "base": m_base,
        "swift": m_swift,
        "al_k4_base": round(al_b, 4),
        "al_k4_swift": round(al_s, 4),
        "min_al_k4": round(min(al_b, al_s), 4),
        "mean_al_k4": round(0.5 * (al_b + al_s), 4),
        "min_al_k8": round(min(float(m_base["al_k8"]), float(m_swift["al_k8"])), 4),
        "mean_al_k8": round(0.5 * (float(m_base["al_k8"]) + float(m_swift["al_k8"])), 4),
    }


def blend_decoupled_wise_ft_3group(
    init_state: Dict[str, torch.Tensor],
    ft_state: Dict[str, torch.Tensor],
    *,
    alpha_bb: float,
    alpha_fc: float,
    alpha_sel: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """
    Decoupled 3-group WiSE-FT weight-space interpolation:
      - `attn_mlp` (5-layer backbone + final `norm`): `(1 - alpha_bb) * w0 + alpha_bb * w_ft`
      - `fc` (`fc.weight` + `hidden_norm` fusion):    `(1 - alpha_fc) * w0 + alpha_fc * w_ft`
      - `selector` (`candidate_selector.*`):          `(1 - alpha_sel) * w0 + alpha_sel * w_ft`
    """
    out: Dict[str, torch.Tensor] = {}
    for k, w0 in init_state.items():
        grp = param_group_kind(k)
        lam = float(alpha_sel if grp == "selector" else (alpha_fc if grp == "fc" else alpha_bb))
        w1 = ft_state[k].to(device=w0.device, dtype=torch.float32)
        if lam == 0.0:
            out[k] = w0.clone()
        elif lam == 1.0:
            out[k] = w1.to(w0.dtype).clone()
        else:
            out[k] = ((1.0 - lam) * w0.float() + lam * w1).to(w0.dtype)
    return out


def compute_pareto_frontier(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return non-dominated Pareto-optimal points maximizing `(al_k4_base, al_k4_swift)`."""
    frontier: List[Dict[str, Any]] = []
    for i, r in enumerate(records):
        dominated = False
        for j, o in enumerate(records):
            if i == j:
                continue
            if (
                o["al_k4_base"] >= r["al_k4_base"]
                and o["al_k4_swift"] >= r["al_k4_swift"]
                and (o["al_k4_base"] > r["al_k4_base"] or o["al_k4_swift"] > r["al_k4_swift"])
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(r)
    frontier.sort(key=lambda x: (-x["min_al_k4"], -x["mean_al_k4"]))
    return frontier


def run_decoupled_wise_ft_sweep(
    model: g4.DFlash2DraftNet,
    init_state_cpu: Dict[str, torch.Tensor],
    ft_state_cpu: Dict[str, torch.Tensor],
    val_base: OnlineTeacherBatch,
    val_swift: OnlineTeacherBatch,
    embed_fn: Callable[[Sequence[int]], torch.Tensor],
    lm_head_w: torch.Tensor,
    *,
    alpha_bb_grid: Sequence[float] = DEFAULT_WISE_GRID,
    alpha_fc_grid: Sequence[float] = DEFAULT_WISE_GRID,
    alpha_sel_grid: Sequence[float] = (1.0,),
    mean_tiebreak: float = 0.25,
    anchor_stride: int = 24,
    max_anchors_per_seq: int = 24,
    amp_dtype: Optional[torch.dtype] = None,
    quiet: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Sweep `alpha_bb x alpha_fc (x alpha_sel)` independently, compute the Pareto frontier
    over `(AL_base, AL_swift)`, and return `(best_state_dict_cpu, sweep_report)`.
    """
    t0 = time.perf_counter()
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    grid_results: List[Dict[str, Any]] = []

    for a_sel in alpha_sel_grid:
        for a_bb in alpha_bb_grid:
            for a_fc in alpha_fc_grid:
                blended = blend_decoupled_wise_ft_3group(
                    init_state_cpu, ft_state_cpu,
                    alpha_bb=a_bb, alpha_fc=a_fc, alpha_sel=a_sel,
                )
                model.load_state_dict({k: v.to(device=dev, dtype=dtype) for k, v in blended.items()}, strict=True)
                ev = evaluate_dual_base_swift(
                    model, val_base, val_swift, embed_fn, lm_head_w,
                    anchor_stride=anchor_stride, max_anchors_per_seq=max_anchors_per_seq,
                    amp_dtype=amp_dtype,
                )
                score = float(ev["min_al_k4"]) + float(mean_tiebreak) * float(ev["mean_al_k4"])
                rec = {
                    "alpha_bb": float(a_bb),
                    "alpha_fc": float(a_fc),
                    "alpha_sel": float(a_sel),
                    "al_k4_base": ev["al_k4_base"],
                    "al_k4_swift": ev["al_k4_swift"],
                    "min_al_k4": ev["min_al_k4"],
                    "mean_al_k4": ev["mean_al_k4"],
                    "min_al_k8": ev["min_al_k8"],
                    "mean_al_k8": ev["mean_al_k8"],
                    "s1_base_pct": ev["base"]["s1_pct"],
                    "s1_swift_pct": ev["swift"]["s1_pct"],
                    "pareto_score": round(score, 5),
                }
                grid_results.append(rec)
                if not quiet:
                    print(
                        f"  [WiSE-FT] a_bb={a_bb:.2f} a_fc={a_fc:.2f} a_sel={a_sel:.2f} | "
                        f"AL_base={ev['al_k4_base']:.4f} AL_swift={ev['al_k4_swift']:.4f} "
                        f"min={ev['min_al_k4']:.4f} mean={ev['mean_al_k4']:.4f}",
                        flush=True,
                    )

    frontier = compute_pareto_frontier(grid_results)
    # Pick Pareto-optimal winner maximizing `min(AL_base, AL_swift) + tiebreak * mean(AL_base, AL_swift)`
    winner = max(frontier, key=lambda r: (r["pareto_score"], r["min_al_k4"], r["mean_al_k4"]))

    best_sd_cpu = blend_decoupled_wise_ft_3group(
        init_state_cpu, ft_state_cpu,
        alpha_bb=winner["alpha_bb"], alpha_fc=winner["alpha_fc"], alpha_sel=winner["alpha_sel"],
    )
    model.load_state_dict({k: v.to(device=dev, dtype=dtype) for k, v in best_sd_cpu.items()}, strict=True)
    best_full_eval = evaluate_dual_base_swift(
        model, val_base, val_swift, embed_fn, lm_head_w,
        anchor_stride=anchor_stride, max_anchors_per_seq=max_anchors_per_seq,
        amp_dtype=amp_dtype,
    )

    report = {
        "n_grid_points": len(grid_results),
        "n_pareto_points": len(frontier),
        "winner": winner,
        "winner_full_eval": best_full_eval,
        "pareto_frontier": frontier,
        "all_grid": grid_results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return best_sd_cpu, report


def save_hf_drafter_checkpoint(
    model: g4.DFlash2DraftNet,
    out_dir: Path,
    *,
    base_config_dict: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Save 81-tensor HF-compatible `model.safetensors` + `config.json` checkpoint."""
    from safetensors.torch import save_file  # noqa: WPS433

    out_dir.mkdir(parents=True, exist_ok=True)
    hf_sd = model.export_hf_state_dict(dtype=dtype)
    assert len(hf_sd) == 81, f"Expected 81 DFlash2 tensors, got {len(hf_sd)}"
    st_path = out_dir / "model.safetensors"
    tmp_st = out_dir / "model.safetensors.tmp"
    save_file(hf_sd, str(tmp_st))
    os.replace(tmp_st, st_path)

    cfg = model.cfg
    if base_config_dict is not None:
        cfg_out = copy.deepcopy(base_config_dict)
    else:
        cfg_out = {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "dflash2",
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "vocab_size": cfg.vocab_size,
            "sliding_window": cfg.sliding_window,
            "rope_theta": cfg.rope_theta,
            "rms_norm_eps": cfg.rms_norm_eps,
            "use_gemma_norm": cfg.use_gemma_norm,
            "dflash_config": {
                "mask_token_id": cfg.mask_token_id,
                "block_size": cfg.block_size,
                "conv_kernel_size": cfg.conv_kernel_size,
                "conv_group_size": cfg.conv_group_size,
                "selector_rank": cfg.selector_rank,
                "selector_top_k": cfg.selector_top_k,
                "target_layer_ids": list(TAP_LAYERS_0BASED),
            },
        }
    (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2) + "\n", encoding="utf-8")
    if metadata is not None:
        (out_dir / "codistill_meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return st_path


def export_codistilled_q4d(
    model: g4.DFlash2DraftNet,
    *,
    out_w4q8_path: Optional[Path],
    out_w3_gate_path: Optional[Path] = None,
    w3_method: str = "gptq_w3",
    gsq_steps: int = 40,
    val_base: Optional[OnlineTeacherBatch] = None,
    val_swift: Optional[OnlineTeacherBatch] = None,
    embed_fn: Optional[Callable[[Sequence[int]], torch.Tensor]] = None,
    lm_head_w: Optional[torch.Tensor] = None,
    use_fwht_signs: bool = True,
    source_id: str = DEFAULT_DRAFTER_REPO,
    codebook_qtype: str = "q8_0",
    emit_rowmajor_cold_codebook: Optional[Path] = None,
    vocab_json: Optional[Path] = None,
    tokenizer_json: Optional[Path] = None,
    device: torch.device = torch.device("cpu"),
    amp_dtype: Optional[torch.dtype] = None,
    verify_readback: bool = True,
) -> Dict[str, Any]:
    """
    Export the winning co-distilled 81-tensor DFlash2 checkpoint via `tools/pack_dflash2_v5_gsq.py`:
      1. `W4Q8` `.q4d` (`dflash2_harmony_v5_ac_swift_w4q8.q4d`, exact ABI parity w/ shipped `dflash2_oceanz_hvx_w4q8.q4d`)
      2. Optional `W3_G64 GPTQ/GSQ` (`~231 MiB`) comparison gate with real Base+Swift activation Grams!
    """
    import pack_dflash2_v5_gsq as p_gsq  # noqa: E402

    hf_sd = model.export_hf_state_dict(dtype=torch.bfloat16)
    cfg = model.cfg
    out_info: Dict[str, Any] = {}

    if out_w4q8_path is not None:
        tok_j_eff = tokenizer_json
        if tok_j_eff is None and vocab_json is not None:
            cand_tj = Path(vocab_json).parent / "tokenizer.json"
            if cand_tj.is_file():
                tok_j_eff = cand_tj
        pack_kw: Dict[str, Any] = dict(
            method="w4",
            use_fwht_signs=use_fwht_signs,
            source_id=source_id,
            source_revision="v7-codistill-bilingual",
            model_name="Qwen4-35B-A3B-DFlash2-Harmony-V7-Bilingual-W4Q8",
            codebook_qtype=codebook_qtype,
            emit_rowmajor_cold_codebook=(str(emit_rowmajor_cold_codebook) if emit_rowmajor_cold_codebook is not None else None),
            vocab_json=(str(vocab_json) if vocab_json is not None else None),
            tokenizer_json=(str(tok_j_eff) if tok_j_eff is not None else None),
            device=device,
            verify_readback=verify_readback,
        )
        rep_w4 = p_gsq.pack_dflash2_v5_q4d(hf_sd, cfg, str(out_w4q8_path), **pack_kw)
        out_info["w4q8"] = {
            "path": str(out_w4q8_path.name),
            "bytes": int(out_w4q8_path.stat().st_size),
            "mib": round(out_w4q8_path.stat().st_size / (1024.0 * 1024.0), 3),
            "codebook_qtype": codebook_qtype,
            "readback": rep_w4.get("readback_verification"),
            "cold_codebook_sidecar": rep_w4.get("cold_codebook_sidecar"),
        }

    if out_w3_gate_path is not None:
        grams: Optional[Dict[str, torch.Tensor]] = None
        if val_base is not None and val_swift is not None and embed_fn is not None:
            dev = next(model.parameters()).device
            m_dtype = next(model.parameters()).dtype
            taps_cat = [val_base.taps[i].to(device=dev, dtype=m_dtype) for i in range(val_base.taps.shape[0])] + [
                val_swift.taps[i].to(device=dev, dtype=m_dtype) for i in range(val_swift.taps.shape[0])
            ]
            ids_cat = [val_base.input_ids[i] for i in range(val_base.input_ids.shape[0])] + [
                val_swift.input_ids[i] for i in range(val_swift.input_ids.shape[0])
            ]
            anchor_pairs = [
                [
                    (pos, int(ids_row[pos].item()))
                    for pos in range(min(32, max(4, int(ids_row.shape[0]) // 4)), int(ids_row.shape[0]) - cfg.block_size, 16)
                ]
                for ids_row in ids_cat
            ]
            grams = g4.collect_drafter_activation_grams(
                model, taps_cat, anchor_pairs,
                lambda toks: embed_fn(toks),
                max_anchors_per_seq=32,
            )

        rep_w3 = p_gsq.pack_dflash2_v5_q4d(
            hf_sd, cfg, str(out_w3_gate_path),
            method=w3_method,
            grams=grams,
            gsq_steps=gsq_steps,
            use_fwht_signs=use_fwht_signs,
            source_id=source_id,
            source_revision=f"v5-codistill-{w3_method}",
            model_name=f"Qwen4-35B-A3B-DFlash2-Harmony-V5-BaseSwift-{w3_method.upper()}",
            device=device,
            verify_readback=verify_readback,
        )
        out_info["w3_gate"] = {
            "method": w3_method,
            "path": str(out_w3_gate_path.name),
            "bytes": int(out_w3_gate_path.stat().st_size),
            "mib": round(out_w3_gate_path.stat().st_size / (1024.0 * 1024.0), 3),
            "grams_collected": len(grams) if grams is not None else 0,
            "readback": rep_w3.get("readback_verification"),
        }

        # Optional simulated W4 vs W3 acceptance-length comparison gate on held-out Base+Swift!
        if val_base is not None and val_swift is not None and embed_fn is not None and lm_head_w is not None:
            dev = next(model.parameters()).device
            sim_comp: Dict[str, Any] = {}
            for tag, bits in (("w4_sim", 4), ("w3_sim", 3)):
                m_copy = copy.deepcopy(model).to(dev)
                for mod_name in g4.backbone_linear_module_names(m_copy):
                    parts = mod_name.split(".")
                    obj: Any = m_copy
                    for pt in parts:
                        obj = obj[int(pt)] if pt.isdigit() else getattr(obj, pt)
                    w_rot = g4.apply_fwht_cols(obj.weight.detach().float(), g4.FWHT_BLOCK)
                    if bits == 3 and grams is not None and mod_name in grams:
                        h_rot = g4.rotate_gram_fwht(grams[mod_name].to(dev), g4.FWHT_BLOCK)
                        dq_rot, _, _ = g4.quant_dequant_midriser_gptq(w_rot, h_rot, bits=3)
                    else:
                        dq_rot, _, _ = g4.quant_dequant_midriser_rtn(w_rot, bits=bits)
                    dq = g4.apply_fwht_cols(dq_rot, g4.FWHT_BLOCK)
                    obj.weight.data.copy_(dq.to(dtype=obj.weight.dtype))
                ev_q = evaluate_dual_base_swift(
                    m_copy, val_base, val_swift, embed_fn, lm_head_w, amp_dtype=amp_dtype
                )
                sim_comp[tag] = {
                    "al_k4_base": ev_q["al_k4_base"],
                    "al_k4_swift": ev_q["al_k4_swift"],
                    "min_al_k4": ev_q["min_al_k4"],
                    "mean_al_k4": ev_q["mean_al_k4"],
                }
                del m_copy
            out_info["w4_vs_w3_sim_gate"] = sim_comp

    return out_info


# =============================================================================
# 6. Track-2 Online Co-Distillation Training Loop
# =============================================================================

def estimate_a100_vram_gib(
    *,
    teacher_backend: str = "fitq",
    swift_on_cpu: bool = True,
    grad_checkpoint: bool = True,
    seqs_per_sweep: int = 16,
    seq_len: int = 1024,
    split_2gpu: bool = False,
    amp_dtype: str = "bf16",
    lm_chunk_tokens: int = 256,
    hx_on_cpu: bool = False,
) -> Dict[str, float]:
    """Transparent Rule #2 VRAM & RAM accounting for 1x A100 80 GB OR Dual-V100 16 GB (0 GiB tap disk!)."""
    # FP32 master weights (1.47 GiB) + FP32 grads (1.47 GiB) + AdamW m/v (2.95 GiB) = 5.89 GiB
    drafter_weights_and_grads_gib = 2.95
    drafter_opt_gib = 2.95
    drafter_act_gib = 1.20 if grad_checkpoint else 5.20
    lm_head_teacher_gib = 0.95          # 248320 x 2048 FP16/BF16 on teacher GPU
    lm_head_drafter_gib = 0.95 if amp_dtype in ("fp16", "bf16") else 1.90
    logit_chunk_gib = round((lm_chunk_tokens * 248320 * 4 * 2.5) / (1024.0 ** 3), 2)  # logits + log_softmax + temp
    teacher_layer_gib = 1.65 if teacher_backend == "fitq" else 68.0
    hx_packed_gpu_gib = 0.0 if hx_on_cpu else (10.2 if teacher_backend == "fitq" else 0.0)
    swift_gpu_gib = 0.06 if swift_on_cpu else 2.38
    online_batch_gib = (seqs_per_sweep * seq_len * 5 * 2048 * 2) / (1024.0 ** 3)  # taps on CPU!
    teacher_gpu_gib = round(teacher_layer_gib + hx_packed_gpu_gib + lm_head_teacher_gib + swift_gpu_gib + 0.35, 2)
    drafter_gpu_gib = round(
        drafter_weights_and_grads_gib + drafter_opt_gib + drafter_act_gib + lm_head_drafter_gib + logit_chunk_gib + 0.95, 2
    )
    peak_vram_gib = round(max(teacher_gpu_gib, drafter_gpu_gib) if split_2gpu else (teacher_gpu_gib + drafter_gpu_gib), 2)
    return {
        "split_2gpu": bool(split_2gpu),
        "amp_dtype": amp_dtype,
        "lm_chunk_tokens": int(lm_chunk_tokens),
        "hx_on_cpu": bool(hx_on_cpu),
        "peak_vram_per_gpu_gib_est": peak_vram_gib,
        "peak_vram_gib_est": peak_vram_gib,
        "teacher_gpu_vram_gib_est": teacher_gpu_gib,
        "drafter_gpu_vram_gib_est": drafter_gpu_gib,
        "fits_v100_16gb": bool(teacher_gpu_gib <= 14.0 and drafter_gpu_gib <= 14.0),
        "swift_cpu_ram_gib": 2.38 if swift_on_cpu else 0.0,
        "online_batch_cpu_ram_gib": round(online_batch_gib, 3),
        "tap_disk_gib": 0.0,
    }


def chunked_lm_loss_backward(
    model: g4.DFlash2DraftNet,
    all_fn: torch.Tensor,                        # [N_anc, ndraft, D] connected to drafter graph
    anchor_toks: Sequence[int],                  # len N_anc
    tgt_greedy_batch: torch.Tensor,              # [N_anc, ndraft] CPU/dev int64
    tgt_top_ids_batch: torch.Tensor,             # [N_anc, ndraft, K] CPU/dev int32/int64
    tgt_top_logits_batch: torch.Tensor,          # [N_anc, ndraft, K] CPU/dev fp16/fp32
    lm_w_dev: torch.Tensor,                      # [V, D] on drafter dev (FP16/BF16/FP32)
    slot_weights: torch.Tensor,                  # [ndraft] FP32
    cfg: CodistillConfig,
    scaler: torch.amp.GradScaler,
    loss_scale_denom: float,                     # == total_micro_units
) -> Tuple[float, Dict[str, float]]:
    """
    Exact chain-rule chunked-logit backward capping `[T, 248320]` FP32 logit VRAM to
    `<= cfg.lm_chunk_tokens` (256 tokens -> ~242 MiB!) on 16 GB V100 GPUs:
      1. Detaches leaf `fn_leaf` (`[N_anc, ndraft, D]` FP32) requiring grad.
      2. Loops over chunks of `chunk_anc = max(1, lm_chunk_tokens // ndraft)` anchors,
         materializing FP32 `logits_c` strictly for `<= lm_chunk_tokens` tokens, calling
         `scaler.scale(chunk_loss).backward()` to populate `fn_leaf.grad[a0:a1]` +
         `candidate_selector.*` grads, and immediately freeing `logits_c`!
      3. Runs ONE `all_fn.backward(fn_leaf.grad.to(all_fn.dtype))` propagating exact
         scaled gradients back through the 5-layer drafter + `fc`!
    """
    dev = all_fn.device
    n_anc, ndraft, d_hid = int(all_fn.shape[0]), int(all_fn.shape[1]), int(all_fn.shape[2])
    chunk_anc = max(1, int(cfg.lm_chunk_tokens) // max(1, ndraft))

    fn_leaf = all_fn.detach().float().requires_grad_(True)
    tot_loss_val = 0.0
    ce_sum = 0.0
    fkl_sum = 0.0
    rkl_sum = 0.0
    eal_sum = 0.0
    wtv_sum = 0.0
    margin_sum = 0.0
    sel_sum = 0.0
    inv_norm = 1.0 / float(max(1, n_anc) * max(1.0, float(loss_scale_denom)))

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        for a0 in range(0, n_anc, chunk_anc):
            a1 = min(n_anc, a0 + chunk_anc)
            c_n = a1 - a0
            fn_c = fn_leaf[a0:a1]  # [c_n, ndraft, D] FP32
            # GEMM in lm_w_dev dtype (FP16 Tensor Core on V100!) -> immediate FP32 logits for exact KL!
            logits_c = F.linear(fn_c.reshape(c_n * ndraft, d_hid).to(lm_w_dev.dtype), lm_w_dev).float()
            logits_c = logits_c.reshape(c_n, ndraft, -1)

            chunk_loss = torch.zeros((), device=dev, dtype=torch.float32)
            for j in range(c_n):
                ai = a0 + j
                tgt_gr = tgt_greedy_batch[ai].to(dev, dtype=torch.long)
                t_ids = tgt_top_ids_batch[ai].to(dev, dtype=torch.long)
                t_lgs = tgt_top_logits_batch[ai].to(dev, dtype=torch.float32)
                l_main, m_sub = compute_adaflash_hybrid_loss(
                    logits_c[j], tgt_gr, t_ids, t_lgs, slot_weights,
                    ce_weight=cfg.ce_weight, kl_weight=cfg.kl_weight,
                    rkl_weight=cfg.rkl_weight, rkl_clip=cfg.rkl_clip,
                    kl_temp=cfg.kl_temp, ada_conf_gate=cfg.ada_conf_gate,
                    rkl_mode=cfg.rkl_mode, skew_alpha=cfg.skew_alpha,
                    eal_weight=cfg.eal_weight, eal_temp=cfg.eal_temp,
                    wtv_weight=cfg.wtv_weight, wtv_temp=cfg.wtv_temp,
                    margin_weight=cfg.margin_weight, margin_delta=cfg.margin_delta,
                )
                l_sel = (
                    compute_selector_bigram_loss(model, fn_c[j], logits_c[j], anchor_toks[ai], tgt_gr, slot_weights)
                    if cfg.sel_weight > 0.0
                    else torch.zeros((), device=dev, dtype=torch.float32)
                )
                anc_l = l_main + cfg.sel_weight * l_sel
                chunk_loss = chunk_loss + anc_l
                tot_loss_val += float(anc_l.detach().item()) / float(n_anc)
                ce_sum += m_sub["loss_ce"] / float(n_anc)
                fkl_sum += m_sub["loss_fkl"] / float(n_anc)
                rkl_sum += m_sub["loss_rkl"] / float(n_anc)
                eal_sum += m_sub["loss_eal"] / float(n_anc)
                wtv_sum += m_sub["loss_wtv"] / float(n_anc)
                margin_sum += m_sub["loss_margin"] / float(n_anc)
                sel_sum += float(l_sel.detach().item()) / float(n_anc)

            scaled_chunk = chunk_loss * inv_norm
            if not torch.isfinite(scaled_chunk):
                raise FloatingPointError(f"Non-finite chunked lm_head loss on anchors [{a0}:{a1}]")
            scaler.scale(scaled_chunk).backward()
            del logits_c, chunk_loss, scaled_chunk

    assert fn_leaf.grad is not None, "chunked_lm_loss_backward produced None gradient on fn_leaf"
    all_fn.backward(fn_leaf.grad.to(dtype=all_fn.dtype))
    return tot_loss_val, {
        "loss_ce": ce_sum,
        "loss_fkl": fkl_sum,
        "loss_rkl": rkl_sum,
        "loss_eal": eal_sum,
        "loss_wtv": wtv_sum,
        "loss_margin": margin_sum,
        "loss_sel": sel_sum,
    }


def _train_step_on_replay_item(
    model: g4.DFlash2DraftNet,
    item: HardAnchorReplayItem,
    embed_fn: Callable[[Sequence[int]], torch.Tensor],
    lm_w_dev: torch.Tensor,
    slot_weights: torch.Tensor,
    cfg: CodistillConfig,
    dev: torch.device,
    use_autocast: bool,
    amp_dtype: torch.dtype,
    model_dtype: torch.dtype,
    layer_runner: Callable[..., torch.Tensor] = _run_dflash2_layer,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run one forward (AMP) + exact FP32 loss computation on a replayed Draft-OPD hard anchor."""
    dcfg = model.cfg
    ndraft = min(cfg.ndraft_train, dcfg.block_size - 1)
    ctx_taps = item.ctx_taps_win.to(device=dev, dtype=model_dtype, non_blocking=(dev.type == "cuda"))
    blk_toks = [item.anchor_tok] + [dcfg.mask_token_id] * (dcfg.block_size - 1)
    blk_embs = embed_fn(blk_toks)
    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_autocast):
        kvs = model.precompute_ctx_kv(ctx_taps)
        fn = forward_block_from_kv_train(
            model, kvs, item.local_anchor_pos, blk_embs,
            ndraft=ndraft, grad_checkpoint=cfg.grad_checkpoint,
            layer_runner=layer_runner,
        )
    # Force strict FP32 outside autocast for lm_head, AdaFlash KL, dpace, and CandidateSelector!
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        fn_f32 = fn.float()
        logits = F.linear(fn_f32.to(lm_w_dev.dtype), lm_w_dev).float()
        tgt_gr = item.target_greedy.to(dev, dtype=torch.long)
        t_ids = item.target_top_ids.to(dev, dtype=torch.long)
        t_lgs = item.target_top_logits.to(dev, dtype=torch.float32)
        loss_main, m_sub = compute_adaflash_hybrid_loss(
            logits, tgt_gr, t_ids, t_lgs, slot_weights,
            ce_weight=cfg.ce_weight, kl_weight=cfg.kl_weight,
            rkl_weight=cfg.rkl_weight, rkl_clip=cfg.rkl_clip,
            kl_temp=cfg.kl_temp, ada_conf_gate=cfg.ada_conf_gate,
            rkl_mode=cfg.rkl_mode, skew_alpha=cfg.skew_alpha,
            eal_weight=cfg.eal_weight, eal_temp=cfg.eal_temp,
            wtv_weight=cfg.wtv_weight, wtv_temp=cfg.wtv_temp,
            margin_weight=cfg.margin_weight, margin_delta=cfg.margin_delta,
        )
        loss_sel = (
            compute_selector_bigram_loss(model, fn_f32, logits, item.anchor_tok, tgt_gr, slot_weights)
            if cfg.sel_weight > 0.0
            else torch.zeros((), device=dev, dtype=torch.float32)
        )
        total = loss_main + cfg.sel_weight * loss_sel
    m_sub["loss_sel"] = float(loss_sel.detach().item())
    return total, m_sub


def run_codistill_training(
    *,
    model: g4.DFlash2DraftNet,
    teacher: OnlineTeacherBase,
    train_ids: torch.Tensor,          # [N_tr, S] int64
    train_domains: Sequence[str],
    val_ids: torch.Tensor,            # [N_va, S] int64
    val_domains: Sequence[str],
    tcfg: CodistillConfig,
    out_dir: Path,
    base_config_dict: Optional[Dict[str, Any]] = None,
    anchor_state_cpu: Optional[Dict[str, torch.Tensor]] = None,
    arabic_token_ids: Optional[Sequence[int]] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """
    Full Track-2 / Harmony V6-B Online Base+Swift Co-Distillation pipeline:
      1. Captures compact held-out `val_base` + `val_swift` taps in RAM once (0 GiB disk),
         optionally generating 100% bit-exact on-policy greedy verifier rollouts.
      2. Snapshots initial base weights `init_state_cpu` for L2-SP anchoring & decoupled WiSE-FT.
      3. Optionally enables exact Harmony `W4Q8` per-group STE QAT + `ModelEMA` + `torch.compile`.
      4. Runs `tcfg.steps` optimizer updates (`grad_accum=8`, cosine LR, BF16 autocast,
         gradient checkpointing) with `dpace` + mixed CE/FKL/skewed-RKL + EAL + Top-1 margin +
         `Draft-OPD` + `L2-SP` anchoring.
      5. Runs periodic dual `Base + Swift` exact `AL(K=4)` & `AL(K=8)` evals & checkpoints.
      6. Runs the 2D Decoupled `WiSE-FT` sweep (`alpha_bb x alpha_fc`) and saves the
         Pareto-optimal winning HF checkpoint maximizing `min(AL_base, AL_swift)` & mean `AL`.
    """
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = next(model.parameters()).device
    amp_dtype, amp_name, use_scaler = resolve_amp_dtype(tcfg.amp_dtype, dev, quiet=quiet)
    # CRITICAL for FP16 GradScaler (V100 sm_70): trainable master weights MUST be FP32!
    if use_scaler and next(model.parameters()).dtype != torch.float32:
        model.float()
    model_dtype = next(model.parameters()).dtype
    use_autocast = bool(dev.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and use_scaler))
    rng = np.random.default_rng(tcfg.seed)
    torch.manual_seed(tcfg.seed)

    def embed_fn(toks: Sequence[int]) -> torch.Tensor:
        return teacher.embed_tokens(toks, dev, model_dtype)

    # Keep lm_head in AMP dtype (0.95 GiB FP16/BF16 on 16 GB V100 vs 1.90 GiB FP32); logits cast to FP32 per <=256-tok chunk!
    lm_store_dt = amp_dtype if (dev.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)) else torch.float32
    lm_w_dev = teacher.lm_head_weight(dev, lm_store_dt)

    # Optional on-policy quantized verifier greedy rollout dispatcher (speculative-accelerated, 100% bit-exact!)
    spec_propose_fn = (
        v6a.build_drafter_spec_propose_fn(model, embed_fn, lm_w_dev, amp_dtype=amp_dtype)
        if (tcfg.on_policy_rollout and tcfg.on_policy_gen_tokens > 0)
        else None
    )

    def _fetch_teacher_batch(
        ids_req: torch.Tensor,
        doms_req: Sequence[str],
        modes_req: Sequence[str],
        *,
        dump_h: Optional[Path] = None,
        dump_c: int = 2048,
    ) -> OnlineTeacherBatch:
        if tcfg.on_policy_rollout and tcfg.on_policy_gen_tokens > 0:
            s_cur = int(ids_req.shape[1])
            g_toks = int(tcfg.on_policy_gen_tokens)
            prefix_len = max(8, s_cur - g_toks) if s_cur > g_toks + 8 else s_cur
            return v6a.generate_onpolicy_greedy_rollouts(
                teacher,
                ids_req[:, :prefix_len],
                doms_req,
                modes_req,
                gen_tokens=g_toks,
                top_k=tcfg.teacher_top_k,
                micro_bs=tcfg.teacher_micro_bs,
                eos_token_id=tcfg.on_policy_eos_id,
                spec_propose_fn=spec_propose_fn,
                spec_k=min(3, model.cfg.block_size - 1),
                dump_final_hidden=dump_h,
                dump_final_hidden_count=dump_c,
            )
        return teacher.generate_batch(
            ids_req,
            doms_req,
            modes_req,
            top_k=tcfg.teacher_top_k,
            micro_bs=tcfg.teacher_micro_bs,
            dump_final_hidden=dump_h,
            dump_final_hidden_count=dump_c,
        )

    # 1. Capture teacher taps & top-K logits:
    #    - --cache-teacher-ram: ONE 40-layer sweep over ALL val+train Base+Swift seqs into CPU RAM
    #      (~11.8 GiB for 588 seqs), then free teacher trunk VRAM -> ~40x faster (0 sweeps in steps 1..N)!
    #    - Streaming mode: capture val_base + val_swift once, then stream `seqs_per_sweep` train seqs/sweep.
    n_va = int(val_ids.shape[0])
    n_tr = int(train_ids.shape[0])
    dump_path = Path(tcfg.dump_final_hidden) if tcfg.dump_final_hidden else None
    dump_cnt = int(tcfg.dump_final_hidden_count)
    train_base_cache: Optional[OnlineTeacherBatch] = None
    train_swift_cache: Optional[OnlineTeacherBatch] = None

    has_swift_bank = getattr(teacher, "swift_bank", None) is not None
    include_swift_val = bool(has_swift_bank)

    if tcfg.cache_teacher_ram:
        include_tr_swift = bool(tcfg.swift_ratio > 0.0 and has_swift_bank)
        parts_ids = [val_ids]
        parts_doms = list(val_domains)
        parts_modes = ["base"] * n_va
        if include_swift_val:
            parts_ids.append(val_ids)
            parts_doms.extend(val_domains)
            parts_modes.extend(["swift"] * n_va)
        parts_ids.append(train_ids)
        parts_doms.extend(train_domains)
        parts_modes.extend(["base"] * n_tr)
        if include_tr_swift:
            parts_ids.append(train_ids)
            parts_doms.extend(train_domains)
            parts_modes.extend(["swift"] * n_tr)
        all_ids = torch.cat(parts_ids, dim=0)
        cache_pt = Path(tcfg.on_policy_cache_pt) if tcfg.on_policy_cache_pt else None
        if cache_pt is not None and cache_pt.is_file():
            cached_obj = torch.load(str(cache_pt), map_location="cpu", weights_only=False)
            c_ids = cached_obj["input_ids"].long().contiguous()
            if int(c_ids.shape[0]) != int(all_ids.shape[0]):
                raise ValueError(
                    f"--on-policy-cache-pt row mismatch: cached={int(c_ids.shape[0])} vs current={int(all_ids.shape[0])}"
                )
            if not quiet:
                print(
                    f"[codistill] Loaded cached on-policy trajectories {tuple(c_ids.shape)} from {cache_pt}; "
                    f"running ONE verifier tap/logit sweep ...",
                    flush=True,
                )
            all_batch = teacher.generate_batch(
                c_ids, parts_doms, parts_modes,
                top_k=tcfg.teacher_top_k, micro_bs=tcfg.teacher_micro_bs,
                dump_final_hidden=dump_path, dump_final_hidden_count=dump_cnt,
            )
        else:
            if not quiet:
                mode_tag = f"on-policy greedy(+{tcfg.on_policy_gen_tokens} tok)" if tcfg.on_policy_rollout else "teacher-forced"
                print(
                    f"[codistill] --cache-teacher-ram ({mode_tag}): capturing {all_ids.shape[0]} seqs "
                    f"(val={n_va}B+{n_va if include_swift_val else 0}S, train={n_tr}B+{n_tr if include_tr_swift else 0}S, micro_bs={tcfg.teacher_micro_bs}) ...",
                    flush=True,
                )
            all_batch = _fetch_teacher_batch(
                all_ids, parts_doms, parts_modes,
                dump_h=dump_path, dump_c=dump_cnt,
            )
            if cache_pt is not None:
                cache_pt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"input_ids": all_batch.input_ids.cpu().long(), "domains": list(parts_doms), "modes": list(parts_modes)},
                    str(cache_pt),
                )
                if not quiet:
                    print(f"[codistill] Saved on-policy rollout trajectories -> {cache_pt}", flush=True)
        val_base = slice_teacher_batch(all_batch, 0, n_va)
        off_tr = n_va
        if include_swift_val:
            val_swift = slice_teacher_batch(all_batch, n_va, 2 * n_va)
            off_tr = 2 * n_va
        else:
            val_swift = val_base
        train_base_cache = slice_teacher_batch(all_batch, off_tr, off_tr + n_tr)
        if include_tr_swift:
            train_swift_cache = slice_teacher_batch(all_batch, off_tr + n_tr, off_tr + 2 * n_tr)
        # Immediately free ~20+ GiB teacher trunk / HxFile / SwiftOverlayBank memory (keeping _emb_cpu & lm_head)!
        teacher.release_trunk_weights()
        if not quiet:
            ram_gib = (
                all_batch.taps.numel() * all_batch.taps.element_size()
                + all_batch.target_greedy.numel() * all_batch.target_greedy.element_size()
                + all_batch.target_top_ids.numel() * all_batch.target_top_ids.element_size()
                + all_batch.target_top_logits.numel() * all_batch.target_top_logits.element_size()
            ) / float(1024 ** 3)
            print(
                f"[codistill] RAM-cached ALL {all_ids.shape[0]} seqs in {all_batch.elapsed_sec:.1f}s "
                f"({ram_gib:.2f} GiB CPU RAM); teacher trunk VRAM freed!",
                flush=True,
            )
    else:
        val_base = _fetch_teacher_batch(
            val_ids, val_domains, ["base"] * n_va,
            dump_h=dump_path, dump_c=dump_cnt,
        )
        if include_swift_val:
            val_swift = _fetch_teacher_batch(
                val_ids, val_domains, ["swift"] * n_va,
            )
        else:
            val_swift = val_base

    # Optional Harmony V7 Dead-Codebook Revival Pass (fixes 20,433 dead zero-scale groups!)
    revival_report: Optional[Dict[str, Any]] = None
    cb_boost_handles: List[Any] = []
    eff_arabic_ids: Optional[List[int]] = list(arabic_token_ids) if arabic_token_ids is not None else None
    if eff_arabic_ids is None and tcfg.arabic_vocab_json:
        vp = Path(tcfg.arabic_vocab_json)
        if vp.is_file():
            tok_j = vp.parent / "tokenizer.json"
            cls_map = v6a.classify_arabic_bidi_vocab_json(
                vp, tokenizer_json_path=(tok_j if tok_j.is_file() else None), vocab_size=model.cfg.vocab_size
            )
            eff_arabic_ids = cls_map["arabic_bidi_ids"]
    revived_all_rows: List[int] = []
    if tcfg.revive_dead_codebooks:
        revived_all_rows = v6a.find_dead_codebook_row_ids(model)
        emb_w_full = getattr(teacher, "_emb_cpu", None)
        if emb_w_full is None:
            emb_w_full = getattr(teacher, "_emb", None)
        revival_report = v6a.revive_dead_codebook_groups(
            model,
            embed_weight=emb_w_full,
            arabic_token_ids=eff_arabic_ids,
            init_mode=tcfg.revive_init_mode,
            seed=tcfg.seed,
            unfreeze_codebooks=True,
        )
        if not quiet:
            s_rep = revival_report["codebooks"]["successor_codebook"]
            p_rep = revival_report["codebooks"]["predecessor_codebook"]
            print(
                f"[codistill] Revived dead codebook groups ({revival_report['init_mode_used']}): "
                f"succ={s_rep['revived_groups']} grp/{s_rep['revived_rows']} rows, "
                f"pred={p_rep['revived_groups']} grp/{p_rep['revived_rows']} rows "
                f"(post-revival dead_groups=0)",
                flush=True,
            )

    # Snapshot anchor weights on CPU for exact L2-SP anchoring & decoupled WiSE-FT sweep
    init_state_cpu = (
        {k: v.detach().cpu().clone() for k, v in anchor_state_cpu.items()}
        if anchor_state_cpu is not None
        else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    )
    if revival_report is not None:
        # Anchor L2-SP/WiSE-FT to revived codebooks so regularization never pulls dead rows back to 0!
        cur_sd = model.state_dict()
        for cb_k in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
            if cb_k in cur_sd:
                init_state_cpu[cb_k] = cur_sd[cb_k].detach().cpu().clone()
        boost_rows = set(eff_arabic_ids or [])
        boost_rows.update(revived_all_rows)
        if boost_rows and float(tcfg.codebook_arabic_lr_mult) > 1.0:
            cb_boost_handles = v6a.register_codebook_row_grad_boost_hooks(
                model, sorted(boost_rows), lr_mult=tcfg.codebook_arabic_lr_mult
            )

    # Optional Harmony W4Q8 per-group STE QAT + EMA + torch.compile
    qat_session: Optional[v6a.W4Q8QATSession] = (
        v6a.W4Q8QATSession(
            model,
            use_fwht_signs=tcfg.qat_fwht_signs,
            quantize_activations=tcfg.qat_act_q8,
        )
        if tcfg.w4q8_qat
        else None
    )
    ema: Optional[v6a.ModelEMA] = (
        v6a.ModelEMA(model, decay=tcfg.ema_decay, store_on_cpu=True)
        if float(tcfg.ema_decay) > 0.0
        else None
    )
    layer_runner: Callable[..., torch.Tensor] = _run_dflash2_layer
    compiled_active = False
    if tcfg.use_compile and dev.type == "cuda" and hasattr(torch, "compile"):
        try:
            layer_runner = torch.compile(_run_dflash2_layer, dynamic=True)
            compiled_active = True
        except Exception as exc:  # pragma: no cover
            if not quiet:
                print(f"[codistill] WARNING: torch.compile unavailable ({exc}); using eager forward.", flush=True)

    qat_patched_count = 0
    if qat_session is not None:
        qat_patched_count = len(qat_session.enable())
        if not quiet:
            print(
                f"[codistill] Enabled exact Harmony W4Q8 STE QAT on {qat_patched_count} backbone linears "
                f"(act_q8={tcfg.qat_act_q8}, fwht_signs={tcfg.qat_fwht_signs})",
                flush=True,
            )

    try:
        eval_before = evaluate_dual_base_swift(
            model, val_base, val_swift, embed_fn, lm_w_dev,
            anchor_stride=tcfg.val_anchor_stride, max_anchors_per_seq=tcfg.val_anchors_per_seq,
            amp_dtype=amp_dtype,
        )
        if not quiet:
            print(
                f"[codistill] BEFORE (drafter={dev}, amp={amp_name}, scaler={scaler.is_enabled()}, "
                f"w4q8_qat={tcfg.w4q8_qat}, rkl={tcfg.rkl_mode}, ema={tcfg.ema_decay}) | "
                f"AL_base={eval_before['al_k4_base']:.4f} AL_swift={eval_before['al_k4_swift']:.4f} "
                f"min={eval_before['min_al_k4']:.4f} mean={eval_before['mean_al_k4']:.4f}",
                flush=True,
            )

        # 2. Decoupled optimizer parameter groups (`attn_mlp`, `fc`, `selector`) + Cosine LR with warmup
        bb_params = [p for n, p in model.named_parameters() if param_group_kind(n) == "attn_mlp"]
        fc_params = [p for n, p in model.named_parameters() if param_group_kind(n) == "fc"]
        sel_params = [p for n, p in model.named_parameters() if param_group_kind(n) == "selector"]
        opt = torch.optim.AdamW(
            [
                {"params": bb_params, "lr": tcfg.lr_bb, "weight_decay": tcfg.weight_decay},
                {"params": fc_params, "lr": tcfg.lr_fc, "weight_decay": tcfg.weight_decay},
                {"params": sel_params, "lr": tcfg.lr_sel, "weight_decay": 0.0},
            ]
        )

        def _lr_lambda(step_idx: int) -> float:
            if tcfg.warmup_steps > 0 and step_idx < tcfg.warmup_steps:
                return float(step_idx + 1) / float(max(1, tcfg.warmup_steps))
            prog = float(step_idx - tcfg.warmup_steps) / float(max(1, tcfg.steps - tcfg.warmup_steps))
            prog = min(max(prog, 0.0), 1.0)
            return float(tcfg.min_lr_ratio) + 0.5 * (1.0 - float(tcfg.min_lr_ratio)) * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

        ndraft = min(tcfg.ndraft_train, model.cfg.block_size - 1)
        slot_w = compute_dpace_weights(ndraft, gamma=tcfg.dpace_gamma, device=dev)
        replay_buf = DraftOPDReplayBuffer(max_cap=tcfg.opd_replay_cap)

        train_order: List[int] = []
        train_cursor = 0
        base_cache_order: List[int] = []
        base_cache_cursor = 0
        swift_cache_order: List[int] = []
        swift_cache_cursor = 0

        def _next_cached_row(mode_req: str) -> Tuple[OnlineTeacherBatch, int]:
            nonlocal base_cache_order, base_cache_cursor, swift_cache_order, swift_cache_cursor
            if mode_req == "swift" and train_swift_cache is not None:
                if swift_cache_cursor >= len(swift_cache_order):
                    swift_cache_order = list(range(int(train_swift_cache.input_ids.shape[0])))
                    rng.shuffle(swift_cache_order)
                    swift_cache_cursor = 0
                idx = swift_cache_order[swift_cache_cursor]
                swift_cache_cursor += 1
                return train_swift_cache, idx
            assert train_base_cache is not None
            if base_cache_cursor >= len(base_cache_order):
                base_cache_order = list(range(int(train_base_cache.input_ids.shape[0])))
                rng.shuffle(base_cache_order)
                base_cache_cursor = 0
            idx = base_cache_order[base_cache_cursor]
            base_cache_cursor += 1
            return train_base_cache, idx

        def _next_online_sweep() -> OnlineTeacherBatch:
            nonlocal train_order, train_cursor
            want = max(2, int(tcfg.seqs_per_sweep))
            idxs: List[int] = []
            for _ in range(want):
                if train_cursor >= len(train_order):
                    train_order = list(range(n_tr))
                    rng.shuffle(train_order)
                    train_cursor = 0
                idxs.append(train_order[train_cursor])
                train_cursor += 1
            n_sw = max(1, int(round(want * float(tcfg.swift_ratio)))) if (tcfg.swift_ratio > 0.0 and has_swift_bank) else 0
            n_sw = min(n_sw, want - 1) if want > 1 and tcfg.swift_ratio < 1.0 else n_sw
            modes = ["swift"] * n_sw + ["base"] * (want - n_sw)
            rng.shuffle(modes)
            return _fetch_teacher_batch(
                train_ids[idxs],
                [train_domains[i] for i in idxs],
                modes,
            )

        sweep_batch: Optional[OnlineTeacherBatch] = None
        sweep_pos = 0
        history: List[Dict[str, Any]] = []
        val_history: List[Dict[str, Any]] = []
        best_live_score = -1.0
        best_live_state_cpu: Optional[Dict[str, torch.Tensor]] = None

        model.train()
        for step in range(1, tcfg.steps + 1):
            opt.zero_grad(set_to_none=True)
            step_loss_sum = 0.0
            step_ce_sum = 0.0
            step_fkl_sum = 0.0
            step_rkl_sum = 0.0
            step_eal_sum = 0.0
            step_wtv_sum = 0.0
            step_margin_sum = 0.0
            step_l2sp_val = 0.0
            step_sel_sum = 0.0
            step_base_cnt = 0
            step_swift_cnt = 0
            opd_err_rates: Dict[str, List[float]] = {"base": [], "swift": []}

            # Accumulate `grad_accum` sequences (alternating Base & Swift)
            micro_count = max(1, int(tcfg.grad_accum))
            replay_items = replay_buf.sample(tcfg.opd_replay_per_step, rng, swift_ratio=tcfg.swift_ratio)
            total_micro_units = micro_count + (1 if replay_items else 0)

            cached_step_modes: List[str] = []
            if train_base_cache is not None:
                n_sw_step = (
                    max(1, int(round(micro_count * float(tcfg.swift_ratio))))
                    if (tcfg.swift_ratio > 0.0 and train_swift_cache is not None)
                    else 0
                )
                if micro_count > 1 and tcfg.swift_ratio < 1.0:
                    n_sw_step = min(n_sw_step, micro_count - 1)
                cached_step_modes = ["swift"] * n_sw_step + ["base"] * (micro_count - n_sw_step)
                rng.shuffle(cached_step_modes)

            for m_idx in range(micro_count):
                if train_base_cache is not None:
                    active_batch, row_i = _next_cached_row(cached_step_modes[m_idx])
                else:
                    if sweep_batch is None or sweep_pos >= int(sweep_batch.input_ids.shape[0]):
                        sweep_batch = _next_online_sweep()
                        sweep_pos = 0
                    active_batch = sweep_batch
                    row_i = sweep_pos
                    sweep_pos += 1

                mode_i = active_batch.modes[row_i]
                dom_i = active_batch.domains[row_i]
                if mode_i == "swift":
                    step_swift_cnt += 1
                else:
                    step_base_cnt += 1

                inp_row = active_batch.input_ids[row_i]
                tgt_gr_row = active_batch.target_greedy[row_i]
                tgt_tid_row = active_batch.target_top_ids[row_i]
                tgt_tlg_row = active_batch.target_top_logits[row_i]
                ctx_taps_dev = active_batch.taps[row_i].to(device=dev, dtype=model_dtype, non_blocking=(dev.type == "cuda"))
                S = int(inp_row.shape[0])

                min_p = min(32, max(4, S // 4))
                cand_pos = list(range(min_p, S - model.cfg.block_size, max(4, tcfg.anchor_stride)))
                if not cand_pos:
                    cand_pos = [max(1, min(min_p, S - ndraft - 1))]

                # Draft-OPD: probe current drafter disagreement & oversample error positions (chunked <= lm_chunk_tokens!)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_autocast):
                    chosen_anchors, hard_scored, err_rate = select_draft_opd_anchors(
                        model, ctx_taps_dev, inp_row, tgt_gr_row, embed_fn, lm_w_dev,
                        cand_pos, n_select=tcfg.anchors_per_seq, ndraft=ndraft,
                        error_frac=tcfg.opd_error_frac, rng=rng,
                        lm_chunk_tokens=tcfg.lm_chunk_tokens,
                    )
                opd_err_rates[mode_i].append(err_rate)

                # Enqueue top-2 hardest disagreement anchors into bounded in-RAM replay ring
                for h_pos, h_score in hard_scored[:2]:
                    w_lo = max(0, h_pos - tcfg.opd_ctx_window)
                    replay_buf.add(HardAnchorReplayItem(
                        mode=mode_i,
                        domain=dom_i,
                        ctx_taps_win=active_batch.taps[row_i, w_lo:h_pos].clone(),
                        local_anchor_pos=h_pos - w_lo,
                        anchor_tok=int(inp_row[h_pos].item()),
                        target_greedy=tgt_gr_row[h_pos:h_pos + ndraft].clone(),
                        target_top_ids=tgt_tid_row[h_pos:h_pos + ndraft].clone(),
                        target_top_logits=tgt_tlg_row[h_pos:h_pos + ndraft].clone(),
                        disagreement_score=h_score,
                    ))

                # Forward in AMP (FP16/BF16 Tensor Cores) + exact <=256-tok chunked FP32 lm_head CE/KL/EAL/Margin backward!
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_autocast):
                    kvs = model.precompute_ctx_kv(ctx_taps_dev)
                    fn_list: List[torch.Tensor] = []
                    anc_toks: List[int] = []
                    for pos in chosen_anchors:
                        anchor_tok = int(inp_row[pos].item())
                        blk_toks = [anchor_tok] + [model.cfg.mask_token_id] * (model.cfg.block_size - 1)
                        blk_embs = embed_fn(blk_toks)
                        fn = forward_block_from_kv_train(
                            model, kvs, pos, blk_embs,
                            ndraft=ndraft, grad_checkpoint=tcfg.grad_checkpoint,
                            layer_runner=layer_runner,
                        )
                        fn_list.append(fn)
                        anc_toks.append(anchor_tok)
                    all_fn = torch.stack(fn_list, dim=0)  # [N_anc, ndraft, D]

                tgt_gr_b = torch.stack([tgt_gr_row[p:p + ndraft] for p in chosen_anchors], dim=0)
                tgt_id_b = torch.stack([tgt_tid_row[p:p + ndraft] for p in chosen_anchors], dim=0)
                tgt_lg_b = torch.stack([tgt_tlg_row[p:p + ndraft] for p in chosen_anchors], dim=0)

                seq_loss_val, m_seq = chunked_lm_loss_backward(
                    model, all_fn, anc_toks, tgt_gr_b, tgt_id_b, tgt_lg_b,
                    lm_w_dev, slot_w, tcfg, scaler, float(total_micro_units),
                )
                step_loss_sum += seq_loss_val / float(total_micro_units)
                step_ce_sum += m_seq["loss_ce"]
                step_fkl_sum += m_seq["loss_fkl"]
                step_rkl_sum += m_seq["loss_rkl"]
                step_eal_sum += m_seq["loss_eal"]
                step_wtv_sum += m_seq["loss_wtv"]
                step_margin_sum += m_seq["loss_margin"]
                step_sel_sum += m_seq["loss_sel"]
                del all_fn, fn_list, kvs

            # Cross-step Draft-OPD hard-anchor replay micro-batch (backward per item so logit VRAM stays <= 1 anchor!)
            if replay_items:
                rep_denom = float(len(replay_items) * total_micro_units)
                for r_item in replay_items:
                    l_r, _ = _train_step_on_replay_item(
                        model, r_item, embed_fn, lm_w_dev, slot_w, tcfg, dev, use_autocast, amp_dtype, model_dtype,
                        layer_runner=layer_runner,
                    )
                    scaled_r = l_r / rep_denom
                    if not torch.isfinite(scaled_r):
                        raise FloatingPointError(f"Non-finite Draft-OPD replay loss at step {step}")
                    scaler.scale(scaled_r).backward()
                    step_loss_sum += float(l_r.detach().item()) / rep_denom
                    del l_r, scaled_r

            # Optional L2-SP anchoring penalty keeping fine-tuned draft close to base anchor weights
            if float(tcfg.l2sp_weight) > 0.0:
                l_l2sp = v6a.compute_l2sp_penalty(model, init_state_cpu, l2sp_weight=tcfg.l2sp_weight)
                if not torch.isfinite(l_l2sp):
                    raise FloatingPointError(f"Non-finite L2-SP penalty at step {step}")
                scaler.scale(l_l2sp).backward()
                step_l2sp_val = float(l_l2sp.detach().item())
                step_loss_sum += step_l2sp_val
                del l_l2sp

            # Clean GradScaler unscale -> clip_grad_norm_ -> step -> update (safe for V100 FP16!)
            scaler.unscale_(opt)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip).item())
            scaler_skipped = False
            ema_eff = 0.0
            if scaler.is_enabled():
                scale_before = float(scaler.get_scale())
                scaler.step(opt)
                scaler.update()
                scale_after = float(scaler.get_scale())
                scaler_skipped = (not math.isfinite(grad_norm)) or (scale_after < scale_before)
                if not scaler_skipped:
                    sched.step()
                    if ema is not None:
                        ema_eff = ema.update(model)
            else:
                if not math.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite gradient norm at step {step}: {grad_norm}")
                opt.step()
                sched.step()
                if ema is not None:
                    ema_eff = ema.update(model)

            step_rec = {
                "step": step,
                "loss": round(step_loss_sum, 5),
                "loss_ce": round(step_ce_sum / micro_count, 5),
                "loss_fkl": round(step_fkl_sum / micro_count, 5),
                "loss_rkl": round(step_rkl_sum / micro_count, 5),
                "loss_eal": round(step_eal_sum / micro_count, 5),
                "loss_wtv": round(step_wtv_sum / micro_count, 5),
                "loss_margin": round(step_margin_sum / micro_count, 5),
                "loss_l2sp": round(step_l2sp_val, 6),
                "loss_sel": round(step_sel_sum / micro_count, 5),
                "ema_decay_eff": round(ema_eff, 6),
                "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else None,
                "scaler_scale": float(scaler.get_scale()) if scaler.is_enabled() else 1.0,
                "scaler_skipped": bool(scaler_skipped),
                "lr_bb": float(opt.param_groups[0]["lr"]),
                "lr_fc": float(opt.param_groups[1]["lr"]),
                "lr_sel": float(opt.param_groups[2]["lr"]),
                "n_base": step_base_cnt,
                "n_swift": step_swift_cnt,
                "opd_err_base": round(float(np.mean(opd_err_rates["base"])), 4) if opd_err_rates["base"] else None,
                "opd_err_swift": round(float(np.mean(opd_err_rates["swift"])), 4) if opd_err_rates["swift"] else None,
                "opd_replay_len": len(replay_buf),
            }
            history.append(step_rec)

            if not quiet and (step == 1 or step % max(1, min(10, tcfg.eval_every)) == 0 or step == tcfg.steps):
                gn_str = f"{step_rec['grad_norm']:.2f}" if step_rec["grad_norm"] is not None else "SKIP"
                print(
                    f"  [step {step:4d}/{tcfg.steps}] loss={step_rec['loss']:.4f} "
                    f"(ce={step_rec['loss_ce']:.3f} fkl={step_rec['loss_fkl']:.3f} rkl={step_rec['loss_rkl']:.3f} "
                    f"eal={step_rec['loss_eal']:.3f} wtv={step_rec['loss_wtv']:.3f} mgn={step_rec['loss_margin']:.3f}) "
                    f"gnorm={gn_str} mix={step_base_cnt}B/{step_swift_cnt}S "
                    f"opd_buf={len(replay_buf)}",
                    flush=True,
                )

            if (tcfg.eval_every > 0 and step % tcfg.eval_every == 0) or step == tcfg.steps:
                eval_ctx = ema.swap_into(model) if ema is not None else contextlib.nullcontext()
                with eval_ctx:
                    ev = evaluate_dual_base_swift(
                        model, val_base, val_swift, embed_fn, lm_w_dev,
                        anchor_stride=tcfg.val_anchor_stride, max_anchors_per_seq=tcfg.val_anchors_per_seq,
                        amp_dtype=amp_dtype,
                    )
                    score = float(ev["min_al_k4"]) + float(tcfg.wise_mean_tiebreak) * float(ev["mean_al_k4"])
                    val_history.append({"step": step, **ev, "score": round(score, 5), "used_ema": bool(ema is not None)})
                    if score > best_live_score:
                        best_live_score = score
                        best_live_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if not quiet:
                    print(
                        f"  [VAL step {step:4d}] AL_base={ev['al_k4_base']:.4f} AL_swift={ev['al_k4_swift']:.4f} "
                        f"min={ev['min_al_k4']:.4f} mean={ev['mean_al_k4']:.4f} (best_score={best_live_score:.4f})",
                        flush=True,
                    )
                model.train()

            if tcfg.save_every > 0 and step % tcfg.save_every == 0 and step < tcfg.steps:
                save_ctx = ema.swap_into(model) if ema is not None else contextlib.nullcontext()
                with save_ctx:
                    save_hf_drafter_checkpoint(
                        model, out_dir / f"ckpt_step_{step:04d}",
                        base_config_dict=base_config_dict,
                        metadata={"step": step, "last_step_rec": step_rec, "used_ema": bool(ema is not None)},
                    )

        # 3. Run Decoupled 2D WiSE-FT Sweep (`alpha_bb x alpha_fc`, `alpha_sel`) using best live (or EMA) weights!
        if best_live_state_cpu is not None:
            ft_state_cpu = best_live_state_cpu
        elif ema is not None:
            ft_state_cpu = ema.state_dict_cpu()
        else:
            ft_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if not quiet:
            print(
                f"[codistill] Running Decoupled WiSE-FT 2D Sweep "
                f"(alpha_bb={list(tcfg.wise_alpha_bb)} x alpha_fc={list(tcfg.wise_alpha_fc)}) ...",
                flush=True,
            )
        best_wise_sd_cpu, wise_report = run_decoupled_wise_ft_sweep(
            model, init_state_cpu, ft_state_cpu, val_base, val_swift, embed_fn, lm_w_dev,
            alpha_bb_grid=tcfg.wise_alpha_bb,
            alpha_fc_grid=tcfg.wise_alpha_fc,
            alpha_sel_grid=tcfg.wise_alpha_sel,
            mean_tiebreak=tcfg.wise_mean_tiebreak,
            anchor_stride=tcfg.val_anchor_stride,
            max_anchors_per_seq=tcfg.val_anchors_per_seq,
            amp_dtype=amp_dtype,
            quiet=quiet,
        )
    finally:
        if qat_session is not None:
            qat_session.disable()
        for _h in cb_boost_handles:
            _h.remove()
        cb_boost_handles.clear()

    # 4. Save winning Pareto-optimal HF checkpoint + full JSON training & WiSE-FT report
    win_dir = out_dir / "best_wise_ft_hf"
    save_hf_drafter_checkpoint(
        model, win_dir,
        base_config_dict=base_config_dict,
        metadata={"winner": wise_report["winner"], "eval_before": eval_before},
    )

    summary = {
        "config": dataclasses.asdict(tcfg),
        "resolved_amp_dtype": amp_name,
        "grad_scaler_enabled": bool(scaler.is_enabled()),
        "drafter_device": str(dev),
        "teacher_device": str(getattr(teacher, "device", dev)),
        "w4q8_qat_patched_modules": qat_patched_count,
        "ema_updates": int(ema.num_updates) if ema is not None else 0,
        "torch_compile_active": bool(compiled_active),
        "on_policy_rollout": bool(tcfg.on_policy_rollout),
        "dead_codebook_revival": revival_report,
        "vram_accounting": estimate_a100_vram_gib(
            grad_checkpoint=tcfg.grad_checkpoint,
            seqs_per_sweep=tcfg.seqs_per_sweep,
            seq_len=tcfg.seq_len,
            split_2gpu=(str(getattr(teacher, "device", dev)) != str(dev)),
            amp_dtype=amp_name,
            lm_chunk_tokens=tcfg.lm_chunk_tokens,
            hx_on_cpu=(str(getattr(teacher, "hx_device", "")) == "cpu"),
        ),
        "eval_before": eval_before,
        "train_history": history,
        "val_history": val_history,
        "wise_ft_sweep": wise_report,
        "winner_hf_dir": str(win_dir),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "codistill_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary, val_base, val_swift, best_wise_sd_cpu


# =============================================================================
# 7. Prompt Dataset Loader (5-Domain Stratified Train/Val Split, Zero Leakage)
# =============================================================================

def load_5domain_prompt_ids(
    *,
    prompts_jsonl: Optional[Path],
    tokens_pt: Optional[Path],
    model_dir: Path,
    fitq_repo_dir: Optional[Path],
    seq_len: int,
    max_rows: int = 256,
    val_frac: float = 0.15,
    seed: int = 20261214,
    domain_scheme: str = "v5",
) -> Tuple[torch.Tensor, List[str], torch.Tensor, List[str]]:
    """
    Load balanced 5-domain token sequences (`v5`: code/math/reasoning/chat/agentic,
    `v6b`: code/math/json/arabic/general) and perform a strict document-level stratified
    train/val split (zero leakage!).
    """
    classify_fn = v6a.classify_domain_v6b if domain_scheme == "v6b" else classify_domain_5
    dom_palette = v6a.V6B_DOMAINS if domain_scheme == "v6b" else DOMAINS_5
    if tokens_pt is not None and tokens_pt.is_file():
        obj = torch.load(str(tokens_pt), map_location="cpu", weights_only=False)
        ids = (obj["ids"] if isinstance(obj, dict) else obj)[:max_rows, :seq_len].long().contiguous()
        raw_doms = obj.get("domains") if isinstance(obj, dict) else None
        domains = (
            [classify_fn(raw_doms[i], i) for i in range(ids.shape[0])]
            if raw_doms is not None
            else [dom_palette[i % len(dom_palette)] for i in range(ids.shape[0])]
        )
    elif prompts_jsonl is not None and prompts_jsonl.is_file():
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        rows_ids: List[torch.Tensor] = []
        domains = []
        with open(prompts_jsonl, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "input_ids" in rec:
                    arr = list(rec["input_ids"])
                elif "messages" in rec and hasattr(tok, "apply_chat_template"):
                    txt = tok.apply_chat_template(rec["messages"], tokenize=False, add_generation_prompt=False)
                    arr = tok.encode(txt, add_special_tokens=False)
                else:
                    txt = str(rec.get("text") or rec.get("prompt") or "")
                    arr = tok.encode(txt, add_special_tokens=False)
                if len(arr) < seq_len:
                    continue
                rows_ids.append(torch.tensor(arr[:seq_len], dtype=torch.long))
                domains.append(classify_fn(rec.get("domain", rec.get("source", "")), idx))
                if len(rows_ids) >= max_rows:
                    break
        if not rows_ids:
            raise ValueError(f"No sequences >= seq_len={seq_len} found in {prompts_jsonl}")
        ids = torch.stack(rows_ids, dim=0).contiguous()
    elif fitq_repo_dir is not None:
        repo_s = str(fitq_repo_dir.resolve())
        if repo_s not in sys.path:
            sys.path.insert(0, repo_s)
        from fitq.eval_text import _load_eval_tokens  # type: ignore[import-not-found]

        eval_sig = inspect.signature(_load_eval_tokens).parameters

        def _call_fitq_tok(src_list: Sequence[str], n_max: int) -> Tuple[torch.Tensor, List[str]]:
            kw: Dict[str, Any] = {"max_rows": int(n_max), "seq_len": int(seq_len)}
            if "score_tokens" in eval_sig:
                kw["score_tokens"] = "auto"
            if "kl_mask" in eval_sig:
                kw["kl_mask"] = "auto"
            if "trust_remote_code" in eval_sig:
                kw["trust_remote_code"] = True
            tok_ids, _, _, info = _load_eval_tokens(list(src_list), str(model_dir), **kw)
            tok_ids = tok_ids[:n_max, :seq_len].long().contiguous()
            raw_meta: Sequence[Any] = []
            if isinstance(info, dict):
                for _k in ("row_domains", "row_meta", "sources", "rows"):
                    _v = info.get(_k)
                    if isinstance(_v, (list, tuple)) and _v:
                        raw_meta = _v
                        break
            doms = [classify_fn(raw_meta[i] if i < len(raw_meta) else "", i) for i in range(tok_ids.shape[0])]
            return tok_ids, doms

        calib_gz = fitq_repo_dir / "fitq" / "text" / "default_calib.jsonl.gz"
        eval_gz = fitq_repo_dir / "fitq" / "text" / "default_eval.jsonl.gz"
        if calib_gz.is_file() and eval_gz.is_file():
            # Strictly disjoint corpora when both bundled fitq files exist (zero eval leakage!)
            n_val = max(5, min(64, int(round(max_rows * val_frac))))
            tr_ids, tr_doms = _call_fitq_tok([str(calib_gz)], max_rows)
            va_ids, va_doms = _call_fitq_tok([str(eval_gz)], n_val)
            return tr_ids, tr_doms, va_ids, va_doms

        eval_src = [str(eval_gz)] if eval_gz.is_file() else ["default"]
        ids, domains = _call_fitq_tok(eval_src, max_rows)
    else:
        raise ValueError("Provide --prompts-jsonl, --tokens-pt, or --fitq-repo for prompt token loading")

    # Document-level stratified split across domains (zero eval leakage!)
    rng = np.random.default_rng(seed)
    by_dom: Dict[str, List[int]] = {}
    for i, d in enumerate(domains):
        by_dom.setdefault(d, []).append(i)
    tr_idx: List[int] = []
    va_idx: List[int] = []
    for _, idxs in sorted(by_dom.items()):
        idxs_shuf = list(idxs)
        rng.shuffle(idxs_shuf)
        n_v = max(1, int(round(len(idxs_shuf) * val_frac))) if len(idxs_shuf) >= 2 else 0
        va_idx.extend(idxs_shuf[:n_v])
        tr_idx.extend(idxs_shuf[n_v:])
    if not va_idx:
        va_idx = [int(ids.shape[0]) - 1]
        tr_idx = list(range(max(1, int(ids.shape[0]) - 1)))
    if not tr_idx:
        tr_idx = list(va_idx)

    return (
        ids[tr_idx].contiguous(), [domains[i] for i in tr_idx],
        ids[va_idx].contiguous(), [domains[i] for i in va_idx],
    )


# =============================================================================
# 8. CLI Entrypoint (Colab A100 80 GB)
# =============================================================================

def _parse_float_grid(spec: str) -> Tuple[float, ...]:
    vals = [float(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Empty float grid: {spec!r}")
    return tuple(vals)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Track-2 Online Co-Resident Unified Base+Swift DFlash2 Co-Distillation Trainer (A100 80 GB)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--dry-run", action="store_true",
                   help="Run self-contained synthetic dry-run (unit-test only, includes --cache-teacher-ram & --dump-final-hidden) and exit")
    p.add_argument("--teacher-backend", choices=("fitq", "fitq2", "auto"), default="fitq",
                   help="Online teacher backend: 'fitq' (FITQ 1.0 HxFile), 'fitq2' (FITQ 2.0 Container v2 safetensors), or 'auto'")
    p.add_argument("--teacher-a8-block-size", type=int, default=None,
                   help="Override FITQ 2.0 dynamic A8 block size (default: from fitq_manifest.json, typically 128)")
    p.add_argument("--fitq-repo", default=None, help="Path to fitq repo (e.g. /content/fitq-ac)")
    p.add_argument("--model-dir", default=None, help="Base Qwen4-35B-A3B HF dir (tokenizer, arch, embed_tokens)")
    p.add_argument("--fitq-model-dir", default=None, help="Locked Harmony V5-A fitq_model_ac directory")
    p.add_argument("--swift-source", nargs="+", default=None,
                   help="Swift-Qwen4 130-matrix attention source: HF safetensors dir, GGUF shard(s)/dir, or .q4sc")
    p.add_argument("--drafter-repo", default=DEFAULT_DRAFTER_REPO,
                   help="Initial DFlash2 checkpoint local dir or HF repo ID (default: OceanZ/Qwen4-35B-A3B-DFlash2)")
    p.add_argument("--prompts-jsonl", default=None, help="5-domain JSONL prompt corpus (code/math/reasoning/chat/agentic)")
    p.add_argument("--tokens-pt", default=None, help="Optional pre-tokenized .pt bundle {ids, domains}")
    p.add_argument("--max-rows", type=int, default=256)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--out-dir", default=None, help="Output directory for checkpoints, reports, and .q4d artifacts")
    # Training & Track-2 Co-Residency
    p.add_argument("--cache-teacher-ram", action="store_true", default=False,
                   help="Run ONE 40-layer sweep over all val+train Base+Swift seqs into CPU RAM (~12 GiB), free teacher trunk VRAM, and train 40x faster")
    p.add_argument("--dump-final-hidden", default=None,
                   help="Optional .pt path to save evenly subsampled FP32 V5-A base final hidden states [N, D] (0 extra sweep; Rule-1 LPC1 gate)")
    p.add_argument("--dump-final-hidden-count", type=int, default=2048,
                   help="Number of V5-A base final hidden vectors to dump when --dump-final-hidden is set (default: 2048)")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--seqs-per-sweep", type=int, default=16)
    p.add_argument("--swift-ratio", type=float, default=0.40, help="Fraction of online training batches using Swift attention (default: 0.40)")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--teacher-micro-bs", type=int, default=2)
    p.add_argument("--teacher-activation", default="a8", choices=("a8", "bf16"))
    p.add_argument("--teacher-top-k", type=int, default=64)
    p.add_argument("--ndraft-train", type=int, default=3, help="Number of draft slots trained (default: 3 -> 4-token block)")
    p.add_argument("--anchors-per-seq", type=int, default=16)
    p.add_argument("--anchor-stride", type=int, default=16)
    p.add_argument("--val-anchors-per-seq", type=int, default=24)
    p.add_argument("--val-anchor-stride", type=int, default=24)
    # Optimizer & Algorithmic Stack
    p.add_argument("--lr-bb", type=float, default=1.5e-5)
    p.add_argument("--lr-fc", type=float, default=4.0e-5)
    p.add_argument("--lr-sel", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dpace-gamma", type=float, default=2.5, help="dpace exponential position decay constant (default: 2.5)")
    p.add_argument("--ce-weight", type=float, default=0.35)
    p.add_argument("--kl-weight", type=float, default=0.65)
    p.add_argument("--rkl-weight", type=float, default=0.25, help="AdaFlash clipped reverse-KL share of KL loss (default: 0.25)")
    p.add_argument("--rkl-clip", type=float, default=5.0, help="AdaFlash log-ratio clip bound (default: 5.0)")
    p.add_argument("--kl-temp", type=float, default=1.0)
    p.add_argument("--no-ada-conf-gate", dest="ada_conf_gate", action="store_false", default=True)
    p.add_argument("--sel-weight", type=float, default=0.50)
    p.add_argument("--opd-error-frac", type=float, default=0.70, help="Draft-OPD disagreement oversampling fraction (default: 0.70)")
    p.add_argument("--opd-replay-cap", type=int, default=64)
    p.add_argument("--opd-replay-per-step", type=int, default=4)
    p.add_argument("--opd-ctx-window", type=int, default=128)
    # Harmony V6-B / V7 Clean-Room Draft Aligner Upgrades (all cleanly toggleable!)
    p.add_argument("--v6b-align", action="store_true", default=False,
                   help="Enable Harmony V6-B alignment preset (skewed-RKL, EAL=0.15, margin=0.10, L2-SP=1e-3, EMA=0.995, W4Q8 QAT, v6b domains)")
    p.add_argument("--v7-bilingual", action="store_true", default=False,
                   help="Enable Harmony V7 bilingual preset (skewed-RKL, EAL=0.40, WTV=0.30, margin=0.10, L2-SP=1e-3, EMA=0.995, W4Q8 QAT, --revive-dead-codebooks, v6b domains)")
    p.add_argument("--rkl-mode", choices=("clipped", "skewed"), default=None,
                   help="Reverse KL mode: 'clipped' (AdaFlash) or 'skewed' (KL(q||alpha*p+(1-alpha)*q))")
    p.add_argument("--skew-alpha", type=float, default=0.10,
                   help="Mixture weight alpha for skewed-reverse KL (default: 0.10)")
    p.add_argument("--eal-weight", type=float, default=None,
                   help="Differentiable Expected Accepted Length (EAL) surrogate loss weight (default: 0.0; 0.15 with --v6b-align; 0.40 with --v7-bilingual)")
    p.add_argument("--eal-temp", type=float, default=1.0,
                   help="Softmax temperature for differentiable EAL surrogate (default: 1.0)")
    p.add_argument("--wtv-weight", type=float, default=None,
                   help="Window Total Variation (WTV, arXiv:2609.24150) loss weight for T > 0 Coupled Sampling parity (default: 0.0; 0.30 with --v7-bilingual)")
    p.add_argument("--wtv-temp", type=float, default=1.0,
                   help="Softmax temperature for WTV loss (default: 1.0)")
    p.add_argument("--revive-dead-codebooks", dest="revive_dead_codebooks", action="store_true", default=None,
                   help="Detect and revive dead zero-scale / near-zero codebook groups (incl. 8,829 Arabic+Bidi tokens) and unfreeze codebooks")
    p.add_argument("--no-revive-dead-codebooks", dest="revive_dead_codebooks", action="store_false",
                   help="Disable dead-codebook revival even when --v7-bilingual is set")
    p.add_argument("--revive-init-mode", choices=("auto", "embed_pca", "isotropic"), default="auto",
                   help="Dead codebook row re-initialization mode: 'auto' (target embed PCA if available), 'embed_pca', or 'isotropic'")
    p.add_argument("--arabic-vocab-json", default=None,
                   help="Path to Qwen4 vocab.json for exact 8,829 Arabic+Bidi token codebook revival & LR boosting")
    p.add_argument("--codebook-arabic-lr-mult", type=float, default=3.0,
                   help="Effective LR/gradient multiplier on revived + Arabic codebook rows (default: 3.0)")
    p.add_argument("--codebook-qtype", choices=("q8_0", "q8_g64", "w4_g64"), default="q8_0",
                   help="Codebook qtype for .q4d export: 'q8_0'/'q8_g64' (default) or 'w4_g64' (-60.6 MiB RAM, 0 UFS IOPS)")
    p.add_argument("--emit-rowmajor-cold-codebook", default=None,
                   help="Optional path to emit 8 GB 64K Arabic-pinned hot + 272B/row Q8_0 row-major cold codebook sidecar on export")
    p.add_argument("--margin-weight", type=float, default=None,
                   help="Top-1 vs hardest-negative pairwise margin loss weight (default: 0.0; 0.10 with --v6b-align)")
    p.add_argument("--margin-delta", type=float, default=1.0,
                   help="Target logit margin between verifier greedy token and hardest negative (default: 1.0)")
    p.add_argument("--l2sp-weight", type=float, default=None,
                   help="L2-SP anchor penalty weight toward base draft weights (default: 0.0; 1e-3 with --v6b-align)")
    p.add_argument("--ema-decay", type=float, default=None,
                   help="EMA shadow parameter decay (0.0 disables; default: 0.0, 0.995 with --v6b-align)")
    p.add_argument("--w4q8-qat", dest="w4q8_qat", action="store_true", default=None,
                   help="Enable exact Harmony W4Q8 per-group STE QAT (W4_G64+FWHT64 + Q8 activations)")
    p.add_argument("--no-w4q8-qat", dest="w4q8_qat", action="store_false",
                   help="Disable Harmony W4Q8 STE QAT even when --v6b-align is set")
    p.add_argument("--no-qat-act-q8", dest="qat_act_q8", action="store_false", default=True,
                   help="Disable per-token Q8 activation STE inside W4Q8 QAT (weight-only W4 STE)")
    p.add_argument("--on-policy-rollout", action="store_true", default=False,
                   help="Generate 100%% bit-exact on-policy greedy verifier rollouts (zero train/test exposure bias)")
    p.add_argument("--on-policy-gen-tokens", type=int, default=32,
                   help="Greedy rollout continuation tokens per prompt when --on-policy-rollout is enabled (default: 32)")
    p.add_argument("--on-policy-eos-id", type=int, default=None,
                   help="Optional EOS token ID stopping early during on-policy greedy rollouts")
    p.add_argument("--on-policy-cache-pt", default=None,
                   help="Optional .pt path to cache/reuse on-policy rollout token trajectories across 2-arm soup runs")
    p.add_argument("--domain-scheme", choices=("v5", "v6b"), default=None,
                   help="5-domain stratification bucket scheme: 'v5' or 'v6b' (code/math/json/arabic/general)")
    p.add_argument("--compile", dest="use_compile", action="store_true", default=False,
                   help="Enable optional torch.compile acceleration for DFlash2 layers on A100")
    p.add_argument("--resume-from", default=None,
                   help="Optional HF checkpoint dir (or model.safetensors) to resume drafter weights from")
    # Precision, Multi-GPU Split, Checkpointing, WiSE-FT Sweep & Export
    p.add_argument("--amp-dtype", choices=("bf16", "fp16", "fp32"), default=None,
                   help="AMP compute dtype: 'bf16' (A100+, auto-falls back to 'fp16' on sm_<80 V100), 'fp16' (+GradScaler), or 'fp32'")
    p.add_argument("--bf16", dest="bf16_flag", action="store_true", default=None,
                   help="Backward-compatible alias for --amp-dtype bf16")
    p.add_argument("--no-bf16", dest="bf16_flag", action="store_false",
                   help="Backward-compatible alias for --amp-dtype fp32")
    p.add_argument("--lm-chunk-tokens", type=int, default=256,
                   help="Max tokens per lm_head FP32 CE/KL backward chunk (default: 256, caps V100 16 GB <= 14 GiB)")
    p.add_argument("--teacher-hx-device", choices=("auto", "cpu", "gpu"), default="auto",
                   help="Where fitq HxFile backs packed tensors ('auto' uses cpu on <20 GB GPUs like V100 16 GB)")
    p.add_argument("--grad-checkpoint", action="store_true", default=True)
    p.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--wise-alpha-bb", default="0.0,0.25,0.5,0.75,1.0")
    p.add_argument("--wise-alpha-fc", default="0.0,0.25,0.5,0.75,1.0")
    p.add_argument("--wise-alpha-sel", default="1.0")
    p.add_argument("--export-q4d", default=None, help="Output W4Q8 .q4d path (e.g. dflash2_harmony_v5_ac_swift_w4q8.q4d)")
    p.add_argument("--export-w3-gate", default=None, help="Optional W3_G64 GPTQ/GSQ comparison gate .q4d path (~231 MiB)")
    p.add_argument("--w3-method", choices=("gptq_w3", "gsq_w3"), default="gptq_w3")
    p.add_argument("--gsq-steps", type=int, default=40)
    p.add_argument("--fwht-signs", dest="fwht_signs", action="store_true", default=True)
    p.add_argument("--no-fwht-signs", dest="fwht_signs", action="store_false")
    p.add_argument("--device", default=None, help="Single-device fallback (default: cuda:0 if available else cpu)")
    p.add_argument("--teacher-device", default=None,
                   help="Device for frozen V5-A teacher trunk (e.g. cuda:0 on Dual-V100; default: --device or cuda:0)")
    p.add_argument("--drafter-device", default=None,
                   help="Device for trainable 5L DFlash2 drafter + lm_head + loss (e.g. cuda:1 on Dual-V100; default: --device or cuda:0)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dry_run:
        import test_codistill_dryrun  # noqa: WPS433
        return int(test_codistill_dryrun.main())
    req_pairs: List[Tuple[str, Any]] = [
        ("--fitq-repo", args.fitq_repo),
        ("--model-dir", args.model_dir),
        ("--fitq-model-dir", args.fitq_model_dir),
        ("--out-dir", args.out_dir),
    ]
    if float(args.swift_ratio) > 0.0:
        req_pairs.append(("--swift-source", args.swift_source))
    missing = [flag for flag, val in req_pairs if not val]
    if missing:
        parser.error(f"the following arguments are required (unless --dry-run is passed): {', '.join(missing)}")
    teacher_dev, drafter_dev = resolve_teacher_drafter_devices(
        device=args.device,
        teacher_device=args.teacher_device,
        drafter_device=args.drafter_device,
    )
    if args.amp_dtype is not None:
        req_amp = args.amp_dtype
    elif args.bf16_flag is False:
        req_amp = "fp32"
    else:
        req_amp = "bf16"

    teacher_dt, teacher_amp_name, _ = resolve_amp_dtype(req_amp, teacher_dev)
    drafter_dt, drafter_amp_name, use_scaler = resolve_amp_dtype(req_amp, drafter_dev, quiet=(teacher_dev == drafter_dev))

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve Harmony V6-B / V7 alignment toggles (presets cleanly overridden by explicit flags!)
    v7_preset = bool(args.v7_bilingual)
    v6b_preset = bool(args.v6b_align) or v7_preset
    rkl_mode = args.rkl_mode if args.rkl_mode is not None else ("skewed" if v6b_preset else "clipped")
    eal_weight = (
        float(args.eal_weight)
        if args.eal_weight is not None
        else (0.40 if v7_preset else (0.15 if v6b_preset else 0.0))
    )
    wtv_weight = float(args.wtv_weight) if args.wtv_weight is not None else (0.30 if v7_preset else 0.0)
    margin_weight = float(args.margin_weight) if args.margin_weight is not None else (0.10 if v6b_preset else 0.0)
    l2sp_weight = float(args.l2sp_weight) if args.l2sp_weight is not None else (1e-3 if v6b_preset else 0.0)
    ema_decay = float(args.ema_decay) if args.ema_decay is not None else (0.995 if v6b_preset else 0.0)
    w4q8_qat = bool(args.w4q8_qat) if args.w4q8_qat is not None else v6b_preset
    revive_cb = bool(args.revive_dead_codebooks) if args.revive_dead_codebooks is not None else v7_preset
    domain_scheme = args.domain_scheme if args.domain_scheme is not None else ("v6b" if (v6b_preset or args.on_policy_rollout) else "v5")
    default_vocab = Path(args.model_dir) / "vocab.json"
    arabic_vocab_json = args.arabic_vocab_json or (str(default_vocab) if default_vocab.is_file() else None)

    tcfg = CodistillConfig(
        steps=args.steps,
        grad_accum=args.grad_accum,
        seqs_per_sweep=args.seqs_per_sweep,
        swift_ratio=args.swift_ratio,
        seq_len=args.seq_len,
        teacher_micro_bs=args.teacher_micro_bs,
        teacher_top_k=args.teacher_top_k,
        ndraft_train=args.ndraft_train,
        anchors_per_seq=args.anchors_per_seq,
        anchor_stride=args.anchor_stride,
        val_anchors_per_seq=args.val_anchors_per_seq,
        val_anchor_stride=args.val_anchor_stride,
        lr_bb=args.lr_bb,
        lr_fc=args.lr_fc,
        lr_sel=args.lr_sel,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        dpace_gamma=args.dpace_gamma,
        ce_weight=args.ce_weight,
        kl_weight=args.kl_weight,
        rkl_weight=args.rkl_weight,
        rkl_clip=args.rkl_clip,
        kl_temp=args.kl_temp,
        ada_conf_gate=args.ada_conf_gate,
        sel_weight=args.sel_weight,
        opd_error_frac=args.opd_error_frac,
        opd_replay_cap=args.opd_replay_cap,
        opd_replay_per_step=args.opd_replay_per_step,
        opd_ctx_window=args.opd_ctx_window,
        amp_dtype=drafter_amp_name,
        bf16=(drafter_amp_name == "bf16"),
        lm_chunk_tokens=args.lm_chunk_tokens,
        grad_checkpoint=args.grad_checkpoint,
        eval_every=args.eval_every,
        save_every=args.save_every,
        seed=args.seed,
        wise_alpha_bb=_parse_float_grid(args.wise_alpha_bb),
        wise_alpha_fc=_parse_float_grid(args.wise_alpha_fc),
        wise_alpha_sel=_parse_float_grid(args.wise_alpha_sel),
        cache_teacher_ram=bool(args.cache_teacher_ram),
        dump_final_hidden=args.dump_final_hidden,
        dump_final_hidden_count=int(args.dump_final_hidden_count),
        rkl_mode=rkl_mode,
        skew_alpha=float(args.skew_alpha),
        eal_weight=eal_weight,
        eal_temp=float(args.eal_temp),
        margin_weight=margin_weight,
        margin_delta=float(args.margin_delta),
        l2sp_weight=l2sp_weight,
        ema_decay=ema_decay,
        w4q8_qat=w4q8_qat,
        qat_act_q8=bool(args.qat_act_q8),
        qat_fwht_signs=bool(args.fwht_signs),
        on_policy_rollout=bool(args.on_policy_rollout),
        on_policy_gen_tokens=int(args.on_policy_gen_tokens),
        on_policy_eos_id=args.on_policy_eos_id,
        on_policy_cache_pt=args.on_policy_cache_pt,
        use_compile=bool(args.use_compile),
        resume_from=args.resume_from,
        wtv_weight=wtv_weight,
        wtv_temp=float(args.wtv_temp),
        revive_dead_codebooks=revive_cb,
        revive_init_mode=args.revive_init_mode,
        arabic_vocab_json=arabic_vocab_json,
        codebook_arabic_lr_mult=float(args.codebook_arabic_lr_mult),
        codebook_qtype=args.codebook_qtype,
        emit_rowmajor_cold_codebook=args.emit_rowmajor_cold_codebook,
    )

    split_2gpu = (str(teacher_dev) != str(drafter_dev))
    if args.teacher_hx_device == "cpu":
        hx_dev: Optional[torch.device] = torch.device("cpu")
    elif args.teacher_hx_device == "gpu":
        hx_dev = teacher_dev
    else:
        hx_dev = (
            torch.device("cpu")
            if (teacher_dev.type == "cuda" and torch.cuda.get_device_properties(teacher_dev).total_memory < 20 * (1024 ** 3))
            else teacher_dev
        )
    print(
        f"[codistill] Devices: teacher={teacher_dev} ({teacher_amp_name}, hx={hx_dev}) | "
        f"drafter={drafter_dev} ({drafter_amp_name}, scaler={use_scaler}, lm_chunk={tcfg.lm_chunk_tokens}) | split_2gpu={split_2gpu}",
        flush=True,
    )
    print("[codistill] Estimated VRAM footprint:", json.dumps(estimate_a100_vram_gib(
        teacher_backend=args.teacher_backend,
        grad_checkpoint=tcfg.grad_checkpoint,
        seqs_per_sweep=tcfg.seqs_per_sweep,
        seq_len=tcfg.seq_len,
        split_2gpu=split_2gpu,
        amp_dtype=drafter_amp_name,
        lm_chunk_tokens=tcfg.lm_chunk_tokens,
        hx_on_cpu=(hx_dev.type == "cpu"),
    )), flush=True)

    # 1. Load optional 130 Swift attention weights into CPU bank (~2.38 GiB RAM, matching teacher dtype!)
    swift_bank: Optional[SwiftOverlayBank] = None
    if args.swift_source:
        swift_store_dt = teacher_dt if teacher_dt in (torch.float16, torch.bfloat16) else torch.float32
        print(f"[codistill] Loading 130 Swift attention matrices from {args.swift_source} (dtype={swift_store_dt}) ...", flush=True)
        swift_bank = SwiftOverlayBank.from_source(
            [Path(p) for p in args.swift_source],
            activation=args.teacher_activation,
            store_dtype=swift_store_dt,
            fitq_repo=Path(args.fitq_repo),
        )
        print(
            f"[codistill] SwiftOverlayBank ready: {swift_bank.num_matrices} matrices "
            f"({swift_bank.ram_mib:.1f} MiB CPU {swift_store_dt}, src={swift_bank.source_desc})",
            flush=True,
        )
    else:
        print("[codistill] Swift overlay omitted (Base-only V7 bilingual co-distillation mode)", flush=True)

    # 2. Load 5-domain stratified train/val prompt token sequences
    tr_ids, tr_doms, va_ids, va_doms = load_5domain_prompt_ids(
        prompts_jsonl=Path(args.prompts_jsonl) if args.prompts_jsonl else None,
        tokens_pt=Path(args.tokens_pt) if args.tokens_pt else None,
        model_dir=Path(args.model_dir),
        fitq_repo_dir=Path(args.fitq_repo),
        seq_len=tcfg.seq_len,
        max_rows=args.max_rows,
        val_frac=args.val_frac,
        seed=tcfg.seed,
        domain_scheme=domain_scheme,
    )
    print(f"[codistill] Loaded train={tuple(tr_ids.shape)} val={tuple(va_ids.shape)} ({domain_scheme} 5-domain stratified)", flush=True)

    # 3. Initialize 5-layer OceanZ DFlash2 drafter on `drafter_dev` (FP32 master weights for FP16 GradScaler & clean updates!)
    from safetensors.torch import load_file  # noqa: WPS433
    cfg_p, st_p = g4.resolve_drafter_files(args.drafter_repo)
    raw_cfg_dict = json.loads(cfg_p.read_text(encoding="utf-8"))
    d_cfg = g4.DFlash2Config.from_json_dict(raw_cfg_dict)
    drafter = g4.DFlash2DraftNet(d_cfg).to(drafter_dev)
    drafter.load_hf_state_dict(load_file(str(st_p), device="cpu"))
    # Snapshot true base draft anchor weights BEFORE applying optional --resume-from checkpoint!
    anchor_state_cpu = {k: v.detach().cpu().clone() for k, v in drafter.state_dict().items()}
    if args.resume_from:
        res_p = Path(args.resume_from)
        res_st = res_p / "model.safetensors" if res_p.is_dir() else res_p
        if not res_st.is_file():
            raise FileNotFoundError(f"--resume-from checkpoint not found: {res_st}")
        drafter.load_hf_state_dict(load_file(str(res_st), device="cpu"))
        print(f"[codistill] Resumed drafter weights from {res_st} (L2-SP/WiSE-FT anchored to {args.drafter_repo})", flush=True)
    # Keep FP32 master weights when FP16/FP32 (mandatory for GradScaler) and even on BF16 (~1.47 GiB)
    master_dt = torch.float32 if (use_scaler or drafter_amp_name == "fp32") else torch.bfloat16
    drafter.to(device=drafter_dev, dtype=master_dt)

    # 4. Initialize Track-2 Online Co-Resident Teacher on `teacher_dev` (FITQ 2.0 or FITQ 1.0)
    resolved_backend = args.teacher_backend
    if resolved_backend == "auto":
        resolved_backend = detect_fitq_container_version(Path(args.fitq_model_dir))
        print(f"[codistill] Auto-detected teacher container version: {resolved_backend}", flush=True)
    if resolved_backend == "fitq2":
        teacher: Any = Fitq2OnlineCoResidentTeacher(
            fitq_repo_dir=Path(args.fitq_repo),
            model_dir=Path(args.model_dir),
            fitq_model_dir=Path(args.fitq_model_dir),
            swift_bank=swift_bank,
            device=teacher_dev,
            dtype=teacher_dt if teacher_dt in (torch.float16, torch.bfloat16) else torch.float32,
            lm_chunk_tokens=min(128, tcfg.lm_chunk_tokens),
            activation=args.teacher_activation,
            a8_block_size=args.teacher_a8_block_size,
            hidden_dim=d_cfg.hidden_size,
        )
    else:
        teacher = FitqOnlineCoResidentTeacher(
            fitq_repo_dir=Path(args.fitq_repo),
            model_dir=Path(args.model_dir),
            fitq_model_dir=Path(args.fitq_model_dir),
            swift_bank=swift_bank,
            device=teacher_dev,
            dtype=teacher_dt if teacher_dt in (torch.float16, torch.bfloat16) else torch.float32,
            hx_device=hx_dev,
            lm_chunk_tokens=min(128, tcfg.lm_chunk_tokens),
            activation=args.teacher_activation,
            hidden_dim=d_cfg.hidden_size,
        )

    try:
        summary, val_base, val_swift, _ = run_codistill_training(
            model=drafter,
            teacher=teacher,
            train_ids=tr_ids,
            train_domains=tr_doms,
            val_ids=va_ids,
            val_domains=va_doms,
            tcfg=tcfg,
            out_dir=out_dir,
            base_config_dict=raw_cfg_dict,
            anchor_state_cpu=anchor_state_cpu,
        )

        # 5. Export winning WiSE-FT checkpoint to W4Q8 .q4d (+ optional W3_G64 GPTQ/GSQ gate)
        if args.export_q4d or args.export_w3_gate:
            lm_exp_dt = drafter_dt if (drafter_dev.type == "cuda" and drafter_dt in (torch.float16, torch.bfloat16)) else torch.float32
            lm_w = teacher.lm_head_weight(drafter_dev, lm_exp_dt)
            exp_info = export_codistilled_q4d(
                drafter,
                out_w4q8_path=Path(args.export_q4d) if args.export_q4d else None,
                out_w3_gate_path=Path(args.export_w3_gate) if args.export_w3_gate else None,
                w3_method=args.w3_method,
                gsq_steps=args.gsq_steps,
                val_base=val_base,
                val_swift=val_swift,
                embed_fn=lambda toks: teacher.embed_tokens(toks, drafter_dev, next(drafter.parameters()).dtype),
                lm_head_w=lm_w,
                use_fwht_signs=args.fwht_signs,
                source_id=args.drafter_repo,
                codebook_qtype=tcfg.codebook_qtype,
                emit_rowmajor_cold_codebook=(
                    Path(tcfg.emit_rowmajor_cold_codebook) if tcfg.emit_rowmajor_cold_codebook else None
                ),
                vocab_json=(Path(tcfg.arabic_vocab_json) if tcfg.arabic_vocab_json else None),
                tokenizer_json=(
                    (Path(tcfg.arabic_vocab_json).parent / "tokenizer.json")
                    if (tcfg.arabic_vocab_json and (Path(tcfg.arabic_vocab_json).parent / "tokenizer.json").is_file())
                    else ((Path(args.model_dir) / "tokenizer.json") if (Path(args.model_dir) / "tokenizer.json").is_file() else None)
                ),
                device=drafter_dev,
                amp_dtype=drafter_dt,
                verify_readback=True,
            )
            summary["q4d_exports"] = exp_info
            (out_dir / "codistill_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print("[codistill] Q4D export summary:", json.dumps(exp_info, indent=2), flush=True)
    finally:
        teacher.close()

    print(
        f"[codistill] DONE in {summary['elapsed_sec']}s | winner={summary['wise_ft_sweep']['winner']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
