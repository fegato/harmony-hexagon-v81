#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/v6/kv_tail_ceiling_gate.py
===================================

Clean-Room Apache-2.0 Track-B Rule-1 Ceiling Gate for **EG-B9**:
  Rolling FP16 Recent-Token KV Tail on top of Harmony's **already-centered**
  `Q4_KV_FMT_K8V4_G64 + kv_v_center` across `Qwen4-35B-A3B`'s 10 QSA sparse
  attention layers (`L in {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`).

Strictly clean-room implementation authored solely from Harmony's own QSA KV
quantization spec (`dsp/qsa_attn.c` `Q4_KV_FMT_K8V4_G64` + `Q4_TID_KV_V_CENTER`).
Evaluates the Rolling FP16 Recent-Token Tail concept (`W in {128, 256, 512}`,
`2.5 / 5.0 / 10.0 MiB` tail ring across 10 QSA layers x 2 KV heads @ `20 KiB/tok`)
head-to-head against:
  (a) `fp16_ref`                : Exact IEEE FP16 K/V reference attention & logits
  (b) `q8_k8v8_g64`             : Harmony `Q4_KV_FMT_INT8_SYM` (G64 symmetric INT8 K & V)
  (c) `k8v4_uncentered`         : `Q4_KV_FMT_K8V4_G64` WITHOUT `kv_v_center`
  (d) `k8v4_centered`           : Harmony shipping baseline (`K8V4_G64 + kv_v_center`)
  (e) `k8v4_centered_tail_W{W}` : Harmony `K8V4_G64 + kv_v_center` + Rolling FP16 Tail

Hard Rule-1 GO Gate (EG-B9):
  - `GO_FP16_TAIL` ONLY IF at least one `W <= 512` achieves:
      `KLD_reduction_vs_centered >= 15.0%` OR `Top1_gain_vs_centered >= +0.30 pp`
    over Harmony's ALREADY-CENTERED `K8V4_G64 + kv_v_center` baseline.
  - Otherwise `NO_GO_KEEP_CENTERED_K8V4` (skip DSP tail buffer complexity & RAM cost).

Modes:
  - `--mode fitq_v6b`       : Blackwell G4 1-layer-at-a-time streaming evaluation on a real
                              `Harmony V6-B AC` (`fitq` `HxFile`) checkpoint (propagates all
                              regimes end-to-end across all 40 layers -> real logit KLD!).
  - `--mode synthetic_unit` : Deterministic local synthetic verification mode (unit testing
                              & pipeline sanity only; never used as real-model performance proof).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import inspect
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# 1. Exact Qwen4-35B-A3B QSA Geometry & EG-B9 Rule-1 Gate Constants
# =============================================================================

QSA_LAYER_IDS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
N_QSA_LAYERS = len(QSA_LAYER_IDS)  # 10
QSA_N_Q_HEADS = 16
QSA_N_KV_HEADS = 2
QSA_GQA_GROUP = QSA_N_Q_HEADS // QSA_N_KV_HEADS  # 8
QSA_HEAD_DIM = 256
QSA_KV_DIM = QSA_N_KV_HEADS * QSA_HEAD_DIM  # 512
QSA_ROTARY_DIM = 64  # Group 0 [0..63] = RoPE isolated; groups 1..3 [64..255] = NoPE
QSA_GROUP_SIZE = 64
QSA_GROUPS_PER_HEAD = QSA_HEAD_DIM // QSA_GROUP_SIZE  # 4
QSA_GROUPS_PER_TOK = QSA_KV_DIM // QSA_GROUP_SIZE  # 8
QSA_ATTN_SCALE = 1.0 / math.sqrt(float(QSA_HEAD_DIM))  # 0.0625

# Exact per-token KV footprints across all 10 QSA layers (Rule-2 full-system accounting)
# FP16: 10 layers * 2 KV heads * 256 head_dim * 2 (K+V) * 2 B = 20,480 B = 20.0 KiB/tok
FP16_KV_BYTES_PER_TOK_LAYER = QSA_N_KV_HEADS * QSA_HEAD_DIM * 2 * 2  # 2,048 B
FP16_KV_BYTES_PER_TOK_ALL_QSA = N_QSA_LAYERS * FP16_KV_BYTES_PER_TOK_LAYER  # 20,480 B (20 KiB)
# K8V4_G64: K=512 B (int8) + V=256 B (nibble u4) + scales=32 B (16x fp16) = 800 B/tok/layer
K8V4_KV_BYTES_PER_TOK_LAYER = 512 + 256 + 32  # 800 B
K8V4_KV_BYTES_PER_TOK_ALL_QSA = N_QSA_LAYERS * K8V4_KV_BYTES_PER_TOK_LAYER  # 8,000 B
# K8V8_G64 (Q8): K=512 B + V=512 B + scales=32 B = 1,056 B/tok/layer
K8V8_KV_BYTES_PER_TOK_LAYER = 512 + 512 + 32  # 1,056 B
K8V8_KV_BYTES_PER_TOK_ALL_QSA = N_QSA_LAYERS * K8V8_KV_BYTES_PER_TOK_LAYER  # 10,560 B
BYTES_PER_MIB = 1048576.0

DEFAULT_TAIL_WIDTHS: Tuple[int, ...] = (128, 256, 512)
DEFAULT_MAX_SPEC_K = 16

# Hard Rule-1 GO Gate thresholds (verbatim EG-B9 contract)
GATE_B9_MAX_TAIL_W = 512
GATE_B9_MIN_KLD_REDUCTION_PCT = 15.0
GATE_B9_MIN_TOP1_GAIN_PP = 0.30


def tail_ram_accounting(
    tail_width: int,
    *,
    n_qsa_layers: int = N_QSA_LAYERS,
    n_kv_heads: int = QSA_N_KV_HEADS,
    head_dim: int = QSA_HEAD_DIM,
    max_spec_k: int = DEFAULT_MAX_SPEC_K,
) -> Dict[str, float]:
    """
    Exact Rule-2 RAM accounting for a Rolling FP16 Recent-Token Tail of width `W`:
      - `tail_ring_ram_mib`      : Dedicated FP16 tail ring (`W * 20 KiB` across 10 QSA layers ->
                                   exact `2.50 / 5.00 / 10.00 MiB` for `W = 128 / 256 / 512`).
      - `net_delta_vs_k8v4_mib`  : Net RAM delta if tail slots displace `K8V4_G64` slots
                                   (`W * (20,480 - 8,000) = W * 12,480 B`).
      - `spec_runway_ram_mib`    : Optional speculative rollback runway (`max_spec_k * 20 KiB`,
                                   `0.3125 MiB` for `max_spec_k = 16`).
    """
    w = max(0, int(tail_width))
    fp16_bpt = int(n_qsa_layers) * int(n_kv_heads) * int(head_dim) * 2 * 2
    kv_dim = int(n_kv_heads) * int(head_dim)
    n_grp = kv_dim // QSA_GROUP_SIZE
    k8v4_bpt = int(n_qsa_layers) * (kv_dim + (kv_dim // 2) + (2 * n_grp * 2))
    ring_bytes = w * fp16_bpt
    net_bytes = w * max(0, fp16_bpt - k8v4_bpt)
    runway_bytes = (int(max_spec_k) * fp16_bpt) if w > 0 else 0
    return {
        "tail_width": w,
        "fp16_bytes_per_tok": fp16_bpt,
        "k8v4_bytes_per_tok": k8v4_bpt,
        "tail_ring_ram_bytes": ring_bytes,
        "tail_ring_ram_mib": round(ring_bytes / BYTES_PER_MIB, 6),
        "net_delta_vs_k8v4_mib": round(net_bytes / BYTES_PER_MIB, 6),
        "spec_runway_ram_mib": round(runway_bytes / BYTES_PER_MIB, 6),
        "total_ring_plus_runway_mib": round((ring_bytes + runway_bytes) / BYTES_PER_MIB, 6),
    }


# =============================================================================
# 2. Exact Harmony KV Quantizers (1:1 Bit-Exact Match to `dsp/qsa_attn.c`)
# =============================================================================

def _validate_kv_shape(x: np.ndarray, group_size: int = QSA_GROUP_SIZE) -> Tuple[int, ...]:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1 or (arr.shape[-1] % group_size) != 0:
        raise ValueError(f"Expected last dim multiple of {group_size}, got shape {arr.shape}")
    return arr.shape


def quant_dequant_fp16_np(x: np.ndarray) -> np.ndarray:
    """Exact `Q4_KV_FMT_FP16`: round-trip FP32 -> IEEE FP16 -> FP32."""
    return np.asarray(x, dtype=np.float16).astype(np.float32)


def quant_pack_int8_g64_np(
    x: np.ndarray,
    *,
    group_size: int = QSA_GROUP_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Harmony `Q4_KV_FMT_INT8_SYM` / `K8` path (`dsp/qsa_attn.c:353-373, 402-422`):
      - Group size `G = 64` (group 0 = RoPE `[0..63]` strictly isolated from NoPE `[64..255]`).
      - `s_f16 = fp16(max_abs(x_g) / 127.0)`
      - `q_i8  = clamp(rint(x_g / fp32(s_f16)), -127, 127)` (0 when `s_f16 == 0`)
    Returns `(q_i8 [..., D] int8, s_f16 [..., D // G] float16)`.
    """
    shape = _validate_kv_shape(x, group_size)
    d = shape[-1]
    ng = d // group_size
    xf = np.asarray(x, dtype=np.float32).reshape(*shape[:-1], ng, group_size)
    amax = np.max(np.abs(xf), axis=-1)  # [..., ng]
    s_f16 = (amax / np.float32(127.0)).astype(np.float16)
    s_f32 = s_f16.astype(np.float32)
    inv_s = np.where(s_f32 > np.float32(0.0), np.float32(1.0) / np.where(s_f32 > 0.0, s_f32, np.float32(1.0)), np.float32(0.0))
    q = np.clip(np.rint(xf * inv_s[..., None]), -127.0, 127.0).astype(np.int8)
    return q.reshape(shape), s_f16


def dequant_int8_g64_np(
    q_i8: np.ndarray,
    s_f16: np.ndarray,
    *,
    group_size: int = QSA_GROUP_SIZE,
) -> np.ndarray:
    """Exact Harmony `Q4_KV_FMT_INT8_SYM` / `K8` load (`dsp/qsa_attn.c:515-521, 540-545`)."""
    shape = q_i8.shape
    ng = shape[-1] // group_size
    qf = q_i8.reshape(*shape[:-1], ng, group_size).astype(np.float32)
    sf = s_f16.astype(np.float32)[..., None]
    return (qf * sf).reshape(shape)


def quant_pack_v4_g64_np(
    v: np.ndarray,
    v_center: Optional[np.ndarray] = None,
    *,
    group_size: int = QSA_GROUP_SIZE,
    v4_mode: str = "midriser_sym",
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Exact Harmony `Q4_KV_FMT_K8V4_G64` V-cache store (`dsp/qsa_attn.c:402-432`):
      - `vc = v - v_center` (per-channel V center subtracted before grouping).
      - Default `v4_mode == "midriser_sym"` (exact shipping `dsp/qsa_attn.c` formula):
          * `sv_f16 = fp16(max_abs(vc_g) / 7.5)`
          * `q_u4   = clamp(rint(vc_g / fp32(sv_f16) + 7.5), 0, 15)`
          * Packed nibble byte: `vd[..., i] = q[..., 2*i] | (q[..., 2*i + 1] << 4)`
      - Optional diagnostic `v4_mode == "asymmetric_u4"`:
          * Per-group `(vmin_f16, scale_f16 = fp16((vmax - vmin) / 15.0))`, `q in [0..15]`.
    Returns `(vd_u8 [..., D // 2] uint8, sv_f16 [..., D // G] float16, zp_f16 or None)`.
    """
    shape = _validate_kv_shape(v, group_size)
    d = shape[-1]
    ng = d // group_size
    vf = np.asarray(v, dtype=np.float32)
    if v_center is not None:
        vc = vf - np.asarray(v_center, dtype=np.float32)
    else:
        vc = vf
    vcg = vc.reshape(*shape[:-1], ng, group_size)

    if v4_mode == "midriser_sym":
        amax = np.max(np.abs(vcg), axis=-1)
        sv_f16 = (amax / np.float32(7.5)).astype(np.float16)
        sv_f32 = sv_f16.astype(np.float32)
        inv_s = np.where(
            sv_f32 > np.float32(0.0),
            np.float32(1.0) / np.where(sv_f32 > 0.0, sv_f32, np.float32(1.0)),
            np.float32(0.0),
        )
        q = np.clip(np.rint(vcg * inv_s[..., None] + np.float32(7.5)), 0.0, 15.0).astype(np.uint8)
        zp_f16 = None
    elif v4_mode == "asymmetric_u4":
        vmin = np.min(vcg, axis=-1)
        vmax = np.max(vcg, axis=-1)
        zp_f16 = vmin.astype(np.float16)
        zp_f32 = zp_f16.astype(np.float32)
        sv_f16 = (np.maximum(vmax - zp_f32, np.float32(0.0)) / np.float32(15.0)).astype(np.float16)
        sv_f32 = sv_f16.astype(np.float32)
        inv_s = np.where(
            sv_f32 > np.float32(0.0),
            np.float32(1.0) / np.where(sv_f32 > 0.0, sv_f32, np.float32(1.0)),
            np.float32(0.0),
        )
        q = np.clip(np.rint((vcg - zp_f32[..., None]) * inv_s[..., None]), 0.0, 15.0).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported v4_mode: {v4_mode!r}")

    q_flat = q.reshape(*shape[:-1], d)
    q0 = q_flat[..., 0::2]
    q1 = q_flat[..., 1::2]
    vd_u8 = (q0 | (q1 << np.uint8(4))).astype(np.uint8)
    return vd_u8, sv_f16, zp_f16


def dequant_v4_g64_np(
    vd_u8: np.ndarray,
    sv_f16: np.ndarray,
    v_center: Optional[np.ndarray] = None,
    *,
    group_size: int = QSA_GROUP_SIZE,
    v4_mode: str = "midriser_sym",
    zp_f16: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Exact Harmony `Q4_KV_FMT_K8V4_G64` V-cache load (`dsp/qsa_attn.c:540-554`):
      `v_out = (2 * q - 15) * (0.5 * sv) + v_center`
    """
    prefix = vd_u8.shape[:-1]
    d = vd_u8.shape[-1] * 2
    ng = d // group_size
    q = np.empty((*prefix, d), dtype=np.float32)
    q[..., 0::2] = (vd_u8 & np.uint8(0x0F)).astype(np.float32)
    q[..., 1::2] = (vd_u8 >> np.uint8(4)).astype(np.float32)
    qg = q.reshape(*prefix, ng, group_size)
    sv = sv_f16.astype(np.float32)[..., None]

    if v4_mode == "midriser_sym":
        sv_half = np.float32(0.5) * sv
        v_rec = ((np.float32(2.0) * qg - np.float32(15.0)) * sv_half).reshape(*prefix, d)
    elif v4_mode == "asymmetric_u4":
        if zp_f16 is None:
            raise ValueError("asymmetric_u4 dequant requires zp_f16")
        zp = zp_f16.astype(np.float32)[..., None]
        v_rec = (qg * sv + zp).reshape(*prefix, d)
    else:
        raise ValueError(f"Unsupported v4_mode: {v4_mode!r}")

    if v_center is not None:
        v_rec = v_rec + np.asarray(v_center, dtype=np.float32)
    return v_rec


def quant_dequant_k8v8_g64_np(k: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    qk, sk = quant_pack_int8_g64_np(k)
    qv, sv = quant_pack_int8_g64_np(v)
    return dequant_int8_g64_np(qk, sk), dequant_int8_g64_np(qv, sv)


def quant_dequant_k8v4_g64_np(
    k: np.ndarray,
    v: np.ndarray,
    v_center: Optional[np.ndarray] = None,
    *,
    v4_mode: str = "midriser_sym",
) -> Tuple[np.ndarray, np.ndarray]:
    qk, sk = quant_pack_int8_g64_np(k)
    qv, sv, zp = quant_pack_v4_g64_np(v, v_center, v4_mode=v4_mode)
    return dequant_int8_g64_np(qk, sk), dequant_v4_g64_np(qv, sv, v_center, v4_mode=v4_mode, zp_f16=zp)


# PyTorch GPU/CPU exact vectorized equivalents (bit-verified against NumPy packed C-ref!)
def quant_dequant_int8_g64_torch(x: torch.Tensor, group_size: int = QSA_GROUP_SIZE) -> torch.Tensor:
    orig_shape = x.shape
    d = orig_shape[-1]
    ng = d // group_size
    xf = x.float().reshape(*orig_shape[:-1], ng, group_size)
    amax = xf.abs().amax(dim=-1)
    s_f16 = (amax / 127.0).to(torch.float16)
    s_f32 = s_f16.float()
    inv_s = torch.where(s_f32 > 0.0, 1.0 / torch.where(s_f32 > 0.0, s_f32, torch.ones_like(s_f32)), torch.zeros_like(s_f32))
    q = torch.round(xf * inv_s.unsqueeze(-1)).clamp(-127.0, 127.0)
    return (q * s_f32.unsqueeze(-1)).reshape(orig_shape)


def quant_dequant_v4_g64_torch(
    v: torch.Tensor,
    v_center: Optional[torch.Tensor] = None,
    *,
    group_size: int = QSA_GROUP_SIZE,
    v4_mode: str = "midriser_sym",
) -> torch.Tensor:
    orig_shape = v.shape
    d = orig_shape[-1]
    ng = d // group_size
    vf = v.float()
    vc = (vf - v_center.float()) if v_center is not None else vf
    vcg = vc.reshape(*orig_shape[:-1], ng, group_size)
    if v4_mode == "midriser_sym":
        amax = vcg.abs().amax(dim=-1)
        sv_f16 = (amax / 7.5).to(torch.float16)
        sv_f32 = sv_f16.float()
        inv_s = torch.where(
            sv_f32 > 0.0,
            1.0 / torch.where(sv_f32 > 0.0, sv_f32, torch.ones_like(sv_f32)),
            torch.zeros_like(sv_f32),
        )
        q = torch.round(vcg * inv_s.unsqueeze(-1) + 7.5).clamp(0.0, 15.0)
        rec = ((2.0 * q - 15.0) * (0.5 * sv_f32.unsqueeze(-1))).reshape(orig_shape)
    elif v4_mode == "asymmetric_u4":
        vmin = vcg.amin(dim=-1)
        vmax = vcg.amax(dim=-1)
        zp_f32 = vmin.to(torch.float16).float()
        sv_f32 = (torch.clamp(vmax - zp_f32, min=0.0) / 15.0).to(torch.float16).float()
        inv_s = torch.where(
            sv_f32 > 0.0,
            1.0 / torch.where(sv_f32 > 0.0, sv_f32, torch.ones_like(sv_f32)),
            torch.zeros_like(sv_f32),
        )
        q = torch.round((vcg - zp_f32.unsqueeze(-1)) * inv_s.unsqueeze(-1)).clamp(0.0, 15.0)
        rec = (q * sv_f32.unsqueeze(-1) + zp_f32.unsqueeze(-1)).reshape(orig_shape)
    else:
        raise ValueError(f"Unsupported v4_mode: {v4_mode!r}")
    if v_center is not None:
        rec = rec + v_center.float()
    return rec


# =============================================================================
# 3. Online Per-Channel V Running-Mean Calibrator (`kv_v_center`)
# =============================================================================

class WelfordChannelMean:
    """
    Numerically stable per-channel running mean accumulator for `kv_v_center[512]`
    (zero eval leakage when calibrated strictly on disjoint calibration tokens).
    """

    def __init__(self, dim: int = QSA_KV_DIM) -> None:
        self.dim = int(dim)
        self.count: int = 0
        self._mean = np.zeros(self.dim, dtype=np.float64)

    def update_batch(self, v_batch: np.ndarray) -> None:
        arr = np.asarray(v_batch, dtype=np.float64).reshape(-1, self.dim)
        n = int(arr.shape[0])
        if n == 0:
            return
        batch_mean = arr.mean(axis=0)
        new_count = self.count + n
        delta = batch_mean - self._mean
        self._mean = self._mean + delta * (float(n) / float(new_count))
        self.count = new_count

    def mean_f32(self) -> np.ndarray:
        return self._mean.astype(np.float32).copy()


# =============================================================================
# 4. Clean-Room Rolling FP16 Recent-Token KV Tail State Machine
# =============================================================================

class RollingFP16TailKVCache:
    """
    Clean-room exact simulator for a single QSA layer's KV cache combining:
      1. Main backing store in Harmony `Q4_KV_FMT_K8V4_G64 + kv_v_center`
         (`kd_i8 [cap, 512]`, `vd_u8 [cap, 256]`, `sk_f16 [cap, 8]`, `sv_f16 [cap, 8]`),
      2. Rolling FP16 Recent-Token Tail ring of active width `W` (`tail_width`) plus a
         speculative staging runway `max_spec_k` (`ring_cap = W + max_spec_k`).

    Key Hardware-Exact Invariants:
      - **Exact Tail Graduation:** Whenever a committed token advances `logical_len` past `W`,
        the oldest tail token `grad_pos = logical_len - W - 1` graduates from its FP16 ring
        slot (`grad_pos % ring_cap`) directly into the `K8V4_G64 + kv_v_center` backing store.
      - **Zero-Corruption Ring Wrap-Around:** `ring_pos[slot]` tracks exact logical position for
        every live ring slot across arbitrary `logical_len >> W` wrap cycles.
      - **Bit-Exact Speculative Rollback Invariance:** `append_speculative(K)` (`K <= max_spec_k`)
        writes speculative tokens into the FP16 runway WITHOUT prematurely graduating or
        overwriting `[L_commit - W .. L_commit - 1]`. Calling `rollback_and_commit(accepted_len)`
        leaves BOTH the packed `K8V4_G64` backing store AND all active FP16 tail slots 100%
        bit-identical to directly committing `accepted_len` tokens with zero speculation.
    """

    def __init__(
        self,
        *,
        max_ctx_len: int,
        tail_width: int = 256,
        max_spec_k: int = DEFAULT_MAX_SPEC_K,
        n_kv_heads: int = QSA_N_KV_HEADS,
        head_dim: int = QSA_HEAD_DIM,
        v_center: Optional[np.ndarray] = None,
        v4_mode: str = "midriser_sym",
    ) -> None:
        if max_ctx_len <= 0:
            raise ValueError("max_ctx_len must be > 0")
        if tail_width < 0:
            raise ValueError("tail_width must be >= 0")
        if max_spec_k < 0:
            raise ValueError("max_spec_k must be >= 0")

        self.max_ctx_len = int(max_ctx_len)
        self.tail_width = int(tail_width)
        self.max_spec_k = int(max_spec_k)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.kv_dim = self.n_kv_heads * self.head_dim
        if (self.kv_dim % QSA_GROUP_SIZE) != 0:
            raise ValueError(f"kv_dim={self.kv_dim} must be a multiple of {QSA_GROUP_SIZE}")
        self.n_groups = self.kv_dim // QSA_GROUP_SIZE
        self.v4_mode = str(v4_mode)

        if v_center is not None:
            vc = np.asarray(v_center, dtype=np.float32).reshape(self.kv_dim)
            self.v_center: Optional[np.ndarray] = vc.copy()
        else:
            self.v_center = None

        # Main packed K8V4_G64 backing store
        self.kd_i8 = np.zeros((self.max_ctx_len, self.kv_dim), dtype=np.int8)
        self.vd_u8 = np.zeros((self.max_ctx_len, self.kv_dim // 2), dtype=np.uint8)
        self.sk_f16 = np.zeros((self.max_ctx_len, self.n_groups), dtype=np.float16)
        self.sv_f16 = np.zeros((self.max_ctx_len, self.n_groups), dtype=np.float16)
        self.zp_f16 = (
            np.zeros((self.max_ctx_len, self.n_groups), dtype=np.float16)
            if self.v4_mode == "asymmetric_u4"
            else None
        )

        # Rolling FP16 tail ring + speculative runway
        self.ring_cap = (self.tail_width + self.max_spec_k) if self.tail_width > 0 else 0
        if self.ring_cap > 0:
            self.ring_k_f16 = np.zeros((self.ring_cap, self.kv_dim), dtype=np.float16)
            self.ring_v_f16 = np.zeros((self.ring_cap, self.kv_dim), dtype=np.float16)
            self.ring_pos = np.full((self.ring_cap,), -1, dtype=np.int64)
        else:
            self.ring_k_f16 = np.zeros((0, self.kv_dim), dtype=np.float16)
            self.ring_v_f16 = np.zeros((0, self.kv_dim), dtype=np.float16)
            self.ring_pos = np.zeros((0,), dtype=np.int64)

        self.logical_len: int = 0
        self.committed_len: int = 0
        self.graduated_len: int = 0
        self.graduation_count: int = 0

    def _store_k8v4_slot(self, pos: int, k_f32: np.ndarray, v_f32: np.ndarray) -> None:
        qk, sk = quant_pack_int8_g64_np(k_f32)
        qv, sv, zp = quant_pack_v4_g64_np(v_f32, self.v_center, v4_mode=self.v4_mode)
        self.kd_i8[pos] = qk
        self.sk_f16[pos] = sk
        self.vd_u8[pos] = qv
        self.sv_f16[pos] = sv
        if self.zp_f16 is not None and zp is not None:
            self.zp_f16[pos] = zp

    def _load_k8v4_slot(self, pos: int) -> Tuple[np.ndarray, np.ndarray]:
        k = dequant_int8_g64_np(self.kd_i8[pos], self.sk_f16[pos])
        zp = self.zp_f16[pos] if self.zp_f16 is not None else None
        v = dequant_v4_g64_np(self.vd_u8[pos], self.sv_f16[pos], self.v_center, v4_mode=self.v4_mode, zp_f16=zp)
        return k, v

    def _graduate_one(self, grad_pos: int) -> None:
        slot = grad_pos % self.ring_cap
        if int(self.ring_pos[slot]) != grad_pos:
            raise RuntimeError(
                f"Tail ring corruption at graduation: expected pos {grad_pos} at slot {slot}, "
                f"found {int(self.ring_pos[slot])}"
            )
        k_f32 = self.ring_k_f16[slot].astype(np.float32)
        v_f32 = self.ring_v_f16[slot].astype(np.float32)
        self._store_k8v4_slot(grad_pos, k_f32, v_f32)
        self.graduated_len = grad_pos + 1
        self.graduation_count += 1

    def append_commit(self, k: np.ndarray, v: np.ndarray) -> int:
        """Append one committed token `(k, v)` and graduate oldest FP16 tail token if `len > W`."""
        if self.logical_len != self.committed_len:
            raise RuntimeError(
                f"Cannot append_commit while {self.logical_len - self.committed_len} speculative tokens are uncommitted"
            )
        pos = self.logical_len
        if pos >= self.max_ctx_len:
            raise IndexError(f"KV cache overflow: pos {pos} >= max_ctx_len {self.max_ctx_len}")

        kf = np.asarray(k, dtype=np.float32).reshape(self.kv_dim)
        vf = np.asarray(v, dtype=np.float32).reshape(self.kv_dim)

        if self.tail_width == 0:
            self._store_k8v4_slot(pos, kf, vf)
            self.logical_len = pos + 1
            self.committed_len = pos + 1
            self.graduated_len = pos + 1
            return pos

        # Graduate oldest tail token BEFORE reusing its ring slot if full
        if (pos + 1) - self.graduated_len > self.tail_width:
            target_grad = (pos + 1) - self.tail_width
            while self.graduated_len < target_grad:
                self._graduate_one(self.graduated_len)

        slot = pos % self.ring_cap
        self.ring_k_f16[slot] = kf.astype(np.float16)
        self.ring_v_f16[slot] = vf.astype(np.float16)
        self.ring_pos[slot] = pos
        self.logical_len = pos + 1
        self.committed_len = pos + 1
        return pos

    def append_speculative(self, k_batch: np.ndarray, v_batch: np.ndarray) -> Tuple[int, int]:
        """
        Append `K` speculative tokens (`K <= max_spec_k`) into the FP16 runway WITHOUT
        prematurely graduating committed tail tokens `[committed_len - W .. committed_len)`.
        Returns `(pos_start, pos_end_exclusive)`.
        """
        kb = np.asarray(k_batch, dtype=np.float32).reshape(-1, self.kv_dim)
        vb = np.asarray(v_batch, dtype=np.float32).reshape(-1, self.kv_dim)
        if kb.shape != vb.shape:
            raise ValueError(f"K/V batch shape mismatch: {kb.shape} vs {vb.shape}")
        k_len = int(kb.shape[0])
        if k_len == 0:
            return self.logical_len, self.logical_len
        if self.logical_len + k_len > self.max_ctx_len:
            raise IndexError("Speculative append exceeds max_ctx_len")
        pending_after = (self.logical_len - self.committed_len) + k_len
        if self.tail_width > 0 and pending_after > self.max_spec_k:
            raise ValueError(
                f"Speculative runway exceeded: pending {pending_after} > max_spec_k={self.max_spec_k}"
            )

        pos0 = self.logical_len
        for j in range(k_len):
            pos = pos0 + j
            if self.tail_width == 0:
                self._store_k8v4_slot(pos, kb[j], vb[j])
                self.graduated_len = pos + 1
            else:
                slot = pos % self.ring_cap
                # Safety invariant: never overwrite an active committed tail token!
                live_floor = max(self.graduated_len, self.committed_len - self.tail_width)
                prev_p = int(self.ring_pos[slot])
                if prev_p >= live_floor and prev_p < self.logical_len:
                    raise RuntimeError(
                        f"Speculative write at pos={pos} collided with live tail pos={prev_p} in slot={slot}"
                    )
                self.ring_k_f16[slot] = kb[j].astype(np.float16)
                self.ring_v_f16[slot] = vb[j].astype(np.float16)
                self.ring_pos[slot] = pos
            self.logical_len = pos + 1
        return pos0, self.logical_len

    def rollback_and_commit(self, accepted_len: int) -> None:
        """
        Commit speculative prefix up to `accepted_len` (`committed_len <= accepted_len <= logical_len`),
        discard rejected speculative tokens `[accepted_len .. logical_len)`, and graduate strictly
        `[graduated_len .. max(graduated_len, accepted_len - W))`.
        Guarantees bit-exact equivalence to directly appending `0 .. accepted_len - 1`.
        """
        acc = int(accepted_len)
        if acc < self.committed_len or acc > self.logical_len:
            raise ValueError(
                f"accepted_len={acc} must lie in [committed_len={self.committed_len}, logical_len={self.logical_len}]"
            )
        if self.tail_width == 0:
            # Zero out rejected backing slots for clean state comparison
            if acc < self.logical_len:
                self.kd_i8[acc:self.logical_len] = 0
                self.vd_u8[acc:self.logical_len] = 0
                self.sk_f16[acc:self.logical_len] = 0
                self.sv_f16[acc:self.logical_len] = 0
                if self.zp_f16 is not None:
                    self.zp_f16[acc:self.logical_len] = 0
            self.logical_len = acc
            self.committed_len = acc
            self.graduated_len = acc
            return

        # Clear rejected speculative runway slots so ring state matches direct commit cleanly
        for p in range(acc, self.logical_len):
            slot = p % self.ring_cap
            if int(self.ring_pos[slot]) == p:
                self.ring_pos[slot] = -1
                self.ring_k_f16[slot] = 0
                self.ring_v_f16[slot] = 0

        self.logical_len = acc
        self.committed_len = acc
        target_grad = max(0, acc - self.tail_width)
        while self.graduated_len < target_grad:
            self._graduate_one(self.graduated_len)

    def read_kv(self, pos: int, *, query_pos: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Read `(k [H_kv, D], v [H_kv, D])` for key/value position `pos` as visible to a causal
        query at `query_pos` (default: `logical_len - 1`).
        Exact rolling-tail rule:
          - Positions `pos >= max(0, (query_pos + 1) - W)` read directly from FP16 tail ring.
          - Positions `pos < (query_pos + 1) - W` read `K8V4_G64 + kv_v_center` (from the
            graduated backing store if `pos < graduated_len`, or on-the-fly K8V4 quantization
            of the staged FP16 ring slot if inside an uncommitted speculative batch).
        """
        p = int(pos)
        if p < 0 or p >= self.logical_len:
            raise IndexError(f"pos={p} out of range [0, {self.logical_len})")
        qpos = (self.logical_len - 1) if query_pos is None else int(query_pos)
        if p > qpos or qpos >= self.logical_len:
            raise IndexError(f"Causal violation or OOB: pos={p}, query_pos={qpos}, len={self.logical_len}")

        tail_start = max(0, (qpos + 1) - self.tail_width) if self.tail_width > 0 else (qpos + 1)
        if self.tail_width > 0 and p >= tail_start:
            slot = p % self.ring_cap
            if int(self.ring_pos[slot]) != p:
                raise RuntimeError(f"Missing FP16 tail entry for pos={p} (slot={slot} holds {int(self.ring_pos[slot])})")
            k = self.ring_k_f16[slot].astype(np.float32)
            v = self.ring_v_f16[slot].astype(np.float32)
        elif p < self.graduated_len:
            k, v = self._load_k8v4_slot(p)
        else:
            # Staged speculative token that falls just outside qpos's recent-W window
            slot = p % self.ring_cap
            k_fp16 = self.ring_k_f16[slot].astype(np.float32)
            v_fp16 = self.ring_v_f16[slot].astype(np.float32)
            k, v = quant_dequant_k8v4_g64_np(k_fp16, v_fp16, self.v_center, v4_mode=self.v4_mode)

        return k.reshape(self.n_kv_heads, self.head_dim), v.reshape(self.n_kv_heads, self.head_dim)

    def materialize_window(self, query_pos: int) -> Tuple[np.ndarray, np.ndarray]:
        """Materialize causal `(K [qpos+1, H_kv, D], V [qpos+1, H_kv, D])` for `query_pos`."""
        n = int(query_pos) + 1
        ks = np.empty((n, self.n_kv_heads, self.head_dim), dtype=np.float32)
        vs = np.empty((n, self.n_kv_heads, self.head_dim), dtype=np.float32)
        for p in range(n):
            ks[p], vs[p] = self.read_kv(p, query_pos=query_pos)
        return ks, vs

    def active_tail_positions(self) -> List[int]:
        if self.tail_width == 0 or self.logical_len == 0:
            return []
        start = max(0, self.logical_len - self.tail_width)
        return list(range(start, self.logical_len))

    def committed_state_digest(self) -> Dict[str, Any]:
        """Deterministic byte-level state snapshot for bit-exact rollback invariance checks."""
        h = hashlib.sha256()
        h.update(self.kd_i8[:self.graduated_len].tobytes())
        h.update(self.vd_u8[:self.graduated_len].tobytes())
        h.update(self.sk_f16[:self.graduated_len].tobytes())
        h.update(self.sv_f16[:self.graduated_len].tobytes())
        if self.zp_f16 is not None:
            h.update(self.zp_f16[:self.graduated_len].tobytes())
        tail_pos = self.active_tail_positions()
        for p in tail_pos:
            slot = p % self.ring_cap
            assert int(self.ring_pos[slot]) == p
            h.update(np.int64(p).tobytes())
            h.update(self.ring_k_f16[slot].tobytes())
            h.update(self.ring_v_f16[slot].tobytes())
        return {
            "logical_len": self.logical_len,
            "committed_len": self.committed_len,
            "graduated_len": self.graduated_len,
            "active_tail_count": len(tail_pos),
            "state_sha256": h.hexdigest(),
        }


# =============================================================================
# 5. Exact Vectorized Multi-Regime QSA Attention & Metrics (Bit-Exact Parity!)
# =============================================================================

def qsa_causal_attention_regime_torch(
    q: torch.Tensor,  # [B, H_q, S, D]
    k_raw: torch.Tensor,  # [B, H_kv, S, D]
    v_raw: torch.Tensor,  # [B, H_kv, S, D]
    *,
    regime: str,
    v_center: Optional[torch.Tensor] = None,  # [H_kv, D] or [H_kv * D]
    tail_width: int = 0,
    v4_mode: str = "midriser_sym",
    attn_gate: Optional[torch.Tensor] = None,  # [B, H_q, S, D] pre-sigmoid QSA output gate
    scale: float = QSA_ATTN_SCALE,
    q_chunk: int = 128,
) -> torch.Tensor:
    """
    Exact QSA GQA causal attention under any EG-B9 KV regime:
      - `fp16_ref`        : exact FP16 K/V
      - `q8_k8v8_g64`     : G64 symmetric INT8 K & V
      - `k8v4_uncentered` : G64 K8 + uncentered V4 mid-riser
      - `k8v4_centered`   : G64 K8 + centered V4 (`kv_v_center`)
      - `k8v4_tail`       : G64 K8 + centered V4 for graduated prefix `[0 .. t - W]`
                            (quantized from FP16 ring values on graduation!) + exact FP16
                            for recent tail `[max(0, t + 1 - W) .. t]`.

    Mathematically & bit-verified against `RollingFP16TailKVCache` step-by-step!
    Returns `[B, S, H_q * D]` float32 (gated by `sigmoid(attn_gate)` if provided).
    """
    bsz, h_q, slen, hd = q.shape
    h_kv = k_raw.shape[1]
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} not divisible by H_kv={h_kv}")
    gqa = h_q // h_kv
    dev = q.device

    qf = q.float()
    kf = k_raw.float()
    vf = v_raw.float()
    vc = v_center.to(device=dev, dtype=torch.float32).reshape(1, h_kv, 1, hd) if v_center is not None else None

    k_fp16 = kf.to(torch.float16).float()
    v_fp16 = vf.to(torch.float16).float()

    if regime == "fp16_ref":
        k_main, v_main = k_fp16, v_fp16
        use_tail = False
    elif regime == "q8_k8v8_g64":
        k_main = quant_dequant_int8_g64_torch(kf)
        v_main = quant_dequant_int8_g64_torch(vf)
        use_tail = False
    elif regime == "k8v4_uncentered":
        k_main = quant_dequant_int8_g64_torch(kf)
        v_main = quant_dequant_v4_g64_torch(vf, None, v4_mode=v4_mode)
        use_tail = False
    elif regime == "k8v4_centered":
        k_main = quant_dequant_int8_g64_torch(kf)
        v_main = quant_dequant_v4_g64_torch(vf, vc, v4_mode=v4_mode)
        use_tail = False
    elif regime == "k8v4_tail":
        if tail_width <= 0:
            k_main = quant_dequant_int8_g64_torch(kf)
            v_main = quant_dequant_v4_g64_torch(vf, vc, v4_mode=v4_mode)
            use_tail = False
        else:
            # Graduated tokens quantize from their FP16 ring representation (matches RollingFP16TailKVCache 1:1!)
            k_main = quant_dequant_int8_g64_torch(k_fp16)
            v_main = quant_dequant_v4_g64_torch(v_fp16, vc, v4_mode=v4_mode)
            use_tail = True
    else:
        raise ValueError(f"Unknown KV regime: {regime!r}")

    # Expand GQA [B, H_kv, S, D] -> [B, H_q, S, D]
    k_main_e = k_main.repeat_interleave(gqa, dim=1)
    v_main_e = v_main.repeat_interleave(gqa, dim=1)
    if use_tail:
        k_tail_e = k_fp16.repeat_interleave(gqa, dim=1)
        v_tail_e = v_fp16.repeat_interleave(gqa, dim=1)
    else:
        k_tail_e = k_main_e
        v_tail_e = v_main_e

    out = torch.empty((bsz, h_q, slen, hd), dtype=torch.float32, device=dev)
    k_idx_all = torch.arange(slen, device=dev)

    for q0 in range(0, slen, max(1, int(q_chunk))):
        q1 = min(slen, q0 + max(1, int(q_chunk)))
        q_blk = qf[:, :, q0:q1, :]  # [B, H_q, C, D]
        q_pos = torch.arange(q0, q1, device=dev)[:, None]  # [C, 1]
        k_pos = k_idx_all[:q1][None, :]  # [1, q1]
        causal_mask = k_pos <= q_pos  # [C, q1]

        km_sl = k_main_e[:, :, :q1, :]
        vm_sl = v_main_e[:, :, :q1, :]
        scores_main = torch.matmul(q_blk, km_sl.transpose(-2, -1)) * float(scale)  # [B, H_q, C, q1]

        if use_tail:
            kt_sl = k_tail_e[:, :, :q1, :]
            vt_sl = v_tail_e[:, :, :q1, :]
            in_tail = causal_mask & (k_pos >= (q_pos + 1 - int(tail_width)))  # [C, q1]
            scores_tail = torch.matmul(q_blk, kt_sl.transpose(-2, -1)) * float(scale)
            scores = torch.where(in_tail[None, None, :, :], scores_tail, scores_main)
            scores = scores.masked_fill(~causal_mask[None, None, :, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            p_tail = probs * in_tail[None, None, :, :].float()
            p_main = probs - p_tail
            out_blk = torch.matmul(p_main, vm_sl) + torch.matmul(p_tail, vt_sl)
        else:
            scores = scores_main.masked_fill(~causal_mask[None, None, :, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out_blk = torch.matmul(probs, vm_sl)

        out[:, :, q0:q1, :] = out_blk

    if attn_gate is not None:
        out = out * torch.sigmoid(attn_gate.float())
    return out.transpose(1, 2).contiguous().reshape(bsz, slen, h_q * hd)


def compute_cosine_stats(ref: torch.Tensor, cand: torch.Tensor) -> Tuple[float, float]:
    """Return `(mean_cos, min_cos)` across all `[..., D]` vectors in float64."""
    r = ref.detach().float().reshape(-1, ref.shape[-1]).double()
    c = cand.detach().float().reshape(-1, cand.shape[-1]).double()
    dot = (r * c).sum(dim=-1)
    denom = (r.norm(dim=-1) * c.norm(dim=-1)).clamp(min=1e-30)
    cos = (dot / denom).clamp(-1.0, 1.0)
    return float(cos.mean().item()), float(cos.min().item())


def compute_logit_kld_and_top1(
    ref_logits: torch.Tensor,  # [..., V]
    cand_logits: torch.Tensor,  # [..., V]
) -> Dict[str, float]:
    """
    Exact float64 `KL(P_ref || P_cand)` (`mean`, `max`, `p95` in nats) and exact Top-1 match %.
    """
    rl = ref_logits.detach().reshape(-1, ref_logits.shape[-1]).double()
    cl = cand_logits.detach().reshape(-1, cand_logits.shape[-1]).double()
    log_p = F.log_softmax(rl, dim=-1)
    log_q = F.log_softmax(cl, dim=-1)
    p = log_p.exp()
    kld = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)
    top1_eq = (rl.argmax(dim=-1) == cl.argmax(dim=-1)).double()
    kld_np = kld.cpu().numpy()
    return {
        "n_eval_tokens": int(kld_np.size),
        "logit_kld_mean": float(np.mean(kld_np)) if kld_np.size else 0.0,
        "logit_kld_max": float(np.max(kld_np)) if kld_np.size else 0.0,
        "logit_kld_p95": float(np.percentile(kld_np, 95)) if kld_np.size else 0.0,
        "top1_match_pct": float(100.0 * top1_eq.mean().item()) if kld_np.size else 100.0,
    }


def evaluate_eg_b9_verdict(
    regime_metrics: Mapping[str, Mapping[str, Any]],
    tail_widths: Sequence[int] = DEFAULT_TAIL_WIDTHS,
    *,
    max_tail_w: int = GATE_B9_MAX_TAIL_W,
    min_kld_reduction_pct: float = GATE_B9_MIN_KLD_REDUCTION_PCT,
    min_top1_gain_pp: float = GATE_B9_MIN_TOP1_GAIN_PP,
) -> Dict[str, Any]:
    """
    Apply the exact EG-B9 hard Rule-1 verdict against Harmony's ALREADY-CENTERED
    `k8v4_centered` baseline:
      - `GO_FP16_TAIL` ONLY IF at least one `W <= max_tail_w` (`512`) achieves:
          `KLD_reduction_vs_centered >= 15.0%` OR `Top1_gain_vs_centered >= +0.30 pp`.
      - Otherwise `NO_GO_KEEP_CENTERED_K8V4`.
    """
    base = regime_metrics["k8v4_centered"]
    base_kld = float(base["logit_kld_mean"])
    base_top1 = float(base["top1_match_pct"])

    uncentered = regime_metrics.get("k8v4_uncentered")
    centering_kld_red_pct = 0.0
    if uncentered is not None and float(uncentered["logit_kld_mean"]) > 1e-12:
        unc_kld = float(uncentered["logit_kld_mean"])
        centering_kld_red_pct = 100.0 * (unc_kld - base_kld) / unc_kld

    tail_checks: List[Dict[str, Any]] = []
    passing_widths: List[int] = []

    for w in sorted(int(x) for x in tail_widths):
        key = f"k8v4_centered_tail_W{w}"
        if key not in regime_metrics:
            continue
        m = regime_metrics[key]
        kld_w = float(m["logit_kld_mean"])
        top1_w = float(m["top1_match_pct"])
        kld_red_pct = (100.0 * (base_kld - kld_w) / base_kld) if base_kld > 1e-12 else 0.0
        top1_gain_pp = top1_w - base_top1
        within_budget = (w <= int(max_tail_w))
        passes_kld = (kld_red_pct >= float(min_kld_reduction_pct))
        passes_top1 = (top1_gain_pp >= float(min_top1_gain_pp))
        passes = bool(within_budget and (passes_kld or passes_top1))
        if passes:
            passing_widths.append(w)
        tail_checks.append(
            {
                "regime": key,
                "tail_width": w,
                "within_w_budget": within_budget,
                "tail_ring_ram_mib": float(m["ram_accounting"]["tail_ring_ram_mib"]),
                "kld_mean": round(kld_w, 8),
                "kld_reduction_vs_centered_pct": round(kld_red_pct, 4),
                "top1_match_pct": round(top1_w, 4),
                "top1_gain_vs_centered_pp": round(top1_gain_pp, 4),
                "passes_kld_gate": passes_kld,
                "passes_top1_gate": passes_top1,
                "passes_rule1_gate": passes,
            }
        )

    if passing_widths:
        rec_w = min(passing_widths)
        best_row = next(r for r in tail_checks if r["tail_width"] == rec_w)
        verdict = "GO_FP16_TAIL"
        reason = (
            f"Rule-1 GO PASSED at W={rec_w} ({best_row['tail_ring_ram_mib']:.2f} MiB ring): "
            f"KLD reduction={best_row['kld_reduction_vs_centered_pct']:+.2f}% (gate >= {min_kld_reduction_pct:.1f}%), "
            f"Top-1 gain={best_row['top1_gain_vs_centered_pp']:+.3f} pp (gate >= +{min_top1_gain_pp:.2f} pp) "
            f"over already-centered K8V4_G64 + kv_v_center."
        )
    else:
        rec_w = 0
        verdict = "NO_GO_KEEP_CENTERED_K8V4"
        best_kld_red = max((r["kld_reduction_vs_centered_pct"] for r in tail_checks if r["within_w_budget"]), default=0.0)
        best_top1_gain = max((r["top1_gain_vs_centered_pp"] for r in tail_checks if r["within_w_budget"]), default=0.0)
        reason = (
            f"Rule-1 NO-GO: best W <= {max_tail_w} achieved KLD reduction={best_kld_red:+.2f}% "
            f"(< {min_kld_reduction_pct:.1f}%) and Top-1 gain={best_top1_gain:+.3f} pp (< +{min_top1_gain_pp:.2f} pp) "
            f"over Harmony's already-centered K8V4_G64 + kv_v_center. Keep zero-overhead centered K8V4."
        )

    return {
        "hard_gate_max_tail_w": int(max_tail_w),
        "hard_gate_min_kld_reduction_pct": float(min_kld_reduction_pct),
        "hard_gate_min_top1_gain_pp": float(min_top1_gain_pp),
        "centered_baseline_kld_mean": round(base_kld, 8),
        "centered_baseline_top1_pct": round(base_top1, 4),
        "harmony_centering_kld_reduction_vs_uncentered_pct": round(centering_kld_red_pct, 4),
        "tail_evaluations": tail_checks,
        "recommended_tail_w": rec_w,
        "verdict": verdict,
        "recommended_action": reason,
    }


def finalize_receipt(payload: Dict[str, Any], *, elapsed_sec: Optional[float] = None) -> Dict[str, Any]:
    """Attach deterministic `receipt_sha256` over all non-timing fields, then append `elapsed_sec`."""
    out = dict(payload)
    out.pop("receipt_sha256", None)
    ev = out.pop("elapsed_sec", None)
    canonical = json.dumps(out, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    if elapsed_sec is not None:
        out["elapsed_sec"] = round(float(elapsed_sec), 3)
    elif ev is not None:
        out["elapsed_sec"] = ev
    return out


# =============================================================================
# 6. Synthetic Unit-Test Harness (`--mode synthetic_unit`)
# =============================================================================

@dataclass
class SyntheticQSAConfig:
    n_qsa_layers: int = 4
    n_rows_calib: int = 2
    n_rows_eval: int = 2
    seq_len: int = 768
    eval_start: int = 512
    n_q_heads: int = QSA_N_Q_HEADS
    n_kv_heads: int = QSA_N_KV_HEADS
    head_dim: int = QSA_HEAD_DIM
    vocab_size: int = 1024
    v_channel_dc_std: float = 1.8
    v_token_std: float = 0.65
    recent_attn_boost: float = 2.0
    seed: int = 20261221


def run_synthetic_unit_mode(
    cfg: SyntheticQSAConfig,
    *,
    tail_widths: Sequence[int] = DEFAULT_TAIL_WIDTHS,
    v4_mode: str = "midriser_sym",
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Deterministic multi-layer synthetic QSA + LM-head evaluation covering all regimes:
      (a) fp16_ref, (b) q8_k8v8_g64, (c) k8v4_uncentered, (d) k8v4_centered,
      (e) k8v4_centered_tail_W{128,256,512}.
    Strictly for unit tests & pipeline verification (explicitly tagged synthetic_unit_test_only).
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)

    h_q = cfg.n_q_heads
    h_kv = cfg.n_kv_heads
    hd = cfg.head_dim
    d_model = h_q * hd
    kv_dim = h_kv * hd
    layer_ids = list(QSA_LAYER_IDS[: cfg.n_qsa_layers])

    # Build deterministic layer projections & per-channel V DC offsets (simulating real Qwen4 V bias)
    wo_list: List[torch.Tensor] = []
    v_dc_list: List[torch.Tensor] = []
    for _ in range(cfg.n_qsa_layers):
        wo = (torch.randn((d_model, d_model), generator=gen) / math.sqrt(d_model)).to(dev) * 0.25
        v_dc = (torch.randn((1, h_kv, 1, hd), generator=gen) * cfg.v_channel_dc_std).to(dev)
        wo_list.append(wo)
        v_dc_list.append(v_dc)
    lm_head = (torch.randn((cfg.vocab_size, d_model), generator=gen) / math.sqrt(d_model)).to(dev) * 2.5

    # Generate disjoint calibration & eval Q/K/V/gate streams with local-recency key alignment
    def _gen_qkv_streams(n_rows: int) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        qs, ks, vs, gs = [], [], [], []
        for li in range(cfg.n_qsa_layers):
            # Slow-drifting latent direction creates realistic recency-weighted attention patterns
            base = torch.randn((n_rows, h_kv, cfg.seq_len, hd), generator=gen)
            drift = torch.cumsum(torch.randn((n_rows, h_kv, cfg.seq_len, hd), generator=gen) * 0.12, dim=2)
            k = (base * 0.7 + drift * 0.4).to(dev)
            q_base = k.repeat_interleave(h_q // h_kv, dim=1) * cfg.recent_attn_boost
            q = q_base + torch.randn((n_rows, h_q, cfg.seq_len, hd), generator=gen).to(dev) * 0.8
            v = (torch.randn((n_rows, h_kv, cfg.seq_len, hd), generator=gen) * cfg.v_token_std).to(dev) + v_dc_list[li]
            gate = (torch.randn((n_rows, h_q, cfg.seq_len, hd), generator=gen) * 0.5 + 0.5).to(dev)
            qs.append(q)
            ks.append(k)
            vs.append(v)
            gs.append(gate)
        return qs, ks, vs, gs

    # Step 1: Calibrate kv_v_center strictly on disjoint calibration rows via WelfordChannelMean
    _, _, cal_vs, _ = _gen_qkv_streams(cfg.n_rows_calib)
    v_centers: List[torch.Tensor] = []
    for li in range(cfg.n_qsa_layers):
        wm = WelfordChannelMean(dim=kv_dim)
        # Flatten [B, H_kv, S, D] -> [B*S, H_kv*D] matching dsp/qsa_attn.c layout [kh*256 + d]
        v_np = cal_vs[li].permute(0, 2, 1, 3).reshape(-1, kv_dim).cpu().numpy()
        wm.update_batch(v_np)
        v_centers.append(torch.from_numpy(wm.mean_f32()).to(dev).reshape(h_kv, hd))

    # Step 2: Evaluate all regimes on disjoint eval rows
    eval_qs, eval_ks, eval_vs, eval_gs = _gen_qkv_streams(cfg.n_rows_eval)
    regimes: List[Tuple[str, str, int]] = [
        ("fp16_ref", "fp16_ref", 0),
        ("q8_k8v8_g64", "q8_k8v8_g64", 0),
        ("k8v4_uncentered", "k8v4_uncentered", 0),
        ("k8v4_centered", "k8v4_centered", 0),
    ]
    for w in sorted(int(x) for x in tail_widths):
        regimes.append((f"k8v4_centered_tail_W{w}", "k8v4_tail", w))

    eval_s = max(0, min(cfg.seq_len - 1, int(cfg.eval_start)))
    h_init = torch.randn((cfg.n_rows_eval, cfg.seq_len, d_model), generator=gen).to(dev) * 0.3

    ref_layer_outs: List[torch.Tensor] = []
    ref_logits_eval: Optional[torch.Tensor] = None
    regime_metrics: Dict[str, Dict[str, Any]] = {}

    with torch.no_grad():
        for rname, rkind, tw in regimes:
            h_cur = h_init.clone()
            layer_cos_map: Dict[str, float] = {}
            layer_cos_vals: List[float] = []
            layer_cos_mins: List[float] = []

            for li in range(cfg.n_qsa_layers):
                # Mild residual coupling so multi-layer error propagates into downstream layers
                q_in = eval_qs[li] + (h_cur.reshape(cfg.n_rows_eval, cfg.seq_len, h_q, hd).transpose(1, 2) * 0.05)
                attn_out = qsa_causal_attention_regime_torch(
                    q_in,
                    eval_ks[li],
                    eval_vs[li],
                    regime=rkind,
                    v_center=v_centers[li] if rkind in ("k8v4_centered", "k8v4_tail") else None,
                    tail_width=tw,
                    v4_mode=v4_mode,
                    attn_gate=eval_gs[li],
                )
                attn_slice = attn_out[:, eval_s:, :]
                if rname == "fp16_ref":
                    ref_layer_outs.append(attn_slice.clone())
                    l_mean, l_min = 1.0, 1.0
                else:
                    l_mean, l_min = compute_cosine_stats(ref_layer_outs[li], attn_slice)
                layer_cos_map[f"L{layer_ids[li]}"] = round(l_mean, 7)
                layer_cos_vals.append(l_mean)
                layer_cos_mins.append(l_min)
                h_cur = h_cur + F.linear(attn_out, wo_list[li])

            logits_eval = F.linear(h_cur[:, eval_s:, :], lm_head)
            if rname == "fp16_ref":
                ref_logits_eval = logits_eval.clone()
                kld_stats = {
                    "n_eval_tokens": int(logits_eval.shape[0] * logits_eval.shape[1]),
                    "logit_kld_mean": 0.0,
                    "logit_kld_max": 0.0,
                    "logit_kld_p95": 0.0,
                    "top1_match_pct": 100.0,
                }
            else:
                assert ref_logits_eval is not None
                kld_stats = compute_logit_kld_and_top1(ref_logits_eval, logits_eval)

            # Report RAM accounting normalized to Qwen4's full 10 QSA layers (20 KiB/tok)
            ram_acc = tail_ram_accounting(tw)
            regime_metrics[rname] = {
                "regime_kind": rkind,
                "tail_width": tw,
                "v4_mode": v4_mode if "k8v4" in rkind else "n/a",
                "uses_kv_v_center": rkind in ("k8v4_centered", "k8v4_tail"),
                "attn_out_cos_mean": round(float(np.mean(layer_cos_vals)), 7),
                "attn_out_cos_min": round(float(np.min(layer_cos_mins)), 7),
                "per_layer_attn_cos": layer_cos_map,
                **{k: (round(v, 8) if isinstance(v, float) else v) for k, v in kld_stats.items()},
                "ram_accounting": ram_acc,
            }

    gate_summary = evaluate_eg_b9_verdict(regime_metrics, tail_widths=tail_widths)
    receipt = finalize_receipt(
        {
            "schema_version": "harmony.eg_b9.kv_tail_ceiling_receipt.v1",
            "mode": "synthetic_unit",
            "data_source": "synthetic_unit_test_only",
            "v4_mode": v4_mode,
            "qsa_layers_evaluated": layer_ids,
            "full_model_qsa_layers": N_QSA_LAYERS,
            "seq_len": cfg.seq_len,
            "eval_start_pos": eval_s,
            "n_rows_calib": cfg.n_rows_calib,
            "n_rows_eval": cfg.n_rows_eval,
            "tail_widths": [int(w) for w in sorted(tail_widths)],
            "regimes": regime_metrics,
            "gate_summary": gate_summary,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
    )
    return receipt


# =============================================================================
# 7. Blackwell G4 Real-Model Streaming Mode (`--mode fitq_v6b`, O(1) GPU VRAM)
# =============================================================================

def _open_hx_file(fitq_model_dir: Path, device: torch.device):
    dev_str = str(device)
    try:
        from fitq.format.reader import HxFile  # type: ignore[import-not-found]
        return HxFile(str(fitq_model_dir), device=dev_str)
    except ImportError:
        from fitq.format.container import HxFile, resolve_weights_path  # type: ignore[import-not-found]
        return HxFile(str(resolve_weights_path(str(fitq_model_dir))), device=dev_str)


def _apply_neox_partial_rope(
    x: torch.Tensor,  # [B, H, S, D]
    cos: torch.Tensor,  # [1, 1, S, R] or [B, 1, S, R]
    sin: torch.Tensor,
    rotary_dim: int = QSA_ROTARY_DIM,
) -> torch.Tensor:
    """Exact partial NeoX RoPE on channels `[0 .. rotary_dim)` leaving `[rotary_dim .. D)` untouched."""
    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    half = rotary_dim // 2
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    y_rot = x_rot * cos + rot * sin
    return torch.cat((y_rot, x_pass), dim=-1)


def _rms_norm_gemma_or_direct(
    x: torch.Tensor,
    norm_mod: nn.Module,
) -> torch.Tensor:
    try:
        return norm_mod(x)
    except Exception:
        w = norm_mod.weight.float()
        eps = float(getattr(norm_mod, "eps", 1e-6))
        plus_one = not bool(getattr(norm_mod, "is_prefolded", False))
        scale = (1.0 + w) if plus_one else w
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * inv * scale).to(x.dtype)


def _extract_qsa_qkv_gate_from_layer(
    attn_mod: nn.Module,
    x_in: torch.Tensor,  # [B, S, 2048]
    *,
    rope_theta: float = 1e7,
    rotary_dim: int = QSA_ROTARY_DIM,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Compute exact post-norm, post-partial-RoPE `(Q [B, 16, S, 256], K [B, 2, S, 256],
    V [B, 2, S, 256], gate [B, 16, S, 256] or None)` using the live Qwen4 QSA module's weights.
    """
    bsz, slen, _ = x_in.shape
    dev = x_in.device
    q_proj_out = attn_mod.q_proj(x_in)  # [B, S, 8192] (interleaved Q|gate) or [B, S, 4096]
    k_raw = attn_mod.k_proj(x_in).reshape(bsz, slen, QSA_N_KV_HEADS, QSA_HEAD_DIM)
    v_raw = attn_mod.v_proj(x_in).reshape(bsz, slen, QSA_N_KV_HEADS, QSA_HEAD_DIM)

    if q_proj_out.shape[-1] == QSA_N_Q_HEADS * 2 * QSA_HEAD_DIM:
        qg = q_proj_out.reshape(bsz, slen, QSA_N_Q_HEADS, 2, QSA_HEAD_DIM)
        q_raw = qg[:, :, :, 0, :]
        gate = qg[:, :, :, 1, :].transpose(1, 2).contiguous()  # [B, 16, S, 256]
    else:
        q_raw = q_proj_out.reshape(bsz, slen, QSA_N_Q_HEADS, QSA_HEAD_DIM)
        gate = None

    if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
        q_raw = _rms_norm_gemma_or_direct(q_raw, attn_mod.q_norm)
    if hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None:
        k_raw = _rms_norm_gemma_or_direct(k_raw, attn_mod.k_norm)

    q = q_raw.transpose(1, 2).contiguous()  # [B, 16, S, 256]
    k = k_raw.transpose(1, 2).contiguous()  # [B, 2, S, 256]
    v = v_raw.transpose(1, 2).contiguous()  # [B, 2, S, 256]

    # Exact float64 partial NeoX RoPE (rotary_dim=64, theta=1e7)
    half = rotary_dim // 2
    inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, half, dtype=torch.float64, device=dev) * 2.0 / float(rotary_dim)))
    pos = torch.arange(slen, dtype=torch.float64, device=dev)
    freqs = torch.outer(pos, inv_freq)  # [S, half]
    emb = torch.cat((freqs, freqs), dim=-1)  # [S, rotary_dim]
    cos = emb.cos().to(dtype=torch.float32)[None, None, :, :]
    sin = emb.sin().to(dtype=torch.float32)[None, None, :, :]

    q = _apply_neox_partial_rope(q.float(), cos, sin, rotary_dim=rotary_dim)
    k = _apply_neox_partial_rope(k.float(), cos, sin, rotary_dim=rotary_dim)
    return q, k, v.float(), (gate.float() if gate is not None else None)


def load_kv_v_center_file(path: Path, n_qsa_layers: int = N_QSA_LAYERS) -> Dict[int, np.ndarray]:
    """Load Harmony's `kv_v_center.f32` (`[10, 512]` = `20,480 B`) into `{layer_id: float32[2, 256]}`."""
    raw = np.fromfile(str(path), dtype=np.float32)
    expected = n_qsa_layers * QSA_KV_DIM
    if raw.size != expected:
        raise ValueError(f"kv_v_center file {path} has {raw.size} floats, expected {expected} ({expected * 4} B)")
    arr = raw.reshape(n_qsa_layers, QSA_N_KV_HEADS, QSA_HEAD_DIM)
    return {QSA_LAYER_IDS[i]: arr[i].copy() for i in range(n_qsa_layers)}


_TOKEN_DICT_KEYS: Tuple[str, ...] = ("ids", "input_ids", "token_ids")
_LM_HEAD_KEY_PRIORITY: Tuple[str, ...] = (
    "lm_head.weight",
    "model.language_model.lm_head.weight",
    "model.language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
    "embed_tokens.weight",
)


def _tokenize_texts_fallback(texts: Sequence[str], tokenizer_path: Path) -> List[List[int]]:
    """Tokenize raw texts using `tokenizer.json` (`tokenizers`) or HF `AutoTokenizer`."""
    tok_json = tokenizer_path if (tokenizer_path.is_file() and tokenizer_path.suffix == ".json") else (tokenizer_path / "tokenizer.json")
    if tok_json.is_file():
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]
            tok = Tokenizer.from_file(str(tok_json))
            return [list(tok.encode(t).ids) for t in texts]
        except Exception:
            pass
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
        tok_hf = AutoTokenizer.from_pretrained(str(tokenizer_path), trust_remote_code=True)
        return [list(tok_hf.encode(t, add_special_tokens=False)) for t in texts]
    except Exception as exc:
        raise RuntimeError(
            f"Unable to tokenize .jsonl/.jsonl.gz using tokenizer_path={tokenizer_path}: {exc}"
        ) from exc


def load_token_ids_from_path(
    tokens_path: Path,
    *,
    max_rows: int,
    seq_len: int,
    tokenizer_path: Optional[Path] = None,
) -> torch.Tensor:
    """
    Load `[<= max_rows, seq_len]` int64 token IDs from:
      - `.pt` / `.pth`: raw `Tensor`, or dict containing `"ids"`, `"input_ids"`, or `"token_ids"`
      - `.jsonl` / `.jsonl.gz`: tokenizes `"text"` / `"prompt"` / `"content"` / `"messages"`
        via `tokenizer_path` (fails clearly if tokenizer_path is absent or invalid).
    """
    p = Path(tokens_path)
    if not p.is_file():
        raise FileNotFoundError(f"Token source file not found: {p}")
    name_low = p.name.lower()

    if name_low.endswith(".jsonl") or name_low.endswith(".jsonl.gz"):
        if tokenizer_path is None:
            raise ValueError(f"Loading {p.name} requires a tokenizer path (--tokenizer-dir or --model-dir)")
        texts: List[str] = []
        opener = gzip.open if name_low.endswith(".gz") else open
        with opener(str(p), "rt", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if isinstance(rec, Mapping):
                    txt = rec.get("text") or rec.get("prompt") or rec.get("content")
                    if not txt and isinstance(rec.get("messages"), Sequence):
                        txt = "\n".join(str(m.get("content", "")) for m in rec["messages"] if isinstance(m, Mapping))
                    if txt:
                        texts.append(str(txt))
                elif isinstance(rec, str) and rec:
                    texts.append(rec)
                if len(texts) >= max(int(max_rows) * 4, 32):
                    break
        if not texts:
            raise ValueError(f"No non-empty text records found in {p}")
        encoded = _tokenize_texts_fallback(texts, Path(tokenizer_path))
        buf: List[int] = []
        rows: List[List[int]] = []
        for seq in encoded:
            buf.extend(int(x) for x in seq)
            while len(buf) >= int(seq_len) and len(rows) < int(max_rows):
                rows.append(buf[: int(seq_len)])
                buf = buf[int(seq_len) :]
            if len(rows) >= int(max_rows):
                break
        if not rows:
            raise ValueError(
                f"Tokenized {len(texts)} records from {p} yielded {len(buf)} tokens < seq_len={seq_len}"
            )
        return torch.tensor(rows, dtype=torch.long).contiguous()

    obj = torch.load(str(p), map_location="cpu", weights_only=False)
    raw_t: Any = None
    if isinstance(obj, torch.Tensor):
        raw_t = obj
    elif isinstance(obj, Mapping):
        for k in _TOKEN_DICT_KEYS:
            if k in obj and obj[k] is not None:
                raw_t = obj[k]
                break
        if raw_t is None:
            raise KeyError(
                f"Token dict in {p.name} missing expected keys {_TOKEN_DICT_KEYS}; "
                f"found keys={sorted(str(k) for k in obj.keys())}"
            )
    else:
        raise TypeError(
            f"Unsupported token checkpoint type {type(obj).__name__} in {p.name}; "
            f"expected Tensor or dict with one of {_TOKEN_DICT_KEYS}"
        )

    t = raw_t if isinstance(raw_t, torch.Tensor) else torch.as_tensor(raw_t)
    if t.ndim == 1:
        n_full = int(t.numel()) // int(seq_len)
        if n_full <= 0:
            raise ValueError(f"1D token tensor length {t.numel()} < seq_len={seq_len} in {p.name}")
        t = t[: n_full * int(seq_len)].reshape(n_full, int(seq_len))
    elif t.ndim != 2:
        raise ValueError(f"Expected 1D or 2D token tensor in {p.name}, got shape {tuple(t.shape)}")
    if t.shape[0] == 0 or t.shape[1] == 0:
        raise ValueError(f"Empty token tensor in {p.name}: shape={tuple(t.shape)}")
    return t[: int(max_rows), : int(seq_len)].long().contiguous()


def load_hf_lm_head_weight(
    model_dir: Path,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    hx: Any = None,
    lin_names: Any = None,
) -> Tuple[torch.Tensor, str]:
    """
    Load `lm_head.weight` (falling back through `model.language_model.lm_head.weight`
    and tied `embed_tokens.weight`) from an HF safetensors index, single `model.safetensors`,
    or `HxFile` (`(-1, "lm_head")`). Returns `(weight [V, D] on device, source_key)`.
    """
    if hx is not None and lin_names is not None and (-1, "lm_head") in lin_names:
        w = hx.weight(lin_names[(-1, "lm_head")]).to(device=device, dtype=dtype).contiguous()
        return w, "hx:(-1,lm_head)"

    from safetensors import safe_open  # type: ignore[import-not-found]

    mdir = Path(model_dir)
    idx_p = mdir / "model.safetensors.index.json"
    if idx_p.is_file():
        wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        for key in _LM_HEAD_KEY_PRIORITY:
            if key in wmap:
                shard_p = mdir / wmap[key]
                with safe_open(str(shard_p), framework="pt", device="cpu") as sf:
                    w = sf.get_tensor(key).to(device=device, dtype=dtype).contiguous()
                return w, key
        raise KeyError(
            f"None of {_LM_HEAD_KEY_PRIORITY} found in {idx_p.name} (entries={len(wmap)})"
        )

    single_st = mdir / "model.safetensors"
    if single_st.is_file():
        with safe_open(str(single_st), framework="pt", device="cpu") as sf:
            avail = set(sf.keys())
            for key in _LM_HEAD_KEY_PRIORITY:
                if key in avail:
                    w = sf.get_tensor(key).to(device=device, dtype=dtype).contiguous()
                    return w, key
            raise KeyError(f"None of {_LM_HEAD_KEY_PRIORITY} found in {single_st.name}")

    raise FileNotFoundError(
        f"Cannot resolve lm_head.weight: neither model.safetensors.index.json nor model.safetensors found in {mdir}"
    )


def make_arch_logits_fn(
    arch: Any,
    model_dir: Path,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    hx: Any = None,
    lin_names: Any = None,
) -> Tuple[Callable[[torch.Tensor], torch.Tensor], str]:
    """
    Build a unified `[B, S, W] -> [B, S, V]` float32 logits callable supporting:
      1. `arch.lm_head(h)` directly when exposed by the `fitq` architecture wrapper,
      2. `Qwen4ExpArch` (which exposes `arch.final(h)` instead of `arch.lm_head`):
         applies `arch.final(h)` if present, then `F.linear(..., lm_head_w)` loaded
         from `HxFile` or HF safetensors (`lm_head.weight` / tied `embed_tokens.weight`).
    """
    if callable(getattr(arch, "lm_head", None)):
        def _direct_fn(h_slice: torch.Tensor) -> torch.Tensor:
            return arch.lm_head(h_slice.to(device)).float()
        return _direct_fn, "arch.lm_head"

    final_fn = getattr(arch, "final", None) if callable(getattr(arch, "final", None)) else None
    lm_w, lm_src = load_hf_lm_head_weight(model_dir, device=device, dtype=dtype, hx=hx, lin_names=lin_names)
    src_desc = f"arch.final+{lm_src}" if final_fn is not None else lm_src

    def _fallback_fn(h_slice: torch.Tensor) -> torch.Tensor:
        x = h_slice.to(device=device, dtype=dtype)
        if final_fn is not None:
            out_f = final_fn(x)
            x = out_f[0] if isinstance(out_f, tuple) else out_f
        return F.linear(x.to(lm_w.dtype), lm_w).float()

    return _fallback_fn, src_desc


def run_fitq_v6b_mode(
    *,
    fitq_repo_dir: Path,
    model_dir: Path,
    fitq_model_dir: Path,
    n_rows: int = 8,
    calib_rows: int = 4,
    seq_len: int = 2048,
    eval_start: int = 1024,
    batch_size: int = 1,
    activation: str = "a8",
    tail_widths: Sequence[int] = DEFAULT_TAIL_WIDTHS,
    v4_mode: str = "midriser_sym",
    kv_v_center_path: Optional[Path] = None,
    tokens_pt: Optional[Path] = None,
    tokenizer_dir: Optional[Path] = None,
    device: str = "cuda:0",
) -> Dict[str, Any]:
    """
    Real-data Blackwell G4 streaming evaluator (`--mode fitq_v6b`):
      - Streams a real `Harmony V6-B AC` (`fitq` `HxFile`) checkpoint 1 layer at a time.
      - Propagates all 7 KV regimes in parallel branches (`h_branches[regime]` in host RAM):
          * At GDN layers (`L % 4 != 3`), runs the exact layer forward on each branch.
          * At the 10 QSA layers (`L % 4 == 3`), swaps ONLY the KV attention inside `self_attn`
            for each regime's exact KV quantizer (`fp16_ref`, `q8_k8v8_g64`, `k8v4_uncentered`,
            `k8v4_centered`, `k8v4_centered_tail_W{128,256,512}`), records per-layer attention
            output cosine vs `fp16_ref`, and continues through real `o_proj` + `hc_write` + MoE!
      - Applies real final `output_hc` + `lm_head` to compute true end-to-end logit KLD (`mean/max/p95`)
        and Top-1 match % across all evaluated tokens (`pos >= eval_start`).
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

    preloaded_centers = load_kv_v_center_file(kv_v_center_path) if kv_v_center_path is not None else None
    need_cal = 0 if preloaded_centers is not None else max(1, int(calib_rows))
    tot_rows = int(n_rows) + need_cal

    if tokens_pt is not None and tokens_pt.is_file():
        ids_all = load_token_ids_from_path(
            tokens_pt,
            max_rows=tot_rows,
            seq_len=int(seq_len),
            tokenizer_path=tokenizer_dir if tokenizer_dir is not None else model_dir,
        )
    else:
        default_eval_gz = fitq_repo_dir / "fitq" / "text" / "default_eval.jsonl.gz"
        eval_src = [str(default_eval_gz)] if default_eval_gz.is_file() else ["default"]
        eval_sig = inspect.signature(_load_eval_tokens).parameters
        eval_kw: Dict[str, Any] = {"max_rows": tot_rows, "seq_len": int(seq_len)}
        for opt_k, opt_v in (("score_tokens", "auto"), ("kl_mask", "auto"), ("trust_remote_code", True)):
            if opt_k in eval_sig:
                eval_kw[opt_k] = opt_v
        ids_all, _vm, _sm, _info = _load_eval_tokens(eval_src, str(model_dir), **eval_kw)
        ids_all = ids_all[:tot_rows, :seq_len].long().contiguous()

    cal_ids = ids_all[:need_cal] if need_cal > 0 else None
    eval_ids = ids_all[need_cal:]
    bsz_eval, slen = int(eval_ids.shape[0]), int(eval_ids.shape[1])
    eval_s = max(0, min(slen - 1, int(eval_start)))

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

    regimes: List[Tuple[str, str, int]] = [
        ("fp16_ref", "fp16_ref", 0),
        ("q8_k8v8_g64", "q8_k8v8_g64", 0),
        ("k8v4_uncentered", "k8v4_uncentered", 0),
        ("k8v4_centered", "k8v4_centered", 0),
    ]
    for w in sorted(int(x) for x in tail_widths):
        regimes.append((f"k8v4_centered_tail_W{w}", "k8v4_tail", w))

    # Track per-layer attention output cosines for each non-reference regime
    per_layer_cos: Dict[str, Dict[str, float]] = {r[0]: {} for r in regimes}
    per_layer_cos_min: Dict[str, List[float]] = {r[0]: [] for r in regimes}

    try:
        with torch.no_grad():
            h_cal_cpu: Optional[torch.Tensor] = None
            if cal_ids is not None and cal_ids.shape[0] > 0:
                h_cal_cpu = torch.empty((int(cal_ids.shape[0]), slen, arch.W), dtype=dt, device="cpu")
                for i0 in range(0, int(cal_ids.shape[0]), batch_size):
                    i1 = min(int(cal_ids.shape[0]), i0 + batch_size)
                    h_cal_cpu[i0:i1] = arch.embed(cal_ids[i0:i1]).to("cpu")

            h_eval_base = torch.empty((bsz_eval, slen, arch.W), dtype=dt, device="cpu")
            for i0 in range(0, bsz_eval, batch_size):
                i1 = min(bsz_eval, i0 + batch_size)
                h_eval_base[i0:i1] = arch.embed(eval_ids[i0:i1]).to("cpu")

            # Branch states remain shared until first QSA layer (L3) to save work on L0..L2!
            h_branches: Dict[str, torch.Tensor] = {}
            branched = False

            for l_idx in range(arch.n_layers):
                layer = arch.build_layer(l_idx)
                _apply_hx_layer(arch, layer, l_idx, hx, lin_names, activation=activation)
                is_qsa = (l_idx in QSA_LAYER_IDS)

                # Advance disjoint calibration branch & collect exact kv_v_center on QSA layers
                v_center_l: Optional[torch.Tensor] = None
                if is_qsa and preloaded_centers is not None:
                    v_center_l = torch.from_numpy(preloaded_centers[l_idx]).to(dev, dtype=torch.float32)

                if h_cal_cpu is not None and cal_ids is not None:
                    wm = WelfordChannelMean(dim=QSA_KV_DIM) if (is_qsa and v_center_l is None) else None
                    hook_h = None
                    if wm is not None and hasattr(layer, "self_attn"):
                        def _cal_v_hook(_mod: nn.Module, _args: Tuple[Any, ...], output: torch.Tensor) -> None:
                            wm.update_batch(output.detach().float().reshape(-1, QSA_KV_DIM).cpu().numpy())
                        hook_h = layer.self_attn.v_proj.register_forward_hook(_cal_v_hook)
                    try:
                        for i0 in range(0, int(cal_ids.shape[0]), batch_size):
                            i1 = min(int(cal_ids.shape[0]), i0 + batch_size)
                            x_c = h_cal_cpu[i0:i1].to(dev)
                            y_c = (
                                arch.run_layer(layer, l_idx, x_c, cal_ids[i0:i1], app=0)
                                if takes_app
                                else arch.run_layer(layer, l_idx, x_c, cal_ids[i0:i1])
                            )
                            h_cal_cpu[i0:i1] = y_c.to("cpu")
                    finally:
                        if hook_h is not None:
                            hook_h.remove()
                    if wm is not None:
                        v_center_l = torch.from_numpy(wm.mean_f32()).to(dev).reshape(QSA_N_KV_HEADS, QSA_HEAD_DIM)

                if not is_qsa:
                    if not branched:
                        for i0 in range(0, bsz_eval, batch_size):
                            i1 = min(bsz_eval, i0 + batch_size)
                            x_in = h_eval_base[i0:i1].to(dev)
                            y_out = (
                                arch.run_layer(layer, l_idx, x_in, eval_ids[i0:i1], app=0)
                                if takes_app
                                else arch.run_layer(layer, l_idx, x_in, eval_ids[i0:i1])
                            )
                            h_eval_base[i0:i1] = y_out.to("cpu")
                    else:
                        for rname, _, _ in regimes:
                            hb = h_branches[rname]
                            for i0 in range(0, bsz_eval, batch_size):
                                i1 = min(bsz_eval, i0 + batch_size)
                                x_in = hb[i0:i1].to(dev)
                                y_out = (
                                    arch.run_layer(layer, l_idx, x_in, eval_ids[i0:i1], app=0)
                                    if takes_app
                                    else arch.run_layer(layer, l_idx, x_in, eval_ids[i0:i1])
                                )
                                hb[i0:i1] = y_out.to("cpu")
                else:
                    if not branched:
                        for rname, _, _ in regimes:
                            h_branches[rname] = h_eval_base.clone()
                        del h_eval_base
                        branched = True

                    # Intercept self_attn forward cleanly per regime while running exact o_proj + HC + MoE!
                    attn_mod = layer.self_attn
                    orig_attn_fwd = attn_mod.forward
                    ref_attn_chunks: List[torch.Tensor] = []

                    for rname, rkind, tw in regimes:
                        hb = h_branches[rname]
                        cur_chunks: List[torch.Tensor] = []
                        vc_use = v_center_l if rkind in ("k8v4_centered", "k8v4_tail") else None

                        def _regime_attn_fwd(*args: Any, **kwargs: Any) -> Any:
                            x_a = args[0] if len(args) > 0 else kwargs["hidden_states"]
                            q, k, v, gate = _extract_qsa_qkv_gate_from_layer(attn_mod, x_a)
                            ao = qsa_causal_attention_regime_torch(
                                q, k, v,
                                regime=rkind,
                                v_center=vc_use,
                                tail_width=tw,
                                v4_mode=v4_mode,
                                attn_gate=gate,
                            )
                            cur_chunks.append(ao[:, eval_s:, :].detach().cpu())
                            y_proj = attn_mod.o_proj(ao.to(x_a.dtype))
                            return (y_proj, None)

                        attn_mod.forward = _regime_attn_fwd  # type: ignore[method-assign]
                        try:
                            for i0 in range(0, bsz_eval, batch_size):
                                i1 = min(bsz_eval, i0 + batch_size)
                                x_in = hb[i0:i1].to(dev)
                                y_out = (
                                    arch.run_layer(layer, l_idx, x_in, eval_ids[i0:i1], app=0)
                                    if takes_app
                                    else arch.run_layer(layer, l_idx, x_in, eval_ids[i0:i1])
                                )
                                hb[i0:i1] = y_out.to("cpu")
                        finally:
                            attn_mod.forward = orig_attn_fwd  # type: ignore[method-assign]

                        cat_ao = torch.cat(cur_chunks, dim=0)
                        if rname == "fp16_ref":
                            ref_attn_chunks = [cat_ao]
                            per_layer_cos[rname][f"L{l_idx}"] = 1.0
                            per_layer_cos_min[rname].append(1.0)
                        else:
                            l_mean, l_min = compute_cosine_stats(ref_attn_chunks[0], cat_ao)
                            per_layer_cos[rname][f"L{l_idx}"] = round(l_mean, 7)
                            per_layer_cos_min[rname].append(l_min)

                del layer
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            # Final output_hc + lm_head logits across all regimes (supports both arch.lm_head & Qwen4ExpArch arch.final)
            logits_fn, _lm_head_src = make_arch_logits_fn(
                arch, model_dir, device=dev, dtype=dt, hx=hx, lin_names=lin_names
            )
            ref_logits_list: List[torch.Tensor] = []
            regime_metrics: Dict[str, Dict[str, Any]] = {}

            for rname, rkind, tw in regimes:
                hb = h_branches[rname]
                kld_vals: List[np.ndarray] = []
                top1_hits = 0
                n_toks = 0
                for i0 in range(0, bsz_eval, batch_size):
                    i1 = min(bsz_eval, i0 + batch_size)
                    lg = logits_fn(hb[i0:i1, eval_s:, :])
                    if rname == "fp16_ref":
                        ref_logits_list.append(lg.cpu())
                        n_toks += int(lg.shape[0] * lg.shape[1])
                        top1_hits += int(lg.shape[0] * lg.shape[1])
                    else:
                        rl = ref_logits_list[i0 // batch_size].to(dev).double()
                        cl = lg.double()
                        log_p = F.log_softmax(rl, dim=-1)
                        log_q = F.log_softmax(cl, dim=-1)
                        kld_b = (log_p.exp() * (log_p - log_q)).sum(dim=-1).clamp(min=0.0).reshape(-1)
                        kld_vals.append(kld_b.cpu().numpy())
                        top1_hits += int((rl.argmax(dim=-1) == cl.argmax(dim=-1)).sum().item())
                        n_toks += int(kld_b.numel())

                if rname == "fp16_ref":
                    kld_mean, kld_max, kld_p95, top1_pct = 0.0, 0.0, 0.0, 100.0
                else:
                    k_all = np.concatenate(kld_vals, axis=0)
                    kld_mean = float(np.mean(k_all))
                    kld_max = float(np.max(k_all))
                    kld_p95 = float(np.percentile(k_all, 95))
                    top1_pct = 100.0 * float(top1_hits) / max(1, n_toks)

                lvals = list(per_layer_cos[rname].values())
                regime_metrics[rname] = {
                    "regime_kind": rkind,
                    "tail_width": tw,
                    "v4_mode": v4_mode if "k8v4" in rkind else "n/a",
                    "uses_kv_v_center": rkind in ("k8v4_centered", "k8v4_tail"),
                    "attn_out_cos_mean": round(float(np.mean(lvals)), 7) if lvals else 1.0,
                    "attn_out_cos_min": round(float(np.min(per_layer_cos_min[rname])), 7) if per_layer_cos_min[rname] else 1.0,
                    "per_layer_attn_cos": per_layer_cos[rname],
                    "n_eval_tokens": n_toks,
                    "logit_kld_mean": round(kld_mean, 8),
                    "logit_kld_max": round(kld_max, 8),
                    "logit_kld_p95": round(kld_p95, 8),
                    "top1_match_pct": round(top1_pct, 4),
                    "ram_accounting": tail_ram_accounting(tw),
                }
    finally:
        if hasattr(hx, "close"):
            hx.close()
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    gate_summary = evaluate_eg_b9_verdict(regime_metrics, tail_widths=tail_widths)
    return finalize_receipt(
        {
            "schema_version": "harmony.eg_b9.kv_tail_ceiling_receipt.v1",
            "mode": "fitq_v6b",
            "data_source": "real_harmony_v6b_fitq",
            "v4_mode": v4_mode,
            "qsa_layers_evaluated": list(QSA_LAYER_IDS),
            "full_model_qsa_layers": N_QSA_LAYERS,
            "seq_len": slen,
            "eval_start_pos": eval_s,
            "n_rows_calib": need_cal,
            "n_rows_eval": bsz_eval,
            "kv_v_center_source": "preloaded_file" if preloaded_centers is not None else "disjoint_calib_running_mean",
            "activation_quant": activation,
            "tail_widths": [int(w) for w in sorted(tail_widths)],
            "regimes": regime_metrics,
            "gate_summary": gate_summary,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
    )


# =============================================================================
# 8. CLI Entrypoint
# =============================================================================

def parse_tail_widths(spec: str) -> Tuple[int, ...]:
    vals = [int(tok.strip()) for tok in str(spec).split(",") if tok.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Invalid --tail-widths spec: {spec!r}")
    return tuple(sorted(set(vals)))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="EG-B9 Clean-Room Rolling FP16 Recent-Token KV Tail Rule-1 Ceiling Gate"
    )
    ap.add_argument("--mode", choices=("fitq_v6b", "synthetic_unit"), default="synthetic_unit")
    ap.add_argument("--tail-widths", default="128,256,512", help="Comma-separated tail widths W (default: 128,256,512)")
    ap.add_argument("--v4-mode", choices=("midriser_sym", "asymmetric_u4"), default="midriser_sym")
    ap.add_argument("--seq-len", type=int, default=768, help="Sequence length (synthetic default 768; G4 recommended 2048-4096)")
    ap.add_argument("--eval-start", type=int, default=512, help="First scored token position (should be >= max W)")
    ap.add_argument("--n-rows", type=int, default=2, help="Eval sequences")
    ap.add_argument("--calib-rows", type=int, default=2, help="Disjoint calibration sequences for kv_v_center")
    ap.add_argument("--n-qsa-layers", type=int, default=4, help="Synthetic mode only: number of QSA layers (1..10)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--activation", default="a8")
    ap.add_argument("--fitq-repo", default=None, help="Path to fitq repo (required for --mode fitq_v6b)")
    ap.add_argument("--model-dir", default=None, help="Path to HF Qwen4-35B-A3B dir (required for --mode fitq_v6b)")
    ap.add_argument("--fitq-model-dir", default=None, help="Path to Harmony V6-B fitq HxFile dir (required for --mode fitq_v6b)")
    ap.add_argument("--kv-v-center", default=None, help="Optional pre-calibrated kv_v_center.f32 (20,480 B)")
    ap.add_argument("--tokens-pt", "--calib-tokens", dest="tokens_pt", default=None,
                    help="Optional saved token IDs .pt (Tensor or dict with ids/input_ids/token_ids) or .jsonl/.jsonl.gz")
    ap.add_argument("--tokenizer-dir", default=None, help="Optional tokenizer dir/json for .jsonl/.jsonl.gz tokenization")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--out", default=None, help="Optional output JSON receipt path")
    args = ap.parse_args(argv)

    twidths = parse_tail_widths(args.tail_widths)

    if args.mode == "synthetic_unit":
        cfg = SyntheticQSAConfig(
            n_qsa_layers=max(1, min(N_QSA_LAYERS, int(args.n_qsa_layers))),
            n_rows_calib=max(1, int(args.calib_rows)),
            n_rows_eval=max(1, int(args.n_rows)),
            seq_len=int(args.seq_len),
            eval_start=int(args.eval_start),
            seed=int(args.seed),
        )
        receipt = run_synthetic_unit_mode(cfg, tail_widths=twidths, v4_mode=args.v4_mode, device="cpu")
    else:
        if not args.fitq_repo or not args.model_dir or not args.fitq_model_dir:
            raise SystemExit("--mode fitq_v6b requires --fitq-repo, --model-dir, and --fitq-model-dir")
        receipt = run_fitq_v6b_mode(
            fitq_repo_dir=Path(args.fitq_repo),
            model_dir=Path(args.model_dir),
            fitq_model_dir=Path(args.fitq_model_dir),
            n_rows=int(args.n_rows),
            calib_rows=int(args.calib_rows),
            seq_len=int(args.seq_len),
            eval_start=int(args.eval_start),
            batch_size=int(args.batch_size),
            activation=str(args.activation),
            tail_widths=twidths,
            v4_mode=args.v4_mode,
            kv_v_center_path=Path(args.kv_v_center) if args.kv_v_center else None,
            tokens_pt=Path(args.tokens_pt) if args.tokens_pt else None,
            tokenizer_dir=Path(args.tokenizer_dir) if args.tokenizer_dir else None,
            device=str(args.device),
        )

    out_text = json.dumps(receipt, indent=2) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(out_text, encoding="utf-8", newline="\n")

    gs = receipt["gate_summary"]
    print(
        f"[EG-B9 KV-Tail Gate | mode={receipt['mode']}] "
        f"verdict={gs['verdict']} rec_W={gs['recommended_tail_w']} "
        f"centered_KLD={gs['centered_baseline_kld_mean']:.6f} "
        f"centering_gain={gs['harmony_centering_kld_reduction_vs_uncentered_pct']:+.2f}% "
        f"sha256={receipt['receipt_sha256'][:16]}",
        flush=True,
    )
    for row in gs["tail_evaluations"]:
        print(
            f"  W={row['tail_width']:3d} ({row['tail_ring_ram_mib']:5.2f} MiB): "
            f"KLD={row['kld_mean']:.6f} ({row['kld_reduction_vs_centered_pct']:+6.2f}% vs centered) "
            f"Top1={row['top1_match_pct']:6.2f}% ({row['top1_gain_vs_centered_pp']:+.3f} pp) "
            f"PASS={row['passes_rule1_gate']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
