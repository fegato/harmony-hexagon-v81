#!/usr/bin/env python3
"""fnt_codecs.py — Self-Contained Clean-Room Apache-2.0 FNT & HVX-Native FNT-i8 Trellis Library.

Implements:
  1. Verbatim Apache-2.0 `fnt-c2w16-v1` (turbo-tan/tqllm @Scoobylolo, L=16, G=512, k=4..8, FP16 hash)
  2. Clean-room HVX-native `fnt-hvx-i8-v1` (`fnt_i8_4mpy`: 4x vmpyi.h + 3x vavg.b:rnd -> zero-bias IH(4) s8)
  3. Clean-room HVX-native `fnt-hvx-i8-3m` (`fnt_i8_3mpy`: 3x vmpyi.h + byte-swap XOR + 3x vavg.b:rnd -> s8)
  4. Fast GPU Tail-Biting Viterbi (L=16, exact circular `--ab` warmup + seam closure) with optional
     JIT CUDA extension (`nvcc` auto-detected on Colab H100/A100/G4/V100) + fast PyTorch GPU fallback!
  5. BlockLDLQ (QTIP math / independent Apache-2.0 implementation) with `--damp-form median` role-aware
     damping (`mix:0.1, gu:0.3, down:0.3, out:0.1`) AND `--damp-form mean` (Harmony v2 ablation).
  6. Both `H_128 D / sqrt(128)` (tqllm `kS1` signs) and `H_64 / sqrt(64)` (Harmony exact 0.125 dyadic FWHT).
  7. Bit-exact packers/unpackers for row-major `FNT-k/512` and `Q4_LAYOUT_HVX_TRELLIS32` (32-row planar
     sliding-window tiles), matching `fnt_ref.h` to 0.0 ULP.

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

# Draft non-breaking qtype IDs proposed for include/q4_format.h
DRAFT_QTYPE_IDS: Dict[Tuple[str, int], int] = {
    ("fnt_c2w16", 4): 50,
    ("fnt_c2w16", 5): 51,
    ("fnt_c2w16", 6): 52,
    ("fnt_c2w16", 7): 53,
    ("fnt_c2w16", 8): 54,
    ("fnt_i8_4mpy", 4): 55,
    ("fnt_i8_4mpy", 5): 56,
    ("fnt_i8_4mpy", 6): 57,
    ("fnt_i8_4mpy", 7): 58,
    ("fnt_i8_4mpy", 8): 59,
    ("fnt_i8_3mpy", 4): 55,  # Shares draft slot during pilot; assign final ID after pilot gate
    ("fnt_i8_3mpy", 5): 56,
    ("fnt_i8_3mpy", 6): 57,
    ("fnt_i8_3mpy", 7): 58,
    ("fnt_i8_3mpy", 8): 59,
}

CANONICAL_EXP_BIAS = 7
FNT_KS1_U32 = (0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9)
Q4_SIGN_LO = 0x9D36C6A3596AC534
Q4_SIGN_HI = 0x6A953C5AC356995A

# Optimal unit-Gaussian pre-scale multipliers (matching std of decoded pairs to optimal rate-distortion radius)
# Calibrated so optimal scale s ≈ rms(w_512) / cb_std * alpha_k
ROLE_DAMP_MEDIAN = {
    "mix": 0.10,   # attn_qkv, ssm_inz, hc_*
    "gu": 0.30,    # ffn_gate_up_exps, ffn_gate_up_shexp
    "down": 0.30,  # ffn_down_exps, ffn_down_shexp
    "out": 0.10,   # attn_output, ssm_out, lm_head
}

_CB_CACHE_NP: Dict[str, np.ndarray] = {}
_CB_CACHE_TORCH: Dict[Tuple[str, str], torch.Tensor] = {}
_HAD_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}
_SIGN_CACHE: Dict[Tuple[str, int, str], torch.Tensor] = {}
_CUDA_EXT = None
_CUDA_EXT_TRIED = False


# =============================================================================
# 1. Exact Table-Free Codebook Generators (65,536 x 2; table used ONLY at encode!)
# =============================================================================

def _vavgrnd_s8_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact Hexagon HVX `vavg(Vu.b, Vv.b):rnd` == ARM64 NEON `vrhaddq_s8`."""
    return ((a.astype(np.int16) + b.astype(np.int16) + 1) >> 1).astype(np.int8)


def _u16_to_s8_pair(u: np.ndarray) -> np.ndarray:
    return u.astype(np.uint16).view(np.int8).reshape(-1, 2)


def build_codebook_np(codec: str) -> np.ndarray:
    """Return exact unscaled [65536, 2] float32 codebook matching `fnt_ref.h` bit-for-bit."""
    if codec in _CB_CACHE_NP:
        return _CB_CACHE_NP[codec]

    w = np.arange(65536, dtype=np.uint32)
    if codec == "fnt_c2w16":
        y = (w * np.uint32(0x9E3779B1) + np.uint32(0x7F4A7C15)) & np.uint32(0xFFFF)
        z = (y * np.uint32(0x2C1B3C6D) + np.uint32(0x9E3779B9)).astype(np.uint32)
        z2 = (z * np.uint32(0x297A2D39) + np.uint32(0x7F4A7C15)).astype(np.uint32)
        a = (z & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
        b = (z2 & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
        ah = a.view(np.float16).reshape(65536, 2)
        bh = b.view(np.float16).reshape(65536, 2)
        cb = (ah + bh).astype(np.float32)  # exact binary16 __hadd2 rounding
    elif codec == "fnt_i8_4mpy":
        x0 = (w ^ (w >> 8)) & 0xFFFF
        a = (x0 * 0x9E37 + 0x7F4A) & 0xFFFF
        ax = (a ^ (a >> 8)) & 0xFFFF
        b = (ax * 0xC2B5 + 0x517D) & 0xFFFF
        bx = (b ^ (b >> 8)) & 0xFFFF
        c = (bx * 0x85EB + 0x27D5) & 0xFFFF
        cx = (c ^ (c >> 8)) & 0xFFFF
        d = (cx * 0xB4C9 + 0x369B) & 0xFFFF
        s1 = _vavgrnd_s8_np(_u16_to_s8_pair(a), _u16_to_s8_pair(b))
        s2 = _vavgrnd_s8_np(_u16_to_s8_pair(c), _u16_to_s8_pair(d))
        cb = _vavgrnd_s8_np(s1, s2).astype(np.float32)
    elif codec == "fnt_i8_3mpy":
        a = (w * 0x9E37 + 0x7F4A) & 0xFFFF
        ax = ((a >> 7) | (a << 9)) & 0xFFFF
        b = (ax * 0xC2B5 + 0x517D) & 0xFFFF
        bx = (b ^ (b >> 8)) & 0xFFFF
        c = (bx * 0x85EB + 0x27D5) & 0xFFFF
        d = ((a ^ (((c >> 8) | (c << 8)) & 0xFFFF)) + 0x3C6E) & 0xFFFF
        s1 = _vavgrnd_s8_np(_u16_to_s8_pair(ax), _u16_to_s8_pair(b))
        s2 = _vavgrnd_s8_np(_u16_to_s8_pair(c), _u16_to_s8_pair(d))
        cb = _vavgrnd_s8_np(s1, s2).astype(np.float32)
    else:
        raise ValueError(f"Unknown codec: {codec!r}")

    _CB_CACHE_NP[codec] = cb
    return cb


def get_codebook_torch(codec: str, device: torch.device) -> torch.Tensor:
    key = (codec, str(device))
    if key not in _CB_CACHE_TORCH:
        _CB_CACHE_TORCH[key] = torch.from_numpy(build_codebook_np(codec)).to(device=device, dtype=torch.float32)
    return _CB_CACHE_TORCH[key]


def codec_std(codec: str) -> float:
    return float(build_codebook_np(codec).std())


def codec_stats(codec: str) -> dict:
    cb = build_codebook_np(codec)
    mu = float(cb.mean())
    sd = float(cb.std())
    z = (cb - mu) / max(sd, 1e-12)
    corr = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
    kurt = float(np.mean(z ** 4))
    uniq = int(len(np.unique(cb.view(np.uint64))))
    return {
        "codec": codec, "mean": round(mu, 5), "std": round(sd, 4),
        "max_abs_z": round(float(np.abs(z).max()), 3),
        "kurtosis": round(kurt, 4), "pair_corr": round(corr, 6), "unique_pairs": uniq,
    }


# =============================================================================
# 2. Orthogonal FWHT Rotation (H_64 exact 1/8 OR H_128 D / sqrt(128))
# =============================================================================

def hadamard_matrix(B: int, device: torch.device) -> torch.Tensor:
    key = (B, str(device))
    if key not in _HAD_CACHE:
        H = np.array([[1.0]], dtype=np.float32)
        while H.shape[0] < B:
            H = np.block([[H, H], [H, -H]])
        H /= math.sqrt(float(B))
        _HAD_CACHE[key] = torch.from_numpy(H).to(device)
    return _HAD_CACHE[key]


def sign_vec(mode: str, B: int, device: torch.device) -> Optional[torch.Tensor]:
    if mode == "none":
        return None
    key = (mode, B, str(device))
    if key not in _SIGN_CACHE:
        s = np.ones((B,), dtype=np.float32)
        if mode == "ks1":
            assert B == 128
            for i in range(128):
                if (FNT_KS1_U32[i >> 5] >> (i & 31)) & 1:
                    s[i] = -1.0
        elif mode == "q4rm":
            for i in range(B):
                word = Q4_SIGN_LO if i < 64 else Q4_SIGN_HI
                if (word >> (i & 63)) & 1:
                    s[i] = -1.0
        else:
            raise ValueError(f"Unknown sign mode: {mode!r}")
        _SIGN_CACHE[key] = torch.from_numpy(s).to(device)
    return _SIGN_CACHE[key]


@torch.no_grad()
def apply_fwht(W: torch.Tensor, B: int = 64, sign_mode: str = "none") -> torch.Tensor:
    if B <= 0:
        return W
    orig = W.shape
    X = W.reshape(-1, orig[-1] // B, B)
    sv = sign_vec(sign_mode, B, W.device)
    if sv is not None:
        X = X * sv
    return torch.matmul(X, hadamard_matrix(B, W.device)).reshape(orig)


@torch.no_grad()
def unapply_fwht(Wr: torch.Tensor, B: int = 64, sign_mode: str = "none") -> torch.Tensor:
    if B <= 0:
        return Wr
    orig = Wr.shape
    X = torch.matmul(Wr.reshape(-1, orig[-1] // B, B), hadamard_matrix(B, Wr.device))
    sv = sign_vec(sign_mode, B, Wr.device)
    if sv is not None:
        X = X * sv
    return X.reshape(orig)


@torch.no_grad()
def rotate_gram_fwht(H: torch.Tensor, B: int = 64, sign_mode: str = "none") -> torch.Tensor:
    if B <= 0:
        return H
    return apply_fwht(apply_fwht(H, B, sign_mode).T.contiguous(), B, sign_mode).T.contiguous()


# =============================================================================
# 3. Role-Aware `--damp-form median | mean` LDLQ / GPTQ Cholesky Factor
# =============================================================================

@torch.no_grad()
def prepare_ldlq_chol(
    H: torch.Tensor,
    damp: float = 0.30,
    damp_form: str = "median",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Cholesky inverse factor matching both Harmony GPTQ (`damp_form='mean'`)
    and tqllm v3.0 role-aware median damping (`damp_form='median'`).
    Returns (Hinv_upper [K,K], hdiag [K], dead [K])."""
    K = H.shape[0]
    Hf = H.float().clone()
    d = torch.diagonal(Hf)
    dead = d <= 0.0
    if dead.any():
        Hf[dead, dead] = 1.0
        d = torch.diagonal(Hf)
    if damp_form == "median":
        pos = d[~dead] if (~dead).any() else d
        ref = torch.median(pos).clamp(min=1e-12)
        lam = float(damp) * ref
    elif damp_form == "mean":
        ref = d.mean().clamp(min=1e-12)
        lam = float(damp) * ref
    else:
        raise ValueError(f"Unknown damp_form: {damp_form!r}")

    idx = torch.arange(K, device=Hf.device)
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0):
        Ht = Hf.clone()
        Ht[idx, idx] += mult * lam
        try:
            L = torch.linalg.cholesky(Ht)
            Hinv = torch.cholesky_inverse(L)
            U = torch.linalg.cholesky(Hinv, upper=True)
            return U.contiguous(), torch.diagonal(U).contiguous(), dead
        except RuntimeError:
            continue
    # Last-resort strong diagonal fallback
    Ht = Hf.clone()
    Ht[idx, idx] += max(float(d.mean().item()), 1e-6)
    L = torch.linalg.cholesky(Ht)
    U = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    return U.contiguous(), torch.diagonal(U).contiguous(), dead


@torch.no_grad()
def prepare_block_ldlq(
    H: torch.Tensor,
    damp: float = 0.30,
    damp_form: str = "median",
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute right-to-left (or left-to-right block) LDLQ error-feedback matrices!
    Factorizes H_d = U^T D U (block-upper, columns ordered [0..K-1] quantized in blocks
    of `block_size=128` from left to right using Schur complement feedback!).
    Wait: for left-to-right blocks b=0..nb-1 (128 cols each = 1 exact FNT stream!):
        Let H = L_blk D_blk L_blk^T (block Cholesky: L_blk lower-triangular w/ I on diag).
        Wait: minimizing (W - Q) H (W - Q)^T by quantizing blocks from RIGHT to LEFT
        (b = nb-1 down to 0) gives exact feedback:
            W_eff[:, b] = W[:, b] + (W[:, b+1:] - Q[:, b+1:]) @ (L[b+1:, b])?
        Check: write E = Q - W, H = L D L^T => E H E^T = (E L) D (E L)^T.
        Row block b of (E L) is: E_b + sum_{j > b} E_j L_{j, b}!
        So setting W_eff_b = W_b - sum_{j > b} (Q_j - W_j) L_{j, b} minimizes exact full-H error
        for block b with diagonal weight matrix D_b = L_{b,b} L_{b,b}^T (approximated isotropic
        on FWHT-rotated 128-wide block for Viterbi)!
    Returns (U_fb [K, K] strictly lower-block-transposed s.t. W_eff_b = W_b + sum_{j>b}(W_j-Q_j)@F_{j,b},
             H_damped [K, K])."""
    K = H.shape[0]
    assert K % block_size == 0
    Hf = H.float().clone()
    d = torch.diagonal(Hf)
    dead = d <= 0.0
    if dead.any():
        Hf[dead, dead] = 1.0
        d = torch.diagonal(Hf)
    if damp_form == "median":
        pos = d[~dead] if (~dead).any() else d
        lam = float(damp) * torch.median(pos).clamp(min=1e-12)
    else:
        lam = float(damp) * d.mean().clamp(min=1e-12)
    idx = torch.arange(K, device=Hf.device)
    L = None
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0):
        Ht = Hf.clone()
        Ht[idx, idx] += mult * lam
        try:
            L = torch.linalg.cholesky(Ht)
            break
        except RuntimeError:
            continue
    if L is None:
        Ht = Hf.clone()
        Ht[idx, idx] += max(float(d.mean().item()), 1e-6)
        L = torch.linalg.cholesky(Ht)

    # Convert scalar Cholesky L -> block unit-lower L_blk = L @ block_diag(L_{bb}^{-1})
    # For block b, L_{j,b}_unit = L[j, b] @ L[b, b]^{-1}, exact identity on diagonal blocks!
    nb = K // block_size
    F_mat = torch.zeros_like(L)
    for b in range(nb - 1):
        s0, s1 = b * block_size, (b + 1) * block_size
        Lbb = L[s0:s1, s0:s1]
        # Solve L[s1:, s0:s1] @ Lbb^{-1} => (Lbb^T \ L[s1:, s0:s1]^T)^T
        sub = torch.linalg.solve_triangular(Lbb.T, L[s1:, s0:s1].T, upper=True).T
        F_mat[s1:, s0:s1] = sub
    return F_mat.contiguous(), Ht.contiguous()


# =============================================================================
# 4. Optional Fast CUDA JIT Extension for L=16 Tail-Biting Viterbi (Colab H100/A100/V100)
# =============================================================================

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// One block per 128-weight stream (64 pairs).
// Supports k in {4, 5, 6, 7, 8}, L = 16, S = 1 << (16 - k), K = 1 << k.
// Shared memory holds ping-pong float costs [2 * S] (max S=4096 -> 32 KiB for k=4!).
template<int KBITS>
__global__ void fnt_viterbi_kernel(
    const float* __restrict__ X,       // [B, 64, 2] scaled target pairs (divided by scale)
    const float* __restrict__ cb,      // [65536, 2] unscaled codebook
    const float* __restrict__ cb2,     // [65536] c0^2 + c1^2
    uint8_t* __restrict__ bp_global,   // [B, 64, S] backpointers (hi index)
    uint8_t* __restrict__ out_syms,    // [B, 64] recovered circular k-bit symbols
    int warm_a, int warm_b
) {
    constexpr int S = 1 << (16 - KBITS);
    constexpr int K = 1 << KBITS;
    constexpr int STEP_HI = S / K; // 1 << (16 - 2*KBITS)
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;

    extern __shared__ float smem[];
    float* c_cur = smem;
    float* c_nxt = smem + S;

    for (int s = tid; s < S; s += nthr) c_cur[s] = 0.0f;
    __syncthreads();

    const float* xb = X + b * 128;
    const int total = warm_a + 64 + warm_b;
    const int rec_len = 64 + warm_b;
    uint8_t* bpb = bp_global + (size_t)b * rec_len * S;
    for (int step = 0; step < total; step++) {
        int t = (step - warm_a) & 63;
        float x0 = xb[2 * t];
        float x1 = xb[2 * t + 1];
        float tx0 = -2.0f * x0;
        float tx1 = -2.0f * x1;
        bool record = (step >= warm_a);
        uint8_t* bpt = record ? (bpb + (size_t)(step - warm_a) * S) : nullptr;

        for (int ns = tid; ns < S; ns += nthr) {
            int base_prev = ns >> KBITS;
            float best = 1e30f;
            int best_hi = 0;
            #pragma unroll 4
            for (int hi = 0; hi < K; hi++) {
                int w = (hi << (16 - KBITS)) | ns;
                float val = c_cur[hi * STEP_HI + base_prev]
                          + fmaf(tx0, cb[2 * w], fmaf(tx1, cb[2 * w + 1], cb2[w]));
                if (val < best) {
                    best = val;
                    best_hi = hi;
                }
            }
            c_nxt[ns] = best;
            if (record) bpt[ns] = (uint8_t)best_hi;
        }
        __syncthreads();
        // Shift baseline using lane 0 (prevents FP32 overflow over long warmup!)
        float base_c = c_nxt[0];
        for (int ns = tid; ns < S; ns += nthr) c_cur[ns] = c_nxt[ns] - base_c;
        __syncthreads();
    }

    // Backtrack on thread 0 from best state after warm_b suffix (exact tail-biting ring closure!)
    // Actually re-run 1 quick record over last (64 + warm_b): even simpler, record during step >= warm_a
    // and backtrack from argmin at step == warm_a + 64 (wait: use circular ring buffer of bp!).
    __shared__ int s_pin;
    if (tid == 0) {
        int best_s = 0;
        float best_v = c_cur[0];
        for (int s = 1; s < S; s++) {
            if (c_cur[s] < best_v) { best_v = c_cur[s]; best_s = s; }
        }
        uint8_t* ob = out_syms + b * 64;
        int ns = best_s;
        int s_end = best_s;
        for (int step = rec_len - 1; step >= 0; step--) {
            if (step == 63) s_end = ns;
            if (step < 64) ob[step] = (uint8_t)(ns & (K - 1));
            int hi = (int)bpb[(size_t)step * S + ns];
            ns = hi * STEP_HI + (ns >> KBITS);
        }
        s_pin = (ns != s_end) ? s_end : -1;
    }
    __syncthreads();

    // Exact tail-biting seam closure when warm_b suffix did not force s_start == s_end
    if (s_pin >= 0) {
        const int sm = s_pin;
        for (int s = tid; s < S; s += nthr) c_cur[s] = (s == sm) ? 0.0f : 1e18f;
        __syncthreads();
        for (int t = 0; t < 64; t++) {
            float tx0 = -2.0f * xb[2 * t];
            float tx1 = -2.0f * xb[2 * t + 1];
            uint8_t* bpt = bpb + (size_t)t * S;
            for (int ns = tid; ns < S; ns += nthr) {
                int base_prev = ns >> KBITS;
                float best = 1e30f;
                int best_hi = 0;
                #pragma unroll 4
                for (int hi = 0; hi < K; hi++) {
                    int w = (hi << (16 - KBITS)) | ns;
                    float val = c_cur[hi * STEP_HI + base_prev]
                              + fmaf(tx0, cb[2 * w], fmaf(tx1, cb[2 * w + 1], cb2[w]));
                    if (val < best) { best = val; best_hi = hi; }
                }
                c_nxt[ns] = best;
                bpt[ns] = (uint8_t)best_hi;
            }
            __syncthreads();
            float base_c = c_nxt[0];
            if (base_c > 1e15f) base_c = 0.0f;
            for (int ns = tid; ns < S; ns += nthr) c_cur[ns] = c_nxt[ns] - base_c;
            __syncthreads();
        }
        if (tid == 0) {
            uint8_t* ob = out_syms + b * 64;
            int ns = sm;
            for (int t = 63; t >= 0; t--) {
                ob[t] = (uint8_t)(ns & (K - 1));
                int hi = (int)bpb[(size_t)t * S + ns];
                ns = hi * STEP_HI + (ns >> KBITS);
            }
        }
    }
}

torch::Tensor fnt_viterbi_cuda(torch::Tensor X, torch::Tensor cb, int k, int warm_a, int warm_b) {
    auto B = (int)X.size(0);
    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(X.device());
    int S = 1 << (16 - k);
    auto cb2 = (cb.index({torch::indexing::Slice(), 0}).square() +
                cb.index({torch::indexing::Slice(), 1}).square()).contiguous();
    auto bp = torch::empty({B, 64 + warm_b, S}, opts_u8);
    auto out = torch::empty({B, 64}, opts_u8);
    size_t smem = (size_t)2 * S * sizeof(float);
    int thr = (S >= 256) ? 256 : S;
    auto xc = X.contiguous();
    auto cbc = cb.contiguous();
    switch (k) {
        case 4: fnt_viterbi_kernel<4><<<B, thr, smem>>>(xc.data_ptr<float>(), cbc.data_ptr<float>(), cb2.data_ptr<float>(), bp.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), warm_a, warm_b); break;
        case 5: fnt_viterbi_kernel<5><<<B, thr, smem>>>(xc.data_ptr<float>(), cbc.data_ptr<float>(), cb2.data_ptr<float>(), bp.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), warm_a, warm_b); break;
        case 6: fnt_viterbi_kernel<6><<<B, thr, smem>>>(xc.data_ptr<float>(), cbc.data_ptr<float>(), cb2.data_ptr<float>(), bp.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), warm_a, warm_b); break;
        case 7: fnt_viterbi_kernel<7><<<B, thr, smem>>>(xc.data_ptr<float>(), cbc.data_ptr<float>(), cb2.data_ptr<float>(), bp.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), warm_a, warm_b); break;
        case 8: fnt_viterbi_kernel<8><<<B, thr, smem>>>(xc.data_ptr<float>(), cbc.data_ptr<float>(), cb2.data_ptr<float>(), bp.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), warm_a, warm_b); break;
        default: TORCH_CHECK(false, "k must be in 4..8");
    }
    return out;
}
"""


def try_load_cuda_viterbi(verbose: bool = False):
    """Attempt to JIT-compile the CUDA Viterbi kernel once (works out-of-the-box on Colab Linux)."""
    global _CUDA_EXT, _CUDA_EXT_TRIED
    if _CUDA_EXT_TRIED:
        return _CUDA_EXT
    _CUDA_EXT_TRIED = True
    if not torch.cuda.is_available() or shutil.which("nvcc") is None:
        return None
    # Skip MSVC toolchain hassles on Windows unless explicitly opted in
    if os.name == "nt" and os.environ.get("Q4_FNT_TRY_CUDA_WIN", "0") != "1":
        return None
    try:
        from torch.utils.cpp_extension import load_inline
        _CUDA_EXT = load_inline(
            name="q4_fnt_viterbi_cuda_v1",
            cpp_sources="torch::Tensor fnt_viterbi_cuda(torch::Tensor X, torch::Tensor cb, int k, int warm_a, int warm_b);",
            cuda_sources=_CUDA_SRC,
            functions=["fnt_viterbi_cuda"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=verbose,
        )
        if verbose:
            print("[fnt_codecs] Loaded JIT CUDA Viterbi kernel!")
    except Exception as e:
        if verbose:
            print(f"[fnt_codecs] JIT CUDA unavailable ({e}); using vectorized PyTorch GPU fallback.")
        _CUDA_EXT = None
    return _CUDA_EXT


# =============================================================================
# 5. Exact Circular Tail-Biting Viterbi (L=16, `--ab 32,32` Ring Closure!)
# =============================================================================

@torch.no_grad()
def decode_syms_torch(syms: torch.Tensor, cb: torch.Tensor, k: int) -> torch.Tensor:
    """Exact circular tail-biting decode matching `fnt_ref.h`.
    syms: [..., 64] integer in [0, 2^k - 1]; cb: [65536, 2] -> [..., 128] float32."""
    orig = syms.shape[:-1]
    sf = syms.reshape(-1, 64).long()
    B = sf.shape[0]
    smask = (1 << (16 - k)) - 1
    pre = (16 + k - 1) // k
    state = torch.zeros((B,), device=sf.device, dtype=torch.long)
    for t in range(64 - pre, 64):
        state = ((state << k) | sf[:, t]) & smask
    w_all = torch.empty((B, 64), device=sf.device, dtype=torch.long)
    for t in range(64):
        w = (state << k) | sf[:, t]
        w_all[:, t] = w
        state = w & smask
    return cb[w_all].reshape(*orig, 128)


@torch.no_grad()
def viterbi_encode_streams(
    X_scaled: torch.Tensor,
    codec: str,
    k: int,
    warm_a: int = 32,
    warm_b: int = 32,
    use_cuda_ext: bool = True,
    chunk_streams: int = 64,
) -> torch.Tensor:
    """Encode X_scaled [B, 64, 2] (pre-divided by group scale) -> syms [B, 64] uint8.
    Uses exact `--ab` circular tail-biting Viterbi:
      - `warm_a` prefix steps establish the stationary periodic DP cost distribution.
      - Record `64` core steps (`0..63`) PLUS `warm_b` suffix wrap steps (`0..warm_b-1`),
        backtracking from `t = 64 + warm_b - 1` down to `0` and keeping `[0..63]`, which
        guarantees the survivor path merges into the exact periodic tail-biting cycle
        (zero boundary seam corruption!!)."""
    assert 4 <= k <= 8 and X_scaled.ndim == 3 and X_scaled.shape[1:] == (64, 2)
    dev = X_scaled.device
    cb = get_codebook_torch(codec, dev)  # [65536, 2]

    if use_cuda_ext and dev.type == "cuda":
        ext = try_load_cuda_viterbi()
        if ext is not None:
            # Launch chunks of up to 4096 streams so bp buffer stays <= 1 GB (k=4: 4096*64*4096 = 1 GB)
            max_b = max(128, (512 * 1024 * 1024) // ((64 + warm_b) * (1 << (16 - k))))
            if X_scaled.shape[0] <= max_b:
                return ext.fnt_viterbi_cuda(X_scaled, cb, k, warm_a, warm_b)
            outs = [
                ext.fnt_viterbi_cuda(X_scaled[i:i + max_b], cb, k, warm_a, warm_b)
                for i in range(0, X_scaled.shape[0], max_b)
            ]
            return torch.cat(outs, dim=0)

    # Vectorized PyTorch GPU fallback (exact tail-biting ring closure!)
    B_tot = X_scaled.shape[0]
    S = 1 << (16 - k)
    K = 1 << k
    step_hi = S // K
    cb_ks = cb.reshape(K, S, 2)
    c2 = (cb_ks * cb_ks).sum(dim=-1)  # [K, S]
    prev_idx = (
        torch.arange(K, device=dev, dtype=torch.long)[:, None] * step_hi
        + (torch.arange(S, device=dev, dtype=torch.long)[None, :] >> k)
    )  # [K, S]
    # Keep [cb_chunk, K, S] float32 <= ~40 MB VRAM
    c_sz = min(chunk_streams, max(8, (10 * 1024 * 1024) // 65536))
    syms_out = torch.empty((B_tot, 64), device=dev, dtype=torch.uint8)

    total_rec = 64 + warm_b
    for b0 in range(0, B_tot, c_sz):
        b1 = min(b0 + c_sz, B_tot)
        xb = X_scaled[b0:b1]  # [Bc, 64, 2]
        Bc = b1 - b0
        cost = torch.zeros((Bc, S), device=dev, dtype=torch.float32)

        # Prefix warmup (eliminates arbitrary t=0 initial state)
        for step in range(warm_a):
            t = (step - warm_a) & 63
            xt = xb[:, t, :]
            ec = c2.unsqueeze(0) - 2.0 * (xt[:, 0, None, None] * cb_ks[None, :, :, 0] +
                                          xt[:, 1, None, None] * cb_ks[None, :, :, 1])
            cost = (cost[:, prev_idx] + ec).min(dim=1).values
            cost = cost - cost.min(dim=1, keepdim=True).values

        # Recorded core (64) + suffix (warm_b) -> exact merged tail-biting cycle!
        bp = torch.empty((total_rec, Bc, S), device=dev, dtype=torch.uint8)
        for step in range(total_rec):
            t = step & 63
            xt = xb[:, t, :]
            ec = c2.unsqueeze(0) - 2.0 * (xt[:, 0, None, None] * cb_ks[None, :, :, 0] +
                                          xt[:, 1, None, None] * cb_ks[None, :, :, 1])
            cand = cost[:, prev_idx] + ec
            cost, arg = cand.min(dim=1)
            bp[step] = arg.to(torch.uint8)
            cost = cost - cost.min(dim=1, keepdim=True).values

        ns = cost.argmin(dim=1)
        b_idx = torch.arange(Bc, device=dev, dtype=torch.long)
        s_end = None
        for step in range(total_rec - 1, -1, -1):
            if step == 63:
                s_end = ns.clone()
            if step < 64:
                syms_out[b0:b1, step] = (ns & (K - 1)).to(torch.uint8)
            hi = bp[step, b_idx, ns].long()
            ns = prev_idx[hi, ns]
        # Exact tail-biting seam closure: for any stream where s_start != s_end, run 1 quick
        # pinned forward-backward pass forcing start_state == end_state == s_end (0 seam error!).
        mismatch = (ns != s_end)
        if mismatch.any():
            mi = torch.nonzero(mismatch, as_tuple=False).squeeze(-1)
            xm = xb[mi]
            sm = s_end[mi]
            Bm = mi.numel()
            cm = torch.full((Bm, S), 1e18, device=dev, dtype=torch.float32)
            cm[torch.arange(Bm, device=dev), sm] = 0.0
            bpm = torch.empty((64, Bm, S), device=dev, dtype=torch.uint8)
            for t in range(64):
                xt = xm[:, t, :]
                ec = c2.unsqueeze(0) - 2.0 * (xt[:, 0, None, None] * cb_ks[None, :, :, 0] +
                                              xt[:, 1, None, None] * cb_ks[None, :, :, 1])
                cand = cm[:, prev_idx] + ec
                cm, arg = cand.min(dim=1)
                bpm[t] = arg.to(torch.uint8)
                cm = cm - cm.min(dim=1, keepdim=True).values
            nsm = sm.clone()
            bm_idx = torch.arange(Bm, device=dev, dtype=torch.long)
            for t in range(63, -1, -1):
                syms_out[b0 + mi, t] = (nsm & (K - 1)).to(torch.uint8)
                hi = bpm[t, bm_idx, nsm].long()
                nsm = prev_idx[hi, nsm]
    return syms_out


# =============================================================================
# 6. Group-512 Quantizer + Full BlockLDLQ Matrix Encoder
# =============================================================================

def _round_fp16_biased(s_f32: torch.Tensor, exp_bias: int = CANONICAL_EXP_BIAS) -> Tuple[torch.Tensor, torch.Tensor]:
    """Store FP16 scale with uniform `exp_bias` (e.g. +7 -> * 128) to eliminate subnormal FTZ!"""
    fac = float(2 ** exp_bias)
    s_u16_f16 = (s_f32.clamp(min=0.0) * fac).clamp(max=65504.0).to(torch.float16)
    s_eff = s_u16_f16.float() / fac
    return s_u16_f16, s_eff


@torch.no_grad()
def quantize_group512(
    W_g: torch.Tensor,
    codec: str,
    k: int,
    n_scales: int = 1,
    warm_a: int = 32,
    warm_b: int = 32,
    exp_bias: int = CANONICAL_EXP_BIAS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize W_g [N, 512] into 4 x 128-weight circular streams with 1 shared biased FP16 scale/row.
    Returns (syms [N, 4, 64] uint8, s_f16 [N] float16-biased, W_dq [N, 512] float32)."""
    N, K = W_g.shape
    assert K == 512
    dev = W_g.device
    cb = get_codebook_torch(codec, dev)
    sd = float(cb.std().item())
    # Exact optimal initial scale factor slightly below rms/sd because Viterbi picks longer tails
    # (for unit Gaussian: rms(c_selected) ≈ sqrt(1 - D) * rms(x) / s => s ≈ rms(x) / (sd * sqrt(1 - D)))
    # Grid around 1.00 * rms/sd when n_scales > 1 (e.g. 3 -> [0.90, 1.00, 1.12]).
    rms = W_g.float().pow(2).mean(dim=1).sqrt().clamp(min=1e-12)  # [N]
    s0 = rms / sd
    if n_scales <= 1:
        mults = (1.0,)
    elif n_scales == 2:
        mults = (0.94, 1.06)
    else:
        mults = (0.88, 1.00, 1.14)

    best_err = torch.full((N,), float("inf"), device=dev, dtype=torch.float32)
    best_syms = torch.empty((N, 4, 64), device=dev, dtype=torch.uint8)
    best_sf16 = torch.empty((N,), device=dev, dtype=torch.float16)
    best_dq = torch.empty((N, 512), device=dev, dtype=torch.float32)

    Wf = W_g.float()
    for m in mults:
        s_try = (s0 * m).clamp(min=1e-12)
        xs = (Wf / s_try[:, None]).reshape(N * 4, 64, 2)
        sy = viterbi_encode_streams(xs, codec, k, warm_a=warm_a, warm_b=warm_b).reshape(N, 4, 64)
        u = decode_syms_torch(sy, cb, k).reshape(N, 512)
        # Closed-form optimal LS scale per 512-weight row, quantized to biased FP16!
        den = (u * u).sum(dim=1).clamp(min=1e-12)
        s_ls = ((Wf * u).sum(dim=1) / den).clamp(min=0.0)
        sf16, seff = _round_fp16_biased(s_ls, exp_bias=exp_bias)
        dq = u * seff[:, None]
        err = (Wf - dq).pow(2).sum(dim=1)
        better = err < best_err
        if better.any():
            best_err = torch.where(better, err, best_err)
            best_syms[better] = sy[better]
            best_sf16[better] = sf16[better]
            best_dq[better] = dq[better]
    return best_syms, best_sf16, best_dq


@torch.no_grad()
def quantize_matrix_fnt_ldlq(
    W: torch.Tensor,
    H: Optional[torch.Tensor],
    codec: str,
    k: int,
    *,
    fwht_size: int = 128,
    sign_mode: str = "ks1",
    damp: float = 0.30,
    damp_form: str = "median",
    n_scales: int = 1,
    warm_a: int = 32,
    warm_b: int = 32,
    exp_bias: int = CANONICAL_EXP_BIAS,
    do_global_h_scale_refit: bool = True,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Full clean-room BlockLDLQ (block=512, matching G=512 scale groups, or 128-stream updates)
    + tail-biting Viterbi encoder with optional simultaneous correlated `(U^T H U) s = U^T H w`
    scale refit (per-row non-regression guarded!).

    Returns:
      syms_np  : [N, K//512, 4, 64] uint8
      s_u16_np : [N, K//512] uint16 (biased FP16 scales)
      W_dq_unr : [N, K] float32 dequantized matrix in UNROTATED coordinates (on W.device).
    """
    dev = W.device
    N, K = W.shape
    assert K % 512 == 0, f"K={K} must be divisible by 512 for FNT-k/512"
    ng = K // 512
    Wr = apply_fwht(W.float(), fwht_size, sign_mode).contiguous()
    Hr = rotate_gram_fwht(H.float().to(dev), fwht_size, sign_mode) if H is not None else None

    syms_all = torch.empty((N, ng, 4, 64), device=dev, dtype=torch.uint8)
    sf16_all = torch.empty((N, ng), device=dev, dtype=torch.float16)
    dq_rot = torch.empty_like(Wr)

    if Hr is not None and ng > 1:
        # Exact right-to-left block LDLQ feedback over 512-column scale groups (4 streams each)!
        F_mat, _ = prepare_block_ldlq(Hr, damp=damp, damp_form=damp_form, block_size=512)
        W_work = Wr.clone()
        for g in range(ng - 1, -1, -1):
            c0, c1 = g * 512, (g + 1) * 512
            sy, sf, dq = quantize_group512(
                W_work[:, c0:c1], codec, k, n_scales=n_scales,
                warm_a=warm_a, warm_b=warm_b, exp_bias=exp_bias,
            )
            syms_all[:, g] = sy
            sf16_all[:, g] = sf
            dq_rot[:, c0:c1] = dq
            if g > 0:
                # Feedback E_g = W_work_g - Q_g into earlier blocks [0 : c0]
                err_g = W_work[:, c0:c1] - dq
                W_work[:, :c0].addmm_(err_g, F_mat[c0:c1, :c0])
    elif Hr is not None and ng == 1:
        # Single 512-col group (down_proj): feedback across 4 x 128-col streams with shared row scale!
        F_mat, _ = prepare_block_ldlq(Hr, damp=damp, damp_form=damp_form, block_size=128)
        cb = get_codebook_torch(codec, dev)
        sd = float(cb.std().item())
        rms = Wr.pow(2).mean(dim=1).sqrt().clamp(min=1e-12)
        s0 = rms / sd
        mults = (1.0,) if n_scales <= 1 else ((0.94, 1.06) if n_scales == 2 else (0.88, 1.00, 1.14))
        best_loss = torch.full((N,), float("inf"), device=dev, dtype=torch.float32)
        for m in mults:
            s_try = (s0 * m).clamp(min=1e-12)
            W_work = Wr.clone()
            sy_t = torch.empty((N, 4, 64), device=dev, dtype=torch.uint8)
            u_t = torch.empty((N, 512), device=dev, dtype=torch.float32)
            for st in range(3, -1, -1):
                c0, c1 = st * 128, (st + 1) * 128
                xs = (W_work[:, c0:c1] / s_try[:, None]).reshape(N, 64, 2)
                sy_s = viterbi_encode_streams(xs, codec, k, warm_a=warm_a, warm_b=warm_b)
                u_s = decode_syms_torch(sy_s, cb, k)
                sy_t[:, st] = sy_s
                u_t[:, c0:c1] = u_s
                if st > 0:
                    err_s = W_work[:, c0:c1] - u_s * s_try[:, None]
                    W_work[:, :c0].addmm_(err_s, F_mat[c0:c1, :c0])
            # Exact H-weighted optimal scalar scale per row: s* = (w H u) / (u H u)!
            uH = u_t @ Hr
            num = (Wr * uH).sum(dim=1)
            den = (u_t * uH).sum(dim=1).clamp(min=1e-12)
            sf16, seff = _round_fp16_biased((num / den).clamp(min=0.0), exp_bias=exp_bias)
            dq_t = u_t * seff[:, None]
            e = Wr - dq_t
            loss = ((e @ Hr) * e).sum(dim=1)
            better = loss < best_loss
            if better.any():
                best_loss = torch.where(better, loss, best_loss)
                syms_all[better, 0] = sy_t[better]
                sf16_all[better, 0] = sf16[better]
                dq_rot[better] = dq_t[better]
    else:
        for g in range(ng):
            c0, c1 = g * 512, (g + 1) * 512
            sy, sf, dq = quantize_group512(
                Wr[:, c0:c1], codec, k, n_scales=n_scales,
                warm_a=warm_a, warm_b=warm_b, exp_bias=exp_bias,
            )
            syms_all[:, g] = sy
            sf16_all[:, g] = sf
            dq_rot[:, c0:c1] = dq

    # Simultaneous correlated global-H scale refit across the ng=K/512 groups (ng=4 for K=2048 -> tiny 4x4!)
    if do_global_h_scale_refit and Hr is not None and ng > 1:
        cb = get_codebook_torch(codec, dev)
        u_all = decode_syms_torch(syms_all, cb, k).reshape(N, ng, 512)
        H4 = Hr.reshape(ng, 512, ng, 512)
        fac = float(2 ** exp_bias)
        inv_f = 1.0 / fac
        for r0 in range(0, N, 256):
            r1 = min(r0 + 256, N)
            nr = r1 - r0
            w = Wr[r0:r1]
            ug = u_all[r0:r1]
            wh = (w @ Hr).reshape(nr, ng, 512)
            rhs = (ug * wh).sum(dim=-1)  # [nr, ng]
            uH = torch.einsum("nai,aibj->nabj", ug, H4)
            G = torch.einsum("nabj,nbj->nab", uH, ug)
            dg = torch.diagonal(G, dim1=1, dim2=2)
            eps = dg.mean(dim=1, keepdim=True).clamp(min=1e-12) * 1e-4
            G = G + torch.diag_embed(eps.expand_as(dg))
            try:
                s_star = torch.linalg.solve(G, rhs.unsqueeze(-1)).squeeze(-1)
            except RuntimeError:
                continue
            s_new, se_new = _round_fp16_biased(s_star, exp_bias=exp_bias)
            s_old = sf16_all[r0:r1]
            dq_o = (ug * (s_old.float() * inv_f).unsqueeze(-1)).reshape(nr, K)
            dq_n = (ug * se_new.unsqueeze(-1)).reshape(nr, K)
            eo = w - dq_o
            en = w - dq_n
            lo = ((eo @ Hr) * eo).sum(dim=1)
            ln = ((en @ Hr) * en).sum(dim=1)
            good = torch.isfinite(ln) & (ln < lo) & torch.isfinite(s_new.float()).all(dim=1)
            sf16_all[r0:r1] = torch.where(good[:, None], s_new, s_old)
            dq_rot[r0:r1] = torch.where(good[:, None], dq_n, dq_o)

    W_dq_unr = unapply_fwht(dq_rot, fwht_size, sign_mode)
    return (
        syms_all.cpu().numpy().astype(np.uint8),
        sf16_all.view(torch.uint16).cpu().numpy(),
        W_dq_unr,
    )


@torch.no_grad()
def quad_hsqnr_db(W_ref: torch.Tensor, W_dq: torch.Tensor, H: torch.Tensor) -> float:
    e = (W_ref - W_dq).float()
    wf = W_ref.float()
    Hf = H.float()
    sig = float(((wf @ Hf) * wf).sum().item())
    nse = float(((e @ Hf) * e).sum().item())
    return 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30))


# =============================================================================
# 7. Exact Binary Packers / Unpackers (Row-Major `FNT-k/512` & `HVX_TRELLIS32`)
# =============================================================================

def pack_fnt_row_major(syms: np.ndarray, s_u16: np.ndarray, k: int) -> bytes:
    """Pack syms [N, ng, 4, 64] uint8 + s_u16 [N, ng] uint16 -> exact (N * ng * (2 + 32*k)) bytes.
    Matches `q4_fnt_dequant_block512_row` in `fnt_ref.h` bit-for-bit."""
    N, ng, four, T = syms.shape
    assert four == 4 and T == 64 and s_u16.shape == (N, ng) and 4 <= k <= 8
    # Pack 64 k-bit symbols LSB-first into 8*k bytes using np.unpackbits/packbits
    s_flat = syms.reshape(N * ng * 4, 64)
    bits = np.empty((N * ng * 4, 64, k), dtype=np.uint8)
    for b in range(k):
        bits[:, :, b] = (s_flat >> b) & 1
    packed = np.packbits(bits.reshape(N * ng * 4, 64 * k), axis=1, bitorder="little")  # [N*ng*4, 8*k]
    packed = packed.reshape(N * ng, 32 * k)
    sc_b = s_u16.astype("<u2").reshape(N * ng).view(np.uint8).reshape(N * ng, 2)
    out = np.concatenate([sc_b, packed], axis=1)
    return out.tobytes()


def pack_fnt_trellis32(syms: np.ndarray, s_u16: np.ndarray, k: int) -> bytes:
    """Pack syms [N, ng, 4, 64] uint8 + s_u16 [N, ng] uint16 -> `Q4_LAYOUT_HVX_TRELLIS32`.
    N must be divisible by 32. Tile order: (rt in 0..N/32-1, g in 0..ng-1).
    Each tile = 32 * (2 + 32*k) = 64 + 1024*k bytes. Matches `q4_fnt_dequant_tile32_512` bit-for-bit!"""
    N, ng, four, T = syms.shape
    assert N % 32 == 0 and four == 4 and T == 64 and s_u16.shape == (N, ng) and 4 <= k <= 8
    nt = N // 32
    chunks = []
    for rt in range(nt):
        r0, r1 = rt * 32, (rt + 1) * 32
        for g in range(ng):
            sg = syms[r0:r1, g]  # [32, 4, 64]
            for h in range(2):
                # lane = r*2 + (st & 1), shape [64_lanes, 64_steps] -> transpose [64_steps, 64_lanes]
                sl = sg[:, h * 2:h * 2 + 2, :].reshape(64, 64).T  # [64_steps, 64_lanes]
                lo = sl & 0xF
                lo_packed = (lo[:, 0::2] | (lo[:, 1::2] << 4)).astype(np.uint8)  # [64, 32] = 2048 B
                chunks.append(lo_packed.tobytes())
                for b in range(k - 4):
                    bp = np.packbits(((sl >> (4 + b)) & 1).astype(np.uint8), axis=1, bitorder="little")  # [64, 8]
                    chunks.append(bp.tobytes())
            chunks.append(s_u16[r0:r1, g].astype("<u2").tobytes())  # 64 B
    return b"".join(chunks)


def audit_fp16_scales(s_u16: np.ndarray, exp_bias: int = CANONICAL_EXP_BIAS) -> dict:
    u = s_u16.ravel().astype(np.uint16)
    exp = (u >> 10) & 0x1F
    mant = u & 0x3FF
    nan_c = int(np.sum((exp == 31) & (mant != 0)))
    inf_c = int(np.sum((exp == 31) & (mant == 0)))
    sub_c = int(np.sum((exp == 0) & (mant != 0)))
    zero_c = int(np.sum((exp == 0) & (mant == 0)))
    ovf_c = int(np.sum((u & 0x7FFF) == 0x7BFF))
    return {"nan": nan_c, "inf": inf_c, "sub": sub_c, "zero": zero_c, "ovf": ovf_c, "bias": exp_bias}


# =============================================================================
# 8. Self-Test: Codebook Stats, Exact Gaussian Viterbi SQNR & C11 Bit-Exact Check
# =============================================================================

def verify_c11_parity(gcc_exe: str) -> None:
    hdr_dir = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as td:
        c_p = Path(td) / "t.c"
        dll_p = Path(td) / ("t.dll" if os.name == "nt" else "t.so")
        c_p.write_text(
            r"""
#include <stdint.h>
#include "fnt_ref.h"
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
API int dec_row(int codec, int k, const uint8_t *blk, int8_t bias, float *out) {
    return q4_fnt_dequant_block512_row(codec, k, blk, bias, out);
}
API int dec_t32(int codec, int k, const uint8_t *tile, int8_t bias, float *out) {
    return q4_fnt_dequant_tile32_512(codec, k, tile, bias, out);
}
""",
            encoding="utf-8",
        )
        subprocess.run(
            [gcc_exe, "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", f"-I{hdr_dir}", str(c_p), "-o", str(dll_p)],
            check=True, capture_output=True, text=True,
        )
        lib = ctypes.CDLL(str(dll_p))
        for fn in (lib.dec_row, lib.dec_t32):
            fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int8, ctypes.c_void_p]
            fn.restype = ctypes.c_int
        rng = np.random.default_rng(123)
        try:
            for cid, cname in enumerate(("fnt_c2w16", "fnt_i8_4mpy", "fnt_i8_3mpy")):
                cb = torch.from_numpy(build_codebook_np(cname))
                for k in (4, 5, 6, 7, 8):
                    syms = rng.integers(0, 1 << k, size=(32, 1, 4, 64), dtype=np.uint8)
                    sf = (rng.uniform(0.005, 0.25, size=(32, 1)) * 128.0).astype(np.float16)
                    su = sf.view(np.uint16)
                    ref = (decode_syms_torch(torch.from_numpy(syms), cb, k).reshape(32, 512).numpy()
                           * (sf.astype(np.float32) / 128.0))
                    # Row-major check
                    rm = pack_fnt_row_major(syms, su, k)
                    bsz = 2 + 32 * k
                    assert len(rm) == 32 * bsz
                    for r in range(32):
                        oc = np.empty((512,), dtype=np.float32)
                        assert lib.dec_row(cid, k, rm[r * bsz:(r + 1) * bsz], 7, oc.ctypes.data) == 0
                        ud = int(np.sum(oc.view(np.uint32) != ref[r].view(np.uint32)))
                        assert ud == 0, f"row u32 diff={ud} on {cname} k={k} r={r} max={np.max(np.abs(oc-ref[r]))}"
                    # TRELLIS32 check
                    t32 = pack_fnt_trellis32(syms, su, k)
                    assert len(t32) == 32 * bsz
                    oc32 = np.empty((32, 512), dtype=np.float32)
                    assert lib.dec_t32(cid, k, t32, 7, oc32.ctypes.data) == 0
                    ud = int(np.sum(oc32.view(np.uint32) != ref.view(np.uint32)))
                    assert ud == 0, f"t32 u32 diff={ud} on {cname} k={k}"
            print("[PASS] C11 fnt_ref.h (-std=c11 -Wall -Wextra -Werror): 15/15 (codec x k) row & TRELLIS32 = 0 ULP diff!")
        finally:
            if os.name == "nt":
                try:
                    import _ctypes
                    _ctypes.FreeLibrary(lib._handle)
                except Exception:
                    pass
            del lib
            gc.collect()


def run_selftest(gcc_exe: str = "", n_scales: int = 1) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== fnt_codecs.py self-test | device={dev} | n_scales={n_scales} ===")
    for c in ("fnt_c2w16", "fnt_i8_4mpy", "fnt_i8_3mpy"):
        st = codec_stats(c)
        print(f"  [cb {c:11s}] mean={st['mean']:+.5f} std={st['std']:6.3f} max|z|={st['max_abs_z']:.2f} "
              f"kurt={st['kurtosis']:.3f} corr={st['pair_corr']:+.5f} uniq={st['unique_pairs']}")

    # Exact unit-Gaussian N(0,1) tail-biting Viterbi SQNR (16 rows x 512 = 8,192 weights)
    torch.manual_seed(42)
    W = torch.randn((16, 512), device=dev)
    print("\nExact Tail-Biting Viterbi SQNR (dB) on unit N(0,1), G=512 (warm=32,32):")
    print(f"  {'Codec':13s} | {'k=4 (2.03b)':>11s} | {'k=5 (2.53b)':>11s} | {'k=6 (3.03b)':>11s} | {'k=7 (3.53b)':>11s} | {'k=8 (4.03b)':>11s}")
    t0 = time.time()
    for c in ("fnt_c2w16", "fnt_i8_4mpy", "fnt_i8_3mpy"):
        vals = []
        for k in (4, 5, 6, 7, 8):
            _, _, dq = quantize_group512(W, c, k, n_scales=n_scales, warm_a=32, warm_b=32)
            mse = (W - dq).pow(2).mean().item()
            sig = W.pow(2).mean().item()
            vals.append(10.0 * math.log10(sig / mse))
        print(f"  {c:13s} | {vals[0]:9.2f}dB | {vals[1]:9.2f}dB | {vals[2]:9.2f}dB | {vals[3]:9.2f}dB | {vals[4]:9.2f}dB")
    # Compare Harmony mid-riser scalar G=64 on exact same W
    mr_vals = []
    for bits in (2, 3, 4):
        Wg = W.reshape(16, 8, 64)
        nlev = 1 << bits
        bias = float(nlev - 1)
        mx = Wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        s = mx / bias
        q = torch.round((Wg / s + bias) * 0.5).clamp(0.0, bias)
        dq = ((2.0 * q - bias) * s).reshape(16, 512)
        mr_vals.append(10.0 * math.log10(W.pow(2).mean().item() / (W - dq).pow(2).mean().item()))
    print(f"  {'MidRiser G=64':13s} | {mr_vals[0]:9.2f}dB |         --- | {mr_vals[1]:9.2f}dB |         --- | {mr_vals[2]:9.2f}dB  (2.25/3.25/4.25b)")
    print(f"  (elapsed {time.time()-t0:.2f}s)")

    # Verify correlated BlockLDLQ improves over RTN on synthetic correlated H
    X = torch.randn((512, 1024), device=dev)
    X[:, :16] *= 5.0
    H = (X.T @ X) / 512.0
    Wm = torch.randn((32, 1024), device=dev) * 0.05
    _, _, dq_rtn = quantize_matrix_fnt_ldlq(Wm, None, "fnt_i8_4mpy", 6, fwht_size=64, sign_mode="none")
    _, _, dq_ldlq = quantize_matrix_fnt_ldlq(Wm, H, "fnt_i8_4mpy", 6, fwht_size=64, sign_mode="none", damp=0.30, damp_form="median")
    print(f"  [BlockLDLQ k=6 K=1024] RTN={quad_hsqnr_db(Wm, dq_rtn, H):.2f} dB -> LDLQ+globalH={quad_hsqnr_db(Wm, dq_ldlq, H):.2f} dB")
    assert quad_hsqnr_db(Wm, dq_ldlq, H) > quad_hsqnr_db(Wm, dq_rtn, H)

    # C11 bit-exact decode parity
    gcc = next((c for c in (gcc_exe, os.environ.get("CC"), shutil.which("gcc"), shutil.which("clang")) if c and os.path.exists(c)), None)
    if gcc:
        verify_c11_parity(gcc)
    else:
        print("[SKIP] gcc not found; skipping C11 parity check.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--n-scales", type=int, default=1)
    ap.add_argument("--gcc", default=os.environ.get("CC", ""))
    a = ap.parse_args()
    run_selftest(gcc_exe=a.gcc, n_scales=a.n_scales)
