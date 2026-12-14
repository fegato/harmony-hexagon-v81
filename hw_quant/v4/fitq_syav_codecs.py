#!/usr/bin/env python3
"""fitq_syav_codecs.py — Clean-room Apache-2.0 reference & GPU batched BlockLDLQ /
tail-biting beam-Viterbi encoder for Harmony Quant v4 FITQ direct-INT8 trellis codecs.

Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
Apache-2.0 / CC-BY-4.0 (FORMAT.md §6.2, §6.3, §9.3 & Issue #1 signed-i8 identity),
with closed-form post-LDLQ optimal per-row scale refit (after MiaAI-Lab/exl3-fast-quant, MIT).

Zero GPL/AGPL/LGPL/OOML/CC-BY-NC code. Supports:
  - `t2`   : SyAv, kS=8  (byte-aligned), L=32, 64 B / 16x16 tile (2.000 bpw payload)
  - `t2p5` : SyAv, kS=10,                L=32, 80 B / 16x16 tile (2.500 bpw payload)
  - `t3`   : SyAv, kS=12,                L=32, 96 B / 16x16 tile (3.000 bpw payload)
  - `t4`   : Q3 split-trellis, kS=8c+8f, L=32, 128 B / 16x16 tile (4.000 bpw payload, q in [0..57])
  - Exact HVX TILE32 lockstep packing (`u32[W][32]` across 32 tiles -> scalar SYA_K[t&3] via vmpyi!)
  - Two-sided & right-only FWHT (`B in {64, 128, 256, 512, 2048}`) w/ per-expert `out_signs`
    (NEVER share `out_signs` across routed `down_proj` per FITQ Issue #1 +2.24% KL regression!)
  - Single-pass FP64 reverse BlockLDLQ (`block_size=16`) + optional two-sided `H_out` diag weighting
    + in-place blended expert Hessian (FITQ PR #10) + closed-form `post_ldlq_sv` row-scale refit!

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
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

# Normative FITQ 1.0 constants (FORMAT.md §6.2, §6.3)
SYA_K_U32 = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
Q3_K0_U32 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
Q3_K1_U32 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

SYAV_C256 = 32347
SYAV_CENTRE = SYAV_C256 / 256.0       # 126.35546875
SYAV_S8_BIAS = 32768 - SYAV_C256      # +421
T4_C256 = 7296
T4_CENTRE = T4_C256 / 256.0           # 28.5

CODE_SPECS: Dict[str, dict] = {
    "t2":   {"id": 0, "family": "syav", "kS": 8,  "n_coarse": 16, "n_words": 16, "bpw": 2.0,
             "c256": SYAV_C256, "centre": SYAV_CENTRE, "unit": 0.020539},
    "t2p5": {"id": 1, "family": "syav", "kS": 10, "n_coarse": 20, "n_words": 20, "bpw": 2.5,
             "c256": SYAV_C256, "centre": SYAV_CENTRE, "unit": 0.020539},
    "t3":   {"id": 2, "family": "syav", "kS": 12, "n_coarse": 24, "n_words": 24, "bpw": 3.0,
             "c256": SYAV_C256, "centre": SYAV_CENTRE, "unit": 0.020900},
    "t4":   {"id": 3, "family": "q3",   "kS": 8,  "n_coarse": 16, "n_words": 32, "bpw": 4.0,
             "c256": T4_C256,   "centre": T4_CENTRE,   "unit": 0.120199},
}

MASK32 = 0xFFFFFFFF
_H_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def overhead_bpw(out_rows: int, in_cols: int, shared_in_signs: bool = True, include_out_signs: bool = True) -> float:
    """Exact FITQ per-matrix metadata overhead in bpw (FP16 s_row + 1b out_signs [+ 1b in_signs])."""
    bits = out_rows * 16.0
    if include_out_signs:
        bits += out_rows * 1.0
    if not shared_in_signs:
        bits += in_cols * 1.0
    return bits / float(out_rows * in_cols)


# =============================================================================
# 1. Exact Mod-2^32 Step Hash & MSB-First Circular Tile Packing (NumPy + Torch)
# =============================================================================

def syav_step_np(x_u32: np.ndarray, step_t: int) -> np.ndarray:
    """Map uint32 state array -> packed uint32 containing 4 uint8 weights (little-endian lanes)."""
    k = np.uint32(SYA_K_U32[step_t & 3])
    r1 = (x_u32.astype(np.uint32) * k)
    y = r1 & np.uint32(0x87878787)
    return (y * np.uint32(0x11) + r1).astype(np.uint32)


def t4_coarse_bytes_np(x_u32: np.ndarray, step_t: int) -> np.ndarray:
    """Map uint32 state array -> uint8[..., 4] Q3 Irwin-Hall coarse values in [0..45]."""
    ph = step_t & 3
    a = x_u32.astype(np.uint32) * np.uint32(Q3_K0_U32[ph])
    b = x_u32.astype(np.uint32) * np.uint32(Q3_K1_U32[ph])
    m = np.uint32(0x0F0F0F0F)
    c = (a & m) + ((a >> np.uint32(4)) & m) + (b & m)
    return np.stack([(c >> np.uint32(8 * v)) & np.uint32(0xFF) for v in range(4)], axis=-1).astype(np.uint8)


def syav_bytes_torch(x_i64: torch.Tensor, step_t: int) -> torch.Tensor:
    """Exact mod-2^32 SyAv decode on GPU/CPU via int64 arithmetic (avoids uint32 torch ops).
    Returns uint8 tensor of shape (*x_i64.shape, 4)."""
    k = SYA_K_U32[step_t & 3]
    r1 = (x_i64 * k) & MASK32
    y = r1 & 0x87878787
    r = (r1 + y + (y << 4)) & MASK32
    return torch.stack([(r >> (8 * v)) & 0xFF for v in range(4)], dim=-1)


def q3_coarse_torch(x_i64: torch.Tensor, step_t: int) -> torch.Tensor:
    """Exact mod-2^32 Q3 coarse decode in [0..45] via int64 arithmetic. Shape (*x_i64.shape, 4)."""
    ph = step_t & 3
    a = (x_i64 * Q3_K0_U32[ph]) & MASK32
    b = (x_i64 * Q3_K1_U32[ph]) & MASK32
    c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F)
    return torch.stack([(c >> (8 * v)) & 0xFF for v in range(4)], dim=-1)


def pack_symbols_msb(syms: np.ndarray, kS: int) -> np.ndarray:
    """Pack [T, 64] integer symbols (each kS bits) into MSB-first uint32[T, 64*kS//32]."""
    T, S = syms.shape
    assert S == 64
    n_words = (64 * kS) // 32
    out = np.zeros((T, n_words), dtype=np.uint32)
    sv = syms.astype(np.uint64) & ((1 << kS) - 1)
    for t in range(64):
        b0 = t * kS
        wi = b0 >> 5
        bo = b0 & 31
        rem = 32 - bo
        if kS <= rem:
            out[:, wi] |= (sv[:, t] << (rem - kS)).astype(np.uint32)
        else:
            hi = kS - rem
            out[:, wi] |= (sv[:, t] >> hi).astype(np.uint32)
            out[:, wi + 1] |= ((sv[:, t] & ((1 << hi) - 1)) << (32 - hi)).astype(np.uint32)
    return out


def pack_t4_fine(f_codes: np.ndarray) -> np.ndarray:
    """Pack [T, 64, 4] 2-bit fine codes (0..3) into canonical upstream Morrowmake/fitq 4-lane planar
    uint32[T, 16]: f_word = (fine_words[t >> 2] >> (2 * (t & 3))) & 0x03030303u."""
    T = f_codes.shape[0]
    out = np.zeros((T, 16), dtype=np.uint32)
    fc = (f_codes.astype(np.uint32) & np.uint32(3))
    for r in range(16):
        w = np.zeros((T,), dtype=np.uint32)
        for ph in range(4):
            t = 4 * r + ph
            fw_step = fc[:, t, 0] | (fc[:, t, 1] << np.uint32(8)) | (fc[:, t, 2] << np.uint32(16)) | (fc[:, t, 3] << np.uint32(24))
            w |= fw_step << np.uint32(2 * ph)
        out[:, r] = w
    return out


def decode_tiles_u8(tile_words: np.ndarray, code: str) -> np.ndarray:
    """Reference MSB-first circular decoder: uint32[T, W] -> uint8[T, 16, 16]."""
    sp = CODE_SPECS[code]
    kS, nc = sp["kS"], sp["n_coarse"]
    total_bits = nc * 32
    T = tile_words.shape[0]
    out = np.empty((T, 64, 4), dtype=np.uint8)
    cw = tile_words[:, :nc].astype(np.uint32)
    fw = tile_words[:, 16:32].astype(np.uint32) if code == "t4" else None
    for t in range(64):
        end_b = ((t + 1) * kS) % total_bits
        start_b = (end_b - 32) % total_bits
        wi, bo = start_b >> 5, start_b & 31
        if bo == 0:
            x = cw[:, wi]
        else:
            x = (cw[:, wi] << np.uint32(bo)) | (cw[:, (wi + 1) % nc] >> np.uint32(32 - bo))
        if code == "t4":
            cb = t4_coarse_bytes_np(x, t)
            f_word = (fw[:, t >> 2] >> np.uint32(2 * (t & 3))) & np.uint32(0x03030303)
            f4 = np.stack([(f_word >> np.uint32(8 * v)) & np.uint32(0xFF) for v in range(4)], axis=-1).astype(np.uint8)
            out[:, t, :] = cb + (f4 << 2)
        else:
            pk = syav_step_np(x, t)
            for v in range(4):
                out[:, t, v] = ((pk >> np.uint32(8 * v)) & np.uint32(0xFF)).astype(np.uint8)
    return out.reshape(T, 16, 16)


def pack_tile32_hvx(tile_words: np.ndarray) -> np.ndarray:
    """Transpose [32*G, W] u32 tiles -> [G, W, 32] u32 so one 128B HVX register holds 32 lockstep tiles."""
    T, W = tile_words.shape
    assert T % 32 == 0, f"T={T} must be multiple of 32 for HVX TILE32 lockstep layout"
    return np.ascontiguousarray(tile_words.reshape(T // 32, 32, W).transpose(0, 2, 1))


# =============================================================================
# 2. Orthogonal Block/Full FWHT (`64 / 128 / 256 / 512 / 2048`) & Signs
# =============================================================================

def hadamard_matrix(B: int, device: torch.device) -> torch.Tensor:
    key = (B, str(device))
    if key not in _H_CACHE:
        assert B >= 1 and (B & (B - 1)) == 0
        H = torch.tensor([[1.0]], dtype=torch.float32)
        while H.shape[0] < B:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        _H_CACHE[key] = (H / math.sqrt(float(B))).to(device)
    return _H_CACHE[key]


def deterministic_rademacher(length: int, seed_tag: str, device: torch.device) -> torch.Tensor:
    digest = hashlib.sha256(seed_tag.encode("utf-8")).digest()
    seed_u64 = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed_u64)
    s = np.where(rng.integers(0, 2, size=length) == 0, 1.0, -1.0).astype(np.float32)
    return torch.from_numpy(s).to(device)


@torch.no_grad()
def apply_fwht_cols(X: torch.Tensor, B: int, signs: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Apply orthonormal signed block Hadamard along the last dimension: X @ diag(signs) @ H_B."""
    Y = X.float()
    if signs is not None:
        Y = Y * signs.to(Y.device, dtype=torch.float32)
    if B <= 1:
        return Y
    orig = Y.shape
    assert orig[-1] % B == 0
    return torch.matmul(Y.reshape(-1, orig[-1] // B, B), hadamard_matrix(B, Y.device)).reshape(orig)


@torch.no_grad()
def inv_fwht_cols(Y: torch.Tensor, B: int, signs: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Exact inverse of apply_fwht_cols (since H_B is symmetric orthogonal and diag(signs)^2 = I)."""
    X = Y.float()
    if B > 1:
        orig = X.shape
        X = torch.matmul(X.reshape(-1, orig[-1] // B, B), hadamard_matrix(B, X.device)).reshape(orig)
    if signs is not None:
        X = X * signs.to(X.device, dtype=torch.float32)
    return X


@torch.no_grad()
def rotate_gram_cols(H: torch.Tensor, B: int, signs: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Rotate PSD Gram H [K, K] into the apply_fwht_cols basis: H_rot = R^T H R."""
    Hr = apply_fwht_cols(H.float(), B, signs)
    return apply_fwht_cols(Hr.T.contiguous(), B, signs).T.contiguous()


def blend_expert_hessian_inplace(
    H_exp: torch.Tensor,
    H_pool: torch.Tensor,
    alpha: float,
    eps: float = 1e-4,
) -> torch.Tensor:
    """FITQ PR #10 in-place trace-normalized expert Hessian shrinkage (modifies H_exp in-place)."""
    tr_e = float(torch.diagonal(H_exp).clamp(min=0.0).mean().item())
    tr_p = float(torch.diagonal(H_pool).clamp(min=0.0).mean().item())
    if tr_e <= 1e-12 or alpha <= 0.0:
        H_exp.copy_(H_pool)
        return H_exp
    scale = (tr_p / tr_e) if tr_p > 1e-12 else 1.0
    H_exp.mul_(alpha * scale).add_(H_pool, alpha=(1.0 - alpha + eps))
    return H_exp


def prepare_block_ldlq_fp64(
    H: torch.Tensor,
    damp: float = 0.01,
    damp_form: str = "mean",
    block_size: int = 16,
) -> torch.Tensor:
    """Single-pass FP64 block Cholesky feedback F [K, K] for right-to-left BlockLDLQ (tile col=16).
    Minimizes (Q - W) H (Q - W)^T via W_eff_b = W_b + sum_{j>b} (W_j - Q_j) @ F[j, b]."""
    K = H.shape[0]
    assert K % block_size == 0
    Hf = H.to(dtype=torch.float64, device=H.device).clone()
    Hf = 0.5 * (Hf + Hf.T)
    d = torch.diagonal(Hf)
    dead = d <= 0.0
    if dead.any():
        Hf[dead, dead] = 1.0
        d = torch.diagonal(Hf)
    if damp_form == "median":
        ref = torch.median(d[~dead] if (~dead).any() else d).clamp(min=1e-12)
    else:
        ref = d.mean().clamp(min=1e-12)
    lam = float(damp) * ref
    idx = torch.arange(K, device=Hf.device)
    L = None
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0, 1000.0):
        Ht = Hf.clone()
        Ht[idx, idx] += mult * lam
        try:
            L = torch.linalg.cholesky(Ht)  # H = L L^T (lower triangular)
            break
        except RuntimeError:
            continue
    if L is None:
        return torch.zeros((K, K), dtype=torch.float32, device=H.device)
    # Block-unit-lower factorization: for column block b, F[b+1:, b] = L[b+1:, b] @ L[b, b]^{-1}
    F = torch.zeros((K, K), dtype=torch.float64, device=H.device)
    nb = K // block_size
    for b in range(nb - 1):
        c0, c1 = b * block_size, (b + 1) * block_size
        Lbb = L[c0:c1, c0:c1]
        F[c1:, c0:c1] = torch.linalg.solve_triangular(Lbb, L[c1:, c0:c1], upper=False, left=False)
    return F.to(dtype=torch.float32)


# =============================================================================
# 3. Exact Tail-Biting Beam-Viterbi Tile Encoder (Vectorized PyTorch GPU/CPU)
# =============================================================================

@torch.no_grad()
def _codebook_std(code: str, n_samples: int = 131072) -> float:
    rng = np.random.default_rng(20261209)
    x = rng.integers(0, 1 << 32, size=n_samples, dtype=np.uint64).astype(np.uint32)
    if code == "t4":
        cb = t4_coarse_bytes_np(x, 0).astype(np.float32)
        # Include uniform 2-bit fine span {0, 4, 8, 12} variance = 20.0
        return float(math.sqrt(float(np.var(cb)) + 20.0))
    pk = syav_step_np(x, 0)
    vals = np.stack([(pk >> np.uint32(8 * v)) & np.uint32(0xFF) for v in range(4)], axis=-1).astype(np.float32)
    return float(vals.std())


def _closure_spec(kS: int, step_t: int) -> Tuple[int, int, int]:
    """Return (n_free_hi, n_fixed_lo, s0_shift) enforcing bits [64*kS-32 .. 64*kS-1] == s0."""
    B = 64 * kS
    b0 = step_t * kS
    b1 = b0 + kS
    tail0 = B - 32
    if b1 <= tail0:
        return kS, 0, 0
    ov_start = max(b0, tail0)
    n_fixed = b1 - ov_start
    n_free = kS - n_fixed
    s0_shift = B - b1
    return n_free, n_fixed, s0_shift


@torch.no_grad()
def _beam_pass(
    targets: torch.Tensor,   # [T, 64, 4] normalized zero-mean float32 in raw (q - centre) units
    row_w: torch.Tensor,     # [T, 64] float32 non-negative per-step H_out weights
    code: str,
    beam: int,
    init_state: torch.Tensor,  # [T] int64 in [0, 2^32)
    pin_seam: bool,
    start_step: int,
    n_steps: int,
    branch_cap: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Run vectorized beam-Viterbi over [T] 16x16 tiles.
    Returns (best_end_state [T], best_cost [T], syms [T,64] or None, fine [T,64,4] or None)."""
    sp = CODE_SPECS[code]
    kS = sp["kS"]
    is_t4 = (code == "t4")
    centre = sp["centre"]
    T = targets.shape[0]
    dev = targets.device
    n_branch_full = 1 << kS

    states = init_state[:, None].clone()  # [T, 1]
    costs = torch.zeros((T, 1), dtype=torch.float32, device=dev)
    bp_prev = torch.empty((n_steps, T, beam), dtype=torch.int16, device=dev) if pin_seam else None
    bp_sym = torch.empty((n_steps, T, beam), dtype=torch.int16, device=dev) if pin_seam else None
    t_idx = torch.arange(T, device=dev)[:, None]

    # Un-aliased coprime Weyl permutation when branch_cap < 2^kS (avoids mod-256 lane-0 coset aliasing
    # from odd SYA_K multipliers on t2p5/t3 when running low-VRAM/CPU sweeps).
    use_sub = (n_branch_full > branch_cap)
    if use_sub:
        idx = torch.arange(branch_cap, dtype=torch.int64, device=dev)
        base_cands = (idx * 613) & (n_branch_full - 1)
    else:
        base_cands = torch.arange(n_branch_full, dtype=torch.int64, device=dev)

    for si in range(n_steps):
        t = (start_step + si) % 64
        n_free, n_fixed, s0_shift = _closure_spec(kS, t) if pin_seam else (kS, 0, 0)
        cur_b = states.shape[1]
        if n_fixed == 0:
            c_vec = (base_cands + (si * branch_cap * 613)) & (n_branch_full - 1) if use_sub else base_cands
            cand_states = ((states[:, :, None] << kS) | c_vec[None, None, :]) & MASK32
            cand_syms = c_vec[None, None, :].expand(T, cur_b, c_vec.numel())
        else:
            fix_mask = (1 << n_fixed) - 1
            fix_val = (init_state >> s0_shift) & fix_mask  # [T]
            nf_tot = 1 << n_free
            if nf_tot <= branch_cap:
                hi_vec = torch.arange(nf_tot, dtype=torch.int64, device=dev)
            else:
                hi_vec = torch.linspace(0, nf_tot - 1, branch_cap, device=dev).long()
            cand_syms = (hi_vec[None, :] << n_fixed) | fix_val[:, None]  # [T, M]
            cand_syms = cand_syms[:, None, :].expand(T, cur_b, hi_vec.numel())
            cand_states = ((states[:, :, None] << kS) | cand_syms) & MASK32

        M = cand_states.shape[2]
        flat_s = cand_states.reshape(T * cur_b * M)
        tgt = targets[:, t, :]  # [T, 4]
        if is_t4:
            cb = q3_coarse_torch(flat_s, t).reshape(T, cur_b, M, 4).float()
            # Closed-form optimal 2-bit fine offset f in {0, 1, 2, 3} -> +4*f
            raw_t = tgt[:, None, None, :] + centre
            f_opt = torch.round((raw_t - cb) * 0.25).clamp_(0.0, 3.0)
            diff = (cb + 4.0 * f_opt) - raw_t
        else:
            qb = syav_bytes_torch(flat_s, t).reshape(T, cur_b, M, 4).float()
            diff = (qb - centre) - tgt[:, None, None, :]
        step_err = (diff * diff).sum(dim=-1) * row_w[:, t, None, None]  # [T, cur_b, M]
        tot_cost = (costs[:, :, None] + step_err).reshape(T, cur_b * M)

        rank_cost = tot_cost
        if pin_seam and n_free > 0 and si + 1 < n_steps and _closure_spec(kS, (t + 1) % 64)[0] == 0:
            # Exact forced-tail lookahead: evaluate all surviving cur_b*M candidates through the
            # deterministic circular closure steps so row 15 does not suffer blind beam truncation.
            st_f = flat_s
            extra = torch.zeros_like(tot_cost)
            rw_exp = None
            for fi in range(si + 1, n_steps):
                ft = (start_step + fi) % 64
                _, fn_fix, fs_sh = _closure_spec(kS, ft)
                fval = ((init_state >> fs_sh) & ((1 << fn_fix) - 1))[:, None].expand(T, cur_b * M).reshape(-1)
                st_f = ((st_f << kS) | fval) & MASK32
                ftgt = targets[:, ft, :][:, None, :].expand(T, cur_b * M, 4).reshape(-1, 4)
                if is_t4:
                    fcb = q3_coarse_torch(st_f, ft).float()
                    fraw = ftgt + centre
                    ffine = torch.round((fraw - fcb) * 0.25).clamp_(0.0, 3.0)
                    fdiff = (fcb + 4.0 * ffine) - fraw
                else:
                    fqb = syav_bytes_torch(st_f, ft).float()
                    fdiff = (fqb - centre) - ftgt
                rw_exp = row_w[:, ft, None].expand(T, cur_b * M)
                extra = extra + fdiff.pow(2).sum(dim=-1).reshape(T, cur_b * M) * rw_exp
            rank_cost = tot_cost + extra

        k_keep = min(beam, cur_b * M)
        _, top_i = torch.topk(rank_cost, k=k_keep, dim=1, largest=False, sorted=True)
        top_c = tot_cost.gather(1, top_i)
        prev_b = (top_i // M)
        sel_m = (top_i % M)
        sel_s = cand_states[t_idx, prev_b, sel_m]
        sel_sym = cand_syms[t_idx, prev_b, sel_m]

        # Re-center running DP cost to preserve FP32 precision across 64 steps
        costs = top_c - top_c[:, :1]
        states = sel_s
        if pin_seam:
            bp_prev[si, :, :k_keep] = prev_b.to(torch.int16)
            bp_sym[si, :, :k_keep] = sel_sym.to(torch.int16)

    if not pin_seam:
        return states[:, 0], costs[:, 0], None, None

    # Backtrack winning pinned beam index 0 (guaranteed circular closure s_after_63 == init_state!)
    syms = torch.empty((T, 64), dtype=torch.int64, device=dev)
    bi = torch.zeros(T, dtype=torch.int64, device=dev)
    ar = torch.arange(T, device=dev)
    for si in range(63, -1, -1):
        syms[:, si] = bp_sym[si, ar, bi].to(torch.int64)
        bi = bp_prev[si, ar, bi].to(torch.int64)

    fine = None
    if is_t4:
        fine = torch.empty((T, 64, 4), dtype=torch.uint8, device=dev)
        st = init_state.clone()
        for t in range(64):
            st = ((st << kS) | syms[:, t]) & MASK32
            cb = q3_coarse_torch(st, t).float()
            f_opt = torch.round((targets[:, t, :] + centre - cb) * 0.25).clamp_(0.0, 3.0).to(torch.uint8)
            fine[:, t, :] = f_opt
    return states[:, 0], costs[:, 0], syms, fine


@torch.no_grad()
def encode_tiles_fitq(
    tiles: torch.Tensor,      # [T, 16, 16] float32 unscaled target block
    s_row: torch.Tensor,      # [T, 16] float32 per-row scale (maps unitless q - centre -> weight)
    code: str,
    *,
    row_w: Optional[torch.Tensor] = None,  # [T, 16] optional two-sided H_out weights
    beam: int = 32,
    warm_steps: int = 16,
    branch_cap: int = 256,
    tile_chunk: int = 64,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Encode [T, 16, 16] tiles into packed uint32[T, W] and exact float32 dequantized [T, 16, 16]."""
    sp = CODE_SPECS[code]
    kS, W_tot, centre = sp["kS"], sp["n_words"], sp["centre"]
    T = tiles.shape[0]
    dev = tiles.device
    inv_s = 1.0 / s_row.clamp(min=1e-12)
    tgt_all = (tiles * inv_s[:, :, None]).reshape(T, 64, 4)
    if row_w is None:
        rw_all = torch.ones((T, 64), dtype=torch.float32, device=dev)
    else:
        rw_all = row_w[:, :, None].expand(T, 16, 4).reshape(T, 64).contiguous()

    words_out = np.empty((T, W_tot), dtype=np.uint32)
    dq_out = torch.empty((T, 16, 16), dtype=torch.float32, device=dev)

    for c0 in range(0, T, tile_chunk):
        c1 = min(T, c0 + tile_chunk)
        tc = tgt_all[c0:c1]
        rc = rw_all[c0:c1]
        n = c1 - c0
        seed0 = torch.zeros(n, dtype=torch.int64, device=dev)
        if warm_steps > 0:
            s0, _, _, _ = _beam_pass(tc, rc, code, max(8, beam // 2), seed0, False, 64 - warm_steps, warm_steps, branch_cap)
        else:
            s0 = seed0
        s_end, _, syms_t, fine_t = _beam_pass(tc, rc, code, beam, s0, True, 0, 64, branch_cap)
        assert torch.equal(s_end, s0), f"Tail-biting seam closure failed on {code}!"
        cw = pack_symbols_msb(syms_t.cpu().numpy(), kS)
        if code == "t4":
            fw = pack_t4_fine(fine_t.cpu().numpy())
            tw = np.concatenate([cw, fw], axis=1)
        else:
            tw = cw
        words_out[c0:c1] = tw
        u8 = torch.from_numpy(decode_tiles_u8(tw, code)).to(dev, dtype=torch.float32)
        dq_out[c0:c1] = (u8 - centre) * s_row[c0:c1, :, None]
    return words_out, dq_out


@torch.no_grad()
def fitq_quantize_matrix_ldlq(
    W: torch.Tensor,
    H_in: Optional[torch.Tensor],
    code: str,
    *,
    rot_in: int = 512,
    rot_out: int = 128,
    in_signs: Optional[torch.Tensor] = None,
    out_signs: Optional[torch.Tensor] = None,
    h_out_diag: Optional[torch.Tensor] = None,
    damp: float = 0.01,
    damp_form: str = "mean",
    beam: int = 32,
    warm_steps: int = 16,
    branch_cap: int = 256,
    scale_mult: float = 1.0,
    post_ldlq_sv: bool = True,
    seed_tag: str = "fitq_v4",
    tile_chunk: int = 64,
) -> dict:
    """Quantize W [N, K] (16-divisible) using two-sided or right-only FWHT + FP64 reverse
    BlockLDLQ (block=16) + FITQ SyAv/Q3 tail-biting trellis + single FP16 s_row + post_ldlq_sv."""
    dev = W.device
    N, K = W.shape
    assert N % 16 == 0 and K % 16 == 0
    if in_signs is None:
        in_signs = deterministic_rademacher(K, f"{seed_tag}:in:{K}", dev)
    if out_signs is None and rot_out > 1:
        out_signs = deterministic_rademacher(N, f"{seed_tag}:out:{N}", dev)

    # Rotate W_rot = R_out @ W @ R_in^T (right-only when rot_out <= 1)
    Wr = apply_fwht_cols(W.float(), rot_in, in_signs)
    if rot_out > 1:
        Wr = apply_fwht_cols(Wr.T.contiguous(), rot_out, out_signs).T.contiguous()
    Hr = rotate_gram_cols(H_in.to(dev), rot_in, in_signs) if H_in is not None else None
    F = prepare_block_ldlq_fp64(Hr, damp=damp, damp_form=damp_form, block_size=16) if Hr is not None else None

    if h_out_diag is not None:
        hw = h_out_diag.to(dev, dtype=torch.float32).clamp(min=1e-6)
        if rot_out > 1:
            # Propagate diagonal output sensitivity through orthogonal block Hadamard (block mean)
            hw = hw.reshape(N // rot_out, rot_out).mean(dim=1, keepdim=True).expand(N // rot_out, rot_out).reshape(N)
        hw = hw / hw.mean().clamp(min=1e-12)
    else:
        hw = torch.ones(N, dtype=torch.float32, device=dev)

    row_rms = Wr.pow(2).mean(dim=1).sqrt().clamp(min=1e-12)
    s_row_init = row_rms * float(CODE_SPECS[code]["unit"]) * float(scale_mult)
    s_row_f16 = s_row_init.clamp(min=1e-7, max=65504.0).to(torch.float16)
    s_row = s_row_f16.float()

    nt_r, nt_c = N // 16, K // 16
    W_tot = CODE_SPECS[code]["n_words"]
    all_words = np.empty((nt_r, nt_c, W_tot), dtype=np.uint32)
    W_work = Wr.clone()
    Q_rot = torch.empty_like(Wr)
    for bc in range(nt_c - 1, -1, -1):
        c0, c1 = bc * 16, (bc + 1) * 16
        blk = W_work[:, c0:c1].reshape(nt_r, 16, 16)
        sr = s_row.reshape(nt_r, 16)
        rw = hw.reshape(nt_r, 16)
        tw, dq_b = encode_tiles_fitq(
            blk, sr, code, row_w=rw, beam=beam, warm_steps=warm_steps,
            branch_cap=branch_cap, tile_chunk=tile_chunk,
        )
        all_words[:, bc, :] = tw
        dq_2d = dq_b.reshape(N, 16)
        Q_rot[:, c0:c1] = dq_2d
        if F is not None and bc > 0:
            err = Wr[:, c0:c1] - dq_2d
            W_work[:, :c0].addmm_(err, F[c0:c1, :c0])

    # Closed-form post_ldlq_sv per-row H_in-optimal scale refit (0 extra bytes / 0 runtime ops!)
    if post_ldlq_sv:
        U_rot = Q_rot / s_row[:, None].clamp(min=1e-12)
        if Hr is not None:
            UH = U_rot @ Hr.float()
            num = (Wr * UH).sum(dim=1)
            den = (U_rot * UH).sum(dim=1).clamp(min=1e-12)
        else:
            num = (Wr * U_rot).sum(dim=1)
            den = (U_rot * U_rot).sum(dim=1).clamp(min=1e-12)
        s_opt_f16 = (num / den).clamp(min=1e-7, max=65504.0).to(torch.float16)
        s_opt = s_opt_f16.float()
        Q_try = U_rot * s_opt[:, None]
        if Hr is not None:
            e_old = ((Wr - Q_rot) * ((Wr - Q_rot) @ Hr.float())).sum(dim=1)
            e_new = ((Wr - Q_try) * ((Wr - Q_try) @ Hr.float())).sum(dim=1)
        else:
            e_old = (Wr - Q_rot).pow(2).sum(dim=1)
            e_new = (Wr - Q_try).pow(2).sum(dim=1)
        keep = e_new < e_old
        s_row_f16 = torch.where(keep, s_opt_f16, s_row_f16)
        Q_rot = torch.where(keep[:, None], Q_try, Q_rot)

    W_dq = Q_rot
    if rot_out > 1:
        W_dq = inv_fwht_cols(W_dq.T.contiguous(), rot_out, out_signs).T.contiguous()
    W_dq = inv_fwht_cols(W_dq, rot_in, in_signs)
    return {
        "code": code,
        "shape": (N, K),
        "rot_in": rot_in,
        "rot_out": rot_out,
        "tile_words": all_words,               # [N//16, K//16, W] uint32
        "s_row_f16": s_row_f16.cpu().numpy(),  # [N] float16 (0 G32 scales!)
        "W_dq": W_dq,
    }


@torch.no_grad()
def h_sqnr_db(W: torch.Tensor, W_dq: torch.Tensor, H_in: Optional[torch.Tensor],
              h_out_diag: Optional[torch.Tensor] = None) -> float:
    """Weighted proxy SQNR in dB (supports H_in and two-sided diag(H_out) * H_in)."""
    Wf = W.float()
    Ef = Wf - W_dq.float()
    if H_in is not None:
        Hf = H_in.to(Wf.device, dtype=torch.float32)
        sig_r = (Wf * (Wf @ Hf)).sum(dim=1).clamp(min=0.0)
        err_r = (Ef * (Ef @ Hf)).sum(dim=1).clamp(min=0.0)
    else:
        sig_r = Wf.pow(2).sum(dim=1)
        err_r = Ef.pow(2).sum(dim=1)
    if h_out_diag is not None:
        ho = h_out_diag.to(Wf.device, dtype=torch.float32).clamp(min=0.0)
        sig, err = float((sig_r * ho).sum().item()), float((err_r * ho).sum().item())
    else:
        sig, err = float(sig_r.sum().item()), float(err_r.sum().item())
    return 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))


# =============================================================================
# 4. Self-Test: Bit-Exact Python <-> ISO C11 `fitq_ref.h` Parity & Unit Check
#    (Synthetic inputs strictly for parity & shape verification — NOT perf claims!)
# =============================================================================

_C_HARNESS = r"""
#include <stdint.h>
#include <stddef.h>
#include "fitq_ref.h"

int check_tiles(const uint32_t *words, const uint32_t *tile32, int n_tiles, int code_id,
                uint8_t *out_u8, int8_t *out_s8, int *hvx_mism, int *t32_mism) {
    uint32_t nw = fitq_tile_words(code_id);
    *hvx_mism = 0;
    *t32_mism = 0;
    for (int i = 0; i < n_tiles; ++i) {
        if (fitq_decode_tile_16x16(words + (size_t)i * nw, code_id,
                                   out_u8 + (size_t)i * 256u, out_s8 + (size_t)i * 256u) != 0) {
            return -1;
        }
        if (code_id != FITQ_CODE_T4) {
            uint32_t kS = fitq_ks_coarse(code_id);
            uint32_t nc = (64u * kS) / 32u;
            for (uint32_t t = 0; t < 64u; ++t) {
                uint32_t x = fitq_read_win32_msb(words + (size_t)i * nw, nc, t, kS);
                if (fitq_syav_step_u32(x, t) != fitq_syav_step_hvx_u32(x, t)) {
                    (*hvx_mism)++;
                }
            }
        }
        if (tile32 && (n_tiles % 32 == 0)) {
            uint8_t u_chk[256];
            int8_t s_chk[256];
            int grp = i / 32;
            uint32_t lane = (uint32_t)(i % 32);
            fitq_decode_tile32_lane(tile32 + (size_t)grp * nw * 32u, lane, code_id, u_chk, s_chk);
            for (int j = 0; j < 256; ++j) {
                if (u_chk[j] != out_u8[(size_t)i * 256u + (size_t)j] ||
                    s_chk[j] != out_s8[(size_t)i * 256u + (size_t)j]) {
                    (*t32_mism)++;
                }
            }
        }
    }
    return 0;
}

int check_dots(const uint8_t *q_u8, const int8_t *a_s8, int n_rows, int K, int code_id, int *mism) {
    *mism = 0;
    for (int r = 0; r < n_rows; ++r) {
        int64_t s8_chk = 0;
        int64_t u8_res = fitq_dot_row_exact_i64(q_u8 + (size_t)r * (size_t)K, a_s8, (size_t)K, code_id, &s8_chk);
        if (u8_res != s8_chk) (*mism)++;
    }
    return 0;
}
"""


def _find_gcc() -> str:
    for cand in (os.environ.get("CC"), shutil.which("gcc"), shutil.which("clang")):
        if cand and os.path.exists(cand):
            return cand
    raise RuntimeError("No C11 compiler (gcc/clang) found for fitq_ref.h parity test!")


def run_selftest() -> int:
    print("=== Harmony Quant v4 FITQ SyAv/Q3 Exact Int8 Parity & Unit Self-Test ===")
    print("  (Synthetic random tiles/matrices used strictly for bit-exact parity & shape verification.)")
    this_dir = Path(__file__).resolve().parent
    gcc = _find_gcc()
    ext = ".dll" if os.name == "nt" else ".so"
    rng = np.random.default_rng(20261209)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        c_path = Path(td) / "harness.c"
        so_path = Path(td) / f"harness{ext}"
        c_path.write_text(_C_HARNESS, encoding="utf-8")
        cmd = [gcc, "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-shared",
               f"-I{this_dir}", str(c_path), "-o", str(so_path)]
        if os.name != "nt":
            cmd.insert(1, "-fPIC")
        subprocess.run(cmd, check=True)
        lib = ctypes.CDLL(str(so_path))
        lib.check_tiles.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        lib.check_dots.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ]

        # 1. Exact Python <-> C11 decode parity + HVX shift-add equivalence + TILE32 transpose + u8/s8 dot identity
        n_tiles = 64  # 64 x 256 = 16,384 weights per codec
        a_s8 = np.ascontiguousarray(rng.integers(-127, 128, size=512, dtype=np.int8))
        for cname, sp in CODE_SPECS.items():
            t0 = time.perf_counter()
            tw = np.ascontiguousarray(rng.integers(0, 1 << 32, size=(n_tiles, sp["n_words"]), dtype=np.uint64).astype(np.uint32))
            t32 = pack_tile32_hvx(tw)
            py_u8 = decode_tiles_u8(tw, cname)
            c_u8 = np.empty_like(py_u8)
            c_s8 = np.empty((n_tiles, 16, 16), dtype=np.int8)
            hvx_m, t32_m, dot_m = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
            rc = lib.check_tiles(tw.ctypes.data, t32.ctypes.data, n_tiles, sp["id"],
                                 c_u8.ctypes.data, c_s8.ctypes.data, ctypes.byref(hvx_m), ctypes.byref(t32_m))
            assert rc == 0 and hvx_m.value == 0 and t32_m.value == 0
            max_abs = int(np.max(np.abs(py_u8.astype(np.int32) - c_u8.astype(np.int32))))
            assert max_abs == 0, f"{cname}: max_abs={max_abs}"
            if cname == "t4":
                assert int(py_u8.max()) <= 57 and np.array_equal(c_s8, py_u8.astype(np.int8))
            else:
                assert np.array_equal(c_s8, (py_u8 ^ np.uint8(0x80)).astype(np.int8))
            q_flat = np.ascontiguousarray(c_u8.reshape(-1, 512))
            lib.check_dots(q_flat.ctypes.data, a_s8.ctypes.data, q_flat.shape[0], 512, sp["id"], ctypes.byref(dot_m))
            assert dot_m.value == 0, f"{cname}: u8 vs s8 dot mismatch={dot_m.value}"
            # Verify Torch mod-2^32 step matches NumPy bit-for-bit
            x_np = tw[:8, 0]
            if cname != "t4":
                tb = syav_bytes_torch(torch.from_numpy(x_np.astype(np.int64)), 3).numpy().astype(np.uint8)
                nb_pk = syav_step_np(x_np, 3)
                nb = np.stack([(nb_pk >> np.uint32(8 * v)) & np.uint32(0xFF) for v in range(4)], axis=-1).astype(np.uint8)
                assert np.array_equal(tb, nb)
            else:
                tb = q3_coarse_torch(torch.from_numpy(x_np.astype(np.int64)), 3).numpy().astype(np.uint8)
                assert np.array_equal(tb, t4_coarse_bytes_np(x_np, 3))
            dt_ms = (time.perf_counter() - t0) * 1e3
            print(f"  [PASS] {cname:4s} ({sp['bpw']:.1f}b, {sp['n_words']*4:3d} B/tile): "
                  f"max_abs=0 ({n_tiles*256}w), hvx_mism=0, tile32_mism=0, u8_vs_s8_dot_mism=0, "
                  f"mean={py_u8.mean():.2f} (ref {sp['centre']:.2f}), range=[{py_u8.min()},{py_u8.max()}] ({dt_ms:.1f} ms)")

        # 2. End-to-end encode -> C11 decode parity & FWHT invertibility + BlockLDLQ unit test
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(42)
        W = torch.randn(32, 512, device=dev) * 0.02
        # Verify FWHT-128 & FWHT-512 round-trip invertibility (< 1e-6)
        for B in (64, 128, 512):
            sg = deterministic_rademacher(512, f"rt:{B}", dev)
            err_fwht = float((inv_fwht_cols(apply_fwht_cols(W, B, sg), B, sg) - W).abs().max().item())
            assert err_fwht < 1e-6, f"FWHT-{B} inv err={err_fwht}"
        print(f"  [PASS] FWHT-{{64,128,512}} signed orthonormal round-trip max_err < 1e-6 on {dev.type}")

        # Verify tail-biting encoder output decodes bit-identically through fitq_ref.h across all 4 codes
        A = torch.randn(64, 512, device=dev)
        H = (A.T @ A) / 64.0
        for cname in ("t2", "t2p5", "t3", "t4"):
            t0 = time.perf_counter()
            res = fitq_quantize_matrix_ldlq(
                W, H, cname, rot_in=512, rot_out=32, beam=8, warm_steps=8, branch_cap=64, post_ldlq_sv=True,
            )
            tw = np.ascontiguousarray(res["tile_words"].reshape(-1, CODE_SPECS[cname]["n_words"]))
            t32 = pack_tile32_hvx(tw)
            py_u8 = decode_tiles_u8(tw, cname)
            c_u8 = np.empty_like(py_u8)
            c_s8 = np.empty_like(py_u8, dtype=np.int8)
            hm, tm = ctypes.c_int(0), ctypes.c_int(0)
            lib.check_tiles(tw.ctypes.data, t32.ctypes.data, tw.shape[0], CODE_SPECS[cname]["id"],
                            c_u8.ctypes.data, c_s8.ctypes.data, ctypes.byref(hm), ctypes.byref(tm))
            assert np.array_equal(py_u8, c_u8) and hm.value == 0 and tm.value == 0
            # Reconstruct from C11 decoded bytes and check s_row scaling matches W_dq!
            q_mat = (c_u8.reshape(2, 32, 16, 16).transpose(0, 2, 1, 3).reshape(32, 512).astype(np.float32)
                     - CODE_SPECS[cname]["centre"]) * res["s_row_f16"].astype(np.float32)[:, None]
            in_sg = deterministic_rademacher(512, "fitq_v4:in:512", dev)
            out_sg = deterministic_rademacher(32, "fitq_v4:out:32", dev)
            w_c = inv_fwht_cols(inv_fwht_cols(torch.from_numpy(q_mat).to(dev).T.contiguous(), 32, out_sg).T.contiguous(), 512, in_sg)
            rec_diff = float((w_c - res["W_dq"]).abs().max().item())
            assert rec_diff < 1e-6, f"{cname}: C11 reconstruct diff={rec_diff}"
            dt_ms = (time.perf_counter() - t0) * 1e3
            print(f"  [PASS] LDLQ+beam+C11 round-trip {cname:4s}: tiles={tw.shape[0]}, max_u8_diff=0, rec_diff={rec_diff:.2e} ({dt_ms:.0f} ms, unit test only)")

        # Verify in-place overhead helpers
        print(f"  [INFO] FITQ metadata overhead: gate/up(512x2048)={overhead_bpw(512,2048):.4f} bpw | down(2048x512)={overhead_bpw(2048,512):.4f} bpw")
        if os.name == "nt":
            import _ctypes
            _ctypes.FreeLibrary(lib._handle)
    print("[PASS] fitq_syav_codecs.py + fitq_ref.h SELFTEST PASS!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
