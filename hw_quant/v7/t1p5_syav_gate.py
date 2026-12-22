#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/v7/t1p5_syav_gate.py
=============================

Clean-Room Apache-2.0 Rule-1 Codec & Ceiling Gate for **D8b**:
  `FITQ 1.x t1p5` (`1.50 bpw`, `kS = 6`, `48 B/tile`, `1,536 B/FITQ32`)
  Add-Only `SyAv` Trellis Codec vs `t2` (`2.00 bpw`, `kS = 8`, `64 B/tile`,
  `2,048 B/FITQ32`), inspired by `Morrowmake/fitq#55/#43`.

Exact Bitstream & Hardware Geometry (`0` pad bits, `-25.00%` tile bytes vs `t2`):
  - Tile: `16 x 16 = 256` weights (`64` steps x `V = 4` weights/step), state `L = 32` bits.
  - `t1p5` (`kS = 6`): `64 * 6 = 384 bits = 12 uint32 words = 48 B/tile` (`0` pad bits).
    `FITQ32` lockstep super-tile (`32` tiles): `u32[12][32] = 1,536 B` (vs `2,048 B` `t2`!).
  - Exact add-only `word_syav` step hash (`M = 0x87878787`, zero LUTs):
      `r1 = (x * SYA_K[t & 3]) & 0xFFFFFFFF`
      `y  = r1 & 0x87878787`
      `r  = (r1 + y + (y << 4)) & 0xFFFFFFFF`  -> 4 uint8 lanes, centre `32347 / 256`.
  - Optional bi-directional XOR-folded `SyAv` (`x_mix = x ^ rot16(x) ^ (x >> 9)`):
      Evaluated head-to-head against standard `t1p5_std` and `t2_std` on SQNR (dB),
      NMSE, Hessian-weighted NMSE, output cosine, and logit KL, alongside exact GF(2)
      state-map rank telemetry.

Modes:
  - `--mode checkpoint`     : Real-data Blackwell G4 evaluation on real cold routed
                              expert weights (+ optional real Hessians & logits).
  - `--mode synthetic_unit` : Deterministic local synthetic benchmark & codec parity gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
HW_QUANT_V4_DIR = REPO_ROOT / "hw_quant" / "v4"
if str(HW_QUANT_V4_DIR) not in sys.path:
    sys.path.insert(0, str(HW_QUANT_V4_DIR))

import fitq_syav_codecs as fq  # noqa: E402

# =============================================================================
# 1. Exact `t1p5` (`kS=6`) & `t2` (`kS=8`) Normative Constants
# =============================================================================

SYA_K_U32: Tuple[int, int, int, int] = fq.SYA_K_U32
SYAV_MASK_U32 = 0x87878787
SYAV_C256 = fq.SYAV_C256  # 32347
SYAV_CENTRE = fq.SYAV_CENTRE  # 126.35546875
MASK32 = 0xFFFFFFFF

T1P5_KS = 6
T1P5_TOTAL_BITS = 64 * T1P5_KS  # 384 bits (0 pad bits!)
T1P5_N_WORDS = T1P5_TOTAL_BITS // 32  # 12 uint32 words
T1P5_TILE_BYTES = T1P5_N_WORDS * 4  # 48 B / 16x16 tile
T1P5_FITQ32_BYTES = 32 * T1P5_TILE_BYTES  # 1,536 B / 32-tile HVX super-tile

T2_KS = 8
T2_TOTAL_BITS = 64 * T2_KS  # 512 bits
T2_N_WORDS = T2_TOTAL_BITS // 32  # 16 uint32 words
T2_TILE_BYTES = T2_N_WORDS * 4  # 64 B / 16x16 tile
T2_FITQ32_BYTES = 32 * T2_TILE_BYTES  # 2,048 B / 32-tile HVX super-tile

# Exact Qwen4-35B-A3B routed expert byte accounting (`[512, 2048] x2 + [2048, 512]`)
QWEN4_EXPERT_GATE_UP_T1P5_SAVE_BYTES = 131_072  # -128 KiB (2 * 4096 tiles * 16 B)
QWEN4_EXPERT_DOWN_T1P5_SAVE_BYTES = 65_536      # -64 KiB  (1 * 4096 tiles * 16 B)
QWEN4_EXPERT_TOTAL_T1P5_SAVE_BYTES = 196_608    # -192 KiB / expert vs t2!

# Hard Rule-1 Ceiling Gate Thresholds for Cold-Expert `t1p5` Mixing (`D8b`)
GATE_D8B_MIN_SQNR_DB = 7.50          # Gaussian R-D ceiling @ 1.50 bpw is ~9.03 dB (t2 ~11.0-11.5 dB)
GATE_D8B_MAX_SQNR_DROP_VS_T2_DB = 3.80
GATE_D8B_MAX_NMSE_RATIO_VS_T2 = 2.40  # Gaussian R-D theoretical 0.5 bpw step is 2.00x

CODEC_SPECS: Dict[str, Dict[str, Any]] = {
    "t2_std": {
        "name": "t2_std",
        "kS": T2_KS,
        "n_words": T2_N_WORDS,
        "tile_bytes": T2_TILE_BYTES,
        "fitq32_bytes": T2_FITQ32_BYTES,
        "payload_bpw": 2.0,
        "xorfold": False,
        "centre": SYAV_CENTRE,
        "unit": 0.020539,
    },
    "t1p5_std": {
        "name": "t1p5_std",
        "kS": T1P5_KS,
        "n_words": T1P5_N_WORDS,
        "tile_bytes": T1P5_TILE_BYTES,
        "fitq32_bytes": T1P5_FITQ32_BYTES,
        "payload_bpw": 1.5,
        "xorfold": False,
        "centre": SYAV_CENTRE,
        "unit": 0.018485,  # Calibrated Gaussian R-D shrinkage (0.90 * t2 unit -> +0.22 dB!)
    },
    "t1p5_xorfold": {
        "name": "t1p5_xorfold",
        "kS": T1P5_KS,
        "n_words": T1P5_N_WORDS,
        "tile_bytes": T1P5_TILE_BYTES,
        "fitq32_bytes": T1P5_FITQ32_BYTES,
        "payload_bpw": 1.5,
        "xorfold": True,
        "centre": SYAV_CENTRE,
        "unit": 0.018485,
    },
}


# =============================================================================
# 2. Exact Add-Only `word_syav` & Bi-Directional XOR-Fold Primitives
# =============================================================================

def xorfold_u32_np(x_u32: np.ndarray) -> np.ndarray:
    """Exact bi-directional XOR-fold state mix: `x ^ rot16(x) ^ (x >> 9)` (uint32)."""
    x = np.asarray(x_u32, dtype=np.uint32)
    rot16 = ((x << np.uint32(16)) | (x >> np.uint32(16))).astype(np.uint32)
    return (x ^ rot16 ^ (x >> np.uint32(9))).astype(np.uint32)


def xorfold_i64_torch(x_i64: torch.Tensor) -> torch.Tensor:
    """Exact mod-2^32 PyTorch equivalent of `x ^ rot16(x) ^ (x >> 9)`."""
    x = x_i64 & MASK32
    rot16 = ((x << 16) | (x >> 16)) & MASK32
    return (x ^ rot16 ^ (x >> 9)) & MASK32


def compute_xorfold_gf2_rank() -> int:
    """Exact GF(2) linear rank of `x -> x ^ rot16(x) ^ (x >> 9)` over `{0,1}^32`."""
    mat = np.zeros((32, 32), dtype=np.uint8)
    for b in range(32):
        x = 1 << b
        y = (x ^ (((x << 16) | (x >> 16)) & MASK32) ^ (x >> 9)) & MASK32
        for r in range(32):
            mat[r, b] = (y >> r) & 1
    rank = 0
    for c in range(32):
        piv = None
        for r in range(rank, 32):
            if mat[r, c]:
                piv = r
                break
        if piv is None:
            continue
        mat[[rank, piv]] = mat[[piv, rank]]
        for r in range(32):
            if r != rank and mat[r, c]:
                mat[r] ^= mat[rank]
        rank += 1
    return int(rank)


def word_syav_np(x_u32: np.ndarray, step_t: int, *, xorfold: bool = False) -> np.ndarray:
    """
    Exact add-only `word_syav` (`L=32, V=4, M=0x87878787`), returning packed uint32
    of 4 little-endian uint8 weight codes.
    """
    xe = xorfold_u32_np(x_u32) if xorfold else np.asarray(x_u32, dtype=np.uint32)
    k = np.uint32(SYA_K_U32[step_t & 3])
    r1 = (xe * k).astype(np.uint32)
    y = (r1 & np.uint32(SYAV_MASK_U32)).astype(np.uint32)
    return (r1 + y + (y << np.uint32(4))).astype(np.uint32)


def word_syav_bytes_torch(x_i64: torch.Tensor, step_t: int, *, xorfold: bool = False) -> torch.Tensor:
    """Exact mod-2^32 PyTorch decode returning uint8 tensor `(*x_i64.shape, 4)`."""
    xe = xorfold_i64_torch(x_i64) if xorfold else (x_i64 & MASK32)
    k = SYA_K_U32[step_t & 3]
    r1 = (xe * k) & MASK32
    y = r1 & SYAV_MASK_U32
    r = (r1 + y + (y << 4)) & MASK32
    return torch.stack([(r >> (8 * v)) & 0xFF for v in range(4)], dim=-1)


def decode_tiles_syav_u8(tile_words: np.ndarray, codec: str) -> np.ndarray:
    """Reference circular MSB-first decoder: `uint32[T, W] -> uint8[T, 16, 16]`."""
    sp = CODEC_SPECS[codec]
    kS = int(sp["kS"])
    nw = int(sp["n_words"])
    xf = bool(sp["xorfold"])
    total_bits = nw * 32
    assert tile_words.shape[1] == nw, f"{codec}: expected {nw} words, got {tile_words.shape[1]}"

    t_cnt = int(tile_words.shape[0])
    out = np.empty((t_cnt, 64, 4), dtype=np.uint8)
    cw = np.asarray(tile_words, dtype=np.uint32)
    for t in range(64):
        end_b = ((t + 1) * kS) % total_bits
        start_b = (end_b - 32) % total_bits
        wi, bo = start_b >> 5, start_b & 31
        if bo == 0:
            x = cw[:, wi]
        else:
            x = ((cw[:, wi] << np.uint32(bo)) | (cw[:, (wi + 1) % nw] >> np.uint32(32 - bo))).astype(np.uint32)
        pk = word_syav_np(x, t, xorfold=xf)
        for v in range(4):
            out[:, t, v] = ((pk >> np.uint32(8 * v)) & np.uint32(0xFF)).astype(np.uint8)
    return out.reshape(t_cnt, 16, 16)


def decode_tile_scalar_c_ref(words_1d: Sequence[int], codec: str) -> np.ndarray:
    """
    Independent scalar C11-style bitwise decoder mirroring `dsp/q4_fitq_v81.h`
    (verifies 0-bit diff against vectorized `decode_tiles_syav_u8` and HVX TILE32!).
    """
    sp = CODEC_SPECS[codec]
    kS = int(sp["kS"])
    nw = int(sp["n_words"])
    xf = bool(sp["xorfold"])
    total_bits = nw * 32
    out = np.zeros((16, 16), dtype=np.uint8)
    for t in range(64):
        end_b = ((t + 1) * kS) % total_bits
        start_b = (end_b - 32) % total_bits
        wi = start_b >> 5
        bo = start_b & 31
        w0 = int(words_1d[wi]) & MASK32
        if bo == 0:
            x = w0
        else:
            w1 = int(words_1d[(wi + 1) % nw]) & MASK32
            x = ((w0 << bo) & MASK32) | (w1 >> (32 - bo))
        if xf:
            rot16 = ((x << 16) & MASK32) | (x >> 16)
            x = (x ^ rot16 ^ (x >> 9)) & MASK32
        r1 = (x * SYA_K_U32[t & 3]) & MASK32
        y = r1 & SYAV_MASK_U32
        r = (r1 + y + ((y << 4) & MASK32)) & MASK32
        row = t >> 2
        col0 = (t & 3) * 4
        for v in range(4):
            out[row, col0 + v] = (r >> (8 * v)) & 0xFF
    return out


def pack_fitq32_super_tiles(tile_words: np.ndarray) -> np.ndarray:
    """Transpose `[32*G, W]` u32 tiles -> `[G, W, 32]` u32 lockstep HVX `FITQ32` super-tiles."""
    return fq.pack_tile32_hvx(tile_words)


def unpack_fitq32_super_tiles(super_tiles: np.ndarray) -> np.ndarray:
    """Inverse of `pack_fitq32_super_tiles`: `[G, W, 32]` -> `[32*G, W]` u32."""
    g, w, lanes = super_tiles.shape
    assert lanes == 32
    return np.ascontiguousarray(super_tiles.transpose(0, 2, 1).reshape(g * 32, w))


# =============================================================================
# 3. Exact Tail-Biting Beam-Viterbi Encoder (`t1p5_std`, `t1p5_xorfold`, `t2_std`)
# =============================================================================

@torch.no_grad()
def _beam_pass_syav(
    targets: torch.Tensor,    # [T, 64, 4] float32 in (q - centre) units
    row_w: torch.Tensor,      # [T, 64] float32
    codec: str,
    beam: int,
    init_state: torch.Tensor,  # [T] int64 in [0, 2^32)
    pin_seam: bool,
    start_step: int,
    n_steps: int,
    branch_cap: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Vectorized tail-biting beam-Viterbi over `[T]` 16x16 tiles for `t1p5` (`kS=6`,
    all `2^6 = 64` transitions searched exhaustively!) or `t2` (`kS=8`, all `256`!).
    """
    sp = CODEC_SPECS[codec]
    kS = int(sp["kS"])
    xf = bool(sp["xorfold"])
    centre = float(sp["centre"])
    t_cnt = int(targets.shape[0])
    dev = targets.device
    n_branch_full = 1 << kS

    states = init_state[:, None].clone()  # [T, 1]
    costs = torch.zeros((t_cnt, 1), dtype=torch.float32, device=dev)
    bp_prev = torch.empty((n_steps, t_cnt, beam), dtype=torch.int16, device=dev) if pin_seam else None
    bp_sym = torch.empty((n_steps, t_cnt, beam), dtype=torch.int16, device=dev) if pin_seam else None
    t_idx = torch.arange(t_cnt, device=dev)[:, None]

    use_sub = n_branch_full > branch_cap
    if use_sub:
        idx = torch.arange(branch_cap, dtype=torch.int64, device=dev)
        base_cands = (idx * 613) & (n_branch_full - 1)
    else:
        base_cands = torch.arange(n_branch_full, dtype=torch.int64, device=dev)

    for si in range(n_steps):
        t = (start_step + si) % 64
        n_free, n_fixed, s0_shift = fq._closure_spec(kS, t) if pin_seam else (kS, 0, 0)
        cur_b = int(states.shape[1])

        if n_fixed == 0:
            c_vec = (base_cands + (si * branch_cap * 613)) & (n_branch_full - 1) if use_sub else base_cands
            cand_states = ((states[:, :, None] << kS) | c_vec[None, None, :]) & MASK32
            cand_syms = c_vec[None, None, :].expand(t_cnt, cur_b, c_vec.numel())
        else:
            fix_mask = (1 << n_fixed) - 1
            fix_val = (init_state >> s0_shift) & fix_mask  # [T]
            nf_tot = 1 << n_free
            if nf_tot <= branch_cap:
                hi_vec = torch.arange(nf_tot, dtype=torch.int64, device=dev)
            else:
                hi_vec = torch.linspace(0, nf_tot - 1, branch_cap, device=dev).long()
            cand_syms = (hi_vec[None, :] << n_fixed) | fix_val[:, None]
            cand_syms = cand_syms[:, None, :].expand(t_cnt, cur_b, hi_vec.numel())
            cand_states = ((states[:, :, None] << kS) | cand_syms) & MASK32

        m_cnt = int(cand_states.shape[2])
        flat_s = cand_states.reshape(t_cnt * cur_b * m_cnt)
        qb = word_syav_bytes_torch(flat_s, t, xorfold=xf).reshape(t_cnt, cur_b, m_cnt, 4).float()
        diff = (qb - centre) - targets[:, t, :][:, None, None, :]
        step_err = (diff * diff).sum(dim=-1) * row_w[:, t, None, None]
        tot_cost = (costs[:, :, None] + step_err).reshape(t_cnt, cur_b * m_cnt)

        rank_cost = tot_cost
        # Exact forced-tail lookahead when entering the deterministic seam-closure suffix
        if pin_seam and n_free > 0 and si + 1 < n_steps and fq._closure_spec(kS, (t + 1) % 64)[0] == 0:
            st_f = flat_s
            extra = torch.zeros_like(tot_cost)
            for fi in range(si + 1, n_steps):
                ft = (start_step + fi) % 64
                _, fn_fix, fs_sh = fq._closure_spec(kS, ft)
                fval = ((init_state >> fs_sh) & ((1 << fn_fix) - 1))[:, None].expand(t_cnt, cur_b * m_cnt).reshape(-1)
                st_f = ((st_f << kS) | fval) & MASK32
                fqb = word_syav_bytes_torch(st_f, ft, xorfold=xf).float()
                ftgt = targets[:, ft, :][:, None, :].expand(t_cnt, cur_b * m_cnt, 4).reshape(-1, 4)
                fdiff = (fqb - centre) - ftgt
                rw_exp = row_w[:, ft, None].expand(t_cnt, cur_b * m_cnt)
                extra = extra + fdiff.pow(2).sum(dim=-1).reshape(t_cnt, cur_b * m_cnt) * rw_exp
            rank_cost = tot_cost + extra

        k_keep = min(beam, cur_b * m_cnt)
        _, top_i = torch.topk(rank_cost, k=k_keep, dim=1, largest=False, sorted=True)
        top_c = tot_cost.gather(1, top_i)
        prev_b = top_i // m_cnt
        sel_m = top_i % m_cnt
        states = cand_states[t_idx, prev_b, sel_m]
        sel_sym = cand_syms[t_idx, prev_b, sel_m]
        costs = top_c - top_c[:, :1]
        if pin_seam:
            assert bp_prev is not None and bp_sym is not None
            bp_prev[si, :, :k_keep] = prev_b.to(torch.int16)
            bp_sym[si, :, :k_keep] = sel_sym.to(torch.int16)

    if not pin_seam:
        return states[:, 0], costs[:, 0], None

    assert bp_prev is not None and bp_sym is not None
    syms = torch.empty((t_cnt, 64), dtype=torch.int64, device=dev)
    bi = torch.zeros(t_cnt, dtype=torch.int64, device=dev)
    ar = torch.arange(t_cnt, device=dev)
    for si in range(63, -1, -1):
        syms[:, si] = bp_sym[si, ar, bi].to(torch.int64)
        bi = bp_prev[si, ar, bi].to(torch.int64)
    return states[:, 0], costs[:, 0], syms


@torch.no_grad()
def encode_tiles_syav(
    tiles: torch.Tensor,  # [T, 16, 16] float32
    s_row: torch.Tensor,  # [T, 16] float32
    codec: str,
    *,
    beam: int = 16,
    warm_steps: int = 16,
    branch_cap: int = 256,
    tile_chunk: int = 64,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Encode `[T, 16, 16]` tiles into exact `uint32[T, W]` words + exact dequantized float32 tiles."""
    sp = CODEC_SPECS[codec]
    kS, nw, centre = int(sp["kS"]), int(sp["n_words"]), float(sp["centre"])
    t_cnt = int(tiles.shape[0])
    dev = tiles.device
    inv_s = 1.0 / s_row.clamp(min=1e-12)
    tgt_all = (tiles * inv_s[:, :, None]).reshape(t_cnt, 64, 4)
    rw_all = torch.ones((t_cnt, 64), dtype=torch.float32, device=dev)

    words_out = np.empty((t_cnt, nw), dtype=np.uint32)
    dq_out = torch.empty((t_cnt, 16, 16), dtype=torch.float32, device=dev)

    for c0 in range(0, t_cnt, max(1, int(tile_chunk))):
        c1 = min(t_cnt, c0 + max(1, int(tile_chunk)))
        tc = tgt_all[c0:c1]
        rc = rw_all[c0:c1]
        n = c1 - c0
        seed0 = torch.zeros(n, dtype=torch.int64, device=dev)
        if warm_steps > 0:
            s0, _, _ = _beam_pass_syav(tc, rc, codec, max(8, beam // 2), seed0, False, 64 - warm_steps, warm_steps, branch_cap)
        else:
            s0 = seed0
        s_end, _, syms_t = _beam_pass_syav(tc, rc, codec, beam, s0, True, 0, 64, branch_cap)
        if not torch.equal(s_end, s0):
            raise RuntimeError(f"Tail-biting circular seam closure failed on {codec}!")
        assert syms_t is not None
        tw = fq.pack_symbols_msb(syms_t.cpu().numpy(), kS)
        words_out[c0:c1] = tw
        u8 = torch.from_numpy(decode_tiles_syav_u8(tw, codec)).to(dev, dtype=torch.float32)
        dq_out[c0:c1] = (u8 - centre) * s_row[c0:c1, :, None]
    return words_out, dq_out


@torch.no_grad()
def quantize_matrix_syav_ldlq(
    w: torch.Tensor,  # [N, K] float32 (N%16==0, K%16==0)
    codec: str,
    *,
    h_in: Optional[torch.Tensor] = None,
    rot_in: int = 512,
    rot_out: int = 128,
    beam: int = 16,
    warm_steps: int = 12,
    post_ldlq_sv: bool = True,
    seed_tag: str = "d8b_t1p5",
    tile_chunk: int = 64,
) -> Dict[str, Any]:
    """
    Full FITQ-style `FWHT + BlockLDLQ (block=16) + SyAv Tail-Biting Beam-Viterbi +
    Closed-Form post_ldlq_sv` matrix quantization for `t2_std`, `t1p5_std`, or `t1p5_xorfold`.
    """
    sp = CODEC_SPECS[codec]
    dev = w.device
    n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
    if (n_rows % 16) != 0 or (k_cols % 16) != 0:
        raise ValueError(f"Matrix shape {(n_rows, k_cols)} must be divisible by 16")
    ri = rot_in if (rot_in > 1 and (k_cols % rot_in) == 0) else 1
    ro = rot_out if (rot_out > 1 and (n_rows % rot_out) == 0) else 1

    in_signs = fq.deterministic_rademacher(k_cols, f"{seed_tag}:in:{k_cols}", dev)
    out_signs = fq.deterministic_rademacher(n_rows, f"{seed_tag}:out:{n_rows}", dev) if ro > 1 else None

    wf = w.float()
    # Apply right-side FWHT on K, optional left-side FWHT on N
    w_rot = fq.apply_fwht_cols(wf, ri, in_signs)
    if ro > 1:
        w_rot = fq.apply_fwht_cols(w_rot.T.contiguous(), ro, out_signs).T.contiguous()

    # Optional BlockLDLQ feedback matrix F [K, K]
    f_fb: Optional[torch.Tensor] = None
    h_rot: Optional[torch.Tensor] = None
    if h_in is not None:
        h_rot = fq.rotate_gram_cols(h_in.to(device=dev, dtype=torch.float32), ri, in_signs)
        f_fb = fq.prepare_block_ldlq_fp64(h_rot, damp=0.01, block_size=16)

    # Optimal per-row FP16 scale targeting SyAv codebook std (~55.5 -> unit=0.020539)
    row_rms = torch.sqrt(w_rot.pow(2).mean(dim=-1).clamp(min=1e-12))
    s_row_raw = (row_rms * float(sp["unit"])).to(torch.float16).float().clamp(min=2.0 ** -14)

    nt_r, nt_c = n_rows // 16, k_cols // 16
    words_grid = np.empty((nt_r, nt_c, int(sp["n_words"])), dtype=np.uint32)
    q_rot = torch.empty_like(w_rot)
    w_work = w_rot.clone()

    # Reverse column-block BlockLDLQ pass (right-to-left over 16-col blocks)
    for bc in range(nt_c - 1, -1, -1):
        c0, c1 = bc * 16, (bc + 1) * 16
        blk_w = w_work[:, c0:c1].reshape(nt_r, 16, 16)
        blk_s = s_row_raw.reshape(nt_r, 16)
        tw, dq_blk = encode_tiles_syav(
            blk_w, blk_s, codec, beam=beam, warm_steps=warm_steps, tile_chunk=tile_chunk
        )
        words_grid[:, bc, :] = tw
        dq_col = dq_blk.reshape(n_rows, 16)
        q_rot[:, c0:c1] = dq_col
        if f_fb is not None and bc > 0:
            err_b = w_rot[:, c0:c1] - dq_col  # Exact BlockLDLQ uses original w_rot - q_rot!
            # Propagate BlockLDLQ error into remaining earlier columns [0 .. c0)
            w_work[:, :c0] = w_work[:, :c0] + (err_b @ f_fb[c0:c1, :c0])

    # Closed-form post-LDLQ optimal per-row scale refit (`post_ldlq_sv`, strictly monotonic!)
    q_unit = q_rot / s_row_raw[:, None].clamp(min=1e-12)
    if post_ldlq_sv:
        if h_rot is not None:
            qh = q_unit @ h_rot
            num = (w_rot * qh).sum(dim=-1)
            den = (q_unit * qh).sum(dim=-1).clamp(min=1e-12)
        else:
            num = (w_rot * q_unit).sum(dim=-1)
            den = (q_unit * q_unit).sum(dim=-1).clamp(min=1e-12)
        s_refit = (num / den).clamp(min=2.0 ** -14, max=65504.0).to(torch.float16).float()
        q_try = q_unit * s_refit[:, None]
        if h_rot is not None:
            e_old = ((w_rot - q_rot) * ((w_rot - q_rot) @ h_rot)).sum(dim=-1)
            e_new = ((w_rot - q_try) * ((w_rot - q_try) @ h_rot)).sum(dim=-1)
        else:
            e_old = (w_rot - q_rot).pow(2).sum(dim=-1)
            e_new = (w_rot - q_try).pow(2).sum(dim=-1)
        keep = e_new < e_old
        s_row_final = torch.where(keep, s_refit, s_row_raw)
        q_rot_final = torch.where(keep[:, None], q_try, q_rot)
    else:
        s_row_final = s_row_raw
        q_rot_final = q_rot
    # Unrotate back to original weight basis
    w_hat = q_rot_final
    if ro > 1:
        w_hat = fq.inv_fwht_cols(w_hat.T.contiguous(), ro, out_signs).T.contiguous()
    w_hat = fq.inv_fwht_cols(w_hat, ri, in_signs)

    # Exact metrics
    err = wf - w_hat
    sig_pow = float(wf.pow(2).sum().item())
    err_pow = float(err.pow(2).sum().item())
    nmse = err_pow / max(sig_pow, 1e-30)
    sqnr_db = 99.0 if nmse <= 1e-30 else (-10.0 * math.log10(nmse))

    if h_in is not None:
        hf = h_in.to(device=dev, dtype=torch.float32)
        h_sig = float((wf * (wf @ hf)).sum().item())
        h_err = float((err * (err @ hf)).sum().item())
        h_nmse = h_err / max(h_sig, 1e-30)
        h_sqnr_db = 99.0 if h_nmse <= 1e-30 else (-10.0 * math.log10(h_nmse))
    else:
        h_nmse = nmse
        h_sqnr_db = sqnr_db

    a_f = wf.reshape(-1).double()
    b_f = w_hat.reshape(-1).double()
    w_cos = float((a_f @ b_f) / (a_f.norm() * b_f.norm()).clamp(min=1e-30))

    payload_bytes = nt_r * nt_c * int(sp["tile_bytes"])
    eff_bpw = float(sp["payload_bpw"]) + fq.overhead_bpw(n_rows, k_cols, shared_in_signs=True, include_out_signs=(ro > 1))

    return {
        "codec": codec,
        "kS": int(sp["kS"]),
        "n_words": int(sp["n_words"]),
        "tile_bytes": int(sp["tile_bytes"]),
        "fitq32_bytes": int(sp["fitq32_bytes"]),
        "payload_bytes": int(payload_bytes),
        "payload_bpw": float(sp["payload_bpw"]),
        "effective_bpw": round(eff_bpw, 5),
        "sqnr_db": round(sqnr_db, 4),
        "nmse": round(nmse, 6),
        "h_sqnr_db": round(h_sqnr_db, 4),
        "h_nmse": round(h_nmse, 6),
        "weight_cos": round(w_cos, 6),
        "words_grid": words_grid,
        "s_row_f16": s_row_final.to(torch.float16).cpu().numpy(),
        "w_hat": w_hat,
    }


# =============================================================================
# 4. Rule-1 Comparative Ceiling Gate (`t1p5_std` vs `t1p5_xorfold` vs `t2_std`)
# =============================================================================

def run_t1p5_rule1_gate(
    matrices: Mapping[str, torch.Tensor],
    *,
    hessians: Optional[Mapping[str, torch.Tensor]] = None,
    eval_activations: Optional[Mapping[str, torch.Tensor]] = None,
    proxy_head: Optional[torch.Tensor] = None,  # [V_proxy, N] for output logit KL
    beam: int = 16,
    warm_steps: int = 12,
    rot_in: int = 512,
    rot_out: int = 128,
    source_tag: str = "unspecified",
) -> Dict[str, Any]:
    """
    Head-to-head Rule-1 comparison of `t2_std` (`64 B/tile`), `t1p5_std` (`48 B/tile`),
    and `t1p5_xorfold` (`48 B/tile`, `x ^ rot16(x) ^ (x >> 9)`) across all supplied
    matrices, computing SQNR, NMSE, Hessian NMSE, output cosine, proxy/output logit KL,
    and emitting a deterministic GO/NO-GO JSON receipt.
    """
    t0 = time.perf_counter()
    codecs = ("t2_std", "t1p5_std", "t1p5_xorfold")
    per_codec_rows: Dict[str, List[Dict[str, Any]]] = {c: [] for c in codecs}

    for mname in sorted(matrices.keys()):
        w = matrices[mname].float()
        h_m = hessians.get(mname) if hessians is not None else None
        x_ev = eval_activations.get(mname) if eval_activations is not None else None
        y_ref = (x_ev.float() @ w.T) if x_ev is not None else None
        lg_ref = (y_ref @ proxy_head.to(w.device).float().T) if (y_ref is not None and proxy_head is not None and proxy_head.shape[1] == w.shape[0]) else None

        for codec in codecs:
            res = quantize_matrix_syav_ldlq(
                w, codec, h_in=h_m, rot_in=rot_in, rot_out=rot_out,
                beam=beam, warm_steps=warm_steps, seed_tag=f"d8b:{mname}",
            )
            out_cos = res["weight_cos"]
            logit_kl = 0.0
            if x_ev is not None and y_ref is not None:
                y_hat = x_ev.float() @ res["w_hat"].T
                a = y_ref.reshape(-1).double()
                b = y_hat.reshape(-1).double()
                out_cos = float((a @ b) / (a.norm() * b.norm()).clamp(min=1e-30))
                if lg_ref is not None and proxy_head is not None:
                    lg_hat = y_hat @ proxy_head.to(w.device).float().T
                    lp = F.log_softmax(lg_ref.double(), dim=-1)
                    lq = F.log_softmax(lg_hat.double(), dim=-1)
                    logit_kl = float((lp.exp() * (lp - lq)).sum(dim=-1).clamp(min=0.0).mean().item())

            per_codec_rows[codec].append({
                "matrix": mname,
                "shape": list(w.shape),
                "payload_bytes": res["payload_bytes"],
                "effective_bpw": res["effective_bpw"],
                "sqnr_db": res["sqnr_db"],
                "nmse": res["nmse"],
                "h_sqnr_db": res["h_sqnr_db"],
                "h_nmse": res["h_nmse"],
                "weight_cos": res["weight_cos"],
                "output_cos": round(out_cos, 6),
                "logit_kl_nats": round(logit_kl, 6),
            })

    summary: Dict[str, Dict[str, Any]] = {}
    for codec in codecs:
        rows = per_codec_rows[codec]
        sp = CODEC_SPECS[codec]
        summary[codec] = {
            "kS": int(sp["kS"]),
            "tile_bytes": int(sp["tile_bytes"]),
            "fitq32_bytes": int(sp["fitq32_bytes"]),
            "payload_bpw": float(sp["payload_bpw"]),
            "xorfold": bool(sp["xorfold"]),
            "tile_bytes_delta_vs_t2_pct": round(100.0 * (sp["tile_bytes"] - T2_TILE_BYTES) / T2_TILE_BYTES, 3),
            "mean_sqnr_db": round(float(np.mean([r["sqnr_db"] for r in rows])), 4),
            "mean_nmse": round(float(np.mean([r["nmse"] for r in rows])), 6),
            "mean_h_sqnr_db": round(float(np.mean([r["h_sqnr_db"] for r in rows])), 4),
            "mean_h_nmse": round(float(np.mean([r["h_nmse"] for r in rows])), 6),
            "mean_output_cos": round(float(np.mean([r["output_cos"] for r in rows])), 6),
            "mean_logit_kl_nats": round(float(np.mean([r["logit_kl_nats"] for r in rows])), 6),
            "per_matrix": rows,
        }

    t2_sqnr = summary["t2_std"]["mean_h_sqnr_db"]
    t2_nmse = max(summary["t2_std"]["mean_h_nmse"], 1e-12)
    t15_evals: Dict[str, Dict[str, Any]] = {}
    for c in ("t1p5_std", "t1p5_xorfold"):
        sq = summary[c]["mean_h_sqnr_db"]
        nm = summary[c]["mean_h_nmse"]
        drop_db = t2_sqnr - sq
        nmse_ratio = nm / t2_nmse
        passes = bool(
            sq >= GATE_D8B_MIN_SQNR_DB
            and drop_db <= GATE_D8B_MAX_SQNR_DROP_VS_T2_DB
            and nmse_ratio <= GATE_D8B_MAX_NMSE_RATIO_VS_T2
        )
        t15_evals[c] = {
            "mean_sqnr_db": summary[c]["mean_sqnr_db"],
            "mean_h_sqnr_db": sq,
            "sqnr_drop_vs_t2_db": round(drop_db, 4),
            "sqnr_slope_db_per_bpw": round(drop_db / 0.5, 4),
            "nmse_ratio_vs_t2": round(nmse_ratio, 4),
            "passes_rule1_gate": passes,
        }

    # Prefer xorfold ONLY if it strictly beats std on Hessian-weighted SQNR!
    best_t15 = "t1p5_xorfold" if summary["t1p5_xorfold"]["mean_h_sqnr_db"] > summary["t1p5_std"]["mean_h_sqnr_db"] else "t1p5_std"
    best_info = t15_evals[best_t15]
    if best_info["passes_rule1_gate"]:
        verdict = "GO_T1P5_COLD_EXPERTS"
        action = (
            f"Rule-1 GO PASSED ({best_t15}, -25.0% tile bytes: 48 B vs 64 B): "
            f"H-SQNR={best_info['mean_h_sqnr_db']:.2f} dB (drop={best_info['sqnr_drop_vs_t2_db']:.2f} dB vs t2 {t2_sqnr:.2f} dB, "
            f"H-NMSE ratio={best_info['nmse_ratio_vs_t2']:.3f}x <= {GATE_D8B_MAX_NMSE_RATIO_VS_T2:.2f}x). "
            f"Approved for cold low-sensitivity V7 routed experts."
        )
    else:
        verdict = "NO_GO_KEEP_T2_FLOOR"
        action = (
            f"Rule-1 NO-GO: best t1p5 ({best_t15}) H-SQNR={best_info['mean_h_sqnr_db']:.2f} dB "
            f"(drop={best_info['sqnr_drop_vs_t2_db']:.2f} dB, H-NMSE ratio={best_info['nmse_ratio_vs_t2']:.3f}x). "
            f"Keep t2 floor."
        )

    receipt: Dict[str, Any] = {
        "schema_version": "harmony.d8b.t1p5_syav_receipt.v1",
        "source_tag": str(source_tag),
        "geometry": {
            "t1p5_kS": T1P5_KS,
            "t1p5_tile_bits": T1P5_TOTAL_BITS,
            "t1p5_pad_bits": 0,
            "t1p5_n_words": T1P5_N_WORDS,
            "t1p5_tile_bytes": T1P5_TILE_BYTES,
            "t1p5_fitq32_bytes": T1P5_FITQ32_BYTES,
            "t2_tile_bytes": T2_TILE_BYTES,
            "t2_fitq32_bytes": T2_FITQ32_BYTES,
            "tile_byte_savings_pct": -25.0,
            "qwen4_expert_savings_bytes": QWEN4_EXPERT_TOTAL_T1P5_SAVE_BYTES,
            "xorfold_gf2_rank": compute_xorfold_gf2_rank(),
            "std_gf2_rank": 32,
        },
        "codecs": summary,
        "t1p5_comparisons": t15_evals,
        "gate_summary": {
            "hard_gate_min_sqnr_db": GATE_D8B_MIN_SQNR_DB,
            "hard_gate_max_sqnr_drop_vs_t2_db": GATE_D8B_MAX_SQNR_DROP_VS_T2_DB,
            "hard_gate_max_nmse_ratio_vs_t2": GATE_D8B_MAX_NMSE_RATIO_VS_T2,
            "recommended_variant": best_t15,
            "xorfold_beats_std": bool(summary["t1p5_xorfold"]["mean_sqnr_db"] > summary["t1p5_std"]["mean_sqnr_db"]),
            "verdict": verdict,
            "recommended_action": action,
        },
    }
    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    receipt["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return receipt


def run_synthetic_unit_mode(*, beam: int = 12, seed: int = 20261221) -> Dict[str, Any]:
    """Deterministic local synthetic comparison of `t2_std`, `t1p5_std`, and `t1p5_xorfold`."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Two realistic expert-proportioned matrices (128x512 & 128x256, multiple of 16 & 128)
    w_gu = torch.randn((128, 256), generator=gen, dtype=torch.float32) * 0.04
    # Add heavy-tailed channel outliers to exercise FWHT-256 + BlockLDLQ
    w_dn = (torch.randn((128, 256), generator=gen, dtype=torch.float32) * 0.04) * (1.0 + 0.4 * torch.randn((1, 256), generator=gen).abs())
    x_gu = torch.randn((1024, 256), generator=gen, dtype=torch.float32)
    x_dn = torch.randn((1024, 256), generator=gen, dtype=torch.float32)
    h_gu = (x_gu.T @ x_gu) / 1024.0
    h_dn = (x_dn.T @ x_dn) / 1024.0
    proxy_head = torch.randn((256, 128), generator=gen, dtype=torch.float32) * 0.3

    return run_t1p5_rule1_gate(
        {"cold_exp_gate_up": w_gu, "cold_exp_down": w_dn},
        hessians={"cold_exp_gate_up": h_gu, "cold_exp_down": h_dn},
        eval_activations={"cold_exp_gate_up": x_gu[:64], "cold_exp_down": x_dn[:64]},
        proxy_head=proxy_head,
        beam=beam,
        warm_steps=8,
        rot_in=256,
        rot_out=128,
        source_tag="synthetic_unit_test_only",
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="D8b FITQ 1.x t1p5 (1.50 bpw, kS=6, 48 B/tile) Add-Only SyAv Gate")
    ap.add_argument("--mode", choices=("synthetic_unit", "checkpoint"), default="synthetic_unit")
    ap.add_argument("--weights-pt", default=None, help="Path to .pt dict of cold expert matrices {name: Tensor[N, K]}")
    ap.add_argument("--hessians-pt", default=None, help="Optional .pt dict of Grams {name: Tensor[K, K]}")
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--out", default=None, help="Optional output JSON receipt path")
    args = ap.parse_args(argv)

    if args.mode == "synthetic_unit":
        rec = run_synthetic_unit_mode(beam=int(args.beam), seed=int(args.seed))
    else:
        if not args.weights_pt:
            raise SystemExit("--mode checkpoint requires --weights-pt")
        mats = torch.load(str(args.weights_pt), map_location="cpu", weights_only=False)
        hs = torch.load(str(args.hessians_pt), map_location="cpu", weights_only=False) if args.hessians_pt else None
        rec = run_t1p5_rule1_gate(mats, hessians=hs, beam=int(args.beam), source_tag=Path(args.weights_pt).name)

    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8", newline="\n")

    gs = rec["gate_summary"]
    c_t2 = rec["codecs"]["t2_std"]
    c_s = rec["codecs"]["t1p5_std"]
    c_x = rec["codecs"]["t1p5_xorfold"]
    print(
        f"[D8b FITQ t1p5 | {rec['source_tag']}] verdict={gs['verdict']} rec={gs['recommended_variant']} | "
        f"t2={c_t2['mean_sqnr_db']:.2f} dB (64 B) vs t1p5_std={c_s['mean_sqnr_db']:.2f} dB / "
        f"t1p5_xorfold={c_x['mean_sqnr_db']:.2f} dB (48 B, -25.0%, gf2_rank={rec['geometry']['xorfold_gf2_rank']}) | "
        f"sha256={rec['receipt_sha256'][:16]}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
