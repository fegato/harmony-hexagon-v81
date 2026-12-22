#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/v6/w17cs064_lmhead_gate.py
===================================

Clean-Room Apache-2.0 Rule-1 Ceiling Gate & Offline Builder for **D2a**
(`W17CS064` `17.03 MiB` **0-ULP Exact** Rank-64 `INT8` Cauchy-Schwarz `lm_head`
Certificate, inspired by the exact Cauchy-Schwarz pruning concept in
`Aldrise/aldrise-qwen4-spark`).

How `W17CS064` Guarantees **100.00% 0-ULP Exact** Top-1 / Top-K Across All
`248,320` Qwen4 Tokens (`0.00%` Arabic / Code / Rare-Token OOV!):
  1. Partition vocab `V = 248,320` into a stratified **hot set** `H` (`4,096` or
     `8,192` covering EN + Arabic + Code + JSON + Math + special tokens) and
     **cold set** `C = V - H`.
  2. Compute Rank-64 truncated SVD basis `U [D, 64]` on the cold rows `W_C`
     (stored in IEEE FP16 = `0.25 MiB` or FP32 = `0.50 MiB`). Let `U_use` be the
     exact dequantized basis matrix used at inference.
  3. For each cold row `w_c in R^D`:
       - `a_c = U_use^T w_c in R^64`
       - `r_c = w_c - U_use a_c in R^D` (residual orthogonal to `span(U_use)` up to FP16 rounding)
       - Symmetric INT8 quantize `a_c` -> `s_row_f16`, `q_c in [-127, 127]^64` (`64 B/row`)
       - Effective `u`-space residual `delta_tilde_c = (a_c - s_row * q_c) + U_use^T r_c`
     Then for ANY hidden state `h in R^D` with `u = U_use^T h` and `h_perp = h - U_use u`,
     the **exact algebraic identity** holds (even when `U_use` is FP16!):
       `w_c^T h == s_row * (q_c^T u) + delta_tilde_c^T u + r_c^T h_perp`
     Applying Cauchy-Schwarz yields the mathematically airtight upper bound:
       `w_c^T h <= min(s_row*(q_c^T u) + rho_res*||h_perp||_2 + eps_q*||u||_2 + ulp_guard, ||w_c||_2 * ||h||_2 + ulp_guard)`
     where ALL `4 x fp16` certificate scalars `(s_row, rho_res_norm, eps_q_bound, ||w_row||)`
     are strictly **outward-rounded (`ceil` in IEEE FP16)** (`8 B/row`)!
  4. At inference (`17.03 MiB` cert @ `H=4096`, `7.1x` smaller than `121.72 MiB` `W2_LMHEAD`):
       - Evaluate exact hot set `H` -> `best_lower` (top-1 or K-th largest logit).
       - Project `u = U_use^T h`, compute `||h||_2`, `||u||_2`, `||h_perp||_2`.
       - Scan cold rows (`q_c` `INT8` `vrmpy` + 4x `fp16` bound) -> collect survivors
         with `ub[c] >= best_lower`.
       - Evaluate exact full-precision rows ONLY for survivors -> merge with hot set!
       - **Guarantee:** 100.000% 0-ULP exact greedy top-1 (and exact top-K) with 0.00% OOV!

Hard Rule-1 Verdict (`D2a`):
  - **`GO_W17CS064`** ONLY IF:
      `exact_match_pct == 100.0` (0-ULP across ALL domains) AND
      `mean_survivors <= 512.0` AND `modeled_ms_per_tok <= 0.65` (vs `3.77 ms/tok` `W2`!).
  - Otherwise **`NO_GO_W17CS064`**.

Modes:
  - `--mode real_checkpoint` : Blackwell G4 evaluation on real `Qwen4-35B-A3B` `lm_head`
                               + real domain-tagged hidden states `.pt` (EN/AR/Code/JSON/Math).
  - `--mode synthetic_unit`  : Fast deterministic synthetic verification (unit tests only).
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

# =============================================================================
# 1. Exact Qwen4 `lm_head`, SM8850 Latency & D2a Rule-1 Gate Constants
# =============================================================================

QWEN4_VOCAB_SIZE = 248320
QWEN4_HIDDEN_DIM = 2048
W17CS_RANK = 64
DEFAULT_HOT_SIZE = 4096
BYTES_PER_MIB = 1048576.0

# Binary sidecar magic ("CS64" little-endian)
Q4_MAGIC_W17CS064 = 0x34365343
W17CS_VERSION = 0x00010000
W17CS_HEADER_BYTES = 4096

# Shipping baseline & SM8850 `uDMA + vrmpy` roofline constants
W2_LMHEAD_MIB = 121.72
W2_LMHEAD_MS_PER_TOK = 3.77  # Live SM8850 measured W2_LMHEAD decode floor (from #1690)
W6_LMHEAD_ROW_BYTES = 1600  # 2048 * 6.25 bpw / 8 (shipping V6-B W6_G64 TILE32 lm_head)
SM8850_T1_GBS_SUST = 68.0
SM8850_CS64_VRMPY_OVERHEAD_MS = 0.08  # Fixed uDMA setup + U^T h + 8T HVX vrmpy epilogue

# Hard Rule-1 GO Gate Thresholds (verbatim D2a contract)
GATE_D2A_EXACT_MATCH_PCT = 100.0
GATE_D2A_MAX_MEAN_SURVIVORS = 512.0
GATE_D2A_MAX_MS_PER_TOK = 0.65

DOMAINS: Tuple[str, ...] = ("en", "arabic", "code", "json", "math")

# Conservative IEEE-754 float32 dot-product rounding guard (`64 * eps_f32` ~ 7.6e-6 -> use 1.5e-5)
FP32_ULP_GUARD_FACTOR = 1.5e-5


# =============================================================================
# 2. Exact IEEE-754 FP16 Outward-Rounding (`ceil`) Primitives
# =============================================================================

def fp16_ceil_f64(x: np.ndarray) -> np.ndarray:
    """
    Strictly outward-round non-negative `float64` array `x` to IEEE-754 `float16`
    such that `float64(result) >= x` element-wise with ZERO downward rounding!
    Fails closed if any value overflows FP16 max (`65504.0`) or is NaN/negative.
    """
    xf = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(xf)):
        raise ValueError("fp16_ceil_f64 received non-finite values")
    if np.any(xf < 0.0):
        raise ValueError("fp16_ceil_f64 requires non-negative bounds")
    if np.any(xf > 65504.0):
        raise OverflowError(f"fp16_ceil_f64 overflow: max={float(np.max(xf))} > 65504.0")

    h = xf.astype(np.float16)
    under = h.astype(np.float64) < xf
    if np.any(under):
        # Step uint16 representation by +1 toward +inf (valid for all non-negative finite fp16!)
        u16 = h.view(np.uint16).copy()
        u16[under] = u16[under] + np.uint16(1)
        h = u16.view(np.float16)
    # Double-check invariant verbatim
    if np.any(h.astype(np.float64) < xf) or not np.all(np.isfinite(h)):
        raise RuntimeError("fp16_ceil_f64 outward-rounding invariant failed")
    return h


def fp16_ceil_scalar(val: float) -> float:
    return float(fp16_ceil_f64(np.array([val], dtype=np.float64))[0].astype(np.float32))


# =============================================================================
# 3. `W17CS064` Certificate Data Structure, Builder & Exact 0-ULP Verifier
# =============================================================================

@dataclass
class W17CS064Certificate:
    vocab_size: int
    hidden_dim: int
    rank: int
    hot_ids: np.ndarray        # [H] int32 sorted ascending
    cold_ids: np.ndarray       # [C] int32 sorted ascending
    u_basis_f16: np.ndarray    # [D, R] float16 (0.25 MiB @ 2048x64)
    u_basis_f32: np.ndarray    # [D, R] float32 (exact dequant of u_basis_f16 when basis_dtype=="fp16")
    basis_dtype: str           # "fp16" or "fp32"
    q_cold_i8: np.ndarray      # [C, R] int8 symmetric quantized projections
    cert4_f16: np.ndarray      # [C, 4] float16: [s_row, rho_res_norm, eps_q_bound, w_row_norm]
    cert_bytes: int            # Exact W17CS064 certificate bytes (header + mask + U + q_cold + cert4)

    def size_breakdown(self, *, full_vocab_model_bytes: bool = False) -> Dict[str, Any]:
        """
        Compute exact `W17CS064` byte footprint (actual and projected to full Qwen4
        `V=248,320, D=2048, R=64` when running smaller unit-test dims).
        """
        v = QWEN4_VOCAB_SIZE if full_vocab_model_bytes else self.vocab_size
        d = QWEN4_HIDDEN_DIM if full_vocab_model_bytes else self.hidden_dim
        r = W17CS_RANK if full_vocab_model_bytes else self.rank
        h = min(int(self.hot_ids.size), v)
        if full_vocab_model_bytes and self.vocab_size < QWEN4_VOCAB_SIZE:
            h = DEFAULT_HOT_SIZE
        c = v - h
        u_el_b = 2 if self.basis_dtype == "fp16" else 4
        u_bytes = d * r * u_el_b
        q_bytes = c * r * 1
        cert4_bytes = c * 4 * 2
        hot_mask_bytes = (v + 7) // 8
        total_bytes = W17CS_HEADER_BYTES + hot_mask_bytes + u_bytes + q_bytes + cert4_bytes
        return {
            "vocab_size": v,
            "hidden_dim": d,
            "rank": r,
            "hot_size": h,
            "cold_size": c,
            "basis_dtype": self.basis_dtype,
            "header_bytes": W17CS_HEADER_BYTES,
            "hot_mask_bytes": hot_mask_bytes,
            "u_basis_bytes": u_bytes,
            "q_cold_i8_bytes": q_bytes,
            "cert4_f16_bytes": cert4_bytes,
            "total_cert_bytes": total_bytes,
            "total_cert_mib": round(total_bytes / BYTES_PER_MIB, 4),
            "compression_vs_w2_lmhead_x": round(W2_LMHEAD_MIB / (total_bytes / BYTES_PER_MIB), 3),
        }


def select_stratified_hot_ids(
    vocab_size: int,
    hot_size: int,
    *,
    lm_head_w: Optional[torch.Tensor] = None,
    domain_token_priors: Optional[Mapping[str, Sequence[int]]] = None,
    extra_pin_ids: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """
    Deterministically select `hot_size` vocab IDs prioritizing:
      1. Explicitly pinned special/ChatML/domain tokens (EN + Arabic + Code + JSON + Math),
      2. Remaining slots filled by highest row L2 norm (or lowest IDs if weights omitted).
    Returns sorted `int32[hot_size]`.
    """
    h = max(0, min(int(hot_size), int(vocab_size)))
    chosen: List[int] = []
    seen: set[int] = set()

    def _add(tid: int) -> None:
        if len(chosen) < h and 0 <= tid < vocab_size and tid not in seen:
            seen.add(tid)
            chosen.append(tid)

    if extra_pin_ids is not None:
        for t in extra_pin_ids:
            _add(int(t))

    if domain_token_priors is not None:
        # Round-robin across all supplied domains so EN/Arabic/Code/JSON/Math get balanced hot slots!
        dom_lists = [list(domain_token_priors[k]) for k in sorted(domain_token_priors.keys())]
        max_len = max((len(x) for x in dom_lists), default=0)
        for idx in range(max_len):
            for dl in dom_lists:
                if idx < len(dl):
                    _add(int(dl[idx]))
                if len(chosen) >= h:
                    break
            if len(chosen) >= h:
                break

    if len(chosen) < h:
        if lm_head_w is not None:
            norms = torch.linalg.vector_norm(lm_head_w.float(), dim=-1).cpu().numpy()
            order = np.argsort(-norms, kind="mergesort")
            for tid in order.tolist():
                _add(int(tid))
                if len(chosen) >= h:
                    break
        else:
            for tid in range(vocab_size):
                _add(tid)
                if len(chosen) >= h:
                    break

    return np.sort(np.asarray(chosen, dtype=np.int32))


@torch.no_grad()
def build_w17cs064_certificate(
    lm_head_w: torch.Tensor,  # [V, D] exact target lm_head (BF16/FP16/FP32)
    *,
    hot_ids: Sequence[int],
    rank: int = W17CS_RANK,
    basis_dtype: str = "fp16",
    svd_oversample: int = 16,
    svd_niter: int = 3,
    chunk_rows: int = 16384,
    seed: int = 20261221,
) -> W17CS064Certificate:
    """
    Build a mathematically airtight, outward-rounded **0-ULP Exact** `W17CS064`
    Rank-`R` `INT8` Cauchy-Schwarz certificate for cold vocab rows `C = V - H`.
    """
    if lm_head_w.ndim != 2:
        raise ValueError(f"lm_head_w must be 2D [V, D], got {tuple(lm_head_w.shape)}")
    v_sz, d = int(lm_head_w.shape[0]), int(lm_head_w.shape[1])
    r = int(rank)
    if r <= 0 or r > min(v_sz, d):
        raise ValueError(f"Invalid rank={r} for shape ({v_sz}, {d})")
    if basis_dtype not in ("fp16", "fp32"):
        raise ValueError(f"basis_dtype must be 'fp16' or 'fp32', got {basis_dtype!r}")

    hot_arr = np.unique(np.asarray(hot_ids, dtype=np.int32))
    if hot_arr.size > 0 and (int(hot_arr[0]) < 0 or int(hot_arr[-1]) >= v_sz):
        raise ValueError("hot_ids contains out-of-range token IDs")
    is_hot = np.zeros(v_sz, dtype=bool)
    is_hot[hot_arr] = True
    cold_arr = np.nonzero(~is_hot)[0].astype(np.int32)
    c_sz = int(cold_arr.size)
    dev = lm_head_w.device

    # Step 1: Truncated Rank-R right singular subspace U [D, R] on cold rows via randomized power iteration
    # Using exact chunked matmul W_C^T (W_C Q) so even 248K x 2048 runs smoothly in low VRAM!
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    q_dim = min(d, r + max(4, int(svd_oversample)))
    omega = torch.randn((d, q_dim), generator=gen, dtype=torch.float32).to(dev)
    q_orth, _ = torch.linalg.qr(omega, mode="reduced")  # [D, q_dim]

    cold_t_all = torch.from_numpy(cold_arr.astype(np.int64))
    for _ in range(max(1, int(svd_niter))):
        y_acc = torch.zeros((d, q_dim), dtype=torch.float32, device=dev)
        for c0 in range(0, c_sz, max(1, int(chunk_rows))):
            c1 = min(c_sz, c0 + max(1, int(chunk_rows)))
            idx_b = cold_t_all[c0:c1].to(dev)
            w_b = lm_head_w.index_select(0, idx_b).float()  # [B, D]
            proj = w_b @ q_orth  # [B, q_dim]
            y_acc.add_(w_b.T @ proj)
        q_orth, _ = torch.linalg.qr(y_acc, mode="reduced")

    # Small [q_dim, q_dim] covariance Gram for exact top-R eigenvectors of W_C^T W_C
    gram = torch.zeros((q_dim, q_dim), dtype=torch.float64, device=dev)
    for c0 in range(0, c_sz, max(1, int(chunk_rows))):
        c1 = min(c_sz, c0 + max(1, int(chunk_rows)))
        idx_b = cold_t_all[c0:c1].to(dev)
        w_b = lm_head_w.index_select(0, idx_b).float()
        p_b = (w_b @ q_orth).double()
        gram.add_(p_b.T @ p_b)
    _evals, evecs = torch.linalg.eigh(gram)
    top_r = evecs[:, -r:].flip(dims=(1,)).float()  # [q_dim, R] descending singular values
    u_fp32 = (q_orth @ top_r).contiguous()  # [D, R] orthonormal
    u_fp32, _ = torch.linalg.qr(u_fp32, mode="reduced")  # strict machine-precision QR

    u_f16_np = u_fp32.cpu().numpy().astype(np.float16)
    if basis_dtype == "fp16":
        u_use_f32_np = u_f16_np.astype(np.float32)
    else:
        u_use_f32_np = u_fp32.cpu().numpy().astype(np.float32)
    u_use_dev = torch.from_numpy(u_use_f32_np).to(device=dev, dtype=torch.float64)

    # Step 2: Quantize cold rows & compute exact outward-rounded 4x fp16 Cauchy-Schwarz scalars
    q_cold_i8 = np.empty((c_sz, r), dtype=np.int8)
    cert4_f16 = np.empty((c_sz, 4), dtype=np.float16)

    for c0 in range(0, c_sz, max(1, int(chunk_rows))):
        c1 = min(c_sz, c0 + max(1, int(chunk_rows)))
        idx_b = cold_t_all[c0:c1].to(dev)
        w_b = lm_head_w.index_select(0, idx_b).double()  # [B, D] exact float64 residual math!

        # Exact decomposition relative to ACTUAL stored U_use:
        #   a_c = U_use^T w_c,  r_c = w_c - U_use a_c
        #   q_c = sym_int8(a_c, s_row),  delta_tilde_c = (a_c - s_row*q_c) + U_use^T r_c
        # Exact identity (0 orthogonality error even for FP16 U_use!):
        #   w_c^T h == s_row * (q_c^T u) + delta_tilde_c^T u + r_c^T h_perp
        a_b = w_b @ u_use_dev  # [B, R]
        r_b = w_b - (a_b @ u_use_dev.T)  # [B, D]
        ut_r_b = r_b @ u_use_dev  # [B, R] (~0 for fp32 U, ~1e-3 for fp16 U — absorbed EXACTLY!)

        amax = a_b.abs().amax(dim=-1).cpu().numpy()  # [B] float64
        # Outward-round s_row slightly? For symmetric quantizer, s_row itself is a multiplier (not an upper bound),
        # so standard fp16 rounding is exact because delta_tilde_c uses the ACTUAL fp32(s_row_f16)!
        s_row_f16 = (amax / 127.0).astype(np.float16)
        s_row_f64 = torch.from_numpy(s_row_f16.astype(np.float64)).to(dev)
        nz = s_row_f64 > 0.0
        inv_s = torch.where(nz, 1.0 / torch.where(nz, s_row_f64, torch.ones_like(s_row_f64)), torch.zeros_like(s_row_f64))
        q_b = torch.clamp(torch.round(a_b * inv_s[:, None]), -127.0, 127.0)
        q_i8_np = q_b.to(torch.int8).cpu().numpy()

        delta_tilde = (a_b - (q_b * s_row_f64[:, None])) + ut_r_b  # [B, R]
        rho_res = torch.linalg.vector_norm(r_b, dim=-1).cpu().numpy()       # [B] float64
        eps_q = torch.linalg.vector_norm(delta_tilde, dim=-1).cpu().numpy() # [B] float64
        w_norm = torch.linalg.vector_norm(w_b, dim=-1).cpu().numpy()        # [B] float64

        q_cold_i8[c0:c1] = q_i8_np
        cert4_f16[c0:c1, 0] = s_row_f16
        cert4_f16[c0:c1, 1] = fp16_ceil_f64(rho_res)
        cert4_f16[c0:c1, 2] = fp16_ceil_f64(eps_q)
        cert4_f16[c0:c1, 3] = fp16_ceil_f64(w_norm)

    u_el_b = 2 if basis_dtype == "fp16" else 4
    cert_bytes = W17CS_HEADER_BYTES + ((v_sz + 7) // 8) + (d * r * u_el_b) + q_cold_i8.nbytes + cert4_f16.nbytes
    return W17CS064Certificate(
        vocab_size=v_sz,
        hidden_dim=d,
        rank=r,
        hot_ids=hot_arr,
        cold_ids=cold_arr,
        u_basis_f16=u_f16_np,
        u_basis_f32=u_use_f32_np,
        basis_dtype=basis_dtype,
        q_cold_i8=q_cold_i8,
        cert4_f16=cert4_f16,
        cert_bytes=int(cert_bytes),
    )


def save_w17cs064_sidecar(cert: W17CS064Certificate, out_path: str | Path) -> Dict[str, Any]:
    """Serialize `W17CS064Certificate` into a `4,096 B`-header self-verifying binary sidecar."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Build hot-set bitmask (V/8 bytes)
    n_mask_bytes = (cert.vocab_size + 7) // 8
    mask = np.zeros(n_mask_bytes, dtype=np.uint8)
    for tid in cert.hot_ids.tolist():
        mask[tid >> 3] |= np.uint8(1 << (tid & 7))
    u_bytes = (cert.u_basis_f16 if cert.basis_dtype == "fp16" else cert.u_basis_f32).tobytes()
    q_bytes = cert.q_cold_i8.tobytes()
    c4_bytes = cert.cert4_f16.tobytes()
    payload = mask.tobytes() + u_bytes + q_bytes + c4_bytes
    pay_sha = hashlib.sha256(payload).digest()

    hdr_core = struct.pack(
        "<IIIIIIII32s",
        Q4_MAGIC_W17CS064,
        W17CS_VERSION,
        W17CS_HEADER_BYTES,
        cert.vocab_size,
        cert.hidden_dim,
        cert.rank,
        int(cert.hot_ids.size),
        0 if cert.basis_dtype == "fp16" else 1,
        pay_sha,
    )
    hdr = hdr_core + b"\x00" * (W17CS_HEADER_BYTES - len(hdr_core))
    with p.open("wb") as f:
        f.write(hdr)
        f.write(payload)
    return {
        "bytes": W17CS_HEADER_BYTES + len(payload),
        "payload_sha256": pay_sha.hex(),
        "file_sha256": hashlib.sha256(hdr + payload).hexdigest(),
    }


def load_w17cs064_sidecar(path: str | Path) -> W17CS064Certificate:
    """Read and SHA-256 verify a serialized `W17CS064` binary sidecar."""
    raw = Path(path).read_bytes()
    if len(raw) < W17CS_HEADER_BYTES:
        raise ValueError("Truncated W17CS064 sidecar")
    magic, ver, hbytes, v_sz, d, r, h_sz, bflag, pay_sha = struct.unpack_from("<IIIIIIII32s", raw, 0)
    if magic != Q4_MAGIC_W17CS064 or ver != W17CS_VERSION or hbytes != W17CS_HEADER_BYTES:
        raise ValueError(f"Invalid W17CS064 header: magic=0x{magic:08x}, ver=0x{ver:08x}")
    payload = raw[W17CS_HEADER_BYTES:]
    if hashlib.sha256(payload).digest() != pay_sha:
        raise ValueError("W17CS064 payload SHA-256 mismatch")

    n_mask = (v_sz + 7) // 8
    mask = np.frombuffer(payload[:n_mask], dtype=np.uint8)
    hot_list: List[int] = []
    cold_list: List[int] = []
    for tid in range(v_sz):
        if (int(mask[tid >> 3]) >> (tid & 7)) & 1:
            hot_list.append(tid)
        else:
            cold_list.append(tid)
    if len(hot_list) != h_sz:
        raise ValueError(f"Hot mask popcount {len(hot_list)} != header hot_size {h_sz}")
    c_sz = v_sz - h_sz
    off = n_mask
    basis_dtype = "fp16" if bflag == 0 else "fp32"
    if basis_dtype == "fp16":
        u_f16 = np.frombuffer(payload[off : off + d * r * 2], dtype=np.float16).reshape(d, r).copy()
        u_f32 = u_f16.astype(np.float32)
        off += d * r * 2
    else:
        u_f32 = np.frombuffer(payload[off : off + d * r * 4], dtype=np.float32).reshape(d, r).copy()
        u_f16 = u_f32.astype(np.float16)
        off += d * r * 4
    q_cold = np.frombuffer(payload[off : off + c_sz * r], dtype=np.int8).reshape(c_sz, r).copy()
    off += c_sz * r
    cert4 = np.frombuffer(payload[off : off + c_sz * 4 * 2], dtype=np.float16).reshape(c_sz, 4).copy()
    return W17CS064Certificate(
        vocab_size=v_sz,
        hidden_dim=d,
        rank=r,
        hot_ids=np.asarray(hot_list, dtype=np.int32),
        cold_ids=np.asarray(cold_list, dtype=np.int32),
        u_basis_f16=u_f16,
        u_basis_f32=u_f32,
        basis_dtype=basis_dtype,
        q_cold_i8=q_cold,
        cert4_f16=cert4,
        cert_bytes=len(raw),
    )


def exact_row_dots(w_rows: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """
    Deterministic row-count-invariant dot product (`float64` accumulation -> `float32`).
    Eliminates BLAS `torch.mv` multi-row SIMD blocking order drift so hot+survivor subset
    evaluation matches full-vocab evaluation to literal `0`-ULP (`0.0` float bit diff),
    mirroring Hexagon v81's deterministic per-row HVX reduction.
    """
    if w_rows.shape[0] == 0:
        return torch.empty((0,), dtype=torch.float32, device=w_rows.device)
    return torch.mv(w_rows.double(), h.double()).float()


@torch.no_grad()
def query_w17cs064_exact_topk(
    cert: W17CS064Certificate,
    lm_head_w: torch.Tensor,  # [V, D] exact target lm_head
    h: torch.Tensor,          # [D] hidden state
    *,
    top_k: int = 1,
    ulp_guard_factor: float = FP32_ULP_GUARD_FACTOR,
    _cached_dev_tensors: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """
    Execute the exact `W17CS064` Cauchy-Schwarz certified lookup for 1 hidden state `h [D]`:
      1. Compute exact logits on hot set `H` -> `best_lower` = `K`-th largest hot logit.
      2. Project `u = U_use^T h`, compute exact `||h||_2`, `||u||_2`, `||h_perp||_2`.
      3. Compute rigorous upper bound `ub[c]` for all cold rows `C` using `INT8` dot +
         outward-rounded `(s_row, rho_res_norm, eps_q_bound, ||w_row||)` + ULP guard.
      4. Collect survivors `ub[c] >= best_lower`, evaluate exact `lm_head_w` ONLY on
         survivors, merge with hot set, and return exact top-`K` IDs + logits!
    """
    k = max(1, int(top_k))
    dev = lm_head_w.device
    hf = h.to(device=dev, dtype=torch.float32).reshape(-1)
    if _cached_dev_tensors is not None:
        hot_t = _cached_dev_tensors["hot_t"]
        cold_t = _cached_dev_tensors["cold_t"]
        u_t = _cached_dev_tensors["u_t"]
        q_t = _cached_dev_tensors["q_t"]
        s_row_t = _cached_dev_tensors["s_row_t"]
        rho_t = _cached_dev_tensors["rho_t"]
        eps_t = _cached_dev_tensors["eps_t"]
        wn_t = _cached_dev_tensors["wn_t"]
        w_hot_t = _cached_dev_tensors["w_hot_t"]
    else:
        hot_t = torch.from_numpy(cert.hot_ids.astype(np.int64)).to(dev)
        cold_t = torch.from_numpy(cert.cold_ids.astype(np.int64)).to(dev)
        u_t = torch.from_numpy(cert.u_basis_f32).to(dev)
        q_t = torch.from_numpy(cert.q_cold_i8.astype(np.float32)).to(dev)
        s_row_t = torch.from_numpy(cert.cert4_f16[:, 0].astype(np.float32)).to(dev)
        rho_t = torch.from_numpy(cert.cert4_f16[:, 1].astype(np.float32)).to(dev)
        eps_t = torch.from_numpy(cert.cert4_f16[:, 2].astype(np.float32)).to(dev)
        wn_t = torch.from_numpy(cert.cert4_f16[:, 3].astype(np.float32)).to(dev)
        w_hot_t = lm_head_w.index_select(0, hot_t).float() if hot_t.numel() > 0 else torch.empty((0, cert.hidden_dim), device=dev)

    # 1. Exact hot set evaluation (deterministic tie-break: higher logit first, lower token_id on ties).
    # Avoid torch.topk() here because CPU torch.topk uses std::nth_element, which is unstable on
    # exact ties (e.g. h == 0 -> all-zero logits) and drops low token IDs on Linux libstdc++.
    if hot_t.numel() > 0:
        hot_logits = exact_row_dots(w_hot_t, hf)  # [H]
        hot_id_ord = torch.argsort(hot_t, stable=True)
        hot_ids_sorted = hot_t.index_select(0, hot_id_ord)
        hot_logits_sorted = hot_logits.index_select(0, hot_id_ord)
        hot_val_ord = torch.argsort(hot_logits_sorted, descending=True, stable=True)
        if hot_t.numel() >= k:
            hot_top_li = hot_val_ord[:k]
            hot_top_v = hot_logits_sorted.index_select(0, hot_top_li)
            hot_top_ids = hot_ids_sorted.index_select(0, hot_top_li)
            best_lower = float(hot_top_v[-1].item())
        else:
            hot_top_v = hot_logits_sorted.index_select(0, hot_val_ord)
            hot_top_ids = hot_ids_sorted.index_select(0, hot_val_ord)
            best_lower = float("-inf")
    else:
        hot_top_v = torch.empty((0,), dtype=torch.float32, device=dev)
        hot_top_ids = torch.empty((0,), dtype=torch.int64, device=dev)
        best_lower = float("-inf")

    # 2. Rank-64 projection & exact residual norm ||h_perp||_2 in float64 (BLAS-invariant!)
    hf_f64 = hf.double()
    u_t_f64 = _cached_dev_tensors["u_t_f64"] if (_cached_dev_tensors is not None and "u_t_f64" in _cached_dev_tensors) else u_t.double()
    u_vec_f64 = torch.mv(u_t_f64.T, hf_f64)  # [R] exact U_use^T h
    h_perp_f64 = hf_f64 - torch.mv(u_t_f64, u_vec_f64)  # [D] exact even when U_use is FP16!
    u_vec = u_vec_f64.float()
    h_norm = float(torch.linalg.vector_norm(hf_f64).item())
    u_norm = float(torch.linalg.vector_norm(u_vec_f64).item())
    hp_norm = float(torch.linalg.vector_norm(h_perp_f64).item())

    # 3. Cold-set Cauchy-Schwarz upper bound (INT8 dot + outward-rounded cert4 + ULP guard)
    if cold_t.numel() > 0:
        q_dot = torch.mv(q_t, u_vec)  # [C] (models exact INT8 x INT8/FP32 vrmpy dot)
        ulp_guard = float(ulp_guard_factor) * (wn_t * h_norm + 1e-6)
        ub_rank64 = (s_row_t * q_dot) + (rho_t * hp_norm) + (eps_t * u_norm) + ulp_guard
        ub_global = (wn_t * h_norm) + ulp_guard
        ub = torch.minimum(ub_rank64, ub_global)

        surv_mask = ub >= best_lower
        surv_local = torch.nonzero(surv_mask, as_tuple=False).reshape(-1)
        n_survivors = int(surv_local.numel())
    else:
        surv_local = torch.empty((0,), dtype=torch.int64, device=dev)
        n_survivors = 0

    # 4. Exact verification ONLY on survivors & merge with hot set
    if n_survivors > 0:
        surv_ids = cold_t.index_select(0, surv_local)
        w_surv = lm_head_w.index_select(0, surv_ids).float()
        surv_logits = exact_row_dots(w_surv, hf)
        all_v = torch.cat((hot_top_v, surv_logits), dim=0)
        all_ids = torch.cat((hot_top_ids, surv_ids), dim=0)
    else:
        all_v = hot_top_v
        all_ids = hot_top_ids

    # Deterministic tie-break: higher logit first, lower token_id on exact tie
    # Sort descending by logit, stable mergesort by ascending token_id first
    id_ord = torch.argsort(all_ids, stable=True)
    all_ids = all_ids.index_select(0, id_ord)
    all_v = all_v.index_select(0, id_ord)
    val_ord = torch.argsort(all_v, descending=True, stable=True)[:k]
    top_ids = all_ids.index_select(0, val_ord).cpu().numpy().astype(np.int64)
    top_vals = all_v.index_select(0, val_ord).cpu().numpy().astype(np.float32)

    return {
        "top_ids": top_ids,
        "top_vals": top_vals,
        "n_survivors": n_survivors,
        "best_lower_hot": best_lower,
        "h_norm": h_norm,
        "u_norm": u_norm,
        "h_perp_norm": hp_norm,
        "h_perp_ratio": hp_norm / max(h_norm, 1e-12),
    }


def model_sm8850_w17cs064_latency_ms(
    *,
    hot_size: int,
    mean_survivors: float,
    cert_mib: float,
    row_bytes: int = W6_LMHEAD_ROW_BYTES,
    t1_gbs: float = SM8850_T1_GBS_SUST,
) -> Dict[str, float]:
    """
    Exact SM8850 `uDMA + vrmpy` per-token latency model for `W17CS064` vs `W2_LMHEAD` (`3.77 ms/tok`):
      - Hot-set exact eval: `hot_size * row_bytes` (e.g., `4,096 * 1,600 B = 6.25 MiB`)
      - Cold cert scan    : `cert_mib` (`17.03 MiB` `uDMA` + `vrmpy` int8x64)
      - Survivor rerank   : `mean_survivors * row_bytes` (e.g., `512 * 1,600 B = 0.78 MiB`)
    """
    hot_mib = (float(hot_size) * float(row_bytes)) / BYTES_PER_MIB
    surv_mib = (float(mean_survivors) * float(row_bytes)) / BYTES_PER_MIB
    tot_mib = hot_mib + float(cert_mib) + surv_mib
    ddr_ms = (tot_mib * BYTES_PER_MIB) / (float(t1_gbs) * 1.0e6)
    tot_ms = ddr_ms + SM8850_CS64_VRMPY_OVERHEAD_MS
    return {
        "hot_set_mib": round(hot_mib, 4),
        "cert_scan_mib": round(float(cert_mib), 4),
        "survivor_rerank_mib": round(surv_mib, 4),
        "total_ddr_mib": round(tot_mib, 4),
        "ddr_ms": round(ddr_ms, 4),
        "vrmpy_overhead_ms": round(SM8850_CS64_VRMPY_OVERHEAD_MS, 4),
        "modeled_ms_per_tok": round(tot_ms, 4),
        "w2_baseline_ms_per_tok": W2_LMHEAD_MS_PER_TOK,
        "speedup_vs_w2_x": round(W2_LMHEAD_MS_PER_TOK / max(tot_ms, 1e-6), 3),
    }


def evaluate_w17cs064_gate(
    cert: W17CS064Certificate,
    lm_head_w: torch.Tensor,  # [V, D]
    hidden_by_domain: Mapping[str, torch.Tensor],  # {domain: [N, D]}
    *,
    top_k: int = 1,
    source_tag: str = "unspecified",
) -> Dict[str, Any]:
    """
    Evaluate `W17CS064` across all provided domains (`en`, `arabic`, `code`, `json`, `math`)
    against brute-force exact full-vocab `lm_head_w @ h` and emit a deterministic Rule-1 receipt.
    """
    t0 = time.perf_counter()
    dev = lm_head_w.device
    w_exact = lm_head_w.float()
    k = max(1, int(top_k))

    # Pre-stage device tensors once
    hot_t = torch.from_numpy(cert.hot_ids.astype(np.int64)).to(dev)
    cached_dev = {
        "hot_t": hot_t,
        "cold_t": torch.from_numpy(cert.cold_ids.astype(np.int64)).to(dev),
        "u_t": torch.from_numpy(cert.u_basis_f32).to(dev),
        "u_t_f64": torch.from_numpy(cert.u_basis_f32).to(device=dev, dtype=torch.float64),
        "q_t": torch.from_numpy(cert.q_cold_i8.astype(np.float32)).to(dev),
        "s_row_t": torch.from_numpy(cert.cert4_f16[:, 0].astype(np.float32)).to(dev),
        "rho_t": torch.from_numpy(cert.cert4_f16[:, 1].astype(np.float32)).to(dev),
        "eps_t": torch.from_numpy(cert.cert4_f16[:, 2].astype(np.float32)).to(dev),
        "wn_t": torch.from_numpy(cert.cert4_f16[:, 3].astype(np.float32)).to(dev),
        "w_hot_t": w_exact.index_select(0, hot_t) if hot_t.numel() > 0 else torch.empty((0, cert.hidden_dim), device=dev),
    }

    by_domain: Dict[str, Dict[str, Any]] = {}
    all_surv: List[int] = []
    tot_tokens = 0
    tot_exact_top1 = 0
    tot_exact_topk = 0
    tot_cold_wins = 0
    tot_cold_exact = 0
    max_logit_ulp_err = 0.0
    hot_set = set(cert.hot_ids.tolist())

    with torch.no_grad():
        for dom in sorted(hidden_by_domain.keys()):
            h_mat = hidden_by_domain[dom].to(device=dev, dtype=torch.float32)
            n_tok = int(h_mat.shape[0])
            dom_surv: List[int] = []
            dom_exact_1 = 0
            dom_exact_k = 0
            dom_cold_wins = 0
            dom_cold_exact = 0
            dom_hp_ratios: List[float] = []

            for i in range(n_tok):
                hi = h_mat[i]
                # Exact brute-force reference with identical tie-break (descending val, ascending id)
                full_lg = exact_row_dots(w_exact, hi)
                ref_ids = torch.argsort(full_lg, descending=True, stable=True)[:k].cpu().numpy().astype(np.int64)
                ref_vals = full_lg.index_select(0, torch.from_numpy(ref_ids).to(dev)).cpu().numpy().astype(np.float32)

                res = query_w17cs064_exact_topk(cert, w_exact, hi, top_k=k, _cached_dev_tensors=cached_dev)
                got_ids = res["top_ids"]
                got_vals = res["top_vals"]

                eq1 = bool(int(got_ids[0]) == int(ref_ids[0]) and float(got_vals[0]) == float(ref_vals[0]))
                eqk = bool(np.array_equal(got_ids, ref_ids) and np.array_equal(got_vals, ref_vals))
                max_logit_ulp_err = max(max_logit_ulp_err, float(np.max(np.abs(got_vals - ref_vals))))
                if eq1:
                    dom_exact_1 += 1
                if eqk:
                    dom_exact_k += 1
                if int(ref_ids[0]) not in hot_set:
                    dom_cold_wins += 1
                    if eq1:
                        dom_cold_exact += 1

                dom_surv.append(int(res["n_survivors"]))
                dom_hp_ratios.append(float(res["h_perp_ratio"]))

            tot_tokens += n_tok
            tot_exact_top1 += dom_exact_1
            tot_exact_topk += dom_exact_k
            tot_cold_wins += dom_cold_wins
            tot_cold_exact += dom_cold_exact
            all_surv.extend(dom_surv)

            s_arr = np.asarray(dom_surv, dtype=np.float64)
            by_domain[dom] = {
                "n_tokens": n_tok,
                "exact_top1_match_pct": round(100.0 * dom_exact_1 / max(1, n_tok), 4),
                "exact_topk_match_pct": round(100.0 * dom_exact_k / max(1, n_tok), 4),
                "cold_winner_tokens": dom_cold_wins,
                "cold_winner_exact_pct": round(100.0 * dom_cold_exact / dom_cold_wins, 4) if dom_cold_wins > 0 else 100.0,
                "survivors_mean": round(float(np.mean(s_arr)), 3) if n_tok else 0.0,
                "survivors_p95": round(float(np.percentile(s_arr, 95)), 3) if n_tok else 0.0,
                "survivors_max": int(np.max(s_arr)) if n_tok else 0,
                "mean_h_perp_ratio": round(float(np.mean(dom_hp_ratios)), 4) if n_tok else 0.0,
            }

    all_arr = np.asarray(all_surv, dtype=np.float64)
    mean_surv = float(np.mean(all_arr)) if all_arr.size else 0.0
    p95_surv = float(np.percentile(all_arr, 95)) if all_arr.size else 0.0
    max_surv = int(np.max(all_arr)) if all_arr.size else 0
    exact_top1_pct = 100.0 * float(tot_exact_top1) / max(1, tot_tokens)
    exact_topk_pct = 100.0 * float(tot_exact_topk) / max(1, tot_tokens)

    # Full-vocab Qwen4 size & SM8850 latency accounting
    actual_sz = cert.size_breakdown(full_vocab_model_bytes=False)
    qwen4_sz = cert.size_breakdown(full_vocab_model_bytes=True)
    # Scale survivor count linearly ONLY if synthetic vocab < Qwen4 vocab? Report raw observed survivors directly
    # (never extrapolate unverified survivors per Rule 0!), and compute latency at full Qwen4 17.03 MiB cert!
    lat = model_sm8850_w17cs064_latency_ms(
        hot_size=qwen4_sz["hot_size"],
        mean_survivors=mean_surv,
        cert_mib=qwen4_sz["total_cert_mib"],
    )

    passes_exact = (exact_top1_pct == GATE_D2A_EXACT_MATCH_PCT and exact_topk_pct == GATE_D2A_EXACT_MATCH_PCT and max_logit_ulp_err == 0.0)
    passes_surv = (mean_surv <= GATE_D2A_MAX_MEAN_SURVIVORS)
    passes_lat = (lat["modeled_ms_per_tok"] <= GATE_D2A_MAX_MS_PER_TOK)
    if passes_exact and passes_surv and passes_lat:
        verdict = "GO_W17CS064"
        action = (
            f"Rule-1 GO PASSED: 100.00% 0-ULP exact ({tot_exact_top1}/{tot_tokens}, "
            f"cold winners {tot_cold_exact}/{tot_cold_wins} = 0.00% OOV), "
            f"mean_survivors={mean_surv:.1f} <= {GATE_D2A_MAX_MEAN_SURVIVORS:.0f}, "
            f"modeled={lat['modeled_ms_per_tok']:.3f} ms/tok <= {GATE_D2A_MAX_MS_PER_TOK:.2f} ms/tok "
            f"({lat['speedup_vs_w2_x']:.2f}x vs 3.77 ms W2_LMHEAD)."
        )
    else:
        verdict = "NO_GO_W17CS064"
        action = (
            f"Rule-1 NO-GO: exact={exact_top1_pct:.2f}% (pass={passes_exact}), "
            f"mean_survivors={mean_surv:.1f} (pass={passes_surv}), "
            f"modeled={lat['modeled_ms_per_tok']:.3f} ms/tok (pass={passes_lat}). Keep W2_LMHEAD."
        )

    receipt: Dict[str, Any] = {
        "schema_version": "harmony.d2a.w17cs064_lmhead_receipt.v1",
        "source_tag": str(source_tag),
        "top_k": k,
        "actual_cert_size": actual_sz,
        "qwen4_248k_projected_size": qwen4_sz,
        "overall": {
            "n_tokens": tot_tokens,
            "exact_top1_match_pct": round(exact_top1_pct, 4),
            "exact_topk_match_pct": round(exact_topk_pct, 4),
            "max_logit_abs_err": max_logit_ulp_err,
            "cold_winner_tokens": tot_cold_wins,
            "cold_winner_exact_pct": round(100.0 * tot_cold_exact / tot_cold_wins, 4) if tot_cold_wins > 0 else 100.0,
            "survivors_mean": round(mean_surv, 3),
            "survivors_p95": round(p95_surv, 3),
            "survivors_max": max_surv,
        },
        "by_domain": by_domain,
        "sm8850_latency_model": lat,
        "gate_summary": {
            "hard_gate_exact_match_pct": GATE_D2A_EXACT_MATCH_PCT,
            "hard_gate_max_mean_survivors": GATE_D2A_MAX_MEAN_SURVIVORS,
            "hard_gate_max_ms_per_tok": GATE_D2A_MAX_MS_PER_TOK,
            "passes_exact_0ulp": passes_exact,
            "passes_survivors": passes_surv,
            "passes_latency": passes_lat,
            "verdict": verdict,
            "recommended_action": action,
        },
    }
    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    receipt["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return receipt


# =============================================================================
# 4. Synthetic Unit-Test Mode & Real Checkpoint CLI Mode
# =============================================================================

def generate_synthetic_lmhead_problem(
    *,
    vocab_size: int = 8192,
    hidden_dim: int = 256,
    hot_size: int = 512,
    intrinsic_rank: int = 48,
    residual_std: float = 0.035,
    tokens_per_domain: int = 20,
    seed: int = 20261221,
) -> Tuple[torch.Tensor, np.ndarray, Dict[str, torch.Tensor]]:
    """
    Generate a realistic low-rank + residual synthetic `lm_head` and 5-domain hidden states
    (EN, Arabic, Code, JSON, Math), explicitly ensuring Arabic & rare domains have cold-vocab
    winners to verify `0.00%` OOV and `100.00%` 0-ULP exactness.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Shared low-rank subspace (realistic of tied/distilled LLM output embeddings)
    u_true, _ = torch.linalg.qr(torch.randn((hidden_dim, intrinsic_rank), generator=gen), mode="reduced")
    coeffs = torch.randn((vocab_size, intrinsic_rank), generator=gen) * 1.0
    resid = torch.randn((vocab_size, hidden_dim), generator=gen) * float(residual_std)
    w = (coeffs @ u_true.T + resid).to(torch.float32)

    # Stratified hot IDs (0..hot_size-1)
    hot_ids = np.arange(hot_size, dtype=np.int32)
    rng = np.random.default_rng(int(seed) + 17)

    hidden_by_domain: Dict[str, torch.Tensor] = {}
    for d_idx, dom in enumerate(DOMAINS):
        hs = []
        for t in range(int(tokens_per_domain)):
            # Half hot winners, half cold winners (for Arabic: 80% cold winners to stress 0.00% OOV!)
            cold_prob = 0.80 if dom == "arabic" else 0.45
            if rng.random() < cold_prob:
                target_id = int(rng.integers(hot_size, vocab_size))
            else:
                target_id = int(rng.integers(0, hot_size))
            # Align h strongly with target row's subspace projection + small orthogonal noise
            w_t = w[target_id]
            h_vec = w_t / max(float(torch.linalg.vector_norm(w_t).item()), 1e-6)
            h_vec = h_vec * 3.5 + (u_true @ torch.randn((intrinsic_rank,), generator=gen)) * 0.45
            h_vec = h_vec + torch.randn((hidden_dim,), generator=gen) * 0.03
            hs.append(h_vec)
        hidden_by_domain[dom] = torch.stack(hs, dim=0)
    return w, hot_ids, hidden_by_domain


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="D2a W17CS064 0-ULP Rank-64 INT8 Cauchy-Schwarz lm_head Rule-1 Gate")
    ap.add_argument("--mode", choices=("synthetic_unit", "real_checkpoint"), default="synthetic_unit")
    ap.add_argument("--lm-head-pt", default=None, help="Path to saved lm_head.weight [V, D] .pt/.safetensors (real_checkpoint)")
    ap.add_argument("--hidden-pt", default=None, help="Path to domain-tagged hidden states .pt dict {dom: [N, D]}")
    ap.add_argument("--hot-size", type=int, default=DEFAULT_HOT_SIZE)
    ap.add_argument("--rank", type=int, default=W17CS_RANK)
    ap.add_argument("--basis-dtype", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--top-k", type=int, default=1)
    ap.add_argument("--save-cert", default=None, help="Optional binary W17CS064 sidecar output path")
    ap.add_argument("--out", default=None, help="Optional JSON receipt output path")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args(argv)

    if args.mode == "synthetic_unit":
        w, hot_ids, h_dom = generate_synthetic_lmhead_problem(seed=int(args.seed))
        src_tag = "synthetic_unit_test_only"
        dev = torch.device("cpu")
    else:
        if not args.lm_head_pt or not args.hidden_pt:
            raise SystemExit("--mode real_checkpoint requires --lm-head-pt and --hidden-pt")
        dev = torch.device(args.device)
        lp = Path(args.lm_head_pt)
        if lp.suffix == ".safetensors":
            from safetensors.torch import load_file  # noqa: WPS433
            sd = load_file(str(lp), device="cpu")
            w = next(v for k, v in sd.items() if "lm_head" in k or "output" in k or v.ndim == 2).to(dev)
        else:
            obj = torch.load(str(lp), map_location="cpu", weights_only=False)
            w = (obj["lm_head"] if isinstance(obj, dict) and "lm_head" in obj else obj).to(dev)
        h_raw = torch.load(str(args.hidden_pt), map_location="cpu", weights_only=False)
        h_dom = {str(k): v.float() for k, v in h_raw.items()}
        hot_ids = select_stratified_hot_ids(int(w.shape[0]), int(args.hot_size), lm_head_w=w)
        src_tag = f"real_checkpoint:{lp.name}"

    cert = build_w17cs064_certificate(
        w.to(dev),
        hot_ids=hot_ids,
        rank=int(args.rank),
        basis_dtype=str(args.basis_dtype),
        seed=int(args.seed),
    )
    if args.save_cert:
        save_w17cs064_sidecar(cert, args.save_cert)

    rec = evaluate_w17cs064_gate(cert, w.to(dev), h_dom, top_k=int(args.top_k), source_tag=src_tag)
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8", newline="\n")

    gs = rec["gate_summary"]
    ov = rec["overall"]
    lat = rec["sm8850_latency_model"]
    print(
        f"[D2a W17CS064 | {rec['source_tag']}] verdict={gs['verdict']} "
        f"exact={ov['exact_top1_match_pct']:.2f}% (0-ULP err={ov['max_logit_abs_err']:.1e}) "
        f"surv_mean/p95/max={ov['survivors_mean']:.1f}/{ov['survivors_p95']:.1f}/{ov['survivors_max']} "
        f"qwen4_cert={rec['qwen4_248k_projected_size']['total_cert_mib']:.2f} MiB "
        f"modeled={lat['modeled_ms_per_tok']:.3f} ms/tok ({lat['speedup_vs_w2_x']:.2f}x vs W2) "
        f"sha256={rec['receipt_sha256'][:16]}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
