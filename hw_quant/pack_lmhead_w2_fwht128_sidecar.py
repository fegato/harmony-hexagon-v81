#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/pack_lmhead_w2_fwht128_sidecar.py
==========================================

Opt-in `C2A` 2-Bit Lloyd-Max FWHT-128 LM-Head Shortlist Sidecar Packer
(`lm_head_2bit_fwht128.q4sc`, exact `127,636,480 B` = `121.72 MiB` for
`Qwen4-35B-A3B` `248,320 x 2,048`, ZERO padding).

Attribution:
  The 2-bit FWHT-128 nibble-LUT LM-head shortlist architecture is inspired by
  `abdelkareemkobo/hexengine` (MIT License). All code below is 100% clean-room
  Apache-2.0 implementation synchronized byte-for-byte with Hexagon DSP
  `dsp/q4_lmhead_w2.h` and `dsp/asm/hvx_lmhead_w2_v81.S`.

Binary ABI Contract (1:1 with `dsp/q4_lmhead_w2.h` / `#1536`):
  - `Q4_QT_HVX_W2_LMHEAD       = 65`
  - `Q4_TID_LM_HEAD_2BIT       = 8`
  - `Q4_LAYOUT_HVX_TILE128_W2  = 9`
  - `fwht_block_size           = 128`, `fwht_seed = 0` (pure orthonormal `H_128 / sqrt(128)`)
  - `scale_exp_bias            = 0` (standard IEEE-754 FP16 row RMS `sigma_v`)
  - 2-bit Gaussian Lloyd-Max code mapping (`q in {0, 1, 2, 3}`, `T = 0.98159882 * sigma_v`):
      * `q = 0`: `w <  -T`       -> `-1.51041761`
      * `q = 1`: `-T <= w <   0` -> `-0.45278003`
      * `q = 2`: ` 0 <= w <  +T` -> `+0.45278003`
      * `q = 3`: `w >= +T`       -> `+1.51041761`
  - Exact `TILE128` Payload (`V % 128 == 0`, `K % 128 == 0`, `byte_size = V*(K/4) + V*2`):
      * **Plane 0** (`offset = 0`, size `V * (K/4)` = `127,139,840 B`, 128B-aligned):
        `(V/128)` contiguous slabs of shape `[K/4, 128]` where byte
        `tile_t * (128 * K/4) + jb * 128 + r` packs 4 consecutive 2-bit weights of
        row `v = tile_t * 128 + r`:
          `lo4 = (q[v, 4*jb+0] & 3) | ((q[v, 4*jb+1] & 3) << 2)`
          `hi4 = (q[v, 4*jb+2] & 3) | ((q[v, 4*jb+3] & 3) << 2)`
          `byte = lo4 | (hi4 << 4)`
      * **Plane 1** (`offset = V * (K/4)`, size `V * 2` = `496,640 B`, 128B-aligned):
        Contiguous little-endian `uint16_t alpha_f16[V]` (row RMS `sigma_v`).

Supports extracting `lm_head` (`[V, K]`) from:
  1. Any Harmony `.q4rm` trunk (`tid=2` `W6_G64 TILE32` -> exact unrotate to `W_orig` -> FWHT-128), OR
  2. Any HuggingFace safetensors directory (`lm_head.weight` or `model.embed_tokens.weight` if tied).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
V4_DIR = THIS_DIR / "v4"
if str(V4_DIR) not in sys.path:
    sys.path.insert(0, str(V4_DIR))

import test_lm_head_w1_ceiling as lm_v4  # noqa: E402

# Exact ABI constants synchronized with `dsp/q4_lmhead_w2.h` (#1536)
Q4_QT_HVX_W2_LMHEAD = 65
Q4_TID_LM_HEAD_2BIT = 8
Q4_LAYOUT_HVX_TILE128_W2 = 9
Q4_LAYER_GLOBAL = 65535
Q4_MHINT_LM_HEAD = 1
Q4_TFLAG_PAGE_ALIGNED = 1 << 4
FWHT_BLOCK_128 = 128
TILE_ROWS = 128

# Optimal 4-level Gaussian Lloyd-Max centroids & threshold (Max 1960, exact match to DSP LUT)
LLOYDMAX_CENTROIDS = np.array([-1.51041761, -0.45278003, 0.45278003, 1.51041761], dtype=np.float32)
LLOYDMAX_THRESH = np.float32(0.98159882)
FP16_MIN_NORMAL = float(math.ldexp(1.0, -14))  # 6.103515625e-5


def make_hadamard_128_np() -> np.ndarray:
    """Pure orthonormal unsigned Walsh-Hadamard matrix `H_128 / sqrt(128)`."""
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return np.ascontiguousarray(h / np.float32(math.sqrt(128.0)), dtype=np.float32)


_H128_NP = make_hadamard_128_np()


def apply_fwht128_np(x_f32: np.ndarray) -> np.ndarray:
    """Apply block-128 orthonormal Walsh-Hadamard transform along the last axis."""
    orig = x_f32.shape
    k = int(orig[-1])
    if k % 128 != 0:
        raise ValueError(f"FWHT-128 requires K % 128 == 0, got K={k}")
    y = np.asarray(x_f32, dtype=np.float32).reshape(-1, k // 128, 128) @ _H128_NP
    return np.ascontiguousarray(y.reshape(orig), dtype=np.float32)


def expected_w2_tile128_bytes(v_rows: int, k_cols: int) -> Tuple[int, int, int]:
    """Return `(plane0_bytes, plane1_bytes, total_bytes)` for `TILE128` 2-bit LM-head layout."""
    if v_rows <= 0 or v_rows % TILE_ROWS != 0:
        raise ValueError(f"V must be a positive multiple of {TILE_ROWS}, got {v_rows}")
    if k_cols <= 0 or k_cols % FWHT_BLOCK_128 != 0:
        raise ValueError(f"K must be a positive multiple of {FWHT_BLOCK_128}, got {k_cols}")
    p0 = v_rows * (k_cols // 4)
    p1 = v_rows * 2
    return p0, p1, p0 + p1


@torch.no_grad()
def quantize_w2_lloydmax_chunk(
    w_rot128: torch.Tensor,  # [nv, K] float32 (already FWHT-128 rotated!)
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Quantize a chunk of `nv` rows (`nv % 128 == 0`) using exact `#1536` per-row Lloyd-Max rules:
      - `alpha_f16[v] = fp16(sqrt(max(mean(w_rot[v]^2), 1e-12)))` (flushing subnormals < 2^-14 to 0)
      - `sigma = fp32(alpha_f16[v])`, `T = 0.98159882 * sigma`
      - `q = 0` (`w < -T`), `1` (`-T <= w < 0`), `2` (`0 <= w < T`), `3` (`w >= T`)
    Returns `(packed_tile128_u8 [nv//128, K//4, 128], alpha_u16 [nv], sig_energy, nse_energy)`.
    """
    nv, k_cols = int(w_rot128.shape[0]), int(w_rot128.shape[1])
    if nv % TILE_ROWS != 0 or k_cols % FWHT_BLOCK_128 != 0:
        raise ValueError(f"Chunk shape ({nv}, {k_cols}) must be divisible by ({TILE_ROWS}, {FWHT_BLOCK_128})")

    wf = w_rot128.float()
    rms = torch.sqrt(wf.pow(2).mean(dim=1).clamp(min=1e-12))
    rms_clean = torch.where((rms > 0.0) & (rms < FP16_MIN_NORMAL), torch.zeros_like(rms), rms)
    alpha_f16 = rms_clean.to(torch.float16)
    sigma = alpha_f16.float()  # [nv]
    thresh = (float(LLOYDMAX_THRESH) * sigma).unsqueeze(1)  # [nv, 1]

    # Exact 4-level code boundaries:
    #   q=0: w < -T
    #   q=1: -T <= w < 0
    #   q=2: 0 <= w < +T
    #   q=3: w >= +T
    q = torch.empty((nv, k_cols), dtype=torch.uint8, device=wf.device)
    q.fill_(2)
    q = torch.where(wf < 0.0, torch.ones_like(q), q)
    q = torch.where(wf < -thresh, torch.zeros_like(q), q)
    q = torch.where(wf >= thresh, torch.full_like(q, 3), q)

    # Zero-scale rows force code=2? No, sigma=0 => dq=0 regardless; zero codes deterministically for hygiene
    zero_rows = (sigma == 0.0).unsqueeze(1)
    if bool(zero_rows.any().item()):
        q = torch.where(zero_rows, torch.zeros_like(q), q)

    # Compute exact chunk SQNR energy accumulators in FP64
    c_tbl = torch.from_numpy(LLOYDMAX_CENTROIDS).to(device=wf.device, dtype=torch.float32)
    dq = c_tbl[q.long()] * sigma.unsqueeze(1)
    sig_e = float(wf.double().pow(2).sum().item())
    nse_e = float((wf.double() - dq.double()).pow(2).sum().item())

    # Pack 4 weights/byte little-endian:
    #   lo4 = (q0 & 3) | ((q1 & 3) << 2)
    #   hi4 = (q2 & 3) | ((q3 & 3) << 2)
    #   byte = lo4 | (hi4 << 4)
    q4 = q.view(nv, k_cols // 4, 4)
    lo4 = (q4[:, :, 0] & 3) | ((q4[:, :, 1] & 3) << 2)
    hi4 = (q4[:, :, 2] & 3) | ((q4[:, :, 3] & 3) << 2)
    packed_row = (lo4 | (hi4 << 4)).cpu().numpy()  # [nv, K//4] uint8

    # Transpose each 128-row slab: [nv//128, 128, K//4] -> [nv//128, K//4, 128]
    tile128 = np.ascontiguousarray(
        packed_row.reshape(nv // TILE_ROWS, TILE_ROWS, k_cols // 4).transpose(0, 2, 1),
        dtype=np.uint8,
    )
    alpha_u16 = np.ascontiguousarray(alpha_f16.cpu().numpy()).view(np.uint16)
    return tile128, alpha_u16, sig_e, nse_e


def unpack_w2_tile128_payload(
    raw_bytes: bytes,
    v_rows: int,
    k_cols: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inverse of `TILE128` packing: returns `(q_codes [V, K] uint8 in 0..3, sigma_f32 [V] float32)`.
    """
    p0, p1, tot = expected_w2_tile128_bytes(v_rows, k_cols)
    if len(raw_bytes) < tot:
        raise ValueError(f"Payload too short: {len(raw_bytes)} < {tot}")
    tiles = np.frombuffer(raw_bytes[:p0], dtype=np.uint8).reshape(v_rows // TILE_ROWS, k_cols // 4, TILE_ROWS)
    # Untranspose [V//128, K//4, 128] -> [V, K//4]
    b_row = tiles.transpose(0, 2, 1).reshape(v_rows, k_cols // 4)
    q = np.empty((v_rows, k_cols), dtype=np.uint8)
    q[:, 0::4] = b_row & np.uint8(0x03)
    q[:, 1::4] = (b_row >> np.uint8(2)) & np.uint8(0x03)
    q[:, 2::4] = (b_row >> np.uint8(4)) & np.uint8(0x03)
    q[:, 3::4] = (b_row >> np.uint8(6)) & np.uint8(0x03)
    alpha_u16 = np.frombuffer(raw_bytes[p0 : p0 + p1], dtype="<u2")
    sigma_f32 = alpha_u16.view("<f2").astype(np.float32).copy()
    return q, sigma_f32


def dequantize_w2_tile128(raw_bytes: bytes, v_rows: int, k_cols: int) -> np.ndarray:
    """Reconstruct exact FP32 Lloyd-Max `W_hat_rot128 [V, K]` from packed `TILE128` bytes."""
    q, sigma_f32 = unpack_w2_tile128_payload(raw_bytes, v_rows, k_cols)
    return (LLOYDMAX_CENTROIDS[q] * sigma_f32[:, None]).astype(np.float32)


def build_vlutvvb_u8_tables(x_rot128: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Bit-exact Python mirror of `q4_w2_lmhead_build_lut_u8()` in `dsp/q4_lmhead_w2.h`:
      - `max_pair = max_p(|x_rot[2p]| + |x_rot[2p+1]|) * 1.51041761f`
      - `inv_scale = max_pair / 127.0f`, `scale_x = 127.0f / max_pair`
      - Antisymmetric round-half-away-from-zero for `n in 0..7`:
          `qi = int(v + 0.5) if v >= 0 else int(v - 0.5)`, clamped `[-127, +127]`
          `lut_u8[p, n] = qi + 128`, `lut_u8[p, 15 - n] = -qi + 128`
    Returns `(lut_u8 [K//2, 16] uint8, inv_scale float)`.
    """
    x = np.asarray(x_rot128, dtype=np.float32).reshape(-1)
    k = int(x.shape[0])
    if k % 2 != 0:
        raise ValueError(f"Expected even K, got {k}")
    n_pairs = k // 2
    x0 = x[0::2]
    x1 = x[1::2]
    max_pair = np.float32(np.max(np.abs(x0) + np.abs(x1)) * LLOYDMAX_CENTROIDS[3])
    if not (float(max_pair) > 1e-30):
        return np.full((n_pairs, 16), 128, dtype=np.uint8), 0.0
    inv_scale = np.float32(max_pair / np.float32(127.0))
    scale_x = np.float32(np.float32(127.0) / max_pair)
    x0s = x0 * scale_x
    x1s = x1 * scale_x

    idx8 = np.arange(8, dtype=np.int32)
    c0 = LLOYDMAX_CENTROIDS[idx8 & 3][None, :]
    c1 = LLOYDMAX_CENTROIDS[(idx8 >> 2) & 3][None, :]
    v = x0s[:, None] * c0 + x1s[:, None] * c1  # [K//2, 8] float32
    qi = np.where(v >= 0.0, v + np.float32(0.5), v - np.float32(0.5)).astype(np.int32)
    qi = np.clip(qi, -127, 127)

    lut_u8 = np.empty((n_pairs, 16), dtype=np.uint8)
    lut_u8[:, :8] = (qi + 128).astype(np.uint8)
    lut_u8[:, 15:7:-1] = (-qi + 128).astype(np.uint8)
    return lut_u8, float(inv_scale)


@torch.no_grad()
def score_w2_tile128_vlut_ref(
    raw_bytes: bytes,
    v_rows: int,
    k_cols: int,
    x_orig_batch: np.ndarray,  # [B, K] float32 unrotated hidden states
    *,
    device: torch.device = torch.device("cpu"),
    tile_chunk: int = 64,
) -> np.ndarray:
    """
    Bit-exact simulation of `q4_w2_lmhead_tile128_k1_ref` + `q4_w2_lmhead_scale_128_ref`
    directly on packed `TILE128` bytes (0-ULP integer LUT match to Hexagon `V6_vlutvvb`!).
    Returns `[B, V]` float32 scores.
    """
    p0, p1, _ = expected_w2_tile128_bytes(v_rows, k_cols)
    n_tiles = v_rows // TILE_ROWS
    k_bytes = k_cols // 4
    tiles_np = np.frombuffer(raw_bytes[:p0], dtype=np.uint8).reshape(n_tiles, k_bytes, TILE_ROWS)
    sigma_np = np.frombuffer(raw_bytes[p0 : p0 + p1], dtype="<u2").view("<f2").astype(np.float32)

    x_b = np.asarray(x_orig_batch, dtype=np.float32)
    if x_b.ndim == 1:
        x_b = x_b[None, :]
    n_batch = int(x_b.shape[0])
    x_rot = apply_fwht128_np(x_b)  # [B, K]
    bias_i32 = int((k_cols // 2) * 128)

    # Pre-build exact uint8 LUTs for all B tokens: lut_lo/hi [B, K//4, 16]
    lut_lo_list: List[np.ndarray] = []
    lut_hi_list: List[np.ndarray] = []
    inv_scales = np.empty((n_batch,), dtype=np.float32)
    for bi in range(n_batch):
        lut_u8, inv_s = build_vlutvvb_u8_tables(x_rot[bi])
        lut_lo_list.append(lut_u8[0::2])
        lut_hi_list.append(lut_u8[1::2])
        inv_scales[bi] = np.float32(inv_s)

    lut_lo_t = torch.from_numpy(np.stack(lut_lo_list, axis=0)).to(device=device, dtype=torch.int32)  # [B, K//4, 16]
    lut_hi_t = torch.from_numpy(np.stack(lut_hi_list, axis=0)).to(device=device, dtype=torch.int32)  # [B, K//4, 16]
    jb_idx = torch.arange(k_bytes, device=device, dtype=torch.long).view(1, k_bytes, 1)

    acc_all = np.empty((n_batch, v_rows), dtype=np.int32)
    for t0 in range(0, n_tiles, tile_chunk):
        t1 = min(t0 + tile_chunk, n_tiles)
        nt = t1 - t0
        slab = torch.from_numpy(tiles_np[t0:t1].copy()).to(device=device)  # [nt, K//4, 128] uint8
        lo4 = (slab & 0x0F).long()  # [nt, K//4, 128]
        hi4 = (slab >> 4).long()    # [nt, K//4, 128]
        for bi in range(n_batch):
            # Exact integer unsigned sum matching `q4_w2_lmhead_tile128_k1_ref`
            s_lo = lut_lo_t[bi][jb_idx, lo4].sum(dim=1)  # [nt, 128] int64/int32
            s_hi = lut_hi_t[bi][jb_idx, hi4].sum(dim=1)  # [nt, 128]
            acc_chunk = (s_lo + s_hi - bias_i32).to(torch.int32).cpu().numpy().reshape(nt * TILE_ROWS)
            acc_all[bi, t0 * TILE_ROWS : t1 * TILE_ROWS] = acc_chunk

    return (acc_all.astype(np.float32) * sigma_np[None, :] * inv_scales[:, None]).astype(np.float32)


def audit_fp16_scales_u16(alpha_u16: np.ndarray) -> Dict[str, Any]:
    u = np.asarray(alpha_u16, dtype=np.uint16).ravel()
    exp = (u & np.uint16(0x7C00)) >> np.uint16(10)
    mant = u & np.uint16(0x03FF)
    nan_cnt = int(np.sum((exp == 31) & (mant != 0)))
    inf_cnt = int(np.sum((exp == 31) & (mant == 0)))
    sub_cnt = int(np.sum((exp == 0) & (mant != 0)))
    zero_cnt = int(np.sum((exp == 0) & (mant == 0)))
    vals = u.view("<f2").astype(np.float32)
    nz = vals[vals > 0.0]
    return {
        "total": int(u.size),
        "nan": nan_cnt,
        "inf": inf_cnt,
        "overflow": inf_cnt,
        "zero": zero_cnt,
        "subnormal": sub_cnt,
        "nan_or_inf": nan_cnt + inf_cnt,
        "nz_min": float(nz.min()) if nz.size else 0.0,
        "nz_max": float(nz.max()) if nz.size else 0.0,
    }


def _write_sidecar_atomic(
    out_q4sc: Path,
    plane0_chunks: Sequence[np.ndarray],
    alpha_u16_all: np.ndarray,
    *,
    v_rows: int,
    k_cols: int,
    sqnr_db: float,
    source_desc: str,
) -> Dict[str, Any]:
    p0_b, p1_b, tot_b = expected_w2_tile128_bytes(v_rows, k_cols)
    scale_audit = audit_fp16_scales_u16(alpha_u16_all)
    if scale_audit["nan_or_inf"] != 0 or scale_audit["subnormal"] != 0:
        raise RuntimeError(f"Failed FP16 scale audit on W2 LM-head sidecar: {scale_audit}")

    out_q4sc = Path(out_q4sc)
    out_q4sc.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_q4sc.with_suffix(out_q4sc.suffix + ".tmp")

    h = hashlib.sha256()
    written = 0
    with tmp_p.open("wb") as f:
        for ch in plane0_chunks:
            b = np.ascontiguousarray(ch, dtype=np.uint8).tobytes()
            f.write(b)
            h.update(b)
            written += len(b)
        if written != p0_b:
            raise RuntimeError(f"Plane-0 size mismatch: wrote {written} != {p0_b}")
        b_s = np.ascontiguousarray(alpha_u16_all, dtype="<u2").tobytes()
        if len(b_s) != p1_b:
            raise RuntimeError(f"Plane-1 size mismatch: {len(b_s)} != {p1_b}")
        f.write(b_s)
        h.update(b_s)
        written += len(b_s)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp_p, out_q4sc)
    if written != tot_b or out_q4sc.stat().st_size != tot_b:
        raise RuntimeError(f"Sidecar size mismatch: {written} != {tot_b}")

    sha_hex = h.hexdigest()
    entry = {
        "name": "output.lm_head_2bit_fwht128",
        "tid": Q4_TID_LM_HEAD_2BIT,
        "layer": Q4_LAYER_GLOBAL,
        "region_hint": Q4_MHINT_LM_HEAD,
        "shape": [int(v_rows), int(k_cols)],
        "ggml_dims": [int(k_cols), int(v_rows)],
        "fmt": "W2_LMHEAD_LLOYDMAX",
        "fmt_id": Q4_QT_HVX_W2_LMHEAD,
        "layout_mode": Q4_LAYOUT_HVX_TILE128_W2,
        "scale_exp_bias": 0,
        "fwht": FWHT_BLOCK_128,
        "fwht_seed": 0,
        "flags": Q4_TFLAG_PAGE_ALIGNED,
        "plane_off": [0, int(p0_b)],
        "plane_size": [int(p0_b), int(p1_b)],
        "lloydmax_centroids": [round(float(c), 8) for c in LLOYDMAX_CENTROIDS.tolist()],
        "lloydmax_threshold": round(float(LLOYDMAX_THRESH), 8),
        "attribution": "2-bit FWHT-128 nibble-LUT shortlist inspired by abdelkareemkobo/hexengine (MIT).",
        "source_kind": source_desc,
        "sqnr_db": round(float(sqnr_db), 3),
        "scale_audit": scale_audit,
        "offset": 0,
        "nbytes": int(tot_b),
        "sha256": sha_hex,
    }
    json_p = Path(str(out_q4sc) + ".json")
    sha_p = Path(str(out_q4sc) + ".sha256")
    json_p.write_text(json.dumps([entry], indent=2) + "\n", encoding="utf-8", newline="\n")
    sha_p.write_text(f"{sha_hex}  {out_q4sc.name}\n", encoding="utf-8", newline="\n")
    return entry


@torch.no_grad()
def pack_lmhead_w2_from_matrix(
    w_orig: np.ndarray,  # [V, K] float16/float32 unrotated lm_head
    out_q4sc: Path,
    *,
    device: torch.device = torch.device("cpu"),
    chunk_rows: int = 8192,
    source_desc: str = "matrix",
) -> Dict[str, Any]:
    """Pack an in-memory unrotated `[V, K]` `lm_head` matrix into `lm_head_2bit_fwht128.q4sc`."""
    v_rows, k_cols = int(w_orig.shape[0]), int(w_orig.shape[1])
    expected_w2_tile128_bytes(v_rows, k_cols)
    chunk_rows = max(TILE_ROWS, (chunk_rows // TILE_ROWS) * TILE_ROWS)

    h128 = torch.from_numpy(_H128_NP).to(device=device, dtype=torch.float32)
    plane0_chunks: List[np.ndarray] = []
    alpha_chunks: List[np.ndarray] = []
    sig_tot = 0.0
    nse_tot = 0.0

    for r0 in range(0, v_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, v_rows)
        wc = torch.from_numpy(np.asarray(w_orig[r0:r1], dtype=np.float32)).to(device=device, dtype=torch.float32)
        wc_rot128 = (wc.view(-1, k_cols // 128, 128) @ h128).view(r1 - r0, k_cols)
        tile_u8, a_u16, se, ne = quantize_w2_lloydmax_chunk(wc_rot128)
        plane0_chunks.append(tile_u8)
        alpha_chunks.append(a_u16)
        sig_tot += se
        nse_tot += ne

    sqnr_db = 10.0 * math.log10((sig_tot + 1e-30) / (nse_tot + 1e-30))
    alpha_all = np.concatenate(alpha_chunks, axis=0)
    return _write_sidecar_atomic(
        out_q4sc, plane0_chunks, alpha_all,
        v_rows=v_rows, k_cols=k_cols, sqnr_db=sqnr_db, source_desc=source_desc,
    )


@torch.no_grad()
def pack_lmhead_w2_from_q4rm(
    q4rm_path: Path,
    out_q4sc: Path,
    *,
    device: torch.device = torch.device("cpu"),
    chunk_rows: int = 8192,
) -> Dict[str, Any]:
    """Stream `tid=2` (`W6_G64 TILE32`) `lm_head` directly from a Harmony `.q4rm` -> `lm_head_2bit_fwht128.q4sc`."""
    descs = lm_v4.read_lm_head_descriptors(q4rm_path)
    d2 = descs[2]
    assert d2["qtype"] == 41 and d2["layout_mode"] == 5, f"Expected W6_G64 TILE32 tid=2, got {d2}"
    v_rows, k_cols = int(d2["n_rows"]), int(d2["k_cols"])
    exp_bias = int(d2["scale_exp_bias"])
    apply_sign = bool((d2["flags"] & 0x80) != 0)
    expected_w2_tile128_bytes(v_rows, k_cols)
    chunk_rows = max(TILE_ROWS, (chunk_rows // TILE_ROWS) * TILE_ROWS)

    h64 = torch.from_numpy(lm_v4._H64_NP).to(device=device, dtype=torch.float32)
    s64 = torch.from_numpy(lm_v4._S64_NP).to(device=device, dtype=torch.float32) if apply_sign else None
    h128 = torch.from_numpy(_H128_NP).to(device=device, dtype=torch.float32)

    plane0_chunks: List[np.ndarray] = []
    alpha_chunks: List[np.ndarray] = []
    sig_tot = 0.0
    nse_tot = 0.0

    with q4rm_path.open("rb") as f:
        f.seek(d2["file_offset"])
        for r0 in range(0, v_rows, chunk_rows):
            nr = min(chunk_rows, v_rows - r0)
            n_bytes = (nr // 32) * 25 * k_cols
            buf = np.frombuffer(f.read(n_bytes), dtype=np.uint8)
            wf_rot64 = lm_v4.dequant_w6_g64_tile32_chunk(buf, nr, k_cols, exp_bias)
            wc_rot64 = torch.from_numpy(wf_rot64).to(device=device, dtype=torch.float32)
            # Exact inverse FWHT-64 -> unrotated W_orig -> pure unsigned FWHT-128!
            wc_orig = (wc_rot64.view(nr, k_cols // 64, 64) @ h64)
            if s64 is not None:
                wc_orig = wc_orig * s64
            wc_orig = wc_orig.view(nr, k_cols)
            wc_rot128 = (wc_orig.view(nr, k_cols // 128, 128) @ h128).view(nr, k_cols)

            tile_u8, a_u16, se, ne = quantize_w2_lloydmax_chunk(wc_rot128)
            plane0_chunks.append(tile_u8)
            alpha_chunks.append(a_u16)
            sig_tot += se
            nse_tot += ne

    sqnr_db = 10.0 * math.log10((sig_tot + 1e-30) / (nse_tot + 1e-30))
    alpha_all = np.concatenate(alpha_chunks, axis=0)
    return _write_sidecar_atomic(
        out_q4sc, plane0_chunks, alpha_all,
        v_rows=v_rows, k_cols=k_cols, sqnr_db=sqnr_db, source_desc="q4rm_w6_g64",
    )


def pack_lmhead_w2_from_hf_dir(
    hf_dir: Path,
    out_q4sc: Path,
    *,
    device: torch.device = torch.device("cpu"),
    chunk_rows: int = 8192,
) -> Dict[str, Any]:
    """Load `lm_head.weight` (or tied `model.embed_tokens.weight`) from HF safetensors -> `.q4sc`."""
    from safetensors import safe_open  # noqa: WPS433

    idx_p = hf_dir / "model.safetensors.index.json"
    st_candidates: List[Path] = []
    target_key: Optional[str] = None
    if idx_p.is_file():
        wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        for cand in ("lm_head.weight", "model.embed_tokens.weight"):
            if cand in wmap:
                target_key = cand
                st_candidates = [hf_dir / wmap[cand]]
                break
    if not st_candidates:
        st_candidates = sorted(hf_dir.glob("*.safetensors"))

    for st_p in st_candidates:
        with safe_open(str(st_p), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for cand in ([target_key] if target_key else ["lm_head.weight", "model.embed_tokens.weight"]):
                if cand and cand in keys:
                    w_t = f.get_tensor(cand).float().numpy()
                    return pack_lmhead_w2_from_matrix(
                        w_t, out_q4sc, device=device, chunk_rows=chunk_rows, source_desc=f"hf_safetensors:{cand}"
                    )
    raise FileNotFoundError(f"Could not find lm_head.weight in HF dir: {hf_dir}")


def verify_w2_sidecar_readback(q4sc_path: Path) -> Dict[str, Any]:
    """Read back `.q4sc` + `.q4sc.json` + `.q4sc.sha256` and validate SHA-256, layout, and scale audit."""
    q4sc_path = Path(q4sc_path)
    json_p = Path(str(q4sc_path) + ".json")
    entries = json.loads(json_p.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or len(entries) != 1:
        raise ValueError(f"Expected 1 entry in {json_p}, got {len(entries)}")
    e = entries[0]
    v_rows, k_cols = int(e["shape"][0]), int(e["shape"][1])
    p0_b, p1_b, tot_b = expected_w2_tile128_bytes(v_rows, k_cols)
    raw = q4sc_path.read_bytes()
    if len(raw) != tot_b or int(e["nbytes"]) != tot_b:
        raise ValueError(f"Byte size mismatch: file={len(raw)}, json={e['nbytes']}, expected={tot_b}")
    got_sha = hashlib.sha256(raw).hexdigest()
    if got_sha != e["sha256"]:
        raise ValueError(f"SHA-256 mismatch: got={got_sha}, expected={e['sha256']}")
    if int(e["tid"]) != Q4_TID_LM_HEAD_2BIT or int(e["fmt_id"]) != Q4_QT_HVX_W2_LMHEAD:
        raise ValueError(f"Unexpected ABI IDs: tid={e['tid']} fmt_id={e['fmt_id']}")
    if int(e["layout_mode"]) != Q4_LAYOUT_HVX_TILE128_W2 or int(e["fwht"]) != FWHT_BLOCK_128:
        raise ValueError(f"Unexpected layout/fwht: layout={e['layout_mode']} fwht={e['fwht']}")
    alpha_u16 = np.frombuffer(raw[p0_b : p0_b + p1_b], dtype="<u2")
    sa = audit_fp16_scales_u16(alpha_u16)
    if sa["nan_or_inf"] != 0 or sa["subnormal"] != 0:
        raise ValueError(f"Non-clean FP16 scale audit on readback: {sa}")
    return {
        "status": "PASS",
        "bytes": tot_b,
        "mib": round(tot_b / (1024.0 ** 2), 3),
        "sha256": got_sha,
        "scale_audit": sa,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pack 2-bit Lloyd-Max FWHT-128 LM-head sidecar (lm_head_2bit_fwht128.q4sc, 121.72 MiB)."
    )
    ap.add_argument("--q4rm", type=Path, default=None, help="Source Harmony .q4rm containing tid=2 W6_G64 lm_head")
    ap.add_argument("--hf-dir", type=Path, default=None, help="Source HF safetensors directory containing lm_head.weight")
    ap.add_argument("--out", type=Path, default=Path("lm_head_2bit_fwht128.q4sc"), help="Output .q4sc path")
    ap.add_argument("--device", type=str, default="auto", help="Compute device: auto/cuda/cpu")
    ap.add_argument("--chunk-rows", type=int, default=8192, help="Rows per quantization chunk (multiple of 128)")
    ap.add_argument("--no-verify", action="store_true", help="Skip readback SHA-256 & scale audit verification")
    ap.add_argument("--dry-run", action="store_true", help="Print exact ABI constants & 248320x2048 byte layout and exit")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.dry_run:
        p0, p1, tot = expected_w2_tile128_bytes(248320, 2048)
        print(json.dumps({
            "mode": "dry_run",
            "Q4_QT_HVX_W2_LMHEAD": Q4_QT_HVX_W2_LMHEAD,
            "Q4_TID_LM_HEAD_2BIT": Q4_TID_LM_HEAD_2BIT,
            "Q4_LAYOUT_HVX_TILE128_W2": Q4_LAYOUT_HVX_TILE128_W2,
            "fwht_block_size": FWHT_BLOCK_128,
            "fwht_seed": 0,
            "scale_exp_bias": 0,
            "plane0_bytes": p0,
            "plane1_bytes": p1,
            "total_bytes": tot,
            "total_mib": round(tot / (1024.0 ** 2), 3),
        }, indent=2))
        return 0

    if args.q4rm is None and args.hf_dir is None:
        ap.error("Provide --q4rm or --hf-dir (or --dry-run)")

    dev = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    t0 = time.perf_counter()
    if args.q4rm is not None:
        entry = pack_lmhead_w2_from_q4rm(args.q4rm, args.out, device=dev, chunk_rows=args.chunk_rows)
    else:
        assert args.hf_dir is not None
        entry = pack_lmhead_w2_from_hf_dir(args.hf_dir, args.out, device=dev, chunk_rows=args.chunk_rows)
    rb = None if args.no_verify else verify_w2_sidecar_readback(args.out)
    print(json.dumps({
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "entry": entry,
        "readback": rb,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
