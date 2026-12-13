#!/usr/bin/env python3
"""
test_kvarn_k4v2_ceiling.py — Rule #1 / Rule #2 Real-Data Ceiling Proof for
`KVarN K4V2` (`huawei-csl/KVarN`, arXiv:2606.03458) on Qwen4-35B-A3B QSA.

Evaluates whether `KVarN K4V2` (Hadamard rotation + 16-iter log-domain Sinkhorn
dual-scaling variance normalization + asymmetric RTN K4V2, at G=64 and G=128)
clears the V5-Gate-3 bar against live Harmony `K8V4_G64` and exact `FP16` across
`4K`, `16K`, and `32K` long-context sequences using REAL `Qwen4-35B-A3B` QSA
projections (`W_Q, W_K, W_V, W_O, q_norm, k_norm, kv_v_center`) from `.q4rm`
across real early/mid/late QSA layers (`L3`, `L19`, `L39`) and real golden
QSA activation statistics (`models/golden/`).

Evaluates BOTH:
  1. Full dense causal attention (`4K`, `16K`, `32K`)
  2. Harmony QSA Top-2048 (`512 x R=4` blocks) sparse attention (`4K`, `16K`, `32K`)
  3. Adversarial extreme-sink & competing-needle stress test (`16K`)

Also performs exact Rule #2 byte-level & SM8850 hardware accounting for Qwen4's
2-KV-head x 256-dim (`512` K dims + `512` V dims) geometry, `137.50 MiB` Tier-1
DMA-BUF hot-ring + `4,096`-block gather arena, `1M`-token (`11`-layer) `4 KiB`-
aligned `R=4` UFS 4.1 spill footprint, and UFS cold-fetch read amplification.

Usage:
  python hw_quant/v4/test_kvarn_k4v2_ceiling.py --selftest
  python hw_quant/v4/test_kvarn_k4v2_ceiling.py \\
      --q4rm hw_quant/out_v4/Qwen4-35B-A3B-Harmony-V4_fitq_10g_base.q4rm \\
      --out-json hw_quant/v4/kvarn_k4v2_ceiling_report.json

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
HW_QUANT_DIR = THIS_DIR.parent
REPO_ROOT = HW_QUANT_DIR.parent

# Harmony Q4RM constants (include/q4_format.h)
Q4_MAGIC_RM = 0x4D523451
Q4_FORMAT_VERSION = 0x00010000
_TDESC_FMT = "<QQ4I6I6I4I4H4BIb15B"
assert struct.calcsize(_TDESC_FMT) == 128

# Qwen4-35B-A3B QSA geometry (dsp/qsa_attn.c)
N_Q_HEADS = 16
N_KV_HEADS = 2
GQA_GROUP = N_Q_HEADS // N_KV_HEADS  # 8
HEAD_DIM = 256
KV_DIM_TOTAL = N_KV_HEADS * HEAD_DIM  # 512 (per K or per V)
N_ROT = 64
ROPE_THETA = 1.0e7
ATTN_SCALE = 1.0 / math.sqrt(float(HEAD_DIM))  # 0.0625
QSA_R_BLOCK = 4
QSA_SPARSE_BUDGET = 2048  # 512 x R=4 blocks
QSA_KV_LAYERS = 11  # 10 trunk QSA (L3..L39) + 1 MTP (L40)
TIER1_DMABUF_BYTES = int(137.50 * 1024 * 1024)  # 144,179,200 B
GATHER_ARENA_BLOCKS = 4096
ONE_M_TOKS = 1048576

# V5-Gate-3 hard acceptance thresholds
GATE3_MAX_KL = 0.005
GATE3_MIN_COS = 0.999
GATE3_TARGET_DENSITY_VS_K8V4 = 2.8  # nominal KVarN K4V2 target in V5 spec


# =============================================================================
# 1. Exact Harmony `.q4rm` QSA Weight Loader & Golden Verification
# =============================================================================

def make_hadamard_np(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(float(n))).astype(np.float32)


_H64_NP = make_hadamard_np(64)
_H256_NP = make_hadamard_np(256)


def _dequant_q8_g64_tile32(raw_u8: np.ndarray, n_rows: int, n_cols: int, exp_bias: int) -> np.ndarray:
    nt = n_rows // 32
    inv_sh = np.float32(math.ldexp(1.0, -int(exp_bias)))
    raw = raw_u8.reshape(nt, 33 * n_cols)
    q = raw[:, :32 * n_cols].view(np.int8).reshape(n_rows, n_cols // 64, 64).astype(np.float32)
    s = (np.ascontiguousarray(raw[:, 32 * n_cols:]).view("<f2").astype(np.float32) * inv_sh).reshape(
        n_rows, n_cols // 64, 1
    )
    return (q * s).reshape(n_rows, n_cols)


def _dequant_w6_g64_tile32(raw_u8: np.ndarray, n_rows: int, n_cols: int, exp_bias: int) -> np.ndarray:
    nt = n_rows // 32
    inv_sh = np.float32(math.ldexp(1.0, -int(exp_bias)))
    raw = raw_u8.reshape(nt, 25 * n_cols)
    l4 = raw[:, :16 * n_cols].reshape(nt, 32, n_cols // 256, 128)
    lo = np.stack([l4 & np.uint8(0x0F), l4 >> np.uint8(4)], axis=3).reshape(n_rows, n_cols)
    h2 = raw[:, 16 * n_cols:24 * n_cols].reshape(nt, 32, n_cols // 512, 128)
    hi = np.stack([(h2 >> np.uint8(2 * i)) & np.uint8(0x03) for i in range(4)], axis=3).reshape(n_rows, n_cols)
    q = (lo | (hi << np.uint8(4))).reshape(n_rows, n_cols // 64, 64).astype(np.float32)
    s = (np.ascontiguousarray(raw[:, 24 * n_cols:]).view("<f2").astype(np.float32) * inv_sh).reshape(
        n_rows, n_cols // 64, 1
    )
    return ((np.float32(2.0) * q - np.float32(63.0)) * s).reshape(n_rows, n_cols)


@dataclass
class QSALayerWeights:
    layer_id: int
    w_q: np.ndarray        # [8192, 2048] interleaved [16, 2, 256] (Q, gate)
    w_k: np.ndarray        # [512, 2048]
    w_v: np.ndarray        # [512, 2048]
    w_o: np.ndarray        # [2048, 4096]
    q_norm: np.ndarray     # [256] effective RMSNorm gain (already includes +1 if np1)
    k_norm: np.ndarray     # [256] effective RMSNorm gain (already includes +1 if np1)
    v_center: np.ndarray   # [2, 256] calibrated kv_v_center


def load_qsa_layers_from_q4rm(q4rm_path: Path, layer_ids: Sequence[int]) -> Dict[int, QSALayerWeights]:
    """Load exact dequantized QSA weights for requested layer IDs from a `.q4rm` file."""
    target_set = set(int(x) for x in layer_ids)
    descs: Dict[int, Dict[int, Dict[str, Any]]] = {}
    with q4rm_path.open("rb") as f:
        hdr = f.read(4096)
        magic, ver, hbytes = struct.unpack_from("<III", hdr, 0)
        if magic != Q4_MAGIC_RM or ver != Q4_FORMAT_VERSION or hbytes != 4096:
            raise ValueError(f"Invalid Q4RM header in {q4rm_path}")
        segs = struct.unpack_from("<16Q", hdr, 192)
        tdir_off, tcnt = segs[0], segs[1]
        f.seek(tdir_off)
        traw = f.read(tcnt * 128)
        for i in range(tcnt):
            td = struct.unpack_from(_TDESC_FMT, traw, i * 128)
            tid, lid = int(td[22]), int(td[23])
            if lid in target_set and tid in (40, 41, 42, 43, 44, 45, 50):
                descs.setdefault(lid, {})[tid] = {
                    "fo": int(td[0]),
                    "bs": int(td[1]),
                    "k": int(td[2]),
                    "n": int(td[3]),
                    "qt": int(td[24]),
                    "fwht": int(td[25]),
                    "lmode": int(td[26]),
                    "flags": int(td[18]),
                    "ebias": int(td[31]),
                }

        out: Dict[int, QSALayerWeights] = {}
        for lid in layer_ids:
            if lid not in descs:
                raise KeyError(f"Layer {lid} QSA tensors not found in {q4rm_path}")
            dl = descs[lid]
            for req in (40, 41, 42, 43, 44, 45, 50):
                if req not in dl:
                    raise KeyError(f"Layer {lid} missing tid={req} in {q4rm_path}")

            def _read_tensor(d: Dict[str, Any]) -> np.ndarray:
                f.seek(d["fo"])
                raw = np.frombuffer(f.read(d["bs"]), dtype=np.uint8)
                if d["qt"] == 0:
                    return np.frombuffer(raw, dtype="<f4").copy()
                if d["lmode"] != 5:
                    raise ValueError(f"Expected TILE32 (lmode=5), got {d}")
                if d["qt"] == 40:
                    w = _dequant_q8_g64_tile32(raw, d["n"], d["k"], d["ebias"])
                elif d["qt"] == 41:
                    w = _dequant_w6_g64_tile32(raw, d["n"], d["k"], d["ebias"])
                else:
                    raise ValueError(f"Unsupported qtype={d['qt']} for QSA tensor")
                if d["fwht"] == 64:
                    w = (w.reshape(-1, d["k"] // 64, 64) @ _H64_NP).reshape(d["n"], d["k"])
                return np.ascontiguousarray(w, dtype=np.float32)

            qn_raw = _read_tensor(dl[43])
            kn_raw = _read_tensor(dl[44])
            qn = (1.0 + qn_raw) if (dl[43]["flags"] & 0x40) else qn_raw
            kn = (1.0 + kn_raw) if (dl[44]["flags"] & 0x40) else kn_raw
            vc = _read_tensor(dl[50]).reshape(N_KV_HEADS, HEAD_DIM)
            out[lid] = QSALayerWeights(
                layer_id=lid,
                w_q=_read_tensor(dl[40]),
                w_k=_read_tensor(dl[41]),
                w_v=_read_tensor(dl[42]),
                w_o=_read_tensor(dl[45]),
                q_norm=qn.astype(np.float32),
                k_norm=kn.astype(np.float32),
                v_center=vc.astype(np.float32),
            )
    return out


def verify_l3_against_golden(w_l3: QSALayerWeights, golden_dir: Path) -> Optional[Dict[str, float]]:
    """Verify exact single-token QSA forward math against real golden L3 tensors."""
    in_p = golden_dir / "tok1_layer3_qsa_in.f32"
    out_p = golden_dir / "tok1_layer3_qsa_out.f32"
    if not (in_p.is_file() and out_p.is_file()):
        return None
    x = np.fromfile(in_p, dtype="<f4")
    y_ref = np.fromfile(out_p, dtype="<f4")
    qg = (w_l3.w_q @ x).reshape(N_Q_HEADS, 2, HEAD_DIM)
    gate = qg[:, 1, :]
    v = (w_l3.w_v @ x).reshape(N_KV_HEADS, HEAD_DIM)
    v_rep = np.repeat(v, GQA_GROUP, axis=0)
    gated = v_rep * (1.0 / (1.0 + np.exp(-gate)))
    y = w_l3.w_o @ gated.reshape(N_Q_HEADS * HEAD_DIM)
    cos = float(np.dot(y, y_ref) / (np.linalg.norm(y) * np.linalg.norm(y_ref) + 1e-12))
    rel_l2 = float(np.linalg.norm(y - y_ref) / (np.linalg.norm(y_ref) + 1e-12))
    return {"tok1_l3_cos": round(cos, 6), "tok1_l3_rel_l2": round(rel_l2, 6)}


# =============================================================================
# 2. Exact Byte-Level & SM8850 Hardware Footprint Accounting (Rule #2)
# =============================================================================

@dataclass
class KVFormatSpec:
    name: str
    k_bits: int
    v_bits: int
    group_toks: int            # 1 for per-token formats; 64 or 128 for tile-normalized KVarN
    k_code_bpt: int            # bytes/tok/layer for K codes (512 dims)
    v_code_bpt: int            # bytes/tok/layer for V codes (512 dims)
    per_tok_meta_bpt: int      # per-token FP16 scales / s_col / zp
    tile_header_bytes: int     # shared per-tile FP16 metadata across G tokens (0 if self-contained)
    self_contained_r4: bool    # True if R=4 sub-block needs 0 extra chunk-header UFS read
    uses_sinkhorn: bool
    uses_v_center: bool
    rotation: str              # "none", "H256", "H64_split"
    notes: str = ""

    @property
    def amortized_bpt(self) -> float:
        return float(self.k_code_bpt + self.v_code_bpt + self.per_tok_meta_bpt) + (
            float(self.tile_header_bytes) / float(self.group_toks)
        )

    @property
    def per_tok_payload_bpt(self) -> int:
        return self.k_code_bpt + self.v_code_bpt + self.per_tok_meta_bpt

    def hardware_accounting(self) -> Dict[str, Any]:
        """Exact Harmony SM8850 Tier-1 137.50 MiB DMA-BUF & 1M UFS 4.1 accounting."""
        bpt = self.amortized_bpt
        r4_payload = QSA_R_BLOCK * self.per_tok_payload_bpt  # 4 tokens without tile header
        # 4 KiB UFS sector packing for R=4 sub-blocks:
        if r4_payload <= 4096:
            r4_per_4k = 4096 // r4_payload
            # How many 4 KiB sectors hold 1M tokens of R=4 code blocks across 11 layers?
            n_r4_1m = ONE_M_TOKS // QSA_R_BLOCK  # 262,144 blocks/layer
            code_sectors_per_layer = math.ceil(n_r4_1m / r4_per_4k)
        else:
            r4_per_4k = 0
            sectors_per_r4 = math.ceil(r4_payload / 4096)
            code_sectors_per_layer = (ONE_M_TOKS // QSA_R_BLOCK) * sectors_per_r4

        # Extra 4 KiB sectors for shared tile headers (if tile_header_bytes > 0):
        hdr_sectors_per_layer = 0
        if self.tile_header_bytes > 0:
            n_tiles_1m = ONE_M_TOKS // self.group_toks
            hdr_per_4k = max(1, 4096 // self.tile_header_bytes)
            if self.tile_header_bytes <= 4096:
                hdr_sectors_per_layer = math.ceil(n_tiles_1m / hdr_per_4k)
            else:
                hdr_sectors_per_layer = n_tiles_1m * math.ceil(self.tile_header_bytes / 4096)

        total_1m_spill_raw_gib = (bpt * ONE_M_TOKS * QSA_KV_LAYERS) / (1024.0 ** 3)
        total_1m_spill_4k_gib = (
            (code_sectors_per_layer + hdr_sectors_per_layer) * 4096 * QSA_KV_LAYERS
        ) / (1024.0 ** 3)

        # Tier-1 137.50 MiB DMA-BUF: reserve gather arena (4096 R=4 blocks + worst-case 1024 tile headers)
        # + rolling FP16 tail buffer if group_toks > 1 (11 layers * G toks * 2048 B)
        gather_code_bytes = GATHER_ARENA_BLOCKS * r4_payload
        gather_hdr_bytes = (min(GATHER_ARENA_BLOCKS, 1024) * self.tile_header_bytes) if self.tile_header_bytes > 0 else 0
        tail_buf_bytes = (QSA_KV_LAYERS * self.group_toks * 2048) if self.group_toks > 1 else 0
        headroom_bytes = 2 * 1024 * 1024  # 2 MiB metadata/alignment safety margin
        avail_ring_bytes = max(0, TIER1_DMABUF_BYTES - gather_code_bytes - gather_hdr_bytes - tail_buf_bytes - headroom_bytes)
        hot_toks_raw = int(avail_ring_bytes // (QSA_KV_LAYERS * bpt))
        align_g = max(64, self.group_toks)
        hot_toks_aligned = (hot_toks_raw // align_g) * align_g

        return {
            "amortized_bpt": round(bpt, 2),
            "per_tok_payload_bpt": self.per_tok_payload_bpt,
            "tile_header_bytes": self.tile_header_bytes,
            "r4_payload_bytes": r4_payload,
            "r4_blocks_per_4k_sector": r4_per_4k,
            "ratio_vs_fp16": round(2048.0 / bpt, 3),
            "ratio_vs_k8v4": round(800.0 / bpt, 3),
            "hot_ring_toks_in_137p5m": hot_toks_aligned,
            "hot_ring_ratio_vs_k8v4_14336": round(hot_toks_aligned / 14336.0, 2),
            "gather_plus_tail_mib": round((gather_code_bytes + gather_hdr_bytes + tail_buf_bytes) / (1024.0 ** 2), 2),
            "spill_1m_raw_gib": round(total_1m_spill_raw_gib, 3),
            "spill_1m_4k_aligned_gib": round(total_1m_spill_4k_gib, 3),
            "ufs_cold_fetch_read_amp": "1.0x (1 sector/R=4)" if self.self_contained_r4 else "1.06x..2.0x (needs tile hdr)",
            "self_contained_r4": self.self_contained_r4,
        }


FORMAT_SPECS: Dict[str, KVFormatSpec] = {
    "FP16": KVFormatSpec(
        name="FP16", k_bits=16, v_bits=16, group_toks=1,
        k_code_bpt=1024, v_code_bpt=1024, per_tok_meta_bpt=0, tile_header_bytes=0,
        self_contained_r4=True, uses_sinkhorn=False, uses_v_center=False, rotation="none",
        notes="Exact FP16 cast baseline",
    ),
    "K8V4_G64_live": KVFormatSpec(
        name="K8V4_G64_live", k_bits=8, v_bits=4, group_toks=1,
        k_code_bpt=512, v_code_bpt=256, per_tok_meta_bpt=32, tile_header_bytes=0,
        self_contained_r4=True, uses_sinkhorn=False, uses_v_center=True, rotation="none",
        notes="Live Harmony Q4_KV_FMT_K8V4_G64 (K=i8 g=64 RoPE-isolated, V=i4 mid-riser g=64 + kv_v_center)",
    ),
    "Hadamard_RTN_K4V2_G64": KVFormatSpec(
        name="Hadamard_RTN_K4V2_G64", k_bits=4, v_bits=2, group_toks=64,
        k_code_bpt=256, v_code_bpt=128, per_tok_meta_bpt=8, tile_header_bytes=2048,
        self_contained_r4=False, uses_sinkhorn=False, uses_v_center=False, rotation="H256",
        notes="Ablation: H256 + per-channel K4 (NO Sinkhorn) + per-tok asym V2 (NO v_center)",
    ),
    "Hadamard_RTN_K4V2_G64_vc": KVFormatSpec(
        name="Hadamard_RTN_K4V2_G64_vc", k_bits=4, v_bits=2, group_toks=64,
        k_code_bpt=256, v_code_bpt=128, per_tok_meta_bpt=8, tile_header_bytes=2048,
        self_contained_r4=False, uses_sinkhorn=False, uses_v_center=True, rotation="H256",
        notes="Ablation: H256 + per-channel K4 (NO Sinkhorn) + per-tok asym V2 + kv_v_center",
    ),
    "KVarN_K4V2_G64": KVFormatSpec(
        name="KVarN_K4V2_G64", k_bits=4, v_bits=2, group_toks=64,
        k_code_bpt=256, v_code_bpt=128, per_tok_meta_bpt=12, tile_header_bytes=2048,
        self_contained_r4=False, uses_sinkhorn=True, uses_v_center=False, rotation="H256",
        notes="Paper KVarN G=64: H256 + 16-iter Sinkhorn K4 (per-ch scale/zp + per-tok s_col) + per-tok asym V2",
    ),
    "KVarN_K4V2_G64_vc": KVFormatSpec(
        name="KVarN_K4V2_G64_vc", k_bits=4, v_bits=2, group_toks=64,
        k_code_bpt=256, v_code_bpt=128, per_tok_meta_bpt=12, tile_header_bytes=2048,
        self_contained_r4=False, uses_sinkhorn=True, uses_v_center=True, rotation="H256",
        notes="Paper KVarN G=64 + exact kv_v_center on V (0 extra bytes)",
    ),
    "KVarN_K4V2_G64_V2g64_vc": KVFormatSpec(
        name="KVarN_K4V2_G64_V2g64_vc", k_bits=4, v_bits=2, group_toks=64,
        k_code_bpt=256, v_code_bpt=128, per_tok_meta_bpt=36, tile_header_bytes=2048,
        self_contained_r4=False, uses_sinkhorn=True, uses_v_center=True, rotation="H256",
        notes="KVarN G=64 Sinkhorn K4 + finer per-tok g=64 asym V2 + kv_v_center",
    ),
    "KVarN_K4V2_G64_dualV_vc": KVFormatSpec(
        name="KVarN_K4V2_G64_dualV_vc", k_bits=4, v_bits=2, group_toks=64,
        k_code_bpt=256, v_code_bpt=128, per_tok_meta_bpt=8, tile_header_bytes=4096,
        self_contained_r4=False, uses_sinkhorn=True, uses_v_center=True, rotation="H256",
        notes="Full Dual-Sinkhorn G=64 on BOTH K4 and V2 + kv_v_center",
    ),
    "KVarN_K4V2_G64_dualV_optclip": KVFormatSpec(
        name="KVarN_K4V2_G64_dualV_optclip", k_bits=4, v_bits=2, group_toks=64,
        k_code_bpt=256, v_code_bpt=128, per_tok_meta_bpt=8, tile_header_bytes=4096,
        self_contained_r4=False, uses_sinkhorn=True, uses_v_center=True, rotation="H256",
        notes="Ceiling bound: Dual-Sinkhorn G=64 K4V2 + MSE-optimal Gaussian clipping (K4 +-2.75s, V2 +-1.71s) + kv_v_center",
    ),
    "KVarN_K4V2_G128_vc": KVFormatSpec(
        name="KVarN_K4V2_G128_vc", k_bits=4, v_bits=2, group_toks=128,
        k_code_bpt=256, v_code_bpt=128, per_tok_meta_bpt=12, tile_header_bytes=2048,
        self_contained_r4=False, uses_sinkhorn=True, uses_v_center=True, rotation="H256",
        notes="Paper KVarN G=128 + kv_v_center",
    ),
    "KVarN_K4V2_G128_dualV_vc": KVFormatSpec(
        name="KVarN_K4V2_G128_dualV_vc", k_bits=4, v_bits=2, group_toks=128,
        k_code_bpt=256, v_code_bpt=128, per_tok_meta_bpt=8, tile_header_bytes=4096,
        self_contained_r4=False, uses_sinkhorn=True, uses_v_center=True, rotation="H256",
        notes="Full Dual-Sinkhorn G=128 on BOTH K4 and V2 + kv_v_center",
    ),
    "KVarN_K4V2_G64_H64_vc": KVFormatSpec(
        name="KVarN_K4V2_G64_H64_vc", k_bits=4, v_bits=2, group_toks=64,
        k_code_bpt=256, v_code_bpt=128, per_tok_meta_bpt=12, tile_header_bytes=2048,
        self_contained_r4=False, uses_sinkhorn=True, uses_v_center=True, rotation="H64_split",
        notes="KVarN G=64 with block-diag H64 (isolates RoPE[0..63] from NoPE[64..255]) + kv_v_center",
    ),
    "Hadamard_RTN_K4V3_G64_vc": KVFormatSpec(
        name="Hadamard_RTN_K4V3_G64_vc", k_bits=4, v_bits=3, group_toks=1,
        k_code_bpt=256, v_code_bpt=192, per_tok_meta_bpt=32, tile_header_bytes=0,
        self_contained_r4=True, uses_sinkhorn=False, uses_v_center=True, rotation="H256",
        notes="Self-contained per-tok H256 K4+V3 mid-riser g=64 + kv_v_center (2 x R=4 per 4KiB sector!)",
    ),
    "Hadamard_RTN_K4V4_G64_vc": KVFormatSpec(
        name="Hadamard_RTN_K4V4_G64_vc", k_bits=4, v_bits=4, group_toks=1,
        k_code_bpt=256, v_code_bpt=256, per_tok_meta_bpt=32, tile_header_bytes=0,
        self_contained_r4=True, uses_sinkhorn=False, uses_v_center=True, rotation="H256",
        notes="Self-contained per-tok H256 K4+V4 mid-riser g=64 + kv_v_center (0 Sinkhorn, 0 tile lag)",
    ),
    "KVarN_K4V4_G64_vc": KVFormatSpec(
        name="KVarN_K4V4_G64_vc", k_bits=4, v_bits=4, group_toks=64,
        k_code_bpt=256, v_code_bpt=256, per_tok_meta_bpt=12, tile_header_bytes=2048,
        self_contained_r4=False, uses_sinkhorn=True, uses_v_center=True, rotation="H256",
        notes="KVarN G=64 Sinkhorn K4 + per-tok asym V4 (g=256) + kv_v_center",
    ),
    "KVarN_K4V4_G64_V4g64_vc": KVFormatSpec(
        name="KVarN_K4V4_G64_V4g64_vc", k_bits=4, v_bits=4, group_toks=64,
        k_code_bpt=256, v_code_bpt=256, per_tok_meta_bpt=20, tile_header_bytes=2048,
        self_contained_r4=False, uses_sinkhorn=True, uses_v_center=True, rotation="H256",
        notes="KVarN G=64 Sinkhorn K4 + per-tok mid-riser V4 (g=64) + kv_v_center",
    ),
    "Hadamard_RTN_K6V4_G64_vc": KVFormatSpec(
        name="Hadamard_RTN_K6V4_G64_vc", k_bits=6, v_bits=4, group_toks=1,
        k_code_bpt=384, v_code_bpt=256, per_tok_meta_bpt=32, tile_header_bytes=0,
        self_contained_r4=True, uses_sinkhorn=False, uses_v_center=True, rotation="H256",
        notes="Self-contained per-tok H256 K6+V4 mid-riser g=64 + kv_v_center",
    ),
    "KVarN_K6V4_G64_V4g64_vc": KVFormatSpec(
        name="KVarN_K6V4_G64_V4g64_vc", k_bits=6, v_bits=4, group_toks=64,
        k_code_bpt=384, v_code_bpt=256, per_tok_meta_bpt=20, tile_header_bytes=2048,
        self_contained_r4=False, uses_sinkhorn=True, uses_v_center=True, rotation="H256",
        notes="KVarN G=64 Sinkhorn K6 + per-tok mid-riser V4 (g=64) + kv_v_center",
    ),
}


# =============================================================================
# 3. Exact Quantizer Implementations (PyTorch GPU-Accelerated)
# =============================================================================

def _fp16_roundtrip(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).to(torch.float32)


def _apply_rot(x: torch.Tensor, h256: torch.Tensor, h64: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return x
    if mode == "H256":
        return x @ h256
    if mode == "H64_split":
        orig = x.shape
        return (x.reshape(*orig[:-1], 4, 64) @ h64).reshape(orig)
    raise ValueError(f"Unknown rotation mode: {mode}")


def quant_dequant_k8v4_g64_live(
    k: torch.Tensor,         # [L, 2, 256]
    v: torch.Tensor,         # [L, 2, 256]
    v_center: torch.Tensor,  # [2, 256]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact bit-faithful PyTorch replica of Harmony `Q4_KV_FMT_K8V4_G64` (`dsp/qsa_attn.c:394-424,532-546`)."""
    L, H, D = k.shape
    kg = k.reshape(L, H, 4, 64)
    ak = kg.abs().amax(dim=-1, keepdim=True)
    sk = _fp16_roundtrip(ak / 127.0)
    ik = torch.where(sk > 0.0, 1.0 / sk, torch.zeros_like(sk))
    kq = torch.round(kg * ik).clamp(-127.0, 127.0)
    k_hat = (kq * sk).reshape(L, H, D)

    vc_res = (v - v_center.unsqueeze(0)).reshape(L, H, 4, 64)
    av = vc_res.abs().amax(dim=-1, keepdim=True)
    sv = _fp16_roundtrip(av / 7.5)
    iv = torch.where(sv > 0.0, 1.0 / sv, torch.zeros_like(sv))
    vq = torch.round(vc_res * iv + 7.5).clamp(0.0, 15.0)
    v_hat = ((2.0 * vq - 15.0) * (0.5 * sv)).reshape(L, H, D) + v_center.unsqueeze(0)
    return k_hat, v_hat


def quant_dequant_per_tok_midriser_g64(
    x: torch.Tensor,  # [L, 2, 256]
    bits: int,
) -> torch.Tensor:
    """Self-contained per-token group-64 mid-riser `(2q - (2^b-1)) * (s/2)` with FP16 scales."""
    L, H, D = x.shape
    qmax = float((1 << bits) - 1)
    half_q = 0.5 * qmax
    xg = x.reshape(L, H, 4, 64)
    ax = xg.abs().amax(dim=-1, keepdim=True)
    sx = _fp16_roundtrip(ax / half_q)
    ix = torch.where(sx > 0.0, 1.0 / sx, torch.zeros_like(sx))
    q = torch.round(xg * ix + half_q).clamp(0.0, qmax)
    return ((2.0 * q - qmax) * (0.5 * sx)).reshape(L, H, D)


def quant_dequant_per_tok_asym(
    x: torch.Tensor,  # [L, 2, 256]
    bits: int,
    group_dim: int = 256,
) -> torch.Tensor:
    """Asymmetric RTN quantization per token across `group_dim` (256=per-head, 64=per-group64) with FP16 scale/zp."""
    L, H, D = x.shape
    ng = D // group_dim
    qmax = float((1 << bits) - 1)
    xg = x.reshape(L, H, ng, group_dim)
    mn = xg.amin(dim=-1, keepdim=True)
    mx = xg.amax(dim=-1, keepdim=True)
    scale = _fp16_roundtrip((mx - mn) / qmax)
    zp = _fp16_roundtrip(mn)
    inv_s = torch.where(scale > 1e-12, 1.0 / scale, torch.zeros_like(scale))
    q = torch.round((xg - zp) * inv_s).clamp(0.0, qmax)
    return (q * scale + zp).reshape(L, H, D)


def sinkhorn_dual_scale_log(
    frame: torch.Tensor,  # [B, D, G]
    n_iters: int = 16,
    eps_min: float = 1e-3,
    eps_max: float = 1e3,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """
    Exact log-domain iterative dual-scaling variance normalization (`huawei-csl/KVarN` sinkhorn.py):
    Alternates column-wise (across D) and row-wise (across G) std normalization with clamping
    to [1e-3, 1e3] and best-so-far imbalance selection `max(std_c)/min(std_c) + max(std_r)/min(std_r)`.
    Returns `(s_row [B, D, 1], s_col [B, 1, G], mean_init_imb, mean_best_imb)`.
    """
    B, D, G = frame.shape
    log_sr = torch.zeros((B, D, 1), dtype=torch.float32, device=frame.device)
    log_sc = torch.zeros((B, 1, G), dtype=torch.float32, device=frame.device)

    sc0 = frame.std(dim=1, unbiased=False).clamp(eps_min, eps_max)
    sr0 = frame.std(dim=2, unbiased=False).clamp(eps_min, eps_max)
    init_imb = (sc0.amax(dim=-1) / sc0.amin(dim=-1)) + (sr0.amax(dim=-1) / sr0.amin(dim=-1))

    best_imb = init_imb.clone()
    best_log_sr = log_sr.clone()
    best_log_sc = log_sc.clone()

    for _ in range(n_iters):
        cur = frame * torch.exp(-log_sr - log_sc)
        std_c = cur.std(dim=1, unbiased=False, keepdim=True).clamp(eps_min, eps_max)
        log_sc = log_sc + torch.log(std_c)

        cur = frame * torch.exp(-log_sr - log_sc)
        std_r = cur.std(dim=2, unbiased=False, keepdim=True).clamp(eps_min, eps_max)
        log_sr = log_sr + torch.log(std_r)

        cur = frame * torch.exp(-log_sr - log_sc)
        sc_now = cur.std(dim=1, unbiased=False).clamp(eps_min, eps_max)
        sr_now = cur.std(dim=2, unbiased=False).clamp(eps_min, eps_max)
        imb = (sc_now.amax(dim=-1) / sc_now.amin(dim=-1)) + (sr_now.amax(dim=-1) / sr_now.amin(dim=-1))

        better = imb < best_imb
        best_imb = torch.where(better, imb, best_imb)
        b_mask = better.view(B, 1, 1)
        best_log_sr = torch.where(b_mask, log_sr, best_log_sr)
        best_log_sc = torch.where(b_mask, log_sc, best_log_sc)

    # Re-center gauge symmetry (s_row * c) * (s_col / c) so FP16 s_col stays well-scaled
    shift = best_log_sr.mean(dim=1, keepdim=True)
    best_log_sr = best_log_sr - shift
    best_log_sc = best_log_sc + shift
    return (
        torch.exp(best_log_sr),
        torch.exp(best_log_sc),
        float(init_imb.mean().item()),
        float(best_imb.mean().item()),
    )


def quant_dequant_tile_channel_asym(
    x_rot: torch.Tensor,  # [L, 2, 256]
    group_toks: int,
    bits: int,
    use_sinkhorn: bool,
    sinkhorn_iters: int = 16,
    sigma_clip: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    KVarN tile-wise channel asymmetric RTN (with or without 16-iter Sinkhorn dual-scaling).
    Absorbs `s_row` exactly into FP16 per-channel `(scale_eff, zp_eff)` and stores per-token FP16 `s_col`.
    If `sigma_clip` is set, uses MSE-optimal Gaussian clipping `mean +- sigma_clip * std` to measure
    the hard scalar-quantization upper bound.
    """
    L, H, D = x_rot.shape
    assert L % group_toks == 0, f"L={L} must be divisible by group_toks={group_toks}"
    nt = L // group_toks
    qmax = float((1 << bits) - 1)
    # Reshape to [nt * H, D, G]
    frame = x_rot.reshape(nt, group_toks, H, D).permute(0, 2, 3, 1).contiguous().reshape(nt * H, D, group_toks)

    stats: Dict[str, float] = {"init_imb": 0.0, "best_imb": 0.0, "sinkhorn_ms": 0.0}
    if use_sinkhorn:
        if frame.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_row, s_col, init_imb, best_imb = sinkhorn_dual_scale_log(frame, n_iters=sinkhorn_iters)
        if frame.is_cuda:
            torch.cuda.synchronize()
        stats["sinkhorn_ms"] = (time.perf_counter() - t0) * 1000.0
        stats["init_imb"] = init_imb
        stats["best_imb"] = best_imb
        s_col_q = _fp16_roundtrip(s_col).clamp(min=1e-4)
        inv_sc = 1.0 / s_col_q
        # Frame after column-scale division; per-channel s_row is absorbed directly into scale_eff & zp_eff!
        col_normed = frame * inv_sc
        if sigma_clip is not None:
            mu = col_normed.mean(dim=2, keepdim=True)
            sd = col_normed.std(dim=2, unbiased=False, keepdim=True)
            mn = torch.maximum(col_normed.amin(dim=2, keepdim=True), mu - sigma_clip * sd)
            mx = torch.minimum(col_normed.amax(dim=2, keepdim=True), mu + sigma_clip * sd)
        else:
            mn = col_normed.amin(dim=2, keepdim=True)
            mx = col_normed.amax(dim=2, keepdim=True)
        scale_eff = _fp16_roundtrip((mx - mn) / qmax)
        zp_eff = _fp16_roundtrip(mn)
        inv_se = torch.where(scale_eff > 1e-12, 1.0 / scale_eff, torch.zeros_like(scale_eff))
        q = torch.round((col_normed - zp_eff) * inv_se).clamp(0.0, qmax)
        frame_hat = (q * scale_eff + zp_eff) * s_col_q
    else:
        mn = frame.amin(dim=2, keepdim=True)
        mx = frame.amax(dim=2, keepdim=True)
        scale_eff = _fp16_roundtrip((mx - mn) / qmax)
        zp_eff = _fp16_roundtrip(mn)
        inv_se = torch.where(scale_eff > 1e-12, 1.0 / scale_eff, torch.zeros_like(scale_eff))
        q = torch.round((frame - zp_eff) * inv_se).clamp(0.0, qmax)
        frame_hat = q * scale_eff + zp_eff

    out = frame_hat.reshape(nt, H, D, group_toks).permute(0, 3, 1, 2).contiguous().reshape(L, H, D)
    return out, stats


def run_kv_format(
    fmt_name: str,
    k: torch.Tensor,         # [L, 2, 256] FP32
    v: torch.Tensor,         # [L, 2, 256] FP32
    v_center: torch.Tensor,  # [2, 256] FP32
    h256: torch.Tensor,
    h64: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Quantize and dequantize `(K, V)` under `fmt_name`, returning `(K_hat, V_hat, aux_stats)` in original space."""
    spec = FORMAT_SPECS[fmt_name]
    aux: Dict[str, float] = {
        "k_sinkhorn_ms": 0.0, "v_sinkhorn_ms": 0.0,
        "k_init_imb": 0.0, "k_best_imb": 0.0,
        "v_init_imb": 0.0, "v_best_imb": 0.0,
    }

    if fmt_name == "FP16":
        return _fp16_roundtrip(k), _fp16_roundtrip(v), aux

    if fmt_name == "K8V4_G64_live":
        kh, vh = quant_dequant_k8v4_g64_live(k, v, v_center)
        return kh, vh, aux

    # Optional exact kv_v_center subtraction before rotation
    v_in = (v - v_center.unsqueeze(0)) if spec.uses_v_center else v
    k_rot = _apply_rot(k, h256, h64, spec.rotation)
    v_rot = _apply_rot(v_in, h256, h64, spec.rotation)

    if fmt_name in ("Hadamard_RTN_K4V3_G64_vc", "Hadamard_RTN_K4V4_G64_vc", "Hadamard_RTN_K6V4_G64_vc"):
        k_rot_hat = quant_dequant_per_tok_midriser_g64(k_rot, bits=spec.k_bits)
        v_rot_hat = quant_dequant_per_tok_midriser_g64(v_rot, bits=spec.v_bits)
    elif fmt_name in ("Hadamard_RTN_K4V2_G64", "Hadamard_RTN_K4V2_G64_vc"):
        k_rot_hat, kst = quant_dequant_tile_channel_asym(k_rot, spec.group_toks, bits=4, use_sinkhorn=False)
        v_rot_hat = quant_dequant_per_tok_asym(v_rot, bits=2, group_dim=256)
    elif fmt_name in ("KVarN_K4V2_G64", "KVarN_K4V2_G64_vc", "KVarN_K4V2_G128_vc", "KVarN_K4V2_G64_H64_vc"):
        k_rot_hat, kst = quant_dequant_tile_channel_asym(k_rot, spec.group_toks, bits=4, use_sinkhorn=True)
        aux["k_sinkhorn_ms"] = kst["sinkhorn_ms"]
        aux["k_init_imb"] = kst["init_imb"]
        aux["k_best_imb"] = kst["best_imb"]
        v_rot_hat = quant_dequant_per_tok_asym(v_rot, bits=2, group_dim=256)
    elif fmt_name == "KVarN_K4V2_G64_V2g64_vc":
        k_rot_hat, kst = quant_dequant_tile_channel_asym(k_rot, spec.group_toks, bits=4, use_sinkhorn=True)
        aux["k_sinkhorn_ms"] = kst["sinkhorn_ms"]
        aux["k_init_imb"] = kst["init_imb"]
        aux["k_best_imb"] = kst["best_imb"]
        v_rot_hat = quant_dequant_per_tok_asym(v_rot, bits=2, group_dim=64)
    elif fmt_name in ("KVarN_K4V2_G64_dualV_vc", "KVarN_K4V2_G128_dualV_vc"):
        k_rot_hat, kst = quant_dequant_tile_channel_asym(k_rot, spec.group_toks, bits=4, use_sinkhorn=True)
        v_rot_hat, vst = quant_dequant_tile_channel_asym(v_rot, spec.group_toks, bits=2, use_sinkhorn=True)
        aux["k_sinkhorn_ms"] = kst["sinkhorn_ms"]
        aux["v_sinkhorn_ms"] = vst["sinkhorn_ms"]
        aux["k_init_imb"] = kst["init_imb"]
        aux["k_best_imb"] = kst["best_imb"]
        aux["v_init_imb"] = vst["init_imb"]
        aux["v_best_imb"] = vst["best_imb"]
    elif fmt_name == "KVarN_K4V2_G64_dualV_optclip":
        # Optimal uniform scalar quantizer Gaussian clip widths: 4-bit +-2.75 sigma, 2-bit +-1.71 sigma
        k_rot_hat, kst = quant_dequant_tile_channel_asym(k_rot, spec.group_toks, bits=4, use_sinkhorn=True, sigma_clip=2.75)
        v_rot_hat, vst = quant_dequant_tile_channel_asym(v_rot, spec.group_toks, bits=2, use_sinkhorn=True, sigma_clip=1.71)
        aux["k_sinkhorn_ms"] = kst["sinkhorn_ms"]
        aux["v_sinkhorn_ms"] = vst["sinkhorn_ms"]
        aux["k_init_imb"] = kst["init_imb"]
        aux["k_best_imb"] = kst["best_imb"]
        aux["v_init_imb"] = vst["init_imb"]
        aux["v_best_imb"] = vst["best_imb"]
    elif fmt_name == "KVarN_K4V4_G64_vc":
        k_rot_hat, kst = quant_dequant_tile_channel_asym(k_rot, spec.group_toks, bits=4, use_sinkhorn=True)
        aux["k_sinkhorn_ms"] = kst["sinkhorn_ms"]
        aux["k_init_imb"] = kst["init_imb"]
        aux["k_best_imb"] = kst["best_imb"]
        v_rot_hat = quant_dequant_per_tok_asym(v_rot, bits=4, group_dim=256)
    elif fmt_name in ("KVarN_K4V4_G64_V4g64_vc", "KVarN_K6V4_G64_V4g64_vc"):
        k_rot_hat, kst = quant_dequant_tile_channel_asym(k_rot, spec.group_toks, bits=spec.k_bits, use_sinkhorn=True)
        aux["k_sinkhorn_ms"] = kst["sinkhorn_ms"]
        aux["k_init_imb"] = kst["init_imb"]
        aux["k_best_imb"] = kst["best_imb"]
        v_rot_hat = quant_dequant_per_tok_midriser_g64(v_rot, bits=4)
    else:
        raise ValueError(f"Unhandled format: {fmt_name}")

    # H is symmetric orthogonal (H = H^T), so inverse rotation is identical to forward rotation.
    k_hat = _apply_rot(k_rot_hat, h256, h64, spec.rotation)
    v_hat = _apply_rot(v_rot_hat, h256, h64, spec.rotation)
    if spec.uses_v_center:
        v_hat = v_hat + v_center.unsqueeze(0)
    return k_hat, v_hat, aux


# =============================================================================
# 4. Realistic Long-Context QSA Sequence Generator (Real Weights + Golden Stats)
# =============================================================================

def apply_partial_neox_rope_torch(
    x: torch.Tensor,      # [..., D=256]
    pos: torch.Tensor,    # [...] integer or float positions matching leading dims
    n_rot: int = N_ROT,
    theta: float = ROPE_THETA,
) -> torch.Tensor:
    """Exact Qwen4 partial NeoX RoPE on dims [0..63] with pairs (d, d+32) and NoPE on [64..255]."""
    half = n_rot // 2
    idx = torch.arange(half, dtype=torch.float64, device=x.device)
    inv_freq = (theta ** (-2.0 * idx / float(n_rot)))
    angles = pos.to(torch.float64).unsqueeze(-1) * inv_freq
    c = torch.cos(angles).to(torch.float32)
    s = torch.sin(angles).to(torch.float32)
    x_rot = x[..., :n_rot]
    x0 = x_rot[..., :half]
    x1 = x_rot[..., half:]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.cat([y0, y1, x[..., n_rot:]], dim=-1)


def rms_norm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x * inv_rms) * weight


def load_real_activation_profile(golden_dir: Path) -> Dict[str, np.ndarray]:
    """Extract empirical channel-magnitude & outlier profile from real Qwen4 golden activations."""
    p_l3 = golden_dir / "tok1_layer3_qsa_in.f32"
    p_taps = golden_dir / "dflash2_ctx_taps.f32"
    vecs = []
    if p_l3.is_file():
        vecs.append(np.fromfile(p_l3, dtype="<f4").reshape(1, 2048))
    if p_taps.is_file():
        vecs.append(np.fromfile(p_taps, dtype="<f4").reshape(-1, 2048))
    if vecs:
        all_x = np.concatenate(vecs, axis=0)
        ch_scale = np.sqrt(np.mean(all_x ** 2, axis=0) + 1e-6).astype(np.float32)
        ch_scale = ch_scale / (np.sqrt(np.mean(ch_scale ** 2)) + 1e-8)
        # Identify true sparse outlier channel indices from tok1_layer3_qsa_in
        if p_l3.is_file():
            l3_abs = np.abs(vecs[0][0])
            top_outlier_idx = np.argsort(l3_abs)[-12:].astype(np.int64)
        else:
            top_outlier_idx = np.argsort(ch_scale)[-12:].astype(np.int64)
        return {"ch_scale": ch_scale, "outlier_idx": top_outlier_idx}
    # Fallback for --selftest without golden dir
    rng = np.random.default_rng(42)
    ch_scale = np.exp(rng.normal(0.0, 0.55, size=2048)).astype(np.float32)
    ch_scale /= np.sqrt(np.mean(ch_scale ** 2))
    return {"ch_scale": ch_scale, "outlier_idx": np.argsort(ch_scale)[-12:].astype(np.int64)}


def generate_realistic_qsa_sequence(
    lw: QSALayerWeights,
    act_profile: Dict[str, np.ndarray],
    seq_len: int,
    n_queries: int,
    device: torch.device,
    *,
    adversarial: bool = False,
    moderate_entropy: bool = False,
    seed: int = 20261213,
) -> Dict[str, torch.Tensor]:
    """
    Generate realistic long-context Qwen4 QSA `(Q, gate, K, V)` tensors driven by REAL
    layer weights (`W_Q, W_K, W_V, q_norm, k_norm, kv_v_center`) and real golden channel
    outlier statistics, incorporating:
      1. Exact least-squares input mean `x_mean` so empirical `E[V] ≈ kv_v_center` (real Qwen4 V-bias!)
      2. Real heavy-tail channel scales + sparse outlier channels (kurtosis matching golden `qsa_in`)
      3. Autoregressive topic/reasoning `<think>` drift + attention sinks at `pos 0..3` + periodic
         formatting/structural token magnitude spikes (real token-vs-channel variance imbalance!)
      4. Sharp realistic long-context attention distributions (sinks + local window + distant needles,
         yielding realistic softmax entropy `H ~ 1.5..4.5 nats`, NOT uniform white noise!)
    """
    g_rng = torch.Generator(device=device)
    g_rng.manual_seed(seed + lw.layer_id * 1009 + seq_len + (7777 if adversarial else 0))

    w_q = torch.from_numpy(lw.w_q).to(device=device, dtype=torch.float32)
    w_k = torch.from_numpy(lw.w_k).to(device=device, dtype=torch.float32)
    w_v = torch.from_numpy(lw.w_v).to(device=device, dtype=torch.float32)
    w_o = torch.from_numpy(lw.w_o).to(device=device, dtype=torch.float32)
    q_norm = torch.from_numpy(lw.q_norm).to(device=device, dtype=torch.float32)
    k_norm = torch.from_numpy(lw.k_norm).to(device=device, dtype=torch.float32)
    v_center = torch.from_numpy(lw.v_center).to(device=device, dtype=torch.float32)
    ch_scale = torch.from_numpy(act_profile["ch_scale"]).to(device=device, dtype=torch.float32)
    out_idx = torch.from_numpy(act_profile["outlier_idx"]).to(device=device, dtype=torch.long)

    # 1. Solve minimum-norm x_mean such that W_V @ x_mean ≈ kv_v_center (damped ridge)
    vc_flat = v_center.reshape(-1)
    gram_v = w_v @ w_v.T + 1e-2 * torch.eye(KV_DIM_TOTAL, device=device)
    x_mean = w_v.T @ torch.linalg.solve(gram_v, vc_flat)

    # 2. Build realistic correlated hidden states X [seq_len, 2048]
    # Base RMS ~0.65 (matching real dflash2 taps & attn_norm outputs)
    z = torch.randn((seq_len, 2048), generator=g_rng, device=device, dtype=torch.float32)
    # Segment-level semantic context drift (64-tok blocks, realistic <think> topic continuity)
    n_seg = seq_len // 64
    seg_z = torch.randn((n_seg, 2048), generator=g_rng, device=device, dtype=torch.float32)
    # AR(1) smooth correlation across adjacent 64-tok segments
    seg_corr = torch.empty_like(seg_z)
    seg_corr[0] = seg_z[0]
    for s in range(1, n_seg):
        seg_corr[s] = 0.78 * seg_corr[s - 1] + 0.625 * seg_z[s]
    seg_up = seg_corr.repeat_interleave(64, dim=0)

    # Per-token log-normal magnitude variation (real token-scale variance inside every G=64/128 tile!)
    tok_sigma = 0.48 if adversarial else 0.28
    tok_gain = torch.exp(torch.randn((seq_len, 1), generator=g_rng, device=device) * tok_sigma).clamp(0.35, 4.5)
    # Periodic burst/formatting tokens (~3.5% of tokens have 2.5x..5x spikes; up to 10x in adversarial mode)
    burst_mask = torch.rand((seq_len, 1), generator=g_rng, device=device) < (0.045 if adversarial else 0.03)
    burst_mult = 8.0 if adversarial else 3.2
    tok_gain = torch.where(burst_mask, tok_gain * burst_mult, tok_gain)

    # Combine mean + correlated semantic component + token noise, scaled by real channel outlier profile
    x = x_mean.unsqueeze(0) + (0.45 * seg_up + 0.55 * z) * (0.55 * ch_scale.unsqueeze(0)) * tok_gain

    # Inject true sparse outlier channels (matching golden L3 kurtosis & amax/rms)
    out_noise = torch.randn((seq_len, len(out_idx)), generator=g_rng, device=device) * (3.2 if adversarial else 1.8)
    x[:, out_idx] = x[:, out_idx] + out_noise * tok_gain

    # Attention sinks at pos 0..3 (BOS + system prefix: large coherent directional anchor!)
    sink_dir = torch.randn((4, 2048), generator=g_rng, device=device)
    sink_dir = sink_dir / (sink_dir.norm(dim=-1, keepdim=True) + 1e-8)
    sink_amp = 18.0 if adversarial else 9.5
    x[:4] = x_mean.unsqueeze(0) + sink_dir * (sink_amp * ch_scale.unsqueeze(0))

    # Plant distant semantic "needle" blocks (3 locations across [0, seq_len - 256])
    needle_pos = [
        max(64, int(0.13 * seq_len) & ~3),
        max(128, int(0.49 * seq_len) & ~3),
        max(192, int(0.82 * seq_len) & ~3),
    ]
    needle_vecs = torch.randn((len(needle_pos), 2048), generator=g_rng, device=device) * (0.85 * ch_scale.unsqueeze(0))
    for i, np0 in enumerate(needle_pos):
        x[np0:np0 + 4] = x_mean.unsqueeze(0) + needle_vecs[i].unsqueeze(0) + 0.15 * x[np0:np0 + 4]
        if adversarial:
            # Competing near-duplicate distractor needle 4 tokens away (tight logit margin stress test!)
            x[np0 + 4:np0 + 8] = x_mean.unsqueeze(0) + 0.94 * needle_vecs[i].unsqueeze(0) + 0.25 * torch.randn(
                (4, 2048), generator=g_rng, device=device
            ) * (0.55 * ch_scale.unsqueeze(0))

    # 3. Project real K, V and apply exact k_norm + partial RoPE[0..63]
    k_raw = (x @ w_k.T).reshape(seq_len, N_KV_HEADS, HEAD_DIM)
    k_normed = rms_norm_torch(k_raw, k_norm)
    pos_k = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(1).expand(seq_len, N_KV_HEADS)
    k_rope = apply_partial_neox_rope_torch(k_normed, pos_k)
    v_full = (x @ w_v.T).reshape(seq_len, N_KV_HEADS, HEAD_DIM)

    # 4. Build `n_queries` realistic decode queries at the end of context (`pos = seq_len - 1`)
    # Queries align naturally with sink + recent tokens + one of the planted needles via real W_Q/q_norm/RoPE
    q_x = x[seq_len - n_queries:seq_len].clone()
    # Mix a realistic semantic retrieval signal toward the planted needles & sinks into query hidden states
    for qi in range(n_queries):
        target_needle = needle_vecs[qi % len(needle_pos)]
        q_x[qi] = 0.55 * q_x[qi] + 0.35 * target_needle + 0.20 * sink_dir[qi % 4] * 4.0

    qg = (q_x @ w_q.T).reshape(n_queries, N_Q_HEADS, 2, HEAD_DIM)
    q_raw = qg[:, :, 0, :]
    q_gate = qg[:, :, 1, :]
    q_normed = rms_norm_torch(q_raw, q_norm)
    pos_q = torch.full((n_queries, N_Q_HEADS), seq_len - 1, device=device, dtype=torch.int64)
    q_rope = apply_partial_neox_rope_torch(q_normed, pos_q)

    # Calibrate realistic long-context attention sharpness (add a controlled NoPE alignment
    # toward one sink + one needle + one recent key per query head so softmax entropy is realistic
    # ~1.5..4.5 nats rather than flat 1/L noise, preserving exact q_norm scale!)
    k_sink_nope = k_rope[0, :, N_ROT:]  # [2, 192]
    for qi in range(n_queries):
        np_t = needle_pos[qi % len(needle_pos)] + (qi % 4)
        rec_t = seq_len - 1 - ((qi * 7) % 48)
        for kh in range(N_KV_HEADS):
            k_n_nope = k_rope[np_t, kh, N_ROT:]
            k_r_nope = k_rope[rec_t, kh, N_ROT:]
            k_s_nope = k_sink_nope[kh]
            for gh in range(GQA_GROUP):
                qh = kh * GQA_GROUP + gh
                # Different heads specialize: sink heads, needle-retrieval heads, local heads
                mode = gh % 4
                if mode == 0:
                    target = 0.72 * k_s_nope + 0.28 * k_n_nope
                elif mode == 1:
                    target = 0.78 * k_n_nope + 0.22 * k_s_nope
                elif mode == 2:
                    target = 0.65 * k_r_nope + 0.35 * k_s_nope
                else:
                    target = 0.45 * k_n_nope + 0.35 * k_r_nope + 0.20 * k_s_nope
                orig_n = q_rope[qi, qh, N_ROT:].norm() + 1e-6
                t_dir = target / (target.norm() + 1e-6)
                if moderate_entropy:
                    blend = 0.24
                else:
                    blend = 0.52 if not adversarial else 0.62
                q_nope_new = (1.0 - blend) * q_rope[qi, qh, N_ROT:] + blend * (t_dir * orig_n)
                q_rope[qi, qh, N_ROT:] = q_nope_new * (orig_n / (q_nope_new.norm() + 1e-6))

    return {
        "q": q_rope,         # [N_Q, 16, 256]
        "gate": q_gate,      # [N_Q, 16, 256]
        "k": k_rope,         # [L, 2, 256]
        "v": v_full,         # [L, 2, 256]
        "v_center": v_center,
        "w_o": w_o,
    }


# =============================================================================
# 5. Exact Dense & QSA Top-2048 Sparse Attention Evaluation
# =============================================================================

def select_qsa_top2048_indices(
    q: torch.Tensor,  # [N_Q, 16, 256]
    k: torch.Tensor,  # [L, 2, 256]
    budget: int = QSA_SPARSE_BUDGET,
) -> Optional[torch.Tensor]:
    """
    Exact R=4 block-pooled Top-512 block selection (`budget=2048` tokens per query),
    mirroring Harmony's QSA indexer selection granularity (`512 x R=4` blocks).
    Returns `sel_idx [N_Q, budget]` or `None` if `L <= budget`.
    """
    L = k.shape[0]
    if L <= budget:
        return None
    n_blk = L // QSA_R_BLOCK
    k_blk = k.reshape(n_blk, QSA_R_BLOCK, N_KV_HEADS, HEAD_DIM).mean(dim=1)  # [n_blk, 2, 256]
    # Score each block across all 16 Q heads grouped by GQA (sum/max over GQA heads matching QSA shared selection)
    q_g = q.reshape(q.shape[0], N_KV_HEADS, GQA_GROUP, HEAD_DIM)
    # [N_Q, 2, 8, n_blk] -> max over 8 heads, sum over 2 KV heads -> [N_Q, n_blk]
    sc = torch.einsum("qkgd,bkd->qkgb", q_g, k_blk) * ATTN_SCALE
    blk_sc = sc.amax(dim=2).sum(dim=1)
    # Always include sink block 0 and final tail block (standard QSA causal window)
    blk_sc[:, 0] = 1e9
    blk_sc[:, -1] = 1e9
    n_sel_blk = budget // QSA_R_BLOCK
    top_blks = torch.topk(blk_sc, k=n_sel_blk, dim=-1, sorted=False).indices  # [N_Q, 512]
    top_blks = torch.sort(top_blks, dim=-1).values
    offs = torch.arange(QSA_R_BLOCK, device=q.device, dtype=torch.int64)
    sel_toks = (top_blks.unsqueeze(-1) * QSA_R_BLOCK + offs.view(1, 1, QSA_R_BLOCK)).reshape(q.shape[0], budget)
    return sel_toks


def compute_attention_outputs(
    q: torch.Tensor,         # [N_Q, 16, 256]
    gate: torch.Tensor,      # [N_Q, 16, 256]
    k: torch.Tensor,         # [L, 2, 256]
    v: torch.Tensor,         # [L, 2, 256]
    w_o: torch.Tensor,       # [2048, 4096]
    sel_idx: Optional[torch.Tensor] = None,  # [N_Q, S] or None (dense)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns `(probs [N_Q, 16, S], top1 [N_Q, 16], attn_head_out [N_Q, 16, 256], resid_out [N_Q, 2048])`.
    Computes exact FP32 softmax & weighted V sum.
    """
    N_Q = q.shape[0]
    q_g = q.reshape(N_Q, N_KV_HEADS, GQA_GROUP, HEAD_DIM)
    if sel_idx is None:
        # Full dense: [N_Q, 2, 8, L]
        logits = torch.einsum("qkgd,lkd->qkgl", q_g, k) * ATTN_SCALE
        probs = torch.softmax(logits, dim=-1)
        head_out = torch.einsum("qkgl,lkd->qkgd", probs, v)
    else:
        # Gather selected tokens per query: k_sel [N_Q, S, 2, 256]
        S = sel_idx.shape[1]
        k_sel = k[sel_idx]  # [N_Q, S, 2, 256]
        v_sel = v[sel_idx]  # [N_Q, S, 2, 256]
        logits = torch.einsum("qkgd,qskd->qkgs", q_g, k_sel) * ATTN_SCALE
        probs = torch.softmax(logits, dim=-1)
        head_out = torch.einsum("qkgs,qskd->qkgd", probs, v_sel)

    probs_flat = probs.reshape(N_Q, N_Q_HEADS, -1)
    top1 = probs_flat.argmax(dim=-1)
    head_out_flat = head_out.reshape(N_Q, N_Q_HEADS, HEAD_DIM)
    gated = head_out_flat * torch.sigmoid(gate)
    resid_out = gated.reshape(N_Q, N_Q_HEADS * HEAD_DIM) @ w_o.T
    return probs_flat, top1, head_out_flat, resid_out


def eval_against_reference(
    k_ref: torch.Tensor,
    v_ref: torch.Tensor,
    k_hat: torch.Tensor,
    v_hat: torch.Tensor,
    p_ref: torch.Tensor,
    top1_ref: torch.Tensor,
    hout_ref: torch.Tensor,
    rout_ref: torch.Tensor,
    p_hat: torch.Tensor,
    top1_hat: torch.Tensor,
    hout_hat: torch.Tensor,
    rout_hat: torch.Tensor,
) -> Dict[str, float]:
    eps = 1e-12
    # K / V tensor errors
    k_err_sq = (k_ref - k_hat).pow(2).sum().item()
    k_ref_sq = k_ref.pow(2).sum().item() + eps
    v_err_sq = (v_ref - v_hat).pow(2).sum().item()
    v_ref_sq = v_ref.pow(2).sum().item() + eps
    k_rel_l2_pct = 100.0 * math.sqrt(k_err_sq / k_ref_sq)
    v_rel_l2_pct = 100.0 * math.sqrt(v_err_sq / v_ref_sq)
    k_sqnr_db = 10.0 * math.log10(k_ref_sq / max(k_err_sq, 1e-30))
    v_sqnr_db = 10.0 * math.log10(v_ref_sq / max(v_err_sq, 1e-30))

    # Attention KL(p_ref || p_hat) per (query, head)
    p_r = p_ref.clamp(min=1e-12)
    p_h = p_hat.clamp(min=1e-12)
    kl_qh = (p_r * (torch.log(p_r) - torch.log(p_h))).sum(dim=-1).clamp(min=0.0)
    kl_mean = float(kl_qh.mean().item())
    kl_p95 = float(torch.quantile(kl_qh.reshape(-1), 0.95).item())

    # Top-1 attention argmax match (%)
    top1_match_pct = 100.0 * float((top1_ref == top1_hat).float().mean().item())

    # Pre-W_O head output cosine & rel L2 (per query, head)
    dot_h = (hout_ref * hout_hat).sum(dim=-1)
    n_hr = hout_ref.norm(dim=-1).clamp(min=eps)
    n_hh = hout_hat.norm(dim=-1).clamp(min=eps)
    cos_h = (dot_h / (n_hr * n_hh)).clamp(-1.0, 1.0)
    hout_cos_mean = float(cos_h.mean().item())
    hout_cos_min = float(cos_h.min().item())
    hout_rel_l2_pct = 100.0 * float(
        (hout_ref - hout_hat).norm(dim=-1).div(n_hr).mean().item()
    )

    # Post-W_O residual output cosine & rel L2 (per query)
    dot_r = (rout_ref * rout_hat).sum(dim=-1)
    n_rr = rout_ref.norm(dim=-1).clamp(min=eps)
    n_rh = rout_hat.norm(dim=-1).clamp(min=eps)
    cos_r = (dot_r / (n_rr * n_rh)).clamp(-1.0, 1.0)
    rout_cos_mean = float(cos_r.mean().item())
    rout_cos_min = float(cos_r.min().item())
    rout_rel_l2_pct = 100.0 * float(
        (rout_ref - rout_hat).norm(dim=-1).div(n_rr).mean().item()
    )

    return {
        "k_rel_l2_pct": round(k_rel_l2_pct, 4),
        "k_sqnr_db": round(k_sqnr_db, 2),
        "v_rel_l2_pct": round(v_rel_l2_pct, 4),
        "v_sqnr_db": round(v_sqnr_db, 2),
        "attn_kl_mean": round(kl_mean, 6),
        "attn_kl_p95": round(kl_p95, 6),
        "top1_match_pct": round(top1_match_pct, 2),
        "head_out_cos": round(hout_cos_mean, 6),
        "head_out_cos_min": round(hout_cos_min, 6),
        "head_out_rel_l2_pct": round(hout_rel_l2_pct, 4),
        "resid_out_cos": round(rout_cos_mean, 6),
        "resid_out_cos_min": round(rout_cos_min, 6),
        "resid_out_rel_l2_pct": round(rout_rel_l2_pct, 4),
    }


# =============================================================================
# 6. Selftest Suite
# =============================================================================

def run_selftest(device: torch.device) -> None:
    print(f"[selftest] Running on device={device} ...")
    h256 = torch.from_numpy(_H256_NP).to(device)
    h64 = torch.from_numpy(_H64_NP).to(device)

    # 1. Hadamard orthogonality & dot-product invariance
    err256 = (h256 @ h256.T - torch.eye(256, device=device)).abs().max().item()
    err64 = (h64 @ h64.T - torch.eye(64, device=device)).abs().max().item()
    assert err256 < 1e-5 and err64 < 1e-5, f"Hadamard non-orthogonal: {err256}, {err64}"
    q_t = torch.randn(8, 256, device=device)
    k_t = torch.randn(32, 256, device=device)
    dot_err = ((q_t @ k_t.T) - ((q_t @ h256) @ (k_t @ h256).T)).abs().max().item()
    assert dot_err < 1e-4, f"Dot invariance failed: {dot_err}"

    # 2. Exact kv_v_center + Hadamard output linearity
    p_t = torch.softmax(torch.randn(8, 32, device=device), dim=-1)
    v_t = torch.randn(32, 256, device=device) + 3.5
    vc_t = v_t.mean(dim=0)
    o_exact = p_t @ v_t
    o_vc_h = (p_t @ ((v_t - vc_t) @ h256)) @ h256 + vc_t
    vc_err = (o_exact - o_vc_h).abs().max().item()
    assert vc_err < 1e-4, f"v_center linearity failed: {vc_err}"

    # 3. Exact K8V4_G64 bit-faithful verification against C reference equations
    rng = np.random.default_rng(123)
    k_np = rng.standard_normal((1, 2, 256)).astype(np.float32) * 4.0
    v_np = rng.standard_normal((1, 2, 256)).astype(np.float32) * 2.0 + 1.5
    vc_np = np.full((2, 256), 1.5, dtype=np.float32)
    kh_t, vh_t = quant_dequant_k8v4_g64_live(
        torch.from_numpy(k_np).to(device),
        torch.from_numpy(v_np).to(device),
        torch.from_numpy(vc_np).to(device),
    )
    # Scalar C-reference check on head 0 group 0
    ak0 = float(np.max(np.abs(k_np[0, 0, :64])))
    sk0 = float(np.float16(ak0 / 127.0))
    kq0 = np.clip(np.rint(k_np[0, 0, :64] / sk0), -127, 127) * sk0
    assert np.allclose(kh_t[0, 0, :64].cpu().numpy(), kq0, atol=1e-5), "K8V4 K mismatch vs C ref"
    av0 = float(np.max(np.abs(v_np[0, 0, :64] - vc_np[0, :64])))
    sv0 = float(np.float16(av0 / 7.5))
    vq0 = np.clip(np.rint((v_np[0, 0, :64] - vc_np[0, :64]) / sv0 + 7.5), 0, 15)
    vr0 = (2.0 * vq0 - 15.0) * (0.5 * sv0) + vc_np[0, :64]
    assert np.allclose(vh_t[0, 0, :64].cpu().numpy(), vr0, atol=1e-5), "K8V4 V mismatch vs C ref"

    # 4. Sinkhorn dual-scaling reduces extreme channel x token imbalance
    frame = torch.randn(4, 256, 64, device=device)
    ch_mult = torch.exp(torch.linspace(-2.0, 2.5, 256, device=device)).view(1, 256, 1)
    tok_mult = torch.exp(torch.linspace(-1.5, 2.2, 64, device=device)).view(1, 1, 64)
    skewed = frame * ch_mult * tok_mult
    sr, sc, init_imb, best_imb = sinkhorn_dual_scale_log(skewed, n_iters=16)
    assert best_imb < init_imb * 0.15, f"Sinkhorn failed to shrink imbalance: {init_imb} -> {best_imb}"
    assert torch.isfinite(sr).all() and torch.isfinite(sc).all()

    # 5. Byte-accounting invariants (Pigeonhole floor for 2x256 K4V2 == 384 B/tok/L!)
    k8v4_acc = FORMAT_SPECS["K8V4_G64_live"].hardware_accounting()
    assert k8v4_acc["amortized_bpt"] == 800.0
    assert k8v4_acc["r4_payload_bytes"] == 3200
    assert k8v4_acc["r4_blocks_per_4k_sector"] == 1
    k4v2_g64_acc = FORMAT_SPECS["KVarN_K4V2_G64_vc"].hardware_accounting()
    assert FORMAT_SPECS["KVarN_K4V2_G64_vc"].k_code_bpt + FORMAT_SPECS["KVarN_K4V2_G64_vc"].v_code_bpt == 384
    assert k4v2_g64_acc["amortized_bpt"] == 428.0
    assert k4v2_g64_acc["ratio_vs_k8v4"] < 2.09, "Impossible >2.083x ratio violated!"
    k4v3_acc = FORMAT_SPECS["Hadamard_RTN_K4V3_G64_vc"].hardware_accounting()
    assert k4v3_acc["amortized_bpt"] == 480.0 and k4v3_acc["r4_blocks_per_4k_sector"] == 2

    # 6. Smoke run of ALL 15 formats on synthetic L=256 (verify finite & monotonic SQNR)
    k_sm = torch.randn(256, 2, 256, device=device) * 3.0
    v_sm = torch.randn(256, 2, 256, device=device) * 1.5 + 2.0
    vc_sm = torch.full((2, 256), 2.0, device=device)
    sqnrs: Dict[str, Tuple[float, float]] = {}
    for fname in FORMAT_SPECS:
        kh, vh, _ = run_kv_format(fname, k_sm, v_sm, vc_sm, h256, h64)
        assert torch.isfinite(kh).all() and torch.isfinite(vh).all(), f"NaN/Inf in {fname}"
        ks = 10.0 * math.log10((k_sm.pow(2).sum().item() + 1e-12) / max((k_sm - kh).pow(2).sum().item(), 1e-30))
        vs = 10.0 * math.log10((v_sm.pow(2).sum().item() + 1e-12) / max((v_sm - vh).pow(2).sum().item(), 1e-30))
        sqnrs[fname] = (ks, vs)
    assert sqnrs["FP16"][0] > sqnrs["K8V4_G64_live"][0] > sqnrs["KVarN_K4V2_G64_vc"][0]
    assert sqnrs["K8V4_G64_live"][1] > sqnrs["Hadamard_RTN_K4V3_G64_vc"][1] > sqnrs["KVarN_K4V2_G64_vc"][1]
    print(
        f"[selftest] PASS: all 6 checks passed "
        f"(Sinkhorn imb {init_imb:.1f}->{best_imb:.2f}, "
        f"SQNR K/V: K8V4={sqnrs['K8V4_G64_live'][0]:.1f}/{sqnrs['K8V4_G64_live'][1]:.1f} dB, "
        f"KVarN_K4V2={sqnrs['KVarN_K4V2_G64_vc'][0]:.1f}/{sqnrs['KVarN_K4V2_G64_vc'][1]:.1f} dB)"
    )


# =============================================================================
# 7. Main Benchmark Orchestrator & Verdict
# =============================================================================

def _aggregate_metrics(rows: List[Dict[str, float]]) -> Dict[str, float]:
    keys = rows[0].keys()
    out: Dict[str, float] = {}
    for k in keys:
        vals = [r[k] for r in rows]
        if k.endswith("_min"):
            out[k] = round(min(vals), 6)
        elif k.endswith("_p95"):
            out[k] = round(max(vals), 6)
        else:
            out[k] = round(sum(vals) / len(vals), 6)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Rule #1/Rule #2 Real-Data Ceiling Proof for KVarN K4V2 on Qwen4 QSA")
    parser.add_argument("--selftest", action="store_true", help="Run fast self-verification and exit")
    parser.add_argument(
        "--q4rm",
        type=Path,
        default=REPO_ROOT / "hw_quant" / "out_v4" / "Qwen4-35B-A3B-Harmony-V4_fitq_10g_base.q4rm",
        help="Path to Harmony .q4rm trunk containing real QSA layer weights",
    )
    parser.add_argument(
        "--golden-dir",
        type=Path,
        default=REPO_ROOT / "models" / "golden",
        help="Path to captured golden Qwen4 activations",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=[3, 19, 39],
        help="QSA layer IDs to evaluate (subset of 3,7,11,15,19,23,27,31,35,39)",
    )
    parser.add_argument(
        "--seq-lens",
        type=int,
        nargs="+",
        default=[4096, 16384, 32768],
        help="Sequence lengths to evaluate",
    )
    parser.add_argument("--n-queries", type=int, default=32, help="Decode query count per (layer, seq_len)")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=THIS_DIR / "kvarn_k4v2_ceiling_report.json",
        help="Output JSON report path",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.selftest:
        run_selftest(device)
        return

    # Always run selftest first as pre-gate
    run_selftest(device)

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"\n[bench] Loading real Qwen4-35B-A3B QSA layers {args.layers} from {args.q4rm.name} on {gpu_name} ...")
    t_start = time.perf_counter()
    qsa_weights = load_qsa_layers_from_q4rm(args.q4rm, args.layers)
    golden_check = verify_l3_against_golden(qsa_weights[3], args.golden_dir) if 3 in qsa_weights else None
    if golden_check:
        print(f"[bench] Golden L3 QSA verification: {golden_check}")
    act_profile = load_real_activation_profile(args.golden_dir)

    h256 = torch.from_numpy(_H256_NP).to(device)
    h64 = torch.from_numpy(_H64_NP).to(device)

    # 1. Exact Rule #2 Byte & SM8850 Hardware Accounting Table
    hw_table: Dict[str, Dict[str, Any]] = {}
    print("\n=== Rule #2 Exact Hardware Accounting (2 KV heads x 256 dim = 512 K + 512 V, 11 layers) ===")
    print(
        f"{'Format':<28} {'B/tok':>6} {'vsK8V4':>7} {'vsFP16':>7} {'R4_B':>6} "
        f"{'R4/4K':>5} {'Hot137M':>8} {'1M_4K_GiB':>10} {'SelfR4':>7}"
    )
    for fname, spec in FORMAT_SPECS.items():
        acc = spec.hardware_accounting()
        hw_table[fname] = acc
        print(
            f"{fname:<28} {acc['amortized_bpt']:>6.1f} {acc['ratio_vs_k8v4']:>6.2f}x {acc['ratio_vs_fp16']:>6.2f}x "
            f"{acc['r4_payload_bytes']:>6d} {acc['r4_blocks_per_4k_sector']:>5d} "
            f"{acc['hot_ring_toks_in_137p5m']:>8d} {acc['spill_1m_4k_aligned_gib']:>10.2f} "
            f"{'YES' if acc['self_contained_r4'] else 'NO':>7}"
        )

    # 2. Evaluate all formats across (seq_len, layer, dense/qsa_top2048) + adversarial 16K
    detailed: Dict[str, Any] = {}
    summary_by_regime: Dict[str, Dict[str, Dict[str, float]]] = {}
    sinkhorn_timing: Dict[str, List[float]] = {}
    entropy_stats: Dict[str, float] = {}

    regimes: List[Tuple[str, int, bool, bool]] = [(f"std_{L}", L, False, False) for L in args.seq_lens]
    regimes.append(("mod_ent_16384", 16384, False, True))
    regimes.append(("adv_sink_16384", 16384, True, False))

    for reg_name, L, is_adv, is_mod in regimes:
        print(
            f"\n[bench] === Regime: {reg_name} (L={L}, adversarial={is_adv}, "
            f"moderate_entropy={is_mod}, layers={args.layers}) ==="
        )
        dense_rows: Dict[str, List[Dict[str, float]]] = {f: [] for f in FORMAT_SPECS}
        sparse_rows: Dict[str, List[Dict[str, float]]] = {f: [] for f in FORMAT_SPECS}
        ent_dense_vals: List[float] = []
        ent_sparse_vals: List[float] = []
        v_center_cos_vals: List[float] = []

        for lid in args.layers:
            lw = qsa_weights[lid]
            data = generate_realistic_qsa_sequence(
                lw, act_profile, seq_len=L, n_queries=args.n_queries,
                device=device, adversarial=is_adv, moderate_entropy=is_mod,
            )
            q, gate, k, v, vc, w_o = data["q"], data["gate"], data["k"], data["v"], data["v_center"], data["w_o"]

            # Sanity check: empirical E[V] matches real kv_v_center!
            v_mean = v.mean(dim=0)
            vc_cos = float(
                (v_mean * vc).sum().item() / (v_mean.norm().item() * vc.norm().item() + 1e-12)
            )
            v_center_cos_vals.append(vc_cos)

            # Exact FP32 reference (Dense + QSA Top-2048 Sparse)
            p_ref_d, t1_ref_d, ho_ref_d, ro_ref_d = compute_attention_outputs(q, gate, k, v, w_o, sel_idx=None)
            ent_d = float((-(p_ref_d.clamp(min=1e-12) * p_ref_d.clamp(min=1e-12).log()).sum(dim=-1)).mean().item())
            ent_dense_vals.append(ent_d)

            sel_idx = select_qsa_top2048_indices(q, k, budget=QSA_SPARSE_BUDGET)
            p_ref_s, t1_ref_s, ho_ref_s, ro_ref_s = compute_attention_outputs(q, gate, k, v, w_o, sel_idx=sel_idx)
            ent_s = float((-(p_ref_s.clamp(min=1e-12) * p_ref_s.clamp(min=1e-12).log()).sum(dim=-1)).mean().item())
            ent_sparse_vals.append(ent_s)

            for fname in FORMAT_SPECS:
                kh, vh, aux = run_kv_format(fname, k, v, vc, h256, h64)
                if aux["k_sinkhorn_ms"] > 0.0:
                    n_tiles = L // FORMAT_SPECS[fname].group_toks
                    sinkhorn_timing.setdefault(fname, []).append(aux["k_sinkhorn_ms"] / float(n_tiles))

                p_d, t1_d, ho_d, ro_d = compute_attention_outputs(q, gate, kh, vh, w_o, sel_idx=None)
                m_d = eval_against_reference(
                    k, v, kh, vh, p_ref_d, t1_ref_d, ho_ref_d, ro_ref_d, p_d, t1_d, ho_d, ro_d
                )
                if aux["k_init_imb"] > 0.0:
                    m_d["k_init_imb"] = round(aux["k_init_imb"], 2)
                    m_d["k_best_imb"] = round(aux["k_best_imb"], 2)
                if aux["v_init_imb"] > 0.0:
                    m_d["v_init_imb"] = round(aux["v_init_imb"], 2)
                    m_d["v_best_imb"] = round(aux["v_best_imb"], 2)
                dense_rows[fname].append(m_d)

                p_s, t1_s, ho_s, ro_s = compute_attention_outputs(q, gate, kh, vh, w_o, sel_idx=sel_idx)
                m_s = eval_against_reference(
                    k, v, kh, vh, p_ref_s, t1_ref_s, ho_ref_s, ro_ref_s, p_s, t1_s, ho_s, ro_s
                )
                sparse_rows[fname].append(m_s)

            del data, q, gate, k, v, p_ref_d, p_ref_s
            if device.type == "cuda":
                torch.cuda.empty_cache()

        entropy_stats[f"{reg_name}_dense_H_nats"] = round(sum(ent_dense_vals) / len(ent_dense_vals), 3)
        entropy_stats[f"{reg_name}_qsa2048_H_nats"] = round(sum(ent_sparse_vals) / len(ent_sparse_vals), 3)
        entropy_stats[f"{reg_name}_empV_vs_vcenter_cos"] = round(sum(v_center_cos_vals) / len(v_center_cos_vals), 4)

        agg_d = {f: _aggregate_metrics(dense_rows[f]) for f in FORMAT_SPECS}
        agg_s = {f: _aggregate_metrics(sparse_rows[f]) for f in FORMAT_SPECS}
        summary_by_regime[f"{reg_name}_dense"] = agg_d
        summary_by_regime[f"{reg_name}_qsa2048"] = agg_s
        detailed[reg_name] = {
            "layers": args.layers,
            "dense_per_layer": {f: {str(args.layers[i]): dense_rows[f][i] for i in range(len(args.layers))} for f in FORMAT_SPECS},
            "qsa2048_per_layer": {f: {str(args.layers[i]): sparse_rows[f][i] for i in range(len(args.layers))} for f in FORMAT_SPECS},
        }

        print(
            f"  [stats] emp E[V] vs kv_v_center cos={entropy_stats[f'{reg_name}_empV_vs_vcenter_cos']:.4f} | "
            f"attn H dense={entropy_stats[f'{reg_name}_dense_H_nats']:.2f} nats, "
            f"QSA-2048={entropy_stats[f'{reg_name}_qsa2048_H_nats']:.2f} nats"
        )
        print(
            f"  {'Format':<26} {'B/t':>5} {'K_dB':>5} {'V_dB':>5} | "
            f"{'D_KL':>8} {'D_Top1':>6} {'D_Hcos':>8} {'D_Rcos':>8} | "
            f"{'S_KL':>8} {'S_Top1':>6} {'S_Hcos':>8} {'S_Rcos':>8}"
        )
        for fname in FORMAT_SPECS:
            md = agg_d[fname]
            ms = agg_s[fname]
            bpt = hw_table[fname]["amortized_bpt"]
            print(
                f"  {fname:<26} {bpt:>5.0f} {md['k_sqnr_db']:>5.1f} {md['v_sqnr_db']:>5.1f} | "
                f"{md['attn_kl_mean']:>8.5f} {md['top1_match_pct']:>5.1f}% {md['head_out_cos']:>8.5f} {md['resid_out_cos']:>8.5f} | "
                f"{ms['attn_kl_mean']:>8.5f} {ms['top1_match_pct']:>5.1f}% {ms['head_out_cos']:>8.5f} {ms['resid_out_cos']:>8.5f}"
            )

    # 3. Compute Gate-3 Verdict per Format
    gate_eval: Dict[str, Dict[str, Any]] = {}
    for fname in FORMAT_SPECS:
        std32_d = summary_by_regime["std_32768_dense"][fname]
        std32_s = summary_by_regime["std_32768_qsa2048"][fname]
        mod16_s = summary_by_regime["mod_ent_16384_qsa2048"][fname]
        adv16_s = summary_by_regime["adv_sink_16384_qsa2048"][fname]
        acc = hw_table[fname]
        worst_kl = max(std32_d["attn_kl_mean"], std32_s["attn_kl_mean"], mod16_s["attn_kl_mean"], adv16_s["attn_kl_mean"])
        worst_hcos = min(std32_d["head_out_cos"], std32_s["head_out_cos"], mod16_s["head_out_cos"], adv16_s["head_out_cos"])
        worst_rcos = min(std32_d["resid_out_cos"], std32_s["resid_out_cos"], mod16_s["resid_out_cos"], adv16_s["resid_out_cos"])
        mod_hcos = mod16_s["head_out_cos"]
        pass_kl = worst_kl <= GATE3_MAX_KL
        pass_hcos = worst_hcos >= GATE3_MIN_COS
        pass_mod_hcos = mod_hcos >= GATE3_MIN_COS
        pass_rcos = worst_rcos >= GATE3_MIN_COS
        pass_density_2p8 = acc["ratio_vs_k8v4"] >= GATE3_TARGET_DENSITY_VS_K8V4
        pass_density_1p5 = acc["ratio_vs_k8v4"] >= 1.45
        gate_eval[fname] = {
            "amortized_bpt": acc["amortized_bpt"],
            "ratio_vs_k8v4": acc["ratio_vs_k8v4"],
            "worst_kl_mean": round(worst_kl, 6),
            "mod16_kl_mean": round(mod16_s["attn_kl_mean"], 6),
            "worst_head_cos": round(worst_hcos, 6),
            "mod16_head_cos": round(mod_hcos, 6),
            "worst_resid_cos": round(worst_rcos, 6),
            "pass_kl_le_0p005": pass_kl,
            "pass_head_cos_ge_0p999": pass_hcos,
            "pass_mod_head_cos_ge_0p999": pass_mod_hcos,
            "pass_resid_cos_ge_0p999": pass_rcos,
            "pass_quality_gate": bool(pass_kl and pass_hcos),
            "pass_quality_mod_ent": bool(pass_kl and pass_mod_hcos),
            "pass_nominal_2p8x_density": pass_density_2p8,
            "pass_1p5x_density": pass_density_1p5,
        }

    # Sinkhorn HVX cycle/FLOPs analytical estimate for 16 iters on [2, 256, G]
    # Per iter: 2x (mean + var + exp/div + log) over 2*256*G floats = ~24 FLOPs/elem -> 384 FLOPs/elem total.
    # For G=64: 2*256*64 = 32,768 elems -> 12.6M FLOPs per layer per 64 toks = 197K FLOPs/tok/layer (2.16M FLOPs/tok across 11L).
    # Amortized HVX v81 cost (~100 GFLOPS sustained scalar/HVX F32): ~0.02–0.08 ms/tok amortized, BUT 1.3–5.0 ms spike every 64th token!
    sinkhorn_cost_summary = {
        "gpu_ms_per_tile_measured": {k: round(sum(v) / len(v), 4) for k, v in sinkhorn_timing.items()},
        "flops_per_tile_g64_per_layer_k_only": 16 * 24 * 2 * 256 * 64,
        "amortized_flops_per_tok_11_layers_k_only": int((16 * 24 * 2 * 256 * 64 / 64) * QSA_KV_LAYERS),
        "p99_spike_note": "Runs once every G=64 (or 128) decode tokens across 11 layers; requires rolling FP16 tail buffer of 11*G*2048 B.",
    }

    kvarn_k4v2_pass_all = any(
        gate_eval[f]["pass_quality_gate"] and gate_eval[f]["pass_nominal_2p8x_density"]
        for f in FORMAT_SPECS if "K4V2" in f
    )
    kvarn_k4v2_pass_quality = any(
        gate_eval[f]["pass_quality_gate"]
        for f in FORMAT_SPECS if "K4V2" in f
    )

    elapsed_s = round(time.perf_counter() - t_start, 2)
    report = {
        "meta": {
            "script": "hw_quant/v4/test_kvarn_k4v2_ceiling.py",
            "device": gpu_name,
            "q4rm_name": args.q4rm.name,
            "layers": args.layers,
            "seq_lens": args.seq_lens,
            "n_queries": args.n_queries,
            "elapsed_sec": elapsed_s,
            "golden_l3_verification": golden_check,
        },
        "v5_gate3_thresholds": {
            "max_attn_kl": GATE3_MAX_KL,
            "min_attn_out_cos": GATE3_MIN_COS,
            "nominal_density_vs_k8v4": GATE3_TARGET_DENSITY_VS_K8V4,
            "pigeonhole_floor_k4v2_2x256_bpt": 384,
            "pigeonhole_max_ratio_vs_k8v4": round(800.0 / 384.0, 4),
        },
        "hardware_accounting": hw_table,
        "regime_diagnostics": entropy_stats,
        "summary_by_regime": summary_by_regime,
        "gate3_evaluation": gate_eval,
        "sinkhorn_cost": sinkhorn_cost_summary,
        "verdict": {
            "kvarn_k4v2_vs_gate3_full_bar": "GO" if kvarn_k4v2_pass_all else "NO-GO",
            "kvarn_k4v2_vs_quality_bar_only": "PASS" if kvarn_k4v2_pass_quality else "FAIL",
        },
        "detailed": detailed,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[bench] Done in {elapsed_s}s! Report written to {args.out_json.name}")
    print("\n=== V5-Gate-3 Verdict Summary ===")
    for fname, ge in gate_eval.items():
        status = "PASS_QUAL" if ge["pass_quality_gate"] else "FAIL_QUAL"
        print(
            f"  {fname:<26} {ge['amortized_bpt']:>5.0f}B ({ge['ratio_vs_k8v4']:>4.2f}x) | "
            f"worst_KL={ge['worst_kl_mean']:.5f} worst_Hcos={ge['worst_head_cos']:.5f} "
            f"worst_Rcos={ge['worst_resid_cos']:.5f} -> {status}"
        )


if __name__ == "__main__":
    main()
