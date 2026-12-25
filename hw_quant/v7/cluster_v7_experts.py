#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""cluster_v7_experts.py — Harmony V7 Bilingual 2 MiB / 4 MiB Co-Activation UFS Expert Super-Clustering & 0-ULP .q4rm Repacker (V2).

Maximizes 8 GB / 12 GB / 16 GB effective UFS & SMMU/TLB bandwidth during autoregressive and
batched speculative verification (`B=4..8`, `DFlash2 K=8`) with **+0 B runtime remap overhead**
and **0-ULP mathematical bit-equivalence (`0.000%` intelligence change)**:

  1. **Bilingual (AR + EN + Code) Window-8 Co-Activation Affinity Graph (`40 x 256 x 256`):**
       - Computes per-domain sliding Window-`W` (`W=8`) co-activation counts & Positive
         Pointwise Mutual Information (`PPMI`) without ever crossing document or domain
         boundaries, then fuses domains via weighted mixture + domain-max clique preservation
         (default `arabic=0.45, english=0.30, code=0.25`) so tight Arabic-only cliques AND
         Code-only cliques are both preserved without mutual dilution.
       - Supports single-trace `.npz`, bilingual multi-domain `.npz` (`arabic_*`, `english_*`,
         `code_*`), and cross-domain `sensitivity.json` (`route_counts`) fallback.
  2. **Spectral + Greedy-Clique `2 MiB / 4 MiB` Sequential UFS Super-Extent Packer + 2-Opt:**
       - Preserves strict frequency tiers (default `16|32|64|144`) so hot experts sit
         contiguously at each layer's head for 8 GB / 12 GB SLRU caches.
       - Seeds each tier via Fiedler spectral seriation (`L_sym = I - D^{-1/2} A D^{-1/2}`),
         greedily forms mixed-code size-aware (`fq1p5` `592 KiB` / `fq3` `1,168 KiB` / `fq4`
         `1,552 KiB`) `2 MiB` or `4 MiB` sequential UFS read extents (**0 B** intra-layer pad),
         and applies bounded deterministic 2-opt swap refinement to maximize extent co-residency
         and contiguous `preadv` burst length.
  3. **FITQ 2.0 Mixed-Code (`fq1p5`/`fq3`/`fq4`/`plain8`) Bit-Exact `.q4rm` Repack & Verification:**
       - Permutes expert slabs + `q4_expert_desc_t` entries per layer starting on a `2 MiB`
         boundary (`expert_data_off % 2 MiB == 0`) with an automatic `<= 12,168,454,144 B`
         (16 GB phone cap) inter-layer alignment guard (`2 MiB -> 4 KiB` fallback if mixed-code
         layer padding would exceed `--max-q4rm-bytes`).
       - Permutes `mlp.gate.weight` (`tid=70`, `Q4_TID_FFN_GATE_INP`) router rows identically
         across `BF16`/`F16`/`F32` row-major AND lossless `Q4_QT_HVX_P12_BF16` (`"P12B"`).
       - Strict `--verify-bitexact` validates 100% of expert payloads via streaming SHA-256,
         all `tid=70` routers 0-ULP, all non-expert segments, and every embedded FITQ 2.0
         `"FTQ2"` 128B sub-header (`code_id == qt - 80`, 128B-aligned `tiles_off`/`srow_off`/
         `insign_off`/`outsign_off`, normal-finite FP32 `s_row`, banned-code enforcement).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(THIS_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# =============================================================================
# Canonical Harmony `.q4rm` & FITQ 2.0 (`FTQ2`) Binary Constants
# =============================================================================

Q4_MAGIC_RM = 0x4D523451
Q4_FORMAT_VERSION = 0x00010000
Q4_HEADER_BYTES = 4096
Q4_ALIGN_HVX = 128
Q4_ALIGN_PAGE = 4096
PAGE_2M = 2 * 1024 * 1024
PAGE_4M = 4 * 1024 * 1024
V7_MAX_Q4RM_BYTES = 12_168_454_144

Q4_MODEL_FLAG_HAS_CRC32 = 1 << 6

Q4_QT_F32 = 0
Q4_QT_F16 = 1
Q4_QT_BF16 = 2
Q4_QT_HVX_P12_BF16 = 64

Q4_QT_HVX_FITQ2_BASE = 80
Q4_QT_HVX_FITQ2_FQ0P5 = 80
Q4_QT_HVX_FITQ2_FQ1P5 = 84
Q4_QT_HVX_FITQ2_FQ2P5 = 87
Q4_QT_HVX_FITQ2_FQ3 = 88
Q4_QT_HVX_FITQ2_FQ4 = 90
Q4_QT_HVX_FITQ2_PLAIN8 = 95

Q4_LAYOUT_ROW_MAJOR = 3
Q4_LAYOUT_HVX_FITQ32 = 7
Q4_LAYOUT_HVX_P12 = 8
Q4_LAYOUT_HVX_FITQ2_32 = 10

Q4_TID_FFN_GATE_INP = 70  # mlp.gate.weight [K=2048, N=256]

Q4_P12_FLAG_EX_SPLIT256 = 1 << 2

Q4_FITQ2_MAT_MAGIC = 0x32515446  # "FTQ2" LE
Q4_FITQ2_MAT_VERSION = 2
Q4_FITQ2_FLAG_IN_SIGNS = 1 << 0
Q4_FITQ2_FLAG_OUT_SIGNS = 1 << 1
Q4_FITQ2_FLAG_SROW_FP32 = 1 << 2
Q4_FITQ2_FLAG_TILE_INMAJOR = 1 << 3
Q4_FITQ2_FLAG_SIGNED_I8 = 1 << 4
FP32_MIN_NORMAL = float(np.ldexp(1.0, -126))

FITQ2_CODE_ID_TO_NAME: dict[int, str] = {
    0: "fq0p5",
    1: "fq0p75",
    2: "fq1",
    3: "fq1p25",
    4: "fq1p5",
    5: "fq1p75",
    6: "fq2",
    7: "fq2p5",
    8: "fq3",
    9: "fq3p5",
    10: "fq4",
    11: "fq4p5",
    12: "fq5",
    13: "fq5p5",
    14: "fq6",
    15: "plain8",
}

_TDESC_FMT = "<QQ4I6I6I4I4H4BIbB14s"
_EDESC_FMT = "<Q8I5I5I5I4HBbHIIfI"
_FTQ2_HDR_FMT = "<IHHHHHHIIffIIIIII72s"
assert struct.calcsize(_TDESC_FMT) == 128
assert struct.calcsize(_EDESC_FMT) == 128
assert struct.calcsize(_FTQ2_HDR_FMT) == 128

_STREAM_CHUNK = 8 * 1024 * 1024

# Binary expert permutation map container ("Q4EP", 64 B header)
Q4EP_MAGIC = 0x50453451  # "Q4EP" LE
Q4EP_VERSION = 1
_Q4EP_HDR_FMT = "<8I32s"
assert struct.calcsize(_Q4EP_HDR_FMT) == 64

DEFAULT_TIERS: tuple[int, ...] = (16, 32, 64, 144)
DEFAULT_BILINGUAL_WEIGHTS: dict[str, float] = {
    "arabic": 0.45,
    "english": 0.30,
    "code": 0.25,
}


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def crc32_u32(data: bytes | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def recompute_rm_header_crc32(hdr: bytearray) -> int:
    struct.pack_into("<I", hdr, 24, 0)
    c = crc32_u32(hdr[:Q4_HEADER_BYTES])
    struct.pack_into("<I", hdr, 24, c)
    return c


def parse_domain_weights(raw: str | None) -> dict[str, float]:
    """Parse comma-separated `domain=weight` pairs (e.g. `arabic=0.45,english=0.30,code=0.25`)."""
    if not raw or not str(raw).strip():
        return dict(DEFAULT_BILINGUAL_WEIGHTS)
    out: dict[str, float] = {}
    for item in str(raw).split(","):
        tok = item.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"Invalid --domain-weights entry {tok!r}; expected key=float")
        k, v = tok.split("=", 1)
        val = float(v.strip())
        if val < 0.0 or not np.isfinite(val):
            raise ValueError(f"Invalid domain weight for {k!r}: {val}")
        out[k.strip().lower()] = val
    if not out or sum(out.values()) <= 0.0:
        raise ValueError("--domain-weights must contain positive total weight")
    return out


def _canonical_bilingual_bucket(domain_name: str) -> str:
    d = str(domain_name).strip().lower()
    if d in ("ar", "arabic", "multilingual") or d.startswith("ar_") or d.startswith("arabic"):
        return "arabic"
    if d in ("code", "coding", "agentic", "cua", "structured") or "code" in d or "tool" in d:
        return "code"
    if d in ("en", "english", "general", "chat", "stem", "long_context") or d.startswith("en_"):
        return "english"
    return d


def _resolve_domain_weights(
    domains: Sequence[str],
    domain_weights: Mapping[str, float] | None,
) -> dict[str, float]:
    """Resolve normalized non-negative domain weights over `domains`, supporting bilingual aliases."""
    doms = list(domains)
    if not doms:
        raise ValueError("Domain list is empty")
    if not domain_weights:
        return {d: 1.0 / float(len(doms)) for d in doms}

    w_map = {str(k).strip().lower(): float(v) for k, v in domain_weights.items()}
    raw_w: dict[str, float] = {}
    bucket_counts: dict[str, int] = {}
    for d in doms:
        b = _canonical_bilingual_bucket(d)
        bucket_counts[b] = bucket_counts.get(b, 0) + 1

    for d in doms:
        dl = d.strip().lower()
        b = _canonical_bilingual_bucket(dl)
        if dl in w_map:
            raw_w[d] = w_map[dl]
        elif b in w_map:
            raw_w[d] = w_map[b] / float(max(1, bucket_counts[b]))
        else:
            raw_w[d] = 1.0 / float(len(doms))

    tot = sum(raw_w.values())
    if tot <= 0.0:
        return {d: 1.0 / float(len(doms)) for d in doms}
    return {d: raw_w[d] / tot for d in doms}


# =============================================================================
# 1. Offline Window-8 & Bilingual (AR + EN + Code) Co-Activation PMI Affinity
# =============================================================================

def compute_window_pmi_affinity(
    sequences: Sequence[np.ndarray] | np.ndarray,
    *,
    win_size: int = 8,
    n_experts: int = 256,
    smooth_i: float = 0.5,
    smooth_ij: float = 0.01,
    base_cooc_weight: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Window-`win_size` co-activation counts, PPMI, and frequency-weighted affinity.

    Args:
        sequences: Either a single 2D int array `[T, top_k]` or a list of 2D arrays
            (one per document, so sliding windows never cross document boundaries).
        win_size: Sliding window width in tokens (default 8, matching DFlash2 K=8).
        n_experts: Number of experts per layer (default 256).

    Returns:
        `(affinity[E, E], ppmi[E, E], c_i[E], c_ij[E, E])` as float64 arrays.
    """
    if isinstance(sequences, np.ndarray):
        seq_list = [sequences]
    else:
        seq_list = [np.asarray(s) for s in sequences]

    c_i = np.zeros(n_experts, dtype=np.float64)
    c_ij = np.zeros((n_experts, n_experts), dtype=np.float64)
    total_windows = 0

    for seq in seq_list:
        if seq.ndim != 2 or seq.shape[0] == 0:
            continue
        t_len = int(seq.shape[0])
        w = min(int(win_size), t_len)
        n_w = t_len - w + 1
        for t in range(n_w):
            u = np.unique(seq[t : t + w].ravel())
            c_i[u] += 1.0
            c_ij[np.ix_(u, u)] += 1.0
        total_windows += n_w

    np.fill_diagonal(c_ij, 0.0)
    denom = float(max(1, total_windows)) + 2.0 * float(smooth_i)
    p_i = (c_i + float(smooth_i)) / denom
    p_ij = (c_ij + float(smooth_ij)) / denom
    outer = np.maximum(p_i[:, None] * p_i[None, :], 1e-18)
    ppmi = np.maximum(0.0, np.log(np.maximum(p_ij / outer, 1e-18)))
    ppmi = 0.5 * (ppmi + ppmi.T)
    np.fill_diagonal(ppmi, 0.0)

    # Frequency-weighted co-activation affinity: co-active hot pairs dominate 2 MiB/4 MiB extents
    affinity = c_ij * (float(base_cooc_weight) + ppmi)
    affinity = 0.5 * (affinity + affinity.T)
    np.fill_diagonal(affinity, 0.0)
    return affinity, ppmi, c_i, c_ij


def compute_bilingual_coactivation_affinity(
    traces_by_domain: Mapping[str, Sequence[np.ndarray] | np.ndarray],
    *,
    domain_weights: Mapping[str, float] | None = None,
    win_size: int = 8,
    n_experts: int = 256,
    domain_max_boost: float = 0.35,
    smooth_i: float = 0.5,
    smooth_ij: float = 0.01,
    base_cooc_weight: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fuse multi-domain (AR + EN + Code) Window-W co-activation graphs without clique dilution.

    For each domain `d`, computes isolated Window-`win_size` co-activation affinity `A_d`
    (never crossing document or domain boundaries), normalizes `A_d` and `c_d` so shorter
    domains (e.g. Arabic) are never drowned out by high-volume domains, and combines:
        A_bi = sum_d w_d * A_d_norm + domain_max_boost * max_d(w_d * A_d_norm)
    so BOTH strong Arabic-only cliques AND Code-only cliques pack into contiguous 2 MiB / 4 MiB
    UFS sequential extents.
    """
    domains = sorted(traces_by_domain.keys())
    if not domains:
        raise ValueError("traces_by_domain is empty")
    w_norm = _resolve_domain_weights(domains, domain_weights or DEFAULT_BILINGUAL_WEIGHTS)

    aff_mix = np.zeros((n_experts, n_experts), dtype=np.float64)
    aff_max = np.zeros((n_experts, n_experts), dtype=np.float64)
    freq_mix = np.zeros(n_experts, dtype=np.float64)
    per_domain_info: dict[str, Any] = {}

    for dom in domains:
        aff_d, ppmi_d, c_i_d, c_ij_d = compute_window_pmi_affinity(
            traces_by_domain[dom],
            win_size=win_size,
            n_experts=n_experts,
            smooth_i=smooth_i,
            smooth_ij=smooth_ij,
            base_cooc_weight=base_cooc_weight,
        )
        nz = aff_d[aff_d > 0.0]
        scale_a = float(np.mean(nz)) if nz.size > 0 else 1.0
        a_norm = aff_d / max(scale_a, 1e-12)
        c_norm = c_i_d / max(float(np.sum(c_i_d)), 1.0)
        wd = float(w_norm[dom])
        wa = wd * a_norm
        aff_mix += wa
        aff_max = np.maximum(aff_max, wa)
        freq_mix += wd * c_norm
        per_domain_info[dom] = {
            "weight": round(wd, 4),
            "active_experts": int(np.sum(c_i_d > 0.0)),
            "nonzero_edges": int(np.sum(c_ij_d > 0.0) // 2),
            "mean_ppmi_nz": round(float(np.mean(ppmi_d[ppmi_d > 0.0])), 4) if np.any(ppmi_d > 0.0) else 0.0,
        }

    aff_combined = aff_mix + float(domain_max_boost) * aff_max
    aff_combined = 0.5 * (aff_combined + aff_combined.T)
    np.fill_diagonal(aff_combined, 0.0)
    return aff_combined, freq_mix, {
        "domains": domains,
        "resolved_weights": {k: round(v, 4) for k, v in w_norm.items()},
        "domain_max_boost": float(domain_max_boost),
        "per_domain": per_domain_info,
    }


def compute_domain_pmi_affinity(
    route_counts_by_domain: Mapping[str, Mapping[str, Sequence[float | int]]],
    *,
    n_layers: int = 40,
    n_experts: int = 256,
    domain_weights: Mapping[str, float] | None = None,
    domain_max_boost: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute cross-domain co-activation PMI `(affinity[L,E,E], ppmi[L,E,E], freqs[L,E])` from sensitivity.json."""
    domains = sorted(route_counts_by_domain.keys())
    n_dom = len(domains)
    if n_dom == 0:
        raise ValueError("route_counts_by_domain is empty")
    w_norm = _resolve_domain_weights(domains, domain_weights)
    w_vec = np.asarray([w_norm[d] for d in domains], dtype=np.float64)

    aff_all = np.zeros((n_layers, n_experts, n_experts), dtype=np.float64)
    ppmi_all = np.zeros((n_layers, n_experts, n_experts), dtype=np.float64)
    freq_all = np.zeros((n_layers, n_experts), dtype=np.float64)

    for lid in range(n_layers):
        l_key = str(lid)
        mat = np.zeros((n_dom, n_experts), dtype=np.float64)
        for di, dom in enumerate(domains):
            arr = route_counts_by_domain[dom].get(l_key)
            if arr is not None:
                mat[di] = np.asarray(arr, dtype=np.float64)
        row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        p_d = mat / row_sums
        if domain_weights is None:
            freq = mat.sum(axis=0)
        else:
            freq = (w_vec[:, None] * p_d).sum(axis=0) * float(max(1.0, mat.sum()))
        freq_all[lid] = freq

        # Weighted joint co-occurrence across domain mixture: sum_d w_d * p_d(i) * p_d(j)
        p_i = (w_vec[:, None] * p_d).sum(axis=0)
        p_ij = (p_d.T * w_vec[None, :]) @ p_d
        np.fill_diagonal(p_ij, 0.0)
        outer = np.maximum(p_i[:, None] * p_i[None, :], 1e-18)
        ppmi = np.maximum(0.0, np.log(np.maximum(p_ij / outer, 1e-18)))
        ppmi = 0.5 * (ppmi + ppmi.T)
        np.fill_diagonal(ppmi, 0.0)
        aff = p_ij * (0.25 + ppmi)
        if domain_max_boost > 0.0:
            max_dom_cooc = np.zeros((n_experts, n_experts), dtype=np.float64)
            for di in range(n_dom):
                d_cooc = w_vec[di] * np.outer(p_d[di], p_d[di])
                np.fill_diagonal(d_cooc, 0.0)
                max_dom_cooc = np.maximum(max_dom_cooc, d_cooc)
            aff = aff + float(domain_max_boost) * max_dom_cooc * (0.25 + ppmi)
        aff = 0.5 * (aff + aff.T)
        np.fill_diagonal(aff, 0.0)
        aff_all[lid] = aff
        ppmi_all[lid] = ppmi

    return aff_all, ppmi_all, freq_all


# =============================================================================
# 2. Spectral + Greedy-Clique 2 MiB / 4 MiB UFS Super-Extent Packing + 2-Opt
# =============================================================================

def fiedler_spectral_order(affinity: np.ndarray, freqs: np.ndarray) -> list[int]:
    """Compute 1D spectral seriation via the Fiedler vector of normalized symmetric Laplacian."""
    n = int(affinity.shape[0])
    if n <= 2:
        return list(range(n))
    w = 0.5 * (affinity + affinity.T)
    w = np.maximum(w, 0.0)
    np.fill_diagonal(w, 0.0)
    w = w + 1e-12  # guarantee strict connectivity for deterministic Fiedler vector
    deg = w.sum(axis=1)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-15))
    lap = np.eye(n, dtype=np.float64) - (w * inv_sqrt_d[:, None] * inv_sqrt_d[None, :])
    lap = 0.5 * (lap + lap.T)
    _eigvals, eigvecs = np.linalg.eigh(lap)
    fiedler = eigvecs[:, 1]
    order = np.argsort(fiedler, kind="mergesort").tolist()
    # Deterministic orientation: place higher-frequency mass closer to index 0
    pos = np.arange(n, dtype=np.float64)
    if float(np.dot(freqs[order], pos)) > float(np.dot(freqs[order[::-1]], pos)):
        order = order[::-1]
    return order


def _greedy_2m_page_pack_tier(
    tier_ids: Sequence[int],
    affinity: np.ndarray,
    freqs: np.ndarray,
    expert_sizes: np.ndarray,
    *,
    start_offset: int = 0,
    page_bytes: int = PAGE_2M,
) -> list[int]:
    """V1 legacy tier packer: seed from Fiedler seriation and co-pack page bins (0 B pad)."""
    n = len(tier_ids)
    if n <= 2:
        return list(tier_ids)

    ids = list(tier_ids)
    sub_a = affinity[np.ix_(ids, ids)]
    f_loc = fiedler_spectral_order(sub_a, freqs[ids])
    ordered = [ids[k] for k in f_loc]

    used = [False] * n
    out: list[int] = []
    seed_rank = sorted(range(n), key=lambda idx: (-float(freqs[ordered[idx]]), idx))
    cur_off = int(start_offset)

    for s_idx in seed_rank:
        if used[s_idx]:
            continue
        used[s_idx] = True
        seed_e = ordered[s_idx]
        bucket = [seed_e]
        out.append(seed_e)
        cur_off += int(expert_sizes[seed_e])

        while True:
            rem_in_page = page_bytes - (cur_off % page_bytes)
            if rem_in_page == page_bytes:
                break
            best_j = -1
            best_sc = -1.0
            for j in range(n):
                if used[j]:
                    continue
                ej = ordered[j]
                if int(expert_sizes[ej]) <= rem_in_page:
                    aff_sum = sum(float(affinity[b_e, ej]) for b_e in bucket)
                    sc = aff_sum + 1e-6 * float(freqs[ej])
                    if sc > best_sc:
                        best_sc = sc
                        best_j = j
            if best_j < 0:
                break
            used[best_j] = True
            ej = ordered[best_j]
            bucket.append(ej)
            out.append(ej)
            cur_off += int(expert_sizes[ej])

    return out


def _tier_extent_objective(
    order: Sequence[int],
    affinity: np.ndarray,
    expert_sizes: np.ndarray,
    start_offset: int,
    extent_bytes: int,
    adj_weight: float = 0.5,
) -> float:
    """Compute extent co-residency + adjacent-slot `preadv` burst score for a tier ordering."""
    n = len(order)
    if n <= 1:
        return 0.0
    cur = int(start_offset)
    ext_buckets: dict[int, list[int]] = {}
    for e in order:
        sz = int(expert_sizes[e])
        p0 = cur // extent_bytes
        p1 = (cur + sz - 1) // extent_bytes if sz > 0 else p0
        # Credit primary extent (and straddled extent lightly via start extent)
        ext_buckets.setdefault(p0, []).append(e)
        if p1 != p0:
            ext_buckets.setdefault(p1, []).append(e)
        cur += sz

    score = 0.0
    for members in ext_buckets.values():
        m = len(members)
        for a_i in range(m):
            ea = members[a_i]
            for b_i in range(a_i + 1, m):
                score += float(affinity[ea, members[b_i]])
    if adj_weight > 0.0:
        for idx in range(n - 1):
            score += adj_weight * float(affinity[order[idx], order[idx + 1]])
    return score


def _refine_2opt_extent_cliques(
    order: list[int],
    affinity: np.ndarray,
    expert_sizes: np.ndarray,
    *,
    start_offset: int,
    extent_bytes: int,
    max_passes: int = 2,
    adj_weight: float = 0.5,
) -> list[int]:
    """Bounded deterministic 2-opt swap refinement maximizing UFS extent co-residency + adjacency."""
    n = len(order)
    if n <= 3 or max_passes <= 0:
        return list(order)

    cur_ord = list(order)
    uniform_sz = (len({int(expert_sizes[e]) for e in cur_ord}) == 1)
    if uniform_sz:
        # Fast O(n^2 * k_bucket) exact delta evaluation for equal-size tiers
        sz0 = int(expert_sizes[cur_ord[0]])
        ext_of = [(int(start_offset) + i * sz0) // extent_bytes for i in range(n)]
        ext_members: dict[int, list[int]] = {}
        for pos_i, p_id in enumerate(ext_of):
            ext_members.setdefault(p_id, []).append(pos_i)

        def _slot_contrib(pos_i: int, e_val: int, skip_pos: int = -1) -> float:
            s = 0.0
            for q in ext_members[ext_of[pos_i]]:
                if q != pos_i and q != skip_pos:
                    s += float(affinity[e_val, cur_ord[q]])
            if pos_i > 0 and (pos_i - 1) != skip_pos:
                s += adj_weight * float(affinity[e_val, cur_ord[pos_i - 1]])
            if pos_i + 1 < n and (pos_i + 1) != skip_pos:
                s += adj_weight * float(affinity[e_val, cur_ord[pos_i + 1]])
            return s

        for _ in range(max_passes):
            improved = False
            for i in range(n - 1):
                for j in range(i + 1, n):
                    if ext_of[i] == ext_of[j] and abs(i - j) > 1:
                        continue
                    ei, ej = cur_ord[i], cur_ord[j]
                    before = _slot_contrib(i, ei, skip_pos=j) + _slot_contrib(j, ej, skip_pos=i)
                    after = _slot_contrib(i, ej, skip_pos=j) + _slot_contrib(j, ei, skip_pos=i)
                    if after > before + 1e-12:
                        cur_ord[i], cur_ord[j] = ej, ei
                        improved = True
            if not improved:
                break
        return cur_ord

    # Mixed-code variable-size tier: exact windowed 2-opt recomputing extent boundaries cleanly
    best_score = _tier_extent_objective(cur_ord, affinity, expert_sizes, start_offset, extent_bytes, adj_weight)
    win_radius = min(n, 24)
    for _ in range(max_passes):
        improved = False
        for i in range(n - 1):
            j_lim = min(n, i + 1 + win_radius)
            for j in range(i + 1, j_lim):
                cur_ord[i], cur_ord[j] = cur_ord[j], cur_ord[i]
                cand_score = _tier_extent_objective(
                    cur_ord, affinity, expert_sizes, start_offset, extent_bytes, adj_weight
                )
                if cand_score > best_score + 1e-12:
                    best_score = cand_score
                    improved = True
                else:
                    cur_ord[i], cur_ord[j] = cur_ord[j], cur_ord[i]
        if not improved:
            break
    return cur_ord


def _greedy_clique_extent_pack_tier(
    tier_ids: Sequence[int],
    affinity: np.ndarray,
    freqs: np.ndarray,
    expert_sizes: np.ndarray,
    *,
    start_offset: int = 0,
    extent_bytes: int = PAGE_2M,
    refine_2opt_passes: int = 2,
) -> list[int]:
    """V2 Spectral + Greedy-Clique `2 MiB / 4 MiB` UFS Super-Extent Packer with 2-Opt Refinement.

    Packs co-activating experts (including mixed-code `fq1p5` 592 KiB / `fq3` 1,168 KiB / `fq4`
    1,552 KiB sizes) into contiguous `extent_bytes` sequential UFS spans with 0 B gap padding.
    """
    n = len(tier_ids)
    if n <= 2:
        return list(tier_ids)

    ids = list(tier_ids)
    sub_a = affinity[np.ix_(ids, ids)]
    f_loc = fiedler_spectral_order(sub_a, freqs[ids])
    ordered = [ids[k] for k in f_loc]

    # Precompute intra-tier clique strength & normalized sizes
    tier_deg = sub_a.sum(axis=1)
    deg_by_e = {ids[k]: float(tier_deg[k]) for k in range(n)}
    max_freq = max(float(np.max(freqs[ids])), 1e-12)
    max_deg = max(float(np.max(tier_deg)), 1e-12)
    mean_sz = max(float(np.mean([int(expert_sizes[e]) for e in ids])), 1.0)

    used = [False] * n
    out: list[int] = []
    cur_off = int(start_offset)
    prev_tail: int | None = None

    while len(out) < n:
        # Choose next extent seed: maximize cross-boundary continuity with prev_tail + freq/degree
        best_seed = -1
        best_seed_sc = -1.0
        for idx in range(n):
            if used[idx]:
                continue
            e = ordered[idx]
            f_n = float(freqs[e]) / max_freq
            d_n = deg_by_e[e] / max_deg
            if prev_tail is None:
                sc = 0.65 * f_n + 0.35 * d_n - 1e-9 * idx
            else:
                cont = float(affinity[prev_tail, e]) / max(max_deg / max(1.0, float(n)), 1e-12)
                sc = 0.55 * cont + 0.30 * f_n + 0.15 * d_n - 1e-9 * idx
            if sc > best_seed_sc:
                best_seed_sc = sc
                best_seed = idx

        used[best_seed] = True
        seed_e = ordered[best_seed]
        bucket = [seed_e]
        out.append(seed_e)
        cur_off += int(expert_sizes[seed_e])
        prev_tail = seed_e

        # Greedily grow the clique inside the remaining capacity of this 2 MiB / 4 MiB UFS extent
        while len(out) < n:
            rem_in_ext = extent_bytes - (cur_off % extent_bytes)
            if rem_in_ext == extent_bytes:
                break
            best_j = -1
            best_sc = -1.0
            for j in range(n):
                if used[j]:
                    continue
                ej = ordered[j]
                sz_j = int(expert_sizes[ej])
                if sz_j <= rem_in_ext:
                    # Size-normalized clique cohesion: favors dense co-active cliques that pack tightly!
                    aff_sum = sum(float(affinity[b_e, ej]) for b_e in bucket)
                    sz_norm = max(sz_j / mean_sz, 0.5)
                    sc = (aff_sum / sz_norm) + 1e-6 * float(freqs[ej])
                    if sc > best_sc:
                        best_sc = sc
                        best_j = j
            if best_j < 0:
                break
            used[best_j] = True
            ej = ordered[best_j]
            bucket.append(ej)
            out.append(ej)
            cur_off += int(expert_sizes[ej])
            prev_tail = ej

    if refine_2opt_passes > 0:
        out = _refine_2opt_extent_cliques(
            out,
            affinity,
            expert_sizes,
            start_offset=start_offset,
            extent_bytes=extent_bytes,
            max_passes=refine_2opt_passes,
        )
    return out


def cluster_layer_experts(
    affinity: np.ndarray,
    freqs: np.ndarray,
    expert_sizes: np.ndarray,
    *,
    tiers: Sequence[int] = DEFAULT_TIERS,
    page_bytes: int = PAGE_2M,
    extent_bytes: int | None = None,
    use_page_pack: bool = True,
    algorithm: str = "spectral_clique",
    refine_2opt_passes: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic bijective `(new_to_old[E], old_to_new[E])` for one MoE layer."""
    n_experts = int(len(freqs))
    if affinity.shape != (n_experts, n_experts) or len(expert_sizes) != n_experts:
        raise ValueError(f"Shape mismatch: aff={affinity.shape}, freqs={freqs.shape}, sizes={expert_sizes.shape}")
    eff_extent = int(extent_bytes if extent_bytes is not None else page_bytes)
    if eff_extent < Q4_ALIGN_PAGE:
        raise ValueError(f"extent_bytes must be >= {Q4_ALIGN_PAGE}, got {eff_extent}")

    freq_arr = np.asarray(freqs, dtype=np.float64)
    sz_arr = np.asarray(expert_sizes, dtype=np.int64)
    freq_ord = np.argsort(-freq_arr, kind="mergesort").tolist()

    # Partition `freq_ord` into contiguous tiers covering all `n_experts`
    tier_slices: list[list[int]] = []
    pos = 0
    for t_sz in tiers:
        if pos >= n_experts:
            break
        nxt = min(n_experts, pos + int(t_sz))
        tier_slices.append(freq_ord[pos:nxt])
        pos = nxt
    if pos < n_experts:
        tier_slices.append(freq_ord[pos:n_experts])

    new_to_old_list: list[int] = []
    cur_off = 0
    for t_ids in tier_slices:
        if (not use_page_pack) or algorithm == "fiedler_only":
            sub_a = affinity[np.ix_(t_ids, t_ids)]
            f_loc = fiedler_spectral_order(sub_a, freq_arr[t_ids])
            ordered_tier = [t_ids[k] for k in f_loc]
        elif algorithm == "fiedler_greedy":
            ordered_tier = _greedy_2m_page_pack_tier(
                t_ids,
                affinity,
                freq_arr,
                sz_arr,
                start_offset=cur_off,
                page_bytes=eff_extent,
            )
        elif algorithm == "spectral_clique":
            ordered_tier = _greedy_clique_extent_pack_tier(
                t_ids,
                affinity,
                freq_arr,
                sz_arr,
                start_offset=cur_off,
                extent_bytes=eff_extent,
                refine_2opt_passes=refine_2opt_passes,
            )
        else:
            raise ValueError(f"Unknown clustering algorithm {algorithm!r}")
        new_to_old_list.extend(ordered_tier)
        cur_off += int(sum(int(sz_arr[e]) for e in ordered_tier))

    new_to_old = np.asarray(new_to_old_list, dtype=np.uint32)
    old_to_new = np.empty(n_experts, dtype=np.uint32)
    old_to_new[new_to_old] = np.arange(n_experts, dtype=np.uint32)
    if not np.array_equal(old_to_new[new_to_old], np.arange(n_experts, dtype=np.uint32)):
        raise AssertionError("Layer expert permutation is not a valid bijection")
    return new_to_old, old_to_new


# =============================================================================
# 3. Exact 2 MiB / 4 MiB SMMU/TLB Page-Touch & Sequential `preadv` Evaluator
# =============================================================================

def evaluate_2m_page_touches(
    top_k_trace: np.ndarray,
    expert_sizes: np.ndarray,
    new_to_old: np.ndarray,
    *,
    batch_sizes: Sequence[int] = (1, 4, 8),
    page_bytes: int = PAGE_2M,
    base_offset: int = 0,
) -> dict[str, Any]:
    """Measure exact distinct `2 MiB` SMMU/TLB pages touched per `B`-token batch + straddle rate."""
    n_experts = int(len(expert_sizes))
    starts = np.zeros(n_experts, dtype=np.int64)
    ends = np.zeros(n_experts, dtype=np.int64)
    cur = int(base_offset)
    for old_e in np.asarray(new_to_old, dtype=np.int64).tolist():
        sz = int(expert_sizes[old_e])
        starts[old_e] = cur
        ends[old_e] = cur + sz
        cur += sz

    straddles = int(np.sum((ends - 1) // page_bytes > (starts // page_bytes)))
    out: dict[str, Any] = {
        "layer_bytes": cur - int(base_offset),
        "single_expert_straddle_pct": round(100.0 * straddles / max(1, n_experts), 2),
    }

    t_len = int(top_k_trace.shape[0])
    for b in batch_sizes:
        n_win = t_len // int(b)
        if n_win == 0:
            continue
        p_counts: list[int] = []
        u_counts: list[int] = []
        for w in range(n_win):
            exps = set(top_k_trace[w * b : (w + 1) * b].ravel().tolist())
            u_counts.append(len(exps))
            pages: set[int] = set()
            for e in exps:
                p0 = int(starts[e]) // page_bytes
                p1 = int(ends[e] - 1) // page_bytes
                for p in range(p0, p1 + 1):
                    pages.add(p)
            p_counts.append(len(pages))
        out[f"B{b}_mean_pages"] = round(float(np.mean(p_counts)), 3)
        out[f"B{b}_mean_uniq_experts"] = round(float(np.mean(u_counts)), 3)
    return out


def evaluate_ufs_extent_metrics(
    top_k_trace: np.ndarray,
    expert_sizes: np.ndarray,
    new_to_old: np.ndarray,
    *,
    batch_sizes: Sequence[int] = (1, 4, 8),
    extent_bytes: int = PAGE_2M,
    base_offset: int = 0,
) -> dict[str, Any]:
    """Measure contiguous `preadv` burst coalescing, 2 MiB/4 MiB extents & modeled UFS 3.1/4.1 I/O."""
    n_experts = int(len(expert_sizes))
    starts = np.zeros(n_experts, dtype=np.int64)
    ends = np.zeros(n_experts, dtype=np.int64)
    cur = int(base_offset)
    for old_e in np.asarray(new_to_old, dtype=np.int64).tolist():
        sz = int(expert_sizes[old_e])
        starts[old_e] = cur
        ends[old_e] = cur + sz
        cur += sz

    out: dict[str, Any] = {
        "layer_bytes": cur - int(base_offset),
        "extent_bytes": int(extent_bytes),
    }

    t_len = int(top_k_trace.shape[0])
    # Analytical UFS transfer model parameters (clearly marked modeled per Rule 0):
    # UFS 3.1: 1.80 GB/s seq + 0.14 ms/random-cmd overhead; UFS 4.1: 3.55 GB/s seq + 0.085 ms/cmd
    ufs31_bps, ufs31_cmd_s = 1.80e9, 0.14e-3
    ufs41_bps, ufs41_cmd_s = 3.55e9, 0.085e-3

    for b in batch_sizes:
        n_win = t_len // int(b)
        if n_win == 0:
            continue
        p2_list: list[int] = []
        p4_list: list[int] = []
        runs_list: list[int] = []
        uniq_list: list[int] = []
        burst_kib_list: list[float] = []
        t31_list: list[float] = []
        t41_list: list[float] = []

        for w in range(n_win):
            exps = sorted(set(top_k_trace[w * b : (w + 1) * b].ravel().tolist()), key=lambda e: int(starts[e]))
            if not exps:
                continue
            uniq_list.append(len(exps))
            p2: set[int] = set()
            p4: set[int] = set()
            runs = 0
            tot_bytes = 0
            prev_end = -1
            for e in exps:
                s_e, e_e = int(starts[e]), int(ends[e])
                tot_bytes += (e_e - s_e)
                if s_e != prev_end:
                    runs += 1
                prev_end = e_e
                for p in range(s_e // PAGE_2M, (e_e - 1) // PAGE_2M + 1):
                    p2.add(p)
                for p in range(s_e // PAGE_4M, (e_e - 1) // PAGE_4M + 1):
                    p4.add(p)
            p2_list.append(len(p2))
            p4_list.append(len(p4))
            runs_list.append(runs)
            burst_kib_list.append((tot_bytes / max(1, runs)) / 1024.0)
            t31_list.append(runs * ufs31_cmd_s + tot_bytes / ufs31_bps)
            t41_list.append(runs * ufs41_cmd_s + tot_bytes / ufs41_bps)

        mean_u = float(np.mean(uniq_list))
        mean_r = float(np.mean(runs_list))
        out[f"B{b}_mean_uniq_experts"] = round(mean_u, 3)
        out[f"B{b}_mean_2m_pages"] = round(float(np.mean(p2_list)), 3)
        out[f"B{b}_mean_4m_extents"] = round(float(np.mean(p4_list)), 3)
        out[f"B{b}_mean_preadv_runs"] = round(mean_r, 3)
        out[f"B{b}_preadv_merge_ratio"] = round(mean_u / max(mean_r, 1e-9), 3)
        out[f"B{b}_mean_burst_kib"] = round(float(np.mean(burst_kib_list)), 2)
        out[f"B{b}_modeled_ufs31_ms"] = round(1000.0 * float(np.mean(t31_list)), 4)
        out[f"B{b}_modeled_ufs41_ms"] = round(1000.0 * float(np.mean(t41_list)), 4)
    return out


# =============================================================================
# 4. Router Row Permutation (BF16/F16/F32 + P12B) & 0-ULP Mathematical Verifiers
# =============================================================================

def permute_router_blob_0ulp(
    blob: bytes,
    *,
    qtype: int,
    layout_mode: int,
    n_rows: int,
    k_cols: int,
    new_to_old: np.ndarray,
) -> tuple[bytes, dict[str, Any]]:
    """Permute `tid=70` (`mlp.gate.weight`) rows by `new_to_old` with exact `0-ULP` fidelity.

    Supports both uncompressed row-major (`BF16`/`F16`/`F32`) and lossless `Q4_QT_HVX_P12_BF16`
    (`"P12B"`) router tensors.
    """
    n2o = np.asarray(new_to_old, dtype=np.int64)
    if n2o.shape != (n_rows,):
        raise ValueError(f"Router perm shape {n2o.shape} != ({n_rows},)")

    if qtype in (Q4_QT_BF16, Q4_QT_F16, Q4_QT_F32) and layout_mode == Q4_LAYOUT_ROW_MAJOR:
        elem_b = 4 if qtype == Q4_QT_F32 else 2
        row_b = k_cols * elem_b
        raw_nbytes = n_rows * row_b
        if len(blob) < raw_nbytes:
            raise ValueError(f"Router raw blob too small: {len(blob)} < {raw_nbytes}")
        mat = np.frombuffer(blob[:raw_nbytes], dtype=np.uint8).reshape(n_rows, row_b)
        perm_mat = np.ascontiguousarray(mat[n2o, :])
        tail_pad = blob[raw_nbytes:]
        new_blob = perm_mat.tobytes() + tail_pad
        return new_blob, {
            "kind": "row_major",
            "plane_off": [0, 0, 0, 0, 0, 0],
            "plane_size": [len(new_blob), 0, 0, 0, 0, 0],
            "byte_size": len(new_blob),
        }

    if qtype == Q4_QT_HVX_P12_BF16 and layout_mode == Q4_LAYOUT_HVX_P12:
        import pack_p12_q4rm as p12

        orig_u16, dec_info = p12.decode_p12_bf16(blob, use_vlut32_sim=False)
        if orig_u16.shape != (n_rows, k_cols):
            raise ValueError(f"P12B router shape {orig_u16.shape} != ({n_rows}, {k_cols})")
        perm_u16 = np.ascontiguousarray(orig_u16[n2o, :])
        split256 = bool(int(dec_info["flags"]) & Q4_P12_FLAG_EX_SPLIT256)
        new_blob, enc_info = p12.encode_p12_bf16(perm_u16, split256=split256)
        # Mandatory 0-ULP bit-exact verification after re-encode!
        check_u16, _ = p12.decode_p12_bf16(new_blob, use_vlut32_sim=False)
        if not np.array_equal(check_u16, perm_u16):
            raise AssertionError("P12B router re-encode failed 0-ULP bit-exact check!")
        return new_blob, {
            "kind": "p12_bf16",
            "plane_off": enc_info["plane_off"],
            "plane_size": enc_info["plane_size"],
            "byte_size": len(new_blob),
        }

    raise ValueError(f"Unsupported router tensor format: qtype={qtype}, layout_mode={layout_mode}")


def verify_router_moe_0ulp_equivalence(
    w_gate_bf16_u16: np.ndarray,
    expert_w_gate: np.ndarray,
    expert_w_up: np.ndarray,
    expert_w_down: np.ndarray,
    new_to_old: np.ndarray,
    hidden_f32: np.ndarray,
    *,
    top_k: int = 8,
) -> dict[str, Any]:
    """Prove exact `0-ULP` mathematical equivalence of Router + Top-K SwiGLU MoE under permutation."""
    n2o = np.asarray(new_to_old, dtype=np.int64)
    w_orig_f32 = (w_gate_bf16_u16.astype(np.uint32) << 16).view(np.float32)
    w_perm_u16 = w_gate_bf16_u16[n2o]
    w_perm_f32 = (w_perm_u16.astype(np.uint32) << 16).view(np.float32)

    eg_perm = expert_w_gate[n2o]
    eu_perm = expert_w_up[n2o]
    ed_perm = expert_w_down[n2o]

    def _run_moe(
        wg: np.ndarray,
        eg: np.ndarray,
        eu: np.ndarray,
        ed: np.ndarray,
        x: np.ndarray,
    ) -> np.ndarray:
        logits = np.empty((x.shape[0], wg.shape[0]), dtype=np.float32)
        for t in range(x.shape[0]):
            for e in range(wg.shape[0]):
                logits[t, e] = np.float32(np.dot(wg[e], x[t]))
        out = np.zeros_like(x, dtype=np.float32)
        for t in range(x.shape[0]):
            row = logits[t]
            top_idx = np.argsort(-row, kind="mergesort")[:top_k]
            top_vals = row[top_idx]
            mx = np.max(top_vals)
            ex = np.exp(top_vals - mx)
            weights = (ex / np.sum(ex)).astype(np.float32)
            acc = np.zeros(x.shape[1], dtype=np.float32)
            for k_i in range(top_k):
                eid = int(top_idx[k_i])
                g = eg[eid] @ x[t]
                u = eu[eid] @ x[t]
                act = (g / (np.float32(1.0) + np.exp(-g))) * u
                y_e = ed[eid] @ act
                acc = acc + weights[k_i] * y_e
            out[t] = acc
        return out

    y_orig = _run_moe(w_orig_f32, expert_w_gate, expert_w_up, expert_w_down, hidden_f32)
    y_perm = _run_moe(w_perm_f32, eg_perm, eu_perm, ed_perm, hidden_f32)

    max_abs = float(np.max(np.abs(y_orig - y_perm)))
    bit_exact = bool(np.array_equal(y_orig.view(np.uint32), y_perm.view(np.uint32)))
    return {
        "bit_exact_0ulp": bit_exact,
        "max_abs_diff": max_abs,
    }


def parse_and_validate_ftq2_header(
    blob: bytes,
    *,
    expected_qtype: int | None = None,
    check_srow: bool = True,
    ban_codes: Sequence[str] = (),
) -> dict[str, Any]:
    """Parse and strictly validate a 128-byte self-contained FITQ 2.0 (`FTQ2`) matrix blob."""
    if len(blob) < 128:
        raise AssertionError(f"Truncated FTQ2 blob: {len(blob)} B < 128 B")
    (
        magic,
        ver,
        code_id,
        flags,
        a8_blk,
        rot_in,
        rot_out,
        n_rows,
        n_cols,
        unit_f32,
        centre_f32,
        tile_words,
        tiles_off,
        srow_off,
        insign_off,
        outsign_off,
        total_bytes,
        _res,
    ) = struct.unpack_from(_FTQ2_HDR_FMT, blob, 0)

    if magic != Q4_FITQ2_MAT_MAGIC:
        raise AssertionError(f"Invalid FTQ2 magic: 0x{magic:08x} != 0x{Q4_FITQ2_MAT_MAGIC:08x}")
    if ver != Q4_FITQ2_MAT_VERSION:
        raise AssertionError(f"Invalid FTQ2 version: {ver} != {Q4_FITQ2_MAT_VERSION}")
    if code_id not in FITQ2_CODE_ID_TO_NAME:
        raise AssertionError(f"Invalid FTQ2 code_id: {code_id}")
    code_name = FITQ2_CODE_ID_TO_NAME[code_id]
    if ban_codes and code_name in set(ban_codes):
        raise AssertionError(f"Banned FITQ 2.0 code {code_name!r} present in FTQ2 blob")
    if expected_qtype is not None and (Q4_QT_HVX_FITQ2_BASE + code_id) != int(expected_qtype):
        raise AssertionError(
            f"FTQ2 code_id={code_id} ({code_name}) disagrees with descriptor qtype={expected_qtype}"
        )
    if (flags & Q4_FITQ2_FLAG_SROW_FP32) == 0:
        raise AssertionError("FTQ2 header missing mandatory Q4_FITQ2_FLAG_SROW_FP32")
    if n_rows == 0 or (n_rows % 16) != 0 or n_cols == 0 or (n_cols % 16) != 0:
        raise AssertionError(f"Invalid FTQ2 dims: ({n_rows}, {n_cols})")
    if tiles_off < 128 or (tiles_off % Q4_ALIGN_HVX) != 0:
        raise AssertionError(f"Unaligned FTQ2 tiles_off={tiles_off}")
    if srow_off < tiles_off or (srow_off % Q4_ALIGN_HVX) != 0:
        raise AssertionError(f"Unaligned FTQ2 srow_off={srow_off}")
    if total_bytes != 0 and total_bytes > len(blob):
        raise AssertionError(f"FTQ2 total_bytes={total_bytes} > blob len={len(blob)}")
    if srow_off + n_rows * 4 > len(blob):
        raise AssertionError(f"FTQ2 s_row exceeds blob: {srow_off + n_rows * 4} > {len(blob)}")
    if (flags & Q4_FITQ2_FLAG_IN_SIGNS) != 0:
        in_b = 4 * ((n_cols + 31) // 32)
        if insign_off < 128 or (insign_off % Q4_ALIGN_HVX) != 0 or insign_off + in_b > len(blob):
            raise AssertionError(f"Invalid FTQ2 insign_off={insign_off}")
    if (flags & Q4_FITQ2_FLAG_OUT_SIGNS) != 0:
        out_b = 4 * ((n_rows + 31) // 32)
        if outsign_off < 128 or (outsign_off % Q4_ALIGN_HVX) != 0 or outsign_off + out_b > len(blob):
            raise AssertionError(f"Invalid FTQ2 outsign_off={outsign_off}")

    if check_srow:
        sr = np.frombuffer(blob, dtype="<f4", count=n_rows, offset=srow_off)
        abs_sr = np.abs(sr)
        if (
            np.any(np.isnan(sr))
            or np.any(np.isinf(sr))
            or np.any(sr == 0.0)
            or np.any((abs_sr > 0.0) & (abs_sr < FP32_MIN_NORMAL))
        ):
            raise AssertionError(f"FTQ2 FP32 s_row failed finite normal check ({code_name}, N={n_rows})")

    return {
        "code_id": code_id,
        "code_name": code_name,
        "flags": flags,
        "a8_block_size": a8_blk,
        "rot_in": rot_in,
        "rot_out": rot_out,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "unit_f32": float(unit_f32),
        "centre_f32": float(centre_f32),
        "tile_words": tile_words,
        "tiles_off": tiles_off,
        "srow_off": srow_off,
        "insign_off": insign_off,
        "outsign_off": outsign_off,
        "total_bytes": total_bytes,
    }


def dequant_ftq2_blob_f32(blob: bytes) -> np.ndarray:
    """Dequantize a self-contained FITQ 2.0 (`FTQ2`) matrix blob -> `[n_rows, n_cols]` FP32 (for 0-ULP verification)."""
    import fitq2_manifest_reader as f2r
    import pack_v7_fitq2_q4rm as p2q

    hdr = parse_and_validate_ftq2_header(blob, check_srow=True)
    n_rows, n_cols = hdr["n_rows"], hdr["n_cols"]
    sr = np.frombuffer(blob, dtype="<f4", count=n_rows, offset=hdr["srow_off"]).copy()
    if hdr["code_name"] == "plain8":
        u8 = np.frombuffer(blob, dtype=np.uint8, count=n_rows * n_cols, offset=hdr["tiles_off"]).reshape(n_rows, n_cols)
        return ((u8.astype(np.float32) - np.float32(128.0)) * sr[:, None]).astype(np.float32)

    r_bands = (n_rows + 511) // 512
    kt = n_cols // 16
    w_words = hdr["tile_words"]
    tile_inmajor = bool(hdr["flags"] & Q4_FITQ2_FLAG_TILE_INMAJOR)
    t32 = np.frombuffer(
        blob, dtype="<u4", count=r_bands * kt * w_words * 32, offset=hdr["tiles_off"]
    )
    st = p2q.untranspose_fitq2_tile32_to_input_major(t32, n_rows, n_cols, w_words, tile_inmajor=tile_inmajor)
    # st: [K/16, N/16, W] -> decode each 16x16 tile into [N, K]
    q_tiles = f2r.decode_ring_u8(hdr["code_name"], st, 256, check_pad=False).reshape(kt, n_rows // 16, 16, 16)
    q_mat = q_tiles.transpose(1, 2, 0, 3).reshape(n_rows, n_cols)
    return f2r.dequant_packed_f32(q_mat, hdr["code_name"], hdr["unit_f32"], sr).astype(np.float32)


def verify_q4rm_fitq2_layer_0ulp_equivalence(
    in_q4rm: Path,
    out_q4rm: Path,
    *,
    layer_id: int = 0,
    top_k: int = 2,
    n_tokens: int = 4,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Dequantize a FITQ 2.0 mixed-code MoE layer from input & clustered `.q4rm` and prove 0-ULP MoE output identity."""
    def _load_layer(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        with path.open("rb") as f:
            hdr = f.read(Q4_HEADER_BYTES)
            n_layers, _n_mtp, hidden, _voc, n_experts, _ = struct.unpack_from("<6I", hdr, 32)
            segs = struct.unpack_from("<16Q", hdr, 192)
            if layer_id >= n_layers:
                raise ValueError(f"layer_id={layer_id} >= n_layers={n_layers}")
            f.seek(segs[0])
            traw = f.read(segs[1] * 128)
            router_f32 = None
            for i in range(segs[1]):
                td = struct.unpack_from(_TDESC_FMT, traw, i * 128)
                if td[22] == Q4_TID_FFN_GATE_INP and td[23] == layer_id:
                    f.seek(td[0])
                    rb = f.read(td[1])
                    if td[24] == Q4_QT_F32:
                        router_f32 = np.frombuffer(rb[: td[3] * td[2] * 4], dtype="<f4").reshape(td[3], td[2]).copy()
                    elif td[24] == Q4_QT_BF16:
                        u16 = np.frombuffer(rb[: td[3] * td[2] * 2], dtype="<u2").reshape(td[3], td[2])
                        router_f32 = (u16.astype(np.uint32) << 16).view(np.float32).copy()
                    elif td[24] == Q4_QT_F16:
                        router_f32 = np.frombuffer(rb[: td[3] * td[2] * 2], dtype="<f2").reshape(td[3], td[2]).astype(np.float32)
                    elif td[24] == Q4_QT_HVX_P12_BF16:
                        import pack_p12_q4rm as p12

                        u16, _ = p12.decode_p12_bf16(rb, use_vlut32_sim=False)
                        router_f32 = (u16.astype(np.uint32) << 16).view(np.float32).copy()
                    break
            if router_f32 is None:
                raise AssertionError(f"Router tid=70 not found for layer {layer_id}")

            f.seek(segs[2])
            eraw = f.read(segs[3] * 128)
            eg_list, eu_list, ed_list, codes_seen = [], [], [], set()
            for e in range(n_experts):
                ed = struct.unpack_from(_EDESC_FMT, eraw, (layer_id * n_experts + e) * 128)
                if ed[28] != Q4_LAYOUT_HVX_FITQ2_32:
                    raise ValueError(f"Expert L{layer_id}.E{e} layout_mode={ed[28]} != FTQ2 ({Q4_LAYOUT_HVX_FITQ2_32})")
                fo, go, gb, uo, ub, do, db = ed[0], ed[3], ed[4], ed[5], ed[6], ed[7], ed[8]
                for qt_i in (ed[24], ed[25], ed[26]):
                    codes_seen.add(FITQ2_CODE_ID_TO_NAME.get(qt_i - Q4_QT_HVX_FITQ2_BASE, str(qt_i)))
                f.seek(fo + go)
                eg_list.append(dequant_ftq2_blob_f32(f.read(gb)))
                f.seek(fo + uo)
                eu_list.append(dequant_ftq2_blob_f32(f.read(ub)))
                f.seek(fo + do)
                ed_list.append(dequant_ftq2_blob_f32(f.read(db)))
            return (
                router_f32,
                np.stack(eg_list, axis=0),
                np.stack(eu_list, axis=0),
                np.stack(ed_list, axis=0),
                sorted(codes_seen),
            )

    w_in, eg_in, eu_in, ed_in, codes_in = _load_layer(in_q4rm)
    w_out, eg_out, eu_out, ed_out, codes_out = _load_layer(out_q4rm)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_tokens, w_in.shape[1])).astype(np.float32)
    k_eff = min(int(top_k), int(w_in.shape[0]))

    def _run(wg: np.ndarray, eg: np.ndarray, eu: np.ndarray, ed: np.ndarray) -> np.ndarray:
        logits = np.empty((x.shape[0], wg.shape[0]), dtype=np.float32)
        for t in range(x.shape[0]):
            for e in range(wg.shape[0]):
                logits[t, e] = np.float32(np.dot(wg[e], x[t]))
        out = np.zeros_like(x, dtype=np.float32)
        for t in range(x.shape[0]):
            row = logits[t]
            top_idx = np.argsort(-row, kind="mergesort")[:k_eff]
            top_vals = row[top_idx]
            mx = np.max(top_vals)
            ex = np.exp(top_vals - mx)
            ws = (ex / np.sum(ex)).astype(np.float32)
            acc = np.zeros(x.shape[1], dtype=np.float32)
            for ki in range(k_eff):
                eid = int(top_idx[ki])
                g = eg[eid] @ x[t]
                u = eu[eid] @ x[t]
                act = (g / (np.float32(1.0) + np.exp(np.clip(-g, np.float32(-80.0), np.float32(80.0))))) * u
                acc = acc + ws[ki] * (ed[eid] @ act)
            out[t] = acc
        return out

    y_in = _run(w_in, eg_in, eu_in, ed_in)
    y_out = _run(w_out, eg_out, eu_out, ed_out)
    return {
        "layer_id": layer_id,
        "codes_in": codes_in,
        "codes_out": codes_out,
        "bit_exact_0ulp": bool(np.array_equal(y_in.view(np.uint32), y_out.view(np.uint32))),
        "max_abs_diff": float(np.max(np.abs(y_in - y_out))),
    }


# =============================================================================
# 5. Binary Permutation Persistence ("Q4EP") & Streaming .q4rm Repacker
# =============================================================================

def save_q4ep_binary(path: Path, new_to_old_2d: np.ndarray) -> str:
    """Atomically write `[n_layers, n_experts]` uint32 permutation table (`Q4EP` 64B header)."""
    arr = np.ascontiguousarray(new_to_old_2d, dtype="<u4")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [L, E] permutation array, got {arr.shape}")
    n_layers, n_experts = int(arr.shape[0]), int(arr.shape[1])
    inv = np.empty_like(arr)
    arange_e = np.arange(n_experts, dtype=np.uint32)
    for l in range(n_layers):
        inv[l, arr[l]] = arange_e
        if not np.array_equal(inv[l, arr[l]], arange_e):
            raise ValueError(f"Layer {l} permutation is not bijective")

    payload = arr.tobytes() + inv.tobytes()
    crc = crc32_u32(payload)
    hdr = struct.pack(_Q4EP_HDR_FMT, Q4EP_MAGIC, Q4EP_VERSION, 64, n_layers, n_experts, crc, 0, 0, b"\x00" * 32)
    raw = hdr + payload
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


def load_q4ep_binary(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and verify a `Q4EP` binary expert permutation table -> `(new_to_old[L,E], old_to_new[L,E])`."""
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError(f"Truncated Q4EP file: {len(raw)} B")
    magic, ver, hdr_b, n_layers, n_experts, crc_exp, _r0, _r1, _pad = struct.unpack_from(_Q4EP_HDR_FMT, raw, 0)
    if magic != Q4EP_MAGIC or ver != Q4EP_VERSION or hdr_b != 64:
        raise ValueError(f"Invalid Q4EP header: magic={hex(magic)} ver={ver}")
    payload = raw[64:]
    if len(payload) != n_layers * n_experts * 4 * 2:
        raise ValueError("Invalid Q4EP payload size")
    if crc32_u32(payload) != crc_exp:
        raise ValueError("Q4EP CRC32 mismatch")
    half = n_layers * n_experts * 4
    n2o = np.frombuffer(payload[:half], dtype="<u4").reshape(n_layers, n_experts).copy()
    o2n = np.frombuffer(payload[half:], dtype="<u4").reshape(n_layers, n_experts).copy()
    return n2o, o2n


def _stream_copy(fi: Any, fo: Any, src_off: int, nbytes: int) -> None:
    fi.seek(src_off)
    rem = int(nbytes)
    while rem > 0:
        chunk = fi.read(min(_STREAM_CHUNK, rem))
        if not chunk:
            raise EOFError(f"Unexpected EOF at offset {src_off}, remaining {rem}")
        fo.write(chunk)
        rem -= len(chunk)


def _stream_sha256_and_crc(f: Any, off: int, nbytes: int) -> tuple[str, int]:
    f.seek(off)
    h = hashlib.sha256()
    crc = 0
    rem = int(nbytes)
    while rem > 0:
        chunk = f.read(min(_STREAM_CHUNK, rem))
        if not chunk:
            raise EOFError(f"Unexpected EOF hashing offset {off}, remaining {rem}")
        h.update(chunk)
        crc = zlib.crc32(chunk, crc)
        rem -= len(chunk)
    return h.hexdigest(), (crc & 0xFFFFFFFF)


def repack_q4rm_clustered_experts(
    in_q4rm: Path,
    out_q4rm: Path,
    new_to_old_2d: np.ndarray,
    *,
    layer_align_bytes: int = PAGE_2M,
    extent_bytes: int = PAGE_2M,
    max_q4rm_bytes: int = 0,
    auto_fit_layer_align: bool = True,
    ban_codes: Sequence[str] = (),
    verify: bool = True,
    verify_bitexact: bool = False,
) -> dict[str, Any]:
    """Stream-repack `.q4rm` with 2 MiB-aligned clustered experts AND 0-ULP permuted `tid=70` routers."""
    if in_q4rm.resolve() == out_q4rm.resolve():
        raise ValueError("out_q4rm must differ from in_q4rm")
    if layer_align_bytes < Q4_ALIGN_PAGE or (layer_align_bytes % Q4_ALIGN_PAGE) != 0:
        raise ValueError(f"layer_align_bytes must be a multiple of 4096, got {layer_align_bytes}")

    t0 = time.time()
    n2o_2d = np.asarray(new_to_old_2d, dtype=np.uint32)

    with in_q4rm.open("rb") as fi:
        in_hdr = bytearray(fi.read(Q4_HEADER_BYTES))
        magic, ver, hbytes, _, _old_tot, _, _ = struct.unpack_from("<4IQII", in_hdr, 0)
        if magic != Q4_MAGIC_RM or ver != Q4_FORMAT_VERSION or hbytes != Q4_HEADER_BYTES:
            raise ValueError(f"Invalid Q4RM header: magic={hex(magic)} ver={hex(ver)}")

        n_layers, n_mtp, _hid, _voc, n_experts, _n_used = struct.unpack_from("<6I", in_hdr, 32)
        if n2o_2d.shape != (n_layers, n_experts):
            raise ValueError(f"Permutation shape {n2o_2d.shape} != ({n_layers}, {n_experts})")
        arange_e = np.arange(n_experts, dtype=np.uint32)
        for l in range(n_layers):
            inv = np.empty(n_experts, dtype=np.uint32)
            inv[n2o_2d[l]] = arange_e
            if not np.array_equal(inv[n2o_2d[l]], arange_e):
                raise ValueError(f"Layer {l} permutation is not bijective")

        segs = list(struct.unpack_from("<16Q", in_hdr, 192))
        (
            it_off, it_cnt, ie_off, ie_cnt, imj_off, imj_b,
            id_off, id_b, ilm_off, ilm_b, iem_off, iem_b,
            iex_off, iex_b, imt_off, imt_b,
        ) = segs

        fi.seek(it_off)
        old_traw = fi.read(it_cnt * 128)
        fi.seek(ie_off)
        old_eraw = fi.read(ie_cnt * 128)
        fi.seek(imj_off)
        old_meta = json.loads(fi.read(imj_b).decode("utf-8")) if imj_b > 0 else {}

        all_tds: list[list[Any]] = [list(struct.unpack_from(_TDESC_FMT, old_traw, i * 128)) for i in range(it_cnt)]
        all_eds: list[list[Any]] = [list(struct.unpack_from(_EDESC_FMT, old_eraw, i * 128)) for i in range(ie_cnt)]

        # Inspect FITQ 2.0 code distribution across trunk experts
        fitq2_expert_count = 0
        fitq2_code_hist: dict[str, int] = {}
        banned_set = {c.strip() for c in ban_codes if c.strip()}
        for ei in range(n_layers * n_experts):
            ed = all_eds[ei]
            if ed[28] == Q4_LAYOUT_HVX_FITQ2_32:
                fitq2_expert_count += 1
                for qt_i in (ed[24], ed[25], ed[26]):
                    cname = FITQ2_CODE_ID_TO_NAME.get(qt_i - Q4_QT_HVX_FITQ2_BASE, f"qt_{qt_i}")
                    if cname in banned_set:
                        raise ValueError(f"Input expert {ei} contains banned FITQ 2.0 code {cname!r}")
                    fitq2_code_hist[cname] = fitq2_code_hist.get(cname, 0) + 1

        dense_idxs: list[int] = []
        lm_idxs: list[int] = []
        emb_idxs: list[int] = []
        mtp_idxs: list[int] = []
        for i, td in enumerate(all_tds):
            fo_i = td[0]
            if id_b > 0 and id_off <= fo_i < id_off + id_b:
                dense_idxs.append(i)
            elif ilm_b > 0 and ilm_off <= fo_i < ilm_off + ilm_b:
                lm_idxs.append(i)
            elif iem_b > 0 and iem_off <= fo_i < iem_off + iem_b:
                emb_idxs.append(i)
            elif imt_b > 0 and imt_off <= fo_i < imt_off + imt_b:
                mtp_idxs.append(i)
            else:
                raise ValueError(f"Tensor descriptor {i} at offset {fo_i} outside known segments")

        # Pre-permute all trunk `tid=70` (`mlp.gate.weight`) routers in memory
        permuted_routers: dict[int, tuple[bytes, dict[str, Any]]] = {}
        routers_permuted = 0
        for i in dense_idxs:
            td = all_tds[i]
            tid, lid, qt, lm = td[22], td[23], td[24], td[26]
            if tid == Q4_TID_FFN_GATE_INP and lid < n_layers:
                k_cols, n_rows = int(td[2]), int(td[3])
                fi.seek(td[0])
                raw_blob = fi.read(td[1])
                new_blob, rinfo = permute_router_blob_0ulp(
                    raw_blob,
                    qtype=qt,
                    layout_mode=lm,
                    n_rows=n_rows,
                    k_cols=k_cols,
                    new_to_old=n2o_2d[lid],
                )
                permuted_routers[i] = (new_blob, rinfo)
                routers_permuted += 1
        if routers_permuted != n_layers:
            raise ValueError(f"Expected {n_layers} trunk tid=70 router tensors, found {routers_permuted}")

        def _plan_layout(eff_layer_align: int) -> dict[str, Any]:
            new_meta = dict(old_meta)
            new_meta["v7_expert_clustering"] = {
                "schema": "harmony_v7_expert_clustering_v2",
                "n_layers": n_layers,
                "n_experts": n_experts,
                "extent_bytes": int(extent_bytes),
                "layer_align_bytes": int(eff_layer_align),
                "routers_permuted_0ulp": routers_permuted,
                "fitq2_expert_count": fitq2_expert_count,
                "fitq2_code_histogram": dict(sorted(fitq2_code_hist.items())),
                "perm_sha256": hashlib.sha256(n2o_2d.tobytes()).hexdigest(),
            }
            new_meta_bytes = (json.dumps(new_meta, indent=2, sort_keys=True) + "\n").encode("utf-8")

            ot_off = align_up(Q4_HEADER_BYTES, Q4_ALIGN_PAGE)
            oe_off = align_up(ot_off + it_cnt * 128, Q4_ALIGN_PAGE)
            omj_off = align_up(oe_off + ie_cnt * 128, Q4_ALIGN_PAGE)
            od_off = align_up(omj_off + len(new_meta_bytes), Q4_ALIGN_PAGE)

            cur = od_off
            new_tds = [list(td) for td in all_tds]
            for i in dense_idxs:
                td = new_tds[i]
                align_req = Q4_ALIGN_PAGE if (int(td[18]) & (1 << 4)) else Q4_ALIGN_HVX
                cur = align_up(cur, align_req)
                td[0] = cur
                if i in permuted_routers:
                    nb, rinfo = permuted_routers[i]
                    td[1] = len(nb)
                    for p_k in range(6):
                        td[6 + p_k] = int(rinfo["plane_off"][p_k])
                        td[12 + p_k] = int(rinfo["plane_size"][p_k])
                    td[20] = crc32_u32(nb)
                    cur += len(nb)
                else:
                    cur += int(td[1])
            od_b = align_up(cur + Q4_ALIGN_HVX, Q4_ALIGN_PAGE) - od_off

            olm_off = od_off + od_b
            olm_b = ilm_b
            delta_lm = olm_off - ilm_off
            for i in lm_idxs:
                new_tds[i][0] += delta_lm

            oem_off = align_up(olm_off + olm_b, Q4_ALIGN_PAGE) if iem_b > 0 else 0
            oem_b = iem_b
            if iem_b > 0:
                delta_em = oem_off - iem_off
                for i in emb_idxs:
                    new_tds[i][0] += delta_em

            # Always align `expert_data_off` to exact 2 MiB SMMU/TLB hugepage boundary!
            tail_before_exp = (oem_off + oem_b) if iem_b > 0 else (olm_off + olm_b)
            oex_off = align_up(tail_before_exp, PAGE_2M)

            new_eds: list[list[Any]] = [list(ed) for ed in all_eds]
            cur_e = oex_off
            l_pad = 0
            for lid in range(n_layers):
                aligned_l = align_up(cur_e, eff_layer_align)
                l_pad += aligned_l - cur_e
                cur_e = aligned_l
                for new_j in range(n_experts):
                    old_e = int(n2o_2d[lid, new_j])
                    old_slot = lid * n_experts + old_e
                    new_slot = lid * n_experts + new_j
                    ed_copy = list(all_eds[old_slot])
                    ed_copy[0] = cur_e
                    ed_copy[30] = new_j  # updated locality rank
                    new_eds[new_slot] = ed_copy
                    cur_e += int(ed_copy[1])
            oex_b = align_up(cur_e, Q4_ALIGN_PAGE) - oex_off

            if imt_b > 0:
                omt_off = oex_off + oex_b
                omt_b = imt_b
                delta_mtp = omt_off - imt_off
                for i in mtp_idxs:
                    new_tds[i][0] += delta_mtp
                for ei in range(n_layers * n_experts, ie_cnt):
                    new_eds[ei][0] += delta_mtp
                tot_bytes = align_up(omt_off + omt_b, Q4_ALIGN_PAGE)
            else:
                omt_off, omt_b = 0, 0
                tot_bytes = oex_off + oex_b

            return {
                "eff_layer_align": eff_layer_align,
                "new_meta_bytes": new_meta_bytes,
                "new_tds": new_tds,
                "new_eds": new_eds,
                "ot_off": ot_off,
                "oe_off": oe_off,
                "omj_off": omj_off,
                "od_off": od_off,
                "od_b": od_b,
                "olm_off": olm_off,
                "olm_b": olm_b,
                "oem_off": oem_off,
                "oem_b": oem_b,
                "oex_off": oex_off,
                "oex_b": oex_b,
                "omt_off": omt_off,
                "omt_b": omt_b,
                "layer_pad_bytes": l_pad,
                "tot_bytes": tot_bytes,
            }

        plan = _plan_layout(layer_align_bytes)
        auto_fitted = False
        if max_q4rm_bytes > 0 and plan["tot_bytes"] > max_q4rm_bytes:
            if auto_fit_layer_align and layer_align_bytes > Q4_ALIGN_PAGE:
                plan = _plan_layout(Q4_ALIGN_PAGE)
                auto_fitted = True
            if plan["tot_bytes"] > max_q4rm_bytes:
                raise ValueError(
                    f"Clustered .q4rm size {plan['tot_bytes']:,} B exceeds --max-q4rm-bytes {max_q4rm_bytes:,} B"
                )

        out_hdr = bytearray(in_hdr)
        struct.pack_into("<Q", out_hdr, 16, plan["tot_bytes"])
        struct.pack_into(
            "<16Q",
            out_hdr,
            192,
            plan["ot_off"], it_cnt, plan["oe_off"], ie_cnt, plan["omj_off"], len(plan["new_meta_bytes"]),
            plan["od_off"], plan["od_b"], plan["olm_off"], plan["olm_b"], plan["oem_off"], plan["oem_b"],
            plan["oex_off"], plan["oex_b"], plan["omt_off"], plan["omt_b"],
        )
        hdr_crc = recompute_rm_header_crc32(out_hdr)

        out_q4rm.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_q4rm.with_suffix(out_q4rm.suffix + ".tmp")
        with tmp_out.open("wb") as fo:
            fo.write(out_hdr)

            def _pad_to(target_off: int) -> None:
                here = fo.tell()
                if target_off < here:
                    raise AssertionError(f"Output cursor {here} passed target {target_off}")
                rem = target_off - here
                while rem > 0:
                    n_z = min(rem, _STREAM_CHUNK)
                    fo.write(b"\x00" * n_z)
                    rem -= n_z

            _pad_to(plan["ot_off"])
            for td in plan["new_tds"]:
                fo.write(struct.pack(_TDESC_FMT, *td))

            _pad_to(plan["oe_off"])
            for ed in plan["new_eds"]:
                fo.write(struct.pack(_EDESC_FMT, *ed))

            _pad_to(plan["omj_off"])
            fo.write(plan["new_meta_bytes"])

            _pad_to(plan["od_off"])
            for i in dense_idxs:
                _pad_to(int(plan["new_tds"][i][0]))
                if i in permuted_routers:
                    fo.write(permuted_routers[i][0])
                else:
                    _stream_copy(fi, fo, int(all_tds[i][0]), int(all_tds[i][1]))
            _pad_to(plan["olm_off"])

            if plan["olm_b"] > 0:
                _stream_copy(fi, fo, ilm_off, plan["olm_b"])
            if plan["oem_b"] > 0:
                _pad_to(plan["oem_off"])
                _stream_copy(fi, fo, iem_off, plan["oem_b"])

            _pad_to(plan["oex_off"])
            for lid in range(n_layers):
                for new_j in range(n_experts):
                    old_e = int(n2o_2d[lid, new_j])
                    old_ed = all_eds[lid * n_experts + old_e]
                    new_ed = plan["new_eds"][lid * n_experts + new_j]
                    _pad_to(int(new_ed[0]))
                    _stream_copy(fi, fo, int(old_ed[0]), int(old_ed[1]))

            if plan["omt_b"] > 0:
                _pad_to(plan["omt_off"])
                _stream_copy(fi, fo, imt_off, plan["omt_b"])
            _pad_to(plan["tot_bytes"])

        os.replace(tmp_out, out_q4rm)

    result = {
        "in_q4rm": str(in_q4rm.name),
        "out_q4rm": str(out_q4rm.name),
        "n_layers": n_layers,
        "n_experts": n_experts,
        "routers_permuted_0ulp": routers_permuted,
        "expert_data_off": plan["oex_off"],
        "expert_data_2m_aligned": (plan["oex_off"] % PAGE_2M) == 0,
        "layer_align_bytes": plan["eff_layer_align"],
        "layer_align_auto_fitted": auto_fitted,
        "extent_bytes": int(extent_bytes),
        "layer_pad_bytes": plan["layer_pad_bytes"],
        "fitq2_expert_count": fitq2_expert_count,
        "fitq2_code_histogram": dict(sorted(fitq2_code_hist.items())),
        "total_file_bytes": plan["tot_bytes"],
        "header_crc32": f"0x{hdr_crc:08x}",
        "elapsed_s": round(time.time() - t0, 2),
    }

    if verify or verify_bitexact:
        result["verify"] = verify_clustered_q4rm(
            in_q4rm,
            out_q4rm,
            n2o_2d,
            verify_bitexact=verify_bitexact,
            ban_codes=ban_codes,
        )
    return result


def verify_clustered_q4rm(
    in_q4rm: Path,
    out_q4rm: Path,
    new_to_old_2d: np.ndarray,
    *,
    verify_bitexact: bool = False,
    ban_codes: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify header CRC32, 2 MiB alignment, router 0-ULP permutation, and expert/FTQ2 bit-identity."""
    n2o_2d = np.asarray(new_to_old_2d, dtype=np.uint32)
    out_disk_size = out_q4rm.stat().st_size
    with in_q4rm.open("rb") as fi, out_q4rm.open("rb") as fo:
        ihdr = bytearray(fi.read(Q4_HEADER_BYTES))
        ohdr = bytearray(fo.read(Q4_HEADER_BYTES))
        o_magic, o_ver, o_hbytes, o_flags, o_tot_b, stored_crc, _ = struct.unpack_from("<4IQII", ohdr, 0)
        if o_magic != Q4_MAGIC_RM or o_ver != Q4_FORMAT_VERSION or o_hbytes != Q4_HEADER_BYTES:
            raise AssertionError("Output header magic/version invalid")
        if o_tot_b != out_disk_size:
            raise AssertionError(f"Output header total_file_bytes={o_tot_b} != disk size={out_disk_size}")
        chk_hdr = bytearray(ohdr)
        struct.pack_into("<I", chk_hdr, 24, 0)
        if crc32_u32(chk_hdr) != stored_crc:
            raise AssertionError("Output header CRC32 mismatch")

        n_layers, _n_mtp, _hid, _voc, n_experts, _ = struct.unpack_from("<6I", ohdr, 32)
        isegs = struct.unpack_from("<16Q", ihdr, 192)
        osegs = struct.unpack_from("<16Q", ohdr, 192)
        if (osegs[12] % PAGE_2M) != 0:
            raise AssertionError(f"expert_data_off {osegs[12]} is not 2 MiB aligned")

        fi.seek(isegs[0])
        it_raw = fi.read(isegs[1] * 128)
        fo.seek(osegs[0])
        ot_raw = fo.read(osegs[1] * 128)
        fi.seek(isegs[2])
        ie_raw = fi.read(isegs[3] * 128)
        fo.seek(osegs[2])
        oe_raw = fo.read(osegs[3] * 128)

        in_routers: dict[int, tuple[Any, ...]] = {}
        for i in range(isegs[1]):
            u = struct.unpack_from(_TDESC_FMT, it_raw, i * 128)
            if u[22] == Q4_TID_FFN_GATE_INP and u[23] < n_layers:
                in_routers[u[23]] = u

        routers_ok = 0
        dense_other_verified = 0
        for i in range(osegs[1]):
            u = struct.unpack_from(_TDESC_FMT, ot_raw, i * 128)
            u_in_same = struct.unpack_from(_TDESC_FMT, it_raw, i * 128)
            if u[22] == Q4_TID_FFN_GATE_INP and u[23] < n_layers:
                lid = u[23]
                u_in = in_routers[lid]
                fi.seek(u_in[0])
                b_in = fi.read(u_in[1])
                fo.seek(u[0])
                b_out = fo.read(u[1])
                if crc32_u32(b_out) != u[20]:
                    raise AssertionError(f"Router L{lid} CRC32 mismatch")
                exp_b, _ = permute_router_blob_0ulp(
                    b_in,
                    qtype=u_in[24],
                    layout_mode=u_in[26],
                    n_rows=u_in[3],
                    k_cols=u_in[2],
                    new_to_old=n2o_2d[lid],
                )
                if b_out != exp_b:
                    raise AssertionError(f"Router L{lid} bytes mismatch expected 0-ULP permutation")
                routers_ok += 1
            elif verify_bitexact:
                if u[1] != u_in_same[1]:
                    raise AssertionError(f"Non-router tensor {i} byte_size changed: {u[1]} != {u_in_same[1]}")
                sha_in, _ = _stream_sha256_and_crc(fi, int(u_in_same[0]), int(u_in_same[1]))
                sha_out, _ = _stream_sha256_and_crc(fo, int(u[0]), int(u[1]))
                if sha_in != sha_out:
                    raise AssertionError(f"Non-router tensor {i} (tid={u[22]}, lid={u[23]}) SHA-256 mismatch")
                dense_other_verified += 1

        if routers_ok != n_layers:
            raise AssertionError(f"Expected {n_layers} routers verified, got {routers_ok}")

        experts_spot_ok = 0
        experts_full_bitexact = 0
        ftq2_matrices_verified = 0
        per_layer_fitq2_codes: dict[str, list[str]] = {}
        has_crc = bool(o_flags & Q4_MODEL_FLAG_HAS_CRC32)

        for lid in range(n_layers):
            codes_l: set[str] = set()
            check_indices = range(n_experts) if verify_bitexact else (0, n_experts // 2, n_experts - 1)
            prev_end = -1
            for new_j in check_indices:
                old_e = int(n2o_2d[lid, new_j])
                u_in = struct.unpack_from(_EDESC_FMT, ie_raw, (lid * n_experts + old_e) * 128)
                u_out = struct.unpack_from(_EDESC_FMT, oe_raw, (lid * n_experts + new_j) * 128)
                if u_out[1] != u_in[1] or u_out[2] != u_in[2]:
                    raise AssertionError(f"Expert L{lid}.{new_j} size mismatch")
                if (u_out[0] % Q4_ALIGN_PAGE) != 0 or (u_out[1] % Q4_ALIGN_PAGE) != 0:
                    raise AssertionError(f"Expert L{lid}.{new_j} not 4 KiB O_DIRECT aligned")
                if verify_bitexact:
                    if prev_end >= 0 and u_out[0] < prev_end:
                        raise AssertionError(f"Expert L{lid}.{new_j} overlaps previous expert")
                    prev_end = u_out[0] + u_out[1]
                    sha_in, _ = _stream_sha256_and_crc(fi, int(u_in[0]), int(u_in[1]))
                    sha_out, crc_out = _stream_sha256_and_crc(fo, int(u_out[0]), int(u_out[1]))
                    if sha_in != sha_out:
                        raise AssertionError(f"Expert L{lid}.{new_j} full payload SHA-256 mismatch")
                    if has_crc and u_out[34] != 0 and crc_out != u_out[34]:
                        raise AssertionError(f"Expert L{lid}.{new_j} CRC32 mismatch")
                    experts_full_bitexact += 1

                    # Strict FITQ 2.0 mixed-code ("FTQ2") sub-matrix offset, header & s_row validation
                    if u_out[28] == Q4_LAYOUT_HVX_FITQ2_32:
                        fo_e, tot_e, pay_e = int(u_out[0]), int(u_out[1]), int(u_out[2])
                        sub_specs = (
                            ("gate", int(u_out[3]), int(u_out[4]), int(u_out[24])),
                            ("up", int(u_out[5]), int(u_out[6]), int(u_out[25])),
                            ("down", int(u_out[7]), int(u_out[8]), int(u_out[26])),
                        )
                        spans: list[tuple[int, int]] = []
                        for pname, soff, sbytes, sqt in sub_specs:
                            if (soff % Q4_ALIGN_HVX) != 0 or soff + sbytes > pay_e or pay_e > tot_e:
                                raise AssertionError(
                                    f"FTQ2 L{lid}.{new_j}.{pname} out-of-bounds/unaligned: off={soff}, len={sbytes}"
                                )
                            spans.append((soff, soff + sbytes))
                            fo.seek(fo_e + soff)
                            sub_blob = fo.read(sbytes)
                            hdr_info = parse_and_validate_ftq2_header(
                                sub_blob,
                                expected_qtype=sqt,
                                check_srow=True,
                                ban_codes=ban_codes,
                            )
                            codes_l.add(hdr_info["code_name"])
                            ftq2_matrices_verified += 1
                        spans.sort()
                        for si in range(len(spans) - 1):
                            if spans[si][1] > spans[si + 1][0]:
                                raise AssertionError(f"FTQ2 L{lid}.{new_j} overlapping gate/up/down spans")
                else:
                    check_len = min(int(u_in[1]), 4096)
                    fi.seek(u_in[0])
                    fo.seek(u_out[0])
                    if fi.read(check_len) != fo.read(check_len):
                        raise AssertionError(f"Expert L{lid}.{new_j} payload head mismatch")
                    experts_spot_ok += 1
            if codes_l:
                per_layer_fitq2_codes[str(lid)] = sorted(codes_l)

        # Verify MTP segment verbatim when verify_bitexact=True
        mtp_verified = False
        if verify_bitexact and osegs[15] > 0:
            if osegs[15] != isegs[15]:
                raise AssertionError("MTP segment byte size changed")
            sha_m_in, _ = _stream_sha256_and_crc(fi, int(isegs[14]), int(isegs[15]))
            sha_m_out, _ = _stream_sha256_and_crc(fo, int(osegs[14]), int(osegs[15]))
            if sha_m_in != sha_m_out:
                raise AssertionError("MTP segment SHA-256 mismatch")
            mtp_verified = True

    return {
        "verified": True,
        "verify_bitexact": bool(verify_bitexact),
        "routers_verified_0ulp": routers_ok,
        "dense_other_verified": dense_other_verified,
        "experts_spot_verified": experts_spot_ok,
        "experts_full_bitexact_verified": experts_full_bitexact,
        "ftq2_matrices_verified": ftq2_matrices_verified,
        "per_layer_fitq2_codes": per_layer_fitq2_codes,
        "mtp_verified": mtp_verified,
    }


# =============================================================================
# 6. Deterministic Bilingual & FITQ 2.0 Mixed-Code Self-Test (--self-test)
# =============================================================================

def run_self_test() -> dict[str, Any]:
    """Run deterministic offline self-test: bilingual AR+EN+Code super-clustering + mixed-code FTQ2 bit-exact repack."""
    import fitq2_manifest_reader as f2r
    import pack_v7_fitq2_q4rm as p2q

    rng = np.random.default_rng(20261225)
    n_experts = 64
    # Realistic FITQ 2.0 mixed-code sizes: fq1p5 (592 KiB), fq3 (1,168 KiB), fq4 (1,552 KiB)
    sizes = np.array(
        [592 * 1024 if (i % 4 != 0) else (1168 * 1024 if (i % 8 == 0) else 1552 * 1024) for i in range(n_experts)],
        dtype=np.int64,
    )

    def _gen_domain_trace(cluster_ids: Sequence[int], n_tok: int, seed: int) -> np.ndarray:
        r = np.random.default_rng(seed)
        out = np.zeros((n_tok, 4), dtype=np.int32)
        t = 0
        while t < n_tok:
            c = int(cluster_ids[int(r.integers(0, len(cluster_ids)))])
            # Scatter 4 co-active experts across distant modulo-16 slots so identity order thrashes 2 MiB extents!
            members = [(c + 16 * k) % n_experts for k in range(4)]
            run = min(n_tok - t, int(r.integers(4, 10)))
            for _ in range(run):
                out[t] = members
                t += 1
        return out

    # Disjoint bilingual cliques: Arabic {0..4}, English {5..9}, Code {10..15}
    tr_doms = {
        "arabic": _gen_domain_trace([0, 1, 2, 3, 4], 256, seed=11),
        "english": _gen_domain_trace([5, 6, 7, 8, 9], 256, seed=22),
        "code": _gen_domain_trace([10, 11, 12, 13, 14, 15], 256, seed=33),
    }
    ev_doms = {
        "arabic": _gen_domain_trace([0, 1, 2, 3, 4], 256, seed=111),
        "english": _gen_domain_trace([5, 6, 7, 8, 9], 256, seed=222),
        "code": _gen_domain_trace([10, 11, 12, 13, 14, 15], 256, seed=333),
    }

    aff_bi, freq_bi, bi_info = compute_bilingual_coactivation_affinity(
        tr_doms, domain_weights=DEFAULT_BILINGUAL_WEIGHTS, win_size=8, n_experts=n_experts
    )
    n2o_2m, o2n_2m = cluster_layer_experts(
        aff_bi, freq_bi, sizes, tiers=(16, 16, 32), extent_bytes=PAGE_2M, algorithm="spectral_clique"
    )
    id_perm = np.arange(n_experts, dtype=np.uint32)
    dom_results: dict[str, Any] = {}
    for dom, ev_seq in ev_doms.items():
        b_m = evaluate_ufs_extent_metrics(ev_seq, sizes, id_perm, extent_bytes=PAGE_2M)
        c_m = evaluate_ufs_extent_metrics(ev_seq, sizes, n2o_2m, extent_bytes=PAGE_2M)
        dom_results[dom] = {
            "baseline_B8_2m_pages": b_m["B8_mean_2m_pages"],
            "clustered_B8_2m_pages": c_m["B8_mean_2m_pages"],
            "baseline_B8_preadv_runs": b_m["B8_mean_preadv_runs"],
            "clustered_B8_preadv_runs": c_m["B8_mean_preadv_runs"],
            "clustered_B8_merge_ratio": c_m["B8_preadv_merge_ratio"],
        }

    # Build a synthetic mixed-code (fq1p5/fq3/fq4) FITQ 2.0 `.q4rm` and prove 0-ULP bit-exact repack!
    with tempfile.TemporaryDirectory(prefix="v7_cluster_v2_") as td:
        tdp = Path(td)
        ckpt_dir = tdp / "fitq2_ckpt"
        in_q4 = tdp / "in_mixed.q4rm"
        out_q4 = tdp / "out_clustered.q4rm"

        hidden, inter, n_e_mini = 64, 32, 6
        codes_mini = ["fq1p5", "fq3", "fq4", "fq1p5", "fq3", "fq4"]
        recs: list[dict[str, Any]] = []
        sig_in = rng.integers(0, 1 << 32, size=(hidden // 32,), dtype=np.uint64).astype("<u4")
        recs.append({
            "name": "L0.in.mlp",
            "record": {"kind": "signs", "layer": 0, "role": "signs", "shape": [hidden], "block": 32, "n": hidden},
            "part_blobs": {"bits": ("L0.in.mlp.signs", "U32", sig_in.shape, sig_in.tobytes())},
        })
        rw = rng.standard_normal((n_e_mini, hidden)).astype("<f4")
        recs.append({
            "name": "model.language_model.layers.0.mlp.gate.weight",
            "record": {"kind": "exact", "layer": 0, "role": "router", "shape": [n_e_mini, hidden], "dtype": "F32"},
            "part_blobs": {"data": ("model.language_model.layers.0.mlp.gate.weight", "F32", rw.shape, rw.tobytes())},
        })
        for e in range(n_e_mini):
            sp = f2r.FQ2_CODES[codes_mini[e]]
            for proj, nr, nc in (("gate_proj", inter, hidden), ("up_proj", inter, hidden), ("down_proj", hidden, inter)):
                tname = f"model.language_model.layers.0.mlp.experts.{e}.{proj}.weight"
                st = rng.integers(0, 1 << 32, size=(nc // 16, nr // 16, sp.W), dtype=np.uint64).astype("<u4")
                sr = np.linspace(0.02, 0.12, nr, dtype="<f4")
                recs.append({
                    "name": tname,
                    "record": {
                        "kind": "packed",
                        "layer": 0,
                        "role": "experts",
                        "shape": [nr, nc],
                        "code": codes_mini[e],
                        "effort": "1x",
                        "rot_in": 32 if proj != "down_proj" else 1,
                        "rot_out": 1,
                        "sign_in": "L0.in.mlp" if proj != "down_proj" else None,
                        "tile_order": "input_major",
                        "unit": sp.default_unit_f32,
                    },
                    "part_blobs": {
                        "streams": (f"{tname}.streams", "U32", st.shape, st.tobytes()),
                        "s_row": (f"{tname}.s_row", "F32", sr.shape, sr.tobytes()),
                    },
                })
        f2r.write_fitq2_checkpoint(ckpt_dir, recs, max_shard_bytes=0)
        p2q.pack_fitq2_to_q4rm(ckpt_dir, in_q4, max_expert_codes=3, allow_experts_only=True, verify_bitexact=True)

        perm_mini = np.array([[5, 2, 0, 4, 1, 3]], dtype=np.uint32)
        rep = repack_q4rm_clustered_experts(
            in_q4,
            out_q4,
            perm_mini,
            layer_align_bytes=PAGE_2M,
            extent_bytes=PAGE_2M,
            ban_codes=("fq2p5",),
            verify_bitexact=True,
        )
        moe_eq = verify_q4rm_fitq2_layer_0ulp_equivalence(in_q4, out_q4, layer_id=0, top_k=2)

    passed = (
        rep["verify"]["verified"]
        and rep["verify"]["ftq2_matrices_verified"] == 18
        and moe_eq["bit_exact_0ulp"]
        and all(v["clustered_B8_2m_pages"] < v["baseline_B8_2m_pages"] for v in dom_results.values())
    )
    return {
        "schema": "harmony_v7_expert_clustering_v2_selftest",
        "passed": bool(passed),
        "bilingual_info": bi_info,
        "domain_eval": dom_results,
        "fitq2_repack_verify": rep["verify"],
        "fitq2_moe_0ulp": moe_eq,
    }


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Harmony V7 Bilingual 2 MiB / 4 MiB Co-Activation UFS Expert Super-Clustering & 0-ULP .q4rm Repacker (V2)."
    )
    ap.add_argument(
        "--traces-npz",
        type=Path,
        default=None,
        help="Per-token routing traces .npz (keys 'top8' [L,T,K], 'layer_<i>', or bilingual '<domain>_top8'/'<domain>_layer_<i>')",
    )
    ap.add_argument(
        "--sensitivity-json",
        "--sensitivity",
        dest="sensitivity_json",
        type=Path,
        default=None,
        help="Fallback sensitivity.json with route_counts across domains",
    )
    ap.add_argument("--in-q4rm", type=Path, default=None, help="Optional input .q4rm to read expert sizes and/or repack")
    ap.add_argument("--out-q4rm", type=Path, default=None, help="Optional output clustered .q4rm path")
    ap.add_argument("--out-perm", type=Path, default=None, help="Optional output Q4EP binary permutation table")
    ap.add_argument("--out-report", type=Path, default=None, help="Optional JSON evaluation report")
    ap.add_argument("--win-size", type=int, default=8, help="PMI sliding window size (default 8)")
    ap.add_argument("--tiers", type=str, default="16,32,64,144", help="Comma-separated frequency tiers summing to 256")
    ap.add_argument(
        "--extent-bytes",
        type=int,
        default=PAGE_2M,
        help="Target sequential UFS super-extent size in bytes (default 2097152 = 2 MiB; e.g. 4194304 = 4 MiB)",
    )
    ap.add_argument(
        "--domain-weights",
        type=str,
        default=None,
        help="Bilingual domain weights CSV (e.g. 'arabic=0.45,english=0.30,code=0.25')",
    )
    ap.add_argument(
        "--algorithm",
        type=str,
        default="spectral_clique",
        choices=("spectral_clique", "fiedler_greedy", "fiedler_only"),
        help="Intra-tier clustering algorithm (default: spectral_clique)",
    )
    ap.add_argument("--refine-2opt-passes", type=int, default=2, help="Bounded 2-opt refinement passes per tier (default 2)")
    ap.add_argument("--layer-align-bytes", type=int, default=PAGE_2M, help="Per-layer expert slab alignment (default 2097152)")
    ap.add_argument(
        "--max-q4rm-bytes",
        type=int,
        default=V7_MAX_Q4RM_BYTES,
        help=f"Hard .q4rm byte ceiling (default {V7_MAX_Q4RM_BYTES}; 0=unlimited); auto-fits inter-layer pad if exceeded",
    )
    ap.add_argument("--ban-codes", type=str, default="", help="Comma-separated banned FITQ 2.0 codes (e.g. 'fq2p5')")
    ap.add_argument("--verify-bitexact", action="store_true", help="Full 100%% expert SHA-256 + FTQ2 sub-header/s_row verification")
    ap.add_argument("--no-verify", action="store_true", help="Skip post-repack verification")
    ap.add_argument("--self-test", action="store_true", help="Run deterministic offline bilingual + FTQ2 mixed-code self-test")
    return ap


def _load_traces_npz(path: Path, n_layers: int) -> tuple[dict[int, np.ndarray], dict[int, dict[str, np.ndarray]]]:
    """Load single-stream OR bilingual multi-domain routing traces from `.npz`."""
    z = np.load(path)
    single_layers: dict[int, np.ndarray] = {}
    bilingual_layers: dict[int, dict[str, np.ndarray]] = {}
    if "top8" in z:
        arr = z["top8"]
        for l in range(min(n_layers, int(arr.shape[0]))):
            single_layers[l] = arr[l]
    for k in z.files:
        if k == "top8":
            continue
        if k.startswith("layer_"):
            lid = int(k.split("_", 1)[1])
            single_layers[lid] = z[k]
        elif k.endswith("_top8"):
            dom = k[: -len("_top8")]
            arr = z[k]
            for l in range(min(n_layers, int(arr.shape[0]))):
                bilingual_layers.setdefault(l, {})[dom] = arr[l]
        elif "_layer_" in k:
            dom, lid_s = k.rsplit("_layer_", 1)
            if lid_s.isdigit():
                bilingual_layers.setdefault(int(lid_s), {})[dom] = z[k]
    return single_layers, bilingual_layers


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        st = run_self_test()
        print(json.dumps(st, indent=2, sort_keys=True))
        return 0 if st["passed"] else 1

    tiers = tuple(int(x.strip()) for x in args.tiers.split(",") if x.strip())
    dom_weights = parse_domain_weights(args.domain_weights) if args.domain_weights else None
    ban_codes = tuple(c.strip() for c in str(args.ban_codes).split(",") if c.strip())

    n_layers, n_experts = 40, 256
    expert_sizes = np.full((n_layers, n_experts), 860_160, dtype=np.int64)
    if args.in_q4rm is not None and args.in_q4rm.is_file():
        with args.in_q4rm.open("rb") as fi:
            hdr = fi.read(Q4_HEADER_BYTES)
            n_layers, _, _, _, n_experts, _ = struct.unpack_from("<6I", hdr, 32)
            segs = struct.unpack_from("<16Q", hdr, 192)
            fi.seek(segs[2])
            eraw = fi.read(n_layers * n_experts * 128)
            expert_sizes = np.zeros((n_layers, n_experts), dtype=np.int64)
            for l in range(n_layers):
                for e in range(n_experts):
                    expert_sizes[l, e] = struct.unpack_from(_EDESC_FMT, eraw, (l * n_experts + e) * 128)[1]

    aff_all = np.zeros((n_layers, n_experts, n_experts), dtype=np.float64)
    freq_all = np.zeros((n_layers, n_experts), dtype=np.float64)
    if args.sensitivity_json is not None and args.sensitivity_json.is_file():
        sens = json.loads(args.sensitivity_json.read_text(encoding="utf-8"))
        aff_all, _ppmi_s, freq_all = compute_domain_pmi_affinity(
            sens["route_counts"],
            n_layers=n_layers,
            n_experts=n_experts,
            domain_weights=dom_weights,
            domain_max_boost=0.35 if dom_weights is not None else 0.0,
        )

    trace_layers: dict[int, np.ndarray] = {}
    bi_trace_layers: dict[int, dict[str, np.ndarray]] = {}
    if args.traces_npz is not None and args.traces_npz.is_file():
        trace_layers, bi_trace_layers = _load_traces_npz(args.traces_npz, n_layers)

    n2o_2d = np.zeros((n_layers, n_experts), dtype=np.uint32)
    eval_summary: dict[str, Any] = {}
    id_perm = np.arange(n_experts, dtype=np.uint32)

    def _pct_delta(cl_v: float | None, base_v: float | None) -> float | None:
        if cl_v is None or base_v is None or base_v <= 0.0:
            return None
        return round(100.0 * (cl_v / base_v - 1.0), 2)

    for l in range(n_layers):
        if l in bi_trace_layers:
            tr_doms: dict[str, np.ndarray] = {}
            ev_doms: dict[str, np.ndarray] = {}
            for dom, seq in bi_trace_layers[l].items():
                mid = max(args.win_size, int(seq.shape[0]) // 2)
                tr_doms[dom] = seq[:mid]
                ev_doms[dom] = seq[mid:] if int(seq.shape[0]) > mid + 8 else seq
            aff_l, c_bi, bi_info = compute_bilingual_coactivation_affinity(
                tr_doms,
                domain_weights=dom_weights or DEFAULT_BILINGUAL_WEIGHTS,
                win_size=args.win_size,
                n_experts=n_experts,
            )
            if float(freq_all[l].max()) > 0.0:
                c_blend = c_bi + 0.05 * (freq_all[l] / float(freq_all[l].max())) * max(1e-6, float(c_bi.max()))
            else:
                c_blend = c_bi
            n2o, _o2n = cluster_layer_experts(
                aff_l,
                c_blend,
                expert_sizes[l],
                tiers=tiers,
                extent_bytes=args.extent_bytes,
                algorithm=args.algorithm,
                refine_2opt_passes=args.refine_2opt_passes,
            )
            n2o_2d[l] = n2o
            ev_cat = np.concatenate(list(ev_doms.values()), axis=0)
            base_ev = evaluate_2m_page_touches(ev_cat, expert_sizes[l], id_perm)
            cl_ev = evaluate_2m_page_touches(ev_cat, expert_sizes[l], n2o)
            base_ufs = evaluate_ufs_extent_metrics(ev_cat, expert_sizes[l], id_perm, extent_bytes=args.extent_bytes)
            cl_ufs = evaluate_ufs_extent_metrics(ev_cat, expert_sizes[l], n2o, extent_bytes=args.extent_bytes)
            eval_summary[f"L{l}"] = {
                "mode": "bilingual_coactivation",
                "bilingual": bi_info,
                "baseline": base_ev,
                "clustered": cl_ev,
                "ufs_baseline": base_ufs,
                "ufs_clustered": cl_ufs,
                "B4_delta_pct": _pct_delta(cl_ev.get("B4_mean_pages"), base_ev.get("B4_mean_pages")),
                "B8_delta_pct": _pct_delta(cl_ev.get("B8_mean_pages"), base_ev.get("B8_mean_pages")),
            }
        elif l in trace_layers:
            seq = trace_layers[l]
            mid = max(args.win_size, int(seq.shape[0]) // 2)
            tr_seq = seq[:mid]
            ev_seq = seq[mid:] if int(seq.shape[0]) > mid + 8 else seq
            aff_l, _ppmi_l, c_i, _ = compute_window_pmi_affinity(tr_seq, win_size=args.win_size, n_experts=n_experts)
            if float(freq_all[l].max()) > 0.0:
                c_blend = c_i + 0.05 * (freq_all[l] / float(freq_all[l].max())) * max(1.0, float(c_i.max()))
            else:
                c_blend = c_i
            n2o, _o2n = cluster_layer_experts(
                aff_l,
                c_blend,
                expert_sizes[l],
                tiers=tiers,
                extent_bytes=args.extent_bytes,
                algorithm=args.algorithm,
                refine_2opt_passes=args.refine_2opt_passes,
            )
            n2o_2d[l] = n2o
            base_ev = evaluate_2m_page_touches(ev_seq, expert_sizes[l], id_perm)
            cl_ev = evaluate_2m_page_touches(ev_seq, expert_sizes[l], n2o)
            base_ufs = evaluate_ufs_extent_metrics(ev_seq, expert_sizes[l], id_perm, extent_bytes=args.extent_bytes)
            cl_ufs = evaluate_ufs_extent_metrics(ev_seq, expert_sizes[l], n2o, extent_bytes=args.extent_bytes)
            eval_summary[f"L{l}"] = {
                "baseline": base_ev,
                "clustered": cl_ev,
                "ufs_baseline": base_ufs,
                "ufs_clustered": cl_ufs,
                "B4_delta_pct": _pct_delta(cl_ev.get("B4_mean_pages"), base_ev.get("B4_mean_pages")),
                "B8_delta_pct": _pct_delta(cl_ev.get("B8_mean_pages"), base_ev.get("B8_mean_pages")),
            }
        else:
            n2o, _o2n = cluster_layer_experts(
                aff_all[l],
                freq_all[l],
                expert_sizes[l],
                tiers=tiers,
                extent_bytes=args.extent_bytes,
                algorithm=args.algorithm,
                refine_2opt_passes=args.refine_2opt_passes,
            )
            n2o_2d[l] = n2o

    report: dict[str, Any] = {
        "schema": "harmony_v7_expert_clustering_report_v2",
        "n_layers": n_layers,
        "n_experts": n_experts,
        "win_size": args.win_size,
        "tiers": list(tiers),
        "extent_bytes": args.extent_bytes,
        "algorithm": args.algorithm,
        "refine_2opt_passes": args.refine_2opt_passes,
        "layer_eval": eval_summary,
    }
    if eval_summary:
        b4_vals = [v["B4_delta_pct"] for v in eval_summary.values() if v.get("B4_delta_pct") is not None]
        b8_vals = [v["B8_delta_pct"] for v in eval_summary.values() if v.get("B8_delta_pct") is not None]
        if b4_vals:
            report["mean_B4_delta_pct"] = round(float(np.mean(b4_vals)), 2)
        if b8_vals:
            report["mean_B8_delta_pct"] = round(float(np.mean(b8_vals)), 2)

    if args.out_perm is not None:
        report["q4ep_sha256"] = save_q4ep_binary(args.out_perm, n2o_2d)

    if args.in_q4rm is not None and args.out_q4rm is not None:
        report["repack"] = repack_q4rm_clustered_experts(
            args.in_q4rm,
            args.out_q4rm,
            n2o_2d,
            layer_align_bytes=args.layer_align_bytes,
            extent_bytes=args.extent_bytes,
            max_q4rm_bytes=args.max_q4rm_bytes,
            ban_codes=ban_codes,
            verify=not args.no_verify,
            verify_bitexact=args.verify_bitexact,
        )

    if args.out_report is not None:
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out_report.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, args.out_report)

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
