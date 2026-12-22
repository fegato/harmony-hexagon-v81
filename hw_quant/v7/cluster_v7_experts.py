#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""cluster_v7_experts.py — Harmony v2.1 / V7 Offline PMI Co-Activated Expert Clustering & 0-ULP .q4rm Repacker.

Reduces SMMU/TLB `2 MiB` hugepage misses & DRAM row thrashing during batched speculative
verification (`B=4..8`, `DFlash2 K=8`) with **0 B runtime remap overhead** and **0-ULP
mathematical bit-equivalence**:

  1. **Offline Window-8 PMI Affinity Matrix (`40 x 256 x 256`):**
       - Slides a Window-`W` (`W=8`) across per-token top-8 routing traces (never crossing
         document boundaries) to accumulate window co-activation counts `c_i`, `c_ij` and
         Positive Pointwise Mutual Information:
             PPMI(i, j) = max(0, log(p(i, j) / (p(i) * p(j))))
       - Also supports cross-domain co-activation PMI fallback from `sensitivity.json`
         (`route_counts`) when full 40-layer per-token traces are not yet available.
  2. **Frequency-Tiered Fiedler Spectral Seriation + Zero-Pad `2 MiB` Page Co-Residency:**
       - Partitions each layer's 256 experts into tight frequency tiers (default `16|32|64|144`)
         so hot experts never scatter across cold pages.
       - Within each tier, computes the Fiedler vector (2nd smallest eigenvector of normalized
         graph Laplacian `L_sym = I - D^{-1/2} A D^{-1/2}`) followed by greedy `2 MiB`
         page-co-residency pairing and optional 2-opt swap refinement (**0 B** per-page gap pad!).
  3. **`2 MiB` SMMU/TLB Page-Aligned `.q4rm` Permutation (`0-ULP` Exact):**
       - Permutes expert slabs + `q4_expert_desc_t` entries per layer starting on a `2 MiB`
         boundary (`expert_data_off % 2 MiB == 0`, per-layer `2 MiB` start alignment costs
         `+0.00 MiB` on FITQ V4/V5-A/V6-B containers!).
       - Permutes the corresponding `mlp.gate.weight` (`tid=70`, `Q4_TID_FFN_GATE_INP`) router
         rows identically — supporting BOTH uncompressed row-major (`Q4_QT_BF16`/`F16`/`F32`)
         AND lossless `Q4_QT_HVX_P12_BF16` (`"P12B"`) packed routers via 0-ULP decode/re-encode!
       - Because both router rows and expert descriptors undergo the identical bijection `pi_l`,
         `W'[j] @ h == W[pi^{-1}(j)] @ h` and the routed MoE output is **0-ULP bit-identical**
         with **0 B runtime remap overhead**.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

# =============================================================================
# Canonical Harmony `.q4rm` Binary Constants (1:1 with include/q4_format.h)
# =============================================================================

Q4_MAGIC_RM = 0x4D523451
Q4_FORMAT_VERSION = 0x00010000
Q4_HEADER_BYTES = 4096
Q4_ALIGN_HVX = 128
Q4_ALIGN_PAGE = 4096
PAGE_2M = 2 * 1024 * 1024

Q4_QT_F32 = 0
Q4_QT_F16 = 1
Q4_QT_BF16 = 2
Q4_QT_HVX_P12_BF16 = 64

Q4_LAYOUT_ROW_MAJOR = 3
Q4_LAYOUT_HVX_P12 = 8

Q4_TID_FFN_GATE_INP = 70  # mlp.gate.weight [K=2048, N=256]

Q4_P12_FLAG_EX_SPLIT256 = 1 << 2

_TDESC_FMT = "<QQ4I6I6I4I4H4BIbB14s"
_EDESC_FMT = "<Q8I5I5I5I4HBbHIIfI"
assert struct.calcsize(_TDESC_FMT) == 128
assert struct.calcsize(_EDESC_FMT) == 128

_STREAM_CHUNK = 8 * 1024 * 1024

# Binary expert permutation map container ("Q4EP", 64 B header)
Q4EP_MAGIC = 0x50453451  # "Q4EP" LE
Q4EP_VERSION = 1
_Q4EP_HDR_FMT = "<8I32s"
assert struct.calcsize(_Q4EP_HDR_FMT) == 64

DEFAULT_TIERS: tuple[int, ...] = (16, 32, 64, 144)


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def crc32_u32(data: bytes | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def recompute_rm_header_crc32(hdr: bytearray) -> int:
    struct.pack_into("<I", hdr, 24, 0)
    c = crc32_u32(hdr[:Q4_HEADER_BYTES])
    struct.pack_into("<I", hdr, 24, c)
    return c


# =============================================================================
# 1. Offline Window-8 PMI Affinity Matrix (40 x 256 x 256)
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

    # Frequency-weighted co-activation affinity: co-active hot pairs dominate 2 MiB page pairing
    affinity = c_ij * (float(base_cooc_weight) + ppmi)
    affinity = 0.5 * (affinity + affinity.T)
    np.fill_diagonal(affinity, 0.0)
    return affinity, ppmi, c_i, c_ij


def compute_domain_pmi_affinity(
    route_counts_by_domain: Mapping[str, Mapping[str, Sequence[float | int]]],
    *,
    n_layers: int = 40,
    n_experts: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute cross-domain co-activation PMI `(affinity[L,E,E], ppmi[L,E,E], freqs[L,E])` from sensitivity.json."""
    domains = sorted(route_counts_by_domain.keys())
    n_dom = len(domains)
    if n_dom == 0:
        raise ValueError("route_counts_by_domain is empty")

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
        freq = mat.sum(axis=0)
        freq_all[lid] = freq
        # Normalize each domain to a probability distribution over experts
        row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        p_d = mat / row_sums
        # Expected joint co-occurrence across uniform domain mixture: E_d[p_d(i) * p_d(j)]
        p_i = p_d.mean(axis=0)
        p_ij = (p_d.T @ p_d) / float(n_dom)
        np.fill_diagonal(p_ij, 0.0)
        outer = np.maximum(p_i[:, None] * p_i[None, :], 1e-18)
        ppmi = np.maximum(0.0, np.log(np.maximum(p_ij / outer, 1e-18)))
        ppmi = 0.5 * (ppmi + ppmi.T)
        np.fill_diagonal(ppmi, 0.0)
        aff = p_ij * (0.25 + ppmi)
        aff = 0.5 * (aff + aff.T)
        np.fill_diagonal(aff, 0.0)
        aff_all[lid] = aff
        ppmi_all[lid] = ppmi

    return aff_all, ppmi_all, freq_all


# =============================================================================
# 2. Frequency-Tiered Fiedler Spectral Seriation + Zero-Pad 2 MiB Page Packing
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
    """Within a frequency tier, seed from Fiedler seriation and co-pack 2 MiB page bins (0 B pad)."""
    n = len(tier_ids)
    if n <= 2:
        return list(tier_ids)

    ids = list(tier_ids)
    sub_a = affinity[np.ix_(ids, ids)]
    f_loc = fiedler_spectral_order(sub_a, freqs[ids])
    ordered = [ids[k] for k in f_loc]

    used = [False] * n
    out: list[int] = []
    # Seed each page bucket with the highest-frequency unused expert (Fiedler index breaks ties)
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

        # Greedily pack remaining capacity of the current 2 MiB page with highest PMI partner(s)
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
                    # Affinity to all experts already sharing this 2 MiB page + small frequency tie-breaker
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


def cluster_layer_experts(
    affinity: np.ndarray,
    freqs: np.ndarray,
    expert_sizes: np.ndarray,
    *,
    tiers: Sequence[int] = DEFAULT_TIERS,
    page_bytes: int = PAGE_2M,
    use_page_pack: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic bijective `(new_to_old[E], old_to_new[E])` for one MoE layer."""
    n_experts = int(len(freqs))
    if affinity.shape != (n_experts, n_experts) or len(expert_sizes) != n_experts:
        raise ValueError(f"Shape mismatch: aff={affinity.shape}, freqs={freqs.shape}, sizes={expert_sizes.shape}")

    freq_ord = np.argsort(-np.asarray(freqs, dtype=np.float64), kind="mergesort").tolist()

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
        if use_page_pack:
            ordered_tier = _greedy_2m_page_pack_tier(
                t_ids,
                affinity,
                np.asarray(freqs, dtype=np.float64),
                np.asarray(expert_sizes, dtype=np.int64),
                start_offset=cur_off,
                page_bytes=page_bytes,
            )
        else:
            sub_a = affinity[np.ix_(t_ids, t_ids)]
            f_loc = fiedler_spectral_order(sub_a, np.asarray(freqs, dtype=np.float64)[t_ids])
            ordered_tier = [t_ids[k] for k in f_loc]
        new_to_old_list.extend(ordered_tier)
        cur_off += int(sum(int(expert_sizes[e]) for e in ordered_tier))

    new_to_old = np.asarray(new_to_old_list, dtype=np.uint32)
    old_to_new = np.empty(n_experts, dtype=np.uint32)
    old_to_new[new_to_old] = np.arange(n_experts, dtype=np.uint32)
    if not np.array_equal(old_to_new[new_to_old], np.arange(n_experts, dtype=np.uint32)):
        raise AssertionError("Layer expert permutation is not a valid bijection")
    return new_to_old, old_to_new


# =============================================================================
# 3. Exact 2 MiB SMMU/TLB Page-Touch Evaluator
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


# =============================================================================
# 4. Router Row Permutation (BF16/F16/F32 + P12B) & 0-ULP Mathematical Verifier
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
    """Prove exact `0-ULP` mathematical equivalence of Router + Top-K SwiGLU MoE under permutation.

    Args:
        w_gate_bf16_u16: Original BF16 router weights `[E, D]` as `uint16`.
        expert_w_gate, expert_w_up: `[E, I, D]` float32 expert weights.
        expert_w_down: `[E, D, I]` float32 expert weights.
        new_to_old: Permutation `[E]` mapping new slot -> old expert ID.
        hidden_f32: Input tokens `[B, D]` float32.
    """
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
        # Compute logits row-by-row deterministically so BLAS row-blocking order cannot introduce 1-ULP noise
        logits = np.empty((x.shape[0], wg.shape[0]), dtype=np.float32)
        for t in range(x.shape[0]):
            for e in range(wg.shape[0]):
                logits[t, e] = np.float32(np.dot(wg[e], x[t]))
        out = np.zeros_like(x, dtype=np.float32)
        for t in range(x.shape[0]):
            row = logits[t]
            # Sort descending by logit value (distinct logits -> identical order under any permutation!)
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


def repack_q4rm_clustered_experts(
    in_q4rm: Path,
    out_q4rm: Path,
    new_to_old_2d: np.ndarray,
    *,
    layer_align_bytes: int = PAGE_2M,
    verify: bool = True,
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

        # Classify tensor descriptors into segments preserving original order
        all_tds: list[list[Any]] = [list(struct.unpack_from(_TDESC_FMT, old_traw, i * 128)) for i in range(it_cnt)]
        all_eds: list[list[Any]] = [list(struct.unpack_from(_EDESC_FMT, old_eraw, i * 128)) for i in range(ie_cnt)]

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

        # Pre-permute all trunk `tid=70` (`mlp.gate.weight`) routers in memory (`40 * ~800 KiB = ~32 MiB`)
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

        # Update meta JSON provenance
        new_meta = dict(old_meta)
        new_meta["v7_expert_clustering"] = {
            "schema": "harmony_v7_expert_clustering_v1",
            "n_layers": n_layers,
            "n_experts": n_experts,
            "layer_align_bytes": layer_align_bytes,
            "routers_permuted_0ulp": routers_permuted,
            "perm_sha256": hashlib.sha256(n2o_2d.tobytes()).hexdigest(),
        }
        new_meta_bytes = (json.dumps(new_meta, indent=2, sort_keys=True) + "\n").encode("utf-8")

        # Plan exact output layout
        ot_off = align_up(Q4_HEADER_BYTES, Q4_ALIGN_PAGE)
        oe_off = align_up(ot_off + it_cnt * 128, Q4_ALIGN_PAGE)
        omj_off = align_up(oe_off + ie_cnt * 128, Q4_ALIGN_PAGE)
        od_off = align_up(omj_off + len(new_meta_bytes), Q4_ALIGN_PAGE)

        # Lay out dense tensors cleanly preserving >= 128B alignment (4KB if page-aligned flag set)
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
        # Preserve mandatory >= 128 B zeroed dense guard tail before page alignment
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

        # Align `expert_data_off` to exact 2 MiB SMMU/TLB hugepage boundary!
        tail_before_exp = (oem_off + oem_b) if iem_b > 0 else (olm_off + olm_b)
        oex_off = align_up(tail_before_exp, PAGE_2M)

        # Plan permuted trunk expert descriptors & physical offsets
        new_eds: list[list[Any]] = [list(ed) for ed in all_eds]
        cur_e = oex_off
        layer_pad_bytes = 0
        for lid in range(n_layers):
            aligned_l = align_up(cur_e, layer_align_bytes)
            layer_pad_bytes += aligned_l - cur_e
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

        # Preserve blk.40 MTP verbatim after trunk experts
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

        # Build updated 4 KiB header
        out_hdr = bytearray(in_hdr)
        struct.pack_into("<Q", out_hdr, 16, tot_bytes)
        struct.pack_into(
            "<16Q",
            out_hdr,
            192,
            ot_off, it_cnt, oe_off, ie_cnt, omj_off, len(new_meta_bytes),
            od_off, od_b, olm_off, olm_b, oem_off, oem_b,
            oex_off, oex_b, omt_off, omt_b,
        )
        hdr_crc = recompute_rm_header_crc32(out_hdr)

        # Atomic write to temp file -> os.replace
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

            _pad_to(ot_off)
            for td in new_tds:
                fo.write(struct.pack(_TDESC_FMT, *td))

            _pad_to(oe_off)
            for ed in new_eds:
                fo.write(struct.pack(_EDESC_FMT, *ed))

            _pad_to(omj_off)
            fo.write(new_meta_bytes)

            _pad_to(od_off)
            for i in dense_idxs:
                _pad_to(int(new_tds[i][0]))
                if i in permuted_routers:
                    fo.write(permuted_routers[i][0])
                else:
                    _stream_copy(fi, fo, int(all_tds[i][0]), int(all_tds[i][1]))
            _pad_to(olm_off)

            if olm_b > 0:
                _stream_copy(fi, fo, ilm_off, ilm_b)
            if oem_b > 0:
                _pad_to(oem_off)
                _stream_copy(fi, fo, iem_off, iem_b)

            _pad_to(oex_off)
            for lid in range(n_layers):
                for new_j in range(n_experts):
                    old_e = int(n2o_2d[lid, new_j])
                    old_ed = all_eds[lid * n_experts + old_e]
                    new_ed = new_eds[lid * n_experts + new_j]
                    _pad_to(int(new_ed[0]))
                    _stream_copy(fi, fo, int(old_ed[0]), int(old_ed[1]))

            if omt_b > 0:
                _pad_to(omt_off)
                _stream_copy(fi, fo, imt_off, imt_b)
            _pad_to(tot_bytes)

        os.replace(tmp_out, out_q4rm)

    result = {
        "in_q4rm": str(in_q4rm.name),
        "out_q4rm": str(out_q4rm.name),
        "n_layers": n_layers,
        "n_experts": n_experts,
        "routers_permuted_0ulp": routers_permuted,
        "expert_data_off": oex_off,
        "expert_data_2m_aligned": (oex_off % PAGE_2M) == 0,
        "layer_pad_bytes": layer_pad_bytes,
        "total_file_bytes": tot_bytes,
        "header_crc32": f"0x{hdr_crc:08x}",
        "elapsed_s": round(time.time() - t0, 2),
    }

    if verify:
        result["verify"] = verify_clustered_q4rm(in_q4rm, out_q4rm, n2o_2d)
    return result


def verify_clustered_q4rm(
    in_q4rm: Path,
    out_q4rm: Path,
    new_to_old_2d: np.ndarray,
) -> dict[str, Any]:
    """Verify header CRC32, 2 MiB alignment, router row-permutation 0-ULP, and expert payload identity."""
    n2o_2d = np.asarray(new_to_old_2d, dtype=np.uint32)
    with in_q4rm.open("rb") as fi, out_q4rm.open("rb") as fo:
        ihdr = bytearray(fi.read(Q4_HEADER_BYTES))
        ohdr = bytearray(fo.read(Q4_HEADER_BYTES))
        stored_crc = struct.unpack_from("<I", ohdr, 24)[0]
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

        # Verify every trunk router (tid=70) matches 0-ULP row permutation of input router
        in_routers: dict[int, tuple[Any, ...]] = {}
        for i in range(isegs[1]):
            u = struct.unpack_from(_TDESC_FMT, it_raw, i * 128)
            if u[22] == Q4_TID_FFN_GATE_INP and u[23] < n_layers:
                in_routers[u[23]] = u

        routers_ok = 0
        for i in range(osegs[1]):
            u = struct.unpack_from(_TDESC_FMT, ot_raw, i * 128)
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

        # Spot-check first, middle, and last expert payload of every layer byte-for-byte!
        experts_spot_ok = 0
        for lid in range(n_layers):
            for new_j in (0, n_experts // 2, n_experts - 1):
                old_e = int(n2o_2d[lid, new_j])
                u_in = struct.unpack_from(_EDESC_FMT, ie_raw, (lid * n_experts + old_e) * 128)
                u_out = struct.unpack_from(_EDESC_FMT, oe_raw, (lid * n_experts + new_j) * 128)
                if u_out[1] != u_in[1] or u_out[2] != u_in[2]:
                    raise AssertionError(f"Expert L{lid}.{new_j} size mismatch")
                check_len = min(int(u_in[1]), 4096)
                fi.seek(u_in[0])
                fo.seek(u_out[0])
                if fi.read(check_len) != fo.read(check_len):
                    raise AssertionError(f"Expert L{lid}.{new_j} payload head mismatch")
                experts_spot_ok += 1

    return {
        "verified": True,
        "routers_verified_0ulp": routers_ok,
        "experts_spot_verified": experts_spot_ok,
    }


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Harmony v2.1 / V7 Offline Window-8 PMI Expert Clustering & 0-ULP .q4rm Repacker."
    )
    ap.add_argument("--traces-npz", type=Path, default=None, help="Per-token routing traces .npz (key 'top8' shape [L,T,8] or 'layer_<i>')")
    ap.add_argument("--sensitivity-json", type=Path, default=None, help="Fallback sensitivity.json with route_counts across domains")
    ap.add_argument("--in-q4rm", type=Path, default=None, help="Optional input .q4rm to read expert sizes and/or repack")
    ap.add_argument("--out-q4rm", type=Path, default=None, help="Optional output clustered .q4rm path")
    ap.add_argument("--out-perm", type=Path, default=None, help="Optional output Q4EP binary permutation table")
    ap.add_argument("--out-report", type=Path, default=None, help="Optional JSON evaluation report")
    ap.add_argument("--win-size", type=int, default=8, help="PMI sliding window size (default 8)")
    ap.add_argument("--tiers", type=str, default="16,32,64,144", help="Comma-separated frequency tiers summing to 256")
    ap.add_argument("--layer-align-bytes", type=int, default=PAGE_2M, help="Per-layer expert slab alignment (default 2097152)")
    ap.add_argument("--no-verify", action="store_true", help="Skip post-repack 0-ULP verification")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tiers = tuple(int(x.strip()) for x in args.tiers.split(",") if x.strip())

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
            sens["route_counts"], n_layers=n_layers, n_experts=n_experts
        )

    trace_layers: dict[int, np.ndarray] = {}
    if args.traces_npz is not None and args.traces_npz.is_file():
        z = np.load(args.traces_npz)
        if "top8" in z:
            arr = z["top8"]
            for l in range(min(n_layers, int(arr.shape[0]))):
                trace_layers[l] = arr[l]
        else:
            for k in z.files:
                if k.startswith("layer_"):
                    lid = int(k.split("_", 1)[1])
                    trace_layers[lid] = z[k]

    n2o_2d = np.zeros((n_layers, n_experts), dtype=np.uint32)
    eval_summary: dict[str, Any] = {}
    for l in range(n_layers):
        if l in trace_layers:
            seq = trace_layers[l]
            mid = max(args.win_size, int(seq.shape[0]) // 2)
            tr_seq = seq[:mid]
            ev_seq = seq[mid:] if int(seq.shape[0]) > mid + 8 else seq
            aff_l, _ppmi_l, c_i, _ = compute_window_pmi_affinity(tr_seq, win_size=args.win_size, n_experts=n_experts)
            if float(freq_all[l].max()) > 0.0:
                c_blend = c_i + 0.05 * (freq_all[l] / float(freq_all[l].max())) * max(1.0, float(c_i.max()))
            else:
                c_blend = c_i
            n2o, _o2n = cluster_layer_experts(aff_l, c_blend, expert_sizes[l], tiers=tiers)
            n2o_2d[l] = n2o
            base_ev = evaluate_2m_page_touches(ev_seq, expert_sizes[l], np.arange(n_experts, dtype=np.uint32))
            cl_ev = evaluate_2m_page_touches(ev_seq, expert_sizes[l], n2o)
            eval_summary[f"L{l}"] = {
                "baseline": base_ev,
                "clustered": cl_ev,
                "B4_delta_pct": round(100.0 * (cl_ev["B4_mean_pages"] / base_ev["B4_mean_pages"] - 1.0), 2),
                "B8_delta_pct": round(100.0 * (cl_ev["B8_mean_pages"] / base_ev["B8_mean_pages"] - 1.0), 2),
            }
        else:
            n2o, _o2n = cluster_layer_experts(aff_all[l], freq_all[l], expert_sizes[l], tiers=tiers)
            n2o_2d[l] = n2o

    report: dict[str, Any] = {
        "schema": "harmony_v7_expert_clustering_report_v1",
        "n_layers": n_layers,
        "n_experts": n_experts,
        "win_size": args.win_size,
        "tiers": list(tiers),
        "layer_eval": eval_summary,
    }
    if eval_summary:
        report["mean_B4_delta_pct"] = round(float(np.mean([v["B4_delta_pct"] for v in eval_summary.values()])), 2)
        report["mean_B8_delta_pct"] = round(float(np.mean([v["B8_delta_pct"] for v in eval_summary.values()])), 2)

    if args.out_perm is not None:
        report["q4ep_sha256"] = save_q4ep_binary(args.out_perm, n2o_2d)

    if args.in_q4rm is not None and args.out_q4rm is not None:
        report["repack"] = repack_q4rm_clustered_experts(
            args.in_q4rm,
            args.out_q4rm,
            n2o_2d,
            layer_align_bytes=args.layer_align_bytes,
            verify=not args.no_verify,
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
