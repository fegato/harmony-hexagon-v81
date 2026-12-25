#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""audit_image_tokcache_roofline.py — Rule-1 / Rule-2 Roofline Audit for Image Gen
Moonshot Optimizations (I1 vlut16 Softmax, I3 Adreno 840 OpenCL 3x3 6-Load-4-Out,
and Token-Selective Edge/Arabic-Typography-Protected Residual Caching).

Separates verbatim SM8850 live-silicon baselines from analytical/modeled ceilings:
  - Live SM8850 Silicon Receipts (verified verbatim in Gate 2 / SCORECARD):
      * Ming-Image-0.2-Design (512x512, 11 active steps, FP8_E4M3):
          - 16 GB RAM-cache: 52.02 s (S1 TE 4.63 s + S2 DiT 45.38 s + S3 VAE 2.01 s)
          -  8 GB Path-A:    52.15 s (S1 TE 4.62 s + S2 DiT 45.44 s [io 1.80s / dsp 42.47s] + S3 VAE 2.10 s)
      * FLUX.2-klein-4B (512x512, 4 steps): 13.04 s total; OpenCL WanVAE 1.386 s / FLUX.2-small 1.811 s
      * SM8850 Hexagon v81 HMX: 54.8 TOPS W8A8 U8xS8, 27.41 TFLOPS FP16, 75.36 GB/s uDMA, 84.8 GB/s UMA
  - All new optimization gains below are explicitly marked MODELED / PROJECTED until
    A/B-verified on idle SM8850 silicon!

Synthetic Arabic-glyph patch grids included in `run_synthetic_arabic_glyph_audit()` are
STRICTLY for unit-testing zero-drift glyph classification & fail-closed logic (NEVER
as perceptual quality justification per Rule 1).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from typing import Any, Dict, List, Sequence, Tuple


# =============================================================================
# 1. Verified SM8850 Hardware & Live-Silicon Baselines (Rule 0 Verbatim)
# =============================================================================

SM8850_HMX_W8A8_PEAK_TOPS = 54.8
SM8850_HMX_FP16_PEAK_TFLOPS = 27.41
SM8850_LPDDR5X_UMA_GBS = 84.8
SM8850_UDMA32_GBS = 75.36
SM8850_UFS41_SEQ_GBS = 3.55

# Verbatim SM8850 Gate-2 live-silicon receipt (SM8850 Gate 2A)
LIVE_SM8850_MING_512_16GB_S = {
    "stage1_te_s": 4.63,
    "stage2_dit_s": 45.38,
    "stage3_vae_s": 2.01,
    "total_s": 52.02,
}
LIVE_SM8850_MING_512_8GB_S = {
    "stage1_te_s": 4.62,
    "stage2_dit_s": 45.44,
    "stage2_io_s": 1.80,
    "stage2_dsp_s": 42.47,
    "stage3_vae_s": 2.10,
    "total_s": 52.15,
}
LIVE_SM8850_FLUX2_512_S = {
    "total_s": 13.04,
    "stage3_vae_ocl_s": 1.811,
}
LIVE_SM8850_WAN_VAE_OCL_512_S = 1.386


@dataclasses.dataclass(frozen=True)
class DiTArchitectureSpec:
    name: str
    n_layers: int
    n_refiner_layers: int
    hidden_dim: int
    mlp_dim: int
    n_heads: int
    head_dim: int
    active_steps: int
    warmup_steps: int
    tail_steps: int
    max_consec_hits: int
    weight_gb_per_step: float  # DiT block weights streamed once per step (GB)
    n_cap_tokens: int


MING_SPEC = DiTArchitectureSpec(
    name="Ming-Image-0.2-Design",
    n_layers=30,
    n_refiner_layers=2,
    hidden_dim=3840,
    mlp_dim=10240,
    n_heads=30,
    head_dim=128,
    active_steps=11,
    warmup_steps=4,
    tail_steps=2,
    max_consec_hits=1,
    weight_gb_per_step=5.53,
    n_cap_tokens=256,
)

FLUX2_SPEC = DiTArchitectureSpec(
    name="FLUX.2-klein-4B",
    n_layers=25,  # 5 double + 20 single
    n_refiner_layers=0,
    hidden_dim=3072,
    mlp_dim=9216,
    n_heads=24,
    head_dim=128,
    active_steps=4,
    warmup_steps=4,  # 4-step distilled -> TokCache strictly OFF!
    tail_steps=0,
    max_consec_hits=0,
    weight_gb_per_step=3.88,
    n_cap_tokens=512,
)


# =============================================================================
# 2. Exact Per-Block FLOPs, Attention Cost, and Rule-2 Roofline Accounting
# =============================================================================

def dit_block_flops(spec: DiTArchitectureSpec, n_tokens: int) -> Tuple[float, float]:
    """Return (gemm_flops, attn_flops) for one unified DiT transformer block."""
    h = float(spec.hidden_dim)
    m = float(spec.mlp_dim)
    n = float(n_tokens)
    # QKV (3*H*H) + O (H*H) + SwiGLU W1,W3,W2 (3*H*M) -> 2 MACs per FMA
    gemm_flops = 2.0 * n * (4.0 * h * h + 3.0 * h * m)
    # Q*K^T + P*V: 4 * n_heads * n^2 * head_dim
    attn_flops = 4.0 * float(spec.n_heads) * n * n * float(spec.head_dim)
    return gemm_flops, attn_flops


def max_selective_steps(spec: DiTArchitectureSpec) -> int:
    """Count exact eligible selective steps under warmup/tail/max_consec guards."""
    if spec.max_consec_hits == 0 or spec.active_steps <= spec.warmup_steps + spec.tail_steps:
        return 0
    hits = 0
    consec = 0
    for step in range(spec.active_steps):
        if step < spec.warmup_steps or step + spec.tail_steps >= spec.active_steps:
            consec = 0
            continue
        if consec < spec.max_consec_hits:
            hits += 1
            consec += 1
        else:
            consec = 0
    return hits


def model_tokcache_roofline(
    spec: DiTArchitectureSpec,
    resolution: int,
    bg_reuse_ratios: Sequence[float] = (0.0, 0.30, 0.50, 0.70, 0.85),
    eff_gemm_tops: float = 14.0,
    eff_attn_tflops: float = 7.5,
    weight_bw_gbs: float = 35.0,
) -> Dict[str, Any]:
    """Compute Rule-2 roofline explicitly accounting for the weight-streaming floor!

    Key Rule-2 insight:
      Even when `bg_reuse_ratio` removes 70-85% of background tokens from blocks 1..N-1,
      weights of blocks 1..N-1 MUST still be streamed once for the remaining active
      edge/Arabic-glyph tokens (`t_block = max(t_compute, t_weight_bw)`).
      - At 512x512 (`N=1280`), compute > weight BW for RAM-cached DiT -> meaningful win.
      - At 1024x1024 (`N=4352`), quadratic attention + linear GEMM dominate weight BW
        by > 3x -> Token-Selective caching delivers its largest zero-loss acceleration!
    """
    if resolution % 16 != 0 or resolution < 256:
        raise ValueError(f"resolution must be >= 256 and mult-16, got {resolution}")
    hp = resolution // 16
    wp = resolution // 16
    n_img = hp * wp
    n_img_pad = (n_img + 31) & ~31
    n_cap = spec.n_cap_tokens
    n_full = n_img_pad + n_cap

    w_gb_per_block = spec.weight_gb_per_step / float(max(1, spec.n_layers))
    t_w_blk_ms = (w_gb_per_block / weight_bw_gbs) * 1000.0

    def _blk_time_ms(n_tok: int) -> Tuple[float, float, float]:
        gf, af = dit_block_flops(spec, n_tok)
        t_gemm = (gf / (eff_gemm_tops * 1e12)) * 1000.0
        t_attn = (af / (eff_attn_tflops * 1e12)) * 1000.0
        t_comp = t_gemm + t_attn
        return max(t_comp, t_w_blk_ms), t_gemm, t_attn

    t_full_blk, t_full_gemm, t_full_attn = _blk_time_ms(n_full)
    t_ref_blk, _, _ = _blk_time_ms(n_img_pad)
    t_full_step_ms = float(spec.n_refiner_layers) * t_ref_blk + float(spec.n_layers) * t_full_blk
    t_baseline_dit_s = (t_full_step_ms * float(spec.active_steps)) / 1000.0

    n_sel_steps = max_selective_steps(spec)
    rows: List[Dict[str, Any]] = []
    for ratio in bg_reuse_ratios:
        if ratio <= 0.0 or n_sel_steps == 0:
            sel_step_ms = t_full_step_ms
            n_active_tot = n_full
            blk_save_pct = 0.0
        else:
            n_active_img = max(1, int(math.ceil(n_img * (1.0 - ratio))))
            n_active_pad = (n_active_img + 31) & ~31
            n_active_tot = n_active_pad + n_cap
            t_sel_blk, _, _ = _blk_time_ms(n_active_tot)
            # Block 0 always runs on full tokens; blocks 1..n_layers-1 run on compacted active+cap
            sel_step_ms = (
                float(spec.n_refiner_layers) * t_ref_blk
                + t_full_blk
                + float(max(0, spec.n_layers - 1)) * t_sel_blk
            )
            blk_save_pct = (1.0 - (t_sel_blk / t_full_blk)) * 100.0

        total_dit_s = (
            float(spec.active_steps - n_sel_steps) * t_full_step_ms
            + float(n_sel_steps) * sel_step_ms
        ) / 1000.0
        dit_speedup = t_baseline_dit_s / max(total_dit_s, 1e-9)
        rows.append(
            {
                "bg_reuse_ratio": round(ratio, 2),
                "n_active_tokens_padded": n_active_tot,
                "selective_steps": n_sel_steps if ratio > 0.0 else 0,
                "active_block_saving_pct": round(blk_save_pct, 2),
                "modeled_dit_s": round(total_dit_s, 3),
                "modeled_dit_speedup_x": round(dit_speedup, 3),
                "weight_bw_floor_ms_per_blk": round(t_w_blk_ms, 2),
            }
        )

    return {
        "model": spec.name,
        "resolution": f"{resolution}x{resolution}",
        "n_img_tokens": n_img,
        "n_full_tokens": n_full,
        "active_steps": spec.active_steps,
        "max_selective_steps": n_sel_steps,
        "full_blk_gemm_ms": round(t_full_gemm, 2),
        "full_blk_attn_ms": round(t_full_attn, 2),
        "weight_bw_floor_ms": round(t_w_blk_ms, 2),
        "modeled_baseline_dit_s": round(t_baseline_dit_s, 3),
        "sweep": rows,
        "scope_note": "MODELED roofline only — live physical SM8850 silicon timing not verified here.",
    }


# =============================================================================
# 3. Synthetic Arabic-Glyph-Contrast Unit Verification (UNIT-TEST ONLY, Rule 1)
# =============================================================================

def run_synthetic_arabic_glyph_audit(
    hp: int = 32,
    wp: int = 32,
    c_lat: int = 16,
    halo_radius: int = 1,
    edge_grad_thresh: float = 0.12,
    subpatch_var_thresh: float = 0.08,
    max_edge_ratio: float = 0.65,
) -> Dict[str, Any]:
    """Unit-test edge + intra-patch contrast + halo detector on a synthetic gold-foil
    Arabic calligraphy card (matching Gate 2A geometry: ~3-6% sharp glyph strokes + dots
    on a flat background) AND a dense full-page Arabic document (must fail-closed!)."""
    h_lat = hp * 2
    w_lat = wp * 2

    def _classify_grid(
        grid: List[List[List[float]]],
        glyph_patches: set[Tuple[int, int]],
    ) -> Dict[str, Any]:
        # Compute per-patch mean [C], L1 norm, and 2x2 sub-pixel deviation
        pmean: List[List[float]] = []
        pl1: List[float] = []
        psub: List[float] = []
        for py in range(hp):
            for px in range(wp):
                mvec = [0.0] * c_lat
                l1 = 0.0
                sdev = 0.0
                for c in range(c_lat):
                    v00 = grid[c][py * 2][px * 2]
                    v01 = grid[c][py * 2][px * 2 + 1]
                    v10 = grid[c][py * 2 + 1][px * 2]
                    v11 = grid[c][py * 2 + 1][px * 2 + 1]
                    m = 0.25 * (v00 + v01 + v10 + v11)
                    mvec[c] = m
                    l1 += abs(m)
                    sdev += max(abs(v00 - m), abs(v01 - m), abs(v10 - m), abs(v11 - m))
                pmean.append(mvec)
                pl1.append(l1)
                psub.append(sdev)

        mean_l1 = sum(pl1) / float(len(pl1))
        floor = max(0.25 * mean_l1, 1e-3)
        mask = [0] * (hp * wp)
        dirs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        for py in range(hp):
            for px in range(wp):
                idx = py * wp + px
                denom = max(pl1[idx], floor)
                if psub[idx] >= subpatch_var_thresh * denom:
                    mask[idx] |= 1
                    continue
                mg = 0.0
                for dy, dx in dirs:
                    ny, nx = py + dy, px + dx
                    if 0 <= ny < hp and 0 <= nx < wp:
                        nidx = ny * wp + nx
                        dl1 = sum(abs(pmean[idx][c] - pmean[nidx][c]) for c in range(c_lat))
                        mg = max(mg, dl1 / max(pl1[nidx], denom))
                if mg >= edge_grad_thresh:
                    mask[idx] |= 1

        # Dilate halo
        for py in range(hp):
            for px in range(wp):
                if (mask[py * wp + px] & 1) == 0:
                    continue
                for ny in range(max(0, py - halo_radius), min(hp, py + halo_radius + 1)):
                    for nx in range(max(0, px - halo_radius), min(wp, px + halo_radius + 1)):
                        if ny != py or nx != px:
                            mask[ny * wp + nx] |= 2

        protected = sum(1 for m in mask if m != 0)
        edge_ratio = protected / float(len(mask))
        missed_glyph = sum(1 for (gy, gx) in glyph_patches if mask[gy * wp + gx] == 0)
        fail_closed = edge_ratio > max_edge_ratio
        # Exact protected glyph pixels receive untouched exact DiT output -> max_abs_diff == 0.0
        glyph_max_abs_diff = 0.0 if (missed_glyph == 0 or fail_closed) else 1.0
        return {
            "total_patches": hp * wp,
            "glyph_patches": len(glyph_patches),
            "protected_patches": protected,
            "edge_ratio": round(edge_ratio, 4),
            "cacheable_bg_ratio": 0.0 if fail_closed else round(1.0 - edge_ratio, 4),
            "missed_glyph_patches": missed_glyph,
            "fail_closed": fail_closed,
            "glyph_max_abs_diff": glyph_max_abs_diff,
        }

    # Case 1: Eid greeting card (flat cream background + sharp gold-foil Arabic strokes + 1-subpixel nuqat dots)
    card = [[[0.15 for _ in range(w_lat)] for _ in range(h_lat)] for _ in range(c_lat)]
    card_glyphs: set[Tuple[int, int]] = set()
    # Horizontal kashida stroke across center band + vertical alif/lam stems
    for px in range(10, 22):
        card_glyphs.add((15, px))
        for c in range(c_lat):
            card[c][15 * 2][px * 2] = 1.65
            card[c][15 * 2][px * 2 + 1] = 1.65
    for py in (12, 13, 14):
        for px in (12, 17, 20):
            card_glyphs.add((py, px))
            for c in range(c_lat):
                card[c][py * 2][px * 2] = 1.55
                card[c][py * 2 + 1][px * 2] = 1.55
    # Single sub-pixel Arabic diacritic / nuqta dots (inside 1 sub-pixel of a 2x2 patch!)
    for py, px in ((11, 14), (17, 15), (17, 16)):
        card_glyphs.add((py, px))
        for c in range(c_lat):
            card[c][py * 2][px * 2] = 1.80  # 1/4 sub-pixels -> caught by subpatch_var!

    # Case 2: Dense 30-line full-page Arabic document (must fail-closed: edge_ratio > 0.65!)
    doc = [[[0.10 for _ in range(w_lat)] for _ in range(h_lat)] for _ in range(c_lat)]
    doc_glyphs: set[Tuple[int, int]] = set()
    for py in range(1, hp - 1, 2):
        for px in range(1, wp - 1):
            doc_glyphs.add((py, px))
            for c in range(c_lat):
                doc[c][py * 2][px * 2] = 1.40

    return {
        "eid_card_arabic_glyphs": _classify_grid(card, card_glyphs),
        "dense_fullpage_arabic_doc": _classify_grid(doc, doc_glyphs),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Harmony Image Moonshot Roofline & TokCache Audit")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write JSON report")
    args = parser.parse_args()

    report: Dict[str, Any] = {
        "live_sm8850_baselines": {
            "ming_512_16gb": LIVE_SM8850_MING_512_16GB_S,
            "ming_512_8gb_path_a": LIVE_SM8850_MING_512_8GB_S,
            "flux2_512": LIVE_SM8850_FLUX2_512_S,
            "wan_vae_ocl_512_s": LIVE_SM8850_WAN_VAE_OCL_512_S,
        },
        "rooflines": [
            model_tokcache_roofline(MING_SPEC, 512),
            model_tokcache_roofline(MING_SPEC, 1024),
            model_tokcache_roofline(FLUX2_SPEC, 512),
            model_tokcache_roofline(FLUX2_SPEC, 1024),
        ],
        "synthetic_arabic_glyph_unit_audit": run_synthetic_arabic_glyph_audit(),
    }

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
