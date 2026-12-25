/* SPDX-License-Identifier: Apache-2.0
 *
 * img_gemm.c — Bare-metal Hexagon v81/v79 W8A16 (Q8_G64 / W6_G64 / W4_G64) &
 *              BF16 -> HMX FP16 GEMM engine for Maximum-Quality DiT & TE models.
 *
 * Key properties:
 *   - Supports K up to 12,288+ (FLUX.2-klein-4B, Z-Image-Turbo, Qwen-Image-2.1,
 *     Qwen3-4B TE) via k-tiling + FP32 accumulation.
 *   - Supports BOTH 40-bit dma40 extended VA (v81 uDMA desc_type=10) and 32-bit
 *     T1 slabs (v81 + v79).
 *   - Enforces SM8850 #894 4 MiB VTCM TLB page rule (+8 KiB tail guard on every
 *     HMX operand section) via q4_img_gemm_plan_vtcm().
 *   - Zero scalar VTCM accesses; zero HVX instructions inside Thread-9 HMX
 *     callbacks; all stack frames <= 512 B.
 */

#include "q4_img_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#ifndef Q4_IMG_SIM_BUILD
#include <hexagon_protos.h>
#include <qurt_memory.h>
#endif
extern void *memalign(size_t alignment, size_t size);
#endif

static void *img_alloc_aligned(size_t align, size_t bytes) {
    if (align == 0u || (align & (align - 1u)) != 0u) return NULL;
    if (bytes == 0u) bytes = align;
    size_t sz = 0u;
    if (!q4_img_align_size(bytes, align, &sz)) return NULL;
#ifdef __hexagon__
    void *p = memalign(align, sz);
    if (p) memset(p, 0, sz);
    return p;
#else
    void *p = NULL;
    if (posix_memalign(&p, align, sz) != 0) return NULL;
    memset(p, 0, sz);
    return p;
#endif
}

static inline uint16_t img_rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline float img_exp2_neg_bias(int8_t bias) {
    if (bias == 0) return 1.0f;
    int32_t e = 127 - (int32_t)bias;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    uint32_t u = (uint32_t)e << 23;
    float f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline float img_fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t s = (uint32_t)(b & 0x80u) << 24;
    const uint32_t e = (uint32_t)((b >> 3) & 0x0Fu);
    const uint32_t m = (uint32_t)(b & 0x07u);
    if (e == 0x0Fu && m == 0x07u) return 0.0f; /* E4M3FN NaN -> 0 */
    if (e == 0u) {
        if (m == 0u) return s ? -0.0f : 0.0f;
        float v = (float)m * (1.0f / 512.0f);
        return s ? -v : v;
    }
    uint32_t u = s | ((e + 120u) << 23) | (m << 20);
    float f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline size_t img_tile32_bytes(uint16_t qtype, uint32_t k_cols) {
    switch (qtype) {
        case Q4_QT_HVX_Q8_G64: return (k_cols % 256u) ? 0u : (size_t)33u * (size_t)k_cols;
        case Q4_QT_HVX_W6_G64: return (k_cols % 512u) ? 0u : (size_t)25u * (size_t)k_cols;
        case Q4_QT_HVX_W4_G64: return (k_cols % 256u) ? 0u : (size_t)17u * (size_t)k_cols;
        default:               return 0u;
    }
}

/* =========================================================================
 * 1. #894 4 MiB VTCM TLB Page-Safe Planner for W8A16, FP8, BF16 & SVD GEMM
 * ========================================================================= */

int q4_img_gemm_plan_vtcm_k(q4_img_gemm_vtcm_layout_t *L,
                            uintptr_t base_va, size_t budget_bytes,
                            uint32_t k_tile, uint32_t n_m_slots, uint32_t n_k_tiles,
                            int is_bf16_hf, size_t raw_slot_bytes, int want_udma,
                            uint32_t svd_rank) {
    if (!L) return 0;
    memset(L, 0, sizeof(*L));
    const uint32_t kt_align_mask = is_bf16_hf ? 31u : 63u;
    const uint32_t max_m = is_bf16_hf ? Q4_IMG_GEMM_MAX_M_SLOTS : Q4_IMG_GEMM_MAX_W8_M_SLOTS;
    if (k_tile == 0u || (k_tile & kt_align_mask) != 0u ||
        n_m_slots == 0u || n_m_slots > max_m ||
        n_k_tiles == 0u || n_k_tiles > Q4_IMG_GEMM_MAX_K_TILES ||
        (!is_bf16_hf && n_k_tiles != 1u) ||
        (size_t)n_m_slots * (size_t)n_k_tiles > Q4_IMG_GEMM_MAX_ACT_SLOTS) {
        return 0;
    }
    if (svd_rank != 0u && svd_rank != 32u && svd_rank != 64u && svd_rank != 128u) {
        return 0;
    }
    if (svd_rank != 0u && n_m_slots > Q4_IMG_GEMM_MAX_W8_M_SLOTS) {
        return 0;
    }
    if (is_bf16_hf && k_tile > 1024u) {
        /* SM8850 HMX wgt_ctrl 16-bit limit: <= 1024 FP16 per HMX call */
        return 0;
    }

    const size_t guard = Q4_IMG_VTCM_HMX_GUARD_BYTES;
    const uint32_t ng  = k_tile >> 6;

    L->n_m_slots = n_m_slots;
    L->n_k_tiles = n_k_tiles;
    L->k_tile    = k_tile;
    if (is_bf16_hf) {
        /* Pad odd-32 k_tile (e.g. WanVAE K=864, 96) to mult-64 for 2-croton packers;
         * HMX still executes exact k_tile (multiple of 32) without reading pad croton! */
        const uint32_t kt_pad64 = (k_tile + 63u) & ~63u;
        L->act_slot_bytes  = (size_t)kt_pad64 * 64u;
        L->wgt_slot_bytes  = (size_t)kt_pad64 * 128u;
        L->out_slot_bytes  = (size_t)n_m_slots * 4096u;
        L->bias_slot_bytes = 2048u;
    } else {
        L->act_slot_bytes  = (size_t)k_tile * 64u;
        L->wgt_slot_bytes  = (size_t)ng * 4096u;
        L->out_slot_bytes  = (size_t)n_m_slots * (size_t)ng * 4096u;
        L->bias_slot_bytes = ((size_t)ng * 512u + 2047u) & ~(size_t)2047u;
    }

    /* #894 4 MiB TLB guard: no single HMX operand (+8 KiB tail guard) may exceed one 4 MiB page */
    if (L->act_slot_bytes  + guard > Q4_IMG_VTCM_PAGE_BYTES ||
        L->wgt_slot_bytes  + guard > Q4_IMG_VTCM_PAGE_BYTES ||
        L->out_slot_bytes  + guard > Q4_IMG_VTCM_PAGE_BYTES ||
        L->bias_slot_bytes + guard > Q4_IMG_VTCM_PAGE_BYTES) {
        memset(L, 0, sizeof(*L));
        return 0;
    }

    size_t off = 0u;
    const uint32_t n_act = n_m_slots * n_k_tiles;
    for (uint32_t i = 0u; i < n_act; i++) {
        off = q4_img_vtcm_sec_off(off, L->act_slot_bytes, 4096u, guard, base_va);
        L->off_act[i] = off;
        off += L->act_slot_bytes;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        off = q4_img_vtcm_sec_off(off, L->wgt_slot_bytes, 4096u, guard, base_va);
        L->off_wgt[i] = off;
        off += L->wgt_slot_bytes;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        off = q4_img_vtcm_sec_off(off, L->out_slot_bytes, 2048u, guard, base_va);
        L->off_out[i] = off;
        off += L->out_slot_bytes;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        off = q4_img_vtcm_sec_off(off, L->bias_slot_bytes, 2048u, guard, base_va);
        L->off_bias[i] = off;
        off += L->bias_slot_bytes;
    }

    if (svd_rank > 0u) {
        const uint32_t r_pad64 = (svd_rank + 63u) & ~63u;
        L->has_svd       = 1;
        L->svd_z_bytes   = (size_t)r_pad64 * 64u;      /* 32 x r_pad64 FP16 crotons (<= 8 KiB) */
        L->svd_a_bytes   = (size_t)svd_rank * 128u;    /* 64 x r FP16 crotons (<= 16 KiB) */
        L->svd_out_bytes = (size_t)n_m_slots * 4096u;  /* n_m x 32 x 64 FP16 */
        for (uint32_t i = 0u; i < n_m_slots; i++) {
            off = q4_img_vtcm_sec_off(off, L->svd_z_bytes, 4096u, guard, base_va);
            L->off_svd_z[i] = off;
            off += L->svd_z_bytes;
        }
        for (uint32_t i = 0u; i < 2u; i++) {
            off = q4_img_vtcm_sec_off(off, L->svd_a_bytes, 4096u, guard, base_va);
            L->off_svd_a[i] = off;
            off += L->svd_a_bytes;
        }
        for (uint32_t i = 0u; i < 2u; i++) {
            off = q4_img_vtcm_sec_off(off, L->svd_out_bytes, 2048u, guard, base_va);
            L->off_svd_out[i] = off;
            off += L->svd_out_bytes;
        }
        off = q4_img_vtcm_sec_off(off, 2048u, 2048u, guard, base_va);
        L->off_svd_bias = off;
        off += 2048u;
    }

    /* Include trailing guard reservation inside budget check so the final HMX
     * section never runs within 8 KiB of the end of the VTCM allocation. */
    L->hmx_end = off + guard;
    if (L->hmx_end > budget_bytes) {
        memset(L, 0, sizeof(*L));
        return 0;
    }

    L->total_bytes = L->hmx_end;
    if (want_udma && raw_slot_bytes > 0u) {
        size_t r_al = (raw_slot_bytes + 127u) & ~(size_t)127u;
        size_t voff = q4_img_vtcm_align_va(L->hmx_end, 128u, base_va);
        if (voff + 2u * r_al <= budget_bytes) {
            L->off_vbuf[0]     = voff;
            L->off_vbuf[1]     = voff + r_al;
            L->vbuf_slot_bytes = r_al;
            L->total_bytes     = voff + 2u * r_al;
            L->use_udma        = 1;
        }
    }

    L->valid = 1;
    return 1;
}

int q4_img_gemm_plan_vtcm_svd(q4_img_gemm_vtcm_layout_t *L,
                              uintptr_t base_va, size_t budget_bytes,
                              uint32_t k_tile, uint32_t n_m_slots,
                              int is_bf16_hf, size_t raw_slot_bytes, int want_udma,
                              uint32_t svd_rank) {
    return q4_img_gemm_plan_vtcm_k(L, base_va, budget_bytes, k_tile, n_m_slots, 1u,
                                   is_bf16_hf, raw_slot_bytes, want_udma, svd_rank);
}

int q4_img_gemm_plan_vtcm(q4_img_gemm_vtcm_layout_t *L,
                          uintptr_t base_va, size_t budget_bytes,
                          uint32_t k_tile, uint32_t n_m_slots,
                          int is_bf16_hf, size_t raw_slot_bytes, int want_udma) {
    return q4_img_gemm_plan_vtcm_k(L, base_va, budget_bytes, k_tile, n_m_slots, 1u,
                                   is_bf16_hf, raw_slot_bytes, want_udma, 0u);
}

/* Wave v1.5.2 #894 4 MiB VTCM TLB Page-Safe Planner for W8A8 (64x64 U8xS8, 54.8 TOPS):
 *   is_g64_q8 == 0: FP8_E4M3 chained-K (k_tile mult-128, 128..6144, 1 HI+LO drain per kt!)
 *   is_g64_q8 == 1: Q8_G64 TILE32 per-group-64 (k_tile mult-256, 256..1024, ng=k_tile/64) */
int q4_img_gemm_plan_vtcm_w8a8(q4_img_gemm_vtcm_layout_t *L,
                               uintptr_t base_va, size_t budget_bytes,
                               uint32_t k_tile, uint32_t n_m64_slots, uint32_t n_k_tiles,
                               int is_g64_q8, size_t raw_slot_bytes, int want_udma) {
    if (!L) return 0;
    memset(L, 0, sizeof(*L));
    const uint32_t kt_align_mask = is_g64_q8 ? 255u : 127u;
    const uint32_t kt_max_cap    = is_g64_q8 ? 1024u : 6144u;
    if (k_tile == 0u || (k_tile & kt_align_mask) != 0u || k_tile > kt_max_cap ||
        n_m64_slots == 0u || n_m64_slots > Q4_IMG_GEMM_MAX_M_SLOTS ||
        n_k_tiles == 0u || n_k_tiles > Q4_IMG_GEMM_MAX_K_TILES ||
        (size_t)n_m64_slots * (size_t)n_k_tiles > Q4_IMG_GEMM_MAX_ACT_SLOTS) {
        return 0;
    }

    const size_t   guard = Q4_IMG_VTCM_HMX_GUARD_BYTES;
    const uint32_t ng    = k_tile >> 6;

    L->n_m_slots = n_m64_slots;
    L->n_k_tiles = n_k_tiles;
    L->k_tile    = k_tile;
    L->act_slot_bytes = (size_t)k_tile * 64u;
    if (is_g64_q8) {
        L->wgt_slot_bytes  = (size_t)ng * 4096u;
        L->out_slot_bytes  = (size_t)n_m64_slots * (size_t)ng * 8192u;
        L->bias_slot_bytes = ((size_t)ng * 1024u + 2047u) & ~(size_t)2047u;
    } else {
        L->wgt_slot_bytes  = (size_t)k_tile * 64u;
        L->out_slot_bytes  = (size_t)n_m64_slots * 8192u;
        L->bias_slot_bytes = 2048u;
    }

    /* #894 4 MiB TLB guard: no single HMX operand (+8 KiB tail guard) may exceed one 4 MiB page */
    if (L->act_slot_bytes  + guard > Q4_IMG_VTCM_PAGE_BYTES ||
        L->wgt_slot_bytes  + guard > Q4_IMG_VTCM_PAGE_BYTES ||
        L->out_slot_bytes  + guard > Q4_IMG_VTCM_PAGE_BYTES ||
        L->bias_slot_bytes + guard > Q4_IMG_VTCM_PAGE_BYTES) {
        memset(L, 0, sizeof(*L));
        return 0;
    }

    size_t off = 0u;
    const uint32_t n_act = n_m64_slots * n_k_tiles;
    for (uint32_t i = 0u; i < n_act; i++) {
        off = q4_img_vtcm_sec_off(off, L->act_slot_bytes, 4096u, guard, base_va);
        L->off_act[i] = off;
        off += L->act_slot_bytes;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        off = q4_img_vtcm_sec_off(off, L->wgt_slot_bytes, 4096u, guard, base_va);
        L->off_wgt[i] = off;
        off += L->wgt_slot_bytes;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        off = q4_img_vtcm_sec_off(off, L->out_slot_bytes, 2048u, guard, base_va);
        L->off_out[i] = off;
        off += L->out_slot_bytes;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        off = q4_img_vtcm_sec_off(off, L->bias_slot_bytes, 2048u, guard, base_va);
        L->off_bias[i] = off;
        off += L->bias_slot_bytes;
    }

    L->hmx_end = off + guard;
    if (L->hmx_end > budget_bytes) {
        memset(L, 0, sizeof(*L));
        return 0;
    }

    L->total_bytes = L->hmx_end;
    if (want_udma && raw_slot_bytes > 0u) {
        size_t r_al = (raw_slot_bytes + 127u) & ~(size_t)127u;
        size_t voff = q4_img_vtcm_align_va(L->hmx_end, 128u, base_va);
        if (voff + 2u * r_al <= budget_bytes) {
            L->off_vbuf[0]     = voff;
            L->off_vbuf[1]     = voff + r_al;
            L->vbuf_slot_bytes = r_al;
            L->total_bytes     = voff + 2u * r_al;
            L->use_udma        = 1;
        }
    }

    L->valid = 1;
    return 1;
}

/* Dynamic VTCM-Tier Cost-Model Optimal #894 W8A8 Planner (v85 12 MiB / v81 8 MiB / v79 4 MiB):
 * Scales M-slot residency (up to 48x64 = 3,072 tokens/batch), k_tile (up to 6,144), and uDMA
 * ping-pong burst depth (up to 8x blk64 / 2 MiB slot on 12 MiB VTCM) with strict 4 MiB TLB
 * page safety across all 3 pages and exact fallback on 8 MiB / 4 MiB / 1 MiB. */
int q4_img_gemm_select_fp8_w8a8_plan(q4_img_gemm_vtcm_layout_t *vlay,
                                     uintptr_t base_va, size_t budget_bytes,
                                     uint32_t M, uint32_t max_n_blk64, uint32_t K,
                                     int want_udma, int any_va40, int any_unaligned128,
                                     int any_swiglu, uint32_t *out_chkb,
                                     size_t *out_vbuf_blk64_bytes) {
    if (!vlay || M == 0u || max_n_blk64 == 0u || K == 0u || (K & 127u) != 0u) return 0;
    q4_img_gemm_vtcm_layout_t *cand =
        (q4_img_gemm_vtcm_layout_t *)img_alloc_aligned(64u, sizeof(*cand));
    if (!cand) return 0;

    const uint32_t tier      = q4_img_vtcm_tier(budget_bytes);
    const uint32_t max_b_cap = (tier >= Q4_IMG_VTCM_TIER_12M) ? 8u
                             : ((tier >= Q4_IMG_VTCM_TIER_8M) ? 4u : 2u);
    const size_t   vbuf_cap  = (tier >= Q4_IMG_VTCM_TIER_12M) ? (2u * 1024u * 1024u)
                             : ((tier >= Q4_IMG_VTCM_TIER_8M) ? (1u * 1024u * 1024u)
                                                              : (512u * 1024u));
    const uint32_t m64_tiles = (M + 63u) >> 6;
    static const uint32_t kt_cands[14] = {
        6144u, 5120u, 4608u, 4096u, 3840u, 3584u, 3072u,
        2560u, 2048u, 1536u, 1024u, 512u, 256u, 128u
    };
    static const uint32_t nm_cands[14] = {
        48u, 36u, 32u, 24u, 20u, 16u, 12u, 10u, 8u, 6u, 4u, 3u, 2u, 1u
    };

    int      planned       = 0;
    uint32_t best_dma      = 0xFFFFFFFFu;
    uint32_t best_mb       = 0xFFFFFFFFu;
    uint32_t best_ovl      = 0xFFFFFFFFu;
    uint32_t best_nkt      = 0xFFFFFFFFu;
    uint32_t best_kpass    = 0xFFFFFFFFu;
    uint32_t best_chkb     = 0u;
    size_t   best_vbuf_b64 = (size_t)64u * (size_t)K;
    uint32_t prev_kt       = 0u;

    for (int ki = 0; ki < 14; ki++) {
        uint32_t kt = kt_cands[ki];
        if (kt > K) kt = K;
        if ((kt & 127u) != 0u || kt == prev_kt) continue;
        prev_kt = kt;

        const uint32_t n_kt_full = (K + kt - 1u) / kt;
        const uint32_t n_kt_hi   = (n_kt_full <= Q4_IMG_GEMM_MAX_K_TILES)
                                 ? n_kt_full : Q4_IMG_GEMM_MAX_K_TILES;
        const uint32_t nkt_opts[2] = { n_kt_hi, 1u };
        const int      n_nkt_opts  = (n_kt_hi > 1u) ? 2 : 1;

        for (int nki = 0; nki < n_nkt_opts; nki++) {
            const uint32_t n_kt       = nkt_opts[nki];
            const uint32_t n_k_passes = (n_kt_full + n_kt - 1u) / n_kt;
            if (any_swiglu && n_k_passes > 1u) continue;
            const uint32_t k_pass_span_c = ((uint64_t)n_kt * (uint64_t)kt < (uint64_t)K)
                                         ? (n_kt * kt) : K;
            const size_t   vbuf_blk64_c  = (size_t)64u * (size_t)k_pass_span_c;

            uint32_t prev_nm = 0u;
            for (int nmi = 0; nmi < 14; nmi++) {
                uint32_t nm = nm_cands[nmi];
                if (nm > m64_tiles) nm = m64_tiles;
                if (nm == 0u || nm == prev_nm) continue;
                prev_nm = nm;
                if ((size_t)nm * (size_t)n_kt > Q4_IMG_GEMM_MAX_ACT_SLOTS) continue;

                const uint32_t n_m_batches = (m64_tiles + nm - 1u) / nm;
                const uint32_t dma_mult    = n_m_batches;
                if (planned) {
                    if (dma_mult > best_dma) continue;
                    if (dma_mult == best_dma && n_m_batches > best_mb) continue;
                    if (dma_mult == best_dma && n_m_batches == best_mb && best_ovl == 0u) {
                        if (n_kt_full > best_nkt) continue;
                        if (n_kt_full == best_nkt && n_k_passes > best_kpass) continue;
                    }
                }

                uint32_t max_b = 1u;
                if (want_udma) {
                    max_b = (max_n_blk64 < max_b_cap) ? max_n_blk64 : max_b_cap;
                    while (max_b > 1u && (size_t)max_b * vbuf_blk64_c > vbuf_cap) max_b--;
                }
                for (uint32_t try_b = max_b; try_b >= 1u; try_b--) {
                    size_t raw_slot = want_udma ? ((size_t)try_b * vbuf_blk64_c) : 0u;
                    if (!q4_img_gemm_plan_vtcm_w8a8(cand, base_va, budget_bytes, kt, nm, n_kt,
                                                    0, raw_slot, want_udma)) {
                        if (!want_udma) break;
                        continue;
                    }
                    if (any_va40 && !cand->use_udma) {
                        if (!want_udma) break;
                        continue;
                    }
                    if (any_unaligned128 && !cand->use_udma) {
                        if (!want_udma) break;
                        continue;
                    }
                    if (want_udma && !cand->use_udma && try_b > 1u) continue;
                    uint32_t chkb = cand->use_udma
                                  ? (uint32_t)(cand->vbuf_slot_bytes / vbuf_blk64_c) : max_n_blk64;
                    if (cand->use_udma && chkb == 0u) {
                        if (!want_udma) break;
                        continue;
                    }
                    const uint32_t ovl_pen =
                        (cand->use_udma && chkb < 2u && max_n_blk64 >= 2u && n_kt == 1u) ? 1u : 0u;
                    int better = 0;
                    if (!planned) better = 1;
                    else if (dma_mult < best_dma) better = 1;
                    else if (dma_mult == best_dma && n_m_batches < best_mb) better = 1;
                    else if (dma_mult == best_dma && n_m_batches == best_mb &&
                             ovl_pen < best_ovl) better = 1;
                    else if (dma_mult == best_dma && n_m_batches == best_mb &&
                             ovl_pen == best_ovl && n_kt_full < best_nkt) better = 1;
                    else if (dma_mult == best_dma && n_m_batches == best_mb &&
                             ovl_pen == best_ovl && n_kt_full == best_nkt &&
                             n_k_passes < best_kpass) better = 1;
                    else if (dma_mult == best_dma && n_m_batches == best_mb &&
                             ovl_pen == best_ovl && n_kt_full == best_nkt &&
                             n_k_passes == best_kpass && chkb > best_chkb) better = 1;
                    if (better) {
                        *vlay         = *cand;
                        planned       = 1;
                        best_dma      = dma_mult;
                        best_mb       = n_m_batches;
                        best_ovl      = ovl_pen;
                        best_nkt      = n_kt_full;
                        best_kpass    = n_k_passes;
                        best_chkb     = chkb;
                        best_vbuf_b64 = vbuf_blk64_c;
                    }
                    break;
                }
            }
        }
    }
    free(cand);
    if (!planned) {
        memset(vlay, 0, sizeof(*vlay));
        return 0;
    }
    if (out_chkb)             *out_chkb             = best_chkb;
    if (out_vbuf_blk64_bytes) *out_vbuf_blk64_bytes = best_vbuf_b64;
    return 1;
}

/* Exact 256-byte vlut32 table mapping 7-bit E4M3FN magnitude [0..127] -> round(v * 127 / 448),
 * with byte duplication [t_m, t_m] for Hexagon HVX vlut32 even/odd banks (127=NaN -> 0). */
static const uint8_t g_fp8_to_s8_vlut[256] __attribute__((aligned(128))) = {
      0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,
      0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,
      0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,
      0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,
      0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,
      0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,
      0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,
      0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  1u,  1u,
      1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,
      1u,  1u,  1u,  1u,  1u,  1u,  2u,  2u,  2u,  2u,  2u,  2u,  2u,  2u,  2u,  2u,
      2u,  2u,  3u,  3u,  3u,  3u,  3u,  3u,  3u,  3u,  4u,  4u,  4u,  4u,  4u,  4u,
      5u,  5u,  5u,  5u,  6u,  6u,  6u,  6u,  7u,  7u,  7u,  7u,  8u,  8u,  9u,  9u,
      9u,  9u, 10u, 10u, 11u, 11u, 12u, 12u, 14u, 14u, 15u, 15u, 16u, 16u, 17u, 17u,
     18u, 18u, 20u, 20u, 23u, 23u, 25u, 25u, 27u, 27u, 29u, 29u, 32u, 32u, 34u, 34u,
     36u, 36u, 41u, 41u, 45u, 45u, 50u, 50u, 54u, 54u, 59u, 59u, 64u, 64u, 68u, 68u,
     73u, 73u, 82u, 82u, 91u, 91u,100u,100u,109u,109u,118u,118u,127u,127u,  0u,  0u
};

void q4_img_fp8_s8_lut_ptr(const uint8_t **out_lut_256b) {
    if (out_lut_256b) *out_lut_256b = g_fp8_to_s8_vlut;
}

/* =========================================================================
 * 2. FWHT-64 Activation Rotation (HVX + Exact C Reference)
 * ========================================================================= */

static inline uint64_t img_splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void img_fwht64_build_signs(uint32_t seed, float signs_64[64]) {
    if (seed == Q4_FWHT_SEED_CANONICAL) {
        for (uint32_t i = 0u; i < 64u; i++) {
            signs_64[i] = ((Q4_FWHT_SIGN_LO >> i) & 1ULL) ? -1.0f : 1.0f;
        }
    } else {
        uint64_t st = (uint64_t)seed;
        for (uint32_t i = 0u; i < 64u; i++) {
            signs_64[i] = (img_splitmix64(&st) & 1ULL) ? -1.0f : 1.0f;
        }
    }
}

static void img_fwht64_build_sign_masks(uint32_t seed, uint32_t masks_64[64]) {
    if (seed == Q4_FWHT_SEED_CANONICAL) {
        for (uint32_t i = 0u; i < 64u; i++) {
            masks_64[i] = ((Q4_FWHT_SIGN_LO >> i) & 1ULL) ? 0x80000000u : 0u;
        }
    } else {
        uint64_t st = (uint64_t)seed;
        for (uint32_t i = 0u; i < 64u; i++) {
            masks_64[i] = (img_splitmix64(&st) & 1ULL) ? 0x80000000u : 0u;
        }
    }
}

static void img_fwht64_row_ref(float *row, uint32_t K, uint32_t seed) {
    float signs[64];
    const int use_signs = (seed != 0u);
    if (use_signs) img_fwht64_build_signs(seed, signs);
    for (uint32_t b = 0u; b < K; b += 64u) {
        float *p = row + b;
        if (use_signs) {
            for (uint32_t i = 0u; i < 64u; i++) p[i] *= signs[i];
        }
        for (uint32_t len = 1u; len < 64u; len <<= 1) {
            for (uint32_t i = 0u; i < 64u; i += (len << 1)) {
                for (uint32_t j = 0u; j < len; j++) {
                    float a = p[i + j];
                    float c = p[i + j + len];
                    p[i + j]       = a + c;
                    p[i + j + len] = a - c;
                }
            }
        }
        for (uint32_t i = 0u; i < 64u; i++) p[i] *= 0.125f;
    }
}

typedef struct {
    const float *x_in;
    float       *x_rot;
    uint32_t     M;
    uint32_t     K;
    uint32_t     seed;
    int          use_ref;
    uint32_t     sign_masks[64] __attribute__((aligned(128)));
} img_fwht_job_t;

static void img_fwht_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_fwht_job_t *j = (const img_fwht_job_t *)arg;
#ifdef __hexagon__
    const uint32_t *sm_ptr = (!j->use_ref && j->seed != 0u) ? j->sign_masks : NULL;
#endif
    for (uint32_t m = wid; m < j->M; m += nw) {
        const float *src = j->x_in  + (size_t)m * j->K;
        float       *dst = j->x_rot + (size_t)m * j->K;
#ifdef __hexagon__
        if (!j->use_ref && (j->K & 63u) == 0u && (((uintptr_t)dst) & 127u) == 0u) {
            q4_img_hvx_fwht64_sign_f32_v81(dst, src, sm_ptr, j->K >> 6);
            continue;
        }
#endif
        memcpy(dst, src, (size_t)j->K * sizeof(float));
        img_fwht64_row_ref(dst, j->K, j->seed);
    }
}

/* =========================================================================
 * 3. Unified 32-bit / 40-bit dma40 Weight Reader & Exact C Reference GEMM
 * ========================================================================= */

static int img_read_va40_to_ddr(q4_img_session_t *sess, uint64_t src_va64,
                                void *dst_ddr, size_t bytes) {
    if (bytes == 0u) return Q4_OK;
#if defined(__hexagon__) && (!defined(__HEXAGON_ARCH__) || (__HEXAGON_ARCH__ >= 81))
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_img_session_dma(sess);
    if (!vtcm || !vtcm->overlay_base || !dma || !dma->udma_enabled) {
        return Q4_ERR_DMA_FAULT;
    }
    uint8_t *v_stage = vtcm->overlay_base;
    size_t   v_cap   = vtcm->overlay_bytes & ~(size_t)127u;
    if (v_cap < 4096u) return Q4_ERR_OOM_VTCM;
    if (v_cap > 256u * 1024u) v_cap = 256u * 1024u;
    uint8_t *ddr_b = (uint8_t *)img_alloc_aligned(128u, v_cap);
    if (!ddr_b) return Q4_ERR_INTERNAL;

    uint8_t *out = (uint8_t *)dst_ddr;
    uint64_t cur = src_va64;
    size_t   rem = bytes;
    while (rem > 0u) {
        uint32_t lead = (uint32_t)(cur & 127ULL);
        uint64_t cur_a = cur - (uint64_t)lead;
        size_t   max_c = v_cap - 128u;
        size_t   chunk = (rem > max_c) ? max_c : rem;
        uint32_t n_dma = (uint32_t)(((size_t)lead + chunk + 127u) & ~(size_t)127u);
        int rc = q4_dma_copy_async_1d_va64(dma, 0u, v_stage, cur_a, n_dma, 1);
        if (rc != Q4_OK) { free(ddr_b); return Q4_ERR_DMA_FAULT; }
        (void)q4_dma_wait_all(dma);
        /* 128B HVX copy VTCM -> DDR (ZERO scalar VTCM reads!) */
        q4_hvx_copy_vecs_v81(ddr_b, v_stage, n_dma >> 7);
        memcpy(out, ddr_b + lead, chunk);
        out += chunk;
        cur += (uint64_t)chunk;
        rem -= chunk;
    }
    free(ddr_b);
    return Q4_OK;
#else
    (void)sess; (void)src_va64; (void)dst_ddr;
    return Q4_ERR_DMA_FAULT;
#endif
}

static void img_dequant_tile32_row(uint16_t qtype, int8_t scale_exp_bias,
                                   const uint8_t *tile, uint32_t r,
                                   uint32_t K, float *out) {
    const uint32_t ng     = K >> 6;
    const float    inv_sh = img_exp2_neg_bias(scale_exp_bias);
    if (qtype == Q4_QT_HVX_Q8_G64) {
        const int8_t  *qr = (const int8_t *)(tile + (size_t)r * K);
        const uint8_t *sr = tile + (size_t)32u * K + (size_t)r * ng * 2u;
        for (uint32_t g = 0u; g < ng; g++) {
            float s = q4_f16_to_f32_bits(img_rd_u16(sr + 2u * g)) * inv_sh;
            for (uint32_t i = 0u; i < 64u; i++) out[g * 64u + i] = (float)qr[g * 64u + i] * s;
        }
    } else if (qtype == Q4_QT_HVX_W4_G64) {
        const uint8_t *qr = tile + (size_t)r * (K >> 1);
        const uint8_t *sr = tile + (size_t)16u * K + (size_t)r * ng * 2u;
        for (uint32_t c = 0u; c < K; c += 256u) {
            const uint8_t *blk = qr + (c >> 1);
            uint32_t g0 = c >> 6;
            float s0 = q4_f16_to_f32_bits(img_rd_u16(sr + 2u * (g0 + 0u))) * inv_sh;
            float s1 = q4_f16_to_f32_bits(img_rd_u16(sr + 2u * (g0 + 1u))) * inv_sh;
            float s2 = q4_f16_to_f32_bits(img_rd_u16(sr + 2u * (g0 + 2u))) * inv_sh;
            float s3 = q4_f16_to_f32_bits(img_rd_u16(sr + 2u * (g0 + 3u))) * inv_sh;
            for (uint32_t i = 0u; i < 64u; i++) {
                uint8_t b0 = blk[i], b1 = blk[i + 64u];
                out[c + i]        = s0 * (float)(2 * (int)(b0 & 0x0Fu) - 15);
                out[c + 64u + i]  = s1 * (float)(2 * (int)(b1 & 0x0Fu) - 15);
                out[c + 128u + i] = s2 * (float)(2 * (int)(b0 >> 4)    - 15);
                out[c + 192u + i] = s3 * (float)(2 * (int)(b1 >> 4)    - 15);
            }
        }
    } else if (qtype == Q4_QT_HVX_W6_G64) {
        const uint8_t *l4 = tile + (size_t)r * (K >> 1);
        const uint8_t *h2 = tile + (size_t)16u * K + (size_t)r * (K >> 2);
        const uint8_t *sr = tile + (size_t)24u * K + (size_t)r * ng * 2u;
        for (uint32_t c = 0u; c < K; c += 512u) {
            const uint8_t *bh = h2 + (c >> 2);
            for (uint32_t seg = 0u; seg < 4u; seg++) {
                const uint8_t *bl = l4 + ((c + (seg & 2u) * 128u) >> 1);
                uint32_t nsh = (seg & 1u) * 4u;
                uint32_t hsh = seg * 2u;
                uint32_t g0  = (c >> 6) + seg * 2u;
                float sa = q4_f16_to_f32_bits(img_rd_u16(sr + 2u * (g0 + 0u))) * inv_sh;
                float sb = q4_f16_to_f32_bits(img_rd_u16(sr + 2u * (g0 + 1u))) * inv_sh;
                for (uint32_t i = 0u; i < 64u; i++) {
                    int qa = ((bl[i]       >> nsh) & 0x0F) | (((bh[i]       >> hsh) & 3) << 4);
                    int qb = ((bl[i + 64u] >> nsh) & 0x0F) | (((bh[i + 64u] >> hsh) & 3) << 4);
                    out[c + seg * 128u + i]       = sa * (float)(2 * qa - 63);
                    out[c + seg * 128u + 64u + i] = sb * (float)(2 * qb - 63);
                }
            }
        }
    }
}

typedef struct {
    const float *x_in;
    float       *x_out;
    uint32_t     n_elems;
    float        alpha;
    int          use_ref;
} img_prescale_job_t;

static void img_prescale_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_prescale_job_t *j = (const img_prescale_job_t *)arg;
    uint32_t chunk = ((j->n_elems + nw - 1u) / nw + 31u) & ~31u;
    uint32_t i0 = wid * chunk;
    if (i0 >= j->n_elems) return;
    uint32_t i1 = (i0 + chunk < j->n_elems) ? (i0 + chunk) : j->n_elems;
#ifdef __hexagon__
    uint32_t n  = i1 - i0;
    if (!j->use_ref && (n & 31u) == 0u) {
        q4_hvx_vec_scale_copy_f32_v81(j->x_out + i0, j->x_in + i0, j->alpha, n);
        return;
    }
#endif
    const float a = j->alpha;
    for (uint32_t i = i0; i < i1; i++) j->x_out[i] = j->x_in[i] * a;
}

static inline float img_gelu_approx_f32_scalar(float x) {
    const float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x3)));
}

typedef struct {
    float       *Y;
    float       *Y_split[3];
    uint32_t     y_split_stride;
    uint32_t     M;
    uint32_t     N;
    uint32_t     y_stride;
    int          use_ref;
} img_gelu_post_job_t;

typedef struct {
    q4_img_session_t *sess;
    const float      *X;
    const uint8_t    *W_ddr;
    const float      *fp8_scales;
    float            *Y;
    float            *Y_split[3];
    uint32_t          y_split_stride;
    uint32_t          M;
    uint32_t          N_start;
    uint32_t          N_cnt;
    uint32_t          K;
    uint32_t          y_stride;
    uint16_t          qtype;
    uint8_t           layout_mode;
    uint32_t          scale_group;
    int8_t            scale_exp_bias;
    float             epilogue_mul;
    size_t            tbytes;
    int               accum;
    int               use_ref;
    int               swiglu_inplace;
    int               gelu_approx;
    const float      *bias;
} img_gemm_ref_job_t;

static void img_gemm_ref_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_gemm_ref_job_t *j = (const img_gemm_ref_job_t *)arg;
    const uint32_t K = j->K;
    const float inv_sh = img_exp2_neg_bias(j->scale_exp_bias) * j->epilogue_mul;
    float *w_row = (float *)q4_img_session_worker_scr(j->sess, wid);
    float *w_alloc = NULL;
    if (!w_row || q4_img_session_worker_scr_bytes(j->sess) < (size_t)K * sizeof(float)) {
        w_alloc = (float *)img_alloc_aligned(128u, (size_t)K * sizeof(float));
        w_row = w_alloc;
    }
    if (!w_row) return;

    for (uint32_t ri = wid; ri < j->N_cnt; ri += nw) {
        const uint32_t n = j->N_start + ri;
        const float *wp = w_row;
        if (j->qtype == Q4_QT_F32) {
            const float *src = (const float *)(j->W_ddr + (size_t)ri * K * 4u);
            if (inv_sh == 1.0f && (((uintptr_t)src) & 127u) == 0u) {
                wp = src;
            } else {
                for (uint32_t k = 0u; k < K; k++) w_row[k] = src[k] * inv_sh;
            }
        } else if (j->qtype == Q4_QT_BF16) {
            const uint16_t *src = (const uint16_t *)(j->W_ddr + (size_t)ri * K * 2u);
#ifdef __hexagon__
            if (!j->use_ref && inv_sh == 1.0f && (K & 255u) == 0u && (((uintptr_t)src) & 127u) == 0u) {
                for (uint32_t c = 0u; c < K; c += 256u) {
                    q4_hvx_bf16_to_f32_256_v81(src + c, w_row + c);
                }
            } else
#endif
            {
                for (uint32_t k = 0u; k < K; k++) w_row[k] = q4_bf16_to_f32_bits(src[k]) * inv_sh;
            }
        } else if (j->qtype == Q4_IMG_QT_FP8_E4M3) {
            const uint8_t *src = j->W_ddr + (size_t)ri * K;
            if (j->scale_group == 64u) {
                const uint32_t ng = K >> 6;
                const float *sr = j->fp8_scales + (size_t)ri * ng;
                for (uint32_t g = 0u; g < ng; g++) {
                    const float raw_s = sr[g];
                    float s = (isfinite(raw_s) && isfinite(inv_sh)) ? (raw_s * inv_sh) : 0.0f;
                    if (!isfinite(s) || !isfinite(s * 448.0f)) s = 0.0f;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        w_row[g * 64u + i] = img_fp8_e4m3_to_f32(src[g * 64u + i]) * s;
                    }
                }
            } else {
                const float raw_s = j->fp8_scales[ri];
                float s = (isfinite(raw_s) && isfinite(inv_sh)) ? (raw_s * inv_sh) : 0.0f;
                if (!isfinite(s) || !isfinite(s * 448.0f)) s = 0.0f;
                for (uint32_t k = 0u; k < K; k++) w_row[k] = img_fp8_e4m3_to_f32(src[k]) * s;
            }
        } else if (j->qtype == Q4_QT_HVX_Q8_G64 && j->layout_mode == Q4_LAYOUT_ROW_MAJOR) {
            const int8_t *src = (const int8_t *)(j->W_ddr + (size_t)ri * K);
            const float raw_s = j->fp8_scales[ri];
            float s = (isfinite(raw_s) && isfinite(inv_sh)) ? (raw_s * inv_sh) : 0.0f;
            if (!isfinite(s) || !isfinite(s * 127.0f)) s = 0.0f;
            for (uint32_t k = 0u; k < K; k++) w_row[k] = (float)src[k] * s;
        } else {
            const uint32_t t_idx = ri >> 5;
            const uint32_t r_in  = ri & 31u;
            img_dequant_tile32_row(j->qtype, j->scale_exp_bias,
                                   j->W_ddr + (size_t)t_idx * j->tbytes,
                                   r_in, K, w_row);
            if (j->epilogue_mul != 1.0f) {
                for (uint32_t k = 0u; k < K; k++) w_row[k] *= j->epilogue_mul;
            }
        }

        for (uint32_t m = 0u; m < j->M; m++) {
            const float *xm = j->X + (size_t)m * K;
            float dot = 0.0f;
#ifdef __hexagon__
            if (!j->use_ref && (K & 31u) == 0u && (((uintptr_t)xm | (uintptr_t)wp) & 127u) == 0u) {
                dot = q4_hvx_dot_f32_f32_v81(wp, xm, K);
            } else
#endif
            {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                uint32_t k = 0u;
                for (; k + 4u <= K; k += 4u) {
                    s0 += wp[k + 0u] * xm[k + 0u];
                    s1 += wp[k + 1u] * xm[k + 1u];
                    s2 += wp[k + 2u] * xm[k + 2u];
                    s3 += wp[k + 3u] * xm[k + 3u];
                }
                dot = (s0 + s1) + (s2 + s3);
                for (; k < K; k++) dot += wp[k] * xm[k];
            }
            float *dst_p;
            if (j->y_split_stride > 0u) {
                uint32_t seg = n / j->y_split_stride;
                uint32_t col = n - seg * j->y_split_stride;
                dst_p = &j->Y_split[seg][(size_t)m * j->y_split_stride + col];
            } else {
                dst_p = &j->Y[(size_t)m * j->y_stride + n];
            }
            if (j->swiglu_inplace) {
                float val = dot + (j->bias ? j->bias[n] : 0.0f);
                float gv  = *dst_p;
                *dst_p = (gv / (1.0f + expf(-gv))) * val;
            } else if (j->gelu_approx) {
                float val = dot + (j->bias ? j->bias[n] : 0.0f) + (j->accum ? *dst_p : 0.0f);
                *dst_p = img_gelu_approx_f32_scalar(val);
            } else if (j->accum) {
                *dst_p += dot;
            } else {
                *dst_p  = dot;
            }
        }
    }
    free(w_alloc);
}

static int img_gemm_rows_ref(q4_img_session_t *sess, const q4_img_weight_ref_t *w,
                             const float *X, float *Y, float *const y_split[3],
                             uint32_t y_split_stride, uint32_t M, uint32_t y_stride,
                             uint32_t row_start, uint32_t row_cnt, int accum, int use_ref,
                             float epilogue_mul, int swiglu_inplace, int gelu_approx,
                             const float *bias, uint64_t override_scales_va64) {
    if (row_cnt == 0u) return Q4_OK;
    const uint32_t K = w->k_cols;
    const uint32_t N = w->n_rows;
    size_t tbytes = 0u;
    size_t row_bytes = 0u;
    uint64_t byte_off = 0ULL;
    size_t need_bytes = 0u;
    uint64_t sc_va64 = 0ULL;
    size_t sc_bytes = 0u;

    if (w->qtype == Q4_QT_F32) {
        row_bytes  = (size_t)K * 4u;
        byte_off   = (uint64_t)row_start * row_bytes;
        need_bytes = (size_t)row_cnt * row_bytes;
    } else if (w->qtype == Q4_QT_BF16) {
        row_bytes  = (size_t)K * 2u;
        byte_off   = (uint64_t)row_start * row_bytes;
        need_bytes = (size_t)row_cnt * row_bytes;
    } else if (w->qtype == Q4_IMG_QT_FP8_E4M3 ||
               (w->qtype == Q4_QT_HVX_Q8_G64 && w->layout_mode == Q4_LAYOUT_ROW_MAJOR)) {
        const uint32_t sg = (w->qtype == Q4_IMG_QT_FP8_E4M3) ? w->scale_group : 0u;
        if (sg != 0u && (sg != 64u || (K & 63u) != 0u)) {
            return Q4_ERR_INVALID_ARG;
        }
        row_bytes  = (size_t)K;
        byte_off   = (uint64_t)row_start * row_bytes;
        need_bytes = (size_t)row_cnt * row_bytes;
        uint32_t s_per_row = (sg == 64u) ? (K >> 6) : 1u;
        uint64_t base_sc_va = (override_scales_va64 != 0ULL)
                            ? override_scales_va64
                            : (w->base_va64 + (((uint64_t)N * (uint64_t)K + 127ULL) & ~127ULL));
        sc_va64  = base_sc_va + (uint64_t)row_start * (uint64_t)s_per_row * 4ULL;
        sc_bytes = (size_t)row_cnt * (size_t)s_per_row * 4u;
    } else {
        tbytes = img_tile32_bytes(w->qtype, K);
        if (tbytes == 0u || (row_start & 31u) != 0u) return Q4_ERR_INVALID_ARG;
        uint32_t n_tiles = (row_cnt + 31u) >> 5;
        byte_off   = (uint64_t)(row_start >> 5) * tbytes;
        need_bytes = (size_t)n_tiles * tbytes;
    }

    uint8_t *w_alloc = NULL;
    float   *sc_alloc = NULL;
    const uint8_t *w_ptr  = NULL;
    const float   *sc_ptr = NULL;
    if (w->is_va40) {
        w_alloc = (uint8_t *)img_alloc_aligned(128u, need_bytes);
        if (!w_alloc) return Q4_ERR_INTERNAL;
        int rc = img_read_va40_to_ddr(sess, w->base_va64 + byte_off, w_alloc, need_bytes);
        if (rc != Q4_OK) { free(w_alloc); return rc; }
        w_ptr = w_alloc;
        if (sc_bytes > 0u) {
            sc_alloc = (float *)img_alloc_aligned(128u, sc_bytes);
            if (!sc_alloc) { free(w_alloc); return Q4_ERR_INTERNAL; }
            rc = img_read_va40_to_ddr(sess, sc_va64, sc_alloc, sc_bytes);
            if (rc != Q4_OK) { free(sc_alloc); free(w_alloc); return rc; }
            sc_ptr = sc_alloc;
        }
    } else {
        w_ptr = (const uint8_t *)(uintptr_t)(w->base_va64 + byte_off);
        if (sc_bytes > 0u) sc_ptr = (const float *)(uintptr_t)sc_va64;
    }

    img_gemm_ref_job_t j;
    j.sess           = sess;
    j.X              = X;
    j.W_ddr          = w_ptr;
    j.fp8_scales     = sc_ptr;
    j.Y              = Y;
    j.Y_split[0]     = y_split ? y_split[0] : NULL;
    j.Y_split[1]     = y_split ? y_split[1] : NULL;
    j.Y_split[2]     = y_split ? y_split[2] : NULL;
    j.y_split_stride = y_split_stride;
    j.M              = M;
    j.N_start        = row_start;
    j.N_cnt          = row_cnt;
    j.K              = K;
    j.y_stride       = y_stride;
    j.qtype          = w->qtype;
    j.layout_mode    = w->layout_mode;
    j.scale_group    = w->scale_group;
    j.scale_exp_bias = w->scale_exp_bias;
    j.epilogue_mul   = epilogue_mul;
    j.tbytes         = tbytes;
    j.accum          = accum;
    j.use_ref        = use_ref;
    j.swiglu_inplace = swiglu_inplace;
    j.gelu_approx    = gelu_approx;
    j.bias           = bias;
    q4_img_pool_dispatch(sess, img_gemm_ref_worker, &j);
    free(sc_alloc);
    free(w_alloc);
    return Q4_OK;
}

/* Exact FP32 SVD low-rank branch for REF_C and N % 64 tail rows:
 * Y[0..M-1, row_start..row_start+row_cnt-1] += epilogue_mul * (X @ B^T) @ A_rows^T */
static int img_svd_add_rows_ref(const float *X, const uint16_t *A, const uint16_t *B,
                                float *Y, float *const y_split[3], uint32_t y_split_stride,
                                uint32_t M, uint32_t K, uint32_t y_stride,
                                uint32_t row_start, uint32_t row_cnt,
                                uint32_t r, uint16_t svd_qtype, float epilogue_mul) {
    if (row_cnt == 0u || r == 0u) return Q4_OK;
    float *Z     = (float *)img_alloc_aligned(128u, (size_t)M * r * sizeof(float));
    float *b_row = (float *)img_alloc_aligned(128u, (size_t)K * sizeof(float));
    float *a_row = (float *)img_alloc_aligned(128u, (size_t)r * sizeof(float));
    if (!Z || !b_row || !a_row) { free(Z); free(b_row); free(a_row); return Q4_ERR_INTERNAL; }

    for (uint32_t ri = 0u; ri < r; ri++) {
        const uint16_t *bs = B + (size_t)ri * K;
        if (svd_qtype == Q4_QT_BF16) {
            for (uint32_t k = 0u; k < K; k++) b_row[k] = q4_bf16_to_f32_bits(bs[k]);
        } else {
            for (uint32_t k = 0u; k < K; k++) b_row[k] = q4_f16_to_f32_bits(bs[k]);
        }
        for (uint32_t m = 0u; m < M; m++) {
            const float *xm = X + (size_t)m * K;
            float acc = 0.0f;
#ifdef __hexagon__
            if ((K & 31u) == 0u && (((uintptr_t)xm) & 127u) == 0u) {
                acc = q4_hvx_dot_f32_f32_v81(b_row, xm, K);
            } else
#endif
            {
                for (uint32_t k = 0u; k < K; k++) acc += xm[k] * b_row[k];
            }
            Z[(size_t)m * r + ri] = acc;
        }
    }
    for (uint32_t ci = 0u; ci < row_cnt; ci++) {
        uint32_t n = row_start + ci;
        const uint16_t *as = A + (size_t)n * r;
        if (svd_qtype == Q4_QT_BF16) {
            for (uint32_t ri = 0u; ri < r; ri++) a_row[ri] = q4_bf16_to_f32_bits(as[ri]) * epilogue_mul;
        } else {
            for (uint32_t ri = 0u; ri < r; ri++) a_row[ri] = q4_f16_to_f32_bits(as[ri]) * epilogue_mul;
        }
        for (uint32_t m = 0u; m < M; m++) {
            const float *zm = Z + (size_t)m * r;
            float acc = 0.0f;
            for (uint32_t ri = 0u; ri < r; ri++) acc += zm[ri] * a_row[ri];
            if (y_split_stride > 0u) {
                uint32_t seg = n / y_split_stride;
                uint32_t col = n - seg * y_split_stride;
                y_split[seg][(size_t)m * y_split_stride + col] += acc;
            } else {
                Y[(size_t)m * y_stride + n] += acc;
            }
        }
    }
    free(a_row); free(b_row); free(Z);
    return Q4_OK;
}

/* Optional FP32 bias addition Y[m, 0..N-1] += bias[0..N-1] (or split3 segments) */
typedef struct {
    float       *Y;
    float       *Y_split[3];
    uint32_t     y_split_stride;
    const float *bias;
    uint32_t     M;
    uint32_t     N;
    uint32_t     y_stride;
    int          use_ref;
} img_bias_add_job_t;

static void img_bias_add_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_bias_add_job_t *j = (const img_bias_add_job_t *)arg;
    for (uint32_t m = wid; m < j->M; m += nw) {
        if (j->y_split_stride > 0u) {
            const uint32_t seg_n = j->y_split_stride;
            for (uint32_t seg = 0u; seg < 3u; seg++) {
                float       *ym = j->Y_split[seg] + (size_t)m * seg_n;
                const float *bm = j->bias + (size_t)seg * seg_n;
#ifdef __hexagon__
                if (!j->use_ref && (seg_n & 31u) == 0u &&
                    (((uintptr_t)ym | (uintptr_t)bm) & 127u) == 0u) {
                    q4_hvx_vec_add_f32_v81(ym, ym, bm, seg_n);
                    continue;
                }
#endif
                for (uint32_t n = 0u; n < seg_n; n++) ym[n] += bm[n];
            }
            continue;
        }
        float *ym = j->Y + (size_t)m * j->y_stride;
#ifdef __hexagon__
        if (!j->use_ref && (j->N & 31u) == 0u &&
            (((uintptr_t)ym | (uintptr_t)j->bias) & 127u) == 0u) {
            q4_hvx_vec_add_f32_v81(ym, ym, j->bias, j->N);
            continue;
        }
#endif
        for (uint32_t n = 0u; n < j->N; n++) ym[n] += j->bias[n];
    }
}

/* =========================================================================
 * 4. Hexagon v81/v79 W8A16 Deep-HMX GEMM (Q8_G64 / W6_G64 / W4_G64)
 * ========================================================================= */

#ifdef __hexagon__

static inline void img_copy_64b(void *dst, const void *src) {
    uint64_t *d = (uint64_t *)dst;
    const uint64_t *s = (const uint64_t *)src;
    d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
    d[4] = s[4]; d[5] = s[5]; d[6] = s[6]; d[7] = s[7];
}

static inline const uint8_t *img_stage_sr_ddr(uint8_t *sr_ddr, const uint8_t *tile,
                                              size_t sr_off, size_t sr_bytes,
                                              size_t tbytes, int in_vtcm) {
    if (!in_vtcm) return tile + sr_off;
    const size_t rem = sr_bytes & 127u;
    if (rem == 0u && sr_off + sr_bytes <= tbytes) {
        q4_hvx_copy_vecs_v81(sr_ddr, tile + sr_off, (uint32_t)(sr_bytes >> 7));
        return sr_ddr;
    }
    const size_t pad = (rem != 0u) ? (128u - rem) : 0u;
    if (sr_off >= pad && sr_off + sr_bytes <= tbytes) {
        q4_hvx_copy_vecs_v81(sr_ddr, tile + (sr_off - pad), (uint32_t)((sr_bytes + pad) >> 7));
        return sr_ddr + pad;
    }
    q4_hvx_copy_vecs_v81(sr_ddr, tile + sr_off, (uint32_t)((sr_bytes + 127u) >> 7));
    return sr_ddr;
}

static inline void img_fill_i8_bias_ddr(uint32_t *dst_256b, const int32_t *sum_w,
                                        const uint32_t *l1_w, float *sc_eff_32,
                                        const uint8_t *sr_ddr, size_t sr_stride,
                                        uint32_t g_idx, float inv_sh) {
    uint32_t h32[32] __attribute__((aligned(128)));
    const uint8_t *sp = sr_ddr + (size_t)g_idx * 2u;
    for (uint32_t c = 0u; c < 32u; c++) {
        h32[c] = (uint32_t)img_rd_u16(sp + (size_t)c * sr_stride);
    }
    uint32_t inv_sh_bits = 0u;
    memcpy(&inv_sh_bits, &inv_sh, 4u);
    q4_hmx_fill_i8_bias_v81(dst_256b, sum_w, l1_w, sc_eff_32, h32, inv_sh_bits);
}

static const float g_img_ones_64[64] __attribute__((aligned(128))) = {
    1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f, 1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
    1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f, 1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
    1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f, 1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,
    1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f, 1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f,1.0f
};

static inline float img_svd_scale_row_to_f16(const uint16_t *src, uint16_t qtype,
                                             uint16_t *dst_f16, uint32_t len,
                                             float *tmp_f32_128b) {
    if (qtype == Q4_QT_BF16 && (len & 63u) == 0u && (((uintptr_t)src) & 127u) == 0u) {
        return q4_hvx_bf16_row_to_f16_scaled_v81(src, dst_f16, len);
    }
    const uint32_t len64 = (len + 63u) & ~63u;
    if (qtype == Q4_QT_F16 && (len & 63u) == 0u && (((uintptr_t)src) & 127u) == 0u) {
        for (uint32_t c = 0u; c < len; c += 64u) {
            q4_hvx_f16_unscale_64_v81(tmp_f32_128b + c, src + c, g_img_ones_64, 1.0f, 0u);
        }
    } else if (qtype == Q4_QT_BF16) {
        for (uint32_t i = 0u; i < len; i++) tmp_f32_128b[i] = q4_bf16_to_f32_bits(src[i]);
        for (uint32_t i = len; i < len64; i++) tmp_f32_128b[i] = 0.0f;
    } else {
        for (uint32_t i = 0u; i < len; i++) tmp_f32_128b[i] = q4_f16_to_f32_bits(src[i]);
        for (uint32_t i = len; i < len64; i++) tmp_f32_128b[i] = 0.0f;
    }
    return q4_hvx_f32_row_to_f16_scaled_v81(tmp_f32_128b, dst_f16, len64);
}

typedef struct {
    const uint8_t  *act_crot[Q4_IMG_GEMM_MAX_W8_M_SLOTS];
    const uint8_t  *wgt_crot;
    uint8_t        *out_crot;
    const uint32_t *bias_id;
    size_t          wgt_half_bytes;
    uint32_t        n_m;
    uint32_t        n_r32;
    uint32_t        kb;
} img_svd_b_hmx_arg_t;

/* Pure-HMX Thread-9 callback for SVD Z = X @ B^T (ZERO HVX instructions!). */
static __attribute__((noinline)) void img_gemm_svd_b_hmx_cb(void *arg) {
    const img_svd_b_hmx_arg_t *a = (const img_svd_b_hmx_arg_t *)arg;
    for (uint32_t mi = 0u; mi < a->n_m; mi++) {
        uint8_t *oc0 = a->out_crot + (size_t)mi * 4096u;
        Q4_IMG_HMX_GEMM_32XK_HF(a->act_crot[mi], a->wgt_crot, oc0, a->bias_id, a->kb);
        if (a->n_r32 > 1u) {
            Q4_IMG_HMX_GEMM_32XK_HF(a->act_crot[mi], a->wgt_crot + a->wgt_half_bytes,
                                    oc0 + 2048u, a->bias_id, a->kb);
        }
    }
}

typedef struct img_w8a16_pipe_s img_w8a16_pipe_t;
typedef struct {
    const img_w8a16_pipe_t *p;
    uint32_t                hslot;
} img_w8a16_hmx_arg_t;

struct __attribute__((aligned(64))) img_w8a16_pipe_s {
    q4_img_session_t *sess;
    q4_dma_ctx_t     *dma;
    uint64_t          src_va64;
    int               is_va40;
    int               use_udma;
    int               src_in_vtcm;
    uint8_t          *vbuf[2];
    uint8_t          *act_crot[Q4_IMG_GEMM_MAX_W8_M_SLOTS];
    uint8_t          *wgt_crot[2];
    uint8_t          *out_crot[2];
    uint32_t         *bias_buf[2];
    float            *sc_w_eff[3];     /* L1D/L2 DDR [3][ng_tile * 64] (0 scalar VTCM!) */
    float            *sx_rows_base;    /* L1D/L2 DDR [n_m][32][ng_tile] */
    float            *Y_mbase;
    float            *Y_split_mbase[3];
    uint32_t          y_split_stride;
    /* Optional fused SVDQuant low-rank branch (active on final k0 tile; 0 extra DDR trips!) */
    int               svd_active;
    uint32_t          svd_rank;
    uint16_t          svd_qtype;
    float             svd_epilogue_mul;
    const uint16_t   *svd_a_ddr;       /* A [N, r] row-major (F16 or BF16) */
    uint8_t          *svd_z_crot[Q4_IMG_GEMM_MAX_W8_M_SLOTS]; /* resident VTCM Z=X@B^T crotons */
    uint8_t          *svd_a_crot[2];   /* ping-pong VTCM A crotons */
    uint8_t          *svd_out_crot[2]; /* ping-pong VTCM Z@A^T output crotons */
    const uint32_t   *svd_bias_id;     /* VTCM 256B FP16 identity bias */
    size_t            svd_a_half_bytes;/* 32 * r * 2 */
    const float      *svd_sz_rows[Q4_IMG_GEMM_MAX_W8_M_SLOTS]; /* DDR [n_m][32] row scales of Z */
    float            *svd_sa_rows[3];  /* DDR [3][64] row scales of A */
    size_t            tbytes;
    size_t            pair_bytes;
    size_t            out_m_stride_b;
    uint32_t          y_stride;
    uint32_t          k_cols;
    uint32_t          k0;
    uint32_t          ng_tile;
    uint32_t          grp_chunk;       /* 1 (Q8), 4 (W4), 8 (W6) */
    uint32_t          n_pairs;
    uint32_t          chunk_pairs;
    uint32_t          n_chunks;
    uint32_t          n_m;             /* 1 .. Q4_IMG_GEMM_MAX_W8_M_SLOTS */
    uint32_t          mb[Q4_IMG_GEMM_MAX_W8_M_SLOTS];
    uint32_t          acc_flag;
    uint16_t          qtype;
    float             inv_sh;
    int               hmx_err;
    img_w8a16_hmx_arg_t hmx_args[2];
    q4_submk_barrier_t  bar;
};

/* Pure-HMX Thread-9 callback (ZERO HVX instructions!). */
static __attribute__((noinline)) void img_gemm_w8a16_hmx_cb(void *arg) {
    const img_w8a16_hmx_arg_t *ha = (const img_w8a16_hmx_arg_t *)arg;
    const img_w8a16_pipe_t    *p  = ha->p;
    const uint32_t hslot = ha->hslot;
    const uint8_t  *wc = p->wgt_crot[hslot];
    const uint32_t *bc = p->bias_buf[hslot];
    uint8_t        *ob = p->out_crot[hslot];
    for (uint32_t mi = 0u; mi < p->n_m; mi++) {
        q4_hmx_gemm_32x64_g64_dual_v81(p->act_crot[mi], wc,
                                       ob + (size_t)mi * p->out_m_stride_b,
                                       bc, p->ng_tile);
    }
    if (p->svd_active) {
        const uint8_t *ac0 = p->svd_a_crot[hslot];
        const uint8_t *ac1 = ac0 + p->svd_a_half_bytes;
        uint8_t       *sob = p->svd_out_crot[hslot];
        for (uint32_t mi = 0u; mi < p->n_m; mi++) {
            uint8_t *soc = sob + (size_t)mi * 4096u;
            Q4_IMG_HMX_GEMM_32XK_HF(p->svd_z_crot[mi], ac0, soc,         p->svd_bias_id, p->svd_rank);
            Q4_IMG_HMX_GEMM_32XK_HF(p->svd_z_crot[mi], ac1, soc + 2048u, p->svd_bias_id, p->svd_rank);
        }
    }
}

/* Single-dispatch L1D-hot fused quant+pack for all n_m M-slots of W8A16 activations
 * (0 DDR tmp_a_rm round-trip; packs directly into VTCM act_crot[0..n_m-1]!). */
typedef struct {
    q4_img_session_t *sess;
    const float      *X;
    uint8_t          *act_crot[Q4_IMG_GEMM_MAX_W8_M_SLOTS];
    float            *sx_rows_base;
    uint32_t          m_base;
    uint32_t          n_m;
    uint32_t          mb[Q4_IMG_GEMM_MAX_W8_M_SLOTS];
    uint32_t          k_cols;
    uint32_t          k0;
    uint32_t          k_tile;
    uint32_t          ng_tile;
} img_w8a16_act_pack_job_t;

static void img_w8a16_act_pack_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_w8a16_act_pack_job_t *j = (const img_w8a16_act_pack_job_t *)arg;
    const uint32_t n_tasks = j->n_m * 16u;
    const uint32_t kt      = j->k_tile;
    const uint32_t ng      = j->ng_tile;
    uint16_t *pair_u16     = (uint16_t *)q4_img_session_worker_scr(j->sess, wid); /* <= 8 KiB */
    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t mi = tid >> 4;
        const uint32_t rp = tid & 15u;
        const uint32_t m0 = j->m_base + mi * 32u;
        const uint32_t mb = j->mb[mi];
        float *sxm        = j->sx_rows_base + (size_t)mi * 32u * ng;
        for (uint32_t sub = 0u; sub < 2u; sub++) {
            const uint32_t r = rp * 2u + sub;
            uint16_t *dst    = pair_u16 + (size_t)sub * kt;
            float    *sxr    = sxm + (size_t)r * ng;
            const float *src = (r < mb) ? (j->X + (size_t)(m0 + r) * j->k_cols + j->k0) : NULL;
            q4_hmx_quant_act_i8_row_v81(src, ng, dst, sxr);
        }
        q4_hmx_pack_row_32xK_hf_pairs_v81(pair_u16,
                                          j->act_crot[mi] + (size_t)rp * 128u,
                                          kt, 1u);
    }
}

/* Single-dispatch L1D-hot fused FP32->FP16 scale+pack for all (n_kt_pass x n_m) BF16/FP8/SVD
 * activation tiles straight into VTCM act_crot[ki * n_m + mi] (0 DDR tmp_a_rm!). */
typedef struct {
    q4_img_session_t *sess;
    const float      *X;
    uint8_t          *act_crot[Q4_IMG_GEMM_MAX_ACT_SLOTS];
    float            *sx_all; /* [n_kt_pass * n_m * 32] */
    uint32_t          m_base;
    uint32_t          n_m;
    uint32_t          mb[Q4_IMG_GEMM_MAX_M_SLOTS];
    uint32_t          k_cols;
    uint32_t          n_kt_pass;
    uint32_t          k0_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          kt_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          kt_pad64_arr[Q4_IMG_GEMM_MAX_K_TILES];
    int               prescale_1_16;
} img_bf16_act_pack_job_t;

static void img_bf16_act_pack_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_bf16_act_pack_job_t *j = (const img_bf16_act_pack_job_t *)arg;
    const uint32_t n_m     = j->n_m;
    const uint32_t n_slots = j->n_kt_pass * n_m;
    const uint32_t n_tasks = n_slots * 16u;
    uint8_t  *scr      = q4_img_session_worker_scr(j->sess, wid);
    float    *l1_row   = (float    *)(scr +    0u); /* <= 4 KiB (kt_pad64 <= 1024) */
    uint16_t *pair_f16 = (uint16_t *)(scr + 4096u); /* <= 4 KiB (2 * 1024 * 2) */

    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t rp   = tid & 15u;
        const uint32_t slot = tid >> 4;
        const uint32_t ki   = (j->n_kt_pass == 1u) ? 0u : (slot / n_m);
        const uint32_t mi   = (j->n_kt_pass == 1u) ? slot : (slot - ki * n_m);
        const uint32_t k0       = j->k0_arr[ki];
        const uint32_t kt       = j->kt_arr[ki];
        const uint32_t kt_pad64 = j->kt_pad64_arr[ki];
        const uint32_t m0       = j->m_base + mi * 32u;
        const uint32_t mb       = j->mb[mi];
        float *sx_slot          = j->sx_all + (size_t)slot * 32u;

        for (uint32_t sub = 0u; sub < 2u; sub++) {
            const uint32_t r = rp * 2u + sub;
            uint16_t *dst    = pair_f16 + (size_t)sub * kt_pad64;
            if (r < mb) {
                const float *src = j->X + (size_t)(m0 + r) * j->k_cols + k0;
                if (j->prescale_1_16) {
                    q4_hvx_vec_scale_copy_f32_v81(l1_row, src, 0.0625f, kt);
                    if (kt_pad64 > kt) {
                        memset(l1_row + kt, 0, (size_t)(kt_pad64 - kt) * sizeof(float));
                    }
                    src = l1_row;
                } else if (kt != kt_pad64 || (((uintptr_t)src) & 127u) != 0u) {
                    memcpy(l1_row, src, (size_t)kt * sizeof(float));
                    if (kt_pad64 > kt) {
                        memset(l1_row + kt, 0, (size_t)(kt_pad64 - kt) * sizeof(float));
                    }
                    src = l1_row;
                }
                sx_slot[r] = q4_hvx_f32_row_to_f16_scaled_v81(src, dst, kt_pad64);
            } else {
                memset(dst, 0, (size_t)kt_pad64 * sizeof(uint16_t));
                sx_slot[r] = 0.0f;
            }
        }
        q4_hmx_pack_row_32xK_hf_pairs_v81(pair_f16,
                                          j->act_crot[slot] + (size_t)rp * 128u,
                                          kt_pad64, 1u);
    }
}

/* L1D-fused branchless HVX tanh-approx GELU over 64 FP32 elements (pure-ASM leaf: 0 B frame, 0 spills). */
static inline void img_gelu_approx_row64_f32(float *dst64, const float *x64) {
    q4_img_hvx_gelu_approx_f32_v81(dst64, x64, 64u);
}

/* L1D/L2 -> DDR write-once row64 epilogue flush with optional fused bias, SwiGLU, & GELU_approx */
static inline void img_flush_row64_f32(float *dst, float *acc64, const float *bias64,
                                       int do_accum, int swiglu_inplace, int gelu_approx) {
    if (bias64) {
        if ((((uintptr_t)bias64) & 127u) == 0u) {
            q4_hvx_vec_add_f32_v81(acc64, acc64, bias64, 64u);
        } else {
            for (uint32_t j = 0u; j < 64u; j++) acc64[j] += bias64[j];
        }
    }
    if (swiglu_inplace) {
        if ((((uintptr_t)dst) & 127u) == 0u) {
            q4_hvx_silu_mul_f32_v81(dst, acc64, 64u);
        } else {
            for (uint32_t j = 0u; j < 64u; j++) {
                float gv = dst[j];
                dst[j] = (gv / (1.0f + expf(-gv))) * acc64[j];
            }
        }
        return;
    }
    if (gelu_approx) {
        if (do_accum) {
            if ((((uintptr_t)dst) & 127u) == 0u) {
                q4_hvx_vec_add_f32_v81(acc64, acc64, dst, 64u);
            } else {
                for (uint32_t j = 0u; j < 64u; j++) acc64[j] += dst[j];
            }
        }
        img_gelu_approx_row64_f32(acc64, acc64);
        if ((((uintptr_t)dst | (uintptr_t)acc64) & 127u) == 0u) {
            q4_img_hvx_copy_row64_nt_v81(dst, acc64);
        } else {
            memcpy(dst, acc64, 64u * sizeof(float));
        }
        return;
    }
    if (do_accum) {
        if ((((uintptr_t)dst) & 127u) == 0u) {
            q4_hvx_vec_add_f32_v81(dst, dst, acc64, 64u);
        } else {
            for (uint32_t j = 0u; j < 64u; j++) dst[j] += acc64[j];
        }
    } else {
        if ((((uintptr_t)dst | (uintptr_t)acc64) & 127u) == 0u) {
            q4_img_hvx_copy_row64_nt_v81(dst, acc64);
        } else {
            memcpy(dst, acc64, 64u * sizeof(float));
        }
    }
}

static void img_w8a16_prep_pair_slice(const img_w8a16_pipe_t *p, const uint8_t *tile_pair,
                                      uint32_t pair_idx, uint32_t hslot, uint32_t sc_slot,
                                      uint32_t wid, uint32_t nw) {
    const uint32_t K         = p->k_cols;
    const uint32_t ng_full   = K >> 6;
    const uint32_t g_base    = p->k0 >> 6;
    const uint32_t n_chunks  = p->ng_tile / p->grp_chunk;
    const uint32_t n_tasks   = n_chunks * 2u;
    const size_t   sr_stride = (size_t)ng_full * 2u;

    /* 64 KiB/worker L1D/L2 DDR scratch (ZERO scalar VTCM!) */
    uint8_t  *scr    = q4_img_session_worker_scr(p->sess, wid);
    int8_t   *w_blk  = (int8_t   *)(scr +     0u); /* 16 KiB */
    uint8_t  *u_tmp  =             (scr + 16384u); /* 512 B  */
    int8_t   *s_tmp  = (int8_t   *)(scr + 16896u); /* 512 B  */
    int32_t  *sum_w  = (int32_t  *)(scr + 17408u); /* 128 B  */
    uint32_t *l1_w   = (uint32_t *)(scr + 17536u); /* 128 B  */
    uint8_t  *sr_ddr =             (scr + 17664u); /* 24 KiB (covers K up to 24,576!) */
    uint32_t *sr_h32[2] = {
        (uint32_t *)(scr + 43008u),                /* 4 KiB half 0 transposed scales */
        (uint32_t *)(scr + 47104u)                 /* 4 KiB half 1 transposed scales */
    };
    int sr_h32_ready[2] = { 0, 0 };
    const uint8_t *sr_cached_tile = NULL;
    const uint8_t *sr_cached_ptr  = NULL;

    uint8_t  *wgt_crot = p->wgt_crot[hslot];
    uint32_t *bias_buf = p->bias_buf[hslot];
    float    *sc_w_eff = p->sc_w_eff[sc_slot];
    uint32_t  inv_sh_bits = 0u;
    memcpy(&inv_sh_bits, &p->inv_sh, 4u);

    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t half = tid & 1u;
        const uint32_t ci   = tid >> 1;
        const uint32_t gl0  = ci * p->grp_chunk;
        const uint32_t c0   = p->k0 + (gl0 << 6);
        const uint8_t *tile = tile_pair + (size_t)half * p->tbytes;

        size_t sr_off = 0u;
        if (p->qtype == Q4_QT_HVX_Q8_G64) {
            sr_off = (size_t)32u * K;
        } else if (p->qtype == Q4_QT_HVX_W4_G64) {
            sr_off = (size_t)16u * K;
        } else { /* W6_G64 */
            sr_off = (size_t)24u * K;
        }

        if (sr_cached_tile != tile) {
            sr_cached_ptr = img_stage_sr_ddr(sr_ddr, tile, sr_off,
                                             (size_t)32u * sr_stride, p->tbytes, p->src_in_vtcm);
            sr_cached_tile = tile;
        }
        if (!sr_h32_ready[half]) {
            if (p->ng_tile == 4u && sr_stride == 8u) {
                q4_hvx_sr_transpose_32x4_u16_to_u32_v81(sr_h32[half], sr_cached_ptr);
                sr_h32_ready[half] = 1;
            } else if (p->ng_tile == 8u && sr_stride == 16u) {
                q4_hvx_sr_transpose_32x8_u16_to_u32_v81(sr_h32[half], sr_cached_ptr);
                sr_h32_ready[half] = 1;
            } else if (p->ng_tile == 32u && sr_stride == 64u) {
                q4_hvx_sr_transpose_32x32_u16_to_u32_v81(sr_h32[half], sr_cached_ptr, 64u);
                sr_h32_ready[half] = 1;
            } else if (p->ng_tile == 32u && sr_stride >= 128u && (sr_stride & 127u) == 0u) {
                const uint32_t col_b  = g_base * 2u;
                const uint32_t hi_bit = (col_b & 64u) ? 1u : 0u;
                q4_hvx_sr_transpose_32x32_u16_to_u32_v81(sr_h32[half],
                                                         sr_cached_ptr + (col_b & ~64u),
                                                         (uint32_t)sr_stride | hi_bit);
                sr_h32_ready[half] = 1;
            }
        }

        if (p->qtype == Q4_QT_HVX_Q8_G64) {
            uint8_t  *dst_crot = wgt_crot + (size_t)gl0 * 4096u + (size_t)half * 2048u;
            uint32_t *dst_bias = bias_buf + (size_t)gl0 * 128u  + (size_t)half * 64u;
            float    *dst_sc   = sc_w_eff + (size_t)gl0 * 64u   + (size_t)half * 32u;
            q4_hmx_pack_wgt_32x64_s8_strided_v81((const int8_t *)(tile + c0), K,
                                                 dst_crot, sum_w, l1_w);
            if (sr_h32_ready[half]) {
                q4_hmx_fill_i8_bias_v81(dst_bias, sum_w, l1_w, dst_sc,
                                        sr_h32[half] + (size_t)gl0 * 32u, inv_sh_bits);
            } else {
                img_fill_i8_bias_ddr(dst_bias, sum_w, l1_w, dst_sc,
                                     sr_cached_ptr, sr_stride, g_base + gl0, p->inv_sh);
            }
            continue;
        }

        if (p->qtype == Q4_QT_HVX_W4_G64) {
            const uint8_t *src_w4 = tile + (c0 >> 1);
            if (((K >> 1) & 127u) == 0u && (((uintptr_t)src_w4) & 127u) == 0u) {
                q4_hvx_unpack_scatter_w4_s8_32x256_v81(w_blk, src_w4, K);
            } else {
                #pragma clang loop unroll(disable) vectorize(disable)
                for (uint32_t r = 0u; r < 32u; r++) {
                    q4_hvx_unpack_tile32_w4_u8_v81(u_tmp, tile + (size_t)r * (K >> 1) + (c0 >> 1));
                    q4_hvx_u8_to_sym_s8_v81(s_tmp, u_tmp, 15, 2u);
                    for (uint32_t s = 0u; s < 4u; s++) {
                        img_copy_64b(w_blk + (size_t)s * 2048u + (size_t)r * 64u, s_tmp + s * 64u);
                    }
                }
            }
        } else { /* Q4_QT_HVX_W6_G64 */
            const uint8_t *src_lo = tile + (c0 >> 1);
            const uint8_t *src_hi = tile + (size_t)16u * K + (c0 >> 2);
            if (((K >> 2) & 127u) == 0u && (((uintptr_t)src_lo | (uintptr_t)src_hi) & 127u) == 0u) {
                q4_hvx_unpack_scatter_w6_s8_32x512_v81(w_blk, src_lo, src_hi, K);
            } else {
                #pragma clang loop unroll(disable) vectorize(disable)
                for (uint32_t r = 0u; r < 32u; r++) {
                    q4_hvx_unpack_tile32_w6_u8_v81(u_tmp,
                        tile + (size_t)r * (K >> 1) + (c0 >> 1),
                        tile + (size_t)16u * K + (size_t)r * (K >> 2) + (c0 >> 2));
                    q4_hvx_u8_to_sym_s8_v81(s_tmp, u_tmp, 63, 4u);
                    for (uint32_t s = 0u; s < 8u; s++) {
                        img_copy_64b(w_blk + (size_t)s * 2048u + (size_t)r * 64u, s_tmp + s * 64u);
                    }
                }
            }
        }

        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t s = 0u; s < p->grp_chunk; s++) {
            uint32_t  gl       = gl0 + s;
            uint8_t  *dst_crot = wgt_crot + (size_t)gl * 4096u + (size_t)half * 2048u;
            uint32_t *dst_bias = bias_buf + (size_t)gl * 128u  + (size_t)half * 64u;
            float    *dst_sc   = sc_w_eff + (size_t)gl * 64u   + (size_t)half * 32u;
            q4_hmx_pack_wgt_32x64_s8_v81(w_blk + (size_t)s * 2048u, dst_crot, sum_w, l1_w);
            if (sr_h32_ready[half]) {
                q4_hmx_fill_i8_bias_v81(dst_bias, sum_w, l1_w, dst_sc,
                                        sr_h32[half] + (size_t)gl * 32u, inv_sh_bits);
            } else {
                img_fill_i8_bias_ddr(dst_bias, sum_w, l1_w, dst_sc,
                                     sr_cached_ptr, sr_stride, g_base + gl, p->inv_sh);
            }
        }
    }

    /* Fused SVDQuant A[pair_idx*64..+63, 0..r-1] pack into VTCM svd_a_crot[hslot] */
    if (p->svd_active) {
        const uint32_t r       = p->svd_rank;
        const uint32_t r_pad64 = (r + 63u) & ~63u;
        const uint32_t n_k64   = r_pad64 >> 6;
        uint16_t *a32_f16      = (uint16_t *)(scr +     0u); /* <= 8 KiB */
        float    *tmp_f32      = (float    *)(scr +  8192u); /* <= 512 B */
        void     *kt_tmp       = (void     *)(scr + 16384u); /* 2 KiB */
        uint8_t  *crot_discard =             (scr + 20480u); /* 2 KiB for r==32 */
        float    *sa_out       = p->svd_sa_rows[sc_slot];

        for (uint32_t half = wid; half < 2u; half += nw) {
            const uint32_t n0 = (pair_idx << 6) + (half << 5);
            for (uint32_t row = 0u; row < 32u; row++) {
                const uint16_t *src_a = p->svd_a_ddr + (size_t)(n0 + row) * r;
                uint16_t       *dst_a = a32_f16 + (size_t)row * r_pad64;
                sa_out[half * 32u + row] =
                    img_svd_scale_row_to_f16(src_a, p->svd_qtype, dst_a, r, tmp_f32) *
                    p->svd_epilogue_mul;
            }
            uint8_t *dst_half = p->svd_a_crot[hslot] + (size_t)half * p->svd_a_half_bytes;
            for (uint32_t kc = 0u; kc < n_k64; kc++) {
                uint8_t *dc0 = dst_half + (size_t)(kc * 2u) * 2048u;
                uint8_t *dc1 = (r == 32u) ? crot_discard : (dc0 + 2048u);
                q4_hvx_pack_kt_32x64_crot_v81(a32_f16 + (size_t)kc * 64u,
                                              r_pad64 * 2u, dc0, dc1, kt_tmp);
            }
        }
    }
}

static void img_w8a16_epi_pair_slice(const img_w8a16_pipe_t *p, uint32_t pair_idx,
                                     uint32_t hslot, uint32_t sc_slot,
                                     uint32_t wid, uint32_t nw) {
    const uint32_t ng_word = p->ng_tile | (p->acc_flag ? 0x80000000u : 0u);
    const size_t   out_m_stride_u16 = p->out_m_stride_b >> 1;
    const size_t   sx_m_stride      = (size_t)32u * p->ng_tile;
    const uint16_t *out_m0  = (const uint16_t *)p->out_crot[hslot];
    const float    *sc_w    = p->sc_w_eff[sc_slot];
    const uint32_t  n0      = pair_idx << 6;
    float          *Y_n0;
    uint32_t        y_str;
    if (p->y_split_stride > 0u) {
        const uint32_t seg = n0 / p->y_split_stride;
        const uint32_t col = n0 - seg * p->y_split_stride;
        Y_n0  = p->Y_split_mbase[seg] + col;
        y_str = p->y_split_stride;
    } else {
        Y_n0  = p->Y_mbase + n0;
        y_str = p->y_stride;
    }

    uint16_t *svd_o_buf = p->svd_active
                        ? (uint16_t *)q4_img_session_worker_scr(p->sess, wid) : NULL;
    const float *svd_sa = p->svd_active ? p->svd_sa_rows[sc_slot] : NULL;
    uint32_t svd_cached_mi = ~0u;

    uint32_t rp_m[Q4_IMG_GEMM_MAX_W8_M_SLOTS];
    uint32_t tot_rp = 0u;
    for (uint32_t mi = 0u; mi < p->n_m; mi++) {
        rp_m[mi] = (p->mb[mi] + 1u) >> 1;
        tot_rp  += rp_m[mi];
    }

    #pragma clang loop unroll(disable) vectorize(disable)
    for (uint32_t idx = wid; idx < tot_rp; idx += nw) {
        uint32_t mi = 0u;
        uint32_t rp = idx;
        while (mi + 1u < p->n_m && rp >= rp_m[mi]) {
            rp -= rp_m[mi];
            mi++;
        }
        uint32_t mb = p->mb[mi];
        uint32_t ra = rp * 2u;
        uint32_t rb = ra + 1u;
        const float *sxm = p->sx_rows_base + (size_t)mi * sx_m_stride;
        const float *sxa = sxm + (size_t)ra * p->ng_tile;
        const float *sxb = (rb < mb) ? (sxm + (size_t)rb * p->ng_tile) : sxa;
        float *ym = Y_n0 + (size_t)(mi * 32u) * y_str;
        float *ya = ym + (size_t)ra * y_str;
        float *yb = (rb < mb) ? (ym + (size_t)rb * y_str) : NULL;
        q4_hmx_epilogue_rowpair_f32_v81(out_m0 + (size_t)mi * out_m_stride_u16 + (size_t)rp * 64u,
                                        sc_w, sxa, sxb, ng_word, ya, yb);
        if (p->svd_active) {
            if (mi != svd_cached_mi) {
                q4_hmx_unpack_out_32x64_hf_v81(p->svd_out_crot[hslot] + (size_t)mi * 4096u,
                                               svd_o_buf, 64u);
                svd_cached_mi = mi;
            }
            /* Fuse + (Z @ A^T) directly into L1D-hot FP32 output rows ya/yb (0 extra DDR trips!) */
            q4_hvx_f16_unscale_64_v81(ya, svd_o_buf + (size_t)ra * 64u,
                                      svd_sa, p->svd_sz_rows[mi][ra], 1u);
            if (yb) {
                q4_hvx_f16_unscale_64_v81(yb, svd_o_buf + (size_t)rb * 64u,
                                          svd_sa, p->svd_sz_rows[mi][rb], 1u);
            }
        }
    }
}

static inline int img_dma_kick_pair_chunk(const img_w8a16_pipe_t *p, uint32_t cslot,
                                          uint32_t p0, uint32_t pc) {
    uint32_t nbytes = (uint32_t)((size_t)pc * p->pair_bytes);
    uint64_t src_va = p->src_va64 + (uint64_t)p0 * (uint64_t)p->pair_bytes;
    if (p->is_va40) {
        return q4_dma_copy_async_1d_va64(p->dma, cslot, p->vbuf[cslot], src_va, nbytes, 1);
    }
    return q4_dma_copy_async_1d(p->dma, cslot, p->vbuf[cslot],
                                (const void *)(uintptr_t)src_va, nbytes, 1);
}

static void img_w8a16_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    img_w8a16_pipe_t *p = (img_w8a16_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;

    for (uint32_t ci = 0u; ci < p->n_chunks; ci++) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        const uint32_t p0 = ci * p->chunk_pairs;
        const uint32_t pc = (p0 + p->chunk_pairs <= p->n_pairs) ? p->chunk_pairs : (p->n_pairs - p0);
        const uint32_t cslot = ci & 1u;
        const uint8_t *vcur = NULL;
        if (p->use_udma) {
            if (wid == 0u) {
                (void)q4_dma_wait_all(p->dma);
                if (ci + 1u < p->n_chunks) {
                    uint32_t np0 = (ci + 1u) * p->chunk_pairs;
                    uint32_t npc = (np0 + p->chunk_pairs <= p->n_pairs) ? p->chunk_pairs : (p->n_pairs - np0);
                    int drc = img_dma_kick_pair_chunk(p, cslot ^ 1u, np0, npc);
                    if (drc != Q4_OK) __atomic_store_n(&p->hmx_err, drc, __ATOMIC_RELEASE);
                }
            }
            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
            vcur = p->vbuf[cslot];
        } else {
            vcur = (const uint8_t *)(uintptr_t)(p->src_va64 + (uint64_t)p0 * (uint64_t)p->pair_bytes);
        }

        if (n_other == 0u) {
            for (uint32_t si = 0u; si < pc; si++) {
                img_w8a16_prep_pair_slice(p, vcur + (size_t)si * p->pair_bytes,
                                          p0 + si, 0u, 0u, 0u, 1u);
                int hrc = q4_img_session_hmx_submit(p->sess, img_gemm_w8a16_hmx_cb,
                                                    (void *)&p->hmx_args[0]);
                if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(p->sess);
                if (hrc != Q4_OK) { p->hmx_err = hrc; break; }
                img_w8a16_epi_pair_slice(p, p0 + si, 0u, 0u, 0u, 1u);
            }
            continue;
        }

        /* Prime pair 0 -> hslot=0, sc_slot=0 */
        img_w8a16_prep_pair_slice(p, vcur, p0, 0u, 0u, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;

        for (uint32_t si = 0u; si < pc; si++) {
            const uint32_t cur = si & 1u;
            const uint32_t nxt = cur ^ 1u;
            int sub_rc = Q4_OK;
            if (wid == 0u) {
                sub_rc = q4_img_session_hmx_submit(p->sess, img_gemm_w8a16_hmx_cb,
                                                   (void *)&p->hmx_args[cur]);
            }
            if (si > 0u) {
                img_w8a16_epi_pair_slice(p, p0 + si - 1u, nxt, (si - 1u) % 3u, wid, nw);
            }
            if (si + 1u < pc) {
                img_w8a16_prep_pair_slice(p, vcur + (size_t)(si + 1u) * p->pair_bytes,
                                          p0 + si + 1u, nxt, (si + 1u) % 3u, wid, nw);
            }
            if (wid == 0u) {
                int wrc = (sub_rc == Q4_OK) ? q4_img_session_hmx_wait(p->sess) : sub_rc;
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        }
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        img_w8a16_epi_pair_slice(p, p0 + pc - 1u, (pc - 1u) & 1u, (pc - 1u) % 3u, wid, nw);
        if (ci + 1u < p->n_chunks) {
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        }
    }
}

/* Compute Z_tile = X_svd[m_base..+M_t-1, 0..K-1] @ B[0..r-1, 0..K-1]^T on HMX inside VTCM,
 * then pack Z_tile [n_m x 32 x r] into resident VTCM svd_z_crot[0..n_m-1]. */
static int img_svd_compute_z_hmx(q4_img_session_t *sess,
                                 const q4_img_gemm_vtcm_layout_t *vlay,
                                 uint8_t *vtcm_base,
                                 const float *X_svd, const uint16_t *B_ddr,
                                 uint32_t m_base, uint32_t n_m, const uint32_t *mb,
                                 uint32_t K, uint32_t r, uint16_t svd_qtype,
                                 const uint32_t *bias_id_vtcm,
                                 img_bf16_act_pack_job_t *apj,
                                 float *sx_b, uint16_t *tmp_b_f16,
                                 uint16_t *tmp_o_svd, float *z_f32,
                                 float *sz_all) {
    const uint32_t r_pad64 = (r + 63u) & ~63u;
    uint32_t kb_max = 1024u;
    if (kb_max > vlay->k_tile) kb_max = vlay->k_tile;
    uint32_t wgt_cap_k = (uint32_t)(vlay->wgt_slot_bytes / 128u);
    if (kb_max > wgt_cap_k) kb_max = wgt_cap_k;
    kb_max &= ~63u;
    if (kb_max < 64u) return Q4_ERR_OOM_VTCM;

    float sb_rows[64] __attribute__((aligned(128)));
    uint8_t *scr0 = q4_img_session_worker_scr(sess, 0u);
    float   *tmp_f32 = (float *)scr0;
    void    *kt_tmp  = (void *)(scr0 + 8192u);

    memset(z_f32, 0, (size_t)n_m * 32u * r_pad64 * sizeof(float));

    for (uint32_t k0 = 0u; k0 < K; k0 += kb_max) {
        uint32_t kb = (k0 + kb_max <= K) ? kb_max : (K - k0);
        memset(apj, 0, sizeof(*apj));
        apj->sess            = sess;
        apj->X               = X_svd;
        apj->sx_all          = sx_b;
        apj->m_base          = m_base;
        apj->n_m             = n_m;
        apj->k_cols          = K;
        apj->n_kt_pass       = 1u;
        apj->k0_arr[0]       = k0;
        apj->kt_arr[0]       = kb;
        apj->kt_pad64_arr[0] = kb;
        for (uint32_t mi = 0u; mi < n_m; mi++) {
            apj->mb[mi]       = mb[mi];
            apj->act_crot[mi] = vtcm_base + vlay->off_act[mi];
        }
        q4_img_pool_dispatch(sess, img_bf16_act_pack_worker, apj);

        const size_t wgt_half_b = (size_t)32u * kb * 2u;
        for (uint32_t rb = 0u; rb < r; rb += 64u) {
            const uint32_t r_cnt = (rb + 64u <= r) ? 64u : (r - rb);
            const uint32_t n_r32 = (r_cnt + 31u) >> 5;
            memset(sb_rows, 0, sizeof(sb_rows));
            for (uint32_t ri = 0u; ri < r_cnt; ri++) {
                const uint16_t *src_b = B_ddr + (size_t)(rb + ri) * K + k0;
                uint16_t       *dst_b = tmp_b_f16 + (size_t)ri * kb;
                sb_rows[ri] = img_svd_scale_row_to_f16(src_b, svd_qtype, dst_b, kb, tmp_f32);
            }
            const uint32_t n_k64 = kb >> 6;
            uint8_t *wgt_v = vtcm_base + vlay->off_wgt[0];
            for (uint32_t half = 0u; half < n_r32; half++) {
                for (uint32_t kc = 0u; kc < n_k64; kc++) {
                    const uint16_t *src32 = tmp_b_f16 + (size_t)half * 32u * kb + (size_t)kc * 64u;
                    uint8_t *dc0 = wgt_v + (size_t)half * wgt_half_b + (size_t)(kc * 2u) * 2048u;
                    q4_hvx_pack_kt_32x64_crot_v81(src32, kb * 2u, dc0, dc0 + 2048u, kt_tmp);
                }
            }

            img_svd_b_hmx_arg_t ha;
            memset(&ha, 0, sizeof(ha));
            for (uint32_t mi = 0u; mi < n_m; mi++) {
                ha.act_crot[mi] = vtcm_base + vlay->off_act[mi];
            }
            ha.wgt_crot       = wgt_v;
            ha.out_crot       = vtcm_base + vlay->off_out[0];
            ha.bias_id        = bias_id_vtcm;
            ha.wgt_half_bytes = wgt_half_b;
            ha.n_m            = n_m;
            ha.n_r32          = n_r32;
            ha.kb             = kb;
            int hrc = q4_img_session_hmx_submit(sess, img_gemm_svd_b_hmx_cb, &ha);
            if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(sess);
            if (hrc != Q4_OK) return hrc;

            const uint32_t acc_f = (k0 > 0u) ? 1u : 0u;
            for (uint32_t mi = 0u; mi < n_m; mi++) {
                q4_hmx_unpack_out_32x64_hf_v81(vtcm_base + vlay->off_out[0] + (size_t)mi * 4096u,
                                               tmp_o_svd, 64u);
                const float *sx_m = sx_b + (size_t)mi * 32u;
                for (uint32_t row = 0u; row < mb[mi]; row++) {
                    float *z_dst = z_f32 + (size_t)(mi * 32u + row) * r_pad64 + rb;
                    q4_hvx_f16_unscale_64_v81(z_dst, tmp_o_svd + (size_t)row * 64u,
                                              sb_rows, sx_m[row], acc_f);
                }
            }
        }
    }

    /* Scale Z_f32[mi][32][r] -> FP16 -> resident VTCM svd_z_crot[mi] (<= 8 KiB each!) */
    uint16_t *z_f16_pad = (uint16_t *)scr0; /* 32 * 128 * 2 = 8 KiB */
    for (uint32_t mi = 0u; mi < n_m; mi++) {
        float *sz_m = sz_all + (size_t)mi * 32u;
        for (uint32_t row = 0u; row < 32u; row++) {
            float    *z_src = z_f32 + (size_t)(mi * 32u + row) * r_pad64;
            uint16_t *z_dst = z_f16_pad + (size_t)row * r_pad64;
            if (row < mb[mi]) {
                for (uint32_t c = r; c < r_pad64; c++) z_src[c] = 0.0f;
                sz_m[row] = q4_hvx_f32_row_to_f16_scaled_v81(z_src, z_dst, r_pad64);
            } else {
                memset(z_dst, 0, (size_t)r_pad64 * sizeof(uint16_t));
                sz_m[row] = 0.0f;
            }
        }
        /* Pack r_pad64 (mult-64) crotons; when r==32 croton 0 holds exact 32x32 Z! */
        q4_hmx_pack_row_32xK_hf_v81(z_f16_pad, vtcm_base + vlay->off_svd_z[mi], r_pad64);
    }
    return Q4_OK;
}

static int img_gemm_w8a16_hmx(q4_img_session_t *sess, const q4_img_weight_ref_t *w,
                              const float *X, const float *X_svd,
                              float *Y, float *const y_split[3], uint32_t y_split_stride,
                              uint32_t M, uint32_t y_stride, int orig_accum,
                              float epilogue_mul,
                              const uint16_t *svd_a_ddr, const uint16_t *svd_b_ddr,
                              uint32_t svd_rank, uint16_t svd_qtype) {
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_img_session_dma(sess);
    if (!vtcm || !vtcm->overlay_base || !q4_img_session_hmx_available(sess)) {
        return Q4_ERR_HMX_LOCK;
    }
    const uint32_t K       = w->k_cols;
    const uint32_t N       = w->n_rows;
    const uint32_t n_pairs = N >> 6;
    if (n_pairs == 0u) return Q4_OK;

    const int has_svd = (svd_rank != 0u && svd_a_ddr != NULL && svd_b_ddr != NULL) ? 1 : 0;
    const size_t tbytes = img_tile32_bytes(w->qtype, K);
    if (tbytes == 0u) return Q4_ERR_UNSUPPORTED_QT;
    const size_t pair_bytes = 2u * tbytes;

    const uint32_t grp_chunk = (w->qtype == Q4_QT_HVX_Q8_G64) ? 1u :
                               (w->qtype == Q4_QT_HVX_W4_G64) ? 4u : 8u;
    const uint32_t min_kt    = grp_chunk * 64u;
    const int      want_udma = (dma && dma->udma_enabled) ? 1 : 0;
    if (w->is_va40 && !want_udma) return Q4_ERR_DMA_FAULT;

    q4_img_gemm_vtcm_layout_t *vlay =
        (q4_img_gemm_vtcm_layout_t *)img_alloc_aligned(64u, sizeof(*vlay));
    if (!vlay) return Q4_ERR_INTERNAL;

    /* Choose largest 4 MiB TLB-safe multi-M VTCM layout (nm up to 8 -> M_tile=256!) */
    const uint32_t m_tiles     = (M + 31u) >> 5;
    const uint32_t kt_cands[4] = { 2048u, 1024u, 512u, 256u };
    const uint32_t nm_cands[4] = { 8u, 4u, 2u, 1u };
    uint32_t prev_nm = 0u;
    int planned = 0;
    for (int nm_i = 0; nm_i < 4 && !planned; nm_i++) {
        uint32_t nm = nm_cands[nm_i];
        if (nm > m_tiles) nm = m_tiles;
        if (nm == 0u || nm == prev_nm) continue;
        prev_nm = nm;
        for (int ki = 0; ki < 4 && !planned; ki++) {
            uint32_t kt = kt_cands[ki];
            if (kt < min_kt) continue;
            if (kt > K) kt = K;
            if ((kt % min_kt) != 0u) continue;
            uint32_t max_p = 1u;
            if (want_udma) {
                max_p = (n_pairs < 4u) ? n_pairs : 4u;
                while (max_p > 1u && (size_t)max_p * pair_bytes > 1024u * 1024u) max_p--;
            }
            for (uint32_t try_p = max_p; try_p >= 1u && !planned; try_p = (try_p > 1u) ? 1u : 0u) {
                size_t raw_slot = want_udma ? ((size_t)try_p * pair_bytes) : 0u;
                if (q4_img_gemm_plan_vtcm_svd(vlay, (uintptr_t)vtcm->overlay_base,
                                              vtcm->overlay_bytes, kt, nm, 0, raw_slot, want_udma,
                                              has_svd ? svd_rank : 0u)) {
                    if (!w->is_va40 || vlay->use_udma) {
                        if (!want_udma || vlay->use_udma || try_p == 1u) {
                            planned = 1;
                        }
                    }
                }
                if (!want_udma) break;
            }
        }
    }
    if (!planned) { free(vlay); return Q4_ERR_OOM_VTCM; }

    const uint32_t kt_max  = vlay->k_tile;
    const uint32_t nm_max  = vlay->n_m_slots;
    const uint32_t ng_max  = kt_max >> 6;
    const uint32_t chunk_p = vlay->use_udma ? (uint32_t)(vlay->vbuf_slot_bytes / pair_bytes) : n_pairs;
    if (vlay->use_udma && chunk_p == 0u) { free(vlay); return Q4_ERR_OOM_VTCM; }

    /* Allocate small 128B-aligned L1D/L2 DDR scratch (0 stack arrays, 0 tmp_a_rm!) */
    float *sx_rows = (float *)img_alloc_aligned(128u, (size_t)nm_max * 32u * ng_max * sizeof(float));
    float *sc_pool = (float *)img_alloc_aligned(128u, (size_t)3u * ng_max * 64u * sizeof(float));
    img_w8a16_pipe_t *pipe = (img_w8a16_pipe_t *)img_alloc_aligned(64u, sizeof(*pipe));

    img_bf16_act_pack_job_t *svd_apj = NULL;
    float    *svd_sx_b  = NULL;
    uint16_t *tmp_b_f16 = NULL;
    uint16_t *tmp_o_svd = NULL;
    float    *z_f32     = NULL;
    float    *sz_all    = NULL;
    float    *sa_pool   = NULL;
    uint32_t *svd_bias_vtcm = NULL;
    if (has_svd) {
        const uint32_t r_pad64 = (svd_rank + 63u) & ~63u;
        uint32_t kb_alloc = (kt_max < 1024u) ? kt_max : 1024u;
        svd_apj   = (img_bf16_act_pack_job_t *)img_alloc_aligned(64u, sizeof(*svd_apj));
        svd_sx_b  = (float    *)img_alloc_aligned(128u, (size_t)nm_max * 32u * sizeof(float));
        tmp_b_f16 = (uint16_t *)img_alloc_aligned(128u, (size_t)64u * kb_alloc * sizeof(uint16_t));
        tmp_o_svd = (uint16_t *)img_alloc_aligned(128u, (size_t)32u * 64u * sizeof(uint16_t));
        z_f32     = (float    *)img_alloc_aligned(128u, (size_t)nm_max * 32u * r_pad64 * sizeof(float));
        sz_all    = (float    *)img_alloc_aligned(128u, (size_t)nm_max * 32u * sizeof(float));
        sa_pool   = (float    *)img_alloc_aligned(128u, (size_t)3u * 64u * sizeof(float));
        /* Initialize 256B FP16 identity bias in DDR and HVX-copy to VTCM (0 scalar VTCM!) */
        uint32_t bias_id_ddr[64] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 32u; i++) bias_id_ddr[i] = 0x00003C00u;
        for (uint32_t i = 32u; i < 64u; i++) bias_id_ddr[i] = 0u;
        svd_bias_vtcm = (uint32_t *)(vtcm->overlay_base + vlay->off_svd_bias);
        q4_hvx_copy_vecs_v81(svd_bias_vtcm, bias_id_ddr, 2u);
    }

    if (!sx_rows || !sc_pool || !pipe ||
        (has_svd && (!svd_apj || !svd_sx_b || !tmp_b_f16 || !tmp_o_svd ||
                     !z_f32 || !sz_all || !sa_pool))) {
        free(sa_pool); free(sz_all); free(z_f32); free(tmp_o_svd); free(tmp_b_f16);
        free(svd_sx_b); free(svd_apj);
        free(sx_rows); free(sc_pool); free(pipe); free(vlay);
        return Q4_ERR_INTERNAL;
    }

    int rc = Q4_OK;
    for (uint32_t m_base = 0u; m_base < M && rc == Q4_OK; m_base += nm_max * 32u) {
        uint32_t rem_m = M - m_base;
        uint32_t n_m   = (rem_m + 31u) >> 5;
        if (n_m > nm_max) n_m = nm_max;
        uint32_t mb[Q4_IMG_GEMM_MAX_W8_M_SLOTS];
        for (uint32_t mi = 0u; mi < n_m; mi++) {
            uint32_t r_left = rem_m - mi * 32u;
            mb[mi] = (r_left >= 32u) ? 32u : r_left;
        }

        /* Fused SVDQuant Step 1: Compute Z = X_svd[m_base..] @ B^T -> resident VTCM svd_z_crot! */
        if (has_svd) {
            rc = img_svd_compute_z_hmx(sess, vlay, vtcm->overlay_base,
                                       X_svd, svd_b_ddr, m_base, n_m, mb, K,
                                       svd_rank, svd_qtype, svd_bias_vtcm,
                                       svd_apj, svd_sx_b, tmp_b_f16, tmp_o_svd, z_f32, sz_all);
            if (rc != Q4_OK) break;
        }

        for (uint32_t k0 = 0u; k0 < K && rc == Q4_OK; k0 += kt_max) {
            uint32_t kt = (k0 + kt_max <= K) ? kt_max : (K - k0);
            uint32_t ng = kt >> 6;
            const int is_last_k = (k0 + kt == K) ? 1 : 0;

            /* 1. Single-dispatch L1D-hot quantize & pack all n_m M-slots into VTCM act_crot */
            img_w8a16_act_pack_job_t ap;
            memset(&ap, 0, sizeof(ap));
            ap.sess         = sess;
            ap.X            = X;
            ap.sx_rows_base = sx_rows;
            ap.m_base       = m_base;
            ap.n_m          = n_m;
            ap.k_cols       = K;
            ap.k0           = k0;
            ap.k_tile       = kt;
            ap.ng_tile      = ng;
            for (uint32_t mi = 0u; mi < n_m; mi++) {
                ap.mb[mi]       = mb[mi];
                ap.act_crot[mi] = vtcm->overlay_base + vlay->off_act[mi];
            }
            q4_img_pool_dispatch(sess, img_w8a16_act_pack_worker, &ap);

            /* 2. Execute overlapped 3-way pipeline across all N/64 weight tile pairs
             *    (fusing + Z @ A^T into the same FP32 output tile on is_last_k!) */
            memset(pipe, 0, sizeof(*pipe));
            pipe->sess           = sess;
            pipe->dma            = dma;
            pipe->src_va64       = w->base_va64;
            pipe->is_va40        = (int)(w->is_va40 != 0u);
            pipe->use_udma       = vlay->use_udma;
            pipe->src_in_vtcm    = vlay->use_udma;
            pipe->vbuf[0]        = vlay->use_udma ? (vtcm->overlay_base + vlay->off_vbuf[0]) : NULL;
            pipe->vbuf[1]        = vlay->use_udma ? (vtcm->overlay_base + vlay->off_vbuf[1]) : NULL;
            for (uint32_t mi = 0u; mi < n_m; mi++) {
                pipe->act_crot[mi] = vtcm->overlay_base + vlay->off_act[mi];
                pipe->mb[mi]       = mb[mi];
            }
            pipe->wgt_crot[0]    = vtcm->overlay_base + vlay->off_wgt[0];
            pipe->wgt_crot[1]    = vtcm->overlay_base + vlay->off_wgt[1];
            pipe->out_crot[0]    = vtcm->overlay_base + vlay->off_out[0];
            pipe->out_crot[1]    = vtcm->overlay_base + vlay->off_out[1];
            pipe->bias_buf[0]    = (uint32_t *)(vtcm->overlay_base + vlay->off_bias[0]);
            pipe->bias_buf[1]    = (uint32_t *)(vtcm->overlay_base + vlay->off_bias[1]);
            pipe->sc_w_eff[0]    = sc_pool + (size_t)0u * ng_max * 64u;
            pipe->sc_w_eff[1]    = sc_pool + (size_t)1u * ng_max * 64u;
            pipe->sc_w_eff[2]    = sc_pool + (size_t)2u * ng_max * 64u;
            pipe->sx_rows_base   = sx_rows;
            if (y_split && y_split_stride > 0u) {
                pipe->Y_split_mbase[0] = y_split[0] + (size_t)m_base * y_split_stride;
                pipe->Y_split_mbase[1] = y_split[1] + (size_t)m_base * y_split_stride;
                pipe->Y_split_mbase[2] = y_split[2] + (size_t)m_base * y_split_stride;
                pipe->y_split_stride   = y_split_stride;
            } else {
                pipe->Y_mbase          = Y + (size_t)m_base * y_stride;
            }
            if (has_svd && is_last_k) {
                pipe->svd_active       = 1;
                pipe->svd_rank         = svd_rank;
                pipe->svd_qtype        = svd_qtype;
                pipe->svd_epilogue_mul = epilogue_mul;
                pipe->svd_a_ddr        = svd_a_ddr;
                for (uint32_t mi = 0u; mi < n_m; mi++) {
                    pipe->svd_z_crot[mi]  = vtcm->overlay_base + vlay->off_svd_z[mi];
                    pipe->svd_sz_rows[mi] = sz_all + (size_t)mi * 32u;
                }
                pipe->svd_a_crot[0]    = vtcm->overlay_base + vlay->off_svd_a[0];
                pipe->svd_a_crot[1]    = vtcm->overlay_base + vlay->off_svd_a[1];
                pipe->svd_out_crot[0]  = vtcm->overlay_base + vlay->off_svd_out[0];
                pipe->svd_out_crot[1]  = vtcm->overlay_base + vlay->off_svd_out[1];
                pipe->svd_bias_id      = svd_bias_vtcm;
                pipe->svd_a_half_bytes = (size_t)32u * svd_rank * 2u;
                pipe->svd_sa_rows[0]   = sa_pool +   0u;
                pipe->svd_sa_rows[1]   = sa_pool +  64u;
                pipe->svd_sa_rows[2]   = sa_pool + 128u;
            }
            pipe->tbytes         = tbytes;
            pipe->pair_bytes     = pair_bytes;
            pipe->out_m_stride_b = (size_t)ng * 4096u;
            pipe->y_stride       = y_stride;
            pipe->k_cols         = K;
            pipe->k0             = k0;
            pipe->ng_tile        = ng;
            pipe->grp_chunk      = grp_chunk;
            pipe->n_pairs        = n_pairs;
            pipe->chunk_pairs    = chunk_p;
            pipe->n_chunks       = (n_pairs + chunk_p - 1u) / chunk_p;
            pipe->n_m            = n_m;
            pipe->acc_flag       = (k0 > 0u || orig_accum) ? 1u : 0u;
            pipe->qtype          = w->qtype;
            pipe->inv_sh         = img_exp2_neg_bias(w->scale_exp_bias) * epilogue_mul;
            pipe->hmx_err        = Q4_OK;
            pipe->hmx_args[0].p     = pipe;
            pipe->hmx_args[0].hslot = 0u;
            pipe->hmx_args[1].p     = pipe;
            pipe->hmx_args[1].hslot = 1u;
            q4_submk_barrier_init(&pipe->bar);

            if (vlay->use_udma) {
                uint32_t pc0 = (chunk_p <= n_pairs) ? chunk_p : n_pairs;
                rc = img_dma_kick_pair_chunk(pipe, 0u, 0u, pc0);
                if (rc != Q4_OK) break;
            }
            q4_img_pool_dispatch(sess, img_w8a16_pipe_worker, pipe);
            if (vlay->use_udma) (void)q4_dma_wait_all(dma);
            if (pipe->hmx_err != Q4_OK) rc = pipe->hmx_err;
        }
    }

    free(sa_pool);
    free(sz_all);
    free(z_f32);
    free(tmp_o_svd);
    free(tmp_b_f16);
    free(svd_sx_b);
    free(svd_apj);
    free(pipe);
    free(sc_pool);
    free(sx_rows);
    free(vlay);
    return rc;
}

/* =========================================================================
 * 5. Hexagon v81/v79 BF16 & Native FP8_E4M3 -> HMX FP16 GEMM (FP32 Epilogue)
 *    Weight-Stationary Multi-M-Slot (up to 32 = 1024 rows) + Full-K Resident
 *    ci-outer / k0-inner (up to 16 K-tiles) Pipeline (Wave v1.5.1).
 * ========================================================================= */

typedef struct img_bf16_pipe_s img_bf16_pipe_t;
typedef struct {
    const img_bf16_pipe_t *p;
    uint32_t               hslot;
    uint32_t               ki;
} img_bf16_hmx_arg_t;

struct __attribute__((aligned(64))) img_bf16_pipe_s {
    q4_img_session_t *sess;
    q4_dma_ctx_t     *dma;
    uint64_t          src_va64;
    int               is_va40;
    int               use_udma;
    int               is_fp8;          /* 1 = Q4_IMG_QT_FP8_E4M3 (1.0 B/param), 0 = Q4_QT_BF16 */
    uint32_t          fp8_scale_group; /* 0 = per-row f32[N], 64 = per-group-64 f32[N*(K/64)] */
    const float      *fp8_scales;      /* DDR FP32 scales for FP8_E4M3 */
    uint8_t          *vbuf[2];
    uint8_t          *act_crot[Q4_IMG_GEMM_MAX_ACT_SLOTS]; /* [ki * n_m + mi] */
    uint8_t          *wgt_crot[2];
    uint8_t          *out_crot[2];
    const uint32_t   *bias_id;         /* VTCM 256B identity bias */
    uint16_t         *tmp_w_f16;       /* DDR [64][kt_max_pad64] */
    float            *sx_all;          /* DDR [n_kt_pass * n_m * 32] */
    float            *sw_rows[3];      /* DDR [3][64] */
    float            *Y_mbase;
    float            *Y_split_mbase[3];
    uint32_t          y_split_stride;
    float            *y_acc_blk;       /* L2-resident contiguous [n_m*32][64] (n_kt_pass > 1) */
    const float      *bias_ddr;        /* optional FP32 bias[N] (fused on last k_pass) */
    int               is_last_k_pass;
    int               swiglu_inplace;
    int               gelu_approx;
    uint32_t          k_pass;
    size_t            blk64_bytes;     /* 64 * K * (is_fp8 ? 1 : 2) */
    uint32_t          y_stride;
    uint32_t          k_cols;
    uint32_t          n_kt_pass;
    uint32_t          k0_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          kt_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          kt_pad64_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          n_blk64;
    uint32_t          chunk_b;
    uint32_t          n_chunks;
    uint32_t          n_m;             /* 1 .. Q4_IMG_GEMM_MAX_M_SLOTS */
    uint32_t          mb[Q4_IMG_GEMM_MAX_M_SLOTS];
    uint32_t          orig_accum;
    float             inv_sh;
    int               hmx_err;
    img_bf16_hmx_arg_t hmx_args[2];
    q4_submk_barrier_t bar;
};

/* Pure-HMX Thread-9 callback (ZERO HVX instructions!). */
static __attribute__((noinline)) void img_gemm_bf16_hmx_cb(void *arg) {
    const img_bf16_hmx_arg_t *ha = (const img_bf16_hmx_arg_t *)arg;
    const img_bf16_pipe_t    *p  = ha->p;
    const uint32_t hslot    = ha->hslot;
    const uint32_t ki       = ha->ki;
    const uint32_t kt       = p->kt_arr[ki];
    const size_t   whb      = (size_t)32u * (size_t)p->kt_pad64_arr[ki] * 2u;
    const uint8_t *wc0      = p->wgt_crot[hslot];
    const uint8_t *wc1      = wc0 + whb;
    uint8_t       *ob       = p->out_crot[hslot];
    const uint32_t act_base = ki * p->n_m;
    for (uint32_t mi = 0u; mi < p->n_m; mi++) {
        uint8_t *oc0 = ob + (size_t)mi * 4096u;
        Q4_IMG_HMX_GEMM_32XK_HF(p->act_crot[act_base + mi], wc0, oc0,         p->bias_id, kt);
        Q4_IMG_HMX_GEMM_32XK_HF(p->act_crot[act_base + mi], wc1, oc0 + 2048u, p->bias_id, kt);
    }
}

static inline void img_bf16_prep_rows(const img_bf16_pipe_t *p, const uint8_t *vcur,
                                      uint32_t bi, uint32_t b_global, uint32_t ki,
                                      uint32_t sc_slot, uint32_t wid, uint32_t nw) {
    float *sw = p->sw_rows[sc_slot];
    const uint32_t K        = p->k_cols;
    const uint32_t k0       = p->k0_arr[ki];
    const uint32_t kt       = p->kt_arr[ki];
    const uint32_t kt_pad64 = p->kt_pad64_arr[ki];
    if (p->is_fp8) {
        const uint8_t *blk_base = vcur + (size_t)bi * p->blk64_bytes;
        const uint32_t n_base   = b_global << 6;
        const uint32_t ng_full  = K >> 6;
        const uint32_t g_idx    = k0 >> 6;
        const float    sc_mul   = 256.0f * p->inv_sh;
        if (wid == 0u) {
            if (p->fp8_scale_group == 64u) {
                for (uint32_t n = 0u; n < 64u; n++) {
                    sw[n] = p->fp8_scales[(size_t)(n_base + n) * ng_full + g_idx];
                }
                q4_img_hvx_fp8_sanitize_scales_f32_v81(sw, sw, sc_mul, 64u);
            } else {
                q4_img_hvx_fp8_sanitize_scales_f32_v81(sw, p->fp8_scales + n_base, sc_mul, 64u);
            }
        }
        for (uint32_t n = wid; n < 64u; n += nw) {
            const uint8_t *w_row = blk_base + (size_t)n * K + k0;
            uint16_t *dst_f16    = p->tmp_w_f16 + (size_t)n * kt_pad64;
            /* Exact bit-level E4M3FN -> FP16 * (1/256), folded as * 256.0f in FP32 epilogue */
            q4_hvx_fp8_e4m3_to_f16_div256_v81(w_row, dst_f16, kt);
        }
        return;
    }
    const uint8_t *blk_u8 = vcur + (size_t)bi * p->blk64_bytes;
    uint8_t *scr     = q4_img_session_worker_scr(p->sess, wid);
    uint8_t *stage_a = scr;          /* <= 2176 B (128B aligned DDR staging) */
    uint8_t *stage_b = scr + 4096u;  /* <= 2048 B (128B aligned DDR row) */
    const int blk_aligned128 = (p->use_udma || (((uintptr_t)blk_u8) & 127u) == 0u) ? 1 : 0;
    for (uint32_t n = wid; n < 64u; n += nw) {
        const size_t row_off  = ((size_t)n * (size_t)K + (size_t)k0) * 2u;
        const uint16_t *w_row = (const uint16_t *)(blk_u8 + row_off);
        uint16_t *dst_f16     = p->tmp_w_f16 + (size_t)n * kt_pad64;
        if (kt == kt_pad64 && (((uintptr_t)w_row) & 127u) == 0u) {
            sw[n] = q4_hvx_bf16_row_to_f16_scaled_v81(w_row, dst_f16, kt) * p->inv_sh;
        } else {
            /* Zero-scalar-VTCM staging for K%64==32 (e.g. WanVAE K=864, 96) & 64B-aligned rows */
            uint8_t *src_ddr;
            if (blk_aligned128) {
                const size_t al_off   = row_off & ~(size_t)127u;
                const size_t lead_b   = row_off - al_off;
                const size_t end_off  = row_off + (size_t)kt * 2u;
                const size_t al_end   = (end_off + 127u) & ~(size_t)127u;
                const uint32_t n_vecs = (uint32_t)((al_end - al_off) >> 7);
                q4_hvx_copy_vecs_v81(stage_a, blk_u8 + al_off, n_vecs);
                if (lead_b != 0u) {
                    memcpy(stage_b, stage_a + lead_b, (size_t)kt * 2u);
                    src_ddr = stage_b;
                } else {
                    src_ddr = stage_a;
                }
            } else {
                memcpy(stage_b, w_row, (size_t)kt * 2u);
                src_ddr = stage_b;
            }
            if (kt_pad64 > kt) {
                memset(src_ddr + (size_t)kt * 2u, 0, (size_t)(kt_pad64 - kt) * 2u);
            }
            sw[n] = q4_hvx_bf16_row_to_f16_scaled_v81((const uint16_t *)src_ddr, dst_f16, kt_pad64)
                    * p->inv_sh;
        }
    }
}

static inline void img_bf16_pack_crots(const img_bf16_pipe_t *p, uint32_t hslot,
                                       uint32_t ki, uint32_t wid, uint32_t nw) {
    const uint32_t kt_pad64     = p->kt_pad64_arr[ki];
    const uint32_t n_k64        = kt_pad64 >> 6;
    const uint32_t n_tasks      = n_k64 * 2u;
    const uint32_t row_stride_b = kt_pad64 * 2u;
    const size_t   whb          = (size_t)32u * (size_t)kt_pad64 * 2u;
    void *kt_tmp = (void *)q4_img_session_worker_scr(p->sess, wid);
    for (uint32_t task = wid; task < n_tasks; task += nw) {
        const uint32_t half   = task & 1u;
        const uint32_t kc_idx = task >> 1;
        const uint16_t *src32 = p->tmp_w_f16 + (size_t)half * 32u * kt_pad64 + (size_t)kc_idx * 64u;
        uint8_t *dst_c0 = p->wgt_crot[hslot] + (size_t)half * whb
                          + (size_t)(kc_idx * 2u) * 2048u;
        q4_hvx_pack_kt_32x64_crot_v81(src32, row_stride_b, dst_c0, dst_c0 + 2048u, kt_tmp);
    }
}

/* Parallel L1D-hot croton unpack + L2 y_acc_blk + write-once FP32 epilogue (0 strided Y RMW!). */
static inline void img_bf16_epi_rows(const img_bf16_pipe_t *p, uint32_t b_global,
                                     uint32_t hslot, uint32_t sc_slot, uint32_t ki,
                                     uint32_t wid, uint32_t nw) {
    const float   *sw        = p->sw_rows[sc_slot];
    const float   *sx_ki     = p->sx_all + (size_t)(ki * p->n_m) * 32u;
    const uint8_t *out_base  = p->out_crot[hslot];
    const int      use_l2    = (p->n_kt_pass > 1u && p->y_acc_blk != NULL) ? 1 : 0;
    const int      is_end_ki = (ki + 1u == p->n_kt_pass) ? 1 : 0;
    const int      do_acc_y  = (p->k_pass > 0u || p->orig_accum) ? 1 : 0;
    const uint32_t n0        = b_global << 6;
    const float   *bias_n0   = (is_end_ki && p->is_last_k_pass && p->bias_ddr)
                             ? (p->bias_ddr + n0) : NULL;
    const int      do_swiglu = (is_end_ki && p->is_last_k_pass && p->swiglu_inplace) ? 1 : 0;
    const int      do_gelu   = (is_end_ki && p->is_last_k_pass && p->gelu_approx) ? 1 : 0;
    uint8_t       *scr       = q4_img_session_worker_scr(p->sess, wid);
    uint16_t      *o_loc     = (uint16_t *)(scr +    0u); /* 4 KiB L1D */
    float         *f_loc     = (float    *)(scr + 4096u); /* 256 B L1D */
    float         *Y_n0;
    uint32_t       y_str;
    if (p->y_split_stride > 0u) {
        const uint32_t seg = n0 / p->y_split_stride;
        const uint32_t col = n0 - seg * p->y_split_stride;
        Y_n0  = p->Y_split_mbase[seg] + col;
        y_str = p->y_split_stride;
    } else {
        Y_n0  = p->Y_mbase + n0;
        y_str = p->y_stride;
    }

    if (p->n_m >= nw) {
        for (uint32_t mi = wid; mi < p->n_m; mi += nw) {
            q4_hmx_unpack_out_32x64_hf_v81(out_base + (size_t)mi * 4096u, o_loc, 64u);
            const float *sx_m = sx_ki + (size_t)mi * 32u;
            float       *ym   = Y_n0 + (size_t)(mi * 32u) * y_str;
            const uint32_t mb = p->mb[mi];
            for (uint32_t r = 0u; r < mb; r++) {
                float *dst = ym + (size_t)r * y_str;
                if (use_l2) {
                    float *acc_r = p->y_acc_blk + (size_t)(mi * 32u + r) * 64u;
                    q4_hvx_f16_unscale_64_v81(acc_r, o_loc + (size_t)r * 64u,
                                              sw, sx_m[r], (ki > 0u) ? 1u : 0u);
                    if (is_end_ki) {
                        img_flush_row64_f32(dst, acc_r, bias_n0, do_acc_y, do_swiglu, do_gelu);
                    }
                } else if (do_swiglu || do_gelu || bias_n0 != NULL) {
                    q4_hvx_f16_unscale_64_v81(f_loc, o_loc + (size_t)r * 64u,
                                              sw, sx_m[r], 0u);
                    img_flush_row64_f32(dst, f_loc, bias_n0, do_acc_y, do_swiglu, do_gelu);
                } else {
                    q4_hvx_f16_unscale_64_v81(dst, o_loc + (size_t)r * 64u,
                                              sw, sx_m[r], (uint32_t)do_acc_y);
                }
            }
        }
        return;
    }

    uint32_t tot_rows = 0u;
    for (uint32_t mi = 0u; mi < p->n_m; mi++) tot_rows += p->mb[mi];
    uint32_t cached_mi = ~0u;
    for (uint32_t idx = wid; idx < tot_rows; idx += nw) {
        uint32_t mi = 0u;
        uint32_t r  = idx;
        while (mi + 1u < p->n_m && r >= p->mb[mi]) {
            r -= p->mb[mi];
            mi++;
        }
        if (mi != cached_mi) {
            q4_hmx_unpack_out_32x64_hf_v81(out_base + (size_t)mi * 4096u, o_loc, 64u);
            cached_mi = mi;
        }
        const float *sx_m = sx_ki + (size_t)mi * 32u;
        float       *dst  = Y_n0 + (size_t)(mi * 32u + r) * y_str;
        if (use_l2) {
            float *acc_r = p->y_acc_blk + (size_t)(mi * 32u + r) * 64u;
            q4_hvx_f16_unscale_64_v81(acc_r, o_loc + (size_t)r * 64u,
                                      sw, sx_m[r], (ki > 0u) ? 1u : 0u);
            if (is_end_ki) {
                img_flush_row64_f32(dst, acc_r, bias_n0, do_acc_y, do_swiglu, do_gelu);
            }
        } else if (do_swiglu || do_gelu || bias_n0 != NULL) {
            q4_hvx_f16_unscale_64_v81(f_loc, o_loc + (size_t)r * 64u,
                                      sw, sx_m[r], 0u);
            img_flush_row64_f32(dst, f_loc, bias_n0, do_acc_y, do_swiglu, do_gelu);
        } else {
            q4_hvx_f16_unscale_64_v81(dst, o_loc + (size_t)r * 64u,
                                      sw, sx_m[r], (uint32_t)do_acc_y);
        }
    }
}

static inline int img_dma_kick_bf16_chunk(const img_bf16_pipe_t *p, uint32_t cslot,
                                          uint32_t b0, uint32_t bc) {
    uint32_t nbytes = (uint32_t)((size_t)bc * p->blk64_bytes);
    uint64_t src_va = p->src_va64 + (uint64_t)b0 * (uint64_t)p->blk64_bytes;
    if (p->is_va40) {
        return q4_dma_copy_async_1d_va64(p->dma, cslot, p->vbuf[cslot], src_va, nbytes, 1);
    }
    return q4_dma_copy_async_1d(p->dma, cslot, p->vbuf[cslot],
                                (const void *)(uintptr_t)src_va, nbytes, 1);
}

static void img_bf16_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    img_bf16_pipe_t *p = (img_bf16_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t n_kt    = p->n_kt_pass;
    uint32_t seq = 0u;

    for (uint32_t ci = 0u; ci < p->n_chunks; ci++) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        const uint32_t b0    = ci * p->chunk_b;
        const uint32_t bc    = (b0 + p->chunk_b <= p->n_blk64) ? p->chunk_b : (p->n_blk64 - b0);
        const uint32_t cslot = ci & 1u;
        const uint8_t *vcur  = NULL;
        if (p->use_udma) {
            if (wid == 0u) {
                (void)q4_dma_wait_all(p->dma);
                if (ci + 1u < p->n_chunks) {
                    uint32_t nb0 = (ci + 1u) * p->chunk_b;
                    uint32_t nbc = (nb0 + p->chunk_b <= p->n_blk64) ? p->chunk_b : (p->n_blk64 - nb0);
                    int drc = img_dma_kick_bf16_chunk(p, cslot ^ 1u, nb0, nbc);
                    if (drc != Q4_OK) __atomic_store_n(&p->hmx_err, drc, __ATOMIC_RELEASE);
                }
            }
            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
            vcur = p->vbuf[cslot];
        } else {
            vcur = (const uint8_t *)(uintptr_t)(p->src_va64 + (uint64_t)b0 * (uint64_t)p->blk64_bytes);
        }

        const uint32_t total_st = bc * n_kt;
        if (n_other == 0u) {
            uint32_t si = 0u, ki = 0u;
            for (uint32_t st = 0u; st < total_st; st++) {
                img_bf16_prep_rows(p, vcur, si, b0 + si, ki, 0u, 0u, 1u);
                img_bf16_pack_crots(p, 0u, ki, 0u, 1u);
                p->hmx_args[0].ki = ki;
                int hrc = q4_img_session_hmx_submit(p->sess, img_gemm_bf16_hmx_cb,
                                                    (void *)&p->hmx_args[0]);
                if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(p->sess);
                if (hrc != Q4_OK) { p->hmx_err = hrc; break; }
                img_bf16_epi_rows(p, b0 + si, 0u, 0u, ki, 0u, 1u);
                if (++ki == n_kt) { ki = 0u; si++; }
            }
            continue;
        }

        /* Prime step 0 (si=0, ki=0) -> hslot=0, sc_slot=0 */
        img_bf16_prep_rows(p, vcur, 0u, b0, 0u, 0u, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        img_bf16_pack_crots(p, 0u, 0u, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;

        uint32_t si = 0u, ki = 0u;
        uint32_t si_p = 0u, ki_p = 0u;
        uint32_t sc_cur = 0u, sc_prev = 2u, sc_next = 1u;

        for (uint32_t st = 0u; st < total_st; st++) {
            const uint32_t cur = st & 1u;
            const uint32_t nxt = cur ^ 1u;
            uint32_t si_n = si;
            uint32_t ki_n = ki + 1u;
            if (ki_n == n_kt) { ki_n = 0u; si_n++; }

            int sub_rc = Q4_OK;
            if (wid == 0u) {
                p->hmx_args[cur].ki = ki;
                sub_rc = q4_img_session_hmx_submit(p->sess, img_gemm_bf16_hmx_cb,
                                                   (void *)&p->hmx_args[cur]);
            }
            if (st + 1u < total_st) {
                img_bf16_prep_rows(p, vcur, si_n, b0 + si_n, ki_n, sc_next, wid, nw);
                if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
                img_bf16_pack_crots(p, nxt, ki_n, wid, nw);
            }
            if (st > 0u) {
                img_bf16_epi_rows(p, b0 + si_p, nxt, sc_prev, ki_p, wid, nw);
            }
            if (wid == 0u) {
                int wrc = (sub_rc == Q4_OK) ? q4_img_session_hmx_wait(p->sess) : sub_rc;
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

            si_p = si; ki_p = ki;
            si = si_n; ki = ki_n;
            sc_prev = sc_cur;
            sc_cur  = sc_next;
            sc_next = (sc_next == 2u) ? 0u : (sc_next + 1u);
        }
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        img_bf16_epi_rows(p, b0 + si_p, (total_st - 1u) & 1u, sc_prev, ki_p, wid, nw);
        if (ci + 1u < p->n_chunks) {
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        }
    }
}

static int img_gemm_bf16_hmx(q4_img_session_t *sess, const q4_img_weight_ref_t *w,
                             const float *X, float *Y, float *const y_split[3],
                             uint32_t y_split_stride, uint32_t M, uint32_t y_stride,
                             int orig_accum, float epilogue_mul, int prescale_1_16,
                             int swiglu_inplace, int gelu_approx, const float *bias_ddr,
                             uint64_t override_scales_va64) {
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_img_session_dma(sess);
    if (!vtcm || !vtcm->overlay_base || !q4_img_session_hmx_available(sess)) {
        return Q4_ERR_HMX_LOCK;
    }
    const uint32_t K       = w->k_cols;
    const uint32_t N       = w->n_rows;
    const uint32_t n_blk64 = N >> 6;
    if (n_blk64 == 0u) return Q4_OK;

    const int      is_fp8      = (w->qtype == Q4_IMG_QT_FP8_E4M3) ? 1 : 0;
    const uint32_t kt_mask     = is_fp8 ? 63u : 31u;
    if ((K & kt_mask) != 0u) return Q4_ERR_INVALID_ARG;
    const uint32_t fp8_sg      = is_fp8 ? w->scale_group : 0u;
    if (is_fp8 && fp8_sg != 0u && fp8_sg != 64u) return Q4_ERR_INVALID_ARG;

    const size_t blk64_bytes = is_fp8 ? ((size_t)64u * (size_t)K)
                                      : ((size_t)64u * (size_t)K * 2u);
    const int    want_udma   = (dma && dma->udma_enabled) ? 1 : 0;
    if (w->is_va40 && !want_udma) return Q4_ERR_DMA_FAULT;

    float       *fp8_sc_alloc = NULL;
    const float *fp8_scales   = NULL;
    if (is_fp8) {
        const uint64_t sc_va64  = (override_scales_va64 != 0ULL)
                                ? override_scales_va64
                                : (w->base_va64 + (((uint64_t)N * (uint64_t)K + 127ULL) & ~127ULL));
        const size_t   sc_count = (fp8_sg == 64u) ? ((size_t)N * (K >> 6)) : (size_t)N;
        if (w->is_va40) {
            fp8_sc_alloc = (float *)img_alloc_aligned(128u, sc_count * sizeof(float));
            if (!fp8_sc_alloc) return Q4_ERR_INTERNAL;
            int sc_rc = img_read_va40_to_ddr(sess, sc_va64,
                                             fp8_sc_alloc, sc_count * sizeof(float));
            if (sc_rc != Q4_OK) { free(fp8_sc_alloc); return sc_rc; }
            fp8_scales = fp8_sc_alloc;
        } else {
            fp8_scales = (const float *)(uintptr_t)sc_va64;
        }
    }

    q4_img_gemm_vtcm_layout_t *vlay =
        (q4_img_gemm_vtcm_layout_t *)img_alloc_aligned(64u, sizeof(*vlay));
    q4_img_gemm_vtcm_layout_t *cand =
        (q4_img_gemm_vtcm_layout_t *)img_alloc_aligned(64u, sizeof(*cand));
    if (!vlay || !cand) { free(cand); free(vlay); free(fp8_sc_alloc); return Q4_ERR_INTERNAL; }

    /* Cost-model optimal #894 VTCM planner:
     * minimizes (dma_mult = n_m_batches * n_k_passes, n_m_batches, -k_tile, -chunk_b). */
    const uint32_t m_tiles          = (M + 31u) >> 5;
    const uint32_t kt_cands_bf16[6] = { 1024u, 512u, 256u, 128u, 64u, 32u };
    const uint32_t kt_cands_fp8[5]  = { 1024u, 512u, 256u, 128u, 64u };
    const uint32_t kt_cands_g64[1]  = { 64u };
    const uint32_t *kt_cands        = (is_fp8 && fp8_sg == 64u) ? kt_cands_g64
                                    : (is_fp8 ? kt_cands_fp8 : kt_cands_bf16);
    const int       n_kt_cands      = (is_fp8 && fp8_sg == 64u) ? 1
                                    : (is_fp8 ? 5 : 6);
    const uint32_t  tier            = q4_img_vtcm_tier(vtcm->overlay_bytes);
    const uint32_t  max_b_cap       = (tier >= Q4_IMG_VTCM_TIER_12M) ? 8u
                                    : ((tier >= Q4_IMG_VTCM_TIER_8M) ? 4u : 2u);
    const size_t    vbuf_cap        = (tier >= Q4_IMG_VTCM_TIER_12M) ? (2u * 1024u * 1024u)
                                    : ((tier >= Q4_IMG_VTCM_TIER_8M) ? (1u * 1024u * 1024u)
                                                                     : (512u * 1024u));
    const uint32_t  nm_cands[14]    = { 48u, 36u, 32u, 28u, 24u, 20u, 16u, 12u, 10u, 8u, 6u, 4u, 2u, 1u };

    int      planned   = 0;
    uint32_t best_dma  = 0xFFFFFFFFu;
    uint32_t best_mb   = 0xFFFFFFFFu;
    uint32_t best_kt   = 0u;
    uint32_t best_chkb = 0u;
    uint32_t prev_kt   = 0u;

    for (int ki = 0; ki < n_kt_cands; ki++) {
        uint32_t kt = kt_cands[ki];
        if (kt > K) kt = K;
        if ((kt & kt_mask) != 0u || kt == prev_kt) continue;
        prev_kt = kt;

        const uint32_t n_kt_full = (K + kt - 1u) / kt;
        const uint32_t n_kt_hi   = (n_kt_full <= Q4_IMG_GEMM_MAX_K_TILES)
                                 ? n_kt_full : Q4_IMG_GEMM_MAX_K_TILES;
        const uint32_t nkt_opts[2] = { n_kt_hi, 1u };
        const int      n_nkt_opts  = (n_kt_hi > 1u) ? 2 : 1;

        for (int nki = 0; nki < n_nkt_opts; nki++) {
            const uint32_t n_kt       = nkt_opts[nki];
            const uint32_t n_k_passes = (n_kt_full + n_kt - 1u) / n_kt;
            if (swiglu_inplace && n_k_passes > 1u) continue;
            uint32_t prev_nm = 0u;
            for (int nmi = 0; nmi < 14; nmi++) {
                uint32_t nm = nm_cands[nmi];
                if (nm > m_tiles) nm = m_tiles;
                if (nm == 0u || nm == prev_nm) continue;
                prev_nm = nm;
                if ((size_t)nm * (size_t)n_kt > Q4_IMG_GEMM_MAX_ACT_SLOTS) continue;

                const uint32_t n_m_batches = (m_tiles + nm - 1u) / nm;
                const uint32_t dma_mult    = n_m_batches * n_k_passes;
                if (planned) {
                    if (dma_mult > best_dma) continue;
                    if (dma_mult == best_dma && n_m_batches > best_mb) continue;
                    if (dma_mult == best_dma && n_m_batches == best_mb && kt < best_kt) continue;
                }

                uint32_t max_b = 1u;
                if (want_udma) {
                    max_b = (n_blk64 < max_b_cap) ? n_blk64 : max_b_cap;
                    while (max_b > 1u && (size_t)max_b * blk64_bytes > vbuf_cap) max_b--;
                }
                for (uint32_t try_b = max_b; try_b >= 1u; try_b = (try_b > 1u) ? 1u : 0u) {
                    size_t raw_slot = want_udma ? ((size_t)try_b * blk64_bytes) : 0u;
                    if (!q4_img_gemm_plan_vtcm_k(cand, (uintptr_t)vtcm->overlay_base,
                                                 vtcm->overlay_bytes, kt, nm, n_kt,
                                                 1, raw_slot, want_udma, 0u)) {
                        if (!want_udma) break;
                        continue;
                    }
                    if (w->is_va40 && !cand->use_udma) {
                        if (!want_udma) break;
                        continue;
                    }
                    if (want_udma && !cand->use_udma && try_b > 1u) continue;
                    uint32_t chkb = cand->use_udma
                                  ? (uint32_t)(cand->vbuf_slot_bytes / blk64_bytes) : n_blk64;
                    if (cand->use_udma && chkb == 0u) {
                        if (!want_udma) break;
                        continue;
                    }
                    int better = 0;
                    if (!planned) better = 1;
                    else if (dma_mult < best_dma) better = 1;
                    else if (dma_mult == best_dma && n_m_batches < best_mb) better = 1;
                    else if (dma_mult == best_dma && n_m_batches == best_mb && kt > best_kt) better = 1;
                    else if (dma_mult == best_dma && n_m_batches == best_mb && kt == best_kt &&
                             chkb > best_chkb) better = 1;
                    if (better) {
                        *vlay     = *cand;
                        planned   = 1;
                        best_dma  = dma_mult;
                        best_mb   = n_m_batches;
                        best_kt   = kt;
                        best_chkb = chkb;
                    }
                    break; /* largest try_b that fit for this (kt, n_kt, nm) */
                }
            }
        }
    }
    free(cand);
    if (!planned) { free(vlay); free(fp8_sc_alloc); return Q4_ERR_OOM_VTCM; }

    /* Initialize HMX FP16 identity bias in DDR and HVX-copy to VTCM (0 scalar VTCM!) */
    uint32_t bias_id_ddr[64] __attribute__((aligned(128)));
    for (uint32_t i = 0u; i < 32u; i++) bias_id_ddr[i] = 0x00003C00u; /* scale=1.0, bias=0.0 */
    for (uint32_t i = 32u; i < 64u; i++) bias_id_ddr[i] = 0u;         /* MUST be 0! */
    uint32_t *bias_id_vtcm = (uint32_t *)(vtcm->overlay_base + vlay->off_bias[0]);
    q4_hvx_copy_vecs_v81(bias_id_vtcm, bias_id_ddr, 2u);

    const uint32_t kt_max       = vlay->k_tile;
    const uint32_t kt_max_pad64 = (kt_max + 63u) & ~63u;
    const uint32_t nm_max       = vlay->n_m_slots;
    const uint32_t nkt_max      = vlay->n_k_tiles;
    const uint32_t chunk_b      = vlay->use_udma
                                ? (uint32_t)(vlay->vbuf_slot_bytes / blk64_bytes) : n_blk64;
    if (vlay->use_udma && chunk_b == 0u) { free(vlay); free(fp8_sc_alloc); return Q4_ERR_OOM_VTCM; }

    /* Zero tmp_a_rm and zero tmp_o_all; L2-resident y_acc_blk eliminates strided Y RMW! */
    uint16_t *tmp_w_f16 = (uint16_t *)img_alloc_aligned(128u, (size_t)64u * kt_max_pad64 * 2u);
    float    *sx_all    = (float    *)img_alloc_aligned(128u, (size_t)nkt_max * nm_max * 32u * sizeof(float));
    float    *sw_all    = (float    *)img_alloc_aligned(128u, (size_t)3u * 64u * sizeof(float));
    float    *y_acc_blk = (nkt_max > 1u)
                        ? (float *)img_alloc_aligned(128u, (size_t)nm_max * 32u * 64u * sizeof(float))
                        : NULL;
    img_bf16_act_pack_job_t *apj  = (img_bf16_act_pack_job_t *)img_alloc_aligned(64u, sizeof(*apj));
    img_bf16_pipe_t         *pipe = (img_bf16_pipe_t         *)img_alloc_aligned(64u, sizeof(*pipe));
    if (!tmp_w_f16 || !sx_all || !sw_all || !apj || !pipe || (nkt_max > 1u && !y_acc_blk)) {
        free(fp8_sc_alloc); free(vlay); free(y_acc_blk);
        free(tmp_w_f16); free(sx_all); free(sw_all); free(apj); free(pipe);
        return Q4_ERR_INTERNAL;
    }

    const uint32_t k_pass_span = nkt_max * kt_max;
    int rc = Q4_OK;
    for (uint32_t m_base = 0u; m_base < M && rc == Q4_OK; m_base += nm_max * 32u) {
        uint32_t rem_m = M - m_base;
        uint32_t n_m   = (rem_m + 31u) >> 5;
        if (n_m > nm_max) n_m = nm_max;
        uint32_t mb[Q4_IMG_GEMM_MAX_M_SLOTS];
        for (uint32_t mi = 0u; mi < n_m; mi++) {
            uint32_t r_left = rem_m - mi * 32u;
            mb[mi] = (r_left >= 32u) ? 32u : r_left;
        }

        for (uint32_t k_pass = 0u; k_pass < K && rc == Q4_OK; k_pass += k_pass_span) {
            uint32_t n_kt_pass = 0u;
            uint32_t k0_arr[Q4_IMG_GEMM_MAX_K_TILES];
            uint32_t kt_arr[Q4_IMG_GEMM_MAX_K_TILES];
            uint32_t kt_pad64_arr[Q4_IMG_GEMM_MAX_K_TILES];
            for (uint32_t k0 = k_pass; k0 < K && n_kt_pass < nkt_max; k0 += kt_max) {
                uint32_t kt = (k0 + kt_max <= K) ? kt_max : (K - k0);
                k0_arr[n_kt_pass]       = k0;
                kt_arr[n_kt_pass]       = kt;
                kt_pad64_arr[n_kt_pass] = (kt + 63u) & ~63u;
                n_kt_pass++;
            }

            /* 1. Single-dispatch L1D-hot scale+pack of ALL (n_kt_pass x n_m) activation tiles */
            memset(apj, 0, sizeof(*apj));
            apj->sess          = sess;
            apj->X             = X;
            apj->sx_all        = sx_all;
            apj->m_base        = m_base;
            apj->n_m           = n_m;
            apj->k_cols        = K;
            apj->n_kt_pass     = n_kt_pass;
            apj->prescale_1_16 = prescale_1_16;
            for (uint32_t mi = 0u; mi < n_m; mi++) apj->mb[mi] = mb[mi];
            for (uint32_t ki = 0u; ki < n_kt_pass; ki++) {
                apj->k0_arr[ki]       = k0_arr[ki];
                apj->kt_arr[ki]       = kt_arr[ki];
                apj->kt_pad64_arr[ki] = kt_pad64_arr[ki];
                for (uint32_t mi = 0u; mi < n_m; mi++) {
                    apj->act_crot[ki * n_m + mi] =
                        vtcm->overlay_base + vlay->off_act[ki * nm_max + mi];
                }
            }
            q4_img_pool_dispatch(sess, img_bf16_act_pack_worker, apj);

            /* 2. Stream weights ONCE per M-batch (ci-outer / k0-inner) overlapping uDMA + HVX + HMX */
            memset(pipe, 0, sizeof(*pipe));
            pipe->sess            = sess;
            pipe->dma             = dma;
            pipe->src_va64        = w->base_va64;
            pipe->is_va40         = (int)(w->is_va40 != 0u);
            pipe->use_udma        = vlay->use_udma;
            pipe->is_fp8          = is_fp8;
            pipe->fp8_scale_group = fp8_sg;
            pipe->fp8_scales      = fp8_scales;
            pipe->vbuf[0]         = vlay->use_udma ? (vtcm->overlay_base + vlay->off_vbuf[0]) : NULL;
            pipe->vbuf[1]         = vlay->use_udma ? (vtcm->overlay_base + vlay->off_vbuf[1]) : NULL;
            for (uint32_t ki = 0u; ki < n_kt_pass; ki++) {
                pipe->k0_arr[ki]       = k0_arr[ki];
                pipe->kt_arr[ki]       = kt_arr[ki];
                pipe->kt_pad64_arr[ki] = kt_pad64_arr[ki];
                for (uint32_t mi = 0u; mi < n_m; mi++) {
                    pipe->act_crot[ki * n_m + mi] =
                        vtcm->overlay_base + vlay->off_act[ki * nm_max + mi];
                }
            }
            pipe->wgt_crot[0]     = vtcm->overlay_base + vlay->off_wgt[0];
            pipe->wgt_crot[1]     = vtcm->overlay_base + vlay->off_wgt[1];
            pipe->out_crot[0]     = vtcm->overlay_base + vlay->off_out[0];
            pipe->out_crot[1]     = vtcm->overlay_base + vlay->off_out[1];
            pipe->bias_id         = bias_id_vtcm;
            pipe->tmp_w_f16       = tmp_w_f16;
            pipe->sx_all          = sx_all;
            pipe->sw_rows[0]      = sw_all +   0u;
            pipe->sw_rows[1]      = sw_all +  64u;
            pipe->sw_rows[2]      = sw_all + 128u;
            if (y_split && y_split_stride > 0u) {
                pipe->Y_split_mbase[0] = y_split[0] + (size_t)m_base * y_split_stride;
                pipe->Y_split_mbase[1] = y_split[1] + (size_t)m_base * y_split_stride;
                pipe->Y_split_mbase[2] = y_split[2] + (size_t)m_base * y_split_stride;
                pipe->y_split_stride   = y_split_stride;
            } else {
                pipe->Y_mbase          = Y + (size_t)m_base * y_stride;
            }
            pipe->y_acc_blk       = (n_kt_pass > 1u) ? y_acc_blk : NULL;
            pipe->bias_ddr        = bias_ddr;
            pipe->is_last_k_pass  = (k_pass + k_pass_span >= K) ? 1 : 0;
            pipe->swiglu_inplace  = swiglu_inplace;
            pipe->gelu_approx     = gelu_approx;
            pipe->k_pass          = k_pass;
            pipe->blk64_bytes     = blk64_bytes;
            pipe->y_stride        = y_stride;
            pipe->k_cols          = K;
            pipe->n_kt_pass       = n_kt_pass;
            pipe->n_blk64         = n_blk64;
            pipe->chunk_b         = chunk_b;
            pipe->n_chunks        = (n_blk64 + chunk_b - 1u) / chunk_b;
            pipe->n_m             = n_m;
            for (uint32_t mi = 0u; mi < n_m; mi++) pipe->mb[mi] = mb[mi];
            pipe->orig_accum      = (uint32_t)(orig_accum != 0);
            pipe->inv_sh          = img_exp2_neg_bias(w->scale_exp_bias) * epilogue_mul;
            pipe->hmx_err         = Q4_OK;
            pipe->hmx_args[0].p     = pipe;
            pipe->hmx_args[0].hslot = 0u;
            pipe->hmx_args[1].p     = pipe;
            pipe->hmx_args[1].hslot = 1u;
            q4_submk_barrier_init(&pipe->bar);

            if (vlay->use_udma) {
                uint32_t bc0 = (chunk_b <= n_blk64) ? chunk_b : n_blk64;
                rc = img_dma_kick_bf16_chunk(pipe, 0u, 0u, bc0);
                if (rc != Q4_OK) break;
            }
            q4_img_pool_dispatch(sess, img_bf16_pipe_worker, pipe);
            if (vlay->use_udma) (void)q4_dma_wait_all(dma);
            if (pipe->hmx_err != Q4_OK) rc = pipe->hmx_err;
        }
    }

    free(fp8_sc_alloc);
    free(y_acc_blk);
    free(pipe);
    free(apj);
    free(sw_all);
    free(sx_all);
    free(tmp_w_f16);
    free(vlay);
    return rc;
}

/* =========================================================================
 * 5B. Wave v1.5.2 + Turbo Wave Hexagon v81/v79 True W8A8 (64x64 U8xS8,
 *     54.8 TOPS) Chained-K FP8_E4M3 / Q8_ROW & Native Q8_G64 with:
 *       - 4x-Interleaved Fused SignXOR + FWHT-64 + Algebraic 1/8-Cancel U8
 *       - Shared VTCM Activation Multi-Output (Ming w1+w3, FLUX.2 linear1)
 *       - Single-Call L+R :nt Epilogue & Quad-Row Hoisted-Const SwiGLU
 *       - 2D K-Slice Hardware uDMA (desc_type=9/10 -> 1.0x DMA at K=10-12K!)
 * ========================================================================= */

#define Q4_IMG_GEMM_MAX_MULTI_OUTS 4u

/* Local 2D K-slice uDMA helper (ZERO edits to dsp/dma_engine.c!):
 *   - 1D contiguous fast path delegates to q4_dma_copy_async_1d_va64.
 *   - True 2D K-slice (src_stride > row_size) uses q4_udma_desc2d_v81_t with
 *     desc_type=10 (40-bit VA, v81+) or desc_type=9 (32-bit VA, v75/v79/v81),
 *     full L1+L2 FLUSH_INVALIDATE + release:at + Q6_dmstart_A.
 *   - Q4_IMG_SIM_BUILD / non-uDMA uses exact row-by-row memcpy (32-bit VA). */
static int img_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                                      uint64_t src_va64, uint32_t row_size, uint32_t nrows,
                                      uint32_t src_stride, uint32_t dst_stride, int bypass_l2) {
    if (!d || !dst_vtcm || src_va64 == 0ULL || row_size == 0u || nrows == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (nrows == 1u || (src_stride == row_size && dst_stride == row_size)) {
        const uint64_t tot = (uint64_t)row_size * (uint64_t)nrows;
        if (tot > (uint64_t)Q4_UDMA_VA40_MAX_BYTES) return Q4_ERR_DMA_FAULT;
        return q4_dma_copy_async_1d_va64(d, slot, dst_vtcm, src_va64, (uint32_t)tot, bypass_l2);
    }
    const int is_ext40 = ((src_va64 >> 32) != 0ULL) ? 1 : 0;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
    if (is_ext40) return Q4_ERR_DMA_FAULT;
#endif
    if (is_ext40 && (src_va64 >> 40) != 0ULL) return Q4_ERR_DMA_FAULT;

#if defined(__hexagon__) && !defined(Q4_IMG_SIM_BUILD)
    if (d->backend == Q4_DMA_BACKEND_UDMA && d->desc_ring != NULL && slot < d->max_descs &&
        row_size <= 0x00FFFFFFu && nrows <= 0xFFFFu &&
        src_stride <= 0x00FFFFFFu && dst_stride <= 0x00FFFFFFu) {
        q4_udma_desc2d_v81_t *desc =
            (q4_udma_desc2d_v81_t *)((uint8_t *)d->desc_ring + (size_t)slot * 64u);
        memset(desc, 0, sizeof(*desc));
        desc->next       = 0u;
        desc->dst_stride = dst_stride & 0x00FFFFFFu;
        desc->desc_size  = 1u; /* 2D 32-byte descriptor */
        desc->dst_comp   = 0u;
        desc->src_comp   = 0u;
        desc->dst_bypass = 0u; /* dst is VTCM */
        desc->src_bypass = bypass_l2 ? 1u : 0u;
        desc->order      = 0u;
        desc->done       = 0u;
        desc->src        = (uint32_t)(src_va64 & 0xFFFFFFFFULL);
        desc->dst        = (uint32_t)(uintptr_t)dst_vtcm;
        desc->desc_type  = is_ext40 ? Q4_UDMA_DESC_TYPE_2D_VA40 : 9u;
        desc->src_upper  = is_ext40 ? (uint32_t)((src_va64 >> 32) & 0xFFULL) : 0u;
        desc->dst_upper  = 0u;
        desc->allocation = 0u;
        desc->reserved0  = 0u;
        desc->transform  = 0u;
        desc->row_size   = row_size & 0x00FFFFFFu;
        desc->nrows_lo   = nrows & 0xFFu;
        desc->nrows_hi   = (nrows >> 8) & 0xFFu;
        desc->src_stride = src_stride & 0x00FFFFFFu;
        desc->offset     = 0u;
        desc->reserved1  = 0u;
        (void)qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)desc, (qurt_size_t)64u,
                                   QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        __asm__ volatile(" release(%0):at" : : "r"(desc) : "memory");
        Q6_dmstart_A(desc);
        return Q4_OK;
    }
#endif
    if (is_ext40) return Q4_ERR_DMA_FAULT;
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src_va64;
    uint8_t       *dp = (uint8_t *)dst_vtcm;
    for (uint32_t r = 0u; r < nrows; r++) {
        memcpy(dp + (size_t)r * dst_stride, sp + (size_t)r * src_stride, row_size);
    }
    return Q4_OK;
}

typedef struct {
    q4_img_session_t *sess;
    const float      *X;
    uint8_t          *act_crot[Q4_IMG_GEMM_MAX_ACT_SLOTS];
    float            *sx_all;        /* [n_kt_pass * n_m64 * 64 * sx_row_stride] */
    uint32_t          sx_row_stride; /* 1 (FP8/Q8_ROW chained-K) or ng_max (Q8_G64) */
    uint32_t          m_base;
    uint32_t          n_m64;
    uint32_t          mb[Q4_IMG_GEMM_MAX_M_SLOTS];
    uint32_t          k_cols;
    uint32_t          n_kt_pass;
    uint32_t          k0_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          kt_arr[Q4_IMG_GEMM_MAX_K_TILES];
    int               is_g64_q8;
    int               use_fwht;
    uint32_t          fwht_seed;
    uint32_t          fwht_sign_masks[64] __attribute__((aligned(128)));
} img_w8a8_act_pack_job_t;

static void img_w8a8_act_pack_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_w8a8_act_pack_job_t *j = (const img_w8a8_act_pack_job_t *)arg;
    const uint32_t n_m64   = j->n_m64;
    const uint32_t n_slots = j->n_kt_pass * n_m64;
    const uint32_t n_tasks = n_slots * 16u;
    uint8_t *scr     = q4_img_session_worker_scr(j->sess, wid);
    float   *l1_f32  = (float   *)(scr +     0u); /* <= 24 KiB (kt <= 6144) */
    uint8_t *quad_u8 =            (scr + 24576u); /* <= 24 KiB (4 * 6144, end 48 KiB <= 64 KiB) */
    const uint32_t *sm_ptr = (j->use_fwht && j->fwht_seed != 0u) ? j->fwht_sign_masks : NULL;

    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t q    = tid & 15u;
        const uint32_t slot = tid >> 4;
        const uint32_t ki   = (j->n_kt_pass == 1u) ? 0u : (slot / n_m64);
        const uint32_t mi   = (j->n_kt_pass == 1u) ? slot : (slot - ki * n_m64);
        const uint32_t k0   = j->k0_arr[ki];
        const uint32_t kt   = j->kt_arr[ki];
        const uint32_t ng   = kt >> 6;
        const uint32_t m0   = j->m_base + mi * 64u;
        const uint32_t mb   = j->mb[mi];
        float *sx_slot      = j->sx_all + (size_t)slot * 64u * (size_t)j->sx_row_stride;

        for (uint32_t sub = 0u; sub < 4u; sub++) {
            const uint32_t r = q * 4u + sub;
            uint8_t *dst_u8  = quad_u8 + (size_t)sub * kt;
            float   *sx_r    = sx_slot + (size_t)r * j->sx_row_stride;
            if (r < mb) {
                const float *src = j->X + (size_t)(m0 + r) * j->k_cols + k0;
                if (j->use_fwht) {
                    if (j->is_g64_q8) {
                        q4_img_hvx_fwht64_sign_f32_v81(l1_f32, src, sm_ptr, ng);
                        q4_hmx_quant_act_u8_row_v81(l1_f32, ng, dst_u8, sx_r);
                    } else {
                        *sx_r = q4_img_hvx_fwht64_sign_quant_u8_v81(src, dst_u8, l1_f32, sm_ptr, kt);
                    }
                } else if (j->is_g64_q8) {
                    if ((((uintptr_t)src) & 127u) != 0u) {
                        memcpy(l1_f32, src, (size_t)kt * sizeof(float));
                        src = l1_f32;
                    }
                    q4_hmx_quant_act_u8_row_v81(src, ng, dst_u8, sx_r);
                } else {
                    *sx_r = q4_img_hvx_quant_act_u8_tile_v81(src, dst_u8, kt);
                }
            } else {
                memset(dst_u8, 0x80, (size_t)kt);
                if (j->is_g64_q8) memset(sx_r, 0, (size_t)ng * sizeof(float));
                else              *sx_r = 0.0f;
            }
        }
        q4_img_hmx_pack_act_64xK_u8_quad_v81(quad_u8,
                                             j->act_crot[slot] + (size_t)q * 128u,
                                             kt);
    }
}

typedef struct img_fp8_w8a8_pipe_s img_fp8_w8a8_pipe_t;
typedef struct {
    const img_fp8_w8a8_pipe_t *p;
    uint32_t                   hslot;
    uint32_t                   ki;
} img_fp8_w8a8_hmx_arg_t;

struct __attribute__((aligned(64))) img_fp8_w8a8_pipe_s {
    q4_img_session_t *sess;
    q4_dma_ctx_t     *dma;
    uint64_t          src_va64;
    int               is_va40;
    int               use_udma;
    int               is_s8_raw;       /* 0 = FP8_E4M3 (vlut32), 1 = Q8_ROW raw int8 (0 vlut32!) */
    const float      *fp8_scales;      /* DDR FP32 scales[N] */
    uint8_t          *vbuf[2];
    uint8_t          *act_crot[Q4_IMG_GEMM_MAX_ACT_SLOTS]; /* [ki * n_m64 + mi] */
    uint8_t          *wgt_crot[2];
    uint8_t          *out_crot[2];
    uint32_t         *bias_buf[2];     /* VTCM [1024 B]: L_hi, L_lo, R_hi, R_lo */
    float            *sx_all;          /* DDR [n_kt_pass * n_m64 * 64] */
    float            *sc_w_eff[3];     /* DDR [3][64] */
    int32_t          *w_sum_part;      /* DDR [2][2][MAX_W][32] = 4 KiB */
    uint32_t         *w_l1_part;       /* DDR [2][2][MAX_W][32] = 4 KiB */
    float            *Y_mbase;
    float            *Y_split_mbase[3];
    uint32_t          y_split_stride;
    float            *y_acc_blk;       /* L2-resident [n_m64*64][64] (n_kt_pass > 1) */
    const float      *bias_ddr;
    int               is_last_k_pass;
    int               swiglu_inplace;
    int               gelu_approx;
    uint32_t          k_pass;
    uint32_t          vbuf_k_stride;   /* active K-slice width inside VTCM vbuf (<= K) */
    size_t            vbuf_blk64_bytes;/* 64 * vbuf_k_stride */
    size_t            blk64_bytes;     /* 64 * K (full DDR block stride) */
    uint32_t          y_stride;
    uint32_t          k_cols;
    uint32_t          n_kt_pass;
    uint32_t          k0_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          kt_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          n_blk64;
    uint32_t          chunk_b;
    uint32_t          n_chunks;
    uint32_t          n_m64;
    uint32_t          mb[Q4_IMG_GEMM_MAX_M_SLOTS];
    uint32_t          orig_accum;
    float             scale_f32;       /* (448.0f / 127.0f) * inv_sh * epilogue_mul */
    int               hmx_err;
    img_fp8_w8a8_hmx_arg_t hmx_args[2];
    q4_submk_barrier_t     bar;
};

/* Pure-HMX Thread-9 callback for chained-K FP8 W8A8 (ZERO HVX instructions!). */
static __attribute__((noinline)) void img_gemm_fp8_w8a8_hmx_cb(void *arg) {
    const img_fp8_w8a8_hmx_arg_t *ha = (const img_fp8_w8a8_hmx_arg_t *)arg;
    const img_fp8_w8a8_pipe_t    *p  = ha->p;
    const uint32_t hslot    = ha->hslot;
    const uint32_t ki       = ha->ki;
    const uint32_t kt       = p->kt_arr[ki];
    const uint8_t  *wc      = p->wgt_crot[hslot];
    const uint32_t *bc      = p->bias_buf[hslot];
    uint8_t        *ob      = p->out_crot[hslot];
    const uint32_t act_base = ki * p->n_m64;
    for (uint32_t mi = 0u; mi < p->n_m64; mi++) {
        q4_img_hmx_gemm_64x64_k_u8s8_dual_v81(p->act_crot[act_base + mi], wc,
                                              ob + (size_t)mi * 8192u, bc, kt);
    }
}

/* Zero-DDR-bounce fused FP8 (vlut32) OR raw S8 (Q8_ROW) -> 32x64 croton pack + HVX sum_w/l1_w */
static inline void img_fp8_w8a8_prep_chunks(const img_fp8_w8a8_pipe_t *p, const uint8_t *vcur,
                                            uint32_t bi, uint32_t ki, uint32_t hslot,
                                            uint32_t wid, uint32_t nw) {
    const uint32_t row_str = p->use_udma ? p->vbuf_k_stride    : p->k_cols;
    const size_t   blk_b   = p->use_udma ? p->vbuf_blk64_bytes : p->blk64_bytes;
    const uint32_t k0      = p->k0_arr[ki];
    const uint32_t col_off = p->use_udma ? (k0 - p->k_pass)    : k0;
    const uint32_t kt      = p->kt_arr[ki];
    const uint32_t n_k64   = kt >> 6;
    const uint32_t n_tasks = n_k64 * 2u;
    const size_t   whb     = (size_t)kt * 32u;
    const uint8_t *blk     = vcur + (size_t)bi * blk_b;
    uint8_t       *wgt_dst = p->wgt_crot[hslot];

    uint8_t      *scr      = q4_img_session_worker_scr(p->sess, wid);
    const size_t  off0     = (((size_t)hslot * 2u + 0u) * (size_t)Q4_IMG_MAX_WORKERS + (size_t)wid) * 32u;
    const size_t  off1     = (((size_t)hslot * 2u + 1u) * (size_t)Q4_IMG_MAX_WORKERS + (size_t)wid) * 32u;
    int32_t      *sum_out0 = p->w_sum_part + off0;
    uint32_t     *l1_out0  = p->w_l1_part  + off0;
    int32_t      *sum_out1 = p->w_sum_part + off1;
    uint32_t     *l1_out1  = p->w_l1_part  + off1;
    memset(sum_out0, 0, 128u);
    memset(l1_out0,  0, 128u);
    memset(sum_out1, 0, 128u);
    memset(l1_out1,  0, 128u);

    /* Turbo Wave 2 Fix #3: Paired 32x128 S8 packer (1x VTCM load pass, 0 HVX stack spills!). */
    if (p->is_s8_raw && (n_k64 & 1u) == 0u && (row_str & 127u) == 0u &&
        ((((uintptr_t)blk | (uintptr_t)col_off) & 127u) == 0u)) {
        void *stage_2k = (void *)(scr + 2048u); /* 2048 B L1D staging */
        const uint32_t n_pair_tasks = n_k64; /* (n_k64 / 2) * 2 halves */
        for (uint32_t tid = wid; tid < n_pair_tasks; tid += nw) {
            const uint32_t half = tid & 1u;
            const uint32_t gp   = tid >> 1;
            const uint8_t *src  = blk + (size_t)half * 32u * row_str + col_off + (size_t)gp * 128u;
            uint8_t       *dst  = wgt_dst + (size_t)half * whb + (size_t)gp * 4096u;
            q4_img_hmx_pack_wgt_32x128_s8_strided_v81((const int8_t *)src, row_str, dst,
                                                      half ? sum_out1 : sum_out0,
                                                      half ? l1_out1  : l1_out0,
                                                      stage_2k);
        }
    } else {
        int32_t  *tmp_sum  = (int32_t  *)(scr + 512u); /* [32] = 128 B */
        uint32_t *tmp_l1   = (uint32_t *)(scr + 640u); /* [32] = 128 B */
        for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
            const uint32_t half = tid & 1u;
            const uint32_t g    = tid >> 1;
            const uint8_t *src  = blk + (size_t)half * 32u * row_str + col_off + (size_t)g * 64u;
            uint8_t       *dst  = wgt_dst + (size_t)half * whb + (size_t)g * 2048u;
            if (p->is_s8_raw) {
                q4_hmx_pack_wgt_32x64_s8_strided_v81((const int8_t *)src, row_str, dst, tmp_sum, tmp_l1);
            } else {
                q4_img_hvx_fp8_to_wgt_32x64_s8_v81(src, row_str, dst, tmp_sum, tmp_l1, g_fp8_to_s8_vlut);
            }
            q4_img_hvx_add_i32x32_v81(half ? sum_out1 : sum_out0, tmp_sum);
            q4_img_hvx_add_i32x32_v81(half ? l1_out1  : l1_out0,  tmp_l1);
        }
    }
}

/* Worker 0 finalizes 2x32 column sum_w/l1_w -> VTCM hilo bias + DDR sc_w_eff (~120 cycles!) */
static inline void img_fp8_w8a8_finish_bias(const img_fp8_w8a8_pipe_t *p, uint32_t b_global,
                                            uint32_t hslot, uint32_t sc_slot, uint32_t nw) {
    uint8_t  *scr0    = q4_img_session_worker_scr(p->sess, 0u);
    int32_t  *tot_sum = (int32_t  *)(scr0 + 1024u);
    uint32_t *tot_l1  = (uint32_t *)(scr0 + 1152u);
    const float *sc64 = p->fp8_scales + (size_t)(b_global << 6);
    float    *sc_out  = p->sc_w_eff[sc_slot];
    uint32_t *b_vtcm  = p->bias_buf[hslot];

    for (uint32_t half = 0u; half < 2u; half++) {
        const size_t base_off = ((size_t)hslot * 2u + (size_t)half) * (size_t)Q4_IMG_MAX_WORKERS * 32u;
        q4_img_hvx_sum_u32_vecs_v81(tot_sum, p->w_sum_part + base_off, nw);
        q4_img_hvx_sum_u32_vecs_v81(tot_l1,  p->w_l1_part  + base_off, nw);
        q4_hvx_fill_i8_bias_hilo_f32_v81(b_vtcm + (size_t)half * 128u,
                                         tot_sum, tot_l1,
                                         sc_out + (size_t)half * 32u,
                                         sc64   + (size_t)half * 32u,
                                         p->scale_f32);
    }
}

/* Parallel 4-row-quad epilogue with single-call :nt store, quad-row SwiGLU, & L2 y_acc_blk */
static inline void img_fp8_w8a8_epi_rows(const img_fp8_w8a8_pipe_t *p, uint32_t b_global,
                                         uint32_t hslot, uint32_t sc_slot, uint32_t ki,
                                         uint32_t wid, uint32_t nw) {
    const float   *sc_w      = p->sc_w_eff[sc_slot];
    const float   *sx_ki     = p->sx_all + (size_t)(ki * p->n_m64) * 64u;
    const uint8_t *out_base  = p->out_crot[hslot];
    const int      use_l2    = (p->n_kt_pass > 1u && p->y_acc_blk != NULL) ? 1 : 0;
    const int      is_end_ki = (ki + 1u == p->n_kt_pass) ? 1 : 0;
    const int      do_acc_y  = (p->k_pass > 0u || p->orig_accum) ? 1 : 0;
    const uint32_t n0        = b_global << 6;
    const float   *bias_n0   = (is_end_ki && p->is_last_k_pass && p->bias_ddr)
                             ? (p->bias_ddr + n0) : NULL;
    const int      do_swiglu = (is_end_ki && p->is_last_k_pass && p->swiglu_inplace) ? 1 : 0;
    const int      do_gelu   = (is_end_ki && p->is_last_k_pass && p->gelu_approx) ? 1 : 0;
    float         *u_quad    = (float *)q4_img_session_worker_scr(p->sess, wid); /* 4 x 64 = 1 KiB */
    float         *Y_n0;
    uint32_t       y_str;
    if (p->y_split_stride > 0u) {
        const uint32_t seg = n0 / p->y_split_stride;
        const uint32_t col = n0 - seg * p->y_split_stride;
        Y_n0  = p->Y_split_mbase[seg] + col;
        y_str = p->y_split_stride;
    } else {
        Y_n0  = p->Y_mbase + n0;
        y_str = p->y_stride;
    }
    const uint32_t y_str_b   = y_str * (uint32_t)sizeof(float);
    const int      y_al128   = ((((uintptr_t)Y_n0 | (uintptr_t)y_str_b) & 127u) == 0u) ? 1 : 0;
    const size_t   y_batch_b = (size_t)p->n_m64 * 64u * (size_t)p->n_blk64 * 64u * sizeof(float);
    const uint32_t nt_bit    = (y_al128 && y_batch_b > 2u * 1024u * 1024u)
                             ? 0x80000000u : 0u;
    const uint32_t dir_flag  = do_acc_y ? 0x40000000u : nt_bit;
    const uint32_t l2_flag   = (ki > 0u) ? 0x40000000u : 0u;
    const uint32_t n_tasks   = p->n_m64 * 16u;

    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t mi = tid >> 4;
        const uint32_t q  = tid & 15u;
        const uint32_t mb = p->mb[mi];
        const uint32_t r0 = q * 4u;
        if (r0 >= mb) continue;

        const uint32_t n_rows = (mb - r0 >= 4u) ? 4u : (mb - r0);
        const float   *sx_m   = sx_ki + (size_t)mi * 64u;
        const uint8_t *om     = out_base + (size_t)mi * 8192u + (size_t)q * 128u;
        float         *y_r0   = Y_n0 + (size_t)(mi * 64u + r0) * y_str;

        if (!use_l2 && !do_swiglu && !do_gelu) {
            /* Turbo Wave 2 Fix #4: single-call quad64 for BOTH :nt overwrite & bit-30 accum! */
            q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, sc_w, sx_m + r0, y_r0,
                                                  y_str_b, n_rows | dir_flag, bias_n0);
            continue;
        }
        if (!use_l2) {
            /* L1D-fused quad64 (+ fused bias!) -> SwiGLU OR gelu_approx (0 extra DDR pass!) */
            q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, sc_w, sx_m + r0, u_quad,
                                                  64u * (uint32_t)sizeof(float), n_rows, bias_n0);
            if (do_swiglu && y_al128) {
                q4_img_hvx_silu_mul_quad64_v81(y_r0, y_str_b, u_quad, NULL, n_rows);
            } else {
                for (uint32_t s = 0u; s < n_rows; s++) {
                    img_flush_row64_f32(y_r0 + (size_t)s * y_str,
                                        u_quad + (size_t)s * 64u, NULL,
                                        do_acc_y, do_swiglu, do_gelu);
                }
            }
            continue;
        }

        /* Multi-kt L2 accumulation path (n_kt_pass > 1): single-call quad64 -> L2 y_acc_blk! */
        float *acc0 = p->y_acc_blk + (size_t)(mi * 64u + r0) * 64u;
        q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, sc_w, sx_m + r0, acc0,
                                              64u * (uint32_t)sizeof(float), n_rows | l2_flag, NULL);
        if (is_end_ki) {
            if (do_swiglu && y_al128) {
                q4_img_hvx_silu_mul_quad64_v81(y_r0, y_str_b, acc0, bias_n0, n_rows);
            } else {
                for (uint32_t s = 0u; s < n_rows; s++) {
                    img_flush_row64_f32(y_r0 + (size_t)s * y_str,
                                        acc0 + (size_t)s * 64u, bias_n0,
                                        do_acc_y, do_swiglu, do_gelu);
                }
            }
        }
    }
}

static inline int img_dma_kick_fp8_w8a8_chunk(const img_fp8_w8a8_pipe_t *p, uint32_t cslot,
                                              uint32_t b0, uint32_t bc) {
    const uint64_t src_va = p->src_va64
                          + (uint64_t)(b0 * 64u) * (uint64_t)p->k_cols
                          + (uint64_t)p->k_pass;
    return img_dma_copy_async_2d_va64(p->dma, cslot, p->vbuf[cslot], src_va,
                                      p->vbuf_k_stride, bc * 64u,
                                      p->k_cols, p->vbuf_k_stride, 1);
}

static void img_fp8_w8a8_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    img_fp8_w8a8_pipe_t *p = (img_fp8_w8a8_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t n_kt    = p->n_kt_pass;
    uint32_t seq = 0u;

    for (uint32_t ci = 0u; ci < p->n_chunks; ci++) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        const uint32_t b0    = ci * p->chunk_b;
        const uint32_t bc    = (b0 + p->chunk_b <= p->n_blk64) ? p->chunk_b : (p->n_blk64 - b0);
        const uint32_t cslot = ci & 1u;
        const uint8_t *vcur  = NULL;
        if (p->use_udma) {
            if (wid == 0u) {
                (void)q4_dma_wait_all(p->dma);
                if (ci + 1u < p->n_chunks) {
                    uint32_t nb0 = (ci + 1u) * p->chunk_b;
                    uint32_t nbc = (nb0 + p->chunk_b <= p->n_blk64) ? p->chunk_b : (p->n_blk64 - nb0);
                    int drc = img_dma_kick_fp8_w8a8_chunk(p, cslot ^ 1u, nb0, nbc);
                    if (drc != Q4_OK) __atomic_store_n(&p->hmx_err, drc, __ATOMIC_RELEASE);
                }
            }
            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
            vcur = p->vbuf[cslot];
        } else {
            vcur = (const uint8_t *)(uintptr_t)(p->src_va64 + (uint64_t)b0 * (uint64_t)p->blk64_bytes);
        }

        const uint32_t total_st = bc * n_kt;
        if (n_other == 0u) {
            uint32_t si = 0u, ki = 0u;
            for (uint32_t st = 0u; st < total_st; st++) {
                img_fp8_w8a8_prep_chunks(p, vcur, si, ki, 0u, 0u, 1u);
                img_fp8_w8a8_finish_bias(p, b0 + si, 0u, 0u, 1u);
                p->hmx_args[0].ki = ki;
                int hrc = q4_img_session_hmx_submit(p->sess, img_gemm_fp8_w8a8_hmx_cb,
                                                    (void *)&p->hmx_args[0]);
                if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(p->sess);
                if (hrc != Q4_OK) { p->hmx_err = hrc; break; }
                img_fp8_w8a8_epi_rows(p, b0 + si, 0u, 0u, ki, 0u, 1u);
                if (++ki == n_kt) { ki = 0u; si++; }
            }
            continue;
        }

        /* Prime step 0 (si=0, ki=0) -> hslot=0 (1 single barrier per step!) */
        img_fp8_w8a8_prep_chunks(p, vcur, 0u, 0u, 0u, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;

        uint32_t si = 0u, ki = 0u;
        uint32_t si_p = 0u, ki_p = 0u;
        uint32_t sc_cur = 0u, sc_prev = 2u, sc_next = 1u;

        for (uint32_t st = 0u; st < total_st; st++) {
            const uint32_t cur = st & 1u;
            const uint32_t nxt = cur ^ 1u;
            uint32_t si_n = si;
            uint32_t ki_n = ki + 1u;
            if (ki_n == n_kt) { ki_n = 0u; si_n++; }

            int sub_rc = Q4_OK;
            if (wid == 0u) {
                img_fp8_w8a8_finish_bias(p, b0 + si, cur, sc_cur, nw);
                p->hmx_args[cur].ki = ki;
                sub_rc = q4_img_session_hmx_submit(p->sess, img_gemm_fp8_w8a8_hmx_cb,
                                                   (void *)&p->hmx_args[cur]);
            }
            if (st > 0u) {
                img_fp8_w8a8_epi_rows(p, b0 + si_p, nxt, sc_prev, ki_p, wid, nw);
            }
            if (st + 1u < total_st) {
                img_fp8_w8a8_prep_chunks(p, vcur, si_n, ki_n, nxt, wid, nw);
            }
            if (wid == 0u) {
                int wrc = (sub_rc == Q4_OK) ? q4_img_session_hmx_wait(p->sess) : sub_rc;
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

            si_p = si; ki_p = ki;
            si = si_n; ki = ki_n;
            sc_prev = sc_cur;
            sc_cur  = sc_next;
            sc_next = (sc_next == 2u) ? 0u : (sc_next + 1u);
        }
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        img_fp8_w8a8_epi_rows(p, b0 + si_p, (total_st - 1u) & 1u, sc_prev, ki_p, wid, nw);
        if (ci + 1u < p->n_chunks) {
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        }
    }
}

static int img_gemm_fp8_w8a8_hmx_multi(q4_img_session_t *sess, const float *X, uint32_t M,
                                       const q4_img_gemm_multi_out_t *outs, uint32_t n_outs,
                                       int use_fwht, int is_s8_raw) {
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_img_session_dma(sess);
    if (!vtcm || !vtcm->overlay_base || !q4_img_session_hmx_available(sess)) {
        return Q4_ERR_HMX_LOCK;
    }
    if (!outs || n_outs == 0u || n_outs > Q4_IMG_GEMM_MAX_MULTI_OUTS) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t K = outs[0].w.k_cols;
    if ((K & 127u) != 0u) return Q4_ERR_INVALID_ARG;
    const size_t blk64_bytes = (size_t)64u * (size_t)K;
    const int    want_udma   = (dma && dma->udma_enabled) ? 1 : 0;

    int      any_swiglu      = 0;
    int      any_va40        = 0;
    int      any_unaligned128 = 0;
    uint32_t max_n_blk64     = 0u;
    for (uint32_t oi = 0u; oi < n_outs; oi++) {
        const q4_img_weight_ref_t *w = &outs[oi].w;
        if (w->k_cols != K || w->scale_group != 0u) return Q4_ERR_INVALID_ARG;
        const uint32_t nb = w->n_rows >> 6;
        if (nb > max_n_blk64) max_n_blk64 = nb;
        if (outs[oi].swiglu_inplace) any_swiglu = 1;
        if (w->is_va40) {
            any_va40 = 1;
            if (!want_udma) return Q4_ERR_DMA_FAULT;
        } else if ((w->base_va64 & 127ULL) != 0ULL) {
            any_unaligned128 = 1;
            if (!want_udma) return Q4_ERR_OOM_VTCM;
        }
    }
    if (max_n_blk64 == 0u) return Q4_OK;

    float       *fp8_sc_alloc[Q4_IMG_GEMM_MAX_MULTI_OUTS] = { NULL, NULL, NULL, NULL };
    const float *fp8_scales[Q4_IMG_GEMM_MAX_MULTI_OUTS]   = { NULL, NULL, NULL, NULL };
    for (uint32_t oi = 0u; oi < n_outs; oi++) {
        const q4_img_weight_ref_t *w = &outs[oi].w;
        const uint32_t N = w->n_rows;
        if ((N >> 6) == 0u) continue;
        const uint64_t sc_va64 = (outs[oi].override_scales_va64 != 0ULL)
                               ? outs[oi].override_scales_va64
                               : (w->base_va64 + (((uint64_t)N * (uint64_t)K + 127ULL) & ~127ULL));
        if (w->is_va40) {
            fp8_sc_alloc[oi] = (float *)img_alloc_aligned(128u, (size_t)N * sizeof(float));
            if (!fp8_sc_alloc[oi]) {
                for (uint32_t j = 0u; j < oi; j++) free(fp8_sc_alloc[j]);
                return Q4_ERR_INTERNAL;
            }
            int sc_rc = img_read_va40_to_ddr(sess, sc_va64,
                                             fp8_sc_alloc[oi], (size_t)N * sizeof(float));
            if (sc_rc != Q4_OK) {
                for (uint32_t j = 0u; j <= oi; j++) free(fp8_sc_alloc[j]);
                return sc_rc;
            }
            fp8_scales[oi] = fp8_sc_alloc[oi];
        } else {
            fp8_scales[oi] = (const float *)(uintptr_t)sc_va64;
        }
    }

    q4_img_gemm_vtcm_layout_t *vlay =
        (q4_img_gemm_vtcm_layout_t *)img_alloc_aligned(64u, sizeof(*vlay));
    if (!vlay) {
        for (uint32_t j = 0u; j < n_outs; j++) free(fp8_sc_alloc[j]);
        return Q4_ERR_INTERNAL;
    }

    uint32_t best_chkb     = 0u;
    size_t   best_vbuf_b64 = blk64_bytes;
    int planned = q4_img_gemm_select_fp8_w8a8_plan(vlay, (uintptr_t)vtcm->overlay_base,
                                                   vtcm->overlay_bytes, M, max_n_blk64, K,
                                                   want_udma, any_va40, any_unaligned128,
                                                   any_swiglu, &best_chkb, &best_vbuf_b64);
    (void)best_chkb;
    if (!planned) {
        free(vlay);
        for (uint32_t j = 0u; j < n_outs; j++) free(fp8_sc_alloc[j]);
        return Q4_ERR_OOM_VTCM;
    }

    const uint32_t kt_max   = vlay->k_tile;
    const uint32_t nm64_max = vlay->n_m_slots;
    const uint32_t nkt_max  = vlay->n_k_tiles;
    const uint32_t chunk_b_cap = vlay->use_udma
                               ? (uint32_t)(vlay->vbuf_slot_bytes / best_vbuf_b64) : max_n_blk64;
    if (vlay->use_udma && chunk_b_cap == 0u) {
        free(vlay);
        for (uint32_t j = 0u; j < n_outs; j++) free(fp8_sc_alloc[j]);
        return Q4_ERR_OOM_VTCM;
    }

    /* Zero tmp_w_f16! Only tiny L1D/L2 metadata + L2 y_acc_blk (when nkt_max > 1). */
    float    *sx_all     = (float    *)img_alloc_aligned(128u, (size_t)nkt_max * nm64_max * 64u * sizeof(float));
    float    *sc_all     = (float    *)img_alloc_aligned(128u, (size_t)3u * 64u * sizeof(float));
    int32_t  *w_sum_part = (int32_t  *)img_alloc_aligned(128u, (size_t)4u * Q4_IMG_MAX_WORKERS * 32u * sizeof(int32_t));
    uint32_t *w_l1_part  = (uint32_t *)img_alloc_aligned(128u, (size_t)4u * Q4_IMG_MAX_WORKERS * 32u * sizeof(uint32_t));
    float    *y_acc_blk  = (nkt_max > 1u)
                         ? (float *)img_alloc_aligned(128u, (size_t)nm64_max * 64u * 64u * sizeof(float))
                         : NULL;
    img_w8a8_act_pack_job_t *apj  = (img_w8a8_act_pack_job_t *)img_alloc_aligned(128u, sizeof(*apj));
    img_fp8_w8a8_pipe_t     *pipe = (img_fp8_w8a8_pipe_t     *)img_alloc_aligned(64u, sizeof(*pipe));
    if (!sx_all || !sc_all || !w_sum_part || !w_l1_part || !apj || !pipe || (nkt_max > 1u && !y_acc_blk)) {
        for (uint32_t j = 0u; j < n_outs; j++) free(fp8_sc_alloc[j]);
        free(vlay); free(y_acc_blk);
        free(sx_all); free(sc_all); free(w_sum_part); free(w_l1_part); free(apj); free(pipe);
        return Q4_ERR_INTERNAL;
    }

    const uint32_t k_pass_span = nkt_max * kt_max;
    const uint32_t fwht_seed   = outs[0].w.fwht_seed;
    int rc = Q4_OK;

    for (uint32_t m_base = 0u; m_base < M && rc == Q4_OK; m_base += nm64_max * 64u) {
        uint32_t rem_m = M - m_base;
        uint32_t n_m64 = (rem_m + 63u) >> 6;
        if (n_m64 > nm64_max) n_m64 = nm64_max;
        uint32_t mb[Q4_IMG_GEMM_MAX_M_SLOTS];
        for (uint32_t mi = 0u; mi < n_m64; mi++) {
            uint32_t r_left = rem_m - mi * 64u;
            mb[mi] = (r_left >= 64u) ? 64u : r_left;
        }

        for (uint32_t k_pass = 0u; k_pass < K && rc == Q4_OK; k_pass += k_pass_span) {
            uint32_t n_kt_pass = 0u;
            uint32_t k0_arr[Q4_IMG_GEMM_MAX_K_TILES];
            uint32_t kt_arr[Q4_IMG_GEMM_MAX_K_TILES];
            for (uint32_t k0 = k_pass; k0 < K && n_kt_pass < nkt_max; k0 += kt_max) {
                uint32_t kt = (k0 + kt_max <= K) ? kt_max : (K - k0);
                k0_arr[n_kt_pass] = k0;
                kt_arr[n_kt_pass] = kt;
                n_kt_pass++;
            }
            const uint32_t vbuf_k_str   = (k_pass + k_pass_span <= K) ? k_pass_span : (K - k_pass);
            const size_t   vbuf_blk64_b = (size_t)64u * (size_t)vbuf_k_str;
            const int      is_last_kp   = (k_pass + k_pass_span >= K) ? 1 : 0;

            /* 1. Pack VTCM act_crot + sx_all ONCE and share across all outs[0..n_outs-1]! */
            memset(apj, 0, sizeof(*apj));
            apj->sess          = sess;
            apj->X             = X;
            apj->sx_all        = sx_all;
            apj->sx_row_stride = 1u;
            apj->m_base        = m_base;
            apj->n_m64         = n_m64;
            apj->k_cols        = K;
            apj->n_kt_pass     = n_kt_pass;
            apj->is_g64_q8     = 0;
            apj->use_fwht      = use_fwht;
            apj->fwht_seed     = fwht_seed;
            if (use_fwht && fwht_seed != 0u) img_fwht64_build_sign_masks(fwht_seed, apj->fwht_sign_masks);
            for (uint32_t mi = 0u; mi < n_m64; mi++) apj->mb[mi] = mb[mi];
            for (uint32_t ki = 0u; ki < n_kt_pass; ki++) {
                apj->k0_arr[ki] = k0_arr[ki];
                apj->kt_arr[ki] = kt_arr[ki];
                for (uint32_t mi = 0u; mi < n_m64; mi++) {
                    apj->act_crot[ki * n_m64 + mi] =
                        vtcm->overlay_base + vlay->off_act[ki * nm64_max + mi];
                }
            }
            q4_img_pool_dispatch(sess, img_w8a8_act_pack_worker, apj);

            /* 2. Run 2D uDMA + HVX + HMX U8xS8 pipeline for each output reusing VTCM act_crot! */
            for (uint32_t oi = 0u; oi < n_outs && rc == Q4_OK; oi++) {
                const q4_img_gemm_multi_out_t *mo = &outs[oi];
                const uint32_t oi_n_blk64 = mo->w.n_rows >> 6;
                if (oi_n_blk64 == 0u) continue;
                const uint32_t oi_chunk_b = vlay->use_udma
                                          ? ((chunk_b_cap <= oi_n_blk64) ? chunk_b_cap : oi_n_blk64)
                                          : oi_n_blk64;
                const uint32_t oi_y_str   = (mo->y_split_stride > 0u)
                                          ? mo->w.n_rows
                                          : (mo->y_stride ? mo->y_stride : mo->w.n_rows);
                const float    oi_epi     = (mo->epilogue_mul != 0.0f) ? mo->epilogue_mul : 1.0f;
                const float    scale_f32  = (is_s8_raw ? 1.0f : (448.0f / 127.0f)) *
                                            img_exp2_neg_bias(mo->w.scale_exp_bias) * oi_epi;
                const float   *bias_ddr   = (mo->w.bias_va64 != 0ULL)
                                          ? (const float *)(uintptr_t)mo->w.bias_va64 : NULL;

                memset(pipe, 0, sizeof(*pipe));
                pipe->sess             = sess;
                pipe->dma              = dma;
                pipe->src_va64         = mo->w.base_va64;
                pipe->is_va40          = (int)(mo->w.is_va40 != 0u);
                pipe->use_udma         = vlay->use_udma;
                pipe->is_s8_raw        = is_s8_raw;
                pipe->fp8_scales       = fp8_scales[oi];
                pipe->vbuf[0]          = vlay->use_udma ? (vtcm->overlay_base + vlay->off_vbuf[0]) : NULL;
                pipe->vbuf[1]          = vlay->use_udma ? (vtcm->overlay_base + vlay->off_vbuf[1]) : NULL;
                for (uint32_t ki = 0u; ki < n_kt_pass; ki++) {
                    pipe->k0_arr[ki] = k0_arr[ki];
                    pipe->kt_arr[ki] = kt_arr[ki];
                    for (uint32_t mi = 0u; mi < n_m64; mi++) {
                        pipe->act_crot[ki * n_m64 + mi] =
                            vtcm->overlay_base + vlay->off_act[ki * nm64_max + mi];
                    }
                }
                pipe->wgt_crot[0]      = vtcm->overlay_base + vlay->off_wgt[0];
                pipe->wgt_crot[1]      = vtcm->overlay_base + vlay->off_wgt[1];
                pipe->out_crot[0]      = vtcm->overlay_base + vlay->off_out[0];
                pipe->out_crot[1]      = vtcm->overlay_base + vlay->off_out[1];
                pipe->bias_buf[0]      = (uint32_t *)(vtcm->overlay_base + vlay->off_bias[0]);
                pipe->bias_buf[1]      = (uint32_t *)(vtcm->overlay_base + vlay->off_bias[1]);
                pipe->sx_all           = sx_all;
                pipe->sc_w_eff[0]      = sc_all +   0u;
                pipe->sc_w_eff[1]      = sc_all +  64u;
                pipe->sc_w_eff[2]      = sc_all + 128u;
                pipe->w_sum_part       = w_sum_part;
                pipe->w_l1_part        = w_l1_part;
                if (mo->y_split_stride > 0u) {
                    pipe->Y_split_mbase[0] = mo->y_split[0] + (size_t)m_base * mo->y_split_stride;
                    pipe->Y_split_mbase[1] = mo->y_split[1] + (size_t)m_base * mo->y_split_stride;
                    pipe->Y_split_mbase[2] = mo->y_split[2] + (size_t)m_base * mo->y_split_stride;
                    pipe->y_split_stride   = mo->y_split_stride;
                } else {
                    pipe->Y_mbase          = mo->y + (size_t)m_base * oi_y_str;
                }
                pipe->y_acc_blk        = (n_kt_pass > 1u) ? y_acc_blk : NULL;
                pipe->bias_ddr         = bias_ddr;
                pipe->is_last_k_pass   = is_last_kp;
                pipe->swiglu_inplace   = mo->swiglu_inplace;
                pipe->gelu_approx      = mo->gelu_approx;
                pipe->k_pass           = k_pass;
                pipe->vbuf_k_stride    = vbuf_k_str;
                pipe->vbuf_blk64_bytes = vbuf_blk64_b;
                pipe->blk64_bytes      = blk64_bytes;
                pipe->y_stride         = oi_y_str;
                pipe->k_cols           = K;
                pipe->n_kt_pass        = n_kt_pass;
                pipe->n_blk64          = oi_n_blk64;
                pipe->chunk_b          = oi_chunk_b;
                pipe->n_chunks         = (oi_n_blk64 + oi_chunk_b - 1u) / oi_chunk_b;
                pipe->n_m64            = n_m64;
                for (uint32_t mi = 0u; mi < n_m64; mi++) pipe->mb[mi] = mb[mi];
                pipe->orig_accum       = (uint32_t)(mo->accum != 0);
                pipe->scale_f32        = scale_f32;
                pipe->hmx_err          = Q4_OK;
                pipe->hmx_args[0].p     = pipe;
                pipe->hmx_args[0].hslot = 0u;
                pipe->hmx_args[1].p     = pipe;
                pipe->hmx_args[1].hslot = 1u;
                q4_submk_barrier_init(&pipe->bar);

                if (vlay->use_udma) {
                    uint32_t bc0 = (oi_chunk_b <= oi_n_blk64) ? oi_chunk_b : oi_n_blk64;
                    rc = img_dma_kick_fp8_w8a8_chunk(pipe, 0u, 0u, bc0);
                    if (rc != Q4_OK) break;
                }
                q4_img_pool_dispatch(sess, img_fp8_w8a8_pipe_worker, pipe);
                if (vlay->use_udma) (void)q4_dma_wait_all(dma);
                if (pipe->hmx_err != Q4_OK) rc = pipe->hmx_err;
            }
        }
    }

    for (uint32_t j = 0u; j < n_outs; j++) free(fp8_sc_alloc[j]);
    free(y_acc_blk);
    free(pipe);
    free(apj);
    free(w_l1_part);
    free(w_sum_part);
    free(sc_all);
    free(sx_all);
    free(vlay);
    return rc;
}

static int img_gemm_fp8_w8a8_hmx(q4_img_session_t *sess, const q4_img_weight_ref_t *w,
                                 const float *X, float *Y, float *const y_split[3],
                                 uint32_t y_split_stride, uint32_t M, uint32_t y_stride,
                                 int orig_accum, float epilogue_mul, int use_fwht,
                                 int swiglu_inplace, int gelu_approx, const float *bias_ddr,
                                 int is_s8_raw, uint64_t override_scales_va64) {
    q4_img_gemm_multi_out_t single;
    memset(&single, 0, sizeof(single));
    single.w                    = *w;
    single.w.bias_va64          = (uint64_t)(uintptr_t)bias_ddr;
    single.override_scales_va64 = override_scales_va64;
    single.y                    = Y;
    single.y_stride             = y_stride;
    if (y_split && y_split_stride > 0u) {
        single.y_split[0]     = y_split[0];
        single.y_split[1]     = y_split[1];
        single.y_split[2]     = y_split[2];
        single.y_split_stride = y_split_stride;
    }
    single.swiglu_inplace       = swiglu_inplace;
    single.gelu_approx          = gelu_approx;
    single.accum                = orig_accum;
    single.epilogue_mul         = epilogue_mul;
    return img_gemm_fp8_w8a8_hmx_multi(sess, X, M, &single, 1u, use_fwht, is_s8_raw);
}

/* =========================================================================
 * 5C. Wave v1.5.2 / v2.1 Native Q8_G64 & W4_G64 TILE32 W8A8/W4A8
 *     (64x64 U8xS8, 54.8 TOPS) w/ L1D-Fused FWHT-64, Full-K Resident, & L2 y_acc_blk
 * ========================================================================= */

typedef struct img_q8_w8a8_pipe_s img_q8_w8a8_pipe_t;
typedef struct {
    const img_q8_w8a8_pipe_t *p;
    uint32_t                  hslot;
    uint32_t                  ki;
} img_q8_w8a8_hmx_arg_t;

struct __attribute__((aligned(64))) img_q8_w8a8_pipe_s {
    q4_img_session_t *sess;
    q4_dma_ctx_t     *dma;
    uint64_t          src_va64;
    int               is_va40;
    int               use_udma;
    int               src_in_vtcm;
    uint8_t          *vbuf[2];
    uint8_t          *act_crot[Q4_IMG_GEMM_MAX_ACT_SLOTS]; /* [ki * n_m64 + mi] */
    uint8_t          *wgt_crot[2];
    uint8_t          *out_crot[2];
    uint32_t         *bias_buf[2];
    float            *sx_all;          /* [n_kt_pass * n_m64 * 64 * ng_max] */
    float            *sc_w_eff[3];     /* [3][ng_max * 64] */
    float            *Y_mbase;
    float            *Y_split_mbase[3];
    uint32_t          y_split_stride;
    float            *y_acc_blk;       /* L2-resident [n_m64*64][64] (n_kt_pass > 1) */
    const float      *bias_ddr;
    int               is_last_k_pass;
    int               swiglu_inplace;
    int               gelu_approx;
    uint16_t          qtype;
    uint32_t          k_pass;
    size_t            tbytes;
    size_t            pair_bytes;
    uint32_t          y_stride;
    uint32_t          k_cols;
    uint32_t          ng_max;
    uint32_t          n_kt_pass;
    uint32_t          k0_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          ng_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          n_pairs;
    uint32_t          chunk_pairs;
    uint32_t          n_chunks;
    uint32_t          n_m64;
    uint32_t          mb[Q4_IMG_GEMM_MAX_M_SLOTS];
    uint32_t          orig_accum;
    uint32_t          inv_sh_bits;
    int               hmx_err;
    img_q8_w8a8_hmx_arg_t hmx_args[2];
    q4_submk_barrier_t    bar;
};

/* Pure-HMX Thread-9 callback for Q8_G64 W8A8 (ZERO HVX instructions!). */
static __attribute__((noinline)) void img_gemm_q8_w8a8_hmx_cb(void *arg) {
    const img_q8_w8a8_hmx_arg_t *ha = (const img_q8_w8a8_hmx_arg_t *)arg;
    const img_q8_w8a8_pipe_t    *p  = ha->p;
    const uint32_t hslot    = ha->hslot;
    const uint32_t ki       = ha->ki;
    const uint32_t ng       = p->ng_arr[ki];
    const size_t   out_m_b  = (size_t)ng * 8192u;
    const uint8_t  *wc      = p->wgt_crot[hslot];
    const uint32_t *bc      = p->bias_buf[hslot];
    uint8_t        *ob      = p->out_crot[hslot];
    const uint32_t act_base = ki * p->n_m64;
    for (uint32_t mi = 0u; mi < p->n_m64; mi++) {
        q4_hmx_gemm_64x64_g64_u8s8_dual_v81(p->act_crot[act_base + mi], wc,
                                            ob + (size_t)mi * out_m_b, bc, ng);
    }
}

static inline void img_q8_w8a8_prep_wgt(const img_q8_w8a8_pipe_t *p, const uint8_t *tile_pair,
                                        uint32_t ki, uint32_t hslot, uint32_t sc_slot,
                                        uint32_t wid, uint32_t nw) {
    const uint32_t K         = p->k_cols;
    const uint32_t k0        = p->k0_arr[ki];
    const uint32_t ng_tile   = p->ng_arr[ki];
    const uint32_t ng_full   = K >> 6;
    const uint32_t g_base    = k0 >> 6;
    const int      is_w4     = (p->qtype == Q4_QT_HVX_W4_G64) ? 1 : 0;
    const size_t   sr_off    = is_w4 ? ((size_t)16u * K) : ((size_t)32u * K);
    const size_t   sr_stride = (size_t)ng_full * 2u;
    const uint32_t n_tasks   = is_w4 ? ((ng_tile >> 2) * 2u) : (ng_tile * 2u);

    uint8_t  *scr    = q4_img_session_worker_scr(p->sess, wid);
    int8_t   *w_blk  = (int8_t   *)(scr +     0u); /*  8 KiB (4 x 2048 B for W4_G64 32x256 unpack) */
    uint8_t  *u_tmp  =             (scr +  8192u); /* 512 B  (W4 unaligned fallback) */
    int8_t   *s_tmp  = (int8_t   *)(scr +  8704u); /* 512 B  (W4 unaligned fallback) */
    int32_t  *sum_w  = (int32_t  *)(scr +  9216u); /* 128 B  */
    uint32_t *l1_w   = (uint32_t *)(scr +  9344u); /* 128 B  */
    uint32_t *h32    = (uint32_t *)(scr +  9472u); /* 128 B  */
    uint8_t  *sr_ddr =             (scr +  9728u); /* 24 KiB (covers K up to 24,576!) */
    uint32_t *sr_h32[2] = {
        (uint32_t *)(scr + 34816u),                /*  4 KiB half 0 transposed scales */
        (uint32_t *)(scr + 38912u)                 /*  4 KiB half 1 transposed scales */
    };
    int sr_h32_ready[2] = { 0, 0 };
    const uint8_t *sr_cached_tile = NULL;
    const uint8_t *sr_cached_ptr  = NULL;

    uint8_t  *wgt_crot = p->wgt_crot[hslot];
    uint32_t *bias_buf = p->bias_buf[hslot];
    float    *sc_w_eff = p->sc_w_eff[sc_slot];

    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t half = tid & 1u;
        const uint32_t unit = tid >> 1;
        const uint8_t *tile = tile_pair + (size_t)half * p->tbytes;

        if (sr_cached_tile != tile) {
            sr_cached_ptr = img_stage_sr_ddr(sr_ddr, tile, sr_off,
                                             (size_t)32u * sr_stride, p->tbytes, p->src_in_vtcm);
            sr_cached_tile = tile;
        }
        if (!sr_h32_ready[half]) {
            if (ng_tile == 4u && sr_stride == 8u) {
                q4_hvx_sr_transpose_32x4_u16_to_u32_v81(sr_h32[half], sr_cached_ptr);
                sr_h32_ready[half] = 1;
            } else if (ng_tile == 8u && sr_stride == 16u) {
                q4_hvx_sr_transpose_32x8_u16_to_u32_v81(sr_h32[half], sr_cached_ptr);
                sr_h32_ready[half] = 1;
            }
        }

        if (!is_w4) {
            const uint32_t gl = unit;
            const uint32_t c0 = k0 + (gl << 6);
            uint8_t  *dst_crot = wgt_crot + (size_t)gl * 4096u + (size_t)half * 2048u;
            uint32_t *dst_bias = bias_buf + (size_t)gl * 256u  + (size_t)half * 128u;
            float    *dst_sc   = sc_w_eff + (size_t)gl * 64u   + (size_t)half * 32u;
            q4_hmx_pack_wgt_32x64_s8_strided_v81((const int8_t *)(tile + c0), K,
                                                 dst_crot, sum_w, l1_w);
            const uint32_t *h32_ptr;
            if (sr_h32_ready[half]) {
                h32_ptr = sr_h32[half] + (size_t)gl * 32u;
            } else {
                const uint8_t *sp = sr_cached_ptr + (size_t)(g_base + gl) * 2u;
                for (uint32_t c = 0u; c < 32u; c++) {
                    h32[c] = (uint32_t)img_rd_u16(sp + (size_t)c * sr_stride);
                }
                h32_ptr = h32;
            }
            q4_hmx_fill_i8_bias_hilo_v81(dst_bias, sum_w, l1_w, dst_sc, h32_ptr, p->inv_sh_bits);
            continue;
        }

        /* v2.1 Native W4_G64 TILE32 -> 4x32x64 centered odd S8 -> 64x64 U8xS8 HMX (54.8 TOPS!) */
        const uint32_t gl0    = unit * 4u;
        const uint32_t c0     = k0 + (gl0 << 6);
        const uint8_t *src_w4 = tile + (c0 >> 1);
        if (((K >> 1) & 127u) == 0u && (((uintptr_t)src_w4) & 127u) == 0u) {
            q4_hvx_unpack_scatter_w4_s8_32x256_v81(w_blk, src_w4, K);
        } else {
            #pragma clang loop unroll(disable) vectorize(disable)
            for (uint32_t r = 0u; r < 32u; r++) {
                q4_hvx_unpack_tile32_w4_u8_v81(u_tmp, tile + (size_t)r * (K >> 1) + (c0 >> 1));
                q4_hvx_u8_to_sym_s8_v81(s_tmp, u_tmp, 15, 2u);
                for (uint32_t s = 0u; s < 4u; s++) {
                    img_copy_64b(w_blk + (size_t)s * 2048u + (size_t)r * 64u, s_tmp + s * 64u);
                }
            }
        }
        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t s = 0u; s < 4u; s++) {
            const uint32_t gl  = gl0 + s;
            uint8_t  *dst_crot = wgt_crot + (size_t)gl * 4096u + (size_t)half * 2048u;
            uint32_t *dst_bias = bias_buf + (size_t)gl * 256u  + (size_t)half * 128u;
            float    *dst_sc   = sc_w_eff + (size_t)gl * 64u   + (size_t)half * 32u;
            q4_hmx_pack_wgt_32x64_s8_v81(w_blk + (size_t)s * 2048u, dst_crot, sum_w, l1_w);
            const uint32_t *h32_ptr;
            if (sr_h32_ready[half]) {
                h32_ptr = sr_h32[half] + (size_t)gl * 32u;
            } else {
                const uint8_t *sp = sr_cached_ptr + (size_t)(g_base + gl) * 2u;
                for (uint32_t c = 0u; c < 32u; c++) {
                    h32[c] = (uint32_t)img_rd_u16(sp + (size_t)c * sr_stride);
                }
                h32_ptr = h32;
            }
            q4_hmx_fill_i8_bias_hilo_v81(dst_bias, sum_w, l1_w, dst_sc, h32_ptr, p->inv_sh_bits);
        }
    }
}

static inline void img_q8_w8a8_epi_rows(const img_q8_w8a8_pipe_t *p, uint32_t pair_idx,
                                        uint32_t hslot, uint32_t sc_slot, uint32_t ki,
                                        uint32_t wid, uint32_t nw) {
    const uint32_t ng        = p->ng_arr[ki];
    const float   *sc_w      = p->sc_w_eff[sc_slot];
    const float   *sx_ki     = p->sx_all + (size_t)(ki * p->n_m64) * 64u * p->ng_max;
    const uint8_t *out_base  = p->out_crot[hslot];
    const size_t   out_m_b   = (size_t)ng * 8192u;
    const int      use_l2    = (p->n_kt_pass > 1u && p->y_acc_blk != NULL) ? 1 : 0;
    const int      is_end_ki = (ki + 1u == p->n_kt_pass) ? 1 : 0;
    const int      do_acc_y  = (p->k_pass > 0u || p->orig_accum) ? 1 : 0;
    const uint32_t n0        = pair_idx << 6;
    const float   *bias_n0   = (is_end_ki && p->is_last_k_pass && p->bias_ddr)
                             ? (p->bias_ddr + n0) : NULL;
    const int      do_swiglu = (is_end_ki && p->is_last_k_pass && p->swiglu_inplace) ? 1 : 0;
    const int      do_gelu   = (is_end_ki && p->is_last_k_pass && p->gelu_approx) ? 1 : 0;
    const int      use_l1tmp = (!use_l2 && (do_swiglu || do_gelu || bias_n0 != NULL)) ? 1 : 0;
    float         *u_quad    = (float *)q4_img_session_worker_scr(p->sess, wid);
    float         *Y_n0;
    uint32_t       y_str;
    if (p->y_split_stride > 0u) {
        const uint32_t seg = n0 / p->y_split_stride;
        const uint32_t col = n0 - seg * p->y_split_stride;
        Y_n0  = p->Y_split_mbase[seg] + col;
        y_str = p->y_split_stride;
    } else {
        Y_n0  = p->Y_mbase + n0;
        y_str = p->y_stride;
    }

    const uint32_t n_tasks     = p->n_m64 * 16u;
    const uint32_t ng_word_l2  = ng | ((ki > 0u) ? 0x80000000u : 0u);
    const uint32_t ng_word_dir = ng | (do_acc_y ? 0x80000000u : 0u);

    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t mi = tid >> 4;
        const uint32_t q  = tid & 15u;
        const uint32_t mb = p->mb[mi];
        const uint32_t r0 = q * 4u;
        if (r0 >= mb) continue;

        const float   *sx_m = sx_ki + (size_t)mi * 64u * p->ng_max;
        const uint8_t *om   = out_base + (size_t)mi * out_m_b + (size_t)q * 128u;
        const float   *sx_ptrs[4];
        float         *y0_ptrs[4];
        float         *y1_ptrs[4];
        for (uint32_t s = 0u; s < 4u; s++) {
            uint32_t r = r0 + s;
            sx_ptrs[s] = (r < mb) ? (sx_m + (size_t)r * p->ng_max) : sx_m;
            if (r >= mb) {
                y0_ptrs[s] = NULL;
                y1_ptrs[s] = NULL;
            } else if (use_l2) {
                float *ar  = p->y_acc_blk + (size_t)(mi * 64u + r) * 64u;
                y0_ptrs[s] = ar;
                y1_ptrs[s] = ar + 32u;
            } else if (use_l1tmp) {
                float *ur  = u_quad + (size_t)s * 64u;
                y0_ptrs[s] = ur;
                y1_ptrs[s] = ur + 32u;
            } else {
                float *yr  = Y_n0 + (size_t)(mi * 64u + r) * y_str;
                y0_ptrs[s] = yr;
                y1_ptrs[s] = yr + 32u;
            }
        }
        const uint32_t ng_w = use_l2 ? ng_word_l2 : (use_l1tmp ? ng : ng_word_dir);
        q4_hmx_epi_u8s8_quad_half_f32_v81(om,         sc_w,       sx_ptrs, y0_ptrs, ng_w);
        q4_hmx_epi_u8s8_quad_half_f32_v81(om + 4096u, sc_w + 32u, sx_ptrs, y1_ptrs, ng_w);

        if ((use_l2 && is_end_ki) || use_l1tmp) {
            const uint32_t n_rows  = (mb - r0 >= 4u) ? 4u : (mb - r0);
            const uint32_t y_str_b = y_str * (uint32_t)sizeof(float);
            const int      y_al128 = ((((uintptr_t)Y_n0 | (uintptr_t)y_str_b) & 127u) == 0u) ? 1 : 0;
            if (do_swiglu && y_al128) {
                float *dst0 = Y_n0 + (size_t)(mi * 64u + r0) * y_str;
                const float *up0 = use_l2 ? (p->y_acc_blk + (size_t)(mi * 64u + r0) * 64u)
                                          : u_quad;
                q4_img_hvx_silu_mul_quad64_v81(dst0, y_str_b, up0, bias_n0, n_rows);
            } else {
                for (uint32_t s = 0u; s < n_rows; s++) {
                    uint32_t r = r0 + s;
                    float *dst   = Y_n0 + (size_t)(mi * 64u + r) * y_str;
                    float *acc64 = use_l2 ? (p->y_acc_blk + (size_t)(mi * 64u + r) * 64u)
                                          : (u_quad + (size_t)s * 64u);
                    img_flush_row64_f32(dst, acc64, bias_n0, do_acc_y, do_swiglu, do_gelu);
                }
            }
        }
    }
}

static inline int img_dma_kick_q8_w8a8_chunk(const img_q8_w8a8_pipe_t *p, uint32_t cslot,
                                             uint32_t p0, uint32_t pc) {
    uint32_t nbytes = (uint32_t)((size_t)pc * p->pair_bytes);
    uint64_t src_va = p->src_va64 + (uint64_t)p0 * (uint64_t)p->pair_bytes;
    if (p->is_va40) {
        return q4_dma_copy_async_1d_va64(p->dma, cslot, p->vbuf[cslot], src_va, nbytes, 1);
    }
    return q4_dma_copy_async_1d(p->dma, cslot, p->vbuf[cslot],
                                (const void *)(uintptr_t)src_va, nbytes, 1);
}

static void img_q8_w8a8_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    img_q8_w8a8_pipe_t *p = (img_q8_w8a8_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t n_kt    = p->n_kt_pass;
    uint32_t seq = 0u;

    for (uint32_t ci = 0u; ci < p->n_chunks; ci++) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        const uint32_t p0    = ci * p->chunk_pairs;
        const uint32_t pc    = (p0 + p->chunk_pairs <= p->n_pairs) ? p->chunk_pairs : (p->n_pairs - p0);
        const uint32_t cslot = ci & 1u;
        const uint8_t *vcur  = NULL;
        if (p->use_udma) {
            if (wid == 0u) {
                (void)q4_dma_wait_all(p->dma);
                if (ci + 1u < p->n_chunks) {
                    uint32_t np0 = (ci + 1u) * p->chunk_pairs;
                    uint32_t npc = (np0 + p->chunk_pairs <= p->n_pairs) ? p->chunk_pairs : (p->n_pairs - np0);
                    int drc = img_dma_kick_q8_w8a8_chunk(p, cslot ^ 1u, np0, npc);
                    if (drc != Q4_OK) __atomic_store_n(&p->hmx_err, drc, __ATOMIC_RELEASE);
                }
            }
            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
            vcur = p->vbuf[cslot];
        } else {
            vcur = (const uint8_t *)(uintptr_t)(p->src_va64 + (uint64_t)p0 * (uint64_t)p->pair_bytes);
        }

        const uint32_t total_st = pc * n_kt;
        if (n_other == 0u) {
            uint32_t si = 0u, ki = 0u;
            for (uint32_t st = 0u; st < total_st; st++) {
                img_q8_w8a8_prep_wgt(p, vcur + (size_t)si * p->pair_bytes, ki, 0u, 0u, 0u, 1u);
                p->hmx_args[0].ki = ki;
                int hrc = q4_img_session_hmx_submit(p->sess, img_gemm_q8_w8a8_hmx_cb,
                                                    (void *)&p->hmx_args[0]);
                if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(p->sess);
                if (hrc != Q4_OK) { p->hmx_err = hrc; break; }
                img_q8_w8a8_epi_rows(p, p0 + si, 0u, 0u, ki, 0u, 1u);
                if (++ki == n_kt) { ki = 0u; si++; }
            }
            continue;
        }

        /* Prime step 0 (si=0, ki=0) -> hslot=0, sc_slot=0 (1 single barrier per step!) */
        img_q8_w8a8_prep_wgt(p, vcur, 0u, 0u, 0u, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;

        uint32_t si = 0u, ki = 0u;
        uint32_t si_p = 0u, ki_p = 0u;
        uint32_t sc_cur = 0u, sc_prev = 2u, sc_next = 1u;

        for (uint32_t st = 0u; st < total_st; st++) {
            const uint32_t cur = st & 1u;
            const uint32_t nxt = cur ^ 1u;
            uint32_t si_n = si;
            uint32_t ki_n = ki + 1u;
            if (ki_n == n_kt) { ki_n = 0u; si_n++; }

            int sub_rc = Q4_OK;
            if (wid == 0u) {
                p->hmx_args[cur].ki = ki;
                sub_rc = q4_img_session_hmx_submit(p->sess, img_gemm_q8_w8a8_hmx_cb,
                                                   (void *)&p->hmx_args[cur]);
            }
            if (st > 0u) {
                img_q8_w8a8_epi_rows(p, p0 + si_p, nxt, sc_prev, ki_p, wid, nw);
            }
            if (st + 1u < total_st) {
                img_q8_w8a8_prep_wgt(p, vcur + (size_t)si_n * p->pair_bytes,
                                     ki_n, nxt, sc_next, wid, nw);
            }
            if (wid == 0u) {
                int wrc = (sub_rc == Q4_OK) ? q4_img_session_hmx_wait(p->sess) : sub_rc;
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

            si_p = si; ki_p = ki;
            si = si_n; ki = ki_n;
            sc_prev = sc_cur;
            sc_cur  = sc_next;
            sc_next = (sc_next == 2u) ? 0u : (sc_next + 1u);
        }
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        img_q8_w8a8_epi_rows(p, p0 + si_p, (total_st - 1u) & 1u, sc_prev, ki_p, wid, nw);
        if (ci + 1u < p->n_chunks) {
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        }
    }
}

static int img_gemm_q8_w8a8_hmx_multi(q4_img_session_t *sess, const float *X, uint32_t M,
                                      const q4_img_gemm_multi_out_t *outs, uint32_t n_outs,
                                      int use_fwht) {
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_img_session_dma(sess);
    if (!vtcm || !vtcm->overlay_base || !q4_img_session_hmx_available(sess)) {
        return Q4_ERR_HMX_LOCK;
    }
    if (!outs || n_outs == 0u || n_outs > Q4_IMG_GEMM_MAX_MULTI_OUTS) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t K = outs[0].w.k_cols;
    const size_t tbytes = img_tile32_bytes(outs[0].w.qtype, K);
    if (tbytes == 0u) return Q4_ERR_UNSUPPORTED_QT;
    const size_t pair_bytes = 2u * tbytes;
    const int    want_udma  = (dma && dma->udma_enabled) ? 1 : 0;

    int      any_swiglu  = 0;
    int      any_va40    = 0;
    uint32_t max_n_pairs = 0u;
    for (uint32_t oi = 0u; oi < n_outs; oi++) {
        const q4_img_weight_ref_t *w = &outs[oi].w;
        if (w->k_cols != K || w->qtype != outs[0].w.qtype) return Q4_ERR_INVALID_ARG;
        const uint32_t np = w->n_rows >> 6;
        if (np > max_n_pairs) max_n_pairs = np;
        if (outs[oi].swiglu_inplace) any_swiglu = 1;
        if (w->is_va40) {
            any_va40 = 1;
            if (!want_udma) return Q4_ERR_DMA_FAULT;
        }
    }
    if (max_n_pairs == 0u) return Q4_OK;

    q4_img_gemm_vtcm_layout_t *vlay =
        (q4_img_gemm_vtcm_layout_t *)img_alloc_aligned(64u, sizeof(*vlay));
    q4_img_gemm_vtcm_layout_t *cand =
        (q4_img_gemm_vtcm_layout_t *)img_alloc_aligned(64u, sizeof(*cand));
    if (!vlay || !cand) { free(cand); free(vlay); return Q4_ERR_INTERNAL; }

    const uint32_t tier        = q4_img_vtcm_tier(vtcm->overlay_bytes);
    const uint32_t max_p_cap   = (tier >= Q4_IMG_VTCM_TIER_12M) ? 8u
                               : ((tier >= Q4_IMG_VTCM_TIER_8M) ? 4u : 2u);
    const size_t   vbuf_cap    = (tier >= Q4_IMG_VTCM_TIER_12M) ? (2u * 1024u * 1024u)
                               : ((tier >= Q4_IMG_VTCM_TIER_8M) ? (1u * 1024u * 1024u)
                                                                : (512u * 1024u));
    const uint32_t m64_tiles   = (M + 63u) >> 6;
    const uint32_t kt_cands[3] = { 1024u, 512u, 256u };
    const uint32_t nm_cands[12] = { 32u, 24u, 20u, 16u, 12u, 10u, 8u, 6u, 4u, 3u, 2u, 1u };

    int      planned   = 0;
    uint32_t best_dma  = 0xFFFFFFFFu;
    uint32_t best_mb   = 0xFFFFFFFFu;
    uint32_t best_kt   = 0u;
    uint32_t best_chkp = 0u;
    uint32_t prev_kt   = 0u;

    for (int ki = 0; ki < 3; ki++) {
        uint32_t kt = kt_cands[ki];
        if (kt > K) kt = K;
        if ((kt & 255u) != 0u || kt == prev_kt) continue;
        prev_kt = kt;

        const uint32_t n_kt_full = (K + kt - 1u) / kt;
        const uint32_t n_kt_hi   = (n_kt_full <= Q4_IMG_GEMM_MAX_K_TILES)
                                 ? n_kt_full : Q4_IMG_GEMM_MAX_K_TILES;
        const uint32_t nkt_opts[2] = { n_kt_hi, 1u };
        const int      n_nkt_opts  = (n_kt_hi > 1u) ? 2 : 1;

        for (int nki = 0; nki < n_nkt_opts; nki++) {
            const uint32_t n_kt       = nkt_opts[nki];
            const uint32_t n_k_passes = (n_kt_full + n_kt - 1u) / n_kt;
            if (any_swiglu && n_k_passes > 1u) continue;
            uint32_t prev_nm = 0u;
            for (int nmi = 0; nmi < 12; nmi++) {
                uint32_t nm = nm_cands[nmi];
                if (nm > m64_tiles) nm = m64_tiles;
                if (nm == 0u || nm == prev_nm) continue;
                prev_nm = nm;
                if ((size_t)nm * (size_t)n_kt > Q4_IMG_GEMM_MAX_ACT_SLOTS) continue;

                const uint32_t n_m_batches = (m64_tiles + nm - 1u) / nm;
                const uint32_t dma_mult    = n_m_batches * n_k_passes;
                if (planned) {
                    if (dma_mult > best_dma) continue;
                    if (dma_mult == best_dma && n_m_batches > best_mb) continue;
                    if (dma_mult == best_dma && n_m_batches == best_mb && kt < best_kt) continue;
                }

                uint32_t max_p = 1u;
                if (want_udma) {
                    max_p = (max_n_pairs < max_p_cap) ? max_n_pairs : max_p_cap;
                    while (max_p > 1u && (size_t)max_p * pair_bytes > vbuf_cap) max_p--;
                }
                for (uint32_t try_p = max_p; try_p >= 1u; try_p--) {
                    size_t raw_slot = want_udma ? ((size_t)try_p * pair_bytes) : 0u;
                    if (!q4_img_gemm_plan_vtcm_w8a8(cand, (uintptr_t)vtcm->overlay_base,
                                                    vtcm->overlay_bytes, kt, nm, n_kt,
                                                    1, raw_slot, want_udma)) {
                        if (!want_udma) break;
                        continue;
                    }
                    if (any_va40 && !cand->use_udma) {
                        if (!want_udma) break;
                        continue;
                    }
                    if (want_udma && !cand->use_udma && try_p > 1u) continue;
                    uint32_t chkp = cand->use_udma
                                  ? (uint32_t)(cand->vbuf_slot_bytes / pair_bytes) : max_n_pairs;
                    if (cand->use_udma && chkp == 0u) {
                        if (!want_udma) break;
                        continue;
                    }
                    int better = 0;
                    if (!planned) better = 1;
                    else if (dma_mult < best_dma) better = 1;
                    else if (dma_mult == best_dma && n_m_batches < best_mb) better = 1;
                    else if (dma_mult == best_dma && n_m_batches == best_mb && kt > best_kt) better = 1;
                    else if (dma_mult == best_dma && n_m_batches == best_mb && kt == best_kt &&
                             chkp > best_chkp) better = 1;
                    if (better) {
                        *vlay     = *cand;
                        planned   = 1;
                        best_dma  = dma_mult;
                        best_mb   = n_m_batches;
                        best_kt   = kt;
                        best_chkp = chkp;
                    }
                    break;
                }
            }
        }
    }
    free(cand);
    if (!planned) { free(vlay); return Q4_ERR_OOM_VTCM; }

    const uint32_t kt_max      = vlay->k_tile;
    const uint32_t ng_max      = kt_max >> 6;
    const uint32_t nm64_max    = vlay->n_m_slots;
    const uint32_t nkt_max     = vlay->n_k_tiles;
    const uint32_t chunk_p_cap = vlay->use_udma
                               ? (uint32_t)(vlay->vbuf_slot_bytes / pair_bytes) : max_n_pairs;
    if (vlay->use_udma && chunk_p_cap == 0u) { free(vlay); return Q4_ERR_OOM_VTCM; }

    float *sx_all    = (float *)img_alloc_aligned(128u, (size_t)nkt_max * nm64_max * 64u * ng_max * sizeof(float));
    float *sc_pool   = (float *)img_alloc_aligned(128u, (size_t)3u * ng_max * 64u * sizeof(float));
    float *y_acc_blk = (nkt_max > 1u)
                     ? (float *)img_alloc_aligned(128u, (size_t)nm64_max * 64u * 64u * sizeof(float))
                     : NULL;
    img_w8a8_act_pack_job_t *apj  = (img_w8a8_act_pack_job_t *)img_alloc_aligned(128u, sizeof(*apj));
    img_q8_w8a8_pipe_t      *pipe = (img_q8_w8a8_pipe_t      *)img_alloc_aligned(64u, sizeof(*pipe));
    if (!sx_all || !sc_pool || !apj || !pipe || (nkt_max > 1u && !y_acc_blk)) {
        free(y_acc_blk); free(pipe); free(apj); free(sc_pool); free(sx_all); free(vlay);
        return Q4_ERR_INTERNAL;
    }

    const uint32_t k_pass_span = nkt_max * kt_max;
    const uint32_t fwht_seed   = outs[0].w.fwht_seed;
    int rc = Q4_OK;

    for (uint32_t m_base = 0u; m_base < M && rc == Q4_OK; m_base += nm64_max * 64u) {
        uint32_t rem_m = M - m_base;
        uint32_t n_m64 = (rem_m + 63u) >> 6;
        if (n_m64 > nm64_max) n_m64 = nm64_max;
        uint32_t mb[Q4_IMG_GEMM_MAX_M_SLOTS];
        for (uint32_t mi = 0u; mi < n_m64; mi++) {
            uint32_t r_left = rem_m - mi * 64u;
            mb[mi] = (r_left >= 64u) ? 64u : r_left;
        }

        for (uint32_t k_pass = 0u; k_pass < K && rc == Q4_OK; k_pass += k_pass_span) {
            uint32_t n_kt_pass = 0u;
            uint32_t k0_arr[Q4_IMG_GEMM_MAX_K_TILES];
            uint32_t kt_arr[Q4_IMG_GEMM_MAX_K_TILES];
            uint32_t ng_arr[Q4_IMG_GEMM_MAX_K_TILES];
            for (uint32_t k0 = k_pass; k0 < K && n_kt_pass < nkt_max; k0 += kt_max) {
                uint32_t kt = (k0 + kt_max <= K) ? kt_max : (K - k0);
                k0_arr[n_kt_pass] = k0;
                kt_arr[n_kt_pass] = kt;
                ng_arr[n_kt_pass] = kt >> 6;
                n_kt_pass++;
            }
            const int is_last_kp = (k_pass + k_pass_span >= K) ? 1 : 0;

            /* 1. Pack VTCM act_crot + sx_all ONCE and share across all outs[0..n_outs-1]! */
            memset(apj, 0, sizeof(*apj));
            apj->sess          = sess;
            apj->X             = X;
            apj->sx_all        = sx_all;
            apj->sx_row_stride = ng_max;
            apj->m_base        = m_base;
            apj->n_m64         = n_m64;
            apj->k_cols        = K;
            apj->n_kt_pass     = n_kt_pass;
            apj->is_g64_q8     = 1;
            apj->use_fwht      = use_fwht;
            apj->fwht_seed     = fwht_seed;
            if (use_fwht && fwht_seed != 0u) img_fwht64_build_sign_masks(fwht_seed, apj->fwht_sign_masks);
            for (uint32_t mi = 0u; mi < n_m64; mi++) apj->mb[mi] = mb[mi];
            for (uint32_t ki = 0u; ki < n_kt_pass; ki++) {
                apj->k0_arr[ki] = k0_arr[ki];
                apj->kt_arr[ki] = kt_arr[ki];
                for (uint32_t mi = 0u; mi < n_m64; mi++) {
                    apj->act_crot[ki * n_m64 + mi] =
                        vtcm->overlay_base + vlay->off_act[ki * nm64_max + mi];
                }
            }
            q4_img_pool_dispatch(sess, img_w8a8_act_pack_worker, apj);

            /* 2. Run Q8_G64 HMX pipeline for each output reusing VTCM act_crot! */
            for (uint32_t oi = 0u; oi < n_outs && rc == Q4_OK; oi++) {
                const q4_img_gemm_multi_out_t *mo = &outs[oi];
                const uint32_t oi_n_pairs = mo->w.n_rows >> 6;
                if (oi_n_pairs == 0u) continue;
                const uint32_t oi_chunk_p = vlay->use_udma
                                          ? ((chunk_p_cap <= oi_n_pairs) ? chunk_p_cap : oi_n_pairs)
                                          : oi_n_pairs;
                const uint32_t oi_y_str   = (mo->y_split_stride > 0u)
                                          ? mo->w.n_rows
                                          : (mo->y_stride ? mo->y_stride : mo->w.n_rows);
                const float    oi_epi     = (mo->epilogue_mul != 0.0f) ? mo->epilogue_mul : 1.0f;
                const float    inv_sh     = img_exp2_neg_bias(mo->w.scale_exp_bias) * oi_epi;
                uint32_t       inv_sh_bits = 0u;
                memcpy(&inv_sh_bits, &inv_sh, 4u);
                const float   *bias_ddr   = (mo->w.bias_va64 != 0ULL)
                                          ? (const float *)(uintptr_t)mo->w.bias_va64 : NULL;

                memset(pipe, 0, sizeof(*pipe));
                pipe->sess           = sess;
                pipe->dma            = dma;
                pipe->src_va64       = mo->w.base_va64;
                pipe->is_va40        = (int)(mo->w.is_va40 != 0u);
                pipe->use_udma       = vlay->use_udma;
                pipe->src_in_vtcm    = vlay->use_udma;
                pipe->vbuf[0]        = vlay->use_udma ? (vtcm->overlay_base + vlay->off_vbuf[0]) : NULL;
                pipe->vbuf[1]        = vlay->use_udma ? (vtcm->overlay_base + vlay->off_vbuf[1]) : NULL;
                for (uint32_t ki = 0u; ki < n_kt_pass; ki++) {
                    pipe->k0_arr[ki] = k0_arr[ki];
                    pipe->ng_arr[ki] = ng_arr[ki];
                    for (uint32_t mi = 0u; mi < n_m64; mi++) {
                        pipe->act_crot[ki * n_m64 + mi] =
                            vtcm->overlay_base + vlay->off_act[ki * nm64_max + mi];
                    }
                }
                pipe->wgt_crot[0]    = vtcm->overlay_base + vlay->off_wgt[0];
                pipe->wgt_crot[1]    = vtcm->overlay_base + vlay->off_wgt[1];
                pipe->out_crot[0]    = vtcm->overlay_base + vlay->off_out[0];
                pipe->out_crot[1]    = vtcm->overlay_base + vlay->off_out[1];
                pipe->bias_buf[0]    = (uint32_t *)(vtcm->overlay_base + vlay->off_bias[0]);
                pipe->bias_buf[1]    = (uint32_t *)(vtcm->overlay_base + vlay->off_bias[1]);
                pipe->sx_all         = sx_all;
                pipe->sc_w_eff[0]    = sc_pool + (size_t)0u * ng_max * 64u;
                pipe->sc_w_eff[1]    = sc_pool + (size_t)1u * ng_max * 64u;
                pipe->sc_w_eff[2]    = sc_pool + (size_t)2u * ng_max * 64u;
                if (mo->y_split_stride > 0u) {
                    pipe->Y_split_mbase[0] = mo->y_split[0] + (size_t)m_base * mo->y_split_stride;
                    pipe->Y_split_mbase[1] = mo->y_split[1] + (size_t)m_base * mo->y_split_stride;
                    pipe->Y_split_mbase[2] = mo->y_split[2] + (size_t)m_base * mo->y_split_stride;
                    pipe->y_split_stride   = mo->y_split_stride;
                } else {
                    pipe->Y_mbase          = mo->y + (size_t)m_base * oi_y_str;
                }
                pipe->y_acc_blk      = (n_kt_pass > 1u) ? y_acc_blk : NULL;
                pipe->bias_ddr       = bias_ddr;
                pipe->is_last_k_pass = is_last_kp;
                pipe->swiglu_inplace = mo->swiglu_inplace;
                pipe->gelu_approx    = mo->gelu_approx;
                pipe->qtype          = mo->w.qtype;
                pipe->k_pass         = k_pass;
                pipe->tbytes         = tbytes;
                pipe->pair_bytes     = pair_bytes;
                pipe->y_stride       = oi_y_str;
                pipe->k_cols         = K;
                pipe->ng_max         = ng_max;
                pipe->n_kt_pass      = n_kt_pass;
                pipe->n_pairs        = oi_n_pairs;
                pipe->chunk_pairs    = oi_chunk_p;
                pipe->n_chunks       = (oi_n_pairs + oi_chunk_p - 1u) / oi_chunk_p;
                pipe->n_m64          = n_m64;
                for (uint32_t mi = 0u; mi < n_m64; mi++) pipe->mb[mi] = mb[mi];
                pipe->orig_accum     = (uint32_t)(mo->accum != 0);
                pipe->inv_sh_bits    = inv_sh_bits;
                pipe->hmx_err        = Q4_OK;
                pipe->hmx_args[0].p     = pipe;
                pipe->hmx_args[0].hslot = 0u;
                pipe->hmx_args[1].p     = pipe;
                pipe->hmx_args[1].hslot = 1u;
                q4_submk_barrier_init(&pipe->bar);

                if (vlay->use_udma) {
                    uint32_t pc0 = (oi_chunk_p <= oi_n_pairs) ? oi_chunk_p : oi_n_pairs;
                    rc = img_dma_kick_q8_w8a8_chunk(pipe, 0u, 0u, pc0);
                    if (rc != Q4_OK) break;
                }
                q4_img_pool_dispatch(sess, img_q8_w8a8_pipe_worker, pipe);
                if (vlay->use_udma) (void)q4_dma_wait_all(dma);
                if (pipe->hmx_err != Q4_OK) rc = pipe->hmx_err;
            }
        }
    }

    free(y_acc_blk);
    free(pipe);
    free(apj);
    free(sc_pool);
    free(sx_all);
    free(vlay);
    return rc;
}

static int img_gemm_q8_w8a8_hmx(q4_img_session_t *sess, const q4_img_weight_ref_t *w,
                                const float *X, float *Y, float *const y_split[3],
                                uint32_t y_split_stride, uint32_t M, uint32_t y_stride,
                                int orig_accum, float epilogue_mul, int use_fwht,
                                int swiglu_inplace, int gelu_approx, const float *bias_ddr) {
    q4_img_gemm_multi_out_t single;
    memset(&single, 0, sizeof(single));
    single.w              = *w;
    single.w.bias_va64    = (uint64_t)(uintptr_t)bias_ddr;
    single.y              = Y;
    single.y_stride       = y_stride;
    if (y_split && y_split_stride > 0u) {
        single.y_split[0]     = y_split[0];
        single.y_split[1]     = y_split[1];
        single.y_split[2]     = y_split[2];
        single.y_split_stride = y_split_stride;
    }
    single.swiglu_inplace = swiglu_inplace;
    single.gelu_approx    = gelu_approx;
    single.accum          = orig_accum;
    single.epilogue_mul   = epilogue_mul;
    return img_gemm_q8_w8a8_hmx_multi(sess, X, M, &single, 1u, use_fwht);
}
#endif /* __hexagon__ */

static void img_gelu_approx_post_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_gelu_post_job_t *j = (const img_gelu_post_job_t *)arg;
    for (uint32_t m = wid; m < j->M; m += nw) {
        if (j->y_split_stride > 0u) {
            const uint32_t sn = j->y_split_stride;
            for (uint32_t seg = 0u; seg < 3u; seg++) {
                float *row = j->Y_split[seg] + (size_t)m * sn;
                uint32_t n = 0u;
#ifdef __hexagon__
                if (!j->use_ref && (((uintptr_t)row) & 127u) == 0u) {
                    for (; n + 64u <= sn; n += 64u) {
                        img_gelu_approx_row64_f32(row + n, row + n);
                    }
                }
#endif
                for (; n < sn; n++) row[n] = img_gelu_approx_f32_scalar(row[n]);
            }
        } else {
            float *row = j->Y + (size_t)m * j->y_stride;
            uint32_t n = 0u;
#ifdef __hexagon__
            if (!j->use_ref && (((uintptr_t)row) & 127u) == 0u) {
                for (; n + 64u <= j->N; n += 64u) {
                    img_gelu_approx_row64_f32(row + n, row + n);
                }
            }
#endif
            for (; n < j->N; n++) row[n] = img_gelu_approx_f32_scalar(row[n]);
        }
    }
}

/* =========================================================================
 * 6. Public Entry Points: q4_img_gemm_run(), _ex(), _swiglu_inplace(), _split3()
 * ========================================================================= */

static int img_gemm_run_impl(q4_img_session_t *sess, const q4_img_gemm_params_t *p,
                             float *const y_split[3], uint32_t y_split_stride,
                             float extra_epilogue_mul, int swiglu_inplace,
                             uint64_t override_scales_va64) {
    if (!sess || !p || p->m_tokens == 0u || p->w.n_rows == 0u || p->w.k_cols == 0u ||
        p->x_va == 0ULL || (!y_split && p->y_va == 0ULL) || p->w.base_va64 == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }
    if (__builtin_expect(q4_img_session_is_yielded(sess) != 0, 0)) {
        return Q4_ERR_OOM_VTCM;
    }
    if (y_split) {
        if (!y_split[0] || !y_split[1] || !y_split[2] ||
            y_split_stride == 0u || (y_split_stride & 63u) != 0u ||
            p->w.n_rows != 3u * y_split_stride) {
            return Q4_ERR_INVALID_ARG;
        }
    }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
    if (p->w.is_va40 != 0u) return Q4_ERR_DMA_FAULT;
#endif

    const uint32_t M        = p->m_tokens;
    const uint32_t N        = p->w.n_rows;
    const uint32_t K        = p->w.k_cols;
    const uint32_t y_stride = y_split ? N : (p->y_stride ? p->y_stride : N);
    if (y_stride < N) return Q4_ERR_INVALID_ARG;

    const int use_ref    = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    const int accum      = (p->flags & Q4_IMG_OP_FLAG_ACCUM_Y) ? 1 : 0;
    const int do_gelu    = (p->flags & Q4_IMG_OP_FLAG_GELU_APPROX) ? 1 : 0;
    if (do_gelu && swiglu_inplace) return Q4_ERR_INVALID_ARG;
    const int prescale16 = ((p->w.flags & Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16) != 0u) ? 1 : 0;
    const int use_fwht   = ((p->w.flags & Q4_IMG_TFLAG_FWHT64) != 0u) ? 1 : 0;
    const float epi_mul  = (prescale16 ? 16.0f : 1.0f) * extra_epilogue_mul;
    const float *bias_p  = (p->w.bias_va64 != 0ULL) ? (const float *)(uintptr_t)p->w.bias_va64 : NULL;
#ifdef __hexagon__
    const int is_q8_row  = (p->w.qtype == Q4_QT_HVX_Q8_G64 &&
                            p->w.layout_mode == Q4_LAYOUT_ROW_MAJOR &&
                            p->w.scale_group == 0u) ? 1 : 0;
#endif

    /* Validate optional fused SVDQuant low-rank companion branch */
    const int has_svd = ((p->w.flags & Q4_IMG_TFLAG_HAS_SVD_LOWRANK) != 0u &&
                         p->svd_rank != 0u) ? 1 : 0;
    const uint16_t *svd_a = NULL;
    const uint16_t *svd_b = NULL;
    if (has_svd) {
        if ((p->svd_rank != 32u && p->svd_rank != 64u && p->svd_rank != 128u) ||
            (p->svd_qtype != Q4_QT_F16 && p->svd_qtype != Q4_QT_BF16) ||
            p->svd_a_va == 0ULL || p->svd_b_va == 0ULL) {
            return Q4_ERR_INVALID_ARG;
        }
        svd_a = (const uint16_t *)(uintptr_t)p->svd_a_va;
        svd_b = (const uint16_t *)(uintptr_t)p->svd_b_va;
    }

    /* Wave v1.5.2 (#1199/#1200): Detect whether prescale16 or FWHT64 can be fused directly in L1D
     * inside the HMX activation packer (0 DDR copy, 0 M>256 chunking -> 1.0x weight DMA!).
     * W8A8 uses dynamic FP32->U8 activation scaling -> exact scale-invariant (needs NO /16 prescale!). */
    int l1_prescale16 = 0;
    int l1_fwht64     = 0;
    int w8a8_eligible = 0;
#ifdef __hexagon__
    if (!use_ref && !has_svd && N >= 64u && (N & 63u) == 0u && q4_img_session_hmx_available(sess)) {
        const int no_fp32_req = ((p->w.flags & Q4_IMG_TFLAG_FP32_ACCUM_REQ) == 0u) ? 1 : 0;
        if (no_fp32_req) {
            if (is_q8_row && (K & 127u) == 0u) {
                w8a8_eligible = 1;
            } else if (M >= 32u &&
                       ((p->w.qtype == Q4_IMG_QT_FP8_E4M3 &&
                         p->w.layout_mode == Q4_LAYOUT_ROW_MAJOR &&
                         p->w.scale_group == 0u && (K & 127u) == 0u) ||
                        ((p->w.qtype == Q4_QT_HVX_Q8_G64 || p->w.qtype == Q4_QT_HVX_W4_G64) &&
                         p->w.layout_mode == Q4_LAYOUT_HVX_TILE32 && (K & 255u) == 0u))) {
                w8a8_eligible = 1;
            }
        }
        if (prescale16) {
            if (w8a8_eligible) {
                l1_prescale16 = 1;
            } else if (!use_fwht && p->w.layout_mode == Q4_LAYOUT_ROW_MAJOR &&
                       ((p->w.qtype == Q4_QT_BF16 && (K & 31u) == 0u) ||
                        (p->w.qtype == Q4_IMG_QT_FP8_E4M3 && (K & 63u) == 0u))) {
                l1_prescale16 = 1;
            }
        }
        if (use_fwht && w8a8_eligible && (K & 63u) == 0u) {
            l1_fwht64 = 1;
        }
    }
#endif

    const int need_ddr_prescale = (prescale16 && !l1_prescale16) ? 1 : 0;
    const int need_ddr_fwht     = (use_fwht && !l1_fwht64) ? 1 : 0;
    const uint64_t mk64         = (uint64_t)M * (uint64_t)K;

    /* Guard cDSP Unsigned PD heap only when a DDR transformed X copy is actually needed! */
    if ((need_ddr_prescale || need_ddr_fwht) && M > 256u && mk64 > 1048576ULL) {
        q4_img_gemm_params_t sub = *p;
        for (uint32_t m0 = 0u; m0 < M; m0 += 256u) {
            uint32_t mc = (m0 + 256u <= M) ? 256u : (M - m0);
            size_t x_off_b = 0u;
            if (!q4_img_f32_bytes((size_t)m0, (size_t)K, &x_off_b)) return Q4_ERR_INVALID_ARG;
            sub.x_va     = p->x_va + (uint64_t)x_off_b;
            sub.m_tokens = mc;
            if (y_split) {
                size_t ys_el = 0u;
                if (!q4_img_mul_size((size_t)m0, (size_t)y_split_stride, &ys_el)) {
                    return Q4_ERR_INVALID_ARG;
                }
                float *sub_ys[3] = {
                    y_split[0] + ys_el,
                    y_split[1] + ys_el,
                    y_split[2] + ys_el
                };
                int src_rc = img_gemm_run_impl(sess, &sub, sub_ys, y_split_stride,
                                               extra_epilogue_mul, swiglu_inplace,
                                               override_scales_va64);
                if (src_rc != Q4_OK) return src_rc;
            } else {
                size_t y_off_b = 0u;
                if (!q4_img_f32_bytes((size_t)m0, (size_t)y_stride, &y_off_b)) {
                    return Q4_ERR_INVALID_ARG;
                }
                sub.y_va = p->y_va + (uint64_t)y_off_b;
                int src_rc = img_gemm_run_impl(sess, &sub, NULL, 0u,
                                               extra_epilogue_mul, swiglu_inplace,
                                               override_scales_va64);
                if (src_rc != Q4_OK) return src_rc;
            }
        }
        return Q4_OK;
    }

    size_t mk_bytes = 0u;
    if ((need_ddr_prescale || need_ddr_fwht || l1_prescale16 || l1_fwht64) &&
        (!q4_img_f32_bytes((size_t)M, (size_t)K, &mk_bytes) ||
         mk64 > (uint64_t)(UINT32_MAX - 64u))) {
        return Q4_ERR_INVALID_ARG;
    }

    const float *X_in = (const float *)(uintptr_t)p->x_va;
    float       *Y    = y_split ? NULL : (float *)(uintptr_t)p->y_va;

    float *X_scaled = NULL;
    const float *X_base = X_in;
    if (need_ddr_prescale) {
        X_scaled = (float *)img_alloc_aligned(128u, mk_bytes);
        if (!X_scaled) return Q4_ERR_INTERNAL;
        img_prescale_job_t psj;
        psj.x_in    = X_in;
        psj.x_out   = X_scaled;
        psj.n_elems = (uint32_t)mk64;
        psj.alpha   = 0.0625f;
        psj.use_ref = use_ref;
        q4_img_pool_dispatch(sess, img_prescale_worker, &psj);
        X_base = X_scaled;
    }

    float *X_rot = NULL;
    const float *X = X_base;
    if (need_ddr_fwht) {
        if ((K & 63u) != 0u) { free(X_scaled); return Q4_ERR_INVALID_ARG; }
        X_rot = (float *)img_alloc_aligned(128u, mk_bytes);
        if (!X_rot) { free(X_scaled); return Q4_ERR_INTERNAL; }
        img_fwht_job_t fj;
        fj.x_in    = X_base;
        fj.x_rot   = X_rot;
        fj.M       = M;
        fj.K       = K;
        fj.seed    = p->w.fwht_seed;
        fj.use_ref = use_ref;
        if (fj.seed != 0u) img_fwht64_build_sign_masks(fj.seed, fj.sign_masks);
        q4_img_pool_dispatch(sess, img_fwht_worker, &fj);
        X = X_rot;
    }

    int rc = Q4_OK;
    uint32_t rows_done = 0u;
    uint32_t svd_done  = 0u;
    int bias_done_hmx  = 0;
    int gelu_done_hmx  = 0;

#ifdef __hexagon__
    if (!use_ref && N >= 64u && q4_img_session_hmx_available(sess)) {
        const uint32_t n_hmx = N & ~63u;
        const int allow_w8a8 = (!has_svd && !(p->w.flags & Q4_IMG_TFLAG_FP32_ACCUM_REQ)) ? 1 : 0;
        /* When X was NOT pre-divided by 16 (l1_prescale16 == 1), W8A8 operates on unscaled X! */
        const float w8a8_epi = need_ddr_prescale ? epi_mul : extra_epilogue_mul;

        if ((is_q8_row || (p->w.qtype == Q4_IMG_QT_FP8_E4M3 &&
                           p->w.layout_mode == Q4_LAYOUT_ROW_MAJOR &&
                           p->w.scale_group == 0u && M >= 32u)) &&
            (K & 127u) == 0u && allow_w8a8) {
            /* Wave v1.5.2 (#1199/#1200): Full-K Chained W8A8 (FP8_E4M3 & Q8_ROW, 54.8 TOPS!) */
            rc = img_gemm_fp8_w8a8_hmx(sess, &p->w, X, Y, y_split, y_split_stride,
                                       M, y_stride, accum, w8a8_epi, l1_fwht64,
                                       swiglu_inplace, do_gelu, bias_p, is_q8_row,
                                       override_scales_va64);
            if (rc == Q4_OK) {
                rows_done     = n_hmx;
                bias_done_hmx = 1;
                gelu_done_hmx = do_gelu;
            } else if (rc == Q4_ERR_HMX_LOCK || rc == Q4_ERR_OOM_VTCM) {
                /* Graceful fallback to FP16 HMX for FP8 (if not Q8_ROW and not l1_fwht64) */
                rc = Q4_OK;
                if (!is_q8_row && !l1_fwht64) {
                    rc = img_gemm_bf16_hmx(sess, &p->w, X, Y, y_split, y_split_stride,
                                           M, y_stride, accum, epi_mul, l1_prescale16,
                                           swiglu_inplace, do_gelu, bias_p, override_scales_va64);
                    if (rc == Q4_OK) {
                        rows_done     = n_hmx;
                        bias_done_hmx = 1;
                        gelu_done_hmx = do_gelu;
                    } else if (rc == Q4_ERR_HMX_LOCK || rc == Q4_ERR_OOM_VTCM) {
                        rc = Q4_OK;
                    }
                }
            }
        } else if ((p->w.qtype == Q4_QT_HVX_Q8_G64 || p->w.qtype == Q4_QT_HVX_W4_G64) &&
                   p->w.layout_mode == Q4_LAYOUT_HVX_TILE32 && (K & 255u) == 0u &&
                   M >= 32u && allow_w8a8) {
            /* Wave v1.5.2 / v2.1: Native Q8_G64 & W4_G64 TILE32 W8A8/W4A8 (L1D-fused FWHT-64!) */
            rc = img_gemm_q8_w8a8_hmx(sess, &p->w, X, Y, y_split, y_split_stride,
                                      M, y_stride, accum, w8a8_epi, l1_fwht64,
                                      swiglu_inplace, do_gelu, bias_p);
            if (rc == Q4_OK) {
                rows_done     = n_hmx;
                bias_done_hmx = 1;
                gelu_done_hmx = do_gelu;
            } else if (rc == Q4_ERR_HMX_LOCK || rc == Q4_ERR_OOM_VTCM) {
                rc = Q4_OK;
                if (!l1_fwht64 && !l1_prescale16 && !swiglu_inplace) {
                    rc = img_gemm_w8a16_hmx(sess, &p->w, X, X_base, Y, y_split, y_split_stride,
                                            M, y_stride, accum, epi_mul,
                                            NULL, NULL, 0u, 0u);
                    if (rc == Q4_OK) rows_done = n_hmx;
                    else if (rc == Q4_ERR_HMX_LOCK || rc == Q4_ERR_OOM_VTCM) rc = Q4_OK;
                }
            }
        } else if ((p->w.qtype == Q4_QT_HVX_Q8_G64 ||
                    p->w.qtype == Q4_QT_HVX_W6_G64 ||
                    p->w.qtype == Q4_QT_HVX_W4_G64) &&
                   p->w.layout_mode == Q4_LAYOUT_HVX_TILE32 && !swiglu_inplace) {
            rc = img_gemm_w8a16_hmx(sess, &p->w, X, X_base, Y, y_split, y_split_stride,
                                    M, y_stride, accum, epi_mul,
                                    svd_a, svd_b, has_svd ? p->svd_rank : 0u, p->svd_qtype);
            if (rc == Q4_OK) {
                rows_done = n_hmx;
                if (has_svd) svd_done = n_hmx;
            } else if (rc == Q4_ERR_HMX_LOCK || rc == Q4_ERR_OOM_VTCM) {
                rc = Q4_OK;
                rows_done = 0u;
                svd_done  = 0u;
            }
        } else if (p->w.layout_mode == Q4_LAYOUT_ROW_MAJOR &&
                   ((p->w.qtype == Q4_QT_BF16 && (K & 31u) == 0u) ||
                    (p->w.qtype == Q4_IMG_QT_FP8_E4M3 && (K & 63u) == 0u))) {
            rc = img_gemm_bf16_hmx(sess, &p->w, X, Y, y_split, y_split_stride,
                                   M, y_stride, accum, epi_mul, l1_prescale16,
                                   swiglu_inplace, do_gelu, bias_p, override_scales_va64);
            if (rc == Q4_OK) {
                rows_done     = n_hmx;
                bias_done_hmx = 1;
                gelu_done_hmx = do_gelu;
            } else if (rc == Q4_ERR_HMX_LOCK || rc == Q4_ERR_OOM_VTCM) {
                rc = Q4_OK;
                rows_done = 0u;
            }
        }
    }
#endif

    /* When gelu_approx is fused in HMX (or full REF_C with !has_svd), rows_ref fuses bias+GELU too. */
    const int ref_fuse_gelu = (do_gelu && !has_svd && (gelu_done_hmx || rows_done == 0u)) ? 1 : 0;

    /* If L1-fused prescale/FWHT fell back to REF/HVX tail, materialize DDR X cleanly */
    if (rc == Q4_OK && rows_done < N) {
        if (l1_prescale16 && !X_scaled) {
            X_scaled = (float *)img_alloc_aligned(128u, mk_bytes);
            if (!X_scaled) { free(X_rot); return Q4_ERR_INTERNAL; }
            img_prescale_job_t psj = { X_in, X_scaled, (uint32_t)mk64, 0.0625f, use_ref };
            q4_img_pool_dispatch(sess, img_prescale_worker, &psj);
            X_base = X_scaled;
            X      = X_base;
        }
        if (l1_fwht64 && !X_rot) {
            X_rot = (float *)img_alloc_aligned(128u, mk_bytes);
            if (!X_rot) { free(X_scaled); return Q4_ERR_INTERNAL; }
            img_fwht_job_t fj;
            fj.x_in    = X_base;
            fj.x_rot   = X_rot;
            fj.M       = M;
            fj.K       = K;
            fj.seed    = p->w.fwht_seed;
            fj.use_ref = use_ref;
            if (fj.seed != 0u) img_fwht64_build_sign_masks(fj.seed, fj.sign_masks);
            q4_img_pool_dispatch(sess, img_fwht_worker, &fj);
            X = X_rot;
        }
        rc = img_gemm_rows_ref(sess, &p->w, X, Y, y_split, y_split_stride, M, y_stride,
                               rows_done, N - rows_done, accum, use_ref, epi_mul,
                               swiglu_inplace, ref_fuse_gelu, bias_p, override_scales_va64);
    }

    if (rc == Q4_OK && has_svd && svd_done < N) {
        rc = img_svd_add_rows_ref(X_base, svd_a, svd_b, Y, y_split, y_split_stride,
                                  M, K, y_stride, svd_done, N - svd_done,
                                  p->svd_rank, p->svd_qtype, epi_mul);
    }

    /* Optional FP32 bias addition (skipped when fused in HMX epilogue, swiglu, or ref_fuse_gelu!) */
    if (rc == Q4_OK && bias_p != NULL && !swiglu_inplace && !ref_fuse_gelu) {
        if (!bias_done_hmx) {
            img_bias_add_job_t bj;
            bj.Y              = Y;
            bj.Y_split[0]     = y_split ? y_split[0] : NULL;
            bj.Y_split[1]     = y_split ? y_split[1] : NULL;
            bj.Y_split[2]     = y_split ? y_split[2] : NULL;
            bj.y_split_stride = y_split_stride;
            bj.bias           = bias_p;
            bj.M              = M;
            bj.N              = N;
            bj.y_stride       = y_stride;
            bj.use_ref        = use_ref;
            q4_img_pool_dispatch(sess, img_bias_add_worker, &bj);
        } else if (rows_done < N) {
            /* Bias already fused for [0..rows_done-1]; apply only to N%64 tail rows! */
            for (uint32_t m = 0u; m < M; m++) {
                float *ym = Y + (size_t)m * y_stride;
                for (uint32_t n = rows_done; n < N; n++) ym[n] += bias_p[n];
            }
        }
    }

    /* Fallback post-pass GELU_approx only for W8A16/has_svd paths that did not fuse it in L1D. */
    if (rc == Q4_OK && do_gelu && !gelu_done_hmx && !ref_fuse_gelu) {
        img_gelu_post_job_t gj;
        gj.Y              = Y;
        gj.Y_split[0]     = y_split ? y_split[0] : NULL;
        gj.Y_split[1]     = y_split ? y_split[1] : NULL;
        gj.Y_split[2]     = y_split ? y_split[2] : NULL;
        gj.y_split_stride = y_split_stride;
        gj.M              = M;
        gj.N              = N;
        gj.y_stride       = y_stride;
        gj.use_ref        = use_ref;
        q4_img_pool_dispatch(sess, img_gelu_approx_post_worker, &gj);
    }

    free(X_rot);
    free(X_scaled);
    return rc;
}

int q4_img_gemm_run(q4_img_session_t *sess, const q4_img_gemm_params_t *p) {
    return img_gemm_run_impl(sess, p, NULL, 0u, 1.0f, 0, 0ULL);
}

int q4_img_gemm_run_ex(q4_img_session_t *sess, const q4_img_gemm_params_t *p,
                       float extra_epilogue_mul) {
    return img_gemm_run_impl(sess, p, NULL, 0u, extra_epilogue_mul, 0, 0ULL);
}

int q4_img_gemm_run_swiglu_inplace(q4_img_session_t *sess, const q4_img_gemm_params_t *p) {
    return img_gemm_run_impl(sess, p, NULL, 0u, 1.0f, 1, 0ULL);
}

int q4_img_gemm_run_gelu(q4_img_session_t *sess, const q4_img_gemm_params_t *p) {
    if (!sess || !p) return Q4_ERR_INVALID_ARG;
    q4_img_gemm_params_t gp = *p;
    gp.flags |= Q4_IMG_OP_FLAG_GELU_APPROX;
    return img_gemm_run_impl(sess, &gp, NULL, 0u, 1.0f, 0, 0ULL);
}

int q4_img_gemm_run_ovsc(q4_img_session_t *sess, const q4_img_gemm_params_t *p,
                         float *const y_split[3], uint32_t y_split_stride,
                         uint64_t override_scales_va64) {
    return img_gemm_run_impl(sess, p, y_split, y_split_stride, 1.0f, 0, override_scales_va64);
}

int q4_img_gemm_run_split3(q4_img_session_t *sess, const q4_img_gemm_params_t *p,
                           float *y0, float *y1, float *y2, uint32_t seg_n) {
    float *ys[3] = { y0, y1, y2 };
    return img_gemm_run_impl(sess, p, ys, seg_n, 1.0f, 0, 0ULL);
}

/* Prepare a weight row-slice [row_start .. row_start+row_count) with exact trailing
 * scales VA (FP8_E4M3 / Q8_ROW) for q4_img_gemm_run_rowslice or q4_img_gemm_run_multi. */
int q4_img_gemm_prep_rowslice_out(const q4_img_weight_ref_t *w_full,
                                  uint32_t row_start, uint32_t row_count,
                                  q4_img_gemm_multi_out_t *out) {
    if (!w_full || !out || row_count == 0u || row_start > w_full->n_rows ||
        row_count > w_full->n_rows - row_start || w_full->k_cols == 0u ||
        w_full->base_va64 == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t K = w_full->k_cols;
    q4_img_weight_ref_t sub_w = *w_full;
    sub_w.n_rows = row_count;
    if (sub_w.bias_va64 != 0ULL) {
        sub_w.bias_va64 += (uint64_t)row_start * sizeof(float);
    }
    uint64_t override_sc = 0ULL;
    if (w_full->qtype == Q4_QT_F32) {
        sub_w.base_va64 += (uint64_t)row_start * (uint64_t)K * 4ULL;
    } else if (w_full->qtype == Q4_QT_BF16) {
        sub_w.base_va64 += (uint64_t)row_start * (uint64_t)K * 2ULL;
    } else if (w_full->qtype == Q4_IMG_QT_FP8_E4M3 ||
               (w_full->qtype == Q4_QT_HVX_Q8_G64 && w_full->layout_mode == Q4_LAYOUT_ROW_MAJOR)) {
        const uint64_t full_sc_off = ((uint64_t)w_full->n_rows * (uint64_t)K + 127ULL) & ~127ULL;
        const uint32_t s_per_row   = (w_full->qtype == Q4_IMG_QT_FP8_E4M3 && w_full->scale_group == 64u)
                                   ? (K >> 6) : 1u;
        override_sc     = w_full->base_va64 + full_sc_off +
                          (uint64_t)row_start * (uint64_t)s_per_row * 4ULL;
        sub_w.base_va64 = w_full->base_va64 + (uint64_t)row_start * (uint64_t)K;
    } else {
        if ((row_start & 31u) != 0u) return Q4_ERR_INVALID_ARG;
        const size_t tb = img_tile32_bytes(w_full->qtype, K);
        if (tb == 0u) return Q4_ERR_UNSUPPORTED_QT;
        sub_w.base_va64 = w_full->base_va64 + (uint64_t)(row_start >> 5) * (uint64_t)tb;
    }
    out->w                    = sub_w;
    out->override_scales_va64 = override_sc;
    return Q4_OK;
}

/* Output-row-sliced GEMM over [row_start .. row_start+row_count-1] of p->w (exact trailing
 * scales address for FP8_E4M3 / Q8_ROW on BOTH 32-bit T1 and 40-bit dma40!). */
int q4_img_gemm_run_rowslice(q4_img_session_t *sess, const q4_img_gemm_params_t *p,
                             uint32_t row_start, uint32_t row_count,
                             float *const y_split[3], uint32_t y_split_stride,
                             int swiglu_inplace) {
    if (!sess || !p) return Q4_ERR_INVALID_ARG;
    q4_img_gemm_multi_out_t mo;
    memset(&mo, 0, sizeof(mo));
    int rc = q4_img_gemm_prep_rowslice_out(&p->w, row_start, row_count, &mo);
    if (rc != Q4_OK) return rc;
    q4_img_gemm_params_t sub = *p;
    sub.w = mo.w;
    return img_gemm_run_impl(sess, &sub, y_split, y_split_stride, 1.0f,
                             swiglu_inplace, mo.override_scales_va64);
}

/* Fix #2b: Multi-output GEMM sharing VTCM-resident W8A8 act_crot + sx_all across
 * n_outs weight projections of the same input X (saves 50%-67% act_pack & FWHT-64!). */
int q4_img_gemm_run_multi(q4_img_session_t *sess, const float *X, uint32_t M,
                          const q4_img_gemm_multi_out_t *outs, uint32_t n_outs,
                          uint32_t op_flags) {
    if (!sess || !X || M == 0u || !outs || n_outs == 0u) return Q4_ERR_INVALID_ARG;
    if (__builtin_expect(q4_img_session_is_yielded(sess) != 0, 0)) return Q4_ERR_OOM_VTCM;
#ifdef __hexagon__
    const int use_ref = (op_flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    if (!use_ref && n_outs >= 2u && n_outs <= Q4_IMG_GEMM_MAX_MULTI_OUTS &&
        q4_img_session_hmx_available(sess)) {
        const uint32_t K0    = outs[0].w.k_cols;
        const uint16_t qt0   = outs[0].w.qtype;
        const uint8_t  lm0   = outs[0].w.layout_mode;
        const uint32_t fwht0 = outs[0].w.flags & Q4_IMG_TFLAG_FWHT64;
        const uint32_t seed0 = outs[0].w.fwht_seed;
        const int is_q8_row  = (qt0 == Q4_QT_HVX_Q8_G64 && lm0 == Q4_LAYOUT_ROW_MAJOR &&
                                outs[0].w.scale_group == 0u) ? 1 : 0;
        const int is_fp8_rm  = (qt0 == Q4_IMG_QT_FP8_E4M3 && lm0 == Q4_LAYOUT_ROW_MAJOR &&
                                outs[0].w.scale_group == 0u && M >= 32u) ? 1 : 0;
        const int is_q8_t32  = ((qt0 == Q4_QT_HVX_Q8_G64 || qt0 == Q4_QT_HVX_W4_G64) &&
                                lm0 == Q4_LAYOUT_HVX_TILE32 && M >= 32u) ? 1 : 0;
        int can_share = 0;
        if ((is_q8_row || is_fp8_rm) && (K0 & 127u) == 0u) can_share = 1;
        else if (is_q8_t32 && (K0 & 255u) == 0u)           can_share = 2;

        if (can_share != 0) {
            for (uint32_t oi = 0u; oi < n_outs; oi++) {
                const q4_img_weight_ref_t *w = &outs[oi].w;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
                if (w->is_va40 != 0u) return Q4_ERR_DMA_FAULT;
#endif
                if (outs[oi].swiglu_inplace && outs[oi].gelu_approx) return Q4_ERR_INVALID_ARG;
                if (w->k_cols != K0 || w->qtype != qt0 || w->layout_mode != lm0 ||
                    w->scale_group != 0u || w->base_va64 == 0ULL ||
                    w->n_rows < 64u || (w->n_rows & 63u) != 0u ||
                    (w->flags & Q4_IMG_TFLAG_FWHT64) != fwht0 || w->fwht_seed != seed0 ||
                    (w->flags & (Q4_IMG_TFLAG_HAS_SVD_LOWRANK | Q4_IMG_TFLAG_FP32_ACCUM_REQ)) != 0u) {
                    can_share = 0;
                    break;
                }
                if (outs[oi].y_split_stride > 0u) {
                    if (!outs[oi].y_split[0] || !outs[oi].y_split[1] || !outs[oi].y_split[2] ||
                        (outs[oi].y_split_stride & 63u) != 0u ||
                        w->n_rows != 3u * outs[oi].y_split_stride) {
                        return Q4_ERR_INVALID_ARG;
                    }
                } else {
                    const uint32_t ys = outs[oi].y_stride ? outs[oi].y_stride : w->n_rows;
                    if (!outs[oi].y || ys < w->n_rows) return Q4_ERR_INVALID_ARG;
                }
            }
        }
        if (can_share == 1) {
            int rc = img_gemm_fp8_w8a8_hmx_multi(sess, X, M, outs, n_outs,
                                                 (fwht0 != 0u) ? 1 : 0, is_q8_row);
            if (rc == Q4_OK) return Q4_OK;
            if (rc != Q4_ERR_HMX_LOCK && rc != Q4_ERR_OOM_VTCM) return rc;
        } else if (can_share == 2) {
            int rc = img_gemm_q8_w8a8_hmx_multi(sess, X, M, outs, n_outs,
                                                (fwht0 != 0u) ? 1 : 0);
            if (rc == Q4_OK) return Q4_OK;
            if (rc != Q4_ERR_HMX_LOCK && rc != Q4_ERR_OOM_VTCM) return rc;
        }
    }
#endif
    /* Fallback: execute each projection sequentially through full img_gemm_run_impl */
    for (uint32_t oi = 0u; oi < n_outs; oi++) {
        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w        = outs[oi].w;
        gp.x_va     = (uint64_t)(uintptr_t)X;
        gp.y_va     = (uint64_t)(uintptr_t)outs[oi].y;
        gp.m_tokens = M;
        gp.y_stride = outs[oi].y_stride ? outs[oi].y_stride : outs[oi].w.n_rows;
        gp.flags    = op_flags
                    | (outs[oi].accum ? Q4_IMG_OP_FLAG_ACCUM_Y : 0u)
                    | (outs[oi].gelu_approx ? Q4_IMG_OP_FLAG_GELU_APPROX : 0u);
        const float epi = (outs[oi].epilogue_mul != 0.0f) ? outs[oi].epilogue_mul : 1.0f;
        float *const *ys = (outs[oi].y_split_stride > 0u) ? outs[oi].y_split : NULL;
        int rc = img_gemm_run_impl(sess, &gp, ys, outs[oi].y_split_stride,
                                   epi, outs[oi].swiglu_inplace, outs[oi].override_scales_va64);
        if (rc != Q4_OK) return rc;
    }
    return Q4_OK;
}
