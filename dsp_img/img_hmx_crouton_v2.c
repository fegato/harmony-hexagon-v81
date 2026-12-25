/* SPDX-License-Identifier: Apache-2.0
 *
 * img_hmx_crouton_v2.c — Bare-Metal Hexagon v81/v79 Direct uDMA -> VTCM wgt_crot
 *                        HMX GEMM Engine for Q4_HMX_CROTON_V2 (Q4C2) Weights.
 *
 * Key properties:
 *   - S8_CHAINED & S8_G64: Direct 1D uDMA (srcbypass=1) straight into VTCM
 *     wgt_crot[hslot] & bias_buf[hslot] — ZERO vbuf staging, ZERO online
 *     vlut32, ZERO 4-stage vdeal transpose, ZERO sum_w/l1_w reduction!
 *   - Eliminating vbuf frees up to 2 MiB VTCM, doubling resident M-tile
 *     (64 -> 128+) under identical VTCM budgets with strict #894 4 MiB TLB
 *     page-crossing protection (+8 KiB tail guard on every HMX operand).
 *   - W4_G64_CROT (+ optional SVD-r32/64/128): Zero-transpose HVX nibble
 *     unpack directly into VTCM wgt_crot + compact (p, sum_w) bias rebuild +
 *     fused FP32 low-rank branch Y += (X @ B^T) @ A^T.
 *   - Zero scalar VTCM accesses; zero HVX instructions inside Thread-9 HMX
 *     callback (img_crouton_v2_hmx_cb); zero l2fetch; stack frames <= 512 B.
 */

#include "img_hmx_crouton_v2.h"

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

static void *cv2_alloc_aligned(size_t align, size_t bytes) {
    if (align == 0u || (align & (align - 1u)) != 0u) return NULL;
    if (bytes == 0u) bytes = align;
    size_t sz = 0u;
    if (!q4_img_align_size(bytes, align, &sz)) return NULL;
#ifdef __hexagon__
    void *p = memalign(align, sz);
    if (p) memset(p, 0, sz);
    return p;
#else
    void *p = aligned_alloc(align, sz);
    if (p) memset(p, 0, sz);
    return p;
#endif
}

static inline float cv2_exp2_neg_bias(int8_t bias) {
    if (bias == 0) return 1.0f;
    int32_t e = 127 - (int32_t)bias;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    uint32_t u = (uint32_t)e << 23;
    float f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline float cv2_f16_to_f32(uint16_t h) {
    return q4_f16_to_f32_bits(h);
}

static inline float cv2_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline float cv2_read_svd_elem(const uint16_t *p, uint16_t svd_qtype) {
    return (svd_qtype == (uint16_t)Q4_QT_BF16) ? cv2_bf16_to_f32(*p) : cv2_f16_to_f32(*p);
}

/* =========================================================================
 * 1. #894 4 MiB VTCM TLB Page-Safe Direct-uDMA Zero-vbuf Planner
 * ========================================================================= */

int q4_img_cv2_plan_vtcm(q4_img_cv2_vtcm_layout_t *L,
                         uintptr_t base_va, size_t budget_bytes,
                         uint32_t fmt, uint32_t k_tile,
                         uint32_t n_m64_slots, uint32_t n_k_tiles) {
    if (!L) return 0;
    memset(L, 0, sizeof(*L));

    const int is_g64 = (fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_G64 ||
                        fmt == (uint32_t)Q4_HMX_CV2_FMT_W4_G64_CROT) ? 1 : 0;
    const int is_w4  = (fmt == (uint32_t)Q4_HMX_CV2_FMT_W4_G64_CROT) ? 1 : 0;

    if (fmt != (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED && !is_g64) return 0;
    const uint32_t kt_mask = is_g64 ? 255u : 127u;
    const uint32_t kt_cap  = is_g64 ? 1024u : 6144u;
    if (k_tile == 0u || (k_tile & kt_mask) != 0u || k_tile > kt_cap ||
        n_m64_slots == 0u || n_m64_slots > Q4_IMG_GEMM_MAX_M_SLOTS ||
        n_k_tiles == 0u || n_k_tiles > Q4_IMG_GEMM_MAX_K_TILES ||
        (size_t)n_m64_slots * (size_t)n_k_tiles > Q4_IMG_GEMM_MAX_ACT_SLOTS) {
        return 0;
    }

    const size_t   guard = Q4_IMG_VTCM_HMX_GUARD_BYTES;
    const uint32_t ng    = k_tile >> 6;

    L->n_m64_slots = n_m64_slots;
    L->n_k_tiles   = n_k_tiles;
    L->k_tile      = k_tile;
    L->act_slot_bytes = (size_t)k_tile * 64u;
    if (is_g64) {
        L->wgt_slot_bytes  = (size_t)ng * 4096u;
        L->out_slot_bytes  = (size_t)n_m64_slots * (size_t)ng * 8192u;
        L->bias_slot_bytes = ((size_t)ng * 1024u + 2047u) & ~(size_t)2047u;
    } else {
        L->wgt_slot_bytes  = (size_t)k_tile * 64u;
        L->out_slot_bytes  = (size_t)n_m64_slots * 8192u;
        L->bias_slot_bytes = 2048u;
    }
    L->w4_raw_slot_bytes = is_w4 ? ((size_t)ng * 2048u) : 0u;

    /* #894 4 MiB TLB guard: no single HMX section (+8 KiB tail guard) may exceed 4 MiB */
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
    if (is_w4) {
        /* Tiny W4 nibble ping-pong buffer (half of S8, e.g. 32 KiB for K_tile=1024!) */
        size_t w4_al = (L->w4_raw_slot_bytes + 127u) & ~(size_t)127u;
        size_t woff  = q4_img_vtcm_align_va(L->hmx_end, 128u, base_va);
        if (woff + 2u * w4_al > budget_bytes) {
            memset(L, 0, sizeof(*L));
            return 0;
        }
        L->off_w4_raw[0] = woff;
        L->off_w4_raw[1] = woff + w4_al;
        L->total_bytes   = woff + 2u * w4_al;
        L->zero_vbuf     = 0;
    } else {
        /* ZERO vbuf: uDMA writes directly into off_wgt[0..1] & off_bias[0..1]! */
        L->zero_vbuf = 1;
    }

    L->valid = 1;
    return 1;
}

int q4_img_cv2_select_plan(q4_img_cv2_vtcm_layout_t *L,
                           uintptr_t base_va, size_t budget_bytes,
                           uint32_t fmt, uint32_t M, uint32_t K, uint32_t hdr_k_tile) {
    if (!L || M == 0u || K == 0u) return 0;
    const uint32_t m64_tiles = (M + 63u) >> 6;
    static const uint32_t nm_cands[14] = {
        48u, 36u, 32u, 24u, 20u, 16u, 12u, 10u, 8u, 6u, 4u, 3u, 2u, 1u
    };

    if (fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
        if (hdr_k_tile == 0u || (hdr_k_tile & 127u) != 0u ||
            hdr_k_tile > 6144u || (K % hdr_k_tile) != 0u) {
            return 0;
        }
        const uint32_t kt = hdr_k_tile;
        const uint32_t n_kt_full = K / kt;
        const uint32_t n_kt_hi   = (n_kt_full <= Q4_IMG_GEMM_MAX_K_TILES)
                                 ? n_kt_full : Q4_IMG_GEMM_MAX_K_TILES;
        const uint32_t nkt_opts[2] = { n_kt_hi, 1u };
        const int      n_opts      = (n_kt_hi > 1u) ? 2 : 1;

        /* Maximize resident M-tile (n_m64_slots) first to minimize weight DDR reads! */
        for (int nmi = 0; nmi < 14; nmi++) {
            uint32_t nm = nm_cands[nmi];
            if (nm > m64_tiles) nm = m64_tiles;
            if (nm == 0u) continue;
            for (int nki = 0; nki < n_opts; nki++) {
                if (q4_img_cv2_plan_vtcm(L, base_va, budget_bytes, fmt, kt, nm, nkt_opts[nki])) {
                    return 1;
                }
            }
        }
        return 0;
    }

    /* S8_G64 / W4_G64_CROT: choose largest resident M-tile, then largest k_tile in {1024,512,256} */
    if (fmt != (uint32_t)Q4_HMX_CV2_FMT_S8_G64 &&
        fmt != (uint32_t)Q4_HMX_CV2_FMT_W4_G64_CROT) {
        return 0;
    }
    if ((K & 255u) != 0u) return 0;
    static const uint32_t kt_g64_cands[3] = { 1024u, 512u, 256u };
    for (int nmi = 0; nmi < 14; nmi++) {
        uint32_t nm = nm_cands[nmi];
        if (nm > m64_tiles) nm = m64_tiles;
        if (nm == 0u) continue;
        for (int ki = 0; ki < 3; ki++) {
            uint32_t kt = kt_g64_cands[ki];
            if (kt > K) kt = K;
            if ((kt & 255u) != 0u) continue;
            if (q4_img_cv2_plan_vtcm(L, base_va, budget_bytes, fmt, kt, nm, 1u)) {
                return 1;
            }
        }
    }
    return 0;
}

/* =========================================================================
 * 2. Exact Portable C11 Reference Path (OP_FLAG_REF_C & Non-Hexagon Fallback)
 * ========================================================================= */

static void cv2_fwht64_apply_row(float *dst, const float *src, uint32_t K, uint32_t seed) {
    const uint64_t sign_lo = (seed == Q4_FWHT_SEED_CANONICAL) ? Q4_FWHT_SIGN_LO : 0ULL;
    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        float buf[64];
        for (uint32_t i = 0u; i < 64u; i++) {
            float v = src[k0 + i];
            if ((sign_lo >> i) & 1ULL) v = -v;
            buf[i] = v;
        }
        for (uint32_t step = 1u; step < 64u; step <<= 1) {
            for (uint32_t base = 0u; base < 64u; base += (step << 1)) {
                for (uint32_t j = 0u; j < step; j++) {
                    float a = buf[base + j];
                    float b = buf[base + j + step];
                    buf[base + j]        = a + b;
                    buf[base + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = 0u; i < 64u; i++) dst[k0 + i] = buf[i] * 0.125f;
    }
}

static int cv2_gemm_ref_c(const q4_hmx_cv2_hdr_t *h, const uint8_t *blob,
                          const float *X, float *Y, const float *bias_ddr,
                          uint32_t M, uint32_t y_stride, int accum, float epi_mul) {
    const uint32_t N = h->n_rows;
    const uint32_t K = h->k_cols;
    const int use_fwht = ((h->flags & Q4_HMX_CV2_FLAG_FWHT64) != 0u) ? 1 : 0;
    const float inv_sh = cv2_exp2_neg_bias(h->scale_exp_bias);

    float *x_rot = (float *)cv2_alloc_aligned(128u, (size_t)K * sizeof(float));
    float *w_row = (float *)cv2_alloc_aligned(128u, (size_t)K * sizeof(float));
    float *svd_z = (h->svd_rank > 0u)
                 ? (float *)cv2_alloc_aligned(128u, (size_t)M * h->svd_rank * sizeof(float))
                 : NULL;
    if (!x_rot || !w_row || (h->svd_rank > 0u && !svd_z)) {
        free(svd_z); free(w_row); free(x_rot);
        return Q4_ERR_INTERNAL;
    }

    if (h->svd_rank > 0u) {
        const uint16_t *b_ptr = (const uint16_t *)(blob + h->svd_b_off);
        for (uint32_t m = 0u; m < M; m++) {
            const float *xm = X + (size_t)m * K;
            for (uint32_t r = 0u; r < h->svd_rank; r++) {
                float acc = 0.0f;
                const uint16_t *br = b_ptr + (size_t)r * K;
                for (uint32_t k = 0u; k < K; k++) {
                    acc += xm[k] * cv2_read_svd_elem(&br[k], h->svd_qtype);
                }
                svd_z[(size_t)m * h->svd_rank + r] = acc;
            }
        }
    }

    const uint16_t *a_ptr = (h->svd_rank > 0u)
                          ? (const uint16_t *)(blob + h->svd_a_off) : NULL;

    for (uint32_t b = 0u; b < h->n_blk64; b++) {
        for (uint32_t local_c = 0u; local_c < 64u; local_c++) {
            const uint32_t row  = b * 64u + local_c;
            const uint32_t half = local_c >> 5;
            const uint32_t c32  = local_c & 31u;

            if (h->fmt == (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
                const uint32_t kt   = h->k_tile;
                const uint32_t n_g  = kt >> 6;
                const size_t   half_b = (size_t)32u * kt;
                for (uint32_t ki = 0u; ki < h->n_k_chunks; ki++) {
                    const uint32_t unit = b * h->n_k_chunks + ki;
                    const int8_t  *w_crot = (const int8_t *)(blob + h->wgt_off +
                                            (size_t)unit * h->blk_wgt_stride + (size_t)half * half_b);
                    float s_row = 1.0f;
                    if ((h->flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) {
                        const float *sr = (const float *)(blob + h->stats_off +
                                          (size_t)unit * Q4_HMX_CV2_STATS_BYTES + 512u);
                        s_row = sr[local_c];
                    } else if ((h->flags & Q4_HMX_CV2_FLAG_HAS_SC_EFF) != 0u &&
                               (h->flags & Q4_HMX_CV2_FLAG_HAS_BIAS_HILO) != 0u) {
                        const float    *sc = (const float *)(blob + h->sceff_off +
                                             (size_t)unit * Q4_HMX_CV2_SCEFF_BYTES);
                        const uint32_t *bh = (const uint32_t *)(blob + h->bias_off +
                                             (size_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES +
                                             (size_t)half * 512u);
                        uint32_t e_hi = bh[c32] >> 10;
                        uint32_t p_sh = (e_hi <= 16u) ? (16u - e_hi) : 0u;
                        s_row = sc[local_c] * ldexpf(1.0f, -(int)p_sh);
                    }
                    for (uint32_t g = 0u; g < n_g; g++) {
                        const int8_t *cg = w_crot + (size_t)g * 2048u;
                        for (uint32_t k = 0u; k < 64u; k++) {
                            int8_t q = cg[q4_hmx_cv2_s8_crot_idx(c32, k)];
                            w_row[ki * kt + g * 64u + k] = (float)q * s_row;
                        }
                    }
                }
            } else if (h->fmt == (uint16_t)Q4_HMX_CV2_FMT_S8_G64) {
                for (uint32_t g = 0u; g < h->n_k_chunks; g++) {
                    const uint32_t unit = b * h->n_k_chunks + g;
                    const int8_t  *cg   = (const int8_t *)(blob + h->wgt_off +
                                          (size_t)unit * 4096u + (size_t)half * 2048u);
                    float s_g = 1.0f;
                    if ((h->flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) {
                        const float *sr = (const float *)(blob + h->stats_off +
                                          (size_t)unit * Q4_HMX_CV2_STATS_BYTES + 512u);
                        s_g = sr[local_c];
                    } else {
                        const float    *sc = (const float *)(blob + h->sceff_off +
                                             (size_t)unit * Q4_HMX_CV2_SCEFF_BYTES);
                        const uint32_t *bh = (const uint32_t *)(blob + h->bias_off +
                                             (size_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES +
                                             (size_t)half * 512u);
                        uint32_t e_hi = bh[c32] >> 10;
                        uint32_t p_sh = (e_hi <= 16u) ? (16u - e_hi) : 0u;
                        s_g = sc[local_c] * ldexpf(1.0f, -(int)p_sh);
                    }
                    for (uint32_t k = 0u; k < 64u; k++) {
                        int8_t q = cg[q4_hmx_cv2_s8_crot_idx(c32, k)];
                        w_row[g * 64u + k] = (float)q * s_g;
                    }
                }
            } else { /* Q4_HMX_CV2_FMT_W4_G64_CROT */
                for (uint32_t g = 0u; g < h->n_k_chunks; g++) {
                    const uint32_t unit   = b * h->n_k_chunks + g;
                    const uint8_t *w4_h   = blob + h->wgt_off + (size_t)unit * 2048u + (size_t)half * 1024u;
                    const uint16_t *s_f16 = (const uint16_t *)(blob + h->sceff_off +
                                            (size_t)unit * Q4_HMX_CV2_W4_META_BYTES);
                    float s_g = cv2_f16_to_f32(s_f16[local_c]) * inv_sh;
                    for (uint32_t k = 0u; k < 64u; k++) {
                        uint32_t idx  = q4_hmx_cv2_s8_crot_idx(c32, k);
                        uint32_t k4   = idx >> 7;
                        uint32_t lane = idx & 127u;
                        uint8_t  pk   = w4_h[(size_t)(k4 >> 1) * 128u + lane];
                        uint32_t q4   = (k4 & 1u) ? ((uint32_t)pk >> 4) : ((uint32_t)pk & 0x0Fu);
                        int32_t  s8   = (int32_t)(q4 * 2u) - 15;
                        w_row[g * 64u + k] = (float)s8 * s_g;
                    }
                }
            }

            const float bval = bias_ddr ? bias_ddr[row] : 0.0f;
            for (uint32_t m = 0u; m < M; m++) {
                const float *xm = X + (size_t)m * K;
                const float *xp = xm;
                if (use_fwht) {
                    cv2_fwht64_apply_row(x_rot, xm, K, h->fwht_seed);
                    xp = x_rot;
                }
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                uint32_t k = 0u;
                for (; k + 4u <= K; k += 4u) {
                    s0 += xp[k + 0u] * w_row[k + 0u];
                    s1 += xp[k + 1u] * w_row[k + 1u];
                    s2 += xp[k + 2u] * w_row[k + 2u];
                    s3 += xp[k + 3u] * w_row[k + 3u];
                }
                float acc = (s0 + s1) + (s2 + s3);
                for (; k < K; k++) acc += xp[k] * w_row[k];
                if (h->svd_rank > 0u) {
                    const uint16_t *ar = a_ptr + (size_t)row * h->svd_rank;
                    const float    *zm = svd_z + (size_t)m * h->svd_rank;
                    for (uint32_t r = 0u; r < h->svd_rank; r++) {
                        acc += zm[r] * cv2_read_svd_elem(&ar[r], h->svd_qtype);
                    }
                }
                float val = acc * epi_mul + bval;
                float *dst = &Y[(size_t)m * y_stride + row];
                *dst = accum ? (*dst + val) : val;
            }
        }
    }

    (void)N;
    free(svd_z);
    free(w_row);
    free(x_rot);
    return Q4_OK;
}

/* =========================================================================
 * 3. Hexagon v81/v79 Direct uDMA -> VTCM wgt_crot HMX Execution Engine
 * ========================================================================= */

#ifdef __hexagon__

typedef struct cv2_act_job_s {
    q4_img_session_t *sess;
    const float      *X;
    float            *sx_all;
    uint8_t          *act_crot[Q4_IMG_GEMM_MAX_ACT_SLOTS];
    uint32_t          m_base;
    uint32_t          n_m64;
    uint32_t          mb[Q4_IMG_GEMM_MAX_M_SLOTS];
    uint32_t          k_cols;
    uint32_t          n_kt_pass;
    uint32_t          k0_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          kt_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          sx_row_stride;
    int               is_g64;
    int               use_fwht;
    uint32_t          fwht_seed;
    uint32_t          fwht_sign_masks[64] __attribute__((aligned(128)));
} cv2_act_job_t;

static void cv2_build_fwht_masks(uint32_t seed, uint32_t masks[64]) {
    const uint64_t lo = (seed == Q4_FWHT_SEED_CANONICAL) ? Q4_FWHT_SIGN_LO : 0ULL;
    for (uint32_t i = 0u; i < 64u; i++) {
        masks[i] = ((lo >> i) & 1ULL) ? 0x80000000u : 0u;
    }
}

static void cv2_act_pack_worker(void *arg, uint32_t wid, uint32_t nw) {
    const cv2_act_job_t *j = (const cv2_act_job_t *)arg;
    const uint32_t n_m64   = j->n_m64;
    const uint32_t n_slots = j->n_kt_pass * n_m64;
    const uint32_t n_tasks = n_slots * 16u;
    uint8_t *scr     = q4_img_session_worker_scr(j->sess, wid);
    float   *l1_f32  = (float   *)(scr +     0u);
    uint8_t *quad_u8 =            (scr + 24576u);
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
                    if (j->is_g64) {
                        q4_img_hvx_fwht64_sign_f32_v81(l1_f32, src, sm_ptr, ng);
                        q4_hmx_quant_act_u8_row_v81(l1_f32, ng, dst_u8, sx_r);
                    } else {
                        *sx_r = q4_img_hvx_fwht64_sign_quant_u8_v81(src, dst_u8, l1_f32, sm_ptr, kt);
                    }
                } else if (j->is_g64) {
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
                if (j->is_g64) memset(sx_r, 0, (size_t)ng * sizeof(float));
                else           *sx_r = 0.0f;
            }
        }
        q4_img_hmx_pack_act_64xK_u8_quad_v81(quad_u8,
                                             j->act_crot[slot] + (size_t)q * 128u,
                                             kt);
    }
}

typedef struct cv2_pipe_s cv2_pipe_t;
typedef struct {
    const cv2_pipe_t *p;
    uint32_t          hslot;
    uint32_t          ki;
} cv2_hmx_arg_t;

struct __attribute__((aligned(64))) cv2_pipe_s {
    q4_img_session_t *sess;
    q4_dma_ctx_t     *dma;
    uint64_t          blob_va64;
    uint32_t          fmt;
    uint32_t          wgt_off;
    uint32_t          bias_off;
    uint32_t          sceff_off;
    uint32_t          blk_wgt_stride;
    int               is_va40;
    int               use_udma;
    uint8_t          *act_crot[Q4_IMG_GEMM_MAX_ACT_SLOTS];
    uint8_t          *wgt_crot[2];
    uint8_t          *out_crot[2];
    uint32_t         *bias_buf[2];
    uint8_t          *w4_raw[2];
    float            *sx_all;
    float            *sc_eff_ddr;    /* [n_blk64 * n_k_chunks * 64] or NULL */
    float            *sc_scratch[3]; /* DDR [3][ng_max * 64] for scaled epilogue / W4 */
    const uint8_t    *w4_meta_ddr;   /* DDR W4 compact meta [n_blk64 * n_k_chunks * 256] */
    float            *Y_mbase;
    float            *y_acc_blk;
    const float      *bias_ddr;
    int               is_last_k_pass;
    uint32_t          k_pass;
    uint32_t          n_k_chunks;
    uint32_t          y_stride;
    uint32_t          n_kt_pass;
    uint32_t          k0_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          kt_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          g_base;        /* starting G64 group index for G64/W4 k_pass */
    uint32_t          ng_pass;       /* groups in current k_pass for G64/W4 */
    uint32_t          n_blk64;
    uint32_t          n_m64;
    uint32_t          mb[Q4_IMG_GEMM_MAX_M_SLOTS];
    uint32_t          orig_accum;
    float             inv_sh;
    float             epi_mul;
    uint32_t          dma_transfers;
    int               hmx_err;
    cv2_hmx_arg_t     hmx_args[2];
    q4_submk_barrier_t bar;
};

/* Pure-HMX Thread-9 callback (ZERO HVX instructions — audited by build_img_dsp.sh!). */
static __attribute__((noinline)) void img_crouton_v2_hmx_cb(void *arg) {
    const cv2_hmx_arg_t *ha = (const cv2_hmx_arg_t *)arg;
    const cv2_pipe_t    *p  = ha->p;
    const uint32_t hslot    = ha->hslot;
    const uint32_t ki       = ha->ki;
    const uint8_t  *wc      = p->wgt_crot[hslot];
    const uint32_t *bc      = p->bias_buf[hslot];
    uint8_t        *ob      = p->out_crot[hslot];

    if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
        const uint32_t kt       = p->kt_arr[ki];
        const uint32_t act_base = ki * p->n_m64;
        for (uint32_t mi = 0u; mi < p->n_m64; mi++) {
            q4_img_hmx_gemm_64x64_k_u8s8_dual_v81(p->act_crot[act_base + mi], wc,
                                                  ob + (size_t)mi * 8192u, bc, kt);
        }
    } else {
        const uint32_t ng      = p->ng_pass;
        const size_t   out_m_b = (size_t)ng * 8192u;
        for (uint32_t mi = 0u; mi < p->n_m64; mi++) {
            q4_hmx_gemm_64x64_g64_u8s8_dual_v81(p->act_crot[mi], wc,
                                                ob + (size_t)mi * out_m_b, bc, ng);
        }
    }
}

/* Direct 1D uDMA (srcbypass=1) straight into VTCM wgt_crot[hslot] + bias_buf[hslot]! */
static inline int cv2_dma_kick_unit(cv2_pipe_t *p, uint32_t hslot, uint32_t b, uint32_t ki) {
    const uint32_t slot_w = hslot * 2u;
    const uint32_t slot_b = hslot * 2u + 1u;

    if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
        const uint32_t unit   = b * p->n_k_chunks + (p->k_pass / p->kt_arr[0] + ki);
        const uint64_t w_va   = p->blob_va64 + (uint64_t)p->wgt_off  + (uint64_t)unit * p->blk_wgt_stride;
        const uint64_t b_va   = p->blob_va64 + (uint64_t)p->bias_off + (uint64_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES;
        const uint32_t w_len  = p->blk_wgt_stride;
        p->dma_transfers += 2u;
        if (p->use_udma) {
            int rc = p->is_va40
                   ? q4_dma_copy_async_1d_va64(p->dma, slot_w, p->wgt_crot[hslot], w_va, w_len, 1)
                   : q4_dma_copy_async_1d(p->dma, slot_w, p->wgt_crot[hslot], (const void *)(uintptr_t)w_va, w_len, 1);
            if (rc != Q4_OK) return rc;
            return p->is_va40
                 ? q4_dma_copy_async_1d_va64(p->dma, slot_b, p->bias_buf[hslot], b_va, Q4_HMX_CV2_BIAS_HILO_BYTES, 1)
                 : q4_dma_copy_async_1d(p->dma, slot_b, p->bias_buf[hslot], (const void *)(uintptr_t)b_va, Q4_HMX_CV2_BIAS_HILO_BYTES, 1);
        }
        q4_hvx_copy_vecs_v81(p->wgt_crot[hslot], (const void *)(uintptr_t)w_va, w_len >> 7);
        q4_hvx_copy_vecs_v81(p->bias_buf[hslot], (const void *)(uintptr_t)b_va, Q4_HMX_CV2_BIAS_HILO_BYTES >> 7);
        return Q4_OK;
    }

    if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_G64) {
        const uint32_t u0    = b * p->n_k_chunks + p->g_base;
        const uint64_t w_va  = p->blob_va64 + (uint64_t)p->wgt_off  + (uint64_t)u0 * 4096u;
        const uint64_t b_va  = p->blob_va64 + (uint64_t)p->bias_off + (uint64_t)u0 * 1024u;
        const uint32_t w_len = p->ng_pass * 4096u;
        const uint32_t b_len = p->ng_pass * 1024u;
        p->dma_transfers += 2u;
        if (p->use_udma) {
            int rc = p->is_va40
                   ? q4_dma_copy_async_1d_va64(p->dma, slot_w, p->wgt_crot[hslot], w_va, w_len, 1)
                   : q4_dma_copy_async_1d(p->dma, slot_w, p->wgt_crot[hslot], (const void *)(uintptr_t)w_va, w_len, 1);
            if (rc != Q4_OK) return rc;
            return p->is_va40
                 ? q4_dma_copy_async_1d_va64(p->dma, slot_b, p->bias_buf[hslot], b_va, b_len, 1)
                 : q4_dma_copy_async_1d(p->dma, slot_b, p->bias_buf[hslot], (const void *)(uintptr_t)b_va, b_len, 1);
        }
        q4_hvx_copy_vecs_v81(p->wgt_crot[hslot], (const void *)(uintptr_t)w_va, w_len >> 7);
        q4_hvx_copy_vecs_v81(p->bias_buf[hslot], (const void *)(uintptr_t)b_va, b_len >> 7);
        return Q4_OK;
    }

    /* Q4_HMX_CV2_FMT_W4_G64_CROT: uDMA compact 2048 B/group pre-croutonized nibbles */
    const uint32_t u0    = b * p->n_k_chunks + p->g_base;
    const uint64_t w_va  = p->blob_va64 + (uint64_t)p->wgt_off + (uint64_t)u0 * 2048u;
    const uint32_t w_len = p->ng_pass * 2048u;
    p->dma_transfers += 1u;
    if (p->use_udma) {
        return p->is_va40
             ? q4_dma_copy_async_1d_va64(p->dma, slot_w, p->w4_raw[hslot], w_va, w_len, 1)
             : q4_dma_copy_async_1d(p->dma, slot_w, p->w4_raw[hslot], (const void *)(uintptr_t)w_va, w_len, 1);
    }
    q4_hvx_copy_vecs_v81(p->w4_raw[hslot], (const void *)(uintptr_t)w_va, w_len >> 7);
    return Q4_OK;
}

/* Zero-transpose HVX nibble expand for pre-croutonized W4_G64_CROT:
 * Expands 8 packed 128B nibble vectors -> 16 exact HMX weight.b S8 vectors (2*q - 15)
 * straight into VTCM wgt_crot (ZERO 4-stage vdeal transpose, ZERO sum_w/l1_w!). */
static inline void cv2_w4_expand_crot_1k_to_2k_hvx(const uint8_t *src_1k_vtcm,
                                                   uint8_t *dst_2k_vtcm) {
    const HVX_Vector mask_lo = Q6_V_vsplat_R(0x0F0F0F0Fu);
    const HVX_Vector bias_15 = Q6_V_vsplat_R(0x0F0F0F0Fu);
    const HVX_Vector *sv = (const HVX_Vector *)src_1k_vtcm;
    HVX_Vector       *dv = (HVX_Vector       *)dst_2k_vtcm;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < 8u; i++) {
        HVX_Vector pk = sv[i];
        HVX_Vector lo = Q6_V_vand_VV(pk, mask_lo);
        HVX_Vector hi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(pk, 4), mask_lo);
        HVX_Vector sl = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(lo, lo), bias_15);
        HVX_Vector sh = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(hi, hi), bias_15);
        dv[2u * i + 0u] = sl;
        dv[2u * i + 1u] = sh;
    }
}

/* Prepare W4_G64_CROT weights + bias_hilo + sc_eff (ZERO transpose, ZERO sum_w/l1_w!) */
static inline void cv2_w4_prep_groups(const cv2_pipe_t *p, uint32_t b,
                                      uint32_t hslot, uint32_t sc_slot,
                                      uint32_t wid, uint32_t nw) {
    const uint32_t ng      = p->ng_pass;
    const uint32_t n_tasks = ng * 2u;
    uint8_t  *scr          = q4_img_session_worker_scr(p->sess, wid);
    uint32_t *bias_ddr_tmp = (uint32_t *)(scr +   0u); /* 512 B 128B-aligned DDR staging */
    int32_t  *sum_w        = (int32_t  *)(scr + 512u); /* 128 B */
    uint32_t *p_sh         = (uint32_t *)(scr + 640u); /* 128 B */

    const float scale_base = p->inv_sh * p->epi_mul;

    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t half = tid & 1u;
        const uint32_t gl   = tid >> 1;
        const uint32_t unit = b * p->n_k_chunks + p->g_base + gl;

        const uint8_t *src_w4 = p->w4_raw[hslot]   + (size_t)gl * 2048u + (size_t)half * 1024u;
        uint8_t       *dst_s8 = p->wgt_crot[hslot] + (size_t)gl * 4096u + (size_t)half * 2048u;
        cv2_w4_expand_crot_1k_to_2k_hvx(src_w4, dst_s8);

        /* Reconstruct exact bias_hilo in DDR, then 128B HVX-copy to VTCM (0 scalar VTCM!) */
        const uint16_t *meta_base = (const uint16_t *)(p->w4_meta_ddr + (size_t)unit * Q4_HMX_CV2_W4_META_BYTES);
        const uint16_t *s_f16     = meta_base + (size_t)half * 32u;
        const uint16_t *p_sum     = meta_base + 64u + (size_t)half * 32u;
        float          *dst_sc    = p->sc_scratch[sc_slot] + (size_t)gl * 64u + (size_t)half * 32u;

        for (uint32_t c = 0u; c < 32u; c++) {
            uint32_t ps = q4_hmx_cv2_unpack_w4_p(p_sum[c]);
            p_sh[c]     = ps;
            sum_w[c]    = q4_hmx_cv2_unpack_w4_sum(p_sum[c]);
            dst_sc[c]   = cv2_f16_to_f32(s_f16[c]) * scale_base * (float)(1u << ps);
        }
        q4_hmx_cv2_fill_bias_half_scalar(bias_ddr_tmp, sum_w, p_sh);
        uint32_t *dst_bias = p->bias_buf[hslot] + (size_t)gl * 256u + (size_t)half * 128u;
        q4_hvx_copy_vecs_v81(dst_bias, bias_ddr_tmp, 4u);
    }
}

static inline const float *cv2_get_sc_chained(const cv2_pipe_t *p, uint32_t b, uint32_t ki,
                                              uint32_t sc_slot) {
    const uint32_t unit = b * p->n_k_chunks + (p->k_pass / p->kt_arr[0] + ki);
    const float   *base = p->sc_eff_ddr + (size_t)unit * 64u;
    if (p->epi_mul == 1.0f) return base;
    float *dst = p->sc_scratch[sc_slot];
    q4_hvx_vec_scale_copy_f32_v81(dst, base, p->epi_mul, 64u);
    return dst;
}

static inline void cv2_epi_chained_rows(const cv2_pipe_t *p, uint32_t b,
                                        uint32_t hslot, const float *sc_w, uint32_t ki,
                                        uint32_t wid, uint32_t nw) {
    const float   *sx_ki     = p->sx_all + (size_t)(ki * p->n_m64) * 64u;
    const uint8_t *out_base  = p->out_crot[hslot];
    const int      use_l2    = (p->n_kt_pass > 1u && p->y_acc_blk != NULL) ? 1 : 0;
    const int      is_end_ki = (ki + 1u == p->n_kt_pass) ? 1 : 0;
    const int      do_acc_y  = (p->k_pass > 0u || p->orig_accum) ? 1 : 0;
    const uint32_t n0        = b << 6;
    const float   *bias_n0   = (is_end_ki && p->is_last_k_pass && p->bias_ddr)
                             ? (p->bias_ddr + n0) : NULL;
    float         *Y_n0      = p->Y_mbase + n0;
    const uint32_t y_str     = p->y_stride;
    const uint32_t y_str_b   = y_str * (uint32_t)sizeof(float);
    const uint32_t dir_flag  = do_acc_y ? 0x40000000u : 0u;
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

        if (!use_l2) {
            q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, sc_w, sx_m + r0, y_r0,
                                                  y_str_b, n_rows | dir_flag, bias_n0);
            continue;
        }
        float *acc0 = p->y_acc_blk + (size_t)(mi * 64u + r0) * 64u;
        q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, sc_w, sx_m + r0, acc0,
                                              64u * (uint32_t)sizeof(float), n_rows | l2_flag, NULL);
        if (is_end_ki) {
            for (uint32_t s = 0u; s < n_rows; s++) {
                float       *dst = y_r0 + (size_t)s * y_str;
                const float *src = acc0 + (size_t)s * 64u;
                for (uint32_t c = 0u; c < 64u; c++) {
                    float v = src[c] + (bias_n0 ? bias_n0[c] : 0.0f);
                    dst[c]  = do_acc_y ? (dst[c] + v) : v;
                }
            }
        }
    }
}

static inline void cv2_epi_g64_rows(const cv2_pipe_t *p, uint32_t b,
                                    uint32_t hslot, const float *sc_w,
                                    uint32_t wid, uint32_t nw) {
    const uint32_t ng       = p->ng_pass;
    const uint8_t *out_base = p->out_crot[hslot];
    const size_t   out_m_b  = (size_t)ng * 8192u;
    const int      do_acc_y = (p->k_pass > 0u || p->orig_accum) ? 1 : 0;
    const uint32_t n0       = b << 6;
    const float   *bias_n0  = (p->is_last_k_pass && p->bias_ddr) ? (p->bias_ddr + n0) : NULL;
    float         *Y_n0     = p->Y_mbase + n0;
    const uint32_t y_str    = p->y_stride;
    const uint32_t ng_word  = ng | (do_acc_y ? 0x80000000u : 0u);
    const uint32_t n_tasks  = p->n_m64 * 16u;

    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t mi = tid >> 4;
        const uint32_t q  = tid & 15u;
        const uint32_t mb = p->mb[mi];
        const uint32_t r0 = q * 4u;
        if (r0 >= mb) continue;

        const float   *sx_m = p->sx_all + (size_t)mi * 64u * ng;
        const uint8_t *om   = out_base + (size_t)mi * out_m_b + (size_t)q * 128u;
        const float   *sx_ptrs[4];
        float         *y0_ptrs[4];
        float         *y1_ptrs[4];
        for (uint32_t s = 0u; s < 4u; s++) {
            uint32_t r = r0 + s;
            sx_ptrs[s] = (r < mb) ? (sx_m + (size_t)r * ng) : sx_m;
            if (r >= mb) {
                y0_ptrs[s] = NULL;
                y1_ptrs[s] = NULL;
            } else {
                float *yr  = Y_n0 + (size_t)(mi * 64u + r) * y_str;
                y0_ptrs[s] = yr;
                y1_ptrs[s] = yr + 32u;
            }
        }
        q4_hmx_epi_u8s8_quad_half_f32_v81(om,         sc_w,       sx_ptrs, y0_ptrs, ng_word);
        q4_hmx_epi_u8s8_quad_half_f32_v81(om + 4096u, sc_w + 32u, sx_ptrs, y1_ptrs, ng_word);
        if (bias_n0) {
            for (uint32_t s = 0u; s < 4u && (r0 + s) < mb; s++) {
                float *yr = Y_n0 + (size_t)(mi * 64u + r0 + s) * y_str;
                for (uint32_t c = 0u; c < 64u; c++) yr[c] += bias_n0[c];
            }
        }
    }
}

/* Overlapped Direct-uDMA + HMX + HVX Epilogue Worker (ZERO online weight-pack!) */
static void cv2_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    cv2_pipe_t    *p       = (cv2_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t n_kt    = (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) ? p->n_kt_pass : 1u;
    const uint32_t total   = p->n_blk64 * n_kt;
    const int      is_w4   = (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_W4_G64_CROT) ? 1 : 0;
    uint32_t seq = 0u;

    /* Single-thread fast path (hexagon-sim 1T or 1-worker session) */
    if (n_other == 0u) {
        uint32_t b = 0u, ki = 0u;
        for (uint32_t st = 0u; st < total; st++) {
            const uint32_t cur = st & 1u;
            const uint32_t nxt = cur ^ 1u;
            uint32_t b_n = b, ki_n = ki + 1u;
            if (ki_n == n_kt) { ki_n = 0u; b_n++; }

            if (p->use_udma) (void)q4_dma_wait_all(p->dma);
            if (st + 1u < total) {
                int drc = cv2_dma_kick_unit(p, nxt, b_n, ki_n);
                if (drc != Q4_OK) { p->hmx_err = drc; break; }
            }
            const float *sc_cur = NULL;
            if (is_w4) {
                cv2_w4_prep_groups(p, b, cur, 0u, 0u, 1u);
                sc_cur = p->sc_scratch[0];
            } else if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
                sc_cur = cv2_get_sc_chained(p, b, ki, 0u);
            } else {
                const uint32_t u0 = b * p->n_k_chunks + p->g_base;
                const float *base = p->sc_eff_ddr + (size_t)u0 * 64u;
                if (p->epi_mul == 1.0f) {
                    sc_cur = base;
                } else {
                    q4_hvx_vec_scale_copy_f32_v81(p->sc_scratch[0], base, p->epi_mul, p->ng_pass * 64u);
                    sc_cur = p->sc_scratch[0];
                }
            }
            p->hmx_args[cur].ki = ki;
            int hrc = q4_img_session_hmx_submit(p->sess, img_crouton_v2_hmx_cb, (void *)&p->hmx_args[cur]);
            if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(p->sess);
            if (hrc != Q4_OK) { p->hmx_err = hrc; break; }

            if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
                cv2_epi_chained_rows(p, b, cur, sc_cur, ki, 0u, 1u);
            } else {
                cv2_epi_g64_rows(p, b, cur, sc_cur, 0u, 1u);
            }
            b = b_n; ki = ki_n;
        }
        return;
    }

    /* Multi-worker overlapped pipeline: uDMA(st+1) || HMX(st) || HVX_Epi(st-1)! */
    if (wid == 0u && p->use_udma) (void)q4_dma_wait_all(p->dma);
    if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
    if (is_w4) {
        cv2_w4_prep_groups(p, 0u, 0u, 0u, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
    }

    uint32_t b = 0u, ki = 0u;
    uint32_t b_p = 0u, ki_p = 0u;
    uint32_t sc_cur_idx = 0u, sc_next_idx = 1u;
    const float *sc_prev_ptr = NULL;

    for (uint32_t st = 0u; st < total; st++) {
        const uint32_t cur = st & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint32_t b_n = b, ki_n = ki + 1u;
        if (ki_n == n_kt) { ki_n = 0u; b_n++; }

        const float *sc_cur_ptr = NULL;
        if (is_w4) {
            sc_cur_ptr = p->sc_scratch[sc_cur_idx];
        } else if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
            const uint32_t unit = b * p->n_k_chunks + (p->k_pass / p->kt_arr[0] + ki);
            sc_cur_ptr = (p->epi_mul == 1.0f) ? (p->sc_eff_ddr + (size_t)unit * 64u)
                                              : p->sc_scratch[sc_cur_idx];
        } else {
            const uint32_t u0 = b * p->n_k_chunks + p->g_base;
            sc_cur_ptr = (p->epi_mul == 1.0f) ? (p->sc_eff_ddr + (size_t)u0 * 64u)
                                              : p->sc_scratch[sc_cur_idx];
        }

        int sub_rc = Q4_OK;
        if (wid == 0u) {
            if (!is_w4 && p->epi_mul != 1.0f) {
                if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
                    (void)cv2_get_sc_chained(p, b, ki, sc_cur_idx);
                } else {
                    const uint32_t u0 = b * p->n_k_chunks + p->g_base;
                    q4_hvx_vec_scale_copy_f32_v81(p->sc_scratch[sc_cur_idx],
                                                  p->sc_eff_ddr + (size_t)u0 * 64u,
                                                  p->epi_mul, p->ng_pass * 64u);
                }
            }
            if (st + 1u < total) {
                int drc = cv2_dma_kick_unit(p, nxt, b_n, ki_n);
                if (drc != Q4_OK) __atomic_store_n(&p->hmx_err, drc, __ATOMIC_RELEASE);
            }
            p->hmx_args[cur].ki = ki;
            sub_rc = q4_img_session_hmx_submit(p->sess, img_crouton_v2_hmx_cb, (void *)&p->hmx_args[cur]);
        }

        if (st > 0u) {
            if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
                cv2_epi_chained_rows(p, b_p, nxt, sc_prev_ptr, ki_p, wid, nw);
            } else {
                cv2_epi_g64_rows(p, b_p, nxt, sc_prev_ptr, wid, nw);
            }
        }

        if (wid == 0u) {
            int wrc = (sub_rc == Q4_OK) ? q4_img_session_hmx_wait(p->sess) : sub_rc;
            if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
            if (p->use_udma && st + 1u < total) (void)q4_dma_wait_all(p->dma);
        }
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        if (is_w4 && st + 1u < total) {
            cv2_w4_prep_groups(p, b_n, nxt, sc_next_idx, wid, nw);
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        }

        sc_prev_ptr = sc_cur_ptr;
        b_p = b; ki_p = ki;
        b = b_n; ki = ki_n;
        sc_cur_idx  = sc_next_idx;
        sc_next_idx = (sc_next_idx == 2u) ? 0u : (sc_next_idx + 1u);
    }

    if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) == Q4_OK && total > 0u) {
        if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
            cv2_epi_chained_rows(p, b_p, (total - 1u) & 1u, sc_prev_ptr, ki_p, wid, nw);
        } else {
            cv2_epi_g64_rows(p, b_p, (total - 1u) & 1u, sc_prev_ptr, wid, nw);
        }
    }
}

/* Fused SVD low-rank branch Y += epi_mul * ((X @ B^T) @ A^T) for W4_G64_CROT+SVD */
static int cv2_apply_svd_branch(const q4_hmx_cv2_hdr_t *h, const uint8_t *blob_ddr,
                                const float *X, float *Y, uint32_t M, uint32_t y_stride,
                                float epi_mul) {
    if (h->svd_rank == 0u) return Q4_OK;
    const uint32_t r = h->svd_rank;
    const uint32_t N = h->n_rows;
    const uint32_t K = h->k_cols;
    float *Z = (float *)cv2_alloc_aligned(128u, (size_t)M * r * sizeof(float));
    if (!Z) return Q4_ERR_INTERNAL;

    const uint16_t *b_ptr = (const uint16_t *)(blob_ddr + h->svd_b_off);
    const uint16_t *a_ptr = (const uint16_t *)(blob_ddr + h->svd_a_off);
    for (uint32_t m = 0u; m < M; m++) {
        const float *xm = X + (size_t)m * K;
        for (uint32_t j = 0u; j < r; j++) {
            float acc = 0.0f;
            const uint16_t *bj = b_ptr + (size_t)j * K;
            for (uint32_t k = 0u; k < K; k++) {
                acc += xm[k] * cv2_read_svd_elem(&bj[k], h->svd_qtype);
            }
            Z[(size_t)m * r + j] = acc * epi_mul;
        }
    }
    for (uint32_t m = 0u; m < M; m++) {
        const float *zm = Z + (size_t)m * r;
        float       *ym = Y + (size_t)m * y_stride;
        for (uint32_t n = 0u; n < N; n++) {
            const uint16_t *an = a_ptr + (size_t)n * r;
            float acc = 0.0f;
            for (uint32_t j = 0u; j < r; j++) {
                acc += zm[j] * cv2_read_svd_elem(&an[j], h->svd_qtype);
            }
            ym[n] += acc;
        }
    }
    free(Z);
    return Q4_OK;
}

static int cv2_read_hdr_safe(q4_img_session_t *sess, uint64_t va64, int is_va40,
                             q4_hmx_cv2_hdr_t *out_hdr) {
    if (!is_va40) {
        memcpy(out_hdr, (const void *)(uintptr_t)va64, sizeof(*out_hdr));
        return Q4_OK;
    }
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_img_session_dma(sess);
    if (!vtcm || !vtcm->overlay_base || !dma || !dma->udma_enabled) return Q4_ERR_DMA_FAULT;
    int rc = q4_dma_copy_async_1d_va64(dma, 0u, vtcm->overlay_base, va64, Q4_HMX_CV2_HDR_BYTES, 1);
    if (rc != Q4_OK) return rc;
    (void)q4_dma_wait_all(dma);
    /* NG-HW-VTCM-SCALAR: 128B HVX copy from VTCM -> DDR before scalar header reads! */
    q4_hvx_copy_vecs_v81(out_hdr, vtcm->overlay_base, 1u);
    return Q4_OK;
}

static int cv2_stage_sidecar_va40(q4_img_session_t *sess, uint64_t src_va64,
                                  void *dst_ddr, uint32_t bytes) {
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_img_session_dma(sess);
    if (!vtcm || !vtcm->overlay_base || !dma || !dma->udma_enabled) return Q4_ERR_DMA_FAULT;
    const uint32_t chunk_cap = (vtcm->overlay_bytes >= 65536u) ? 65536u : (uint32_t)(vtcm->overlay_bytes & ~127u);
    if (chunk_cap < 128u) return Q4_ERR_OOM_VTCM;
    uint32_t done = 0u;
    while (done < bytes) {
        uint32_t n = bytes - done;
        if (n > chunk_cap) n = chunk_cap;
        uint32_t n_al = (n + 127u) & ~127u;
        int rc = q4_dma_copy_async_1d_va64(dma, 0u, vtcm->overlay_base, src_va64 + done, n_al, 1);
        if (rc != Q4_OK) return rc;
        (void)q4_dma_wait_all(dma);
        q4_hvx_copy_vecs_v81((uint8_t *)dst_ddr + done, vtcm->overlay_base, n_al >> 7);
        done += n;
    }
    return Q4_OK;
}

#endif /* __hexagon__ */

/* =========================================================================
 * 4. Public Entry Point: q4_img_crouton_v2_gemm_run()
 * ========================================================================= */

int q4_img_crouton_v2_gemm_run(q4_img_session_t *sess,
                               const q4_img_cv2_gemm_params_t *p,
                               q4_img_cv2_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!p || p->blob_va64 == 0ULL || (p->blob_va64 & 127ULL) != 0ULL ||
        p->blob_bytes < Q4_HMX_CV2_HDR_BYTES ||
        p->x_va == 0ULL || p->y_va == 0ULL || p->m_tokens == 0u) {
        return Q4_ERR_INVALID_ARG;
    }

    q4_hmx_cv2_hdr_t *hdr = (q4_hmx_cv2_hdr_t *)cv2_alloc_aligned(128u, sizeof(*hdr));
    if (!hdr) return Q4_ERR_INTERNAL;

#ifdef __hexagon__
    int hrc = cv2_read_hdr_safe(sess, p->blob_va64, (int)(p->is_va40 != 0u), hdr);
    if (hrc != Q4_OK) { free(hdr); return hrc; }
#else
    if (p->is_va40) { free(hdr); return Q4_ERR_DMA_FAULT; }
    memcpy(hdr, (const void *)(uintptr_t)p->blob_va64, sizeof(*hdr));
#endif

    if (q4_hmx_cv2_validate_hdr(hdr, p->blob_bytes) != 0) {
        free(hdr);
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t M        = p->m_tokens;
    const uint32_t N        = hdr->n_rows;
    const uint32_t y_stride = (p->y_stride != 0u) ? p->y_stride : N;
    if (y_stride < N) { free(hdr); return Q4_ERR_INVALID_ARG; }

    const float *X        = (const float *)(uintptr_t)p->x_va;
    float       *Y        = (float       *)(uintptr_t)p->y_va;
    const float *bias_ddr = (p->bias_ddr_va64 != 0ULL)
                          ? (const float *)(uintptr_t)p->bias_ddr_va64 : NULL;
    const int    accum    = ((p->op_flags & Q4_IMG_OP_FLAG_ACCUM_Y) != 0u) ? 1 : 0;
    const float  epi_mul  = (p->epilogue_mul != 0.0f) ? p->epilogue_mul : 1.0f;

    if ((p->op_flags & Q4_IMG_OP_FLAG_REF_C) != 0u) {
        if (p->is_va40) { free(hdr); return Q4_ERR_DMA_FAULT; }
        int rc = cv2_gemm_ref_c(hdr, (const uint8_t *)(uintptr_t)p->blob_va64,
                                X, Y, bias_ddr, M, y_stride, accum, epi_mul);
        free(hdr);
        return rc;
    }

#ifndef __hexagon__
    (void)sess;
    int rc = cv2_gemm_ref_c(hdr, (const uint8_t *)(uintptr_t)p->blob_va64,
                            X, Y, bias_ddr, M, y_stride, accum, epi_mul);
    free(hdr);
    return rc;
#else
    const uint32_t K        = hdr->k_cols;
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_img_session_dma(sess);
    if (!vtcm || !vtcm->overlay_base || !q4_img_session_hmx_available(sess)) {
        free(hdr);
        return Q4_ERR_HMX_LOCK;
    }
    const int use_udma = (dma && dma->udma_enabled) ? 1 : 0;
    if (p->is_va40 && !use_udma) { free(hdr); return Q4_ERR_DMA_FAULT; }

    /* Require precomputed bias_hilo + sc_eff for S8 modes, compact meta for W4 mode */
    if (hdr->fmt == (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT) {
        if ((hdr->flags & Q4_HMX_CV2_FLAG_HAS_W4_COMPACT) == 0u) {
            free(hdr);
            return Q4_ERR_INVALID_ARG;
        }
    } else {
        if ((hdr->flags & (Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF)) !=
            (Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF)) {
            free(hdr);
            return Q4_ERR_INVALID_ARG;
        }
    }

    q4_img_cv2_vtcm_layout_t *vlay =
        (q4_img_cv2_vtcm_layout_t *)cv2_alloc_aligned(64u, sizeof(*vlay));
    if (!vlay) { free(hdr); return Q4_ERR_INTERNAL; }

    if (!q4_img_cv2_select_plan(vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                                hdr->fmt, M, K, hdr->k_tile)) {
        free(vlay);
        free(hdr);
        return Q4_ERR_OOM_VTCM;
    }

    const int      is_g64   = (hdr->fmt != (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED) ? 1 : 0;
    const int      is_w4    = (hdr->fmt == (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT) ? 1 : 0;
    const uint32_t kt_max   = vlay->k_tile;
    const uint32_t nm64_max = vlay->n_m64_slots;
    const uint32_t nkt_max  = vlay->n_k_tiles;
    const uint32_t ng_max   = is_g64 ? (kt_max >> 6) : 1u;

    /* Stage small sidecar scales (and optional SVD factors) into DDR if va40 */
    uint8_t *sidecar_alloc = NULL;
    const uint8_t *sidecar_ptr = NULL;
    if (p->is_va40) {
        sidecar_alloc = (uint8_t *)cv2_alloc_aligned(128u, hdr->sceff_bytes);
        if (!sidecar_alloc) { free(vlay); free(hdr); return Q4_ERR_INTERNAL; }
        int sc_rc = cv2_stage_sidecar_va40(sess, p->blob_va64 + hdr->sceff_off,
                                           sidecar_alloc, hdr->sceff_bytes);
        if (sc_rc != Q4_OK) { free(sidecar_alloc); free(vlay); free(hdr); return sc_rc; }
        sidecar_ptr = sidecar_alloc;
    } else {
        sidecar_ptr = (const uint8_t *)(uintptr_t)(p->blob_va64 + hdr->sceff_off);
    }

    float *sx_all = (float *)cv2_alloc_aligned(128u, (size_t)nkt_max * nm64_max * 64u * ng_max * sizeof(float));
    float *sc_scr = (float *)cv2_alloc_aligned(128u, (size_t)3u * ng_max * 64u * sizeof(float));
    float *y_acc  = (!is_g64 && nkt_max > 1u)
                  ? (float *)cv2_alloc_aligned(128u, (size_t)nm64_max * 64u * 64u * sizeof(float))
                  : NULL;
    cv2_act_job_t *apj  = (cv2_act_job_t *)cv2_alloc_aligned(128u, sizeof(*apj));
    cv2_pipe_t    *pipe = (cv2_pipe_t    *)cv2_alloc_aligned(64u, sizeof(*pipe));
    if (!sx_all || !sc_scr || !apj || !pipe || (!is_g64 && nkt_max > 1u && !y_acc)) {
        free(pipe); free(apj); free(y_acc); free(sc_scr); free(sx_all);
        free(sidecar_alloc); free(vlay); free(hdr);
        return Q4_ERR_INTERNAL;
    }

    const uint32_t k_pass_span = nkt_max * kt_max;
    const int      use_fwht    = ((hdr->flags & Q4_HMX_CV2_FLAG_FWHT64) != 0u) ? 1 : 0;
    uint32_t       total_dmas  = 0u;
    int            rc          = Q4_OK;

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
            const int is_last_kp = (k_pass + k_pass_span >= K) ? 1 : 0;

            /* 1. Pack activations ONCE into VTCM act_crot (shared across all N/64 blocks!) */
            memset(apj, 0, sizeof(*apj));
            apj->sess          = sess;
            apj->X             = X;
            apj->sx_all        = sx_all;
            apj->sx_row_stride = is_g64 ? (kt_arr[0] >> 6) : 1u;
            apj->m_base        = m_base;
            apj->n_m64         = n_m64;
            apj->k_cols        = K;
            apj->n_kt_pass     = n_kt_pass;
            apj->is_g64        = is_g64;
            apj->use_fwht      = use_fwht;
            apj->fwht_seed     = hdr->fwht_seed;
            if (use_fwht && hdr->fwht_seed != 0u) cv2_build_fwht_masks(hdr->fwht_seed, apj->fwht_sign_masks);
            for (uint32_t mi = 0u; mi < n_m64; mi++) apj->mb[mi] = mb[mi];
            for (uint32_t ki = 0u; ki < n_kt_pass; ki++) {
                apj->k0_arr[ki] = k0_arr[ki];
                apj->kt_arr[ki] = kt_arr[ki];
                for (uint32_t mi = 0u; mi < n_m64; mi++) {
                    apj->act_crot[ki * n_m64 + mi] =
                        vtcm->overlay_base + vlay->off_act[ki * nm64_max + mi];
                }
            }
            q4_img_pool_dispatch(sess, cv2_act_pack_worker, apj);

            /* 2. Direct uDMA -> wgt_crot + HMX + HVX Epilogue pipeline (0 weight-pack!) */
            memset(pipe, 0, sizeof(*pipe));
            pipe->sess           = sess;
            pipe->dma            = dma;
            pipe->blob_va64      = p->blob_va64;
            pipe->fmt            = hdr->fmt;
            pipe->wgt_off        = hdr->wgt_off;
            pipe->bias_off       = hdr->bias_off;
            pipe->sceff_off      = hdr->sceff_off;
            pipe->blk_wgt_stride = hdr->blk_wgt_stride;
            pipe->is_va40        = (int)(p->is_va40 != 0u);
            pipe->use_udma       = use_udma;
            for (uint32_t ki = 0u; ki < n_kt_pass; ki++) {
                pipe->k0_arr[ki] = k0_arr[ki];
                pipe->kt_arr[ki] = kt_arr[ki];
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
            if (is_w4) {
                pipe->w4_raw[0]  = vtcm->overlay_base + vlay->off_w4_raw[0];
                pipe->w4_raw[1]  = vtcm->overlay_base + vlay->off_w4_raw[1];
                pipe->w4_meta_ddr = sidecar_ptr;
            } else {
                pipe->sc_eff_ddr = (float *)(uintptr_t)sidecar_ptr;
            }
            pipe->sx_all         = sx_all;
            pipe->sc_scratch[0]  = sc_scr + (size_t)0u * ng_max * 64u;
            pipe->sc_scratch[1]  = sc_scr + (size_t)1u * ng_max * 64u;
            pipe->sc_scratch[2]  = sc_scr + (size_t)2u * ng_max * 64u;
            pipe->Y_mbase        = Y + (size_t)m_base * y_stride;
            pipe->y_acc_blk      = (!is_g64 && n_kt_pass > 1u) ? y_acc : NULL;
            pipe->bias_ddr       = bias_ddr;
            pipe->is_last_k_pass = is_last_kp;
            pipe->k_pass         = k_pass;
            pipe->n_k_chunks     = hdr->n_k_chunks;
            pipe->y_stride       = y_stride;
            pipe->n_kt_pass      = n_kt_pass;
            pipe->g_base         = k_pass >> 6;
            pipe->ng_pass        = kt_arr[0] >> 6;
            pipe->n_blk64        = hdr->n_blk64;
            pipe->n_m64          = n_m64;
            for (uint32_t mi = 0u; mi < n_m64; mi++) pipe->mb[mi] = mb[mi];
            pipe->orig_accum     = (uint32_t)accum;
            pipe->inv_sh         = cv2_exp2_neg_bias(hdr->scale_exp_bias);
            pipe->epi_mul        = epi_mul;
            pipe->hmx_err        = Q4_OK;
            pipe->hmx_args[0].p     = pipe;
            pipe->hmx_args[0].hslot = 0u;
            pipe->hmx_args[1].p     = pipe;
            pipe->hmx_args[1].hslot = 1u;
            q4_submk_barrier_init(&pipe->bar);

            /* Kick initial direct uDMA straight into wgt_crot[0] + bias_buf[0]! */
            rc = cv2_dma_kick_unit(pipe, 0u, 0u, 0u);
            if (rc != Q4_OK) break;

            q4_img_pool_dispatch(sess, cv2_pipe_worker, pipe);
            if (use_udma) (void)q4_dma_wait_all(dma);
            total_dmas += pipe->dma_transfers;
            if (pipe->hmx_err != Q4_OK) rc = pipe->hmx_err;
        }
    }

    /* Optional fused SVDQuant low-rank residual add: Y += epi_mul * ((X @ B^T) @ A^T) */
    if (rc == Q4_OK && hdr->svd_rank > 0u) {
        if (!p->is_va40) {
            rc = cv2_apply_svd_branch(hdr, (const uint8_t *)(uintptr_t)p->blob_va64,
                                      X, Y, M, y_stride, epi_mul);
        } else {
            const uint32_t a_b = (uint32_t)((uint64_t)N * hdr->svd_rank * 2ULL);
            const uint32_t b_b = (uint32_t)((uint64_t)hdr->svd_rank * K * 2ULL);
            uint8_t *svd_tmp = (uint8_t *)cv2_alloc_aligned(128u, (size_t)a_b + (size_t)b_b + 128u);
            if (!svd_tmp) {
                rc = Q4_ERR_INTERNAL;
            } else {
                q4_hmx_cv2_hdr_t h_svd = *hdr;
                h_svd.svd_a_off = 0u;
                h_svd.svd_b_off = (a_b + 127u) & ~127u;
                rc = cv2_stage_sidecar_va40(sess, p->blob_va64 + hdr->svd_a_off, svd_tmp, a_b);
                if (rc == Q4_OK) {
                    rc = cv2_stage_sidecar_va40(sess, p->blob_va64 + hdr->svd_b_off,
                                                svd_tmp + h_svd.svd_b_off, b_b);
                }
                if (rc == Q4_OK) {
                    rc = cv2_apply_svd_branch(&h_svd, svd_tmp, X, Y, M, y_stride, epi_mul);
                }
                free(svd_tmp);
            }
        }
    }

    if (out_stats && rc == Q4_OK) {
        out_stats->m_tile_rows     = nm64_max * 64u;
        out_stats->k_tile_cols     = kt_max;
        out_stats->vbuf_bytes      = is_w4 ? (uint32_t)(2u * vlay->w4_raw_slot_bytes) : 0u;
        out_stats->vtcm_used_bytes = (uint32_t)vlay->total_bytes;
        out_stats->dma_transfers   = total_dmas;
        out_stats->used_direct_dma = (uint32_t)(vlay->zero_vbuf && use_udma);
    }

    free(pipe);
    free(apj);
    free(y_acc);
    free(sc_scr);
    free(sx_all);
    free(sidecar_alloc);
    free(vlay);
    free(hdr);
    return rc;
#endif /* __hexagon__ */
}
