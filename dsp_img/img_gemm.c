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
extern void *memalign(size_t alignment, size_t size);
#endif

static void *img_alloc_aligned(size_t align, size_t bytes) {
    if (bytes == 0u) bytes = align;
    size_t sz = (bytes + align - 1u) & ~(align - 1u);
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

int q4_img_gemm_plan_vtcm_svd(q4_img_gemm_vtcm_layout_t *L,
                              uintptr_t base_va, size_t budget_bytes,
                              uint32_t k_tile, uint32_t n_m_slots,
                              int is_bf16_hf, size_t raw_slot_bytes, int want_udma,
                              uint32_t svd_rank) {
    const uint32_t kt_align_mask = is_bf16_hf ? 31u : 63u;
    if (!L || k_tile == 0u || (k_tile & kt_align_mask) != 0u ||
        n_m_slots == 0u || n_m_slots > 2u) {
        if (L) memset(L, 0, sizeof(*L));
        return 0;
    }
    if (svd_rank != 0u && svd_rank != 32u && svd_rank != 64u && svd_rank != 128u) {
        memset(L, 0, sizeof(*L));
        return 0;
    }
    if (is_bf16_hf && k_tile > 1024u) {
        /* SM8850 HMX wgt_ctrl 16-bit limit: <= 1024 FP16 per HMX call */
        memset(L, 0, sizeof(*L));
        return 0;
    }

    q4_img_gemm_vtcm_layout_t t;
    memset(&t, 0, sizeof(t));
    const size_t guard = Q4_IMG_VTCM_HMX_GUARD_BYTES;
    const uint32_t ng = k_tile >> 6;

    t.n_m_slots = n_m_slots;
    t.k_tile    = k_tile;
    if (is_bf16_hf) {
        /* Pad odd-32 k_tile (e.g. WanVAE K=864, 96) to mult-64 for 2-croton packers;
         * HMX still executes exact k_tile (multiple of 32) without reading pad croton! */
        const uint32_t kt_pad64 = (k_tile + 63u) & ~63u;
        t.act_slot_bytes  = (size_t)kt_pad64 * 64u;
        t.wgt_slot_bytes  = (size_t)kt_pad64 * 128u;
        t.out_slot_bytes  = (size_t)n_m_slots * 4096u;
        t.bias_slot_bytes = 2048u;
    } else {
        t.act_slot_bytes  = (size_t)k_tile * 64u;
        t.wgt_slot_bytes  = (size_t)ng * 4096u;
        t.out_slot_bytes  = (size_t)n_m_slots * (size_t)ng * 4096u;
        t.bias_slot_bytes = ((size_t)ng * 512u + 2047u) & ~(size_t)2047u;
    }

    size_t off = 0u;
    for (uint32_t i = 0u; i < n_m_slots; i++) {
        off = q4_img_vtcm_sec_off(off, t.act_slot_bytes, 4096u, guard, base_va);
        t.off_act[i] = off;
        off += t.act_slot_bytes;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        off = q4_img_vtcm_sec_off(off, t.wgt_slot_bytes, 4096u, guard, base_va);
        t.off_wgt[i] = off;
        off += t.wgt_slot_bytes;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        off = q4_img_vtcm_sec_off(off, t.out_slot_bytes, 2048u, guard, base_va);
        t.off_out[i] = off;
        off += t.out_slot_bytes;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        off = q4_img_vtcm_sec_off(off, t.bias_slot_bytes, 2048u, guard, base_va);
        t.off_bias[i] = off;
        off += t.bias_slot_bytes;
    }

    if (svd_rank > 0u) {
        const uint32_t r_pad64 = (svd_rank + 63u) & ~63u;
        t.has_svd       = 1;
        t.svd_z_bytes   = (size_t)r_pad64 * 64u;      /* 32 x r_pad64 FP16 crotons (<= 8 KiB) */
        t.svd_a_bytes   = (size_t)svd_rank * 128u;    /* 64 x r FP16 crotons (<= 16 KiB) */
        t.svd_out_bytes = (size_t)n_m_slots * 4096u;  /* n_m x 32 x 64 FP16 (<= 8 KiB) */
        for (uint32_t i = 0u; i < n_m_slots; i++) {
            off = q4_img_vtcm_sec_off(off, t.svd_z_bytes, 4096u, guard, base_va);
            t.off_svd_z[i] = off;
            off += t.svd_z_bytes;
        }
        for (uint32_t i = 0u; i < 2u; i++) {
            off = q4_img_vtcm_sec_off(off, t.svd_a_bytes, 4096u, guard, base_va);
            t.off_svd_a[i] = off;
            off += t.svd_a_bytes;
        }
        for (uint32_t i = 0u; i < 2u; i++) {
            off = q4_img_vtcm_sec_off(off, t.svd_out_bytes, 2048u, guard, base_va);
            t.off_svd_out[i] = off;
            off += t.svd_out_bytes;
        }
        off = q4_img_vtcm_sec_off(off, 2048u, 2048u, guard, base_va);
        t.off_svd_bias = off;
        off += 2048u;
    }

    /* Include trailing guard reservation inside budget check so the final HMX
     * section never runs within 8 KiB of the end of the VTCM allocation. */
    t.hmx_end = off + guard;
    if (t.hmx_end > budget_bytes) {
        memset(L, 0, sizeof(*L));
        return 0;
    }

    t.total_bytes = t.hmx_end;
    if (want_udma && raw_slot_bytes > 0u) {
        size_t r_al = (raw_slot_bytes + 127u) & ~(size_t)127u;
        size_t voff = q4_img_vtcm_align_va(t.hmx_end, 128u, base_va);
        if (voff + 2u * r_al <= budget_bytes) {
            t.off_vbuf[0]     = voff;
            t.off_vbuf[1]     = voff + r_al;
            t.vbuf_slot_bytes = r_al;
            t.total_bytes     = voff + 2u * r_al;
            t.use_udma        = 1;
        }
    }

    t.valid = 1;
    *L = t;
    return 1;
}

int q4_img_gemm_plan_vtcm(q4_img_gemm_vtcm_layout_t *L,
                          uintptr_t base_va, size_t budget_bytes,
                          uint32_t k_tile, uint32_t n_m_slots,
                          int is_bf16_hf, size_t raw_slot_bytes, int want_udma) {
    return q4_img_gemm_plan_vtcm_svd(L, base_va, budget_bytes, k_tile, n_m_slots,
                                     is_bf16_hf, raw_slot_bytes, want_udma, 0u);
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
    float        signs[64];
} img_fwht_job_t;

static void img_fwht_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_fwht_job_t *j = (const img_fwht_job_t *)arg;
    for (uint32_t m = wid; m < j->M; m += nw) {
        float *dst = j->x_rot + (size_t)m * j->K;
        memcpy(dst, j->x_in + (size_t)m * j->K, (size_t)j->K * sizeof(float));
        if (j->seed != 0u) {
            for (uint32_t b = 0u; b < j->K; b += 64u) {
                float *p = dst + b;
                for (uint32_t i = 0u; i < 64u; i++) p[i] *= j->signs[i];
            }
        }
#ifdef __hexagon__
        if (!j->use_ref && (j->K & 63u) == 0u && (((uintptr_t)dst) & 127u) == 0u) {
            q4_hvx_fwht64_f32_v81(dst, j->K >> 6);
            continue;
        }
#endif
        img_fwht64_row_ref(dst, j->K, 0u);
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
    uint32_t n  = i1 - i0;
#ifdef __hexagon__
    if (!j->use_ref && (n & 31u) == 0u) {
        q4_hvx_vec_scale_copy_f32_v81(j->x_out + i0, j->x_in + i0, j->alpha, n);
        return;
    }
#endif
    const float a = j->alpha;
    for (uint32_t i = i0; i < i1; i++) j->x_out[i] = j->x_in[i] * a;
}

typedef struct {
    q4_img_session_t *sess;
    const float      *X;
    const uint8_t    *W_ddr;
    const float      *fp8_scales;
    float            *Y;
    uint32_t          M;
    uint32_t          N_start;
    uint32_t          N_cnt;
    uint32_t          K;
    uint32_t          y_stride;
    uint16_t          qtype;
    uint32_t          scale_group;
    int8_t            scale_exp_bias;
    float             epilogue_mul;
    size_t            tbytes;
    int               accum;
    int               use_ref;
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
                    float s = sr[g] * inv_sh;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        w_row[g * 64u + i] = img_fp8_e4m3_to_f32(src[g * 64u + i]) * s;
                    }
                }
            } else {
                float s = j->fp8_scales[ri] * inv_sh;
                for (uint32_t k = 0u; k < K; k++) w_row[k] = img_fp8_e4m3_to_f32(src[k]) * s;
            }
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
            if (j->accum) j->Y[(size_t)m * j->y_stride + n] += dot;
            else          j->Y[(size_t)m * j->y_stride + n]  = dot;
        }
    }
    free(w_alloc);
}

static int img_gemm_rows_ref(q4_img_session_t *sess, const q4_img_weight_ref_t *w,
                             const float *X, float *Y, uint32_t M, uint32_t y_stride,
                             uint32_t row_start, uint32_t row_cnt, int accum, int use_ref,
                             float epilogue_mul) {
    if (row_cnt == 0u) return Q4_OK;
    const uint32_t K = w->k_cols;
    const uint32_t N = w->n_rows;
    size_t tbytes = 0u;
    size_t row_bytes = 0u;
    uint64_t byte_off = 0ULL;
    size_t need_bytes = 0u;
    uint64_t sc_off = 0ULL;
    size_t sc_bytes = 0u;

    if (w->qtype == Q4_QT_F32) {
        row_bytes  = (size_t)K * 4u;
        byte_off   = (uint64_t)row_start * row_bytes;
        need_bytes = (size_t)row_cnt * row_bytes;
    } else if (w->qtype == Q4_QT_BF16) {
        row_bytes  = (size_t)K * 2u;
        byte_off   = (uint64_t)row_start * row_bytes;
        need_bytes = (size_t)row_cnt * row_bytes;
    } else if (w->qtype == Q4_IMG_QT_FP8_E4M3) {
        if (w->scale_group != 0u && (w->scale_group != 64u || (K & 63u) != 0u)) {
            return Q4_ERR_INVALID_ARG;
        }
        row_bytes  = (size_t)K;
        byte_off   = (uint64_t)row_start * row_bytes;
        need_bytes = (size_t)row_cnt * row_bytes;
        uint64_t base_sc = ((uint64_t)N * (uint64_t)K + 127ULL) & ~127ULL;
        uint32_t s_per_row = (w->scale_group == 64u) ? (K >> 6) : 1u;
        sc_off   = base_sc + (uint64_t)row_start * (uint64_t)s_per_row * 4ULL;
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
            rc = img_read_va40_to_ddr(sess, w->base_va64 + sc_off, sc_alloc, sc_bytes);
            if (rc != Q4_OK) { free(sc_alloc); free(w_alloc); return rc; }
            sc_ptr = sc_alloc;
        }
    } else {
        w_ptr = (const uint8_t *)(uintptr_t)(w->base_va64 + byte_off);
        if (sc_bytes > 0u) sc_ptr = (const float *)(uintptr_t)(w->base_va64 + sc_off);
    }

    img_gemm_ref_job_t j;
    j.sess           = sess;
    j.X              = X;
    j.W_ddr          = w_ptr;
    j.fp8_scales     = sc_ptr;
    j.Y              = Y;
    j.M              = M;
    j.N_start        = row_start;
    j.N_cnt          = row_cnt;
    j.K              = K;
    j.y_stride       = y_stride;
    j.qtype          = w->qtype;
    j.scale_group    = w->scale_group;
    j.scale_exp_bias = w->scale_exp_bias;
    j.epilogue_mul   = epilogue_mul;
    j.tbytes         = tbytes;
    j.accum          = accum;
    j.use_ref        = use_ref;
    q4_img_pool_dispatch(sess, img_gemm_ref_worker, &j);
    free(sc_alloc);
    free(w_alloc);
    return Q4_OK;
}

/* Exact FP32 SVD low-rank branch for REF_C and N % 64 tail rows:
 * Y[0..M-1, row_start..row_start+row_cnt-1] += epilogue_mul * (X @ B^T) @ A_rows^T */
static int img_svd_add_rows_ref(const float *X, const uint16_t *A, const uint16_t *B,
                                float *Y, uint32_t M, uint32_t K, uint32_t y_stride,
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
            Y[(size_t)m * y_stride + n] += acc;
        }
    }
    free(a_row); free(b_row); free(Z);
    return Q4_OK;
}

/* Optional FP32 bias addition Y[m, 0..N-1] += bias[0..N-1] */
typedef struct {
    float       *Y;
    const float *bias;
    uint32_t     M;
    uint32_t     N;
    uint32_t     y_stride;
    int          use_ref;
} img_bias_add_job_t;

static void img_bias_add_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_bias_add_job_t *j = (const img_bias_add_job_t *)arg;
    for (uint32_t m = wid; m < j->M; m += nw) {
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
    const uint8_t  *act_crot[2];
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
    uint8_t          *act_crot[2];
    uint8_t          *wgt_crot[2];
    uint8_t          *out_crot[2];
    uint32_t         *bias_buf[2];
    float            *sc_w_eff[3];     /* L1D/L2 DDR [3][ng_tile * 64] (0 scalar VTCM!) */
    float            *sx_rows_base;    /* L1D/L2 DDR [n_m][32][ng_tile] */
    float            *Y_mbase;
    /* Optional fused SVDQuant low-rank branch (active on final k0 tile; 0 extra DDR trips!) */
    int               svd_active;
    uint32_t          svd_rank;
    uint16_t          svd_qtype;
    float             svd_epilogue_mul;
    const uint16_t   *svd_a_ddr;       /* A [N, r] row-major (F16 or BF16) */
    uint8_t          *svd_z_crot[2];   /* resident VTCM Z=X@B^T crotons */
    uint8_t          *svd_a_crot[2];   /* ping-pong VTCM A crotons */
    uint8_t          *svd_out_crot[2]; /* ping-pong VTCM Z@A^T output crotons */
    const uint32_t   *svd_bias_id;     /* VTCM 256B FP16 identity bias */
    size_t            svd_a_half_bytes;/* 32 * r * 2 */
    const float      *svd_sz_rows[2];  /* DDR [2][32] row scales of Z */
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
    uint32_t          n_m;             /* 1 or 2 */
    uint32_t          mb[2];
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

typedef struct {
    const float *X;
    uint16_t    *tmp_a_rm;
    float       *sx_rows;
    uint32_t     m0;
    uint32_t     mb;
    uint32_t     k_cols;
    uint32_t     k0;
    uint32_t     k_tile;
    uint32_t     ng_tile;
} img_w8a16_act_job_t;

static void img_w8a16_act_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_w8a16_act_job_t *j = (const img_w8a16_act_job_t *)arg;
    for (uint32_t r = wid; r < 32u; r += nw) {
        uint16_t *dst = j->tmp_a_rm + (size_t)r * j->k_tile;
        float    *sxr = j->sx_rows  + (size_t)r * j->ng_tile;
        const float *src = (r < j->mb) ? (j->X + (size_t)(j->m0 + r) * j->k_cols + j->k0) : NULL;
        q4_hmx_quant_act_i8_row_v81(src, j->ng_tile, dst, sxr);
    }
}

typedef struct {
    const uint16_t *tmp_a_rm;
    uint8_t        *act_crot;
    uint32_t        k_tile;
} img_pack_row_job_t;

static void img_pack_row_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_pack_row_job_t *j = (const img_pack_row_job_t *)arg;
    const uint32_t rpw = (16u + nw - 1u) / nw;
    const uint32_t rp0 = wid * rpw;
    if (rp0 >= 16u) return;
    const uint32_t rp1 = (rp0 + rpw < 16u) ? (rp0 + rpw) : 16u;
    q4_hmx_pack_row_32xK_hf_pairs_v81(j->tmp_a_rm + (size_t)(rp0 * 2u) * j->k_tile,
                                      j->act_crot + (size_t)rp0 * 128u,
                                      j->k_tile, rp1 - rp0);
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
    float          *Y_n0    = p->Y_mbase + ((size_t)pair_idx << 6);

    uint16_t *svd_o_loc[2] = { NULL, NULL };
    const float *svd_sa = NULL;
    if (p->svd_active) {
        uint8_t *scr = q4_img_session_worker_scr(p->sess, wid);
        svd_sa = p->svd_sa_rows[sc_slot];
        for (uint32_t mi = 0u; mi < p->n_m; mi++) {
            svd_o_loc[mi] = (uint16_t *)(scr + (size_t)mi * 4096u);
            q4_hmx_unpack_out_32x64_hf_v81(p->svd_out_crot[hslot] + (size_t)mi * 4096u,
                                           svd_o_loc[mi], 64u);
        }
    }

    uint32_t rp_m[2] = { (p->mb[0] + 1u) >> 1, (p->n_m > 1u) ? ((p->mb[1] + 1u) >> 1) : 0u };
    uint32_t tot_rp  = rp_m[0] + rp_m[1];

    #pragma clang loop unroll(disable) vectorize(disable)
    for (uint32_t idx = wid; idx < tot_rp; idx += nw) {
        uint32_t mi = (idx >= rp_m[0]) ? 1u : 0u;
        uint32_t rp = (mi == 0u) ? idx : (idx - rp_m[0]);
        uint32_t mb = p->mb[mi];
        uint32_t ra = rp * 2u;
        uint32_t rb = ra + 1u;
        const float *sxm = p->sx_rows_base + (size_t)mi * sx_m_stride;
        const float *sxa = sxm + (size_t)ra * p->ng_tile;
        const float *sxb = (rb < mb) ? (sxm + (size_t)rb * p->ng_tile) : sxa;
        float *ym = Y_n0 + (size_t)(mi * 32u) * p->y_stride;
        float *ya = ym + (size_t)ra * p->y_stride;
        float *yb = (rb < mb) ? (ym + (size_t)rb * p->y_stride) : NULL;
        q4_hmx_epilogue_rowpair_f32_v81(out_m0 + (size_t)mi * out_m_stride_u16 + (size_t)rp * 64u,
                                        sc_w, sxa, sxb, ng_word, ya, yb);
        if (p->svd_active) {
            /* Fuse + (Z @ A^T) directly into L1D-hot FP32 output rows ya/yb (0 extra DDR trips!) */
            q4_hvx_f16_unscale_64_v81(ya, svd_o_loc[mi] + (size_t)ra * 64u,
                                      svd_sa, p->svd_sz_rows[mi][ra], 1u);
            if (yb) {
                q4_hvx_f16_unscale_64_v81(yb, svd_o_loc[mi] + (size_t)rb * 64u,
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

typedef struct {
    q4_img_session_t *sess;
    const float      *X;
    uint16_t         *tmp_a_rm;
    float            *sx_out;
    uint32_t          m0;
    uint32_t          mb;
    uint32_t          k_cols;
    uint32_t          k0;
    uint32_t          k_tile;
} img_bf16_act_job_t;

static void img_bf16_act_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_bf16_act_job_t *j = (const img_bf16_act_job_t *)arg;
    const uint32_t kt_pad64 = (j->k_tile + 63u) & ~63u;
    float *l1_row = (float *)q4_img_session_worker_scr(j->sess, wid);
    for (uint32_t r = wid; r < 32u; r += nw) {
        uint16_t *dst = j->tmp_a_rm + (size_t)r * kt_pad64;
        if (r < j->mb) {
            const float *src = j->X + (size_t)(j->m0 + r) * j->k_cols + j->k0;
            if (j->k_tile != kt_pad64 || (((uintptr_t)src) & 127u) != 0u) {
                memcpy(l1_row, src, (size_t)j->k_tile * sizeof(float));
                if (kt_pad64 > j->k_tile) {
                    memset(l1_row + j->k_tile, 0,
                           (size_t)(kt_pad64 - j->k_tile) * sizeof(float));
                }
                src = l1_row;
            }
            j->sx_out[r] = q4_hvx_f32_row_to_f16_scaled_v81(src, dst, kt_pad64);
        } else {
            memset(dst, 0, (size_t)kt_pad64 * sizeof(uint16_t));
            j->sx_out[r] = 0.0f;
        }
    }
}

/* Compute Z_tile = X_svd[m_base..+M_t-1, 0..K-1] @ B[0..r-1, 0..K-1]^T on HMX inside VTCM,
 * then pack Z_tile [n_m x 32 x r] into resident VTCM svd_z_crot[0..n_m-1] (<= 16 KiB!). */
static int img_svd_compute_z_hmx(q4_img_session_t *sess,
                                 const q4_img_gemm_vtcm_layout_t *vlay,
                                 uint8_t *vtcm_base,
                                 const float *X_svd, const uint16_t *B_ddr,
                                 uint32_t m_base, uint32_t n_m, const uint32_t mb[2],
                                 uint32_t K, uint32_t r, uint16_t svd_qtype,
                                 const uint32_t *bias_id_vtcm,
                                 uint16_t *tmp_a_rm, uint16_t *tmp_b_f16,
                                 uint16_t *tmp_o_svd, float *z_f32,
                                 float *sz_all) {
    const uint32_t r_pad64 = (r + 63u) & ~63u;
    uint32_t kb_max = 1024u;
    if (kb_max > vlay->k_tile) kb_max = vlay->k_tile;
    uint32_t wgt_cap_k = (uint32_t)(vlay->wgt_slot_bytes / 128u);
    if (kb_max > wgt_cap_k) kb_max = wgt_cap_k;
    kb_max &= ~63u;
    if (kb_max < 64u) return Q4_ERR_OOM_VTCM;

    float sx_b[2][32] __attribute__((aligned(128)));
    float sb_rows[64] __attribute__((aligned(128)));
    uint8_t *scr0 = q4_img_session_worker_scr(sess, 0u);
    float   *tmp_f32 = (float *)scr0;
    void    *kt_tmp  = (void *)(scr0 + 8192u);

    memset(z_f32, 0, (size_t)n_m * 32u * r_pad64 * sizeof(float));

    for (uint32_t k0 = 0u; k0 < K; k0 += kb_max) {
        uint32_t kb = (k0 + kb_max <= K) ? kb_max : (K - k0);
        for (uint32_t mi = 0u; mi < n_m; mi++) {
            img_bf16_act_job_t aj;
            aj.sess     = sess;
            aj.X        = X_svd;
            aj.tmp_a_rm = tmp_a_rm;
            aj.sx_out   = sx_b[mi];
            aj.m0       = m_base + mi * 32u;
            aj.mb       = mb[mi];
            aj.k_cols   = K;
            aj.k0       = k0;
            aj.k_tile   = kb;
            q4_img_pool_dispatch(sess, img_bf16_act_worker, &aj);

            img_pack_row_job_t pj;
            pj.tmp_a_rm = tmp_a_rm;
            pj.act_crot = vtcm_base + vlay->off_act[mi];
            pj.k_tile   = kb;
            q4_img_pool_dispatch(sess, img_pack_row_worker, &pj);
        }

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
            ha.act_crot[0]    = vtcm_base + vlay->off_act[0];
            ha.act_crot[1]    = (n_m > 1u) ? (vtcm_base + vlay->off_act[1]) : NULL;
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
                uint16_t *o_loc = tmp_o_svd + (size_t)mi * 32u * 64u;
                q4_hmx_unpack_out_32x64_hf_v81(vtcm_base + vlay->off_out[0] + (size_t)mi * 4096u,
                                               o_loc, 64u);
                for (uint32_t row = 0u; row < mb[mi]; row++) {
                    float *z_dst = z_f32 + (size_t)(mi * 32u + row) * r_pad64 + rb;
                    q4_hvx_f16_unscale_64_v81(z_dst, o_loc + (size_t)row * 64u,
                                              sb_rows, sx_b[mi][row], acc_f);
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
                              const float *X, const float *X_svd, float *Y,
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

    /* Choose largest 4 MiB TLB-safe VTCM layout (2048 -> 1024 -> 512 -> 256) */
    q4_img_gemm_vtcm_layout_t vlay;
    memset(&vlay, 0, sizeof(vlay));
    const uint32_t kt_cands[4] = { 2048u, 1024u, 512u, 256u };
    const uint32_t nm_cands[2] = { (M > 32u) ? 2u : 1u, 1u };
    int planned = 0;
    for (int nm_i = 0; nm_i < 2 && !planned; nm_i++) {
        uint32_t nm = nm_cands[nm_i];
        if (nm_i == 1 && nm == nm_cands[0]) continue;
        for (int ki = 0; ki < 4 && !planned; ki++) {
            uint32_t kt = kt_cands[ki];
            if (kt < min_kt) continue;
            if (kt > K) kt = K;
            if ((kt % min_kt) != 0u) continue;
            /* Size uDMA raw buffer to hold >= 1 pair (up to 4 pairs on 8 MiB VTCM) */
            size_t raw_slot = 0u;
            if (want_udma) {
                uint32_t max_p = (n_pairs < 4u) ? n_pairs : 4u;
                while (max_p > 1u && (size_t)max_p * pair_bytes > 1024u * 1024u) max_p--;
                raw_slot = (size_t)max_p * pair_bytes;
            }
            if (q4_img_gemm_plan_vtcm_svd(&vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                                          kt, nm, 0, raw_slot, want_udma,
                                          has_svd ? svd_rank : 0u)) {
                if (!w->is_va40 || vlay.use_udma) {
                    planned = 1;
                }
            }
        }
    }
    if (!planned) return Q4_ERR_OOM_VTCM;

    const uint32_t kt_max  = vlay.k_tile;
    const uint32_t nm_max  = vlay.n_m_slots;
    const uint32_t ng_max  = kt_max >> 6;
    const uint32_t chunk_p = vlay.use_udma ? (uint32_t)(vlay.vbuf_slot_bytes / pair_bytes) : n_pairs;
    if (vlay.use_udma && chunk_p == 0u) return Q4_ERR_OOM_VTCM;

    /* Allocate small 128B-aligned L1D/L2 DDR scratch (0 stack arrays!) */
    uint16_t *tmp_a_rm = (uint16_t *)img_alloc_aligned(128u, (size_t)32u * kt_max * sizeof(uint16_t));
    float    *sx_rows  = (float    *)img_alloc_aligned(128u, (size_t)nm_max * 32u * ng_max * sizeof(float));
    float    *sc_pool  = (float    *)img_alloc_aligned(128u, (size_t)3u * ng_max * 64u * sizeof(float));
    img_w8a16_pipe_t *pipe = (img_w8a16_pipe_t *)img_alloc_aligned(64u, sizeof(*pipe));

    uint16_t *tmp_b_f16 = NULL;
    uint16_t *tmp_o_svd = NULL;
    float    *z_f32     = NULL;
    float    *sz_all    = NULL;
    float    *sa_pool   = NULL;
    uint32_t *svd_bias_vtcm = NULL;
    if (has_svd) {
        const uint32_t r_pad64 = (svd_rank + 63u) & ~63u;
        uint32_t kb_alloc = (kt_max < 1024u) ? kt_max : 1024u;
        tmp_b_f16 = (uint16_t *)img_alloc_aligned(128u, (size_t)64u * kb_alloc * sizeof(uint16_t));
        tmp_o_svd = (uint16_t *)img_alloc_aligned(128u, (size_t)nm_max * 32u * 64u * sizeof(uint16_t));
        z_f32     = (float    *)img_alloc_aligned(128u, (size_t)nm_max * 32u * r_pad64 * sizeof(float));
        sz_all    = (float    *)img_alloc_aligned(128u, (size_t)nm_max * 32u * sizeof(float));
        sa_pool   = (float    *)img_alloc_aligned(128u, (size_t)3u * 64u * sizeof(float));
        /* Initialize 256B FP16 identity bias in DDR and HVX-copy to VTCM (0 scalar VTCM!) */
        uint32_t bias_id_ddr[64] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 32u; i++) bias_id_ddr[i] = 0x00003C00u;
        for (uint32_t i = 32u; i < 64u; i++) bias_id_ddr[i] = 0u;
        svd_bias_vtcm = (uint32_t *)(vtcm->overlay_base + vlay.off_svd_bias);
        q4_hvx_copy_vecs_v81(svd_bias_vtcm, bias_id_ddr, 2u);
    }

    if (!tmp_a_rm || !sx_rows || !sc_pool || !pipe ||
        (has_svd && (!tmp_b_f16 || !tmp_o_svd || !z_f32 || !sz_all || !sa_pool))) {
        free(sa_pool); free(sz_all); free(z_f32); free(tmp_o_svd); free(tmp_b_f16);
        free(tmp_a_rm); free(sx_rows); free(sc_pool); free(pipe);
        return Q4_ERR_INTERNAL;
    }

    int rc = Q4_OK;
    for (uint32_t m_base = 0u; m_base < M && rc == Q4_OK; m_base += nm_max * 32u) {
        uint32_t rem_m = M - m_base;
        uint32_t n_m   = (rem_m > 32u && nm_max > 1u) ? 2u : 1u;
        uint32_t mb[2];
        mb[0] = (rem_m >= 32u) ? 32u : rem_m;
        mb[1] = (n_m > 1u) ? ((rem_m - 32u >= 32u) ? 32u : (rem_m - 32u)) : 0u;

        /* Fused SVDQuant Step 1: Compute Z = X_svd[m_base..] @ B^T -> resident VTCM svd_z_crot! */
        if (has_svd) {
            rc = img_svd_compute_z_hmx(sess, &vlay, vtcm->overlay_base,
                                       X_svd, svd_b_ddr, m_base, n_m, mb, K,
                                       svd_rank, svd_qtype, svd_bias_vtcm,
                                       tmp_a_rm, tmp_b_f16, tmp_o_svd, z_f32, sz_all);
            if (rc != Q4_OK) break;
        }

        for (uint32_t k0 = 0u; k0 < K && rc == Q4_OK; k0 += kt_max) {
            uint32_t kt = (k0 + kt_max <= K) ? kt_max : (K - k0);
            uint32_t ng = kt >> 6;
            const int is_last_k = (k0 + kt == K) ? 1 : 0;

            /* 1. Quantize & pack active M-slots [0..n_m-1] into VTCM act_crot[0..1] */
            for (uint32_t mi = 0u; mi < n_m; mi++) {
                img_w8a16_act_job_t aj;
                aj.X        = X;
                aj.tmp_a_rm = tmp_a_rm;
                aj.sx_rows  = sx_rows + (size_t)mi * 32u * ng;
                aj.m0       = m_base + mi * 32u;
                aj.mb       = mb[mi];
                aj.k_cols   = K;
                aj.k0       = k0;
                aj.k_tile   = kt;
                aj.ng_tile  = ng;
                q4_img_pool_dispatch(sess, img_w8a16_act_worker, &aj);

                img_pack_row_job_t pj;
                pj.tmp_a_rm = tmp_a_rm;
                pj.act_crot = vtcm->overlay_base + vlay.off_act[mi];
                pj.k_tile   = kt;
                q4_img_pool_dispatch(sess, img_pack_row_worker, &pj);
            }

            /* 2. Execute overlapped 3-way pipeline across all N/64 weight tile pairs
             *    (fusing + Z @ A^T into the same FP32 output tile on is_last_k!) */
            memset(pipe, 0, sizeof(*pipe));
            pipe->sess           = sess;
            pipe->dma            = dma;
            pipe->src_va64       = w->base_va64;
            pipe->is_va40        = (int)(w->is_va40 != 0u);
            pipe->use_udma       = vlay.use_udma;
            pipe->src_in_vtcm    = vlay.use_udma;
            pipe->vbuf[0]        = vlay.use_udma ? (vtcm->overlay_base + vlay.off_vbuf[0]) : NULL;
            pipe->vbuf[1]        = vlay.use_udma ? (vtcm->overlay_base + vlay.off_vbuf[1]) : NULL;
            pipe->act_crot[0]    = vtcm->overlay_base + vlay.off_act[0];
            pipe->act_crot[1]    = (n_m > 1u) ? (vtcm->overlay_base + vlay.off_act[1]) : NULL;
            pipe->wgt_crot[0]    = vtcm->overlay_base + vlay.off_wgt[0];
            pipe->wgt_crot[1]    = vtcm->overlay_base + vlay.off_wgt[1];
            pipe->out_crot[0]    = vtcm->overlay_base + vlay.off_out[0];
            pipe->out_crot[1]    = vtcm->overlay_base + vlay.off_out[1];
            pipe->bias_buf[0]    = (uint32_t *)(vtcm->overlay_base + vlay.off_bias[0]);
            pipe->bias_buf[1]    = (uint32_t *)(vtcm->overlay_base + vlay.off_bias[1]);
            pipe->sc_w_eff[0]    = sc_pool + (size_t)0u * ng_max * 64u;
            pipe->sc_w_eff[1]    = sc_pool + (size_t)1u * ng_max * 64u;
            pipe->sc_w_eff[2]    = sc_pool + (size_t)2u * ng_max * 64u;
            pipe->sx_rows_base   = sx_rows;
            pipe->Y_mbase        = Y + (size_t)m_base * y_stride;
            if (has_svd && is_last_k) {
                pipe->svd_active       = 1;
                pipe->svd_rank         = svd_rank;
                pipe->svd_qtype        = svd_qtype;
                pipe->svd_epilogue_mul = epilogue_mul;
                pipe->svd_a_ddr        = svd_a_ddr;
                pipe->svd_z_crot[0]    = vtcm->overlay_base + vlay.off_svd_z[0];
                pipe->svd_z_crot[1]    = (n_m > 1u) ? (vtcm->overlay_base + vlay.off_svd_z[1]) : NULL;
                pipe->svd_a_crot[0]    = vtcm->overlay_base + vlay.off_svd_a[0];
                pipe->svd_a_crot[1]    = vtcm->overlay_base + vlay.off_svd_a[1];
                pipe->svd_out_crot[0]  = vtcm->overlay_base + vlay.off_svd_out[0];
                pipe->svd_out_crot[1]  = vtcm->overlay_base + vlay.off_svd_out[1];
                pipe->svd_bias_id      = svd_bias_vtcm;
                pipe->svd_a_half_bytes = (size_t)32u * svd_rank * 2u;
                pipe->svd_sz_rows[0]   = sz_all;
                pipe->svd_sz_rows[1]   = (n_m > 1u) ? (sz_all + 32u) : NULL;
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
            pipe->mb[0]          = mb[0];
            pipe->mb[1]          = mb[1];
            pipe->acc_flag       = (k0 > 0u || orig_accum) ? 1u : 0u;
            pipe->qtype          = w->qtype;
            pipe->inv_sh         = img_exp2_neg_bias(w->scale_exp_bias) * epilogue_mul;
            pipe->hmx_err        = Q4_OK;
            pipe->hmx_args[0].p     = pipe;
            pipe->hmx_args[0].hslot = 0u;
            pipe->hmx_args[1].p     = pipe;
            pipe->hmx_args[1].hslot = 1u;
            q4_submk_barrier_init(&pipe->bar);

            if (vlay.use_udma) {
                uint32_t pc0 = (chunk_p <= n_pairs) ? chunk_p : n_pairs;
                rc = img_dma_kick_pair_chunk(pipe, 0u, 0u, pc0);
                if (rc != Q4_OK) break;
            }
            q4_img_pool_dispatch(sess, img_w8a16_pipe_worker, pipe);
            if (vlay.use_udma) (void)q4_dma_wait_all(dma);
            if (pipe->hmx_err != Q4_OK) rc = pipe->hmx_err;
        }
    }

    free(sa_pool);
    free(sz_all);
    free(z_f32);
    free(tmp_o_svd);
    free(tmp_b_f16);
    free(pipe);
    free(sc_pool);
    free(sx_rows);
    free(tmp_a_rm);
    return rc;
}

/* =========================================================================
 * 5. Hexagon v81/v79 BF16 & Native FP8_E4M3 -> HMX FP16 GEMM (FP32 Epilogue)
 * ========================================================================= */

typedef struct img_bf16_pipe_s img_bf16_pipe_t;
typedef struct {
    const img_bf16_pipe_t *p;
    uint32_t               hslot;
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
    uint8_t          *act_crot[2];
    uint8_t          *wgt_crot[2];
    uint8_t          *out_crot[2];
    const uint32_t   *bias_id;         /* VTCM 256B identity bias */
    uint16_t         *tmp_w_f16;       /* DDR [64][k_tile] */
    uint16_t         *tmp_o_ddr[2];    /* DDR [2][32][64] */
    float            *sx_rows[2];      /* DDR [2][32] */
    float            *sw_rows[3];      /* DDR [3][64] */
    float            *Y_mbase;
    size_t            blk64_bytes;     /* 64 * K * (is_fp8 ? 1 : 2) */
    size_t            wgt_half_bytes;  /* 32 * k_tile * 2 */
    uint32_t          y_stride;
    uint32_t          k_cols;
    uint32_t          k0;
    uint32_t          k_tile;
    uint32_t          k_tile_pad64;
    uint32_t          n_blk64;
    uint32_t          chunk_b;
    uint32_t          n_chunks;
    uint32_t          n_m;
    uint32_t          mb[2];
    uint32_t          acc_flag;
    float             inv_sh;
    int               hmx_err;
    img_bf16_hmx_arg_t hmx_args[2];
    q4_submk_barrier_t bar;
};

/* Pure-HMX Thread-9 callback (ZERO HVX instructions!). */
static __attribute__((noinline)) void img_gemm_bf16_hmx_cb(void *arg) {
    const img_bf16_hmx_arg_t *ha = (const img_bf16_hmx_arg_t *)arg;
    const img_bf16_pipe_t    *p  = ha->p;
    const uint32_t hslot = ha->hslot;
    const uint8_t *wc0 = p->wgt_crot[hslot];
    const uint8_t *wc1 = wc0 + p->wgt_half_bytes;
    uint8_t       *ob  = p->out_crot[hslot];
    for (uint32_t mi = 0u; mi < p->n_m; mi++) {
        uint8_t *oc0 = ob + (size_t)mi * 4096u;
        Q4_IMG_HMX_GEMM_32XK_HF(p->act_crot[mi], wc0, oc0,         p->bias_id, p->k_tile);
        Q4_IMG_HMX_GEMM_32XK_HF(p->act_crot[mi], wc1, oc0 + 2048u, p->bias_id, p->k_tile);
    }
}

static inline void img_bf16_prep_rows(const img_bf16_pipe_t *p, const uint8_t *vcur,
                                      uint32_t bi, uint32_t b_global, uint32_t sc_slot,
                                      uint32_t wid, uint32_t nw) {
    float *sw = p->sw_rows[sc_slot];
    const uint32_t K        = p->k_cols;
    const uint32_t k0       = p->k0;
    const uint32_t kt       = p->k_tile;
    const uint32_t kt_pad64 = p->k_tile_pad64;
    if (p->is_fp8) {
        const uint8_t *blk_base = vcur + (size_t)bi * p->blk64_bytes;
        const uint32_t n_base   = b_global << 6;
        const uint32_t ng_full  = K >> 6;
        const uint32_t g_idx    = k0 >> 6;
        for (uint32_t n = wid; n < 64u; n += nw) {
            const uint8_t *w_row = blk_base + (size_t)n * K + k0;
            uint16_t *dst_f16    = p->tmp_w_f16 + (size_t)n * kt_pad64;
            /* Exact bit-level E4M3FN -> FP16 * (1/256), folded as * 256.0f in FP32 epilogue */
            q4_hvx_fp8_e4m3_to_f16_div256_v81(w_row, dst_f16, kt);
            const uint32_t ng = n_base + n;
            float sc = (p->fp8_scale_group == 64u)
                     ? p->fp8_scales[(size_t)ng * ng_full + g_idx]
                     : p->fp8_scales[ng];
            sw[n] = sc * 256.0f * p->inv_sh;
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
                                       uint32_t wid, uint32_t nw) {
    const uint32_t kt_pad64     = p->k_tile_pad64;
    const uint32_t n_k64        = kt_pad64 >> 6;
    const uint32_t n_tasks      = n_k64 * 2u;
    const uint32_t row_stride_b = kt_pad64 * 2u;
    void *kt_tmp = (void *)q4_img_session_worker_scr(p->sess, wid);
    for (uint32_t task = wid; task < n_tasks; task += nw) {
        const uint32_t half   = task & 1u;
        const uint32_t kc_idx = task >> 1;
        const uint16_t *src32 = p->tmp_w_f16 + (size_t)half * 32u * kt_pad64 + (size_t)kc_idx * 64u;
        uint8_t *dst_c0 = p->wgt_crot[hslot] + (size_t)half * p->wgt_half_bytes
                          + (size_t)(kc_idx * 2u) * 2048u;
        q4_hvx_pack_kt_32x64_crot_v81(src32, row_stride_b, dst_c0, dst_c0 + 2048u, kt_tmp);
    }
}

static inline void img_bf16_epi_rows(const img_bf16_pipe_t *p, uint32_t b_global,
                                     uint32_t sc_slot, uint32_t wid, uint32_t nw) {
    const float *sw = p->sw_rows[sc_slot];
    const uint32_t n0 = b_global << 6;
    uint32_t tot_rows = p->mb[0] + ((p->n_m > 1u) ? p->mb[1] : 0u);
    for (uint32_t idx = wid; idx < tot_rows; idx += nw) {
        uint32_t mi = (idx >= p->mb[0]) ? 1u : 0u;
        uint32_t r  = (mi == 0u) ? idx : (idx - p->mb[0]);
        float *dst = p->Y_mbase + (size_t)(mi * 32u + r) * p->y_stride + n0;
        const uint16_t *src = p->tmp_o_ddr[mi] + (size_t)r * 64u;
        q4_hvx_f16_unscale_64_v81(dst, src, sw, p->sx_rows[mi][r], p->acc_flag);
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

        if (n_other == 0u) {
            for (uint32_t si = 0u; si < bc; si++) {
                img_bf16_prep_rows(p, vcur, si, b0 + si, 0u, 0u, 1u);
                img_bf16_pack_crots(p, 0u, 0u, 1u);
                int hrc = q4_img_session_hmx_submit(p->sess, img_gemm_bf16_hmx_cb,
                                                    (void *)&p->hmx_args[0]);
                if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(p->sess);
                if (hrc != Q4_OK) { p->hmx_err = hrc; break; }
                for (uint32_t mi = 0u; mi < p->n_m; mi++) {
                    q4_hmx_unpack_out_32x64_hf_v81(p->out_crot[0] + (size_t)mi * 4096u,
                                                   p->tmp_o_ddr[mi], 64u);
                }
                img_bf16_epi_rows(p, b0 + si, 0u, 0u, 1u);
            }
            continue;
        }

        /* Prime block 0 -> hslot=0, sc_slot=0 */
        img_bf16_prep_rows(p, vcur, 0u, b0, 0u, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        img_bf16_pack_crots(p, 0u, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;

        for (uint32_t si = 0u; si < bc; si++) {
            const uint32_t cur = si & 1u;
            const uint32_t nxt = cur ^ 1u;
            int sub_rc = Q4_OK;
            if (wid == 0u) {
                sub_rc = q4_img_session_hmx_submit(p->sess, img_gemm_bf16_hmx_cb,
                                                   (void *)&p->hmx_args[cur]);
                if (si > 0u) {
                    for (uint32_t mi = 0u; mi < p->n_m; mi++) {
                        q4_hmx_unpack_out_32x64_hf_v81(p->out_crot[nxt] + (size_t)mi * 4096u,
                                                       p->tmp_o_ddr[mi], 64u);
                    }
                }
            }
            if (si + 1u < bc) {
                img_bf16_prep_rows(p, vcur, si + 1u, b0 + si + 1u, (si + 1u) % 3u, wid, nw);
            }
            if (si > 0u || si + 1u < bc) {
                if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            }
            if (si > 0u) {
                img_bf16_epi_rows(p, b0 + si - 1u, (si - 1u) % 3u, wid, nw);
            }
            if (si + 1u < bc) {
                img_bf16_pack_crots(p, nxt, wid, nw);
            }
            if (wid == 0u) {
                int wrc = (sub_rc == Q4_OK) ? q4_img_session_hmx_wait(p->sess) : sub_rc;
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        }
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        const uint32_t last_slot = (bc - 1u) & 1u;
        const uint32_t last_sc   = (bc - 1u) % 3u;
        if (wid == 0u) {
            for (uint32_t mi = 0u; mi < p->n_m; mi++) {
                q4_hmx_unpack_out_32x64_hf_v81(p->out_crot[last_slot] + (size_t)mi * 4096u,
                                               p->tmp_o_ddr[mi], 64u);
            }
        }
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        img_bf16_epi_rows(p, b0 + bc - 1u, last_sc, wid, nw);
        if (ci + 1u < p->n_chunks) {
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        }
    }
}

static int img_gemm_bf16_hmx(q4_img_session_t *sess, const q4_img_weight_ref_t *w,
                             const float *X, float *Y, uint32_t M, uint32_t y_stride,
                             int orig_accum, float epilogue_mul) {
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
        const uint64_t sc_off   = ((uint64_t)N * (uint64_t)K + 127ULL) & ~127ULL;
        const size_t   sc_count = (fp8_sg == 64u) ? ((size_t)N * (K >> 6)) : (size_t)N;
        if (w->is_va40) {
            fp8_sc_alloc = (float *)img_alloc_aligned(128u, sc_count * sizeof(float));
            if (!fp8_sc_alloc) return Q4_ERR_INTERNAL;
            int sc_rc = img_read_va40_to_ddr(sess, w->base_va64 + sc_off,
                                             fp8_sc_alloc, sc_count * sizeof(float));
            if (sc_rc != Q4_OK) { free(fp8_sc_alloc); return sc_rc; }
            fp8_scales = fp8_sc_alloc;
        } else {
            fp8_scales = (const float *)(uintptr_t)(w->base_va64 + sc_off);
        }
    }

    q4_img_gemm_vtcm_layout_t vlay;
    memset(&vlay, 0, sizeof(vlay));
    const uint32_t kt_cands_bf16[6] = { 1024u, 512u, 256u, 128u, 64u, 32u };
    const uint32_t kt_cands_fp8[5]  = { 1024u, 512u, 256u, 128u, 64u };
    const uint32_t kt_cands_g64[1]  = { 64u };
    const uint32_t *kt_cands        = (is_fp8 && fp8_sg == 64u) ? kt_cands_g64
                                    : (is_fp8 ? kt_cands_fp8 : kt_cands_bf16);
    const int       n_kt_cands      = (is_fp8 && fp8_sg == 64u) ? 1
                                    : (is_fp8 ? 5 : 6);
    const uint32_t nm_cands[2]      = { (M > 32u) ? 2u : 1u, 1u };
    int planned = 0;
    for (int nm_i = 0; nm_i < 2 && !planned; nm_i++) {
        uint32_t nm = nm_cands[nm_i];
        if (nm_i == 1 && nm == nm_cands[0]) continue;
        for (int ki = 0; ki < n_kt_cands && !planned; ki++) {
            uint32_t kt = kt_cands[ki];
            if (kt > K) kt = K;
            if ((kt & kt_mask) != 0u) continue;
            size_t raw_slot = 0u;
            if (want_udma) {
                uint32_t max_b = (n_blk64 < 4u) ? n_blk64 : 4u;
                while (max_b > 1u && (size_t)max_b * blk64_bytes > 1536u * 1024u) max_b--;
                raw_slot = (size_t)max_b * blk64_bytes;
            }
            if (q4_img_gemm_plan_vtcm(&vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                                      kt, nm, 1, raw_slot, want_udma)) {
                if (!w->is_va40 || vlay.use_udma) {
                    planned = 1;
                }
            }
        }
    }
    if (!planned) { free(fp8_sc_alloc); return Q4_ERR_OOM_VTCM; }

    /* Initialize HMX FP16 identity bias in DDR and HVX-copy to VTCM (0 scalar VTCM!) */
    uint32_t bias_id_ddr[64] __attribute__((aligned(128)));
    for (uint32_t i = 0u; i < 32u; i++) bias_id_ddr[i] = 0x00003C00u; /* scale=1.0, bias=0.0 */
    for (uint32_t i = 32u; i < 64u; i++) bias_id_ddr[i] = 0u;         /* MUST be 0! */
    uint32_t *bias_id_vtcm = (uint32_t *)(vtcm->overlay_base + vlay.off_bias[0]);
    q4_hvx_copy_vecs_v81(bias_id_vtcm, bias_id_ddr, 2u);

    const uint32_t kt_max       = vlay.k_tile;
    const uint32_t kt_max_pad64 = (kt_max + 63u) & ~63u;
    const uint32_t nm_max       = vlay.n_m_slots;
    const uint32_t chunk_b      = vlay.use_udma ? (uint32_t)(vlay.vbuf_slot_bytes / blk64_bytes) : n_blk64;
    if (vlay.use_udma && chunk_b == 0u) { free(fp8_sc_alloc); return Q4_ERR_OOM_VTCM; }

    uint16_t *tmp_a_rm  = (uint16_t *)img_alloc_aligned(128u, (size_t)32u * kt_max_pad64 * 2u);
    uint16_t *tmp_w_f16 = (uint16_t *)img_alloc_aligned(128u, (size_t)64u * kt_max_pad64 * 2u);
    uint16_t *tmp_o_all = (uint16_t *)img_alloc_aligned(128u, (size_t)nm_max * 32u * 64u * 2u);
    float    *sx_all    = (float    *)img_alloc_aligned(128u, (size_t)nm_max * 32u * sizeof(float));
    float    *sw_all    = (float    *)img_alloc_aligned(128u, (size_t)3u * 64u * sizeof(float));
    img_bf16_pipe_t *pipe = (img_bf16_pipe_t *)img_alloc_aligned(64u, sizeof(*pipe));
    if (!tmp_a_rm || !tmp_w_f16 || !tmp_o_all || !sx_all || !sw_all || !pipe) {
        free(fp8_sc_alloc);
        free(tmp_a_rm); free(tmp_w_f16); free(tmp_o_all);
        free(sx_all); free(sw_all); free(pipe);
        return Q4_ERR_INTERNAL;
    }

    int rc = Q4_OK;
    for (uint32_t m_base = 0u; m_base < M && rc == Q4_OK; m_base += nm_max * 32u) {
        uint32_t rem_m = M - m_base;
        uint32_t n_m   = (rem_m > 32u && nm_max > 1u) ? 2u : 1u;
        uint32_t mb[2];
        mb[0] = (rem_m >= 32u) ? 32u : rem_m;
        mb[1] = (n_m > 1u) ? ((rem_m - 32u >= 32u) ? 32u : (rem_m - 32u)) : 0u;

        for (uint32_t k0 = 0u; k0 < K && rc == Q4_OK; k0 += kt_max) {
            uint32_t kt       = (k0 + kt_max <= K) ? kt_max : (K - k0);
            uint32_t kt_pad64 = (kt + 63u) & ~63u;

            for (uint32_t mi = 0u; mi < n_m; mi++) {
                img_bf16_act_job_t aj;
                aj.sess     = sess;
                aj.X        = X;
                aj.tmp_a_rm = tmp_a_rm;
                aj.sx_out   = sx_all + (size_t)mi * 32u;
                aj.m0       = m_base + mi * 32u;
                aj.mb       = mb[mi];
                aj.k_cols   = K;
                aj.k0       = k0;
                aj.k_tile   = kt;
                q4_img_pool_dispatch(sess, img_bf16_act_worker, &aj);

                img_pack_row_job_t pj;
                pj.tmp_a_rm = tmp_a_rm;
                pj.act_crot = vtcm->overlay_base + vlay.off_act[mi];
                pj.k_tile   = kt_pad64;
                q4_img_pool_dispatch(sess, img_pack_row_worker, &pj);
            }

            memset(pipe, 0, sizeof(*pipe));
            pipe->sess           = sess;
            pipe->dma            = dma;
            pipe->src_va64       = w->base_va64;
            pipe->is_va40        = (int)(w->is_va40 != 0u);
            pipe->use_udma       = vlay.use_udma;
            pipe->is_fp8         = is_fp8;
            pipe->fp8_scale_group= fp8_sg;
            pipe->fp8_scales     = fp8_scales;
            pipe->vbuf[0]        = vlay.use_udma ? (vtcm->overlay_base + vlay.off_vbuf[0]) : NULL;
            pipe->vbuf[1]        = vlay.use_udma ? (vtcm->overlay_base + vlay.off_vbuf[1]) : NULL;
            pipe->act_crot[0]    = vtcm->overlay_base + vlay.off_act[0];
            pipe->act_crot[1]    = (n_m > 1u) ? (vtcm->overlay_base + vlay.off_act[1]) : NULL;
            pipe->wgt_crot[0]    = vtcm->overlay_base + vlay.off_wgt[0];
            pipe->wgt_crot[1]    = vtcm->overlay_base + vlay.off_wgt[1];
            pipe->out_crot[0]    = vtcm->overlay_base + vlay.off_out[0];
            pipe->out_crot[1]    = vtcm->overlay_base + vlay.off_out[1];
            pipe->bias_id        = bias_id_vtcm;
            pipe->tmp_w_f16      = tmp_w_f16;
            pipe->tmp_o_ddr[0]   = tmp_o_all;
            pipe->tmp_o_ddr[1]   = (n_m > 1u) ? (tmp_o_all + 32u * 64u) : NULL;
            pipe->sx_rows[0]     = sx_all;
            pipe->sx_rows[1]     = (n_m > 1u) ? (sx_all + 32u) : NULL;
            pipe->sw_rows[0]     = sw_all +   0u;
            pipe->sw_rows[1]     = sw_all +  64u;
            pipe->sw_rows[2]     = sw_all + 128u;
            pipe->Y_mbase        = Y + (size_t)m_base * y_stride;
            pipe->blk64_bytes    = blk64_bytes;
            pipe->wgt_half_bytes = (size_t)32u * kt_pad64 * 2u;
            pipe->y_stride       = y_stride;
            pipe->k_cols         = K;
            pipe->k0             = k0;
            pipe->k_tile         = kt;
            pipe->k_tile_pad64   = kt_pad64;
            pipe->n_blk64        = n_blk64;
            pipe->chunk_b        = chunk_b;
            pipe->n_chunks       = (n_blk64 + chunk_b - 1u) / chunk_b;
            pipe->n_m            = n_m;
            pipe->mb[0]          = mb[0];
            pipe->mb[1]          = mb[1];
            pipe->acc_flag       = (k0 > 0u || orig_accum) ? 1u : 0u;
            pipe->inv_sh         = img_exp2_neg_bias(w->scale_exp_bias) * epilogue_mul;
            pipe->hmx_err        = Q4_OK;
            pipe->hmx_args[0].p     = pipe;
            pipe->hmx_args[0].hslot = 0u;
            pipe->hmx_args[1].p     = pipe;
            pipe->hmx_args[1].hslot = 1u;
            q4_submk_barrier_init(&pipe->bar);

            if (vlay.use_udma) {
                uint32_t bc0 = (chunk_b <= n_blk64) ? chunk_b : n_blk64;
                rc = img_dma_kick_bf16_chunk(pipe, 0u, 0u, bc0);
                if (rc != Q4_OK) break;
            }
            q4_img_pool_dispatch(sess, img_bf16_pipe_worker, pipe);
            if (vlay.use_udma) (void)q4_dma_wait_all(dma);
            if (pipe->hmx_err != Q4_OK) rc = pipe->hmx_err;
        }
    }

    free(fp8_sc_alloc);
    free(pipe);
    free(sw_all);
    free(sx_all);
    free(tmp_o_all);
    free(tmp_w_f16);
    free(tmp_a_rm);
    return rc;
}
#endif /* __hexagon__ */

/* =========================================================================
 * 6. Public Entry Point: q4_img_gemm_run()
 * ========================================================================= */

int q4_img_gemm_run(q4_img_session_t *sess, const q4_img_gemm_params_t *p) {
    if (!sess || !p || p->m_tokens == 0u || p->w.n_rows == 0u || p->w.k_cols == 0u ||
        p->x_va == 0ULL || p->y_va == 0ULL || p->w.base_va64 == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
    if (p->w.is_va40 != 0u) return Q4_ERR_DMA_FAULT;
#endif

    const uint32_t M        = p->m_tokens;
    const uint32_t N        = p->w.n_rows;
    const uint32_t K        = p->w.k_cols;
    const uint32_t y_stride = p->y_stride ? p->y_stride : N;
    if (y_stride < N) return Q4_ERR_INVALID_ARG;

    const int use_ref    = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    const int accum      = (p->flags & Q4_IMG_OP_FLAG_ACCUM_Y) ? 1 : 0;
    const int prescale16 = ((p->w.flags & Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16) != 0u) ? 1 : 0;
    const int use_fwht   = ((p->w.flags & Q4_IMG_TFLAG_FWHT64) != 0u) ? 1 : 0;
    const float epi_mul  = prescale16 ? 16.0f : 1.0f;

    /* Guard cDSP Unsigned PD heap: when prescale16 or FWHT allocates a transformed X copy
     * larger than 4 MiB (e.g. 1024^2 M=4352, K=3840 -> 66.8 MiB), slice M into 256-row chunks. */
    if ((prescale16 || use_fwht) && M > 256u && (size_t)M * (size_t)K > 1048576u) {
        q4_img_gemm_params_t sub = *p;
        for (uint32_t m0 = 0u; m0 < M; m0 += 256u) {
            uint32_t mc = (m0 + 256u <= M) ? 256u : (M - m0);
            sub.x_va     = p->x_va + (uint64_t)((size_t)m0 * K * sizeof(float));
            sub.y_va     = p->y_va + (uint64_t)((size_t)m0 * y_stride * sizeof(float));
            sub.m_tokens = mc;
            int src_rc = q4_img_gemm_run(sess, &sub);
            if (src_rc != Q4_OK) return src_rc;
        }
        return Q4_OK;
    }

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

    const float *X_in = (const float *)(uintptr_t)p->x_va;
    float       *Y    = (float       *)(uintptr_t)p->y_va;

    /* sd.cpp#2074: optional 1/16 input activation prescale (exact IEEE 2^-4 exponent shift,
     * restored via * 16.0f in the FP32 epilogue -> 0 precision loss, prevents FP16 overflow!) */
    float *X_scaled = NULL;
    const float *X_base = X_in;
    if (prescale16) {
        X_scaled = (float *)img_alloc_aligned(128u, (size_t)M * (size_t)K * sizeof(float));
        if (!X_scaled) return Q4_ERR_INTERNAL;
        img_prescale_job_t psj;
        psj.x_in    = X_in;
        psj.x_out   = X_scaled;
        psj.n_elems = M * K;
        psj.alpha   = 0.0625f;
        psj.use_ref = use_ref;
        q4_img_pool_dispatch(sess, img_prescale_worker, &psj);
        X_base = X_scaled;
    }

    /* Optional FWHT-64 activation rotation (non-destructive copy of X_base) */
    float *X_rot = NULL;
    const float *X = X_base;
    if ((p->w.flags & Q4_IMG_TFLAG_FWHT64) != 0u) {
        if ((K & 63u) != 0u) { free(X_scaled); return Q4_ERR_INVALID_ARG; }
        X_rot = (float *)img_alloc_aligned(128u, (size_t)M * (size_t)K * sizeof(float));
        if (!X_rot) { free(X_scaled); return Q4_ERR_INTERNAL; }
        img_fwht_job_t fj;
        fj.x_in    = X_base;
        fj.x_rot   = X_rot;
        fj.M       = M;
        fj.K       = K;
        fj.seed    = p->w.fwht_seed;
        fj.use_ref = use_ref;
        if (fj.seed != 0u) img_fwht64_build_signs(fj.seed, fj.signs);
        q4_img_pool_dispatch(sess, img_fwht_worker, &fj);
        X = X_rot;
    }

    int rc = Q4_OK;
    uint32_t rows_done = 0u;
    uint32_t svd_done  = 0u;

#ifdef __hexagon__
    if (!use_ref && N >= 64u && q4_img_session_hmx_available(sess)) {
        const uint32_t n_hmx = N & ~63u;
        if ((p->w.qtype == Q4_QT_HVX_Q8_G64 ||
             p->w.qtype == Q4_QT_HVX_W6_G64 ||
             p->w.qtype == Q4_QT_HVX_W4_G64) &&
            p->w.layout_mode == Q4_LAYOUT_HVX_TILE32) {
            rc = img_gemm_w8a16_hmx(sess, &p->w, X, X_base, Y, M, y_stride, accum, epi_mul,
                                    svd_a, svd_b, has_svd ? p->svd_rank : 0u, p->svd_qtype);
            if (rc == Q4_OK) {
                rows_done = n_hmx;
                if (has_svd) svd_done = n_hmx;
            } else if (rc == Q4_ERR_HMX_LOCK || rc == Q4_ERR_OOM_VTCM) {
                /* Graceful fallback to HVX/C reference if VTCM/HMX unavailable */
                rc = Q4_OK;
                rows_done = 0u;
                svd_done  = 0u;
            }
        } else if (p->w.layout_mode == Q4_LAYOUT_ROW_MAJOR &&
                   ((p->w.qtype == Q4_QT_BF16 && (K & 31u) == 0u) ||
                    (p->w.qtype == Q4_IMG_QT_FP8_E4M3 && (K & 63u) == 0u))) {
            rc = img_gemm_bf16_hmx(sess, &p->w, X, Y, M, y_stride, accum, epi_mul);
            if (rc == Q4_OK) {
                rows_done = n_hmx;
            } else if (rc == Q4_ERR_HMX_LOCK || rc == Q4_ERR_OOM_VTCM) {
                rc = Q4_OK;
                rows_done = 0u;
            }
        }
    }
#endif

    if (rc == Q4_OK && rows_done < N) {
        rc = img_gemm_rows_ref(sess, &p->w, X, Y, M, y_stride,
                               rows_done, N - rows_done, accum, use_ref, epi_mul);
    }

    if (rc == Q4_OK && has_svd && svd_done < N) {
        rc = img_svd_add_rows_ref(X_base, svd_a, svd_b, Y, M, K, y_stride,
                                  svd_done, N - svd_done,
                                  p->svd_rank, p->svd_qtype, epi_mul);
    }

    /* Optional FP32 bias addition (applied once after all k-tiles & SVD fusion) */
    if (rc == Q4_OK && p->w.bias_va64 != 0ULL) {
        img_bias_add_job_t bj;
        bj.Y        = Y;
        bj.bias     = (const float *)(uintptr_t)p->w.bias_va64;
        bj.M        = M;
        bj.N        = N;
        bj.y_stride = y_stride;
        bj.use_ref  = use_ref;
        q4_img_pool_dispatch(sess, img_bias_add_worker, &bj);
    }

    free(X_rot);
    free(X_scaled);
    return rc;
}
