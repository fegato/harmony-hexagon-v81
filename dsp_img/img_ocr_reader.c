/* SPDX-License-Identifier: Apache-2.0
 *
 * img_ocr_reader.c — Hybrid Hexagon v81/v79 HMX Waraqa v1 Arabic OCR Reader.
 *
 * Executes the full Waraqa v1 Reader end-to-end on Hexagon cDSP:
 *   1. 8-Conv CNN Stem (NHWC zero-transpose layout):
 *      - stem.0 (1->32, 3x3 s=(2,2), FP32): HVX 9-tap vector MAC + GELU
 *      - stem.3..13.a3 (7 Q8_ROW 3x3 convs w/ fused residual add + GELU):
 *        VTCM-tiled HVX 3x3 im2col + U8 quant -> 64x64 U8xS8 HMX GEMM (54.8 TOPS!)
 *        with VTCM-resident weights & L1D-fused GELU epilogue (0 DDR im2col buffer!)
 *   2. Permute [H/8, W/4, 128] -> [B*T, 1024] + Q8_ROW proj -> [B*T, D] (HMX U8xS8)
 *   3. Depthwise Conv1d(k=9, pad=4) positional embedding + residual (HVX FP32)
 *   4. 6-Layer Pre-LN Transformer [D=384, FFN=1536, 6x64]:
 *      - HVX LayerNorm (reusing q4_hvx_adaln_mod_f32_v81 at 19.3x speedup)
 *      - Q8_ROW in_proj via split3 directly into Q, K, V (0 pack_kv bounce!)
 *      - Native head_dim=64 VTCM-resident SageAttention / FP16 FlashAttention
 *      - Q8_ROW out_proj (fused residual), lin1 (L1D-fused gelu_approx), lin2 (fused residual)
 *   5. Final HVX LayerNorm + CTC Head [B*T, n_classes]
 *
 * Hard invariants:
 *   - Obeys v2.1 step-boundary preemption (q4_img_session_is_yielded / _should_yield).
 *   - Zero HVX instructions inside Thread-9 HMX callback (img_ocr_conv_hmx_cb).
 *   - Zero -mhvx-ieee-fp .sf arithmetic; zero live .qf32 across branches.
 *   - #894 4 MiB VTCM TLB page-safe (+8 KiB tail guard on every HMX operand).
 *   - Zero large heap allocations (carves all tensors from caller scratch_va).
 */

#include "q4_img_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
extern void *memalign(size_t alignment, size_t size);
#endif

#define Q4_IMG_OCR_MAX_N64 4u  /* up to C_out <= 256 (Waraqa max = 128 -> 2 pairs) */
#define Q4_IMG_OCR_MAX_M64 64u /* up to 4,096 pixels/tile on 12 MiB v85 VTCM */

static inline size_t ocr_align128(size_t v) {
    return (v + 127u) & ~(size_t)127u;
}

static void *ocr_alloc_aligned(size_t align, size_t bytes) {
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

static void ocr_resolve_stem_c(const uint32_t stem_c_opt[8], uint32_t out_c[8]) {
    static const uint32_t k_def[8] = { 32u, 64u, 96u, 96u, 96u, 128u, 128u, 128u };
    for (uint32_t i = 0u; i < 8u; i++) {
        out_c[i] = (stem_c_opt && stem_c_opt[i] != 0u) ? stem_c_opt[i] : k_def[i];
    }
}

size_t q4_img_ocr_reader_scratch_bytes(uint32_t batch_lines, uint32_t line_height,
                                       uint32_t w_pad, uint32_t d_model, uint32_t ffn_dim,
                                       const uint32_t stem_c_opt[8]) {
    if (batch_lines == 0u || line_height < 8u || (line_height & 7u) != 0u ||
        w_pad < 4u || (w_pad & 3u) != 0u || d_model == 0u || ffn_dim == 0u) {
        return 0u;
    }
    uint32_t sc[8];
    ocr_resolve_stem_c(stem_c_opt, sc);

    const uint32_t T  = w_pad >> 2;
    const uint32_t h1 = line_height >> 1, w1 = w_pad >> 1;
    const uint32_t h2 = line_height >> 2, w2 = w_pad >> 2;
    const uint32_t h3 = line_height >> 3, w3 = w_pad >> 2;
    size_t BT = 0u, fdim = 0u;
    if (!q4_img_mul_size((size_t)batch_lines, (size_t)T, &BT) ||
        !q4_img_mul_size((size_t)sc[7], (size_t)h3, &fdim)) {
        return 0u;
    }

    /* Persistent region: z[BT,D] + z_tmp[BT,D] + pos_w_9c[9,D] + gamma_m1[D] */
    size_t z_raw = 0u, z_b = 0u, pw_raw = 0u, pw_b = 0u, gm_raw = 0u, gm_b = 0u;
    size_t persist = 0u;
    if (!q4_img_f32_bytes(BT, (size_t)d_model, &z_raw) ||
        !q4_img_align_size(z_raw, 128u, &z_b) ||
        !q4_img_f32_bytes(9u, (size_t)d_model, &pw_raw) ||
        !q4_img_align_size(pw_raw, 128u, &pw_b) ||
        !q4_img_mul_size((size_t)d_model, sizeof(float), &gm_raw) ||
        !q4_img_align_size(gm_raw, 128u, &gm_b) ||
        !q4_img_mul_size(2u, z_b, &persist) ||
        !q4_img_add_size(persist, pw_b, &persist) ||
        !q4_img_add_size(persist, gm_b, &persist)) {
        return 0u;
    }

    /* Phase A overlay: stem_feat[BT, fdim] + bA + bB + pre-permuted stem Q8 weights + stem0_w_t */
    const uint32_t fm_h[8] = { h1, h1, h2, h2, h2, h3, h3, h3 };
    const uint32_t fm_w[8] = { w1, w1, w2, w2, w2, w3, w3, w3 };
    size_t max_fm = 0u;
    for (uint32_t i = 0u; i < 8u; i++) {
        size_t hw = 0u, fm = 0u;
        if (!q4_img_mul_size((size_t)fm_h[i], (size_t)fm_w[i], &hw) ||
            !q4_img_mul_size((size_t)sc[i], hw, &fm)) {
            return 0u;
        }
        if (fm > max_fm) max_fm = fm;
    }
    size_t fm_raw = 0u, fm_bytes = 0u, fm_two = 0u;
    if (!q4_img_mul_size(max_fm, sizeof(float), &fm_raw) ||
        !q4_img_align_size(fm_raw, 128u, &fm_bytes) ||
        !q4_img_mul_size(2u, fm_bytes, &fm_two)) {
        return 0u;
    }

    size_t sc0_pad = 0u, w0_raw = 0u, w_nhwc_bytes = 0u;
    if (!q4_img_align_size((size_t)sc[0], 32u, &sc0_pad) ||
        !q4_img_f32_bytes(9u, sc0_pad, &w0_raw) ||
        !q4_img_align_size(w0_raw, 128u, &w_nhwc_bytes)) {
        return 0u;
    }
    for (uint32_t i = 1u; i < 8u; i++) {
        size_t n_pad64 = 0u, k_raw = 0u, k_pad128 = 0u, wi_raw = 0u, wi_b = 0u;
        if (!q4_img_align_size((size_t)sc[i], 64u, &n_pad64) ||
            !q4_img_mul_size((size_t)sc[i - 1u], 9u, &k_raw) ||
            !q4_img_align_size(k_raw, 128u, &k_pad128) ||
            !q4_img_mul_size(n_pad64, k_pad128, &wi_raw) ||
            !q4_img_align_size(wi_raw, 128u, &wi_b) ||
            !q4_img_add_size(w_nhwc_bytes, wi_b, &w_nhwc_bytes)) {
            return 0u;
        }
    }
    size_t sf_raw = 0u, sf_b = 0u, phase_a = 0u;
    if (!q4_img_f32_bytes(BT, fdim, &sf_raw) ||
        !q4_img_align_size(sf_raw, 128u, &sf_b) ||
        !q4_img_add_size(sf_b, fm_two, &phase_a) ||
        !q4_img_add_size(phase_a, w_nhwc_bytes, &phase_a)) {
        return 0u;
    }

    /* Phase B overlay: max(Q+K+V [3*BT*D], ff [BT*FFN]) */
    size_t qkv_bytes = 0u, ff_raw = 0u, ff_bytes = 0u;
    if (!q4_img_mul_size(3u, z_b, &qkv_bytes) ||
        !q4_img_f32_bytes(BT, (size_t)ffn_dim, &ff_raw) ||
        !q4_img_align_size(ff_raw, 128u, &ff_bytes)) {
        return 0u;
    }
    const size_t phase_b = (qkv_bytes > ff_bytes) ? qkv_bytes : ff_bytes;
    const size_t ovl     = (phase_a > phase_b) ? phase_a : phase_b;

    size_t total = 0u;
    if (!q4_img_add_size(persist, ovl, &total) ||
        !q4_img_add_size(total, 1024u, &total)) {
        return 0u;
    }
    return total;
}

/* =========================================================================
 * 1. Exact Scalar Reference Helpers (Matching src_ocr erf-GELU)
 * ========================================================================= */

static inline float ocr_gelu_exact_scalar(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

typedef struct {
    const float *in_nhwc;
    const void  *w_raw;      /* FP32 [C_out, C_in, 3, 3] if !is_q8 else int8 */
    const float *w_scales;
    const float *bias;
    const float *res_nhwc;
    float       *out_nhwc;
    uint32_t     C_in, H_in, W_in;
    uint32_t     C_out, H_out, W_out;
    uint32_t     sh, sw;
    int          is_q8;
} ocr_conv_ref_job_t;

static void ocr_conv_ref_worker(void *arg, uint32_t wid, uint32_t nw) {
    const ocr_conv_ref_job_t *j = (const ocr_conv_ref_job_t *)arg;
    const uint32_t sp_out = j->H_out * j->W_out;
    for (uint32_t p = wid; p < sp_out; p += nw) {
        const uint32_t oy  = p / j->W_out;
        const uint32_t ox  = p - oy * j->W_out;
        const int32_t  iy0 = (int32_t)(oy * j->sh) - 1;
        const int32_t  ix0 = (int32_t)(ox * j->sw) - 1;
        float       *dst = j->out_nhwc + (size_t)p * j->C_out;
        const float *res = j->res_nhwc ? (j->res_nhwc + (size_t)p * j->C_out) : NULL;

        for (uint32_t co = 0u; co < j->C_out; co++) {
            float acc = j->bias ? j->bias[co] : 0.0f;
            if (j->is_q8) {
                const int8_t *w_co = (const int8_t *)j->w_raw + (size_t)co * j->C_in * 9u;
                float s_acc = 0.0f;
                for (uint32_t ky = 0u; ky < 3u; ky++) {
                    const int32_t iy = iy0 + (int32_t)ky;
                    if (iy < 0 || (uint32_t)iy >= j->H_in) continue;
                    for (uint32_t kx = 0u; kx < 3u; kx++) {
                        const int32_t ix = ix0 + (int32_t)kx;
                        if (ix < 0 || (uint32_t)ix >= j->W_in) continue;
                        const float *in_p = j->in_nhwc + ((size_t)iy * j->W_in + (uint32_t)ix) * j->C_in;
                        const uint32_t k_off = ky * 3u + kx;
                        for (uint32_t ci = 0u; ci < j->C_in; ci++) {
                            s_acc += in_p[ci] * (float)w_co[(size_t)ci * 9u + k_off];
                        }
                    }
                }
                acc += s_acc * j->w_scales[co];
            } else {
                const float *w_co = (const float *)j->w_raw + (size_t)co * j->C_in * 9u;
                for (uint32_t ky = 0u; ky < 3u; ky++) {
                    const int32_t iy = iy0 + (int32_t)ky;
                    if (iy < 0 || (uint32_t)iy >= j->H_in) continue;
                    for (uint32_t kx = 0u; kx < 3u; kx++) {
                        const int32_t ix = ix0 + (int32_t)kx;
                        if (ix < 0 || (uint32_t)ix >= j->W_in) continue;
                        const float *in_p = j->in_nhwc + ((size_t)iy * j->W_in + (uint32_t)ix) * j->C_in;
                        const uint32_t k_off = ky * 3u + kx;
                        for (uint32_t ci = 0u; ci < j->C_in; ci++) {
                            acc += in_p[ci] * w_co[(size_t)ci * 9u + k_off];
                        }
                    }
                }
            }
            if (res) acc += res[co];
            dst[co] = ocr_gelu_exact_scalar(acc);
        }
    }
}

/* =========================================================================
 * 2. #894 4 MiB TLB Page-Safe VTCM Planner (v85 12 MiB / v81 8 MiB / v79 4 MiB)
 * ========================================================================= */

typedef struct {
    size_t   off_wgt[Q4_IMG_OCR_MAX_N64];
    size_t   off_bias[Q4_IMG_OCR_MAX_N64];
    size_t   off_act[Q4_IMG_OCR_MAX_M64];
    size_t   off_out[Q4_IMG_OCR_MAX_N64][Q4_IMG_OCR_MAX_M64];
    uint32_t n_pairs;
    uint32_t n_m64;
    uint32_t k_pad128;
    size_t   total_bytes;
    int      valid;
} ocr_conv_vtcm_t;

static int ocr_conv_plan_vtcm(ocr_conv_vtcm_t *L, uintptr_t base_va, size_t budget_bytes,
                              uint32_t k_pad128, uint32_t n_pairs, uint32_t n_m64) {
    if (!L || n_pairs == 0u || n_pairs > Q4_IMG_OCR_MAX_N64 ||
        n_m64 == 0u || n_m64 > Q4_IMG_OCR_MAX_M64 || k_pad128 == 0u || (k_pad128 & 127u) != 0u) {
        if (L) memset(L, 0, sizeof(*L));
        return 0;
    }
    memset(L, 0, sizeof(*L));
    const size_t guard = Q4_IMG_VTCM_HMX_GUARD_BYTES;
    const size_t w_sz  = (size_t)64u * (size_t)k_pad128;
    const size_t a_sz  = (size_t)64u * (size_t)k_pad128;
    if (w_sz + guard > Q4_IMG_VTCM_PAGE_BYTES || a_sz + guard > Q4_IMG_VTCM_PAGE_BYTES) {
        return 0;
    }
    size_t off = 0u;

    for (uint32_t pi = 0u; pi < n_pairs; pi++) {
        off = q4_img_vtcm_sec_off(off, w_sz, 4096u, guard, base_va);
        L->off_wgt[pi] = off;
        off += w_sz;
    }
    for (uint32_t pi = 0u; pi < n_pairs; pi++) {
        off = q4_img_vtcm_sec_off(off, 2048u, 2048u, guard, base_va);
        L->off_bias[pi] = off;
        off += 2048u;
    }
    for (uint32_t mi = 0u; mi < n_m64; mi++) {
        off = q4_img_vtcm_sec_off(off, a_sz, 4096u, guard, base_va);
        L->off_act[mi] = off;
        off += a_sz;
    }
    for (uint32_t pi = 0u; pi < n_pairs; pi++) {
        for (uint32_t mi = 0u; mi < n_m64; mi++) {
            off = q4_img_vtcm_sec_off(off, 8192u, 2048u, guard, base_va);
            L->off_out[pi][mi] = off;
            off += 8192u;
        }
    }
    L->total_bytes = off + guard;
    if (L->total_bytes > budget_bytes) {
        memset(L, 0, sizeof(*L));
        return 0;
    }
    L->n_pairs  = n_pairs;
    L->n_m64    = n_m64;
    L->k_pad128 = k_pad128;
    L->valid    = 1;
    return 1;
}

static int ocr_conv_select_vtcm(ocr_conv_vtcm_t *vlay, uintptr_t base_va, size_t budget_bytes,
                                uint32_t k_pad128, uint32_t n_pairs, uint32_t sp_out) {
    if (!vlay || sp_out == 0u) return 0;
    const uint32_t tier    = q4_img_vtcm_tier(budget_bytes);
    const uint32_t m64_cap = (tier >= Q4_IMG_VTCM_TIER_12M) ? 64u
                           : ((tier >= Q4_IMG_VTCM_TIER_8M) ? 32u : 16u);
    static const uint32_t m64_cands[11] = {
        64u, 48u, 32u, 24u, 16u, 12u, 8u, 6u, 4u, 2u, 1u
    };
    const uint32_t max_need = (sp_out + 63u) >> 6;
    const uint32_t eff_cap  = (max_need < m64_cap) ? max_need : m64_cap;
    uint32_t prev_m = 0u;
    for (int ci = 0; ci < 11; ci++) {
        uint32_t try_m = m64_cands[ci];
        if (try_m > eff_cap) try_m = eff_cap;
        if (try_m == 0u) try_m = 1u;
        if (try_m == prev_m) continue;
        prev_m = try_m;
        if (ocr_conv_plan_vtcm(vlay, base_va, budget_bytes, k_pad128, n_pairs, try_m)) {
            return 1;
        }
    }
    return 0;
}

uint32_t q4_img_ocr_select_conv_m64(uintptr_t base_va, size_t budget_bytes,
                                    uint32_t k_pad128, uint32_t n_pairs, uint32_t sp_out,
                                    size_t *out_total_bytes) {
    if (out_total_bytes) *out_total_bytes = 0u;
    ocr_conv_vtcm_t *vlay = (ocr_conv_vtcm_t *)ocr_alloc_aligned(64u, sizeof(*vlay));
    if (!vlay) return 0u;
    uint32_t res = 0u;
    if (ocr_conv_select_vtcm(vlay, base_va, budget_bytes, k_pad128, n_pairs, sp_out)) {
        res = vlay->n_m64;
        if (out_total_bytes) *out_total_bytes = vlay->total_bytes;
    }
    free(vlay);
    return res;
}

#ifdef __hexagon__

static const float g_ocr_zero32[32] __attribute__((aligned(128))) = { 0.0f };

/* =========================================================================
 * 3. Stem Conv 0 (1 -> 32, 3x3 s=(2,2) FP32 -> pure-ASM HVX NHWC)
 * ========================================================================= */

typedef struct {
    const float *in_hw;
    const float *w9x32;
    const float *b32;
    float       *out_nhwc;
    uint32_t     H_in, W_in;
    uint32_t     H_out, W_out;
    uint32_t     C_out;
} ocr_stem0_hvx_job_t;

static void ocr_stem0_hvx_worker(void *arg, uint32_t wid, uint32_t nw) {
    const ocr_stem0_hvx_job_t *j = (const ocr_stem0_hvx_job_t *)arg;
    const uint32_t H = j->H_in, W = j->W_in;
    const uint32_t Ho = j->H_out, Wo = j->W_out;
    const uint32_t zero_u = 0u;
    for (uint32_t oy = wid; oy < Ho; oy += nw) {
        const int32_t iy0 = (int32_t)(oy * 2u) - 1;
        for (uint32_t ox = 0u; ox < Wo; ox++) {
            const int32_t ix0 = (int32_t)(ox * 2u) - 1;
            uint32_t x9[9];
            for (uint32_t ky = 0u; ky < 3u; ky++) {
                const int32_t iy = iy0 + (int32_t)ky;
                const float *row = (iy >= 0 && (uint32_t)iy < H) ? (j->in_hw + (size_t)iy * W) : NULL;
                for (uint32_t kx = 0u; kx < 3u; kx++) {
                    const int32_t ix = ix0 + (int32_t)kx;
                    if (row && ix >= 0 && (uint32_t)ix < W) {
                        memcpy(&x9[ky * 3u + kx], &row[ix], 4u);
                    } else {
                        x9[ky * 3u + kx] = zero_u;
                    }
                }
            }
            float *dst = j->out_nhwc + ((size_t)oy * Wo + ox) * j->C_out;
            q4_img_hvx_ocr_stem0_pix32_v81(dst, x9, j->w9x32, j->b32);
        }
    }
}

/* =========================================================================
 * 4. VTCM-Tiled HVX 3x3 im2col + U8 Quant -> 64x64 U8xS8 HMX Stem Conv
 *    (0 DDR im2col buffer, VTCM-resident weights, L1D-fused res_add + GELU!)
 * ========================================================================= */

typedef struct {
    const uint8_t  *act_crot[Q4_IMG_OCR_MAX_M64];
    const uint8_t  *wgt_crot[Q4_IMG_OCR_MAX_N64];
    const uint32_t *bias_i8[Q4_IMG_OCR_MAX_N64];
    uint8_t        *out_crot[Q4_IMG_OCR_MAX_N64][Q4_IMG_OCR_MAX_M64];
    uint32_t        n_m64;
    uint32_t        n_pairs;
    uint32_t        k_pad128;
} ocr_conv_hmx_arg_t;

/* Pure-HMX Thread-9 callback for Waraqa Q8 stem convs (ZERO HVX instructions!). */
static __attribute__((noinline)) void img_ocr_conv_hmx_cb(void *arg) {
    const ocr_conv_hmx_arg_t *a = (const ocr_conv_hmx_arg_t *)arg;
    for (uint32_t pi = 0u; pi < a->n_pairs; pi++) {
        const uint8_t  *wc = a->wgt_crot[pi];
        const uint32_t *bc = a->bias_i8[pi];
        for (uint32_t mi = 0u; mi < a->n_m64; mi++) {
            q4_img_hmx_gemm_64x64_k_u8s8_dual_v81(a->act_crot[mi], wc,
                                                  a->out_crot[pi][mi], bc,
                                                  a->k_pad128);
        }
    }
}

typedef struct __attribute__((aligned(64))) {
    q4_img_session_t *sess;
    const float      *in_nhwc;
    const int8_t     *w_nhwc_pad;  /* [n_pairs*64, k_pad128] */
    const float      *sc_pad;      /* [n_pairs*64] */
    const float      *bias_pad;    /* [n_pairs*64] */
    const float      *res_nhwc;    /* optional [H_out*W_out, C_out] */
    float            *out_nhwc;    /* [H_out*W_out, C_out] */
    uint8_t          *wgt_crot[Q4_IMG_OCR_MAX_N64];
    uint32_t         *bias_i8[Q4_IMG_OCR_MAX_N64];
    uint8_t          *act_crot[Q4_IMG_OCR_MAX_M64];
    uint8_t          *out_crot[Q4_IMG_OCR_MAX_N64][Q4_IMG_OCR_MAX_M64];
    float             sc_w_eff[Q4_IMG_OCR_MAX_N64][64] __attribute__((aligned(128)));
    float             sx[Q4_IMG_OCR_MAX_M64 * 64u]     __attribute__((aligned(128)));
    uint32_t          C_in, H_in, W_in;
    uint32_t          C_out, H_out, W_out, sp_out;
    uint32_t          sh, sw;
    uint32_t          k_raw, k_pad128;
    uint32_t          n_pairs, n_m64_max;
    int               hmx_err;
    ocr_conv_hmx_arg_t hmx_arg;
    q4_submk_barrier_t bar;
} ocr_conv_hmx_job_t;

static void ocr_conv_hmx_worker(void *arg, uint32_t wid, uint32_t nw) {
    ocr_conv_hmx_job_t *j = (ocr_conv_hmx_job_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint8_t *scr = q4_img_session_worker_scr(j->sess, wid);
    uint32_t seq = 0u;

    /* Phase 0: Parallel pack ALL stem conv weights into VTCM ONCE (0 reloads across pixels!). */
    const uint32_t n_halves = j->n_pairs * 2u;
    const uint32_t n_k64    = j->k_pad128 >> 6;
    const size_t   whb      = (size_t)j->k_pad128 * 32u;
    int32_t  *tmp_sum = (int32_t  *)(scr +   0u); /* 128 B */
    uint32_t *tmp_l1  = (uint32_t *)(scr + 128u); /* 128 B */
    int32_t  *tot_sum = (int32_t  *)(scr + 256u); /* 128 B */
    uint32_t *tot_l1  = (uint32_t *)(scr + 384u); /* 128 B */

    for (uint32_t hid = wid; hid < n_halves; hid += nw) {
        const uint32_t pi   = hid >> 1;
        const uint32_t half = hid & 1u;
        const int8_t *src_h = j->w_nhwc_pad + (size_t)(pi * 64u + half * 32u) * j->k_pad128;
        uint8_t      *dst_h = j->wgt_crot[pi] + (size_t)half * whb;
        memset(tot_sum, 0, 128u);
        memset(tot_l1,  0, 128u);
        for (uint32_t g = 0u; g < n_k64; g++) {
            q4_hmx_pack_wgt_32x64_s8_strided_v81(src_h + (size_t)g * 64u, j->k_pad128,
                                                 dst_h + (size_t)g * 2048u, tmp_sum, tmp_l1);
            q4_img_hvx_add_i32x32_v81(tot_sum, tmp_sum);
            q4_img_hvx_add_i32x32_v81(tot_l1,  tmp_l1);
        }
        q4_hvx_fill_i8_bias_hilo_f32_v81(j->bias_i8[pi] + (size_t)half * 128u,
                                         tot_sum, tot_l1,
                                         j->sc_w_eff[pi] + (size_t)half * 32u,
                                         j->sc_pad + (size_t)pi * 64u + (size_t)half * 32u,
                                         1.0f);
    }
    if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;

    /* Phase 1: Stream pixel tiles via L1D HVX 3x3 im2col + U8 quant -> VTCM HMX -> L1D GELU! */
    const uint32_t C_in   = j->C_in;
    const uint32_t H_in   = j->H_in;
    const uint32_t W_in   = j->W_in;
    const uint32_t W_out  = j->W_out;
    const uint32_t C_out  = j->C_out;
    const uint32_t k_pad  = j->k_pad128;
    const uint32_t k_raw  = j->k_raw;
    const size_t   c_in_b = (size_t)C_in * sizeof(float);
    const size_t   r3_b   = 3u * c_in_b;

    float   *im_row  = (float   *)(scr +    0u); /* <= 4,608 B (K_pad128 <= 1152) */
    uint8_t *quad_u8 =             (scr + 8192u); /* <= 4,608 B (4 * K_pad128) */
    float   *u_quad  = (float   *)(scr +    0u); /* 1,024 B (reused cleanly in epilogue) */

    const uint32_t tile_cap = j->n_m64_max * 64u;
    for (uint32_t p_base = 0u; p_base < j->sp_out; p_base += tile_cap) {
        if (__atomic_load_n(&j->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        const uint32_t p_rem   = j->sp_out - p_base;
        const uint32_t p_cnt   = (p_rem < tile_cap) ? p_rem : tile_cap;
        const uint32_t n_m64   = (p_cnt + 63u) >> 6;
        const uint32_t n_quads = n_m64 * 16u;

        /* Step 1a: Parallel L1D 3x3 NHWC im2col + U8 quant + direct VTCM act_crot pack */
        if (k_pad > k_raw) {
            memset(im_row + k_raw, 0, (size_t)(k_pad - k_raw) * sizeof(float));
        }
        for (uint32_t tid = wid; tid < n_quads; tid += nw) {
            const uint32_t mi = tid >> 4;
            const uint32_t q  = tid & 15u;
            const uint32_t r0 = mi * 64u + q * 4u;
            for (uint32_t sub = 0u; sub < 4u; sub++) {
                const uint32_t p_idx = p_base + r0 + sub;
                uint8_t *dst_u = quad_u8 + (size_t)sub * k_pad;
                if (p_idx >= j->sp_out) {
                    memset(dst_u, 0x80, k_pad);
                    j->sx[r0 + sub] = 0.0f;
                    continue;
                }
                const uint32_t oy  = p_idx / W_out;
                const uint32_t ox  = p_idx - oy * W_out;
                const int32_t  iy0 = (int32_t)(oy * j->sh) - 1;
                const int32_t  ix0 = (int32_t)(ox * j->sw) - 1;
                const int      interior_x = (ix0 >= 0 && (uint32_t)(ix0 + 2) < W_in) ? 1 : 0;

                for (uint32_t ky = 0u; ky < 3u; ky++) {
                    float *im_y = im_row + (size_t)ky * 3u * C_in;
                    const int32_t iy = iy0 + (int32_t)ky;
                    if (iy < 0 || (uint32_t)iy >= H_in) {
                        memset(im_y, 0, r3_b);
                        continue;
                    }
                    const float *in_y = j->in_nhwc + (size_t)iy * W_in * C_in;
                    if (interior_x) {
                        memcpy(im_y, in_y + (size_t)ix0 * C_in, r3_b);
                    } else {
                        for (uint32_t kx = 0u; kx < 3u; kx++) {
                            const int32_t ix = ix0 + (int32_t)kx;
                            if (ix >= 0 && (uint32_t)ix < W_in) {
                                memcpy(im_y + (size_t)kx * C_in, in_y + (size_t)ix * C_in, c_in_b);
                            } else {
                                memset(im_y + (size_t)kx * C_in, 0, c_in_b);
                            }
                        }
                    }
                }
                j->sx[r0 + sub] = q4_img_hvx_quant_act_u8_tile_v81(im_row, dst_u, k_pad);
            }
            q4_img_hmx_pack_act_64xK_u8_quad_v81(quad_u8,
                                                 j->act_crot[mi] + (size_t)q * 128u, k_pad);
        }
        if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) break;

        /* Step 1b: Thread-9 pure-HMX submit/wait across all n_pairs x n_m64 */
        if (wid == 0u) {
            j->hmx_arg.n_m64 = n_m64;
            int hrc = q4_img_session_hmx_submit(j->sess, img_ocr_conv_hmx_cb, &j->hmx_arg);
            if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(j->sess);
            if (hrc != Q4_OK) __atomic_store_n(&j->hmx_err, hrc, __ATOMIC_RELEASE);
        }
        if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) break;
        if (__atomic_load_n(&j->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        /* Step 1c: Parallel L1D-fused epilogue (+ bias + optional res_add + GELU -> NHWC store) */
        const uint32_t n_epi = j->n_pairs * n_quads;
        for (uint32_t tid = wid; tid < n_epi; tid += nw) {
            const uint32_t pi     = tid / n_quads;
            const uint32_t rem    = tid - pi * n_quads;
            const uint32_t mi     = rem >> 4;
            const uint32_t q      = rem & 15u;
            const uint32_t r0     = mi * 64u + q * 4u;
            if (r0 >= p_cnt) continue;
            const uint32_t n_rows = (p_cnt - r0 >= 4u) ? 4u : (p_cnt - r0);
            const uint32_t ch0    = pi * 64u;
            const uint32_t n_ch   = (C_out - ch0 >= 64u) ? 64u : (C_out - ch0);

            q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(j->out_crot[pi][mi] + (size_t)q * 128u,
                                                  j->sc_w_eff[pi], j->sx + r0, u_quad,
                                                  64u * (uint32_t)sizeof(float), n_rows,
                                                  j->bias_pad + ch0);
            for (uint32_t s = 0u; s < n_rows; s++) {
                float       *u   = u_quad + (size_t)s * 64u;
                float       *dst = j->out_nhwc + (size_t)(p_base + r0 + s) * C_out + ch0;
                if (j->res_nhwc != NULL) {
                    const float *rs = j->res_nhwc + (size_t)(p_base + r0 + s) * C_out + ch0;
                    if ((((uintptr_t)rs) & 127u) == 0u && (n_ch & 31u) == 0u) {
                        q4_hvx_vec_add_f32_v81(u, u, rs, n_ch);
                    } else {
                        for (uint32_t c = 0u; c < n_ch; c++) u[c] += rs[c];
                    }
                }
                q4_img_hvx_gelu_approx_f32_v81(u, u, 64u);
                if (n_ch == 64u && (((uintptr_t)dst) & 127u) == 0u) {
                    q4_img_hvx_copy_row64_nt_v81(dst, u);
                } else {
                    memcpy(dst, u, (size_t)n_ch * sizeof(float));
                }
            }
        }
        if (n_other > 0u && p_base + tile_cap < j->sp_out) {
            if (q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) break;
        }
    }
}

static int img_ocr_stem_conv_q8_hmx(q4_img_session_t *sess,
                                    const float *in_nhwc,
                                    const int8_t *w_nhwc_pad,
                                    const float *sc_raw,
                                    const float *bias_raw,
                                    const float *res_nhwc,
                                    float *out_nhwc,
                                    uint32_t C_in, uint32_t H_in, uint32_t W_in,
                                    uint32_t C_out, uint32_t sh, uint32_t sw) {
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    if (!vtcm || !vtcm->overlay_base || !q4_img_session_hmx_available(sess)) {
        return Q4_ERR_HMX_LOCK;
    }
    const uint32_t H_out    = (H_in + 2u - 3u) / sh + 1u;
    const uint32_t W_out    = (W_in + 2u - 3u) / sw + 1u;
    const uint32_t sp_out   = H_out * W_out;
    const uint32_t n_pairs  = (C_out + 63u) >> 6;
    const uint32_t n_pad64  = n_pairs * 64u;
    const uint32_t k_raw    = C_in * 9u;
    const uint32_t k_pad128 = (k_raw + 127u) & ~127u;
    if (n_pairs == 0u || n_pairs > Q4_IMG_OCR_MAX_N64) return Q4_ERR_INVALID_ARG;

    ocr_conv_vtcm_t *vlay = (ocr_conv_vtcm_t *)ocr_alloc_aligned(64u, sizeof(*vlay));
    if (!vlay) return Q4_ERR_INTERNAL;
    if (!ocr_conv_select_vtcm(vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                              k_pad128, n_pairs, sp_out)) {
        free(vlay);
        return Q4_ERR_OOM_VTCM;
    }

    ocr_conv_hmx_job_t *job = (ocr_conv_hmx_job_t *)ocr_alloc_aligned(128u, sizeof(*job));
    float *sc_pad   = (float *)ocr_alloc_aligned(128u, (size_t)n_pad64 * sizeof(float));
    float *bias_pad = (float *)ocr_alloc_aligned(128u, (size_t)n_pad64 * sizeof(float));
    if (!job || !sc_pad || !bias_pad) {
        free(bias_pad); free(sc_pad); free(job); free(vlay);
        return Q4_ERR_INTERNAL;
    }
    memcpy(sc_pad, sc_raw, (size_t)C_out * sizeof(float));
    if (bias_raw) memcpy(bias_pad, bias_raw, (size_t)C_out * sizeof(float));

    job->sess       = sess;
    job->in_nhwc    = in_nhwc;
    job->w_nhwc_pad = w_nhwc_pad;
    job->sc_pad     = sc_pad;
    job->bias_pad   = bias_pad;
    job->res_nhwc   = res_nhwc;
    job->out_nhwc   = out_nhwc;
    for (uint32_t pi = 0u; pi < n_pairs; pi++) {
        job->wgt_crot[pi]        = vtcm->overlay_base + vlay->off_wgt[pi];
        job->bias_i8[pi]         = (uint32_t *)(vtcm->overlay_base + vlay->off_bias[pi]);
        job->hmx_arg.wgt_crot[pi] = job->wgt_crot[pi];
        job->hmx_arg.bias_i8[pi]  = job->bias_i8[pi];
    }
    for (uint32_t mi = 0u; mi < vlay->n_m64; mi++) {
        job->act_crot[mi]        = vtcm->overlay_base + vlay->off_act[mi];
        job->hmx_arg.act_crot[mi] = job->act_crot[mi];
        for (uint32_t pi = 0u; pi < n_pairs; pi++) {
            job->out_crot[pi][mi]        = vtcm->overlay_base + vlay->off_out[pi][mi];
            job->hmx_arg.out_crot[pi][mi] = job->out_crot[pi][mi];
        }
    }
    job->hmx_arg.n_pairs  = n_pairs;
    job->hmx_arg.k_pad128 = k_pad128;
    job->C_in      = C_in;
    job->H_in      = H_in;
    job->W_in      = W_in;
    job->C_out     = C_out;
    job->H_out     = H_out;
    job->W_out     = W_out;
    job->sp_out    = sp_out;
    job->sh        = sh;
    job->sw        = sw;
    job->k_raw     = k_raw;
    job->k_pad128  = k_pad128;
    job->n_pairs   = n_pairs;
    job->n_m64_max = vlay->n_m64;
    job->hmx_err   = Q4_OK;
    q4_submk_barrier_init(&job->bar);

    q4_img_pool_dispatch(sess, ocr_conv_hmx_worker, job);
    int rc = job->hmx_err;

    free(bias_pad);
    free(sc_pad);
    free(job);
    free(vlay);
    return rc;
}

#endif /* __hexagon__ */

/* =========================================================================
 * 5. Parallel Stem Permute, HVX LayerNorm, & HVX Depthwise Conv1d(k=9)
 * ========================================================================= */

typedef struct {
    const float *bB_nhwc;    /* [h3, w3, c7] */
    float       *dst_tfdim;  /* [w3, c7 * h3] */
    uint32_t     h3, w3, c7;
} ocr_permute_job_t;

static void ocr_permute_worker(void *arg, uint32_t wid, uint32_t nw) {
    const ocr_permute_job_t *j = (const ocr_permute_job_t *)arg;
    const uint32_t fdim = j->c7 * j->h3;
    for (uint32_t t = wid; t < j->w3; t += nw) {
        float *dst = j->dst_tfdim + (size_t)t * fdim;
        for (uint32_t y = 0u; y < j->h3; y++) {
            const float *src = j->bB_nhwc + ((size_t)y * j->w3 + t) * j->c7;
            for (uint32_t c = 0u; c < j->c7; c++) {
                dst[(size_t)c * j->h3 + y] = src[c];
            }
        }
    }
}

typedef struct {
    const float *x;
    const float *gamma;
    const float *gamma_m1; /* gamma - 1.0f for q4_hvx_adaln_mod_f32_v81 */
    const float *beta;
    float       *y;
    uint32_t     rows, dim;
    float        eps;
    int          use_ref;
} ocr_ln_job_t;

static void ocr_ln_worker(void *arg, uint32_t wid, uint32_t nw) {
    const ocr_ln_job_t *j = (const ocr_ln_job_t *)arg;
    const uint32_t D = j->dim;
    for (uint32_t r = wid; r < j->rows; r += nw) {
        const float *xr = j->x + (size_t)r * D;
        float       *yr = j->y + (size_t)r * D;
#ifdef __hexagon__
        if (!j->use_ref && (D & 31u) == 0u) {
            q4_hvx_adaln_mod_f32_v81(yr, xr, j->beta, j->gamma_m1, D, j->eps);
            continue;
        }
#endif
        double sum = 0.0;
        for (uint32_t d = 0u; d < D; d++) sum += (double)xr[d];
        const double mean = sum / (double)D;
        double var = 0.0;
        for (uint32_t d = 0u; d < D; d++) {
            const double df = (double)xr[d] - mean;
            var += df * df;
        }
        const float inv = 1.0f / sqrtf((float)(var / (double)D) + j->eps);
        for (uint32_t d = 0u; d < D; d++) {
            float v = (float)((double)xr[d] - mean) * inv;
            if (j->gamma) v *= j->gamma[d];
            if (j->beta)  v += j->beta[d];
            yr[d] = v;
        }
    }
}

static void ocr_run_layernorm(q4_img_session_t *sess, const float *x,
                              const float *gamma, const float *beta, float *gamma_m1,
                              float *y, uint32_t rows, uint32_t dim, float eps, int use_ref) {
    if (gamma && gamma_m1) {
        for (uint32_t d = 0u; d < dim; d++) gamma_m1[d] = gamma[d] - 1.0f;
    }
    ocr_ln_job_t lj = { x, gamma, gamma ? gamma_m1 : NULL, beta, y, rows, dim, eps, use_ref };
    q4_img_pool_dispatch(sess, ocr_ln_worker, &lj);
}

typedef struct {
    const float *x_bt;   /* [B, T, D] */
    const float *w_9c;   /* [9, D] */
    const float *b_c;    /* [D] or NULL */
    float       *y_bt;   /* [B, T, D] */
    uint32_t     B, T, D;
    int          use_ref;
} ocr_dw1d_job_t;

static void ocr_dw1d_worker(void *arg, uint32_t wid, uint32_t nw) {
    const ocr_dw1d_job_t *j = (const ocr_dw1d_job_t *)arg;
    const uint32_t BT = j->B * j->T;
    const uint32_t T  = j->T;
    const uint32_t D  = j->D;

    for (uint32_t idx = wid; idx < BT; idx += nw) {
        const uint32_t b  = idx / T;
        const uint32_t t  = idx - b * T;
        const float *xb   = j->x_bt + (size_t)b * T * D;
        const float *xc   = xb + (size_t)t * D;
        float       *yo   = j->y_bt + (size_t)idx * D;
#ifdef __hexagon__
        if (!j->use_ref && (D & 31u) == 0u &&
            ((((uintptr_t)xb | (uintptr_t)yo | (uintptr_t)j->w_9c) & 127u) == 0u) &&
            (!j->b_c || (((uintptr_t)j->b_c) & 127u) == 0u)) {
            for (uint32_t c = 0u; c < D; c += 32u) {
                const float *xp[9];
                for (int32_t k = 0; k < 9; k++) {
                    const int32_t st = (int32_t)t + k - 4;
                    xp[k] = (st >= 0 && (uint32_t)st < T)
                          ? (xb + (size_t)st * D + c)
                          : g_ocr_zero32;
                }
                const float *bc = j->b_c ? (j->b_c + c) : g_ocr_zero32;
                q4_img_hvx_ocr_dw1d_tap9_vec32_v81(yo + c, xc + c, bc, xp, j->w_9c + c,
                                                   D * (uint32_t)sizeof(float));
            }
            continue;
        }
#endif
        for (uint32_t c = 0u; c < D; c++) {
            float acc = xc[c] + (j->b_c ? j->b_c[c] : 0.0f);
            for (int32_t k = 0; k < 9; k++) {
                const int32_t st = (int32_t)t + k - 4;
                if (st >= 0 && (uint32_t)st < T) {
                    acc += j->w_9c[(size_t)k * D + c] * xb[(size_t)st * D + c];
                }
            }
            yo[c] = acc;
        }
    }
}

typedef struct {
    float *x;
    size_t n;
} ocr_gelu_ref_job_t;

static void ocr_gelu_ref_worker(void *arg, uint32_t wid, uint32_t nw) {
    const ocr_gelu_ref_job_t *j = (const ocr_gelu_ref_job_t *)arg;
    const size_t chunk = (j->n + nw - 1u) / nw;
    const size_t s0    = (size_t)wid * chunk;
    if (s0 >= j->n) return;
    const size_t s1    = (s0 + chunk < j->n) ? (s0 + chunk) : j->n;
    for (size_t i = s0; i < s1; i++) j->x[i] = ocr_gelu_exact_scalar(j->x[i]);
}

/* =========================================================================
 * 6. Pre-Permute Stem Q8 Weights [C_out, C_in, 3, 3] -> [N_pad64, K_pad128]
 *    (Executed ONCE per batch; amortized over all B=8..30 lines!)
 * ========================================================================= */

typedef struct {
    const int8_t *src_nchw;
    int8_t       *dst_nhwc;
    uint32_t      C_in, C_out, n_pad64, k_pad128;
} ocr_perm_w_job_t;

static void ocr_perm_w_worker(void *arg, uint32_t wid, uint32_t nw) {
    const ocr_perm_w_job_t *j = (const ocr_perm_w_job_t *)arg;
    const uint32_t C_in  = j->C_in;
    const uint32_t k_raw = C_in * 9u;
    for (uint32_t co = wid; co < j->n_pad64; co += nw) {
        int8_t *dst = j->dst_nhwc + (size_t)co * j->k_pad128;
        if (co >= j->C_out) {
            memset(dst, 0, j->k_pad128);
            continue;
        }
        const int8_t *src = j->src_nchw + (size_t)co * k_raw;
        for (uint32_t ky = 0u; ky < 3u; ky++) {
            for (uint32_t kx = 0u; kx < 3u; kx++) {
                const uint32_t k_off = ky * 3u + kx;
                int8_t *dk = dst + (size_t)k_off * C_in;
                for (uint32_t ci = 0u; ci < C_in; ci++) {
                    dk[ci] = src[(size_t)ci * 9u + k_off];
                }
            }
        }
        if (j->k_pad128 > k_raw) {
            memset(dst + k_raw, 0, j->k_pad128 - k_raw);
        }
    }
}

/* =========================================================================
 * 7. Main Entry Point: q4_img_ocr_reader_run()
 * ========================================================================= */

int q4_img_ocr_reader_run(q4_img_session_t *sess, const q4_img_ocr_reader_params_t *p) {
    if (!sess || !p || p->batch_lines == 0u || p->line_height < 8u ||
        (p->line_height & 7u) != 0u || p->w_pad < 4u || (p->w_pad & 3u) != 0u ||
        p->d_model == 0u || (p->d_model & 127u) != 0u || p->n_heads == 0u ||
        (p->d_model % p->n_heads) != 0u || p->n_layers == 0u ||
        p->n_layers > Q4_IMG_OCR_MAX_LAYERS || p->ffn_dim == 0u ||
        (p->ffn_dim & 63u) != 0u || p->ink_va == 0ULL || p->logits_va == 0ULL ||
        p->scratch_va == 0ULL || p->layers_va == 0ULL || p->pos_w_va == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }
    if (__builtin_expect(q4_img_session_is_yielded(sess) != 0, 0)) {
        return Q4_ERR_OOM_VTCM;
    }

    const uint32_t B      = p->batch_lines;
    const uint32_t H      = p->line_height;
    const uint32_t W_pad  = p->w_pad;
    const uint32_t T      = W_pad >> 2;
    const uint32_t BT     = B * T;
    const uint32_t D      = p->d_model;
    const uint32_t nh     = p->n_heads;
    const uint32_t hd     = D / nh;
    const uint32_t FFN    = p->ffn_dim;
    const float    eps    = (p->ln_eps > 0.0f) ? p->ln_eps : 1.0e-5f;
    const int      use_ref  = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    const int      use_sage = (p->flags & Q4_IMG_OP_FLAG_SAGE_INT8_QK) ? 1 : 0;
    const int      skip_stem = (p->flags & Q4_IMG_OCR_FLAG_SKIP_STEM) ? 1 : 0;
    const int      skip_head = (p->flags & Q4_IMG_OCR_FLAG_SKIP_HEAD) ? 1 : 0;

    if (!skip_head && p->n_classes == 0u) return Q4_ERR_INVALID_ARG;
    if (hd != 64u && hd != 128u && !use_ref) return Q4_ERR_INVALID_ARG;

    uint32_t sc[8];
    ocr_resolve_stem_c(p->stem_c, sc);
    if (sc[4] != sc[2] || sc[7] != sc[5]) return Q4_ERR_INVALID_ARG;
    if (!skip_stem) {
        for (uint32_t i = 0u; i < 8u; i++) {
            if (p->stem_w_va[i] == 0ULL) return Q4_ERR_INVALID_ARG;
            if (i > 0u && p->stem_sc_va[i] == 0ULL) return Q4_ERR_INVALID_ARG;
        }
    }

    const size_t min_scr = q4_img_ocr_reader_scratch_bytes(B, H, W_pad, D, FFN, p->stem_c);
    if (min_scr == 0u || (size_t)p->scratch_bytes < min_scr) {
        return Q4_ERR_INVALID_ARG;
    }

    /* Carve 128B-aligned persistent & overlaid Phase A / Phase B arenas out of scratch_va */
    uint8_t *scr_base = (uint8_t *)(uintptr_t)p->scratch_va;
    size_t   off      = 0u;
    float   *z_buf    = (float *)(scr_base + off); off += ocr_align128((size_t)BT * D * sizeof(float));
    float   *z_tmp    = (float *)(scr_base + off); off += ocr_align128((size_t)BT * D * sizeof(float));
    float   *pos_w_9c = (float *)(scr_base + off); off += ocr_align128((size_t)9u * D * sizeof(float));
    float   *gamma_m1 = (float *)(scr_base + off); off += ocr_align128((size_t)D * sizeof(float));
    const size_t off_ovl = off;

    const uint32_t h1   = H >> 1, w1 = W_pad >> 1;
    const uint32_t h2   = H >> 2, w2 = W_pad >> 2;
    const uint32_t h3   = H >> 3, w3 = W_pad >> 2;
    const uint32_t fdim = sc[7] * h3;

    /* Phase A arena layout */
    size_t off_a = off_ovl;
    float *stem_feat = (float *)(scr_base + off_a);
    off_a += ocr_align128((size_t)BT * fdim * sizeof(float));

    size_t max_fm = (size_t)sc[0] * h1 * w1;
    if ((size_t)sc[1] * h1 * w1 > max_fm) max_fm = (size_t)sc[1] * h1 * w1;
    if ((size_t)sc[2] * h2 * w2 > max_fm) max_fm = (size_t)sc[2] * h2 * w2;
    if ((size_t)sc[3] * h2 * w2 > max_fm) max_fm = (size_t)sc[3] * h2 * w2;
    if ((size_t)sc[4] * h2 * w2 > max_fm) max_fm = (size_t)sc[4] * h2 * w2;
    if ((size_t)sc[5] * h3 * w3 > max_fm) max_fm = (size_t)sc[5] * h3 * w3;
    if ((size_t)sc[6] * h3 * w3 > max_fm) max_fm = (size_t)sc[6] * h3 * w3;
    if ((size_t)sc[7] * h3 * w3 > max_fm) max_fm = (size_t)sc[7] * h3 * w3;
    const size_t fm_bytes = ocr_align128(max_fm * sizeof(float));
    float *stem_bA = (float *)(scr_base + off_a); off_a += fm_bytes;
    float *stem_bB = (float *)(scr_base + off_a); off_a += fm_bytes;

    float  *stem0_w_t    = (float *)(scr_base + off_a);
    off_a += ocr_align128((size_t)9u * ((sc[0] + 31u) & ~31u) * sizeof(float));
    int8_t *stem_w_nhwc[8] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL };
    for (uint32_t i = 1u; i < 8u; i++) {
        const uint32_t n_pad64  = (sc[i] + 63u) & ~63u;
        const uint32_t k_pad128 = (sc[i - 1u] * 9u + 127u) & ~127u;
        stem_w_nhwc[i] = (int8_t *)(scr_base + off_a);
        off_a += ocr_align128((size_t)n_pad64 * (size_t)k_pad128);
    }

    /* Phase B arena layout (starts at off_ovl once proj completes!) */
    const size_t qkv_one_b = ocr_align128((size_t)BT * D * sizeof(float));
    float *q_buf  = (float *)(scr_base + off_ovl + 0u * qkv_one_b);
    float *k_buf  = (float *)(scr_base + off_ovl + 1u * qkv_one_b);
    float *v_buf  = (float *)(scr_base + off_ovl + 2u * qkv_one_b);
    float *ff_buf = (float *)(scr_base + off_ovl); /* overlaid cleanly with Q/K/V */

    const float    *ink_all    = (const float    *)(uintptr_t)p->ink_va;
    const uint32_t *valid_lens = (p->valid_lens_va != 0ULL)
                               ? (const uint32_t *)(uintptr_t)p->valid_lens_va : NULL;
    const uint32_t  base_op_f  = use_ref ? Q4_IMG_OP_FLAG_REF_C : 0u;
    int rc = Q4_OK;

    /* =====================================================================
     * Stage 1: 8-Conv Q8 CNN Stem (NHWC zero-transpose, VTCM-tiled HMX)
     * ===================================================================== */
    const float *proj_in = NULL;
    if (skip_stem) {
        proj_in = ink_all;
    } else {
        /* Pre-transpose stem.0 FP32 [c0, 9] -> [9, align32(c0)] & stem.1..7 Q8 -> NHWC padded ONCE */
        const int use_hmx_stem =
#ifdef __hexagon__
            (!use_ref && q4_img_session_hmx_available(sess)) ? 1 : 0;
#else
            0;
#endif
        if (use_hmx_stem) {
            const float   *w0 = (const float *)(uintptr_t)p->stem_w_va[0];
            const uint32_t c0_pad = (sc[0] + 31u) & ~31u;
            memset(stem0_w_t, 0, (size_t)9u * c0_pad * sizeof(float));
            for (uint32_t co = 0u; co < sc[0]; co++) {
                for (uint32_t k = 0u; k < 9u; k++) {
                    stem0_w_t[(size_t)k * c0_pad + co] = w0[(size_t)co * 9u + k];
                }
            }
            for (uint32_t i = 1u; i < 8u; i++) {
                const uint32_t n_pad64  = (sc[i] + 63u) & ~63u;
                const uint32_t k_pad128 = (sc[i - 1u] * 9u + 127u) & ~127u;
                ocr_perm_w_job_t pwj = {
                    (const int8_t *)(uintptr_t)p->stem_w_va[i],
                    stem_w_nhwc[i], sc[i - 1u], sc[i], n_pad64, k_pad128
                };
                q4_img_pool_dispatch(sess, ocr_perm_w_worker, &pwj);
            }
        }

        /* Prepare 128B-aligned bias for stem.0 if needed */
        float b0_pad[64] __attribute__((aligned(128)));
        memset(b0_pad, 0, sizeof(b0_pad));
        if (p->stem_b_va[0] != 0ULL && sc[0] <= 64u) {
            memcpy(b0_pad, (const float *)(uintptr_t)p->stem_b_va[0], (size_t)sc[0] * sizeof(float));
        }

        const struct {
            uint32_t c_in_idx; /* 0xFF => 1 */
            uint32_t h_in, w_in, sh, sw;
            int      in_is_bA; /* 1=bA, 0=bB, -1=ink */
            int      out_is_bA;/* 1=bA, 0=bB */
            int      res_is_bA;/* 1=bA, 0=bB, -1=none */
        } stem_cfg[8] = {
            { 0xFFu, H,  W_pad, 2u, 2u, -1, 1, -1 }, /* stem.0:    1->32   s=(2,2) -> bA */
            { 0u,    h1, w1,    1u, 1u,  1, 0, -1 }, /* stem.3:   32->64   s=(1,1) -> bB */
            { 1u,    h1, w1,    2u, 2u,  0, 1, -1 }, /* stem.6:   64->96   s=(2,2) -> bA */
            { 2u,    h2, w2,    1u, 1u,  1, 0, -1 }, /* stem.9.a0: 96->96  s=(1,1) -> bB */
            { 3u,    h2, w2,    1u, 1u,  0, 1,  1 }, /* stem.9.a3: 96->96  s=(1,1) +bA -> bA */
            { 4u,    h2, w2,    2u, 1u,  1, 0, -1 }, /* stem.10:   96->128 s=(2,1) -> bB */
            { 5u,    h3, w3,    1u, 1u,  0, 1, -1 }, /* stem.13.a0:128->128 s=(1,1)-> bA */
            { 6u,    h3, w3,    1u, 1u,  1, 0,  0 }, /* stem.13.a3:128->128 +bB -> bB */
        };

        for (uint32_t b = 0u; b < B && rc == Q4_OK; b++) {
            if (q4_img_session_should_yield(sess)) return Q4_IMG_ERR_PREEMPTED;
            const float *ink_b = ink_all + (size_t)b * H * W_pad;

            for (uint32_t ci = 0u; ci < 8u && rc == Q4_OK; ci++) {
                const uint32_t c_in  = (stem_cfg[ci].c_in_idx == 0xFFu) ? 1u : sc[stem_cfg[ci].c_in_idx];
                const uint32_t c_out = sc[ci];
                const float *in_p    = (stem_cfg[ci].in_is_bA < 0) ? ink_b
                                     : (stem_cfg[ci].in_is_bA ? stem_bA : stem_bB);
                float       *out_p   = stem_cfg[ci].out_is_bA ? stem_bA : stem_bB;
                const float *res_p   = (stem_cfg[ci].res_is_bA < 0) ? NULL
                                     : (stem_cfg[ci].res_is_bA ? stem_bA : stem_bB);
                const float *bias_p  = p->stem_b_va[ci] ? (const float *)(uintptr_t)p->stem_b_va[ci] : NULL;

                int done_hmx = 0;
#ifdef __hexagon__
                if (use_hmx_stem) {
                    if (ci == 0u && c_out == 32u) {
                        ocr_stem0_hvx_job_t s0j = {
                            in_p, stem0_w_t, b0_pad, out_p,
                            stem_cfg[0].h_in, stem_cfg[0].w_in, h1, w1, c_out
                        };
                        q4_img_pool_dispatch(sess, ocr_stem0_hvx_worker, &s0j);
                        done_hmx = 1;
                    } else if (ci > 0u) {
                        const float *sc_p = (const float *)(uintptr_t)p->stem_sc_va[ci];
                        int crc = img_ocr_stem_conv_q8_hmx(sess, in_p, stem_w_nhwc[ci], sc_p,
                                                           bias_p, res_p, out_p,
                                                           c_in, stem_cfg[ci].h_in, stem_cfg[ci].w_in,
                                                           c_out, stem_cfg[ci].sh, stem_cfg[ci].sw);
                        if (crc == Q4_OK) {
                            done_hmx = 1;
                        } else if (crc != Q4_ERR_HMX_LOCK && crc != Q4_ERR_OOM_VTCM) {
                            rc = crc;
                            break;
                        }
                    }
                }
#endif
                if (!done_hmx) {
                    const uint32_t ho = (stem_cfg[ci].h_in + 2u - 3u) / stem_cfg[ci].sh + 1u;
                    const uint32_t wo = (stem_cfg[ci].w_in + 2u - 3u) / stem_cfg[ci].sw + 1u;
                    ocr_conv_ref_job_t rj = {
                        in_p, (const void *)(uintptr_t)p->stem_w_va[ci],
                        (ci > 0u) ? (const float *)(uintptr_t)p->stem_sc_va[ci] : NULL,
                        bias_p, res_p, out_p,
                        c_in, stem_cfg[ci].h_in, stem_cfg[ci].w_in,
                        c_out, ho, wo, stem_cfg[ci].sh, stem_cfg[ci].sw, (ci > 0u) ? 1 : 0
                    };
                    q4_img_pool_dispatch(sess, ocr_conv_ref_worker, &rj);
                }
            }
            if (rc != Q4_OK) break;

            /* Permute stem_bB [h3, w3, c7] NHWC -> stem_feat[b] [w3, c7 * h3] */
            ocr_permute_job_t pj = {
                stem_bB, stem_feat + (size_t)b * T * fdim, h3, w3, sc[7]
            };
            q4_img_pool_dispatch(sess, ocr_permute_worker, &pj);
        }
        if (rc != Q4_OK) return rc;
        proj_in = stem_feat;
    }

    if (q4_img_session_should_yield(sess)) return Q4_IMG_ERR_PREEMPTED;

    /* =====================================================================
     * Stage 2: Linear proj [BT, fdim] -> z_tmp [BT, D] + DW Conv1d(k=9) pos
     * ===================================================================== */
    {
        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w        = p->w_proj;
        gp.x_va     = (uint64_t)(uintptr_t)proj_in;
        gp.y_va     = (uint64_t)(uintptr_t)z_tmp;
        gp.m_tokens = BT;
        gp.y_stride = D;
        gp.flags    = base_op_f;
        rc = q4_img_gemm_run_ovsc(sess, &gp, NULL, 0u, p->proj_sc_va);
        if (rc != Q4_OK) return rc;
    }

    /* Transpose pos.w [D, 9] -> [9, D] (or copy directly if POS_W_9C set) */
    {
        const float *pw = (const float *)(uintptr_t)p->pos_w_va;
        if ((p->flags & Q4_IMG_OCR_FLAG_POS_W_9C) != 0u) {
            memcpy(pos_w_9c, pw, (size_t)9u * D * sizeof(float));
        } else {
            for (uint32_t c = 0u; c < D; c++) {
                for (uint32_t k = 0u; k < 9u; k++) {
                    pos_w_9c[(size_t)k * D + c] = pw[(size_t)c * 9u + k];
                }
            }
        }
        ocr_dw1d_job_t dj = {
            z_tmp, pos_w_9c,
            p->pos_b_va ? (const float *)(uintptr_t)p->pos_b_va : NULL,
            z_buf, B, T, D, use_ref
        };
        q4_img_pool_dispatch(sess, ocr_dw1d_worker, &dj);
    }

    /* =====================================================================
     * Stage 3: 6-Layer Pre-LN Transformer Encoder (HMX U8xS8 + hd=64 Attn)
     * ===================================================================== */
    const q4_img_ocr_enc_layer_t *layers =
        (const q4_img_ocr_enc_layer_t *)(uintptr_t)p->layers_va;

    for (uint32_t l = 0u; l < p->n_layers && rc == Q4_OK; l++) {
        if (q4_img_session_should_yield(sess)) return Q4_IMG_ERR_PREEMPTED;
        const q4_img_ocr_enc_layer_t *el = &layers[l];

        /* 3a. Pre-LN1: z -> z_tmp */
        ocr_run_layernorm(sess, z_buf,
                          el->norm1_w_va ? (const float *)(uintptr_t)el->norm1_w_va : NULL,
                          el->norm1_b_va ? (const float *)(uintptr_t)el->norm1_b_va : NULL,
                          gamma_m1, z_tmp, BT, D, eps, use_ref);

        /* 3b. Fused QKV projection split directly into Q[BT,D], K[BT,D], V[BT,D] (0 pack_kv!) */
        {
            q4_img_gemm_params_t gp;
            memset(&gp, 0, sizeof(gp));
            gp.w        = el->w_in_proj;
            gp.x_va     = (uint64_t)(uintptr_t)z_tmp;
            gp.m_tokens = BT;
            gp.flags    = base_op_f;
            float *ys[3] = { q_buf, k_buf, v_buf };
            rc = q4_img_gemm_run_ovsc(sess, &gp, ys, D, el->in_proj_sc_va);
            if (rc != Q4_OK) break;
        }

        /* 3c. Per-line MHA (native head_dim=64 VTCM-resident SageAttention / FP16 FlashAttn!) */
        for (uint32_t b = 0u; b < B && rc == Q4_OK; b++) {
            uint32_t vl = valid_lens ? valid_lens[b] : T;
            if (vl == 0u) vl = 1u;
            if (vl > T)   vl = T;
            q4_img_attn_params_t ap;
            memset(&ap, 0, sizeof(ap));
            ap.q_va       = (uint64_t)(uintptr_t)(q_buf + (size_t)b * T * D);
            ap.k_va       = (uint64_t)(uintptr_t)(k_buf + (size_t)b * T * D);
            ap.v_va       = (uint64_t)(uintptr_t)(v_buf + (size_t)b * T * D);
            ap.o_va       = (uint64_t)(uintptr_t)(z_tmp + (size_t)b * T * D);
            ap.n_q        = T;
            ap.n_kv       = vl;
            ap.n_heads    = nh;
            ap.n_kv_heads = nh;
            ap.head_dim   = hd;
            ap.mode       = Q4_IMG_ATTN_FULL;
            ap.attn_scale = 1.0f / sqrtf((float)hd);
            ap.flags      = base_op_f | (use_sage ? Q4_IMG_OP_FLAG_SAGE_INT8_QK : 0u);
            rc = q4_img_attn_run_ex(sess, &ap, NULL, D);
        }
        if (rc != Q4_OK) break;

        /* 3d. out_proj + fused residual add into z_buf */
        {
            q4_img_gemm_params_t gp;
            memset(&gp, 0, sizeof(gp));
            gp.w        = el->w_out_proj;
            gp.x_va     = (uint64_t)(uintptr_t)z_tmp;
            gp.y_va     = (uint64_t)(uintptr_t)z_buf;
            gp.m_tokens = BT;
            gp.y_stride = D;
            gp.flags    = base_op_f | Q4_IMG_OP_FLAG_ACCUM_Y;
            rc = q4_img_gemm_run_ovsc(sess, &gp, NULL, 0u, el->out_proj_sc_va);
            if (rc != Q4_OK) break;
        }

        if (q4_img_session_should_yield(sess)) return Q4_IMG_ERR_PREEMPTED;

        /* 3e. Pre-LN2: z -> z_tmp */
        ocr_run_layernorm(sess, z_buf,
                          el->norm2_w_va ? (const float *)(uintptr_t)el->norm2_w_va : NULL,
                          el->norm2_b_va ? (const float *)(uintptr_t)el->norm2_b_va : NULL,
                          gamma_m1, z_tmp, BT, D, eps, use_ref);

        /* 3f. FFN lin1: HMX L1D-fused gelu_approx (or exact erf-GELU on REF_C!) */
        {
            q4_img_gemm_params_t gp;
            memset(&gp, 0, sizeof(gp));
            gp.w        = el->w_lin1;
            gp.x_va     = (uint64_t)(uintptr_t)z_tmp;
            gp.y_va     = (uint64_t)(uintptr_t)ff_buf;
            gp.m_tokens = BT;
            gp.y_stride = FFN;
            gp.flags    = use_ref ? Q4_IMG_OP_FLAG_REF_C : Q4_IMG_OP_FLAG_GELU_APPROX;
            rc = q4_img_gemm_run_ovsc(sess, &gp, NULL, 0u, el->lin1_sc_va);
            if (rc != Q4_OK) break;
            if (use_ref) {
                ocr_gelu_ref_job_t gj = { ff_buf, (size_t)BT * FFN };
                q4_img_pool_dispatch(sess, ocr_gelu_ref_worker, &gj);
            }
        }

        /* 3g. FFN lin2 + fused residual add into z_buf */
        {
            q4_img_gemm_params_t gp;
            memset(&gp, 0, sizeof(gp));
            gp.w        = el->w_lin2;
            gp.x_va     = (uint64_t)(uintptr_t)ff_buf;
            gp.y_va     = (uint64_t)(uintptr_t)z_buf;
            gp.m_tokens = BT;
            gp.y_stride = D;
            gp.flags    = base_op_f | Q4_IMG_OP_FLAG_ACCUM_Y;
            rc = q4_img_gemm_run_ovsc(sess, &gp, NULL, 0u, el->lin2_sc_va);
            if (rc != Q4_OK) break;
        }
    }
    if (rc != Q4_OK) return rc;
    if (q4_img_session_should_yield(sess)) return Q4_IMG_ERR_PREEMPTED;

    /* =====================================================================
     * Stage 4: Final LayerNorm + CTC Head [BT, n_classes]
     * ===================================================================== */
    float *ln_dst = skip_head ? (float *)(uintptr_t)p->logits_va : z_tmp;
    ocr_run_layernorm(sess, z_buf,
                      p->norm_w_va ? (const float *)(uintptr_t)p->norm_w_va : NULL,
                      p->norm_b_va ? (const float *)(uintptr_t)p->norm_b_va : NULL,
                      gamma_m1, ln_dst, BT, D, eps, use_ref);
    if (skip_head) return Q4_OK;

    {
        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w        = p->w_head;
        gp.x_va     = (uint64_t)(uintptr_t)z_tmp;
        gp.y_va     = p->logits_va;
        gp.m_tokens = BT;
        gp.y_stride = p->n_classes;
        gp.flags    = base_op_f;
        rc = q4_img_gemm_run_ovsc(sess, &gp, NULL, 0u, p->head_sc_va);
    }
    return rc;
}
