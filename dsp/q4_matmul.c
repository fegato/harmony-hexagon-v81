/* SPDX-License-Identifier: Apache-2.0 */
/* q4_matmul.c - Unified parallel matrix-vector & matrix-matrix dispatcher.
 *   Stage 1: Exact scalar C11 reference (Q4_STEP_FLAG_REF_C_KERNELS) — 0-bit-diff parity.
 *   Stage 2: Deep-HMX FP16 K<=1024-chained GEMM (:deep, 26.97 TFLOPS) for batch_k >= 16
 *            with direct HVX 0-ULP magic-bias unpack & single-insn vdeal(-2) unpack.
 *   Stage 3: 8-thread Hexagon v81 HVX .S kernels — ZERO scalar fallback on:
 *            - Native Harmony Q4_LAYOUT_HVX_TILE32 (Q8/W6/W4/W3/W2_G64, W1_SIGN)
 *              incl. dense, MoE, shared, lm_head, shortlist rerank, HMX tail rows,
 *              MTP blk.40 fused eh_proj column slices, and DFlash2 (B=8).
 *            - Uncompressed F32, BF16 (exact qf32 w/ FP32 acts!), F16.
 *            - Legacy GGML HVX_PLANAR & GGML_RAW: Q8_0, Q4_0, IQ4_NL, IQ4_XS,
 *              Q4_K, Q5_K, Q6_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S.
 *   Safety:  Supports Q4_STEP_FLAG_NOP_PERTURB conservative timing variant (#23 3d).
 *            NO qf32 branch PHIs in C code (#34016 erratum).
 *            Tracks non-ref scalar fallbacks via ctx->{scalar,tile32_scalar}_fallbacks
 *            exported in q4_prof_t.{scalar_fallbacks,tile32_scalar_fallbacks}.
 */
#include "q4_dsp_internal.h"
#include "q4_fitq_v81.h"
#include "q4_act_l1d.h"
#ifndef __hexagon__
#include "../hw_quant/v4/fitq_ref.h"
#endif
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

static inline float q4_exp2_neg_i32(int32_t bias) {
    if (bias == 0) return 1.0f;
    int32_t e = 127 - bias;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    uint32_t u = (uint32_t)e << 23;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float q4_exp2_neg(int8_t bias) {
    return q4_exp2_neg_i32((int32_t)bias);
}

#ifdef __hexagon__
#include <hexagon_types.h>
#include <hexagon_protos.h>

/* ROADMAP C3 / NG-ISA-01: Dispatch directly to zero-spill, zero-NG-ISA-01,
 * zero-scalar-divide bare-metal HVX .S quantizers in dsp/asm/hvx_elem_v81.S! */
static void q4_hvx_quant_q8_g512_pack(const float *x, uint32_t k, uint32_t *x_pack_out, float *d_out) {
    if (k >= 512u && (k & 511u) == 0u) {
        q4_hvx_quant_q8_g512_pack_v81(x, k, x_pack_out, d_out);
    } else if (k >= 512u) {
        q4_quantize_q8_g512_pack(x, k, x_pack_out, d_out);
    }
}

static void q4_hvx_quant_q8_g64(const float *x, uint32_t k, int8_t *q_out,
                                float *d_out, int32_t *sum_out) {
    const uint32_t ng = k >> 6;
    const uint32_t ng_even = ng & ~1u;
    if (ng_even > 0u) {
        q4_hvx_quant_q8_g64_v81(x, ng_even << 6, q_out, d_out, sum_out);
    }
    if (ng_even < ng) {
        q4_quantize_q8_g64_ref(x + (size_t)ng_even * 64u, 64u,
                               q_out + (size_t)ng_even * 64u,
                               d_out + ng_even, sum_out + ng_even);
    }
}

static inline uint16_t rd_u16_m(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t rd_u32_m(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void get_scale_min_k4_m(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = (uint8_t)(q[j] & 63u);
        *m = (uint8_t)(q[j + 4] & 63u);
    } else {
        *d = (uint8_t)((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)   | ((q[j] >> 6) << 4));
    }
}

static inline uint16_t q4_clamp_f32_to_f16(float v) {
    /* Clamp FP16 inputs below +/-65504 per llama.cpp#32198 erratum. */
    if (v >  65500.0f) v =  65500.0f;
    if (v < -65500.0f) v = -65500.0f;
    return q4_f32_to_f16_bits(v);
}

static inline uint64_t q4_sm64_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline void q4_note_scalar_fallback(q4_engine_ctx_t *ctx, uint8_t layout_mode,
                                           uint16_t qtype, uint32_t count) {
    if (!ctx || count == 0u) return;
    if (layout_mode == Q4_LAYOUT_HVX_TILE32 ||
        layout_mode == Q4_LAYOUT_HVX_TRELLIS32 ||
        qtype == Q4_QT_HVX_W1_SIGN) {
        __atomic_fetch_add(&ctx->tile32_scalar_fallbacks, count, __ATOMIC_RELAXED);
    } else {
        __atomic_fetch_add(&ctx->scalar_fallbacks, count, __ATOMIC_RELAXED);
    }
}

/* Fast 128B-aligned HVX FWHT-64 (supports canonical/SplitMix64 Rademacher & Rudin-Shapiro signs). */
void q4_fwht64_apply_hvx(float *x, uint32_t k_cols, uint32_t tflags, uint32_t fwht_seed) {
    static uint32_t rs_mask[64] __attribute__((aligned(128)));
    static uint32_t cn_mask[64] __attribute__((aligned(128)));
    /* 0 = uninit, 1 = initializing, 2 = ready (lock-free CAS safe under concurrent wid 4..7!) */
    static int masks_state = 0;
    if (__builtin_expect(__atomic_load_n(&masks_state, __ATOMIC_ACQUIRE) != 2, 0)) {
        int expected = 0;
        if (__atomic_compare_exchange_n(&masks_state, &expected, 1, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            for (uint32_t i = 0u; i < 64u; i++) {
                rs_mask[i] = (__builtin_popcount(i & (i >> 1)) & 1) ? 0x80000000u : 0u;
                cn_mask[i] = ((Q4_FWHT_SIGN_LO >> i) & 1ULL)        ? 0x80000000u : 0u;
            }
            __atomic_store_n(&masks_state, 2, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&masks_state, __ATOMIC_ACQUIRE) != 2) {
                __asm__ volatile("pause(#4)" ::: "memory");
            }
        }
    }
    const uint32_t *mask_ptr = NULL;
    uint32_t sm[64] __attribute__((aligned(128)));
    if (tflags & Q4_TFLAG_FWHT_RUDIN_SHAPIRO) {
        mask_ptr = rs_mask;
    } else if ((tflags & Q4_TFLAG_FWHT_SIGNS) && fwht_seed == Q4_FWHT_SEED_CANONICAL) {
        mask_ptr = cn_mask;
    } else if ((tflags & Q4_TFLAG_FWHT_SIGNS) && fwht_seed != 0u) {
        uint64_t st = (uint64_t)fwht_seed;
        for (uint32_t i = 0u; i < 64u; i++) {
            sm[i] = (q4_sm64_next(&st) & 1ULL) ? 0x80000000u : 0u;
        }
        mask_ptr = sm;
    }
    if (((uintptr_t)x & 127u) == 0u) {
        q4_hvx_fwht64_sign_f32_v81(x, x, mask_ptr, k_cols >> 6);
        return;
    }
    if (mask_ptr) {
        HVX_Vector m0 = *(const HVX_Vector *)(mask_ptr + 0u);
        HVX_Vector m1 = *(const HVX_Vector *)(mask_ptr + 32u);
        HVX_Vector *vx = (HVX_Vector *)x;
        const uint32_t nblk = k_cols >> 6;
        for (uint32_t b = 0u; b < nblk; b++) {
            vx[2u * b + 0u] = Q6_V_vxor_VV(vx[2u * b + 0u], m0);
            vx[2u * b + 1u] = Q6_V_vxor_VV(vx[2u * b + 1u], m1);
        }
    }
    q4_hvx_fwht64_f32_v81(x, k_cols >> 6);
}

static inline int q4_can_tile32_slice(uint16_t qtype, uint8_t layout_mode,
                                      const uint8_t *base, uint32_t K,
                                      uint32_t c_start, uint32_t c_count) {
    if (layout_mode != Q4_LAYOUT_HVX_TILE32 || !base || c_count == 0u) return 0;
    if (((uintptr_t)base & 127u) != 0u) return 0;
    if (c_start + c_count > K) return 0;
    if (q4_tile32_bytes(qtype, K) == 0u) return 0;
    if (qtype == Q4_QT_HVX_Q8_G64 || qtype == Q4_QT_HVX_W4_G64) {
        return ((c_start & 255u) == 0u && (c_count & 255u) == 0u) ? 1 : 0;
    }
    return ((c_start & 511u) == 0u && (c_count & 511u) == 0u) ? 1 : 0;
}

static inline int q4_can_trellis32_i8(uint16_t qtype, uint8_t layout_mode,
                                      const uint8_t *base, uint32_t K,
                                      uint32_t c_start, uint32_t c_count) {
    if (layout_mode != Q4_LAYOUT_HVX_TRELLIS32 || !base || c_count == 0u) return 0;
    if (!q4_qtype_is_fnt_i8(qtype)) return 0;
    if (((uintptr_t)base & 63u) != 0u) return 0;
    if ((K & 511u) != 0u || c_start != 0u || c_count != K) return 0;
    return (q4_trellis32_tile_bytes(qtype) > 0u) ? 1 : 0;
}

static inline int q4_can_legacy_hvx_slice(uint16_t qtype, uint8_t layout_mode,
                                          const uint32_t *plane_off, uint32_t K,
                                          uint32_t c_start, uint32_t c_count,
                                          int has_vtcm) {
    if (layout_mode != Q4_LAYOUT_HVX_PLANAR && layout_mode != Q4_LAYOUT_GGML_RAW) return 0;
    if (layout_mode == Q4_LAYOUT_HVX_PLANAR && !plane_off) return 0;
    if (c_count == 0u || c_start + c_count > K) return 0;
    if ((K & 255u) != 0u || (c_start & 255u) != 0u || (c_count & 255u) != 0u) return 0;
    switch (qtype) {
        case Q4_QT_Q8_0:
        case Q4_QT_Q4_0:
        case Q4_QT_IQ4_NL:
        case Q4_QT_IQ4_XS:
        case Q4_QT_Q4_K:
        case Q4_QT_Q5_K:
        case Q4_QT_Q6_K:
            return 1;
        case Q4_QT_IQ3_S:
        case Q4_QT_IQ3_XXS:
        case Q4_QT_IQ2_S:
        case Q4_QT_IQ2_XS:
        case Q4_QT_IQ2_XXS:
        case Q4_QT_IQ1_M:
        case Q4_QT_IQ1_S:
            return has_vtcm ? 1 : 0;
        default:
            return 0;
    }
}

static inline void q4_store_row_batch(float *Y, uint32_t y_stride, uint32_t r_out,
                                      uint32_t batch_k, const float *acc,
                                      float mul, int accumulate) {
    if (accumulate) {
        for (uint32_t t = 0u; t < batch_k; t++) {
            Y[(size_t)t * y_stride + r_out] += acc[t] * mul;
        }
    } else {
        for (uint32_t t = 0u; t < batch_k; t++) {
            Y[(size_t)t * y_stride + r_out] = acc[t] * mul;
        }
    }
}

/* Helper: check whether ptr lies outside VTCM so l2fetch only targets DDR lines. */
static inline int q4_ptr_is_ddr(const q4_vtcm_arena_t *vtcm, const void *ptr) {
    if (!ptr) return 0;
    if (!vtcm || !vtcm->raw_ptr || vtcm->raw_size == 0u) return 1;
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t b = (uintptr_t)vtcm->raw_ptr;
    return (p < b || p >= b + (uintptr_t)vtcm->raw_size) ? 1 : 0;
}

/* C7 (NG-HW-08): Hot-loop l2fetch disabled (prevents L2/AXI prefetch contention). */
static inline void q4_prefetch_tile32_row(uint16_t qtype, const uint8_t *base,
                                          uint32_t row_idx, uint32_t K,
                                          uint32_t c_start, uint32_t c_count) {
    (void)qtype; (void)base; (void)row_idx; (void)K; (void)c_start; (void)c_count;
}

/* 0-ULP bit-exact non-FTZ IEEE-754 FP16->FP32 with single-cycle normal fast path
 * (exp5 in 1..30 -> 3 integer ALU ops; subnormal/0/Inf/NaN fall back to exact ref!). */
static inline float q4_f16_to_f32_fast(uint16_t h) {
    uint32_t e = (uint32_t)(h & 0x7C00u);
    if (__builtin_expect((uint32_t)(e - 0x0400u) < 0x7800u, 1)) {
        uint32_t u = (((uint32_t)(h & 0x8000u)) << 16) |
                     ((((uint32_t)(h & 0x7FFFu)) << 13) + 0x38000000u);
        float f;
        memcpy(&f, &u, 4);
        return f;
    }
    return q4_f16_to_f32_bits(h);
}

/* Vectorized group-64 FP16-scale + bias-correction combiner over a full row slice.
 * Uses q4_hvx_scale_dot_g64_32_v81 (0-ULP non-FTZ integer+Sterbenz FP16) whenever
 * ng_x is 32 (K=2048) or an even multiple of 32 (K=4096, 8192) and inputs are aligned;
 * fast 4-way unrolled normal FP16 path for small ng_x (e.g. w_up K=256 ng_x=4, down K=512 ng_x=8)! */
static inline float q4_combine_t32_g64_row(const int32_t *dots, const int32_t *xs,
                                           const uint8_t *sr_cur, const float *xd,
                                           int32_t bias_c, uint32_t ng_x,
                                           int8_t scale_exp_bias) {
    if (scale_exp_bias >= 0 && ng_x >= 32u && (ng_x & 31u) == 0u &&
        ((uintptr_t)dots & 127u) == 0u && ((uintptr_t)xd & 127u) == 0u &&
        (bias_c == 0 || ((uintptr_t)xs & 127u) == 0u)) {
        uint32_t nv32 = ng_x >> 5;
        if (((uintptr_t)sr_cur & 63u) == 0u) {
            if (nv32 == 1u) {
                const uint16_t *sr128 = (const uint16_t *)((uintptr_t)sr_cur & ~(uintptr_t)127u);
                uint32_t hi = (((uintptr_t)sr_cur & 64u) != 0u) ? 0x80000000u : 0u;
                return q4_hvx_scale_dot_g64_32_v81(dots, xs, sr128, xd, bias_c, 1u | hi);
            }
            if ((nv32 & 1u) == 0u && ((uintptr_t)sr_cur & 127u) == 0u) {
                return q4_hvx_scale_dot_g64_32_v81(dots, xs, (const uint16_t *)sr_cur, xd, bias_c, nv32);
            }
            /* Arm 10: Odd nv32 (e.g. DFlash2 down_proj K=6144 nv32=3, fc K=10240 nv32=5!) or 64B-mod-128
             * row scale pointers — decompose into aligned HVX calls (kills 31.5M scalar-VTCM stalls/draft!). */
            float total = 0.0f;
            uint32_t g = 0u, rem = nv32;
            if (((uintptr_t)sr_cur & 64u) != 0u) {
                const uint16_t *sr128 = (const uint16_t *)(sr_cur - 64u);
                total += q4_hvx_scale_dot_g64_32_v81(dots, xs, sr128, xd, bias_c, 1u | 0x80000000u);
                g += 32u; sr_cur += 64u; rem -= 1u;
            }
            uint32_t ev = rem & ~1u;
            if (ev > 0u) {
                total += q4_hvx_scale_dot_g64_32_v81(dots + g, xs ? (xs + g) : NULL,
                                                     (const uint16_t *)sr_cur, xd + g, bias_c, ev);
                g += ev * 32u; sr_cur += (size_t)ev * 64u; rem -= ev;
            }
            if (rem > 0u) {
                total += q4_hvx_scale_dot_g64_32_v81(dots + g, xs ? (xs + g) : NULL,
                                                     (const uint16_t *)sr_cur, xd + g, bias_c, 1u);
            }
            return total;
        }
    }
    const uint16_t *sr16 = (const uint16_t *)sr_cur;
    if (ng_x == 4u && (((uintptr_t)sr_cur & 1u) == 0u)) {
        float w0 = q4_f16_to_f32_fast(sr16[0]) * xd[0];
        float w1 = q4_f16_to_f32_fast(sr16[1]) * xd[1];
        float w2 = q4_f16_to_f32_fast(sr16[2]) * xd[2];
        float w3 = q4_f16_to_f32_fast(sr16[3]) * xd[3];
        if (bias_c == 0) {
            return (w0 * (float)dots[0] + w1 * (float)dots[1]) +
                   (w2 * (float)dots[2] + w3 * (float)dots[3]);
        }
        return (w0 * (float)(2 * dots[0] - bias_c * xs[0]) +
                w1 * (float)(2 * dots[1] - bias_c * xs[1])) +
               (w2 * (float)(2 * dots[2] - bias_c * xs[2]) +
                w3 * (float)(2 * dots[3] - bias_c * xs[3]));
    }
    float sum0 = 0.0f, sum1 = 0.0f;
    uint32_t s = 0u;
    if (bias_c == 0) {
        for (; s + 2u <= ng_x; s += 2u) {
            float sw0 = q4_f16_to_f32_fast(rd_u16_m(sr_cur + 2u * s));
            float sw1 = q4_f16_to_f32_fast(rd_u16_m(sr_cur + 2u * (s + 1u)));
            sum0 += (sw0 * xd[s])      * (float)dots[s];
            sum1 += (sw1 * xd[s + 1u]) * (float)dots[s + 1u];
        }
        for (; s < ng_x; s++) {
            float sw = q4_f16_to_f32_fast(rd_u16_m(sr_cur + 2u * s));
            sum0 += (sw * xd[s]) * (float)dots[s];
        }
    } else {
        for (; s + 2u <= ng_x; s += 2u) {
            float sw0 = q4_f16_to_f32_fast(rd_u16_m(sr_cur + 2u * s));
            float sw1 = q4_f16_to_f32_fast(rd_u16_m(sr_cur + 2u * (s + 1u)));
            sum0 += (sw0 * xd[s])      * (float)(2 * dots[s]      - bias_c * xs[s]);
            sum1 += (sw1 * xd[s + 1u]) * (float)(2 * dots[s + 1u] - bias_c * xs[s + 1u]);
        }
        for (; s < ng_x; s++) {
            float sw = q4_f16_to_f32_fast(rd_u16_m(sr_cur + 2u * s));
            sum0 += (sw * xd[s]) * (float)(2 * dots[s] - bias_c * xs[s]);
        }
    }
    return sum0 + sum1;
}

/* Wave 3C-2 (D4): 1x-unpack batched W6_G64 dot for nr=2..8 (0-ULP bit-exact to nr=1 HVX!).
 * Out-of-line so caller frames stay well below --max-frame-bytes 4096. */
static __attribute__((noinline)) void q4_dot_t32_w6_k2048_batch_hvx(
    const uint8_t *l4, const uint8_t *h2, const uint8_t *sr,
    uint32_t c_start, uint32_t c_count, int8_t scale_exp_bias,
    const int8_t *Xq, const float *Xd, const int32_t *Xsum,
    uint32_t batch_k, uint8_t *scratch_512, float *acc_out) {
    const uint32_t ng_x  = c_count >> 6;
    const uint32_t c_end = c_start + c_count;
    int32_t dots_b[8][32] __attribute__((aligned(128))); /* 1,024 B */
    for (uint32_t c = c_start; c < c_end; c += 512u) {
        q4_hvx_unpack_tile32_w6_u8_v81(scratch_512, l4 + (c >> 1), h2 + (c >> 2));
        const uint32_t gx0 = (c - c_start) >> 6;
        for (uint32_t t = 0u; t < batch_k; ++t) {
            q4_hvx_dot_u8_g64_pairs_v81(scratch_512, Xq + (size_t)t * c_count + (c - c_start),
                                        4u, &dots_b[t][gx0]);
        }
    }
    const uint8_t *sr_c = sr + 2u * (c_start >> 6);
    for (uint32_t t = 0u; t < batch_k; ++t) {
        acc_out[t] = q4_combine_t32_g64_row(dots_b[t], Xsum + (size_t)t * ng_x, sr_c,
                                            Xd + (size_t)t * ng_x, 63, ng_x, scale_exp_bias);
    }
}

/* Fast Hexagon v81 HVX TILE32 full-row-slice dot (#136 #1 fused in-register .S!).
 *   sum((2*q - C) * qx) = 2 * sum(q * qx) - C * sum(qx)  (0 inner-loop bias subtraction!)
 *   - Q8_G64: 1 call to 2x-unrolled q4_hvx_dot_i8_g64_pairs_v81 + HVX scale-dot!
 *   - W4_G64: 1 call to fused q4_hvx_dot_t32_w4_g64_v81 (0 VTCM scratch I/O!) + HVX scale-dot!
 *   - W6_G64: 1 call to fused q4_hvx_dot_t32_w6_g64_v81 (0 VTCM scratch I/O!) + HVX scale-dot!
 *   - W2_G64 / W3_G64: batch-amortized unpack + full-row HVX scale-dot! */
static void q4_dot_tile32_row_batch_hvx(uint16_t qtype, int8_t scale_exp_bias,
                                        const uint8_t *base, uint32_t row_idx,
                                        uint32_t K, uint32_t c_start, uint32_t c_count,
                                        const int8_t *Xq, const float *Xd, const int32_t *Xsum,
                                        uint32_t batch_k, uint8_t *scratch_512,
                                        float *acc_out) {
    const size_t tbytes = q4_tile32_bytes(qtype, K);
    const uint8_t *tile = base + (size_t)(row_idx >> 5) * tbytes;
    const uint32_t r    = row_idx & 31u;
    const uint32_t ng_k = K >> 6;
    const uint32_t ng_x = c_count >> 6;
    const uint32_t c_end = c_start + c_count;
    const float inv_sh  = q4_exp2_neg(scale_exp_bias);
    int32_t dots[192] __attribute__((aligned(128))); /* up to K=12288 (192 g64 groups = 768 B) */

    if (qtype == Q4_QT_HVX_Q8_G64 && ng_x <= 192u) {
        const int8_t  *qr = (const int8_t *)(tile + (size_t)r * K + c_start);
        const uint8_t *sr = tile + (size_t)32u * K + ((size_t)r * ng_k + (c_start >> 6)) * 2u;
        const uint32_t nvec = c_count >> 7;
        for (uint32_t t = 0u; t < batch_k; t++) {
            const int8_t *xq = Xq + (size_t)t * c_count;
            const float  *xd = Xd + (size_t)t * ng_x;
            q4_hvx_dot_i8_g64_pairs_v81(qr, xq, nvec, dots);
            acc_out[t] = q4_combine_t32_g64_row(dots, NULL, sr, xd, 0, ng_x, scale_exp_bias);
        }
    } else if (qtype == Q4_QT_HVX_W4_G64 && ng_x <= 192u) {
        const uint8_t *qr = tile + (size_t)r * (K >> 1) + (c_start >> 1);
        const uint8_t *sr = tile + (size_t)16u * K + ((size_t)r * ng_k + (c_start >> 6)) * 2u;
        const uint32_t nchk = c_count >> 8;
        for (uint32_t t = 0u; t < batch_k; t++) {
            const int8_t  *xq = Xq   + (size_t)t * c_count;
            const float   *xd = Xd   + (size_t)t * ng_x;
            const int32_t *xs = Xsum + (size_t)t * ng_x;
            q4_hvx_dot_t32_w4_g64_v81(qr, xq, nchk, dots);
            acc_out[t] = q4_combine_t32_g64_row(dots, xs, sr, xd, 15, ng_x, scale_exp_bias);
        }
    } else if (qtype == Q4_QT_HVX_W6_G64 && ng_x <= 32u && batch_k >= 2u && batch_k <= 8u) {
        const uint8_t *l4 = tile + (size_t)r * (K >> 1);
        const uint8_t *h2 = tile + (size_t)16u * K + (size_t)r * (K >> 2);
        const uint8_t *sr = tile + (size_t)24u * K + (size_t)r * ng_k * 2u;
        q4_dot_t32_w6_k2048_batch_hvx(l4, h2, sr, c_start, c_count, scale_exp_bias,
                                      Xq, Xd, Xsum, batch_k, scratch_512, acc_out);
    } else if (qtype == Q4_QT_HVX_W6_G64 && ng_x <= 192u && batch_k <= 4u) {
        const uint8_t *l4 = tile + (size_t)r * (K >> 1) + (c_start >> 1);
        const uint8_t *h2 = tile + (size_t)16u * K + (size_t)r * (K >> 2) + (c_start >> 2);
        const uint8_t *sr = tile + (size_t)24u * K + ((size_t)r * ng_k + (c_start >> 6)) * 2u;
        const uint32_t nchk = c_count >> 9;
        for (uint32_t t = 0u; t < batch_k; t++) {
            const int8_t  *xq = Xq   + (size_t)t * c_count;
            const float   *xd = Xd   + (size_t)t * ng_x;
            const int32_t *xs = Xsum + (size_t)t * ng_x;
            q4_hvx_dot_t32_w6_g64_v81(l4, h2, xq, nchk, dots);
            acc_out[t] = q4_combine_t32_g64_row(dots, xs, sr, xd, 63, ng_x, scale_exp_bias);
        }
    } else if (qtype == Q4_QT_HVX_W6_G64) {
        float sw[8];
        for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] = 0.0f;
        const uint8_t *l4 = tile + (size_t)r * (K >> 1);
        const uint8_t *h2 = tile + (size_t)16u * K + (size_t)r * (K >> 2);
        const uint8_t *sr = tile + (size_t)24u * K + (size_t)r * ng_k * 2u;
        for (uint32_t c = c_start; c < c_end; c += 512u) {
            q4_hvx_unpack_tile32_w6_u8_v81(scratch_512, l4 + (c >> 1), h2 + (c >> 2));
            uint32_t gw0 = c >> 6;
            uint32_t gx0 = (c - c_start) >> 6;
            for (uint32_t s = 0u; s < 8u; s++) {
                sw[s] = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (gw0 + s)));
            }
            for (uint32_t t = 0u; t < batch_k; t++) {
                const int8_t  *xq = Xq   + (size_t)t * c_count + (c - c_start);
                const float   *xd = Xd   + (size_t)t * ng_x + gx0;
                const int32_t *xs = Xsum + (size_t)t * ng_x + gx0;
                q4_hvx_dot_u8_g64_pairs_v81(scratch_512, xq, 4u, dots);
                float sum = 0.0f;
                for (uint32_t s = 0u; s < 8u; s++) {
                    sum += (sw[s] * xd[s]) * (float)(2 * dots[s] - 63 * xs[s]);
                }
                acc_out[t] += sum;
            }
        }
    } else if (qtype == Q4_QT_HVX_W2_G64) {
        const uint8_t *qr = tile + (size_t)r * (K >> 2);
        const uint8_t *sr = tile + (size_t)8u * K + (size_t)r * ng_k * 2u;
        if (batch_k == 1u && ng_x <= 192u) {
            for (uint32_t c = c_start; c < c_end; c += 512u) {
                q4_hvx_unpack_tile32_w2_u8_v81(scratch_512, qr + (c >> 2));
                uint32_t gx0 = (c - c_start) >> 6;
                q4_hvx_dot_u8_g64_pairs_v81(scratch_512, Xq + (c - c_start), 4u, dots + gx0);
            }
            acc_out[0] = q4_combine_t32_g64_row(dots, Xsum, sr + 2u * (c_start >> 6),
                                                Xd, 3, ng_x, scale_exp_bias);
        } else {
            float sw[8];
            for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] = 0.0f;
            for (uint32_t c = c_start; c < c_end; c += 512u) {
                q4_hvx_unpack_tile32_w2_u8_v81(scratch_512, qr + (c >> 2));
                uint32_t gw0 = c >> 6;
                uint32_t gx0 = (c - c_start) >> 6;
                for (uint32_t s = 0u; s < 8u; s++) {
                    sw[s] = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (gw0 + s)));
                }
                for (uint32_t t = 0u; t < batch_k; t++) {
                    const int8_t  *xq = Xq   + (size_t)t * c_count + (c - c_start);
                    const float   *xd = Xd   + (size_t)t * ng_x + gx0;
                    const int32_t *xs = Xsum + (size_t)t * ng_x + gx0;
                    q4_hvx_dot_u8_g64_pairs_v81(scratch_512, xq, 4u, dots);
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) {
                        sum += (sw[s] * xd[s]) * (float)(2 * dots[s] - 3 * xs[s]);
                    }
                    acc_out[t] += sum;
                }
            }
        }
    } else if (qtype == Q4_QT_HVX_W3_G64) {
        const uint8_t *lor = tile + (size_t)r * (K >> 2);
        const uint8_t *hir = tile + (size_t)8u * K + (size_t)(r >> 1) * (K >> 2);
        const uint8_t *sr  = tile + (size_t)12u * K + (size_t)r * ng_k * 2u;
        uint32_t odd = r & 1u;
        if (batch_k == 1u && ng_x <= 192u) {
            for (uint32_t c = c_start; c < c_end; c += 512u) {
                q4_hvx_unpack_tile32_w3_u8_v81(scratch_512, lor + (c >> 2), hir + (c >> 2), odd);
                uint32_t gx0 = (c - c_start) >> 6;
                q4_hvx_dot_u8_g64_pairs_v81(scratch_512, Xq + (c - c_start), 4u, dots + gx0);
            }
            acc_out[0] = q4_combine_t32_g64_row(dots, Xsum, sr + 2u * (c_start >> 6),
                                                Xd, 7, ng_x, scale_exp_bias);
        } else {
            float sw[8];
            for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] = 0.0f;
            for (uint32_t c = c_start; c < c_end; c += 512u) {
                q4_hvx_unpack_tile32_w3_u8_v81(scratch_512, lor + (c >> 2), hir + (c >> 2), odd);
                uint32_t gw0 = c >> 6;
                uint32_t gx0 = (c - c_start) >> 6;
                for (uint32_t s = 0u; s < 8u; s++) {
                    sw[s] = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (gw0 + s)));
                }
                for (uint32_t t = 0u; t < batch_k; t++) {
                    const int8_t  *xq = Xq   + (size_t)t * c_count + (c - c_start);
                    const float   *xd = Xd   + (size_t)t * ng_x + gx0;
                    const int32_t *xs = Xsum + (size_t)t * ng_x + gx0;
                    q4_hvx_dot_u8_g64_pairs_v81(scratch_512, xq, 4u, dots);
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) {
                        sum += (sw[s] * xd[s]) * (float)(2 * dots[s] - 7 * xs[s]);
                    }
                    acc_out[t] += sum;
                }
            }
        }
    } else {
        for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] = 0.0f;
    }

    if (inv_sh != 1.0f) {
        for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] *= inv_sh;
    }
}

/* Vectorized Hexagon v81 HVX legacy GGML row-slice dot (HVX_PLANAR & GGML_RAW).
 * Uses Q8_G32 (group-32 INT8 activations — 8x finer than GGML Q8_K!) + vrmpy +
 * pinned VTCM IQ LUTs (vgather.w). Unpacks each weight chunk ONCE for all batch_k!
 * vscr must be 128B aligned, >= 2048 B (residing in VTCM for IQ3/IQ2/IQ1 formats). */
static void q4_dot_legacy_row_batch_hvx(uint16_t qtype, uint8_t layout_mode,
                                        int8_t scale_exp_bias,
                                        const uint8_t *base, const uint32_t *plane_off,
                                        uint32_t row_idx, uint32_t K,
                                        uint32_t c_start, uint32_t c_count,
                                        const int8_t *Xq, const float *Xd, const int32_t *Xsum,
                                        uint32_t batch_k, const q4_vtcm_luts_t *luts,
                                        uint8_t *vscr, float *acc_out) {
    const int is_p = (layout_mode == Q4_LAYOUT_HVX_PLANAR);
    const float bias_mul = q4_exp2_neg(scale_exp_bias);
    const uint32_t ng_x  = c_count >> 5;
    const int8_t  *iq4_lut = (luts && luts->kvalues_iq4nl) ? luts->kvalues_iq4nl : q4_kvalues_iq4nl;
    const uint8_t *ksigns  = (luts && luts->ksigns_iq2xs)  ? luts->ksigns_iq2xs  : q4_ksigns_iq2xs;
    int32_t dots[32];
    float   dl[32];
    float   ml[32];

    for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] = 0.0f;

    switch (qtype) {
        case Q4_QT_Q8_0: {
            const uint32_t nb_k = K >> 5;
            const uint32_t nb_s = c_count >> 5;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 5);
            const uint8_t *dp_b = is_p ? (base + plane_off[0] + b0 * 2u)  : NULL;
            const int8_t  *qp_b = is_p ? (const int8_t *)(base + plane_off[1] + b0 * 32u) : NULL;
            for (uint32_t ib = 0u; ib < nb_s; ib += 16u) {
                uint32_t nc = (nb_s - ib >= 16u) ? 16u : (nb_s - ib); /* mult of 8 (256 elems) */
                uint32_t nv = nc >> 2;
                const int8_t *qp_use;
                if (is_p && (((uintptr_t)(qp_b + ib * 32u) & 127u) == 0u)) {
                    for (uint32_t s = 0u; s < nc; s++) {
                        dl[s] = q4_f16_to_f32_bits(rd_u16_m(dp_b + (ib + s) * 2u));
                    }
                    qp_use = qp_b + (size_t)ib * 32u;
                } else {
                    for (uint32_t s = 0u; s < nc; s++) {
                        const uint8_t *dp = is_p ? (dp_b + (ib + s) * 2u) : (base + (b0 + ib + s) * 34u);
                        const uint8_t *qp = is_p ? ((const uint8_t *)qp_b + (ib + s) * 32u) : (dp + 2u);
                        dl[s] = q4_f16_to_f32_bits(rd_u16_m(dp));
                        memcpy(vscr + s * 32u, qp, 32u);
                    }
                    qp_use = (const int8_t *)vscr;
                }
                uint32_t c_off = ib << 5;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81(qp_use, Xq + (size_t)t * c_count + c_off, nv, dots);
                    const float *xd = Xd + (size_t)t * ng_x + ib;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < nc; s++) sum += (dl[s] * xd[s]) * (float)dots[s];
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_Q4_0:
        case Q4_QT_IQ4_NL: {
            const uint32_t nb_k = K >> 5;
            const uint32_t nb_s = c_count >> 5; /* multiple of 8 (256 elems) */
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 5);
            const uint8_t *dp_b = is_p ? (base + plane_off[0] + b0 * 2u)  : NULL;
            const uint8_t *qp_b = is_p ? (base + plane_off[1] + b0 * 16u) : NULL;
            for (uint32_t ib = 0u; ib < nb_s; ib += 32u) {
                uint32_t nc = (nb_s - ib >= 32u) ? 32u : (nb_s - ib); /* mult of 8 */
                uint32_t n256 = nc >> 3;
                const uint8_t *qs_use;
                if (is_p && (((uintptr_t)(qp_b + ib * 16u) & 127u) == 0u)) {
                    for (uint32_t s = 0u; s < nc; s++) {
                        dl[s] = q4_f16_to_f32_bits(rd_u16_m(dp_b + (ib + s) * 2u));
                    }
                    qs_use = qp_b + (size_t)ib * 16u;
                } else {
                    uint8_t *qtmp = vscr + 1024u;
                    for (uint32_t s = 0u; s < nc; s++) {
                        const uint8_t *dp = is_p ? (dp_b + (ib + s) * 2u) : (base + (b0 + ib + s) * 18u);
                        const uint8_t *qp = is_p ? (qp_b + (ib + s) * 16u) : (dp + 2u);
                        dl[s] = q4_f16_to_f32_bits(rd_u16_m(dp));
                        memcpy(qtmp + s * 16u, qp, 16u);
                    }
                    qs_use = qtmp;
                }
                if (qtype == Q4_QT_Q4_0) {
                    q4_hvx_unpack_q4_0_blk_i8_v81((int8_t *)vscr, qs_use, n256);
                } else {
                    q4_hvx_unpack_iq4_xs_i8_v81((int8_t *)vscr, qs_use, iq4_lut, n256);
                }
                uint32_t c_off = ib << 5;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81((const int8_t *)vscr,
                                                Xq + (size_t)t * c_count + c_off, n256 * 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + ib;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < nc; s++) sum += (dl[s] * xd[s]) * (float)dots[s];
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ4_XS: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            for (uint32_t ib = 0u; ib < nb_s; ib += 4u) {
                uint32_t nc = (nb_s - ib >= 4u) ? 4u : (nb_s - ib);
                const uint8_t *qs0 = is_p ? (base + plane_off[3] + (b0 + ib) * 128u) : NULL;
                int direct = is_p && (((uintptr_t)qs0 & 127u) == 0u);
                uint8_t *qtmp = vscr + 1024u;
                for (uint32_t b = 0u; b < nc; b++) {
                    size_t bi = b0 + ib + b;
                    const uint8_t *raw = base + bi * 136u;
                    const uint8_t *dp  = is_p ? (base + plane_off[0] + bi * 2u) : raw;
                    const uint8_t *shp = is_p ? (base + plane_off[1] + bi * 2u) : (raw + 2u);
                    const uint8_t *sl  = is_p ? (base + plane_off[2] + bi * 4u) : (raw + 4u);
                    if (!direct) {
                        const uint8_t *qs = is_p ? (base + plane_off[3] + bi * 128u) : (raw + 8u);
                        memcpy(qtmp + b * 128u, qs, 128u);
                    }
                    float d = q4_f16_to_f32_bits(rd_u16_m(dp));
                    uint16_t sh = rd_u16_m(shp);
                    for (int s = 0; s < 8; s++) {
                        int ls = ((sl[s >> 1] >> (4 * (s & 1))) & 15) | (((sh >> (2 * s)) & 3) << 4);
                        dl[b * 8u + (uint32_t)s] = d * (float)(ls - 32);
                    }
                }
                q4_hvx_unpack_iq4_xs_i8_v81((int8_t *)vscr, direct ? qs0 : qtmp, iq4_lut, nc);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81((const int8_t *)vscr,
                                                Xq + (size_t)t * c_count + c_off, nc * 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < nc * 8u; s++) sum += (dl[s] * xd[s]) * (float)dots[s];
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_Q4_K: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            for (uint32_t ib = 0u; ib < nb_s; ib += 4u) {
                uint32_t nc = (nb_s - ib >= 4u) ? 4u : (nb_s - ib);
                const uint8_t *qs0 = is_p ? (base + plane_off[2] + (b0 + ib) * 128u) : NULL;
                int direct = is_p && (((uintptr_t)qs0 & 127u) == 0u);
                uint8_t *qtmp = vscr + 1024u;
                for (uint32_t b = 0u; b < nc; b++) {
                    size_t bi = b0 + ib + b;
                    const uint8_t *raw = base + bi * 144u;
                    const uint8_t *dm  = is_p ? (base + plane_off[0] + bi * 4u)  : raw;
                    const uint8_t *sc  = is_p ? (base + plane_off[1] + bi * 12u) : (raw + 4u);
                    if (!direct) {
                        const uint8_t *qs = is_p ? (base + plane_off[2] + bi * 128u) : (raw + 16u);
                        memcpy(qtmp + b * 128u, qs, 128u);
                    }
                    float d    = q4_f16_to_f32_bits(rd_u16_m(dm));
                    float dmin = q4_f16_to_f32_bits(rd_u16_m(dm + 2u));
                    for (int s = 0; s < 8; s++) {
                        uint8_t sv, mv;
                        get_scale_min_k4_m(s, sc, &sv, &mv);
                        dl[b * 8u + (uint32_t)s] = d * (float)sv;
                        ml[b * 8u + (uint32_t)s] = dmin * (float)mv;
                    }
                }
                q4_hvx_unpack_q4_k_u8_v81(vscr, direct ? qs0 : qtmp, nc);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_u8_g32_quads_v81(vscr, Xq + (size_t)t * c_count + c_off, nc * 2u, dots);
                    const float   *xd = Xd   + (size_t)t * ng_x + g0;
                    const int32_t *xs = Xsum + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < nc * 8u; s++) {
                        sum += xd[s] * (dl[s] * (float)dots[s] - ml[s] * (float)xs[s]);
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_Q5_K: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            for (uint32_t ib = 0u; ib < nb_s; ib += 4u) {
                uint32_t nc = (nb_s - ib >= 4u) ? 4u : (nb_s - ib);
                const uint8_t *qs0 = is_p ? (base + plane_off[2] + (b0 + ib) * 128u) : NULL;
                const uint8_t *qh0 = is_p ? (base + plane_off[3] + (b0 + ib) * 32u)  : NULL;
                int dir_qs = is_p && (((uintptr_t)qs0 & 127u) == 0u);
                int dir_qh = is_p && (nc == 4u) && (((uintptr_t)qh0 & 127u) == 0u);
                uint8_t *qhtmp = vscr + 1024u;
                uint8_t *qstmp = vscr + 1152u;
                for (uint32_t b = 0u; b < nc; b++) {
                    size_t bi = b0 + ib + b;
                    const uint8_t *raw = base + bi * 176u;
                    const uint8_t *dm  = is_p ? (base + plane_off[0] + bi * 4u)  : raw;
                    const uint8_t *sc  = is_p ? (base + plane_off[1] + bi * 12u) : (raw + 4u);
                    if (!dir_qh) {
                        const uint8_t *qh = is_p ? (base + plane_off[3] + bi * 32u) : (raw + 16u);
                        memcpy(qhtmp + b * 32u, qh, 32u);
                    }
                    if (!dir_qs) {
                        const uint8_t *qs = is_p ? (base + plane_off[2] + bi * 128u) : (raw + 48u);
                        memcpy(qstmp + b * 128u, qs, 128u);
                    }
                    float d    = q4_f16_to_f32_bits(rd_u16_m(dm));
                    float dmin = q4_f16_to_f32_bits(rd_u16_m(dm + 2u));
                    for (int s = 0; s < 8; s++) {
                        uint8_t sv, mv;
                        get_scale_min_k4_m(s, sc, &sv, &mv);
                        dl[b * 8u + (uint32_t)s] = d * (float)sv;
                        ml[b * 8u + (uint32_t)s] = dmin * (float)mv;
                    }
                }
                q4_hvx_unpack_q5_k_u8_v81(vscr, dir_qs ? qs0 : qstmp, dir_qh ? qh0 : qhtmp, nc);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_u8_g32_quads_v81(vscr, Xq + (size_t)t * c_count + c_off, nc * 2u, dots);
                    const float   *xd = Xd   + (size_t)t * ng_x + g0;
                    const int32_t *xs = Xsum + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < nc * 8u; s++) {
                        sum += xd[s] * (dl[s] * (float)dots[s] - ml[s] * (float)xs[s]);
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_Q6_K: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            const int8_t  *sc_ptr[2];
            float          db_v[2];
            for (uint32_t ib = 0u; ib < nb_s; ib += 2u) {
                uint32_t nc = (nb_s - ib >= 2u) ? 2u : 1u;
                const uint8_t *ql0 = is_p ? (base + plane_off[2] + (b0 + ib) * 128u) : NULL;
                const uint8_t *qh0 = is_p ? (base + plane_off[3] + (b0 + ib) * 64u)  : NULL;
                int dir_ql = is_p && (((uintptr_t)ql0 & 127u) == 0u);
                int dir_qh = is_p && (nc == 2u) && (((uintptr_t)qh0 & 127u) == 0u);
                uint8_t *qhtmp = vscr + 1024u;
                uint8_t *qltmp = vscr + 1152u;
                for (uint32_t b = 0u; b < nc; b++) {
                    size_t bi = b0 + ib + b;
                    const uint8_t *raw = base + bi * 210u;
                    const uint8_t *dp  = is_p ? (base + plane_off[0] + bi * 2u) : (raw + 208u);
                    sc_ptr[b] = (const int8_t *)(is_p ? (base + plane_off[1] + bi * 16u) : (raw + 192u));
                    db_v[b]   = q4_f16_to_f32_bits(rd_u16_m(dp));
                    if (!dir_qh) {
                        const uint8_t *qh = is_p ? (base + plane_off[3] + bi * 64u) : (raw + 128u);
                        memcpy(qhtmp + b * 64u, qh, 64u);
                    }
                    if (!dir_ql) {
                        const uint8_t *ql = is_p ? (base + plane_off[2] + bi * 128u) : raw;
                        memcpy(qltmp + b * 128u, ql, 128u);
                    }
                }
                q4_hvx_unpack_q6_k_i8_v81((int8_t *)vscr, dir_ql ? ql0 : qltmp, dir_qh ? qh0 : qhtmp, nc);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g16_octs_v81((const int8_t *)vscr,
                                               Xq + (size_t)t * c_count + c_off, nc * 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t b = 0u; b < nc; b++) {
                        const int8_t  *sc = sc_ptr[b];
                        const int32_t *dt = dots + b * 16u;
                        const float   *xb = xd   + b * 8u;
                        float bsum = 0.0f;
                        for (uint32_t g = 0u; g < 8u; g++) {
                            int32_t p = (int32_t)sc[2u * g] * dt[2u * g]
                                      + (int32_t)sc[2u * g + 1u] * dt[2u * g + 1u];
                            bsum += xb[g] * (float)p;
                        }
                        sum += db_v[b] * bsum;
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ3_S: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint8_t *qstmp = vscr + 512u;
            uint8_t *sgtmp = vscr + 640u;
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw   = base + bi * 110u;
                const uint8_t *dp    = is_p ? (base + plane_off[0] + bi * 2u)  : raw;
                const uint8_t *qs    = is_p ? (base + plane_off[1] + bi * 64u) : (raw + 2u);
                const uint8_t *signs = is_p ? (base + plane_off[2] + bi * 32u) : (raw + 74u);
                const uint8_t *qh    = is_p ? (base + plane_off[3] + bi * 8u)  : (raw + 66u);
                const uint8_t *sc    = is_p ? (base + plane_off[4] + bi * 4u)  : (raw + 106u);
                const uint8_t *qs_al;
                uint32_t qs_off;
                if (is_p && ((uintptr_t)qs & 63u) == 0u && ((nb_s & 1u) == 0u || ib + 1u < nb_s)) {
                    qs_al  = (const uint8_t *)((uintptr_t)qs & ~(uintptr_t)127u);
                    qs_off = (uint32_t)((uintptr_t)qs & 127u);
                } else {
                    memcpy(qstmp, qs, 64u);
                    qs_al  = qstmp;
                    qs_off = 0u;
                }
                const uint8_t *sg_al;
                uint32_t sg_off;
                if (is_p && ((uintptr_t)signs & 31u) == 0u &&
                    (((uintptr_t)signs & 127u) + (size_t)(nb_s - ib) * 32u >= 128u)) {
                    sg_al  = (const uint8_t *)((uintptr_t)signs & ~(uintptr_t)127u);
                    sg_off = (uint32_t)((uintptr_t)signs & 127u);
                } else {
                    memcpy(sgtmp, signs, 32u);
                    sg_al  = sgtmp;
                    sg_off = 0u;
                }
                q4_hvx_unpack_iq3_s_i8_v81((int8_t *)vscr, luts->iq3s, qs_al, qs_off,
                                           rd_u32_m(qh), rd_u32_m(qh + 4u));
                q4_hvx_apply_signs_256_v81((int8_t *)vscr, sg_al, sg_off);
                float d = q4_f16_to_f32_bits(rd_u16_m(dp));
                for (int s = 0; s < 8; s++) {
                    uint8_t s4 = (s & 1) ? (sc[s >> 1] >> 4) : (sc[s >> 1] & 0xFu);
                    dl[s] = d * (float)(1 + 2 * (int)s4);
                }
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81((const int8_t *)vscr,
                                                Xq + (size_t)t * c_count + c_off, 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) sum += (dl[s] * xd[s]) * (float)dots[s];
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ3_XXS: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint8_t *qstmp = vscr + 512u;
            uint8_t *sgtmp = vscr + 640u;
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw = base + bi * 98u;
                const uint8_t *dp  = is_p ? (base + plane_off[0] + bi * 2u)  : raw;
                const uint8_t *qs  = is_p ? (base + plane_off[1] + bi * 64u) : (raw + 2u);
                const uint8_t *ss  = is_p ? (base + plane_off[2] + bi * 32u) : (raw + 66u);
                const uint8_t *qs_al;
                uint32_t qs_off;
                if (is_p && ((uintptr_t)qs & 63u) == 0u && ((nb_s & 1u) == 0u || ib + 1u < nb_s)) {
                    qs_al  = (const uint8_t *)((uintptr_t)qs & ~(uintptr_t)127u);
                    qs_off = (uint32_t)((uintptr_t)qs & 127u);
                } else {
                    memcpy(qstmp, qs, 64u);
                    qs_al  = qstmp;
                    qs_off = 0u;
                }
                float d5 = q4_f16_to_f32_bits(rd_u16_m(dp)) * 0.5f;
                for (int s = 0; s < 8; s++) {
                    uint32_t aux = rd_u32_m(ss + 4 * s);
                    dl[s] = d5 * (0.5f + (float)(aux >> 28));
                    sgtmp[4 * s + 0] = ksigns[(aux >>  0) & 127u];
                    sgtmp[4 * s + 1] = ksigns[(aux >>  7) & 127u];
                    sgtmp[4 * s + 2] = ksigns[(aux >> 14) & 127u];
                    sgtmp[4 * s + 3] = ksigns[(aux >> 21) & 127u];
                }
                q4_hvx_unpack_iq3_s_i8_v81((int8_t *)vscr, luts->iq3xxs, qs_al, qs_off, 0u, 0u);
                q4_hvx_apply_signs_256_v81((int8_t *)vscr, sgtmp, 0u);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81((const int8_t *)vscr,
                                                Xq + (size_t)t * c_count + c_off, 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) sum += (dl[s] * xd[s]) * (float)dots[s];
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ2_S: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint32_t *vg_tmp = (uint32_t *)(vscr + 256u);
            uint32_t *offs   = (uint32_t *)(vscr + 512u);
            uint8_t  *sgtmp  = vscr + 640u;
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw   = base + bi * 82u;
                const uint8_t *dp    = is_p ? (base + plane_off[0] + bi * 2u)  : raw;
                const uint8_t *glo   = is_p ? (base + plane_off[1] + bi * 32u) : (raw + 2u);
                const uint8_t *signs = is_p ? (base + plane_off[2] + bi * 32u) : (raw + 34u);
                const uint8_t *qh    = is_p ? (base + plane_off[3] + bi * 8u)  : (raw + 66u);
                const uint8_t *sc    = is_p ? (base + plane_off[4] + bi * 8u)  : (raw + 74u);
                float d25 = q4_f16_to_f32_bits(rd_u16_m(dp)) * 0.25f;
                for (int s = 0; s < 8; s++) {
                    dl[2 * s + 0] = d25 * (0.5f + (float)(sc[s] & 0xFu));
                    dl[2 * s + 1] = d25 * (0.5f + (float)(sc[s] >> 4));
                    uint32_t h = (uint32_t)qh[s];
                    offs[4 * s + 0] = ((uint32_t)glo[4 * s + 0] | ((h << 8) & 0x300u)) << 2;
                    offs[4 * s + 1] = ((uint32_t)glo[4 * s + 1] | ((h << 6) & 0x300u)) << 2;
                    offs[4 * s + 2] = ((uint32_t)glo[4 * s + 2] | ((h << 4) & 0x300u)) << 2;
                    offs[4 * s + 3] = ((uint32_t)glo[4 * s + 3] | ((h << 2) & 0x300u)) << 2;
                }
                const uint8_t *sg_al;
                uint32_t sg_off;
                if (is_p && ((uintptr_t)signs & 31u) == 0u &&
                    (((uintptr_t)signs & 127u) + (size_t)(nb_s - ib) * 32u >= 128u)) {
                    sg_al  = (const uint8_t *)((uintptr_t)signs & ~(uintptr_t)127u);
                    sg_off = (uint32_t)((uintptr_t)signs & 127u);
                } else {
                    memcpy(sgtmp, signs, 32u);
                    sg_al  = sgtmp;
                    sg_off = 0u;
                }
                q4_hvx_vgather_u64_i8_v81((int8_t *)vscr, luts->iq2s_lo, luts->iq2s_hi,
                                          4095u, offs, vg_tmp);
                q4_hvx_apply_signs_256_v81((int8_t *)vscr, sg_al, sg_off);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g16_octs_v81((const int8_t *)vscr,
                                               Xq + (size_t)t * c_count + c_off, 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) {
                        sum += xd[s] * (dl[2u * s] * (float)dots[2u * s]
                                      + dl[2u * s + 1u] * (float)dots[2u * s + 1u]);
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ2_XS: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint32_t *vg_tmp = (uint32_t *)(vscr + 256u);
            uint32_t *offs   = (uint32_t *)(vscr + 512u);
            uint8_t  *sgtmp  = vscr + 640u;
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw = base + bi * 74u;
                const uint8_t *dp  = is_p ? (base + plane_off[0] + bi * 2u)  : raw;
                const uint8_t *qs  = is_p ? (base + plane_off[1] + bi * 64u) : (raw + 2u);
                const uint8_t *sc  = is_p ? (base + plane_off[2] + bi * 8u)  : (raw + 66u);
                float d25 = q4_f16_to_f32_bits(rd_u16_m(dp)) * 0.25f;
                for (int s = 0; s < 8; s++) {
                    dl[2 * s + 0] = d25 * (0.5f + (float)(sc[s] & 0xFu));
                    dl[2 * s + 1] = d25 * (0.5f + (float)(sc[s] >> 4));
                }
                for (int k = 0; k < 32; k++) {
                    uint16_t qv = rd_u16_m(qs + 2 * k);
                    offs[k]  = (uint32_t)(qv & 511u) << 2;
                    sgtmp[k] = ksigns[qv >> 9];
                }
                q4_hvx_vgather_u64_i8_v81((int8_t *)vscr, luts->iq2xs_lo, luts->iq2xs_hi,
                                          2047u, offs, vg_tmp);
                q4_hvx_apply_signs_256_v81((int8_t *)vscr, sgtmp, 0u);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g16_octs_v81((const int8_t *)vscr,
                                               Xq + (size_t)t * c_count + c_off, 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) {
                        sum += xd[s] * (dl[2u * s] * (float)dots[2u * s]
                                      + dl[2u * s + 1u] * (float)dots[2u * s + 1u]);
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ2_XXS: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint32_t *vg_tmp = (uint32_t *)(vscr + 256u);
            uint32_t *offs   = (uint32_t *)(vscr + 512u);
            uint8_t  *sgtmp  = vscr + 640u;
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw = base + bi * 66u;
                const uint8_t *dp  = is_p ? (base + plane_off[0] + bi * 2u) : raw;
                float d25 = q4_f16_to_f32_bits(rd_u16_m(dp)) * 0.25f;
                for (int s = 0; s < 8; s++) {
                    uint32_t gw = is_p ? rd_u32_m(base + plane_off[1] + bi * 32u + 4 * s)
                                       : rd_u32_m(raw + 2u + 8 * s);
                    uint32_t sw = is_p ? rd_u32_m(base + plane_off[2] + bi * 32u + 4 * s)
                                       : rd_u32_m(raw + 6u + 8 * s);
                    dl[s] = d25 * (0.5f + (float)(sw >> 28));
                    offs[4 * s + 0]  = ((gw >>  0) & 0xFFu) << 2;
                    offs[4 * s + 1]  = ((gw >>  8) & 0xFFu) << 2;
                    offs[4 * s + 2]  = ((gw >> 16) & 0xFFu) << 2;
                    offs[4 * s + 3]  = ((gw >> 24) & 0xFFu) << 2;
                    sgtmp[4 * s + 0] = ksigns[(sw >>  0) & 127u];
                    sgtmp[4 * s + 1] = ksigns[(sw >>  7) & 127u];
                    sgtmp[4 * s + 2] = ksigns[(sw >> 14) & 127u];
                    sgtmp[4 * s + 3] = ksigns[(sw >> 21) & 127u];
                }
                q4_hvx_vgather_u64_i8_v81((int8_t *)vscr, luts->iq2xxs_lo, luts->iq2xxs_hi,
                                          1023u, offs, vg_tmp);
                q4_hvx_apply_signs_256_v81((int8_t *)vscr, sgtmp, 0u);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81((const int8_t *)vscr,
                                                Xq + (size_t)t * c_count + c_off, 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) sum += (dl[s] * xd[s]) * (float)dots[s];
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ1_M: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint32_t *vg_tmp = (uint32_t *)(vscr + 256u);
            uint32_t *offs   = (uint32_t *)(vscr + 512u);
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw = base + bi * 56u;
                const uint8_t *qs  = is_p ? (base + plane_off[0] + bi * 32u) : raw;
                const uint8_t *qh  = is_p ? (base + plane_off[1] + bi * 16u) : (raw + 32u);
                const uint8_t *scp = is_p ? (base + plane_off[2] + bi * 8u)  : (raw + 48u);
                uint16_t sc[4] = { rd_u16_m(scp), rd_u16_m(scp + 2u),
                                   rd_u16_m(scp + 4u), rd_u16_m(scp + 6u) };
                uint16_t d16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                          ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                float d = q4_f16_to_f32_bits(d16);
                for (int s = 0; s < 8; s++) {
                    uint16_t sw = sc[s >> 1];
                    int sh = 6 * (s & 1);
                    dl[2 * s + 0] = d * (float)(2u * ((sw >> (sh + 0)) & 7u) + 1u);
                    dl[2 * s + 1] = d * (float)(2u * ((sw >> (sh + 3)) & 7u) + 1u);
                    uint8_t q0 = qh[2 * s + 0], q1 = qh[2 * s + 1];
                    offs[4 * s + 0] = ((uint32_t)qs[4 * s + 0] | (((uint32_t)q0 << 8) & 0x700u)) << 2;
                    offs[4 * s + 1] = ((uint32_t)qs[4 * s + 1] | (((uint32_t)q0 << 4) & 0x700u)) << 2;
                    offs[4 * s + 2] = ((uint32_t)qs[4 * s + 2] | (((uint32_t)q1 << 8) & 0x700u)) << 2;
                    offs[4 * s + 3] = ((uint32_t)qs[4 * s + 3] | (((uint32_t)q1 << 4) & 0x700u)) << 2;
                    ml[4 * s + 0] = (q0 & 0x08u) ? -0.125f : 0.125f;
                    ml[4 * s + 1] = (q0 & 0x80u) ? -0.125f : 0.125f;
                    ml[4 * s + 2] = (q1 & 0x08u) ? -0.125f : 0.125f;
                    ml[4 * s + 3] = (q1 & 0x80u) ? -0.125f : 0.125f;
                }
                q4_hvx_vgather_u64_i8_v81((int8_t *)vscr, luts->iq1s_lo, luts->iq1s_hi,
                                          8191u, offs, vg_tmp);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    const int8_t *xq = Xq + (size_t)t * c_count + c_off;
                    q4_hvx_dot_i8_g16_octs_v81((const int8_t *)vscr, xq, 2u, dots);
                    const float *xd = Xd + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) {
                        const int8_t *xs8 = xq + s * 32u;
                        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        for (uint32_t j = 0u; j < 8u; j++) {
                            s0 += xs8[j];
                            s1 += xs8[j + 8u];
                            s2 += xs8[j + 16u];
                            s3 += xs8[j + 24u];
                        }
                        float p0 = (float)dots[2u * s]      + ml[4u * s] * (float)s0      + ml[4u * s + 1u] * (float)s1;
                        float p1 = (float)dots[2u * s + 1u] + ml[4u * s + 2u] * (float)s2 + ml[4u * s + 3u] * (float)s3;
                        sum += xd[s] * (dl[2u * s] * p0 + dl[2u * s + 1u] * p1);
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        case Q4_QT_IQ1_S: {
            const uint32_t nb_k = K >> 8;
            const uint32_t nb_s = c_count >> 8;
            const size_t   b0   = (size_t)row_idx * nb_k + (c_start >> 8);
            uint32_t *vg_tmp = (uint32_t *)(vscr + 256u);
            uint32_t *offs   = (uint32_t *)(vscr + 512u);
            for (uint32_t ib = 0u; ib < nb_s; ib++) {
                size_t bi = b0 + ib;
                const uint8_t *raw = base + bi * 50u;
                const uint8_t *dp  = is_p ? (base + plane_off[0] + bi * 2u)  : raw;
                const uint8_t *qs  = is_p ? (base + plane_off[1] + bi * 32u) : (raw + 2u);
                const uint8_t *qh  = is_p ? (base + plane_off[2] + bi * 16u) : (raw + 34u);
                float d = q4_f16_to_f32_bits(rd_u16_m(dp));
                for (int s = 0; s < 8; s++) {
                    uint16_t h = rd_u16_m(qh + 2 * s);
                    dl[s] = d * (float)(2u * ((h >> 12) & 7u) + 1u);
                    ml[s] = (h & 0x8000u) ? -0.125f : 0.125f;
                    for (int l = 0; l < 4; l++) {
                        uint32_t idx = (uint32_t)qs[4 * s + l] | ((((uint32_t)h >> (3 * l)) & 7u) << 8);
                        offs[4 * s + l] = idx << 2;
                    }
                }
                q4_hvx_vgather_u64_i8_v81((int8_t *)vscr, luts->iq1s_lo, luts->iq1s_hi,
                                          8191u, offs, vg_tmp);
                uint32_t c_off = ib << 8;
                uint32_t g0    = ib << 3;
                for (uint32_t t = 0u; t < batch_k; t++) {
                    q4_hvx_dot_i8_g32_quads_v81((const int8_t *)vscr,
                                                Xq + (size_t)t * c_count + c_off, 2u, dots);
                    const float   *xd = Xd   + (size_t)t * ng_x + g0;
                    const int32_t *xs = Xsum + (size_t)t * ng_x + g0;
                    float sum = 0.0f;
                    for (uint32_t s = 0u; s < 8u; s++) {
                        sum += (dl[s] * xd[s]) * ((float)dots[s] + ml[s] * (float)xs[s]);
                    }
                    acc_out[t] += sum;
                }
            }
            break;
        }

        default:
            break;
    }

    if (bias_mul != 1.0f) {
        for (uint32_t t = 0u; t < batch_k; t++) acc_out[t] *= bias_mul;
    }
}

/* Parallel 8-thread HVX weight-tile prep: dequantizes 64 rows [row0..row0+63],
 * slice [k0..k0+k_tile) into transposed [k_tile, 64] FP16 in VTCM for HMX col pack.
 * Uses zero-vshuff HVX .S unpackers (incl. 0-ULP W4 magic-bias) for Q4_LAYOUT_HVX_TILE32! */
typedef struct {
    q4_engine_ctx_t *ctx;
    uint16_t         qtype;
    uint8_t          layout_mode;
    uint32_t         qmode;
    int8_t           scale_exp_bias;
    const uint8_t   *base;
    const uint32_t  *plane_off;
    uint32_t         k_cols;
    uint32_t         k0;
    uint32_t         k_tile;
    uint32_t         row0;
    uint16_t        *tmp_w_rm; /* [k_tile, 64] FP16 in vtcm->moe.y_moe */
} q4_hmx_prep_w_job_t;

static void q4_dequant_tile32_slice_hvx_f16(uint16_t qtype, int8_t scale_exp_bias,
                                            const uint8_t *base, uint32_t row_idx,
                                            uint32_t K, uint32_t k0, uint32_t k_tile,
                                            uint16_t *tmp_w_rm, uint32_t j_col,
                                            uint8_t *scratch_512) {
    const size_t tbytes = q4_tile32_bytes(qtype, K);
    const uint8_t *tile = base + (size_t)(row_idx >> 5) * tbytes;
    const uint32_t r    = row_idx & 31u;
    const uint32_t ng   = K >> 6;
    const float inv_sh  = q4_exp2_neg(scale_exp_bias);
    const uint32_t kend = k0 + k_tile;

    if (qtype == Q4_QT_HVX_W4_G64) {
        const uint8_t *qr = tile + (size_t)r * (K >> 1);
        const uint8_t *sr = tile + (size_t)16u * K + (size_t)r * ng * 2u;
        /* q4_hvx_unpack_tile32_w4_f16_magic_v81 yields exact 0-ULP (2*q - 15) * 2^-7! */
        const float adj = q4_exp2_neg_i32((int32_t)scale_exp_bias - 7);
        uint16_t *f16_256 = (uint16_t *)scratch_512;
        for (uint32_t c = k0; c < kend; c += 256u) {
            q4_hvx_unpack_tile32_w4_f16_magic_v81(f16_256, qr + (c >> 1));
            uint32_t g0 = c >> 6;
            for (uint32_t s = 0u; s < 4u; s++) {
                float sc = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (g0 + s))) * adj;
                uint32_t base_c = (c - k0) + (s << 6);
                const uint16_t *src = f16_256 + (s << 6);
                for (uint32_t i = 0u; i < 64u; i++) {
                    tmp_w_rm[(size_t)(base_c + i) * 64u + j_col] =
                        q4_clamp_f32_to_f16(q4_f16_to_f32_bits(src[i]) * sc);
                }
            }
        }
        return;
    }
    if (qtype == Q4_QT_HVX_Q8_G64) {
        const int8_t  *qr = (const int8_t *)(tile + (size_t)r * K);
        const uint8_t *sr = tile + (size_t)32u * K + (size_t)r * ng * 2u;
        for (uint32_t c = k0; c < kend; c += 64u) {
            float sc = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (c >> 6))) * inv_sh;
            uint32_t base_c = c - k0;
            for (uint32_t i = 0u; i < 64u; i++) {
                tmp_w_rm[(size_t)(base_c + i) * 64u + j_col] =
                    q4_clamp_f32_to_f16((float)qr[c + i] * sc);
            }
        }
        return;
    }
    if (qtype == Q4_QT_HVX_W6_G64) {
        const uint8_t *l4 = tile + (size_t)r * (K >> 1);
        const uint8_t *h2 = tile + (size_t)16u * K + (size_t)r * (K >> 2);
        const uint8_t *sr = tile + (size_t)24u * K + (size_t)r * ng * 2u;
        for (uint32_t c = k0; c < kend; c += 512u) {
            q4_hvx_unpack_tile32_w6_u8_v81(scratch_512, l4 + (c >> 1), h2 + (c >> 2));
            uint32_t g0 = c >> 6;
            for (uint32_t s = 0u; s < 8u; s++) {
                float sc = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (g0 + s))) * inv_sh;
                uint32_t base_c = (c - k0) + (s << 6);
                const uint8_t *src = scratch_512 + (s << 6);
                for (uint32_t i = 0u; i < 64u; i++) {
                    tmp_w_rm[(size_t)(base_c + i) * 64u + j_col] =
                        q4_clamp_f32_to_f16((float)(2 * (int)src[i] - 63) * sc);
                }
            }
        }
        return;
    }
    if (qtype == Q4_QT_HVX_W3_G64) {
        const uint8_t *lor = tile + (size_t)r * (K >> 2);
        const uint8_t *hir = tile + (size_t)8u * K + (size_t)(r >> 1) * (K >> 2);
        const uint8_t *sr  = tile + (size_t)12u * K + (size_t)r * ng * 2u;
        uint32_t odd = r & 1u;
        for (uint32_t c = k0; c < kend; c += 512u) {
            q4_hvx_unpack_tile32_w3_u8_v81(scratch_512, lor + (c >> 2), hir + (c >> 2), odd);
            uint32_t g0 = c >> 6;
            for (uint32_t s = 0u; s < 8u; s++) {
                float sc = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (g0 + s))) * inv_sh;
                uint32_t base_c = (c - k0) + (s << 6);
                const uint8_t *src = scratch_512 + (s << 6);
                for (uint32_t i = 0u; i < 64u; i++) {
                    tmp_w_rm[(size_t)(base_c + i) * 64u + j_col] =
                        q4_clamp_f32_to_f16((float)(2 * (int)src[i] - 7) * sc);
                }
            }
        }
        return;
    }
    if (qtype == Q4_QT_HVX_W2_G64) {
        const uint8_t *qr = tile + (size_t)r * (K >> 2);
        const uint8_t *sr = tile + (size_t)8u * K + (size_t)r * ng * 2u;
        for (uint32_t c = k0; c < kend; c += 512u) {
            q4_hvx_unpack_tile32_w2_u8_v81(scratch_512, qr + (c >> 2));
            uint32_t g0 = c >> 6;
            for (uint32_t s = 0u; s < 8u; s++) {
                float sc = q4_f16_to_f32_bits(rd_u16_m(sr + 2u * (g0 + s))) * inv_sh;
                uint32_t base_c = (c - k0) + (s << 6);
                const uint8_t *src = scratch_512 + (s << 6);
                for (uint32_t i = 0u; i < 64u; i++) {
                    tmp_w_rm[(size_t)(base_c + i) * 64u + j_col] =
                        q4_clamp_f32_to_f16((float)(2 * (int)src[i] - 3) * sc);
                }
            }
        }
    }
}

static void q4_hmx_prep_w_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hmx_prep_w_job_t *j = (const q4_hmx_prep_w_job_t *)arg;
    const uint32_t per = (64u + nw - 1u) / nw;
    const uint32_t j0  = wid * per;
    if (j0 >= 64u) return;
    const uint32_t j1  = (j0 + per < 64u) ? (j0 + per) : 64u;

    const int fast_t32 = q4_can_tile32_slice(j->qtype, j->layout_mode, j->base,
                                             j->k_cols, j->k0, j->k_tile);
    const int fast_uncomp = (!fast_t32 && j->layout_mode == Q4_LAYOUT_ROW_MAJOR &&
                             (j->qtype == Q4_QT_BF16 || j->qtype == Q4_QT_F16 || j->qtype == Q4_QT_F32));
    uint8_t scratch_u8[512] __attribute__((aligned(128)));
    float *row_f32 = j->ctx->worker_dq + (size_t)wid * 12288u;

    if (!fast_t32 && !fast_uncomp) {
        q4_note_scalar_fallback(j->ctx, j->layout_mode, j->qtype, j1 - j0);
    }

    const float uncomp_mul = fast_uncomp ? q4_exp2_neg(j->scale_exp_bias) : 1.0f;
    for (uint32_t jc = j0; jc < j1; jc++) {
        if (fast_t32) {
            q4_dequant_tile32_slice_hvx_f16(j->qtype, j->scale_exp_bias, j->base,
                                            j->row0 + jc, j->k_cols, j->k0, j->k_tile,
                                            j->tmp_w_rm, jc, scratch_u8);
        } else if (fast_uncomp && j->qtype == Q4_QT_BF16) {
            const uint16_t *src = (const uint16_t *)j->base + (size_t)(j->row0 + jc) * j->k_cols + j->k0;
            for (uint32_t c = 0u; c < j->k_tile; c++) {
                j->tmp_w_rm[(size_t)c * 64u + jc] = q4_clamp_f32_to_f16(q4_bf16_to_f32_bits(src[c]) * uncomp_mul);
            }
        } else if (fast_uncomp && j->qtype == Q4_QT_F16) {
            const uint16_t *src = (const uint16_t *)j->base + (size_t)(j->row0 + jc) * j->k_cols + j->k0;
            if (uncomp_mul == 1.0f) {
                for (uint32_t c = 0u; c < j->k_tile; c++) {
                    j->tmp_w_rm[(size_t)c * 64u + jc] = src[c];
                }
            } else {
                for (uint32_t c = 0u; c < j->k_tile; c++) {
                    j->tmp_w_rm[(size_t)c * 64u + jc] = q4_clamp_f32_to_f16(q4_f16_to_f32_bits(src[c]) * uncomp_mul);
                }
            }
        } else if (fast_uncomp && j->qtype == Q4_QT_F32) {
            const float *src = (const float *)j->base + (size_t)(j->row0 + jc) * j->k_cols + j->k0;
            for (uint32_t c = 0u; c < j->k_tile; c++) {
                j->tmp_w_rm[(size_t)c * 64u + jc] = q4_clamp_f32_to_f16(src[c] * uncomp_mul);
            }
        } else {
            (void)q4_dequant_row_ref(j->qtype, j->layout_mode, j->qmode, j->scale_exp_bias,
                                     j->base, j->plane_off, j->row0 + jc, j->k_cols, row_f32);
            const float *rs = row_f32 + j->k0;
            for (uint32_t c = 0u; c < j->k_tile; c++) {
                j->tmp_w_rm[(size_t)c * 64u + jc] = q4_clamp_f32_to_f16(rs[c]);
            }
        }
    }
}
#endif /* __hexagon__ */

/* Unified parallel row/column-slice worker (handles full rows, MTP eh_proj slices,
 * and HMX prefill tail rows without any duplicate dispatch code!). */
typedef struct {
    q4_engine_ctx_t *ctx;
    uint16_t         qtype;
    uint8_t          layout_mode;
    uint32_t         qmode;
    int8_t           scale_exp_bias;
    const uint8_t   *base;
    const uint32_t  *plane_off;
    uint32_t         k_cols;
    uint32_t         col_start;
    uint32_t         col_count;
    uint32_t         row_start;
    uint32_t         row_count;
    const float     *X;         /* [batch_k, col_count] */
    const uint16_t  *Xf16;      /* optional [batch_k, col_count] FP16 (for Q4_QT_F16) */
    const int8_t    *Xq;        /* [batch_k, col_count] Q8_G64 (TILE32) or Q8_G32 (legacy) */
    const float     *Xd;
    const int32_t   *Xsum;
    const uint8_t   *act_l1d_slab; /* Optional compact L1D Q8 slab (<= 4 KiB/row, M<=6) */
    uint32_t         batch_k;
    uint32_t         step_flags;
    int              use_legacy_hvx;
    int              use_fnt_i8;
    int              accumulate;
    float           *Y;
    uint32_t         y_stride;
} q4_lin_job_t;

static void q4_lin_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_lin_job_t *j = (const q4_lin_job_t *)arg;
    const uint32_t chunk = (j->row_count + nw - 1u) / nw;
    const uint32_t r0 = wid * chunk;
    if (r0 >= j->row_count) return;
    const uint32_t r1 = (r0 + chunk < j->row_count) ? (r0 + chunk) : j->row_count;
    const uint32_t K  = j->k_cols;
    const uint32_t cs = j->col_start;
    const uint32_t cc = j->col_count;
    const int use_ref = (j->step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;

#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(j->ctx->sess);
    uint8_t *vscr = (vtcm && vtcm->pinned_scratch && vtcm->pinned_stride >= 2048u && wid < Q4_DSP_MAX_WORKERS)
                  ? (vtcm->pinned_scratch + (size_t)wid * vtcm->pinned_stride)
                  : NULL;
    float acc[Q4_MAX_BATCH_K];

    /* 0. Harmony v3 Table-Free Integer Trellis FNT-i8 (Q4_LAYOUT_HVX_TRELLIS32).
     * Tiles are (rt in 0..N/32-1, g in 0..K/512-1), size 64 + 1024*k (64B aligned). */
    if (!use_ref && j->use_fnt_i8 && j->Xq && j->Xd &&
        q4_can_trellis32_i8(j->qtype, j->layout_mode, j->base, K, cs, cc) &&
        (j->row_start & 31u) == 0u) {
        const uint32_t kf = (uint32_t)(j->qtype - Q4_QT_HVX_FNTI8_4_512) + 4u;
        const size_t tsz = q4_trellis32_tile_bytes(j->qtype);
        const uint32_t ng512 = K >> 9;
        const size_t row_tbytes = (size_t)ng512 * tsz;
        const uint32_t n_rt = (j->row_count + 31u) >> 5;
        const uint32_t rt_chunk = (n_rt + nw - 1u) / nw;
        const uint32_t rt0 = wid * rt_chunk;
        if (rt0 >= n_rt) return;
        const uint32_t rt1 = (rt0 + rt_chunk < n_rt) ? (rt0 + rt_chunk) : n_rt;
        const uint32_t rt_base = j->row_start >> 5;
        const float inv_sh = q4_exp2_neg(j->scale_exp_bias);
        const uint32_t *xp_all = (const uint32_t *)j->Xq;
        const float    *xd_all = j->Xd;
        uint8_t *fnt_ws = (j->batch_k >= 2u && vtcm && vtcm->moe.worker_scratch &&
                           vtcm->moe.worker_stride >= 16384u && wid < Q4_DSP_MAX_WORKERS)
                        ? (vtcm->moe.worker_scratch + (size_t)wid * vtcm->moe.worker_stride)
                        : NULL;
        if (fnt_ws && ((uintptr_t)fnt_ws & 127u) != 0u) fnt_ws = NULL;
        const size_t half_b = (size_t)512u * kf;
        const size_t sc_off = (size_t)1024u * kf;
        float yt[32] __attribute__((aligned(128)));
        for (uint32_t rt = rt0; rt < rt1; rt++) {
            const uint8_t *rt_ptr = j->base + (size_t)(rt_base + rt) * row_tbytes;
            const uint32_t r_off = rt << 5;
            const uint32_t n_copy = (j->row_count - r_off >= 32u) ? 32u : (j->row_count - r_off);
            /* Arm 9: Shared-decode batched FNT-i8 (unpack tile ONCE into 16 KiB VTCM scratch,
             * then 2.00 pkt/128w per token -> 2.7-4.3x less ALU on nt=4..8!). */
            if (fnt_ws && n_copy == 32u) {
                int8_t *unp_h0 = (int8_t *)fnt_ws;
                int8_t *unp_h1 = (int8_t *)(fnt_ws + 8192u);
                if (!j->accumulate) {
                    for (uint32_t t = 0u; t < j->batch_k; t++) {
                        memset(j->Y + (size_t)t * j->y_stride + r_off, 0, 32u * sizeof(float));
                    }
                }
                for (uint32_t g = 0u; g < ng512; g++) {
                    const uint8_t *tp = rt_ptr + (size_t)g * tsz;
                    q4_hvx_unpack_trellis32_fnti8_half_s8_v81(tp,          kf, unp_h0, q4_fnt_bmask_64);
                    q4_hvx_unpack_trellis32_fnti8_half_s8_v81(tp + half_b, kf, unp_h1, q4_fnt_bmask_64);
                    const uint8_t *scp = tp + sc_off;
                    uint32_t t = 0u;
                    for (; t + 4u <= j->batch_k; t += 4u) {
                        const uint32_t *xp4[4] = {
                            xp_all + (size_t)(t + 0u) * (size_t)ng512 * 128u + (size_t)g * 128u,
                            xp_all + (size_t)(t + 1u) * (size_t)ng512 * 128u + (size_t)g * 128u,
                            xp_all + (size_t)(t + 2u) * (size_t)ng512 * 128u + (size_t)g * 128u,
                            xp_all + (size_t)(t + 3u) * (size_t)ng512 * 128u + (size_t)g * 128u
                        };
                        const float dx4[4] = {
                            xd_all[(size_t)(t + 0u) * (size_t)ng512 + g] * inv_sh,
                            xd_all[(size_t)(t + 1u) * (size_t)ng512 + g] * inv_sh,
                            xd_all[(size_t)(t + 2u) * (size_t)ng512 + g] * inv_sh,
                            xd_all[(size_t)(t + 3u) * (size_t)ng512 + g] * inv_sh
                        };
                        float *y4[4] = {
                            j->Y + (size_t)(t + 0u) * j->y_stride + r_off,
                            j->Y + (size_t)(t + 1u) * j->y_stride + r_off,
                            j->Y + (size_t)(t + 2u) * j->y_stride + r_off,
                            j->Y + (size_t)(t + 3u) * j->y_stride + r_off
                        };
                        q4_hvx_dot_fnt_unpacked_tile_m4_v81(unp_h0, unp_h1, scp, xp4, dx4, y4);
                    }
                    for (; t < j->batch_k; t++) {
                        const uint32_t *xpt = xp_all + (size_t)t * (size_t)ng512 * 128u;
                        const float    *xdt = xd_all + (size_t)t * (size_t)ng512;
                        q4_hvx_dot_fnt_unpacked_tile_v81(
                            unp_h0, unp_h1, scp, xpt + (size_t)g * 128u,
                            xdt[g] * inv_sh, j->Y + (size_t)t * j->y_stride + r_off);
                    }
                }
                continue;
            }
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                const uint32_t *xpt = xp_all + (size_t)t * (size_t)ng512 * 128u;
                const float    *xdt = xd_all + (size_t)t * (size_t)ng512;
                memset(yt, 0, sizeof(yt));
                for (uint32_t g = 0u; g < ng512; g++) {
                    const uint8_t *tp = rt_ptr + (size_t)g * tsz;
                    q4_hvx_gemv_trellis32_fnti8_v81(tp, kf, xpt + (size_t)g * 128u,
                                                    xdt[g] * inv_sh, yt, q4_fnt_bmask_64);
                }
                float *yd = j->Y + (size_t)t * j->y_stride + r_off;
                if (j->accumulate) {
                    for (uint32_t i = 0u; i < n_copy; i++) yd[i] += yt[i];
                } else {
                    memcpy(yd, yt, (size_t)n_copy * sizeof(float));
                }
            }
        }
        return;
    }

    /* 1. Native Harmony Q4_LAYOUT_HVX_TILE32 (fused full-row vrmpy + DDR l2fetch!) */
    if (!use_ref && j->Xq && ((uintptr_t)j->Xq & 127u) == 0u &&
        q4_can_tile32_slice(j->qtype, j->layout_mode, j->base, K, cs, cc)) {
        uint8_t fb_512[512] __attribute__((aligned(128)));
        uint8_t *scr = vscr ? vscr : fb_512;
        const int do_pf = q4_ptr_is_ddr(vtcm, j->base);
        const uint32_t pf_ahead = 4u;
        if (do_pf) {
            uint32_t p_end = (r0 + pf_ahead < r1) ? (r0 + pf_ahead) : r1;
            for (uint32_t pr = r0; pr < p_end; pr++) {
                q4_prefetch_tile32_row(j->qtype, j->base, j->row_start + pr, K, cs, cc);
            }
        }
        /* Supports ALL batch_k >= 1 (#192/#193: accelerates K=2..15 MTP/DFlash2 verify + pp=4!). */
        const int can_4r_small = (cs == 0u && cc == K &&
                                  j->scale_exp_bias >= 0 && (K == 256u || K == 512u) &&
                                  (j->qtype == Q4_QT_HVX_Q8_G64 ||
                                   (j->qtype == Q4_QT_HVX_W4_G64 && j->Xsum != NULL)));
        const int can_32r_k512_w236 = (cs == 0u && cc == K && !j->accumulate &&
                                       j->scale_exp_bias >= 0 && K == 512u && j->Xsum != NULL &&
                                       (j->qtype == Q4_QT_HVX_W2_G64 ||
                                        j->qtype == Q4_QT_HVX_W3_G64 ||
                                        j->qtype == Q4_QT_HVX_W6_G64));
        const int can_4r_2k    = (cs == 0u && cc == K &&
                                  j->scale_exp_bias >= 0 && K >= 2048u && K <= 12288u &&
                                  (K & 2047u) == 0u && ((uintptr_t)j->Xd & 127u) == 0u &&
                                  (j->qtype == Q4_QT_HVX_Q8_G64 ||
                                   ((j->qtype == Q4_QT_HVX_W4_G64 || j->qtype == Q4_QT_HVX_W6_G64 ||
                                     j->qtype == Q4_QT_HVX_W3_G64 || j->qtype == Q4_QT_HVX_W2_G64) &&
                                    ((uintptr_t)j->Xsum & 127u) == 0u)));
        const float inv_sh_4 = q4_exp2_neg(j->scale_exp_bias);
        const size_t tbytes_4 = (can_4r_2k || can_4r_small || can_32r_k512_w236) ? q4_tile32_bytes(j->qtype, K) : 0u;
        const uint32_t nb2k = K >> 11;
        /* Arm 9: Keep scalar-read dots4 in L1D-cached stack for can_4r_small (0 VTCM scalar stalls!);
         * HVX-read 2K path keeps zero-latency per-worker VTCM scratch (all formats zero-scratch!). */
        int32_t dots4_l1[64] __attribute__((aligned(128)));
        const size_t need_d4 = (can_4r_small) ? 256u : ((size_t)nb2k * 512u);
        const uint32_t lock_k_max = (!can_4r_small && j->batch_k >= 2u &&
                                     (j->qtype == Q4_QT_HVX_Q8_G64 ||
                                      j->qtype == Q4_QT_HVX_W4_G64 ||
                                      j->qtype == Q4_QT_HVX_W6_G64))
                                  ? ((j->qtype == Q4_QT_HVX_W4_G64 && j->batch_k >= 8u)
                                     ? 8u
                                     : ((j->act_l1d_slab && K == 2048u && j->batch_k >= 6u &&
                                         (j->qtype == Q4_QT_HVX_Q8_G64 || j->qtype == Q4_QT_HVX_W4_G64))
                                        ? 6u : ((j->batch_k >= 4u) ? 4u : 2u))) : 1u;
        const size_t need_d4_lk = need_d4 * (size_t)lock_k_max;
        size_t d4_cap = 0u;
        int32_t *dots4 = NULL;
        if (can_4r_small) {
            dots4 = dots4_l1;
            d4_cap = sizeof(dots4_l1);
        } else if (vscr && need_d4_lk <= vtcm->pinned_stride) {
            dots4 = (int32_t *)vscr;
            d4_cap = vtcm->pinned_stride;
        } else if (vscr && lock_k_max == 1u && need_d4 <= vtcm->pinned_stride) {
            dots4 = (int32_t *)vscr;
            d4_cap = vtcm->pinned_stride;
        } else {
            dots4 = (int32_t *)(j->ctx->worker_dq + (size_t)wid * 12288u);
            d4_cap = 12288u;
        }

        for (uint32_t r = r0; r < r1; ) {
            const uint32_t gr = j->row_start + r;
            /* Arm 6: Full-tile 32-row fused Q8_G64 K=256 GEMV (pins xq/xd, HVX non-FTZ scales,
             * zero scalar loop, single vmemu store of 32 floats!). */
            if (can_4r_small && j->qtype == Q4_QT_HVX_Q8_G64 && K == 256u &&
                !j->accumulate && (r + 32u <= r1) && ((gr & 31u) == 0u)) {
                const uint8_t *tile = j->base + (size_t)(gr >> 5) * tbytes_4;
                const int8_t   *q0  = (const int8_t *)tile;
                const uint16_t *sr0 = (const uint16_t *)(tile + 32u * 256u);
                for (uint32_t t = 0u; t < j->batch_k; t++) {
                    q4_hvx_gemv_t32_q8_k256_32rows_v81(
                        q0, sr0, j->Xq + (size_t)t * 256u, j->Xd + (size_t)t * 4u,
                        inv_sh_4, j->Y + (size_t)t * j->y_stride + r);
                }
                r += 32u;
                continue;
            }
            /* Arm 9 + Mastery Wave: Full-tile 32-row fused Q8_G64 K=512 GEMV (compact L1D M=2..6 lockstep!). */
            if (can_4r_small && j->qtype == Q4_QT_HVX_Q8_G64 && K == 512u &&
                !j->accumulate && (r + 32u <= r1) && ((gr & 31u) == 0u)) {
                const uint8_t *tile = j->base + (size_t)(gr >> 5) * tbytes_4;
                const int8_t   *q0  = (const int8_t *)tile;
                const uint16_t *sr0 = (const uint16_t *)(tile + 32u * 512u);
                if (j->act_l1d_slab && j->batch_k >= 2u && j->batch_k <= Q4_ACT_L1D_MAX_M &&
                    j->y_stride < (1u << 27)) {
                    q4_hvx_gemv_t32_q8_k512_32rows_m_l1d_v81(
                        q0, sr0, j->act_l1d_slab,
                        (j->y_stride << 4) | (j->batch_k & 0xFu),
                        inv_sh_4, j->Y + r);
                } else {
                    for (uint32_t t = 0u; t < j->batch_k; t++) {
                        const int8_t *xqt = j->act_l1d_slab ? q4_act_l1d_g64_q_cptr(j->act_l1d_slab, 512u, t)
                                                            : (j->Xq + (size_t)t * 512u);
                        const float  *xdt = j->act_l1d_slab ? q4_act_l1d_g64_d_cptr(j->act_l1d_slab, 512u, t)
                                                            : (j->Xd + (size_t)t * 8u);
                        q4_hvx_gemv_t32_q8_k512_32rows_v81(
                            q0, sr0, xqt, xdt, inv_sh_4, j->Y + (size_t)t * j->y_stride + r);
                    }
                }
                r += 32u;
                continue;
            }
            /* C1 + Mastery Wave: Full-tile 32-row fused W4_G64 K=256 & K=512 GEMV (compact L1D M=2..6 lockstep!). */
            if (can_4r_small && j->qtype == Q4_QT_HVX_W4_G64 &&
                !j->accumulate && (r + 32u <= r1) && ((gr & 31u) == 0u)) {
                const uint8_t *tile = j->base + (size_t)(gr >> 5) * tbytes_4;
                const uint16_t *sr0 = (const uint16_t *)(tile + (size_t)16u * K);
                const uint32_t ng = K >> 6;
                if (K == 512u && j->act_l1d_slab && j->batch_k >= 2u &&
                    j->batch_k <= Q4_ACT_L1D_MAX_M && j->y_stride < (1u << 27)) {
                    q4_hvx_gemv_t32_w4_k512_32rows_m_l1d_v81(
                        tile, sr0, j->act_l1d_slab,
                        (j->y_stride << 4) | (j->batch_k & 0xFu),
                        inv_sh_4, j->Y + r);
                } else {
                    for (uint32_t t = 0u; t < j->batch_k; t++) {
                        const int8_t  *xqt = j->act_l1d_slab ? q4_act_l1d_g64_q_cptr(j->act_l1d_slab, K, t)
                                                             : (j->Xq + (size_t)t * K);
                        const void *const xds[2] = {
                            j->act_l1d_slab ? q4_act_l1d_g64_d_cptr(j->act_l1d_slab, K, t)   : (j->Xd   + (size_t)t * ng),
                            j->act_l1d_slab ? q4_act_l1d_g64_sum_cptr(j->act_l1d_slab, K, t) : (j->Xsum + (size_t)t * ng)
                        };
                        if (K == 256u) {
                            q4_hvx_gemv_t32_w4_k256_32rows_v81(
                                tile, sr0, xqt, xds,
                                inv_sh_4, j->Y + (size_t)t * j->y_stride + r);
                        } else {
                            q4_hvx_gemv_t32_w4_k512_32rows_v81(
                                tile, sr0, xqt, xds,
                                inv_sh_4, j->Y + (size_t)t * j->y_stride + r);
                        }
                    }
                }
                r += 32u;
                continue;
            }
            /* C1: Full-tile 32-row fused W2_G64, W3_G64, & W6_G64 K=512 GEMV (MoE down_proj)! */
            if (can_32r_k512_w236 && (r + 32u <= r1) && ((gr & 31u) == 0u)) {
                const uint8_t *tile = j->base + (size_t)(gr >> 5) * tbytes_4;
                if (j->qtype == Q4_QT_HVX_W2_G64) {
                    const uint16_t *sr0 = (const uint16_t *)(tile + 8u * 512u);
                    for (uint32_t t = 0u; t < j->batch_k; t++) {
                        const void *const xds[2] = { j->Xd + (size_t)t * 8u, j->Xsum + (size_t)t * 8u };
                        q4_hvx_gemv_t32_w2_k512_32rows_v81(
                            tile, sr0, j->Xq + (size_t)t * 512u, xds,
                            inv_sh_4, j->Y + (size_t)t * j->y_stride + r);
                    }
                } else if (j->qtype == Q4_QT_HVX_W3_G64) {
                    const uint8_t  *hi0 = tile + 8u * 512u;
                    const uint16_t *sr0 = (const uint16_t *)(tile + 12u * 512u);
                    for (uint32_t t = 0u; t < j->batch_k; t++) {
                        const void *const args[3] = { hi0, j->Xd + (size_t)t * 8u, j->Xsum + (size_t)t * 8u };
                        q4_hvx_gemv_t32_w3_k512_32rows_v81(
                            tile, sr0, j->Xq + (size_t)t * 512u, args,
                            inv_sh_4, j->Y + (size_t)t * j->y_stride + r);
                    }
                } else { /* Q4_QT_HVX_W6_G64 */
                    const uint8_t  *h20 = tile + 16u * 512u;
                    const uint16_t *sr0 = (const uint16_t *)(tile + 24u * 512u);
                    for (uint32_t t = 0u; t < j->batch_k; t++) {
                        const void *const args[3] = { h20, j->Xd + (size_t)t * 8u, j->Xsum + (size_t)t * 8u };
                        q4_hvx_gemv_t32_w6_k512_32rows_v81(
                            tile, sr0, j->Xq + (size_t)t * 512u, args,
                            inv_sh_4, j->Y + (size_t)t * j->y_stride + r);
                    }
                }
                r += 32u;
                continue;
            }
            if (can_4r_small && (r + 4u <= r1) && ((gr & 3u) == 0u)) {
                const uint8_t *tile = j->base + (size_t)(gr >> 5) * tbytes_4;
                const uint32_t tr   = gr & 31u;
                const uint32_t ng   = K >> 6; /* 4 or 8 */
                const int is_q8     = (j->qtype == Q4_QT_HVX_Q8_G64);
                const uint16_t *sr0 = (const uint16_t *)(tile + (size_t)(is_q8 ? 32u : 16u) * K +
                                                         (size_t)tr * ng * 2u);
                for (uint32_t t = 0u; t < j->batch_k; t++) {
                    const int8_t  *xqt = j->act_l1d_slab ? q4_act_l1d_g64_q_cptr(j->act_l1d_slab, K, t)
                                                         : (j->Xq + (size_t)t * K);
                    const float   *xdt = j->act_l1d_slab ? q4_act_l1d_g64_d_cptr(j->act_l1d_slab, K, t)
                                                         : (j->Xd + (size_t)t * ng);
                    const int32_t *xst = j->act_l1d_slab ? q4_act_l1d_g64_sum_cptr(j->act_l1d_slab, K, t)
                                                         : (j->Xsum ? (j->Xsum + (size_t)t * ng) : NULL);
                    float out4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    for (uint32_t seg = 0u; seg < K; seg += 256u) {
                        const uint32_t g0 = seg >> 6;
                        if (is_q8) {
                            q4_hvx_dot_t32_q8_k256_4rows_v81(
                                (const int8_t *)(tile + (size_t)tr * K + seg), K, xqt + seg, dots4);
                            for (uint32_t i = 0u; i < 4u; i++) {
                                const uint16_t *sri = sr0 + (size_t)i * ng + g0;
                                float a0 = (q4_f16_to_f32_fast(sri[0]) * xdt[g0 + 0u]) * (float)dots4[2u * i + 0u];
                                float a1 = (q4_f16_to_f32_fast(sri[1]) * xdt[g0 + 1u]) * (float)dots4[2u * i + 1u];
                                float a2 = (q4_f16_to_f32_fast(sri[2]) * xdt[g0 + 2u]) * (float)dots4[8u + 2u * i + 0u];
                                float a3 = (q4_f16_to_f32_fast(sri[3]) * xdt[g0 + 3u]) * (float)dots4[8u + 2u * i + 1u];
                                out4[i] += (a0 + a1) + (a2 + a3);
                            }
                        } else {
                            q4_hvx_dot_t32_w4_k256_4rows_v81(
                                tile + (size_t)tr * (K >> 1) + (seg >> 1), K >> 1, xqt + seg, dots4);
                            for (uint32_t i = 0u; i < 4u; i++) {
                                const uint16_t *sri = sr0 + (size_t)i * ng + g0;
                                float a0 = (q4_f16_to_f32_fast(sri[0]) * xdt[g0 + 0u]) * (float)(2 * dots4[2u * i + 0u]      - 15 * xst[g0 + 0u]);
                                float a1 = (q4_f16_to_f32_fast(sri[1]) * xdt[g0 + 1u]) * (float)(2 * dots4[2u * i + 1u]      - 15 * xst[g0 + 1u]);
                                float a2 = (q4_f16_to_f32_fast(sri[2]) * xdt[g0 + 2u]) * (float)(2 * dots4[8u + 2u * i + 0u] - 15 * xst[g0 + 2u]);
                                float a3 = (q4_f16_to_f32_fast(sri[3]) * xdt[g0 + 3u]) * (float)(2 * dots4[8u + 2u * i + 1u] - 15 * xst[g0 + 3u]);
                                out4[i] += (a0 + a1) + (a2 + a3);
                            }
                        }
                    }
                    float *yt = j->Y + (size_t)t * j->y_stride + r;
                    if (j->accumulate) {
                        yt[0] += out4[0] * inv_sh_4; yt[1] += out4[1] * inv_sh_4;
                        yt[2] += out4[2] * inv_sh_4; yt[3] += out4[3] * inv_sh_4;
                    } else {
                        yt[0]  = out4[0] * inv_sh_4; yt[1]  = out4[1] * inv_sh_4;
                        yt[2]  = out4[2] * inv_sh_4; yt[3]  = out4[3] * inv_sh_4;
                    }
                }
                r += 4u;
                continue;
            }
            if (can_4r_2k && (r + 4u <= r1) && ((gr & 3u) == 0u)) {
                if (do_pf) {
                    uint32_t p_end = (r + 4u + pf_ahead < r1) ? (r + 4u + pf_ahead) : r1;
                    for (uint32_t pr = r + pf_ahead; pr < p_end; pr++) {
                        q4_prefetch_tile32_row(j->qtype, j->base, j->row_start + pr, K, 0u, K);
                    }
                }
                const uint8_t *tile = j->base + (size_t)(gr >> 5) * tbytes_4;
                const uint32_t tr   = gr & 31u;
                const uint32_t ng   = K >> 6; /* always multiple of 32 -> xdt/xst 128B aligned! */
                if (j->act_l1d_slab && K == 2048u && j->batch_k <= Q4_ACT_L1D_MAX_M &&
                    (j->qtype == Q4_QT_HVX_Q8_G64 || j->qtype == Q4_QT_HVX_W4_G64)) {
                    /* Mastery Wave: Compact L1D Q8 slab (2,304 B/row, M=6 = 13.5 KiB < 32 KiB L1D)
                     * with 1x-weight-read k6/k4/k2/k1 dots + 1x-FP16-scale-decode multi-token epilogue! */
                    const uint32_t xs = Q4_ACT_L1D_G64_K2048_STRIDE;
                    const uint16_t *sr0 = (j->qtype == Q4_QT_HVX_Q8_G64)
                        ? (const uint16_t *)(tile + (size_t)32u * 2048u + (size_t)tr * 32u * 2u)
                        : (const uint16_t *)(tile + (size_t)16u * 2048u + (size_t)tr * 32u * 2u);
                    const uint32_t bias_c = (j->qtype == Q4_QT_HVX_W4_G64) ? 15u : 0u;
                    float out_m4[Q4_ACT_L1D_MAX_M * 4u];
                    for (uint32_t t0 = 0u; t0 < j->batch_k; ) {
                        uint32_t step = 1u;
                        if (j->qtype == Q4_QT_HVX_W4_G64 && t0 + 8u <= j->batch_k && need_d4 * 8u <= d4_cap) step = 8u;
                        else if (t0 + 6u <= j->batch_k && need_d4 * 6u <= d4_cap) step = 6u;
                        else if (t0 + 4u <= j->batch_k && need_d4 * 4u <= d4_cap) step = 4u;
                        else if (t0 + 2u <= j->batch_k && need_d4 * 2u <= d4_cap) step = 2u;
                        const uint8_t *slab_t0 = j->act_l1d_slab + (size_t)t0 * xs;
                        if (j->qtype == Q4_QT_HVX_Q8_G64) {
                            const int8_t *qr0 = (const int8_t *)(tile + (size_t)tr * 2048u);
                            if (step == 6u) {
                                q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81(qr0, 2048u, slab_t0, xs, 1u, dots4);
                                q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81(qr0 + 2u * 2048u, 2048u, slab_t0, xs, 1u, dots4 + 64u);
                            } else if (step == 4u) {
                                q4_hvx_dot_t32_q8_2048_2rows_k4_v81(qr0, 2048u, (const int8_t *)slab_t0, xs, 1u, dots4);
                                q4_hvx_dot_t32_q8_2048_2rows_k4_v81(qr0 + 2u * 2048u, 2048u, (const int8_t *)slab_t0, xs, 1u, dots4 + 64u);
                            } else if (step == 2u) {
                                q4_hvx_dot_t32_q8_2048_2rows_k2_v81(qr0, 2048u, (const int8_t *)slab_t0, xs, 1u, dots4);
                                q4_hvx_dot_t32_q8_2048_2rows_k2_v81(qr0 + 2u * 2048u, 2048u, (const int8_t *)slab_t0, xs, 1u, dots4 + 64u);
                            } else {
                                q4_hvx_dot_t32_q8_2048_4rows_v81(qr0, 2048u, (const int8_t *)slab_t0, 1u, dots4);
                            }
                        } else {
                            const uint8_t *qr0 = tile + (size_t)tr * 1024u;
                            if (step == 8u) {
                                q4_hvx_dot_t32_w4_2048_2rows_k8_v81(qr0, 1024u, (const int8_t *)slab_t0, xs, 1u, dots4);
                                q4_hvx_dot_t32_w4_2048_2rows_k8_v81(qr0 + 2u * 1024u, 1024u, (const int8_t *)slab_t0, xs, 1u, dots4 + 64u);
                            } else if (step == 6u) {
                                q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81(qr0, 1024u, slab_t0, xs, 1u, dots4);
                                q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81(qr0 + 2u * 1024u, 1024u, slab_t0, xs, 1u, dots4 + 64u);
                            } else if (step == 4u) {
                                q4_hvx_dot_t32_w4_2048_2rows_k4_v81(qr0, 1024u, (const int8_t *)slab_t0, xs, 1u, dots4);
                                q4_hvx_dot_t32_w4_2048_2rows_k4_v81(qr0 + 2u * 1024u, 1024u, (const int8_t *)slab_t0, xs, 1u, dots4 + 64u);
                            } else if (step == 2u) {
                                q4_hvx_dot_t32_w4_2048_2rows_k2_v81(qr0, 1024u, (const int8_t *)slab_t0, xs, 1u, dots4);
                                q4_hvx_dot_t32_w4_2048_2rows_k2_v81(qr0 + 2u * 1024u, 1024u, (const int8_t *)slab_t0, xs, 1u, dots4 + 64u);
                            } else {
                                q4_hvx_dot_t32_w4_2048_4rows_v81(qr0, 1024u, (const int8_t *)slab_t0, 1u, dots4);
                            }
                        }
                        q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81(
                            dots4, slab_t0, sr0, (step << 16) | bias_c, inv_sh_4, out_m4);
                        for (uint32_t s = 0u; s < step; s++) {
                            float *yt = j->Y + (size_t)(t0 + s) * j->y_stride + r;
                            const float *o4 = out_m4 + (size_t)s * 4u;
                            if (j->accumulate) {
                                yt[0] += o4[0]; yt[1] += o4[1]; yt[2] += o4[2]; yt[3] += o4[3];
                            } else {
                                yt[0]  = o4[0]; yt[1]  = o4[1]; yt[2]  = o4[2]; yt[3]  = o4[3];
                            }
                        }
                        t0 += step;
                    }
                    r += 4u;
                    continue;
                }
                const int has_lock_2k = (j->qtype == Q4_QT_HVX_Q8_G64 ||
                                         j->qtype == Q4_QT_HVX_W4_G64 ||
                                         j->qtype == Q4_QT_HVX_W6_G64);
                for (uint32_t t0 = 0u; t0 < j->batch_k; ) {
                    uint32_t step = 1u;
                    if (has_lock_2k) {
                        if (j->qtype == Q4_QT_HVX_W4_G64 && t0 + 8u <= j->batch_k && need_d4 * 8u <= d4_cap) step = 8u;
                        else if (t0 + 4u <= j->batch_k && need_d4 * 4u <= d4_cap) step = 4u;
                        else if (t0 + 2u <= j->batch_k && need_d4 * 2u <= d4_cap) step = 2u;
                    }
                    const int8_t *xq0 = j->Xq + (size_t)t0 * K;
                    if (step >= 2u) {
                        /* C1 + Wave 1K/150 2A-1: Lockstep K=2/4/8 weight pass (2x/4x/8x fewer weight loads!). */
                        const uint16_t *sr0 = NULL;
                        int32_t bias_c = 0;
                        if (j->qtype == Q4_QT_HVX_Q8_G64) {
                            const int8_t *qr0 = (const int8_t *)(tile + (size_t)tr * K);
                            sr0 = (const uint16_t *)(tile + (size_t)32u * K + (size_t)tr * ng * 2u);
                            if (step == 4u) {
                                q4_hvx_dot_t32_q8_2048_2rows_k4_v81(qr0, K, xq0, K, nb2k, dots4);
                                q4_hvx_dot_t32_q8_2048_2rows_k4_v81(qr0 + (size_t)2u * K, K, xq0, K, nb2k, dots4 + (size_t)2u * ng);
                            } else {
                                q4_hvx_dot_t32_q8_2048_2rows_k2_v81(qr0, K, xq0, K, nb2k, dots4);
                                q4_hvx_dot_t32_q8_2048_2rows_k2_v81(qr0 + (size_t)2u * K, K, xq0, K, nb2k, dots4 + (size_t)2u * ng);
                            }
                            bias_c = 0;
                        } else if (j->qtype == Q4_QT_HVX_W4_G64) {
                            const uint32_t rs = K >> 1;
                            const uint8_t *qr0 = tile + (size_t)tr * rs;
                            sr0 = (const uint16_t *)(tile + (size_t)16u * K + (size_t)tr * ng * 2u);
                            if (step == 8u) {
                                q4_hvx_dot_t32_w4_2048_2rows_k8_v81(qr0, rs, xq0, K, nb2k, dots4);
                                q4_hvx_dot_t32_w4_2048_2rows_k8_v81(qr0 + (size_t)2u * rs, rs, xq0, K, nb2k, dots4 + (size_t)2u * ng);
                            } else if (step == 4u) {
                                q4_hvx_dot_t32_w4_2048_2rows_k4_v81(qr0, rs, xq0, K, nb2k, dots4);
                                q4_hvx_dot_t32_w4_2048_2rows_k4_v81(qr0 + (size_t)2u * rs, rs, xq0, K, nb2k, dots4 + (size_t)2u * ng);
                            } else {
                                q4_hvx_dot_t32_w4_2048_2rows_k2_v81(qr0, rs, xq0, K, nb2k, dots4);
                                q4_hvx_dot_t32_w4_2048_2rows_k2_v81(qr0 + (size_t)2u * rs, rs, xq0, K, nb2k, dots4 + (size_t)2u * ng);
                            }
                            bias_c = 15;
                        } else { /* Q4_QT_HVX_W6_G64 */
                            const uint32_t l4s = K >> 1;
                            const uint32_t h2s = K >> 2;
                            const uint8_t *l4 = tile + (size_t)tr * l4s;
                            const uint8_t *h2 = tile + (size_t)16u * K + (size_t)tr * h2s;
                            sr0 = (const uint16_t *)(tile + (size_t)24u * K + (size_t)tr * ng * 2u);
                            if (step == 4u) {
                                q4_hvx_dot_t32_w6_2048_2rows_k4_v81(l4, h2, xq0, K, nb2k, dots4);
                                q4_hvx_dot_t32_w6_2048_2rows_k4_v81(l4 + (size_t)2u * l4s, h2 + (size_t)2u * h2s, xq0, K, nb2k, dots4 + (size_t)2u * ng);
                            } else {
                                q4_hvx_dot_t32_w6_2048_2rows_k2_v81(l4, h2, xq0, K, nb2k, dots4);
                                q4_hvx_dot_t32_w6_2048_2rows_k2_v81(l4 + (size_t)2u * l4s, h2 + (size_t)2u * h2s, xq0, K, nb2k, dots4 + (size_t)2u * ng);
                            }
                            bias_c = 63;
                        }
                        for (uint32_t s = 0u; s < step; s++) {
                            const uint32_t t = t0 + s;
                            const float   *xdt = j->Xd   + (size_t)t * ng;
                            const int32_t *xst = (bias_c && j->Xsum) ? (j->Xsum + (size_t)t * ng) : NULL;
                            const int32_t *dt  = dots4 + (size_t)s * 4u * ng;
                            float out4[4];
                            if (nb2k == 1u) {
                                q4_hvx_scale_dot_g64_k2048_4rows_v81(dt, xst, sr0, xdt, bias_c, out4);
                            } else if ((nb2k & 1u) == 0u) {
                                q4_hvx_scale_dot_g64_k2048_4rows_nb_v81(
                                    dt, xst, sr0, xdt, (nb2k << 16) | (uint32_t)bias_c, out4);
                            } else {
                                for (uint32_t i = 0u; i < 4u; i++) {
                                    out4[i] = q4_combine_t32_g64_row(dt + (size_t)i * ng, xst,
                                                                     (const uint8_t *)(sr0 + (size_t)i * ng),
                                                                     xdt, bias_c, ng, j->scale_exp_bias);
                                }
                            }
                            float *yt = j->Y + (size_t)t * j->y_stride + r;
                            if (j->accumulate) {
                                yt[0] += out4[0] * inv_sh_4; yt[1] += out4[1] * inv_sh_4;
                                yt[2] += out4[2] * inv_sh_4; yt[3] += out4[3] * inv_sh_4;
                            } else {
                                yt[0]  = out4[0] * inv_sh_4; yt[1]  = out4[1] * inv_sh_4;
                                yt[2]  = out4[2] * inv_sh_4; yt[3]  = out4[3] * inv_sh_4;
                            }
                        }
                        t0 += step;
                        continue;
                    }
                    const uint32_t t = t0;
                    const int8_t  *xqt = xq0;
                    const float   *xdt = j->Xd   + (size_t)t * ng;
                    const int32_t *xst = j->Xsum ? (j->Xsum + (size_t)t * ng) : NULL;
                    float out4[4];
                    if (j->qtype == Q4_QT_HVX_Q8_G64) {
                        const int8_t *qr0 = (const int8_t *)(tile + (size_t)tr * K);
                        const uint16_t *sr0 = (const uint16_t *)(tile + (size_t)32u * K + (size_t)tr * ng * 2u);
                        q4_hvx_dot_t32_q8_2048_4rows_v81(qr0, K, xqt, nb2k, dots4);
                        if (nb2k == 1u) {
                            q4_hvx_scale_dot_g64_k2048_4rows_v81(dots4, NULL, sr0, xdt, 0, out4);
                        } else if ((nb2k & 1u) == 0u) {
                            q4_hvx_scale_dot_g64_k2048_4rows_nb_v81(dots4, NULL, sr0, xdt, nb2k << 16, out4);
                        } else {
                            for (uint32_t i = 0u; i < 4u; i++) {
                                out4[i] = q4_combine_t32_g64_row(dots4 + (size_t)i * ng, NULL,
                                                                 (const uint8_t *)(sr0 + (size_t)i * ng),
                                                                 xdt, 0, ng, j->scale_exp_bias);
                            }
                        }
                    } else if (j->qtype == Q4_QT_HVX_W4_G64) {
                        const uint8_t *qr0 = tile + (size_t)tr * (K >> 1);
                        const uint16_t *sr0 = (const uint16_t *)(tile + (size_t)16u * K + (size_t)tr * ng * 2u);
                        q4_hvx_dot_t32_w4_2048_4rows_v81(qr0, K >> 1, xqt, nb2k, dots4);
                        if (nb2k == 1u) {
                            q4_hvx_scale_dot_g64_k2048_4rows_v81(dots4, xst, sr0, xdt, 15, out4);
                        } else if ((nb2k & 1u) == 0u) {
                            q4_hvx_scale_dot_g64_k2048_4rows_nb_v81(dots4, xst, sr0, xdt, (nb2k << 16) | 15u, out4);
                        } else {
                            for (uint32_t i = 0u; i < 4u; i++) {
                                out4[i] = q4_combine_t32_g64_row(dots4 + (size_t)i * ng, xst,
                                                                 (const uint8_t *)(sr0 + (size_t)i * ng),
                                                                 xdt, 15, ng, j->scale_exp_bias);
                            }
                        }
                    } else if (j->qtype == Q4_QT_HVX_W6_G64) {
                        const uint8_t *l4 = tile + (size_t)tr * (K >> 1);
                        const uint8_t *h2 = tile + (size_t)16u * K + (size_t)tr * (K >> 2);
                        const uint16_t *sr0 = (const uint16_t *)(tile + (size_t)24u * K + (size_t)tr * ng * 2u);
                        q4_hvx_dot_t32_w6_2048_4rows_v81(l4, h2, xqt, nb2k, dots4);
                        if (nb2k == 1u) {
                            q4_hvx_scale_dot_g64_k2048_4rows_v81(dots4, xst, sr0, xdt, 63, out4);
                        } else if ((nb2k & 1u) == 0u) {
                            q4_hvx_scale_dot_g64_k2048_4rows_nb_v81(dots4, xst, sr0, xdt, (nb2k << 16) | 63u, out4);
                        } else {
                            for (uint32_t i = 0u; i < 4u; i++) {
                                out4[i] = q4_combine_t32_g64_row(dots4 + (size_t)i * ng, xst,
                                                                 (const uint8_t *)(sr0 + (size_t)i * ng),
                                                                 xdt, 63, ng, j->scale_exp_bias);
                            }
                        }
                    } else if (j->qtype == Q4_QT_HVX_W3_G64) {
                        const uint8_t *lo0 = tile + (size_t)tr * (K >> 2);
                        const uint8_t *hi0 = tile + (size_t)8u * K + (size_t)(tr >> 1) * (K >> 2);
                        const uint16_t *sr0 = (const uint16_t *)(tile + (size_t)12u * K + (size_t)tr * ng * 2u);
                        q4_hvx_dot_t32_w3_2048_4rows_v81(lo0, hi0, xqt, nb2k, dots4);
                        if (nb2k == 1u) {
                            q4_hvx_scale_dot_g64_k2048_4rows_v81(dots4, xst, sr0, xdt, 7, out4);
                        } else if ((nb2k & 1u) == 0u) {
                            q4_hvx_scale_dot_g64_k2048_4rows_nb_v81(dots4, xst, sr0, xdt, (nb2k << 16) | 7u, out4);
                        } else {
                            for (uint32_t i = 0u; i < 4u; i++) {
                                out4[i] = q4_combine_t32_g64_row(dots4 + (size_t)i * ng, xst,
                                                                 (const uint8_t *)(sr0 + (size_t)i * ng),
                                                                 xdt, 7, ng, j->scale_exp_bias);
                            }
                        }
                    } else { /* Q4_QT_HVX_W2_G64: zero-vextract 4-row lockstep! */
                        const uint8_t *qr0 = tile + (size_t)tr * (K >> 2);
                        const uint16_t *sr0 = (const uint16_t *)(tile + (size_t)8u * K + (size_t)tr * ng * 2u);
                        q4_hvx_dot_t32_w2_2048_4rows_v81(qr0, xqt, nb2k, dots4);
                        if (nb2k == 1u) {
                            q4_hvx_scale_dot_g64_k2048_4rows_v81(dots4, xst, sr0, xdt, 3, out4);
                        } else if ((nb2k & 1u) == 0u) {
                            q4_hvx_scale_dot_g64_k2048_4rows_nb_v81(dots4, xst, sr0, xdt, (nb2k << 16) | 3u, out4);
                        } else {
                            for (uint32_t i = 0u; i < 4u; i++) {
                                out4[i] = q4_combine_t32_g64_row(dots4 + (size_t)i * ng, xst,
                                                                 (const uint8_t *)(sr0 + (size_t)i * ng),
                                                                 xdt, 3, ng, j->scale_exp_bias);
                            }
                        }
                    }
                    float *yt = j->Y + (size_t)t * j->y_stride + r;
                    if (j->accumulate) {
                        yt[0] += out4[0] * inv_sh_4; yt[1] += out4[1] * inv_sh_4;
                        yt[2] += out4[2] * inv_sh_4; yt[3] += out4[3] * inv_sh_4;
                    } else {
                        yt[0]  = out4[0] * inv_sh_4; yt[1]  = out4[1] * inv_sh_4;
                        yt[2]  = out4[2] * inv_sh_4; yt[3]  = out4[3] * inv_sh_4;
                    }
                    t0 += 1u;
                }
                r += 4u;
                continue;
            }
            if (do_pf && r + pf_ahead < r1) {
                q4_prefetch_tile32_row(j->qtype, j->base, gr + pf_ahead, K, cs, cc);
            }
            if (j->act_l1d_slab) {
                for (uint32_t t = 0u; t < j->batch_k; t++) {
                    q4_dot_tile32_row_batch_hvx(
                        j->qtype, j->scale_exp_bias, j->base, gr, K, cs, cc,
                        q4_act_l1d_g64_q_cptr(j->act_l1d_slab, K, t),
                        q4_act_l1d_g64_d_cptr(j->act_l1d_slab, K, t),
                        q4_act_l1d_g64_sum_cptr(j->act_l1d_slab, K, t),
                        1u, scr, &acc[t]);
                }
            } else {
                q4_dot_tile32_row_batch_hvx(j->qtype, j->scale_exp_bias, j->base,
                                            gr, K, cs, cc,
                                            j->Xq, j->Xd, j->Xsum, j->batch_k, scr, acc);
            }
            q4_store_row_batch(j->Y, j->y_stride, r, j->batch_k, acc, 1.0f, j->accumulate);
            r += 1u;
        }
        return;
    }

    /* 2. Vectorized legacy GGML (HVX_PLANAR & GGML_RAW, Q8_G32 + vrmpy + VTCM vgather!) */
    if (!use_ref && j->use_legacy_hvx && j->Xq && ((uintptr_t)j->Xq & 127u) == 0u) {
        uint8_t *scr = vscr ? vscr : (uint8_t *)(j->ctx->worker_dq + (size_t)wid * 12288u);
        const q4_vtcm_luts_t *luts = (vtcm && vtcm->luts.base) ? &vtcm->luts : NULL;
        for (uint32_t r = r0; r < r1; r++) {
            q4_dot_legacy_row_batch_hvx(j->qtype, j->layout_mode, j->scale_exp_bias,
                                        j->base, j->plane_off, j->row_start + r, K, cs, cc,
                                        j->Xq, j->Xd, j->Xsum, j->batch_k, luts, scr, acc);
            q4_store_row_batch(j->Y, j->y_stride, r, j->batch_k, acc, 1.0f, j->accumulate);
        }
        return;
    }

    /* 3. Exact uncompressed F32 / BF16 (qf32 w/ FP32 acts!) / F16 HVX dots */
    if (!use_ref && j->X && j->qtype == Q4_QT_F32 && (K & 31u) == 0u &&
        (cs & 31u) == 0u && (cc & 31u) == 0u &&
        ((uintptr_t)j->base & 127u) == 0u && ((uintptr_t)j->X & 127u) == 0u) {
        const float *wf = (const float *)j->base;
        for (uint32_t r = r0; r < r1; r++) {
            const float *wr = wf + (size_t)(j->row_start + r) * K + cs;
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                float v = q4_hvx_dot_f32_f32_v81(wr, j->X + (size_t)t * cc, cc);
                if (j->accumulate) j->Y[(size_t)t * j->y_stride + r] += v;
                else               j->Y[(size_t)t * j->y_stride + r]  = v;
            }
        }
        return;
    }
    if (!use_ref && j->X && j->qtype == Q4_QT_BF16 && (K & 63u) == 0u &&
        (cs & 63u) == 0u && (cc & 63u) == 0u &&
        ((uintptr_t)j->base & 127u) == 0u && ((uintptr_t)j->X & 127u) == 0u) {
        const uint16_t *wb = (const uint16_t *)j->base;
        const float inv_sh = q4_exp2_neg(j->scale_exp_bias);
        for (uint32_t r = r0; r < r1; r++) {
            const uint16_t *wr = wb + (size_t)(j->row_start + r) * K + cs;
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                float v = q4_hvx_dot_bf16_f32_v81(wr, j->X + (size_t)t * cc, cc) * inv_sh;
                if (j->accumulate) j->Y[(size_t)t * j->y_stride + r] += v;
                else               j->Y[(size_t)t * j->y_stride + r]  = v;
            }
        }
        return;
    }
    if (!use_ref && j->X && j->qtype == Q4_QT_HVX_P12_BF16 && (K & 255u) == 0u &&
        (cs & 255u) == 0u && (cc & 255u) == 0u &&
        ((uintptr_t)j->base & 127u) == 0u && ((uintptr_t)j->X & 127u) == 0u) {
        q4_p12_mat_hdr_t ph;
        memcpy(&ph, j->base, sizeof(ph));
        if (ph.magic == Q4_P12_MAT_MAGIC && (ph.flags & Q4_P12_FLAG_EX_SPLIT256)) {
            const uint8_t  *vlut = j->base + 128u;
            const uint8_t  *sm_b = j->base + ph.sm_off;
            const uint8_t  *ex_b = j->base + ph.ex_off;
            const uint32_t *rp   = (const uint32_t *)(j->base + ph.rowptr_off);
            const uint32_t *ec   = (const uint32_t *)(j->base + ph.ecol_off);
            const float    *ev   = (const float    *)(j->base + ph.ev_off);
            const float inv_sh = q4_exp2_neg(j->scale_exp_bias);
            const uint32_t col_end = cs + cc;
            for (uint32_t r = r0; r < r1; r++) {
                const uint32_t row  = j->row_start + r;
                const uint8_t *sm_r = sm_b + (size_t)row * K + cs;
                const uint8_t *ex_r = ex_b + (size_t)row * (K >> 1) + (cs >> 1);
                const uint32_t ks   = rp[row];
                const uint32_t ke   = rp[row + 1u];
                for (uint32_t t = 0u; t < j->batch_k; t++) {
                    const float *xt = j->X + (size_t)t * cc;
                    float acc = q4_hvx_dot_p12_f32_v81(sm_r, ex_r, vlut, xt, cc);
                    for (uint32_t k = ks; k < ke; k++) {
                        uint32_t col = ec[k];
                        if (col >= cs && col < col_end) acc += ev[k] * xt[col - cs];
                    }
                    float v = acc * inv_sh;
                    if (j->accumulate) j->Y[(size_t)t * j->y_stride + r] += v;
                    else               j->Y[(size_t)t * j->y_stride + r]  = v;
                }
            }
            return;
        }
    }
    if (!use_ref && j->X && j->qtype == Q4_QT_F16 && (K & 63u) == 0u &&
        (cs & 63u) == 0u && (cc & 63u) == 0u &&
        ((uintptr_t)j->base & 127u) == 0u && ((uintptr_t)j->X & 127u) == 0u) {
        /* Arm 6: Direct 0-ULP non-FTZ FP16 x FP32 HVX dot (zero memalign, zero scalar f32->f16!). */
        const uint16_t *wh = (const uint16_t *)j->base;
        const float inv_sh = q4_exp2_neg(j->scale_exp_bias);
        for (uint32_t r = r0; r < r1; r++) {
            const uint16_t *wr = wh + (size_t)(j->row_start + r) * K + cs;
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                float v = q4_hvx_dot_f16_f32_v81(wr, j->X + (size_t)t * cc, cc) * inv_sh;
                if (j->accumulate) j->Y[(size_t)t * j->y_stride + r] += v;
                else               j->Y[(size_t)t * j->y_stride + r]  = v;
            }
        }
        return;
    }
    if (!use_ref && j->qtype == Q4_QT_F16 && j->Xf16 && (K & 63u) == 0u &&
        (cs & 63u) == 0u && (cc & 63u) == 0u &&
        ((uintptr_t)j->base & 127u) == 0u && ((uintptr_t)j->Xf16 & 127u) == 0u) {
        const uint16_t *wh = (const uint16_t *)j->base;
        const float inv_sh = q4_exp2_neg(j->scale_exp_bias);
        for (uint32_t r = r0; r < r1; r++) {
            const uint16_t *wr = wh + (size_t)(j->row_start + r) * K + cs;
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                float v = q4_hvx_dot_f16_f16_v81(wr, j->Xf16 + (size_t)t * cc, cc) * inv_sh;
                if (j->accumulate) j->Y[(size_t)t * j->y_stride + r] += v;
                else               j->Y[(size_t)t * j->y_stride + r]  = v;
            }
        }
        return;
    }

    if (!use_ref) {
        q4_note_scalar_fallback(j->ctx, j->layout_mode, j->qtype, r1 - r0);
    }
#endif
    (void)use_ref;

    /* Zero-scratch direct dot paths for arbitrary K (incl. Q4LP ws_a K=16384 > 12288)! */
    if (j->X && j->qtype == Q4_QT_HVX_P12_BF16) {
        for (uint32_t r = r0; r < r1; r++) {
            const uint32_t row = j->row_start + r;
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                float sum = q4_p12_dot_row_f32(j->base, row, cs, cc,
                                               j->X + (size_t)t * cc,
                                               j->scale_exp_bias, use_ref);
                if (j->accumulate) j->Y[(size_t)t * j->y_stride + r] += sum;
                else               j->Y[(size_t)t * j->y_stride + r]  = sum;
            }
        }
        return;
    }
    if (j->X && j->qtype == Q4_QT_BF16 && j->layout_mode == Q4_LAYOUT_ROW_MAJOR) {
        const uint16_t *wb = (const uint16_t *)j->base;
        const double inv_sh = (double)q4_exp2_neg(j->scale_exp_bias);
        for (uint32_t r = r0; r < r1; r++) {
            const uint16_t *wr = wb + (size_t)(j->row_start + r) * K + cs;
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                const float *xr = j->X + (size_t)t * cc;
                double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                uint32_t c = 0u;
                for (; c + 4u <= cc; c += 4u) {
                    a0 += (double)q4_bf16_to_f32_bits(wr[c + 0u]) * (double)xr[c + 0u];
                    a1 += (double)q4_bf16_to_f32_bits(wr[c + 1u]) * (double)xr[c + 1u];
                    a2 += (double)q4_bf16_to_f32_bits(wr[c + 2u]) * (double)xr[c + 2u];
                    a3 += (double)q4_bf16_to_f32_bits(wr[c + 3u]) * (double)xr[c + 3u];
                }
                double acc = (a0 + a1) + (a2 + a3);
                for (; c < cc; c++) acc += (double)q4_bf16_to_f32_bits(wr[c]) * (double)xr[c];
                float sum = (float)(acc * inv_sh);
                if (j->accumulate) j->Y[(size_t)t * j->y_stride + r] += sum;
                else               j->Y[(size_t)t * j->y_stride + r]  = sum;
            }
        }
        return;
    }

    /* Exact scalar C11 reference path (Q4_STEP_FLAG_REF_C_KERNELS or unvectorized rare edge case). */
    float *tmp_heap = (K > 12288u) ? (float *)malloc((size_t)K * sizeof(float)) : NULL;
    float *tmp = tmp_heap ? tmp_heap : (j->ctx->worker_dq + (size_t)wid * 12288u);
    if (K > 12288u && !tmp_heap) return;
    for (uint32_t r = r0; r < r1; r++) {
        (void)q4_dequant_row_ref(j->qtype, j->layout_mode, j->qmode, j->scale_exp_bias,
                                 j->base, j->plane_off, j->row_start + r, K, tmp);
        const float *ws = tmp + cs;
        for (uint32_t t = 0u; t < j->batch_k; t++) {
            float sum = 0.0f;
            if (!j->X) {
                if (j->Xq && j->Xd && (cc & 63u) == 0u) {
                    const uint32_t ng = cc >> 6;
                    const int8_t *xqt = j->Xq + (size_t)t * cc;
                    const float  *xdt = j->Xd + (size_t)t * ng;
                    for (uint32_t g = 0u; g < ng; ++g) {
                        const float   d = xdt[g];
                        const int8_t *qg = xqt + (size_t)g * 64u;
                        const float  *wg = ws  + (size_t)g * 64u;
                        float gacc = 0.0f;
                        for (uint32_t c = 0u; c < 64u; ++c) gacc += wg[c] * (float)qg[c];
                        sum += gacc * d;
                    }
                }
            } else {
                const float *xr = j->X + (size_t)t * cc;
#ifdef __hexagon__
                if (!use_ref && (cc & 31u) == 0u &&
                    ((uintptr_t)ws & 127u) == 0u && ((uintptr_t)xr & 127u) == 0u) {
                    sum = q4_hvx_dot_f32_f32_v81(ws, xr, cc);
                } else
#endif
                {
                    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                    uint32_t c = 0u;
                    for (; c + 4u <= cc; c += 4u) {
                        acc0 += ws[c + 0u] * xr[c + 0u];
                        acc1 += ws[c + 1u] * xr[c + 1u];
                        acc2 += ws[c + 2u] * xr[c + 2u];
                        acc3 += ws[c + 3u] * xr[c + 3u];
                    }
                    sum = (acc0 + acc1) + (acc2 + acc3);
                    for (; c < cc; c++) sum += ws[c] * xr[c];
                }
            }
            if (j->accumulate) j->Y[(size_t)t * j->y_stride + r] += sum;
            else               j->Y[(size_t)t * j->y_stride + r]  = sum;
        }
    }
    free(tmp_heap);
}

#ifdef __hexagon__
/* Bit-exact 8-thread parallel activation quantization for group-64 / group-32. */
typedef struct {
    const float *x;
    int8_t      *q_out;
    float       *d_out;
    int32_t     *sum_out;
    uint32_t     total_groups;
    int          is_g64;
} q4_act_quant_job_t;

static void q4_act_quant_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_act_quant_job_t *j = (const q4_act_quant_job_t *)arg;
    const uint32_t gpw = (j->total_groups + nw - 1u) / nw;
    const uint32_t g0  = wid * gpw;
    if (g0 >= j->total_groups) return;
    const uint32_t g1  = (g0 + gpw < j->total_groups) ? (g0 + gpw) : j->total_groups;
    const uint32_t ng  = g1 - g0;
    if (j->is_g64) {
#ifdef __hexagon__
        q4_hvx_quant_q8_g64(j->x + (size_t)g0 * 64u, ng * 64u,
                            j->q_out + (size_t)g0 * 64u,
                            j->d_out + g0, j->sum_out + g0);
#else
        q4_quantize_q8_g64_ref(j->x + (size_t)g0 * 64u, ng * 64u,
                               j->q_out + (size_t)g0 * 64u,
                               j->d_out + g0, j->sum_out + g0);
#endif
    } else {
        q4_quantize_q8_g32_ref(j->x + (size_t)g0 * 32u, ng * 32u,
                               j->q_out + (size_t)g0 * 32u,
                               j->d_out + g0, j->sum_out + g0);
    }
}

typedef struct {
    const float *x;
    uint32_t    *x_pack_out;
    float       *d_out;
    uint32_t     total_g512;
} q4_act_quant_fnt_job_t;

static void q4_act_quant_fnt_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_act_quant_fnt_job_t *j = (const q4_act_quant_fnt_job_t *)arg;
    const uint32_t gpw = (j->total_g512 + nw - 1u) / nw;
    const uint32_t g0  = wid * gpw;
    if (g0 >= j->total_g512) return;
    const uint32_t g1  = (g0 + gpw < j->total_g512) ? (g0 + gpw) : j->total_g512;
    const uint32_t ng  = g1 - g0;
#ifdef __hexagon__
    q4_hvx_quant_q8_g512_pack(j->x + (size_t)g0 * 512u, ng * 512u,
                              j->x_pack_out + (size_t)g0 * 128u, j->d_out + g0);
#else
    q4_quantize_q8_g512_pack(j->x + (size_t)g0 * 512u, ng * 512u,
                             j->x_pack_out + (size_t)g0 * 128u, j->d_out + g0);
#endif
}
/* Arm 4: Persistent single-dispatch double-buffered VTCM uDMA stream job.
 * Enters q4_pool_dispatch ONCE per matmul! wid==0 (FastRPC thread holding HVX+uDMA lock)
 * waits on DMA(ci), waits for workers to release vbuf[ci^1], kicks async uDMA(ci+1), and
 * publishes ready_seq = ci+1 via 64B-aligned monotonic atomics (0 futexes, 0 extra dispatch!). */
typedef struct __attribute__((aligned(64))) {
    q4_lin_job_t   base_job;
    q4_dma_ctx_t  *dma;
    uint8_t       *vbuf[2];
    uint32_t       vslot_phys[2]; /* physical expert_buf index (0 or 1) for each vbuf */
    const uint8_t *src_base;      /* aligned start of first tile/row in DDR */
    const uint8_t *chain_src;     /* optional next-tensor first chunk to kick on last ci */
    uint32_t       chain_bytes;
    uint32_t       chain_vslot_out; /* physical slot kicked, or 0xFFFFFFFFu if none */
    float         *y_blk;
    uint32_t       total_units;   /* tiles (if unit_rows==32) or rows (if unit_rows==1) */
    uint32_t       chunk_units;
    uint32_t       n_chunks;
    uint32_t       unit_bytes;
    uint32_t       unit_rows;     /* 32 for TILE32, 1 for ROW_MAJOR */
    uint32_t       row_count;
    uint32_t       ready_seq  __attribute__((aligned(64)));
    uint32_t       done_total __attribute__((aligned(64)));
} q4_udma_stream_job_t;

static void q4_lin_udma_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_udma_stream_job_t *s = (q4_udma_stream_job_t *)arg;
    q4_lin_job_t ljob = s->base_job;
    ljob.row_start = 0u;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;

    for (uint32_t ci = 0u; ci < s->n_chunks; ci++) {
        const uint32_t cur = ci & 1u;
        const uint32_t nxt = cur ^ 1u;
        const uint32_t ui  = ci * s->chunk_units;
        const uint32_t rem_u = s->total_units - ui;
        const uint32_t cur_u = (rem_u < s->chunk_units) ? rem_u : s->chunk_units;
        const uint32_t r_off = ui * s->unit_rows;
        const uint32_t max_r = cur_u * s->unit_rows;
        const uint32_t cur_r = (s->row_count - r_off < max_r) ? (s->row_count - r_off) : max_r;

        if (wid == 0u) {
            const uint32_t ps_cur = s->vslot_phys[cur];
            const uint32_t ps_nxt = s->vslot_phys[nxt];
            /* Wave 1K/150 2A-2: Wait for workers to release vbuf[nxt], then dmlink next chunk
             * onto ps_cur BEFORE polling ONLY ps_cur (zero DMA idle drain between chunks!). */
            if (ci > 0u && n_other > 0u) {
                const uint32_t need = ci * n_other;
                while (__atomic_load_n(&s->done_total, __ATOMIC_ACQUIRE) < need) {
                    __asm__ volatile("pause(#8)" ::: "memory");
                }
            }
            if (ci + 1u < s->n_chunks) {
                const uint32_t nui = ui + s->chunk_units;
                const uint32_t nrem = s->total_units - nui;
                const uint32_t nxt_u = (nrem < s->chunk_units) ? nrem : s->chunk_units;
                const uint32_t nbytes = nxt_u * s->unit_bytes;
                const uint8_t *nsrc = s->src_base + (size_t)nui * (size_t)s->unit_bytes;
                if (q4_dma_link_1d(s->dma, ps_cur, ps_nxt, s->vbuf[nxt], nsrc, nbytes, 1) != Q4_OK) {
                    memcpy(s->vbuf[nxt], nsrc, nbytes);
                }
            } else if (s->chain_src && s->chain_bytes > 0u) {
                if (q4_dma_link_1d(s->dma, ps_cur, ps_nxt, s->vbuf[nxt],
                                   s->chain_src, s->chain_bytes, 1) == Q4_OK) {
                    s->chain_vslot_out = ps_nxt;
                }
            }
            (void)q4_dma_wait_slot(s->dma, ps_cur);
            __atomic_store_n(&s->ready_seq, ci + 1u, __ATOMIC_RELEASE);
            ljob.base      = s->vbuf[cur];
            ljob.row_count = cur_r;
            ljob.Y         = s->y_blk + r_off;
            q4_lin_worker(&ljob, 0u, nw);
        } else {
            const uint32_t want = ci + 1u;
            while (__atomic_load_n(&s->ready_seq, __ATOMIC_ACQUIRE) < want) {
                __asm__ volatile("pause(#8)" ::: "memory");
            }
            ljob.base      = s->vbuf[cur];
            ljob.row_count = cur_r;
            ljob.Y         = s->y_blk + r_off;
            q4_lin_worker(&ljob, wid, nw);
            (void)__atomic_fetch_add(&s->done_total, 1u, __ATOMIC_RELEASE);
        }
    }
}

static inline uint32_t q4_udma_pick_target_bytes(uint64_t total_bytes, uint32_t slot_cap) {
    /* v85 12 MiB VTCM: 3 MiB bursts when 3,072 KiB slots available; 2 MiB on 8 MiB VTCM! */
    if (slot_cap >= 3072u * 1024u && total_bytes >= 6ULL * 1024ULL * 1024ULL) return 3072u * 1024u;
    if (total_bytes >=  4ULL * 1024ULL * 1024ULL) return 2048u * 1024u;
    if (total_bytes >=  2ULL * 1024ULL * 1024ULL) return 1152u * 1024u; /* 2 clean ping-pong chunks for 2.12 MiB B=8 W4! */
    if (total_bytes >=  1ULL * 1024ULL * 1024ULL) return  512u * 1024u;
    return 256u * 1024u;
}
#endif

static void q4_linear_dispatch_ex(q4_engine_ctx_t *ctx, uint16_t qtype, uint8_t layout_mode,
                                  uint32_t qmode, int8_t scale_exp_bias,
                                  const uint8_t *base, const uint32_t *plane_off,
                                  uint32_t k_cols, uint32_t col_start, uint32_t col_count,
                                  uint32_t row_start, uint32_t row_count,
                                  const float *X, uint32_t batch_k, uint32_t step_flags,
                                  float *Y, uint32_t y_stride, int accumulate,
                                  const int8_t *pq_xq, const float *pq_xd, const int32_t *pq_xsum,
                                  const uint8_t *chain_src, uint32_t chain_bytes) {
    if (!ctx || !base || (!X && !pq_xq) || !Y || k_cols == 0u || col_count == 0u ||
        row_count == 0u || batch_k == 0u) {
        return;
    }

    const uint32_t cap_k = (ctx->act_q8_cap_k > 0u) ? ctx->act_q8_cap_k : Q4_MAX_BATCH_K;
    uint32_t step_k = (cap_k < Q4_MAX_BATCH_K) ? cap_k : Q4_MAX_BATCH_K;

#ifdef __hexagon__
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    const int has_vtcm = (vtcm && vtcm->luts.base && vtcm->pinned_scratch &&
                          vtcm->pinned_stride >= 2048u) ? 1 : 0;
    const int want_t32 = (!use_ref && col_count <= 12288u && (ctx->act_q8_buf || pq_xq) &&
                          q4_can_tile32_slice(qtype, layout_mode, base, k_cols, col_start, col_count));
    const int want_fnt = (!use_ref && !want_t32 && col_count <= 12288u && ctx->act_q8_buf &&
                          ctx->act_d_buf && (row_start & 31u) == 0u &&
                          q4_can_trellis32_i8(qtype, layout_mode, base, k_cols, col_start, col_count));
    const int want_leg = (!use_ref && !want_t32 && !want_fnt && col_count <= 12288u && ctx->act_q8_buf &&
                          q4_can_legacy_hvx_slice(qtype, layout_mode, plane_off, k_cols,
                                                  col_start, col_count, has_vtcm));
    const int need_align_x = (!use_ref && !want_t32 && !want_fnt && !want_leg && X != NULL &&
                              (qtype == Q4_QT_F32 || qtype == Q4_QT_BF16 || qtype == Q4_QT_F16 ||
                               qtype == Q4_QT_HVX_P12_BF16) &&
                              ((uintptr_t)X & 127u) != 0u &&
                              ((qtype == Q4_QT_F32) ? ((col_count & 31u) == 0u) :
                               (qtype == Q4_QT_HVX_P12_BF16) ? ((col_count & 255u) == 0u)
                                                             : ((col_count & 63u) == 0u)));
    /* Direct q4_hvx_dot_f16_f32_v81 eliminates scalar f32->f16 heap alloc on aligned F16! */
    const int want_f16 = 0;
    if (!want_t32 && !want_fnt && !want_leg) step_k = Q4_MAX_BATCH_K;
    const int has_prequant = (want_t32 && pq_xq && pq_xd && pq_xsum && batch_k <= step_k) ? 1 : 0;
    const int want_act_l1d = (want_t32 && !has_prequant &&
                              col_start == 0u && col_count == k_cols &&
                              scale_exp_bias >= 0 &&
                              (qtype == Q4_QT_HVX_W4_G64 || qtype == Q4_QT_HVX_Q8_G64) &&
                              ctx->act_q8_buf != NULL && ((uintptr_t)ctx->act_q8_buf & 127u) == 0u &&
                              (col_count == 2048u || (col_count == 512u && !accumulate && y_stride < (1u << 27)))) ? 1 : 0;
#else
    (void)chain_src; (void)chain_bytes;
#endif

    for (uint32_t t0 = 0u; t0 < batch_k; t0 += step_k) {
        uint32_t bk = (batch_k - t0 > step_k) ? step_k : (batch_k - t0);
        const float    *x_blk = X ? (X + (size_t)t0 * col_count) : NULL;
        float          *x_al  = NULL;
        uint16_t       *xf16  = NULL;
        const int8_t   *xq    = NULL;
        const float    *xd    = NULL;
        const int32_t  *xsum  = NULL;
        const uint8_t  *act_l1d_slab = NULL;
        int             leg_ok = 0;
        int             fnt_ok = 0;

#ifdef __hexagon__
        if (has_prequant && t0 == 0u) {
            xq   = pq_xq;
            xd   = pq_xd;
            xsum = pq_xsum;
        } else if (want_act_l1d && x_blk && ((uintptr_t)x_blk & 127u) == 0u &&
                   bk >= 1u && bk <= Q4_ACT_L1D_MAX_M &&
                   (col_count == 2048u || bk >= 2u)) {
            /* Mastery Wave: Pack M<=6 tokens into <= 13.5 KiB contiguous L1D slab (<= 4 KiB/row). */
            uint8_t *slab = (uint8_t *)ctx->act_q8_buf;
            q4_hvx_quant_q8_g64_l1d_v81(x_blk, bk, col_count, slab);
            act_l1d_slab = slab;
            xq   = (const int8_t *)slab;
            xd   = q4_act_l1d_g64_d_cptr(slab, col_count, 0u);
            xsum = q4_act_l1d_g64_sum_cptr(slab, col_count, 0u);
        } else if (want_t32) {
            const uint32_t ng_tot = bk * (col_count >> 6);
            if (ng_tot >= 32u && q4_session_n_workers(ctx->sess) > 1u) {
                q4_act_quant_job_t qj;
                qj.x            = x_blk;
                qj.q_out        = ctx->act_q8_buf;
                qj.d_out        = ctx->act_d_buf;
                qj.sum_out      = ctx->act_sum_buf;
                qj.total_groups = ng_tot;
                qj.is_g64       = 1;
                q4_pool_dispatch(ctx->sess, q4_act_quant_worker, &qj);
            } else {
                q4_hvx_quant_q8_g64(x_blk, bk * col_count,
                                    ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
            }
            xq   = ctx->act_q8_buf;
            xd   = ctx->act_d_buf;
            xsum = ctx->act_sum_buf;
        } else if (want_fnt) {
            const uint32_t ng512_tot = bk * (col_count >> 9);
            uint32_t *xp_buf = (uint32_t *)ctx->act_q8_buf;
            if (ng512_tot >= 8u && q4_session_n_workers(ctx->sess) > 1u) {
                q4_act_quant_fnt_job_t qj = { x_blk, xp_buf, ctx->act_d_buf, ng512_tot };
                q4_pool_dispatch(ctx->sess, q4_act_quant_fnt_worker, &qj);
            } else {
#ifdef __hexagon__
                q4_hvx_quant_q8_g512_pack(x_blk, bk * col_count, xp_buf, ctx->act_d_buf);
#else
                q4_quantize_q8_g512_pack(x_blk, bk * col_count, xp_buf, ctx->act_d_buf);
#endif
            }
            xq     = ctx->act_q8_buf;
            xd     = ctx->act_d_buf;
            fnt_ok = 1;
        } else if (want_leg) {
            const uint32_t ng_tot = bk * (col_count >> 5);
            if (ng_tot >= 64u && q4_session_n_workers(ctx->sess) > 1u) {
                q4_act_quant_job_t qj;
                qj.x            = x_blk;
                qj.q_out        = ctx->act_q8_buf;
                qj.d_out        = ctx->act_d_buf;
                qj.sum_out      = ctx->act_sum_buf;
                qj.total_groups = ng_tot;
                qj.is_g64       = 0;
                q4_pool_dispatch(ctx->sess, q4_act_quant_worker, &qj);
            } else {
                q4_quantize_q8_g32_ref(x_blk, bk * col_count,
                                       ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
            }
            xq     = ctx->act_q8_buf;
            xd     = ctx->act_d_buf;
            xsum   = ctx->act_sum_buf;
            leg_ok = 1;
        } else if (need_align_x) {
            size_t xb = (size_t)bk * col_count * sizeof(float);
            size_t ab = (xb + 127u) & ~(size_t)127u;
            x_al = (float *)memalign(128u, ab);
            if (x_al) {
                memcpy(x_al, x_blk, xb);
                x_blk = x_al;
            }
        } else if (want_f16) {
            size_t nb = (size_t)bk * col_count;
            size_t ab = (nb * 2u + 127u) & ~(size_t)127u;
            xf16 = (uint16_t *)memalign(128u, ab);
            if (xf16) {
                for (size_t i = 0; i < nb; i++) xf16[i] = q4_clamp_f32_to_f16(x_blk[i]);
            }
        }
#else
        if (!x_blk && pq_xq && pq_xd && (col_count & 63u) == 0u) {
            xq   = pq_xq + (size_t)t0 * col_count;
            xd   = pq_xd + (size_t)t0 * (col_count >> 6);
            xsum = pq_xsum ? (pq_xsum + (size_t)t0 * (col_count >> 6)) : NULL;
        }
#endif

        q4_lin_job_t job;
        memset(&job, 0, sizeof(job));
        job.ctx            = ctx;
        job.qtype          = qtype;
        job.layout_mode    = layout_mode;
        job.qmode          = qmode;
        job.scale_exp_bias = scale_exp_bias;
        job.base           = base;
        job.plane_off      = plane_off;
        job.k_cols         = k_cols;
        job.col_start      = col_start;
        job.col_count      = col_count;
        job.row_start      = row_start;
        job.row_count      = row_count;
        job.X              = x_blk;
        job.Xf16           = xf16;
        job.Xq             = xq;
        job.Xd             = xd;
        job.Xsum           = xsum;
        job.act_l1d_slab   = act_l1d_slab;
        job.batch_k        = bk;
        job.step_flags     = step_flags;
        job.use_legacy_hvx = leg_ok;
        job.use_fnt_i8     = fnt_ok;
        job.accumulate     = accumulate;
        job.Y              = Y + (size_t)t0 * y_stride;
        job.y_stride       = y_stride;

        int dispatched = 0;
#ifdef __hexagon__
        /* Arm 3: Hardware uDMA srcbypass=1 double-buffered ping-pong into 2x 2.1 MiB VTCM
         * for ALL dense projections (hc, shared, gdn, qsa, lm_head, router, mtp, dflash2)!
         * Keeps quantized activations hot inside vtcm->moe.x_moe (512 KiB).
         * Guarded by !ctx->dma_busy_moe so active MoE expert ping-pong DMA is NEVER aliased. */
        q4_dma_ctx_t *dma = q4_session_dma(ctx->sess);
        if (!use_ref && !ctx->dma_busy_moe && col_start == 0u && col_count == k_cols &&
            vtcm && dma && dma->udma_enabled &&
            vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1] &&
            ((uintptr_t)vtcm->moe.expert_buf[0] & 127u) == 0u &&
            ((uintptr_t)vtcm->moe.expert_buf[1] & 127u) == 0u &&
            ((uintptr_t)base & 127u) == 0u && q4_ptr_is_ddr(vtcm, base)) {
            const uint32_t slot_cap = (vtcm->moe.expert_buf_bytes < 0x00FFFFFFu)
                                    ? vtcm->moe.expert_buf_bytes : 0x00FFFFFFu;
            uint8_t *vbuf[2] = { vtcm->moe.expert_buf[0], vtcm->moe.expert_buf[1] };
            float *y_blk = Y + (size_t)t0 * y_stride;
            /* Arm 5 (per #195 live CCC) + Wave 1K/150 2A-1: keep >= 4 MiB for hc/shared (avoid
             * NG-PERF-UDMA-SMALL), while enabling 2 MiB uDMA for B>=8 W4_G64 (DFlash2 q/o_proj 2.12 MiB)! */
            const uint64_t udma_min_bytes = (qtype == Q4_QT_HVX_W4_G64 && bk >= 8u)
                                          ? (2ULL * 1024ULL * 1024ULL)
                                          : (4ULL * 1024ULL * 1024ULL);

            if (want_t32 && (row_start & 31u) == 0u) {
                const size_t tbytes = q4_tile32_bytes(qtype, k_cols);
                const uint32_t total_tiles = (row_count + 31u) >> 5;
                const uint64_t total_bytes = (uint64_t)total_tiles * (uint64_t)tbytes;
                if (total_tiles >= 2u && total_bytes >= udma_min_bytes &&
                    tbytes > 0u && (tbytes & 127u) == 0u && tbytes <= (size_t)slot_cap) {
                    /* Stage quantized activations into disjoint vtcm->moe.x_moe ONLY when K%2048==0
                     * and NOT using compact L1D slab (<= 13.5 KiB slab stays hot in private L1D!). */
                    if (!job.act_l1d_slab && (col_count & 2047u) == 0u &&
                        vtcm->moe.x_moe && ((uintptr_t)vtcm->moe.x_moe & 127u) == 0u &&
                        xq && xd && xsum) {
                        size_t qb = ((size_t)bk * col_count + 127u) & ~(size_t)127u;
                        size_t gb = ((size_t)bk * (col_count >> 6) * sizeof(float) + 127u) & ~(size_t)127u;
                        if (qb + 2u * gb <= (size_t)vtcm->moe.x_moe_bytes) {
                            uint8_t *vp = vtcm->moe.x_moe;
                            memcpy(vp, xq, (size_t)bk * col_count);
                            memcpy(vp + qb, xd, (size_t)bk * (col_count >> 6) * sizeof(float));
                            memcpy(vp + qb + gb, xsum, (size_t)bk * (col_count >> 6) * sizeof(int32_t));
                            job.Xq   = (const int8_t  *)vp;
                            job.Xd   = (const float   *)(vp + qb);
                            job.Xsum = (const int32_t *)(vp + qb + gb);
                        }
                    }
                    const uint32_t target = q4_udma_pick_target_bytes(total_bytes, slot_cap);
                    uint32_t chunk_tiles = target / (uint32_t)tbytes;
                    if (chunk_tiles == 0u) chunk_tiles = 1u;
                    uint32_t max_tiles = slot_cap / (uint32_t)tbytes;
                    if (chunk_tiles > max_tiles) chunk_tiles = max_tiles;
                    if (chunk_tiles > (total_tiles >> 1)) chunk_tiles = total_tiles >> 1;
                    if (chunk_tiles == 0u) chunk_tiles = 1u;

                    const uint32_t t_base = row_start >> 5;
                    const uint8_t *src0 = base + (size_t)t_base * tbytes;
                    uint32_t c0_tiles = (chunk_tiles < total_tiles) ? chunk_tiles : total_tiles;
                    const uint32_t c0_bytes = c0_tiles * (uint32_t)tbytes;
                    uint32_t vs0 = 0u;
                    int c0_ok = 0;
                    if (ctx->vtcm_preload.inflight &&
                        ctx->vtcm_preload.src_ptr == src0 &&
                        ctx->vtcm_preload.vslot_idx <= 1u &&
                        ctx->vtcm_preload.bytes == c0_bytes) {
                        vs0 = ctx->vtcm_preload.vslot_idx;
                        ctx->vtcm_preload.inflight = 0u;
                        c0_ok = 1;
                    } else {
                        q4_vtcm_preload_drain(ctx);
                        c0_ok = (q4_dma_copy_async_1d(dma, 0u, vbuf[0], src0, c0_bytes, 1) == Q4_OK);
                    }
                    if (c0_ok) {
                        const int do_chain = (t0 + bk >= batch_k && chain_src && chain_bytes > 0u &&
                                              chain_bytes <= slot_cap) ? 1 : 0;
                        q4_udma_stream_job_t sj;
                        sj.base_job        = job;
                        sj.dma             = dma;
                        sj.vbuf[0]         = vbuf[vs0];
                        sj.vbuf[1]         = vbuf[vs0 ^ 1u];
                        sj.vslot_phys[0]   = vs0;
                        sj.vslot_phys[1]   = vs0 ^ 1u;
                        sj.src_base        = src0;
                        sj.chain_src       = do_chain ? chain_src : NULL;
                        sj.chain_bytes     = do_chain ? chain_bytes : 0u;
                        sj.chain_vslot_out = 0xFFFFFFFFu;
                        sj.y_blk           = y_blk;
                        sj.total_units     = total_tiles;
                        sj.chunk_units     = chunk_tiles;
                        sj.n_chunks        = (total_tiles + chunk_tiles - 1u) / chunk_tiles;
                        sj.unit_bytes      = (uint32_t)tbytes;
                        sj.unit_rows       = 32u;
                        sj.row_count       = row_count;
                        sj.ready_seq       = 0u;
                        sj.done_total      = 0u;
                        q4_pool_dispatch(ctx->sess, q4_lin_udma_worker, &sj);
                        if (sj.chain_vslot_out <= 1u) {
                            ctx->vtcm_preload.src_ptr   = chain_src;
                            ctx->vtcm_preload.src_va64  = 0ULL;
                            ctx->vtcm_preload.vslot_idx = sj.chain_vslot_out;
                            ctx->vtcm_preload.bytes     = chain_bytes;
                            ctx->vtcm_preload.inflight  = 1u;
                        }
                        dispatched = 1;
                    }
                }
            } else if (want_fnt && (row_start & 31u) == 0u) {
                const size_t tbytes = (size_t)(k_cols >> 9) * q4_trellis32_tile_bytes(qtype);
                const uint32_t total_tiles = (row_count + 31u) >> 5;
                const uint64_t total_bytes = (uint64_t)total_tiles * (uint64_t)tbytes;
                if (total_tiles >= 2u && total_bytes >= udma_min_bytes &&
                    tbytes > 0u && (tbytes & 127u) == 0u && tbytes <= (size_t)slot_cap) {
                    /* Arm 8: Keep x_pack in L1D-cached DDR (NOT uncacheable VTCM x_moe!) so
                     * scalar memw(r4++#4) hits L1D in 1 cycle with zero scalar-VTCM stalls. */
                    const uint32_t target = q4_udma_pick_target_bytes(total_bytes, slot_cap);
                    uint32_t chunk_tiles = target / (uint32_t)tbytes;
                    if (chunk_tiles == 0u) chunk_tiles = 1u;
                    uint32_t max_tiles = slot_cap / (uint32_t)tbytes;
                    if (chunk_tiles > max_tiles) chunk_tiles = max_tiles;
                    if (chunk_tiles > (total_tiles >> 1)) chunk_tiles = total_tiles >> 1;
                    if (chunk_tiles == 0u) chunk_tiles = 1u;
                    const uint32_t t_base = row_start >> 5;
                    const uint8_t *src0 = base + (size_t)t_base * tbytes;
                    uint32_t c0_tiles = (chunk_tiles < total_tiles) ? chunk_tiles : total_tiles;
                    const uint32_t c0_bytes = c0_tiles * (uint32_t)tbytes;
                    uint32_t vs0 = 0u;
                    int c0_ok = 0;
                    if (ctx->vtcm_preload.inflight &&
                        ctx->vtcm_preload.src_ptr == src0 &&
                        ctx->vtcm_preload.vslot_idx <= 1u &&
                        ctx->vtcm_preload.bytes == c0_bytes) {
                        vs0 = ctx->vtcm_preload.vslot_idx;
                        ctx->vtcm_preload.inflight = 0u;
                        c0_ok = 1;
                    } else {
                        q4_vtcm_preload_drain(ctx);
                        c0_ok = (q4_dma_copy_async_1d(dma, 0u, vbuf[0], src0, c0_bytes, 1) == Q4_OK);
                    }
                    if (c0_ok) {
                        q4_udma_stream_job_t sj;
                        sj.base_job        = job;
                        sj.dma             = dma;
                        sj.vbuf[0]         = vbuf[vs0];
                        sj.vbuf[1]         = vbuf[vs0 ^ 1u];
                        sj.vslot_phys[0]   = vs0;
                        sj.vslot_phys[1]   = vs0 ^ 1u;
                        sj.src_base        = src0;
                        sj.chain_src       = NULL;
                        sj.chain_bytes     = 0u;
                        sj.chain_vslot_out = 0xFFFFFFFFu;
                        sj.y_blk           = y_blk;
                        sj.total_units     = total_tiles;
                        sj.chunk_units     = chunk_tiles;
                        sj.n_chunks        = (total_tiles + chunk_tiles - 1u) / chunk_tiles;
                        sj.unit_bytes      = (uint32_t)tbytes;
                        sj.unit_rows       = 32u;
                        sj.row_count       = row_count;
                        sj.ready_seq       = 0u;
                        sj.done_total      = 0u;
                        q4_pool_dispatch(ctx->sess, q4_lin_udma_worker, &sj);
                        dispatched = 1;
                    }
                }
            } else if (!want_t32 && !want_fnt && !want_leg && layout_mode == Q4_LAYOUT_ROW_MAJOR &&
                       ((qtype == Q4_QT_F32 && (k_cols & 31u) == 0u) ||
                        (qtype == Q4_QT_BF16 && (k_cols & 63u) == 0u) ||
                        (qtype == Q4_QT_F16 && (k_cols & 63u) == 0u))) {
                const size_t rbytes = (size_t)k_cols * ((qtype == Q4_QT_F32) ? 4u : 2u);
                const uint64_t total_bytes = (uint64_t)row_count * (uint64_t)rbytes;
                /* Router [256x2048] BF16 (1 MiB) beat l2fetch by 27% w/ uDMA in live #203 (41 vs 52 ms)! */
                const uint64_t rm_min = 512ULL * 1024ULL;
                if (row_count >= 16u && total_bytes >= rm_min &&
                    rbytes > 0u && (rbytes & 127u) == 0u && rbytes <= (size_t)slot_cap) {
                    if (vtcm->moe.x_moe && ((uintptr_t)vtcm->moe.x_moe & 127u) == 0u) {
                        size_t xb = (size_t)bk * col_count * sizeof(float);
                        if (xb <= (size_t)vtcm->moe.x_moe_bytes) {
                            memcpy(vtcm->moe.x_moe, x_blk, xb);
                            job.X = (const float *)vtcm->moe.x_moe;
                        }
                    }
                    const uint32_t target = q4_udma_pick_target_bytes(total_bytes, slot_cap);
                    uint32_t chunk_rows = (target / (uint32_t)rbytes) & ~7u;
                    if (chunk_rows == 0u) chunk_rows = target / (uint32_t)rbytes;
                    if (chunk_rows == 0u) chunk_rows = 1u;
                    uint32_t max_rows = slot_cap / (uint32_t)rbytes;
                    if (chunk_rows > max_rows) chunk_rows = max_rows;
                    if (chunk_rows > (row_count >> 1)) chunk_rows = row_count >> 1;
                    if (chunk_rows == 0u) chunk_rows = 1u;

                    const uint8_t *src0 = base + (size_t)row_start * rbytes;
                    uint32_t c0_rows = (chunk_rows < row_count) ? chunk_rows : row_count;
                    const uint32_t c0_bytes = c0_rows * (uint32_t)rbytes;
                    uint32_t vs0 = 0u;
                    int c0_ok = 0;
                    if (ctx->vtcm_preload.inflight &&
                        ctx->vtcm_preload.src_ptr == src0 &&
                        ctx->vtcm_preload.vslot_idx <= 1u &&
                        ctx->vtcm_preload.bytes == c0_bytes) {
                        vs0 = ctx->vtcm_preload.vslot_idx;
                        ctx->vtcm_preload.inflight = 0u;
                        c0_ok = 1;
                    } else {
                        q4_vtcm_preload_drain(ctx);
                        c0_ok = (q4_dma_copy_async_1d(dma, 0u, vbuf[0], src0, c0_bytes, 1) == Q4_OK);
                    }
                    if (c0_ok) {
                        q4_udma_stream_job_t sj;
                        sj.base_job        = job;
                        sj.dma             = dma;
                        sj.vbuf[0]         = vbuf[vs0];
                        sj.vbuf[1]         = vbuf[vs0 ^ 1u];
                        sj.vslot_phys[0]   = vs0;
                        sj.vslot_phys[1]   = vs0 ^ 1u;
                        sj.src_base        = src0;
                        sj.chain_src       = NULL;
                        sj.chain_bytes     = 0u;
                        sj.chain_vslot_out = 0xFFFFFFFFu;
                        sj.y_blk           = y_blk;
                        sj.total_units     = row_count;
                        sj.chunk_units     = chunk_rows;
                        sj.n_chunks        = (row_count + chunk_rows - 1u) / chunk_rows;
                        sj.unit_bytes      = (uint32_t)rbytes;
                        sj.unit_rows       = 1u;
                        sj.row_count       = row_count;
                        sj.ready_seq       = 0u;
                        sj.done_total      = 0u;
                        q4_pool_dispatch(ctx->sess, q4_lin_udma_worker, &sj);
                        dispatched = 1;
                    }
                }
            }
        }
#endif
        if (!dispatched) {
            q4_pool_dispatch(ctx->sess, q4_lin_worker, &job);
        }
        free(x_al);
        free(xf16);
    }
}

static void q4_linear_dispatch(q4_engine_ctx_t *ctx, uint16_t qtype, uint8_t layout_mode,
                               uint32_t qmode, int8_t scale_exp_bias,
                               const uint8_t *base, const uint32_t *plane_off,
                               uint32_t k_cols, uint32_t col_start, uint32_t col_count,
                               uint32_t row_start, uint32_t row_count,
                               const float *X, uint32_t batch_k, uint32_t step_flags,
                               float *Y, uint32_t y_stride, int accumulate) {
    q4_linear_dispatch_ex(ctx, qtype, layout_mode, qmode, scale_exp_bias,
                          base, plane_off, k_cols, col_start, col_count,
                          row_start, row_count, X, batch_k, step_flags,
                          Y, y_stride, accumulate, NULL, NULL, NULL, NULL, 0u);
}

static inline size_t q4_hmx_vtcm_align_va(size_t off, size_t align, uintptr_t base_va) {
    if (base_va != 0u) {
        const size_t rem = (size_t)((base_va + (uintptr_t)off) & (uintptr_t)(align - 1u));
        if (rem != 0u) off += (align - rem);
        return off;
    }
    return (off + (align - 1u)) & ~(align - 1u);
}

/* SM8850 v81 HMX VTCM 4 MiB TLB + activation.ub:deep +0x7C guard (#875 / #886 / #1034):
 *   8 MiB VTCM is mapped as 4 MiB (0x400000) TLB pages; mxmem performs one TLB lookup
 *   on base, and activation.ub = mxmem(r0, (nd<<11)|0x7C):deep hardware bounds-checks
 *   [r0 .. r0 + nd*2048 + 0x7C]. Never let any HMX operand buffer touch or cross a 4 MiB
 *   VA boundary (with 8 KiB tail guard on :deep activation/out/bias sections). */
static inline size_t q4_hmx_vtcm_sec_off_ex(size_t off, size_t sec_bytes,
                                            size_t align, size_t guard,
                                            uintptr_t base_va) {
    const uintptr_t page_sz = (uintptr_t)(4u * 1024u * 1024u);
    off = q4_hmx_vtcm_align_va(off, align, base_va);
    if (base_va != 0u && sec_bytes + guard <= (size_t)page_sz) {
        const uintptr_t va_start = base_va + (uintptr_t)off;
        const uintptr_t page_off = va_start & (page_sz - 1u);
        if (page_off + (uintptr_t)sec_bytes + (uintptr_t)guard > page_sz) {
            off += (size_t)(page_sz - page_off);
            off = q4_hmx_vtcm_align_va(off, align, base_va);
        }
    }
    return off;
}

int q4_fitq_hmx_plan_vtcm_ex(q4_fitq_hmx_vtcm_layout_t *L,
                             uintptr_t base_va, size_t budget_bytes,
                             uint32_t k_cols, uint32_t n_act_slots,
                             uint32_t act_slot_bytes, uint32_t out_slot_bytes,
                             uint32_t bias_band_bytes_in,
                             uint32_t raw_band_bytes, int want_udma) {
    if (!L || n_act_slots == 0u || n_act_slots > 4u || k_cols == 0u ||
        act_slot_bytes == 0u || out_slot_bytes == 0u || bias_band_bytes_in == 0u) {
        if (L) memset(L, 0, sizeof(*L));
        return 0;
    }
    const size_t wgt_band_bytes  = (size_t)512u * (size_t)k_cols;
    const size_t bias_band_bytes = (size_t)bias_band_bytes_in;
    const size_t guard_8k        = 8192u;
    /* Pass 0 keeps 8 KiB guard on every HMX section; Pass 1 relaxes ONLY weight.b
     * guard to 0 B (weight.b uses exact inclusive mask 0x7FFF without :deep +0x7C)
     * so K=4096 2x2048 KiB wgt ping-pong still fits across the R0~2000 KiB saddle.
     * Note act[] offsets are computed first with identical parameters in both passes
     * so reuse_act across paired W0/W1 is 100% offset-invariant! */
    for (int pass = 0; pass < 2; ++pass) {
        const size_t wgt_guard = (pass == 0) ? guard_8k : 0u;
        q4_fitq_hmx_vtcm_layout_t t;
        memset(&t, 0, sizeof(t));
        size_t off = 0u;
        for (uint32_t i = 0u; i < n_act_slots; ++i) {
            off = q4_hmx_vtcm_sec_off_ex(off, act_slot_bytes, 4096u, guard_8k, base_va);
            t.off_act[i] = off;
            off += act_slot_bytes;
        }
        for (uint32_t i = 0u; i < 2u; ++i) {
            off = q4_hmx_vtcm_sec_off_ex(off, out_slot_bytes, 2048u, guard_8k, base_va);
            t.off_out[i] = off;
            off += out_slot_bytes;
        }
        for (uint32_t i = 0u; i < 2u; ++i) {
            off = q4_hmx_vtcm_sec_off_ex(off, bias_band_bytes, 2048u, guard_8k, base_va);
            t.off_bias[i] = off;
            off += bias_band_bytes;
        }
        for (uint32_t i = 0u; i < 2u; ++i) {
            off = q4_hmx_vtcm_sec_off_ex(off, wgt_band_bytes, 4096u, wgt_guard, base_va);
            t.off_wgt[i] = off;
            off += wgt_band_bytes;
        }
        t.hmx_end = off;
        if (off <= budget_bytes) {
            t.total_bytes = off;
            if (want_udma && raw_band_bytes > 0u) {
                size_t voff = q4_hmx_vtcm_align_va(off, 128u, base_va);
                if (voff + (size_t)2u * (size_t)raw_band_bytes <= budget_bytes) {
                    t.off_vbuf[0] = voff;
                    t.off_vbuf[1] = voff + (size_t)raw_band_bytes;
                    t.total_bytes = voff + (size_t)2u * (size_t)raw_band_bytes;
                    t.use_udma    = 1;
                }
            }
            t.valid = 1;
            *L = t;
            return 1;
        }
    }
    memset(L, 0, sizeof(*L));
    return 0;
}

typedef struct {
    size_t lo;
    size_t hi;
} q4_vtcm_span_t;

static int q4_vtcm_span_alloc(q4_vtcm_span_t *sp, uint32_t *n_sp,
                              uintptr_t base_va, size_t size,
                              size_t align, size_t guard, int is_hmx,
                              size_t *out_off) {
    for (uint32_t i = 0u; i < *n_sp; ++i) {
        const size_t cand = is_hmx
            ? q4_hmx_vtcm_sec_off_ex(sp[i].lo, size, align, guard, base_va)
            : q4_hmx_vtcm_align_va(sp[i].lo, align, base_va);
        if (cand + size <= sp[i].hi) {
            *out_off = cand;
            const size_t old_lo = sp[i].lo;
            const size_t old_hi = sp[i].hi;
            const int has_l = (cand > old_lo) ? 1 : 0;
            const int has_r = (cand + size < old_hi) ? 1 : 0;
            if (has_l && has_r) {
                if (*n_sp >= 16u) return 0;
                for (uint32_t j = *n_sp; j > i + 1u; --j) sp[j] = sp[j - 1u];
                sp[i].lo = old_lo;
                sp[i].hi = cand;
                sp[i + 1u].lo = cand + size;
                sp[i + 1u].hi = old_hi;
                (*n_sp)++;
            } else if (has_l) {
                sp[i].lo = old_lo;
                sp[i].hi = cand;
            } else if (has_r) {
                sp[i].lo = cand + size;
                sp[i].hi = old_hi;
            } else {
                for (uint32_t j = i; j + 1u < *n_sp; ++j) sp[j] = sp[j + 1u];
                (*n_sp)--;
            }
            return 1;
        }
    }
    return 0;
}

/* Wave 3C-2 (G-IN): 4 MiB TLB page-safe VTCM planner for 1024-row (band_mult=2) FITQ-t4 W8A8!
 * Packs 2x2 MiB wgt + 2xact + 2xout + 2xbias + 2x1 MiB HVX-only vbuf inside 8,096 KiB across
 * ALL 2048 possible 2 KiB-aligned base_va % 4 MiB offsets with 0 crossings and 0 overlap. */
int q4_fitq_hmx_plan_vtcm_1024(q4_fitq_hmx_vtcm_layout_t *L,
                               uintptr_t base_va, size_t budget_bytes,
                               uint32_t k_cols, uint32_t act_slot_bytes,
                               uint32_t out_slot_bytes, uint32_t bias_band_bytes,
                               uint32_t raw_band_bytes, int want_udma) {
    if (!L || k_cols == 0u || act_slot_bytes == 0u || out_slot_bytes == 0u ||
        bias_band_bytes == 0u) {
        if (L) memset(L, 0, sizeof(*L));
        return 0;
    }
    const size_t wgt_band_bytes = (size_t)1024u * (size_t)k_cols;
    const size_t guard_8k       = 8192u;
    const int need_u            = (want_udma && raw_band_bytes > 0u) ? 1 : 0;

    /* Try uDMA-enabled passes first (if requested), then non-uDMA fallback. */
    for (int req_u = need_u; req_u >= 0; --req_u) {
        for (int wpass = 0; wpass < 2; ++wpass) {
            const size_t wgt_guard = (wpass == 0) ? guard_8k : 0u;
            for (int mode = 0; mode < 4; ++mode) {
                q4_vtcm_span_t sp[16];
                uint32_t n_sp = 1u;
                sp[0].lo = 0u;
                sp[0].hi = budget_bytes;
                q4_fitq_hmx_vtcm_layout_t t;
                memset(&t, 0, sizeof(t));
                int ok = 1;

                if (mode == 0) {
                    /* Mode 0: Largest-first (wgt[0..1], act[0..1], out[0..1], bias[0..1], vbuf[0..1]) */
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, wgt_band_bytes, 4096u, wgt_guard, 1, &t.off_wgt[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, wgt_band_bytes, 4096u, wgt_guard, 1, &t.off_wgt[1]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, act_slot_bytes, 4096u, guard_8k, 1, &t.off_act[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, act_slot_bytes, 4096u, guard_8k, 1, &t.off_act[1]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, out_slot_bytes, 2048u, guard_8k, 1, &t.off_out[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, out_slot_bytes, 2048u, guard_8k, 1, &t.off_out[1]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, bias_band_bytes, 2048u, guard_8k, 1, &t.off_bias[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, bias_band_bytes, 2048u, guard_8k, 1, &t.off_bias[1]);
                    if (req_u) {
                        ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, raw_band_bytes, 128u, 0u, 0, &t.off_vbuf[0]);
                        ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, raw_band_bytes, 128u, 0u, 0, &t.off_vbuf[1]);
                    }
                } else if (mode == 1) {
                    /* Mode 1: True largest-first incl. vbuf[0..1] right after wgt[0..1] (solves R0 in (0..2 MiB)!) */
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, wgt_band_bytes, 4096u, wgt_guard, 1, &t.off_wgt[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, wgt_band_bytes, 4096u, wgt_guard, 1, &t.off_wgt[1]);
                    if (req_u) {
                        ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, raw_band_bytes, 128u, 0u, 0, &t.off_vbuf[0]);
                        ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, raw_band_bytes, 128u, 0u, 0, &t.off_vbuf[1]);
                    }
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, act_slot_bytes, 4096u, guard_8k, 1, &t.off_act[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, act_slot_bytes, 4096u, guard_8k, 1, &t.off_act[1]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, out_slot_bytes, 2048u, guard_8k, 1, &t.off_out[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, out_slot_bytes, 2048u, guard_8k, 1, &t.off_out[1]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, bias_band_bytes, 2048u, guard_8k, 1, &t.off_bias[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, bias_band_bytes, 2048u, guard_8k, 1, &t.off_bias[1]);
                } else if (mode == 2) {
                    /* Mode 2: Interleave HVX-only vbuf[0] across 4 MiB boundary before wgt[1] */
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, wgt_band_bytes, 4096u, wgt_guard, 1, &t.off_wgt[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, act_slot_bytes, 4096u, guard_8k, 1, &t.off_act[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, act_slot_bytes, 4096u, guard_8k, 1, &t.off_act[1]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, out_slot_bytes, 2048u, guard_8k, 1, &t.off_out[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, out_slot_bytes, 2048u, guard_8k, 1, &t.off_out[1]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, bias_band_bytes, 2048u, guard_8k, 1, &t.off_bias[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, bias_band_bytes, 2048u, guard_8k, 1, &t.off_bias[1]);
                    if (req_u) {
                        ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, raw_band_bytes, 128u, 0u, 0, &t.off_vbuf[0]);
                    }
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, wgt_band_bytes, 4096u, wgt_guard, 1, &t.off_wgt[1]);
                    if (req_u) {
                        ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, raw_band_bytes, 128u, 0u, 0, &t.off_vbuf[1]);
                    }
                } else {
                    /* Mode 3: Classic order (act, out, bias, wgt[0..1], vbuf[0..1]) */
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, act_slot_bytes, 4096u, guard_8k, 1, &t.off_act[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, act_slot_bytes, 4096u, guard_8k, 1, &t.off_act[1]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, out_slot_bytes, 2048u, guard_8k, 1, &t.off_out[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, out_slot_bytes, 2048u, guard_8k, 1, &t.off_out[1]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, bias_band_bytes, 2048u, guard_8k, 1, &t.off_bias[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, bias_band_bytes, 2048u, guard_8k, 1, &t.off_bias[1]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, wgt_band_bytes, 4096u, wgt_guard, 1, &t.off_wgt[0]);
                    ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, wgt_band_bytes, 4096u, wgt_guard, 1, &t.off_wgt[1]);
                    if (req_u) {
                        ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, raw_band_bytes, 128u, 0u, 0, &t.off_vbuf[0]);
                        ok = ok && q4_vtcm_span_alloc(sp, &n_sp, base_va, raw_band_bytes, 128u, 0u, 0, &t.off_vbuf[1]);
                    }
                }

                if (ok) {
                    size_t he = 0u;
                    for (uint32_t i = 0u; i < 2u; ++i) {
                        if (t.off_act[i]  + act_slot_bytes  > he) he = t.off_act[i]  + act_slot_bytes;
                        if (t.off_out[i]  + out_slot_bytes  > he) he = t.off_out[i]  + out_slot_bytes;
                        if (t.off_bias[i] + bias_band_bytes > he) he = t.off_bias[i] + bias_band_bytes;
                        if (t.off_wgt[i]  + wgt_band_bytes  > he) he = t.off_wgt[i]  + wgt_band_bytes;
                    }
                    size_t tot = he;
                    if (req_u) {
                        for (uint32_t i = 0u; i < 2u; ++i) {
                            if (t.off_vbuf[i] + raw_band_bytes > tot) tot = t.off_vbuf[i] + raw_band_bytes;
                        }
                        t.use_udma = 1;
                    }
                    t.hmx_end     = he;
                    t.total_bytes = tot;
                    t.valid       = 1;
                    *L = t;
                    return 1;
                }
            }
        }
    }
    memset(L, 0, sizeof(*L));
    return 0;
}

int q4_fitq_hmx_plan_vtcm(q4_fitq_hmx_vtcm_layout_t *L,
                          uintptr_t base_va, size_t budget_bytes,
                          uint32_t k_cols, uint32_t n_act_slots,
                          uint32_t act_slot_bytes, uint32_t out_slot_bytes,
                          uint32_t raw_band_bytes, int want_udma) {
    return q4_fitq_hmx_plan_vtcm_ex(L, base_va, budget_bytes, k_cols, n_act_slots,
                                    act_slot_bytes, out_slot_bytes, 4096u,
                                    raw_band_bytes, want_udma);
}

/* #1037: 4 MiB TLB page-safe VTCM layout planner for Weight-Stationary mHC (Pass 1 & Pass 2).
 * Places every HMX section (:deep act/out + wgt) with 8 KiB guard strictly inside a single
 * 4 MiB TLB page; HVX-only tmp_w & uDMA wraw follow after hmx_end (total <= 6.31 MiB << 8 MiB). */
int q4_hc_ws_plan_vtcm(q4_hc_ws_vtcm_layout_t *L, uintptr_t base_va, size_t budget_bytes) {
    if (!L) return 0;
    q4_hc_ws_vtcm_layout_t t;
    memset(&t, 0, sizeof(t));
    const size_t guard_8k = 8192u;
    size_t off = 0u;

    off = q4_hmx_vtcm_sec_off_ex(off, 1024u * 1024u, 4096u, guard_8k, base_va);
    t.off_wgt = off;
    off += 1024u * 1024u;

    for (uint32_t i = 0u; i < 2u; ++i) {
        off = q4_hmx_vtcm_sec_off_ex(off, 512u * 1024u, 4096u, guard_8k, base_va);
        t.off_act[i] = off;
        off += 512u * 1024u;
    }
    for (uint32_t i = 0u; i < 2u; ++i) {
        off = q4_hmx_vtcm_sec_off_ex(off, 256u * 1024u, 2048u, guard_8k, base_va);
        t.off_out[i] = off;
        off += 256u * 1024u;
    }
    t.hmx_end = off;

    off = q4_hmx_vtcm_align_va(off, 128u, base_va);
    t.off_tmp_w = off;
    off += 512u * 1024u;

    off = q4_hmx_vtcm_align_va(off, 128u, base_va);
    t.off_wraw = off;
    off += 2176u * 1024u;

    t.total_bytes = off;
    if (off > budget_bytes) {
        memset(L, 0, sizeof(*L));
        return 0;
    }
    t.valid = 1;
    *L = t;
    return 1;
}

/* Drop 2C (G1): 4 MiB TLB page-safe VTCM planner for WS W8A8 64xK TILE32 slab (54.8 TOPS).
 * Prefers the largest p_blk fitting ALL HMX banks (act[0..1], out[0..1], bias, wgt) PLUS
 * raw weight uDMA staging vbuf (1.0x uDMA even for K=4096!); falls back to cached DDR if needed. */
int q4_t32_ws_u8_plan_vtcm(q4_t32_ws_u8_vtcm_layout_t *L, uintptr_t base_va, size_t budget_bytes,
                           uint32_t k_tile, uint32_t n_pairs, size_t pair_bytes, int want_udma) {
    if (!L || k_tile == 0u || (k_tile & 127u) != 0u || k_tile > 2048u || n_pairs == 0u) {
        if (L) memset(L, 0, sizeof(*L));
        return 0;
    }
    const uintptr_t page_sz  = (uintptr_t)(4u * 1024u * 1024u);
    const size_t    guard_8k = 8192u;
    size_t iv_s[4], iv_e[4];
    uint32_t n_iv = 0u;
    if (base_va == 0u) {
        iv_s[0] = 0u; iv_e[0] = budget_bytes; n_iv = 1u;
    } else {
        size_t cur = 0u;
        while (cur < budget_bytes && n_iv < 4u) {
            const uintptr_t va = base_va + (uintptr_t)cur;
            const size_t rem_p = (size_t)(page_sz - (va & (page_sz - 1u)));
            const size_t end   = (cur + rem_p < budget_bytes) ? (cur + rem_p) : budget_bytes;
            iv_s[n_iv] = cur;
            iv_e[n_iv] = end;
            n_iv++;
            cur = end;
        }
    }

    const uint32_t k_acc     = ((k_tile & 2047u) == 0u) ? 2048u
                             : (((k_tile & 511u) == 0u) ? 512u
                             : (((k_tile & 255u) == 0u) ? 256u : 128u));
    const uint32_t n_kblk    = k_tile / k_acc;
    const size_t   act_slot  = (size_t)k_tile * 64u;
    const size_t   wgt_pair  = (size_t)k_tile * 64u;
    const size_t   bias_pair = (size_t)n_kblk * 1024u;
    const size_t   out_pair  = (size_t)n_kblk * 8192u;
    uint32_t b_out_max = (uint32_t)((512u * 1024u) / out_pair);
    if (b_out_max == 0u) b_out_max = 1u;

    static const uint32_t cands[8] = { 32u, 16u, 12u, 8u, 6u, 4u, 2u, 1u };
    /* Maximize p_blk first (so G-OUT/Q-OUT ALWAYS hit p_blk=16, b_out=16, k_acc=2048!),
     * then test low-pack / high-pack / best-fit placements to maximize contiguous free gap for full_udma vbuf! */
    for (uint32_t ci = 0u; ci < 8u; ++ci) {
        uint32_t pb = cands[ci];
        if (pb > n_pairs) pb = n_pairs;
        if (ci > 0u && pb == ((cands[ci - 1u] > n_pairs) ? n_pairs : cands[ci - 1u])) continue;
        const uint32_t bo       = (b_out_max < pb) ? b_out_max : pb;
        const size_t   out_slot = (size_t)bo * out_pair;
        const size_t   bias_sec = (size_t)pb * bias_pair;
        const size_t   wgt_sec  = (size_t)pb * wgt_pair;
        if (wgt_sec > 2048u * 1024u) continue;
        const size_t sec_sz[6] = { wgt_sec, out_slot, out_slot, act_slot, act_slot, bias_sec };
        const size_t sec_al[6] = { 4096u,   4096u,    4096u,    4096u,    4096u,    2048u    };
        uint32_t ord[6] = { 0u, 1u, 2u, 3u, 4u, 5u };
        for (uint32_t a = 0u; a < 6u; ++a) {
            for (uint32_t b = a + 1u; b < 6u; ++b) {
                if (sec_sz[ord[b]] > sec_sz[ord[a]]) {
                    uint32_t tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp;
                }
            }
        }
        q4_t32_ws_u8_vtcm_layout_t best_t;
        memset(&best_t, 0, sizeof(best_t));
        /* Strategies: 0=first-fit low (g=8K), 1=top-down high (g=8K), 2=best-fit (g=8K),
         *             3=first-fit low (wgt_g=0), 4=top-down high (wgt_g=0), 5=best-fit (wgt_g=0). */
        for (int strat = 0; strat < 6; ++strat) {
            const size_t wgt_guard = (strat < 3) ? guard_8k : 0u;
            const int    mode      = strat % 3; /* 0=low, 1=high, 2=best-fit */
            size_t iv_c[4], iv_hi[4];
            for (uint32_t i = 0u; i < n_iv; ++i) { iv_c[i] = iv_s[i]; iv_hi[i] = iv_e[i]; }
            size_t placed[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
            int ok = 1;
            for (uint32_t k = 0u; k < 6u; ++k) {
                const uint32_t s = ord[k];
                const size_t   g = (s == 0u) ? wgt_guard : guard_8k;
                int best_iv = -1;
                size_t best_slack = (size_t)-1;
                size_t best_off = 0u;
                if (mode == 1) {
                    /* Top-down from highest interval to leave a giant contiguous free head! */
                    for (int ii = (int)n_iv - 1; ii >= 0; --ii) {
                        const uint32_t i = (uint32_t)ii;
                        if (iv_hi[i] <= iv_s[i] + sec_sz[s] + g) continue;
                        const size_t max_start = iv_hi[i] - sec_sz[s] - g;
                        const uintptr_t va_ms  = base_va + (uintptr_t)max_start;
                        const size_t rem_al    = (size_t)(va_ms & (sec_al[s] - 1u));
                        if (max_start < rem_al) continue;
                        const size_t ao = max_start - rem_al;
                        if (ao >= iv_s[i] && ao + sec_sz[s] + g <= iv_hi[i]) {
                            best_iv  = (int)i;
                            best_off = ao;
                            break;
                        }
                    }
                    if (best_iv < 0) { ok = 0; break; }
                    placed[s]      = best_off;
                    iv_hi[best_iv] = best_off;
                } else {
                    for (uint32_t i = 0u; i < n_iv; ++i) {
                        const size_t ao = q4_hmx_vtcm_align_va(iv_c[i], sec_al[s], base_va);
                        if (ao + sec_sz[s] + g <= iv_e[i]) {
                            const size_t slack = iv_e[i] - (ao + sec_sz[s]);
                            if (mode == 0 || slack < best_slack) {
                                best_slack = slack;
                                best_iv    = (int)i;
                                best_off   = ao;
                                if (mode == 0) break;
                            }
                        }
                    }
                    if (best_iv < 0) { ok = 0; break; }
                    placed[s]     = best_off;
                    iv_c[best_iv] = best_off + sec_sz[s];
                }
            }
            if (!ok) continue;

            size_t hmx_end = 0u;
            for (uint32_t s = 0u; s < 6u; ++s) {
                if (placed[s] + sec_sz[s] > hmx_end) hmx_end = placed[s] + sec_sz[s];
            }
            if (hmx_end > budget_bytes) continue;

            size_t voff = 0u, vsz = 0u;
            uint32_t vbuf_p = 0u;
            int use_u = 0;
            if (want_udma && pair_bytes > 0u) {
                size_t hs[6], he[6];
                for (uint32_t s = 0u; s < 6u; ++s) { hs[s] = placed[s]; he[s] = placed[s] + sec_sz[s]; }
                for (uint32_t a = 0u; a < 6u; ++a) {
                    for (uint32_t b = a + 1u; b < 6u; ++b) {
                        if (hs[b] < hs[a]) {
                            size_t ts = hs[a]; hs[a] = hs[b]; hs[b] = ts;
                            size_t te = he[a]; he[a] = he[b]; he[b] = te;
                        }
                    }
                }
                const uint32_t vp_cands[5] = { pb, 8u, 4u, 2u, 1u };
                for (uint32_t vi = 0u; vi < 5u && !use_u; ++vi) {
                    uint32_t vp = vp_cands[vi];
                    if (vp > pb || vp == 0u) continue;
                    if (vi > 0u && vp == vp_cands[vi - 1u]) continue;
                    const size_t cand_sz = (size_t)vp * pair_bytes;
                    size_t best_sl = (size_t)-1;
                    size_t g_prev = 0u;
                    for (uint32_t s = 0u; s <= 6u; ++s) {
                        const size_t g_end = (s < 6u) ? hs[s] : budget_bytes;
                        if (g_prev < g_end) {
                            const size_t ao = q4_hmx_vtcm_align_va(g_prev, 128u, base_va);
                            if (ao + cand_sz <= g_end) {
                                const size_t sl = g_end - (ao + cand_sz);
                                if (sl < best_sl) {
                                    best_sl = sl;
                                    voff    = ao;
                                    vsz     = cand_sz;
                                    vbuf_p  = vp;
                                    use_u   = 1;
                                }
                            }
                        }
                        if (s < 6u && he[s] > g_prev) g_prev = he[s];
                    }
                }
            }

            q4_t32_ws_u8_vtcm_layout_t t;
            memset(&t, 0, sizeof(t));
            t.off_wgt     = placed[0];
            t.off_out[0]  = placed[1];
            t.off_out[1]  = placed[2];
            t.off_act[0]  = placed[3];
            t.off_act[1]  = placed[4];
            t.off_bias    = placed[5];
            t.off_vbuf    = use_u ? voff : 0u;
            t.hmx_end     = hmx_end;
            t.total_bytes = (use_u && voff + vsz > hmx_end) ? (voff + vsz) : hmx_end;
            t.p_blk       = pb;
            t.b_out       = bo;
            t.k_acc       = k_acc;
            t.n_kblk      = n_kblk;
            t.vbuf_p      = vbuf_p;
            t.use_udma    = use_u;
            t.valid       = 1;
            if (!best_t.valid || t.vbuf_p > best_t.vbuf_p) {
                best_t = t;
            }
            if (!want_udma || pair_bytes == 0u || best_t.vbuf_p == pb) {
                *L = best_t;
                return 1;
            }
        }
        if (best_t.valid) {
            *L = best_t;
            return 1;
        }
    }
    memset(L, 0, sizeof(*L));
    return 0;
}

/* Wave 3C (R3+P3): 4 MiB TLB page-safe VTCM planner for WS Scaled-FP16 Deep-HMX (P12_BF16 / BF16).
 * Supports m_sl up to 16 (512 tok/slab for R3 Router, saddle-safe fallback 15/12/8/4/2/1) and
 * p_blk up to 16 (4 MiB weights split into two <=2 MiB HMX banks off_wgt/off_wgt_hi -> 100%
 * 4 MiB TLB-safe across all 2,048 4 KiB offsets for P3 PLE!), plus HVX-only tmp_w. */
int q4_p12_ws_hf_plan_vtcm(q4_p12_ws_hf_vtcm_layout_t *L, uintptr_t base_va, size_t budget_bytes,
                           uint32_t k_tile, uint32_t n_pairs,
                           uint32_t max_p_blk, uint32_t max_m_sl) {
    if (!L || k_tile == 0u || (k_tile & 63u) != 0u || k_tile > 2048u ||
        n_pairs == 0u || max_p_blk == 0u || max_m_sl == 0u) {
        if (L) memset(L, 0, sizeof(*L));
        return 0;
    }
    const uintptr_t page_sz  = (uintptr_t)(4u * 1024u * 1024u);
    const size_t    guard_8k = 8192u;
    size_t iv_s[4], iv_e[4];
    uint32_t n_iv = 0u;
    if (base_va == 0u) {
        iv_s[0] = 0u; iv_e[0] = budget_bytes; n_iv = 1u;
    } else {
        size_t cur = 0u;
        while (cur < budget_bytes && n_iv < 4u) {
            const uintptr_t va = base_va + (uintptr_t)cur;
            const size_t rem_p = (size_t)(page_sz - (va & (page_sz - 1u)));
            const size_t end   = (cur + rem_p < budget_bytes) ? (cur + rem_p) : budget_bytes;
            iv_s[n_iv] = cur;
            iv_e[n_iv] = end;
            n_iv++;
            cur = end;
        }
    }

    const size_t tmp_sz = (size_t)64u * k_tile * 2u;
    const uint32_t pb_cap = (max_p_blk < n_pairs) ? max_p_blk : n_pairs;
    const uint32_t ms_cap = (max_m_sl < 16u) ? max_m_sl : 16u;
    const uint32_t pb_cands[6] = { pb_cap, 16u, 8u, 4u, 2u, 1u };
    const uint32_t ms_cands[7] = { ms_cap, 15u, 12u, 8u, 4u, 2u, 1u };

    for (uint32_t pi = 0u; pi < 6u; ++pi) {
        uint32_t pb = pb_cands[pi];
        if (pb > pb_cap || pb == 0u) continue;
        if (pi > 0u && pb == pb_cands[pi - 1u]) continue;
        const size_t wgt_sz = (size_t)pb * (size_t)k_tile * 128u;
        if (wgt_sz > 4096u * 1024u) continue;
        const uint32_t p_wgt0 = (wgt_sz <= 2048u * 1024u) ? pb : ((pb + 1u) >> 1);
        const uint32_t p_wgt1 = pb - p_wgt0;
        const size_t wgt0_sz  = (size_t)p_wgt0 * (size_t)k_tile * 128u;
        const size_t wgt1_sz  = (size_t)p_wgt1 * (size_t)k_tile * 128u;
        if (wgt0_sz > 2048u * 1024u || wgt1_sz > 2048u * 1024u) continue;
        const uint32_t n_sec = (p_wgt1 > 0u) ? 6u : 5u;

        for (uint32_t mi = 0u; mi < 7u; ++mi) {
            uint32_t ms = ms_cands[mi];
            if (ms > ms_cap || ms == 0u) continue;
            if (mi > 0u && ms == ms_cands[mi - 1u]) continue;
            const size_t act_sz = (size_t)ms * (size_t)k_tile * 64u;
            const size_t out_sz = (size_t)pb * (size_t)ms * 4096u;
            const size_t sec_sz[6] = { wgt0_sz, act_sz, act_sz, out_sz, out_sz, wgt1_sz };
            const size_t sec_al[6] = { 4096u,   4096u,  4096u,  2048u,  2048u,  4096u   };

            /* Sort HMX section indices by size descending for optimal best-fit packing. */
            uint32_t ord[6] = { 0u, 1u, 2u, 3u, 4u, 5u };
            for (uint32_t a = 0u; a < n_sec; ++a) {
                for (uint32_t b = a + 1u; b < n_sec; ++b) {
                    if (sec_sz[ord[b]] > sec_sz[ord[a]]) {
                        uint32_t tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp;
                    }
                }
            }

            for (int pass = 0; pass < 2; ++pass) {
                const size_t wgt_g = (pass == 0) ? guard_8k : 0u;
                size_t iv_c[4];
                for (uint32_t i = 0u; i < n_iv; ++i) iv_c[i] = iv_s[i];
                size_t placed[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
                int ok = 1;
                for (uint32_t k = 0u; k < n_sec; ++k) {
                    const uint32_t s = ord[k];
                    const size_t   g = (s == 0u || s == 5u) ? wgt_g : guard_8k;
                    int best_iv = -1;
                    size_t best_slack = (size_t)-1;
                    size_t best_off = 0u;
                    for (uint32_t i = 0u; i < n_iv; ++i) {
                        const size_t ao = q4_hmx_vtcm_align_va(iv_c[i], sec_al[s], base_va);
                        if (ao + sec_sz[s] + g <= iv_e[i]) {
                            const size_t slack = iv_e[i] - (ao + sec_sz[s]);
                            if (slack < best_slack) {
                                best_slack = slack;
                                best_iv    = (int)i;
                                best_off   = ao;
                            }
                        }
                    }
                    if (best_iv < 0) { ok = 0; break; }
                    placed[s]     = best_off;
                    iv_c[best_iv] = best_off + sec_sz[s];
                }
                if (!ok) continue;

                size_t hmx_end = 0u;
                for (uint32_t s = 0u; s < n_sec; ++s) {
                    if (placed[s] + sec_sz[s] > hmx_end) hmx_end = placed[s] + sec_sz[s];
                }
                /* Place HVX-only tmp_w in an unused interval gap first, else after hmx_end. */
                int tmp_ok = 0;
                size_t tmp_off = 0u;
                size_t best_ts = (size_t)-1;
                for (uint32_t i = 0u; i < n_iv; ++i) {
                    const size_t ao = q4_hmx_vtcm_align_va(iv_c[i], 128u, base_va);
                    if (ao + tmp_sz <= iv_e[i]) {
                        const size_t sl = iv_e[i] - (ao + tmp_sz);
                        if (sl < best_ts) { best_ts = sl; tmp_off = ao; tmp_ok = 1; }
                    }
                }
                if (!tmp_ok) {
                    const size_t ao = q4_hmx_vtcm_align_va(hmx_end, 128u, base_va);
                    if (ao + tmp_sz <= budget_bytes) { tmp_off = ao; tmp_ok = 1; }
                }
                if (!tmp_ok) continue;

                q4_p12_ws_hf_vtcm_layout_t t;
                memset(&t, 0, sizeof(t));
                t.off_wgt     = placed[0];
                t.off_wgt_hi  = (p_wgt1 > 0u) ? placed[5] : 0u;
                t.off_act[0]  = placed[1];
                t.off_act[1]  = placed[2];
                t.off_out[0]  = placed[3];
                t.off_out[1]  = placed[4];
                t.off_tmp_w   = tmp_off;
                t.hmx_end     = hmx_end;
                t.total_bytes = (tmp_off + tmp_sz > hmx_end) ? (tmp_off + tmp_sz) : hmx_end;
                t.p_blk       = pb;
                t.p_wgt0      = p_wgt0;
                t.m_sl        = ms;

                /* Wave 3D (W3D-3): Optionally carve 2 ping-pong HVX-only P12 raw (sm+ex) uDMA
                 * banks from unused VTCM gaps (256 rows -> 768 KiB/slot @ K=2048, or 128 rows). */
                {
                    size_t os[7], oe[7];
                    uint32_t no = 0u;
                    for (uint32_t s = 0u; s < n_sec; ++s) {
                        os[no] = placed[s]; oe[no] = placed[s] + sec_sz[s]; no++;
                    }
                    os[no] = tmp_off; oe[no] = tmp_off + tmp_sz; no++;
                    for (uint32_t i = 1u; i < no; ++i) {
                        const size_t ks = os[i], ke = oe[i];
                        uint32_t j = i;
                        while (j > 0u && os[j - 1u] > ks) {
                            os[j] = os[j - 1u]; oe[j] = oe[j - 1u]; j--;
                        }
                        os[j] = ks; oe[j] = ke;
                    }
                    const uint32_t rcands[2] = { 256u, 128u };
                    for (uint32_t ri = 0u; ri < 2u && t.p12_raw_rows == 0u; ++ri) {
                        const uint32_t rr = rcands[ri];
                        if (rr > pb * 64u) continue;
                        const size_t rsz = (size_t)rr * ((size_t)k_tile + ((size_t)k_tile >> 1));
                        size_t found[2] = { 0u, 0u };
                        uint32_t nf = 0u;
                        size_t pe = 0u;
                        for (uint32_t i = 0u; i <= no && nf < 2u; ++i) {
                            const size_t ge = (i < no) ? os[i] : budget_bytes;
                            size_t a = q4_hmx_vtcm_align_va(pe, 128u, base_va);
                            while (nf < 2u && a + rsz <= ge) {
                                found[nf++] = a;
                                a += rsz;
                            }
                            if (i < no && oe[i] > pe) pe = oe[i];
                        }
                        if (nf == 2u) {
                            t.off_p12_raw[0] = found[0];
                            t.off_p12_raw[1] = found[1];
                            t.p12_raw_rows   = rr;
                            for (uint32_t k = 0u; k < 2u; ++k) {
                                if (found[k] + rsz > t.total_bytes) t.total_bytes = found[k] + rsz;
                            }
                        }
                    }
                }
                t.valid       = 1;
                *L = t;
                return 1;
            }
        }
    }
    memset(L, 0, sizeof(*L));
    return 0;
}

/* Wave 3C (S3): 4 MiB TLB page-safe VTCM planner for Full-K Dual-VTCM W8A8 Shared Expert
 * (w_gate/w_up K_acc=2048 + w_down K_acc=512: 3 MiB weights + 48 KiB bias + 2x256K out + 2x128K act_gu + 32K act_dn = 3.86 MiB!). */
int q4_sh_ws_w8a8_plan_vtcm(q4_sh_ws_w8a8_vtcm_layout_t *L, uintptr_t base_va, size_t budget_bytes) {
    if (!L || budget_bytes < 4096u * 1024u) {
        if (L) memset(L, 0, sizeof(*L));
        return 0;
    }
    const uintptr_t page_sz  = (uintptr_t)(4u * 1024u * 1024u);
    const size_t    guard_8k = 8192u;
    size_t iv_s[4], iv_e[4];
    uint32_t n_iv = 0u;
    if (base_va == 0u) {
        iv_s[0] = 0u; iv_e[0] = budget_bytes; n_iv = 1u;
    } else {
        size_t cur = 0u;
        while (cur < budget_bytes && n_iv < 4u) {
            const uintptr_t va = base_va + (uintptr_t)cur;
            const size_t rem_p = (size_t)(page_sz - (va & (page_sz - 1u)));
            const size_t end   = (cur + rem_p < budget_bytes) ? (cur + rem_p) : budget_bytes;
            iv_s[n_iv] = cur;
            iv_e[n_iv] = end;
            n_iv++;
            cur = end;
        }
    }

    /* 11 HMX banks sorted largest-first for guaranteed 4 MiB page packing across ALL 2,048 offsets:
     * 0:wg(1M), 1:wu(1M), 2:wd(1M), 3:out0(256K), 4:out1(256K),
     * 5:act_gu0(128K), 6:act_gu1(128K), 7:act_dn(32K), 8:bd(32K), 9:bg(8K), 10:bu(8K). */
    static const size_t sec_sz[11] = {
        1024u * 1024u, 1024u * 1024u, 1024u * 1024u,
        256u  * 1024u, 256u  * 1024u,
        128u  * 1024u, 128u  * 1024u,
        32u   * 1024u, 32u   * 1024u,
        8u    * 1024u, 8u    * 1024u
    };
    static const size_t sec_al[11] = {
        4096u, 4096u, 4096u,
        4096u, 4096u,
        4096u, 4096u,
        4096u, 2048u,
        2048u, 2048u
    };
    for (int pass = 0; pass < 2; ++pass) {
        const size_t wgt_g = (pass == 0) ? guard_8k : 0u;
        size_t iv_c[4];
        for (uint32_t i = 0u; i < n_iv; ++i) iv_c[i] = iv_s[i];
        size_t placed[11];
        int ok = 1;
        for (uint32_t s = 0u; s < 11u; ++s) {
            const size_t g = (s < 3u) ? wgt_g : guard_8k;
            int best_iv = -1;
            size_t best_slack = (size_t)-1;
            size_t best_off = 0u;
            for (uint32_t i = 0u; i < n_iv; ++i) {
                const size_t ao = q4_hmx_vtcm_align_va(iv_c[i], sec_al[s], base_va);
                if (ao + sec_sz[s] + g <= iv_e[i]) {
                    const size_t slack = iv_e[i] - (ao + sec_sz[s]);
                    if (slack < best_slack) {
                        best_slack = slack;
                        best_iv    = (int)i;
                        best_off   = ao;
                    }
                }
            }
            if (best_iv < 0) { ok = 0; break; }
            placed[s]     = best_off;
            iv_c[best_iv] = best_off + sec_sz[s];
        }
        if (ok) {
            q4_sh_ws_w8a8_vtcm_layout_t t;
            memset(&t, 0, sizeof(t));
            t.off_wg         = placed[0];
            t.off_wu         = placed[1];
            t.off_wd         = placed[2];
            t.off_out[0]     = placed[3];
            t.off_out[1]     = placed[4];
            t.off_act_gu     = placed[5];
            t.off_act_gu_hi  = placed[6];
            t.off_act_dn     = placed[7];
            t.off_bd         = placed[8];
            t.off_bg         = placed[9];
            t.off_bu         = placed[10];
            t.out_slot_bytes = 256u * 1024u;
            t.bias_gu_bytes  = 8u   * 1024u;
            t.bias_dn_bytes  = 32u  * 1024u;
            t.b_gu           = 8u;
            t.b_dn           = 32u;
            size_t max_end = 0u;
            for (uint32_t s = 0u; s < 11u; ++s) {
                if (placed[s] + sec_sz[s] > max_end) max_end = placed[s] + sec_sz[s];
            }
            t.total_bytes = max_end;
            t.valid       = 1;
            *L = t;
            return 1;
        }
    }
    memset(L, 0, sizeof(*L));
    return 0;
}

/* Wave 3D (W3D-1a): 4 MiB TLB page-safe VTCM planner for Overlapped Full-K W8A8 mHC:
 *   11 HMX banks (5,920 KiB: 4x1 MiB wdn/wup + 3x512 KiB act_dn/out_up + 2x128 KiB out_dn/bias_up
 *                 + 2x16 KiB act_up/bias_dn, ALL 4K banks placed before 2K banks -> 0 align gaps!)
 * + 128 x 16 KiB HVX-only FP16 hn_tok banks (2,048 KiB = 2 full ping-pong slabs!)
 * = 7,968 KiB <= 8,096 KiB, 0 HMX 4 MiB TLB page crosses across ALL 2,048 offsets! */
int q4_hc_ws_w8a8_plan_vtcm(q4_hc_ws_w8a8_vtcm_layout_t *L, uintptr_t base_va, size_t budget_bytes) {
    if (!L || budget_bytes < 7968u * 1024u) {
        if (L) memset(L, 0, sizeof(*L));
        return 0;
    }
    const uintptr_t page_sz  = (uintptr_t)(4u * 1024u * 1024u);
    const size_t    guard_8k = 8192u;
    size_t iv_s[4], iv_e[4];
    uint32_t n_iv = 0u;
    if (base_va == 0u) {
        iv_s[0] = 0u; iv_e[0] = budget_bytes; n_iv = 1u;
    } else {
        size_t cur = 0u;
        while (cur < budget_bytes && n_iv < 4u) {
            const uintptr_t va = base_va + (uintptr_t)cur;
            const size_t rem_p = (size_t)(page_sz - (va & (page_sz - 1u)));
            const size_t end   = (cur + rem_p < budget_bytes) ? (cur + rem_p) : budget_bytes;
            iv_s[n_iv] = cur;
            iv_e[n_iv] = end;
            n_iv++;
            cur = end;
        }
    }

    /* 11 HMX banks sorted largest-first (4K banks before 2K banks to eliminate align gaps):
     * 0:wdn0(1M), 1:wdn1(1M), 2:wup0(1M), 3:wup1(1M),
     * 4:act_dn(512K), 5:out_up0(512K), 6:out_up1(512K),
     * 7:out_dn(128K), 8:act_up(16K,4K), 9:bias_up(128K,2K), 10:bias_dn(16K,2K). */
    static const size_t sec_sz[11] = {
        1024u * 1024u, 1024u * 1024u, 1024u * 1024u, 1024u * 1024u,
        512u  * 1024u, 512u  * 1024u, 512u  * 1024u,
        128u  * 1024u, 16u   * 1024u, 128u  * 1024u, 16u   * 1024u
    };
    static const size_t sec_al[11] = {
        4096u, 4096u, 4096u, 4096u,
        4096u, 4096u, 4096u,
        4096u, 4096u, 2048u, 2048u
    };
    for (int pass = 0; pass < 3; ++pass) {
        const size_t wgt_g     = (pass == 0) ? guard_8k : 0u;
        const int    first_fit = (pass == 2) ? 1 : 0;
        size_t iv_c[4];
        for (uint32_t i = 0u; i < n_iv; ++i) iv_c[i] = iv_s[i];
        size_t placed[11];
        int ok = 1;
        for (uint32_t s = 0u; s < 11u; ++s) {
            const size_t g = (s < 4u) ? wgt_g : guard_8k;
            int best_iv = -1;
            size_t best_slack = (size_t)-1;
            size_t best_off = 0u;
            for (uint32_t i = 0u; i < n_iv; ++i) {
                const size_t ao = q4_hmx_vtcm_align_va(iv_c[i], sec_al[s], base_va);
                if (ao + sec_sz[s] + g <= iv_e[i]) {
                    const size_t slack = iv_e[i] - (ao + sec_sz[s]);
                    if (first_fit || slack < best_slack) {
                        best_slack = slack;
                        best_iv    = (int)i;
                        best_off   = ao;
                        if (first_fit) break;
                    }
                }
            }
            if (best_iv < 0) { ok = 0; break; }
            placed[s]     = best_off;
            iv_c[best_iv] = best_off + sec_sz[s];
        }
        if (!ok) continue;

        /* Sort 11 placed HMX intervals and carve 128 x 16 KiB HVX-only FP16 hn_tok slots. */
        size_t hs[11], he[11];
        for (uint32_t i = 0u; i < 11u; ++i) { hs[i] = placed[i]; he[i] = placed[i] + sec_sz[i]; }
        for (uint32_t i = 1u; i < 11u; ++i) {
            const size_t ks = hs[i], ke = he[i];
            uint32_t j = i;
            while (j > 0u && hs[j - 1u] > ks) {
                hs[j] = hs[j - 1u]; he[j] = he[j - 1u]; j--;
            }
            hs[j] = ks; he[j] = ke;
        }
        const size_t hn_sz = 16u * 1024u;
        uint32_t hn_found = 0u;
        size_t prev_end = 0u;
        for (uint32_t i = 0u; i <= 11u && hn_found < 128u; ++i) {
            const size_t gap_end = (i < 11u) ? hs[i] : budget_bytes;
            size_t a = q4_hmx_vtcm_align_va(prev_end, 128u, base_va);
            while (hn_found < 128u && a + hn_sz <= gap_end) {
                L->off_hn_tok[hn_found >> 6][hn_found & 63u] = a;
                hn_found++;
                a += hn_sz;
            }
            if (i < 11u && he[i] > prev_end) prev_end = he[i];
        }
        if (hn_found == 128u) {
            L->off_wdn[0]    = placed[0];
            L->off_wdn[1]    = placed[1];
            L->off_wup[0]    = placed[2];
            L->off_wup[1]    = placed[3];
            L->off_act_dn    = placed[4];
            L->off_out_up[0] = placed[5];
            L->off_out_up[1] = placed[6];
            L->off_out_dn    = placed[7];
            L->off_act_up    = placed[8];
            L->off_bias_up   = placed[9];
            L->off_bias_dn   = placed[10];
            L->off_hn_f16[0] = L->off_hn_tok[0][0];
            L->off_hn_f16[1] = L->off_hn_tok[1][0];
            size_t max_end = 0u;
            for (uint32_t s = 0u; s < 11u; ++s) {
                if (placed[s] + sec_sz[s] > max_end) max_end = placed[s] + sec_sz[s];
            }
            for (uint32_t s = 0u; s < 2u; ++s) {
                for (uint32_t t = 0u; t < 64u; ++t) {
                    if (L->off_hn_tok[s][t] + hn_sz > max_end) max_end = L->off_hn_tok[s][t] + hn_sz;
                }
            }
            L->total_bytes = max_end;
            L->valid       = 1;
            return 1;
        }
    }
    memset(L, 0, sizeof(*L));
    return 0;
}


#ifdef __hexagon__
/* ===========================================================================
 * Arm 5: Deep-HMX INT8 (W8A16 / U8xS8, G=64) GEMM + live-silicon self-test
 *   - Uses activation.ub = mxmem:deep + weight.b = mxmem + mxswapacc +
 *     bias = mxmem2 + cvt.uh = acc(#0):2x1 + mxmem = cvt.
 *   - Zero FP16 weight dequant! Feeds directly from zero-LUT TILE32 unpack
 *     (Q8/W4/W6/W3/W2_G64 -> s8) + 4-stage vdeal(#-4) transpose into VTCM.
 *   - Dynamic per-column power-of-2 shift p_c prevents 16-bit wrap; activations
 *     clamped symmetrically (u16 in [1..65535], u8 in [1..255]) with rank-1
 *     offset -(sum_w << 7) folded into hardware bias.
 *   - Streams DDR TILE32 weights via double-buffered srcbypass=1 VTCM uDMA
 *     (expert_buf[0/1]) whenever !ctx->dma_busy_moe!
 * =========================================================================== */
static inline uint32_t q4_hmx_pick_shift_p(uint32_t l1_w) {
    uint32_t mag = l1_w << 7;
    uint32_t p = 0u;
    while (p < 14u && mag >= (32766u << p)) p++;
    return p;
}

/* B2: Hardware-direct W8A8 dynamic right-shift & zero-point bias (branchless HVX on v81).
 * sr_base MUST reside in DDR (staged via 128B HVX vmem if weights are in VTCM -> 0 scalar VTCM!). */
static inline void q4_hmx_fill_i8_bias(uint32_t *dst_256b, const int32_t *sum_w,
                                       const uint32_t *l1_w, float *sc_eff_32,
                                       const uint8_t *sr_base_ddr, size_t sr_row_stride,
                                       uint32_t g_idx, float inv_sh) {
#ifdef __hexagon__
    if ((((uintptr_t)dst_256b | (uintptr_t)sum_w | (uintptr_t)l1_w) & 127u) == 0u) {
        uint32_t h32[32] __attribute__((aligned(128)));
        const uint32_t *h32_ptr = NULL;
        if (sc_eff_32 && sr_base_ddr) {
            const uint8_t *sp = sr_base_ddr + (size_t)g_idx * 2u;
            for (uint32_t c = 0u; c < 32u; c++) {
                h32[c] = (uint32_t)rd_u16_m(sp + (size_t)c * sr_row_stride);
            }
            h32_ptr = h32;
        }
        uint32_t inv_sh_bits = 0u;
        memcpy(&inv_sh_bits, &inv_sh, 4u);
        q4_hmx_fill_i8_bias_v81(dst_256b, sum_w, l1_w, sc_eff_32, h32_ptr, inv_sh_bits);
        return;
    }
#endif
    for (uint32_t c = 0u; c < 32u; c++) {
        uint32_t p = q4_hmx_pick_shift_p(l1_w[c]);
        dst_256b[c] = 0x4000u - (p << 10);
        int32_t half_r = (p > 0u) ? (1 << (p - 1u)) : 0;
        int32_t ib = (32768 << p) + half_r - (sum_w[c] << 7);
        dst_256b[32u + c] = (uint32_t)ib;
        if (sc_eff_32 && sr_base_ddr) {
            uint16_t hbits = rd_u16_m(sr_base_ddr + (size_t)c * sr_row_stride + (size_t)g_idx * 2u);
            sc_eff_32[c] = q4_f16_to_f32_fast(hbits) * inv_sh * (float)(1u << p);
        }
    }
}

/* Wave-8 P0-2: Zero-scalar-gather variant consuming HVX-transposed h32[32] directly! */
static inline void q4_hmx_fill_i8_bias_pre(uint32_t *dst_256b, const int32_t *sum_w,
                                           const uint32_t *l1_w, float *sc_eff_32,
                                           const uint32_t *h32_pre_128b, float inv_sh) {
    uint32_t inv_sh_bits = 0u;
    memcpy(&inv_sh_bits, &inv_sh, 4u);
    q4_hmx_fill_i8_bias_v81(dst_256b, sum_w, l1_w, sc_eff_32,
                            sc_eff_32 ? h32_pre_128b : NULL, inv_sh_bits);
}

/* Drop 2C/2D: Exact 16-bit hi+lo dual bias fill for 64x64 W8A8 (54.8 TOPS) U8xS8 HMX! */
static inline void q4_hmx_fill_i8_bias_hilo_pre(uint32_t *dst_512b, const int32_t *sum_w,
                                                const uint32_t *l1_w, float *sc_eff_32,
                                                const uint32_t *h32_pre_128b, float inv_sh) {
    uint32_t inv_sh_bits = 0u;
    memcpy(&inv_sh_bits, &inv_sh, 4u);
    q4_hmx_fill_i8_bias_hilo_v81(dst_512b, sum_w, l1_w, sc_eff_32,
                                 sc_eff_32 ? h32_pre_128b : NULL, inv_sh_bits);
}

static inline void q4_hmx_fill_i8_bias_hilo(uint32_t *dst_512b, const int32_t *sum_w,
                                            const uint32_t *l1_w, float *sc_eff_32,
                                            const uint8_t *sr_base_ddr, size_t sr_row_stride,
                                            uint32_t g_idx, float inv_sh) {
    uint32_t h32[32] __attribute__((aligned(128)));
    const uint32_t *h32_ptr = NULL;
    if (sc_eff_32 && sr_base_ddr) {
        const uint8_t *sp = sr_base_ddr + (size_t)g_idx * 2u;
        for (uint32_t c = 0u; c < 32u; ++c) {
            h32[c] = (uint32_t)rd_u16_m(sp + (size_t)c * sr_row_stride);
        }
        h32_ptr = h32;
    }
    uint32_t inv_sh_bits = 0u;
    memcpy(&inv_sh_bits, &inv_sh, 4u);
    q4_hmx_fill_i8_bias_hilo_v81(dst_512b, sum_w, l1_w, sc_eff_32, h32_ptr, inv_sh_bits);
}

/* Zero-scalar-VTCM staging of TILE32 FP16 scale table into L1D DDR via 128B HVX vmem. */
static inline const uint8_t *q4_hmx_stage_sr_ddr(uint8_t *sr_ddr, const uint8_t *tile,
                                                 size_t sr_off, size_t sr_bytes,
                                                 size_t tbytes, int in_vtcm) {
    if (!in_vtcm) return tile + sr_off;
    const size_t rem = sr_bytes & 127u;
    if (rem == 0u && sr_off + sr_bytes <= tbytes) {
        q4_hvx_copy_vecs_v81(sr_ddr, tile + sr_off, (uint32_t)(sr_bytes >> 7));
        return sr_ddr;
    }
    const size_t pad_lead = (rem != 0u) ? (128u - rem) : 0u;
    if (sr_off >= pad_lead && sr_off + sr_bytes <= tbytes) {
        q4_hvx_copy_vecs_v81(sr_ddr, tile + (sr_off - pad_lead),
                             (uint32_t)((sr_bytes + pad_lead) >> 7));
        return sr_ddr + pad_lead;
    }
    /* Unaligned tiny fallback (only if sr_off < pad_lead; safe for any aligned tbytes) */
    q4_hvx_copy_vecs_v81(sr_ddr, tile + sr_off, (uint32_t)((sr_bytes + 127u) >> 7));
    return sr_ddr;
}

typedef struct {
    const void *act;
    const void *wgt;
    void       *out;
    const void *bias;
    uint32_t    op;
    uint32_t    arg0;
    uint32_t    arg1;
} q4_pipe_selftest_arg_t;

/* Pure-HMX callback for selftest (ZERO HVX instructions — safe on HMX-only thread 9!). */
static void q4_pipe_selftest_hmx_cb(void *arg) {
    const q4_pipe_selftest_arg_t *a = (const q4_pipe_selftest_arg_t *)arg;
    switch (a->op) {
        case 0u: q4_hmx_gemm_32xK_w8a16_v81(a->act, a->wgt, a->out, a->bias, a->arg0); break;
        case 1u: q4_hmx_gemm_32x64_g64_dual_v81(a->act, a->wgt, a->out, a->bias, a->arg0); break;
        case 2u: q4_hmx_gemm_32x64_g64_dual_nop_v81(a->act, a->wgt, a->out, a->bias, a->arg0); break;
        case 3u: q4_hmx_gemm_32xK_dual_w8a16_v81(a->act, a->wgt, a->out, a->bias, a->arg0, a->arg1); break;
        case 4u: q4_hmx_gemm_32x32_u8s8_deep_v81(a->act, a->wgt, a->out, a->bias); break;
        default: break;
    }
}

static int q4_pipe_selftest_run(q4_dsp_session_t *sess, uint32_t op,
                                const void *act, const void *wgt,
                                void *out, const void *bias,
                                uint32_t arg0, uint32_t arg1) {
    q4_pipe_selftest_arg_t a = { act, wgt, out, bias, op, arg0, arg1 };
    if (!sess) {
        q4_pipe_selftest_hmx_cb(&a);
        return Q4_OK;
    }
    int rc = q4_session_hmx_submit(sess, q4_pipe_selftest_hmx_cb, &a);
    if (rc == Q4_OK) rc = q4_session_hmx_wait(sess);
    return rc;
}

/* Shared parity self-test (called by kernel_id=11 AND lazy 1-time session check).
 * When sess != NULL, HVX pack/epilogue runs on Worker 0 (which holds HVX 128B) and
 * ONLY pure-HMX GEMM ops run inside q4-hmx-q (HMX-only thread 9!). 0 scalar VTCM! */
static int q4_pipe_i8_selftest_vtcm_ex(q4_dsp_session_t *sess, q4_vtcm_arena_t *vtcm,
                                       float *max_err_out, uint32_t *fmask_out) {
    if (max_err_out) *max_err_out = 0.0f;
    if (fmask_out)   *fmask_out   = 0u;
    uint8_t *act_crot = NULL, *wgt_crot = NULL, *out_crot = NULL;
    uint32_t *bias_buf = NULL;
    uint8_t *st_base = NULL;
    size_t   st_cap  = 0u;
    if (vtcm && vtcm->hmx_a2.ready && vtcm->hmx_a2.act_crot[0] &&
        vtcm->hmx_a2.act_crot_bytes >= 65536u) {
        st_base = vtcm->hmx_a2.act_crot[0];
        st_cap  = vtcm->hmx_a2.act_crot_bytes;
    } else if (vtcm && vtcm->moe.hmx_act && vtcm->moe.hmx_wgt && vtcm->moe.hmx_out) {
        st_base = vtcm->moe.hmx_act;
        st_cap  = 256u * 1024u;
    }
    if (st_base && st_cap >= 65536u) {
        const uintptr_t bva = (uintptr_t)st_base;
        size_t off = 0u;
        off = q4_hmx_vtcm_sec_off_ex(off, 4096u, 2048u, 8192u, bva);
        act_crot = st_base + off; off += 4096u;
        off = q4_hmx_vtcm_sec_off_ex(off, 4096u, 2048u, 8192u, bva);
        wgt_crot = st_base + off; off += 4096u;
        off = q4_hmx_vtcm_sec_off_ex(off, 8192u, 2048u, 8192u, bva);
        out_crot = st_base + off; off += 8192u;
        off = q4_hmx_vtcm_sec_off_ex(off, 2048u, 2048u, 8192u, bva);
        bias_buf = (uint32_t *)(st_base + off); off += 2048u;
        if (off > st_cap) {
            if (fmask_out) *fmask_out = 1u;
            return Q4_ERR_INTERNAL;
        }
    } else {
        if (fmask_out) *fmask_out = 1u;
        return Q4_ERR_INTERNAL;
    }

    /* All host-visible / scalar-accessed test buffers live in 128B-aligned DDR (0 scalar VTCM!). */
    uint8_t *ddr = (uint8_t *)memalign(128u, 32768u);
    if (!ddr) {
        if (fmask_out) *fmask_out = 1u;
        return Q4_ERR_INTERNAL;
    }
    uint16_t *a_rm16  = (uint16_t *)(ddr + 0u);      /* 4 KiB */
    int8_t   *w_rm8   = (int8_t   *)(ddr + 4096u);   /* 4 KiB */
    uint16_t *o16_ddr = (uint16_t *)(ddr + 8192u);   /* 4 KiB */
    uint16_t *on_ddr  = (uint16_t *)(ddr + 12288u);  /* 4 KiB */
    int32_t  *sum_w   = (int32_t  *)(ddr + 16384u);  /* 128 B */
    uint32_t *l1_w    = (uint32_t *)(ddr + 16512u);  /* 128 B */
    int32_t  *sw32    = (int32_t  *)(ddr + 16640u);  /* 128 B */
    uint32_t *l132    = (uint32_t *)(ddr + 16768u);  /* 128 B */
    float    *sc_w    = (float    *)(ddr + 16896u);  /* 256 B */
    float    *sx_r    = (float    *)(ddr + 17152u);  /* 128 B */
    float    *y_got0  = (float    *)(ddr + 17408u);  /* 256 B */
    float    *y_got1  = (float    *)(ddr + 17664u);  /* 256 B */
    uint8_t  *o_nop_v = out_crot + 4096u;

    uint32_t fmask = 0u;
    float max_err = 0.0f;

    /* Bit 1: U8xS8 (u8 >= 1 clamp, incl. w = -128 edge!) single-croton K=64 + pack_wgt */
    uint32_t seed = 0x5A17C321u;
    for (uint32_t r = 0u; r < 32u; r++) {
        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t k = 0u; k < 64u; k++) {
            seed = seed * 1664525u + 1013904223u;
            int32_t x = (int32_t)(int8_t)(seed >> 24);
            if (x == -128) x = -127; /* u8 >= 1 clamp! */
            uint8_t u = (uint8_t)(x + 128);
            a_rm16[r * 64u + k] = (uint16_t)u << 8;
        }
    }
    for (uint32_t c = 0u; c < 64u; c++) {
        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t k = 0u; k < 64u; k++) {
            seed = seed * 1664525u + 1013904223u;
            int8_t w = (int8_t)(seed >> 24);
            if (c == 0u && (k == 15u || k == 16u || k == 17u)) w = (int8_t)-128;
            w_rm8[c * 64u + k] = w;
        }
    }
    q4_hmx_pack_row_32xK_hf_v81(a_rm16, act_crot, 64u);
    q4_hmx_pack_wgt_32x64_s8_v81(w_rm8, wgt_crot, sum_w, l1_w);
    q4_hmx_fill_i8_bias(bias_buf, sum_w, l1_w, NULL, NULL, 0u, 0u, 1.0f);
    q4_hmx_pack_wgt_32x64_s8_v81(w_rm8 + 2048u, wgt_crot + 2048u, sum_w, l1_w);
    q4_hmx_fill_i8_bias(bias_buf + 64u, sum_w, l1_w, NULL, NULL, 0u, 0u, 1.0f);

    /* Bit 1: verify q4_hmx_gemm_32xK_w8a16_v81 exact 0-LSB on left 32x64 */
    if (q4_pipe_selftest_run(sess, 0u, act_crot, wgt_crot, out_crot, bias_buf, 64u, 0u) != Q4_OK) {
        fmask |= 2u;
    }
    q4_hvx_copy_vecs_v81(o16_ddr, out_crot, 16u);
    for (uint32_t c = 0u; c < 32u && !(fmask & 2u); c++) {
        uint32_t l1 = 0u;
        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t k = 0u; k < 64u; k++) {
            int32_t wv = (int32_t)w_rm8[c * 64u + k];
            l1 += (uint32_t)(wv < 0 ? -wv : wv);
        }
        uint32_t p = q4_hmx_pick_shift_p(l1);
        int32_t half_r = (p > 0u) ? (1 << (p - 1u)) : 0;
        for (uint32_t r = 0u; r < 32u; r++) {
            int32_t dot = 0;
            #pragma clang loop unroll(disable) vectorize(disable)
            for (uint32_t k = 0u; k < 64u; k++) {
                int32_t xv = (int32_t)(a_rm16[r * 64u + k] >> 8) - 128;
                dot += xv * (int32_t)w_rm8[c * 64u + k];
            }
            int32_t exp = (dot + half_r) >> p;
            int32_t got = (int32_t)o16_ddr[(r >> 1) * 64u + c * 2u + (r & 1u)] - 32768;
            if (got != exp) { fmask |= 2u; break; }
        }
    }

    /* Bit 2: dual-tile (q4_hmx_gemm_32x64_g64_dual_v81) vs NOP + generalized 32xK_dual_w8a16 */
    if (q4_pipe_selftest_run(sess, 1u, act_crot, wgt_crot, out_crot, bias_buf, 1u, 0u) != Q4_OK ||
        q4_pipe_selftest_run(sess, 2u, act_crot, wgt_crot, o_nop_v,  bias_buf, 1u, 0u) != Q4_OK) {
        fmask |= 4u;
    }
    q4_hvx_copy_vecs_v81(o16_ddr, out_crot, 32u);
    q4_hvx_copy_vecs_v81(on_ddr,  o_nop_v,  32u);
    if (memcmp(o16_ddr, on_ddr, 4096u) != 0) fmask |= 4u;
    if (q4_pipe_selftest_run(sess, 3u, act_crot, wgt_crot, o_nop_v, bias_buf, 1u, 64u) != Q4_OK) {
        fmask |= 4u;
    }
    q4_hvx_copy_vecs_v81(on_ddr, o_nop_v, 32u);
    if (memcmp(o16_ddr, on_ddr, 4096u) != 0) fmask |= 4u;
    for (uint32_t c = 0u; c < 64u && !(fmask & 4u); c++) {
        uint32_t l1 = 0u;
        int32_t dot = 0;
        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t k = 0u; k < 64u; k++) {
            int32_t wv = (int32_t)w_rm8[c * 64u + k];
            l1 += (uint32_t)(wv < 0 ? -wv : wv);
            dot += ((int32_t)(a_rm16[k] >> 8) - 128) * wv;
        }
        uint32_t p = q4_hmx_pick_shift_p(l1);
        int32_t exp = (dot + (p ? (1 << (p - 1u)) : 0)) >> p;
        uint32_t off = (c < 32u) ? (c * 2u) : (1024u + (c - 32u) * 2u);
        int32_t got = (int32_t)o16_ddr[off] - 32768;
        if (got != exp) fmask |= 4u;
    }

    /* Bit 3: dual-:deep single-croton probe (K=32, activation.ub:deep + weight.b:deep) */
    for (uint32_t c = 0u; c < 32u; c++) {
        int32_t s = 0; uint32_t l1 = 0u;
        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t k = 0u; k < 32u; k++) {
            int32_t wv = (int32_t)w_rm8[c * 64u + k];
            s += wv; l1 += (uint32_t)(wv < 0 ? -wv : wv);
        }
        sw32[c] = s; l132[c] = l1;
    }
    q4_hmx_fill_i8_bias(bias_buf + 128u, sw32, l132, NULL, NULL, 0u, 0u, 1.0f);
    if (q4_pipe_selftest_run(sess, 4u, act_crot, wgt_crot, o_nop_v, bias_buf + 128u, 0u, 0u) != Q4_OK) {
        fmask |= 8u;
    }
    q4_hvx_copy_vecs_v81(on_ddr, o_nop_v, 16u);
    for (uint32_t c = 0u; c < 32u && !(fmask & 8u); c++) {
        uint32_t p = q4_hmx_pick_shift_p(l132[c]);
        int32_t half_r = (p > 0u) ? (1 << (p - 1u)) : 0;
        for (uint32_t r = 0u; r < 32u; r++) {
            int32_t dot = 0;
            #pragma clang loop unroll(disable) vectorize(disable)
            for (uint32_t k = 0u; k < 32u; k++) {
                int32_t xv = (int32_t)(a_rm16[r * 64u + k] >> 8) - 128;
                dot += xv * (int32_t)w_rm8[c * 64u + k];
            }
            int32_t exp = (dot + half_r) >> p;
            int32_t got = (int32_t)on_ddr[(r >> 1) * 64u + c * 2u + (r & 1u)] - 32768;
            if (got != exp) { fmask |= 8u; break; }
        }
    }

    /* Bit 4: full W8A16 + HVX epilogue_rowpair_f32 end-to-end FP32 accuracy */
    for (uint32_t r = 0u; r < 32u; r++) {
        sx_r[r] = 0.01f * (float)(1u + (r & 7u));
        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t k = 0u; k < 64u; k++) {
            seed = seed * 1664525u + 1013904223u;
            int32_t q16 = (int32_t)(int16_t)(seed >> 16);
            if (q16 == -32768) q16 = -32767;
            a_rm16[r * 64u + k] = (uint16_t)(q16 + 32768);
        }
    }
    q4_hmx_pack_row_32xK_hf_v81(a_rm16, act_crot, 64u);
    for (uint32_t h = 0u; h < 2u; h++) {
        q4_hmx_pack_wgt_32x64_s8_v81(w_rm8 + h * 2048u, wgt_crot + h * 2048u, sum_w, l1_w);
        q4_hmx_fill_i8_bias(bias_buf + h * 64u, sum_w, l1_w, NULL, NULL, 0u, 0u, 1.0f);
        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t c = 0u; c < 32u; c++) {
            uint32_t p = q4_hmx_pick_shift_p(l1_w[c]);
            sc_w[h * 32u + c] = 0.005f * (float)(1u + ((h * 32u + c) & 3u)) * (float)(1u << p);
        }
    }
    if (q4_pipe_selftest_run(sess, 1u, act_crot, wgt_crot, out_crot, bias_buf, 1u, 0u) != Q4_OK) {
        fmask |= 16u;
    }
    const uint16_t *o16_vtcm = (const uint16_t *)out_crot;
    for (uint32_t rp = 0u; rp < 16u; rp++) {
        float sxa = sx_r[rp * 2u] * 256.0f;
        float sxb = sx_r[rp * 2u + 1u] * 256.0f;
        q4_hmx_epilogue_rowpair_f32_v81(o16_vtcm + rp * 64u, sc_w, &sxa, &sxb, 1u, y_got0, y_got1);
        for (uint32_t b = 0u; b < 2u; b++) {
            uint32_t r = rp * 2u + b;
            const float *yg = (b == 0u) ? y_got0 : y_got1;
            const uint16_t *arow = a_rm16 + r * 64u;
            const float sxv = sx_r[r];
            for (uint32_t c = 0u; c < 64u; c++) {
                const int8_t *wrow = w_rm8 + c * 64u;
                int64_t dot = 0;
                #pragma clang loop unroll(disable) vectorize(disable)
                for (uint32_t k = 0u; k < 64u; k++) {
                    dot += ((int64_t)arow[k] - 32768) * (int64_t)wrow[k];
                }
                float wsc = 0.005f * (float)(1u + (c & 3u));
                float ref = (float)dot * sxv * wsc;
                float err = fabsf(yg[c] - ref);
                if (err > max_err) max_err = err;
            }
        }
    }
    /* Max theoretical rounding error for p<=6: 0.5 * 2^(6+8) * 0.08 * 0.02 = 13.1 */
    if (!(max_err < 25.0f)) fmask |= 16u;

    free(ddr);
    if (max_err_out) *max_err_out = max_err;
    if (fmask_out)   *fmask_out   = fmask;
    return (fmask == 0u) ? Q4_OK : Q4_ERR_INTERNAL;
}

int q4_hmx_i8_selftest_vtcm(q4_vtcm_arena_t *vtcm, float *max_err_out, uint32_t *fmask_out) {
    return q4_pipe_i8_selftest_vtcm_ex(NULL, vtcm, max_err_out, fmask_out);
}

int q4_hmx_i8_selftest_sess(q4_dsp_session_t *sess, q4_vtcm_arena_t *vtcm,
                            float *max_err_out, uint32_t *fmask_out) {
    return q4_pipe_i8_selftest_vtcm_ex(sess, vtcm, max_err_out, fmask_out);
}

typedef struct {
    const float *X;
    uint16_t    *tmp_a_rm;   /* [32, k_tile] u16 */
    float       *sx_rows;    /* [32, n_chunks_tile] f32 (scaled by 256.0f for W8A16 epilogue!) */
    uint32_t     m0;
    uint32_t     mb;
    uint32_t     k_cols;
    uint32_t     k0;
    uint32_t     k_tile;
    uint32_t     k_chunk;    /* 64 for TILE32, 512 for FNT-i8! */
} q4_hmx_act_i8_job_t;

static void q4_hmx_quant_act_i8_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hmx_act_i8_job_t *j = (const q4_hmx_act_i8_job_t *)arg;
    const uint32_t n_chunks = j->k_tile / j->k_chunk;
#ifdef __hexagon__
    for (uint32_t r = wid; r < 32u; r += nw) {
        uint16_t *dst = j->tmp_a_rm + (size_t)r * j->k_tile;
        float    *sxr = j->sx_rows  + (size_t)r * n_chunks;
        const float *src = (r < j->mb)
            ? (j->X + (size_t)(j->m0 + r) * j->k_cols + j->k0)
            : NULL;
        if (j->k_chunk == 64u) {
            q4_hmx_quant_act_i8_row_v81(src, n_chunks, dst, sxr);
        } else {
            q4_hmx_quant_act_i8_chunk_v81(src, j->k_chunk, n_chunks, dst, sxr);
        }
    }
#else
    (void)n_chunks; (void)wid; (void)nw;
#endif
}

static inline void q4_copy_64b_u64(void *dst, const void *src) {
    uint64_t *d = (uint64_t *)dst;
    const uint64_t *s = (const uint64_t *)src;
    d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
    d[4] = s[4]; d[5] = s[5]; d[6] = s[6]; d[7] = s[7];
}

/* B2/B3 weight prep: 100% L1D-cached DDR scratch (ZERO scalar VTCM stalls!),
 * zero-transpose vshuffe/vshuffo K=512 FNT-i8 packer, and 128B HVX sr staging. */
static void q4_pipe_prep_w_i8_slice_ex(q4_engine_ctx_t *ctx,
                                       uint16_t qtype, float inv_sh,
                                       const uint8_t *tile_pair, size_t tbytes,
                                       size_t tile_step,
                                       int in_vtcm, uint32_t K, uint32_t k0,
                                       uint32_t ng_tile, uint32_t grp_chunk,
                                       uint8_t *wgt_crot, uint32_t *bias_buf, float *sc_w_eff,
                                       uint32_t wid_phys, uint32_t swid, uint32_t snw,
                                       int is_hilo_bias) {
    const uint32_t ng_full = K >> 6;
    const uint32_t g_base = k0 >> 6;
    const uint32_t n_chunks = ng_tile / grp_chunk;
    const uint32_t n_tasks = n_chunks * 2u;
    const size_t sr_stride = (size_t)ng_full * 2u;
    /* Strictly 128B-aligned L1D-hot DDR scratch (48 KiB/worker -> 0 scalar VTCM!). */
    uintptr_t raw_p = (uintptr_t)(ctx->worker_dq + (size_t)wid_phys * 12288u);
    uint8_t *scr_base = (uint8_t *)((raw_p + 127u) & ~(uintptr_t)127u);
    int8_t   *w_blk  = (int8_t   *)scr_base;           /* 16 KiB */
    uint8_t  *u_tmp  = scr_base + 16384u;              /* 512 B */
    int8_t   *s_tmp  = (int8_t   *)(scr_base + 16896u); /* 512 B */
    int32_t  *sum_w  = (int32_t  *)(scr_base + 17408u); /* 128 B */
    uint32_t *l1_w   = (uint32_t *)(scr_base + 17536u); /* 128 B */
    uint8_t  *sr_ddr = scr_base + 17664u;              /* up to 16 KiB */
    uint32_t *sr_h32[2] = {
        (uint32_t *)(scr_base + 34048u),               /* 4 KiB half 0 transposed u32 scales */
        (uint32_t *)(scr_base + 38144u)                /* 4 KiB half 1 transposed u32 scales */
    };
    int sr_h32_ready[2] = { 0, 0 };

    const uint8_t *sr_cached_tile = NULL;
    const uint8_t *sr_cached_ptr  = NULL;

    for (uint32_t tid = swid; tid < n_tasks; tid += snw) {
        const uint32_t half = tid & 1u;
        const uint32_t ci   = tid >> 1;
        const uint32_t gl0  = ci * grp_chunk;
        const uint32_t c0   = k0 + (gl0 << 6);
        const uint8_t *tile = tile_pair + (size_t)half * tile_step;

        if (q4_qtype_is_fnt_i8(qtype)) {
            /* B3: Zero-transpose K=512 FNT-i8 unpack + vshuffe/vshuffo croton pack (8x fewer drains!). */
            const uint32_t kf = (uint32_t)(qtype - Q4_QT_HVX_FNTI8_4_512) + 4u;
            const size_t tsz = (size_t)64u + (size_t)1024u * kf;
            const uint8_t *sub = tile + (size_t)(c0 >> 9) * tsz;
            const size_t sr_off = (size_t)1024u * kf;
            q4_hvx_unpack_trellis32_fnti8_half_s8_v81(sub, kf, w_blk, q4_fnt_bmask_64);
            q4_hvx_unpack_trellis32_fnti8_half_s8_v81(sub + (size_t)512u * kf, kf,
                                                      w_blk + 8192u, q4_fnt_bmask_64);
            uint8_t *dst_crot = wgt_crot + (size_t)ci * 32768u + (size_t)half * 16384u;
            q4_hmx_pack_fnt_512_s8_v81(w_blk, w_blk + 8192u, dst_crot, sum_w, l1_w);
            const uint8_t *sr_sub_ddr = q4_hmx_stage_sr_ddr(sr_ddr, sub, sr_off, 64u, tsz, in_vtcm);
            q4_hmx_fill_i8_bias(bias_buf + (size_t)ci * 128u + (size_t)half * 64u,
                                sum_w, l1_w,
                                sc_w_eff + (size_t)ci * 64u + (size_t)half * 32u,
                                sr_sub_ddr, 2u, 0u, inv_sh);
            continue;
        }

        if (qtype == Q4_QT_HVX_Q8_G64) {
            const size_t sr_off = (size_t)32u * K;
            if (!sr_h32_ready[half]) {
                if (sr_cached_tile != tile) {
                    sr_cached_ptr = q4_hmx_stage_sr_ddr(sr_ddr, tile, sr_off,
                                                        (size_t)32u * sr_stride, tbytes, in_vtcm);
                    sr_cached_tile = tile;
                }
                if (ng_tile == 4u && sr_stride == 8u) {
                    q4_hvx_sr_transpose_32x4_u16_to_u32_v81(sr_h32[half], sr_cached_ptr);
                    sr_h32_ready[half] = 1;
                } else if (ng_tile == 8u && sr_stride == 16u) {
                    q4_hvx_sr_transpose_32x8_u16_to_u32_v81(sr_h32[half], sr_cached_ptr);
                    sr_h32_ready[half] = 1;
                } else if (ng_tile == 32u && sr_stride == 64u) {
                    q4_hvx_sr_transpose_32x32_u16_to_u32_v81(sr_h32[half], sr_cached_ptr, 64u);
                    sr_h32_ready[half] = 1;
                } else if (ng_tile == 32u && sr_stride >= 128u && (sr_stride & 127u) == 0u) {
                    const uint32_t col_b = g_base * 2u;
                    const uint32_t hi_bit = (col_b & 64u) ? 1u : 0u;
                    q4_hvx_sr_transpose_32x32_u16_to_u32_v81(sr_h32[half],
                                                             sr_cached_ptr + (col_b & ~64u),
                                                             (uint32_t)sr_stride | hi_bit);
                    sr_h32_ready[half] = 1;
                }
            }
            uint8_t  *dst_crot = wgt_crot + (size_t)gl0 * 4096u + (size_t)half * 2048u;
            uint32_t *dst_bias = is_hilo_bias
                               ? (bias_buf + (size_t)gl0 * 256u + (size_t)half * 128u)
                               : (bias_buf + (size_t)gl0 * 128u + (size_t)half * 64u);
            float    *dst_sc   = sc_w_eff + (size_t)gl0 * 64u   + (size_t)half * 32u;
            q4_hmx_pack_wgt_32x64_s8_strided_v81((const int8_t *)(tile + c0), K,
                                                 dst_crot, sum_w, l1_w);
            if (is_hilo_bias) {
                if (sr_h32_ready[half]) {
                    q4_hmx_fill_i8_bias_hilo_pre(dst_bias, sum_w, l1_w, dst_sc,
                                                 sr_h32[half] + (size_t)gl0 * 32u, inv_sh);
                } else {
                    q4_hmx_fill_i8_bias_hilo(dst_bias, sum_w, l1_w, dst_sc,
                                             sr_cached_ptr, sr_stride, g_base + gl0, inv_sh);
                }
            } else if (sr_h32_ready[half]) {
                q4_hmx_fill_i8_bias_pre(dst_bias, sum_w, l1_w, dst_sc,
                                        sr_h32[half] + (size_t)gl0 * 32u, inv_sh);
            } else {
                q4_hmx_fill_i8_bias(dst_bias, sum_w, l1_w, dst_sc,
                                    sr_cached_ptr, sr_stride, g_base + gl0, inv_sh);
            }
            continue;
        }

        size_t sr_off = 0u;
        if (qtype == Q4_QT_HVX_W4_G64) {
            sr_off = (size_t)16u * K;
            const uint8_t *src_w4 = tile + (c0 >> 1);
            if (((K >> 1) & 127u) == 0u && ((uintptr_t)src_w4 & 127u) == 0u) {
                q4_hvx_unpack_scatter_w4_s8_32x256_v81(w_blk, src_w4, K);
            } else {
                #pragma clang loop unroll(disable) vectorize(disable)
                for (uint32_t r = 0u; r < 32u; r++) {
                    q4_hvx_unpack_tile32_w4_u8_v81(u_tmp, tile + (size_t)r * (K >> 1) + (c0 >> 1));
                    q4_hvx_u8_to_sym_s8_v81(s_tmp, u_tmp, 15, 2u);
                    for (uint32_t s = 0u; s < 4u; s++) {
                        q4_copy_64b_u64(w_blk + (size_t)s * 2048u + (size_t)r * 64u, s_tmp + s * 64u);
                    }
                }
            }
        } else if (qtype == Q4_QT_HVX_W6_G64) {
            sr_off = (size_t)24u * K;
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
                        q4_copy_64b_u64(w_blk + (size_t)s * 2048u + (size_t)r * 64u, s_tmp + s * 64u);
                    }
                }
            }
        } else if (qtype == Q4_QT_HVX_W3_G64) {
            sr_off = (size_t)12u * K;
            #pragma clang loop unroll(disable) vectorize(disable)
            for (uint32_t r = 0u; r < 32u; r++) {
                q4_hvx_unpack_tile32_w3_u8_v81(u_tmp,
                    tile + (size_t)r * (K >> 2) + (c0 >> 2),
                    tile + (size_t)8u * K + (size_t)(r >> 1) * (K >> 2) + (c0 >> 2),
                    r & 1u);
                q4_hvx_u8_to_sym_s8_v81(s_tmp, u_tmp, 7, 4u);
                for (uint32_t s = 0u; s < 8u; s++) {
                    q4_copy_64b_u64(w_blk + (size_t)s * 2048u + (size_t)r * 64u, s_tmp + s * 64u);
                }
            }
        } else { /* Q4_QT_HVX_W2_G64 */
            sr_off = (size_t)8u * K;
            const uint8_t *src_w2 = tile + (c0 >> 2);
            if (((K >> 2) & 127u) == 0u && ((uintptr_t)src_w2 & 127u) == 0u) {
                q4_hvx_unpack_scatter_w2_s8_32x512_v81(w_blk, src_w2, K);
            } else {
                #pragma clang loop unroll(disable) vectorize(disable)
                for (uint32_t r = 0u; r < 32u; r++) {
                    q4_hvx_unpack_tile32_w2_u8_v81(u_tmp, tile + (size_t)r * (K >> 2) + (c0 >> 2));
                    q4_hvx_u8_to_sym_s8_v81(s_tmp, u_tmp, 3, 4u);
                    for (uint32_t s = 0u; s < 8u; s++) {
                        q4_copy_64b_u64(w_blk + (size_t)s * 2048u + (size_t)r * 64u, s_tmp + s * 64u);
                    }
                }
            }
        }

        if (!sr_h32_ready[half]) {
            if (sr_cached_tile != tile) {
                sr_cached_ptr = q4_hmx_stage_sr_ddr(sr_ddr, tile, sr_off,
                                                    (size_t)32u * sr_stride, tbytes, in_vtcm);
                sr_cached_tile = tile;
            }
            if (ng_tile == 4u && sr_stride == 8u) {
                q4_hvx_sr_transpose_32x4_u16_to_u32_v81(sr_h32[half], sr_cached_ptr);
                sr_h32_ready[half] = 1;
            } else if (ng_tile == 8u && sr_stride == 16u) {
                q4_hvx_sr_transpose_32x8_u16_to_u32_v81(sr_h32[half], sr_cached_ptr);
                sr_h32_ready[half] = 1;
            } else if (ng_tile == 32u && sr_stride == 64u) {
                q4_hvx_sr_transpose_32x32_u16_to_u32_v81(sr_h32[half], sr_cached_ptr, 64u);
                sr_h32_ready[half] = 1;
            } else if (ng_tile == 32u && sr_stride >= 128u && (sr_stride & 127u) == 0u) {
                const uint32_t col_b = g_base * 2u;
                const uint32_t hi_bit = (col_b & 64u) ? 1u : 0u;
                q4_hvx_sr_transpose_32x32_u16_to_u32_v81(sr_h32[half],
                                                         sr_cached_ptr + (col_b & ~64u),
                                                         (uint32_t)sr_stride | hi_bit);
                sr_h32_ready[half] = 1;
            }
        }
        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t s = 0u; s < grp_chunk; s++) {
            uint32_t gl = gl0 + s;
            uint8_t  *dst_crot = wgt_crot + (size_t)gl * 4096u + (size_t)half * 2048u;
            uint32_t *dst_bias = is_hilo_bias
                               ? (bias_buf + (size_t)gl * 256u + (size_t)half * 128u)
                               : (bias_buf + (size_t)gl * 128u + (size_t)half * 64u);
            float    *dst_sc   = sc_w_eff + (size_t)gl * 64u   + (size_t)half * 32u;
            q4_hmx_pack_wgt_32x64_s8_v81(w_blk + (size_t)s * 2048u, dst_crot, sum_w, l1_w);
            if (is_hilo_bias) {
                if (sr_h32_ready[half]) {
                    q4_hmx_fill_i8_bias_hilo_pre(dst_bias, sum_w, l1_w, dst_sc,
                                                 sr_h32[half] + (size_t)gl * 32u, inv_sh);
                } else {
                    q4_hmx_fill_i8_bias_hilo(dst_bias, sum_w, l1_w, dst_sc,
                                             sr_cached_ptr, sr_stride, g_base + gl, inv_sh);
                }
            } else if (sr_h32_ready[half]) {
                q4_hmx_fill_i8_bias_pre(dst_bias, sum_w, l1_w, dst_sc,
                                        sr_h32[half] + (size_t)gl * 32u, inv_sh);
            } else {
                q4_hmx_fill_i8_bias(dst_bias, sum_w, l1_w, dst_sc,
                                    sr_cached_ptr, sr_stride, g_base + gl, inv_sh);
            }
        }
    }
}

static inline void q4_pipe_prep_w_i8_slice(q4_engine_ctx_t *ctx,
                                           uint16_t qtype, float inv_sh,
                                           const uint8_t *tile_pair, size_t tbytes,
                                           size_t tile_step,
                                           int in_vtcm, uint32_t K, uint32_t k0,
                                           uint32_t ng_tile, uint32_t grp_chunk,
                                           uint8_t *wgt_crot, uint32_t *bias_buf, float *sc_w_eff,
                                           uint32_t wid_phys, uint32_t swid, uint32_t snw) {
    q4_pipe_prep_w_i8_slice_ex(ctx, qtype, inv_sh, tile_pair, tbytes, tile_step,
                               in_vtcm, K, k0, ng_tile, grp_chunk,
                               wgt_crot, bias_buf, sc_w_eff, wid_phys, swid, snw, 0);
}

/* Wave 3C (W3C-1 + W3C-2): Unified on-the-fly TILE32 (Q8/W6/W4/W3/W2) -> Full-K Chained S8
 * weight croton + 512B HI+LO L1-safe bias builder for ONE 32-row tile x ONE K_acc block!
 *   - Supports K_acc in {128, 256, 512, 2048} (ng_acc = K_acc/64 in {2, 4, 8, 32}).
 *   - Zero scalar VTCM accesses (stages sr via HVX vmem into L1D worker_dq).
 *   - Emits contiguous [K_acc x 32] S8 crotons matching q4_hmx_gemm_64x64_k_u8s8_dual_v81! */
static inline void q4_pipe_prep_w_kblk_s8_tile(q4_engine_ctx_t *ctx,
                                               uint16_t qtype, float inv_sh,
                                               const uint8_t *tile, size_t tbytes,
                                               int in_vtcm, uint32_t K,
                                               uint32_t k_blk0, uint32_t k_acc,
                                               uint8_t *dst_crot_half,
                                               uint32_t *dst_bias_half,
                                               float *dst_sc_half,
                                               uint32_t wid_phys) {
    const uint32_t ng_full   = K >> 6;
    const uint32_t ng_acc    = k_acc >> 6;
    const uint32_t g_blk0    = k_blk0 >> 6;
    const size_t   sr_stride = (size_t)ng_full * 2u;

    /* 48 KiB L1D-hot DDR scratch per physical worker (128B aligned, 0 scalar VTCM!). */
    uintptr_t raw_p  = (uintptr_t)(ctx->worker_dq + (size_t)wid_phys * 12288u);
    uint8_t  *scr    = (uint8_t  *)((raw_p + 127u) & ~(uintptr_t)127u);
    int8_t   *w_blk  = (int8_t   *)(scr +     0u); /* 16 KiB [8][32][64] */
    uint8_t  *u_tmp  = (uint8_t  *)(scr + 16384u); /* 512 B */
    int8_t   *s_tmp  = (int8_t   *)(scr + 16896u); /* 512 B */
    int32_t  *sum_w  = (int32_t  *)(scr + 17408u); /* 128 B */
    uint32_t *l1_w   = (uint32_t *)(scr + 17536u); /* 128 B */
    float    *sc_f32 = (float    *)(scr + 17664u); /* 128 B */
    float    *tmp_f  = (float    *)(scr + 17792u); /*  4 KiB [<=32][32] */
    int16_t  *r_q15  = (int16_t  *)(scr + 21888u); /*  2 KiB [<=32][32] */
    uint32_t *sr_h32 = (uint32_t *)(scr + 23936u); /*  4 KiB [<=32][32] */
    uint8_t  *sr_ddr = (uint8_t  *)(scr + 28032u); /* 16 KiB staged sr (<= 8 KiB for K=8192) */

    size_t   sr_off    = 0u;
    uint32_t sh_left   = 0u;
    float    scale_mul = inv_sh;
    if (qtype == Q4_QT_HVX_Q8_G64) {
        sr_off = (size_t)32u * K; sh_left = 0u; scale_mul = inv_sh;
    } else if (qtype == Q4_QT_HVX_W4_G64) {
        sr_off = (size_t)16u * K; sh_left = 3u; scale_mul = inv_sh * 0.125f;
    } else if (qtype == Q4_QT_HVX_W6_G64) {
        sr_off = (size_t)24u * K; sh_left = 1u; scale_mul = inv_sh * 0.5f;
    } else if (qtype == Q4_QT_HVX_W3_G64) {
        sr_off = (size_t)12u * K; sh_left = 4u; scale_mul = inv_sh * 0.0625f;
    } else { /* Q4_QT_HVX_W2_G64 */
        sr_off = (size_t)8u  * K; sh_left = 5u; scale_mul = inv_sh * 0.03125f;
    }

    const uint8_t *sr_ptr = q4_hmx_stage_sr_ddr(sr_ddr, tile, sr_off,
                                                (size_t)32u * sr_stride, tbytes, in_vtcm);
    if (ng_acc == 4u && sr_stride == 8u && g_blk0 == 0u) {
        q4_hvx_sr_transpose_32x4_u16_to_u32_v81(sr_h32, sr_ptr);
    } else if (ng_acc == 8u && sr_stride == 16u && g_blk0 == 0u) {
        q4_hvx_sr_transpose_32x8_u16_to_u32_v81(sr_h32, sr_ptr);
    } else if (ng_acc == 32u && (g_blk0 & 31u) == 0u && sr_stride == 64u) {
        q4_hvx_sr_transpose_32x32_u16_to_u32_v81(sr_h32, sr_ptr, 64u);
    } else if (ng_acc == 32u && (g_blk0 & 31u) == 0u &&
               ((size_t)(g_blk0 >> 6) * 128u + 128u <= sr_stride)) {
        const size_t   col_chunk_b = (size_t)(g_blk0 >> 6) * 128u;
        const uint32_t hi_bit      = (g_blk0 >> 5) & 1u;
        q4_hvx_sr_transpose_32x32_u16_to_u32_v81(sr_h32, sr_ptr + col_chunk_b,
                                                 (uint32_t)sr_stride | hi_bit);
    } else {
        for (uint32_t gl = 0u; gl < ng_acc; ++gl) {
            uint32_t      *dst32 = sr_h32 + (size_t)gl * 32u;
            const uint8_t *sp    = sr_ptr + (size_t)(g_blk0 + gl) * 2u;
            for (uint32_t r = 0u; r < 32u; ++r) {
                dst32[r] = (uint32_t)rd_u16_m(sp + (size_t)r * sr_stride);
            }
        }
    }

    uint32_t sm_bits;
    memcpy(&sm_bits, &scale_mul, 4u);
    q4_hvx_sr_blk_ratios_q15_v81(sr_h32, ng_acc, sm_bits, sc_f32, r_q15, tmp_f);
    memset(sum_w, 0, 128u);
    memset(l1_w,  0, 128u);

    if (qtype == Q4_QT_HVX_Q8_G64) {
        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t gl = 0u; gl < ng_acc; gl += 2u) {
            q4_hvx_t32_q8_rescale_32x128_strided_v81(
                (const int8_t *)(tile + k_blk0 + (gl << 6)), K,
                r_q15 + (size_t)gl * 32u, r_q15 + (size_t)(gl + 1u) * 32u,
                w_blk, w_blk + 2048u);
            q4_hmx_pack_wgt_32x64_s8_acc_v81(w_blk,         dst_crot_half + (size_t)gl * 2048u,        sum_w, l1_w);
            q4_hmx_pack_wgt_32x64_s8_acc_v81(w_blk + 2048u, dst_crot_half + (size_t)(gl + 1u) * 2048u, sum_w, l1_w);
        }
    } else if (qtype == Q4_QT_HVX_W4_G64) {
        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t gl0 = 0u; gl0 < ng_acc; gl0 += 4u) {
            const uint32_t c0 = k_blk0 + (gl0 << 6);
            const uint8_t *src_w4 = tile + (c0 >> 1);
            if (((K >> 1) & 127u) == 0u && ((uintptr_t)src_w4 & 127u) == 0u) {
                q4_hvx_unpack_scatter_w4_s8_32x256_v81(w_blk, src_w4, K);
            } else {
                #pragma clang loop unroll(disable) vectorize(disable)
                for (uint32_t r = 0u; r < 32u; ++r) {
                    q4_hvx_unpack_tile32_w4_u8_v81(u_tmp, tile + (size_t)r * (K >> 1) + (c0 >> 1));
                    q4_hvx_u8_to_sym_s8_v81(s_tmp, u_tmp, 15, 2u);
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        q4_copy_64b_u64(w_blk + (size_t)s * 2048u + (size_t)r * 64u, s_tmp + s * 64u);
                    }
                }
            }
            for (uint32_t s = 0u; s < 4u; ++s) {
                q4_hvx_t32_rescale_s8_32x64_v81(w_blk + (size_t)s * 2048u,
                                                r_q15 + (size_t)(gl0 + s) * 32u, sh_left);
                q4_hmx_pack_wgt_32x64_s8_acc_v81(w_blk + (size_t)s * 2048u,
                                                 dst_crot_half + (size_t)(gl0 + s) * 2048u, sum_w, l1_w);
            }
        }
    } else {
        /* W6_G64, W3_G64, W2_G64 (grp_chunk = 8; ng_acc is multiple of 8 since K % 512 == 0). */
        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t gl0 = 0u; gl0 < ng_acc; gl0 += 8u) {
            const uint32_t c0 = k_blk0 + (gl0 << 6);
            if (qtype == Q4_QT_HVX_W6_G64) {
                const uint8_t *src_lo = tile + (c0 >> 1);
                const uint8_t *src_hi = tile + (size_t)16u * K + (c0 >> 2);
                if (((K >> 2) & 127u) == 0u && (((uintptr_t)src_lo | (uintptr_t)src_hi) & 127u) == 0u) {
                    q4_hvx_unpack_scatter_w6_s8_32x512_v81(w_blk, src_lo, src_hi, K);
                } else {
                    #pragma clang loop unroll(disable) vectorize(disable)
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        q4_hvx_unpack_tile32_w6_u8_v81(u_tmp,
                            tile + (size_t)r * (K >> 1) + (c0 >> 1),
                            tile + (size_t)16u * K + (size_t)r * (K >> 2) + (c0 >> 2));
                        q4_hvx_u8_to_sym_s8_v81(s_tmp, u_tmp, 63, 4u);
                        for (uint32_t s = 0u; s < 8u; ++s) {
                            q4_copy_64b_u64(w_blk + (size_t)s * 2048u + (size_t)r * 64u, s_tmp + s * 64u);
                        }
                    }
                }
            } else if (qtype == Q4_QT_HVX_W3_G64) {
                #pragma clang loop unroll(disable) vectorize(disable)
                for (uint32_t r = 0u; r < 32u; ++r) {
                    q4_hvx_unpack_tile32_w3_u8_v81(u_tmp,
                        tile + (size_t)r * (K >> 2) + (c0 >> 2),
                        tile + (size_t)8u * K + (size_t)(r >> 1) * (K >> 2) + (c0 >> 2),
                        r & 1u);
                    q4_hvx_u8_to_sym_s8_v81(s_tmp, u_tmp, 7, 4u);
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        q4_copy_64b_u64(w_blk + (size_t)s * 2048u + (size_t)r * 64u, s_tmp + s * 64u);
                    }
                }
            } else { /* Q4_QT_HVX_W2_G64 */
                const uint8_t *src_w2 = tile + (c0 >> 2);
                if (((K >> 2) & 127u) == 0u && ((uintptr_t)src_w2 & 127u) == 0u) {
                    q4_hvx_unpack_scatter_w2_s8_32x512_v81(w_blk, src_w2, K);
                } else {
                    #pragma clang loop unroll(disable) vectorize(disable)
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        q4_hvx_unpack_tile32_w2_u8_v81(u_tmp, tile + (size_t)r * (K >> 2) + (c0 >> 2));
                        q4_hvx_u8_to_sym_s8_v81(s_tmp, u_tmp, 3, 4u);
                        for (uint32_t s = 0u; s < 8u; ++s) {
                            q4_copy_64b_u64(w_blk + (size_t)s * 2048u + (size_t)r * 64u, s_tmp + s * 64u);
                        }
                    }
                }
            }
            for (uint32_t s = 0u; s < 8u; ++s) {
                q4_hvx_t32_rescale_s8_32x64_v81(w_blk + (size_t)s * 2048u,
                                                r_q15 + (size_t)(gl0 + s) * 32u, sh_left);
                q4_hmx_pack_wgt_32x64_s8_acc_v81(w_blk + (size_t)s * 2048u,
                                                 dst_crot_half + (size_t)(gl0 + s) * 2048u, sum_w, l1_w);
            }
        }
    }

    q4_hmx_fill_i8_bias_hilo_f32sc_v81(dst_bias_half, sum_w, l1_w, dst_sc_half, sc_f32);
}

static inline void q4_hmx_epi_i8_slice(const uint16_t *out_m0, const float *sc_w_eff,
                                       const float *sx_m0, uint32_t n_m, const uint32_t *mb_arr,
                                       uint32_t n_chunks_tile, size_t out_m_stride_u16,
                                       uint32_t acc_flag, float *Y_base_n0, uint32_t y_stride,
                                       uint32_t swid, uint32_t snw) {
    const uint32_t ng_word = n_chunks_tile | (acc_flag ? 0x80000000u : 0u);
    uint32_t tot_rp = 0u;
    uint32_t rp_m[4] = { 0u, 0u, 0u, 0u };
    for (uint32_t mi = 0u; mi < n_m; mi++) {
        rp_m[mi] = (mb_arr[mi] + 1u) >> 1;
        tot_rp += rp_m[mi];
    }
    const size_t sx_m_stride = (size_t)32u * n_chunks_tile;
    #pragma clang loop unroll(disable) vectorize(disable)
    for (uint32_t idx = swid; idx < tot_rp; idx += snw) {
        uint32_t mi = 0u, rp = idx;
        while (mi + 1u < n_m && rp >= rp_m[mi]) {
            rp -= rp_m[mi];
            mi++;
        }
        uint32_t mb = mb_arr[mi];
        uint32_t ra = rp * 2u;
        uint32_t rb = ra + 1u;
        const float *sxm = sx_m0 + (size_t)mi * sx_m_stride;
        const float *sxa = sxm + (size_t)ra * n_chunks_tile;
        const float *sxb = (rb < mb) ? (sxm + (size_t)rb * n_chunks_tile) : sxa;
        float *ym = Y_base_n0 + (size_t)(mi * 32u) * y_stride;
        float *ya = ym + (size_t)ra * y_stride;
        float *yb = (rb < mb) ? (ym + (size_t)rb * y_stride) : NULL;
        q4_hmx_epilogue_rowpair_f32_v81(out_m0 + (size_t)mi * out_m_stride_u16 + (size_t)rp * 64u,
                                        sc_w_eff, sxa, sxb, ng_word, ya, yb);
    }
}

/* Arm 21a (§3.4): Persistent SINGLE-DISPATCH 3-way overlapped Mode A2 pipeline with
 * B_pairs = 2..4 super-tiling inside existing Map 5.2A VTCM (2-4x fewer HMX sync barriers!).
 *   - Hardware thread 9 (q4-hmx-q) executes all cur_bp pairs in ONE q4_session_hmx_submit!
 *   - ALL 8 HVX workers (wid=0..7, 100% HVX util!) run epi(si-1) + prep_w(si+1)!
 *   - Hardware uDMA overlaps wgt_raw(chunk+1) simultaneously; 0 scalar VTCM! */
typedef struct q4_hmx_i8_pipe_s q4_hmx_i8_pipe_t;
typedef struct {
    const q4_hmx_i8_pipe_t *p;
    uint32_t                hslot;
    uint32_t                cur_bp;
} q4_pipe_hmx_arg_t;

struct __attribute__((aligned(64))) q4_hmx_i8_pipe_s {
    q4_engine_ctx_t *ctx;
    q4_vtcm_arena_t *vtcm;
    q4_dma_ctx_t    *dma;
    const uint8_t   *src_base;
    uint8_t         *vbuf[2];
    uint8_t         *act_crot[4];   /* Up to 4 x 128 KiB = 512 KiB inside hmx_a2.act_crot[0] (K<=128!) */
    float           *sx_rows_base;  /* L1D DDR (ctx->act_d_buf -> 0 scalar VTCM!) */
    uint8_t         *wgt_crot[2];   /* hmx_a2.wgt_crot[0..1] (512 KiB each -> up to 4 pairs!) */
    uint32_t        *bias_buf[2];   /* inside hmx_a2.act_crot[1] (2 x 64 KiB -> up to 4 pairs!) */
    float           *sc_w_eff[3];   /* inside hmx_a2.act_crot[1] (3 x 32 KiB -> up to 4 pairs!) */
    uint8_t         *out_crot[2];   /* [0]=out_crot[0..1] (512 KiB), [1]=epilogue_f32 (512 KiB)! */
    float           *Y_mbase;
    const float     *hc_mix4_hn;    /* Arm 23a: non-NULL => 32-ch stream-paired fused w_up+hc_mix4! */
    size_t           tbytes;
    size_t           pair_bytes;
    size_t           wgt_pair_bytes;
    size_t           bias_pair_u32;
    size_t           sc_pair_f32;
    size_t           out_m_stride_b;
    size_t           out_pair_bytes;
    uint32_t         y_stride;
    uint32_t         k_cols;
    uint32_t         k0;
    uint32_t         ng_tile;       /* k_tile / 64 */
    uint32_t         k_chunk;       /* 64 for TILE32, 512 for FNT-i8 */
    uint32_t         n_chunks_tile; /* k_tile / k_chunk */
    uint32_t         grp_chunk;
    uint32_t         n_pairs;
    uint32_t         chunk_pairs;
    uint32_t         n_chunks;
    uint32_t         super_pairs;   /* Arm 21a (§3.4): 1..16 pairs per HMX submit! */
    uint32_t         n_m;           /* 1..4 (32..128 tok; exact 512 KiB act_crot[0] fit!) */
    uint32_t         mb[4];
    uint32_t         acc_flag;
    uint16_t         qtype;
    int              use_udma;
    int              src_in_vtcm;   /* 1 if vcur points into VTCM (use_udma or MoE VTCM!) */
    int              use_nop;
    float            inv_sh;
    int              hmx_err;
    q4_pipe_hmx_arg_t hmx_args[2];
    q4_submk_barrier_t bar;
};

static void q4_pipe_hmx_cb(void *arg) {
    const q4_pipe_hmx_arg_t *ha = (const q4_pipe_hmx_arg_t *)arg;
    const q4_hmx_i8_pipe_t *p = ha->p;
    const uint32_t hslot = ha->hslot;
    for (uint32_t bp = 0u; bp < ha->cur_bp; bp++) {
        const uint8_t  *wc = p->wgt_crot[hslot] + (size_t)bp * p->wgt_pair_bytes;
        const uint32_t *bc = p->bias_buf[hslot] + (size_t)bp * p->bias_pair_u32;
        uint8_t        *ob = p->out_crot[hslot] + (size_t)bp * p->out_pair_bytes;
        for (uint32_t mi = 0u; mi < p->n_m; mi++) {
            uint8_t *oc = ob + (size_t)mi * p->out_m_stride_b;
            if (p->k_chunk == 64u) {
                if (p->use_nop) {
                    q4_hmx_gemm_32x64_g64_dual_nop_v81(p->act_crot[mi], wc, oc, bc, p->n_chunks_tile);
                } else {
                    q4_hmx_gemm_32x64_g64_dual_v81(p->act_crot[mi], wc, oc, bc, p->n_chunks_tile);
                }
            } else {
                if (p->use_nop) {
                    q4_hmx_gemm_32xK_dual_w8a16_nop_v81(p->act_crot[mi], wc, oc, bc,
                                                        p->n_chunks_tile, p->k_chunk);
                } else {
                    q4_hmx_gemm_32xK_dual_w8a16_v81(p->act_crot[mi], wc, oc, bc,
                                                    p->n_chunks_tile, p->k_chunk);
                }
            }
        }
    }
}

static inline void q4_pipe_prep_super_slice(const q4_hmx_i8_pipe_t *p,
                                            const uint8_t *vcur, uint32_t sp0, uint32_t cur_bp,
                                            uint32_t hslot, uint32_t sc_slot,
                                            uint32_t wid, uint32_t nw) {
    const uint32_t n_tasks_pair = (p->ng_tile / p->grp_chunk) * 2u;
    const size_t tile_step = p->hc_mix4_hn ? ((size_t)64u * p->tbytes) : p->tbytes;
    if (cur_bp > 1u && n_tasks_pair < nw && (nw % n_tasks_pair) == 0u) {
        const uint32_t bp_per_wave = nw / n_tasks_pair;
        const uint32_t local_wid   = wid % n_tasks_pair;
        for (uint32_t bp = wid / n_tasks_pair; bp < cur_bp; bp += bp_per_wave) {
            const uint32_t gp = sp0 + bp;
            const uint8_t *tp = p->hc_mix4_hn
                ? (vcur + (size_t)(((gp & 1u) * 128u) + (gp >> 1)) * p->tbytes)
                : (vcur + (size_t)gp * p->pair_bytes);
            q4_pipe_prep_w_i8_slice(p->ctx, p->qtype, p->inv_sh,
                                    tp, p->tbytes, tile_step,
                                    p->src_in_vtcm, p->k_cols, p->k0, p->ng_tile, p->grp_chunk,
                                    p->wgt_crot[hslot] + (size_t)bp * p->wgt_pair_bytes,
                                    p->bias_buf[hslot] + (size_t)bp * p->bias_pair_u32,
                                    p->sc_w_eff[sc_slot] + (size_t)bp * p->sc_pair_f32,
                                    wid, local_wid, n_tasks_pair);
        }
        return;
    }
    if (cur_bp > 1u && n_tasks_pair < nw) {
        /* SM8750 (v79) nw=6 with n_tasks_pair=4: flatten cur_bp*n_tasks_pair across all nw workers! */
        const uint32_t total = cur_bp * n_tasks_pair;
        for (uint32_t t = wid; t < total; t += nw) {
            const uint32_t bp        = t / n_tasks_pair;
            const uint32_t local_wid = t - bp * n_tasks_pair;
            const uint32_t gp        = sp0 + bp;
            const uint8_t *tp = p->hc_mix4_hn
                ? (vcur + (size_t)(((gp & 1u) * 128u) + (gp >> 1)) * p->tbytes)
                : (vcur + (size_t)gp * p->pair_bytes);
            q4_pipe_prep_w_i8_slice(p->ctx, p->qtype, p->inv_sh,
                                    tp, p->tbytes, tile_step,
                                    p->src_in_vtcm, p->k_cols, p->k0, p->ng_tile, p->grp_chunk,
                                    p->wgt_crot[hslot] + (size_t)bp * p->wgt_pair_bytes,
                                    p->bias_buf[hslot] + (size_t)bp * p->bias_pair_u32,
                                    p->sc_w_eff[sc_slot] + (size_t)bp * p->sc_pair_f32,
                                    wid, local_wid, n_tasks_pair);
        }
        return;
    }
    for (uint32_t bp = 0u; bp < cur_bp; bp++) {
        const uint32_t gp = sp0 + bp;
        const uint8_t *tp = p->hc_mix4_hn
            ? (vcur + (size_t)(((gp & 1u) * 128u) + (gp >> 1)) * p->tbytes)
            : (vcur + (size_t)gp * p->pair_bytes);
        q4_pipe_prep_w_i8_slice(p->ctx, p->qtype, p->inv_sh,
                                tp, p->tbytes, tile_step,
                                p->src_in_vtcm, p->k_cols, p->k0, p->ng_tile, p->grp_chunk,
                                p->wgt_crot[hslot] + (size_t)bp * p->wgt_pair_bytes,
                                p->bias_buf[hslot] + (size_t)bp * p->bias_pair_u32,
                                p->sc_w_eff[sc_slot] + (size_t)bp * p->sc_pair_f32,
                                wid, wid, nw);
    }
}

/* Arm 23a: 32-ch VTCM/L1D-tiled fused mHC collapse directly from stream-paired HMX out_crot!
 * Pair 2*ti_off holds streams c=0,1; pair 2*ti_off+1 holds streams c=2,3.
 * Writes ONLY mixed_out[t, d0..d0+31]; ZERO bytes written to/read from ctx->buf_hc_u! */
static inline void q4_hmx_epi_hc_mix4_slice(const q4_hmx_i8_pipe_t *p,
                                            uint32_t pair_base, uint32_t cur_bp,
                                            uint32_t hslot, uint32_t sc_slot,
                                            uint32_t wid, uint32_t nw) {
    const size_t out_m_stride_u16 = p->out_m_stride_b >> 1;
    const uint32_t ng_word = p->n_chunks_tile; /* acc_flag == 0 (K=256 single k-tile) */
    uint32_t tot_rp = 0u;
    uint32_t rp_m[4] = { 0u, 0u, 0u, 0u };
    for (uint32_t mi = 0u; mi < p->n_m; mi++) {
        rp_m[mi] = (p->mb[mi] + 1u) >> 1;
        tot_rp += rp_m[mi];
    }
    const size_t sx_m_stride = (size_t)32u * p->n_chunks_tile;
    float uab[2][128] __attribute__((aligned(128))); /* 1 KiB L1D-hot [2 tok][4 streams][32 ch] */

    const uint32_t n_ti = cur_bp >> 1;
    for (uint32_t ti_off = 0u; ti_off < n_ti; ti_off++) {
        const uint32_t d0 = ((pair_base >> 1) + ti_off) << 5;
        const uint32_t bp0 = ti_off * 2u;
        const uint32_t bp1 = bp0 + 1u;
        const uint16_t *out01 = (const uint16_t *)(p->out_crot[hslot] + (size_t)bp0 * p->out_pair_bytes);
        const uint16_t *out23 = (const uint16_t *)(p->out_crot[hslot] + (size_t)bp1 * p->out_pair_bytes);
        const float    *sc01  = p->sc_w_eff[sc_slot] + (size_t)bp0 * p->sc_pair_f32;
        const float    *sc23  = p->sc_w_eff[sc_slot] + (size_t)bp1 * p->sc_pair_f32;
        #pragma clang loop unroll(disable) vectorize(disable)
        for (uint32_t idx = wid; idx < tot_rp; idx += nw) {
            uint32_t mi = 0u, rp = idx;
            while (mi + 1u < p->n_m && rp >= rp_m[mi]) {
                rp -= rp_m[mi];
                mi++;
            }
            uint32_t mb = p->mb[mi];
            uint32_t ra = rp * 2u;
            uint32_t rb = ra + 1u;
            uint32_t n_tok = (rb < mb) ? 2u : 1u;
            const float *sxm = p->sx_rows_base + (size_t)mi * sx_m_stride;
            const float *sxa = sxm + (size_t)ra * p->n_chunks_tile;
            const float *sxb = (n_tok == 2u) ? (sxm + (size_t)rb * p->n_chunks_tile) : sxa;
            const size_t off_u16 = (size_t)mi * out_m_stride_u16 + (size_t)rp * 64u;
            q4_hmx_epilogue_rowpair_f32_v81(out01 + off_u16, sc01, sxa, sxb, ng_word,
                                            &uab[0][0], (n_tok == 2u) ? &uab[1][0] : NULL);
            q4_hmx_epilogue_rowpair_f32_v81(out23 + off_u16, sc23, sxa, sxb, ng_word,
                                            &uab[0][64], (n_tok == 2u) ? &uab[1][64] : NULL);
            const uint32_t t_rel = mi * 32u + ra;
            q4_hvx_hc_mix4_tile32_batch_f32_v81(p->Y_mbase    + (size_t)t_rel * 2048u + d0,
                                                p->hc_mix4_hn + (size_t)t_rel * 8192u + d0,
                                                &uab[0][0], n_tok);
        }
    }
}

static inline void q4_pipe_epi_super_slice(const q4_hmx_i8_pipe_t *p,
                                           uint32_t pair_base, uint32_t cur_bp,
                                           uint32_t hslot, uint32_t sc_slot,
                                           uint32_t wid, uint32_t nw) {
    if (p->hc_mix4_hn) {
        q4_hmx_epi_hc_mix4_slice(p, pair_base, cur_bp, hslot, sc_slot, wid, nw);
        return;
    }
    const size_t out_m_stride_u16 = p->out_m_stride_b >> 1;
    for (uint32_t bp = 0u; bp < cur_bp; bp++) {
        q4_hmx_epi_i8_slice((const uint16_t *)(p->out_crot[hslot] + (size_t)bp * p->out_pair_bytes),
                            p->sc_w_eff[sc_slot] + (size_t)bp * p->sc_pair_f32,
                            p->sx_rows_base, p->n_m, p->mb, p->n_chunks_tile,
                            out_m_stride_u16, p->acc_flag,
                            p->Y_mbase + ((pair_base + bp) << 6), p->y_stride,
                            wid, nw);
    }
}

static void q4_pipe_i8_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_hmx_i8_pipe_t *p = (q4_hmx_i8_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;

    for (uint32_t ci = 0u; ci < p->n_chunks; ci++) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        const uint32_t p0 = ci * p->chunk_pairs;
        const uint32_t pc = (p0 + p->chunk_pairs <= p->n_pairs) ? p->chunk_pairs : (p->n_pairs - p0);
        const uint32_t cslot = ci & 1u;
        const uint8_t *vcur;
        if (p->use_udma) {
            if (wid == 0u) {
                (void)q4_dma_wait_all(p->dma);
                if (ci + 1u < p->n_chunks) {
                    uint32_t np0 = (ci + 1u) * p->chunk_pairs;
                    uint32_t npc = (np0 + p->chunk_pairs <= p->n_pairs) ? p->chunk_pairs : (p->n_pairs - np0);
                    (void)q4_dma_copy_async_1d(p->dma, cslot ^ 1u, p->vbuf[cslot ^ 1u],
                                               p->src_base + (size_t)np0 * p->pair_bytes,
                                               npc * (uint32_t)p->pair_bytes, 1);
                }
            }
            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            vcur = p->vbuf[cslot];
        } else {
            vcur = p->src_base + (size_t)p0 * p->pair_bytes;
        }

        const uint32_t n_st = (pc + p->super_pairs - 1u) / p->super_pairs;

        if (n_other == 0u) {
            for (uint32_t si = 0u; si < n_st; si++) {
                const uint32_t sp0 = si * p->super_pairs;
                const uint32_t sb  = (sp0 + p->super_pairs <= pc) ? p->super_pairs : (pc - sp0);
                q4_pipe_prep_super_slice(p, vcur, sp0, sb, 0u, 0u, 0u, 1u);
                p->hmx_args[0].cur_bp = sb;
                int hrc = q4_session_hmx_submit(p->ctx->sess, q4_pipe_hmx_cb, &p->hmx_args[0]);
                if (hrc == Q4_OK) hrc = q4_session_hmx_wait(p->ctx->sess);
                if (hrc != Q4_OK) { p->hmx_err = hrc; break; }
                q4_pipe_epi_super_slice(p, p0 + sp0, sb, 0u, 0u, 0u, 1u);
            }
            continue;
        }

        /* Prime super-tile 0 across ALL nw HVX workers into hslot=0, sc_slot=0 */
        const uint32_t sb0 = (p->super_pairs <= pc) ? p->super_pairs : pc;
        q4_pipe_prep_super_slice(p, vcur, 0u, sb0, 0u, 0u, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;

        /* 3-way overlapped super-tiled steady state:
         *   - q4-hmx-q executes all cur_bp pairs of super-tile si on hslot `cur`
         *   - ALL nw HVX workers run epi(si-1) + prep(si+1) on `nxt`! */
        for (uint32_t si = 0u; si < n_st; si++) {
            const uint32_t cur = si & 1u;
            const uint32_t nxt = cur ^ 1u;
            const uint32_t sp0 = si * p->super_pairs;
            const uint32_t sb  = (sp0 + p->super_pairs <= pc) ? p->super_pairs : (pc - sp0);
            int sub_rc = Q4_OK;
            if (wid == 0u) {
                p->hmx_args[cur].cur_bp = sb;
                sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_pipe_hmx_cb, &p->hmx_args[cur]);
            }
            if (si > 0u) {
                const uint32_t p_sp0 = (si - 1u) * p->super_pairs;
                const uint32_t p_sb  = (p_sp0 + p->super_pairs <= pc) ? p->super_pairs : (pc - p_sp0);
                q4_pipe_epi_super_slice(p, p0 + p_sp0, p_sb, nxt, (si - 1u) % 3u, wid, nw);
            }
            if (si + 1u < n_st) {
                const uint32_t n_sp0 = (si + 1u) * p->super_pairs;
                const uint32_t n_sb  = (n_sp0 + p->super_pairs <= pc) ? p->super_pairs : (pc - n_sp0);
                q4_pipe_prep_super_slice(p, vcur, n_sp0, n_sb,
                                         nxt, (si + 1u) % 3u, wid, nw);
            }
            if (wid == 0u) {
                int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
                if (wrc != Q4_OK) {
                    __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
                }
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        }

        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        /* Drain final super-tile epilogue across ALL nw workers (vcur dead afterwards!). */
        const uint32_t l_sp0 = (n_st - 1u) * p->super_pairs;
        const uint32_t l_sb  = (l_sp0 + p->super_pairs <= pc) ? p->super_pairs : (pc - l_sp0);
        q4_pipe_epi_super_slice(p, p0 + l_sp0, l_sb, (n_st - 1u) & 1u, (n_st - 1u) % 3u, wid, nw);
        if (ci + 1u < p->n_chunks) {
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        }
    }
}

/* Wave-9 Pillar 2: Multi-thread parallel act_crot packer (kills 1T pack_row stalls!). */
typedef struct {
    const uint16_t *tmp_a_rm;
    uint8_t        *act_crot;
    uint32_t        k_tile;
} q4_hmx_pack_row_job_t;

static void q4_hmx_pack_row_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hmx_pack_row_job_t *j = (const q4_hmx_pack_row_job_t *)arg;
    const uint32_t rpw = (16u + nw - 1u) / nw;
    const uint32_t rp0 = wid * rpw;
    if (rp0 >= 16u) return;
    const uint32_t rp1 = (rp0 + rpw < 16u) ? (rp0 + rpw) : 16u;
    q4_hmx_pack_row_32xK_hf_pairs_v81(
        j->tmp_a_rm + (size_t)(rp0 * 2u) * j->k_tile,
        j->act_crot + (size_t)rp0 * 128u,
        j->k_tile, rp1 - rp0);
}

static inline void q4_hmx_pack_row_32xK_parallel(q4_dsp_session_t *sess,
                                                 const uint16_t *tmp_a_rm,
                                                 uint8_t *act_crot, uint32_t k_tile) {
    if (k_tile >= 256u && q4_session_n_workers(sess) >= 2u) {
        q4_hmx_pack_row_job_t pj = { tmp_a_rm, act_crot, k_tile };
        q4_pool_dispatch(sess, q4_hmx_pack_row_worker, &pj);
    } else {
        q4_hmx_pack_row_32xK_hf_v81(tmp_a_rm, act_crot, k_tile);
    }
}

static int q4_linear_try_hmx_i8_64c_ex(q4_engine_ctx_t *ctx, uint16_t qtype, uint8_t layout_mode,
                                       uint32_t qmode, int8_t scale_exp_bias,
                                       const uint8_t *base, const uint32_t *plane_off,
                                       uint32_t k_cols, uint32_t row_start, uint32_t row_count,
                                       const float *X, uint32_t batch_k,
                                       uint32_t step_flags, float *Y, uint32_t y_stride,
                                       int act_prepacked) {
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) {
        return 0;
    }
    if (ctx->hmx_i8_verified < 0) return 0;
    if (!q4_session_hmx_available(ctx->sess)) return 0;
    const int is_fnt = (layout_mode == Q4_LAYOUT_HVX_TRELLIS32 && q4_qtype_is_fnt_i8(qtype)) ? 1 : 0;
    if (layout_mode != Q4_LAYOUT_HVX_TILE32 && !is_fnt) return 0;
    /* Mode A2 dispatch threshold: batch_k >= 16 and row_count >= 256 (0 overhead on K=1..8!). */
    const uint32_t min_bk = (step_flags & Q4_STEP_FLAG_HMX_DENSE_LOW_M) ? 4u : 16u;
    if (batch_k < min_bk || row_count < 256u || (row_start & 31u) != 0u) return 0;
    if (k_cols == 0u || k_cols > 12288u || (k_cols & 63u) != 0u) return 0;
    uint32_t grp_chunk = 0u;
    if (is_fnt) {
        if (!q4_can_trellis32_i8(qtype, layout_mode, base, k_cols, 0u, k_cols)) return 0;
        grp_chunk = 8u;
    } else {
        if (!q4_can_tile32_slice(qtype, layout_mode, base, k_cols, 0u,
                                 (k_cols > 2048u) ? 2048u : k_cols)) {
            return 0;
        }
        if (qtype == Q4_QT_HVX_Q8_G64)      grp_chunk = 1u;
        else if (qtype == Q4_QT_HVX_W4_G64) grp_chunk = 4u;
        else if (qtype == Q4_QT_HVX_W6_G64 || qtype == Q4_QT_HVX_W3_G64 ||
                 qtype == Q4_QT_HVX_W2_G64) grp_chunk = 8u;
        else return 0;
    }

    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    /* Map 5.2A requires full 8 MiB VTCM; < 8 MiB cleanly falls back to HVX! */
    if (!vtcm || !vtcm->hmx_a2.ready || !ctx->act_d_buf || !ctx->worker_dq) {
        return 0;
    }
    q4_vtcm_preload_drain(ctx);
    const uint64_t hmx_c0 = q4_read_pcycles();

    if (ctx->hmx_i8_verified == 0) {
        float se_err = 0.0f;
        uint32_t se_fmask = 0u;
        int src = q4_pipe_i8_selftest_vtcm_ex(ctx->sess, vtcm, &se_err, &se_fmask);
        if (src == Q4_OK && se_fmask == 0u) {
            ctx->hmx_i8_verified = 1;
        } else {
            ctx->hmx_i8_verified = -1;
            return 0;
        }
    }

    const uint32_t k_chunk = is_fnt ? 512u : 64u;
    const size_t   tbytes = is_fnt
                          ? ((size_t)(k_cols >> 9) * q4_trellis32_tile_bytes(qtype))
                          : q4_tile32_bytes(qtype, k_cols);
    const uint32_t n_hmx  = row_count & ~63u;
    const uint32_t n_pairs = n_hmx >> 6;
    const uint32_t t_start = row_start >> 5;
    const float    inv_sh = q4_exp2_neg(scale_exp_bias);
    const int      use_nop = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    /* Arm 28a (B2): Map 5.2A act_crot[0] = 512 KiB = 4x128 KiB and out_crot[0..1]/epi = 2x512 KiB
     * -> n_m <= 4 (K <= 128) runs in ONE pass: every >2.12 MiB dense weight is uDMA'd & unpacked 1x! */
    const uint32_t max_nm = (vtcm->hmx_a2.act_crot_bytes >= 512u * 1024u) ? 4u : 2u;

    /* Optional double-buffered srcbypass=1 VTCM uDMA across pair chunks when outside MoE! */
    q4_dma_ctx_t *dma = q4_session_dma(ctx->sess);
    const size_t pair_bytes = 2u * tbytes;
    const int base_is_ddr = q4_ptr_is_ddr(vtcm, base);
    int can_udma = (!ctx->dma_busy_moe && dma && dma->udma_enabled &&
                    vtcm->hmx_a2.wgt_raw[0] && vtcm->hmx_a2.wgt_raw[1] &&
                    base_is_ddr &&
                    n_pairs >= 1u && pair_bytes > 0u && (pair_bytes & 127u) == 0u &&
                    pair_bytes <= (size_t)vtcm->hmx_a2.wgt_raw_bytes &&
                    (uint64_t)n_pairs * (uint64_t)pair_bytes >= 512u * 1024u);
    uint32_t chunk_pairs = n_pairs;
    if (can_udma) {
        uint32_t max_p = vtcm->hmx_a2.wgt_raw_bytes / (uint32_t)pair_bytes;
        if (n_pairs <= max_p) {
            chunk_pairs = n_pairs;
        } else {
            uint32_t tgt_p = (2048u * 1024u) / (uint32_t)pair_bytes;
            if (tgt_p == 0u) tgt_p = 1u;
            chunk_pairs = (tgt_p < max_p) ? tgt_p : max_p;
            if (chunk_pairs > (n_pairs >> 1)) chunk_pairs = n_pairs >> 1;
            if (chunk_pairs == 0u) chunk_pairs = 1u;
        }
    }

    uint16_t *tmp_a_rm = (uint16_t *)vtcm->hmx_a2.epilogue_f32; /* 512 KiB VTCM (pure HVX vmemu!) */
    float    *sx_base  = ctx->act_d_buf;                         /* L1D DDR (0 scalar VTCM!) */
    const uint8_t *src_base = base + (size_t)t_start * tbytes;
    int whole_pinned_vtcm = 0;
    /* Arm 23a + v85 12 MiB VTCM: Pin full tensor in wgt_raw[0] when K >= hmx_overlap_min_k
     * (2048 on 12 MiB v85 vs 4096 on <= 8 MiB) or multi-tile m_base! */
    const uint32_t hmx_ov_k = (vtcm->hmx_overlap_min_k > 0u) ? vtcm->hmx_overlap_min_k : 4096u;
    if (can_udma && chunk_pairs == n_pairs && (k_cols >= hmx_ov_k || batch_k > max_nm * 32u)) {
        if (q4_dma_copy_async_1d(dma, 0u, vtcm->hmx_a2.wgt_raw[0], src_base,
                                 n_pairs * (uint32_t)pair_bytes, 1) == Q4_OK) {
            whole_pinned_vtcm = 1;
        }
    }

    for (uint32_t m_base = 0u; m_base < batch_k; m_base += max_nm * 32u) {
        uint32_t rem_m = batch_k - m_base;
        uint32_t cur_m = (rem_m > max_nm * 32u) ? (max_nm * 32u) : rem_m;
        uint32_t n_m = (cur_m + 31u) >> 5;
        uint32_t mb_arr[4] = { 0u, 0u, 0u, 0u };
        for (uint32_t mi = 0u; mi < n_m; mi++) {
            uint32_t left = cur_m - mi * 32u;
            mb_arr[mi] = (left > 32u) ? 32u : left;
        }

        for (uint32_t k0 = 0u; k0 < k_cols; k0 += 2048u) {
            const uint32_t k_tile        = (k_cols - k0 > 2048u) ? 2048u : (k_cols - k0);
            const uint32_t ng_tile       = k_tile >> 6;
            const uint32_t n_chunks_tile = k_tile / k_chunk;

            int use_udma = (!whole_pinned_vtcm && can_udma) ? 1 : 0;
            if (use_udma) {
                uint32_t c0_p = (chunk_pairs < n_pairs) ? chunk_pairs : n_pairs;
                if (q4_dma_copy_async_1d(dma, 0u, vtcm->hmx_a2.wgt_raw[0], src_base,
                                         c0_p * (uint32_t)pair_bytes, 1) != Q4_OK) {
                    use_udma = 0;
                }
            }

            const int skip_act_pack = (act_prepacked && m_base == 0u && k0 == 0u &&
                                       batch_k <= max_nm * 32u && k_cols <= 2048u) ? 1 : 0;
            if (!skip_act_pack) {
                for (uint32_t mi = 0u; mi < n_m; mi++) {
                    q4_hmx_act_i8_job_t aj;
                    aj.X = X; aj.tmp_a_rm = tmp_a_rm;
                    aj.sx_rows = sx_base + (size_t)mi * 32u * n_chunks_tile;
                    aj.m0 = m_base + mi * 32u; aj.mb = mb_arr[mi];
                    aj.k_cols = k_cols; aj.k0 = k0; aj.k_tile = k_tile;
                    aj.k_chunk = k_chunk;
                    q4_pool_dispatch(ctx->sess, q4_hmx_quant_act_i8_worker, &aj);
                    q4_hmx_pack_row_32xK_parallel(ctx->sess, tmp_a_rm,
                                                  vtcm->hmx_a2.act_crot[0] + (size_t)mi * 128u * 1024u,
                                                  k_tile);
                }
            }
            if (whole_pinned_vtcm && m_base == 0u && k0 == 0u) {
                (void)q4_dma_wait_all(dma);
            }

            const size_t wgt_pair_bytes = (size_t)ng_tile * 4096u;
            const size_t bias_pair_u32  = (size_t)n_chunks_tile * 128u;
            const size_t sc_pair_f32    = (size_t)n_chunks_tile * 64u;
            const size_t out_m_stride_b = (size_t)n_chunks_tile * 4096u;
            const size_t out_pair_bytes = (size_t)n_m * out_m_stride_b;
            /* Wave-8 P0-2: Dynamic B_pairs = 1..16 super-tiling clamped across ALL 4 Map 5.2A banks:
             *   wgt_crot[0/1] = 512 KiB, out_crot[0/1] = 512 KiB,
             *   bias_buf[0/1] =  64 KiB, sc_w_eff[0/1/2] = 32 KiB. */
            uint32_t max_bp_wgt  = vtcm->hmx_a2.wgt_crot_bytes / (uint32_t)wgt_pair_bytes;
            uint32_t max_bp_out  = (512u * 1024u) / (uint32_t)out_pair_bytes;
            uint32_t max_bp_bias = (64u  * 1024u) / (uint32_t)(bias_pair_u32 * 4u);
            uint32_t max_bp_sc   = (32u  * 1024u) / (uint32_t)(sc_pair_f32 * 4u);
            uint32_t super_pairs = max_bp_wgt;
            if (max_bp_out  < super_pairs) super_pairs = max_bp_out;
            if (max_bp_bias < super_pairs) super_pairs = max_bp_bias;
            if (max_bp_sc   < super_pairs) super_pairs = max_bp_sc;
            if (super_pairs > 16u) super_pairs = 16u;
            if (super_pairs == 0u) super_pairs = 1u;

            q4_hmx_i8_pipe_t pipe;
            pipe.ctx            = ctx;
            pipe.vtcm           = vtcm;
            pipe.dma            = dma;
            pipe.src_base       = whole_pinned_vtcm ? vtcm->hmx_a2.wgt_raw[0] : src_base;
            pipe.vbuf[0]        = vtcm->hmx_a2.wgt_raw[0];
            pipe.vbuf[1]        = vtcm->hmx_a2.wgt_raw[1];
            for (uint32_t mi = 0u; mi < 4u; mi++) {
                pipe.act_crot[mi] = vtcm->hmx_a2.act_crot[0] + (size_t)mi * 128u * 1024u;
            }
            pipe.sx_rows_base   = sx_base;
            pipe.wgt_crot[0]    = vtcm->hmx_a2.wgt_crot[0];
            pipe.wgt_crot[1]    = vtcm->hmx_a2.wgt_crot[1];
            pipe.bias_buf[0]    = (uint32_t *)(vtcm->hmx_a2.act_crot[1] +   0u * 1024u);
            pipe.bias_buf[1]    = (uint32_t *)(vtcm->hmx_a2.act_crot[1] +  64u * 1024u);
            pipe.sc_w_eff[0]    = (float    *)(vtcm->hmx_a2.act_crot[1] + 128u * 1024u);
            pipe.sc_w_eff[1]    = (float    *)(vtcm->hmx_a2.act_crot[1] + 160u * 1024u);
            pipe.sc_w_eff[2]    = (float    *)(vtcm->hmx_a2.act_crot[1] + 192u * 1024u);
            pipe.out_crot[0]    = vtcm->hmx_a2.out_crot[0];
            pipe.out_crot[1]    = vtcm->hmx_a2.epilogue_f32;
            pipe.Y_mbase        = Y + (size_t)m_base * y_stride;
            pipe.hc_mix4_hn     = NULL;
            pipe.tbytes         = tbytes;
            pipe.pair_bytes     = pair_bytes;
            pipe.wgt_pair_bytes = wgt_pair_bytes;
            pipe.bias_pair_u32  = bias_pair_u32;
            pipe.sc_pair_f32    = sc_pair_f32;
            pipe.out_m_stride_b = out_m_stride_b;
            pipe.out_pair_bytes = out_pair_bytes;
            pipe.y_stride       = y_stride;
            pipe.k_cols         = k_cols;
            pipe.k0             = k0;
            pipe.ng_tile        = ng_tile;
            pipe.k_chunk        = k_chunk;
            pipe.n_chunks_tile  = n_chunks_tile;
            pipe.grp_chunk      = grp_chunk;
            pipe.n_pairs        = n_pairs;
            pipe.chunk_pairs    = use_udma ? chunk_pairs : n_pairs;
            pipe.n_chunks       = use_udma ? ((n_pairs + chunk_pairs - 1u) / chunk_pairs) : 1u;
            pipe.super_pairs    = super_pairs;
            pipe.n_m            = n_m;
            for (uint32_t mi = 0u; mi < 4u; mi++) pipe.mb[mi] = mb_arr[mi];
            pipe.acc_flag       = (k0 > 0u) ? 1u : 0u;
            pipe.qtype          = qtype;
            pipe.use_udma       = use_udma;
            pipe.src_in_vtcm    = (whole_pinned_vtcm || use_udma || !base_is_ddr) ? 1 : 0;
            pipe.use_nop        = use_nop;
            pipe.inv_sh         = inv_sh;
            pipe.hmx_err        = Q4_OK;
            pipe.hmx_args[0].p  = &pipe; pipe.hmx_args[0].hslot = 0u; pipe.hmx_args[0].cur_bp = 1u;
            pipe.hmx_args[1].p  = &pipe; pipe.hmx_args[1].hslot = 1u; pipe.hmx_args[1].cur_bp = 1u;
            q4_submk_barrier_init(&pipe.bar);
            q4_pool_dispatch(ctx->sess, q4_pipe_i8_worker, &pipe);
            if (use_udma) {
                (void)q4_dma_wait_all(dma);
            }
            if (pipe.hmx_err != Q4_OK) {
                return 0; /* Clean HVX fallback on HMX lock failure! */
            }
        }
    }

    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
    if (n_hmx < row_count) {
        q4_linear_dispatch(ctx, qtype, layout_mode, qmode, scale_exp_bias,
                           base, plane_off, k_cols, 0u, k_cols,
                           row_start + n_hmx, row_count - n_hmx,
                           X, batch_k, step_flags, Y + n_hmx, y_stride, 0);
    }
    return 1;
}

static int q4_linear_try_hmx_i8_64c(q4_engine_ctx_t *ctx, uint16_t qtype, uint8_t layout_mode,
                                    uint32_t qmode, int8_t scale_exp_bias,
                                    const uint8_t *base, const uint32_t *plane_off,
                                    uint32_t k_cols, uint32_t row_start, uint32_t row_count,
                                    const float *X, uint32_t batch_k,
                                    uint32_t step_flags, float *Y, uint32_t y_stride) {
    return q4_linear_try_hmx_i8_64c_ex(ctx, qtype, layout_mode, qmode, scale_exp_bias,
                                       base, plane_off, k_cols, row_start, row_count,
                                       X, batch_k, step_flags, Y, y_stride, 0);
}

/* =========================================================================
 * Arm 23b (#468) + #749 v1.0.0: Zero-Scalar-VTCM Thread-9 Scaled-FP16 Deep-HMX Pipeline
 * for Q4_QT_BF16 (ROW_MAJOR) & Q4_QT_HVX_P12_BF16 (HVX_P12) when batch_k >= 5 (row>=512
 * for K=5..15, row>=128 for K>=16; 0 change on K<=4 and 256-row BF16 routers!).
 *   - Eliminates 16.5s V4 BF16 ple_proj + 3.1s BF16 router bottlenecks!
 *   - Dynamic per-row amax/4 FP16 scaling -> 0 overflow (max dot <= 32768),
 *     full 10-bit FP16 mantissa (> BF16 7-bit) -> cos >= 0.999999 vs FP32!
 *   - ZERO scalar VTCM reads/writes; 100% 128B HVX vmem() + Thread-9 HMX!
 * ========================================================================= */
typedef struct q4_hmx_hf_pipe_s q4_hmx_hf_pipe_t;
typedef struct {
    const q4_hmx_hf_pipe_t *p;
    uint32_t                hslot;
    uint32_t                cur_bp;
} q4_pipe_hf_hmx_arg_t;

struct __attribute__((aligned(64))) q4_hmx_hf_pipe_s {
    q4_engine_ctx_t   *ctx;
    q4_dma_ctx_t      *dma;
    const uint8_t     *base;
    const uint8_t     *src_base;      /* BF16 row_start base, or NULL for P12 */
    uint8_t           *vbuf[2];       /* hmx_a2.wgt_raw[0..1] (BF16 uDMA) */
    uint8_t           *act_crot[4];   /* Up to 4 x 128 KiB = 512 KiB inside hmx_a2.act_crot[0] (K<=128!) */
    uint16_t          *tmp_w_f16;     /* hmx_a2.act_crot[1] (256-512 KiB VTCM, HVX vmem only!) */
    uint8_t           *wgt_crot[2];   /* hmx_a2.wgt_crot[0..1] or wgt_raw[1] */
    uint8_t           *out_crot[2];   /* hmx_a2.out_crot[0..1] */
    const uint32_t    *bias_id;
    uint16_t          *tmp_o_ddr[4];  /* 4 x 4 KiB L1D DDR (in ctx->act_q8_buf!) */
    float             *sx_rows[4];    /* 4 x 32 f32 L1D DDR */
    float             *sw_rows[3];    /* 3 x (super_pairs*64) f32 L1D DDR (128B aligned!) */
    float             *Y_mbase;
    /* P12 plane pointers (valid iff is_p12 == 1) */
    const uint8_t     *p12_vlut;
    const uint8_t     *p12_sm;
    const uint8_t     *p12_ex;
    const uint32_t    *p12_rp;
    const uint32_t    *p12_ec;
    const float       *p12_ev;
    size_t             blk64_bytes;
    size_t             wgt_half_bytes;
    size_t             wgt_pair_bytes;
    size_t             out_pair_bytes;
    uint32_t           y_stride;
    uint32_t           k_cols;
    uint32_t           k0;
    uint32_t           k_tile;
    uint32_t           row_start;
    uint32_t           n_blk64;
    uint32_t           chunk_b;
    uint32_t           n_chunks;
    uint32_t           n_m;
    uint32_t           mb[4];
    uint32_t           acc_flag;
    int                is_p12;
    int                use_udma;
    int                use_nop;
    float              inv_sh;
    int                hmx_err;
    q4_pipe_hf_hmx_arg_t hmx_args[2];
    q4_submk_barrier_t   bar;
};

/* Pure-HMX Thread-9 callback: strictly 0 qurt_hvx calls, 0 HVX vector instructions! */
static void q4_pipe_hf_hmx_cb(void *arg) {
    const q4_pipe_hf_hmx_arg_t *ha = (const q4_pipe_hf_hmx_arg_t *)arg;
    const q4_hmx_hf_pipe_t *p = ha->p;
    const uint32_t hslot  = ha->hslot;
    const uint32_t cur_bp = ha->cur_bp;
    for (uint32_t bp = 0u; bp < cur_bp; bp++) {
        const uint8_t *wc0 = p->wgt_crot[hslot] + (size_t)bp * p->wgt_pair_bytes;
        const uint8_t *wc1 = wc0 + p->wgt_half_bytes;
        uint8_t       *ob  = p->out_crot[hslot] + (size_t)bp * p->out_pair_bytes;
        for (uint32_t mi = 0u; mi < p->n_m; mi++) {
            uint8_t *oc0 = ob + (size_t)mi * 4096u;
            uint8_t *oc1 = oc0 + 2048u;
            if (p->use_nop) {
                q4_hmx_gemm_32xK_hf_nop_v81(p->act_crot[mi], wc0, oc0, p->bias_id, p->k_tile);
                q4_hmx_gemm_32xK_hf_nop_v81(p->act_crot[mi], wc1, oc1, p->bias_id, p->k_tile);
            } else {
                q4_hmx_gemm_32xK_hf_v81(p->act_crot[mi], wc0, oc0, p->bias_id, p->k_tile);
                q4_hmx_gemm_32xK_hf_v81(p->act_crot[mi], wc1, oc1, p->bias_id, p->k_tile);
            }
        }
    }
}

typedef struct {
    q4_engine_ctx_t *ctx;
    const float     *X;
    uint16_t        *tmp_a_rm;
    float           *sx_out;
    uint32_t         m0;
    uint32_t         mb;
    uint32_t         k_cols;
    uint32_t         k0;
    uint32_t         k_tile;
} q4_hmx_act_hf_scaled_job_t;

static void q4_hmx_act_hf_scaled_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hmx_act_hf_scaled_job_t *j = (const q4_hmx_act_hf_scaled_job_t *)arg;
    float *l1_row = j->ctx->worker_dq + (size_t)wid * 12288u;
    int zero_ready = 0;
    for (uint32_t r = wid; r < 32u; r += nw) {
        uint16_t *dst = j->tmp_a_rm + (size_t)r * j->k_tile;
        if (r < j->mb) {
            const float *src = j->X + (size_t)(j->m0 + r) * j->k_cols + j->k0;
            if (((uintptr_t)src & 127u) != 0u) {
                memcpy(l1_row, src, (size_t)j->k_tile * sizeof(float));
                src = l1_row;
                zero_ready = 0;
            }
            j->sx_out[r] = q4_hvx_f32_row_to_f16_scaled_v81(src, dst, j->k_tile);
        } else {
            if (!zero_ready) {
                memset(l1_row, 0, (size_t)j->k_tile * sizeof(float));
                zero_ready = 1;
            }
            (void)q4_hvx_f32_row_to_f16_scaled_v81(l1_row, dst, j->k_tile);
            j->sx_out[r] = 0.0f;
        }
    }
}

static inline void q4_pipe_hf_prep_rows(const q4_hmx_hf_pipe_t *p, const uint8_t *vcur,
                                        uint32_t b0, uint32_t bi, uint32_t sc_slot,
                                        uint32_t wid, uint32_t nw) {
    float *sw = p->sw_rows[sc_slot];
    uint16_t *bf_tmp = (uint16_t *)(p->ctx->worker_dq + (size_t)wid * 12288u);
    const uint32_t g_row0 = p->row_start + (b0 + bi) * 64u;
    const uint32_t k0 = p->k0;
    const uint32_t kt = p->k_tile;
    const uint32_t kend = k0 + kt;
    const uint32_t K = p->k_cols;
    for (uint32_t n = wid; n < 64u; n += nw) {
        uint16_t *dst_f16 = p->tmp_w_f16 + (size_t)n * kt;
        if (p->is_p12) {
            const uint32_t row = g_row0 + n;
            const uint8_t *sm_r = p->p12_sm + (size_t)row * K + k0;
            const uint8_t *ex_r = p->p12_ex + (size_t)row * (K >> 1) + (k0 >> 1);
            q4_hvx_p12_to_bf16_v81(bf_tmp, sm_r, ex_r, p->p12_vlut, kt);
            const uint32_t ks = p->p12_rp[row];
            const uint32_t ke = p->p12_rp[row + 1u];
            for (uint32_t k = ks; k < ke; k++) {
                uint32_t c = p->p12_ec[k];
                if (c >= k0 && c < kend) {
                    bf_tmp[c - k0] = q4_f32_to_bf16_bits(p->p12_ev[k]);
                }
            }
            sw[n] = q4_hvx_bf16_row_to_f16_scaled_v81(bf_tmp, dst_f16, kt) * p->inv_sh;
        } else {
            const uint16_t *w_row = (const uint16_t *)(vcur + (size_t)bi * p->blk64_bytes)
                                    + (size_t)n * K + k0;
            sw[n] = q4_hvx_bf16_row_to_f16_scaled_v81(w_row, dst_f16, kt) * p->inv_sh;
        }
    }
}

static inline void q4_pipe_hf_pack_crots(const q4_hmx_hf_pipe_t *p, uint32_t hslot,
                                         uint32_t wid, uint32_t nw) {
    const uint32_t kt = p->k_tile;
    const uint32_t n_k64 = kt >> 6;
    const uint32_t n_tasks = n_k64 * 2u;
    const uint32_t row_stride_b = kt * 2u;
    void *kt_tmp = (void *)(p->ctx->worker_dq + (size_t)wid * 12288u);
    for (uint32_t task = wid; task < n_tasks; task += nw) {
        const uint32_t half   = task & 1u;
        const uint32_t kc_idx = task >> 1;
        const uint16_t *src32 = p->tmp_w_f16 + (size_t)half * 32u * kt + (size_t)kc_idx * 64u;
        uint8_t *dst_c0 = p->wgt_crot[hslot] + (size_t)half * p->wgt_half_bytes
                          + (size_t)(kc_idx * 2u) * 2048u;
        q4_hvx_pack_kt_32x64_crot_v81(src32, row_stride_b, dst_c0, dst_c0 + 2048u, kt_tmp);
    }
}

static inline void q4_pipe_hf_epi_rows(const q4_hmx_hf_pipe_t *p, uint32_t b_global,
                                       uint32_t sc_slot, uint32_t wid, uint32_t nw) {
    const float *sw = p->sw_rows[sc_slot];
    const uint32_t n0 = b_global << 6;
    uint32_t tot_rows = 0u;
    for (uint32_t mi = 0u; mi < p->n_m; mi++) tot_rows += p->mb[mi];
    for (uint32_t idx = wid; idx < tot_rows; idx += nw) {
        uint32_t mi = 0u, r = idx;
        while (mi + 1u < p->n_m && r >= p->mb[mi]) {
            r -= p->mb[mi];
            mi++;
        }
        float *dst = p->Y_mbase + (size_t)(mi * 32u + r) * p->y_stride + n0;
        const uint16_t *src = p->tmp_o_ddr[mi] + (size_t)r * 64u;
        q4_hvx_f16_unscale_64_v81(dst, src, sw, p->sx_rows[mi][r], p->acc_flag);
    }
}

static void q4_pipe_hf_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_hmx_hf_pipe_t *p = (q4_hmx_hf_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;

    for (uint32_t ci = 0u; ci < p->n_chunks; ci++) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        const uint32_t b0 = ci * p->chunk_b;
        const uint32_t bc = (b0 + p->chunk_b <= p->n_blk64) ? p->chunk_b : (p->n_blk64 - b0);
        const uint32_t cslot = ci & 1u;
        const uint8_t *vcur = NULL;
        if (p->use_udma) {
            if (wid == 0u) {
                (void)q4_dma_wait_all(p->dma);
                if (ci + 1u < p->n_chunks) {
                    uint32_t nb0 = (ci + 1u) * p->chunk_b;
                    uint32_t nbc = (nb0 + p->chunk_b <= p->n_blk64) ? p->chunk_b : (p->n_blk64 - nb0);
                    (void)q4_dma_copy_async_1d(p->dma, cslot ^ 1u, p->vbuf[cslot ^ 1u],
                                               p->src_base + (size_t)nb0 * p->blk64_bytes,
                                               nbc * (uint32_t)p->blk64_bytes, 1);
                }
            }
            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            vcur = p->vbuf[cslot];
        } else if (!p->is_p12) {
            vcur = p->src_base + (size_t)b0 * p->blk64_bytes;
        }

        if (n_other == 0u) {
            for (uint32_t si = 0u; si < bc; si++) {
                q4_pipe_hf_prep_rows(p, vcur, b0, si, 0u, 0u, 1u);
                q4_pipe_hf_pack_crots(p, 0u, 0u, 1u);
                int hrc = q4_session_hmx_submit(p->ctx->sess, q4_pipe_hf_hmx_cb, &p->hmx_args[0]);
                if (hrc == Q4_OK) hrc = q4_session_hmx_wait(p->ctx->sess);
                if (hrc != Q4_OK) { p->hmx_err = hrc; break; }
                for (uint32_t mi = 0u; mi < p->n_m; mi++) {
                    q4_hmx_unpack_out_32x64_hf_v81(p->out_crot[0] + (size_t)mi * 4096u,
                                                   p->tmp_o_ddr[mi], 64u);
                }
                q4_pipe_hf_epi_rows(p, b0 + si, 0u, 0u, 1u);
            }
            continue;
        }

        /* Prime block 0 -> hslot=0, sc_slot=0 */
        q4_pipe_hf_prep_rows(p, vcur, b0, 0u, 0u, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        q4_pipe_hf_pack_crots(p, 0u, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;

        for (uint32_t si = 0u; si < bc; si++) {
            const uint32_t cur = si & 1u;
            const uint32_t nxt = cur ^ 1u;
            int sub_rc = Q4_OK;
            if (wid == 0u) {
                sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_pipe_hf_hmx_cb, &p->hmx_args[cur]);
                if (si > 0u) {
                    for (uint32_t mi = 0u; mi < p->n_m; mi++) {
                        q4_hmx_unpack_out_32x64_hf_v81(p->out_crot[nxt] + (size_t)mi * 4096u,
                                                       p->tmp_o_ddr[mi], 64u);
                    }
                }
            }
            if (si + 1u < bc) {
                q4_pipe_hf_prep_rows(p, vcur, b0, si + 1u, (si + 1u) % 3u, wid, nw);
            }
            if (si > 0u || si + 1u < bc) {
                if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            }
            if (si > 0u) {
                q4_pipe_hf_epi_rows(p, b0 + si - 1u, (si - 1u) % 3u, wid, nw);
            }
            if (si + 1u < bc) {
                q4_pipe_hf_pack_crots(p, nxt, wid, nw);
            }
            if (wid == 0u) {
                int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
                if (wrc != Q4_OK) {
                    __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
                }
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        }
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        /* Drain final block bc - 1 */
        const uint32_t last_slot = (bc - 1u) & 1u;
        const uint32_t last_sc   = (bc - 1u) % 3u;
        if (wid == 0u) {
            for (uint32_t mi = 0u; mi < p->n_m; mi++) {
                q4_hmx_unpack_out_32x64_hf_v81(p->out_crot[last_slot] + (size_t)mi * 4096u,
                                               p->tmp_o_ddr[mi], 64u);
            }
        }
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        q4_pipe_hf_epi_rows(p, b0 + bc - 1u, last_sc, wid, nw);
        if (ci + 1u < p->n_chunks) {
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        }
    }
}

static __attribute__((noinline)) int q4_linear_try_hmx_bf16_p12_ex(
    q4_engine_ctx_t *ctx, uint16_t qtype, uint8_t layout_mode,
    uint32_t qmode, int8_t scale_exp_bias,
    const uint8_t *base, const uint32_t *plane_off,
    uint32_t k_cols, uint32_t row_start, uint32_t row_count,
    const float *X, uint32_t batch_k,
    uint32_t step_flags, float *Y, uint32_t y_stride,
    int act_prepacked) {
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) {
        return 0;
    }
    if (!q4_session_hmx_available(ctx->sess)) return 0;
    const int is_bf16 = (qtype == Q4_QT_BF16 && layout_mode == Q4_LAYOUT_ROW_MAJOR) ? 1 : 0;
    const int is_p12  = (qtype == Q4_QT_HVX_P12_BF16 && layout_mode == Q4_LAYOUT_HVX_P12) ? 1 : 0;
    if (!is_bf16 && !is_p12) return 0;
    /* #749 + #963 §2.3 + Wave 3C-2 (D4): Scaled-FP16 Deep-HMX unpacks P12/BF16 weights ONCE
     * (~2.1x-2.8x faster than k1 HVX at B>=5), now covering 256x2048 MoE routers at B=5..15 too! */
    const uint32_t min_rows = (batch_k >= 16u) ? 128u : 256u;
    if (batch_k < 5u || row_count < min_rows || k_cols == 0u || k_cols > 12288u || (k_cols & 63u) != 0u) {
        return 0;
    }
    if (((uintptr_t)base & 127u) != 0u) return 0;

    q4_p12_mat_hdr_t ph;
    memset(&ph, 0, sizeof(ph));
    if (is_p12) {
        if ((k_cols & 255u) != 0u) return 0;
        memcpy(&ph, base, sizeof(ph));
        if (ph.magic != Q4_P12_MAT_MAGIC || (ph.flags & Q4_P12_FLAG_EX_SPLIT256) == 0u ||
            row_start + row_count > ph.n_rows || ph.k_cols != k_cols) {
            return 0;
        }
    }

    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->hmx_a2.ready || !vtcm->hmx_bias_id ||
        !ctx->worker_dq || !ctx->act_q8_buf) {
        return 0;
    }
    const uint64_t hmx_c0 = q4_read_pcycles();

    const uint32_t n_hmx   = row_count & ~63u;
    const uint32_t n_blk64 = n_hmx >> 6;
    const float    inv_sh  = q4_exp2_neg(scale_exp_bias);
    const int      use_nop = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    const size_t   blk64_bytes = is_bf16 ? ((size_t)64u * k_cols * 2u) : 0u;
    const uint8_t *src_base    = is_bf16 ? (base + (size_t)row_start * k_cols * 2u) : NULL;

    /* Carve 128B-aligned L1D DDR scratch (17,664 B <= 98,304 B act_q8_buf; 0 scalar VTCM!) */
    uint8_t *l1_base = (uint8_t *)ctx->act_q8_buf;
    uint16_t *tmp_o_ddr[4] = {
        (uint16_t *)(l1_base +     0u), (uint16_t *)(l1_base +  4096u),
        (uint16_t *)(l1_base +  8192u), (uint16_t *)(l1_base + 12288u)
    };
    float    *sx_rows[4]   = {
        (float    *)(l1_base + 16384u), (float    *)(l1_base + 16512u),
        (float    *)(l1_base + 16640u), (float    *)(l1_base + 16768u)
    };
    float    *sw_rows[3]   = {
        (float    *)(l1_base + 16896u), (float    *)(l1_base + 17152u),
        (float    *)(l1_base + 17408u)
    };
    const uint32_t max_nm = (vtcm->hmx_a2.act_crot_bytes >= 512u * 1024u) ? 4u : 2u;

    q4_dma_ctx_t *dma = q4_session_dma(ctx->sess);
    const int base_is_ddr = q4_ptr_is_ddr(vtcm, base);
    int can_udma = (is_bf16 && !ctx->dma_busy_moe && dma && dma->udma_enabled &&
                    vtcm->hmx_a2.wgt_raw[0] && vtcm->hmx_a2.wgt_raw[1] &&
                    base_is_ddr && blk64_bytes > 0u && (blk64_bytes & 127u) == 0u &&
                    blk64_bytes <= (size_t)vtcm->hmx_a2.wgt_raw_bytes &&
                    (uint64_t)n_blk64 * (uint64_t)blk64_bytes >= 512u * 1024u);
    uint32_t chunk_b = n_blk64;
    if (can_udma) {
        uint32_t max_b = vtcm->hmx_a2.wgt_raw_bytes / (uint32_t)blk64_bytes;
        if (n_blk64 <= max_b) {
            chunk_b = n_blk64;
        } else {
            uint32_t tgt_b = (2048u * 1024u) / (uint32_t)blk64_bytes;
            if (tgt_b == 0u) tgt_b = 1u;
            chunk_b = (tgt_b < max_b) ? tgt_b : max_b;
            if (chunk_b > (n_blk64 >> 1)) chunk_b = n_blk64 >> 1;
            if (chunk_b == 0u) chunk_b = 1u;
        }
    }

    /* Wave 3C-2 (D4): Whole-pin VTCM uDMA for BF16 AND P12_BF16 (HVX vlut+sm+ex in VTCM;
     * scalar CSR rowptr/ecol/ev remain in DDR -> 0 NG-HW-VTCM-SCALAR!), consuming vtcm_preload! */
    int whole_pinned = 0;
    if (is_p12 && !ctx->dma_busy_moe && dma && dma->udma_enabled &&
        vtcm->hmx_a2.wgt_raw[0] && base_is_ddr &&
        ph.sm_off >= 384u && (ph.sm_off & 127u) == 0u && (ph.ex_off & 127u) == 0u &&
        ph.ex_off >= ph.sm_off + (size_t)ph.n_rows * k_cols) {
        const size_t p12_vec_b = ((size_t)ph.ex_off + (size_t)ph.n_rows * (k_cols >> 1) + 127u) & ~(size_t)127u;
        if (p12_vec_b <= ph.total_bytes && p12_vec_b >= 512u * 1024u &&
            p12_vec_b <= (size_t)vtcm->hmx_a2.wgt_raw_bytes) {
            if (ctx->vtcm_preload.inflight &&
                ctx->vtcm_preload.src_ptr == (const void *)base &&
                ctx->vtcm_preload.src_va64 == 0ULL &&
                ctx->vtcm_preload.vslot_idx == 0u &&
                ctx->vtcm_preload.bytes >= (uint32_t)p12_vec_b &&
                vtcm->moe.expert_buf[0] == vtcm->hmx_a2.wgt_raw[0]) {
                ctx->vtcm_preload.inflight = 0u;
                whole_pinned = 1;
            } else {
                q4_vtcm_preload_drain(ctx);
                if (q4_dma_copy_async_1d(dma, 0u, vtcm->hmx_a2.wgt_raw[0], base,
                                         (uint32_t)p12_vec_b, 1) == Q4_OK) {
                    whole_pinned = 1;
                }
            }
        } else {
            q4_vtcm_preload_drain(ctx);
        }
    } else if (can_udma && chunk_b == n_blk64) {
        const uint32_t tot_b = n_blk64 * (uint32_t)blk64_bytes;
        if (ctx->vtcm_preload.inflight &&
            ctx->vtcm_preload.src_ptr == (const void *)src_base &&
            ctx->vtcm_preload.src_va64 == 0ULL &&
            ctx->vtcm_preload.vslot_idx == 0u &&
            ctx->vtcm_preload.bytes >= tot_b &&
            vtcm->moe.expert_buf[0] == vtcm->hmx_a2.wgt_raw[0]) {
            ctx->vtcm_preload.inflight = 0u;
            whole_pinned = 1;
        } else {
            q4_vtcm_preload_drain(ctx);
            if (q4_dma_copy_async_1d(dma, 0u, vtcm->hmx_a2.wgt_raw[0], src_base,
                                     tot_b, 1) == Q4_OK) {
                whole_pinned = 1;
            }
        }
    } else {
        q4_vtcm_preload_drain(ctx);
    }

    uint16_t *tmp_a_rm = (uint16_t *)vtcm->hmx_a2.epilogue_f32; /* 512 KiB VTCM (HVX vmem only!) */
    for (uint32_t m_base = 0u; m_base < batch_k; m_base += max_nm * 32u) {
        uint32_t rem_m = batch_k - m_base;
        uint32_t cur_m = (rem_m > max_nm * 32u) ? (max_nm * 32u) : rem_m;
        uint32_t n_m   = (cur_m + 31u) >> 5;
        uint32_t mb[4] = { 0u, 0u, 0u, 0u };
        for (uint32_t mi = 0u; mi < n_m; mi++) {
            uint32_t left = cur_m - mi * 32u;
            mb[mi] = (left > 32u) ? 32u : left;
        }

        for (uint32_t k0 = 0u; k0 < k_cols; k0 += 2048u) {
            const uint32_t k_tile = (k_cols - k0 > 2048u) ? 2048u : (k_cols - k0);
            int use_udma = (!whole_pinned && can_udma) ? 1 : 0;
            if (use_udma) {
                uint32_t c0_b = (chunk_b < n_blk64) ? chunk_b : n_blk64;
                if (q4_dma_copy_async_1d(dma, 0u, vtcm->hmx_a2.wgt_raw[0], src_base,
                                         c0_b * (uint32_t)blk64_bytes, 1) != Q4_OK) {
                    use_udma = 0;
                }
            }

            const int skip_act_pack = (act_prepacked && m_base == 0u && k0 == 0u &&
                                       batch_k <= max_nm * 32u && k_cols <= 2048u) ? 1 : 0;
            if (!skip_act_pack) {
                for (uint32_t mi = 0u; mi < n_m; mi++) {
                    q4_hmx_act_hf_scaled_job_t aj;
                    aj.ctx      = ctx;
                    aj.X        = X;
                    aj.tmp_a_rm = tmp_a_rm;
                    aj.sx_out   = sx_rows[mi];
                    aj.m0       = m_base + mi * 32u;
                    aj.mb       = mb[mi];
                    aj.k_cols   = k_cols;
                    aj.k0       = k0;
                    aj.k_tile   = k_tile;
                    q4_pool_dispatch(ctx->sess, q4_hmx_act_hf_scaled_worker, &aj);
                    q4_hmx_pack_row_32xK_parallel(ctx->sess, tmp_a_rm,
                                                  vtcm->hmx_a2.act_crot[0] + (size_t)mi * 128u * 1024u,
                                                  k_tile);
                }
            }
            if (whole_pinned && m_base == 0u && k0 == 0u) {
                (void)q4_dma_wait_all(dma);
            }

            q4_hmx_hf_pipe_t pipe;
            memset(&pipe, 0, sizeof(pipe));
            pipe.ctx            = ctx;
            pipe.dma            = dma;
            pipe.base           = base;
            pipe.src_base       = whole_pinned ? vtcm->hmx_a2.wgt_raw[0] : src_base;
            pipe.vbuf[0]        = vtcm->hmx_a2.wgt_raw[0];
            pipe.vbuf[1]        = vtcm->hmx_a2.wgt_raw[1];
            for (uint32_t mi = 0u; mi < 4u; mi++) {
                pipe.act_crot[mi]  = vtcm->hmx_a2.act_crot[0] + (size_t)mi * 128u * 1024u;
                pipe.tmp_o_ddr[mi] = tmp_o_ddr[mi];
                pipe.sx_rows[mi]   = sx_rows[mi];
                pipe.mb[mi]        = mb[mi];
            }
            pipe.tmp_w_f16      = (uint16_t *)vtcm->hmx_a2.act_crot[1];
            pipe.wgt_crot[0]    = vtcm->hmx_a2.wgt_crot[0];
            pipe.wgt_crot[1]    = vtcm->hmx_a2.wgt_crot[1];
            pipe.out_crot[0]    = vtcm->hmx_a2.out_crot[0];
            pipe.out_crot[1]    = vtcm->hmx_a2.out_crot[1];
            pipe.bias_id        = vtcm->hmx_bias_id;
            pipe.sw_rows[0]     = sw_rows[0];
            pipe.sw_rows[1]     = sw_rows[1];
            pipe.sw_rows[2]     = sw_rows[2];
            pipe.Y_mbase        = Y + (size_t)m_base * y_stride;
            if (is_p12) {
                const uint8_t *p12_vbase = whole_pinned ? vtcm->hmx_a2.wgt_raw[0] : base;
                pipe.p12_vlut = p12_vbase + 128u;
                pipe.p12_sm   = p12_vbase + ph.sm_off;
                pipe.p12_ex   = p12_vbase + ph.ex_off;
                /* Sparse CSR outlier tables stay in L1D-cached DDR (0 scalar VTCM reads!). */
                pipe.p12_rp   = (const uint32_t *)(base + ph.rowptr_off);
                pipe.p12_ec   = (const uint32_t *)(base + ph.ecol_off);
                pipe.p12_ev   = (const float    *)(base + ph.ev_off);
            }
            pipe.blk64_bytes    = blk64_bytes;
            pipe.wgt_half_bytes = (size_t)k_tile * 64u;
            pipe.wgt_pair_bytes = (size_t)k_tile * 128u;
            pipe.out_pair_bytes = (size_t)n_m * 4096u;
            pipe.y_stride       = y_stride;
            pipe.k_cols         = k_cols;
            pipe.k0             = k0;
            pipe.k_tile         = k_tile;
            pipe.row_start      = row_start;
            pipe.n_blk64        = n_blk64;
            pipe.chunk_b        = use_udma ? chunk_b : n_blk64;
            pipe.n_chunks       = use_udma ? ((n_blk64 + chunk_b - 1u) / chunk_b) : 1u;
            pipe.n_m            = n_m;
            pipe.acc_flag       = (k0 > 0u) ? 1u : 0u;
            pipe.is_p12         = is_p12;
            pipe.use_udma       = use_udma;
            pipe.use_nop        = use_nop;
            pipe.inv_sh         = inv_sh;
            pipe.hmx_err        = Q4_OK;
            pipe.hmx_args[0].p  = &pipe; pipe.hmx_args[0].hslot = 0u; pipe.hmx_args[0].cur_bp = 1u;
            pipe.hmx_args[1].p  = &pipe; pipe.hmx_args[1].hslot = 1u; pipe.hmx_args[1].cur_bp = 1u;
            q4_submk_barrier_init(&pipe.bar);
            q4_pool_dispatch(ctx->sess, q4_pipe_hf_worker, &pipe);
            if (use_udma) {
                (void)q4_dma_wait_all(dma);
            }
            if (pipe.hmx_err != Q4_OK) {
                return 0;
            }
        }
    }

    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
    if (n_hmx < row_count) {
        q4_linear_dispatch(ctx, qtype, layout_mode, qmode, scale_exp_bias,
                           base, plane_off, k_cols, 0u, k_cols,
                           row_start + n_hmx, row_count - n_hmx,
                           X, batch_k, step_flags, Y + n_hmx, y_stride, 0);
    }
    return 1;
}

static int q4_linear_try_hmx_bf16_p12(
    q4_engine_ctx_t *ctx, uint16_t qtype, uint8_t layout_mode,
    uint32_t qmode, int8_t scale_exp_bias,
    const uint8_t *base, const uint32_t *plane_off,
    uint32_t k_cols, uint32_t row_start, uint32_t row_count,
    const float *X, uint32_t batch_k,
    uint32_t step_flags, float *Y, uint32_t y_stride) {
    return q4_linear_try_hmx_bf16_p12_ex(ctx, qtype, layout_mode, qmode, scale_exp_bias,
                                         base, plane_off, k_cols, row_start, row_count,
                                         X, batch_k, step_flags, Y, y_stride, 0);
}

typedef struct {
    const float *X;
    uint16_t    *tmp_a_rm;
    uint32_t     m0;
    uint32_t     mb;
    uint32_t     k_cols;
    uint32_t     k0;
    uint32_t     k_tile;
} q4_hmx_act_f16_job_t;

static void q4_hmx_act_f16_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_hmx_act_f16_job_t *j = (const q4_hmx_act_f16_job_t *)arg;
    for (uint32_t r = wid; r < 32u; r += nw) {
        uint16_t *dst = j->tmp_a_rm + (size_t)r * j->k_tile;
        if (r < j->mb) {
            const float *src = j->X + (size_t)(j->m0 + r) * j->k_cols + j->k0;
            for (uint32_t c = 0u; c < j->k_tile; c++) dst[c] = q4_clamp_f32_to_f16(src[c]);
        } else {
            memset(dst, 0, (size_t)j->k_tile * 2u);
        }
    }
}

/* Stage 2: Deep-HMX FP16 GEMM (K <= 1024 chained, 26.97 TFLOPS on SM8850!)
 * Computes Y[batch_k, row_count] = X[batch_k, K] @ W[row_start..+row_count, K]^T
 * for K % 64 == 0 (K <= 12288 via 4096-col K-tiling!) and batch_k >= 8 when HMX lock
 * succeeds. Uses strictly disjoint Mode-A VTCM slots + optional double-buffered uDMA. */
static int q4_linear_try_hmx_fp16(q4_engine_ctx_t *ctx, uint16_t qtype, uint8_t layout_mode,
                                  uint32_t qmode, int8_t scale_exp_bias,
                                  const uint8_t *base, const uint32_t *plane_off,
                                  uint32_t k_cols, uint32_t row_start, uint32_t row_count,
                                  const float *X, uint32_t batch_k,
                                  uint32_t step_flags, float *Y, uint32_t y_stride) {
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) {
        return 0;
    }
    /* Arm 6 (fixes #203 seq10 BF16 router 9.3x regression & top-8 flip cos=0.98734!):
     * Never route tiny <=256-row BF16 router through FP16 HMX; keep exact qf32 HVX! */
    if (batch_k < 24u || (k_cols & 63u) != 0u || k_cols == 0u || k_cols > 12288u) return 0;
    if (row_count < 512u) return 0;

    if (layout_mode != Q4_LAYOUT_HVX_TILE32 &&
        qtype != Q4_QT_F32 && qtype != Q4_QT_F16 && qtype != Q4_QT_BF16) {
        return 0;
    }

    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->moe.hmx_act || !vtcm->moe.hmx_wgt || !vtcm->moe.hmx_out ||
        !vtcm->moe.x_moe || !vtcm->moe.y_moe) {
        return 0;
    }
    const uint32_t max_k_tile = (k_cols > 4096u) ? 4096u : k_cols;
    if ((size_t)32u * max_k_tile * 2u > 256u * 1024u)          return 0; /* hmx_act = 256 KiB */
    if ((size_t)max_k_tile * 64u * 2u > 512u * 1024u)          return 0; /* hmx_wgt = 512 KiB */
    if ((size_t)32u * max_k_tile * 2u > vtcm->moe.x_moe_bytes) return 0; /* tmp_a_rm = 512 KiB */
    if ((size_t)max_k_tile * 64u * 2u > vtcm->moe.y_moe_bytes) return 0; /* tmp_w_rm = 512 KiB */

    q4_vtcm_preload_drain(ctx);
    if (q4_session_lock_hmx(ctx->sess) != Q4_OK) return 0;
    const uint64_t hmx_c0 = q4_read_pcycles();

    uint8_t  *act_croton = vtcm->moe.hmx_act;
    uint8_t  *wgt_croton = vtcm->moe.hmx_wgt;
    uint8_t  *out_croton = vtcm->moe.hmx_out;
    uint16_t *tmp_a_rm   = (uint16_t *)vtcm->moe.x_moe;           /* disjoint 512 KiB */
    uint16_t *tmp_w_rm   = (uint16_t *)vtcm->moe.y_moe;           /* disjoint 512 KiB */
    uint16_t *tmp_o_rm   = (uint16_t *)(vtcm->moe.hmx_out + 8192u);
    const int use_nop    = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    const uint32_t n_hmx = row_count & ~63u;
    const uint32_t n_blk64 = n_hmx >> 6;

    /* Optional double-buffered srcbypass=1 VTCM uDMA for uncompressed or TILE32 DDR weights */
    q4_dma_ctx_t *dma = q4_session_dma(ctx->sess);
    size_t blk64_bytes = 0u;
    size_t src_off0 = 0u;
    if (layout_mode == Q4_LAYOUT_HVX_TILE32 && (row_start & 31u) == 0u) {
        size_t tb = q4_tile32_bytes(qtype, k_cols);
        blk64_bytes = 2u * tb;
        src_off0 = (size_t)(row_start >> 5) * tb;
    } else if (layout_mode == Q4_LAYOUT_ROW_MAJOR &&
               (qtype == Q4_QT_F32 || qtype == Q4_QT_F16 || qtype == Q4_QT_BF16)) {
        size_t rb = (size_t)k_cols * ((qtype == Q4_QT_F32) ? 4u : 2u);
        blk64_bytes = 64u * rb;
        src_off0 = (size_t)row_start * rb;
    }
    int use_udma = (!ctx->dma_busy_moe && dma && dma->udma_enabled &&
                    vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1] &&
                    q4_ptr_is_ddr(vtcm, base) &&
                    n_blk64 >= 2u && blk64_bytes > 0u && (blk64_bytes & 127u) == 0u &&
                    blk64_bytes <= (size_t)vtcm->moe.expert_buf_bytes &&
                    (uint64_t)n_blk64 * (uint64_t)blk64_bytes >= 256u * 1024u);
    uint32_t chunk_b = n_blk64;
    if (use_udma) {
        uint32_t max_b = vtcm->moe.expert_buf_bytes / (uint32_t)blk64_bytes;
        uint32_t tgt_b = (1024u * 1024u) / (uint32_t)blk64_bytes;
        if (tgt_b == 0u) tgt_b = 1u;
        chunk_b = (tgt_b < max_b) ? tgt_b : max_b;
        if (chunk_b > (n_blk64 >> 1)) chunk_b = n_blk64 >> 1;
        if (chunk_b == 0u) chunk_b = 1u;
    }

    for (uint32_t m0 = 0u; m0 < batch_k; m0 += 32u) {
        uint32_t mb = (batch_k - m0 > 32u) ? 32u : (batch_k - m0);
        for (uint32_t k0 = 0u; k0 < k_cols; k0 += 4096u) {
            uint32_t k_tile = (k_cols - k0 > 4096u) ? 4096u : (k_cols - k0);
            const uint32_t wgt_half_bytes = k_tile * 64u; /* k_tile * 32 * 2 bytes */

            q4_hmx_act_f16_job_t aj = { X, tmp_a_rm, m0, mb, k_cols, k0, k_tile };
            q4_pool_dispatch(ctx->sess, q4_hmx_act_f16_worker, &aj);
            q4_hmx_pack_row_32xK_hf_v81(tmp_a_rm, act_croton, k_tile);

            if (use_udma) {
                const uint8_t *src_base = base + src_off0;
                const uint32_t n_chunks = (n_blk64 + chunk_b - 1u) / chunk_b;
                uint32_t c0_b = (chunk_b < n_blk64) ? chunk_b : n_blk64;
                if (q4_dma_copy_async_1d(dma, 0u, vtcm->moe.expert_buf[0], src_base,
                                         c0_b * (uint32_t)blk64_bytes, 1) != Q4_OK) {
                    use_udma = 0;
                } else {
                    for (uint32_t ci = 0u; ci < n_chunks; ci++) {
                        uint32_t slot = ci & 1u;
                        uint32_t b0   = ci * chunk_b;
                        uint32_t bc   = (b0 + chunk_b <= n_blk64) ? chunk_b : (n_blk64 - b0);
                        (void)q4_dma_wait_all(dma);
                        if (ci + 1u < n_chunks) {
                            uint32_t nb0 = (ci + 1u) * chunk_b;
                            uint32_t nbc = (nb0 + chunk_b <= n_blk64) ? chunk_b : (n_blk64 - nb0);
                            (void)q4_dma_copy_async_1d(dma, slot ^ 1u, vtcm->moe.expert_buf[slot ^ 1u],
                                                       src_base + (size_t)nb0 * blk64_bytes,
                                                       nbc * (uint32_t)blk64_bytes, 1);
                        }
                        const uint8_t *vcur = vtcm->moe.expert_buf[slot];
                        for (uint32_t bi = 0u; bi < bc; bi++) {
                            uint32_t n0 = (b0 + bi) << 6;
                            q4_hmx_prep_w_job_t wj;
                            wj.ctx = ctx; wj.qtype = qtype; wj.layout_mode = layout_mode;
                            wj.qmode = qmode; wj.scale_exp_bias = scale_exp_bias;
                            wj.base = vcur + (size_t)bi * blk64_bytes;
                            wj.plane_off = plane_off; wj.k_cols = k_cols;
                            wj.k0 = k0; wj.k_tile = k_tile; wj.row0 = 0u; wj.tmp_w_rm = tmp_w_rm;
                            q4_pool_dispatch(ctx->sess, q4_hmx_prep_w_worker, &wj);
                            q4_hmx_pack_col_Kx64_hf_v81(tmp_w_rm, wgt_croton, k_tile, 64u);
                            q4_hmx_syncht();
                            if (use_nop) {
                                q4_hmx_gemm_32xK_hf_nop_v81(act_croton, wgt_croton,
                                                            out_croton, vtcm->hmx_bias_id, k_tile);
                                q4_hmx_gemm_32xK_hf_nop_v81(act_croton, wgt_croton + wgt_half_bytes,
                                                            out_croton + 2048u, vtcm->hmx_bias_id, k_tile);
                            } else {
                                q4_hmx_gemm_32xK_hf_v81(act_croton, wgt_croton,
                                                        out_croton, vtcm->hmx_bias_id, k_tile);
                                q4_hmx_gemm_32xK_hf_v81(act_croton, wgt_croton + wgt_half_bytes,
                                                        out_croton + 2048u, vtcm->hmx_bias_id, k_tile);
                            }
                            q4_hmx_syncht();
                            q4_hmx_unpack_out_32x64_hf_v81(out_croton, tmp_o_rm, 64u);
                            for (uint32_t r = 0u; r < mb; r++) {
                                float *yr = Y + (size_t)(m0 + r) * y_stride + n0;
                                const uint16_t *orow = tmp_o_rm + (size_t)r * 64u;
                                if (k0 == 0u) {
                                    for (uint32_t j = 0u; j < 64u; j++) yr[j] = q4_f16_to_f32_bits(orow[j]);
                                } else {
                                    for (uint32_t j = 0u; j < 64u; j++) yr[j] += q4_f16_to_f32_bits(orow[j]);
                                }
                            }
                        }
                    }
                    continue;
                }
            }

            for (uint32_t n0 = 0u; n0 < n_hmx; n0 += 64u) {
                /* 8-thread HVX dequant + transpose [k_tile, 64] FP16 -> HMX col crotons */
                q4_hmx_prep_w_job_t wj;
                wj.ctx            = ctx;
                wj.qtype          = qtype;
                wj.layout_mode    = layout_mode;
                wj.qmode          = qmode;
                wj.scale_exp_bias = scale_exp_bias;
                wj.base           = base;
                wj.plane_off      = plane_off;
                wj.k_cols         = k_cols;
                wj.k0             = k0;
                wj.k_tile         = k_tile;
                wj.row0           = row_start + n0;
                wj.tmp_w_rm       = tmp_w_rm;
                q4_pool_dispatch(ctx->sess, q4_hmx_prep_w_worker, &wj);
                q4_hmx_pack_col_Kx64_hf_v81(tmp_w_rm, wgt_croton, k_tile, 64u);
                q4_hmx_syncht();

                /* Two K<=1024-chained Deep-HMX [32xk_tile]*[k_tilex32] -> [32x32] crotons */
                if (use_nop) {
                    q4_hmx_gemm_32xK_hf_nop_v81(act_croton, wgt_croton,
                                                out_croton, vtcm->hmx_bias_id, k_tile);
                    q4_hmx_gemm_32xK_hf_nop_v81(act_croton, wgt_croton + wgt_half_bytes,
                                                out_croton + 2048u, vtcm->hmx_bias_id, k_tile);
                } else {
                    q4_hmx_gemm_32xK_hf_v81(act_croton, wgt_croton,
                                            out_croton, vtcm->hmx_bias_id, k_tile);
                    q4_hmx_gemm_32xK_hf_v81(act_croton, wgt_croton + wgt_half_bytes,
                                            out_croton + 2048u, vtcm->hmx_bias_id, k_tile);
                }
                q4_hmx_syncht();
                /* Single-instruction vdeal(-2) unpack [32, 64] FP16 */
                q4_hmx_unpack_out_32x64_hf_v81(out_croton, tmp_o_rm, 64u);
                for (uint32_t r = 0u; r < mb; r++) {
                    float *yr = Y + (size_t)(m0 + r) * y_stride + n0;
                    const uint16_t *orow = tmp_o_rm + (size_t)r * 64u;
                    if (k0 == 0u) {
                        for (uint32_t j = 0u; j < 64u; j++) yr[j] = q4_f16_to_f32_bits(orow[j]);
                    } else {
                        for (uint32_t j = 0u; j < 64u; j++) yr[j] += q4_f16_to_f32_bits(orow[j]);
                    }
                }
            }
        }
    }

    q4_session_unlock_hmx(ctx->sess);
    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;

    /* Vectorized HVX tail rows when row_count % 64 != 0 (e.g. hc_down_inject=260 -> 4 rows). */
    if (n_hmx < row_count) {
        q4_linear_dispatch(ctx, qtype, layout_mode, qmode, scale_exp_bias,
                           base, plane_off, k_cols, 0u, k_cols,
                           row_start + n_hmx, row_count - n_hmx,
                           X, batch_k, step_flags, Y + n_hmx, y_stride, 0);
    }
    return 1;
}

/* Arm 23a: 32-ch VTCM-tiled HMX Mode A2 stream-paired fused w_up [8192x256] + hc_mix4 collapse!
 * Pairs tile(c=0,ti)+tile(c=1,ti) & tile(c=2,ti)+tile(c=3,ti) via q4_pipe_i8_worker (thread 9 HMX)
 * and collapses directly from 1 KiB L1D tile into mixed_out[K,2048] — ZERO buf_hc_u DDR! */
int q4_linear_hc_up_mix4_hmx_i8(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_up,
                                const float *lo, const float *hn, uint32_t batch_k,
                                uint32_t step_flags, float *mixed_out) {
    if (!ctx || !w_up || !w_up->data || !lo || !hn || !mixed_out) return 0;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) return 0;
    if (ctx->hmx_i8_verified < 0 || !q4_session_hmx_available(ctx->sess)) return 0;
    const uint32_t min_bk = (step_flags & Q4_STEP_FLAG_HMX_DENSE_LOW_M) ? 4u : 16u;
    if (batch_k < min_bk || w_up->layout_mode != Q4_LAYOUT_HVX_TILE32 ||
        w_up->k_cols != 256u || w_up->n_rows != 8192u) return 0;
    if ((((uintptr_t)hn | (uintptr_t)mixed_out) & 127u) != 0u) return 0;

    uint32_t grp_chunk = 0u;
    if (w_up->qtype == Q4_QT_HVX_Q8_G64)      grp_chunk = 1u;
    else if (w_up->qtype == Q4_QT_HVX_W4_G64) grp_chunk = 4u;
    else return 0; /* K=256 has ng=4 (W6/W3/W2 use grp_chunk=8 > 4) */
    if (!q4_can_tile32_slice(w_up->qtype, w_up->layout_mode, w_up->data, 256u, 0u, 256u)) return 0;

    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->hmx_a2.ready || !ctx->act_d_buf || !ctx->worker_dq) return 0;
    const size_t tbytes = q4_tile32_bytes(w_up->qtype, 256u);
    const size_t total_w_bytes = 256u * tbytes; /* 2.06 MiB Q8 or 1.06 MiB W4 <= 2,176 KiB! */
    if (tbytes == 0u || (tbytes & 127u) != 0u || total_w_bytes > (size_t)vtcm->hmx_a2.wgt_raw_bytes) {
        return 0;
    }

    q4_vtcm_preload_drain(ctx);
    const uint64_t hmx_c0 = q4_read_pcycles();
    if (ctx->hmx_i8_verified == 0) {
        float se_err = 0.0f;
        uint32_t se_fmask = 0u;
        int src = q4_pipe_i8_selftest_vtcm_ex(ctx->sess, vtcm, &se_err, &se_fmask);
        if (src == Q4_OK && se_fmask == 0u) {
            ctx->hmx_i8_verified = 1;
        } else {
            ctx->hmx_i8_verified = -1;
            return 0;
        }
    }

    /* Optional FWHT-64 rotation on lo [batch_k, 256] (same as q4_linear_f32!) */
    const float *x_use = lo;
    float *x_rot_alloc = NULL;
    if (w_up->fwht_block_size) {
        const size_t n_el = (size_t)batch_k * 256u;
        float *xr = (ctx->buf_fwht_rot && n_el <= ctx->buf_fwht_cap_elems) ? ctx->buf_fwht_rot : NULL;
        if (!xr) {
            x_rot_alloc = (float *)memalign(128u, (n_el * sizeof(float) + 127u) & ~(size_t)127u);
            if (!x_rot_alloc) return 0;
            xr = x_rot_alloc;
        }
        memcpy(xr, lo, n_el * sizeof(float));
        if (w_up->fwht_block_size == 64u) {
            q4_fwht64_apply_hvx(xr, (uint32_t)n_el, w_up->flags, w_up->fwht_seed);
        } else {
            (void)q4_fwht_apply_ref(xr, (uint32_t)n_el, w_up->fwht_block_size, w_up->flags, w_up->fwht_seed);
        }
        x_use = xr;
    }

    /* Kick ONE srcbypass=1 uDMA of ALL w_up into vtcm->hmx_a2.wgt_raw[0] (overlapped with act quant!) */
    q4_dma_ctx_t *dma = q4_session_dma(ctx->sess);
    const int base_is_ddr = q4_ptr_is_ddr(vtcm, w_up->data);
    int pinned_vtcm = 0;
    if (!ctx->dma_busy_moe && dma && dma->udma_enabled && base_is_ddr &&
        vtcm->hmx_a2.wgt_raw[0] && ((uintptr_t)w_up->data & 127u) == 0u) {
        if (q4_dma_copy_async_1d(dma, 0u, vtcm->hmx_a2.wgt_raw[0],
                                 w_up->data, (uint32_t)total_w_bytes, 1) == Q4_OK) {
            pinned_vtcm = 1;
        }
    }

    uint16_t *tmp_a_rm = (uint16_t *)vtcm->hmx_a2.epilogue_f32;
    float    *sx_base  = ctx->act_d_buf;
    const float inv_sh = q4_exp2_neg(w_up->scale_exp_bias);
    const int use_nop  = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    const uint32_t max_nm = 2u;
    const uint32_t ng_tile = 4u; /* K = 256 / 64 */

    for (uint32_t m_base = 0u; m_base < batch_k; m_base += max_nm * 32u) {
        uint32_t rem_m = batch_k - m_base;
        uint32_t n_m = (rem_m > 32u) ? 2u : 1u;
        uint32_t mb_arr[2];
        mb_arr[0] = (rem_m > 32u) ? 32u : rem_m;
        mb_arr[1] = (n_m == 2u) ? ((rem_m - 32u > 32u) ? 32u : (rem_m - 32u)) : 0u;

        for (uint32_t mi = 0u; mi < n_m; mi++) {
            q4_hmx_act_i8_job_t aj;
            aj.X = x_use; aj.tmp_a_rm = tmp_a_rm;
            aj.sx_rows = sx_base + (size_t)mi * 32u * ng_tile;
            aj.m0 = m_base + mi * 32u; aj.mb = mb_arr[mi];
            aj.k_cols = 256u; aj.k0 = 0u; aj.k_tile = 256u; aj.k_chunk = 64u;
            q4_pool_dispatch(ctx->sess, q4_hmx_quant_act_i8_worker, &aj);
            q4_hmx_pack_row_32xK_parallel(ctx->sess, tmp_a_rm,
                                          vtcm->hmx_a2.act_crot[0] + (size_t)mi * 128u * 1024u,
                                          256u);
        }
        if (pinned_vtcm && m_base == 0u) {
            (void)q4_dma_wait_all(dma);
        }

        const size_t wgt_pair_bytes = (size_t)ng_tile * 4096u;     /* 16 KiB */
        const size_t bias_pair_u32  = (size_t)ng_tile * 128u;      /* 2 KiB */
        const size_t sc_pair_f32    = (size_t)ng_tile * 64u;       /* 1 KiB */
        const size_t out_m_stride_b = (size_t)ng_tile * 4096u;     /* 16 KiB */
        const size_t out_pair_bytes = (size_t)n_m * out_m_stride_b;/* 16-32 KiB */

        q4_hmx_i8_pipe_t pipe;
        memset(&pipe, 0, sizeof(pipe));
        pipe.ctx            = ctx;
        pipe.vtcm           = vtcm;
        pipe.dma            = dma;
        pipe.src_base       = pinned_vtcm ? vtcm->hmx_a2.wgt_raw[0] : w_up->data;
        pipe.vbuf[0]        = vtcm->hmx_a2.wgt_raw[0];
        pipe.vbuf[1]        = vtcm->hmx_a2.wgt_raw[1];
        pipe.act_crot[0]    = vtcm->hmx_a2.act_crot[0];
        pipe.act_crot[1]    = vtcm->hmx_a2.act_crot[0] + 128u * 1024u;
        pipe.sx_rows_base   = sx_base;
        pipe.wgt_crot[0]    = vtcm->hmx_a2.wgt_crot[0];
        pipe.wgt_crot[1]    = vtcm->hmx_a2.wgt_crot[1];
        pipe.bias_buf[0]    = (uint32_t *)(vtcm->hmx_a2.act_crot[1] +   0u * 1024u);
        pipe.bias_buf[1]    = (uint32_t *)(vtcm->hmx_a2.act_crot[1] +  64u * 1024u);
        pipe.sc_w_eff[0]    = (float    *)(vtcm->hmx_a2.act_crot[1] + 128u * 1024u);
        pipe.sc_w_eff[1]    = (float    *)(vtcm->hmx_a2.act_crot[1] + 160u * 1024u);
        pipe.sc_w_eff[2]    = (float    *)(vtcm->hmx_a2.act_crot[1] + 192u * 1024u);
        pipe.out_crot[0]    = vtcm->hmx_a2.out_crot[0];
        pipe.out_crot[1]    = vtcm->hmx_a2.epilogue_f32;
        pipe.Y_mbase        = mixed_out + (size_t)m_base * 2048u;
        pipe.hc_mix4_hn     = hn + (size_t)m_base * 8192u;
        pipe.tbytes         = tbytes;
        pipe.pair_bytes     = 2u * tbytes;
        pipe.wgt_pair_bytes = wgt_pair_bytes;
        pipe.bias_pair_u32  = bias_pair_u32;
        pipe.sc_pair_f32    = sc_pair_f32;
        pipe.out_m_stride_b = out_m_stride_b;
        pipe.out_pair_bytes = out_pair_bytes;
        pipe.y_stride       = 2048u;
        pipe.k_cols         = 256u;
        pipe.k0             = 0u;
        pipe.ng_tile        = ng_tile;
        pipe.k_chunk        = 64u;
        pipe.n_chunks_tile  = ng_tile;
        pipe.grp_chunk      = grp_chunk;
        pipe.n_pairs        = 128u; /* 64 ti tiles x 2 pairs/ti */
        pipe.chunk_pairs    = 128u;
        pipe.n_chunks       = 1u;
        pipe.super_pairs    = 16u;  /* Wave-8 P0-2: 16 pairs/super-tile (8 ti tiles, exact 512 KiB out_crot fit -> 4x fewer HMX syncs!) */
        pipe.n_m            = n_m;
        pipe.mb[0]          = mb_arr[0];
        pipe.mb[1]          = mb_arr[1];
        pipe.acc_flag       = 0u;
        pipe.qtype          = w_up->qtype;
        pipe.use_udma       = 0;
        pipe.src_in_vtcm    = (pinned_vtcm || !base_is_ddr) ? 1 : 0;
        pipe.use_nop        = use_nop;
        pipe.inv_sh         = inv_sh;
        pipe.hmx_err        = Q4_OK;
        pipe.hmx_args[0].p  = &pipe; pipe.hmx_args[0].hslot = 0u; pipe.hmx_args[0].cur_bp = 16u;
        pipe.hmx_args[1].p  = &pipe; pipe.hmx_args[1].hslot = 1u; pipe.hmx_args[1].cur_bp = 16u;
        q4_submk_barrier_init(&pipe.bar);
        q4_pool_dispatch(ctx->sess, q4_pipe_i8_worker, &pipe);
        if (pipe.hmx_err != Q4_OK) {
            free(x_rot_alloc);
            return 0;
        }
    }

    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
    free(x_rot_alloc);
    return 1;
}

/* =========================================================================
 * Wave-9 Pillar 2 (Step 2A): Chained Scaled-FP16 Deep-HMX for Q8_G64 HC
 *   - w_down [256, 8192]: 4 x K=2048 tiles, super_pairs=2 -> 32x fewer drains!
 *   - w_up   [8192, 256]: K=256, super_pairs=32 -> 4 HMX syncs + anti-aliased hn_t32!
 *   Reuses q4_pipe_hf_hmx_cb verbatim (PURE_HMX_AUDIT_6_OF_6 = PASS, 0 scalar VTCM!).
 * ========================================================================= */

typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t        *ctx;
    const float            *hn_flat;
    const q4_tensor_view_t *w_down;
    uint16_t               *tmp_a_all;     /* wgt_raw[1] + 1024 KiB [4][64][2048] f16 */
    uint8_t                *act_crot_all;  /* wgt_raw[1] +    0 KiB [4][2][128 KiB] */
    float                  *sx_all;        /* [4][2][32] f32 in L1D DDR */
    uint32_t                batch_k;
    uint32_t                n_m;
    q4_submk_barrier_t      bar;
} q4_hc_down_act_hf_job_t;

static void q4_hc_down_act_hf_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_hc_down_act_hf_job_t *j = (q4_hc_down_act_hf_job_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;
    float *l1_row = j->ctx->worker_dq + (size_t)wid * 12288u; /* 32 KiB L1D DDR */
    const uint32_t tot_m = j->n_m * 32u;
    const int do_fwht64  = (j->w_down->fwht_block_size == 64u) ? 1 : 0;
    const int do_fwhtref = (j->w_down->fwht_block_size != 0u && !do_fwht64) ? 1 : 0;

    for (uint32_t t = wid; t < tot_m; t += nw) {
        const uint32_t mi = t >> 5;
        const uint32_t rl = t & 31u;
        if (t < j->batch_k) {
            const float *src = j->hn_flat + (size_t)t * 8192u;
            if (do_fwht64 || do_fwhtref || ((uintptr_t)src & 127u) != 0u) {
                memcpy(l1_row, src, 8192u * sizeof(float));
                if (do_fwht64) {
                    q4_fwht64_apply_hvx(l1_row, 8192u, j->w_down->flags, j->w_down->fwht_seed);
                } else if (do_fwhtref) {
                    (void)q4_fwht_apply_ref(l1_row, 8192u, j->w_down->fwht_block_size,
                                            j->w_down->flags, j->w_down->fwht_seed);
                }
                src = l1_row;
            }
            for (uint32_t k0i = 0u; k0i < 4u; k0i++) {
                uint16_t *dst = j->tmp_a_all + ((size_t)k0i * 64u + t) * 2048u;
                j->sx_all[(k0i * 2u + mi) * 32u + rl] =
                    q4_hvx_f32_row_to_f16_scaled_v81(src + (size_t)k0i * 2048u, dst, 2048u);
            }
        } else {
            memset(l1_row, 0, 2048u * sizeof(float));
            for (uint32_t k0i = 0u; k0i < 4u; k0i++) {
                uint16_t *dst = j->tmp_a_all + ((size_t)k0i * 64u + t) * 2048u;
                (void)q4_hvx_f32_row_to_f16_scaled_v81(l1_row, dst, 2048u);
                j->sx_all[(k0i * 2u + mi) * 32u + rl] = 0.0f;
            }
        }
    }
    if (q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;

    /* 8T/6T parallel act_crot packing across all 4*n_m*16 row-pairs! */
    const uint32_t total_rp = 4u * j->n_m * 16u;
    const uint32_t rpw = (total_rp + nw - 1u) / nw;
    const uint32_t u0  = wid * rpw;
    const uint32_t u1  = (u0 + rpw < total_rp) ? (u0 + rpw) : total_rp;
    uint32_t u = u0;
    while (u < u1) {
        const uint32_t blk = u >> 4;
        const uint32_t rp  = u & 15u;
        const uint32_t end_blk = (blk + 1u) << 4;
        const uint32_t cnt = ((u1 < end_blk) ? u1 : end_blk) - u;
        const uint32_t k0i = blk / j->n_m;
        const uint32_t mi  = blk % j->n_m;
        q4_hmx_pack_row_32xK_hf_pairs_v81(
            j->tmp_a_all + ((size_t)k0i * 64u + (size_t)mi * 32u + (size_t)(rp * 2u)) * 2048u,
            j->act_crot_all + (size_t)(k0i * 2u + mi) * 131072u + (size_t)rp * 128u,
            2048u, cnt);
        u += cnt;
    }
}

typedef struct __attribute__((aligned(64))) {
    q4_hmx_hf_pipe_t  hfp;           /* Embedded for direct q4_pipe_hf_hmx_cb reuse! */
    const uint8_t    *w_base;        /* 8 x TILE32 Q8/W4_G64 K=8192 (<=2,112 KiB in wgt_raw[0]) */
    const uint8_t    *act_crot_all;  /* [4][2][128 KiB] */
    const float      *sx_all;        /* [4][2][32] f32 */
    uint16_t         *sr_ddr;        /* [8][32][128] u16 = 64 KiB in L1D DDR */
    float            *lo_out;        /* [batch_k, 256] */
    int               is_w4;
    q4_submk_barrier_t bar;
} q4_hc_down_hf_q8_pipe_t;

static inline void q4_hc_down_hf_prep_2p(q4_hc_down_hf_q8_pipe_t *p, uint32_t k0i,
                                         uint32_t si, uint32_t hslot, uint32_t sc_slot,
                                         uint32_t wid, uint32_t nw,
                                         uint32_t n_other, uint32_t *seq_io) {
    const uint32_t bp_base = si * 2u;
    const uint32_t k0      = k0i * 2048u;
    const uint32_t g0      = k0i * 32u;
    float *sw = p->hfp.sw_rows[sc_slot];
    for (uint32_t idx = wid; idx < 128u; idx += nw) {
        const uint32_t bp   = idx >> 6;
        const uint32_t n    = idx & 63u;
        const uint32_t tidx = (bp_base + bp) * 2u + (n >> 5);
        const uint32_t tr   = n & 31u;
        const uint16_t *sr  = p->sr_ddr + (size_t)tidx * 4096u + (size_t)tr * 128u + g0;
        uint16_t *dst_f16   = p->hfp.tmp_w_f16 + (size_t)idx * 2048u;
        if (p->is_w4) {
            const uint8_t *qr = p->w_base + (size_t)tidx * 139264u + (size_t)tr * 4096u + (k0 >> 1);
            sw[idx] = q4_hvx_t32_w4_g64_to_f16_scaled_v81(qr, sr, dst_f16, 2048u) * p->hfp.inv_sh;
        } else {
            const int8_t  *qr = (const int8_t *)(p->w_base + (size_t)tidx * 270336u + (size_t)tr * 8192u + k0);
            sw[idx] = q4_hvx_t32_q8_g64_to_f16_scaled_v81(qr, sr, dst_f16, 2048u) * p->hfp.inv_sh;
        }
    }
    if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, seq_io) != Q4_OK) return;
    void *kt_tmp = (void *)(p->hfp.ctx->worker_dq + (size_t)wid * 12288u);
    for (uint32_t task = wid; task < 128u; task += nw) {
        const uint32_t bp   = task >> 6;
        const uint32_t half = (task >> 5) & 1u;
        const uint32_t kc   = task & 31u;
        const uint16_t *src32 = p->hfp.tmp_w_f16 + (size_t)(bp * 64u + half * 32u) * 2048u + (size_t)kc * 64u;
        uint8_t *dst_c0 = p->hfp.wgt_crot[hslot] + (size_t)bp * 262144u + (size_t)half * 131072u
                          + (size_t)(kc * 2u) * 2048u;
        q4_hvx_pack_kt_32x64_crot_v81(src32, 4096u, dst_c0, dst_c0 + 2048u, kt_tmp);
    }
}

static inline void q4_hc_down_hf_epi_2p(const q4_hc_down_hf_q8_pipe_t *p, uint32_t k0i,
                                        uint32_t si, uint32_t hslot, uint32_t sc_slot,
                                        uint32_t wid, uint32_t nw) {
    const uint32_t bp_base = si * 2u;
    const uint32_t n_m     = p->hfp.n_m;
    const uint32_t n_units = 2u * n_m;
    const uint32_t acc_fl  = (k0i > 0u) ? 1u : 0u;
    uint16_t *tmp_o = (uint16_t *)(p->hfp.ctx->worker_dq + (size_t)wid * 12288u);
    for (uint32_t unit = wid; unit < n_units; unit += nw) {
        const uint32_t bp = unit / n_m;
        const uint32_t mi = unit % n_m;
        const uint32_t n0 = (bp_base + bp) << 6;
        const uint8_t *oc = p->hfp.out_crot[hslot] + (size_t)bp * p->hfp.out_pair_bytes
                          + (size_t)mi * 4096u;
        q4_hmx_unpack_out_32x64_hf_v81(oc, tmp_o, 64u);
        const float *sw = p->hfp.sw_rows[sc_slot] + (size_t)bp * 64u;
        const float *sx = p->sx_all + (size_t)(k0i * 2u + mi) * 32u;
        const uint32_t mb = p->hfp.mb[mi];
        for (uint32_t r = 0u; r < mb; r++) {
            float *dst = p->lo_out + (size_t)(mi * 32u + r) * 256u + n0;
            q4_hvx_f16_unscale_64_v81(dst, tmp_o + (size_t)r * 64u, sw, sx[r], acc_fl);
        }
    }
}

static void q4_hc_down_hf_q8_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_hc_down_hf_q8_pipe_t *p = (q4_hc_down_hf_q8_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;

    /* Copy all 8 tiles' FP16 sr scales (8 x 8 KiB = 64 KiB) via HVX vmem -> L1D DDR (0 scalar VTCM!). */
    const size_t tile_b = p->is_w4 ? 139264u : 270336u;
    const size_t sr_off = p->is_w4 ? 131072u : 262144u;
    for (uint32_t ti = wid; ti < 8u; ti += nw) {
        q4_hvx_memcpy_128b_v81(p->sr_ddr + (size_t)ti * 4096u,
                               p->w_base + (size_t)ti * tile_b + sr_off, 64u);
    }
    if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

    for (uint32_t k0i = 0u; k0i < 4u; k0i++) {
        if (__atomic_load_n(&p->hfp.hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        if (wid == 0u) {
            p->hfp.act_crot[0] = (uint8_t *)(p->act_crot_all + (size_t)(k0i * 2u + 0u) * 131072u);
            p->hfp.act_crot[1] = (uint8_t *)(p->act_crot_all + (size_t)(k0i * 2u + 1u) * 131072u);
        }

        /* Prime si=0 -> hslot=0, sc_slot=0 */
        q4_hc_down_hf_prep_2p(p, k0i, 0u, 0u, 0u, wid, nw, n_other, &seq);
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;

        if (n_other == 0u) {
            int hrc = q4_session_hmx_submit(p->hfp.ctx->sess, q4_pipe_hf_hmx_cb, &p->hfp.hmx_args[0]);
            if (hrc == Q4_OK) hrc = q4_session_hmx_wait(p->hfp.ctx->sess);
            if (hrc != Q4_OK) { p->hfp.hmx_err = hrc; break; }
            q4_hc_down_hf_epi_2p(p, k0i, 0u, 0u, 0u, 0u, 1u);
            q4_hc_down_hf_prep_2p(p, k0i, 1u, 1u, 1u, 0u, 1u, 0u, &seq);
            hrc = q4_session_hmx_submit(p->hfp.ctx->sess, q4_pipe_hf_hmx_cb, &p->hfp.hmx_args[1]);
            if (hrc == Q4_OK) hrc = q4_session_hmx_wait(p->hfp.ctx->sess);
            if (hrc != Q4_OK) { p->hfp.hmx_err = hrc; break; }
            q4_hc_down_hf_epi_2p(p, k0i, 1u, 1u, 1u, 0u, 1u);
            continue;
        }

        /* Overlap HMX(si=0, hslot=0) with prep(si=1, hslot=1) */
        int sub_rc = Q4_OK;
        if (wid == 0u) {
            sub_rc = q4_session_hmx_submit(p->hfp.ctx->sess, q4_pipe_hf_hmx_cb, &p->hfp.hmx_args[0]);
        }
        q4_hc_down_hf_prep_2p(p, k0i, 1u, 1u, 1u, wid, nw, n_other, &seq);
        if (wid == 0u) {
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->hfp.ctx->sess) : sub_rc;
            if (wrc != Q4_OK) __atomic_store_n(&p->hfp.hmx_err, wrc, __ATOMIC_RELEASE);
        }
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        if (__atomic_load_n(&p->hfp.hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        /* Overlap HMX(si=1, hslot=1) with epi(si=0, hslot=0) */
        sub_rc = Q4_OK;
        if (wid == 0u) {
            sub_rc = q4_session_hmx_submit(p->hfp.ctx->sess, q4_pipe_hf_hmx_cb, &p->hfp.hmx_args[1]);
        }
        q4_hc_down_hf_epi_2p(p, k0i, 0u, 0u, 0u, wid, nw);
        if (wid == 0u) {
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->hfp.ctx->sess) : sub_rc;
            if (wrc != Q4_OK) __atomic_store_n(&p->hfp.hmx_err, wrc, __ATOMIC_RELEASE);
        }
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        if (__atomic_load_n(&p->hfp.hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        /* Drain final epi(si=1, hslot=1) */
        q4_hc_down_hf_epi_2p(p, k0i, 1u, 1u, 1u, wid, nw);
        if (k0i + 1u < 4u) {
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        }
    }
}

int q4_linear_hc_down_hmx_hf_q8(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_down,
                                const uint8_t *act_crot_all_4k0, const float *sx_all_4k0,
                                const float *hn_flat_if_null, int down_already_in_vtcm,
                                uint32_t batch_k, uint32_t step_flags, float *lo_out) {
    if (!ctx || !w_down || !w_down->data || !lo_out) return 0;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) return 0;
    if (!q4_session_hmx_available(ctx->sess)) return 0;
    const uint32_t min_k = (down_already_in_vtcm || act_crot_all_4k0)
                         ? 1u : ((step_flags & Q4_STEP_FLAG_HMX_DENSE_LOW_M) ? 4u : 8u);
    if (batch_k < min_k || batch_k > 64u || batch_k > ctx->act_q8_cap_k) return 0;
    if ((w_down->qtype != Q4_QT_HVX_Q8_G64 && w_down->qtype != Q4_QT_HVX_W4_G64) ||
        w_down->layout_mode != Q4_LAYOUT_HVX_TILE32 ||
        w_down->k_cols != 8192u || w_down->n_rows != 256u || w_down->scale_exp_bias < 0) {
        return 0;
    }
    if (((uintptr_t)w_down->data & 127u) != 0u) return 0;
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->hmx_a2.ready || !vtcm->hmx_bias_id || !ctx->worker_dq || !ctx->act_q8_buf) {
        return 0;
    }
    const int is_w4 = (w_down->qtype == Q4_QT_HVX_W4_G64) ? 1 : 0;
    const size_t total_w_b = 8u * (size_t)(is_w4 ? 139264u : 270336u); /* <= 2,162,688 B */
    if (total_w_b > (size_t)vtcm->hmx_a2.wgt_raw_bytes) return 0;

    const uint64_t hmx_c0 = q4_read_pcycles();
    const uint32_t n_m    = (batch_k > 32u) ? 2u : 1u;
    q4_dma_ctx_t *dma     = q4_session_dma(ctx->sess);
    const int base_is_ddr = q4_ptr_is_ddr(vtcm, w_down->data);
    int did_udma = 0;
    const uint8_t *w_src = w_down->data;
    if (down_already_in_vtcm) {
        w_src = vtcm->hmx_a2.wgt_raw[0];
    } else {
        q4_vtcm_preload_drain(ctx);
        if (!ctx->dma_busy_moe && dma && dma->udma_enabled && base_is_ddr && vtcm->hmx_a2.wgt_raw[0]) {
            if (q4_dma_copy_async_1d(dma, 0u, vtcm->hmx_a2.wgt_raw[0],
                                     w_down->data, (uint32_t)total_w_b, 1) == Q4_OK) {
                did_udma = 1;
                w_src = vtcm->hmx_a2.wgt_raw[0];
            }
        }
    }

    uint8_t *l1_base = (uint8_t *)ctx->act_q8_buf;
    uint16_t *sr_ddr = (uint16_t *)(l1_base + 0u);          /* 64 KiB */
    float *sx_local  = (float    *)(l1_base + 65536u);      /*  1 KiB (4*2*32) */
    float *sw0       = (float    *)(l1_base + 66560u);      /* 512 B (128 f32) */
    float *sw1       = (float    *)(l1_base + 67072u);      /* 512 B (128 f32) */
    float *sw2       = (float    *)(l1_base + 67584u);      /* 512 B (128 f32) */

    if (!act_crot_all_4k0 || !sx_all_4k0) {
        if (!hn_flat_if_null) {
            if (did_udma) (void)q4_dma_wait_all(dma);
            return 0;
        }
        q4_hc_down_act_hf_job_t aj;
        aj.ctx          = ctx;
        aj.hn_flat      = hn_flat_if_null;
        aj.w_down       = w_down;
        aj.act_crot_all = vtcm->hmx_a2.wgt_raw[1];
        aj.tmp_a_all    = (uint16_t *)(vtcm->hmx_a2.wgt_raw[1] + 1024u * 1024u);
        aj.sx_all       = sx_local;
        aj.batch_k      = batch_k;
        aj.n_m          = n_m;
        q4_submk_barrier_init(&aj.bar);
        q4_pool_dispatch(ctx->sess, q4_hc_down_act_hf_worker, &aj);
        act_crot_all_4k0 = aj.act_crot_all;
        sx_all_4k0       = aj.sx_all;
    }
    if (did_udma) (void)q4_dma_wait_all(dma);

    q4_hc_down_hf_q8_pipe_t p;
    memset(&p, 0, sizeof(p));
    p.hfp.ctx            = ctx;
    p.hfp.tmp_w_f16      = (uint16_t *)vtcm->hmx_a2.act_crot[1];
    p.hfp.wgt_crot[0]    = vtcm->hmx_a2.wgt_crot[0];
    p.hfp.wgt_crot[1]    = vtcm->hmx_a2.wgt_crot[1];
    p.hfp.out_crot[0]    = vtcm->hmx_a2.out_crot[0];
    p.hfp.out_crot[1]    = vtcm->hmx_a2.out_crot[1];
    p.hfp.bias_id        = vtcm->hmx_bias_id;
    p.hfp.sw_rows[0]     = sw0;
    p.hfp.sw_rows[1]     = sw1;
    p.hfp.sw_rows[2]     = sw2;
    p.hfp.wgt_half_bytes = 2048u * 64u;
    p.hfp.wgt_pair_bytes = 2048u * 128u;
    p.hfp.out_pair_bytes = (size_t)n_m * 4096u;
    p.hfp.k_tile         = 2048u;
    p.hfp.n_m            = n_m;
    p.hfp.mb[0]          = (batch_k > 32u) ? 32u : batch_k;
    p.hfp.mb[1]          = (n_m == 2u) ? (batch_k - 32u) : 0u;
    p.hfp.use_nop        = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    p.hfp.inv_sh         = q4_exp2_neg(w_down->scale_exp_bias);
    p.hfp.hmx_err        = Q4_OK;
    p.hfp.hmx_args[0].p  = &p.hfp; p.hfp.hmx_args[0].hslot = 0u; p.hfp.hmx_args[0].cur_bp = 2u;
    p.hfp.hmx_args[1].p  = &p.hfp; p.hfp.hmx_args[1].hslot = 1u; p.hfp.hmx_args[1].cur_bp = 2u;
    p.w_base             = w_src;
    p.act_crot_all       = act_crot_all_4k0;
    p.sx_all             = sx_all_4k0;
    p.sr_ddr             = sr_ddr;
    p.lo_out             = lo_out;
    p.is_w4              = is_w4;
    q4_submk_barrier_init(&p.bar);
    q4_pool_dispatch(ctx->sess, q4_hc_down_hf_q8_worker, &p);
    if (p.hfp.hmx_err != Q4_OK) return 0;

    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
    return 1;
}

/* ---- Wave-9 Pillar 2: Fused 8T lo Epilogue + Scaled-FP16 Deep-HMX w_up [8192,256] (super_pairs=32!) ---- */
typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t        *ctx;
    const float            *lo_in;
    const q4_tensor_view_t *w_up;
    uint16_t               *tmp_a_rm;
    uint8_t                *act_crot_base;
    float                  *sx_rows[2];
    uint32_t                batch_k;
    uint32_t                n_m;
    int                     do_lo_silu;
    q4_submk_barrier_t      bar;
} q4_hc_up_act_hf_job_t;

static void q4_hc_up_act_hf_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_hc_up_act_hf_job_t *j = (q4_hc_up_act_hf_job_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;
    float *l1_row = j->ctx->worker_dq + (size_t)wid * 12288u;
    const uint32_t tot_m = j->n_m * 32u;
    const int do_fwht64  = (j->w_up->fwht_block_size == 64u) ? 1 : 0;
    const int do_fwhtref = (j->w_up->fwht_block_size != 0u && !do_fwht64) ? 1 : 0;

    for (uint32_t t = wid; t < tot_m; t += nw) {
        const uint32_t mi = t >> 5;
        const uint32_t rl = t & 31u;
        uint16_t *dst = j->tmp_a_rm + (size_t)t * 256u;
        if (t < j->batch_k) {
            memcpy(l1_row, j->lo_in + (size_t)t * 256u, 256u * sizeof(float));
            if (j->do_lo_silu) {
                q4_hvx_vec_scale_f32_v81(l1_row, 0.25f, 256u);
                q4_hvx_silu_f32_v81(l1_row, l1_row, 256u);
            }
            if (do_fwht64) {
                q4_fwht64_apply_hvx(l1_row, 256u, j->w_up->flags, j->w_up->fwht_seed);
            } else if (do_fwhtref) {
                (void)q4_fwht_apply_ref(l1_row, 256u, j->w_up->fwht_block_size,
                                        j->w_up->flags, j->w_up->fwht_seed);
            }
            j->sx_rows[mi][rl] = q4_hvx_f32_row_to_f16_scaled_v81(l1_row, dst, 256u);
        } else {
            memset(l1_row, 0, 256u * sizeof(float));
            (void)q4_hvx_f32_row_to_f16_scaled_v81(l1_row, dst, 256u);
            j->sx_rows[mi][rl] = 0.0f;
        }
    }
    if (q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;

    /* 8T/6T parallel act_crot packing for n_m * 16 row-pairs! */
    const uint32_t total_rp = j->n_m * 16u;
    const uint32_t rpw = (total_rp + nw - 1u) / nw;
    const uint32_t u0  = wid * rpw;
    const uint32_t u1  = (u0 + rpw < total_rp) ? (u0 + rpw) : total_rp;
    uint32_t u = u0;
    while (u < u1) {
        const uint32_t mi  = u >> 4;
        const uint32_t rp  = u & 15u;
        const uint32_t end_m = (mi + 1u) << 4;
        const uint32_t cnt = ((u1 < end_m) ? u1 : end_m) - u;
        q4_hmx_pack_row_32xK_hf_pairs_v81(
            j->tmp_a_rm + ((size_t)mi * 32u + (size_t)(rp * 2u)) * 256u,
            j->act_crot_base + (size_t)mi * 16384u + (size_t)rp * 128u,
            256u, cnt);
        u += cnt;
    }
}

typedef struct __attribute__((aligned(64))) {
    q4_hmx_hf_pipe_t  hfp;           /* Embedded for direct q4_pipe_hf_hmx_cb reuse! */
    const uint8_t    *w_base;        /* 256 x TILE32 Q8/W4_G64 K=256 (<=2,112 KiB in wgt_raw[0]) */
    uint8_t          *tmp_w_base;    /* hmx_a2.wgt_crot[0] (512 KiB -> 32 KiB/worker!) */
    const float      *hn_buf;        /* Either anti-aliased hn_t32 OR flat [K, 8192] */
    float            *mixed_out;     /* [K, 2048] */
    int               hn_is_t32;
    int               is_w4;
    q4_submk_barrier_t bar;
} q4_hc_up_hf_q8_pipe_t;

static inline void q4_hc_up_hf_prep_32p(const q4_hc_up_hf_q8_pipe_t *p, uint32_t si,
                                        uint32_t hslot, uint32_t sc_slot,
                                        uint32_t wid, uint32_t nw) {
    /* Each worker dequants + packs its own pairs -> 0 intermediate barrier! */
    uint8_t *wbase = (uint8_t *)(p->hfp.ctx->worker_dq + (size_t)wid * 12288u);
    uint16_t *sr_pair = (uint16_t *)wbase;     /* 512 B (2 tiles x 32 rows x 4 u16) */
    void     *kt_tmp  = (void *)(wbase + 512u);/* 8 KiB L1D DDR */
    uint16_t *tmp_w   = (uint16_t *)(p->tmp_w_base + (size_t)wid * 32768u); /* 32 KiB VTCM */
    const uint32_t sp0  = si * 32u;
    const size_t tile_b = p->is_w4 ? 4352u : 8448u;
    const size_t sr_off = p->is_w4 ? 4096u : 8192u;
    for (uint32_t bp = wid; bp < 32u; bp += nw) {
        const uint32_t gp    = sp0 + bp;
        const uint32_t tile0 = ((gp & 1u) * 128u) + (gp >> 1); /* c=0 or c=2 */
        const uint32_t tile1 = tile0 + 64u;                     /* c=1 or c=3 */
        const uint8_t *tp0   = p->w_base + (size_t)tile0 * tile_b;
        const uint8_t *tp1   = p->w_base + (size_t)tile1 * tile_b;
        q4_hvx_memcpy_128b_v81(sr_pair +   0u, tp0 + sr_off, 2u); /* 0 scalar VTCM! */
        q4_hvx_memcpy_128b_v81(sr_pair + 128u, tp1 + sr_off, 2u);
        float *sw = p->hfp.sw_rows[sc_slot] + (size_t)bp * 64u;
        if (p->is_w4) {
            for (uint32_t tr = 0u; tr < 32u; tr++) {
                sw[tr] = q4_hvx_t32_w4_g64_to_f16_scaled_v81(
                             tp0 + (size_t)tr * 128u,
                             sr_pair + (size_t)tr * 4u,
                             tmp_w + (size_t)tr * 256u, 256u) * p->hfp.inv_sh;
                sw[32u + tr] = q4_hvx_t32_w4_g64_to_f16_scaled_v81(
                                   tp1 + (size_t)tr * 128u,
                                   sr_pair + 128u + (size_t)tr * 4u,
                                   tmp_w + (size_t)(32u + tr) * 256u, 256u) * p->hfp.inv_sh;
            }
        } else {
            for (uint32_t tr = 0u; tr < 32u; tr++) {
                sw[tr] = q4_hvx_t32_q8_g64_to_f16_scaled_v81(
                             (const int8_t *)(tp0 + (size_t)tr * 256u),
                             sr_pair + (size_t)tr * 4u,
                             tmp_w + (size_t)tr * 256u, 256u) * p->hfp.inv_sh;
                sw[32u + tr] = q4_hvx_t32_q8_g64_to_f16_scaled_v81(
                                   (const int8_t *)(tp1 + (size_t)tr * 256u),
                                   sr_pair + 128u + (size_t)tr * 4u,
                                   tmp_w + (size_t)(32u + tr) * 256u, 256u) * p->hfp.inv_sh;
            }
        }
        uint8_t *wc_bp = p->hfp.wgt_crot[hslot] + (size_t)bp * 32768u;
        for (uint32_t half = 0u; half < 2u; half++) {
            const uint16_t *src_h = tmp_w + (size_t)half * 32u * 256u;
            uint8_t *dst_h = wc_bp + (size_t)half * 16384u;
            for (uint32_t kc = 0u; kc < 4u; kc++) {
                q4_hvx_pack_kt_32x64_crot_v81(src_h + (size_t)kc * 64u, 512u,
                                              dst_h + (size_t)kc * 4096u,
                                              dst_h + (size_t)kc * 4096u + 2048u, kt_tmp);
            }
        }
    }
}

static inline void q4_hc_up_hf_epi_16ti(const q4_hc_up_hf_q8_pipe_t *p, uint32_t si,
                                        uint32_t hslot, uint32_t sc_slot,
                                        uint32_t wid, uint32_t nw) {
    /* 8T/6T parallel unpack + unscale + anti-aliased sequential hc_mix4 (0 buf_hc_u DDR!). */
    uint8_t  *wbase   = (uint8_t *)(p->hfp.ctx->worker_dq + (size_t)wid * 12288u);
    uint16_t *tmp_o01 = (uint16_t *)(wbase + 0u);     /* 4 KiB L1D */
    uint16_t *tmp_o23 = (uint16_t *)(wbase + 4096u);  /* 4 KiB L1D */
    float    *u_blk   = (float    *)(wbase + 8192u);  /* 16 KiB L1D [32][4][32] */
    const uint32_t n_m = p->hfp.n_m;
    const uint32_t ti_base = si * 16u;
    for (uint32_t ti_off = wid; ti_off < 16u; ti_off += nw) {
        const uint32_t ti  = ti_base + ti_off;
        const uint32_t d0  = ti << 5;
        const uint32_t bp0 = ti_off * 2u;
        const uint32_t bp1 = bp0 + 1u;
        const float *sw01  = p->hfp.sw_rows[sc_slot] + (size_t)bp0 * 64u;
        const float *sw23  = p->hfp.sw_rows[sc_slot] + (size_t)bp1 * 64u;
        const uint8_t *oc01_base = p->hfp.out_crot[hslot] + (size_t)bp0 * p->hfp.out_pair_bytes;
        const uint8_t *oc23_base = p->hfp.out_crot[hslot] + (size_t)bp1 * p->hfp.out_pair_bytes;
        for (uint32_t mi = 0u; mi < n_m; mi++) {
            const uint32_t mb = p->hfp.mb[mi];
            q4_hmx_unpack_out_32x64_hf_v81(oc01_base + (size_t)mi * 4096u, tmp_o01, 64u);
            q4_hmx_unpack_out_32x64_hf_v81(oc23_base + (size_t)mi * 4096u, tmp_o23, 64u);
            const float *sx = p->hfp.sx_rows[mi];
            for (uint32_t r = 0u; r < mb; r++) {
                q4_hvx_f16_unscale_64_v81(u_blk + (size_t)r * 128u +  0u,
                                          tmp_o01 + (size_t)r * 64u, sw01, sx[r], 0u);
                q4_hvx_f16_unscale_64_v81(u_blk + (size_t)r * 128u + 64u,
                                          tmp_o23 + (size_t)r * 64u, sw23, sx[r], 0u);
            }
            float *dst_m = p->mixed_out + (size_t)(mi * 32u) * 2048u + d0;
            if (p->hn_is_t32 == 2) {
                const uint16_t *hn_f16 = (const uint16_t *)p->hn_buf + ((size_t)mi * 64u + ti) * 4160u;
                q4_hvx_hc_mix4_contig32_batch_f16hn_v81(dst_m, hn_f16, u_blk, mb);
            } else if (p->hn_is_t32) {
                const float *hn_c = p->hn_buf + ((size_t)mi * 64u + ti) * 4128u;
                q4_hvx_hc_mix4_contig32_batch_f32_v81(dst_m, hn_c, u_blk, mb);
            } else {
                const float *hn_f = p->hn_buf + (size_t)(mi * 32u) * 8192u + d0;
                q4_hvx_hc_mix4_tile32_batch_f32_v81(dst_m, hn_f, u_blk, mb);
            }
        }
    }
}

static void q4_hc_up_hf_q8_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_hc_up_hf_q8_pipe_t *p = (q4_hc_up_hf_q8_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;

    if (n_other == 0u) {
        for (uint32_t si = 0u; si < 4u; si++) {
            q4_hc_up_hf_prep_32p(p, si, 0u, 0u, 0u, 1u);
            int hrc = q4_session_hmx_submit(p->hfp.ctx->sess, q4_pipe_hf_hmx_cb, &p->hfp.hmx_args[0]);
            if (hrc == Q4_OK) hrc = q4_session_hmx_wait(p->hfp.ctx->sess);
            if (hrc != Q4_OK) { p->hfp.hmx_err = hrc; break; }
            q4_hc_up_hf_epi_16ti(p, si, 0u, 0u, 0u, 1u);
        }
        return;
    }

    /* Prime super-tile 0 (32 pairs = 16 ti tiles) into hslot=0, sc_slot=0 */
    q4_hc_up_hf_prep_32p(p, 0u, 0u, 0u, wid, nw);
    if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

    /* 4 super-tiles total -> ONLY 4 Thread-9 HMX syncs across all 8,192 rows! */
    for (uint32_t si = 0u; si < 4u; si++) {
        const uint32_t cur = si & 1u;
        const uint32_t nxt = cur ^ 1u;
        int sub_rc = Q4_OK;
        if (wid == 0u) {
            sub_rc = q4_session_hmx_submit(p->hfp.ctx->sess, q4_pipe_hf_hmx_cb, &p->hfp.hmx_args[cur]);
        }
        if (si > 0u) {
            q4_hc_up_hf_epi_16ti(p, si - 1u, nxt, (si - 1u) % 3u, wid, nw);
        }
        if (si + 1u < 4u) {
            q4_hc_up_hf_prep_32p(p, si + 1u, nxt, (si + 1u) % 3u, wid, nw);
        }
        if (wid == 0u) {
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->hfp.ctx->sess) : sub_rc;
            if (wrc != Q4_OK) __atomic_store_n(&p->hfp.hmx_err, wrc, __ATOMIC_RELEASE);
        }
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (__atomic_load_n(&p->hfp.hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
    }
    /* Drain final super-tile 3 (hslot=1, sc_slot=0) */
    q4_hc_up_hf_epi_16ti(p, 3u, 1u, 0u, wid, nw);
}

int q4_linear_hc_up_mix4_hmx_hf_q8(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_up,
                                   float *lo_inout, int do_lo_silu,
                                   const float *hn_buf, int hn_is_t32,
                                   int *up_in_vtcm_io,
                                   uint32_t batch_k, uint32_t step_flags, float *mixed_out) {
    if (!ctx || !w_up || !w_up->data || !lo_inout || !hn_buf || !mixed_out) return 0;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) return 0;
    if (!q4_session_hmx_available(ctx->sess)) return 0;
    const int already_pinned = (up_in_vtcm_io && *up_in_vtcm_io != 0) ? 1 : 0;
    const uint32_t min_k = (already_pinned || hn_is_t32)
                         ? 1u : ((step_flags & Q4_STEP_FLAG_HMX_DENSE_LOW_M) ? 4u : 8u);
    if (batch_k < min_k || batch_k > 64u || batch_k > ctx->act_q8_cap_k) return 0;
    if ((w_up->qtype != Q4_QT_HVX_Q8_G64 && w_up->qtype != Q4_QT_HVX_W4_G64) ||
        w_up->layout_mode != Q4_LAYOUT_HVX_TILE32 ||
        w_up->k_cols != 256u || w_up->n_rows != 8192u || w_up->scale_exp_bias < 0) {
        return 0;
    }
    if ((((uintptr_t)w_up->data | (uintptr_t)hn_buf | (uintptr_t)mixed_out) & 127u) != 0u) {
        return 0;
    }
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->hmx_a2.ready || !vtcm->hmx_bias_id || !ctx->worker_dq || !ctx->act_q8_buf) {
        return 0;
    }
    const int is_w4 = (w_up->qtype == Q4_QT_HVX_W4_G64) ? 1 : 0;
    const size_t total_w_b = 256u * (size_t)(is_w4 ? 4352u : 8448u); /* <= 2,162,688 B */
    if (total_w_b > (size_t)vtcm->hmx_a2.wgt_raw_bytes) return 0;

    const uint64_t hmx_c0 = q4_read_pcycles();
    const uint32_t n_m    = (batch_k > 32u) ? 2u : 1u;

    /* Arm 28a (B1): Reuse wgt_raw[0] directly across both 64-tok halves (-50% w_up DDR!). */
    q4_dma_ctx_t *dma     = q4_session_dma(ctx->sess);
    const int base_is_ddr = q4_ptr_is_ddr(vtcm, w_up->data);
    int did_udma = 0;
    const uint8_t *w_src = w_up->data;
    if (already_pinned) {
        w_src = vtcm->hmx_a2.wgt_raw[0];
    } else {
        q4_vtcm_preload_drain(ctx);
        if (!ctx->dma_busy_moe && dma && dma->udma_enabled && base_is_ddr && vtcm->hmx_a2.wgt_raw[0]) {
            if (q4_dma_copy_async_1d(dma, 0u, vtcm->hmx_a2.wgt_raw[0],
                                     w_up->data, (uint32_t)total_w_b, 1) == Q4_OK) {
                did_udma = 1;
                w_src = vtcm->hmx_a2.wgt_raw[0];
            }
        }
    }

    /* Carve L1D DDR scales inside ctx->act_q8_buf (24.25 KiB <= 192 KiB!) */
    uint8_t *l1_base = (uint8_t *)ctx->act_q8_buf;
    float *sw0 = (float *)(l1_base +     0u); /* 32*64 = 2048 f32 = 8 KiB */
    float *sw1 = (float *)(l1_base +  8192u); /* 8 KiB */
    float *sw2 = (float *)(l1_base + 16384u); /* 8 KiB */
    float *sx0 = (float *)(l1_base + 24576u); /* 32 f32 */
    float *sx1 = (float *)(l1_base + 24704u); /* 32 f32 */

    /* 8T fused lo epilogue: scale(0.25) + silu + FWHT-64 + f16_scaled + 8T pack_row! */
    q4_hc_up_act_hf_job_t aj;
    aj.ctx           = ctx;
    aj.lo_in         = lo_inout;
    aj.w_up          = w_up;
    aj.tmp_a_rm      = (uint16_t *)vtcm->hmx_a2.epilogue_f32;
    aj.act_crot_base = vtcm->hmx_a2.act_crot[0];
    aj.sx_rows[0]    = sx0;
    aj.sx_rows[1]    = sx1;
    aj.batch_k       = batch_k;
    aj.n_m           = n_m;
    aj.do_lo_silu    = do_lo_silu;
    q4_submk_barrier_init(&aj.bar);
    q4_pool_dispatch(ctx->sess, q4_hc_up_act_hf_worker, &aj);

    if (did_udma) {
        (void)q4_dma_wait_all(dma);
        if (up_in_vtcm_io) *up_in_vtcm_io = 1;
    }

    q4_hc_up_hf_q8_pipe_t p;
    memset(&p, 0, sizeof(p));
    p.hfp.ctx            = ctx;
    p.hfp.act_crot[0]    = vtcm->hmx_a2.act_crot[0];
    p.hfp.act_crot[1]    = vtcm->hmx_a2.act_crot[0] + 16384u;
    p.hfp.wgt_crot[0]    = vtcm->hmx_a2.wgt_raw[1];                 /* 1,024 KiB (32 pairs!) */
    p.hfp.wgt_crot[1]    = vtcm->hmx_a2.wgt_raw[1] + 1024u * 1024u; /* 1,024 KiB (32 pairs!) */
    p.hfp.out_crot[0]    = vtcm->hmx_a2.out_crot[0];                /* 256 KiB exact fit! */
    p.hfp.out_crot[1]    = vtcm->hmx_a2.out_crot[1];                /* 256 KiB exact fit! */
    p.hfp.bias_id        = vtcm->hmx_bias_id;
    p.hfp.sx_rows[0]     = sx0;
    p.hfp.sx_rows[1]     = sx1;
    p.hfp.sw_rows[0]     = sw0;
    p.hfp.sw_rows[1]     = sw1;
    p.hfp.sw_rows[2]     = sw2;
    p.hfp.wgt_half_bytes = 256u * 64u;
    p.hfp.wgt_pair_bytes = 256u * 128u;
    p.hfp.out_pair_bytes = (size_t)n_m * 4096u;
    p.hfp.k_tile         = 256u;
    p.hfp.n_m            = n_m;
    p.hfp.mb[0]          = (batch_k > 32u) ? 32u : batch_k;
    p.hfp.mb[1]          = (n_m == 2u) ? (batch_k - 32u) : 0u;
    p.hfp.use_nop        = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    p.hfp.inv_sh         = q4_exp2_neg(w_up->scale_exp_bias);
    p.hfp.hmx_err        = Q4_OK;
    p.hfp.hmx_args[0].p  = &p.hfp; p.hfp.hmx_args[0].hslot = 0u; p.hfp.hmx_args[0].cur_bp = 32u;
    p.hfp.hmx_args[1].p  = &p.hfp; p.hfp.hmx_args[1].hslot = 1u; p.hfp.hmx_args[1].cur_bp = 32u;
    p.w_base             = w_src;
    p.tmp_w_base         = vtcm->hmx_a2.wgt_crot[0]; /* 512 KiB -> 32 KiB/worker */
    p.hn_buf             = hn_buf;
    p.mixed_out          = mixed_out;
    p.hn_is_t32          = hn_is_t32;
    p.is_w4              = is_w4;
    q4_submk_barrier_init(&p.bar);
    q4_pool_dispatch(ctx->sess, q4_hc_up_hf_q8_worker, &p);
    if (p.hfp.hmx_err != Q4_OK) return 0;

    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
    return 1;
}

/* ============================================================================
 * #1037: Wave-13C True Weight-Stationary mHC (Q8_G64 TILE32, s_tok <= 2048)
 *
 * Cuts w_down & w_up uDMA and HVX Q8->F16+croton unpack by 32x (-97%!) vs
 * 64-tok chunked loop, eliminates 64 MiB hn DDR bounce, and fuses OP=26
 * prev_bo/prev_hp (y_attn) writeback directly into Pass 1 (-5.12 GB DDR!).
 * ============================================================================ */
typedef struct {
    const uint8_t  *act_base;
    const uint8_t  *wgt_base;
    uint8_t        *out_base;
    const uint32_t *bias_id;
    uint32_t        n_pairs;
    uint32_t        n_m;
    uint32_t        k_tile;
    size_t          act_m_bytes;
    size_t          wgt_pair_bytes;
    size_t          wgt_half_bytes;
    size_t          out_pair_bytes;
    int             use_nop;
} q4_hc_ws_hmx_arg_t;

static void q4_hc_ws_hmx_cb(void *arg) {
    const q4_hc_ws_hmx_arg_t *ha = (const q4_hc_ws_hmx_arg_t *)arg;
    for (uint32_t bp = 0u; bp < ha->n_pairs; ++bp) {
        const uint8_t *wc0 = ha->wgt_base + (size_t)bp * ha->wgt_pair_bytes;
        const uint8_t *wc1 = wc0 + ha->wgt_half_bytes;
        uint8_t       *ob  = ha->out_base + (size_t)bp * ha->out_pair_bytes;
        for (uint32_t mi = 0u; mi < ha->n_m; ++mi) {
            const uint8_t *ac = ha->act_base + (size_t)mi * ha->act_m_bytes;
            uint8_t       *oc0 = ob + (size_t)mi * 4096u;
            uint8_t       *oc1 = oc0 + 2048u;
            if (ha->use_nop) {
                q4_hmx_gemm_32xK_hf_nop_v81(ac, wc0, oc0, ha->bias_id, ha->k_tile);
                q4_hmx_gemm_32xK_hf_nop_v81(ac, wc1, oc1, ha->bias_id, ha->k_tile);
            } else {
                q4_hmx_gemm_32xK_hf_v81(ac, wc0, oc0, ha->bias_id, ha->k_tile);
                q4_hmx_gemm_32xK_hf_v81(ac, wc1, oc1, ha->bias_id, ha->k_tile);
            }
        }
    }
}

static inline float q4_hc_ws_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t        *ctx;
    float                  *R;
    const float            *prev_bo;
    const float            *prev_bo2;
    const float            *prev_hp;
    const float            *wn_eff;       /* [8192] pre-applied +1 weight in DDR */
    const uint16_t         *w_inj_f16;
    const q4_tensor_view_t *w_down;
    const q4_tensor_view_t *w_up;
    const uint8_t          *w_down_src;   /* VTCM wraw (2,112 KiB) or DDR */
    const uint8_t          *w_up_src;     /* VTCM wraw (2,112 KiB) or DDR */
    uint8_t                *v_wgt;        /* VTCM 1,024 KiB */
    uint8_t                *v_act[2];     /* VTCM 2 x 512 KiB */
    uint8_t                *v_out[2];     /* VTCM 2 x 256 KiB */
    uint8_t                *v_tmp_w;      /* VTCM 512 KiB */
    const uint32_t         *bias_id;
    float                  *lo_all;       /* DDR [s_tok, 256] <= 2.0 MiB */
    float                  *inv_rms;      /* DDR [s_tok, 4] <= 32 KiB */
    float                  *inj_raw;      /* DDR [s_tok, 4] <= 32 KiB */
    uint16_t               *sr_ddr;       /* DDR [8 * 4096] 64 KiB */
    float                  *sw_down;      /* DDR [256] */
    float                  *sw_up;        /* DDR [2048] */
    float                  *sx_down;      /* DDR [2048] (per-token -> 0 race between epi(sl-1) & prelude(sl+1)!) */
    float                  *sx_up;        /* DDR [2048] */
    float                  *mixed_out;    /* [s_tok, 2048] */
    float                  *hp_out;       /* [s_tok, 4] or NULL */
    uint32_t                s_tok;
    uint32_t                n_slabs;
    uint32_t                n_m32;
    float                   eps;
    float                   inv_sh_down;
    float                   inv_sh_up;
    float                   inv_sh_inj;
    int                     down_is_w4;
    int                     up_is_w4;
    int                     use_nop;
    int                     hmx_err;
    q4_hc_ws_hmx_arg_t      hmx_args[2];
    q4_submk_barrier_t      bar;
} q4_hc_ws_pipe_t;

static inline void q4_hc_ws_down_prep_4p(q4_hc_ws_pipe_t *p, uint32_t k0i,
                                         uint32_t wid, uint32_t nw,
                                         uint32_t n_other, uint32_t *seq_io) {
    const uint32_t k0 = k0i * 2048u;
    const uint32_t g0 = k0i * 32u;
    uint16_t *tmp_w_f16 = (uint16_t *)p->v_tmp_w;
    void     *kt_tmp    = (void *)(p->ctx->worker_dq + (size_t)wid * 12288u);
    for (uint32_t half_b = 0u; half_b < 2u; ++half_b) {
        const uint32_t bp_base = half_b * 2u;
        float *sw = p->sw_down + (size_t)bp_base * 64u;
        for (uint32_t idx = wid; idx < 128u; idx += nw) {
            const uint32_t bp   = idx >> 6;
            const uint32_t n    = idx & 63u;
            const uint32_t tidx = (bp_base + bp) * 2u + (n >> 5);
            const uint32_t tr   = n & 31u;
            const uint16_t *sr  = p->sr_ddr + (size_t)tidx * 4096u + (size_t)tr * 128u + g0;
            uint16_t *dst_f16   = tmp_w_f16 + (size_t)idx * 2048u;
            if (p->down_is_w4) {
                const uint8_t *qr = p->w_down_src + (size_t)tidx * 139264u + (size_t)tr * 4096u + (k0 >> 1);
                sw[idx] = q4_hvx_t32_w4_g64_to_f16_scaled_v81(qr, sr, dst_f16, 2048u) * p->inv_sh_down;
            } else {
                const int8_t  *qr = (const int8_t *)(p->w_down_src + (size_t)tidx * 270336u + (size_t)tr * 8192u + k0);
                sw[idx] = q4_hvx_t32_q8_g64_to_f16_scaled_v81(qr, sr, dst_f16, 2048u) * p->inv_sh_down;
            }
        }
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, seq_io) != Q4_OK) return;
        for (uint32_t task = wid; task < 128u; task += nw) {
            const uint32_t bp   = task >> 6;
            const uint32_t half = (task >> 5) & 1u;
            const uint32_t kc   = task & 31u;
            const uint16_t *src32 = tmp_w_f16 + (size_t)(bp * 64u + half * 32u) * 2048u + (size_t)kc * 64u;
            uint8_t *dst_c0 = p->v_wgt + (size_t)(bp_base + bp) * 262144u + (size_t)half * 131072u
                              + (size_t)(kc * 2u) * 2048u;
            q4_hvx_pack_kt_32x64_crot_v81(src32, 4096u, dst_c0, dst_c0 + 2048u, kt_tmp);
        }
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, seq_io) != Q4_OK) return;
    }
}

static inline void q4_hc_ws_down_prelude_slab(q4_hc_ws_pipe_t *p, uint32_t k0i,
                                              uint32_t sl, uint32_t aslot,
                                              uint32_t wid, uint32_t nw) {
    const uint32_t m0       = sl * 64u;
    const uint32_t cur_k    = (p->s_tok - m0 > 64u) ? 64u : (p->s_tok - m0);
    const uint32_t n_m      = (cur_k > 32u) ? 2u : 1u;
    const uint32_t tot_rp   = n_m * 16u;
    const int      do_write = ((p->prev_bo || p->prev_bo2) && p->prev_hp) ? 1 : 0;
    const int      do_inj   = (p->hp_out && p->w_inj_f16) ? 1 : 0;
    const int      do_fw64  = (p->w_down->fwht_block_size == 64u) ? 1 : 0;
    uint8_t       *act_dst  = p->v_act[0] + (size_t)aslot * 262144u; /* 256 KiB per slot inside v_act[0] */
    float         *sx_dst   = p->sx_down + m0;
    float         *l1_hn    = p->ctx->worker_dq + (size_t)wid * 12288u; /* 8 KiB [2048] */
    uint16_t      *l1_u16   = (uint16_t *)(l1_hn + 2048u);              /* 8 KiB [2][2048] */
    const HVX_Vector *wn_v  = (const HVX_Vector *)(p->wn_eff + (size_t)k0i * 2048u);

    for (uint32_t rp = wid; rp < tot_rp; rp += nw) {
        const uint32_t mi    = rp >> 4;
        const uint32_t lpair = rp & 15u;
        const uint32_t lt0   = mi * 32u + lpair * 2u;
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t lt = lt0 + s;
            const uint32_t t  = m0 + lt;
            uint16_t *u16_s   = l1_u16 + (size_t)s * 2048u;
            if (lt < cur_k) {
                float *rt_c = p->R + (size_t)t * 8192u + (size_t)k0i * 2048u;
                if (do_write) {
                    const float g = p->prev_hp[(size_t)t * 4u + k0i];
                    if (p->prev_bo && p->prev_bo2) {
                        q4_hvx_vec_add_f32_v81(l1_hn, p->prev_bo + (size_t)t * 2048u,
                                               p->prev_bo2 + (size_t)t * 2048u, 2048u);
                        q4_hvx_vec_axpy_f32_v81(rt_c, l1_hn, g, 2048u);
                    } else if (p->prev_bo) {
                        q4_hvx_vec_axpy_f32_v81(rt_c, p->prev_bo + (size_t)t * 2048u, g, 2048u);
                    } else if (p->prev_bo2) {
                        q4_hvx_vec_axpy_f32_v81(rt_c, p->prev_bo2 + (size_t)t * 2048u, g, 2048u);
                    }
                }
                const float ss  = q4_hvx_sum_sq_f32_v81(rt_c, 2048u);
                const float inv = 1.0f / sqrtf(ss * (1.0f / 2048.0f) + p->eps);
                p->inv_rms[(size_t)t * 4u + k0i] = inv;
                uint32_t inv_u;
                memcpy(&inv_u, &inv, 4);
                const HVX_Vector vinv   = Q6_V_vsplat_R((int32_t)inv_u);
                const HVX_Vector *src_v = (const HVX_Vector *)rt_c;
                HVX_Vector       *dst_v = (HVX_Vector *)l1_hn;
                for (uint32_t vi = 0u; vi < 64u; ++vi) {
                    HVX_Vector sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(src_v[vi], vinv));
                    dst_v[vi]     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sc, wn_v[vi]));
                }
                if (do_inj) {
                    float *ir = p->inj_raw + (size_t)t * 4u;
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        const float dp = q4_hvx_dot_f16_f32_v81(
                            p->w_inj_f16 + (size_t)c * 8192u + (size_t)k0i * 2048u, l1_hn, 2048u);
                        ir[c] = (k0i == 0u) ? dp : (ir[c] + dp);
                    }
                    if (k0i == 3u) {
                        float *hp = p->hp_out + (size_t)t * 4u;
                        const float k = p->inv_sh_inj * 0.25f;
                        hp[0] = 2.0f * q4_hc_ws_sigmoid_f32(ir[0] * k);
                        hp[1] = 2.0f * q4_hc_ws_sigmoid_f32(ir[1] * k);
                        hp[2] = 2.0f * q4_hc_ws_sigmoid_f32(ir[2] * k);
                        hp[3] = 2.0f * q4_hc_ws_sigmoid_f32(ir[3] * k);
                    }
                }
                if (do_fw64) {
                    q4_fwht64_apply_hvx(l1_hn, 2048u, p->w_down->flags, p->w_down->fwht_seed);
                }
                sx_dst[lt] = q4_hvx_f32_row_to_f16_scaled_v81(l1_hn, u16_s, 2048u);
            } else {
                memset(l1_hn, 0, 2048u * sizeof(float));
                (void)q4_hvx_f32_row_to_f16_scaled_v81(l1_hn, u16_s, 2048u);
                sx_dst[lt] = 0.0f;
            }
        }
        q4_hmx_pack_row_32xK_hf_pairs_v81(l1_u16,
                                          act_dst + (size_t)mi * 131072u + (size_t)lpair * 128u,
                                          2048u, 1u);
    }
}

static inline void q4_hc_ws_down_epi_slab(const q4_hc_ws_pipe_t *p, uint32_t k0i,
                                          uint32_t sl, uint32_t oslot,
                                          uint32_t wid, uint32_t nw) {
    const uint32_t m0      = sl * 64u;
    const uint32_t cur_k   = (p->s_tok - m0 > 64u) ? 64u : (p->s_tok - m0);
    const uint32_t n_m     = (cur_k > 32u) ? 2u : 1u;
    const uint32_t n_units = 4u * n_m;
    const uint32_t acc_fl  = (k0i > 0u) ? 1u : 0u;
    const size_t   op_b    = (size_t)n_m * 4096u;
    uint16_t      *tmp_o   = (uint16_t *)(p->ctx->worker_dq + (size_t)wid * 12288u);
    const float   *sx_s    = p->sx_down + m0;

    for (uint32_t unit = wid; unit < n_units; unit += nw) {
        const uint32_t bp = unit / n_m;
        const uint32_t mi = unit % n_m;
        const uint32_t n0 = bp << 6;
        const uint8_t *oc = p->v_out[oslot] + (size_t)bp * op_b + (size_t)mi * 4096u;
        q4_hmx_unpack_out_32x64_hf_v81(oc, tmp_o, 64u);
        const float   *sw = p->sw_down + (size_t)bp * 64u;
        const float   *sx = sx_s + (size_t)mi * 32u;
        const uint32_t mb = (mi == 0u) ? ((cur_k > 32u) ? 32u : cur_k) : (cur_k - 32u);
        for (uint32_t r = 0u; r < mb; ++r) {
            float *dst = p->lo_all + (size_t)(m0 + mi * 32u + r) * 256u + n0;
            q4_hvx_f16_unscale_64_v81(dst, tmp_o + (size_t)r * 64u, sw, sx[r], acc_fl);
        }
    }
}

static void q4_hc_ws_down_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_hc_ws_pipe_t *p = (q4_hc_ws_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;

    /* Copy all 8 tiles' FP16 sr scales once -> L1D DDR (0 scalar VTCM!). */
    const size_t tile_b = p->down_is_w4 ? 139264u : 270336u;
    const size_t sr_off = p->down_is_w4 ? 131072u : 262144u;
    for (uint32_t ti = wid; ti < 8u; ti += nw) {
        q4_hvx_memcpy_128b_v81(p->sr_ddr + (size_t)ti * 4096u,
                               p->w_down_src + (size_t)ti * tile_b + sr_off, 64u);
    }
    if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

    for (uint32_t k0i = 0u; k0i < 4u; ++k0i) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        q4_hc_ws_down_prep_4p(p, k0i, wid, nw, n_other, &seq);

        /* Prime slab 0 into aslot=0 */
        q4_hc_ws_down_prelude_slab(p, k0i, 0u, 0u, wid, nw);
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;

        for (uint32_t sl = 0u; sl < p->n_slabs; ++sl) {
            const uint32_t cur   = sl & 1u;
            const uint32_t nxt   = cur ^ 1u;
            const uint32_t cur_k = (p->s_tok - sl * 64u > 64u) ? 64u : (p->s_tok - sl * 64u);
            const uint32_t n_m   = (cur_k > 32u) ? 2u : 1u;
            int sub_rc = Q4_OK;

            if (wid == 0u) {
                q4_hc_ws_hmx_arg_t *ha = &p->hmx_args[cur];
                ha->act_base       = p->v_act[0] + (size_t)cur * 262144u;
                ha->wgt_base       = p->v_wgt;
                ha->out_base       = p->v_out[cur];
                ha->bias_id        = p->bias_id;
                ha->n_pairs        = 4u;
                ha->n_m            = n_m;
                ha->k_tile         = 2048u;
                ha->act_m_bytes    = 131072u;
                ha->wgt_pair_bytes = 262144u;
                ha->wgt_half_bytes = 131072u;
                ha->out_pair_bytes = (size_t)n_m * 4096u;
                ha->use_nop        = p->use_nop;
                sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_hc_ws_hmx_cb, ha);
            }
            if (sl > 0u) {
                q4_hc_ws_down_epi_slab(p, k0i, sl - 1u, nxt, wid, nw);
            }
            if (sl + 1u < p->n_slabs) {
                q4_hc_ws_down_prelude_slab(p, k0i, sl + 1u, nxt, wid, nw);
            }
            if (wid == 0u) {
                int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
            }
            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
        }
        /* Drain final slab epilogue */
        q4_hc_ws_down_epi_slab(p, k0i, p->n_slabs - 1u, (p->n_slabs - 1u) & 1u, wid, nw);
        if (k0i + 1u < 4u && n_other > 0u) {
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        }
    }
}

static void q4_hc_ws_up_act_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_hc_ws_pipe_t *p = (q4_hc_ws_pipe_t *)arg;
    const uint32_t tot_rp   = p->n_m32 * 16u;
    const int do_fw64       = (p->w_up->fwht_block_size == 64u) ? 1 : 0;
    const int do_fwref      = (p->w_up->fwht_block_size != 0u && !do_fw64) ? 1 : 0;
    float    *l1_row        = p->ctx->worker_dq + (size_t)wid * 12288u;
    uint16_t *l1_u16        = (uint16_t *)(l1_row + 512u); /* 1 KiB [2][256] */

    for (uint32_t rp = wid; rp < tot_rp; rp += nw) {
        const uint32_t mi    = rp >> 4;
        const uint32_t lpair = rp & 15u;
        const uint32_t t0    = mi * 32u + lpair * 2u;
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t t = t0 + s;
            uint16_t *u16_s  = l1_u16 + (size_t)s * 256u;
            if (t < p->s_tok) {
                memcpy(l1_row, p->lo_all + (size_t)t * 256u, 256u * sizeof(float));
                q4_hvx_vec_scale_f32_v81(l1_row, 0.25f, 256u);
                q4_hvx_silu_f32_v81(l1_row, l1_row, 256u);
                if (do_fw64) {
                    q4_fwht64_apply_hvx(l1_row, 256u, p->w_up->flags, p->w_up->fwht_seed);
                } else if (do_fwref) {
                    (void)q4_fwht_apply_ref(l1_row, 256u, p->w_up->fwht_block_size,
                                            p->w_up->flags, p->w_up->fwht_seed);
                }
                p->sx_up[t] = q4_hvx_f32_row_to_f16_scaled_v81(l1_row, u16_s, 256u);
            } else {
                memset(l1_row, 0, 256u * sizeof(float));
                (void)q4_hvx_f32_row_to_f16_scaled_v81(l1_row, u16_s, 256u);
                p->sx_up[t] = 0.0f;
            }
        }
        uint8_t *dst_bank = p->v_act[mi >> 5]; /* mi < 32 -> v_act[0], mi >= 32 -> v_act[1] */
        q4_hmx_pack_row_32xK_hf_pairs_v81(l1_u16,
                                          dst_bank + (size_t)(mi & 31u) * 16384u + (size_t)lpair * 128u,
                                          256u, 1u);
    }
}

static inline void q4_hc_ws_up_prep_32p(const q4_hc_ws_pipe_t *p, uint32_t si,
                                        uint32_t wid, uint32_t nw) {
    uint8_t  *wbase   = (uint8_t *)(p->ctx->worker_dq + (size_t)wid * 12288u);
    uint16_t *sr_pair = (uint16_t *)wbase;
    void     *kt_tmp  = (void *)(wbase + 512u);
    uint16_t *tmp_w   = (uint16_t *)(p->v_tmp_w + (size_t)wid * 32768u);
    const uint32_t sp0  = si * 32u;
    const size_t tile_b = p->up_is_w4 ? 4352u : 8448u;
    const size_t sr_off = p->up_is_w4 ? 4096u : 8192u;
    for (uint32_t bp = wid; bp < 32u; bp += nw) {
        const uint32_t gp    = sp0 + bp;
        const uint32_t tile0 = ((gp & 1u) * 128u) + (gp >> 1);
        const uint32_t tile1 = tile0 + 64u;
        const uint8_t *tp0   = p->w_up_src + (size_t)tile0 * tile_b;
        const uint8_t *tp1   = p->w_up_src + (size_t)tile1 * tile_b;
        q4_hvx_memcpy_128b_v81(sr_pair +   0u, tp0 + sr_off, 2u);
        q4_hvx_memcpy_128b_v81(sr_pair + 128u, tp1 + sr_off, 2u);
        float *sw = p->sw_up + (size_t)bp * 64u;
        if (p->up_is_w4) {
            for (uint32_t tr = 0u; tr < 32u; ++tr) {
                sw[tr] = q4_hvx_t32_w4_g64_to_f16_scaled_v81(
                             tp0 + (size_t)tr * 128u,
                             sr_pair + (size_t)tr * 4u,
                             tmp_w + (size_t)tr * 256u, 256u) * p->inv_sh_up;
                sw[32u + tr] = q4_hvx_t32_w4_g64_to_f16_scaled_v81(
                                   tp1 + (size_t)tr * 128u,
                                   sr_pair + 128u + (size_t)tr * 4u,
                                   tmp_w + (size_t)(32u + tr) * 256u, 256u) * p->inv_sh_up;
            }
        } else {
            for (uint32_t tr = 0u; tr < 32u; ++tr) {
                sw[tr] = q4_hvx_t32_q8_g64_to_f16_scaled_v81(
                             (const int8_t *)(tp0 + (size_t)tr * 256u),
                             sr_pair + (size_t)tr * 4u,
                             tmp_w + (size_t)tr * 256u, 256u) * p->inv_sh_up;
                sw[32u + tr] = q4_hvx_t32_q8_g64_to_f16_scaled_v81(
                                   (const int8_t *)(tp1 + (size_t)tr * 256u),
                                   sr_pair + 128u + (size_t)tr * 4u,
                                   tmp_w + (size_t)(32u + tr) * 256u, 256u) * p->inv_sh_up;
            }
        }
        uint8_t *wc_bp = p->v_wgt + (size_t)bp * 32768u;
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint16_t *src_h = tmp_w + (size_t)half * 32u * 256u;
            uint8_t *dst_h = wc_bp + (size_t)half * 16384u;
            for (uint32_t kc = 0u; kc < 4u; ++kc) {
                q4_hvx_pack_kt_32x64_crot_v81(src_h + (size_t)kc * 64u, 512u,
                                              dst_h + (size_t)kc * 4096u,
                                              dst_h + (size_t)kc * 4096u + 2048u, kt_tmp);
            }
        }
    }
}

static inline void q4_hc_ws_up_epi_16ti(const q4_hc_ws_pipe_t *p, uint32_t si,
                                        uint32_t sl, uint32_t oslot,
                                        uint32_t wid, uint32_t nw) {
    uint8_t  *wbase   = (uint8_t *)(p->ctx->worker_dq + (size_t)wid * 12288u);
    uint16_t *tmp_o01 = (uint16_t *)(wbase + 0u);     /* 4 KiB L1D */
    uint16_t *tmp_o23 = (uint16_t *)(wbase + 4096u);  /* 4 KiB L1D */
    float    *u_blk   = (float    *)(wbase + 8192u);  /* 16 KiB L1D [32][4][32] */
    float    *hn_blk  = (float    *)(wbase + 24576u); /* 16 KiB L1D [32][4][32] */
    const uint32_t m0      = sl * 64u;
    const uint32_t cur_k   = (p->s_tok - m0 > 64u) ? 64u : (p->s_tok - m0);
    const uint32_t n_m     = (cur_k > 32u) ? 2u : 1u;
    const size_t   op_b    = (size_t)n_m * 4096u;
    const uint32_t ti_base = si * 16u;

    for (uint32_t ti_off = wid; ti_off < 16u; ti_off += nw) {
        const uint32_t ti  = ti_base + ti_off;
        const uint32_t d0  = ti << 5;
        const uint32_t bp0 = ti_off * 2u;
        const uint32_t bp1 = bp0 + 1u;
        const float *sw01  = p->sw_up + (size_t)bp0 * 64u;
        const float *sw23  = p->sw_up + (size_t)bp1 * 64u;
        const uint8_t *oc01_base = p->v_out[oslot] + (size_t)bp0 * op_b;
        const uint8_t *oc23_base = p->v_out[oslot] + (size_t)bp1 * op_b;
        const HVX_Vector vw0 = *(const HVX_Vector *)(p->wn_eff + 0u * 2048u + d0);
        const HVX_Vector vw1 = *(const HVX_Vector *)(p->wn_eff + 1u * 2048u + d0);
        const HVX_Vector vw2 = *(const HVX_Vector *)(p->wn_eff + 2u * 2048u + d0);
        const HVX_Vector vw3 = *(const HVX_Vector *)(p->wn_eff + 3u * 2048u + d0);

        for (uint32_t mi = 0u; mi < n_m; ++mi) {
            const uint32_t mb = (mi == 0u) ? ((cur_k > 32u) ? 32u : cur_k) : (cur_k - 32u);
            q4_hmx_unpack_out_32x64_hf_v81(oc01_base + (size_t)mi * 4096u, tmp_o01, 64u);
            q4_hmx_unpack_out_32x64_hf_v81(oc23_base + (size_t)mi * 4096u, tmp_o23, 64u);
            const float *sx = p->sx_up + (size_t)(m0 + mi * 32u);
            for (uint32_t r = 0u; r < mb; ++r) {
                const uint32_t t = m0 + mi * 32u + r;
                q4_hvx_f16_unscale_64_v81(u_blk + (size_t)r * 128u +  0u,
                                          tmp_o01 + (size_t)r * 64u, sw01, sx[r], 0u);
                q4_hvx_f16_unscale_64_v81(u_blk + (size_t)r * 128u + 64u,
                                          tmp_o23 + (size_t)r * 64u, sw23, sx[r], 0u);
                const float *rt = p->R + (size_t)t * 8192u + d0;
                const float *ir = p->inv_rms + (size_t)t * 4u;
                uint32_t u0, u1, u2, u3;
                memcpy(&u0, &ir[0], 4); memcpy(&u1, &ir[1], 4);
                memcpy(&u2, &ir[2], 4); memcpy(&u3, &ir[3], 4);
                HVX_Vector *hd = (HVX_Vector *)(hn_blk + (size_t)r * 128u);
                HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(rt + 0u * 2048u), Q6_V_vsplat_R((int32_t)u0)));
                HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(rt + 1u * 2048u), Q6_V_vsplat_R((int32_t)u1)));
                HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(rt + 2u * 2048u), Q6_V_vsplat_R((int32_t)u2)));
                HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(rt + 3u * 2048u), Q6_V_vsplat_R((int32_t)u3)));
                hd[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, vw0));
                hd[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, vw1));
                hd[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, vw2));
                hd[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s3, vw3));
            }
            float *dst_m = p->mixed_out + (size_t)(m0 + mi * 32u) * 2048u + d0;
            q4_hvx_hc_mix4_contig32_batch_f32_v81(dst_m, hn_blk, u_blk, mb);
        }
    }
}

static void q4_hc_ws_up_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_hc_ws_pipe_t *p = (q4_hc_ws_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;

    for (uint32_t si = 0u; si < 4u; ++si) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        q4_hc_ws_up_prep_32p(p, si, wid, nw);
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;

        for (uint32_t sl = 0u; sl < p->n_slabs; ++sl) {
            const uint32_t cur    = sl & 1u;
            const uint32_t nxt    = cur ^ 1u;
            const uint32_t cur_k  = (p->s_tok - sl * 64u > 64u) ? 64u : (p->s_tok - sl * 64u);
            const uint32_t n_m    = (cur_k > 32u) ? 2u : 1u;
            const uint32_t mi_abs = sl * 2u;
            int sub_rc = Q4_OK;

            if (wid == 0u) {
                q4_hc_ws_hmx_arg_t *ha = &p->hmx_args[cur];
                ha->act_base       = p->v_act[mi_abs >> 5] + (size_t)(mi_abs & 31u) * 16384u;
                ha->wgt_base       = p->v_wgt;
                ha->out_base       = p->v_out[cur];
                ha->bias_id        = p->bias_id;
                ha->n_pairs        = 32u;
                ha->n_m            = n_m;
                ha->k_tile         = 256u;
                ha->act_m_bytes    = 16384u;
                ha->wgt_pair_bytes = 32768u;
                ha->wgt_half_bytes = 16384u;
                ha->out_pair_bytes = (size_t)n_m * 4096u;
                ha->use_nop        = p->use_nop;
                sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_hc_ws_hmx_cb, ha);
            }
            if (sl > 0u) {
                q4_hc_ws_up_epi_16ti(p, si, sl - 1u, nxt, wid, nw);
            }
            if (wid == 0u) {
                int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
            }
            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
        }
        q4_hc_ws_up_epi_16ti(p, si, p->n_slabs - 1u, (p->n_slabs - 1u) & 1u, wid, nw);
        if (si + 1u < 4u && n_other > 0u) {
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        }
    }
}

/* ============================================================================
 * Wave 3C-1B (HC-W3C): Single-Pass Dual-VTCM Full-K W8A8 mHC with VTCM FP16 hn!
 *   - w_down K_acc=2048 (4 blocks/pair = 1/stream, 4x fewer drains & quant calls!)
 *   - VTCM FP16 hn_slab[0..1] (2x512 KiB HVX-only banks -> 0 DDR hn_slab thrash!)
 *   - Fused 128-pair w_up submit (2 HMX submits/slab total!)
 *   - Per-quad fused ASM q4_hmx_hc_epi_mix4_quad32_f16hn_v81 -> L1D out_q4[4][2080]
 *     -> contiguous 8 KiB q4_hvx_memcpy_128b_v81 flush -> immediate prelude(sl+1, q)!
 * ============================================================================ */
typedef struct {
    const uint8_t *act_base;
    const uint8_t *wgt0_base;
    const uint8_t *wgt1_base;
    const uint8_t *bias_base;
    uint8_t       *out_base0;
    uint8_t       *out_base1;
    int            is_down;
    int            use_nop;
} q4_hc_w8a8_hmx_arg_t;

static void q4_hc_w8a8_hmx_cb(void *arg) {
    const q4_hc_w8a8_hmx_arg_t *ha = (const q4_hc_w8a8_hmx_arg_t *)arg;
    if (ha->is_down) {
        /* w_down: 4 pairs (0..1 in wgt0_base, 2..3 in wgt1_base) x 4 K_acc=2048 blocks */
        for (uint32_t bp = 0u; bp < 4u; ++bp) {
            const uint8_t *w_bank = (bp < 2u) ? ha->wgt0_base : ha->wgt1_base;
            const uint8_t *wc0    = w_bank + (size_t)(bp & 1u) * 524288u;
            const uint8_t *bc0    = ha->bias_base + (size_t)bp * 4096u;
            uint8_t       *ob0    = ha->out_base0 + (size_t)bp * 32768u;
            for (uint32_t bk = 0u; bk < 4u; ++bk) {
                const uint8_t *ac = ha->act_base + (size_t)bk * 131072u;
                const uint8_t *wc = wc0 + (size_t)bk * 131072u;
                const uint8_t *bc = bc0 + (size_t)bk * 1024u;
                uint8_t       *ob = ob0 + (size_t)bk * 8192u;
                if (ha->use_nop) {
                    q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81(ac, wc, ob, bc, 2048u);
                } else {
                    q4_hmx_gemm_64x64_k_u8s8_dual_v81(ac, wc, ob, bc, 2048u);
                }
            }
        }
    } else {
        /* Fused w_up: ALL 128 channel-interleaved pairs x K_acc=256 in 1 submit! */
        for (uint32_t bp = 0u; bp < 64u; ++bp) {
            const uint8_t *wc = ha->wgt0_base + (size_t)bp * 16384u;
            const uint8_t *bc = ha->bias_base + (size_t)bp * 1024u;
            uint8_t       *ob = ha->out_base0 + (size_t)bp * 8192u;
            if (ha->use_nop) {
                q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81(ha->act_base, wc, ob, bc, 256u);
            } else {
                q4_hmx_gemm_64x64_k_u8s8_dual_v81(ha->act_base, wc, ob, bc, 256u);
            }
        }
        for (uint32_t bp = 0u; bp < 64u; ++bp) {
            const uint8_t *wc = ha->wgt1_base + (size_t)bp * 16384u;
            const uint8_t *bc = ha->bias_base + 65536u + (size_t)bp * 1024u;
            uint8_t       *ob = ha->out_base1 + (size_t)bp * 8192u;
            if (ha->use_nop) {
                q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81(ha->act_base, wc, ob, bc, 256u);
            } else {
                q4_hmx_gemm_64x64_k_u8s8_dual_v81(ha->act_base, wc, ob, bc, 256u);
            }
        }
    }
}

typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t        *ctx;
    q4_dma_ctx_t           *dma;
    float                  *R;
    const float            *prev_bo;
    const float            *prev_bo2;
    const float            *prev_hp;
    const q4_tensor_view_t *w_norm;
    const q4_tensor_view_t *w_inj;
    float                  *wn_eff;
    uint16_t               *w_inj_c;       /* [4][4][2048] stream-major f16shuff w_inj (64 KiB L2-hot!) */
    const uint32_t         *dn_sign_mask;  /* precomputed [64] FWHT64 sign mask for w_down (or NULL) */
    const uint32_t         *up_sign_mask;  /* precomputed [64] FWHT64 sign mask for w_up (or NULL) */
    const q4_tensor_view_t *w_down;
    const q4_tensor_view_t *w_up;
    float                  *mixed_out;
    float                  *hp_out;
    uint8_t                *v_wdn[2];
    uint8_t                *v_wup[2];
    uint8_t                *v_act_dn;
    uint8_t                *v_out_dn;
    uint8_t                *v_out_up[2];
    uint32_t               *v_bias_up;
    uint32_t               *v_bias_dn;
    uint8_t                *v_act_up;
    uint16_t               *v_hn_tok[2][64]; /* 2 x 64 x 16 KiB ping-pong VTCM f16shuff hn slabs! */
    float                  *sc_wdn;
    float                  *sc_wup;
    float                  *sx_dn;
    float                  *sx_up[2];
    size_t                  tb_dn;
    size_t                  tb_up;
    uint32_t                s_tok;
    uint32_t                n_slabs;
    float                   eps;
    float                   inv_sh_dn;
    float                   inv_sh_up;
    float                   inv_sh_inj;
    int                     plus_one;
    int                     wn_ready;
    int                     has_winj;
    int                     mixed_128b;
    int                     udma_dn;
    int                     udma_up;
    int                     srcv_dn;
    int                     srcv_up;
    int                     use_nop;
    int                     hmx_err;
    q4_hc_w8a8_hmx_arg_t    hmx_args[2];
    q4_submk_barrier_t      bar;
} q4_hc_w8a8_pipe_t;

/* Wave 4A (W4A-1): 1-stream-at-a-time (8 KiB L1D-hot!) fused hc_write + RMSNorm + VTCM f16shuff
 * archive + maxabs + native f16shuff dot4 + hoisted-sign FWHT64+maxabs + single-pass U8 quant! */
static inline void q4_hc_w8a8_prelude_quad(q4_hc_w8a8_pipe_t *p, uint32_t sl,
                                           uint32_t hn_slot, uint32_t q, uint32_t wid) {
    const uint32_t m0       = sl * 64u;
    const uint32_t cur_k    = (p->s_tok - m0 > 64u) ? 64u : (p->s_tok - m0);
    const int      do_write = ((p->prev_bo || p->prev_bo2) && p->prev_hp) ? 1 : 0;
    const int      dn_fw64  = (p->w_down->fwht_block_size == 64u) ? 1 : 0;
    const float    inv_2k   = 1.0f / 2048.0f;
    const float    k_inj    = p->inv_sh_inj * 0.25f;
    const uint32_t r0       = q * 4u;
    float         *wbase    = p->ctx->worker_dq + (size_t)wid * 12288u;
    float         *l1_hn_c  = wbase;                       /* 8 KiB L1D-hot [2048] */
    uint8_t       *u8_q4_c  = (uint8_t *)(wbase + 2048u);  /* 8 KiB L1D-hot [4][2048] */

    float inj4_q[4][4];
    if (p->has_winj) {
        memset(inj4_q, 0, sizeof(inj4_q));
    }

    for (uint32_t c = 0u; c < 4u; ++c) {
        const float    *wn_c   = p->wn_eff + (size_t)c * 2048u;
        const uint16_t *winj_c = p->has_winj ? (p->w_inj_c + (size_t)c * 8192u) : NULL;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t lt = r0 + k;
            uint8_t *u8_k     = u8_q4_c + (size_t)k * 2048u;
            if (lt < cur_k) {
                const uint32_t t = m0 + lt;
                float    *rt_c   = p->R + (size_t)t * 8192u + (size_t)c * 2048u;
                uint16_t *v_hn_c = p->v_hn_tok[hn_slot][lt] + (size_t)c * 2048u;
                float amax = 0.0f;
                float *hn_out_p = dn_fw64 ? NULL : l1_hn_c;
                if (do_write) {
                    const float g_c = p->prev_hp[(size_t)t * 4u + c];
                    if (p->prev_bo && p->prev_bo2) {
                        q4_hc_w1_rms_f16_arg_t wa = {
                            hn_out_p, v_hn_c, rt_c,
                            p->prev_bo  + (size_t)t * 2048u,
                            p->prev_bo2 + (size_t)t * 2048u,
                            wn_c, 2048u, g_c, inv_2k, p->eps
                        };
                        amax = q4_hvx_hc_write1_add2_rmsnorm_f16shuff_v81(&wa);
                    } else {
                        const float *bo = p->prev_bo ? p->prev_bo : p->prev_bo2;
                        q4_hc_w1_rms_f16_arg_t wa = {
                            hn_out_p, v_hn_c, rt_c,
                            bo + (size_t)t * 2048u, NULL,
                            wn_c, 2048u, g_c, inv_2k, p->eps
                        };
                        amax = q4_hvx_hc_write1_rmsnorm_f16shuff_v81(&wa);
                    }
                } else {
                    q4_hc_w1_rms_f16_arg_t wa = {
                        hn_out_p, v_hn_c, rt_c, NULL, NULL,
                        wn_c, 2048u, 0.0f, inv_2k, p->eps
                    };
                    amax = q4_hvx_rmsnorm_f16shuff_v81(&wa);
                }
                if (winj_c && dn_fw64) {
                    /* Wave 2B-2 (MobiInfer#220 / Strata#10533): Single-pass w_inj dot4 + FWHT64 + U8
                     * reading VTCM v_hn_c ONCE (-2.59 GB VTCM traffic at P=2000)! */
                    q4_hc_fwht_inj4_arg_t fa = {
                        u8_k, v_hn_c, winj_c, p->dn_sign_mask, 32u,
                        &p->sx_dn[(size_t)lt * 4u + c],
                        (uint16_t *)l1_hn_c,
                        inj4_q[k]
                    };
                    q4_hvx_fwht64_sign_inj4_f16shuff_to_u8_v81(&fa);
                } else {
                    if (winj_c) {
                        float d4[4];
                        q4_hvx_dot4_f16_f16shuff_v81(winj_c, v_hn_c, 2048u, d4);
                        inj4_q[k][0] += d4[0];
                        inj4_q[k][1] += d4[1];
                        inj4_q[k][2] += d4[2];
                        inj4_q[k][3] += d4[3];
                    }
                    if (dn_fw64) {
                        q4_hvx_fwht64_sign_f16shuff_to_u8_v81(u8_k, v_hn_c, p->dn_sign_mask, 32u,
                                                              &p->sx_dn[(size_t)lt * 4u + c],
                                                              (uint16_t *)l1_hn_c);
                    } else {
                        q4_hmx_quant_act_u8_given_amax_v81(l1_hn_c, 2048u, u8_k,
                                                           &p->sx_dn[(size_t)lt * 4u + c], amax);
                    }
                }
            } else {
                memset(u8_k, 0x80, 2048u);
                p->sx_dn[(size_t)lt * 4u + c] = 0.0f;
            }
        }
        /* Direct L1D->VTCM pack for stream c's K_acc=2048 block! */
        q4_hmx_pack_act_quad_u8_v81(u8_q4_c,
                                    p->v_act_dn + (size_t)c * 131072u + (size_t)q * 128u, 2048u);
    }

    if (p->has_winj) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t lt = r0 + k;
            if (lt < cur_k) {
                float *hp = p->hp_out + (size_t)(m0 + lt) * 4u;
                hp[0] = 2.0f * q4_hc_ws_sigmoid_f32(inj4_q[k][0] * k_inj);
                hp[1] = 2.0f * q4_hc_ws_sigmoid_f32(inj4_q[k][1] * k_inj);
                hp[2] = 2.0f * q4_hc_ws_sigmoid_f32(inj4_q[k][2] * k_inj);
                hp[3] = 2.0f * q4_hc_ws_sigmoid_f32(inj4_q[k][3] * k_inj);
            }
        }
    }
}

static inline void q4_hc_w8a8_dn_epi_pack_up(q4_hc_w8a8_pipe_t *p, uint32_t sl,
                                             uint32_t up_slot, uint32_t wid, uint32_t nw) {
    const uint32_t m0      = sl * 64u;
    const uint32_t cur_k   = (p->s_tok - m0 > 64u) ? 64u : (p->s_tok - m0);
    const int      up_fw64 = (p->w_up->fwht_block_size == 64u) ? 1 : 0;
    float   *sx_up = p->sx_up[up_slot];
    uint8_t *wbase = (uint8_t *)(p->ctx->worker_dq + (size_t)wid * 12288u);
    float   *lo_q4 = (float   *)wbase;             /* 4 KiB [4][256] L1D-hot! */
    uint8_t *u8_q4 = (uint8_t *)(wbase + 4096u);   /* 1 KiB [4][256] L1D-hot! */

    for (uint32_t q = wid; q < 16u; q += nw) {
        const uint32_t r0 = q * 4u;
        if (r0 >= cur_k) {
            memset(u8_q4, 0x80, 1024u);
            for (uint32_t k = 0u; k < 4u; ++k) sx_up[r0 + k] = 0.0f;
            q4_hmx_pack_act_quad_u8_v81(u8_q4, p->v_act_up + (size_t)q * 128u, 256u);
            continue;
        }
        const float *sx_ptrs[4];
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t lt = r0 + k;
            sx_ptrs[k] = p->sx_dn + (size_t)((lt < cur_k) ? lt : r0) * 4u;
        }
        for (uint32_t bp = 0u; bp < 4u; ++bp) {
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t n_col = bp * 64u + half * 32u;
                float *y_ptrs[4];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    y_ptrs[k] = (r0 + k < cur_k) ? (lo_q4 + (size_t)k * 256u + n_col) : NULL;
                }
                const uint8_t *out_p = p->v_out_dn + (size_t)bp * 32768u
                                     + (size_t)half * 4096u + (size_t)q * 128u;
                const float   *sc_p  = p->sc_wdn + (size_t)bp * 256u + (size_t)half * 32u;
                q4_hmx_epi_u8s8_quad_half_f32_v81(out_p, sc_p, sx_ptrs, y_ptrs, 4u);
            }
        }
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t lt = r0 + k;
            if (lt < cur_k) {
                float *lr = lo_q4 + (size_t)k * 256u;
                q4_hvx_vec_scale_f32_v81(lr, 0.25f, 256u);
                q4_hvx_silu_f32_v81(lr, lr, 256u);
                if (up_fw64) {
                    const float amax = q4_hvx_fwht64_sign_maxabs_f32_v81(lr, lr, p->up_sign_mask, 4u);
                    q4_hmx_quant_act_u8_given_amax_v81(lr, 256u, u8_q4 + (size_t)k * 256u,
                                                       &sx_up[lt], amax);
                } else {
                    q4_hmx_quant_act_u8_nosum_v81(lr, 256u, u8_q4 + (size_t)k * 256u, &sx_up[lt]);
                }
            } else {
                memset(u8_q4 + (size_t)k * 256u, 0x80, 256u);
                sx_up[lt] = 0.0f;
            }
        }
        q4_hmx_pack_act_quad_u8_v81(u8_q4, p->v_act_up + (size_t)q * 128u, 256u);
    }
}

/* Wave 4A (W4A-1): Single-call direct-to-mixed_out 64-lane FP16-sigmoid + vmpy.hf epilogue! */
static inline void q4_hc_w8a8_up_epi_mix4_quad(const q4_hc_w8a8_pipe_t *p, uint32_t sl,
                                               uint32_t hn_slot, uint32_t q, uint32_t wid) {
    const uint32_t m0    = sl * 64u;
    const uint32_t cur_k = (p->s_tok - m0 > 64u) ? 64u : (p->s_tok - m0);
    const uint32_t r0    = q * 4u;
    if (r0 >= cur_k) return;
    const uint32_t nt_q  = (cur_k - r0 > 4u) ? 4u : (cur_k - r0);
    float         *pad_w = p->ctx->worker_dq + (size_t)wid * 12288u; /* 8 KiB scratch for tail pad */

    q4_hc_epi2048_arg_t ea;
    ea.out_up0 = p->v_out_up[0] + (size_t)q * 128u;
    ea.out_up1 = p->v_out_up[1] + (size_t)q * 128u;
    ea.sc_wup  = p->sc_wup;
    ea.sx_q4   = p->sx_up[hn_slot] + r0;
    for (uint32_t k = 0u; k < 4u; ++k) {
        if (k < nt_q) {
            ea.hn_tok[k]  = p->v_hn_tok[hn_slot][r0 + k];
            ea.dst_tok[k] = p->mixed_out + (size_t)(m0 + r0 + k) * 2048u;
        } else {
            ea.hn_tok[k]  = p->v_hn_tok[hn_slot][r0];
            ea.dst_tok[k] = pad_w;
        }
    }
    q4_hmx_hc_epi_mix4_quad2048_f16shuff_v81(&ea);
}

static void q4_hc_w8a8_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_hc_w8a8_pipe_t *p = (q4_hc_w8a8_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;

    const uint32_t ti_chk_dn = p->udma_dn ? ((p->tb_dn <= 262144u) ? 4u : 2u) : 8u;
    const uint32_t n_chk_dn  = (8u + ti_chk_dn - 1u) / ti_chk_dn;
    const uint32_t ti_chk_up = p->udma_up
        ? ((p->tb_up <= 4096u) ? 128u : ((p->tb_up <= 8192u) ? 64u : 48u))
        : 256u;
    const uint32_t n_chk_up  = (256u + ti_chk_up - 1u) / ti_chk_up;

    /* Kick off w_down chunk-0 uDMA FIRST, overlapped with parallel wn_eff + f16shuff w_inj prep! */
    if (p->udma_dn && wid == 0u) {
        (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_wup[0], p->w_down->data,
                                   ti_chk_dn * (uint32_t)p->tb_dn, 1);
    }
    if (!p->wn_ready) {
        const uint32_t one_u = 0x3F800000u;
        const HVX_Vector v_one = Q6_V_vsplat_R((int32_t)one_u);
        if (p->w_norm && p->w_norm->data && p->w_norm->qtype == Q4_QT_F32) {
            const uint8_t *ws = p->w_norm->data;
            if (p->plus_one) {
                for (uint32_t vi = wid; vi < 256u; vi += nw) {
                    HVX_Vector vx;
                    memcpy(&vx, ws + (size_t)vi * 128u, 128u);
                    *(HVX_Vector *)((uint8_t *)p->wn_eff + (size_t)vi * 128u) =
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vx, v_one));
                }
            } else {
                for (uint32_t vi = wid; vi < 256u; vi += nw) {
                    memcpy((uint8_t *)p->wn_eff + (size_t)vi * 128u, ws + (size_t)vi * 128u, 128u);
                }
            }
        } else {
            for (uint32_t vi = wid; vi < 256u; vi += nw) {
                *(HVX_Vector *)((uint8_t *)p->wn_eff + (size_t)vi * 128u) = v_one;
            }
        }
    }
    if (p->has_winj) {
        const uint16_t *ws_inj = (const uint16_t *)p->w_inj->data;
        for (uint32_t task = wid; task < 16u; task += nw) {
            const uint32_t c = task >> 2;
            const uint32_t r = task & 3u;
            const uint8_t *src = (const uint8_t *)(ws_inj + (size_t)r * 8192u + (size_t)c * 2048u);
            uint8_t       *dst = (uint8_t *)(p->w_inj_c + ((size_t)c * 4u + r) * 2048u);
            for (uint32_t vi = 0u; vi < 32u; ++vi) {
                HVX_Vector vw;
                memcpy(&vw, src + (size_t)vi * 128u, 128u);
                *(HVX_Vector *)(dst + (size_t)vi * 128u) = Q6_Vh_vshuff_Vh(vw);
            }
        }
    }
    if (p->udma_dn && wid == 0u) {
        (void)q4_dma_wait_all(p->dma);
    }
    if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

    /* 1x Setup A: Unpack w_down (8 tiles x 4 K_acc=2048 blocks -> 2 MiB v_wdn[0..1]).
     * Ping-pongs raw tiles through idle v_wup[0..1], and prefetches w_up chunk-0 into idle
     * v_out_up[0] on the last chunk so Setup B begins with 0 uDMA wait stall! */
    for (uint32_t ci = 0u; ci < n_chk_dn; ++ci) {
        const uint32_t ti0   = ci * ti_chk_dn;
        const uint32_t cur_t = (8u - ti0 > ti_chk_dn) ? ti_chk_dn : (8u - ti0);
        int dma_issued = 0;
        if (wid == 0u) {
            if (p->udma_dn && ci + 1u < n_chk_dn) {
                const uint32_t nti0 = (ci + 1u) * ti_chk_dn;
                const uint32_t nct  = (8u - nti0 > ti_chk_dn) ? ti_chk_dn : (8u - nti0);
                (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_wup[(ci + 1u) & 1u],
                                           p->w_down->data + (size_t)nti0 * p->tb_dn,
                                           nct * (uint32_t)p->tb_dn, 1);
                dma_issued = 1;
            } else if (p->udma_up && ci + 1u == n_chk_dn) {
                (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_out_up[0], p->w_up->data,
                                           ti_chk_up * (uint32_t)p->tb_up, 1);
                dma_issued = 1;
            }
        }
        const uint8_t *w_src = p->udma_dn ? p->v_wup[ci & 1u]
                                          : (p->w_down->data + (size_t)ti0 * p->tb_dn);
        const int      in_v  = p->udma_dn ? 1 : p->srcv_dn;
        const uint32_t tot   = cur_t * 4u;
        for (uint32_t task = wid; task < tot; task += nw) {
            const uint32_t lt   = task >> 2;
            const uint32_t bk   = task & 3u;
            const uint32_t ti   = ti0 + lt;
            const uint32_t bp   = ti >> 1;
            const uint32_t half = ti & 1u;
            uint8_t *w_bank     = p->v_wdn[bp >> 1];
            q4_pipe_prep_w_kblk_s8_tile(
                p->ctx, p->w_down->qtype, p->inv_sh_dn,
                w_src + (size_t)lt * p->tb_dn, p->tb_dn, in_v,
                8192u, bk * 2048u, 2048u,
                w_bank + (size_t)(bp & 1u) * 524288u + (size_t)bk * 131072u + (size_t)half * 65536u,
                p->v_bias_dn + (size_t)bp * 1024u + (size_t)bk * 256u + (size_t)half * 128u,
                p->sc_wdn    + (size_t)bp * 256u  + (size_t)bk * 64u  + (size_t)half * 32u,
                wid);
        }
        if (dma_issued) {
            (void)q4_dma_wait_all(p->dma);
        }
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
    }

    /* 1x Setup B: Unpack w_up (256 tiles x K_acc=256 -> channel-interleaved 2 MiB v_wup[0..1]).
     * Chunk 0 is already resident in v_out_up[0] from Setup A's final overlapped prefetch! */
    for (uint32_t ci = 0u; ci < n_chk_up; ++ci) {
        const uint32_t ti0   = ci * ti_chk_up;
        const uint32_t cur_t = (256u - ti0 > ti_chk_up) ? ti_chk_up : (256u - ti0);
        if (p->udma_up && ci + 1u < n_chk_up && wid == 0u) {
            const uint32_t nti0 = (ci + 1u) * ti_chk_up;
            const uint32_t nct  = (256u - nti0 > ti_chk_up) ? ti_chk_up : (256u - nti0);
            (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_out_up[(ci + 1u) & 1u],
                                       p->w_up->data + (size_t)nti0 * p->tb_up,
                                       nct * (uint32_t)p->tb_up, 1);
        }
        const uint8_t *w_src = p->udma_up ? p->v_out_up[ci & 1u]
                                          : (p->w_up->data + (size_t)ti0 * p->tb_up);
        const int      in_v  = p->udma_up ? 1 : p->srcv_up;
        for (uint32_t lt = wid; lt < cur_t; lt += nw) {
            const uint32_t src_ti = ti0 + lt;
            const uint32_t c      = src_ti >> 6;
            const uint32_t g_d    = (src_ti >> 1) & 31u;
            const uint32_t half   = src_ti & 1u;
            const uint32_t bank   = g_d >> 4;
            const uint32_t bp_loc = (g_d & 15u) * 4u + c;
            const uint32_t bp_abs = g_d * 4u + c;
            q4_pipe_prep_w_kblk_s8_tile(
                p->ctx, p->w_up->qtype, p->inv_sh_up,
                w_src + (size_t)lt * p->tb_up, p->tb_up, in_v,
                256u, 0u, 256u,
                p->v_wup[bank] + (size_t)bp_loc * 16384u + (size_t)half * 8192u,
                p->v_bias_up   + (size_t)bp_abs * 256u   + (size_t)half * 128u,
                p->sc_wup      + (size_t)bp_abs * 64u    + (size_t)half * 32u,
                wid);
        }
        if (p->udma_up && ci + 1u < n_chk_up && wid == 0u) {
            (void)q4_dma_wait_all(p->dma);
        }
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
    }

    /* Prime slab 0 prelude into VTCM v_act_dn + v_hn_tok[0] */
    for (uint32_t q = wid; q < 16u; q += nw) {
        q4_hc_w8a8_prelude_quad(p, 0u, 0u, q, wid);
    }
    if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

    /* Wave 3D (W3D-1a): Overlapped 64-tok Slab Loop!
     *   Phase 1: HMX_w_down(sl) || HVX up_epi_mix4(sl-1, prev)
     *   Phase 2: HVX dn_epi_pack_up(sl, cur)
     *   Phase 3: HMX_w_up(sl)   || HVX prelude(sl+1, nxt) */
    for (uint32_t sl = 0u; sl < p->n_slabs; ++sl) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
        const uint32_t cur  = sl & 1u;
        const uint32_t prev = cur ^ 1u;
        int sub_rc = Q4_OK;

        /* Phase 1: HMX_w_down(sl) [Thread 9] || HVX up_epi_mix4(sl-1, prev) [Threads 0..7] */
        if (wid == 0u) {
            q4_hc_w8a8_hmx_arg_t *ha = &p->hmx_args[0];
            ha->act_base  = p->v_act_dn;
            ha->wgt0_base = p->v_wdn[0];
            ha->wgt1_base = p->v_wdn[1];
            ha->bias_base = (const uint8_t *)p->v_bias_dn;
            ha->out_base0 = p->v_out_dn;
            ha->out_base1 = NULL;
            ha->is_down   = 1;
            ha->use_nop   = p->use_nop;
            sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_hc_w8a8_hmx_cb, ha);
        }
        if (sl > 0u) {
            for (uint32_t q = wid; q < 16u; q += nw) {
                q4_hc_w8a8_up_epi_mix4_quad(p, sl - 1u, prev, q, wid);
            }
        }
        if (wid == 0u) {
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
            if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
        }
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;

        /* Phase 2: HVX dn_epi_pack_up(sl, cur) (tiny 64x256 -> v_act_up) */
        q4_hc_w8a8_dn_epi_pack_up(p, sl, cur, wid, nw);
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

        /* Phase 3: HMX_w_up(sl) [Thread 9] || HVX prelude(sl+1, prev) [Threads 0..7]!
         * Safe: v_act_dn & v_hn_tok[prev] are free since Barrier 1, sx_dn free since Barrier 2! */
        sub_rc = Q4_OK;
        if (wid == 0u) {
            q4_hc_w8a8_hmx_arg_t *ha = &p->hmx_args[1];
            ha->act_base  = p->v_act_up;
            ha->wgt0_base = p->v_wup[0];
            ha->wgt1_base = p->v_wup[1];
            ha->bias_base = (const uint8_t *)p->v_bias_up;
            ha->out_base0 = p->v_out_up[0];
            ha->out_base1 = p->v_out_up[1];
            ha->is_down   = 0;
            ha->use_nop   = p->use_nop;
            sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_hc_w8a8_hmx_cb, ha);
        }
        if (sl + 1u < p->n_slabs) {
            for (uint32_t q = wid; q < 16u; q += nw) {
                q4_hc_w8a8_prelude_quad(p, sl + 1u, prev, q, wid);
            }
        }
        if (wid == 0u) {
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
            if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
        }
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
    }

    /* Final epilogue: up_epi_mix4(n_slabs - 1) */
    {
        const uint32_t last = p->n_slabs - 1u;
        for (uint32_t q = wid; q < 16u; q += nw) {
            q4_hc_w8a8_up_epi_mix4_quad(p, last, last & 1u, q, wid);
        }
    }
}

static int q4_hc_read_ws_w8a8_hmx_ex(q4_engine_ctx_t *ctx, float *R, uint32_t s_tok,
                                     const float *prev_bo, const float *prev_bo2,
                                     const float *prev_hp,
                                     const q4_tensor_view_t *w_norm,
                                     const q4_tensor_view_t *w_down,
                                     const q4_tensor_view_t *w_inj,
                                     const q4_tensor_view_t *w_up,
                                     float eps, int plus_one, uint32_t step_flags,
                                     float *mixed_out, float *hp_out) {
    if (ctx->hmx_i8_verified < 0) return 0;
    if (w_up->fwht_block_size != 0u && w_up->fwht_block_size != 64u) return 0;
    if (ctx->buf_qkvz_pool_elems < 35000u) return 0; /* need 137.2 KiB L2-hot scratch */
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->overlay_base || vtcm->overlay_bytes < 7968u * 1024u) return 0;
    q4_hc_ws_w8a8_vtcm_layout_t vlay;
    if (!q4_hc_ws_w8a8_plan_vtcm(&vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes)) return 0;

    q4_vtcm_preload_drain(ctx);
    const uint64_t hmx_c0 = q4_read_pcycles();
    if (ctx->hmx_i8_verified == 0) {
        float se_err = 0.0f;
        uint32_t se_fmask = 0u;
        int src = q4_pipe_i8_selftest_vtcm_ex(ctx->sess, vtcm, &se_err, &se_fmask);
        if (src == Q4_OK && se_fmask == 0u) {
            ctx->hmx_i8_verified = 1;
        } else {
            ctx->hmx_i8_verified = -1;
            return 0;
        }
    }

    /* 134.0 KiB 100% L2-hot scratch in buf_qkvz (128B aligned; includes hoisted FWHT64 sign masks!). */
    uintptr_t dp_raw    = ((uintptr_t)ctx->buf_qkvz + 127u) & ~(uintptr_t)127u;
    uint8_t  *dp        = (uint8_t *)dp_raw;
    float    *wn_eff    = (float    *)(dp +      0u); /* 32 KiB */
    float    *sc_wdn    = (float    *)(dp +  32768u); /*  4 KiB (4p x 4bk x 64 f32) */
    float    *sc_wup    = (float    *)(dp +  36864u); /* 32 KiB (128p x 64 f32) */
    float    *sx_dn     = (float    *)(dp +  69632u); /*  1 KiB (64t x 4bk f32) */
    float    *sx_up0    = (float    *)(dp +  70656u); /* 256 B  (64t f32) */
    float    *sx_up1    = (float    *)(dp +  70912u); /* 256 B  (64t f32) */
    uint16_t *w_inj_c   = (uint16_t *)(dp +  71168u); /* 64 KiB stream-major f16shuff [4][4][2048] */
    uint32_t *dn_sm_buf = (uint32_t *)(dp + 136704u); /* 256 B  128B-aligned FWHT64 mask (w_down) */
    uint32_t *up_sm_buf = (uint32_t *)(dp + 136960u); /* 256 B  128B-aligned FWHT64 mask (w_up) */

    int wn_ready = 0;
    if (w_norm && w_norm->data && w_norm->qtype != Q4_QT_F32) {
        q4_tensor_load_f32(w_norm, wn_eff, 8192u);
        if (plus_one) {
            for (uint32_t i = 0u; i < 8192u; ++i) wn_eff[i] += 1.0f;
        }
        wn_ready = 1;
    }

    const int has_winj = (hp_out && w_inj && w_inj->data) ? 1 : 0;

    q4_dma_ctx_t *dma = q4_session_dma(ctx->sess);
    const int dn_ddr  = q4_ptr_is_ddr(vtcm, w_down->data);
    const int up_ddr  = q4_ptr_is_ddr(vtcm, w_up->data);
    const int udma_ok = (dma && dma->udma_enabled) ? 1 : 0;

    q4_hc_w8a8_pipe_t p;
    memset(&p, 0, sizeof(p));
    p.ctx          = ctx;
    p.dma          = dma;
    p.R            = R;
    p.prev_bo      = prev_bo;
    p.prev_bo2     = prev_bo2;
    p.prev_hp      = prev_hp;
    p.w_norm       = w_norm;
    p.w_inj        = w_inj;
    p.wn_eff       = wn_eff;
    p.w_inj_c      = w_inj_c;
    p.dn_sign_mask = (w_down->fwht_block_size == 64u)
        ? q4_fwht64_fill_sign_mask(w_down->flags, w_down->fwht_seed, dn_sm_buf) : NULL;
    p.up_sign_mask = (w_up->fwht_block_size == 64u)
        ? q4_fwht64_fill_sign_mask(w_up->flags, w_up->fwht_seed, up_sm_buf) : NULL;
    p.w_down       = w_down;
    p.w_up         = w_up;
    p.mixed_out    = mixed_out;
    p.hp_out       = hp_out;
    p.v_wdn[0]     = vtcm->overlay_base + vlay.off_wdn[0];
    p.v_wdn[1]     = vtcm->overlay_base + vlay.off_wdn[1];
    p.v_wup[0]     = vtcm->overlay_base + vlay.off_wup[0];
    p.v_wup[1]     = vtcm->overlay_base + vlay.off_wup[1];
    p.v_act_dn     = vtcm->overlay_base + vlay.off_act_dn;
    p.v_out_dn     = vtcm->overlay_base + vlay.off_out_dn;
    p.v_out_up[0]  = vtcm->overlay_base + vlay.off_out_up[0];
    p.v_out_up[1]  = vtcm->overlay_base + vlay.off_out_up[1];
    p.v_bias_up    = (uint32_t *)(vtcm->overlay_base + vlay.off_bias_up);
    p.v_bias_dn    = (uint32_t *)(vtcm->overlay_base + vlay.off_bias_dn);
    p.v_act_up     = vtcm->overlay_base + vlay.off_act_up;
    for (uint32_t s = 0u; s < 2u; ++s) {
        for (uint32_t t = 0u; t < 64u; ++t) {
            p.v_hn_tok[s][t] = (uint16_t *)(vtcm->overlay_base + vlay.off_hn_tok[s][t]);
        }
    }
    p.sc_wdn       = sc_wdn;
    p.sc_wup       = sc_wup;
    p.sx_dn        = sx_dn;
    p.sx_up[0]     = sx_up0;
    p.sx_up[1]     = sx_up1;
    p.tb_dn        = q4_tile32_bytes(w_down->qtype, 8192u);
    p.tb_up        = q4_tile32_bytes(w_up->qtype,    256u);
    p.s_tok        = s_tok;
    p.n_slabs      = (s_tok + 63u) >> 6;
    p.eps          = eps;
    p.inv_sh_dn    = q4_exp2_neg(w_down->scale_exp_bias);
    p.inv_sh_up    = q4_exp2_neg(w_up->scale_exp_bias);
    p.inv_sh_inj   = has_winj ? q4_exp2_neg(w_inj->scale_exp_bias) : 1.0f;
    p.plus_one     = plus_one;
    p.wn_ready     = wn_ready;
    p.has_winj     = has_winj;
    p.mixed_128b   = (((uintptr_t)mixed_out & 127u) == 0u) ? 1 : 0;
    p.udma_dn      = (udma_ok && dn_ddr && (p.tb_dn & 127u) == 0u) ? 1 : 0;
    p.udma_up      = (udma_ok && up_ddr && (p.tb_up & 127u) == 0u) ? 1 : 0;
    p.srcv_dn      = dn_ddr ? 0 : 1;
    p.srcv_up      = up_ddr ? 0 : 1;
    p.use_nop      = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    p.hmx_err      = Q4_OK;
    q4_submk_barrier_init(&p.bar);

    if (q4_session_n_workers(ctx->sess) > 1u) {
        q4_pool_dispatch(ctx->sess, q4_hc_w8a8_worker, &p);
    } else {
        q4_hc_w8a8_worker(&p, 0u, 1u);
    }
    if (p.udma_dn || p.udma_up) {
        (void)q4_dma_wait_all(dma);
    }
    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
    return (p.hmx_err == Q4_OK) ? 1 : 0;
}

__attribute__((noinline))
int q4_hc_read_ws_q8_hmx_ex(q4_engine_ctx_t *ctx, float *R, uint32_t s_tok,
                            const float *prev_bo, const float *prev_bo2,
                            const float *prev_hp,
                            const q4_tensor_view_t *w_norm,
                            const q4_tensor_view_t *w_down,
                            const q4_tensor_view_t *w_inj,
                            const q4_tensor_view_t *w_up,
                            float eps, int plus_one, uint32_t step_flags,
                            float *mixed_out, float *hp_out) {
    if (!ctx || !R || !mixed_out || !w_down || !w_down->data || !w_up || !w_up->data) return 0;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) return 0;
    if (ctx->dma_busy_moe || !q4_session_hmx_available(ctx->sess)) return 0;
    if (s_tok <= 64u || s_tok > Q4_TWO_PASS_MAX_STOK) return 0;
    if ((w_down->qtype != Q4_QT_HVX_Q8_G64 && w_down->qtype != Q4_QT_HVX_W4_G64) ||
        w_down->layout_mode != Q4_LAYOUT_HVX_TILE32 ||
        w_down->k_cols != 8192u || w_down->n_rows != 256u || w_down->scale_exp_bias < 0) return 0;
    if ((w_up->qtype != Q4_QT_HVX_Q8_G64 && w_up->qtype != Q4_QT_HVX_W4_G64) ||
        w_up->layout_mode != Q4_LAYOUT_HVX_TILE32 ||
        w_up->k_cols != 256u || w_up->n_rows != 8192u || w_up->scale_exp_bias < 0) return 0;
    if (w_down->fwht_block_size != 0u && w_down->fwht_block_size != 64u) return 0;
    if (hp_out && w_inj && w_inj->data &&
        (w_inj->qtype != Q4_QT_F16 || w_inj->fwht_block_size != 0u || ((uintptr_t)w_inj->data & 127u) != 0u)) {
        return 0;
    }
    if (!ctx->worker_dq || !ctx->buf_qkvz || ctx->buf_qkvz_pool_elems < 589824u) return 0; /* >= 2.25 MiB */
    if ((((uintptr_t)w_down->data | (uintptr_t)w_up->data | (uintptr_t)R | (uintptr_t)mixed_out) & 127u) != 0u) {
        return 0;
    }
    if (prev_bo  && (((uintptr_t)prev_bo  & 127u) != 0u)) return 0;
    if (prev_bo2 && (((uintptr_t)prev_bo2 & 127u) != 0u)) return 0;

    /* Guard against any aliasing with ctx->buf_qkvz DDR scratch. */
    const uintptr_t q0 = (uintptr_t)ctx->buf_qkvz;
    const uintptr_t q1 = q0 + ctx->buf_qkvz_pool_elems * sizeof(float);
    const uintptr_t r0 = (uintptr_t)R, r1 = r0 + (size_t)s_tok * 8192u * sizeof(float);
    const uintptr_t m0 = (uintptr_t)mixed_out, m1 = m0 + (size_t)s_tok * 2048u * sizeof(float);
    if ((r0 < q1 && q0 < r1) || (m0 < q1 && q0 < m1)) return 0;
    if (prev_bo) {
        const uintptr_t b0 = (uintptr_t)prev_bo, b1 = b0 + (size_t)s_tok * 2048u * sizeof(float);
        if (b0 < q1 && q0 < b1) return 0;
    }
    if (prev_bo2) {
        const uintptr_t b0 = (uintptr_t)prev_bo2, b1 = b0 + (size_t)s_tok * 2048u * sizeof(float);
        if (b0 < q1 && q0 < b1) return 0;
    }

    /* Wave 3C (HC-W3C): Single-Pass Dual-VTCM Full-K W8A8 mHC (54.8 TOPS, 1x R R+W, 0 lo_all/u DDR!). */
    if (q4_hc_read_ws_w8a8_hmx_ex(ctx, R, s_tok, prev_bo, prev_bo2, prev_hp,
                                  w_norm, w_down, w_inj, w_up, eps, plus_one, step_flags,
                                  mixed_out, hp_out)) {
        return 1;
    }

    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->overlay_base || vtcm->overlay_bytes == 0u || !vtcm->hmx_bias_id) return 0;
    q4_hc_ws_vtcm_layout_t vlay;
    if (!q4_hc_ws_plan_vtcm(&vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes)) return 0;

    q4_vtcm_preload_drain(ctx);
    const uint64_t hmx_c0 = q4_read_pcycles();

    /* Slice 2,240 KiB DDR scratch inside idle ctx->buf_qkvz (0 B extra heap!). */
    uint8_t  *dp      = (uint8_t *)ctx->buf_qkvz;
    float    *lo_all  = (float    *)(dp +       0u); /* 2,048 KiB [2048, 256] */
    float    *inv_rms = (float    *)(dp + 2097152u); /*    32 KiB [2048, 4] */
    float    *inj_raw = (float    *)(dp + 2129920u); /*    32 KiB [2048, 4] */
    uint16_t *sr_ddr  = (uint16_t *)(dp + 2162688u); /*    64 KiB [8, 4096] */
    float    *wn_eff  = (float    *)(dp + 2228224u); /*    32 KiB [8192] */
    float    *sw_down = (float    *)(dp + 2260992u); /*     1 KiB [256] */
    float    *sw_up   = (float    *)(dp + 2262016u); /*     8 KiB [2048] */
    float    *sx_down = (float    *)(dp + 2270208u); /*     8 KiB [2048] */
    float    *sx_up   = (float    *)(dp + 2278400u); /*     8 KiB [2048] (tot=2,233 KiB <= 2,304 KiB!) */

    /* Kick 1x w_down uDMA (2,112 KiB Q8 or 1,088 KiB W4) while building wn_eff[8192] on CPU! */
    q4_dma_ctx_t *dma = q4_session_dma(ctx->sess);
    uint8_t *v_wraw   = vtcm->overlay_base + vlay.off_wraw;
    const int down_is_w4 = (w_down->qtype == Q4_QT_HVX_W4_G64) ? 1 : 0;
    const int up_is_w4   = (w_up->qtype == Q4_QT_HVX_W4_G64) ? 1 : 0;
    const size_t down_b  = 8u   * (size_t)(down_is_w4 ? 139264u : 270336u);
    const size_t up_b    = 256u * (size_t)(up_is_w4   ?   4352u :   8448u);
    int dn_udma = 0;
    const uint8_t *dn_src = w_down->data;
    if (dma && dma->udma_enabled && q4_ptr_is_ddr(vtcm, w_down->data)) {
        if (q4_dma_copy_async_1d(dma, 0u, v_wraw, w_down->data, (uint32_t)down_b, 1) == Q4_OK) {
            dn_udma = 1;
            dn_src  = v_wraw;
        }
    }

    if (w_norm && w_norm->data) {
        if (w_norm->qtype == Q4_QT_F32) {
            const float *ws = (const float *)w_norm->data;
            if (plus_one) {
                for (uint32_t i = 0u; i < 8192u; ++i) wn_eff[i] = 1.0f + ws[i];
            } else {
                memcpy(wn_eff, ws, 8192u * sizeof(float));
            }
        } else {
            q4_tensor_load_f32(w_norm, wn_eff, 8192u);
            if (plus_one) {
                for (uint32_t i = 0u; i < 8192u; ++i) wn_eff[i] += 1.0f;
            }
        }
    } else {
        for (uint32_t i = 0u; i < 8192u; ++i) wn_eff[i] = 1.0f;
    }

    if (dn_udma) (void)q4_dma_wait_all(dma);

    q4_hc_ws_pipe_t p;
    memset(&p, 0, sizeof(p));
    p.ctx         = ctx;
    p.R           = R;
    p.prev_bo     = prev_bo;
    p.prev_bo2    = prev_bo2;
    p.prev_hp     = prev_hp;
    p.wn_eff      = wn_eff;
    p.w_inj_f16   = (hp_out && w_inj && w_inj->data) ? (const uint16_t *)w_inj->data : NULL;
    p.w_down      = w_down;
    p.w_up        = w_up;
    p.w_down_src  = dn_src;
    p.w_up_src    = w_up->data;
    p.v_wgt       = vtcm->overlay_base + vlay.off_wgt;
    p.v_act[0]    = vtcm->overlay_base + vlay.off_act[0];
    p.v_act[1]    = vtcm->overlay_base + vlay.off_act[1];
    p.v_out[0]    = vtcm->overlay_base + vlay.off_out[0];
    p.v_out[1]    = vtcm->overlay_base + vlay.off_out[1];
    p.v_tmp_w     = vtcm->overlay_base + vlay.off_tmp_w;
    p.bias_id     = vtcm->hmx_bias_id;
    p.lo_all      = lo_all;
    p.inv_rms     = inv_rms;
    p.inj_raw     = inj_raw;
    p.sr_ddr      = sr_ddr;
    p.sw_down     = sw_down;
    p.sw_up       = sw_up;
    p.sx_down     = sx_down;
    p.sx_up       = sx_up;
    p.mixed_out   = mixed_out;
    p.hp_out      = hp_out;
    p.s_tok       = s_tok;
    p.n_slabs     = (s_tok + 63u) >> 6;
    p.n_m32       = (s_tok + 31u) >> 5;
    p.eps         = eps;
    p.inv_sh_down = q4_exp2_neg(w_down->scale_exp_bias);
    p.inv_sh_up   = q4_exp2_neg(w_up->scale_exp_bias);
    p.inv_sh_inj  = (p.w_inj_f16) ? q4_exp2_neg(w_inj->scale_exp_bias) : 1.0f;
    p.down_is_w4  = down_is_w4;
    p.up_is_w4    = up_is_w4;
    p.use_nop     = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    p.hmx_err     = Q4_OK;
    q4_submk_barrier_init(&p.bar);

    /* Pass 1: Weight-Stationary w_down (+ fused prev_bo writeback + inv_rms + hp_out) */
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    if (nw > 1u) {
        q4_pool_dispatch(ctx->sess, q4_hc_ws_down_worker, &p);
    } else {
        q4_hc_ws_down_worker(&p, 0u, 1u);
    }
    if (p.hmx_err != Q4_OK) return 0;

    /* Pass 2: Kick 1x w_up uDMA (2,112 KiB) overlapped with 8T lo_all -> v_act[0/1] pack! */
    int up_udma = 0;
    if (dma && dma->udma_enabled && q4_ptr_is_ddr(vtcm, w_up->data)) {
        if (q4_dma_copy_async_1d(dma, 0u, v_wraw, w_up->data, (uint32_t)up_b, 1) == Q4_OK) {
            up_udma    = 1;
            p.w_up_src = v_wraw;
        }
    }
    if (nw > 1u) {
        q4_pool_dispatch(ctx->sess, q4_hc_ws_up_act_worker, &p);
    } else {
        q4_hc_ws_up_act_worker(&p, 0u, 1u);
    }
    if (up_udma) (void)q4_dma_wait_all(dma);

    q4_submk_barrier_init(&p.bar);
    if (nw > 1u) {
        q4_pool_dispatch(ctx->sess, q4_hc_ws_up_worker, &p);
    } else {
        q4_hc_ws_up_worker(&p, 0u, 1u);
    }
    if (p.hmx_err != Q4_OK) return 0;

    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
    return 1;
}
#else
int q4_hc_read_ws_q8_hmx_ex(q4_engine_ctx_t *ctx, float *R, uint32_t s_tok,
                            const float *prev_bo, const float *prev_bo2,
                            const float *prev_hp,
                            const q4_tensor_view_t *w_norm,
                            const q4_tensor_view_t *w_down,
                            const q4_tensor_view_t *w_inj,
                            const q4_tensor_view_t *w_up,
                            float eps, int plus_one, uint32_t step_flags,
                            float *mixed_out, float *hp_out) {
    if (!ctx || !R || !mixed_out || !w_down || !w_down->data || !w_up || !w_up->data) return 0;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) return 0;
    if (s_tok <= 64u || s_tok > Q4_TWO_PASS_MAX_STOK) return 0;
    if ((w_down->qtype != Q4_QT_HVX_Q8_G64 && w_down->qtype != Q4_QT_HVX_W4_G64) ||
        w_down->layout_mode != Q4_LAYOUT_HVX_TILE32 ||
        w_down->k_cols != 8192u || w_down->n_rows != 256u || w_down->scale_exp_bias < 0) return 0;
    if ((w_up->qtype != Q4_QT_HVX_Q8_G64 && w_up->qtype != Q4_QT_HVX_W4_G64) ||
        w_up->layout_mode != Q4_LAYOUT_HVX_TILE32 ||
        w_up->k_cols != 256u || w_up->n_rows != 8192u || w_up->scale_exp_bias < 0) return 0;
    if (w_down->fwht_block_size != 0u && w_down->fwht_block_size != 64u) return 0;
    if (hp_out && w_inj && w_inj->data &&
        (w_inj->qtype != Q4_QT_F16 || w_inj->fwht_block_size != 0u)) return 0;
    if (!ctx->buf_qkvz || ctx->buf_qkvz_pool_elems < 589824u) return 0;

    q4_hc_ws_vtcm_layout_t vlay;
    q4_hc_ws_w8a8_vtcm_layout_t wlay;
    if (!q4_hc_ws_plan_vtcm(&vlay, (uintptr_t)0x00018000u, 8096u * 1024u)) return 0;
    if (!q4_hc_ws_w8a8_plan_vtcm(&wlay, (uintptr_t)0x00018000u, 8096u * 1024u)) return 0;

    float wn_eff[8192];
    if (w_norm && w_norm->data) {
        if (w_norm->qtype == Q4_QT_F32) {
            const float *ws = (const float *)w_norm->data;
            for (uint32_t i = 0u; i < 8192u; ++i) wn_eff[i] = plus_one ? (1.0f + ws[i]) : ws[i];
        } else {
            q4_tensor_load_f32(w_norm, wn_eff, 8192u);
            if (plus_one) for (uint32_t i = 0u; i < 8192u; ++i) wn_eff[i] += 1.0f;
        }
    } else {
        for (uint32_t i = 0u; i < 8192u; ++i) wn_eff[i] = 1.0f;
    }

    float *wd_f32 = (float *)malloc((size_t)256u * 8192u * sizeof(float));
    float *wu_f32 = (float *)malloc((size_t)8192u * 256u * sizeof(float));
    if (!wd_f32 || !wu_f32) { free(wd_f32); free(wu_f32); return 0; }
    for (uint32_t r = 0u; r < 256u; ++r) {
        (void)q4_dequant_row_ref(w_down->qtype, w_down->layout_mode, w_down->flags & Q4_QMODE_MASK,
                                 w_down->scale_exp_bias, w_down->data, w_down->plane_off,
                                 r, 8192u, wd_f32 + (size_t)r * 8192u);
    }
    for (uint32_t r = 0u; r < 8192u; ++r) {
        (void)q4_dequant_row_ref(w_up->qtype, w_up->layout_mode, w_up->flags & Q4_QMODE_MASK,
                                 w_up->scale_exp_bias, w_up->data, w_up->plane_off,
                                 r, 256u, wu_f32 + (size_t)r * 256u);
    }

    const int do_write = ((prev_bo || prev_bo2) && prev_hp) ? 1 : 0;
    const int do_inj   = (hp_out && w_inj && w_inj->data) ? 1 : 0;
    const float inv_sh_inj = do_inj ? q4_exp2_neg(w_inj->scale_exp_bias) : 1.0f;
    const uint16_t *winj16 = do_inj ? (const uint16_t *)w_inj->data : NULL;

    float hn[8192], hq[8192], lo[256];
    for (uint32_t t = 0u; t < s_tok; ++t) {
        float *rt = R + (size_t)t * 8192u;
        if (do_write) {
            const float *bo1 = prev_bo  ? (prev_bo  + (size_t)t * 2048u) : NULL;
            const float *bo2 = prev_bo2 ? (prev_bo2 + (size_t)t * 2048u) : NULL;
            const float *gh  = prev_hp + (size_t)t * 4u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                float *rc = rt + (size_t)c * 2048u;
                const float g = gh[c];
                if (bo1 && bo2) {
                    for (uint32_t d = 0u; d < 2048u; ++d) rc[d] += g * (bo1[d] + bo2[d]);
                } else if (bo1) {
                    for (uint32_t d = 0u; d < 2048u; ++d) rc[d] += g * bo1[d];
                } else if (bo2) {
                    for (uint32_t d = 0u; d < 2048u; ++d) rc[d] += g * bo2[d];
                }
            }
        }
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float *rc = rt + (size_t)c * 2048u;
            const float *wc = wn_eff + (size_t)c * 2048u;
            float *hc       = hn + (size_t)c * 2048u;
            float ss = 0.0f;
            for (uint32_t d = 0u; d < 2048u; ++d) ss += rc[d] * rc[d];
            const float inv = 1.0f / sqrtf(ss * (1.0f / 2048.0f) + eps);
            for (uint32_t d = 0u; d < 2048u; ++d) hc[d] = rc[d] * inv * wc[d];
        }
        if (do_inj) {
            const float k = inv_sh_inj * 0.25f;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint16_t *wr = winj16 + (size_t)c * 8192u;
                float acc = 0.0f;
                for (uint32_t d = 0u; d < 8192u; ++d) acc += q4_f16_to_f32_bits(wr[d]) * hn[d];
                hp_out[(size_t)t * 4u + c] = 2.0f / (1.0f + expf(-(acc * k)));
            }
        }
        memcpy(hq, hn, sizeof(hn));
        if (w_down->fwht_block_size == 64u) {
            (void)q4_fwht_apply_ref(hq, 8192u, 64u, w_down->flags, w_down->fwht_seed);
        }
        for (uint32_t r = 0u; r < 256u; ++r) {
            const float *wr = wd_f32 + (size_t)r * 8192u;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < 8192u; ++k) acc += hq[k] * wr[k];
            const float v = acc * 0.25f;
            lo[r] = v / (1.0f + expf(-v));
        }
        if (w_up->fwht_block_size != 0u) {
            (void)q4_fwht_apply_ref(lo, 256u, w_up->fwht_block_size, w_up->flags, w_up->fwht_seed);
        }
        float *mo = mixed_out + (size_t)t * 2048u;
        for (uint32_t d = 0u; d < 2048u; ++d) {
            float sum = 0.0f;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float *wr = wu_f32 + (size_t)(c * 2048u + d) * 256u;
                float u = 0.0f;
                for (uint32_t k = 0u; k < 256u; ++k) u += lo[k] * wr[k];
                const float g = 1.0f / (1.0f + expf(-u));
                sum += g * hn[(size_t)c * 2048u + d];
            }
            mo[d] = 0.25f * sum;
        }
    }
    free(wd_f32);
    free(wu_f32);
    return 1;
}
#endif /* __hexagon__ */

int q4_hc_read_ws_q8_hmx(q4_engine_ctx_t *ctx, float *R, uint32_t s_tok,
                         const float *prev_bo, const float *prev_hp,
                         const q4_tensor_view_t *w_norm,
                         const q4_tensor_view_t *w_down,
                         const q4_tensor_view_t *w_inj,
                         const q4_tensor_view_t *w_up,
                         float eps, int plus_one, uint32_t step_flags,
                         float *mixed_out, float *hp_out) {
    return q4_hc_read_ws_q8_hmx_ex(ctx, R, s_tok, prev_bo, NULL, prev_hp,
                                   w_norm, w_down, w_inj, w_up,
                                   eps, plus_one, step_flags, mixed_out, hp_out);
}
#ifndef __hexagon__
int q4_linear_hc_up_mix4_hmx_i8(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_up,
                                const float *lo, const float *hn, uint32_t batch_k,
                                uint32_t step_flags, float *mixed_out) {
    (void)ctx; (void)w_up; (void)lo; (void)hn; (void)batch_k; (void)step_flags; (void)mixed_out;
    return 0;
}
int q4_linear_hc_down_hmx_hf_q8(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_down,
                                const uint8_t *act_crot_all_4k0, const float *sx_all_4k0,
                                const float *hn_flat_if_null, int down_already_in_vtcm,
                                uint32_t batch_k, uint32_t step_flags, float *lo_out) {
    (void)ctx; (void)w_down; (void)act_crot_all_4k0; (void)sx_all_4k0;
    (void)hn_flat_if_null; (void)down_already_in_vtcm; (void)batch_k; (void)step_flags; (void)lo_out;
    return 0;
}
int q4_linear_hc_up_mix4_hmx_hf_q8(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_up,
                                   float *lo_inout, int do_lo_silu,
                                   const float *hn_buf, int hn_is_t32,
                                   int *up_in_vtcm_io,
                                   uint32_t batch_k, uint32_t step_flags, float *mixed_out) {
    (void)ctx; (void)w_up; (void)lo_inout; (void)do_lo_silu;
    (void)hn_buf; (void)hn_is_t32; (void)up_in_vtcm_io; (void)batch_k; (void)step_flags; (void)mixed_out;
    return 0;
}
#endif /* __hexagon__ */

#ifdef __hexagon__
typedef struct {
    const float *src;
    float       *dst;
    uint32_t     total_blks;
    uint32_t     tflags;
    uint32_t     fwht_seed;
} q4_fwht64_job_t;

static void q4_fwht64_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_fwht64_job_t *j = (const q4_fwht64_job_t *)arg;
    const uint32_t bpw = (j->total_blks + nw - 1u) / nw;
    const uint32_t b0  = wid * bpw;
    if (b0 >= j->total_blks) return;
    const uint32_t b1  = (b0 + bpw < j->total_blks) ? (b0 + bpw) : j->total_blks;
    const uint32_t nb  = b1 - b0;
    float *d = j->dst + (size_t)b0 * 64u;
    memcpy(d, j->src + (size_t)b0 * 64u, (size_t)nb * 64u * sizeof(float));
    q4_fwht64_apply_hvx(d, nb * 64u, j->tflags, j->fwht_seed);
}
#endif

static float *q4_get_fwht_rot(q4_engine_ctx_t *ctx, const float *X, uint32_t batch_k,
                              uint32_t k_cols, uint16_t fwht_blk, uint32_t tflags,
                              uint32_t fwht_seed, uint32_t step_flags, int *out_owned) {
    *out_owned = 0;
    if (fwht_blk == 0u) return NULL;
    const size_t elems = (size_t)batch_k * k_cols;
    const size_t bytes = elems * sizeof(float);
    float *rot = NULL;
    if (ctx && ctx->buf_fwht_rot && elems <= ctx->buf_fwht_cap_elems) {
        rot = ctx->buf_fwht_rot;
    } else {
#ifdef __hexagon__
        size_t abytes = (bytes + 127u) & ~(size_t)127u;
        rot = (float *)memalign(128u, abytes);
#else
        rot = (float *)malloc(bytes);
#endif
        if (!rot) return NULL;
        *out_owned = 1;
    }
#ifdef __hexagon__
    if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && fwht_blk == 64u &&
        (k_cols & 63u) == 0u && ((uintptr_t)rot & 127u) == 0u) {
        const uint32_t nblks = (uint32_t)(elems >> 6);
        if (ctx && nblks >= 64u && q4_session_n_workers(ctx->sess) > 1u) {
            q4_fwht64_job_t fj = { X, rot, nblks, tflags, fwht_seed };
            q4_pool_dispatch(ctx->sess, q4_fwht64_worker, &fj);
        } else {
            memcpy(rot, X, bytes);
            q4_fwht64_apply_hvx(rot, (uint32_t)elems, tflags, fwht_seed);
        }
        return rot;
    }
#else
    (void)step_flags;
#endif
    memcpy(rot, X, bytes);
    for (uint32_t t = 0u; t < batch_k; t++) {
        (void)q4_fwht_apply_ref(rot + (size_t)t * k_cols, k_cols, fwht_blk, tflags, fwht_seed);
    }
    return rot;
}

void q4_prepare_act_t32_g64(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                            const float *X, uint32_t batch_k, uint32_t flags,
                            const int8_t **out_xq, const float **out_xd,
                            const int32_t **out_xsum, int stage_vtcm) {
    int owned = 0;
    float *rot = q4_get_fwht_rot(ctx, X, batch_k, W->k_cols, W->fwht_block_size,
                                 W->flags, W->fwht_seed, flags, &owned);
    const float *x_use = rot ? rot : X;
    const uint32_t K = W->k_cols;
    const uint32_t ng_tot = batch_k * (K >> 6);
    (void)ng_tot;
#ifdef __hexagon__
    if (ng_tot >= 64u && q4_session_n_workers(ctx->sess) > 1u) {
        q4_act_quant_job_t qj = { x_use, ctx->act_q8_buf, ctx->act_d_buf,
                                  ctx->act_sum_buf, ng_tot, 1 };
        q4_pool_dispatch(ctx->sess, q4_act_quant_worker, &qj);
    } else {
        q4_hvx_quant_q8_g64(x_use, batch_k * K,
                            ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
    }
#else
    {
        q4_quantize_q8_g64_ref(x_use, batch_k * K,
                               ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
    }
#endif
    if (owned) free(rot);

    const int8_t  *xq = ctx->act_q8_buf;
    const float   *xd = ctx->act_d_buf;
    const int32_t *xs = ctx->act_sum_buf;
#ifdef __hexagon__
    if (stage_vtcm) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        if (vtcm && vtcm->moe.x_moe && ((uintptr_t)vtcm->moe.x_moe & 127u) == 0u) {
            size_t qb = ((size_t)batch_k * K + 127u) & ~(size_t)127u;
            size_t gb = ((size_t)ng_tot * sizeof(float) + 127u) & ~(size_t)127u;
            if (qb + 2u * gb <= (size_t)vtcm->moe.x_moe_bytes) {
                uint8_t *vp = vtcm->moe.x_moe;
                memcpy(vp, xq, (size_t)batch_k * K);
                memcpy(vp + qb, xd, (size_t)ng_tot * sizeof(float));
                memcpy(vp + qb + gb, xs, (size_t)ng_tot * sizeof(int32_t));
                xq = (const int8_t  *)vp;
                xd = (const float   *)(vp + qb);
                xs = (const int32_t *)(vp + qb + gb);
            }
        }
    }
#else
    (void)stage_vtcm;
#endif
    *out_xq   = xq;
    *out_xd   = xd;
    *out_xsum = xs;
}

void q4_linear_vtcm_t32_prequant(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                 const uint8_t *vtcm_base, uint32_t row_count,
                                 const int8_t *xq, const float *xd, const int32_t *xsum,
                                 uint32_t batch_k, uint32_t flags, float *Y, uint32_t y_stride) {
    q4_lin_job_t job;
    memset(&job, 0, sizeof(job));
    job.ctx            = ctx;
    job.qtype          = W->qtype;
    job.layout_mode    = W->layout_mode;
    job.qmode          = W->flags & Q4_QMODE_MASK;
    job.scale_exp_bias = W->scale_exp_bias;
    job.base           = vtcm_base;
    job.plane_off      = W->plane_off;
    job.k_cols         = W->k_cols;
    job.col_start      = 0u;
    job.col_count      = W->k_cols;
    job.row_start      = 0u;
    job.row_count      = row_count;
    job.X              = NULL;
    job.Xf16           = NULL;
    job.Xq             = xq;
    job.Xd             = xd;
    job.Xsum           = xsum;
    job.act_l1d_slab   = NULL;
    job.batch_k        = batch_k;
    job.step_flags     = flags;
    job.use_legacy_hvx = 0;
    job.use_fnt_i8     = 0;
    job.accumulate     = 0;
    job.Y              = Y;
    job.y_stride       = y_stride;
    q4_pool_dispatch(ctx->sess, q4_lin_worker, &job);
}

void q4_linear_t32_prequant_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                uint32_t row_start, uint32_t row_count,
                                const int8_t *xq, const float *xd, const int32_t *xsum,
                                uint32_t batch_k, uint32_t flags, float *Y, uint32_t y_stride) {
    if (!ctx || !W || !W->data || !xq || !xd || !xsum || !Y || row_count == 0u || batch_k == 0u) return;
    q4_linear_dispatch_ex(ctx, W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK, W->scale_exp_bias,
                          W->data, W->plane_off, W->k_cols, 0u, W->k_cols,
                          row_start, row_count, NULL, batch_k, flags,
                          Y, y_stride, 0, xq, xd, xsum, NULL, 0u);
}

/* Arm 21a (§2): Worker-slice helpers for Persistent q4_hc_read_pipe_worker (0 extra dispatch!). */
void q4_act_t32_g64_slice(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                          const float *X, uint32_t batch_k, uint32_t flags,
                          int8_t *xq_out, float *xd_out, int32_t *xsum_out,
                          uint32_t wid, uint32_t nw) {
    const uint32_t K = W->k_cols;
    const uint32_t total_groups = batch_k * (K >> 6);
    if (total_groups == 0u || nw == 0u) return;
    /* Keep slice boundaries even-aligned when possible so q4_hvx_quant_q8_g64 stays 100% HVX! */
    uint32_t gpw = (total_groups + nw - 1u) / nw;
    if (total_groups >= 2u * nw && (gpw & 1u)) gpw++;
    const uint32_t g0 = wid * gpw;
    if (g0 >= total_groups) return;
    const uint32_t g1 = (g0 + gpw < total_groups) ? (g0 + gpw) : total_groups;
    const uint32_t ng = g1 - g0;
    const float *x_src = X + (size_t)g0 * 64u;
#ifdef __hexagon__
    if (!(flags & Q4_STEP_FLAG_REF_C_KERNELS) && W->fwht_block_size == 64u &&
        ctx->buf_fwht_rot && (size_t)total_groups * 64u <= ctx->buf_fwht_cap_elems) {
        float *rot = ctx->buf_fwht_rot + (size_t)g0 * 64u;
        memcpy(rot, x_src, (size_t)ng * 64u * sizeof(float));
        q4_fwht64_apply_hvx(rot, ng * 64u, W->flags, W->fwht_seed);
        q4_hvx_quant_q8_g64(rot, ng * 64u, xq_out + (size_t)g0 * 64u,
                            xd_out + g0, xsum_out + g0);
        return;
    }
    if (!(flags & Q4_STEP_FLAG_REF_C_KERNELS) && W->fwht_block_size == 0u) {
        q4_hvx_quant_q8_g64(x_src, ng * 64u, xq_out + (size_t)g0 * 64u,
                            xd_out + g0, xsum_out + g0);
        return;
    }
#else
    (void)flags;
#endif
    if (W->fwht_block_size == 64u && ctx->buf_fwht_rot &&
        (size_t)total_groups * 64u <= ctx->buf_fwht_cap_elems) {
        float *rot = ctx->buf_fwht_rot + (size_t)g0 * 64u;
        memcpy(rot, x_src, (size_t)ng * 64u * sizeof(float));
        (void)q4_fwht_apply_ref(rot, ng * 64u, 64u, W->flags, W->fwht_seed);
        q4_quantize_q8_g64_ref(rot, ng * 64u, xq_out + (size_t)g0 * 64u,
                               xd_out + g0, xsum_out + g0);
    } else {
        q4_quantize_q8_g64_ref(x_src, ng * 64u, xq_out + (size_t)g0 * 64u,
                               xd_out + g0, xsum_out + g0);
    }
}

void q4_lin_t32_vtcm_slice(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                           const uint8_t *vtcm_base, uint32_t row_count,
                           const int8_t *xq, const float *xd, const int32_t *xsum,
                           uint32_t batch_k, uint32_t flags, float *Y, uint32_t y_stride,
                           uint32_t wid, uint32_t nw) {
    q4_lin_job_t job;
    memset(&job, 0, sizeof(job));
    job.ctx            = ctx;
    job.qtype          = W->qtype;
    job.layout_mode    = W->layout_mode;
    job.qmode          = W->flags & Q4_QMODE_MASK;
    job.scale_exp_bias = W->scale_exp_bias;
    job.base           = vtcm_base;
    job.plane_off      = W->plane_off;
    job.k_cols         = W->k_cols;
    job.col_start      = 0u;
    job.col_count      = W->k_cols;
    job.row_start      = 0u;
    job.row_count      = row_count;
    job.X              = NULL;
    job.Xf16           = NULL;
    job.Xq             = xq;
    job.Xd             = xd;
    job.Xsum           = xsum;
    job.act_l1d_slab   = NULL;
    job.batch_k        = batch_k;
    job.step_flags     = flags;
    job.use_legacy_hvx = 0;
    job.use_fnt_i8     = 0;
    job.accumulate     = 0;
    job.Y              = Y;
    job.y_stride       = y_stride;
    q4_lin_worker(&job, wid, nw);
}

/* Arm 21a (§2.3): Exact first-chunk uDMA byte count matching q4_linear_dispatch!
 * Returns 0 if W would NOT take the q4_linear_dispatch uDMA path (so caller skips pre-kick). */
uint32_t q4_udma_first_chunk_bytes(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                   uint32_t row_count, uint32_t batch_k, uint32_t flags) {
#ifdef __hexagon__
    if (!ctx || !W || !W->data || row_count == 0u || batch_k >= 16u) return 0u;
    if ((flags & Q4_STEP_FLAG_REF_C_KERNELS) || ctx->dma_busy_moe) return 0u;
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
    if (!vtcm || !dma || !dma->udma_enabled || !vtcm->moe.expert_buf[0] || !vtcm->moe.expert_buf[1]) return 0u;
    if (((uintptr_t)W->data & 127u) != 0u || !q4_ptr_is_ddr(vtcm, W->data)) return 0u;
    const uint32_t slot_cap = (vtcm->moe.expert_buf_bytes < 0x00FFFFFFu)
                            ? vtcm->moe.expert_buf_bytes : 0x00FFFFFFu;
    const uint32_t k_cols = W->k_cols;
    const uint64_t udma_min_bytes = 4ULL * 1024ULL * 1024ULL;
    if (W->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        q4_can_tile32_slice(W->qtype, W->layout_mode, W->data, k_cols, 0u, k_cols)) {
        const size_t tbytes = q4_tile32_bytes(W->qtype, k_cols);
        const uint32_t total_tiles = (row_count + 31u) >> 5;
        const uint64_t total_bytes = (uint64_t)total_tiles * (uint64_t)tbytes;
        if (total_tiles >= 2u && total_bytes >= udma_min_bytes &&
            tbytes > 0u && (tbytes & 127u) == 0u && tbytes <= (size_t)slot_cap) {
            const uint32_t target = q4_udma_pick_target_bytes(total_bytes, slot_cap);
            uint32_t chunk_tiles = target / (uint32_t)tbytes;
            if (chunk_tiles == 0u) chunk_tiles = 1u;
            uint32_t max_tiles = slot_cap / (uint32_t)tbytes;
            if (chunk_tiles > max_tiles) chunk_tiles = max_tiles;
            if (chunk_tiles > (total_tiles >> 1)) chunk_tiles = total_tiles >> 1;
            if (chunk_tiles == 0u) chunk_tiles = 1u;
            uint32_t c0_tiles = (chunk_tiles < total_tiles) ? chunk_tiles : total_tiles;
            uint32_t c0_bytes = c0_tiles * (uint32_t)tbytes;
            return (c0_bytes >= 512u * 1024u) ? c0_bytes : 0u;
        }
        return 0u;
    }
    if (W->layout_mode == Q4_LAYOUT_ROW_MAJOR &&
        ((W->qtype == Q4_QT_F32 && (k_cols & 31u) == 0u) ||
         (W->qtype == Q4_QT_BF16 && (k_cols & 63u) == 0u) ||
         (W->qtype == Q4_QT_F16 && (k_cols & 63u) == 0u))) {
        const size_t rbytes = (size_t)k_cols * ((W->qtype == Q4_QT_F32) ? 4u : 2u);
        const uint64_t total_bytes = (uint64_t)row_count * (uint64_t)rbytes;
        const uint64_t rm_min = 512ULL * 1024ULL;
        if (row_count >= 16u && total_bytes >= rm_min &&
            rbytes > 0u && (rbytes & 127u) == 0u && rbytes <= (size_t)slot_cap) {
            const uint32_t target = q4_udma_pick_target_bytes(total_bytes, slot_cap);
            uint32_t chunk_rows = (target / (uint32_t)rbytes) & ~7u;
            if (chunk_rows == 0u) chunk_rows = target / (uint32_t)rbytes;
            if (chunk_rows == 0u) chunk_rows = 1u;
            uint32_t max_rows = slot_cap / (uint32_t)rbytes;
            if (chunk_rows > max_rows) chunk_rows = max_rows;
            if (chunk_rows > (row_count >> 1)) chunk_rows = row_count >> 1;
            if (chunk_rows == 0u) chunk_rows = 1u;
            uint32_t c0_rows = (chunk_rows < row_count) ? chunk_rows : row_count;
            uint32_t c0_bytes = c0_rows * (uint32_t)rbytes;
            return (c0_bytes >= 512u * 1024u) ? c0_bytes : 0u;
        }
    }
    if (W->layout_mode == Q4_LAYOUT_HVX_P12 && W->qtype == Q4_QT_HVX_P12_BF16 &&
        (k_cols & 255u) == 0u) {
        q4_p12_mat_hdr_t ph;
        memcpy(&ph, W->data, sizeof(ph));
        if (ph.magic == Q4_P12_MAT_MAGIC && (ph.flags & Q4_P12_FLAG_EX_SPLIT256) != 0u &&
            ph.k_cols == k_cols && ph.n_rows >= row_count &&
            ph.sm_off >= 384u && (ph.sm_off & 127u) == 0u && (ph.ex_off & 127u) == 0u &&
            ph.ex_off >= ph.sm_off + (size_t)ph.n_rows * k_cols) {
            const size_t p12_vec_b = ((size_t)ph.ex_off + (size_t)ph.n_rows * (k_cols >> 1) + 127u) & ~(size_t)127u;
            if (p12_vec_b <= ph.total_bytes && p12_vec_b >= 512u * 1024u && p12_vec_b <= (size_t)slot_cap) {
                return (uint32_t)p12_vec_b;
            }
        }
    }
#else
    (void)ctx; (void)W; (void)row_count; (void)batch_k; (void)flags;
#endif
    return 0u;
}

/* Arm 8: Layer-shared FWHT + Q8_G512 pack (eliminates 15/16 redundant gate/up quantizations!). */
void q4_prepare_act_fnti8_g512(q4_engine_ctx_t *ctx, const float *X, uint32_t batch_k,
                               uint32_t k_cols, uint16_t fwht_blk, uint32_t tflags,
                               uint32_t fwht_seed, uint32_t step_flags,
                               uint32_t *xp_out, float *xd_out) {
    int owned = 0;
    float *rot = q4_get_fwht_rot(ctx, X, batch_k, k_cols, fwht_blk, tflags,
                                 fwht_seed, step_flags, &owned);
    const float *x_use = rot ? rot : X;
    const uint32_t ng512_tot = batch_k * (k_cols >> 9);
    (void)ng512_tot;
#ifdef __hexagon__
    if (ng512_tot >= 8u && q4_session_n_workers(ctx->sess) > 1u) {
        q4_act_quant_fnt_job_t qj = { x_use, xp_out, xd_out, ng512_tot };
        q4_pool_dispatch(ctx->sess, q4_act_quant_fnt_worker, &qj);
    } else {
        q4_hvx_quant_q8_g512_pack(x_use, batch_k * k_cols, xp_out, xd_out);
    }
#else
    {
        q4_quantize_q8_g512_pack(x_use, batch_k * k_cols, xp_out, xd_out);
    }
#endif
    if (owned) free(rot);
}

#ifdef __hexagon__
typedef struct {
    const uint8_t  *base_g;
    const uint8_t  *base_u;
    const uint32_t *xp;
    const float    *xd;
    float          *yg;
    float          *yu;
    uint32_t        kf_g;
    uint32_t        kf_u;
    size_t          tsz_g;
    size_t          tsz_u;
    uint32_t        ng512;
    uint32_t        inter;
    uint32_t        n_rt;      /* per matrix: (inter + 31) >> 5 */
    uint32_t        batch_k;
    float           inv_sh;
    uint8_t        *ws_base;
    uint32_t        ws_stride;
} q4_fnt_gu_job_t;

static void q4_fnt_gu_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_fnt_gu_job_t *j = (const q4_fnt_gu_job_t *)arg;
    const uint32_t tot_rt = j->n_rt * 2u;
    const uint32_t chunk = (tot_rt + nw - 1u) / nw;
    const uint32_t u0 = wid * chunk;
    if (u0 >= tot_rt) return;
    const uint32_t u1 = (u0 + chunk < tot_rt) ? (u0 + chunk) : tot_rt;
    const uint32_t ng = j->ng512;
    uint8_t *fnt_ws = (j->batch_k >= 2u && j->ws_base && j->ws_stride >= 16384u &&
                       wid < Q4_DSP_MAX_WORKERS)
                    ? (j->ws_base + (size_t)wid * j->ws_stride) : NULL;
    if (fnt_ws && ((uintptr_t)fnt_ws & 127u) != 0u) fnt_ws = NULL;
    float yt[32] __attribute__((aligned(128)));
    for (uint32_t u = u0; u < u1; u++) {
        const int is_u = (u >= j->n_rt) ? 1 : 0;
        const uint32_t rt = is_u ? (u - j->n_rt) : u;
        const uint32_t kf = is_u ? j->kf_u : j->kf_g;
        const size_t tsz  = is_u ? j->tsz_u : j->tsz_g;
        const uint8_t *rt_ptr = (is_u ? j->base_u : j->base_g) + (size_t)rt * ng * tsz;
        float *y_base = is_u ? j->yu : j->yg;
        const uint32_t r_off = rt << 5;
        const uint32_t n_copy = (j->inter - r_off >= 32u) ? 32u : (j->inter - r_off);
        if (fnt_ws && n_copy == 32u) {
            int8_t *unp_h0 = (int8_t *)fnt_ws;
            int8_t *unp_h1 = (int8_t *)(fnt_ws + 8192u);
            const size_t half_b = (size_t)512u * kf;
            const size_t sc_off = (size_t)1024u * kf;
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                memset(y_base + (size_t)t * j->inter + r_off, 0, 32u * sizeof(float));
            }
            for (uint32_t g = 0u; g < ng; g++) {
                const uint8_t *tp = rt_ptr + (size_t)g * tsz;
                q4_hvx_unpack_trellis32_fnti8_half_s8_v81(tp,          kf, unp_h0, q4_fnt_bmask_64);
                q4_hvx_unpack_trellis32_fnti8_half_s8_v81(tp + half_b, kf, unp_h1, q4_fnt_bmask_64);
                const uint8_t *scp = tp + sc_off;
                for (uint32_t t = 0u; t < j->batch_k; t++) {
                    const uint32_t *xpt = j->xp + (size_t)t * ng * 128u;
                    const float    *xdt = j->xd + (size_t)t * ng;
                    q4_hvx_dot_fnt_unpacked_tile_v81(
                        unp_h0, unp_h1, scp, xpt + (size_t)g * 128u,
                        xdt[g] * j->inv_sh, y_base + (size_t)t * j->inter + r_off);
                }
            }
            continue;
        }
        for (uint32_t t = 0u; t < j->batch_k; t++) {
            const uint32_t *xpt = j->xp + (size_t)t * ng * 128u;
            const float    *xdt = j->xd + (size_t)t * ng;
            memset(yt, 0, sizeof(yt));
            for (uint32_t g = 0u; g < ng; g++) {
                q4_hvx_gemv_trellis32_fnti8_v81(rt_ptr + (size_t)g * tsz, kf,
                                                xpt + (size_t)g * 128u,
                                                xdt[g] * j->inv_sh, yt, q4_fnt_bmask_64);
            }
            memcpy(y_base + (size_t)t * j->inter + r_off, yt, (size_t)n_copy * sizeof(float));
        }
    }
}
#endif

/* Arm 8: Fused single-dispatch FNT-i8 gate + up GEMV reusing layer-quantized x_pack! */
void q4_linear_fnti8_gate_up_prequant(q4_engine_ctx_t *ctx, uint16_t q_gate, uint16_t q_up,
                                      int8_t scale_exp_bias,
                                      const uint8_t *base_gate, const uint8_t *base_up,
                                      uint32_t k_cols, uint32_t inter,
                                      const uint32_t *xp, const float *xd,
                                      uint32_t batch_k, float *y_gate, float *y_up) {
#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    q4_fnt_gu_job_t gj;
    gj.base_g    = base_gate;
    gj.base_u    = base_up;
    gj.xp        = xp;
    gj.xd        = xd;
    gj.yg        = y_gate;
    gj.yu        = y_up;
    gj.kf_g      = (uint32_t)(q_gate - Q4_QT_HVX_FNTI8_4_512) + 4u;
    gj.kf_u      = (uint32_t)(q_up   - Q4_QT_HVX_FNTI8_4_512) + 4u;
    gj.tsz_g     = q4_trellis32_tile_bytes(q_gate);
    gj.tsz_u     = q4_trellis32_tile_bytes(q_up);
    gj.ng512     = k_cols >> 9;
    gj.inter     = inter;
    gj.n_rt      = (inter + 31u) >> 5;
    gj.batch_k   = batch_k;
    gj.inv_sh    = q4_exp2_neg(scale_exp_bias);
    gj.ws_base   = (vtcm && vtcm->moe.worker_scratch) ? vtcm->moe.worker_scratch : NULL;
    gj.ws_stride = (vtcm && vtcm->moe.worker_scratch) ? vtcm->moe.worker_stride : 0u;
    q4_pool_dispatch(ctx->sess, q4_fnt_gu_worker, &gj);
#else
    (void)ctx; (void)q_gate; (void)q_up; (void)scale_exp_bias;
    (void)base_gate; (void)base_up; (void)k_cols; (void)inter;
    (void)xp; (void)xd; (void)batch_k; (void)y_gate; (void)y_up;
#endif
}

/* =========================================================================
 * Wave-12 (Arm 30a): Dense Q4_LAYOUT_HVX_FITQ32 Native Paths
 *   1. Zero-malloc 8T dense FITQ decode (all t2/t2p5/t3/t4, arbitrary N/K,
 *      in_signs up to 512 B, out_signs up to 1024 B, rem==3 pad-to-k4).
 *   2. 8T HVX + Thread-9 HMX + HW uDMA 3-way overlapped C_T4_sym_W8A16
 *      prefill (1 drain across full K=2048/4096, 0 B extra heap/VTCM,
 *      shared-activation reuse across q4_linear_pair_shared_x!).
 * ========================================================================= */
static inline uint32_t q4_fitq_max_bytes(const q4_tensor_view_t *W) {
    if (W && W->desc && W->desc->byte_size > 0ULL && W->desc->byte_size <= 0x7FFFFFFFULL) {
        return (uint32_t)W->desc->byte_size;
    }
    return 0x40000000u;
}

static inline void q4_fitq_quant_act_row_i8(const float *xs, uint32_t K,
                                            uint16_t rot_in, const uint8_t *in_signs,
                                            int use_hvx, float *xrot,
                                            int8_t *xq_out, float *sc_out, int32_t *sum_out) {
#ifdef __hexagon__
    if (use_hvx && rot_in == 512u && (K & 511u) == 0u &&
        (((uintptr_t)xs | (uintptr_t)xrot | (uintptr_t)xq_out) & 127u) == 0u &&
        (((uintptr_t)in_signs & 3u) == 0u)) {
        q4_hvx_fwht512_quant_i8_sum_v81(xs, in_signs, K >> 9, xrot, xq_out, sc_out, sum_out);
        return;
    }
#else
    (void)use_hvx;
#endif
    memcpy(xrot, xs, (size_t)K * sizeof(float));
    q4_fitq_rot_in_inplace(xrot, K, rot_in, in_signs);
    q4_hvx_quant_vec_i8_sum(xrot, K, xq_out, sc_out, sum_out);
}

typedef struct {
    const float   *X;
    int8_t        *xq_out;
    float         *sc_out;
    int32_t       *sum_out;
    float         *worker_dq;
    const uint8_t *in_signs;
    uint32_t       batch_k;
    uint32_t       k_cols;
    uint16_t       rot_in;
    int            use_hvx;
} q4_fitq_preq_job_t;

static void q4_fitq_preq_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_fitq_preq_job_t *j = (const q4_fitq_preq_job_t *)arg;
    float *xrot = j->worker_dq + (size_t)wid * 12288u;
    for (uint32_t t = wid; t < j->batch_k; t += nw) {
        q4_fitq_quant_act_row_i8(j->X + (size_t)t * j->k_cols, j->k_cols,
                                 j->rot_in, j->in_signs, j->use_hvx, xrot,
                                 j->xq_out + (size_t)t * j->k_cols,
                                 &j->sc_out[t], &j->sum_out[t]);
    }
}

typedef struct {
    const uint32_t   *tiles;       /* points to band0 start */
    const uint16_t   *srow;        /* points to band0 * 512 start */
    const uint8_t    *out_signs;   /* NULL or points to band0 * 64 start */
    const int8_t     *x_q;
    const float      *sc_loc;
    const int32_t    *sum_loc;
    float            *Y_t0;        /* Y + t0 * y_stride */
    float            *worker_dq;
    uint32_t          y_stride;
    uint32_t          n_bands;
    uint32_t          n_kt;
    uint32_t          nw_tile;
    uint32_t          code_id;
    uint32_t          a_stride;
    uint32_t          step_real;
    uint32_t          step_run;
    uint32_t          splits;
    uint16_t          rot_out;
    int               do_band_rot; /* 1 if rot_out <= 512 (per-band parallel) */
    int               use_hvx;
    float             unit_f32;
    int32_t           c256;
    q4_submk_barrier_t bar;
} q4_fitq_dec_job_t;

static inline void q4_fitq_dec_write_band(const q4_fitq_dec_job_t *j, uint32_t band, uint32_t s,
                                          const int32_t *acc512, float *y_stage_512) {
    float *y_dst = j->Y_t0 + (size_t)s * j->y_stride + (size_t)band * 512u;
    const int aligned = (((uintptr_t)y_dst & 127u) == 0u) ? 1 : 0;
    float *y_work = aligned ? y_dst : y_stage_512;
    const float sm = j->sc_loc[s] * j->unit_f32;
    q4_hvx_fitq_epilogue_512_v81(acc512, j->srow + (size_t)band * 512u,
                                 sm, j->sum_loc[s], j->c256, y_work);
    if (j->do_band_rot) {
        const uint8_t *os = j->out_signs ? (j->out_signs + (size_t)band * 64u) : NULL;
        q4_fitq_rot_out_inplace(y_work, 512u, j->rot_out, os);
    }
    if (!aligned) {
        memcpy(y_dst, y_work, 512u * sizeof(float));
    }
}

static void q4_fitq_dec_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_fitq_dec_job_t *j = (q4_fitq_dec_job_t *)arg;
    const size_t band_u32 = (size_t)j->n_kt * j->nw_tile * 32u;

    if (j->splits == 1u) {
        /* Fused 1-dispatch L1D-hot path: 0 DDR acc writes, 0 extra barriers!
         * Wave 3C-2 (D1b): 4640-float (18,560 B, 128B-aligned anti-aliased) stride per worker holds
         * up to step_run=8 (4096 i32 acc_l1 + 512 f32 y_stage) strictly below worker_dq + 73728u
         * (+288 KiB -> 288 KiB disjoint tail for xq_stage up to 8 x 12288 = 96 KiB across nw<=12!). */
        int32_t *acc_l1   = (int32_t *)(j->worker_dq + (size_t)wid * 4640u);
        float   *y_stage  = j->worker_dq + (size_t)wid * 4640u + 4096u;
        for (uint32_t band = wid; band < j->n_bands; band += nw) {
            const uint32_t *tp = j->tiles + (size_t)band * band_u32;
            q4_fitq_run_slice(tp, j->code_id, j->x_q, j->a_stride, acc_l1,
                              j->n_kt, j->step_run, j->use_hvx);
            for (uint32_t s = 0u; s < j->step_real; ++s) {
                q4_fitq_dec_write_band(j, band, s, acc_l1 + (size_t)s * 512u, y_stage);
            }
        }
        return;
    }

    /* K-split path (n_bands * splits <= 12 -> acc_pool <= 192 KiB [0..192 KiB) for step_run<=8!) */
    int32_t *acc_pool = (int32_t *)j->worker_dq;
    float   *y_stage  = j->worker_dq + 50176u + (size_t)wid * 512u; /* [196..220 KiB) < 288 KiB! */
    const uint32_t n_tasks = j->n_bands * j->splits;
    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t band = tid / j->splits;
        const uint32_t sp   = tid % j->splits;
        const uint32_t kt0  = (j->n_kt * sp) / j->splits;
        const uint32_t kt1  = (j->n_kt * (sp + 1u)) / j->splits;
        const uint32_t *tp  = j->tiles + ((size_t)band * j->n_kt + kt0) * j->nw_tile * 32u;
        const int8_t   *ap  = j->x_q + (size_t)kt0 * 16u;
        int32_t *dst = acc_pool + (size_t)tid * j->step_run * 512u;
        q4_fitq_run_slice(tp, j->code_id, ap, j->a_stride, dst, kt1 - kt0, j->step_run, j->use_hvx);
    }

    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;
    if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;

    const uint32_t n_ep = j->n_bands * j->step_real;
    for (uint32_t idx = wid; idx < n_ep; idx += nw) {
        const uint32_t band = idx / j->step_real;
        const uint32_t s    = idx % j->step_real;
        int32_t *acc0 = acc_pool + ((size_t)(band * j->splits) * j->step_run + s) * 512u;
        for (uint32_t sp = 1u; sp < j->splits; ++sp) {
            q4_fitq_acc_add_512(acc0,
                acc_pool + ((size_t)(band * j->splits + sp) * j->step_run + s) * 512u);
        }
        q4_fitq_dec_write_band(j, band, s, acc0, y_stage);
    }
}

static __attribute__((noinline)) void q4_linear_fitq_decode_f32(
    q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
    const float *X, uint32_t batch_k,
    uint32_t row_start, uint32_t row_count,
    uint32_t flags, float *Y, uint32_t y_stride,
    const int8_t *preq_x, const float *preq_sc, const int32_t *preq_sum) {
    const uint32_t cap = q4_fitq_max_bytes(W);
    q4_fitq_mat_hdr_t hdr __attribute__((aligned(128)));
    if (q4_fitq_read_validate_hdr(W->data, cap, W->n_rows, W->k_cols, &hdr) != Q4_OK) return;

    const int use_ref = (flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    const int base_is_ddr = q4_ptr_is_ddr(vtcm, W->data);
    if (!base_is_ddr && row_start == 0u && row_count == W->n_rows && y_stride == W->n_rows) {
        (void)q4_fitq_mat_forward_f32(ctx->sess, W->data, cap, W->n_rows, W->k_cols,
                                      X, preq_x, preq_sc, preq_sum, batch_k, use_ref, NULL, Y);
        return;
    }
#endif
    if ((row_start & 511u) != 0u || (row_count & 511u) != 0u ||
        row_start + row_count > W->n_rows || !ctx->worker_dq || W->k_cols > 12288u) {
        if (row_start == 0u && row_count == W->n_rows && y_stride == W->n_rows) {
            (void)q4_fitq_mat_forward_f32(ctx->sess, W->data, cap, W->n_rows, W->k_cols,
                                          X, preq_x, preq_sc, preq_sum, batch_k, use_ref, NULL, Y);
        }
        return;
    }

    const uint32_t K       = W->k_cols;
    const uint32_t band0   = row_start >> 9;
    const uint32_t n_bands = row_count >> 9;
    const uint32_t n_kt    = K >> 4;
    const uint32_t nw_tile = q4_fitq_tile_words_u32(hdr.code_id);
    if (n_bands == 0u || n_kt == 0u || nw_tile == 0u) return;

    const uint8_t  *tiles_base = W->data + hdr.tiles_off;
    const uint16_t *srow_base  = (const uint16_t *)(W->data + hdr.srow_off);
    const uint8_t  *in_signs   = (hdr.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (W->data + hdr.insign_off)  : NULL;
    const uint8_t  *out_signs  = (hdr.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (W->data + hdr.outsign_off) : NULL;

    int use_hvx = 0;
#ifdef __hexagon__
    use_hvx = (!use_ref && ((uintptr_t)tiles_base & 127u) == 0u) ? 1 : 0;
    if (!use_ref && !use_hvx) {
        q4_note_scalar_fallback(ctx, W->layout_mode, W->qtype, batch_k * n_bands);
    }
#endif

    const uint32_t n_workers = q4_session_n_workers(ctx->sess);
    const size_t band_bytes  = (size_t)n_kt * nw_tile * 128u;
    uint32_t chunk_bands     = n_bands;
#ifdef __hexagon__
    int use_udma             = 0;
    q4_dma_ctx_t *dma = q4_session_dma(ctx->sess);
    uint8_t *vbuf[2]  = { NULL, NULL };
    if (use_hvx && !ctx->dma_busy_moe && dma && dma->udma_enabled && base_is_ddr &&
        vtcm && vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1] &&
        band_bytes > 0u && (band_bytes & 127u) == 0u &&
        band_bytes <= (size_t)vtcm->moe.expert_buf_bytes &&
        band_bytes <= 0x00F00000u) {
        uint32_t max_cb = vtcm->moe.expert_buf_bytes / (uint32_t)band_bytes;
        if (max_cb > 0u) {
            if (n_bands <= max_cb) {
                chunk_bands = n_bands;
            } else {
                chunk_bands = (max_cb > 4u) ? 4u : max_cb;
                if (chunk_bands > (n_bands >> 1)) chunk_bands = n_bands >> 1;
                if (chunk_bands == 0u) chunk_bands = 1u;
            }
            if ((uint64_t)chunk_bands * (uint64_t)band_bytes <= 0x00F00000ULL) {
                vbuf[0] = vtcm->moe.expert_buf[0];
                vbuf[1] = vtcm->moe.expert_buf[1];
                q4_vtcm_preload_drain(ctx);
                use_udma = 1;
            }
        }
    }
#endif

    const int has_rot_out = (hdr.rot_out > 1u || out_signs != NULL) ? 1 : 0;
    const int do_band_rot = (has_rot_out && hdr.rot_out <= 512u) ? 1 : 0;

    /* Wave 3C-2 (D1b): Scratch for xq_buf (<= 8 * K B): act_q8_buf if available & not aliasing preq_x,
     * else worker_dq + 73728u ([288 KiB .. 576 KiB) -> 288 KiB strictly disjoint from
     * splits==1 [0..217.5 KiB) & splits>1 [0..220 KiB) across all nw<=12, K<=12288, step_run<=8!). */
    const int can_k8 = (use_hvx && hdr.code_id == 3u) ? 1 : 0;
    const uint32_t max_st = (can_k8 && batch_k >= 5u) ? 8u : 4u;
    int8_t *xq_stage = (!preq_x && ctx->act_q8_buf && (size_t)ctx->act_q8_cap_k * 12288u >= (size_t)max_st * K)
                     ? ctx->act_q8_buf
                     : (int8_t *)(ctx->worker_dq + 73728u);
    float *xrot_1t = ctx->worker_dq; /* 48 KiB free before GEMV dispatch */

    float   sc_loc[8];
    int32_t sum_loc[8];
    int     pinned_vbuf0 = 0;

    for (uint32_t t0 = 0u; t0 < batch_k; ) {
        const uint32_t rem = batch_k - t0;
        uint32_t step_real, step_run;
        if (can_k8 && rem >= 5u) {
            step_real = (rem >= 8u) ? 8u : rem;
            step_run  = 8u;
        } else if (rem >= 4u) {
            step_real = 4u;
            step_run  = 4u;
        } else if (rem == 3u && use_hvx) {
            step_real = 3u;
            step_run  = 4u;
        } else if (rem >= 2u) {
            step_real = 2u;
            step_run  = 2u;
        } else {
            step_real = 1u;
            step_run  = 1u;
        }
        const int8_t  *cur_xq;
        const float   *cur_sc;
        const int32_t *cur_sum;

#ifdef __hexagon__
        if (use_udma && !pinned_vbuf0) {
            const uint32_t cb0 = (n_bands < chunk_bands) ? n_bands : chunk_bands;
            const uint8_t *src0 = tiles_base + (size_t)band0 * band_bytes;
            if (q4_dma_copy_async_1d(dma, 0u, vbuf[0], src0,
                                     (uint32_t)((size_t)cb0 * band_bytes), 1) != Q4_OK) {
                use_udma    = 0;
                chunk_bands = n_bands;
            }
        }
#endif

        if (preq_x) {
            if (step_real < step_run) {
                memcpy(xq_stage, preq_x + (size_t)t0 * K, (size_t)step_real * K);
                memset(xq_stage + (size_t)step_real * K, 0, (size_t)(step_run - step_real) * K);
                for (uint32_t s = 0u; s < step_real; ++s) {
                    sc_loc[s]  = preq_sc[t0 + s];
                    sum_loc[s] = preq_sum[t0 + s];
                }
                for (uint32_t s = step_real; s < step_run; ++s) {
                    sc_loc[s]  = 0.0f;
                    sum_loc[s] = 0;
                }
                cur_xq  = xq_stage;
                cur_sc  = sc_loc;
                cur_sum = sum_loc;
            } else {
                cur_xq  = preq_x + (size_t)t0 * K;
                cur_sc  = preq_sc + t0;
                cur_sum = preq_sum + t0;
            }
        } else {
            for (uint32_t s = 0u; s < step_real; ++s) {
                q4_fitq_quant_act_row_i8(X + (size_t)(t0 + s) * K, K,
                                         hdr.rot_in, in_signs, use_hvx, xrot_1t,
                                         xq_stage + (size_t)s * K, &sc_loc[s], &sum_loc[s]);
            }
            if (step_real < step_run) {
                memset(xq_stage + (size_t)step_real * K, 0, (size_t)(step_run - step_real) * K);
                for (uint32_t s = step_real; s < step_run; ++s) {
                    sc_loc[s]  = 0.0f;
                    sum_loc[s] = 0;
                }
            }
            cur_xq  = xq_stage;
            cur_sc  = sc_loc;
            cur_sum = sum_loc;
        }

        uint32_t slot = 0u;
        for (uint32_t b0 = 0u; b0 < n_bands; ) {
            const uint32_t cb = (n_bands - b0 < chunk_bands) ? (n_bands - b0) : chunk_bands;
            const uint32_t *cur_tiles = (const uint32_t *)(tiles_base + (size_t)(band0 + b0) * band_bytes);
#ifdef __hexagon__
            if (use_udma) {
                if (!pinned_vbuf0) {
                    (void)q4_dma_wait_all(dma);
                    if (b0 + cb < n_bands) {
                        const uint32_t b1  = b0 + cb;
                        const uint32_t cb1 = (n_bands - b1 < chunk_bands) ? (n_bands - b1) : chunk_bands;
                        const uint8_t *src1 = tiles_base + (size_t)(band0 + b1) * band_bytes;
                        (void)q4_dma_copy_async_1d(dma, slot ^ 1u, vbuf[slot ^ 1u], src1,
                                                   (uint32_t)((size_t)cb1 * band_bytes), 1);
                    } else if (chunk_bands == n_bands) {
                        pinned_vbuf0 = 1;
                    }
                }
                cur_tiles = (const uint32_t *)vbuf[slot];
            }
#endif
            uint32_t cb_splits = 1u;
            if (cb < n_workers && n_workers > 1u) {
                if ((n_workers % cb) == 0u) {
                    cb_splits = n_workers / cb;
                } else if (cb == 4u && n_workers == 6u) {
                    cb_splits = 3u;
                } else {
                    cb_splits = n_workers / cb;
                    if (cb_splits < 1u) cb_splits = 1u;
                }
                if (cb_splits > 12u / cb) cb_splits = 12u / cb;
                if (cb_splits > n_kt) cb_splits = n_kt;
                if (cb_splits < 1u) cb_splits = 1u;
            }

            q4_fitq_dec_job_t dj;
            dj.tiles       = cur_tiles;
            dj.srow        = srow_base + (size_t)(band0 + b0) * 512u;
            dj.out_signs   = out_signs ? (out_signs + (size_t)(band0 + b0) * 64u) : NULL;
            dj.x_q         = cur_xq;
            dj.sc_loc      = cur_sc;
            dj.sum_loc     = cur_sum;
            dj.Y_t0        = Y + (size_t)t0 * y_stride + (size_t)b0 * 512u;
            dj.worker_dq   = ctx->worker_dq;
            dj.y_stride    = y_stride;
            dj.n_bands     = cb;
            dj.n_kt        = n_kt;
            dj.nw_tile     = nw_tile;
            dj.code_id     = hdr.code_id;
            dj.a_stride    = K;
            dj.step_real   = step_real;
            dj.step_run    = step_run;
            dj.splits      = cb_splits;
            dj.rot_out     = hdr.rot_out;
            dj.do_band_rot = do_band_rot;
            dj.use_hvx     = use_hvx;
            dj.unit_f32    = hdr.unit_f32;
            dj.c256        = hdr.c256;
            q4_submk_barrier_init(&dj.bar);

            if (n_workers > 1u && cb * cb_splits > 1u) {
                q4_pool_dispatch(ctx->sess, q4_fitq_dec_worker, &dj);
            } else {
                q4_fitq_dec_worker(&dj, 0u, 1u);
            }
            b0   += cb;
            slot ^= 1u;
        }
        (void)slot;

        if (has_rot_out && !do_band_rot) {
            const uint8_t *os = out_signs ? (out_signs + (size_t)band0 * 64u) : NULL;
            for (uint32_t s = 0u; s < step_real; ++s) {
                q4_fitq_rot_out_inplace(Y + (size_t)(t0 + s) * y_stride, row_count, hdr.rot_out, os);
            }
        }
        t0 += step_real;
    }
#ifdef __hexagon__
    if (use_udma) {
        (void)q4_dma_wait_all(dma);
    }
#endif
    (void)pinned_vbuf0;
    (void)band_bytes;
}

/* =========================================================================
 * Harmony V7 Phase-D: Dense Q4_LAYOUT_HVX_FITQ2_32 ("FTQ2") Native Paths
 *   - Zero-malloc 8T dense FTQ2 decode with uDMA srcbypass=1 VTCM ping-pong
 *     (0 l2fetch per NG-HW-08!) for fq1p5/fq3/fq4 (whole-token k=1..8 AND
 *     fused block-128 A8 k=1..4) + direct FP32 s_row epilogues.
 *   - Clean delegation to q4_fitq2_mat_forward_slice_f32 for plain8,
 *     non-barbell trellis (fq5/fq6/fq2p5/etc.), non-512 n_rows, TILE_INMAJOR,
 *     or generic block sizes.
 *   - 100% additive; FITQ 1.0 (FTQ1) paths above remain bit-for-bit unchanged.
 * ========================================================================= */
static inline void q4_fitq2_quant_act_row(const float *xs, uint32_t K, uint32_t b_a8,
                                          uint16_t rot_in, const uint8_t *in_signs,
                                          int use_hvx, float *xrot,
                                          int8_t *xq_out, float *sc_out, int32_t *sum_out) {
#ifdef __hexagon__
    if (use_hvx && b_a8 == K && rot_in == 512u && (K & 511u) == 0u &&
        (((uintptr_t)xs | (uintptr_t)xrot | (uintptr_t)xq_out) & 127u) == 0u &&
        (((uintptr_t)in_signs & 3u) == 0u)) {
        q4_hvx_fwht512_quant_i8_sum_v81(xs, in_signs, K >> 9, xrot, xq_out, sc_out, sum_out);
        return;
    }
#endif
    memcpy(xrot, xs, (size_t)K * sizeof(float));
    if (rot_in > 1u || in_signs != NULL) {
        q4_fitq_rot_in_inplace(xrot, K, rot_in, in_signs);
    }
    q4_fitq2_quant_a8_blocks(xrot, K, b_a8, xq_out, sc_out, sum_out, use_hvx);
}

typedef struct {
    const float   *X;
    int8_t        *xq_out;
    float         *sc_out;
    int32_t       *sum_out;
    float         *worker_dq;
    const uint8_t *in_signs;
    uint32_t       batch_k;
    uint32_t       k_cols;
    uint32_t       b_a8;
    uint32_t       n_blocks;
    uint16_t       rot_in;
    int            use_hvx;
} q4_fitq2_preq_job_t;

static void q4_fitq2_preq_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_fitq2_preq_job_t *j = (const q4_fitq2_preq_job_t *)arg;
    float *xrot = j->worker_dq + (size_t)wid * 12288u;
    for (uint32_t t = wid; t < j->batch_k; t += nw) {
        q4_fitq2_quant_act_row(j->X + (size_t)t * j->k_cols, j->k_cols, j->b_a8,
                               j->rot_in, j->in_signs, j->use_hvx, xrot,
                               j->xq_out + (size_t)t * j->k_cols,
                               j->sc_out + (size_t)t * j->n_blocks,
                               j->sum_out + (size_t)t * j->n_blocks);
    }
}

typedef struct {
    const uint32_t   *tiles;
    const float      *srow;        /* FP32 s_row starting at band0 * 512 */
    const uint8_t    *out_signs;   /* NULL or starting at band0 * 64 */
    const int8_t     *x_q;
    const float      *sc_loc;      /* [step_run * n_blocks] */
    const int32_t    *sum_loc;     /* [step_run * n_blocks] */
    float            *Y_t0;
    float            *worker_dq;
    uint32_t          y_stride;
    uint32_t          n_bands;
    uint32_t          n_kt;
    uint32_t          n_blocks;
    uint32_t          nw_tile;
    uint32_t          code_id;
    uint32_t          a_stride;
    uint32_t          step_real;
    uint32_t          step_run;
    uint32_t          splits;
    uint16_t          rot_out;
    int               do_band_rot;
    int               is_whole;
    int               use_hvx;
    float             unit_f32;
    int32_t           c256;
    q4_submk_barrier_t bar;
} q4_fitq2_dec_job_t;

static inline void q4_fitq2_dec_write_band(const q4_fitq2_dec_job_t *j, uint32_t band, uint32_t s,
                                           const void *acc512, float *y_stage_512) {
    float *y_dst = j->Y_t0 + (size_t)s * j->y_stride + (size_t)band * 512u;
    const int aligned = (((uintptr_t)y_dst & 127u) == 0u) ? 1 : 0;
    float *y_work = aligned ? y_dst : y_stage_512;
    const float *sr = j->srow + (size_t)band * 512u;
    if (j->is_whole) {
        const float sm = j->sc_loc[s] * j->unit_f32;
        q4_fitq2_epilogue_f32_512((const int32_t *)acc512, sr, sm, j->sum_loc[s],
                                  j->c256, y_work, j->use_hvx);
    } else {
        q4_fitq2_blk128_finish_f32_512((const float *)acc512, sr, j->unit_f32,
                                       y_work, j->use_hvx);
    }
    if (j->do_band_rot) {
        const uint8_t *os = j->out_signs ? (j->out_signs + (size_t)band * 64u) : NULL;
        q4_fitq_rot_out_inplace(y_work, 512u, j->rot_out, os);
    }
    if (!aligned) {
        memcpy(y_dst, y_work, 512u * sizeof(float));
    }
}

static void q4_fitq2_dec_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_fitq2_dec_job_t *j = (q4_fitq2_dec_job_t *)arg;
    const size_t band_u32 = (size_t)j->n_kt * j->nw_tile * 32u;

    if (j->splits == 1u) {
        /* 4640 floats (18,560 B, 128B aligned) per worker -> 12 * 4640 = 217.5 KiB < 336 KiB tail! */
        float *w_base = j->worker_dq + (size_t)wid * 4640u;
        if (j->is_whole) {
            int32_t *acc_l1  = (int32_t *)w_base;
            float   *y_stage = w_base + 4096u;
            for (uint32_t band = wid; band < j->n_bands; band += nw) {
                const uint32_t *tp = j->tiles + (size_t)band * band_u32;
                q4_fitq2_run_whole_slice(tp, j->code_id, j->x_q, j->a_stride, acc_l1,
                                         j->n_kt, j->step_run, j->use_hvx, 0u);
                for (uint32_t s = 0u; s < j->step_real; ++s) {
                    q4_fitq2_dec_write_band(j, band, s, acc_l1 + (size_t)s * 512u, y_stage);
                }
            }
        } else {
            float   *y_swz   = w_base;
            int32_t *blk_tmp = (int32_t *)(w_base + 2048u);
            float   *y_stage = w_base + 4096u;
            for (uint32_t band = wid; band < j->n_bands; band += nw) {
                const uint32_t *tp = j->tiles + (size_t)band * band_u32;
                q4_fitq2_run_blk128_slice(tp, j->code_id, j->x_q, j->a_stride,
                                          j->sc_loc, j->sum_loc, j->n_blocks,
                                          blk_tmp, y_swz, j->n_blocks,
                                          j->step_run, j->use_hvx, 0u);
                for (uint32_t s = 0u; s < j->step_real; ++s) {
                    q4_fitq2_dec_write_band(j, band, s, y_swz + (size_t)s * 512u, y_stage);
                }
            }
        }
        return;
    }

    /* K-split path (n_bands * splits <= 12; strictly below +336 KiB xq/sc/sum tail!):
     *   whole:  acc_pool [0..192 KiB), y_stage [196..220 KiB)
     *   blk128: y_swz_pool [0..96 KiB), blk_tmp [96..192 KiB), y_stage [192..216 KiB) */
    int32_t *acc_pool = (int32_t *)j->worker_dq;
    int32_t *blk_tmp  = (int32_t *)(j->worker_dq + 24576u + (size_t)wid * 2048u);
    float   *y_stage  = j->worker_dq + (j->is_whole ? 50176u : 49152u) + (size_t)wid * 512u;
    const uint32_t n_tasks = j->n_bands * j->splits;

    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t band = tid / j->splits;
        const uint32_t sp   = tid % j->splits;
        if (j->is_whole) {
            const uint32_t kt0 = (j->n_kt * sp) / j->splits;
            const uint32_t kt1 = (j->n_kt * (sp + 1u)) / j->splits;
            const uint32_t *tp = j->tiles + ((size_t)band * j->n_kt + kt0) * j->nw_tile * 32u;
            int32_t *dst = acc_pool + (size_t)tid * j->step_run * 512u;
            q4_fitq2_run_whole_slice(tp, j->code_id, j->x_q + (size_t)kt0 * 16u, j->a_stride,
                                     dst, kt1 - kt0, j->step_run, j->use_hvx, 0u);
        } else {
            const uint32_t b0  = (j->n_blocks * sp) / j->splits;
            const uint32_t b1  = (j->n_blocks * (sp + 1u)) / j->splits;
            const uint32_t kt0 = b0 * 8u;
            const uint32_t *tp = j->tiles + ((size_t)band * j->n_kt + kt0) * j->nw_tile * 32u;
            float *dst = ((float *)acc_pool) + (size_t)tid * j->step_run * 512u;
            q4_fitq2_run_blk128_slice(tp, j->code_id, j->x_q + (size_t)kt0 * 16u, j->a_stride,
                                      j->sc_loc + b0, j->sum_loc + b0, j->n_blocks,
                                      blk_tmp, dst, b1 - b0, j->step_run, j->use_hvx, 0u);
        }
    }

    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;
    if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;

    const uint32_t n_ep = j->n_bands * j->step_real;
    for (uint32_t idx = wid; idx < n_ep; idx += nw) {
        const uint32_t band = idx / j->step_real;
        const uint32_t s    = idx % j->step_real;
        if (j->is_whole) {
            int32_t *acc0 = acc_pool + ((size_t)(band * j->splits) * j->step_run + s) * 512u;
            for (uint32_t sp = 1u; sp < j->splits; ++sp) {
                q4_fitq_acc_add_512(acc0,
                    acc_pool + ((size_t)(band * j->splits + sp) * j->step_run + s) * 512u);
            }
            q4_fitq2_dec_write_band(j, band, s, acc0, y_stage);
        } else {
            float *y0 = ((float *)acc_pool) + ((size_t)(band * j->splits) * j->step_run + s) * 512u;
            for (uint32_t sp = 1u; sp < j->splits; ++sp) {
                q4_fitq2_f32_acc_add_512(y0,
                    ((float *)acc_pool) + ((size_t)(band * j->splits + sp) * j->step_run + s) * 512u);
            }
            q4_fitq2_dec_write_band(j, band, s, y0, y_stage);
        }
    }
}

static __attribute__((noinline)) void q4_linear_fitq2_f32(
    q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
    const float *X, uint32_t batch_k,
    uint32_t row_start, uint32_t row_count,
    uint32_t flags, float *Y, uint32_t y_stride,
    const int8_t *preq_x, const float *preq_sc, const int32_t *preq_sum,
    uint32_t preq_b_a8) {
    const uint32_t cap = q4_fitq_max_bytes(W);
    q4_fitq2_mat_hdr_t hdr __attribute__((aligned(128)));
    if (q4_fitq2_read_validate_hdr(W->data, cap, W->qtype, W->n_rows, W->k_cols, &hdr) != Q4_OK) return;

    const int use_ref = (flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const uint32_t K = W->k_cols;
    const uint32_t b_a8 = q4_fitq2_eff_a8_block(K, hdr.a8_block_size);
    const uint32_t n_blocks = (b_a8 > 0u) ? (K / b_a8) : 0u;
    const int is_whole   = (b_a8 == K) ? 1 : 0;
    const int is_blk128  = (!is_whole && b_a8 == 128u) ? 1 : 0;
    const int is_plain8  = (hdr.code_id == 15u) ? 1 : 0;
    const int is_inmajor = ((hdr.flags & Q4_FITQ2_FLAG_TILE_INMAJOR) != 0u) ? 1 : 0;
    const uint32_t n_workers = q4_session_n_workers(ctx->sess);

    int base_is_ddr = 1;
#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    base_is_ddr = q4_ptr_is_ddr(vtcm, W->data) ? 1 : 0;
#endif

    if (!base_is_ddr || is_plain8 || is_inmajor || !(is_whole || is_blk128) ||
        (row_start & 511u) != 0u || (row_count & 511u) != 0u ||
        row_start + row_count > W->n_rows || !ctx->worker_dq ||
        K > 12288u || n_blocks == 0u || n_blocks > 256u ||
        n_workers > Q4_DSP_MAX_WORKERS || (preq_x && preq_b_a8 != b_a8)) {
        (void)q4_fitq2_mat_forward_slice_f32(ctx->sess, W->data, cap, W->qtype,
                                             W->n_rows, W->k_cols, row_start, row_count,
                                             X, preq_x, preq_sc, preq_sum, preq_b_a8,
                                             batch_k, use_ref, NULL, Y, y_stride);
        return;
    }

    const uint32_t band0   = row_start >> 9;
    const uint32_t n_bands = row_count >> 9;
    const uint32_t n_kt    = K >> 4;
    const uint32_t nw_tile = q4_fitq2_tile_words(W->qtype);
    const int32_t  c256    = q4_fitq2_code_c256(hdr.code_id);
    if (n_bands == 0u || n_kt == 0u || nw_tile == 0u) return;

    const uint8_t *tiles_base = W->data + hdr.tiles_off;
    const float   *srow_base  = (const float *)(W->data + hdr.srow_off);
    const uint8_t *in_signs   = (hdr.flags & Q4_FITQ2_FLAG_IN_SIGNS)  ? (W->data + hdr.insign_off)  : NULL;
    const uint8_t *out_signs  = (hdr.flags & Q4_FITQ2_FLAG_OUT_SIGNS) ? (W->data + hdr.outsign_off) : NULL;

    const int is_barbell = q4_fitq2_is_fast_barbell_code(hdr.code_id);
    int use_hvx = 0;
#ifdef __hexagon__
    use_hvx = (!use_ref && ((uintptr_t)tiles_base & 127u) == 0u) ? 1 : 0;
    if (!use_ref && (!use_hvx || !is_barbell)) {
        q4_note_scalar_fallback(ctx, W->layout_mode, W->qtype, batch_k * n_bands);
    }
#endif

    const size_t band_bytes = (size_t)n_kt * nw_tile * 128u;
    uint32_t chunk_bands    = n_bands;
#ifdef __hexagon__
    int use_udma = 0;
    q4_dma_ctx_t *dma = q4_session_dma(ctx->sess);
    uint8_t *vbuf[2]  = { NULL, NULL };
    if (use_hvx && is_barbell && !ctx->dma_busy_moe && dma && dma->udma_enabled &&
        base_is_ddr && vtcm && vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1] &&
        band_bytes > 0u && (band_bytes & 127u) == 0u &&
        band_bytes <= (size_t)vtcm->moe.expert_buf_bytes &&
        band_bytes <= 0x00F00000u) {
        uint32_t max_cb = vtcm->moe.expert_buf_bytes / (uint32_t)band_bytes;
        if (max_cb > 0u) {
            if (n_bands <= max_cb) {
                chunk_bands = n_bands;
            } else {
                chunk_bands = (max_cb > 4u) ? 4u : max_cb;
                if (chunk_bands > (n_bands >> 1)) chunk_bands = n_bands >> 1;
                if (chunk_bands == 0u) chunk_bands = 1u;
            }
            if ((uint64_t)chunk_bands * (uint64_t)band_bytes <= 0x00F00000ULL) {
                vbuf[0] = vtcm->moe.expert_buf[0];
                vbuf[1] = vtcm->moe.expert_buf[1];
                q4_vtcm_preload_drain(ctx);
                use_udma = 1;
            }
        }
    }
#endif

    const int has_rot_out = (hdr.rot_out > 1u || out_signs != NULL) ? 1 : 0;
    const int do_band_rot = (has_rot_out && hdr.rot_out <= 512u) ? 1 : 0;
    const int can_k8      = (use_hvx && is_whole && is_barbell) ? 1 : 0;

    /* Disjoint worker_dq tail [336 KiB .. 576 KiB) (strictly above [0..220 KiB) worker scratch):
     *   xq_stage  @ +86016u floats (336 KiB, 96 KiB for up to 8 x 12288 B)
     *   sc_stage  @ +110592u floats (432 KiB, 4 KiB for up to 4 x 256 floats)
     *   sum_stage @ +111616u floats (436 KiB, 4 KiB for up to 4 x 256 int32s) */
    int8_t  *xq_stage  = (int8_t  *)(ctx->worker_dq + 86016u);
    float   *sc_stage  =            (ctx->worker_dq + 110592u);
    int32_t *sum_stage = (int32_t *)(ctx->worker_dq + 111616u);
    float   *xrot_1t   = ctx->worker_dq; /* [0..48 KiB), free before GEMV dispatch */
    int pinned_vbuf0   = 0;

    for (uint32_t t0 = 0u; t0 < batch_k; ) {
        const uint32_t rem = batch_k - t0;
        uint32_t step_real, step_run;
        if (can_k8 && rem >= 7u) {
            step_real = (rem >= 8u) ? 8u : rem;
            step_run  = 8u;
        } else if (can_k8 && rem >= 5u) {
            step_real = rem;
            step_run  = 6u;
        } else if (rem >= 4u) {
            step_real = 4u;
            step_run  = 4u;
        } else if (rem == 3u && use_hvx && is_barbell) {
            step_real = 3u;
            step_run  = 4u;
        } else if (rem >= 2u) {
            step_real = 2u;
            step_run  = 2u;
        } else {
            step_real = 1u;
            step_run  = 1u;
        }

#ifdef __hexagon__
        if (use_udma && !pinned_vbuf0) {
            const uint32_t cb0 = (n_bands < chunk_bands) ? n_bands : chunk_bands;
            const uint8_t *src0 = tiles_base + (size_t)band0 * band_bytes;
            if (q4_dma_copy_async_1d(dma, 0u, vbuf[0], src0,
                                     (uint32_t)((size_t)cb0 * band_bytes), 1) != Q4_OK) {
                use_udma    = 0;
                chunk_bands = n_bands;
            }
        }
#endif

        const int8_t  *cur_xq;
        const float   *cur_sc;
        const int32_t *cur_sum;
        if (preq_x) {
            if (step_real < step_run) {
                memcpy(xq_stage, preq_x + (size_t)t0 * K, (size_t)step_real * K);
                memset(xq_stage + (size_t)step_real * K, 0, (size_t)(step_run - step_real) * K);
                memcpy(sc_stage, preq_sc + (size_t)t0 * n_blocks, (size_t)step_real * n_blocks * sizeof(float));
                memset(sc_stage + (size_t)step_real * n_blocks, 0, (size_t)(step_run - step_real) * n_blocks * sizeof(float));
                memcpy(sum_stage, preq_sum + (size_t)t0 * n_blocks, (size_t)step_real * n_blocks * sizeof(int32_t));
                memset(sum_stage + (size_t)step_real * n_blocks, 0, (size_t)(step_run - step_real) * n_blocks * sizeof(int32_t));
                cur_xq  = xq_stage;
                cur_sc  = sc_stage;
                cur_sum = sum_stage;
            } else {
                cur_xq  = preq_x   + (size_t)t0 * K;
                cur_sc  = preq_sc  + (size_t)t0 * n_blocks;
                cur_sum = preq_sum + (size_t)t0 * n_blocks;
            }
        } else {
            for (uint32_t s = 0u; s < step_real; ++s) {
                q4_fitq2_quant_act_row(X + (size_t)(t0 + s) * K, K, b_a8,
                                       hdr.rot_in, in_signs, use_hvx, xrot_1t,
                                       xq_stage + (size_t)s * K,
                                       sc_stage + (size_t)s * n_blocks,
                                       sum_stage + (size_t)s * n_blocks);
            }
            if (step_real < step_run) {
                memset(xq_stage + (size_t)step_real * K, 0, (size_t)(step_run - step_real) * K);
                memset(sc_stage + (size_t)step_real * n_blocks, 0, (size_t)(step_run - step_real) * n_blocks * sizeof(float));
                memset(sum_stage + (size_t)step_real * n_blocks, 0, (size_t)(step_run - step_real) * n_blocks * sizeof(int32_t));
            }
            cur_xq  = xq_stage;
            cur_sc  = sc_stage;
            cur_sum = sum_stage;
        }

        uint32_t slot = 0u;
        for (uint32_t b0 = 0u; b0 < n_bands; ) {
            const uint32_t cb = (n_bands - b0 < chunk_bands) ? (n_bands - b0) : chunk_bands;
            const uint32_t *cur_tiles = (const uint32_t *)(tiles_base + (size_t)(band0 + b0) * band_bytes);
#ifdef __hexagon__
            if (use_udma) {
                if (!pinned_vbuf0) {
                    (void)q4_dma_wait_all(dma);
                    if (b0 + cb < n_bands) {
                        const uint32_t b1  = b0 + cb;
                        const uint32_t cb1 = (n_bands - b1 < chunk_bands) ? (n_bands - b1) : chunk_bands;
                        const uint8_t *src1 = tiles_base + (size_t)(band0 + b1) * band_bytes;
                        (void)q4_dma_copy_async_1d(dma, slot ^ 1u, vbuf[slot ^ 1u], src1,
                                                   (uint32_t)((size_t)cb1 * band_bytes), 1);
                    } else if (chunk_bands == n_bands) {
                        pinned_vbuf0 = 1;
                    }
                }
                cur_tiles = (const uint32_t *)vbuf[slot];
            }
#endif
            const uint32_t split_lim = is_whole ? n_kt : n_blocks;
            uint32_t cb_splits = 1u;
            if (cb < n_workers && n_workers > 1u) {
                if ((n_workers % cb) == 0u) {
                    cb_splits = n_workers / cb;
                } else if (cb == 4u && n_workers == 6u) {
                    cb_splits = 3u;
                } else {
                    cb_splits = n_workers / cb;
                    if (cb_splits < 1u) cb_splits = 1u;
                }
                if (cb_splits > 12u / cb) cb_splits = 12u / cb;
                if (cb_splits > split_lim) cb_splits = split_lim;
                if (cb_splits < 1u) cb_splits = 1u;
            }

            q4_fitq2_dec_job_t dj;
            dj.tiles       = cur_tiles;
            dj.srow        = srow_base + (size_t)(band0 + b0) * 512u;
            dj.out_signs   = out_signs ? (out_signs + (size_t)(band0 + b0) * 64u) : NULL;
            dj.x_q         = cur_xq;
            dj.sc_loc      = cur_sc;
            dj.sum_loc     = cur_sum;
            dj.Y_t0        = Y + (size_t)t0 * y_stride + (size_t)b0 * 512u;
            dj.worker_dq   = ctx->worker_dq;
            dj.y_stride    = y_stride;
            dj.n_bands     = cb;
            dj.n_kt        = n_kt;
            dj.n_blocks    = n_blocks;
            dj.nw_tile     = nw_tile;
            dj.code_id     = hdr.code_id;
            dj.a_stride    = K;
            dj.step_real   = step_real;
            dj.step_run    = step_run;
            dj.splits      = cb_splits;
            dj.rot_out     = hdr.rot_out;
            dj.do_band_rot = do_band_rot;
            dj.is_whole    = is_whole;
            dj.use_hvx     = use_hvx;
            dj.unit_f32    = hdr.unit_f32;
            dj.c256        = c256;
            q4_submk_barrier_init(&dj.bar);

            if (n_workers > 1u && cb * cb_splits > 1u) {
                q4_pool_dispatch(ctx->sess, q4_fitq2_dec_worker, &dj);
            } else {
                q4_fitq2_dec_worker(&dj, 0u, 1u);
            }
            b0   += cb;
            slot ^= 1u;
        }
        (void)slot;

        if (has_rot_out && !do_band_rot) {
            const uint8_t *os = out_signs ? (out_signs + (size_t)band0 * 64u) : NULL;
            for (uint32_t s = 0u; s < step_real; ++s) {
                q4_fitq_rot_out_inplace(Y + (size_t)(t0 + s) * y_stride, row_count, hdr.rot_out, os);
            }
        }
        t0 += step_real;
    }
#ifdef __hexagon__
    if (use_udma) {
        (void)q4_dma_wait_all(dma);
    }
#endif
    (void)pinned_vbuf0;
    (void)band_bytes;
}

#ifndef __hexagon__
/* Exact bit-for-bit host emulations of the 5 V5-A + W8A16 HMX .S kernels so
 * test_golden_host (Q4_HOST_THREADS=8,6,1) exercises the exact same 3-stage
 * barrier pipeline, act_cache reuse, bias shift p, and deswizzle! */
static void q4_fitq_hmx_quant_act_u16_host(const float *src_f32, uint32_t k_cols,
                                           uint16_t *dst_u16, float *sx_out,
                                           int32_t *sum_a16_out, float *l2_a_out) {
    float amax = 0.0f;
    for (uint32_t c = 0u; c < k_cols; ++c) {
        float a = fabsf(src_f32[c]);
        if (a > amax) amax = a;
    }
    const float sx = amax * (256.0f / 32767.0f);
    *sx_out = sx;
    if (!(amax > 0.0f)) {
        for (uint32_t c = 0u; c < k_cols; ++c) dst_u16[c] = 0x8000u;
        *sum_a16_out = 0;
        *l2_a_out = 0.0f;
        return;
    }
    const float inv = 32767.0f / amax;
    int32_t sum_a = 0;
    float l2_a = 0.0f;
    for (uint32_t c = 0u; c < k_cols; ++c) {
        float v = src_f32[c] * inv;
        int32_t q = (int32_t)nearbyintf(v);
        if (q >  32767) q =  32767;
        if (q < -32767) q = -32767;
        dst_u16[c] = (uint16_t)((uint32_t)q ^ 0x8000u);
        sum_a += q;
        float qf = (float)q * (1.0f / 256.0f);
        l2_a += qf * qf;
    }
    *sum_a16_out = sum_a;
    *l2_a_out = l2_a;
}

static void q4_fitq_hmx_unpack_crot_sym_host(const uint32_t *tiles_slice,
                                             int8_t *wgt_base,
                                             uint32_t kt0, uint32_t kt_cnt, uint32_t n_kt_tot,
                                             int32_t *sum_w_512, uint32_t *l2_w_512) {
    const uint32_t k_cols = n_kt_tot << 4;
    memset(sum_w_512, 0, 512u * sizeof(int32_t));
    memset(l2_w_512, 0, 512u * sizeof(uint32_t));
    uint8_t tile_u8[256] = {0};
    for (uint32_t kt = 0u; kt < kt_cnt; ++kt) {
        const uint32_t *tk = tiles_slice + (size_t)kt * 1024u;
        const uint32_t c0  = (kt0 + kt) << 4;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            if (fitq_decode_tile32_lane(tk, lane, FITQ_CODE_T4, tile_u8, NULL) != 0) {
                for (uint32_t zi = 0u; zi < 256u; ++zi) tile_u8[zi] = 0u;
            }
            for (uint32_t tr = 0u; tr < 16u; ++tr) {
                int8_t *dst = wgt_base + ((size_t)tr * 32u + lane) * k_cols + c0;
                int32_t sw = 0;
                uint32_t l2 = 0u;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    int32_t qs = (int32_t)tile_u8[tr * 16u + c] - 29;
                    dst[c] = (int8_t)qs;
                    sw += qs;
                    l2 += (uint32_t)(qs * qs);
                }
                sum_w_512[tr * 32u + lane] += sw;
                l2_w_512[tr * 32u + lane]  += l2;
            }
        }
    }
}

static void q4_fitq_hmx_build_bias_w8a16_host(uint32_t *bias_64,
                                              const int32_t *sum_w_32,
                                              const uint32_t *l2_w_32,
                                              const uint32_t *srow_h32,
                                              float *sc_dc_64,
                                              const float *params_2) {
    const float c_norm = params_2[0];
    const float unit   = params_2[1];
    for (uint32_t c = 0u; c < 32u; ++c) {
        float sqrt_l2 = (l2_w_32[c] > 0u) ? sqrtf((float)l2_w_32[c]) : 0.0f;
        float f = c_norm * sqrt_l2 + 6.0f;
        uint32_t fb;
        memcpy(&fb, &f, 4);
        int32_t p = (int32_t)(fb >> 23) - 141;
        if (p < 0)  p = 0;
        if (p > 15) p = 15;
        uint32_t pu = (uint32_t)p;
        bias_64[c] = (16u - pu) << 10;
        int32_t half_r = (int32_t)((1u << pu) >> 1);
        uint32_t ub = (32768u << pu) + (uint32_t)half_r - ((uint32_t)sum_w_32[c] << 7);
        bias_64[32u + c] = ub;
        float sr = q4_f16_to_f32_bits((uint16_t)(srow_h32[c] & 0xFFFFu));
        float dc_eff = sr * unit;
        sc_dc_64[c]       = dc_eff * (float)(1u << pu);
        sc_dc_64[32u + c] = dc_eff;
    }
}

static void q4_fitq_hmx_gemm_32xK_w8a16_host(const uint16_t *act_32xK,
                                             const int8_t *wgt_32xK,
                                             uint16_t *out_u16_2k,
                                             const uint32_t *bias_64,
                                             uint32_t k_cols) {
    for (uint32_t r = 0u; r < 32u; ++r) {
        const uint16_t *ar = act_32xK + (size_t)r * k_cols;
        const uint32_t rp  = r >> 1;
        const uint32_t odd = r & 1u;
        for (uint32_t c = 0u; c < 32u; ++c) {
            const int8_t *wc = wgt_32xK + (size_t)c * k_cols;
            int64_t acc = 0;
            uint32_t k = 0u;
            /* 64 * 65535 * 128 = 5.37e8 << INT32_MAX: bit-exact to int64_t, auto-vectorizes! */
            for (; k + 64u <= k_cols; k += 64u) {
                int32_t blk = 0;
                for (uint32_t j = 0u; j < 64u; ++j) {
                    blk += (int32_t)ar[k + j] * (int32_t)wc[k + j];
                }
                acc += (int64_t)blk;
            }
            for (; k < k_cols; ++k) {
                acc += (int64_t)ar[k] * (int64_t)wc[k];
            }
            const uint32_t p  = 16u - (bias_64[c] >> 10);
            const int32_t  ib = (int32_t)bias_64[32u + c];
            int64_t v = (acc >> 8) + (int64_t)ib;
            int64_t q = v >> p;
            if (q < 0)     q = 0;
            if (q > 65535) q = 65535;
            out_u16_2k[rp * 64u + c * 2u + odd] = (uint16_t)q;
        }
    }
}

static void q4_fitq_hmx_epi_w8a16_rowpair_host(const uint16_t *out_rp_tr0,
                                               const float *sc_dc_band,
                                               const float *sx_pair,
                                               const float *dc_pair,
                                               float *dst_swz_2) {
    for (uint32_t tr = 0u; tr < 16u; ++tr) {
        const uint16_t *op     = out_rp_tr0 + (size_t)tr * 1024u;
        const float    *sc_eff = sc_dc_band + (size_t)tr * 64u;
        const float    *dc_eff = sc_eff + 32u;
        float          *d0     = dst_swz_2 + (size_t)tr * 32u;
        float          *d1     = dst_swz_2 + 512u + (size_t)tr * 32u;
        for (uint32_t c = 0u; c < 32u; ++c) {
            float v0 = (float)((int32_t)op[c * 2u + 0u] - 32768);
            float v1 = (float)((int32_t)op[c * 2u + 1u] - 32768);
            d0[c] = (v0 * sc_eff[c] + dc_pair[0] * dc_eff[c]) * sx_pair[0];
            d1[c] = (v1 * sc_eff[c] + dc_pair[1] * dc_eff[c]) * sx_pair[1];
        }
    }
}

static void q4_fitq_hvx_deswizzle_512_host(const float *src_swz, float *dst_512) {
    for (uint32_t r = 0u; r < 16u; ++r) {
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            dst_512[lane * 16u + r] = src_swz[r * 32u + lane];
        }
    }
}

/* Wave-v2.0 (C2/M2 + BS-S3): Exact host-ref emulations of the 4 W8A8 64xK (54.8 TOPS) .S kernels. */
static void q4_fitq_hmx_quant_act_u8_host(const float *src_f32, uint32_t k_cols,
                                          uint8_t *dst_u8, float *sx_out,
                                          int32_t *sum_a8_out, float *l2_a_out) {
    float amax = 0.0f;
    for (uint32_t c = 0u; c < k_cols; ++c) {
        float a = fabsf(src_f32[c]);
        if (a > amax) amax = a;
    }
    const float sx = amax * (1.0f / 127.0f);
    *sx_out = sx;
    if (!(amax > 0.0f)) {
        memset(dst_u8, 0x80, k_cols);
        *sum_a8_out = 0;
        *l2_a_out = 0.0f;
        return;
    }
    const float inv = 127.0f / amax;
    int32_t sum_a = 0;
    int32_t l2_i  = 0;
    for (uint32_t c = 0u; c < k_cols; ++c) {
        int32_t q = (int32_t)nearbyintf(src_f32[c] * inv);
        if (q >  127) q =  127;
        if (q < -127) q = -127;
        dst_u8[c] = (uint8_t)((uint32_t)q ^ 0x80u); /* [1..255], NG-ISA-12! */
        sum_a += q;
        l2_i  += q * q;
    }
    *sum_a8_out = sum_a;
    *l2_a_out   = (float)l2_i;
}

static void q4_fitq_hmx_build_bias_w8a8_host(uint32_t *bias_512b, const int32_t *sum_w_32,
                                             const uint32_t *l2_w_32, const uint32_t *srow_h32,
                                             float *sc_dc_64, const float *params_2) {
    const float c_norm = params_2[0];
    const float unit   = params_2[1];
    for (uint32_t c = 0u; c < 32u; ++c) {
        float f = c_norm * sqrtf((float)l2_w_32[c]) + 6.0f;
        uint32_t fb;
        memcpy(&fb, &f, 4);
        int32_t p = (int32_t)(fb >> 23) - 141;
        if (p < 0)  p = 0;
        if (p > 15) p = 15;
        uint32_t half_r = (1u << p) >> 1;
        uint32_t ib = (32768u << p) + half_r - ((uint32_t)sum_w_32[c] << 7);
        bias_512b[0u  + c] = (uint32_t)(16 - p) << 10;
        bias_512b[32u + c] = ib;
        bias_512b[64u + c] = (uint32_t)(24 - p) << 10;
        bias_512b[96u + c] = ib;
        float sr = q4_f16_to_f32_bits((uint16_t)srow_h32[c]);
        float dc_eff = sr * unit;
        sc_dc_64[32u + c] = dc_eff;
        sc_dc_64[0u  + c] = ldexpf(dc_eff, p);
    }
}

static void q4_fitq_hmx_gemm_64x64_k_u8s8_dual_host(const uint8_t *act_64xK,
                                                    const int8_t *wgt_Kx64,
                                                    uint8_t *out_8k,
                                                    const uint32_t *bias_1k,
                                                    uint32_t k_cols) {
    for (uint32_t half = 0u; half < 2u; ++half) {
        const int8_t   *wgt = wgt_Kx64 + (size_t)half * 32u * k_cols;
        const uint32_t *bh  = bias_1k  + (size_t)half * 128u;
        uint8_t        *ohi = out_8k   + (size_t)half * 4096u;
        uint8_t        *olo = ohi      + 2048u;
        for (uint32_t r = 0u; r < 64u; ++r) {
            const uint8_t *ar = act_64xK + (size_t)r * k_cols;
            const uint32_t q  = r >> 2;
            const uint32_t s  = r & 3u;
            for (uint32_t c = 0u; c < 32u; ++c) {
                const int8_t *wc = wgt + (size_t)c * k_cols;
                int32_t acc = 0;
                for (uint32_t k = 0u; k < k_cols; ++k) {
                    acc += (int32_t)ar[k] * (int32_t)wc[k];
                }
                int32_t p = 16 - (int32_t)(bh[c] >> 10);
                int32_t ib = (int32_t)bh[32u + c];
                int64_t v = ((int64_t)acc + (int64_t)ib) >> p;
                if (v < 0)     v = 0;
                if (v > 65535) v = 65535;
                ohi[q * 128u + s * 32u + c] = (uint8_t)((uint32_t)v >> 8);
                olo[q * 128u + s * 32u + c] = (uint8_t)((uint32_t)v & 0xFFu);
            }
        }
    }
}

static void q4_fitq_hmx_epi_w8a8_quad_host(const uint8_t *out_q_tr0,
                                           const float *sc_dc_band,
                                           const float *sx_quad,
                                           const float *dc_quad,
                                           float *dst_swz_4) {
    for (uint32_t tr = 0u; tr < 16u; ++tr) {
        const uint8_t *ohi    = out_q_tr0 + (size_t)tr * 4096u;
        const uint8_t *olo    = ohi + 2048u;
        const float   *sc_eff = sc_dc_band + (size_t)tr * 64u;
        const float   *dc_eff = sc_eff + 32u;
        for (uint32_t s = 0u; s < 4u; ++s) {
            float *d = dst_swz_4 + (size_t)s * 512u + (size_t)tr * 32u;
            for (uint32_t c = 0u; c < 32u; ++c) {
                uint32_t u16 = ((uint32_t)ohi[s * 32u + c] << 8) | (uint32_t)olo[s * 32u + c];
                float v = (float)((int32_t)u16 - 32768);
                d[c] = (v * sc_eff[c] + dc_quad[s] * dc_eff[c]) * sx_quad[s];
            }
        }
    }
}
#endif

typedef struct {
    float    max_norm_a;
    uint32_t k_cols;
    uint32_t batch_k;
    int      valid;
#ifndef __hexagon__
    uint8_t *host_act_arena; /* owned by caller on host-ref */
#endif
} q4_fitq_hmx_act_cache_t;

typedef struct q4_fitq_hmx_pipe_s q4_fitq_hmx_pipe_t;
typedef struct {
    const q4_fitq_hmx_pipe_t *p;
    uint32_t                  hslot;
} q4_fitq_hmx_arg_t;

struct __attribute__((aligned(64))) q4_fitq_hmx_pipe_s {
    q4_engine_ctx_t *ctx;
    q4_dma_ctx_t    *dma;
    const float     *X;
    const uint8_t   *src_tiles;    /* band0 raw FITQ-t4 tiles in DDR */
    const uint16_t  *srow_base;    /* band0 s_row_f16 in DDR */
    const uint8_t   *in_signs;
    const uint8_t   *out_signs;    /* NULL or band0 out_signs in DDR */
    float           *Y;
    uint8_t         *act_crot[4];  /* VTCM (or host arena) [n_m32][32*K*2 B] */
    uint8_t         *wgt_crot[2];  /* VTCM (or host arena) [16*32*K B] */
    uint8_t         *out_crot[2];  /* VTCM (or host arena) [n_m32*16*2048 B] */
    uint32_t        *bias_buf[2];  /* VTCM (or host arena) [16*64 u32] */
    uint8_t         *vbuf[2];      /* VTCM raw FITQ-t4 ping-pong when use_udma */
    float           *dst_swz;      /* DDR scratch [128 * 512] */
    int32_t         *sum_w_part;   /* DDR scratch [12 * 512] */
    uint32_t        *l2_w_part;    /* DDR scratch [12 * 512] */
    float           *sc_dc[3];     /* DDR scratch [3][16 * 64] (sc_eff+dc_eff) */
    float           *sx_tok;       /* DDR scratch [128] */
    float           *dc_tok;       /* DDR scratch [128] */
    uint32_t        *srow_h32_w;   /* DDR scratch [12 * 32] */
    float            w_max_l2_a[Q4_DSP_MAX_WORKERS];
    float            max_norm_a;
    float            bias_params[2]; /* [0]=1.0001f*max_norm_a, [1]=unit_f32 */
    float            dc_coeff;
    float            unit_f32;
    size_t           wgt_tile_bytes; /* 32 * K_in */
    uint32_t         raw_band_bytes; /* n_kt * 4096 */
    uint32_t         k_cols;
    uint32_t         n_kt;
    uint32_t         n_bands;
    uint32_t         batch_k;
    uint32_t         n_m32;
    uint32_t         y_stride;
    uint16_t         rot_in;
    uint16_t         rot_out;
    int              reuse_act;
    int              use_udma;
    int              use_w8a8;     /* 1 => 64xK W8A8 (U8xS8, 54.8 TOPS) for batch_k >= 33! */
    int              hmx_err;
    q4_fitq_hmx_arg_t hmx_args[2];
    q4_submk_barrier_t bar;
};

#ifdef __hexagon__
static void q4_fitq_hmx_cb(void *arg) {
    const q4_fitq_hmx_arg_t *ha = (const q4_fitq_hmx_arg_t *)arg;
    const q4_fitq_hmx_pipe_t *p = ha->p;
    const uint32_t hslot = ha->hslot;
    if (p->use_w8a8) {
        for (uint32_t mi = 0u; mi < p->n_m32; ++mi) {
            const uint8_t *ac = p->act_crot[mi];
            uint8_t *ob = p->out_crot[hslot] + (size_t)mi * 65536u;
            for (uint32_t tp = 0u; tp < 8u; ++tp) {
                q4_hmx_gemm_64x64_k_u8s8_dual_v81(
                    ac,
                    p->wgt_crot[hslot] + (size_t)(tp * 2u) * p->wgt_tile_bytes,
                    ob + (size_t)tp * 8192u,
                    p->bias_buf[hslot] + (size_t)tp * 256u,
                    p->k_cols);
            }
        }
        return;
    }
    for (uint32_t mi = 0u; mi < p->n_m32; ++mi) {
        const uint8_t *ac = p->act_crot[mi];
        uint8_t *ob = p->out_crot[hslot] + (size_t)mi * 16u * 2048u;
        for (uint32_t tr = 0u; tr < 16u; ++tr) {
            q4_hmx_gemm_32xK_w8a16_v81(
                ac,
                p->wgt_crot[hslot] + (size_t)tr * p->wgt_tile_bytes,
                ob + (size_t)tr * 2048u,
                p->bias_buf[hslot] + (size_t)tr * 64u,
                p->k_cols);
        }
    }
}
#else
static void q4_fitq_hmx_run_band_host(const q4_fitq_hmx_pipe_t *p, uint32_t hslot) {
    if (p->use_w8a8) {
        for (uint32_t mi = 0u; mi < p->n_m32; ++mi) {
            const uint8_t *ac = p->act_crot[mi];
            uint8_t *ob = p->out_crot[hslot] + (size_t)mi * 65536u;
            for (uint32_t tp = 0u; tp < 8u; ++tp) {
                q4_fitq_hmx_gemm_64x64_k_u8s8_dual_host(
                    ac,
                    (const int8_t *)(p->wgt_crot[hslot] + (size_t)(tp * 2u) * p->wgt_tile_bytes),
                    ob + (size_t)tp * 8192u,
                    p->bias_buf[hslot] + (size_t)tp * 256u,
                    p->k_cols);
            }
        }
        return;
    }
    for (uint32_t mi = 0u; mi < p->n_m32; ++mi) {
        const uint16_t *ac = (const uint16_t *)p->act_crot[mi];
        uint16_t *ob = (uint16_t *)(p->out_crot[hslot] + (size_t)mi * 16u * 2048u);
        for (uint32_t tr = 0u; tr < 16u; ++tr) {
            q4_fitq_hmx_gemm_32xK_w8a16_host(
                ac,
                (const int8_t *)(p->wgt_crot[hslot] + (size_t)tr * p->wgt_tile_bytes),
                ob + (size_t)tr * 1024u,
                p->bias_buf[hslot] + (size_t)tr * 64u,
                p->k_cols);
        }
    }
}
#endif

static inline void q4_fitq_hmx_prep1_band(const q4_fitq_hmx_pipe_t *p,
                                          const uint8_t *raw_band, uint32_t b_slot,
                                          uint32_t wid, uint32_t unpack_nw) {
    if (wid >= unpack_nw) return;
    const uint32_t kt0 = (p->n_kt * wid) / unpack_nw;
    const uint32_t kt1 = (p->n_kt * (wid + 1u)) / unpack_nw;
    const uint32_t kt_cnt = kt1 - kt0;
    const uint32_t *src_slice = (const uint32_t *)raw_band + (size_t)kt0 * 1024u;
    int32_t  *sw_dst = p->sum_w_part + (size_t)wid * 512u;
    uint32_t *l2_dst = p->l2_w_part  + (size_t)wid * 512u;
#ifdef __hexagon__
    const uint32_t n_kt_packed = kt_cnt | (p->n_kt << 16);
    q4_hvx_fitq_t4_unpack_crot_sym_v81(src_slice,
                                       p->wgt_crot[b_slot] + (size_t)kt0 * 512u,
                                       n_kt_packed, sw_dst, l2_dst);
#else
    q4_fitq_hmx_unpack_crot_sym_host(src_slice, (int8_t *)p->wgt_crot[b_slot],
                                     kt0, kt_cnt, p->n_kt, sw_dst, l2_dst);
#endif
}

static inline void q4_fitq_hmx_prep2_band(const q4_fitq_hmx_pipe_t *p,
                                          uint32_t bi, uint32_t b_slot, uint32_t sc_slot,
                                          uint32_t wid, uint32_t nw, uint32_t unpack_nw) {
    const uint16_t *srow_band = p->srow_base + (size_t)bi * 512u;
    uint32_t *srow_h32 = p->srow_h32_w + (size_t)wid * 32u;
    for (uint32_t tr = wid; tr < 16u; tr += nw) {
        int32_t  *sw0 = p->sum_w_part + (size_t)tr * 32u;
        uint32_t *l20 = p->l2_w_part  + (size_t)tr * 32u;
        if (unpack_nw > 1u) {
#ifdef __hexagon__
            HVX_Vector vsw = *(const HVX_Vector *)sw0;
            HVX_Vector vl2 = *(const HVX_Vector *)l20;
            for (uint32_t w = 1u; w < unpack_nw; ++w) {
                vsw = Q6_Vw_vadd_VwVw(vsw, *(const HVX_Vector *)(p->sum_w_part + (size_t)w * 512u + (size_t)tr * 32u));
                vl2 = Q6_Vw_vadd_VwVw(vl2, *(const HVX_Vector *)(p->l2_w_part  + (size_t)w * 512u + (size_t)tr * 32u));
            }
            *(HVX_Vector *)sw0 = vsw;
            *(HVX_Vector *)l20 = vl2;
#else
            for (uint32_t w = 1u; w < unpack_nw; ++w) {
                const int32_t  *sww = p->sum_w_part + (size_t)w * 512u + (size_t)tr * 32u;
                const uint32_t *l2w = p->l2_w_part  + (size_t)w * 512u + (size_t)tr * 32u;
                for (uint32_t c = 0u; c < 32u; ++c) {
                    sw0[c] += sww[c];
                    l20[c] += l2w[c];
                }
            }
#endif
        }
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            srow_h32[lane] = (uint32_t)srow_band[lane * 16u + tr];
        }
        if (p->use_w8a8) {
#ifdef __hexagon__
            q4_hmx_build_fitq_bias_w8a8_v81(p->bias_buf[b_slot] + (size_t)tr * 128u,
                                            sw0, l20, srow_h32,
                                            p->sc_dc[sc_slot] + (size_t)tr * 64u,
                                            p->bias_params);
#else
            q4_fitq_hmx_build_bias_w8a8_host(p->bias_buf[b_slot] + (size_t)tr * 128u,
                                             sw0, l20, srow_h32,
                                             p->sc_dc[sc_slot] + (size_t)tr * 64u,
                                             p->bias_params);
#endif
        } else {
#ifdef __hexagon__
            q4_hmx_build_fitq_bias_w8a16_v81(p->bias_buf[b_slot] + (size_t)tr * 64u,
                                             sw0, l20, srow_h32,
                                             p->sc_dc[sc_slot] + (size_t)tr * 64u,
                                             p->bias_params);
#else
            q4_fitq_hmx_build_bias_w8a16_host(p->bias_buf[b_slot] + (size_t)tr * 64u,
                                              sw0, l20, srow_h32,
                                              p->sc_dc[sc_slot] + (size_t)tr * 64u,
                                              p->bias_params);
#endif
        }
    }
}

/* C1 + C2: Fused 1-pass L1D epilogue (W8A8 quad or W8A16 rowpair; 0 dst_swz DDR bounce!). */
static inline void q4_fitq_hmx_epi_fused_band(const q4_fitq_hmx_pipe_t *p,
                                              uint32_t bi, uint32_t b_slot, uint32_t sc_slot,
                                              uint32_t wid, uint32_t nw) {
    const int      has_rot  = (p->rot_out > 1u || p->out_signs != NULL) ? 1 : 0;
    const uint8_t *os       = p->out_signs ? (p->out_signs + (size_t)bi * 64u) : NULL;
    float *l1_swz           = p->ctx->worker_dq + (size_t)wid * 12288u; /* <= 8 KiB [4][512] */
    float *l1_y             = l1_swz + 2048u;                            /* 2 KiB [512] */
    const float *sc_dc_b    = p->sc_dc[sc_slot];

    if (p->use_w8a8) {
        const uint32_t tot_q = (p->batch_k + 3u) >> 2;
        for (uint32_t q = wid; q < tot_q; q += nw) {
            const uint32_t mi = q >> 4;
            const uint32_t lq = q & 15u;
            const uint32_t t0 = q * 4u;
            const uint8_t *out_q = p->out_crot[b_slot] + (size_t)mi * 65536u + (size_t)lq * 128u;
#ifdef __hexagon__
            q4_hmx_epi_fitq_w8a8_quad_v81(out_q, sc_dc_b,
                                          p->sx_tok + t0, p->dc_tok + t0, l1_swz);
#else
            q4_fitq_hmx_epi_w8a8_quad_host(out_q, sc_dc_b,
                                           p->sx_tok + t0, p->dc_tok + t0, l1_swz);
#endif
            const uint32_t rem = p->batch_k - t0;
            const uint32_t n_valid = (rem >= 4u) ? 4u : rem;
            for (uint32_t s = 0u; s < n_valid; ++s) {
                float *y_dst = p->Y + (size_t)(t0 + s) * p->y_stride + (size_t)bi * 512u;
#ifdef __hexagon__
                q4_hvx_deswizzle_512_f32_v81(l1_swz + (size_t)s * 512u, l1_y);
                if (has_rot) q4_fitq_rot_out_inplace(l1_y, 512u, p->rot_out, os);
                if (((uintptr_t)y_dst & 127u) == 0u) {
                    q4_hvx_memcpy_128b_nt_dst_v81(y_dst, l1_y, 16u);
                } else {
                    memcpy(y_dst, l1_y, 512u * sizeof(float));
                }
#else
                q4_fitq_hvx_deswizzle_512_host(l1_swz + (size_t)s * 512u, l1_y);
                if (has_rot) q4_fitq_rot_out_inplace(l1_y, 512u, p->rot_out, os);
                memcpy(y_dst, l1_y, 512u * sizeof(float));
#endif
            }
        }
        return;
    }

    const uint32_t tot_rp   = (p->batch_k + 1u) >> 1;
    for (uint32_t rp = wid; rp < tot_rp; rp += nw) {
        const uint32_t mi    = rp >> 4;
        const uint32_t lpair = rp & 15u;
        const uint32_t t0    = rp * 2u;
        const uint16_t *out_rp = (const uint16_t *)(
            p->out_crot[b_slot] + (size_t)mi * 16u * 2048u + (size_t)lpair * 128u);
#ifdef __hexagon__
        q4_hmx_epi_fitq_w8a16_rowpair_v81(out_rp, sc_dc_b,
                                          p->sx_tok + t0, p->dc_tok + t0, l1_swz);
#else
        q4_fitq_hmx_epi_w8a16_rowpair_host(out_rp, sc_dc_b,
                                           p->sx_tok + t0, p->dc_tok + t0, l1_swz);
#endif
        const uint32_t n_valid = (t0 + 1u < p->batch_k) ? 2u : 1u;
        for (uint32_t s = 0u; s < n_valid; ++s) {
            float *y_dst = p->Y + (size_t)(t0 + s) * p->y_stride + (size_t)bi * 512u;
#ifdef __hexagon__
            q4_hvx_deswizzle_512_f32_v81(l1_swz + (size_t)s * 512u, l1_y);
            if (has_rot) {
                q4_fitq_rot_out_inplace(l1_y, 512u, p->rot_out, os);
            }
            if (((uintptr_t)y_dst & 127u) == 0u) {
                q4_hvx_memcpy_128b_nt_dst_v81(y_dst, l1_y, 16u);
            } else {
                memcpy(y_dst, l1_y, 512u * sizeof(float));
            }
#else
            q4_fitq_hvx_deswizzle_512_host(l1_swz + (size_t)s * 512u, l1_y);
            if (has_rot) {
                q4_fitq_rot_out_inplace(l1_y, 512u, p->rot_out, os);
            }
            memcpy(y_dst, l1_y, 512u * sizeof(float));
#endif
        }
    }
}

static void q4_fitq_hmx_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_fitq_hmx_pipe_t *p = (q4_fitq_hmx_pipe_t *)arg;
    const uint32_t n_other   = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t unpack_nw = (nw < p->n_kt) ? nw : p->n_kt;
    uint32_t seq = 0u;

    /* ---- Stage 0: 8T In-L1D Act Prep (FWHT-512 + U8/U16 Quant + Croton Pack) || uDMA(0) ---- */
    if (!p->reuse_act) {
        float *l1_xrot = p->ctx->worker_dq + (size_t)wid * 12288u; /* 16 KiB */
        float local_max_l2 = 0.0f;

        if (p->use_w8a8) {
            uint8_t *l1_u8 = (uint8_t *)(l1_xrot + 4096u);         /* 16 KiB (4 x K) */
            const uint32_t tot_q = p->n_m32 * 16u;
            for (uint32_t q = wid; q < tot_q; q += nw) {
                const uint32_t mi = q >> 4;
                const uint32_t lq = q & 15u;
                const uint32_t t0 = mi * 64u + lq * 4u;
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t t = t0 + s;
                    uint8_t *u8_dst = l1_u8 + (size_t)s * p->k_cols;
                    if (t < p->batch_k) {
                        memcpy(l1_xrot, p->X + (size_t)t * p->k_cols, (size_t)p->k_cols * sizeof(float));
                        q4_fitq_rot_in_inplace(l1_xrot, p->k_cols, p->rot_in, p->in_signs);
                        int32_t sum_a8 = 0;
                        float l2_a = 0.0f;
#ifdef __hexagon__
                        q4_hmx_quant_act_u8_full_v81(l1_xrot, p->k_cols, u8_dst,
                                                     &p->sx_tok[t], &sum_a8, &l2_a);
#else
                        q4_fitq_hmx_quant_act_u8_host(l1_xrot, p->k_cols, u8_dst,
                                                      &p->sx_tok[t], &sum_a8, &l2_a);
#endif
                        p->dc_tok[t] = p->dc_coeff * (float)sum_a8;
                        if (l2_a > local_max_l2) local_max_l2 = l2_a;
                    } else {
                        memset(u8_dst, 0x80, p->k_cols);
                        p->sx_tok[t] = 0.0f;
                        p->dc_tok[t] = 0.0f;
                    }
                }
#ifdef __hexagon__
                q4_hmx_pack_act_quad_u8_v81(l1_u8, p->act_crot[mi] + (size_t)lq * 128u, p->k_cols);
#else
                memcpy(p->act_crot[mi] + (size_t)(lq * 4u) * p->k_cols, l1_u8, (size_t)4u * p->k_cols);
#endif
            }
        } else {
            uint16_t *l1_u16  = (uint16_t *)(l1_xrot + 4096u);     /* 16 KiB (2 x K) */
            const uint32_t tot_rp = p->n_m32 * 16u;
            for (uint32_t rp = wid; rp < tot_rp; rp += nw) {
                const uint32_t mi    = rp >> 4;
                const uint32_t lpair = rp & 15u;
                const uint32_t t0    = mi * 32u + lpair * 2u;
                for (uint32_t s = 0u; s < 2u; ++s) {
                    const uint32_t t = t0 + s;
                    uint16_t *u16_dst = l1_u16 + (size_t)s * p->k_cols;
                    if (t < p->batch_k) {
                        memcpy(l1_xrot, p->X + (size_t)t * p->k_cols, (size_t)p->k_cols * sizeof(float));
                        q4_fitq_rot_in_inplace(l1_xrot, p->k_cols, p->rot_in, p->in_signs);
                        int32_t sum_a16 = 0;
                        float l2_a = 0.0f;
#ifdef __hexagon__
                        q4_hmx_quant_act_u16_full_v81(l1_xrot, p->k_cols, u16_dst,
                                                      &p->sx_tok[t], &sum_a16, &l2_a);
#else
                        q4_fitq_hmx_quant_act_u16_host(l1_xrot, p->k_cols, u16_dst,
                                                       &p->sx_tok[t], &sum_a16, &l2_a);
#endif
                        p->dc_tok[t] = p->dc_coeff * (float)sum_a16;
                        if (l2_a > local_max_l2) local_max_l2 = l2_a;
                    } else {
                        for (uint32_t c = 0u; c < p->k_cols; ++c) u16_dst[c] = 0x8000u;
                        p->sx_tok[t] = 0.0f;
                        p->dc_tok[t] = 0.0f;
                    }
                }
#ifdef __hexagon__
                q4_hmx_pack_row_32xK_hf_pairs_v81(l1_u16, p->act_crot[mi] + (size_t)lpair * 128u,
                                                  p->k_cols, 1u);
#else
                memcpy((uint16_t *)p->act_crot[mi] + (size_t)(lpair * 2u) * p->k_cols,
                       l1_u16, (size_t)2u * p->k_cols * sizeof(uint16_t));
#endif
            }
        }
        p->w_max_l2_a[wid] = local_max_l2;

#ifdef __hexagon__
        if (p->use_udma && wid == 0u) {
            (void)q4_dma_wait_all(p->dma);
            if (p->n_bands > 1u) {
                (void)q4_dma_copy_async_1d(p->dma, 1u, p->vbuf[1],
                                           p->src_tiles + p->raw_band_bytes,
                                           p->raw_band_bytes, 1);
            }
        }
#endif
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

        if (wid == 0u) {
            float max_l2 = 0.0f;
            for (uint32_t w = 0u; w < nw; ++w) {
                if (p->w_max_l2_a[w] > max_l2) max_l2 = p->w_max_l2_a[w];
            }
            p->max_norm_a     = sqrtf(max_l2);
            p->bias_params[0] = 1.0001f * p->max_norm_a;
            p->bias_params[1] = p->unit_f32;
        }
    }

    /* ---- Prime Band 0: Unpack -> Barrier -> Bias -> (wait uDMA 1) -> Barrier ---- */
    const uint8_t *raw0 = p->use_udma ? p->vbuf[0] : p->src_tiles;
    q4_fitq_hmx_prep1_band(p, raw0, 0u, wid, unpack_nw);
    if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

    q4_fitq_hmx_prep2_band(p, 0u, 0u, 0u, wid, nw, unpack_nw);
#ifdef __hexagon__
    if (p->use_udma && p->n_bands > 1u && wid == 0u) {
        (void)q4_dma_wait_all(p->dma);
    }
#endif
    if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

    /* ---- 3-Way Overlapped Band Loop: Thread-9 HMX(bi) || uDMA(bi+2) || 8T Epi(bi-1)+Prep(bi+1) ---- */
    for (uint32_t bi = 0u; bi < p->n_bands; ++bi) {
        const uint32_t cur = bi & 1u;
        const uint32_t nxt = cur ^ 1u;
        int sub_rc = Q4_OK;

        if (wid == 0u) {
#ifdef __hexagon__
            sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_fitq_hmx_cb, &p->hmx_args[cur]);
            if (p->use_udma && bi + 2u < p->n_bands) {
                (void)q4_dma_copy_async_1d(p->dma, cur, p->vbuf[cur],
                                           p->src_tiles + (size_t)(bi + 2u) * p->raw_band_bytes,
                                           p->raw_band_bytes, 1);
            }
#else
            q4_fitq_hmx_run_band_host(p, cur);
#endif
        }

        /* Phase 1: Prep_1(bi+1) — skip Barrier 1 on final band when no Prep_1/Prep_2 runs! */
        if (bi + 1u < p->n_bands) {
            const uint8_t *raw_nxt = p->use_udma
                ? p->vbuf[nxt]
                : (p->src_tiles + (size_t)(bi + 1u) * p->raw_band_bytes);
            q4_fitq_hmx_prep1_band(p, raw_nxt, nxt, wid, unpack_nw);

            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) {
#ifdef __hexagon__
                if (wid == 0u && sub_rc == Q4_OK) (void)q4_session_hmx_wait(p->ctx->sess);
#endif
                return;
            }
            q4_fitq_hmx_prep2_band(p, bi + 1u, nxt, (bi + 1u) % 3u, wid, nw, unpack_nw);
        }

        /* Phase 2: 1-pass L1D Fused Epi(bi-1) overlapped with Thread-9 HMX(bi) & uDMA(bi+2) */
        if (bi > 0u) {
            q4_fitq_hmx_epi_fused_band(p, bi - 1u, nxt, (bi - 1u) % 3u, wid, nw);
        }

        if (wid == 0u) {
#ifdef __hexagon__
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
            if (wrc != Q4_OK) {
                __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
            }
            if (p->use_udma && bi + 2u < p->n_bands) {
                (void)q4_dma_wait_all(p->dma);
            }
#else
            (void)sub_rc;
#endif
        }

        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
    }

    /* ---- Drain Final Band Epilogue (1-pass L1D, 0 barriers!) ---- */
    const uint32_t last = p->n_bands - 1u;
    q4_fitq_hmx_epi_fused_band(p, last, last & 1u, last % 3u, wid, nw);
}

static __attribute__((noinline)) int q4_linear_fitq_t4_hmx_w8a16(
    q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
    const float *X, uint32_t batch_k,
    uint32_t row_start, uint32_t row_count,
    uint32_t flags, float *Y, uint32_t y_stride,
    q4_fitq_hmx_act_cache_t *act_cache, int reuse_act) {
    if (!(flags & Q4_STEP_FLAG_USE_HMX) || (flags & Q4_STEP_FLAG_REF_C_KERNELS)) return 0;
    if (W->layout_mode != Q4_LAYOUT_HVX_FITQ32 || W->qtype != Q4_QT_HVX_FITQ_T4) return 0;
    if (batch_k < 4u || batch_k > Q4_MAX_BATCH_K) return 0;
    if ((row_start & 511u) != 0u || row_count < 512u || (row_count & 511u) != 0u ||
        row_start + row_count > W->n_rows) return 0;
    if (W->k_cols < 128u || W->k_cols > 4096u || (W->k_cols & 63u) != 0u) return 0;
    const size_t   need_fwht_el  = 65536u >> 2;
    if (!ctx->buf_fwht_rot || ctx->buf_fwht_cap_elems < need_fwht_el || !ctx->worker_dq) return 0;

    const uint32_t cap = q4_fitq_max_bytes(W);
    q4_fitq_mat_hdr_t hdr __attribute__((aligned(128)));
    if (q4_fitq_read_validate_hdr(W->data, cap, W->n_rows, W->k_cols, &hdr) != Q4_OK) return 0;
    if (hdr.code_id != 3u) return 0; /* FITQ_CODE_T4 only */
    if (hdr.rot_out > 512u) return 0;
    const uint8_t *tiles_base = W->data + hdr.tiles_off;
    if (((uintptr_t)tiles_base & 127u) != 0u) return 0;

    const uint32_t K        = W->k_cols;
    const uint32_t n_kt     = K >> 4;
    const uint32_t band0    = row_start >> 9;
    const uint32_t n_bands  = row_count >> 9;
    const int      use_w8a8 = (batch_k >= 33u && (K & 127u) == 0u) ? 1 : 0;
    const uint32_t n_m32    = use_w8a8 ? ((batch_k + 63u) >> 6) : ((batch_k + 31u) >> 5);
    const uint32_t act_m_bytes     = 64u * K;          /* W8A8: 64*K*1 B; W8A16: 32*K*2 B */
    const uint32_t out_band_bytes  = n_m32 * (use_w8a8 ? 65536u : 32768u);
    const uint32_t bias_band_bytes = use_w8a8 ? 8192u : 4096u;
    const uint32_t raw_band_bytes  = n_kt * 4096u;     /* 256 * K B */

    q4_fitq_hmx_vtcm_layout_t vlay;
    uint8_t *arena = NULL;
    q4_dma_ctx_t *dma = NULL;
    int use_udma = 0;
#ifdef __hexagon__
    if (ctx->hmx_i8_verified < 0 || !q4_session_hmx_available(ctx->sess)) return 0;
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->overlay_base || vtcm->overlay_bytes == 0u) return 0;
    if (!q4_ptr_is_ddr(vtcm, W->data)) return 0;
    dma = q4_session_dma(ctx->sess);
    const int want_udma = (!ctx->dma_busy_moe && dma && dma->udma_enabled &&
                           raw_band_bytes <= 0x00F00000u && (raw_band_bytes & 127u) == 0u &&
                           (n_bands >= 2u || !reuse_act)) ? 1 : 0;
    if (!q4_fitq_hmx_plan_vtcm_ex(&vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                                  K, n_m32, act_m_bytes, out_band_bytes, bias_band_bytes,
                                  raw_band_bytes, want_udma)) {
        return 0;
    }
    q4_vtcm_preload_drain(ctx);
    if (ctx->hmx_i8_verified == 0) {
        float me = 0.0f;
        uint32_t fm = 0u;
        int src = q4_hmx_i8_selftest_sess(ctx->sess, vtcm, &me, &fm);
        if (src == Q4_OK && fm == 0u) {
            ctx->hmx_i8_verified = 1;
        } else {
            ctx->hmx_i8_verified = -1;
            return 0;
        }
    }
    arena    = vtcm->overlay_base;
    use_udma = vlay.use_udma;
#else
    if (!q4_fitq_hmx_plan_vtcm_ex(&vlay, 0u, 8096u * 1024u,
                                  K, n_m32, act_m_bytes, out_band_bytes, bias_band_bytes, 0u, 0)) {
        return 0;
    }
    /* Host-ref arena: reuse act_cache->host_act_arena when paired, else transient malloc. */
    uint8_t *host_tmp = NULL;
    if (act_cache && reuse_act && act_cache->valid && act_cache->host_act_arena) {
        arena = act_cache->host_act_arena;
    } else {
        uint8_t *a = (uint8_t *)malloc(vlay.total_bytes);
        if (!a) return 0;
        if (act_cache) {
            free(act_cache->host_act_arena);
            act_cache->host_act_arena = a;
        } else {
            host_tmp = a;
        }
        arena = a;
    }
#endif

    q4_fitq_hmx_pipe_t pipe;
    memset(&pipe, 0, sizeof(pipe));
    pipe.ctx            = ctx;
    pipe.dma            = dma;
    pipe.X              = X;
    pipe.src_tiles      = tiles_base + (size_t)band0 * raw_band_bytes;
    pipe.srow_base      = (const uint16_t *)(W->data + hdr.srow_off) + (size_t)band0 * 512u;
    pipe.in_signs       = (hdr.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (W->data + hdr.insign_off)  : NULL;
    pipe.out_signs      = (hdr.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (W->data + hdr.outsign_off + (size_t)band0 * 64u) : NULL;
    pipe.Y              = Y;
    pipe.wgt_tile_bytes = (size_t)32u * K;
    pipe.raw_band_bytes = raw_band_bytes;
    pipe.k_cols         = K;
    pipe.n_kt           = n_kt;
    pipe.n_bands        = n_bands;
    pipe.batch_k        = batch_k;
    pipe.n_m32          = n_m32;
    pipe.y_stride       = y_stride;
    pipe.rot_in         = hdr.rot_in;
    pipe.rot_out        = hdr.rot_out;
    pipe.reuse_act      = (reuse_act && act_cache && act_cache->valid) ? 1 : 0;
    pipe.use_udma       = use_udma;
    pipe.use_w8a8       = use_w8a8;
    pipe.unit_f32       = hdr.unit_f32;
    pipe.dc_coeff       = use_w8a8
                        ? (29.0f - (float)hdr.c256 * (1.0f / 256.0f))
                        : ((29.0f - (float)hdr.c256 * (1.0f / 256.0f)) * (1.0f / 256.0f));
    pipe.hmx_err        = Q4_OK;
    pipe.hmx_args[0].p     = &pipe;
    pipe.hmx_args[0].hslot = 0u;
    pipe.hmx_args[1].p     = &pipe;
    pipe.hmx_args[1].hslot = 1u;
    q4_submk_barrier_init(&pipe.bar);

    /* Slice VTCM / host arena via 4 MiB TLB page-safe planner (0 overlap, 0 boundary traps) */
    for (uint32_t mi = 0u; mi < n_m32; ++mi) {
        pipe.act_crot[mi] = arena + vlay.off_act[mi];
    }
    pipe.wgt_crot[0] = arena + vlay.off_wgt[0];
    pipe.wgt_crot[1] = arena + vlay.off_wgt[1];
    pipe.out_crot[0] = arena + vlay.off_out[0];
    pipe.out_crot[1] = arena + vlay.off_out[1];
    pipe.bias_buf[0] = (uint32_t *)(arena + vlay.off_bias[0]);
    pipe.bias_buf[1] = (uint32_t *)(arena + vlay.off_bias[1]);
    if (use_udma) {
        pipe.vbuf[0] = arena + vlay.off_vbuf[0];
        pipe.vbuf[1] = arena + vlay.off_vbuf[1];
    }

    /* Slice DDR scratch inside ctx->buf_fwht_rot (62.5 KiB total, 0 dst_swz DDR bounce!) */
    uint8_t *dp = (uint8_t *)ctx->buf_fwht_rot;
    pipe.dst_swz    = NULL;
    pipe.sum_w_part = (int32_t *)dp;  dp +=  24u * 1024u;
    pipe.l2_w_part  = (uint32_t *)dp; dp +=  24u * 1024u;
    pipe.sc_dc[0]   = (float *)dp;    dp +=   4u * 1024u;
    pipe.sc_dc[1]   = (float *)dp;    dp +=   4u * 1024u;
    pipe.sc_dc[2]   = (float *)dp;    dp +=   4u * 1024u;
    pipe.sx_tok     = (float *)dp;    dp += 512u;
    pipe.dc_tok     = (float *)dp;    dp += 512u;
    pipe.srow_h32_w = (uint32_t *)dp;

    if (pipe.reuse_act) {
        pipe.bias_params[0] = 1.0001f * act_cache->max_norm_a;
        pipe.bias_params[1] = pipe.unit_f32;
    }

#ifdef __hexagon__
    if (use_udma) {
        if (q4_dma_copy_async_1d(dma, 0u, pipe.vbuf[0], pipe.src_tiles, raw_band_bytes, 1) != Q4_OK) {
            pipe.use_udma = 0;
            use_udma = 0;
        } else if (pipe.reuse_act) {
            (void)q4_dma_wait_all(dma);
            if (n_bands > 1u) {
                (void)q4_dma_copy_async_1d(dma, 1u, pipe.vbuf[1],
                                           pipe.src_tiles + raw_band_bytes, raw_band_bytes, 1);
            }
        }
    }
#endif

#ifdef __hexagon__
    const uint64_t hmx_c0 = q4_read_pcycles();
#endif
    const uint32_t n_workers = q4_session_n_workers(ctx->sess);
    if (n_workers > 1u) {
        q4_pool_dispatch(ctx->sess, q4_fitq_hmx_pipe_worker, &pipe);
    } else {
        q4_fitq_hmx_pipe_worker(&pipe, 0u, 1u);
    }

#ifdef __hexagon__
    if (use_udma) {
        (void)q4_dma_wait_all(dma);
    }
    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
#else
    free(host_tmp);
#endif

    if (pipe.hmx_err != Q4_OK) {
        return 0;
    }
    if (act_cache && !pipe.reuse_act) {
        act_cache->max_norm_a = pipe.max_norm_a;
        act_cache->k_cols     = K;
        act_cache->batch_k    = batch_k;
        act_cache->valid      = 1;
    }
    return 1;
}

/* ============================================================================
 * Wave-13C: True Weight-Stationary FITQ-t4 W8A16 Deep-HMX (s_tok <= 2048)
 *
 * Outer loop over 512-row weight bands (1x uDMA + 1x HVX unpack per band!),
 * inner loop over M_tile=64 (2 x 32-row) activation tiles pre-packed once
 * into idle ctx->buf_qkvz (<= 8.00 MiB inside 10.00 MiB pool -> +0 B heap,
 * +0 B VTCM!). Overlaps next-band uDMA (on ti==0), next-band unpack/bias
 * (on ti==1), next-act-tile uDMA, and prev-tile HVX epilogue behind Thread-9
 * Pure-HMX GEMM!
 * ============================================================================ */
typedef struct q4_fitq_hmx_ws_pipe_s q4_fitq_hmx_ws_pipe_t;
typedef struct {
    const q4_fitq_hmx_ws_pipe_t *p;
    uint32_t                     bslot;
    uint32_t                     aslot;
    uint32_t                     oslot;
    uint32_t                     tile_m32;
} q4_fitq_hmx_ws_arg_t;

struct __attribute__((aligned(64))) q4_fitq_hmx_ws_pipe_s {
    q4_engine_ctx_t *ctx;
    q4_dma_ctx_t    *dma;
    const float     *X;
    const uint8_t   *src_tiles;    /* band0 raw FITQ-t4 tiles in DDR */
    const uint16_t  *srow_base;    /* band0 s_row_f16 in DDR */
    const uint8_t   *in_signs;
    const uint8_t   *out_signs;    /* NULL or band0 out_signs in DDR */
    float           *Y;            /* FP32 output (NULL when Y_f16 != NULL) */
    uint16_t        *Y_f16;        /* Wave 3C-2 (G-IN): optional IEEE FP16 output */
    uint8_t         *act_crot_ddr; /* ctx->buf_qkvz [n_m32 * 64 * K B] */
    uint8_t         *act_vtcm[2];  /* VTCM (or host arena) [2][cap * 64 * K B] */
    uint8_t         *wgt_crot[2];  /* VTCM (or host arena) [2][band_mult * 512 * K B] */
    uint8_t         *out_crot[2];  /* VTCM (or host arena) [2][cap * out_m_bytes] */
    uint32_t        *bias_buf[2];  /* VTCM (or host arena) [2][band_mult * 16 * 128 u32] */
    uint8_t         *vbuf[2];      /* VTCM raw FITQ-t4 ping-pong when use_udma */
    float           *dst_swz;      /* unused legacy slot */
    int32_t         *sum_w_part;   /* DDR scratch [12 * 512] */
    uint32_t        *l2_w_part;    /* DDR scratch [12 * 512] */
    float           *sc_dc[3];     /* DDR scratch [3][band_mult * 16 * 64] */
    uint32_t        *srow_h32_w;   /* DDR scratch [12 * 32] */
    float           *sx_tok;       /* DDR scratch [2048] (fixed offset for reuse_act) */
    float           *dc_tok;       /* DDR scratch [2048] (fixed offset for reuse_act) */
    float            w_max_l2_a[Q4_DSP_MAX_WORKERS];
    float            max_norm_a;
    float            bias_params[2];
    float            dc_coeff;
    float            unit_f32;
    size_t           wgt_tile_bytes; /* 32 * K */
    uint32_t         act_m_bytes;    /* 64 * K */
    uint32_t         out_m_bytes;    /* band_mult * (use_w8a8 ? 65536 : 32768) */
    uint32_t         raw_sub_bytes;  /* 512-row raw band bytes: n_kt * 4096 */
    uint32_t         raw_band_bytes; /* super-band raw bytes: band_mult * raw_sub_bytes */
    uint32_t         band_mult;      /* 1 (512 rows) or 2 (1024 rows W8A8 @ K=2048) */
    uint32_t         k_cols;
    uint32_t         n_kt;
    uint32_t         n_bands;        /* number of super-bands (row_count / (512 * band_mult)) */
    uint32_t         s_tok;
    uint32_t         n_m32;
    uint32_t         tile_m32_cap;   /* 4, 2, or 1 */
    uint32_t         n_tiles;        /* ceil(n_m32 / tile_m32_cap) */
    uint32_t         y_stride;       /* floats when Y != NULL, uint16_t when Y_f16 != NULL */
    uint16_t         rot_in;
    uint16_t         rot_out;
    int              reuse_act;
    int              use_udma;       /* band raw-weight uDMA into vbuf[0/1] */
    int              use_act_udma;   /* act_crot_ddr -> act_vtcm[0/1] uDMA (works @ K=4096 too!) */
    int              use_w8a8;       /* 1 => 64xK W8A8 (U8xS8, 54.8 TOPS, 1/2 act_crot_ddr!) */
    int              hmx_err;
    q4_fitq_hmx_ws_arg_t hmx_args[2];
    q4_submk_barrier_t   bar;
};

static inline int q4_ptr_ranges_overlap(const void *a, size_t alen,
                                        const void *b, size_t blen) {
    uintptr_t a0 = (uintptr_t)a;
    uintptr_t a1 = a0 + alen;
    uintptr_t b0 = (uintptr_t)b;
    uintptr_t b1 = b0 + blen;
    return (a0 < b1 && b0 < a1) ? 1 : 0;
}

#ifdef __hexagon__
static void q4_fitq_hmx_ws_cb(void *arg) {
    const q4_fitq_hmx_ws_arg_t *ha = (const q4_fitq_hmx_ws_arg_t *)arg;
    const q4_fitq_hmx_ws_pipe_t *p = ha->p;
    if (p->use_w8a8) {
        const uint32_t n_tp = 8u * p->band_mult;
        for (uint32_t lm = 0u; lm < ha->tile_m32; ++lm) {
            const uint8_t *ac = p->act_vtcm[ha->aslot] + (size_t)lm * p->act_m_bytes;
            uint8_t *ob = p->out_crot[ha->oslot] + (size_t)lm * p->out_m_bytes;
            for (uint32_t tp = 0u; tp < n_tp; ++tp) {
                q4_hmx_gemm_64x64_k_u8s8_dual_v81(
                    ac,
                    p->wgt_crot[ha->bslot] + (size_t)(tp * 2u) * p->wgt_tile_bytes,
                    ob + (size_t)tp * 8192u,
                    p->bias_buf[ha->bslot] + (size_t)tp * 256u,
                    p->k_cols);
            }
        }
        return;
    }
    for (uint32_t lm = 0u; lm < ha->tile_m32; ++lm) {
        const uint8_t *ac = p->act_vtcm[ha->aslot] + (size_t)lm * p->act_m_bytes;
        uint8_t *ob = p->out_crot[ha->oslot] + (size_t)lm * 16u * 2048u;
        for (uint32_t tr = 0u; tr < 16u; ++tr) {
            q4_hmx_gemm_32xK_w8a16_v81(
                ac,
                p->wgt_crot[ha->bslot] + (size_t)tr * p->wgt_tile_bytes,
                ob + (size_t)tr * 2048u,
                p->bias_buf[ha->bslot] + (size_t)tr * 64u,
                p->k_cols);
        }
    }
}
#else
static void q4_fitq_hmx_ws_run_tile_host(const q4_fitq_hmx_ws_pipe_t *p,
                                         uint32_t bslot, uint32_t aslot,
                                         uint32_t oslot, uint32_t tile_m32) {
    if (p->use_w8a8) {
        const uint32_t n_tp = 8u * p->band_mult;
        for (uint32_t lm = 0u; lm < tile_m32; ++lm) {
            const uint8_t *ac = p->act_vtcm[aslot] + (size_t)lm * p->act_m_bytes;
            uint8_t *ob = p->out_crot[oslot] + (size_t)lm * p->out_m_bytes;
            for (uint32_t tp = 0u; tp < n_tp; ++tp) {
                q4_fitq_hmx_gemm_64x64_k_u8s8_dual_host(
                    ac,
                    (const int8_t *)(p->wgt_crot[bslot] + (size_t)(tp * 2u) * p->wgt_tile_bytes),
                    ob + (size_t)tp * 8192u,
                    p->bias_buf[bslot] + (size_t)tp * 256u,
                    p->k_cols);
            }
        }
        return;
    }
    for (uint32_t lm = 0u; lm < tile_m32; ++lm) {
        const uint16_t *ac = (const uint16_t *)(p->act_vtcm[aslot] + (size_t)lm * p->act_m_bytes);
        uint16_t *ob = (uint16_t *)(p->out_crot[oslot] + (size_t)lm * 16u * 2048u);
        for (uint32_t tr = 0u; tr < 16u; ++tr) {
            q4_fitq_hmx_gemm_32xK_w8a16_host(
                ac,
                (const int8_t *)(p->wgt_crot[bslot] + (size_t)tr * p->wgt_tile_bytes),
                ob + (size_t)tr * 1024u,
                p->bias_buf[bslot] + (size_t)tr * 64u,
                p->k_cols);
        }
    }
}
#endif

static inline void q4_fitq_hmx_ws_prep1(const q4_fitq_hmx_ws_pipe_t *p,
                                        const uint8_t *raw_band, uint32_t b_slot,
                                        uint32_t wid, uint32_t unpack_nw) {
    if (p->band_mult == 2u) {
        const uint32_t sub_nw = (unpack_nw >= 2u) ? (unpack_nw >> 1) : 1u;
        const size_t sub_wgt_b = (size_t)16u * p->wgt_tile_bytes;
        if (unpack_nw >= 2u) {
            if (wid >= 2u * sub_nw) return;
            const uint32_t sb     = (wid < sub_nw) ? 0u : 1u;
            const uint32_t swid   = wid - sb * sub_nw;
            const uint32_t kt0    = (p->n_kt * swid) / sub_nw;
            const uint32_t kt1    = (p->n_kt * (swid + 1u)) / sub_nw;
            const uint32_t kt_cnt = kt1 - kt0;
            const uint32_t *src_slice = (const uint32_t *)(raw_band + (size_t)sb * p->raw_sub_bytes)
                                      + (size_t)kt0 * 1024u;
            uint8_t  *wgt_sb = p->wgt_crot[b_slot] + (size_t)sb * sub_wgt_b;
            int32_t  *sw_dst = p->sum_w_part + (size_t)(sb * sub_nw + swid) * 512u;
            uint32_t *l2_dst = p->l2_w_part  + (size_t)(sb * sub_nw + swid) * 512u;
#ifdef __hexagon__
            const uint32_t n_kt_packed = kt_cnt | (p->n_kt << 16);
            q4_hvx_fitq_t4_unpack_crot_sym_v81(src_slice, wgt_sb + (size_t)kt0 * 512u,
                                               n_kt_packed, sw_dst, l2_dst);
#else
            q4_fitq_hmx_unpack_crot_sym_host(src_slice, (int8_t *)wgt_sb,
                                             kt0, kt_cnt, p->n_kt, sw_dst, l2_dst);
#endif
        } else {
            if (wid > 0u) return;
            for (uint32_t sb = 0u; sb < 2u; ++sb) {
                const uint32_t *src_slice = (const uint32_t *)(raw_band + (size_t)sb * p->raw_sub_bytes);
                uint8_t  *wgt_sb = p->wgt_crot[b_slot] + (size_t)sb * sub_wgt_b;
                int32_t  *sw_dst = p->sum_w_part + (size_t)sb * 512u;
                uint32_t *l2_dst = p->l2_w_part  + (size_t)sb * 512u;
#ifdef __hexagon__
                const uint32_t n_kt_packed = p->n_kt | (p->n_kt << 16);
                q4_hvx_fitq_t4_unpack_crot_sym_v81(src_slice, wgt_sb,
                                                   n_kt_packed, sw_dst, l2_dst);
#else
                q4_fitq_hmx_unpack_crot_sym_host(src_slice, (int8_t *)wgt_sb,
                                                 0u, p->n_kt, p->n_kt, sw_dst, l2_dst);
#endif
            }
        }
        return;
    }
    if (wid >= unpack_nw) return;
    const uint32_t kt0 = (p->n_kt * wid) / unpack_nw;
    const uint32_t kt1 = (p->n_kt * (wid + 1u)) / unpack_nw;
    const uint32_t kt_cnt = kt1 - kt0;
    const uint32_t *src_slice = (const uint32_t *)raw_band + (size_t)kt0 * 1024u;
    int32_t  *sw_dst = p->sum_w_part + (size_t)wid * 512u;
    uint32_t *l2_dst = p->l2_w_part  + (size_t)wid * 512u;
#ifdef __hexagon__
    const uint32_t n_kt_packed = kt_cnt | (p->n_kt << 16);
    q4_hvx_fitq_t4_unpack_crot_sym_v81(src_slice,
                                       p->wgt_crot[b_slot] + (size_t)kt0 * 512u,
                                       n_kt_packed, sw_dst, l2_dst);
#else
    q4_fitq_hmx_unpack_crot_sym_host(src_slice, (int8_t *)p->wgt_crot[b_slot],
                                     kt0, kt_cnt, p->n_kt, sw_dst, l2_dst);
#endif
}

static inline void q4_fitq_hmx_ws_prep2(const q4_fitq_hmx_ws_pipe_t *p,
                                        uint32_t bi, uint32_t b_slot, uint32_t sc_slot,
                                        uint32_t wid, uint32_t nw, uint32_t unpack_nw) {
    const uint32_t bm     = p->band_mult;
    const uint32_t sub_nw = (bm == 2u) ? ((unpack_nw >= 2u) ? (unpack_nw >> 1) : 1u) : unpack_nw;
    const uint32_t n_tr   = 16u * bm;
    uint32_t *srow_h32    = p->srow_h32_w + (size_t)wid * 32u;
    for (uint32_t tr_all = wid; tr_all < n_tr; tr_all += nw) {
        const uint32_t sb        = (bm == 2u) ? (tr_all >> 4) : 0u;
        const uint32_t tr        = tr_all & 15u;
        const uint32_t bi_abs    = bi * bm + sb;
        const uint16_t *srow_band = p->srow_base + (size_t)bi_abs * 512u;
        int32_t  *sw_sb = p->sum_w_part + (size_t)(sb * sub_nw) * 512u;
        uint32_t *l2_sb = p->l2_w_part  + (size_t)(sb * sub_nw) * 512u;
        int32_t  *sw0   = sw_sb + (size_t)tr * 32u;
        uint32_t *l20   = l2_sb + (size_t)tr * 32u;
        if (sub_nw > 1u) {
#ifdef __hexagon__
            HVX_Vector vsw = *(const HVX_Vector *)sw0;
            HVX_Vector vl2 = *(const HVX_Vector *)l20;
            for (uint32_t w = 1u; w < sub_nw; ++w) {
                vsw = Q6_Vw_vadd_VwVw(vsw, *(const HVX_Vector *)(sw_sb + (size_t)w * 512u + (size_t)tr * 32u));
                vl2 = Q6_Vw_vadd_VwVw(vl2, *(const HVX_Vector *)(l2_sb + (size_t)w * 512u + (size_t)tr * 32u));
            }
            *(HVX_Vector *)sw0 = vsw;
            *(HVX_Vector *)l20 = vl2;
#else
            for (uint32_t w = 1u; w < sub_nw; ++w) {
                const int32_t  *sww = sw_sb + (size_t)w * 512u + (size_t)tr * 32u;
                const uint32_t *l2w = l2_sb + (size_t)w * 512u + (size_t)tr * 32u;
                for (uint32_t c = 0u; c < 32u; ++c) {
                    sw0[c] += sww[c];
                    l20[c] += l2w[c];
                }
            }
#endif
        }
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            srow_h32[lane] = (uint32_t)srow_band[lane * 16u + tr];
        }
        if (p->use_w8a8) {
#ifdef __hexagon__
            q4_hmx_build_fitq_bias_w8a8_v81(p->bias_buf[b_slot] + (size_t)tr_all * 128u,
                                            sw0, l20, srow_h32,
                                            p->sc_dc[sc_slot] + (size_t)tr_all * 64u,
                                            p->bias_params);
#else
            q4_fitq_hmx_build_bias_w8a8_host(p->bias_buf[b_slot] + (size_t)tr_all * 128u,
                                             sw0, l20, srow_h32,
                                             p->sc_dc[sc_slot] + (size_t)tr_all * 64u,
                                             p->bias_params);
#endif
        } else {
#ifdef __hexagon__
            q4_hmx_build_fitq_bias_w8a16_v81(p->bias_buf[b_slot] + (size_t)tr_all * 64u,
                                             sw0, l20, srow_h32,
                                             p->sc_dc[sc_slot] + (size_t)tr_all * 64u,
                                             p->bias_params);
#else
            q4_fitq_hmx_build_bias_w8a16_host(p->bias_buf[b_slot] + (size_t)tr_all * 64u,
                                              sw0, l20, srow_h32,
                                              p->sc_dc[sc_slot] + (size_t)tr_all * 64u,
                                              p->bias_params);
#endif
        }
    }
}

/* #1037 + C2/M2 + Wave 3C-2 (G-IN): Fused 1-pass L1D epilogue (band_mult=1/2, FP32 or direct FP16 NT store!). */
static inline void q4_fitq_hmx_ws_epi_fused(const q4_fitq_hmx_ws_pipe_t *p,
                                            uint32_t bi, uint32_t ti,
                                            uint32_t o_slot, uint32_t sc_slot,
                                            uint32_t wid, uint32_t nw) {
    const uint32_t m_off    = ti * p->tile_m32_cap;
    const uint32_t rem_m32  = p->n_m32 - m_off;
    const uint32_t tile_m32 = (rem_m32 >= p->tile_m32_cap) ? p->tile_m32_cap : rem_m32;
    const int      has_rot  = (p->rot_out > 1u || p->out_signs != NULL) ? 1 : 0;
    float    *l1_swz        = p->ctx->worker_dq + (size_t)wid * 12288u; /* <= 8 KiB [4][512] */
    float    *l1_y          = l1_swz + 2048u;                            /* 2 KiB [512] */
    uint16_t *l1_f16        = (uint16_t *)(l1_y + 512u);                 /* 1 KiB [512] */

    if (p->use_w8a8) {
        const uint32_t bm        = p->band_mult;
        const uint32_t tok0      = m_off * 64u;
        const uint32_t tot_tasks = tile_m32 * 16u * bm;
        for (uint32_t task = wid; task < tot_tasks; task += nw) {
            const uint32_t q  = (bm == 2u) ? (task >> 1) : task;
            const uint32_t sb = (bm == 2u) ? (task & 1u) : 0u;
            const uint32_t lm = q >> 4;
            const uint32_t lq = q & 15u;
            const uint32_t t0 = tok0 + lm * 64u + lq * 4u;
            if (t0 >= p->s_tok) continue;
            const uint32_t bi_abs  = bi * bm + sb;
            const uint8_t *os      = p->out_signs ? (p->out_signs + (size_t)bi_abs * 64u) : NULL;
            const float   *sc_dc_b = p->sc_dc[sc_slot] + (size_t)sb * 1024u;
            const uint8_t *out_q   = p->out_crot[o_slot] + (size_t)lm * p->out_m_bytes
                                   + (size_t)sb * 65536u + (size_t)lq * 128u;
#ifdef __hexagon__
            q4_hmx_epi_fitq_w8a8_quad_v81(out_q, sc_dc_b,
                                          p->sx_tok + t0, p->dc_tok + t0, l1_swz);
#else
            q4_fitq_hmx_epi_w8a8_quad_host(out_q, sc_dc_b,
                                           p->sx_tok + t0, p->dc_tok + t0, l1_swz);
#endif
            const uint32_t rem = p->s_tok - t0;
            const uint32_t n_valid = (rem >= 4u) ? 4u : rem;
            for (uint32_t s = 0u; s < n_valid; ++s) {
#ifdef __hexagon__
                q4_hvx_deswizzle_512_f32_v81(l1_swz + (size_t)s * 512u, l1_y);
                if (has_rot) q4_fitq_rot_out_inplace(l1_y, 512u, p->rot_out, os);
                if (p->Y_f16) {
                    uint16_t *y16 = p->Y_f16 + (size_t)(t0 + s) * p->y_stride + (size_t)bi_abs * 512u;
                    q4_hvx_f32_to_f16_v81(l1_y, l1_f16, 512u);
                    if (((uintptr_t)y16 & 127u) == 0u) {
                        q4_hvx_memcpy_128b_nt_dst_v81(y16, l1_f16, 8u);
                    } else {
                        memcpy(y16, l1_f16, 512u * sizeof(uint16_t));
                    }
                } else {
                    float *y_dst = p->Y + (size_t)(t0 + s) * p->y_stride + (size_t)bi_abs * 512u;
                    if (((uintptr_t)y_dst & 127u) == 0u) {
                        q4_hvx_memcpy_128b_nt_dst_v81(y_dst, l1_y, 16u);
                    } else {
                        memcpy(y_dst, l1_y, 512u * sizeof(float));
                    }
                }
#else
                (void)l1_f16;
                q4_fitq_hvx_deswizzle_512_host(l1_swz + (size_t)s * 512u, l1_y);
                if (has_rot) q4_fitq_rot_out_inplace(l1_y, 512u, p->rot_out, os);
                if (p->Y_f16) {
                    uint16_t *y16 = p->Y_f16 + (size_t)(t0 + s) * p->y_stride + (size_t)bi_abs * 512u;
                    for (uint32_t d = 0u; d < 512u; ++d) y16[d] = q4_f32_to_f16_bits(l1_y[d]);
                } else {
                    float *y_dst = p->Y + (size_t)(t0 + s) * p->y_stride + (size_t)bi_abs * 512u;
                    memcpy(y_dst, l1_y, 512u * sizeof(float));
                }
#endif
            }
        }
        return;
    }

    const uint8_t *os       = p->out_signs ? (p->out_signs + (size_t)bi * 64u) : NULL;
    const float   *sc_dc_b  = p->sc_dc[sc_slot];
    const uint32_t tok0     = m_off * 32u;
    const uint32_t tot_rp   = tile_m32 * 16u;
    for (uint32_t rp = wid; rp < tot_rp; rp += nw) {
        const uint32_t lm    = rp >> 4;
        const uint32_t lpair = rp & 15u;
        const uint32_t t0    = tok0 + lm * 32u + lpair * 2u;
        if (t0 >= p->s_tok) continue;
        const uint16_t *out_rp = (const uint16_t *)(
            p->out_crot[o_slot] + (size_t)lm * 16u * 2048u + (size_t)lpair * 128u);
#ifdef __hexagon__
        q4_hmx_epi_fitq_w8a16_rowpair_v81(out_rp, sc_dc_b,
                                          p->sx_tok + t0, p->dc_tok + t0, l1_swz);
#else
        q4_fitq_hmx_epi_w8a16_rowpair_host(out_rp, sc_dc_b,
                                           p->sx_tok + t0, p->dc_tok + t0, l1_swz);
#endif
        const uint32_t n_valid = (t0 + 1u < p->s_tok) ? 2u : 1u;
        for (uint32_t s = 0u; s < n_valid; ++s) {
#ifdef __hexagon__
            q4_hvx_deswizzle_512_f32_v81(l1_swz + (size_t)s * 512u, l1_y);
            if (has_rot) {
                q4_fitq_rot_out_inplace(l1_y, 512u, p->rot_out, os);
            }
            if (p->Y_f16) {
                uint16_t *y16 = p->Y_f16 + (size_t)(t0 + s) * p->y_stride + (size_t)bi * 512u;
                q4_hvx_f32_to_f16_v81(l1_y, l1_f16, 512u);
                if (((uintptr_t)y16 & 127u) == 0u) {
                    q4_hvx_memcpy_128b_nt_dst_v81(y16, l1_f16, 8u);
                } else {
                    memcpy(y16, l1_f16, 512u * sizeof(uint16_t));
                }
            } else {
                float *y_dst = p->Y + (size_t)(t0 + s) * p->y_stride + (size_t)bi * 512u;
                if (((uintptr_t)y_dst & 127u) == 0u) {
                    q4_hvx_memcpy_128b_nt_dst_v81(y_dst, l1_y, 16u);
                } else {
                    memcpy(y_dst, l1_y, 512u * sizeof(float));
                }
            }
#else
            (void)l1_f16;
            q4_fitq_hvx_deswizzle_512_host(l1_swz + (size_t)s * 512u, l1_y);
            if (has_rot) {
                q4_fitq_rot_out_inplace(l1_y, 512u, p->rot_out, os);
            }
            if (p->Y_f16) {
                uint16_t *y16 = p->Y_f16 + (size_t)(t0 + s) * p->y_stride + (size_t)bi * 512u;
                for (uint32_t d = 0u; d < 512u; ++d) y16[d] = q4_f32_to_f16_bits(l1_y[d]);
            } else {
                float *y_dst = p->Y + (size_t)(t0 + s) * p->y_stride + (size_t)bi * 512u;
                memcpy(y_dst, l1_y, 512u * sizeof(float));
            }
#endif
        }
    }
}

static void q4_fitq_hmx_ws_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_fitq_hmx_ws_pipe_t *p = (q4_fitq_hmx_ws_pipe_t *)arg;
    const uint32_t n_other   = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t unpack_nw = (nw < p->n_kt) ? nw : p->n_kt;
    const uint32_t n_tiles   = p->n_tiles;
    const uint32_t tm_cap    = p->tile_m32_cap;
    const uint32_t tile0_m32 = (p->n_m32 >= tm_cap) ? tm_cap : p->n_m32;
    const uint32_t tile0_b   = tile0_m32 * p->act_m_bytes;
    uint32_t seq = 0u;

    /* ---- Stage 0: 8T One-Shot Act Prep into DDR act_crot_ddr (per-mi ownership -> 0 false
     *      sharing + 8T parallel dcache_clean while L1D-hot!) || uDMA(band 0) ---- */
    if (!p->reuse_act) {
        float *l1_xrot = p->ctx->worker_dq + (size_t)wid * 12288u;
        float local_max_l2 = 0.0f;

        if (p->use_w8a8) {
            uint8_t *l1_u8 = (uint8_t *)(l1_xrot + 4096u);
            if (p->n_m32 >= nw) {
                for (uint32_t mi = wid; mi < p->n_m32; mi += nw) {
                    uint8_t *mi_dst = p->act_crot_ddr + (size_t)mi * p->act_m_bytes;
                    for (uint32_t lq = 0u; lq < 16u; ++lq) {
                        const uint32_t t0 = mi * 64u + lq * 4u;
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            const uint32_t t = t0 + s;
                            uint8_t *u8_dst = l1_u8 + (size_t)s * p->k_cols;
                            if (t < p->s_tok) {
                                const float *xt = p->X + (size_t)t * p->k_cols;
#ifdef __hexagon__
                                if (((uintptr_t)xt & 127u) == 0u) {
                                    q4_hvx_memcpy_128b_nt_src_v81(l1_xrot, xt, p->k_cols >> 5);
                                } else
#endif
                                {
                                    memcpy(l1_xrot, xt, (size_t)p->k_cols * sizeof(float));
                                }
                                q4_fitq_rot_in_inplace(l1_xrot, p->k_cols, p->rot_in, p->in_signs);
                                int32_t sum_a8 = 0;
                                float l2_a = 0.0f;
#ifdef __hexagon__
                                q4_hmx_quant_act_u8_full_v81(l1_xrot, p->k_cols, u8_dst,
                                                             &p->sx_tok[t], &sum_a8, &l2_a);
#else
                                q4_fitq_hmx_quant_act_u8_host(l1_xrot, p->k_cols, u8_dst,
                                                              &p->sx_tok[t], &sum_a8, &l2_a);
#endif
                                p->dc_tok[t] = p->dc_coeff * (float)sum_a8;
                                if (l2_a > local_max_l2) local_max_l2 = l2_a;
                            } else {
                                memset(u8_dst, 0x80, p->k_cols);
                                p->sx_tok[t] = 0.0f;
                                p->dc_tok[t] = 0.0f;
                            }
                        }
#ifdef __hexagon__
                        q4_hmx_pack_act_quad_u8_v81(l1_u8, mi_dst + (size_t)lq * 128u, p->k_cols);
#else
                        memcpy(mi_dst + (size_t)(lq * 4u) * p->k_cols, l1_u8, (size_t)4u * p->k_cols);
#endif
                    }
#ifdef __hexagon__
                    if (p->use_act_udma) {
                        q4_dcache_clean(mi_dst, p->act_m_bytes);
                    }
#endif
                }
            } else {
                const uint32_t tot_q = p->n_m32 * 16u;
                for (uint32_t q = wid; q < tot_q; q += nw) {
                    const uint32_t mi = q >> 4;
                    const uint32_t lq = q & 15u;
                    const uint32_t t0 = mi * 64u + lq * 4u;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint32_t t = t0 + s;
                        uint8_t *u8_dst = l1_u8 + (size_t)s * p->k_cols;
                        if (t < p->s_tok) {
                            memcpy(l1_xrot, p->X + (size_t)t * p->k_cols, (size_t)p->k_cols * sizeof(float));
                            q4_fitq_rot_in_inplace(l1_xrot, p->k_cols, p->rot_in, p->in_signs);
                            int32_t sum_a8 = 0;
                            float l2_a = 0.0f;
#ifdef __hexagon__
                            q4_hmx_quant_act_u8_full_v81(l1_xrot, p->k_cols, u8_dst,
                                                         &p->sx_tok[t], &sum_a8, &l2_a);
#else
                            q4_fitq_hmx_quant_act_u8_host(l1_xrot, p->k_cols, u8_dst,
                                                          &p->sx_tok[t], &sum_a8, &l2_a);
#endif
                            p->dc_tok[t] = p->dc_coeff * (float)sum_a8;
                            if (l2_a > local_max_l2) local_max_l2 = l2_a;
                        } else {
                            memset(u8_dst, 0x80, p->k_cols);
                            p->sx_tok[t] = 0.0f;
                            p->dc_tok[t] = 0.0f;
                        }
                    }
                    uint8_t *mi_dst = p->act_crot_ddr + (size_t)mi * p->act_m_bytes;
#ifdef __hexagon__
                    q4_hmx_pack_act_quad_u8_v81(l1_u8, mi_dst + (size_t)lq * 128u, p->k_cols);
#else
                    memcpy(mi_dst + (size_t)(lq * 4u) * p->k_cols, l1_u8, (size_t)4u * p->k_cols);
#endif
                }
            }
        } else {
            uint16_t *l1_u16 = (uint16_t *)(l1_xrot + 4096u);
            if (p->n_m32 >= nw) {
                for (uint32_t mi = wid; mi < p->n_m32; mi += nw) {
                    uint8_t *mi_dst = p->act_crot_ddr + (size_t)mi * p->act_m_bytes;
                    for (uint32_t lpair = 0u; lpair < 16u; ++lpair) {
                        const uint32_t t0 = mi * 32u + lpair * 2u;
                        for (uint32_t s = 0u; s < 2u; ++s) {
                            const uint32_t t = t0 + s;
                            uint16_t *u16_dst = l1_u16 + (size_t)s * p->k_cols;
                            if (t < p->s_tok) {
                                const float *xt = p->X + (size_t)t * p->k_cols;
#ifdef __hexagon__
                                if (((uintptr_t)xt & 127u) == 0u) {
                                    q4_hvx_memcpy_128b_nt_src_v81(l1_xrot, xt, p->k_cols >> 5);
                                } else
#endif
                                {
                                    memcpy(l1_xrot, xt, (size_t)p->k_cols * sizeof(float));
                                }
                                q4_fitq_rot_in_inplace(l1_xrot, p->k_cols, p->rot_in, p->in_signs);
                                int32_t sum_a16 = 0;
                                float l2_a = 0.0f;
#ifdef __hexagon__
                                q4_hmx_quant_act_u16_full_v81(l1_xrot, p->k_cols, u16_dst,
                                                              &p->sx_tok[t], &sum_a16, &l2_a);
#else
                                q4_fitq_hmx_quant_act_u16_host(l1_xrot, p->k_cols, u16_dst,
                                                               &p->sx_tok[t], &sum_a16, &l2_a);
#endif
                                p->dc_tok[t] = p->dc_coeff * (float)sum_a16;
                                if (l2_a > local_max_l2) local_max_l2 = l2_a;
                            } else {
                                for (uint32_t c = 0u; c < p->k_cols; ++c) u16_dst[c] = 0x8000u;
                                p->sx_tok[t] = 0.0f;
                                p->dc_tok[t] = 0.0f;
                            }
                        }
#ifdef __hexagon__
                        q4_hmx_pack_row_32xK_hf_pairs_v81(l1_u16, mi_dst + (size_t)lpair * 128u,
                                                          p->k_cols, 1u);
#else
                        memcpy((uint16_t *)mi_dst + (size_t)(lpair * 2u) * p->k_cols,
                               l1_u16, (size_t)2u * p->k_cols * sizeof(uint16_t));
#endif
                    }
#ifdef __hexagon__
                    if (p->use_act_udma) {
                        q4_dcache_clean(mi_dst, p->act_m_bytes);
                    }
#endif
                }
            } else {
                const uint32_t tot_rp = p->n_m32 * 16u;
                for (uint32_t rp = wid; rp < tot_rp; rp += nw) {
                    const uint32_t mi    = rp >> 4;
                    const uint32_t lpair = rp & 15u;
                    const uint32_t t0    = mi * 32u + lpair * 2u;
                    for (uint32_t s = 0u; s < 2u; ++s) {
                        const uint32_t t = t0 + s;
                        uint16_t *u16_dst = l1_u16 + (size_t)s * p->k_cols;
                        if (t < p->s_tok) {
                            memcpy(l1_xrot, p->X + (size_t)t * p->k_cols, (size_t)p->k_cols * sizeof(float));
                            q4_fitq_rot_in_inplace(l1_xrot, p->k_cols, p->rot_in, p->in_signs);
                            int32_t sum_a16 = 0;
                            float l2_a = 0.0f;
#ifdef __hexagon__
                            q4_hmx_quant_act_u16_full_v81(l1_xrot, p->k_cols, u16_dst,
                                                          &p->sx_tok[t], &sum_a16, &l2_a);
#else
                            q4_fitq_hmx_quant_act_u16_host(l1_xrot, p->k_cols, u16_dst,
                                                           &p->sx_tok[t], &sum_a16, &l2_a);
#endif
                            p->dc_tok[t] = p->dc_coeff * (float)sum_a16;
                            if (l2_a > local_max_l2) local_max_l2 = l2_a;
                        } else {
                            for (uint32_t c = 0u; c < p->k_cols; ++c) u16_dst[c] = 0x8000u;
                            p->sx_tok[t] = 0.0f;
                            p->dc_tok[t] = 0.0f;
                        }
                    }
                    uint8_t *mi_dst = p->act_crot_ddr + (size_t)mi * p->act_m_bytes;
#ifdef __hexagon__
                    q4_hmx_pack_row_32xK_hf_pairs_v81(l1_u16, mi_dst + (size_t)lpair * 128u,
                                                      p->k_cols, 1u);
#else
                    memcpy((uint16_t *)mi_dst + (size_t)(lpair * 2u) * p->k_cols,
                           l1_u16, (size_t)2u * p->k_cols * sizeof(uint16_t));
#endif
                }
            }
        }
        p->w_max_l2_a[wid] = local_max_l2;
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

        if (wid == 0u) {
            float max_l2 = 0.0f;
            for (uint32_t w = 0u; w < nw; ++w) {
                if (p->w_max_l2_a[w] > max_l2) max_l2 = p->w_max_l2_a[w];
            }
            p->max_norm_a     = sqrtf(max_l2);
            p->bias_params[0] = 1.0001f * p->max_norm_a;
            p->bias_params[1] = p->unit_f32;
#ifdef __hexagon__
            if (p->use_act_udma && p->n_m32 < nw) {
                q4_dcache_clean(p->act_crot_ddr, (size_t)p->n_m32 * p->act_m_bytes);
            }
            if (p->use_udma) {
                (void)q4_dma_wait_all(p->dma); /* Band 0 raw weights ready in vbuf[0] */
            }
            if (p->use_act_udma) {
                (void)q4_dma_copy_async_1d(p->dma, 0u, p->act_vtcm[0],
                                           p->act_crot_ddr, tile0_b, 1);
            } else {
                q4_hvx_memcpy_128b_v81(p->act_vtcm[0], p->act_crot_ddr, tile0_b >> 7);
            }
#else
            memcpy(p->act_vtcm[0], p->act_crot_ddr, tile0_b);
#endif
        }
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
    } else {
        if (wid == 0u) {
#ifdef __hexagon__
            if (p->use_udma) {
                (void)q4_dma_wait_all(p->dma); /* Band 0 raw weights ready in vbuf[0] */
            }
            if (p->use_act_udma) {
                (void)q4_dma_copy_async_1d(p->dma, 0u, p->act_vtcm[0],
                                           p->act_crot_ddr, tile0_b, 1);
            } else {
                q4_hvx_memcpy_128b_v81(p->act_vtcm[0], p->act_crot_ddr, tile0_b >> 7);
            }
#else
            memcpy(p->act_vtcm[0], p->act_crot_ddr, tile0_b);
#endif
        }
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
    }

    /* ---- Prime Band 0: Unpack -> Barrier -> Bias (+ wait act_tile 0 uDMA) -> Barrier ---- */
    const uint8_t *raw0 = p->use_udma ? p->vbuf[0] : p->src_tiles;
    q4_fitq_hmx_ws_prep1(p, raw0, 0u, wid, unpack_nw);
    if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

    q4_fitq_hmx_ws_prep2(p, 0u, 0u, 0u, wid, nw, unpack_nw);
#ifdef __hexagon__
    if (p->use_act_udma && wid == 0u) {
        (void)q4_dma_wait_all(p->dma); /* act_vtcm[0] ready */
    }
#endif
    if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

    /* ---- Weight-Stationary 2D Strip Loop: Outer Band bi x Inner Act Tile ti (n_tiles >= 2) ---- */
    const uint32_t total_steps = p->n_bands * n_tiles;
    for (uint32_t step = 0u; step < total_steps; ++step) {
        const uint32_t bi        = step / n_tiles;
        const uint32_t ti        = step % n_tiles;
        const uint32_t bslot     = bi & 1u;
        const uint32_t nxt_bslot = bslot ^ 1u;
        const uint32_t aslot     = step & 1u;
        const uint32_t oslot     = step & 1u;
        const uint32_t rem_m32   = p->n_m32 - ti * tm_cap;
        const uint32_t tile_m32  = (rem_m32 >= tm_cap) ? tm_cap : rem_m32;
        const int need_next_act  = (step + 1u < total_steps) ? 1 : 0;
        const int need_udma_band = (p->use_udma && ti == 0u && bi + 1u < p->n_bands) ? 1 : 0;
        const int need_prep_band = (ti == 1u && bi + 1u < p->n_bands) ? 1 : 0;
        int sub_rc = Q4_OK;

        if (wid == 0u) {
            const uint32_t next_ti  = need_next_act ? ((step + 1u) % n_tiles) : 0u;
            const uint32_t next_rem = p->n_m32 - next_ti * tm_cap;
            const uint32_t next_m32 = (next_rem >= tm_cap) ? tm_cap : next_rem;
            const uint32_t next_ab  = next_m32 * p->act_m_bytes;
            const uint8_t *next_src = p->act_crot_ddr + (size_t)(next_ti * tm_cap) * p->act_m_bytes;
#ifdef __hexagon__
            p->hmx_args[oslot].p        = p;
            p->hmx_args[oslot].bslot    = bslot;
            p->hmx_args[oslot].aslot    = aslot;
            p->hmx_args[oslot].oslot    = oslot;
            p->hmx_args[oslot].tile_m32 = tile_m32;
            sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_fitq_hmx_ws_cb, &p->hmx_args[oslot]);
            if (p->use_act_udma && need_next_act) {
                (void)q4_dma_copy_async_1d(p->dma, 0u, p->act_vtcm[aslot ^ 1u],
                                           next_src, next_ab, 1);
                if (need_udma_band) {
                    (void)q4_dma_link_1d(p->dma, 0u, 1u, p->vbuf[nxt_bslot],
                                         p->src_tiles + (size_t)(bi + 1u) * p->raw_band_bytes,
                                         p->raw_band_bytes, 1);
                }
            } else if (need_udma_band) {
                (void)q4_dma_copy_async_1d(p->dma, 0u, p->vbuf[nxt_bslot],
                                           p->src_tiles + (size_t)(bi + 1u) * p->raw_band_bytes,
                                           p->raw_band_bytes, 1);
                if (need_next_act) {
                    q4_hvx_memcpy_128b_v81(p->act_vtcm[aslot ^ 1u], next_src, next_ab >> 7);
                }
            } else if (need_next_act) {
                q4_hvx_memcpy_128b_v81(p->act_vtcm[aslot ^ 1u], next_src, next_ab >> 7);
            }
#else
            q4_fitq_hmx_ws_run_tile_host(p, bslot, aslot, oslot, tile_m32);
            if (need_next_act) {
                memcpy(p->act_vtcm[aslot ^ 1u], next_src, next_ab);
            }
            (void)need_udma_band;
#endif
        }

        const uint32_t prev_step = (step > 0u) ? (step - 1u) : 0u;
        const uint32_t prev_bi   = prev_step / n_tiles;
        const uint32_t prev_ti   = prev_step % n_tiles;

        if (need_prep_band) {
            /* Only on ti==1 (3-7% of steps): split Prep_1 || Barrier || Prep_2 + Fused Epi(step-1) */
            const uint8_t *raw_nxt = p->use_udma
                ? p->vbuf[nxt_bslot]
                : (p->src_tiles + (size_t)(bi + 1u) * p->raw_band_bytes);
            q4_fitq_hmx_ws_prep1(p, raw_nxt, nxt_bslot, wid, unpack_nw);
            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) {
#ifdef __hexagon__
                if (wid == 0u && sub_rc == Q4_OK) (void)q4_session_hmx_wait(p->ctx->sess);
#endif
                return;
            }
            q4_fitq_hmx_ws_prep2(p, bi + 1u, nxt_bslot, (bi + 1u) % 3u, wid, nw, unpack_nw);
            if (step > 0u) {
                q4_fitq_hmx_ws_epi_fused(p, prev_bi, prev_ti, prev_step & 1u, prev_bi % 3u, wid, nw);
            }
        } else if (step > 0u) {
            /* 93-97% of steps: 1-pass L1D Fused Epi(step-1) with ZERO intermediate barrier! */
            q4_fitq_hmx_ws_epi_fused(p, prev_bi, prev_ti, prev_step & 1u, prev_bi % 3u, wid, nw);
        }

        if (wid == 0u) {
#ifdef __hexagon__
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
            if (wrc != Q4_OK) {
                __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
            }
            if ((p->use_act_udma && need_next_act) || need_udma_band) {
                (void)q4_dma_wait_all(p->dma);
            }
#else
            (void)sub_rc;
#endif
        }

        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
    }

    /* ---- Drain Final Tile Epilogue (1-pass L1D fused, 0 extra barriers!) ---- */
    const uint32_t last_step = total_steps - 1u;
    const uint32_t last_bi   = last_step / n_tiles;
    const uint32_t last_ti   = last_step % n_tiles;
    q4_fitq_hmx_ws_epi_fused(p, last_bi, last_ti, last_step & 1u, last_bi % 3u, wid, nw);
}

static __attribute__((noinline)) int q4_linear_fitq_t4_hmx_w8a16_ws_slab_ex(
    q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
    const float *X, uint32_t s_tok,
    uint32_t row_start, uint32_t row_count,
    uint32_t flags, float *Y, uint16_t *Y_f16, uint32_t y_stride,
    q4_fitq_ws_act_t *ws_act, int allow_cache) {
    if (!Y && !Y_f16) return 0;
    if (!(flags & Q4_STEP_FLAG_USE_HMX) || (flags & Q4_STEP_FLAG_REF_C_KERNELS)) return 0;
    if (W->layout_mode != Q4_LAYOUT_HVX_FITQ32 || W->qtype != Q4_QT_HVX_FITQ_T4) return 0;
    if (s_tok <= Q4_MAX_BATCH_K || s_tok > Q4_TWO_PASS_MAX_STOK) return 0;
    if ((row_start & 511u) != 0u || row_count < 512u || (row_count & 511u) != 0u ||
        row_start + row_count > W->n_rows) return 0;
    if (W->k_cols < 128u || W->k_cols > 4096u || (W->k_cols & 63u) != 0u) return 0;
    if (!ctx->buf_fwht_rot || ctx->buf_fwht_cap_elems < 81920u || !ctx->worker_dq || !ctx->buf_qkvz) {
        return 0;
    }

    const uint32_t K         = W->k_cols;
    const int      use_w8a8  = ((K & 127u) == 0u) ? 1 : 0;
    const uint32_t n_m32     = use_w8a8 ? ((s_tok + 63u) >> 6) : ((s_tok + 31u) >> 5);
    const uint32_t act_m_b   = 64u * K; /* W8A8: 64*K*1 B (half RAM!); W8A16: 32*K*2 B */
    const uint32_t out_m_b_1 = use_w8a8 ? 65536u : 32768u;
    const uint32_t bias_b_1  = use_w8a8 ? 8192u  : 4096u;
    const size_t   act_tot_b = (size_t)n_m32 * act_m_b;
    const size_t   pool_b    = ctx->buf_qkvz_pool_elems * sizeof(float);
    if (n_m32 < 2u || act_tot_b > pool_b) return 0;

    /* Guard: X and Y/Y_f16 must not alias ctx->buf_qkvz (host-side RPCMEM buffers never do). */
    const void *y_ptr_chk = Y ? (const void *)Y : (const void *)Y_f16;
    const size_t y_el_b   = Y ? sizeof(float) : sizeof(uint16_t);
    if (q4_ptr_ranges_overlap(X, (size_t)s_tok * K * sizeof(float), ctx->buf_qkvz, pool_b) ||
        q4_ptr_ranges_overlap(y_ptr_chk, (size_t)s_tok * y_stride * y_el_b, ctx->buf_qkvz, pool_b)) {
        return 0;
    }

    const uint32_t cap = q4_fitq_max_bytes(W);
    q4_fitq_mat_hdr_t hdr __attribute__((aligned(128)));
    if (q4_fitq_read_validate_hdr(W->data, cap, W->n_rows, W->k_cols, &hdr) != Q4_OK) return 0;
    if (hdr.code_id != 3u || hdr.rot_out > 512u) return 0;
    const uint8_t *tiles_base = W->data + hdr.tiles_off;
    if (((uintptr_t)tiles_base & 127u) != 0u) return 0;

    const uint32_t n_kt          = K >> 4;
    const uint32_t band0         = row_start >> 9;
    const uint32_t n_bands_512   = row_count >> 9;
    const uint32_t raw_sub_bytes = n_kt * 4096u; /* 256 * K B per 512-row band */

    /* Wave 3C-2 (G-IN): Try 1024-row (band_mult=2) W8A8 first when K==2048 & even n_bands_512!
     * Halves act_crot_ddr uDMA reloads (5.76 -> 2.88 GB) & halves barriers on GDN_QKV/GATE/QSA_Q! */
    const int try_bm2 = (use_w8a8 && K == 2048u && n_bands_512 >= 2u && (n_bands_512 & 1u) == 0u) ? 1 : 0;
    uint32_t band_mult      = 1u;
    uint32_t tile_m32_cap   = 0u;
    uint32_t act_tile_bytes = 0u;
    uint32_t n_tiles_use    = 0u;

    q4_fitq_hmx_vtcm_layout_t vlay;
    uint8_t *arena = NULL;
    q4_dma_ctx_t *dma = NULL;
    int use_udma = 0;
    int use_act_udma = 0;
#ifdef __hexagon__
    if (ctx->hmx_i8_verified < 0 || !q4_session_hmx_available(ctx->sess)) return 0;
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->overlay_base || vtcm->overlay_bytes == 0u) return 0;
    if (!q4_ptr_is_ddr(vtcm, W->data) || !q4_ptr_is_ddr(vtcm, ctx->buf_qkvz)) return 0;
    dma = q4_session_dma(ctx->sess);
    const int can_dma_hw = (!ctx->dma_busy_moe && dma && dma->udma_enabled &&
                            (raw_sub_bytes & 127u) == 0u) ? 1 : 0;
    int planned = 0;
    if (try_bm2) {
        const uint32_t raw2  = raw_sub_bytes * 2u;
        const uint32_t bias2 = bias_b_1 * 2u;
        const uint32_t caps2[2] = { (n_m32 >= 4u) ? 2u : 0u, 1u };
        for (int ci = 0; ci < 2 && !planned; ++ci) {
            const uint32_t c = caps2[ci];
            if (c == 0u) continue;
            const uint32_t nt = (n_m32 + c - 1u) / c;
            if (nt < 2u) continue;
            const uint32_t ab = c * act_m_b;
            const uint32_t ob = c * (out_m_b_1 * 2u);
            const int want_u = (can_dma_hw && raw2 <= 0x00F00000u && ab <= 0x00F00000u) ? 1 : 0;
            if (q4_fitq_hmx_plan_vtcm_1024(&vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                                           K, ab, ob, bias2, raw2, want_u) &&
                (!want_u || vlay.use_udma)) {
                band_mult      = 2u;
                tile_m32_cap   = c;
                act_tile_bytes = ab;
                n_tiles_use    = nt;
                planned        = 1;
            }
        }
    }
    if (!planned) {
        uint32_t caps_try[3];
        if (use_w8a8) {
            caps_try[0] = (K <= 2048u && n_m32 >= 8u) ? 4u : 0u;
            caps_try[1] = (n_m32 >= 4u) ? 2u : 0u;
            caps_try[2] = 1u;
        } else {
            caps_try[0] = (K <= 2048u && n_m32 >= 8u) ? 4u : 0u;
            caps_try[1] = 2u;
            caps_try[2] = 0u;
        }
        for (int ci = 0; ci < 3 && !planned; ++ci) {
            const uint32_t c = caps_try[ci];
            if (c == 0u) continue;
            const uint32_t nt = (n_m32 + c - 1u) / c;
            if (nt < 2u) continue;
            const uint32_t ab = c * act_m_b;
            const uint32_t ob = c * out_m_b_1;
            const int want_u = (can_dma_hw && raw_sub_bytes <= 0x00F00000u && ab <= 0x00F00000u) ? 1 : 0;
            const int is_last = (ci == 2 || (ci == 1 && caps_try[2] == 0u)) ? 1 : 0;
            if (q4_fitq_hmx_plan_vtcm_ex(&vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                                         K, 2u, ab, ob, bias_b_1, raw_sub_bytes, want_u) &&
                (is_last || !want_u || vlay.use_udma)) {
                band_mult      = 1u;
                tile_m32_cap   = c;
                act_tile_bytes = ab;
                n_tiles_use    = nt;
                planned        = 1;
            }
        }
    }
    if (!planned) return 0;
    q4_vtcm_preload_drain(ctx);
    if (ctx->hmx_i8_verified == 0) {
        float me = 0.0f;
        uint32_t fm = 0u;
        int src = q4_hmx_i8_selftest_sess(ctx->sess, vtcm, &me, &fm);
        if (src == Q4_OK && fm == 0u) {
            ctx->hmx_i8_verified = 1;
        } else {
            ctx->hmx_i8_verified = -1;
            return 0;
        }
    }
    arena        = vtcm->overlay_base;
    use_udma     = vlay.use_udma;
    use_act_udma = (can_dma_hw && act_tile_bytes <= 0x00F00000u && (act_tile_bytes & 127u) == 0u) ? 1 : 0;
#else
    int planned = 0;
    if (try_bm2) {
        const uint32_t caps2[2] = { (n_m32 >= 4u) ? 2u : 0u, 1u };
        for (int ci = 0; ci < 2 && !planned; ++ci) {
            const uint32_t c = caps2[ci];
            if (c == 0u) continue;
            const uint32_t nt = (n_m32 + c - 1u) / c;
            if (nt < 2u) continue;
            const uint32_t ab = c * act_m_b;
            const uint32_t ob = c * (out_m_b_1 * 2u);
            if (q4_fitq_hmx_plan_vtcm_1024(&vlay, 0u, 8096u * 1024u,
                                           K, ab, ob, bias_b_1 * 2u, 0u, 0)) {
                band_mult      = 2u;
                tile_m32_cap   = c;
                act_tile_bytes = ab;
                n_tiles_use    = nt;
                planned        = 1;
            }
        }
    }
    if (!planned) {
        uint32_t caps_try[3];
        if (use_w8a8) {
            caps_try[0] = (K <= 2048u && n_m32 >= 8u) ? 4u : 0u;
            caps_try[1] = (n_m32 >= 4u) ? 2u : 0u;
            caps_try[2] = 1u;
        } else {
            caps_try[0] = (K <= 2048u && n_m32 >= 8u) ? 4u : 0u;
            caps_try[1] = 2u;
            caps_try[2] = 0u;
        }
        for (int ci = 0; ci < 3 && !planned; ++ci) {
            const uint32_t c = caps_try[ci];
            if (c == 0u) continue;
            const uint32_t nt = (n_m32 + c - 1u) / c;
            if (nt < 2u) continue;
            const uint32_t ab = c * act_m_b;
            const uint32_t ob = c * out_m_b_1;
            if (q4_fitq_hmx_plan_vtcm_ex(&vlay, 0u, 8096u * 1024u,
                                         K, 2u, ab, ob, bias_b_1, 0u, 0)) {
                band_mult      = 1u;
                tile_m32_cap   = c;
                act_tile_bytes = ab;
                n_tiles_use    = nt;
                planned        = 1;
            }
        }
    }
    if (!planned) return 0;
    arena = (uint8_t *)malloc(vlay.total_bytes);
    if (!arena) return 0;
    (void)act_tile_bytes;
#endif

    const uint32_t raw_band_bytes = raw_sub_bytes * band_mult;
    const uint32_t n_bands        = n_bands_512 / band_mult;

    const uint8_t *in_signs = (hdr.flags & Q4_FITQ_FLAG_IN_SIGNS) ? (W->data + hdr.insign_off) : NULL;
    const uint8_t has_in_s  = in_signs ? 1u : 0u;
    int reuse_act = 0;
    if (allow_cache && ws_act && ws_act->valid &&
        ws_act->x_ptr == X && ws_act->s_tok == s_tok && ws_act->k_cols == K &&
        ws_act->rot_in == hdr.rot_in && ws_act->c256 == hdr.c256 &&
        ws_act->has_in_signs == has_in_s) {
        if (!has_in_s) {
            reuse_act = 1;
        } else if (ws_act->in_signs_ptr &&
                   (ws_act->in_signs_ptr == in_signs ||
                    memcmp(ws_act->in_signs_ptr, in_signs, K >> 3) == 0)) {
            reuse_act = 1;
        }
    }

    q4_fitq_hmx_ws_pipe_t pipe;
    memset(&pipe, 0, sizeof(pipe));
    pipe.ctx            = ctx;
    pipe.dma            = dma;
    pipe.X              = X;
    pipe.src_tiles      = tiles_base + (size_t)band0 * raw_sub_bytes;
    pipe.srow_base      = (const uint16_t *)(W->data + hdr.srow_off) + (size_t)band0 * 512u;
    pipe.in_signs       = in_signs;
    pipe.out_signs      = (hdr.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (W->data + hdr.outsign_off + (size_t)band0 * 64u) : NULL;
    pipe.Y              = Y;
    pipe.Y_f16          = Y_f16;
    pipe.act_crot_ddr   = (uint8_t *)ctx->buf_qkvz;
    pipe.wgt_tile_bytes = (size_t)32u * K;
    pipe.act_m_bytes    = act_m_b;
    pipe.out_m_bytes    = out_m_b_1 * band_mult;
    pipe.raw_sub_bytes  = raw_sub_bytes;
    pipe.raw_band_bytes = raw_band_bytes;
    pipe.band_mult      = band_mult;
    pipe.k_cols         = K;
    pipe.n_kt           = n_kt;
    pipe.n_bands        = n_bands;
    pipe.s_tok          = s_tok;
    pipe.n_m32          = n_m32;
    pipe.tile_m32_cap   = tile_m32_cap;
    pipe.n_tiles        = n_tiles_use;
    pipe.y_stride       = y_stride;
    pipe.rot_in         = hdr.rot_in;
    pipe.rot_out        = hdr.rot_out;
    pipe.reuse_act      = reuse_act;
    pipe.use_udma       = use_udma;
    pipe.use_act_udma   = use_act_udma;
    pipe.use_w8a8       = use_w8a8;
    pipe.unit_f32       = hdr.unit_f32;
    pipe.dc_coeff       = use_w8a8
                        ? (29.0f - (float)hdr.c256 * (1.0f / 256.0f))
                        : ((29.0f - (float)hdr.c256 * (1.0f / 256.0f)) * (1.0f / 256.0f));
    pipe.hmx_err        = Q4_OK;
    q4_submk_barrier_init(&pipe.bar);

    /* Slice VTCM / host arena via 4 MiB TLB page-safe planner (0 overlap, 0 boundary traps) */
    pipe.act_vtcm[0] = arena + vlay.off_act[0];
    pipe.act_vtcm[1] = arena + vlay.off_act[1];
    pipe.wgt_crot[0] = arena + vlay.off_wgt[0];
    pipe.wgt_crot[1] = arena + vlay.off_wgt[1];
    pipe.out_crot[0] = arena + vlay.off_out[0];
    pipe.out_crot[1] = arena + vlay.off_out[1];
    pipe.bias_buf[0] = (uint32_t *)(arena + vlay.off_bias[0]);
    pipe.bias_buf[1] = (uint32_t *)(arena + vlay.off_bias[1]);
    if (use_udma) {
        pipe.vbuf[0] = arena + vlay.off_vbuf[0];
        pipe.vbuf[1] = arena + vlay.off_vbuf[1];
    }

    /* Slice DDR scratch inside ctx->buf_fwht_rot (232 KiB <= 320 KiB, 128B aligned;
     * sx_tok & dc_tok stay at fixed +192/+200 KiB for reuse_act across band_mult 1 <-> 2!). */
    uint8_t *dp = (uint8_t *)ctx->buf_fwht_rot;
    pipe.dst_swz    = NULL;
    pipe.sum_w_part = (int32_t *)(dp + 131072u); /* +128 KiB:  24 KiB (12 x 512 i32) */
    pipe.l2_w_part  = (uint32_t *)(dp + 155648u);/* +152 KiB:  24 KiB (12 x 512 u32) */
    pipe.srow_h32_w = (uint32_t *)(dp + 192512u);/* +188 KiB: 1.5 KiB */
    pipe.sx_tok     = (float *)(dp + 196608u);   /* +192 KiB:   8 KiB (2048 floats, FIXED!) */
    pipe.dc_tok     = (float *)(dp + 204800u);   /* +200 KiB:   8 KiB (2048 floats, FIXED!) */
    pipe.sc_dc[0]   = (float *)(dp + 212992u);   /* +208 KiB:   8 KiB (up to 1024x2 f32) */
    pipe.sc_dc[1]   = (float *)(dp + 221184u);   /* +216 KiB:   8 KiB */
    pipe.sc_dc[2]   = (float *)(dp + 229376u);   /* +224 KiB:   8 KiB (ends @ 232 KiB <= 320 KiB!) */

    if (reuse_act) {
        pipe.max_norm_a     = ws_act->max_norm_a;
        pipe.bias_params[0] = 1.0001f * ws_act->max_norm_a;
        pipe.bias_params[1] = pipe.unit_f32;
    }

#ifdef __hexagon__
    const uint64_t hmx_c0 = q4_read_pcycles();
    if (use_udma) {
        if (q4_dma_copy_async_1d(dma, 0u, pipe.vbuf[0], pipe.src_tiles, raw_band_bytes, 1) != Q4_OK) {
            pipe.use_udma = 0;
            use_udma = 0;
        }
    }
#endif

    const uint32_t n_workers = q4_session_n_workers(ctx->sess);
    if (n_workers > 1u) {
        q4_pool_dispatch(ctx->sess, q4_fitq_hmx_ws_pipe_worker, &pipe);
    } else {
        q4_fitq_hmx_ws_pipe_worker(&pipe, 0u, 1u);
    }

#ifdef __hexagon__
    if (use_udma || use_act_udma) {
        (void)q4_dma_wait_all(dma);
    }
    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
#else
    free(arena);
#endif

    if (pipe.hmx_err != Q4_OK) {
        if (ws_act) ws_act->valid = 0u;
        return 0;
    }
    if (allow_cache && ws_act && !reuse_act) {
        ws_act->x_ptr        = X;
        ws_act->in_signs_ptr = in_signs;
        ws_act->max_norm_a   = pipe.max_norm_a;
        ws_act->s_tok        = s_tok;
        ws_act->k_cols       = K;
        ws_act->rot_in       = hdr.rot_in;
        ws_act->c256         = hdr.c256;
        ws_act->has_in_signs = has_in_s;
        ws_act->valid        = 1u;
    }
    return 1;
}

static __attribute__((noinline)) int q4_linear_fitq_t4_hmx_w8a16_ws_slab(
    q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
    const float *X, uint32_t s_tok,
    uint32_t row_start, uint32_t row_count,
    uint32_t flags, float *Y, uint32_t y_stride,
    q4_fitq_ws_act_t *ws_act, int allow_cache) {
    return q4_linear_fitq_t4_hmx_w8a16_ws_slab_ex(ctx, W, X, s_tok, row_start, row_count,
                                                  flags, Y, NULL, y_stride, ws_act, allow_cache);
}

/* ============================================================================
 * Drop 2C (G1): True Weight-Stationary W8A8 64xK (54.8 TOPS) TILE32 Slab
 *   - 1x L1D-fused FWHT-64 + U8 (G=64 exact, u8>=1) pre-pack into idle
 *     ctx->buf_qkvz (<= 8.63 MiB <= 10.0 MiB -> 0 B extra heap, 0 rot_buf DDR!).
 *   - Optional cross-matrix activation reuse (shared_gate + shared_up, k + v).
 *   - Weight-stationary outer bands (p_blk = 8..32 pairs = 512..2048 rows) with
 *     1.0x raw weight uDMA even at K=4096, nonstop zero-bubble HMX 64x64 dual
 *     streaming overlapped with 8T exact 16-bit epilogue + async act uDMA!
 * ============================================================================ */
#ifdef __hexagon__
typedef struct {
    const float *X;
    uint8_t     *act_u8_ddr;
    float       *sx_ddr;
    uint32_t     s_tok;
    uint32_t     n_m64;
    uint32_t     k_cols;
    uint32_t     k_acc;
    uint32_t     fwht_flags;
    uint32_t     fwht_seed;
    uint16_t     fwht_blk;
    float       *worker_dq;
} q4_t32_ws_u8_act_job_t;

static void q4_t32_ws_u8_act_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_t32_ws_u8_act_job_t *j = (const q4_t32_ws_u8_act_job_t *)arg;
    const uint32_t K           = j->k_cols;
    const uint32_t k_acc       = j->k_acc;
    const uint32_t n_kblk_full = K / k_acc;
    const int      do_fw64     = (j->fwht_blk == 64u) ? 1 : 0;
    uint8_t *wbase   = (uint8_t *)(j->worker_dq + (size_t)wid * 12288u); /* 48 KiB L1D */
    uint8_t *u8_q4   = wbase;                                             /* <= 8 KiB [4][<=2048] */
    float   *f32_tmp = (float *)(wbase + 8192u);                          /* <= 8 KiB [<=2048] */

    for (uint32_t mi64 = wid; mi64 < j->n_m64; mi64 += nw) {
        const uint32_t m0 = mi64 * 64u;
        for (uint32_t k0 = 0u; k0 < K; k0 += 2048u) {
            const uint32_t k_t = (K - k0 > 2048u) ? 2048u : (K - k0);
            uint8_t *act_slab  = j->act_u8_ddr + (size_t)j->n_m64 * 64u * k0
                               + (size_t)mi64 * 64u * k_t;
            for (uint32_t ks = 0u; ks < k_t; ks += k_acc) {
                const uint32_t bk_abs = (k0 + ks) / k_acc;
                uint8_t *dst_blk      = act_slab + (size_t)ks * 64u;
                for (uint32_t q = 0u; q < 16u; ++q) {
                    const uint32_t r0 = q * 4u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t t = m0 + r0 + k;
                        uint8_t *dst_u   = u8_q4 + (size_t)k * k_acc;
                        float   *dst_sx  = j->sx_ddr + (size_t)t * n_kblk_full + bk_abs;
                        if (t < j->s_tok) {
                            const float *src = j->X + (size_t)t * K + k0 + ks;
                            if (do_fw64) {
                                memcpy(f32_tmp, src, (size_t)k_acc * sizeof(float));
                                q4_fwht64_apply_hvx(f32_tmp, k_acc, j->fwht_flags, j->fwht_seed);
                                q4_hmx_quant_act_u8_nosum_v81(f32_tmp, k_acc, dst_u, dst_sx);
                            } else {
                                q4_hmx_quant_act_u8_nosum_v81(src, k_acc, dst_u, dst_sx);
                            }
                        } else {
                            memset(dst_u, 0x80, k_acc);
                            *dst_sx = 0.0f;
                        }
                    }
                    q4_hmx_pack_act_quad_u8_v81(u8_q4, dst_blk + (size_t)q * 128u, k_acc);
                }
            }
        }
    }
}

typedef struct {
    const uint8_t *act_base;
    const uint8_t *wgt_base;
    const uint8_t *bias_base;
    uint8_t       *out_base;
    uint32_t       bp_cnt;
    uint32_t       n_kblk;
    uint32_t       k_acc;
    size_t         wgt_pair_bytes;
    size_t         bias_pair_bytes;
    size_t         out_pair_bytes;
    int            use_nop;
} q4_t32_ws_u8_hmx_arg_t;

static void q4_t32_ws_u8_hmx_cb(void *arg) {
    const q4_t32_ws_u8_hmx_arg_t *ha = (const q4_t32_ws_u8_hmx_arg_t *)arg;
    const size_t blk_b = (size_t)ha->k_acc * 64u;
    for (uint32_t bp = 0u; bp < ha->bp_cnt; ++bp) {
        const uint8_t *wc0 = ha->wgt_base  + (size_t)bp * ha->wgt_pair_bytes;
        const uint8_t *bc0 = ha->bias_base + (size_t)bp * ha->bias_pair_bytes;
        uint8_t       *ob0 = ha->out_base  + (size_t)bp * ha->out_pair_bytes;
        for (uint32_t bk = 0u; bk < ha->n_kblk; ++bk) {
            const uint8_t *ac = ha->act_base + (size_t)bk * blk_b;
            const uint8_t *wc = wc0 + (size_t)bk * blk_b;
            const uint8_t *bc = bc0 + (size_t)bk * 1024u;
            uint8_t       *ob = ob0 + (size_t)bk * 8192u;
            if (ha->use_nop) {
                q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81(ac, wc, ob, bc, ha->k_acc);
            } else {
                q4_hmx_gemm_64x64_k_u8s8_dual_v81(ac, wc, ob, bc, ha->k_acc);
            }
        }
    }
}

typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t        *ctx;
    q4_dma_ctx_t           *dma;
    const uint8_t          *src_base;
    const uint8_t          *act_u8_ddr;
    const float            *sx_ddr;
    float                  *sc_w_ddr;
    float                  *Y;
    uint8_t                *v_act[2];
    uint8_t                *v_out[2];
    uint32_t               *v_bias;
    uint8_t                *v_wgt;
    uint8_t                *v_vbuf;
    size_t                  tbytes;
    size_t                  pair_bytes;
    uint32_t                k_cols;
    uint32_t                k_acc;
    uint32_t                s_tok;
    uint32_t                n_m64;
    uint32_t                n_pairs;
    uint32_t                p_blk;
    uint32_t                b_out;
    uint32_t                vbuf_p;
    uint32_t                y_stride;
    uint16_t                qtype;
    float                   inv_sh;
    int                     use_wgt_udma;
    int                     use_act_udma;
    int                     src_in_vtcm;
    int                     use_nop;
    int                     hmx_err;
    q4_t32_ws_u8_hmx_arg_t  hmx_args[2];
    q4_submk_barrier_t      bar;
} q4_t32_ws_u8_pipe_t;

static inline void q4_t32_ws_u8_epi_batch(const q4_t32_ws_u8_pipe_t *p,
                                          uint32_t p0, uint32_t bp_start, uint32_t bp_cnt,
                                          uint32_t mi64, uint32_t k0, uint32_t n_kblk,
                                          uint32_t acc_flag, uint32_t oslot,
                                          uint32_t wid, uint32_t nw) {
    const uint32_t m0          = mi64 * 64u;
    const uint32_t cur_m       = (p->s_tok - m0 > 64u) ? 64u : (p->s_tok - m0);
    const uint32_t n_quads     = (cur_m + 3u) >> 2;
    const uint32_t n_kblk_full = p->k_cols / p->k_acc;
    const uint32_t bk_base     = k0 / p->k_acc;
    const uint8_t *out_slot    = p->v_out[oslot];

    if (n_kblk == 1u && bp_cnt <= 32u) {
        /* Wave 3C-1B: q-outer 0-frame ng1 epilogue -> L1D anti-aliased y_q4 -> contiguous HVX flush! */
        const uint32_t row_f   = bp_cnt * 64u;
        const uint32_t row_v   = bp_cnt * 2u;
        const uint32_t st_f    = row_f + 32u;              /* +128 B anti-aliasing! */
        const uint32_t st_b    = st_f * 4u;
        const uint32_t col_off = (p0 + bp_start) * 64u;
        const uint32_t acc_bit = acc_flag ? 0x80000000u : 0u;
        float *y_q4 = p->ctx->worker_dq + (size_t)wid * 12288u;
        for (uint32_t q = wid; q < n_quads; q += nw) {
            const uint32_t r0   = q * 4u;
            const uint32_t nt_q = (cur_m - r0 > 4u) ? 4u : (cur_m - r0);
            float sx_q4[4];
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t r = r0 + k;
                sx_q4[k] = (r < cur_m) ? p->sx_ddr[(size_t)(m0 + r) * n_kblk_full + bk_base] : 0.0f;
            }
            if (acc_flag) {
                for (uint32_t k = 0u; k < nt_q; ++k) {
                    const float *src_r = p->Y + (size_t)(m0 + r0 + k) * p->y_stride + col_off;
                    float       *dst_r = y_q4 + (size_t)k * st_f;
                    if (((uintptr_t)src_r & 127u) == 0u) {
                        q4_hvx_memcpy_128b_v81(dst_r, src_r, row_v);
                    } else {
                        memcpy(dst_r, src_r, (size_t)row_f * sizeof(float));
                    }
                }
            }
            const uint32_t nt_arg = nt_q | acc_bit;
            for (uint32_t bp_rel = 0u; bp_rel < bp_cnt; ++bp_rel) {
                const uint32_t bp_abs = bp_start + bp_rel;
                const uint8_t *out_b  = out_slot + (size_t)bp_rel * 8192u + (size_t)q * 128u;
                const float   *sc_b   = p->sc_w_ddr + (size_t)bp_abs * 64u;
                float         *y_dst  = y_q4 + (size_t)bp_rel * 64u;
                q4_hmx_epi_u8s8_quad_half_ng1_f32_v81(out_b,         sc_b,       sx_q4, y_dst,       st_b, nt_arg);
                q4_hmx_epi_u8s8_quad_half_ng1_f32_v81(out_b + 4096u, sc_b + 32u, sx_q4, y_dst + 32u, st_b, nt_arg);
            }
            for (uint32_t k = 0u; k < nt_q; ++k) {
                float       *dst_r = p->Y + (size_t)(m0 + r0 + k) * p->y_stride + col_off;
                const float *src_r = y_q4 + (size_t)k * st_f;
                if (((uintptr_t)dst_r & 127u) == 0u) {
                    q4_hvx_memcpy_128b_v81(dst_r, src_r, row_v);
                } else {
                    memcpy(dst_r, src_r, (size_t)row_f * sizeof(float));
                }
            }
        }
        return;
    }

    const uint32_t ng_word     = n_kblk | (acc_flag ? 0x80000000u : 0u);
    const size_t   out_pair    = (size_t)n_kblk * 8192u;
    const size_t   sc_pair     = (size_t)n_kblk * 64u;
    const uint32_t tot_t       = bp_cnt * 2u * n_quads;

    for (uint32_t task = wid; task < tot_t; task += nw) {
        const uint32_t bp_rel = task / (2u * n_quads);
        const uint32_t rem    = task - bp_rel * (2u * n_quads);
        const uint32_t half   = rem / n_quads;
        const uint32_t q      = rem - half * n_quads;
        const uint32_t bp_abs = bp_start + bp_rel;
        const uint32_t n_col  = (p0 + bp_abs) * 64u + half * 32u;
        const uint32_t r0     = q * 4u;

        const uint8_t *out_p  = out_slot + (size_t)bp_rel * out_pair
                              + (size_t)half * 4096u + (size_t)q * 128u;
        const float   *sc_p   = p->sc_w_ddr + (size_t)bp_abs * sc_pair + (size_t)half * 32u;
        const float   *sx_ptrs[4];
        float         *y_ptrs[4];
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t r = r0 + k;
            const uint32_t t = m0 + r;
            if (r < cur_m) {
                sx_ptrs[k] = p->sx_ddr + (size_t)t * n_kblk_full + bk_base;
                y_ptrs[k]  = p->Y + (size_t)t * p->y_stride + n_col;
            } else {
                sx_ptrs[k] = p->sx_ddr + (size_t)m0 * n_kblk_full + bk_base;
                y_ptrs[k]  = NULL;
            }
        }
        q4_hmx_epi_u8s8_quad_half_f32_v81(out_p, sc_p, sx_ptrs, y_ptrs, ng_word);
    }
}

static inline void q4_t32_ws_u8_copy_act_hvx(uint8_t *dst_vtcm, const uint8_t *src_ddr,
                                             size_t bytes, uint32_t wid, uint32_t nw) {
    const uint32_t n_vecs = (uint32_t)(bytes >> 7);
    const uint32_t vpw    = (n_vecs + nw - 1u) / nw;
    const uint32_t v0     = wid * vpw;
    if (v0 >= n_vecs) return;
    const uint32_t cnt    = (v0 + vpw < n_vecs) ? vpw : (n_vecs - v0);
    q4_hvx_copy_vecs_v81(dst_vtcm + (size_t)v0 * 128u, src_ddr + (size_t)v0 * 128u, cnt);
}

static void q4_t32_ws_u8_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_t32_ws_u8_pipe_t *p = (q4_t32_ws_u8_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t K       = p->k_cols;
    const uint32_t k_acc   = p->k_acc;
    const size_t   wgt_hb  = (size_t)k_acc * 32u;
    const size_t   wgt_bb  = (size_t)k_acc * 64u;
    uint32_t seq = 0u;

    for (uint32_t p0 = 0u; p0 < p->n_pairs; p0 += p->p_blk) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
        const uint32_t cur_p     = (p->n_pairs - p0 > p->p_blk) ? p->p_blk : (p->n_pairs - p0);
        const uint8_t *band_src  = p->src_base + (size_t)p0 * p->pair_bytes;
        const int      full_udma = (p->use_wgt_udma && p->vbuf_p >= cur_p) ? 1 : 0;
        const uint8_t *w_src     = band_src;
        int            w_in_vtcm = p->src_in_vtcm;

        if (full_udma) {
            if (wid == 0u) {
                (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_vbuf, band_src,
                                           cur_p * (uint32_t)p->pair_bytes, 1);
                (void)q4_dma_wait_all(p->dma);
            }
            w_src     = p->v_vbuf;
            w_in_vtcm = 1;
            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        }

        for (uint32_t k0 = 0u; k0 < K; k0 += 2048u) {
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            const uint32_t k_t       = (K - k0 > 2048u) ? 2048u : (K - k0);
            const uint32_t n_kblk    = k_t / k_acc;
            const uint32_t acc_flag  = (k0 > 0u) ? 1u : 0u;
            const size_t   wgt_pair  = (size_t)k_t * 64u;
            const size_t   bias_pair = (size_t)n_kblk * 1024u;
            const size_t   out_pair  = (size_t)n_kblk * 8192u;
            const size_t   sc_pair   = (size_t)n_kblk * 64u;
            const size_t   act_sl_b  = (size_t)k_t * 64u;
            const uint8_t *act_k0    = p->act_u8_ddr + (size_t)p->n_m64 * 64u * k0;

            if (p->use_wgt_udma && !full_udma) {
                const uint32_t vp = p->vbuf_p;
                for (uint32_t c0 = 0u; c0 < cur_p; c0 += vp) {
                    const uint32_t cc = (cur_p - c0 > vp) ? vp : (cur_p - c0);
                    if (wid == 0u) {
                        (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_vbuf,
                                                   band_src + (size_t)c0 * p->pair_bytes,
                                                   cc * (uint32_t)p->pair_bytes, 1);
                        (void)q4_dma_wait_all(p->dma);
                    }
                    if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
                    if (c0 + cc >= cur_p) {
                        if (p->use_act_udma && wid == 0u) {
                            (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_act[0], act_k0, (uint32_t)act_sl_b, 1);
                        } else if (!p->use_act_udma) {
                            q4_t32_ws_u8_copy_act_hvx(p->v_act[0], act_k0, act_sl_b, wid, nw);
                        }
                    }
                    const uint32_t tot_w = cc * n_kblk * 2u;
                    for (uint32_t t = wid; t < tot_w; t += nw) {
                        const uint32_t half = t & 1u;
                        const uint32_t bkt  = t >> 1;
                        const uint32_t lc   = bkt / n_kblk;
                        const uint32_t bk   = bkt - lc * n_kblk;
                        const uint32_t bp   = c0 + lc;
                        q4_pipe_prep_w_kblk_s8_tile(
                            p->ctx, p->qtype, p->inv_sh,
                            p->v_vbuf + (size_t)lc * p->pair_bytes + (size_t)half * p->tbytes,
                            p->tbytes, 1, K, k0 + bk * k_acc, k_acc,
                            p->v_wgt + (size_t)bp * wgt_pair + (size_t)bk * wgt_bb + (size_t)half * wgt_hb,
                            p->v_bias + (size_t)bp * (bias_pair >> 2) + (size_t)bk * 256u + (size_t)half * 128u,
                            p->sc_w_ddr + (size_t)bp * sc_pair + (size_t)bk * 64u + (size_t)half * 32u,
                            wid);
                    }
                    if (c0 + cc >= cur_p && p->use_act_udma && wid == 0u) {
                        (void)q4_dma_wait_all(p->dma);
                    }
                    if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
                }
            } else {
                /* Overlap act_vtcm[0] uDMA with 8T full-K rescaling weight unpack of all cur_p pairs! */
                if (p->use_act_udma && wid == 0u) {
                    (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_act[0], act_k0, (uint32_t)act_sl_b, 1);
                } else if (!p->use_act_udma) {
                    q4_t32_ws_u8_copy_act_hvx(p->v_act[0], act_k0, act_sl_b, wid, nw);
                }
                const uint32_t tot_w = cur_p * n_kblk * 2u;
                for (uint32_t t = wid; t < tot_w; t += nw) {
                    const uint32_t half = t & 1u;
                    const uint32_t bkt  = t >> 1;
                    const uint32_t bp   = bkt / n_kblk;
                    const uint32_t bk   = bkt - bp * n_kblk;
                    q4_pipe_prep_w_kblk_s8_tile(
                        p->ctx, p->qtype, p->inv_sh,
                        w_src + (size_t)bp * p->pair_bytes + (size_t)half * p->tbytes,
                        p->tbytes, w_in_vtcm, K, k0 + bk * k_acc, k_acc,
                        p->v_wgt + (size_t)bp * wgt_pair + (size_t)bk * wgt_bb + (size_t)half * wgt_hb,
                        p->v_bias + (size_t)bp * (bias_pair >> 2) + (size_t)bk * 256u + (size_t)half * 128u,
                        p->sc_w_ddr + (size_t)bp * sc_pair + (size_t)bk * 64u + (size_t)half * 32u,
                        wid);
                }
                if (p->use_act_udma && wid == 0u) {
                    (void)q4_dma_wait_all(p->dma);
                }
                if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            }

            /* Nonstop zero-bubble Full-K 64x64 W8A8 HMX streaming across ALL n_m64 slabs! */
            const uint32_t n_batches = (cur_p + p->b_out - 1u) / p->b_out;
            uint32_t step = 0u;
            uint32_t prev_mi = 0u, prev_bp0 = 0u, prev_bpc = 0u;
            for (uint32_t mi64 = 0u; mi64 < p->n_m64; ++mi64) {
                const uint32_t aslot = mi64 & 1u;
                for (uint32_t bi = 0u; bi < n_batches; ++bi, ++step) {
                    const uint32_t oslot = step & 1u;
                    const uint32_t bp0   = bi * p->b_out;
                    const uint32_t bpc   = (cur_p - bp0 > p->b_out) ? p->b_out : (cur_p - bp0);
                    int sub_rc = Q4_OK;
                    if (wid == 0u) {
                        q4_t32_ws_u8_hmx_arg_t *ha = &p->hmx_args[oslot];
                        ha->act_base        = p->v_act[aslot];
                        ha->wgt_base        = p->v_wgt + (size_t)bp0 * wgt_pair;
                        ha->bias_base       = (const uint8_t *)p->v_bias + (size_t)bp0 * bias_pair;
                        ha->out_base        = p->v_out[oslot];
                        ha->bp_cnt          = bpc;
                        ha->n_kblk          = n_kblk;
                        ha->k_acc           = k_acc;
                        ha->wgt_pair_bytes  = wgt_pair;
                        ha->bias_pair_bytes = bias_pair;
                        ha->out_pair_bytes  = out_pair;
                        ha->use_nop         = p->use_nop;
                        sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_t32_ws_u8_hmx_cb, ha);
                        if (bi == 0u && mi64 + 1u < p->n_m64 && p->use_act_udma) {
                            (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_act[aslot ^ 1u],
                                                       act_k0 + (size_t)(mi64 + 1u) * act_sl_b,
                                                       (uint32_t)act_sl_b, 1);
                        }
                    }
                    if (step > 0u) {
                        q4_t32_ws_u8_epi_batch(p, p0, prev_bp0, prev_bpc, prev_mi,
                                               k0, n_kblk, acc_flag, oslot ^ 1u, wid, nw);
                    }
                    if (bi == 0u && mi64 + 1u < p->n_m64 && !p->use_act_udma) {
                        q4_t32_ws_u8_copy_act_hvx(p->v_act[aslot ^ 1u],
                                                  act_k0 + (size_t)(mi64 + 1u) * act_sl_b,
                                                  act_sl_b, wid, nw);
                    }
                    if (wid == 0u) {
                        int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
                        if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
                        if (bi + 1u == n_batches && mi64 + 1u < p->n_m64 && p->use_act_udma) {
                            (void)q4_dma_wait_all(p->dma);
                        }
                    }
                    if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
                    if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
                    prev_mi  = mi64;
                    prev_bp0 = bp0;
                    prev_bpc = bpc;
                }
            }
            if (step > 0u) {
                q4_t32_ws_u8_epi_batch(p, p0, prev_bp0, prev_bpc, prev_mi,
                                       k0, n_kblk, acc_flag, (step - 1u) & 1u, wid, nw);
                if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            }
        }
    }
}
#else
typedef struct {
    const q4_tensor_view_t *W;
    const float            *xq_deq;
    float                  *Y;
    uint32_t                s_tok;
    uint32_t                row_start;
    uint32_t                row_count;
    uint32_t                y_stride;
} q4_t32_ws_u8_ref_job_t;

static void q4_t32_ws_u8_ref_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_t32_ws_u8_ref_job_t *j = (const q4_t32_ws_u8_ref_job_t *)arg;
    const uint32_t K = j->W->k_cols;
    float w_row[4096];
    const uint32_t rpw = (j->row_count + nw - 1u) / nw;
    const uint32_t r0  = wid * rpw;
    if (r0 >= j->row_count) return;
    const uint32_t r1  = (r0 + rpw < j->row_count) ? (r0 + rpw) : j->row_count;
    for (uint32_t r = r0; r < r1; ++r) {
        (void)q4_dequant_row_ref(j->W->qtype, j->W->layout_mode, j->W->flags & Q4_QMODE_MASK,
                                 j->W->scale_exp_bias, j->W->data, j->W->plane_off,
                                 j->row_start + r, K, w_row);
        for (uint32_t t = 0u; t < j->s_tok; ++t) {
            const float *xt = j->xq_deq + (size_t)t * K;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) acc += xt[k] * w_row[k];
            j->Y[(size_t)t * j->y_stride + r] = acc;
        }
    }
}
#endif

static int q4_linear_ws_tile32_hmx_u8s8_ex(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                           const float *X, uint32_t s_tok,
                                           uint32_t row_start, uint32_t row_count,
                                           uint32_t step_flags, float *Y, uint32_t y_stride,
                                           q4_t32_ws_u8_act_t *ws_act,
                                           int prepacked_u8, int act_already_cleaned) {
    if (!ctx || !W || !W->data || (!X && !prepacked_u8) || !Y) return 0;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) return 0;
    if (W->layout_mode != Q4_LAYOUT_HVX_TILE32) return 0;
    const uint32_t K = W->k_cols;
    if (K < 256u || K > 4096u || (K & 127u) != 0u) return 0;
    if (s_tok < 64u || s_tok > Q4_TWO_PASS_MAX_STOK) return 0;
    if (row_count < 256u || (row_start & 31u) != 0u || (row_count & 63u) != 0u ||
        row_start + row_count > W->n_rows) return 0;
    if (W->fwht_block_size != 0u && W->fwht_block_size != 64u) return 0;
    uint32_t grp_chunk = 0u;
    if (W->qtype == Q4_QT_HVX_Q8_G64)      grp_chunk = 1u;
    else if (W->qtype == Q4_QT_HVX_W4_G64) grp_chunk = 4u;
    else if (W->qtype == Q4_QT_HVX_W6_G64 || W->qtype == Q4_QT_HVX_W3_G64 ||
             W->qtype == Q4_QT_HVX_W2_G64) grp_chunk = 8u;
    else return 0;
    const uint32_t k_tile_max = (K > 2048u) ? 2048u : K;
    if (!ctx->buf_qkvz || !ctx->worker_dq) return 0;

    /* Guard against any pointer aliasing between X / Y and ctx->buf_qkvz! */
    const uintptr_t q0 = (uintptr_t)ctx->buf_qkvz;
    const uintptr_t q1 = q0 + ctx->buf_qkvz_pool_elems * sizeof(float);
    const uintptr_t y0 = (uintptr_t)Y, y1 = y0 + (size_t)s_tok * y_stride * sizeof(float);
    if (y0 < q1 && q0 < y1) return 0;
    if (!prepacked_u8) {
        const uintptr_t x0 = (uintptr_t)X, x1 = x0 + (size_t)s_tok * K * sizeof(float);
        if (x0 < q1 && q0 < x1) return 0;
    }

    const uint32_t n_m64       = (s_tok + 63u) >> 6;
    const uint32_t n_pairs     = row_count >> 6;
    const uint32_t k_acc       = ((k_tile_max & 2047u) == 0u) ? 2048u
                               : (((k_tile_max & 511u) == 0u) ? 512u
                               : (((k_tile_max & 255u) == 0u) ? 256u : 128u));
    const uint32_t n_kblk_full = K / k_acc;
    const size_t   tbytes      = q4_tile32_bytes(W->qtype, K);
    const size_t   pair_bytes  = 2u * tbytes;
    const uint32_t fw_flags    = W->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO);
    const int      reuse_act   = prepacked_u8 ? 1 :
                                 ((ws_act && ws_act->valid && ws_act->x_ptr == X &&
                                   ws_act->s_tok == s_tok && ws_act->k_cols == K &&
                                   ws_act->k_acc == k_acc &&
                                   ws_act->fwht_blk == W->fwht_block_size &&
                                   ws_act->fwht_seed == W->fwht_seed &&
                                   ws_act->fwht_flags == fw_flags) ? 1 : 0);

#ifdef __hexagon__
    (void)grp_chunk;
    if (!q4_can_tile32_slice(W->qtype, W->layout_mode, W->data, K, 0u, K)) return 0;
    if (ctx->hmx_i8_verified < 0 || !q4_session_hmx_available(ctx->sess)) return 0;
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->overlay_base || vtcm->overlay_bytes == 0u) return 0;
    q4_vtcm_preload_drain(ctx);
    const uint64_t hmx_c0 = q4_read_pcycles();

    if (ctx->hmx_i8_verified == 0) {
        float se_err = 0.0f;
        uint32_t se_fmask = 0u;
        int src = q4_pipe_i8_selftest_vtcm_ex(ctx->sess, vtcm, &se_err, &se_fmask);
        if (src == Q4_OK && se_fmask == 0u) {
            ctx->hmx_i8_verified = 1;
        } else {
            ctx->hmx_i8_verified = -1;
            return 0;
        }
    }

    q4_dma_ctx_t *dma = q4_session_dma(ctx->sess);
    const int base_is_ddr = q4_ptr_is_ddr(vtcm, W->data);
    const int want_udma   = (!ctx->dma_busy_moe && dma && dma->udma_enabled &&
                             base_is_ddr && (pair_bytes & 127u) == 0u) ? 1 : 0;
    q4_t32_ws_u8_vtcm_layout_t vlay;
    if (!q4_t32_ws_u8_plan_vtcm(&vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                                k_tile_max, n_pairs, pair_bytes, want_udma)) {
        return 0;
    }

    const size_t act_bytes = (size_t)n_m64 * 64u * K;
    const size_t sx_off    = (act_bytes + 127u) & ~(size_t)127u;
    const size_t sx_bytes  = (size_t)n_m64 * 64u * n_kblk_full * sizeof(float);
    const size_t sc_off    = (sx_off + sx_bytes + 127u) & ~(size_t)127u;
    const size_t sc_bytes  = (size_t)vlay.p_blk * (size_t)vlay.n_kblk * 64u * sizeof(float);
    if (sc_off + sc_bytes > ctx->buf_qkvz_pool_elems * sizeof(float)) return 0;

    uint8_t *dp         = (uint8_t *)ctx->buf_qkvz;
    uint8_t *act_u8_ddr = dp;
    float   *sx_ddr     = (float *)(dp + sx_off);
    float   *sc_w_ddr   = (float *)(dp + sc_off);
    const int use_act_udma = (!ctx->dma_busy_moe && dma && dma->udma_enabled &&
                              q4_ptr_is_ddr(vtcm, act_u8_ddr)) ? 1 : 0;

    if (!reuse_act) {
        q4_t32_ws_u8_act_job_t aj;
        aj.X          = X;
        aj.act_u8_ddr = act_u8_ddr;
        aj.sx_ddr     = sx_ddr;
        aj.s_tok      = s_tok;
        aj.n_m64      = n_m64;
        aj.k_cols     = K;
        aj.k_acc      = vlay.k_acc;
        aj.fwht_flags = fw_flags;
        aj.fwht_seed  = W->fwht_seed;
        aj.fwht_blk   = W->fwht_block_size;
        aj.worker_dq  = ctx->worker_dq;
        if (q4_session_n_workers(ctx->sess) > 1u && n_m64 > 1u) {
            q4_pool_dispatch(ctx->sess, q4_t32_ws_u8_act_worker, &aj);
        } else {
            q4_t32_ws_u8_act_worker(&aj, 0u, 1u);
        }
        if (use_act_udma) {
            q4_dcache_clean(act_u8_ddr, act_bytes);
        }
    } else if (prepacked_u8 && use_act_udma && !act_already_cleaned) {
        q4_dcache_clean(act_u8_ddr, act_bytes);
    }

    q4_t32_ws_u8_pipe_t pipe;
    memset(&pipe, 0, sizeof(pipe));
    pipe.ctx          = ctx;
    pipe.dma          = dma;
    pipe.src_base     = W->data + (size_t)(row_start >> 5) * tbytes;
    pipe.act_u8_ddr   = act_u8_ddr;
    pipe.sx_ddr       = sx_ddr;
    pipe.sc_w_ddr     = sc_w_ddr;
    pipe.Y            = Y;
    pipe.v_act[0]     = vtcm->overlay_base + vlay.off_act[0];
    pipe.v_act[1]     = vtcm->overlay_base + vlay.off_act[1];
    pipe.v_out[0]     = vtcm->overlay_base + vlay.off_out[0];
    pipe.v_out[1]     = vtcm->overlay_base + vlay.off_out[1];
    pipe.v_bias       = (uint32_t *)(vtcm->overlay_base + vlay.off_bias);
    pipe.v_wgt        = vtcm->overlay_base + vlay.off_wgt;
    pipe.v_vbuf       = vlay.use_udma ? (vtcm->overlay_base + vlay.off_vbuf) : NULL;
    pipe.tbytes       = tbytes;
    pipe.pair_bytes   = pair_bytes;
    pipe.k_cols       = K;
    pipe.k_acc        = vlay.k_acc;
    pipe.s_tok        = s_tok;
    pipe.n_m64        = n_m64;
    pipe.n_pairs      = n_pairs;
    pipe.p_blk        = vlay.p_blk;
    pipe.b_out        = vlay.b_out;
    pipe.vbuf_p       = vlay.vbuf_p;
    pipe.y_stride     = y_stride;
    pipe.qtype        = W->qtype;
    pipe.inv_sh       = q4_exp2_neg(W->scale_exp_bias);
    pipe.use_wgt_udma = vlay.use_udma;
    pipe.use_act_udma = use_act_udma;
    pipe.src_in_vtcm  = (!base_is_ddr) ? 1 : 0;
    pipe.use_nop      = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    pipe.hmx_err      = Q4_OK;
    q4_submk_barrier_init(&pipe.bar);
    if (q4_session_n_workers(ctx->sess) > 1u) {
        q4_pool_dispatch(ctx->sess, q4_t32_ws_u8_pipe_worker, &pipe);
    } else {
        q4_t32_ws_u8_pipe_worker(&pipe, 0u, 1u);
    }
    if (pipe.use_wgt_udma || pipe.use_act_udma) {
        (void)q4_dma_wait_all(dma);
    }
    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
    if (pipe.hmx_err != Q4_OK) {
        if (ws_act) ws_act->valid = 0u;
        return 0;
    }
#else
    (void)grp_chunk;
    (void)act_already_cleaned;
    q4_t32_ws_u8_vtcm_layout_t vlay;
    if (!q4_t32_ws_u8_plan_vtcm(&vlay, (uintptr_t)0x00018000u, 8096u * 1024u,
                                k_tile_max, n_pairs, pair_bytes, 1)) {
        return 0;
    }
    const size_t act_bytes = (size_t)n_m64 * 64u * K;
    const size_t sx_off    = (act_bytes + 127u) & ~(size_t)127u;
    const size_t sx_bytes  = (size_t)n_m64 * 64u * n_kblk_full * sizeof(float);
    const size_t sc_off    = (sx_off + sx_bytes + 127u) & ~(size_t)127u;
    const size_t sc_bytes  = (size_t)vlay.p_blk * (size_t)vlay.n_kblk * 64u * sizeof(float);
    if (sc_off + sc_bytes > ctx->buf_qkvz_pool_elems * sizeof(float)) return 0;

    uint8_t *dp         = (uint8_t *)ctx->buf_qkvz;
    uint8_t *act_u8_ddr = dp;
    float   *sx_ddr     = (float *)(dp + sx_off);
    if (!reuse_act) {
        float row_tmp[4096];
        for (uint32_t t = 0u; t < s_tok; ++t) {
            memcpy(row_tmp, X + (size_t)t * K, (size_t)K * sizeof(float));
            if (W->fwht_block_size == 64u) {
                (void)q4_fwht_apply_ref(row_tmp, K, 64u, fw_flags, W->fwht_seed);
            }
            uint8_t *dst_u  = act_u8_ddr + (size_t)t * K;
            float   *dst_sx = sx_ddr + (size_t)t * n_kblk_full;
            for (uint32_t bk = 0u; bk < n_kblk_full; ++bk) {
                const float *xg = row_tmp + (size_t)bk * k_acc;
                float amax = 0.0f;
                for (uint32_t i = 0u; i < k_acc; ++i) {
                    float a = fabsf(xg[i]);
                    if (a > amax) amax = a;
                }
                const float sx  = amax * (1.0f / 127.0f);
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                dst_sx[bk] = sx;
                for (uint32_t i = 0u; i < k_acc; ++i) {
                    int q = (int)lrintf(xg[i] * inv);
                    if (q < -127) q = -127;
                    if (q >  127) q =  127;
                    dst_u[(size_t)bk * k_acc + i] = (uint8_t)(q + 128);
                }
            }
        }
    }
    float *xq_deq = (float *)malloc((size_t)s_tok * K * sizeof(float));
    if (!xq_deq) return 0;
    for (uint32_t t = 0u; t < s_tok; ++t) {
        const uint8_t *su  = act_u8_ddr + (size_t)t * K;
        const float   *ssx = sx_ddr + (size_t)t * n_kblk_full;
        float         *dx  = xq_deq + (size_t)t * K;
        for (uint32_t bk = 0u; bk < n_kblk_full; ++bk) {
            const float sx = ssx[bk];
            for (uint32_t i = 0u; i < k_acc; ++i) {
                dx[(size_t)bk * k_acc + i] = (float)((int)su[(size_t)bk * k_acc + i] - 128) * sx;
            }
        }
    }
    q4_t32_ws_u8_ref_job_t rj = { W, xq_deq, Y, s_tok, row_start, row_count, y_stride };
    if (q4_session_n_workers(ctx->sess) > 1u) {
        q4_pool_dispatch(ctx->sess, q4_t32_ws_u8_ref_worker, &rj);
    } else {
        q4_t32_ws_u8_ref_worker(&rj, 0u, 1u);
    }
    free(xq_deq);
#endif

    if (ws_act && !reuse_act) {
        ws_act->x_ptr      = X;
        ws_act->s_tok      = s_tok;
        ws_act->k_cols     = K;
        ws_act->k_acc      = k_acc;
        ws_act->fwht_flags = fw_flags;
        ws_act->fwht_seed  = W->fwht_seed;
        ws_act->fwht_blk   = W->fwht_block_size;
        ws_act->valid      = 1u;
    }
    return 1;
}

static int q4_linear_ws_tile32_hmx_u8s8(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                        const float *X, uint32_t s_tok,
                                        uint32_t row_start, uint32_t row_count,
                                        uint32_t step_flags, float *Y, uint32_t y_stride,
                                        q4_t32_ws_u8_act_t *ws_act) {
    return q4_linear_ws_tile32_hmx_u8s8_ex(ctx, W, X, s_tok, row_start, row_count,
                                           step_flags, Y, y_stride, ws_act, 0, 0);
}

int q4_linear_ws_tile32_prepacked_u8(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                     uint32_t s_tok, uint32_t row_start, uint32_t row_count,
                                     uint32_t step_flags, float *Y, uint32_t y_stride,
                                     int act_already_cleaned) {
    return q4_linear_ws_tile32_hmx_u8s8_ex(ctx, W, NULL, s_tok, row_start, row_count,
                                           step_flags, Y, y_stride, NULL, 1, act_already_cleaned);
}

#ifdef __hexagon__
/* ============================================================================
 * Wave 3A (R1 + P1): Weight-Stationary Scaled-FP16 Deep-HMX for P12_BF16 / BF16
 *   - 1x P12/BF16 weight unpack + croton pack per row-band across ALL s_tok <= 2048!
 *   - Router (256x2048): 100% resident in 1.00 MiB VTCM; fuses epilogue + 8T HVX
 *     softmax + Top-K in L1D with ZERO r_logits DDR traffic!
 *   - General WS (PLE_KEY 8192x2048 + PLE_VALUE 2048x2048): 512-row WS bands +
 *     optional shared pre-packed FP16 activation cache in ctx->buf_qkvz!
 * ============================================================================ */
typedef struct {
    const uint8_t  *act_base;
    const uint8_t  *wgt_base;
    const uint8_t  *wgt_hi_base;
    uint8_t        *out_base;
    const uint32_t *bias_id;
    uint32_t        n_pairs;
    uint32_t        p_wgt0;
    uint32_t        n_m;
    uint32_t        k_tile;
    size_t          act_m_bytes;
    size_t          wgt_pair_bytes;
    size_t          wgt_half_bytes;
    size_t          out_pair_bytes;
    int             use_nop;
} q4_p12_ws_hmx_arg_t;

/* Wave 3D (W3D-3): Batched grid_hf HMX callback (1-2 calls vs 20,480 individual 32xK calls!).
 * Output layout: [mi][bp][2] crotons (rs = n_pairs*2, cs = 1 -> exact 4096 B contiguous pair!). */
static void q4_p12_ws_hmx_cb(void *arg) {
    const q4_p12_ws_hmx_arg_t *ha = (const q4_p12_ws_hmx_arg_t *)arg;
    const uint32_t nd  = ha->k_tile >> 5;
    if (nd <= 32u || nd == 64u) {
        const uint32_t rs  = ha->n_pairs * 2u;
        const uint32_t p0  = (ha->n_pairs < ha->p_wgt0) ? ha->n_pairs : ha->p_wgt0;
        const uint32_t nc0 = p0 * 2u;
        const uint32_t op  = (rs & 0xFFu) | (1u << 8) | ((uint32_t)(ha->use_nop & 1) << 16);
        if (nc0 > 0u) {
            const uint32_t dp0 = (ha->n_m & 0xFFu) | ((nc0 & 0xFFu) << 8) | ((nd & 0xFFu) << 16);
            q4_hmx_gemm_grid_hf_v81(ha->act_base, ha->wgt_base, ha->out_base,
                                    ha->bias_id, dp0, op);
        }
        if (ha->n_pairs > p0) {
            const uint32_t nc1 = (ha->n_pairs - p0) * 2u;
            const uint32_t dp1 = (ha->n_m & 0xFFu) | ((nc1 & 0xFFu) << 8) | ((nd & 0xFFu) << 16);
            q4_hmx_gemm_grid_hf_v81(ha->act_base, ha->wgt_hi_base,
                                    ha->out_base + (size_t)nc0 * 2048u,
                                    ha->bias_id, dp1, op);
        }
        return;
    }
    const size_t om_b = (size_t)ha->n_pairs * 4096u;
    for (uint32_t mi = 0u; mi < ha->n_m; ++mi) {
        const uint8_t *act_m = ha->act_base + (size_t)mi * ha->act_m_bytes;
        uint8_t       *out_m = ha->out_base + (size_t)mi * om_b;
        for (uint32_t bp = 0u; bp < ha->n_pairs; ++bp) {
            const uint8_t *wp = (bp < ha->p_wgt0)
                              ? (ha->wgt_base    + (size_t)bp * ha->wgt_pair_bytes)
                              : (ha->wgt_hi_base + (size_t)(bp - ha->p_wgt0) * ha->wgt_pair_bytes);
            uint8_t *op_bp = out_m + (size_t)bp * 4096u;
            if (ha->use_nop) {
                q4_hmx_gemm_32xK_hf_nop_v81(act_m, wp,                      op_bp,         ha->bias_id, ha->k_tile);
                q4_hmx_gemm_32xK_hf_nop_v81(act_m, wp + ha->wgt_half_bytes, op_bp + 2048u, ha->bias_id, ha->k_tile);
            } else {
                q4_hmx_gemm_32xK_hf_v81(act_m, wp,                      op_bp,         ha->bias_id, ha->k_tile);
                q4_hmx_gemm_32xK_hf_v81(act_m, wp + ha->wgt_half_bytes, op_bp + 2048u, ha->bias_id, ha->k_tile);
            }
        }
    }
}

typedef struct {
    int             is_p12;
    const uint8_t  *bf16_base;
    const uint8_t  *p12_vlut;
    const uint8_t  *p12_sm;
    const uint8_t  *p12_ex;
    const uint32_t *p12_rp;
    const uint32_t *p12_ec;
    const float    *p12_ev;
    uint32_t        k_cols;
    uint32_t        k0;
    uint32_t        k_tile;
    float           inv_sh;
} q4_p12_wsrc_t;

static inline void q4_p12_ws_prep_pair(q4_engine_ctx_t *ctx, const q4_p12_wsrc_t *ws,
                                       uint32_t g_row0, uint16_t *v_tmp_w,
                                       uint8_t *v_wgt_bp, float *sw_bp,
                                       uint32_t wid, uint32_t nw,
                                       q4_submk_barrier_t *bar, uint32_t n_other,
                                       uint32_t *seq_io) {
    const uint32_t K    = ws->k_cols;
    const uint32_t k0   = ws->k0;
    const uint32_t kt   = ws->k_tile;
    const uint32_t kend = k0 + kt;
    uint16_t *bf_tmp    = (uint16_t *)(ctx->worker_dq + (size_t)wid * 12288u);

    for (uint32_t n = wid; n < 64u; n += nw) {
        const uint32_t row = g_row0 + n;
        uint16_t *dst_f16  = v_tmp_w + (size_t)n * kt;
        if (ws->is_p12) {
            const uint8_t *sm_r = ws->p12_sm + (size_t)row * K + k0;
            const uint8_t *ex_r = ws->p12_ex + (size_t)row * (K >> 1) + (k0 >> 1);
            q4_hvx_p12_to_bf16_v81(bf_tmp, sm_r, ex_r, ws->p12_vlut, kt);
            const uint32_t ks = ws->p12_rp[row];
            const uint32_t ke = ws->p12_rp[row + 1u];
            for (uint32_t k = ks; k < ke; ++k) {
                const uint32_t c = ws->p12_ec[k];
                if (c >= k0 && c < kend) {
                    bf_tmp[c - k0] = q4_f32_to_bf16_bits(ws->p12_ev[k]);
                }
            }
            sw_bp[n] = q4_hvx_bf16_row_to_f16_scaled_v81(bf_tmp, dst_f16, kt) * ws->inv_sh;
        } else {
            const uint16_t *w_row = (const uint16_t *)ws->bf16_base + (size_t)row * K + k0;
            sw_bp[n] = q4_hvx_bf16_row_to_f16_scaled_v81(w_row, dst_f16, kt) * ws->inv_sh;
        }
    }
    if (n_other > 0u && q4_submk_barrier(bar, wid, n_other, seq_io) != Q4_OK) return;

    const uint32_t n_tasks        = (kt >> 6) * 2u;
    const size_t   wgt_half_bytes = (size_t)kt * 64u;
    const uint32_t row_stride_b   = kt * 2u;
    void *kt_tmp                  = (void *)(ctx->worker_dq + (size_t)wid * 12288u);
    for (uint32_t task = wid; task < n_tasks; task += nw) {
        const uint32_t half   = task & 1u;
        const uint32_t kc_idx = task >> 1;
        const uint16_t *src32 = v_tmp_w + (size_t)half * 32u * kt + (size_t)kc_idx * 64u;
        uint8_t *dst_c0       = v_wgt_bp + (size_t)half * wgt_half_bytes + (size_t)(kc_idx * 2u) * 2048u;
        q4_hvx_pack_kt_32x64_crot_v81(src32, row_stride_b, dst_c0, dst_c0 + 2048u, kt_tmp);
    }
    if (n_other > 0u && q4_submk_barrier(bar, wid, n_other, seq_io) != Q4_OK) return;
}

/* Wave 3C (R3 + P3): 1-barrier per-half parallel P12/BF16 weight unpack + croton pack.
 * Each worker owns one private 32*kt*2 B idle VTCM slot, collapsing 2*cur_p barriers -> 1! */
static inline void q4_p12_ws_prep_band(q4_engine_ctx_t *ctx, const q4_p12_wsrc_t *ws,
                                       uint32_t g_row0, uint32_t cur_p, uint32_t p_wgt0,
                                       uint8_t *v_wgt, uint8_t *v_wgt_hi, float *sw_band,
                                       uint16_t *const *tmp_slots, uint32_t n_slots,
                                       uint16_t *v_tmp_w_fb, int do_end_bar,
                                       uint32_t wid, uint32_t nw,
                                       q4_submk_barrier_t *bar, uint32_t n_other,
                                       uint32_t *seq_io) {
    const uint32_t K    = ws->k_cols;
    const uint32_t k0   = ws->k0;
    const uint32_t kt   = ws->k_tile;
    const size_t wgt_pb = (size_t)kt * 128u;
    const size_t wgt_hb = (size_t)kt * 64u;
    if (nw <= n_slots) {
        const uint32_t kend         = k0 + kt;
        const uint32_t n_halves     = cur_p * 2u;
        const uint32_t n_k64        = kt >> 6;
        const uint32_t row_stride_b = kt * 2u;
        uint16_t *my_tmp            = tmp_slots[wid];
        uint16_t *bf_tmp            = (uint16_t *)(ctx->worker_dq + (size_t)wid * 12288u);
        void     *kt_tmp            = (void *)bf_tmp;
        for (uint32_t h = wid; h < n_halves; h += nw) {
            const uint32_t bp   = h >> 1;
            const uint32_t half = h & 1u;
            const uint32_t r0   = g_row0 + h * 32u;
            float *sw_h         = sw_band + (size_t)h * 32u;
            for (uint32_t r = 0u; r < 32u; ++r) {
                const uint32_t row = r0 + r;
                uint16_t *dst_f16  = my_tmp + (size_t)r * kt;
                if (ws->is_p12) {
                    const uint8_t *sm_r = ws->p12_sm + (size_t)row * K + k0;
                    const uint8_t *ex_r = ws->p12_ex + (size_t)row * (K >> 1) + (k0 >> 1);
                    q4_hvx_p12_to_bf16_v81(bf_tmp, sm_r, ex_r, ws->p12_vlut, kt);
                    const uint32_t ks = ws->p12_rp[row];
                    const uint32_t ke = ws->p12_rp[row + 1u];
                    for (uint32_t k = ks; k < ke; ++k) {
                        const uint32_t c = ws->p12_ec[k];
                        if (c >= k0 && c < kend) {
                            bf_tmp[c - k0] = q4_f32_to_bf16_bits(ws->p12_ev[k]);
                        }
                    }
                    sw_h[r] = q4_hvx_bf16_row_to_f16_scaled_v81(bf_tmp, dst_f16, kt) * ws->inv_sh;
                } else {
                    const uint16_t *w_row = (const uint16_t *)ws->bf16_base + (size_t)row * K + k0;
                    sw_h[r] = q4_hvx_bf16_row_to_f16_scaled_v81(w_row, dst_f16, kt) * ws->inv_sh;
                }
            }
            uint8_t *dst_base = (bp < p_wgt0)
                              ? (v_wgt    + (size_t)bp * wgt_pb + (size_t)half * wgt_hb)
                              : (v_wgt_hi + (size_t)(bp - p_wgt0) * wgt_pb + (size_t)half * wgt_hb);
            for (uint32_t kc_idx = 0u; kc_idx < n_k64; ++kc_idx) {
                const uint16_t *src32 = my_tmp + (size_t)kc_idx * 64u;
                uint8_t *dst_c0       = dst_base + (size_t)(kc_idx * 2u) * 2048u;
                q4_hvx_pack_kt_32x64_crot_v81(src32, row_stride_b, dst_c0, dst_c0 + 2048u, kt_tmp);
            }
        }
        if (do_end_bar && n_other > 0u && q4_submk_barrier(bar, wid, n_other, seq_io) != Q4_OK) return;
        return;
    }
    for (uint32_t bp = 0u; bp < cur_p; ++bp) {
        uint8_t *dst_bp = (bp < p_wgt0)
                        ? (v_wgt    + (size_t)bp * wgt_pb)
                        : (v_wgt_hi + (size_t)(bp - p_wgt0) * wgt_pb);
        q4_p12_ws_prep_pair(ctx, ws, g_row0 + bp * 64u, v_tmp_w_fb,
                            dst_bp, sw_band + (size_t)bp * 64u,
                            wid, nw, bar, n_other, seq_io);
    }
}

static inline void q4_p12_ws_pack_act_slab(q4_engine_ctx_t *ctx, const float *X,
                                           uint32_t m0, uint32_t cur_k, uint32_t K,
                                           uint32_t k0, uint32_t kt,
                                           uint8_t *act_dst, float *sx_dst,
                                           uint32_t wid, uint32_t nw) {
    const uint32_t n_m     = (cur_k + 31u) >> 5;
    const uint32_t tot_rp  = n_m * 16u;
    const size_t   act_mb  = (size_t)kt * 64u;
    float    *l1_row       = ctx->worker_dq + (size_t)wid * 12288u;
    uint16_t *l1_u16       = (uint16_t *)(l1_row + kt);
    int zero_ready         = 0;

    for (uint32_t rp = wid; rp < tot_rp; rp += nw) {
        const uint32_t mi    = rp >> 4;
        const uint32_t lpair = rp & 15u;
        const uint32_t lt0   = mi * 32u + lpair * 2u;
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t lt = lt0 + s;
            uint16_t *u16_s   = l1_u16 + (size_t)s * kt;
            if (lt < cur_k) {
                const float *src = X + (size_t)(m0 + lt) * K + k0;
                if (((uintptr_t)src & 127u) != 0u) {
                    memcpy(l1_row, src, (size_t)kt * sizeof(float));
                    src = l1_row;
                    zero_ready = 0;
                }
                sx_dst[m0 + lt] = q4_hvx_f32_row_to_f16_scaled_v81(src, u16_s, kt);
            } else {
                if (!zero_ready) {
                    memset(l1_row, 0, (size_t)kt * sizeof(float));
                    zero_ready = 1;
                }
                (void)q4_hvx_f32_row_to_f16_scaled_v81(l1_row, u16_s, kt);
            }
        }
        q4_hmx_pack_row_32xK_hf_pairs_v81(l1_u16,
                                          act_dst + (size_t)mi * act_mb + (size_t)lpair * 128u,
                                          kt, 1u);
    }
}

typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t   *ctx;
    q4_p12_wsrc_t      wsrc;
    const float       *X;
    uint8_t           *v_wgt;
    uint8_t           *v_wgt_hi;
    uint8_t           *v_act[2];
    uint8_t           *v_out[2];
    uint16_t          *v_tmp_w;
    const uint32_t    *bias_id;
    float             *sw_ddr;
    float             *sx_ddr;
    uint16_t          *router_idx_out;
    float             *router_w_out;
    uint32_t           s_tok;
    uint32_t           n_exp;
    uint32_t           n_pairs;
    uint32_t           p_wgt0;
    uint32_t           m_sl;
    uint32_t           slab_tok;
    uint32_t           n_slabs;
    uint32_t           top_k;
    uint32_t           k_train;
    uint32_t           k_sel;
    int                use_eq4_cal;
    float              r_scale;
    int                use_nop;
    int                hmx_err;
    q4_p12_ws_hmx_arg_t hmx_args[2];
    q4_submk_barrier_t bar;
} q4_router_ws_p12_pipe_t;

/* Wave 3C (R3): Zero-barrier L1D-hot router epilogue (0 out_f16 DDR bounce!). */
static inline void q4_router_ws_epi_slab(q4_router_ws_p12_pipe_t *p, uint32_t sl, uint32_t oslot,
                                         uint32_t wid, uint32_t nw) {
    const uint32_t m0     = sl * p->slab_tok;
    const uint32_t cur_k  = (p->s_tok - m0 > p->slab_tok) ? p->slab_tok : (p->s_tok - m0);
    const uint32_t n_m    = (cur_k + 31u) >> 5;
    const size_t   om_b   = (size_t)p->n_pairs * 4096u;
    float         *wbase  = p->ctx->worker_dq + (size_t)wid * 12288u;
    uint16_t      *l1_out = (uint16_t *)wbase;     /* <= 32 KiB [n_pairs<=8][32][64] */
    float         *l_row  = wbase + 8192u;         /* 2 KiB [512] */
    float         *p_row  = l_row + 512u;          /* 2 KiB [512] */

    for (uint32_t mi = wid; mi < n_m; mi += nw) {
        for (uint32_t bp = 0u; bp < p->n_pairs; ++bp) {
            const uint8_t *oc = p->v_out[oslot] + (size_t)mi * om_b + (size_t)bp * 4096u;
            q4_hmx_unpack_out_32x64_hf_v81(oc, l1_out + (size_t)bp * 2048u, 64u);
        }
        const uint32_t lt0 = mi * 32u;
        const uint32_t mb  = (cur_k - lt0 > 32u) ? 32u : (cur_k - lt0);
        for (uint32_t r = 0u; r < mb; ++r) {
            const uint32_t t   = m0 + lt0 + r;
            const float    sxt = p->sx_ddr[t];
            for (uint32_t bp = 0u; bp < p->n_pairs; ++bp) {
                const uint16_t *src_h = l1_out + ((size_t)bp * 32u + r) * 64u;
                q4_hvx_f16_unscale_64_v81(l_row + (size_t)bp * 64u, src_h,
                                          p->sw_ddr + (size_t)bp * 64u, sxt, 0u);
            }
            if (p->n_exp == 256u && p->k_sel <= Q4_MOE_MAX_TOP_K) {
                q4_moe_router_topk_from_logits_256_hvx(l_row, p->top_k, p->k_train, p->k_sel,
                                                       p->use_eq4_cal, p->r_scale,
                                                       p->router_idx_out + (size_t)t * p->top_k,
                                                       p->router_w_out   + (size_t)t * p->top_k);
            } else {
                q4_hvx_softmax_f32_v81(l_row, p_row, p->n_exp);
                q4_moe_router_topk_from_probs(p_row, p->n_exp, p->top_k, p->k_train, p->k_sel,
                                              p->use_eq4_cal, p->r_scale,
                                              p->router_idx_out + (size_t)t * p->top_k,
                                              p->router_w_out   + (size_t)t * p->top_k);
            }
        }
    }
}

static void q4_router_ws_p12_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_router_ws_p12_pipe_t *p = (q4_router_ws_p12_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t kt      = p->wsrc.k_tile;
    const size_t   wgt_pb  = (size_t)kt * 128u;
    const size_t   wgt_hb  = (size_t)kt * 64u;
    const size_t   act_mb  = (size_t)kt * 64u;
    uint32_t seq = 0u;

    /* 1x unpack ALL router pairs into VTCM v_wgt with 1 single barrier via idle v_act[0..1]! */
    {
        uint16_t *tmp_slots[8];
        uint32_t n_slots = 0u;
        tmp_slots[n_slots++] = p->v_tmp_w;
        tmp_slots[n_slots++] = p->v_tmp_w + (size_t)32u * kt;
        for (uint32_t s = 0u; s < p->m_sl && n_slots < 8u; ++s) {
            tmp_slots[n_slots++] = (uint16_t *)(p->v_act[0] + (size_t)s * act_mb);
        }
        for (uint32_t s = 0u; s < p->m_sl && n_slots < 8u; ++s) {
            tmp_slots[n_slots++] = (uint16_t *)(p->v_act[1] + (size_t)s * act_mb);
        }
        q4_p12_ws_prep_band(p->ctx, &p->wsrc, 0u, p->n_pairs, p->p_wgt0,
                            p->v_wgt, p->v_wgt_hi, p->sw_ddr,
                            tmp_slots, n_slots, p->v_tmp_w, 1,
                            wid, nw, &p->bar, n_other, &seq);
    }

    /* Prime slab 0 into v_act[0] */
    {
        const uint32_t cur_k0 = (p->s_tok > p->slab_tok) ? p->slab_tok : p->s_tok;
        q4_p12_ws_pack_act_slab(p->ctx, p->X, 0u, cur_k0, p->wsrc.k_cols, 0u, kt,
                                p->v_act[0], p->sx_ddr, wid, nw);
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
    }

    for (uint32_t sl = 0u; sl < p->n_slabs; ++sl) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
        const uint32_t cur   = sl & 1u;
        const uint32_t nxt   = cur ^ 1u;
        const uint32_t m0    = sl * p->slab_tok;
        const uint32_t cur_k = (p->s_tok - m0 > p->slab_tok) ? p->slab_tok : (p->s_tok - m0);
        const uint32_t n_m   = (cur_k + 31u) >> 5;
        int sub_rc = Q4_OK;

        if (wid == 0u) {
            q4_p12_ws_hmx_arg_t *ha = &p->hmx_args[cur];
            ha->act_base       = p->v_act[cur];
            ha->wgt_base       = p->v_wgt;
            ha->wgt_hi_base    = p->v_wgt_hi;
            ha->out_base       = p->v_out[cur];
            ha->bias_id        = p->bias_id;
            ha->n_pairs        = p->n_pairs;
            ha->p_wgt0         = p->p_wgt0;
            ha->n_m            = n_m;
            ha->k_tile         = kt;
            ha->act_m_bytes    = act_mb;
            ha->wgt_pair_bytes = wgt_pb;
            ha->wgt_half_bytes = wgt_hb;
            ha->out_pair_bytes = (size_t)n_m * 4096u;
            ha->use_nop        = p->use_nop;
            sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_p12_ws_hmx_cb, ha);
        }
        if (sl > 0u) {
            q4_router_ws_epi_slab(p, sl - 1u, nxt, wid, nw);
        }
        if (sl + 1u < p->n_slabs) {
            const uint32_t nm0 = (sl + 1u) * p->slab_tok;
            const uint32_t nk  = (p->s_tok - nm0 > p->slab_tok) ? p->slab_tok : (p->s_tok - nm0);
            q4_p12_ws_pack_act_slab(p->ctx, p->X, nm0, nk, p->wsrc.k_cols, 0u, kt,
                                    p->v_act[nxt], p->sx_ddr, wid, nw);
        }
        if (wid == 0u) {
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
            if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
        }
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
    }

    q4_router_ws_epi_slab(p, p->n_slabs - 1u, (p->n_slabs - 1u) & 1u, wid, nw);
}

int q4_moe_router_ws_p12_hmx(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_router,
                             const float *x_in, uint32_t s_tok,
                             uint32_t top_k, uint32_t k_train, uint32_t k_sel,
                             int use_eq4_cal, float r_scale, uint32_t step_flags,
                             uint16_t *router_idx_out, float *router_w_out) {
    if (!ctx || !w_router || !w_router->data || !x_in || !router_idx_out || !router_w_out) return 0;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) return 0;
    if (ctx->dma_busy_moe || !q4_session_hmx_available(ctx->sess)) return 0;
    if (s_tok <= 64u || s_tok > Q4_TWO_PASS_MAX_STOK) return 0;
    const uint32_t n_exp = w_router->n_rows;
    const uint32_t K     = w_router->k_cols;
    if (n_exp < 64u || n_exp > Q4_NUM_EXPERTS || (n_exp & 63u) != 0u) return 0;
    if (K < 64u || K > 2048u || (K & 63u) != 0u || w_router->fwht_block_size != 0u) return 0;
    if (((uintptr_t)w_router->data & 127u) != 0u) return 0;
    const int is_bf16 = (w_router->qtype == Q4_QT_BF16 && w_router->layout_mode == Q4_LAYOUT_ROW_MAJOR) ? 1 : 0;
    const int is_p12  = (w_router->qtype == Q4_QT_HVX_P12_BF16 && w_router->layout_mode == Q4_LAYOUT_HVX_P12) ? 1 : 0;
    if (!is_bf16 && !is_p12) return 0;

    q4_p12_mat_hdr_t ph;
    memset(&ph, 0, sizeof(ph));
    if (is_p12) {
        if ((K & 255u) != 0u) return 0;
        memcpy(&ph, w_router->data, sizeof(ph));
        if (ph.magic != Q4_P12_MAT_MAGIC || (ph.flags & Q4_P12_FLAG_EX_SPLIT256) == 0u ||
            ph.n_rows < n_exp || ph.k_cols != K) {
            return 0;
        }
    }
    if (!ctx->worker_dq || !ctx->buf_qkvz) return 0;

    const uint32_t n_pairs = n_exp >> 6;
    if (n_pairs > 8u) return 0;
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->overlay_base || vtcm->overlay_bytes == 0u || !vtcm->hmx_bias_id) return 0;
    q4_p12_ws_hf_vtcm_layout_t vlay;
    if (!q4_p12_ws_hf_plan_vtcm(&vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                                K, n_pairs, n_pairs, 16u) || vlay.p_blk < n_pairs) {
        return 0;
    }

    const size_t sw_b   = ((size_t)n_exp * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t sx_b   = ((size_t)s_tok * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t scr_b  = sw_b + sx_b;
    if (scr_b > ctx->buf_qkvz_pool_elems * sizeof(float)) return 0;

    /* Guard against any pointer aliasing with ctx->buf_qkvz scratch (<= 10 KiB). */
    const uintptr_t q0 = (uintptr_t)ctx->buf_qkvz, q1 = q0 + scr_b;
    const uintptr_t x0 = (uintptr_t)x_in, x1 = x0 + (size_t)s_tok * K * sizeof(float);
    const uintptr_t i0 = (uintptr_t)router_idx_out, i1 = i0 + (size_t)s_tok * top_k * sizeof(uint16_t);
    const uintptr_t w0 = (uintptr_t)router_w_out,   w1 = w0 + (size_t)s_tok * top_k * sizeof(float);
    if ((x0 < q1 && q0 < x1) || (i0 < q1 && q0 < i1) || (w0 < q1 && q0 < w1)) return 0;

    q4_vtcm_preload_drain(ctx);
    const uint64_t hmx_c0 = q4_read_pcycles();

    uint8_t *dp = (uint8_t *)ctx->buf_qkvz;
    q4_router_ws_p12_pipe_t pipe;
    memset(&pipe, 0, sizeof(pipe));
    pipe.ctx            = ctx;
    pipe.wsrc.is_p12    = is_p12;
    pipe.wsrc.bf16_base = w_router->data;
    if (is_p12) {
        pipe.wsrc.p12_vlut = w_router->data + 128u;
        pipe.wsrc.p12_sm   = w_router->data + ph.sm_off;
        pipe.wsrc.p12_ex   = w_router->data + ph.ex_off;
        pipe.wsrc.p12_rp   = (const uint32_t *)(w_router->data + ph.rowptr_off);
        pipe.wsrc.p12_ec   = (const uint32_t *)(w_router->data + ph.ecol_off);
        pipe.wsrc.p12_ev   = (const float    *)(w_router->data + ph.ev_off);
    }
    pipe.wsrc.k_cols    = K;
    pipe.wsrc.k0        = 0u;
    pipe.wsrc.k_tile    = K;
    pipe.wsrc.inv_sh    = q4_exp2_neg(w_router->scale_exp_bias);
    pipe.X              = x_in;
    pipe.v_wgt          = vtcm->overlay_base + vlay.off_wgt;
    pipe.v_wgt_hi       = (vlay.p_wgt0 < vlay.p_blk) ? (vtcm->overlay_base + vlay.off_wgt_hi) : NULL;
    pipe.v_act[0]       = vtcm->overlay_base + vlay.off_act[0];
    pipe.v_act[1]       = vtcm->overlay_base + vlay.off_act[1];
    pipe.v_out[0]       = vtcm->overlay_base + vlay.off_out[0];
    pipe.v_out[1]       = vtcm->overlay_base + vlay.off_out[1];
    pipe.v_tmp_w        = (uint16_t *)(vtcm->overlay_base + vlay.off_tmp_w);
    pipe.bias_id        = vtcm->hmx_bias_id;
    pipe.sw_ddr         = (float    *)(dp);
    pipe.sx_ddr         = (float    *)(dp + sw_b);
    pipe.router_idx_out = router_idx_out;
    pipe.router_w_out   = router_w_out;
    pipe.s_tok          = s_tok;
    pipe.n_exp          = n_exp;
    pipe.n_pairs        = n_pairs;
    pipe.p_wgt0         = vlay.p_wgt0;
    pipe.m_sl           = vlay.m_sl;
    pipe.slab_tok       = vlay.m_sl * 32u;
    pipe.n_slabs        = (s_tok + pipe.slab_tok - 1u) / pipe.slab_tok;
    pipe.top_k          = top_k;
    pipe.k_train        = k_train;
    pipe.k_sel          = k_sel;
    pipe.use_eq4_cal    = use_eq4_cal;
    pipe.r_scale        = r_scale;
    pipe.use_nop        = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    pipe.hmx_err        = Q4_OK;
    q4_submk_barrier_init(&pipe.bar);

    if (q4_session_n_workers(ctx->sess) > 1u) {
        q4_pool_dispatch(ctx->sess, q4_router_ws_p12_worker, &pipe);
    } else {
        q4_router_ws_p12_worker(&pipe, 0u, 1u);
    }
    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
    return (pipe.hmx_err == Q4_OK) ? 1 : 0;
}

typedef struct {
    q4_engine_ctx_t *ctx;
    const float     *X;
    uint8_t         *act_crot_ddr;
    float           *sx_ddr;
    uint32_t         s_tok;
    uint32_t         n_m32;
    uint32_t         k_cols;
} q4_p12_ws_act_job_t;

static void q4_p12_ws_act_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_p12_ws_act_job_t *j = (const q4_p12_ws_act_job_t *)arg;
    const uint32_t K      = j->k_cols;
    const uint32_t tot_rp = j->n_m32 * 16u;
    const size_t   act_mb = (size_t)K * 64u;
    float    *l1_row      = j->ctx->worker_dq + (size_t)wid * 12288u;
    uint16_t *l1_u16      = (uint16_t *)(l1_row + K);
    int zero_ready        = 0;

    for (uint32_t rp = wid; rp < tot_rp; rp += nw) {
        const uint32_t mi    = rp >> 4;
        const uint32_t lpair = rp & 15u;
        const uint32_t t0    = mi * 32u + lpair * 2u;
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t t = t0 + s;
            uint16_t *u16_s  = l1_u16 + (size_t)s * K;
            if (t < j->s_tok) {
                const float *src = j->X + (size_t)t * K;
                if (((uintptr_t)src & 127u) != 0u) {
                    memcpy(l1_row, src, (size_t)K * sizeof(float));
                    src = l1_row;
                    zero_ready = 0;
                }
                j->sx_ddr[t] = q4_hvx_f32_row_to_f16_scaled_v81(src, u16_s, K);
            } else {
                if (!zero_ready) {
                    memset(l1_row, 0, (size_t)K * sizeof(float));
                    zero_ready = 1;
                }
                (void)q4_hvx_f32_row_to_f16_scaled_v81(l1_row, u16_s, K);
            }
        }
        q4_hmx_pack_row_32xK_hf_pairs_v81(l1_u16,
                                          j->act_crot_ddr + (size_t)mi * act_mb + (size_t)lpair * 128u,
                                          K, 1u);
    }
}

typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t   *ctx;
    q4_dma_ctx_t      *dma;
    q4_p12_wsrc_t      wsrc;
    const uint8_t     *act_crot_ddr;
    const float       *sx_ddr;
    float             *sw_ddr;
    float             *Y;
    const q4_ple_gate_acc_t *ple_acc;
    uint8_t           *v_wgt;
    uint8_t           *v_wgt_hi;
    uint8_t           *v_act[2];
    uint8_t           *v_out[2];
    uint16_t          *v_tmp_w;
    uint8_t           *v_p12_raw[2];
    uint32_t           p12_raw_rows;
    const uint32_t    *bias_id;
    uint32_t           row_start;
    uint32_t           s_tok;
    uint32_t           y_stride;
    uint32_t           n_pairs;
    uint32_t           p_blk;
    uint32_t           p_wgt0;
    uint32_t           m_sl;
    uint32_t           slab_tok;
    uint32_t           n_slabs;
    int                use_act_udma;
    int                use_wgt_udma;
    int                use_nop;
    int                hmx_err;
    q4_p12_ws_hmx_arg_t hmx_args[2];
    q4_submk_barrier_t bar;
} q4_p12_ws_lin_pipe_t;

static inline void q4_p12_ws_lin_epi_slab(const q4_p12_ws_lin_pipe_t *p, uint32_t p0,
                                          uint32_t cur_p, uint32_t sl, uint32_t oslot,
                                          uint32_t wid, uint32_t nw) {
    const uint32_t m0     = sl * p->slab_tok;
    const uint32_t cur_k  = (p->s_tok - m0 > p->slab_tok) ? p->slab_tok : (p->s_tok - m0);
    const uint32_t n_m    = (cur_k + 31u) >> 5;
    const size_t   om_b   = (size_t)cur_p * 4096u;
    float         *wbase  = p->ctx->worker_dq + (size_t)wid * 12288u;

    if (p->ple_acc != NULL) {
        /* Wave 3D (W3D-3): Stream-major FP16 q_eff_f16[4][s_tok][2048] (2x less BW, 0 32K conflicts!)
         * + batched grid_hf [mi][bp][2] layout! */
        const uint32_t stream_c  = p0 >> 5;
        const uint32_t n_hb      = (cur_p >= 2u) ? 2u : 1u;
        const uint32_t mid_p     = cur_p >> 1;
        const uint32_t tot_t     = n_m * n_hb;
        uint16_t      *l1_out    = (uint16_t *)wbase;         /* <= 32 KiB [<=8][32][64] */
        float         *k_row     = wbase + 8192u;             /*  2 KiB [<=512] */
        const uint16_t *q_eff_c  = p->ple_acc->q_eff_f16
                                 + (size_t)stream_c * (size_t)p->ple_acc->s_tok * 2048u;
        float         *ss_h      = p->ple_acc->ss_h;
        float         *dot_h     = p->ple_acc->dot_h;

        for (uint32_t task = wid; task < tot_t; task += nw) {
            const uint32_t mi    = (n_hb == 2u) ? (task >> 1) : task;
            const uint32_t hb    = (n_hb == 2u) ? (task & 1u) : 0u;
            const uint32_t bp_lo = (hb == 0u) ? 0u : mid_p;
            const uint32_t bp_hi = (hb == 0u && n_hb == 2u) ? mid_p : cur_p;
            const uint32_t n_bp  = bp_hi - bp_lo;
            const uint32_t n_f   = n_bp * 64u;
            const uint32_t col_c = ((p0 + bp_lo) & 31u) << 6;

            for (uint32_t b = 0u; b < n_bp; ++b) {
                const uint32_t bp = bp_lo + b;
                const uint8_t *oc = p->v_out[oslot] + (size_t)mi * om_b + (size_t)bp * 4096u;
                q4_hmx_unpack_out_32x64_hf_v81(oc, l1_out + (size_t)b * 2048u, 64u);
            }
            const uint32_t r0 = m0 + mi * 32u;
            const uint32_t mb = (cur_k - mi * 32u > 32u) ? 32u : (cur_k - mi * 32u);
            const float   *sx = p->sx_ddr + r0;
            for (uint32_t r = 0u; r < mb; ++r) {
                const uint32_t t   = r0 + r;
                const float    sxt = sx[r];
                for (uint32_t b = 0u; b < n_bp; ++b) {
                    const uint32_t  bp    = bp_lo + b;
                    const uint16_t *src_h = l1_out + ((size_t)b * 32u + r) * 64u;
                    q4_hvx_f16_unscale_64_v81(k_row + (size_t)b * 64u, src_h,
                                              p->sw_ddr + (size_t)bp * 64u, sxt, 0u);
                }
                const size_t hidx = ((size_t)t * 4u + stream_c) * 2u + hb;
                ss_h[hidx]  += q4_hvx_sum_sq_f32_v81(k_row, n_f);
                dot_h[hidx] += q4_hvx_dot_f16_f32_v81(q_eff_c + (size_t)t * 2048u + col_c,
                                                      k_row, n_f);
            }
        }
        return;
    }

    const uint32_t n_u   = cur_p * n_m;
    uint16_t      *tmp_o = (uint16_t *)wbase;
    for (uint32_t u = wid; u < n_u; u += nw) {
        const uint32_t bp = u / n_m;
        const uint32_t mi = u - bp * n_m;
        const uint32_t n0 = (p0 + bp) << 6;
        const uint8_t *oc = p->v_out[oslot] + (size_t)mi * om_b + (size_t)bp * 4096u;
        q4_hmx_unpack_out_32x64_hf_v81(oc, tmp_o, 64u);
        const float   *sw = p->sw_ddr + (size_t)bp * 64u;
        const uint32_t r0 = m0 + mi * 32u;
        const uint32_t mb = (cur_k - mi * 32u > 32u) ? 32u : (cur_k - mi * 32u);
        const float   *sx = p->sx_ddr + r0;
        for (uint32_t r = 0u; r < mb; ++r) {
            float *dst = p->Y + (size_t)(r0 + r) * p->y_stride + n0;
            q4_hvx_f16_unscale_64_v81(dst, tmp_o + (size_t)r * 64u, sw, sx[r], 0u);
        }
    }
}

/* Wave 3D (W3D-3): Unpack 1 uDMA-staged VTCM P12 chunk (sm+ex in VTCM -> 100% HVX vmem,
 * CSR rp/ec/ev in DDR -> 0 NG-HW-VTCM-SCALAR!). */
static inline void q4_p12_ws_prep_chunk_vtcm(q4_engine_ctx_t *ctx, const q4_p12_wsrc_t *ws,
                                             uint32_t g_row0, uint32_t bp_off, uint32_t chk_p,
                                             uint32_t p_wgt0, uint8_t *v_wgt, uint8_t *v_wgt_hi,
                                             float *sw_band, const uint8_t *v_sm_chk,
                                             const uint8_t *v_ex_chk,
                                             uint16_t *const *tmp_slots,
                                             uint32_t wid, uint32_t nw) {
    const uint32_t K            = ws->k_cols;
    const uint32_t k0           = ws->k0;
    const uint32_t kt           = ws->k_tile;
    const uint32_t kend         = k0 + kt;
    const size_t   wgt_pb       = (size_t)kt * 128u;
    const size_t   wgt_hb       = (size_t)kt * 64u;
    const uint32_t n_halves     = chk_p * 2u;
    const uint32_t n_k64        = kt >> 6;
    const uint32_t row_stride_b = kt * 2u;
    uint16_t *my_tmp            = tmp_slots[wid];
    uint16_t *bf_tmp            = (uint16_t *)(ctx->worker_dq + (size_t)wid * 12288u);
    void     *kt_tmp            = (void *)bf_tmp;

    for (uint32_t h = wid; h < n_halves; h += nw) {
        const uint32_t bp   = bp_off + (h >> 1);
        const uint32_t half = h & 1u;
        const uint32_t lr0  = h * 32u;
        const uint32_t gr0  = g_row0 + lr0;
        float *sw_h         = sw_band + (size_t)(bp * 2u + half) * 32u;
        for (uint32_t r = 0u; r < 32u; ++r) {
            const uint32_t lrow = lr0 + r;
            const uint32_t row  = gr0 + r;
            uint16_t *dst_f16   = my_tmp + (size_t)r * kt;
            const uint8_t *sm_r = v_sm_chk + (size_t)lrow * K + k0;
            const uint8_t *ex_r = v_ex_chk + (size_t)lrow * (K >> 1) + (k0 >> 1);
            q4_hvx_p12_to_bf16_v81(bf_tmp, sm_r, ex_r, ws->p12_vlut, kt);
            const uint32_t ks = ws->p12_rp[row];
            const uint32_t ke = ws->p12_rp[row + 1u];
            for (uint32_t k = ks; k < ke; ++k) {
                const uint32_t c = ws->p12_ec[k];
                if (c >= k0 && c < kend) {
                    bf_tmp[c - k0] = q4_f32_to_bf16_bits(ws->p12_ev[k]);
                }
            }
            sw_h[r] = q4_hvx_bf16_row_to_f16_scaled_v81(bf_tmp, dst_f16, kt) * ws->inv_sh;
        }
        uint8_t *dst_base = (bp < p_wgt0)
                          ? (v_wgt    + (size_t)bp * wgt_pb + (size_t)half * wgt_hb)
                          : (v_wgt_hi + (size_t)(bp - p_wgt0) * wgt_pb + (size_t)half * wgt_hb);
        for (uint32_t kc_idx = 0u; kc_idx < n_k64; ++kc_idx) {
            const uint16_t *src32 = my_tmp + (size_t)kc_idx * 64u;
            uint8_t *dst_c0       = dst_base + (size_t)(kc_idx * 2u) * 2048u;
            q4_hvx_pack_kt_32x64_crot_v81(src32, row_stride_b, dst_c0, dst_c0 + 2048u, kt_tmp);
        }
    }
}

static void q4_p12_ws_lin_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_p12_ws_lin_pipe_t *p = (q4_p12_ws_lin_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t kt      = p->wsrc.k_tile;
    const size_t   wgt_pb  = (size_t)kt * 128u;
    const size_t   wgt_hb  = (size_t)kt * 64u;
    const size_t   act_mb  = (size_t)kt * 64u;
    uint32_t seq = 0u;

    /* Idle VTCM slots disjoint from v_act[0] (slab-0 act uDMA target) for 1-barrier weight prep! */
    uint16_t *tmp_slots[8];
    uint32_t n_slots = 0u;
    tmp_slots[n_slots++] = p->v_tmp_w;
    tmp_slots[n_slots++] = p->v_tmp_w + (size_t)32u * kt;
    for (uint32_t s = 0u; s < p->m_sl && n_slots < 8u; ++s) {
        tmp_slots[n_slots++] = (uint16_t *)(p->v_act[1] + (size_t)s * act_mb);
    }
    const uint32_t n_out_slots = (uint32_t)(((size_t)p->p_blk * (size_t)p->m_sl * 4096u) / act_mb);
    for (uint32_t s = 0u; s < n_out_slots && n_slots < 8u; ++s) {
        tmp_slots[n_slots++] = (uint16_t *)(p->v_out[0] + (size_t)s * act_mb);
    }
    for (uint32_t s = 0u; s < n_out_slots && n_slots < 8u; ++s) {
        tmp_slots[n_slots++] = (uint16_t *)(p->v_out[1] + (size_t)s * act_mb);
    }

    const int use_p12_udma = (p->wsrc.is_p12 && p->use_wgt_udma && p->v_p12_raw[0] != NULL &&
                              p->p12_raw_rows >= 128u && nw <= n_slots && p->wsrc.k0 == 0u &&
                              p->wsrc.k_tile == p->wsrc.k_cols) ? 1 : 0;
    const uint32_t p_chk_max = use_p12_udma ? (p->p12_raw_rows >> 6) : 0u;
    const size_t   sm_slot_b = (size_t)p->p12_raw_rows * p->wsrc.k_cols;
    int next_band_prefetched = 0;

    for (uint32_t p0 = 0u; p0 < p->n_pairs; p0 += p->p_blk) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
        const uint32_t cur_p  = (p->n_pairs - p0 > p->p_blk) ? p->p_blk : (p->n_pairs - p0);
        const uint32_t cur_k0 = (p->s_tok > p->slab_tok) ? p->slab_tok : p->s_tok;
        const uint32_t nm0    = (cur_k0 + 31u) >> 5;
        const size_t   b0     = (size_t)nm0 * act_mb;

        if (use_p12_udma) {
            const uint32_t n_chk = (cur_p + p_chk_max - 1u) / p_chk_max;
            if (!next_band_prefetched) {
                if (wid == 0u) {
                    const uint32_t cp0 = (cur_p > p_chk_max) ? p_chk_max : cur_p;
                    const uint32_t r0  = p->row_start + p0 * 64u;
                    const uint32_t nr  = cp0 * 64u;
                    (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_p12_raw[0],
                                               p->wsrc.p12_sm + (size_t)r0 * p->wsrc.k_cols,
                                               (uint32_t)((size_t)nr * p->wsrc.k_cols), 1);
                    (void)q4_dma_link_1d(p->dma, 0u, 1u, p->v_p12_raw[0] + sm_slot_b,
                                         p->wsrc.p12_ex + (size_t)r0 * (p->wsrc.k_cols >> 1),
                                         (uint32_t)((size_t)nr * (p->wsrc.k_cols >> 1)), 1);
                    (void)q4_dma_wait_all(p->dma);
                }
                if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            }
            next_band_prefetched = 0;

            for (uint32_t ck = 0u; ck < n_chk; ++ck) {
                const uint32_t bp_off = ck * p_chk_max;
                const uint32_t cp     = (cur_p - bp_off > p_chk_max) ? p_chk_max : (cur_p - bp_off);
                const uint32_t cur_s  = ck & 1u;
                const uint32_t nxt_s  = cur_s ^ 1u;
                if (wid == 0u) {
                    if (ck + 1u < n_chk) {
                        const uint32_t nbp = (ck + 1u) * p_chk_max;
                        const uint32_t ncp = (cur_p - nbp > p_chk_max) ? p_chk_max : (cur_p - nbp);
                        const uint32_t nr0 = p->row_start + (p0 + nbp) * 64u;
                        const uint32_t nnr = ncp * 64u;
                        (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_p12_raw[nxt_s],
                                                   p->wsrc.p12_sm + (size_t)nr0 * p->wsrc.k_cols,
                                                   (uint32_t)((size_t)nnr * p->wsrc.k_cols), 1);
                        (void)q4_dma_link_1d(p->dma, 0u, 1u, p->v_p12_raw[nxt_s] + sm_slot_b,
                                             p->wsrc.p12_ex + (size_t)nr0 * (p->wsrc.k_cols >> 1),
                                             (uint32_t)((size_t)nnr * (p->wsrc.k_cols >> 1)), 1);
                    } else if (p->use_act_udma) {
                        (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_act[0],
                                                   p->act_crot_ddr, (uint32_t)b0, 1);
                    }
                }
                q4_p12_ws_prep_chunk_vtcm(p->ctx, &p->wsrc,
                                          p->row_start + (p0 + bp_off) * 64u, bp_off, cp, p->p_wgt0,
                                          p->v_wgt, p->v_wgt_hi, p->sw_ddr,
                                          p->v_p12_raw[cur_s], p->v_p12_raw[cur_s] + sm_slot_b,
                                          tmp_slots, wid, nw);
                if (ck + 1u == n_chk && !p->use_act_udma) {
                    q4_t32_ws_u8_copy_act_hvx(p->v_act[0], p->act_crot_ddr, b0, wid, nw);
                }
                if (wid == 0u && (ck + 1u < n_chk || p->use_act_udma)) {
                    (void)q4_dma_wait_all(p->dma);
                }
                if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            }
        } else {
            /* Overlap slab-0 act uDMA with 1-barrier 8T parallel weight prep of all cur_p pairs! */
            if (p->use_act_udma && wid == 0u) {
                (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_act[0], p->act_crot_ddr, (uint32_t)b0, 1);
            } else if (!p->use_act_udma) {
                q4_t32_ws_u8_copy_act_hvx(p->v_act[0], p->act_crot_ddr, b0, wid, nw);
            }
            q4_p12_ws_prep_band(p->ctx, &p->wsrc, p->row_start + p0 * 64u, cur_p, p->p_wgt0,
                                p->v_wgt, p->v_wgt_hi, p->sw_ddr,
                                tmp_slots, n_slots, p->v_tmp_w, 0,
                                wid, nw, &p->bar, n_other, &seq);
            if (p->use_act_udma && wid == 0u) {
                (void)q4_dma_wait_all(p->dma);
            }
            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        }

        for (uint32_t sl = 0u; sl < p->n_slabs; ++sl) {
            const uint32_t cur   = sl & 1u;
            const uint32_t nxt   = cur ^ 1u;
            const uint32_t m0    = sl * p->slab_tok;
            const uint32_t cur_k = (p->s_tok - m0 > p->slab_tok) ? p->slab_tok : (p->s_tok - m0);
            const uint32_t n_m   = (cur_k + 31u) >> 5;
            const int kick_nxt_band = (sl + 1u == p->n_slabs && use_p12_udma &&
                                       p0 + p->p_blk < p->n_pairs) ? 1 : 0;
            int sub_rc = Q4_OK;

            if (wid == 0u) {
                q4_p12_ws_hmx_arg_t *ha = &p->hmx_args[cur];
                ha->act_base       = p->v_act[cur];
                ha->wgt_base       = p->v_wgt;
                ha->wgt_hi_base    = p->v_wgt_hi;
                ha->out_base       = p->v_out[cur];
                ha->bias_id        = p->bias_id;
                ha->n_pairs        = cur_p;
                ha->p_wgt0         = p->p_wgt0;
                ha->n_m            = n_m;
                ha->k_tile         = kt;
                ha->act_m_bytes    = act_mb;
                ha->wgt_pair_bytes = wgt_pb;
                ha->wgt_half_bytes = wgt_hb;
                ha->out_pair_bytes = (size_t)n_m * 4096u;
                ha->use_nop        = p->use_nop;
                sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_p12_ws_hmx_cb, ha);
                if (sl + 1u < p->n_slabs && p->use_act_udma) {
                    const uint32_t nm_off = (sl + 1u) * p->m_sl;
                    const uint32_t nk_nxt = (p->s_tok - (sl + 1u) * p->slab_tok > p->slab_tok)
                                          ? p->slab_tok : (p->s_tok - (sl + 1u) * p->slab_tok);
                    const uint32_t nnm    = (nk_nxt + 31u) >> 5;
                    (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_act[nxt],
                                               p->act_crot_ddr + (size_t)nm_off * act_mb,
                                               (uint32_t)((size_t)nnm * act_mb), 1);
                } else if (kick_nxt_band) {
                    /* Overlap next band's chunk-0 P12 raw uDMA with final slab's HMX! */
                    const uint32_t np0   = p0 + p->p_blk;
                    const uint32_t ncur  = (p->n_pairs - np0 > p->p_blk) ? p->p_blk : (p->n_pairs - np0);
                    const uint32_t ncp0  = (ncur > p_chk_max) ? p_chk_max : ncur;
                    const uint32_t nr0   = p->row_start + np0 * 64u;
                    const uint32_t nnr   = ncp0 * 64u;
                    (void)q4_dma_copy_async_1d(p->dma, 0u, p->v_p12_raw[0],
                                               p->wsrc.p12_sm + (size_t)nr0 * p->wsrc.k_cols,
                                               (uint32_t)((size_t)nnr * p->wsrc.k_cols), 1);
                    (void)q4_dma_link_1d(p->dma, 0u, 1u, p->v_p12_raw[0] + sm_slot_b,
                                         p->wsrc.p12_ex + (size_t)nr0 * (p->wsrc.k_cols >> 1),
                                         (uint32_t)((size_t)nnr * (p->wsrc.k_cols >> 1)), 1);
                }
            }
            if (sl > 0u) {
                q4_p12_ws_lin_epi_slab(p, p0, cur_p, sl - 1u, nxt, wid, nw);
            }
            if (sl + 1u < p->n_slabs && !p->use_act_udma) {
                const uint32_t nm_off = (sl + 1u) * p->m_sl;
                const uint32_t nk_nxt = (p->s_tok - (sl + 1u) * p->slab_tok > p->slab_tok)
                                      ? p->slab_tok : (p->s_tok - (sl + 1u) * p->slab_tok);
                const uint32_t nnm    = (nk_nxt + 31u) >> 5;
                q4_t32_ws_u8_copy_act_hvx(p->v_act[nxt],
                                          p->act_crot_ddr + (size_t)nm_off * act_mb,
                                          (size_t)nnm * act_mb, wid, nw);
            }
            if (wid == 0u) {
                int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
                if ((sl + 1u < p->n_slabs && p->use_act_udma) || kick_nxt_band) {
                    (void)q4_dma_wait_all(p->dma);
                }
            }
            if (kick_nxt_band) next_band_prefetched = 1;
            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
        }
        q4_p12_ws_lin_epi_slab(p, p0, cur_p, p->n_slabs - 1u, (p->n_slabs - 1u) & 1u, wid, nw);
        if (p0 + p->p_blk < p->n_pairs && n_other > 0u) {
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        }
    }
}

static int q4_linear_ws_bf16_p12_hmx(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                     const float *X, uint32_t s_tok,
                                     uint32_t row_start, uint32_t row_count,
                                     uint32_t step_flags, float *Y, uint32_t y_stride,
                                     q4_bf16_ws_act_t *ws_act,
                                     const q4_ple_gate_acc_t *ple_acc) {
    if (!ctx || !W || !W->data || !X || (!Y && !ple_acc)) return 0;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) return 0;
    if (ctx->dma_busy_moe || !q4_session_hmx_available(ctx->sess)) return 0;
    if (s_tok <= 64u || s_tok > Q4_TWO_PASS_MAX_STOK) return 0;
    const uint32_t K = W->k_cols;
    if (K < 64u || K > 2048u || (K & 63u) != 0u || W->fwht_block_size != 0u) return 0;
    if (row_count < 64u || (row_count & 63u) != 0u || row_start + row_count > W->n_rows) return 0;
    if (ple_acc && (row_start != 0u || row_count != 8192u || K != 2048u ||
                    !ple_acc->q_eff_f16 || !ple_acc->ss_h || !ple_acc->dot_h ||
                    ple_acc->s_tok < s_tok)) return 0;
    if (((uintptr_t)W->data & 127u) != 0u) return 0;
    const int is_bf16 = (W->qtype == Q4_QT_BF16 && W->layout_mode == Q4_LAYOUT_ROW_MAJOR) ? 1 : 0;
    const int is_p12  = (W->qtype == Q4_QT_HVX_P12_BF16 && W->layout_mode == Q4_LAYOUT_HVX_P12) ? 1 : 0;
    if (!is_bf16 && !is_p12) return 0;

    q4_p12_mat_hdr_t ph;
    memset(&ph, 0, sizeof(ph));
    if (is_p12) {
        if ((K & 255u) != 0u) return 0;
        memcpy(&ph, W->data, sizeof(ph));
        if (ph.magic != Q4_P12_MAT_MAGIC || (ph.flags & Q4_P12_FLAG_EX_SPLIT256) == 0u ||
            row_start + row_count > ph.n_rows || ph.k_cols != K) {
            return 0;
        }
    }
    if (!ctx->worker_dq || !ctx->buf_qkvz) return 0;

    const uintptr_t q0 = (uintptr_t)ctx->buf_qkvz;
    const uintptr_t q1 = q0 + ctx->buf_qkvz_pool_elems * sizeof(float);
    const uintptr_t x0 = (uintptr_t)X, x1 = x0 + (size_t)s_tok * K * sizeof(float);
    if (x0 < q1 && q0 < x1) return 0;
    if (Y) {
        const uintptr_t y0 = (uintptr_t)Y, y1 = y0 + (size_t)s_tok * y_stride * sizeof(float);
        if (y0 < q1 && q0 < y1) return 0;
    }
    if (ple_acc) {
        const uintptr_t e0 = (uintptr_t)ple_acc->q_eff_f16, e1 = e0 + (size_t)ple_acc->s_tok * 8192u * sizeof(uint16_t);
        const uintptr_t s0 = (uintptr_t)ple_acc->ss_h,      s1 = s0 + (size_t)s_tok * 8u * sizeof(float);
        const uintptr_t d0 = (uintptr_t)ple_acc->dot_h,     d1 = d0 + (size_t)s_tok * 8u * sizeof(float);
        if ((e0 < q1 && q0 < e1) || (s0 < q1 && q0 < s1) || (d0 < q1 && q0 < d1)) return 0;
    }

    const uint32_t n_pairs = row_count >> 6;
    q4_vtcm_arena_t *vtcm  = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->overlay_base || vtcm->overlay_bytes == 0u || !vtcm->hmx_bias_id) return 0;
    q4_p12_ws_hf_vtcm_layout_t vlay;
    if (!q4_p12_ws_hf_plan_vtcm(&vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                                K, n_pairs, 16u, 4u)) {
        return 0;
    }

    const uint32_t n_m32   = (s_tok + 31u) >> 5;
    const size_t act_bytes = (size_t)n_m32 * (size_t)K * 64u;
    const size_t sx_off    = (act_bytes + 127u) & ~(size_t)127u;
    const size_t sx_bytes  = ((size_t)s_tok * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t sw_off    = sx_off + sx_bytes;
    const size_t sw_bytes  = ((size_t)vlay.p_blk * 64u * sizeof(float) + 127u) & ~(size_t)127u;
    if (sw_off + sw_bytes > ctx->buf_qkvz_pool_elems * sizeof(float)) return 0;

    q4_vtcm_preload_drain(ctx);
    const uint64_t hmx_c0 = q4_read_pcycles();

    uint8_t *dp           = (uint8_t *)ctx->buf_qkvz;
    uint8_t *act_crot_ddr = dp;
    float   *sx_ddr       = (float *)(dp + sx_off);
    float   *sw_ddr       = (float *)(dp + sw_off);
    q4_dma_ctx_t *dma     = q4_session_dma(ctx->sess);
    const int use_act_udma = (dma && dma->udma_enabled && q4_ptr_is_ddr(vtcm, act_crot_ddr)) ? 1 : 0;
    const int use_wgt_udma = (is_p12 && dma && dma->udma_enabled &&
                              vlay.p12_raw_rows >= 128u && q4_ptr_is_ddr(vtcm, W->data) &&
                              (((uintptr_t)(W->data + ph.sm_off) |
                                (uintptr_t)(W->data + ph.ex_off)) & 127u) == 0u) ? 1 : 0;
    const int reuse_act    = (ws_act && ws_act->valid && ws_act->x_ptr == X &&
                              ws_act->s_tok == s_tok && ws_act->k_cols == K) ? 1 : 0;

    if (!reuse_act) {
        q4_p12_ws_act_job_t aj = { ctx, X, act_crot_ddr, sx_ddr, s_tok, n_m32, K };
        if (q4_session_n_workers(ctx->sess) > 1u) {
            q4_pool_dispatch(ctx->sess, q4_p12_ws_act_worker, &aj);
        } else {
            q4_p12_ws_act_worker(&aj, 0u, 1u);
        }
        if (use_act_udma) {
            q4_dcache_clean(act_crot_ddr, act_bytes);
        }
    }

    q4_p12_ws_lin_pipe_t pipe;
    memset(&pipe, 0, sizeof(pipe));
    pipe.ctx            = ctx;
    pipe.dma            = dma;
    pipe.wsrc.is_p12    = is_p12;
    pipe.wsrc.bf16_base = W->data;
    if (is_p12) {
        pipe.wsrc.p12_vlut = W->data + 128u;
        pipe.wsrc.p12_sm   = W->data + ph.sm_off;
        pipe.wsrc.p12_ex   = W->data + ph.ex_off;
        pipe.wsrc.p12_rp   = (const uint32_t *)(W->data + ph.rowptr_off);
        pipe.wsrc.p12_ec   = (const uint32_t *)(W->data + ph.ecol_off);
        pipe.wsrc.p12_ev   = (const float    *)(W->data + ph.ev_off);
    }
    pipe.wsrc.k_cols    = K;
    pipe.wsrc.k0        = 0u;
    pipe.wsrc.k_tile    = K;
    pipe.wsrc.inv_sh    = q4_exp2_neg(W->scale_exp_bias);
    pipe.act_crot_ddr   = act_crot_ddr;
    pipe.sx_ddr         = sx_ddr;
    pipe.sw_ddr         = sw_ddr;
    pipe.Y              = Y;
    pipe.ple_acc        = ple_acc;
    pipe.v_wgt          = vtcm->overlay_base + vlay.off_wgt;
    pipe.v_wgt_hi       = (vlay.p_wgt0 < vlay.p_blk) ? (vtcm->overlay_base + vlay.off_wgt_hi) : NULL;
    pipe.v_act[0]       = vtcm->overlay_base + vlay.off_act[0];
    pipe.v_act[1]       = vtcm->overlay_base + vlay.off_act[1];
    pipe.v_out[0]       = vtcm->overlay_base + vlay.off_out[0];
    pipe.v_out[1]       = vtcm->overlay_base + vlay.off_out[1];
    pipe.v_tmp_w        = (uint16_t *)(vtcm->overlay_base + vlay.off_tmp_w);
    pipe.v_p12_raw[0]   = use_wgt_udma ? (vtcm->overlay_base + vlay.off_p12_raw[0]) : NULL;
    pipe.v_p12_raw[1]   = use_wgt_udma ? (vtcm->overlay_base + vlay.off_p12_raw[1]) : NULL;
    pipe.p12_raw_rows   = use_wgt_udma ? vlay.p12_raw_rows : 0u;
    pipe.bias_id        = vtcm->hmx_bias_id;
    pipe.row_start      = row_start;
    pipe.s_tok          = s_tok;
    pipe.y_stride       = y_stride;
    pipe.n_pairs        = n_pairs;
    pipe.p_blk          = vlay.p_blk;
    pipe.p_wgt0         = vlay.p_wgt0;
    pipe.m_sl           = vlay.m_sl;
    pipe.slab_tok       = vlay.m_sl * 32u;
    pipe.n_slabs        = (s_tok + pipe.slab_tok - 1u) / pipe.slab_tok;
    pipe.use_act_udma   = use_act_udma;
    pipe.use_wgt_udma   = use_wgt_udma;
    pipe.use_nop        = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    pipe.hmx_err        = Q4_OK;
    q4_submk_barrier_init(&pipe.bar);

    if (q4_session_n_workers(ctx->sess) > 1u) {
        q4_pool_dispatch(ctx->sess, q4_p12_ws_lin_worker, &pipe);
    } else {
        q4_p12_ws_lin_worker(&pipe, 0u, 1u);
    }
    if (use_act_udma || use_wgt_udma) {
        (void)q4_dma_wait_all(dma);
    }
    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
    if (pipe.hmx_err != Q4_OK) {
        if (ws_act) ws_act->valid = 0u;
        return 0;
    }
    if (ws_act && !reuse_act) {
        ws_act->x_ptr  = X;
        ws_act->s_tok  = s_tok;
        ws_act->k_cols = K;
        ws_act->valid  = 1u;
    }
    return 1;
}
#else
int q4_moe_router_ws_p12_hmx(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_router,
                             const float *x_in, uint32_t s_tok,
                             uint32_t top_k, uint32_t k_train, uint32_t k_sel,
                             int use_eq4_cal, float r_scale, uint32_t step_flags,
                             uint16_t *router_idx_out, float *router_w_out) {
    if (!ctx || !w_router || !w_router->data || !x_in || !router_idx_out || !router_w_out) return 0;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) return 0;
    if (s_tok <= 64u || s_tok > Q4_TWO_PASS_MAX_STOK) return 0;
    const uint32_t n_exp = w_router->n_rows;
    const uint32_t K     = w_router->k_cols;
    if (n_exp < 64u || n_exp > Q4_NUM_EXPERTS || (n_exp & 63u) != 0u) return 0;
    if (K < 64u || K > 2048u || (K & 63u) != 0u || w_router->fwht_block_size != 0u) return 0;
    const int is_bf16 = (w_router->qtype == Q4_QT_BF16 && w_router->layout_mode == Q4_LAYOUT_ROW_MAJOR) ? 1 : 0;
    const int is_p12  = (w_router->qtype == Q4_QT_HVX_P12_BF16 && w_router->layout_mode == Q4_LAYOUT_HVX_P12) ? 1 : 0;
    if (!is_bf16 && !is_p12) return 0;
    q4_p12_ws_hf_vtcm_layout_t vlay;
    if (!q4_p12_ws_hf_plan_vtcm(&vlay, (uintptr_t)0x00018000u, 8096u * 1024u,
                                K, n_exp >> 6, n_exp >> 6, 16u)) {
        return 0;
    }
    float *w_f32 = (float *)malloc((size_t)n_exp * K * sizeof(float));
    if (!w_f32) return 0;
    for (uint32_t r = 0u; r < n_exp; ++r) {
        (void)q4_dequant_row_ref(w_router->qtype, w_router->layout_mode, w_router->flags & Q4_QMODE_MASK,
                                 w_router->scale_exp_bias, w_router->data, w_router->plane_off,
                                 r, K, w_f32 + (size_t)r * K);
    }
    float logits[Q4_NUM_EXPERTS];
    float probs[Q4_NUM_EXPERTS];
    for (uint32_t t = 0u; t < s_tok; ++t) {
        const float *xt = x_in + (size_t)t * K;
        float rmax = -FLT_MAX;
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const float *wr = w_f32 + (size_t)e * K;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) acc += xt[k] * wr[k];
            const float v = isfinite(acc) ? acc : -FLT_MAX;
            logits[e] = v;
            if (v > rmax) rmax = v;
        }
        float psum = 0.0f;
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const float pe = (logits[e] == -FLT_MAX) ? 0.0f : expf(logits[e] - rmax);
            probs[e] = pe;
            psum += pe;
        }
        const float inv_z = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
        for (uint32_t e = 0u; e < n_exp; ++e) probs[e] *= inv_z;
        q4_moe_router_topk_from_probs(probs, n_exp, top_k, k_train, k_sel,
                                      use_eq4_cal, r_scale,
                                      router_idx_out + (size_t)t * top_k,
                                      router_w_out   + (size_t)t * top_k);
    }
    free(w_f32);
    return 1;
}

static int q4_linear_ws_bf16_p12_hmx(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                     const float *X, uint32_t s_tok,
                                     uint32_t row_start, uint32_t row_count,
                                     uint32_t step_flags, float *Y, uint32_t y_stride,
                                     q4_bf16_ws_act_t *ws_act,
                                     const q4_ple_gate_acc_t *ple_acc) {
    (void)ctx; (void)W; (void)X; (void)s_tok; (void)row_start; (void)row_count;
    (void)step_flags; (void)Y; (void)y_stride; (void)ws_act; (void)ple_acc;
    return 0;
}
#endif


/* ============================================================================
 * Wave 3A (S2): Fused Dual-VTCM W8A8 (54.8 TOPS) Shared Expert (dim=2048, inter=512)
 *   - Keeps ALL 3 mats (w_gate/w_up/w_down = 3.0 MiB S8 + 0.75 MiB bias) resident 1x
 *     in 8 MiB VTCM across all s_tok <= 2048.
 *   - Keeps g_slab/u_slab/u8_gu/u8_dn (626 KiB total) 100% L2-hot in ctx->buf_qkvz.
 *   - Folds sigmoid(w_sg . x) directly into w_down sx_dn scales -> eliminates 2nd x_in
 *     read, 2nd y_shared R/W, g_buf/u_buf DDR, and act_u8_ddr (-2.52 GB/40L!).
 * ============================================================================ */
static inline uint32_t q4_sh_t32_grp_chunk(uint16_t qtype) {
    if (qtype == Q4_QT_HVX_Q8_G64) return 1u;
    if (qtype == Q4_QT_HVX_W4_G64) return 4u;
    if (qtype == Q4_QT_HVX_W6_G64 || qtype == Q4_QT_HVX_W3_G64 ||
        qtype == Q4_QT_HVX_W2_G64) return 8u;
    return 0u;
}

#ifdef __hexagon__
typedef struct {
    const uint8_t *act_base;
    const uint8_t *wgt0_base;
    const uint8_t *bias0_base;
    const uint8_t *wgt1_base;   /* non-NULL for fused gate+up submit! */
    const uint8_t *bias1_base;
    uint8_t       *out_base;
    uint32_t       bp_cnt0;
    uint32_t       bp_cnt1;
    uint32_t       k_acc;
    int            use_nop;
} q4_sh_ws_k_hmx_arg_t;

static void q4_sh_ws_k_hmx_cb(void *arg) {
    const q4_sh_ws_k_hmx_arg_t *ha = (const q4_sh_ws_k_hmx_arg_t *)arg;
    const size_t wgt_pb = (size_t)ha->k_acc * 64u;
    uint8_t *ob = ha->out_base;
    for (uint32_t bp = 0u; bp < ha->bp_cnt0; ++bp, ob += 8192u) {
        const uint8_t *wc = ha->wgt0_base  + (size_t)bp * wgt_pb;
        const uint8_t *bc = ha->bias0_base + (size_t)bp * 1024u;
        if (ha->use_nop) {
            q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81(ha->act_base, wc, ob, bc, ha->k_acc);
        } else {
            q4_hmx_gemm_64x64_k_u8s8_dual_v81(ha->act_base, wc, ob, bc, ha->k_acc);
        }
    }
    for (uint32_t bp = 0u; bp < ha->bp_cnt1; ++bp, ob += 8192u) {
        const uint8_t *wc = ha->wgt1_base  + (size_t)bp * wgt_pb;
        const uint8_t *bc = ha->bias1_base + (size_t)bp * 1024u;
        if (ha->use_nop) {
            q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81(ha->act_base, wc, ob, bc, ha->k_acc);
        } else {
            q4_hmx_gemm_64x64_k_u8s8_dual_v81(ha->act_base, wc, ob, bc, ha->k_acc);
        }
    }
}

typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t        *ctx;
    q4_dma_ctx_t           *dma;
    const q4_tensor_view_t *w_gate;
    const q4_tensor_view_t *w_up;
    const q4_tensor_view_t *w_down;
    const float            *x_in;
    float                  *y_out;
    const float            *sg_w;       /* [2048] FP32 or NULL */
    uint8_t                *v_wg;       /* 1,024 KiB (8 pairs x K_acc=2048) */
    uint8_t                *v_wu;       /* 1,024 KiB (8 pairs x K_acc=2048) */
    uint8_t                *v_wd;       /* 1,024 KiB (32 pairs x K_acc=512) */
    uint32_t               *v_bg;       /*     8 KiB */
    uint32_t               *v_bu;       /*     8 KiB */
    uint32_t               *v_bd;       /*    32 KiB */
    uint8_t                *v_out[2];   /* 2 x 256 KiB (0=gate+up 128K, 1=down 256K) */
    uint8_t                *v_act_gu[2];/* 2 x 128 KiB ping-pong */
    uint8_t                *v_act_dn;   /*    32 KiB */
    float                  *sx_gu[2];   /* 2 x 256 B [64] */
    float                  *sx_dn[2];   /* 2 x 256 B [64] */
    float                  *sg_slab[2]; /* 2 x 256 B [64] */
    float                  *sc_wg;      /*   2 KiB [8][64] */
    float                  *sc_wu;      /*   2 KiB [8][64] */
    float                  *sc_wd;      /*   8 KiB [32][64] */
    uint32_t                s_tok;
    uint32_t                n_slabs;
    size_t                  tb_g, tb_u, tb_d;
    float                   ish_g, ish_u, ish_d;
    int                     has_sg;
    int                     udma_g, udma_u, udma_d;
    int                     srcv_g, srcv_u, srcv_d;
    int                     use_nop;
    int                     hmx_err;
    q4_sh_ws_k_hmx_arg_t    hmx_args[2];
    q4_submk_barrier_t      bar;
} q4_sh_ws_w8a8_pipe_t;

static inline void q4_sh_ws_unpack_mat_k(q4_sh_ws_w8a8_pipe_t *p,
                                         const q4_tensor_view_t *W,
                                         uint32_t n_pairs, uint32_t K,
                                         size_t tbytes, float inv_sh,
                                         int use_udma, int src_in_vtcm,
                                         uint8_t *u_stage0, uint8_t *u_stage1, size_t u_cap,
                                         uint8_t *v_wgt, uint32_t *v_bias, float *sc_w,
                                         uint32_t wid, uint32_t nw,
                                         uint32_t n_other, uint32_t *seq_io) {
    const size_t   pair_b   = 2u * tbytes;
    const size_t   wgt_hb   = (size_t)K * 32u;
    const size_t   wgt_pb   = (size_t)K * 64u;
    const int      dbl_u    = (u_stage1 != NULL) ? 1 : 0;
    uint32_t       chunk_p  = (use_udma && u_stage0) ? (uint32_t)(u_cap / pair_b) : n_pairs;
    if (chunk_p == 0u) { use_udma = 0; chunk_p = n_pairs; }
    if (chunk_p > n_pairs) chunk_p = n_pairs;
    if (use_udma && dbl_u && chunk_p < n_pairs && chunk_p * 2u >= n_pairs) {
        chunk_p = (n_pairs + 1u) >> 1; /* balance 2-chunk ping-pong (e.g. 4+4 instead of 7+1!) */
    }

    if (use_udma) {
        if (wid == 0u) {
            (void)q4_dma_copy_async_1d(p->dma, 0u, u_stage0, W->data,
                                       chunk_p * (uint32_t)pair_b, 1);
            (void)q4_dma_wait_all(p->dma);
        }
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, seq_io) != Q4_OK) return;
    }

    const uint32_t n_chunks = (n_pairs + chunk_p - 1u) / chunk_p;
    for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
        const uint32_t bp0   = ci * chunk_p;
        const uint32_t cur_p = (n_pairs - bp0 > chunk_p) ? chunk_p : (n_pairs - bp0);
        uint8_t *cur_u = (dbl_u && (ci & 1u)) ? u_stage1 : u_stage0;
        if (use_udma && dbl_u && ci + 1u < n_chunks && wid == 0u) {
            const uint32_t nbp0 = (ci + 1u) * chunk_p;
            const uint32_t ncp  = (n_pairs - nbp0 > chunk_p) ? chunk_p : (n_pairs - nbp0);
            uint8_t *nxt_u      = ((ci + 1u) & 1u) ? u_stage1 : u_stage0;
            (void)q4_dma_copy_async_1d(p->dma, 0u, nxt_u,
                                       W->data + (size_t)nbp0 * pair_b,
                                       ncp * (uint32_t)pair_b, 1);
        }
        const uint8_t *w_src = use_udma ? cur_u : (W->data + (size_t)bp0 * pair_b);
        const int      in_v  = use_udma ? 1 : src_in_vtcm;

        const uint32_t tot_h = cur_p * 2u;
        for (uint32_t t = wid; t < tot_h; t += nw) {
            const uint32_t lb   = t >> 1;
            const uint32_t half = t & 1u;
            const uint32_t bp   = bp0 + lb;
            q4_pipe_prep_w_kblk_s8_tile(
                p->ctx, W->qtype, inv_sh,
                w_src + (size_t)lb * pair_b + (size_t)half * tbytes,
                tbytes, in_v, K, 0u, K,
                v_wgt  + (size_t)bp * wgt_pb + (size_t)half * wgt_hb,
                v_bias + (size_t)bp * 256u   + (size_t)half * 128u,
                sc_w   + (size_t)bp * 64u    + (size_t)half * 32u,
                wid);
        }
        if (use_udma && ci + 1u < n_chunks) {
            if (dbl_u) {
                if (wid == 0u) (void)q4_dma_wait_all(p->dma);
            } else {
                if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, seq_io) != Q4_OK) return;
                if (wid == 0u) {
                    const uint32_t nbp0 = (ci + 1u) * chunk_p;
                    const uint32_t ncp  = (n_pairs - nbp0 > chunk_p) ? chunk_p : (n_pairs - nbp0);
                    (void)q4_dma_copy_async_1d(p->dma, 0u, u_stage0,
                                               W->data + (size_t)nbp0 * pair_b,
                                               ncp * (uint32_t)pair_b, 1);
                    (void)q4_dma_wait_all(p->dma);
                }
            }
        }
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, seq_io) != Q4_OK) return;
    }
}

static inline void q4_sh_ws_prelude_slab(q4_sh_ws_w8a8_pipe_t *p, uint32_t sl, uint32_t slot,
                                         uint32_t wid, uint32_t nw) {
    const uint32_t m0      = sl * 64u;
    const uint32_t cur_k   = (p->s_tok - m0 > 64u) ? 64u : (p->s_tok - m0);
    const int      gu_fw64 = (p->w_gate->fwht_block_size == 64u) ? 1 : 0;
    uint8_t *wbase  = (uint8_t *)(p->ctx->worker_dq + (size_t)wid * 12288u);
    float   *l1_row = (float   *)wbase;             /* 8 KiB [2048] */
    uint8_t *u8_q4  = (uint8_t *)(wbase + 8192u);   /* 8 KiB [4][2048] */

    for (uint32_t q = wid; q < 16u; q += nw) {
        const uint32_t r0 = q * 4u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t lt = r0 + k;
            uint8_t *dst_u    = u8_q4 + (size_t)k * 2048u;
            if (lt < cur_k) {
                const float *xt = p->x_in + (size_t)(m0 + lt) * 2048u;
                if (gu_fw64) {
                    /* Single DDR read of x_in into L1D -> dot(sg_w) -> in-place FWHT64 -> nosum quant! */
                    q4_hvx_memcpy_128b_v81(l1_row, xt, 64u);
                    if (p->has_sg) {
                        const float dp = q4_hvx_dot_f32_f32_v81(p->sg_w, l1_row, 2048u);
                        p->sg_slab[slot][lt] = q4_hc_ws_sigmoid_f32(dp);
                    }
                    q4_fwht64_apply_hvx(l1_row, 2048u, p->w_gate->flags, p->w_gate->fwht_seed);
                    q4_hmx_quant_act_u8_nosum_v81(l1_row, 2048u, dst_u, &p->sx_gu[slot][lt]);
                } else {
                    if (p->has_sg) {
                        const float dp = q4_hvx_dot_f32_f32_v81(p->sg_w, xt, 2048u);
                        p->sg_slab[slot][lt] = q4_hc_ws_sigmoid_f32(dp);
                    }
                    q4_hmx_quant_act_u8_nosum_v81(xt, 2048u, dst_u, &p->sx_gu[slot][lt]);
                }
            } else {
                memset(dst_u, 0x80, 2048u);
                p->sx_gu[slot][lt] = 0.0f;
                if (p->has_sg) p->sg_slab[slot][lt] = 0.0f;
            }
        }
        q4_hmx_pack_act_quad_u8_v81(u8_q4, p->v_act_gu[slot] + (size_t)q * 128u, 2048u);
    }
}

static inline void q4_sh_ws_gu_epi_pack_dn(q4_sh_ws_w8a8_pipe_t *p, uint32_t sl, uint32_t slot,
                                           uint32_t wid, uint32_t nw) {
    const uint32_t m0      = sl * 64u;
    const uint32_t cur_k   = (p->s_tok - m0 > 64u) ? 64u : (p->s_tok - m0);
    const int      dn_fw64 = (p->w_down->fwht_block_size == 64u) ? 1 : 0;
    uint8_t *wbase = (uint8_t *)(p->ctx->worker_dq + (size_t)wid * 12288u);
    float   *g_q4  = (float   *)wbase;               /* 8 KiB [4][512] L1D-hot! */
    float   *u_q4  = (float   *)(wbase +  8192u);    /* 8 KiB [4][512] L1D-hot! */
    uint8_t *u8_q4 = (uint8_t *)(wbase + 16384u);    /* 2 KiB [4][512] L1D-hot! */
    const uint8_t *out_g = p->v_out[0];
    const uint8_t *out_u = p->v_out[0] + 65536u;

    for (uint32_t q = wid; q < 16u; q += nw) {
        const uint32_t r0 = q * 4u;
        if (r0 >= cur_k) {
            memset(u8_q4, 0x80, 2048u);
            for (uint32_t k = 0u; k < 4u; ++k) p->sx_dn[slot][r0 + k] = 0.0f;
            q4_hmx_pack_act_quad_u8_v81(u8_q4, p->v_act_dn + (size_t)q * 128u, 512u);
            continue;
        }
        const uint32_t nt_q  = (cur_k - r0 > 4u) ? 4u : (cur_k - r0);
        const float   *sx_q4 = &p->sx_gu[slot][r0];
        for (uint32_t bp = 0u; bp < 8u; ++bp) {
            const size_t o_b = (size_t)bp * 8192u + (size_t)q * 128u;
            const size_t s_b = (size_t)bp * 64u;
            const size_t c_b = (size_t)bp * 64u;
            q4_hmx_epi_u8s8_quad_half_ng1_f32_v81(out_g + o_b,         p->sc_wg + s_b,       sx_q4, g_q4 + c_b,       2048u, nt_q);
            q4_hmx_epi_u8s8_quad_half_ng1_f32_v81(out_g + o_b + 4096u, p->sc_wg + s_b + 32u, sx_q4, g_q4 + c_b + 32u, 2048u, nt_q);
            q4_hmx_epi_u8s8_quad_half_ng1_f32_v81(out_u + o_b,         p->sc_wu + s_b,       sx_q4, u_q4 + c_b,       2048u, nt_q);
            q4_hmx_epi_u8s8_quad_half_ng1_f32_v81(out_u + o_b + 4096u, p->sc_wu + s_b + 32u, sx_q4, u_q4 + c_b + 32u, 2048u, nt_q);
        }
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t lt = r0 + k;
            if (lt < cur_k) {
                float *gr = g_q4 + (size_t)k * 512u;
                float *ur = u_q4 + (size_t)k * 512u;
                q4_hvx_silu_mul_f32_v81(gr, ur, 512u);
                if (dn_fw64) {
                    q4_fwht64_apply_hvx(gr, 512u, p->w_down->flags, p->w_down->fwht_seed);
                }
                float sx_v = 0.0f;
                q4_hmx_quant_act_u8_nosum_v81(gr, 512u, u8_q4 + (size_t)k * 512u, &sx_v);
                p->sx_dn[slot][lt] = p->has_sg ? (sx_v * p->sg_slab[slot][lt]) : sx_v;
            } else {
                memset(u8_q4 + (size_t)k * 512u, 0x80, 512u);
                p->sx_dn[slot][lt] = 0.0f;
            }
        }
        q4_hmx_pack_act_quad_u8_v81(u8_q4, p->v_act_dn + (size_t)q * 128u, 512u);
    }
}

static inline void q4_sh_ws_dn_epi_slab(const q4_sh_ws_w8a8_pipe_t *p, uint32_t sl, uint32_t slot,
                                        uint32_t wid, uint32_t nw) {
    const uint32_t m0       = sl * 64u;
    const uint32_t cur_k    = (p->s_tok - m0 > 64u) ? 64u : (p->s_tok - m0);
    const uint32_t n_quads  = (cur_k + 3u) >> 2;
    const uint8_t *out_slot = p->v_out[1];
    float         *y_slab   = p->y_out + (size_t)m0 * 2048u;
    float         *y_q4     = p->ctx->worker_dq + (size_t)wid * 12288u; /* 4 x 2080 f32 (8320 B stride) */

    for (uint32_t q = wid; q < n_quads; q += nw) {
        const uint32_t r0    = q * 4u;
        const uint32_t nt_q  = (cur_k - r0 > 4u) ? 4u : (cur_k - r0);
        const float   *sx_q4 = &p->sx_dn[slot][r0];
        for (uint32_t bp = 0u; bp < 32u; ++bp) {
            const uint8_t *out_b = out_slot + (size_t)bp * 8192u + (size_t)q * 128u;
            const float   *sc_b  = p->sc_wd + (size_t)bp * 64u;
            float         *y_dst = y_q4 + (size_t)bp * 64u;
            q4_hmx_epi_u8s8_quad_half_ng1_f32_v81(out_b,         sc_b,       sx_q4, y_dst,       8320u, nt_q);
            q4_hmx_epi_u8s8_quad_half_ng1_f32_v81(out_b + 4096u, sc_b + 32u, sx_q4, y_dst + 32u, 8320u, nt_q);
        }
        for (uint32_t k = 0u; k < nt_q; ++k) {
            q4_hvx_memcpy_128b_v81(y_slab + (size_t)(r0 + k) * 2048u,
                                   y_q4 + (size_t)k * 2080u, 64u);
        }
    }
}

static void q4_sh_ws_w8a8_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_sh_ws_w8a8_pipe_t *p = (q4_sh_ws_w8a8_pipe_t *)arg;
    const uint32_t n_other  = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;

    /* 1x Setup: Full-K rescaled unpack of ALL 3 matrices with double-buffered uDMA ping-pong!
     * w_gate uses idle (v_wd, v_wu) 2x1 MiB; w_up uses 1x1 MiB v_wd (W4/W6) or 2x512 KiB v_wd split (Q8);
     * w_down uses idle (v_out[0], v_out[1]) 2x256 KiB! */
    q4_sh_ws_unpack_mat_k(p, p->w_gate,  8u, 2048u, p->tb_g, p->ish_g, p->udma_g, p->srcv_g,
                          p->v_wd, p->v_wu, 1024u * 1024u, p->v_wg, p->v_bg, p->sc_wg,
                          wid, nw, n_other, &seq);
    if ((size_t)16u * p->tb_u <= 1024u * 1024u) {
        q4_sh_ws_unpack_mat_k(p, p->w_up,    8u, 2048u, p->tb_u, p->ish_u, p->udma_u, p->srcv_u,
                              p->v_wd, NULL, 1024u * 1024u, p->v_wu, p->v_bu, p->sc_wu,
                              wid, nw, n_other, &seq);
    } else {
        q4_sh_ws_unpack_mat_k(p, p->w_up,    8u, 2048u, p->tb_u, p->ish_u, p->udma_u, p->srcv_u,
                              p->v_wd, p->v_wd + 524288u, 524288u, p->v_wu, p->v_bu, p->sc_wu,
                              wid, nw, n_other, &seq);
    }
    q4_sh_ws_unpack_mat_k(p, p->w_down, 32u,  512u, p->tb_d, p->ish_d, p->udma_d, p->srcv_d,
                          p->v_out[0], p->v_out[1], 256u * 1024u, p->v_wd, p->v_bd, p->sc_wd,
                          wid, nw, n_other, &seq);

    /* Prime slab 0 into v_act_gu[0] */
    q4_sh_ws_prelude_slab(p, 0u, 0u, wid, nw);
    if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

    /* Overlapped 2-HMX-submit/slab pipeline:
     *   Submit 1: ALL 8 gate + ALL 8 up (K=2048) -> v_out[0] || HVX down_epi(sl-1) from v_out[1]
     *   HVX mid:  L1D fused gate+up epi -> SiLU*u -> FWHT64 -> quant+pack v_act_dn (0 DDR!)
     *   Submit 2: ALL 32 down (K=512) -> v_out[1]            || HVX prelude(sl+1) -> v_act_gu[nxt] */
    for (uint32_t sl = 0u; sl < p->n_slabs; ++sl) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
        const uint32_t cur = sl & 1u;
        const uint32_t nxt = cur ^ 1u;
        int sub_rc = Q4_OK;

        if (wid == 0u) {
            q4_sh_ws_k_hmx_arg_t *ha = &p->hmx_args[0];
            ha->act_base   = p->v_act_gu[cur];
            ha->wgt0_base  = p->v_wg;
            ha->bias0_base = (const uint8_t *)p->v_bg;
            ha->wgt1_base  = p->v_wu;
            ha->bias1_base = (const uint8_t *)p->v_bu;
            ha->out_base   = p->v_out[0];
            ha->bp_cnt0    = 8u;
            ha->bp_cnt1    = 8u;
            ha->k_acc      = 2048u;
            ha->use_nop    = p->use_nop;
            sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_sh_ws_k_hmx_cb, ha);
        }
        if (sl > 0u) {
            q4_sh_ws_dn_epi_slab(p, sl - 1u, nxt, wid, nw);
        }
        if (wid == 0u) {
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
            if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
        }
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;

        q4_sh_ws_gu_epi_pack_dn(p, sl, cur, wid, nw);
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

        sub_rc = Q4_OK;
        if (wid == 0u) {
            q4_sh_ws_k_hmx_arg_t *ha = &p->hmx_args[1];
            ha->act_base   = p->v_act_dn;
            ha->wgt0_base  = p->v_wd;
            ha->bias0_base = (const uint8_t *)p->v_bd;
            ha->wgt1_base  = NULL;
            ha->bias1_base = NULL;
            ha->out_base   = p->v_out[1];
            ha->bp_cnt0    = 32u;
            ha->bp_cnt1    = 0u;
            ha->k_acc      = 512u;
            ha->use_nop    = p->use_nop;
            sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_sh_ws_k_hmx_cb, ha);
        }
        if (sl + 1u < p->n_slabs) {
            q4_sh_ws_prelude_slab(p, sl + 1u, nxt, wid, nw);
        }
        if (wid == 0u) {
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
            if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
        }
        if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
    }

    /* Drain final slab's w_down epilogue */
    q4_sh_ws_dn_epi_slab(p, p->n_slabs - 1u, (p->n_slabs - 1u) & 1u, wid, nw);
}

int q4_moe_eval_shared_ws_fused_w8a8(q4_engine_ctx_t *ctx,
                                     const q4_tensor_view_t *w_sg,
                                     const q4_tensor_view_t *w_gate,
                                     const q4_tensor_view_t *w_up,
                                     const q4_tensor_view_t *w_down,
                                     const float *x_in, uint32_t s_tok,
                                     uint32_t step_flags, float *y_shared_out) {
    if (!ctx || !w_gate || !w_gate->data || !w_up || !w_up->data ||
        !w_down || !w_down->data || !x_in || !y_shared_out) return 0;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) return 0;
    if (ctx->dma_busy_moe || ctx->hmx_i8_verified < 0 || !q4_session_hmx_available(ctx->sess)) return 0;
    if (s_tok <= 64u || s_tok > Q4_TWO_PASS_MAX_STOK) return 0;
    if (w_gate->layout_mode != Q4_LAYOUT_HVX_TILE32 || w_up->layout_mode != Q4_LAYOUT_HVX_TILE32 ||
        w_down->layout_mode != Q4_LAYOUT_HVX_TILE32) return 0;
    if (w_gate->k_cols != 2048u || w_gate->n_rows != 512u ||
        w_up->k_cols   != 2048u || w_up->n_rows   != 512u ||
        w_down->k_cols !=  512u || w_down->n_rows != 2048u) return 0;
    if (!q4_sh_t32_grp_chunk(w_gate->qtype) || !q4_sh_t32_grp_chunk(w_up->qtype) ||
        !q4_sh_t32_grp_chunk(w_down->qtype)) return 0;
    if (w_gate->fwht_block_size != w_up->fwht_block_size ||
        w_gate->fwht_seed != w_up->fwht_seed ||
        (w_gate->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) !=
            (w_up->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO))) return 0;
    if ((w_gate->fwht_block_size != 0u && w_gate->fwht_block_size != 64u) ||
        (w_down->fwht_block_size != 0u && w_down->fwht_block_size != 64u)) return 0;
    if (w_sg && w_sg->data && w_sg->fwht_block_size != 0u) return 0;
    if (!q4_can_tile32_slice(w_gate->qtype, w_gate->layout_mode, w_gate->data, 2048u, 0u, 2048u) ||
        !q4_can_tile32_slice(w_up->qtype,   w_up->layout_mode,   w_up->data,   2048u, 0u, 2048u) ||
        !q4_can_tile32_slice(w_down->qtype, w_down->layout_mode, w_down->data,  512u, 0u,  512u)) {
        return 0;
    }
    if ((((uintptr_t)x_in | (uintptr_t)y_shared_out) & 127u) != 0u) return 0;
    if (!ctx->worker_dq || !ctx->buf_qkvz || ctx->buf_qkvz_pool_elems < 8192u) return 0; /* >= 32 KiB */

    const size_t scr_b = 32u * 1024u;
    const uintptr_t q0 = (uintptr_t)ctx->buf_qkvz, q1 = q0 + scr_b;
    const uintptr_t x0 = (uintptr_t)x_in, x1 = x0 + (size_t)s_tok * 2048u * sizeof(float);
    const uintptr_t y0 = (uintptr_t)y_shared_out, y1 = y0 + (size_t)s_tok * 2048u * sizeof(float);
    if ((x0 < q1 && q0 < x1) || (y0 < q1 && q0 < y1)) return 0;

    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->overlay_base || vtcm->overlay_bytes < 4096u * 1024u) return 0;
    q4_sh_ws_w8a8_vtcm_layout_t vlay;
    if (!q4_sh_ws_w8a8_plan_vtcm(&vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes)) {
        return 0;
    }

    q4_vtcm_preload_drain(ctx);
    const uint64_t hmx_c0 = q4_read_pcycles();
    if (ctx->hmx_i8_verified == 0) {
        float se_err = 0.0f;
        uint32_t se_fmask = 0u;
        int src = q4_pipe_i8_selftest_vtcm_ex(ctx->sess, vtcm, &se_err, &se_fmask);
        if (src == Q4_OK && se_fmask == 0u) {
            ctx->hmx_i8_verified = 1;
        } else {
            ctx->hmx_i8_verified = -1;
            return 0;
        }
    }

    /* Slice 22 KiB L1D-hot scratch inside ctx->buf_qkvz (ZERO g_slab/u_slab/u8 DDR!). */
    uint8_t *dp         = (uint8_t *)ctx->buf_qkvz;
    float   *sc_wg      = (float   *)(dp +     0u); /* 2 KiB [8][64] */
    float   *sc_wu      = (float   *)(dp +  2048u); /* 2 KiB [8][64] */
    float   *sc_wd      = (float   *)(dp +  4096u); /* 8 KiB [32][64] */
    float   *sg_w       = (float   *)(dp + 12288u); /* 8 KiB [2048] */
    float   *sx_gu0     = (float   *)(dp + 20480u); /* 256 B [64] */
    float   *sx_gu1     = (float   *)(dp + 20736u); /* 256 B [64] */
    float   *sx_dn0     = (float   *)(dp + 20992u); /* 256 B [64] */
    float   *sx_dn1     = (float   *)(dp + 21248u); /* 256 B [64] */
    float   *sg_slab0   = (float   *)(dp + 21504u); /* 256 B [64] */
    float   *sg_slab1   = (float   *)(dp + 21760u); /* 256 B [64] (end=22,016 B <= 32 KiB!) */

    int has_sg = 0;
    if (w_sg && w_sg->data) {
        if (w_sg->qtype == Q4_QT_F32 && w_sg->scale_exp_bias == 0) {
            memcpy(sg_w, w_sg->data, 2048u * sizeof(float));
        } else if (w_sg->qtype == Q4_QT_F16 && w_sg->scale_exp_bias == 0) {
            const uint16_t *hp = (const uint16_t *)w_sg->data;
            for (uint32_t i = 0u; i < 2048u; ++i) sg_w[i] = q4_f16_to_f32_bits(hp[i]);
        } else if (w_sg->qtype == Q4_QT_BF16 && w_sg->scale_exp_bias == 0) {
            const uint16_t *bp = (const uint16_t *)w_sg->data;
            for (uint32_t i = 0u; i < 2048u; ++i) sg_w[i] = q4_bf16_to_f32_bits(bp[i]);
        } else {
            memset(sg_w, 0, 2048u * sizeof(float));
            (void)q4_tensor_load_f32(w_sg, sg_w, 2048u);
        }
        has_sg = 1;
    }

    q4_dma_ctx_t *dma = q4_session_dma(ctx->sess);
    const int g_ddr = q4_ptr_is_ddr(vtcm, w_gate->data);
    const int u_ddr = q4_ptr_is_ddr(vtcm, w_up->data);
    const int d_ddr = q4_ptr_is_ddr(vtcm, w_down->data);
    const int udma_ok = (dma && dma->udma_enabled) ? 1 : 0;

    q4_sh_ws_w8a8_pipe_t p;
    memset(&p, 0, sizeof(p));
    p.ctx          = ctx;
    p.dma          = dma;
    p.w_gate       = w_gate;
    p.w_up         = w_up;
    p.w_down       = w_down;
    p.x_in         = x_in;
    p.y_out        = y_shared_out;
    p.sg_w         = has_sg ? sg_w : NULL;
    p.v_wg         = vtcm->overlay_base + vlay.off_wg;
    p.v_wu         = vtcm->overlay_base + vlay.off_wu;
    p.v_wd         = vtcm->overlay_base + vlay.off_wd;
    p.v_bg         = (uint32_t *)(vtcm->overlay_base + vlay.off_bg);
    p.v_bu         = (uint32_t *)(vtcm->overlay_base + vlay.off_bu);
    p.v_bd         = (uint32_t *)(vtcm->overlay_base + vlay.off_bd);
    p.v_out[0]     = vtcm->overlay_base + vlay.off_out[0];
    p.v_out[1]     = vtcm->overlay_base + vlay.off_out[1];
    p.v_act_gu[0]  = vtcm->overlay_base + vlay.off_act_gu;
    p.v_act_gu[1]  = vtcm->overlay_base + vlay.off_act_gu_hi;
    p.v_act_dn     = vtcm->overlay_base + vlay.off_act_dn;
    p.sx_gu[0]     = sx_gu0;
    p.sx_gu[1]     = sx_gu1;
    p.sx_dn[0]     = sx_dn0;
    p.sx_dn[1]     = sx_dn1;
    p.sg_slab[0]   = sg_slab0;
    p.sg_slab[1]   = sg_slab1;
    p.sc_wg        = sc_wg;
    p.sc_wu        = sc_wu;
    p.sc_wd        = sc_wd;
    p.s_tok        = s_tok;
    p.n_slabs      = (s_tok + 63u) >> 6;
    p.tb_g         = q4_tile32_bytes(w_gate->qtype, 2048u);
    p.tb_u         = q4_tile32_bytes(w_up->qtype,   2048u);
    p.tb_d         = q4_tile32_bytes(w_down->qtype,  512u);
    p.ish_g        = q4_exp2_neg(w_gate->scale_exp_bias);
    p.ish_u        = q4_exp2_neg(w_up->scale_exp_bias);
    p.ish_d        = q4_exp2_neg(w_down->scale_exp_bias);
    p.has_sg       = has_sg;
    p.udma_g       = (udma_ok && g_ddr && ((2u * p.tb_g) & 127u) == 0u) ? 1 : 0;
    p.udma_u       = (udma_ok && u_ddr && ((2u * p.tb_u) & 127u) == 0u) ? 1 : 0;
    p.udma_d       = (udma_ok && d_ddr && ((2u * p.tb_d) & 127u) == 0u) ? 1 : 0;
    p.srcv_g       = g_ddr ? 0 : 1;
    p.srcv_u       = u_ddr ? 0 : 1;
    p.srcv_d       = d_ddr ? 0 : 1;
    p.use_nop      = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    p.hmx_err      = Q4_OK;
    q4_submk_barrier_init(&p.bar);

    if (q4_session_n_workers(ctx->sess) > 1u) {
        q4_pool_dispatch(ctx->sess, q4_sh_ws_w8a8_worker, &p);
    } else {
        q4_sh_ws_w8a8_worker(&p, 0u, 1u);
    }
    if (p.udma_g || p.udma_u || p.udma_d) {
        (void)q4_dma_wait_all(dma);
    }
    ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
    return (p.hmx_err == Q4_OK) ? 1 : 0;
}
#else
static inline void q4_sh_u8_quant_full_ref(float *v, uint32_t n) {
    float amax = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        float a = fabsf(v[i]);
        if (a > amax) amax = a;
    }
    const float sx  = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        int q = (int)lrintf(v[i] * inv);
        if (q < -127) q = -127;
        if (q >  127) q =  127;
        v[i] = (float)q * sx;
    }
}

int q4_moe_eval_shared_ws_fused_w8a8(q4_engine_ctx_t *ctx,
                                     const q4_tensor_view_t *w_sg,
                                     const q4_tensor_view_t *w_gate,
                                     const q4_tensor_view_t *w_up,
                                     const q4_tensor_view_t *w_down,
                                     const float *x_in, uint32_t s_tok,
                                     uint32_t step_flags, float *y_shared_out) {
    if (!ctx || !w_gate || !w_gate->data || !w_up || !w_up->data ||
        !w_down || !w_down->data || !x_in || !y_shared_out) return 0;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) return 0;
    if (s_tok <= 64u || s_tok > Q4_TWO_PASS_MAX_STOK) return 0;
    if (w_gate->layout_mode != Q4_LAYOUT_HVX_TILE32 || w_up->layout_mode != Q4_LAYOUT_HVX_TILE32 ||
        w_down->layout_mode != Q4_LAYOUT_HVX_TILE32) return 0;
    if (w_gate->k_cols != 2048u || w_gate->n_rows != 512u ||
        w_up->k_cols   != 2048u || w_up->n_rows   != 512u ||
        w_down->k_cols !=  512u || w_down->n_rows != 2048u) return 0;
    if (!q4_sh_t32_grp_chunk(w_gate->qtype) || !q4_sh_t32_grp_chunk(w_up->qtype) ||
        !q4_sh_t32_grp_chunk(w_down->qtype)) return 0;
    if (w_gate->fwht_block_size != w_up->fwht_block_size ||
        w_gate->fwht_seed != w_up->fwht_seed ||
        (w_gate->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) !=
            (w_up->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO))) return 0;
    if ((w_gate->fwht_block_size != 0u && w_gate->fwht_block_size != 64u) ||
        (w_down->fwht_block_size != 0u && w_down->fwht_block_size != 64u)) return 0;
    if (w_sg && w_sg->data && w_sg->fwht_block_size != 0u) return 0;
    q4_sh_ws_w8a8_vtcm_layout_t vlay;
    if (!q4_sh_ws_w8a8_plan_vtcm(&vlay, (uintptr_t)0x00018000u, 8096u * 1024u)) return 0;

    float *wg = (float *)malloc((size_t)512u * 2048u * sizeof(float));
    float *wu = (float *)malloc((size_t)512u * 2048u * sizeof(float));
    float *wd = (float *)malloc((size_t)2048u * 512u * sizeof(float));
    if (!wg || !wu || !wd) { free(wg); free(wu); free(wd); return 0; }
    for (uint32_t r = 0u; r < 512u; ++r) {
        (void)q4_dequant_row_ref(w_gate->qtype, w_gate->layout_mode, w_gate->flags & Q4_QMODE_MASK,
                                 w_gate->scale_exp_bias, w_gate->data, w_gate->plane_off,
                                 r, 2048u, wg + (size_t)r * 2048u);
        (void)q4_dequant_row_ref(w_up->qtype, w_up->layout_mode, w_up->flags & Q4_QMODE_MASK,
                                 w_up->scale_exp_bias, w_up->data, w_up->plane_off,
                                 r, 2048u, wu + (size_t)r * 2048u);
    }
    for (uint32_t r = 0u; r < 2048u; ++r) {
        (void)q4_dequant_row_ref(w_down->qtype, w_down->layout_mode, w_down->flags & Q4_QMODE_MASK,
                                 w_down->scale_exp_bias, w_down->data, w_down->plane_off,
                                 r, 512u, wd + (size_t)r * 512u);
    }
    float sg_w[2048];
    const int has_sg = (w_sg && w_sg->data) ? 1 : 0;
    if (has_sg) {
        if (w_sg->qtype == Q4_QT_F32 && w_sg->scale_exp_bias == 0) {
            memcpy(sg_w, w_sg->data, 2048u * sizeof(float));
        } else if (w_sg->qtype == Q4_QT_F16 && w_sg->scale_exp_bias == 0) {
            const uint16_t *hp = (const uint16_t *)w_sg->data;
            for (uint32_t i = 0u; i < 2048u; ++i) sg_w[i] = q4_f16_to_f32_bits(hp[i]);
        } else if (w_sg->qtype == Q4_QT_BF16 && w_sg->scale_exp_bias == 0) {
            const uint16_t *bp = (const uint16_t *)w_sg->data;
            for (uint32_t i = 0u; i < 2048u; ++i) sg_w[i] = q4_bf16_to_f32_bits(bp[i]);
        } else {
            memset(sg_w, 0, sizeof(sg_w));
            (void)q4_tensor_load_f32(w_sg, sg_w, 2048u);
        }
    }

    float xq[2048], act[512];
    for (uint32_t t = 0u; t < s_tok; ++t) {
        const float *xt = x_in + (size_t)t * 2048u;
        float sg = 1.0f;
        if (has_sg) {
            float dp = 0.0f;
            for (uint32_t k = 0u; k < 2048u; ++k) dp += sg_w[k] * xt[k];
            sg = 1.0f / (1.0f + expf(-dp));
        }
        memcpy(xq, xt, 2048u * sizeof(float));
        if (w_gate->fwht_block_size == 64u) {
            (void)q4_fwht_apply_ref(xq, 2048u, 64u, w_gate->flags, w_gate->fwht_seed);
        }
        q4_sh_u8_quant_full_ref(xq, 2048u);
        for (uint32_t r = 0u; r < 512u; ++r) {
            const float *wgr = wg + (size_t)r * 2048u;
            const float *wur = wu + (size_t)r * 2048u;
            float ag = 0.0f, au = 0.0f;
            for (uint32_t k = 0u; k < 2048u; ++k) { ag += xq[k] * wgr[k]; au += xq[k] * wur[k]; }
            act[r] = (ag / (1.0f + expf(-ag))) * au;
        }
        if (w_down->fwht_block_size == 64u) {
            (void)q4_fwht_apply_ref(act, 512u, 64u, w_down->flags, w_down->fwht_seed);
        }
        q4_sh_u8_quant_full_ref(act, 512u);
        for (uint32_t i = 0u; i < 512u; ++i) act[i] *= sg;
        float *yo = y_shared_out + (size_t)t * 2048u;
        for (uint32_t r = 0u; r < 2048u; ++r) {
            const float *wdr = wd + (size_t)r * 512u;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < 512u; ++k) acc += act[k] * wdr[k];
            yo[r] = acc;
        }
    }
    free(wg); free(wu); free(wd);
    return 1;
}
#endif

void q4_linear_ws_f32_cached(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                             const float *X, uint32_t s_tok,
                             uint32_t row_start, uint32_t row_count,
                             uint32_t flags, float *Y, uint32_t y_stride,
                             q4_fitq_ws_act_t *ws_act, q4_t32_ws_u8_act_t *t32_act) {
    if (!ctx || !W || !W->data || !X || !Y || row_count == 0u || s_tok == 0u) return;

    const uint32_t max_ck = (ctx->max_batch_k > 0u && ctx->max_batch_k <= Q4_MAX_BATCH_K)
                            ? ctx->max_batch_k : Q4_MAX_BATCH_K;
    if (s_tok <= max_ck) {
        if (ws_act) ws_act->valid = 0u;
        if (t32_act) t32_act->valid = 0u;
        q4_linear_f32(ctx, W, X, s_tok, row_start, row_count, flags, Y, y_stride);
        return;
    }

    /* Fast path: single-slab weight-stationary FITQ-t4 W8A16 Deep-HMX across all s_tok <= 2048! */
    if (W->layout_mode == Q4_LAYOUT_HVX_FITQ32 && W->qtype == Q4_QT_HVX_FITQ_T4 &&
        (flags & Q4_STEP_FLAG_USE_HMX) && !(flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
        W->k_cols >= 128u && W->k_cols <= 4096u && (W->k_cols & 63u) == 0u &&
        (row_start & 511u) == 0u && row_count >= 512u && (row_count & 511u) == 0u) {
        if (s_tok <= Q4_TWO_PASS_MAX_STOK &&
            q4_linear_fitq_t4_hmx_w8a16_ws_slab(ctx, W, X, s_tok, row_start, row_count,
                                                flags, Y, y_stride, ws_act, 1)) {
            if (t32_act) t32_act->valid = 0u;
            return;
        }
        /* Multi-slab fallback if s_tok > 2048 or pool_b < act_tot_b (e.g. K=4096 @ s_tok=2048 -> 2x1024) */
        if (ws_act) ws_act->valid = 0u;
        if (t32_act) t32_act->valid = 0u;
        const size_t pool_b  = ctx->buf_qkvz_pool_elems * sizeof(float);
        const uint32_t m_blk = ((W->k_cols & 127u) == 0u) ? 64u : 32u;
        uint32_t max_m_fit   = (uint32_t)(pool_b / ((size_t)64u * W->k_cols));
        const uint32_t cap_m = Q4_TWO_PASS_MAX_STOK / m_blk;
        if (max_m_fit > cap_m) max_m_fit = cap_m;
        if (m_blk == 32u) max_m_fit &= ~1u;
        if (max_m_fit * m_blk >= 192u) { /* >= 192 tokens -> worthwhile WS slab */
            const uint32_t slab_max_tok = max_m_fit * m_blk;
            uint32_t off = 0u;
            int all_ok = 1;
            while (off < s_tok) {
                uint32_t rem = s_tok - off;
                if (rem <= max_ck) {
                    q4_linear_f32(ctx, W, X + (size_t)off * W->k_cols, rem,
                                  row_start, row_count, flags, Y + (size_t)off * y_stride, y_stride);
                    off += rem;
                } else {
                    uint32_t st = (rem > slab_max_tok) ? slab_max_tok : rem;
                    if (!q4_linear_fitq_t4_hmx_w8a16_ws_slab(ctx, W, X + (size_t)off * W->k_cols, st,
                                                            row_start, row_count, flags,
                                                            Y + (size_t)off * y_stride, y_stride,
                                                            NULL, 0)) {
                        all_ok = 0;
                        break;
                    }
                    off += st;
                }
            }
            if (all_ok) return;
            /* If slab failed mid-way, complete remaining tokens via chunked path */
            for (; off < s_tok; off += max_ck) {
                uint32_t st = (s_tok - off > max_ck) ? max_ck : (s_tok - off);
                q4_linear_f32(ctx, W, X + (size_t)off * W->k_cols, st,
                              row_start, row_count, flags, Y + (size_t)off * y_stride, y_stride);
            }
            return;
        }
    }

    if (ws_act) ws_act->valid = 0u;
    /* Wave 3D (W3D-2b): True WS W8A8 64xK (54.8 TOPS) TILE32 slab WITH shared t32_act reuse! */
    if (W->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        (flags & Q4_STEP_FLAG_USE_HMX) && !(flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
        s_tok > max_ck && s_tok <= Q4_TWO_PASS_MAX_STOK && (row_count & 63u) == 0u &&
        q4_linear_ws_tile32_hmx_u8s8(ctx, W, X, s_tok, row_start, row_count, flags, Y, y_stride, t32_act)) {
        return;
    }
    if (t32_act) t32_act->valid = 0u;
    /* Wave 3A (R1 + P1): True WS Scaled-FP16 Deep-HMX for P12_BF16 / BF16 (PLE_KEY, PLE_VALUE)! */
    if ((W->qtype == Q4_QT_HVX_P12_BF16 || W->qtype == Q4_QT_BF16) &&
        (flags & Q4_STEP_FLAG_USE_HMX) && !(flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
        s_tok > max_ck && s_tok <= Q4_TWO_PASS_MAX_STOK && (row_count & 63u) == 0u &&
        q4_linear_ws_bf16_p12_hmx(ctx, W, X, s_tok, row_start, row_count, flags, Y, y_stride, NULL, NULL)) {
        return;
    }
#ifdef __hexagon__
    /* #1037: Accelerate non-FITQ TILE32 & P12 dense matrices in Wave-13C OP=25/26!
     *   - fwht==0: pass s_tok directly to HMX i8/P12 (whole_pinned_vtcm 1x uDMA for <=2.12 MiB
     *     k_proj/v_proj/shared_* + max_nm=4 128-tok passes for ssm_out/o_proj/router -> -50% reloads!)
     *   - fwht==64: rotate into idle buf_qkvz (10 MiB, 0 overlap) or buf_fwht_rot in >=128-tok slabs
     *     so both whole_pinned_vtcm (shared_*) and 128-tok HMX passes (ssm_out/o_proj) run with 0 malloc! */
    if ((flags & Q4_STEP_FLAG_USE_HMX) && !(flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
        W->layout_mode != Q4_LAYOUT_HVX_FITQ32 && W->layout_mode != Q4_LAYOUT_HVX_FITQ2_32 &&
        s_tok > max_ck && (row_count & 63u) == 0u) {
        if (W->fwht_block_size == 0u) {
            if (q4_linear_try_hmx_i8_64c(ctx, W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK,
                                         W->scale_exp_bias, W->data, W->plane_off, W->k_cols,
                                         row_start, row_count, X, s_tok, flags, Y, y_stride)) {
                return;
            }
            if (q4_linear_try_hmx_bf16_p12(ctx, W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK,
                                           W->scale_exp_bias, W->data, W->plane_off, W->k_cols,
                                           row_start, row_count, X, s_tok, flags, Y, y_stride)) {
                return;
            }
        } else if (W->fwht_block_size == 64u && (W->k_cols & 63u) == 0u) {
            float *rot_buf = NULL;
            size_t rot_cap = 0u;
            if (ctx->buf_qkvz && ctx->buf_qkvz_pool_elems >= (size_t)Q4_MAX_BATCH_K * W->k_cols) {
                const uintptr_t q0 = (uintptr_t)ctx->buf_qkvz;
                const uintptr_t q1 = q0 + ctx->buf_qkvz_pool_elems * sizeof(float);
                const uintptr_t x0 = (uintptr_t)X;
                const uintptr_t x1 = x0 + (size_t)s_tok * W->k_cols * sizeof(float);
                const uintptr_t y0 = (uintptr_t)Y;
                const uintptr_t y1 = y0 + (size_t)s_tok * y_stride * sizeof(float);
                if (!(x0 < q1 && q0 < x1) && !(y0 < q1 && q0 < y1)) {
                    rot_buf = ctx->buf_qkvz;
                    rot_cap = ctx->buf_qkvz_pool_elems;
                }
            }
            if (!rot_buf && ctx->buf_fwht_rot &&
                ctx->buf_fwht_cap_elems >= (size_t)Q4_MAX_BATCH_K * W->k_cols) {
                rot_buf = ctx->buf_fwht_rot;
                rot_cap = ctx->buf_fwht_cap_elems;
            }
            if (rot_buf && ((uintptr_t)rot_buf & 127u) == 0u) {
                uint32_t slab_tok = (uint32_t)(rot_cap / W->k_cols);
                slab_tok &= ~(Q4_MAX_BATCH_K - 1u);
                if (slab_tok < Q4_MAX_BATCH_K) slab_tok = Q4_MAX_BATCH_K;
                if (slab_tok > Q4_TWO_PASS_MAX_STOK) slab_tok = Q4_TWO_PASS_MAX_STOK;
                uint32_t off = 0u;
                int all_hmx = 1;
                while (off < s_tok) {
                    const uint32_t st = (s_tok - off > slab_tok) ? slab_tok : (s_tok - off);
                    const uint32_t nblks = (uint32_t)(((size_t)st * W->k_cols) >> 6);
                    if (nblks >= 64u && q4_session_n_workers(ctx->sess) > 1u) {
                        q4_fwht64_job_t fj = { X + (size_t)off * W->k_cols, rot_buf,
                                               nblks, W->flags, W->fwht_seed };
                        q4_pool_dispatch(ctx->sess, q4_fwht64_worker, &fj);
                    } else {
                        memcpy(rot_buf, X + (size_t)off * W->k_cols, (size_t)st * W->k_cols * sizeof(float));
                        q4_fwht64_apply_hvx(rot_buf, (uint32_t)((size_t)st * W->k_cols),
                                            W->flags, W->fwht_seed);
                    }
                    int ok = q4_linear_try_hmx_i8_64c(ctx, W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK,
                                                      W->scale_exp_bias, W->data, W->plane_off, W->k_cols,
                                                      row_start, row_count, rot_buf, st, flags,
                                                      Y + (size_t)off * y_stride, y_stride);
                    if (!ok) {
                        ok = q4_linear_try_hmx_bf16_p12(ctx, W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK,
                                                        W->scale_exp_bias, W->data, W->plane_off, W->k_cols,
                                                        row_start, row_count, rot_buf, st, flags,
                                                        Y + (size_t)off * y_stride, y_stride);
                    }
                    if (!ok) { all_hmx = 0; break; }
                    off += st;
                }
                if (all_hmx) return;
                for (; off < s_tok; off += max_ck) {
                    const uint32_t st = (s_tok - off > max_ck) ? max_ck : (s_tok - off);
                    q4_linear_f32(ctx, W, X + (size_t)off * W->k_cols, st,
                                  row_start, row_count, flags, Y + (size_t)off * y_stride, y_stride);
                }
                return;
            }
        }
    }
#endif
    for (uint32_t off = 0u; off < s_tok; off += max_ck) {
        const uint32_t st = (s_tok - off > max_ck) ? max_ck : (s_tok - off);
        q4_linear_f32(ctx, W, X + (size_t)off * W->k_cols, st,
                      row_start, row_count, flags, Y + (size_t)off * y_stride, y_stride);
    }
}

void q4_linear_ws_f32_ex(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                         const float *X, uint32_t s_tok,
                         uint32_t row_start, uint32_t row_count,
                         uint32_t flags, float *Y, uint32_t y_stride,
                         q4_fitq_ws_act_t *ws_act) {
    q4_linear_ws_f32_cached(ctx, W, X, s_tok, row_start, row_count, flags, Y, y_stride, ws_act, NULL);
}

void q4_linear_ws_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                      const float *X, uint32_t s_tok,
                      uint32_t row_start, uint32_t row_count,
                      uint32_t flags, float *Y, uint32_t y_stride) {
    q4_linear_ws_f32_cached(ctx, W, X, s_tok, row_start, row_count, flags, Y, y_stride, NULL, NULL);
}

void q4_linear_ws_bf16_p12_ex(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                              const float *X, uint32_t s_tok,
                              uint32_t row_start, uint32_t row_count,
                              uint32_t step_flags, float *Y, uint32_t y_stride,
                              q4_bf16_ws_act_t *ws_act) {
    if (!q4_linear_ws_bf16_p12_hmx(ctx, W, X, s_tok, row_start, row_count,
                                   step_flags, Y, y_stride, ws_act, NULL)) {
        q4_linear_ws_f32(ctx, W, X, s_tok, row_start, row_count, step_flags, Y, y_stride);
    }
}

int q4_linear_ws_bf16_p12_ple_gate(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                   const float *X, uint32_t s_tok,
                                   uint32_t step_flags, q4_bf16_ws_act_t *ws_act,
                                   const q4_ple_gate_acc_t *ple_acc) {
    if (!ple_acc || !ple_acc->q_eff_f16 || !ple_acc->ss_h || !ple_acc->dot_h || ple_acc->s_tok < s_tok) return 0;
    if (!W || W->n_rows != 8192u || W->k_cols != 2048u) return 0;
    return q4_linear_ws_bf16_p12_hmx(ctx, W, X, s_tok, 0u, 8192u, step_flags,
                                     NULL, 0u, ws_act, ple_acc);
}

void q4_linear_pair_ws_f32(q4_engine_ctx_t *ctx,
                           const q4_tensor_view_t *W0, uint32_t rows0, float *Y0, uint32_t ys0,
                           const q4_tensor_view_t *W1, uint32_t rows1, float *Y1, uint32_t ys1,
                           const float *X, uint32_t s_tok, uint32_t flags) {
    if (!ctx || !W0 || !W1 || !X || !Y0 || !Y1 || s_tok == 0u) return;
    const uint32_t max_ck = (ctx->max_batch_k > 0u && ctx->max_batch_k <= Q4_MAX_BATCH_K)
                            ? ctx->max_batch_k : Q4_MAX_BATCH_K;
    if (s_tok <= max_ck) {
        q4_linear_pair_shared_x(ctx, W0, rows0, Y0, ys0, W1, rows1, Y1, ys1, X, s_tok, flags);
        return;
    }
    const int w0_fitq = (W0->layout_mode == Q4_LAYOUT_HVX_FITQ32 && W0->qtype == Q4_QT_HVX_FITQ_T4);
    const int w1_fitq = (W1->layout_mode == Q4_LAYOUT_HVX_FITQ32 && W1->qtype == Q4_QT_HVX_FITQ_T4);
    if ((w0_fitq || w1_fitq) &&
        (flags & Q4_STEP_FLAG_USE_HMX) && !(flags & Q4_STEP_FLAG_REF_C_KERNELS)) {
        q4_fitq_ws_act_t ws_act;
        memset(&ws_act, 0, sizeof(ws_act));
        q4_fitq_ws_act_t *act_ptr = (w0_fitq && w1_fitq) ? &ws_act : NULL;
        q4_linear_ws_f32_ex(ctx, W0, X, s_tok, 0u, rows0, flags, Y0, ys0, act_ptr);
        q4_linear_ws_f32_ex(ctx, W1, X, s_tok, 0u, rows1, flags, Y1, ys1, act_ptr);
        return;
    }
    /* Drop 2C (G1 + S1): Paired TILE32 WS W8A8 64xK (shared_gate+up, k+v) with 1x shared act pre-pack! */
    if (!w0_fitq && !w1_fitq &&
        W0->layout_mode == Q4_LAYOUT_HVX_TILE32 && W1->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        (flags & Q4_STEP_FLAG_USE_HMX) && !(flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
        s_tok <= Q4_TWO_PASS_MAX_STOK && (rows0 & 63u) == 0u && (rows1 & 63u) == 0u) {
        q4_t32_ws_u8_act_t u8_act;
        memset(&u8_act, 0, sizeof(u8_act));
        if (q4_linear_ws_tile32_hmx_u8s8(ctx, W0, X, s_tok, 0u, rows0, flags, Y0, ys0, &u8_act)) {
            if (!q4_linear_ws_tile32_hmx_u8s8(ctx, W1, X, s_tok, 0u, rows1, flags, Y1, ys1, &u8_act)) {
                q4_linear_ws_f32(ctx, W1, X, s_tok, 0u, rows1, flags, Y1, ys1);
            }
            return;
        }
    }
    /* Wave 3A (P1): Paired P12_BF16 / BF16 WS Scaled-FP16 Deep-HMX (PLE_KEY + PLE_VALUE) with 1x act pack! */
    if (!w0_fitq && !w1_fitq &&
        (W0->qtype == Q4_QT_HVX_P12_BF16 || W0->qtype == Q4_QT_BF16) &&
        (W1->qtype == Q4_QT_HVX_P12_BF16 || W1->qtype == Q4_QT_BF16) &&
        (flags & Q4_STEP_FLAG_USE_HMX) && !(flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
        s_tok <= Q4_TWO_PASS_MAX_STOK && (rows0 & 63u) == 0u && (rows1 & 63u) == 0u) {
        q4_bf16_ws_act_t bf_act;
        memset(&bf_act, 0, sizeof(bf_act));
        if (q4_linear_ws_bf16_p12_hmx(ctx, W0, X, s_tok, 0u, rows0, flags, Y0, ys0, &bf_act, NULL)) {
            if (!q4_linear_ws_bf16_p12_hmx(ctx, W1, X, s_tok, 0u, rows1, flags, Y1, ys1, &bf_act, NULL)) {
                q4_linear_ws_f32(ctx, W1, X, s_tok, 0u, rows1, flags, Y1, ys1);
            }
            return;
        }
    }
#ifdef __hexagon__
    /* #1037: Non-FITQ paired TILE32/FNT fallback: 128-tok HMX chunks with shared act_crot reuse_act=1. */
    if (!w0_fitq && !w1_fitq && max_ck <= Q4_MAX_BATCH_K &&
        W0->layout_mode != Q4_LAYOUT_HVX_FITQ2_32 && W1->layout_mode != Q4_LAYOUT_HVX_FITQ2_32 &&
        (flags & Q4_STEP_FLAG_USE_HMX) && !(flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
        (rows0 & 63u) == 0u && (rows1 & 63u) == 0u &&
        W0->k_cols == W1->k_cols && W0->k_cols <= 2048u &&
        W0->fwht_block_size == W1->fwht_block_size && W0->fwht_seed == W1->fwht_seed &&
        (W0->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) ==
            (W1->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) &&
        (W0->fwht_block_size == 0u ||
         (ctx->buf_fwht_rot && ctx->buf_fwht_cap_elems >= (size_t)Q4_MAX_BATCH_K * W0->k_cols))) {
        uint32_t off = 0u;
        int all_ok = 1;
        while (off < s_tok) {
            const uint32_t st = (s_tok - off > Q4_MAX_BATCH_K) ? Q4_MAX_BATCH_K : (s_tok - off);
            int rot_owned = 0;
            float *x_rot = q4_get_fwht_rot(ctx, X + (size_t)off * W0->k_cols, st, W0->k_cols,
                                           W0->fwht_block_size, W0->flags, W0->fwht_seed, flags, &rot_owned);
            const float *x_u = x_rot ? x_rot : (X + (size_t)off * W0->k_cols);
            int ok = q4_linear_try_hmx_i8_64c_ex(ctx, W0->qtype, W0->layout_mode, W0->flags & Q4_QMODE_MASK,
                                                 W0->scale_exp_bias, W0->data, W0->plane_off, W0->k_cols,
                                                 0u, rows0, x_u, st, flags, Y0 + (size_t)off * ys0, ys0, 0);
            if (ok) {
                const uint32_t kc0 = (W0->layout_mode == Q4_LAYOUT_HVX_TRELLIS32 && q4_qtype_is_fnt_i8(W0->qtype)) ? 512u : 64u;
                const uint32_t kc1 = (W1->layout_mode == Q4_LAYOUT_HVX_TRELLIS32 && q4_qtype_is_fnt_i8(W1->qtype)) ? 512u : 64u;
                const int reuse_a = (kc0 == kc1 && (rows0 & 63u) == 0u) ? 1 : 0;
                if (!q4_linear_try_hmx_i8_64c_ex(ctx, W1->qtype, W1->layout_mode, W1->flags & Q4_QMODE_MASK,
                                                 W1->scale_exp_bias, W1->data, W1->plane_off, W1->k_cols,
                                                 0u, rows1, x_u, st, flags, Y1 + (size_t)off * ys1, ys1, reuse_a)) {
                    q4_linear_ws_f32(ctx, W1, X + (size_t)off * W1->k_cols, st, 0u, rows1, flags,
                                     Y1 + (size_t)off * ys1, ys1);
                }
            }
            if (rot_owned) free(x_rot);
            if (!ok) { all_ok = 0; break; }
            off += st;
        }
        if (all_ok) return;
        for (; off < s_tok; off += max_ck) {
            const uint32_t st = (s_tok - off > max_ck) ? max_ck : (s_tok - off);
            q4_linear_pair_shared_x(ctx, W0, rows0, Y0 + (size_t)off * ys0, ys0,
                                    W1, rows1, Y1 + (size_t)off * ys1, ys1,
                                    X + (size_t)off * W0->k_cols, st, flags);
        }
        return;
    }
#endif
    for (uint32_t off = 0u; off < s_tok; off += max_ck) {
        const uint32_t st = (s_tok - off > max_ck) ? max_ck : (s_tok - off);
        q4_linear_pair_shared_x(ctx, W0, rows0, Y0 + (size_t)off * ys0, ys0,
                                W1, rows1, Y1 + (size_t)off * ys1, ys1,
                                X + (size_t)off * W0->k_cols, st, flags);
    }
}

/* Wave 3C-2 (G-IN): Paired FITQ-t4 WS W8A8 emitting FP16 directly into non-pow2-strided buffers!
 * Returns 1 iff BOTH W0 & W1 completed via WS FITQ-t4 FP16 (0 => caller runs FP32 fallback!). */
int q4_linear_pair_ws_fitq_f16_ex(q4_engine_ctx_t *ctx,
                                  const q4_tensor_view_t *W0, uint32_t rows0,
                                  uint16_t *Y0_f16, uint32_t ys0_h,
                                  const q4_tensor_view_t *W1, uint32_t rows1,
                                  uint16_t *Y1_f16, uint32_t ys1_h,
                                  const float *X, uint32_t s_tok, uint32_t flags) {
    if (!ctx || !W0 || !W1 || !X || !Y0_f16 || !Y1_f16) return 0;
    if (!(flags & Q4_STEP_FLAG_USE_HMX) || (flags & Q4_STEP_FLAG_REF_C_KERNELS)) return 0;
    if (s_tok <= Q4_MAX_BATCH_K || s_tok > Q4_TWO_PASS_MAX_STOK) return 0;
    if (W0->layout_mode != Q4_LAYOUT_HVX_FITQ32 || W0->qtype != Q4_QT_HVX_FITQ_T4 ||
        W1->layout_mode != Q4_LAYOUT_HVX_FITQ32 || W1->qtype != Q4_QT_HVX_FITQ_T4) return 0;
    if (W0->k_cols != W1->k_cols) return 0;
    q4_fitq_ws_act_t ws_act;
    memset(&ws_act, 0, sizeof(ws_act));
    if (!q4_linear_fitq_t4_hmx_w8a16_ws_slab_ex(ctx, W0, X, s_tok, 0u, rows0,
                                               flags, NULL, Y0_f16, ys0_h, &ws_act, 1)) {
        return 0;
    }
    if (!q4_linear_fitq_t4_hmx_w8a16_ws_slab_ex(ctx, W1, X, s_tok, 0u, rows1,
                                               flags, NULL, Y1_f16, ys1_h, &ws_act, 1)) {
        return 0;
    }
    return 1;
}

static __attribute__((noinline)) void q4_linear_pair_fitq_f32(
    q4_engine_ctx_t *ctx,
    const q4_tensor_view_t *W0, uint32_t rows0, float *Y0, uint32_t ys0,
    const q4_tensor_view_t *W1, uint32_t rows1, float *Y1, uint32_t ys1,
    const float *X, uint32_t batch_k, uint32_t flags) {
    q4_fitq_mat_hdr_t h0 __attribute__((aligned(128)));
    q4_fitq_mat_hdr_t h1 __attribute__((aligned(128)));
    const int ok_h0 = (q4_fitq_read_validate_hdr(W0->data, q4_fitq_max_bytes(W0),
                                                 W0->n_rows, W0->k_cols, &h0) == Q4_OK);
    const int ok_h1 = (q4_fitq_read_validate_hdr(W1->data, q4_fitq_max_bytes(W1),
                                                 W1->n_rows, W1->k_cols, &h1) == Q4_OK);
    int same_in = 0;
    if (ok_h0 && ok_h1 && h0.rot_in == h1.rot_in &&
        (h0.flags & Q4_FITQ_FLAG_IN_SIGNS) == (h1.flags & Q4_FITQ_FLAG_IN_SIGNS)) {
        if (!(h0.flags & Q4_FITQ_FLAG_IN_SIGNS)) {
            same_in = 1;
        } else {
            int can_cmp = 1;
#ifdef __hexagon__
            q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
            can_cmp = (q4_ptr_is_ddr(vtcm, W0->data) && q4_ptr_is_ddr(vtcm, W1->data)) ? 1 : 0;
#endif
            if (can_cmp && memcmp(W0->data + h0.insign_off, W1->data + h1.insign_off,
                                  W0->k_cols >> 3) == 0) {
                same_in = 1;
            }
        }
    }

    if ((flags & Q4_STEP_FLAG_USE_HMX) && !(flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
        batch_k >= 4u && batch_k <= Q4_MAX_BATCH_K) {
        q4_fitq_hmx_act_cache_t ac;
        memset(&ac, 0, sizeof(ac));
        if (q4_linear_fitq_t4_hmx_w8a16(ctx, W0, X, batch_k, 0u, rows0, flags, Y0, ys0, &ac, 0)) {
            const int reuse1 = (same_in && ac.valid && h0.c256 == h1.c256) ? 1 : 0;
            if (!q4_linear_fitq_t4_hmx_w8a16(ctx, W1, X, batch_k, 0u, rows1, flags, Y1, ys1, &ac, reuse1)) {
                q4_linear_fitq_decode_f32(ctx, W1, X, batch_k, 0u, rows1, flags, Y1, ys1, NULL, NULL, NULL);
            }
#ifndef __hexagon__
            free(ac.host_act_arena);
#endif
            return;
        }
#ifndef __hexagon__
        free(ac.host_act_arena);
#endif
    }

    /* Decode shared-activation reuse (1x FWHT-512 + INT8 quant across W0 & W1!). */
    const uint32_t K = W0->k_cols;
    if (same_in && batch_k <= ctx->act_q8_cap_k &&
        ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf && ctx->worker_dq && K <= 12288u) {
        const int use_ref = (flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
        const int use_hvx = !use_ref;
        const uint8_t *in_s = (h0.flags & Q4_FITQ_FLAG_IN_SIGNS) ? (W0->data + h0.insign_off) : NULL;
        q4_fitq_preq_job_t pj;
        pj.X         = X;
        pj.xq_out    = ctx->act_q8_buf;
        pj.sc_out    = ctx->act_d_buf;
        pj.sum_out   = ctx->act_sum_buf;
        pj.worker_dq = ctx->worker_dq;
        pj.in_signs  = in_s;
        pj.batch_k   = batch_k;
        pj.k_cols    = K;
        pj.rot_in    = h0.rot_in;
        pj.use_hvx   = use_hvx;
        if (batch_k > 1u && q4_session_n_workers(ctx->sess) > 1u) {
            q4_pool_dispatch(ctx->sess, q4_fitq_preq_worker, &pj);
        } else {
            q4_fitq_preq_worker(&pj, 0u, 1u);
        }
        q4_linear_fitq_decode_f32(ctx, W0, X, batch_k, 0u, rows0, flags, Y0, ys0,
                                  ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
        q4_linear_fitq_decode_f32(ctx, W1, X, batch_k, 0u, rows1, flags, Y1, ys1,
                                  ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
        return;
    }

    q4_linear_fitq_decode_f32(ctx, W0, X, batch_k, 0u, rows0, flags, Y0, ys0, NULL, NULL, NULL);
    q4_linear_fitq_decode_f32(ctx, W1, X, batch_k, 0u, rows1, flags, Y1, ys1, NULL, NULL, NULL);
}

static __attribute__((noinline)) void q4_linear_pair_fitq2_f32(
    q4_engine_ctx_t *ctx,
    const q4_tensor_view_t *W0, uint32_t rows0, float *Y0, uint32_t ys0,
    const q4_tensor_view_t *W1, uint32_t rows1, float *Y1, uint32_t ys1,
    const float *X, uint32_t batch_k, uint32_t flags) {
    q4_fitq2_mat_hdr_t h0 __attribute__((aligned(128)));
    q4_fitq2_mat_hdr_t h1 __attribute__((aligned(128)));
    const int ok_h0 = (q4_fitq2_read_validate_hdr(W0->data, q4_fitq_max_bytes(W0),
                                                  W0->qtype, W0->n_rows, W0->k_cols, &h0) == Q4_OK);
    const int ok_h1 = (q4_fitq2_read_validate_hdr(W1->data, q4_fitq_max_bytes(W1),
                                                  W1->qtype, W1->n_rows, W1->k_cols, &h1) == Q4_OK);
    const uint32_t K = W0->k_cols;
    const uint32_t b_a8_0 = ok_h0 ? q4_fitq2_eff_a8_block(K, h0.a8_block_size) : 0u;
    const uint32_t b_a8_1 = ok_h1 ? q4_fitq2_eff_a8_block(K, h1.a8_block_size) : 0u;
    int same_in = 0;
    if (ok_h0 && ok_h1 && b_a8_0 > 0u && b_a8_0 == b_a8_1 && h0.rot_in == h1.rot_in &&
        (h0.flags & Q4_FITQ2_FLAG_IN_SIGNS) == (h1.flags & Q4_FITQ2_FLAG_IN_SIGNS)) {
        if (!(h0.flags & Q4_FITQ2_FLAG_IN_SIGNS)) {
            same_in = 1;
        } else {
            int can_cmp = 1;
#ifdef __hexagon__
            q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
            can_cmp = (q4_ptr_is_ddr(vtcm, W0->data) && q4_ptr_is_ddr(vtcm, W1->data)) ? 1 : 0;
#endif
            const uint32_t isz = ((K + 31u) >> 5) * 4u;
            if (can_cmp && memcmp(W0->data + h0.insign_off, W1->data + h1.insign_off, isz) == 0) {
                same_in = 1;
            }
        }
    }

    const uint32_t n_blocks = (b_a8_0 > 0u) ? (K / b_a8_0) : 0u;
    if (same_in && n_blocks > 0u && n_blocks <= 384u &&
        batch_k <= ctx->act_q8_cap_k && K <= 12288u &&
        ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf && ctx->worker_dq) {
        const int use_ref = (flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
        const int use_hvx = !use_ref;
        const uint8_t *in_s = (h0.flags & Q4_FITQ2_FLAG_IN_SIGNS) ? (W0->data + h0.insign_off) : NULL;
        q4_fitq2_preq_job_t pj;
        pj.X         = X;
        pj.xq_out    = ctx->act_q8_buf;
        pj.sc_out    = ctx->act_d_buf;
        pj.sum_out   = ctx->act_sum_buf;
        pj.worker_dq = ctx->worker_dq;
        pj.in_signs  = in_s;
        pj.batch_k   = batch_k;
        pj.k_cols    = K;
        pj.b_a8      = b_a8_0;
        pj.n_blocks  = n_blocks;
        pj.rot_in    = h0.rot_in;
        pj.use_hvx   = use_hvx;
        if (batch_k > 1u && q4_session_n_workers(ctx->sess) > 1u) {
            q4_pool_dispatch(ctx->sess, q4_fitq2_preq_worker, &pj);
        } else {
            q4_fitq2_preq_worker(&pj, 0u, 1u);
        }
        q4_linear_fitq2_f32(ctx, W0, X, batch_k, 0u, rows0, flags, Y0, ys0,
                            ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf, b_a8_0);
        q4_linear_fitq2_f32(ctx, W1, X, batch_k, 0u, rows1, flags, Y1, ys1,
                            ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf, b_a8_0);
        return;
    }

    q4_linear_fitq2_f32(ctx, W0, X, batch_k, 0u, rows0, flags, Y0, ys0, NULL, NULL, NULL, 0u);
    q4_linear_fitq2_f32(ctx, W1, X, batch_k, 0u, rows1, flags, Y1, ys1, NULL, NULL, NULL, 0u);
}

void q4_linear_pair_shared_x(q4_engine_ctx_t *ctx,
                             const q4_tensor_view_t *W0, uint32_t rows0, float *Y0, uint32_t ys0,
                             const q4_tensor_view_t *W1, uint32_t rows1, float *Y1, uint32_t ys1,
                             const float *X, uint32_t batch_k, uint32_t flags) {
    if (W0->layout_mode == Q4_LAYOUT_HVX_FITQ32 || W1->layout_mode == Q4_LAYOUT_HVX_FITQ32) {
        if (W0->layout_mode == Q4_LAYOUT_HVX_FITQ32 && W1->layout_mode == Q4_LAYOUT_HVX_FITQ32 &&
            W0->k_cols == W1->k_cols) {
            q4_linear_pair_fitq_f32(ctx, W0, rows0, Y0, ys0, W1, rows1, Y1, ys1, X, batch_k, flags);
            return;
        }
        q4_linear_f32(ctx, W0, X, batch_k, 0u, rows0, flags, Y0, ys0);
        q4_linear_f32(ctx, W1, X, batch_k, 0u, rows1, flags, Y1, ys1);
        return;
    }
    if (W0->layout_mode == Q4_LAYOUT_HVX_FITQ2_32 || W1->layout_mode == Q4_LAYOUT_HVX_FITQ2_32) {
        if (W0->layout_mode == Q4_LAYOUT_HVX_FITQ2_32 && W1->layout_mode == Q4_LAYOUT_HVX_FITQ2_32 &&
            W0->k_cols == W1->k_cols) {
            q4_linear_pair_fitq2_f32(ctx, W0, rows0, Y0, ys0, W1, rows1, Y1, ys1, X, batch_k, flags);
            return;
        }
        q4_linear_f32(ctx, W0, X, batch_k, 0u, rows0, flags, Y0, ys0);
        q4_linear_f32(ctx, W1, X, batch_k, 0u, rows1, flags, Y1, ys1);
        return;
    }
    if (W0->k_cols == W1->k_cols && W0->fwht_block_size == W1->fwht_block_size &&
        W0->fwht_seed == W1->fwht_seed &&
        (W0->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) ==
            (W1->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO))) {
        int owned = 0;
        float *rot = q4_get_fwht_rot(ctx, X, batch_k, W0->k_cols, W0->fwht_block_size,
                                     W0->flags, W0->fwht_seed, flags, &owned);
        const float *x_use = rot ? rot : X;
#ifdef __hexagon__
        if (q4_linear_try_hmx_i8_64c_ex(ctx, W0->qtype, W0->layout_mode, W0->flags & Q4_QMODE_MASK,
                                        W0->scale_exp_bias, W0->data, W0->plane_off, W0->k_cols,
                                        0u, rows0, x_use, batch_k, flags, Y0, ys0, 0)) {
            const uint32_t kc0 = (W0->layout_mode == Q4_LAYOUT_HVX_TRELLIS32 && q4_qtype_is_fnt_i8(W0->qtype)) ? 512u : 64u;
            const uint32_t kc1 = (W1->layout_mode == Q4_LAYOUT_HVX_TRELLIS32 && q4_qtype_is_fnt_i8(W1->qtype)) ? 512u : 64u;
            const int reuse_act = (batch_k <= Q4_MAX_BATCH_K && W0->k_cols <= 2048u && kc0 == kc1 && (rows0 & 63u) == 0u) ? 1 : 0;
            if (!q4_linear_try_hmx_i8_64c_ex(ctx, W1->qtype, W1->layout_mode, W1->flags & Q4_QMODE_MASK,
                                             W1->scale_exp_bias, W1->data, W1->plane_off, W1->k_cols,
                                             0u, rows1, x_use, batch_k, flags, Y1, ys1, reuse_act)) {
                q4_linear_dispatch(ctx, W1->qtype, W1->layout_mode, W1->flags & Q4_QMODE_MASK,
                                   W1->scale_exp_bias, W1->data, W1->plane_off, W1->k_cols,
                                   0u, W1->k_cols, 0u, rows1, x_use, batch_k, flags, Y1, ys1, 0);
            }
            if (owned) free(rot);
            return;
        }
        if (q4_linear_try_hmx_bf16_p12_ex(ctx, W0->qtype, W0->layout_mode, W0->flags & Q4_QMODE_MASK,
                                          W0->scale_exp_bias, W0->data, W0->plane_off, W0->k_cols,
                                          0u, rows0, x_use, batch_k, flags, Y0, ys0, 0)) {
            const int reuse_bf = (batch_k <= Q4_MAX_BATCH_K && W0->k_cols <= 2048u && (rows0 & 63u) == 0u) ? 1 : 0;
            if (!q4_linear_try_hmx_bf16_p12_ex(ctx, W1->qtype, W1->layout_mode, W1->flags & Q4_QMODE_MASK,
                                               W1->scale_exp_bias, W1->data, W1->plane_off, W1->k_cols,
                                               0u, rows1, x_use, batch_k, flags, Y1, ys1, reuse_bf)) {
                q4_linear_dispatch(ctx, W1->qtype, W1->layout_mode, W1->flags & Q4_QMODE_MASK,
                                   W1->scale_exp_bias, W1->data, W1->plane_off, W1->k_cols,
                                   0u, W1->k_cols, 0u, rows1, x_use, batch_k, flags, Y1, ys1, 0);
            }
            if (owned) free(rot);
            return;
        }
        /* Arm 21b (§3.1): Single-quant + chained-uDMA TILE32 pair (saves 1x Q8_G64 quant
         * + eliminates cold uDMA gap between W0 and W1 on 30L GDN w_qkv/w_gate & 5L DF2!). */
        const int use_ref = (flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
        const uint32_t K = W0->k_cols;
        if (!use_ref && K <= 12288u && batch_k <= ctx->act_q8_cap_k &&
            ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf &&
            q4_can_tile32_slice(W0->qtype, W0->layout_mode, W0->data, K, 0u, K) &&
            q4_can_tile32_slice(W1->qtype, W1->layout_mode, W1->data, K, 0u, K)) {
            /* If W0 will uDMA and isn't already preloaded, kick W0 chunk 0 BEFORE quantizing! */
            const uint32_t w0_c0 = q4_udma_first_chunk_bytes(ctx, W0, rows0, batch_k, flags);
            if (w0_c0 > 0u &&
                !(ctx->vtcm_preload.inflight && ctx->vtcm_preload.src_ptr == W0->data &&
                  ctx->vtcm_preload.bytes == w0_c0)) {
                q4_vtcm_arena_t *vtcm_p = q4_session_vtcm(ctx->sess);
                q4_dma_ctx_t    *dma_p  = q4_session_dma(ctx->sess);
                q4_vtcm_preload_drain(ctx);
                if (vtcm_p && dma_p && vtcm_p->moe.expert_buf[0] &&
                    q4_dma_copy_async_1d(dma_p, 0u, vtcm_p->moe.expert_buf[0],
                                         W0->data, w0_c0, 1) == Q4_OK) {
                    ctx->vtcm_preload.src_ptr   = W0->data;
                    ctx->vtcm_preload.src_va64  = 0ULL;
                    ctx->vtcm_preload.vslot_idx = 0u;
                    ctx->vtcm_preload.bytes     = w0_c0;
                    ctx->vtcm_preload.inflight  = 1u;
                }
            }
            const uint32_t ng_tot = batch_k * (K >> 6);
            if (ng_tot >= 32u && q4_session_n_workers(ctx->sess) > 1u) {
                q4_act_quant_job_t qj = { x_use, ctx->act_q8_buf, ctx->act_d_buf,
                                          ctx->act_sum_buf, ng_tot, 1 };
                q4_pool_dispatch(ctx->sess, q4_act_quant_worker, &qj);
            } else {
                q4_hvx_quant_q8_g64(x_use, batch_k * K,
                                    ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
            }
            const uint32_t w1_c0 = q4_udma_first_chunk_bytes(ctx, W1, rows1, batch_k, flags);
            q4_linear_dispatch_ex(ctx, W0->qtype, W0->layout_mode, W0->flags & Q4_QMODE_MASK,
                                  W0->scale_exp_bias, W0->data, W0->plane_off, K, 0u, K,
                                  0u, rows0, x_use, batch_k, flags, Y0, ys0, 0,
                                  ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf,
                                  (w1_c0 > 0u) ? W1->data : NULL, w1_c0);
            q4_linear_dispatch_ex(ctx, W1->qtype, W1->layout_mode, W1->flags & Q4_QMODE_MASK,
                                  W1->scale_exp_bias, W1->data, W1->plane_off, K, 0u, K,
                                  0u, rows1, x_use, batch_k, flags, Y1, ys1, 0,
                                  ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf,
                                  NULL, 0u);
            if (owned) free(rot);
            return;
        }
#endif
        q4_linear_dispatch(ctx, W0->qtype, W0->layout_mode, W0->flags & Q4_QMODE_MASK,
                           W0->scale_exp_bias, W0->data, W0->plane_off, W0->k_cols,
                           0u, W0->k_cols, 0u, rows0, x_use, batch_k, flags, Y0, ys0, 0);
        q4_linear_dispatch(ctx, W1->qtype, W1->layout_mode, W1->flags & Q4_QMODE_MASK,
                           W1->scale_exp_bias, W1->data, W1->plane_off, W1->k_cols,
                           0u, W1->k_cols, 0u, rows1, x_use, batch_k, flags, Y1, ys1, 0);
        if (owned) free(rot);
        return;
    }
    q4_linear_f32(ctx, W0, X, batch_k, 0u, rows0, flags, Y0, ys0);
    q4_linear_f32(ctx, W1, X, batch_k, 0u, rows1, flags, Y1, ys1);
}

/* Wave 2B-2 (MUL_MAT_NX_GLU): N-way shared-activation HMX/HVX prefill packing
 * (q+k+v, gate+up, etc.): packs/quantizes X ONCE across all compatible destinations! */
void q4_linear_multi_shared_x(q4_engine_ctx_t *ctx, uint32_t n_dst,
                              const q4_tensor_view_t *const *W_arr,
                              const uint32_t *rows_arr,
                              float *const *Y_arr, const uint32_t *ys_arr,
                              const float *X, uint32_t batch_k, uint32_t flags) {
    if (!ctx || !W_arr || !rows_arr || !Y_arr || !ys_arr || !X || n_dst == 0u || batch_k == 0u) return;
    if (n_dst == 1u) {
        q4_linear_f32(ctx, W_arr[0], X, batch_k, 0u, rows_arr[0], flags, Y_arr[0], ys_arr[0]);
        return;
    }
    if (n_dst == 2u) {
        q4_linear_pair_shared_x(ctx, W_arr[0], rows_arr[0], Y_arr[0], ys_arr[0],
                                W_arr[1], rows_arr[1], Y_arr[1], ys_arr[1], X, batch_k, flags);
        return;
    }

    const q4_tensor_view_t *W0 = W_arr[0];
    if (!W0 || !W0->data) {
        for (uint32_t i = 0u; i < n_dst; ++i) {
            q4_linear_f32(ctx, W_arr[i], X, batch_k, 0u, rows_arr[i], flags, Y_arr[i], ys_arr[i]);
        }
        return;
    }

    /* Check if all destinations are FITQ-t4 sharing the same k_cols -> share q4_fitq_hmx_act_cache_t! */
    int all_fitq = (W0->layout_mode == Q4_LAYOUT_HVX_FITQ32) ? 1 : 0;
    for (uint32_t i = 1u; i < n_dst && all_fitq; ++i) {
        if (!W_arr[i] || !W_arr[i]->data ||
            W_arr[i]->layout_mode != Q4_LAYOUT_HVX_FITQ32 ||
            W_arr[i]->k_cols != W0->k_cols) {
            all_fitq = 0;
        }
    }
    if (all_fitq && (flags & Q4_STEP_FLAG_USE_HMX) && !(flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
        batch_k >= 4u && batch_k <= Q4_MAX_BATCH_K) {
        q4_fitq_mat_hdr_t h0 __attribute__((aligned(128)));
        if (q4_fitq_read_validate_hdr(W0->data, q4_fitq_max_bytes(W0),
                                      W0->n_rows, W0->k_cols, &h0) == Q4_OK) {
            q4_fitq_hmx_act_cache_t ac;
            memset(&ac, 0, sizeof(ac));
            if (q4_linear_fitq_t4_hmx_w8a16(ctx, W0, X, batch_k, 0u, rows_arr[0], flags,
                                            Y_arr[0], ys_arr[0], &ac, 0)) {
                for (uint32_t i = 1u; i < n_dst; ++i) {
                    const q4_tensor_view_t *Wi = W_arr[i];
                    q4_fitq_mat_hdr_t hi __attribute__((aligned(128)));
                    int reuse_i = 0;
                    if (ac.valid &&
                        q4_fitq_read_validate_hdr(Wi->data, q4_fitq_max_bytes(Wi),
                                                  Wi->n_rows, Wi->k_cols, &hi) == Q4_OK &&
                        hi.rot_in == h0.rot_in && hi.c256 == h0.c256 &&
                        (hi.flags & Q4_FITQ_FLAG_IN_SIGNS) == (h0.flags & Q4_FITQ_FLAG_IN_SIGNS)) {
                        if (!(h0.flags & Q4_FITQ_FLAG_IN_SIGNS)) {
                            reuse_i = 1;
                        } else {
                            int can_cmp = 1;
#ifdef __hexagon__
                            q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
                            can_cmp = (q4_ptr_is_ddr(vtcm, W0->data) && q4_ptr_is_ddr(vtcm, Wi->data)) ? 1 : 0;
#endif
                            if (can_cmp && memcmp(W0->data + h0.insign_off, Wi->data + hi.insign_off,
                                                  W0->k_cols >> 3) == 0) {
                                reuse_i = 1;
                            }
                        }
                    }
                    if (!q4_linear_fitq_t4_hmx_w8a16(ctx, Wi, X, batch_k, 0u, rows_arr[i], flags,
                                                     Y_arr[i], ys_arr[i], reuse_i ? &ac : NULL, reuse_i)) {
                        q4_linear_fitq_decode_f32(ctx, Wi, X, batch_k, 0u, rows_arr[i], flags,
                                                  Y_arr[i], ys_arr[i], NULL, NULL, NULL);
                    }
                }
#ifndef __hexagon__
                free(ac.host_act_arena);
#endif
                return;
            }
#ifndef __hexagon__
            free(ac.host_act_arena);
#endif
        }
    }

    /* Check if all destinations are FTQ2 sharing k_cols/rot_in/b_a8/in_signs -> 1x quantize! */
    int all_fitq2 = (W0->layout_mode == Q4_LAYOUT_HVX_FITQ2_32) ? 1 : 0;
    for (uint32_t i = 1u; i < n_dst && all_fitq2; ++i) {
        if (!W_arr[i] || !W_arr[i]->data ||
            W_arr[i]->layout_mode != Q4_LAYOUT_HVX_FITQ2_32 ||
            W_arr[i]->k_cols != W0->k_cols) {
            all_fitq2 = 0;
        }
    }
    if (all_fitq2 && W0->k_cols <= 12288u && batch_k <= ctx->act_q8_cap_k &&
        ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf && ctx->worker_dq) {
        q4_fitq2_mat_hdr_t h0 __attribute__((aligned(128)));
        if (q4_fitq2_read_validate_hdr(W0->data, q4_fitq_max_bytes(W0),
                                       W0->qtype, W0->n_rows, W0->k_cols, &h0) == Q4_OK) {
            const uint32_t K = W0->k_cols;
            const uint32_t b_a8_0 = q4_fitq2_eff_a8_block(K, h0.a8_block_size);
            const uint32_t n_blk0 = (b_a8_0 > 0u) ? (K / b_a8_0) : 0u;
            int all_same = (n_blk0 > 0u && n_blk0 <= 384u) ? 1 : 0;
            const uint32_t isz = ((K + 31u) >> 5) * 4u;
#ifdef __hexagon__
            q4_vtcm_arena_t *vtcm_m = q4_session_vtcm(ctx->sess);
            if ((h0.flags & Q4_FITQ2_FLAG_IN_SIGNS) && !q4_ptr_is_ddr(vtcm_m, W0->data)) {
                all_same = 0;
            }
#endif
            for (uint32_t i = 1u; i < n_dst && all_same; ++i) {
                const q4_tensor_view_t *Wi = W_arr[i];
                q4_fitq2_mat_hdr_t hi __attribute__((aligned(128)));
                if (q4_fitq2_read_validate_hdr(Wi->data, q4_fitq_max_bytes(Wi),
                                               Wi->qtype, Wi->n_rows, Wi->k_cols, &hi) != Q4_OK ||
                    hi.rot_in != h0.rot_in ||
                    q4_fitq2_eff_a8_block(K, hi.a8_block_size) != b_a8_0 ||
                    (hi.flags & Q4_FITQ2_FLAG_IN_SIGNS) != (h0.flags & Q4_FITQ2_FLAG_IN_SIGNS)) {
                    all_same = 0;
                } else if ((h0.flags & Q4_FITQ2_FLAG_IN_SIGNS) != 0u) {
#ifdef __hexagon__
                    if (!q4_ptr_is_ddr(vtcm_m, Wi->data)) { all_same = 0; break; }
#endif
                    if (memcmp(W0->data + h0.insign_off, Wi->data + hi.insign_off, isz) != 0) {
                        all_same = 0;
                    }
                }
            }
            if (all_same) {
                const int use_ref = (flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
                const uint8_t *in_s = (h0.flags & Q4_FITQ2_FLAG_IN_SIGNS)
                                    ? (W0->data + h0.insign_off) : NULL;
                q4_fitq2_preq_job_t pj;
                pj.X         = X;
                pj.xq_out    = ctx->act_q8_buf;
                pj.sc_out    = ctx->act_d_buf;
                pj.sum_out   = ctx->act_sum_buf;
                pj.worker_dq = ctx->worker_dq;
                pj.in_signs  = in_s;
                pj.batch_k   = batch_k;
                pj.k_cols    = K;
                pj.b_a8      = b_a8_0;
                pj.n_blocks  = n_blk0;
                pj.rot_in    = h0.rot_in;
                pj.use_hvx   = !use_ref;
                if (batch_k > 1u && q4_session_n_workers(ctx->sess) > 1u) {
                    q4_pool_dispatch(ctx->sess, q4_fitq2_preq_worker, &pj);
                } else {
                    q4_fitq2_preq_worker(&pj, 0u, 1u);
                }
                for (uint32_t i = 0u; i < n_dst; ++i) {
                    q4_linear_fitq2_f32(ctx, W_arr[i], X, batch_k, 0u, rows_arr[i], flags,
                                        Y_arr[i], ys_arr[i], ctx->act_q8_buf,
                                        ctx->act_d_buf, ctx->act_sum_buf, b_a8_0);
                }
                return;
            }
        }
    }

    /* Non-FITQ shared FWHT + shared HMX act_crot (i8 / bf16) across all compatible destinations! */
    int same_fwht = (W0->layout_mode != Q4_LAYOUT_HVX_FITQ32 &&
                     W0->layout_mode != Q4_LAYOUT_HVX_FITQ2_32) ? 1 : 0;
    for (uint32_t i = 1u; i < n_dst && same_fwht; ++i) {
        const q4_tensor_view_t *Wi = W_arr[i];
        if (!Wi || !Wi->data || Wi->layout_mode == Q4_LAYOUT_HVX_FITQ32 ||
            Wi->layout_mode == Q4_LAYOUT_HVX_FITQ2_32 ||
            Wi->k_cols != W0->k_cols ||
            Wi->fwht_block_size != W0->fwht_block_size ||
            Wi->fwht_seed != W0->fwht_seed ||
            (Wi->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) !=
                (W0->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO))) {
            same_fwht = 0;
        }
    }
    if (same_fwht) {
        int owned = 0;
        float *rot = q4_get_fwht_rot(ctx, X, batch_k, W0->k_cols, W0->fwht_block_size,
                                     W0->flags, W0->fwht_seed, flags, &owned);
        const float *x_use = rot ? rot : X;
#ifdef __hexagon__
        if (q4_linear_try_hmx_i8_64c_ex(ctx, W0->qtype, W0->layout_mode, W0->flags & Q4_QMODE_MASK,
                                        W0->scale_exp_bias, W0->data, W0->plane_off, W0->k_cols,
                                        0u, rows_arr[0], x_use, batch_k, flags, Y_arr[0], ys_arr[0], 0)) {
            const uint32_t kc0 = (W0->layout_mode == Q4_LAYOUT_HVX_TRELLIS32 && q4_qtype_is_fnt_i8(W0->qtype)) ? 512u : 64u;
            int act_live = (batch_k <= Q4_MAX_BATCH_K && W0->k_cols <= 2048u && (rows_arr[0] & 63u) == 0u) ? 1 : 0;
            for (uint32_t i = 1u; i < n_dst; ++i) {
                const q4_tensor_view_t *Wi = W_arr[i];
                const uint32_t kci = (Wi->layout_mode == Q4_LAYOUT_HVX_TRELLIS32 && q4_qtype_is_fnt_i8(Wi->qtype)) ? 512u : 64u;
                const int reuse_i = (act_live && kci == kc0) ? 1 : 0;
                if (q4_linear_try_hmx_i8_64c_ex(ctx, Wi->qtype, Wi->layout_mode, Wi->flags & Q4_QMODE_MASK,
                                                Wi->scale_exp_bias, Wi->data, Wi->plane_off, Wi->k_cols,
                                                0u, rows_arr[i], x_use, batch_k, flags, Y_arr[i], ys_arr[i], reuse_i)) {
                    if ((rows_arr[i] & 63u) != 0u || !reuse_i) act_live = 0;
                } else {
                    act_live = 0;
                    q4_linear_dispatch(ctx, Wi->qtype, Wi->layout_mode, Wi->flags & Q4_QMODE_MASK,
                                       Wi->scale_exp_bias, Wi->data, Wi->plane_off, Wi->k_cols,
                                       0u, Wi->k_cols, 0u, rows_arr[i], x_use, batch_k, flags,
                                       Y_arr[i], ys_arr[i], 0);
                }
            }
            if (owned) free(rot);
            return;
        }
        if (q4_linear_try_hmx_bf16_p12_ex(ctx, W0->qtype, W0->layout_mode, W0->flags & Q4_QMODE_MASK,
                                          W0->scale_exp_bias, W0->data, W0->plane_off, W0->k_cols,
                                          0u, rows_arr[0], x_use, batch_k, flags, Y_arr[0], ys_arr[0], 0)) {
            int act_live = (batch_k <= Q4_MAX_BATCH_K && W0->k_cols <= 2048u && (rows_arr[0] & 63u) == 0u) ? 1 : 0;
            for (uint32_t i = 1u; i < n_dst; ++i) {
                const q4_tensor_view_t *Wi = W_arr[i];
                if (q4_linear_try_hmx_bf16_p12_ex(ctx, Wi->qtype, Wi->layout_mode, Wi->flags & Q4_QMODE_MASK,
                                                  Wi->scale_exp_bias, Wi->data, Wi->plane_off, Wi->k_cols,
                                                  0u, rows_arr[i], x_use, batch_k, flags,
                                                  Y_arr[i], ys_arr[i], act_live)) {
                    if ((rows_arr[i] & 63u) != 0u) act_live = 0;
                } else {
                    act_live = 0;
                    q4_linear_dispatch(ctx, Wi->qtype, Wi->layout_mode, Wi->flags & Q4_QMODE_MASK,
                                       Wi->scale_exp_bias, Wi->data, Wi->plane_off, Wi->k_cols,
                                       0u, Wi->k_cols, 0u, rows_arr[i], x_use, batch_k, flags,
                                       Y_arr[i], ys_arr[i], 0);
                }
            }
            if (owned) free(rot);
            return;
        }
#endif
        for (uint32_t i = 0u; i < n_dst; ++i) {
            const q4_tensor_view_t *Wi = W_arr[i];
            q4_linear_dispatch(ctx, Wi->qtype, Wi->layout_mode, Wi->flags & Q4_QMODE_MASK,
                               Wi->scale_exp_bias, Wi->data, Wi->plane_off, Wi->k_cols,
                               0u, Wi->k_cols, 0u, rows_arr[i], x_use, batch_k, flags,
                               Y_arr[i], ys_arr[i], 0);
        }
        if (owned) free(rot);
        return;
    }

    for (uint32_t i = 0u; i < n_dst; ++i) {
        q4_linear_f32(ctx, W_arr[i], X, batch_k, 0u, rows_arr[i], flags, Y_arr[i], ys_arr[i]);
    }
}

void q4_linear_raw_f32(q4_engine_ctx_t *ctx, uint16_t qtype, uint8_t layout_mode,
                       uint32_t tflags, uint16_t fwht_blk, uint32_t fwht_seed,
                       int8_t scale_exp_bias, const uint8_t *base,
                       const uint32_t *plane_off, uint32_t k_cols, uint32_t n_rows,
                       const float *X, uint32_t batch_k, uint32_t step_flags,
                       float *Y, uint32_t y_stride) {
    if (!ctx || !base || !X || !Y || k_cols == 0u || n_rows == 0u || batch_k == 0u) return;

    if (layout_mode == Q4_LAYOUT_HVX_FITQ32 || layout_mode == Q4_LAYOUT_HVX_FITQ2_32) {
        q4_tensor_view_t tv;
        memset(&tv, 0, sizeof(tv));
        tv.data            = base;
        tv.k_cols          = k_cols;
        tv.n_rows          = n_rows;
        tv.flags           = tflags;
        tv.fwht_seed       = fwht_seed;
        tv.qtype           = qtype;
        tv.fwht_block_size = fwht_blk;
        tv.layout_mode     = layout_mode;
        tv.scale_exp_bias  = scale_exp_bias;
        q4_linear_f32(ctx, &tv, X, batch_k, 0u, n_rows, step_flags, Y, y_stride);
        return;
    }

    int rot_owned = 0;
    float *x_rot_alloc = q4_get_fwht_rot(ctx, X, batch_k, k_cols, fwht_blk, tflags,
                                         fwht_seed, step_flags, &rot_owned);
    const float *x_use = x_rot_alloc ? x_rot_alloc : X;

#ifdef __hexagon__
    if (q4_linear_try_hmx_i8_64c(ctx, qtype, layout_mode, tflags & Q4_QMODE_MASK,
                                 scale_exp_bias, base, plane_off, k_cols,
                                 0u, n_rows, x_use, batch_k, step_flags, Y, y_stride)) {
        if (rot_owned) free(x_rot_alloc);
        return;
    }
    if (q4_linear_try_hmx_bf16_p12(ctx, qtype, layout_mode, tflags & Q4_QMODE_MASK,
                                   scale_exp_bias, base, plane_off, k_cols,
                                   0u, n_rows, x_use, batch_k, step_flags, Y, y_stride)) {
        if (rot_owned) free(x_rot_alloc);
        return;
    }
    if (q4_linear_try_hmx_fp16(ctx, qtype, layout_mode, tflags & Q4_QMODE_MASK,
                               scale_exp_bias, base, plane_off, k_cols,
                               0u, n_rows, x_use, batch_k, step_flags, Y, y_stride)) {
        if (rot_owned) free(x_rot_alloc);
        return;
    }
#endif

    q4_linear_dispatch(ctx, qtype, layout_mode, tflags & Q4_QMODE_MASK, scale_exp_bias,
                       base, plane_off, k_cols, 0u, k_cols,
                       0u, n_rows, x_use, batch_k, step_flags, Y, y_stride, 0);
    if (rot_owned) free(x_rot_alloc);
}

void q4_linear_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                   const float *X, uint32_t batch_k,
                   uint32_t row_start, uint32_t row_count,
                   uint32_t flags, float *Y, uint32_t y_stride) {
    if (!ctx || !W || !W->data || !X || !Y || row_count == 0u || batch_k == 0u) return;

    if (W->layout_mode == Q4_LAYOUT_HVX_FITQ32) {
        if (!q4_linear_fitq_t4_hmx_w8a16(ctx, W, X, batch_k, row_start, row_count,
                                         flags, Y, y_stride, NULL, 0)) {
            q4_linear_fitq_decode_f32(ctx, W, X, batch_k, row_start, row_count,
                                      flags, Y, y_stride, NULL, NULL, NULL);
        }
        return;
    }
    if (W->layout_mode == Q4_LAYOUT_HVX_FITQ2_32) {
        q4_linear_fitq2_f32(ctx, W, X, batch_k, row_start, row_count,
                            flags, Y, y_stride, NULL, NULL, NULL, 0u);
        return;
    }

    int rot_owned = 0;
    float *x_rot_alloc = q4_get_fwht_rot(ctx, X, batch_k, W->k_cols, W->fwht_block_size,
                                         W->flags, W->fwht_seed, flags, &rot_owned);
    const float *x_use = x_rot_alloc ? x_rot_alloc : X;

#ifdef __hexagon__
    if (q4_linear_try_hmx_i8_64c(ctx, W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK,
                                 W->scale_exp_bias, W->data, W->plane_off, W->k_cols,
                                 row_start, row_count, x_use, batch_k, flags, Y, y_stride)) {
        if (rot_owned) free(x_rot_alloc);
        return;
    }
    if (q4_linear_try_hmx_bf16_p12(ctx, W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK,
                                   W->scale_exp_bias, W->data, W->plane_off, W->k_cols,
                                   row_start, row_count, x_use, batch_k, flags, Y, y_stride)) {
        if (rot_owned) free(x_rot_alloc);
        return;
    }
    if (q4_linear_try_hmx_fp16(ctx, W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK,
                               W->scale_exp_bias, W->data, W->plane_off, W->k_cols,
                               row_start, row_count, x_use, batch_k, flags, Y, y_stride)) {
        if (rot_owned) free(x_rot_alloc);
        return;
    }
#endif

    q4_linear_dispatch(ctx, W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK, W->scale_exp_bias,
                       W->data, W->plane_off, W->k_cols, 0u, W->k_cols,
                       row_start, row_count, x_use, batch_k, flags, Y, y_stride, 0);
    if (rot_owned) free(x_rot_alloc);
}

/* Parallel 8-thread HVX column-slice matvec (used for fused blk.40.nextn.eh_proj [4096, 2048]
 * split into E=[0:2048] & H=[2048:4096]). Block-diagonal FWHT stays exact when aligned! */
void q4_linear_col_slice_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                             const float *X, uint32_t batch_k,
                             uint32_t col_start, uint32_t col_count,
                             uint32_t flags, float *Y, int accumulate) {
    if (!ctx || !W || !W->data || !X || !Y || col_count == 0u || batch_k == 0u) return;

    if (W->layout_mode == Q4_LAYOUT_HVX_FITQ2_32) {
        if (col_start >= W->k_cols || col_count > W->k_cols - col_start) return;
        float *x_pad = NULL;
        const float *x_use = X;
        if (col_start != 0u || col_count != W->k_cols) {
            const size_t xbytes = (size_t)batch_k * W->k_cols * sizeof(float);
#ifdef __hexagon__
            x_pad = (float *)memalign(128u, (xbytes + 127u) & ~(size_t)127u);
#else
            x_pad = (float *)malloc(xbytes);
#endif
            if (!x_pad) return;
            memset(x_pad, 0, xbytes);
            for (uint32_t t = 0u; t < batch_k; ++t) {
                memcpy(x_pad + (size_t)t * W->k_cols + col_start,
                       X + (size_t)t * col_count, (size_t)col_count * sizeof(float));
            }
            x_use = x_pad;
        }
        if (!accumulate) {
            q4_linear_fitq2_f32(ctx, W, x_use, batch_k, 0u, W->n_rows,
                                flags, Y, W->n_rows, NULL, NULL, NULL, 0u);
        } else {
            const size_t ybytes = (size_t)batch_k * W->n_rows * sizeof(float);
#ifdef __hexagon__
            float *y_tmp = (float *)memalign(128u, (ybytes + 127u) & ~(size_t)127u);
#else
            float *y_tmp = (float *)malloc(ybytes);
#endif
            if (y_tmp) {
                q4_linear_fitq2_f32(ctx, W, x_use, batch_k, 0u, W->n_rows,
                                    flags, y_tmp, W->n_rows, NULL, NULL, NULL, 0u);
                const size_t n_tot = (size_t)batch_k * W->n_rows;
                for (size_t i = 0u; i < n_tot; ++i) Y[i] += y_tmp[i];
                free(y_tmp);
            }
        }
        free(x_pad);
        return;
    }

    int rot_owned = 0;
    float *x_rot_alloc = NULL;
    if (W->fwht_block_size != 0u &&
        (col_start % W->fwht_block_size) == 0u &&
        (col_count % W->fwht_block_size) == 0u) {
        x_rot_alloc = q4_get_fwht_rot(ctx, X, batch_k, col_count, W->fwht_block_size,
                                      W->flags, W->fwht_seed, flags, &rot_owned);
    }
    const float *x_use = x_rot_alloc ? x_rot_alloc : X;

    q4_linear_dispatch(ctx, W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK, W->scale_exp_bias,
                       W->data, W->plane_off, W->k_cols, col_start, col_count,
                       0u, W->n_rows, x_use, batch_k, flags, Y, W->n_rows, accumulate);
    if (rot_owned) free(x_rot_alloc);
}

/* 1-bit FWHT-64 lm_head shortlist (63.6 MB W1_SIGN + optional 485 KB rnorm) ->
 * top-M exact rerank (default M=1024; 7.7x cheaper draft lm_head read!). */
typedef struct {
    float    score;
    uint32_t id;
} q4_cand_t;

static inline void minheap_push(q4_cand_t *h, uint32_t *sz, uint32_t cap, float sc, uint32_t id) {
    uint32_t n = *sz;
    if (n < cap) {
        h[n].score = sc;
        h[n].id    = id;
        (*sz) = n + 1u;
        uint32_t i = n;
        while (i > 0u) {
            uint32_t p = (i - 1u) >> 1;
            if (h[p].score < h[i].score || (h[p].score == h[i].score && h[p].id > h[i].id)) break;
            q4_cand_t tmp = h[p]; h[p] = h[i]; h[i] = tmp;
            i = p;
        }
        return;
    }
    if (sc < h[0].score || (sc == h[0].score && id > h[0].id)) return;
    h[0].score = sc;
    h[0].id    = id;
    uint32_t i = 0u;
    for (;;) {
        uint32_t l = 2u * i + 1u, r = l + 1u, sm = i;
        if (l < cap && (h[l].score < h[sm].score || (h[l].score == h[sm].score && h[l].id > h[sm].id))) sm = l;
        if (r < cap && (h[r].score < h[sm].score || (h[r].score == h[sm].score && h[r].id > h[sm].id))) sm = r;
        if (sm == i) break;
        q4_cand_t tmp = h[i]; h[i] = h[sm]; h[sm] = tmp;
        i = sm;
    }
}

typedef struct {
    q4_engine_ctx_t *ctx;
    const uint8_t   *w1;
    const uint8_t   *x_bits;
    const uint16_t  *rn16;
    const float     *rn32;
    uint32_t         K;
    uint32_t         V;
    uint32_t         row_bytes;
    uint32_t         top_m;
    uint8_t          layout_mode;
    int              use_ref;
    const uint64_t  *grammar_mask; /* EG-A5: optional packed valid-token bitmask (NULL = all allowed) */
    q4_cand_t       *worker_heaps; /* [Q4_DSP_MAX_WORKERS * top_m] */
    uint32_t         worker_hsz[Q4_DSP_MAX_WORKERS];
} q4_w1_scan_job_t;

static void q4_w1_scan_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_w1_scan_job_t *j = (q4_w1_scan_job_t *)arg;
    if (wid >= Q4_DSP_MAX_WORKERS) return;
    const uint32_t chunk = (j->V + nw - 1u) / nw;
    const uint32_t v0 = wid * chunk;
    if (v0 >= j->V) { j->worker_hsz[wid] = 0u; return; }
    const uint32_t v1 = (v0 + chunk < j->V) ? (v0 + chunk) : j->V;
    q4_cand_t *lh = j->worker_heaps + (size_t)wid * j->top_m;
    uint32_t hsz = 0u;
    const uint32_t rb = j->row_bytes;
    const uint32_t K  = j->K;
    const uint8_t *w1 = j->w1;
    const uint8_t *xb = j->x_bits;
    const uint16_t *rn16 = j->rn16;
    const float    *rn32 = j->rn32;
    const int fast_w1 = (!j->use_ref && (rb & 127u) == 0u && ((uintptr_t)w1 & 127u) == 0u);
#ifdef __hexagon__
    if (!j->use_ref && !fast_w1) {
        q4_note_scalar_fallback(j->ctx, j->layout_mode, Q4_QT_HVX_W1_SIGN, v1 - v0);
    }
#else
    (void)fast_w1;
#endif
    const uint64_t *gmask = j->grammar_mask;
    for (uint32_t v = v0; v < v1; v++) {
        if (gmask && !q4_gmask_allow(gmask, v)) continue;
        const uint8_t *wr = w1 + (size_t)v * rb;
        int32_t corr;
#ifdef __hexagon__
        if (fast_w1) {
            corr = q4_hvx_xnor_popcnt_w1_v81(wr, xb, rb);
        } else
#endif
        {
            uint32_t mismatches = 0u;
            const uint64_t *a64 = (const uint64_t *)wr;
            const uint64_t *b64 = (const uint64_t *)xb;
            for (uint32_t q = 0u; q < (rb >> 3); q++) {
                mismatches += (uint32_t)__builtin_popcountll(a64[q] ^ b64[q]);
            }
            corr = (int32_t)K - 2 * (int32_t)mismatches;
        }
        float sc = (float)corr;
#ifdef __hexagon__
        if (rn16)      sc *= q4_f16_to_f32_fast(rn16[v]);
#else
        if (rn16)      sc *= q4_f16_to_f32_bits(rn16[v]);
#endif
        else if (rn32) sc *= rn32[v];
        if (hsz == j->top_m && (sc < lh[0].score || (sc == lh[0].score && v > lh[0].id))) continue;
        minheap_push(lh, &hsz, j->top_m, sc, v);
    }
    j->worker_hsz[wid] = hsz;
}

#ifdef __hexagon__
/* Arm 10: 8-thread parallel exact TILE32 shortlist rerank w/ 4-ahead l2fetch prefetch! */
typedef struct {
    const q4_tensor_view_t *W_full;
    const q4_cand_t        *heap;
    uint32_t                hsz;
    const int8_t           *xq;
    const float            *xd;
    const int32_t          *xs;
    q4_vtcm_arena_t        *vtcm;
    float                  *worker_dq;
    float                  *logits_out;
    float                  *vals_out;
} q4_rr_t32_job_t;

static void q4_rr_t32_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_rr_t32_job_t *j = (const q4_rr_t32_job_t *)arg;
    const uint32_t chunk = (j->hsz + nw - 1u) / nw;
    const uint32_t i0 = wid * chunk;
    if (i0 >= j->hsz) return;
    const uint32_t i1 = (i0 + chunk < j->hsz) ? (i0 + chunk) : j->hsz;
    const uint32_t Kf = j->W_full->k_cols;
    const uint16_t qt = j->W_full->qtype;
    const int8_t   sb = j->W_full->scale_exp_bias;
    const uint8_t *base = j->W_full->data;
    uint8_t *vscr = (j->vtcm && j->vtcm->pinned_scratch && j->vtcm->pinned_stride >= 2048u &&
                     wid < Q4_DSP_MAX_WORKERS)
                  ? (j->vtcm->pinned_scratch + (size_t)wid * j->vtcm->pinned_stride)
                  : (uint8_t *)(j->worker_dq + (size_t)wid * 12288u);
    const uint32_t pf_end = (i0 + 4u < i1) ? (i0 + 4u) : i1;
    for (uint32_t pi = i0; pi < pf_end; pi++) {
        q4_prefetch_tile32_row(qt, base, j->heap[pi].id, Kf, 0u, Kf);
    }
    for (uint32_t i = i0; i < i1; i++) {
        if (i + 4u < i1) {
            q4_prefetch_tile32_row(qt, base, j->heap[i + 4u].id, Kf, 0u, Kf);
        }
        uint32_t vid = j->heap[i].id;
        float val;
        q4_dot_tile32_row_batch_hvx(qt, sb, base, vid, Kf, 0u, Kf,
                                    j->xq, j->xd, j->xs, 1u, vscr, &val);
        j->vals_out[i] = val;
        if (j->logits_out) j->logits_out[vid] = val;
    }
}
#endif

int q4_lm_head_shortlist_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                             const q4_tensor_view_t *W_1bit,
                             const q4_tensor_view_t *W_rnorm,
                             const float *x_row, uint32_t step_flags,
                             uint32_t top_m, float *logits_out,
                             uint32_t *top16_ids, float *top16_vals,
                             uint32_t *argmax_out) {
    if (!ctx || !W_full || !W_full->data || !W_1bit || !W_1bit->data || !x_row) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t K = W_1bit->k_cols;
    const uint32_t V = W_1bit->n_rows;
    if (top_m == 0u || top_m > V) top_m = (V < Q4_SHORTLIST_TOP_K) ? V : Q4_SHORTLIST_TOP_K;

    if (K > Q4_HIDDEN_SIZE || W_full->k_cols > Q4_HIDDEN_SIZE) return Q4_ERR_INVALID_ARG;
    /* Arm 7 (#207): Reuse pre-allocated 128B-aligned ctx->buf_fwht_rot (zero hot-loop memalign!). */
    int x_rot_owned = 0;
    float *x_rot = (ctx->buf_fwht_rot && ctx->buf_fwht_cap_elems >= Q4_HIDDEN_SIZE)
                 ? ctx->buf_fwht_rot : NULL;
    if (!x_rot) {
#ifdef __hexagon__
        x_rot = (float *)memalign(128u, Q4_HIDDEN_SIZE * sizeof(float));
#else
        x_rot = (float *)malloc(Q4_HIDDEN_SIZE * sizeof(float));
#endif
        if (!x_rot) return Q4_ERR_INTERNAL;
        x_rot_owned = 1;
    }
    memcpy(x_rot, x_row, (size_t)K * sizeof(float));
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    if (W_1bit->fwht_block_size) {
#ifdef __hexagon__
        if (!use_ref && W_1bit->fwht_block_size == 64u && (K & 63u) == 0u) {
            q4_fwht64_apply_hvx(x_rot, K, W_1bit->flags, W_1bit->fwht_seed);
        } else
#endif
        {
            (void)q4_fwht_apply_ref(x_rot, K, W_1bit->fwht_block_size, W_1bit->flags, W_1bit->fwht_seed);
        }
    }
    uint8_t x_bits[Q4_HIDDEN_SIZE / 8u] __attribute__((aligned(128)));
    q4_pack_w1_sign_f32(x_rot, K, x_bits);

    q4_cand_t *heap = (q4_cand_t *)malloc((size_t)top_m * sizeof(q4_cand_t));
    if (!heap) { if (x_rot_owned) free(x_rot); return Q4_ERR_INTERNAL; }
    uint32_t hsz = 0u;
    const uint32_t row_bytes = K >> 3;
    const uint8_t *w1 = W_1bit->data;
    const uint16_t *rn16 = (W_rnorm && W_rnorm->data && W_rnorm->qtype == Q4_QT_F16)
                         ? (const uint16_t *)W_rnorm->data : NULL;
    const float    *rn32 = (W_rnorm && W_rnorm->data && W_rnorm->qtype == Q4_QT_F32)
                         ? (const float *)W_rnorm->data : NULL;

    q4_cand_t *wheaps = (V >= 4096u)
                      ? (q4_cand_t *)malloc((size_t)Q4_DSP_MAX_WORKERS * top_m * sizeof(q4_cand_t))
                      : NULL;
    if (wheaps) {
        q4_w1_scan_job_t sj;
        memset(&sj, 0, sizeof(sj));
        sj.ctx          = ctx;
        sj.w1           = w1;
        sj.x_bits       = x_bits;
        sj.rn16         = rn16;
        sj.rn32         = rn32;
        sj.K            = K;
        sj.V            = V;
        sj.row_bytes    = row_bytes;
        sj.top_m        = top_m;
        sj.layout_mode  = W_1bit->layout_mode;
        sj.use_ref      = use_ref;
        sj.grammar_mask = ctx->active_grammar_mask;
        sj.worker_heaps = wheaps;
        q4_pool_dispatch(ctx->sess, q4_w1_scan_worker, &sj);
        for (uint32_t w = 0u; w < Q4_DSP_MAX_WORKERS; w++) {
            const q4_cand_t *lh = wheaps + (size_t)w * top_m;
            uint32_t n = sj.worker_hsz[w];
            for (uint32_t i = 0u; i < n; i++) {
                minheap_push(heap, &hsz, top_m, lh[i].score, lh[i].id);
            }
        }
        free(wheaps);
    } else {
        const uint64_t *gmask = ctx->active_grammar_mask;
        for (uint32_t v = 0u; v < V; v++) {
            if (gmask && !q4_gmask_allow(gmask, v)) continue;
            const uint8_t *wr = w1 + (size_t)v * row_bytes;
            int32_t corr;
#ifdef __hexagon__
            if (!use_ref && (row_bytes & 127u) == 0u && ((uintptr_t)wr & 127u) == 0u) {
                corr = q4_hvx_xnor_popcnt_w1_v81(wr, x_bits, row_bytes);
            } else
#endif
            {
#ifdef __hexagon__
                if (!use_ref && v == 0u) q4_note_scalar_fallback(ctx, W_1bit->layout_mode, Q4_QT_HVX_W1_SIGN, V);
#endif
                uint32_t mismatches = 0u;
                const uint64_t *a64 = (const uint64_t *)wr;
                const uint64_t *b64 = (const uint64_t *)x_bits;
                for (uint32_t q = 0u; q < (row_bytes >> 3); q++) {
                    mismatches += (uint32_t)__builtin_popcountll(a64[q] ^ b64[q]);
                }
                corr = (int32_t)K - 2 * (int32_t)mismatches;
            }
            float sc = (float)corr;
            if (rn16)      sc *= q4_f16_to_f32_bits(rn16[v]);
            else if (rn32) sc *= rn32[v];
            minheap_push(heap, &hsz, top_m, sc, v);
        }
    }

    if (logits_out) {
        const float fill_v = ctx->active_grammar_mask ? -HUGE_VALF : -1e30f;
        for (uint32_t v = 0u; v < V; v++) logits_out[v] = fill_v;
    }

    /* Exact rerank of top-M candidates against full-precision W_full (HVX-vectorized!) */
    float *x_full = x_rot;
    const uint32_t Kf = W_full->k_cols;
    memcpy(x_full, x_row, (size_t)Kf * sizeof(float));
    if (W_full->fwht_block_size) {
#ifdef __hexagon__
        if (!use_ref && W_full->fwht_block_size == 64u && (Kf & 63u) == 0u) {
            q4_fwht64_apply_hvx(x_full, Kf, W_full->flags, W_full->fwht_seed);
        } else
#endif
        {
            (void)q4_fwht_apply_ref(x_full, Kf, W_full->fwht_block_size,
                                    W_full->flags, W_full->fwht_seed);
        }
    }

#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    const int has_vtcm = (vtcm && vtcm->luts.base && vtcm->pinned_scratch &&
                          vtcm->pinned_stride >= 2048u) ? 1 : 0;
    const int rr_t32 = (!use_ref && ctx->act_q8_buf &&
                        q4_can_tile32_slice(W_full->qtype, W_full->layout_mode,
                                            W_full->data, Kf, 0u, Kf));
    const int rr_leg = (!use_ref && !rr_t32 && ctx->act_q8_buf &&
                        q4_can_legacy_hvx_slice(W_full->qtype, W_full->layout_mode,
                                                W_full->plane_off, Kf, 0u, Kf, has_vtcm));
    const int rr_f32 = (!use_ref && W_full->qtype == Q4_QT_F32 && (Kf & 31u) == 0u &&
                        ((uintptr_t)W_full->data & 127u) == 0u);
    const int rr_bf16 = (!use_ref && W_full->qtype == Q4_QT_BF16 && (Kf & 63u) == 0u &&
                         ((uintptr_t)W_full->data & 127u) == 0u);
    const int rr_p12  = (!use_ref && W_full->qtype == Q4_QT_HVX_P12_BF16 && (Kf & 255u) == 0u &&
                         ((uintptr_t)W_full->data & 127u) == 0u);
    const float rr_inv_sh = q4_exp2_neg(W_full->scale_exp_bias);
    uint8_t *vscr = has_vtcm ? vtcm->pinned_scratch : (uint8_t *)ctx->worker_dq;
    const q4_vtcm_luts_t *luts = has_vtcm ? &vtcm->luts : NULL;
    if (rr_t32) {
        q4_hvx_quant_q8_g64(x_full, Kf, ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
    } else if (rr_leg) {
        q4_quantize_q8_g32_ref(x_full, Kf, ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
    } else if (!use_ref && !rr_f32 && !rr_bf16 && !rr_p12 && hsz > 0u) {
        q4_note_scalar_fallback(ctx, W_full->layout_mode, W_full->qtype, hsz);
    }
#endif

    float *tmp = ctx->worker_dq;
    float best_v = -1e30f;
    uint32_t best_id = 0u;
    q4_cand_t t16[16];
    uint32_t t16_sz = 0u;
    int did_par_rr = 0;
#ifdef __hexagon__
    if (rr_t32 && hsz >= 64u && q4_session_n_workers(ctx->sess) > 1u) {
        float *rr_vals = (float *)malloc((size_t)hsz * sizeof(float));
        if (rr_vals) {
            q4_rr_t32_job_t rj = { W_full, heap, hsz, ctx->act_q8_buf, ctx->act_d_buf,
                                   ctx->act_sum_buf, vtcm, ctx->worker_dq, logits_out, rr_vals };
            q4_pool_dispatch(ctx->sess, q4_rr_t32_worker, &rj);
            for (uint32_t i = 0u; i < hsz; i++) {
                uint32_t vid = heap[i].id;
                float val = rr_vals[i];
                if (val > best_v || (val == best_v && vid < best_id)) {
                    best_v = val; best_id = vid;
                }
                if (top16_ids && top16_vals) {
                    minheap_push(t16, &t16_sz, 16u, val, vid);
                }
            }
            free(rr_vals);
            did_par_rr = 1;
        }
    }
#endif
    for (uint32_t i = 0u; !did_par_rr && i < hsz; i++) {
        uint32_t vid = heap[i].id;
        float val;
#ifdef __hexagon__
        if (rr_t32) {
            q4_dot_tile32_row_batch_hvx(W_full->qtype, W_full->scale_exp_bias, W_full->data,
                                        vid, Kf, 0u, Kf, ctx->act_q8_buf, ctx->act_d_buf,
                                        ctx->act_sum_buf, 1u, vscr, &val);
        } else if (rr_leg) {
            q4_dot_legacy_row_batch_hvx(W_full->qtype, W_full->layout_mode, W_full->scale_exp_bias,
                                        W_full->data, W_full->plane_off, vid, Kf, 0u, Kf,
                                        ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf,
                                        1u, luts, vscr, &val);
        } else if (rr_f32) {
            val = q4_hvx_dot_f32_f32_v81((const float *)W_full->data + (size_t)vid * Kf, x_full, Kf);
        } else if (rr_bf16) {
            val = q4_hvx_dot_bf16_f32_v81((const uint16_t *)W_full->data + (size_t)vid * Kf, x_full, Kf) * rr_inv_sh;
        } else if (rr_p12) {
            val = q4_p12_dot_row_f32(W_full->data, vid, 0u, Kf, x_full, W_full->scale_exp_bias, 0);
        } else
#endif
        {
            val = q4_dot_row_ref(W_full->qtype, W_full->layout_mode, W_full->flags & Q4_QMODE_MASK,
                                 W_full->scale_exp_bias, W_full->data, W_full->plane_off,
                                 vid, Kf, x_full, tmp);
        }
        if (logits_out) logits_out[vid] = val;
        if (val > best_v || (val == best_v && vid < best_id)) {
            best_v  = val;
            best_id = vid;
        }
        if (top16_ids && top16_vals) {
            minheap_push(t16, &t16_sz, 16u, val, vid);
        }
    }

    if (argmax_out) *argmax_out = best_id;
    if (top16_ids && top16_vals) {
        /* Sort descending (lowest ID breaks ties) */
        for (uint32_t i = 0u; i < t16_sz; i++) {
            for (uint32_t k = i + 1u; k < t16_sz; k++) {
                if (t16[k].score > t16[i].score ||
                    (t16[k].score == t16[i].score && t16[k].id < t16[i].id)) {
                    q4_cand_t s = t16[i]; t16[i] = t16[k]; t16[k] = s;
                }
            }
            top16_ids[i]  = t16[i].id;
            top16_vals[i] = t16[i].score;
        }
        for (uint32_t i = t16_sz; i < 16u; i++) {
            top16_ids[i]  = 0xFFFFFFFFu;
            top16_vals[i] = -FLT_MAX;
        }
    }

    (void)use_ref;
    free(heap);
    if (x_rot_owned) free(x_rot);
    return Q4_OK;
}

/* Arm 7 (#210): 1-pass batched W1_SIGN shortlist across n_rows <= 8 (DFlash2 K=4..7 draft!).
 * Reads the 63.6 MB W1_SIGN table ONCE instead of n_rows times (~7x less DDR scan on DFlash2 k=7),
 * maintaining bit-exact independent per-row top-M min-heaps, then exact reranks each row. */
#define Q4_W1_BATCH_MAX 8u

typedef struct {
    q4_engine_ctx_t *ctx;
    const uint8_t   *w1;
    const uint8_t   *x_bits;       /* [n_rows][Q4_HIDDEN_SIZE / 8] (128B aligned per row!) */
    const uint16_t  *rn16;
    const float     *rn32;
    uint32_t         n_rows;
    uint32_t         K;
    uint32_t         V;
    uint32_t         row_bytes;
    uint32_t         top_m;
    uint32_t         band_lo_end;   /* Arm 22a: 0 => full [0, V); else [0, lo_end) U [hi_start, V) */
    uint32_t         band_hi_start;
    const uint32_t  *scatter_ids;   /* W4A-3 FR-Spec: optional dynamic OOV IDs in [lo_end, hi_start) */
    uint32_t         n_scatter;
    uint8_t          layout_mode;
    int              use_ref;
    const uint64_t  *grammar_mask;
    uint8_t          grammar_pos0_only;
    q4_cand_t       *worker_heaps; /* [Q4_DSP_MAX_WORKERS][n_rows][top_m] */
    uint32_t         worker_hsz[Q4_DSP_MAX_WORKERS][Q4_W1_BATCH_MAX];
#ifdef __hexagon__
    /* Wave 3E (W3E-3): Ping-pong VTCM uDMA for 32-60 MiB W1_SIGN shortlist scan! */
    q4_dma_ctx_t    *dma;
    uint8_t         *vbuf[2];
    uint32_t         chunk_rows;
    int              use_udma;
    uint32_t         ready_seq  __attribute__((aligned(64)));
    uint32_t         done_total __attribute__((aligned(64)));
#endif
} q4_w1_batch_scan_job_t;

static void q4_w1_scan_range(const q4_w1_batch_scan_job_t *j, uint32_t wid,
                             uint32_t v0, uint32_t v1,
                             q4_cand_t *wh_base, uint32_t *hsz) {
    if (v0 >= v1) return;
    const uint32_t nr = j->n_rows;
    const uint32_t rb = j->row_bytes;
    const uint32_t K  = j->K;
    const uint32_t tm = j->top_m;
    const uint8_t *w1 = j->w1;
    const uint16_t *rn16 = j->rn16;
    const float    *rn32 = j->rn32;
    const size_t xb_stride = Q4_HIDDEN_SIZE / 8u; /* 256 B (128B aligned!) */
    const uint64_t *gmask = j->grammar_mask;
    const uint8_t   gpos0 = j->grammar_pos0_only;
    const int fast_w1 = (!j->use_ref && (rb & 127u) == 0u && ((uintptr_t)w1 & 127u) == 0u);
#ifdef __hexagon__
    if (!j->use_ref && !fast_w1) {
        q4_note_scalar_fallback(j->ctx, j->layout_mode, Q4_QT_HVX_W1_SIGN, (v1 - v0) * nr);
    }
    /* Arm 21b: Batched 8-query pinned-register W1 popcount (3.88x faster than 7x scalar calls!). */
    if (fast_w1 && rb == 256u && nr <= Q4_W1_BATCH_MAX && j->ctx->worker_dq) {
        int16_t *corr_buf = (int16_t *)(j->ctx->worker_dq + (size_t)wid * 12288u);
        for (uint32_t v = v0; v < v1; v += 64u) {
            const uint32_t nb = (v + 64u <= v1) ? 64u : (v1 - v);
            if (gmask && (!gpos0 || nr == 1u) && (v & 63u) == 0u && nb == 64u &&
                gmask[v >> 6] == 0ULL) {
                continue;
            }
            q4_hvx_xnor_popcnt_w1_k2048_b8_v81(w1 + (size_t)v * 256u, j->x_bits, nb, corr_buf);
            for (uint32_t i = 0u; i < nb; i++) {
                const uint32_t vv = v + i;
                if (gmask && (!gpos0 || nr == 1u) && !q4_gmask_allow(gmask, vv)) continue;
                float rnw = 1.0f;
                if (rn16)      rnw = q4_f16_to_f32_fast(rn16[vv]);
                else if (rn32) rnw = rn32[vv];
                const int16_t *cr = corr_buf + (size_t)i * 8u;
                for (uint32_t r = 0u; r < nr; r++) {
                    if (!q4_gmask_row_allow(gmask, gpos0, r, vv)) continue;
                    float sc = (rn16 || rn32) ? ((float)cr[r] * rnw) : (float)cr[r];
                    q4_cand_t *rh = wh_base + (size_t)r * tm;
                    if (hsz[r] == tm && (sc < rh[0].score || (sc == rh[0].score && vv > rh[0].id))) continue;
                    minheap_push(rh, &hsz[r], tm, sc, vv);
                }
            }
        }
        return;
    }
#else
    (void)wid;
    (void)fast_w1;
#endif
    for (uint32_t v = v0; v < v1; v++) {
        if (gmask && (!gpos0 || nr == 1u) && !q4_gmask_allow(gmask, v)) continue;
        const uint8_t *wr = w1 + (size_t)v * rb;
        float rnw = 1.0f;
#ifdef __hexagon__
        if (rn16)      rnw = q4_f16_to_f32_fast(rn16[v]);
#else
        if (rn16)      rnw = q4_f16_to_f32_bits(rn16[v]);
#endif
        else if (rn32) rnw = rn32[v];
        for (uint32_t r = 0u; r < nr; r++) {
            if (!q4_gmask_row_allow(gmask, gpos0, r, v)) continue;
            const uint8_t *xb = j->x_bits + (size_t)r * xb_stride;
            int32_t corr;
#ifdef __hexagon__
            if (fast_w1) {
                corr = q4_hvx_xnor_popcnt_w1_v81(wr, xb, rb);
            } else
#endif
            {
                uint32_t mismatches = 0u;
                const uint64_t *a64 = (const uint64_t *)wr;
                const uint64_t *b64 = (const uint64_t *)xb;
                for (uint32_t q = 0u; q < (rb >> 3); q++) {
                    mismatches += (uint32_t)__builtin_popcountll(a64[q] ^ b64[q]);
                }
                corr = (int32_t)K - 2 * (int32_t)mismatches;
            }
            float sc = (rn16 || rn32) ? ((float)corr * rnw) : (float)corr;
            q4_cand_t *rh = wh_base + (size_t)r * tm;
            if (hsz[r] == tm && (sc < rh[0].score || (sc == rh[0].score && v > rh[0].id))) continue;
            minheap_push(rh, &hsz[r], tm, sc, v);
        }
    }
}

#ifdef __hexagon__
/* Wave 3E (W3E-3): Ping-pong VTCM uDMA (bypass_l2=1) for W1_SIGN shortlist scan.
 * Reads w1 from VTCM via 100% HVX vmem (q4_hvx_xnor_popcnt_w1_k2048_b8_v81); rn16/rn32 stays in DDR! */
static void q4_w1_scan_range_udma(q4_w1_batch_scan_job_t *j, uint32_t wid, uint32_t nw,
                                  uint32_t r_start, uint32_t r_end,
                                  q4_cand_t *wh_base, uint32_t *hsz, uint32_t *seq_base) {
    if (r_start >= r_end) return;
    const uint32_t n_other  = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t nr       = j->n_rows;
    const uint32_t tm       = j->top_m;
    const uint32_t chk_r    = j->chunk_rows;
    const uint32_t tot_r    = r_end - r_start;
    const uint32_t n_chunks = (tot_r + chk_r - 1u) / chk_r;
    const uint16_t *rn16    = j->rn16;
    const float    *rn32    = j->rn32;
    int16_t *corr_buf       = (int16_t *)(j->ctx->worker_dq + (size_t)wid * 12288u);

    if (wid == 0u) {
        const uint32_t c0_r = (tot_r < chk_r) ? tot_r : chk_r;
        if (q4_dma_copy_async_1d(j->dma, 0u, j->vbuf[0],
                                 j->w1 + (size_t)r_start * 256u, c0_r * 256u, 1) != Q4_OK) {
            memcpy(j->vbuf[0], j->w1 + (size_t)r_start * 256u, (size_t)c0_r * 256u);
        }
    }
    for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
        const uint32_t cur   = ci & 1u;
        const uint32_t nxt   = cur ^ 1u;
        const uint32_t v_off = r_start + ci * chk_r;
        const uint32_t cur_r = (r_end - v_off < chk_r) ? (r_end - v_off) : chk_r;
        const uint32_t gseq  = *seq_base + ci;

        if (wid == 0u) {
            (void)q4_dma_wait_all(j->dma);
            if (gseq > 0u && n_other > 0u) {
                const uint32_t need = gseq * n_other;
                while (__atomic_load_n(&j->done_total, __ATOMIC_ACQUIRE) < need) {
                    __asm__ volatile("pause(#8)" ::: "memory");
                }
            }
            if (ci + 1u < n_chunks) {
                const uint32_t nv_off = r_start + (ci + 1u) * chk_r;
                const uint32_t nxt_r  = (r_end - nv_off < chk_r) ? (r_end - nv_off) : chk_r;
                if (q4_dma_copy_async_1d(j->dma, nxt, j->vbuf[nxt],
                                         j->w1 + (size_t)nv_off * 256u, nxt_r * 256u, 1) != Q4_OK) {
                    memcpy(j->vbuf[nxt], j->w1 + (size_t)nv_off * 256u, (size_t)nxt_r * 256u);
                }
            }
            __atomic_store_n(&j->ready_seq, gseq + 1u, __ATOMIC_RELEASE);
        } else {
            const uint32_t want = gseq + 1u;
            while (__atomic_load_n(&j->ready_seq, __ATOMIC_ACQUIRE) < want) {
                __asm__ volatile("pause(#8)" ::: "memory");
            }
        }

        const uint8_t *vbase = j->vbuf[cur];
        const uint32_t per   = (cur_r + nw - 1u) / nw;
        const uint32_t l0    = wid * per;
        const uint32_t l1    = (l0 + per < cur_r) ? (l0 + per) : cur_r;
        const uint64_t *gmask = j->grammar_mask;
        const uint8_t   gpos0 = j->grammar_pos0_only;
        for (uint32_t v = l0; v < l1; v += 64u) {
            const uint32_t nb = (v + 64u <= l1) ? 64u : (l1 - v);
            if (gmask && (!gpos0 || nr == 1u) && ((v_off + v) & 63u) == 0u && nb == 64u &&
                gmask[(v_off + v) >> 6] == 0ULL) {
                continue;
            }
            q4_hvx_xnor_popcnt_w1_k2048_b8_v81(vbase + (size_t)v * 256u, j->x_bits, nb, corr_buf);
            for (uint32_t i = 0u; i < nb; ++i) {
                const uint32_t vv = v_off + v + i;
                if (gmask && (!gpos0 || nr == 1u) && !q4_gmask_allow(gmask, vv)) continue;
                float rnw = 1.0f;
                if (rn16)      rnw = q4_f16_to_f32_fast(rn16[vv]);
                else if (rn32) rnw = rn32[vv];
                const int16_t *cr = corr_buf + (size_t)i * 8u;
                for (uint32_t r = 0u; r < nr; ++r) {
                    if (!q4_gmask_row_allow(gmask, gpos0, r, vv)) continue;
                    float sc = (rn16 || rn32) ? ((float)cr[r] * rnw) : (float)cr[r];
                    q4_cand_t *rh = wh_base + (size_t)r * tm;
                    if (hsz[r] == tm && (sc < rh[0].score || (sc == rh[0].score && vv > rh[0].id))) continue;
                    minheap_push(rh, &hsz[r], tm, sc, vv);
                }
            }
        }
        if (wid != 0u) {
            (void)__atomic_fetch_add(&j->done_total, 1u, __ATOMIC_RELEASE);
        }
    }
    if (wid == 0u && n_other > 0u) {
        const uint32_t need_end = (*seq_base + n_chunks) * n_other;
        while (__atomic_load_n(&j->done_total, __ATOMIC_ACQUIRE) < need_end) {
            __asm__ volatile("pause(#8)" ::: "memory");
        }
    }
    *seq_base += n_chunks;
}
#endif

/* Wave 4A (W4A-3): FR-Spec dynamic V_prompt scatter scan across workers (<= 5,536 OOV IDs). */
static void q4_w1_scan_scatter_ids(const q4_w1_batch_scan_job_t *j, uint32_t wid, uint32_t nw,
                                   q4_cand_t *wh_base, uint32_t *hsz) {
    if (!j->scatter_ids || j->n_scatter == 0u) return;
    const uint32_t per = (j->n_scatter + nw - 1u) / nw;
    const uint32_t s0  = wid * per;
    if (s0 >= j->n_scatter) return;
    const uint32_t s1  = (s0 + per < j->n_scatter) ? (s0 + per) : j->n_scatter;

    const uint32_t nr  = j->n_rows;
    const uint32_t rb  = j->row_bytes;
    const uint32_t K   = j->K;
    const uint32_t V   = j->V;
    const uint32_t blo = j->band_lo_end;
    const uint32_t bhi = j->band_hi_start;
    const uint32_t tm  = j->top_m;
    const uint8_t  *w1 = j->w1;
    const uint16_t *rn16 = j->rn16;
    const float    *rn32 = j->rn32;
    const size_t xb_stride = Q4_HIDDEN_SIZE / 8u;
    const int fast_w1 = (!j->use_ref && (rb & 127u) == 0u && ((uintptr_t)w1 & 127u) == 0u);

#ifdef __hexagon__
    if (fast_w1 && rb == 256u && nr <= Q4_W1_BATCH_MAX && j->ctx->worker_dq) {
        uint8_t *wbuf     = (uint8_t *)(j->ctx->worker_dq + (size_t)wid * 12288u);
        int16_t *corr_buf = (int16_t *)wbuf;          /* 1 KiB ([64][8]) */
        uint8_t *pack_w1  = wbuf + 1024u;             /* 16 KiB ([64][256]), 128B aligned */
        uint32_t ids[64];
        uint32_t s = s0;
        while (s < s1) {
            uint32_t nb = 0u;
            while (s < s1 && nb < 64u) {
                const uint32_t vv = j->scatter_ids[s++];
                if (vv < blo || vv >= bhi || vv >= V) continue;
                q4_hvx_memcpy_128b_v81(pack_w1 + (size_t)nb * 256u, w1 + (size_t)vv * 256u, 2u);
                ids[nb++] = vv;
            }
            if (nb == 0u) break;
            q4_hvx_xnor_popcnt_w1_k2048_b8_v81(pack_w1, j->x_bits, nb, corr_buf);
            for (uint32_t i = 0u; i < nb; ++i) {
                const uint32_t vv = ids[i];
                float rnw = 1.0f;
                if (rn16)      rnw = q4_f16_to_f32_fast(rn16[vv]);
                else if (rn32) rnw = rn32[vv];
                const int16_t *cr = corr_buf + (size_t)i * 8u;
                for (uint32_t r = 0u; r < nr; ++r) {
                    if (!q4_gmask_row_allow(j->grammar_mask, j->grammar_pos0_only, r, vv)) continue;
                    const float sc = (rn16 || rn32) ? ((float)cr[r] * rnw) : (float)cr[r];
                    q4_cand_t *rh = wh_base + (size_t)r * tm;
                    if (hsz[r] == tm && (sc < rh[0].score || (sc == rh[0].score && vv > rh[0].id))) continue;
                    minheap_push(rh, &hsz[r], tm, sc, vv);
                }
            }
        }
        return;
    }
#else
    (void)fast_w1;
#endif
    for (uint32_t s = s0; s < s1; ++s) {
        const uint32_t v = j->scatter_ids[s];
        if (v < blo || v >= bhi || v >= V) continue;
        const uint8_t *wr = w1 + (size_t)v * rb;
        float rnw = 1.0f;
#ifdef __hexagon__
        if (rn16)      rnw = q4_f16_to_f32_fast(rn16[v]);
#else
        if (rn16)      rnw = q4_f16_to_f32_bits(rn16[v]);
#endif
        else if (rn32) rnw = rn32[v];
        for (uint32_t r = 0u; r < nr; ++r) {
            if (!q4_gmask_row_allow(j->grammar_mask, j->grammar_pos0_only, r, v)) continue;
            const uint8_t *xb = j->x_bits + (size_t)r * xb_stride;
            int32_t corr;
#ifdef __hexagon__
            if (fast_w1) {
                corr = q4_hvx_xnor_popcnt_w1_v81(wr, xb, rb);
            } else
#endif
            {
                uint32_t mismatches = 0u;
                const uint64_t *a64 = (const uint64_t *)wr;
                const uint64_t *b64 = (const uint64_t *)xb;
                for (uint32_t q = 0u; q < (rb >> 3); ++q) {
                    mismatches += (uint32_t)__builtin_popcountll(a64[q] ^ b64[q]);
                }
                corr = (int32_t)K - 2 * (int32_t)mismatches;
            }
            const float sc = (rn16 || rn32) ? ((float)corr * rnw) : (float)corr;
            q4_cand_t *rh = wh_base + (size_t)r * tm;
            if (hsz[r] == tm && (sc < rh[0].score || (sc == rh[0].score && v > rh[0].id))) continue;
            minheap_push(rh, &hsz[r], tm, sc, v);
        }
    }
}

static void q4_w1_batch_scan_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_w1_batch_scan_job_t *j = (q4_w1_batch_scan_job_t *)arg;
    if (wid >= Q4_DSP_MAX_WORKERS) return;
    const uint32_t nr = j->n_rows;
    const uint32_t tm = j->top_m;
    q4_cand_t *wh_base = j->worker_heaps + (size_t)wid * nr * tm;
    uint32_t hsz[Q4_W1_BATCH_MAX];
    for (uint32_t r = 0u; r < nr; r++) hsz[r] = 0u;

    const int banded = (j->band_lo_end > 0u && j->band_lo_end < j->band_hi_start &&
                        j->band_hi_start <= j->V);
#ifdef __hexagon__
    if (j->use_udma) {
        uint32_t seq_base = 0u;
        if (banded) {
            q4_w1_scan_range_udma(j, wid, nw, 0u, j->band_lo_end, wh_base, hsz, &seq_base);
            q4_w1_scan_range_udma(j, wid, nw, j->band_hi_start, j->V, wh_base, hsz, &seq_base);
            if (j->scatter_ids && j->n_scatter > 0u) {
                q4_w1_scan_scatter_ids(j, wid, nw, wh_base, hsz);
            }
        } else {
            q4_w1_scan_range_udma(j, wid, nw, 0u, j->V, wh_base, hsz, &seq_base);
        }
        for (uint32_t r = 0u; r < nr; r++) j->worker_hsz[wid][r] = hsz[r];
        return;
    }
#endif
    if (banded) {
        const uint32_t lo_n = j->band_lo_end;
        const uint32_t lo_c = (lo_n + nw - 1u) / nw;
        const uint32_t lo0  = wid * lo_c;
        if (lo0 < lo_n) {
            const uint32_t lo1 = (lo0 + lo_c < lo_n) ? (lo0 + lo_c) : lo_n;
            q4_w1_scan_range(j, wid, lo0, lo1, wh_base, hsz);
        }
        const uint32_t hi_n = j->V - j->band_hi_start;
        if (hi_n > 0u) {
            const uint32_t hi_c = (hi_n + nw - 1u) / nw;
            const uint32_t ho0  = wid * hi_c;
            if (ho0 < hi_n) {
                const uint32_t ho1 = (ho0 + hi_c < hi_n) ? (ho0 + hi_c) : hi_n;
                q4_w1_scan_range(j, wid, j->band_hi_start + ho0, j->band_hi_start + ho1,
                                 wh_base, hsz);
            }
        }
        if (j->scatter_ids && j->n_scatter > 0u) {
            q4_w1_scan_scatter_ids(j, wid, nw, wh_base, hsz);
        }
    } else {
        const uint32_t chunk = (j->V + nw - 1u) / nw;
        const uint32_t v0 = wid * chunk;
        if (v0 < j->V) {
            const uint32_t v1 = (v0 + chunk < j->V) ? (v0 + chunk) : j->V;
            q4_w1_scan_range(j, wid, v0, v1, wh_base, hsz);
        }
    }
    for (uint32_t r = 0u; r < nr; r++) j->worker_hsz[wid][r] = hsz[r];
}

#ifdef __hexagon__
/* Arm 21b: Single-dispatch batched TILE32 rerank across ALL n_rows <= 8 (saves 6 barriers/step!). */
typedef struct {
    const q4_tensor_view_t *W_full;
    const q4_cand_t        *heaps;       /* [n_rows * top_m] */
    uint32_t                hsz[Q4_W1_BATCH_MAX];
    uint32_t                off[Q4_W1_BATCH_MAX];
    uint32_t                n_rows;
    uint32_t                top_m;
    uint32_t                total_tasks;
    const int8_t           *xq_all;      /* [n_rows, Kf] */
    const float            *xd_all;      /* [n_rows, Kf/64] */
    const int32_t          *xs_all;      /* [n_rows, Kf/64] */
    q4_vtcm_arena_t        *vtcm;
    float                  *worker_dq;
    float                  *logits_out;  /* NULL or [n_rows, V] */
    uint32_t                V;
    float                  *vals_out;    /* [n_rows * top_m] */
} q4_rr_t32_batch_job_t;

static void q4_rr_t32_batch_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_rr_t32_batch_job_t *j = (const q4_rr_t32_batch_job_t *)arg;
    const uint32_t chunk = (j->total_tasks + nw - 1u) / nw;
    const uint32_t g0 = wid * chunk;
    if (g0 >= j->total_tasks) return;
    const uint32_t g1 = (g0 + chunk < j->total_tasks) ? (g0 + chunk) : j->total_tasks;
    const uint32_t Kf = j->W_full->k_cols;
    const uint32_t ng = Kf >> 6;
    const uint16_t qt = j->W_full->qtype;
    const int8_t   sb = j->W_full->scale_exp_bias;
    const uint8_t *base = j->W_full->data;
    uint8_t *vscr = (j->vtcm && j->vtcm->pinned_scratch && j->vtcm->pinned_stride >= 2048u &&
                     wid < Q4_DSP_MAX_WORKERS)
                  ? (j->vtcm->pinned_scratch + (size_t)wid * j->vtcm->pinned_stride)
                  : (uint8_t *)(j->worker_dq + (size_t)wid * 12288u);

    uint32_t r = 0u;
    while (r + 1u < j->n_rows && j->off[r + 1u] <= g0) r++;
    for (uint32_t g = g0; g < g1; g++) {
        while (r + 1u < j->n_rows && j->off[r + 1u] <= g) r++;
        const uint32_t i = g - j->off[r];
        if (i + 4u < j->hsz[r]) {
            q4_prefetch_tile32_row(qt, base, j->heaps[(size_t)r * j->top_m + i + 4u].id, Kf, 0u, Kf);
        }
        const uint32_t vid = j->heaps[(size_t)r * j->top_m + i].id;
        float val;
        q4_dot_tile32_row_batch_hvx(qt, sb, base, vid, Kf, 0u, Kf,
                                    j->xq_all + (size_t)r * Kf,
                                    j->xd_all + (size_t)r * ng,
                                    j->xs_all + (size_t)r * ng,
                                    1u, vscr, &val);
        j->vals_out[(size_t)r * j->top_m + i] = val;
        if (j->logits_out) j->logits_out[(size_t)r * j->V + vid] = val;
    }
}

/* v2.0 Stage-2 Sorted + Deduplicated TILE32 Rerank (0-ULP bit-exact!):
 * Groups shared candidate vid across n_rows<=8 tokens in strictly ascending vid order
 * so each unique W6_G64 row is read from DDR 1x (L1D-hot for tokens 2..8 + L2 32-row tile locality). */
typedef struct {
    const q4_rr_t32_batch_job_t *base;
    const uint64_t              *sorted_keys; /* ((uint64_t)vid << 20) | (r << 16) | i */
    const uint32_t              *uniq_vid;
    const uint32_t              *uniq_off;
    uint32_t                     n_uniq;
} q4_rr_t32_uniq_job_t;

static void q4_rr_t32_uniq_worker(void *arg, uint32_t wid, uint32_t nw) {
    const q4_rr_t32_uniq_job_t  *u = (const q4_rr_t32_uniq_job_t *)arg;
    const q4_rr_t32_batch_job_t *j = u->base;
    const uint32_t chunk = (u->n_uniq + nw - 1u) / nw;
    const uint32_t u0    = wid * chunk;
    if (u0 >= u->n_uniq) return;
    const uint32_t u1    = (u0 + chunk < u->n_uniq) ? (u0 + chunk) : u->n_uniq;
    const uint32_t Kf    = j->W_full->k_cols;
    const uint32_t ng    = Kf >> 6;
    const uint16_t qt    = j->W_full->qtype;
    const int8_t   sb    = j->W_full->scale_exp_bias;
    const uint8_t *wbase = j->W_full->data;
    uint8_t *vscr = (j->vtcm && j->vtcm->pinned_scratch && j->vtcm->pinned_stride >= 2048u &&
                     wid < Q4_DSP_MAX_WORKERS)
                  ? (j->vtcm->pinned_scratch + (size_t)wid * j->vtcm->pinned_stride)
                  : (uint8_t *)(j->worker_dq + (size_t)wid * 12288u);
    /* Wave 3C-2 (D4): Disjoint per-worker gather area inside worker_dq (+2048 B -> 46 KiB free!)
     * so non-contiguous token subsets sharing vid execute in ONE batched q4_dot_tile32_row_batch_hvx! */
    uint8_t *gbase = (uint8_t *)(j->worker_dq + (size_t)wid * 12288u) + 2048u;
    const size_t xq_gb = ((size_t)Q4_W1_BATCH_MAX * Kf + 127u) & ~(size_t)127u;
    const size_t xd_gb = ((size_t)Q4_W1_BATCH_MAX * ng * sizeof(float) + 127u) & ~(size_t)127u;
    const int can_gather = (j->worker_dq != NULL && (xq_gb + 2u * xd_gb <= 47104u)) ? 1 : 0;

    for (uint32_t idx = u0; idx < u1; idx++) {
        if (idx + 4u < u1) {
            q4_prefetch_tile32_row(qt, wbase, u->uniq_vid[idx + 4u], Kf, 0u, Kf);
        }
        const uint32_t vid = u->uniq_vid[idx];
        const uint32_t p0  = u->uniq_off[idx];
        const uint32_t p1  = u->uniq_off[idx + 1u];

        /* Collect distinct token indices r_list[0..nr-1] (p0..p1 is non-decreasing in r). */
        uint8_t  r_list[Q4_W1_BATCH_MAX];
        int8_t   r_slot[Q4_W1_BATCH_MAX];
        uint32_t nr = 0u;
        for (uint32_t k = 0u; k < Q4_W1_BATCH_MAX; ++k) r_slot[k] = -1;
        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t r = (uint32_t)((u->sorted_keys[p] >> 16) & 0xFu);
            if (r < Q4_W1_BATCH_MAX && r_slot[r] < 0) {
                r_slot[r]    = (int8_t)nr;
                r_list[nr++] = (uint8_t)r;
            }
        }
        float vals[Q4_W1_BATCH_MAX];
        if (nr == 1u) {
            const uint32_t r0 = r_list[0];
            q4_dot_tile32_row_batch_hvx(qt, sb, wbase, vid, Kf, 0u, Kf,
                                        j->xq_all + (size_t)r0 * Kf,
                                        j->xd_all + (size_t)r0 * ng,
                                        j->xs_all + (size_t)r0 * ng,
                                        1u, vscr, &vals[0]);
        } else if (nr > 1u && (uint32_t)(r_list[nr - 1u] - r_list[0]) + 1u == nr) {
            const uint32_t r0 = r_list[0];
            q4_dot_tile32_row_batch_hvx(qt, sb, wbase, vid, Kf, 0u, Kf,
                                        j->xq_all + (size_t)r0 * Kf,
                                        j->xd_all + (size_t)r0 * ng,
                                        j->xs_all + (size_t)r0 * ng,
                                        nr, vscr, vals);
        } else if (nr > 1u && can_gather) {
            int8_t  *xq_g = (int8_t  *)gbase;
            float   *xd_g = (float   *)(gbase + xq_gb);
            int32_t *xs_g = (int32_t *)(gbase + xq_gb + xd_gb);
            for (uint32_t ti = 0u; ti < nr; ++ti) {
                const uint32_t r = r_list[ti];
                memcpy(xq_g + (size_t)ti * Kf, j->xq_all + (size_t)r * Kf, Kf);
                memcpy(xd_g + (size_t)ti * ng, j->xd_all + (size_t)r * ng, (size_t)ng * sizeof(float));
                memcpy(xs_g + (size_t)ti * ng, j->xs_all + (size_t)r * ng, (size_t)ng * sizeof(int32_t));
            }
            q4_dot_tile32_row_batch_hvx(qt, sb, wbase, vid, Kf, 0u, Kf,
                                        xq_g, xd_g, xs_g, nr, vscr, vals);
        } else {
            for (uint32_t ti = 0u; ti < nr; ++ti) {
                const uint32_t r = r_list[ti];
                q4_dot_tile32_row_batch_hvx(qt, sb, wbase, vid, Kf, 0u, Kf,
                                            j->xq_all + (size_t)r * Kf,
                                            j->xd_all + (size_t)r * ng,
                                            j->xs_all + (size_t)r * ng,
                                            1u, vscr, &vals[ti]);
            }
        }
        for (uint32_t p = p0; p < p1; ++p) {
            const uint64_t key = u->sorted_keys[p];
            const uint32_t r   = (uint32_t)((key >> 16) & 0xFu);
            const uint32_t i   = (uint32_t)(key & 0xFFFFu);
            const float    val = vals[(uint32_t)r_slot[r]];
            j->vals_out[(size_t)r * j->top_m + i] = val;
            if (j->logits_out) j->logits_out[(size_t)r * j->V + vid] = val;
        }
    }
}

static __attribute__((noinline)) void q4_rr_t32_batch_run(q4_engine_ctx_t *ctx,
                                                          q4_rr_t32_batch_job_t *brj) {
    const uint32_t N  = brj->total_tasks;
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    if (N == 0u) return;

    if (brj->n_rows >= 2u && brj->n_rows <= 8u && N >= 64u && N <= 16384u &&
        brj->top_m <= 65535u && brj->V <= 0x00FFFFFFu) {
        const size_t keys_b = (((size_t)N * sizeof(uint64_t)) + 63u) & ~(size_t)63u;
        const size_t uv_b   = (((size_t)N * sizeof(uint32_t)) + 63u) & ~(size_t)63u;
        const size_t uo_b   = ((((size_t)N + 1u) * sizeof(uint32_t)) + 63u) & ~(size_t)63u;
        const size_t need   = 2u * keys_b + uv_b + uo_b;
        uint8_t *ws = NULL;
        int ws_owned = 0;
        if (ctx->buf_tmp_a && ctx->max_batch_k > 0u) {
            const size_t cap_a = (size_t)ctx->max_batch_k * 8192u * sizeof(float);
            const uintptr_t a_lo = (uintptr_t)ctx->buf_tmp_a;
            const uintptr_t a_hi = a_lo + cap_a;
            const uintptr_t h_lo = (uintptr_t)brj->heaps;
            const uintptr_t h_hi = h_lo + (size_t)brj->n_rows * brj->top_m * sizeof(q4_cand_t);
            const uintptr_t v_lo = (uintptr_t)brj->vals_out;
            const uintptr_t v_hi = v_lo + (size_t)brj->n_rows * brj->top_m * sizeof(float);
            const uintptr_t l_lo = (uintptr_t)brj->logits_out;
            const uintptr_t l_hi = brj->logits_out ? (l_lo + (size_t)brj->n_rows * brj->V * sizeof(float)) : 0u;
            if (cap_a >= need &&
                (h_hi <= a_lo || h_lo >= a_hi) &&
                (v_hi <= a_lo || v_lo >= a_hi) &&
                (!brj->logits_out || l_hi <= a_lo || l_lo >= a_hi)) {
                ws = (uint8_t *)ctx->buf_tmp_a;
            }
        }
        if (!ws) {
            ws = (uint8_t *)malloc(need);
            ws_owned = (ws != NULL);
        }
        if (ws) {
            uint64_t *ka       = (uint64_t *)ws;
            uint64_t *kb       = (uint64_t *)(ws + keys_b);
            uint32_t *uniq_vid = (uint32_t *)(ws + 2u * keys_b);
            uint32_t *uniq_off = (uint32_t *)(ws + 2u * keys_b + uv_b);
            uint32_t pos = 0u;
            for (uint32_t r = 0u; r < brj->n_rows; r++) {
                const q4_cand_t *hr = brj->heaps + (size_t)r * brj->top_m;
                const uint32_t   hc = brj->hsz[r];
                const uint64_t   rb = (uint64_t)r << 16;
                for (uint32_t i = 0u; i < hc; i++) {
                    ka[pos++] = ((uint64_t)hr[i].id << 20) | rb | (uint64_t)i;
                }
            }
            const uint32_t n_pass = (brj->V > 65536u) ? 3u : 2u;
            uint64_t *src = ka;
            uint64_t *dst = kb;
            uint32_t  cnt[256];
            for (uint32_t pass = 0u; pass < n_pass; pass++) {
                const uint32_t sh = 20u + pass * 8u;
                memset(cnt, 0, sizeof(cnt));
                for (uint32_t k = 0u; k < pos; k++) {
                    cnt[(src[k] >> sh) & 0xFFu]++;
                }
                uint32_t acc = 0u;
                for (uint32_t b = 0u; b < 256u; b++) {
                    uint32_t c = cnt[b];
                    cnt[b] = acc;
                    acc += c;
                }
                for (uint32_t k = 0u; k < pos; k++) {
                    uint64_t v = src[k];
                    dst[cnt[(v >> sh) & 0xFFu]++] = v;
                }
                uint64_t *tmp = src; src = dst; dst = tmp;
            }
            uint32_t nu = 0u;
            uint32_t p  = 0u;
            while (p < pos) {
                const uint32_t vid = (uint32_t)(src[p] >> 20);
                uniq_vid[nu] = vid;
                uniq_off[nu] = p;
                p++;
                while (p < pos && (uint32_t)(src[p] >> 20) == vid) p++;
                nu++;
            }
            uniq_off[nu] = pos;

            q4_rr_t32_uniq_job_t uj;
            uj.base        = brj;
            uj.sorted_keys = src;
            uj.uniq_vid    = uniq_vid;
            uj.uniq_off    = uniq_off;
            uj.n_uniq      = nu;
            if (nw > 1u && nu > 1u) {
                q4_pool_dispatch(ctx->sess, q4_rr_t32_uniq_worker, &uj);
            } else if (nu > 0u) {
                q4_rr_t32_uniq_worker(&uj, 0u, 1u);
            }
            if (ws_owned) free(ws);
            return;
        }
    }

    if (nw > 1u && N > 1u) {
        q4_pool_dispatch(ctx->sess, q4_rr_t32_batch_worker, brj);
    } else {
        q4_rr_t32_batch_worker(brj, 0u, 1u);
    }
}
#endif

/* =========================================================================
 * Wave v2.2 (#1533): 2-Bit Gaussian Lloyd-Max FWHT-128 V6_vlutvvb LM-Head
 * Shortlist Scanner (TILE128_W2, M=1..8 single-pass batched scan).
 *   - 0 B HVX stack frame: per-worker acc[6*128] + sc[128] live in reusable
 *     ctx->buf_shortlist_ws (0 per-step malloc/free!).
 *   - Supports full vocab [0, V) and optional banded [0, lo) U [hi, V) +
 *     FR-Spec dynamic prompt IDs, followed by shared Stage-2 exact W_full rerank.
 * ========================================================================= */
typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t *ctx;
    const uint8_t   *w2_tiles;      /* Plane 0: (V/128) contiguous TILE128 blocks */
    const uint16_t  *alpha_f16;     /* Plane 1: V IEEE-754 FP16 row RMS scales */
    const uint8_t   *luts_u8;       /* [n_rows][lut_stride] 128B-aligned V6_vlutvvb LUTs */
    uint32_t         lut_stride;    /* q4_w2_lmhead_lut_bytes(K) = 16,384 @ K=2048 */
    float            inv_scale_x[Q4_W1_BATCH_MAX];
    uint32_t         n_rows;
    uint32_t         K;
    uint32_t         V;
    uint32_t         top_m;
    uint32_t         band_lo_end;
    uint32_t         band_hi_start;
    const uint32_t  *scatter_ids;
    uint32_t         n_scatter;
    const uint64_t  *grammar_mask;
    uint8_t          grammar_pos0_only;
    int              use_ref;
    q4_cand_t       *worker_heaps;  /* [Q4_DSP_MAX_WORKERS][n_rows][top_m] */
    uint32_t         worker_hsz[Q4_DSP_MAX_WORKERS][Q4_W1_BATCH_MAX];
    uint8_t         *worker_scratch;/* [Q4_DSP_MAX_WORKERS][3712 B] (acc[6*128] + sc[128] + pmask[128]) */
#ifdef __hexagon__
    q4_dma_ctx_t    *dma;
    uint8_t         *vbuf[2];
    uint32_t         chunk_tiles;
    int              use_udma;
    uint32_t         ready_seq  __attribute__((aligned(64)));
    uint32_t         done_total __attribute__((aligned(64)));
#endif
} q4_w2_batch_scan_job_t;

static void q4_w2_score_tile_ptr_push(const q4_w2_batch_scan_job_t *j,
                                      uint32_t wid, uint32_t ti,
                                      const uint8_t *tile_ptr,
                                      int32_t *w_acc, float *w_sc,
                                      uint8_t *w_pmask,
                                      const uint8_t *row_mask_128) {
    const uint32_t K          = j->K;
    const uint32_t nr         = j->n_rows;
    const uint32_t top_m      = j->top_m;
    const uint16_t *alpha_ptr = j->alpha_f16 + (size_t)ti * Q4_W2_TILE_ROWS;
    const uint32_t v_base     = ti * Q4_W2_TILE_ROWS;
    const uint32_t blo        = j->band_lo_end;
    const uint32_t bhi        = j->band_hi_start;
    const int      use_band   = (blo > 0u && blo < bhi) ? 1 : 0;

    for (uint32_t r0 = 0u; r0 < nr; r0 += Q4_W2_MAX_BATCH_M) {
        const uint32_t bm = (nr - r0 > Q4_W2_MAX_BATCH_M) ? Q4_W2_MAX_BATCH_M : (nr - r0);
        const uint8_t *lbase = j->luts_u8 + (size_t)r0 * j->lut_stride;
#ifdef __hexagon__
        if (!j->use_ref && ((uintptr_t)tile_ptr & 127u) == 0u &&
            ((uintptr_t)lbase & 127u) == 0u) {
            if (bm == 1u) {
                q4_hvx_lmhead_w2_tile128_k1_v81(tile_ptr, lbase, K, w_acc);
            } else {
                q4_hvx_lmhead_w2_tile128_km_v81(tile_ptr, lbase, j->lut_stride, bm, K, w_acc);
            }
        } else
#endif
        {
            q4_w2_lmhead_tile128_km_ref(tile_ptr, lbase, j->lut_stride, bm, K, w_acc);
        }
        for (uint32_t b = 0u; b < bm; ++b) {
            const uint32_t rr = r0 + b;
            const int32_t *acc_b = w_acc + (size_t)b * Q4_W2_TILE_ROWS;
            q4_cand_t *lh = j->worker_heaps + ((size_t)wid * nr + rr) * top_m;
            uint32_t hsz  = j->worker_hsz[wid][rr];
            const uint64_t *rm = (j->grammar_mask && (!j->grammar_pos0_only || rr == 0u))
                               ? j->grammar_mask : NULL;
            if (rm && (rm[ti * 2u] | rm[ti * 2u + 1u]) == 0ULL) continue;

            /* Wave 1K/150 D2b: When worker min-heap is full (97%+ of tiles), fuse HVX scale +
             * in-register threshold compare against lh[0].score (fast-rejects ~85-95% of tiles
             * with 0 stores and skips ~99% of scalar minheap_push calls, 0-diff exact!). */
            if (hsz == top_m && !j->use_ref) {
                uint32_t any_pass;
#ifdef __hexagon__
                if (((uintptr_t)alpha_ptr & 127u) == 0u) {
                    any_pass = q4_hvx_lmhead_w2_scale_filter_128_v81(
                        acc_b, alpha_ptr, j->inv_scale_x[rr], lh[0].score, w_sc, w_pmask);
                } else
#endif
                {
                    any_pass = q4_w2_lmhead_scale_filter_128_ref(
                        acc_b, alpha_ptr, j->inv_scale_x[rr], lh[0].score, w_sc, w_pmask);
                }
                if (!any_pass) continue;
                const uint64_t *pm64 = (const uint64_t *)w_pmask;
                const int tile_unbanded = (!use_band || (v_base + Q4_W2_TILE_ROWS <= blo) || (v_base >= bhi));
                const uint64_t m0 = rm ? rm[ti * 2u]      : ~0ULL;
                const uint64_t m1 = rm ? rm[ti * 2u + 1u] : ~0ULL;
                for (uint32_t g = 0u; g < 16u; ++g) {
                    uint64_t m = pm64[g];
                    if (!m) continue;
                    const uint32_t base_l = g << 3;
                    while (m) {
                        const uint32_t bit  = (uint32_t)__builtin_ctzll(m);
                        const uint32_t lane = base_l + (bit >> 3);
                        m &= ~(0xFFULL << (bit & ~7u));
                        if (rm) {
                            const uint64_t mw = (lane < 64u) ? m0 : m1;
                            if (((mw >> (lane & 63u)) & 1ULL) == 0ULL) continue;
                        }
                        if (row_mask_128 && !row_mask_128[lane]) continue;
                        const uint32_t vid = v_base + lane;
                        if (!tile_unbanded && !row_mask_128 && vid >= blo && vid < bhi) continue;
                        minheap_push(lh, &hsz, top_m, w_sc[lane], vid);
                    }
                }
                ((q4_w2_batch_scan_job_t *)j)->worker_hsz[wid][rr] = hsz;
                continue;
            }

#ifdef __hexagon__
            if (!j->use_ref && ((uintptr_t)alpha_ptr & 127u) == 0u) {
                q4_hvx_lmhead_w2_scale_128_v81(acc_b, alpha_ptr, j->inv_scale_x[rr], w_sc);
            } else
#endif
            {
                q4_w2_lmhead_scale_128_ref(acc_b, alpha_ptr, j->inv_scale_x[rr], w_sc);
            }
            if (rm) {
                const uint64_t m0 = rm[ti * 2u];
                const uint64_t m1 = rm[ti * 2u + 1u];
                for (uint32_t lane = 0u; lane < Q4_W2_TILE_ROWS; ++lane) {
                    const uint64_t mw = (lane < 64u) ? m0 : m1;
                    if (((mw >> (lane & 63u)) & 1ULL) == 0ULL) continue;
                    if (row_mask_128 && !row_mask_128[lane]) continue;
                    const uint32_t vid = v_base + lane;
                    if (use_band && !row_mask_128 && vid >= blo && vid < bhi) continue;
                    minheap_push(lh, &hsz, top_m, w_sc[lane], vid);
                }
            } else if (row_mask_128) {
                for (uint32_t lane = 0u; lane < Q4_W2_TILE_ROWS; ++lane) {
                    if (row_mask_128[lane]) {
                        minheap_push(lh, &hsz, top_m, w_sc[lane], v_base + lane);
                    }
                }
            } else if (!use_band || (v_base + Q4_W2_TILE_ROWS <= blo) || (v_base >= bhi)) {
                for (uint32_t lane = 0u; lane < Q4_W2_TILE_ROWS; ++lane) {
                    minheap_push(lh, &hsz, top_m, w_sc[lane], v_base + lane);
                }
            } else {
                for (uint32_t lane = 0u; lane < Q4_W2_TILE_ROWS; ++lane) {
                    const uint32_t vid = v_base + lane;
                    if (vid < blo || vid >= bhi) {
                        minheap_push(lh, &hsz, top_m, w_sc[lane], vid);
                    }
                }
            }
            ((q4_w2_batch_scan_job_t *)j)->worker_hsz[wid][rr] = hsz;
        }
    }
}

static inline void q4_w2_score_tile_push(const q4_w2_batch_scan_job_t *j,
                                         uint32_t wid, uint32_t ti,
                                         int32_t *w_acc, float *w_sc,
                                         uint8_t *w_pmask,
                                         const uint8_t *row_mask_128) {
    const size_t tile_bytes = q4_w2_lmhead_tile_bytes(j->K);
    q4_w2_score_tile_ptr_push(j, wid, ti, j->w2_tiles + (size_t)ti * tile_bytes,
                              w_acc, w_sc, w_pmask, row_mask_128);
}

#ifdef __hexagon__
/* Double-buffered VTCM uDMA (bypass_l2=1) ping-pong for TILE128_W2 scan (~75.4 GB/s vs 44.4 GB/s L2!):
 * tile_ptr lives in VTCM (100% HVX vmem loads); alpha_f16, luts_u8, w_acc/w_sc stay in L1D-cached DDR! */
static void q4_w2_scan_range_udma(q4_w2_batch_scan_job_t *j, uint32_t wid, uint32_t nw,
                                  uint32_t t_start, uint32_t t_end,
                                  int32_t *w_acc, float *w_sc, uint8_t *w_pmask, uint32_t *seq_base) {
    if (t_start >= t_end) return;
    const uint32_t n_other    = (nw > 1u) ? (nw - 1u) : 0u;
    const size_t   tile_bytes = q4_w2_lmhead_tile_bytes(j->K);
    const uint32_t chk_t      = j->chunk_tiles;
    const uint32_t tot_t      = t_end - t_start;
    const uint32_t n_chunks   = (tot_t + chk_t - 1u) / chk_t;

    if (wid == 0u) {
        const uint32_t c0_t = (tot_t < chk_t) ? tot_t : chk_t;
        const uint32_t c0_b = (uint32_t)((size_t)c0_t * tile_bytes);
        if (q4_dma_copy_async_1d(j->dma, 0u, j->vbuf[0],
                                 j->w2_tiles + (size_t)t_start * tile_bytes, c0_b, 1) != Q4_OK) {
            memcpy(j->vbuf[0], j->w2_tiles + (size_t)t_start * tile_bytes, c0_b);
        }
    }
    for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
        const uint32_t cur   = ci & 1u;
        const uint32_t nxt   = cur ^ 1u;
        const uint32_t t_off = t_start + ci * chk_t;
        const uint32_t cur_t = (t_end - t_off < chk_t) ? (t_end - t_off) : chk_t;
        const uint32_t gseq  = *seq_base + ci;

        if (wid == 0u) {
            if (gseq > 0u && n_other > 0u) {
                const uint32_t need = gseq * n_other;
                while (__atomic_load_n(&j->done_total, __ATOMIC_ACQUIRE) < need) {
                    __asm__ volatile("pause(#8)" ::: "memory");
                }
            }
            if (ci + 1u < n_chunks) {
                const uint32_t nt_off = t_start + (ci + 1u) * chk_t;
                const uint32_t nxt_t  = (t_end - nt_off < chk_t) ? (t_end - nt_off) : chk_t;
                const uint32_t nxt_b  = (uint32_t)((size_t)nxt_t * tile_bytes);
                if (q4_dma_link_1d(j->dma, cur, nxt, j->vbuf[nxt],
                                   j->w2_tiles + (size_t)nt_off * tile_bytes, nxt_b, 1) != Q4_OK) {
                    memcpy(j->vbuf[nxt], j->w2_tiles + (size_t)nt_off * tile_bytes, nxt_b);
                }
            }
            (void)q4_dma_wait_slot(j->dma, cur);
            __atomic_store_n(&j->ready_seq, gseq + 1u, __ATOMIC_RELEASE);
        } else {
            const uint32_t want = gseq + 1u;
            while (__atomic_load_n(&j->ready_seq, __ATOMIC_ACQUIRE) < want) {
                __asm__ volatile("pause(#8)" ::: "memory");
            }
        }

        const uint8_t *vbase = j->vbuf[cur];
        const uint32_t l0    = (uint32_t)(((uint64_t)cur_t * wid) / nw);
        const uint32_t l1    = (uint32_t)(((uint64_t)cur_t * (wid + 1u)) / nw);
        const int skip_zero_tiles = (j->grammar_mask && (!j->grammar_pos0_only || j->n_rows == 1u)) ? 1 : 0;
        for (uint32_t lt = l0; lt < l1; ++lt) {
            const uint32_t ti = t_off + lt;
            if (skip_zero_tiles && (j->grammar_mask[ti * 2u] | j->grammar_mask[ti * 2u + 1u]) == 0ULL) {
                continue;
            }
            q4_w2_score_tile_ptr_push(j, wid, ti,
                                      vbase + (size_t)lt * tile_bytes,
                                      w_acc, w_sc, w_pmask, NULL);
        }
        if (wid != 0u) {
            (void)__atomic_fetch_add(&j->done_total, 1u, __ATOMIC_RELEASE);
        }
    }
    if (wid == 0u && n_other > 0u) {
        const uint32_t need_end = (*seq_base + n_chunks) * n_other;
        while (__atomic_load_n(&j->done_total, __ATOMIC_ACQUIRE) < need_end) {
            __asm__ volatile("pause(#8)" ::: "memory");
        }
    }
    *seq_base += n_chunks;
}
#endif

static void q4_w2_batch_scan_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_w2_batch_scan_job_t *j = (q4_w2_batch_scan_job_t *)arg;
    if (wid >= Q4_DSP_MAX_WORKERS) return;
    const uint32_t n_tiles    = j->V / Q4_W2_TILE_ROWS;
    const uint32_t blo        = j->band_lo_end;
    const uint32_t bhi        = j->band_hi_start;
    const int      use_band   = (blo > 0u && blo < bhi) ? 1 : 0;
    const size_t   tile_bytes = q4_w2_lmhead_tile_bytes(j->K);
    uint8_t *wscr    = j->worker_scratch + (size_t)wid * 4736u;
    int32_t *w_acc   = (int32_t *)wscr;          /* 8 * 128 * 4 = 4,096 B */
    float   *w_sc    = (float *)(wscr + 4096u);  /* 128 * 4 = 512 B */
    uint8_t *w_pmask = wscr + 4608u;             /* 128 B pass mask (128B aligned) */

    for (uint32_t r = 0u; r < j->n_rows; ++r) j->worker_hsz[wid][r] = 0u;

#ifdef __hexagon__
    if (j->use_udma) {
        uint32_t seq_base = 0u;
        if (use_band) {
            const uint32_t lo_te = (blo + Q4_W2_TILE_ROWS - 1u) / Q4_W2_TILE_ROWS;
            const uint32_t hi_ts = bhi / Q4_W2_TILE_ROWS;
            if (lo_te >= hi_ts) {
                q4_w2_scan_range_udma(j, wid, nw, 0u, n_tiles, w_acc, w_sc, w_pmask, &seq_base);
            } else {
                q4_w2_scan_range_udma(j, wid, nw, 0u, lo_te, w_acc, w_sc, w_pmask, &seq_base);
                q4_w2_scan_range_udma(j, wid, nw, hi_ts, n_tiles, w_acc, w_sc, w_pmask, &seq_base);
            }
        } else {
            q4_w2_scan_range_udma(j, wid, nw, 0u, n_tiles, w_acc, w_sc, w_pmask, &seq_base);
        }
    } else
#endif
    {
        const uint32_t t0 = (uint32_t)(((uint64_t)n_tiles * wid) / nw);
        const uint32_t t1 = (uint32_t)(((uint64_t)n_tiles * (wid + 1u)) / nw);
#ifdef __hexagon__
        q4_vtcm_arena_t *vtcm_p = q4_session_vtcm(j->ctx->sess);
        const int do_l2f = (!j->use_ref && vtcm_p && q4_ptr_is_ddr(vtcm_p, j->w2_tiles)) ? 1 : 0;
#endif
        const int skip_zero_tiles = (j->grammar_mask && (!j->grammar_pos0_only || j->n_rows == 1u)) ? 1 : 0;
        for (uint32_t ti = t0; ti < t1; ++ti) {
            const uint32_t v_base = ti * Q4_W2_TILE_ROWS;
            if (use_band && v_base >= blo && (v_base + Q4_W2_TILE_ROWS) <= bhi) continue;
            if (skip_zero_tiles && (j->grammar_mask[ti * 2u] | j->grammar_mask[ti * 2u + 1u]) == 0ULL) {
                continue;
            }
#ifdef __hexagon__
            if (do_l2f && ti + 1u < t1) {
                const uint32_t nv = (ti + 1u) * Q4_W2_TILE_ROWS;
                if (!use_band || nv < blo || (nv + Q4_W2_TILE_ROWS) > bhi) {
                    q4_dma_l2fetch_1d(j->w2_tiles + (size_t)(ti + 1u) * tile_bytes,
                                      (uint32_t)tile_bytes);
                }
            }
#else
            (void)tile_bytes;
#endif
            q4_w2_score_tile_push(j, wid, ti, w_acc, w_sc, w_pmask, NULL);
        }
    }

    /* Optional FR-Spec dynamic prompt IDs inside excluded mid-vocab band [blo, bhi) */
    if (use_band && j->scatter_ids && j->n_scatter > 0u && wid == 0u) {
        uint8_t mask[Q4_W2_TILE_ROWS];
        uint32_t cur_ti = 0xFFFFFFFFu;
        int has_cur = 0;
        for (uint32_t si = 0u; si < j->n_scatter; ++si) {
            const uint32_t vid = j->scatter_ids[si];
            if (vid < blo || vid >= bhi || vid >= j->V) continue;
            const uint32_t ti = vid / Q4_W2_TILE_ROWS;
            if (ti != cur_ti) {
                if (has_cur) q4_w2_score_tile_push(j, wid, cur_ti, w_acc, w_sc, w_pmask, mask);
                memset(mask, 0, sizeof(mask));
                cur_ti  = ti;
                has_cur = 1;
            }
            mask[vid & (Q4_W2_TILE_ROWS - 1u)] = 1u;
        }
        if (has_cur) q4_w2_score_tile_push(j, wid, cur_ti, w_acc, w_sc, w_pmask, mask);
    }
}

static int q4_lm_head_shortlist_batch_f32_core(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                               const q4_tensor_view_t *W_1bit,
                                               const q4_tensor_view_t *W_rnorm,
                                               const float *x_rows, uint32_t n_rows,
                                               uint32_t step_flags, uint32_t top_m,
                                               float *logits_out, uint32_t *top16_ids_out,
                                               float *top16_vals_out, uint32_t *argmax_out,
                                               float *argmax_val_out,
                                               uint32_t band_lo_end, uint32_t band_hi_start,
                                               const uint32_t *scatter_ids, uint32_t n_scatter) {
    if (!ctx || !W_full || !W_full->data || !W_1bit || !W_1bit->data || !x_rows || n_rows == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t K = W_1bit->k_cols;
    const uint32_t V = W_1bit->n_rows;
    const int is_w2 = (W_1bit->qtype == Q4_QT_HVX_W2_LMHEAD &&
                       W_1bit->layout_mode == Q4_LAYOUT_HVX_TILE128_W2 &&
                       (V & 127u) == 0u && (K & 127u) == 0u && K >= 128u && V >= 128u) ? 1 : 0;
    const int use_band = (!ctx->active_grammar_mask && band_lo_end > 0u && band_lo_end < band_hi_start && band_hi_start <= V);
    if (!is_w2 && ((!use_band && n_rows == 1u) || n_rows > Q4_W1_BATCH_MAX || V < 4096u)) {
        const uint64_t *saved_gm = ctx->active_grammar_mask;
        const uint8_t   saved_p0 = ctx->active_grammar_mask_pos0_only;
        for (uint32_t r = 0u; r < n_rows; r++) {
            ctx->active_grammar_mask = (saved_gm && (!saved_p0 || r == 0u)) ? saved_gm : NULL;
            int rc = q4_lm_head_shortlist_f32(
                ctx, W_full, W_1bit, W_rnorm, x_rows + (size_t)r * K, step_flags, top_m,
                logits_out     ? (logits_out     + (size_t)r * V)   : NULL,
                top16_ids_out  ? (top16_ids_out  + (size_t)r * 16u) : NULL,
                top16_vals_out ? (top16_vals_out + (size_t)r * 16u) : NULL,
                argmax_out     ? (argmax_out     + r)               : NULL);
            if (rc != Q4_OK) {
                ctx->active_grammar_mask = saved_gm;
                return rc;
            }
        }
        ctx->active_grammar_mask = saved_gm;
        return Q4_OK;
    }
    if (is_w2 && n_rows > Q4_W1_BATCH_MAX) {
        const uint64_t *saved_gm = ctx->active_grammar_mask;
        const uint8_t   saved_p0 = ctx->active_grammar_mask_pos0_only;
        for (uint32_t r0 = 0u; r0 < n_rows; r0 += Q4_W2_MAX_BATCH_M) {
            const uint32_t chunk = (n_rows - r0 > Q4_W2_MAX_BATCH_M) ? Q4_W2_MAX_BATCH_M : (n_rows - r0);
            ctx->active_grammar_mask = (saved_gm && (!saved_p0 || r0 == 0u)) ? saved_gm : NULL;
            int rc = q4_lm_head_shortlist_batch_f32_core(
                ctx, W_full, W_1bit, NULL, x_rows + (size_t)r0 * K, chunk, step_flags, top_m,
                logits_out     ? (logits_out     + (size_t)r0 * V)   : NULL,
                top16_ids_out  ? (top16_ids_out  + (size_t)r0 * 16u) : NULL,
                top16_vals_out ? (top16_vals_out + (size_t)r0 * 16u) : NULL,
                argmax_out     ? (argmax_out     + r0)               : NULL,
                argmax_val_out ? (argmax_val_out + r0)               : NULL,
                band_lo_end, band_hi_start, scatter_ids, n_scatter);
            if (rc != Q4_OK) {
                ctx->active_grammar_mask = saved_gm;
                return rc;
            }
        }
        ctx->active_grammar_mask = saved_gm;
        return Q4_OK;
    }
    if (top_m == 0u || top_m > V) top_m = (V < Q4_SHORTLIST_TOP_K) ? V : Q4_SHORTLIST_TOP_K;
    if (K > Q4_HIDDEN_SIZE || W_full->k_cols > Q4_HIDDEN_SIZE) return Q4_ERR_INVALID_ARG;

    int x_rot_owned = 0;
    float *x_rot = (ctx->buf_fwht_rot && ctx->buf_fwht_cap_elems >= Q4_HIDDEN_SIZE)
                 ? ctx->buf_fwht_rot : NULL;
    if (!x_rot) {
#ifdef __hexagon__
        x_rot = (float *)memalign(128u, Q4_HIDDEN_SIZE * sizeof(float));
#else
        x_rot = (float *)malloc(Q4_HIDDEN_SIZE * sizeof(float));
#endif
        if (!x_rot) return Q4_ERR_INTERNAL;
        x_rot_owned = 1;
    }

    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    uint8_t x_bits[Q4_W1_BATCH_MAX][Q4_HIDDEN_SIZE / 8u] __attribute__((aligned(128)));
    if (!is_w2) {
        memset(x_bits, 0, sizeof(x_bits));
        for (uint32_t r = 0u; r < n_rows; r++) {
            memcpy(x_rot, x_rows + (size_t)r * K, (size_t)K * sizeof(float));
            if (W_1bit->fwht_block_size) {
#ifdef __hexagon__
                if (!use_ref && W_1bit->fwht_block_size == 64u && (K & 63u) == 0u) {
                    q4_fwht64_apply_hvx(x_rot, K, W_1bit->flags, W_1bit->fwht_seed);
                } else
#endif
                {
                    (void)q4_fwht_apply_ref(x_rot, K, W_1bit->fwht_block_size,
                                            W_1bit->flags, W_1bit->fwht_seed);
                }
            }
            q4_pack_w1_sign_f32(x_rot, K, x_bits[r]);
        }
    }

    /* Arm 21b + Wave v2.2 (#1533): Reusable lazy shortlist workspace (0 per-step malloc/free!). */
    const uint32_t w2_lut_stride = is_w2 ? q4_w2_lmhead_lut_bytes(K) : 0u;
    const size_t wheaps_b = ((size_t)Q4_DSP_MAX_WORKERS * n_rows * top_m * sizeof(q4_cand_t) + 127u) & ~(size_t)127u;
    const size_t heaps_b  = ((size_t)n_rows * top_m * sizeof(q4_cand_t) + 127u) & ~(size_t)127u;
    const size_t vals_b   = ((size_t)n_rows * top_m * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t w2_lut_b = is_w2 ? (((size_t)n_rows * w2_lut_stride + 127u) & ~(size_t)127u) : 0u;
    const size_t w2_scr_b = is_w2 ? ((size_t)Q4_DSP_MAX_WORKERS * 4736u) : 0u;
    const size_t need_ws  = wheaps_b + heaps_b + vals_b + w2_lut_b + w2_scr_b;
    if (!ctx->buf_shortlist_ws || ctx->buf_shortlist_ws_bytes < need_ws) {
        free(ctx->buf_shortlist_ws);
#ifdef __hexagon__
        ctx->buf_shortlist_ws = memalign(128u, need_ws);
#else
        ctx->buf_shortlist_ws = malloc(need_ws);
#endif
        ctx->buf_shortlist_ws_bytes = ctx->buf_shortlist_ws ? need_ws : 0u;
    }
    if (!ctx->buf_shortlist_ws) {
        if (x_rot_owned) free(x_rot);
        if (is_w2) return Q4_ERR_INTERNAL;
        /* Graceful fallback to single-row loop on tight heap */
        const uint64_t *saved_gm = ctx->active_grammar_mask;
        const uint8_t   saved_p0 = ctx->active_grammar_mask_pos0_only;
        for (uint32_t r = 0u; r < n_rows; r++) {
            ctx->active_grammar_mask = (saved_gm && (!saved_p0 || r == 0u)) ? saved_gm : NULL;
            int rc = q4_lm_head_shortlist_f32(
                ctx, W_full, W_1bit, W_rnorm, x_rows + (size_t)r * K, step_flags, top_m,
                logits_out     ? (logits_out     + (size_t)r * V)   : NULL,
                top16_ids_out  ? (top16_ids_out  + (size_t)r * 16u) : NULL,
                top16_vals_out ? (top16_vals_out + (size_t)r * 16u) : NULL,
                argmax_out     ? (argmax_out     + r)               : NULL);
            if (rc != Q4_OK) {
                ctx->active_grammar_mask = saved_gm;
                return rc;
            }
        }
        ctx->active_grammar_mask = saved_gm;
        return Q4_OK;
    }
    uint8_t   *ws_b    = (uint8_t *)ctx->buf_shortlist_ws;
    q4_cand_t *wheaps  = (q4_cand_t *)ws_b;
    q4_cand_t *heaps   = (q4_cand_t *)(ws_b + wheaps_b);
    float     *rr_vals = (float *)(ws_b + wheaps_b + heaps_b);

    uint32_t hsz_arr[Q4_W1_BATCH_MAX];
    uint32_t off_arr[Q4_W1_BATCH_MAX];
    uint32_t total_rr = 0u;

    if (is_w2) {
        uint8_t *w2_luts = ws_b + wheaps_b + heaps_b + vals_b;
        uint8_t *w2_scr  = w2_luts + w2_lut_b;
        q4_w2_batch_scan_job_t wj;
        memset(&wj, 0, sizeof(wj));
        wj.ctx            = ctx;
        wj.w2_tiles       = W_1bit->data;
        wj.alpha_f16      = (const uint16_t *)(W_1bit->data +
                             (W_1bit->plane_off[1] ? (size_t)W_1bit->plane_off[1]
                                                   : q4_w2_lmhead_scales_off(V, K)));
        wj.luts_u8        = w2_luts;
        wj.lut_stride     = w2_lut_stride;
        wj.n_rows         = n_rows;
        wj.K              = K;
        wj.V              = V;
        wj.top_m          = top_m;
        wj.band_lo_end    = use_band ? band_lo_end   : 0u;
        wj.band_hi_start  = use_band ? band_hi_start : 0u;
        wj.scatter_ids       = (use_band && scatter_ids && n_scatter > 0u) ? scatter_ids : NULL;
        wj.n_scatter         = (use_band && scatter_ids && n_scatter > 0u) ? n_scatter   : 0u;
        wj.grammar_mask      = ctx->active_grammar_mask;
        wj.grammar_pos0_only = ctx->active_grammar_mask_pos0_only;
        wj.use_ref           = use_ref;
        wj.worker_heaps      = wheaps;
        wj.worker_scratch    = w2_scr;
        for (uint32_t r = 0u; r < n_rows; ++r) {
            memcpy(x_rot, x_rows + (size_t)r * K, (size_t)K * sizeof(float));
#ifdef __hexagon__
            if (!use_ref && (K & 127u) == 0u && ((uintptr_t)x_rot & 127u) == 0u) {
                q4_hvx_fwht128_presign_f32_v81(x_rot, NULL, K >> 7);
            } else
#endif
            {
                q4_w2_lmhead_fwht128_f32(x_rot, K);
            }
            q4_w2_lmhead_build_lut_u8(x_rot, K, w2_luts + (size_t)r * w2_lut_stride,
                                      &wj.inv_scale_x[r]);
        }
#ifdef __hexagon__
        {
            const uint32_t n_tiles_w2 = V / Q4_W2_TILE_ROWS;
            const size_t   tbytes_w2  = q4_w2_lmhead_tile_bytes(K);
            q4_vtcm_arena_t *vtcm_w2  = q4_session_vtcm(ctx->sess);
            q4_dma_ctx_t    *dma_w2   = q4_session_dma(ctx->sess);
            if (!use_ref && n_tiles_w2 >= 2u && !ctx->dma_busy_moe &&
                ((uintptr_t)W_1bit->data & 127u) == 0u &&
                vtcm_w2 && dma_w2 && dma_w2->udma_enabled && q4_ptr_is_ddr(vtcm_w2, W_1bit->data) &&
                vtcm_w2->moe.expert_buf[0] && vtcm_w2->moe.expert_buf[1] &&
                tbytes_w2 > 0u && vtcm_w2->moe.expert_buf_bytes >= (uint32_t)(tbytes_w2 * 2u)) {
                q4_vtcm_preload_drain(ctx);
                uint32_t chk_t = vtcm_w2->moe.expert_buf_bytes / (uint32_t)tbytes_w2;
                if (chk_t > 48u) chk_t = 48u;
                if (chk_t > (n_tiles_w2 >> 1)) chk_t = n_tiles_w2 >> 1;
                if (chk_t >= 8u) chk_t &= ~7u;
                if (chk_t == 0u) chk_t = 1u;
                wj.dma         = dma_w2;
                wj.vbuf[0]     = vtcm_w2->moe.expert_buf[0];
                wj.vbuf[1]     = vtcm_w2->moe.expert_buf[1];
                wj.chunk_tiles = chk_t;
                wj.use_udma    = 1;
            }
        }
#endif
        if (V / Q4_W2_TILE_ROWS > 1u && q4_session_n_workers(ctx->sess) > 1u) {
            q4_pool_dispatch(ctx->sess, q4_w2_batch_scan_worker, &wj);
        } else {
            q4_w2_batch_scan_worker(&wj, 0u, 1u);
        }
#ifdef __hexagon__
        if (wj.use_udma) (void)q4_dma_wait_all(wj.dma);
#endif
        for (uint32_t r = 0u; r < n_rows; r++) {
            q4_cand_t *hr = heaps + (size_t)r * top_m;
            uint32_t hsz = 0u;
            for (uint32_t w = 0u; w < Q4_DSP_MAX_WORKERS; w++) {
                const q4_cand_t *lh = wheaps + ((size_t)w * n_rows + r) * top_m;
                uint32_t n = wj.worker_hsz[w][r];
                for (uint32_t i = 0u; i < n; i++) {
                    minheap_push(hr, &hsz, top_m, lh[i].score, lh[i].id);
                }
            }
            hsz_arr[r] = hsz;
            off_arr[r] = total_rr;
            total_rr  += hsz;
            if (logits_out) {
                const float fill_v = (ctx->active_grammar_mask && (!ctx->active_grammar_mask_pos0_only || r == 0u))
                                   ? -HUGE_VALF : -1e30f;
                float *lr = logits_out + (size_t)r * V;
                for (uint32_t v = 0u; v < V; v++) lr[v] = fill_v;
            }
        }
    } else {
        const uint16_t *rn16 = (W_rnorm && W_rnorm->data && W_rnorm->qtype == Q4_QT_F16)
                             ? (const uint16_t *)W_rnorm->data : NULL;
        const float    *rn32 = (W_rnorm && W_rnorm->data && W_rnorm->qtype == Q4_QT_F32)
                             ? (const float *)W_rnorm->data : NULL;

        q4_w1_batch_scan_job_t sj;
        memset(&sj, 0, sizeof(sj));
        sj.ctx          = ctx;
        sj.w1           = W_1bit->data;
        sj.x_bits       = &x_bits[0][0];
        sj.rn16         = rn16;
        sj.rn32         = rn32;
        sj.n_rows       = n_rows;
        sj.K            = K;
        sj.V            = V;
        sj.row_bytes     = K >> 3;
        sj.top_m         = top_m;
        sj.band_lo_end   = use_band ? band_lo_end   : 0u;
        sj.band_hi_start = use_band ? band_hi_start : 0u;
        sj.scatter_ids   = (use_band && scatter_ids && n_scatter > 0u) ? scatter_ids : NULL;
        sj.n_scatter         = (use_band && scatter_ids && n_scatter > 0u) ? n_scatter   : 0u;
        sj.layout_mode       = W_1bit->layout_mode;
        sj.use_ref           = use_ref;
        sj.grammar_mask      = ctx->active_grammar_mask;
        sj.grammar_pos0_only = ctx->active_grammar_mask_pos0_only;
        sj.worker_heaps      = wheaps;
#ifdef __hexagon__
        {
            q4_vtcm_arena_t *vtcm_w1 = q4_session_vtcm(ctx->sess);
            q4_dma_ctx_t    *dma_w1  = q4_session_dma(ctx->sess);
            if (!use_ref && sj.row_bytes == 256u && n_rows <= Q4_W1_BATCH_MAX && ctx->worker_dq &&
                ((uintptr_t)W_1bit->data & 127u) == 0u && !ctx->dma_busy_moe &&
                vtcm_w1 && dma_w1 && dma_w1->udma_enabled && q4_ptr_is_ddr(vtcm_w1, W_1bit->data) &&
                vtcm_w1->moe.expert_buf[0] && vtcm_w1->moe.expert_buf[1] &&
                vtcm_w1->moe.expert_buf_bytes >= 262144u) {
                q4_vtcm_preload_drain(ctx);
                sj.dma        = dma_w1;
                sj.vbuf[0]    = vtcm_w1->moe.expert_buf[0];
                sj.vbuf[1]    = vtcm_w1->moe.expert_buf[1];
                sj.chunk_rows = (vtcm_w1->moe.expert_buf_bytes >= 524288u) ? 2048u : 1024u;
                sj.use_udma   = 1;
            }
        }
#endif
        q4_pool_dispatch(ctx->sess, q4_w1_batch_scan_worker, &sj);
#ifdef __hexagon__
        if (sj.use_udma) (void)q4_dma_wait_all(sj.dma);
#endif
        for (uint32_t r = 0u; r < n_rows; r++) {
            q4_cand_t *hr = heaps + (size_t)r * top_m;
            uint32_t hsz = 0u;
            for (uint32_t w = 0u; w < Q4_DSP_MAX_WORKERS; w++) {
                const q4_cand_t *lh = wheaps + ((size_t)w * n_rows + r) * top_m;
                uint32_t n = sj.worker_hsz[w][r];
                for (uint32_t i = 0u; i < n; i++) {
                    minheap_push(hr, &hsz, top_m, lh[i].score, lh[i].id);
                }
            }
            hsz_arr[r] = hsz;
            off_arr[r] = total_rr;
            total_rr  += hsz;
            if (logits_out) {
                const float fill_v = (ctx->active_grammar_mask && (!ctx->active_grammar_mask_pos0_only || r == 0u))
                                   ? -HUGE_VALF : -1e30f;
                float *lr = logits_out + (size_t)r * V;
                for (uint32_t v = 0u; v < V; v++) lr[v] = fill_v;
            }
        }
    }

    const uint32_t Kf = W_full->k_cols;
#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    const int has_vtcm = (vtcm && vtcm->luts.base && vtcm->pinned_scratch &&
                          vtcm->pinned_stride >= 2048u) ? 1 : 0;
    const int rr_t32 = (!use_ref && ctx->act_q8_buf &&
                        q4_can_tile32_slice(W_full->qtype, W_full->layout_mode,
                                            W_full->data, Kf, 0u, Kf));
    const int rr_leg = (!use_ref && !rr_t32 && ctx->act_q8_buf &&
                        q4_can_legacy_hvx_slice(W_full->qtype, W_full->layout_mode,
                                                W_full->plane_off, Kf, 0u, Kf, has_vtcm));
    const int rr_f32 = (!use_ref && W_full->qtype == Q4_QT_F32 && (Kf & 31u) == 0u &&
                        ((uintptr_t)W_full->data & 127u) == 0u);
    const int rr_bf16 = (!use_ref && W_full->qtype == Q4_QT_BF16 && (Kf & 63u) == 0u &&
                         ((uintptr_t)W_full->data & 127u) == 0u);
    const int rr_p12  = (!use_ref && W_full->qtype == Q4_QT_HVX_P12_BF16 && (Kf & 255u) == 0u &&
                         ((uintptr_t)W_full->data & 127u) == 0u);
    const float rr_inv_sh = q4_exp2_neg(W_full->scale_exp_bias);
    uint8_t *vscr = has_vtcm ? vtcm->pinned_scratch : (uint8_t *)ctx->worker_dq;
    const q4_vtcm_luts_t *luts = has_vtcm ? &vtcm->luts : NULL;

    /* Single-dispatch batched exact TILE32 rerank across ALL n_rows! */
    if (rr_t32 && total_rr >= 64u && n_rows <= ctx->act_q8_cap_k &&
        q4_session_n_workers(ctx->sess) > 1u) {
        const uint32_t ng = Kf >> 6;
        for (uint32_t r = 0u; r < n_rows; r++) {
            memcpy(x_rot, x_rows + (size_t)r * Kf, (size_t)Kf * sizeof(float));
            if (W_full->fwht_block_size) {
                if (W_full->fwht_block_size == 64u && (Kf & 63u) == 0u) {
                    q4_fwht64_apply_hvx(x_rot, Kf, W_full->flags, W_full->fwht_seed);
                } else {
                    (void)q4_fwht_apply_ref(x_rot, Kf, W_full->fwht_block_size,
                                            W_full->flags, W_full->fwht_seed);
                }
            }
            q4_hvx_quant_q8_g64(x_rot, Kf,
                                ctx->act_q8_buf + (size_t)r * Kf,
                                ctx->act_d_buf  + (size_t)r * ng,
                                ctx->act_sum_buf + (size_t)r * ng);
        }
        q4_rr_t32_batch_job_t brj;
        memset(&brj, 0, sizeof(brj));
        brj.W_full      = W_full;
        brj.heaps       = heaps;
        for (uint32_t r = 0u; r < n_rows; r++) { brj.hsz[r] = hsz_arr[r]; brj.off[r] = off_arr[r]; }
        brj.n_rows      = n_rows;
        brj.top_m       = top_m;
        brj.total_tasks = total_rr;
        brj.xq_all      = ctx->act_q8_buf;
        brj.xd_all      = ctx->act_d_buf;
        brj.xs_all      = ctx->act_sum_buf;
        brj.vtcm        = vtcm;
        brj.worker_dq   = ctx->worker_dq;
        brj.logits_out  = logits_out;
        brj.V           = V;
        brj.vals_out    = rr_vals;
        q4_rr_t32_batch_run(ctx, &brj);

        for (uint32_t r = 0u; r < n_rows; r++) {
            const q4_cand_t *hr = heaps   + (size_t)r * top_m;
            const float     *vr = rr_vals + (size_t)r * top_m;
            const uint32_t hsz  = hsz_arr[r];
            float best_v = -1e30f;
            uint32_t best_id = 0u;
            q4_cand_t t16[16];
            uint32_t t16_sz = 0u;
            for (uint32_t i = 0u; i < hsz; i++) {
                uint32_t vid = hr[i].id;
                float val = vr[i];
                if (!isnan(val) && (val > best_v || (val == best_v && vid < best_id))) {
                    best_v = val; best_id = vid;
                }
                if (top16_ids_out && top16_vals_out) {
                    minheap_push(t16, &t16_sz, 16u, val, vid);
                }
            }
            if (argmax_out) argmax_out[r] = best_id;
            if (argmax_val_out) argmax_val_out[r] = (best_v > -1e29f) ? best_v : 0.0f;
            if (top16_ids_out && top16_vals_out) {
                uint32_t *t16i = top16_ids_out  + (size_t)r * 16u;
                float    *t16v = top16_vals_out + (size_t)r * 16u;
                for (uint32_t i = 0u; i < t16_sz; i++) {
                    for (uint32_t k = i + 1u; k < t16_sz; k++) {
                        if (t16[k].score > t16[i].score ||
                            (t16[k].score == t16[i].score && t16[k].id < t16[i].id)) {
                            q4_cand_t s = t16[i]; t16[i] = t16[k]; t16[k] = s;
                        }
                    }
                    t16i[i] = t16[i].id;
                    t16v[i] = t16[i].score;
                }
                for (uint32_t i = t16_sz; i < 16u; i++) {
                    t16i[i] = 0xFFFFFFFFu;
                    t16v[i] = -FLT_MAX;
                }
            }
        }
        if (x_rot_owned) free(x_rot);
        return Q4_OK;
    }
#endif
    (void)rr_vals;
    (void)off_arr;
    (void)total_rr;
    float *tmp = ctx->worker_dq;
    int tmp_owned = 0;
    if (!tmp && total_rr > 0u) {
        tmp = (float *)malloc((size_t)Kf * sizeof(float));
        if (!tmp) {
            if (x_rot_owned) free(x_rot);
            return Q4_ERR_INTERNAL;
        }
        tmp_owned = 1;
    }

    for (uint32_t r = 0u; r < n_rows; r++) {
        const q4_cand_t *heap = heaps + (size_t)r * top_m;
        const uint32_t hsz = hsz_arr[r];
        float *lr = logits_out ? (logits_out + (size_t)r * V) : NULL;
        memcpy(x_rot, x_rows + (size_t)r * Kf, (size_t)Kf * sizeof(float));
        if (W_full->fwht_block_size) {
#ifdef __hexagon__
            if (!use_ref && W_full->fwht_block_size == 64u && (Kf & 63u) == 0u) {
                q4_fwht64_apply_hvx(x_rot, Kf, W_full->flags, W_full->fwht_seed);
            } else
#endif
            {
                (void)q4_fwht_apply_ref(x_rot, Kf, W_full->fwht_block_size,
                                        W_full->flags, W_full->fwht_seed);
            }
        }
#ifdef __hexagon__
        if (rr_t32) {
            q4_hvx_quant_q8_g64(x_rot, Kf, ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
        } else if (rr_leg) {
            q4_quantize_q8_g32_ref(x_rot, Kf, ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
        } else if (!use_ref && !rr_f32 && !rr_bf16 && !rr_p12 && hsz > 0u) {
            q4_note_scalar_fallback(ctx, W_full->layout_mode, W_full->qtype, hsz);
        }
#endif
        float best_v = -1e30f;
        uint32_t best_id = 0u;
        q4_cand_t t16[16];
        uint32_t t16_sz = 0u;
        for (uint32_t i = 0u; i < hsz; i++) {
            uint32_t vid = heap[i].id;
            float val;
#ifdef __hexagon__
            if (rr_t32) {
                q4_dot_tile32_row_batch_hvx(W_full->qtype, W_full->scale_exp_bias, W_full->data,
                                            vid, Kf, 0u, Kf, ctx->act_q8_buf, ctx->act_d_buf,
                                            ctx->act_sum_buf, 1u, vscr, &val);
            } else if (rr_leg) {
                q4_dot_legacy_row_batch_hvx(W_full->qtype, W_full->layout_mode, W_full->scale_exp_bias,
                                            W_full->data, W_full->plane_off, vid, Kf, 0u, Kf,
                                            ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf,
                                            1u, luts, vscr, &val);
            } else if (rr_f32) {
                val = q4_hvx_dot_f32_f32_v81((const float *)W_full->data + (size_t)vid * Kf, x_rot, Kf);
            } else if (rr_bf16) {
                val = q4_hvx_dot_bf16_f32_v81((const uint16_t *)W_full->data + (size_t)vid * Kf, x_rot, Kf) * rr_inv_sh;
            } else if (rr_p12) {
                val = q4_p12_dot_row_f32(W_full->data, vid, 0u, Kf, x_rot, W_full->scale_exp_bias, 0);
            } else
#endif
            {
                val = q4_dot_row_ref(W_full->qtype, W_full->layout_mode, W_full->flags & Q4_QMODE_MASK,
                                     W_full->scale_exp_bias, W_full->data, W_full->plane_off,
                                     vid, Kf, x_rot, tmp);
            }
            if (lr) lr[vid] = val;
            if (!isnan(val) && (val > best_v || (val == best_v && vid < best_id))) {
                best_v  = val;
                best_id = vid;
            }
            if (top16_ids_out && top16_vals_out) {
                minheap_push(t16, &t16_sz, 16u, val, vid);
            }
        }
        if (argmax_out) argmax_out[r] = best_id;
        if (argmax_val_out) argmax_val_out[r] = (best_v > -1e29f) ? best_v : 0.0f;
        if (top16_ids_out && top16_vals_out) {
            uint32_t *t16i = top16_ids_out  + (size_t)r * 16u;
            float    *t16v = top16_vals_out + (size_t)r * 16u;
            for (uint32_t i = 0u; i < t16_sz; i++) {
                for (uint32_t k = i + 1u; k < t16_sz; k++) {
                    if (t16[k].score > t16[i].score ||
                        (t16[k].score == t16[i].score && t16[k].id < t16[i].id)) {
                        q4_cand_t s = t16[i]; t16[i] = t16[k]; t16[k] = s;
                    }
                }
                t16i[i] = t16[i].id;
                t16v[i] = t16[i].score;
            }
            for (uint32_t i = t16_sz; i < 16u; i++) {
                t16i[i] = 0xFFFFFFFFu;
                t16v[i] = -FLT_MAX;
            }
        }
    }

    (void)use_ref;
    if (tmp_owned) free(tmp);
    if (x_rot_owned) free(x_rot);
    return Q4_OK;
}

int q4_lm_head_shortlist_batch_f32_frspec(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                          const q4_tensor_view_t *W_1bit,
                                          const q4_tensor_view_t *W_rnorm,
                                          const float *x_rows, uint32_t n_rows,
                                          uint32_t step_flags, uint32_t top_m,
                                          float *logits_out, uint32_t *top16_ids_out,
                                          float *top16_vals_out, uint32_t *argmax_out,
                                          uint32_t band_lo_end, uint32_t band_hi_start,
                                          const uint32_t *scatter_ids, uint32_t n_scatter) {
    return q4_lm_head_shortlist_batch_f32_core(ctx, W_full, W_1bit, W_rnorm, x_rows, n_rows,
                                               step_flags, top_m, logits_out, top16_ids_out,
                                               top16_vals_out, argmax_out, NULL,
                                               band_lo_end, band_hi_start,
                                               scatter_ids, n_scatter);
}

int q4_lm_head_shortlist_w2_batch_f32_v(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                        const q4_tensor_view_t *W_2bit,
                                        const float *x_rows, uint32_t n_rows,
                                        uint32_t step_flags, uint32_t top_m,
                                        float *logits_out, uint32_t *top16_ids_out,
                                        float *top16_vals_out, uint32_t *argmax_out,
                                        float *argmax_val_out,
                                        uint32_t band_lo_end, uint32_t band_hi_start,
                                        const uint32_t *scatter_ids, uint32_t n_scatter) {
    if (!ctx || !W_full || !W_full->data || !W_2bit || !W_2bit->data || !x_rows || n_rows == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (W_2bit->qtype != Q4_QT_HVX_W2_LMHEAD ||
        W_2bit->layout_mode != Q4_LAYOUT_HVX_TILE128_W2 ||
        (W_2bit->n_rows & 127u) != 0u || (W_2bit->k_cols & 127u) != 0u ||
        W_2bit->n_rows < 128u || W_2bit->k_cols < 128u) {
        return Q4_ERR_INVALID_ARG;
    }
    return q4_lm_head_shortlist_batch_f32_core(ctx, W_full, W_2bit, NULL, x_rows, n_rows,
                                               step_flags, top_m, logits_out, top16_ids_out,
                                               top16_vals_out, argmax_out, argmax_val_out,
                                               band_lo_end, band_hi_start,
                                               scatter_ids, n_scatter);
}

int q4_lm_head_shortlist_w2_batch_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                      const q4_tensor_view_t *W_2bit,
                                      const float *x_rows, uint32_t n_rows,
                                      uint32_t step_flags, uint32_t top_m,
                                      float *logits_out, uint32_t *top16_ids_out,
                                      float *top16_vals_out, uint32_t *argmax_out,
                                      uint32_t band_lo_end, uint32_t band_hi_start,
                                      const uint32_t *scatter_ids, uint32_t n_scatter) {
    return q4_lm_head_shortlist_w2_batch_f32_v(ctx, W_full, W_2bit, x_rows, n_rows,
                                               step_flags, top_m, logits_out, top16_ids_out,
                                               top16_vals_out, argmax_out, NULL,
                                               band_lo_end, band_hi_start,
                                               scatter_ids, n_scatter);
}

int q4_lm_head_shortlist_w2_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                const q4_tensor_view_t *W_2bit,
                                const float *x_row, uint32_t step_flags,
                                uint32_t top_m, float *logits_out,
                                uint32_t *top16_ids, float *top16_vals,
                                uint32_t *argmax_out) {
    return q4_lm_head_shortlist_w2_batch_f32(ctx, W_full, W_2bit, x_row, 1u,
                                             step_flags, top_m, logits_out,
                                             top16_ids, top16_vals, argmax_out,
                                             0u, 0u, NULL, 0u);
}

/* EG-B5 DFly2: Stage-B 1x batched C2A W2 top-M shortlist IDs only (M <= 128, n_rows <= 8).
 * Streams the 121.72 MiB W2 sidecar ONCE across all draft slots, respecting active_grammar_mask! */
int q4_lm_head_w2_shortlist_ids_only(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_2bit,
                                     const float *x_rows, uint32_t n_rows,
                                     uint32_t step_flags, uint32_t top_m,
                                     uint32_t *cand_ids_out, float *cand_scores_out,
                                     uint32_t *cand_cnt_out) {
    if (!ctx || !W_2bit || !W_2bit->data || !x_rows || !cand_ids_out || !cand_cnt_out ||
        n_rows == 0u || n_rows > Q4_W1_BATCH_MAX || top_m == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (W_2bit->qtype != Q4_QT_HVX_W2_LMHEAD ||
        W_2bit->layout_mode != Q4_LAYOUT_HVX_TILE128_W2 ||
        (W_2bit->n_rows & 127u) != 0u || (W_2bit->k_cols & 127u) != 0u ||
        W_2bit->n_rows < 128u || W_2bit->k_cols < 128u) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t V = W_2bit->n_rows;
    const uint32_t K = W_2bit->k_cols;
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    uint32_t eff_m = (top_m > V) ? V : top_m;

    float *x_rot = ctx->buf_fwht_rot;
    int x_rot_owned = 0;
    if (!x_rot || ctx->buf_fwht_cap_elems < (size_t)K) {
#ifdef __hexagon__
        x_rot = (float *)memalign(128u, (size_t)K * sizeof(float));
#else
        x_rot = (float *)malloc((size_t)K * sizeof(float));
#endif
        if (!x_rot) return Q4_ERR_INTERNAL;
        x_rot_owned = 1;
    }

    const uint32_t w2_lut_stride = q4_w2_lmhead_lut_bytes(K);
    const size_t wheaps_b = ((size_t)Q4_DSP_MAX_WORKERS * n_rows * eff_m * sizeof(q4_cand_t) + 127u) & ~(size_t)127u;
    const size_t heaps_b  = ((size_t)n_rows * eff_m * sizeof(q4_cand_t) + 127u) & ~(size_t)127u;
    const size_t w2_lut_b = ((size_t)n_rows * w2_lut_stride + 127u) & ~(size_t)127u;
    const size_t w2_scr_b = (size_t)Q4_DSP_MAX_WORKERS * 4736u;
    const size_t need_ws  = wheaps_b + heaps_b + w2_lut_b + w2_scr_b;
    if (!ctx->buf_shortlist_ws || ctx->buf_shortlist_ws_bytes < need_ws) {
        free(ctx->buf_shortlist_ws);
#ifdef __hexagon__
        ctx->buf_shortlist_ws = memalign(128u, need_ws);
#else
        ctx->buf_shortlist_ws = malloc(need_ws);
#endif
        ctx->buf_shortlist_ws_bytes = ctx->buf_shortlist_ws ? need_ws : 0u;
    }
    if (!ctx->buf_shortlist_ws) {
        if (x_rot_owned) free(x_rot);
        return Q4_ERR_INTERNAL;
    }
    uint8_t   *ws_b    = (uint8_t *)ctx->buf_shortlist_ws;
    q4_cand_t *wheaps  = (q4_cand_t *)ws_b;
    q4_cand_t *heaps   = (q4_cand_t *)(ws_b + wheaps_b);
    uint8_t   *w2_luts = ws_b + wheaps_b + heaps_b;
    uint8_t   *w2_scr  = w2_luts + w2_lut_b;

    q4_w2_batch_scan_job_t wj;
    memset(&wj, 0, sizeof(wj));
    wj.ctx               = ctx;
    wj.w2_tiles          = W_2bit->data;
    wj.alpha_f16         = (const uint16_t *)(W_2bit->data +
                             (W_2bit->plane_off[1] ? (size_t)W_2bit->plane_off[1]
                                                   : q4_w2_lmhead_scales_off(V, K)));
    wj.luts_u8           = w2_luts;
    wj.lut_stride        = w2_lut_stride;
    wj.n_rows            = n_rows;
    wj.K                 = K;
    wj.V                 = V;
    wj.top_m             = eff_m;
    wj.grammar_mask      = ctx->active_grammar_mask;
    wj.grammar_pos0_only = ctx->active_grammar_mask_pos0_only;
    wj.use_ref           = use_ref;
    wj.worker_heaps      = wheaps;
    wj.worker_scratch    = w2_scr;

    for (uint32_t r = 0u; r < n_rows; ++r) {
        memcpy(x_rot, x_rows + (size_t)r * K, (size_t)K * sizeof(float));
#ifdef __hexagon__
        if (!use_ref && (K & 127u) == 0u && ((uintptr_t)x_rot & 127u) == 0u) {
            q4_hvx_fwht128_presign_f32_v81(x_rot, NULL, K >> 7);
        } else
#endif
        {
            q4_w2_lmhead_fwht128_f32(x_rot, K);
        }
        q4_w2_lmhead_build_lut_u8(x_rot, K, w2_luts + (size_t)r * w2_lut_stride,
                                  &wj.inv_scale_x[r]);
    }
#ifdef __hexagon__
    {
        const uint32_t n_tiles_w2 = V / Q4_W2_TILE_ROWS;
        const size_t   tbytes_w2  = q4_w2_lmhead_tile_bytes(K);
        q4_vtcm_arena_t *vtcm_w2  = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma_w2   = q4_session_dma(ctx->sess);
        if (!use_ref && n_tiles_w2 >= 2u && !ctx->dma_busy_moe &&
            ((uintptr_t)W_2bit->data & 127u) == 0u &&
            vtcm_w2 && dma_w2 && dma_w2->udma_enabled && q4_ptr_is_ddr(vtcm_w2, W_2bit->data) &&
            vtcm_w2->moe.expert_buf[0] && vtcm_w2->moe.expert_buf[1] &&
            tbytes_w2 > 0u && vtcm_w2->moe.expert_buf_bytes >= (uint32_t)(tbytes_w2 * 2u)) {
            q4_vtcm_preload_drain(ctx);
            uint32_t chk_t = vtcm_w2->moe.expert_buf_bytes / (uint32_t)tbytes_w2;
            if (chk_t > 48u) chk_t = 48u;
            if (chk_t > (n_tiles_w2 >> 1)) chk_t = n_tiles_w2 >> 1;
            if (chk_t >= 8u) chk_t &= ~7u;
            if (chk_t == 0u) chk_t = 1u;
            wj.dma         = dma_w2;
            wj.vbuf[0]     = vtcm_w2->moe.expert_buf[0];
            wj.vbuf[1]     = vtcm_w2->moe.expert_buf[1];
            wj.chunk_tiles = chk_t;
            wj.use_udma    = 1;
        }
    }
#endif
    if (V / Q4_W2_TILE_ROWS > 1u && q4_session_n_workers(ctx->sess) > 1u) {
        q4_pool_dispatch(ctx->sess, q4_w2_batch_scan_worker, &wj);
    } else {
        q4_w2_batch_scan_worker(&wj, 0u, 1u);
    }
#ifdef __hexagon__
    if (wj.use_udma) (void)q4_dma_wait_all(wj.dma);
#endif

    for (uint32_t r = 0u; r < n_rows; r++) {
        q4_cand_t *hr = heaps + (size_t)r * eff_m;
        uint32_t hsz = 0u;
        for (uint32_t w = 0u; w < Q4_DSP_MAX_WORKERS; w++) {
            const q4_cand_t *lh = wheaps + ((size_t)w * n_rows + r) * eff_m;
            const uint32_t n = wj.worker_hsz[w][r];
            for (uint32_t i = 0u; i < n; i++) {
                minheap_push(hr, &hsz, eff_m, lh[i].score, lh[i].id);
            }
        }
        /* Sort descending by score (tie-break ascending token id) for deterministic top-M order. */
        for (uint32_t i = 0u; i < hsz; i++) {
            uint32_t best = i;
            for (uint32_t k = i + 1u; k < hsz; k++) {
                if (hr[k].score > hr[best].score ||
                    (hr[k].score == hr[best].score && hr[k].id < hr[best].id)) {
                    best = k;
                }
            }
            if (best != i) {
                q4_cand_t tmp_c = hr[i]; hr[i] = hr[best]; hr[best] = tmp_c;
            }
        }
        uint32_t *id_dst = cand_ids_out + (size_t)r * top_m;
        float    *sc_dst = cand_scores_out ? (cand_scores_out + (size_t)r * top_m) : NULL;
        for (uint32_t i = 0u; i < hsz; i++) {
            id_dst[i] = hr[i].id;
            if (sc_dst) sc_dst[i] = hr[i].score;
        }
        for (uint32_t i = hsz; i < top_m; i++) {
            id_dst[i] = 0xFFFFFFFFu;
            if (sc_dst) sc_dst[i] = -FLT_MAX;
        }
        cand_cnt_out[r] = hsz;
    }

    if (x_rot_owned) free(x_rot);
    return Q4_OK;
}

/* EG-B5 DFly2: Stage-C exact rerank of n_cands (<=128) lm_head rows for a single hidden vector x_row. */
int q4_lm_head_rerank_rows_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                               const float *x_row, const uint32_t *cand_ids,
                               uint32_t n_cands, uint32_t step_flags,
                               float *scores_out) {
    if (!ctx || !W_full || !W_full->data || !x_row || !cand_ids || !scores_out) {
        return Q4_ERR_INVALID_ARG;
    }
    if (n_cands == 0u) return Q4_OK;
    const uint32_t V  = W_full->n_rows;
    const uint32_t Kf = W_full->k_cols;
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    (void)use_ref;

    float *x_rot = ctx->buf_fwht_rot;
    int x_rot_owned = 0;
    if (!x_rot || ctx->buf_fwht_cap_elems < (size_t)Kf) {
#ifdef __hexagon__
        x_rot = (float *)memalign(128u, (size_t)Kf * sizeof(float));
#else
        x_rot = (float *)malloc((size_t)Kf * sizeof(float));
#endif
        if (!x_rot) return Q4_ERR_INTERNAL;
        x_rot_owned = 1;
    }
    memcpy(x_rot, x_row, (size_t)Kf * sizeof(float));
    if (W_full->fwht_block_size) {
#ifdef __hexagon__
        if (!use_ref && W_full->fwht_block_size == 64u && (Kf & 63u) == 0u) {
            q4_fwht64_apply_hvx(x_rot, Kf, W_full->flags, W_full->fwht_seed);
        } else
#endif
        {
            (void)q4_fwht_apply_ref(x_rot, Kf, W_full->fwht_block_size,
                                    W_full->flags, W_full->fwht_seed);
        }
    }

#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    const int has_vtcm = (vtcm && vtcm->luts.base && vtcm->pinned_scratch &&
                          vtcm->pinned_stride >= 2048u) ? 1 : 0;
    const int rr_t32 = (!use_ref && ctx->act_q8_buf &&
                        q4_can_tile32_slice(W_full->qtype, W_full->layout_mode,
                                            W_full->data, Kf, 0u, Kf));
    const int rr_leg = (!use_ref && !rr_t32 && ctx->act_q8_buf &&
                        q4_can_legacy_hvx_slice(W_full->qtype, W_full->layout_mode,
                                                W_full->plane_off, Kf, 0u, Kf, has_vtcm));
    const int rr_f32 = (!use_ref && W_full->qtype == Q4_QT_F32 && (Kf & 31u) == 0u &&
                        ((uintptr_t)W_full->data & 127u) == 0u);
    const int rr_bf16 = (!use_ref && W_full->qtype == Q4_QT_BF16 && (Kf & 63u) == 0u &&
                         ((uintptr_t)W_full->data & 127u) == 0u);
    const int rr_p12  = (!use_ref && W_full->qtype == Q4_QT_HVX_P12_BF16 && (Kf & 255u) == 0u &&
                         ((uintptr_t)W_full->data & 127u) == 0u);
    const float rr_inv_sh = q4_exp2_neg(W_full->scale_exp_bias);
    uint8_t *vscr = has_vtcm ? vtcm->pinned_scratch : (uint8_t *)ctx->worker_dq;
    const q4_vtcm_luts_t *luts = has_vtcm ? &vtcm->luts : NULL;

    if (rr_t32) {
        q4_hvx_quant_q8_g64(x_rot, Kf, ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
        if (n_cands >= 32u && n_cands <= Q4_DFLY2_MAX_SHORTLIST_M &&
            q4_session_n_workers(ctx->sess) > 1u) {
            q4_cand_t cands_loc[Q4_DFLY2_MAX_SHORTLIST_M];
            for (uint32_t i = 0u; i < n_cands; i++) {
                cands_loc[i].id    = (cand_ids[i] < V) ? cand_ids[i] : 0u;
                cands_loc[i].score = 0.0f;
            }
            q4_rr_t32_batch_job_t brj;
            memset(&brj, 0, sizeof(brj));
            brj.W_full      = W_full;
            brj.heaps       = cands_loc;
            brj.hsz[0]      = n_cands;
            brj.off[0]      = 0u;
            brj.n_rows      = 1u;
            brj.top_m       = n_cands;
            brj.total_tasks = n_cands;
            brj.xq_all      = ctx->act_q8_buf;
            brj.xd_all      = ctx->act_d_buf;
            brj.xs_all      = ctx->act_sum_buf;
            brj.vtcm        = vtcm;
            brj.worker_dq   = ctx->worker_dq;
            brj.logits_out  = NULL;
            brj.V           = V;
            brj.vals_out    = scores_out;
            q4_rr_t32_batch_run(ctx, &brj);
            for (uint32_t i = 0u; i < n_cands; i++) {
                if (cand_ids[i] >= V) scores_out[i] = -FLT_MAX;
            }
            if (x_rot_owned) free(x_rot);
            return Q4_OK;
        }
    } else if (rr_leg) {
        q4_quantize_q8_g32_ref(x_rot, Kf, ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf);
    }
#endif

    float *tmp = ctx->worker_dq;
    int tmp_owned = 0;
    if (!tmp) {
        tmp = (float *)malloc((size_t)Kf * sizeof(float));
        if (!tmp) {
            if (x_rot_owned) free(x_rot);
            return Q4_ERR_INTERNAL;
        }
        tmp_owned = 1;
    }

    for (uint32_t i = 0u; i < n_cands; i++) {
        const uint32_t vid = cand_ids[i];
        if (vid >= V) {
            scores_out[i] = -FLT_MAX;
            continue;
        }
        float val;
#ifdef __hexagon__
        if (rr_t32) {
            q4_dot_tile32_row_batch_hvx(W_full->qtype, W_full->scale_exp_bias, W_full->data,
                                        vid, Kf, 0u, Kf, ctx->act_q8_buf, ctx->act_d_buf,
                                        ctx->act_sum_buf, 1u, vscr, &val);
        } else if (rr_leg) {
            q4_dot_legacy_row_batch_hvx(W_full->qtype, W_full->layout_mode, W_full->scale_exp_bias,
                                        W_full->data, W_full->plane_off, vid, Kf, 0u, Kf,
                                        ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf,
                                        1u, luts, vscr, &val);
        } else if (rr_f32) {
            val = q4_hvx_dot_f32_f32_v81((const float *)W_full->data + (size_t)vid * Kf, x_rot, Kf);
        } else if (rr_bf16) {
            val = q4_hvx_dot_bf16_f32_v81((const uint16_t *)W_full->data + (size_t)vid * Kf, x_rot, Kf) * rr_inv_sh;
        } else if (rr_p12) {
            val = q4_p12_dot_row_f32(W_full->data, vid, 0u, Kf, x_rot, W_full->scale_exp_bias, 0);
        } else
#endif
        {
            val = q4_dot_row_ref(W_full->qtype, W_full->layout_mode, W_full->flags & Q4_QMODE_MASK,
                                 W_full->scale_exp_bias, W_full->data, W_full->plane_off,
                                 vid, Kf, x_rot, tmp);
        }
        scores_out[i] = val;
    }

    if (tmp_owned) free(tmp);
    if (x_rot_owned) free(x_rot);
    return Q4_OK;
}

int q4_lm_head_shortlist_batch_f32_ex(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                      const q4_tensor_view_t *W_1bit,
                                      const q4_tensor_view_t *W_rnorm,
                                      const float *x_rows, uint32_t n_rows,
                                      uint32_t step_flags, uint32_t top_m,
                                      float *logits_out, uint32_t *top16_ids_out,
                                      float *top16_vals_out, uint32_t *argmax_out,
                                      uint32_t band_lo_end, uint32_t band_hi_start) {
    /* Prefer 2-bit Lloyd-Max FWHT-128 sidecar whenever Q4_TID_LM_HEAD_2BIT is loaded! */
    if (ctx && W_full && ctx->global_t[Q4_TID_LM_HEAD_2BIT].data &&
        ctx->global_t[Q4_TID_LM_HEAD_2BIT].qtype == Q4_QT_HVX_W2_LMHEAD &&
        ctx->global_t[Q4_TID_LM_HEAD_2BIT].layout_mode == Q4_LAYOUT_HVX_TILE128_W2 &&
        ctx->global_t[Q4_TID_LM_HEAD_2BIT].n_rows == W_full->n_rows &&
        ctx->global_t[Q4_TID_LM_HEAD_2BIT].k_cols == W_full->k_cols) {
        return q4_lm_head_shortlist_w2_batch_f32(ctx, W_full, &ctx->global_t[Q4_TID_LM_HEAD_2BIT],
                                                 x_rows, n_rows, step_flags, top_m,
                                                 logits_out, top16_ids_out, top16_vals_out,
                                                 argmax_out, band_lo_end, band_hi_start, NULL, 0u);
    }
    return q4_lm_head_shortlist_batch_f32_frspec(ctx, W_full, W_1bit, W_rnorm, x_rows, n_rows,
                                                 step_flags, top_m, logits_out, top16_ids_out,
                                                 top16_vals_out, argmax_out,
                                                 band_lo_end, band_hi_start, NULL, 0u);
}

int q4_lm_head_shortlist_batch_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                   const q4_tensor_view_t *W_1bit,
                                   const q4_tensor_view_t *W_rnorm,
                                   const float *x_rows, uint32_t n_rows,
                                   uint32_t step_flags, uint32_t top_m,
                                   float *logits_out, uint32_t *top16_ids_out,
                                   float *top16_vals_out, uint32_t *argmax_out) {
    return q4_lm_head_shortlist_batch_f32_ex(ctx, W_full, W_1bit, W_rnorm, x_rows, n_rows,
                                             step_flags, top_m, logits_out, top16_ids_out,
                                             top16_vals_out, argmax_out, 0u, 0u);
}

/* =========================================================================
 * Wave-9 Pillar 3 / M1: Zero-DDR-logits Fused Streaming W6_G64 & SPLIT_W6_hi2
 * Top-K / Greedy Argmax (K <= 8, +0 B DDR allocation!).
 *
 *   - Path A (V >= 4096, 2D uDMA, K=3..8, USE_HMX, Map 5.2A VTCM):
 *       0-repack 2D-uDMA SPLIT_W6_hi2 (width=18,432 B, src_stride=51,200 B, off=+32,768 B;
 *       136.41 MiB vs 378.91 MiB!) -> 3-way overlapped Deep-HMX W2_G64 L1D top-1024
 *       shortlist -> 8T exact W6_G64 Stage-2 rerank (100.00% hard top-1!).
 *   - Path B (V >= 4096, 2D uDMA, K=1..2 or !USE_HMX):
 *       0-repack 2D-uDMA SPLIT_W6_hi2 (136.41 MiB) -> 8T HVX W2_G64 L1D top-1024
 *       shortlist -> 8T exact W6_G64 Stage-2 rerank.
 *   - Path C (V < 4096 or !2D-uDMA, K=4..8, USE_HMX, Map 5.2A VTCM):
 *       Single-pass exact full W6_G64 Deep-HMX fused L1D streaming top-16 / argmax.
 *   - Path D (Fallback):
 *       Exact full W6_G64 HVX fused L1D streaming top-16 / argmax.
 * ========================================================================= */
#define Q4_SPLIT_W6_TOPK_CAND 1024u

typedef struct __attribute__((aligned(64))) {
    float    v[8];
    uint32_t id[8];
} q4_w6_am_slot_t;

typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t *ctx;
#ifdef __hexagon__
    q4_dma_ctx_t    *dma;
    uint8_t         *vbuf[2];
    const uint8_t   *src_base;
    const int8_t    *xq;
    const float     *xd;
    const int32_t   *xsum;
    uint32_t         total_tiles;
    uint32_t         chunk_tiles;
    uint32_t         n_chunks;
    uint32_t         tbytes;
    int              use_udma;
    int              is_hi2_2d;
#else
    const q4_tensor_view_t *W;
    const float            *x_rot;
    uint32_t                band_lo_end;
    uint32_t                band_hi_start;
    const uint32_t         *scatter_ids;
    uint32_t                n_scatter;
#endif
    uint32_t         V;
    uint32_t         n_rows;
    uint32_t         w_cap;      /* 0 => argmax-only in w_res; >0 => per-worker minheap */
    const uint64_t  *grammar_mask;
    uint8_t          grammar_pos0_only;
    q4_cand_t       *w_heaps;    /* [nw][n_rows][w_cap] when w_cap > 0 */
    uint32_t         w_hsz[Q4_DSP_MAX_WORKERS][8];
    float            inv_sh;
    uint32_t         ready_seq  __attribute__((aligned(64)));
    uint32_t         done_total __attribute__((aligned(64)));
    q4_w6_am_slot_t  w_res[Q4_DSP_MAX_WORKERS];
} q4_w6_argmax_job_t;

static inline void q4_w6_sort_top16_emit(const q4_cand_t *src, uint32_t n_src,
                                         uint32_t *t16i, float *t16v) {
    q4_cand_t t16[16];
    uint32_t t16_sz = 0u;
    for (uint32_t i = 0u; i < n_src; ++i) {
        if (!isnan(src[i].score)) {
            minheap_push(t16, &t16_sz, 16u, src[i].score, src[i].id);
        }
    }
    for (uint32_t i = 0u; i < t16_sz; ++i) {
        for (uint32_t k = i + 1u; k < t16_sz; ++k) {
            if (t16[k].score > t16[i].score ||
                (t16[k].score == t16[i].score && t16[k].id < t16[i].id)) {
                q4_cand_t s = t16[i]; t16[i] = t16[k]; t16[k] = s;
            }
        }
        t16i[i] = t16[i].id;
        t16v[i] = t16[i].score;
    }
    for (uint32_t i = t16_sz; i < 16u; ++i) {
        t16i[i] = 0xFFFFFFFFu;
        t16v[i] = -FLT_MAX;
    }
}

#ifdef __hexagon__
typedef struct __attribute__((aligned(64))) {
    q4_hmx_i8_pipe_t pipe;
    uint32_t         V;
    uint32_t         n_rows;
    uint32_t         w_cap;      /* 0 => argmax-only; >0 => per-worker minheap */
    int              is_hi2_2d;  /* 1 => 2D uDMA [hi2|sr] width=18432 stride=51200 off=+32768 */
    const uint64_t  *grammar_mask;
    uint8_t          grammar_pos0_only;
    q4_cand_t       *w_heaps;    /* [nw][n_rows][w_cap] */
    uint32_t         w_hsz[Q4_DSP_MAX_WORKERS][8];
    q4_w6_am_slot_t  w_res[Q4_DSP_MAX_WORKERS];
} q4_w6_hmx_topk_job_t;

static inline void q4_w6_hmx_topk_epi_slice(q4_w6_hmx_topk_job_t *j,
                                            uint32_t pair_base, uint32_t cur_bp,
                                            uint32_t hslot, uint32_t sc_slot,
                                            uint32_t wid, uint32_t nw) {
    const q4_hmx_i8_pipe_t *p = &j->pipe;
    const uint32_t nr         = j->n_rows;
    const uint32_t n_rp       = (nr + 1u) >> 1;
    const uint32_t total      = cur_bp * n_rp;
    const uint32_t w_cap      = j->w_cap;
    float u_ab[2][64] __attribute__((aligned(128)));

    #pragma clang loop unroll(disable) vectorize(disable)
    for (uint32_t idx = wid; idx < total; idx += nw) {
        const uint32_t bp = idx / n_rp;
        const uint32_t rp = idx - bp * n_rp;
        const uint32_t ra = rp * 2u;
        const uint32_t rb = ra + 1u;
        const uint32_t n_tok = (rb < nr) ? 2u : 1u;
        const uint16_t *out_u16 = (const uint16_t *)(
            p->out_crot[hslot] + (size_t)bp * p->out_pair_bytes) + (size_t)rp * 64u;
        const float *sc_w = p->sc_w_eff[sc_slot] + (size_t)bp * p->sc_pair_f32;
        const float *sxa  = p->sx_rows_base + (size_t)ra * 32u;
        const float *sxb  = (n_tok == 2u) ? (p->sx_rows_base + (size_t)rb * 32u) : sxa;

        q4_hmx_epilogue_rowpair_f32_v81(out_u16, sc_w, sxa, sxb, 32u,
                                        u_ab[0], (n_tok == 2u) ? u_ab[1] : NULL);

        const uint32_t r_base = (pair_base + bp) << 6;
        const uint32_t lim_c  = (r_base + 64u <= j->V) ? 64u
                              : ((r_base < j->V) ? (j->V - r_base) : 0u);
        for (uint32_t s = 0u; s < n_tok; ++s) {
            const uint32_t t = ra + s;
            const uint64_t *gm = (j->grammar_mask && (!j->grammar_pos0_only || t == 0u))
                               ? j->grammar_mask : NULL;
            if (w_cap == 0u) {
                float    cv  = j->w_res[wid].v[t];
                uint32_t cid = j->w_res[wid].id[t];
                for (uint32_t c = 0u; c < lim_c; ++c) {
                    const uint32_t gid = r_base + c;
                    if (gm && !q4_gmask_allow(gm, gid)) continue;
                    const float    val = u_ab[s][c];
                    if (!isnan(val) && (val > cv || (val == cv && gid < cid))) {
                        cv  = val;
                        cid = gid;
                    }
                }
                j->w_res[wid].v[t]  = cv;
                j->w_res[wid].id[t] = cid;
            } else {
                q4_cand_t *lh = j->w_heaps + ((size_t)wid * nr + t) * w_cap;
                uint32_t hsz  = j->w_hsz[wid][t];
                for (uint32_t c = 0u; c < lim_c; ++c) {
                    const uint32_t gid = r_base + c;
                    if (gm && !q4_gmask_allow(gm, gid)) continue;
                    const float    val = u_ab[s][c];
                    if (isnan(val)) continue;
                    if (hsz == w_cap && (val < lh[0].score || (val == lh[0].score && gid > lh[0].id))) {
                        continue;
                    }
                    minheap_push(lh, &hsz, w_cap, val, gid);
                }
                j->w_hsz[wid][t] = hsz;
            }
        }
    }
}

static void q4_w6_hmx_topk_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_w6_hmx_topk_job_t *j = (q4_w6_hmx_topk_job_t *)arg;
    q4_hmx_i8_pipe_t     *p = &j->pipe;
    const uint32_t n_other  = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;

    for (uint32_t ci = 0u; ci < p->n_chunks; ++ci) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        const uint32_t p0    = ci * p->chunk_pairs;
        const uint32_t pc    = (p0 + p->chunk_pairs <= p->n_pairs) ? p->chunk_pairs : (p->n_pairs - p0);
        const uint32_t cslot = ci & 1u;
        const uint8_t *vcur;

        if (p->use_udma) {
            if (wid == 0u) {
                (void)q4_dma_wait_all(p->dma);
                if (ci + 1u < p->n_chunks) {
                    const uint32_t np0 = (ci + 1u) * p->chunk_pairs;
                    const uint32_t npc = (np0 + p->chunk_pairs <= p->n_pairs) ? p->chunk_pairs : (p->n_pairs - np0);
                    if (j->is_hi2_2d) {
                        const uint64_t nsrc64 = (uint64_t)(uintptr_t)(
                            p->src_base + (size_t)np0 * 2u * 51200u + 32768u);
                        (void)q4_dma_copy_async_2d_va64(p->dma, cslot ^ 1u, p->vbuf[cslot ^ 1u],
                                                        nsrc64, 18432u, npc * 2u, 51200u, 18432u, 1);
                    } else {
                        (void)q4_dma_copy_async_1d(p->dma, cslot ^ 1u, p->vbuf[cslot ^ 1u],
                                                   p->src_base + (size_t)np0 * p->pair_bytes,
                                                   npc * (uint32_t)p->pair_bytes, 1);
                    }
                }
            }
            if (n_other > 0u && q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            vcur = p->vbuf[cslot];
        } else {
            vcur = p->src_base + (size_t)p0 * p->pair_bytes;
        }

        const uint32_t n_st = (pc + p->super_pairs - 1u) / p->super_pairs;
        if (n_other == 0u) {
            for (uint32_t si = 0u; si < n_st; ++si) {
                const uint32_t sp0 = si * p->super_pairs;
                const uint32_t sb  = (sp0 + p->super_pairs <= pc) ? p->super_pairs : (pc - sp0);
                q4_pipe_prep_super_slice(p, vcur, sp0, sb, 0u, 0u, 0u, 1u);
                p->hmx_args[0].cur_bp = sb;
                int hrc = q4_session_hmx_submit(p->ctx->sess, q4_pipe_hmx_cb, &p->hmx_args[0]);
                if (hrc == Q4_OK) hrc = q4_session_hmx_wait(p->ctx->sess);
                if (hrc != Q4_OK) { p->hmx_err = hrc; break; }
                q4_w6_hmx_topk_epi_slice(j, p0 + sp0, sb, 0u, 0u, 0u, 1u);
            }
            continue;
        }

        const uint32_t sb0 = (p->super_pairs <= pc) ? p->super_pairs : pc;
        q4_pipe_prep_super_slice(p, vcur, 0u, sb0, 0u, 0u, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;

        for (uint32_t si = 0u; si < n_st; ++si) {
            const uint32_t cur = si & 1u;
            const uint32_t nxt = cur ^ 1u;
            const uint32_t sp0 = si * p->super_pairs;
            const uint32_t sb  = (sp0 + p->super_pairs <= pc) ? p->super_pairs : (pc - sp0);
            int sub_rc = Q4_OK;
            if (wid == 0u) {
                p->hmx_args[cur].cur_bp = sb;
                sub_rc = q4_session_hmx_submit(p->ctx->sess, q4_pipe_hmx_cb, &p->hmx_args[cur]);
            }
            if (si > 0u) {
                const uint32_t p_sp0 = (si - 1u) * p->super_pairs;
                const uint32_t p_sb  = (p_sp0 + p->super_pairs <= pc) ? p->super_pairs : (pc - p_sp0);
                q4_w6_hmx_topk_epi_slice(j, p0 + p_sp0, p_sb, nxt, (si - 1u) % 3u, wid, nw);
            }
            if (si + 1u < n_st) {
                const uint32_t n_sp0 = (si + 1u) * p->super_pairs;
                const uint32_t n_sb  = (n_sp0 + p->super_pairs <= pc) ? p->super_pairs : (pc - n_sp0);
                q4_pipe_prep_super_slice(p, vcur, n_sp0, n_sb, nxt, (si + 1u) % 3u, wid, nw);
            }
            if (wid == 0u) {
                int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
                if (wrc != Q4_OK) {
                    __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
                }
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
        }
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        const uint32_t l_sp0 = (n_st - 1u) * p->super_pairs;
        const uint32_t l_sb  = (l_sp0 + p->super_pairs <= pc) ? p->super_pairs : (pc - l_sp0);
        q4_w6_hmx_topk_epi_slice(j, p0 + l_sp0, l_sb, (n_st - 1u) & 1u, (n_st - 1u) % 3u, wid, nw);
        if (ci + 1u < p->n_chunks) {
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) break;
        }
    }
}

static void q4_lm_head_argmax_fused_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_w6_argmax_job_t *s = (q4_w6_argmax_job_t *)arg;
    const uint32_t nr      = s->n_rows;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const float    inv_sh  = s->inv_sh;
    const uint32_t K       = 2048u;
    const uint32_t ng      = 32u;
    const uint32_t l4s     = 1024u; /* K >> 1 */
    const uint32_t h2s     = 512u;  /* K >> 2 */
    const uint32_t tbytes  = s->tbytes;
    const uint32_t w_cap   = s->w_cap;
    const int      is_hi2  = s->is_hi2_2d;

    int32_t dots_stk[512] __attribute__((aligned(128)));
    int32_t *dots4 = s->ctx->worker_dq
                   ? ((int32_t *)(s->ctx->worker_dq + (size_t)wid * 12288u))
                   : dots_stk;

    float    bv[8];
    uint32_t bid[8];
    uint32_t hsz[8];
    for (uint32_t t = 0u; t < nr; t++) {
        bv[t]  = -HUGE_VALF;
        bid[t] = 0xFFFFFFFFu;
        hsz[t] = 0u;
    }

    for (uint32_t ci = 0u; ci < s->n_chunks; ci++) {
        const uint32_t cur   = ci & 1u;
        const uint32_t nxt   = cur ^ 1u;
        const uint32_t ui    = ci * s->chunk_tiles;
        const uint32_t rem_u = s->total_tiles - ui;
        const uint32_t cur_u = (rem_u < s->chunk_tiles) ? rem_u : s->chunk_tiles;
        const uint32_t r_off = ui * 32u;
        const uint32_t max_r = cur_u * 32u;
        const uint32_t cur_r = (s->V - r_off < max_r) ? (s->V - r_off) : max_r;
        const uint8_t *base;

        if (s->use_udma) {
            if (wid == 0u) {
                (void)q4_dma_wait_all(s->dma);
                if (ci > 0u && n_other > 0u) {
                    const uint32_t need = ci * n_other;
                    while (__atomic_load_n(&s->done_total, __ATOMIC_ACQUIRE) < need) {
                        __asm__ volatile("pause(#8)" ::: "memory");
                    }
                }
                if (ci + 1u < s->n_chunks) {
                    const uint32_t nui   = ui + s->chunk_tiles;
                    const uint32_t nrem  = s->total_tiles - nui;
                    const uint32_t nxt_u = (nrem < s->chunk_tiles) ? nrem : s->chunk_tiles;
                    if (is_hi2) {
                        const uint64_t nsrc64 = (uint64_t)(uintptr_t)(
                            s->src_base + (size_t)nui * 51200u + 32768u);
                        if (q4_dma_copy_async_2d_va64(s->dma, nxt, s->vbuf[nxt], nsrc64,
                                                      18432u, nxt_u, 51200u, 18432u, 1) != Q4_OK) {
                            const uint8_t *sp = s->src_base + (size_t)nui * 51200u + 32768u;
                            for (uint32_t k = 0u; k < nxt_u; ++k) {
                                memcpy(s->vbuf[nxt] + (size_t)k * 18432u, sp + (size_t)k * 51200u, 18432u);
                            }
                        }
                    } else {
                        const uint32_t nbytes = nxt_u * tbytes;
                        const uint8_t *nsrc   = s->src_base + (size_t)nui * tbytes;
                        if (q4_dma_copy_async_1d(s->dma, nxt, s->vbuf[nxt], nsrc, nbytes, 1) != Q4_OK) {
                            memcpy(s->vbuf[nxt], nsrc, nbytes);
                        }
                    }
                }
                __atomic_store_n(&s->ready_seq, ci + 1u, __ATOMIC_RELEASE);
            } else {
                const uint32_t want = ci + 1u;
                while (__atomic_load_n(&s->ready_seq, __ATOMIC_ACQUIRE) < want) {
                    __asm__ volatile("pause(#8)" ::: "memory");
                }
            }
            base = s->vbuf[cur];
        } else {
            base = s->src_base + (size_t)ui * tbytes;
        }

        if (is_hi2) {
            if (nr == 1u && cur_u >= nw) {
                /* Wave 4C (W4C-L1): Whole-tile fused W2_G64 dot+scale+reduce (32 rows/call, 0 dots4 L1D)
                 * + register-cached branch-lean IEEE-754 NaN-rejecting minheap scan! */
                float out32[32] __attribute__((aligned(128)));
                q4_cand_t *lh = s->w_heaps + (size_t)wid * w_cap;
                uint32_t cur_hsz = hsz[0];
                for (uint32_t ti = wid; ti < cur_u; ti += nw) {
                    const uint32_t tile_r0 = ti * 32u;
                    if (tile_r0 >= cur_r) break;
                    const uint32_t tile_nr = (tile_r0 + 32u <= cur_r) ? 32u : (cur_r - tile_r0);
                    const uint32_t n_quads = (tile_nr + 3u) >> 2;
                    q4_hvx_dot_scale_t32_w2_2048_tile_v81(base + (size_t)ti * 18432u,
                                                          s->xq, s->xsum, s->xd, out32, n_quads);
                    const uint32_t gid0 = r_off + tile_r0;
                    const uint64_t *gm0 = s->grammar_mask;
                    if (cur_hsz == w_cap) {
                        float    min_sc = lh[0].score;
                        uint32_t min_id = lh[0].id;
                        for (uint32_t i = 0u; i < tile_nr; ++i) {
                            if (gm0 && !q4_gmask_allow(gm0, gid0 + i)) continue;
                            const float val = out32[i];
                            if (!(val > min_sc) && !(val == min_sc && (gid0 + i) < min_id)) continue;
                            minheap_push(lh, &cur_hsz, w_cap, val, gid0 + i);
                            min_sc = lh[0].score;
                            min_id = lh[0].id;
                        }
                    } else {
                        for (uint32_t i = 0u; i < tile_nr; ++i) {
                            if (gm0 && !q4_gmask_allow(gm0, gid0 + i)) continue;
                            const float val = out32[i];
                            if (isnan(val)) continue;
                            if (cur_hsz == w_cap &&
                                !(val > lh[0].score) && !(val == lh[0].score && (gid0 + i) < lh[0].id)) {
                                continue;
                            }
                            minheap_push(lh, &cur_hsz, w_cap, val, gid0 + i);
                        }
                    }
                }
                hsz[0] = cur_hsz;
            } else {
                /* Wave 3E (W3E-1): Interleaved 4-row stride + lockstep 2rows x K={4,2,1} W2_G64! */
                for (uint32_t r = wid * 4u; r < cur_r; r += nw * 4u) {
                    const uint8_t  *tile = base + (size_t)(r >> 5) * 18432u;
                    const uint32_t  tr   = r & 31u;
                    const uint8_t  *h2   = tile + (size_t)tr * h2s;
                    const uint16_t *sr0  = (const uint16_t *)(tile + 16384u + (size_t)tr * ng * 2u);
                    const uint32_t  nrem = (r + 4u <= cur_r) ? 4u : (cur_r - r);
                    for (uint32_t t0 = 0u; t0 < nr; ) {
                        const uint32_t rem_t = nr - t0;
                        const uint32_t step  = (rem_t >= 4u) ? 4u : ((rem_t >= 2u) ? 2u : 1u);
                        const int8_t  *xq0   = s->xq + (size_t)t0 * K;
                        if (step == 4u) {
                            q4_hvx_dot_t32_w2_2048_2rows_k4_v81(h2, xq0, K, 1u, dots4);
                            q4_hvx_dot_t32_w2_2048_2rows_k4_v81(h2 + (size_t)2u * h2s, xq0, K, 1u,
                                                                dots4 + (size_t)2u * ng);
                        } else if (step == 2u) {
                            q4_hvx_dot_t32_w2_2048_2rows_k2_v81(h2, xq0, K, 1u, dots4);
                            q4_hvx_dot_t32_w2_2048_2rows_k2_v81(h2 + (size_t)2u * h2s, xq0, K, 1u,
                                                                dots4 + (size_t)2u * ng);
                        } else {
                            q4_hvx_dot_t32_w2_2048_4rows_v81(h2, xq0, 1u, dots4);
                        }
                        for (uint32_t k = 0u; k < step; ++k) {
                            const uint32_t t = t0 + k;
                            float out4[4];
                            q4_hvx_scale_dot_g64_k2048_4rows_v81(dots4 + (size_t)k * 4u * ng,
                                                                 s->xsum + (size_t)t * ng,
                                                                 sr0, s->xd + (size_t)t * ng, 3, out4);
                            q4_cand_t *lh = s->w_heaps + ((size_t)wid * nr + t) * w_cap;
                            uint32_t cur_hsz = hsz[t];
                            const uint64_t *gm = (s->grammar_mask && (!s->grammar_pos0_only || t == 0u))
                                               ? s->grammar_mask : NULL;
                            if (cur_hsz == w_cap) {
                                float    min_sc = lh[0].score;
                                uint32_t min_id = lh[0].id;
                                for (uint32_t i = 0u; i < nrem; ++i) {
                                    const uint32_t gid = r_off + r + i;
                                    if (gm && !q4_gmask_allow(gm, gid)) continue;
                                    const float    val = out4[i];
                                    if (!(val > min_sc) && !(val == min_sc && gid < min_id)) continue;
                                    minheap_push(lh, &cur_hsz, w_cap, val, gid);
                                    min_sc = lh[0].score;
                                    min_id = lh[0].id;
                                }
                            } else {
                                for (uint32_t i = 0u; i < nrem; ++i) {
                                    const uint32_t gid = r_off + r + i;
                                    if (gm && !q4_gmask_allow(gm, gid)) continue;
                                    const float    val = out4[i];
                                    if (isnan(val)) continue;
                                    if (cur_hsz == w_cap &&
                                        !(val > lh[0].score) && !(val == lh[0].score && gid < lh[0].id)) {
                                        continue;
                                    }
                                    minheap_push(lh, &cur_hsz, w_cap, val, gid);
                                }
                            }
                            hsz[t] = cur_hsz;
                        }
                        t0 += step;
                    }
                }
            }
        } else {
            /* Exact full W6_G64: 4-row-aligned contiguous partition across workers. */
            const uint32_t n4   = (cur_r + 3u) >> 2;
            const uint32_t p4   = (n4 + nw - 1u) / nw;
            const uint32_t r0   = wid * p4 * 4u;
            const uint32_t r1_0 = r0 + p4 * 4u;
            const uint32_t r1   = (r1_0 < cur_r) ? r1_0 : cur_r;

            for (uint32_t r = r0; r < r1; r += 4u) {
                const uint8_t  *tile = base + (size_t)(r >> 5) * tbytes;
                const uint32_t  tr   = r & 31u;
                const uint8_t  *l4   = tile + (size_t)tr * l4s;
                const uint8_t  *h2   = tile + (size_t)16u * K + (size_t)tr * h2s;
                const uint16_t *sr0  = (const uint16_t *)(tile + (size_t)24u * K + (size_t)tr * ng * 2u);
                const uint32_t  nrem = (r + 4u <= r1) ? 4u : (r1 - r);

                for (uint32_t t0 = 0u; t0 < nr; ) {
                    const uint32_t rem_t = nr - t0;
                    const uint32_t step  = (rem_t >= 4u) ? 4u : ((rem_t >= 2u) ? 2u : 1u);
                    const int8_t  *xq0   = s->xq + (size_t)t0 * K;

                    if (step == 4u) {
                        q4_hvx_dot_t32_w6_2048_2rows_k4_v81(l4, h2, xq0, K, 1u, dots4);
                        q4_hvx_dot_t32_w6_2048_2rows_k4_v81(l4 + (size_t)2u * l4s, h2 + (size_t)2u * h2s,
                                                            xq0, K, 1u, dots4 + (size_t)2u * ng);
                    } else if (step == 2u) {
                        q4_hvx_dot_t32_w6_2048_2rows_k2_v81(l4, h2, xq0, K, 1u, dots4);
                        q4_hvx_dot_t32_w6_2048_2rows_k2_v81(l4 + (size_t)2u * l4s, h2 + (size_t)2u * h2s,
                                                            xq0, K, 1u, dots4 + (size_t)2u * ng);
                    } else {
                        q4_hvx_dot_t32_w6_2048_4rows_v81(l4, h2, xq0, 1u, dots4);
                    }

                    for (uint32_t k = 0u; k < step; k++) {
                        const uint32_t t = t0 + k;
                        float out4[4];
                        q4_hvx_scale_dot_g64_k2048_4rows_v81(dots4 + (size_t)k * 4u * ng,
                                                             s->xsum + (size_t)t * ng,
                                                             sr0, s->xd + (size_t)t * ng, 63, out4);
                        const uint64_t *gm = (s->grammar_mask && (!s->grammar_pos0_only || t == 0u))
                                           ? s->grammar_mask : NULL;
                        if (w_cap == 0u) {
                            float    cv  = bv[t];
                            uint32_t cid = bid[t];
                            for (uint32_t i = 0u; i < nrem; i++) {
                                const uint32_t gid = r_off + r + i;
                                if (gm && !q4_gmask_allow(gm, gid)) continue;
                                const float    val = out4[i] * inv_sh;
                                if (!isnan(val) && (val > cv || (val == cv && gid < cid))) {
                                    cv  = val;
                                    cid = gid;
                                }
                            }
                            bv[t]  = cv;
                            bid[t] = cid;
                        } else {
                            q4_cand_t *lh = s->w_heaps + ((size_t)wid * nr + t) * w_cap;
                            uint32_t cur_hsz = hsz[t];
                            for (uint32_t i = 0u; i < nrem; i++) {
                                const uint32_t gid = r_off + r + i;
                                if (gm && !q4_gmask_allow(gm, gid)) continue;
                                const float    val = out4[i] * inv_sh;
                                if (isnan(val)) continue;
                                if (cur_hsz == w_cap &&
                                    (val < lh[0].score || (val == lh[0].score && gid > lh[0].id))) {
                                    continue;
                                }
                                minheap_push(lh, &cur_hsz, w_cap, val, gid);
                            }
                            hsz[t] = cur_hsz;
                        }
                    }
                    t0 += step;
                }
            }
        }

        if (s->use_udma && wid != 0u) {
            (void)__atomic_fetch_add(&s->done_total, 1u, __ATOMIC_RELEASE);
        }
    }

    for (uint32_t t = 0u; t < nr; t++) {
        s->w_res[wid].v[t]  = bv[t];
        s->w_res[wid].id[t] = bid[t];
        s->w_hsz[wid][t]    = hsz[t];
    }
}

/* Wave 4A (W4A-3): 8T parallel FR-Spec scatter row scorer for SPLIT_W6_hi2 (576 B/row) & exact W6_G64. */
typedef struct {
    q4_engine_ctx_t        *ctx;
    const q4_tensor_view_t *W;
    const int8_t           *xq;
    const float            *xd;
    const int32_t          *xsum;
    const uint32_t         *scatter_ids;
    uint32_t                n_scatter;
    uint32_t                band_lo_end;
    uint32_t                band_hi_start;
    uint32_t                V;
    uint32_t                n_rows;
    uint32_t                w_cap;
    int                     is_hi2;
    int8_t                  hi2_sc_bias;
    q4_cand_t              *w_heaps;
    uint32_t              (*w_hsz)[8];
    q4_w6_am_slot_t        *w_res;
} q4_w6_frspec_scatter_job_t;

static __attribute__((noinline)) void q4_w6_frspec_scatter_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_w6_frspec_scatter_job_t *j = (q4_w6_frspec_scatter_job_t *)arg;
    if (wid >= Q4_DSP_MAX_WORKERS || !j->scatter_ids || j->n_scatter == 0u) return;
    const uint32_t per = (j->n_scatter + nw - 1u) / nw;
    const uint32_t s0  = wid * per;
    if (s0 >= j->n_scatter) return;
    const uint32_t s1  = (s0 + per < j->n_scatter) ? (s0 + per) : j->n_scatter;

    const q4_tensor_view_t *W = j->W;
    const uint32_t nr    = j->n_rows;
    const uint32_t w_cap = j->w_cap;
    const uint32_t blo   = j->band_lo_end;
    const uint32_t bhi   = j->band_hi_start;
    const uint32_t V     = j->V;
    uint8_t *vscr = j->ctx->worker_dq
                  ? (uint8_t *)(j->ctx->worker_dq + (size_t)wid * 12288u) : NULL;
    if (!vscr) return;

    int32_t dots[32] __attribute__((aligned(128)));
    float   vals[8];
    for (uint32_t s = s0; s < s1; ++s) {
        const uint32_t gid = j->scatter_ids[s];
        if (gid < blo || gid >= bhi || gid >= V) continue;
        if (j->is_hi2) {
            const uint8_t *tile = W->data + (size_t)(gid >> 5) * 51200u;
            const uint32_t tr   = gid & 31u;
            const uint8_t *h2   = tile + 32768u + (size_t)tr * 512u;
            const uint8_t *sr   = tile + 49152u + (size_t)tr * 64u;
            for (uint32_t c = 0u; c < 2048u; c += 512u) {
                q4_hvx_unpack_tile32_w2_u8_v81(vscr + c, h2 + (c >> 2));
            }
            for (uint32_t t = 0u; t < nr; ++t) {
                q4_hvx_dot_u8_g64_pairs_v81(vscr, j->xq + (size_t)t * 2048u, 16u, dots);
                const float val = q4_combine_t32_g64_row(dots, j->xsum + (size_t)t * 32u,
                                                         sr, j->xd + (size_t)t * 32u, 3, 32u,
                                                         j->hi2_sc_bias);
                if (isnan(val)) continue;
                q4_cand_t *lh = j->w_heaps + ((size_t)wid * nr + t) * w_cap;
                uint32_t cur_hsz = j->w_hsz[wid][t];
                if (cur_hsz == w_cap &&
                    (val < lh[0].score || (val == lh[0].score && gid > lh[0].id))) {
                    continue;
                }
                minheap_push(lh, &cur_hsz, w_cap, val, gid);
                j->w_hsz[wid][t] = cur_hsz;
            }
        } else {
            q4_dot_tile32_row_batch_hvx(W->qtype, W->scale_exp_bias, W->data, gid, 2048u,
                                        0u, 2048u, j->xq, j->xd, j->xsum, nr, vscr, vals);
            for (uint32_t t = 0u; t < nr; ++t) {
                const float val = vals[t];
                if (isnan(val)) continue;
                if (w_cap == 0u) {
                    if (val > j->w_res[wid].v[t] ||
                        (val == j->w_res[wid].v[t] && gid < j->w_res[wid].id[t])) {
                        j->w_res[wid].v[t]  = val;
                        j->w_res[wid].id[t] = gid;
                    }
                } else {
                    q4_cand_t *lh = j->w_heaps + ((size_t)wid * nr + t) * w_cap;
                    uint32_t cur_hsz = j->w_hsz[wid][t];
                    if (cur_hsz == w_cap &&
                        (val < lh[0].score || (val == lh[0].score && gid > lh[0].id))) {
                        continue;
                    }
                    minheap_push(lh, &cur_hsz, w_cap, val, gid);
                    j->w_hsz[wid][t] = cur_hsz;
                }
            }
        }
    }
}
#else
static void q4_lm_head_argmax_host_worker(void *arg, uint32_t wid, uint32_t nw) {
    q4_w6_argmax_job_t *s = (q4_w6_argmax_job_t *)arg;
    const uint32_t nr  = s->n_rows;
    const uint32_t per = (s->V + nw - 1u) / nw;
    const uint32_t r0  = wid * per;
    const uint32_t r1  = (r0 + per < s->V) ? (r0 + per) : s->V;
    const uint32_t w_cap = s->w_cap;
    float tmp[2048];
    float    bv[8];
    uint32_t bid[8];
    uint32_t hsz[8];
    for (uint32_t t = 0u; t < nr; t++) {
        bv[t]  = -HUGE_VALF;
        bid[t] = 0xFFFFFFFFu;
        hsz[t] = 0u;
    }
    const q4_tensor_view_t *W = s->W;
    const uint32_t blo = s->band_lo_end;
    const uint32_t bhi = s->band_hi_start;
    const uint64_t *gmask = s->grammar_mask;
    const uint8_t   gpos0 = s->grammar_pos0_only;
    for (uint32_t r = r0; r < r1; r++) {
        if (blo > 0u && r >= blo && r < bhi) continue;
        if (gmask && (!gpos0 || nr == 1u) && !q4_gmask_allow(gmask, r)) continue;
        q4_dequant_row_ref(W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK,
                           W->scale_exp_bias, W->data, W->plane_off, r, 2048u, tmp);
        for (uint32_t t = 0u; t < nr; t++) {
            if (!q4_gmask_row_allow(gmask, gpos0, t, r)) continue;
            const float *xt = s->x_rot + (size_t)t * 2048u;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint32_t c = 0u; c < 2048u; c += 4u) {
                acc0 += tmp[c + 0u] * xt[c + 0u];
                acc1 += tmp[c + 1u] * xt[c + 1u];
                acc2 += tmp[c + 2u] * xt[c + 2u];
                acc3 += tmp[c + 3u] * xt[c + 3u];
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            if (!isnan(acc) && (acc > bv[t] || (acc == bv[t] && r < bid[t]))) {
                bv[t]  = acc;
                bid[t] = r;
            }
            if (w_cap > 0u && !isnan(acc)) {
                q4_cand_t *lh = s->w_heaps + ((size_t)wid * nr + t) * w_cap;
                if (hsz[t] < w_cap || acc > lh[0].score || (acc == lh[0].score && r < lh[0].id)) {
                    minheap_push(lh, &hsz[t], w_cap, acc, r);
                }
            }
        }
    }
    if (blo > 0u && s->scatter_ids && s->n_scatter > 0u) {
        const uint32_t sper = (s->n_scatter + nw - 1u) / nw;
        const uint32_t sc0  = wid * sper;
        const uint32_t sc1  = (sc0 + sper < s->n_scatter) ? (sc0 + sper) : s->n_scatter;
        for (uint32_t si = sc0; si < sc1; ++si) {
            const uint32_t r = s->scatter_ids[si];
            if (r < blo || r >= bhi || r >= s->V) continue;
            q4_dequant_row_ref(W->qtype, W->layout_mode, W->flags & Q4_QMODE_MASK,
                               W->scale_exp_bias, W->data, W->plane_off, r, 2048u, tmp);
            for (uint32_t t = 0u; t < nr; t++) {
                const float *xt = s->x_rot + (size_t)t * 2048u;
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (uint32_t c = 0u; c < 2048u; c += 4u) {
                    acc0 += tmp[c + 0u] * xt[c + 0u];
                    acc1 += tmp[c + 1u] * xt[c + 1u];
                    acc2 += tmp[c + 2u] * xt[c + 2u];
                    acc3 += tmp[c + 3u] * xt[c + 3u];
                }
                float acc = (acc0 + acc1) + (acc2 + acc3);
                if (!isnan(acc) && (acc > bv[t] || (acc == bv[t] && r < bid[t]))) {
                    bv[t]  = acc;
                    bid[t] = r;
                }
                if (w_cap > 0u && !isnan(acc)) {
                    q4_cand_t *lh = s->w_heaps + ((size_t)wid * nr + t) * w_cap;
                    if (hsz[t] < w_cap || acc > lh[0].score || (acc == lh[0].score && r < lh[0].id)) {
                        minheap_push(lh, &hsz[t], w_cap, acc, r);
                    }
                }
            }
        }
    }
    for (uint32_t t = 0u; t < nr; t++) {
        s->w_res[wid].v[t]  = bv[t];
        s->w_res[wid].id[t] = bid[t];
        s->w_hsz[wid][t]    = hsz[t];
    }
}
#endif

int q4_linear_t32_w6_topk_f32_frspec(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                     const float *x_final, uint32_t n_rows, uint32_t step_flags,
                                     uint32_t *argmax_out, float *argmax_val_out,
                                     uint32_t *top16_ids_out, float *top16_vals_out,
                                     uint32_t band_lo_end, uint32_t band_hi_start,
                                     const uint32_t *scatter_ids, uint32_t n_scatter,
                                     uint32_t cand_cap_override) {
    if (!ctx || !W || !W->data || !x_final || (!argmax_out && !(top16_ids_out && top16_vals_out))) {
        return Q4_ERR_INVALID_ARG;
    }
    if (n_rows == 0u || n_rows > 8u || W->n_rows == 0u) return Q4_ERR_UNSUPPORTED_QT;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) != 0u) return Q4_ERR_UNSUPPORTED_QT;
    if (W->qtype != Q4_QT_HVX_W6_G64 || W->layout_mode != Q4_LAYOUT_HVX_TILE32 || W->k_cols != 2048u) {
        return Q4_ERR_UNSUPPORTED_QT;
    }

    const uint32_t V       = W->n_rows;
    const uint32_t nw      = q4_session_n_workers(ctx->sess);
    const uint32_t nw_lim  = (nw < Q4_DSP_MAX_WORKERS) ? nw : Q4_DSP_MAX_WORKERS;
    const float    inv_sh  = (W->scale_exp_bias == 0) ? 1.0f : ldexpf(1.0f, -(int)W->scale_exp_bias);
    const int      want_t16 = (top16_ids_out && top16_vals_out) ? 1 : 0;
    const int      band_on = (!ctx->active_grammar_mask && band_lo_end >= 4096u && (band_lo_end & 31u) == 0u &&
                              band_lo_end < band_hi_start && band_hi_start <= V &&
                              (V - band_hi_start) < Q4_SPLIT_W6_TOPK_CAND) ? 1 : 0;

#ifdef __hexagon__
    const uint32_t V_scan   = band_on ? band_lo_end : V;
    const uint32_t hi_cnt   = band_on ? (V - band_hi_start) : 0u;
    const uint32_t tail_cnt = (V_scan & 63u);
    const uint32_t cand_cap = (cand_cap_override >= 32u && cand_cap_override < Q4_SPLIT_W6_TOPK_CAND)
                            ? cand_cap_override : Q4_SPLIT_W6_TOPK_CAND;
    if (!ctx->act_q8_buf || !ctx->act_d_buf || !ctx->act_sum_buf || n_rows > ctx->act_q8_cap_k ||
        ((uintptr_t)W->data & 127u) != 0u) {
        return Q4_ERR_UNSUPPORTED_QT;
    }
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
    const int can_split_hi2 = (V_scan >= 4096u && !ctx->dma_busy_moe && vtcm && dma &&
                               dma->udma_enabled && q4_ptr_is_ddr(vtcm, W->data) &&
                               vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1]) ? 1 : 0;
    const int want_hmx = ((step_flags & Q4_STEP_FLAG_USE_HMX) != 0u &&
                          ctx->hmx_i8_verified >= 0 && vtcm && vtcm->hmx_a2.ready &&
                          ctx->worker_dq && q4_session_hmx_available(ctx->sess) &&
                          ((can_split_hi2 && n_rows >= 3u) || (!can_split_hi2 && n_rows >= 4u))) ? 1 : 0;

    /* Scratch allocation for top-cand_cap (SPLIT_W6_hi2: 512 draft / 1024 target) or top-16 (exact W6). */
    const uint32_t top_m = can_split_hi2
                         ? (cand_cap + hi_cnt + tail_cnt)
                         : (want_t16 ? 16u : 0u);
    uint32_t w_cap = 0u;
    if (can_split_hi2) {
        const uint32_t min_wcap = (cand_cap < 256u) ? 64u : 256u;
        if (want_hmx) {
            const uint32_t n_rp = (n_rows + 1u) >> 1;
            uint32_t ga = n_rp, gb = nw_lim;
            while (gb != 0u) {
                uint32_t gt = ga % gb;
                ga = gb;
                gb = gt;
            }
            const uint32_t w_per_tok = (ga > 0u) ? (nw_lim / ga) : 1u;
            if (w_per_tok <= 1u) {
                w_cap = cand_cap;
            } else {
                w_cap = (((cand_cap * 5u) / (4u * w_per_tok)) + 63u) & ~63u;
                if (w_cap < min_wcap) w_cap = min_wcap;
                if (w_cap > cand_cap) w_cap = cand_cap;
            }
        } else {
            w_cap = (nw_lim >= 6u) ? min_wcap : ((nw_lim >= 2u) ? ((cand_cap + 1u) >> 1) : cand_cap);
            if (w_cap < min_wcap) w_cap = min_wcap;
            if (w_cap > cand_cap) w_cap = cand_cap;
        }
    } else if (want_t16) {
        w_cap = 16u;
    }
    uint8_t *scratch_raw   = NULL;
    int      scratch_owned = 0;
    q4_cand_t *w_heaps     = NULL;
    q4_cand_t *merged_h    = NULL;
    float     *rr_vals     = NULL;
    if (w_cap > 0u) {
        const size_t wh_b = (size_t)nw_lim * n_rows * w_cap * sizeof(q4_cand_t);
        const size_t mh_b = (size_t)n_rows * top_m * sizeof(q4_cand_t);
        const size_t rv_b = can_split_hi2 ? ((size_t)n_rows * top_m * sizeof(float)) : 0u;
        const size_t need = wh_b + mh_b + rv_b + 256u;
        const uintptr_t x_lo = (uintptr_t)x_final;
        const uintptr_t x_hi = x_lo + (size_t)n_rows * 2048u * sizeof(float);
        const uintptr_t q_lo = (uintptr_t)ctx->buf_qkvz;
        const uintptr_t q_hi = q_lo + ctx->buf_qkvz_pool_elems * sizeof(float);
        if (ctx->buf_qkvz && ctx->buf_qkvz_pool_elems * sizeof(float) >= need &&
            (x_hi <= q_lo || x_lo >= q_hi)) {
            scratch_raw = (uint8_t *)ctx->buf_qkvz;
        } else {
            scratch_raw = (uint8_t *)malloc(need);
            if (!scratch_raw) return Q4_ERR_INTERNAL;
            scratch_owned = 1;
        }
        w_heaps  = (q4_cand_t *)scratch_raw;
        merged_h = (q4_cand_t *)(scratch_raw + ((wh_b + 63u) & ~(size_t)63u));
        if (can_split_hi2) {
            rr_vals = (float *)(scratch_raw + (((wh_b + 63u) & ~(size_t)63u) + ((mh_b + 63u) & ~(size_t)63u)));
        }
    }

    int ran_hmx = 0;
    uint32_t hmx_rows_covered = 0u;
    q4_w6_hmx_topk_job_t hj;
    if (want_hmx && (V_scan >> 6) >= 1u) {
        q4_vtcm_preload_drain(ctx);
        int hmx_ok = 1;
        if (ctx->hmx_i8_verified == 0) {
            float se_err = 0.0f;
            uint32_t se_fmask = 0u;
            int src = q4_pipe_i8_selftest_vtcm_ex(ctx->sess, vtcm, &se_err, &se_fmask);
            if (src == Q4_OK && se_fmask == 0u) {
                ctx->hmx_i8_verified = 1;
            } else {
                ctx->hmx_i8_verified = -1;
                hmx_ok = 0;
            }
        }
        if (hmx_ok) {
            int rot_owned = 0;
            float *x_rot = q4_get_fwht_rot(ctx, x_final, n_rows, 2048u, W->fwht_block_size,
                                           W->flags, W->fwht_seed, step_flags, &rot_owned);
            const float *x_use = x_rot ? x_rot : x_final;

            const uint32_t n_pairs     = V_scan >> 6;
            const uint32_t tbytes_eff  = can_split_hi2 ? 18432u : 51200u;
            const uint32_t pbytes_eff  = tbytes_eff * 2u;
            const uint32_t chunk_pairs = can_split_hi2 ? 56u : 20u; /* <= 2,064 KiB < 2,176 KiB */
            const uint32_t c0_pairs    = (chunk_pairs < n_pairs) ? chunk_pairs : n_pairs;
            int use_udma = (!ctx->dma_busy_moe && dma && dma->udma_enabled &&
                            q4_ptr_is_ddr(vtcm, W->data) &&
                            vtcm->hmx_a2.wgt_raw[0] && vtcm->hmx_a2.wgt_raw[1]) ? 1 : 0;
            if (use_udma) {
                int drc;
                if (can_split_hi2) {
                    const uint64_t s0 = (uint64_t)(uintptr_t)(W->data + 32768u);
                    drc = q4_dma_copy_async_2d_va64(dma, 0u, vtcm->hmx_a2.wgt_raw[0],
                                                    s0, 18432u, c0_pairs * 2u, 51200u, 18432u, 1);
                } else {
                    drc = q4_dma_copy_async_1d(dma, 0u, vtcm->hmx_a2.wgt_raw[0],
                                               W->data, c0_pairs * pbytes_eff, 1);
                }
                if (drc != Q4_OK) use_udma = 0;
            }

            /* Quantize & pack X[n_rows, 2048] into hmx_a2.act_crot[0] while chunk 0 uDMAs! */
            uint16_t *tmp_a_rm = (uint16_t *)vtcm->hmx_a2.epilogue_f32;
            q4_hmx_act_i8_job_t aj;
            aj.X        = x_use;
            aj.tmp_a_rm = tmp_a_rm;
            aj.sx_rows  = ctx->act_d_buf;
            aj.m0       = 0u;
            aj.mb       = n_rows;
            aj.k_cols   = 2048u;
            aj.k0       = 0u;
            aj.k_tile   = 2048u;
            aj.k_chunk  = 64u;
            q4_pool_dispatch(ctx->sess, q4_hmx_quant_act_i8_worker, &aj);
            q4_hmx_pack_row_32xK_parallel(ctx->sess, tmp_a_rm, vtcm->hmx_a2.act_crot[0], 2048u);
            if (rot_owned) free(x_rot);

            memset(&hj, 0, sizeof(hj));
            hj.grammar_mask      = ctx->active_grammar_mask;
            hj.grammar_pos0_only = ctx->active_grammar_mask_pos0_only;
            for (uint32_t w = 0u; w < Q4_DSP_MAX_WORKERS; ++w) {
                for (uint32_t t = 0u; t < 8u; ++t) {
                    hj.w_res[w].v[t]  = -HUGE_VALF;
                    hj.w_res[w].id[t] = 0xFFFFFFFFu;
                }
            }
            q4_hmx_i8_pipe_t *p = &hj.pipe;
            p->ctx            = ctx;
            p->vtcm           = vtcm;
            p->dma            = dma;
            p->src_base       = W->data;
            p->vbuf[0]        = vtcm->hmx_a2.wgt_raw[0];
            p->vbuf[1]        = vtcm->hmx_a2.wgt_raw[1];
            p->act_crot[0]    = vtcm->hmx_a2.act_crot[0];
            p->sx_rows_base   = ctx->act_d_buf;
            p->wgt_crot[0]    = vtcm->hmx_a2.wgt_crot[0];
            p->wgt_crot[1]    = vtcm->hmx_a2.wgt_crot[1];
            p->bias_buf[0]    = (uint32_t *)(vtcm->hmx_a2.act_crot[1] + 0u);
            p->bias_buf[1]    = (uint32_t *)(vtcm->hmx_a2.act_crot[1] + 64u * 1024u);
            p->sc_w_eff[0]    = (float    *)(vtcm->hmx_a2.act_crot[1] + 128u * 1024u);
            p->sc_w_eff[1]    = (float    *)(vtcm->hmx_a2.act_crot[1] + 160u * 1024u);
            p->sc_w_eff[2]    = (float    *)(vtcm->hmx_a2.act_crot[1] + 192u * 1024u);
            p->out_crot[0]    = vtcm->hmx_a2.out_crot[0];
            p->out_crot[1]    = vtcm->hmx_a2.epilogue_f32;
            p->tbytes         = tbytes_eff;
            p->pair_bytes     = pbytes_eff;
            p->wgt_pair_bytes = 32u * 4096u;
            p->bias_pair_u32  = 32u * 128u;
            p->sc_pair_f32    = 32u * 64u;
            p->out_m_stride_b = 32u * 4096u;
            p->out_pair_bytes = 32u * 4096u;
            p->k_cols         = 2048u;
            p->k0             = 0u;
            p->ng_tile        = 32u;
            p->k_chunk        = 64u;
            p->n_chunks_tile  = 32u;
            p->grp_chunk      = 8u;
            p->n_pairs        = n_pairs;
            p->chunk_pairs    = use_udma ? chunk_pairs : n_pairs;
            p->n_chunks       = use_udma ? ((n_pairs + chunk_pairs - 1u) / chunk_pairs) : 1u;
            p->super_pairs    = 4u;
            p->n_m            = 1u;
            p->mb[0]          = n_rows;
            p->qtype          = can_split_hi2 ? Q4_QT_HVX_W2_G64 : Q4_QT_HVX_W6_G64;
            p->use_udma       = use_udma;
            p->src_in_vtcm    = use_udma;
            p->use_nop        = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
            p->inv_sh         = inv_sh;
            p->hmx_err        = Q4_OK;
            p->hmx_args[0].p     = p;
            p->hmx_args[0].hslot = 0u;
            p->hmx_args[1].p     = p;
            p->hmx_args[1].hslot = 1u;
            q4_submk_barrier_init(&p->bar);

            hj.V         = V_scan;
            hj.n_rows    = n_rows;
            hj.w_cap     = w_cap;
            hj.is_hi2_2d = can_split_hi2;
            hj.w_heaps   = w_heaps;

            const uint64_t hmx_c0 = q4_read_pcycles();
            if (nw > 1u) {
                q4_pool_dispatch(ctx->sess, q4_w6_hmx_topk_worker, &hj);
            } else {
                q4_w6_hmx_topk_worker(&hj, 0u, 1u);
            }
            if (use_udma) (void)q4_dma_wait_all(dma);
            ctx->hmx_pcycles_acc += q4_read_pcycles() - hmx_c0;
            if (p->hmx_err == Q4_OK) {
                ran_hmx = 1;
                hmx_rows_covered = n_pairs << 6;
            }
        }
    }

    q4_w6_argmax_job_t sj;
    const int8_t  *xq_g64   = NULL;
    const float   *xd_g64   = NULL;
    const int32_t *xsum_g64 = NULL;

    if (!ran_hmx) {
        memset(&sj, 0, sizeof(sj));
        sj.ctx               = ctx;
        sj.V                 = V_scan;
        sj.n_rows            = n_rows;
        sj.w_cap             = w_cap;
        sj.grammar_mask      = ctx->active_grammar_mask;
        sj.grammar_pos0_only = ctx->active_grammar_mask_pos0_only;
        sj.w_heaps           = w_heaps;
        sj.inv_sh = inv_sh;
        for (uint32_t w = 0u; w < Q4_DSP_MAX_WORKERS; w++) {
            for (uint32_t t = 0u; t < 8u; t++) {
                sj.w_res[w].v[t]  = -HUGE_VALF;
                sj.w_res[w].id[t] = 0xFFFFFFFFu;
            }
        }
        q4_prepare_act_t32_g64(ctx, W, x_final, n_rows, step_flags, &xq_g64, &xd_g64, &xsum_g64, 0);
        const uint32_t tbytes_eff  = can_split_hi2 ? 18432u : 51200u;
        const uint32_t total_tiles = (V_scan + 31u) >> 5;
        const uint64_t total_bytes = (uint64_t)total_tiles * (uint64_t)tbytes_eff;

        sj.src_base    = W->data;
        sj.xq          = xq_g64;
        sj.xd          = xd_g64;
        sj.xsum        = xsum_g64;
        sj.total_tiles = total_tiles;
        sj.tbytes      = tbytes_eff;
        sj.use_udma    = 0;
        sj.is_hi2_2d   = can_split_hi2;
        sj.chunk_tiles = total_tiles;
        sj.n_chunks    = 1u;

        if (!ctx->dma_busy_moe && vtcm && dma && dma->udma_enabled &&
            vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1] &&
            total_tiles >= 2u && tbytes_eff <= vtcm->moe.expert_buf_bytes) {
            const uint32_t slot_cap = vtcm->moe.expert_buf_bytes;
            const uint32_t target   = q4_udma_pick_target_bytes(total_bytes, slot_cap);
            uint32_t chunk_tiles    = target / tbytes_eff;
            if (chunk_tiles == 0u) chunk_tiles = 1u;
            uint32_t max_tiles = slot_cap / tbytes_eff;
            if (chunk_tiles > max_tiles) chunk_tiles = max_tiles;
            if (chunk_tiles > (total_tiles >> 1)) chunk_tiles = total_tiles >> 1;
            if (chunk_tiles == 0u) chunk_tiles = 1u;
            const uint32_t c0_tiles = (chunk_tiles < total_tiles) ? chunk_tiles : total_tiles;
            uint32_t vs0 = 0u;
            int c0_ok = 0;
            if (can_split_hi2) {
                q4_vtcm_preload_drain(ctx);
                const uint64_t s0 = (uint64_t)(uintptr_t)(W->data + 32768u);
                c0_ok = (q4_dma_copy_async_2d_va64(dma, 0u, vtcm->moe.expert_buf[0],
                                                   s0, 18432u, c0_tiles, 51200u, 18432u, 1) == Q4_OK);
            } else {
                const uint32_t c0_bytes = c0_tiles * tbytes_eff;
                if (ctx->vtcm_preload.inflight &&
                    ctx->vtcm_preload.src_ptr == W->data &&
                    ctx->vtcm_preload.vslot_idx <= 1u &&
                    ctx->vtcm_preload.bytes == c0_bytes) {
                    vs0 = ctx->vtcm_preload.vslot_idx;
                    ctx->vtcm_preload.inflight = 0u;
                    c0_ok = 1;
                } else {
                    q4_vtcm_preload_drain(ctx);
                    c0_ok = (q4_dma_copy_async_1d(dma, 0u, vtcm->moe.expert_buf[0], W->data, c0_bytes, 1) == Q4_OK);
                }
            }
            if (c0_ok) {
                sj.dma         = dma;
                sj.vbuf[0]     = vtcm->moe.expert_buf[vs0];
                sj.vbuf[1]     = vtcm->moe.expert_buf[vs0 ^ 1u];
                sj.chunk_tiles = chunk_tiles;
                sj.n_chunks    = (total_tiles + chunk_tiles - 1u) / chunk_tiles;
                sj.use_udma    = 1;
            } else {
                sj.is_hi2_2d   = 0;
                sj.tbytes      = 51200u;
            }
        } else {
            sj.is_hi2_2d = 0;
            sj.tbytes    = 51200u;
        }
        q4_pool_dispatch(ctx->sess, q4_lm_head_argmax_fused_worker, &sj);
        if (sj.use_udma) (void)q4_dma_wait_all(sj.dma);
        hmx_rows_covered = V_scan;
    }

    const int did_split_hi2 = ran_hmx ? hj.is_hi2_2d : sj.is_hi2_2d;
    if (band_on && scatter_ids && n_scatter > 0u) {
        if (!xq_g64) {
            q4_prepare_act_t32_g64(ctx, W, x_final, n_rows, step_flags, &xq_g64, &xd_g64, &xsum_g64, 0);
        }
        q4_w6_frspec_scatter_job_t scj;
        memset(&scj, 0, sizeof(scj));
        scj.ctx           = ctx;
        scj.W             = W;
        scj.xq            = xq_g64;
        scj.xd            = xd_g64;
        scj.xsum          = xsum_g64;
        scj.scatter_ids   = scatter_ids;
        scj.n_scatter     = n_scatter;
        scj.band_lo_end   = band_lo_end;
        scj.band_hi_start = band_hi_start;
        scj.V             = V;
        scj.n_rows        = n_rows;
        scj.w_cap         = w_cap;
        scj.is_hi2        = did_split_hi2;
        scj.hi2_sc_bias   = ran_hmx ? W->scale_exp_bias : 0;
        scj.w_heaps       = w_heaps;
        scj.w_hsz         = ran_hmx ? hj.w_hsz : sj.w_hsz;
        scj.w_res         = ran_hmx ? hj.w_res : sj.w_res;
        if (nw > 1u && n_scatter >= 8u) {
            q4_pool_dispatch(ctx->sess, q4_w6_frspec_scatter_worker, &scj);
        } else {
            q4_w6_frspec_scatter_worker(&scj, 0u, 1u);
        }
    }
    if (did_split_hi2) {
        /* Merge per-worker top-w_cap -> global top-cand_cap + tail + all [band_hi_start..V),
         * then run 8T exact W6_G64 rerank! */
        uint32_t hsz_arr[8];
        uint32_t off_arr[8];
        uint32_t total_rr = 0u;
        const uint32_t lo_cap = cand_cap;
        const uint32_t (*whsz)[8] = ran_hmx ? hj.w_hsz : sj.w_hsz;
        for (uint32_t t = 0u; t < n_rows; ++t) {
            q4_cand_t *dst_h = merged_h + (size_t)t * top_m;
            uint32_t dsz = 0u;
            for (uint32_t w = 0u; w < nw_lim; ++w) {
                const q4_cand_t *src_h = w_heaps + ((size_t)w * n_rows + t) * w_cap;
                const uint32_t cnt = whsz[w][t];
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const float sc = src_h[i].score;
                    const uint32_t gid = src_h[i].id;
                    if (dsz == lo_cap && (sc < dst_h[0].score || (sc == dst_h[0].score && gid > dst_h[0].id))) {
                        continue;
                    }
                    minheap_push(dst_h, &dsz, lo_cap, sc, gid);
                }
            }
            /* Include any unaligned tail rows [hmx_rows_covered .. V_scan) directly without evicting lo_cap. */
            for (uint32_t gid = hmx_rows_covered; gid < V_scan; ++gid) {
                if (!q4_gmask_row_allow(ctx->active_grammar_mask, ctx->active_grammar_mask_pos0_only, t, gid)) {
                    continue;
                }
                dst_h[dsz].score = HUGE_VALF;
                dst_h[dsz].id    = gid;
                dsz++;
            }
            /* When draft vocab-band is active, always include every special chat row [band_hi_start .. V). */
            if (band_on) {
                for (uint32_t gid = band_hi_start; gid < V; ++gid) {
                    dst_h[dsz].score = HUGE_VALF;
                    dst_h[dsz].id    = gid;
                    dsz++;
                }
            }
            hsz_arr[t] = dsz;
            off_arr[t] = total_rr;
            total_rr  += dsz;
        }

        if (!xq_g64) {
            q4_prepare_act_t32_g64(ctx, W, x_final, n_rows, step_flags, &xq_g64, &xd_g64, &xsum_g64, 0);
        }

        q4_rr_t32_batch_job_t brj;
        memset(&brj, 0, sizeof(brj));
        brj.W_full      = W;
        brj.heaps       = merged_h;
        for (uint32_t t = 0u; t < n_rows; ++t) {
            brj.hsz[t] = hsz_arr[t];
            brj.off[t] = off_arr[t];
        }
        brj.n_rows      = n_rows;
        brj.top_m       = top_m;
        brj.total_tasks = total_rr;
        brj.xq_all      = xq_g64;
        brj.xd_all      = xd_g64;
        brj.xs_all      = xsum_g64;
        brj.vtcm        = vtcm;
        brj.worker_dq   = ctx->worker_dq;
        brj.logits_out  = NULL;
        brj.V           = V;
        brj.vals_out    = rr_vals;
        q4_rr_t32_batch_run(ctx, &brj);

        for (uint32_t t = 0u; t < n_rows; ++t) {
            const q4_cand_t *hr = merged_h + (size_t)t * top_m;
            const float     *vr = rr_vals  + (size_t)t * top_m;
            const uint32_t   hc = hsz_arr[t];
            float    best_v  = -HUGE_VALF;
            uint32_t best_id = 0xFFFFFFFFu;
            for (uint32_t i = 0u; i < hc; ++i) {
                const float    val = vr[i];
                const uint32_t gid = hr[i].id;
                if (!isnan(val) && (val > best_v || (val == best_v && gid < best_id))) {
                    best_v  = val;
                    best_id = gid;
                }
            }
            if (best_id == 0xFFFFFFFFu) { best_id = 0u; best_v = 0.0f; }
            if (argmax_out) argmax_out[t] = best_id;
            if (argmax_val_out) argmax_val_out[t] = best_v;
            if (want_t16) {
                q4_cand_t *mh = merged_h + (size_t)t * top_m;
                for (uint32_t i = 0u; i < hc; ++i) mh[i].score = vr[i];
                q4_w6_sort_top16_emit(mh, hc,
                                      top16_ids_out  + (size_t)t * 16u,
                                      top16_vals_out + (size_t)t * 16u);
            }
        }
        if (scratch_owned) free(scratch_raw);
        return Q4_OK;
    }

    /* Full exact W6_G64 path (either HMX or HVX) — include any tail [hmx_rows_covered..V_scan)
     * and, when banded, all special rows [band_hi_start..V). */
    const q4_w6_am_slot_t *wres = ran_hmx ? hj.w_res : sj.w_res;
    const uint32_t (*whsz)[8]   = ran_hmx ? hj.w_hsz : sj.w_hsz;
    if ((ran_hmx && hmx_rows_covered < V_scan) || band_on) {
        if (!xq_g64) {
            q4_prepare_act_t32_g64(ctx, W, x_final, n_rows, step_flags, &xq_g64, &xd_g64, &xsum_g64, 0);
        }
        uint8_t *vscr = (vtcm && vtcm->pinned_scratch && vtcm->pinned_stride >= 2048u)
                      ? vtcm->pinned_scratch : (uint8_t *)ctx->worker_dq;
        q4_w6_am_slot_t *wres0 = ran_hmx ? &hj.w_res[0] : &sj.w_res[0];
        uint32_t        *whsz0 = ran_hmx ? hj.w_hsz[0]  : sj.w_hsz[0];
        const uint32_t seg_lo[2] = { (ran_hmx && hmx_rows_covered < V_scan) ? hmx_rows_covered : V_scan,
                                     band_on ? band_hi_start : V };
        const uint32_t seg_hi[2] = { V_scan, V };
        for (uint32_t si = 0u; si < 2u; ++si) {
            for (uint32_t gid = seg_lo[si]; gid < seg_hi[si]; ++gid) {
                float vals[8];
                q4_dot_tile32_row_batch_hvx(W->qtype, W->scale_exp_bias, W->data, gid, 2048u,
                                            0u, 2048u, xq_g64, xd_g64, xsum_g64, n_rows, vscr, vals);
                for (uint32_t t = 0u; t < n_rows; ++t) {
                    if (!q4_gmask_row_allow(ctx->active_grammar_mask, ctx->active_grammar_mask_pos0_only, t, gid)) {
                        continue;
                    }
                    const float val = vals[t];
                    if (isnan(val)) continue;
                    if (w_cap == 0u) {
                        if (val > wres0->v[t] || (val == wres0->v[t] && gid < wres0->id[t])) {
                            wres0->v[t]  = val;
                            wres0->id[t] = gid;
                        }
                    } else {
                        q4_cand_t *lh = w_heaps + (size_t)t * w_cap;
                        uint32_t hsz0 = whsz0[t];
                        minheap_push(lh, &hsz0, w_cap, val, gid);
                        whsz0[t] = hsz0;
                    }
                }
            }
        }
    }

    for (uint32_t t = 0u; t < n_rows; ++t) {
        if (w_cap == 0u) {
            float    best_v  = -HUGE_VALF;
            uint32_t best_id = 0xFFFFFFFFu;
            for (uint32_t w = 0u; w < nw_lim; ++w) {
                const float    v  = wres[w].v[t];
                const uint32_t id = wres[w].id[t];
                if (id != 0xFFFFFFFFu && !isnan(v) &&
                    (v > best_v || (v == best_v && id < best_id))) {
                    best_v  = v;
                    best_id = id;
                }
            }
            if (best_id == 0xFFFFFFFFu) { best_id = 0u; best_v = 0.0f; }
            if (argmax_out) argmax_out[t] = best_id;
            if (argmax_val_out) argmax_val_out[t] = best_v;
        } else {
            q4_cand_t *dst_h = merged_h + (size_t)t * top_m;
            uint32_t dsz = 0u;
            for (uint32_t w = 0u; w < nw_lim; ++w) {
                const q4_cand_t *src_h = w_heaps + ((size_t)w * n_rows + t) * w_cap;
                const uint32_t cnt = whsz[w][t];
                for (uint32_t i = 0u; i < cnt; ++i) {
                    minheap_push(dst_h, &dsz, top_m, src_h[i].score, src_h[i].id);
                }
            }
            uint32_t t16i_loc[16];
            float    t16v_loc[16];
            uint32_t *pi = want_t16 ? (top16_ids_out  + (size_t)t * 16u) : t16i_loc;
            float    *pv = want_t16 ? (top16_vals_out + (size_t)t * 16u) : t16v_loc;
            q4_w6_sort_top16_emit(dst_h, dsz, pi, pv);
            if (argmax_out) argmax_out[t] = (dsz > 0u) ? pi[0] : 0u;
            if (argmax_val_out) argmax_val_out[t] = (dsz > 0u) ? pv[0] : 0.0f;
        }
    }
    if (scratch_owned) free(scratch_raw);
    return Q4_OK;
#else
    (void)cand_cap_override;
    q4_w6_argmax_job_t sj;
    memset(&sj, 0, sizeof(sj));
    sj.ctx    = ctx;
    sj.V      = V;
    sj.n_rows = n_rows;
    sj.inv_sh = inv_sh;
    sj.w_cap  = want_t16 ? 16u : 0u;
    q4_cand_t *w_heaps = NULL;
    if (want_t16) {
        w_heaps = (q4_cand_t *)calloc((size_t)nw_lim * n_rows * 16u, sizeof(q4_cand_t));
        if (!w_heaps) return Q4_ERR_INTERNAL;
        sj.w_heaps = w_heaps;
    }
    for (uint32_t w = 0u; w < Q4_DSP_MAX_WORKERS; w++) {
        for (uint32_t t = 0u; t < 8u; t++) {
            sj.w_res[w].v[t]  = -HUGE_VALF;
            sj.w_res[w].id[t] = 0xFFFFFFFFu;
        }
    }
    float *x_rot_alloc = NULL;
    const float *x_use = x_final;
    if (W->fwht_block_size > 0u) {
        x_rot_alloc = (float *)malloc((size_t)n_rows * 2048u * sizeof(float));
        if (!x_rot_alloc) { free(w_heaps); return Q4_ERR_INTERNAL; }
        memcpy(x_rot_alloc, x_final, (size_t)n_rows * 2048u * sizeof(float));
        for (uint32_t t = 0u; t < n_rows; t++) {
            q4_fwht_apply_ref(x_rot_alloc + (size_t)t * 2048u, 2048u,
                              W->fwht_block_size, W->flags, W->fwht_seed);
        }
        x_use = x_rot_alloc;
    }
    sj.W                 = W;
    sj.x_rot             = x_use;
    sj.grammar_mask      = ctx->active_grammar_mask;
    sj.grammar_pos0_only = ctx->active_grammar_mask_pos0_only;
    sj.band_lo_end       = band_on ? band_lo_end   : 0u;
    sj.band_hi_start = band_on ? band_hi_start : 0u;
    sj.scatter_ids   = (band_on && scatter_ids && n_scatter > 0u) ? scatter_ids : NULL;
    sj.n_scatter     = (band_on && scatter_ids && n_scatter > 0u) ? n_scatter   : 0u;
    q4_pool_dispatch(ctx->sess, q4_lm_head_argmax_host_worker, &sj);
    free(x_rot_alloc);

    for (uint32_t t = 0u; t < n_rows; t++) {
        float    best_v  = -HUGE_VALF;
        uint32_t best_id = 0xFFFFFFFFu;
        for (uint32_t w = 0u; w < nw_lim; w++) {
            const float    v  = sj.w_res[w].v[t];
            const uint32_t id = sj.w_res[w].id[t];
            if (id != 0xFFFFFFFFu && !isnan(v) &&
                (v > best_v || (v == best_v && id < best_id))) {
                best_v  = v;
                best_id = id;
            }
        }
        if (best_id == 0xFFFFFFFFu) { best_id = 0u; best_v = 0.0f; }
        if (argmax_out) argmax_out[t] = best_id;
        if (argmax_val_out) argmax_val_out[t] = best_v;
        if (want_t16) {
            q4_cand_t merged[16];
            uint32_t msz = 0u;
            for (uint32_t w = 0u; w < nw_lim; w++) {
                const q4_cand_t *src_h = w_heaps + ((size_t)w * n_rows + t) * 16u;
                const uint32_t cnt = sj.w_hsz[w][t];
                for (uint32_t i = 0u; i < cnt; ++i) {
                    minheap_push(merged, &msz, 16u, src_h[i].score, src_h[i].id);
                }
            }
            q4_w6_sort_top16_emit(merged, msz,
                                  top16_ids_out  + (size_t)t * 16u,
                                  top16_vals_out + (size_t)t * 16u);
        }
    }
    free(w_heaps);
    return Q4_OK;
#endif
}

int q4_linear_t32_w6_topk_f32_ex2(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                  const float *x_final, uint32_t n_rows, uint32_t step_flags,
                                  uint32_t *argmax_out, float *argmax_val_out,
                                  uint32_t *top16_ids_out, float *top16_vals_out,
                                  uint32_t band_lo_end, uint32_t band_hi_start,
                                  uint32_t cand_cap_override) {
    return q4_linear_t32_w6_topk_f32_frspec(ctx, W, x_final, n_rows, step_flags,
                                            argmax_out, argmax_val_out,
                                            top16_ids_out, top16_vals_out,
                                            band_lo_end, band_hi_start, NULL, 0u,
                                            cand_cap_override);
}

int q4_linear_t32_w6_topk_f32_ex(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                 const float *x_final, uint32_t n_rows, uint32_t step_flags,
                                 uint32_t *argmax_out, float *argmax_val_out,
                                 uint32_t *top16_ids_out, float *top16_vals_out,
                                 uint32_t band_lo_end, uint32_t band_hi_start) {
    return q4_linear_t32_w6_topk_f32_ex2(ctx, W, x_final, n_rows, step_flags,
                                         argmax_out, argmax_val_out,
                                         top16_ids_out, top16_vals_out,
                                         band_lo_end, band_hi_start, 0u);
}

int q4_linear_t32_w6_topk_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                              const float *x_final, uint32_t n_rows, uint32_t step_flags,
                              uint32_t *argmax_out, float *argmax_val_out,
                              uint32_t *top16_ids_out, float *top16_vals_out) {
    return q4_linear_t32_w6_topk_f32_ex(ctx, W, x_final, n_rows, step_flags,
                                        argmax_out, argmax_val_out,
                                        top16_ids_out, top16_vals_out, 0u, 0u);
}

int q4_linear_t32_w6_argmax_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                const float *x_final, uint32_t n_rows, uint32_t step_flags,
                                uint32_t *argmax_out, float *argmax_val_out) {
    return q4_linear_t32_w6_topk_f32_ex(ctx, W, x_final, n_rows, step_flags,
                                        argmax_out, argmax_val_out, NULL, NULL, 0u, 0u);
}
