/* SPDX-License-Identifier: Apache-2.0 */
/*
 * q4_engram_async.c - Zero-Contention CPU<->NPU Async Overlap Engine
 *
 * Implements:
 *   - Pure ARMv8.0 base NEON flat & 4K super-page dequantizers (0-ULP non-FTZ
 *     IEEE-754 exact, PER_TU_ARM64_BASE_C_ISA_LEAKS=0)
 *   - Batched `preadv()` contiguous & small-gap 4 KiB page coalescing
 *   - Lock-free ABA-free bounded async Engram PLE lookahead worker pool
 *   - Lock-free bounded SPSC async post-decode streaming detokenizer + lookahead pipe
 */
#define _GNU_SOURCE
#include "q4_engram_async.h"
#include "q4_engram_hotpin.h"
#include "q4_runtime.h"
#include "thermal_guard.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__aarch64__) && !defined(Q4_NO_ASM)
#include <arm_neon.h>
#define Q4_EA_HAVE_NEON 1
#else
#define Q4_EA_HAVE_NEON 0
#endif

/* =========================================================================
 * 1. Exact Non-FTZ IEEE-754 FP16 -> FP32 & CRC32 Helpers
 * ========================================================================= */

static const int8_t kEaIQ4NLValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

float q4_engram_fp16_to_fp32_exact(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (mant << 13);
    } else if (exp5 == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            const uint32_t two_m24_bits = 0x33800000u; /* 2^-24 exact */
            float two_m24;
            memcpy(&two_m24, &two_m24_bits, sizeof(two_m24));
            float mag = (float)mant * two_m24;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float ea_fp8_e4m3_to_fp32(uint8_t b) {
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    float v;
    if (e == 0u) {
        v = ldexpf((float)m, -9);
    } else if (e == 15u && m == 7u) {
        v = 0.0f;
    } else {
        v = ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
    }
    return s ? -v : v;
}

static inline uint16_t ea_rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t ea_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint32_t       g_ea_crc32_tab[256];
static pthread_once_t g_ea_crc32_once = PTHREAD_ONCE_INIT;

static void ea_crc32_init(void) {
    for (uint32_t i = 0u; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        g_ea_crc32_tab[i] = c;
    }
}

static uint32_t ea_crc32(const void *data, size_t len) {
    pthread_once(&g_ea_crc32_once, ea_crc32_init);
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        c = g_ea_crc32_tab[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

static inline uint64_t ea_hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint64_t ea_prefix_hint(int32_t t_m2, int32_t t_m1, int32_t t0) {
    uint64_t h = ea_hash_u64((uint64_t)(uint32_t)t0 ^ 0x9E3779B97F4A7C15ULL);
    h = ea_hash_u64(h ^ ((uint64_t)(uint32_t)t_m1 * 0xBF58476D1CE4E5B9ULL));
    h = ea_hash_u64(h ^ ((uint64_t)(uint32_t)t_m2 * 0x94D049BB133111EBULL));
    return h ? h : 1ULL;
}

/* =========================================================================
 * 2. Pure ARMv8.0 Base NEON Flat & 4K Super-Page Dequantizers (0-ULP Exact)
 * ========================================================================= */

#if Q4_EA_HAVE_NEON
static inline void ea_neon_store_s8x16_scaled(int8x16_t v, float32x4_t vscale, float *dst) {
    int16x8_t lo16 = vmovl_s8(vget_low_s8(v));
    int16x8_t hi16 = vmovl_high_s8(v);
    float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vscale);
    float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo16)), vscale);
    float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vscale);
    float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi16)), vscale);
    vst1q_f32(dst,      f0);
    vst1q_f32(dst + 4,  f1);
    vst1q_f32(dst + 8,  f2);
    vst1q_f32(dst + 12, f3);
}
#endif

void q4_engram_dequant_p4k_i8_neon(const int8_t *q128, uint16_t scale_f16, float *dst_f32) {
    if (!q128 || !dst_f32) return;
    const float scale = q4_engram_fp16_to_fp32_exact(scale_f16);
#if Q4_EA_HAVE_NEON
    const float32x4_t vscale = vdupq_n_f32(scale);
    for (uint32_t i = 0u; i < Q4_ENGRAM_P4K_ROW_DIM; i += 32u) {
        int8x16_t v0 = vld1q_s8(q128 + i);
        int8x16_t v1 = vld1q_s8(q128 + i + 16u);
        ea_neon_store_s8x16_scaled(v0, vscale, dst_f32 + i);
        ea_neon_store_s8x16_scaled(v1, vscale, dst_f32 + i + 16u);
    }
#else
    for (uint32_t i = 0u; i < Q4_ENGRAM_P4K_ROW_DIM; i++) {
        dst_f32[i] = (float)q128[i] * scale;
    }
#endif
}

void q4_engram_dequant_p4k_q4_sym_neon(const uint8_t *q64, uint16_t scale_f16, float *dst_f32) {
    if (!q64 || !dst_f32) return;
    const float scale = q4_engram_fp16_to_fp32_exact(scale_f16);
#if Q4_EA_HAVE_NEON
    const float32x4_t vscale = vdupq_n_f32(scale);
    const uint8x16_t  vmask  = vdupq_n_u8(0x0Fu);
    const int8x16_t   vbias  = vdupq_n_s8(15);
    for (uint32_t j = 0u; j < Q4_ENGRAM_P4K_Q4_ROW_BYTES; j += 16u) {
        uint8x16_t raw = vld1q_u8(q64 + j);
        uint8x16_t lo  = vandq_u8(raw, vmask);
        uint8x16_t hi  = vshrq_n_u8(raw, 4);
        /* Interleave [lo0, hi0, lo1, hi1, ...] matching dst[2*j] = lo, dst[2*j+1] = hi */
        uint8x16_t p0  = vzip1q_u8(lo, hi);
        uint8x16_t p1  = vzip2q_u8(lo, hi);
        /* 2 * nibble - 15 in [-15..+15] fits exactly in signed int8 with zero overflow */
        int8x16_t s0   = vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(p0, 1)), vbias);
        int8x16_t s1   = vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(p1, 1)), vbias);
        ea_neon_store_s8x16_scaled(s0, vscale, dst_f32 + (2u * j));
        ea_neon_store_s8x16_scaled(s1, vscale, dst_f32 + (2u * j + 16u));
    }
#else
    for (uint32_t j = 0u; j < Q4_ENGRAM_P4K_Q4_ROW_BYTES; j++) {
        const uint8_t b = q64[j];
        const int lo = (int)(b & 0x0Fu);
        const int hi = (int)((b >> 4) & 0x0Fu);
        dst_f32[2u * j]      = (float)(2 * lo - 15) * scale;
        dst_f32[2u * j + 1u] = (float)(2 * hi - 15) * scale;
    }
#endif
}

void q4_engram_dequant_p4k_q4_lloyd_neon(const uint8_t *q64, uint16_t scale_f16,
                                         const float lut16[16], float *dst_f32) {
    if (!q64 || !lut16 || !dst_f32) return;
    const float scale = q4_engram_fp16_to_fp32_exact(scale_f16);
#if Q4_EA_HAVE_NEON
    const float32x4_t vscale = vdupq_n_f32(scale);
    float32x4_t l0 = vmulq_f32(vld1q_f32(lut16 + 0u),  vscale);
    float32x4_t l1 = vmulq_f32(vld1q_f32(lut16 + 4u),  vscale);
    float32x4_t l2 = vmulq_f32(vld1q_f32(lut16 + 8u),  vscale);
    float32x4_t l3 = vmulq_f32(vld1q_f32(lut16 + 12u), vscale);
    uint8x16x4_t table;
    table.val[0] = vreinterpretq_u8_f32(l0);
    table.val[1] = vreinterpretq_u8_f32(l1);
    table.val[2] = vreinterpretq_u8_f32(l2);
    table.val[3] = vreinterpretq_u8_f32(l3);

    static const uint8_t kRep0[16] = { 0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3 };
    static const uint8_t kRep1[16] = { 4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7 };
    static const uint8_t kRep2[16] = { 8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11 };
    static const uint8_t kRep3[16] = { 12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15 };
    static const uint8_t kLane[16] = { 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3 };

    const uint8x16_t vmask = vdupq_n_u8(0x0Fu);
    const uint8x16_t vr0   = vld1q_u8(kRep0);
    const uint8x16_t vr1   = vld1q_u8(kRep1);
    const uint8x16_t vr2   = vld1q_u8(kRep2);
    const uint8x16_t vr3   = vld1q_u8(kRep3);
    const uint8x16_t vlane = vld1q_u8(kLane);

    for (uint32_t j = 0u; j < Q4_ENGRAM_P4K_Q4_ROW_BYTES; j += 16u) {
        uint8x16_t raw = vld1q_u8(q64 + j);
        uint8x16_t lo  = vshlq_n_u8(vandq_u8(raw, vmask), 2);
        uint8x16_t hi  = vshlq_n_u8(vshrq_n_u8(raw, 4), 2);
        uint8x16_t p0  = vzip1q_u8(lo, hi);
        uint8x16_t p1  = vzip2q_u8(lo, hi);

        float *out = dst_f32 + (2u * j);
        vst1q_f32(out + 0u,  vreinterpretq_f32_u8(vqtbl4q_u8(table, vorrq_u8(vqtbl1q_u8(p0, vr0), vlane))));
        vst1q_f32(out + 4u,  vreinterpretq_f32_u8(vqtbl4q_u8(table, vorrq_u8(vqtbl1q_u8(p0, vr1), vlane))));
        vst1q_f32(out + 8u,  vreinterpretq_f32_u8(vqtbl4q_u8(table, vorrq_u8(vqtbl1q_u8(p0, vr2), vlane))));
        vst1q_f32(out + 12u, vreinterpretq_f32_u8(vqtbl4q_u8(table, vorrq_u8(vqtbl1q_u8(p0, vr3), vlane))));

        vst1q_f32(out + 16u, vreinterpretq_f32_u8(vqtbl4q_u8(table, vorrq_u8(vqtbl1q_u8(p1, vr0), vlane))));
        vst1q_f32(out + 20u, vreinterpretq_f32_u8(vqtbl4q_u8(table, vorrq_u8(vqtbl1q_u8(p1, vr1), vlane))));
        vst1q_f32(out + 24u, vreinterpretq_f32_u8(vqtbl4q_u8(table, vorrq_u8(vqtbl1q_u8(p1, vr2), vlane))));
        vst1q_f32(out + 28u, vreinterpretq_f32_u8(vqtbl4q_u8(table, vorrq_u8(vqtbl1q_u8(p1, vr3), vlane))));
    }
#else
    float scaled_lut[16];
    for (int k = 0; k < 16; k++) scaled_lut[k] = lut16[k] * scale;
    for (uint32_t j = 0u; j < Q4_ENGRAM_P4K_Q4_ROW_BYTES; j++) {
        const uint8_t b = q64[j];
        dst_f32[2u * j]      = scaled_lut[b & 0x0Fu];
        dst_f32[2u * j + 1u] = scaled_lut[(b >> 4) & 0x0Fu];
    }
#endif
}

void q4_engram_dequant_q8_0_neon(const uint8_t *src, uint32_t dim, float *dst_f32) {
    if (!src || !dst_f32 || dim == 0u) return;
    const uint32_t nb = dim / 32u;
    for (uint32_t b = 0u; b < nb; b++) {
        const uint8_t *blk = src + (size_t)b * 34u;
        const float d = q4_engram_fp16_to_fp32_exact(ea_rd_u16_le(blk));
        const int8_t *qs = (const int8_t *)(blk + 2u);
        float *out = dst_f32 + (size_t)b * 32u;
#if Q4_EA_HAVE_NEON
        const float32x4_t vd = vdupq_n_f32(d);
        ea_neon_store_s8x16_scaled(vld1q_s8(qs),       vd, out);
        ea_neon_store_s8x16_scaled(vld1q_s8(qs + 16u), vd, out + 16u);
#else
        for (int j = 0; j < 32; j++) out[j] = d * (float)qs[j];
#endif
    }
    const uint32_t done = nb * 32u;
    if (done < dim) {
        memset(dst_f32 + done, 0, (size_t)(dim - done) * sizeof(float));
    }
}

void q4_engram_dequant_q4_0_neon(const uint8_t *src, uint32_t dim, float *dst_f32) {
    if (!src || !dst_f32 || dim == 0u) return;
    const uint32_t nb = dim / 32u;
#if Q4_EA_HAVE_NEON
    const uint8x16_t vmask = vdupq_n_u8(0x0Fu);
    const int8x16_t  v8    = vdupq_n_s8(8);
#endif
    for (uint32_t b = 0u; b < nb; b++) {
        const uint8_t *blk = src + (size_t)b * 18u;
        const float d = q4_engram_fp16_to_fp32_exact(ea_rd_u16_le(blk));
        const uint8_t *qs = blk + 2u;
        float *out = dst_f32 + (size_t)b * 32u;
#if Q4_EA_HAVE_NEON
        const float32x4_t vd = vdupq_n_f32(d);
        uint8x16_t raw = vld1q_u8(qs);
        int8x16_t lo   = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, vmask)), v8);
        int8x16_t hi   = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
        ea_neon_store_s8x16_scaled(lo, vd, out);
        ea_neon_store_s8x16_scaled(hi, vd, out + 16u);
#else
        for (int j = 0; j < 16; j++) {
            out[j]      = d * (float)((int)(qs[j] & 0x0Fu) - 8);
            out[j + 16] = d * (float)((int)(qs[j] >> 4) - 8);
        }
#endif
    }
    const uint32_t done = nb * 32u;
    if (done < dim) {
        memset(dst_f32 + done, 0, (size_t)(dim - done) * sizeof(float));
    }
}

void q4_engram_dequant_hvx_q8_g64_neon(const uint8_t *src, uint32_t dim,
                                       float global_scale, float *dst_f32) {
    if (!src || !dst_f32 || dim == 0u) return;
    const float gs = (global_scale > 0.0f) ? global_scale : 1.0f;
    const uint32_t nb = dim / 64u;
    for (uint32_t b = 0u; b < nb; b++) {
        const uint8_t *blk = src + (size_t)b * 66u;
        const float d = q4_engram_fp16_to_fp32_exact(ea_rd_u16_le(blk)) * gs;
        const int8_t *qs = (const int8_t *)(blk + 2u);
        float *out = dst_f32 + (size_t)b * 64u;
#if Q4_EA_HAVE_NEON
        const float32x4_t vd = vdupq_n_f32(d);
        ea_neon_store_s8x16_scaled(vld1q_s8(qs),       vd, out);
        ea_neon_store_s8x16_scaled(vld1q_s8(qs + 16u), vd, out + 16u);
        ea_neon_store_s8x16_scaled(vld1q_s8(qs + 32u), vd, out + 32u);
        ea_neon_store_s8x16_scaled(vld1q_s8(qs + 48u), vd, out + 48u);
#else
        for (int j = 0; j < 64; j++) out[j] = d * (float)qs[j];
#endif
    }
    const uint32_t done = nb * 64u;
    if (done < dim) {
        memset(dst_f32 + done, 0, (size_t)(dim - done) * sizeof(float));
    }
}

/* Fail-closed row geometry & source byte requirement validation for all supported Engram qtypes. */
static size_t ea_qtype_min_row_bytes(uint32_t qtype, uint32_t dim, bool *out_valid) {
    *out_valid = false;
    if (dim == 0u) return 0u;
    switch (qtype) {
        case Q4_QT_ENGRAM_P4K_I8:
            if (dim != Q4_ENGRAM_P4K_ROW_DIM) return 0u;
            *out_valid = true;
            return (size_t)Q4_ENGRAM_P4K_ROW_DIM;
        case Q4_QT_ENGRAM_P4K_Q4_SYM:
        case Q4_QT_ENGRAM_P4K_Q4_LLOYD:
            if (dim != Q4_ENGRAM_P4K_ROW_DIM) return 0u;
            *out_valid = true;
            return (size_t)Q4_ENGRAM_P4K_Q4_ROW_BYTES;
        case Q4_QT_BF16:
        case Q4_QT_F16:
            *out_valid = true;
            return (size_t)dim * 2u;
        case Q4_QT_F32:
            *out_valid = true;
            return (size_t)dim * 4u;
        case Q4_QT_Q8_0:
            if ((dim % 32u) != 0u) return 0u;
            *out_valid = true;
            return (size_t)(dim / 32u) * 34u;
        case Q4_QT_Q4_0:
        case Q4_QT_IQ4_NL:
            if ((dim % 32u) != 0u) return 0u;
            *out_valid = true;
            return (size_t)(dim / 32u) * 18u;
        case Q4_QT_HVX_Q8_G64:
            if ((dim % 64u) != 0u) return 0u;
            *out_valid = true;
            return (size_t)(dim / 64u) * 66u;
        case Q4_QT_HVX_FP8_E4M3:
            *out_valid = true;
            return (size_t)dim;
        default:
            return 0u;
    }
}

static void ea_dequant_one_row(const uint8_t *src, uint32_t row_bytes, uint16_t scale_f16,
                               uint32_t qtype, uint32_t dim,
                               float global_scale, const float *lut16,
                               float *dst) {
    bool valid = false;
    const size_t min_rb = ea_qtype_min_row_bytes(qtype, dim, &valid);
    if (!valid || (size_t)row_bytes < min_rb) {
        memset(dst, 0, (size_t)dim * sizeof(float));
        return;
    }
    switch (qtype) {
        case Q4_QT_ENGRAM_P4K_I8:
            q4_engram_dequant_p4k_i8_neon((const int8_t *)src, scale_f16, dst);
            break;
        case Q4_QT_ENGRAM_P4K_Q4_LLOYD:
            if (lut16) {
                q4_engram_dequant_p4k_q4_lloyd_neon(src, scale_f16, lut16, dst);
            } else {
                memset(dst, 0, (size_t)dim * sizeof(float));
            }
            break;
        case Q4_QT_ENGRAM_P4K_Q4_SYM:
            q4_engram_dequant_p4k_q4_sym_neon(src, scale_f16, dst);
            break;
        case Q4_QT_BF16:
            q4_bf16_to_fp32((const uint16_t *)src, dst, dim);
            break;
        case Q4_QT_F16: {
            const uint16_t *h = (const uint16_t *)src;
            for (uint32_t i = 0u; i < dim; i++) dst[i] = q4_engram_fp16_to_fp32_exact(h[i]);
            break;
        }
        case Q4_QT_F32:
            memcpy(dst, src, (size_t)dim * sizeof(float));
            break;
        case Q4_QT_Q8_0:
            q4_engram_dequant_q8_0_neon(src, dim, dst);
            break;
        case Q4_QT_Q4_0:
            q4_engram_dequant_q4_0_neon(src, dim, dst);
            break;
        case Q4_QT_IQ4_NL: {
            uint32_t nb = dim / 32u;
            for (uint32_t b = 0u; b < nb; b++) {
                const uint8_t *blk = src + (size_t)b * 18u;
                float d = q4_engram_fp16_to_fp32_exact(ea_rd_u16_le(blk));
                const uint8_t *qs = blk + 2u;
                float *out = dst + (size_t)b * 32u;
                for (int j = 0; j < 16; j++) {
                    out[j]      = d * (float)kEaIQ4NLValues[qs[j] & 0x0Fu];
                    out[j + 16] = d * (float)kEaIQ4NLValues[qs[j] >> 4];
                }
            }
            break;
        }
        case Q4_QT_HVX_Q8_G64:
            q4_engram_dequant_hvx_q8_g64_neon(src, dim, global_scale, dst);
            break;
        case Q4_QT_HVX_FP8_E4M3: {
            float gs = (global_scale > 0.0f) ? global_scale : 1.0f;
            for (uint32_t i = 0u; i < dim; i++) dst[i] = ea_fp8_e4m3_to_fp32(src[i]) * gs;
            break;
        }
        default:
            memset(dst, 0, (size_t)dim * sizeof(float));
            break;
    }
}

void q4_engram_dequant_flat_rows_neon(const uint8_t *src_rows,
                                      uint32_t row_stride_bytes,
                                      const uint16_t *scales_f16,
                                      size_t n_rows,
                                      uint32_t qtype,
                                      uint32_t dim,
                                      float global_scale,
                                      const float *lut16,
                                      float *dst_fp32) {
    if (!src_rows || !dst_fp32 || n_rows == 0u || dim == 0u || row_stride_bytes == 0u) return;
    if (n_rows > SIZE_MAX / (size_t)dim ||
        (n_rows * (size_t)dim) > SIZE_MAX / sizeof(float)) {
        return;
    }
    bool valid = false;
    const size_t min_rb = ea_qtype_min_row_bytes(qtype, dim, &valid);
    if (!valid || (size_t)row_stride_bytes < min_rb) {
        memset(dst_fp32, 0, n_rows * (size_t)dim * sizeof(float));
        return;
    }
    for (size_t r = 0u; r < n_rows; r++) {
        const uint8_t *row_p = src_rows + r * (size_t)row_stride_bytes;
        const uint16_t sc    = scales_f16 ? scales_f16[r] : 0u;
        ea_dequant_one_row(row_p, row_stride_bytes, sc, qtype, dim, global_scale, lut16,
                           dst_fp32 + r * (size_t)dim);
    }
}

/* =========================================================================
 * 3. Batched `preadv()` Contiguous & Small-Gap 4 KiB Page Coalescing
 * ========================================================================= */

static int ea_preadv_full(int fd, struct iovec *iov, int iovcnt,
                          uint64_t file_off, uint64_t *out_bytes) {
    size_t total = 0u;
    for (int k = 0; k < iovcnt; k++) total += iov[k].iov_len;
    size_t done = 0u;
    int cur = 0;
    while (done < total) {
        if (file_off > UINT64_MAX - (uint64_t)done) return Q4_ENGRAM_ASYNC_ERR_IO;
        ssize_t r = preadv(fd, iov + cur, iovcnt - cur, (off_t)(file_off + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return Q4_ENGRAM_ASYNC_ERR_IO;
        }
        if (r == 0) return Q4_ENGRAM_ASYNC_ERR_IO;
        done += (size_t)r;
        size_t rem = (size_t)r;
        while (cur < iovcnt && rem > 0u) {
            if (rem >= iov[cur].iov_len) {
                rem -= iov[cur].iov_len;
                cur++;
            } else {
                iov[cur].iov_base = (uint8_t *)iov[cur].iov_base + rem;
                iov[cur].iov_len -= rem;
                rem = 0u;
            }
        }
    }
    if (out_bytes) *out_bytes += (uint64_t)done;
    return Q4_ENGRAM_ASYNC_OK;
}

int q4_engram_preadv_pages(int fd,
                           bool o_direct,
                           uint64_t data_offset,
                           const uint64_t *sorted_pages,
                           size_t n_pages,
                           uint8_t *const *page_bufs,
                           uint8_t *gap_scratch,
                           size_t gap_scratch_bytes,
                           uint32_t max_gap_pages,
                           uint32_t max_span_pages,
                           q4_engram_preadv_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (fd < 0 || !sorted_pages || !page_bufs || n_pages == 0u) {
        return Q4_ENGRAM_ASYNC_ERR_INVALID;
    }
    if ((data_offset & (Q4_ENGRAM_PREADV_PAGE_BYTES - 1u)) != 0ULL) {
        return Q4_ENGRAM_ASYNC_ERR_INVALID;
    }

    if (max_span_pages < 1u) max_span_pages = 1u;
    if (max_span_pages > Q4_ENGRAM_PREADV_MAX_IOV) max_span_pages = Q4_ENGRAM_PREADV_MAX_IOV;

    const size_t gap_cap_pages = gap_scratch ? (gap_scratch_bytes / Q4_ENGRAM_PREADV_PAGE_BYTES) : 0u;
    if (gap_cap_pages == 0u) max_gap_pages = 0u;

    q4_engram_preadv_stats_t st;
    memset(&st, 0, sizeof(st));
    st.pages_requested = (uint64_t)n_pages;

    size_t i = 0u;
    while (i < n_pages) {
        struct iovec iov[Q4_ENGRAM_PREADV_MAX_IOV];
        int iovcnt = 0;
        const uint64_t start_pg = sorted_pages[i];
        if (!page_bufs[i] || start_pg > ((UINT64_MAX - data_offset) >> 12)) {
            return Q4_ENGRAM_ASYNC_ERR_INVALID;
        }
        uint64_t last_pg = start_pg;
        size_t gap_used_pages = 0u;
        size_t run_real_pages = 1u;

        iov[iovcnt].iov_base = page_bufs[i];
        iov[iovcnt].iov_len  = Q4_ENGRAM_PREADV_PAGE_BYTES;
        iovcnt++;
        i++;

        while (i < n_pages) {
            const uint64_t next_pg = sorted_pages[i];
            if (!page_bufs[i] || next_pg > ((UINT64_MAX - data_offset) >> 12)) {
                return Q4_ENGRAM_ASYNC_ERR_INVALID;
            }
            if (next_pg <= last_pg) break; /* Must be strictly ascending to coalesce */
            const uint64_t gap_p  = next_pg - last_pg - 1ULL;
            const uint64_t span_p = next_pg - start_pg + 1ULL;
            const int need_iov    = (gap_p > 0ULL) ? 2 : 1;
            if (gap_p > (uint64_t)max_gap_pages ||
                span_p > (uint64_t)max_span_pages ||
                gap_used_pages + (size_t)gap_p > gap_cap_pages ||
                iovcnt + need_iov > (int)Q4_ENGRAM_PREADV_MAX_IOV) {
                break;
            }
            if (gap_p > 0ULL) {
                iov[iovcnt].iov_base = gap_scratch + gap_used_pages * Q4_ENGRAM_PREADV_PAGE_BYTES;
                iov[iovcnt].iov_len  = (size_t)gap_p * Q4_ENGRAM_PREADV_PAGE_BYTES;
                iovcnt++;
                gap_used_pages += (size_t)gap_p;
            }
            iov[iovcnt].iov_base = page_bufs[i];
            iov[iovcnt].iov_len  = Q4_ENGRAM_PREADV_PAGE_BYTES;
            iovcnt++;
            last_pg = next_pg;
            run_real_pages++;
            i++;
        }

        const uint64_t run_off   = data_offset + (start_pg << 12);
        const uint64_t run_bytes = (last_pg - start_pg + 1ULL) << 12;
        uint64_t got_bytes = 0ULL;
        int rc = ea_preadv_full(fd, iov, iovcnt, run_off, &got_bytes);
        if (rc != Q4_ENGRAM_ASYNC_OK) {
            if (out_stats) *out_stats = st;
            return rc;
        }
#if defined(POSIX_FADV_DONTNEED)
        if (!o_direct) {
            (void)posix_fadvise(fd, (off_t)run_off, (off_t)run_bytes, POSIX_FADV_DONTNEED);
        }
#else
        (void)o_direct;
        (void)run_bytes;
#endif
        st.syscalls++;
        st.bytes_read += got_bytes;
        st.gap_pages_read += (uint64_t)gap_used_pages;
        if (run_real_pages > 1u) {
            st.pages_coalesced += (uint64_t)(run_real_pages - 1u);
        }
    }

    if (out_stats) *out_stats = st;
    return Q4_ENGRAM_ASYNC_OK;
}

/* =========================================================================
 * 4. Lock-Free Bounded Async Engram PLE Lookahead Worker
 * ========================================================================= */

/* 4-bit slot state packed in low bits of `_Atomic uint64_t ctrl = (ticket << 4) | state` */
enum {
    EA_STATE_FREE           = 0u,
    EA_STATE_FILLING        = 1u,
    EA_STATE_QUEUED         = 2u,
    EA_STATE_RUNNING        = 3u,
    EA_STATE_RUNNING_CANCEL = 4u,
    EA_STATE_READY          = 5u,
    EA_STATE_COLLECTING     = 6u
};

#define EA_CTRL_STATE_MASK  0xFULL
#define EA_CTRL_MAKE(t, s)  (((uint64_t)(t) << 4) | ((uint64_t)(s) & EA_CTRL_STATE_MASK))
#define EA_CTRL_TICKET(c)   ((uint64_t)(c) >> 4)
#define EA_CTRL_STATE(c)    ((uint32_t)((c) & EA_CTRL_STATE_MASK))

#define EA_DEDUP_HT_CAP     1024u
#define EA_DEDUP_HT_MASK    (EA_DEDUP_HT_CAP - 1u)
#define EA_MAX_ROWS_PER_JOB (Q4_ENGRAM_ASYNC_MAX_TOK * Q4_PLE_TOTAL_HEADS) /* 512 */
#define EA_WORKER_PAGE_POOL 32u   /* 128 KiB per worker (L2-resident!) */
#define EA_WORKER_GAP_PAGES 16u   /*  64 KiB gap scratch per worker */

typedef struct ea_miss_item {
    uint64_t page_idx;
    uint32_t slot_idx;
    uint32_t out_idx;
} ea_miss_item_t;

typedef struct ea_miss_group {
    uint64_t page_idx;
    uint32_t start;
    uint32_t count;
} ea_miss_group_t;

typedef struct ea_slot {
    _Alignas(64) _Atomic uint64_t ctrl;
    _Atomic uint64_t              prefix_hint; /* ea_prefix_hint(t_m2, t_m1, tokens[0]) */

    /* Input descriptor (written strictly in FILLING, read in RUNNING / COLLECTING) */
    int32_t  t_m2;
    int32_t  t_m1;
    uint32_t n_tok;
    int32_t  tokens[Q4_ENGRAM_ASYNC_MAX_TOK];
    uint64_t submit_ns;

    /* Pre-allocated output buffer [max_tok * Q4_PLE_TOTAL_HEADS * row_dim] */
    float   *out_fp32;
    size_t   out_cap_floats;

    /* Worker completion metadata (written strictly in RUNNING, read in COLLECTING) */
    int      err;
    uint64_t work_ns;
    uint64_t done_ns;
} ea_slot_t;

typedef struct ea_worker_scratch {
    uint8_t *page_pool;      /* 4K-aligned: EA_WORKER_PAGE_POOL * 4096 */
    uint8_t *gap_scratch;    /* 4K-aligned: EA_WORKER_GAP_PAGES * 4096 */
    uint8_t *flat_buf;       /* 4K-aligned: >= max(16 KiB, row_bytes + 8 KiB) for Q4E1 */
    size_t   flat_buf_bytes;
} ea_worker_scratch_t;

struct q4_engram_async {
    struct q4_engram_ctx *engram;
    q4_engram_io_desc_t   io;
    q4_engram_async_cfg_t cfg;

    ea_slot_t            *slots;
    uint32_t              n_slots;
    uint32_t              max_tok;
    uint32_t              floats_per_tok;

    _Alignas(64) _Atomic uint64_t next_ticket;
    _Alignas(64) _Atomic uint32_t queued_count;
    _Alignas(64) _Atomic uint32_t done_waiters;
    _Alignas(64) _Atomic uint32_t submit_cursor;
    _Alignas(64) _Atomic uint32_t stop_flag;

    pthread_mutex_t       work_mu;
    pthread_cond_t        work_cv;
    pthread_mutex_t       done_mu;
    pthread_cond_t        done_cv;

    uint32_t              num_workers;
    pthread_t             workers[Q4_ENGRAM_ASYNC_MAX_WORKERS];
    ea_worker_scratch_t   wscratch[Q4_ENGRAM_ASYNC_MAX_WORKERS];
    ea_worker_scratch_t   inline_scratch;
    pthread_mutex_t       inline_mu; /* Guards inline_scratch on rare caller work-steal */

    size_t                bounded_ram_bytes;

    /* Lock-free atomic telemetry counters */
    _Atomic uint64_t stat_submitted_jobs;
    _Atomic uint64_t stat_completed_jobs;
    _Atomic uint64_t stat_collected_jobs;
    _Atomic uint64_t stat_prefix_hits;
    _Atomic uint64_t stat_prefix_misses;
    _Atomic uint64_t stat_cancelled_jobs;
    _Atomic uint64_t stat_inline_stolen;
    _Atomic uint64_t stat_total_tokens;
    _Atomic uint64_t stat_total_rows;
    _Atomic uint64_t stat_rows_deduped;
    _Atomic uint64_t stat_cache_hits;
    _Atomic uint64_t stat_cache_misses;
    _Atomic uint64_t stat_preadv_syscalls;
    _Atomic uint64_t stat_pages_requested;
    _Atomic uint64_t stat_pages_coalesced;
    _Atomic uint64_t stat_gap_pages_read;
    _Atomic uint64_t stat_bytes_read;
    _Atomic uint64_t stat_total_work_ns;
    _Atomic uint64_t stat_total_collect_wait_ns;
    _Atomic uint64_t stat_overlap_hidden_ns;
};

static int ea_alloc_worker_scratch(ea_worker_scratch_t *ws, uint32_t row_bytes, size_t *out_bytes) {
    memset(ws, 0, sizeof(*ws));
    size_t palign = q4_page_align_bytes();
    if (palign < Q4_ENGRAM_PREADV_PAGE_BYTES) palign = Q4_ENGRAM_PREADV_PAGE_BYTES;

    const size_t pool_sz = (size_t)EA_WORKER_PAGE_POOL * Q4_ENGRAM_PREADV_PAGE_BYTES;
    const size_t gap_sz  = (size_t)EA_WORKER_GAP_PAGES * Q4_ENGRAM_PREADV_PAGE_BYTES;
    size_t flat_sz       = ((size_t)row_bytes + 8191u) & ~4095u;
    if (flat_sz < 16384u) flat_sz = 16384u;
    if (flat_sz < palign) flat_sz = palign;

    void *p1 = NULL, *p2 = NULL, *p3 = NULL;
    if (posix_memalign(&p1, palign, pool_sz) != 0 || !p1 ||
        posix_memalign(&p2, palign, gap_sz) != 0 || !p2 ||
        posix_memalign(&p3, palign, flat_sz) != 0 || !p3) {
        free(p1);
        free(p2);
        free(p3);
        return Q4_ENGRAM_ASYNC_ERR_NOMEM;
    }
    ws->page_pool      = (uint8_t *)p1;
    ws->gap_scratch    = (uint8_t *)p2;
    ws->flat_buf       = (uint8_t *)p3;
    ws->flat_buf_bytes = flat_sz;
    if (out_bytes) *out_bytes += pool_sz + gap_sz + flat_sz;
    return Q4_ENGRAM_ASYNC_OK;
}

static void ea_free_worker_scratch(ea_worker_scratch_t *ws) {
    if (!ws) return;
    free(ws->page_pool);
    free(ws->gap_scratch);
    free(ws->flat_buf);
    memset(ws, 0, sizeof(*ws));
}

static void ea_sort_miss_items(ea_miss_item_t *arr, size_t n) {
    /* Fast Shellsort (Ciura gaps) on <= 512 items: zero recursion, zero callbacks! */
    static const size_t kGaps[] = { 301u, 132u, 57u, 23u, 10u, 4u, 1u };
    for (size_t gi = 0u; gi < sizeof(kGaps) / sizeof(kGaps[0]); gi++) {
        size_t gap = kGaps[gi];
        if (gap >= n) continue;
        for (size_t i = gap; i < n; i++) {
            ea_miss_item_t key = arr[i];
            size_t j = i;
            while (j >= gap) {
                const ea_miss_item_t *prev = &arr[j - gap];
                if (prev->page_idx < key.page_idx ||
                    (prev->page_idx == key.page_idx && prev->slot_idx <= key.slot_idx)) {
                    break;
                }
                arr[j] = *prev;
                j -= gap;
            }
            arr[j] = key;
        }
    }
}

static inline bool ea_slot_is_cancelled(const ea_slot_t *s) {
    return EA_CTRL_STATE(atomic_load_explicit(&s->ctrl, memory_order_acquire)) == EA_STATE_RUNNING_CANCEL;
}

static int ea_pread_flat_row(int fd, bool o_direct, uint64_t byte_off, uint32_t byte_len,
                             uint8_t *buf, size_t buf_cap,
                             const uint8_t **out_slice, uint64_t *out_bytes) {
    if (byte_len == 0u || byte_off > UINT64_MAX - (uint64_t)byte_len ||
        byte_off > UINT64_MAX - 8191ULL) {
        return Q4_ENGRAM_ASYNC_ERR_IO;
    }
    const uint64_t a_off  = byte_off & ~4095ULL;
    const size_t   in_off = (size_t)(byte_off - a_off);
    const size_t   a_len  = (in_off + (size_t)byte_len + 4095u) & ~4095u;
    if (a_len > buf_cap) return Q4_ENGRAM_ASYNC_ERR_IO;

    ssize_t got = -1;
    for (;;) {
        got = pread(fd, buf, a_len, (off_t)a_off);
        if (got < 0 && errno == EINTR) continue;
        break;
    }
    if (got < 0 || (size_t)got < in_off + (size_t)byte_len) {
        return Q4_ENGRAM_ASYNC_ERR_IO;
    }
#if defined(POSIX_FADV_DONTNEED)
    if (!o_direct) {
        (void)posix_fadvise(fd, (off_t)a_off, (off_t)a_len, POSIX_FADV_DONTNEED);
    }
#else
    (void)o_direct;
#endif
    *out_slice = buf + in_off;
    if (out_bytes) *out_bytes += (uint64_t)got;
    return Q4_ENGRAM_ASYNC_OK;
}

static void ea_execute_slot(q4_engram_async_t *a, ea_slot_t *s, ea_worker_scratch_t *ws) {
    const uint64_t t_start = q4_now_ns();
    const uint32_t n_tok   = s->n_tok;
    const size_t   n_rows  = (size_t)n_tok * (size_t)Q4_PLE_TOTAL_HEADS;
    const uint32_t dim     = a->io.row_dim;
    const uint32_t rb      = a->io.row_bytes;

    uint64_t rids[EA_MAX_ROWS_PER_JOB];
    uint16_t dup_src[EA_MAX_ROWS_PER_JOB];
    uint16_t uniq_idx[EA_MAX_ROWS_PER_JOB];
    uint16_t dedup_ht[EA_DEDUP_HT_CAP];
    memset(dedup_ht, 0xFF, sizeof(dedup_ht));

    /* 1. Compute exact 64-bit Qwen4 PLE n-gram row IDs matching engram_ufs.c 1:1 */
    for (uint32_t i = 0u; i < n_tok; i++) {
        int32_t t0  = s->tokens[i];
        int32_t tm1 = (i >= 1u) ? s->tokens[i - 1u] : s->t_m1;
        int32_t tm2 = (i >= 2u) ? s->tokens[i - 2u] : ((i == 1u) ? s->t_m1 : s->t_m2);
        q4_engram_hash_token(a->engram, tm2, tm1, t0, rids + (size_t)i * Q4_PLE_TOTAL_HEADS);
    }

    /* 2. Normalize & deduplicate row IDs in O(n_rows) with zero heap allocations */
    size_t n_unique = 0u;
    const uint64_t max_r = a->io.n_rows_max;
    for (size_t i = 0u; i < n_rows; i++) {
        uint64_t r = rids[i];
        if (max_r > 0ULL && r >= max_r) {
            r %= max_r;
            rids[i] = r;
        }
        uint32_t p = (uint32_t)(ea_hash_u64(r) & EA_DEDUP_HT_MASK);
        uint16_t found = 0xFFFFu;
        while (dedup_ht[p] != 0xFFFFu) {
            if (rids[dedup_ht[p]] == r) {
                found = dedup_ht[p];
                break;
            }
            p = (p + 1u) & EA_DEDUP_HT_MASK;
        }
        if (found != 0xFFFFu) {
            dup_src[i] = found;
        } else {
            dedup_ht[p] = (uint16_t)i;
            dup_src[i]  = 0xFFFFu;
            uniq_idx[n_unique++] = (uint16_t)i;
        }
    }

    const size_t n_deduped = n_rows - n_unique;
    if (n_deduped > 0u) {
        atomic_fetch_add_explicit(&a->stat_rows_deduped, (uint64_t)n_deduped, memory_order_relaxed);
    }

    /* 3. Probe engram_ufs.c elastic 8-way PLE LRU cache first (0 UFS I/O on cache hits!) */
    ea_miss_item_t misses[EA_MAX_ROWS_PER_JOB];
    size_t n_misses = 0u;
    uint64_t local_hits = 0ULL;
    const bool can_probe = (a->cfg.use_engram_cache && rb > 0u && rb <= 512u);

    if (can_probe && a->io.is_q4e2 && rb <= Q4_ENGRAM_P4K_I8_ROW_BYTES) {
        /* Batched single-rdlock probe in 32-row stack chunks (4 KiB stack, 0 heap allocs!). */
        uint64_t rid_chunk[32u];
        uint8_t  raw_chunk[32u * Q4_ENGRAM_P4K_I8_ROW_BYTES];
        uint16_t sc_chunk[32u];
        uint8_t  hit_chunk[32u];

        for (size_t u_off = 0u; u_off < n_unique; u_off += 32u) {
            size_t cnt = n_unique - u_off;
            if (cnt > 32u) cnt = 32u;
            for (size_t k = 0u; k < cnt; k++) {
                rid_chunk[k] = rids[uniq_idx[u_off + k]];
            }
            (void)q4_engram_cache_probe_batch_raw(
                a->engram, rid_chunk, (uint32_t)cnt,
                raw_chunk, rb, sc_chunk, hit_chunk);
            for (size_t k = 0u; k < cnt; k++) {
                const size_t idx = (size_t)uniq_idx[u_off + k];
                const uint64_t r = rid_chunk[k];
                if (hit_chunk[k]) {
                    ea_dequant_one_row(raw_chunk + k * (size_t)rb, rb, sc_chunk[k],
                                       a->io.qtype, dim, a->io.global_scale,
                                       a->io.lut16,
                                       s->out_fp32 + idx * (size_t)dim);
                    local_hits++;
                } else {
                    if (a->io.rows_per_page > 0u) {
                        const uint64_t rpp = (uint64_t)a->io.rows_per_page;
                        const uint64_t pg  = r / rpp;
                        misses[n_misses].page_idx = pg;
                        misses[n_misses].slot_idx = (uint32_t)(r - pg * rpp);
                        misses[n_misses].out_idx  = (uint32_t)idx;
                    } else {
                        misses[n_misses].page_idx = r;
                        misses[n_misses].slot_idx = 0u;
                        misses[n_misses].out_idx  = (uint32_t)idx;
                    }
                    n_misses++;
                }
            }
        }
    } else {
        uint8_t raw_tmp[512];
        for (size_t u = 0u; u < n_unique; u++) {
            const size_t idx = (size_t)uniq_idx[u];
            const uint64_t r = rids[idx];
            uint16_t sc = 0u;
            if (can_probe && q4_engram_cache_probe_row(a->engram, r, raw_tmp, (uint32_t)sizeof(raw_tmp), &sc)) {
                ea_dequant_one_row(raw_tmp, rb, sc, a->io.qtype, dim, a->io.global_scale,
                                   a->io.is_q4e2 ? a->io.lut16 : NULL,
                                   s->out_fp32 + idx * (size_t)dim);
                local_hits++;
            } else {
                if (a->io.is_q4e2 && a->io.rows_per_page > 0u) {
                    const uint64_t rpp = (uint64_t)a->io.rows_per_page;
                    const uint64_t pg  = r / rpp;
                    misses[n_misses].page_idx = pg;
                    misses[n_misses].slot_idx = (uint32_t)(r - pg * rpp);
                    misses[n_misses].out_idx  = (uint32_t)idx;
                } else {
                    misses[n_misses].page_idx = r;
                    misses[n_misses].slot_idx = 0u;
                    misses[n_misses].out_idx  = (uint32_t)idx;
                }
                n_misses++;
            }
        }
    }

    if (local_hits > 0ULL) {
        atomic_fetch_add_explicit(&a->stat_cache_hits, local_hits, memory_order_relaxed);
    }
    if (n_misses > 0u) {
        atomic_fetch_add_explicit(&a->stat_cache_misses, (uint64_t)n_misses, memory_order_relaxed);
    }

    int err = Q4_ENGRAM_ASYNC_OK;

    /* 4. Execute misses: Q4E2 batched preadv() coalescing + NEON dequant OR Q4E1 flat read */
    if (n_misses > 0u && a->io.is_q4e2 && a->io.rows_per_page > 0u) {
        ea_sort_miss_items(misses, n_misses);

        ea_miss_group_t groups[EA_MAX_ROWS_PER_JOB];
        size_t n_groups = 0u;
        for (size_t m = 0u; m < n_misses; ) {
            const uint64_t pg = misses[m].page_idx;
            const size_t st = m;
            while (m < n_misses && misses[m].page_idx == pg) m++;
            groups[n_groups].page_idx = pg;
            groups[n_groups].start    = (uint32_t)st;
            groups[n_groups].count    = (uint32_t)(m - st);
            n_groups++;
        }

        /* Process unique 4 KiB pages in bounded L2-resident batches of EA_WORKER_PAGE_POOL (32) */
        size_t g_off = 0u;
        while (g_off < n_groups && !ea_slot_is_cancelled(s)) {
            size_t batch_n = n_groups - g_off;
            if (batch_n > EA_WORKER_PAGE_POOL) batch_n = EA_WORKER_PAGE_POOL;

            uint64_t batch_pages[EA_WORKER_PAGE_POOL];
            uint8_t *batch_bufs[EA_WORKER_PAGE_POOL];
            for (size_t k = 0u; k < batch_n; k++) {
                batch_pages[k] = groups[g_off + k].page_idx;
                batch_bufs[k]  = ws->page_pool + k * Q4_ENGRAM_PREADV_PAGE_BYTES;
            }

            q4_engram_preadv_stats_t pv_st;
            int pv_rc = q4_engram_preadv_pages(
                a->io.fd, a->io.o_direct, a->io.data_offset,
                batch_pages, batch_n, batch_bufs,
                ws->gap_scratch, (size_t)EA_WORKER_GAP_PAGES * Q4_ENGRAM_PREADV_PAGE_BYTES,
                a->cfg.max_gap_pages, a->cfg.max_span_pages, &pv_st);

            atomic_fetch_add_explicit(&a->stat_preadv_syscalls, pv_st.syscalls, memory_order_relaxed);
            atomic_fetch_add_explicit(&a->stat_pages_requested, pv_st.pages_requested, memory_order_relaxed);
            atomic_fetch_add_explicit(&a->stat_pages_coalesced, pv_st.pages_coalesced, memory_order_relaxed);
            atomic_fetch_add_explicit(&a->stat_gap_pages_read,  pv_st.gap_pages_read,  memory_order_relaxed);
            atomic_fetch_add_explicit(&a->stat_bytes_read,      pv_st.bytes_read,      memory_order_relaxed);

            for (size_t k = 0u; k < batch_n; k++) {
                const ea_miss_group_t *g = &groups[g_off + k];
                const uint8_t *pg_ptr = batch_bufs[k];
                bool page_ok = (pv_rc == Q4_ENGRAM_ASYNC_OK);
                if (page_ok && a->io.q4e2_page_crc32) {
                    const uint32_t stored = ea_rd_u32_le(pg_ptr + (Q4_ENGRAM_PREADV_PAGE_BYTES - 4u));
                    const uint32_t calc   = ea_crc32(pg_ptr, Q4_ENGRAM_PREADV_PAGE_BYTES - 4u);
                    if (stored != calc) page_ok = false;
                }
                for (uint32_t j = 0u; j < g->count; j++) {
                    const ea_miss_item_t *it = &misses[g->start + j];
                    const size_t idx = (size_t)it->out_idx;
                    float *dst = s->out_fp32 + idx * (size_t)dim;
                    if (!page_ok) {
                        err = Q4_ENGRAM_ASYNC_ERR_IO;
                        memset(dst, 0, (size_t)dim * sizeof(float));
                    } else {
                        const uint8_t *slice = pg_ptr + (size_t)it->slot_idx * (size_t)rb;
                        const uint16_t sc = ea_rd_u16_le(
                            pg_ptr + a->io.scale_region_offset + ((size_t)it->slot_idx << 1));
                        if (a->cfg.use_engram_cache) {
                            q4_engram_cache_insert_row(a->engram, rids[idx], slice, sc, rb);
                        }
                        ea_dequant_one_row(slice, rb, sc, a->io.qtype, dim, a->io.global_scale,
                                           a->io.lut16, dst);
                    }
                }
            }
            g_off += batch_n;
        }
    } else if (n_misses > 0u) {
        /* Legacy Q4E1 flat-row path (sorted by row_id for ascending UFS access) */
        ea_sort_miss_items(misses, n_misses);
        for (size_t m = 0u; m < n_misses && !ea_slot_is_cancelled(s); m++) {
            const size_t idx = (size_t)misses[m].out_idx;
            const uint64_t r = rids[idx];
            const uint64_t off = a->io.data_offset + r * (uint64_t)rb;
            const uint8_t *slice = NULL;
            uint64_t rb_got = 0ULL;
            int rrc = ea_pread_flat_row(a->io.fd, a->io.o_direct, off, rb,
                                        ws->flat_buf, ws->flat_buf_bytes, &slice, &rb_got);
            float *dst = s->out_fp32 + idx * (size_t)dim;
            if (rrc != Q4_ENGRAM_ASYNC_OK || !slice) {
                err = Q4_ENGRAM_ASYNC_ERR_IO;
                memset(dst, 0, (size_t)dim * sizeof(float));
            } else {
                atomic_fetch_add_explicit(&a->stat_preadv_syscalls, 1ULL, memory_order_relaxed);
                atomic_fetch_add_explicit(&a->stat_bytes_read, rb_got, memory_order_relaxed);
                if (a->cfg.use_engram_cache) {
                    q4_engram_cache_insert_row(a->engram, r, slice, 0u, rb);
                }
                ea_dequant_one_row(slice, rb, 0u, a->io.qtype, dim, a->io.global_scale, NULL, dst);
            }
        }
    }

    /* 5. Scatter-copy deduplicated duplicate rows bit-identically */
    if (!ea_slot_is_cancelled(s)) {
        for (size_t i = 0u; i < n_rows; i++) {
            if (dup_src[i] != 0xFFFFu) {
                memcpy(s->out_fp32 + i * (size_t)dim,
                       s->out_fp32 + (size_t)dup_src[i] * (size_t)dim,
                       (size_t)dim * sizeof(float));
            }
        }
    }

    const uint64_t t_end = q4_now_ns();
    s->err     = err;
    s->done_ns = t_end;
    s->work_ns = (t_end > t_start) ? (t_end - t_start) : 0ULL;

    atomic_fetch_add_explicit(&a->stat_completed_jobs, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&a->stat_total_tokens, (uint64_t)n_tok, memory_order_relaxed);
    atomic_fetch_add_explicit(&a->stat_total_rows, (uint64_t)n_rows, memory_order_relaxed);
    atomic_fetch_add_explicit(&a->stat_total_work_ns, s->work_ns, memory_order_relaxed);
}

static void ea_finish_running_slot(q4_engram_async_t *a, ea_slot_t *s, uint64_t ticket) {
    uint64_t cur = EA_CTRL_MAKE(ticket, EA_STATE_RUNNING);
    for (;;) {
        uint32_t st = EA_CTRL_STATE(cur);
        uint64_t desired = (st == EA_STATE_RUNNING_CANCEL)
                         ? EA_CTRL_MAKE(ticket, EA_STATE_FREE)
                         : EA_CTRL_MAKE(ticket, EA_STATE_READY);
        if (atomic_compare_exchange_weak_explicit(&s->ctrl, &cur, desired,
                                                  memory_order_acq_rel,
                                                  memory_order_acquire)) {
            if (st == EA_STATE_RUNNING_CANCEL) {
                atomic_fetch_add_explicit(&a->stat_cancelled_jobs, 1ULL, memory_order_relaxed);
            }
            break;
        }
    }
    pthread_mutex_lock(&a->done_mu);
    pthread_cond_broadcast(&a->done_cv);
    pthread_mutex_unlock(&a->done_mu);
}

typedef struct ea_worker_arg {
    q4_engram_async_t *a;
    uint32_t           tid;
} ea_worker_arg_t;

static void *ea_worker_main(void *p) {
    ea_worker_arg_t *wa = (ea_worker_arg_t *)p;
    q4_engram_async_t *a = wa->a;
    ea_worker_scratch_t *ws = &a->wscratch[wa->tid];
    free(wa);

    if (a->cfg.pin_non_prime) {
        (void)q4_thread_pin_non_prime(true);
    }

    for (;;) {
        /* Lock-free scan for any QUEUED slot */
        ea_slot_t *claimed = NULL;
        uint64_t claimed_ticket = 0ULL;
        for (uint32_t i = 0u; i < a->n_slots; i++) {
            ea_slot_t *s = &a->slots[i];
            uint64_t c = atomic_load_explicit(&s->ctrl, memory_order_acquire);
            if (EA_CTRL_STATE(c) == EA_STATE_QUEUED) {
                uint64_t t = EA_CTRL_TICKET(c);
                if (atomic_compare_exchange_strong_explicit(
                        &s->ctrl, &c, EA_CTRL_MAKE(t, EA_STATE_RUNNING),
                        memory_order_acq_rel, memory_order_acquire)) {
                    atomic_fetch_sub_explicit(&a->queued_count, 1u, memory_order_acq_rel);
                    claimed = s;
                    claimed_ticket = t;
                    break;
                }
            }
        }

        if (claimed) {
            ea_execute_slot(a, claimed, ws);
            ea_finish_running_slot(a, claimed, claimed_ticket);
            continue;
        }

        if (atomic_load_explicit(&a->stop_flag, memory_order_acquire) != 0u) {
            break;
        }

        /* Lost-wakeup-safe sleep: re-check queued_count and stop_flag under work_mu */
        pthread_mutex_lock(&a->work_mu);
        if (atomic_load_explicit(&a->queued_count, memory_order_seq_cst) == 0u &&
            atomic_load_explicit(&a->stop_flag, memory_order_acquire) == 0u) {
            pthread_cond_wait(&a->work_cv, &a->work_mu);
        }
        pthread_mutex_unlock(&a->work_mu);
    }
    return NULL;
}

void q4_engram_async_cfg_default(q4_engram_async_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->ring_slots         = Q4_ENGRAM_ASYNC_DEFAULT_SLOTS;
    cfg->max_tokens_per_job = Q4_ENGRAM_ASYNC_DEFAULT_MAX_TOK;
    cfg->num_workers        = Q4_ENGRAM_ASYNC_DEFAULT_WORKERS;
    cfg->max_gap_pages      = Q4_ENGRAM_PREADV_DEFAULT_GAP;
    cfg->max_span_pages     = Q4_ENGRAM_PREADV_DEFAULT_SPAN;
    cfg->use_engram_cache   = true;
    cfg->pin_non_prime      = true;
}

q4_engram_async_t *q4_engram_async_create(struct q4_engram_ctx *engram,
                                          const q4_engram_async_cfg_t *cfg) {
    if (!engram) return NULL;
    q4_engram_io_desc_t io;
    if (!q4_engram_get_io_desc(engram, &io) || io.fd < 0 || io.row_dim == 0u || io.row_bytes == 0u) {
        return NULL;
    }

    q4_engram_async_cfg_t local;
    if (cfg) local = *cfg;
    else q4_engram_async_cfg_default(&local);

    if (local.ring_slots < 2u) local.ring_slots = 2u;
    if (local.ring_slots > Q4_ENGRAM_ASYNC_MAX_SLOTS) local.ring_slots = Q4_ENGRAM_ASYNC_MAX_SLOTS;
    if (local.max_tokens_per_job < 1u) local.max_tokens_per_job = 1u;
    if (local.max_tokens_per_job > Q4_ENGRAM_ASYNC_MAX_TOK) {
        local.max_tokens_per_job = Q4_ENGRAM_ASYNC_MAX_TOK;
    }
    if (local.num_workers > Q4_ENGRAM_ASYNC_MAX_WORKERS) {
        local.num_workers = Q4_ENGRAM_ASYNC_MAX_WORKERS;
    }
    if (local.max_gap_pages > EA_WORKER_GAP_PAGES) local.max_gap_pages = EA_WORKER_GAP_PAGES;
    if (local.max_span_pages < 1u) local.max_span_pages = 1u;
    if (local.max_span_pages > EA_WORKER_PAGE_POOL) local.max_span_pages = EA_WORKER_PAGE_POOL;

    q4_engram_async_t *a = (q4_engram_async_t *)calloc(1, sizeof(*a));
    if (!a) return NULL;

    a->engram         = engram;
    a->io             = io;
    a->cfg            = local;
    a->n_slots        = local.ring_slots;
    a->max_tok        = local.max_tokens_per_job;
    a->floats_per_tok = Q4_PLE_TOTAL_HEADS * io.row_dim;
    a->bounded_ram_bytes = sizeof(*a);

    atomic_init(&a->next_ticket, 1ULL);
    atomic_init(&a->queued_count, 0u);
    atomic_init(&a->done_waiters, 0u);
    atomic_init(&a->submit_cursor, 0u);
    atomic_init(&a->stop_flag, 0u);

    pthread_mutex_init(&a->work_mu, NULL);
    pthread_cond_init(&a->work_cv, NULL);
    pthread_mutex_init(&a->done_mu, NULL);
    pthread_cond_init(&a->done_cv, NULL);
    pthread_mutex_init(&a->inline_mu, NULL);

    void *slots_mem = NULL;
    const size_t slots_bytes = (size_t)a->n_slots * sizeof(ea_slot_t);
    if (posix_memalign(&slots_mem, 64u, slots_bytes) != 0 || !slots_mem) {
        q4_engram_async_destroy(a);
        return NULL;
    }
    memset(slots_mem, 0, slots_bytes);
    a->slots = (ea_slot_t *)slots_mem;
    a->bounded_ram_bytes += slots_bytes;

    const size_t out_floats = (size_t)a->max_tok * (size_t)a->floats_per_tok;
    const size_t out_bytes  = out_floats * sizeof(float);
    for (uint32_t i = 0u; i < a->n_slots; i++) {
        atomic_init(&a->slots[i].ctrl, EA_CTRL_MAKE(0ULL, EA_STATE_FREE));
        atomic_init(&a->slots[i].prefix_hint, 0ULL);
        void *ob = NULL;
        if (posix_memalign(&ob, 64u, out_bytes) != 0 || !ob) {
            q4_engram_async_destroy(a);
            return NULL;
        }
        a->slots[i].out_fp32       = (float *)ob;
        a->slots[i].out_cap_floats = out_floats;
        a->bounded_ram_bytes      += out_bytes;
    }

    if (ea_alloc_worker_scratch(&a->inline_scratch, io.row_bytes, &a->bounded_ram_bytes) != Q4_ENGRAM_ASYNC_OK) {
        q4_engram_async_destroy(a);
        return NULL;
    }

    for (uint32_t w = 0u; w < local.num_workers; w++) {
        if (ea_alloc_worker_scratch(&a->wscratch[w], io.row_bytes, &a->bounded_ram_bytes) != Q4_ENGRAM_ASYNC_OK) {
            q4_engram_async_destroy(a);
            return NULL;
        }
        ea_worker_arg_t *wa = (ea_worker_arg_t *)malloc(sizeof(*wa));
        if (!wa) {
            q4_engram_async_destroy(a);
            return NULL;
        }
        wa->a   = a;
        wa->tid = w;
        if (pthread_create(&a->workers[w], NULL, ea_worker_main, wa) != 0) {
            free(wa);
            q4_engram_async_destroy(a);
            return NULL;
        }
        a->num_workers = w + 1u;
    }

    return a;
}

void q4_engram_async_destroy(q4_engram_async_t *a) {
    if (!a) return;
    atomic_store_explicit(&a->stop_flag, 1u, memory_order_release);
    pthread_mutex_lock(&a->work_mu);
    pthread_cond_broadcast(&a->work_cv);
    pthread_mutex_unlock(&a->work_mu);

    for (uint32_t w = 0u; w < a->num_workers; w++) {
        pthread_join(a->workers[w], NULL);
    }
    for (uint32_t w = 0u; w < Q4_ENGRAM_ASYNC_MAX_WORKERS; w++) {
        ea_free_worker_scratch(&a->wscratch[w]);
    }
    ea_free_worker_scratch(&a->inline_scratch);

    if (a->slots) {
        for (uint32_t i = 0u; i < a->n_slots; i++) {
            free(a->slots[i].out_fp32);
        }
        free(a->slots);
    }

    pthread_mutex_destroy(&a->inline_mu);
    pthread_mutex_destroy(&a->done_mu);
    pthread_cond_destroy(&a->done_cv);
    pthread_mutex_destroy(&a->work_mu);
    pthread_cond_destroy(&a->work_cv);
    free(a);
}

static int ea_submit_window(q4_engram_async_t *a,
                            int32_t t_m2, int32_t t_m1,
                            const int32_t *tokens, size_t n_tok,
                            uint64_t *out_ticket) {
    if (out_ticket) *out_ticket = 0ULL;
    if (!a || !tokens || n_tok == 0u || n_tok > (size_t)a->max_tok || !out_ticket) {
        return Q4_ENGRAM_ASYNC_ERR_INVALID;
    }

    const uint64_t ticket = atomic_fetch_add_explicit(&a->next_ticket, 1ULL, memory_order_relaxed);
    const uint32_t start  = atomic_fetch_add_explicit(&a->submit_cursor, 1u, memory_order_relaxed);

    ea_slot_t *slot = NULL;
    for (uint32_t k = 0u; k < a->n_slots; k++) {
        ea_slot_t *cand = &a->slots[(start + k) % a->n_slots];
        uint64_t c = atomic_load_explicit(&cand->ctrl, memory_order_acquire);
        if (EA_CTRL_STATE(c) == EA_STATE_FREE) {
            if (atomic_compare_exchange_strong_explicit(
                    &cand->ctrl, &c, EA_CTRL_MAKE(ticket, EA_STATE_FILLING),
                    memory_order_acq_rel, memory_order_acquire)) {
                slot = cand;
                break;
            }
        }
    }
    if (!slot) return Q4_ENGRAM_ASYNC_ERR_FULL;

    slot->t_m2      = t_m2;
    slot->t_m1      = t_m1;
    slot->n_tok     = (uint32_t)n_tok;
    memcpy(slot->tokens, tokens, n_tok * sizeof(int32_t));
    slot->submit_ns = q4_now_ns();
    slot->err       = Q4_ENGRAM_ASYNC_OK;
    slot->work_ns   = 0ULL;
    slot->done_ns   = 0ULL;

    atomic_store_explicit(&slot->prefix_hint, ea_prefix_hint(t_m2, t_m1, tokens[0]), memory_order_relaxed);
    atomic_store_explicit(&slot->ctrl, EA_CTRL_MAKE(ticket, EA_STATE_QUEUED), memory_order_release);
    uint32_t prev_q = atomic_fetch_add_explicit(&a->queued_count, 1u, memory_order_seq_cst);
    atomic_fetch_add_explicit(&a->stat_submitted_jobs, 1ULL, memory_order_relaxed);

    if (a->num_workers > 0u) {
        pthread_mutex_lock(&a->work_mu);
        if (prev_q > 0u) pthread_cond_broadcast(&a->work_cv);
        else pthread_cond_signal(&a->work_cv);
        pthread_mutex_unlock(&a->work_mu);
    }

    *out_ticket = ticket;
    return Q4_ENGRAM_ASYNC_OK;
}

int q4_engram_async_submit_tokens(q4_engram_async_t *a,
                                  const int32_t *hist_tokens,
                                  size_t hist_len,
                                  size_t start_idx,
                                  size_t n_tok,
                                  uint64_t *out_ticket) {
    if (!a || !hist_tokens || n_tok == 0u || n_tok > (size_t)a->max_tok || !out_ticket) {
        if (out_ticket) *out_ticket = 0ULL;
        return Q4_ENGRAM_ASYNC_ERR_INVALID;
    }
    int32_t win[Q4_ENGRAM_ASYNC_MAX_TOK];
    int32_t tm2 = (start_idx >= 2u && start_idx - 2u < hist_len) ? hist_tokens[start_idx - 2u] : -1;
    int32_t tm1 = (start_idx >= 1u && start_idx - 1u < hist_len) ? hist_tokens[start_idx - 1u] : -1;
    for (size_t i = 0u; i < n_tok; i++) {
        size_t pos = start_idx + i;
        win[i] = (pos < hist_len) ? hist_tokens[pos] : -1;
    }
    return ea_submit_window(a, tm2, tm1, win, n_tok, out_ticket);
}

int q4_engram_async_submit_speculative(q4_engram_async_t *a,
                                       int32_t t_m2,
                                       int32_t t_m1,
                                       const int32_t *draft_tokens,
                                       size_t n_draft,
                                       uint64_t *out_ticket) {
    return ea_submit_window(a, t_m2, t_m1, draft_tokens, n_draft, out_ticket);
}

static int ea_copy_and_release(q4_engram_async_t *a, ea_slot_t *s, uint64_t ticket,
                               size_t copy_n_tok, float *out_fp32, size_t out_floats,
                               uint64_t wait_ns) {
    const size_t need = copy_n_tok * (size_t)a->floats_per_tok;
    int err = s->err;
    uint64_t work_ns = s->work_ns;
    if (err == Q4_ENGRAM_ASYNC_OK) {
        if (!out_fp32 || out_floats < need) {
            err = Q4_ENGRAM_ASYNC_ERR_INVALID;
        } else {
            memcpy(out_fp32, s->out_fp32, need * sizeof(float));
        }
    }
    atomic_store_explicit(&s->ctrl, EA_CTRL_MAKE(ticket, EA_STATE_FREE), memory_order_seq_cst);
    if (atomic_load_explicit(&a->done_waiters, memory_order_seq_cst) > 0u) {
        pthread_mutex_lock(&a->done_mu);
        pthread_cond_broadcast(&a->done_cv);
        pthread_mutex_unlock(&a->done_mu);
    }
    atomic_fetch_add_explicit(&a->stat_collected_jobs, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&a->stat_total_collect_wait_ns, wait_ns, memory_order_relaxed);
    if (work_ns > wait_ns) {
        atomic_fetch_add_explicit(&a->stat_overlap_hidden_ns, work_ns - wait_ns, memory_order_relaxed);
    }
    return err;
}

int q4_engram_async_try_collect(q4_engram_async_t *a,
                                uint64_t ticket,
                                float *out_fp32,
                                size_t out_floats) {
    if (!a || ticket == 0ULL || !out_fp32) return Q4_ENGRAM_ASYNC_ERR_INVALID;
    for (uint32_t i = 0u; i < a->n_slots; i++) {
        ea_slot_t *s = &a->slots[i];
        uint64_t c = atomic_load_explicit(&s->ctrl, memory_order_acquire);
        if (EA_CTRL_TICKET(c) != ticket) continue;
        uint32_t st = EA_CTRL_STATE(c);
        if (st == EA_STATE_READY) {
            if (atomic_compare_exchange_strong_explicit(
                    &s->ctrl, &c, EA_CTRL_MAKE(ticket, EA_STATE_COLLECTING),
                    memory_order_acq_rel, memory_order_acquire)) {
                int rc = ea_copy_and_release(a, s, ticket, s->n_tok, out_fp32, out_floats, 0ULL);
                return (rc == Q4_ENGRAM_ASYNC_OK) ? 1 : rc;
            }
            return Q4_ENGRAM_ASYNC_ERR_NOT_FOUND;
        }
        if (st == EA_STATE_QUEUED || st == EA_STATE_RUNNING || st == EA_STATE_FILLING) {
            return 0; /* Still in flight */
        }
        if (st == EA_STATE_RUNNING_CANCEL) {
            return Q4_ENGRAM_ASYNC_ERR_CANCELLED;
        }
        return Q4_ENGRAM_ASYNC_ERR_NOT_FOUND;
    }
    return Q4_ENGRAM_ASYNC_ERR_NOT_FOUND;
}

int q4_engram_async_collect(q4_engram_async_t *a,
                            uint64_t ticket,
                            float *out_fp32,
                            size_t out_floats) {
    if (!a || ticket == 0ULL || !out_fp32) return Q4_ENGRAM_ASYNC_ERR_INVALID;
    const uint64_t t_wait0 = q4_now_ns();

    /* Locate slot carrying this unique 60-bit ticket */
    ea_slot_t *s = NULL;
    for (uint32_t i = 0u; i < a->n_slots; i++) {
        uint64_t c = atomic_load_explicit(&a->slots[i].ctrl, memory_order_acquire);
        if (EA_CTRL_TICKET(c) == ticket && EA_CTRL_STATE(c) != EA_STATE_FREE) {
            s = &a->slots[i];
            break;
        }
    }
    if (!s) return Q4_ENGRAM_ASYNC_ERR_NOT_FOUND;

    for (;;) {
        uint64_t c = atomic_load_explicit(&s->ctrl, memory_order_acquire);
        if (EA_CTRL_TICKET(c) != ticket) return Q4_ENGRAM_ASYNC_ERR_NOT_FOUND;
        uint32_t st = EA_CTRL_STATE(c);

        if (st == EA_STATE_READY) {
            if (atomic_compare_exchange_strong_explicit(
                    &s->ctrl, &c, EA_CTRL_MAKE(ticket, EA_STATE_COLLECTING),
                    memory_order_acq_rel, memory_order_acquire)) {
                const uint64_t wait_ns = q4_now_ns() - t_wait0;
                return ea_copy_and_release(a, s, ticket, s->n_tok, out_fp32, out_floats, wait_ns);
            }
            continue;
        }

        if (st == EA_STATE_QUEUED) {
            /* Work-steal inline on caller if workers haven't picked it up yet (or num_workers == 0).
             * Transition directly QUEUED -> COLLECTING so concurrent cancel() returns ERR_NOT_FOUND
             * instead of aborting ea_execute_slot() mid-flight and exposing partial floats. */
            if (atomic_compare_exchange_strong_explicit(
                    &s->ctrl, &c, EA_CTRL_MAKE(ticket, EA_STATE_COLLECTING),
                    memory_order_acq_rel, memory_order_acquire)) {
                atomic_fetch_sub_explicit(&a->queued_count, 1u, memory_order_acq_rel);
                atomic_fetch_add_explicit(&a->stat_inline_stolen, 1ULL, memory_order_relaxed);
                pthread_mutex_lock(&a->inline_mu);
                ea_execute_slot(a, s, &a->inline_scratch);
                pthread_mutex_unlock(&a->inline_mu);
                const uint64_t wait_ns = q4_now_ns() - t_wait0;
                return ea_copy_and_release(a, s, ticket, s->n_tok, out_fp32, out_floats, wait_ns);
            }
            continue;
        }

        if (st == EA_STATE_RUNNING_CANCEL) {
            return Q4_ENGRAM_ASYNC_ERR_CANCELLED;
        }
        if (st == EA_STATE_FREE || st == EA_STATE_COLLECTING) {
            return Q4_ENGRAM_ASYNC_ERR_NOT_FOUND;
        }
        if (st == EA_STATE_FILLING) {
            /* Producer is populating slot metadata before transitioning FILLING -> QUEUED.
             * Yield rather than sleeping on done_cv (ea_submit_window does not broadcast done_cv). */
            sched_yield();
            continue;
        }

        /* RUNNING: sleep on done_cv until worker finishes (lost-wakeup safe) */
        pthread_mutex_lock(&a->done_mu);
        atomic_fetch_add_explicit(&a->done_waiters, 1u, memory_order_seq_cst);
        uint64_t c2 = atomic_load_explicit(&s->ctrl, memory_order_seq_cst);
        if (EA_CTRL_TICKET(c2) == ticket && EA_CTRL_STATE(c2) == EA_STATE_RUNNING) {
            pthread_cond_wait(&a->done_cv, &a->done_mu);
        }
        atomic_fetch_sub_explicit(&a->done_waiters, 1u, memory_order_release);
        pthread_mutex_unlock(&a->done_mu);
    }
}

int q4_engram_async_collect_prefix(q4_engram_async_t *a,
                                   int32_t t_m2,
                                   int32_t t_m1,
                                   const int32_t *tokens,
                                   size_t n_tok,
                                   float *out_fp32,
                                   size_t out_floats) {
    if (!a || !tokens || n_tok == 0u || n_tok > (size_t)a->max_tok || !out_fp32) {
        return Q4_ENGRAM_ASYNC_ERR_INVALID;
    }
    const uint64_t want_hint = ea_prefix_hint(t_m2, t_m1, tokens[0]);
    const uint64_t t_wait0   = q4_now_ns();

    for (uint32_t i = 0u; i < a->n_slots; i++) {
        ea_slot_t *s = &a->slots[i];
        uint64_t c = atomic_load_explicit(&s->ctrl, memory_order_acquire);
        uint32_t st = EA_CTRL_STATE(c);
        if (st != EA_STATE_READY && st != EA_STATE_QUEUED && st != EA_STATE_RUNNING) {
            continue;
        }
        if (atomic_load_explicit(&s->prefix_hint, memory_order_relaxed) != want_hint) {
            continue;
        }

        const uint64_t ticket = EA_CTRL_TICKET(c);

        /* If worker is RUNNING on this hint-matching slot, wait until it becomes READY */
        while (EA_CTRL_TICKET(c) == ticket && EA_CTRL_STATE(c) == EA_STATE_RUNNING) {
            pthread_mutex_lock(&a->done_mu);
            atomic_fetch_add_explicit(&a->done_waiters, 1u, memory_order_seq_cst);
            c = atomic_load_explicit(&s->ctrl, memory_order_seq_cst);
            if (EA_CTRL_TICKET(c) == ticket && EA_CTRL_STATE(c) == EA_STATE_RUNNING) {
                pthread_cond_wait(&a->done_cv, &a->done_mu);
            }
            atomic_fetch_sub_explicit(&a->done_waiters, 1u, memory_order_release);
            pthread_mutex_unlock(&a->done_mu);
            c = atomic_load_explicit(&s->ctrl, memory_order_acquire);
        }
        if (EA_CTRL_TICKET(c) != ticket) continue;
        st = EA_CTRL_STATE(c);

        if (st == EA_STATE_READY) {
            if (!atomic_compare_exchange_strong_explicit(
                    &s->ctrl, &c, EA_CTRL_MAKE(ticket, EA_STATE_COLLECTING),
                    memory_order_acq_rel, memory_order_acquire)) {
                continue;
            }
            /* Exclusive ownership: exact race-free prefix verification */
            if (s->t_m2 == t_m2 && s->t_m1 == t_m1 &&
                (size_t)s->n_tok >= n_tok &&
                memcmp(s->tokens, tokens, n_tok * sizeof(int32_t)) == 0) {
                const uint64_t wait_ns = q4_now_ns() - t_wait0;
                int rc = ea_copy_and_release(a, s, ticket, n_tok, out_fp32, out_floats, wait_ns);
                if (rc == Q4_ENGRAM_ASYNC_OK) {
                    atomic_fetch_add_explicit(&a->stat_prefix_hits, 1ULL, memory_order_relaxed);
                    return 1;
                }
                return rc;
            }
            /* Hash collision or shorter slot: restore READY cleanly */
            atomic_store_explicit(&s->ctrl, EA_CTRL_MAKE(ticket, EA_STATE_READY), memory_order_release);
            pthread_mutex_lock(&a->done_mu);
            pthread_cond_broadcast(&a->done_cv);
            pthread_mutex_unlock(&a->done_mu);
            continue;
        }

        if (st == EA_STATE_QUEUED) {
            /* Claim exclusively as COLLECTING so concurrent cancel() cannot flip RUNNING_CANCEL
             * either during inline execution or before a hash-collision restore back to QUEUED. */
            if (!atomic_compare_exchange_strong_explicit(
                    &s->ctrl, &c, EA_CTRL_MAKE(ticket, EA_STATE_COLLECTING),
                    memory_order_acq_rel, memory_order_acquire)) {
                continue;
            }
            atomic_fetch_sub_explicit(&a->queued_count, 1u, memory_order_acq_rel);
            if (s->t_m2 == t_m2 && s->t_m1 == t_m1 &&
                (size_t)s->n_tok >= n_tok &&
                memcmp(s->tokens, tokens, n_tok * sizeof(int32_t)) == 0) {
                atomic_fetch_add_explicit(&a->stat_inline_stolen, 1ULL, memory_order_relaxed);
                pthread_mutex_lock(&a->inline_mu);
                ea_execute_slot(a, s, &a->inline_scratch);
                pthread_mutex_unlock(&a->inline_mu);
                const uint64_t wait_ns = q4_now_ns() - t_wait0;
                int rc = ea_copy_and_release(a, s, ticket, n_tok, out_fp32, out_floats, wait_ns);
                if (rc == Q4_ENGRAM_ASYNC_OK) {
                    atomic_fetch_add_explicit(&a->stat_prefix_hits, 1ULL, memory_order_relaxed);
                    return 1;
                }
                return rc;
            }
            /* Restore QUEUED cleanly (slot is exclusively COLLECTING, so no concurrent cancel
             * could have modified ctrl) and wake workers. */
            atomic_store_explicit(&s->ctrl, EA_CTRL_MAKE(ticket, EA_STATE_QUEUED), memory_order_release);
            atomic_fetch_add_explicit(&a->queued_count, 1u, memory_order_seq_cst);
            if (a->num_workers > 0u) {
                pthread_mutex_lock(&a->work_mu);
                pthread_cond_signal(&a->work_cv);
                pthread_mutex_unlock(&a->work_mu);
            }
        }
    }

    atomic_fetch_add_explicit(&a->stat_prefix_misses, 1ULL, memory_order_relaxed);
    return 0;
}

int q4_engram_async_cancel(q4_engram_async_t *a, uint64_t ticket) {
    if (!a || ticket == 0ULL) return Q4_ENGRAM_ASYNC_ERR_INVALID;
    for (uint32_t i = 0u; i < a->n_slots; i++) {
        ea_slot_t *s = &a->slots[i];
        uint64_t c = atomic_load_explicit(&s->ctrl, memory_order_acquire);
        while (EA_CTRL_TICKET(c) == ticket) {
            uint32_t st = EA_CTRL_STATE(c);
            if (st == EA_STATE_QUEUED || st == EA_STATE_READY) {
                if (atomic_compare_exchange_weak_explicit(
                        &s->ctrl, &c, EA_CTRL_MAKE(ticket, EA_STATE_FREE),
                        memory_order_acq_rel, memory_order_acquire)) {
                    if (st == EA_STATE_QUEUED) {
                        atomic_fetch_sub_explicit(&a->queued_count, 1u, memory_order_acq_rel);
                    }
                    atomic_fetch_add_explicit(&a->stat_cancelled_jobs, 1ULL, memory_order_relaxed);
                    return Q4_ENGRAM_ASYNC_OK;
                }
                continue;
            }
            if (st == EA_STATE_RUNNING) {
                if (atomic_compare_exchange_weak_explicit(
                        &s->ctrl, &c, EA_CTRL_MAKE(ticket, EA_STATE_RUNNING_CANCEL),
                        memory_order_acq_rel, memory_order_acquire)) {
                    return Q4_ENGRAM_ASYNC_OK;
                }
                continue;
            }
            return Q4_ENGRAM_ASYNC_ERR_NOT_FOUND;
        }
    }
    return Q4_ENGRAM_ASYNC_ERR_NOT_FOUND;
}

void q4_engram_async_cancel_all(q4_engram_async_t *a) {
    if (!a) return;
    for (uint32_t i = 0u; i < a->n_slots; i++) {
        uint64_t c = atomic_load_explicit(&a->slots[i].ctrl, memory_order_acquire);
        uint32_t st = EA_CTRL_STATE(c);
        if (st == EA_STATE_QUEUED || st == EA_STATE_READY || st == EA_STATE_RUNNING) {
            (void)q4_engram_async_cancel(a, EA_CTRL_TICKET(c));
        }
    }
}

void q4_engram_async_get_stats(const q4_engram_async_t *a, q4_engram_async_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!a) return;
    out->submitted_jobs        = atomic_load_explicit(&a->stat_submitted_jobs, memory_order_relaxed);
    out->completed_jobs        = atomic_load_explicit(&a->stat_completed_jobs, memory_order_relaxed);
    out->collected_jobs        = atomic_load_explicit(&a->stat_collected_jobs, memory_order_relaxed);
    out->prefix_hits           = atomic_load_explicit(&a->stat_prefix_hits, memory_order_relaxed);
    out->prefix_misses         = atomic_load_explicit(&a->stat_prefix_misses, memory_order_relaxed);
    out->cancelled_jobs        = atomic_load_explicit(&a->stat_cancelled_jobs, memory_order_relaxed);
    out->inline_stolen_jobs    = atomic_load_explicit(&a->stat_inline_stolen, memory_order_relaxed);
    out->total_tokens          = atomic_load_explicit(&a->stat_total_tokens, memory_order_relaxed);
    out->total_rows            = atomic_load_explicit(&a->stat_total_rows, memory_order_relaxed);
    out->rows_deduped          = atomic_load_explicit(&a->stat_rows_deduped, memory_order_relaxed);
    out->cache_hits            = atomic_load_explicit(&a->stat_cache_hits, memory_order_relaxed);
    out->cache_misses          = atomic_load_explicit(&a->stat_cache_misses, memory_order_relaxed);
    out->preadv_syscalls       = atomic_load_explicit(&a->stat_preadv_syscalls, memory_order_relaxed);
    out->pages_requested       = atomic_load_explicit(&a->stat_pages_requested, memory_order_relaxed);
    out->pages_coalesced       = atomic_load_explicit(&a->stat_pages_coalesced, memory_order_relaxed);
    out->gap_pages_read        = atomic_load_explicit(&a->stat_gap_pages_read, memory_order_relaxed);
    out->bytes_read            = atomic_load_explicit(&a->stat_bytes_read, memory_order_relaxed);
    out->total_work_ns         = atomic_load_explicit(&a->stat_total_work_ns, memory_order_relaxed);
    out->total_collect_wait_ns = atomic_load_explicit(&a->stat_total_collect_wait_ns, memory_order_relaxed);
    out->overlap_hidden_ns     = atomic_load_explicit(&a->stat_overlap_hidden_ns, memory_order_relaxed);
    out->bounded_ram_bytes     = a->bounded_ram_bytes;
}

void q4_engram_async_reset_stats(q4_engram_async_t *a) {
    if (!a) return;
    atomic_store_explicit(&a->stat_submitted_jobs, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_completed_jobs, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_collected_jobs, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_prefix_hits, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_prefix_misses, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_cancelled_jobs, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_inline_stolen, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_total_tokens, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_total_rows, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_rows_deduped, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_cache_hits, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_cache_misses, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_preadv_syscalls, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_pages_requested, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_pages_coalesced, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_gap_pages_read, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_bytes_read, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_total_work_ns, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_total_collect_wait_ns, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&a->stat_overlap_hidden_ns, 0ULL, memory_order_relaxed);
}

/* =========================================================================
 * 5. Zero-Bubble Async Post-Decode Token Pipeline (Lock-Free SPSC Ring)
 * ========================================================================= */

typedef struct hp_item {
    int32_t token_id;
    int32_t t_m2;
    int32_t t_m1;
    uint8_t flags; /* bit0 = trigger PLE lookahead, bit1 = flush barrier */
} hp_item_t;

#define HP_FLAG_PLE   (1u << 0)
#define HP_FLAG_FLUSH (1u << 1)

struct q4_hetero_token_pipe {
    const q4_tokenizer_t *tok;
    q4_engram_async_t    *engram_async;
    q4_hetero_pipe_cfg_t  cfg;
    q4_think_stream_t     think;

    hp_item_t            *ring;
    uint32_t              cap;
    uint32_t              mask;

    _Alignas(64) _Atomic uint64_t head;           /* producer write index */
    _Alignas(64) _Atomic uint64_t tail;           /* consumer read index */
    _Alignas(64) _Atomic uint64_t completed_seq;  /* consumer completed+callback seq */
    _Alignas(64) _Atomic uint64_t last_ple_ticket;
    _Alignas(64) _Atomic uint32_t consumer_sleeping;
    _Alignas(64) _Atomic uint32_t stop_flag;

    pthread_mutex_t       mu;
    pthread_cond_t        cv_not_empty;
    pthread_cond_t        cv_not_full;
    pthread_cond_t        cv_drained;
    pthread_t             worker;
    bool                  worker_started;

    _Atomic uint64_t      stat_pushed;
    _Atomic uint64_t      stat_processed;
    _Atomic uint64_t      stat_chunks;
    _Atomic uint64_t      stat_utf8_bytes;
    _Atomic uint64_t      stat_ple_fired;
    _Atomic uint64_t      stat_full_waits;
};

static void *hp_worker_main(void *p) {
    q4_hetero_token_pipe_t *pipe = (q4_hetero_token_pipe_t *)p;
    if (pipe->cfg.pin_non_prime) {
        (void)q4_thread_pin_non_prime(true);
    }

    char text_buf[Q4_HETERO_PIPE_TEXT_BUF];
    char flush_r[Q4_HETERO_PIPE_TEXT_BUF];
    char flush_c[Q4_HETERO_PIPE_TEXT_BUF];

    for (;;) {
        uint64_t tail = atomic_load_explicit(&pipe->tail, memory_order_relaxed);
        uint64_t head = atomic_load_explicit(&pipe->head, memory_order_acquire);
        if (tail == head) {
            if (atomic_load_explicit(&pipe->stop_flag, memory_order_acquire) != 0u) {
                break;
            }
            pthread_mutex_lock(&pipe->mu);
            atomic_store_explicit(&pipe->consumer_sleeping, 1u, memory_order_seq_cst);
            head = atomic_load_explicit(&pipe->head, memory_order_seq_cst);
            if (tail == head &&
                atomic_load_explicit(&pipe->stop_flag, memory_order_acquire) == 0u) {
                pthread_cond_wait(&pipe->cv_not_empty, &pipe->mu);
            }
            atomic_store_explicit(&pipe->consumer_sleeping, 0u, memory_order_release);
            pthread_mutex_unlock(&pipe->mu);
            continue;
        }

        while (tail < head) {
            hp_item_t it = pipe->ring[tail & pipe->mask];
            tail++;
            atomic_store_explicit(&pipe->tail, tail, memory_order_release);

            /* Wake producer if it was waiting on full ring */
            if (head - (tail - 1u) >= pipe->cap) {
                pthread_mutex_lock(&pipe->mu);
                pthread_cond_signal(&pipe->cv_not_full);
                pthread_mutex_unlock(&pipe->mu);
            }

            if ((it.flags & HP_FLAG_FLUSH) != 0u) {
                size_t lr = 0u, lc = 0u;
                q4_think_stream_flush(&pipe->think,
                                      flush_r, sizeof(flush_r), &lr,
                                      flush_c, sizeof(flush_c), &lc);
                if (lr > 0u) {
                    atomic_fetch_add_explicit(&pipe->stat_chunks, 1ULL, memory_order_relaxed);
                    atomic_fetch_add_explicit(&pipe->stat_utf8_bytes, (uint64_t)lr, memory_order_relaxed);
                    if (pipe->cfg.on_text) {
                        pipe->cfg.on_text(pipe->cfg.on_text_user, 1, flush_r, lr);
                    }
                }
                if (lc > 0u) {
                    atomic_fetch_add_explicit(&pipe->stat_chunks, 1ULL, memory_order_relaxed);
                    atomic_fetch_add_explicit(&pipe->stat_utf8_bytes, (uint64_t)lc, memory_order_relaxed);
                    if (pipe->cfg.on_text) {
                        pipe->cfg.on_text(pipe->cfg.on_text_user, 2, flush_c, lc);
                    }
                }
                atomic_store_explicit(&pipe->completed_seq, tail, memory_order_release);
                continue;
            }

            if ((it.flags & HP_FLAG_PLE) != 0u && pipe->engram_async && it.token_id >= 0) {
                uint64_t tk = 0ULL;
                if (q4_engram_async_submit_speculative(pipe->engram_async,
                                                       it.t_m2, it.t_m1,
                                                       &it.token_id, 1u, &tk) == Q4_ENGRAM_ASYNC_OK) {
                    atomic_store_explicit(&pipe->last_ple_ticket, tk, memory_order_release);
                    atomic_fetch_add_explicit(&pipe->stat_ple_fired, 1ULL, memory_order_relaxed);
                }
            }

            if (pipe->tok) {
                size_t out_len = 0u;
                int kind = q4_think_stream_push(&pipe->think, pipe->tok, it.token_id,
                                                text_buf, sizeof(text_buf), &out_len);
                if (kind > 0 && out_len > 0u) {
                    atomic_fetch_add_explicit(&pipe->stat_chunks, 1ULL, memory_order_relaxed);
                    atomic_fetch_add_explicit(&pipe->stat_utf8_bytes, (uint64_t)out_len, memory_order_relaxed);
                    if (pipe->cfg.on_text) {
                        pipe->cfg.on_text(pipe->cfg.on_text_user, kind, text_buf, out_len);
                    }
                }
            }
            atomic_fetch_add_explicit(&pipe->stat_processed, 1ULL, memory_order_relaxed);
            atomic_store_explicit(&pipe->completed_seq, tail, memory_order_release);
        }

        /* Notify any flush/drain waiter */
        pthread_mutex_lock(&pipe->mu);
        pthread_cond_broadcast(&pipe->cv_drained);
        pthread_cond_signal(&pipe->cv_not_full);
        pthread_mutex_unlock(&pipe->mu);
    }

    return NULL;
}

void q4_hetero_pipe_cfg_default(q4_hetero_pipe_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->ring_cap                 = Q4_HETERO_PIPE_DEFAULT_CAP;
    cfg->think_effort             = (int)Q4_THINK_OFF;
    cfg->auto_close_think_on_tool = false;
    cfg->pin_non_prime            = true;
}

static uint32_t ea_round_pow2_u32(uint32_t v, uint32_t lo, uint32_t hi) {
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    uint32_t p = lo;
    while (p < v && p < hi) p <<= 1;
    return p;
}

q4_hetero_token_pipe_t *q4_hetero_pipe_create(const struct q4_tokenizer *tok,
                                              q4_engram_async_t *engram_async,
                                              const q4_hetero_pipe_cfg_t *cfg) {
    q4_hetero_pipe_cfg_t local;
    if (cfg) local = *cfg;
    else q4_hetero_pipe_cfg_default(&local);

    const uint32_t cap = ea_round_pow2_u32(local.ring_cap, 8u, Q4_HETERO_PIPE_MAX_CAP);
    q4_hetero_token_pipe_t *pipe = (q4_hetero_token_pipe_t *)calloc(1, sizeof(*pipe));
    if (!pipe) return NULL;

    pipe->ring = (hp_item_t *)calloc(cap, sizeof(hp_item_t));
    if (!pipe->ring) {
        free(pipe);
        return NULL;
    }

    pipe->tok          = tok;
    pipe->engram_async = engram_async;
    pipe->cfg          = local;
    pipe->cap          = cap;
    pipe->mask         = cap - 1u;

    q4_think_effort_t eff = Q4_THINK_OFF;
    if (local.think_effort >= (int)Q4_THINK_OFF && local.think_effort <= (int)Q4_THINK_XHIGH) {
        eff = (q4_think_effort_t)local.think_effort;
    }
    q4_think_stream_init(&pipe->think, tok, eff);
    q4_think_stream_set_auto_close_on_tool(&pipe->think, local.auto_close_think_on_tool);

    atomic_init(&pipe->head, 0ULL);
    atomic_init(&pipe->tail, 0ULL);
    atomic_init(&pipe->completed_seq, 0ULL);
    atomic_init(&pipe->last_ple_ticket, 0ULL);
    atomic_init(&pipe->consumer_sleeping, 0u);
    atomic_init(&pipe->stop_flag, 0u);

    pthread_mutex_init(&pipe->mu, NULL);
    pthread_cond_init(&pipe->cv_not_empty, NULL);
    pthread_cond_init(&pipe->cv_not_full, NULL);
    pthread_cond_init(&pipe->cv_drained, NULL);

    if (pthread_create(&pipe->worker, NULL, hp_worker_main, pipe) != 0) {
        q4_hetero_pipe_destroy(pipe);
        return NULL;
    }
    pipe->worker_started = true;
    return pipe;
}

void q4_hetero_pipe_destroy(q4_hetero_token_pipe_t *pipe) {
    if (!pipe) return;
    if (pipe->worker_started) {
        (void)q4_hetero_pipe_flush(pipe);
        atomic_store_explicit(&pipe->stop_flag, 1u, memory_order_release);
        pthread_mutex_lock(&pipe->mu);
        pthread_cond_broadcast(&pipe->cv_not_empty);
        pthread_mutex_unlock(&pipe->mu);
        pthread_join(pipe->worker, NULL);
    }
    pthread_mutex_destroy(&pipe->mu);
    pthread_cond_destroy(&pipe->cv_not_empty);
    pthread_cond_destroy(&pipe->cv_not_full);
    pthread_cond_destroy(&pipe->cv_drained);
    free(pipe->ring);
    free(pipe);
}

static int hp_enqueue(q4_hetero_token_pipe_t *pipe, hp_item_t item) {
    if (!pipe || atomic_load_explicit(&pipe->stop_flag, memory_order_acquire) != 0u) {
        return Q4_ENGRAM_ASYNC_ERR_INVALID;
    }
    uint64_t head = atomic_load_explicit(&pipe->head, memory_order_relaxed);
    for (;;) {
        uint64_t tail = atomic_load_explicit(&pipe->tail, memory_order_acquire);
        if (head - tail < (uint64_t)pipe->cap) break;
        atomic_fetch_add_explicit(&pipe->stat_full_waits, 1ULL, memory_order_relaxed);
        pthread_mutex_lock(&pipe->mu);
        tail = atomic_load_explicit(&pipe->tail, memory_order_acquire);
        if (head - tail >= (uint64_t)pipe->cap &&
            atomic_load_explicit(&pipe->stop_flag, memory_order_acquire) == 0u) {
            pthread_cond_wait(&pipe->cv_not_full, &pipe->mu);
        }
        pthread_mutex_unlock(&pipe->mu);
        if (atomic_load_explicit(&pipe->stop_flag, memory_order_acquire) != 0u) {
            return Q4_ENGRAM_ASYNC_ERR_CANCELLED;
        }
    }

    pipe->ring[head & pipe->mask] = item;
    atomic_store_explicit(&pipe->head, head + 1ULL, memory_order_seq_cst);

    if (atomic_load_explicit(&pipe->consumer_sleeping, memory_order_seq_cst) != 0u ||
        (item.flags & HP_FLAG_FLUSH) != 0u) {
        pthread_mutex_lock(&pipe->mu);
        pthread_cond_signal(&pipe->cv_not_empty);
        pthread_mutex_unlock(&pipe->mu);
    }
    return Q4_ENGRAM_ASYNC_OK;
}

int q4_hetero_pipe_push_token(q4_hetero_token_pipe_t *pipe,
                              int32_t token_id,
                              int32_t t_m2,
                              int32_t t_m1,
                              bool trigger_ple_lookahead) {
    if (!pipe) return Q4_ENGRAM_ASYNC_ERR_INVALID;
    hp_item_t it;
    it.token_id = token_id;
    it.t_m2     = t_m2;
    it.t_m1     = t_m1;
    it.flags    = trigger_ple_lookahead ? HP_FLAG_PLE : 0u;
    int rc = hp_enqueue(pipe, it);
    if (rc == Q4_ENGRAM_ASYNC_OK) {
        atomic_fetch_add_explicit(&pipe->stat_pushed, 1ULL, memory_order_relaxed);
    }
    return rc;
}

int q4_hetero_pipe_flush(q4_hetero_token_pipe_t *pipe) {
    if (!pipe) return Q4_ENGRAM_ASYNC_ERR_INVALID;
    hp_item_t barrier;
    memset(&barrier, 0, sizeof(barrier));
    barrier.flags = HP_FLAG_FLUSH;
    int rc = hp_enqueue(pipe, barrier);
    if (rc != Q4_ENGRAM_ASYNC_OK) return rc;

    const uint64_t target = atomic_load_explicit(&pipe->head, memory_order_acquire);
    pthread_mutex_lock(&pipe->mu);
    while (atomic_load_explicit(&pipe->completed_seq, memory_order_acquire) < target &&
           atomic_load_explicit(&pipe->stop_flag, memory_order_acquire) == 0u) {
        pthread_cond_signal(&pipe->cv_not_empty);
        pthread_cond_wait(&pipe->cv_drained, &pipe->mu);
    }
    pthread_mutex_unlock(&pipe->mu);
    return Q4_ENGRAM_ASYNC_OK;
}

uint64_t q4_hetero_pipe_last_ple_ticket(const q4_hetero_token_pipe_t *pipe) {
    if (!pipe) return 0ULL;
    return atomic_load_explicit(&pipe->last_ple_ticket, memory_order_acquire);
}

void q4_hetero_pipe_get_stats(const q4_hetero_token_pipe_t *pipe, q4_hetero_pipe_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!pipe) return;
    out->tokens_pushed        = atomic_load_explicit(&pipe->stat_pushed, memory_order_relaxed);
    out->tokens_processed     = atomic_load_explicit(&pipe->stat_processed, memory_order_relaxed);
    out->text_chunks_emitted  = atomic_load_explicit(&pipe->stat_chunks, memory_order_relaxed);
    out->utf8_bytes_emitted   = atomic_load_explicit(&pipe->stat_utf8_bytes, memory_order_relaxed);
    out->ple_lookaheads_fired = atomic_load_explicit(&pipe->stat_ple_fired, memory_order_relaxed);
    out->ring_full_waits      = atomic_load_explicit(&pipe->stat_full_waits, memory_order_relaxed);
}

int32_t q4_hetero_sample_and_overlap(const float *logits,
                                     size_t vocab,
                                     const uint64_t *allowed_mask,
                                     const struct q4_sample_params *params,
                                     const int32_t *recent,
                                     size_t n_recent,
                                     struct q4_rng *rng,
                                     int32_t t_m2,
                                     int32_t t_m1,
                                     q4_engram_async_t *engram_async,
                                     uint64_t *out_ple_ticket,
                                     q4_hetero_token_pipe_t *pipe) {
    if (out_ple_ticket) *out_ple_ticket = 0ULL;
    const int32_t tok = q4_sample_token_masked(logits, vocab, allowed_mask, params,
                                               recent, n_recent, rng);
    if (engram_async && out_ple_ticket && tok >= 0) {
        (void)q4_engram_async_submit_speculative(engram_async, t_m2, t_m1, &tok, 1u, out_ple_ticket);
    }
    if (pipe) {
        (void)q4_hetero_pipe_push_token(pipe, tok, t_m2, t_m1,
                                        (engram_async != NULL && out_ple_ticket == NULL));
    }
    return tok;
}
