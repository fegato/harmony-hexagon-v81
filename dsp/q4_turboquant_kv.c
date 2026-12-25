/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * dsp/q4_turboquant_kv.c - Harmony V8 RoPE-Isolated FWHT-64 Deterministic
 *                          Lloyd-Max TurboQuant KV (TQ-K4V4 / TQ-K4V3 / TQ-K3V3,
 *                          ZERO 1-bit QJL) + Compressed QSA R=4 Indexer
 *                          (INT8_G128 & TQ-4b)
 *
 * Pure standalone ISO C11 + Hexagon v79/v81/v85 HVX implementation:
 *   - Zero heap allocations, zero mutable global state (100% thread-safe).
 *   - Hexagon HVX hot paths use vlut16, vdeal(-4) Sylvester FWHT-64, vshuff,
 *     vmpy.h, and vrmpy.b while strictly obeying the 4-hazard silicon contract:
 *       * ZERO inner-loop HVX stack spills (allocframe << 0xF80)
 *       * ZERO live .qf32/.qf16 across branches, vror, vdeal, vshuff, or stores
 *       * ZERO <v81 .cur->.qf32 spill hazards
 *       * ZERO raw 0x5082 qf16 traps & ZERO banned -mhvx-ieee-fp .sf ops
 *   - Host ARM64 / x86-64 builds compile cleanly under -std=c11 -Wall -Wextra
 *     -Werror -Wpedantic with PER_TU_ARM64_BASE_C_ISA_LEAKS=0.
 */
#include "q4_turboquant_kv.h"

#include <float.h>
#include <math.h>
#include <string.h>

#if defined(__hexagon__) && defined(__HVX__) && (__HVX_LENGTH__ == 128)
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#define Q4_TQ_USE_HVX 1
#else
#define Q4_TQ_USE_HVX 0
#endif

/* =========================================================================
 * 1. Exact Optimal Gaussian N(0,1) Lloyd-Max Tables (Max 1960)
 *    - 4-bit (16 levels): MSE = 0.0095010080, SQNR = 20.2223 dB
 *    - 3-bit ( 8 levels): MSE = 0.0345477608, SQNR = 14.6158 dB
 * ========================================================================= */

static const float k_tq_lloyd4_c[16] = {
    -2.73258957f, -2.06901723f, -1.61804639f, -1.25623120f,
    -0.94234046f, -0.65675912f, -0.38804830f, -0.12839503f,
     0.12839503f,  0.38804830f,  0.65675912f,  0.94234046f,
     1.25623120f,  1.61804639f,  2.06901723f,  2.73258957f
};

static const float k_tq_lloyd4_pos_t[7] = {
    0.25822166f, 0.52240371f, 0.79954979f, 1.09928583f,
    1.43713879f, 1.84353181f, 2.40080340f
};

static const float k_tq_lloyd3_c[8] = {
    -2.15194570f, -1.34390928f, -0.75600528f, -0.24509418f,
     0.24509418f,  0.75600528f,  1.34390928f,  2.15194570f
};

static const float k_tq_lloyd3_pos_t[3] = {
    0.50054973f, 1.04995728f, 1.74792749f
};

const float *q4_tq_lloyd4_centroids(void) {
    return k_tq_lloyd4_c;
}

const float *q4_tq_lloyd3_centroids(void) {
    return k_tq_lloyd3_c;
}

/* =========================================================================
 * 2. Exact Non-FTZ IEEE-754 FP16 / BF16 & Safe Math Helpers
 * ========================================================================= */

static inline int tq_f32_is_nonfinite(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    return ((u & 0x7F800000u) == 0x7F800000u) ? 1 : 0;
}

static inline int tq_f16_is_nonfinite(uint16_t h) {
    return ((h & 0x7C00u) == 0x7C00u) ? 1 : 0;
}

static inline int tq_buf_has_nonfinite(const float *x, uint32_t n) {
    uint32_t bad = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t u = 0u;
        memcpy(&u, x + i, sizeof(u));
        bad |= ((u & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;
    }
    return (int)bad;
}

float q4_tq_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (uint32_t)((h >> 10) & 0x1Fu);
    const uint32_t man  = (uint32_t)(h & 0x3FFu);
    uint32_t u = 0u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (man << 13);
    } else if (exp5 == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            const uint32_t scale_u = 0x33800000u; /* 2^-24 exact */
            float scale_f = 0.0f;
            memcpy(&scale_f, &scale_u, sizeof(scale_f));
            float mag = (float)man * scale_f;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t q4_tq_f32_to_f16(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp8 = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp8 == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? ((mant >> 13) | 1u) : 0u));
    }
    int32_t exp = (int32_t)exp8 - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        const uint32_t rb  = 1u << (shift - 1u);
        uint32_t m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > rb || (rem == rb && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu); /* Clamp finite overflow to max finite FP16 */
    }
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x0400u) {
            m = 0u;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

float q4_tq_bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t q4_tq_f32_to_bf16(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

/* Overflow/underflow-safe RMS computation over finite x[0..n-1]. */
static float tq_safe_rms_f32(const float *x, uint32_t n) {
    float amax = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    if (amax < Q4_TQ_SUBNORMAL_FLOOR) {
        return 0.0f;
    }
    const float inv_a = 1.0f / amax;
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double v = (double)(x[i] * inv_a);
        sum_sq += v * v;
    }
    float rms = (float)((double)amax * sqrt(sum_sq / (double)n));
    if (tq_f32_is_nonfinite(rms) || rms < Q4_TQ_SUBNORMAL_FLOOR) {
        return 0.0f;
    }
    return rms;
}

static inline uint8_t tq_quant_scalar_4b(float z) {
    const float az = fabsf(z);
    uint32_t bin = 0u;
    bin += (az >= k_tq_lloyd4_pos_t[0]) ? 1u : 0u;
    bin += (az >= k_tq_lloyd4_pos_t[1]) ? 1u : 0u;
    bin += (az >= k_tq_lloyd4_pos_t[2]) ? 1u : 0u;
    bin += (az >= k_tq_lloyd4_pos_t[3]) ? 1u : 0u;
    bin += (az >= k_tq_lloyd4_pos_t[4]) ? 1u : 0u;
    bin += (az >= k_tq_lloyd4_pos_t[5]) ? 1u : 0u;
    bin += (az >= k_tq_lloyd4_pos_t[6]) ? 1u : 0u;
    return (z < 0.0f) ? (uint8_t)(7u - bin) : (uint8_t)(8u + bin);
}

static inline uint8_t tq_quant_scalar_3b(float z) {
    const float az = fabsf(z);
    uint32_t bin = 0u;
    bin += (az >= k_tq_lloyd3_pos_t[0]) ? 1u : 0u;
    bin += (az >= k_tq_lloyd3_pos_t[1]) ? 1u : 0u;
    bin += (az >= k_tq_lloyd3_pos_t[2]) ? 1u : 0u;
    return (z < 0.0f) ? (uint8_t)(3u - bin) : (uint8_t)(4u + bin);
}

static inline int16_t tq_round_clamp_i16(float v, int32_t lim) {
    float r = (v >= 0.0f) ? (v + 0.5f) : (v - 0.5f);
    if (r > (float)lim) return (int16_t)lim;
    if (r < -(float)lim) return (int16_t)(-lim);
    return (int16_t)(int32_t)r;
}

static inline int8_t tq_round_clamp_i8(float v) {
    float r = (v >= 0.0f) ? (v + 0.5f) : (v - 0.5f);
    if (r > 127.0f) return (int8_t)127;
    if (r < -127.0f) return (int8_t)(-127);
    return (int8_t)(int32_t)r;
}

/* =========================================================================
 * 3. Hexagon v79/v81/v85 HVX Vector Primitives (4-Hazard Clean!)
 * ========================================================================= */

#if Q4_TQ_USE_HVX

/* Q12 (centroid * 4096) vlut16 tables: 64 halfwords (128 B) with even/odd &
 * lower/upper bank duplication matching verified Hexagon vlut16(Vu.b, Vv.h, 0).
 * Max |c_q12| = 11193; with Q11 query (max 2048), 64*11193*2048 = 1.467e9 < INT32_MAX. */
static const int16_t k_hvx_lloyd4_q12_lut[64] __attribute__((aligned(128))) = {
    -11193, -11193,  -8475,  -8475,  -6628,  -6628,  -5146,  -5146,
     -3860,  -3860,  -2690,  -2690,  -1589,  -1589,   -526,   -526,
       526,    526,   1589,   1589,   2690,   2690,   3860,   3860,
      5146,   5146,   6628,   6628,   8475,   8475,  11193,  11193,
    -11193, -11193,  -8475,  -8475,  -6628,  -6628,  -5146,  -5146,
     -3860,  -3860,  -2690,  -2690,  -1589,  -1589,   -526,   -526,
       526,    526,   1589,   1589,   2690,   2690,   3860,   3860,
      5146,   5146,   6628,   6628,   8475,   8475,  11193,  11193
};

static const int16_t k_hvx_lloyd3_q12_lut[64] __attribute__((aligned(128))) = {
     -8814,  -8814,  -5505,  -5505,  -3097,  -3097,  -1004,  -1004,
      1004,   1004,   3097,   3097,   5505,   5505,   8814,   8814,
         0,      0,      0,      0,      0,      0,      0,      0,
         0,      0,      0,      0,      0,      0,      0,      0,
     -8814,  -8814,  -5505,  -5505,  -3097,  -3097,  -1004,  -1004,
      1004,   1004,   3097,   3097,   5505,   5505,   8814,   8814,
         0,      0,      0,      0,      0,      0,      0,      0,
         0,      0,      0,      0,      0,      0,      0,      0
};

/* Constant byte masks for branchless 3-bit 2+1 bitplane HVX unpack */
static const uint8_t k_hvx_v3_lomask[128] __attribute__((aligned(128))) = {
    0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01, 0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
    0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01, 0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
    0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02, 0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02,
    0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02, 0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02,
    0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04, 0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04,
    0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04, 0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x04,
    0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08, 0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,
    0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08, 0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08
};

static const uint8_t k_hvx_v3_himask[128] __attribute__((aligned(128))) = {
    0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10, 0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,
    0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10, 0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,
    0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20, 0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,
    0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20, 0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40, 0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40, 0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
    0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,
    0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80
};

static inline HVX_Vector tq_vsplat_f32(float f) {
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    return Q6_V_vsplat_R((int32_t)bits);
}

static inline HVX_Vector tq_vload_u(const void *p) {
    HVX_Vector v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void tq_vstore_u(void *p, HVX_Vector v) {
    memcpy(p, &v, sizeof(v));
}

static inline HVX_Vector tq_vadd_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}

static inline HVX_Vector tq_vsub_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}

static inline HVX_Vector tq_vmul_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

static inline HVX_Vector tq_vfma_sf(HVX_Vector acc_sf, HVX_Vector a_sf, HVX_Vector b_sf) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(a_sf, b_sf), acc_sf));
}

/* Exact 6-stage cyclic vdeal(-4) Sylvester FWHT-64 on (va, vb) with final scale.
 * Zero live .qf32 across vdeal/branches/stores! */
static inline void tq_hvx_fwht64_pair_scaled(HVX_Vector *va_io, HVX_Vector *vb_io, HVX_Vector vscale) {
    HVX_Vector va = *va_io;
    HVX_Vector vb = *vb_io;
    for (int s = 0; s < 6; ++s) {
        HVX_Vector t0 = tq_vadd_sf(va, vb);
        HVX_Vector t1 = tq_vsub_sf(va, vb);
        HVX_VectorPair p = Q6_W_vdeal_VVR(t1, t0, -4);
        va = Q6_V_lo_W(p);
        vb = Q6_V_hi_W(p);
    }
    *va_io = tq_vmul_sf(va, vscale);
    *vb_io = tq_vmul_sf(vb, vscale);
}

/* Flat hardware-loop FWHT-64 over n_blocks contiguous 64-float blocks (0 spills!). */
static __attribute__((noinline)) void tq_hvx_fwht64_blocks(float *dst, const float *src, uint32_t n_blocks) {
    const HVX_Vector vs8 = Q6_V_vsplat_R(0x3E000000); /* 0.125f = 1/sqrt(64) exact */
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        HVX_Vector va = tq_vload_u(src + (size_t)b * 64u + 0u);
        HVX_Vector vb = tq_vload_u(src + (size_t)b * 64u + 32u);
        tq_hvx_fwht64_pair_scaled(&va, &vb, vs8);
        tq_vstore_u(dst + (size_t)b * 64u + 0u, va);
        tq_vstore_u(dst + (size_t)b * 64u + 32u, vb);
    }
}

/* Branchless HVX unpack of 96-byte 2+1 bitplane 3-bit vector (bytes 0..63=lo2,
 * bytes 64..95=hi1) into v_lo[128] & v_hi[128] byte indices in [0..7]. */
static inline void tq_hvx_unpack_3b_256(HVX_Vector v_raw,
                                        HVX_Vector *out_v_lo,
                                        HVX_Vector *out_v_hi) {
    const HVX_Vector v_m3    = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_four  = Q6_Vb_vsplat_R(0x04);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_lmask = *(const HVX_Vector *)k_hvx_v3_lomask;
    const HVX_Vector v_hmask = *(const HVX_Vector *)k_hvx_v3_himask;
    const HVX_VectorPred q32 = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);

    /* Unpack low 2 bits from bytes 0..63 into v_lo_2b[0..127] and v_hi_2b[0..127] */
    HVX_Vector u0 = Q6_V_vand_VV(v_raw, v_m3);
    HVX_Vector u1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_raw, 2), v_m3);
    HVX_Vector w0 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_raw, 4), v_m3);
    HVX_Vector w1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_raw, 6), v_m3);

    HVX_Vector v_lo_2b = Q6_V_vmux_QVV(q64, u0, Q6_V_vror_VR(u1, 64));
    HVX_Vector v_hi_2b = Q6_V_vmux_QVV(q64, w0, Q6_V_vror_VR(w1, 64));

    /* Replicate bytes 64..95 (p_hi1[0..31]) across all 4 quarters [0..31, 32..63, 64..95, 96..127] */
    HVX_Vector h0  = Q6_V_vror_VR(v_raw, 64);
    HVX_Vector h1  = Q6_V_vror_VR(h0, 96);
    HVX_Vector h01 = Q6_V_vmux_QVV(q32, h0, h1);
    HVX_Vector hrep = Q6_V_vmux_QVV(q64, h01, Q6_V_vror_VR(h01, 64));

    HVX_VectorPred q_lo = Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(hrep, v_lmask), v_lmask);
    HVX_VectorPred q_hi = Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(hrep, v_hmask), v_hmask);

    *out_v_lo = Q6_V_vor_VV(v_lo_2b, Q6_V_vmux_QVV(q_lo, v_four, v_zero));
    *out_v_hi = Q6_V_vor_VV(v_hi_2b, Q6_V_vmux_QVV(q_hi, v_four, v_zero));
}

/* Zero-overread 96-byte load into HVX vector (reads strictly 24 x uint32_t = 96 B). */
static __attribute__((noinline)) HVX_Vector tq_hvx_load_96b_safe(const uint8_t *p96) {
    HVX_Vector v = Q6_V_vzero();
    for (uint32_t i = 0u; i < 24u; ++i) {
        uint32_t w = 0u;
        memcpy(&w, p96 + i * 4u, sizeof(w));
        v = Q6_Vw_vinsert_VwR(v, (int32_t)w);
        v = Q6_V_vror_VR(v, 4);
    }
    /* After 24 inserts at lane 0 + ror(4), bytes 0..95 sit at bytes 32..127; ror(32) aligns to 0..95 */
    return Q6_V_vror_VR(v, 32);
}

/* Pure integer HVX Q.K dot for one 4-bit K head (136 B >= 128 B -> always 100% in-bounds!).
 * 0 inverse FWHT, 0 .qf32, 0 spills, 100% int32 overflow-free! */
static inline float tq_hvx_dot_k4_one(const q4_tq_k4_head_t *k,
                                      HVX_Vector v_lut4,
                                      HVX_Vector v_qle,
                                      HVX_Vector v_qlo,
                                      HVX_Vector v_qhe,
                                      HVX_Vector v_qho,
                                      const float q_blk_scale[4],
                                      float attn_scale) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_raw = tq_vload_u(k->q);
    HVX_Vector v_lo  = Q6_V_vand_VV(v_raw, v_m0f);
    HVX_Vector v_hi  = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_raw, 4), v_m0f);

    HVX_VectorPair wl = Q6_Wh_vlut16_VbVhR(v_lo, v_lut4, 0);
    HVX_VectorPair wh = Q6_Wh_vlut16_VbVhR(v_hi, v_lut4, 0);

    HVX_VectorPair acc = Q6_Ww_vmpy_VhVh(Q6_V_lo_W(wl), v_qle);
    acc = Q6_Ww_vmpyacc_WwVhVh(acc, Q6_V_hi_W(wl), v_qlo);
    acc = Q6_Ww_vmpyacc_WwVhVh(acc, Q6_V_lo_W(wh), v_qhe);
    acc = Q6_Ww_vmpyacc_WwVhVh(acc, Q6_V_hi_W(wh), v_qho);

    HVX_Vector s = Q6_Vw_vadd_VwVw(Q6_V_lo_W(acc), Q6_V_hi_W(acc));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 4));

    const int32_t d0 = Q6_R_vextract_VR(s, 0);
    const int32_t d1 = Q6_R_vextract_VR(s, 32);
    const int32_t d2 = Q6_R_vextract_VR(s, 64);
    const int32_t d3 = Q6_R_vextract_VR(s, 96);

    float dot = (float)d0 * q_blk_scale[0] * q4_tq_f16_to_f32(k->scale_f16[0])
              + (float)d1 * q_blk_scale[1] * q4_tq_f16_to_f32(k->scale_f16[1])
              + (float)d2 * q_blk_scale[2] * q4_tq_f16_to_f32(k->scale_f16[2])
              + (float)d3 * q_blk_scale[3] * q4_tq_f16_to_f32(k->scale_f16[3]);
    return dot * attn_scale;
}

static __attribute__((noinline)) void tq_hvx_score_k4_loop(
        const q4_tq_q_prep_t *q_prep,
        const q4_tq_k4_head_t *k_cache,
        const uint32_t *sel_pos,
        uint32_t n_toks,
        float attn_scale,
        float *out_scores) {
    const HVX_Vector v_lut4 = *(const HVX_Vector *)k_hvx_lloyd4_q12_lut;
    const HVX_Vector v_qle  = tq_vload_u(q_prep->q_lo_even);
    const HVX_Vector v_qlo  = tq_vload_u(q_prep->q_lo_odd);
    const HVX_Vector v_qhe  = tq_vload_u(q_prep->q_hi_even);
    const HVX_Vector v_qho  = tq_vload_u(q_prep->q_hi_odd);

    if (!sel_pos) {
        for (uint32_t j = 0u; j < n_toks; ++j) {
            out_scores[j] = tq_hvx_dot_k4_one(&k_cache[j], v_lut4, v_qle, v_qlo, v_qhe, v_qho,
                                              q_prep->q_blk_scale, attn_scale);
        }
    } else {
        for (uint32_t j = 0u; j < n_toks; ++j) {
            out_scores[j] = tq_hvx_dot_k4_one(&k_cache[sel_pos[j]], v_lut4, v_qle, v_qlo, v_qhe, v_qho,
                                              q_prep->q_blk_scale, attn_scale);
        }
    }
}

/* Pure integer HVX Q.K dot for one 3-bit K head (104 B; caller supplies bounds-safe v_raw). */
static inline float tq_hvx_dot_k3_vraw(HVX_Vector v_raw,
                                       const uint16_t scale_f16[4],
                                       HVX_Vector v_lut3,
                                       HVX_Vector v_qle,
                                       HVX_Vector v_qlo,
                                       HVX_Vector v_qhe,
                                       HVX_Vector v_qho,
                                       const float q_blk_scale[4],
                                       float attn_scale) {
    HVX_Vector v_lo, v_hi;
    tq_hvx_unpack_3b_256(v_raw, &v_lo, &v_hi);

    HVX_VectorPair wl = Q6_Wh_vlut16_VbVhR(v_lo, v_lut3, 0);
    HVX_VectorPair wh = Q6_Wh_vlut16_VbVhR(v_hi, v_lut3, 0);

    HVX_VectorPair acc = Q6_Ww_vmpy_VhVh(Q6_V_lo_W(wl), v_qle);
    acc = Q6_Ww_vmpyacc_WwVhVh(acc, Q6_V_hi_W(wl), v_qlo);
    acc = Q6_Ww_vmpyacc_WwVhVh(acc, Q6_V_lo_W(wh), v_qhe);
    acc = Q6_Ww_vmpyacc_WwVhVh(acc, Q6_V_hi_W(wh), v_qho);

    HVX_Vector s = Q6_Vw_vadd_VwVw(Q6_V_lo_W(acc), Q6_V_hi_W(acc));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 4));

    const int32_t d0 = Q6_R_vextract_VR(s, 0);
    const int32_t d1 = Q6_R_vextract_VR(s, 32);
    const int32_t d2 = Q6_R_vextract_VR(s, 64);
    const int32_t d3 = Q6_R_vextract_VR(s, 96);

    float dot = (float)d0 * q_blk_scale[0] * q4_tq_f16_to_f32(scale_f16[0])
              + (float)d1 * q_blk_scale[1] * q4_tq_f16_to_f32(scale_f16[1])
              + (float)d2 * q_blk_scale[2] * q4_tq_f16_to_f32(scale_f16[2])
              + (float)d3 * q_blk_scale[3] * q4_tq_f16_to_f32(scale_f16[3]);
    return dot * attn_scale;
}

/* Flat branchless dense K3 scorer for interior tokens (pos + 1 < cache_cap guaranteed). */
static __attribute__((noinline)) void tq_hvx_score_k3_dense_fast(
        const q4_tq_q_prep_t *q_prep,
        const q4_tq_k3_head_t *k_cache,
        uint32_t n_fast,
        float attn_scale,
        float *out_scores) {
    const HVX_Vector v_lut3 = *(const HVX_Vector *)k_hvx_lloyd3_q12_lut;
    const HVX_Vector v_qle  = tq_vload_u(q_prep->q_lo_even);
    const HVX_Vector v_qlo  = tq_vload_u(q_prep->q_lo_odd);
    const HVX_Vector v_qhe  = tq_vload_u(q_prep->q_hi_even);
    const HVX_Vector v_qho  = tq_vload_u(q_prep->q_hi_odd);

    for (uint32_t j = 0u; j < n_fast; ++j) {
        out_scores[j] = tq_hvx_dot_k3_vraw(tq_vload_u(k_cache[j].q), k_cache[j].scale_f16, v_lut3,
                                           v_qle, v_qlo, v_qhe, v_qho,
                                           q_prep->q_blk_scale, attn_scale);
    }
}

static __attribute__((noinline)) float tq_hvx_score_k3_one_vraw(
        const q4_tq_q_prep_t *q_prep,
        HVX_Vector v_raw,
        const uint16_t scale_f16[4],
        float attn_scale) {
    const HVX_Vector v_lut3 = *(const HVX_Vector *)k_hvx_lloyd3_q12_lut;
    const HVX_Vector v_qle  = tq_vload_u(q_prep->q_lo_even);
    const HVX_Vector v_qlo  = tq_vload_u(q_prep->q_lo_odd);
    const HVX_Vector v_qhe  = tq_vload_u(q_prep->q_hi_even);
    const HVX_Vector v_qho  = tq_vload_u(q_prep->q_hi_odd);
    return tq_hvx_dot_k3_vraw(v_raw, scale_f16, v_lut3, v_qle, v_qlo, v_qhe, v_qho,
                              q_prep->q_blk_scale, attn_scale);
}

static __attribute__((noinline)) void tq_hvx_score_k3_loop(
        const q4_tq_q_prep_t *q_prep,
        const q4_tq_k3_head_t *k_cache,
        const uint32_t *sel_pos,
        uint32_t n_toks,
        uint32_t cache_cap,
        float attn_scale,
        float *out_scores) {
    if (!sel_pos) {
        const uint32_t n_fast = (n_toks < cache_cap) ? n_toks : (cache_cap - 1u);
        if (n_fast > 0u) {
            tq_hvx_score_k3_dense_fast(q_prep, k_cache, n_fast, attn_scale, out_scores);
        }
        if (n_fast < n_toks) {
            out_scores[n_fast] = tq_hvx_score_k3_one_vraw(
                q_prep, tq_hvx_load_96b_safe(k_cache[n_fast].q),
                k_cache[n_fast].scale_f16, attn_scale);
        }
        return;
    }
    for (uint32_t j = 0u; j < n_toks; ++j) {
        const uint32_t pos = sel_pos[j];
        HVX_Vector v_raw = (pos + 1u < cache_cap)
                               ? tq_vload_u(k_cache[pos].q)
                               : tq_hvx_load_96b_safe(k_cache[pos].q);
        out_scores[j] = tq_hvx_score_k3_one_vraw(q_prep, v_raw, k_cache[pos].scale_f16, attn_scale);
    }
}

/* Accumulate P.V into 8 vlut16+vsxt-interleaved FP32 vectors o_acc[0..7]
 * (0 per-token vshuff, 0 per-token inverse FWHT, 0 HVX spills!). */
static __attribute__((noinline)) void tq_hvx_pv_v4_accum_tile(
        HVX_Vector o_acc[8],
        const float *weights,
        const q4_tq_v4_head_t *v_cache,
        const uint32_t *sel_pos,
        uint32_t n_toks) {
    const HVX_Vector v_lut4 = *(const HVX_Vector *)k_hvx_lloyd4_q12_lut;
    const HVX_Vector v_m0f  = Q6_Vb_vsplat_R(0x0F);
    const HVX_VectorPred q_lo16 = Q6_Q_vsetq_R(64); /* first 16 floats (64 bytes) */
    const float inv4096 = 1.0f / 4096.0f;

    HVX_Vector o0 = o_acc[0], o1 = o_acc[1], o2 = o_acc[2], o3 = o_acc[3];
    HVX_Vector o4 = o_acc[4], o5 = o_acc[5], o6 = o_acc[6], o7 = o_acc[7];

    for (uint32_t j = 0u; j < n_toks; ++j) {
        const uint32_t pos = sel_pos ? sel_pos[j] : j;
        const q4_tq_v4_head_t *vh = &v_cache[pos];
        const float w = weights[j] * inv4096;
        const HVX_Vector vw0 = tq_vsplat_f32(w * q4_tq_f16_to_f32(vh->scale_f16[0]));
        const HVX_Vector vw1 = tq_vsplat_f32(w * q4_tq_f16_to_f32(vh->scale_f16[1]));
        const HVX_Vector vw  = Q6_V_vmux_QVV(q_lo16, vw0, vw1);

        /* sizeof(q4_tq_v4_head_t) == 132 >= 128 -> always 100% in-bounds! */
        HVX_Vector v_raw = tq_vload_u(vh->q);
        HVX_Vector v_lo  = Q6_V_vand_VV(v_raw, v_m0f);
        HVX_Vector v_hi  = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_raw, 4), v_m0f);

        HVX_VectorPair wl = Q6_Wh_vlut16_VbVhR(v_lo, v_lut4, 0);
        HVX_VectorPair s0 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(wl));
        HVX_VectorPair s1 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(wl));
        o0 = tq_vfma_sf(o0, Q6_Vsf_equals_Vw(Q6_V_lo_W(s0)), vw);
        o1 = tq_vfma_sf(o1, Q6_Vsf_equals_Vw(Q6_V_hi_W(s0)), vw);
        o2 = tq_vfma_sf(o2, Q6_Vsf_equals_Vw(Q6_V_lo_W(s1)), vw);
        o3 = tq_vfma_sf(o3, Q6_Vsf_equals_Vw(Q6_V_hi_W(s1)), vw);

        HVX_VectorPair wh = Q6_Wh_vlut16_VbVhR(v_hi, v_lut4, 0);
        HVX_VectorPair s2 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(wh));
        HVX_VectorPair s3 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(wh));
        o4 = tq_vfma_sf(o4, Q6_Vsf_equals_Vw(Q6_V_lo_W(s2)), vw);
        o5 = tq_vfma_sf(o5, Q6_Vsf_equals_Vw(Q6_V_hi_W(s2)), vw);
        o6 = tq_vfma_sf(o6, Q6_Vsf_equals_Vw(Q6_V_lo_W(s3)), vw);
        o7 = tq_vfma_sf(o7, Q6_Vsf_equals_Vw(Q6_V_hi_W(s3)), vw);
    }

    o_acc[0] = o0; o_acc[1] = o1; o_acc[2] = o2; o_acc[3] = o3;
    o_acc[4] = o4; o_acc[5] = o5; o_acc[6] = o6; o_acc[7] = o7;
}

/* Branchless single-token V3 accumulation from pre-loaded v_raw (0 branches, 0 spills!). */
static __attribute__((noinline)) void tq_hvx_pv_v3_accum_vraw(
        HVX_Vector o_acc[8],
        HVX_Vector v_raw,
        float w0,
        float w1) {
    const HVX_Vector v_lut3 = *(const HVX_Vector *)k_hvx_lloyd3_q12_lut;
    const HVX_VectorPred q_lo16 = Q6_Q_vsetq_R(64);
    const HVX_Vector vw0 = tq_vsplat_f32(w0);
    const HVX_Vector vw1 = tq_vsplat_f32(w1);
    const HVX_Vector vw  = Q6_V_vmux_QVV(q_lo16, vw0, vw1);

    HVX_Vector v_lo, v_hi;
    tq_hvx_unpack_3b_256(v_raw, &v_lo, &v_hi);

    HVX_VectorPair wl = Q6_Wh_vlut16_VbVhR(v_lo, v_lut3, 0);
    HVX_VectorPair s0 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(wl));
    HVX_VectorPair s1 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(wl));
    o_acc[0] = tq_vfma_sf(o_acc[0], Q6_Vsf_equals_Vw(Q6_V_lo_W(s0)), vw);
    o_acc[1] = tq_vfma_sf(o_acc[1], Q6_Vsf_equals_Vw(Q6_V_hi_W(s0)), vw);
    o_acc[2] = tq_vfma_sf(o_acc[2], Q6_Vsf_equals_Vw(Q6_V_lo_W(s1)), vw);
    o_acc[3] = tq_vfma_sf(o_acc[3], Q6_Vsf_equals_Vw(Q6_V_hi_W(s1)), vw);

    HVX_VectorPair wh = Q6_Wh_vlut16_VbVhR(v_hi, v_lut3, 0);
    HVX_VectorPair s2 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(wh));
    HVX_VectorPair s3 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(wh));
    o_acc[4] = tq_vfma_sf(o_acc[4], Q6_Vsf_equals_Vw(Q6_V_lo_W(s2)), vw);
    o_acc[5] = tq_vfma_sf(o_acc[5], Q6_Vsf_equals_Vw(Q6_V_hi_W(s2)), vw);
    o_acc[6] = tq_vfma_sf(o_acc[6], Q6_Vsf_equals_Vw(Q6_V_lo_W(s3)), vw);
    o_acc[7] = tq_vfma_sf(o_acc[7], Q6_Vsf_equals_Vw(Q6_V_hi_W(s3)), vw);
}

/* Flat branchless dense V3 accumulation for interior tokens (pos + 1 < cache_cap guaranteed). */
static __attribute__((noinline)) void tq_hvx_pv_v3_dense_fast(
        HVX_Vector o_acc[8],
        const float *weights,
        const q4_tq_v3_head_t *v_cache,
        uint32_t n_fast) {
    const HVX_Vector v_lut3 = *(const HVX_Vector *)k_hvx_lloyd3_q12_lut;
    const HVX_VectorPred q_lo16 = Q6_Q_vsetq_R(64);
    const float inv4096 = 1.0f / 4096.0f;

    HVX_Vector o0 = o_acc[0], o1 = o_acc[1], o2 = o_acc[2], o3 = o_acc[3];
    HVX_Vector o4 = o_acc[4], o5 = o_acc[5], o6 = o_acc[6], o7 = o_acc[7];

    for (uint32_t j = 0u; j < n_fast; ++j) {
        const q4_tq_v3_head_t *vh = &v_cache[j];
        const float w = weights[j] * inv4096;
        const HVX_Vector vw0 = tq_vsplat_f32(w * q4_tq_f16_to_f32(vh->scale_f16[0]));
        const HVX_Vector vw1 = tq_vsplat_f32(w * q4_tq_f16_to_f32(vh->scale_f16[1]));
        const HVX_Vector vw  = Q6_V_vmux_QVV(q_lo16, vw0, vw1);

        HVX_Vector v_lo, v_hi;
        tq_hvx_unpack_3b_256(tq_vload_u(vh->q), &v_lo, &v_hi);

        HVX_VectorPair wl = Q6_Wh_vlut16_VbVhR(v_lo, v_lut3, 0);
        HVX_VectorPair s0 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(wl));
        HVX_VectorPair s1 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(wl));
        o0 = tq_vfma_sf(o0, Q6_Vsf_equals_Vw(Q6_V_lo_W(s0)), vw);
        o1 = tq_vfma_sf(o1, Q6_Vsf_equals_Vw(Q6_V_hi_W(s0)), vw);
        o2 = tq_vfma_sf(o2, Q6_Vsf_equals_Vw(Q6_V_lo_W(s1)), vw);
        o3 = tq_vfma_sf(o3, Q6_Vsf_equals_Vw(Q6_V_hi_W(s1)), vw);

        HVX_VectorPair wh = Q6_Wh_vlut16_VbVhR(v_hi, v_lut3, 0);
        HVX_VectorPair s2 = Q6_Ww_vsxt_Vh(Q6_V_lo_W(wh));
        HVX_VectorPair s3 = Q6_Ww_vsxt_Vh(Q6_V_hi_W(wh));
        o4 = tq_vfma_sf(o4, Q6_Vsf_equals_Vw(Q6_V_lo_W(s2)), vw);
        o5 = tq_vfma_sf(o5, Q6_Vsf_equals_Vw(Q6_V_hi_W(s2)), vw);
        o6 = tq_vfma_sf(o6, Q6_Vsf_equals_Vw(Q6_V_lo_W(s3)), vw);
        o7 = tq_vfma_sf(o7, Q6_Vsf_equals_Vw(Q6_V_hi_W(s3)), vw);
    }

    o_acc[0] = o0; o_acc[1] = o1; o_acc[2] = o2; o_acc[3] = o3;
    o_acc[4] = o4; o_acc[5] = o5; o_acc[6] = o6; o_acc[7] = o7;
}

static __attribute__((noinline)) void tq_hvx_pv_v3_accum_tile(
        HVX_Vector o_acc[8],
        const float *weights,
        const q4_tq_v3_head_t *v_cache,
        const uint32_t *sel_pos,
        uint32_t n_toks,
        uint32_t cache_cap) {
    const float inv4096 = 1.0f / 4096.0f;
    if (!sel_pos) {
        const uint32_t n_fast = (n_toks < cache_cap) ? n_toks : (cache_cap - 1u);
        if (n_fast > 0u) {
            tq_hvx_pv_v3_dense_fast(o_acc, weights, v_cache, n_fast);
        }
        if (n_fast < n_toks) {
            const q4_tq_v3_head_t *vh = &v_cache[n_fast];
            const float w = weights[n_fast] * inv4096;
            tq_hvx_pv_v3_accum_vraw(o_acc, tq_hvx_load_96b_safe(vh->q),
                                    w * q4_tq_f16_to_f32(vh->scale_f16[0]),
                                    w * q4_tq_f16_to_f32(vh->scale_f16[1]));
        }
        return;
    }
    for (uint32_t j = 0u; j < n_toks; ++j) {
        const uint32_t pos = sel_pos[j];
        const q4_tq_v3_head_t *vh = &v_cache[pos];
        const float w = weights[j] * inv4096;
        HVX_Vector v_raw = (pos + 1u < cache_cap)
                               ? tq_vload_u(vh->q)
                               : tq_hvx_load_96b_safe(vh->q);
        tq_hvx_pv_v3_accum_vraw(o_acc, v_raw,
                                w * q4_tq_f16_to_f32(vh->scale_f16[0]),
                                w * q4_tq_f16_to_f32(vh->scale_f16[1]));
    }
}

static __attribute__((noinline)) void tq_hvx_scale_oacc8(HVX_Vector o_acc[8], float alpha) {
    const HVX_Vector va = tq_vsplat_f32(alpha);
    o_acc[0] = tq_vmul_sf(o_acc[0], va);
    o_acc[1] = tq_vmul_sf(o_acc[1], va);
    o_acc[2] = tq_vmul_sf(o_acc[2], va);
    o_acc[3] = tq_vmul_sf(o_acc[3], va);
    o_acc[4] = tq_vmul_sf(o_acc[4], va);
    o_acc[5] = tq_vmul_sf(o_acc[5], va);
    o_acc[6] = tq_vmul_sf(o_acc[6], va);
    o_acc[7] = tq_vmul_sf(o_acc[7], va);
}

/* Final ONCE-per-head un-interleave (8 vshuff) + 4x FWHT-64 + fused norm_scale! */
static __attribute__((noinline)) void tq_hvx_finalize_oacc8(const HVX_Vector o_acc[8],
                                                            float norm_scale,
                                                            float *out_o_256) {
    /* Un-interleave lo halves [blk0_lo, blk1_lo, blk2_lo, blk3_lo] */
    HVX_VectorPair pl0 = Q6_W_vshuff_VVR(o_acc[2], o_acc[0], -4);
    HVX_VectorPair pl1 = Q6_W_vshuff_VVR(o_acc[3], o_acc[1], -4);
    HVX_VectorPair ql0 = Q6_W_vshuff_VVR(Q6_V_lo_W(pl1), Q6_V_lo_W(pl0), -8);
    HVX_VectorPair ql1 = Q6_W_vshuff_VVR(Q6_V_hi_W(pl1), Q6_V_hi_W(pl0), -8);

    /* Un-interleave hi halves [blk0_hi, blk1_hi, blk2_hi, blk3_hi] */
    HVX_VectorPair ph0 = Q6_W_vshuff_VVR(o_acc[6], o_acc[4], -4);
    HVX_VectorPair ph1 = Q6_W_vshuff_VVR(o_acc[7], o_acc[5], -4);
    HVX_VectorPair qh0 = Q6_W_vshuff_VVR(Q6_V_lo_W(ph1), Q6_V_lo_W(ph0), -8);
    HVX_VectorPair qh1 = Q6_W_vshuff_VVR(Q6_V_hi_W(ph1), Q6_V_hi_W(ph0), -8);

    const HVX_Vector vscale = tq_vsplat_f32(norm_scale * 0.125f);

    HVX_Vector a0 = Q6_V_lo_W(ql0), b0 = Q6_V_lo_W(qh0);
    tq_hvx_fwht64_pair_scaled(&a0, &b0, vscale);
    tq_vstore_u(out_o_256 + 0u,  a0);
    tq_vstore_u(out_o_256 + 32u, b0);

    HVX_Vector a1 = Q6_V_hi_W(ql0), b1 = Q6_V_hi_W(qh0);
    tq_hvx_fwht64_pair_scaled(&a1, &b1, vscale);
    tq_vstore_u(out_o_256 + 64u, a1);
    tq_vstore_u(out_o_256 + 96u, b1);

    HVX_Vector a2 = Q6_V_lo_W(ql1), b2 = Q6_V_lo_W(qh1);
    tq_hvx_fwht64_pair_scaled(&a2, &b2, vscale);
    tq_vstore_u(out_o_256 + 128u, a2);
    tq_vstore_u(out_o_256 + 160u, b2);

    HVX_Vector a3 = Q6_V_hi_W(ql1), b3 = Q6_V_hi_W(qh1);
    tq_hvx_fwht64_pair_scaled(&a3, &b3, vscale);
    tq_vstore_u(out_o_256 + 192u, a3);
    tq_vstore_u(out_o_256 + 224u, b3);
}

/* Native HVX vrmpy.b QSA R=4 INT8_G128 indexer scorer (130 B/blk >= 128 B -> always in-bounds!). */
static __attribute__((noinline)) void tq_hvx_idx_score_int8_loop(
        const int8_t q_i8[128],
        float q_scale,
        const q4_tq_idx_int8_blk_t *blocks,
        uint32_t n_blocks,
        float *out_scores) {
    const HVX_Vector vq = tq_vload_u(q_i8);
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        HVX_Vector vk = tq_vload_u(blocks[b].q);
        HVX_Vector s  = Q6_Vw_vrmpy_VbVb(vq, vk);
        s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 64));
        s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 32));
        s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 16));
        s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 8));
        s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 4));
        const int32_t dot_i32 = Q6_R_vextract_VR(s, 0);
        out_scores[b] = (float)dot_i32 * q_scale * q4_tq_f16_to_f32(blocks[b].scale_f16);
    }
}

/* Native HVX vlut16 + vmpy.h QSA R=4 TQ-4b indexer scorer (ZERO inverse FWHT on blocks!).
 * Interior blocks b < n_blocks - 1 have 68 + 68 = 136 B >= 128 B -> safe vmemu! */
static __attribute__((noinline)) void tq_hvx_idx_score_tq4b_interior(
        const int16_t q_le[64],
        const int16_t q_lo[64],
        const int16_t q_he[64],
        const int16_t q_ho[64],
        const float q_blk_scale[2],
        const q4_tq_idx_tq4b_blk_t *blocks,
        uint32_t n_interior,
        float *out_scores) {
    const HVX_Vector v_lut4 = *(const HVX_Vector *)k_hvx_lloyd4_q12_lut;
    const HVX_Vector v_m0f  = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_qle  = tq_vload_u(q_le);
    const HVX_Vector v_qlo  = tq_vload_u(q_lo);
    const HVX_Vector v_qhe  = tq_vload_u(q_he);
    const HVX_Vector v_qho  = tq_vload_u(q_ho);

    for (uint32_t b = 0u; b < n_interior; ++b) {
        HVX_Vector v_raw = tq_vload_u(blocks[b].q);
        HVX_Vector v_lo  = Q6_V_vand_VV(v_raw, v_m0f);
        HVX_Vector v_hi  = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v_raw, 4), v_m0f);

        HVX_VectorPair wl = Q6_Wh_vlut16_VbVhR(v_lo, v_lut4, 0);
        HVX_VectorPair wh = Q6_Wh_vlut16_VbVhR(v_hi, v_lut4, 0);

        HVX_VectorPair acc = Q6_Ww_vmpy_VhVh(Q6_V_lo_W(wl), v_qle);
        acc = Q6_Ww_vmpyacc_WwVhVh(acc, Q6_V_hi_W(wl), v_qlo);
        acc = Q6_Ww_vmpyacc_WwVhVh(acc, Q6_V_lo_W(wh), v_qhe);
        acc = Q6_Ww_vmpyacc_WwVhVh(acc, Q6_V_hi_W(wh), v_qho);

        HVX_Vector s = Q6_Vw_vadd_VwVw(Q6_V_lo_W(acc), Q6_V_hi_W(acc));
        s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 16));
        s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 8));
        s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 4));

        const int32_t d0 = Q6_R_vextract_VR(s, 0);
        const int32_t d1 = Q6_R_vextract_VR(s, 32);
        out_scores[b] = (float)d0 * q_blk_scale[0] * q4_tq_f16_to_f32(blocks[b].scale_f16[0])
                      + (float)d1 * q_blk_scale[1] * q4_tq_f16_to_f32(blocks[b].scale_f16[1]);
    }
}

#endif /* Q4_TQ_USE_HVX */

/* =========================================================================
 * 4. Deliverable 1: Deterministic RoPE-Isolated FWHT-64 Transform
 * ========================================================================= */

#if !Q4_TQ_USE_HVX
static void tq_fwht64_scalar_block(float *dst, const float *src) {
    float buf[64];
    memcpy(buf, src, sizeof(buf));
    for (uint32_t h = 1u; h < 64u; h <<= 1) {
        for (uint32_t i = 0u; i < 64u; i += (h << 1)) {
            for (uint32_t j = 0u; j < h; ++j) {
                const float u = buf[i + j];
                const float v = buf[i + j + h];
                buf[i + j]     = u + v;
                buf[i + j + h] = u - v;
            }
        }
    }
    for (uint32_t i = 0u; i < 64u; ++i) {
        dst[i] = buf[i] * 0.125f;
    }
}
#endif

int q4_tq_fwht64_f32(float *dst, const float *src, uint32_t n_blocks) {
    if (n_blocks == 0u) return Q4_TQ_OK;
    if (!dst || !src) return Q4_TQ_ERR_INVALID_ARG;
    if (n_blocks > (UINT32_MAX / Q4_TQ_BLOCK_DIM)) return Q4_TQ_ERR_OVERFLOW;

    const uint32_t total_elems = n_blocks * Q4_TQ_BLOCK_DIM;
    if (tq_buf_has_nonfinite(src, total_elems)) {
        memset(dst, 0, (size_t)total_elems * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }

#if Q4_TQ_USE_HVX
    tq_hvx_fwht64_blocks(dst, src, n_blocks);
#else
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        tq_fwht64_scalar_block(dst + (size_t)b * 64u, src + (size_t)b * 64u);
    }
#endif

    if (tq_buf_has_nonfinite(dst, total_elems)) {
        memset(dst, 0, (size_t)total_elems * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    return Q4_TQ_OK;
}

/* =========================================================================
 * 5. Single 64-Dim Block Quantizers / Dequantizers (4-bit & 3-bit Lloyd-Max)
 * ========================================================================= */

int q4_tq_quant_block64_4b(const float *x_had64,
                           uint8_t out_q32[Q4_TQ_BLK64_4B_DATA_BYTES],
                           uint16_t *out_scale_f16) {
    if (!x_had64 || !out_q32 || !out_scale_f16) return Q4_TQ_ERR_INVALID_ARG;
    if (tq_buf_has_nonfinite(x_had64, Q4_TQ_BLOCK_DIM)) {
        memset(out_q32, 0, Q4_TQ_BLK64_4B_DATA_BYTES);
        *out_scale_f16 = 0u;
        return Q4_TQ_ERR_NONFINITE;
    }

    const float rms = tq_safe_rms_f32(x_had64, Q4_TQ_BLOCK_DIM);
    if (rms < Q4_TQ_SUBNORMAL_FLOOR) {
        memset(out_q32, 0, Q4_TQ_BLK64_4B_DATA_BYTES);
        *out_scale_f16 = 0u;
        return Q4_TQ_OK;
    }

    const uint16_t s16 = q4_tq_f32_to_f16(rms);
    const float s_eff = q4_tq_f16_to_f32(s16);
    if (s16 == 0u || s_eff < Q4_TQ_SUBNORMAL_FLOOR || tq_f16_is_nonfinite(s16)) {
        memset(out_q32, 0, Q4_TQ_BLK64_4B_DATA_BYTES);
        *out_scale_f16 = 0u;
        return Q4_TQ_OK;
    }

    const float inv_s = 1.0f / s_eff;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const uint8_t c_lo = tq_quant_scalar_4b(x_had64[i] * inv_s);
        const uint8_t c_hi = tq_quant_scalar_4b(x_had64[i + 32u] * inv_s);
        out_q32[i] = (uint8_t)((c_lo & 0x0Fu) | ((c_hi & 0x0Fu) << 4));
    }
    *out_scale_f16 = s16;
    return Q4_TQ_OK;
}

int q4_tq_dequant_block64_4b(const uint8_t q32[Q4_TQ_BLK64_4B_DATA_BYTES],
                             uint16_t scale_f16,
                             float out_had64[Q4_TQ_BLOCK_DIM]) {
    if (!q32 || !out_had64) return Q4_TQ_ERR_INVALID_ARG;
    if (tq_f16_is_nonfinite(scale_f16)) {
        memset(out_had64, 0, Q4_TQ_BLOCK_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    const float s = q4_tq_f16_to_f32(scale_f16);
    if (fabsf(s) < Q4_TQ_SUBNORMAL_FLOOR) {
        memset(out_had64, 0, Q4_TQ_BLOCK_DIM * sizeof(float));
        return Q4_TQ_OK;
    }
    for (uint32_t i = 0u; i < 32u; ++i) {
        const uint8_t b = q32[i];
        out_had64[i]       = k_tq_lloyd4_c[b & 0x0Fu] * s;
        out_had64[i + 32u] = k_tq_lloyd4_c[(b >> 4) & 0x0Fu] * s;
    }
    return Q4_TQ_OK;
}

int q4_tq_quant_block64_3b(const float *x_had64,
                           uint8_t out_q24[Q4_TQ_BLK64_3B_DATA_BYTES],
                           uint16_t *out_scale_f16) {
    if (!x_had64 || !out_q24 || !out_scale_f16) return Q4_TQ_ERR_INVALID_ARG;
    if (tq_buf_has_nonfinite(x_had64, Q4_TQ_BLOCK_DIM)) {
        memset(out_q24, 0, Q4_TQ_BLK64_3B_DATA_BYTES);
        *out_scale_f16 = 0u;
        return Q4_TQ_ERR_NONFINITE;
    }

    const float rms = tq_safe_rms_f32(x_had64, Q4_TQ_BLOCK_DIM);
    if (rms < Q4_TQ_SUBNORMAL_FLOOR) {
        memset(out_q24, 0, Q4_TQ_BLK64_3B_DATA_BYTES);
        *out_scale_f16 = 0u;
        return Q4_TQ_OK;
    }

    const uint16_t s16 = q4_tq_f32_to_f16(rms);
    const float s_eff = q4_tq_f16_to_f32(s16);
    if (s16 == 0u || s_eff < Q4_TQ_SUBNORMAL_FLOOR || tq_f16_is_nonfinite(s16)) {
        memset(out_q24, 0, Q4_TQ_BLK64_3B_DATA_BYTES);
        *out_scale_f16 = 0u;
        return Q4_TQ_OK;
    }

    const float inv_s = 1.0f / s_eff;
    uint8_t codes[64];
    for (uint32_t i = 0u; i < 64u; ++i) {
        codes[i] = tq_quant_scalar_3b(x_had64[i] * inv_s);
    }

    /* Per-64-block 2+1 bitplane packing: bytes 0..15 = lo2, bytes 16..23 = hi1 */
    for (uint32_t i = 0u; i < 16u; ++i) {
        out_q24[i] = (uint8_t)((codes[i] & 3u)
                             | ((codes[i + 16u] & 3u) << 2)
                             | ((codes[i + 32u] & 3u) << 4)
                             | ((codes[i + 48u] & 3u) << 6));
    }
    for (uint32_t j = 0u; j < 8u; ++j) {
        uint8_t hb = 0u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            hb |= (uint8_t)(((codes[j * 8u + k] >> 2) & 1u) << k);
        }
        out_q24[16u + j] = hb;
    }
    *out_scale_f16 = s16;
    return Q4_TQ_OK;
}

int q4_tq_dequant_block64_3b(const uint8_t q24[Q4_TQ_BLK64_3B_DATA_BYTES],
                             uint16_t scale_f16,
                             float out_had64[Q4_TQ_BLOCK_DIM]) {
    if (!q24 || !out_had64) return Q4_TQ_ERR_INVALID_ARG;
    if (tq_f16_is_nonfinite(scale_f16)) {
        memset(out_had64, 0, Q4_TQ_BLOCK_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    const float s = q4_tq_f16_to_f32(scale_f16);
    if (fabsf(s) < Q4_TQ_SUBNORMAL_FLOOR) {
        memset(out_had64, 0, Q4_TQ_BLOCK_DIM * sizeof(float));
        return Q4_TQ_OK;
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint8_t b = q24[i];
        const uint32_t idx0 = i;
        const uint32_t idx1 = i + 16u;
        const uint32_t idx2 = i + 32u;
        const uint32_t idx3 = i + 48u;
        const uint32_t c0 = (b & 3u)        | (uint32_t)(((q24[16u + (idx0 >> 3)] >> (idx0 & 7u)) & 1u) << 2);
        const uint32_t c1 = ((b >> 2) & 3u) | (uint32_t)(((q24[16u + (idx1 >> 3)] >> (idx1 & 7u)) & 1u) << 2);
        const uint32_t c2 = ((b >> 4) & 3u) | (uint32_t)(((q24[16u + (idx2 >> 3)] >> (idx2 & 7u)) & 1u) << 2);
        const uint32_t c3 = ((b >> 6) & 3u) | (uint32_t)(((q24[16u + (idx3 >> 3)] >> (idx3 & 7u)) & 1u) << 2);
        out_had64[idx0] = k_tq_lloyd3_c[c0] * s;
        out_had64[idx1] = k_tq_lloyd3_c[c1] * s;
        out_had64[idx2] = k_tq_lloyd3_c[c2] * s;
        out_had64[idx3] = k_tq_lloyd3_c[c3] * s;
    }
    return Q4_TQ_OK;
}

/* =========================================================================
 * 6. Full head_dim=256 K & V Head Quantizers / Dequantizers
 *    3-bit 256-dim HVX-native 2+1 bitplane packing (96 B):
 *      Let u[0..127] = [blk0[0..31], blk1[0..31], blk2[0..31], blk3[0..31]]
 *      Let w[0..127] = [blk0[32..63], blk1[32..63], blk2[32..63], blk3[32..63]]
 *      q[0..63]:  i in 0..63 -> (u[i]&3) | ((u[i+64]&3)<<2) | ((w[i]&3)<<4) | ((w[i+64]&3)<<6)
 *      q[64..95]: i in 0..31 -> bits 0..3 = bit2(u[i + 32*b]), bits 4..7 = bit2(w[i + 32*b])
 * ========================================================================= */

static void tq_pack_3b_head256(const uint8_t u128[128], const uint8_t w128[128], uint8_t out_q96[96]) {
    for (uint32_t i = 0u; i < 64u; ++i) {
        out_q96[i] = (uint8_t)((u128[i] & 3u)
                             | ((u128[i + 64u] & 3u) << 2)
                             | ((w128[i] & 3u) << 4)
                             | ((w128[i + 64u] & 3u) << 6));
    }
    for (uint32_t i = 0u; i < 32u; ++i) {
        uint8_t hb = 0u;
        hb |= (uint8_t)(((u128[i +  0u] >> 2) & 1u) << 0);
        hb |= (uint8_t)(((u128[i + 32u] >> 2) & 1u) << 1);
        hb |= (uint8_t)(((u128[i + 64u] >> 2) & 1u) << 2);
        hb |= (uint8_t)(((u128[i + 96u] >> 2) & 1u) << 3);
        hb |= (uint8_t)(((w128[i +  0u] >> 2) & 1u) << 4);
        hb |= (uint8_t)(((w128[i + 32u] >> 2) & 1u) << 5);
        hb |= (uint8_t)(((w128[i + 64u] >> 2) & 1u) << 6);
        hb |= (uint8_t)(((w128[i + 96u] >> 2) & 1u) << 7);
        out_q96[64u + i] = hb;
    }
}

static void tq_unpack_3b_head256_scalar(const uint8_t q96[96], uint8_t u128[128], uint8_t w128[128]) {
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint8_t b = q96[i];
        u128[i]       = (uint8_t)(b & 3u);
        u128[i + 64u] = (uint8_t)((b >> 2) & 3u);
        w128[i]       = (uint8_t)((b >> 4) & 3u);
        w128[i + 64u] = (uint8_t)((b >> 6) & 3u);
    }
    for (uint32_t i = 0u; i < 32u; ++i) {
        const uint8_t hb = q96[64u + i];
        u128[i +  0u] |= (uint8_t)(((hb >> 0) & 1u) << 2);
        u128[i + 32u] |= (uint8_t)(((hb >> 1) & 1u) << 2);
        u128[i + 64u] |= (uint8_t)(((hb >> 2) & 1u) << 2);
        u128[i + 96u] |= (uint8_t)(((hb >> 3) & 1u) << 2);
        w128[i +  0u] |= (uint8_t)(((hb >> 4) & 1u) << 2);
        w128[i + 32u] |= (uint8_t)(((hb >> 5) & 1u) << 2);
        w128[i + 64u] |= (uint8_t)(((hb >> 6) & 1u) << 2);
        w128[i + 96u] |= (uint8_t)(((hb >> 7) & 1u) << 2);
    }
}

int q4_tq_quant_k4_head(const float *k_post_rope_256, q4_tq_k4_head_t *out_k) {
    if (!k_post_rope_256 || !out_k) return Q4_TQ_ERR_INVALID_ARG;
    float k_had[Q4_TQ_HEAD_DIM];
    int rc = q4_tq_fwht64_f32(k_had, k_post_rope_256, Q4_TQ_BLOCKS_PER_HEAD);
    if (rc != Q4_TQ_OK) {
        memset(out_k, 0, sizeof(*out_k));
        return rc;
    }
    for (uint32_t b = 0u; b < Q4_TQ_BLOCKS_PER_HEAD; ++b) {
        rc = q4_tq_quant_block64_4b(k_had + b * 64u, out_k->q + b * 32u, &out_k->scale_f16[b]);
        if (rc != Q4_TQ_OK) {
            memset(out_k, 0, sizeof(*out_k));
            return rc;
        }
    }
    return Q4_TQ_OK;
}

int q4_tq_dequant_k4_head(const q4_tq_k4_head_t *k, float *out_k_256) {
    if (!k || !out_k_256) return Q4_TQ_ERR_INVALID_ARG;
    float k_had[Q4_TQ_HEAD_DIM];
    for (uint32_t b = 0u; b < Q4_TQ_BLOCKS_PER_HEAD; ++b) {
        int rc = q4_tq_dequant_block64_4b(k->q + b * 32u, k->scale_f16[b], k_had + b * 64u);
        if (rc != Q4_TQ_OK) {
            memset(out_k_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
            return rc;
        }
    }
    return q4_tq_fwht64_f32(out_k_256, k_had, Q4_TQ_BLOCKS_PER_HEAD);
}

int q4_tq_quant_k3_head(const float *k_post_rope_256, q4_tq_k3_head_t *out_k) {
    if (!k_post_rope_256 || !out_k) return Q4_TQ_ERR_INVALID_ARG;
    float k_had[Q4_TQ_HEAD_DIM];
    int rc = q4_tq_fwht64_f32(k_had, k_post_rope_256, Q4_TQ_BLOCKS_PER_HEAD);
    if (rc != Q4_TQ_OK) {
        memset(out_k, 0, sizeof(*out_k));
        return rc;
    }
    uint8_t u128[128];
    uint8_t w128[128];
    for (uint32_t b = 0u; b < Q4_TQ_BLOCKS_PER_HEAD; ++b) {
        const float *xb = k_had + b * 64u;
        const float rms = tq_safe_rms_f32(xb, Q4_TQ_BLOCK_DIM);
        const uint16_t s16 = (rms < Q4_TQ_SUBNORMAL_FLOOR) ? 0u : q4_tq_f32_to_f16(rms);
        const float s_eff = q4_tq_f16_to_f32(s16);
        if (s16 == 0u || s_eff < Q4_TQ_SUBNORMAL_FLOOR || tq_f16_is_nonfinite(s16)) {
            out_k->scale_f16[b] = 0u;
            memset(u128 + b * 32u, 0, 32u);
            memset(w128 + b * 32u, 0, 32u);
        } else {
            out_k->scale_f16[b] = s16;
            const float inv_s = 1.0f / s_eff;
            for (uint32_t i = 0u; i < 32u; ++i) {
                u128[b * 32u + i] = tq_quant_scalar_3b(xb[i] * inv_s);
                w128[b * 32u + i] = tq_quant_scalar_3b(xb[i + 32u] * inv_s);
            }
        }
    }
    tq_pack_3b_head256(u128, w128, out_k->q);
    return Q4_TQ_OK;
}

int q4_tq_dequant_k3_head(const q4_tq_k3_head_t *k, float *out_k_256) {
    if (!k || !out_k_256) return Q4_TQ_ERR_INVALID_ARG;
    for (uint32_t b = 0u; b < Q4_TQ_BLOCKS_PER_HEAD; ++b) {
        if (tq_f16_is_nonfinite(k->scale_f16[b])) {
            memset(out_k_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
            return Q4_TQ_ERR_NONFINITE;
        }
    }
    uint8_t u128[128];
    uint8_t w128[128];
    tq_unpack_3b_head256_scalar(k->q, u128, w128);
    float k_had[Q4_TQ_HEAD_DIM];
    for (uint32_t b = 0u; b < Q4_TQ_BLOCKS_PER_HEAD; ++b) {
        const float s = q4_tq_f16_to_f32(k->scale_f16[b]);
        if (fabsf(s) < Q4_TQ_SUBNORMAL_FLOOR) {
            memset(k_had + b * 64u, 0, 64u * sizeof(float));
        } else {
            for (uint32_t i = 0u; i < 32u; ++i) {
                k_had[b * 64u + i]       = k_tq_lloyd3_c[u128[b * 32u + i] & 7u] * s;
                k_had[b * 64u + 32u + i] = k_tq_lloyd3_c[w128[b * 32u + i] & 7u] * s;
            }
        }
    }
    return q4_tq_fwht64_f32(out_k_256, k_had, Q4_TQ_BLOCKS_PER_HEAD);
}

int q4_tq_quant_v4_head(const float *v_256, q4_tq_v4_head_t *out_v) {
    if (!v_256 || !out_v) return Q4_TQ_ERR_INVALID_ARG;
    float v_had[Q4_TQ_HEAD_DIM];
    int rc = q4_tq_fwht64_f32(v_had, v_256, Q4_TQ_BLOCKS_PER_HEAD);
    if (rc != Q4_TQ_OK) {
        memset(out_v, 0, sizeof(*out_v));
        return rc;
    }
    for (uint32_t half = 0u; half < 2u; ++half) {
        const float *xh = v_had + half * 128u;
        const float rms = tq_safe_rms_f32(xh, 128u);
        const uint16_t s16 = (rms < Q4_TQ_SUBNORMAL_FLOOR) ? 0u : q4_tq_f32_to_f16(rms);
        const float s_eff = q4_tq_f16_to_f32(s16);
        if (s16 == 0u || s_eff < Q4_TQ_SUBNORMAL_FLOOR || tq_f16_is_nonfinite(s16)) {
            out_v->scale_f16[half] = 0u;
            memset(out_v->q + half * 64u, 0, 64u);
        } else {
            out_v->scale_f16[half] = s16;
            const float inv_s = 1.0f / s_eff;
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t b = half * 2u + sub;
                const float *xb = v_had + b * 64u;
                uint8_t *dst = out_v->q + b * 32u;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const uint8_t c_lo = tq_quant_scalar_4b(xb[i] * inv_s);
                    const uint8_t c_hi = tq_quant_scalar_4b(xb[i + 32u] * inv_s);
                    dst[i] = (uint8_t)((c_lo & 0x0Fu) | ((c_hi & 0x0Fu) << 4));
                }
            }
        }
    }
    return Q4_TQ_OK;
}

int q4_tq_dequant_v4_head(const q4_tq_v4_head_t *v, float *out_v_256) {
    if (!v || !out_v_256) return Q4_TQ_ERR_INVALID_ARG;
    if (tq_f16_is_nonfinite(v->scale_f16[0]) || tq_f16_is_nonfinite(v->scale_f16[1])) {
        memset(out_v_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    float v_had[Q4_TQ_HEAD_DIM];
    for (uint32_t half = 0u; half < 2u; ++half) {
        const float s = q4_tq_f16_to_f32(v->scale_f16[half]);
        if (fabsf(s) < Q4_TQ_SUBNORMAL_FLOOR) {
            memset(v_had + half * 128u, 0, 128u * sizeof(float));
        } else {
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t b = half * 2u + sub;
                const uint8_t *src = v->q + b * 32u;
                float *dst = v_had + b * 64u;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const uint8_t byte = src[i];
                    dst[i]       = k_tq_lloyd4_c[byte & 0x0Fu] * s;
                    dst[i + 32u] = k_tq_lloyd4_c[(byte >> 4) & 0x0Fu] * s;
                }
            }
        }
    }
    return q4_tq_fwht64_f32(out_v_256, v_had, Q4_TQ_BLOCKS_PER_HEAD);
}

int q4_tq_quant_v3_head(const float *v_256, q4_tq_v3_head_t *out_v) {
    if (!v_256 || !out_v) return Q4_TQ_ERR_INVALID_ARG;
    float v_had[Q4_TQ_HEAD_DIM];
    int rc = q4_tq_fwht64_f32(v_had, v_256, Q4_TQ_BLOCKS_PER_HEAD);
    if (rc != Q4_TQ_OK) {
        memset(out_v, 0, sizeof(*out_v));
        return rc;
    }
    uint8_t u128[128];
    uint8_t w128[128];
    for (uint32_t half = 0u; half < 2u; ++half) {
        const float *xh = v_had + half * 128u;
        const float rms = tq_safe_rms_f32(xh, 128u);
        const uint16_t s16 = (rms < Q4_TQ_SUBNORMAL_FLOOR) ? 0u : q4_tq_f32_to_f16(rms);
        const float s_eff = q4_tq_f16_to_f32(s16);
        if (s16 == 0u || s_eff < Q4_TQ_SUBNORMAL_FLOOR || tq_f16_is_nonfinite(s16)) {
            out_v->scale_f16[half] = 0u;
            memset(u128 + half * 64u, 0, 64u);
            memset(w128 + half * 64u, 0, 64u);
        } else {
            out_v->scale_f16[half] = s16;
            const float inv_s = 1.0f / s_eff;
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t b = half * 2u + sub;
                const float *xb = v_had + b * 64u;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    u128[b * 32u + i] = tq_quant_scalar_3b(xb[i] * inv_s);
                    w128[b * 32u + i] = tq_quant_scalar_3b(xb[i + 32u] * inv_s);
                }
            }
        }
    }
    tq_pack_3b_head256(u128, w128, out_v->q);
    return Q4_TQ_OK;
}

int q4_tq_dequant_v3_head(const q4_tq_v3_head_t *v, float *out_v_256) {
    if (!v || !out_v_256) return Q4_TQ_ERR_INVALID_ARG;
    if (tq_f16_is_nonfinite(v->scale_f16[0]) || tq_f16_is_nonfinite(v->scale_f16[1])) {
        memset(out_v_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    uint8_t u128[128];
    uint8_t w128[128];
    tq_unpack_3b_head256_scalar(v->q, u128, w128);
    float v_had[Q4_TQ_HEAD_DIM];
    for (uint32_t half = 0u; half < 2u; ++half) {
        const float s = q4_tq_f16_to_f32(v->scale_f16[half]);
        if (fabsf(s) < Q4_TQ_SUBNORMAL_FLOOR) {
            memset(v_had + half * 128u, 0, 128u * sizeof(float));
        } else {
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t b = half * 2u + sub;
                float *dst = v_had + b * 64u;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    dst[i]       = k_tq_lloyd3_c[u128[b * 32u + i] & 7u] * s;
                    dst[i + 32u] = k_tq_lloyd3_c[w128[b * 32u + i] & 7u] * s;
                }
            }
        }
    }
    return q4_tq_fwht64_f32(out_v_256, v_had, Q4_TQ_BLOCKS_PER_HEAD);
}

/* =========================================================================
 * 7. Zero-Per-Token-Inverse-FWHT Query Prep, Q.K Scoring & P.V Attention
 * ========================================================================= */

int q4_tq_prepare_query_head(const float *q_post_rope_256, q4_tq_q_prep_t *out_q) {
    if (!q_post_rope_256 || !out_q) return Q4_TQ_ERR_INVALID_ARG;
    memset(out_q, 0, sizeof(*out_q));
    int rc = q4_tq_fwht64_f32(out_q->q_had, q_post_rope_256, Q4_TQ_BLOCKS_PER_HEAD);
    if (rc != Q4_TQ_OK) {
        memset(out_q, 0, sizeof(*out_q));
        return rc;
    }

    for (uint32_t b = 0u; b < Q4_TQ_BLOCKS_PER_HEAD; ++b) {
        const float *qb = out_q->q_had + b * 64u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 64u; ++i) {
            float a = fabsf(qb[i]);
            if (a > amax) amax = a;
        }
        if (amax < Q4_TQ_SUBNORMAL_FLOOR) {
            out_q->q_blk_scale[b] = 0.0f;
            memset(out_q->q_lo_even + b * 16u, 0, 16u * sizeof(int16_t));
            memset(out_q->q_lo_odd  + b * 16u, 0, 16u * sizeof(int16_t));
            memset(out_q->q_hi_even + b * 16u, 0, 16u * sizeof(int16_t));
            memset(out_q->q_hi_odd  + b * 16u, 0, 16u * sizeof(int16_t));
        } else {
            /* Q11 query ([-2048, +2048]) x Q12 centroid ([-11193, +11193]) -> / 2^23 */
            const float inv = 2048.0f / amax;
            out_q->q_blk_scale[b] = amax * (1.0f / 8388608.0f);
            for (uint32_t j = 0u; j < 16u; ++j) {
                out_q->q_lo_even[b * 16u + j] = tq_round_clamp_i16(qb[2u * j]             * inv, 2048);
                out_q->q_lo_odd[b * 16u + j]  = tq_round_clamp_i16(qb[2u * j + 1u]        * inv, 2048);
                out_q->q_hi_even[b * 16u + j] = tq_round_clamp_i16(qb[32u + 2u * j]       * inv, 2048);
                out_q->q_hi_odd[b * 16u + j]  = tq_round_clamp_i16(qb[32u + 2u * j + 1u]  * inv, 2048);
            }
        }
    }
    out_q->valid = 1u;
    return Q4_TQ_OK;
}

static int tq_validate_positions_and_k4(const q4_tq_k4_head_t *k_cache,
                                        const uint32_t *sel_pos,
                                        uint32_t n_toks,
                                        uint32_t cache_cap) {
    if (!sel_pos) {
        if (n_toks > cache_cap) return Q4_TQ_ERR_INVALID_ARG;
        for (uint32_t j = 0u; j < n_toks; ++j) {
            const uint16_t *sc = k_cache[j].scale_f16;
            if (tq_f16_is_nonfinite(sc[0]) || tq_f16_is_nonfinite(sc[1]) ||
                tq_f16_is_nonfinite(sc[2]) || tq_f16_is_nonfinite(sc[3])) {
                return Q4_TQ_ERR_NONFINITE;
            }
        }
    } else {
        for (uint32_t j = 0u; j < n_toks; ++j) {
            const uint32_t pos = sel_pos[j];
            if (pos >= cache_cap) return Q4_TQ_ERR_INVALID_ARG;
            const uint16_t *sc = k_cache[pos].scale_f16;
            if (tq_f16_is_nonfinite(sc[0]) || tq_f16_is_nonfinite(sc[1]) ||
                tq_f16_is_nonfinite(sc[2]) || tq_f16_is_nonfinite(sc[3])) {
                return Q4_TQ_ERR_NONFINITE;
            }
        }
    }
    return Q4_TQ_OK;
}

static int tq_validate_positions_and_k3(const q4_tq_k3_head_t *k_cache,
                                        const uint32_t *sel_pos,
                                        uint32_t n_toks,
                                        uint32_t cache_cap) {
    if (!sel_pos) {
        if (n_toks > cache_cap) return Q4_TQ_ERR_INVALID_ARG;
        for (uint32_t j = 0u; j < n_toks; ++j) {
            const uint16_t *sc = k_cache[j].scale_f16;
            if (tq_f16_is_nonfinite(sc[0]) || tq_f16_is_nonfinite(sc[1]) ||
                tq_f16_is_nonfinite(sc[2]) || tq_f16_is_nonfinite(sc[3])) {
                return Q4_TQ_ERR_NONFINITE;
            }
        }
    } else {
        for (uint32_t j = 0u; j < n_toks; ++j) {
            const uint32_t pos = sel_pos[j];
            if (pos >= cache_cap) return Q4_TQ_ERR_INVALID_ARG;
            const uint16_t *sc = k_cache[pos].scale_f16;
            if (tq_f16_is_nonfinite(sc[0]) || tq_f16_is_nonfinite(sc[1]) ||
                tq_f16_is_nonfinite(sc[2]) || tq_f16_is_nonfinite(sc[3])) {
                return Q4_TQ_ERR_NONFINITE;
            }
        }
    }
    return Q4_TQ_OK;
}

static int tq_validate_positions_and_v4(const q4_tq_v4_head_t *v_cache,
                                        const uint32_t *sel_pos,
                                        uint32_t n_toks,
                                        uint32_t cache_cap) {
    if (!sel_pos) {
        if (n_toks > cache_cap) return Q4_TQ_ERR_INVALID_ARG;
        for (uint32_t j = 0u; j < n_toks; ++j) {
            if (tq_f16_is_nonfinite(v_cache[j].scale_f16[0]) ||
                tq_f16_is_nonfinite(v_cache[j].scale_f16[1])) {
                return Q4_TQ_ERR_NONFINITE;
            }
        }
    } else {
        for (uint32_t j = 0u; j < n_toks; ++j) {
            const uint32_t pos = sel_pos[j];
            if (pos >= cache_cap) return Q4_TQ_ERR_INVALID_ARG;
            if (tq_f16_is_nonfinite(v_cache[pos].scale_f16[0]) ||
                tq_f16_is_nonfinite(v_cache[pos].scale_f16[1])) {
                return Q4_TQ_ERR_NONFINITE;
            }
        }
    }
    return Q4_TQ_OK;
}

static int tq_validate_positions_and_v3(const q4_tq_v3_head_t *v_cache,
                                        const uint32_t *sel_pos,
                                        uint32_t n_toks,
                                        uint32_t cache_cap) {
    if (!sel_pos) {
        if (n_toks > cache_cap) return Q4_TQ_ERR_INVALID_ARG;
        for (uint32_t j = 0u; j < n_toks; ++j) {
            if (tq_f16_is_nonfinite(v_cache[j].scale_f16[0]) ||
                tq_f16_is_nonfinite(v_cache[j].scale_f16[1])) {
                return Q4_TQ_ERR_NONFINITE;
            }
        }
    } else {
        for (uint32_t j = 0u; j < n_toks; ++j) {
            const uint32_t pos = sel_pos[j];
            if (pos >= cache_cap) return Q4_TQ_ERR_INVALID_ARG;
            if (tq_f16_is_nonfinite(v_cache[pos].scale_f16[0]) ||
                tq_f16_is_nonfinite(v_cache[pos].scale_f16[1])) {
                return Q4_TQ_ERR_NONFINITE;
            }
        }
    }
    return Q4_TQ_OK;
}

int q4_tq_score_k4_batch(const q4_tq_q_prep_t *q_prep,
                         const q4_tq_k4_head_t *k_cache,
                         const uint32_t *sel_pos,
                         uint32_t n_toks,
                         uint32_t cache_cap,
                         float attn_scale,
                         float *out_scores) {
    if (n_toks == 0u) return Q4_TQ_OK;
    if (!q_prep || !q_prep->valid || !k_cache || !out_scores || cache_cap == 0u) {
        return Q4_TQ_ERR_INVALID_ARG;
    }
    if (tq_f32_is_nonfinite(attn_scale) ||
        tq_buf_has_nonfinite(q_prep->q_blk_scale, Q4_TQ_BLOCKS_PER_HEAD) ||
        tq_buf_has_nonfinite(q_prep->q_had, Q4_TQ_HEAD_DIM)) {
        memset(out_scores, 0, (size_t)n_toks * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }

    int rc = tq_validate_positions_and_k4(k_cache, sel_pos, n_toks, cache_cap);
    if (rc != Q4_TQ_OK) {
        memset(out_scores, 0, (size_t)n_toks * sizeof(float));
        return rc;
    }

#if Q4_TQ_USE_HVX
    tq_hvx_score_k4_loop(q_prep, k_cache, sel_pos, n_toks, attn_scale, out_scores);
#else
    for (uint32_t j = 0u; j < n_toks; ++j) {
        const uint32_t pos = sel_pos ? sel_pos[j] : j;
        const q4_tq_k4_head_t *kh = &k_cache[pos];
        float total = 0.0f;
        for (uint32_t b = 0u; b < Q4_TQ_BLOCKS_PER_HEAD; ++b) {
            const float ks = q4_tq_f16_to_f32(kh->scale_f16[b]);
            if (fabsf(ks) < Q4_TQ_SUBNORMAL_FLOOR) continue;
            const float *qb = q_prep->q_had + b * 64u;
            const uint8_t *kq = kh->q + b * 32u;
            float acc = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                const uint8_t byte = kq[i];
                acc += qb[i]       * k_tq_lloyd4_c[byte & 0x0Fu];
                acc += qb[i + 32u] * k_tq_lloyd4_c[(byte >> 4) & 0x0Fu];
            }
            total += acc * ks;
        }
        out_scores[j] = total * attn_scale;
    }
#endif
    if (tq_buf_has_nonfinite(out_scores, n_toks)) {
        memset(out_scores, 0, (size_t)n_toks * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    return Q4_TQ_OK;
}

int q4_tq_score_k3_batch(const q4_tq_q_prep_t *q_prep,
                         const q4_tq_k3_head_t *k_cache,
                         const uint32_t *sel_pos,
                         uint32_t n_toks,
                         uint32_t cache_cap,
                         float attn_scale,
                         float *out_scores) {
    if (n_toks == 0u) return Q4_TQ_OK;
    if (!q_prep || !q_prep->valid || !k_cache || !out_scores || cache_cap == 0u) {
        return Q4_TQ_ERR_INVALID_ARG;
    }
    if (tq_f32_is_nonfinite(attn_scale) ||
        tq_buf_has_nonfinite(q_prep->q_blk_scale, Q4_TQ_BLOCKS_PER_HEAD) ||
        tq_buf_has_nonfinite(q_prep->q_had, Q4_TQ_HEAD_DIM)) {
        memset(out_scores, 0, (size_t)n_toks * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }

    int rc = tq_validate_positions_and_k3(k_cache, sel_pos, n_toks, cache_cap);
    if (rc != Q4_TQ_OK) {
        memset(out_scores, 0, (size_t)n_toks * sizeof(float));
        return rc;
    }

#if Q4_TQ_USE_HVX
    tq_hvx_score_k3_loop(q_prep, k_cache, sel_pos, n_toks, cache_cap, attn_scale, out_scores);
#else
    for (uint32_t j = 0u; j < n_toks; ++j) {
        const uint32_t pos = sel_pos ? sel_pos[j] : j;
        const q4_tq_k3_head_t *kh = &k_cache[pos];
        uint8_t u128[128];
        uint8_t w128[128];
        tq_unpack_3b_head256_scalar(kh->q, u128, w128);
        float total = 0.0f;
        for (uint32_t b = 0u; b < Q4_TQ_BLOCKS_PER_HEAD; ++b) {
            const float ks = q4_tq_f16_to_f32(kh->scale_f16[b]);
            if (fabsf(ks) < Q4_TQ_SUBNORMAL_FLOOR) continue;
            const float *qb = q_prep->q_had + b * 64u;
            float acc = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                acc += qb[i]       * k_tq_lloyd3_c[u128[b * 32u + i] & 7u];
                acc += qb[i + 32u] * k_tq_lloyd3_c[w128[b * 32u + i] & 7u];
            }
            total += acc * ks;
        }
        out_scores[j] = total * attn_scale;
    }
#endif
    if (tq_buf_has_nonfinite(out_scores, n_toks)) {
        memset(out_scores, 0, (size_t)n_toks * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    return Q4_TQ_OK;
}

int q4_tq_pv_weighted_v4_head(const float *weights,
                              const q4_tq_v4_head_t *v_cache,
                              const uint32_t *sel_pos,
                              uint32_t n_toks,
                              uint32_t cache_cap,
                              float *out_o_256) {
    if (!out_o_256) return Q4_TQ_ERR_INVALID_ARG;
    if (n_toks == 0u) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_OK;
    }
    if (!weights || !v_cache || cache_cap == 0u) return Q4_TQ_ERR_INVALID_ARG;
    if (tq_buf_has_nonfinite(weights, n_toks)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }

    int rc = tq_validate_positions_and_v4(v_cache, sel_pos, n_toks, cache_cap);
    if (rc != Q4_TQ_OK) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return rc;
    }

#if Q4_TQ_USE_HVX
    HVX_Vector o_acc[8];
    for (uint32_t k = 0u; k < 8u; ++k) o_acc[k] = Q6_V_vzero();
    tq_hvx_pv_v4_accum_tile(o_acc, weights, v_cache, sel_pos, n_toks);
    tq_hvx_finalize_oacc8(o_acc, 1.0f, out_o_256);
    if (tq_buf_has_nonfinite(out_o_256, Q4_TQ_HEAD_DIM)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    return Q4_TQ_OK;
#else
    float o_had[Q4_TQ_HEAD_DIM];
    memset(o_had, 0, sizeof(o_had));
    for (uint32_t j = 0u; j < n_toks; ++j) {
        const uint32_t pos = sel_pos ? sel_pos[j] : j;
        const q4_tq_v4_head_t *vh = &v_cache[pos];
        const float w = weights[j];
        for (uint32_t half = 0u; half < 2u; ++half) {
            const float ws = w * q4_tq_f16_to_f32(vh->scale_f16[half]);
            if (fabsf(ws) < Q4_TQ_SUBNORMAL_FLOOR) continue;
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t b = half * 2u + sub;
                const uint8_t *vq = vh->q + b * 32u;
                float *dst = o_had + b * 64u;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const uint8_t byte = vq[i];
                    dst[i]       += ws * k_tq_lloyd4_c[byte & 0x0Fu];
                    dst[i + 32u] += ws * k_tq_lloyd4_c[(byte >> 4) & 0x0Fu];
                }
            }
        }
    }
    return q4_tq_fwht64_f32(out_o_256, o_had, Q4_TQ_BLOCKS_PER_HEAD);
#endif
}

int q4_tq_pv_weighted_v3_head(const float *weights,
                              const q4_tq_v3_head_t *v_cache,
                              const uint32_t *sel_pos,
                              uint32_t n_toks,
                              uint32_t cache_cap,
                              float *out_o_256) {
    if (!out_o_256) return Q4_TQ_ERR_INVALID_ARG;
    if (n_toks == 0u) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_OK;
    }
    if (!weights || !v_cache || cache_cap == 0u) return Q4_TQ_ERR_INVALID_ARG;
    if (tq_buf_has_nonfinite(weights, n_toks)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }

    int rc = tq_validate_positions_and_v3(v_cache, sel_pos, n_toks, cache_cap);
    if (rc != Q4_TQ_OK) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return rc;
    }

#if Q4_TQ_USE_HVX
    HVX_Vector o_acc[8];
    for (uint32_t k = 0u; k < 8u; ++k) o_acc[k] = Q6_V_vzero();
    tq_hvx_pv_v3_accum_tile(o_acc, weights, v_cache, sel_pos, n_toks, cache_cap);
    tq_hvx_finalize_oacc8(o_acc, 1.0f, out_o_256);
    if (tq_buf_has_nonfinite(out_o_256, Q4_TQ_HEAD_DIM)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    return Q4_TQ_OK;
#else
    float o_had[Q4_TQ_HEAD_DIM];
    memset(o_had, 0, sizeof(o_had));
    for (uint32_t j = 0u; j < n_toks; ++j) {
        const uint32_t pos = sel_pos ? sel_pos[j] : j;
        const q4_tq_v3_head_t *vh = &v_cache[pos];
        const float w = weights[j];
        uint8_t u128[128];
        uint8_t w128[128];
        tq_unpack_3b_head256_scalar(vh->q, u128, w128);
        for (uint32_t half = 0u; half < 2u; ++half) {
            const float ws = w * q4_tq_f16_to_f32(vh->scale_f16[half]);
            if (fabsf(ws) < Q4_TQ_SUBNORMAL_FLOOR) continue;
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t b = half * 2u + sub;
                float *dst = o_had + b * 64u;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    dst[i]       += ws * k_tq_lloyd3_c[u128[b * 32u + i] & 7u];
                    dst[i + 32u] += ws * k_tq_lloyd3_c[w128[b * 32u + i] & 7u];
                }
            }
        }
    }
    return q4_tq_fwht64_f32(out_o_256, o_had, Q4_TQ_BLOCKS_PER_HEAD);
#endif
}

/* =========================================================================
 * 8. Zero-Malloc Tiled Online-Softmax Attention (1 FWHT on Q, 0 on K/V, 1 on O)
 * ========================================================================= */

#define Q4_TQ_ATTN_TILE 32u

static void tq_online_softmax_tile(const float *scores,
                                   uint32_t cnt,
                                   float *m_run,
                                   float *l_run,
                                   float *out_alpha,
                                   float *out_p) {
    float tile_max = scores[0];
    for (uint32_t i = 1u; i < cnt; ++i) {
        if (scores[i] > tile_max) tile_max = scores[i];
    }
    const float m_old = *m_run;
    float m_new = (tile_max > m_old) ? tile_max : m_old;
    float alpha = 0.0f;
    if (*l_run > 0.0f) {
        float diff = m_old - m_new;
        alpha = (diff < -88.0f) ? 0.0f : expf(diff);
    }
    float l_tile = 0.0f;
    for (uint32_t i = 0u; i < cnt; ++i) {
        float d = scores[i] - m_new;
        float p = (d < -88.0f) ? 0.0f : expf(d);
        out_p[i] = p;
        l_tile += p;
    }
    *m_run = m_new;
    *l_run = (*l_run) * alpha + l_tile;
    *out_alpha = alpha;
}

int q4_tq_attend_k4v4_head(const float *q_post_rope_256,
                           const q4_tq_k4_head_t *k_cache,
                           const q4_tq_v4_head_t *v_cache,
                           const uint32_t *sel_pos,
                           uint32_t n_toks,
                           uint32_t cache_cap,
                           float attn_scale,
                           float *out_o_256) {
    if (!q_post_rope_256 || !k_cache || !v_cache || !out_o_256 || n_toks == 0u || cache_cap == 0u) {
        return Q4_TQ_ERR_INVALID_ARG;
    }
    if (tq_f32_is_nonfinite(attn_scale)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    const float scale = (attn_scale <= 0.0f) ? Q4_TQ_DEFAULT_ATTN_SCALE : attn_scale;

    q4_tq_q_prep_t q_prep;
    int rc = q4_tq_prepare_query_head(q_post_rope_256, &q_prep);
    if (rc != Q4_TQ_OK) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return rc;
    }

    rc = tq_validate_positions_and_k4(k_cache, sel_pos, n_toks, cache_cap);
    if (rc != Q4_TQ_OK) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return rc;
    }
    rc = tq_validate_positions_and_v4(v_cache, sel_pos, n_toks, cache_cap);
    if (rc != Q4_TQ_OK) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return rc;
    }

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float scores[Q4_TQ_ATTN_TILE];
    float probs[Q4_TQ_ATTN_TILE];

#if Q4_TQ_USE_HVX
    HVX_Vector o_acc[8];
    for (uint32_t k = 0u; k < 8u; ++k) o_acc[k] = Q6_V_vzero();
    for (uint32_t off = 0u; off < n_toks; off += Q4_TQ_ATTN_TILE) {
        const uint32_t cnt = (off + Q4_TQ_ATTN_TILE <= n_toks) ? Q4_TQ_ATTN_TILE : (n_toks - off);
        const uint32_t *tile_sel = sel_pos ? (sel_pos + off) : NULL;
        const q4_tq_k4_head_t *k_base = sel_pos ? k_cache : (k_cache + off);
        const q4_tq_v4_head_t *v_base = sel_pos ? v_cache : (v_cache + off);

        tq_hvx_score_k4_loop(&q_prep, k_base, tile_sel, cnt, scale, scores);
        if (tq_buf_has_nonfinite(scores, cnt)) {
            memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
            return Q4_TQ_ERR_NONFINITE;
        }
        float alpha = 0.0f;
        tq_online_softmax_tile(scores, cnt, &m_run, &l_run, &alpha, probs);
        if (off > 0u && alpha != 1.0f) {
            tq_hvx_scale_oacc8(o_acc, alpha);
        }
        tq_hvx_pv_v4_accum_tile(o_acc, probs, v_base, tile_sel, cnt);
    }
    if (l_run <= 0.0f || tq_f32_is_nonfinite(l_run)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    tq_hvx_finalize_oacc8(o_acc, 1.0f / l_run, out_o_256);
    if (tq_buf_has_nonfinite(out_o_256, Q4_TQ_HEAD_DIM)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    return Q4_TQ_OK;
#else
    float o_had[Q4_TQ_HEAD_DIM];
    memset(o_had, 0, sizeof(o_had));
    for (uint32_t off = 0u; off < n_toks; off += Q4_TQ_ATTN_TILE) {
        const uint32_t cnt = (off + Q4_TQ_ATTN_TILE <= n_toks) ? Q4_TQ_ATTN_TILE : (n_toks - off);
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t pos = sel_pos ? sel_pos[off + i] : (off + i);
            const q4_tq_k4_head_t *kh = &k_cache[pos];
            float total = 0.0f;
            for (uint32_t b = 0u; b < Q4_TQ_BLOCKS_PER_HEAD; ++b) {
                const float ks = q4_tq_f16_to_f32(kh->scale_f16[b]);
                if (fabsf(ks) < Q4_TQ_SUBNORMAL_FLOOR) continue;
                const float *qb = q_prep.q_had + b * 64u;
                const uint8_t *kq = kh->q + b * 32u;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < 32u; ++k) {
                    const uint8_t byte = kq[k];
                    acc += qb[k]       * k_tq_lloyd4_c[byte & 0x0Fu];
                    acc += qb[k + 32u] * k_tq_lloyd4_c[(byte >> 4) & 0x0Fu];
                }
                total += acc * ks;
            }
            scores[i] = total * scale;
        }
        if (tq_buf_has_nonfinite(scores, cnt)) {
            memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
            return Q4_TQ_ERR_NONFINITE;
        }
        float alpha = 0.0f;
        tq_online_softmax_tile(scores, cnt, &m_run, &l_run, &alpha, probs);
        if (off > 0u && alpha != 1.0f) {
            for (uint32_t d = 0u; d < Q4_TQ_HEAD_DIM; ++d) o_had[d] *= alpha;
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t pos = sel_pos ? sel_pos[off + i] : (off + i);
            const q4_tq_v4_head_t *vh = &v_cache[pos];
            const float p = probs[i];
            for (uint32_t half = 0u; half < 2u; ++half) {
                const float ps = p * q4_tq_f16_to_f32(vh->scale_f16[half]);
                if (fabsf(ps) < Q4_TQ_SUBNORMAL_FLOOR) continue;
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t b = half * 2u + sub;
                    const uint8_t *vq = vh->q + b * 32u;
                    float *dst = o_had + b * 64u;
                    for (uint32_t k = 0u; k < 32u; ++k) {
                        const uint8_t byte = vq[k];
                        dst[k]       += ps * k_tq_lloyd4_c[byte & 0x0Fu];
                        dst[k + 32u] += ps * k_tq_lloyd4_c[(byte >> 4) & 0x0Fu];
                    }
                }
            }
        }
    }
    if (l_run <= 0.0f || tq_f32_is_nonfinite(l_run)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    const float inv_l = 1.0f / l_run;
    for (uint32_t d = 0u; d < Q4_TQ_HEAD_DIM; ++d) o_had[d] *= inv_l;
    return q4_tq_fwht64_f32(out_o_256, o_had, Q4_TQ_BLOCKS_PER_HEAD);
#endif
}

int q4_tq_attend_k4v3_head(const float *q_post_rope_256,
                           const q4_tq_k4_head_t *k_cache,
                           const q4_tq_v3_head_t *v_cache,
                           const uint32_t *sel_pos,
                           uint32_t n_toks,
                           uint32_t cache_cap,
                           float attn_scale,
                           float *out_o_256) {
    if (!q_post_rope_256 || !k_cache || !v_cache || !out_o_256 || n_toks == 0u || cache_cap == 0u) {
        return Q4_TQ_ERR_INVALID_ARG;
    }
    if (tq_f32_is_nonfinite(attn_scale)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    const float scale = (attn_scale <= 0.0f) ? Q4_TQ_DEFAULT_ATTN_SCALE : attn_scale;

    q4_tq_q_prep_t q_prep;
    int rc = q4_tq_prepare_query_head(q_post_rope_256, &q_prep);
    if (rc != Q4_TQ_OK) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return rc;
    }

    rc = tq_validate_positions_and_k4(k_cache, sel_pos, n_toks, cache_cap);
    if (rc != Q4_TQ_OK) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return rc;
    }
    rc = tq_validate_positions_and_v3(v_cache, sel_pos, n_toks, cache_cap);
    if (rc != Q4_TQ_OK) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return rc;
    }

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float scores[Q4_TQ_ATTN_TILE];
    float probs[Q4_TQ_ATTN_TILE];

#if Q4_TQ_USE_HVX
    HVX_Vector o_acc[8];
    for (uint32_t k = 0u; k < 8u; ++k) o_acc[k] = Q6_V_vzero();
    for (uint32_t off = 0u; off < n_toks; off += Q4_TQ_ATTN_TILE) {
        const uint32_t cnt = (off + Q4_TQ_ATTN_TILE <= n_toks) ? Q4_TQ_ATTN_TILE : (n_toks - off);
        const uint32_t *tile_sel = sel_pos ? (sel_pos + off) : NULL;
        const q4_tq_k4_head_t *k_base = sel_pos ? k_cache : (k_cache + off);
        const q4_tq_v3_head_t *v_base = sel_pos ? v_cache : (v_cache + off);
        const uint32_t v_cap = sel_pos ? cache_cap : (cache_cap - off);

        tq_hvx_score_k4_loop(&q_prep, k_base, tile_sel, cnt, scale, scores);
        if (tq_buf_has_nonfinite(scores, cnt)) {
            memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
            return Q4_TQ_ERR_NONFINITE;
        }
        float alpha = 0.0f;
        tq_online_softmax_tile(scores, cnt, &m_run, &l_run, &alpha, probs);
        if (off > 0u && alpha != 1.0f) {
            tq_hvx_scale_oacc8(o_acc, alpha);
        }
        tq_hvx_pv_v3_accum_tile(o_acc, probs, v_base, tile_sel, cnt, v_cap);
    }
    if (l_run <= 0.0f || tq_f32_is_nonfinite(l_run)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    tq_hvx_finalize_oacc8(o_acc, 1.0f / l_run, out_o_256);
    if (tq_buf_has_nonfinite(out_o_256, Q4_TQ_HEAD_DIM)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    return Q4_TQ_OK;
#else
    float o_had[Q4_TQ_HEAD_DIM];
    memset(o_had, 0, sizeof(o_had));
    for (uint32_t off = 0u; off < n_toks; off += Q4_TQ_ATTN_TILE) {
        const uint32_t cnt = (off + Q4_TQ_ATTN_TILE <= n_toks) ? Q4_TQ_ATTN_TILE : (n_toks - off);
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t pos = sel_pos ? sel_pos[off + i] : (off + i);
            const q4_tq_k4_head_t *kh = &k_cache[pos];
            float total = 0.0f;
            for (uint32_t b = 0u; b < Q4_TQ_BLOCKS_PER_HEAD; ++b) {
                const float ks = q4_tq_f16_to_f32(kh->scale_f16[b]);
                if (fabsf(ks) < Q4_TQ_SUBNORMAL_FLOOR) continue;
                const float *qb = q_prep.q_had + b * 64u;
                const uint8_t *kq = kh->q + b * 32u;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < 32u; ++k) {
                    const uint8_t byte = kq[k];
                    acc += qb[k]       * k_tq_lloyd4_c[byte & 0x0Fu];
                    acc += qb[k + 32u] * k_tq_lloyd4_c[(byte >> 4) & 0x0Fu];
                }
                total += acc * ks;
            }
            scores[i] = total * scale;
        }
        if (tq_buf_has_nonfinite(scores, cnt)) {
            memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
            return Q4_TQ_ERR_NONFINITE;
        }
        float alpha = 0.0f;
        tq_online_softmax_tile(scores, cnt, &m_run, &l_run, &alpha, probs);
        if (off > 0u && alpha != 1.0f) {
            for (uint32_t d = 0u; d < Q4_TQ_HEAD_DIM; ++d) o_had[d] *= alpha;
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t pos = sel_pos ? sel_pos[off + i] : (off + i);
            const q4_tq_v3_head_t *vh = &v_cache[pos];
            const float p = probs[i];
            uint8_t u128[128];
            uint8_t w128[128];
            tq_unpack_3b_head256_scalar(vh->q, u128, w128);
            for (uint32_t half = 0u; half < 2u; ++half) {
                const float ps = p * q4_tq_f16_to_f32(vh->scale_f16[half]);
                if (fabsf(ps) < Q4_TQ_SUBNORMAL_FLOOR) continue;
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t b = half * 2u + sub;
                    float *dst = o_had + b * 64u;
                    for (uint32_t k = 0u; k < 32u; ++k) {
                        dst[k]       += ps * k_tq_lloyd3_c[u128[b * 32u + k] & 7u];
                        dst[k + 32u] += ps * k_tq_lloyd3_c[w128[b * 32u + k] & 7u];
                    }
                }
            }
        }
    }
    if (l_run <= 0.0f || tq_f32_is_nonfinite(l_run)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    const float inv_l = 1.0f / l_run;
    for (uint32_t d = 0u; d < Q4_TQ_HEAD_DIM; ++d) o_had[d] *= inv_l;
    return q4_tq_fwht64_f32(out_o_256, o_had, Q4_TQ_BLOCKS_PER_HEAD);
#endif
}

int q4_tq_attend_k3v3_head(const float *q_post_rope_256,
                           const q4_tq_k3_head_t *k_cache,
                           const q4_tq_v3_head_t *v_cache,
                           const uint32_t *sel_pos,
                           uint32_t n_toks,
                           uint32_t cache_cap,
                           float attn_scale,
                           float *out_o_256) {
    if (!q_post_rope_256 || !k_cache || !v_cache || !out_o_256 || n_toks == 0u || cache_cap == 0u) {
        return Q4_TQ_ERR_INVALID_ARG;
    }
    if (tq_f32_is_nonfinite(attn_scale)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    const float scale = (attn_scale <= 0.0f) ? Q4_TQ_DEFAULT_ATTN_SCALE : attn_scale;

    q4_tq_q_prep_t q_prep;
    int rc = q4_tq_prepare_query_head(q_post_rope_256, &q_prep);
    if (rc != Q4_TQ_OK) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return rc;
    }

    rc = tq_validate_positions_and_k3(k_cache, sel_pos, n_toks, cache_cap);
    if (rc != Q4_TQ_OK) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return rc;
    }
    rc = tq_validate_positions_and_v3(v_cache, sel_pos, n_toks, cache_cap);
    if (rc != Q4_TQ_OK) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return rc;
    }

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float scores[Q4_TQ_ATTN_TILE];
    float probs[Q4_TQ_ATTN_TILE];

#if Q4_TQ_USE_HVX
    HVX_Vector o_acc[8];
    for (uint32_t k = 0u; k < 8u; ++k) o_acc[k] = Q6_V_vzero();
    for (uint32_t off = 0u; off < n_toks; off += Q4_TQ_ATTN_TILE) {
        const uint32_t cnt = (off + Q4_TQ_ATTN_TILE <= n_toks) ? Q4_TQ_ATTN_TILE : (n_toks - off);
        const uint32_t *tile_sel = sel_pos ? (sel_pos + off) : NULL;
        const q4_tq_k3_head_t *k_base = sel_pos ? k_cache : (k_cache + off);
        const q4_tq_v3_head_t *v_base = sel_pos ? v_cache : (v_cache + off);
        const uint32_t sub_cap = sel_pos ? cache_cap : (cache_cap - off);

        tq_hvx_score_k3_loop(&q_prep, k_base, tile_sel, cnt, sub_cap, scale, scores);
        if (tq_buf_has_nonfinite(scores, cnt)) {
            memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
            return Q4_TQ_ERR_NONFINITE;
        }
        float alpha = 0.0f;
        tq_online_softmax_tile(scores, cnt, &m_run, &l_run, &alpha, probs);
        if (off > 0u && alpha != 1.0f) {
            tq_hvx_scale_oacc8(o_acc, alpha);
        }
        tq_hvx_pv_v3_accum_tile(o_acc, probs, v_base, tile_sel, cnt, sub_cap);
    }
    if (l_run <= 0.0f || tq_f32_is_nonfinite(l_run)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    tq_hvx_finalize_oacc8(o_acc, 1.0f / l_run, out_o_256);
    if (tq_buf_has_nonfinite(out_o_256, Q4_TQ_HEAD_DIM)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    return Q4_TQ_OK;
#else
    float o_had[Q4_TQ_HEAD_DIM];
    memset(o_had, 0, sizeof(o_had));
    for (uint32_t off = 0u; off < n_toks; off += Q4_TQ_ATTN_TILE) {
        const uint32_t cnt = (off + Q4_TQ_ATTN_TILE <= n_toks) ? Q4_TQ_ATTN_TILE : (n_toks - off);
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t pos = sel_pos ? sel_pos[off + i] : (off + i);
            const q4_tq_k3_head_t *kh = &k_cache[pos];
            uint8_t u128[128];
            uint8_t w128[128];
            tq_unpack_3b_head256_scalar(kh->q, u128, w128);
            float total = 0.0f;
            for (uint32_t b = 0u; b < Q4_TQ_BLOCKS_PER_HEAD; ++b) {
                const float ks = q4_tq_f16_to_f32(kh->scale_f16[b]);
                if (fabsf(ks) < Q4_TQ_SUBNORMAL_FLOOR) continue;
                const float *qb = q_prep.q_had + b * 64u;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < 32u; ++k) {
                    acc += qb[k]       * k_tq_lloyd3_c[u128[b * 32u + k] & 7u];
                    acc += qb[k + 32u] * k_tq_lloyd3_c[w128[b * 32u + k] & 7u];
                }
                total += acc * ks;
            }
            scores[i] = total * scale;
        }
        if (tq_buf_has_nonfinite(scores, cnt)) {
            memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
            return Q4_TQ_ERR_NONFINITE;
        }
        float alpha = 0.0f;
        tq_online_softmax_tile(scores, cnt, &m_run, &l_run, &alpha, probs);
        if (off > 0u && alpha != 1.0f) {
            for (uint32_t d = 0u; d < Q4_TQ_HEAD_DIM; ++d) o_had[d] *= alpha;
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t pos = sel_pos ? sel_pos[off + i] : (off + i);
            const q4_tq_v3_head_t *vh = &v_cache[pos];
            const float p = probs[i];
            uint8_t u128[128];
            uint8_t w128[128];
            tq_unpack_3b_head256_scalar(vh->q, u128, w128);
            for (uint32_t half = 0u; half < 2u; ++half) {
                const float ps = p * q4_tq_f16_to_f32(vh->scale_f16[half]);
                if (fabsf(ps) < Q4_TQ_SUBNORMAL_FLOOR) continue;
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t b = half * 2u + sub;
                    float *dst = o_had + b * 64u;
                    for (uint32_t k = 0u; k < 32u; ++k) {
                        dst[k]       += ps * k_tq_lloyd3_c[u128[b * 32u + k] & 7u];
                        dst[k + 32u] += ps * k_tq_lloyd3_c[w128[b * 32u + k] & 7u];
                    }
                }
            }
        }
    }
    if (l_run <= 0.0f || tq_f32_is_nonfinite(l_run)) {
        memset(out_o_256, 0, Q4_TQ_HEAD_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    const float inv_l = 1.0f / l_run;
    for (uint32_t d = 0u; d < Q4_TQ_HEAD_DIM; ++d) o_had[d] *= inv_l;
    return q4_tq_fwht64_f32(out_o_256, o_had, Q4_TQ_BLOCKS_PER_HEAD);
#endif
}

/* =========================================================================
 * 9. Deliverable 3: Compressed QSA R=4 Indexer (INT8_G128 & TQ-4b)
 * ========================================================================= */

int q4_tq_idx_quant_int8(const float *pooled_128, q4_tq_idx_int8_blk_t *out_blk) {
    if (!pooled_128 || !out_blk) return Q4_TQ_ERR_INVALID_ARG;
    if (tq_buf_has_nonfinite(pooled_128, Q4_TQ_IDX_DIM)) {
        memset(out_blk, 0, sizeof(*out_blk));
        return Q4_TQ_ERR_NONFINITE;
    }
    float amax = 0.0f;
    for (uint32_t d = 0u; d < Q4_TQ_IDX_DIM; ++d) {
        float a = fabsf(pooled_128[d]);
        if (a > amax) amax = a;
    }
    if (amax < Q4_TQ_SUBNORMAL_FLOOR) {
        memset(out_blk, 0, sizeof(*out_blk));
        return Q4_TQ_OK;
    }
    const float raw_scale = amax / 127.0f;
    const uint16_t s16 = q4_tq_f32_to_f16(raw_scale);
    const float s_eff = q4_tq_f16_to_f32(s16);
    if (s16 == 0u || s_eff < Q4_TQ_SUBNORMAL_FLOOR || tq_f16_is_nonfinite(s16)) {
        memset(out_blk, 0, sizeof(*out_blk));
        return Q4_TQ_OK;
    }
    const float inv_s = 1.0f / s_eff;
    for (uint32_t d = 0u; d < Q4_TQ_IDX_DIM; ++d) {
        out_blk->q[d] = tq_round_clamp_i8(pooled_128[d] * inv_s);
    }
    out_blk->scale_f16 = s16;
    return Q4_TQ_OK;
}

int q4_tq_idx_dequant_int8(const q4_tq_idx_int8_blk_t *blk, float out_128[Q4_TQ_IDX_DIM]) {
    if (!blk || !out_128) return Q4_TQ_ERR_INVALID_ARG;
    if (tq_f16_is_nonfinite(blk->scale_f16)) {
        memset(out_128, 0, Q4_TQ_IDX_DIM * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    const float s = q4_tq_f16_to_f32(blk->scale_f16);
    if (fabsf(s) < Q4_TQ_SUBNORMAL_FLOOR) {
        memset(out_128, 0, Q4_TQ_IDX_DIM * sizeof(float));
        return Q4_TQ_OK;
    }
    for (uint32_t d = 0u; d < Q4_TQ_IDX_DIM; ++d) {
        out_128[d] = (float)blk->q[d] * s;
    }
    return Q4_TQ_OK;
}

int q4_tq_idx_score_int8(const float *q_idx_128,
                         const q4_tq_idx_int8_blk_t *blocks,
                         uint32_t n_blocks,
                         float *out_scores) {
    if (n_blocks == 0u) return Q4_TQ_OK;
    if (!q_idx_128 || !blocks || !out_scores) return Q4_TQ_ERR_INVALID_ARG;
    if (tq_buf_has_nonfinite(q_idx_128, Q4_TQ_IDX_DIM)) {
        memset(out_scores, 0, (size_t)n_blocks * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        if (tq_f16_is_nonfinite(blocks[b].scale_f16)) {
            memset(out_scores, 0, (size_t)n_blocks * sizeof(float));
            return Q4_TQ_ERR_NONFINITE;
        }
    }

    float q_amax = 0.0f;
    for (uint32_t d = 0u; d < Q4_TQ_IDX_DIM; ++d) {
        float a = fabsf(q_idx_128[d]);
        if (a > q_amax) q_amax = a;
    }
    if (q_amax < Q4_TQ_SUBNORMAL_FLOOR) {
        memset(out_scores, 0, (size_t)n_blocks * sizeof(float));
        return Q4_TQ_OK;
    }

#if Q4_TQ_USE_HVX
    int8_t q_i8[128] __attribute__((aligned(128)));
    const float q_scale = q_amax / 127.0f;
    const float inv_q   = 127.0f / q_amax;
    for (uint32_t d = 0u; d < Q4_TQ_IDX_DIM; ++d) {
        q_i8[d] = tq_round_clamp_i8(q_idx_128[d] * inv_q);
    }
    tq_hvx_idx_score_int8_loop(q_i8, q_scale, blocks, n_blocks, out_scores);
#else
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const float bs = q4_tq_f16_to_f32(blocks[b].scale_f16);
        if (fabsf(bs) < Q4_TQ_SUBNORMAL_FLOOR) {
            out_scores[b] = 0.0f;
            continue;
        }
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const int8_t *kq = blocks[b].q;
        for (uint32_t d = 0u; d < Q4_TQ_IDX_DIM; d += 4u) {
            s0 += q_idx_128[d + 0u] * (float)kq[d + 0u];
            s1 += q_idx_128[d + 1u] * (float)kq[d + 1u];
            s2 += q_idx_128[d + 2u] * (float)kq[d + 2u];
            s3 += q_idx_128[d + 3u] * (float)kq[d + 3u];
        }
        out_scores[b] = ((s0 + s1) + (s2 + s3)) * bs;
    }
#endif
    if (tq_buf_has_nonfinite(out_scores, n_blocks)) {
        memset(out_scores, 0, (size_t)n_blocks * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    return Q4_TQ_OK;
}

int q4_tq_idx_quant_tq4b(const float *pooled_128, q4_tq_idx_tq4b_blk_t *out_blk) {
    if (!pooled_128 || !out_blk) return Q4_TQ_ERR_INVALID_ARG;
    float p_had[Q4_TQ_IDX_DIM];
    int rc = q4_tq_fwht64_f32(p_had, pooled_128, Q4_TQ_IDX_BLOCKS_PER_VEC);
    if (rc != Q4_TQ_OK) {
        memset(out_blk, 0, sizeof(*out_blk));
        return rc;
    }
    for (uint32_t b = 0u; b < Q4_TQ_IDX_BLOCKS_PER_VEC; ++b) {
        rc = q4_tq_quant_block64_4b(p_had + b * 64u, out_blk->q + b * 32u, &out_blk->scale_f16[b]);
        if (rc != Q4_TQ_OK) {
            memset(out_blk, 0, sizeof(*out_blk));
            return rc;
        }
    }
    return Q4_TQ_OK;
}

int q4_tq_idx_dequant_tq4b(const q4_tq_idx_tq4b_blk_t *blk, float out_128[Q4_TQ_IDX_DIM]) {
    if (!blk || !out_128) return Q4_TQ_ERR_INVALID_ARG;
    float p_had[Q4_TQ_IDX_DIM];
    for (uint32_t b = 0u; b < Q4_TQ_IDX_BLOCKS_PER_VEC; ++b) {
        int rc = q4_tq_dequant_block64_4b(blk->q + b * 32u, blk->scale_f16[b], p_had + b * 64u);
        if (rc != Q4_TQ_OK) {
            memset(out_128, 0, Q4_TQ_IDX_DIM * sizeof(float));
            return rc;
        }
    }
    return q4_tq_fwht64_f32(out_128, p_had, Q4_TQ_IDX_BLOCKS_PER_VEC);
}

static float tq_idx_score_tq4b_one_scalar(const float q_had[128], const q4_tq_idx_tq4b_blk_t *blk) {
    float total = 0.0f;
    for (uint32_t b = 0u; b < Q4_TQ_IDX_BLOCKS_PER_VEC; ++b) {
        const float bs = q4_tq_f16_to_f32(blk->scale_f16[b]);
        if (fabsf(bs) < Q4_TQ_SUBNORMAL_FLOOR) continue;
        const float *qb = q_had + b * 64u;
        const uint8_t *kq = blk->q + b * 32u;
        float acc = 0.0f;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint8_t byte = kq[i];
            acc += qb[i]       * k_tq_lloyd4_c[byte & 0x0Fu];
            acc += qb[i + 32u] * k_tq_lloyd4_c[(byte >> 4) & 0x0Fu];
        }
        total += acc * bs;
    }
    return total;
}

int q4_tq_idx_score_tq4b(const float *q_idx_128,
                         const q4_tq_idx_tq4b_blk_t *blocks,
                         uint32_t n_blocks,
                         float *out_scores) {
    if (n_blocks == 0u) return Q4_TQ_OK;
    if (!q_idx_128 || !blocks || !out_scores) return Q4_TQ_ERR_INVALID_ARG;

    float q_had[Q4_TQ_IDX_DIM];
    int rc = q4_tq_fwht64_f32(q_had, q_idx_128, Q4_TQ_IDX_BLOCKS_PER_VEC);
    if (rc != Q4_TQ_OK) {
        memset(out_scores, 0, (size_t)n_blocks * sizeof(float));
        return rc;
    }
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        if (tq_f16_is_nonfinite(blocks[b].scale_f16[0]) ||
            tq_f16_is_nonfinite(blocks[b].scale_f16[1])) {
            memset(out_scores, 0, (size_t)n_blocks * sizeof(float));
            return Q4_TQ_ERR_NONFINITE;
        }
    }

#if Q4_TQ_USE_HVX
    if (n_blocks >= 2u) {
        int16_t q_le[64] __attribute__((aligned(128)));
        int16_t q_lo[64] __attribute__((aligned(128)));
        int16_t q_he[64] __attribute__((aligned(128)));
        int16_t q_ho[64] __attribute__((aligned(128)));
        float q_blk_scale[2] = { 0.0f, 0.0f };
        memset(q_le, 0, sizeof(q_le));
        memset(q_lo, 0, sizeof(q_lo));
        memset(q_he, 0, sizeof(q_he));
        memset(q_ho, 0, sizeof(q_ho));
        for (uint32_t b = 0u; b < 2u; ++b) {
            const float *qb = q_had + b * 64u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 64u; ++i) {
                float a = fabsf(qb[i]);
                if (a > amax) amax = a;
            }
            if (amax >= Q4_TQ_SUBNORMAL_FLOOR) {
                const float inv = 2048.0f / amax;
                q_blk_scale[b] = amax * (1.0f / 8388608.0f);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    q_le[b * 16u + j] = tq_round_clamp_i16(qb[2u * j]             * inv, 2048);
                    q_lo[b * 16u + j] = tq_round_clamp_i16(qb[2u * j + 1u]        * inv, 2048);
                    q_he[b * 16u + j] = tq_round_clamp_i16(qb[32u + 2u * j]       * inv, 2048);
                    q_ho[b * 16u + j] = tq_round_clamp_i16(qb[32u + 2u * j + 1u]  * inv, 2048);
                }
            }
        }
        tq_hvx_idx_score_tq4b_interior(q_le, q_lo, q_he, q_ho, q_blk_scale,
                                       blocks, n_blocks - 1u, out_scores);
    }
    /* Strict zero-overread tail for the final block (n_blocks - 1) */
    out_scores[n_blocks - 1u] = tq_idx_score_tq4b_one_scalar(q_had, &blocks[n_blocks - 1u]);
#else
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        out_scores[b] = tq_idx_score_tq4b_one_scalar(q_had, &blocks[b]);
    }
#endif
    if (tq_buf_has_nonfinite(out_scores, n_blocks)) {
        memset(out_scores, 0, (size_t)n_blocks * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    return Q4_TQ_OK;
}

int q4_tq_idx_score_bf16_ref(const float *q_idx_128,
                             const uint16_t *bf16_blocks,
                             uint32_t n_blocks,
                             float *out_scores) {
    if (n_blocks == 0u) return Q4_TQ_OK;
    if (!q_idx_128 || !bf16_blocks || !out_scores) return Q4_TQ_ERR_INVALID_ARG;
    if (tq_buf_has_nonfinite(q_idx_128, Q4_TQ_IDX_DIM)) {
        memset(out_scores, 0, (size_t)n_blocks * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint16_t *kb = bf16_blocks + (size_t)b * Q4_TQ_IDX_DIM;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t d = 0u; d < Q4_TQ_IDX_DIM; d += 4u) {
            const float k0 = q4_tq_bf16_to_f32(kb[d + 0u]);
            const float k1 = q4_tq_bf16_to_f32(kb[d + 1u]);
            const float k2 = q4_tq_bf16_to_f32(kb[d + 2u]);
            const float k3 = q4_tq_bf16_to_f32(kb[d + 3u]);
            if (tq_f32_is_nonfinite(k0) || tq_f32_is_nonfinite(k1) ||
                tq_f32_is_nonfinite(k2) || tq_f32_is_nonfinite(k3)) {
                memset(out_scores, 0, (size_t)n_blocks * sizeof(float));
                return Q4_TQ_ERR_NONFINITE;
            }
            s0 += q_idx_128[d + 0u] * k0;
            s1 += q_idx_128[d + 1u] * k1;
            s2 += q_idx_128[d + 2u] * k2;
            s3 += q_idx_128[d + 3u] * k3;
        }
        out_scores[b] = (s0 + s1) + (s2 + s3);
    }
    if (tq_buf_has_nonfinite(out_scores, n_blocks)) {
        memset(out_scores, 0, (size_t)n_blocks * sizeof(float));
        return Q4_TQ_ERR_NONFINITE;
    }
    return Q4_TQ_OK;
}

/* =========================================================================
 * 10. Deliverable 4: Exact Overflow-Safe Memory Footprint Planner
 * ========================================================================= */

static int tq_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static int tq_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return 0;
    *out = a + b;
    return 1;
}

void q4_tq_mem_cfg_qwen4_default(q4_tq_mem_cfg_t *cfg,
                                 uint32_t context_len_toks,
                                 q4_tq_kv_mode_t kv_mode,
                                 q4_tq_idx_mode_t idx_mode) {
    if (!cfg) return;
    cfg->n_qsa_layers           = Q4_TQ_QSA_LAYERS;
    cfg->kv_heads               = Q4_TQ_KV_HEADS;
    cfg->head_dim               = Q4_TQ_HEAD_DIM;
    cfg->idx_dim                = Q4_TQ_IDX_DIM;
    cfg->idx_r_block            = Q4_TQ_IDX_R_BLOCK;
    cfg->context_len_toks       = context_len_toks;
    cfg->allotrope_sidecar_toks = Q4_TQ_ALLOTROPE_SIDECAR_TOKS;
    cfg->kv_mode                = kv_mode;
    cfg->idx_mode               = idx_mode;
}

int q4_tq_plan_memory(const q4_tq_mem_cfg_t *cfg, q4_tq_mem_plan_t *out_plan) {
    if (!cfg || !out_plan) return Q4_TQ_ERR_INVALID_ARG;
    memset(out_plan, 0, sizeof(*out_plan));

    if (cfg->n_qsa_layers == 0u || cfg->kv_heads == 0u ||
        cfg->head_dim == 0u || (cfg->head_dim % 128u) != 0u ||
        cfg->idx_dim == 0u || (cfg->idx_dim % 64u) != 0u ||
        cfg->idx_r_block == 0u || cfg->context_len_toks == 0u) {
        return Q4_TQ_ERR_INVALID_ARG;
    }

    /* Per-head KV bytes (scales cleanly with head_dim / 64 and head_dim / 128) */
    const uint64_t blks64  = (uint64_t)(cfg->head_dim / 64u);
    const uint64_t blks128 = (uint64_t)(cfg->head_dim / 128u);
    uint64_t k_head_b = 0ULL;
    uint64_t v_head_b = 0ULL;
    switch (cfg->kv_mode) {
        case Q4_TQ_KV_TQ_K4V4:
            k_head_b = blks64 * (32ULL + 2ULL);   /* 4-bit data + per-64 FP16 scale */
            v_head_b = blks64 * 32ULL + blks128 * 2ULL; /* 4-bit data + per-128 FP16 scale */
            break;
        case Q4_TQ_KV_TQ_K4V3:
            k_head_b = blks64 * (32ULL + 2ULL);
            v_head_b = blks64 * 24ULL + blks128 * 2ULL; /* 3-bit data + per-128 FP16 scale */
            break;
        case Q4_TQ_KV_TQ_K3V3:
            k_head_b = blks64 * (24ULL + 2ULL);
            v_head_b = blks64 * 24ULL + blks128 * 2ULL;
            break;
        case Q4_TQ_KV_BASELINE_K8V4_G64:
            k_head_b = blks64 * (64ULL + 2ULL);
            v_head_b = blks64 * (32ULL + 2ULL);
            break;
        case Q4_TQ_KV_BASELINE_BF16:
            k_head_b = (uint64_t)cfg->head_dim * 2ULL;
            v_head_b = (uint64_t)cfg->head_dim * 2ULL;
            break;
        default:
            return Q4_TQ_ERR_INVALID_ARG;
    }

    uint64_t kv_per_head_b = 0ULL;
    uint64_t kv_bpt_u64    = 0ULL;
    if (!tq_add_u64(k_head_b, v_head_b, &kv_per_head_b) ||
        !tq_mul_u64(kv_per_head_b, (uint64_t)cfg->kv_heads, &kv_bpt_u64) ||
        kv_bpt_u64 > UINT32_MAX) {
        return Q4_TQ_ERR_OVERFLOW;
    }

    uint64_t idx_bpb_u64 = 0ULL;
    switch (cfg->idx_mode) {
        case Q4_TQ_IDX_BF16:
            idx_bpb_u64 = (uint64_t)cfg->idx_dim * 2ULL;
            break;
        case Q4_TQ_IDX_INT8_G128:
            idx_bpb_u64 = (uint64_t)cfg->idx_dim + ((uint64_t)cfg->idx_dim + 127ULL) / 128ULL * 2ULL;
            break;
        case Q4_TQ_IDX_TQ4B:
            idx_bpb_u64 = (uint64_t)(cfg->idx_dim / 64u) * (32ULL + 2ULL);
            break;
        default:
            return Q4_TQ_ERR_INVALID_ARG;
    }
    if (idx_bpb_u64 > UINT32_MAX) return Q4_TQ_ERR_OVERFLOW;

    const uint64_t n_idx_blks = ((uint64_t)cfg->context_len_toks + (uint64_t)cfg->idx_r_block - 1ULL)
                              / (uint64_t)cfg->idx_r_block;

    uint64_t lay_toks = 0ULL;
    uint64_t lay_blks = 0ULL;
    uint64_t kv_bytes = 0ULL;
    uint64_t idx_bytes = 0ULL;
    uint64_t kv_plus_idx = 0ULL;

    if (!tq_mul_u64((uint64_t)cfg->n_qsa_layers, (uint64_t)cfg->context_len_toks, &lay_toks) ||
        !tq_mul_u64((uint64_t)cfg->n_qsa_layers, n_idx_blks, &lay_blks) ||
        !tq_mul_u64(lay_toks, kv_bpt_u64, &kv_bytes) ||
        !tq_mul_u64(lay_blks, idx_bpb_u64, &idx_bytes) ||
        !tq_add_u64(kv_bytes, idx_bytes, &kv_plus_idx)) {
        return Q4_TQ_ERR_OVERFLOW;
    }

    /* Baselines (BF16 KV + BF16 Indexer, and Harmony K8V4_G64 + BF16 Indexer) */
    uint64_t bf16_bpt = 0ULL;
    uint64_t k8v4_bpt = 0ULL;
    uint64_t bf16_idx_bpb = (uint64_t)cfg->idx_dim * 2ULL;
    uint64_t bf16_kv_b = 0ULL;
    uint64_t bf16_idx_b = 0ULL;
    uint64_t bf16_tot_b = 0ULL;
    uint64_t k8v4_kv_b = 0ULL;
    uint64_t k8v4_tot_b = 0ULL;

    if (!tq_mul_u64((uint64_t)cfg->kv_heads, (uint64_t)cfg->head_dim * 4ULL, &bf16_bpt) ||
        !tq_mul_u64((uint64_t)cfg->kv_heads, blks64 * 100ULL, &k8v4_bpt) ||
        !tq_mul_u64(lay_toks, bf16_bpt, &bf16_kv_b) ||
        !tq_mul_u64(lay_blks, bf16_idx_bpb, &bf16_idx_b) ||
        !tq_add_u64(bf16_kv_b, bf16_idx_b, &bf16_tot_b) ||
        !tq_mul_u64(lay_toks, k8v4_bpt, &k8v4_kv_b) ||
        !tq_add_u64(k8v4_kv_b, bf16_idx_b, &k8v4_tot_b)) {
        return Q4_TQ_ERR_OVERFLOW;
    }

    /* Allotrope FP16 sink+recent sidecar (clamped to context_len_toks) */
    const uint64_t eff_side_toks = (cfg->allotrope_sidecar_toks <= cfg->context_len_toks)
                                       ? (uint64_t)cfg->allotrope_sidecar_toks
                                       : (uint64_t)cfg->context_len_toks;
    uint64_t lay_side_toks = 0ULL;
    uint64_t side_bytes = 0ULL;
    uint64_t side_net_delta = 0ULL;
    uint64_t total_with_side = 0ULL;
    if (!tq_mul_u64((uint64_t)cfg->n_qsa_layers, eff_side_toks, &lay_side_toks) ||
        !tq_mul_u64(lay_side_toks, bf16_bpt, &side_bytes) ||
        !tq_add_u64(kv_plus_idx, side_bytes, &total_with_side)) {
        return Q4_TQ_ERR_OVERFLOW;
    }
    if (bf16_bpt > kv_bpt_u64) {
        if (!tq_mul_u64(lay_side_toks, bf16_bpt - kv_bpt_u64, &side_net_delta)) {
            return Q4_TQ_ERR_OVERFLOW;
        }
    }

    const double inv_mib = 1.0 / (1024.0 * 1024.0);
    out_plan->kv_bytes_per_tok_layer            = (uint32_t)kv_bpt_u64;
    out_plan->idx_bytes_per_block               = (uint32_t)idx_bpb_u64;
    out_plan->n_idx_blocks_per_layer            = n_idx_blks;
    out_plan->kv_backing_bytes                  = kv_bytes;
    out_plan->indexer_bytes                     = idx_bytes;
    out_plan->kv_plus_indexer_bytes             = kv_plus_idx;
    out_plan->allotrope_sidecar_bytes           = side_bytes;
    out_plan->allotrope_sidecar_net_delta_bytes = side_net_delta;
    out_plan->total_with_sidecar_bytes          = total_with_side;
    out_plan->baseline_bf16_kv_bytes            = bf16_kv_b;
    out_plan->baseline_bf16_idx_bytes           = bf16_idx_b;
    out_plan->baseline_bf16_total_bytes         = bf16_tot_b;
    out_plan->baseline_k8v4_total_bytes         = k8v4_tot_b;
    out_plan->kv_backing_mib                    = (double)kv_bytes * inv_mib;
    out_plan->indexer_mib                       = (double)idx_bytes * inv_mib;
    out_plan->kv_plus_indexer_mib               = (double)kv_plus_idx * inv_mib;
    out_plan->total_with_sidecar_mib            = (double)total_with_side * inv_mib;
    out_plan->baseline_bf16_total_mib           = (double)bf16_tot_b * inv_mib;
    out_plan->compression_ratio_vs_bf16         = (kv_plus_idx > 0ULL) ? ((double)bf16_tot_b / (double)kv_plus_idx) : 0.0;
    out_plan->compression_ratio_with_sidecar    = (total_with_side > 0ULL) ? ((double)bf16_tot_b / (double)total_with_side) : 0.0;
    out_plan->compression_ratio_vs_k8v4         = (kv_plus_idx > 0ULL) ? ((double)k8v4_tot_b / (double)kv_plus_idx) : 0.0;
    return Q4_TQ_OK;
}
