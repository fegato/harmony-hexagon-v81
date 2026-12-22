/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_lmhead_w2.h — 2-Bit Gaussian Lloyd-Max FWHT-128 Nibble-LUT LM-Head
 * Shortlist binary ABI, portable ISO C11 reference helpers, and Hexagon
 * HVX V6_vlutvvb (vlut32) pure-assembly kernel prototypes.
 *
 * Clean-room Apache-2.0 implementation. The 2-bit FWHT-128 nibble-LUT
 * LM-head shortlist design is inspired by abdelkareemkobo/hexengine (MIT).
 *
 * Binary ABI (locked with hw_quant/pack_lmhead_w2_fwht128_sidecar.py):
 *   - Q4_QT_HVX_W2_LMHEAD       = 65
 *   - Q4_TID_LM_HEAD_2BIT       = 8
 *   - Q4_LAYOUT_HVX_TILE128_W2  = 9
 *   - fwht_block_size           = 128, fwht_seed = 0 (orthonormal H_128 / sqrt(128))
 *   - scale_exp_bias            = 0 (standard IEEE-754 FP16 per-row RMS sigma_v)
 *   - Optimal 4-level Gaussian Lloyd-Max centroids (Max 1960):
 *       q=0: -1.51041761  (w < -0.98159882 * sigma)
 *       q=1: -0.45278003  (-T <= w < 0)
 *       q=2: +0.45278003  (0 <= w < +T)
 *       q=3: +1.51041761  (w >= +T)
 *   - Payload (V % 128 == 0, K % 128 == 0, 127,636,480 B = 121.72 MiB @ 248320x2048):
 *       Plane 0 [0, V*(K/4)):       (V/128) contiguous TILE128 blocks, each [K/4, 128]
 *                                   where byte[jb*128 + r] packs 4 channels of row r:
 *                                   lo4 = (q[4*jb+0]&3) | ((q[4*jb+1]&3)<<2),
 *                                   hi4 = (q[4*jb+2]&3) | ((q[4*jb+3]&3)<<2).
 *       Plane 1 [V*(K/4), +V*2):    uint16_t alpha_f16[V] (128B-aligned).
 */
#ifndef Q4_LMHEAD_W2_H
#define Q4_LMHEAD_W2_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef Q4_QT_HVX_W2_LMHEAD
#define Q4_QT_HVX_W2_LMHEAD         65u
#endif

#ifndef Q4_TID_LM_HEAD_2BIT
#define Q4_TID_LM_HEAD_2BIT         8u
#endif

#ifndef Q4_LAYOUT_HVX_TILE128_W2
#define Q4_LAYOUT_HVX_TILE128_W2    9u
#endif

#define Q4_W2_TILE_ROWS             128u
#define Q4_W2_FWHT_BLK              128u
#define Q4_W2_LUT_BIAS              128
#define Q4_W2_MAX_BATCH_M           8u

/* Optimal 4-level Gaussian Lloyd-Max centroids & decision threshold (Max 1960). */
#define Q4_W2_LM_C_LO               0.45278003f
#define Q4_W2_LM_C_HI               1.51041761f
#define Q4_W2_LM_THRESH             0.98159882f

static inline size_t q4_w2_lmhead_tile_bytes(uint32_t K) {
    return (size_t)Q4_W2_TILE_ROWS * (size_t)(K >> 2);
}

static inline size_t q4_w2_lmhead_scales_off(uint32_t V, uint32_t K) {
    return (size_t)V * (size_t)(K >> 2);
}

static inline size_t q4_w2_lmhead_payload_bytes(uint32_t V, uint32_t K) {
    return (size_t)V * (size_t)(K >> 2) + (size_t)V * sizeof(uint16_t);
}

static inline uint32_t q4_w2_lmhead_lut_bytes(uint32_t K) {
    /* 8 channel pairs (16 channels) packed per 128B HVX vlut32 vector -> K * 8 B (16 KiB @ K=2048). */
    return (K >> 4) * 128u;
}

static inline uint16_t q4_w2_f32_to_f16_bits(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t man  = u & 0x7FFFFFu;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t m10 = (man + round_bit) >> shift;
        return (uint16_t)(sign | m10);
    }
    uint32_t h = sign | ((uint32_t)exp << 10) | ((man + 0x0FFFu + ((man >> 13) & 1u)) >> 13);
    return (uint16_t)h;
}

static inline float q4_w2_f16_to_f32_bits(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    uint32_t u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (man << 13);
    } else if (exp5 == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            /* Exact non-FTZ subnormal via Sterbenz subtraction (Law #23). */
            uint32_t m_bits = 0x3F000000u | man; /* 0.5f + man * 2^-24 */
            float mf = 0.0f;
            memcpy(&mf, &m_bits, 4);
            float v = mf - 0.5f;
            if (sign) v = -v;
            return v;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float out = 0.0f;
    memcpy(&out, &u, 4);
    return out;
}

/* Orthonormal unsigned FWHT-128 in-place: x_blk <- (H_128 / sqrt(128)) * x_blk. */
static inline void q4_w2_lmhead_fwht128_f32(float *x, uint32_t K) {
    const float inv_sqrt128 = 0.08838834764831845f; /* 1 / sqrt(128) */
    for (uint32_t base = 0u; base < K; base += 128u) {
        float *b = x + base;
        for (uint32_t len = 1u; len < 128u; len <<= 1) {
            const uint32_t step = len << 1;
            for (uint32_t i = 0u; i < 128u; i += step) {
                for (uint32_t j = 0u; j < len; ++j) {
                    const float u = b[i + j];
                    const float v = b[i + j + len];
                    b[i + j]       = u + v;
                    b[i + j + len] = u - v;
                }
            }
        }
        for (uint32_t i = 0u; i < 128u; ++i) b[i] *= inv_sqrt128;
    }
}

/* Build 128B-vectorized V6_vlutvvb (Rt=0..3) unsigned nibble-LUT for 1 rotated token.
 * Each 128B vector g covers 8 channel pairs p = 8*g + s (s=0..7) -> 16 channels:
 *   s=0 (Rt=0, idx  0..15): lut[g*128 +  0 + 2*n]
 *   s=1 (Rt=0, idx 16..31): lut[g*128 + 32 + 2*n]
 *   s=2 (Rt=1, idx 32..47): lut[g*128 + 64 + 2*n]
 *   s=3 (Rt=1, idx 48..63): lut[g*128 + 96 + 2*n]
 *   s=4 (Rt=2, idx 64..79): lut[g*128 +  1 + 2*n]
 *   s=5 (Rt=2, idx 80..95): lut[g*128 + 33 + 2*n]
 *   s=6 (Rt=3, idx 96..111):lut[g*128 + 65 + 2*n]
 *   s=7 (Rt=3, idx112..127):lut[g*128 + 97 + 2*n]
 * Stores ub = clamp(round((C[q0]*x0 + C[q1]*x1) * scale_x), -127, 127) + 128 in [1..255]. */
static inline void q4_w2_lmhead_build_lut_u8(const float *x_rot, uint32_t K,
                                             uint8_t *lut_u8, float *inv_scale_out) {
    const float c_tbl[4] = { -Q4_W2_LM_C_HI, -Q4_W2_LM_C_LO, Q4_W2_LM_C_LO, Q4_W2_LM_C_HI };
    const uint32_t n_pairs = K >> 1;
    float max_pair = 0.0f;
    for (uint32_t p = 0u; p < n_pairs; ++p) {
        const float a = fabsf(x_rot[2u * p]) + fabsf(x_rot[2u * p + 1u]);
        if (a > max_pair) max_pair = a;
    }
    max_pair *= Q4_W2_LM_C_HI;
    if (!(max_pair > 1e-30f)) {
        memset(lut_u8, (int)Q4_W2_LUT_BIAS, q4_w2_lmhead_lut_bytes(K));
        if (inv_scale_out) *inv_scale_out = 0.0f;
        return;
    }
    const float inv_scale = max_pair / 127.0f;
    const float scale_x   = 127.0f / max_pair;
    if (inv_scale_out) *inv_scale_out = inv_scale;

    const uint32_t n_g = K >> 4;
    for (uint32_t g = 0u; g < n_g; ++g) {
        uint8_t *lg = lut_u8 + (size_t)g * 128u;
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t p = g * 8u + s;
            const float x0 = x_rot[2u * p]     * scale_x;
            const float x1 = x_rot[2u * p + 1u] * scale_x;
            const uint32_t base = ((s & 3u) << 5) + (s >> 2);
            /* Antisymmetry: C[3-q] = -C[q] => val(15-n) = -val(n). */
            for (uint32_t n = 0u; n < 8u; ++n) {
                const float v = c_tbl[n & 3u] * x0 + c_tbl[(n >> 2) & 3u] * x1;
                int32_t qi = (int32_t)((v >= 0.0f) ? (v + 0.5f) : (v - 0.5f));
                if (qi >  127) qi =  127;
                if (qi < -127) qi = -127;
                lg[base + 2u * n]            = (uint8_t)(qi + Q4_W2_LUT_BIAS);
                lg[base + 2u * (15u - n)]    = (uint8_t)(-qi + Q4_W2_LUT_BIAS);
            }
        }
    }
}

/* Reference packer for one 128-row TILE128 block (input w_orig_128 is [128, K] FP32). */
static inline void q4_w2_lmhead_pack_tile128_ref(const float *w_orig_128, uint32_t K,
                                                 uint8_t *tile_out, uint16_t *alpha_f16_out) {
    float row_rot[2048];
    const uint32_t n_jb = K >> 2;
    for (uint32_t r = 0u; r < Q4_W2_TILE_ROWS; ++r) {
        memcpy(row_rot, w_orig_128 + (size_t)r * K, (size_t)K * sizeof(float));
        q4_w2_lmhead_fwht128_f32(row_rot, K);
        double sq = 0.0;
        for (uint32_t k = 0u; k < K; ++k) sq += (double)row_rot[k] * (double)row_rot[k];
        double mean_sq = sq / (double)K;
        if (mean_sq < 1e-12) mean_sq = 1e-12;
        const uint16_t h_sig = q4_w2_f32_to_f16_bits((float)sqrt(mean_sq));
        alpha_f16_out[r] = h_sig;
        const float thresh = Q4_W2_LM_THRESH * q4_w2_f16_to_f32_bits(h_sig);
        for (uint32_t jb = 0u; jb < n_jb; ++jb) {
            uint8_t packed = 0u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float w = row_rot[4u * jb + c];
                uint8_t q;
                if (w < -thresh)      q = 0u;
                else if (w < 0.0f)    q = 1u;
                else if (w < thresh)  q = 2u;
                else                  q = 3u;
                packed |= (uint8_t)(q << (2u * c));
            }
            tile_out[(size_t)jb * Q4_W2_TILE_ROWS + r] = packed;
        }
    }
}

/* Portable bit-exact ISO C11 reference for 128 rows x K channels (M=1). */
static inline void q4_w2_lmhead_tile128_k1_ref(const uint8_t *tile_w2,
                                               const uint8_t *lut_u8,
                                               uint32_t K,
                                               int32_t *acc_out_128) {
    const int32_t bias = (int32_t)(K << 6); /* (K/2) * 128 */
    uint32_t sum_u[Q4_W2_TILE_ROWS];
    memset(sum_u, 0, sizeof(sum_u));
    const uint32_t n_g = K >> 4;
    for (uint32_t g = 0u; g < n_g; ++g) {
        const uint8_t *lg = lut_u8 + (size_t)g * 128u;
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint8_t *wv = tile_w2 + (size_t)(g * 4u + j) * Q4_W2_TILE_ROWS;
            const uint32_t s_lo = j * 2u;
            const uint32_t s_hi = j * 2u + 1u;
            const uint32_t b_lo = ((s_lo & 3u) << 5) + (s_lo >> 2);
            const uint32_t b_hi = ((s_hi & 3u) << 5) + (s_hi >> 2);
            for (uint32_t r = 0u; r < Q4_W2_TILE_ROWS; ++r) {
                const uint8_t b = wv[r];
                sum_u[r] += (uint32_t)lg[b_lo + 2u * (b & 0x0Fu)]
                          + (uint32_t)lg[b_hi + 2u * ((b >> 4) & 0x0Fu)];
            }
        }
    }
    for (uint32_t r = 0u; r < Q4_W2_TILE_ROWS; ++r) {
        acc_out_128[r] = (int32_t)sum_u[r] - bias;
    }
}

static inline void q4_w2_lmhead_tile128_km_ref(const uint8_t *tile_w2,
                                               const uint8_t *lut_base,
                                               uint32_t lut_stride,
                                               uint32_t M,
                                               uint32_t K,
                                               int32_t *acc_out_m128) {
    for (uint32_t t = 0u; t < M; ++t) {
        q4_w2_lmhead_tile128_k1_ref(tile_w2,
                                    lut_base + (size_t)t * lut_stride,
                                    K,
                                    acc_out_m128 + (size_t)t * Q4_W2_TILE_ROWS);
    }
}

static inline void q4_w2_lmhead_scale_128_ref(const int32_t *acc_i32_128,
                                              const uint16_t *alpha_f16_128,
                                              float inv_scale_x,
                                              float *scores_f32_128) {
    for (uint32_t r = 0u; r < Q4_W2_TILE_ROWS; ++r) {
        scores_f32_128[r] = (float)acc_i32_128[r] * q4_w2_f16_to_f32_bits(alpha_f16_128[r]) * inv_scale_x;
    }
}

static inline uint32_t q4_w2_lmhead_scale_filter_128_ref(const int32_t *acc_i32_128,
                                                         const uint16_t *alpha_f16_128,
                                                         float inv_scale_x,
                                                         float thresh_f32,
                                                         float *scores_f32_128,
                                                         uint8_t *pass_mask_128) {
    uint32_t any = 0u;
    for (uint32_t r = 0u; r < Q4_W2_TILE_ROWS; ++r) {
        const float sc = (float)acc_i32_128[r] * q4_w2_f16_to_f32_bits(alpha_f16_128[r]) * inv_scale_x;
        const uint8_t ok = (thresh_f32 > sc) ? 0u : 1u;
        scores_f32_128[r] = sc;
        pass_mask_128[r]  = ok;
        any |= (uint32_t)ok;
    }
    return any;
}

#ifdef __hexagon__
/* Bare-metal Hexagon v79/v81/v85 HVX V6_vlutvvb + V6_vmpab_acc kernels (0 spills, 0 hazards). */
void q4_hvx_lmhead_w2_tile128_k1_v81(const uint8_t *tile_w2,
                                     const uint8_t *lut_u8,
                                     uint32_t K,
                                     int32_t *acc_out_128);

void q4_hvx_lmhead_w2_tile128_km_v81(const uint8_t *tile_w2,
                                     const uint8_t *lut_base,
                                     uint32_t lut_stride,
                                     uint32_t M,
                                     uint32_t K,
                                     int32_t *acc_out_m128);

void q4_hvx_lmhead_w2_scale_128_v81(const int32_t *acc_i32_128,
                                    const uint16_t *alpha_f16_128,
                                    float inv_scale_x,
                                    float *scores_f32_128);

uint32_t q4_hvx_lmhead_w2_scale_filter_128_v81(const int32_t *acc_i32_128,
                                               const uint16_t *alpha_f16_128,
                                               float inv_scale_x,
                                               float thresh_f32,
                                               float *scores_f32_128,
                                               uint8_t *pass_mask_128);
#endif /* __hexagon__ */

#ifdef __cplusplus
}
#endif

#endif /* Q4_LMHEAD_W2_H */
