/* SPDX-License-Identifier: Apache-2.0 */
/* q4_dequant_ref.c - Exact scalar C11 dequantizers & FWHT for all q4_qtype_t formats.
 * Supports BOTH Q4_LAYOUT_GGML_RAW (verbatim AoS GGML blocks) and Q4_LAYOUT_HVX_PLANAR
 * (128B-aligned SoA planes per docs/PACK_FORMAT_SPEC.md), plus scale_exp_bias guard.
 *
 * Strictly FP_CONTRACT OFF so float rounding matches Strata/ggml bit-for-bit!
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "q4_dsp_internal.h"
#include "../hw_quant/v4/fitq_ref.h"
#include "../hw_quant/v4/fitq2_ref.h"
#include <string.h>
#include <math.h>

static inline uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline float rd_f32(const uint8_t *p) {
    uint32_t u = rd_u32(p);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = (uint8_t)(q[j] & 63u);
        *m = (uint8_t)(q[j + 4] & 63u);
    } else {
        *d = (uint8_t)((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)   | ((q[j] >> 6) << 4));
    }
}

/* Exact power-of-two multiplier 2^(-bias) for subnormal FP16 scale boost guard. */
static inline float exp2_neg_bias(int8_t bias) {
    if (bias == 0) return 1.0f;
    int32_t e = 127 - (int32_t)bias;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    uint32_t u = (uint32_t)e << 23;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* IEEE/OCP FP8 E4M3FN -> FP32 (bias=7, no inf, 0x7F/0xFF = NaN). */
float q4_fp8_e4m3_to_f32(uint8_t bits) {
    uint32_t sign = (uint32_t)(bits & 0x80u) << 24;
    uint32_t exp4 = (bits >> 3) & 0x0Fu;
    uint32_t man3 = bits & 0x07u;
    if (exp4 == 0u) {
        if (man3 == 0u) {
            float z;
            memcpy(&z, &sign, 4);
            return z;
        }
        float v = (float)man3 * (1.0f / 512.0f); /* 2^-6 * (man/8) = man * 2^-9 */
        return sign ? -v : v;
    }
    if (exp4 == 15u && man3 == 7u) {
        uint32_t nan_u = sign | 0x7FC00000u;
        float nf;
        memcpy(&nf, &nan_u, 4);
        return nf;
    }
    uint32_t u = sign | ((exp4 + 120u) << 23) | (man3 << 20);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float reconstruct_hvx_level(uint32_t q, uint32_t bits, uint32_t qmode, float d) {
    if (qmode == Q4_QMODE_TWOS_COMP) {
        int32_t half = 1 << (bits - 1u);
        return d * (float)((int32_t)q - half);
    } else if (qmode == Q4_QMODE_SYM_ZERO) {
        int32_t mid = (1 << (bits - 1u)) - 1;
        return d * (float)((int32_t)q - mid);
    }
    /* Q4_QMODE_DEFAULT: symmetric mid-riser (2*q - (2^b - 1)) * d */
    int32_t c = (1 << bits) - 1;
    return d * (float)(2 * (int32_t)q - c);
}

size_t q4_trellis32_tile_bytes(uint16_t qtype) {
    if (qtype >= Q4_QT_FNT4_512 && qtype <= Q4_QT_FNT8_512) {
        return 64u + 1024u * (size_t)(4u + (qtype - Q4_QT_FNT4_512));
    }
    if (qtype >= Q4_QT_HVX_FNTI8_4_512 && qtype <= Q4_QT_HVX_FNTI8_8_512) {
        return 64u + 1024u * (size_t)(4u + (qtype - Q4_QT_HVX_FNTI8_4_512));
    }
    if (qtype >= Q4_QT_HVX_FITQ_T2 && qtype <= Q4_QT_HVX_FITQ_T4) {
        return (size_t)fitq_tile_words((int)(qtype - Q4_QT_HVX_FITQ_T2)) * 128u;
    }
    if (q4_qtype_is_fitq2(qtype)) {
        return (size_t)q4_fitq2_tile32_bytes(qtype);
    }
    return 0u;
}

static inline int8_t fnt_vavgrnd_s8(int8_t a, int8_t b) {
    return (int8_t)(((int32_t)a + (int32_t)b + 1) >> 1);
}

/* Clean-room Apache-2.0 fnt-hvx-i8-v1 (matches hw_quant/v3/fnt_ref.h bit-for-bit!). */
static inline void fnt_hvx_i8_4mpy_pair(uint16_t w, int8_t *o0, int8_t *o1) {
    uint16_t x0 = (uint16_t)(w ^ (w >> 8));
    uint16_t a  = (uint16_t)(x0 * 0x9E37u + 0x7F4Au);
    uint16_t ax = (uint16_t)(a ^ (a >> 8));
    uint16_t b  = (uint16_t)(ax * 0xC2B5u + 0x517Du);
    uint16_t bx = (uint16_t)(b ^ (b >> 8));
    uint16_t c  = (uint16_t)(bx * 0x85EBu + 0x27D5u);
    uint16_t cx = (uint16_t)(c ^ (c >> 8));
    uint16_t d  = (uint16_t)(cx * 0xB4C9u + 0x369Bu);
    int8_t s1_0 = fnt_vavgrnd_s8((int8_t)(a & 0xFFu), (int8_t)(b & 0xFFu));
    int8_t s1_1 = fnt_vavgrnd_s8((int8_t)(a >> 8),    (int8_t)(b >> 8));
    int8_t s2_0 = fnt_vavgrnd_s8((int8_t)(c & 0xFFu), (int8_t)(d & 0xFFu));
    int8_t s2_1 = fnt_vavgrnd_s8((int8_t)(c >> 8),    (int8_t)(d >> 8));
    *o0 = fnt_vavgrnd_s8(s1_0, s2_0);
    *o1 = fnt_vavgrnd_s8(s1_1, s2_1);
}

/* Verbatim Apache-2.0 tqllm fnt-c2w16-v1 (matches hw_quant/v3/fnt_ref.h bit-for-bit!). */
static inline void fnt_c2w16_pair(uint16_t w, float *o0, float *o1) {
    uint32_t y  = ((uint32_t)w * 0x9E3779B1u + 0x7F4A7C15u) & 0xFFFFu;
    uint32_t z  = y * 0x2C1B3C6Du + 0x9E3779B9u;
    uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    uint32_t a  = (z  & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint32_t b  = (z2 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint16_t h0 = q4_f32_to_f16_bits(q4_f16_to_f32_bits((uint16_t)a) +
                                     q4_f16_to_f32_bits((uint16_t)b));
    uint16_t h1 = q4_f32_to_f16_bits(q4_f16_to_f32_bits((uint16_t)(a >> 16)) +
                                     q4_f16_to_f32_bits((uint16_t)(b >> 16)));
    *o0 = q4_f16_to_f32_bits(h0);
    *o1 = q4_f16_to_f32_bits(h1);
}

static inline uint16_t fnt_read_sym_row(const uint8_t *stream, uint32_t k, uint32_t p) {
    uint32_t bit = p * k;
    uint32_t byte_i = bit >> 3;
    uint32_t sub = bit & 7u;
    uint32_t nbytes = 8u * k;
    uint32_t v = (uint32_t)stream[byte_i % nbytes] |
                 ((uint32_t)stream[(byte_i + 1u) % nbytes] << 8);
    return (uint16_t)((v >> sub) & ((1u << k) - 1u));
}

static int dequant_row_trellis32(uint16_t qtype, int8_t scale_exp_bias,
                                 const uint8_t *base, uint32_t row_idx,
                                 uint32_t K, float *out) {
    if ((K & 511u) != 0u || !q4_qtype_is_fnt_trellis(qtype)) return Q4_ERR_UNSUPPORTED_QT;
    const int is_i8 = q4_qtype_is_fnt_i8(qtype) ? 1 : 0;
    const uint32_t k = is_i8 ? (4u + (qtype - Q4_QT_HVX_FNTI8_4_512))
                             : (4u + (qtype - Q4_QT_FNT4_512));
    const size_t tbytes = 64u + 1024u * (size_t)k;
    const size_t half_b = 512u * (size_t)k;
    const uint32_t ng = K >> 9;
    const uint32_t rt = row_idx >> 5;
    const uint32_t r  = row_idx & 31u;
    const float inv_sh = exp2_neg_bias(scale_exp_bias);
    const uint32_t smask = (1u << (16u - k)) - 1u;

    for (uint32_t g = 0u; g < ng; g++) {
        const uint8_t *tile = base + ((size_t)rt * ng + g) * tbytes;
        const uint8_t *sc_p = tile + 2u * half_b;
        const float scale = q4_f16_to_f32_bits(rd_u16(sc_p + 2u * r)) * inv_sh;
        for (uint32_t h = 0u; h < 2u; h++) {
            const uint8_t *hp = tile + h * half_b;
            const uint8_t *lo4 = hp;
            const uint8_t *hi_base = hp + 2048u;
            for (uint32_t ls = 0u; ls < 2u; ls++) {
                const uint32_t lane = r * 2u + ls;
                uint32_t state = 0u;
                float *dst = out + (size_t)g * 512u + (size_t)(h * 2u + ls) * 128u;
                for (int pass = 0; pass < 2; pass++) {
                    uint32_t p0 = (pass == 0) ? 60u : 0u;
                    for (uint32_t p = p0; p < 64u; p++) {
                        const uint8_t *lp = lo4 + p * 32u;
                        uint16_t sym = (uint16_t)((lp[lane >> 1] >> ((lane & 1u) * 4u)) & 0xFu);
                        for (uint32_t b = 0u; b < k - 4u; b++) {
                            const uint8_t *bp = hi_base + (b * 64u + p) * 8u;
                            uint16_t bit = (uint16_t)((bp[lane >> 3] >> (lane & 7u)) & 1u);
                            sym |= (uint16_t)(bit << (4u + b));
                        }
                        uint16_t w = (uint16_t)((state << k) | sym);
                        state = (uint32_t)w & smask;
                        if (pass == 1) {
                            if (is_i8) {
                                int8_t a, bv;
                                fnt_hvx_i8_4mpy_pair(w, &a, &bv);
                                dst[2u * p]      = (float)a  * scale;
                                dst[2u * p + 1u] = (float)bv * scale;
                            } else {
                                float a, bv;
                                fnt_c2w16_pair(w, &a, &bv);
                                dst[2u * p]      = a  * scale;
                                dst[2u * p + 1u] = bv * scale;
                            }
                        }
                    }
                }
            }
        }
    }
    return Q4_OK;
}

static inline int32_t q4_quant_round_clamp_i8(float v) {
    if (!isfinite(v)) return 0;
    if (v >= 127.0f) return 127;
    if (v <= -127.0f) return -127;
    int32_t qi = (int32_t)((v >= 0.0f) ? (v + 0.5f) : (v - 0.5f));
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    return qi;
}

/* Quantize float[K] (K % 512 == 0) to symmetric int8 G=512 (half-away-from-zero, [-127, 127])
 * and pack into x_pack[K/4] uint32 matching TRELLIS32 2-stream step order for 0-shuffle vrmpy! */
void q4_quantize_q8_g512_pack(const float *x, uint32_t k, uint32_t *x_pack_out, float *d_out) {
    if (!x || !x_pack_out || !d_out) return;
    const uint32_t ng = k >> 9;
    int8_t qtmp[512];
    for (uint32_t g = 0u; g < ng; g++) {
        const float *xg = x + (size_t)g * 512u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 512u; i++) {
            const float xi = xg[i];
            if (!isfinite(xi)) continue;
            float a = fabsf(xi);
            if (a > amax) amax = a;
        }
        float d = isfinite(amax) ? (amax / 127.0f) : 0.0f;
        float inv = (d > 0.0f && isfinite(d)) ? (1.0f / d) : 0.0f;
        d_out[g] = d;
        for (uint32_t i = 0u; i < 512u; i++) {
            const float xi = xg[i];
            float v = isfinite(xi) ? (xi * inv) : 0.0f;
            qtmp[i] = (int8_t)q4_quant_round_clamp_i8(v);
        }
        uint32_t *dst = x_pack_out + (size_t)g * 128u;
        for (uint32_t p = 0u; p < 64u; p++) {
            uint32_t b0 = (uint8_t)qtmp[2u * p];
            uint32_t b1 = (uint8_t)qtmp[2u * p + 1u];
            uint32_t b2 = (uint8_t)qtmp[128u + 2u * p];
            uint32_t b3 = (uint8_t)qtmp[128u + 2u * p + 1u];
            dst[p] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint32_t c0 = (uint8_t)qtmp[256u + 2u * p];
            uint32_t c1 = (uint8_t)qtmp[256u + 2u * p + 1u];
            uint32_t c2 = (uint8_t)qtmp[384u + 2u * p];
            uint32_t c3 = (uint8_t)qtmp[384u + 2u * p + 1u];
            dst[64u + p] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        }
    }
}

size_t q4_tile32_bytes(uint16_t qtype, uint32_t k_cols) {
    switch (qtype) {
        case Q4_QT_HVX_Q8_G64: return (k_cols % 256u) ? 0u : (size_t)33u * k_cols;
        case Q4_QT_HVX_W6_G64: return (k_cols % 512u) ? 0u : (size_t)25u * k_cols;
        case Q4_QT_HVX_W4_G64: return (k_cols % 256u) ? 0u : (size_t)17u * k_cols;
        case Q4_QT_HVX_W3_G64: return (k_cols % 512u) ? 0u : (size_t)13u * k_cols;
        case Q4_QT_HVX_W2_G64: return (k_cols % 512u) ? 0u : (size_t)9u  * k_cols;
        default:               return 0u;
    }
}

static int dequant_row_tile32(uint16_t qtype, int8_t scale_exp_bias,
                              const uint8_t *base, uint32_t row_idx,
                              uint32_t K, float *out) {
    const size_t tbytes = q4_tile32_bytes(qtype, K);
    if (tbytes == 0u) return Q4_ERR_UNSUPPORTED_QT;
    const uint8_t *tile = base + (size_t)(row_idx >> 5) * tbytes;
    const uint32_t r    = row_idx & 31u;
    const uint32_t ng   = K >> 6;
    const float inv_sh  = exp2_neg_bias(scale_exp_bias);

    switch (qtype) {
        case Q4_QT_HVX_Q8_G64: {
            const int8_t  *qr = (const int8_t *)(tile + (size_t)r * K);
            const uint8_t *sr = tile + (size_t)32u * K + (size_t)r * ng * 2u;
            for (uint32_t g = 0u; g < ng; g++) {
                float s = q4_f16_to_f32_bits(rd_u16(sr + 2u * g)) * inv_sh;
                for (uint32_t i = 0u; i < 64u; i++) out[g * 64u + i] = (float)qr[g * 64u + i] * s;
            }
            return Q4_OK;
        }
        case Q4_QT_HVX_W4_G64: {
            const uint8_t *qr = tile + (size_t)r * (K >> 1);
            const uint8_t *sr = tile + (size_t)16u * K + (size_t)r * ng * 2u;
            for (uint32_t c = 0u; c < K; c += 256u) {
                const uint8_t *blk = qr + (c >> 1);
                uint32_t g0 = c >> 6;
                float s0 = q4_f16_to_f32_bits(rd_u16(sr + 2u * (g0 + 0u))) * inv_sh;
                float s1 = q4_f16_to_f32_bits(rd_u16(sr + 2u * (g0 + 1u))) * inv_sh;
                float s2 = q4_f16_to_f32_bits(rd_u16(sr + 2u * (g0 + 2u))) * inv_sh;
                float s3 = q4_f16_to_f32_bits(rd_u16(sr + 2u * (g0 + 3u))) * inv_sh;
                for (uint32_t i = 0u; i < 64u; i++) {
                    uint8_t b0 = blk[i], b1 = blk[i + 64u];
                    out[c + i]        = s0 * (float)(2 * (int)(b0 & 0x0Fu) - 15);
                    out[c + 64u + i]  = s1 * (float)(2 * (int)(b1 & 0x0Fu) - 15);
                    out[c + 128u + i] = s2 * (float)(2 * (int)(b0 >> 4)    - 15);
                    out[c + 192u + i] = s3 * (float)(2 * (int)(b1 >> 4)    - 15);
                }
            }
            return Q4_OK;
        }
        case Q4_QT_HVX_W2_G64: {
            const uint8_t *qr = tile + (size_t)r * (K >> 2);
            const uint8_t *sr = tile + (size_t)8u * K + (size_t)r * ng * 2u;
            for (uint32_t c = 0u; c < K; c += 512u) {
                const uint8_t *blk = qr + (c >> 2);
                for (uint32_t seg = 0u; seg < 4u; seg++) {
                    uint32_t sh = seg * 2u;
                    uint32_t g0 = (c >> 6) + seg * 2u;
                    float sa = q4_f16_to_f32_bits(rd_u16(sr + 2u * (g0 + 0u))) * inv_sh;
                    float sb = q4_f16_to_f32_bits(rd_u16(sr + 2u * (g0 + 1u))) * inv_sh;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        int qa = (blk[i]       >> sh) & 0x03;
                        int qb = (blk[i + 64u] >> sh) & 0x03;
                        out[c + seg * 128u + i]       = sa * (float)(2 * qa - 3);
                        out[c + seg * 128u + 64u + i] = sb * (float)(2 * qb - 3);
                    }
                }
            }
            return Q4_OK;
        }
        case Q4_QT_HVX_W3_G64: {
            const uint8_t *lor = tile + (size_t)r * (K >> 2);
            const uint8_t *hir = tile + (size_t)8u * K + (size_t)(r >> 1) * (K >> 2);
            const uint32_t hbase = (r & 1u) * 4u;
            const uint8_t *sr  = tile + (size_t)12u * K + (size_t)r * ng * 2u;
            for (uint32_t c = 0u; c < K; c += 512u) {
                const uint8_t *blo = lor + (c >> 2);
                const uint8_t *bhi = hir + (c >> 2);
                for (uint32_t seg = 0u; seg < 4u; seg++) {
                    uint32_t lsh = seg * 2u, hsh = hbase + seg;
                    uint32_t g0 = (c >> 6) + seg * 2u;
                    float sa = q4_f16_to_f32_bits(rd_u16(sr + 2u * (g0 + 0u))) * inv_sh;
                    float sb = q4_f16_to_f32_bits(rd_u16(sr + 2u * (g0 + 1u))) * inv_sh;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        int qa = ((blo[i]       >> lsh) & 0x03) | (((bhi[i]       >> hsh) & 1) << 2);
                        int qb = ((blo[i + 64u] >> lsh) & 0x03) | (((bhi[i + 64u] >> hsh) & 1) << 2);
                        out[c + seg * 128u + i]       = sa * (float)(2 * qa - 7);
                        out[c + seg * 128u + 64u + i] = sb * (float)(2 * qb - 7);
                    }
                }
            }
            return Q4_OK;
        }
        case Q4_QT_HVX_W6_G64: {
            const uint8_t *l4 = tile + (size_t)r * (K >> 1);
            const uint8_t *h2 = tile + (size_t)16u * K + (size_t)r * (K >> 2);
            const uint8_t *sr = tile + (size_t)24u * K + (size_t)r * ng * 2u;
            for (uint32_t c = 0u; c < K; c += 512u) {
                const uint8_t *bh = h2 + (c >> 2);
                for (uint32_t seg = 0u; seg < 4u; seg++) {
                    const uint8_t *bl = l4 + ((c + (seg & 2u) * 128u) >> 1);
                    uint32_t nsh = (seg & 1u) * 4u, hsh = seg * 2u;
                    uint32_t g0 = (c >> 6) + seg * 2u;
                    float sa = q4_f16_to_f32_bits(rd_u16(sr + 2u * (g0 + 0u))) * inv_sh;
                    float sb = q4_f16_to_f32_bits(rd_u16(sr + 2u * (g0 + 1u))) * inv_sh;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        int qa = ((bl[i]       >> nsh) & 0x0F) | (((bh[i]       >> hsh) & 3) << 4);
                        int qb = ((bl[i + 64u] >> nsh) & 0x0F) | (((bh[i + 64u] >> hsh) & 3) << 4);
                        out[c + seg * 128u + i]       = sa * (float)(2 * qa - 63);
                        out[c + seg * 128u + 64u + i] = sb * (float)(2 * qb - 63);
                    }
                }
            }
            return Q4_OK;
        }
        default:
            return Q4_ERR_UNSUPPORTED_QT;
    }
}

int q4_dequant_row_ref(uint16_t qtype, uint8_t layout_mode, uint32_t qmode,
                       int8_t scale_exp_bias, const uint8_t *base,
                       const uint32_t *plane_off, uint32_t row_idx,
                       uint32_t n_cols, float *out) {
    if (!base || !out || n_cols == 0u) return Q4_ERR_INVALID_ARG;
    if (layout_mode == Q4_LAYOUT_HVX_TILE32) {
        return dequant_row_tile32(qtype, scale_exp_bias, base, row_idx, n_cols, out);
    }
    if (layout_mode == Q4_LAYOUT_HVX_TRELLIS32) {
        return dequant_row_trellis32(qtype, scale_exp_bias, base, row_idx, n_cols, out);
    }
    if (layout_mode == Q4_LAYOUT_HVX_FITQ32) {
        q4_fitq_mat_hdr_t hdr;
        memcpy(&hdr, base, sizeof(hdr));
        if (hdr.magic != Q4_FITQ_MAT_MAGIC) return Q4_ERR_BAD_MAGIC;
        const uint32_t nw = fitq_tile_words((int)hdr.code_id);
        if (nw == 0u || hdr.n_rows == 0u || (hdr.n_rows & 511u) != 0u ||
            hdr.n_cols == 0u || (hdr.n_cols & 15u) != 0u ||
            row_idx >= hdr.n_rows || n_cols != hdr.n_cols ||
            hdr.tiles_off < 128u || (hdr.tiles_off & 127u) != 0u ||
            hdr.srow_off < 128u || (hdr.srow_off & 127u) != 0u) {
            return Q4_ERR_INVALID_ARG;
        }
        if ((hdr.rot_in > 1u && ((hdr.rot_in & (hdr.rot_in - 1u)) != 0u || (hdr.n_cols % hdr.rot_in) != 0u)) ||
            (hdr.rot_out > 1u && ((hdr.rot_out & (hdr.rot_out - 1u)) != 0u || (hdr.n_rows % hdr.rot_out) != 0u))) {
            return Q4_ERR_INVALID_ARG;
        }
        const uint32_t band = row_idx >> 9;
        const uint32_t lane = (row_idx >> 4) & 31u;
        const uint32_t r    = row_idx & 15u;
        const uint32_t n_kt = n_cols >> 4;
        const uint64_t r_bands = hdr.n_rows >> 9;
        const uint64_t tile_bytes = r_bands * (uint64_t)n_kt * (uint64_t)nw * 128ULL;
        const uint64_t srow_bytes = (uint64_t)hdr.n_rows * 2ULL;
        if (tile_bytes > (uint64_t)SIZE_MAX || (uint64_t)hdr.tiles_off > (uint64_t)SIZE_MAX - tile_bytes ||
            srow_bytes > (uint64_t)SIZE_MAX || (uint64_t)hdr.srow_off > (uint64_t)SIZE_MAX - srow_bytes) {
            return Q4_ERR_INVALID_ARG;
        }
        const uint32_t *bt  = (const uint32_t *)(base + hdr.tiles_off) + (size_t)band * n_kt * nw * 32u;
        const float sr = q4_f16_to_f32_bits(rd_u16(base + hdr.srow_off + (size_t)row_idx * 2u));
        const float sc = hdr.unit_f32 * sr * (1.0f / 256.0f);
        uint8_t tile_u8[256];
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            fitq_decode_tile32_lane(bt + (size_t)kt * nw * 32u, lane, (int)hdr.code_id, tile_u8, NULL);
            for (uint32_t c = 0u; c < 16u; ++c) {
                out[kt * 16u + c] = (float)(256 * (int32_t)tile_u8[r * 16u + c] - hdr.c256) * sc;
            }
        }
        return Q4_OK;
    }
    if (layout_mode == Q4_LAYOUT_HVX_FITQ2_32) {
        q4_fitq2_mat_hdr_t hdr;
        memcpy(&hdr, base, sizeof(hdr));
        if (hdr.magic != Q4_FITQ2_MAT_MAGIC) return Q4_ERR_BAD_MAGIC;
        if (hdr.version != Q4_FITQ2_MAT_VERSION) return Q4_ERR_INVALID_ARG;
        if ((hdr.flags & Q4_FITQ2_FLAG_SROW_FP32) == 0u) return Q4_ERR_INVALID_ARG;
        if (!q4_qtype_is_fitq2_any(qtype)) return Q4_ERR_UNSUPPORTED_QT;
        if ((uint16_t)(Q4_QT_HVX_FITQ2_FQ0P5 + hdr.code_id) != qtype) return Q4_ERR_UNSUPPORTED_QT;
        const uint32_t expect_nw = q4_fitq2_tile_words(qtype);
        if (expect_nw == 0u || hdr.tile_words != expect_nw) return Q4_ERR_INVALID_ARG;
        const float expect_centre = fitq2_code_centre((int)hdr.code_id);
        if (!isfinite(hdr.unit_f32) || hdr.unit_f32 <= 0.0f || hdr.centre_f32 != expect_centre) {
            return Q4_ERR_INVALID_ARG;
        }
        if (hdr.a8_block_size != 0u &&
            (hdr.a8_block_size < 16u || (hdr.a8_block_size & (hdr.a8_block_size - 1u)) != 0u)) {
            return Q4_ERR_INVALID_ARG;
        }
        if (hdr.n_rows == 0u || (hdr.n_rows & 15u) != 0u ||
            hdr.n_cols == 0u || (hdr.n_cols & 15u) != 0u ||
            row_idx >= hdr.n_rows || n_cols != hdr.n_cols ||
            hdr.tiles_off < 128u || (hdr.tiles_off & 127u) != 0u ||
            hdr.srow_off < 128u || (hdr.srow_off & 127u) != 0u) {
            return Q4_ERR_INVALID_ARG;
        }
        if ((hdr.rot_in > 1u && ((hdr.rot_in & (hdr.rot_in - 1u)) != 0u || (hdr.n_cols % hdr.rot_in) != 0u)) ||
            (hdr.rot_out > 1u && ((hdr.rot_out & (hdr.rot_out - 1u)) != 0u || (hdr.n_rows % hdr.rot_out) != 0u))) {
            return Q4_ERR_INVALID_ARG;
        }
        if ((hdr.flags & Q4_FITQ2_FLAG_IN_SIGNS) != 0u &&
            (hdr.insign_off < 128u || (hdr.insign_off & 127u) != 0u)) {
            return Q4_ERR_INVALID_ARG;
        }
        if ((hdr.flags & Q4_FITQ2_FLAG_OUT_SIGNS) != 0u &&
            (hdr.outsign_off < 128u || (hdr.outsign_off & 127u) != 0u)) {
            return Q4_ERR_INVALID_ARG;
        }
        const uint64_t r_bands    = ((uint64_t)hdr.n_rows + 511ULL) >> 9;
        const uint64_t n_kt64     = (uint64_t)hdr.n_cols >> 4;
        const uint64_t tile_bytes = (hdr.code_id == FITQ2_CODE_PLAIN8)
            ? ((uint64_t)hdr.n_rows * (uint64_t)hdr.n_cols)
            : (r_bands * n_kt64 * (uint64_t)expect_nw * 128ULL);
        const uint64_t srow_bytes = (uint64_t)hdr.n_rows * 4ULL;
        const uint64_t in_bytes   = (((uint64_t)hdr.n_cols + 31ULL) >> 5) * 4ULL;
        const uint64_t out_bytes  = (((uint64_t)hdr.n_rows + 31ULL) >> 5) * 4ULL;
        if (tile_bytes > (uint64_t)SIZE_MAX || (uint64_t)hdr.tiles_off > (uint64_t)SIZE_MAX - tile_bytes ||
            srow_bytes > (uint64_t)SIZE_MAX || (uint64_t)hdr.srow_off > (uint64_t)SIZE_MAX - srow_bytes) {
            return Q4_ERR_INVALID_ARG;
        }
        if (hdr.total_bytes != 0u) {
            const uint64_t cap = (uint64_t)hdr.total_bytes;
            if (cap < 128ULL ||
                (uint64_t)hdr.tiles_off > cap || tile_bytes > cap - (uint64_t)hdr.tiles_off ||
                (uint64_t)hdr.srow_off > cap  || srow_bytes > cap - (uint64_t)hdr.srow_off) {
                return Q4_ERR_INVALID_ARG;
            }
            if ((hdr.flags & Q4_FITQ2_FLAG_IN_SIGNS) != 0u &&
                ((uint64_t)hdr.insign_off > cap || in_bytes > cap - (uint64_t)hdr.insign_off)) {
                return Q4_ERR_INVALID_ARG;
            }
            if ((hdr.flags & Q4_FITQ2_FLAG_OUT_SIGNS) != 0u &&
                ((uint64_t)hdr.outsign_off > cap || out_bytes > cap - (uint64_t)hdr.outsign_off)) {
                return Q4_ERR_INVALID_ARG;
            }
        }
        const float sr = rd_f32(base + hdr.srow_off + (size_t)row_idx * 4u);
        if (!isfinite(sr)) return Q4_ERR_INVALID_ARG;
        if (hdr.code_id == FITQ2_CODE_PLAIN8) {
            const uint8_t *row_u8 = base + hdr.tiles_off + (size_t)row_idx * n_cols;
            for (uint32_t c = 0u; c < n_cols; ++c) {
                out[c] = sr * (float)((int32_t)row_u8[c] - 128);
            }
            return Q4_OK;
        }
        const uint32_t band        = row_idx >> 9;
        const uint32_t lane        = (row_idx >> 4) & 31u;
        const uint32_t r           = row_idx & 15u;
        const uint32_t n_kt        = n_cols >> 4;
        const uint32_t r_bands_u32 = (uint32_t)r_bands;
        const uint8_t *tiles_bytes = base + hdr.tiles_off;
        const int in_major         = (hdr.flags & Q4_FITQ2_FLAG_TILE_INMAJOR) != 0u;
        const fitq2_code_t *code   = fitq2_code_by_id((int)hdr.code_id);
        if (!code) return Q4_ERR_UNSUPPORTED_QT;
        uint32_t tile_w[FITQ2_MAX_TILE_WORDS];
        uint8_t tile_u8[256];
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            const size_t st_idx = in_major
                ? ((size_t)kt * r_bands_u32 + band)
                : ((size_t)band * n_kt + kt);
            const uint8_t *st_bytes = tiles_bytes + st_idx * (size_t)expect_nw * 128u;
            for (uint32_t w = 0u; w < expect_nw; ++w) {
                tile_w[w] = rd_u32(st_bytes + ((size_t)w * 32u + lane) * 4u);
            }
            if (fitq2_decode_ring_s8(code, tile_w, 256u, tile_u8, NULL) != FITQ2_OK) {
                return Q4_ERR_INVALID_ARG;
            }
            for (uint32_t c = 0u; c < 16u; ++c) {
                out[kt * 16u + c] = fitq2_dequant_f32(tile_u8[r * 16u + c],
                                                      hdr.centre_f32, hdr.unit_f32, sr);
            }
        }
        return Q4_OK;
    }
    const int is_planar = (layout_mode == Q4_LAYOUT_HVX_PLANAR);
    const float bias_mul = exp2_neg_bias(scale_exp_bias);

    /* Uncompressed / elementwise types */
    if (qtype == Q4_QT_F32) {
        memcpy(out, base + (size_t)row_idx * n_cols * 4u, (size_t)n_cols * 4u);
        return Q4_OK;
    }
    if (qtype == Q4_QT_F16) {
        const uint8_t *p = base + (size_t)row_idx * n_cols * 2u;
        for (uint32_t i = 0u; i < n_cols; i++) out[i] = q4_f16_to_f32_bits(rd_u16(p + 2u * i)) * bias_mul;
        return Q4_OK;
    }
    if (qtype == Q4_QT_BF16) {
        const uint8_t *p = base + (size_t)row_idx * n_cols * 2u;
        for (uint32_t i = 0u; i < n_cols; i++) out[i] = q4_bf16_to_f32_bits(rd_u16(p + 2u * i)) * bias_mul;
        return Q4_OK;
    }
    if (qtype == Q4_QT_HVX_P12_BF16) {
        q4_p12_mat_hdr_t hdr;
        int vrc = q4_p12_validate_blob(base, 0u, n_cols, 0ULL, &hdr);
        if (vrc != Q4_OK) return vrc;
        if (row_idx >= hdr.n_rows) return Q4_ERR_INVALID_ARG;
        const uint8_t *sm_r = base + hdr.sm_off + (size_t)row_idx * n_cols;
        const uint8_t *ex_r = base + hdr.ex_off + (size_t)row_idx * (n_cols >> 1);
        if (hdr.flags & Q4_P12_FLAG_EX_SPLIT256) {
            const uint32_t n_blk = n_cols >> 8;
            for (uint32_t b = 0u; b < n_blk; b++) {
                const uint8_t *smb = sm_r + (size_t)b * 256u;
                const uint8_t *exb = ex_r + (size_t)b * 128u;
                float *ob = out + (size_t)b * 256u;
                for (uint32_t j = 0u; j < 128u; j++) {
                    uint8_t eb = exb[j];
                    uint8_t s0 = smb[j];
                    uint8_t s1 = smb[128u + j];
                    uint16_t bf0 = (uint16_t)(((uint32_t)(s0 & 0x80u) << 8) |
                                              ((uint32_t)hdr.exp_lut[eb & 0x0Fu] << 7) |
                                              (uint32_t)(s0 & 0x7Fu));
                    uint16_t bf1 = (uint16_t)(((uint32_t)(s1 & 0x80u) << 8) |
                                              ((uint32_t)hdr.exp_lut[eb >> 4] << 7) |
                                              (uint32_t)(s1 & 0x7Fu));
                    ob[j]        = q4_bf16_to_f32_bits(bf0);
                    ob[128u + j] = q4_bf16_to_f32_bits(bf1);
                }
            }
        } else {
            const uint32_t half_k = n_cols >> 1;
            for (uint32_t i = 0u; i < half_k; i++) {
                uint8_t eb = ex_r[i];
                uint8_t s0 = sm_r[2u * i];
                uint8_t s1 = sm_r[2u * i + 1u];
                uint16_t bf0 = (uint16_t)(((uint32_t)(s0 & 0x80u) << 8) |
                                          ((uint32_t)hdr.exp_lut[eb & 0x0Fu] << 7) |
                                          (uint32_t)(s0 & 0x7Fu));
                uint16_t bf1 = (uint16_t)(((uint32_t)(s1 & 0x80u) << 8) |
                                          ((uint32_t)hdr.exp_lut[eb >> 4] << 7) |
                                          (uint32_t)(s1 & 0x7Fu));
                out[2u * i]      = q4_bf16_to_f32_bits(bf0);
                out[2u * i + 1u] = q4_bf16_to_f32_bits(bf1);
            }
        }
        const uint32_t *rp = (const uint32_t *)(base + hdr.rowptr_off);
        uint32_t ks = rp[row_idx];
        uint32_t ke = rp[row_idx + 1u];
        if (ks < ke) {
            const uint32_t *ec = (const uint32_t *)(base + hdr.ecol_off);
            const float    *ev = (const float    *)(base + hdr.ev_off);
            for (uint32_t k = ks; k < ke && k < hdr.nnz_esc; k++) {
                uint32_t col = ec[k];
                if (col < n_cols) out[col] = ev[k];
            }
        }
        if (bias_mul != 1.0f) {
            for (uint32_t i = 0u; i < n_cols; i++) out[i] *= bias_mul;
        }
        return Q4_OK;
    }
    if (qtype == Q4_QT_HVX_FP8_E4M3) {
        const uint8_t *p = base + (size_t)row_idx * n_cols;
        for (uint32_t i = 0u; i < n_cols; i++) out[i] = q4_fp8_e4m3_to_f32(p[i]) * bias_mul;
        return Q4_OK;
    }
    if (qtype == Q4_QT_HVX_W1_SIGN) {
        if (n_cols & 63u) return Q4_ERR_INVALID_ARG;
        const uint8_t *p = base + (size_t)row_idx * (n_cols >> 3);
        for (uint32_t i = 0u; i < n_cols; i++) {
            out[i] = ((p[i >> 3] >> (i & 7u)) & 1u) ? 1.0f : -1.0f;
        }
        return Q4_OK;
    }

    const uint32_t blk_elems = q4_qtype_block_elems(qtype);
    const uint32_t blk_bytes = q4_qtype_block_bytes(qtype);
    if (blk_elems == 0u || (n_cols % blk_elems) != 0u) return Q4_ERR_UNSUPPORTED_QT;
    if (is_planar && !plane_off) return Q4_ERR_INVALID_ARG;

    const uint32_t nb_row = n_cols / blk_elems;
    const size_t   b0     = (size_t)row_idx * nb_row;

    for (uint32_t ib = 0u; ib < nb_row; ib++) {
        const size_t bidx = b0 + ib;
        float *y = out + (size_t)ib * blk_elems;

        switch (qtype) {
            case Q4_QT_Q4_0: {
                const uint8_t *dp = is_planar ? (base + plane_off[0] + bidx * 2u)  : (base + bidx * blk_bytes);
                const uint8_t *qp = is_planar ? (base + plane_off[1] + bidx * 16u) : (dp + 2u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int j = 0; j < 16; j++) {
                    y[j]      = (float)((int)(qp[j] & 0xFu) - 8) * d;
                    y[j + 16] = (float)((int)(qp[j] >> 4)   - 8) * d;
                }
                break;
            }
            case Q4_QT_Q8_0: {
                const uint8_t *dp = is_planar ? (base + plane_off[0] + bidx * 2u)  : (base + bidx * blk_bytes);
                const int8_t  *qp = (const int8_t *)(is_planar ? (base + plane_off[1] + bidx * 32u) : (dp + 2u));
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int j = 0; j < 32; j++) y[j] = (float)qp[j] * d;
                break;
            }
            case Q4_QT_IQ4_NL: {
                const uint8_t *dp = is_planar ? (base + plane_off[0] + bidx * 2u)  : (base + bidx * blk_bytes);
                const uint8_t *qp = is_planar ? (base + plane_off[1] + bidx * 16u) : (dp + 2u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int j = 0; j < 16; j++) {
                    y[j]      = d * (float)q4_kvalues_iq4nl[qp[j] & 0xFu];
                    y[j + 16] = d * (float)q4_kvalues_iq4nl[qp[j] >> 4];
                }
                break;
            }
            case Q4_QT_Q2_K: {
                const uint8_t *raw = base + bidx * blk_bytes;
                const uint8_t *sc  = is_planar ? (base + plane_off[1] + bidx * 16u) : raw;
                const uint8_t *qs  = is_planar ? (base + plane_off[2] + bidx * 64u) : (raw + 16u);
                const uint8_t *dm  = is_planar ? (base + plane_off[0] + bidx * 4u)  : (raw + 80u);
                const float d    = q4_f16_to_f32_bits(rd_u16(dm)) * bias_mul;
                const float dmin = q4_f16_to_f32_bits(rd_u16(dm + 2u)) * bias_mul;
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; j++) {
                        uint8_t s0 = sc[is++];
                        float dl = d * (float)(s0 & 0xFu);
                        float ml = dmin * (float)(s0 >> 4);
                        for (int l = 0; l < 16; l++) *y++ = dl * (float)(int8_t)((qs[l] >> shift) & 3u) - ml;
                        uint8_t s1 = sc[is++];
                        dl = d * (float)(s1 & 0xFu);
                        ml = dmin * (float)(s1 >> 4);
                        for (int l = 0; l < 16; l++) *y++ = dl * (float)(int8_t)((qs[l + 16] >> shift) & 3u) - ml;
                        shift += 2;
                    }
                    qs += 32;
                }
                break;
            }
            case Q4_QT_Q3_K: {
                const uint8_t *raw = base + bidx * blk_bytes;
                const uint8_t *hm  = is_planar ? (base + plane_off[3] + bidx * 32u) : raw;
                const uint8_t *qs  = is_planar ? (base + plane_off[2] + bidx * 64u) : (raw + 32u);
                const uint8_t *sc  = is_planar ? (base + plane_off[1] + bidx * 12u) : (raw + 96u);
                const uint8_t *dp  = is_planar ? (base + plane_off[0] + bidx * 2u)  : (raw + 108u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                int u[16];
                for (int t = 0; t < 16; t++) {
                    int lo4 = (t < 8) ? (sc[t] & 15) : (sc[t - 8] >> 4);
                    int hi2 = (sc[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
                    u[t] = lo4 + 16 * hi2;
                }
                for (int h = 0; h < 2; h++) {
                    for (int s = 0; s < 4; s++) {
                        for (int l = 0; l < 32; l++) {
                            int e  = 128 * h + 32 * s + l;
                            int lo = (qs[32 * h + l] >> (2 * s)) & 3;
                            int hb = (hm[l] >> (4 * h + s)) & 1;
                            int q3 = hb ? lo : (lo - 4);
                            y[e] = (d * (float)(u[e >> 4] - 32)) * (float)q3;
                        }
                    }
                }
                break;
            }
            case Q4_QT_Q4_K: {
                const uint8_t *raw = base + bidx * blk_bytes;
                const uint8_t *dm  = is_planar ? (base + plane_off[0] + bidx * 4u)   : raw;
                const uint8_t *sc  = is_planar ? (base + plane_off[1] + bidx * 12u)  : (raw + 4u);
                const uint8_t *qs  = is_planar ? (base + plane_off[2] + bidx * 128u) : (raw + 16u);
                const float d    = q4_f16_to_f32_bits(rd_u16(dm)) * bias_mul;
                const float dmin = q4_f16_to_f32_bits(rd_u16(dm + 2u)) * bias_mul;
                for (int g = 0; g < 4; g++) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(2 * g,     sc, &sc0, &m0);
                    get_scale_min_k4(2 * g + 1, sc, &sc1, &m1);
                    const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
                    const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
                    for (int l = 0; l < 32; l++) {
                        uint8_t byte = qs[32 * g + l];
                        y[64 * g + l]      = (d0 * (float)(byte & 15u)) - n0;
                        y[64 * g + 32 + l] = (d1 * (float)(byte >> 4))  - n1;
                    }
                }
                break;
            }
            case Q4_QT_Q5_K: {
                const uint8_t *raw = base + bidx * blk_bytes;
                const uint8_t *dm  = is_planar ? (base + plane_off[0] + bidx * 4u)   : raw;
                const uint8_t *sc  = is_planar ? (base + plane_off[1] + bidx * 12u)  : (raw + 4u);
                const uint8_t *qh  = is_planar ? (base + plane_off[3] + bidx * 32u)  : (raw + 16u);
                const uint8_t *qs  = is_planar ? (base + plane_off[2] + bidx * 128u) : (raw + 48u);
                const float d    = q4_f16_to_f32_bits(rd_u16(dm)) * bias_mul;
                const float dmin = q4_f16_to_f32_bits(rd_u16(dm + 2u)) * bias_mul;
                for (int g = 0; g < 4; g++) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(2 * g,     sc, &sc0, &m0);
                    get_scale_min_k4(2 * g + 1, sc, &sc1, &m1);
                    const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
                    const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
                    for (int l = 0; l < 32; l++) {
                        uint8_t byte = qs[32 * g + l];
                        int q0 = (byte & 15) | (((qh[l] >> (2 * g)) & 1) << 4);
                        int q1 = (byte >> 4) | (((qh[l] >> (2 * g + 1)) & 1) << 4);
                        y[64 * g + l]      = (d0 * (float)q0) - n0;
                        y[64 * g + 32 + l] = (d1 * (float)q1) - n1;
                    }
                }
                break;
            }
            case Q4_QT_Q6_K: {
                const uint8_t *raw = base + bidx * blk_bytes;
                const uint8_t *ql  = is_planar ? (base + plane_off[2] + bidx * 128u) : raw;
                const uint8_t *qh  = is_planar ? (base + plane_off[3] + bidx * 64u)  : (raw + 128u);
                const int8_t  *sc  = (const int8_t *)(is_planar ? (base + plane_off[1] + bidx * 16u) : (raw + 192u));
                const uint8_t *dp  = is_planar ? (base + plane_off[0] + bidx * 2u)   : (raw + 208u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int n = 0; n < 2; n++) {
                    for (int l = 0; l < 32; l++) {
                        uint8_t h = qh[32 * n + l];
                        uint8_t a = ql[64 * n + l];
                        uint8_t c = ql[64 * n + 32 + l];
                        int q0 = ((a & 15) | (((h >> 0) & 3) << 4)) - 32;
                        int q1 = ((c & 15) | (((h >> 2) & 3) << 4)) - 32;
                        int q2 = ((a >> 4) | (((h >> 4) & 3) << 4)) - 32;
                        int q3 = ((c >> 4) | (((h >> 6) & 3) << 4)) - 32;
                        int s  = 8 * n + (l >> 4);
                        float *o = y + 128 * n + l;
                        o[0]  = (d * (float)sc[s + 0]) * (float)q0;
                        o[32] = (d * (float)sc[s + 2]) * (float)q1;
                        o[64] = (d * (float)sc[s + 4]) * (float)q2;
                        o[96] = (d * (float)sc[s + 6]) * (float)q3;
                    }
                }
                break;
            }
            case Q4_QT_Q8_K: {
                const uint8_t *raw = base + bidx * blk_bytes;
                const uint8_t *dp  = is_planar ? (base + plane_off[0] + bidx * 4u)   : raw;
                const int8_t  *qs  = (const int8_t *)(is_planar ? (base + plane_off[2] + bidx * 256u) : (raw + 4u));
                const float d = rd_f32(dp) * bias_mul;
                for (int j = 0; j < 256; j++) y[j] = d * (float)qs[j];
                break;
            }
            case Q4_QT_IQ4_XS: {
                const uint8_t *raw = base + bidx * blk_bytes;
                const uint8_t *dp  = is_planar ? (base + plane_off[0] + bidx * 2u)   : raw;
                const uint8_t *shp = is_planar ? (base + plane_off[1] + bidx * 2u)   : (raw + 2u);
                const uint8_t *sl  = is_planar ? (base + plane_off[2] + bidx * 4u)   : (raw + 4u);
                const uint8_t *qs  = is_planar ? (base + plane_off[3] + bidx * 128u) : (raw + 8u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                const uint16_t sh = rd_u16(shp);
                for (int s = 0; s < 8; s++) {
                    int ls = ((sl[s >> 1] >> (4 * (s & 1))) & 15) | (((sh >> (2 * s)) & 3) << 4);
                    float dl = d * (float)(ls - 32);
                    for (int j = 0; j < 16; j++) {
                        uint8_t q = qs[16 * s + j];
                        y[32 * s + j]      = dl * (float)q4_kvalues_iq4nl[q & 15u];
                        y[32 * s + 16 + j] = dl * (float)q4_kvalues_iq4nl[q >> 4];
                    }
                }
                break;
            }
            case Q4_QT_IQ3_XXS: {
                const uint8_t *raw = base + bidx * blk_bytes;
                const uint8_t *dp  = is_planar ? (base + plane_off[0] + bidx * 2u)  : raw;
                const uint8_t *qs  = is_planar ? (base + plane_off[1] + bidx * 64u) : (raw + 2u);
                const uint8_t *ss  = is_planar ? (base + plane_off[2] + bidx * 32u) : (raw + 66u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int ib32 = 0; ib32 < 8; ib32++) {
                    uint32_t aux = rd_u32(ss + 4 * ib32);
                    float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                    for (int l = 0; l < 4; l++) {
                        uint8_t signs = q4_ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                        uint32_t g1 = q4_iq3xxs_grid[qs[8 * ib32 + 2 * l + 0]];
                        uint32_t g2 = q4_iq3xxs_grid[qs[8 * ib32 + 2 * l + 1]];
                        for (int j = 0; j < 4; j++) {
                            uint8_t b1 = (uint8_t)((g1 >> (8 * j)) & 0xFFu);
                            uint8_t b2 = (uint8_t)((g2 >> (8 * j)) & 0xFFu);
                            y[j + 0] = db * (float)b1 * ((signs & q4_kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                            y[j + 4] = db * (float)b2 * ((signs & q4_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
                break;
            }
            case Q4_QT_IQ3_S: {
                const uint8_t *raw   = base + bidx * blk_bytes;
                const uint8_t *dp    = is_planar ? (base + plane_off[0] + bidx * 2u)  : raw;
                const uint8_t *qs    = is_planar ? (base + plane_off[1] + bidx * 64u) : (raw + 2u);
                const uint8_t *qh    = is_planar ? (base + plane_off[3] + bidx * 8u)  : (raw + 66u);
                const uint8_t *signs = is_planar ? (base + plane_off[2] + bidx * 32u) : (raw + 74u);
                const uint8_t *sc    = is_planar ? (base + plane_off[4] + bidx * 4u)  : (raw + 106u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int ib32 = 0; ib32 < 8; ib32++) {
                    uint8_t s4 = (ib32 & 1) ? (sc[ib32 >> 1] >> 4) : (sc[ib32 >> 1] & 0xFu);
                    float db = d * (float)(1 + 2 * (int)s4);
                    uint8_t h = qh[ib32];
                    for (int l = 0; l < 4; l++) {
                        uint32_t i1 = (uint32_t)qs[8 * ib32 + 2 * l + 0] | (((uint32_t)h << (8 - 2 * l)) & 256u);
                        uint32_t i2 = (uint32_t)qs[8 * ib32 + 2 * l + 1] | (((uint32_t)h << (7 - 2 * l)) & 256u);
                        uint32_t g1 = q4_iq3s_grid[i1];
                        uint32_t g2 = q4_iq3s_grid[i2];
                        uint8_t sg  = signs[4 * ib32 + l];
                        for (int j = 0; j < 4; j++) {
                            uint8_t b1 = (uint8_t)((g1 >> (8 * j)) & 0xFFu);
                            uint8_t b2 = (uint8_t)((g2 >> (8 * j)) & 0xFFu);
                            y[j + 0] = db * (float)b1 * ((sg & q4_kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                            y[j + 4] = db * (float)b2 * ((sg & q4_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
                break;
            }
            case Q4_QT_IQ2_XXS: {
                const uint8_t *raw = base + bidx * blk_bytes;
                const uint8_t *dp  = is_planar ? (base + plane_off[0] + bidx * 2u)  : raw;
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int ib32 = 0; ib32 < 8; ib32++) {
                    uint32_t gword, sword;
                    if (is_planar) {
                        gword = rd_u32(base + plane_off[1] + bidx * 32u + 4 * ib32);
                        sword = rd_u32(base + plane_off[2] + bidx * 32u + 4 * ib32);
                    } else {
                        gword = rd_u32(raw + 2u + 8 * ib32);
                        sword = rd_u32(raw + 2u + 8 * ib32 + 4u);
                    }
                    float db = d * (0.5f + (float)(sword >> 28)) * 0.25f;
                    for (int l = 0; l < 4; l++) {
                        uint8_t idx = (uint8_t)((gword >> (8 * l)) & 0xFFu);
                        uint8_t sg  = q4_ksigns_iq2xs[(sword >> (7 * l)) & 127u];
                        uint64_t gv = q4_iq2xxs_grid[idx];
                        for (int j = 0; j < 8; j++) {
                            uint8_t gb = (uint8_t)((gv >> (8 * j)) & 0xFFu);
                            y[j] = db * (float)gb * ((sg & q4_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
                break;
            }
            case Q4_QT_IQ2_XS: {
                const uint8_t *raw = base + bidx * blk_bytes;
                const uint8_t *dp  = is_planar ? (base + plane_off[0] + bidx * 2u)  : raw;
                const uint8_t *qs  = is_planar ? (base + plane_off[1] + bidx * 64u) : (raw + 2u);
                const uint8_t *sc  = is_planar ? (base + plane_off[2] + bidx * 8u)  : (raw + 66u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int ib32 = 0; ib32 < 8; ib32++) {
                    float db[2];
                    db[0] = d * (0.5f + (float)(sc[ib32] & 0xFu)) * 0.25f;
                    db[1] = d * (0.5f + (float)(sc[ib32] >> 4))   * 0.25f;
                    for (int l = 0; l < 4; l++) {
                        uint16_t qv = rd_u16(qs + 2 * (4 * ib32 + l));
                        uint64_t gv = q4_iq2xs_grid[qv & 511u];
                        uint8_t  sg = q4_ksigns_iq2xs[qv >> 9];
                        float    dl = db[l >> 1];
                        for (int j = 0; j < 8; j++) {
                            uint8_t gb = (uint8_t)((gv >> (8 * j)) & 0xFFu);
                            y[j] = dl * (float)gb * ((sg & q4_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
                break;
            }
            case Q4_QT_IQ2_S: {
                const uint8_t *raw   = base + bidx * blk_bytes;
                const uint8_t *dp    = is_planar ? (base + plane_off[0] + bidx * 2u)  : raw;
                const uint8_t *glo   = is_planar ? (base + plane_off[1] + bidx * 32u) : (raw + 2u);
                const uint8_t *signs = is_planar ? (base + plane_off[2] + bidx * 32u) : (raw + 34u);
                const uint8_t *qh    = is_planar ? (base + plane_off[3] + bidx * 8u)  : (raw + 66u);
                const uint8_t *sc    = is_planar ? (base + plane_off[4] + bidx * 8u)  : (raw + 74u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int ib32 = 0; ib32 < 8; ib32++) {
                    float db[2];
                    db[0] = d * (0.5f + (float)(sc[ib32] & 0xFu)) * 0.25f;
                    db[1] = d * (0.5f + (float)(sc[ib32] >> 4))   * 0.25f;
                    for (int l = 0; l < 4; l++) {
                        uint32_t idx = (uint32_t)glo[4 * ib32 + l] |
                                       (((uint32_t)qh[ib32] << (8 - 2 * l)) & 0x300u);
                        uint64_t gv  = q4_iq2s_grid[idx];
                        uint8_t  sg  = signs[4 * ib32 + l];
                        float    dl  = db[l >> 1];
                        for (int j = 0; j < 8; j++) {
                            uint8_t gb = (uint8_t)((gv >> (8 * j)) & 0xFFu);
                            y[j] = dl * (float)gb * ((sg & q4_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
                break;
            }
            case Q4_QT_IQ1_S: {
                const uint8_t *raw = base + bidx * blk_bytes;
                const uint8_t *dp  = is_planar ? (base + plane_off[0] + bidx * 2u)  : raw;
                const uint8_t *qs  = is_planar ? (base + plane_off[1] + bidx * 32u) : (raw + 2u);
                const uint8_t *qh  = is_planar ? (base + plane_off[2] + bidx * 16u) : (raw + 34u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int s = 0; s < 8; s++) {
                    uint16_t h  = rd_u16(qh + 2 * s);
                    float dl    = d * (float)(2 * ((h >> 12) & 7u) + 1u);
                    float delta = (h & 0x8000u) ? -0.125f : 0.125f;
                    for (int l = 0; l < 4; l++) {
                        uint32_t idx = (uint32_t)qs[4 * s + l] | ((((uint32_t)h >> (3 * l)) & 7u) << 8);
                        uint64_t gv  = q4_iq1s_grid[idx];
                        for (int j = 0; j < 8; j++) {
                            int8_t gb = (int8_t)((gv >> (8 * j)) & 0xFFu);
                            y[j] = dl * ((float)gb + delta);
                        }
                        y += 8;
                    }
                }
                break;
            }
            case Q4_QT_IQ1_M: {
                const uint8_t *raw = base + bidx * blk_bytes;
                const uint8_t *qs  = is_planar ? (base + plane_off[0] + bidx * 32u) : raw;
                const uint8_t *qh  = is_planar ? (base + plane_off[1] + bidx * 16u) : (raw + 32u);
                const uint8_t *scp = is_planar ? (base + plane_off[2] + bidx * 8u)  : (raw + 48u);
                uint16_t sc[4] = { rd_u16(scp), rd_u16(scp + 2), rd_u16(scp + 4), rd_u16(scp + 6) };
                uint16_t d16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                          ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                const float d = q4_f16_to_f32_bits(d16) * bias_mul;
                for (int s = 0; s < 8; s++) {
                    uint16_t sw = sc[s >> 1];
                    int sh = 6 * (s & 1);
                    float dl1 = d * (float)(2 * ((sw >> (sh + 0)) & 7u) + 1u);
                    float dl2 = d * (float)(2 * ((sw >> (sh + 3)) & 7u) + 1u);
                    uint8_t q0 = qh[2 * s + 0], q1 = qh[2 * s + 1];
                    uint32_t idx[4] = {
                        (uint32_t)qs[4 * s + 0] | (((uint32_t)q0 << 8) & 0x700u),
                        (uint32_t)qs[4 * s + 1] | (((uint32_t)q0 << 4) & 0x700u),
                        (uint32_t)qs[4 * s + 2] | (((uint32_t)q1 << 8) & 0x700u),
                        (uint32_t)qs[4 * s + 3] | (((uint32_t)q1 << 4) & 0x700u)
                    };
                    float delta[4] = {
                        (q0 & 0x08u) ? -0.125f : 0.125f,
                        (q0 & 0x80u) ? -0.125f : 0.125f,
                        (q1 & 0x08u) ? -0.125f : 0.125f,
                        (q1 & 0x80u) ? -0.125f : 0.125f
                    };
                    for (int l = 0; l < 4; l++) {
                        float dl = (l < 2) ? dl1 : dl2;
                        uint64_t gv = q4_iq1s_grid[idx[l]];
                        for (int j = 0; j < 8; j++) {
                            int8_t gb = (int8_t)((gv >> (8 * j)) & 0xFFu);
                            y[j] = dl * ((float)gb + delta[l]);
                        }
                        y += 8;
                    }
                }
                break;
            }
            /* ---- Native LUT-free planar Q4-RM11-HVX formats ---- */
            case Q4_QT_HVX_Q8_G64: {
                const uint8_t *dp = is_planar ? (base + plane_off[0] + bidx * 2u)  : (base + bidx * blk_bytes);
                const int8_t  *qp = (const int8_t *)(is_planar ? (base + plane_off[1] + bidx * 64u) : (dp + 2u));
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int j = 0; j < 64; j++) y[j] = d * (float)qp[j];
                break;
            }
            case Q4_QT_HVX_W6_G64: {
                const uint8_t *dp  = is_planar ? (base + plane_off[0] + bidx * 2u)  : (base + bidx * blk_bytes);
                const uint8_t *lo4 = is_planar ? (base + plane_off[1] + bidx * 32u) : (dp + 2u);
                const uint8_t *hi2 = is_planar ? (base + plane_off[2] + bidx * 16u) : (dp + 34u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int j = 0; j < 64; j++) {
                    uint32_t l = (j < 32) ? (lo4[j] & 0xFu) : (lo4[j - 32] >> 4);
                    uint32_t h = (hi2[j & 15] >> (2 * (j >> 4))) & 3u;
                    y[j] = reconstruct_hvx_level(l | (h << 4), 6u, qmode, d);
                }
                break;
            }
            case Q4_QT_HVX_W4_G64:
            case Q4_QT_HVX_W4_G32:
            case Q4_QT_HVX_W4_G128: {
                uint32_t half = blk_elems >> 1;
                const uint8_t *dp = is_planar ? (base + plane_off[0] + bidx * 2u)    : (base + bidx * blk_bytes);
                const uint8_t *qp = is_planar ? (base + plane_off[1] + bidx * half)  : (dp + 2u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (uint32_t j = 0u; j < half; j++) {
                    y[j]        = reconstruct_hvx_level(qp[j] & 0xFu, 4u, qmode, d);
                    y[j + half] = reconstruct_hvx_level(qp[j] >> 4,   4u, qmode, d);
                }
                break;
            }
            case Q4_QT_HVX_W3_G64: {
                const uint8_t *dp  = is_planar ? (base + plane_off[0] + bidx * 2u)  : (base + bidx * blk_bytes);
                const uint8_t *lo2 = is_planar ? (base + plane_off[1] + bidx * 16u) : (dp + 2u);
                const uint8_t *hi1 = is_planar ? (base + plane_off[2] + bidx * 8u)  : (dp + 18u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int j = 0; j < 64; j++) {
                    uint32_t l = (lo2[j & 15] >> (2 * (j >> 4))) & 3u;
                    uint32_t h = (hi1[j & 7]  >> (j >> 3)) & 1u;
                    y[j] = reconstruct_hvx_level(l | (h << 2), 3u, qmode, d);
                }
                break;
            }
            case Q4_QT_HVX_W2_G64: {
                const uint8_t *dp = is_planar ? (base + plane_off[0] + bidx * 2u)  : (base + bidx * blk_bytes);
                const uint8_t *q2 = is_planar ? (base + plane_off[1] + bidx * 16u) : (dp + 2u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int j = 0; j < 64; j++) {
                    uint32_t q = (q2[j & 15] >> (2 * (j >> 4))) & 3u;
                    y[j] = reconstruct_hvx_level(q, 2u, qmode, d);
                }
                break;
            }
            case Q4_QT_HVX_W2_TERNARY_G64: {
                const uint8_t *dp = is_planar ? (base + plane_off[0] + bidx * 2u)  : (base + bidx * blk_bytes);
                const uint8_t *q2 = is_planar ? (base + plane_off[1] + bidx * 16u) : (dp + 2u);
                const float d = q4_f16_to_f32_bits(rd_u16(dp)) * bias_mul;
                for (int j = 0; j < 64; j++) {
                    uint32_t q = (q2[j & 15] >> (2 * (j >> 4))) & 3u;
                    y[j] = (q == 2u) ? d : ((q == 0u) ? -d : 0.0f);
                }
                break;
            }
            case Q4_QT_FNT4_512:
            case Q4_QT_FNT5_512:
            case Q4_QT_FNT6_512:
            case Q4_QT_FNT7_512:
            case Q4_QT_FNT8_512:
            case Q4_QT_HVX_FNTI8_4_512:
            case Q4_QT_HVX_FNTI8_5_512:
            case Q4_QT_HVX_FNTI8_6_512:
            case Q4_QT_HVX_FNTI8_7_512:
            case Q4_QT_HVX_FNTI8_8_512: {
                const int is_i8 = q4_qtype_is_fnt_i8(qtype) ? 1 : 0;
                const uint32_t kf = is_i8 ? (4u + (qtype - Q4_QT_HVX_FNTI8_4_512))
                                          : (4u + (qtype - Q4_QT_FNT4_512));
                const uint8_t *blk = base + bidx * blk_bytes;
                const float scale = q4_f16_to_f32_bits(rd_u16(blk)) * bias_mul;
                const uint32_t sbytes = 8u * kf;
                const uint32_t smask = (1u << (16u - kf)) - 1u;
                for (uint32_t st = 0u; st < 4u; st++) {
                    const uint8_t *sp = blk + 2u + st * sbytes;
                    uint32_t state = 0u;
                    for (uint32_t t = 60u; t < 64u; t++) {
                        state = ((state << kf) | fnt_read_sym_row(sp, kf, t)) & smask;
                    }
                    float *dst = y + st * 128u;
                    for (uint32_t p = 0u; p < 64u; p++) {
                        uint16_t w = (uint16_t)((state << kf) | fnt_read_sym_row(sp, kf, p));
                        state = (uint32_t)w & smask;
                        if (is_i8) {
                            int8_t a, bv;
                            fnt_hvx_i8_4mpy_pair(w, &a, &bv);
                            dst[2u * p]      = (float)a  * scale;
                            dst[2u * p + 1u] = (float)bv * scale;
                        } else {
                            float a, bv;
                            fnt_c2w16_pair(w, &a, &bv);
                            dst[2u * p]      = a  * scale;
                            dst[2u * p + 1u] = bv * scale;
                        }
                    }
                }
                break;
            }
            default:
                return Q4_ERR_UNSUPPORTED_QT;
        }
    }
    return Q4_OK;
}

float q4_dot_row_ref(uint16_t qtype, uint8_t layout_mode, uint32_t qmode,
                     int8_t scale_exp_bias, const uint8_t *base,
                     const uint32_t *plane_off, uint32_t row_idx,
                     uint32_t n_cols, const float *x_f32, float *tmp_row_f32) {
    if (q4_dequant_row_ref(qtype, layout_mode, qmode, scale_exp_bias,
                           base, plane_off, row_idx, n_cols, tmp_row_f32) != Q4_OK) {
        return 0.0f;
    }
    double acc = 0.0;
    for (uint32_t i = 0u; i < n_cols; i++) {
        acc += (double)tmp_row_f32[i] * (double)x_f32[i];
    }
    return (float)acc;
}

/* SplitMix64 deterministic Rademacher sign generator (PACK_FORMAT_SPEC.md Sec. 5.2). */
static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* Rudin-Shapiro sequence: (-1)^(popcount(i & (i >> 1))). */
static inline float rudin_shapiro_sign(uint32_t i) {
    return (__builtin_popcount(i & (i >> 1)) & 1) ? -1.0f : 1.0f;
}

int q4_fwht_apply_ref(float *x, uint32_t n_elems, uint32_t block_size,
                      uint32_t flags, uint32_t fwht_seed) {
    if (block_size == 0u) return Q4_OK;
    if (!x || (block_size != 32u && block_size != 64u && block_size != 128u) ||
        (n_elems % block_size) != 0u) {
        return Q4_ERR_INVALID_ARG;
    }

    float signs[128];
    int use_signs = 0;
    if (flags & Q4_TFLAG_FWHT_RUDIN_SHAPIRO) {
        for (uint32_t i = 0u; i < block_size; i++) signs[i] = rudin_shapiro_sign(i);
        use_signs = 1;
    } else if ((flags & Q4_TFLAG_FWHT_SIGNS) && fwht_seed == Q4_FWHT_SEED_CANONICAL) {
        for (uint32_t i = 0u; i < block_size; i++) {
            uint64_t mask = (i < 64u) ? Q4_FWHT_SIGN_LO : Q4_FWHT_SIGN_HI;
            signs[i] = ((mask >> (i & 63u)) & 1ULL) ? -1.0f : 1.0f;
        }
        use_signs = 1;
    } else if ((flags & Q4_TFLAG_FWHT_SIGNS) && fwht_seed != 0u) {
        uint64_t st = (uint64_t)fwht_seed;
        for (uint32_t i = 0u; i < block_size; i++) {
            signs[i] = (splitmix64_next(&st) & 1ULL) ? -1.0f : 1.0f;
        }
        use_signs = 1;
    }

    const float inv_sqrt_b = (block_size == 64u)  ? 0.125f :
                             (block_size == 128u) ? 0.08838834764831845f :
                                                    0.1767766952966369f; /* 1/sqrt(32) */

    for (uint32_t off = 0u; off < n_elems; off += block_size) {
        float *b = x + off;
        if (use_signs) {
            for (uint32_t i = 0u; i < block_size; i++) b[i] *= signs[i];
        }
        for (uint32_t h = 1u; h < block_size; h <<= 1) {
            for (uint32_t i = 0u; i < block_size; i += (h << 1)) {
                for (uint32_t j = 0u; j < h; j++) {
                    float u = b[i + j];
                    float v = b[i + j + h];
                    b[i + j]     = u + v;
                    b[i + j + h] = u - v;
                }
            }
        }
        for (uint32_t i = 0u; i < block_size; i++) b[i] *= inv_sqrt_b;
    }
    return Q4_OK;
}

void q4_quantize_q8_g64_ref(const float *x, uint32_t k, int8_t *q_out,
                            float *d_out, int32_t *sum_out) {
    if (!x || !q_out || !d_out || !sum_out) return;
    const uint32_t ng = k >> 6;
    for (uint32_t g = 0u; g < ng; g++) {
        const float *xg = x + (size_t)g * 64u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 64u; i++) {
            const float xi = xg[i];
            if (!isfinite(xi)) continue;
            float a = fabsf(xi);
            if (a > amax) amax = a;
        }
        float d = isfinite(amax) ? (amax / 127.0f) : 0.0f;
        float inv = (d > 0.0f && isfinite(d)) ? (1.0f / d) : 0.0f;
        d_out[g] = d;
        int32_t s = 0;
        int8_t *qg = q_out + (size_t)g * 64u;
        for (uint32_t i = 0u; i < 64u; i++) {
            const float xi = xg[i];
            float v = isfinite(xi) ? (xi * inv) : 0.0f;
            int32_t qi = q4_quant_round_clamp_i8(v);
            qg[i] = (int8_t)qi;
            s += qi;
        }
        sum_out[g] = s;
    }
}

void q4_quantize_q8_g32_ref(const float *x, uint32_t k, int8_t *q_out,
                            float *d_out, int32_t *sum_out) {
    if (!x || !q_out || !d_out || !sum_out) return;
    const uint32_t ng = k >> 5;
    for (uint32_t g = 0u; g < ng; g++) {
        const float *xg = x + (size_t)g * 32u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 32u; i++) {
            const float xi = xg[i];
            if (!isfinite(xi)) continue;
            float a = fabsf(xi);
            if (a > amax) amax = a;
        }
        float d = isfinite(amax) ? (amax / 127.0f) : 0.0f;
        float inv = (d > 0.0f && isfinite(d)) ? (1.0f / d) : 0.0f;
        d_out[g] = d;
        int32_t s = 0;
        int8_t *qg = q_out + (size_t)g * 32u;
        for (uint32_t i = 0u; i < 32u; i++) {
            const float xi = xg[i];
            float v = isfinite(xi) ? (xi * inv) : 0.0f;
            int32_t qi = q4_quant_round_clamp_i8(v);
            qg[i] = (int8_t)qi;
            s += qi;
        }
        sum_out[g] = s;
    }
}

void q4_pack_w1_sign_f32(const float *x, uint32_t k, uint8_t *bits_out) {
    const uint32_t nb = k >> 3;
    for (uint32_t b = 0u; b < nb; b++) {
        uint8_t byte = 0u;
        const float *xb = x + (size_t)b * 8u;
        for (uint32_t bit = 0u; bit < 8u; bit++) {
            /* Canonical W1_SIGN (PACK_FORMAT_SPEC.md Sec. 5.2, bitorder="little"):
             * bit=1 <=> x >= 0.0f (+1), bit=0 <=> x < 0.0f (-1). */
            if (xb[bit] >= 0.0f) byte |= (uint8_t)(1u << bit);
        }
        bits_out[b] = byte;
    }
}

/* =========================================================================
 * Wave-6 P0: HVX_P12_BF16 ("P12B") Fail-Closed Validator & Row Dot Helper
 * ========================================================================= */

int q4_p12_validate_blob(const uint8_t *base, uint32_t expected_rows,
                         uint32_t expected_cols, uint64_t avail_bytes,
                         q4_p12_mat_hdr_t *hdr_out) {
    if (!base) return Q4_ERR_INVALID_ARG;
    if (avail_bytes > 0ULL && avail_bytes < (uint64_t)sizeof(q4_p12_mat_hdr_t)) {
        return Q4_ERR_INVALID_ARG;
    }
    q4_p12_mat_hdr_t h;
    memcpy(&h, base, sizeof(h));
    if (h.magic != Q4_P12_MAT_MAGIC || h.version != Q4_P12_VERSION) {
        return Q4_ERR_BAD_MAGIC;
    }
    if ((h.flags & Q4_P12_FLAG_ZERO_SM_ON_15) == 0u) return Q4_ERR_INVALID_ARG;
    if (h.exp_lut[15] != 0u || h.lut_hi_16[15] != 0u || h.lut_lo_16[15] != 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (h.n_rows == 0u || h.k_cols == 0u) return Q4_ERR_INVALID_ARG;
    if (expected_rows > 0u && h.n_rows != expected_rows) return Q4_ERR_INVALID_ARG;
    if (expected_cols > 0u && h.k_cols != expected_cols) return Q4_ERR_INVALID_ARG;
    if (h.flags & Q4_P12_FLAG_EX_SPLIT256) {
        if ((h.k_cols & 255u) != 0u) return Q4_ERR_INVALID_ARG;
    } else {
        if ((h.k_cols & 127u) != 0u) return Q4_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < 16u; i++) {
        if (h.lut_hi_16[i] != (uint8_t)(h.exp_lut[i] >> 1)) return Q4_ERR_INVALID_ARG;
        if (h.lut_lo_16[i] != (uint8_t)((h.exp_lut[i] & 1u) << 7)) return Q4_ERR_INVALID_ARG;
    }
    const uint64_t sm_bytes = (uint64_t)h.n_rows * (uint64_t)h.k_cols;
    const uint64_t ex_bytes = (uint64_t)h.n_rows * (uint64_t)(h.k_cols >> 1);
    const uint64_t rp_bytes = ((uint64_t)h.n_rows + 1ULL) * 4ULL;
    const uint64_t ec_bytes = (uint64_t)h.nnz_esc * 4ULL;
    const uint64_t ev_bytes = (uint64_t)h.nnz_esc * 4ULL;
    const uint64_t tot = (uint64_t)h.total_bytes;
    if (h.sm_off < 384u || (h.sm_off & 127u) != 0u || (h.ex_off & 127u) != 0u ||
        (h.rowptr_off & 3u) != 0u || (h.ecol_off & 3u) != 0u || (h.ev_off & 3u) != 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (tot < 512ULL || (avail_bytes > 0ULL && tot > avail_bytes)) {
        return Q4_ERR_INVALID_ARG;
    }
    if ((uint64_t)h.sm_off > tot || sm_bytes > tot - (uint64_t)h.sm_off ||
        (uint64_t)h.ex_off > tot || ex_bytes > tot - (uint64_t)h.ex_off ||
        (uint64_t)h.rowptr_off > tot || rp_bytes > tot - (uint64_t)h.rowptr_off ||
        (uint64_t)h.ecol_off > tot || ec_bytes > tot - (uint64_t)h.ecol_off ||
        (uint64_t)h.ev_off > tot || ev_bytes > tot - (uint64_t)h.ev_off) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t *rp = (const uint32_t *)(base + h.rowptr_off);
    if (rp[0] != 0u || rp[h.n_rows] != h.nnz_esc) return Q4_ERR_INVALID_ARG;
    if (hdr_out) *hdr_out = h;
    return Q4_OK;
}

float q4_p12_dot_row_f32(const uint8_t *base, uint32_t row_idx,
                         uint32_t col_start, uint32_t col_count,
                         const float *x_f32, int8_t scale_exp_bias, int use_ref) {
    if (!base || !x_f32) return 0.0f;
    q4_p12_mat_hdr_t h;
    if (q4_p12_validate_blob(base, 0u, 0u, 0ULL, &h) != Q4_OK ||
        row_idx >= h.n_rows ||
        col_start > h.k_cols ||
        col_count > h.k_cols - col_start) {
        return 0.0f;
    }
    const uint32_t K = h.k_cols;
    const uint8_t *sm_r = base + h.sm_off + (size_t)row_idx * K + col_start;
    const uint8_t *ex_r = base + h.ex_off + (size_t)row_idx * (K >> 1) + (col_start >> 1);
    double acc = 0.0;
#ifdef __hexagon__
    if (!use_ref && (h.flags & Q4_P12_FLAG_EX_SPLIT256) &&
        (col_start & 255u) == 0u && (col_count & 255u) == 0u &&
        ((uintptr_t)base & 127u) == 0u && ((uintptr_t)x_f32 & 127u) == 0u) {
        acc = (double)q4_hvx_dot_p12_f32_v81(sm_r, ex_r, base + 128u, x_f32, col_count);
    } else
#else
    (void)use_ref;
#endif
    if ((h.flags & Q4_P12_FLAG_EX_SPLIT256) && (col_start & 255u) == 0u && (col_count & 255u) == 0u) {
        const uint32_t n_blk = col_count >> 8;
        double a0 = 0.0, a1 = 0.0;
        for (uint32_t b = 0u; b < n_blk; b++) {
            const uint8_t *smb = sm_r + (size_t)b * 256u;
            const uint8_t *exb = ex_r + (size_t)b * 128u;
            const float   *xb  = x_f32 + (size_t)b * 256u;
            for (uint32_t j = 0u; j < 128u; j++) {
                uint8_t eb = exb[j];
                uint8_t s0 = smb[j];
                uint8_t s1 = smb[128u + j];
                uint16_t bf0 = (uint16_t)(((uint32_t)(s0 & 0x80u) << 8) |
                                          ((uint32_t)h.exp_lut[eb & 0x0Fu] << 7) |
                                          (uint32_t)(s0 & 0x7Fu));
                uint16_t bf1 = (uint16_t)(((uint32_t)(s1 & 0x80u) << 8) |
                                          ((uint32_t)h.exp_lut[eb >> 4] << 7) |
                                          (uint32_t)(s1 & 0x7Fu));
                a0 += (double)q4_bf16_to_f32_bits(bf0) * (double)xb[j];
                a1 += (double)q4_bf16_to_f32_bits(bf1) * (double)xb[128u + j];
            }
        }
        acc = a0 + a1;
    } else if (h.flags & Q4_P12_FLAG_EX_SPLIT256) {
        const uint8_t *sm_row0 = base + h.sm_off + (size_t)row_idx * K;
        const uint8_t *ex_row0 = base + h.ex_off + (size_t)row_idx * (K >> 1);
        for (uint32_t i = 0u; i < col_count; i++) {
            uint32_t c = col_start + i;
            uint32_t b = c >> 8;
            uint32_t o = c & 255u;
            uint8_t eb = ex_row0[b * 128u + (o & 127u)];
            uint8_t code = (o < 128u) ? (eb & 0x0Fu) : (eb >> 4);
            uint8_t s = sm_row0[c];
            uint16_t bf = (uint16_t)(((uint32_t)(s & 0x80u) << 8) |
                                     ((uint32_t)h.exp_lut[code] << 7) |
                                     (uint32_t)(s & 0x7Fu));
            acc += (double)q4_bf16_to_f32_bits(bf) * (double)x_f32[i];
        }
    } else {
        const uint8_t *sm_row0 = base + h.sm_off + (size_t)row_idx * K;
        const uint8_t *ex_row0 = base + h.ex_off + (size_t)row_idx * (K >> 1);
        for (uint32_t i = 0u; i < col_count; i++) {
            uint32_t c = col_start + i;
            uint8_t eb = ex_row0[c >> 1];
            uint8_t code = (c & 1u) ? (eb >> 4) : (eb & 0x0Fu);
            uint8_t s = sm_row0[c];
            uint16_t bf = (uint16_t)(((uint32_t)(s & 0x80u) << 8) |
                                     ((uint32_t)h.exp_lut[code] << 7) |
                                     (uint32_t)(s & 0x7Fu));
            acc += (double)q4_bf16_to_f32_bits(bf) * (double)x_f32[i];
        }
    }

    const uint32_t *rp = (const uint32_t *)(base + h.rowptr_off);
    const uint32_t ks = rp[row_idx];
    const uint32_t ke = rp[row_idx + 1u];
    if (ks < ke) {
        const uint32_t *ec = (const uint32_t *)(base + h.ecol_off);
        const float    *ev = (const float    *)(base + h.ev_off);
        const uint32_t col_end = col_start + col_count;
        for (uint32_t k = ks; k < ke && k < h.nnz_esc; k++) {
            uint32_t col = ec[k];
            if (col >= col_start && col < col_end) {
                acc += (double)ev[k] * (double)x_f32[col - col_start];
            }
        }
    }
    return (scale_exp_bias == 0) ? (float)acc : (float)(acc * (double)exp2_neg_bias(scale_exp_bias));
}
