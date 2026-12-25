/* SPDX-License-Identifier: MIT */
/* Standalone exact GGML quantization / dequantization + FP32 GEMM reference library.
 * Implements standard GGML block layouts (MIT license, ggml-org/llama.cpp).
 */
#include "ggml_ref.h"
#include "ggml_iq_tables.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define QK_K 256
#define K_SCALE_SIZE 12
#define QK4_0 32
#define QK8_0 32
#define QK4_NL 32

#pragma pack(push, 1)
typedef struct { uint16_t d; uint8_t qs[16]; } ref_block_q4_0;
typedef struct { uint16_t d; int8_t  qs[32]; } ref_block_q8_0;
typedef struct { uint16_t d; uint8_t qs[16]; } ref_block_iq4_nl;
typedef struct { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; } ref_block_q4_K;
typedef struct { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; } ref_block_q5_K;
typedef struct { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; } ref_block_q6_K;
typedef struct { uint16_t d; uint16_t qs[32]; } ref_block_iq2_xxs;
typedef struct { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; } ref_block_iq2_xs;
typedef struct { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; } ref_block_iq2_s;
typedef struct { uint16_t d; uint8_t qs[96]; } ref_block_iq3_xxs;
typedef struct { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; } ref_block_iq3_s;
typedef struct { uint16_t d; uint8_t qs[32]; uint16_t qh[8]; } ref_block_iq1_s;
typedef struct { uint8_t qs[32]; uint8_t qh[16]; uint8_t scales[8]; } ref_block_iq1_m;
typedef struct { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; } ref_block_iq4_xs;
#pragma pack(pop)

_Static_assert(sizeof(ref_block_q4_0)    == 18,  "q4_0 size");
_Static_assert(sizeof(ref_block_q8_0)    == 34,  "q8_0 size");
_Static_assert(sizeof(ref_block_iq4_nl)  == 18,  "iq4_nl size");
_Static_assert(sizeof(ref_block_q4_K)    == 144, "q4_K size");
_Static_assert(sizeof(ref_block_q5_K)    == 176, "q5_K size");
_Static_assert(sizeof(ref_block_q6_K)    == 210, "q6_K size");
_Static_assert(sizeof(ref_block_iq2_xxs) == 66,  "iq2_xxs size");
_Static_assert(sizeof(ref_block_iq2_xs)  == 74,  "iq2_xs size");
_Static_assert(sizeof(ref_block_iq2_s)   == 82,  "iq2_s size");
_Static_assert(sizeof(ref_block_iq3_xxs) == 98,  "iq3_xxs size");
_Static_assert(sizeof(ref_block_iq3_s)   == 110, "iq3_s size");
_Static_assert(sizeof(ref_block_iq1_s)   == 50,  "iq1_s size");
_Static_assert(sizeof(ref_block_iq1_m)   == 56,  "iq1_m size");
_Static_assert(sizeof(ref_block_iq4_xs)  == 136, "iq4_xs size");

int ggml_ref_block_size(int qtype) {
    switch (qtype) {
        case GGML_T_F32: case GGML_T_F16: case GGML_T_BF16: return 1;
        case GGML_T_Q4_0: case GGML_T_Q8_0: case GGML_T_IQ4_NL: return 32;
        case GGML_T_Q2_K: case GGML_T_Q3_K: case GGML_T_Q4_K: case GGML_T_Q5_K: case GGML_T_Q6_K:
        case GGML_T_IQ2_XXS: case GGML_T_IQ2_XS: case GGML_T_IQ3_XXS: case GGML_T_IQ1_S:
        case GGML_T_IQ3_S: case GGML_T_IQ2_S: case GGML_T_IQ4_XS: case GGML_T_IQ1_M: return 256;
        default: return 0;
    }
}

int ggml_ref_type_size(int qtype) {
    switch (qtype) {
        case GGML_T_F32:     return 4;
        case GGML_T_F16:     return 2;
        case GGML_T_BF16:    return 2;
        case GGML_T_Q4_0:    return 18;
        case GGML_T_Q8_0:    return 34;
        case GGML_T_IQ4_NL:  return 18;
        case GGML_T_Q2_K:    return 84;
        case GGML_T_Q3_K:    return 110;
        case GGML_T_Q4_K:    return 144;
        case GGML_T_Q5_K:    return 176;
        case GGML_T_Q6_K:    return 210;
        case GGML_T_IQ2_XXS: return 66;
        case GGML_T_IQ2_XS:  return 74;
        case GGML_T_IQ3_XXS: return 98;
        case GGML_T_IQ1_S:   return 50;
        case GGML_T_IQ3_S:   return 110;
        case GGML_T_IQ2_S:   return 82;
        case GGML_T_IQ4_XS:  return 136;
        case GGML_T_IQ1_M:   return 56;
        default: return 0;
    }
}

size_t ggml_ref_row_bytes(int qtype, int64_t ne0) {
    int bs = ggml_ref_block_size(qtype);
    int ts = ggml_ref_type_size(qtype);
    if (bs <= 0 || ts <= 0 || ne0 % bs != 0) return 0;
    return (size_t)(ne0 / bs) * (size_t)ts;
}

const char* ggml_ref_type_name(int qtype) {
    switch (qtype) {
        case GGML_T_F32:     return "F32";
        case GGML_T_F16:     return "F16";
        case GGML_T_BF16:    return "BF16";
        case GGML_T_Q4_0:    return "Q4_0";
        case GGML_T_Q8_0:    return "Q8_0";
        case GGML_T_IQ4_NL:  return "IQ4_NL";
        case GGML_T_Q2_K:    return "Q2_K";
        case GGML_T_Q3_K:    return "Q3_K";
        case GGML_T_Q4_K:    return "Q4_K";
        case GGML_T_Q5_K:    return "Q5_K";
        case GGML_T_Q6_K:    return "Q6_K";
        case GGML_T_IQ2_XXS: return "IQ2_XXS";
        case GGML_T_IQ2_XS:  return "IQ2_XS";
        case GGML_T_IQ3_XXS: return "IQ3_XXS";
        case GGML_T_IQ1_S:   return "IQ1_S";
        case GGML_T_IQ3_S:   return "IQ3_S";
        case GGML_T_IQ2_S:   return "IQ2_S";
        case GGML_T_IQ4_XS:  return "IQ4_XS";
        case GGML_T_IQ1_M:   return "IQ1_M";
        default: return "UNKNOWN";
    }
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            u = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        uint32_t sh = (uint32_t)(14 - e);
        uint32_t h = m >> sh;
        uint32_t rem = m & ((1u << sh) - 1u);
        uint32_t half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (h & 1u))) h++;
        return (uint16_t)(sign | h);
    }
    if (e >= 31) {
        if (e == 143 && m != 0) return (uint16_t)(sign | 0x7E00u | (m >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13);
    uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

float ggml_ref_fp16_to_fp32(uint16_t h) { return fp16_to_f32(h); }
uint16_t ggml_ref_fp32_to_fp16(float f) { return f32_to_fp16(f); }
float ggml_ref_bf16_to_fp32(uint16_t b) { return bf16_to_f32(b); }

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4));
    }
}

static int dequant_row_impl(int qtype, const uint8_t* src, float* y, int64_t k) {
    switch (qtype) {
    case GGML_T_F32:
        memcpy(y, src, (size_t)k * 4);
        return 0;
    case GGML_T_F16: {
        const uint16_t* s = (const uint16_t*)src;
        for (int64_t i = 0; i < k; ++i) y[i] = fp16_to_f32(s[i]);
        return 0;
    }
    case GGML_T_BF16: {
        const uint16_t* s = (const uint16_t*)src;
        for (int64_t i = 0; i < k; ++i) y[i] = bf16_to_f32(s[i]);
        return 0;
    }
    case GGML_T_Q4_0: {
        if (k % QK4_0) return -1;
        const ref_block_q4_0* x = (const ref_block_q4_0*)src;
        int64_t nb = k / QK4_0;
        for (int64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_f32(x[i].d);
            for (int j = 0; j < 16; ++j) {
                int x0 = (x[i].qs[j] & 0x0F) - 8;
                int x1 = (x[i].qs[j] >> 4)   - 8;
                y[i * 32 + j]      = x0 * d;
                y[i * 32 + j + 16] = x1 * d;
            }
        }
        return 0;
    }
    case GGML_T_Q8_0: {
        if (k % QK8_0) return -1;
        const ref_block_q8_0* x = (const ref_block_q8_0*)src;
        int64_t nb = k / QK8_0;
        for (int64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_f32(x[i].d);
            for (int j = 0; j < 32; ++j) y[i * 32 + j] = x[i].qs[j] * d;
        }
        return 0;
    }
    case GGML_T_IQ4_NL: {
        if (k % QK4_NL) return -1;
        const ref_block_iq4_nl* x = (const ref_block_iq4_nl*)src;
        int64_t nb = k / QK4_NL;
        for (int64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_f32(x[i].d);
            for (int j = 0; j < 16; ++j) {
                y[i * 32 + j]      = d * kvalues_iq4nl[x[i].qs[j] & 0xF];
                y[i * 32 + j + 16] = d * kvalues_iq4nl[x[i].qs[j] >> 4];
            }
        }
        return 0;
    }
    case GGML_T_Q4_K: {
        if (k % QK_K) return -1;
        const ref_block_q4_K* x = (const ref_block_q4_K*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            const uint8_t* q = x[i].qs;
            const float d   = fp16_to_f32(x[i].d);
            const float min = fp16_to_f32(x[i].dmin);
            int is = 0;
            uint8_t sc, m;
            for (int j = 0; j < QK_K; j += 64) {
                get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                const float d1 = d * sc, m1 = min * m;
                get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                const float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4)  - m2;
                q += 32; is += 2;
            }
        }
        return 0;
    }
    case GGML_T_Q5_K: {
        if (k % QK_K) return -1;
        const ref_block_q5_K* x = (const ref_block_q5_K*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            const uint8_t* ql = x[i].qs;
            const uint8_t* qh = x[i].qh;
            const float d   = fp16_to_f32(x[i].d);
            const float min = fp16_to_f32(x[i].dmin);
            int is = 0;
            uint8_t sc, m;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < QK_K; j += 64) {
                get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                const float d1 = d * sc, m1 = min * m;
                get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                const float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >>  4) + (qh[l] & u2 ? 16 : 0)) - m2;
                ql += 32; is += 2;
                u1 <<= 2; u2 <<= 2;
            }
        }
        return 0;
    }
    case GGML_T_Q6_K: {
        if (k % QK_K) return -1;
        const ref_block_q6_K* x = (const ref_block_q6_K*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_f32(x[i].d);
            const uint8_t* ql = x[i].ql;
            const uint8_t* qh = x[i].qh;
            const int8_t*  sc = x[i].scales;
            for (int n = 0; n < QK_K; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l +  0] = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y  += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return 0;
    }
    case GGML_T_IQ2_XXS: {
        if (k % QK_K) return -1;
        const ref_block_iq2_xxs* x = (const ref_block_iq2_xxs*)src;
        int64_t nb = k / QK_K;
        uint32_t aux32[2];
        const uint8_t* aux8 = (const uint8_t*)aux32;
        for (int64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_f32(x[i].d);
            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                memcpy(aux32, x[i].qs + 4 * ib32, 8);
                const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + aux8[l]);
                    const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                    for (int j = 0; j < 8; ++j) {
                        y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                    }
                    y += 8;
                }
            }
        }
        return 0;
    }
    case GGML_T_IQ2_XS: {
        if (k % QK_K) return -1;
        const ref_block_iq2_xs* x = (const ref_block_iq2_xs*)src;
        int64_t nb = k / QK_K;
        float db[2];
        for (int64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_f32(x[i].d);
            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                db[0] = d * (0.5f + (x[i].scales[ib32] & 0xF)) * 0.25f;
                db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    uint16_t qv;
                    memcpy(&qv, x[i].qs + 4 * ib32 + l, 2);
                    const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (qv & 511));
                    const uint8_t signs = ksigns_iq2xs[qv >> 9];
                    for (int j = 0; j < 8; ++j) {
                        y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                    }
                    y += 8;
                }
            }
        }
        return 0;
    }
    case GGML_T_IQ2_S: {
        if (k % QK_K) return -1;
        const ref_block_iq2_s* x = (const ref_block_iq2_s*)src;
        int64_t nb = k / QK_K;
        float db[2];
        for (int64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_f32(x[i].d);
            const uint8_t* qs = x[i].qs;
            const uint8_t* qh = x[i].qh;
            const uint8_t* signs = qs + QK_K / 8;
            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                db[0] = d * (0.5f + (x[i].scales[ib32] & 0xF)) * 0.25f;
                db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const float dl = db[l / 2];
                    const uint8_t* grid = (const uint8_t*)(iq2s_grid + (qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)));
                    for (int j = 0; j < 8; ++j) {
                        y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                    }
                    y += 8;
                }
                qs += 4;
                signs += 4;
            }
        }
        return 0;
    }
    case GGML_T_IQ3_XXS: {
        if (k % QK_K) return -1;
        const ref_block_iq3_xxs* x = (const ref_block_iq3_xxs*)src;
        int64_t nb = k / QK_K;
        uint32_t aux32;
        for (int64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_f32(x[i].d);
            const uint8_t* qs = x[i].qs;
            const uint8_t* scales_and_signs = qs + QK_K / 4;
            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
                const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                    const uint8_t* grid1 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 0]);
                    const uint8_t* grid2 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 1]);
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = db * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                        y[j + 4] = db * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                    }
                    y += 8;
                }
                qs += 8;
            }
        }
        return 0;
    }
    case GGML_T_IQ3_S: {
        if (k % QK_K) return -1;
        const ref_block_iq3_s* x = (const ref_block_iq3_s*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_f32(x[i].d);
            const uint8_t* qs = x[i].qs;
            const uint8_t* qh = x[i].qh;
            const uint8_t* signs = x[i].signs;
            for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                const float db1 = d * (1 + 2 * (x[i].scales[ib32 / 2] & 0xF));
                const float db2 = d * (1 + 2 * (x[i].scales[ib32 / 2] >>  4));
                for (int l = 0; l < 4; ++l) {
                    const uint8_t* grid1 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
                    const uint8_t* grid2 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                        y[j + 4] = db1 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                    }
                    y += 8;
                }
                qs += 8; signs += 4;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t* grid1 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
                    const uint8_t* grid2 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = db2 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                        y[j + 4] = db2 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                    }
                    y += 8;
                }
                qh += 2; qs += 8; signs += 4;
            }
        }
        return 0;
    }
    case GGML_T_IQ1_S: {
        if (k % QK_K) return -1;
        const ref_block_iq1_s* x = (const ref_block_iq1_s*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            const float d = fp16_to_f32(x[i].d);
            const uint8_t* qs = x[i].qs;
            for (int ib = 0; ib < QK_K / 32; ++ib) {
                uint16_t qhv;
                memcpy(&qhv, x[i].qh + ib, 2);
                const float dl = d * (2 * ((qhv >> 12) & 7) + 1);
                const float delta = (qhv & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
                for (int l = 0; l < 4; ++l) {
                    const int8_t* grid = (const int8_t*)(iq1s_grid + (qs[l] | (((qhv >> (3 * l)) & 7) << 8)));
                    for (int j = 0; j < 8; ++j) y[j] = dl * (grid[j] + delta);
                    y += 8;
                }
                qs += 4;
            }
        }
        return 0;
    }
    case GGML_T_IQ1_M: {
        if (k % QK_K) return -1;
        const ref_block_iq1_m* x = (const ref_block_iq1_m*)src;
        int64_t nb = k / QK_K;
        float delta[4];
        uint16_t idx[4];
        uint16_t sc[4];
        for (int64_t i = 0; i < nb; ++i) {
            memcpy(sc, x[i].scales, 8);
            uint16_t du = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) | ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
            const float d = fp16_to_f32(du);
            const uint8_t* qs = x[i].qs;
            const uint8_t* qh = x[i].qh;
            for (int ib = 0; ib < QK_K / 32; ++ib) {
                const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
                const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
                idx[0] = (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700));
                idx[1] = (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700));
                idx[2] = (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700));
                idx[3] = (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700));
                delta[0] = (qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
                delta[1] = (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
                delta[2] = (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
                delta[3] = (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
                for (int l = 0; l < 2; ++l) {
                    const int8_t* grid = (const int8_t*)(iq1s_grid + idx[l]);
                    for (int j = 0; j < 8; ++j) y[j] = dl1 * (grid[j] + delta[l]);
                    y += 8;
                }
                for (int l = 2; l < 4; ++l) {
                    const int8_t* grid = (const int8_t*)(iq1s_grid + idx[l]);
                    for (int j = 0; j < 8; ++j) y[j] = dl2 * (grid[j] + delta[l]);
                    y += 8;
                }
                qs += 4;
                qh += 2;
            }
        }
        return 0;
    }
    case GGML_T_IQ4_XS: {
        if (k % QK_K) return -1;
        const ref_block_iq4_xs* x = (const ref_block_iq4_xs*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            const uint8_t* qs = x[i].qs;
            const float d = fp16_to_f32(x[i].d);
            uint16_t sh;
            memcpy(&sh, &x[i].scales_h, 2);
            for (int ib = 0; ib < QK_K / 32; ++ib) {
                int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                const float dl = d * (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[j +  0] = dl * kvalues_iq4nl[qs[j] & 0xF];
                    y[j + 16] = dl * kvalues_iq4nl[qs[j] >>  4];
                }
                y  += 32;
                qs += 16;
            }
        }
        return 0;
    }
    default:
        return -2;
    }
}

int ggml_ref_dequant_rows(int qtype, const void* src, float* dst, int64_t ne0, int64_t n_rows) {
    size_t rb = ggml_ref_row_bytes(qtype, ne0);
    if (rb == 0) return -1;
    const uint8_t* s = (const uint8_t*)src;
    for (int64_t r = 0; r < n_rows; ++r) {
        int rc = dequant_row_impl(qtype, s + (size_t)r * rb, dst + (size_t)r * (size_t)ne0, ne0);
        if (rc != 0) return rc;
    }
    return 0;
}

typedef struct {
    int qtype;
    const uint8_t* W;
    const float* X;
    float* Y;
    int64_t M, N, K;
    size_t rb;
    int64_t r0, r1;
    int use_fp64;
    int rc;
} mm_task_t;

static void* mm_worker(void* arg) {
    mm_task_t* t = (mm_task_t*)arg;
    float* wrow = (float*)malloc((size_t)t->K * sizeof(float));
    if (!wrow) { t->rc = -3; return NULL; }
    for (int64_t n = t->r0; n < t->r1; ++n) {
        int rc = dequant_row_impl(t->qtype, t->W + (size_t)n * t->rb, wrow, t->K);
        if (rc != 0) { free(wrow); t->rc = rc; return NULL; }
        if (t->use_fp64) {
            for (int64_t m = 0; m < t->M; ++m) {
                const float* xr = t->X + (size_t)m * (size_t)t->K;
                double acc = 0.0;
                for (int64_t k = 0; k < t->K; ++k) acc += (double)xr[k] * (double)wrow[k];
                t->Y[(size_t)m * (size_t)t->N + (size_t)n] = (float)acc;
            }
        } else {
            for (int64_t m = 0; m < t->M; ++m) {
                const float* xr = t->X + (size_t)m * (size_t)t->K;
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                int64_t k = 0;
                for (; k + 3 < t->K; k += 4) {
                    a0 += xr[k + 0] * wrow[k + 0];
                    a1 += xr[k + 1] * wrow[k + 1];
                    a2 += xr[k + 2] * wrow[k + 2];
                    a3 += xr[k + 3] * wrow[k + 3];
                }
                float acc = (a0 + a1) + (a2 + a3);
                for (; k < t->K; ++k) acc += xr[k] * wrow[k];
                t->Y[(size_t)m * (size_t)t->N + (size_t)n] = acc;
            }
        }
    }
    free(wrow);
    t->rc = 0;
    return NULL;
}

int ggml_ref_matmul_f32(int qtype, const void* W, const float* X, float* Y,
                        int64_t M, int64_t N, int64_t K, int n_threads, int use_fp64) {
    size_t rb = ggml_ref_row_bytes(qtype, K);
    if (rb == 0) return -1;
    if (n_threads <= 1 || N < 64) {
        mm_task_t t = { qtype, (const uint8_t*)W, X, Y, M, N, K, rb, 0, N, use_fp64, 0 };
        mm_worker(&t);
        return t.rc;
    }
    if (n_threads > 64) n_threads = 64;
    if (n_threads > N) n_threads = (int)N;
    pthread_t th[64];
    mm_task_t tasks[64];
    for (int i = 0; i < n_threads; ++i) {
        tasks[i].qtype = qtype;
        tasks[i].W = (const uint8_t*)W;
        tasks[i].X = X;
        tasks[i].Y = Y;
        tasks[i].M = M;
        tasks[i].N = N;
        tasks[i].K = K;
        tasks[i].rb = rb;
        tasks[i].r0 = (N * i) / n_threads;
        tasks[i].r1 = (N * (i + 1)) / n_threads;
        tasks[i].use_fp64 = use_fp64;
        tasks[i].rc = 0;
        pthread_create(&th[i], NULL, mm_worker, &tasks[i]);
    }
    int rc = 0;
    for (int i = 0; i < n_threads; ++i) {
        pthread_join(th[i], NULL);
        if (tasks[i].rc != 0) rc = tasks[i].rc;
    }
    return rc;
}

static inline int nearest_iq4nl(float v) {
    if (v <= kvalues_iq4nl[0]) return 0;
    if (v >= kvalues_iq4nl[15]) return 15;
    int lo = 0, hi = 15;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (v < kvalues_iq4nl[mid]) hi = mid; else lo = mid;
    }
    return (v - kvalues_iq4nl[lo] < kvalues_iq4nl[hi] - v) ? lo : hi;
}

static void quant_block_f32(int dst_qtype, const float* x, uint8_t* o) {
    if (dst_qtype == GGML_T_Q8_0) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) { float a = fabsf(x[j]); if (a > amax) amax = a; }
        float d = amax / 127.0f;
        float id = d != 0.f ? 1.0f / d : 0.f;
        uint16_t dh = f32_to_fp16(d);
        memcpy(o, &dh, 2);
        for (int j = 0; j < 32; ++j) {
            int q = (int)lrintf(x[j] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            o[2 + j] = (uint8_t)(int8_t)q;
        }
    } else if (dst_qtype == GGML_T_Q4_0) {
        float amax = 0.f, maxv = 0.f;
        for (int j = 0; j < 32; ++j) {
            float a = fabsf(x[j]);
            if (a > amax) { amax = a; maxv = x[j]; }
        }
        float d = maxv / -8.0f;
        float id = d != 0.f ? 1.0f / d : 0.f;
        uint16_t dh = f32_to_fp16(d);
        memcpy(o, &dh, 2);
        for (int j = 0; j < 16; ++j) {
            int q0 = (int)(x[j]      * id + 8.5f);
            int q1 = (int)(x[j + 16] * id + 8.5f);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            o[2 + j] = (uint8_t)(q0 | (q1 << 4));
        }
    } else if (dst_qtype == GGML_T_IQ4_NL) {
        /* GGML reference scale init + 1-step least-squares refinement for IQ4_NL. */
        float amax = 0.f, maxv = 0.f;
        for (int j = 0; j < 32; ++j) {
            float a = fabsf(x[j]);
            if (a > amax) { amax = a; maxv = x[j]; }
        }
        float d = maxv / -127.0f;
        uint8_t idx[32];
        if (d == 0.f) {
            memset(o, 0, 18);
            return;
        }
        for (int it = 0; it < 2; ++it) {
            float id = 1.0f / d;
            float num = 0.f, den = 0.f;
            for (int j = 0; j < 32; ++j) {
                int q = nearest_iq4nl(x[j] * id);
                idx[j] = (uint8_t)q;
                float w = (float)kvalues_iq4nl[q];
                num += x[j] * w;
                den += w * w;
            }
            if (den > 0.f) d = num / den;
        }
        float id = d != 0.f ? 1.0f / d : 0.f;
        for (int j = 0; j < 32; ++j) idx[j] = (uint8_t)nearest_iq4nl(x[j] * id);
        uint16_t dh = f32_to_fp16(d);
        memcpy(o, &dh, 2);
        for (int j = 0; j < 16; ++j) o[2 + j] = (uint8_t)(idx[j] | (idx[j + 16] << 4));
    }
}

typedef struct {
    int dst_qtype;
    int is_bf16;
    const void* src;
    uint8_t* dst;
    int64_t b0, b1;
    size_t ts;
} q_task_t;

static void* q_worker(void* arg) {
    q_task_t* t = (q_task_t*)arg;
    float tmp[32];
    if (t->is_bf16) {
        const uint16_t* s = (const uint16_t*)t->src;
        for (int64_t b = t->b0; b < t->b1; ++b) {
            for (int j = 0; j < 32; ++j) tmp[j] = bf16_to_f32(s[b * 32 + j]);
            quant_block_f32(t->dst_qtype, tmp, t->dst + (size_t)b * t->ts);
        }
    } else {
        const float* s = (const float*)t->src;
        for (int64_t b = t->b0; b < t->b1; ++b) {
            quant_block_f32(t->dst_qtype, s + b * 32, t->dst + (size_t)b * t->ts);
        }
    }
    return NULL;
}

static int quant_dispatch(int dst_qtype, int is_bf16, const void* src, void* dst, int64_t ne0, int64_t n_rows, int n_threads) {
    if (dst_qtype != GGML_T_Q8_0 && dst_qtype != GGML_T_Q4_0 && dst_qtype != GGML_T_IQ4_NL) return -2;
    if (ne0 % 32 != 0) return -1;
    int64_t nb = (ne0 / 32) * n_rows;
    size_t ts = (size_t)ggml_ref_type_size(dst_qtype);
    if (n_threads <= 1 || nb < 1024) {
        q_task_t t = { dst_qtype, is_bf16, src, (uint8_t*)dst, 0, nb, ts };
        q_worker(&t);
        return 0;
    }
    if (n_threads > 64) n_threads = 64;
    pthread_t th[64];
    q_task_t tasks[64];
    for (int i = 0; i < n_threads; ++i) {
        tasks[i] = (q_task_t){ dst_qtype, is_bf16, src, (uint8_t*)dst, (nb * i) / n_threads, (nb * (i + 1)) / n_threads, ts };
        pthread_create(&th[i], NULL, q_worker, &tasks[i]);
    }
    for (int i = 0; i < n_threads; ++i) pthread_join(th[i], NULL);
    return 0;
}

int ggml_ref_quantize_f32(int dst_qtype, const float* src, void* dst, int64_t ne0, int64_t n_rows, int n_threads) {
    return quant_dispatch(dst_qtype, 0, src, dst, ne0, n_rows, n_threads);
}

int ggml_ref_quantize_bf16(int dst_qtype, const uint16_t* src, void* dst, int64_t ne0, int64_t n_rows, int n_threads) {
    return quant_dispatch(dst_qtype, 1, src, dst, ne0, n_rows, n_threads);
}
