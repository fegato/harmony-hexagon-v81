// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Harmony Contributors
//
// hw_quant/v6/avx512_vnni_pack.c
// ==============================
// 96-thread OpenMP + AVX-512F / BW / VL / VNNI Stage-3 quantization & packing
// accelerator for Harmony V6-B on 2x Intel Xeon Gold 6252 (`ws2`).
//
// Build on ws2 (zero external deps, gcc only):
//   gcc -O3 -march=native -mavx512f -mavx512bw -mavx512vl -mavx512vnni -fopenmp -shared -fPIC
//       hw_quant/v6/avx512_vnni_pack.c -o hw_quant/v6/libv6b_avx512_pack.so -lm

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(_WIN32)
#define V6B_EXPORT __declspec(dllexport)
#else
#define V6B_EXPORT __attribute__((visibility("default")))
#endif

// Feature bitmask returned by v6b_abi_features()
#define V6B_FEAT_AVX512F    (1u << 0)
#define V6B_FEAT_AVX512BW   (1u << 1)
#define V6B_FEAT_AVX512VNNI (1u << 2)
#define V6B_FEAT_OPENMP     (1u << 3)

static const float kW4MseAlphas[11] = {
    1.00f, 0.98f, 0.96f, 0.94f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f, 0.78f, 0.74f
};

// Exact IEEE-754 float32 -> float16 (round-to-nearest-even) & float16 -> float32
static inline uint16_t f32_to_f16_rne(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0u) return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);  // clamp to max normal 65504
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t half = 1u << (shift - 1u);
        uint32_t rounded = (mant + half - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | rounded);
    }
    uint32_t mant_hi = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant_hi & 1u))) {
        mant_hi++;
        if (mant_hi == 0x400u) {
            mant_hi = 0u;
            new_exp++;
            if (new_exp >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | mant_hi);
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            // Subnormal FP16 -> exact normalized FP32
            float v = ldexpf((float)mant, -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

// IEEE round-to-nearest-even to match numpy.round / torch.round exactly
static inline float rintf_even(float x) {
    return nearbyintf(x);
}

V6B_EXPORT uint32_t v6b_abi_features(void) {
    uint32_t f = 0u;
#if defined(__AVX512F__)
    f |= V6B_FEAT_AVX512F;
#endif
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    f |= V6B_FEAT_AVX512BW;
#endif
#if defined(__AVX512VNNI__)
    f |= V6B_FEAT_AVX512VNNI;
#endif
#if defined(_OPENMP)
    f |= V6B_FEAT_OPENMP;
#endif
    return f;
}

// ============================================================================
// 1. Batched In-Place Normalized FWHT-64 (4x ZMM Register Butterfly + OpenMP)
// ============================================================================
static inline void fwht64_block_scalar(float *p) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = p[i + j];
                float b = p[i + j + len];
                p[i + j] = a + b;
                p[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) p[i] *= 0.125f;
}

#if defined(__AVX512F__)
static inline __m512 fwht16_zmm(__m512 v) {
    // Stage 1 (stride 1): pairs (0,1), (2,3), ...
    const __m512 s1 = _mm512_setr_ps(
        1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f,
        1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f);
    __m512 sw = _mm512_permute_ps(v, 0xB1);  // swap adjacent pairs
    v = _mm512_add_ps(_mm512_mul_ps(v, s1), sw);  // wait: even=v+sw, odd=sw-v -> exact!

    // Stage 2 (stride 2): (0,2), (1,3), ...
    const __m512 s2 = _mm512_setr_ps(
        1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f,
        1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f);
    sw = _mm512_permute_ps(v, 0x4E);
    v = _mm512_add_ps(_mm512_mul_ps(v, s2), sw);

    // Stage 3 (stride 4): swap 128b halves inside each 256b lane
    const __m512 s4 = _mm512_setr_ps(
        1.f, 1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f,
        1.f, 1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f);
    sw = _mm512_shuffle_f32x4(v, v, 0xB1);
    v = _mm512_add_ps(_mm512_mul_ps(v, s4), sw);

    // Stage 4 (stride 8): swap low/high 256b halves
    const __m512 s8 = _mm512_setr_ps(
        1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
        -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f);
    sw = _mm512_shuffle_f32x4(v, v, 0x4E);
    v = _mm512_add_ps(_mm512_mul_ps(v, s8), sw);
    return v;
}

static inline void fwht64_block_avx512(float *p) {
    __m512 v0 = fwht16_zmm(_mm512_loadu_ps(p + 0));
    __m512 v1 = fwht16_zmm(_mm512_loadu_ps(p + 16));
    __m512 v2 = fwht16_zmm(_mm512_loadu_ps(p + 32));
    __m512 v3 = fwht16_zmm(_mm512_loadu_ps(p + 48));

    // Stage 5 (stride 16)
    __m512 a0 = _mm512_add_ps(v0, v1);
    __m512 a1 = _mm512_sub_ps(v0, v1);
    __m512 a2 = _mm512_add_ps(v2, v3);
    __m512 a3 = _mm512_sub_ps(v2, v3);

    // Stage 6 (stride 32) + 1/sqrt(64) = 0.125f
    const __m512 sc = _mm512_set1_ps(0.125f);
    _mm512_storeu_ps(p + 0,  _mm512_mul_ps(_mm512_add_ps(a0, a2), sc));
    _mm512_storeu_ps(p + 16, _mm512_mul_ps(_mm512_add_ps(a1, a3), sc));
    _mm512_storeu_ps(p + 32, _mm512_mul_ps(_mm512_sub_ps(a0, a2), sc));
    _mm512_storeu_ps(p + 48, _mm512_mul_ps(_mm512_sub_ps(a1, a3), sc));
}
#endif

V6B_EXPORT int v6b_fwht64_f32_omp(
    float *data,
    size_t n_rows,
    size_t k_cols,
    const int8_t *signs_opt
) {
    if (!data || (k_cols % 64u) != 0u) return -1;
    const size_t n_blocks = k_cols / 64u;
    #pragma omp parallel for schedule(static)
    for (ptrdiff_t r = 0; r < (ptrdiff_t)n_rows; ++r) {
        float *row = data + (size_t)r * k_cols;
        if (signs_opt) {
            for (size_t k = 0; k < k_cols; ++k) {
                if (signs_opt[k] < 0) row[k] = -row[k];
            }
        }
        for (size_t b = 0; b < n_blocks; ++b) {
#if defined(__AVX512F__)
            fwht64_block_avx512(row + b * 64u);
#else
            fwht64_block_scalar(row + b * 64u);
#endif
        }
    }
    return 0;
}

// ============================================================================
// 2. OpenMP Q8_G64 TILE32 Dequantizer (`33 * K` bytes per 32-row tile)
// ============================================================================
V6B_EXPORT int v6b_dequant_q8_g64_tile32_omp(
    const uint8_t *blob,
    float *out_f32,
    size_t n_rows,
    size_t k_cols,
    int scale_exp_bias
) {
    if (!blob || !out_f32 || (n_rows % 32u) != 0u || (k_cols % 256u) != 0u) return -1;
    const size_t nt = n_rows / 32u;
    const size_t ng = k_cols / 64u;
    const size_t tbytes = 33u * k_cols;
    const float inv_sh = ldexpf(1.0f, -scale_exp_bias);

    #pragma omp parallel for schedule(static)
    for (ptrdiff_t t = 0; t < (ptrdiff_t)nt; ++t) {
        const uint8_t *tile = blob + (size_t)t * tbytes;
        const int8_t *q8 = (const int8_t *)tile;
        const uint16_t *sc_u16 = (const uint16_t *)(tile + 32u * k_cols);
        for (size_t lr = 0; lr < 32u; ++lr) {
            const int8_t *qrow = q8 + lr * k_cols;
            const uint16_t *srow = sc_u16 + lr * ng;
            float *orow = out_f32 + ((size_t)t * 32u + lr) * k_cols;
            for (size_t g = 0; g < ng; ++g) {
                const float s = f16_to_f32(srow[g]) * inv_sh;
                const int8_t *qg = qrow + g * 64u;
                float *og = orow + g * 64u;
#if defined(__AVX512F__)
                const __m512 vs = _mm512_set1_ps(s);
                for (size_t j = 0; j < 64u; j += 16u) {
                    __m128i qi8 = _mm_loadu_si128((const __m128i *)(qg + j));
                    __m512i qi32 = _mm512_cvtepi8_epi32(qi8);
                    __m512 qf = _mm512_cvtepi32_ps(qi32);
                    _mm512_storeu_ps(og + j, _mm512_mul_ps(qf, vs));
                }
#else
                for (size_t j = 0; j < 64u; ++j) og[j] = (float)qg[j] * s;
#endif
            }
        }
    }
    return 0;
}

// ============================================================================
// 3. OpenMP + AVX-512 11-Point MSE-Optimal W4_G64 TILE32 Quantizer & Packer
//    Bit-exact parity with `hw_quant/v6/repack_v5a_to_v6e.py` (17 * K B/tile)
// ============================================================================
V6B_EXPORT int v6b_quant_pack_w4_g64_tile32_omp(
    const float *w_f32,
    uint8_t *out_tile32,
    size_t n_rows,
    size_t k_cols,
    int exp_bias,
    double *out_metrics_4  // optional: [w_norm2, dq_norm2, dot, diff2]
) {
    if (!w_f32 || !out_tile32 || (n_rows % 32u) != 0u || (k_cols % 256u) != 0u) return -1;
    const size_t nt = n_rows / 32u;
    const size_t ng = k_cols / 64u;
    const size_t nblk256 = k_cols / 256u;
    const size_t tbytes = 17u * k_cols;
    const float shift = ldexpf(1.0f, exp_bias);
    const float inv_shift = ldexpf(1.0f, -exp_bias);
    const float fp16_min_norm = 6.103515625e-5f;  // 2^-14
    const float fp16_max_norm = 65504.0f;

    double tot_w2 = 0.0, tot_dq2 = 0.0, tot_dot = 0.0, tot_diff2 = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:tot_w2,tot_dq2,tot_dot,tot_diff2)
    for (ptrdiff_t t = 0; t < (ptrdiff_t)nt; ++t) {
        uint8_t *tile = out_tile32 + (size_t)t * tbytes;
        uint8_t *nib_base = tile;
        uint16_t *sc_base = (uint16_t *)(tile + 16u * k_cols);

        for (size_t lr = 0; lr < 32u; ++lr) {
            const float *row = w_f32 + ((size_t)t * 32u + lr) * k_cols;
            uint8_t *row_nib = nib_base + lr * (k_cols / 2u);
            uint16_t *row_sc = sc_base + lr * ng;

            for (size_t b = 0; b < nblk256; ++b) {
                uint8_t q256[256];
                for (size_t sg = 0; sg < 4u; ++sg) {
                    const size_t g = b * 4u + sg;
                    const float *wg = row + g * 64u;
                    float amax = 0.0f;
#if defined(__AVX512F__)
                    __m512 vabs_max = _mm512_setzero_ps();
                    const __m512i sign_mask = _mm512_set1_epi32(0x7FFFFFFF);
                    for (size_t j = 0; j < 64u; j += 16u) {
                        __m512 v = _mm512_castsi512_ps(
                            _mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(wg + j)), sign_mask));
                        vabs_max = _mm512_max_ps(vabs_max, v);
                    }
                    amax = _mm512_reduce_max_ps(vabs_max);
#else
                    for (size_t j = 0; j < 64u; ++j) {
                        float a = fabsf(wg[j]);
                        if (a > amax) amax = a;
                    }
#endif
                    uint8_t best_q[64];
                    float best_dq[64];
                    uint16_t best_su16 = 0u;
                    float best_err = 3.402823466e+38f;

                    if (amax == 0.0f) {
                        memset(best_q, 0, sizeof(best_q));
                        memset(best_dq, 0, sizeof(best_dq));
                        best_su16 = 0u;
                    } else {
                        for (int ai = 0; ai < 11; ++ai) {
                            float d_raw = (kW4MseAlphas[ai] * amax) / 15.0f;
                            float s_scaled = d_raw * shift;
                            if (s_scaled < fp16_min_norm) s_scaled = fp16_min_norm;
                            if (s_scaled > fp16_max_norm) s_scaled = fp16_max_norm;
                            uint16_t s_u16 = f32_to_f16_rne(s_scaled);
                            float d_q = f16_to_f32(s_u16) * inv_shift;
                            float inv_d = 1.0f / (d_q > 1e-30f ? d_q : 1e-30f);

                            float err = 0.0f;
                            uint8_t cand_q[64];
                            float cand_dq[64];
#if defined(__AVX512F__)
                            const __m512 vinv_d = _mm512_set1_ps(inv_d);
                            const __m512 vd_q = _mm512_set1_ps(d_q);
                            const __m512 v15 = _mm512_set1_ps(15.0f);
                            const __m512 v05 = _mm512_set1_ps(0.5f);
                            const __m512 v2 = _mm512_set1_ps(2.0f);
                            const __m512 v0 = _mm512_setzero_ps();
                            __m512 verr = _mm512_setzero_ps();
                            for (size_t j = 0; j < 64u; j += 16u) {
                                __m512 vw = _mm512_loadu_ps(wg + j);
                                __m512 qf = _mm512_mul_ps(_mm512_fmadd_ps(vw, vinv_d, v15), v05);
                                qf = _mm512_roundscale_ps(qf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                                qf = _mm512_min_ps(_mm512_max_ps(qf, v0), v15);
                                __m512 dq = _mm512_mul_ps(_mm512_fmsub_ps(v2, qf, v15), vd_q);
                                __m512 diff = _mm512_sub_ps(vw, dq);
                                verr = _mm512_fmadd_ps(diff, diff, verr);
                                _mm512_storeu_ps(cand_dq + j, dq);
                                __m512i qi32 = _mm512_cvttps_epi32(qf);
                                __m128i qi8 = _mm512_cvtepi32_epi8(qi32);
                                _mm_storeu_si128((__m128i *)(cand_q + j), qi8);
                            }
                            err = _mm512_reduce_add_ps(verr);
#else
                            for (size_t j = 0; j < 64u; ++j) {
                                float qf = rintf_even((wg[j] * inv_d + 15.0f) * 0.5f);
                                if (qf < 0.0f) qf = 0.0f;
                                if (qf > 15.0f) qf = 15.0f;
                                float dq = (2.0f * qf - 15.0f) * d_q;
                                float diff = wg[j] - dq;
                                err += diff * diff;
                                cand_q[j] = (uint8_t)qf;
                                cand_dq[j] = dq;
                            }
#endif
                            if (ai == 0 || err < best_err) {
                                best_err = err;
                                best_su16 = s_u16;
                                memcpy(best_q, cand_q, sizeof(best_q));
                                memcpy(best_dq, cand_dq, sizeof(best_dq));
                            }
                        }
                    }

                    row_sc[g] = best_su16;
                    memcpy(q256 + sg * 64u, best_q, 64u);
                    if (out_metrics_4) {
                        for (size_t j = 0; j < 64u; ++j) {
                            double wd = (double)wg[j];
                            double dd = (double)best_dq[j];
                            double df = wd - dd;
                            tot_w2 += wd * wd;
                            tot_dq2 += dd * dd;
                            tot_dot += wd * dd;
                            tot_diff2 += df * df;
                        }
                    }
                }
                // 128B HVX nibble interleave: byte[j] = lo4(q[j]) | (lo4(q[j+128]) << 4)
                uint8_t *dst_blk = row_nib + b * 128u;
                for (size_t j = 0; j < 128u; ++j) {
                    dst_blk[j] = (uint8_t)((q256[j] & 0x0Fu) | ((q256[j + 128u] & 0x0Fu) << 4));
                }
            }
        }
    }

    if (out_metrics_4) {
        out_metrics_4[0] = tot_w2;
        out_metrics_4[1] = tot_dq2;
        out_metrics_4[2] = tot_dot;
        out_metrics_4[3] = tot_diff2;
    }
    return 0;
}

// ============================================================================
// 4. OpenMP + AVX-512 Symmetric Q8_G64 TILE32 Quantizer & Packer (`33 * K`)
// ============================================================================
V6B_EXPORT int v6b_quant_pack_q8_g64_tile32_omp(
    const float *w_f32,
    uint8_t *out_tile32,
    size_t n_rows,
    size_t k_cols,
    int exp_bias
) {
    if (!w_f32 || !out_tile32 || (n_rows % 32u) != 0u || (k_cols % 256u) != 0u) return -1;
    const size_t nt = n_rows / 32u;
    const size_t ng = k_cols / 64u;
    const size_t tbytes = 33u * k_cols;
    const float shift = ldexpf(1.0f, exp_bias);
    const float inv_shift = ldexpf(1.0f, -exp_bias);
    const float fp16_min_norm = 6.103515625e-5f;
    const float fp16_max_norm = 65504.0f;

    #pragma omp parallel for schedule(static)
    for (ptrdiff_t t = 0; t < (ptrdiff_t)nt; ++t) {
        uint8_t *tile = out_tile32 + (size_t)t * tbytes;
        int8_t *q8_base = (int8_t *)tile;
        uint16_t *sc_base = (uint16_t *)(tile + 32u * k_cols);
        for (size_t lr = 0; lr < 32u; ++lr) {
            const float *row = w_f32 + ((size_t)t * 32u + lr) * k_cols;
            int8_t *qrow = q8_base + lr * k_cols;
            uint16_t *srow = sc_base + lr * ng;
            for (size_t g = 0; g < ng; ++g) {
                const float *wg = row + g * 64u;
                int8_t *qg = qrow + g * 64u;
                float amax = 0.0f;
                for (size_t j = 0; j < 64u; ++j) {
                    float a = fabsf(wg[j]);
                    if (a > amax) amax = a;
                }
                if (amax == 0.0f) {
                    srow[g] = 0u;
                    memset(qg, 0, 64u);
                    continue;
                }
                float s_scaled = (amax / 127.0f) * shift;
                if (s_scaled < fp16_min_norm) s_scaled = fp16_min_norm;
                if (s_scaled > fp16_max_norm) s_scaled = fp16_max_norm;
                uint16_t su16 = f32_to_f16_rne(s_scaled);
                float d_q = f16_to_f32(su16) * inv_shift;
                float inv_d = 1.0f / (d_q > 1e-30f ? d_q : 1e-30f);
                srow[g] = su16;
                for (size_t j = 0; j < 64u; ++j) {
                    float qf = rintf_even(wg[j] * inv_d);
                    if (qf < -127.0f) qf = -127.0f;
                    if (qf > 127.0f) qf = 127.0f;
                    qg[j] = (int8_t)qf;
                }
            }
        }
    }
    return 0;
}

// ============================================================================
// 5. AVX-512 VNNI (`vpdpbusd`) Batched u8 x i8 -> i32 GEMM Audit Kernel (96T)
// ============================================================================
V6B_EXPORT int v6b_dot_u8_i8_vnni_omp(
    const uint8_t *a_u8,   // [m, k]
    const int8_t  *b_i8,   // [n, k]
    int32_t       *out_i32,// [m, n]
    size_t m,
    size_t n,
    size_t k
) {
    if (!a_u8 || !b_i8 || !out_i32) return -1;
    #pragma omp parallel for schedule(static)
    for (ptrdiff_t mi = 0; mi < (ptrdiff_t)m; ++mi) {
        const uint8_t *ar = a_u8 + (size_t)mi * k;
        int32_t *orow = out_i32 + (size_t)mi * n;
        for (size_t ni = 0; ni < n; ++ni) {
            const int8_t *br = b_i8 + ni * k;
            int32_t acc = 0;
            size_t ki = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
            __m512i vacc = _mm512_setzero_si512();
            for (; ki + 64u <= k; ki += 64u) {
                __m512i va = _mm512_loadu_si512((const void *)(ar + ki));
                __m512i vb = _mm512_loadu_si512((const void *)(br + ki));
                vacc = _mm512_dpbusd_epi32(vacc, va, vb);
            }
            acc = _mm512_reduce_add_epi32(vacc);
#endif
            for (; ki < k; ++ki) {
                acc += (int32_t)ar[ki] * (int32_t)br[ki];
            }
            orow[ni] = acc;
        }
    }
    return 0;
}
