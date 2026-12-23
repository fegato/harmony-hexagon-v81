/*
 * q4_fitq_ops.c — HVX-vectorized epilogue (16x32 vshuff transpose + exact
 * int64-split DC removal + non-FTZ Sterbenz FP16->FP32), orthonormal
 * FWHT-512/128 pre/post-sign helpers, symmetric per-vector int8 quantizer
 * with exact int32 sum_a, and parallel FTQ1 matrix/gate+up dispatch.
 *
 * Clean-room Apache-2.0 with Morrowmake/fitq (commit 06529180b5) attribution.
 * Compiles for both Hexagon v81 (-mv81 -mhvx -mhvx-length=128B) and portable
 * host-ref C11 (zero VTCM scalar accesses on Hexagon; NG-HW-VTCM-SCALAR safe).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "q4_fitq_v81.h"
#include "q4_format.h"
#include "q4_ipc.h"
#include "../hw_quant/v4/fitq_ref.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_types.h>
#include <hexagon_protos.h>
extern void *memalign(size_t alignment, size_t size);
extern void q4_hvx_fwht64_f32_v81(float *x, uint32_t n_blocks);
extern void q4_hvx_fwht128_presign_asm_v81(float *x, const uint8_t *in_signs, uint32_t n_blocks);
extern void q4_hvx_fwht128_postsign_asm_v81(float *x, const uint8_t *out_signs, uint32_t n_blocks);
extern void q4_hvx_fwht512_presign_asm_v81(float *x, const uint8_t *in_signs, uint32_t n_blocks);
extern void q4_hvx_quant_vec_i8_sum_asm_v81(const float *x, uint32_t K, int8_t *q_out,
                                            float *scale_out, int32_t *sum_a_out);
#endif

typedef void (*q4_fitq_work_fn_t)(void *arg, uint32_t worker_id, uint32_t n_workers);
#ifndef Q4_FITQ_STANDALONE_SIM
extern void     q4_pool_dispatch(struct q4_dsp_session *sess, q4_fitq_work_fn_t fn, void *arg);
extern uint32_t q4_session_n_workers(const struct q4_dsp_session *sess);
#else
static void q4_pool_dispatch(struct q4_dsp_session *sess, q4_fitq_work_fn_t fn, void *arg) {
    (void)sess;
    fn(arg, 0u, 1u);
}
static uint32_t q4_session_n_workers(const struct q4_dsp_session *sess) {
    (void)sess;
    return 1u;
}
#endif

static inline float fitq_f16_to_f32_scalar(uint16_t h) {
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
            uint32_t su = 0x33800000u; /* 2^-24 exact */
            float sf;
            memcpy(&sf, &su, 4);
            float mag = (float)man * sf;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void fitq_fwht_scalar_inplace(float *x, uint32_t blk, uint32_t n_blocks) {
    const float inv = 1.0f / sqrtf((float)blk);
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        float *p = x + (size_t)b * blk;
        for (uint32_t h = 1u; h < blk; h <<= 1) {
            for (uint32_t i = 0u; i < blk; i += (h << 1)) {
                for (uint32_t j = 0u; j < h; ++j) {
                    float u = p[i + j];
                    float v = p[i + j + h];
                    p[i + j]     = u + v;
                    p[i + j + h] = u - v;
                }
            }
        }
        for (uint32_t i = 0u; i < blk; ++i) p[i] *= inv;
    }
}

static void fitq_apply_signs_scalar(float *x, const uint8_t *bits, uint32_t n) {
    if (!bits) return;
    uint32_t *xu = (uint32_t *)x;
    for (uint32_t i = 0u; i < n; ++i) {
        if ((bits[i >> 3] >> (i & 7u)) & 1u) {
            xu[i] ^= 0x80000000u;
        }
    }
}

static inline void *fitq_alloc128(size_t bytes) {
#ifdef __hexagon__
    return memalign(128u, (bytes + 127u) & ~(size_t)127u);
#else
    return malloc(bytes);
#endif
}

void q4_fitq_copy_128b(void *dst, const void *src, uint32_t n_bytes) {
#ifdef __hexagon__
    if (n_bytes == 0u) return;
    if (((uintptr_t)src & 127u) == 0u) {
        const HVX_Vector *s = (const HVX_Vector *)src;
        const uint32_t nv = n_bytes >> 7;
        const uint32_t rem = n_bytes & 127u;
        if (((uintptr_t)dst & 127u) == 0u) {
            HVX_Vector *d = (HVX_Vector *)dst;
            for (uint32_t i = 0u; i < nv; ++i) d[i] = s[i];
        } else {
            uint8_t *db = (uint8_t *)dst;
            for (uint32_t i = 0u; i < nv; ++i) {
                *(HVX_UVector *)(db + (i << 7)) = s[i];
            }
        }
        if (rem) {
            uint8_t tmp[128] __attribute__((aligned(128)));
            *(HVX_Vector *)tmp = s[nv];
            memcpy((uint8_t *)dst + (nv << 7), tmp, rem);
        }
        return;
    }
#endif
    memcpy(dst, src, n_bytes);
}

void q4_fitq_copy_section_safe(void *dst, const uint8_t *base,
                               uint32_t off, uint32_t n_bytes, uint32_t cap) {
    if (!dst || !base || n_bytes == 0u || off > cap || n_bytes > cap - off) return;
    const uint64_t padded64 = ((uint64_t)n_bytes + 127ULL) & ~127ULL;
    if ((uint64_t)off + padded64 <= (uint64_t)cap) {
        q4_fitq_copy_128b(dst, base + off, n_bytes);
    } else {
        memcpy(dst, base + off, n_bytes);
    }
}

uint32_t q4_fitq_tile_words_u32(uint32_t code_id) {
    return fitq_tile_words((int)code_id);
}

#ifdef __hexagon__
static const uint32_t k_fitq_bitmask_32[32] __attribute__((aligned(128))) = {
    1u << 0,  1u << 1,  1u << 2,  1u << 3,  1u << 4,  1u << 5,  1u << 6,  1u << 7,
    1u << 8,  1u << 9,  1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15,
    1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23,
    1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31
};

static inline __attribute__((unused)) HVX_Vector fq_f2v(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return Q6_V_vsplat_R((int32_t)u);
}

static inline __attribute__((unused)) HVX_Vector fq_add(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}

static inline __attribute__((unused)) HVX_Vector fq_sub(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}

static inline __attribute__((unused)) HVX_Vector fq_mul(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

/* Exact 0-ULP full-range int32 -> IEEE-754 sf (safe across all [-2^31, 2^31-1]). */
static inline __attribute__((unused)) HVX_Vector fq_i32_to_sf(HVX_Vector x) {
    const HVX_Vector vm16    = Q6_V_vsplat_R(0x0000FFFF);
    const HVX_Vector vs15    = Q6_V_vsplat_R(0x00008000);
    const HVX_Vector vexp_lo = Q6_V_vsplat_R(0x4B000000); /* 2^23, ULP=1 */
    const HVX_Vector vexp_hi = Q6_V_vsplat_R(0x53000000); /* 2^39, ULP=2^16 */
    const HVX_Vector voff_hi = Q6_V_vsplat_R(0x53008000); /* 2^39 + 2^31 */
    HVX_Vector lo   = Q6_V_vand_VV(x, vm16);
    HVX_Vector hi   = Q6_V_vxor_VV(Q6_Vuw_vlsr_VuwR(x, 16), vs15);
    HVX_Vector f_lo = fq_sub(Q6_V_vor_VV(vexp_lo, lo), vexp_lo);
    HVX_Vector f_hi = fq_sub(Q6_V_vor_VV(vexp_hi, hi), voff_hi);
    return fq_add(f_hi, f_lo);
}

/* Exact non-FTZ IEEE-754 binary16 (in low 16 bits of each u32 lane) -> sf (NG-ISA-11b). */
static inline __attribute__((unused)) HVX_Vector fq_f16u32_to_sf(HVX_Vector vh) {
    const HVX_Vector vsmask  = Q6_V_vsplat_R(0x00008000);
    const HVX_Vector vemmask = Q6_V_vsplat_R(0x00007FFF);
    const HVX_Vector vmin_n  = Q6_V_vsplat_R(0x00000400);
    const HVX_Vector vebias  = Q6_V_vsplat_R(0x0001C000); /* (127 - 15) << 10 */
    const HVX_Vector vhalf   = Q6_V_vsplat_R(0x3F000000); /* 0.5f, LSB=2^-24 exact */
    HVX_Vector sign = Q6_Vw_vasl_VwR(Q6_V_vand_VV(vh, vsmask), 16);
    HVX_Vector em   = Q6_V_vand_VV(vh, vemmask);
    HVX_Vector norm = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(em, vebias), 13);
    HVX_Vector sub  = fq_sub(Q6_V_vor_VV(vhalf, em), vhalf);
    HVX_VectorPred q_sub = Q6_Q_vcmp_gt_VwVw(vmin_n, em);
    return Q6_V_vor_VV(Q6_V_vmux_QVV(q_sub, sub, norm), sign);
}

static __attribute__((noinline)) void fq_apply_signs_hvx(HVX_Vector *vecs, const uint8_t *bits, uint32_t n_vecs) {
    if (!bits) return;
    const HVX_Vector vbm   = *(const HVX_Vector *)k_fitq_bitmask_32;
    const HVX_Vector vsign = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector vzero = Q6_V_vzero();
    for (uint32_t i = 0u; i < n_vecs; ++i) {
        uint32_t w;
        memcpy(&w, bits + i * 4u, 4);
        HVX_VectorPred q = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vsplat_R((int32_t)w), vbm), vbm);
        vecs[i] = Q6_V_vxor_VV(vecs[i], Q6_V_vmux_QVV(q, vsign, vzero));
    }
}
#endif

/* =========================================================================
 * HVX-vectorized epilogue: 16x32 vshuff transpose + int64-split DC removal
 * + non-FTZ Sterbenz FP16->FP32. acc_swz and y_out MUST be 128B aligned.
 * ========================================================================= */
__attribute__((noinline))
void q4_hvx_fitq_epilogue_512_v81(const int32_t *acc_swz,
                                  const uint16_t *s_row_f16,
                                  float scale_mul,
                                  int32_t sum_a,
                                  int32_t c256,
                                  float *y_out) {
    const int64_t bias256 = (int64_t)sum_a * (int64_t)c256;
    const int32_t bias_r_i = (int32_t)(bias256 & 255LL);
    const int32_t bias_q = (int32_t)((bias256 - (int64_t)bias_r_i) >> 8);
    const float bias_r = (float)bias_r_i * (1.0f / 256.0f);

#ifdef __hexagon__
    if ((((uintptr_t)acc_swz | (uintptr_t)y_out) & 127u) == 0u) {
        q4_hvx_fitq_epilogue_512_asm_v81(acc_swz, s_row_f16, scale_mul, bias_q, bias_r, y_out);
        return;
    }
#endif
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t row = lane * 16u + r;
            float df = (float)(acc_swz[r * 32u + lane] - bias_q) - bias_r;
            y_out[row] = (df * scale_mul) * fitq_f16_to_f32_scalar(s_row_f16[row]);
        }
    }
}

void q4_hvx_fwht512_presign_f32_v81(float *x, const uint8_t *in_sign_bits, uint32_t n_blocks) {
    if (!x || n_blocks == 0u) return;
#ifdef __hexagon__
    if (((uintptr_t)x & 127u) == 0u) {
        if (((uintptr_t)in_sign_bits & 3u) == 0u) {
            q4_hvx_fwht512_presign_asm_v81(x, in_sign_bits, n_blocks);
            return;
        }
        /* Unaligned sign bitmap: apply via noinline HVX helper, then 0-B-frame ASM FWHT-512. */
        fq_apply_signs_hvx((HVX_Vector *)x, in_sign_bits, n_blocks * 16u);
        q4_hvx_fwht512_presign_asm_v81(x, NULL, n_blocks);
        return;
    }
#endif
    fitq_apply_signs_scalar(x, in_sign_bits, n_blocks * 512u);
    fitq_fwht_scalar_inplace(x, 512u, n_blocks);
}

void q4_hvx_fwht128_presign_f32_v81(float *x, const uint8_t *in_sign_bits, uint32_t n_blocks) {
    if (!x || n_blocks == 0u) return;
#ifdef __hexagon__
    if (((uintptr_t)x & 127u) == 0u) {
        if (((uintptr_t)in_sign_bits & 3u) == 0u) {
            q4_hvx_fwht128_presign_asm_v81(x, in_sign_bits, n_blocks);
            return;
        }
        fq_apply_signs_hvx((HVX_Vector *)x, in_sign_bits, n_blocks * 4u);
        q4_hvx_fwht128_presign_asm_v81(x, NULL, n_blocks);
        return;
    }
#endif
    fitq_apply_signs_scalar(x, in_sign_bits, n_blocks * 128u);
    fitq_fwht_scalar_inplace(x, 128u, n_blocks);
}

void q4_hvx_fwht128_postsign_f32_v81(float *x, const uint8_t *out_sign_bits, uint32_t n_blocks) {
    if (!x || n_blocks == 0u) return;
#ifdef __hexagon__
    if (((uintptr_t)x & 127u) == 0u) {
        if (((uintptr_t)out_sign_bits & 3u) == 0u) {
            q4_hvx_fwht128_postsign_asm_v81(x, out_sign_bits, n_blocks);
            return;
        }
        q4_hvx_fwht128_postsign_asm_v81(x, NULL, n_blocks);
        fq_apply_signs_hvx((HVX_Vector *)x, out_sign_bits, n_blocks * 4u);
        return;
    }
#endif
    fitq_fwht_scalar_inplace(x, 128u, n_blocks);
    fitq_apply_signs_scalar(x, out_sign_bits, n_blocks * 128u);
}

void q4_hvx_quant_vec_i8_sum(const float *x, uint32_t K, int8_t *q_out,
                             float *scale_out, int32_t *sum_a_out) {
    if (!x || !q_out || !scale_out || !sum_a_out) return;
#ifdef __hexagon__
    if (K > 0u && (K & 127u) == 0u && (((uintptr_t)x | (uintptr_t)q_out) & 127u) == 0u) {
        q4_hvx_quant_vec_i8_sum_asm_v81(x, K, q_out, scale_out, sum_a_out);
        return;
    }
#endif
    float amax = 0.0f;
    for (uint32_t i = 0u; i < K; ++i) {
        const float xi = x[i];
        if (!isfinite(xi)) continue;
        float a = fabsf(xi);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f) || !isfinite(amax)) {
        memset(q_out, 0, K);
        *scale_out = 0.0f;
        *sum_a_out = 0;
        return;
    }
    const float sc = amax * (1.0f / 127.0f);
    const float inv = 127.0f / amax;
    int32_t sum = 0;
    for (uint32_t i = 0u; i < K; ++i) {
        const float xi = x[i];
        float s = isfinite(xi) ? (xi * inv) : 0.0f;
        if (!isfinite(s)) s = 0.0f;
        if (s > 127.0f) s = 127.0f;
        if (s < -127.0f) s = -127.0f;
        int32_t q = (int32_t)nearbyintf(s);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        q_out[i] = (int8_t)q;
        sum += q;
    }
    *scale_out = sc;
    *sum_a_out = sum;
}

int q4_fitq_read_validate_hdr(const uint8_t *mat_base, uint32_t mat_max_bytes,
                              uint32_t exp_rows, uint32_t exp_cols,
                              q4_fitq_mat_hdr_t *hdr) {
    if (!mat_base || mat_max_bytes < 128u || !hdr) return Q4_ERR_INVALID_ARG;
    q4_fitq_copy_128b(hdr, mat_base, 128u);
    if (hdr->magic != Q4_FITQ_MAT_MAGIC) return Q4_ERR_BAD_MAGIC;
    const uint32_t nw = fitq_tile_words((int)hdr->code_id);
    if (nw == 0u) return Q4_ERR_UNSUPPORTED_QT;
    if (hdr->n_rows < 512u || (hdr->n_rows & 511u) != 0u ||
        hdr->n_cols < 16u || (hdr->n_cols & 15u) != 0u) return Q4_ERR_INVALID_ARG;
    if ((exp_rows && hdr->n_rows != exp_rows) || (exp_cols && hdr->n_cols != exp_cols)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (hdr->rot_in > 1u &&
        ((hdr->rot_in & (hdr->rot_in - 1u)) != 0u || (hdr->n_cols % hdr->rot_in) != 0u)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (hdr->rot_out > 1u &&
        ((hdr->rot_out & (hdr->rot_out - 1u)) != 0u || (hdr->n_rows % hdr->rot_out) != 0u)) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint64_t r_bands = hdr->n_rows >> 9;
    const uint64_t n_kt = hdr->n_cols >> 4;
    const uint64_t tile_bytes = r_bands * n_kt * (uint64_t)nw * 128ULL;
    const uint64_t srow_bytes = (uint64_t)hdr->n_rows * 2ULL;
    if (hdr->tiles_off < 128u || (hdr->tiles_off & 127u) != 0u ||
        (uint64_t)hdr->tiles_off + tile_bytes > (uint64_t)mat_max_bytes) return Q4_ERR_INVALID_ARG;
    if (hdr->srow_off < 128u || (hdr->srow_off & 127u) != 0u ||
        (uint64_t)hdr->srow_off + srow_bytes > (uint64_t)mat_max_bytes) return Q4_ERR_INVALID_ARG;
    if (hdr->flags & Q4_FITQ_FLAG_IN_SIGNS) {
        if (hdr->insign_off < 128u || (hdr->insign_off & 127u) != 0u ||
            (uint64_t)hdr->insign_off + (hdr->n_cols >> 3) > (uint64_t)mat_max_bytes) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    if (hdr->flags & Q4_FITQ_FLAG_OUT_SIGNS) {
        if (hdr->outsign_off < 128u || (hdr->outsign_off & 127u) != 0u ||
            (uint64_t)hdr->outsign_off + (hdr->n_rows >> 3) > (uint64_t)mat_max_bytes) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    return Q4_OK;
}

void q4_fitq_rot_in_inplace(float *x, uint32_t n_cols, uint16_t rot_in, const uint8_t *in_signs) {
    if (rot_in == 512u && (n_cols & 511u) == 0u) {
        q4_hvx_fwht512_presign_f32_v81(x, in_signs, n_cols >> 9);
    } else if (rot_in == 128u && (n_cols & 127u) == 0u) {
        q4_hvx_fwht128_presign_f32_v81(x, in_signs, n_cols >> 7);
    } else if (rot_in <= 1u) {
#ifdef __hexagon__
        if (in_signs && (n_cols & 31u) == 0u && ((uintptr_t)x & 127u) == 0u) {
            fq_apply_signs_hvx((HVX_Vector *)x, in_signs, n_cols >> 5);
            return;
        }
#endif
        fitq_apply_signs_scalar(x, in_signs, n_cols);
    } else {
        fitq_apply_signs_scalar(x, in_signs, n_cols);
        if (rot_in > 1u && (rot_in & (rot_in - 1u)) == 0u && (n_cols % rot_in) == 0u) {
            fitq_fwht_scalar_inplace(x, rot_in, n_cols / rot_in);
        }
    }
}

void q4_fitq_rot_out_inplace(float *y, uint32_t n_rows, uint16_t rot_out, const uint8_t *out_signs) {
    if (rot_out == 128u && (n_rows & 127u) == 0u) {
        q4_hvx_fwht128_postsign_f32_v81(y, out_signs, n_rows >> 7);
    } else if (rot_out == 512u && (n_rows & 511u) == 0u) {
        q4_hvx_fwht512_presign_f32_v81(y, NULL, n_rows >> 9);
#ifdef __hexagon__
        if (out_signs && ((uintptr_t)y & 127u) == 0u) {
            fq_apply_signs_hvx((HVX_Vector *)y, out_signs, n_rows >> 5);
            return;
        }
#endif
        fitq_apply_signs_scalar(y, out_signs, n_rows);
    } else if (rot_out <= 1u) {
#ifdef __hexagon__
        if (out_signs && (n_rows & 31u) == 0u && ((uintptr_t)y & 127u) == 0u) {
            fq_apply_signs_hvx((HVX_Vector *)y, out_signs, n_rows >> 5);
            return;
        }
#endif
        fitq_apply_signs_scalar(y, out_signs, n_rows);
    } else {
        if (rot_out > 1u && (rot_out & (rot_out - 1u)) == 0u && (n_rows % rot_out) == 0u) {
            fitq_fwht_scalar_inplace(y, rot_out, n_rows / rot_out);
        }
        fitq_apply_signs_scalar(y, out_signs, n_rows);
    }
}

static void fitq_band_gemv_scalar(const uint32_t *band_tiles, uint32_t n_kt, uint32_t code_id,
                                  const int8_t *a_s8, int32_t *acc_swz) {
    const uint32_t nw = fitq_tile_words((int)code_id);
    memset(acc_swz, 0, 512u * sizeof(int32_t));
    if (nw == 0u || !band_tiles || !a_s8) return;
    uint8_t tile_u8[256] = {0};
    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        const uint32_t *tk = band_tiles + (size_t)kt * nw * 32u;
        const int8_t *ak = a_s8 + (size_t)kt * 16u;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            if (fitq_decode_tile32_lane(tk, lane, (int)code_id, tile_u8, NULL) != 0) continue;
            for (uint32_t r = 0u; r < 16u; ++r) {
                int32_t s = 0;
                for (uint32_t c = 0u; c < 16u; ++c) s += (int32_t)tile_u8[r * 16u + c] * (int32_t)ak[c];
                acc_swz[r * 32u + lane] += s;
            }
        }
    }
}

void q4_fitq_run_slice(const uint32_t *tiles_ptr, uint32_t code_id,
                       const int8_t *a_ptr, uint32_t a_stride,
                       int32_t *acc_dst, uint32_t kt_cnt, uint32_t step, int use_hvx) {
    if (kt_cnt == 0u) {
        memset(acc_dst, 0, (size_t)step * 512u * sizeof(int32_t));
        return;
    }
#ifdef __hexagon__
    if (use_hvx && code_id == FITQ_CODE_T2) {
        if (step == 4u) {
            q4_hvx_fitq_t2_tile32_k4_v81(tiles_ptr, a_ptr, a_stride, acc_dst, kt_cnt);
        } else if (step == 2u) {
            q4_hvx_fitq_t2_tile32_k2_v81(tiles_ptr, a_ptr, a_stride, acc_dst, kt_cnt);
        } else {
            for (uint32_t s = 0u; s < step; ++s) {
                q4_hvx_fitq_t2_tile32_k1_v81(tiles_ptr, a_ptr + (size_t)s * a_stride,
                                             acc_dst + (size_t)s * 512u, kt_cnt);
            }
        }
        return;
    }
    if (use_hvx && code_id == FITQ_CODE_T2P5) {
        if (step == 4u) {
            q4_hvx_fitq_t2p5_tile32_k4_v81(tiles_ptr, a_ptr, a_stride, acc_dst, kt_cnt);
        } else if (step == 2u) {
            q4_hvx_fitq_t2p5_tile32_k2_v81(tiles_ptr, a_ptr, a_stride, acc_dst, kt_cnt);
        } else {
            for (uint32_t s = 0u; s < step; ++s) {
                q4_hvx_fitq_t2p5_tile32_k1_v81(tiles_ptr, a_ptr + (size_t)s * a_stride,
                                               acc_dst + (size_t)s * 512u, kt_cnt);
            }
        }
        return;
    }
    if (use_hvx && code_id == FITQ_CODE_T3) {
        if (step == 4u) {
            q4_hvx_fitq_t3_tile32_k4_v81(tiles_ptr, a_ptr, a_stride, acc_dst, kt_cnt);
        } else if (step == 2u) {
            q4_hvx_fitq_t3_tile32_k2_v81(tiles_ptr, a_ptr, a_stride, acc_dst, kt_cnt);
        } else {
            for (uint32_t s = 0u; s < step; ++s) {
                q4_hvx_fitq_t3_tile32_k1_v81(tiles_ptr, a_ptr + (size_t)s * a_stride,
                                             acc_dst + (size_t)s * 512u, kt_cnt);
            }
        }
        return;
    }
    if (use_hvx && code_id == FITQ_CODE_T4) {
        if (step == 8u) {
            q4_hvx_fitq_t4_tile32_k8_v81(tiles_ptr, a_ptr, a_stride, acc_dst, kt_cnt);
        } else if (step == 6u) {
            q4_hvx_fitq_t4_tile32_k6_v81(tiles_ptr, a_ptr, a_stride, acc_dst, kt_cnt);
        } else if (step == 4u) {
            q4_hvx_fitq_t4_tile32_k4_v81(tiles_ptr, a_ptr, a_stride, acc_dst, kt_cnt);
        } else if (step == 2u) {
            q4_hvx_fitq_t4_tile32_k2_v81(tiles_ptr, a_ptr, a_stride, acc_dst, kt_cnt);
        } else {
            for (uint32_t s = 0u; s < step; ++s) {
                q4_hvx_fitq_t4_tile32_k1_v81(tiles_ptr, a_ptr + (size_t)s * a_stride,
                                             acc_dst + (size_t)s * 512u, kt_cnt);
            }
        }
        return;
    }
#else
    (void)use_hvx;
#endif
    for (uint32_t s = 0u; s < step; ++s) {
        fitq_band_gemv_scalar(tiles_ptr, kt_cnt, code_id,
                              a_ptr + (size_t)s * a_stride, acc_dst + (size_t)s * 512u);
    }
}

void q4_fitq_acc_add_512(int32_t *dst, const int32_t *src) {
#ifdef __hexagon__
    HVX_Vector *d = (HVX_Vector *)dst;
    const HVX_Vector *s = (const HVX_Vector *)src;
    for (uint32_t i = 0u; i < 16u; ++i) d[i] = Q6_Vw_vadd_VwVw(d[i], s[i]);
#else
    for (uint32_t i = 0u; i < 512u; ++i) dst[i] += src[i];
#endif
}

typedef struct {
    const uint32_t *tiles;
    const int8_t   *x_q;
    uint32_t        n_bands;
    uint32_t        n_kt;
    uint32_t        nw;
    uint32_t        code_id;
    uint32_t        a_stride;
    uint32_t        step;
    uint32_t        splits;
    int             use_hvx;
    int32_t        *acc_pool; /* [n_bands * splits * step * 512] */
} fitq_mat_job_t;

static void fitq_mat_worker(void *arg, uint32_t wid, uint32_t nw_tot) {
    const fitq_mat_job_t *j = (const fitq_mat_job_t *)arg;
    const uint32_t n_tasks = j->n_bands * j->splits;
    if (wid >= n_tasks) return;
    for (uint32_t tid = wid; tid < n_tasks; tid += nw_tot) {
        const uint32_t band = tid / j->splits;
        const uint32_t sp   = tid % j->splits;
        const uint32_t kt0  = (j->n_kt * sp) / j->splits;
        const uint32_t kt1  = (j->n_kt * (sp + 1u)) / j->splits;
        const uint32_t *tp  = j->tiles + ((size_t)band * j->n_kt + kt0) * j->nw * 32u;
        const int8_t   *ap  = j->x_q + (size_t)kt0 * 16u;
        int32_t *dst = j->acc_pool + (size_t)tid * j->step * 512u;
        q4_fitq_run_slice(tp, j->code_id, ap, j->a_stride, dst, kt1 - kt0, j->step, j->use_hvx);
    }
}

typedef struct {
    const uint32_t *g_tiles;
    const uint32_t *u_tiles;
    const int8_t   *x_q;
    uint32_t        n_kt;
    uint32_t        g_nw, u_nw;
    uint32_t        g_code, u_code;
    uint32_t        a_stride;
    uint32_t        step;
    uint32_t        splits; /* tasks per matrix (<= 4 so 2*splits <= 8) */
    int             use_hvx;
    int32_t        *acc_pool;
} fitq_gu_job_t;

static void fitq_gu_worker(void *arg, uint32_t wid, uint32_t nw_tot) {
    const fitq_gu_job_t *j = (const fitq_gu_job_t *)arg;
    const uint32_t n_tasks = 2u * j->splits;
    if (wid >= n_tasks) return;
    for (uint32_t tid = wid; tid < n_tasks; tid += nw_tot) {
        const int is_u     = (tid >= j->splits);
        const uint32_t sp  = is_u ? (tid - j->splits) : tid;
        const uint32_t kt0 = (j->n_kt * sp) / j->splits;
        const uint32_t kt1 = (j->n_kt * (sp + 1u)) / j->splits;
        const uint32_t nw  = is_u ? j->u_nw : j->g_nw;
        const uint32_t *tp = (is_u ? j->u_tiles : j->g_tiles) + (size_t)kt0 * nw * 32u;
        int32_t *dst = j->acc_pool + (size_t)tid * j->step * 512u;
        q4_fitq_run_slice(tp, is_u ? j->u_code : j->g_code,
                          j->x_q + (size_t)kt0 * 16u, j->a_stride, dst, kt1 - kt0, j->step, j->use_hvx);
    }
}

int q4_fitq_mat_forward_f32(struct q4_dsp_session *sess,
                            const uint8_t *mat_base, uint32_t mat_max_bytes,
                            uint32_t exp_rows, uint32_t exp_cols,
                            const float *x_f32, const int8_t *preq_x,
                            const float *preq_scale, const int32_t *preq_sum,
                            uint32_t nt, int use_ref,
                            q4_fitq_scratch_t *scratch, float *y_out) {
    if (!mat_base || mat_max_bytes < 128u || nt == 0u || !y_out) return Q4_ERR_INVALID_ARG;
    if (preq_x) {
        if (!preq_scale || !preq_sum) return Q4_ERR_INVALID_ARG;
    } else {
        if (!x_f32) return Q4_ERR_INVALID_ARG;
    }
    q4_fitq_scratch_t *sc_heap = NULL;
    if (!scratch) {
        sc_heap = (q4_fitq_scratch_t *)fitq_alloc128(sizeof(q4_fitq_scratch_t));
        if (!sc_heap) return Q4_ERR_INTERNAL;
        scratch = sc_heap;
    }
    q4_fitq_mat_hdr_t *hdr = (q4_fitq_mat_hdr_t *)scratch->hdr0;
    int rc = q4_fitq_read_validate_hdr(mat_base, mat_max_bytes, exp_rows, exp_cols, hdr);
    if (rc != Q4_OK) { free(sc_heap); return rc; }

    const uint32_t rows    = hdr->n_rows;
    const uint32_t cols    = hdr->n_cols;
    const uint32_t n_bands = rows >> 9;
    const uint32_t n_kt    = cols >> 4;
    const uint32_t nw      = fitq_tile_words((int)hdr->code_id);
    if (n_bands == 0u || n_kt == 0u || nw == 0u) { free(sc_heap); return Q4_ERR_INVALID_ARG; }
    const int use_hvx      = (!use_ref && (((uintptr_t)(mat_base + hdr->tiles_off) & 127u) == 0u));

    /* All temporaries live in 128B-aligned heap workspace (frame < 512 B, 0 scalar VTCM reads). */
    uint16_t *srow_heap = NULL;
    uint16_t *srow_ddr  = scratch->srow;
    if (rows > 2048u) {
        srow_heap = (uint16_t *)fitq_alloc128((size_t)rows * 2u);
        if (!srow_heap) { free(sc_heap); return Q4_ERR_INTERNAL; }
        srow_ddr = srow_heap;
    }
    q4_fitq_copy_section_safe(srow_ddr, mat_base, hdr->srow_off, rows * 2u, mat_max_bytes);

    uint8_t *insign_heap = NULL;
    uint8_t *outsign_heap = NULL;
    const uint8_t *in_signs = NULL;
    const uint8_t *out_signs = NULL;
    if (hdr->flags & Q4_FITQ_FLAG_IN_SIGNS) {
        const uint32_t isz = cols >> 3;
        if (isz <= sizeof(scratch->insign0)) {
            q4_fitq_copy_section_safe(scratch->insign0, mat_base, hdr->insign_off, isz, mat_max_bytes);
            in_signs = scratch->insign0;
        } else {
            insign_heap = (uint8_t *)fitq_alloc128(isz);
            if (!insign_heap) { free(srow_heap); free(sc_heap); return Q4_ERR_INTERNAL; }
            q4_fitq_copy_section_safe(insign_heap, mat_base, hdr->insign_off, isz, mat_max_bytes);
            in_signs = insign_heap;
        }
    }
    if (hdr->flags & Q4_FITQ_FLAG_OUT_SIGNS) {
        const uint32_t osz = rows >> 3;
        if (osz <= sizeof(scratch->outsign0)) {
            q4_fitq_copy_section_safe(scratch->outsign0, mat_base, hdr->outsign_off, osz, mat_max_bytes);
            out_signs = scratch->outsign0;
        } else {
            outsign_heap = (uint8_t *)fitq_alloc128(osz);
            if (!outsign_heap) { free(insign_heap); free(srow_heap); free(sc_heap); return Q4_ERR_INTERNAL; }
            q4_fitq_copy_section_safe(outsign_heap, mat_base, hdr->outsign_off, osz, mat_max_bytes);
            out_signs = outsign_heap;
        }
    }

    int32_t *acc_heap = NULL;
    int32_t *acc_pool = scratch->acc;
    const uint32_t n_workers = sess ? q4_session_n_workers(sess) : 1u;
    const int can_k8 = (use_hvx && hdr->code_id == FITQ_CODE_T4 && nt >= 5u) ? 1 : 0;
    const uint32_t max_step = can_k8 ? ((nt >= 7u) ? 8u : 6u) : 4u;
    uint32_t splits = (n_bands < n_workers && n_workers > 1u) ? (n_workers / n_bands) : 1u;
    if (splits > 12u / n_bands) splits = 12u / n_bands;
    if (splits > n_kt) splits = n_kt;
    if (splits < 1u) splits = 1u;
    if (n_bands * splits > 12u) splits = 1u;
    if ((size_t)n_bands * splits * max_step > 48u) {
        const size_t need_acc = (size_t)n_bands * splits * max_step * 512u * sizeof(int32_t);
        acc_heap = (int32_t *)fitq_alloc128(need_acc);
        if (!acc_heap) { free(outsign_heap); free(insign_heap); free(srow_heap); free(sc_heap); return Q4_ERR_INTERNAL; }
        acc_pool = acc_heap;
    }

    float sc_loc[8];
    int32_t sum_loc[8];
    float *xrot_heap = NULL;
    int8_t *xq_heap = NULL;
    const int need_pad_xq = (use_hvx && (((nt & 3u) == 3u) || (can_k8 && (nt & 7u) == 5u))) ? 1 : 0;
    if (!preq_x && cols > 2048u) {
        xrot_heap = (float *)fitq_alloc128((size_t)cols * sizeof(float));
    }
    if ((!preq_x || need_pad_xq) && (size_t)max_step * cols > sizeof(scratch->xq)) {
        xq_heap = (int8_t *)fitq_alloc128((size_t)max_step * cols);
    }
    if ((!preq_x && cols > 2048u && !xrot_heap) ||
        ((!preq_x || need_pad_xq) && (size_t)max_step * cols > sizeof(scratch->xq) && !xq_heap)) {
        free(xrot_heap); free(xq_heap); free(acc_heap); free(outsign_heap); free(insign_heap); free(srow_heap); free(sc_heap);
        return Q4_ERR_INTERNAL;
    }
    float  *xrot   = xrot_heap ? xrot_heap : scratch->xrot;
    int8_t *xq_buf = xq_heap   ? xq_heap   : scratch->xq;

    for (uint32_t t0 = 0u; t0 < nt; ) {
        const uint32_t rem = nt - t0;
        /* Wave 3C-2 (D1b) + Mastery Wave: rem in [7..8] -> k8; rem in [5..6] -> k6 (0 dummy pad at M=6!); rem==3 -> k4. */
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
        if (preq_x) {
            if (step_real < step_run) {
                const int8_t *src_xq = preq_x + (size_t)t0 * cols;
                if (xq_buf != src_xq) {
                    memcpy(xq_buf, src_xq, (size_t)step_real * cols);
                }
                memset(xq_buf + (size_t)step_real * cols, 0, (size_t)(step_run - step_real) * cols);
                for (uint32_t s = 0u; s < step_real; ++s) {
                    sc_loc[s]  = preq_scale[t0 + s];
                    sum_loc[s] = preq_sum[t0 + s];
                }
                for (uint32_t s = step_real; s < step_run; ++s) {
                    sc_loc[s]  = 0.0f;
                    sum_loc[s] = 0;
                }
                cur_xq  = xq_buf;
                cur_sc  = sc_loc;
                cur_sum = sum_loc;
            } else {
                cur_xq  = preq_x + (size_t)t0 * cols;
                cur_sc  = preq_scale + t0;
                cur_sum = preq_sum + t0;
            }
        } else {
            for (uint32_t s = 0u; s < step_real; ++s) {
                const float *xs = x_f32 + (size_t)(t0 + s) * cols;
#ifdef __hexagon__
                if (use_hvx && hdr->rot_in == 512u && (cols & 511u) == 0u &&
                    (((uintptr_t)xs | (uintptr_t)xrot | (uintptr_t)(xq_buf + (size_t)s * cols)) & 127u) == 0u &&
                    (((uintptr_t)in_signs & 3u) == 0u)) {
                    q4_hvx_fwht512_quant_i8_sum_v81(xs, in_signs, cols >> 9, xrot,
                                                    xq_buf + (size_t)s * cols, &sc_loc[s], &sum_loc[s]);
                    continue;
                }
#endif
                memcpy(xrot, xs, (size_t)cols * sizeof(float));
                q4_fitq_rot_in_inplace(xrot, cols, hdr->rot_in, in_signs);
                q4_hvx_quant_vec_i8_sum(xrot, cols, xq_buf + (size_t)s * cols, &sc_loc[s], &sum_loc[s]);
            }
            if (step_real < step_run) {
                memset(xq_buf + (size_t)step_real * cols, 0, (size_t)(step_run - step_real) * cols);
                for (uint32_t s = step_real; s < step_run; ++s) {
                    sc_loc[s]  = 0.0f;
                    sum_loc[s] = 0;
                }
            }
            cur_xq  = xq_buf;
            cur_sc  = sc_loc;
            cur_sum = sum_loc;
        }

        fitq_mat_job_t job;
        job.tiles    = (const uint32_t *)(mat_base + hdr->tiles_off);
        job.x_q      = cur_xq;
        job.n_bands  = n_bands;
        job.n_kt     = n_kt;
        job.nw       = nw;
        job.code_id  = hdr->code_id;
        job.a_stride = cols;
        job.step     = step_run;
        job.splits   = splits;
        job.use_hvx  = use_hvx;
        job.acc_pool = acc_pool;
        if (sess && n_workers > 1u && n_bands * splits > 1u) {
            q4_pool_dispatch(sess, fitq_mat_worker, &job);
        } else {
            fitq_mat_worker(&job, 0u, 1u);
        }

        for (uint32_t s = 0u; s < step_real; ++s) {
            float *ys = y_out + (size_t)(t0 + s) * rows;
            const float sm = cur_sc[s] * hdr->unit_f32;
            const int32_t sa = cur_sum[s];
            for (uint32_t b = 0u; b < n_bands; ++b) {
                int32_t *acc0 = acc_pool + ((size_t)(b * splits) * step_run + s) * 512u;
                for (uint32_t sp = 1u; sp < splits; ++sp) {
                    q4_fitq_acc_add_512(acc0, acc_pool + ((size_t)(b * splits + sp) * step_run + s) * 512u);
                }
                q4_hvx_fitq_epilogue_512_v81(acc0, srow_ddr + b * 512u, sm, sa, hdr->c256, ys + b * 512u);
            }
            if (hdr->rot_out > 1u || out_signs != NULL) {
                q4_fitq_rot_out_inplace(ys, rows, hdr->rot_out, out_signs);
            }
        }
        t0 += step_real;
    }

    free(xrot_heap);
    free(xq_heap);
    free(acc_heap);
    free(outsign_heap);
    free(insign_heap);
    free(srow_heap);
    free(sc_heap);
    return Q4_OK;
}

int q4_fitq_gate_up_forward_f32(struct q4_dsp_session *sess,
                                const uint8_t *gate_base, uint32_t gate_max_bytes,
                                const uint8_t *up_base, uint32_t up_max_bytes,
                                uint32_t inter, uint32_t dim,
                                const int8_t *x_q, const float *x_scale, const int32_t *x_sum,
                                uint32_t nt, int use_ref,
                                q4_fitq_scratch_t *scratch,
                                float *g_out, float *u_out) {
    if (!gate_base || !up_base || nt == 0u || !x_q || !x_scale || !x_sum || !g_out || !u_out) {
        return Q4_ERR_INVALID_ARG;
    }
    q4_fitq_scratch_t *sc_heap = NULL;
    if (!scratch) {
        sc_heap = (q4_fitq_scratch_t *)fitq_alloc128(sizeof(q4_fitq_scratch_t));
        if (!sc_heap) return Q4_ERR_INTERNAL;
        scratch = sc_heap;
    }
    q4_fitq_mat_hdr_t *hg = (q4_fitq_mat_hdr_t *)scratch->hdr0;
    q4_fitq_mat_hdr_t *hu = (q4_fitq_mat_hdr_t *)scratch->hdr1;
    int rc = q4_fitq_read_validate_hdr(gate_base, gate_max_bytes, inter, dim, hg);
    if (rc == Q4_OK) rc = q4_fitq_read_validate_hdr(up_base, up_max_bytes, inter, dim, hu);
    if (rc != Q4_OK) { free(sc_heap); return rc; }
    if (inter != 512u) {
        rc = q4_fitq_mat_forward_f32(sess, gate_base, gate_max_bytes, inter, dim,
                                     NULL, x_q, x_scale, x_sum, nt, use_ref, scratch, g_out);
        if (rc == Q4_OK) {
            rc = q4_fitq_mat_forward_f32(sess, up_base, up_max_bytes, inter, dim,
                                         NULL, x_q, x_scale, x_sum, nt, use_ref, scratch, u_out);
        }
        free(sc_heap);
        return rc;
    }

    uint16_t *gsrow = scratch->srow;
    uint16_t *usrow = scratch->srow + 512u;
    q4_fitq_copy_section_safe(gsrow, gate_base, hg->srow_off, 1024u, gate_max_bytes);
    q4_fitq_copy_section_safe(usrow, up_base,   hu->srow_off, 1024u, up_max_bytes);
    const uint8_t *gos = NULL, *uos = NULL;
    if (hg->flags & Q4_FITQ_FLAG_OUT_SIGNS) {
        q4_fitq_copy_section_safe(scratch->outsign0, gate_base, hg->outsign_off, 64u, gate_max_bytes);
        gos = scratch->outsign0;
    }
    if (hu->flags & Q4_FITQ_FLAG_OUT_SIGNS) {
        q4_fitq_copy_section_safe(scratch->outsign1, up_base, hu->outsign_off, 64u, up_max_bytes);
        uos = scratch->outsign1;
    }

    const uint32_t n_kt = dim >> 4;
    if (n_kt == 0u) { free(sc_heap); return Q4_ERR_INVALID_ARG; }
    const uint32_t n_workers = sess ? q4_session_n_workers(sess) : 1u;
    uint32_t splits = (n_workers >= 8u) ? 4u : ((n_workers >= 2u) ? (n_workers >> 1) : 1u);
    if (splits > n_kt) splits = n_kt;
    const int use_hvx = (!use_ref &&
                         ((((uintptr_t)(gate_base + hg->tiles_off) |
                            (uintptr_t)(up_base + hu->tiles_off)) & 127u) == 0u));

    const int can_gu_k6 = (use_hvx && hg->code_id == FITQ_CODE_T4 && hu->code_id == FITQ_CODE_T4 &&
                           splits <= 4u && nt >= 5u) ? 1 : 0;

    int8_t *xq_pad_heap = NULL;
    int8_t *xq_pad = NULL;
    uint32_t xq_pad_rows = 0u;
    if (can_gu_k6 && (nt == 5u || ((nt % 6u) == 5u))) {
        xq_pad_rows = 6u;
    } else if (use_hvx && (nt & 3u) == 3u) {
        xq_pad_rows = 4u;
    }
    if (xq_pad_rows > 0u) {
        if ((size_t)xq_pad_rows * dim <= sizeof(scratch->xq)) {
            xq_pad = scratch->xq;
        } else {
            xq_pad_heap = (int8_t *)fitq_alloc128((size_t)xq_pad_rows * dim);
            xq_pad = xq_pad_heap;
        }
    }

    for (uint32_t t0 = 0u; t0 < nt; ) {
        const uint32_t rem       = nt - t0;
        /* Arm 27b + Mastery Wave: single-dispatch k6 on FITQ-t4 M=5..6 (2*4*6 == 48 slots fits scratch->acc!). */
        uint32_t step_real, step_run;
        if (can_gu_k6 && rem >= 6u) {
            step_real = 6u;
            step_run  = 6u;
        } else if (can_gu_k6 && rem == 5u && xq_pad != NULL && xq_pad_rows >= 6u) {
            step_real = 5u;
            step_run  = 6u;
        } else if (rem >= 4u) {
            step_real = 4u;
            step_run  = 4u;
        } else if (rem == 3u && xq_pad != NULL && xq_pad_rows >= 4u) {
            step_real = 3u;
            step_run  = 4u;
        } else if (rem >= 2u) {
            step_real = 2u;
            step_run  = 2u;
        } else {
            step_real = 1u;
            step_run  = 1u;
        }
        const int8_t  *cur_xq    = x_q + (size_t)t0 * dim;
        if (step_real < step_run) {
            if (xq_pad != cur_xq) memcpy(xq_pad, cur_xq, (size_t)step_real * dim);
            memset(xq_pad + (size_t)step_real * dim, 0, (size_t)(step_run - step_real) * dim);
            cur_xq = xq_pad;
        }
        fitq_gu_job_t job;
        job.g_tiles  = (const uint32_t *)(gate_base + hg->tiles_off);
        job.u_tiles  = (const uint32_t *)(up_base + hu->tiles_off);
        job.x_q      = cur_xq;
        job.n_kt     = n_kt;
        job.g_nw     = fitq_tile_words((int)hg->code_id);
        job.u_nw     = fitq_tile_words((int)hu->code_id);
        job.g_code   = hg->code_id;
        job.u_code   = hu->code_id;
        job.a_stride = dim;
        job.step     = step_run;
        job.splits   = splits;
        job.use_hvx  = use_hvx;
        job.acc_pool = scratch->acc;
        if (sess && n_workers > 1u) {
            q4_pool_dispatch(sess, fitq_gu_worker, &job);
        } else {
            fitq_gu_worker(&job, 0u, 1u);
        }
        for (uint32_t s = 0u; s < step_real; ++s) {
            int32_t *ga = scratch->acc + (size_t)s * 512u;
            int32_t *ua = scratch->acc + ((size_t)splits * step_run + s) * 512u;
            for (uint32_t sp = 1u; sp < splits; ++sp) {
                q4_fitq_acc_add_512(ga, scratch->acc + ((size_t)sp * step_run + s) * 512u);
                q4_fitq_acc_add_512(ua, scratch->acc + ((size_t)(splits + sp) * step_run + s) * 512u);
            }
            float *gy = g_out + (size_t)(t0 + s) * 512u;
            float *uy = u_out + (size_t)(t0 + s) * 512u;
            q4_hvx_fitq_epilogue_512_v81(ga, gsrow, x_scale[t0 + s] * hg->unit_f32, x_sum[t0 + s], hg->c256, gy);
            q4_hvx_fitq_epilogue_512_v81(ua, usrow, x_scale[t0 + s] * hu->unit_f32, x_sum[t0 + s], hu->c256, uy);
            if (hg->rot_out > 1u || gos) q4_fitq_rot_out_inplace(gy, 512u, hg->rot_out, gos);
            if (hu->rot_out > 1u || uos) q4_fitq_rot_out_inplace(uy, 512u, hu->rot_out, uos);
        }
        t0 += step_real;
    }
    free(xq_pad_heap);
    free(sc_heap);
    return Q4_OK;
}
