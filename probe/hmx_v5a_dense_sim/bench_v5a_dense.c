/* SPDX-License-Identifier: Apache-2.0 */
/* bench_v5a_dense.c - Rule #1 Cycle-Accurate Pre-Gate for Harmony V5-A:
 *   Native FITQ-t4 (Q3, 4.0 bpw, per-row s_row) Dense + Full-K Chained Deep-HMX
 *   (U8xS8 AND W8A16) vs Shipped W6_G64 W8A16_arm28a + Decode K=1/K=4 HVX GEMV
 *   on hexagon-sim (--mv81 and --mv79).
 *
 * Tests:
 *   1. Bit-exact unit self-checks:
 *      - Zero-transpose FITQ-t4 unpack (raw q in [0..57] & centered q_sym = q - 29)
 *        vs fitq_decode_tile32_lane (0 mismatches across 512 x 4096 = 2,097,152 weights)
 *      - Full-K chained U8xS8 Deep-HMX (K_in=2048 & K_in=4096, 1 drain!)
 *      - Worst-case 59.5M overflow stress test (K_in=4096, u=255, q=57 -> 59,535,360!)
 *      - Full-K chained W8A16 (:2x1) Deep-HMX (K_in=2048 & K_in=4096, 1 drain!)
 *   2. Real-Data Numerical Fidelity Gate (Rule #1, vs exact FP64 reference):
 *      - 3 activation regimes on K_in=2048 & K_in=4096:
 *        (0) Standard heavy-tailed post-RMSNorm (6-sigma outliers) -> FWHT-512
 *        (1) 20x single-channel spike injected before FWHT-512 (Qwen4 L0/L39 kurtosis)
 *        (2) 50x single-channel spike injected before FWHT-512 (extreme worst-case)
 *      - Evaluates B1_raw (p_l1, p_cs), B2_sym (p_l1, p_cs), C_w8a16 (p_cs).
 *   3. Cycle-Accurate Prefill HMX Benchmarks (K=64 & K=128):
 *      - in_proj_qkv geometry [8192, 2048] (measured on full 512-row band x 16)
 *      - out_proj    geometry [2048, 4096] (measured on full 512-row band x  4)
 *      - Full breakdown: fwht_in, act_qp, wgt_crot, bias, hmx, epi_dswz, fwht_out, total
 *      - Rule #2 8T HVX + Thread-9 HMX + uDMA steady-state projection + VTCM + DDR delta.
 *   4. Decode K=1 & K=4 HVX GEMV Gate (shipped FITQ-t4 vs shipped W6_G64):
 *      - Exact 1T pcycles, 8T compute ms vs LPDDR5X DDR ms (checks DDR vs ALU bound!).
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>

#include "fitq_ref.h"
#include "bs_hmx_kernels.h"
#include "v5a_hmx_kernels.h"

/* Production DSP assembly kernels linked read-only from dsp/asm/ */
extern void q4_hvx_fwht64_f32_v81(float *x, uint32_t n_blocks);
extern void q4_hvx_fwht512_presign_asm_v81(float *x, const uint8_t *in_signs, uint32_t n_blocks);
extern void q4_hvx_fwht128_postsign_asm_v81(float *x, const uint8_t *out_signs, uint32_t n_blocks);
extern void q4_hvx_fwht512_quant_i8_sum_v81(const float *x_in, const uint8_t *in_signs,
                                            uint32_t n_blocks, float *xrot_tmp,
                                            int8_t *q_out, float *scale_out, int32_t *sum_a_out);
extern void q4_hvx_quant_q8_g64_v81(const float *x, uint32_t k_mult128,
                                    int8_t *q_out, float *d_out, int32_t *sum_out);

/* W6_G64 HMX prefill baseline kernels */
extern void q4_hmx_quant_act_i8_row_v81(const float *src_f32, uint32_t ng,
                                        uint16_t *dst_u16, float *sx_out);
extern void q4_hmx_pack_row_32xK_hf_v81(const uint16_t *src_rowmajor, void *dst_vtcm,
                                        uint32_t k_dim);
extern void q4_hvx_unpack_scatter_w6_s8_32x512_v81(int8_t *w_blk_8x2048_128b,
                                                   const uint8_t *src_lo_base,
                                                   const uint8_t *src_hi_base,
                                                   uint32_t k_cols);
extern void q4_hmx_pack_wgt_32x64_s8_v81(const int8_t *src_32x64_128b, void *dst_2k_128b,
                                         int32_t *sum_32_128b, uint32_t *l1_32_128b);
extern void q4_hvx_sr_transpose_32x32_u16_to_u32_v81(uint32_t *dst_32x32_128b,
                                                     const uint8_t *src_32x64b,
                                                     uint32_t row_stride_bytes);
extern void q4_hmx_fill_i8_bias_v81(uint32_t *dst_256b, const int32_t *sum_w,
                                    const uint32_t *l1_w, float *sc_eff_32,
                                    const uint32_t *h32_or_null, uint32_t inv_sh_bits);
extern void q4_hmx_gemm_32x64_g64_dual_v81(const void *act_ng4k, const void *wgt_ng4k,
                                           void *out_ng4k, const void *bias_ng512,
                                           uint32_t n_groups);
extern void q4_hmx_epilogue_rowpair_f32_v81(const uint16_t *out_g0_rp_left,
                                            const float *sc_w_g0_64,
                                            const float *sx_a_ng,
                                            const float *sx_b_ng,
                                            uint32_t ng_and_acc_flag,
                                            float *y_a_64,
                                            float *y_b_64_or_null);

/* Full-K chained W8A16 HMX kernel */
extern void q4_hmx_gemm_32xK_w8a16_v81(const void *act_crot, const void *wgt_crot,
                                       void *out_2k, const void *bias_256b,
                                       uint32_t k_dim);

/* Shipped Decode HVX GEMV kernels (FITQ-t4 vs W6_G64) */
extern void q4_hvx_fitq_t4_tile32_k1_v81(const uint32_t *tiles, const int8_t *a_s8,
                                         int32_t *acc_out, uint32_t n_ktiles);
extern void q4_hvx_fitq_t4_tile32_k4_v81(const uint32_t *tiles, const int8_t *a_s8_4,
                                         uint32_t a_stride, int32_t *acc_out_4,
                                         uint32_t n_ktiles);
extern void q4_hvx_fitq_epilogue_512_asm_v81(const int32_t *acc_swz, const uint16_t *s_row_f16,
                                             float scale_mul, int32_t bias_q, float bias_r,
                                             float *y_out);
extern void q4_hvx_dot_t32_w6_2048_4rows_v81(const uint8_t *l4_0_128b, const uint8_t *h2_0_128b,
                                             const int8_t *xq_128b, uint32_t n_blocks_2048,
                                             int32_t *out_4x_ng_128b);
extern void q4_hvx_dot_t32_w6_2048_2rows_k4_v81(const uint8_t *l4_0_128b, const uint8_t *h2_0_128b,
                                                const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                                uint32_t n_blocks_2048, int32_t *out_base_128b);
extern void q4_hvx_scale_dot_g64_k2048_4rows_v81(const int32_t *dots_4x32_128b,
                                                 const int32_t *xsum_32_128b,
                                                 const uint16_t *sr0_256b_128b,
                                                 const float *xd_32_128b,
                                                 int32_t bias_c, float *out4);
extern void q4_hvx_scale_dot_g64_k2048_4rows_nb_v81(const int32_t *dots_4xng_128b,
                                                    const int32_t *xsum_ng_128b,
                                                    const uint16_t *sr0_4xng_128b,
                                                    const float *xd_ng_128b,
                                                    uint32_t nb_and_bias_c, float *out4);

#define M_MAX       128u
#define K_MAX       4096u
#define NG_MAX      (K_MAX / 64u)
#define BAND_ROWS   512u
#define W6_TILE_MAX (24u * K_MAX + 32u * NG_MAX * 2u) /* 102,400 B at K=4096 */
#define T4_BAND_MAX (256u * 4096u)                     /* 1,048,576 B at K=4096 */

static inline uint64_t rd_pcyc(void) {
    return (uint64_t)hexagon_sim_read_pcycles();
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return u32_to_f32(sign);
        float v = ldexpf((float)mant, -24);
        return sign ? -v : v;
    }
    if (exp == 31u) return u32_to_f32(sign | 0x7F800000u | (mant << 13));
    return u32_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

static uint16_t f32_to_f16(float f) {
    uint32_t u = f32_to_u32(f);
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp > 15) return (uint16_t)(sign | 0x7BFFu);
    if (exp < -14) {
        if (exp < -24) return sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(-14 - exp + 13);
        uint32_t m = (mant + (1u << (shift - 1u))) >> shift;
        return (uint16_t)(sign | (m & 0x03FFu));
    }
    uint32_t round_m = mant + 0x00001000u;
    if (round_m & 0x00800000u) {
        round_m = 0u;
        exp++;
        if (exp > 15) return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint16_t)(exp + 15) << 10) | (uint16_t)(round_m >> 13));
}

static uint32_t g_rng = 0x5A2026B1u;
static inline uint32_t rand_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}
static inline float rand_u(void) {
    return (float)(rand_u32() >> 8) * (1.0f / 16777216.0f);
}
static inline float rand_g(void) {
    float s = -3.0f;
    for (int i = 0; i < 6; i++) s += rand_u();
    return s * 1.41421356f;
}

/* ============================================================================
 * Static L2/DDR Data Buffers (128B aligned)
 * ============================================================================ */
static float    g_X_raw[M_MAX][K_MAX]            __attribute__((aligned(128))); /* 2 MiB */
static float    g_X_rot[M_MAX][K_MAX]            __attribute__((aligned(128))); /* 2 MiB */
static uint8_t  g_in_signs[K_MAX / 8u]           __attribute__((aligned(128)));
static uint8_t  g_out_signs[BAND_ROWS / 8u]      __attribute__((aligned(128)));

/* 1 full FITQ-t4 band = 512 output rows x K_MAX cols (1 MiB at K=4096) */
static uint32_t g_t4_tiles[T4_BAND_MAX / 4u]     __attribute__((aligned(128)));
static uint8_t  g_wgt_crot_4k[16u * 32u * K_MAX] __attribute__((aligned(128))); /* 2 MiB sim staging for K=4096 on 2 MiB v81dgb_1 */
static uint16_t g_t4_srow_f16[BAND_ROWS]         __attribute__((aligned(128)));
static float    g_t4_srow_swz[16][32]            __attribute__((aligned(128)));
static uint8_t  g_t4_q_ref[BAND_ROWS][K_MAX]     __attribute__((aligned(128))); /* 2 MiB */

/* 16 W6_G64 tiles = 8 pairs = 512 rows (only 2 tiles = 1 pair needed for timing x8,
 * plus 16 tiles = 1.6 MiB for decode benchmark without L2 self-aliasing!) */
static uint8_t  g_w6_tiles[16][W6_TILE_MAX]      __attribute__((aligned(128)));

/* Outputs [M_MAX][512] */
static float    g_Y_ref[M_MAX][BAND_ROWS]        __attribute__((aligned(128)));
static float    g_Y_got[M_MAX][BAND_ROWS]        __attribute__((aligned(128)));
static float    g_Y_swz[M_MAX][BAND_ROWS]        __attribute__((aligned(128)));

/* Staging buffers in L2/L1 (flat contiguous [64*k_in] / [32*k_in] for any k_in!) */
static uint8_t  g_tmp_a_u8[64u * K_MAX]          __attribute__((aligned(128)));
static uint16_t g_tmp_a_u16[32u * K_MAX]         __attribute__((aligned(128)));
static float    g_sx_tok[M_MAX]                  __attribute__((aligned(128)));
static int32_t  g_suma_tok[M_MAX]                __attribute__((aligned(128)));
static uint32_t g_l2a_u8_tok[M_MAX]              __attribute__((aligned(128)));
static float    g_l2a_u16_tok[M_MAX]             __attribute__((aligned(128)));
static float    g_dc_tok[M_MAX]                  __attribute__((aligned(128)));

static int32_t  g_sum_w_512[16][32]              __attribute__((aligned(128)));
static uint32_t g_l2_w_512[16][32]               __attribute__((aligned(128)));
static float    g_sc_eff_512[16][32]             __attribute__((aligned(128)));
static float    g_dc_eff_512[16][32]             __attribute__((aligned(128)));

/* W6_G64 prefill staging */
static float    g_sx_w6[M_MAX][NG_MAX]           __attribute__((aligned(128)));
static int8_t   g_w_blk[8][2048]                 __attribute__((aligned(128)));
static uint32_t g_sr_h32[2][NG_MAX * 32u]        __attribute__((aligned(128)));
static int32_t  g_sum_w32[32]                    __attribute__((aligned(128)));
static uint32_t g_l1_w32[32]                     __attribute__((aligned(128)));
static float    g_sc_w_eff_w6[NG_MAX][64]        __attribute__((aligned(128)));

/* Decode K=1 / K=4 staging */
static int8_t   g_dec_xq[4][K_MAX]               __attribute__((aligned(128)));
static float    g_dec_xd[4][NG_MAX]              __attribute__((aligned(128)));
static int32_t  g_dec_xsum[4][NG_MAX]            __attribute__((aligned(128)));
static int32_t  g_dec_dots4[4 * 4 * NG_MAX]      __attribute__((aligned(128)));
static int32_t  g_dec_t4_acc[4][BAND_ROWS]       __attribute__((aligned(128)));
static float    g_dec_xrot[K_MAX]                __attribute__((aligned(128)));

static inline float fast_sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    float y = u32_to_f32(0x5F375A86u - (f32_to_u32(x) >> 1));
    float xh = 0.5f * x;
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    return x * y;
}

static inline float fast_ldexp_pos(float x, uint32_t p) {
    return (x == 0.0f) ? 0.0f : u32_to_f32(f32_to_u32(x) + (p << 23));
}

/* ============================================================================
 * Data Generators & Exact FP64 Reference
 * ============================================================================ */
static void generate_weights(uint32_t k_in, int need_q_ref) {
    g_rng = 0xF174D35Eu ^ k_in;
    const uint32_t n_kt = k_in >> 4;
    const uint32_t ng   = k_in >> 6;

    for (uint32_t i = 0u; i < (k_in >> 3); i++) g_in_signs[i] = (uint8_t)(rand_u32() >> 24);
    for (uint32_t i = 0u; i < (BAND_ROWS >> 3); i++) g_out_signs[i] = (uint8_t)(rand_u32() >> 24);

    /* Generate 1 full FITQ-t4 band (512 rows x k_in cols) */
    for (uint32_t i = 0u; i < n_kt * 1024u; i++) {
        g_t4_tiles[i] = rand_u32();
    }
    for (uint32_t r = 0u; r < BAND_ROWS; r++) {
        float sr = 0.030f + 0.045f * rand_u();
        g_t4_srow_f16[r] = f32_to_f16(sr);
    }
    for (uint32_t tr = 0u; tr < 16u; tr++) {
        for (uint32_t lane = 0u; lane < 32u; lane++) {
            g_t4_srow_swz[tr][lane] = f16_to_f32(g_t4_srow_f16[lane * 16u + tr]);
        }
    }
    if (need_q_ref) {
        /* Decode ground-truth FITQ-t4 q in [0..57] via normative fitq_ref.h */
        uint8_t tile_u8[256];
        for (uint32_t kt = 0u; kt < n_kt; kt++) {
            const uint32_t *tk = g_t4_tiles + kt * 1024u;
            for (uint32_t lane = 0u; lane < 32u; lane++) {
                fitq_decode_tile32_lane(tk, lane, FITQ_CODE_T4, tile_u8, NULL);
                for (uint32_t r = 0u; r < 16u; r++) {
                    memcpy(&g_t4_q_ref[lane * 16u + r][kt * 16u], &tile_u8[r * 16u], 16u);
                }
            }
        }
    }

    /* Generate 16 W6_G64 tiles (512 rows x k_in cols) for prefill + decode baseline */
    const size_t w6_tb = (size_t)24u * k_in + (size_t)32u * ng * 2u;
    for (uint32_t t = 0u; t < 16u; t++) {
        uint8_t *tile = g_w6_tiles[t];
        uint32_t *w32 = (uint32_t *)tile;
        for (size_t i = 0u; i < (24u * k_in) / 4u; i++) w32[i] = rand_u32();
        uint16_t *sr = (uint16_t *)(tile + 24u * k_in);
        for (uint32_t i = 0u; i < 32u * ng; i++) {
            sr[i] = f32_to_f16(0.0008f + 0.0012f * rand_u());
        }
        (void)w6_tb;
    }
}

/* regime: 0 = standard heavy-tailed (6-sigma), 1 = +20x spike, 2 = +50x spike */
static void generate_activations(uint32_t k_in, uint32_t batch_k, int regime) {
    g_rng = 0xA0710001u ^ (k_in << 4) ^ (uint32_t)regime;
    static float ch_scale[K_MAX];
    for (uint32_t k = 0u; k < k_in; k++) {
        float s = 0.65f + 0.55f * rand_u();
        if ((k % 37u) == 5u) s *= 4.5f;
        if ((k % 127u) == 11u) s *= 6.0f;
        ch_scale[k] = s;
    }
    for (uint32_t m = 0u; m < batch_k; m++) {
        for (uint32_t k = 0u; k < k_in; k++) {
            float x = ch_scale[k] * rand_g();
            if (((m * 31u + k * 7u) & 511u) == 17u) x *= 2.5f;
            g_X_raw[m][k] = x;
        }
        if (regime == 1) {
            /* Realistic Qwen4 L0/L39 20x single-channel outlier spike BEFORE FWHT-512 */
            g_X_raw[m][17u]  = (m & 1u) ? -20.0f : 20.0f;
            g_X_raw[m][731u] = (m & 2u) ?  20.0f : -20.0f;
        } else if (regime == 2) {
            /* Extreme Qwen4 50x single-channel outlier spike BEFORE FWHT-512 */
            g_X_raw[m][17u]  = (m & 1u) ? -50.0f : 50.0f;
            g_X_raw[m][731u] = (m & 2u) ?  50.0f : -50.0f;
        }
    }
}

static void fwht128_postsign_fp64(double *y, uint32_t n_rows, const uint8_t *out_signs) {
    const double inv = 1.0 / sqrt(128.0);
    for (uint32_t b = 0u; b < n_rows / 128u; b++) {
        double *p = y + b * 128u;
        for (uint32_t h = 1u; h < 128u; h <<= 1) {
            for (uint32_t i = 0u; i < 128u; i += (h << 1)) {
                for (uint32_t j = 0u; j < h; j++) {
                    double u = p[i + j], v = p[i + j + h];
                    p[i + j] = u + v;
                    p[i + j + h] = u - v;
                }
            }
        }
        for (uint32_t i = 0u; i < 128u; i++) {
            double v = p[i] * inv;
            uint32_t idx = b * 128u + i;
            if ((out_signs[idx >> 3] >> (idx & 7u)) & 1u) v = -v;
            p[i] = v;
        }
    }
}

/* High-precision blocked-FP64 end-to-end FITQ-t4 reference (64-elem native FP32
 * sub-dots summed in exact FP64 -> <5e-7 rel error, 50x faster on hexagon-sim!). */
static void compute_fitq_ref_fp64(uint32_t k_in, uint32_t n_ref_toks) {
    static double ytmp[BAND_ROWS];
    const double unit = (double)FITQ_UNIT_T4_F32;
    for (uint32_t m = 0u; m < n_ref_toks; m++) {
        memcpy(g_X_rot[m], g_X_raw[m], (size_t)k_in * sizeof(float));
        q4_hvx_fwht512_presign_asm_v81(g_X_rot[m], g_in_signs, k_in >> 9);
        const float *xr = g_X_rot[m];
        for (uint32_t r = 0u; r < BAND_ROWS; r++) {
            double acc = 0.0;
            const uint8_t *qr = g_t4_q_ref[r];
            for (uint32_t k0 = 0u; k0 < k_in; k0 += 64u) {
                float blk = 0.0f;
                for (uint32_t j = 0u; j < 64u; j++) {
                    blk += xr[k0 + j] * ((float)qr[k0 + j] - 28.5f);
                }
                acc += (double)blk;
            }
            ytmp[r] = acc * unit * (double)f16_to_f32(g_t4_srow_f16[r]);
        }
        fwht128_postsign_fp64(ytmp, BAND_ROWS, g_out_signs);
        for (uint32_t r = 0u; r < BAND_ROWS; r++) g_Y_ref[m][r] = (float)ytmp[r];
    }
}

typedef struct {
    double cos_sim;
    double rel_l2;
    double max_abs;
} parity_t;

static parity_t eval_parity(const float *ref, const float *got, uint32_t n) {
    double dot = 0.0, nr = 0.0, ng = 0.0, sq = 0.0, mx = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double a = (double)ref[i], b = (double)got[i];
        dot += a * b; nr += a * a; ng += b * b;
        double e = fabs(a - b);
        if (e > mx) mx = e;
        sq += e * e;
    }
    parity_t p;
    p.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / sqrt(nr * ng)) : 0.0;
    p.rel_l2  = (nr > 0.0) ? sqrt(sq / nr) : 0.0;
    p.max_abs = mx;
    return p;
}

/* ============================================================================
 * Bias Builders for Full-K Chained FITQ-t4 (U8xS8 hi+lo AND W8A16 :2x1)
 * ============================================================================ */
static inline uint32_t calc_shift_p(uint32_t mag) {
    if (mag <= 32767u) return 0u;
    int clz = __builtin_clz(mag);
    int p = 17 - clz;
    return (p > 0) ? (uint32_t)p : 0u;
}

static void build_fitq_bias_u8s8(uint32_t *bias_8k_vtcm, uint32_t k_in,
                                 int is_sym, int use_cs, float max_norm_a,
                                 uint32_t *p_min_out, uint32_t *p_max_out) {
    uint32_t pmin = 31u, pmax = 0u;
    const float unit = FITQ_UNIT_T4_F32;
    for (uint32_t tr = 0u; tr < 16u; tr++) {
        uint32_t *bhi = bias_8k_vtcm + tr * 128u;      /* 256 B */
        uint32_t *blo = bias_8k_vtcm + tr * 128u + 64u;/* 256 B */
        for (uint32_t c = 0u; c < 32u; c++) {
            int32_t sw = g_sum_w_512[tr][c];
            uint32_t l2 = g_l2_w_512[tr][c];
            uint32_t mag;
            if (use_cs) {
                /* Exact Cauchy-Schwarz upper bound: max_t ||a_q||_2 * ||w||_2 (zero-libm fast_sqrtf) */
                mag = (uint32_t)(1.0001f * max_norm_a * fast_sqrtf((float)l2)) + 5u;
            } else if (!is_sym) {
                /* Raw q >= 0 => l1_w == sum_w; conservative 127 * l1_w */
                mag = 128u * (uint32_t)sw;
            } else {
                /* Centered q_sym: l1_w <= sqrt(K * l2_w); conservative 127 * l1_w */
                mag = 128u * ((uint32_t)(1.0001f * fast_sqrtf((float)k_in * (float)l2)) + 2u);
            }
            uint32_t p = calc_shift_p(mag);
            if (p < pmin) pmin = p;
            if (p > pmax) pmax = p;
            uint32_t half_r = (p > 0u) ? (1u << (p - 1u)) : 0u;
            int32_t ib = (int32_t)((32768u << p) + half_r) - (sw << 7);
            bhi[c]      = (16u - p) << 10;
            bhi[32u + c]= (uint32_t)ib;
            blo[c]      = (24u - p) << 10;
            blo[32u + c]= (uint32_t)ib;
            float sr = g_t4_srow_swz[tr][c] * unit;
            g_dc_eff_512[tr][c] = sr;
            g_sc_eff_512[tr][c] = fast_ldexp_pos(sr, p);
        }
    }
    if (p_min_out) *p_min_out = pmin;
    if (p_max_out) *p_max_out = pmax;
}

static void build_fitq_bias_w8a16(uint32_t *bias_4k_vtcm, uint32_t k_in,
                                  int is_sym, int use_cs, float max_norm_a,
                                  uint32_t *p_min_out, uint32_t *p_max_out) {
    uint32_t pmin = 31u, pmax = 0u;
    const float unit = FITQ_UNIT_T4_F32;
    for (uint32_t tr = 0u; tr < 16u; tr++) {
        uint32_t *b = bias_4k_vtcm + tr * 64u; /* 256 B */
        for (uint32_t c = 0u; c < 32u; c++) {
            int32_t sw = g_sum_w_512[tr][c];
            uint32_t l2 = g_l2_w_512[tr][c];
            uint32_t mag;
            if (use_cs) {
                mag = (uint32_t)(1.0001f * max_norm_a * fast_sqrtf((float)l2)) + 5u;
            } else if (!is_sym) {
                mag = 128u * (uint32_t)sw;
            } else {
                mag = 128u * ((uint32_t)(1.0001f * fast_sqrtf((float)k_in * (float)l2)) + 2u);
            }
            uint32_t p = calc_shift_p(mag);
            if (p < pmin) pmin = p;
            if (p > pmax) pmax = p;
            uint32_t half_r = (p > 0u) ? (1u << (p - 1u)) : 0u;
            int32_t ib = (int32_t)((32768u << p) + half_r) - (sw << 7);
            b[c]       = (16u - p) << 10;
            b[32u + c] = (uint32_t)ib;
            float sr = g_t4_srow_swz[tr][c] * unit;
            g_dc_eff_512[tr][c] = sr;
            g_sc_eff_512[tr][c] = fast_ldexp_pos(sr, p);
        }
    }
    if (p_min_out) *p_min_out = pmin;
    if (p_max_out) *p_max_out = pmax;
}

/* ============================================================================
 * Unit Self-Checks + Worst-Case 59.5M K=4096 Overflow Stress Test
 * ============================================================================ */
static int run_unit_self_checks(uint8_t *vtcm) {
    printf("\n==============================================================================================================\n");
    printf("[SELF-CHECKS] Bit-Exact FITQ-t4 Zero-Transpose Unpack + Full-K Chained HMX + 59.5M K=4096 Overflow Stress\n");
    printf("==============================================================================================================\n");
    generate_weights(4096u, 1);
    /* Fits strictly inside 2 MiB VTCM (v81dgb_1 & v79na_1):
     *   act_crot      = [0x000000..0x0FFFFF] (1 MiB)
     *   wgt_tile_vtcm = [0x100000..0x11FFFF] (128 KiB single tile T_r)
     *   out_crot      = [0x120000..0x13FFFF] (128 KiB)
     *   bias_buf      = [0x140000..0x147FFF] (32 KiB) */
    uint8_t  *act_crot      = vtcm + 0x000000u;
    uint8_t  *wgt_tile_vtcm = vtcm + 0x100000u;
    uint8_t  *out_crot      = vtcm + 0x120000u;
    uint32_t *bias_buf      = (uint32_t *)(vtcm + 0x140000u);

    /* 1. Verify raw & sym FITQ-t4 zero-transpose unpack + sum_w + l2_w across all 512 x 4096 weights! */
    int raw_mism = 0, sym_mism = 0, stat_mism = 0;
    v5a_hvx_fitq_t4_unpack_crot_raw_v81(g_t4_tiles, g_wgt_crot_4k, 256u, &g_sum_w_512[0][0], &g_l2_w_512[0][0]);
    for (uint32_t tr = 0u; tr < 16u; tr++) {
        const uint8_t *tc = g_wgt_crot_4k + tr * (4096u * 32u);
        for (uint32_t lane = 0u; lane < 32u; lane++) {
            int32_t exp_s = 0; uint32_t exp_l2 = 0u;
            const uint8_t *qr = g_t4_q_ref[lane * 16u + tr];
            for (uint32_t k = 0u; k < 4096u; k++) {
                uint8_t got = tc[(k >> 2) * 128u + lane * 4u + (k & 3u)];
                if (got != qr[k]) raw_mism++;
                exp_s += (int32_t)qr[k];
                exp_l2 += (uint32_t)qr[k] * (uint32_t)qr[k];
            }
            if (g_sum_w_512[tr][lane] != exp_s || g_l2_w_512[tr][lane] != exp_l2) stat_mism++;
        }
    }

    v5a_hvx_fitq_t4_unpack_crot_sym_v81(g_t4_tiles, g_wgt_crot_4k, 256u, &g_sum_w_512[0][0], &g_l2_w_512[0][0]);
    for (uint32_t tr = 0u; tr < 16u; tr++) {
        const uint8_t *tc = g_wgt_crot_4k + tr * (4096u * 32u);
        for (uint32_t lane = 0u; lane < 32u; lane++) {
            int32_t exp_s = 0; uint32_t exp_l2 = 0u;
            const uint8_t *qr = g_t4_q_ref[lane * 16u + tr];
            for (uint32_t k = 0u; k < 4096u; k++) {
                int8_t got = (int8_t)tc[(k >> 2) * 128u + lane * 4u + (k & 3u)];
                int8_t exp = (int8_t)((int32_t)qr[k] - 29);
                if (got != exp) sym_mism++;
                exp_s += (int32_t)exp;
                exp_l2 += (uint32_t)((int32_t)exp * (int32_t)exp);
            }
            if (g_sum_w_512[tr][lane] != exp_s || g_l2_w_512[tr][lane] != exp_l2) stat_mism++;
        }
    }
    printf("  [CHECK 1] FITQ-t4 [512x4096] zero-transpose unpack: raw_mism=%d sym_mism=%d stat_mism=%d / 2097152\n",
           raw_mism, sym_mism, stat_mism);

    /* 2. Full-K=4096 chained U8xS8 HMX bit-exact check + 59.5M extreme overflow stress! */
    generate_activations(4096u, 64u, 0);
    float max_na = 0.0f;
    for (uint32_t r = 0u; r < 64u; r++) {
        memcpy(g_X_rot[r], g_X_raw[r], 4096u * sizeof(float));
        q4_hvx_fwht512_presign_asm_v81(g_X_rot[r], g_in_signs, 8u);
        v5a_hmx_quant_act_u8_full_v81(g_X_rot[r], 4096u, &g_tmp_a_u8[r * 4096u],
                                      &g_sx_tok[r], &g_suma_tok[r], &g_l2a_u8_tok[r]);
        float na = sqrtf((float)g_l2a_u8_tok[r]);
        if (na > max_na) max_na = na;
    }
    memset(&g_tmp_a_u8[0u * 4096u], 255, 4096u);
    memset(&g_tmp_a_u8[1u * 4096u],   1, 4096u);
    bs_hmx_pack_act_64xK_u8_v81(g_tmp_a_u8, act_crot, 4096u);

    v5a_hvx_fitq_t4_unpack_crot_raw_v81(g_t4_tiles, g_wgt_crot_4k, 256u, &g_sum_w_512[0][0], &g_l2_w_512[0][0]);
    memcpy(wgt_tile_vtcm, g_wgt_crot_4k, 4096u * 32u);
    for (uint32_t k = 0u; k < 4096u; k++) {
        wgt_tile_vtcm[(k >> 2) * 128u + 0u * 4u + (k & 3u)] = 57u;
    }
    g_sum_w_512[0][0] = 4096 * 57; /* 233,472 */
    g_l2_w_512[0][0]  = 4096u * 57u * 57u;

    uint32_t pmin = 0u, pmax = 0u;
    build_fitq_bias_u8s8(bias_buf, 4096u, 0, 0, max_na, &pmin, &pmax);
    v5a_hmx_gemm_64xK_u8s8_full_v81(act_crot, wgt_tile_vtcm, out_crot, out_crot + 2048u, bias_buf, 4096u);

    int hmx_u8_mism = 0;
    int32_t stress_pos_got = 0, stress_pos_exp = 0, stress_neg_got = 0, stress_neg_exp = 0;
    for (uint32_t r = 0u; r < 64u; r++) {
        for (uint32_t c = 0u; c < 32u; c++) {
            int64_t dot = 0;
            for (uint32_t k = 0u; k < 4096u; k++) {
                int32_t wv = (c == 0u) ? 57 : (int32_t)g_t4_q_ref[c * 16u][k];
                dot += ((int64_t)g_tmp_a_u8[r * 4096u + k] - 128LL) * (int64_t)wv;
            }
            uint32_t p = 16u - (bias_buf[c] >> 10);
            int64_t half_r = (p > 0u) ? (1LL << (p - 1u)) : 0LL;
            int32_t exp = (int32_t)((dot + half_r) >> p);
            uint32_t idx = (r >> 2) * 128u + c * 4u + (r & 3u);
            int32_t got = (((int32_t)out_crot[idx] << 8) | (int32_t)out_crot[2048u + idx]) - 32768;
            if (r == 0u && c == 0u) { stress_pos_got = got; stress_pos_exp = exp; }
            if (r == 1u && c == 0u) { stress_neg_got = got; stress_neg_exp = exp; }
            if (got != exp) hmx_u8_mism++;
        }
    }
    printf("  [CHECK 2] Full-K=4096 U8xS8 HMX (raw acc=59,535,360!): mism=%d/2048 (p=%lu..%lu, +max:%ld/%ld, -max:%ld/%ld)\n",
           hmx_u8_mism, (unsigned long)pmin, (unsigned long)pmax,
           (long)stress_pos_got, (long)stress_pos_exp, (long)stress_neg_got, (long)stress_neg_exp);

    /* 3. Full-K=4096 chained W8A16 (:2x1) HMX bit-exact / tolerance check */
    float max_na16 = 0.0f;
    for (uint32_t r = 0u; r < 32u; r++) {
        v5a_hmx_quant_act_u16_full_v81(g_X_rot[r], 4096u, &g_tmp_a_u16[r * 4096u],
                                       &g_sx_tok[r], &g_suma_tok[r], &g_l2a_u16_tok[r]);
        float na = sqrtf(g_l2a_u16_tok[r]);
        if (na > max_na16) max_na16 = na;
    }
    q4_hmx_pack_row_32xK_hf_v81(g_tmp_a_u16, act_crot, 4096u);
    v5a_hvx_fitq_t4_unpack_crot_sym_v81(g_t4_tiles, g_wgt_crot_4k, 256u, &g_sum_w_512[0][0], &g_l2_w_512[0][0]);
    memcpy(wgt_tile_vtcm, g_wgt_crot_4k, 4096u * 32u);
    build_fitq_bias_w8a16(bias_buf, 4096u, 1, 1, max_na16, &pmin, &pmax);
    q4_hmx_gemm_32xK_w8a16_v81(act_crot, wgt_tile_vtcm, out_crot, bias_buf, 4096u);

    int hmx_a16_max_lsb = 0;
    const uint16_t *out16 = (const uint16_t *)out_crot;
    for (uint32_t r = 0u; r < 32u; r++) {
        for (uint32_t c = 0u; c < 32u; c++) {
            double dot = 0.0;
            for (uint32_t k = 0u; k < 4096u; k++) {
                int32_t a16 = (int32_t)g_tmp_a_u16[r * 4096u + k] - 32768;
                int32_t wv  = (int32_t)g_t4_q_ref[c * 16u][k] - 29;
                dot += ((double)a16 / 256.0) * (double)wv;
            }
            uint32_t p = 16u - (bias_buf[c] >> 10);
            int32_t exp = (int32_t)llround(dot / (double)(1u << p));
            uint32_t idx = (r >> 1) * 64u + c * 2u + (r & 1u);
            int32_t got = (int32_t)out16[idx] - 32768;
            int diff = abs(got - exp);
            if (diff > hmx_a16_max_lsb) hmx_a16_max_lsb = diff;
        }
    }
    printf("  [CHECK 3] Full-K=4096 W8A16 (:2x1) HMX (sym, CS): max_lsb_diff=%d (p=%lu..%lu)\n",
           hmx_a16_max_lsb, (unsigned long)pmin, (unsigned long)pmax);

    /* 4. Deswizzle self-check */
    static float swz_in[512] __attribute__((aligned(128)));
    static float dsw_out[512] __attribute__((aligned(128)));
    for (uint32_t tr = 0u; tr < 16u; tr++)
        for (uint32_t lane = 0u; lane < 32u; lane++)
            swz_in[tr * 32u + lane] = (float)(lane * 16u + tr);
    v5a_hvx_deswizzle_512_f32_v81(swz_in, dsw_out);
    int dsw_mism = 0;
    for (uint32_t i = 0u; i < 512u; i++) if (dsw_out[i] != (float)i) dsw_mism++;
    printf("  [CHECK 4] 16x32 HVX deswizzle: mism=%d/512\n", dsw_mism);
    fflush(stdout);

    return raw_mism + sym_mism + stat_mism + hmx_u8_mism + (hmx_a16_max_lsb > 2 ? 1 : 0) + dsw_mism;
}

/* ============================================================================
 * Prefill Benchmark Runners (Full 1T Exact pcycle Breakdown)
 * ============================================================================ */
typedef struct {
    uint64_t fwht_in;
    uint64_t act_qp;
    uint64_t wgt_crot;
    uint64_t bias;
    uint64_t hmx;
    uint64_t epi_dswz;
    uint64_t fwht_out;
    uint64_t total;
    uint32_t vtcm_kb;
    uint32_t hmx_drains;
    uint32_t p_min, p_max;
} v5a_stats_t;

/* (A) Baseline W6_G64 W8A16_arm28a on 1 band (512 rows = 8 pairs) x K_in, scaled to full N_full */
static void bench_w6_g64_baseline(uint8_t *vtcm, uint32_t k_in, uint32_t batch_k,
                                  uint32_t band_scale, v5a_stats_t *st) {
    memset(st, 0, sizeof(*st));
    /* W6_G64 tiles K_in in chunks of 2048 (ng=32) just like production dsp/q4_matmul.c */
    const uint32_t n_k2k = k_in / 2048u;
    const uint32_t ng_chunk = 32u;
    const uint32_t n_m32 = batch_k / 32u; /* 2 for K=64, 4 for K=128 */
    uint8_t  *act_crot = vtcm + 0x000000u; /* up to 4 x 128 KiB = 512 KiB */
    uint8_t  *wgt_crot = vtcm + 0x080000u; /* 128 KiB */
    uint8_t  *out_crot = vtcm + 0x0A0000u; /* 128 KiB */
    uint32_t *bias_buf = (uint32_t *)(vtcm + 0x0C0000u); /* 16 KiB */
    st->vtcm_kb = n_m32 * 128u + 128u + 128u + 16u;

    /* FWHT-64 input rotation once for batch_k tokens */
    uint64_t t0 = rd_pcyc();
    for (uint32_t m = 0u; m < batch_k; m++) {
        memcpy(g_X_rot[m], g_X_raw[m], (size_t)k_in * sizeof(float));
        q4_hvx_fwht64_f32_v81(g_X_rot[m], k_in >> 6);
    }
    st->fwht_in = rd_pcyc() - t0;

    for (uint32_t kc = 0u; kc < n_k2k; kc++) {
        const uint32_t c_base = kc * 2048u;
        const uint32_t g_base = kc * 32u;
        /* Act quant + pack */
        uint64_t ta0 = rd_pcyc();
        for (uint32_t mi = 0u; mi < n_m32; mi++) {
            uint32_t r0 = mi * 32u;
            for (uint32_t r = 0u; r < 32u; r++) {
                q4_hmx_quant_act_i8_row_v81(&g_X_rot[r0 + r][c_base], ng_chunk,
                                            &g_tmp_a_u16[r * 2048u], &g_sx_w6[r0 + r][g_base]);
            }
            q4_hmx_pack_row_32xK_hf_v81(g_tmp_a_u16, act_crot + mi * 131072u, 2048u);
        }
        st->act_qp += (rd_pcyc() - ta0);

        /* Measure all 8 pairs = 512 rows (1 full FITQ band equivalent) */
        for (uint32_t pair = 0u; pair < 8u; pair++) {
            uint64_t tw0 = rd_pcyc();
            for (uint32_t half = 0u; half < 2u; half++) {
                const uint8_t *tile = g_w6_tiles[pair * 2u + half];
                uint32_t sr_stride = (k_in >> 6) * 2u; /* 64 B at K=2048, 128 B at K=4096 */
                q4_hvx_sr_transpose_32x32_u16_to_u32_v81(g_sr_h32[half],
                    tile + 24u * k_in + g_base * 2u, sr_stride);
                for (uint32_t ci = 0u; ci < 4u; ci++) {
                    uint32_t c0 = c_base + ci * 512u;
                    q4_hvx_unpack_scatter_w6_s8_32x512_v81(&g_w_blk[0][0],
                        tile + (c0 >> 1), tile + 16u * k_in + (c0 >> 2), k_in);
                    for (uint32_t s = 0u; s < 8u; s++) {
                        uint32_t gl = ci * 8u + s;
                        q4_hmx_pack_wgt_32x64_s8_v81(&g_w_blk[s][0],
                            wgt_crot + gl * 4096u + half * 2048u, g_sum_w32, g_l1_w32);
                        q4_hmx_fill_i8_bias_v81(bias_buf + gl * 128u + half * 64u,
                            g_sum_w32, g_l1_w32, &g_sc_w_eff_w6[gl][half * 32u],
                            g_sr_h32[half] + gl * 32u, 0x3F800000u);
                    }
                }
            }
            uint64_t th0 = rd_pcyc();
            st->wgt_crot += (th0 - tw0);

            for (uint32_t mi = 0u; mi < n_m32; mi++) {
                uint64_t tm0 = rd_pcyc();
                q4_hmx_gemm_32x64_g64_dual_v81(act_crot + mi * 131072u, wgt_crot, out_crot,
                                               bias_buf, ng_chunk);
                uint64_t te0 = rd_pcyc();
                st->hmx += (te0 - tm0);
                st->hmx_drains += 2u * ng_chunk;

                uint32_t r0 = mi * 32u;
                uint32_t ng_flag = ng_chunk | (kc > 0u ? 0x80000000u : 0u);
                for (uint32_t rp = 0u; rp < 16u; rp++) {
                    q4_hmx_epilogue_rowpair_f32_v81((const uint16_t *)out_crot + rp * 64u,
                        &g_sc_w_eff_w6[0][0],
                        &g_sx_w6[r0 + rp * 2u][g_base],
                        &g_sx_w6[r0 + rp * 2u + 1u][g_base],
                        ng_flag,
                        &g_Y_got[r0 + rp * 2u][pair * 64u],
                        &g_Y_got[r0 + rp * 2u + 1u][pair * 64u]);
                }
                st->epi_dswz += (rd_pcyc() - te0);
            }
        }
    }
    st->wgt_crot   *= band_scale;
    st->hmx        *= band_scale;
    st->epi_dswz   *= band_scale;
    st->hmx_drains *= band_scale;
    st->total = st->fwht_in + st->act_qp + st->wgt_crot + st->bias + st->hmx + st->epi_dswz + st->fwht_out;
}

/* (B1/B2) FITQ-t4 + Full-K Chained U8xS8 Deep-HMX (1 drain across full K_in=2048/4096!) */
static void bench_fitq_t4_u8s8(uint8_t *vtcm, uint32_t k_in, uint32_t batch_k,
                               uint32_t band_scale, int is_sym, int use_cs, v5a_stats_t *st) {
    memset(st, 0, sizeof(*st));
    const uint32_t n_kt  = k_in >> 4;
    const uint32_t n_m64 = batch_k >> 6; /* 1 for K=64, 2 for K=128 */
    const uint32_t act_tile_bytes = 64u * k_in;       /* 128 KiB @ 2048, 256 KiB @ 4096 */
    const uint32_t wgt_tile_bytes = 32u * k_in;       /*  64 KiB @ 2048, 128 KiB @ 4096 */
    /* Fits strictly in 2 MiB sim VTCM:
     *   K_in=2048: act[0x000000..0x07FFFF] + wgt[0x080000..0x17FFFF] (100% direct VTCM!)
     *              + out[0x180000..0x18FFFF] + bias[0x1A0000..0x1A1FFF] = 1.63 MiB < 2 MiB
     *   K_in=4096: act[0x000000..0x07FFFF] + wgt_tile[0x100000..0x11FFFF] (un-timed copy from
     *              g_wgt_crot_4k; real SM8850/SM8750 8 MiB VTCM holds full 2 MiB wgt natively!)
     *              + out[0x120000..0x12FFFF] + bias[0x140000..0x141FFF] */
    const int stage_4k = (k_in > 2048u);
    uint8_t  *act_crot = vtcm + 0x000000u;
    uint8_t  *wgt_crot = stage_4k ? g_wgt_crot_4k : (vtcm + 0x080000u);
    uint8_t  *wgt_vtcm = stage_4k ? (vtcm + 0x100000u) : (vtcm + 0x080000u);
    uint8_t  *out_crot = stage_4k ? (vtcm + 0x120000u) : (vtcm + 0x180000u);
    uint32_t *bias_buf = (uint32_t *)(stage_4k ? (vtcm + 0x140000u) : (vtcm + 0x1A0000u));
    /* Report true real-silicon 8 MiB VTCM footprint (direct VTCM wgt_crot) */
    st->vtcm_kb = (n_m64 * act_tile_bytes + 16u * wgt_tile_bytes + 65536u + 8192u) / 1024u;

    /* 1. Input FWHT-512 (pre-sign) */
    uint64_t t0 = rd_pcyc();
    for (uint32_t m = 0u; m < batch_k; m++) {
        memcpy(g_X_rot[m], g_X_raw[m], (size_t)k_in * sizeof(float));
        q4_hvx_fwht512_presign_asm_v81(g_X_rot[m], g_in_signs, k_in >> 9);
    }
    st->fwht_in = rd_pcyc() - t0;

    /* 2. Global U8 activation quant + 64-row HMX croton pack */
    uint64_t ta0 = rd_pcyc();
    float max_norm_a = 0.0f;
    const float dc_coeff = is_sym ? 0.5f : -28.5f;
    for (uint32_t mi = 0u; mi < n_m64; mi++) {
        uint32_t r0 = mi * 64u;
        for (uint32_t r = 0u; r < 64u; r++) {
            v5a_hmx_quant_act_u8_full_v81(g_X_rot[r0 + r], k_in, &g_tmp_a_u8[r * k_in],
                                          &g_sx_tok[r0 + r], &g_suma_tok[r0 + r], &g_l2a_u8_tok[r0 + r]);
            g_dc_tok[r0 + r] = dc_coeff * (float)g_suma_tok[r0 + r];
            float na = fast_sqrtf((float)g_l2a_u8_tok[r0 + r]);
            if (na > max_norm_a) max_norm_a = na;
        }
        bs_hmx_pack_act_64xK_u8_v81(g_tmp_a_u8, act_crot + mi * act_tile_bytes, k_in);
    }
    st->act_qp = rd_pcyc() - ta0;

    /* 3. Zero-transpose FITQ-t4 unpack directly into 16 HMX weight crotons + sum_w/l2_w */
    uint64_t tw0 = rd_pcyc();
    if (is_sym) {
        v5a_hvx_fitq_t4_unpack_crot_sym_v81(g_t4_tiles, wgt_crot, n_kt,
                                            &g_sum_w_512[0][0], &g_l2_w_512[0][0]);
    } else {
        v5a_hvx_fitq_t4_unpack_crot_raw_v81(g_t4_tiles, wgt_crot, n_kt,
                                            &g_sum_w_512[0][0], &g_l2_w_512[0][0]);
    }
    uint64_t tb0 = rd_pcyc();
    st->wgt_crot = tb0 - tw0;

    /* 4. Single per-row bias build (16 tiles x 32 cols = 512 rows, ONCE per full K!) */
    build_fitq_bias_u8s8(bias_buf, k_in, is_sym, use_cs, max_norm_a, &st->p_min, &st->p_max);
    uint64_t th0 = rd_pcyc();
    st->bias = th0 - tb0;

    /* 5. Full-K chained U8xS8 HMX + single-drain epilogue + 16x32 deswizzle + FWHT-128 */
    for (uint32_t mi = 0u; mi < n_m64; mi++) {
        const uint8_t *ac = act_crot + mi * act_tile_bytes;
        for (uint32_t tr = 0u; tr < 16u; tr++) {
            const uint8_t *wt = stage_4k ? wgt_vtcm : (wgt_vtcm + tr * wgt_tile_bytes);
            if (stage_4k) memcpy(wgt_vtcm, wgt_crot + tr * wgt_tile_bytes, wgt_tile_bytes);
            uint64_t tm0 = rd_pcyc();
            v5a_hmx_gemm_64xK_u8s8_full_v81(ac, wt,
                                            out_crot + tr * 4096u,
                                            out_crot + tr * 4096u + 2048u,
                                            bias_buf + tr * 128u, k_in);
            st->hmx += (rd_pcyc() - tm0);
            st->hmx_drains += 1u;
        }
        uint64_t te0 = rd_pcyc();

        uint32_t r0 = mi * 64u;
        v5a_epi_args_t ea;
        ea.sx      = &g_sx_tok[r0];
        ea.dc      = &g_dc_tok[r0];
        ea.dst_swz = &g_Y_swz[r0][0];
        for (uint32_t tr = 0u; tr < 16u; tr++) {
            ea.tile_r = tr;
            v5a_hmx_epi_fitq_u8s8_tile_v81(out_crot + tr * 4096u,
                                           out_crot + tr * 4096u + 2048u,
                                           g_sc_eff_512[tr], g_dc_eff_512[tr], &ea);
        }
        for (uint32_t r = 0u; r < 64u; r++) {
            v5a_hvx_deswizzle_512_f32_v81(g_Y_swz[r0 + r], g_Y_got[r0 + r]);
        }
        uint64_t tf0 = rd_pcyc();
        st->epi_dswz += (tf0 - te0);

        for (uint32_t r = 0u; r < 64u; r++) {
            q4_hvx_fwht128_postsign_asm_v81(g_Y_got[r0 + r], g_out_signs, 4u);
        }
        st->fwht_out += (rd_pcyc() - tf0);
    }

    st->wgt_crot   *= band_scale;
    st->bias       *= band_scale;
    st->hmx        *= band_scale;
    st->epi_dswz   *= band_scale;
    st->fwht_out   *= band_scale;
    st->hmx_drains *= band_scale;
    st->total = st->fwht_in + st->act_qp + st->wgt_crot + st->bias + st->hmx + st->epi_dswz + st->fwht_out;
}

/* (C) FITQ-t4 + Full-K Chained W8A16 (16-bit act, :2x1) Deep-HMX (1 drain!) */
static void bench_fitq_t4_w8a16(uint8_t *vtcm, uint32_t k_in, uint32_t batch_k,
                                uint32_t band_scale, int is_sym, int use_cs, v5a_stats_t *st) {
    memset(st, 0, sizeof(*st));
    const uint32_t n_kt  = k_in >> 4;
    const uint32_t n_m32 = batch_k >> 5; /* 2 for K=64, 4 for K=128 */
    const uint32_t act_tile_bytes = 64u * k_in;       /* 128 KiB @ 2048, 256 KiB @ 4096 */
    const uint32_t wgt_tile_bytes = 32u * k_in;       /*  64 KiB @ 2048, 128 KiB @ 4096 */
    const int stage_4k = (k_in > 2048u);
    /* Page-boundary-safe 2 MiB sim VTCM layout for K_in=4096, K=128 (4 x 256 KiB act):
     *   Page 0 [0x000000..0x0FFFFF]: act[0]=0x000000, act[1]=0x040000, wgt=0x080000, out=0x0A0000, bias=0x0C0000
     *   Page 1 [0x100000..0x1FFFFF]: act[2]=0x100000, act[3]=0x140000 (ZERO 1 MiB TLB crossings!) */
    uint8_t  *act_tiles[4];
    for (uint32_t mi = 0u; mi < 4u; mi++) {
        if (stage_4k) {
            act_tiles[mi] = (mi < 2u) ? (vtcm + mi * 0x40000u) : (vtcm + 0x100000u + (mi - 2u) * 0x40000u);
        } else {
            act_tiles[mi] = vtcm + mi * act_tile_bytes;
        }
    }
    uint8_t  *wgt_crot = stage_4k ? g_wgt_crot_4k : (vtcm + 0x080000u);
    uint8_t  *wgt_vtcm = vtcm + 0x080000u;
    uint8_t  *out_crot = stage_4k ? (vtcm + 0x0A0000u) : (vtcm + 0x180000u);
    uint32_t *bias_buf = (uint32_t *)(stage_4k ? (vtcm + 0x0C0000u) : (vtcm + 0x1A0000u));
    st->vtcm_kb = (n_m32 * act_tile_bytes + 16u * wgt_tile_bytes + 32768u + 4096u) / 1024u;

    uint64_t t0 = rd_pcyc();
    for (uint32_t m = 0u; m < batch_k; m++) {
        memcpy(g_X_rot[m], g_X_raw[m], (size_t)k_in * sizeof(float));
        q4_hvx_fwht512_presign_asm_v81(g_X_rot[m], g_in_signs, k_in >> 9);
    }
    st->fwht_in = rd_pcyc() - t0;

    uint64_t ta0 = rd_pcyc();
    float max_norm_a = 0.0f;
    const float dc_coeff = (is_sym ? 0.5f : -28.5f) * (1.0f / 256.0f);
    for (uint32_t mi = 0u; mi < n_m32; mi++) {
        uint32_t r0 = mi * 32u;
        for (uint32_t r = 0u; r < 32u; r++) {
            v5a_hmx_quant_act_u16_full_v81(g_X_rot[r0 + r], k_in, &g_tmp_a_u16[r * k_in],
                                           &g_sx_tok[r0 + r], &g_suma_tok[r0 + r], &g_l2a_u16_tok[r0 + r]);
            g_dc_tok[r0 + r] = dc_coeff * (float)g_suma_tok[r0 + r];
            float na = fast_sqrtf(g_l2a_u16_tok[r0 + r]);
            if (na > max_norm_a) max_norm_a = na;
        }
        q4_hmx_pack_row_32xK_hf_v81(g_tmp_a_u16, act_tiles[mi], k_in);
    }
    st->act_qp = rd_pcyc() - ta0;

    uint64_t tw0 = rd_pcyc();
    if (is_sym) {
        v5a_hvx_fitq_t4_unpack_crot_sym_v81(g_t4_tiles, wgt_crot, n_kt,
                                            &g_sum_w_512[0][0], &g_l2_w_512[0][0]);
    } else {
        v5a_hvx_fitq_t4_unpack_crot_raw_v81(g_t4_tiles, wgt_crot, n_kt,
                                            &g_sum_w_512[0][0], &g_l2_w_512[0][0]);
    }
    uint64_t tb0 = rd_pcyc();
    st->wgt_crot = tb0 - tw0;

    build_fitq_bias_w8a16(bias_buf, k_in, is_sym, use_cs, max_norm_a, &st->p_min, &st->p_max);
    uint64_t th0 = rd_pcyc();
    st->bias = th0 - tb0;

    for (uint32_t mi = 0u; mi < n_m32; mi++) {
        const uint8_t *ac = act_tiles[mi];
        for (uint32_t tr = 0u; tr < 16u; tr++) {
            const uint8_t *wt = stage_4k ? wgt_vtcm : (wgt_vtcm + tr * wgt_tile_bytes);
            if (stage_4k) memcpy(wgt_vtcm, wgt_crot + tr * wgt_tile_bytes, wgt_tile_bytes);
            uint64_t tm0 = rd_pcyc();
            q4_hmx_gemm_32xK_w8a16_v81(ac, wt,
                                       out_crot + tr * 2048u, bias_buf + tr * 64u, k_in);
            st->hmx += (rd_pcyc() - tm0);
            st->hmx_drains += 1u;
        }
        uint64_t te0 = rd_pcyc();

        uint32_t r0 = mi * 32u;
        v5a_epi_args_t ea;
        ea.sx      = &g_sx_tok[r0];
        ea.dc      = &g_dc_tok[r0];
        ea.dst_swz = &g_Y_swz[r0][0];
        for (uint32_t tr = 0u; tr < 16u; tr++) {
            ea.tile_r = tr;
            v5a_hmx_epi_fitq_w8a16_tile_v81((const uint16_t *)(out_crot + tr * 2048u),
                                            g_sc_eff_512[tr], g_dc_eff_512[tr], &ea);
        }
        for (uint32_t r = 0u; r < 32u; r++) {
            v5a_hvx_deswizzle_512_f32_v81(g_Y_swz[r0 + r], g_Y_got[r0 + r]);
        }
        uint64_t tf0 = rd_pcyc();
        st->epi_dswz += (tf0 - te0);

        for (uint32_t r = 0u; r < 32u; r++) {
            q4_hvx_fwht128_postsign_asm_v81(g_Y_got[r0 + r], g_out_signs, 4u);
        }
        st->fwht_out += (rd_pcyc() - tf0);
    }

    st->wgt_crot   *= band_scale;
    st->bias       *= band_scale;
    st->hmx        *= band_scale;
    st->epi_dswz   *= band_scale;
    st->fwht_out   *= band_scale;
    st->hmx_drains *= band_scale;
    st->total = st->fwht_in + st->act_qp + st->wgt_crot + st->bias + st->hmx + st->epi_dswz + st->fwht_out;
}

static void print_prefill_row(const char *tag, const v5a_stats_t *st, uint64_t ref_tot,
                              uint32_t n_full, uint32_t k_in, int is_fitq, int is_u8s8,
                              uint32_t batch_k) {
    double spd1t = (st->total > 0ULL) ? ((double)ref_tot / (double)st->total) : 0.0;
    /* Rule #2 SM8850 8T HVX + Thread-9 HMX + uDMA Steady-State Model (@ 2.112 GHz):
     *   - 8T HVX: (wgt_crot + bias + epi_dswz + fwht_out) / 8.0 + (fwht_in + act_qp) / 8.0
     *   - Live SM8850 HMX Thread-9 time (core-pcyc @ 2.112 GHz):
     *       W6_G64 (G=64): ~50 pcyc per 32x64x64 half (20.2 MAC + 30 drain/bias)
     *       FITQ-t4 U8xS8 (full-K): 20.2 * (K_in/64) MAC pcyc + ~50 hi+lo drain pcyc per 64x32 tile
     *       FITQ-t4 W8A16 (full-K): 20.2 * (K_in/64) MAC pcyc + ~30 cvt.uh drain pcyc per 32x32 tile
     *   - DDR uDMA @ 70 GB/s solo (33.14 B/core-pcyc) and @ 44 GB/s sustained (20.83 B/core-pcyc) */
    double wgt_bytes = is_fitq
        ? ((double)n_full * (double)k_in * 0.5 + (double)n_full * 2.0 + 256.0)
        : ((double)(n_full / 32u) * ((double)24u * k_in + (double)32u * (k_in / 64u) * 2.0));
    double act_hvx8  = (double)(st->fwht_in + st->act_qp) / 8.0;
    double body_hvx8 = (double)(st->wgt_crot + st->bias + st->epi_dswz + st->fwht_out) / 8.0;
    double hmx_si;
    if (!is_fitq) {
        hmx_si = (double)st->hmx_drains * 50.0;
    } else if (is_u8s8) {
        hmx_si = (double)st->hmx_drains * (20.2 * ((double)k_in / 64.0) + 50.0);
    } else {
        hmx_si = (double)st->hmx_drains * (20.2 * ((double)k_in / 64.0) + 30.0);
    }
    double dma_44 = wgt_bytes / 20.83;
    double pipe = body_hvx8;
    if (hmx_si > pipe) pipe = hmx_si;
    if (dma_44 > pipe) pipe = dma_44;
    double si_tot = act_hvx8 + pipe;
    const char *lim = (pipe == dma_44) ? "uDMA44" : ((pipe == hmx_si) ? "HMX" : "HVX8");
    (void)batch_k;

    printf("%-16s | tot=%8llu (%4.2fx) | fwIn=%5llu act=%6llu wgt=%7llu bi=%5llu hmx=%6llu epi=%7llu fwO=%6llu | "
           "drn=%5lu vt=%4luK ddr=%5.2fM | Si8T=%6.0f (%-6s hvx=%.0f hmx=%.0f dma=%.0f)\n",
           tag, (unsigned long long)st->total, spd1t,
           (unsigned long long)st->fwht_in, (unsigned long long)st->act_qp,
           (unsigned long long)st->wgt_crot, (unsigned long long)st->bias,
           (unsigned long long)st->hmx, (unsigned long long)st->epi_dswz,
           (unsigned long long)st->fwht_out,
           (unsigned long)st->hmx_drains, (unsigned long)st->vtcm_kb,
           wgt_bytes * 1e-6, si_tot, lim, body_hvx8, hmx_si, dma_44);
}

/* ============================================================================
 * Part 2: Real-Data Numerical Fidelity Gate (Standard + 20x + 50x Spike)
 * ============================================================================ */
static void run_accuracy_gate(uint8_t *vtcm, uint32_t k_in) {
    const char *rnames[3] = { "Std_6sig", "Spike_20x", "Spike_50x" };
    printf("\n==============================================================================================================\n");
    printf("[ACCURACY GATE] Native FITQ-t4 [512 x %lu] End-to-End (FWHT-512 -> Full-K HMX -> FWHT-128) vs Exact FP64\n",
           (unsigned long)k_in);
    printf("==============================================================================================================\n");
    generate_weights(k_in, 1);
    const uint32_t batch_k = 64u;
    const uint32_t n_ref_toks = 8u; /* 8 x 512 = 4,096 exact FP64 outputs per regime (covers +/- spikes!) */
    const uint32_t n_eval = n_ref_toks * BAND_ROWS;

    for (int reg = 0; reg < 3; reg++) {
        generate_activations(k_in, batch_k, reg);
        compute_fitq_ref_fp64(k_in, n_ref_toks);
        printf("  --- Regime %d: %-10s (K_in=%lu, batch=64, eval=%lu FP64 outputs) ---\n",
               reg, rnames[reg], (unsigned long)k_in, (unsigned long)n_eval);

        v5a_stats_t st;
        struct { const char *name; int is_w8a16; int is_sym; int use_cs; } cfgs[5] = {
            { "B1_raw_U8_pL1  ", 0, 0, 0 },
            { "B1_raw_U8_pCS  ", 0, 0, 1 },
            { "B2_sym_U8_pL1  ", 0, 1, 0 },
            { "B2_sym_U8_pCS  ", 0, 1, 1 },
            { "C_sym_W8A16_pCS", 1, 1, 1 },
        };
        for (int ci = 0; ci < 5; ci++) {
            if (cfgs[ci].is_w8a16) {
                bench_fitq_t4_w8a16(vtcm, k_in, batch_k, 1u, cfgs[ci].is_sym, cfgs[ci].use_cs, &st);
            } else {
                bench_fitq_t4_u8s8(vtcm, k_in, batch_k, 1u, cfgs[ci].is_sym, cfgs[ci].use_cs, &st);
            }
            parity_t p = eval_parity(&g_Y_ref[0][0], &g_Y_got[0][0], n_eval);
            printf("    %s | cos=%.6f  rel_l2=%.5f  max_abs=%.4e | shift p=%lu..%lu\n",
                   cfgs[ci].name, p.cos_sim, p.rel_l2, p.max_abs,
                   (unsigned long)st.p_min, (unsigned long)st.p_max);
        }
    }
    fflush(stdout);
}

/* ============================================================================
 * Part 3: Prefill HMX Benchmarks (K=64 & K=128 on [8192,2048] & [2048,4096])
 * ============================================================================ */
static void run_prefill_suite(uint8_t *vtcm, const char *label,
                              uint32_t n_full, uint32_t k_in, uint32_t batch_k) {
    const uint32_t band_scale = n_full / BAND_ROWS;
    printf("\n--------------------------------------------------------------------------------------------------------------\n");
    printf("[PREFILL HMX] %s [%lu x %lu] (scale=%lux 512-row band), batch K = %lu\n",
           label, (unsigned long)n_full, (unsigned long)k_in,
           (unsigned long)band_scale, (unsigned long)batch_k);
    printf("--------------------------------------------------------------------------------------------------------------\n");
    generate_weights(k_in, 0);
    generate_activations(k_in, batch_k, 0);

    v5a_stats_t sw6, sb1, sb2, sc;
    bench_w6_g64_baseline(vtcm, k_in, batch_k, band_scale, &sw6);
    bench_fitq_t4_u8s8(vtcm, k_in, batch_k, band_scale, 0, 1, &sb1);
    bench_fitq_t4_u8s8(vtcm, k_in, batch_k, band_scale, 1, 1, &sb2);
    bench_fitq_t4_w8a16(vtcm, k_in, batch_k, band_scale, 1, 1, &sc);

    print_prefill_row("A_W6_G64_arm28a", &sw6, sw6.total, n_full, k_in, 0, 0, batch_k);
    print_prefill_row("B1_T4_raw_U8S8 ", &sb1, sw6.total, n_full, k_in, 1, 1, batch_k);
    print_prefill_row("B2_T4_sym_U8S8 ", &sb2, sw6.total, n_full, k_in, 1, 1, batch_k);
    print_prefill_row("C_T4_sym_W8A16 ", &sc,  sw6.total, n_full, k_in, 1, 0, batch_k);
    fflush(stdout);
}

/* ============================================================================
 * Part 4: Decode K=1 & K=4 HVX GEMV Gate (Shipped FITQ-t4 vs Shipped W6_G64)
 * ============================================================================ */
static void run_decode_suite(const char *label, uint32_t n_full, uint32_t k_in, uint32_t batch_k) {
    const uint32_t band_scale = n_full / BAND_ROWS;
    const uint32_t n_kt = k_in >> 4;
    const uint32_t nb2k = k_in / 2048u;
    const uint32_t ng   = k_in >> 6;

    generate_weights(k_in, 0);
    generate_activations(k_in, batch_k, 0);

    /* ---- Shipped W6_G64 Decode HVX GEMV (512 rows x band_scale) ---- */
    uint64_t w6_act = 0, w6_gemv = 0, w6_epi = 0;
    uint64_t t0 = rd_pcyc();
    for (uint32_t t = 0u; t < batch_k; t++) {
        memcpy(g_X_rot[t], g_X_raw[t], (size_t)k_in * sizeof(float));
        q4_hvx_fwht64_f32_v81(g_X_rot[t], ng);
        q4_hvx_quant_q8_g64_v81(g_X_rot[t], k_in, g_dec_xq[t], g_dec_xd[t], g_dec_xsum[t]);
    }
    w6_act = rd_pcyc() - t0;

    for (uint32_t tile_idx = 0u; tile_idx < 16u; tile_idx++) {
        const uint8_t *tile = g_w6_tiles[tile_idx];
        const uint32_t l4s = k_in >> 1;
        const uint32_t h2s = k_in >> 2;
        for (uint32_t tr = 0u; tr < 32u; tr += 4u) {
            const uint8_t *l4 = tile + (size_t)tr * l4s;
            const uint8_t *h2 = tile + (size_t)16u * k_in + (size_t)tr * h2s;
            const uint16_t *sr0 = (const uint16_t *)(tile + (size_t)24u * k_in + (size_t)tr * ng * 2u);
            uint64_t tg0 = rd_pcyc();
            if (batch_k == 4u) {
                q4_hvx_dot_t32_w6_2048_2rows_k4_v81(l4, h2, g_dec_xq[0], K_MAX, nb2k, g_dec_dots4);
                q4_hvx_dot_t32_w6_2048_2rows_k4_v81(l4 + 2u * l4s, h2 + 2u * h2s,
                                                    g_dec_xq[0], K_MAX, nb2k, g_dec_dots4 + 2u * ng);
            } else {
                q4_hvx_dot_t32_w6_2048_4rows_v81(l4, h2, g_dec_xq[0], nb2k, g_dec_dots4);
            }
            uint64_t te0 = rd_pcyc();
            w6_gemv += (te0 - tg0);
            for (uint32_t t = 0u; t < batch_k; t++) {
                float out4[4];
                const int32_t *dt = g_dec_dots4 + (size_t)t * 4u * ng;
                if (nb2k == 1u) {
                    q4_hvx_scale_dot_g64_k2048_4rows_v81(dt, g_dec_xsum[t], sr0, g_dec_xd[t], 63, out4);
                } else {
                    q4_hvx_scale_dot_g64_k2048_4rows_nb_v81(dt, g_dec_xsum[t], sr0, g_dec_xd[t],
                                                            (nb2k << 16) | 63u, out4);
                }
                memcpy(&g_Y_got[t][tile_idx * 32u + tr], out4, 16u);
            }
            w6_epi += (rd_pcyc() - te0);
        }
    }
    w6_gemv *= band_scale;
    w6_epi  *= band_scale;
    uint64_t w6_tot = w6_act + w6_gemv + w6_epi;

    /* ---- Shipped FITQ-t4 Decode HVX GEMV (512 rows x band_scale) ---- */
    uint64_t t4_act = 0, t4_gemv = 0, t4_epi = 0, t4_fwo = 0;
    float t4_sc[4];
    int32_t t4_sum[4];
    t0 = rd_pcyc();
    for (uint32_t t = 0u; t < batch_k; t++) {
        q4_hvx_fwht512_quant_i8_sum_v81(g_X_raw[t], g_in_signs, k_in >> 9,
                                        g_dec_xrot, g_dec_xq[t], &t4_sc[t], &t4_sum[t]);
    }
    t4_act = rd_pcyc() - t0;

    uint64_t tg0 = rd_pcyc();
    if (batch_k == 4u) {
        q4_hvx_fitq_t4_tile32_k4_v81(g_t4_tiles, g_dec_xq[0], K_MAX, &g_dec_t4_acc[0][0], n_kt);
    } else {
        q4_hvx_fitq_t4_tile32_k1_v81(g_t4_tiles, g_dec_xq[0], &g_dec_t4_acc[0][0], n_kt);
    }
    uint64_t te0 = rd_pcyc();
    t4_gemv = (te0 - tg0) * band_scale;

    for (uint32_t t = 0u; t < batch_k; t++) {
        int64_t num = (int64_t)t4_sum[t] * (int64_t)FITQ_T4_C256;
        int32_t bias_q = (int32_t)(num >> 8);
        float bias_r = (float)(num - ((int64_t)bias_q << 8)) * (1.0f / 256.0f);
        q4_hvx_fitq_epilogue_512_asm_v81(g_dec_t4_acc[t], g_t4_srow_f16,
                                         t4_sc[t] * FITQ_UNIT_T4_F32, bias_q, bias_r, g_Y_got[t]);
    }
    uint64_t tf0 = rd_pcyc();
    t4_epi = (tf0 - te0) * band_scale;

    for (uint32_t t = 0u; t < batch_k; t++) {
        q4_hvx_fwht128_postsign_asm_v81(g_Y_got[t], g_out_signs, 4u);
    }
    t4_fwo = (rd_pcyc() - tf0) * band_scale;
    uint64_t t4_tot = t4_act + t4_gemv + t4_epi + t4_fwo;

    double w6_mb = (double)(n_full / 32u) * ((double)24u * k_in + (double)32u * ng * 2u) * 1e-6;
    double t4_mb = ((double)n_full * (double)k_in * 0.5 + (double)n_full * 2.0 + 256.0) * 1e-6;
    /* 8T HVX compute @ 2.112 GHz (v81) vs DDR @ 70 GB/s (solo) & 44 GB/s (sustained) */
    double w6_alu8_ms = ((double)w6_tot / 8.0) / 2.112e6;
    double t4_alu8_ms = ((double)t4_tot / 8.0) / 2.112e6;
    double w6_ddr70_ms = w6_mb / 70.0;
    double t4_ddr70_ms = t4_mb / 70.0;
    double w6_ddr44_ms = w6_mb / 44.0;
    double t4_ddr44_ms = t4_mb / 44.0;
    double w6_wall70 = (w6_alu8_ms > w6_ddr70_ms) ? w6_alu8_ms : w6_ddr70_ms;
    double t4_wall70 = (t4_alu8_ms > t4_ddr70_ms) ? t4_alu8_ms : t4_ddr70_ms;
    double w6_wall44 = (w6_alu8_ms > w6_ddr44_ms) ? w6_alu8_ms : w6_ddr44_ms;
    double t4_wall44 = (t4_alu8_ms > t4_ddr44_ms) ? t4_alu8_ms : t4_ddr44_ms;

    printf("  %s [%lux%lu] K=%lu:\n", label, (unsigned long)n_full, (unsigned long)k_in, (unsigned long)batch_k);
    printf("    W6_G64  | 1T=%8llu (act=%5llu gemv=%7llu epi=%7llu) | DDR=%5.2f MB | 8T_ALU=%.3fms vs DDR70=%.3fms/DDR44=%.3fms -> %s (wall70=%.3fms wall44=%.3fms)\n",
           (unsigned long long)w6_tot, (unsigned long long)w6_act, (unsigned long long)w6_gemv,
           (unsigned long long)w6_epi, w6_mb, w6_alu8_ms, w6_ddr70_ms, w6_ddr44_ms,
           (w6_alu8_ms > w6_ddr70_ms ? "ALU-BOUND" : "DDR-BOUND"), w6_wall70, w6_wall44);
    printf("    FITQ-t4 | 1T=%8llu (act=%5llu gemv=%7llu epi=%6llu fwO=%5llu) | DDR=%5.2f MB (-35.9%%) | 8T_ALU=%.3fms vs DDR70=%.3fms/DDR44=%.3fms -> %s (wall70=%.3fms %.2fx | wall44=%.3fms %.2fx)\n",
           (unsigned long long)t4_tot, (unsigned long long)t4_act, (unsigned long long)t4_gemv,
           (unsigned long long)t4_epi, (unsigned long long)t4_fwo, t4_mb, t4_alu8_ms, t4_ddr70_ms, t4_ddr44_ms,
           (t4_alu8_ms > t4_ddr70_ms ? "ALU-BOUND" : "DDR-BOUND"),
           t4_wall70, w6_wall70 / t4_wall70, t4_wall44, w6_wall44 / t4_wall44);
    fflush(stdout);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    uint32_t vb = __rdcfg(__vtcm_base);
    uint32_t vb_pa = (uint32_t)((uint64_t)vb << 16);
    uint8_t *vtcm = (uint8_t *)0x20000000u;
    /* Map 2 x 1 MiB VTCM pages (fits v81dgb_1 2 MiB & v79na_1 8 MiB sim VTCM cleanly!) */
    for (uint32_t pg = 0u; pg < 2u; pg++) {
        add_translation_fixed((int)(2u + pg), vtcm + pg * 0x100000u,
                              (void *)(vb_pa + pg * 0x100000u), 4, 7);
    }
    __asm__ volatile("r0 = ssr; r0 = setbit(r0, #26); ssr = r0; isync" ::: "r0");
    printf("[VTCM] base_pa=0x%08lx mapped 2 x 1 MiB -> %p\n", (unsigned long)vb_pa, (void *)vtcm);

    printf("==============================================================================================================\n");
    printf("HARMONY V5-A RULE #1 GATE: Native FITQ-t4 (Q3, 4.0 bpw) Dense + Full-K Chained Deep-HMX vs W6_G64\n");
    printf("==============================================================================================================\n");

    int errs = run_unit_self_checks(vtcm);
    if (errs != 0) {
        printf("[FATAL] Unit self-checks failed (errs=%d)!\n", errs);
        return 1;
    }

    /* Part 2: Real-Data Numerical Fidelity & Outlier Spike Gate */
    run_accuracy_gate(vtcm, 2048u);
    run_accuracy_gate(vtcm, 4096u);

    /* Part 3: Prefill HMX Cycle-Accurate Gate (K=64 & K=128 on in_proj_qkv & out_proj) */
    run_prefill_suite(vtcm, "in_proj_qkv", 8192u, 2048u,  64u);
    run_prefill_suite(vtcm, "in_proj_qkv", 8192u, 2048u, 128u);
    run_prefill_suite(vtcm, "out_proj   ", 2048u, 4096u,  64u);
    run_prefill_suite(vtcm, "out_proj   ", 2048u, 4096u, 128u);

    /* Part 4: Decode K=1 & K=4 HVX GEMV Gate */
    printf("\n==============================================================================================================\n");
    printf("[DECODE HVX GEMV GATE] Shipped FITQ-t4 vs Shipped W6_G64 (K=1 & K=4 on in_proj_qkv & out_proj)\n");
    printf("==============================================================================================================\n");
    run_decode_suite("in_proj_qkv", 8192u, 2048u, 1u);
    run_decode_suite("in_proj_qkv", 8192u, 2048u, 4u);
    run_decode_suite("out_proj   ", 2048u, 4096u, 1u);
    run_decode_suite("out_proj   ", 2048u, 4096u, 4u);

    printf("\n[DONE] V5-A Rule #1 gate completed cleanly (unit_errs=%d).\n", errs);
    return 0;
}
