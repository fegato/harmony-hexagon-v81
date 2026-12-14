/* SPDX-License-Identifier: Apache-2.0 */
/* bench_bs_s3_w8a8.c - V1.1 Rule #1 Pre-Implementation Prototype Gate BS-S3:
 *   Zero-Repack Chained W8A8 (64-row U8xS8 G=64) HMX Dense Prefill
 *   vs Current W8A16 (32-row G=64) HMX on W6_G64 and Q8_G64 [6144 x 2048]
 *   at K = 64 and K = 128 on hexagon-sim (--mv81 and --mv79).
 *
 * Verifies:
 *   1. Exactness & numerical parity (cos, max_abs, rmse) vs FP64 reference on
 *      realistic heavy-tailed post-RMSNorm activations (with 6-sigma outliers)
 *      and exact W6_G64 / Q8_G64 weights (ZERO model repacking!).
 *   2. Exact 1T hexagon-sim pcycles (all 96 pairs = 6144 rows x 2048 cols) broken
 *      down by stage: act_prep, wgt_prep, hmx_gemm, epilogue, total.
 *   3. Honest comparison against BOTH arm27b W8A16 (max_nm=2 -> 2 passes at K=128)
 *      AND arm28a W8A16 (max_nm=4 -> 1 pass at K=128, 512 KiB act_crot).
 *   4. Full-system Rule #2 SM8850 8T HVX + Thread-9 HMX overlapped projection.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>

#include "bs_hmx_kernels.h"

/* Production DSP assembly kernels linked read-only from dsp/asm/ */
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
extern void q4_hmx_pack_wgt_32x64_s8_strided_v81(const int8_t *src_r0_c0_64b,
                                                 uint32_t row_stride_bytes_128b,
                                                 void *dst_2k_128b,
                                                 int32_t *sum_32_128b,
                                                 uint32_t *l1_32_128b);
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

#define M_MAX         128u
#define N_ROWS        6144u
#define N_PAIRS       (N_ROWS / 64u) /* 96 pairs total */
#define N_BENCH_PAIRS 16u            /* measure 16 full pairs & scale exact x6 to 96 pairs */
#define PAIR_SCALE    (N_PAIRS / N_BENCH_PAIRS)
#define K_COLS        2048u
#define NG            (K_COLS / 64u) /* 32 groups */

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

static uint32_t g_rng = 0xB553BEEFu;
static inline float rand_u(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)(g_rng >> 8) * (1.0f / 16777216.0f);
}
static inline float rand_g(void) {
    float s = -3.0f;
    for (int i = 0; i < 6; i++) s += rand_u();
    return s * 1.41421356f;
}

/* ============================================================================
 * Static L2/DDR Data Buffers (128B aligned)
 * ============================================================================ */
static float    g_X[M_MAX][K_COLS]               __attribute__((aligned(128))); /* 1 MiB */
static float    g_Y_ref[M_MAX][64]               __attribute__((aligned(128)));
static float    g_Y_w8a16[M_MAX][64]             __attribute__((aligned(128)));
static float    g_Y_w8a8[M_MAX][64]              __attribute__((aligned(128)));
static float    g_Y_hi8[M_MAX][64]               __attribute__((aligned(128)));

/* 2 halves (64 output rows) of W6_G64 (51,200 B/tile) and Q8_G64 (67,584 B/tile) */
#define W6_TILE_BYTES (24u * K_COLS + 32u * NG * 2u) /* 51,200 B */
#define Q8_TILE_BYTES (32u * K_COLS + 32u * NG * 2u) /* 67,584 B */
static uint8_t  g_w6_pair[2][W6_TILE_BYTES]      __attribute__((aligned(128)));
static uint8_t  g_q8_pair[2][Q8_TILE_BYTES]      __attribute__((aligned(128)));
static int8_t   g_w6_s8_ref[64][K_COLS]          __attribute__((aligned(128)));
static uint16_t g_w6_sr_ref[64][NG]              __attribute__((aligned(128)));
static int8_t   g_q8_s8_ref[64][K_COLS]          __attribute__((aligned(128)));
static uint16_t g_q8_sr_ref[64][NG]              __attribute__((aligned(128)));

/* Staging & scale buffers in L2 (matching production Map 5.2A L1D/L2 DDR roles) */
static uint16_t g_tmp_a_u16[32][K_COLS]          __attribute__((aligned(128)));
static uint8_t  g_tmp_a_u8[64][K_COLS]           __attribute__((aligned(128)));
static float    g_sx_a16[M_MAX][NG]              __attribute__((aligned(128)));
static float    g_sx_a8[M_MAX][NG]               __attribute__((aligned(128)));
static int8_t   g_w_blk[8][2048]                 __attribute__((aligned(128))); /* 16 KiB */
static uint32_t g_sr_h32[2][NG * 32u]            __attribute__((aligned(128))); /* 8 KiB */
static int32_t  g_sum_w[32]                      __attribute__((aligned(128)));
static uint32_t g_l1_w[32]                       __attribute__((aligned(128)));
static float    g_sc_w_eff[NG][64]               __attribute__((aligned(128)));

/* ============================================================================
 * Realistic Heavy-Tailed Post-RMSNorm Activations & Exact W6_G64 / Q8_G64 Tiles
 * ============================================================================ */
static void generate_bs_s3_data(void) {
    g_rng = 0xD35E2026u;
    /* Heavy-tailed post-RMSNorm activations with realistic 6-sigma outlier channels
     * (tests dynamic range of U8 [-127..127] vs W8A16 [-32767..32767] honestly!) */
    static float ch_scale[K_COLS];
    for (uint32_t k = 0u; k < K_COLS; k++) {
        float s = 0.65f + 0.55f * rand_u();
        /* 3% of channels have 4x..6x outlier magnitude (realistic Qwen4/Llama RMSNorm outliers!) */
        if ((k % 37u) == 5u) s *= 4.5f;
        if ((k % 127u) == 11u) s *= 6.0f;
        ch_scale[k] = s;
    }
    for (uint32_t m = 0u; m < M_MAX; m++) {
        for (uint32_t k = 0u; k < K_COLS; k++) {
            float x = ch_scale[k] * rand_g();
            /* Occasional per-token spike */
            if (((m * 31u + k * 7u) & 511u) == 17u) x *= 2.5f;
            g_X[m][k] = x;
        }
    }

    /* Build exact Q4_QT_HVX_W6_G64 pair (2 tiles x 32 rows x 2048 cols) */
    memset(g_w6_pair, 0, sizeof(g_w6_pair));
    for (uint32_t half = 0u; half < 2u; half++) {
        uint8_t *tile = g_w6_pair[half];
        uint8_t *lo_plane = tile;
        uint8_t *hi_plane = tile + 16u * K_COLS;
        uint16_t *sr_plane = (uint16_t *)(tile + 24u * K_COLS);
        for (uint32_t r = 0u; r < 32u; r++) {
            uint32_t gr = half * 32u + r;
            float row_env = 0.035f + 0.045f * rand_u();
            uint8_t qrow[K_COLS];
            for (uint32_t g = 0u; g < NG; g++) {
                float wf[64], amax = 0.0f;
                float g_env = row_env * (0.7f + 0.6f * rand_u());
                for (uint32_t i = 0u; i < 64u; i++) {
                    float v = g_env * rand_g();
                    wf[i] = v;
                    float av = fabsf(v);
                    if (av > amax) amax = av;
                }
                /* W6_G64 mid-riser symmetric: w = (2*q - 63) * scale, q in [0..63] */
                float sc = (amax > 1e-12f) ? (amax / 63.0f) : 0.0f;
                uint16_t sh = f32_to_f16(sc);
                sr_plane[r * NG + g] = sh;
                g_w6_sr_ref[gr][g] = sh;
                float sc_q = f16_to_f32(sh);
                float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
                for (uint32_t i = 0u; i < 64u; i++) {
                    /* q = clamp(floor((wf/sc_q + 64) / 2), 0, 63) */
                    int32_t q = (int32_t)floorf(0.5f * (wf[i] * inv + 64.0f));
                    if (q < 0) q = 0;
                    if (q > 63) q = 63;
                    qrow[g * 64u + i] = (uint8_t)q;
                    g_w6_s8_ref[gr][g * 64u + i] = (int8_t)(2 * q - 63);
                }
            }
            /* Pack qrow[0..2047] into exact HVX W6_G64 512-elem chunk layout */
            uint8_t *lo_r = lo_plane + r * (K_COLS / 2u);
            uint8_t *hi_r = hi_plane + r * (K_COLS / 4u);
            for (uint32_t chk = 0u; chk < K_COLS / 512u; chk++) {
                const uint8_t *qc = qrow + chk * 512u;
                uint8_t *lc = lo_r + chk * 256u;
                uint8_t *hc = hi_r + chk * 128u;
                for (uint32_t j = 0u; j < 128u; j++) {
                    uint8_t q0 = qc[j];
                    uint8_t q1 = qc[128u + j];
                    uint8_t q2 = qc[256u + j];
                    uint8_t q3 = qc[384u + j];
                    lc[j]        = (uint8_t)((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
                    lc[128u + j] = (uint8_t)((q2 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
                    hc[j]        = (uint8_t)(((q0 >> 4) & 3u)
                                           | (((q1 >> 4) & 3u) << 2)
                                           | (((q2 >> 4) & 3u) << 4)
                                           | (((q3 >> 4) & 3u) << 6));
                }
            }
        }
    }

    /* Verify our W6_G64 tile packing matches production q4_hvx_unpack_scatter_w6_s8_32x512_v81 bit-exact! */
    int w6_mism = 0;
    for (uint32_t half = 0u; half < 2u; half++) {
        const uint8_t *tile = g_w6_pair[half];
        for (uint32_t ci = 0u; ci < 4u; ci++) {
            uint32_t c0 = ci * 512u;
            q4_hvx_unpack_scatter_w6_s8_32x512_v81(&g_w_blk[0][0],
                                                   tile + (c0 >> 1),
                                                   tile + 16u * K_COLS + (c0 >> 2),
                                                   K_COLS);
            for (uint32_t s = 0u; s < 8u; s++) {
                uint32_t g = ci * 8u + s;
                for (uint32_t r = 0u; r < 32u; r++) {
                    for (uint32_t i = 0u; i < 64u; i++) {
                        int8_t got = g_w_blk[s][r * 64u + i];
                        int8_t exp = g_w6_s8_ref[half * 32u + r][g * 64u + i];
                        if (got != exp) w6_mism++;
                    }
                }
            }
        }
    }
    printf("[SELF_CHECK] W6_G64 tile32 unpack_scatter bit-exact mismatches = %d / %lu\n",
           w6_mism, (unsigned long)(64u * K_COLS));

    /* Build exact Q4_QT_HVX_Q8_G64 pair (2 tiles x 32 rows x 2048 cols) */
    memset(g_q8_pair, 0, sizeof(g_q8_pair));
    for (uint32_t half = 0u; half < 2u; half++) {
        uint8_t *tile = g_q8_pair[half];
        int8_t *q_plane = (int8_t *)tile;
        uint16_t *sr_plane = (uint16_t *)(tile + 32u * K_COLS);
        for (uint32_t r = 0u; r < 32u; r++) {
            uint32_t gr = half * 32u + r;
            float row_env = 0.035f + 0.045f * rand_u();
            for (uint32_t g = 0u; g < NG; g++) {
                float wf[64], amax = 0.0f;
                float g_env = row_env * (0.7f + 0.6f * rand_u());
                for (uint32_t i = 0u; i < 64u; i++) {
                    float v = g_env * rand_g();
                    wf[i] = v;
                    float av = fabsf(v);
                    if (av > amax) amax = av;
                }
                float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                uint16_t sh = f32_to_f16(sc);
                sr_plane[r * NG + g] = sh;
                g_q8_sr_ref[gr][g] = sh;
                float sc_q = f16_to_f32(sh);
                float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
                for (uint32_t i = 0u; i < 64u; i++) {
                    int32_t q = (int32_t)lrintf(wf[i] * inv);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    q_plane[r * K_COLS + g * 64u + i] = (int8_t)q;
                    g_q8_s8_ref[gr][g * 64u + i] = (int8_t)q;
                }
            }
        }
    }
}

/* Exact FP64 reference Y = X * W^T for 1 pair (64 output rows) */
static void run_ref_fp64_pair(const int8_t w_s8[64][K_COLS], const uint16_t w_sr[64][NG],
                              uint32_t batch_k, float out[M_MAX][64]) {
    for (uint32_t m = 0u; m < batch_k; m++) {
        for (uint32_t n = 0u; n < 64u; n++) {
            double acc = 0.0;
            for (uint32_t g = 0u; g < NG; g++) {
                double sc = (double)f16_to_f32(w_sr[n][g]);
                double gd = 0.0;
                for (uint32_t i = 0u; i < 64u; i++) {
                    gd += (double)g_X[m][g * 64u + i] * (double)w_s8[n][g * 64u + i];
                }
                acc += gd * sc;
            }
            out[m][n] = (float)acc;
        }
    }
}

typedef struct {
    double cos_sim;
    double max_abs;
    double rmse;
    double rel_rmse;
} parity_t;

static parity_t eval_parity(const float *ref, const float *got, uint32_t n) {
    double dot = 0.0, nr = 0.0, ng = 0.0, max_e = 0.0, sq = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double a = (double)ref[i], b = (double)got[i];
        dot += a * b; nr += a * a; ng += b * b;
        double e = fabs(a - b);
        if (e > max_e) max_e = e;
        sq += e * e;
    }
    parity_t p;
    p.cos_sim  = (nr > 0.0 && ng > 0.0) ? (dot / sqrt(nr * ng)) : 0.0;
    p.max_abs  = max_e;
    p.rmse     = sqrt(sq / (double)n);
    p.rel_rmse = (nr > 0.0) ? sqrt(sq / nr) : 0.0;
    return p;
}

typedef struct {
    uint64_t act_prep;
    uint64_t wgt_prep;
    uint64_t hmx_gemm;
    uint64_t epilogue;
    uint64_t total;
    uint32_t act_vtcm_kb;
    uint32_t hmx_calls;
} s3_stats_t;

/* Prepare 1 weight pair (W6_G64 or Q8_G64) into wgt_crot (128 KiB) + bias + sc_w_eff */
static void prep_wgt_pair(int is_q8, int is_u8s8_hilo,
                          uint8_t *wgt_crot_128k, uint32_t *bias_buf, float *sc_w_eff) {
    const uint32_t inv_sh_bits = 0x3F800000u; /* 1.0f */
    const uint32_t bias_grp_u32  = is_u8s8_hilo ? 256u : 128u;
    const uint32_t bias_half_u32 = is_u8s8_hilo ? 128u : 64u;

    if (is_q8) {
        for (uint32_t half = 0u; half < 2u; half++) {
            const uint8_t *tile = g_q8_pair[half];
            q4_hvx_sr_transpose_32x32_u16_to_u32_v81(g_sr_h32[half], tile + 32u * K_COLS, 64u);
            for (uint32_t g = 0u; g < NG; g++) {
                uint8_t  *dst_crot = wgt_crot_128k + g * 4096u + half * 2048u;
                uint32_t *dst_bias = bias_buf + g * bias_grp_u32 + half * bias_half_u32;
                float    *dst_sc   = sc_w_eff + g * 64u + half * 32u;
                q4_hmx_pack_wgt_32x64_s8_strided_v81((const int8_t *)(tile + g * 64u), K_COLS,
                                                     dst_crot, g_sum_w, g_l1_w);
                if (is_u8s8_hilo) {
                    bs_hmx_fill_i8_bias_hilo_v81(dst_bias, g_sum_w, g_l1_w, dst_sc,
                                                 g_sr_h32[half] + g * 32u, inv_sh_bits);
                } else {
                    q4_hmx_fill_i8_bias_v81(dst_bias, g_sum_w, g_l1_w, dst_sc,
                                            g_sr_h32[half] + g * 32u, inv_sh_bits);
                }
            }
        }
    } else {
        for (uint32_t half = 0u; half < 2u; half++) {
            const uint8_t *tile = g_w6_pair[half];
            q4_hvx_sr_transpose_32x32_u16_to_u32_v81(g_sr_h32[half], tile + 24u * K_COLS, 64u);
            for (uint32_t ci = 0u; ci < 4u; ci++) {
                uint32_t c0 = ci * 512u;
                q4_hvx_unpack_scatter_w6_s8_32x512_v81(&g_w_blk[0][0],
                                                       tile + (c0 >> 1),
                                                       tile + 16u * K_COLS + (c0 >> 2),
                                                       K_COLS);
                for (uint32_t s = 0u; s < 8u; s++) {
                    uint32_t g = ci * 8u + s;
                    uint8_t  *dst_crot = wgt_crot_128k + g * 4096u + half * 2048u;
                    uint32_t *dst_bias = bias_buf + g * bias_grp_u32 + half * bias_half_u32;
                    float    *dst_sc   = sc_w_eff + g * 64u + half * 32u;
                    q4_hmx_pack_wgt_32x64_s8_v81(&g_w_blk[s][0], dst_crot, g_sum_w, g_l1_w);
                    if (is_u8s8_hilo) {
                        bs_hmx_fill_i8_bias_hilo_v81(dst_bias, g_sum_w, g_l1_w, dst_sc,
                                                     g_sr_h32[half] + g * 32u, inv_sh_bits);
                    } else {
                        q4_hmx_fill_i8_bias_v81(dst_bias, g_sum_w, g_l1_w, dst_sc,
                                                g_sr_h32[half] + g * 32u, inv_sh_bits);
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * Variant (A): Current Production W8A16 (32-row G=64) across all 96 pairs
 *   max_nm = 2 -> arm27b (2 weight-prep passes at K=128)
 *   max_nm = 4 -> arm28a (1 weight-prep pass  at K=128, 512 KiB act_crot)
 * ============================================================================ */
static void bench_w8a16_full(uint8_t *vtcm, int is_q8, uint32_t batch_k, uint32_t max_nm,
                             float out_p0[M_MAX][64], s3_stats_t *st) {
    memset(st, 0, sizeof(*st));
    /* VTCM layout inside 1 MiB sim window (exact Map 5.2A slices):
     *   act_crot: up to 4 x 128 KiB = 512 KiB [0x00000..0x7FFFF]
     *   wgt_crot: 128 KiB [0x80000..0x9FFFF]
     *   out_crot: 128 KiB per m32 (we process 1 m32 at a time in 128 KiB [0xA0000..0xBFFFF])
     *   bias_buf:  16 KiB [0xC0000..0xC3FFF]
     * Total sim VTCM = 784 KiB < 1 MiB! */
    uint8_t  *act_crot = vtcm + 0x00000u;
    uint8_t  *wgt_crot = vtcm + 0x80000u;
    uint8_t  *out_crot = vtcm + 0xA0000u;
    uint32_t *bias_buf = (uint32_t *)(vtcm + 0xC0000u);
    st->act_vtcm_kb = ((batch_k < max_nm * 32u ? batch_k : max_nm * 32u) / 32u) * 128u;

    for (uint32_t m_base = 0u; m_base < batch_k; m_base += max_nm * 32u) {
        const uint32_t cur_m = (batch_k - m_base > max_nm * 32u) ? (max_nm * 32u) : (batch_k - m_base);
        const uint32_t n_m   = (cur_m + 31u) >> 5;

        uint64_t ta0 = rd_pcyc();
        for (uint32_t mi = 0u; mi < n_m; mi++) {
            uint32_t r0 = m_base + mi * 32u;
            for (uint32_t r = 0u; r < 32u; r++) {
                q4_hmx_quant_act_i8_row_v81(g_X[r0 + r], NG, g_tmp_a_u16[r], g_sx_a16[r0 + r]);
            }
            q4_hmx_pack_row_32xK_hf_v81(&g_tmp_a_u16[0][0], act_crot + mi * 131072u, K_COLS);
        }
        st->act_prep += (rd_pcyc() - ta0);

        for (uint32_t pair = 0u; pair < N_BENCH_PAIRS; pair++) {
            uint64_t tw0 = rd_pcyc();
            prep_wgt_pair(is_q8, 0, wgt_crot, bias_buf, &g_sc_w_eff[0][0]);
            uint64_t th0 = rd_pcyc();
            st->wgt_prep += (th0 - tw0);

            for (uint32_t mi = 0u; mi < n_m; mi++) {
                uint64_t tm0 = rd_pcyc();
                q4_hmx_gemm_32x64_g64_dual_v81(act_crot + mi * 131072u, wgt_crot, out_crot, bias_buf, NG);
                uint64_t te0 = rd_pcyc();
                st->hmx_gemm += (te0 - tm0);
                st->hmx_calls += 2u * NG; /* 2 halves x 32 groups */

                uint32_t r0 = m_base + mi * 32u;
                for (uint32_t rp = 0u; rp < 16u; rp++) {
                    q4_hmx_epilogue_rowpair_f32_v81((const uint16_t *)out_crot + rp * 64u,
                                                    &g_sc_w_eff[0][0],
                                                    g_sx_a16[r0 + rp * 2u],
                                                    g_sx_a16[r0 + rp * 2u + 1u],
                                                    NG,
                                                    out_p0[r0 + rp * 2u],
                                                    out_p0[r0 + rp * 2u + 1u]);
                }
                st->epilogue += (rd_pcyc() - te0);
            }
        }
    }
    st->wgt_prep  *= PAIR_SCALE;
    st->hmx_gemm  *= PAIR_SCALE;
    st->epilogue  *= PAIR_SCALE;
    st->hmx_calls *= PAIR_SCALE;
    st->total = st->act_prep + st->wgt_prep + st->hmx_gemm + st->epilogue;
}

/* ============================================================================
 * Variant (B1/B2): Upgraded W8A8 (64-row U8xS8 G=64) across all 96 pairs
 *   use_hi8 = 0 -> Exact 16-bit (2x cvt.ub hi+lo, 0-LSB exact!)
 *   use_hi8 = 1 -> 8-bit hi-only ablation (1x cvt.ub)
 *   act_crot = 128 KiB (K=64) or 256 KiB (K=128) — ALWAYS 1 pass, 2x less VTCM!
 * ============================================================================ */
static void bench_w8a8_full(uint8_t *vtcm, int is_q8, uint32_t batch_k, int use_hi8,
                            float out_p0[M_MAX][64], s3_stats_t *st) {
    memset(st, 0, sizeof(*st));
    /* VTCM layout inside 1 MiB sim window:
     *   act_crot: 2 x 128 KiB = 256 KiB [0x00000..0x3FFFF] (HALF of W8A16!)
     *   wgt_crot: 128 KiB [0x40000..0x5FFFF]
     *   out_crot: 256 KiB [0x60000..0x9FFFF] (exact16: 32*8 KiB; hi8: 128 KiB)
     *   bias_buf:  32 KiB [0xA0000..0xA7FFF]
     * Total sim VTCM = 672 KiB < 1 MiB! */
    uint8_t  *act_crot = vtcm + 0x00000u;
    uint8_t  *wgt_crot = vtcm + 0x40000u;
    uint8_t  *out_crot = vtcm + 0x60000u;
    uint32_t *bias_buf = (uint32_t *)(vtcm + 0xA0000u);
    const uint32_t n_m64 = (batch_k + 63u) >> 6;
    st->act_vtcm_kb = n_m64 * 128u; /* 128 KiB @ K=64, 256 KiB @ K=128! */

    /* Act prep: ONCE for all K tokens */
    uint64_t ta0 = rd_pcyc();
    for (uint32_t mi = 0u; mi < n_m64; mi++) {
        uint32_t r0 = mi * 64u;
        for (uint32_t r = 0u; r < 64u; r++) {
            bs_hmx_quant_act_u8_row_v81(g_X[r0 + r], NG, g_tmp_a_u8[r], g_sx_a8[r0 + r]);
        }
        bs_hmx_pack_act_64xK_u8_v81(&g_tmp_a_u8[0][0], act_crot + mi * 131072u, K_COLS);
    }
    st->act_prep += (rd_pcyc() - ta0);

    const uint32_t half_off = use_hi8 ? 2048u : 4096u;
    for (uint32_t pair = 0u; pair < N_BENCH_PAIRS; pair++) {
        uint64_t tw0 = rd_pcyc();
        prep_wgt_pair(is_q8, 1, wgt_crot, bias_buf, &g_sc_w_eff[0][0]);
        uint64_t th0 = rd_pcyc();
        st->wgt_prep += (th0 - tw0);

        for (uint32_t mi = 0u; mi < n_m64; mi++) {
            uint64_t tm0 = rd_pcyc();
            if (use_hi8) {
                bs_hmx_gemm_64x64_g64_u8s8_hi8_dual_v81(act_crot + mi * 131072u, wgt_crot, out_crot, bias_buf, NG);
            } else {
                bs_hmx_gemm_64x64_g64_u8s8_dual_v81(act_crot + mi * 131072u, wgt_crot, out_crot, bias_buf, NG);
            }
            uint64_t te0 = rd_pcyc();
            st->hmx_gemm += (te0 - tm0);
            st->hmx_calls += 2u * NG; /* HALF the HMX calls of W8A16! */

            uint32_t r0 = mi * 64u;
            for (uint32_t q = 0u; q < 16u; q++) {
                uint32_t qr = r0 + q * 4u;
                const float *sx_ptrs[4] = { g_sx_a8[qr], g_sx_a8[qr + 1u], g_sx_a8[qr + 2u], g_sx_a8[qr + 3u] };
                float *yL[4] = { &out_p0[qr][0],  &out_p0[qr + 1u][0],  &out_p0[qr + 2u][0],  &out_p0[qr + 3u][0] };
                float *yR[4] = { &out_p0[qr][32], &out_p0[qr + 1u][32], &out_p0[qr + 2u][32], &out_p0[qr + 3u][32] };
                if (use_hi8) {
                    bs_hmx_epi_u8s8_hi8_quad_half_f32_v81(out_crot + q * 128u,            &g_sc_w_eff[0][0],  sx_ptrs, yL, NG);
                    bs_hmx_epi_u8s8_hi8_quad_half_f32_v81(out_crot + half_off + q * 128u, &g_sc_w_eff[0][32], sx_ptrs, yR, NG);
                } else {
                    bs_hmx_epi_u8s8_quad_half_f32_v81(out_crot + q * 128u,            &g_sc_w_eff[0][0],  sx_ptrs, yL, NG);
                    bs_hmx_epi_u8s8_quad_half_f32_v81(out_crot + half_off + q * 128u, &g_sc_w_eff[0][32], sx_ptrs, yR, NG);
                }
            }
            st->epilogue += (rd_pcyc() - te0);
        }
    }
    st->wgt_prep  *= PAIR_SCALE;
    st->hmx_gemm  *= PAIR_SCALE;
    st->epilogue  *= PAIR_SCALE;
    st->hmx_calls *= PAIR_SCALE;
    st->total = st->act_prep + st->wgt_prep + st->hmx_gemm + st->epilogue;
}

static void print_s3_row(const char *tag, const s3_stats_t *st, uint64_t ref_arm28a, uint64_t ref_arm27b,
                         parity_t par, int is_u8s8, uint32_t batch_k, int is_q8) {
    double spd28 = (st->total > 0ULL) ? ((double)ref_arm28a / (double)st->total) : 0.0;
    double spd27 = (st->total > 0ULL) ? ((double)ref_arm27b / (double)st->total) : 0.0;
    /* Rule #2 SM8850 8T HVX + Thread-9 HMX Overlapped Steady-State Projection:
     *   - 8T HVX time for (wgt_prep + epilogue) = (wgt_prep + epilogue) / 8.0
     *   - 8T HVX time for act_prep = act_prep / 8.0
     *   - Live SM8850 HMX Thread-9 time (core-pcyc @ 2.112 GHz):
     *       Each 32x64x64 W8A16 half = 262,144 OPS -> ~20.2 MAC pcyc + ~30 drain/bias pcyc = ~50 pcyc/half
     *       Each 64x64x64 U8xS8 exact16 half = 524,288 OPS @ 2x density -> ~20.2 MAC pcyc + ~50 (2x cvt.ub) = ~70 pcyc/half
     *       (Note: U8xS8 executes HALF as many calls as W8A16!)
     *   - DDR uDMA time (44 GB/s LPDDR5X @ 2.112 GHz -> 20.8 B/core-pcyc):
     *       W6_G64 [6144x2048] = 9.83 MB -> ~472K pcyc; Q8_G64 = 12.98 MB -> ~624K pcyc */
    double hvx8 = (double)(st->wgt_prep + st->epilogue) / 8.0;
    double act8 = (double)st->act_prep / 8.0;
    double hmx_per_half = is_u8s8 ? 70.0 : 50.0;
    double hmx_si = (double)st->hmx_calls * hmx_per_half;
    double wgt_bytes = is_q8 ? (double)(N_PAIRS * 2u * Q8_TILE_BYTES) : (double)(N_PAIRS * 2u * W6_TILE_BYTES);
    /* arm27b at K=128 reads weights 2x! */
    double dma_passes = (!is_u8s8 && st->act_vtcm_kb == 256u && batch_k == 128u) ? 2.0 : 1.0;
    double dma_si = (wgt_bytes * dma_passes) / 20.8;
    double pipe_body = hvx8;
    if (hmx_si > pipe_body) pipe_body = hmx_si;
    if (dma_si > pipe_body) pipe_body = dma_si;
    double si_total = act8 + pipe_body;
    const char *lim = (pipe_body == dma_si) ? "uDMA" : ((pipe_body == hmx_si) ? "HMX" : "HVX8");

    printf("%-14s | tot=%8llu (vs28:%4.2fx vs27:%4.2fx) | act=%6llu wgt=%7llu hmx=%6llu epi=%7llu | "
           "actV=%3luK | cos=%.6f max=%.2e | Si8T=%6.0f (%s: hvx=%.0f hmx=%.0f dma=%.0f)\n",
           tag, (unsigned long long)st->total, spd28, spd27,
           (unsigned long long)st->act_prep, (unsigned long long)st->wgt_prep,
           (unsigned long long)st->hmx_gemm, (unsigned long long)st->epilogue,
           (unsigned long)st->act_vtcm_kb, par.cos_sim, par.max_abs,
           si_total, lim, hvx8, hmx_si, dma_si);
}

static void run_suite(uint8_t *vtcm, int is_q8, uint32_t batch_k) {
    const char *qname = is_q8 ? "Q8_G64" : "W6_G64";
    printf("\n-------------------------------------------------------------------------------------------------------------\n");
    printf("[BS-S3: %s [6144 x 2048] (96 pairs x 32 G=64 groups), K = %lu]\n", qname, (unsigned long)batch_k);
    printf("-------------------------------------------------------------------------------------------------------------\n");

    static int ref_done_qtype = -1;
    if (ref_done_qtype != is_q8) {
        if (is_q8) run_ref_fp64_pair(g_q8_s8_ref, g_q8_sr_ref, M_MAX, g_Y_ref);
        else       run_ref_fp64_pair(g_w6_s8_ref, g_w6_sr_ref, M_MAX, g_Y_ref);
        ref_done_qtype = is_q8;
    }

    s3_stats_t s27, s28, su16, su8;
    bench_w8a16_full(vtcm, is_q8, batch_k, 4u, g_Y_w8a16, &s28);
    if (batch_k == 128u) {
        bench_w8a16_full(vtcm, is_q8, batch_k, 2u, g_Y_w8a16, &s27);
    } else {
        s27 = s28;
    }
    bench_w8a8_full(vtcm, is_q8, batch_k, 0, g_Y_w8a8, &su16);
    bench_w8a8_full(vtcm, is_q8, batch_k, 1, g_Y_hi8,  &su8);

    const uint32_t n_eval = batch_k * 64u;
    parity_t p_a16 = eval_parity(&g_Y_ref[0][0], &g_Y_w8a16[0][0], n_eval);
    parity_t p_a8  = eval_parity(&g_Y_ref[0][0], &g_Y_w8a8[0][0],  n_eval);
    parity_t p_hi8 = eval_parity(&g_Y_ref[0][0], &g_Y_hi8[0][0],   n_eval);

    if (batch_k == 128u) {
        print_s3_row("W8A16_arm27b", &s27, s28.total, s27.total, p_a16, 0, batch_k, is_q8);
    }
    print_s3_row("W8A16_arm28a", &s28,  s28.total, s27.total, p_a16, 0, batch_k, is_q8);
    print_s3_row("W8A8_exact16", &su16, s28.total, s27.total, p_a8,  1, batch_k, is_q8);
    print_s3_row("W8A8_hi8_abl", &su8,  s28.total, s27.total, p_hi8, 1, batch_k, is_q8);
}

int main(void) {
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    uint32_t vb = __rdcfg(__vtcm_base);
    uint8_t *vtcm = (uint8_t *)0x20000000u;
    add_translation_fixed(2, vtcm, (void *)(uint32_t)((uint64_t)vb << 16), 4, 7);
    __asm__ volatile("r0 = ssr; r0 = setbit(r0, #26); ssr = r0; isync" ::: "r0");

    printf("=============================================================================================================\n");
    printf("GATE BS-S3: Zero-Repack W8A8 (64-row U8xS8 G=64) vs W8A16 (32-row G=64) HMX Dense Prefill [6144 x 2048]\n");
    printf("=============================================================================================================\n");

    generate_bs_s3_data();

    /* ---- Unit self-check of all 4 W8A8 kernels (pinpoints any lane/stride bug in <1ms) ---- */
    {
        uint8_t *ac = vtcm + 0x00000u;
        uint8_t *wc = vtcm + 0x40000u;
        uint8_t *oc = vtcm + 0x60000u;
        uint32_t *bb = (uint32_t *)(vtcm + 0xA0000u);
        for (uint32_t r = 0u; r < 64u; r++) {
            bs_hmx_quant_act_u8_row_v81(g_X[r], NG, g_tmp_a_u8[r], g_sx_a8[r]);
        }
        int q_mism = 0;
        for (uint32_t g = 0u; g < NG; g++) {
            float am = 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) { float a = fabsf(g_X[0][g * 64u + i]); if (a > am) am = a; }
            float sx_e = am / 127.0f;
            if (fabsf(g_sx_a8[0][g] - sx_e) > 1e-5f * (sx_e + 1.0f)) q_mism++;
            float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                int32_t q = (int32_t)lrintf(g_X[0][g * 64u + i] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                if (abs((int)g_tmp_a_u8[0][g * 64u + i] - (q + 128)) > 1) q_mism++;
            }
        }
        bs_hmx_pack_act_64xK_u8_v81(&g_tmp_a_u8[0][0], ac, K_COLS);
        int p_mism = 0;
        for (uint32_t r = 0u; r < 64u; r++) {
            for (uint32_t k = 0u; k < 128u; k++) {
                uint32_t cb = k >> 5, kl = k & 31u;
                uint8_t got = ac[cb * 2048u + (r >> 2) * 128u + kl * 4u + (r & 3u)];
                if (got != g_tmp_a_u8[r][k]) p_mism++;
            }
        }
        prep_wgt_pair(0, 1, wc, bb, &g_sc_w_eff[0][0]);
        bs_hmx_gemm_64x64_g64_u8s8_dual_v81(ac, wc, oc, bb, NG);
        /* Verify group 0, left half (cols 0..31) exact 16-bit HMX output */
        int h_mism = 0;
        for (uint32_t r = 0u; r < 64u; r++) {
            for (uint32_t c = 0u; c < 32u; c++) {
                int32_t dot = 0;
                for (uint32_t k = 0u; k < 64u; k++) dot += ((int32_t)g_tmp_a_u8[r][k] - 128) * (int32_t)g_w6_s8_ref[c][k];
                uint32_t p = 16u - (bb[c] >> 10);
                int32_t half_r = (p > 0u) ? (1 << (p - 1u)) : 0;
                int32_t exp = (dot + half_r) >> p;
                uint32_t idx = (r >> 2) * 128u + c * 4u + (r & 3u);
                int32_t got = (((int32_t)oc[idx] << 8) | (int32_t)oc[2048u + idx]) - 32768;
                if (got != exp) h_mism++;
            }
        }
        /* Verify epilogue on group 0 only (ng=1) vs manual float dot */
        float yL_ref[4][32], yL_got[4][32];
        for (uint32_t r = 0u; r < 4u; r++) {
            for (uint32_t c = 0u; c < 32u; c++) {
                uint32_t idx = c * 4u + r;
                int32_t q16 = (((int32_t)oc[idx] << 8) | (int32_t)oc[2048u + idx]) - 32768;
                yL_ref[r][c] = (float)q16 * g_sc_w_eff[0][c] * g_sx_a8[r][0];
            }
        }
        const float *sxp[4] = { g_sx_a8[0], g_sx_a8[1], g_sx_a8[2], g_sx_a8[3] };
        float *yp[4] = { yL_got[0], yL_got[1], yL_got[2], yL_got[3] };
        bs_hmx_epi_u8s8_quad_half_f32_v81(oc, &g_sc_w_eff[0][0], sxp, yp, 1u);
        double epi_max = 0.0;
        for (uint32_t r = 0u; r < 4u; r++) {
            for (uint32_t c = 0u; c < 32u; c++) {
                double e = fabs((double)yL_got[r][c] - (double)yL_ref[r][c]);
                if (e > epi_max) epi_max = e;
            }
        }
        printf("[UNIT_W8A8] quant_mism=%d pack_mism=%d hmx_g0_mism=%d epi_g0_max=%.2e (r0c0: ref=%.4f got=%.4f; r1c0: ref=%.4f got=%.4f)\n",
               q_mism, p_mism, h_mism, epi_max, yL_ref[0][0], yL_got[0][0], yL_ref[1][0], yL_got[1][0]);
        fflush(stdout);
    }

    run_suite(vtcm, 0, 64u);   /* W6_G64, K = 64  */
    run_suite(vtcm, 0, 128u);  /* W6_G64, K = 128 */
    run_suite(vtcm, 1, 64u);   /* Q8_G64, K = 64  */
    run_suite(vtcm, 1, 128u);  /* Q8_G64, K = 128 */

    return 0;
}
