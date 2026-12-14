/* SPDX-License-Identifier: Apache-2.0 */
/* bench_bs_s2_qsa.c - V1.1 Rule #1 Pre-Implementation Prototype Gate BS-S2:
 *   Hexagon v81/v79 HMX QSA FlashAttention (FP16 & Hybrid U8xS8+FP16)
 *   vs Current Production HVX FP32 (qsa_u8_dense_tile_worker) on exact K8V4_G64.
 *
 * Measures exact hexagon-sim pcycles (per stage & total), VTCM footprint,
 * numerical parity (cos, max_abs) vs exact FP64 reference, causal-edge parity
 * (pos_start=0..63), and SM8850 silicon-calibrated HMX projections.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>

#include "bs_hmx_kernels.h"

/* Production DSP assembly kernels linked read-only from dsp/asm/ */
extern void q4_hvx_dequant_i8_g64_256_v81(const int8_t *ks_256, const float *sk_4,
                                          float *out_256_128b);
extern void q4_hvx_dequant_v4_g64_256_v81(const uint8_t *vs_128, const float *sv_half_4,
                                          const float *vc_256_or_null, float *v_out_256_128b);
extern void q4_hvx_qsa_gqa8_blk4_step_f32_v81(const float *q_8x256_128b,
                                              const float *k_4x256_128b,
                                              const float *v_4x256_128b,
                                              float scale,
                                              uint32_t cmask_4bit,
                                              float *ml_buf_512b,
                                              float *acc_8x256_128b);
extern void q4_hvx_vec_scale_f32_v81(float *y, float alpha, uint32_t n_elems);
extern void q4_hvx_memcpy_128b_v81(void *dst_128b, const void *src_128b, uint32_t n_vecs);
extern float q4_hvx_f32_row_to_f16_scaled_v81(const float *src_128b, uint16_t *dst_f16_128b,
                                              uint32_t n_elems_mult64);
extern void q4_hvx_f16_unscale_64_v81(float *dst_f32, const uint16_t *src_f16_128b,
                                      const float *col_sc_128b, float row_sc, uint32_t acc_flag);
extern void q4_hvx_vit_exp_sub_max_32_v81(const float *scores_32_128b, float m_new,
                                          float *p_32_out_128b);
extern void q4_hvx_pack_kt_32x64_crot_v81(const uint16_t *src_32x64, uint32_t src_stride_bytes,
                                          void *dst_crot0_2k, void *dst_crot1_2k,
                                          void *tmp_2k_128b);
extern void q4_hmx_gemm_32xK_hf_v81(const void *act_vtcm, const void *wgt_vtcm,
                                    void *out_vtcm, const void *bias_vtcm,
                                    uint32_t k_dim);
extern void q4_hmx_pack_row_32xK_hf_v81(const uint16_t *src_rowmajor, void *dst_vtcm,
                                        uint32_t k_dim);
extern void q4_hmx_pack_col_Kx64_hf_v81(const uint16_t *src_rowmajor, void *dst_vtcm,
                                        uint32_t k_dim, uint32_t src_stride_elems);
extern void q4_hmx_unpack_out_32x64_hf_v81(const void *src_vtcm_2crotons,
                                           uint16_t *dst_rowmajor,
                                           uint32_t dst_stride_elems);
extern void q4_hmx_pack_wgt_32x64_s8_strided_v81(const int8_t *src_r0_c0_64b,
                                                 uint32_t row_stride_bytes_128b,
                                                 void *dst_2k_128b,
                                                 int32_t *sum_32_128b,
                                                 uint32_t *l1_32_128b);

#define MAX_KV_CAP 2048u
#define HEAD_DIM   256u
#define GQA_RATIO  8u
#define BATCH_K    64u
#define N_QROWS    (BATCH_K * GQA_RATIO) /* 512 rows per KV head */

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

/* Exact IEEE-754 FP16 <-> FP32 helpers (non-FTZ, matching dsp/q4_dsp_internal.h) */
static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return u32_to_f32(sign);
        float v = ldexpf((float)mant, -24);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        return u32_to_f32(sign | 0x7F800000u | (mant << 13));
    }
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

/* Deterministic PRNG for realistic heavy-tailed Qwen4 QSA inputs */
static uint32_t g_rng = 0x51A7BEEFu;
static inline float rand_uniform(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)(g_rng >> 8) * (1.0f / 16777216.0f);
}
static inline float rand_gauss(void) {
    /* Sum of 6 uniforms - 3.0 -> std ~ 0.707, light tails + explicit outlier injection */
    float s = -3.0f;
    for (int i = 0; i < 6; i++) s += rand_uniform();
    return s * 1.41421356f;
}

/* ============================================================================
 * Static DDR/L2 Test Data (128B aligned, padded to MAX_KV_CAP=2048)
 * ============================================================================ */
static int8_t   g_kv_k[MAX_KV_CAP][HEAD_DIM]  __attribute__((aligned(128)));
static uint8_t  g_kv_v[MAX_KV_CAP][128]       __attribute__((aligned(128)));
static uint16_t g_kv_sk[MAX_KV_CAP][4]        __attribute__((aligned(128)));
static uint16_t g_kv_sv[MAX_KV_CAP][4]        __attribute__((aligned(128)));
static float    g_v_center[HEAD_DIM]          __attribute__((aligned(128)));
static float    g_q_heads[BATCH_K][GQA_RATIO][HEAD_DIM] __attribute__((aligned(128)));

/* Outputs & reference (512 KiB each) */
static float    g_out_ref[BATCH_K][GQA_RATIO][HEAD_DIM]  __attribute__((aligned(128)));
static float    g_out_base[BATCH_K][GQA_RATIO][HEAD_DIM] __attribute__((aligned(128)));
static float    g_out_test[BATCH_K][GQA_RATIO][HEAD_DIM] __attribute__((aligned(128)));

/* L2 scratch for KV-amortized O_acc + online softmax states */
static float    g_o_acc_l2[N_QROWS][HEAD_DIM] __attribute__((aligned(128)));
static float    g_m_l2[N_QROWS]               __attribute__((aligned(128)));
static float    g_l_l2[N_QROWS]               __attribute__((aligned(128)));

/* Pre-quantized Q buffers for KV-amortized modes (in L2, 16 KiB/tile) */
static uint8_t  g_q_crot_f16_l2[16][16384]    __attribute__((aligned(2048))); /* 256 KiB */
static float    g_sc_q_l2[N_QROWS]            __attribute__((aligned(128)));
static uint8_t  g_q_crot_u8_l2[8][16384]      __attribute__((aligned(2048))); /* 128 KiB */
static float    g_sx_q_l2[N_QROWS][4]         __attribute__((aligned(128)));

/* L2 staging buffers */
static float    g_k_f32_tile[64][HEAD_DIM]    __attribute__((aligned(128)));
static float    g_v_f32_tile[64][HEAD_DIM]    __attribute__((aligned(128)));
static uint16_t g_kv_f16_tile[64][HEAD_DIM]   __attribute__((aligned(128)));
static uint16_t g_q_f16_32[32][HEAD_DIM]      __attribute__((aligned(128)));
static uint8_t  g_q_u8_64[64][HEAD_DIM]       __attribute__((aligned(128)));
static float    g_scores_64[64][64]           __attribute__((aligned(128)));
static uint16_t g_p_f16_64[64][64]            __attribute__((aligned(128)));
static float    g_p_f32_row[64]               __attribute__((aligned(128)));
static float    g_alpha_row[64]               __attribute__((aligned(128)));
static float    g_beta_row[64]                __attribute__((aligned(128)));
static float    g_sc_k_tile[64]               __attribute__((aligned(128)));
static uint32_t g_h32_tmp[32]                 __attribute__((aligned(128)));
static int32_t  g_sum_tmp[32]                 __attribute__((aligned(128)));
static uint32_t g_l1_tmp[32]                  __attribute__((aligned(128)));
static float    g_sc_w_eff[4][64]             __attribute__((aligned(128)));

/* Baseline worker scratch (exact qsa_u8_wslot_t) */
static float    g_base_k4[4][HEAD_DIM]        __attribute__((aligned(128)));
static float    g_base_v4[4][HEAD_DIM]        __attribute__((aligned(128)));
static float    g_base_acc[8][GQA_RATIO][HEAD_DIM] __attribute__((aligned(128)));
static float    g_base_ml[8][128]             __attribute__((aligned(128)));

/* ============================================================================
 * Realistic K8V4_G64 Qwen4 Data Generator
 * ============================================================================ */
static void generate_qsa_k8v4_data(uint32_t seq_len, uint32_t seed) {
    g_rng = seed;
    memset(g_kv_k, 0, sizeof(g_kv_k));
    memset(g_kv_v, 0, sizeof(g_kv_v));
    memset(g_kv_sk, 0, sizeof(g_kv_sk));
    memset(g_kv_sv, 0, sizeof(g_kv_sv));

    /* Per-group scale envelope (models RoPE/NoPE variance across the 4 G=64 groups) */
    const float grp_k_env[4] = { 1.8f, 0.9f, 1.3f, 0.55f };
    const float grp_v_env[4] = { 1.1f, 0.6f, 1.5f, 0.85f };

    /* Non-zero realistic v_center[256] (channel DC offset + occasional outlier channel) */
    for (uint32_t d = 0u; d < HEAD_DIM; d++) {
        float vc = 0.25f * rand_gauss();
        if ((d & 31u) == 7u) vc *= 3.5f;
        g_v_center[d] = vc;
    }

    /* Fixed sink direction so pos=0 acts as a true attention sink! */
    float sink_dir[HEAD_DIM];
    for (uint32_t d = 0u; d < HEAD_DIM; d++) {
        sink_dir[d] = 0.65f * rand_gauss();
    }

    /* Populate KV cache [0..seq_len-1] and quantize to exact Q4_KV_FMT_K8V4_G64 */
    float k_tmp[HEAD_DIM], v_tmp[HEAD_DIM];
    for (uint32_t p = 0u; p < seq_len; p++) {
        int is_sink = (p == 0u || p == 1u);
        int is_hot  = ((p % 173u) == 19u); /* scattered high-relevance needle tokens */
        for (uint32_t g = 0u; g < 4u; g++) {
            float k_amax = 0.0f, v_amax = 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                uint32_t d = g * 64u + i;
                float kv = grp_k_env[g] * rand_gauss();
                if (is_sink) kv = 2.8f * sink_dir[d] + 0.3f * kv;
                else if (is_hot) kv = 1.6f * sink_dir[d] + 0.6f * kv;
                /* Inject occasional 5-sigma outlier in K */
                if ((i == 13u) && ((p & 7u) == 3u)) kv *= 3.2f;
                k_tmp[d] = kv;
                float ak = fabsf(kv);
                if (ak > k_amax) k_amax = ak;

                float vv = grp_v_env[g] * rand_gauss();
                if (is_sink) vv *= 0.4f;
                if ((i == 29u) && ((p & 15u) == 5u)) vv *= 2.8f;
                v_tmp[d] = vv; /* already centered around v_center */
                float av = fabsf(vv);
                if (av > v_amax) v_amax = av;
            }
            float sk = (k_amax > 1e-12f) ? (k_amax / 127.0f) : 0.0f;
            uint16_t sk_h = f32_to_f16(sk);
            g_kv_sk[p][g] = sk_h;
            float sk_q = f16_to_f32(sk_h);
            float inv_sk = (sk_q > 0.0f) ? (1.0f / sk_q) : 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                int32_t q = (int32_t)lrintf(k_tmp[g * 64u + i] * inv_sk);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                g_kv_k[p][g * 64u + i] = (int8_t)q;
            }

            /* Mid-riser 4-bit V quantization: (2*q - 15) * (sv/2), max mag = 7.5 * sv */
            float sv = (v_amax > 1e-12f) ? (v_amax / 7.5f) : 0.0f;
            uint16_t sv_h = f32_to_f16(sv);
            g_kv_sv[p][g] = sv_h;
            float sv_q = f16_to_f32(sv_h);
            float inv_sv = (sv_q > 0.0f) ? (1.0f / sv_q) : 0.0f;
            for (uint32_t i = 0u; i < 32u; i++) {
                float v0 = v_tmp[g * 64u + 2u * i];
                float v1 = v_tmp[g * 64u + 2u * i + 1u];
                int32_t q0 = (int32_t)floorf(v0 * inv_sv + 8.0f);
                int32_t q1 = (int32_t)floorf(v1 * inv_sv + 8.0f);
                if (q0 < 0) q0 = 0;
                if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0;
                if (q1 > 15) q1 = 15;
                g_kv_v[p][g * 32u + i] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    }

    /* Populate Q [BATCH_K][8][256]: mix of sink-aligned heads and sharp needle-seeking heads */
    for (uint32_t q = 0u; q < BATCH_K; q++) {
        for (uint32_t h = 0u; h < GQA_RATIO; h++) {
            float sink_w = (h == 0u || h == 3u) ? 1.4f : ((h == 6u) ? 0.6f : 0.15f);
            for (uint32_t g = 0u; g < 4u; g++) {
                float qenv = (g == 0u) ? 1.5f : ((g == 2u) ? 1.1f : 0.75f);
                for (uint32_t i = 0u; i < 64u; i++) {
                    uint32_t d = g * 64u + i;
                    float qv = qenv * rand_gauss() + sink_w * sink_dir[d];
                    if ((i == 5u) && (h == 2u)) qv *= 3.0f; /* outlier Q channel */
                    g_q_heads[q][h][d] = qv;
                }
            }
        }
    }
}

/* ============================================================================
 * Exact FP64 Reference Attention on exact K8V4_G64 cache
 * ============================================================================ */
static void run_reference_fp64(uint32_t pos_start, uint32_t batch_k, float scale,
                               float out[BATCH_K][GQA_RATIO][HEAD_DIM]) {
    static double scores[MAX_KV_CAP];
    const uint32_t max_kv = pos_start + batch_k;
    /* Pre-dequantize K and V to FP32 exactly matching K8V4_G64 spec */
    static float K_ref[MAX_KV_CAP][HEAD_DIM];
    static float V_ref[MAX_KV_CAP][HEAD_DIM];
    for (uint32_t p = 0u; p < max_kv; p++) {
        for (uint32_t g = 0u; g < 4u; g++) {
            float sk = f16_to_f32(g_kv_sk[p][g]);
            float svh = 0.5f * f16_to_f32(g_kv_sv[p][g]);
            for (uint32_t i = 0u; i < 64u; i++) {
                K_ref[p][g * 64u + i] = (float)g_kv_k[p][g * 64u + i] * sk;
            }
            for (uint32_t i = 0u; i < 32u; i++) {
                uint8_t b = g_kv_v[p][g * 32u + i];
                int32_t q0 = (int32_t)(b & 0x0Fu);
                int32_t q1 = (int32_t)(b >> 4);
                uint32_t i0 = g * 64u + 2u * i;
                V_ref[p][i0]      = (float)(2 * q0 - 15) * svh + g_v_center[i0];
                V_ref[p][i0 + 1u] = (float)(2 * q1 - 15) * svh + g_v_center[i0 + 1u];
            }
        }
    }

    for (uint32_t q = 0u; q < batch_k; q++) {
        const uint32_t n_kv = pos_start + q + 1u;
        for (uint32_t h = 0u; h < GQA_RATIO; h++) {
            const float *qh = g_q_heads[q][h];
            double m = -1e300;
            for (uint32_t p = 0u; p < n_kv; p++) {
                double dot = 0.0;
                for (uint32_t d = 0u; d < HEAD_DIM; d++) {
                    dot += (double)qh[d] * (double)K_ref[p][d];
                }
                double s = dot * (double)scale;
                scores[p] = s;
                if (s > m) m = s;
            }
            double acc[HEAD_DIM];
            memset(acc, 0, sizeof(acc));
            double l = 0.0;
            for (uint32_t p = 0u; p < n_kv; p++) {
                double w = exp(scores[p] - m);
                l += w;
                for (uint32_t d = 0u; d < HEAD_DIM; d++) {
                    acc[d] += w * (double)V_ref[p][d];
                }
            }
            double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            for (uint32_t d = 0u; d < HEAD_DIM; d++) {
                out[q][h][d] = (float)(acc[d] * inv_l);
            }
        }
    }
}

typedef struct {
    double cos_sim;
    double max_abs;
    double rmse;
} parity_t;

static parity_t check_parity(const float *ref, const float *got, uint32_t n) {
    double dot = 0.0, nr = 0.0, ng = 0.0, max_e = 0.0, sq = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double a = (double)ref[i];
        double b = (double)got[i];
        dot += a * b;
        nr  += a * a;
        ng  += b * b;
        double e = fabs(a - b);
        if (e > max_e) max_e = e;
        sq += e * e;
    }
    parity_t p;
    p.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / sqrt(nr * ng)) : 0.0;
    p.max_abs = max_e;
    p.rmse    = sqrt(sq / (double)n);
    return p;
}

typedef struct {
    uint64_t q_prep;
    uint64_t kv_prep;
    uint64_t qk_hmx;
    uint64_t softmax;
    uint64_t pv_hmx;
    uint64_t o_acc;
    uint64_t total;
    uint32_t n_qk_hmx_calls;
    uint32_t n_pv_hmx_calls;
    uint32_t vtcm_bytes;
} qsa_stats_t;

/* ============================================================================
 * Variant (A): Current Production HVX FP32 (exact qsa_u8_dense_tile_worker)
 * ============================================================================ */
static void run_variant_a_hvx_f32(uint32_t pos_start, uint32_t batch_k, float scale,
                                  float out[BATCH_K][GQA_RATIO][HEAD_DIM],
                                  qsa_stats_t *st) {
    memset(st, 0, sizeof(*st));
    st->vtcm_bytes = 0u;
    const uint64_t t_all0 = rd_pcyc();

    const uint32_t n_tiles = (batch_k + 7u) >> 3;
    for (uint32_t tile = 0u; tile < n_tiles; tile++) {
        const uint32_t t0    = tile * 8u;
        const uint32_t q_cnt = (t0 + 8u <= batch_k) ? 8u : (batch_k - t0);
        const uint32_t pos0  = pos_start + t0;
        const uint32_t max_n_kv = pos0 + q_cnt;
        const uint32_t n_blks   = (max_n_kv + 3u) >> 2;

        memset(g_base_acc, 0, (size_t)q_cnt * 8u * 256u * sizeof(float));
        memset(g_base_ml,  0, (size_t)q_cnt * 128u * sizeof(float));
        for (uint32_t q = 0u; q < q_cnt; q++) {
            for (uint32_t h = 0u; h < 8u; h++) {
                g_base_ml[q][h]      = -FLT_MAX;
                g_base_ml[q][8u + h] = 0.0f;
            }
        }

        for (uint32_t b = 0u; b < n_blks; b++) {
            const uint32_t cell0 = b * 4u;
            const uint32_t c_union = (cell0 + 4u <= max_n_kv)
                                   ? 0xFu : ((1u << (max_n_kv - cell0)) - 1u);
            uint64_t c0 = rd_pcyc();
            for (uint32_t c = 0u; c < 4u; c++) {
                if (c_union & (1u << c)) {
                    const uint32_t p = cell0 + c;
                    float sk4[4], svh4[4];
                    for (uint32_t g = 0u; g < 4u; g++) {
                        sk4[g]  = f16_to_f32(g_kv_sk[p][g]);
                        svh4[g] = 0.5f * f16_to_f32(g_kv_sv[p][g]);
                    }
                    q4_hvx_dequant_i8_g64_256_v81(g_kv_k[p], sk4, g_base_k4[c]);
                    q4_hvx_dequant_v4_g64_256_v81(g_kv_v[p], svh4, g_v_center, g_base_v4[c]);
                }
            }
            uint64_t c1 = rd_pcyc();
            st->kv_prep += (c1 - c0);

            for (uint32_t q = 0u; q < q_cnt; q++) {
                const uint32_t n_kv_q = pos0 + q + 1u;
                if (cell0 >= n_kv_q) continue;
                const uint32_t cmask = (cell0 + 4u <= n_kv_q)
                                     ? 0xFu : ((1u << (n_kv_q - cell0)) - 1u);
                q4_hvx_qsa_gqa8_blk4_step_f32_v81(&g_q_heads[t0 + q][0][0],
                                                  &g_base_k4[0][0], &g_base_v4[0][0],
                                                  scale, cmask,
                                                  g_base_ml[q], &g_base_acc[q][0][0]);
            }
            uint64_t c2 = rd_pcyc();
            st->o_acc += (c2 - c1);
        }

        uint64_t cn0 = rd_pcyc();
        for (uint32_t q = 0u; q < q_cnt; q++) {
            for (uint32_t h = 0u; h < 8u; h++) {
                float ls = g_base_ml[q][8u + h];
                float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
                memcpy(out[t0 + q][h], g_base_acc[q][h], HEAD_DIM * sizeof(float));
                q4_hvx_vec_scale_f32_v81(out[t0 + q][h], inv_l, HEAD_DIM);
            }
        }
        st->softmax += (rd_pcyc() - cn0);
    }
    st->total = rd_pcyc() - t_all0;
}

/* ============================================================================
 * Shared Helpers for HMX FlashAttention Variants (B) and (C)
 * ============================================================================ */

/* Dequantize K8V4_G64 K[kv0..kv0+kv_cnt-1] -> FP16 scaled + pack 32 KiB K_crot (2x 16 KiB) */
static void prep_kv_k_f16_tile(uint32_t kv0, uint32_t kv_cnt, float scale,
                               uint8_t *k_crot_32k, uint8_t *kt_tmp_2k,
                               float sc_k_scaled[64]) {
    for (uint32_t j = 0u; j < kv_cnt; j++) {
        const uint32_t p = kv0 + j;
        float sk4[4];
        for (uint32_t g = 0u; g < 4u; g++) sk4[g] = f16_to_f32(g_kv_sk[p][g]);
        q4_hvx_dequant_i8_g64_256_v81(g_kv_k[p], sk4, g_k_f32_tile[j]);
        float sck = q4_hvx_f32_row_to_f16_scaled_v81(g_k_f32_tile[j], g_kv_f16_tile[j], HEAD_DIM);
        sc_k_scaled[j] = sck * scale;
    }
    for (uint32_t j = kv_cnt; j < 64u; j++) {
        memset(g_kv_f16_tile[j], 0, HEAD_DIM * sizeof(uint16_t));
        sc_k_scaled[j] = 0.0f;
    }
    /* Pack [64 x 256] FP16 -> 2 halves of [256 x 32] weight crotons (32 KiB total) */
    for (uint32_t half = 0u; half < 2u; half++) {
        const uint16_t *src_h = &g_kv_f16_tile[half * 32u][0];
        uint8_t *dst_h = k_crot_32k + half * 16384u;
        for (uint32_t kc = 0u; kc < 4u; kc++) {
            q4_hvx_pack_kt_32x64_crot_v81(src_h + kc * 64u, 512u,
                                          dst_h + kc * 4096u,
                                          dst_h + kc * 4096u + 2048u,
                                          kt_tmp_2k);
        }
    }
}

/* Dequantize K8V4_G64 V[kv0..kv0+kv_cnt-1] -> FP16 tile-scaled + pack 32 KiB V_crot (4x 8 KiB) */
static float prep_kv_v_f16_tile(uint32_t kv0, uint32_t kv_cnt, uint8_t *v_crot_32k) {
    for (uint32_t j = 0u; j < kv_cnt; j++) {
        const uint32_t p = kv0 + j;
        float svh4[4];
        for (uint32_t g = 0u; g < 4u; g++) svh4[g] = 0.5f * f16_to_f32(g_kv_sv[p][g]);
        q4_hvx_dequant_v4_g64_256_v81(g_kv_v[p], svh4, g_v_center, g_v_f32_tile[j]);
    }
    float amax = (kv_cnt > 0u) ? bs_hvx_amax_f32_v81(&g_v_f32_tile[0][0], kv_cnt * HEAD_DIM) : 0.0f;
    float sc_v = (amax > 1e-12f) ? (amax * 0.25f) : 1.0f;
    float inv_sc_v = 1.0f / sc_v;
    for (uint32_t j = 0u; j < kv_cnt; j++) {
        bs_hvx_f32_to_f16_scale_256_v81(g_v_f32_tile[j], g_kv_f16_tile[j], inv_sc_v);
    }
    for (uint32_t j = kv_cnt; j < 64u; j++) {
        memset(g_kv_f16_tile[j], 0, HEAD_DIM * sizeof(uint16_t));
    }
    /* Pack [64 x 256] FP16 -> 4 chunks of [64 x 64] weight crotons (32 KiB total) */
    for (uint32_t c = 0u; c < 4u; c++) {
        q4_hmx_pack_col_Kx64_hf_v81(&g_kv_f16_tile[0][c * 64u], v_crot_32k + c * 8192u, 64u, HEAD_DIM);
    }
    return sc_v;
}

/* Pack K8V4_G64 INT8 K[kv0..kv0+63] DIRECTLY into 16 KiB S8 HMX weight crotons + 4 KiB dual bias */
static void prep_kv_k_s8_tile(uint32_t kv0, float scale,
                              uint8_t *k_wgt_16k, uint8_t *k_bias_4k,
                              float sc_w_eff[4][64]) {
    const uint32_t inv_sh_bits = f32_to_u32(scale);
    for (uint32_t g = 0u; g < 4u; g++) {
        for (uint32_t half = 0u; half < 2u; half++) {
            const uint32_t j0 = kv0 + half * 32u;
            q4_hmx_pack_wgt_32x64_s8_strided_v81(&g_kv_k[j0][g * 64u], 256u,
                                                 k_wgt_16k + g * 4096u + half * 2048u,
                                                 g_sum_tmp, g_l1_tmp);
            for (uint32_t c = 0u; c < 32u; c++) {
                g_h32_tmp[c] = (uint32_t)g_kv_sk[j0 + c][g];
            }
            bs_hmx_fill_i8_bias_hilo_v81((uint32_t *)(k_bias_4k + g * 1024u + half * 512u),
                                         g_sum_tmp, g_l1_tmp,
                                         &sc_w_eff[g][half * 32u],
                                         g_h32_tmp, inv_sh_bits);
        }
    }
}

/* Online softmax over n_rows (32 or 64) x 64 KV tokens -> P_local in FP16 + alpha/beta */
static void run_online_softmax_rows(uint32_t n_rows, uint32_t q_pos0, uint32_t kv0, uint32_t kv_cnt,
                                    float scores[64][64], float *m_state, float *l_state,
                                    float *alpha_out, float *beta_out, uint16_t p_f16[64][64]) {
    const uint32_t no_mask = (kv0 + 63u <= q_pos0 && kv_cnt == 64u) ? 1u : 0u;
    for (uint32_t r = 0u; r < n_rows; r++) {
        const uint32_t q_pos = q_pos0 + (r >> 3);
        uint32_t valid = kv_cnt;
        if (!no_mask) {
            if (kv0 > q_pos) {
                alpha_out[r] = 1.0f;
                beta_out[r]  = 0.0f;
                memset(p_f16[r], 0, 64u * sizeof(uint16_t));
                continue;
            }
            uint32_t causal_lim = (q_pos - kv0) + 1u;
            if (causal_lim < valid) valid = causal_lim;
            for (uint32_t j = valid; j < 64u; j++) scores[r][j] = -1e30f;
        }
        float m_blk = bs_hvx_max64_f32_v81(scores[r]);
        float m_old = m_state[r];
        float m_new = (m_blk > m_old) ? m_blk : m_old;
        float alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
        float beta  = expf(m_blk - m_new);

        /* P_local[j] = exp(scores[j] - m_blk) -> max == 1.0f ALWAYS (0 FP16 underflow!) */
        q4_hvx_vit_exp_sub_max_32_v81(scores[r],        m_blk, g_p_f32_row);
        q4_hvx_vit_exp_sub_max_32_v81(scores[r] + 32u,  m_blk, g_p_f32_row + 32u);
        if (valid < 64u) {
            for (uint32_t j = valid; j < 64u; j++) g_p_f32_row[j] = 0.0f;
        }
        float l_blk = bs_hvx_sum64_f32_v81(g_p_f32_row);
        m_state[r]   = m_new;
        l_state[r]   = l_state[r] * alpha + beta * l_blk;
        alpha_out[r] = alpha;
        beta_out[r]  = beta;
        bs_hvx_f32_to_f16_64_v81(g_p_f32_row, p_f16[r]);
    }
}

static void init_hf_id_bias(uint8_t *bias_256b) {
    uint32_t *bw = (uint32_t *)bias_256b;
    for (uint32_t c = 0u; c < 32u; c++) {
        bw[c]       = 0x3C00u; /* FP16 1.0 */
        bw[32u + c] = 0u;      /* 0.0 bias */
    }
}

/* Detect Tools 21.0.04 hexagon-sim --mv81 (v81dgb_1) cvt.hf zeroing quirk vs live --mv75/silicon */
static int g_hf_sim_live = 1;
static int g_emul_hf_now = 0;

static int detect_hf_sim_live(uint8_t *vtcm) {
    uint16_t *pa = (uint16_t *)(vtcm + 0x24000u);
    uint16_t *pw = (uint16_t *)(vtcm + 0x24800u);
    uint16_t *po = (uint16_t *)(vtcm + 0x25000u);
    uint8_t  *pb = vtcm + 0x25800u;
    init_hf_id_bias(pb);
    for (uint32_t i = 0u; i < 1024u; i++) { pa[i] = 0x3C00u; pw[i] = 0x3C00u; po[i] = 0u; }
    q4_hmx_gemm_32xK_hf_v81(pa, pw, po, pb, 32u);
    return (po[0] == 0x5000u) ? 1 : 0;
}

static float g_f16_lut[65536];
static void init_f16_lut(void) {
    for (uint32_t h = 0u; h < 65536u; h++) g_f16_lut[h] = f16_to_f32((uint16_t)h);
}

/* Exact croton-level FP16 HMX model used ONLY in untimed parity pass when v81dgb_1 zeroes cvt.hf */
static void hmx_gemm_32xK_hf_exec(const void *act_vtcm, const void *wgt_vtcm,
                                  void *out_vtcm, const void *bias_vtcm, uint32_t k_dim) {
    if (!g_emul_hf_now) {
        q4_hmx_gemm_32xK_hf_v81(act_vtcm, wgt_vtcm, out_vtcm, bias_vtcm, k_dim);
        return;
    }
    const uint16_t *ac = (const uint16_t *)act_vtcm;
    const uint16_t *wc = (const uint16_t *)wgt_vtcm;
    uint16_t       *oc = (uint16_t *)out_vtcm;
    const uint32_t n_kb = k_dim >> 5;
    static float A[32][256], W[32][256];
    for (uint32_t kb = 0u; kb < n_kb; kb++) {
        const uint16_t *ab = ac + kb * 1024u;
        const uint16_t *wb = wc + kb * 1024u;
        const uint32_t k0 = kb * 32u;
        for (uint32_t rp = 0u; rp < 16u; rp++) {
            const uint16_t *ar = ab + rp * 64u;
            float *a0 = &A[rp * 2u][k0];
            float *a1 = &A[rp * 2u + 1u][k0];
            for (uint32_t k = 0u; k < 32u; k++) {
                a0[k] = g_f16_lut[ar[k * 2u]];
                a1[k] = g_f16_lut[ar[k * 2u + 1u]];
            }
        }
        for (uint32_t kp = 0u; kp < 16u; kp++) {
            const uint16_t *wr = wb + kp * 64u;
            const uint32_t kk = k0 + kp * 2u;
            for (uint32_t c = 0u; c < 32u; c++) {
                W[c][kk]      = g_f16_lut[wr[c * 2u]];
                W[c][kk + 1u] = g_f16_lut[wr[c * 2u + 1u]];
            }
        }
    }
    for (uint32_t r = 0u; r < 32u; r++) {
        const float *ar = A[r];
        uint16_t *orow = oc + (r >> 1) * 64u + (r & 1u);
        for (uint32_t c = 0u; c < 32u; c++) {
            const float *wc_r = W[c];
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint32_t k = 0u; k < k_dim; k += 4u) {
                acc0 += ar[k]      * wc_r[k];
                acc1 += ar[k + 1u] * wc_r[k + 1u];
                acc2 += ar[k + 2u] * wc_r[k + 2u];
                acc3 += ar[k + 3u] * wc_r[k + 3u];
            }
            orow[c * 2u] = f32_to_f16((acc0 + acc1) + (acc2 + acc3));
        }
    }
}

/* Execute 32-row FP16 P*V HMX + O_acc update (4 chunks of 64 dims) */
static void run_pv_32rows_hf(uint32_t n_rows_32, const uint16_t p_f16[32][64],
                             const uint8_t *v_crot_32k, const uint8_t *id_bias_256b,
                             uint8_t *p_crot_4k, uint8_t *o_out_4k, uint16_t *o_f16_16k,
                             float (*o_acc)[HEAD_DIM], const float *alpha_r, const float *beta_r,
                             float sc_v, qsa_stats_t *st) {
    uint64_t t0 = rd_pcyc();
    q4_hmx_pack_row_32xK_hf_v81(&p_f16[0][0], p_crot_4k, 64u);
    uint64_t t1 = rd_pcyc();
    for (uint32_t c = 0u; c < 4u; c++) {
        hmx_gemm_32xK_hf_exec(p_crot_4k, v_crot_32k + c * 8192u,        o_out_4k,        id_bias_256b, 64u);
        hmx_gemm_32xK_hf_exec(p_crot_4k, v_crot_32k + c * 8192u + 4096u, o_out_4k + 2048u, id_bias_256b, 64u);
        q4_hmx_unpack_out_32x64_hf_v81(o_out_4k, o_f16_16k + c * 64u, HEAD_DIM);
    }
    st->n_pv_hmx_calls += 8u;
    uint64_t t2 = rd_pcyc();
    st->softmax += (t1 - t0);
    st->pv_hmx  += (t2 - t1);

    for (uint32_t r = 0u; r < n_rows_32; r++) {
        float a = alpha_r[r];
        float b = beta_r[r];
        if (b == 0.0f) continue;
        if (a == 0.0f) {
            memset(o_acc[r], 0, HEAD_DIM * sizeof(float));
        } else if (a != 1.0f) {
            q4_hvx_vec_scale_f32_v81(o_acc[r], a, HEAD_DIM);
        }
        bs_hvx_f16_to_f32_scale_acc_256_v81(o_acc[r], o_f16_16k + r * HEAD_DIM, b * sc_v);
    }
    st->o_acc += (rd_pcyc() - t2);
}

/* ============================================================================
 * Variant (B1): HMX FP16 FlashAttention (32x64x256 per-tile, <= 192 KiB VTCM)
 * ============================================================================ */
static void run_variant_b1_hmx_fp16_pertile(uint8_t *vtcm, uint32_t pos_start, uint32_t batch_k,
                                            float scale, float out[BATCH_K][GQA_RATIO][HEAD_DIM],
                                            qsa_stats_t *st) {
    memset(st, 0, sizeof(*st));
    /* Strict <= 192 KiB VTCM Arena Layout (total = 170,240 B = 166.25 KiB!) */
    uint8_t  *q_crot_16k  = vtcm + 0x00000u; /*  16 KiB */
    uint8_t  *k_crot_32k  = vtcm + 0x04000u; /*  32 KiB */
    uint8_t  *v_crot_32k  = vtcm + 0x0C000u; /*  32 KiB */
    uint8_t  *p_crot_4k   = vtcm + 0x14000u; /*   4 KiB */
    uint8_t  *out_crot_4k = vtcm + 0x15000u; /*   4 KiB (S_out / O_out aliased) */
    uint8_t  *kt_tmp_2k   = vtcm + 0x16000u; /*   2 KiB */
    uint8_t  *zero_bias   = vtcm + 0x16800u; /* 256 B   */
    uint16_t *s_f16_4k    = (uint16_t *)(vtcm + 0x17000u); /*   4 KiB */
    uint16_t *o_f16_16k   = (uint16_t *)(vtcm + 0x18000u); /*  16 KiB */
    float    (*o_acc_32k)[HEAD_DIM] = (float (*)[HEAD_DIM])(vtcm + 0x1C000u); /* 32 KiB */
    st->vtcm_bytes = 0x24000u; /* 147,456 B = 144.0 KiB strictly <= 192 KiB! */
    init_hf_id_bias(zero_bias);

    const uint64_t t_all0 = rd_pcyc();
    const uint32_t n_qtiles = (batch_k + 3u) >> 2;
    for (uint32_t qt = 0u; qt < n_qtiles; qt++) {
        const uint32_t t0 = qt * 4u;
        const uint32_t q_cnt = (t0 + 4u <= batch_k) ? 4u : (batch_k - t0);
        const uint32_t n_rows = q_cnt * GQA_RATIO;
        const uint32_t pos0 = pos_start + t0;
        const uint32_t max_kv = pos0 + q_cnt;
        const uint32_t n_kvtiles = (max_kv + 63u) >> 6;

        uint64_t tq0 = rd_pcyc();
        float sc_q[32], m_st[32], l_st[32];
        for (uint32_t r = 0u; r < n_rows; r++) {
            sc_q[r] = q4_hvx_f32_row_to_f16_scaled_v81(g_q_heads[t0 + (r >> 3)][r & 7u], g_q_f16_32[r], HEAD_DIM);
            m_st[r] = -FLT_MAX;
            l_st[r] = 0.0f;
        }
        for (uint32_t r = n_rows; r < 32u; r++) {
            memset(g_q_f16_32[r], 0, HEAD_DIM * sizeof(uint16_t));
            sc_q[r] = 0.0f; m_st[r] = -FLT_MAX; l_st[r] = 0.0f;
        }
        q4_hmx_pack_row_32xK_hf_v81(&g_q_f16_32[0][0], q_crot_16k, HEAD_DIM);
        memset(o_acc_32k, 0, 32u * HEAD_DIM * sizeof(float));
        st->q_prep += (rd_pcyc() - tq0);

        for (uint32_t kt = 0u; kt < n_kvtiles; kt++) {
            const uint32_t kv0 = kt * 64u;
            const uint32_t kv_cnt = (kv0 + 64u <= max_kv) ? 64u : (max_kv - kv0);

            uint64_t tk0 = rd_pcyc();
            prep_kv_k_f16_tile(kv0, kv_cnt, scale, k_crot_32k, kt_tmp_2k, g_sc_k_tile);
            float sc_v = prep_kv_v_f16_tile(kv0, kv_cnt, v_crot_32k);
            uint64_t tk1 = rd_pcyc();
            st->kv_prep += (tk1 - tk0);

            /* Q * K^T (32 x 64 x 256) */
            hmx_gemm_32xK_hf_exec(q_crot_16k, k_crot_32k,          out_crot_4k,          zero_bias, HEAD_DIM);
            hmx_gemm_32xK_hf_exec(q_crot_16k, k_crot_32k + 16384u, out_crot_4k + 2048u,  zero_bias, HEAD_DIM);
            q4_hmx_unpack_out_32x64_hf_v81(out_crot_4k, s_f16_4k, 64u);
            st->n_qk_hmx_calls += 2u;
            for (uint32_t r = 0u; r < n_rows; r++) {
                q4_hvx_f16_unscale_64_v81(g_scores_64[r], s_f16_4k + r * 64u, g_sc_k_tile, sc_q[r], 0u);
            }
            uint64_t ts0 = rd_pcyc();
            st->qk_hmx += (ts0 - tk1);

            run_online_softmax_rows(n_rows, pos0, kv0, kv_cnt, g_scores_64, m_st, l_st,
                                    g_alpha_row, g_beta_row, g_p_f16_64);
            st->softmax += (rd_pcyc() - ts0);

            run_pv_32rows_hf(n_rows, (const uint16_t (*)[64])g_p_f16_64, v_crot_32k, zero_bias,
                             p_crot_4k, out_crot_4k, o_f16_16k, o_acc_32k,
                             g_alpha_row, g_beta_row, sc_v, st);
        }

        uint64_t tn0 = rd_pcyc();
        for (uint32_t r = 0u; r < n_rows; r++) {
            float inv_l = (l_st[r] > 0.0f) ? (1.0f / l_st[r]) : 0.0f;
            memcpy(out[t0 + (r >> 3)][r & 7u], o_acc_32k[r], HEAD_DIM * sizeof(float));
            q4_hvx_vec_scale_f32_v81(out[t0 + (r >> 3)][r & 7u], inv_l, HEAD_DIM);
        }
        st->o_acc += (rd_pcyc() - tn0);
    }
    st->total = rd_pcyc() - t_all0;
}

/* ============================================================================
 * Variant (B2): HMX FP16 FlashAttention — KV-Amortized (KV-outer, Q-inner)
 *   Unpacks & packs each 64-token KV tile ONCE across all 16 query tiles!
 *   VTCM = 112 KiB <= 192 KiB (O_acc in L2, 512 KiB).
 * ============================================================================ */
static void run_variant_b2_hmx_fp16_amort(uint8_t *vtcm, uint32_t pos_start, uint32_t batch_k,
                                          float scale, float out[BATCH_K][GQA_RATIO][HEAD_DIM],
                                          qsa_stats_t *st) {
    memset(st, 0, sizeof(*st));
    uint8_t  *q_crot_16k  = vtcm + 0x00000u; /*  16 KiB */
    uint8_t  *k_crot_32k  = vtcm + 0x04000u; /*  32 KiB */
    uint8_t  *v_crot_32k  = vtcm + 0x0C000u; /*  32 KiB */
    uint8_t  *p_crot_4k   = vtcm + 0x14000u; /*   4 KiB */
    uint8_t  *out_crot_4k = vtcm + 0x15000u; /*   4 KiB */
    uint8_t  *kt_tmp_2k   = vtcm + 0x16000u; /*   2 KiB */
    uint8_t  *zero_bias   = vtcm + 0x16800u; /* 256 B   */
    uint16_t *s_f16_4k    = (uint16_t *)(vtcm + 0x17000u); /*   4 KiB */
    uint16_t *o_f16_16k   = (uint16_t *)(vtcm + 0x18000u); /*  16 KiB */
    st->vtcm_bytes = 0x1C000u; /* 114,688 B = 112.0 KiB <= 192 KiB! */
    init_hf_id_bias(zero_bias);

    const uint64_t t_all0 = rd_pcyc();
    const uint32_t n_qtiles = (batch_k + 3u) >> 2;
    const uint32_t max_kv   = pos_start + batch_k;
    const uint32_t n_kvtiles = (max_kv + 63u) >> 6;

    /* Pre-pack all 16 Q tiles once into L2 (256 KiB total) */
    uint64_t tq0 = rd_pcyc();
    for (uint32_t qt = 0u; qt < n_qtiles; qt++) {
        const uint32_t t0 = qt * 4u;
        const uint32_t q_cnt = (t0 + 4u <= batch_k) ? 4u : (batch_k - t0);
        const uint32_t n_rows = q_cnt * GQA_RATIO;
        for (uint32_t r = 0u; r < n_rows; r++) {
            uint32_t gr = qt * 32u + r;
            g_sc_q_l2[gr] = q4_hvx_f32_row_to_f16_scaled_v81(g_q_heads[t0 + (r >> 3)][r & 7u], g_q_f16_32[r], HEAD_DIM);
            g_m_l2[gr] = -FLT_MAX;
            g_l_l2[gr] = 0.0f;
        }
        for (uint32_t r = n_rows; r < 32u; r++) memset(g_q_f16_32[r], 0, HEAD_DIM * sizeof(uint16_t));
        q4_hmx_pack_row_32xK_hf_v81(&g_q_f16_32[0][0], g_q_crot_f16_l2[qt], HEAD_DIM);
    }
    memset(g_o_acc_l2, 0, (size_t)batch_k * GQA_RATIO * HEAD_DIM * sizeof(float));
    st->q_prep += (rd_pcyc() - tq0);

    for (uint32_t kt = 0u; kt < n_kvtiles; kt++) {
        const uint32_t kv0 = kt * 64u;
        const uint32_t kv_cnt = (kv0 + 64u <= max_kv) ? 64u : (max_kv - kv0);

        uint64_t tk0 = rd_pcyc();
        prep_kv_k_f16_tile(kv0, kv_cnt, scale, k_crot_32k, kt_tmp_2k, g_sc_k_tile);
        float sc_v = prep_kv_v_f16_tile(kv0, kv_cnt, v_crot_32k);
        st->kv_prep += (rd_pcyc() - tk0);

        for (uint32_t qt = 0u; qt < n_qtiles; qt++) {
            const uint32_t t0 = qt * 4u;
            const uint32_t q_cnt = (t0 + 4u <= batch_k) ? 4u : (batch_k - t0);
            const uint32_t n_rows = q_cnt * GQA_RATIO;
            const uint32_t pos0 = pos_start + t0;
            if (kv0 >= pos0 + q_cnt) continue;

            uint64_t t1 = rd_pcyc();
            q4_hvx_memcpy_128b_v81(q_crot_16k, g_q_crot_f16_l2[qt], 128u);
            hmx_gemm_32xK_hf_exec(q_crot_16k, k_crot_32k,          out_crot_4k,         zero_bias, HEAD_DIM);
            hmx_gemm_32xK_hf_exec(q_crot_16k, k_crot_32k + 16384u, out_crot_4k + 2048u, zero_bias, HEAD_DIM);
            q4_hmx_unpack_out_32x64_hf_v81(out_crot_4k, s_f16_4k, 64u);
            st->n_qk_hmx_calls += 2u;
            for (uint32_t r = 0u; r < n_rows; r++) {
                q4_hvx_f16_unscale_64_v81(g_scores_64[r], s_f16_4k + r * 64u, g_sc_k_tile, g_sc_q_l2[qt * 32u + r], 0u);
            }
            uint64_t ts0 = rd_pcyc();
            st->qk_hmx += (ts0 - t1);

            run_online_softmax_rows(n_rows, pos0, kv0, kv_cnt, g_scores_64,
                                    &g_m_l2[qt * 32u], &g_l_l2[qt * 32u],
                                    g_alpha_row, g_beta_row, g_p_f16_64);
            st->softmax += (rd_pcyc() - ts0);

            run_pv_32rows_hf(n_rows, (const uint16_t (*)[64])g_p_f16_64, v_crot_32k, zero_bias,
                             p_crot_4k, out_crot_4k, o_f16_16k, &g_o_acc_l2[qt * 32u],
                             g_alpha_row, g_beta_row, sc_v, st);
        }
    }

    uint64_t tn0 = rd_pcyc();
    for (uint32_t q = 0u; q < batch_k; q++) {
        for (uint32_t h = 0u; h < GQA_RATIO; h++) {
            uint32_t gr = q * GQA_RATIO + h;
            float inv_l = (g_l_l2[gr] > 0.0f) ? (1.0f / g_l_l2[gr]) : 0.0f;
            memcpy(out[q][h], g_o_acc_l2[gr], HEAD_DIM * sizeof(float));
            q4_hvx_vec_scale_f32_v81(out[q][h], inv_l, HEAD_DIM);
        }
    }
    st->o_acc += (rd_pcyc() - tn0);
    st->total = rd_pcyc() - t_all0;
}

/* ============================================================================
 * Variant (C1/C2/C2-hi8): Hybrid HMX U8xS8 (Q*K^T directly on INT8 K!) + FP16 (P*V)
 *   64-row (8q x 8h) tiles -> 8 tiles cover all K=64 queries!
 *   ZERO FP16 K dequantization!
 *   VTCM = 128 KiB (exact16) or 112 KiB (hi8) <= 192 KiB!
 * ============================================================================ */
static void run_qk_u8s8_64rows(const uint8_t *q_u8_crot_16k, const uint8_t *k_wgt_16k,
                               const uint8_t *k_bias_4k, uint8_t *s_out_32k,
                               const float sc_w_eff[4][64], const float (*sx_q_64)[4],
                               uint32_t n_rows, int use_hi8, float scores[64][64],
                               qsa_stats_t *st) {
    if (use_hi8) {
        bs_hmx_gemm_64x64_g64_u8s8_hi8_dual_v81(q_u8_crot_16k, k_wgt_16k, s_out_32k, k_bias_4k, 4u);
    } else {
        bs_hmx_gemm_64x64_g64_u8s8_dual_v81(q_u8_crot_16k, k_wgt_16k, s_out_32k, k_bias_4k, 4u);
    }
    st->n_qk_hmx_calls += 8u; /* 4 groups x 2 halves of 64x64x32 U8xS8 */

    const uint32_t n_quads = (n_rows + 3u) >> 2;
    const uint32_t half_off = use_hi8 ? 2048u : 4096u;
    for (uint32_t q = 0u; q < n_quads; q++) {
        const uint32_t r0 = q * 4u;
        const float *sx_ptrs[4] = { sx_q_64[r0], sx_q_64[r0 + 1u], sx_q_64[r0 + 2u], sx_q_64[r0 + 3u] };
        float *yL[4] = {
            (r0 + 0u < n_rows) ? &scores[r0 + 0u][0] : NULL,
            (r0 + 1u < n_rows) ? &scores[r0 + 1u][0] : NULL,
            (r0 + 2u < n_rows) ? &scores[r0 + 2u][0] : NULL,
            (r0 + 3u < n_rows) ? &scores[r0 + 3u][0] : NULL
        };
        float *yR[4] = {
            (r0 + 0u < n_rows) ? &scores[r0 + 0u][32] : NULL,
            (r0 + 1u < n_rows) ? &scores[r0 + 1u][32] : NULL,
            (r0 + 2u < n_rows) ? &scores[r0 + 2u][32] : NULL,
            (r0 + 3u < n_rows) ? &scores[r0 + 3u][32] : NULL
        };
        if (use_hi8) {
            bs_hmx_epi_u8s8_hi8_quad_half_f32_v81(s_out_32k + q * 128u,            &sc_w_eff[0][0],  sx_ptrs, yL, 4u);
            bs_hmx_epi_u8s8_hi8_quad_half_f32_v81(s_out_32k + half_off + q * 128u, &sc_w_eff[0][32], sx_ptrs, yR, 4u);
        } else {
            bs_hmx_epi_u8s8_quad_half_f32_v81(s_out_32k + q * 128u,            &sc_w_eff[0][0],  sx_ptrs, yL, 4u);
            bs_hmx_epi_u8s8_quad_half_f32_v81(s_out_32k + half_off + q * 128u, &sc_w_eff[0][32], sx_ptrs, yR, 4u);
        }
    }
}

static void run_variant_c_hybrid(uint8_t *vtcm, uint32_t pos_start, uint32_t batch_k,
                                 float scale, int kv_amort, int use_hi8,
                                 float out[BATCH_K][GQA_RATIO][HEAD_DIM],
                                 qsa_stats_t *st) {
    memset(st, 0, sizeof(*st));
    /* Strict <= 192 KiB VTCM Arena Layout */
    uint8_t  *q_u8_crot_16k = vtcm + 0x00000u; /*  16 KiB (64 rows x 256 D U8!) */
    uint8_t  *k_wgt_16k     = vtcm + 0x04000u; /*  16 KiB (4 groups x 4 KiB S8!) */
    uint8_t  *v_crot_32k    = vtcm + 0x08000u; /*  32 KiB (4 chunks x 8 KiB FP16) */
    uint8_t  *s_out_32k     = vtcm + 0x10000u; /*  32 KiB (exact16; 16 KiB for hi8) */
    uint8_t  *k_bias_4k     = vtcm + 0x18000u; /*   4 KiB */
    uint8_t  *p_crot_4k     = vtcm + 0x19000u; /*   4 KiB */
    uint8_t  *o_out_4k      = vtcm + 0x1A000u; /*   4 KiB */
    uint8_t  *zero_bias     = vtcm + 0x1B000u; /* 256 B   */
    uint16_t *o_f16_16k     = (uint16_t *)(vtcm + 0x1C000u); /* 16 KiB */
    st->vtcm_bytes = use_hi8 ? 0x1C000u : 0x20000u; /* 112 KiB (hi8) / 128 KiB (exact16) <= 192 KiB! */
    init_hf_id_bias(zero_bias);

    const uint64_t t_all0 = rd_pcyc();
    const uint32_t n_qtiles = (batch_k + 7u) >> 3; /* 8 tiles of 64 rows (8q x 8h) */
    const uint32_t max_kv   = pos_start + batch_k;
    const uint32_t n_kvtiles = (max_kv + 63u) >> 6;

    /* Quantize & pack Q tiles (U8 >= 1 clamp, NG-ISA-12 safe) */
    uint64_t tq0 = rd_pcyc();
    for (uint32_t qt = 0u; qt < n_qtiles; qt++) {
        const uint32_t t0 = qt * 8u;
        const uint32_t q_cnt = (t0 + 8u <= batch_k) ? 8u : (batch_k - t0);
        const uint32_t n_rows = q_cnt * GQA_RATIO;
        for (uint32_t r = 0u; r < n_rows; r++) {
            uint32_t gr = qt * 64u + r;
            bs_hmx_quant_act_u8_row_v81(g_q_heads[t0 + (r >> 3)][r & 7u], 4u, g_q_u8_64[r], g_sx_q_l2[gr]);
            g_m_l2[gr] = -FLT_MAX;
            g_l_l2[gr] = 0.0f;
        }
        for (uint32_t r = n_rows; r < 64u; r++) {
            bs_hmx_quant_act_u8_row_v81(NULL, 4u, g_q_u8_64[r], g_sx_q_l2[qt * 64u + r]);
        }
        bs_hmx_pack_act_64xK_u8_v81(&g_q_u8_64[0][0], g_q_crot_u8_l2[qt], HEAD_DIM);
    }
    memset(g_o_acc_l2, 0, (size_t)batch_k * GQA_RATIO * HEAD_DIM * sizeof(float));
    st->q_prep += (rd_pcyc() - tq0);

    if (kv_amort) {
        for (uint32_t kt = 0u; kt < n_kvtiles; kt++) {
            const uint32_t kv0 = kt * 64u;
            const uint32_t kv_cnt = (kv0 + 64u <= max_kv) ? 64u : (max_kv - kv0);

            uint64_t tk0 = rd_pcyc();
            prep_kv_k_s8_tile(kv0, scale, k_wgt_16k, k_bias_4k, g_sc_w_eff);
            float sc_v = prep_kv_v_f16_tile(kv0, kv_cnt, v_crot_32k);
            st->kv_prep += (rd_pcyc() - tk0);

            for (uint32_t qt = 0u; qt < n_qtiles; qt++) {
                const uint32_t t0 = qt * 8u;
                const uint32_t q_cnt = (t0 + 8u <= batch_k) ? 8u : (batch_k - t0);
                const uint32_t n_rows = q_cnt * GQA_RATIO;
                const uint32_t pos0 = pos_start + t0;
                if (kv0 >= pos0 + q_cnt) continue;

                uint64_t t1 = rd_pcyc();
                q4_hvx_memcpy_128b_v81(q_u8_crot_16k, g_q_crot_u8_l2[qt], 128u);
                run_qk_u8s8_64rows(q_u8_crot_16k, k_wgt_16k, k_bias_4k, s_out_32k,
                                   g_sc_w_eff, &g_sx_q_l2[qt * 64u], n_rows, use_hi8, g_scores_64, st);
                uint64_t ts0 = rd_pcyc();
                st->qk_hmx += (ts0 - t1);

                run_online_softmax_rows(n_rows, pos0, kv0, kv_cnt, g_scores_64,
                                        &g_m_l2[qt * 64u], &g_l_l2[qt * 64u],
                                        g_alpha_row, g_beta_row, g_p_f16_64);
                st->softmax += (rd_pcyc() - ts0);

                /* Two 32-row FP16 P*V halves reusing the same V_crot_32k */
                uint32_t r_lo = (n_rows <= 32u) ? n_rows : 32u;
                run_pv_32rows_hf(r_lo, (const uint16_t (*)[64])&g_p_f16_64[0][0], v_crot_32k, zero_bias,
                                 p_crot_4k, o_out_4k, o_f16_16k, &g_o_acc_l2[qt * 64u],
                                 &g_alpha_row[0], &g_beta_row[0], sc_v, st);
                if (n_rows > 32u) {
                    run_pv_32rows_hf(n_rows - 32u, (const uint16_t (*)[64])&g_p_f16_64[32][0], v_crot_32k, zero_bias,
                                     p_crot_4k, o_out_4k, o_f16_16k, &g_o_acc_l2[qt * 64u + 32u],
                                     &g_alpha_row[32], &g_beta_row[32], sc_v, st);
                }
            }
        }
    } else {
        /* Per-tile (Q-outer, KV-inner: 8 independent 64-row query tiles) */
        for (uint32_t qt = 0u; qt < n_qtiles; qt++) {
            const uint32_t t0 = qt * 8u;
            const uint32_t q_cnt = (t0 + 8u <= batch_k) ? 8u : (batch_k - t0);
            const uint32_t n_rows = q_cnt * GQA_RATIO;
            const uint32_t pos0 = pos_start + t0;
            const uint32_t max_kv_q = pos0 + q_cnt;
            const uint32_t n_kv_q = (max_kv_q + 63u) >> 6;
            memcpy(q_u8_crot_16k, g_q_crot_u8_l2[qt], 16384u);

            for (uint32_t kt = 0u; kt < n_kv_q; kt++) {
                const uint32_t kv0 = kt * 64u;
                const uint32_t kv_cnt = (kv0 + 64u <= max_kv_q) ? 64u : (max_kv_q - kv0);

                uint64_t tk0 = rd_pcyc();
                prep_kv_k_s8_tile(kv0, scale, k_wgt_16k, k_bias_4k, g_sc_w_eff);
                float sc_v = prep_kv_v_f16_tile(kv0, kv_cnt, v_crot_32k);
                uint64_t tk1 = rd_pcyc();
                st->kv_prep += (tk1 - tk0);

                run_qk_u8s8_64rows(q_u8_crot_16k, k_wgt_16k, k_bias_4k, s_out_32k,
                                   g_sc_w_eff, &g_sx_q_l2[qt * 64u], n_rows, use_hi8, g_scores_64, st);
                uint64_t ts0 = rd_pcyc();
                st->qk_hmx += (ts0 - tk1);

                run_online_softmax_rows(n_rows, pos0, kv0, kv_cnt, g_scores_64,
                                        &g_m_l2[qt * 64u], &g_l_l2[qt * 64u],
                                        g_alpha_row, g_beta_row, g_p_f16_64);
                st->softmax += (rd_pcyc() - ts0);

                uint32_t r_lo = (n_rows <= 32u) ? n_rows : 32u;
                run_pv_32rows_hf(r_lo, (const uint16_t (*)[64])&g_p_f16_64[0][0], v_crot_32k, zero_bias,
                                 p_crot_4k, o_out_4k, o_f16_16k, &g_o_acc_l2[qt * 64u],
                                 &g_alpha_row[0], &g_beta_row[0], sc_v, st);
                if (n_rows > 32u) {
                    run_pv_32rows_hf(n_rows - 32u, (const uint16_t (*)[64])&g_p_f16_64[32][0], v_crot_32k, zero_bias,
                                     p_crot_4k, o_out_4k, o_f16_16k, &g_o_acc_l2[qt * 64u + 32u],
                                     &g_alpha_row[32], &g_beta_row[32], sc_v, st);
                }
            }
        }
    }

    uint64_t tn0 = rd_pcyc();
    for (uint32_t q = 0u; q < batch_k; q++) {
        for (uint32_t h = 0u; h < GQA_RATIO; h++) {
            uint32_t gr = q * GQA_RATIO + h;
            float inv_l = (g_l_l2[gr] > 0.0f) ? (1.0f / g_l_l2[gr]) : 0.0f;
            memcpy(out[q][h], g_o_acc_l2[gr], HEAD_DIM * sizeof(float));
            q4_hvx_vec_scale_f32_v81(out[q][h], inv_l, HEAD_DIM);
        }
    }
    st->o_acc += (rd_pcyc() - tn0);
    st->total = rd_pcyc() - t_all0;
}

static void print_row(const char *tag, const qsa_stats_t *st, uint64_t base_total,
                      parity_t p_ref, parity_t p_base) {
    double spd = (st->total > 0ULL) ? ((double)base_total / (double)st->total) : 0.0;
    printf("%-14s | total=%9llu (%5.2fx) | q=%6llu kv=%8llu qk=%7llu sm=%7llu pv=%7llu oa=%8llu | "
           "vtcm=%5.1fK | vs_f64: cos=%.6f max=%.2e | vs_base: cos=%.6f max=%.2e | hmx=(%lu+%lu)\n",
           tag, (unsigned long long)st->total, spd,
           (unsigned long long)st->q_prep, (unsigned long long)st->kv_prep,
           (unsigned long long)st->qk_hmx, (unsigned long long)st->softmax,
           (unsigned long long)st->pv_hmx, (unsigned long long)st->o_acc,
           (double)st->vtcm_bytes / 1024.0,
           p_ref.cos_sim, p_ref.max_abs, p_base.cos_sim, p_base.max_abs,
           (unsigned long)st->n_qk_hmx_calls, (unsigned long)st->n_pv_hmx_calls);
    fflush(stdout);
}

/* Fast FP64 reference on a strided subset of queries (every q_step tokens) for fast sim */
static parity_t eval_subset_fp64(uint32_t pos_start, uint32_t batch_k, uint32_t q_step, float scale,
                                 const float got[BATCH_K][GQA_RATIO][HEAD_DIM]) {
    static double scores[MAX_KV_CAP];
    static float K_ref[MAX_KV_CAP][HEAD_DIM];
    static float V_ref[MAX_KV_CAP][HEAD_DIM];
    static int cache_pos_start = -1;
    const uint32_t max_kv = pos_start + batch_k;
    if (cache_pos_start != (int)pos_start) {
        for (uint32_t p = 0u; p < max_kv; p++) {
            for (uint32_t g = 0u; g < 4u; g++) {
                float sk = f16_to_f32(g_kv_sk[p][g]);
                float svh = 0.5f * f16_to_f32(g_kv_sv[p][g]);
                for (uint32_t i = 0u; i < 64u; i++) {
                    K_ref[p][g * 64u + i] = (float)g_kv_k[p][g * 64u + i] * sk;
                }
                for (uint32_t i = 0u; i < 32u; i++) {
                    uint8_t b = g_kv_v[p][g * 32u + i];
                    int32_t q0 = (int32_t)(b & 0x0Fu);
                    int32_t q1 = (int32_t)(b >> 4);
                    uint32_t i0 = g * 64u + 2u * i;
                    V_ref[p][i0]      = (float)(2 * q0 - 15) * svh + g_v_center[i0];
                    V_ref[p][i0 + 1u] = (float)(2 * q1 - 15) * svh + g_v_center[i0 + 1u];
                }
            }
        }
        cache_pos_start = (int)pos_start;
    }

    double dot = 0.0, nr = 0.0, ng = 0.0, max_e = 0.0, sq = 0.0;
    uint32_t cnt = 0u;
    for (uint32_t q = 0u; q < batch_k; q += q_step) {
        const uint32_t n_kv = pos_start + q + 1u;
        for (uint32_t h = 0u; h < GQA_RATIO; h++) {
            const float *qh = g_q_heads[q][h];
            double m = -1e300;
            for (uint32_t p = 0u; p < n_kv; p++) {
                double dsum = 0.0;
                for (uint32_t d = 0u; d < HEAD_DIM; d++) dsum += (double)qh[d] * (double)K_ref[p][d];
                double s = dsum * (double)scale;
                scores[p] = s;
                if (s > m) m = s;
            }
            double acc[HEAD_DIM];
            memset(acc, 0, sizeof(acc));
            double l = 0.0;
            for (uint32_t p = 0u; p < n_kv; p++) {
                double w = exp(scores[p] - m);
                l += w;
                for (uint32_t d = 0u; d < HEAD_DIM; d++) acc[d] += w * (double)V_ref[p][d];
            }
            double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            for (uint32_t d = 0u; d < HEAD_DIM; d++) {
                double a = acc[d] * inv_l;
                double b = (double)got[q][h][d];
                dot += a * b; nr += a * a; ng += b * b;
                double e = fabs(a - b);
                if (e > max_e) max_e = e;
                sq += e * e;
                cnt++;
            }
        }
    }
    parity_t p;
    p.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / sqrt(nr * ng)) : 0.0;
    p.max_abs = max_e;
    p.rmse    = (cnt > 0u) ? sqrt(sq / (double)cnt) : 0.0;
    return p;
}

int main(void) {
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    uint32_t vb = __rdcfg(__vtcm_base);
    uint8_t *vtcm = (uint8_t *)0x20000000u;
    add_translation_fixed(2, vtcm, (void *)(uint32_t)((uint64_t)vb << 16), 4, 7);
    __asm__ volatile("r0 = ssr; r0 = setbit(r0, #26); ssr = r0; isync" ::: "r0");

    init_f16_lut();
    g_hf_sim_live = detect_hf_sim_live(vtcm);
    const float scale = 1.0f / 16.0f; /* 1 / sqrt(256) */

    printf("=======================================================================================================\n");
    printf("GATE BS-S2: HMX QSA FlashAttention vs HVX FP32 on exact K8V4_G64 (1 KV head = 8 GQA heads, D=256)\n");
    printf("  cvt.hf sim status: %s\n", g_hf_sim_live ? "LIVE native HMX FP16" : "v81dgb_1 cvt.hf=0 quirk (timed=real HMX, parity=croton-exact FP16)");
    printf("=======================================================================================================\n");

    /* ---- Edge Test 1: Steep causal lower triangle (pos_start=0..63, seq_len=64) ---- */
    generate_qsa_k8v4_data(64u, 0x10203040u);
    run_reference_fp64(0u, 8u, scale, g_out_ref); /* first 8 queries = 64 rows, exact causal pos=0..7! */
    const uint32_t n_edge = 8u * GQA_RATIO * HEAD_DIM;
    qsa_stats_t st_e;
    g_emul_hf_now = 0;
    run_variant_a_hvx_f32(0u, 8u, scale, g_out_base, &st_e);
    parity_t pe_a = check_parity(&g_out_ref[0][0][0], &g_out_base[0][0][0], n_edge);

    g_emul_hf_now = g_hf_sim_live ? 0 : 1;
    run_variant_b2_hmx_fp16_amort(vtcm, 0u, 8u, scale, g_out_test, &st_e);
    parity_t pe_b2 = check_parity(&g_out_ref[0][0][0], &g_out_test[0][0][0], n_edge);
    run_variant_c_hybrid(vtcm, 0u, 8u, scale, 1, 0, g_out_test, &st_e);
    parity_t pe_c2 = check_parity(&g_out_ref[0][0][0], &g_out_test[0][0][0], n_edge);
    run_variant_c_hybrid(vtcm, 0u, 8u, scale, 1, 1, g_out_test, &st_e);
    parity_t pe_c2h = check_parity(&g_out_ref[0][0][0], &g_out_test[0][0][0], n_edge);
    printf("[CAUSAL_EDGE pos=0..7]  A_hvx: cos=%.7f max=%.2e | B2_fp16: cos=%.7f max=%.2e | C2_u8s8: cos=%.7f max=%.2e | C2_hi8: cos=%.7f max=%.2e\n",
           pe_a.cos_sim, pe_a.max_abs, pe_b2.cos_sim, pe_b2.max_abs,
           pe_c2.cos_sim, pe_c2.max_abs, pe_c2h.cos_sim, pe_c2h.max_abs);

    /* ---- Main Benchmark: seq_len = 2000, pos_start = 1936, K = 64 ---- */
    generate_qsa_k8v4_data(2000u, 0xCAFEBABEu);

    qsa_stats_t st_a, st_b1, st_b2, st_c1, st_c2, st_c2h, st_tmp;
    g_emul_hf_now = 0; /* PURE TIMED PASS: 100% REAL HMX INSTRUCTIONS, ZERO EMULATION! */
    run_variant_a_hvx_f32(1936u, BATCH_K, scale, g_out_base, &st_a);
    parity_t pa_ref  = eval_subset_fp64(1936u, 8u, 2u, scale, g_out_base);
    parity_t pa_self = { 1.0, 0.0, 0.0 };

    printf("\n[MAIN BENCH: seq_len=2000, pos_start=1936..1999, K=64, 1 KV head (512 Q rows x 256 D)]\n");
    print_row("A_HVX_F32", &st_a, st_a.total, pa_ref, pa_self);

    /* When v81dgb_1 zeroes cvt.hf, verify parity on 4 queries (32 rows x 256 D = 8,192 outputs
     * over ALL 32 KV tiles of seq_len=2000) to avoid slow scalar emulation on all 16 Q tiles. */
    const uint32_t par_k = g_hf_sim_live ? BATCH_K : 4u;
    const uint32_t par_n = par_k * GQA_RATIO * HEAD_DIM;

    run_variant_b1_hmx_fp16_pertile(vtcm, 1936u, BATCH_K, scale, g_out_test, &st_b1);
    run_variant_b2_hmx_fp16_amort(vtcm, 1936u, BATCH_K, scale, g_out_test, &st_b2);
    if (!g_hf_sim_live) {
        g_emul_hf_now = 1;
        run_variant_b2_hmx_fp16_amort(vtcm, 1936u, par_k, scale, g_out_test, &st_tmp);
        g_emul_hf_now = 0;
    }
    parity_t pb_ref  = eval_subset_fp64(1936u, 4u, 1u, scale, g_out_test);
    parity_t pb_base = check_parity(&g_out_base[0][0][0], &g_out_test[0][0][0], par_n);
    print_row("B1_HMX_F16_PT", &st_b1, st_a.total, pb_ref, pb_base);
    print_row("B2_HMX_F16_AM", &st_b2, st_a.total, pb_ref, pb_base);

    run_variant_c_hybrid(vtcm, 1936u, BATCH_K, scale, 0, 0, g_out_test, &st_c1);
    run_variant_c_hybrid(vtcm, 1936u, BATCH_K, scale, 1, 0, g_out_test, &st_c2);
    if (!g_hf_sim_live) {
        g_emul_hf_now = 1;
        run_variant_c_hybrid(vtcm, 1936u, par_k, scale, 1, 0, g_out_test, &st_tmp);
        g_emul_hf_now = 0;
    }
    parity_t pc_ref  = eval_subset_fp64(1936u, 4u, 1u, scale, g_out_test);
    parity_t pc_base = check_parity(&g_out_base[0][0][0], &g_out_test[0][0][0], par_n);
    print_row("C1_HYB_U8_PT", &st_c1, st_a.total, pc_ref, pc_base);
    print_row("C2_HYB_U8_AM", &st_c2, st_a.total, pc_ref, pc_base);

    run_variant_c_hybrid(vtcm, 1936u, BATCH_K, scale, 1, 1, g_out_test, &st_c2h);
    if (!g_hf_sim_live) {
        g_emul_hf_now = 1;
        run_variant_c_hybrid(vtcm, 1936u, par_k, scale, 1, 1, g_out_test, &st_tmp);
        g_emul_hf_now = 0;
    }
    parity_t pch_ref  = eval_subset_fp64(1936u, 4u, 1u, scale, g_out_test);
    parity_t pch_base = check_parity(&g_out_base[0][0][0], &g_out_test[0][0][0], par_n);
    print_row("C2_HYB_HI8_AM", &st_c2h, st_a.total, pch_ref, pch_base);

    printf("\n[SILICON_HMX_CHECK] B2: %lu QK_FP16(K=256) + %lu PV_FP16(K=64) => HMX_MAC_only ~ %.0f core-pcyc (%.2f%% of B2)\n",
           (unsigned long)st_b2.n_qk_hmx_calls, (unsigned long)st_b2.n_pv_hmx_calls,
           (double)st_b2.n_qk_hmx_calls * 40.4 + (double)st_b2.n_pv_hmx_calls * 10.1,
           100.0 * ((double)st_b2.n_qk_hmx_calls * 40.4 + (double)st_b2.n_pv_hmx_calls * 10.1) / (double)st_b2.total);
    printf("[SILICON_HMX_CHECK] C2: %lu QK_U8S8(K=64)  + %lu PV_FP16(K=64) => HMX_MAC_only ~ %.0f core-pcyc (%.2f%% of C2)\n",
           (unsigned long)st_c2.n_qk_hmx_calls, (unsigned long)st_c2.n_pv_hmx_calls,
           (double)st_c2.n_qk_hmx_calls * 10.1 + (double)st_c2.n_pv_hmx_calls * 10.1,
           100.0 * ((double)st_c2.n_qk_hmx_calls * 10.1 + (double)st_c2.n_pv_hmx_calls * 10.1) / (double)st_c2.total);

    return 0;
}
