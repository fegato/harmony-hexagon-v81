/*
 * test_fitq2_sim.c — Standalone Rule-1 Hexagon v81 simulator parity & cycle-gate
 * benchmark for FITQ 2.0.0 candidate codes (fq1p5, fq2, fq2p5, fq3, fq4), FP32
 * s_row epilogue, and block-128 dynamic A8 accumulation vs shipped FITQ 1.0
 * baselines (t2, t2p5, t3, t4).
 *
 * Strictly standalone under dsp/tests_sim/ (zero changes to production engine).
 * Verifies 0-ULP bit-exact integer parity (max_abs_i32 == 0) against an
 * independent C99 scalar FITQ 2.0 reference decoder (matching check_spec_20.py)
 * across deterministic tiles and edge cases (kt=0, kt=1, kt=8), then records
 * exact Hexagon v81 simulator pcycles on full 512x2048 (kt=128) expert GEMV/GEMM.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_sim_timer.h>

#include "q4_fitq_v81.h"

/* Standalone FITQ 2.0 prototype assembly entry points (hvx_fitq2_gate_v81.S) */
extern void fitq2_hvx_fq1p5_tile32_k1_v81(const uint32_t *tiles, const int8_t *a_s8,
                                          int32_t *acc_out, uint32_t n_ktiles);
extern void fitq2_hvx_fq1p5_tile32_k4_v81(const uint32_t *tiles, const int8_t *a_s8_4,
                                          uint32_t a_stride, int32_t *acc_out_4, uint32_t n_ktiles);
extern void fitq2_hvx_fq2_tile32_k1_v81(const uint32_t *tiles, const int8_t *a_s8,
                                        int32_t *acc_out, uint32_t n_ktiles);
extern void fitq2_hvx_fq2_tile32_k4_v81(const uint32_t *tiles, const int8_t *a_s8_4,
                                        uint32_t a_stride, int32_t *acc_out_4, uint32_t n_ktiles);
extern void fitq2_hvx_fq2p5_tile32_k1_v81(const uint32_t *tiles, const int8_t *a_s8,
                                          int32_t *acc_out, uint32_t n_ktiles);
extern void fitq2_hvx_fq3_tile32_k1_v81(const uint32_t *tiles, const int8_t *a_s8,
                                        int32_t *acc_out, uint32_t n_ktiles);
extern void fitq2_hvx_fq3_tile32_k4_v81(const uint32_t *tiles, const int8_t *a_s8_4,
                                        uint32_t a_stride, int32_t *acc_out_4, uint32_t n_ktiles);
extern void fitq2_hvx_epilogue_f32_512_v81(const int32_t *acc_swz, const float *s_row_f32,
                                           float scale_mul, int32_t bias_q, float bias_r,
                                           float *y_out);
extern void fitq2_hvx_quant_blk128_i8_sum_v81(const float *x, uint32_t n_blocks,
                                              int8_t *q_out, float *scale_out,
                                              int32_t *sum_a_out);
extern void fitq2_hvx_blk128_accum_512_v81(float *y_swz, const int32_t *acc_swz,
                                           float scale_b, float bias_b, uint32_t is_first);
extern void fitq2_hvx_blk128_finish_f32_512_v81(const float *y_swz, const float *s_row_f32,
                                                float unit_f32, float *y_out);

/* Shipped FITQ 1.0 whole-token quantizer (hvx_elem_v81.S) */
extern void q4_hvx_quant_vec_i8_sum_asm_v81(const float *x, uint32_t K, int8_t *q_out,
                                            float *scale_out, int32_t *sum_a_out);

/* =========================================================================
 * Independent Normative C99 FITQ 2.0 Reference Decoder (from check_spec_20.py)
 * ========================================================================= */
static const uint32_t FQ2_K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static const uint32_t FQ2_K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

typedef struct {
    const char *name;
    int         mode_id; /* 1=Q2, 2=Q3 */
    uint32_t    V;
    uint32_t    L;
    uint32_t    kS_c;
    uint32_t    f_bits;
    uint32_t    sc;
    uint32_t    delta;
    uint32_t    W;
    float       centre;
    uint32_t    unit_u32;
} fq2_code_t;

static const fq2_code_t FQ2_FQ1P5 = { "fq1p5", 1, 8u, 32u, 12u, 0u, 1u, 0u, 12u, 15.0f, 0x3E19EED5u };
static const fq2_code_t FQ2_FQ2   = { "fq2",   2, 4u, 32u,  8u, 0u, 1u, 0u, 16u, 22.5f, 0x3E004030u };
static const fq2_code_t FQ2_FQ2P5 = { "fq2p5", 2, 4u, 32u, 10u, 0u, 1u, 0u, 20u, 22.5f, 0x3E05617Au };
static const fq2_code_t FQ2_FQ3   = { "fq3",   1, 4u, 32u,  8u, 1u, 1u, 8u, 24u, 19.0f, 0x3E18A01Cu };
static const fq2_code_t FQ2_FQ4   = { "fq4",   2, 4u, 32u,  8u, 2u, 1u, 4u, 32u, 28.5f, 0x3DF62ACFu };

static inline float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static inline uint32_t xs32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static uint16_t f32_to_f16_simple(float x) {
    uint32_t u = f32_to_u32(x);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static inline int get_bit_msb(const uint32_t *w, uint32_t bit_pos) {
    return (int)((w[bit_pos >> 5] >> (31u - (bit_pos & 31u))) & 1u);
}

static void decode_tile_fq2_ref(const fq2_code_t *c, const uint32_t *w, uint8_t *out_q) {
    const uint32_t n_steps = 256u / c->V;
    const uint32_t wc = (n_steps * c->kS_c + 31u) / 32u;
    const uint32_t B = n_steps * c->kS_c;
    uint32_t fw[64];
    memset(fw, 0, sizeof(fw));
    if (c->f_bits == 1u) {
        const uint32_t *pw = w + wc;
        for (uint32_t g = 0u; g < n_steps / 8u; ++g) {
            uint32_t u = pw[g];
            for (uint32_t s = 0u; s < 8u; ++s) fw[8u * g + s] = (u >> s) & 0x01010101u;
        }
    } else if (c->f_bits == 2u) {
        const uint32_t *pw = w + wc;
        for (uint32_t g = 0u; g < n_steps / 4u; ++g) {
            uint32_t u = pw[g];
            for (uint32_t s = 0u; s < 4u; ++s) fw[4u * g + s] = (u >> (2u * s)) & 0x03030303u;
        }
    }
    for (uint32_t t = 0u; t < n_steps; ++t) {
        uint32_t end_bit = (t + 1u) * c->kS_c;
        uint32_t st = 0u;
        for (uint32_t i = 0u; i < c->L; ++i) {
            int32_t pos = ((int32_t)end_bit - (int32_t)c->L + (int32_t)i) % (int32_t)B;
            if (pos < 0) pos += (int32_t)B;
            st = (st << 1) | (uint32_t)get_bit_msb(w, (uint32_t)pos);
        }
        uint32_t ph = t & 3u;
        uint32_t A = st * FQ2_K0[ph];
        uint32_t Bw = st * FQ2_K1[ph];
        uint32_t nq = c->V / 4u;
        for (uint32_t q = 0u; q < nq; ++q) {
            uint32_t cw = 0u;
            if (c->mode_id == 1) {
                uint32_t X = (q == 0u) ? A : Bw;
                cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
            } else {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
            }
            for (uint32_t e = 0u; e < 4u; ++e) {
                uint32_t v = 4u * q + e;
                uint32_t cv = (cw >> (8u * e)) & 0xFFu;
                uint32_t fv = (c->f_bits > 0u && v < 4u) ? ((fw[t] >> (8u * v)) & 0xFFu) : 0u;
                out_q[t * c->V + v] = (uint8_t)(c->sc * cv + c->delta * fv);
            }
        }
    }
}

static void ref_tile32_gemm_fq2(const fq2_code_t *c, const uint32_t *tiles,
                                const int8_t *a_s8, uint32_t a_stride,
                                uint32_t nt, uint32_t n_kt, int32_t *acc_ref) {
    memset(acc_ref, 0, (size_t)nt * 512u * sizeof(int32_t));
    uint32_t tmp_w[32];
    uint8_t  tu8[256];
    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        const uint32_t *tk = tiles + (size_t)kt * c->W * 32u;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            for (uint32_t wi = 0u; wi < c->W; ++wi) tmp_w[wi] = tk[wi * 32u + lane];
            decode_tile_fq2_ref(c, tmp_w, tu8);
            for (uint32_t r = 0u; r < 16u; ++r) {
                for (uint32_t t = 0u; t < nt; ++t) {
                    const int8_t *ak = a_s8 + (size_t)t * a_stride + (size_t)kt * 16u;
                    int32_t s = 0;
                    for (uint32_t col = 0u; col < 16u; ++col) {
                        s += (int32_t)tu8[r * 16u + col] * (int32_t)ak[col];
                    }
                    acc_ref[t * 512u + r * 32u + lane] += s;
                }
            }
        }
    }
}

static void quantize_a8_block128_ref(const float *x, uint32_t n_blocks,
                                     int8_t *a_out, float *scale_out, int32_t *sum_out) {
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const float *xb = x + b * 128u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 128u; ++i) {
            float v = fabsf(xb[i]);
            if (v > amax) amax = v;
        }
        if (amax < 1e-8f) amax = 1e-8f;
        float s_inv = 127.0f / amax;
        scale_out[b] = amax / 127.0f;
        int32_t sum = 0;
        for (uint32_t i = 0u; i < 128u; ++i) {
            float r = nearbyintf(xb[i] * s_inv);
            if (r < -127.0f) r = -127.0f;
            if (r > 127.0f)  r = 127.0f;
            int8_t q = (int8_t)((int32_t)r);
            a_out[b * 128u + i] = q;
            sum += (int32_t)q;
        }
        sum_out[b] = sum;
    }
}

/* =========================================================================
 * Static 128B-aligned buffers (sized for full 512x2048 expert = 128 k-tiles!)
 * Max tile words W=32 -> 128 * 32 * 32 u32 = 524,288 B.
 * ========================================================================= */
static uint32_t g_tiles[128u * 32u * 32u] __attribute__((aligned(128)));
static int8_t   g_a[4u * 2048u]           __attribute__((aligned(128)));
static int8_t   g_a_ref[2048u]            __attribute__((aligned(128)));
static float    g_x[4u * 2048u]           __attribute__((aligned(128)));
static int32_t  g_acc_got[4u * 512u]      __attribute__((aligned(128)));
static int32_t  g_acc_ref[4u * 512u]      __attribute__((aligned(128)));
static float    g_y_swz[4u * 512u]        __attribute__((aligned(128)));
static float    g_y_out[4u * 512u]        __attribute__((aligned(128)));
static float    g_y_out2[512u]            __attribute__((aligned(128)));
static float    g_srow_f32[512u]          __attribute__((aligned(128)));
static uint16_t g_srow_f16[512u]          __attribute__((aligned(128)));
static float    g_sc_blk[4u * 16u]        __attribute__((aligned(128)));
static int32_t  g_sum_blk[4u * 16u]       __attribute__((aligned(128)));
static float    g_sc_ref[16u]             __attribute__((aligned(128)));
static int32_t  g_sum_ref[16u]            __attribute__((aligned(128)));

static int32_t max_abs_diff_i32(const int32_t *a, const int32_t *b, uint32_t n) {
    int32_t mx = 0;
    for (uint32_t i = 0u; i < n; ++i) {
        int32_t d = a[i] - b[i];
        if (d < 0) d = -d;
        if (d > mx) mx = d;
    }
    return mx;
}

static int check_zero_i32(const int32_t *a, uint32_t n) {
    int bad = 0;
    for (uint32_t i = 0u; i < n; ++i) if (a[i] != 0) bad++;
    return bad;
}

typedef void (*k1_fn_t)(const uint32_t *, const int8_t *, int32_t *, uint32_t);
typedef void (*k4_fn_t)(const uint32_t *, const int8_t *, uint32_t, int32_t *, uint32_t);

static int verify_and_bench_fq2(const fq2_code_t *c, k1_fn_t fn_k1, k4_fn_t fn_k4,
                                unsigned long long *out_cyc_k1,
                                unsigned long long *out_cyc_k4) {
    int fails = 0;
    const uint32_t kt_par = 8u;   /* 8 k-tiles = 128 cols = 1 full block-128 for exhaustive parity */
    const uint32_t kt_128 = 128u; /* 128 k-tiles = 2048 cols (512x2048 expert matrix!) */
    const double n128_full = (double)(kt_128 * 64u); /* 8,192 x 128w */

    /* 1. Exhaustive 0-ULP bit-exact parity at kt=8 (all 512 rows, 4 tokens) */
    ref_tile32_gemm_fq2(c, g_tiles, g_a, 2048u, 4u, kt_par, g_acc_ref);

    memset(g_acc_got, 0x5A, sizeof(g_acc_got));
    fn_k1(g_tiles, g_a, g_acc_got, kt_par);
    int32_t d_k1 = max_abs_diff_i32(g_acc_got, g_acc_ref, 512u);

    /* kt=0 and kt=1 edge checks for k1 */
    memset(g_acc_got, 0x5A, 512u * sizeof(int32_t));
    fn_k1(g_tiles, g_a, g_acc_got, 0u);
    int e_k1 = check_zero_i32(g_acc_got, 512u);
    int32_t ref1[4u * 512u];
    ref_tile32_gemm_fq2(c, g_tiles, g_a, 2048u, 4u, 1u, ref1);
    fn_k1(g_tiles, g_a, g_acc_got, 1u);
    e_k1 += max_abs_diff_i32(g_acc_got, ref1, 512u);

    /* Warmup + timed full 512x2048 (kt=128) k1 benchmark */
    fn_k1(g_tiles, g_a, g_acc_got, kt_128);
    unsigned long long t0 = hexagon_sim_read_pcycles();
    fn_k1(g_tiles, g_a, g_acc_got, kt_128);
    unsigned long long t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_k1 = t1 - t0;
    *out_cyc_k1 = cyc_k1;
    if (d_k1 != 0 || e_k1 != 0) fails++;

    int32_t d_k4 = 0;
    int e_k4 = 0;
    unsigned long long cyc_k4 = 0ULL;
    if (fn_k4) {
        memset(g_acc_got, 0x5A, sizeof(g_acc_got));
        fn_k4(g_tiles, g_a, 2048u, g_acc_got, kt_par);
        d_k4 = max_abs_diff_i32(g_acc_got, g_acc_ref, 4u * 512u);

        memset(g_acc_got, 0x5A, sizeof(g_acc_got));
        fn_k4(g_tiles, g_a, 2048u, g_acc_got, 0u);
        e_k4 = check_zero_i32(g_acc_got, 4u * 512u);
        fn_k4(g_tiles, g_a, 2048u, g_acc_got, 1u);
        e_k4 += max_abs_diff_i32(g_acc_got, ref1, 4u * 512u);

        fn_k4(g_tiles, g_a, 2048u, g_acc_got, kt_128);
        t0 = hexagon_sim_read_pcycles();
        fn_k4(g_tiles, g_a, 2048u, g_acc_got, kt_128);
        t1 = hexagon_sim_read_pcycles();
        cyc_k4 = t1 - t0;
        if (d_k4 != 0 || e_k4 != 0) fails++;
    }
    *out_cyc_k4 = cyc_k4;

    if (fn_k4) {
        printf("[FITQ2 %-5s | %3lu B/tile | %4lu B/T32] k1: %7llu pcyc (%5.2f pcyc/128w, mism=%ld, edge=%d) | k4: %7llu pcyc (%5.2f pcyc/128w-tok, mism=%ld, edge=%d)\n",
               c->name, (unsigned long)(c->W * 4u), (unsigned long)(c->W * 128u),
               cyc_k1, (double)cyc_k1 / n128_full, (long)d_k1, e_k1,
               cyc_k4, (double)cyc_k4 / (4.0 * n128_full), (long)d_k4, e_k4);
    } else {
        printf("[FITQ2 %-5s | %3lu B/tile | %4lu B/T32] k1: %7llu pcyc (%5.2f pcyc/128w, mism=%ld, edge=%d) | k4: N/A\n",
               c->name, (unsigned long)(c->W * 4u), (unsigned long)(c->W * 128u),
               cyc_k1, (double)cyc_k1 / n128_full, (long)d_k1, e_k1);
    }
    return fails;
}

static void bench_fitq1_baseline(const char *name, uint32_t W, k1_fn_t fn_k1, k4_fn_t fn_k4) {
    const uint32_t kt_128 = 128u;
    const double n128_full = (double)(kt_128 * 64u);
    fn_k1(g_tiles, g_a, g_acc_got, kt_128);
    unsigned long long t0 = hexagon_sim_read_pcycles();
    fn_k1(g_tiles, g_a, g_acc_got, kt_128);
    unsigned long long t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_k1 = t1 - t0;

    fn_k4(g_tiles, g_a, 2048u, g_acc_got, kt_128);
    t0 = hexagon_sim_read_pcycles();
    fn_k4(g_tiles, g_a, 2048u, g_acc_got, kt_128);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_k4 = t1 - t0;

    printf("[FITQ1 %-5s | %3lu B/tile | %4lu B/T32] k1: %7llu pcyc (%5.2f pcyc/128w) | k4: %7llu pcyc (%5.2f pcyc/128w-tok)\n",
           name, (unsigned long)(W * 4u), (unsigned long)(W * 128u),
           cyc_k1, (double)cyc_k1 / n128_full,
           cyc_k4, (double)cyc_k4 / (4.0 * n128_full));
}

int main(void) {
    int fails = 0;
    uint32_t sd = 0x2026F172u;
    for (uint32_t i = 0u; i < 128u * 32u * 32u; ++i) g_tiles[i] = xs32(&sd);
    for (uint32_t i = 0u; i < 4u * 2048u; ++i) {
        g_a[i] = (int8_t)((int32_t)(xs32(&sd) % 255u) - 127);
        g_x[i] = sinf((float)(i * 17u + 5u) * 0.031f) * 3.75f;
    }
    for (uint32_t r = 0u; r < 512u; ++r) {
        float sv = (r == 0u) ? 1.5e-5f : ((r == 1u) ? -0.3125f : (0.015f + 0.09f * ((float)(xs32(&sd) & 4095u) / 4095.0f)));
        g_srow_f32[r] = sv;
        g_srow_f16[r] = f32_to_f16_simple(sv);
    }

    printf("=== 1. FITQ 2.0 vs FITQ 1.0 TILE32 GEMV/GEMM (512x2048 Expert, kt=128) ===\n");
    unsigned long long c_1p5_k1, c_1p5_k4, c_2_k1, c_2_k4, c_2p5_k1, c_2p5_k4, c_3_k1, c_3_k4, c_4_k1, c_4_k4;
    fails += verify_and_bench_fq2(&FQ2_FQ1P5, fitq2_hvx_fq1p5_tile32_k1_v81, fitq2_hvx_fq1p5_tile32_k4_v81, &c_1p5_k1, &c_1p5_k4);
    fails += verify_and_bench_fq2(&FQ2_FQ2,   fitq2_hvx_fq2_tile32_k1_v81,   fitq2_hvx_fq2_tile32_k4_v81,   &c_2_k1,   &c_2_k4);
    fails += verify_and_bench_fq2(&FQ2_FQ2P5, fitq2_hvx_fq2p5_tile32_k1_v81, NULL,                          &c_2p5_k1, &c_2p5_k4);
    fails += verify_and_bench_fq2(&FQ2_FQ3,   fitq2_hvx_fq3_tile32_k1_v81,   fitq2_hvx_fq3_tile32_k4_v81,   &c_3_k1,   &c_3_k4);
    /* fq4 == shipped FITQ 1.0 t4 verified 0-ULP bit-exact against FITQ 2.0 C99 ref! */
    fails += verify_and_bench_fq2(&FQ2_FQ4,   q4_hvx_fitq_t4_tile32_k1_v81,  q4_hvx_fitq_t4_tile32_k4_v81,  &c_4_k1,   &c_4_k4);

    bench_fitq1_baseline("t2",   16u, q4_hvx_fitq_t2_tile32_k1_v81,   q4_hvx_fitq_t2_tile32_k4_v81);
    bench_fitq1_baseline("t2p5", 20u, q4_hvx_fitq_t2p5_tile32_k1_v81, q4_hvx_fitq_t2p5_tile32_k4_v81);
    bench_fitq1_baseline("t3",   24u, q4_hvx_fitq_t3_tile32_k1_v81,   q4_hvx_fitq_t3_tile32_k4_v81);
    bench_fitq1_baseline("t4",   32u, q4_hvx_fitq_t4_tile32_k1_v81,   q4_hvx_fitq_t4_tile32_k4_v81);

    /* =====================================================================
     * 2. FP32 s_row Epilogue vs Shipped FP16 s_row Epilogue (512 rows)
     * ===================================================================== */
    printf("\n=== 2. FP32 s_row Epilogue vs Shipped FP16 s_row Epilogue (512 rows) ===\n");
    const int32_t max_sum = 2048 * 127;
    const int32_t c256_fq2 = 5760; /* 22.5 * 256 */
    const int64_t bias256 = (int64_t)max_sum * (int64_t)c256_fq2;
    const int32_t bias_r_i = (int32_t)(bias256 & 255LL);
    const int32_t bias_q   = (int32_t)((bias256 - (int64_t)bias_r_i) >> 8);
    const float   bias_r   = (float)bias_r_i * (1.0f / 256.0f);
    const float   sm_fq2   = 0.0078125f * u32_to_f32(FQ2_FQ2.unit_u32);
    for (uint32_t i = 0u; i < 512u; ++i) {
        g_acc_got[i] = bias_q + (int32_t)(xs32(&sd) % 20001u) - 10000;
    }
    fitq2_hvx_epilogue_f32_512_v81(g_acc_got, g_srow_f32, sm_fq2, bias_q, bias_r, g_y_out);
    unsigned long long t0 = hexagon_sim_read_pcycles();
    fitq2_hvx_epilogue_f32_512_v81(g_acc_got, g_srow_f32, sm_fq2, bias_q, bias_r, g_y_out);
    unsigned long long t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_epi_f32 = t1 - t0;

    q4_hvx_fitq_epilogue_512_asm_v81(g_acc_got, g_srow_f16, sm_fq2, bias_q, bias_r, g_y_out2);
    t0 = hexagon_sim_read_pcycles();
    q4_hvx_fitq_epilogue_512_asm_v81(g_acc_got, g_srow_f16, sm_fq2, bias_q, bias_r, g_y_out2);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_epi_f16 = t1 - t0;

    double epi_f32_max_rel = 0.0;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            uint32_t row = lane * 16u + r;
            int64_t d256 = 256LL * (int64_t)g_acc_got[r * 32u + lane] - bias256;
            double ref = ((double)d256 / 256.0) * (double)sm_fq2 * (double)g_srow_f32[row];
            double den = fabs(ref) > 1e-30 ? fabs(ref) : 1.0;
            double rel = fabs((double)g_y_out[row] - ref) / den;
            if (rel > epi_f32_max_rel) epi_f32_max_rel = rel;
        }
    }
    if (epi_f32_max_rel >= 5e-7) fails++;
    printf("[EPILOGUE 512] FP32=%llu pcyc (max_rel=%.3e) vs FP16=%llu pcyc -> %.2fx speedup\n",
           cyc_epi_f32, epi_f32_max_rel, cyc_epi_f16,
           (double)cyc_epi_f16 / (double)(cyc_epi_f32 ? cyc_epi_f32 : 1ULL));

    /* =====================================================================
     * 3. Block-128 A8 Quantizer Parity (ties + 1e-8 floor) & Timing vs Whole-Token
     * ===================================================================== */
    printf("\n=== 3. Block-128 A8 Quantizer & Accumulation Overhead (K=2048 & K=512) ===\n");
    static float g_x_tie[2048u] __attribute__((aligned(128)));
    memset(g_x_tie, 0, sizeof(g_x_tie));
    /* Block 0: exact half-way ties with amax=127.0 -> s_inv = 1.0 exactly */
    g_x_tie[0] = 127.0f;  g_x_tie[1] = 0.5f;   g_x_tie[2] = 1.5f;  g_x_tie[3] = 2.5f;
    g_x_tie[4] = -0.5f;   g_x_tie[5] = -1.5f;  g_x_tie[6] = -2.5f; g_x_tie[7] = -127.0f;
    for (uint32_t i = 8u; i < 128u; ++i) g_x_tie[i] = sinf((float)i * 1.3f) * 37.25f;
    /* Block 1: all zeros -> exact 1e-8f floor check! */
    /* Blocks 2..15: general non-uniform scales (10x dynamic range across blocks) */
    for (uint32_t b = 2u; b < 16u; ++b) {
        float amp = (b & 1u) ? 0.25f : 12.5f;
        for (uint32_t i = 0u; i < 128u; ++i) {
            g_x_tie[b * 128u + i] = cosf((float)(b * 128u + i) * 0.071f) * amp;
        }
    }
    quantize_a8_block128_ref(g_x_tie, 16u, g_a_ref, g_sc_ref, g_sum_ref);
    fitq2_hvx_quant_blk128_i8_sum_v81(g_x_tie, 16u, g_a, g_sc_blk, g_sum_blk);
    int q128_tie_bad = 0, q128_max_d = 0, q128_sum_bad = 0;
    double q128_sc_max_rel = 0.0;
    for (uint32_t i = 0u; i < 2048u; ++i) {
        int d = (int)g_a[i] - (int)g_a_ref[i]; if (d < 0) d = -d;
        if (d > q128_max_d) q128_max_d = d;
        if (i < 256u && d != 0) q128_tie_bad++;
    }
    for (uint32_t b = 0u; b < 16u; ++b) {
        int32_t s_chk = 0;
        for (uint32_t i = 0u; i < 128u; ++i) s_chk += (int32_t)g_a[b * 128u + i];
        if (g_sum_blk[b] != s_chk) q128_sum_bad++;
        double rel = fabs((double)g_sc_blk[b] - (double)g_sc_ref[b]) / (fabs((double)g_sc_ref[b]) + 1e-30);
        if (rel > q128_sc_max_rel) q128_sc_max_rel = rel;
    }
    if (q128_tie_bad != 0 || q128_max_d > 1 || q128_sum_bad != 0 || q128_sc_max_rel > 1e-6) fails++;

    /* Timing: quant_blk128 vs quant_whole for K=2048 and K=512 */
    float sc_w = 0.0f; int32_t sum_w = 0;
    fitq2_hvx_quant_blk128_i8_sum_v81(g_x, 16u, g_a, g_sc_blk, g_sum_blk);
    t0 = hexagon_sim_read_pcycles();
    fitq2_hvx_quant_blk128_i8_sum_v81(g_x, 16u, g_a, g_sc_blk, g_sum_blk);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_q128_2048 = t1 - t0;

    q4_hvx_quant_vec_i8_sum_asm_v81(g_x, 2048u, g_a, &sc_w, &sum_w);
    t0 = hexagon_sim_read_pcycles();
    q4_hvx_quant_vec_i8_sum_asm_v81(g_x, 2048u, g_a, &sc_w, &sum_w);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_qw_2048 = t1 - t0;

    fitq2_hvx_quant_blk128_i8_sum_v81(g_x, 4u, g_a, g_sc_blk, g_sum_blk);
    t0 = hexagon_sim_read_pcycles();
    fitq2_hvx_quant_blk128_i8_sum_v81(g_x, 4u, g_a, g_sc_blk, g_sum_blk);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_q128_512 = t1 - t0;

    q4_hvx_quant_vec_i8_sum_asm_v81(g_x, 512u, g_a, &sc_w, &sum_w);
    t0 = hexagon_sim_read_pcycles();
    q4_hvx_quant_vec_i8_sum_asm_v81(g_x, 512u, g_a, &sc_w, &sum_w);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_qw_512 = t1 - t0;

    printf("[QUANT K=2048] blk128=%llu pcyc vs whole=%llu pcyc (delta=%+lld pcyc) | ties_err=%d max_d=%d sum_err=%d sc_rel=%.2e\n",
           cyc_q128_2048, cyc_qw_2048, (long long)cyc_q128_2048 - (long long)cyc_qw_2048,
           q128_tie_bad, q128_max_d, q128_sum_bad, q128_sc_max_rel);
    printf("[QUANT K=512 ] blk128=%llu pcyc vs whole=%llu pcyc (delta=%+lld pcyc)\n",
           cyc_q128_512, cyc_qw_512, (long long)cyc_q128_512 - (long long)cyc_qw_512);

    /* Timing: blk128_accum_512 & blk128_finish_f32_512 isolated + full 512x2048 A/B */
    fitq2_hvx_blk128_accum_512_v81(g_y_swz, g_acc_got, 0.01f, 123.5f, 1u);
    t0 = hexagon_sim_read_pcycles();
    fitq2_hvx_blk128_accum_512_v81(g_y_swz, g_acc_got, 0.01f, 123.5f, 0u);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_blk_acc = t1 - t0;

    fitq2_hvx_blk128_finish_f32_512_v81(g_y_swz, g_srow_f32, u32_to_f32(FQ2_FQ2.unit_u32), g_y_out);
    t0 = hexagon_sim_read_pcycles();
    fitq2_hvx_blk128_finish_f32_512_v81(g_y_swz, g_srow_f32, u32_to_f32(FQ2_FQ2.unit_u32), g_y_out);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_blk_fin = t1 - t0;
    printf("[BLK128 OPS  ] accum_512=%llu pcyc/blk (16x=%llu) | finish_f32_512=%llu pcyc\n",
           cyc_blk_acc, 16ULL * cyc_blk_acc, cyc_blk_fin);

    /* End-to-end Block-128 vs Whole-Token A8 parity + pcycle A/B on 512x2048 (16 blocks x 8 kt) */
    const fq2_code_t *blk_codes[4] = { &FQ2_FQ1P5, &FQ2_FQ2, &FQ2_FQ3, &FQ2_FQ4 };
    k1_fn_t blk_k1s[4] = { fitq2_hvx_fq1p5_tile32_k1_v81, fitq2_hvx_fq2_tile32_k1_v81,
                           fitq2_hvx_fq3_tile32_k1_v81,   q4_hvx_fitq_t4_tile32_k1_v81 };
    k4_fn_t blk_k4s[4] = { fitq2_hvx_fq1p5_tile32_k4_v81, fitq2_hvx_fq2_tile32_k4_v81,
                           fitq2_hvx_fq3_tile32_k4_v81,   q4_hvx_fitq_t4_tile32_k4_v81 };

    /* Verify exact numerical parity of block-128 pipeline on fq2 across 2 blocks (256 cols = 16 kt) */
    {
        fitq2_hvx_quant_blk128_i8_sum_v81(g_x_tie, 2u, g_a, g_sc_blk, g_sum_blk);
        static double y_ref_b[512u];
        for (uint32_t r = 0u; r < 512u; ++r) y_ref_b[r] = 0.0;
        const float u_f32 = u32_to_f32(FQ2_FQ2.unit_u32);
        for (uint32_t b = 0u; b < 2u; ++b) {
            const uint32_t *tb = g_tiles + (size_t)b * 8u * FQ2_FQ2.W * 32u;
            const int8_t   *ab = g_a + (size_t)b * 128u;
            fitq2_hvx_fq2_tile32_k1_v81(tb, ab, g_acc_got, 8u);
            float bias_b = FQ2_FQ2.centre * (float)g_sum_blk[b];
            fitq2_hvx_blk128_accum_512_v81(g_y_swz, g_acc_got, g_sc_blk[b], bias_b, (b == 0u) ? 1u : 0u);
            /* Exact FP64 reference */
            ref_tile32_gemm_fq2(&FQ2_FQ2, tb, ab, 128u, 1u, 8u, g_acc_ref);
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                for (uint32_t r = 0u; r < 16u; ++r) {
                    uint32_t row = lane * 16u + r;
                    double acc_d = (double)g_acc_ref[r * 32u + lane];
                    y_ref_b[row] += ((acc_d - (double)FQ2_FQ2.centre * (double)g_sum_blk[b]) * (double)g_sc_blk[b]);
                }
            }
        }
        fitq2_hvx_blk128_finish_f32_512_v81(g_y_swz, g_srow_f32, u_f32, g_y_out);
        double max_rel_b = 0.0;
        for (uint32_t row = 0u; row < 512u; ++row) {
            double ref = y_ref_b[row] * (double)u_f32 * (double)g_srow_f32[row];
            double den = fabs(ref) > 1e-30 ? fabs(ref) : 1.0;
            double rel = fabs((double)g_y_out[row] - ref) / den;
            if (rel > max_rel_b) max_rel_b = rel;
        }
        if (max_rel_b >= 1e-6) fails++;
        printf("[BLK128 E2E PARITY fq2 2blks] max_rel_vs_fp64=%.3e (%s)\n",
               max_rel_b, (max_rel_b < 1e-6) ? "PASS" : "FAIL");
    }

    for (int ci = 0; ci < 4; ++ci) {
        const fq2_code_t *c = blk_codes[ci];
        const float u_f32 = u32_to_f32(c->unit_u32);
        const int32_t c256 = (int32_t)(c->centre * 256.0f);

        /* k=1 whole-token A8 (quant + 1x128kt + epi_f32) */
        t0 = hexagon_sim_read_pcycles();
        q4_hvx_quant_vec_i8_sum_asm_v81(g_x, 2048u, g_a, &sc_w, &sum_w);
        blk_k1s[ci](g_tiles, g_a, g_acc_got, 128u);
        {
            int64_t b256 = (int64_t)sum_w * (int64_t)c256;
            int32_t bri = (int32_t)(b256 & 255LL);
            int32_t bq  = (int32_t)((b256 - (int64_t)bri) >> 8);
            fitq2_hvx_epilogue_f32_512_v81(g_acc_got, g_srow_f32, sc_w * u_f32, bq, (float)bri * (1.0f / 256.0f), g_y_out);
        }
        t1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_wh_k1 = t1 - t0;

        /* k=1 block-128 A8 (quant_blk128 + 16x[8kt + blk_accum] + blk_finish) */
        t0 = hexagon_sim_read_pcycles();
        fitq2_hvx_quant_blk128_i8_sum_v81(g_x, 16u, g_a, g_sc_blk, g_sum_blk);
        for (uint32_t b = 0u; b < 16u; ++b) {
            blk_k1s[ci](g_tiles + (size_t)b * 8u * c->W * 32u, g_a + (size_t)b * 128u, g_acc_got, 8u);
            fitq2_hvx_blk128_accum_512_v81(g_y_swz, g_acc_got, g_sc_blk[b],
                                           c->centre * (float)g_sum_blk[b], (b == 0u) ? 1u : 0u);
        }
        fitq2_hvx_blk128_finish_f32_512_v81(g_y_swz, g_srow_f32, u_f32, g_y_out);
        t1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_b128_k1 = t1 - t0;

        /* k=4 whole-token A8 (4x quant + 1x128kt_k4 + 4x epi_f32) */
        float sc4[4]; int32_t sum4[4];
        t0 = hexagon_sim_read_pcycles();
        for (uint32_t t = 0u; t < 4u; ++t) {
            q4_hvx_quant_vec_i8_sum_asm_v81(g_x + t * 2048u, 2048u, g_a + t * 2048u, &sc4[t], &sum4[t]);
        }
        blk_k4s[ci](g_tiles, g_a, 2048u, g_acc_got, 128u);
        for (uint32_t t = 0u; t < 4u; ++t) {
            int64_t b256 = (int64_t)sum4[t] * (int64_t)c256;
            int32_t bri = (int32_t)(b256 & 255LL);
            int32_t bq  = (int32_t)((b256 - (int64_t)bri) >> 8);
            fitq2_hvx_epilogue_f32_512_v81(g_acc_got + t * 512u, g_srow_f32, sc4[t] * u_f32,
                                           bq, (float)bri * (1.0f / 256.0f), g_y_out + t * 512u);
        }
        t1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_wh_k4 = t1 - t0;

        /* k=4 block-128 A8 (4x quant_blk128 + 16x[8kt_k4 + 4x blk_accum] + 4x blk_finish) */
        t0 = hexagon_sim_read_pcycles();
        for (uint32_t t = 0u; t < 4u; ++t) {
            fitq2_hvx_quant_blk128_i8_sum_v81(g_x + t * 2048u, 16u, g_a + t * 2048u,
                                              g_sc_blk + t * 16u, g_sum_blk + t * 16u);
        }
        for (uint32_t b = 0u; b < 16u; ++b) {
            blk_k4s[ci](g_tiles + (size_t)b * 8u * c->W * 32u, g_a + (size_t)b * 128u, 2048u, g_acc_got, 8u);
            for (uint32_t t = 0u; t < 4u; ++t) {
                fitq2_hvx_blk128_accum_512_v81(g_y_swz + t * 512u, g_acc_got + t * 512u,
                                               g_sc_blk[t * 16u + b],
                                               c->centre * (float)g_sum_blk[t * 16u + b],
                                               (b == 0u) ? 1u : 0u);
            }
        }
        for (uint32_t t = 0u; t < 4u; ++t) {
            fitq2_hvx_blk128_finish_f32_512_v81(g_y_swz + t * 512u, g_srow_f32, u_f32, g_y_out + t * 512u);
        }
        t1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_b128_k4 = t1 - t0;

        double ov_k1 = 100.0 * ((double)cyc_b128_k1 - (double)cyc_wh_k1) / (double)cyc_wh_k1;
        double ov_k4 = 100.0 * ((double)cyc_b128_k4 - (double)cyc_wh_k4) / (double)cyc_wh_k4;
        printf("[512x2048 A8 %-5s] k1: whole=%7llu blk128=%7llu (%+.2f%%) | k4: whole=%7llu blk128=%7llu (%+.2f%%)\n",
               c->name, cyc_wh_k1, cyc_b128_k1, ov_k1, cyc_wh_k4, cyc_b128_k4, ov_k4);
    }

    printf("\nFITQ2 HVX GATE SIM SUMMARY: fails=%d\n", fails);
    return fails ? 1 : 0;
}
