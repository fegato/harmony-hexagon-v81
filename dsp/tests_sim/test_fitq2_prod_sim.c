/*
 * test_fitq2_prod_sim.c — Comprehensive Hexagon v81/v79 simulator parity &
 * cycle proof for production Harmony V7 FITQ 2.0.0 Barbell HVX kernels
 * (dsp/asm/hvx_fitq2_v81.S):
 *   1. Whole-token TILE32 ladder k = 1, 2, 4, 6, 8 for fq1p5, fq3, and fq4
 *      (bit-exact max_abs_i32 == 0 vs independent C99 FITQ 2.0 decoder,
 *      including kt=0, kt=1, kt=8 edge cases + full 512x2048 kt=128 timing).
 *   2. Direct 128B-aligned FP32 s_row epilogue vs shipped FP16 s_row epilogue.
 *   3. Software-pipelined single-pass block-128 A8 quantizer parity (exact
 *      ties-to-even, 1e-8f zero-block floor, n_blocks=0,1,2,4,16) & speedup.
 *   4. Fused in-kernel block-128 A8 GEMV/GEMM (fq1p5/fq3/fq4, k=1,2,4) vs
 *      exact FP64 reference (max_rel < 1e-6, sum_a != NULL & sum_a == NULL,
 *      n_blocks=0,1,2,16) + exact Before (unfused #1858) vs After (fused)
 *      512x2048 pcycle savings table.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_sim_timer.h>

#include "hvx_fitq2_v81.h"
#include "q4_fitq_v81.h"

/* Shipped FITQ 1.0 whole-token quantizer (hvx_elem_v81.S) */
extern void q4_hvx_quant_vec_i8_sum_asm_v81(const float *x, uint32_t K, int8_t *q_out,
                                            float *scale_out, int32_t *sum_a_out);

/* =========================================================================
 * Independent Normative C99 FITQ 2.0.0 Reference Decoder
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
 * Static 128B-aligned buffers (sized for 8 tokens x 512x2048 expert)
 * ========================================================================= */
static uint32_t g_tiles[128u * 32u * 32u] __attribute__((aligned(128)));
static int8_t   g_a[8u * 2048u]           __attribute__((aligned(128)));
static int8_t   g_a_ref[2048u]            __attribute__((aligned(128)));
static float    g_x[8u * 2048u]           __attribute__((aligned(128)));
static int32_t  g_acc_got[8u * 512u]      __attribute__((aligned(128)));
static int32_t  g_acc_ref[8u * 512u]      __attribute__((aligned(128)));
static int32_t  g_acc_ref1[8u * 512u]     __attribute__((aligned(128)));
static int32_t  g_acc_tmp[8u * 512u]      __attribute__((aligned(128)));
static float    g_y_swz[8u * 512u]        __attribute__((aligned(128)));
static float    g_y_out[8u * 512u]        __attribute__((aligned(128)));
static float    g_y_out2[512u]            __attribute__((aligned(128)));
static float    g_srow_f32[512u]          __attribute__((aligned(128)));
static uint16_t g_srow_f16[512u]          __attribute__((aligned(128)));
static float    g_sc_blk[8u * 16u]        __attribute__((aligned(128)));
static int32_t  g_sum_blk[8u * 16u]       __attribute__((aligned(128)));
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
typedef void (*kn_fn_t)(const uint32_t *, const int8_t *, uint32_t, int32_t *, uint32_t);

static int verify_and_bench_ladder(const fq2_code_t *c,
                                   k1_fn_t fn_k1, kn_fn_t fn_k2, kn_fn_t fn_k4,
                                   kn_fn_t fn_k6, kn_fn_t fn_k8,
                                   unsigned long long out_cyc[5]) {
    int fails = 0;
    const uint32_t kt_par = 8u;
    const uint32_t kt_128 = 128u;
    const double n128_full = (double)(kt_128 * 64u);

    ref_tile32_gemm_fq2(c, g_tiles, g_a, 2048u, 8u, kt_par, g_acc_ref);
    ref_tile32_gemm_fq2(c, g_tiles, g_a, 2048u, 8u, 1u,     g_acc_ref1);

    const uint32_t ks[5] = { 1u, 2u, 4u, 6u, 8u };
    kn_fn_t fns[5] = { NULL, fn_k2, fn_k4, fn_k6, fn_k8 };

    printf("\n--- [%s | %lu B/tile | %lu B/TILE32] Full Ladder k=1,2,4,6,8 ---\n",
           c->name, (unsigned long)(c->W * 4u), (unsigned long)(c->W * 128u));

    for (int i = 0; i < 5; ++i) {
        const uint32_t k = ks[i];
        memset(g_acc_got, 0x5A, (size_t)k * 512u * sizeof(int32_t));
        if (k == 1u) fn_k1(g_tiles, g_a, g_acc_got, kt_par);
        else         fns[i](g_tiles, g_a, 2048u, g_acc_got, kt_par);
        int32_t d_par = max_abs_diff_i32(g_acc_got, g_acc_ref, k * 512u);

        /* kt=0 edge */
        memset(g_acc_got, 0x5A, (size_t)k * 512u * sizeof(int32_t));
        if (k == 1u) fn_k1(g_tiles, g_a, g_acc_got, 0u);
        else         fns[i](g_tiles, g_a, 2048u, g_acc_got, 0u);
        int e_zero = check_zero_i32(g_acc_got, k * 512u);

        /* kt=1 edge */
        memset(g_acc_got, 0x5A, (size_t)k * 512u * sizeof(int32_t));
        if (k == 1u) fn_k1(g_tiles, g_a, g_acc_got, 1u);
        else         fns[i](g_tiles, g_a, 2048u, g_acc_got, 1u);
        int32_t d_one = max_abs_diff_i32(g_acc_got, g_acc_ref1, k * 512u);

        /* Timed 512x2048 (kt=128) */
        if (k == 1u) fn_k1(g_tiles, g_a, g_acc_got, kt_128);
        else         fns[i](g_tiles, g_a, 2048u, g_acc_got, kt_128);
        unsigned long long t0 = hexagon_sim_read_pcycles();
        if (k == 1u) fn_k1(g_tiles, g_a, g_acc_got, kt_128);
        else         fns[i](g_tiles, g_a, 2048u, g_acc_got, kt_128);
        unsigned long long t1 = hexagon_sim_read_pcycles();
        unsigned long long cyc = t1 - t0;
        if (out_cyc) out_cyc[i] = cyc;

        int bad = (d_par != 0 || e_zero != 0 || d_one != 0);
        if (bad) fails++;
        printf("  %-5s k=%u: %7llu pcyc (%5.2f pcyc/128w-tok) | kt8_mism=%ld kt0_nz=%d kt1_mism=%ld %s\n",
               c->name, (unsigned)k, cyc, (double)cyc / ((double)k * n128_full),
               (long)d_par, e_zero, (long)d_one, bad ? "FAIL" : "PASS");
    }
    return fails;
}

static double  g_y_ref64[4u * 512u];
static float   g_y_ref32[4u * 512u];
static int32_t g_blk_i32[16u][4u * 512u] __attribute__((aligned(128)));

/* Precompute exact int32 per-block (8 k-tiles = 128 cols) partial sums for 4 tokens:
 * blocks 0..1 via independent C99 decode_tile_fq2_ref (and cross-checked against fn_k4),
 * blocks 2..15 via the bit-exact-verified (mism=0) fn_k4 kernel for fast simulator execution. */
static int precompute_blk128_i32(const fq2_code_t *c, kn_fn_t fn_k4) {
    int32_t chk[4u * 512u] __attribute__((aligned(128)));
    for (uint32_t b = 0u; b < 16u; ++b) {
        const uint32_t *tb = g_tiles + (size_t)(b * 8u) * c->W * 32u;
        const int8_t   *ab = g_a + (size_t)(b * 128u);
        if (b < 2u) {
            ref_tile32_gemm_fq2(c, tb, ab, 2048u, 4u, 8u, g_blk_i32[b]);
            fn_k4(tb, ab, 2048u, chk, 8u);
            if (max_abs_diff_i32(g_blk_i32[b], chk, 4u * 512u) != 0) return 1;
        } else {
            fn_k4(tb, ab, 2048u, g_blk_i32[b], 8u);
        }
    }
    return 0;
}

static void eval_blk128_ref_from_i32(const fq2_code_t *c,
                                     const float *s_a_blk, const int32_t *sum_a_blk,
                                     uint32_t blk_stride, const float *s_row_f32,
                                     uint32_t nt, uint32_t n_blocks,
                                     double *y_ref64, float *y_ref32) {
    memset(y_ref64, 0, (size_t)nt * 512u * sizeof(double));
    memset(y_ref32, 0, (size_t)nt * 512u * sizeof(float));
    const float  unit32   = u32_to_f32(c->unit_u32);
    const double unit64   = (double)unit32;
    const float  centre32 = c->centre;
    const double centre64 = (double)centre32;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const int32_t *ab = g_blk_i32[b];
        for (uint32_t t = 0u; t < nt; ++t) {
            const float  sb32 = s_a_blk[t * blk_stride + b];
            const double sb64 = (double)sb32;
            const float  bi32 = sum_a_blk ? (centre32 * (float)sum_a_blk[t * blk_stride + b]) : 0.0f;
            const double bi64 = sum_a_blk ? (centre64 * (double)sum_a_blk[t * blk_stride + b]) : 0.0;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                for (uint32_t r = 0u; r < 16u; ++r) {
                    uint32_t row = lane * 16u + r;
                    int32_t acc = ab[t * 512u + r * 32u + lane];
                    y_ref64[t * 512u + row] += ((double)acc - bi64) * sb64;
                    y_ref32[t * 512u + row] += ((float)acc - bi32) * sb32;
                }
            }
        }
    }
    for (uint32_t t = 0u; t < nt; ++t) {
        for (uint32_t row = 0u; row < 512u; ++row) {
            y_ref64[t * 512u + row] *= unit64 * (double)s_row_f32[row];
            y_ref32[t * 512u + row] = (y_ref32[t * 512u + row] * unit32) * s_row_f32[row];
        }
    }
}

/* Scale-normalized L-inf relative error (|got - ref64| / max(|ref64|, rms))
 * and exact L2 relative error (||got - ref64||_2 / ||ref64||_2), plus L-inf
 * vs sequential FP32 block accumulation. */
static void err_metrics_f32(const float *got, const double *ref64, const float *ref32,
                            uint32_t n, double *out_rel64_rms, double *out_l2_rel64,
                            double *out_rel32_rms) {
    double sum_sq = 0.0, err_sq = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        sum_sq += ref64[i] * ref64[i];
        double e = (double)got[i] - ref64[i];
        err_sq += e * e;
    }
    double rms = sqrt(sum_sq / (double)(n ? n : 1u));
    double floor_d = (rms > 1e-6) ? rms : 1e-6;
    double mr64 = 0.0, mr32 = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double a64 = fabs((double)got[i] - ref64[i]);
        double d64 = fabs(ref64[i]);
        double r64 = a64 / (d64 > floor_d ? d64 : floor_d);
        if (r64 > mr64) mr64 = r64;

        double a32 = fabs((double)got[i] - (double)ref32[i]);
        double d32 = fabs((double)ref32[i]);
        double r32 = a32 / (d32 > floor_d ? d32 : floor_d);
        if (r32 > mr32) mr32 = r32;
    }
    *out_rel64_rms = mr64;
    *out_l2_rel64  = (sum_sq > 0.0) ? sqrt(err_sq / sum_sq) : sqrt(err_sq);
    *out_rel32_rms = mr32;
}

typedef void (*blk128_k1_fn_t)(const uint32_t *, const int8_t *, const float *,
                               const int32_t *, float *, uint32_t);
typedef void (*blk128_kn_fn_t)(const uint32_t *, const int8_t *,
                               const q4_fitq2_blk128_batch_t *, float *, uint32_t);

static int verify_and_bench_blk128(const fq2_code_t *c, uint32_t k,
                                   blk128_k1_fn_t fn_k1, blk128_kn_fn_t fn_kn,
                                   unsigned long long cyc_whole_gemm,
                                   unsigned long long cyc_qw_2048,
                                   unsigned long long cyc_q128_2048,
                                   unsigned long long cyc_epi_f32,
                                   unsigned long long cyc_fin_f32,
                                   unsigned long long unfused_pr149_tot) {
    int fails = 0;
    const float unit_f = u32_to_f32(c->unit_u32);
    q4_fitq2_blk128_batch_t bdesc;
    bdesc.s_a_blk    = g_sc_blk;
    bdesc.sum_a_blk  = g_sum_blk;
    bdesc.acc_tmp    = g_acc_tmp;
    bdesc.a_stride   = 2048u;
    bdesc.blk_stride = 16u;

    /* 1. n_blocks = 0 edge case (must zero y_swz_out cleanly) */
    memset(g_y_swz, 0x5A, (size_t)k * 512u * sizeof(float));
    if (k == 1u) fn_k1(g_tiles, g_a, g_sc_blk, g_sum_blk, g_y_swz, 0u);
    else         fn_kn(g_tiles, g_a, &bdesc, g_y_swz, 0u);
    int nz0 = 0;
    for (uint32_t i = 0u; i < k * 512u; ++i) if (f32_to_u32(g_y_swz[i]) != 0u) nz0++;

    /* 2. n_blocks = 1 (with sum_a, independent C99 reference) */
    double rel_b1 = 0.0, l2_b1 = 0.0, r32_b1 = 0.0;
    eval_blk128_ref_from_i32(c, g_sc_blk, g_sum_blk, 16u, g_srow_f32, k, 1u, g_y_ref64, g_y_ref32);
    memset(g_y_swz, 0x5A, (size_t)k * 512u * sizeof(float));
    memset(g_acc_tmp, 0x5A, (size_t)k * 512u * sizeof(int32_t));
    if (k == 1u) fn_k1(g_tiles, g_a, g_sc_blk, g_sum_blk, g_y_swz, 1u);
    else         fn_kn(g_tiles, g_a, &bdesc, g_y_swz, 1u);
    for (uint32_t t = 0u; t < k; ++t) {
        q4_hvx_fitq2_blk128_finish_f32_512_v81(g_y_swz + t * 512u, g_srow_f32, unit_f, g_y_out + t * 512u);
    }
    err_metrics_f32(g_y_out, g_y_ref64, g_y_ref32, k * 512u, &rel_b1, &l2_b1, &r32_b1);

    /* 3. n_blocks = 2 (sum_a == NULL branchless path, independent C99 reference) */
    double rel_null = 0.0, l2_null = 0.0, r32_null = 0.0;
    eval_blk128_ref_from_i32(c, g_sc_blk, NULL, 16u, g_srow_f32, k, 2u, g_y_ref64, g_y_ref32);
    q4_fitq2_blk128_batch_t bnull = bdesc;
    bnull.sum_a_blk = NULL;
    memset(g_y_swz, 0x5A, (size_t)k * 512u * sizeof(float));
    memset(g_acc_tmp, 0x5A, (size_t)k * 512u * sizeof(int32_t));
    if (k == 1u) fn_k1(g_tiles, g_a, g_sc_blk, NULL, g_y_swz, 2u);
    else         fn_kn(g_tiles, g_a, &bnull, g_y_swz, 2u);
    for (uint32_t t = 0u; t < k; ++t) {
        q4_hvx_fitq2_blk128_finish_f32_512_v81(g_y_swz + t * 512u, g_srow_f32, unit_f, g_y_out + t * 512u);
    }
    err_metrics_f32(g_y_out, g_y_ref64, g_y_ref32, k * 512u, &rel_null, &l2_null, &r32_null);

    /* 4. Full 512x2048 (n_blocks = 16, sum_a != NULL, non-uniform scales!) */
    double rel_b16 = 0.0, l2_b16 = 0.0, r32_b16 = 0.0;
    eval_blk128_ref_from_i32(c, g_sc_blk, g_sum_blk, 16u, g_srow_f32, k, 16u, g_y_ref64, g_y_ref32);
    memset(g_y_swz, 0x5A, (size_t)k * 512u * sizeof(float));
    memset(g_acc_tmp, 0x5A, (size_t)k * 512u * sizeof(int32_t));
    if (k == 1u) fn_k1(g_tiles, g_a, g_sc_blk, g_sum_blk, g_y_swz, 16u);
    else         fn_kn(g_tiles, g_a, &bdesc, g_y_swz, 16u);
    for (uint32_t t = 0u; t < k; ++t) {
        q4_hvx_fitq2_blk128_finish_f32_512_v81(g_y_swz + t * 512u, g_srow_f32, unit_f, g_y_out + t * 512u);
    }
    err_metrics_f32(g_y_out, g_y_ref64, g_y_ref32, k * 512u, &rel_b16, &l2_b16, &r32_b16);

    /* Timed 512x2048 fused kernel (warm cache, matching Section 1) */
    unsigned long long t0 = hexagon_sim_read_pcycles();
    if (k == 1u) fn_k1(g_tiles, g_a, g_sc_blk, g_sum_blk, g_y_swz, 16u);
    else         fn_kn(g_tiles, g_a, &bdesc, g_y_swz, 16u);
    unsigned long long t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_fused_gemm = t1 - t0;

    unsigned long long tot_whole = cyc_whole_gemm + (unsigned long long)k * (cyc_qw_2048 + cyc_epi_f32);
    unsigned long long tot_fused = cyc_fused_gemm + (unsigned long long)k * (cyc_q128_2048 + cyc_fin_f32);
    double vs_whole_pct = 100.0 * ((double)tot_fused - (double)tot_whole) / (double)(tot_whole ? tot_whole : 1ULL);

    int bad = (nz0 != 0 || rel_b1 >= 1e-6 || rel_null >= 1e-6 || rel_b16 >= 1e-6 || l2_b16 >= 1e-6 || r32_b16 >= 1e-6);
    if (bad) fails++;
    printf("  %-5s blk128 k=%u: gemm=%7llu tot=%7llu (whole=%7llu, %+5.2f%%)",
           c->name, (unsigned)k, cyc_fused_gemm, tot_fused, tot_whole, vs_whole_pct);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ == 81)
    if (unfused_pr149_tot > 0ULL) {
        long long saved = (long long)unfused_pr149_tot - (long long)tot_fused;
        double saved_pct = 100.0 * (double)saved / (double)unfused_pr149_tot;
        printf(" | vs #1858 unfused(%7llu): %+lld pcyc (%+.2f%%)",
               unfused_pr149_tot, -saved, -saved_pct);
    }
#else
    (void)unfused_pr149_tot;
#endif
    printf(" | nz0=%d rel64(b1=%.2e,null=%.2e,b16=%.2e,l2=%.2e) rel32=%.2e %s\n",
           nz0, rel_b1, rel_null, rel_b16, l2_b16, r32_b16, bad ? "FAIL" : "PASS");
    (void)l2_b1; (void)r32_b1; (void)l2_null; (void)r32_null;
    return fails;
}

int main(void) {
    int fails = 0;
    uint32_t sd = 0x2026F172u;
    for (uint32_t i = 0u; i < 128u * 32u * 32u; ++i) g_tiles[i] = xs32(&sd);
    for (uint32_t i = 0u; i < 8u * 2048u; ++i) {
        g_a[i] = (int8_t)((int32_t)(xs32(&sd) % 255u) - 127);
        g_x[i] = sinf((float)(i * 17u + 5u) * 0.031f) * 3.75f;
    }
    for (uint32_t r = 0u; r < 512u; ++r) {
        float sv = (r == 0u) ? 1.5e-5f : ((r == 1u) ? -0.3125f : (0.015f + 0.09f * ((float)(xs32(&sd) & 4095u) / 4095.0f)));
        g_srow_f32[r] = sv;
        g_srow_f16[r] = f32_to_f16_simple(sv);
    }

    unsigned long long cyc_fq1p5[5] = {0}, cyc_fq3[5] = {0}, cyc_fq4[5] = {0};

    printf("=== 1. Production V7 Barbell Whole-Token TILE32 Ladder (512x2048, kt=128) ===\n");
    fails += verify_and_bench_ladder(&FQ2_FQ1P5,
                                     q4_hvx_fitq2_fq1p5_tile32_k1_v81,
                                     q4_hvx_fitq2_fq1p5_tile32_k2_v81,
                                     q4_hvx_fitq2_fq1p5_tile32_k4_v81,
                                     q4_hvx_fitq2_fq1p5_tile32_k6_v81,
                                     q4_hvx_fitq2_fq1p5_tile32_k8_v81,
                                     cyc_fq1p5);
    fails += verify_and_bench_ladder(&FQ2_FQ3,
                                     q4_hvx_fitq2_fq3_tile32_k1_v81,
                                     q4_hvx_fitq2_fq3_tile32_k2_v81,
                                     q4_hvx_fitq2_fq3_tile32_k4_v81,
                                     q4_hvx_fitq2_fq3_tile32_k6_v81,
                                     q4_hvx_fitq2_fq3_tile32_k8_v81,
                                     cyc_fq3);
    fails += verify_and_bench_ladder(&FQ2_FQ4,
                                     q4_hvx_fitq2_fq4_tile32_k1_v81,
                                     q4_hvx_fitq2_fq4_tile32_k2_v81,
                                     q4_hvx_fitq2_fq4_tile32_k4_v81,
                                     q4_hvx_fitq2_fq4_tile32_k6_v81,
                                     q4_hvx_fitq2_fq4_tile32_k8_v81,
                                     cyc_fq4);

    /* =====================================================================
     * 2. Direct 128B-Aligned FP32 s_row Epilogue vs Shipped FP16 s_row
     * ===================================================================== */
    printf("\n=== 2. Direct 128B-Aligned FP32 s_row Epilogue vs FP16 s_row ===\n");
    const int32_t max_sum = 2048 * 127;
    const int64_t bias256 = (int64_t)max_sum * (int64_t)Q4_FITQ2_FQ3_C256;
    const int32_t bias_r_i = (int32_t)(bias256 & 255LL);
    const int32_t bias_q   = (int32_t)((bias256 - (int64_t)bias_r_i) >> 8);
    const float   bias_r   = (float)bias_r_i * (1.0f / 256.0f);
    const float   sm_fq3   = 0.0078125f * u32_to_f32(FQ2_FQ3.unit_u32);
    for (uint32_t i = 0u; i < 512u; ++i) {
        g_acc_got[i] = bias_q + (int32_t)(xs32(&sd) % 20001u) - 10000;
    }
    q4_hvx_fitq2_epilogue_f32_512_v81(g_acc_got, g_srow_f32, sm_fq3, bias_q, bias_r, g_y_out);
    unsigned long long t0 = hexagon_sim_read_pcycles();
    q4_hvx_fitq2_epilogue_f32_512_v81(g_acc_got, g_srow_f32, sm_fq3, bias_q, bias_r, g_y_out);
    unsigned long long t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_epi_f32 = t1 - t0;

    q4_hvx_fitq_epilogue_512_asm_v81(g_acc_got, g_srow_f16, sm_fq3, bias_q, bias_r, g_y_out2);
    t0 = hexagon_sim_read_pcycles();
    q4_hvx_fitq_epilogue_512_asm_v81(g_acc_got, g_srow_f16, sm_fq3, bias_q, bias_r, g_y_out2);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_epi_f16 = t1 - t0;

    double epi_max_rel = 0.0;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            uint32_t row = lane * 16u + r;
            int64_t d256 = 256LL * (int64_t)g_acc_got[r * 32u + lane] - bias256;
            double ref = ((double)d256 / 256.0) * (double)sm_fq3 * (double)g_srow_f32[row];
            double den = fabs(ref) > 1e-30 ? fabs(ref) : 1.0;
            double rel = fabs((double)g_y_out[row] - ref) / den;
            if (rel > epi_max_rel) epi_max_rel = rel;
        }
    }
    if (epi_max_rel >= 5e-7) fails++;
    printf("[EPILOGUE 512] FP32=%llu pcyc (max_rel=%.3e) vs FP16=%llu pcyc -> %.2fx speedup\n",
           cyc_epi_f32, epi_max_rel, cyc_epi_f16,
           (double)cyc_epi_f16 / (double)(cyc_epi_f32 ? cyc_epi_f32 : 1ULL));

    /* =====================================================================
     * 3. Software-Pipelined Block-128 A8 Quantizer Parity & Speedup
     * ===================================================================== */
    printf("\n=== 3. Pipelined Block-128 A8 Quantizer (ties-to-even + 1e-8f floor + n_blocks=0,1,2,16) ===\n");
    static float g_x_tie[2048u] __attribute__((aligned(128)));
    memset(g_x_tie, 0, sizeof(g_x_tie));
    g_x_tie[0] = 127.0f;  g_x_tie[1] = 0.5f;   g_x_tie[2] = 1.5f;  g_x_tie[3] = 2.5f;
    g_x_tie[4] = -0.5f;   g_x_tie[5] = -1.5f;  g_x_tie[6] = -2.5f; g_x_tie[7] = -127.0f;
    for (uint32_t i = 8u; i < 128u; ++i) g_x_tie[i] = sinf((float)i * 1.3f) * 37.25f;
    /* Block 1: all zeros -> exact 1e-8f floor */
    for (uint32_t b = 2u; b < 16u; ++b) {
        float amp = (b & 1u) ? 0.25f : 12.5f;
        for (uint32_t i = 0u; i < 128u; ++i) {
            g_x_tie[b * 128u + i] = cosf((float)(b * 128u + i) * 0.071f) * amp;
        }
    }
    const uint32_t test_nblks[4] = { 0u, 1u, 2u, 16u };
    for (int ti = 0; ti < 4; ++ti) {
        uint32_t nb = test_nblks[ti];
        memset(g_a, 0x5A, 2048u);
        quantize_a8_block128_ref(g_x_tie, nb, g_a_ref, g_sc_ref, g_sum_ref);
        q4_hvx_fitq2_quant_blk128_i8_sum_v81(g_x_tie, nb, g_a, g_sc_blk, g_sum_blk);
        int tie_err = 0, max_d = 0, sum_err = 0;
        double sc_rel = 0.0;
        for (uint32_t i = 0u; i < nb * 128u; ++i) {
            int d = (int)g_a[i] - (int)g_a_ref[i]; if (d < 0) d = -d;
            if (d > max_d) max_d = d;
            if (i < 256u && d != 0) tie_err++;
        }
        for (uint32_t b = 0u; b < nb; ++b) {
            int32_t s_chk = 0;
            for (uint32_t i = 0u; i < 128u; ++i) s_chk += (int32_t)g_a[b * 128u + i];
            if (g_sum_blk[b] != s_chk || g_sum_blk[b] != g_sum_ref[b]) sum_err++;
            double rel = fabs((double)g_sc_blk[b] - (double)g_sc_ref[b]) / (fabs((double)g_sc_ref[b]) + 1e-30);
            if (rel > sc_rel) sc_rel = rel;
        }
        if (tie_err != 0 || max_d > 1 || sum_err != 0 || sc_rel > 1e-6) fails++;
        printf("  quant_blk128 nb=%2u: ties_err=%d max_d=%d sum_err=%d sc_rel=%.2e %s\n",
               (unsigned)nb, tie_err, max_d, sum_err, sc_rel,
               (tie_err == 0 && max_d <= 1 && sum_err == 0 && sc_rel <= 1e-6) ? "PASS" : "FAIL");
    }

    /* Exhaustive llama.cpp#33166 guard: verify ALL 255 exact integers [-127..+127]
     * (including all multiples of 4 and 0) and half-integers [-63.5..+63.5] quantize
     * with 0 single-element diff vs nearbyintf()! */
    static float g_x_int[4u * 128u] __attribute__((aligned(128)));
    for (int i = 0; i < 128; ++i) {
        g_x_int[i]       = (float)(i - 127);                 /* -127..0 (amax=127) */
        g_x_int[128 + i] = (float)i;                         /* 0..+127 (amax=127) */
        g_x_int[256 + i] = (i == 0) ? 127.0f : ((float)(i - 64) + 0.5f); /* -62.5..+63.5 ties */
        g_x_int[384 + i] = 0.0f;                             /* exact all-zero block -> 1e-8f floor */
    }
    quantize_a8_block128_ref(g_x_int, 4u, g_a_ref, g_sc_ref, g_sum_ref);
    q4_hvx_fitq2_quant_blk128_i8_sum_v81(g_x_int, 4u, g_a, g_sc_blk, g_sum_blk);
    int int_mism = 0, int_sum_err = 0;
    for (uint32_t i = 0u; i < 512u; ++i) if (g_a[i] != g_a_ref[i]) int_mism++;
    for (uint32_t b = 0u; b < 4u; ++b) if (g_sum_blk[b] != g_sum_ref[b]) int_sum_err++;
    if (int_mism != 0 || int_sum_err != 0) fails++;
    printf("  quant_blk128 exhaustive[-127..127 + ties + zero]: mism=%d sum_err=%d %s\n",
           int_mism, int_sum_err, (int_mism == 0 && int_sum_err == 0) ? "PASS" : "FAIL");

    float sc_w = 0.0f; int32_t sum_w = 0;
    q4_hvx_fitq2_quant_blk128_i8_sum_v81(g_x, 16u, g_a, g_sc_blk, g_sum_blk);
    t0 = hexagon_sim_read_pcycles();
    q4_hvx_fitq2_quant_blk128_i8_sum_v81(g_x, 16u, g_a, g_sc_blk, g_sum_blk);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_q128_2048 = t1 - t0;

    q4_hvx_quant_vec_i8_sum_asm_v81(g_x, 2048u, g_a, &sc_w, &sum_w);
    t0 = hexagon_sim_read_pcycles();
    q4_hvx_quant_vec_i8_sum_asm_v81(g_x, 2048u, g_a, &sc_w, &sum_w);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_qw_2048 = t1 - t0;

    q4_hvx_fitq2_quant_blk128_i8_sum_v81(g_x, 4u, g_a, g_sc_blk, g_sum_blk);
    t0 = hexagon_sim_read_pcycles();
    q4_hvx_fitq2_quant_blk128_i8_sum_v81(g_x, 4u, g_a, g_sc_blk, g_sum_blk);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_q128_512 = t1 - t0;

    q4_hvx_quant_vec_i8_sum_asm_v81(g_x, 512u, g_a, &sc_w, &sum_w);
    t0 = hexagon_sim_read_pcycles();
    q4_hvx_quant_vec_i8_sum_asm_v81(g_x, 512u, g_a, &sc_w, &sum_w);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_qw_512 = t1 - t0;

    printf("[QUANT K=2048] pipelined blk128=%llu pcyc (PR#149 was 2805) vs whole=%llu pcyc (delta=%+lld pcyc)\n",
           cyc_q128_2048, cyc_qw_2048, (long long)cyc_q128_2048 - (long long)cyc_qw_2048);
    printf("[QUANT K=512 ] pipelined blk128=%llu pcyc (PR#149 was  753) vs whole=%llu pcyc (delta=%+lld pcyc)\n",
           cyc_q128_512, cyc_qw_512, (long long)cyc_q128_512 - (long long)cyc_qw_512);

    /* =====================================================================
     * 4. Fused In-Kernel Block-128 Dynamic A8 Parity (vs FP64) & A/B Proof
     * ===================================================================== */
    printf("\n=== 4. Fused In-Kernel Block-128 Dynamic A8 (512x2048, 16 blocks, non-uniform scales) ===\n");
    /* Time blk128 final FP32 s_row deswizzle epilogue */
    q4_hvx_fitq2_blk128_finish_f32_512_v81(g_y_swz, g_srow_f32, u32_to_f32(FQ2_FQ3.unit_u32), g_y_out);
    t0 = hexagon_sim_read_pcycles();
    q4_hvx_fitq2_blk128_finish_f32_512_v81(g_y_swz, g_srow_f32, u32_to_f32(FQ2_FQ3.unit_u32), g_y_out);
    t1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_fin_f32 = t1 - t0;
    printf("[BLK128 FINISH 512] FP32=%llu pcyc (vs whole-tok FP32 epilogue=%llu pcyc)\n",
           cyc_fin_f32, cyc_epi_f32);

    /* Generate 4 tokens with strongly non-uniform per-block amplitudes (0.05..15.0) */
    for (uint32_t t = 0u; t < 4u; ++t) {
        for (uint32_t b = 0u; b < 16u; ++b) {
            float amp = 0.05f + 0.95f * (float)((b * 5u + t * 3u) & 15u);
            for (uint32_t i = 0u; i < 128u; ++i) {
                g_x[t * 2048u + b * 128u + i] = sinf((float)(t * 313u + b * 71u + i * 19u + 3u) * 0.043f) * amp;
            }
        }
        q4_hvx_fitq2_quant_blk128_i8_sum_v81(g_x + t * 2048u, 16u,
                                             g_a + t * 2048u,
                                             g_sc_blk + t * 16u,
                                             g_sum_blk + t * 16u);
    }

    /* Normative PR #149 (#1858) unfused block-128 512x2048 totals for before/after comparison:
     *   fq1p5: k1=76509, k4=146745 | fq3: k1=90909, k4=147129 | fq4: k1=146445, k4=193353 */
    fails += precompute_blk128_i32(&FQ2_FQ1P5, q4_hvx_fitq2_fq1p5_tile32_k4_v81);
    fails += verify_and_bench_blk128(&FQ2_FQ1P5, 1u,
                                     q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81, NULL,
                                     cyc_fq1p5[0], cyc_qw_2048, cyc_q128_2048, cyc_epi_f32, cyc_fin_f32,
                                     76509ULL);
    fails += verify_and_bench_blk128(&FQ2_FQ1P5, 2u,
                                     NULL, q4_hvx_fitq2_fq1p5_tile32_blk128_k2_v81,
                                     cyc_fq1p5[1], cyc_qw_2048, cyc_q128_2048, cyc_epi_f32, cyc_fin_f32,
                                     0ULL);
    fails += verify_and_bench_blk128(&FQ2_FQ1P5, 4u,
                                     NULL, q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81,
                                     cyc_fq1p5[2], cyc_qw_2048, cyc_q128_2048, cyc_epi_f32, cyc_fin_f32,
                                     146745ULL);

    fails += precompute_blk128_i32(&FQ2_FQ3, q4_hvx_fitq2_fq3_tile32_k4_v81);
    fails += verify_and_bench_blk128(&FQ2_FQ3, 1u,
                                     q4_hvx_fitq2_fq3_tile32_blk128_k1_v81, NULL,
                                     cyc_fq3[0], cyc_qw_2048, cyc_q128_2048, cyc_epi_f32, cyc_fin_f32,
                                     90909ULL);
    fails += verify_and_bench_blk128(&FQ2_FQ3, 2u,
                                     NULL, q4_hvx_fitq2_fq3_tile32_blk128_k2_v81,
                                     cyc_fq3[1], cyc_qw_2048, cyc_q128_2048, cyc_epi_f32, cyc_fin_f32,
                                     0ULL);
    fails += verify_and_bench_blk128(&FQ2_FQ3, 4u,
                                     NULL, q4_hvx_fitq2_fq3_tile32_blk128_k4_v81,
                                     cyc_fq3[2], cyc_qw_2048, cyc_q128_2048, cyc_epi_f32, cyc_fin_f32,
                                     147129ULL);

    fails += precompute_blk128_i32(&FQ2_FQ4, q4_hvx_fitq2_fq4_tile32_k4_v81);
    fails += verify_and_bench_blk128(&FQ2_FQ4, 1u,
                                     q4_hvx_fitq2_fq4_tile32_blk128_k1_v81, NULL,
                                     cyc_fq4[0], cyc_qw_2048, cyc_q128_2048, cyc_epi_f32, cyc_fin_f32,
                                     146445ULL);
    fails += verify_and_bench_blk128(&FQ2_FQ4, 4u,
                                     NULL, q4_hvx_fitq2_fq4_tile32_blk128_k4_v81,
                                     cyc_fq4[2], cyc_qw_2048, cyc_q128_2048, cyc_epi_f32, cyc_fin_f32,
                                     193353ULL);

    printf("\nFITQ2 PROD SIM SUMMARY: fails=%d\n", fails);
    return fails ? 1 : 0;
}
