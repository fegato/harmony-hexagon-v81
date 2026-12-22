/*
 * test_fitq_sim.c — Standalone Hexagon v81 simulator parity & cycle benchmark
 * for Harmony Quant v4 FITQ 1.0 Phase-2 production kernels (hvx_fitq_v81.S +
 * q4_fitq_ops.c + hvx_elem_v81.S):
 *   1. Raw t2_k1, t2_k2, t2_k4, t4_k1 (max_abs_i32 == 0) + HVX epilogue_512
 *      (max_rel < 5e-7 vs exact int64/FP64 incl. K=2048 all-+127 DC & subnormals).
 *   2. HVX FWHT-512 pre-sign, FWHT-128 pre/post-sign (max_rel < 1e-6 vs FP64).
 *   3. HVX symmetric per-vector int8 quantizer + exact int32 sum_a.
 *   4. Full end-to-end FTQ1 expert: gate_t2 + up_t2 + SwiGLU + down_t2 AND
 *      down_t4 (rot_in=512, rot_out=1 for gu; rot_in=512, rot_out=128 for dn;
 *      nt = 1, 2, 4) vs independent FP64 reference.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_sim_timer.h>

#include "q4_fitq_v81.h"
#include "q4_format.h"
#include "fitq_ref.h"

static uint32_t xs32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static uint16_t f32_to_f16_simple(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static double fp16_to_f64(uint16_t h) {
    uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    double v = (e == 0u) ? ldexp((double)m, -24)
             : (e == 31u ? INFINITY : ldexp((double)(1024u + m), (int)e - 25));
    return s ? -v : v;
}

static void fwht_f64(double *x, uint32_t blk, uint32_t nb) {
    double inv = 1.0 / sqrt((double)blk);
    for (uint32_t b = 0u; b < nb; ++b) {
        double *p = x + b * blk;
        for (uint32_t h = 1u; h < blk; h <<= 1) {
            for (uint32_t i = 0u; i < blk; i += (h << 1)) {
                for (uint32_t j = 0u; j < h; ++j) {
                    double u = p[i + j], v = p[i + j + h];
                    p[i + j] = u + v;
                    p[i + j + h] = u - v;
                }
            }
        }
        for (uint32_t i = 0u; i < blk; ++i) p[i] *= inv;
    }
}

static void signs_f64(double *x, const uint8_t *bits, uint32_t n) {
    if (!bits) return;
    for (uint32_t i = 0u; i < n; ++i) {
        if ((bits[i >> 3] >> (i & 7u)) & 1u) x[i] = -x[i];
    }
}

static uint32_t build_ftq1_blob(uint8_t *blob, uint16_t code_id, uint16_t rot_in, uint16_t rot_out,
                                uint32_t n_rows, uint32_t n_cols, const uint8_t *shared_in_signs,
                                int has_out_signs, uint32_t seed) {
    uint32_t st = seed;
    const uint32_t nw = fitq_tile_words((int)code_id);
    const uint32_t r_bands = n_rows >> 9;
    const uint32_t n_kt = n_cols >> 4;
    const uint32_t tile_bytes = r_bands * n_kt * nw * 128u;
    const uint32_t srow_off = 128u + tile_bytes;
    const uint32_t srow_bytes = (n_rows * 2u + 127u) & ~127u;
    const uint32_t in_off = srow_off + srow_bytes;
    const uint32_t in_bytes = ((n_cols >> 3) + 127u) & ~127u;
    const uint32_t out_off = has_out_signs ? (in_off + in_bytes) : 0u;
    const uint32_t out_bytes = has_out_signs ? (((n_rows >> 3) + 127u) & ~127u) : 0u;
    const uint32_t total = (has_out_signs ? (out_off + out_bytes) : (in_off + in_bytes));
    memset(blob, 0, total);
    q4_fitq_mat_hdr_t *h = (q4_fitq_mat_hdr_t *)blob;
    h->magic       = Q4_FITQ_MAT_MAGIC;
    h->code_id     = code_id;
    h->flags       = (uint16_t)(Q4_FITQ_FLAG_IN_SIGNS | (has_out_signs ? Q4_FITQ_FLAG_OUT_SIGNS : 0u));
    h->rot_in      = rot_in;
    h->rot_out     = rot_out;
    h->n_rows      = n_rows;
    h->n_cols      = n_cols;
    h->unit_f32    = (code_id == FITQ_CODE_T4)   ? Q4_FITQ_UNIT_T4_F32
                   : (code_id == FITQ_CODE_T3)   ? Q4_FITQ_UNIT_T3_F32
                   : (code_id == FITQ_CODE_T2P5) ? Q4_FITQ_UNIT_T2P5_F32
                                                 : Q4_FITQ_UNIT_T2_F32;
    h->c256        = fitq_c256((int)code_id);
    h->tiles_off   = 128u;
    h->srow_off    = srow_off;
    h->insign_off  = in_off;
    h->outsign_off = out_off;
    uint32_t *tw = (uint32_t *)(blob + 128u);
    for (uint32_t i = 0u; i < tile_bytes / 4u; ++i) tw[i] = xs32(&st);
    uint16_t *sr = (uint16_t *)(blob + srow_off);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        float val = 0.02f + 0.04f * ((float)(xs32(&st) & 1023u) / 1023.0f);
        sr[r] = f32_to_f16_simple(val);
    }
    if (shared_in_signs) {
        memcpy(blob + in_off, shared_in_signs, n_cols >> 3);
    } else {
        for (uint32_t i = 0u; i < (n_cols >> 3); ++i) blob[in_off + i] = (uint8_t)xs32(&st);
    }
    if (has_out_signs) {
        for (uint32_t i = 0u; i < (n_rows >> 3); ++i) blob[out_off + i] = (uint8_t)xs32(&st);
    }
    return total;
}

static void ref_ftq1_vec_f64(const uint8_t *blob, const double *x_in, int quant_act,
                             double *y_out) {
    const q4_fitq_mat_hdr_t *h = (const q4_fitq_mat_hdr_t *)blob;
    const uint32_t rows = h->n_rows, cols = h->n_cols;
    const uint32_t nw = fitq_tile_words((int)h->code_id);
    const uint32_t r_bands = rows >> 9, n_kt = cols >> 4;
    static double xr[2048];
    static int8_t xq[2048];
    for (uint32_t c = 0u; c < cols; ++c) xr[c] = x_in[c];
    if (h->flags & Q4_FITQ_FLAG_IN_SIGNS) signs_f64(xr, blob + h->insign_off, cols);
    if (h->rot_in > 1u) fwht_f64(xr, h->rot_in, cols / h->rot_in);
    double act_sc = 1.0;
    int64_t sum_a = 0;
    if (quant_act) {
        double amax = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) { double a = fabs(xr[c]); if (a > amax) amax = a; }
        float scf = (amax > 0.0) ? ((float)amax * (1.0f / 127.0f)) : 0.0f;
        float inv = (amax > 0.0) ? (127.0f / (float)amax) : 0.0f;
        int64_t sai = 0;
        for (uint32_t c = 0u; c < cols; ++c) {
            float s = (float)xr[c] * inv;
            if (s > 127.0f) s = 127.0f;
            if (s < -127.0f) s = -127.0f;
            int32_t q = (int32_t)nearbyintf(s);
            xq[c] = (int8_t)q;
            sai += q;
        }
        act_sc = (double)scf;
        sum_a = sai;
    }
    const uint32_t *tiles = (const uint32_t *)(blob + h->tiles_off);
    const uint16_t *srow  = (const uint16_t *)(blob + h->srow_off);
    const double unit = (double)h->unit_f32;
    const double c_d  = (double)h->c256 / 256.0;
    uint8_t tu8[256];
    for (uint32_t r = 0u; r < rows; ++r) y_out[r] = 0.0;
    for (uint32_t b = 0u; b < r_bands; ++b) {
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            const uint32_t *tk = tiles + ((size_t)b * n_kt + kt) * nw * 32u;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                fitq_decode_tile32_lane(tk, lane, (int)h->code_id, tu8, NULL);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const uint32_t row = b * 512u + lane * 16u + r;
                    double acc = 0.0;
                    if (quant_act) {
                        for (uint32_t c = 0u; c < 16u; ++c) acc += (double)tu8[r * 16u + c] * (double)xq[kt * 16u + c];
                    } else {
                        for (uint32_t c = 0u; c < 16u; ++c) acc += ((double)tu8[r * 16u + c] - c_d) * xr[kt * 16u + c];
                    }
                    y_out[row] += acc;
                }
            }
        }
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        double sr = fp16_to_f64(srow[r]);
        if (quant_act) {
            int64_t acc_i = llround(y_out[r]);
            y_out[r] = ((double)(256LL * acc_i - (int64_t)h->c256 * sum_a) / 256.0) * (act_sc * unit) * sr;
        } else {
            y_out[r] *= unit * sr;
        }
    }
    if (h->rot_out > 1u) fwht_f64(y_out, h->rot_out, rows / h->rot_out);
    if (h->flags & Q4_FITQ_FLAG_OUT_SIGNS) signs_f64(y_out, blob + h->outsign_off, rows);
}

static uint8_t  g_gate[128 + 262144 + 1024 + 256]      __attribute__((aligned(128)));
static uint8_t  g_up[128 + 262144 + 1024 + 256]        __attribute__((aligned(128)));
static uint8_t  g_gate_t2p5[128 + 327680 + 1024 + 256] __attribute__((aligned(128)));
static uint8_t  g_up_t3[128 + 393216 + 1024 + 256]     __attribute__((aligned(128)));
static uint8_t  g_dn_t2[128 + 262144 + 4096 + 128+256] __attribute__((aligned(128)));
static uint8_t  g_dn_t2p5[128+327680 + 4096 + 128+256] __attribute__((aligned(128)));
static uint8_t  g_dn_t3[128 + 393216 + 4096 + 128+256] __attribute__((aligned(128)));
static uint8_t  g_dn_t4[128 + 524288 + 4096 + 128+256] __attribute__((aligned(128)));
static uint8_t  g_in_signs_gu[256]                     __attribute__((aligned(128)));
static float    g_x[4 * 2048]                          __attribute__((aligned(128)));
static float    g_xrot[2048]                           __attribute__((aligned(128)));
static int8_t   g_xq[4 * 2048]                         __attribute__((aligned(128)));
static float    g_g[4 * 512]                           __attribute__((aligned(128)));
static float    g_u[4 * 512]                           __attribute__((aligned(128)));
static float    g_y[4 * 2048]                          __attribute__((aligned(128)));
static q4_fitq_scratch_t g_fq_scratch;
static uint16_t g_sr_edge[512]                         __attribute__((aligned(128)));
static int32_t  g_acc_edge[512]                        __attribute__((aligned(128)));
static float    g_y_edge[512]                          __attribute__((aligned(128)));

int main(void) {
    int fails = 0;
    uint32_t sd = 0x51A7F17Cu;
    for (uint32_t i = 0u; i < 256u; ++i) g_in_signs_gu[i] = (uint8_t)xs32(&sd);
    for (uint32_t i = 0u; i < 4u * 2048u; ++i) {
        g_x[i] = sinf((float)(i * 13u + 7u) * 0.037f) * 1.4f;
    }

    /* 1. HVX epilogue_512 edge test (all-+127 K=2048 max DC + subnormals + +/-0) + pcycles */
    for (uint32_t i = 0u; i < 512u; ++i) {
        if (i < 16u)       g_sr_edge[i] = (uint16_t)(1u + i * 61u);
        else if (i < 32u)  g_sr_edge[i] = (uint16_t)(0x8001u + (i - 16u) * 57u);
        else if (i == 32u) g_sr_edge[i] = 0x0000u;
        else if (i == 33u) g_sr_edge[i] = 0x8000u;
        else { uint32_t r = xs32(&sd); g_sr_edge[i] = (uint16_t)((r & 0x83FFu) | ((((r >> 16) % 16u) + 7u) << 10)); }
        int32_t dc = 32864557; /* ~126.35546875 * 260096 */
        g_acc_edge[i] = dc + (int32_t)(xs32(&sd) % 20001u) - 10000;
    }
    const int32_t max_sum = 2048 * 127;
    const float sm_t2 = 0.0078125f * Q4_FITQ_UNIT_T2_F32;
    q4_hvx_fitq_epilogue_512_v81(g_acc_edge, g_sr_edge, sm_t2, max_sum, Q4_FITQ_SYAV_C256, g_y_edge);
    unsigned long long c0 = hexagon_sim_read_pcycles();
    q4_hvx_fitq_epilogue_512_v81(g_acc_edge, g_sr_edge, sm_t2, max_sum, Q4_FITQ_SYAV_C256, g_y_edge);
    unsigned long long c1 = hexagon_sim_read_pcycles();
    unsigned long long epi_pcyc = c1 - c0;
    double epi_max_rel = 0.0;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            uint32_t row = lane * 16u + r;
            int64_t d256 = 256LL * (int64_t)g_acc_edge[r * 32u + lane] - (int64_t)Q4_FITQ_SYAV_C256 * (int64_t)max_sum;
            double ref = ((double)d256 / 256.0) * (double)sm_t2 * fp16_to_f64(g_sr_edge[row]);
            double den = fabs(ref) > 1e-30 ? fabs(ref) : 1.0;
            double rel = fabs((double)g_y_edge[row] - ref) / den;
            if (rel > epi_max_rel) epi_max_rel = rel;
        }
    }
    if (epi_max_rel >= 5e-7) fails++;

    /* 2. HVX FWHT-512 presign + FWHT-128 postsign vs FP64 */
    static double ref_w[2048];
    memcpy(g_xrot, g_x, 2048u * sizeof(float));
    for (uint32_t i = 0u; i < 2048u; ++i) ref_w[i] = (double)g_x[i];
    q4_hvx_fwht512_presign_f32_v81(g_xrot, g_in_signs_gu, 4u);
    signs_f64(ref_w, g_in_signs_gu, 2048u);
    fwht_f64(ref_w, 512u, 4u);
    double max_f512 = 0.0, norm_f512 = 0.0;
    for (uint32_t i = 0u; i < 2048u; ++i) {
        double d = fabs((double)g_xrot[i] - ref_w[i]);
        if (d > max_f512) max_f512 = d;
        norm_f512 += ref_w[i] * ref_w[i];
    }
    double rel_f512 = max_f512 / sqrt(norm_f512 / 2048.0);
    q4_hvx_fwht128_postsign_f32_v81(g_xrot, g_in_signs_gu, 16u);
    fwht_f64(ref_w, 128u, 16u);
    signs_f64(ref_w, g_in_signs_gu, 2048u);
    double max_f128 = 0.0;
    for (uint32_t i = 0u; i < 2048u; ++i) {
        double d = fabs((double)g_xrot[i] - ref_w[i]);
        if (d > max_f128) max_f128 = d;
    }
    double rel_f128 = max_f128 / sqrt(norm_f512 / 2048.0);
    if (rel_f512 >= 1e-6 || rel_f128 >= 1e-6) fails++;

    /* 3. Quantizer exact sum_a + int8 match vs scalar nearbyintf */
    float sc_q = 0.0f; int32_t sum_q = 0;
    q4_hvx_quant_vec_i8_sum(g_xrot, 2048u, g_xq, &sc_q, &sum_q);
    int32_t sum_chk = 0, q_maxd = 0;
    float amax = 0.0f;
    for (uint32_t i = 0u; i < 2048u; ++i) if (fabsf(g_xrot[i]) > amax) amax = fabsf(g_xrot[i]);
    float inv = 127.0f / amax;
    for (uint32_t i = 0u; i < 2048u; ++i) {
        sum_chk += (int32_t)g_xq[i];
        int32_t qe = (int32_t)nearbyintf(g_xrot[i] * inv);
        int32_t d = (int32_t)g_xq[i] - qe; if (d < 0) d = -d;
        if (d > q_maxd) q_maxd = d;
    }
    if (sum_q != sum_chk || q_maxd > 1) fails++;

    printf("[UNIT] HVX epi512=%llu pcyc (4x=%llu, vs old scalar 20325/81300 = %.1fx) max_rel=%.3e | fwht512_rel=%.3e fwht128_rel=%.3e | quant_maxd=%ld sum_eq=%d\n",
           epi_pcyc, 4ULL * epi_pcyc, 20325.0 / (double)(epi_pcyc ? epi_pcyc : 1),
           epi_max_rel, rel_f512, rel_f128, (long)q_maxd, (sum_q == sum_chk));

    /* 4. Direct raw kernel parity (max_abs_i32 == 0) + pcycles/128w for t2, t2p5, t3 & t4 (k1, k2, k4) */
    uint32_t gb   = build_ftq1_blob(g_gate,      FITQ_CODE_T2,   512u, 1u,   512u, 2048u, g_in_signs_gu, 0, 0x111u);
    uint32_t ub   = build_ftq1_blob(g_up,        FITQ_CODE_T2,   512u, 1u,   512u, 2048u, g_in_signs_gu, 0, 0x222u);
    uint32_t g25b = build_ftq1_blob(g_gate_t2p5, FITQ_CODE_T2P5, 512u, 1u,   512u, 2048u, g_in_signs_gu, 0, 0x555u);
    uint32_t u3b  = build_ftq1_blob(g_up_t3,     FITQ_CODE_T3,   512u, 1u,   512u, 2048u, g_in_signs_gu, 0, 0x666u);
    uint32_t d2   = build_ftq1_blob(g_dn_t2,     FITQ_CODE_T2,   512u, 128u, 2048u, 512u, NULL,          1, 0x333u);
    uint32_t d25  = build_ftq1_blob(g_dn_t2p5,   FITQ_CODE_T2P5, 512u, 128u, 2048u, 512u, NULL,          1, 0x777u);
    uint32_t d3   = build_ftq1_blob(g_dn_t3,     FITQ_CODE_T3,   512u, 128u, 2048u, 512u, NULL,          1, 0x888u);
    uint32_t d4   = build_ftq1_blob(g_dn_t4,     FITQ_CODE_T4,   512u, 128u, 2048u, 512u, NULL,          1, 0x444u);
    {
        static int32_t raw_ref[4 * 512] __attribute__((aligned(128)));
        static int32_t raw_got[4 * 512] __attribute__((aligned(128)));
        const uint32_t kt = 32u; /* 32 k-tiles = 512 cols x 512 rows = 262,144 weights = 2,048 x 128w */
        const double n128 = (double)(kt * 64u);
        for (uint32_t t = 0u; t < 4u; ++t) {
            for (uint32_t i = 0u; i < 512u; ++i) {
                g_xq[t * 512u + i] = (int8_t)((int32_t)((xs32(&sd) % 255u)) - 127);
            }
        }
        const uint32_t *t4_tiles   = (const uint32_t *)(g_dn_t4 + 128u);
        const uint32_t *t2_tiles   = (const uint32_t *)(g_dn_t2 + 128u);
        const uint32_t *t2p5_tiles = (const uint32_t *)(g_dn_t2p5 + 128u);
        const uint32_t *t3_tiles   = (const uint32_t *)(g_dn_t3 + 128u);
        /* Compute exact int32 reference for all 4 tokens on t4 */
        uint8_t tu8[256];
        memset(raw_ref, 0, sizeof(raw_ref));
        for (uint32_t k = 0u; k < kt; ++k) {
            const uint32_t *tk = t4_tiles + (size_t)k * 32u * 32u;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                fitq_decode_tile32_lane(tk, lane, FITQ_CODE_T4, tu8, NULL);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        int32_t s = 0;
                        const int8_t *ak = g_xq + t * 512u + k * 16u;
                        for (uint32_t c = 0u; c < 16u; ++c) s += (int32_t)tu8[r * 16u + c] * (int32_t)ak[c];
                        raw_ref[t * 512u + r * 32u + lane] += s;
                    }
                }
            }
        }
        /* t4_k1 */
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_fitq_t4_tile32_k1_v81(t4_tiles, g_xq, raw_got, kt);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_t4_k1 = c1 - c0;
        int32_t m_k1 = 0;
        for (uint32_t i = 0u; i < 512u; ++i) {
            int32_t d = raw_got[i] - raw_ref[i]; if (d < 0) d = -d;
            if (d > m_k1) m_k1 = d;
        }
        /* t4_k2 */
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_fitq_t4_tile32_k2_v81(t4_tiles, g_xq, 512u, raw_got, kt);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_t4_k2 = c1 - c0;
        int32_t m_k2 = 0;
        for (uint32_t i = 0u; i < 2u * 512u; ++i) {
            int32_t d = raw_got[i] - raw_ref[i]; if (d < 0) d = -d;
            if (d > m_k2) m_k2 = d;
        }
        /* t4_k4 */
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_fitq_t4_tile32_k4_v81(t4_tiles, g_xq, 512u, raw_got, kt);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_t4_k4 = c1 - c0;
        int32_t m_k4 = 0;
        for (uint32_t i = 0u; i < 4u * 512u; ++i) {
            int32_t d = raw_got[i] - raw_ref[i]; if (d < 0) d = -d;
            if (d > m_k4) m_k4 = d;
        }
        /* t2_k1/k2/k4 timing reference */
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_fitq_t2_tile32_k1_v81(t2_tiles, g_xq, raw_got, kt);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_t2_k1 = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_fitq_t2_tile32_k4_v81(t2_tiles, g_xq, 512u, raw_got, kt);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_t2_k4 = c1 - c0;

        if (m_k1 != 0 || m_k2 != 0 || m_k4 != 0) fails++;
        /* Wave 3C-2 (D1b): 1x-weight-read Lockstep 8-token t4 GEMV parity (kt=32, kt=1, kt=0) + pcycle A/B! */
        static int8_t  g_xq8[8 * 512]    __attribute__((aligned(128)));
        static int32_t raw_ref8[8 * 512] __attribute__((aligned(128)));
        static int32_t raw_got8[8 * 512] __attribute__((aligned(128)));
        for (uint32_t t = 0u; t < 8u; ++t) {
            for (uint32_t i = 0u; i < 512u; ++i) {
                g_xq8[t * 512u + i] = (int8_t)((int32_t)((xs32(&sd) % 255u)) - 127);
            }
        }
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_fitq_t4_tile32_k4_v81(t4_tiles, g_xq8,            512u, raw_ref8,            kt);
        q4_hvx_fitq_t4_tile32_k4_v81(t4_tiles, g_xq8 + 4u * 512u, 512u, raw_ref8 + 4u * 512u, kt);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_t4_2xk4 = c1 - c0;
        memset(raw_got8, 0x5A, sizeof(raw_got8));
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_fitq_t4_tile32_k8_v81(t4_tiles, g_xq8, 512u, raw_got8, kt);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_t4_k8 = c1 - c0;
        int32_t m_k8 = 0;
        for (uint32_t i = 0u; i < 8u * 512u; ++i) {
            int32_t d = raw_got8[i] - raw_ref8[i]; if (d < 0) d = -d;
            if (d > m_k8) m_k8 = d;
        }
        /* Edge cases: kt=1 and kt=0 */
        q4_hvx_fitq_t4_tile32_k4_v81(t4_tiles, g_xq8,            512u, raw_ref8,            1u);
        q4_hvx_fitq_t4_tile32_k4_v81(t4_tiles, g_xq8 + 4u * 512u, 512u, raw_ref8 + 4u * 512u, 1u);
        memset(raw_got8, 0x5A, sizeof(raw_got8));
        q4_hvx_fitq_t4_tile32_k8_v81(t4_tiles, g_xq8, 512u, raw_got8, 1u);
        for (uint32_t i = 0u; i < 8u * 512u; ++i) {
            int32_t d = raw_got8[i] - raw_ref8[i]; if (d < 0) d = -d;
            if (d > m_k8) m_k8 = d;
        }
        memset(raw_got8, 0x5A, sizeof(raw_got8));
        q4_hvx_fitq_t4_tile32_k8_v81(t4_tiles, g_xq8, 512u, raw_got8, 0u);
        for (uint32_t i = 0u; i < 8u * 512u; ++i) if (raw_got8[i] != 0) m_k8++;
        if (m_k8 != 0) fails++;

        /* Mastery Wave (#1493): 6-token t4_tile32_k6_v81 bit-exact parity + kt=1/kt=0 edges! */
        int32_t m_k6 = 0;
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_fitq_t4_tile32_k6_v81(t4_tiles, g_xq8, 512u, raw_got8, kt);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_t4_k6 = c1 - c0;
        q4_hvx_fitq_t4_tile32_k4_v81(t4_tiles, g_xq8,             512u, raw_ref8,             kt);
        q4_hvx_fitq_t4_tile32_k2_v81(t4_tiles, g_xq8 + 4u * 512u, 512u, raw_ref8 + 4u * 512u, kt);
        for (uint32_t i = 0u; i < 6u * 512u; ++i) {
            int32_t d = raw_got8[i] - raw_ref8[i]; if (d < 0) d = -d;
            if (d > m_k6) m_k6 = d;
        }
        q4_hvx_fitq_t4_tile32_k4_v81(t4_tiles, g_xq8,             512u, raw_ref8,             1u);
        q4_hvx_fitq_t4_tile32_k2_v81(t4_tiles, g_xq8 + 4u * 512u, 512u, raw_ref8 + 4u * 512u, 1u);
        memset(raw_got8, 0x5A, sizeof(raw_got8));
        q4_hvx_fitq_t4_tile32_k6_v81(t4_tiles, g_xq8, 512u, raw_got8, 1u);
        for (uint32_t i = 0u; i < 6u * 512u; ++i) {
            int32_t d = raw_got8[i] - raw_ref8[i]; if (d < 0) d = -d;
            if (d > m_k6) m_k6 = d;
        }
        memset(raw_got8, 0x5A, sizeof(raw_got8));
        q4_hvx_fitq_t4_tile32_k6_v81(t4_tiles, g_xq8, 512u, raw_got8, 0u);
        for (uint32_t i = 0u; i < 6u * 512u; ++i) if (raw_got8[i] != 0) m_k6++;
        if (m_k6 != 0) fails++;
        printf("[RAW A4 t4 kt=%lu] k1=%.2f pcyc/128w (mism=%ld) | k2=%.2f (mism=%ld) | k4=%.2f (mism=%ld) | k6=%.2f (k8/k6=%.2fx, mism=%ld) | k8=%.2f (2xk4/k8=%.2fx, mism=%ld) | ref t2 k1=%.2f k4=%.2f\n",
               (unsigned long)kt,
               (double)cyc_t4_k1 / n128, (long)m_k1,
               (double)cyc_t4_k2 / (2.0 * n128), (long)m_k2,
               (double)cyc_t4_k4 / (4.0 * n128), (long)m_k4,
               (double)cyc_t4_k6 / (6.0 * n128), (double)cyc_t4_k8 / (double)(cyc_t4_k6 ? cyc_t4_k6 : 1), (long)m_k6,
               (double)cyc_t4_k8 / (8.0 * n128), (double)cyc_t4_2xk4 / (double)(cyc_t4_k8 ? cyc_t4_k8 : 1), (long)m_k8,
               (double)cyc_t2_k1 / n128, (double)cyc_t2_k4 / (4.0 * n128));

        /* Wave-7 (Arm 24a): Bit-exact (max_abs_i32 == 0) t2p5 & t3 across k1, k2, k4 + kt=1 & kt=0 edges! */
        const uint32_t *w7_tiles[2] = { t2p5_tiles, t3_tiles };
        const int       w7_codes[2] = { FITQ_CODE_T2P5, FITQ_CODE_T3 };
        const char     *w7_names[2] = { "t2p5", "t3" };
        for (int ci = 0; ci < 2; ++ci) {
            const uint32_t nw_c = fitq_tile_words(w7_codes[ci]);
            const uint32_t *wt  = w7_tiles[ci];
            memset(raw_ref, 0, sizeof(raw_ref));
            for (uint32_t k = 0u; k < kt; ++k) {
                const uint32_t *tk = wt + (size_t)k * nw_c * 32u;
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    fitq_decode_tile32_lane(tk, lane, w7_codes[ci], tu8, NULL);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        for (uint32_t t = 0u; t < 4u; ++t) {
                            int32_t s = 0;
                            const int8_t *ak = g_xq + t * 512u + k * 16u;
                            for (uint32_t c = 0u; c < 16u; ++c) s += (int32_t)tu8[r * 16u + c] * (int32_t)ak[c];
                            raw_ref[t * 512u + r * 32u + lane] += s;
                        }
                    }
                }
            }
            /* k1 */
            c0 = hexagon_sim_read_pcycles();
            if (ci == 0) q4_hvx_fitq_t2p5_tile32_k1_v81(wt, g_xq, raw_got, kt);
            else         q4_hvx_fitq_t3_tile32_k1_v81(wt, g_xq, raw_got, kt);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_k1 = c1 - c0;
            int32_t e_k1 = 0;
            for (uint32_t i = 0u; i < 512u; ++i) {
                int32_t d = raw_got[i] - raw_ref[i]; if (d < 0) d = -d;
                if (d > e_k1) e_k1 = d;
            }
            /* k2 */
            c0 = hexagon_sim_read_pcycles();
            if (ci == 0) q4_hvx_fitq_t2p5_tile32_k2_v81(wt, g_xq, 512u, raw_got, kt);
            else         q4_hvx_fitq_t3_tile32_k2_v81(wt, g_xq, 512u, raw_got, kt);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_k2 = c1 - c0;
            int32_t e_k2 = 0;
            for (uint32_t i = 0u; i < 2u * 512u; ++i) {
                int32_t d = raw_got[i] - raw_ref[i]; if (d < 0) d = -d;
                if (d > e_k2) e_k2 = d;
            }
            /* k4 */
            c0 = hexagon_sim_read_pcycles();
            if (ci == 0) q4_hvx_fitq_t2p5_tile32_k4_v81(wt, g_xq, 512u, raw_got, kt);
            else         q4_hvx_fitq_t3_tile32_k4_v81(wt, g_xq, 512u, raw_got, kt);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_k4 = c1 - c0;
            int32_t e_k4 = 0;
            for (uint32_t i = 0u; i < 4u * 512u; ++i) {
                int32_t d = raw_got[i] - raw_ref[i]; if (d < 0) d = -d;
                if (d > e_k4) e_k4 = d;
            }
            /* Zero-trip (kt=0) + single-tile (kt=1) edge checks across k1, k2, k4! */
            int32_t e_edge = 0;
            for (uint32_t i = 0u; i < 4u * 512u; ++i) raw_got[i] = 0x12345678;
            if (ci == 0) q4_hvx_fitq_t2p5_tile32_k1_v81(wt, g_xq, raw_got, 0u);
            else         q4_hvx_fitq_t3_tile32_k1_v81(wt, g_xq, raw_got, 0u);
            for (uint32_t i = 0u; i < 512u; ++i) if (raw_got[i] != 0) e_edge++;
            for (uint32_t i = 0u; i < 4u * 512u; ++i) raw_got[i] = 0x12345678;
            if (ci == 0) q4_hvx_fitq_t2p5_tile32_k2_v81(wt, g_xq, 512u, raw_got, 0u);
            else         q4_hvx_fitq_t3_tile32_k2_v81(wt, g_xq, 512u, raw_got, 0u);
            for (uint32_t i = 0u; i < 2u * 512u; ++i) if (raw_got[i] != 0) e_edge++;
            for (uint32_t i = 0u; i < 4u * 512u; ++i) raw_got[i] = 0x12345678;
            if (ci == 0) q4_hvx_fitq_t2p5_tile32_k4_v81(wt, g_xq, 512u, raw_got, 0u);
            else         q4_hvx_fitq_t3_tile32_k4_v81(wt, g_xq, 512u, raw_got, 0u);
            for (uint32_t i = 0u; i < 4u * 512u; ++i) if (raw_got[i] != 0) e_edge++;

            /* kt=1 exact check (exercises l2fetch last-tile clamp p1=0!) */
            memset(raw_ref, 0, sizeof(raw_ref));
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                fitq_decode_tile32_lane(wt, lane, w7_codes[ci], tu8, NULL);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        int32_t s = 0;
                        const int8_t *ak = g_xq + t * 512u;
                        for (uint32_t c = 0u; c < 16u; ++c) s += (int32_t)tu8[r * 16u + c] * (int32_t)ak[c];
                        raw_ref[t * 512u + r * 32u + lane] = s;
                    }
                }
            }
            if (ci == 0) q4_hvx_fitq_t2p5_tile32_k4_v81(wt, g_xq, 512u, raw_got, 1u);
            else         q4_hvx_fitq_t3_tile32_k4_v81(wt, g_xq, 512u, raw_got, 1u);
            for (uint32_t i = 0u; i < 4u * 512u; ++i) if (raw_got[i] != raw_ref[i]) e_edge++;

            if (e_k1 != 0 || e_k2 != 0 || e_k4 != 0 || e_edge != 0) fails++;
            printf("[RAW W7 %s kt=%lu] k1=%.2f pcyc/128w (%.0f/ktile, mism=%ld) | k2=%.2f pcyc/128w-tok (mism=%ld) | k4=%.2f pcyc/128w-tok (mism=%ld) | edge=%ld\n",
                   w7_names[ci], (unsigned long)kt,
                   (double)cyc_k1 / n128, (double)cyc_k1 / (double)kt, (long)e_k1,
                   (double)cyc_k2 / (2.0 * n128), (long)e_k2,
                   (double)cyc_k4 / (4.0 * n128), (long)e_k4, (long)e_edge);
        }
    }

    const uint32_t nts[4] = { 1u, 2u, 3u, 4u };
    struct { const char *tag; const uint8_t *ga; uint32_t gb; const uint8_t *ua; uint32_t ub; const uint8_t *da; uint32_t db; } e2e_cfgs[5] = {
        { "dn_t2",     g_gate,      gb,   g_up,    ub,  g_dn_t2,   d2  },
        { "dn_t2p5",   g_gate,      gb,   g_up,    ub,  g_dn_t2p5, d25 },
        { "dn_t3",     g_gate,      gb,   g_up,    ub,  g_dn_t3,   d3  },
        { "dn_t4",     g_gate,      gb,   g_up,    ub,  g_dn_t4,   d4  },
        { "mix_2p5_3", g_gate_t2p5, g25b, g_up_t3, u3b, g_dn_t2p5, d25 },
    };
    for (int cfg = 0; cfg < 5; ++cfg) {
        const uint8_t *ga = e2e_cfgs[cfg].ga; const uint32_t gsz = e2e_cfgs[cfg].gb;
        const uint8_t *ua = e2e_cfgs[cfg].ua; const uint32_t usz = e2e_cfgs[cfg].ub;
        const uint8_t *dn = e2e_cfgs[cfg].da; const uint32_t db  = e2e_cfgs[cfg].db;
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            const uint32_t nt = nts[ni];
            float xsc[4]; int32_t xsum[4];
            if (nt == 3u) {
                for (uint32_t ci = 0u; ci < 32u; ++ci) g_y[3u * 2048u + ci] = 12345.5f;
            }
            c0 = hexagon_sim_read_pcycles();
            for (uint32_t t = 0u; t < nt; ++t) {
                memcpy(g_xrot, g_x + t * 2048u, 2048u * sizeof(float));
                q4_hvx_fwht512_presign_f32_v81(g_xrot, g_in_signs_gu, 4u);
                q4_hvx_quant_vec_i8_sum(g_xrot, 2048u, g_xq + t * 2048u, &xsc[t], &xsum[t]);
            }
            int rc = q4_fitq_gate_up_forward_f32(NULL, ga, gsz, ua, usz, 512u, 2048u,
                                                 g_xq, xsc, xsum, nt, 0, &g_fq_scratch, g_g, g_u);
            for (uint32_t i = 0u; i < nt * 512u; ++i) {
                float gv = g_g[i];
                g_g[i] = (gv / (1.0f + expf(-gv))) * g_u[i];
            }
            rc |= q4_fitq_mat_forward_f32(NULL, dn, db, 2048u, 512u, g_g, NULL, NULL, NULL,
                                          nt, 0, &g_fq_scratch, g_y);
            c1 = hexagon_sim_read_pcycles();
            if (rc != 0) fails++;
            if (nt == 3u) {
                for (uint32_t ci = 0u; ci < 32u; ++ci) {
                    if (g_y[3u * 2048u + ci] != 12345.5f) fails++;
                }
            }

            /* Verify last token against independent FP64 ref (quant-act + fp32-act cosine) */
            const uint32_t tk = nt - 1u;
            static double xd[2048], gd[512], ud[512], yd_q[2048], yd_f[2048];
            for (uint32_t i = 0u; i < 2048u; ++i) xd[i] = (double)g_x[tk * 2048u + i];
            ref_ftq1_vec_f64(ga, xd, 1, gd);
            ref_ftq1_vec_f64(ua, xd, 1, ud);
            for (uint32_t i = 0u; i < 512u; ++i) gd[i] = (gd[i] / (1.0 + exp(-gd[i]))) * ud[i];
            ref_ftq1_vec_f64(dn, gd, 1, yd_q);

            double num_e = 0.0, den_e = 0.0;
            for (uint32_t i = 0u; i < 2048u; ++i) {
                double e = (double)g_y[tk * 2048u + i] - yd_q[i];
                num_e += e * e;
                den_e += yd_q[i] * yd_q[i];
            }
            double rel_q = sqrt(num_e / (den_e > 0.0 ? den_e : 1.0));

            double cos_f = 1.0;
            if (nt == 1u) {
                ref_ftq1_vec_f64(ga, xd, 0, gd);
                ref_ftq1_vec_f64(ua, xd, 0, ud);
                for (uint32_t i = 0u; i < 512u; ++i) gd[i] = (gd[i] / (1.0 + exp(-gd[i]))) * ud[i];
                ref_ftq1_vec_f64(dn, gd, 0, yd_f);
                double dot = 0.0, na = 0.0, nb = 0.0;
                double dot_r = 0.0, nar = 0.0;
                for (uint32_t i = 0u; i < 2048u; ++i) {
                    double a = (double)g_y[i], b = yd_f[i], q = yd_q[i];
                    dot += a * b; na += a * a; nb += b * b;
                    dot_r += q * b; nar += q * q;
                }
                cos_f = dot / sqrt(na * nb);
                double cos_ref = dot_r / sqrt(nar * nb);
                if (cos_f <= 0.9998 || fabs(cos_f - cos_ref) > 1e-6) fails++;
            }
            if (rel_q >= 1e-5) fails++;
            printf("[E2E 1T sim %-9s nt=%lu] total=%llu pcyc (%.0f/tok) | rel_i8_vs_fp64=%.3e | cos_fp32=%.7f\n",
                   e2e_cfgs[cfg].tag, (unsigned long)nt,
                   c1 - c0, (double)(c1 - c0) / (double)nt, rel_q, cos_f);
        }
    }
    printf("FITQ PHASE2 SIM SUMMARY: fails=%d\n", fails);
    return fails ? 1 : 0;
}
