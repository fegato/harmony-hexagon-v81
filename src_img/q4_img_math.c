/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_math.c — Shared Multi-Threaded CPU/NEON & Hexagon HMX Neural Primitives
 *
 * Exact FP32-accumulated linear algebra for Harmony Image Engine v1.5.0:
 *   - Quantized GEMM: BF16, FP8_E4M3 (per-row / G64), HVX_Q8_G64, HVX_W4_G64
 *     with automatic Hexagon HMX FastRPC offload + 8-thread blocked 4x4 CPU/NEON.
 *   - Exact RMSNorm, affine-free LayerNorm, SiLU, SwiGLU.
 *   - Interleaved 3D/4D mRoPE, full 1D NeoX RoPE, and Partial-64 NeoX RoPE
 *     (BailingMoeV2 partial_rotary_factor = 0.5).
 *   - Multi-head / GQA Flash-style FP32 attention (full bidirectional, causal,
 *     zero-masked padding) with Hexagon SageAttention v1 offload.
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* =========================================================================
 * 1. Exact IEEE FP16 / FP8_E4M3FN / Scale Exponent Decoding Tables
 * ========================================================================= */

static float g_fp8_e4m3_lut[256];
static bool  g_fp8_lut_ready = false;

static void init_fp8_e4m3_lut(void) {
    if (g_fp8_lut_ready) return;
    for (uint32_t code = 0u; code < 256u; code++) {
        const float sign = (code & 0x80u) ? -1.0f : 1.0f;
        const uint32_t exp = (code >> 3) & 0x0Fu;
        const uint32_t man = code & 0x07u;
        float val = 0.0f;
        if (exp == 0x0Fu && man == 0x07u) {
            val = 0.0f; /* E4M3FN NaN sanitized to 0 (matches HVX kernel) */
        } else if (exp == 0u) {
            val = ldexpf((float)man, -9); /* subnormal: man * 2^-9 */
        } else {
            val = ldexpf((float)(8u + man), (int)exp - 10); /* (1 + man/8) * 2^(exp-7) */
        }
        g_fp8_e4m3_lut[code] = sign * val;
    }
    g_fp8_lut_ready = true;
}

float q4_img_fp8_e4m3_to_f32(uint8_t code) {
    if (!g_fp8_lut_ready) init_fp8_e4m3_lut();
    return g_fp8_e4m3_lut[code];
}

float q4_img_fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t frac = (uint32_t)(h & 0x03FFu);
    uint32_t fbits = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            fbits = sign;
        } else {
            float v = ldexpf((float)frac, -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        fbits = sign | 0x7F800000u | (frac << 13);
    } else {
        fbits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    memcpy(&out, &fbits, sizeof(out));
    return out;
}

static float exp2_neg_bias(int8_t bias) {
    return (bias == 0) ? 1.0f : ldexpf(1.0f, -(int)bias);
}

static uint16_t rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static float rd_f32_le(const uint8_t *p) {
    float v = 0.0f;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* =========================================================================
 * 2. Lightweight Portable Thread Count & Parallel Worker Helper
 * ========================================================================= */

uint32_t q4_img_num_cpu_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1L) return 1u;
    if (n > 8L) return 8u;
    return (uint32_t)n;
}

typedef void (*par_fn_t)(void *arg, uint32_t tid, uint32_t n_threads);

typedef struct par_slot {
    par_fn_t fn;
    void    *arg;
    uint32_t tid;
    uint32_t n_threads;
} par_slot_t;

static void *par_trampoline(void *p) {
    par_slot_t *s = (par_slot_t *)p;
    s->fn(s->arg, s->tid, s->n_threads);
    return NULL;
}

static void run_parallel(uint32_t n_tasks, par_fn_t fn, void *arg) {
    uint32_t nt = q4_img_num_cpu_threads();
    if (n_tasks < nt) nt = n_tasks;
    if (nt <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    pthread_t  ths[8];
    par_slot_t slots[8];
    for (uint32_t t = 1u; t < nt; t++) {
        slots[t].fn        = fn;
        slots[t].arg       = arg;
        slots[t].tid       = t;
        slots[t].n_threads = nt;
        if (pthread_create(&ths[t], NULL, par_trampoline, &slots[t]) != 0) {
            /* Fallback: run remaining tasks inline */
            for (uint32_t j = 1u; j < t; j++) pthread_join(ths[j], NULL);
            for (uint32_t j = t; j < nt; j++) fn(arg, j, nt);
            fn(arg, 0u, nt);
            return;
        }
    }
    fn(arg, 0u, nt);
    for (uint32_t t = 1u; t < nt; t++) {
        pthread_join(ths[t], NULL);
    }
}

void q4_img_parallel_run(uint32_t n_tasks, q4_img_par_fn fn, void *arg) {
    if (!fn || n_tasks == 0u) return;
    run_parallel(n_tasks, fn, arg);
}

/* =========================================================================
 * 3. Row Dequantizers (Exact Match to dsp_img/img_gemm.c & pack_image_q4img.py)
 * ========================================================================= */

void q4_img_dequant_weight_row(const q4_img_tensor_desc_t *td,
                               const uint8_t *w_bytes,
                               uint32_t row,
                               float *out_row) {
    const uint32_t K = td->dims[1];
    const float inv_sh = exp2_neg_bias(td->scale_exp_bias);

    if (td->qtype == (uint16_t)Q4_QT_F32) {
        memcpy(out_row, w_bytes + (size_t)row * K * sizeof(float), (size_t)K * sizeof(float));
        return;
    }
    if (td->qtype == (uint16_t)Q4_QT_BF16) {
        const uint16_t *src = (const uint16_t *)(w_bytes + (size_t)row * K * sizeof(uint16_t));
        for (uint32_t k = 0u; k < K; k++) out_row[k] = q4_img_bf16_to_f32(src[k]);
        return;
    }
    if (td->qtype == (uint16_t)Q4_IMG_QT_FP8_E4M3) {
        if (!g_fp8_lut_ready) init_fp8_e4m3_lut();
        const uint8_t *qrow = w_bytes + (size_t)row * K;
        const size_t scale_off = td->plane_off[1]
            ? (size_t)td->plane_off[1]
            : ((((size_t)td->dims[0] * K) + 127u) & ~(size_t)127u);
        const uint32_t sg = td->plane_off[2];
        const uint8_t *sc_base = w_bytes + scale_off;
        if (sg == 64u) {
            const uint32_t ng = K >> 6;
            const uint8_t *sr = sc_base + (size_t)row * ng * sizeof(float);
            for (uint32_t g = 0u; g < ng; g++) {
                const float s = rd_f32_le(sr + (size_t)g * 4u) * inv_sh;
                const uint8_t *qg = qrow + (size_t)g * 64u;
                float *og = out_row + (size_t)g * 64u;
                for (uint32_t i = 0u; i < 64u; i++) og[i] = g_fp8_e4m3_lut[qg[i]] * s;
            }
        } else {
            const float s = rd_f32_le(sc_base + (size_t)row * 4u) * inv_sh;
            for (uint32_t k = 0u; k < K; k++) out_row[k] = g_fp8_e4m3_lut[qrow[k]] * s;
        }
        return;
    }
    if (td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64) {
        const uint32_t tile_idx = row >> 5;
        const uint32_t r        = row & 31u;
        const size_t   tile_b   = (size_t)33u * K;
        const uint8_t *tile     = w_bytes + (size_t)tile_idx * tile_b;
        const int8_t  *qr       = (const int8_t *)(tile + (size_t)r * K);
        const uint32_t ng       = K >> 6;
        const uint8_t *sr       = tile + (size_t)32u * K + (size_t)r * ng * 2u;
        for (uint32_t g = 0u; g < ng; g++) {
            const float s = q4_img_fp16_to_f32(rd_u16_le(sr + 2u * g)) * inv_sh;
            const int8_t *qg = qr + (size_t)g * 64u;
            float *og = out_row + (size_t)g * 64u;
            for (uint32_t i = 0u; i < 64u; i++) og[i] = (float)qg[i] * s;
        }
        return;
    }
    if (td->qtype == (uint16_t)Q4_QT_HVX_W4_G64) {
        const uint32_t tile_idx = row >> 5;
        const uint32_t r        = row & 31u;
        const size_t   tile_b   = (size_t)17u * K;
        const uint8_t *tile     = w_bytes + (size_t)tile_idx * tile_b;
        const uint8_t *qr       = tile + (size_t)r * (K >> 1);
        const uint32_t ng       = K >> 6;
        const uint8_t *sr       = tile + (size_t)16u * K + (size_t)r * ng * 2u;
        for (uint32_t c = 0u; c < K; c += 256u) {
            const uint8_t *blk = qr + (c >> 1);
            const uint32_t g0  = c >> 6;
            const float s0 = q4_img_fp16_to_f32(rd_u16_le(sr + 2u * (g0 + 0u))) * inv_sh;
            const float s1 = q4_img_fp16_to_f32(rd_u16_le(sr + 2u * (g0 + 1u))) * inv_sh;
            const float s2 = q4_img_fp16_to_f32(rd_u16_le(sr + 2u * (g0 + 2u))) * inv_sh;
            const float s3 = q4_img_fp16_to_f32(rd_u16_le(sr + 2u * (g0 + 3u))) * inv_sh;
            for (uint32_t i = 0u; i < 64u; i++) {
                const uint8_t b0 = blk[i];
                const uint8_t b1 = blk[i + 64u];
                out_row[c + i]        = s0 * (float)(2 * (int)(b0 & 0x0Fu) - 15);
                out_row[c + 64u + i]  = s1 * (float)(2 * (int)(b1 & 0x0Fu) - 15);
                out_row[c + 128u + i] = s2 * (float)(2 * (int)(b0 >> 4)    - 15);
                out_row[c + 192u + i] = s3 * (float)(2 * (int)(b1 >> 4)    - 15);
            }
        }
        return;
    }
    memset(out_row, 0, (size_t)K * sizeof(float));
}

/* =========================================================================
 * 4. Multi-Threaded Blocked 4x4 FP32 GEMM (CPU/NEON) & Quantized Dispatch
 * ========================================================================= */

typedef struct f32_gemm_job {
    const float *X;       /* [M, K] */
    const float *W;       /* [N, K] */
    const float *bias;    /* optional [N] */
    float       *Y;       /* [M, y_stride] */
    uint32_t     M;
    uint32_t     N;
    uint32_t     K;
    uint32_t     y_stride;
    bool         accum;
} f32_gemm_job_t;

static void f32_gemm_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f32_gemm_job_t *j = (const f32_gemm_job_t *)arg;
    const uint32_t M = j->M, N = j->N, K = j->K, ys = j->y_stride;
    const uint32_t n_start = (uint32_t)(((uint64_t)N * tid) / nt);
    const uint32_t n_end   = (uint32_t)(((uint64_t)N * (tid + 1u)) / nt);

    uint32_t n = n_start;
    for (; n + 4u <= n_end; n += 4u) {
        const float *w0 = j->W + (size_t)(n + 0u) * K;
        const float *w1 = j->W + (size_t)(n + 1u) * K;
        const float *w2 = j->W + (size_t)(n + 2u) * K;
        const float *w3 = j->W + (size_t)(n + 3u) * K;
        const float b0 = j->bias ? j->bias[n + 0u] : 0.0f;
        const float b1 = j->bias ? j->bias[n + 1u] : 0.0f;
        const float b2 = j->bias ? j->bias[n + 2u] : 0.0f;
        const float b3 = j->bias ? j->bias[n + 3u] : 0.0f;

        uint32_t m = 0u;
        for (; m + 4u <= M; m += 4u) {
            const float *x0 = j->X + (size_t)(m + 0u) * K;
            const float *x1 = j->X + (size_t)(m + 1u) * K;
            const float *x2 = j->X + (size_t)(m + 2u) * K;
            const float *x3 = j->X + (size_t)(m + 3u) * K;

            float c00 = b0, c01 = b1, c02 = b2, c03 = b3;
            float c10 = b0, c11 = b1, c12 = b2, c13 = b3;
            float c20 = b0, c21 = b1, c22 = b2, c23 = b3;
            float c30 = b0, c31 = b1, c32 = b2, c33 = b3;
            for (uint32_t k = 0u; k < K; k++) {
                const float a0 = x0[k], a1 = x1[k], a2 = x2[k], a3 = x3[k];
                const float v0 = w0[k], v1 = w1[k], v2 = w2[k], v3 = w3[k];
                c00 += a0 * v0; c01 += a0 * v1; c02 += a0 * v2; c03 += a0 * v3;
                c10 += a1 * v0; c11 += a1 * v1; c12 += a1 * v2; c13 += a1 * v3;
                c20 += a2 * v0; c21 += a2 * v1; c22 += a2 * v2; c23 += a2 * v3;
                c30 += a3 * v0; c31 += a3 * v1; c32 += a3 * v2; c33 += a3 * v3;
            }
            float *y0 = j->Y + (size_t)(m + 0u) * ys + n;
            float *y1 = j->Y + (size_t)(m + 1u) * ys + n;
            float *y2 = j->Y + (size_t)(m + 2u) * ys + n;
            float *y3 = j->Y + (size_t)(m + 3u) * ys + n;
            if (j->accum) {
                y0[0] += c00; y0[1] += c01; y0[2] += c02; y0[3] += c03;
                y1[0] += c10; y1[1] += c11; y1[2] += c12; y1[3] += c13;
                y2[0] += c20; y2[1] += c21; y2[2] += c22; y2[3] += c23;
                y3[0] += c30; y3[1] += c31; y3[2] += c32; y3[3] += c33;
            } else {
                y0[0] = c00; y0[1] = c01; y0[2] = c02; y0[3] = c03;
                y1[0] = c10; y1[1] = c11; y1[2] = c12; y1[3] = c13;
                y2[0] = c20; y2[1] = c21; y2[2] = c22; y2[3] = c23;
                y3[0] = c30; y3[1] = c31; y3[2] = c32; y3[3] = c33;
            }
        }
        for (; m < M; m++) {
            const float *xm = j->X + (size_t)m * K;
            float c0 = b0, c1 = b1, c2 = b2, c3 = b3;
            for (uint32_t k = 0u; k < K; k++) {
                const float ax = xm[k];
                c0 += ax * w0[k]; c1 += ax * w1[k]; c2 += ax * w2[k]; c3 += ax * w3[k];
            }
            float *ym = j->Y + (size_t)m * ys + n;
            if (j->accum) { ym[0] += c0; ym[1] += c1; ym[2] += c2; ym[3] += c3; }
            else          { ym[0]  = c0; ym[1]  = c1; ym[2]  = c2; ym[3]  = c3; }
        }
    }
    for (; n < n_end; n++) {
        const float *wn = j->W + (size_t)n * K;
        const float bn = j->bias ? j->bias[n] : 0.0f;
        for (uint32_t m = 0u; m < M; m++) {
            const float *xm = j->X + (size_t)m * K;
            float acc = bn;
            for (uint32_t k = 0u; k < K; k++) acc += xm[k] * wn[k];
            if (j->accum) j->Y[(size_t)m * ys + n] += acc;
            else          j->Y[(size_t)m * ys + n]  = acc;
        }
    }
}

void q4_img_gemm_f32_mt(const float *X,
                        const float *W,
                        const float *bias,
                        float *Y,
                        uint32_t M,
                        uint32_t N,
                        uint32_t K,
                        uint32_t y_stride,
                        bool accum) {
    if (!X || !W || !Y || M == 0u || N == 0u || K == 0u) return;
    if (y_stride < N) y_stride = N;
    f32_gemm_job_t job = { X, W, bias, Y, M, N, K, y_stride, accum };
    const uint32_t work = (N >= 16u) ? (N / 4u) : 1u;
    run_parallel(work, f32_gemm_worker, &job);
}

/* Tile-wise streaming dequant + 4x4 GEMM: keeps scratch <= 32*K*4 B (~1.5 MB) per thread! */
typedef struct qgemm_job {
    const q4_img_tensor_desc_t *td;
    const uint8_t              *w_bytes;
    const float                *X;
    const float                *bias;
    float                      *Y;
    uint32_t                    M;
    uint32_t                    N;
    uint32_t                    K;
    uint32_t                    y_stride;
    bool                        accum;
} qgemm_job_t;

static void qgemm_worker(void *arg, uint32_t tid, uint32_t nt) {
    const qgemm_job_t *j = (const qgemm_job_t *)arg;
    const uint32_t M = j->M, N = j->N, K = j->K, ys = j->y_stride;
    const uint32_t n_start = (uint32_t)(((uint64_t)N * tid) / nt);
    const uint32_t n_end   = (uint32_t)(((uint64_t)N * (tid + 1u)) / nt);
    if (n_start >= n_end) return;

    float *w_blk = (float *)malloc((size_t)4u * K * sizeof(float));
    if (!w_blk) return;

    uint32_t n = n_start;
    for (; n + 4u <= n_end; n += 4u) {
        float *w0 = w_blk + (size_t)0u * K;
        float *w1 = w_blk + (size_t)1u * K;
        float *w2 = w_blk + (size_t)2u * K;
        float *w3 = w_blk + (size_t)3u * K;
        q4_img_dequant_weight_row(j->td, j->w_bytes, n + 0u, w0);
        q4_img_dequant_weight_row(j->td, j->w_bytes, n + 1u, w1);
        q4_img_dequant_weight_row(j->td, j->w_bytes, n + 2u, w2);
        q4_img_dequant_weight_row(j->td, j->w_bytes, n + 3u, w3);
        const float b0 = j->bias ? j->bias[n + 0u] : 0.0f;
        const float b1 = j->bias ? j->bias[n + 1u] : 0.0f;
        const float b2 = j->bias ? j->bias[n + 2u] : 0.0f;
        const float b3 = j->bias ? j->bias[n + 3u] : 0.0f;

        uint32_t m = 0u;
        for (; m + 4u <= M; m += 4u) {
            const float *x0 = j->X + (size_t)(m + 0u) * K;
            const float *x1 = j->X + (size_t)(m + 1u) * K;
            const float *x2 = j->X + (size_t)(m + 2u) * K;
            const float *x3 = j->X + (size_t)(m + 3u) * K;
            float c00 = b0, c01 = b1, c02 = b2, c03 = b3;
            float c10 = b0, c11 = b1, c12 = b2, c13 = b3;
            float c20 = b0, c21 = b1, c22 = b2, c23 = b3;
            float c30 = b0, c31 = b1, c32 = b2, c33 = b3;
            for (uint32_t k = 0u; k < K; k++) {
                const float a0 = x0[k], a1 = x1[k], a2 = x2[k], a3 = x3[k];
                const float v0 = w0[k], v1 = w1[k], v2 = w2[k], v3 = w3[k];
                c00 += a0 * v0; c01 += a0 * v1; c02 += a0 * v2; c03 += a0 * v3;
                c10 += a1 * v0; c11 += a1 * v1; c12 += a1 * v2; c13 += a1 * v3;
                c20 += a2 * v0; c21 += a2 * v1; c22 += a2 * v2; c23 += a2 * v3;
                c30 += a3 * v0; c31 += a3 * v1; c32 += a3 * v2; c33 += a3 * v3;
            }
            float *y0 = j->Y + (size_t)(m + 0u) * ys + n;
            float *y1 = j->Y + (size_t)(m + 1u) * ys + n;
            float *y2 = j->Y + (size_t)(m + 2u) * ys + n;
            float *y3 = j->Y + (size_t)(m + 3u) * ys + n;
            if (j->accum) {
                y0[0] += c00; y0[1] += c01; y0[2] += c02; y0[3] += c03;
                y1[0] += c10; y1[1] += c11; y1[2] += c12; y1[3] += c13;
                y2[0] += c20; y2[1] += c21; y2[2] += c22; y2[3] += c23;
                y3[0] += c30; y3[1] += c31; y3[2] += c32; y3[3] += c33;
            } else {
                y0[0] = c00; y0[1] = c01; y0[2] = c02; y0[3] = c03;
                y1[0] = c10; y1[1] = c11; y1[2] = c12; y1[3] = c13;
                y2[0] = c20; y2[1] = c21; y2[2] = c22; y2[3] = c23;
                y3[0] = c30; y3[1] = c31; y3[2] = c32; y3[3] = c33;
            }
        }
        for (; m < M; m++) {
            const float *xm = j->X + (size_t)m * K;
            float c0 = b0, c1 = b1, c2 = b2, c3 = b3;
            for (uint32_t k = 0u; k < K; k++) {
                const float ax = xm[k];
                c0 += ax * w0[k]; c1 += ax * w1[k]; c2 += ax * w2[k]; c3 += ax * w3[k];
            }
            float *ym = j->Y + (size_t)m * ys + n;
            if (j->accum) { ym[0] += c0; ym[1] += c1; ym[2] += c2; ym[3] += c3; }
            else          { ym[0]  = c0; ym[1]  = c1; ym[2]  = c2; ym[3]  = c3; }
        }
    }
    for (; n < n_end; n++) {
        q4_img_dequant_weight_row(j->td, j->w_bytes, n, w_blk);
        const float bn = j->bias ? j->bias[n] : 0.0f;
        for (uint32_t m = 0u; m < M; m++) {
            const float *xm = j->X + (size_t)m * K;
            float acc = bn;
            for (uint32_t k = 0u; k < K; k++) acc += xm[k] * w_blk[k];
            if (j->accum) j->Y[(size_t)m * ys + n] += acc;
            else          j->Y[(size_t)m * ys + n]  = acc;
        }
    }
    free(w_blk);
}

int q4_img_linear_q(q4_img_fastrpc_t *rpc,
                    const q4_img_tensor_desc_t *td,
                    const uint8_t *w_host,
                    uint64_t w_dsp_va,
                    bool w_is_va40,
                    const float *bias_f32,
                    const float *X,
                    float *Y,
                    uint32_t M,
                    uint32_t y_stride,
                    bool accum,
                    uint64_t *io_pcycles) {
    if (!td || !w_host || !X || !Y || M == 0u) return Q4_IMG_ERR_ARG;
    const uint32_t N = td->dims[0];
    const uint32_t K = td->dims[1];
    if (N == 0u || K == 0u) return Q4_IMG_ERR_ARG;
    if (y_stride < N) y_stride = N;

    /* Opportunistic Hexagon HMX dispatch when weight is already mapped in cDSP VA */
    if (rpc && w_dsp_va != 0ULL) {
        q4_img_dsp_caps_t caps;
        q4_img_fastrpc_get_caps(rpc, &caps);
        const bool k_ok = (td->qtype == (uint16_t)Q4_QT_BF16)
                        ? ((K & 31u) == 0u)
                        : ((K & 63u) == 0u);
        const bool qt_ok = (td->qtype == (uint16_t)Q4_IMG_QT_FP8_E4M3 ||
                            td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64 ||
                            td->qtype == (uint16_t)Q4_QT_HVX_W4_G64 ||
                            td->qtype == (uint16_t)Q4_QT_BF16);
        if (caps.dsp_active && qt_ok && k_ok && (N & 31u) == 0u && M >= 1u) {
            const size_t x_bytes = (size_t)M * K * sizeof(float);
            const size_t y_bytes = (size_t)M * y_stride * sizeof(float);
            const size_t b_bytes = bias_f32 ? ((size_t)N * sizeof(float)) : 0u;
            const size_t x_al    = (x_bytes + 4095u) & ~(size_t)4095u;
            const size_t y_al    = (y_bytes + 4095u) & ~(size_t)4095u;
            const size_t b_al    = (b_bytes + 4095u) & ~(size_t)4095u;
            void *io_h = NULL;
            uint64_t io_va = 0ULL;
            bool io_40 = false;
            if (q4_img_fastrpc_get_scratch(rpc, Q4_IMG_RPC_SCRATCH_ACT, x_al + y_al + b_al, false,
                                           &io_h, &io_va, &io_40) == Q4_IMG_OK &&
                io_h && io_va != 0ULL && !io_40) {
                uint8_t *base = (uint8_t *)io_h;
                memcpy(base, X, x_bytes);
                if (accum) memcpy(base + x_al, Y, y_bytes);
                if (bias_f32) memcpy(base + x_al + y_al, bias_f32, b_bytes);

                q4_img_gemm_params_t gp;
                memset(&gp, 0, sizeof(gp));
                gp.w.base_va64      = w_dsp_va;
                gp.w.bias_va64      = bias_f32 ? (io_va + x_al + y_al) : 0ULL;
                gp.w.n_rows         = N;
                gp.w.k_cols         = K;
                gp.w.qtype          = td->qtype;
                gp.w.layout_mode    = td->layout_mode;
                gp.w.scale_exp_bias = td->scale_exp_bias;
                gp.w.flags          = td->flags;
                gp.w.fwht_seed      = td->fwht_seed;
                gp.w.is_va40        = w_is_va40 ? 1u : 0u;
                gp.w.scale_group    = td->plane_off[2];
                gp.x_va             = io_va;
                gp.y_va             = io_va + x_al;
                gp.m_tokens         = M;
                gp.y_stride         = y_stride;
                gp.flags            = accum ? Q4_IMG_OP_FLAG_ACCUM_Y : 0u;

                uint64_t pc = 0ULL;
                int drc = q4_img_fastrpc_gemm(rpc, &gp, &pc);
                if (drc == Q4_IMG_OK) {
                    memcpy(Y, base + x_al, y_bytes);
                    if (io_pcycles) *io_pcycles += pc;
                    return Q4_IMG_OK;
                }
            }
        }
    }

    qgemm_job_t job = { td, w_host, X, bias_f32, Y, M, N, K, y_stride, accum };
    const uint32_t work = (N >= 16u) ? (N / 4u) : 1u;
    run_parallel(work, qgemm_worker, &job);
    return Q4_IMG_OK;
}

/* =========================================================================
 * 5. Exact Norms, Activations, RoPE & Multi-Head / GQA Attention
 * ========================================================================= */

void q4_img_rmsnorm_rows(const float *x,
                         const float *gamma,
                         float *y,
                         uint32_t n_rows,
                         uint32_t dim,
                         float eps) {
    if (!x || !y || n_rows == 0u || dim == 0u) return;
    const double inv_d = 1.0 / (double)dim;
    for (uint32_t r = 0u; r < n_rows; r++) {
        const float *xr = x + (size_t)r * dim;
        float       *yr = y + (size_t)r * dim;
        double sum_sq = 0.0;
        for (uint32_t i = 0u; i < dim; i++) {
            double v = (double)xr[i];
            sum_sq += v * v;
        }
        const float inv = (float)(1.0 / sqrt(sum_sq * inv_d + (double)eps));
        if (gamma) {
            for (uint32_t i = 0u; i < dim; i++) yr[i] = xr[i] * inv * gamma[i];
        } else {
            for (uint32_t i = 0u; i < dim; i++) yr[i] = xr[i] * inv;
        }
    }
}

void q4_img_layernorm_noaffine_rows(const float *x,
                                    float *y,
                                    uint32_t n_rows,
                                    uint32_t dim,
                                    float eps) {
    if (!x || !y || n_rows == 0u || dim == 0u) return;
    const double inv_d = 1.0 / (double)dim;
    for (uint32_t r = 0u; r < n_rows; r++) {
        const float *xr = x + (size_t)r * dim;
        float       *yr = y + (size_t)r * dim;
        double sum = 0.0;
        for (uint32_t i = 0u; i < dim; i++) sum += (double)xr[i];
        const double mean = sum * inv_d;
        double var = 0.0;
        for (uint32_t i = 0u; i < dim; i++) {
            double d = (double)xr[i] - mean;
            var += d * d;
        }
        const double inv = 1.0 / sqrt(var * inv_d + (double)eps);
        for (uint32_t i = 0u; i < dim; i++) {
            yr[i] = (float)(((double)xr[i] - mean) * inv);
        }
    }
}

typedef struct silu_job {
    float  *x;
    size_t  n;
} silu_job_t;

static void silu_worker(void *arg, uint32_t tid, uint32_t nt) {
    const silu_job_t *j = (const silu_job_t *)arg;
    const size_t i0 = (j->n * tid) / nt;
    const size_t i1 = (j->n * (tid + 1u)) / nt;
    float *x = j->x;
    for (size_t i = i0; i < i1; i++) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

void q4_img_silu_inplace(float *x, size_t n) {
    if (!x || n == 0u) return;
    if (n < 4096u) {
        for (size_t i = 0u; i < n; i++) {
            float v = x[i];
            x[i] = v / (1.0f + expf(-v));
        }
        return;
    }
    silu_job_t job = { x, n };
    run_parallel(8u, silu_worker, &job);
}

void q4_img_apply_rope_interleaved(float *x,
                                   const float *cos_tab,
                                   const float *sin_tab,
                                   uint32_t n_tok,
                                   uint32_t n_heads,
                                   uint32_t head_dim) {
    const uint32_t half = head_dim >> 1;
    for (uint32_t t = 0u; t < n_tok; t++) {
        const float *ct = cos_tab + (size_t)t * half;
        const float *st = sin_tab + (size_t)t * half;
        for (uint32_t h = 0u; h < n_heads; h++) {
            float *xh = x + ((size_t)t * n_heads + h) * head_dim;
            for (uint32_t i = 0u; i < half; i++) {
                const float x0 = xh[2u * i + 0u];
                const float x1 = xh[2u * i + 1u];
                const float c  = ct[i];
                const float s  = st[i];
                xh[2u * i + 0u] = x0 * c - x1 * s;
                xh[2u * i + 1u] = x0 * s + x1 * c;
            }
        }
    }
}

/* NeoX half-split RoPE: rotates [0..rot_dim/2 - 1] with [rot_dim/2..rot_dim - 1]
 * and leaves [rot_dim..head_dim - 1] strictly untouched (rot_dim=64 for BailingMoeV2,
 * rot_dim=128 for Qwen2 connector!). */
void q4_img_apply_rope_neox_partial(float *x,
                                    uint32_t n_tok,
                                    uint32_t n_heads,
                                    uint32_t head_dim,
                                    uint32_t rot_dim,
                                    float rope_theta) {
    if (!x || n_tok == 0u || n_heads == 0u || rot_dim == 0u || rot_dim > head_dim || (rot_dim & 1u) != 0u) {
        return;
    }
    const uint32_t half = rot_dim >> 1;
    double inv_freq[64];
    if (half > 64u) return;
    for (uint32_t i = 0u; i < half; i++) {
        inv_freq[i] = 1.0 / pow((double)rope_theta, (double)(2u * i) / (double)rot_dim);
    }
    for (uint32_t t = 0u; t < n_tok; t++) {
        float c_v[64], s_v[64];
        for (uint32_t i = 0u; i < half; i++) {
            double ang = (double)t * inv_freq[i];
            c_v[i] = (float)cos(ang);
            s_v[i] = (float)sin(ang);
        }
        for (uint32_t h = 0u; h < n_heads; h++) {
            float *xh = x + ((size_t)t * n_heads + h) * head_dim;
            for (uint32_t i = 0u; i < half; i++) {
                const float x0 = xh[i];
                const float x1 = xh[i + half];
                xh[i]        = x0 * c_v[i] - x1 * s_v[i];
                xh[i + half] = x1 * c_v[i] + x0 * s_v[i];
            }
        }
    }
}

typedef struct attn_job {
    const float *Q;        /* [n_q, n_heads, head_dim] */
    const float *K;        /* [n_kv, n_kv_heads, head_dim] */
    const float *V;        /* [n_kv, n_kv_heads, head_dim] */
    float       *O;        /* [n_q, n_heads, head_dim] */
    const uint8_t *kv_mask;/* optional [n_kv]: 1=valid, 0=masked pad */
    uint32_t     n_q;
    uint32_t     n_kv;
    uint32_t     n_heads;
    uint32_t     n_kv_heads;
    uint32_t     head_dim;
    bool         causal;
    float        scale;
} attn_job_t;

static void attn_worker(void *arg, uint32_t tid, uint32_t nt) {
    const attn_job_t *j = (const attn_job_t *)arg;
    const uint32_t n_q = j->n_q, n_kv = j->n_kv, hd = j->head_dim;
    const uint32_t gqa = j->n_heads / j->n_kv_heads;

    float *scores = (float *)malloc((size_t)n_kv * sizeof(float));
    if (!scores) return;

    for (uint32_t h = tid; h < j->n_heads; h += nt) {
        const uint32_t kvh = h / gqa;
        for (uint32_t qi = 0u; qi < n_q; qi++) {
            const float *qh = j->Q + ((size_t)qi * j->n_heads + h) * hd;
            float       *oh = j->O + ((size_t)qi * j->n_heads + h) * hd;
            const uint32_t k_lim = j->causal ? ((qi + 1u < n_kv) ? (qi + 1u) : n_kv) : n_kv;

            float max_s = -1e30f;
            for (uint32_t ki = 0u; ki < k_lim; ki++) {
                if (j->kv_mask && !j->kv_mask[ki]) {
                    scores[ki] = -1e30f;
                    continue;
                }
                const float *kh = j->K + ((size_t)ki * j->n_kv_heads + kvh) * hd;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < hd; d++) dot += qh[d] * kh[d];
                float s = dot * j->scale;
                scores[ki] = s;
                if (s > max_s) max_s = s;
            }

            double sum_e = 0.0;
            for (uint32_t ki = 0u; ki < k_lim; ki++) {
                if (j->kv_mask && !j->kv_mask[ki]) {
                    scores[ki] = 0.0f;
                    continue;
                }
                float e = expf(scores[ki] - max_s);
                scores[ki] = e;
                sum_e += (double)e;
            }
            const float inv_e = (sum_e > 1e-30) ? (float)(1.0 / sum_e) : 0.0f;

            memset(oh, 0, (size_t)hd * sizeof(float));
            for (uint32_t ki = 0u; ki < k_lim; ki++) {
                const float w = scores[ki] * inv_e;
                if (w == 0.0f) continue;
                const float *vh = j->V + ((size_t)ki * j->n_kv_heads + kvh) * hd;
                for (uint32_t d = 0u; d < hd; d++) oh[d] += w * vh[d];
            }
        }
    }
    free(scores);
}

int q4_img_gqa_attention(q4_img_fastrpc_t *rpc,
                         const float *Q,
                         const float *K,
                         const float *V,
                         float *O,
                         const uint8_t *kv_mask,
                         uint32_t n_q,
                         uint32_t n_kv,
                         uint32_t n_heads,
                         uint32_t n_kv_heads,
                         uint32_t head_dim,
                         bool causal,
                         bool use_sage_int8,
                         uint64_t *io_pcycles) {
    if (!Q || !K || !V || !O || n_q == 0u || n_kv == 0u ||
        n_heads == 0u || n_kv_heads == 0u || (n_heads % n_kv_heads) != 0u || head_dim == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const float scale = 1.0f / sqrtf((float)head_dim);

    /* Opportunistic Hexagon FlashAttn / SageAttention v1 offload when unmasked & head_dim==128 */
    if (rpc && !kv_mask && head_dim == 128u) {
        q4_img_dsp_caps_t caps;
        q4_img_fastrpc_get_caps(rpc, &caps);
        if (caps.dsp_active) {
            const size_t q_b = (size_t)n_q * n_heads * head_dim * sizeof(float);
            const size_t k_b = (size_t)n_kv * n_kv_heads * head_dim * sizeof(float);
            const size_t q_al = (q_b + 4095u) & ~(size_t)4095u;
            const size_t k_al = (k_b + 4095u) & ~(size_t)4095u;
            const size_t tot  = q_al * 2u + k_al * 2u;
            void *buf = NULL;
            uint64_t va = 0ULL;
            bool is40 = false;
            if (q4_img_fastrpc_get_scratch(rpc, Q4_IMG_RPC_SCRATCH_ACT, tot, false,
                                           &buf, &va, &is40) == Q4_IMG_OK &&
                buf && va != 0ULL && !is40) {
                uint8_t *b = (uint8_t *)buf;
                memcpy(b, Q, q_b);
                memcpy(b + q_al, K, k_b);
                memcpy(b + q_al + k_al, V, k_b);
                q4_img_attn_params_t ap;
                memset(&ap, 0, sizeof(ap));
                ap.q_va       = va;
                ap.k_va       = va + q_al;
                ap.v_va       = va + q_al + k_al;
                ap.o_va       = va + q_al + 2u * k_al;
                ap.n_q        = n_q;
                ap.n_kv       = n_kv;
                ap.n_heads    = n_heads;
                ap.n_kv_heads = n_kv_heads;
                ap.head_dim   = head_dim;
                ap.mode       = causal ? (uint32_t)Q4_IMG_ATTN_CAUSAL : (uint32_t)Q4_IMG_ATTN_FULL;
                ap.attn_scale = scale;
                ap.flags      = use_sage_int8 ? IMG_ATTN_FLAG_SAGE_INT8_QK : 0u;
                uint64_t pc = 0ULL;
                if (q4_img_fastrpc_attn(rpc, &ap, &pc) == Q4_IMG_OK) {
                    memcpy(O, b + q_al + 2u * k_al, q_b);
                    if (io_pcycles) *io_pcycles += pc;
                    return Q4_IMG_OK;
                }
            }
        }
    }

    attn_job_t job = { Q, K, V, O, kv_mask, n_q, n_kv, n_heads, n_kv_heads, head_dim, causal, scale };
    run_parallel(n_heads, attn_worker, &job);
    return Q4_IMG_OK;
}
