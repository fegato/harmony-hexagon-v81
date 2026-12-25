/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_audio_loader.c — Q4AU v1 Safe mmap Container Loader, FIPS 180-4 SHA-256,
 *                     ARM64 NEON SDOT/FMA Q8_0/Q4_0/F16/BF16/F32 GEMV/GEMM,
 *                     and Core Neural Math Primitives.
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdalign.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1UL << 6)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP_SVE
#define HWCAP_SVE (1UL << 22)
#endif
#ifndef HWCAP2_SVEI8MM
#define HWCAP2_SVEI8MM (1UL << 9)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#if defined(__aarch64__)
/* Hand-scheduled ARM64 SVE-I8MM, I8MM (SMMLA), DOTPROD (SDOT) & Crypto (SHA2) leaf kernels */
extern void  q4aud_blk32_smmla_8x8_aarch64(const int8_t *a_pack, const int8_t *b_pack, int32_t *c_i32);
extern void  q4aud_blk32_sdot_8x8_aarch64(const int8_t *a_pack, const int8_t *b_pack, int32_t *c_i32);
extern void  q4aud_gemm_smmla_8x8_nb_aarch64(const int8_t *a_pk, const float *a_sc,
                                             const int8_t *b_pk, const float *b_sc,
                                             uint32_t nb, float *acc_8x8);
extern void  q4aud_gemm_smmla_4x8_nb_aarch64(const int8_t *a_pk, const float *a_sc,
                                             const int8_t *b_pk, const float *b_sc,
                                             uint32_t nb, float *acc_4x8);
extern void  q4aud_gemm_svei8mm_4x8_nb_aarch64(const int8_t *a_pk, const float *a_sc,
                                               const int8_t *b_pk, const float *b_sc,
                                               uint32_t nb, float *acc_4x8);
extern void  q4aud_gemm_sdot_8x8_nb_aarch64(const int8_t *a_pk, const float *a_sc,
                                            const int8_t *b_pk, const float *b_sc,
                                            uint32_t nb, float *acc_8x8);
extern float q4aud_gemv_q8_0_sdot_aarch64(const uint8_t *w_row, const int8_t *xq, const float *xs, uint32_t nb);
extern float q4aud_gemv_q4_0_sdot_aarch64(const uint8_t *w_row, const int8_t *xq, const float *xs, uint32_t nb);
extern float q4aud_gemv_q5_0_sdot_aarch64(const uint8_t *w_row, const int8_t *xq, const float *xs, uint32_t nb);
extern void  q4aud_gemv_q8_0_4row_sdot_aarch64(const uint8_t *w0, const uint8_t *w1,
                                               const uint8_t *w2, const uint8_t *w3,
                                               const int8_t *xq, const float *xs,
                                               uint32_t nb, float out[4]);
extern void  q4aud_gemv_q4_0_4row_sdot_aarch64(const uint8_t *w0, const uint8_t *w1,
                                               const uint8_t *w2, const uint8_t *w3,
                                               const int8_t *xq, const float *xs,
                                               uint32_t nb, float out[4]);
extern void  q4aud_gemv_q5_0_4row_sdot_aarch64(const uint8_t *w0, const uint8_t *w1,
                                               const uint8_t *w2, const uint8_t *w3,
                                               const int8_t *xq, const float *xs,
                                               uint32_t nb, float out[4]);
extern void  q4aud_gemv_q5_0_4x4_sdot_aarch64(const uint8_t *w_4x4, const int8_t *xq,
                                              const float *xs, uint32_t nb, float out[4]);
extern void  q4aud_sha256_blocks_aarch64(uint32_t state[8], const uint8_t *data,
                                         size_t n_blocks, const uint32_t k_tab[64]);

static pthread_once_t g_hwcap_once  = PTHREAD_ONCE_INIT;
static bool           g_has_sdot    = false;
static bool           g_has_i8mm    = false;
static bool           g_has_svei8mm = false;
static bool           g_has_sha2    = false;

static void detect_arm64_hwcaps(void) {
    unsigned long hc1 = getauxval(AT_HWCAP);
    unsigned long hc2 = getauxval(AT_HWCAP2);
    g_has_sdot    = ((hc1 & HWCAP_ASIMDDP) != 0UL);
    g_has_i8mm    = ((hc2 & HWCAP2_I8MM)   != 0UL) && g_has_sdot;
    g_has_svei8mm = ((hc1 & HWCAP_SVE)     != 0UL) &&
                    ((hc2 & HWCAP2_SVEI8MM) != 0UL) && g_has_i8mm;
    g_has_sha2    = ((hc1 & HWCAP_SHA2)    != 0UL);
}

static inline bool aud_has_sdot(void) {
    pthread_once(&g_hwcap_once, detect_arm64_hwcaps);
    return g_has_sdot;
}

static inline bool aud_has_i8mm(void) {
    pthread_once(&g_hwcap_once, detect_arm64_hwcaps);
    return g_has_i8mm;
}

static inline bool aud_has_svei8mm(void) {
    pthread_once(&g_hwcap_once, detect_arm64_hwcaps);
    return g_has_svei8mm;
}

static inline bool aud_has_sha2(void) {
    pthread_once(&g_hwcap_once, detect_arm64_hwcaps);
    return g_has_sha2;
}
#endif

/* =========================================================================
 * 1. Monotonic Wall Clock & FIPS 180-4 SHA-256
 * ========================================================================= */

uint64_t q4_aud_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint32_t sha_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static const uint32_t k_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static void sha256_transform(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4 + 0] << 24) |
               ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8)  |
               ((uint32_t)blk[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = sha_rotr32(w[i - 15], 7u) ^ sha_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr32(w[i - 2], 17u) ^ sha_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1  = sha_rotr32(e, 6u) ^ sha_rotr32(e, 11u) ^ sha_rotr32(e, 25u);
        uint32_t ch  = (e & f) ^ ((~e) & g);
        uint32_t t1  = h + S1 + ch + k_sha256_k[i] + w[i];
        uint32_t S0  = sha_rotr32(a, 2u) ^ sha_rotr32(a, 13u) ^ sha_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2  = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void sha256_process_blocks(uint32_t st[8], const uint8_t *data, size_t nblk) {
    if (!data || nblk == 0u) return;
#if defined(__aarch64__)
    if (aud_has_sha2()) {
        q4aud_sha256_blocks_aarch64(st, data, nblk, k_sha256_k);
        return;
    }
#endif
    for (size_t i = 0u; i < nblk; i++) {
        sha256_transform(st, data + (i << 6));
    }
}

void q4_aud_sha256_init(q4_aud_sha256_ctx_t *ctx) {
    if (!ctx) return;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->total_len = 0ULL;
    ctx->buf_len   = 0u;
}

void q4_aud_sha256_update(q4_aud_sha256_ctx_t *ctx, const void *data, size_t len) {
    if (!ctx || !data || len == 0u) return;
    const uint8_t *p = (const uint8_t *)data;
    ctx->total_len += (uint64_t)len;

    if (ctx->buf_len > 0u) {
        const size_t need = 64u - ctx->buf_len;
        if (len < need) {
            memcpy(ctx->buf + ctx->buf_len, p, len);
            ctx->buf_len += len;
            return;
        }
        memcpy(ctx->buf + ctx->buf_len, p, need);
        sha256_process_blocks(ctx->state, ctx->buf, 1u);
        p   += need;
        len -= need;
        ctx->buf_len = 0u;
    }

    if (len >= 64u) {
        const size_t nblk = len >> 6;
        sha256_process_blocks(ctx->state, p, nblk);
        p   += (nblk << 6);
        len &= 63u;
    }
    if (len > 0u) {
        memcpy(ctx->buf, p, len);
        ctx->buf_len = len;
    }
}

void q4_aud_sha256_final(q4_aud_sha256_ctx_t *ctx, uint8_t out32[32]) {
    if (!ctx || !out32) return;
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    const size_t rem = ctx->buf_len;
    if (rem > 0u) memcpy(tail, ctx->buf, rem);
    tail[rem] = 0x80u;
    const size_t pad_len = (rem < 56u) ? 64u : 128u;
    const uint64_t bit_len = ctx->total_len * 8ULL;
    for (int i = 0; i < 8; i++) {
        tail[pad_len - 1u - (size_t)i] = (uint8_t)((bit_len >> (i * 8)) & 0xFFu);
    }
    sha256_process_blocks(ctx->state, tail, pad_len >> 6);
    for (int i = 0; i < 8; i++) {
        out32[i * 4 + 0] = (uint8_t)(ctx->state[i] >> 24);
        out32[i * 4 + 1] = (uint8_t)(ctx->state[i] >> 16);
        out32[i * 4 + 2] = (uint8_t)(ctx->state[i] >> 8);
        out32[i * 4 + 3] = (uint8_t)(ctx->state[i]);
    }
}

void q4_aud_sha256(const uint8_t *data, size_t len, uint8_t out32[32]) {
    q4_aud_sha256_ctx_t ctx;
    q4_aud_sha256_init(&ctx);
    if (data && len > 0u) q4_aud_sha256_update(&ctx, data, len);
    q4_aud_sha256_final(&ctx, out32);
}

/* =========================================================================
 * 2. IEEE-754 FP16 / BF16 & Q8_0 / Q4_0 Quantization Helpers
 * ========================================================================= */

float q4_aud_fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t f = frac;
            int32_t e = -14;
            while ((f & 0x0400u) == 0u) {
                f <<= 1;
                e--;
            }
            f &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t q4_aud_f32_to_fp16(float f) {
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    const int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127;
    const uint32_t frac = bits & 0x007FFFFFu;
    if (exp > 15) {
        if (exp == 128 && frac != 0u) return (uint16_t)(sign | 0x7E00u); /* NaN */
        return (uint16_t)(sign | 0x7C00u); /* Inf */
    }
    if (exp < -24) return sign;
    if (exp < -14) {
        uint32_t m = (0x00800000u | frac) >> (uint32_t)(-14 - exp + 13);
        return (uint16_t)(sign | (m & 0x03FFu));
    }
    uint32_t h_exp  = (uint32_t)(exp + 15);
    uint32_t h_frac = (frac + 0x00001000u) >> 13;
    if (h_frac >= 0x0400u) {
        h_frac = 0u;
        h_exp++;
        if (h_exp >= 31u) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | (h_exp << 10) | (h_frac & 0x03FFu));
}

float q4_aud_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t q4_aud_f32_to_bf16(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16u) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

void q4_aud_quantize_q8_0(const float *src, uint8_t *dst, size_t n_elems) {
    const size_t nb = (n_elems + Q4_AUD_Q8_BLOCK_ELEMS - 1u) / Q4_AUD_Q8_BLOCK_ELEMS;
    for (size_t b = 0u; b < nb; b++) {
        const size_t base = b * Q4_AUD_Q8_BLOCK_ELEMS;
        float amax = 0.0f;
        for (size_t i = 0u; i < Q4_AUD_Q8_BLOCK_ELEMS; i++) {
            float v = (base + i < n_elems) ? fabsf(src[base + i]) : 0.0f;
            if (v > amax) amax = v;
        }
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint16_t dh = q4_aud_f32_to_fp16(d);
        uint8_t *blk = dst + b * Q4_AUD_Q8_BLOCK_BYTES;
        memcpy(blk, &dh, 2u);
        int8_t *qs = (int8_t *)(blk + 2u);
        for (size_t i = 0u; i < Q4_AUD_Q8_BLOCK_ELEMS; i++) {
            float v = (base + i < n_elems) ? src[base + i] : 0.0f;
            int q = (int)lrintf(v * inv_d);
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            qs[i] = (int8_t)q;
        }
    }
}

void q4_aud_dequantize_q8_0(const uint8_t *src, float *dst, size_t n_elems) {
    const size_t nb = (n_elems + Q4_AUD_Q8_BLOCK_ELEMS - 1u) / Q4_AUD_Q8_BLOCK_ELEMS;
    for (size_t b = 0u; b < nb; b++) {
        const uint8_t *blk = src + b * Q4_AUD_Q8_BLOCK_BYTES;
        uint16_t dh = 0u;
        memcpy(&dh, blk, 2u);
        const float d = q4_aud_fp16_to_f32(dh);
        const int8_t *qs = (const int8_t *)(blk + 2u);
        const size_t base = b * Q4_AUD_Q8_BLOCK_ELEMS;
        const size_t lim  = (base + Q4_AUD_Q8_BLOCK_ELEMS <= n_elems)
                          ? Q4_AUD_Q8_BLOCK_ELEMS : (n_elems - base);
        for (size_t i = 0u; i < lim; i++) {
            dst[base + i] = d * (float)qs[i];
        }
    }
}

void q4_aud_quantize_q4_0(const float *src, uint8_t *dst, size_t n_elems) {
    const size_t nb = (n_elems + Q4_AUD_Q4_BLOCK_ELEMS - 1u) / Q4_AUD_Q4_BLOCK_ELEMS;
    for (size_t b = 0u; b < nb; b++) {
        const size_t base = b * Q4_AUD_Q4_BLOCK_ELEMS;
        float amax = 0.0f;
        float vmax = 0.0f;
        for (size_t i = 0u; i < Q4_AUD_Q4_BLOCK_ELEMS; i++) {
            float v = (base + i < n_elems) ? src[base + i] : 0.0f;
            if (fabsf(v) > amax) { amax = fabsf(v); vmax = v; }
        }
        const float d = vmax / -8.0f;
        const float inv_d = (fabsf(d) > 1e-30f) ? (1.0f / d) : 0.0f;
        uint16_t dh = q4_aud_f32_to_fp16(d);
        uint8_t *blk = dst + b * Q4_AUD_Q4_BLOCK_BYTES;
        memcpy(blk, &dh, 2u);
        uint8_t *qs = blk + 2u;
        for (size_t j = 0u; j < 16u; j++) {
            float v0 = (base + j < n_elems) ? src[base + j] : 0.0f;
            float v1 = (base + j + 16u < n_elems) ? src[base + j + 16u] : 0.0f;
            int q0 = (int)lrintf(v0 * inv_d) + 8;
            int q1 = (int)lrintf(v1 * inv_d) + 8;
            if (q0 < 0) q0 = 0;
            if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0;
            if (q1 > 15) q1 = 15;
            qs[j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

void q4_aud_dequantize_q4_0(const uint8_t *src, float *dst, size_t n_elems) {
    const size_t nb = (n_elems + Q4_AUD_Q4_BLOCK_ELEMS - 1u) / Q4_AUD_Q4_BLOCK_ELEMS;
    for (size_t b = 0u; b < nb; b++) {
        const uint8_t *blk = src + b * Q4_AUD_Q4_BLOCK_BYTES;
        uint16_t dh = 0u;
        memcpy(&dh, blk, 2u);
        const float d = q4_aud_fp16_to_f32(dh);
        const uint8_t *qs = blk + 2u;
        const size_t base = b * Q4_AUD_Q4_BLOCK_ELEMS;
        for (size_t j = 0u; j < 16u; j++) {
            const int q0 = (int)(qs[j] & 0x0Fu) - 8;
            const int q1 = (int)(qs[j] >> 4) - 8;
            if (base + j < n_elems)       dst[base + j]       = d * (float)q0;
            if (base + j + 16u < n_elems) dst[base + j + 16u] = d * (float)q1;
        }
    }
}

void q4_aud_quantize_q5_0(const float *src, uint8_t *dst, size_t n_elems) {
    const size_t nb = (n_elems + Q4_AUD_Q5_BLOCK_ELEMS - 1u) / Q4_AUD_Q5_BLOCK_ELEMS;
    for (size_t b = 0u; b < nb; b++) {
        const size_t base = b * Q4_AUD_Q5_BLOCK_ELEMS;
        float amax = 0.0f;
        float vmax = 0.0f;
        for (size_t i = 0u; i < Q4_AUD_Q5_BLOCK_ELEMS; i++) {
            float v = (base + i < n_elems) ? src[base + i] : 0.0f;
            if (fabsf(v) > amax) { amax = fabsf(v); vmax = v; }
        }
        const float d = vmax / -16.0f;
        const float inv_d = (fabsf(d) > 1e-30f) ? (1.0f / d) : 0.0f;
        uint16_t dh = q4_aud_f32_to_fp16(d);
        uint8_t *blk = dst + b * Q4_AUD_Q5_BLOCK_BYTES;
        memcpy(blk, &dh, 2u);
        uint8_t *qh = blk + 2u;
        uint8_t *qs = blk + 6u;
        uint32_t qh_bits = 0u;
        for (size_t j = 0u; j < 16u; j++) {
            float v0 = (base + j < n_elems) ? src[base + j] : 0.0f;
            float v1 = (base + j + 16u < n_elems) ? src[base + j + 16u] : 0.0f;
            int q0 = (int)lrintf(v0 * inv_d) + 16;
            int q1 = (int)lrintf(v1 * inv_d) + 16;
            if (q0 < 0) q0 = 0;
            if (q0 > 31) q0 = 31;
            if (q1 < 0) q1 = 0;
            if (q1 > 31) q1 = 31;
            qs[j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            if (q0 & 0x10) qh_bits |= (1u << j);
            if (q1 & 0x10) qh_bits |= (1u << (j + 16u));
        }
        qh[0] = (uint8_t)(qh_bits & 0xFFu);
        qh[1] = (uint8_t)((qh_bits >> 8) & 0xFFu);
        qh[2] = (uint8_t)((qh_bits >> 16) & 0xFFu);
        qh[3] = (uint8_t)((qh_bits >> 24) & 0xFFu);
    }
}

void q4_aud_dequantize_q5_0(const uint8_t *src, float *dst, size_t n_elems) {
    const size_t nb = (n_elems + Q4_AUD_Q5_BLOCK_ELEMS - 1u) / Q4_AUD_Q5_BLOCK_ELEMS;
    for (size_t b = 0u; b < nb; b++) {
        const uint8_t *blk = src + b * Q4_AUD_Q5_BLOCK_BYTES;
        uint16_t dh = 0u;
        memcpy(&dh, blk, 2u);
        const float d = q4_aud_fp16_to_f32(dh);
        const uint32_t qh_bits = ((uint32_t)blk[2]) |
                                 ((uint32_t)blk[3] << 8) |
                                 ((uint32_t)blk[4] << 16) |
                                 ((uint32_t)blk[5] << 24);
        const uint8_t *qs = blk + 6u;
        const size_t base = b * Q4_AUD_Q5_BLOCK_ELEMS;
        for (size_t j = 0u; j < 16u; j++) {
            const int hi0 = (int)((qh_bits >> j) & 1u) << 4;
            const int hi1 = (int)((qh_bits >> (j + 16u)) & 1u) << 4;
            const int q0  = ((int)(qs[j] & 0x0Fu) | hi0) - 16;
            const int q1  = ((int)(qs[j] >> 4)    | hi1) - 16;
            if (base + j < n_elems)       dst[base + j]       = d * (float)q0;
            if (base + j + 16u < n_elems) dst[base + j + 16u] = d * (float)q1;
        }
    }
}

void q4_aud_repack_q5_0_to_4x4(const uint8_t *src_q5_rows,
                               uint8_t *dst_4x4,
                               uint32_t N,
                               uint32_t K) {
    if (!src_q5_rows || !dst_4x4 || N == 0u || K == 0u) return;
    const size_t nb      = ((size_t)K + Q4_AUD_Q5_BLOCK_ELEMS - 1u) / Q4_AUD_Q5_BLOCK_ELEMS;
    const size_t rstride = nb * Q4_AUD_Q5_BLOCK_BYTES;
    const size_t ngroups = ((size_t)N + 3u) >> 2;
    for (size_t g = 0u; g < ngroups; g++) {
        uint8_t *gdst = dst_4x4 + g * nb * Q4_AUD_Q5_4X4_BLOCK_BYTES;
        for (size_t b = 0u; b < nb; b++) {
            uint8_t *sblk = gdst + b * Q4_AUD_Q5_4X4_BLOCK_BYTES;
            memset(sblk, 0, Q4_AUD_Q5_4X4_BLOCK_BYTES);
            for (uint32_t r = 0u; r < 4u; r++) {
                const uint32_t row = (uint32_t)(g * 4u + r);
                if (row >= N) continue;
                const uint8_t *src_blk = src_q5_rows + (size_t)row * rstride + b * Q4_AUD_Q5_BLOCK_BYTES;
                memcpy(sblk + (size_t)r * 2u,        src_blk + 0u, 2u);  /* fp16 d[r] */
                memcpy(sblk + 8u  + (size_t)r * 4u,  src_blk + 2u, 4u);  /* qh[r][0..3] */
                memcpy(sblk + 24u + (size_t)r * 16u, src_blk + 6u, 16u); /* qs[r][0..15] */
            }
        }
    }
}

void q4_aud_dequantize_q5_0_4x4_row(const uint8_t *src_4x4,
                                    uint32_t row,
                                    uint32_t K,
                                    float *dst) {
    if (!src_4x4 || !dst || K == 0u) return;
    const size_t   nb   = ((size_t)K + Q4_AUD_Q5_BLOCK_ELEMS - 1u) / Q4_AUD_Q5_BLOCK_ELEMS;
    const size_t   g    = (size_t)(row >> 2);
    const uint32_t r    = row & 3u;
    const uint8_t *gsrc = src_4x4 + g * nb * Q4_AUD_Q5_4X4_BLOCK_BYTES;
    for (size_t b = 0u; b < nb; b++) {
        const uint8_t *sblk = gsrc + b * Q4_AUD_Q5_4X4_BLOCK_BYTES;
        uint16_t dh = 0u;
        memcpy(&dh, sblk + (size_t)r * 2u, 2u);
        const float d = q4_aud_fp16_to_f32(dh);
        const uint8_t *qh = sblk + 8u + (size_t)r * 4u;
        const uint32_t qh_bits = ((uint32_t)qh[0]) |
                                 ((uint32_t)qh[1] << 8) |
                                 ((uint32_t)qh[2] << 16) |
                                 ((uint32_t)qh[3] << 24);
        const uint8_t *qs = sblk + 24u + (size_t)r * 16u;
        const size_t base = b * Q4_AUD_Q5_BLOCK_ELEMS;
        for (size_t j = 0u; j < 16u; j++) {
            const int hi0 = (int)((qh_bits >> j) & 1u) << 4;
            const int hi1 = (int)((qh_bits >> (j + 16u)) & 1u) << 4;
            const int q0  = ((int)(qs[j] & 0x0Fu) | hi0) - 16;
            const int q1  = ((int)(qs[j] >> 4)    | hi1) - 16;
            if (base + j < (size_t)K)       dst[base + j]       = d * (float)q0;
            if (base + j + 16u < (size_t)K) dst[base + j + 16u] = d * (float)q1;
        }
    }
}

/* =========================================================================
 * 3. Safe Container Bounds Validation & Q4AU v1 mmap Loader
 * ========================================================================= */

static bool mul_size_checked(size_t a, size_t b, size_t *out) {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return true;
    }
    if (a == 1u) {
        *out = b;
        return true;
    }
    if (b == 1u) {
        *out = a;
        return true;
    }
#if SIZE_MAX > UINT32_MAX
    if (a <= (size_t)UINT32_MAX && b <= (size_t)UINT32_MAX) {
        *out = a * b;
        return true;
    }
#endif
#if defined(__GNUC__) || defined(__clang__) || defined(__CPROVER__)
    return !__builtin_mul_overflow(a, b, out);
#else
    if (b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
#endif
}

static size_t q5_4x4_group_stride(uint32_t K) {
    if (K == 0u) return 0u;
    const uint64_t nblk = ((uint64_t)K + 31ULL) >> 5;
    if (nblk > (uint64_t)SIZE_MAX) return 0u;
    size_t out = 0u;
    return mul_size_checked((size_t)nblk, (size_t)Q4_AUD_Q5_4X4_BLOCK_BYTES, &out) ? out : 0u;
}

static size_t row_byte_stride(uint32_t qtype, uint32_t K) {
    if (K == 0u) return 0u;
    size_t out = 0u;
    switch (qtype) {
        case Q4_AUD_QT_F32:
            return mul_size_checked((size_t)K, 4u, &out) ? out : 0u;
        case Q4_AUD_QT_F16:
        case Q4_AUD_QT_BF16:
            return mul_size_checked((size_t)K, 2u, &out) ? out : 0u;
        case Q4_AUD_QT_Q8_0_G32: {
            const uint64_t nblk = ((uint64_t)K + 31ULL) >> 5;
            if (nblk > (uint64_t)SIZE_MAX) return 0u;
            return mul_size_checked((size_t)nblk, (size_t)Q4_AUD_Q8_BLOCK_BYTES, &out) ? out : 0u;
        }
        case Q4_AUD_QT_Q4_0_G32: {
            const uint64_t nblk = ((uint64_t)K + 31ULL) >> 5;
            if (nblk > (uint64_t)SIZE_MAX) return 0u;
            return mul_size_checked((size_t)nblk, (size_t)Q4_AUD_Q4_BLOCK_BYTES, &out) ? out : 0u;
        }
        case Q4_AUD_QT_Q5_0_G32: {
            const uint64_t nblk = ((uint64_t)K + 31ULL) >> 5;
            if (nblk > (uint64_t)SIZE_MAX) return 0u;
            return mul_size_checked((size_t)nblk, (size_t)Q4_AUD_Q5_BLOCK_BYTES, &out) ? out : 0u;
        }
        case Q4_AUD_QT_Q5_0_4X4:
            /* 4-row superblock stride (used via group index row >> 2) */
            return q5_4x4_group_stride(K);
        default:
            return 0u;
    }
}

size_t q4_aud_expected_bytes(uint32_t qtype, uint32_t n_dims, const uint32_t dims[4]) {
    if (!dims || n_dims == 0u || n_dims > 4u) return 0u;
    size_t outer = 1u;
    for (uint32_t i = 0u; i < 3u && (i + 1u) < n_dims; i++) {
        if (dims[i] == 0u) return 0u;
        if (!mul_size_checked(outer, (size_t)dims[i], &outer)) return 0u;
    }
    const uint32_t inner = dims[n_dims - 1u];
    if (inner == 0u) return 0u;
    if (qtype == (uint32_t)Q4_AUD_QT_Q5_0_4X4) {
        const size_t gstride = q5_4x4_group_stride(inner);
        if (gstride == 0u || outer > SIZE_MAX - 3u) return 0u;
        const size_t ngroups = (outer + 3u) >> 2;
        size_t total = 0u;
        if (!mul_size_checked(ngroups, gstride, &total)) return 0u;
        return total;
    }
    const size_t rbytes = row_byte_stride(qtype, inner);
    if (rbytes == 0u) return 0u;
    size_t total = 0u;
    if (!mul_size_checked(outer, rbytes, &total)) return 0u;
    return total;
}

static void set_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0u) {
        snprintf(buf, cap, "%s", msg ? msg : "unknown error");
    }
}

int q4_aud_validate_header(const q4_audio_header_t *hdr,
                           uint64_t file_size,
                           char *err_buf,
                           size_t err_cap) {
    if (!hdr) {
        set_err(err_buf, err_cap, "q4_aud_validate_header: invalid arguments");
        return Q4_AUD_ERR_ARG;
    }
    if (file_size < (uint64_t)Q4_AUD_HEADER_BYTES) {
        set_err(err_buf, err_cap, "q4_aud_file_open: file missing or smaller than 128 B header");
        return Q4_AUD_ERR_FORMAT;
    }
    if (hdr->magic[0] != Q4_AUD_MAGIC_0 || hdr->magic[1] != Q4_AUD_MAGIC_1 ||
        hdr->magic[2] != Q4_AUD_MAGIC_2 || hdr->magic[3] != Q4_AUD_MAGIC_3) {
        set_err(err_buf, err_cap, "q4_aud_file_open: bad Q4AU magic");
        return Q4_AUD_ERR_FORMAT;
    }
    if (hdr->version != Q4_AUD_FORMAT_VERSION) {
        set_err(err_buf, err_cap, "q4_aud_file_open: unsupported Q4AU version");
        return Q4_AUD_ERR_FORMAT;
    }
    if (hdr->model_kind != (uint32_t)Q4_AUD_MODEL_QWEN3_ASR_06B &&
        hdr->model_kind != (uint32_t)Q4_AUD_MODEL_SILMA_TTS_V1_VOCOS &&
        hdr->model_kind != (uint32_t)Q4_AUD_MODEL_COHERE_ASR2 &&
        hdr->model_kind != (uint32_t)Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC &&
        hdr->model_kind != (uint32_t)Q4_AUD_MODEL_SUPERTONIC3) {
        set_err(err_buf, err_cap, "q4_aud_file_open: unknown model_kind");
        return Q4_AUD_ERR_FORMAT;
    }
    if (hdr->n_tensors > Q4_AUD_MAX_TENSORS) {
        set_err(err_buf, err_cap, "q4_aud_file_open: n_tensors exceeds safety cap");
        return Q4_AUD_ERR_FORMAT;
    }
    if (hdr->meta_json_len > Q4_AUD_MAX_META_BYTES ||
        hdr->meta_json_off > file_size ||
        hdr->meta_json_len > file_size - hdr->meta_json_off) {
        set_err(err_buf, err_cap, "q4_aud_file_open: meta_json out of bounds");
        return Q4_AUD_ERR_FORMAT;
    }
    if (hdr->vocab_len > Q4_AUD_MAX_VOCAB_BYTES ||
        hdr->vocab_off > file_size ||
        hdr->vocab_len > file_size - hdr->vocab_off) {
        set_err(err_buf, err_cap, "q4_aud_file_open: vocab blob out of bounds");
        return Q4_AUD_ERR_FORMAT;
    }
    const uint64_t tbl_bytes = (uint64_t)hdr->n_tensors * (uint64_t)Q4_AUD_TENSOR_ENTRY_SIZE;
    if (hdr->n_tensors > 0u) {
        if (hdr->tensor_table_off < (uint64_t)Q4_AUD_HEADER_BYTES ||
            hdr->tensor_table_off > file_size ||
            tbl_bytes > file_size - hdr->tensor_table_off) {
            set_err(err_buf, err_cap, "q4_aud_file_open: tensor table out of bounds");
            return Q4_AUD_ERR_FORMAT;
        }
    }
    return Q4_AUD_OK;
}

int q4_aud_validate_tensor_entry(const q4_audio_tensor_entry_t *te,
                                 uint64_t file_size,
                                 char *err_buf,
                                 size_t err_cap) {
    if (!te) {
        set_err(err_buf, err_cap, "q4_aud_validate_tensor_entry: invalid arguments");
        return Q4_AUD_ERR_ARG;
    }
    if (te->qtype > (uint32_t)Q4_AUD_QT_Q5_0_4X4 || te->n_dims == 0u || te->n_dims > 4u) {
        set_err(err_buf, err_cap, "q4_aud_file_open: invalid tensor qtype or n_dims");
        return Q4_AUD_ERR_FORMAT;
    }
    const size_t exp_bytes = q4_aud_expected_bytes(te->qtype, te->n_dims, te->dims);
    if (exp_bytes == 0u ||
        te->byte_size < (uint64_t)exp_bytes ||
        te->data_off < (uint64_t)Q4_AUD_HEADER_BYTES ||
        te->data_off > file_size ||
        te->byte_size > file_size - te->data_off) {
        set_err(err_buf, err_cap, "q4_aud_file_open: tensor payload bounds/size mismatch");
        return Q4_AUD_ERR_FORMAT;
    }
    return Q4_AUD_OK;
}

int q4_aud_file_open(const char *path,
                     bool verify_sha256,
                     q4_audio_file_t **out_file,
                     char *err_buf,
                     size_t err_cap) {
    if (out_file) *out_file = NULL;
    if (!path || !path[0] || !out_file) {
        set_err(err_buf, err_cap, "q4_aud_file_open: invalid arguments");
        return Q4_AUD_ERR_ARG;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        set_err(err_buf, err_cap, "q4_aud_file_open: cannot open file");
        return Q4_AUD_ERR_IO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)Q4_AUD_HEADER_BYTES) {
        close(fd);
        set_err(err_buf, err_cap, "q4_aud_file_open: file missing or smaller than 128 B header");
        return Q4_AUD_ERR_FORMAT;
    }
    const size_t fsz = (size_t)st.st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    bool is_mmap = true;
    if (base == MAP_FAILED) {
        is_mmap = false;
        base = (uint8_t *)malloc(fsz);
        if (!base) {
            close(fd);
            set_err(err_buf, err_cap, "q4_aud_file_open: OOM");
            return Q4_AUD_ERR_OOM;
        }
        size_t got = 0u;
        while (got < fsz) {
            ssize_t r = read(fd, base + got, fsz - got);
            if (r <= 0) {
                free(base);
                close(fd);
                set_err(err_buf, err_cap, "q4_aud_file_open: read failed");
                return Q4_AUD_ERR_IO;
            }
            got += (size_t)r;
        }
    }

    q4_audio_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    int hrc = q4_aud_validate_header(&hdr, (uint64_t)fsz, err_buf, err_cap);
    if (hrc != Q4_AUD_OK) {
        if (is_mmap) munmap(base, fsz); else free(base);
        close(fd);
        return hrc;
    }

    /* Mandatory fail-closed FIPS 180-4 SHA-256 verification over [128 .. file_size) */
    bool sha_nonzero = false;
    for (int i = 0; i < 32; i++) {
        if (hdr.sha256[i] != 0u) { sha_nonzero = true; break; }
    }
    bool sha_ok = false;
    if (verify_sha256) {
        if ((hdr.flags & Q4_AUD_FLAG_HAS_SHA256) == 0u && !sha_nonzero) {
            if (is_mmap) munmap(base, fsz); else free(base);
            close(fd);
            set_err(err_buf, err_cap, "q4_aud_file_open: missing SHA-256 digest (verify_sha256=true)");
            return Q4_AUD_ERR_SHA256;
        }
        uint8_t digest[32];
        q4_aud_sha256(base + Q4_AUD_HEADER_BYTES, fsz - Q4_AUD_HEADER_BYTES, digest);
        uint8_t diff = 0u;
        for (int i = 0; i < 32; i++) diff |= (uint8_t)(digest[i] ^ hdr.sha256[i]);
        if (diff != 0u) {
            if (is_mmap) munmap(base, fsz); else free(base);
            close(fd);
            set_err(err_buf, err_cap, "q4_aud_file_open: SHA-256 payload mismatch");
            return Q4_AUD_ERR_SHA256;
        }
        sha_ok = true;
    }

    const uint64_t tbl_bytes = (uint64_t)hdr.n_tensors * (uint64_t)Q4_AUD_TENSOR_ENTRY_SIZE;

    q4_audio_file_t *f = (q4_audio_file_t *)calloc(1u, sizeof(*f));
    if (!f) {
        if (is_mmap) munmap(base, fsz); else free(base);
        close(fd);
        set_err(err_buf, err_cap, "q4_aud_file_open: OOM");
        return Q4_AUD_ERR_OOM;
    }
    f->fd              = fd;
    f->map_base        = base;
    f->file_size       = fsz;
    f->is_mmap         = is_mmap;
    f->hdr             = hdr;
    f->sha256_verified = sha_ok;
    {
        const size_t plen = strlen(path);
        f->file_path = (char *)malloc(plen + 1u);
        if (f->file_path) memcpy(f->file_path, path, plen + 1u);
    }

    if (hdr.meta_json_len > 0u) {
        f->meta_json = (char *)malloc((size_t)hdr.meta_json_len + 1u);
        if (!f->meta_json) {
            q4_aud_file_close(f);
            set_err(err_buf, err_cap, "q4_aud_file_open: OOM meta_json");
            return Q4_AUD_ERR_OOM;
        }
        memcpy(f->meta_json, base + hdr.meta_json_off, (size_t)hdr.meta_json_len);
        f->meta_json[hdr.meta_json_len] = '\0';
    }
    if (hdr.vocab_len > 0u) {
        f->vocab_buf = (uint8_t *)malloc((size_t)hdr.vocab_len + 1u);
        if (!f->vocab_buf) {
            q4_aud_file_close(f);
            set_err(err_buf, err_cap, "q4_aud_file_open: OOM vocab_buf");
            return Q4_AUD_ERR_OOM;
        }
        memcpy(f->vocab_buf, base + hdr.vocab_off, (size_t)hdr.vocab_len);
        f->vocab_buf[hdr.vocab_len] = '\0';
        f->vocab_len = (size_t)hdr.vocab_len;
    }

    if (hdr.n_tensors > 0u) {
        f->tensors = (q4_audio_tensor_entry_t *)calloc(hdr.n_tensors, sizeof(q4_audio_tensor_entry_t));
        if (!f->tensors) {
            q4_aud_file_close(f);
            set_err(err_buf, err_cap, "q4_aud_file_open: OOM tensor table");
            return Q4_AUD_ERR_OOM;
        }
        memcpy(f->tensors, base + hdr.tensor_table_off, (size_t)tbl_bytes);
        for (uint32_t i = 0u; i < hdr.n_tensors; i++) {
            q4_audio_tensor_entry_t *te = &f->tensors[i];
            te->name[63] = '\0';
            int trc = q4_aud_validate_tensor_entry(te, (uint64_t)fsz, err_buf, err_cap);
            if (trc != Q4_AUD_OK) {
                q4_aud_file_close(f);
                return trc;
            }
        }
    }

    *out_file = f;
    return Q4_AUD_OK;
}

void q4_aud_file_advise_dontneed(q4_audio_file_t *f) {
    if (!f || !f->map_base || !f->is_mmap || f->file_size == 0u) return;
#if defined(__linux__) || defined(__ANDROID__)
    (void)madvise((void *)f->map_base, f->file_size, MADV_DONTNEED);
#endif
}

void q4_aud_file_close(q4_audio_file_t *f) {
    if (!f) return;
    free(f->tensors);
    free(f->meta_json);
    free(f->vocab_buf);
    free(f->file_path);
    if (f->map_base) {
        if (f->is_mmap) {
            q4_aud_file_advise_dontneed(f);
            munmap(f->map_base, f->file_size);
        } else {
            free(f->map_base);
        }
    }
    if (f->fd >= 0) close(f->fd);
    free(f);
}

const q4_audio_tensor_entry_t *q4_aud_find_tensor(const q4_audio_file_t *f, const char *name) {
    if (!f || !name || !name[0] || !f->tensors) return NULL;
    for (uint32_t i = 0u; i < f->hdr.n_tensors; i++) {
        if (strcmp(f->tensors[i].name, name) == 0) return &f->tensors[i];
    }
    return NULL;
}

const uint8_t *q4_aud_tensor_data(const q4_audio_file_t *f,
                                  const q4_audio_tensor_entry_t *te) {
    if (!f || !te || !f->map_base) return NULL;
    if (te->data_off > (uint64_t)f->file_size ||
        te->byte_size > (uint64_t)f->file_size - te->data_off) {
        return NULL;
    }
    return f->map_base + te->data_off;
}

/* =========================================================================
 * 4. Minimal Zero-Dep JSON Metadata Parsers
 * ========================================================================= */

static const char *find_json_key(const char *json, const char *key) {
    if (!json || !key || !key[0]) return NULL;
    const size_t klen = strlen(key);
    const char *p = json;
    while ((p = strchr(p, '"')) != NULL) {
        p++;
        if (strncmp(p, key, klen) == 0 && p[klen] == '"') {
            const char *q = p + klen + 1u;
            while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
            if (*q == ':') {
                q++;
                while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
                return q;
            }
        }
    }
    return NULL;
}

bool q4_aud_meta_get_u32(const char *json, const char *key, uint32_t *out_val) {
    const char *v = find_json_key(json, key);
    if (!v || !out_val) return false;
    if (!isdigit((unsigned char)*v)) return false;
    char *endp = NULL;
    unsigned long val = strtoul(v, &endp, 10);
    if (!endp || endp == v) return false;
    *out_val = (uint32_t)val;
    return true;
}

bool q4_aud_meta_get_f32(const char *json, const char *key, float *out_val) {
    const char *v = find_json_key(json, key);
    if (!v || !out_val) return false;
    char *endp = NULL;
    float val = strtof(v, &endp);
    if (!endp || endp == v) return false;
    *out_val = val;
    return true;
}

bool q4_aud_meta_get_str(const char *json, const char *key, char *out_buf, size_t cap) {
    const char *v = find_json_key(json, key);
    if (!v || !out_buf || cap == 0u || *v != '"') return false;
    v++;
    size_t n = 0u;
    while (*v && *v != '"' && n + 1u < cap) {
        if (*v == '\\' && v[1] != '\0') v++;
        out_buf[n++] = *v++;
    }
    out_buf[n] = '\0';
    return true;
}

/* =========================================================================
 * 5. Tensor Conversion & ARM64 NEON SDOT / FMA GEMV + GEMM Kernels
 * ========================================================================= */

static void dequant_row(const uint8_t *src, uint32_t qtype, uint32_t K, float *dst) {
    if (qtype == (uint32_t)Q4_AUD_QT_F32) {
        memcpy(dst, src, (size_t)K * sizeof(float));
    } else if (qtype == (uint32_t)Q4_AUD_QT_F16) {
        for (uint32_t k = 0u; k < K; k++) {
            uint16_t h = 0u;
            memcpy(&h, src + (size_t)k * 2u, 2u);
            dst[k] = q4_aud_fp16_to_f32(h);
        }
    } else if (qtype == (uint32_t)Q4_AUD_QT_BF16) {
        for (uint32_t k = 0u; k < K; k++) {
            uint16_t b = 0u;
            memcpy(&b, src + (size_t)k * 2u, 2u);
            dst[k] = q4_aud_bf16_to_f32(b);
        }
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q8_0_G32) {
        q4_aud_dequantize_q8_0(src, dst, K);
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q4_0_G32) {
        q4_aud_dequantize_q4_0(src, dst, K);
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q5_0_G32) {
        q4_aud_dequantize_q5_0(src, dst, K);
    }
}

int q4_aud_tensor_to_f32(const q4_audio_file_t *f,
                         const q4_audio_tensor_entry_t *te,
                         float *out_f32,
                         size_t max_elems) {
    if (!f || !te || !out_f32 || te->n_dims == 0u || te->n_dims > 4u) return Q4_AUD_ERR_ARG;
    const uint8_t *data = q4_aud_tensor_data(f, te);
    if (!data) return Q4_AUD_ERR_FORMAT;
    size_t outer = 1u;
    for (uint32_t i = 0u; i + 1u < te->n_dims; i++) {
        if (!mul_size_checked(outer, (size_t)te->dims[i], &outer)) return Q4_AUD_ERR_ARG;
    }
    const uint32_t inner = te->dims[te->n_dims - 1u];
    size_t total_elems = 0u;
    if (!mul_size_checked(outer, (size_t)inner, &total_elems) || total_elems > max_elems) {
        return Q4_AUD_ERR_ARG;
    }
    if (te->qtype == (uint32_t)Q4_AUD_QT_Q5_0_4X4) {
        for (size_t r = 0u; r < outer; r++) {
            q4_aud_dequantize_q5_0_4x4_row(data, (uint32_t)r, inner, out_f32 + r * inner);
        }
        return Q4_AUD_OK;
    }
    const size_t rstride = row_byte_stride(te->qtype, inner);
    for (size_t r = 0u; r < outer; r++) {
        dequant_row(data + r * rstride, te->qtype, inner, out_f32 + r * inner);
    }
    return Q4_AUD_OK;
}

int q4_aud_tensor_row_to_f32(const q4_audio_file_t *f,
                             const q4_audio_tensor_entry_t *te,
                             uint32_t row,
                             float *out_row,
                             uint32_t k_cols) {
    if (!f || !te || !out_row || te->n_dims < 2u) return Q4_AUD_ERR_ARG;
    if (row >= te->dims[0] || k_cols != te->dims[1]) return Q4_AUD_ERR_ARG;
    const uint8_t *data = q4_aud_tensor_data(f, te);
    if (!data) return Q4_AUD_ERR_FORMAT;
    if (te->qtype == (uint32_t)Q4_AUD_QT_Q5_0_4X4) {
        q4_aud_dequantize_q5_0_4x4_row(data, row, k_cols, out_row);
        return Q4_AUD_OK;
    }
    const size_t rstride = row_byte_stride(te->qtype, k_cols);
    dequant_row(data + (size_t)row * rstride, te->qtype, k_cols, out_row);
    return Q4_AUD_OK;
}

/* Pre-quantize FP32 activation vector into per-32-element int8 blocks for fast SDOT GEMV */
typedef struct q8_act_vec_s {
    float  *scales; /* [nb] */
    int8_t *qs;     /* [nb * 32] */
    size_t  nb;
} q8_act_vec_t;

/* =========================================================================
 * 5a. Persistent Zero-False-Sharing Spin-Then-Condvar Worker Pool +
 *     Reusable GEMM Scratch Arena (0% idle CPU, 0 lost wakeups, 0 leaks)
 * ========================================================================= */

#define Q4_AUD_TPOOL_MAX_THREADS 8
#define Q4_AUD_TPOOL_MAX_WORKERS (Q4_AUD_TPOOL_MAX_THREADS - 1)
#define Q4_AUD_TPOOL_SPIN_ITERS  16000
#define Q4_AUD_NUM_TPOOLS        2

typedef void (*aud_tpool_fn_t)(void *ctx, int tid, int nt);

struct aud_tpool_s;

typedef struct aud_tpool_worker_arg_s {
    struct aud_tpool_s *pool;
    int                 wid;
} aud_tpool_worker_arg_t;

typedef struct aud_tpool_slot_s {
    _Alignas(64) _Atomic uint64_t gen;
    _Atomic int                   sleeping;
} aud_tpool_slot_t;

typedef struct aud_tpool_s {
    pthread_mutex_t        dispatch_mu;
    pthread_mutex_t        mu;
    pthread_cond_t         cv_work;
    pthread_t              workers[Q4_AUD_TPOOL_MAX_WORKERS];
    aud_tpool_worker_arg_t worker_args[Q4_AUD_TPOOL_MAX_WORKERS];
    int                    n_workers;
    bool                   shutdown_done;

    aud_tpool_fn_t         fn;
    void                  *ctx;
    int                    cur_nt;

    aud_tpool_slot_t       w_slot[Q4_AUD_TPOOL_MAX_WORKERS];
    _Alignas(64) _Atomic int done_workers;
    _Alignas(64) _Atomic int stop;

    /* Reusable GEMM scratch arena (owned under dispatch_mu, freed on close/shutdown) */
    int8_t                *gemm_a_pack;
    size_t                 gemm_a_pack_cap;
    float                 *gemm_a_sc;
    size_t                 gemm_a_sc_cap;
    int8_t                *gemm_b_pack[Q4_AUD_TPOOL_MAX_THREADS];
    size_t                 gemm_b_pack_cap[Q4_AUD_TPOOL_MAX_THREADS];
    float                 *gemm_b_sc[Q4_AUD_TPOOL_MAX_THREADS];
    size_t                 gemm_b_sc_cap[Q4_AUD_TPOOL_MAX_THREADS];
} aud_tpool_t;

static _Alignas(64) aud_tpool_t g_tpools[Q4_AUD_NUM_TPOOLS] = {
    {
        .dispatch_mu = PTHREAD_MUTEX_INITIALIZER,
        .mu          = PTHREAD_MUTEX_INITIALIZER,
        .cv_work     = PTHREAD_COND_INITIALIZER,
    },
    {
        .dispatch_mu = PTHREAD_MUTEX_INITIALIZER,
        .mu          = PTHREAD_MUTEX_INITIALIZER,
        .cv_work     = PTHREAD_COND_INITIALIZER,
    }
};

static pthread_once_t g_tpool_atexit_once = PTHREAD_ONCE_INIT;
static _Thread_local int t_aud_pool_idx = 0;

void q4_aud_thread_set_pool(int pool_id) {
    t_aud_pool_idx = (pool_id == 1) ? 1 : 0;
}

static inline aud_tpool_t *aud_cur_tpool(void) {
    return &g_tpools[t_aud_pool_idx & 1];
}

static inline void aud_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    sched_yield();
#endif
}

static void *aud_tpool_worker_main(void *arg) {
    const aud_tpool_worker_arg_t *wa = (const aud_tpool_worker_arg_t *)arg;
    aud_tpool_t *pool = wa->pool;
    const int wid     = wa->wid;
    uint64_t seen_gen = 0ULL;

    for (;;) {
        uint64_t cur_gen = atomic_load_explicit(&pool->w_slot[wid].gen, memory_order_acquire);
        if (cur_gen == seen_gen) {
            for (int s = 0; s < Q4_AUD_TPOOL_SPIN_ITERS; s++) {
                if (atomic_load_explicit(&pool->stop, memory_order_acquire) != 0) return NULL;
                cur_gen = atomic_load_explicit(&pool->w_slot[wid].gen, memory_order_acquire);
                if (cur_gen != seen_gen) break;
                aud_cpu_relax();
            }
        }
        if (cur_gen == seen_gen) {
            pthread_mutex_lock(&pool->mu);
            atomic_store_explicit(&pool->w_slot[wid].sleeping, 1, memory_order_relaxed);
            atomic_thread_fence(memory_order_seq_cst);
            for (;;) {
                if (atomic_load_explicit(&pool->stop, memory_order_acquire) != 0) {
                    atomic_store_explicit(&pool->w_slot[wid].sleeping, 0, memory_order_relaxed);
                    pthread_mutex_unlock(&pool->mu);
                    return NULL;
                }
                cur_gen = atomic_load_explicit(&pool->w_slot[wid].gen, memory_order_acquire);
                if (cur_gen != seen_gen) break;
                pthread_cond_wait(&pool->cv_work, &pool->mu);
            }
            atomic_store_explicit(&pool->w_slot[wid].sleeping, 0, memory_order_relaxed);
            pthread_mutex_unlock(&pool->mu);
        }
        if (atomic_load_explicit(&pool->stop, memory_order_acquire) != 0) return NULL;

        seen_gen = cur_gen;
        pool->fn(pool->ctx, wid + 1, pool->cur_nt);
        atomic_fetch_add_explicit(&pool->done_workers, 1, memory_order_release);
    }
}

static void aud_tpool_free_scratch_locked(aud_tpool_t *pool) {
    free(pool->gemm_a_pack);
    free(pool->gemm_a_sc);
    pool->gemm_a_pack     = NULL;
    pool->gemm_a_pack_cap = 0u;
    pool->gemm_a_sc       = NULL;
    pool->gemm_a_sc_cap   = 0u;
    for (int t = 0; t < Q4_AUD_TPOOL_MAX_THREADS; t++) {
        free(pool->gemm_b_pack[t]);
        free(pool->gemm_b_sc[t]);
        pool->gemm_b_pack[t]     = NULL;
        pool->gemm_b_pack_cap[t] = 0u;
        pool->gemm_b_sc[t]       = NULL;
        pool->gemm_b_sc_cap[t]   = 0u;
    }
}

void q4_aud_scratch_release(void) {
    for (int pi = 0; pi < Q4_AUD_NUM_TPOOLS; pi++) {
        aud_tpool_t *pool = &g_tpools[pi];
        pthread_mutex_lock(&pool->dispatch_mu);
        aud_tpool_free_scratch_locked(pool);
        pthread_mutex_unlock(&pool->dispatch_mu);
    }
}

static void aud_tpool_shutdown(void) {
    for (int pi = 0; pi < Q4_AUD_NUM_TPOOLS; pi++) {
        aud_tpool_t *pool = &g_tpools[pi];
        pthread_mutex_lock(&pool->dispatch_mu);
        if (pool->shutdown_done) {
            pthread_mutex_unlock(&pool->dispatch_mu);
            continue;
        }
        pool->shutdown_done = true;
        const int nw = pool->n_workers;
        if (nw > 0) {
            pthread_mutex_lock(&pool->mu);
            atomic_store_explicit(&pool->stop, 1, memory_order_seq_cst);
            pthread_cond_broadcast(&pool->cv_work);
            pthread_mutex_unlock(&pool->mu);
            for (int w = 0; w < nw; w++) {
                pthread_join(pool->workers[w], NULL);
            }
            pool->n_workers = 0;
        }
        aud_tpool_free_scratch_locked(pool);
        pthread_mutex_unlock(&pool->dispatch_mu);
    }
}

static void aud_tpool_register_atexit_once(void) {
    (void)atexit(aud_tpool_shutdown);
}

__attribute__((destructor))
static void aud_tpool_dso_fini(void) {
    aud_tpool_shutdown();
}

static int aud_tpool_ensure_workers_locked(aud_tpool_t *pool, int nt) {
    if (nt <= 1 || pool->shutdown_done) return 1;
    if (nt > Q4_AUD_TPOOL_MAX_THREADS) nt = Q4_AUD_TPOOL_MAX_THREADS;
    const int need_workers = nt - 1;
    if (pool->n_workers < need_workers) {
        pthread_once(&g_tpool_atexit_once, aud_tpool_register_atexit_once);
        pthread_mutex_lock(&pool->mu);
        while (pool->n_workers < need_workers) {
            const int wid = pool->n_workers;
            pool->worker_args[wid].pool = pool;
            pool->worker_args[wid].wid  = wid;
            atomic_store_explicit(&pool->w_slot[wid].gen, 0ULL, memory_order_relaxed);
            atomic_store_explicit(&pool->w_slot[wid].sleeping, 0, memory_order_relaxed);
            if (pthread_create(&pool->workers[wid], NULL, aud_tpool_worker_main,
                               &pool->worker_args[wid]) != 0) {
                nt = pool->n_workers + 1;
                break;
            }
            pool->n_workers++;
        }
        pthread_mutex_unlock(&pool->mu);
    }
    return nt;
}

static void aud_tpool_run_locked(aud_tpool_t *pool, aud_tpool_fn_t fn, void *ctx, int nt) {
    nt = aud_tpool_ensure_workers_locked(pool, nt);
    if (nt <= 1) {
        fn(ctx, 0, 1);
        return;
    }

    const int active = nt - 1;
    pool->fn     = fn;
    pool->ctx    = ctx;
    pool->cur_nt = nt;
    atomic_store_explicit(&pool->done_workers, 0, memory_order_relaxed);

    for (int w = 0; w < active; w++) {
        uint64_t next_gen = atomic_load_explicit(&pool->w_slot[w].gen, memory_order_relaxed) + 1ULL;
        atomic_store_explicit(&pool->w_slot[w].gen, next_gen, memory_order_release);
    }
    /* Single full Dekker fence across all active slots (replaces active x seq_cst RMWs!) */
    atomic_thread_fence(memory_order_seq_cst);

    bool need_wake = false;
    for (int w = 0; w < active; w++) {
        if (atomic_load_explicit(&pool->w_slot[w].sleeping, memory_order_acquire) != 0) {
            need_wake = true;
            break;
        }
    }
    if (need_wake) {
        pthread_mutex_lock(&pool->mu);
        pthread_cond_broadcast(&pool->cv_work);
        pthread_mutex_unlock(&pool->mu);
    }

    /* Main thread executes slice 0 immediately */
    fn(ctx, 0, nt);

    int spin = 0;
    while (atomic_load_explicit(&pool->done_workers, memory_order_acquire) < active) {
        aud_cpu_relax();
        if (++spin > 8192) {
            sched_yield();
            spin = 0;
        }
    }
}

static void aud_tpool_run(aud_tpool_fn_t fn, void *ctx, int nt) {
    if (nt <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    if (nt > Q4_AUD_TPOOL_MAX_THREADS) nt = Q4_AUD_TPOOL_MAX_THREADS;

    aud_tpool_t *pool = aud_cur_tpool();
    /* Contention-free 1T fallback if concurrent threads share the same pool */
    if (pthread_mutex_trylock(&pool->dispatch_mu) != 0) {
        fn(ctx, 0, 1);
        return;
    }
    if (pool->shutdown_done) {
        pthread_mutex_unlock(&pool->dispatch_mu);
        fn(ctx, 0, 1);
        return;
    }

    aud_tpool_run_locked(pool, fn, ctx, nt);
    pthread_mutex_unlock(&pool->dispatch_mu);
}

void q4_aud_parallel_for(q4_aud_par_fn_t fn, void *ctx, int n_threads) {
    if (!fn) return;
    aud_tpool_run((aud_tpool_fn_t)fn, ctx, n_threads);
}

static inline float aud_fp16_fast(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 hf;
    memcpy(&hf, &h, 2u);
    return (float)hf;
#else
    return q4_aud_fp16_to_f32(h);
#endif
}

static void *aud_alloc_aligned64(size_t bytes) {
    if (bytes == 0u) bytes = 64u;
    void *p = NULL;
    if (posix_memalign(&p, 64u, bytes) == 0 && p) return p;
    return malloc(bytes);
}

static inline void q8_quant_blk32(const float *x, uint32_t K, size_t base,
                                  int8_t dst[32], float *out_scale) {
#if defined(__aarch64__)
    if (base + 32u <= (size_t)K) {
        const float *p = x + base;
        float32x4_t m0 = vabsq_f32(vld1q_f32(p +  0));
        float32x4_t m1 = vabsq_f32(vld1q_f32(p +  4));
        float32x4_t m2 = vabsq_f32(vld1q_f32(p +  8));
        float32x4_t m3 = vabsq_f32(vld1q_f32(p + 12));
        float32x4_t m4 = vabsq_f32(vld1q_f32(p + 16));
        float32x4_t m5 = vabsq_f32(vld1q_f32(p + 20));
        float32x4_t m6 = vabsq_f32(vld1q_f32(p + 24));
        float32x4_t m7 = vabsq_f32(vld1q_f32(p + 28));
        m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
        m4 = vmaxq_f32(vmaxq_f32(m4, m5), vmaxq_f32(m6, m7));
        const float amax  = vmaxvq_f32(vmaxq_f32(m0, m4));
        const float d     = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        *out_scale = d;
        const float32x4_t iv   = vdupq_n_f32(inv_d);
        const int32x4_t   lo_c = vdupq_n_s32(-127);
        const int32x4_t   hi_c = vdupq_n_s32( 127);
        for (int g = 0; g < 2; g++) {
            const float *pg = p + g * 16;
            int32x4_t q0 = vminq_s32(hi_c, vmaxq_s32(lo_c, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(pg +  0), iv))));
            int32x4_t q1 = vminq_s32(hi_c, vmaxq_s32(lo_c, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(pg +  4), iv))));
            int32x4_t q2 = vminq_s32(hi_c, vmaxq_s32(lo_c, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(pg +  8), iv))));
            int32x4_t q3 = vminq_s32(hi_c, vmaxq_s32(lo_c, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(pg + 12), iv))));
            int16x8_t s0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t s1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            vst1q_s8(dst + g * 16, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
        }
        return;
    }
#endif
    float amax = 0.0f;
    for (size_t i = 0u; i < 32u; i++) {
        float v = (base + i < K) ? fabsf(x[base + i]) : 0.0f;
        if (v > amax) amax = v;
    }
    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    *out_scale = d;
    for (size_t i = 0u; i < 32u; i++) {
        float v = (base + i < K) ? x[base + i] : 0.0f;
        int q = (int)lrintf(v * inv_d);
        if (q < -127) q = -127;
        if (q >  127) q =  127;
        dst[i] = (int8_t)q;
    }
}

static void q8_act_quantize_into(const float *x, uint32_t K, float *scales, int8_t *qs, size_t nb) {
    for (size_t b = 0u; b < nb; b++) {
        q8_quant_blk32(x, K, b * 32u, qs + b * 32u, &scales[b]);
    }
}

static inline float dot_f32_row(const float *w, const float *x, uint32_t K) {
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 8u <= K; k += 8u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(w + k),      vld1q_f32(x + k));
        acc1 = vfmaq_f32(acc1, vld1q_f32(w + k + 4u), vld1q_f32(x + k + 4u));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; k < K; k++) sum += w[k] * x[k];
    return sum;
#else
    double sum = 0.0;
    for (uint32_t k = 0u; k < K; k++) sum += (double)w[k] * (double)x[k];
    return (float)sum;
#endif
}

static inline float dot_q8_0_row(const uint8_t *w_row, const q8_act_vec_t *ax) {
    const size_t nb = ax->nb;
#if defined(__aarch64__)
    if (aud_has_sdot()) {
        return q4aud_gemv_q8_0_sdot_aarch64(w_row, ax->qs, ax->scales, (uint32_t)nb);
    }
#endif
    float acc = 0.0f;
    for (size_t b = 0u; b < nb; b++) {
        const uint8_t *blk = w_row + b * Q4_AUD_Q8_BLOCK_BYTES;
        uint16_t dh = 0u;
        memcpy(&dh, blk, 2u);
        const float dw = q4_aud_fp16_to_f32(dh);
        const int8_t *wq = (const int8_t *)(blk + 2u);
        const int8_t *xq = ax->qs + b * 32u;
#if defined(__aarch64__)
        int16x8_t p0 = vmull_s8(vld1_s8(wq +  0), vld1_s8(xq +  0));
        int16x8_t p1 = vmull_s8(vld1_s8(wq +  8), vld1_s8(xq +  8));
        int16x8_t p2 = vmull_s8(vld1_s8(wq + 16), vld1_s8(xq + 16));
        int16x8_t p3 = vmull_s8(vld1_s8(wq + 24), vld1_s8(xq + 24));
        int32x4_t s0 = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
        int32x4_t s1 = vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3));
        int32_t idot = vaddvq_s32(vaddq_s32(s0, s1));
#else
        int32_t idot = 0;
        for (int i = 0; i < 32; i++) idot += (int32_t)wq[i] * (int32_t)xq[i];
#endif
        acc += (dw * ax->scales[b]) * (float)idot;
    }
    return acc;
}

static inline float dot_q4_0_row(const uint8_t *w_row, const q8_act_vec_t *ax) {
    const size_t nb = ax->nb;
#if defined(__aarch64__)
    if (aud_has_sdot()) {
        return q4aud_gemv_q4_0_sdot_aarch64(w_row, ax->qs, ax->scales, (uint32_t)nb);
    }
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  sub8    = vdupq_n_s8(8);
#endif
    float acc = 0.0f;
    for (size_t b = 0u; b < nb; b++) {
        const uint8_t *blk = w_row + b * Q4_AUD_Q4_BLOCK_BYTES;
        uint16_t dh = 0u;
        memcpy(&dh, blk, 2u);
        const float dw = q4_aud_fp16_to_f32(dh);
        const uint8_t *qs = blk + 2u;
        const int8_t  *xq = ax->qs + b * 32u;
#if defined(__aarch64__)
        uint8x16_t raw = vld1q_u8(qs);
        int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), sub8);
        int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)),     sub8);
        int16x8_t p0 = vmull_s8(vget_low_s8(lo),  vld1_s8(xq +  0));
        int16x8_t p1 = vmull_s8(vget_high_s8(lo), vld1_s8(xq +  8));
        int16x8_t p2 = vmull_s8(vget_low_s8(hi),  vld1_s8(xq + 16));
        int16x8_t p3 = vmull_s8(vget_high_s8(hi), vld1_s8(xq + 24));
        int32x4_t s0 = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
        int32x4_t s1 = vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3));
        int32_t idot = vaddvq_s32(vaddq_s32(s0, s1));
#else
        int32_t idot = 0;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)(qs[j] & 0x0Fu) - 8;
            int q1 = (int)(qs[j] >> 4) - 8;
            idot += q0 * (int32_t)xq[j] + q1 * (int32_t)xq[j + 16];
        }
#endif
        acc += (dw * ax->scales[b]) * (float)idot;
    }
    return acc;
}

static inline bool aud_is_quant_qtype(uint32_t qtype) {
    return (qtype == (uint32_t)Q4_AUD_QT_Q8_0_G32 ||
            qtype == (uint32_t)Q4_AUD_QT_Q4_0_G32 ||
            qtype == (uint32_t)Q4_AUD_QT_Q5_0_G32 ||
            qtype == (uint32_t)Q4_AUD_QT_Q5_0_4X4);
}

static inline float dot_q5_0_row(const uint8_t *w_row, const q8_act_vec_t *ax) {
    const size_t nb = ax->nb;
#if defined(__aarch64__)
    if (aud_has_sdot()) {
        return q4aud_gemv_q5_0_sdot_aarch64(w_row, ax->qs, ax->scales, (uint32_t)nb);
    }
#endif
    float acc = 0.0f;
    for (size_t b = 0u; b < nb; b++) {
        const uint8_t *blk = w_row + b * Q4_AUD_Q5_BLOCK_BYTES;
        uint16_t dh = 0u;
        memcpy(&dh, blk, 2u);
        const float dw = aud_fp16_fast(dh);
        const uint32_t qh_bits = ((uint32_t)blk[2]) |
                                 ((uint32_t)blk[3] << 8) |
                                 ((uint32_t)blk[4] << 16) |
                                 ((uint32_t)blk[5] << 24);
        const uint8_t *qs = blk + 6u;
        const int8_t  *xq = ax->qs + b * 32u;
        int32_t idot = 0;
        for (int j = 0; j < 16; j++) {
            const int hi0 = (int)((qh_bits >> j) & 1u) << 4;
            const int hi1 = (int)((qh_bits >> (j + 16)) & 1u) << 4;
            const int q0  = ((int)(qs[j] & 0x0Fu) | hi0) - 16;
            const int q1  = ((int)(qs[j] >> 4)    | hi1) - 16;
            idot += q0 * (int32_t)xq[j] + q1 * (int32_t)xq[j + 16];
        }
        acc += (dw * ax->scales[b]) * (float)idot;
    }
    return acc;
}

static inline void dot_q5_0_4row(const uint8_t *w0, const uint8_t *w1,
                                 const uint8_t *w2, const uint8_t *w3,
                                 const q8_act_vec_t *ax, float out[4]) {
    const size_t nb = ax->nb;
#if defined(__aarch64__)
    if (aud_has_sdot()) {
        q4aud_gemv_q5_0_4row_sdot_aarch64(w0, w1, w2, w3, ax->qs, ax->scales, (uint32_t)nb, out);
        return;
    }
#endif
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (size_t b = 0u; b < nb; b++) {
        const size_t off = b * Q4_AUD_Q5_BLOCK_BYTES;
        const int8_t *xq = ax->qs + b * 32u;
        const float   dx = ax->scales[b];
        const uint8_t *ws[4] = { w0 + off, w1 + off, w2 + off, w3 + off };
        float dws[4];
        int32_t idots[4] = { 0, 0, 0, 0 };
        for (int r = 0; r < 4; r++) {
            uint16_t dh = 0u;
            memcpy(&dh, ws[r], 2u);
            dws[r] = aud_fp16_fast(dh);
            const uint32_t qh_bits = ((uint32_t)ws[r][2]) |
                                     ((uint32_t)ws[r][3] << 8) |
                                     ((uint32_t)ws[r][4] << 16) |
                                     ((uint32_t)ws[r][5] << 24);
            const uint8_t *qs = ws[r] + 6u;
            int32_t s = 0;
            for (int j = 0; j < 16; j++) {
                const int hi0 = (int)((qh_bits >> j) & 1u) << 4;
                const int hi1 = (int)((qh_bits >> (j + 16)) & 1u) << 4;
                const int q0  = ((int)(qs[j] & 0x0Fu) | hi0) - 16;
                const int q1  = ((int)(qs[j] >> 4)    | hi1) - 16;
                s += q0 * (int32_t)xq[j] + q1 * (int32_t)xq[j + 16];
            }
            idots[r] = s;
        }
        acc0 += (dws[0] * dx) * (float)idots[0];
        acc1 += (dws[1] * dx) * (float)idots[1];
        acc2 += (dws[2] * dx) * (float)idots[2];
        acc3 += (dws[3] * dx) * (float)idots[3];
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
}

static inline void dot_q5_0_4x4(const uint8_t *w_grp,
                                const q8_act_vec_t *ax,
                                float out[4]) {
    const size_t nb = ax->nb;
#if defined(__aarch64__)
    if (aud_has_sdot()) {
        q4aud_gemv_q5_0_4x4_sdot_aarch64(w_grp, ax->qs, ax->scales, (uint32_t)nb, out);
        return;
    }
#endif
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (size_t b = 0u; b < nb; b++) {
        const uint8_t *sblk = w_grp + b * Q4_AUD_Q5_4X4_BLOCK_BYTES;
        const int8_t  *xq   = ax->qs + b * 32u;
        const float    dx   = ax->scales[b];
        for (int r = 0; r < 4; r++) {
            uint16_t dh = 0u;
            memcpy(&dh, sblk + (size_t)r * 2u, 2u);
            const float dw = aud_fp16_fast(dh);
            const uint8_t *qh = sblk + 8u + (size_t)r * 4u;
            const uint32_t qh_bits = ((uint32_t)qh[0]) |
                                     ((uint32_t)qh[1] << 8) |
                                     ((uint32_t)qh[2] << 16) |
                                     ((uint32_t)qh[3] << 24);
            const uint8_t *qs = sblk + 24u + (size_t)r * 16u;
            int32_t s = 0;
            for (int j = 0; j < 16; j++) {
                const int hi0 = (int)((qh_bits >> j) & 1u) << 4;
                const int hi1 = (int)((qh_bits >> (j + 16)) & 1u) << 4;
                const int q0  = ((int)(qs[j] & 0x0Fu) | hi0) - 16;
                const int q1  = ((int)(qs[j] >> 4)    | hi1) - 16;
                s += q0 * (int32_t)xq[j] + q1 * (int32_t)xq[j + 16];
            }
            acc[r] += (dw * dx) * (float)s;
        }
    }
    out[0] = acc[0]; out[1] = acc[1]; out[2] = acc[2]; out[3] = acc[3];
}

static float dot_generic_row(const uint8_t *w_row, uint32_t qtype, uint32_t K,
                             const float *x, const q8_act_vec_t *ax) {
    if (qtype == (uint32_t)Q4_AUD_QT_F32) {
        if ((((uintptr_t)w_row) & (sizeof(float) - 1u)) == 0u) {
            return dot_f32_row((const float *)w_row, x, K);
        }
        double sum = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            float wv = 0.0f;
            memcpy(&wv, w_row + (size_t)k * sizeof(float), sizeof(float));
            sum += (double)wv * (double)x[k];
        }
        return (float)sum;
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q8_0_G32 && ax && ax->qs) {
        return dot_q8_0_row(w_row, ax);
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q4_0_G32 && ax && ax->qs) {
        return dot_q4_0_row(w_row, ax);
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q5_0_G32 && ax && ax->qs) {
        return dot_q5_0_row(w_row, ax);
    } else if (qtype == (uint32_t)Q4_AUD_QT_F16) {
        double sum = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            uint16_t h = 0u;
            memcpy(&h, w_row + (size_t)k * 2u, 2u);
            sum += (double)q4_aud_fp16_to_f32(h) * (double)x[k];
        }
        return (float)sum;
    } else if (qtype == (uint32_t)Q4_AUD_QT_BF16) {
        double sum = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            uint16_t b = 0u;
            memcpy(&b, w_row + (size_t)k * 2u, 2u);
            sum += (double)q4_aud_bf16_to_f32(b) * (double)x[k];
        }
        return (float)sum;
    }
    return 0.0f;
}

static inline float dot_row_by_index(const uint8_t *w_data, uint32_t qtype, uint32_t row,
                                     uint32_t K, size_t rstride,
                                     const float *x, const q8_act_vec_t *ax) {
    if (qtype == (uint32_t)Q4_AUD_QT_Q5_0_4X4 && ax && ax->qs) {
        float out4[4];
        dot_q5_0_4x4(w_data + (size_t)(row >> 2) * rstride, ax, out4);
        return out4[row & 3u];
    }
    return dot_generic_row(w_data + (size_t)row * rstride, qtype, K, x, ax);
}

static inline void dot_q8_0_4row(const uint8_t *w0, const uint8_t *w1,
                                 const uint8_t *w2, const uint8_t *w3,
                                 const q8_act_vec_t *ax, float out[4]) {
    const size_t nb = ax->nb;
#if defined(__aarch64__)
    if (aud_has_sdot()) {
        q4aud_gemv_q8_0_4row_sdot_aarch64(w0, w1, w2, w3, ax->qs, ax->scales, (uint32_t)nb, out);
        return;
    }
#endif
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (size_t b = 0u; b < nb; b++) {
        const size_t off = b * Q4_AUD_Q8_BLOCK_BYTES;
        const int8_t *xq = ax->qs + b * 32u;
        const float   dx = ax->scales[b];
        const uint8_t *ws[4] = { w0 + off, w1 + off, w2 + off, w3 + off };
        float dws[4];
        int32_t idots[4] = { 0, 0, 0, 0 };
#if defined(__aarch64__)
        const int8x8_t x0 = vld1_s8(xq +  0);
        const int8x8_t x1 = vld1_s8(xq +  8);
        const int8x8_t x2 = vld1_s8(xq + 16);
        const int8x8_t x3 = vld1_s8(xq + 24);
        for (int r = 0; r < 4; r++) {
            uint16_t dh = 0u;
            memcpy(&dh, ws[r], 2u);
            dws[r] = aud_fp16_fast(dh);
            const int8_t *wq = (const int8_t *)(ws[r] + 2u);
            int16x8_t p0 = vmull_s8(vld1_s8(wq +  0), x0);
            int16x8_t p1 = vmull_s8(vld1_s8(wq +  8), x1);
            int16x8_t p2 = vmull_s8(vld1_s8(wq + 16), x2);
            int16x8_t p3 = vmull_s8(vld1_s8(wq + 24), x3);
            int32x4_t s0 = vpadalq_s16(vpaddlq_s16(p0), p1);
            int32x4_t s1 = vpadalq_s16(vpaddlq_s16(p2), p3);
            idots[r] = vaddvq_s32(vaddq_s32(s0, s1));
        }
#else
        for (int r = 0; r < 4; r++) {
            uint16_t dh = 0u;
            memcpy(&dh, ws[r], 2u);
            dws[r] = aud_fp16_fast(dh);
            const int8_t *wq = (const int8_t *)(ws[r] + 2u);
            int32_t s = 0;
            for (int i = 0; i < 32; i++) s += (int32_t)wq[i] * (int32_t)xq[i];
            idots[r] = s;
        }
#endif
        acc0 += (dws[0] * dx) * (float)idots[0];
        acc1 += (dws[1] * dx) * (float)idots[1];
        acc2 += (dws[2] * dx) * (float)idots[2];
        acc3 += (dws[3] * dx) * (float)idots[3];
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
}

static inline void dot_q4_0_4row(const uint8_t *w0, const uint8_t *w1,
                                 const uint8_t *w2, const uint8_t *w3,
                                 const q8_act_vec_t *ax, float out[4]) {
    const size_t nb = ax->nb;
#if defined(__aarch64__)
    if (aud_has_sdot()) {
        q4aud_gemv_q4_0_4row_sdot_aarch64(w0, w1, w2, w3, ax->qs, ax->scales, (uint32_t)nb, out);
        return;
    }
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  sub8    = vdupq_n_s8(8);
#endif
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (size_t b = 0u; b < nb; b++) {
        const size_t off = b * Q4_AUD_Q4_BLOCK_BYTES;
        const int8_t *xq = ax->qs + b * 32u;
        const float   dx = ax->scales[b];
        const uint8_t *ws[4] = { w0 + off, w1 + off, w2 + off, w3 + off };
        float dws[4];
        int32_t idots[4] = { 0, 0, 0, 0 };
#if defined(__aarch64__)
        const int8x8_t x0 = vld1_s8(xq +  0);
        const int8x8_t x1 = vld1_s8(xq +  8);
        const int8x8_t x2 = vld1_s8(xq + 16);
        const int8x8_t x3 = vld1_s8(xq + 24);
        for (int r = 0; r < 4; r++) {
            uint16_t dh = 0u;
            memcpy(&dh, ws[r], 2u);
            dws[r] = aud_fp16_fast(dh);
            uint8x16_t raw = vld1q_u8(ws[r] + 2u);
            int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), sub8);
            int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)),     sub8);
            int16x8_t p0 = vmull_s8(vget_low_s8(lo),  x0);
            int16x8_t p1 = vmull_s8(vget_high_s8(lo), x1);
            int16x8_t p2 = vmull_s8(vget_low_s8(hi),  x2);
            int16x8_t p3 = vmull_s8(vget_high_s8(hi), x3);
            int32x4_t s0 = vpadalq_s16(vpaddlq_s16(p0), p1);
            int32x4_t s1 = vpadalq_s16(vpaddlq_s16(p2), p3);
            idots[r] = vaddvq_s32(vaddq_s32(s0, s1));
        }
#else
        for (int r = 0; r < 4; r++) {
            uint16_t dh = 0u;
            memcpy(&dh, ws[r], 2u);
            dws[r] = aud_fp16_fast(dh);
            const uint8_t *qs = ws[r] + 2u;
            int32_t s = 0;
            for (int j = 0; j < 16; j++) {
                int q0 = (int)(qs[j] & 0x0Fu) - 8;
                int q1 = (int)(qs[j] >> 4) - 8;
                s += q0 * (int32_t)xq[j] + q1 * (int32_t)xq[j + 16];
            }
            idots[r] = s;
        }
#endif
        acc0 += (dws[0] * dx) * (float)idots[0];
        acc1 += (dws[1] * dx) * (float)idots[1];
        acc2 += (dws[2] * dx) * (float)idots[2];
        acc3 += (dws[3] * dx) * (float)idots[3];
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
}

static inline float aud_silu_scalar(float v) {
    return v / (1.0f + expf(-v));
}

#if defined(__aarch64__)
/* IEEE-754 Cody-Waite degree-6 Horner expf on [-87, +87]: max_rel_err < 1.5e-7 (~1 ULP) */
static inline float32x4_t aud_expf_neon_4(float32x4_t x) {
    const float32x4_t lo    = vdupq_n_f32(-87.0f);
    const float32x4_t hi    = vdupq_n_f32( 87.0f);
    const float32x4_t l2e   = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_h = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_l = vdupq_n_f32(-2.12194440e-4f);
    x = vminq_f32(vmaxq_f32(x, lo), hi);
    const float32x4_t kf = vrndnq_f32(vmulq_f32(x, l2e));
    const int32x4_t   ki = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(x, kf, ln2_h);
    r = vfmsq_f32(r, kf, ln2_l);
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);
    const int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(exp_bits));
}

static inline float32x4_t aud_silu_neon_4(float32x4_t v) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t den = vaddq_f32(one, aud_expf_neon_4(vnegq_f32(v)));
    return vdivq_f32(v, den);
}
#endif

static inline void gemv_run_row_range(const uint8_t *w_data,
                                      uint32_t qtype,
                                      uint32_t K,
                                      size_t rs,
                                      const float *bias_opt,
                                      const float *x,
                                      const q8_act_vec_t *ax,
                                      float *y,
                                      uint32_t n0,
                                      uint32_t n1) {
    if (ax && ax->qs && qtype == (uint32_t)Q4_AUD_QT_Q5_0_4X4) {
        uint32_t n = n0;
        while (n < n1) {
            const uint32_t g   = n >> 2;
            const uint32_t r0  = n & 3u;
            const uint32_t cnt = (n1 - n < (4u - r0)) ? (n1 - n) : (4u - r0);
            float out4[4];
            dot_q5_0_4x4(w_data + (size_t)g * rs, ax, out4);
            for (uint32_t i = 0u; i < cnt; i++) {
                float v = out4[r0 + i];
                if (bias_opt) v += bias_opt[n + i];
                y[n + i] = v;
            }
            n += cnt;
        }
        return;
    }

    if (ax && ax->qs && qtype == (uint32_t)Q4_AUD_QT_Q5_0_G32) {
        uint32_t n = n0;
        for (; n + 4u <= n1; n += 4u) {
            const uint8_t *base = w_data + (size_t)n * rs;
            float out4[4];
            dot_q5_0_4row(base, base + rs, base + 2u * rs, base + 3u * rs, ax, out4);
            if (bias_opt) {
                y[n + 0u] = out4[0] + bias_opt[n + 0u];
                y[n + 1u] = out4[1] + bias_opt[n + 1u];
                y[n + 2u] = out4[2] + bias_opt[n + 2u];
                y[n + 3u] = out4[3] + bias_opt[n + 3u];
            } else {
                y[n + 0u] = out4[0];
                y[n + 1u] = out4[1];
                y[n + 2u] = out4[2];
                y[n + 3u] = out4[3];
            }
        }
        for (; n < n1; n++) {
            float v = dot_q5_0_row(w_data + (size_t)n * rs, ax);
            if (bias_opt) v += bias_opt[n];
            y[n] = v;
        }
        return;
    }

    if (ax && ax->qs && qtype == (uint32_t)Q4_AUD_QT_Q4_0_G32) {
        uint32_t n = n0;
        for (; n + 4u <= n1; n += 4u) {
            const uint8_t *base = w_data + (size_t)n * rs;
            float out4[4];
            dot_q4_0_4row(base, base + rs, base + 2u * rs, base + 3u * rs, ax, out4);
            if (bias_opt) {
                y[n + 0u] = out4[0] + bias_opt[n + 0u];
                y[n + 1u] = out4[1] + bias_opt[n + 1u];
                y[n + 2u] = out4[2] + bias_opt[n + 2u];
                y[n + 3u] = out4[3] + bias_opt[n + 3u];
            } else {
                y[n + 0u] = out4[0];
                y[n + 1u] = out4[1];
                y[n + 2u] = out4[2];
                y[n + 3u] = out4[3];
            }
        }
        for (; n < n1; n++) {
            float v = dot_q4_0_row(w_data + (size_t)n * rs, ax);
            if (bias_opt) v += bias_opt[n];
            y[n] = v;
        }
        return;
    }

    if (ax && ax->qs && qtype == (uint32_t)Q4_AUD_QT_Q8_0_G32) {
        uint32_t n = n0;
        for (; n + 4u <= n1; n += 4u) {
            const uint8_t *base = w_data + (size_t)n * rs;
            float out4[4];
            dot_q8_0_4row(base, base + rs, base + 2u * rs, base + 3u * rs, ax, out4);
            if (bias_opt) {
                y[n + 0u] = out4[0] + bias_opt[n + 0u];
                y[n + 1u] = out4[1] + bias_opt[n + 1u];
                y[n + 2u] = out4[2] + bias_opt[n + 2u];
                y[n + 3u] = out4[3] + bias_opt[n + 3u];
            } else {
                y[n + 0u] = out4[0];
                y[n + 1u] = out4[1];
                y[n + 2u] = out4[2];
                y[n + 3u] = out4[3];
            }
        }
        for (; n < n1; n++) {
            float v = dot_q8_0_row(w_data + (size_t)n * rs, ax);
            if (bias_opt) v += bias_opt[n];
            y[n] = v;
        }
        return;
    }

    for (uint32_t n = n0; n < n1; n++) {
        float v = dot_generic_row(w_data + (size_t)n * rs, qtype, K, x, ax);
        if (bias_opt) v += bias_opt[n];
        y[n] = v;
    }
}

typedef struct gemv_ctx_s {
    const uint8_t      *w_data;
    uint32_t            qtype;
    uint32_t            N;
    uint32_t            K;
    size_t              rstride;
    const float        *bias_opt;
    const float        *x;
    const q8_act_vec_t *ax;
    float              *y;
    uint32_t            n_strips;
    uint32_t            chunk_strips;
    _Alignas(64) _Atomic uint32_t next_strip;
} gemv_ctx_t;

static void gemv_tpool_worker(void *arg, int tid, int nt) {
    gemv_ctx_t *j = (gemv_ctx_t *)arg;
    const uint32_t n_strips = j->n_strips;
    if (j->chunk_strips > 0u && nt > 1) {
        /* Dynamic work-stealing across Prime/Perf cores (0-ULP bit-exact!) */
        for (;;) {
            const uint32_t s0 = atomic_fetch_add_explicit(&j->next_strip, j->chunk_strips, memory_order_relaxed);
            if (s0 >= n_strips) break;
            uint32_t s1 = s0 + j->chunk_strips;
            if (s1 > n_strips) s1 = n_strips;
            const uint32_t n0 = (s0 * 4u < j->N) ? (s0 * 4u) : j->N;
            const uint32_t n1 = (s1 * 4u < j->N) ? (s1 * 4u) : j->N;
            if (n0 < n1) {
                gemv_run_row_range(j->w_data, j->qtype, j->K, j->rstride,
                                   j->bias_opt, j->x, j->ax, j->y, n0, n1);
            }
        }
        return;
    }

    const uint32_t s0 = (uint32_t)(((uint64_t)n_strips * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t s1 = (uint32_t)(((uint64_t)n_strips * (uint64_t)(tid + 1)) / (uint64_t)nt);
    const uint32_t n0 = (s0 * 4u < j->N) ? (s0 * 4u) : j->N;
    const uint32_t n1 = (s1 * 4u < j->N) ? (s1 * 4u) : j->N;
    if (n0 >= n1) return;
    gemv_run_row_range(j->w_data, j->qtype, j->K, j->rstride,
                       j->bias_opt, j->x, j->ax, j->y, n0, n1);
}

void q4_aud_gemv(const uint8_t *w_data,
                 uint32_t qtype,
                 uint32_t N,
                 uint32_t K,
                 const float *bias_opt,
                 const float *x,
                 float *y,
                 int n_threads) {
    if (!w_data || !x || !y || N == 0u || K == 0u) return;

    /* Zero-malloc stack fast path for quantized activations when K <= 8192 (nb <= 256) */
    float  stack_scales[256];
    int8_t stack_qs[256 * 32] __attribute__((aligned(16)));
    float  *heap_scales = NULL;
    int8_t *heap_qs     = NULL;
    q8_act_vec_t ax = { NULL, NULL, 0u };
    const q8_act_vec_t *ax_ptr = NULL;

    if (aud_is_quant_qtype(qtype)) {
        const size_t nb = ((size_t)K + 31u) / 32u;
        if (nb <= 256u) {
            ax.scales = stack_scales;
            ax.qs     = stack_qs;
            ax.nb     = nb;
        } else {
            heap_scales = (float *)malloc(nb * sizeof(float));
            heap_qs     = (int8_t *)aud_alloc_aligned64(nb * 32u);
            if (heap_scales && heap_qs) {
                ax.scales = heap_scales;
                ax.qs     = heap_qs;
                ax.nb     = nb;
            }
        }
        if (ax.scales && ax.qs) {
            q8_act_quantize_into(x, K, ax.scales, ax.qs, ax.nb);
            ax_ptr = &ax;
        }
    }

    const size_t rstride = row_byte_stride(qtype, K);
    int nt = (n_threads > 1) ? n_threads : 1;
    if (nt > Q4_AUD_TPOOL_MAX_THREADS) nt = Q4_AUD_TPOOL_MAX_THREADS;
    if (N < 64u) nt = 1;

    const uint32_t n_strips = (N + 3u) / 4u;
    uint32_t chunk_strips = 0u;
    if (nt > 1 && N >= 512u) {
        chunk_strips = (n_strips >= 4096u) ? 64u : 16u;
    }
    gemv_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.w_data       = w_data;
    ctx.qtype        = qtype;
    ctx.N            = N;
    ctx.K            = K;
    ctx.rstride      = rstride;
    ctx.bias_opt     = bias_opt;
    ctx.x            = x;
    ctx.ax           = ax_ptr;
    ctx.y            = y;
    ctx.n_strips     = n_strips;
    ctx.chunk_strips = chunk_strips;
    atomic_init(&ctx.next_strip, 0u);
    aud_tpool_run(gemv_tpool_worker, &ctx, nt);

    free(heap_scales);
    free(heap_qs);
}

typedef struct gemv_multi3_ctx_s {
    const uint8_t      *w[3];
    uint32_t            qt[3];
    uint32_t            N[3];
    size_t              rs[3];
    const float        *b[3];
    float              *y[3];
    uint32_t            strip_off[4];
    uint32_t            K;
    const float        *x;
    const q8_act_vec_t *ax;
    uint32_t            chunk_strips;
    _Alignas(64) _Atomic uint32_t next_strip;
} gemv_multi3_ctx_t;

static void gemv_multi3_run_range(const gemv_multi3_ctx_t *j, uint32_t s0, uint32_t s1) {
    for (int p = 0; p < 3; p++) {
        const uint32_t p0 = j->strip_off[p];
        const uint32_t p1 = j->strip_off[p + 1];
        if (s1 <= p0 || s0 >= p1) continue;
        const uint32_t ls0 = (s0 > p0) ? (s0 - p0) : 0u;
        const uint32_t ls1 = (s1 < p1) ? (s1 - p0) : (p1 - p0);
        const uint32_t n0  = (ls0 * 4u < j->N[p]) ? (ls0 * 4u) : j->N[p];
        const uint32_t n1  = (ls1 * 4u < j->N[p]) ? (ls1 * 4u) : j->N[p];
        if (n0 < n1) {
            gemv_run_row_range(j->w[p], j->qt[p], j->K, j->rs[p],
                               j->b[p], j->x, j->ax, j->y[p], n0, n1);
        }
    }
}

static void gemv_multi3_worker(void *arg, int tid, int nt) {
    gemv_multi3_ctx_t *j = (gemv_multi3_ctx_t *)arg;
    const uint32_t tot = j->strip_off[3];
    if (j->chunk_strips > 0u && nt > 1) {
        for (;;) {
            const uint32_t s0 = atomic_fetch_add_explicit(&j->next_strip, j->chunk_strips, memory_order_relaxed);
            if (s0 >= tot) break;
            uint32_t s1 = s0 + j->chunk_strips;
            if (s1 > tot) s1 = tot;
            gemv_multi3_run_range(j, s0, s1);
        }
        return;
    }
    const uint32_t s0 = (uint32_t)(((uint64_t)tot * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t s1 = (uint32_t)(((uint64_t)tot * (uint64_t)(tid + 1)) / (uint64_t)nt);
    if (s0 < s1) gemv_multi3_run_range(j, s0, s1);
}

void q4_aud_gemv_multi3(const uint8_t *w0, uint32_t qt0, uint32_t N0, const float *b0_opt, float *y0,
                        const uint8_t *w1, uint32_t qt1, uint32_t N1, const float *b1_opt, float *y1,
                        const uint8_t *w2, uint32_t qt2, uint32_t N2, const float *b2_opt, float *y2,
                        uint32_t K, const float *x, int n_threads) {
    if (!x || K == 0u) return;
    if (!w0 || !y0) N0 = 0u;
    if (!w1 || !y1) N1 = 0u;
    if (!w2 || !y2) N2 = 0u;
    const uint32_t tot_n = N0 + N1 + N2;
    if (tot_n == 0u) return;

    const bool need_q =
        (N0 > 0u && aud_is_quant_qtype(qt0)) ||
        (N1 > 0u && aud_is_quant_qtype(qt1)) ||
        (N2 > 0u && aud_is_quant_qtype(qt2));

    float  stack_scales[256];
    int8_t stack_qs[256 * 32] __attribute__((aligned(16)));
    float  *heap_scales = NULL;
    int8_t *heap_qs     = NULL;
    q8_act_vec_t ax = { NULL, NULL, 0u };
    const q8_act_vec_t *ax_ptr = NULL;

    if (need_q) {
        const size_t nb = ((size_t)K + 31u) / 32u;
        if (nb <= 256u) {
            ax.scales = stack_scales;
            ax.qs     = stack_qs;
            ax.nb     = nb;
        } else {
            heap_scales = (float *)malloc(nb * sizeof(float));
            heap_qs     = (int8_t *)aud_alloc_aligned64(nb * 32u);
            if (heap_scales && heap_qs) {
                ax.scales = heap_scales;
                ax.qs     = heap_qs;
                ax.nb     = nb;
            }
        }
        if (ax.scales && ax.qs) {
            q8_act_quantize_into(x, K, ax.scales, ax.qs, ax.nb);
            ax_ptr = &ax;
        }
    }

    gemv_multi3_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.w[0]  = w0; ctx.w[1]  = w1; ctx.w[2]  = w2;
    ctx.qt[0] = qt0; ctx.qt[1] = qt1; ctx.qt[2] = qt2;
    ctx.N[0]  = N0; ctx.N[1]  = N1; ctx.N[2]  = N2;
    ctx.rs[0] = (N0 > 0u) ? row_byte_stride(qt0, K) : 0u;
    ctx.rs[1] = (N1 > 0u) ? row_byte_stride(qt1, K) : 0u;
    ctx.rs[2] = (N2 > 0u) ? row_byte_stride(qt2, K) : 0u;
    ctx.b[0]  = b0_opt; ctx.b[1] = b1_opt; ctx.b[2] = b2_opt;
    ctx.y[0]  = y0; ctx.y[1] = y1; ctx.y[2] = y2;
    ctx.strip_off[0] = 0u;
    ctx.strip_off[1] = (N0 + 3u) / 4u;
    ctx.strip_off[2] = ctx.strip_off[1] + (N1 + 3u) / 4u;
    ctx.strip_off[3] = ctx.strip_off[2] + (N2 + 3u) / 4u;
    ctx.K  = K;
    ctx.x  = x;
    ctx.ax = ax_ptr;

    int nt = (n_threads > 1) ? n_threads : 1;
    if (nt > Q4_AUD_TPOOL_MAX_THREADS) nt = Q4_AUD_TPOOL_MAX_THREADS;
    if (tot_n < 64u) nt = 1;
    ctx.chunk_strips = (nt > 1 && tot_n >= 512u) ? 16u : 0u;
    atomic_init(&ctx.next_strip, 0u);

    aud_tpool_run(gemv_multi3_worker, &ctx, nt);
    free(heap_scales);
    free(heap_qs);
}

typedef struct gemv_swiglu_ctx_s {
    const uint8_t      *w_gate;
    uint32_t            qt_gate;
    size_t              rs_gate;
    const float        *b_gate;
    const uint8_t      *w_up;
    uint32_t            qt_up;
    size_t              rs_up;
    const float        *b_up;
    uint32_t            N;
    uint32_t            K;
    const float        *x;
    const q8_act_vec_t *ax;
    float              *y_out;
    uint32_t            n_strips;
    uint32_t            chunk_strips;
    _Alignas(64) _Atomic uint32_t next_strip;
} gemv_swiglu_ctx_t;

static void gemv_swiglu_run_range(const gemv_swiglu_ctx_t *j, uint32_t n0, uint32_t n1) {
    const bool fast_q8  = (j->ax && j->ax->qs &&
                           j->qt_gate == (uint32_t)Q4_AUD_QT_Q8_0_G32 &&
                           j->qt_up   == (uint32_t)Q4_AUD_QT_Q8_0_G32);
    const bool fast_q4  = (j->ax && j->ax->qs &&
                           j->qt_gate == (uint32_t)Q4_AUD_QT_Q4_0_G32 &&
                           j->qt_up   == (uint32_t)Q4_AUD_QT_Q4_0_G32);
    const bool fast_q5  = (j->ax && j->ax->qs &&
                           j->qt_gate == (uint32_t)Q4_AUD_QT_Q5_0_G32 &&
                           j->qt_up   == (uint32_t)Q4_AUD_QT_Q5_0_G32);
    const bool fast_q54 = (j->ax && j->ax->qs &&
                           j->qt_gate == (uint32_t)Q4_AUD_QT_Q5_0_4X4 &&
                           j->qt_up   == (uint32_t)Q4_AUD_QT_Q5_0_4X4);

    uint32_t n = n0;
    if (fast_q54) {
        const size_t rsg = j->rs_gate;
        const size_t rsu = j->rs_up;
        while (n < n1) {
            const uint32_t g   = n >> 2;
            const uint32_t r0  = n & 3u;
            const uint32_t cnt = (n1 - n < (4u - r0)) ? (n1 - n) : (4u - r0);
            float g4[4], u4[4];
            dot_q5_0_4x4(j->w_gate + (size_t)g * rsg, j->ax, g4);
            dot_q5_0_4x4(j->w_up   + (size_t)g * rsu, j->ax, u4);
            if (r0 == 0u && cnt == 4u) {
                if (j->b_gate) {
                    g4[0] += j->b_gate[n + 0u]; g4[1] += j->b_gate[n + 1u];
                    g4[2] += j->b_gate[n + 2u]; g4[3] += j->b_gate[n + 3u];
                }
                if (j->b_up) {
                    u4[0] += j->b_up[n + 0u]; u4[1] += j->b_up[n + 1u];
                    u4[2] += j->b_up[n + 2u]; u4[3] += j->b_up[n + 3u];
                }
#if defined(__aarch64__)
                float32x4_t gv = vld1q_f32(g4);
                float32x4_t uv = vld1q_f32(u4);
                vst1q_f32(j->y_out + n, vmulq_f32(aud_silu_neon_4(gv), uv));
#else
                for (uint32_t i = 0u; i < 4u; i++) {
                    j->y_out[n + i] = aud_silu_scalar(g4[i]) * u4[i];
                }
#endif
            } else {
                for (uint32_t i = 0u; i < cnt; i++) {
                    float gv = g4[r0 + i] + (j->b_gate ? j->b_gate[n + i] : 0.0f);
                    float uv = u4[r0 + i] + (j->b_up   ? j->b_up[n + i]   : 0.0f);
                    j->y_out[n + i] = aud_silu_scalar(gv) * uv;
                }
            }
            n += cnt;
        }
        return;
    }

    if (fast_q8 || fast_q4 || fast_q5) {
        const size_t rsg = j->rs_gate;
        const size_t rsu = j->rs_up;
        for (; n + 4u <= n1; n += 4u) {
            const uint8_t *bg = j->w_gate + (size_t)n * rsg;
            const uint8_t *bu = j->w_up   + (size_t)n * rsu;
            float g4[4], u4[4];
            if (fast_q8) {
                dot_q8_0_4row(bg, bg + rsg, bg + 2u * rsg, bg + 3u * rsg, j->ax, g4);
                dot_q8_0_4row(bu, bu + rsu, bu + 2u * rsu, bu + 3u * rsu, j->ax, u4);
            } else if (fast_q5) {
                dot_q5_0_4row(bg, bg + rsg, bg + 2u * rsg, bg + 3u * rsg, j->ax, g4);
                dot_q5_0_4row(bu, bu + rsu, bu + 2u * rsu, bu + 3u * rsu, j->ax, u4);
            } else {
                dot_q4_0_4row(bg, bg + rsg, bg + 2u * rsg, bg + 3u * rsg, j->ax, g4);
                dot_q4_0_4row(bu, bu + rsu, bu + 2u * rsu, bu + 3u * rsu, j->ax, u4);
            }
            if (j->b_gate) {
                g4[0] += j->b_gate[n + 0u]; g4[1] += j->b_gate[n + 1u];
                g4[2] += j->b_gate[n + 2u]; g4[3] += j->b_gate[n + 3u];
            }
            if (j->b_up) {
                u4[0] += j->b_up[n + 0u]; u4[1] += j->b_up[n + 1u];
                u4[2] += j->b_up[n + 2u]; u4[3] += j->b_up[n + 3u];
            }
#if defined(__aarch64__)
            float32x4_t gv = vld1q_f32(g4);
            float32x4_t uv = vld1q_f32(u4);
            vst1q_f32(j->y_out + n, vmulq_f32(aud_silu_neon_4(gv), uv));
#else
            for (uint32_t i = 0u; i < 4u; i++) {
                j->y_out[n + i] = aud_silu_scalar(g4[i]) * u4[i];
            }
#endif
        }
    }
    for (; n < n1; n++) {
        float gv = dot_row_by_index(j->w_gate, j->qt_gate, n, j->K, j->rs_gate, j->x, j->ax);
        float uv = dot_row_by_index(j->w_up,   j->qt_up,   n, j->K, j->rs_up,   j->x, j->ax);
        if (j->b_gate) gv += j->b_gate[n];
        if (j->b_up)   uv += j->b_up[n];
        j->y_out[n] = aud_silu_scalar(gv) * uv;
    }
}

static void gemv_swiglu_worker(void *arg, int tid, int nt) {
    gemv_swiglu_ctx_t *j = (gemv_swiglu_ctx_t *)arg;
    const uint32_t n_strips = j->n_strips;
    if (j->chunk_strips > 0u && nt > 1) {
        for (;;) {
            const uint32_t s0 = atomic_fetch_add_explicit(&j->next_strip, j->chunk_strips, memory_order_relaxed);
            if (s0 >= n_strips) break;
            uint32_t s1 = s0 + j->chunk_strips;
            if (s1 > n_strips) s1 = n_strips;
            const uint32_t n0 = (s0 * 4u < j->N) ? (s0 * 4u) : j->N;
            const uint32_t n1 = (s1 * 4u < j->N) ? (s1 * 4u) : j->N;
            if (n0 < n1) gemv_swiglu_run_range(j, n0, n1);
        }
        return;
    }
    const uint32_t s0 = (uint32_t)(((uint64_t)n_strips * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t s1 = (uint32_t)(((uint64_t)n_strips * (uint64_t)(tid + 1)) / (uint64_t)nt);
    const uint32_t n0 = (s0 * 4u < j->N) ? (s0 * 4u) : j->N;
    const uint32_t n1 = (s1 * 4u < j->N) ? (s1 * 4u) : j->N;
    if (n0 < n1) gemv_swiglu_run_range(j, n0, n1);
}

void q4_aud_gemv_swiglu(const uint8_t *w_gate, uint32_t qt_gate, const float *b_gate_opt,
                        const uint8_t *w_up,   uint32_t qt_up,   const float *b_up_opt,
                        uint32_t N, uint32_t K, const float *x, float *y_out, int n_threads) {
    if (!w_gate || !w_up || !x || !y_out || N == 0u || K == 0u) return;

    const bool need_q = (aud_is_quant_qtype(qt_gate) || aud_is_quant_qtype(qt_up));

    float  stack_scales[256];
    int8_t stack_qs[256 * 32] __attribute__((aligned(16)));
    float  *heap_scales = NULL;
    int8_t *heap_qs     = NULL;
    q8_act_vec_t ax = { NULL, NULL, 0u };
    const q8_act_vec_t *ax_ptr = NULL;

    if (need_q) {
        const size_t nb = ((size_t)K + 31u) / 32u;
        if (nb <= 256u) {
            ax.scales = stack_scales;
            ax.qs     = stack_qs;
            ax.nb     = nb;
        } else {
            heap_scales = (float *)malloc(nb * sizeof(float));
            heap_qs     = (int8_t *)aud_alloc_aligned64(nb * 32u);
            if (heap_scales && heap_qs) {
                ax.scales = heap_scales;
                ax.qs     = heap_qs;
                ax.nb     = nb;
            }
        }
        if (ax.scales && ax.qs) {
            q8_act_quantize_into(x, K, ax.scales, ax.qs, ax.nb);
            ax_ptr = &ax;
        }
    }

    int nt = (n_threads > 1) ? n_threads : 1;
    if (nt > Q4_AUD_TPOOL_MAX_THREADS) nt = Q4_AUD_TPOOL_MAX_THREADS;
    if (N < 64u) nt = 1;

    const uint32_t n_strips = (N + 3u) / 4u;
    gemv_swiglu_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.w_gate       = w_gate;
    ctx.qt_gate      = qt_gate;
    ctx.rs_gate      = row_byte_stride(qt_gate, K);
    ctx.b_gate       = b_gate_opt;
    ctx.w_up         = w_up;
    ctx.qt_up        = qt_up;
    ctx.rs_up        = row_byte_stride(qt_up, K);
    ctx.b_up         = b_up_opt;
    ctx.N            = N;
    ctx.K            = K;
    ctx.x            = x;
    ctx.ax           = ax_ptr;
    ctx.y_out        = y_out;
    ctx.n_strips     = n_strips;
    ctx.chunk_strips = (nt > 1 && N >= 512u) ? 16u : 0u;
    atomic_init(&ctx.next_strip, 0u);

    aud_tpool_run(gemv_swiglu_worker, &ctx, nt);
    free(heap_scales);
    free(heap_qs);
}

/* =========================================================================
 * 5b. Pre-Packed Tiled 8x8 M-Batched Q8_0_g32 & Q4_0_g32 GEMM
 *     - Pre-packs A ONCE per M-chunk (bounded <= 8 MB scratch)
 *     - Unpacks & packs each 8-row B tile ONCE in L1D/L2, sweeping ALL M tiles
 * ========================================================================= */

typedef enum aud_pack_mode_e {
    AUD_PACK_SCALAR  = 0,
    AUD_PACK_SDOT    = 1,
    AUD_PACK_SMMLA   = 2,
    AUD_PACK_SVEI8MM = 3
} aud_pack_mode_t;

static inline aud_pack_mode_t aud_select_pack_mode(void) {
#if defined(__aarch64__)
    if (aud_has_svei8mm()) return AUD_PACK_SVEI8MM;
    if (aud_has_i8mm())    return AUD_PACK_SMMLA;
    if (aud_has_sdot())    return AUD_PACK_SDOT;
#endif
    return AUD_PACK_SCALAR;
}

#if defined(__aarch64__)
static inline void pack_8x32_smmla(const int8_t raw[8][32], int8_t out_pack[256]) {
    for (int k8 = 0; k8 < 4; k8++) {
        const int koff = k8 * 8;
        for (int rp = 0; rp < 4; rp++) {
            int8_t *dst = out_pack + (k8 * 4 + rp) * 16;
            memcpy(dst + 0, raw[rp * 2 + 0] + koff, 8u);
            memcpy(dst + 8, raw[rp * 2 + 1] + koff, 8u);
        }
    }
}

static inline void pack_8x32_sdot(const int8_t raw[8][32], int8_t out_pack[256]) {
    for (int k4 = 0; k4 < 8; k4++) {
        const int koff = k4 * 4;
        for (int rg = 0; rg < 2; rg++) {
            int8_t *dst = out_pack + (k4 * 2 + rg) * 16;
            const int r0 = rg * 4;
            memcpy(dst +  0, raw[r0 + 0] + koff, 4u);
            memcpy(dst +  4, raw[r0 + 1] + koff, 4u);
            memcpy(dst +  8, raw[r0 + 2] + koff, 4u);
            memcpy(dst + 12, raw[r0 + 3] + koff, 4u);
        }
    }
}
#endif

static inline void pack_8x32_for_mode(const int8_t raw[8][32], int8_t out_pack[256],
                                      aud_pack_mode_t mode) {
    (void)mode;
#if defined(__aarch64__)
    if (mode == AUD_PACK_SVEI8MM || mode == AUD_PACK_SMMLA) { pack_8x32_smmla(raw, out_pack); return; }
    if (mode == AUD_PACK_SDOT) { pack_8x32_sdot(raw, out_pack); return; }
#endif
    memcpy(out_pack, raw, 256u);
}

static inline void blk32_packed_8x8_dispatch(const int8_t *a_pk,
                                             const int8_t *b_pk,
                                             aud_pack_mode_t mode,
                                             int32_t c_i32[8][8]) {
    (void)mode;
#if defined(__aarch64__)
    if (mode == AUD_PACK_SVEI8MM || mode == AUD_PACK_SMMLA) {
        q4aud_blk32_smmla_8x8_aarch64(a_pk, b_pk, &c_i32[0][0]);
        return;
    }
    if (mode == AUD_PACK_SDOT) {
        q4aud_blk32_sdot_8x8_aarch64(a_pk, b_pk, &c_i32[0][0]);
        return;
    }
    /* Fast baseline ARMv8.0-A NEON (vmull_s8 + vpadalq_s16) fallback when !aud_has_sdot() */
    for (int r = 0; r < 8; r++) {
        const int8_t *ar = a_pk + r * 32;
        const int8x8_t a0 = vld1_s8(ar +  0);
        const int8x8_t a1 = vld1_s8(ar +  8);
        const int8x8_t a2 = vld1_s8(ar + 16);
        const int8x8_t a3 = vld1_s8(ar + 24);
        for (int c = 0; c < 8; c++) {
            const int8_t *bc = b_pk + c * 32;
            int16x8_t p0 = vmull_s8(a0, vld1_s8(bc +  0));
            int16x8_t p1 = vmull_s8(a1, vld1_s8(bc +  8));
            int16x8_t p2 = vmull_s8(a2, vld1_s8(bc + 16));
            int16x8_t p3 = vmull_s8(a3, vld1_s8(bc + 24));
            int32x4_t s0 = vpadalq_s16(vpaddlq_s16(p0), p1);
            int32x4_t s1 = vpadalq_s16(vpaddlq_s16(p2), p3);
            c_i32[r][c] = vaddvq_s32(vaddq_s32(s0, s1));
        }
    }
    return;
#endif
    for (int r = 0; r < 8; r++) {
        const int8_t *ar = a_pk + r * 32;
        for (int c = 0; c < 8; c++) {
            const int8_t *bc = b_pk + c * 32;
            int32_t sum = 0;
            for (int k = 0; k < 32; k++) sum += (int32_t)ar[k] * (int32_t)bc[k];
            c_i32[r][c] = sum;
        }
    }
}

typedef struct pack_a_ctx_s {
    const float    *X;
    uint32_t        m_start;
    uint32_t        m_len;
    uint32_t        K;
    size_t          nb;
    uint32_t        mt;
    aud_pack_mode_t mode;
    int8_t         *a_pack; /* [mt][nb][256] */
    float          *a_sc;   /* [mt][nb][8] */
} pack_a_ctx_t;

static void tiled_q_pack_a_worker(void *arg, int tid, int nt) {
    const pack_a_ctx_t *p = (const pack_a_ctx_t *)arg;
    const uint32_t t0 = (uint32_t)(((uint64_t)p->mt * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)p->mt * (uint64_t)(tid + 1)) / (uint64_t)nt);
    if (t0 >= t1) return;

    int8_t a_raw[8][32] __attribute__((aligned(16)));
    for (uint32_t mti = t0; mti < t1; mti++) {
        const uint32_t m_off = mti * 8u;
        const uint32_t mc    = (m_off + 8u <= p->m_len) ? 8u : (p->m_len - m_off);
        const uint32_t m_abs = p->m_start + m_off;
        for (size_t b = 0u; b < p->nb; b++) {
            float *sc_dst = p->a_sc + ((size_t)mti * p->nb + b) * 8u;
            for (uint32_t r = 0u; r < mc; r++) {
                q8_quant_blk32(p->X + (size_t)(m_abs + r) * p->K, p->K, b * 32u,
                               a_raw[r], &sc_dst[r]);
            }
            for (uint32_t r = mc; r < 8u; r++) {
                sc_dst[r] = 0.0f;
                memset(a_raw[r], 0, 32u);
            }
            int8_t *pk_dst = p->a_pack + ((size_t)mti * p->nb + b) * 256u;
            pack_8x32_for_mode(a_raw, pk_dst, p->mode);
        }
    }
}

typedef struct tiled_q_gemm_ctx_s {
    const uint8_t  *w_data;
    uint32_t        qtype;
    uint32_t        m_start;
    uint32_t        m_len;
    uint32_t        mt;
    uint32_t        N;
    size_t          nb;
    size_t          rstride;
    aud_pack_mode_t mode;
    const float    *bias_opt;
    const int8_t   *a_pack; /* [mt][nb][256] */
    const float    *a_sc;   /* [mt][nb][8] */
    float          *Y;
    int8_t        **b_pack_pool; /* optional reusable per-thread B-pack buffers */
    float         **b_sc_pool;
    uint32_t        n_tiles;
    uint32_t        chunk_tiles;
    _Alignas(64) _Atomic uint32_t next_tile;
} tiled_q_gemm_ctx_t;

static void tiled_q_gemm_run_tile(const tiled_q_gemm_ctx_t *j,
                                  uint32_t nb0,
                                  int8_t *b_pack,
                                  float *b_sc) {
    const uint32_t nc     = (nb0 + 8u <= j->N) ? 8u : (j->N - nb0);
    const uint32_t qt     = j->qtype;
    const size_t   nb     = j->nb;

    int8_t  b_raw[8][32] __attribute__((aligned(16)));
    int32_t c_i32[8][8]  __attribute__((aligned(16)));
    float   acc[8][8]    __attribute__((aligned(16)));
#if defined(__aarch64__)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  sub8    = vdupq_n_s8(8);
#endif

    /* Step 1: Unpack & pack all nb blocks of this 8-row weight tile ONCE! */
    for (size_t b = 0u; b < nb; b++) {
        float *bs_dst = b_sc + b * 8u;
        for (uint32_t c = 0u; c < nc; c++) {
            if (qt == (uint32_t)Q4_AUD_QT_Q5_0_4X4) {
                const uint32_t row  = nb0 + c;
                const size_t   g    = (size_t)(row >> 2);
                const uint32_t r4   = row & 3u;
                const uint8_t *sblk = j->w_data + g * j->rstride + b * Q4_AUD_Q5_4X4_BLOCK_BYTES;
                uint16_t dh = 0u;
                memcpy(&dh, sblk + (size_t)r4 * 2u, 2u);
                bs_dst[c] = aud_fp16_fast(dh);
                const uint8_t *qh = sblk + 8u + (size_t)r4 * 4u;
                const uint32_t qh_bits = ((uint32_t)qh[0]) |
                                         ((uint32_t)qh[1] << 8) |
                                         ((uint32_t)qh[2] << 16) |
                                         ((uint32_t)qh[3] << 24);
                const uint8_t *qs = sblk + 24u + (size_t)r4 * 16u;
                for (int k = 0; k < 16; k++) {
                    const int hi0 = (int)((qh_bits >> k) & 1u) << 4;
                    const int hi1 = (int)((qh_bits >> (k + 16)) & 1u) << 4;
                    b_raw[c][k]      = (int8_t)(((int)(qs[k] & 0x0Fu) | hi0) - 16);
                    b_raw[c][k + 16] = (int8_t)(((int)(qs[k] >> 4)    | hi1) - 16);
                }
            } else if (qt == (uint32_t)Q4_AUD_QT_Q5_0_G32) {
                const uint8_t *blk = j->w_data + (size_t)(nb0 + c) * j->rstride + b * Q4_AUD_Q5_BLOCK_BYTES;
                uint16_t dh = 0u;
                memcpy(&dh, blk, 2u);
                bs_dst[c] = aud_fp16_fast(dh);
                const uint32_t qh_bits = ((uint32_t)blk[2]) |
                                         ((uint32_t)blk[3] << 8) |
                                         ((uint32_t)blk[4] << 16) |
                                         ((uint32_t)blk[5] << 24);
                const uint8_t *qs = blk + 6u;
                for (int k = 0; k < 16; k++) {
                    const int hi0 = (int)((qh_bits >> k) & 1u) << 4;
                    const int hi1 = (int)((qh_bits >> (k + 16)) & 1u) << 4;
                    b_raw[c][k]      = (int8_t)(((int)(qs[k] & 0x0Fu) | hi0) - 16);
                    b_raw[c][k + 16] = (int8_t)(((int)(qs[k] >> 4)    | hi1) - 16);
                }
            } else if (qt == (uint32_t)Q4_AUD_QT_Q4_0_G32) {
                const uint8_t *blk = j->w_data + (size_t)(nb0 + c) * j->rstride + b * Q4_AUD_Q4_BLOCK_BYTES;
                uint16_t dh = 0u;
                memcpy(&dh, blk, 2u);
                bs_dst[c] = aud_fp16_fast(dh);
                const uint8_t *qs = blk + 2u;
#if defined(__aarch64__)
                uint8x16_t raw = vld1q_u8(qs);
                int8x16_t  lo  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), sub8);
                int8x16_t  hi  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)),     sub8);
                vst1q_s8(b_raw[c] +  0, lo);
                vst1q_s8(b_raw[c] + 16, hi);
#else
                for (int k = 0; k < 16; k++) {
                    b_raw[c][k]      = (int8_t)((int)(qs[k] & 0x0Fu) - 8);
                    b_raw[c][k + 16] = (int8_t)((int)(qs[k] >> 4)    - 8);
                }
#endif
            } else {
                const uint8_t *blk = j->w_data + (size_t)(nb0 + c) * j->rstride + b * Q4_AUD_Q8_BLOCK_BYTES;
                uint16_t dh = 0u;
                memcpy(&dh, blk, 2u);
                bs_dst[c] = aud_fp16_fast(dh);
                memcpy(b_raw[c], blk + 2u, 32u);
            }
        }
        for (uint32_t c = nc; c < 8u; c++) {
            bs_dst[c] = 0.0f;
            memset(b_raw[c], 0, 32u);
        }
        pack_8x32_for_mode(b_raw, b_pack + b * 256u, j->mode);
    }

    /* Step 2: Sweep ALL M-tiles reusing pre-packed A and L1/L2-hot B! */
    for (uint32_t mti = 0u; mti < j->mt; mti++) {
        const uint32_t m_off = mti * 8u;
        const uint32_t mc    = (m_off + 8u <= j->m_len) ? 8u : (j->m_len - m_off);
        const uint32_t m_abs = j->m_start + m_off;

        const int8_t *a_tile_pk = j->a_pack + (size_t)mti * nb * 256u;
        const float  *a_tile_sc = j->a_sc   + (size_t)mti * nb * 8u;

#if defined(__aarch64__)
        if (j->mode == AUD_PACK_SVEI8MM) {
            q4aud_gemm_svei8mm_4x8_nb_aarch64(a_tile_pk, a_tile_sc, b_pack, b_sc,
                                              (uint32_t)nb, &acc[0][0]);
            if (mc > 4u) {
                q4aud_gemm_svei8mm_4x8_nb_aarch64(a_tile_pk + 32u, a_tile_sc + 4u, b_pack, b_sc,
                                                  (uint32_t)nb, &acc[4][0]);
            }
        } else if (j->mode == AUD_PACK_SMMLA) {
            q4aud_gemm_smmla_4x8_nb_aarch64(a_tile_pk, a_tile_sc, b_pack, b_sc,
                                            (uint32_t)nb, &acc[0][0]);
            if (mc > 4u) {
                q4aud_gemm_smmla_4x8_nb_aarch64(a_tile_pk + 32u, a_tile_sc + 4u, b_pack, b_sc,
                                                (uint32_t)nb, &acc[4][0]);
            }
        } else if (j->mode == AUD_PACK_SDOT) {
            q4aud_gemm_sdot_8x8_nb_aarch64(a_tile_pk, a_tile_sc, b_pack, b_sc,
                                           (uint32_t)nb, &acc[0][0]);
        } else {
            memset(acc, 0, sizeof(acc));
            for (size_t b = 0u; b < nb; b++) {
                blk32_packed_8x8_dispatch(a_tile_pk + b * 256u, b_pack + b * 256u, j->mode, c_i32);
                const float *as = a_tile_sc + b * 8u;
                const float *bs = b_sc + b * 8u;
                const float32x4_t bsc0 = vld1q_f32(bs + 0);
                const float32x4_t bsc1 = vld1q_f32(bs + 4);
                for (uint32_t r = 0u; r < mc; r++) {
                    const float32x4_t as_v = vdupq_n_f32(as[r]);
                    const float32x4_t s0   = vmulq_f32(bsc0, as_v);
                    const float32x4_t s1   = vmulq_f32(bsc1, as_v);
                    const float32x4_t f0   = vcvtq_f32_s32(vld1q_s32(&c_i32[r][0]));
                    const float32x4_t f1   = vcvtq_f32_s32(vld1q_s32(&c_i32[r][4]));
                    vst1q_f32(&acc[r][0], vfmaq_f32(vld1q_f32(&acc[r][0]), s0, f0));
                    vst1q_f32(&acc[r][4], vfmaq_f32(vld1q_f32(&acc[r][4]), s1, f1));
                }
            }
        }
#else
        memset(acc, 0, sizeof(acc));
        for (size_t b = 0u; b < nb; b++) {
            blk32_packed_8x8_dispatch(a_tile_pk + b * 256u, b_pack + b * 256u, j->mode, c_i32);
            const float *as = a_tile_sc + b * 8u;
            const float *bs = b_sc + b * 8u;
            for (uint32_t r = 0u; r < mc; r++) {
                const float asr = as[r];
                for (uint32_t c = 0u; c < nc; c++) {
                    acc[r][c] += (bs[c] * asr) * (float)c_i32[r][c];
                }
            }
        }
#endif

        for (uint32_t r = 0u; r < mc; r++) {
            float *yr = j->Y + (size_t)(m_abs + r) * j->N + nb0;
            if (j->bias_opt) {
                const float *br = j->bias_opt + nb0;
                for (uint32_t c = 0u; c < nc; c++) yr[c] = acc[r][c] + br[c];
            } else {
                memcpy(yr, acc[r], (size_t)nc * sizeof(float));
            }
        }
    }
}

static void tiled_q_gemm_tpool_worker(void *arg, int tid, int nt) {
    tiled_q_gemm_ctx_t *j = (tiled_q_gemm_ctx_t *)arg;
    const uint32_t n_tiles = j->n_tiles;
    int8_t *b_pack = (j->b_pack_pool && tid >= 0 && tid < Q4_AUD_TPOOL_MAX_THREADS)
                   ? j->b_pack_pool[tid] : NULL;
    float  *b_sc   = (j->b_sc_pool && tid >= 0 && tid < Q4_AUD_TPOOL_MAX_THREADS)
                   ? j->b_sc_pool[tid] : NULL;
    bool owned_b = false;
    if (!b_pack || !b_sc) {
        b_pack  = (int8_t *)aud_alloc_aligned64(j->nb * 256u);
        b_sc    = (float  *)aud_alloc_aligned64(j->nb * 8u * sizeof(float));
        owned_b = true;
        if (!b_pack || !b_sc) {
            free(b_pack);
            free(b_sc);
            return;
        }
    }

    if (j->chunk_tiles > 0u && nt > 1) {
        for (;;) {
            const uint32_t t0 = atomic_fetch_add_explicit(&j->next_tile, j->chunk_tiles, memory_order_relaxed);
            if (t0 >= n_tiles) break;
            uint32_t t1 = t0 + j->chunk_tiles;
            if (t1 > n_tiles) t1 = n_tiles;
            for (uint32_t ti = t0; ti < t1; ti++) {
                tiled_q_gemm_run_tile(j, ti * 8u, b_pack, b_sc);
            }
        }
    } else {
        const uint32_t t0 = (uint32_t)(((uint64_t)n_tiles * (uint64_t)tid) / (uint64_t)nt);
        const uint32_t t1 = (uint32_t)(((uint64_t)n_tiles * (uint64_t)(tid + 1)) / (uint64_t)nt);
        for (uint32_t ti = t0; ti < t1; ti++) {
            tiled_q_gemm_run_tile(j, ti * 8u, b_pack, b_sc);
        }
    }

    if (owned_b) {
        free(b_pack);
        free(b_sc);
    }
}

static bool aud_tpool_ensure_gemm_scratch_locked(aud_tpool_t *pool,
                                                 size_t need_a_pk,
                                                 size_t need_a_sc,
                                                 size_t need_b_pk,
                                                 size_t need_b_sc,
                                                 int nt) {
    if (need_a_pk > pool->gemm_a_pack_cap) {
        int8_t *p = (int8_t *)aud_alloc_aligned64(need_a_pk);
        if (!p) return false;
        free(pool->gemm_a_pack);
        pool->gemm_a_pack     = p;
        pool->gemm_a_pack_cap = need_a_pk;
    }
    if (need_a_sc > pool->gemm_a_sc_cap) {
        float *p = (float *)aud_alloc_aligned64(need_a_sc);
        if (!p) return false;
        free(pool->gemm_a_sc);
        pool->gemm_a_sc     = p;
        pool->gemm_a_sc_cap = need_a_sc;
    }
    for (int t = 0; t < nt; t++) {
        if (need_b_pk > pool->gemm_b_pack_cap[t]) {
            int8_t *p = (int8_t *)aud_alloc_aligned64(need_b_pk);
            if (!p) return false;
            free(pool->gemm_b_pack[t]);
            pool->gemm_b_pack[t]     = p;
            pool->gemm_b_pack_cap[t] = need_b_pk;
        }
        if (need_b_sc > pool->gemm_b_sc_cap[t]) {
            float *p = (float *)aud_alloc_aligned64(need_b_sc);
            if (!p) return false;
            free(pool->gemm_b_sc[t]);
            pool->gemm_b_sc[t]     = p;
            pool->gemm_b_sc_cap[t] = need_b_sc;
        }
    }
    return true;
}

static void tiled_q_gemm_multi_run(uint32_t n_proj,
                                   const uint8_t *const *w_ptrs,
                                   const uint32_t *qtypes,
                                   const uint32_t *Ns,
                                   const float *const *biases_opt,
                                   float *const *Ys,
                                   uint32_t M,
                                   uint32_t K,
                                   const float *X,
                                   int n_threads) {
    if (n_proj == 0u || !w_ptrs || !qtypes || !Ns || !Ys || !X || M == 0u || K == 0u) return;

    const size_t nb = ((size_t)K + 31u) / 32u;
    const aud_pack_mode_t mode = aud_select_pack_mode();

    int nt = (n_threads > 1) ? n_threads : 1;
    if (nt > Q4_AUD_TPOOL_MAX_THREADS) nt = Q4_AUD_TPOOL_MAX_THREADS;
    uint32_t max_N = 0u;
    for (uint32_t p = 0u; p < n_proj; p++) {
        if (Ns[p] > max_N) max_N = Ns[p];
    }
    if (max_N < 32u) nt = 1;

    /* Cap A-pack scratch at <= 8 MiB per M-chunk so peak RAM stays tiny on 12 GB Android */
    const size_t bytes_per_mt = nb * (256u + 8u * sizeof(float));
    size_t max_mt = (8u * 1024u * 1024u) / (bytes_per_mt ? bytes_per_mt : 1u);
    if (max_mt < 1u) max_mt = 1u;
    const uint32_t total_mt = (M + 7u) / 8u;
    if (max_mt > (size_t)total_mt) max_mt = (size_t)total_mt;

    const size_t need_a_pk = max_mt * nb * 256u;
    const size_t need_a_sc = max_mt * nb * 8u * sizeof(float);
    const size_t need_b_pk = nb * 256u;
    const size_t need_b_sc = nb * 8u * sizeof(float);

    aud_tpool_t *pool = aud_cur_tpool();
    bool use_pool = false;
    if (pthread_mutex_trylock(&pool->dispatch_mu) == 0) {
        if (!pool->shutdown_done) {
            int act_nt = (nt > 1) ? aud_tpool_ensure_workers_locked(pool, nt) : 1;
            if (aud_tpool_ensure_gemm_scratch_locked(pool, need_a_pk, need_a_sc, need_b_pk, need_b_sc, act_nt)) {
                use_pool = true;
                nt = act_nt;
            }
        }
        if (!use_pool) pthread_mutex_unlock(&pool->dispatch_mu);
    }

    int8_t *a_pack = NULL;
    float  *a_sc   = NULL;
    if (use_pool) {
        a_pack = pool->gemm_a_pack;
        a_sc   = pool->gemm_a_sc;
    } else {
        nt = 1;
        a_pack = (int8_t *)aud_alloc_aligned64(need_a_pk);
        a_sc   = (float  *)aud_alloc_aligned64(need_a_sc);
        if (!a_pack || !a_sc) {
            free(a_pack);
            free(a_sc);
            return;
        }
    }

    const uint32_t m_chunk_cap = (uint32_t)(max_mt * 8u);
    for (uint32_t m_start = 0u; m_start < M; m_start += m_chunk_cap) {
        const uint32_t m_len = (m_start + m_chunk_cap <= M) ? m_chunk_cap : (M - m_start);
        const uint32_t mt    = (m_len + 7u) / 8u;

        pack_a_ctx_t pctx = { X, m_start, m_len, K, nb, mt, mode, a_pack, a_sc };
        const int nt_pack = (use_pool && mt >= 8u && nt > 1) ? nt : 1;
        if (use_pool && nt_pack > 1) {
            aud_tpool_run_locked(pool, tiled_q_pack_a_worker, &pctx, nt_pack);
        } else {
            tiled_q_pack_a_worker(&pctx, 0, 1);
        }

        for (uint32_t p = 0u; p < n_proj; p++) {
            if (!w_ptrs[p] || !Ys[p] || Ns[p] == 0u) continue;
            const uint32_t n_tiles = (Ns[p] + 7u) / 8u;
            const int nt_p = (use_pool && Ns[p] >= 32u && nt > 1) ? nt : 1;

            tiled_q_gemm_ctx_t gctx;
            memset(&gctx, 0, sizeof(gctx));
            gctx.w_data      = w_ptrs[p];
            gctx.qtype       = qtypes[p];
            gctx.m_start     = m_start;
            gctx.m_len       = m_len;
            gctx.mt          = mt;
            gctx.N           = Ns[p];
            gctx.nb          = nb;
            gctx.rstride     = row_byte_stride(qtypes[p], K);
            gctx.mode        = mode;
            gctx.bias_opt    = biases_opt ? biases_opt[p] : NULL;
            gctx.a_pack      = a_pack;
            gctx.a_sc        = a_sc;
            gctx.Y           = Ys[p];
            gctx.b_pack_pool = use_pool ? pool->gemm_b_pack : NULL;
            gctx.b_sc_pool   = use_pool ? pool->gemm_b_sc   : NULL;
            gctx.n_tiles     = n_tiles;
            gctx.chunk_tiles = (nt_p > 1 && n_tiles >= 32u) ? 4u : 0u;
            atomic_init(&gctx.next_tile, 0u);

            if (use_pool && nt_p > 1) {
                aud_tpool_run_locked(pool, tiled_q_gemm_tpool_worker, &gctx, nt_p);
            } else {
                tiled_q_gemm_tpool_worker(&gctx, 0, 1);
            }
        }
    }

    if (use_pool) {
        pthread_mutex_unlock(&pool->dispatch_mu);
    } else {
        free(a_pack);
        free(a_sc);
    }
}

static void tiled_q_gemm_run(const uint8_t *w_data,
                             uint32_t qtype,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K,
                             const float *bias_opt,
                             const float *X,
                             float *Y,
                             int n_threads) {
    if (!w_data || !X || !Y || M == 0u || N == 0u || K == 0u) return;
    if (M == 1u) {
        q4_aud_gemv(w_data, qtype, N, K, bias_opt, X, Y, n_threads);
        return;
    }
    const uint8_t *ws[1] = { w_data };
    const uint32_t qts[1] = { qtype };
    const uint32_t ns[1]  = { N };
    const float   *bs[1]  = { bias_opt };
    float         *ys[1]  = { Y };
    tiled_q_gemm_multi_run(1u, ws, qts, ns, bs, ys, M, K, X, n_threads);
}

void q4_aud_gemm_q8_0(const uint8_t *w_data, uint32_t M, uint32_t N, uint32_t K,
                      const float *bias_opt, const float *X, float *Y, int n_threads) {
    tiled_q_gemm_run(w_data, Q4_AUD_QT_Q8_0_G32, M, N, K, bias_opt, X, Y, n_threads);
}

void q4_aud_gemm_q4_0(const uint8_t *w_data, uint32_t M, uint32_t N, uint32_t K,
                      const float *bias_opt, const float *X, float *Y, int n_threads) {
    tiled_q_gemm_run(w_data, Q4_AUD_QT_Q4_0_G32, M, N, K, bias_opt, X, Y, n_threads);
}

void q4_aud_gemm_q5_0(const uint8_t *w_data, uint32_t M, uint32_t N, uint32_t K,
                      const float *bias_opt, const float *X, float *Y, int n_threads) {
    tiled_q_gemm_run(w_data, Q4_AUD_QT_Q5_0_G32, M, N, K, bias_opt, X, Y, n_threads);
}

void q4_aud_gemm_q5_0_4x4(const uint8_t *w_data, uint32_t M, uint32_t N, uint32_t K,
                          const float *bias_opt, const float *X, float *Y, int n_threads) {
    tiled_q_gemm_run(w_data, Q4_AUD_QT_Q5_0_4X4, M, N, K, bias_opt, X, Y, n_threads);
}

typedef struct gemm_ctx_s {
    const uint8_t *w_data;
    uint32_t       qtype;
    uint32_t       M;
    uint32_t       N;
    uint32_t       K;
    size_t         rstride;
    const float   *bias_opt;
    const float   *X;
    float         *Y;
} gemm_ctx_t;

/* Cache-blocked 4x4 register-tiled FP32 GEMM (fixes 8x-64x DRAM re-read in Cohere conv3/6!) */
static void gemm_f32_worker(const gemm_ctx_t *j, uint32_t n0, uint32_t n1) {
    const float *W = (const float *)j->w_data;
    const float *X = j->X;
    float       *Y = j->Y;
    const uint32_t M = j->M, N = j->N, K = j->K;

    for (uint32_t m0 = 0u; m0 < M; m0 += 64u) {
        const uint32_t m1 = (m0 + 64u <= M) ? (m0 + 64u) : M;
        uint32_t n = n0;
        for (; n + 4u <= n1; n += 4u) {
            const float *w0 = W + (size_t)(n + 0u) * K;
            const float *w1 = W + (size_t)(n + 1u) * K;
            const float *w2 = W + (size_t)(n + 2u) * K;
            const float *w3 = W + (size_t)(n + 3u) * K;
            const float b0 = j->bias_opt ? j->bias_opt[n + 0u] : 0.0f;
            const float b1 = j->bias_opt ? j->bias_opt[n + 1u] : 0.0f;
            const float b2 = j->bias_opt ? j->bias_opt[n + 2u] : 0.0f;
            const float b3 = j->bias_opt ? j->bias_opt[n + 3u] : 0.0f;

            uint32_t m = m0;
#if defined(__aarch64__)
            for (; m + 4u <= m1; m += 4u) {
                const float *x0 = X + (size_t)(m + 0u) * K;
                const float *x1 = X + (size_t)(m + 1u) * K;
                const float *x2 = X + (size_t)(m + 2u) * K;
                const float *x3 = X + (size_t)(m + 3u) * K;
                float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
                uint32_t k = 0u;
                for (; k + 4u <= K; k += 4u) {
                    const float32x4_t wv0 = vld1q_f32(w0 + k);
                    const float32x4_t wv1 = vld1q_f32(w1 + k);
                    const float32x4_t wv2 = vld1q_f32(w2 + k);
                    const float32x4_t wv3 = vld1q_f32(w3 + k);
                    const float32x4_t xv0 = vld1q_f32(x0 + k);
                    c00 = vfmaq_f32(c00, xv0, wv0); c01 = vfmaq_f32(c01, xv0, wv1);
                    c02 = vfmaq_f32(c02, xv0, wv2); c03 = vfmaq_f32(c03, xv0, wv3);
                    const float32x4_t xv1 = vld1q_f32(x1 + k);
                    c10 = vfmaq_f32(c10, xv1, wv0); c11 = vfmaq_f32(c11, xv1, wv1);
                    c12 = vfmaq_f32(c12, xv1, wv2); c13 = vfmaq_f32(c13, xv1, wv3);
                    const float32x4_t xv2 = vld1q_f32(x2 + k);
                    c20 = vfmaq_f32(c20, xv2, wv0); c21 = vfmaq_f32(c21, xv2, wv1);
                    c22 = vfmaq_f32(c22, xv2, wv2); c23 = vfmaq_f32(c23, xv2, wv3);
                    const float32x4_t xv3 = vld1q_f32(x3 + k);
                    c30 = vfmaq_f32(c30, xv3, wv0); c31 = vfmaq_f32(c31, xv3, wv1);
                    c32 = vfmaq_f32(c32, xv3, wv2); c33 = vfmaq_f32(c33, xv3, wv3);
                }
                float s00 = vaddvq_f32(c00), s01 = vaddvq_f32(c01), s02 = vaddvq_f32(c02), s03 = vaddvq_f32(c03);
                float s10 = vaddvq_f32(c10), s11 = vaddvq_f32(c11), s12 = vaddvq_f32(c12), s13 = vaddvq_f32(c13);
                float s20 = vaddvq_f32(c20), s21 = vaddvq_f32(c21), s22 = vaddvq_f32(c22), s23 = vaddvq_f32(c23);
                float s30 = vaddvq_f32(c30), s31 = vaddvq_f32(c31), s32 = vaddvq_f32(c32), s33 = vaddvq_f32(c33);
                for (; k < K; k++) {
                    const float fw0 = w0[k], fw1 = w1[k], fw2 = w2[k], fw3 = w3[k];
                    s00 += x0[k] * fw0; s01 += x0[k] * fw1; s02 += x0[k] * fw2; s03 += x0[k] * fw3;
                    s10 += x1[k] * fw0; s11 += x1[k] * fw1; s12 += x1[k] * fw2; s13 += x1[k] * fw3;
                    s20 += x2[k] * fw0; s21 += x2[k] * fw1; s22 += x2[k] * fw2; s23 += x2[k] * fw3;
                    s30 += x3[k] * fw0; s31 += x3[k] * fw1; s32 += x3[k] * fw2; s33 += x3[k] * fw3;
                }
                float *y0 = Y + (size_t)(m + 0u) * N + n;
                float *y1 = Y + (size_t)(m + 1u) * N + n;
                float *y2 = Y + (size_t)(m + 2u) * N + n;
                float *y3 = Y + (size_t)(m + 3u) * N + n;
                y0[0] = s00 + b0; y0[1] = s01 + b1; y0[2] = s02 + b2; y0[3] = s03 + b3;
                y1[0] = s10 + b0; y1[1] = s11 + b1; y1[2] = s12 + b2; y1[3] = s13 + b3;
                y2[0] = s20 + b0; y2[1] = s21 + b1; y2[2] = s22 + b2; y2[3] = s23 + b3;
                y3[0] = s30 + b0; y3[1] = s31 + b1; y3[2] = s32 + b2; y3[3] = s33 + b3;
            }
#endif
            for (; m < m1; m++) {
                const float *xm = X + (size_t)m * K;
                float *ym = Y + (size_t)m * N + n;
                ym[0] = dot_f32_row(w0, xm, K) + b0;
                ym[1] = dot_f32_row(w1, xm, K) + b1;
                ym[2] = dot_f32_row(w2, xm, K) + b2;
                ym[3] = dot_f32_row(w3, xm, K) + b3;
            }
        }
        for (; n < n1; n++) {
            const float *wn = W + (size_t)n * K;
            const float bn = j->bias_opt ? j->bias_opt[n] : 0.0f;
            for (uint32_t m = m0; m < m1; m++) {
                Y[(size_t)m * N + n] = dot_f32_row(wn, X + (size_t)m * K, K) + bn;
            }
        }
    }
}

static void gemm_tpool_worker(void *arg, int tid, int nt) {
    const gemm_ctx_t *j = (const gemm_ctx_t *)arg;
    const uint32_t n0 = (uint32_t)(((uint64_t)j->N * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t n1 = (uint32_t)(((uint64_t)j->N * (uint64_t)(tid + 1)) / (uint64_t)nt);
    if (n0 >= n1) return;

    if (j->qtype == (uint32_t)Q4_AUD_QT_F32 &&
        (((uintptr_t)j->w_data) & (sizeof(float) - 1u)) == 0u) {
        gemm_f32_worker(j, n0, n1);
        return;
    }

    for (uint32_t n = n0; n < n1; n++) {
        const uint8_t *w_row = j->w_data + (size_t)n * j->rstride;
        const float b = j->bias_opt ? j->bias_opt[n] : 0.0f;
        for (uint32_t m = 0u; m < j->M; m++) {
            const float *xm = j->X + (size_t)m * j->K;
            j->Y[(size_t)m * j->N + n] = dot_generic_row(w_row, j->qtype, j->K, xm, NULL) + b;
        }
    }
}

void q4_aud_gemm(const uint8_t *w_data,
                 uint32_t qtype,
                 uint32_t M,
                 uint32_t N,
                 uint32_t K,
                 const float *bias_opt,
                 const float *X,
                 float *Y,
                 int n_threads) {
    if (!w_data || !X || !Y || M == 0u || N == 0u || K == 0u) return;
    if (M == 1u) {
        q4_aud_gemv(w_data, qtype, N, K, bias_opt, X, Y, n_threads);
        return;
    }
    if (qtype == (uint32_t)Q4_AUD_QT_Q8_0_G32) {
        q4_aud_gemm_q8_0(w_data, M, N, K, bias_opt, X, Y, n_threads);
        return;
    }
    if (qtype == (uint32_t)Q4_AUD_QT_Q4_0_G32) {
        q4_aud_gemm_q4_0(w_data, M, N, K, bias_opt, X, Y, n_threads);
        return;
    }
    if (qtype == (uint32_t)Q4_AUD_QT_Q5_0_G32) {
        q4_aud_gemm_q5_0(w_data, M, N, K, bias_opt, X, Y, n_threads);
        return;
    }
    if (qtype == (uint32_t)Q4_AUD_QT_Q5_0_4X4) {
        q4_aud_gemm_q5_0_4x4(w_data, M, N, K, bias_opt, X, Y, n_threads);
        return;
    }
    const size_t rstride = row_byte_stride(qtype, K);
    int nt = (n_threads > 1) ? n_threads : 1;
    if (nt > Q4_AUD_TPOOL_MAX_THREADS) nt = Q4_AUD_TPOOL_MAX_THREADS;
    if (N < 32u) nt = 1;

    gemm_ctx_t ctx = { w_data, qtype, M, N, K, rstride, bias_opt, X, Y };
    aud_tpool_run(gemm_tpool_worker, &ctx, nt);
}

void q4_aud_gemm_multi(uint32_t n_proj,
                       const uint8_t *const *w_ptrs,
                       const uint32_t *qtypes,
                       const uint32_t *Ns,
                       const float *const *biases_opt,
                       float *const *Ys,
                       uint32_t M,
                       uint32_t K,
                       const float *X,
                       int n_threads) {
    if (n_proj == 0u || n_proj > 3u || !w_ptrs || !qtypes || !Ns || !Ys || !X || M == 0u || K == 0u) return;
    if (M == 1u) {
        if (n_proj == 3u) {
            q4_aud_gemv_multi3(w_ptrs[0], qtypes[0], Ns[0], biases_opt ? biases_opt[0] : NULL, Ys[0],
                               w_ptrs[1], qtypes[1], Ns[1], biases_opt ? biases_opt[1] : NULL, Ys[1],
                               w_ptrs[2], qtypes[2], Ns[2], biases_opt ? biases_opt[2] : NULL, Ys[2],
                               K, X, n_threads);
            return;
        }
        if (n_proj == 2u) {
            q4_aud_gemv_multi3(w_ptrs[0], qtypes[0], Ns[0], biases_opt ? biases_opt[0] : NULL, Ys[0],
                               w_ptrs[1], qtypes[1], Ns[1], biases_opt ? biases_opt[1] : NULL, Ys[1],
                               NULL, 0u, 0u, NULL, NULL,
                               K, X, n_threads);
            return;
        }
        q4_aud_gemv(w_ptrs[0], qtypes[0], Ns[0], K, biases_opt ? biases_opt[0] : NULL, X, Ys[0], n_threads);
        return;
    }

    bool all_q = true;
    for (uint32_t p = 0u; p < n_proj; p++) {
        if (!aud_is_quant_qtype(qtypes[p])) {
            all_q = false;
            break;
        }
    }
    if (all_q) {
        tiled_q_gemm_multi_run(n_proj, w_ptrs, qtypes, Ns, biases_opt, Ys, M, K, X, n_threads);
        return;
    }
    for (uint32_t p = 0u; p < n_proj; p++) {
        q4_aud_gemm(w_ptrs[p], qtypes[p], M, Ns[p], K, biases_opt ? biases_opt[p] : NULL, X, Ys[p], n_threads);
    }
}

int q4_aud_linear_tensor(const q4_audio_file_t *f,
                         const q4_audio_tensor_entry_t *w_te,
                         const q4_audio_tensor_entry_t *b_te_opt,
                         const float *X,
                         float *Y,
                         uint32_t M,
                         int n_threads) {
    if (!f || !w_te || !X || !Y || w_te->n_dims < 2u || M == 0u) return Q4_AUD_ERR_ARG;
    const uint8_t *w_data = q4_aud_tensor_data(f, w_te);
    if (!w_data) return Q4_AUD_ERR_FORMAT;
    const uint32_t N = w_te->dims[0];
    const uint32_t K = w_te->dims[1];
    float *bias_tmp = NULL;
    const float *bias_ptr = NULL;
    if (b_te_opt) {
        const uint8_t *braw = q4_aud_tensor_data(f, b_te_opt);
        if (b_te_opt->qtype == (uint32_t)Q4_AUD_QT_F32 && b_te_opt->dims[0] >= N &&
            braw && (((uintptr_t)braw) & (sizeof(float) - 1u)) == 0u) {
            bias_ptr = (const float *)braw;
        } else {
            bias_tmp = (float *)malloc((size_t)N * sizeof(float));
            if (!bias_tmp) return Q4_AUD_ERR_OOM;
            if (q4_aud_tensor_to_f32(f, b_te_opt, bias_tmp, N) != Q4_AUD_OK) {
                free(bias_tmp);
                return Q4_AUD_ERR_FORMAT;
            }
            bias_ptr = bias_tmp;
        }
    }
    q4_aud_gemm(w_data, w_te->qtype, M, N, K, bias_ptr, X, Y, n_threads);
    free(bias_tmp);
    return Q4_AUD_OK;
}

/* =========================================================================
 * 6. Vectorized Neural Math Primitives (RMSNorm, LayerNorm, GroupNorm,
 *    GELU, SiLU, Softmax, RoPE)
 * ========================================================================= */

void q4_aud_rmsnorm(const float *x, const float *gamma, float *y,
                    uint32_t n_rows, uint32_t dim, float eps) {
    if (!x || !y || n_rows == 0u || dim == 0u) return;
    for (uint32_t r = 0u; r < n_rows; r++) {
        const float *xr = x + (size_t)r * dim;
        float       *yr = y + (size_t)r * dim;
#if defined(__aarch64__)
        float32x4_t s0 = vdupq_n_f32(0.0f);
        float32x4_t s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f);
        float32x4_t s3 = vdupq_n_f32(0.0f);
        uint32_t d = 0u;
        for (; d + 16u <= dim; d += 16u) {
            float32x4_t v0 = vld1q_f32(xr + d +  0u);
            float32x4_t v1 = vld1q_f32(xr + d +  4u);
            float32x4_t v2 = vld1q_f32(xr + d +  8u);
            float32x4_t v3 = vld1q_f32(xr + d + 12u);
            s0 = vfmaq_f32(s0, v0, v0);
            s1 = vfmaq_f32(s1, v1, v1);
            s2 = vfmaq_f32(s2, v2, v2);
            s3 = vfmaq_f32(s3, v3, v3);
        }
        for (; d + 4u <= dim; d += 4u) {
            float32x4_t v0 = vld1q_f32(xr + d);
            s0 = vfmaq_f32(s0, v0, v0);
        }
        double ss = (double)vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; d < dim; d++) ss += (double)xr[d] * (double)xr[d];
        const float inv = (float)(1.0 / sqrt(ss / (double)dim + (double)eps));
        const float32x4_t inv_v = vdupq_n_f32(inv);
        d = 0u;
        if (gamma) {
            for (; d + 8u <= dim; d += 8u) {
                float32x4_t a0 = vmulq_f32(vld1q_f32(xr + d + 0u), inv_v);
                float32x4_t a1 = vmulq_f32(vld1q_f32(xr + d + 4u), inv_v);
                vst1q_f32(yr + d + 0u, vmulq_f32(a0, vld1q_f32(gamma + d + 0u)));
                vst1q_f32(yr + d + 4u, vmulq_f32(a1, vld1q_f32(gamma + d + 4u)));
            }
            for (; d < dim; d++) yr[d] = xr[d] * inv * gamma[d];
        } else {
            for (; d + 8u <= dim; d += 8u) {
                vst1q_f32(yr + d + 0u, vmulq_f32(vld1q_f32(xr + d + 0u), inv_v));
                vst1q_f32(yr + d + 4u, vmulq_f32(vld1q_f32(xr + d + 4u), inv_v));
            }
            for (; d < dim; d++) yr[d] = xr[d] * inv;
        }
#else
        double ss = 0.0;
        for (uint32_t d = 0u; d < dim; d++) ss += (double)xr[d] * (double)xr[d];
        const float inv = (float)(1.0 / sqrt(ss / (double)dim + (double)eps));
        for (uint32_t d = 0u; d < dim; d++) {
            yr[d] = xr[d] * inv * (gamma ? gamma[d] : 1.0f);
        }
#endif
    }
}

void q4_aud_layernorm(const float *x, const float *gamma, const float *beta,
                      float *y, uint32_t n_rows, uint32_t dim, float eps) {
    if (!x || !y || n_rows == 0u || dim == 0u) return;
    for (uint32_t r = 0u; r < n_rows; r++) {
        const float *xr = x + (size_t)r * dim;
        float       *yr = y + (size_t)r * dim;
#if defined(__aarch64__)
        float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
        uint32_t d = 0u;
        for (; d + 8u <= dim; d += 8u) {
            m0 = vaddq_f32(m0, vld1q_f32(xr + d + 0u));
            m1 = vaddq_f32(m1, vld1q_f32(xr + d + 4u));
        }
        double mean = (double)vaddvq_f32(vaddq_f32(m0, m1));
        for (; d < dim; d++) mean += (double)xr[d];
        mean /= (double)dim;
        const float mean_f = (float)mean;
        const float32x4_t mv = vdupq_n_f32(mean_f);
        float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
        d = 0u;
        for (; d + 8u <= dim; d += 8u) {
            float32x4_t d0 = vsubq_f32(vld1q_f32(xr + d + 0u), mv);
            float32x4_t d1 = vsubq_f32(vld1q_f32(xr + d + 4u), mv);
            v0 = vfmaq_f32(v0, d0, d0);
            v1 = vfmaq_f32(v1, d1, d1);
        }
        double var = (double)vaddvq_f32(vaddq_f32(v0, v1));
        for (; d < dim; d++) {
            double dv = (double)xr[d] - mean;
            var += dv * dv;
        }
        const float inv = (float)(1.0 / sqrt(var / (double)dim + (double)eps));
        const float32x4_t iv = vdupq_n_f32(inv);
        d = 0u;
        for (; d + 4u <= dim; d += 4u) {
            float32x4_t z = vmulq_f32(vsubq_f32(vld1q_f32(xr + d), mv), iv);
            if (gamma) z = vmulq_f32(z, vld1q_f32(gamma + d));
            if (beta)  z = vaddq_f32(z, vld1q_f32(beta + d));
            vst1q_f32(yr + d, z);
        }
        for (; d < dim; d++) {
            float v = (xr[d] - mean_f) * inv;
            if (gamma) v *= gamma[d];
            if (beta)  v += beta[d];
            yr[d] = v;
        }
#else
        double mean = 0.0;
        for (uint32_t d = 0u; d < dim; d++) mean += (double)xr[d];
        mean /= (double)dim;
        double var = 0.0;
        for (uint32_t d = 0u; d < dim; d++) {
            double dv = (double)xr[d] - mean;
            var += dv * dv;
        }
        const float inv = (float)(1.0 / sqrt(var / (double)dim + (double)eps));
        for (uint32_t d = 0u; d < dim; d++) {
            float v = (float)(((double)xr[d] - mean) * (double)inv);
            if (gamma) v *= gamma[d];
            if (beta)  v += beta[d];
            yr[d] = v;
        }
#endif
    }
}

typedef struct gn_par_ctx_s {
    const float *x;
    const float *gamma;
    const float *beta;
    float       *y;
    uint32_t     T;
    uint32_t     C;
    uint32_t     n_groups;
    uint32_t     cg;
    float        eps;
} gn_par_ctx_t;

static void groupnorm_worker(void *arg, int tid, int nt) {
    const gn_par_ctx_t *p = (const gn_par_ctx_t *)arg;
    const uint32_t g0 = (uint32_t)(((uint64_t)p->n_groups * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t g1 = (uint32_t)(((uint64_t)p->n_groups * (uint64_t)(tid + 1)) / (uint64_t)nt);
    const uint32_t T = p->T, C = p->C, cg = p->cg;
    const double inv_n = 1.0 / ((double)T * (double)cg);

    for (uint32_t g = g0; g < g1; g++) {
        const uint32_t c0 = g * cg;
        double mean = 0.0;
#if defined(__aarch64__)
        float32x4_t ms = vdupq_n_f32(0.0f);
        for (uint32_t t = 0u; t < T; t++) {
            const float *xt = p->x + (size_t)t * C + c0;
            uint32_t c = 0u;
            for (; c + 4u <= cg; c += 4u) ms = vaddq_f32(ms, vld1q_f32(xt + c));
            for (; c < cg; c++) mean += (double)xt[c];
        }
        mean = (mean + (double)vaddvq_f32(ms)) * inv_n;
        const float mean_f = (float)mean;
        const float32x4_t mv = vdupq_n_f32(mean_f);
        float32x4_t vs = vdupq_n_f32(0.0f);
        double var = 0.0;
        for (uint32_t t = 0u; t < T; t++) {
            const float *xt = p->x + (size_t)t * C + c0;
            uint32_t c = 0u;
            for (; c + 4u <= cg; c += 4u) {
                float32x4_t d = vsubq_f32(vld1q_f32(xt + c), mv);
                vs = vfmaq_f32(vs, d, d);
            }
            for (; c < cg; c++) {
                double d = (double)xt[c] - mean;
                var += d * d;
            }
        }
        var += (double)vaddvq_f32(vs);
        const float inv_std = (float)(1.0 / sqrt(var * inv_n + (double)p->eps));
        const float32x4_t iv = vdupq_n_f32(inv_std);
        for (uint32_t t = 0u; t < T; t++) {
            const float *xt = p->x + (size_t)t * C + c0;
            float       *yt = p->y + (size_t)t * C + c0;
            uint32_t c = 0u;
            for (; c + 4u <= cg; c += 4u) {
                float32x4_t z = vmulq_f32(vsubq_f32(vld1q_f32(xt + c), mv), iv);
                if (p->gamma) z = vmulq_f32(z, vld1q_f32(p->gamma + c0 + c));
                if (p->beta)  z = vaddq_f32(z, vld1q_f32(p->beta  + c0 + c));
                vst1q_f32(yt + c, z);
            }
            for (; c < cg; c++) {
                float v = (xt[c] - mean_f) * inv_std;
                if (p->gamma) v *= p->gamma[c0 + c];
                if (p->beta)  v += p->beta[c0 + c];
                yt[c] = v;
            }
        }
#else
        for (uint32_t t = 0u; t < T; t++) {
            const float *xt = p->x + (size_t)t * C + c0;
            for (uint32_t c = 0u; c < cg; c++) mean += (double)xt[c];
        }
        mean *= inv_n;
        double var = 0.0;
        for (uint32_t t = 0u; t < T; t++) {
            const float *xt = p->x + (size_t)t * C + c0;
            for (uint32_t c = 0u; c < cg; c++) {
                const double d = (double)xt[c] - mean;
                var += d * d;
            }
        }
        const double inv_std = 1.0 / sqrt(var * inv_n + (double)p->eps);
        for (uint32_t t = 0u; t < T; t++) {
            const float *xt = p->x + (size_t)t * C + c0;
            float       *yt = p->y + (size_t)t * C + c0;
            for (uint32_t c = 0u; c < cg; c++) {
                double v = ((double)xt[c] - mean) * inv_std;
                if (p->gamma) v *= (double)p->gamma[c0 + c];
                if (p->beta)  v += (double)p->beta[c0 + c];
                yt[c] = (float)v;
            }
        }
#endif
    }
}

void q4_aud_groupnorm(const float *x, const float *gamma, const float *beta,
                      float *y, uint32_t T, uint32_t C, uint32_t n_groups, float eps) {
    if (!x || !y || T == 0u || C == 0u || n_groups == 0u || (C % n_groups) != 0u) return;
    gn_par_ctx_t ctx = { x, gamma, beta, y, T, C, n_groups, C / n_groups, eps };
    const int nt = (n_groups >= 8u && (size_t)T * C >= 16384u) ? 4 : 1;
    aud_tpool_run(groupnorm_worker, &ctx, nt);
}

void q4_aud_gelu_inplace(float *x, size_t n) {
    if (!x) return;
    const float k_s = 0.7978845608f; /* sqrt(2 / pi) */
    for (size_t i = 0u; i < n; i++) {
        const float v = x[i];
        const float t = tanhf(k_s * (v + 0.044715f * v * v * v));
        x[i] = 0.5f * v * (1.0f + t);
    }
}

typedef struct silu_par_ctx_s {
    float *x;
    size_t n;
} silu_par_ctx_t;

static void silu_range(float *x, size_t i0, size_t i1) {
    size_t i = i0;
#if defined(__aarch64__)
    for (; i + 4u <= i1; i += 4u) {
        vst1q_f32(x + i, aud_silu_neon_4(vld1q_f32(x + i)));
    }
#endif
    for (; i < i1; i++) {
        const float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

static void silu_worker(void *arg, int tid, int nt) {
    const silu_par_ctx_t *p = (const silu_par_ctx_t *)arg;
    const size_t i0 = (p->n * (size_t)tid) / (size_t)nt;
    const size_t i1 = (p->n * (size_t)(tid + 1)) / (size_t)nt;
    if (i0 < i1) silu_range(p->x, i0, i1);
}

void q4_aud_silu_inplace(float *x, size_t n) {
    if (!x || n == 0u) return;
    if (n >= 32768u) {
        silu_par_ctx_t ctx = { x, n };
        aud_tpool_run(silu_worker, &ctx, 4);
        return;
    }
    silu_range(x, 0u, n);
}

void q4_aud_softmax_inplace(float *x, uint32_t n) {
    if (!x || n == 0u) return;

    /* L1-resident single-exp tiled online softmax (llama.cpp#26468) for large vocabs
     * (e.g. 16K Cohere / 65K Audar speech_head): eliminates 1 full 256 KiB memory sweep! */
    if (n > 2048u && n <= 262144u) {
        enum { TILE_N = 1024u, MAX_TILES = 256u };
        float  tile_m[MAX_TILES];
        double tile_s[MAX_TILES];
        const uint32_t n_tiles = (n + TILE_N - 1u) / TILE_N;
        float global_mx = -INFINITY;
        bool  has_finite = false;

        for (uint32_t t = 0u; t < n_tiles; t++) {
            const uint32_t off = t * TILE_N;
            const uint32_t len = (off + TILE_N <= n) ? TILE_N : (n - off);
            float *xt = x + off;

#if defined(__aarch64__)
            float32x4_t mxv = vdupq_n_f32(xt[0]);
            uint32_t i = 0u;
            for (; i + 4u <= len; i += 4u) {
                mxv = vmaxq_f32(mxv, vld1q_f32(xt + i));
            }
            float mx = vmaxvq_f32(mxv);
            for (; i < len; i++) if (xt[i] > mx) mx = xt[i];
#else
            float mx = xt[0];
            for (uint32_t i = 1u; i < len; i++) if (xt[i] > mx) mx = xt[i];
#endif
            if (!isfinite(mx)) {
                memset(xt, 0, (size_t)len * sizeof(float));
                tile_m[t] = -INFINITY;
                tile_s[t] = 0.0;
                continue;
            }
            if (!has_finite || mx > global_mx) {
                global_mx = mx;
                has_finite = true;
            }
            tile_m[t] = mx;

#if defined(__aarch64__)
            const float32x4_t mvv = vdupq_n_f32(mx);
            float32x4_t sv = vdupq_n_f32(0.0f);
            i = 0u;
            for (; i + 4u <= len; i += 4u) {
                float32x4_t ev = aud_expf_neon_4(vsubq_f32(vld1q_f32(xt + i), mvv));
                vst1q_f32(xt + i, ev);
                sv = vaddq_f32(sv, ev);
            }
            double s = (double)vaddvq_f32(sv);
            for (; i < len; i++) {
                float e = expf(xt[i] - mx);
                xt[i] = e;
                s += (double)e;
            }
#else
            double s = 0.0;
            for (uint32_t i = 0u; i < len; i++) {
                float e = expf(xt[i] - mx);
                xt[i] = e;
                s += (double)e;
            }
#endif
            tile_s[t] = s;
        }

        if (!has_finite) return;

        double total_s = 0.0;
        double tile_corr[MAX_TILES];
        for (uint32_t t = 0u; t < n_tiles; t++) {
            if (tile_s[t] == 0.0 || !isfinite(tile_m[t])) {
                tile_corr[t] = 0.0;
            } else {
                const double c = exp((double)tile_m[t] - (double)global_mx);
                tile_corr[t] = c;
                total_s += tile_s[t] * c;
            }
        }
        const double inv_total = (total_s > 1e-30) ? (1.0 / total_s) : 0.0;

        for (uint32_t t = 0u; t < n_tiles; t++) {
            const uint32_t off = t * TILE_N;
            const uint32_t len = (off + TILE_N <= n) ? TILE_N : (n - off);
            float *xt = x + off;
            const float mul_t = (float)(tile_corr[t] * inv_total);
            uint32_t i = 0u;
#if defined(__aarch64__)
            const float32x4_t iv = vdupq_n_f32(mul_t);
            for (; i + 4u <= len; i += 4u) {
                vst1q_f32(xt + i, vmulq_f32(vld1q_f32(xt + i), iv));
            }
#endif
            for (; i < len; i++) xt[i] *= mul_t;
        }
        return;
    }

#if defined(__aarch64__)
    float32x4_t mxv = vdupq_n_f32(x[0]);
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        mxv = vmaxq_f32(mxv, vld1q_f32(x + i));
    }
    float mx = vmaxvq_f32(mxv);
    for (; i < n; i++) if (x[i] > mx) mx = x[i];

    const float32x4_t mvv = vdupq_n_f32(mx);
    float32x4_t sv = vdupq_n_f32(0.0f);
    double s = 0.0;
    i = 0u;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t ev = aud_expf_neon_4(vsubq_f32(vld1q_f32(x + i), mvv));
        vst1q_f32(x + i, ev);
        sv = vaddq_f32(sv, ev);
    }
    s = (double)vaddvq_f32(sv);
    for (; i < n; i++) {
        float e = expf(x[i] - mx);
        x[i] = e;
        s += (double)e;
    }
    const float inv = (s > 1e-30) ? (float)(1.0 / s) : 0.0f;
    const float32x4_t iv = vdupq_n_f32(inv);
    i = 0u;
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), iv));
    }
    for (; i < n; i++) x[i] *= inv;
#else
    float mx = x[0];
    for (uint32_t i = 1u; i < n; i++) if (x[i] > mx) mx = x[i];
    double s = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        float e = expf(x[i] - mx);
        x[i] = e;
        s += (double)e;
    }
    const float inv = (s > 1e-30) ? (float)(1.0 / s) : 0.0f;
    for (uint32_t i = 0u; i < n; i++) x[i] *= inv;
#endif
}

void q4_aud_apply_rope_neox(float *x, uint32_t n_tok, uint32_t pos_offset,
                            uint32_t n_heads, uint32_t head_dim, float theta) {
    if (!x || n_tok == 0u || n_heads == 0u || (head_dim & 1u) != 0u) return;
    const uint32_t half = head_dim / 2u;
    float inv_buf[128];
    float cos_buf[128];
    float sin_buf[128];
    const bool use_buf = (half <= 128u);
    if (use_buf) {
        /* 1 pow() call instead of half powf() calls (0-ULP FP64 geometric recurrence!) */
        const double step = pow((double)theta, -2.0 / (double)head_dim);
        double cur = 1.0;
        for (uint32_t j = 0u; j < half; j++) {
            inv_buf[j] = (float)cur;
            cur *= step;
        }
    }
    for (uint32_t t = 0u; t < n_tok; t++) {
        const float pos = (float)(pos_offset + t);
        if (use_buf) {
            for (uint32_t j = 0u; j < half; j++) {
                const float ang = pos * inv_buf[j];
                cos_buf[j] = cosf(ang);
                sin_buf[j] = sinf(ang);
            }
            for (uint32_t h = 0u; h < n_heads; h++) {
                float *vh = x + ((size_t)t * n_heads + h) * head_dim;
                uint32_t j = 0u;
#if defined(__aarch64__)
                for (; j + 4u <= half; j += 4u) {
                    const float32x4_t x0 = vld1q_f32(vh + j);
                    const float32x4_t x1 = vld1q_f32(vh + j + half);
                    const float32x4_t cv = vld1q_f32(cos_buf + j);
                    const float32x4_t sv = vld1q_f32(sin_buf + j);
                    vst1q_f32(vh + j,        vfmsq_f32(vmulq_f32(x0, cv), x1, sv));
                    vst1q_f32(vh + j + half, vfmaq_f32(vmulq_f32(x1, cv), x0, sv));
                }
#endif
                for (; j < half; j++) {
                    const float x0 = vh[j];
                    const float x1 = vh[j + half];
                    vh[j]        = x0 * cos_buf[j] - x1 * sin_buf[j];
                    vh[j + half] = x1 * cos_buf[j] + x0 * sin_buf[j];
                }
            }
        } else {
            for (uint32_t j = 0u; j < half; j++) {
                const float inv_freq = powf(theta, -((float)(2u * j) / (float)head_dim));
                const float ang = pos * inv_freq;
                const float c = cosf(ang);
                const float s = sinf(ang);
                for (uint32_t h = 0u; h < n_heads; h++) {
                    float *vh = x + ((size_t)t * n_heads + h) * head_dim;
                    const float x0 = vh[j];
                    const float x1 = vh[j + half];
                    vh[j]        = x0 * c - x1 * s;
                    vh[j + half] = x1 * c + x0 * s;
                }
            }
        }
    }
}

void q4_aud_apply_rope_interleaved(float *x, uint32_t n_tok, uint32_t pos_offset,
                                   uint32_t n_heads, uint32_t head_dim, float theta) {
    if (!x || n_tok == 0u || n_heads == 0u || (head_dim & 1u) != 0u) return;
    const uint32_t half = head_dim / 2u;
    float inv_buf[128];
    const bool use_buf = (half <= 128u);
    if (use_buf) {
        const double step = pow((double)theta, -2.0 / (double)head_dim);
        double cur = 1.0;
        for (uint32_t j = 0u; j < half; j++) {
            inv_buf[j] = (float)cur;
            cur *= step;
        }
    }
    for (uint32_t t = 0u; t < n_tok; t++) {
        const float pos = (float)(pos_offset + t);
        for (uint32_t j = 0u; j < half; j++) {
            const float inv_freq = use_buf ? inv_buf[j] : powf(theta, -((float)(2u * j) / (float)head_dim));
            const float ang = pos * inv_freq;
            const float c = cosf(ang);
            const float s = sinf(ang);
            for (uint32_t h = 0u; h < n_heads; h++) {
                float *vh = x + ((size_t)t * n_heads + h) * head_dim;
                const float x0 = vh[2u * j];
                const float x1 = vh[2u * j + 1u];
                vh[2u * j]      = x0 * c - x1 * s;
                vh[2u * j + 1u] = x1 * c + x0 * s;
            }
        }
    }
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
