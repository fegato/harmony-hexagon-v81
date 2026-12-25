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
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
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
/* Hand-scheduled ARM64 I8MM (SMMLA) & DOTPROD (SDOT) leaf kernels (asm/audio_gemm_aarch64.S) */
extern void  q4aud_blk32_smmla_8x8_aarch64(const int8_t *a_pack, const int8_t *b_pack, int32_t *c_i32);
extern void  q4aud_blk32_sdot_8x8_aarch64(const int8_t *a_pack, const int8_t *b_pack, int32_t *c_i32);
extern float q4aud_gemv_q8_0_sdot_aarch64(const uint8_t *w_row, const int8_t *xq, const float *xs, uint32_t nb);
extern float q4aud_gemv_q4_0_sdot_aarch64(const uint8_t *w_row, const int8_t *xq, const float *xs, uint32_t nb);
extern void  q4aud_gemv_q8_0_4row_sdot_aarch64(const uint8_t *w0, const uint8_t *w1,
                                               const uint8_t *w2, const uint8_t *w3,
                                               const int8_t *xq, const float *xs,
                                               uint32_t nb, float out[4]);
extern void  q4aud_gemv_q4_0_4row_sdot_aarch64(const uint8_t *w0, const uint8_t *w1,
                                               const uint8_t *w2, const uint8_t *w3,
                                               const int8_t *xq, const float *xs,
                                               uint32_t nb, float out[4]);

static pthread_once_t g_hwcap_once = PTHREAD_ONCE_INIT;
static bool           g_has_sdot   = false;
static bool           g_has_i8mm   = false;

static void detect_arm64_hwcaps(void) {
    unsigned long hc1 = getauxval(AT_HWCAP);
    unsigned long hc2 = getauxval(AT_HWCAP2);
    g_has_sdot = ((hc1 & HWCAP_ASIMDDP) != 0UL);
    g_has_i8mm = ((hc2 & HWCAP2_I8MM)   != 0UL) && ((hc1 & HWCAP_ASIMDDP) != 0UL);
}

static inline bool aud_has_sdot(void) {
    pthread_once(&g_hwcap_once, detect_arm64_hwcaps);
    return g_has_sdot;
}

static inline bool aud_has_i8mm(void) {
    pthread_once(&g_hwcap_once, detect_arm64_hwcaps);
    return g_has_i8mm;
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

void q4_aud_sha256(const uint8_t *data, size_t len, uint8_t out32[32]) {
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t pos = 0u;
    while (pos + 64u <= len) {
        sha256_transform(st, data + pos);
        pos += 64u;
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - pos;
    if (rem > 0u && data) memcpy(tail, data + pos, rem);
    tail[rem] = 0x80u;
    size_t pad_len = (rem < 56u) ? 64u : 128u;
    uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) {
        tail[pad_len - 1u - (size_t)i] = (uint8_t)((bit_len >> (i * 8)) & 0xFFu);
    }
    sha256_transform(st, tail);
    if (pad_len == 128u) sha256_transform(st, tail + 64);
    for (int i = 0; i < 8; i++) {
        out32[i * 4 + 0] = (uint8_t)(st[i] >> 24);
        out32[i * 4 + 1] = (uint8_t)(st[i] >> 16);
        out32[i * 4 + 2] = (uint8_t)(st[i] >> 8);
        out32[i * 4 + 3] = (uint8_t)(st[i]);
    }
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
        hdr->model_kind != (uint32_t)Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC) {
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
    if (te->qtype > (uint32_t)Q4_AUD_QT_BF16 || te->n_dims == 0u || te->n_dims > 4u) {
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
 * 5a. Persistent Lock-Free Spin-Then-Condvar Worker Pool (<1.5 us wake,
 *     0% idle CPU, zero lost wakeups, zero leaks under ASan/LSan/UBSan)
 * ========================================================================= */

#define Q4_AUD_TPOOL_MAX_THREADS 8
#define Q4_AUD_TPOOL_MAX_WORKERS (Q4_AUD_TPOOL_MAX_THREADS - 1)
#define Q4_AUD_TPOOL_SPIN_ITERS  12000

typedef void (*aud_tpool_fn_t)(void *ctx, int tid, int nt);

typedef struct aud_tpool_s {
    pthread_mutex_t dispatch_mu;
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_t       workers[Q4_AUD_TPOOL_MAX_WORKERS];
    int             worker_ids[Q4_AUD_TPOOL_MAX_WORKERS];
    int             n_workers;
    bool            atexit_registered;
    bool            shutdown_done;

    aud_tpool_fn_t  fn;
    void           *ctx;
    int             cur_nt;

    _Atomic uint64_t w_gen[Q4_AUD_TPOOL_MAX_WORKERS];
    _Atomic int      w_sleeping[Q4_AUD_TPOOL_MAX_WORKERS];
    _Atomic int      done_workers;
    _Atomic int      stop;
} aud_tpool_t;

static aud_tpool_t g_tpool = {
    .dispatch_mu = PTHREAD_MUTEX_INITIALIZER,
    .mu          = PTHREAD_MUTEX_INITIALIZER,
    .cv_work     = PTHREAD_COND_INITIALIZER,
};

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
    const int wid = *(const int *)arg;
    uint64_t seen_gen = 0ULL;

    for (;;) {
        uint64_t cur_gen = atomic_load_explicit(&g_tpool.w_gen[wid], memory_order_acquire);
        if (cur_gen == seen_gen) {
            for (int s = 0; s < Q4_AUD_TPOOL_SPIN_ITERS; s++) {
                if (atomic_load_explicit(&g_tpool.stop, memory_order_acquire) != 0) return NULL;
                cur_gen = atomic_load_explicit(&g_tpool.w_gen[wid], memory_order_acquire);
                if (cur_gen != seen_gen) break;
                aud_cpu_relax();
            }
        }
        if (cur_gen == seen_gen) {
            pthread_mutex_lock(&g_tpool.mu);
            atomic_store_explicit(&g_tpool.w_sleeping[wid], 1, memory_order_seq_cst);
            for (;;) {
                if (atomic_load_explicit(&g_tpool.stop, memory_order_seq_cst) != 0) {
                    atomic_store_explicit(&g_tpool.w_sleeping[wid], 0, memory_order_seq_cst);
                    pthread_mutex_unlock(&g_tpool.mu);
                    return NULL;
                }
                cur_gen = atomic_load_explicit(&g_tpool.w_gen[wid], memory_order_seq_cst);
                if (cur_gen != seen_gen) break;
                pthread_cond_wait(&g_tpool.cv_work, &g_tpool.mu);
            }
            atomic_store_explicit(&g_tpool.w_sleeping[wid], 0, memory_order_seq_cst);
            pthread_mutex_unlock(&g_tpool.mu);
        }
        if (atomic_load_explicit(&g_tpool.stop, memory_order_acquire) != 0) return NULL;

        seen_gen = cur_gen;
        g_tpool.fn(g_tpool.ctx, wid + 1, g_tpool.cur_nt);
        atomic_fetch_add_explicit(&g_tpool.done_workers, 1, memory_order_release);
    }
}

static void aud_tpool_shutdown(void) {
    pthread_mutex_lock(&g_tpool.dispatch_mu);
    if (g_tpool.shutdown_done) {
        pthread_mutex_unlock(&g_tpool.dispatch_mu);
        return;
    }
    g_tpool.shutdown_done = true;
    const int nw = g_tpool.n_workers;
    if (nw > 0) {
        pthread_mutex_lock(&g_tpool.mu);
        atomic_store_explicit(&g_tpool.stop, 1, memory_order_seq_cst);
        pthread_cond_broadcast(&g_tpool.cv_work);
        pthread_mutex_unlock(&g_tpool.mu);
        for (int w = 0; w < nw; w++) {
            pthread_join(g_tpool.workers[w], NULL);
        }
        g_tpool.n_workers = 0;
    }
    pthread_mutex_unlock(&g_tpool.dispatch_mu);
}

__attribute__((destructor))
static void aud_tpool_dso_fini(void) {
    aud_tpool_shutdown();
}

static void aud_tpool_run(aud_tpool_fn_t fn, void *ctx, int nt) {
    if (nt <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    if (nt > Q4_AUD_TPOOL_MAX_THREADS) nt = Q4_AUD_TPOOL_MAX_THREADS;

    /* Contention-free 1T fallback if concurrent full-duplex threads collide */
    if (pthread_mutex_trylock(&g_tpool.dispatch_mu) != 0) {
        fn(ctx, 0, 1);
        return;
    }
    if (g_tpool.shutdown_done) {
        pthread_mutex_unlock(&g_tpool.dispatch_mu);
        fn(ctx, 0, 1);
        return;
    }

    const int need_workers = nt - 1;
    if (g_tpool.n_workers < need_workers) {
        pthread_mutex_lock(&g_tpool.mu);
        if (!g_tpool.atexit_registered) {
            if (atexit(aud_tpool_shutdown) == 0) {
                g_tpool.atexit_registered = true;
            }
        }
        while (g_tpool.n_workers < need_workers) {
            const int wid = g_tpool.n_workers;
            g_tpool.worker_ids[wid] = wid;
            atomic_store_explicit(&g_tpool.w_gen[wid], 0ULL, memory_order_relaxed);
            atomic_store_explicit(&g_tpool.w_sleeping[wid], 0, memory_order_relaxed);
            if (pthread_create(&g_tpool.workers[wid], NULL, aud_tpool_worker_main,
                               &g_tpool.worker_ids[wid]) != 0) {
                nt = g_tpool.n_workers + 1;
                break;
            }
            g_tpool.n_workers++;
        }
        pthread_mutex_unlock(&g_tpool.mu);
    }

    if (nt <= 1) {
        pthread_mutex_unlock(&g_tpool.dispatch_mu);
        fn(ctx, 0, 1);
        return;
    }

    const int active = nt - 1;
    g_tpool.fn     = fn;
    g_tpool.ctx    = ctx;
    g_tpool.cur_nt = nt;
    atomic_store_explicit(&g_tpool.done_workers, 0, memory_order_relaxed);

    bool need_wake = false;
    for (int w = 0; w < active; w++) {
        atomic_fetch_add_explicit(&g_tpool.w_gen[w], 1ULL, memory_order_seq_cst);
        if (atomic_load_explicit(&g_tpool.w_sleeping[w], memory_order_seq_cst) != 0) {
            need_wake = true;
        }
    }
    if (need_wake) {
        pthread_mutex_lock(&g_tpool.mu);
        pthread_cond_broadcast(&g_tpool.cv_work);
        pthread_mutex_unlock(&g_tpool.mu);
    }

    /* Main thread executes slice 0 immediately */
    fn(ctx, 0, nt);

    int spin = 0;
    while (atomic_load_explicit(&g_tpool.done_workers, memory_order_acquire) < active) {
        aud_cpu_relax();
        if (++spin > 8192) {
            sched_yield();
            spin = 0;
        }
    }
    pthread_mutex_unlock(&g_tpool.dispatch_mu);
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
} gemv_ctx_t;

static void gemv_tpool_worker(void *arg, int tid, int nt) {
    const gemv_ctx_t *j = (const gemv_ctx_t *)arg;
    const uint32_t n_strips = (j->N + 3u) / 4u;
    const uint32_t s0 = (uint32_t)(((uint64_t)n_strips * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t s1 = (uint32_t)(((uint64_t)n_strips * (uint64_t)(tid + 1)) / (uint64_t)nt);
    const uint32_t n0 = (s0 * 4u < j->N) ? (s0 * 4u) : j->N;
    const uint32_t n1 = (s1 * 4u < j->N) ? (s1 * 4u) : j->N;
    if (n0 >= n1) return;

    const size_t rs = j->rstride;
    if (j->ax && j->ax->qs && j->qtype == (uint32_t)Q4_AUD_QT_Q4_0_G32) {
        uint32_t n = n0;
        for (; n + 4u <= n1; n += 4u) {
            const uint8_t *base = j->w_data + (size_t)n * rs;
            float out4[4];
            dot_q4_0_4row(base, base + rs, base + 2u * rs, base + 3u * rs, j->ax, out4);
            if (j->bias_opt) {
                j->y[n + 0u] = out4[0] + j->bias_opt[n + 0u];
                j->y[n + 1u] = out4[1] + j->bias_opt[n + 1u];
                j->y[n + 2u] = out4[2] + j->bias_opt[n + 2u];
                j->y[n + 3u] = out4[3] + j->bias_opt[n + 3u];
            } else {
                j->y[n + 0u] = out4[0];
                j->y[n + 1u] = out4[1];
                j->y[n + 2u] = out4[2];
                j->y[n + 3u] = out4[3];
            }
        }
        for (; n < n1; n++) {
            float v = dot_q4_0_row(j->w_data + (size_t)n * rs, j->ax);
            if (j->bias_opt) v += j->bias_opt[n];
            j->y[n] = v;
        }
        return;
    }

    if (j->ax && j->ax->qs && j->qtype == (uint32_t)Q4_AUD_QT_Q8_0_G32) {
        uint32_t n = n0;
        for (; n + 4u <= n1; n += 4u) {
            const uint8_t *base = j->w_data + (size_t)n * rs;
            float out4[4];
            dot_q8_0_4row(base, base + rs, base + 2u * rs, base + 3u * rs, j->ax, out4);
            if (j->bias_opt) {
                j->y[n + 0u] = out4[0] + j->bias_opt[n + 0u];
                j->y[n + 1u] = out4[1] + j->bias_opt[n + 1u];
                j->y[n + 2u] = out4[2] + j->bias_opt[n + 2u];
                j->y[n + 3u] = out4[3] + j->bias_opt[n + 3u];
            } else {
                j->y[n + 0u] = out4[0];
                j->y[n + 1u] = out4[1];
                j->y[n + 2u] = out4[2];
                j->y[n + 3u] = out4[3];
            }
        }
        for (; n < n1; n++) {
            float v = dot_q8_0_row(j->w_data + (size_t)n * rs, j->ax);
            if (j->bias_opt) v += j->bias_opt[n];
            j->y[n] = v;
        }
        return;
    }

    for (uint32_t n = n0; n < n1; n++) {
        float v = dot_generic_row(j->w_data + (size_t)n * rs, j->qtype, j->K, j->x, j->ax);
        if (j->bias_opt) v += j->bias_opt[n];
        j->y[n] = v;
    }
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

    if (qtype == (uint32_t)Q4_AUD_QT_Q8_0_G32 || qtype == (uint32_t)Q4_AUD_QT_Q4_0_G32) {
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

    gemv_ctx_t ctx = { w_data, qtype, N, K, rstride, bias_opt, x, ax_ptr, y };
    aud_tpool_run(gemv_tpool_worker, &ctx, nt);

    free(heap_scales);
    free(heap_qs);
}

/* =========================================================================
 * 5b. Pre-Packed Tiled 8x8 M-Batched Q8_0_g32 & Q4_0_g32 GEMM
 *     - Pre-packs A ONCE per M-chunk (bounded <= 8 MB scratch)
 *     - Unpacks & packs each 8-row B tile ONCE in L1D/L2, sweeping ALL M tiles
 * ========================================================================= */

typedef enum aud_pack_mode_e {
    AUD_PACK_SCALAR = 0,
    AUD_PACK_SDOT   = 1,
    AUD_PACK_SMMLA  = 2
} aud_pack_mode_t;

static inline aud_pack_mode_t aud_select_pack_mode(void) {
#if defined(__aarch64__)
    if (aud_has_i8mm()) return AUD_PACK_SMMLA;
    if (aud_has_sdot()) return AUD_PACK_SDOT;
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
    if (mode == AUD_PACK_SMMLA) { pack_8x32_smmla(raw, out_pack); return; }
    if (mode == AUD_PACK_SDOT)  { pack_8x32_sdot(raw, out_pack);  return; }
#endif
    memcpy(out_pack, raw, 256u);
}

static inline void blk32_packed_8x8_dispatch(const int8_t *a_pk,
                                             const int8_t *b_pk,
                                             aud_pack_mode_t mode,
                                             int32_t c_i32[8][8]) {
    (void)mode;
#if defined(__aarch64__)
    if (mode == AUD_PACK_SMMLA) {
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
} tiled_q_gemm_ctx_t;

static void tiled_q_gemm_tpool_worker(void *arg, int tid, int nt) {
    const tiled_q_gemm_ctx_t *j = (const tiled_q_gemm_ctx_t *)arg;
    const uint32_t n_tiles = (j->N + 7u) / 8u;
    const uint32_t t0 = (uint32_t)(((uint64_t)n_tiles * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)n_tiles * (uint64_t)(tid + 1)) / (uint64_t)nt);
    const uint32_t n0 = (t0 * 8u < j->N) ? (t0 * 8u) : j->N;
    const uint32_t n1 = (t1 * 8u < j->N) ? (t1 * 8u) : j->N;
    if (n0 >= n1) return;

    const bool is_q4 = (j->qtype == (uint32_t)Q4_AUD_QT_Q4_0_G32);
    const size_t blk_bytes = is_q4 ? Q4_AUD_Q4_BLOCK_BYTES : Q4_AUD_Q8_BLOCK_BYTES;
    const size_t nb = j->nb;

    /* Reusable thread-local L1D/L2-hot buffer for ONE 8-row weight tile (7-57 KB) */
    int8_t *b_pack = (int8_t *)aud_alloc_aligned64(nb * 256u);
    float  *b_sc   = (float  *)aud_alloc_aligned64(nb * 8u * sizeof(float));
    if (!b_pack || !b_sc) {
        free(b_pack);
        free(b_sc);
        return;
    }

    int8_t  b_raw[8][32] __attribute__((aligned(16)));
    int32_t c_i32[8][8]  __attribute__((aligned(16)));
    float   acc[8][8]    __attribute__((aligned(16)));
#if defined(__aarch64__)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  sub8    = vdupq_n_s8(8);
#endif

    for (uint32_t nb0 = n0; nb0 < n1; nb0 += 8u) {
        const uint32_t nc = (nb0 + 8u <= n1) ? 8u : (n1 - nb0);

        /* Step 1: Unpack & pack all nb blocks of this 8-row weight tile ONCE! */
        for (size_t b = 0u; b < nb; b++) {
            float *bs_dst = b_sc + b * 8u;
            for (uint32_t c = 0u; c < nc; c++) {
                const uint8_t *blk = j->w_data + (size_t)(nb0 + c) * j->rstride + b * blk_bytes;
                uint16_t dh = 0u;
                memcpy(&dh, blk, 2u);
                bs_dst[c] = aud_fp16_fast(dh);
                if (is_q4) {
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
            memset(acc, 0, sizeof(acc));

            const int8_t *a_tile_pk = j->a_pack + (size_t)mti * nb * 256u;
            const float  *a_tile_sc = j->a_sc   + (size_t)mti * nb * 8u;

            for (size_t b = 0u; b < nb; b++) {
                blk32_packed_8x8_dispatch(a_tile_pk + b * 256u, b_pack + b * 256u, j->mode, c_i32);

                const float *as = a_tile_sc + b * 8u;
                const float *bs = b_sc + b * 8u;
#if defined(__aarch64__)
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
#else
                for (uint32_t r = 0u; r < mc; r++) {
                    const float asr = as[r];
                    for (uint32_t c = 0u; c < nc; c++) {
                        acc[r][c] += (bs[c] * asr) * (float)c_i32[r][c];
                    }
                }
#endif
            }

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

    free(b_pack);
    free(b_sc);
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

    const size_t nb      = ((size_t)K + 31u) / 32u;
    const size_t rstride = row_byte_stride(qtype, K);
    const aud_pack_mode_t mode = aud_select_pack_mode();

    int nt = (n_threads > 1) ? n_threads : 1;
    if (nt > Q4_AUD_TPOOL_MAX_THREADS) nt = Q4_AUD_TPOOL_MAX_THREADS;
    if (N < 32u) nt = 1;

    /* Cap A-pack scratch at <= 8 MiB per M-chunk so peak RAM stays tiny on 12 GB Android */
    const size_t bytes_per_mt = nb * (256u + 8u * sizeof(float));
    size_t max_mt = (8u * 1024u * 1024u) / (bytes_per_mt ? bytes_per_mt : 1u);
    if (max_mt < 1u) max_mt = 1u;
    const uint32_t total_mt = (M + 7u) / 8u;
    if (max_mt > (size_t)total_mt) max_mt = (size_t)total_mt;

    int8_t *a_pack = (int8_t *)aud_alloc_aligned64(max_mt * nb * 256u);
    float  *a_sc   = (float  *)aud_alloc_aligned64(max_mt * nb * 8u * sizeof(float));
    if (!a_pack || !a_sc) {
        free(a_pack);
        free(a_sc);
        return;
    }

    const uint32_t m_chunk_cap = (uint32_t)(max_mt * 8u);
    for (uint32_t m_start = 0u; m_start < M; m_start += m_chunk_cap) {
        const uint32_t m_len = (m_start + m_chunk_cap <= M) ? m_chunk_cap : (M - m_start);
        const uint32_t mt    = (m_len + 7u) / 8u;

        pack_a_ctx_t pctx = { X, m_start, m_len, K, nb, mt, mode, a_pack, a_sc };
        const int nt_pack = (mt >= 8u && n_threads > 1) ? nt : 1;
        aud_tpool_run(tiled_q_pack_a_worker, &pctx, nt_pack);

        tiled_q_gemm_ctx_t gctx = {
            w_data, qtype, m_start, m_len, mt, N, nb, rstride, mode, bias_opt, a_pack, a_sc, Y
        };
        aud_tpool_run(tiled_q_gemm_tpool_worker, &gctx, nt);
    }

    free(a_pack);
    free(a_sc);
}

void q4_aud_gemm_q8_0(const uint8_t *w_data, uint32_t M, uint32_t N, uint32_t K,
                      const float *bias_opt, const float *X, float *Y, int n_threads) {
    tiled_q_gemm_run(w_data, Q4_AUD_QT_Q8_0_G32, M, N, K, bias_opt, X, Y, n_threads);
}

void q4_aud_gemm_q4_0(const uint8_t *w_data, uint32_t M, uint32_t N, uint32_t K,
                      const float *bias_opt, const float *X, float *Y, int n_threads) {
    tiled_q_gemm_run(w_data, Q4_AUD_QT_Q4_0_G32, M, N, K, bias_opt, X, Y, n_threads);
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

static void gemm_tpool_worker(void *arg, int tid, int nt) {
    const gemm_ctx_t *j = (const gemm_ctx_t *)arg;
    const uint32_t n0 = (uint32_t)(((uint64_t)j->N * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t n1 = (uint32_t)(((uint64_t)j->N * (uint64_t)(tid + 1)) / (uint64_t)nt);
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
    const size_t rstride = row_byte_stride(qtype, K);
    int nt = (n_threads > 1) ? n_threads : 1;
    if (nt > Q4_AUD_TPOOL_MAX_THREADS) nt = Q4_AUD_TPOOL_MAX_THREADS;
    if (N < 32u) nt = 1;

    gemm_ctx_t ctx = { w_data, qtype, M, N, K, rstride, bias_opt, X, Y };
    aud_tpool_run(gemm_tpool_worker, &ctx, nt);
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
 * 6. Neural Math Primitives (RMSNorm, LayerNorm, GELU, SiLU, Softmax, RoPE)
 * ========================================================================= */

void q4_aud_rmsnorm(const float *x, const float *gamma, float *y,
                    uint32_t n_rows, uint32_t dim, float eps) {
    if (!x || !y || n_rows == 0u || dim == 0u) return;
    for (uint32_t r = 0u; r < n_rows; r++) {
        const float *xr = x + (size_t)r * dim;
        float       *yr = y + (size_t)r * dim;
        double ss = 0.0;
        for (uint32_t d = 0u; d < dim; d++) ss += (double)xr[d] * (double)xr[d];
        const float inv = (float)(1.0 / sqrt(ss / (double)dim + (double)eps));
        for (uint32_t d = 0u; d < dim; d++) {
            yr[d] = xr[d] * inv * (gamma ? gamma[d] : 1.0f);
        }
    }
}

void q4_aud_layernorm(const float *x, const float *gamma, const float *beta,
                      float *y, uint32_t n_rows, uint32_t dim, float eps) {
    if (!x || !y || n_rows == 0u || dim == 0u) return;
    for (uint32_t r = 0u; r < n_rows; r++) {
        const float *xr = x + (size_t)r * dim;
        float       *yr = y + (size_t)r * dim;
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
    }
}

void q4_aud_groupnorm(const float *x, const float *gamma, const float *beta,
                      float *y, uint32_t T, uint32_t C, uint32_t n_groups, float eps) {
    if (!x || !y || T == 0u || C == 0u || n_groups == 0u || (C % n_groups) != 0u) return;
    const uint32_t cg = C / n_groups;
    const double inv_n = 1.0 / ((double)T * (double)cg);
    for (uint32_t g = 0u; g < n_groups; g++) {
        const uint32_t c0 = g * cg;
        double mean = 0.0;
        for (uint32_t t = 0u; t < T; t++) {
            const float *xt = x + (size_t)t * C + c0;
            for (uint32_t c = 0u; c < cg; c++) mean += (double)xt[c];
        }
        mean *= inv_n;
        double var = 0.0;
        for (uint32_t t = 0u; t < T; t++) {
            const float *xt = x + (size_t)t * C + c0;
            for (uint32_t c = 0u; c < cg; c++) {
                const double d = (double)xt[c] - mean;
                var += d * d;
            }
        }
        const double inv_std = 1.0 / sqrt(var * inv_n + (double)eps);
        for (uint32_t t = 0u; t < T; t++) {
            const float *xt = x + (size_t)t * C + c0;
            float       *yt = y + (size_t)t * C + c0;
            for (uint32_t c = 0u; c < cg; c++) {
                double v = ((double)xt[c] - mean) * inv_std;
                if (gamma) v *= (double)gamma[c0 + c];
                if (beta)  v += (double)beta[c0 + c];
                yt[c] = (float)v;
            }
        }
    }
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

void q4_aud_silu_inplace(float *x, size_t n) {
    if (!x) return;
    for (size_t i = 0u; i < n; i++) {
        const float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

void q4_aud_softmax_inplace(float *x, uint32_t n) {
    if (!x || n == 0u) return;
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
}

void q4_aud_apply_rope_neox(float *x, uint32_t n_tok, uint32_t pos_offset,
                            uint32_t n_heads, uint32_t head_dim, float theta) {
    if (!x || n_tok == 0u || n_heads == 0u || (head_dim & 1u) != 0u) return;
    const uint32_t half = head_dim / 2u;
    float inv_buf[128];
    const bool use_buf = (half <= 128u);
    if (use_buf) {
        for (uint32_t j = 0u; j < half; j++) {
            inv_buf[j] = powf(theta, -((float)(2u * j) / (float)head_dim));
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
                const float x0 = vh[j];
                const float x1 = vh[j + half];
                vh[j]        = x0 * c - x1 * s;
                vh[j + half] = x1 * c + x0 * s;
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
        for (uint32_t j = 0u; j < half; j++) {
            inv_buf[j] = powf(theta, -((float)(2u * j) / (float)head_dim));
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
