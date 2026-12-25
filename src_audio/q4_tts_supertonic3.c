/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_tts_supertonic3.c — Self-Contained Pure-C11 Supertone/supertonic-3 TTS Engine
 *                        (Q4AU v1 model_kind = 5, Zero ONNXRuntime!)
 *
 * Implements the verbatim Supertone/supertonic-3 architecture:
 *   1. Multilingual 31-language + Arabic/Tashkeel + 10 inline `<tag>` normalizer
 *      and binary `int16[65536]` Unicode indexer.
 *   2. Duration Predictor: char embed + learnable sentence_token -> 6L ConvNeXt
 *      -> 2L VITS RelPosAttention + ReLU-FFN + outer skip -> proj_out ->
 *      concat(style_dp) -> FC0 -> PRelu -> FC1 -> exp(log_dur) / speed.
 *   3. Text Encoder + Speech-Prompted Text Encoder (SPTE): char embed -> 6L
 *      dilated ConvNeXt -> 4L VITS RelPosAttention + ReLU-FFN + outer skip ->
 *      2-layer style cross-attention (`tanh(K)`, `/ 16.0f`, skip `x + out2`) -> LN.
 *   4. Flow-Matching Vector Estimator with baked-in CFG (`4*v_cond - 3*v_uncond`):
 *      proj_in -> 4 super-blocks x (4L dilated ConvNeXt + time_cond + ConvNeXt +
 *      8H length-normalized NeoX RoPE text cross-attn + ConvNeXt + 2H style
 *      cross-attn) -> 4L last ConvNeXt -> proj_out -> Euler step `xt += dt * v_cfg`.
 *      Text & style K/V projections are precomputed ONCE across all Euler steps.
 *   5. 25.3M Causal ConvNeXt Autoencoder Vocoder: uncompress `[24*6 -> 24]` ->
 *      denormalize -> causal k=7 embed -> 10L causal dilated ConvNeXt ->
 *      BatchNorm(eps=1e-5) -> causal k=3 head1 -> PRelu -> k=1 head2 -> 44.1 kHz PCM.
 *
 * Zero mutable global state (100% TSan-clean across concurrent contexts),
 * fail-closed mmap bounds checking + FIPS 180-4 SHA-256 verification, and
 * base ARMv8.0-A NEON Conv1d/GEMM fast paths (`PER_TU_ARM64_BASE_C_ISA_LEAKS=0`).
 */

#define _GNU_SOURCE
#include "q4_tts_supertonic3.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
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
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* =========================================================================
 * 1. Safety Limits & Static Lookup Tables
 * ========================================================================= */

#define ST3_MAX_LAYERS        32u
#define ST3_MAX_BLOCKS        16u
#define ST3_MAX_DIM           4096u
#define ST3_MAX_INTER         16384u
#define ST3_MAX_STYLE_TOKENS  256u
#define ST3_MAX_VOICES        16u
#define ST3_MAX_TEXT_IDS      2048u
#define ST3_MAX_LATENT_FRAMES 4096u
#define ST3_MAX_THREADS       8
#define ST3_INDEXER_LEN       65536u
#define ST3_DEFAULT_SEED      0x53543332303236ULL

static const char *const k_st3_langs[32] = {
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de",
    "el", "es", "et", "fi", "fr", "hi", "hr", "hu",
    "id", "it", "lt", "lv", "nl", "pl", "pt", "ro",
    "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na"
};

static const char *const k_st3_expr_tags[Q4_ST3_NUM_EXPR_TAGS] = {
    "<laugh>",
    "<breath>",
    "<sigh>",
    "<cough>",
    "<yawn>",
    "<gasp>",
    "<scream>",
    "<throatclear>",
    "<surprise>",
    "<sad>"
};

/* =========================================================================
 * 2. Monotonic Clock, Error Formatting & Checked Arithmetic
 * ========================================================================= */

static uint64_t st3_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void st3_set_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0u) {
        snprintf(buf, cap, "%s", msg ? msg : "unknown error");
    }
}

static bool st3_mul_size(size_t a, size_t b, size_t *out) {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return true;
    }
    if (a > SIZE_MAX / b) return false;
    *out = a * b;
    return true;
}

static void *st3_calloc_checked(size_t n, size_t elem_sz) {
    size_t total = 0u;
    if (!st3_mul_size(n, elem_sz, &total) || total == 0u) return NULL;
    return calloc(1u, total);
}

/* =========================================================================
 * 3. Self-Contained FIPS 180-4 SHA-256
 * ========================================================================= */

static inline uint32_t st3_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static const uint32_t k_st3_sha_k[64] = {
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

static void st3_sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4 + 0] << 24) |
               ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8)  |
               ((uint32_t)blk[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = st3_rotr32(w[i - 15], 7u) ^ st3_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = st3_rotr32(w[i - 2], 17u) ^ st3_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1  = st3_rotr32(e, 6u) ^ st3_rotr32(e, 11u) ^ st3_rotr32(e, 25u);
        uint32_t ch  = (e & f) ^ ((~e) & g);
        uint32_t t1  = h + S1 + ch + k_st3_sha_k[i] + w[i];
        uint32_t S0  = st3_rotr32(a, 2u) ^ st3_rotr32(a, 13u) ^ st3_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2  = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void st3_sha256(const uint8_t *data, size_t len, uint8_t out32[32]) {
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const size_t full = len & ~(size_t)63u;
    for (size_t off = 0u; off < full; off += 64u) {
        st3_sha256_block(st, data + off);
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    const size_t rem = len - full;
    if (rem > 0u) memcpy(tail, data + full, rem);
    tail[rem] = 0x80u;
    const size_t pad_len = (rem < 56u) ? 64u : 128u;
    const uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) {
        tail[pad_len - 1u - (size_t)i] = (uint8_t)((bit_len >> (i * 8)) & 0xFFu);
    }
    st3_sha256_block(st, tail);
    if (pad_len == 128u) st3_sha256_block(st, tail + 64u);
    for (int i = 0; i < 8; i++) {
        out32[i * 4 + 0] = (uint8_t)(st[i] >> 24);
        out32[i * 4 + 1] = (uint8_t)(st[i] >> 16);
        out32[i * 4 + 2] = (uint8_t)(st[i] >> 8);
        out32[i * 4 + 3] = (uint8_t)(st[i]);
    }
}

/* =========================================================================
 * 4. IEEE-754 FP16 / BF16 & Q8_0 / Q4_0 Decoding
 * ========================================================================= */

static inline float st3_fp16_to_f32(uint16_t h) {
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

static inline float st3_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static size_t st3_row_stride(uint32_t qtype, uint32_t K) {
    if (K == 0u) return 0u;
    size_t out = 0u;
    switch (qtype) {
        case Q4_AUD_QT_F32:
            return st3_mul_size((size_t)K, 4u, &out) ? out : 0u;
        case Q4_AUD_QT_F16:
        case Q4_AUD_QT_BF16:
            return st3_mul_size((size_t)K, 2u, &out) ? out : 0u;
        case Q4_AUD_QT_Q8_0_G32: {
            const size_t nb = ((size_t)K + 31u) >> 5;
            return st3_mul_size(nb, Q4_AUD_Q8_BLOCK_BYTES, &out) ? out : 0u;
        }
        case Q4_AUD_QT_Q4_0_G32: {
            const size_t nb = ((size_t)K + 31u) >> 5;
            return st3_mul_size(nb, Q4_AUD_Q4_BLOCK_BYTES, &out) ? out : 0u;
        }
        default:
            return 0u;
    }
}

static size_t st3_expected_bytes(uint32_t qtype, uint32_t n_dims, const uint32_t dims[4]) {
    if (!dims || n_dims == 0u || n_dims > 4u) return 0u;
    size_t outer = 1u;
    for (uint32_t i = 0u; i + 1u < n_dims; i++) {
        if (dims[i] == 0u) return 0u;
        if (!st3_mul_size(outer, (size_t)dims[i], &outer)) return 0u;
    }
    const uint32_t inner = dims[n_dims - 1u];
    const size_t rbytes = st3_row_stride(qtype, inner);
    if (rbytes == 0u) return 0u;
    size_t total = 0u;
    if (!st3_mul_size(outer, rbytes, &total)) return 0u;
    return total;
}

static void st3_dequant_row(const uint8_t *row_ptr, uint32_t qtype, uint32_t K, float *dst) {
    if (qtype == Q4_AUD_QT_F32) {
        memcpy(dst, row_ptr, (size_t)K * sizeof(float));
        return;
    }
    if (qtype == Q4_AUD_QT_F16) {
        for (uint32_t k = 0u; k < K; k++) {
            uint16_t h = 0u;
            memcpy(&h, row_ptr + (size_t)k * 2u, 2u);
            dst[k] = st3_fp16_to_f32(h);
        }
        return;
    }
    if (qtype == Q4_AUD_QT_BF16) {
        for (uint32_t k = 0u; k < K; k++) {
            uint16_t b = 0u;
            memcpy(&b, row_ptr + (size_t)k * 2u, 2u);
            dst[k] = st3_bf16_to_f32(b);
        }
        return;
    }
    if (qtype == Q4_AUD_QT_Q8_0_G32) {
        const uint32_t nb = (K + 31u) >> 5;
        for (uint32_t b = 0u; b < nb; b++) {
            const uint8_t *blk = row_ptr + (size_t)b * Q4_AUD_Q8_BLOCK_BYTES;
            uint16_t dh = 0u;
            memcpy(&dh, blk, 2u);
            const float d = st3_fp16_to_f32(dh);
            const int8_t *qs = (const int8_t *)(blk + 2u);
            const uint32_t base = b * 32u;
            const uint32_t lim = (base + 32u <= K) ? 32u : (K - base);
            for (uint32_t i = 0u; i < lim; i++) {
                dst[base + i] = d * (float)qs[i];
            }
        }
        return;
    }
    if (qtype == Q4_AUD_QT_Q4_0_G32) {
        const uint32_t nb = (K + 31u) >> 5;
        for (uint32_t b = 0u; b < nb; b++) {
            const uint8_t *blk = row_ptr + (size_t)b * Q4_AUD_Q4_BLOCK_BYTES;
            uint16_t dh = 0u;
            memcpy(&dh, blk, 2u);
            const float d = st3_fp16_to_f32(dh);
            const uint8_t *qs = blk + 2u;
            const uint32_t base = b * 32u;
            for (uint32_t j = 0u; j < 16u; j++) {
                const int q0 = (int)(qs[j] & 0x0Fu) - 8;
                const int q1 = (int)(qs[j] >> 4) - 8;
                if (base + j < K)       dst[base + j]       = d * (float)q0;
                if (base + j + 16u < K) dst[base + j + 16u] = d * (float)q1;
            }
        }
    }
}

/* =========================================================================
 * 5. Minimal Zero-Dependency JSON Metadata Parsers
 * ========================================================================= */

static const char *st3_json_find_key(const char *json, const char *key) {
    if (!json || !key) return NULL;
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

static bool st3_json_get_u32(const char *json, const char *key, uint32_t *out_val) {
    const char *v = st3_json_find_key(json, key);
    if (!v || !isdigit((unsigned char)*v)) return false;
    char *end = NULL;
    unsigned long val = strtoul(v, &end, 10);
    if (end == v || val > (unsigned long)UINT32_MAX) return false;
    *out_val = (uint32_t)val;
    return true;
}

static bool st3_json_get_f32(const char *json, const char *key, float *out_val) {
    const char *v = st3_json_find_key(json, key);
    if (!v) return false;
    char *end = NULL;
    float val = strtof(v, &end);
    if (end == v || !isfinite(val)) return false;
    *out_val = val;
    return true;
}

static bool st3_json_get_str(const char *json, const char *key, char *out_buf, size_t cap) {
    if (!out_buf || cap == 0u) return false;
    const char *v = st3_json_find_key(json, key);
    if (!v || *v != '"') return false;
    v++;
    size_t n = 0u;
    while (*v && *v != '"') {
        char ch = *v++;
        if (ch == '\\' && *v) {
            char esc = *v++;
            if (esc == 'n') ch = '\n';
            else if (esc == 't') ch = '\t';
            else if (esc == 'r') ch = '\r';
            else ch = esc;
        }
        if (n + 1u < cap) out_buf[n++] = ch;
    }
    if (*v != '"') return false;
    out_buf[n] = '\0';
    return true;
}

static uint32_t st3_json_get_u32_array(const char *json, const char *key,
                                       uint32_t *out_arr, uint32_t max_elems) {
    const char *v = st3_json_find_key(json, key);
    if (!v || *v != '[') return 0u;
    v++;
    uint32_t count = 0u;
    while (*v && *v != ']') {
        while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n' || *v == ',') v++;
        if (*v == ']' || *v == '\0') break;
        if (!isdigit((unsigned char)*v)) return 0u;
        char *end = NULL;
        unsigned long val = strtoul(v, &end, 10);
        if (end == v || val > (unsigned long)UINT32_MAX) return 0u;
        if (count < max_elems) out_arr[count] = (uint32_t)val;
        count++;
        v = end;
    }
    return (*v == ']') ? count : 0u;
}

/* =========================================================================
 * 6. Tensor Handle & Model Graph Structures
 * ========================================================================= */

typedef struct st3_mat_s {
    const uint8_t *data;
    uint32_t       qtype;
    uint32_t       rows; /* N (out_features) */
    uint32_t       cols; /* K (in_features) */
} st3_mat_t;

typedef struct st3_convnext_w_s {
    float    *dw_kc;   /* pre-transposed [K, C] contiguous FP32 for NEON DWConv1d */
    float    *dw_b;    /* [C] */
    float    *norm_w;  /* [C] */
    float    *norm_b;  /* [C] */
    st3_mat_t pw1_w;   /* [inter, C] */
    float    *pw1_b;   /* [inter] */
    st3_mat_t pw2_w;   /* [C, inter] */
    float    *pw2_b;   /* [C] */
    float    *gamma;   /* [C] */
    uint32_t  dim;
    uint32_t  inter;
    uint32_t  kernel_k;
    uint32_t  dilation;
} st3_convnext_w_t;

typedef struct st3_rel_attn_w_s {
    float    *rel_k; /* [2*w+1, dh] */
    float    *rel_v; /* [2*w+1, dh] */
    st3_mat_t q_w, k_w, v_w, o_w;
    float    *q_b, *k_b, *v_b, *o_b;
    float    *n1_w, *n1_b;
    st3_mat_t ff1_w, ff2_w;
    float    *ff1_b, *ff2_b;
    float    *n2_w, *n2_b;
} st3_rel_attn_w_t;

typedef struct st3_cross_attn_w_s {
    st3_mat_t q_w, k_w, v_w, o_w;
    float    *q_b, *k_b, *v_b, *o_b;
    float    *norm_w, *norm_b; /* optional (NULL for spte.a1/a2) */
} st3_cross_attn_w_t;

typedef struct st3_ve_block_w_s {
    st3_convnext_w_t   c0[ST3_MAX_LAYERS];
    uint32_t           n_c0;
    st3_mat_t          time_w;
    float             *time_b;
    st3_convnext_w_t   c1;
    st3_cross_attn_w_t tattn;
    st3_convnext_w_t   c2;
    st3_cross_attn_w_t sattn;
} st3_ve_block_w_t;

typedef struct st3_voice_s {
    char   name[16];
    float *ttl; /* [n_style_ttl, style_ttl_dim] */
    float *dp;  /* [n_style_dp * style_dp_dim] */
} st3_voice_t;

typedef struct st3_tensor_idx_s {
    const q4_audio_tensor_entry_t *te;
} st3_tensor_idx_t;

struct q4_tts_st3_ctx_s {
    /* mmap / file backing */
    int                      fd;
    uint8_t                 *map_base;
    size_t                   file_size;
    bool                     is_mmap;
    bool                     sha256_verified;
    q4_audio_header_t        hdr;
    q4_audio_tensor_entry_t *tensors;
    st3_tensor_idx_t        *sorted_idx;
    char                    *meta_json;
    int16_t                 *unicode_indexer; /* [65536] */

    /* Model metadata & Open RAIL-M notice */
    char     model_name[128];
    char     license_notice[512];
    bool     has_open_rail_m_notice;
    int      n_threads;

    /* Geometry */
    uint32_t sample_rate;
    uint32_t base_chunk_size;
    uint32_t chunk_compress_factor;
    uint32_t latent_dim;
    float    normalizer_scale;
    float    cfg_scale;
    uint32_t default_steps;
    float    default_speed;
    uint32_t vocab_size;
    uint32_t n_style_ttl;
    uint32_t style_ttl_dim;
    uint32_t n_style_dp;
    uint32_t style_dp_dim;

    /* Duration Predictor */
    uint32_t         dp_dim, dp_conv_layers, dp_conv_k, dp_conv_inter;
    uint32_t         dp_conv_dil[ST3_MAX_LAYERS];
    uint32_t         dp_attn_layers, dp_attn_heads, dp_attn_ffn, dp_attn_rel_win;
    uint32_t         dp_pred_hdim;
    float           *dp_sentence_token;
    st3_mat_t        dp_char_emb;
    st3_convnext_w_t dp_conv[ST3_MAX_LAYERS];
    st3_rel_attn_w_t dp_attn[ST3_MAX_LAYERS];
    st3_mat_t        dp_proj_out;
    st3_mat_t        dp_pred_fc0;
    float           *dp_pred_fc0_b;
    float            dp_pred_prelu;
    st3_mat_t        dp_pred_fc1;
    float           *dp_pred_fc1_b;

    /* Text Encoder + Speech-Prompted Text Encoder */
    uint32_t           te_dim, te_conv_layers, te_conv_k, te_conv_inter;
    uint32_t           te_conv_dil[ST3_MAX_LAYERS];
    uint32_t           te_attn_layers, te_attn_heads, te_attn_ffn, te_attn_rel_win;
    uint32_t           te_spte_heads, te_spte_units;
    st3_mat_t          te_char_emb;
    st3_convnext_w_t   te_conv[ST3_MAX_LAYERS];
    st3_rel_attn_w_t   te_attn[ST3_MAX_LAYERS];
    float             *te_style_key;
    st3_cross_attn_w_t te_spte_a1;
    st3_cross_attn_w_t te_spte_a2;
    float             *te_spte_norm_w;
    float             *te_spte_norm_b;

    /* Vector Estimator */
    uint32_t         ve_dim, ve_time_dim, ve_time_hdim;
    uint32_t         ve_n_blocks, ve_c0_layers, ve_conv_k, ve_conv_inter;
    uint32_t         ve_c0_dil[ST3_MAX_LAYERS];
    uint32_t         ve_tattn_heads, ve_tattn_units;
    float            ve_rotary_base, ve_rotary_scale;
    uint32_t         ve_sattn_heads, ve_sattn_units;
    uint32_t         ve_last_layers;
    uint32_t         ve_last_dil[ST3_MAX_LAYERS];
    float           *ve_uncond_text;
    float           *ve_uncond_skey;
    float           *ve_uncond_sval;
    st3_mat_t        ve_proj_in;
    st3_mat_t        ve_time_fc0;
    float           *ve_time_fc0_b;
    st3_mat_t        ve_time_fc2;
    float           *ve_time_fc2_b;
    st3_ve_block_w_t ve_blocks[ST3_MAX_BLOCKS];
    st3_convnext_w_t ve_last[ST3_MAX_LAYERS];
    st3_mat_t        ve_proj_out;

    /* Vocoder */
    uint32_t         voc_dim, voc_embed_k, voc_conv_layers, voc_conv_k, voc_conv_inter;
    uint32_t         voc_conv_dil[ST3_MAX_LAYERS];
    uint32_t         voc_head1_k, voc_head_hdim;
    float           *voc_latent_mean;
    float           *voc_latent_std;
    st3_mat_t        voc_embed_w;
    float           *voc_embed_b;
    st3_convnext_w_t voc_conv[ST3_MAX_LAYERS];
    float           *voc_bn_w, *voc_bn_b, *voc_bn_mean, *voc_bn_var;
    st3_mat_t        voc_head1_w;
    float           *voc_head1_b;
    float            voc_head_prelu;
    st3_mat_t        voc_head2_w;

    /* Preset voice styles */
    st3_voice_t voices[ST3_MAX_VOICES];
    uint32_t    n_voices;

    /* Lock-free atomic abort flag */
    _Atomic bool abort_requested;
};

/* =========================================================================
 * 7. ARMv8.0-A Base NEON & Multi-Threaded Pure-C11 Math Kernels
 * ========================================================================= */

static inline float st3_dot_f32(const float *a, const float *b, uint32_t n) {
    uint32_t i = 0u;
    float sum = 0.0f;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),      vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; i + 4u <= n; i += 4u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    sum = vaddvq_f32(acc0);
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static void st3_quantize_act_q8(const float *x, uint32_t K, int8_t *xq, float *xs) {
    const uint32_t nb = (K + 31u) >> 5;
    for (uint32_t b = 0u; b < nb; b++) {
        const uint32_t base = b * 32u;
        const uint32_t lim = (base + 32u <= K) ? 32u : (K - base);
        float amax = 0.0f;
        for (uint32_t i = 0u; i < lim; i++) {
            float av = fabsf(x[base + i]);
            if (av > amax) amax = av;
        }
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        xs[b] = d;
        int8_t *dst = xq + (size_t)b * 32u;
        for (uint32_t i = 0u; i < lim; i++) {
            int q = (int)lrintf(x[base + i] * inv_d);
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            dst[i] = (int8_t)q;
        }
        for (uint32_t i = lim; i < 32u; i++) dst[i] = 0;
    }
}

static inline float st3_dot_q8_row_act(const uint8_t *w_row,
                                       const int8_t *xq,
                                       const float *xs,
                                       uint32_t nb) {
    float acc = 0.0f;
    for (uint32_t b = 0u; b < nb; b++) {
        const uint8_t *blk = w_row + (size_t)b * Q4_AUD_Q8_BLOCK_BYTES;
        uint16_t dh = 0u;
        memcpy(&dh, blk, 2u);
        const float dw = st3_fp16_to_f32(dh);
        const int8_t *wq = (const int8_t *)(blk + 2u);
        const int8_t *aq = xq + (size_t)b * 32u;
#if defined(__aarch64__)
        /* Base ARMv8.0-A NEON (zero sdot/smmla -> PER_TU_ARM64_BASE_C_ISA_LEAKS=0) */
        const int8x16_t w0 = vld1q_s8(wq);
        const int8x16_t w1 = vld1q_s8(wq + 16);
        const int8x16_t a0 = vld1q_s8(aq);
        const int8x16_t a1 = vld1q_s8(aq + 16);
        int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(a0));
        int16x8_t p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(a0));
        p0 = vmlal_s8(p0, vget_low_s8(w1), vget_low_s8(a1));
        p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(a1));
        int32x4_t s32 = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
        int32_t isum = vaddvq_s32(s32);
#else
        int32_t isum = 0;
        for (uint32_t i = 0u; i < 32u; i += 4u) {
            isum += (int32_t)wq[i + 0u] * (int32_t)aq[i + 0u]
                  + (int32_t)wq[i + 1u] * (int32_t)aq[i + 1u]
                  + (int32_t)wq[i + 2u] * (int32_t)aq[i + 2u]
                  + (int32_t)wq[i + 3u] * (int32_t)aq[i + 3u];
        }
#endif
        acc += (dw * xs[b]) * (float)isum;
    }
    return acc;
}

static inline float st3_dot_row_generic(const uint8_t *w_row,
                                        uint32_t qtype,
                                        uint32_t K,
                                        const float *x,
                                        const int8_t *xq_opt,
                                        const float *xs_opt) {
    if (qtype == Q4_AUD_QT_Q8_0_G32 && xq_opt && xs_opt) {
        return st3_dot_q8_row_act(w_row, xq_opt, xs_opt, (K + 31u) >> 5);
    }
    if (qtype == Q4_AUD_QT_F32) {
        /* Avoid unaligned cast UB: payload is 64B aligned, stride = 4*K (always 4B aligned) */
        const float *wf = (const float *)(const void *)w_row;
        return st3_dot_f32(wf, x, K);
    }
    if (qtype == Q4_AUD_QT_F16) {
        float acc = 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            uint16_t h = 0u;
            memcpy(&h, w_row + (size_t)k * 2u, 2u);
            acc += st3_fp16_to_f32(h) * x[k];
        }
        return acc;
    }
    if (qtype == Q4_AUD_QT_BF16) {
        float acc = 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            uint16_t b = 0u;
            memcpy(&b, w_row + (size_t)k * 2u, 2u);
            acc += st3_bf16_to_f32(b) * x[k];
        }
        return acc;
    }
    if (qtype == Q4_AUD_QT_Q4_0_G32) {
        const uint32_t nb = (K + 31u) >> 5;
        float acc = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const uint8_t *blk = w_row + (size_t)b * Q4_AUD_Q4_BLOCK_BYTES;
            uint16_t dh = 0u;
            memcpy(&dh, blk, 2u);
            const float d = st3_fp16_to_f32(dh);
            const uint8_t *qs = blk + 2u;
            const uint32_t base = b * 32u;
            float bsum = 0.0f;
            for (uint32_t j = 0u; j < 16u; j++) {
                const int q0 = (int)(qs[j] & 0x0Fu) - 8;
                const int q1 = (int)(qs[j] >> 4) - 8;
                if (base + j < K)       bsum += (float)q0 * x[base + j];
                if (base + j + 16u < K) bsum += (float)q1 * x[base + j + 16u];
            }
            acc += d * bsum;
        }
        return acc;
    }
    return 0.0f;
}

typedef struct st3_gemm_task_s {
    const st3_mat_t *W;
    const float     *bias;
    const float     *X;
    const int8_t    *Xq;
    const float     *Xs;
    float           *Y;
    uint32_t         M;
    uint32_t         n_start;
    uint32_t         n_end;
    size_t           w_stride;
    uint32_t         nb;
} st3_gemm_task_t;

static void st3_gemm_q8_worker_rows(const st3_gemm_task_t *t) {
    const uint32_t N = t->W->rows;
    const uint32_t nb = t->nb;
    const uint32_t M = t->M;
    const size_t xq_stride = (size_t)nb * 32u;
    float w_scales_stack[512];
    float *w_scales = (nb <= 512u) ? w_scales_stack : (float *)malloc((size_t)nb * sizeof(float));
    if (!w_scales) {
        for (uint32_t n = t->n_start; n < t->n_end; n++) {
            const uint8_t *w_row = t->W->data + (size_t)n * t->w_stride;
            const float bval = t->bias ? t->bias[n] : 0.0f;
            for (uint32_t m = 0u; m < M; m++) {
                t->Y[(size_t)m * N + n] = bval + st3_dot_q8_row_act(
                    w_row, t->Xq + (size_t)m * xq_stride, t->Xs + (size_t)m * nb, nb);
            }
        }
        return;
    }

    for (uint32_t n = t->n_start; n < t->n_end; n++) {
        const uint8_t *w_row = t->W->data + (size_t)n * t->w_stride;
        const float bval = t->bias ? t->bias[n] : 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            uint16_t dh = 0u;
            memcpy(&dh, w_row + (size_t)b * Q4_AUD_Q8_BLOCK_BYTES, 2u);
            w_scales[b] = st3_fp16_to_f32(dh);
        }

        uint32_t m = 0u;
        for (; m + 4u <= M; m += 4u) {
            const int8_t *xq0 = t->Xq + (size_t)(m + 0u) * xq_stride;
            const int8_t *xq1 = t->Xq + (size_t)(m + 1u) * xq_stride;
            const int8_t *xq2 = t->Xq + (size_t)(m + 2u) * xq_stride;
            const int8_t *xq3 = t->Xq + (size_t)(m + 3u) * xq_stride;
            const float  *xs0 = t->Xs + (size_t)(m + 0u) * nb;
            const float  *xs1 = t->Xs + (size_t)(m + 1u) * nb;
            const float  *xs2 = t->Xs + (size_t)(m + 2u) * nb;
            const float  *xs3 = t->Xs + (size_t)(m + 3u) * nb;
            float acc0 = bval, acc1 = bval, acc2 = bval, acc3 = bval;

            for (uint32_t b = 0u; b < nb; b++) {
                const int8_t *wq = (const int8_t *)(w_row + (size_t)b * Q4_AUD_Q8_BLOCK_BYTES + 2u);
                const float dw = w_scales[b];
                const int8_t *a0 = xq0 + (size_t)b * 32u;
                const int8_t *a1 = xq1 + (size_t)b * 32u;
                const int8_t *a2 = xq2 + (size_t)b * 32u;
                const int8_t *a3 = xq3 + (size_t)b * 32u;
#if defined(__aarch64__)
                /* Base ARMv8.0-A NEON: 4-token weight reuse (zero sdot/smmla ISA leaks) */
                const int8x16_t w0 = vld1q_s8(wq);
                const int8x16_t w1 = vld1q_s8(wq + 16);
                const int8x8_t w0l = vget_low_s8(w0), w0h = vget_high_s8(w0);
                const int8x8_t w1l = vget_low_s8(w1), w1h = vget_high_s8(w1);

                #define ST3_NEON_DOT32(ap, out_i32) do {                                   \
                    const int8x16_t va0 = vld1q_s8((ap));                                  \
                    const int8x16_t va1 = vld1q_s8((ap) + 16);                             \
                    int16x8_t p0 = vmull_s8(w0l, vget_low_s8(va0));                        \
                    int16x8_t p1 = vmull_s8(w0h, vget_high_s8(va0));                       \
                    p0 = vmlal_s8(p0, w1l, vget_low_s8(va1));                              \
                    p1 = vmlal_s8(p1, w1h, vget_high_s8(va1));                             \
                    (out_i32) = vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));   \
                } while (0)
                int32_t s0, s1, s2, s3;
                ST3_NEON_DOT32(a0, s0);
                ST3_NEON_DOT32(a1, s1);
                ST3_NEON_DOT32(a2, s2);
                ST3_NEON_DOT32(a3, s3);
                #undef ST3_NEON_DOT32
#else
                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (uint32_t i = 0u; i < 32u; i++) {
                    const int32_t wi = (int32_t)wq[i];
                    s0 += wi * (int32_t)a0[i];
                    s1 += wi * (int32_t)a1[i];
                    s2 += wi * (int32_t)a2[i];
                    s3 += wi * (int32_t)a3[i];
                }
#endif
                acc0 += (dw * xs0[b]) * (float)s0;
                acc1 += (dw * xs1[b]) * (float)s1;
                acc2 += (dw * xs2[b]) * (float)s2;
                acc3 += (dw * xs3[b]) * (float)s3;
            }
            t->Y[(size_t)(m + 0u) * N + n] = acc0;
            t->Y[(size_t)(m + 1u) * N + n] = acc1;
            t->Y[(size_t)(m + 2u) * N + n] = acc2;
            t->Y[(size_t)(m + 3u) * N + n] = acc3;
        }
        for (; m < M; m++) {
            const int8_t *xq_m = t->Xq + (size_t)m * xq_stride;
            const float  *xs_m = t->Xs + (size_t)m * nb;
            float acc = bval;
            for (uint32_t b = 0u; b < nb; b++) {
                const int8_t *wq = (const int8_t *)(w_row + (size_t)b * Q4_AUD_Q8_BLOCK_BYTES + 2u);
                const int8_t *aq = xq_m + (size_t)b * 32u;
#if defined(__aarch64__)
                const int8x16_t w0 = vld1q_s8(wq), w1 = vld1q_s8(wq + 16);
                const int8x16_t a0 = vld1q_s8(aq), a1 = vld1q_s8(aq + 16);
                int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(a0));
                int16x8_t p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(a0));
                p0 = vmlal_s8(p0, vget_low_s8(w1), vget_low_s8(a1));
                p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(a1));
                const int32_t isum = vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#else
                int32_t isum = 0;
                for (uint32_t i = 0u; i < 32u; i++) isum += (int32_t)wq[i] * (int32_t)aq[i];
#endif
                acc += (w_scales[b] * xs_m[b]) * (float)isum;
            }
            t->Y[(size_t)m * N + n] = acc;
        }
    }
    if (w_scales != w_scales_stack) free(w_scales);
}

static void *st3_gemm_worker(void *arg) {
    const st3_gemm_task_t *t = (const st3_gemm_task_t *)arg;
    const uint32_t N = t->W->rows;
    const uint32_t K = t->W->cols;
    const uint32_t qt = t->W->qtype;
    if (qt == Q4_AUD_QT_Q8_0_G32 && t->Xq && t->Xs) {
        st3_gemm_q8_worker_rows(t);
        return NULL;
    }
    for (uint32_t n = t->n_start; n < t->n_end; n++) {
        const uint8_t *w_row = t->W->data + (size_t)n * t->w_stride;
        const float bval = t->bias ? t->bias[n] : 0.0f;
        for (uint32_t m = 0u; m < t->M; m++) {
            const int8_t *xq_m = t->Xq ? (t->Xq + (size_t)m * (size_t)t->nb * 32u) : NULL;
            const float  *xs_m = t->Xs ? (t->Xs + (size_t)m * (size_t)t->nb) : NULL;
            t->Y[(size_t)m * N + n] = bval + st3_dot_row_generic(
                w_row, qt, K, t->X + (size_t)m * K, xq_m, xs_m);
        }
    }
    return NULL;
}

/* Y[M, N] = bias[N] + X[M, K] @ W[N, K]^T */
static int st3_gemm(const st3_mat_t *W,
                    const float *bias_opt,
                    const float *X,
                    float *Y,
                    uint32_t M,
                    int n_threads) {
    if (!W || !W->data || !X || !Y || M == 0u || W->rows == 0u || W->cols == 0u) {
        return Q4_AUD_ERR_ARG;
    }
    const uint32_t N = W->rows;
    const uint32_t K = W->cols;
    const size_t w_stride = st3_row_stride(W->qtype, K);
    const uint32_t nb = (K + 31u) >> 5;

    int8_t *Xq = NULL;
    float  *Xs = NULL;
    if (W->qtype == Q4_AUD_QT_Q8_0_G32) {
        Xq = (int8_t *)st3_calloc_checked((size_t)M * (size_t)nb, 32u);
        Xs = (float *)st3_calloc_checked((size_t)M * (size_t)nb, sizeof(float));
        if (!Xq || !Xs) {
            free(Xq);
            free(Xs);
            return Q4_AUD_ERR_OOM;
        }
        for (uint32_t m = 0u; m < M; m++) {
            st3_quantize_act_q8(X + (size_t)m * K, K,
                                Xq + (size_t)m * (size_t)nb * 32u,
                                Xs + (size_t)m * (size_t)nb);
        }
    }

    int nt = n_threads;
    if (nt < 1) nt = 1;
    if (nt > ST3_MAX_THREADS) nt = ST3_MAX_THREADS;
    if ((uint32_t)nt > N) nt = (int)N;
    if ((uint64_t)M * (uint64_t)N * (uint64_t)K < 262144ULL) nt = 1;

    if (nt <= 1) {
        st3_gemm_task_t task = { W, bias_opt, X, Xq, Xs, Y, M, 0u, N, w_stride, nb };
        st3_gemm_worker(&task);
    } else {
        pthread_t threads[ST3_MAX_THREADS];
        bool created[ST3_MAX_THREADS] = { false };
        st3_gemm_task_t tasks[ST3_MAX_THREADS];
        for (int i = 0; i < nt; i++) {
            const uint32_t n0 = (uint32_t)(((uint64_t)N * (uint64_t)i) / (uint64_t)nt);
            const uint32_t n1 = (uint32_t)(((uint64_t)N * (uint64_t)(i + 1)) / (uint64_t)nt);
            tasks[i] = (st3_gemm_task_t){ W, bias_opt, X, Xq, Xs, Y, M, n0, n1, w_stride, nb };
            if (i + 1 < nt) {
                if (pthread_create(&threads[i], NULL, st3_gemm_worker, &tasks[i]) == 0) {
                    created[i] = true;
                } else {
                    st3_gemm_worker(&tasks[i]);
                }
            }
        }
        /* Run last slice on caller thread */
        st3_gemm_worker(&tasks[nt - 1]);
        for (int i = 0; i < nt - 1; i++) {
            if (created[i]) {
                pthread_join(threads[i], NULL);
            }
        }
    }

    free(Xq);
    free(Xs);
    return Q4_AUD_OK;
}

static void st3_dwconv1d_edge(const float *x_tc,
                              const float *w_kc,
                              const float *b_c,
                              float *y_tc,
                              uint32_t T,
                              uint32_t C,
                              uint32_t k,
                              uint32_t dil,
                              bool causal) {
    const int64_t pad_l = causal ? (int64_t)(k - 1u) * (int64_t)dil
                                 : ((int64_t)(k - 1u) * (int64_t)dil) / 2;
    const int64_t t_max = (int64_t)T - 1;
    for (uint32_t t = 0u; t < T; t++) {
        float *out = y_tc + (size_t)t * C;
        memcpy(out, b_c, (size_t)C * sizeof(float));
        for (uint32_t j = 0u; j < k; j++) {
            int64_t src_t = (int64_t)t + (int64_t)j * (int64_t)dil - pad_l;
            if (src_t < 0) src_t = 0;
            if (src_t > t_max) src_t = t_max;
            const float *xr = x_tc + (size_t)src_t * C;
            const float *wr = w_kc + (size_t)j * C;
            uint32_t c = 0u;
#if defined(__aarch64__)
            for (; c + 4u <= C; c += 4u) {
                float32x4_t vo = vld1q_f32(out + c);
                vo = vfmaq_f32(vo, vld1q_f32(xr + c), vld1q_f32(wr + c));
                vst1q_f32(out + c, vo);
            }
#endif
            for (; c < C; c++) out[c] += xr[c] * wr[c];
        }
    }
}

static void st3_layernorm(float *x_tc, const float *w, const float *b,
                          uint32_t T, uint32_t C, float eps) {
    for (uint32_t t = 0u; t < T; t++) {
        float *row = x_tc + (size_t)t * C;
        double mean = 0.0;
        for (uint32_t c = 0u; c < C; c++) mean += (double)row[c];
        mean /= (double)C;
        double var = 0.0;
        for (uint32_t c = 0u; c < C; c++) {
            double d = (double)row[c] - mean;
            var += d * d;
        }
        var /= (double)C;
        const float inv = (float)(1.0 / sqrt(var + (double)eps));
        const float mf = (float)mean;
        for (uint32_t c = 0u; c < C; c++) {
            row[c] = (row[c] - mf) * inv * w[c] + b[c];
        }
    }
}

static void st3_gelu_exact_inplace(float *x, size_t n) {
    const float inv_sqrt2 = 0.7071067811865475244f;
    for (size_t i = 0u; i < n; i++) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
    }
}

static void st3_softmax_inplace(float *x, uint32_t n) {
    if (n == 0u) return;
    float mx = x[0];
    for (uint32_t i = 1u; i < n; i++) {
        if (x[i] > mx) mx = x[i];
    }
    double sum = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        float e = expf(x[i] - mx);
        x[i] = e;
        sum += (double)e;
    }
    const float inv = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
    for (uint32_t i = 0u; i < n; i++) x[i] *= inv;
}

static int st3_run_convnext(float *x_tc,
                            const st3_convnext_w_t *cn,
                            uint32_t T,
                            bool causal,
                            int n_threads,
                            float *tmp_c,
                            float *tmp_inter) {
    const uint32_t C = cn->dim;
    const uint32_t inter = cn->inter;
    st3_dwconv1d_edge(x_tc, cn->dw_kc, cn->dw_b, tmp_c, T, C, cn->kernel_k, cn->dilation, causal);
    st3_layernorm(tmp_c, cn->norm_w, cn->norm_b, T, C, 1e-6f);
    int rc = st3_gemm(&cn->pw1_w, cn->pw1_b, tmp_c, tmp_inter, T, n_threads);
    if (rc != Q4_AUD_OK) return rc;
    st3_gelu_exact_inplace(tmp_inter, (size_t)T * inter);
    rc = st3_gemm(&cn->pw2_w, cn->pw2_b, tmp_inter, tmp_c, T, n_threads);
    if (rc != Q4_AUD_OK) return rc;
    for (uint32_t t = 0u; t < T; t++) {
        float *xr = x_tc + (size_t)t * C;
        const float *hr = tmp_c + (size_t)t * C;
        uint32_t c = 0u;
#if defined(__aarch64__)
        for (; c + 4u <= C; c += 4u) {
            float32x4_t vx = vld1q_f32(xr + c);
            vx = vfmaq_f32(vx, vld1q_f32(hr + c), vld1q_f32(cn->gamma + c));
            vst1q_f32(xr + c, vx);
        }
#endif
        for (; c < C; c++) xr[c] += hr[c] * cn->gamma[c];
    }
    return Q4_AUD_OK;
}

static int st3_run_rel_attn_encoder(const float *x_in,
                                    float *x_out,
                                    const st3_rel_attn_w_t *layers,
                                    uint32_t n_layers,
                                    uint32_t T,
                                    uint32_t C,
                                    uint32_t n_heads,
                                    uint32_t ffn_dim,
                                    uint32_t rel_win,
                                    int n_threads) {
    const uint32_t dh = C / n_heads;
    const float inv_sqrt_dh = 1.0f / sqrtf((float)dh);
    memcpy(x_out, x_in, (size_t)T * C * sizeof(float));

    float *Q = (float *)st3_calloc_checked((size_t)T * C, sizeof(float));
    float *K = (float *)st3_calloc_checked((size_t)T * C, sizeof(float));
    float *V = (float *)st3_calloc_checked((size_t)T * C, sizeof(float));
    float *ctx_buf = (float *)st3_calloc_checked((size_t)T * C, sizeof(float));
    float *proj = (float *)st3_calloc_checked((size_t)T * C, sizeof(float));
    float *ff_mid = (float *)st3_calloc_checked((size_t)T * ffn_dim, sizeof(float));
    float *scores = (float *)st3_calloc_checked(T, sizeof(float));
    if (!Q || !K || !V || !ctx_buf || !proj || !ff_mid || !scores) {
        free(Q); free(K); free(V); free(ctx_buf); free(proj); free(ff_mid); free(scores);
        return Q4_AUD_ERR_OOM;
    }

    int rc = Q4_AUD_OK;
    for (uint32_t li = 0u; li < n_layers; li++) {
        const st3_rel_attn_w_t *L = &layers[li];
        if ((rc = st3_gemm(&L->q_w, L->q_b, x_out, Q, T, n_threads)) != Q4_AUD_OK) break;
        if ((rc = st3_gemm(&L->k_w, L->k_b, x_out, K, T, n_threads)) != Q4_AUD_OK) break;
        if ((rc = st3_gemm(&L->v_w, L->v_b, x_out, V, T, n_threads)) != Q4_AUD_OK) break;

        for (uint32_t h = 0u; h < n_heads; h++) {
            const uint32_t hoff = h * dh;
            for (uint32_t i = 0u; i < T; i++) {
                const float *qi = Q + (size_t)i * C + hoff;
                for (uint32_t j = 0u; j < T; j++) {
                    const float *kj = K + (size_t)j * C + hoff;
                    float sc = st3_dot_f32(qi, kj, dh) * inv_sqrt_dh;
                    int64_t rel = (int64_t)j - (int64_t)i + (int64_t)rel_win;
                    if (rel >= 0 && rel < (int64_t)(2u * rel_win + 1u)) {
                        const float *rk = L->rel_k + (size_t)rel * dh;
                        sc += st3_dot_f32(qi, rk, dh) * inv_sqrt_dh;
                    }
                    scores[j] = sc;
                }
                st3_softmax_inplace(scores, T);
                float *dst = ctx_buf + (size_t)i * C + hoff;
                memset(dst, 0, (size_t)dh * sizeof(float));
                for (uint32_t j = 0u; j < T; j++) {
                    const float pj = scores[j];
                    const float *vj = V + (size_t)j * C + hoff;
                    for (uint32_t d = 0u; d < dh; d++) dst[d] += pj * vj[d];
                    int64_t rel = (int64_t)j - (int64_t)i + (int64_t)rel_win;
                    if (rel >= 0 && rel < (int64_t)(2u * rel_win + 1u)) {
                        const float *rv = L->rel_v + (size_t)rel * dh;
                        for (uint32_t d = 0u; d < dh; d++) dst[d] += pj * rv[d];
                    }
                }
            }
        }
        if ((rc = st3_gemm(&L->o_w, L->o_b, ctx_buf, proj, T, n_threads)) != Q4_AUD_OK) break;
        for (size_t idx = 0u; idx < (size_t)T * C; idx++) x_out[idx] += proj[idx];
        st3_layernorm(x_out, L->n1_w, L->n1_b, T, C, 1e-6f);

        if ((rc = st3_gemm(&L->ff1_w, L->ff1_b, x_out, ff_mid, T, n_threads)) != Q4_AUD_OK) break;
        for (size_t idx = 0u; idx < (size_t)T * ffn_dim; idx++) {
            if (ff_mid[idx] < 0.0f) ff_mid[idx] = 0.0f; /* ReLU verbatim from ONNX */
        }
        if ((rc = st3_gemm(&L->ff2_w, L->ff2_b, ff_mid, proj, T, n_threads)) != Q4_AUD_OK) break;
        for (size_t idx = 0u; idx < (size_t)T * C; idx++) x_out[idx] += proj[idx];
        st3_layernorm(x_out, L->n2_w, L->n2_b, T, C, 1e-6f);
    }

    free(Q); free(K); free(V); free(ctx_buf); free(proj); free(ff_mid); free(scores);
    return rc;
}

/* Style cross-attention with precomputed tanh(K) and V ([Tk, units]) */
static int st3_style_cross_attn_precomp(const float *q_in,
                                        uint32_t Tq,
                                        const float *k_tanh,
                                        const float *v_pre,
                                        uint32_t Tk,
                                        const st3_cross_attn_w_t *ca,
                                        uint32_t n_heads,
                                        uint32_t units,
                                        float *out_tq_d,
                                        int n_threads) {
    const uint32_t dh = units / n_heads;
    const float inv_scale = 1.0f / 16.0f; /* verbatim Constant_51 / Constant_9 = 16.0 */
    float *Q = (float *)st3_calloc_checked((size_t)Tq * units, sizeof(float));
    float *ctx = (float *)st3_calloc_checked((size_t)Tq * units, sizeof(float));
    float *scores = (float *)st3_calloc_checked(Tk, sizeof(float));
    if (!Q || !ctx || !scores) {
        free(Q); free(ctx); free(scores);
        return Q4_AUD_ERR_OOM;
    }
    int rc = st3_gemm(&ca->q_w, ca->q_b, q_in, Q, Tq, n_threads);
    if (rc == Q4_AUD_OK) {
        for (uint32_t h = 0u; h < n_heads; h++) {
            const uint32_t hoff = h * dh;
            for (uint32_t i = 0u; i < Tq; i++) {
                const float *qi = Q + (size_t)i * units + hoff;
                for (uint32_t j = 0u; j < Tk; j++) {
                    scores[j] = st3_dot_f32(qi, k_tanh + (size_t)j * units + hoff, dh) * inv_scale;
                }
                st3_softmax_inplace(scores, Tk);
                float *dst = ctx + (size_t)i * units + hoff;
                memset(dst, 0, (size_t)dh * sizeof(float));
                for (uint32_t j = 0u; j < Tk; j++) {
                    const float pj = scores[j];
                    const float *vj = v_pre + (size_t)j * units + hoff;
                    for (uint32_t d = 0u; d < dh; d++) dst[d] += pj * vj[d];
                }
            }
        }
        rc = st3_gemm(&ca->o_w, ca->o_b, ctx, out_tq_d, Tq, n_threads);
    }
    free(Q); free(ctx); free(scores);
    return rc;
}

static void st3_apply_len_rope(float *x_tu,
                               uint32_t T,
                               uint32_t n_heads,
                               uint32_t dh,
                               const float *theta) {
    const uint32_t units = n_heads * dh;
    const uint32_t half = dh / 2u;
    const float inv_T = 1.0f / (float)T;
    for (uint32_t t = 0u; t < T; t++) {
        const float pos = (float)t * inv_T;
        for (uint32_t d = 0u; d < half; d++) {
            const float ang = pos * theta[d];
            const float c = cosf(ang);
            const float s = sinf(ang);
            for (uint32_t h = 0u; h < n_heads; h++) {
                float *v = x_tu + (size_t)t * units + (size_t)h * dh;
                const float x0 = v[d];
                const float x1 = v[d + half];
                v[d]        = x0 * c - x1 * s;
                v[d + half] = x0 * s + x1 * c;
            }
        }
    }
}

/* Text cross-attention with precomputed K_rot & V ([L, units]) */
static int st3_text_cross_attn_precomp(const float *q_in,
                                       uint32_t Tq,
                                       const float *k_rot,
                                       const float *v_pre,
                                       uint32_t L,
                                       const st3_cross_attn_w_t *ca,
                                       uint32_t n_heads,
                                       uint32_t units,
                                       const float *rope_theta,
                                       float *out_tq_d,
                                       int n_threads) {
    const uint32_t dh = units / n_heads;
    const float inv_scale = 1.0f / 16.0f; /* verbatim Constant_51 = 16.0 */
    float *Q = (float *)st3_calloc_checked((size_t)Tq * units, sizeof(float));
    float *ctx = (float *)st3_calloc_checked((size_t)Tq * units, sizeof(float));
    float *scores = (float *)st3_calloc_checked(L, sizeof(float));
    if (!Q || !ctx || !scores) {
        free(Q); free(ctx); free(scores);
        return Q4_AUD_ERR_OOM;
    }
    int rc = st3_gemm(&ca->q_w, ca->q_b, q_in, Q, Tq, n_threads);
    if (rc == Q4_AUD_OK) {
        st3_apply_len_rope(Q, Tq, n_heads, dh, rope_theta);
        for (uint32_t h = 0u; h < n_heads; h++) {
            const uint32_t hoff = h * dh;
            for (uint32_t i = 0u; i < Tq; i++) {
                const float *qi = Q + (size_t)i * units + hoff;
                for (uint32_t j = 0u; j < L; j++) {
                    scores[j] = st3_dot_f32(qi, k_rot + (size_t)j * units + hoff, dh) * inv_scale;
                }
                st3_softmax_inplace(scores, L);
                float *dst = ctx + (size_t)i * units + hoff;
                memset(dst, 0, (size_t)dh * sizeof(float));
                for (uint32_t j = 0u; j < L; j++) {
                    const float pj = scores[j];
                    const float *vj = v_pre + (size_t)j * units + hoff;
                    for (uint32_t d = 0u; d < dh; d++) dst[d] += pj * vj[d];
                }
            }
        }
        rc = st3_gemm(&ca->o_w, ca->o_b, ctx, out_tq_d, Tq, n_threads);
    }
    free(Q); free(ctx); free(scores);
    return rc;
}

static int st3_conv1d_causal_im2col(const float *x_tc,
                                    uint32_t T,
                                    uint32_t C_in,
                                    uint32_t k,
                                    const st3_mat_t *w_oki,
                                    const float *b_opt,
                                    float *y_to,
                                    int n_threads) {
    const uint32_t kc = k * C_in;
    float *cols = (float *)st3_calloc_checked((size_t)T * kc, sizeof(float));
    if (!cols) return Q4_AUD_ERR_OOM;
    const int64_t pad_l = (int64_t)(k - 1u);
    const int64_t t_max = (int64_t)T - 1;
    for (uint32_t t = 0u; t < T; t++) {
        float *row = cols + (size_t)t * kc;
        for (uint32_t j = 0u; j < k; j++) {
            int64_t src_t = (int64_t)t + (int64_t)j - pad_l;
            if (src_t < 0) src_t = 0;
            if (src_t > t_max) src_t = t_max;
            memcpy(row + (size_t)j * C_in, x_tc + (size_t)src_t * C_in, (size_t)C_in * sizeof(float));
        }
    }
    int rc = st3_gemm(w_oki, b_opt, cols, y_to, T, n_threads);
    free(cols);
    return rc;
}

/* =========================================================================
 * 8. Multilingual UTF-8 + NFKD + Arabic/Tashkeel + 10 `<tag>` Normalizer
 * ========================================================================= */

static size_t st3_utf8_decode(const char *s, size_t len, uint32_t *out_cp) {
    if (len == 0u) return 0u;
    const uint8_t b0 = (uint8_t)s[0];
    if (b0 < 0x80u) {
        *out_cp = b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && len >= 2u) {
        const uint8_t b1 = (uint8_t)s[1];
        if ((b1 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
            if (cp >= 0x80u) { *out_cp = cp; return 2u; }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && len >= 3u) {
        const uint8_t b1 = (uint8_t)s[1];
        const uint8_t b2 = (uint8_t)s[2];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) |
                          ((uint32_t)(b1 & 0x3Fu) << 6)  |
                          (uint32_t)(b2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                *out_cp = cp;
                return 3u;
            }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && len >= 4u) {
        const uint8_t b1 = (uint8_t)s[1];
        const uint8_t b2 = (uint8_t)s[2];
        const uint8_t b3 = (uint8_t)s[3];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) |
                          ((uint32_t)(b1 & 0x3Fu) << 12) |
                          ((uint32_t)(b2 & 0x3Fu) << 6)  |
                          (uint32_t)(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                *out_cp = cp;
                return 4u;
            }
        }
    }
    *out_cp = 0xFFFDu;
    return 1u;
}

static size_t st3_utf8_encode(uint32_t cp, char out[4]) {
    if (cp < 0x80u) {
        out[0] = (char)cp;
        return 1u;
    }
    if (cp < 0x800u) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    if (cp <= 0x10FFFFu) {
        out[0] = (char)(0xF0u | (cp >> 18));
        out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (char)(0x80u | (cp & 0x3Fu));
        return 4u;
    }
    return 0u;
}

static bool st3_is_emoji(uint32_t cp) {
    return (cp >= 0x1F600u && cp <= 0x1F64Fu) ||
           (cp >= 0x1F300u && cp <= 0x1F5FFu) ||
           (cp >= 0x1F680u && cp <= 0x1F6FFu) ||
           (cp >= 0x1F700u && cp <= 0x1F77Fu) ||
           (cp >= 0x1F780u && cp <= 0x1F7FFu) ||
           (cp >= 0x1F800u && cp <= 0x1F8FFu) ||
           (cp >= 0x1F900u && cp <= 0x1F9FFu) ||
           (cp >= 0x1FA00u && cp <= 0x1FA6Fu) ||
           (cp >= 0x1FA70u && cp <= 0x1FAFFu) ||
           (cp >= 0x2600u  && cp <= 0x26FFu)  ||
           (cp >= 0x2700u  && cp <= 0x27BFu)  ||
           (cp >= 0x1F1E6u && cp <= 0x1F1FFu);
}

static bool st3_is_special_strip(uint32_t cp) {
    return cp == 0x2665u || cp == 0x2606u || cp == 0x2661u || cp == 0x00A9u || cp == '\\';
}

/* Exact NFKD decompositions required for Supertonic-3's 31-lang unicode_indexer:
 * - Arabic Hamza/Madda (CRITICAL: U+0622..U+0626 are -1 in Supertonic-3 indexer!)
 * - Hangul Syllables (algorithmic U+AC00..U+D7A3 -> L, V [, T] Jamo)
 * - Cyrillic (й/ё) & Latin-1 Supplement common composed chars (ä/ö/ü/é/è/ñ/ç/etc.) */
static size_t st3_nfkd_decompose(uint32_t cp, uint32_t out[4]) {
    /* Algorithmic Hangul syllable decomposition */
    if (cp >= 0xAC00u && cp <= 0xD7A3u) {
        const uint32_t s_idx = cp - 0xAC00u;
        const uint32_t l_idx = s_idx / 588u;
        const uint32_t v_idx = (s_idx % 588u) / 28u;
        const uint32_t t_idx = s_idx % 28u;
        out[0] = 0x1100u + l_idx;
        out[1] = 0x1161u + v_idx;
        if (t_idx > 0u) {
            out[2] = 0x11A7u + t_idx;
            return 3u;
        }
        return 2u;
    }
    switch (cp) {
        /* Arabic NFKD (verbatim verified against supertonic-3 unicode_indexer.json) */
        case 0x0622u: out[0] = 0x0627u; out[1] = 0x0653u; return 2u; /* آ */
        case 0x0623u: out[0] = 0x0627u; out[1] = 0x0654u; return 2u; /* أ */
        case 0x0624u: out[0] = 0x0648u; out[1] = 0x0654u; return 2u; /* ؤ */
        case 0x0625u: out[0] = 0x0627u; out[1] = 0x0655u; return 2u; /* إ */
        case 0x0626u: out[0] = 0x064Au; out[1] = 0x0654u; return 2u; /* ئ */
        case 0x06C2u: out[0] = 0x06C1u; out[1] = 0x0654u; return 2u; /* ۂ */
        case 0x06D3u: out[0] = 0x06D2u; out[1] = 0x0654u; return 2u; /* ۓ */
        /* Cyrillic */
        case 0x0401u: out[0] = 0x0415u; out[1] = 0x0308u; return 2u; /* Ё */
        case 0x0451u: out[0] = 0x0435u; out[1] = 0x0308u; return 2u; /* ё */
        case 0x0419u: out[0] = 0x0418u; out[1] = 0x0306u; return 2u; /* Й */
        case 0x0439u: out[0] = 0x0438u; out[1] = 0x0306u; return 2u; /* й */
        /* Latin-1 Supplement (German/French/Spanish/Portuguese/Nordic) */
        case 0x00C0u: out[0] = 'A'; out[1] = 0x0300u; return 2u;
        case 0x00C1u: out[0] = 'A'; out[1] = 0x0301u; return 2u;
        case 0x00C2u: out[0] = 'A'; out[1] = 0x0302u; return 2u;
        case 0x00C3u: out[0] = 'A'; out[1] = 0x0303u; return 2u;
        case 0x00C4u: out[0] = 'A'; out[1] = 0x0308u; return 2u;
        case 0x00C5u: out[0] = 'A'; out[1] = 0x030Au; return 2u;
        case 0x00C7u: out[0] = 'C'; out[1] = 0x0327u; return 2u;
        case 0x00C8u: out[0] = 'E'; out[1] = 0x0300u; return 2u;
        case 0x00C9u: out[0] = 'E'; out[1] = 0x0301u; return 2u;
        case 0x00CAu: out[0] = 'E'; out[1] = 0x0302u; return 2u;
        case 0x00CBu: out[0] = 'E'; out[1] = 0x0308u; return 2u;
        case 0x00CCu: out[0] = 'I'; out[1] = 0x0300u; return 2u;
        case 0x00CDu: out[0] = 'I'; out[1] = 0x0301u; return 2u;
        case 0x00CEu: out[0] = 'I'; out[1] = 0x0302u; return 2u;
        case 0x00CFu: out[0] = 'I'; out[1] = 0x0308u; return 2u;
        case 0x00D1u: out[0] = 'N'; out[1] = 0x0303u; return 2u;
        case 0x00D2u: out[0] = 'O'; out[1] = 0x0300u; return 2u;
        case 0x00D3u: out[0] = 'O'; out[1] = 0x0301u; return 2u;
        case 0x00D4u: out[0] = 'O'; out[1] = 0x0302u; return 2u;
        case 0x00D5u: out[0] = 'O'; out[1] = 0x0303u; return 2u;
        case 0x00D6u: out[0] = 'O'; out[1] = 0x0308u; return 2u;
        case 0x00D9u: out[0] = 'U'; out[1] = 0x0300u; return 2u;
        case 0x00DAu: out[0] = 'U'; out[1] = 0x0301u; return 2u;
        case 0x00DBu: out[0] = 'U'; out[1] = 0x0302u; return 2u;
        case 0x00DCu: out[0] = 'U'; out[1] = 0x0308u; return 2u;
        case 0x00E0u: out[0] = 'a'; out[1] = 0x0300u; return 2u;
        case 0x00E1u: out[0] = 'a'; out[1] = 0x0301u; return 2u;
        case 0x00E2u: out[0] = 'a'; out[1] = 0x0302u; return 2u;
        case 0x00E3u: out[0] = 'a'; out[1] = 0x0303u; return 2u;
        case 0x00E4u: out[0] = 'a'; out[1] = 0x0308u; return 2u;
        case 0x00E5u: out[0] = 'a'; out[1] = 0x030Au; return 2u;
        case 0x00E7u: out[0] = 'c'; out[1] = 0x0327u; return 2u;
        case 0x00E8u: out[0] = 'e'; out[1] = 0x0300u; return 2u;
        case 0x00E9u: out[0] = 'e'; out[1] = 0x0301u; return 2u;
        case 0x00EAu: out[0] = 'e'; out[1] = 0x0302u; return 2u;
        case 0x00EBu: out[0] = 'e'; out[1] = 0x0308u; return 2u;
        case 0x00ECu: out[0] = 'i'; out[1] = 0x0300u; return 2u;
        case 0x00EDu: out[0] = 'i'; out[1] = 0x0301u; return 2u;
        case 0x00EEu: out[0] = 'i'; out[1] = 0x0302u; return 2u;
        case 0x00EFu: out[0] = 'i'; out[1] = 0x0308u; return 2u;
        case 0x00F1u: out[0] = 'n'; out[1] = 0x0303u; return 2u;
        case 0x00F2u: out[0] = 'o'; out[1] = 0x0300u; return 2u;
        case 0x00F3u: out[0] = 'o'; out[1] = 0x0301u; return 2u;
        case 0x00F4u: out[0] = 'o'; out[1] = 0x0302u; return 2u;
        case 0x00F5u: out[0] = 'o'; out[1] = 0x0303u; return 2u;
        case 0x00F6u: out[0] = 'o'; out[1] = 0x0308u; return 2u;
        case 0x00F9u: out[0] = 'u'; out[1] = 0x0300u; return 2u;
        case 0x00FAu: out[0] = 'u'; out[1] = 0x0301u; return 2u;
        case 0x00FBu: out[0] = 'u'; out[1] = 0x0302u; return 2u;
        case 0x00FCu: out[0] = 'u'; out[1] = 0x0308u; return 2u;
        case 0x00A0u: out[0] = ' '; return 1u; /* NBSP */
        case 0x2026u: out[0] = '.'; out[1] = '.'; out[2] = '.'; return 3u; /* … */
        default: out[0] = cp; return 1u;
    }
}

static bool st3_is_ending_punct(uint32_t cp) {
    switch (cp) {
        case '.': case '!': case '?': case ';': case ':': case ',':
        case '\'': case '"': case ')': case ']': case '}':
        case 0x2026u: case 0x3002u: case 0x300Du: case 0x300Fu:
        case 0x3011u: case 0x3009u: case 0x300Bu: case 0x203Au: case 0x00BBu:
            return true;
        default:
            return false;
    }
}

bool q4_tts_supertonic3_is_lang_supported(const char *lang) {
    if (!lang || !lang[0]) return false;
    for (size_t i = 0u; i < 32u; i++) {
        if (strcmp(lang, k_st3_langs[i]) == 0) return true;
    }
    return false;
}

bool q4_tts_supertonic3_is_expr_tag_supported(const char *tag) {
    if (!tag || !tag[0]) return false;
    for (size_t i = 0u; i < Q4_ST3_NUM_EXPR_TAGS; i++) {
        if (strcmp(tag, k_st3_expr_tags[i]) == 0) return true;
    }
    return false;
}

typedef struct st3_cp_vec_s {
    uint32_t *data;
    size_t    len;
    size_t    cap;
} st3_cp_vec_t;

static bool st3_cp_push(st3_cp_vec_t *v, uint32_t cp) {
    if (v->len == v->cap) {
        size_t ncap = (v->cap == 0u) ? 256u : v->cap * 2u;
        if (ncap > 65536u) return false;
        uint32_t *nd = (uint32_t *)realloc(v->data, ncap * sizeof(uint32_t));
        if (!nd) return false;
        v->data = nd;
        v->cap = ncap;
    }
    v->data[v->len++] = cp;
    return true;
}

static bool st3_cp_push_ascii(st3_cp_vec_t *v, const char *s) {
    while (*s) {
        if (!st3_cp_push(v, (uint32_t)(uint8_t)(*s++))) return false;
    }
    return true;
}

int q4_tts_supertonic3_normalize_text(const char *utf8_in,
                                      const char *lang_opt,
                                      char *out_buf,
                                      size_t out_cap) {
    if (!utf8_in || !out_buf || out_cap < 8u) return Q4_AUD_ERR_ARG;
    const char *lang = (lang_opt && lang_opt[0]) ? lang_opt : "na";
    if (!q4_tts_supertonic3_is_lang_supported(lang)) return Q4_AUD_ERR_UNSUP;

    st3_cp_vec_t raw = { NULL, 0u, 0u };
    const size_t in_len = strlen(utf8_in);
    size_t pos = 0u;
    while (pos < in_len) {
        uint32_t cp = 0u;
        size_t adv = st3_utf8_decode(utf8_in + pos, in_len - pos, &cp);
        if (adv == 0u) break;
        pos += adv;
        uint32_t dec[4];
        size_t nd = st3_nfkd_decompose(cp, dec);
        for (size_t i = 0u; i < nd; i++) {
            uint32_t c = dec[i];
            if (st3_is_emoji(c) || st3_is_special_strip(c)) continue;
            /* Symbol normalization matching supertonic/core.py verbatim */
            if (c == 0x2013u || c == 0x2011u || c == 0x2014u) c = '-';
            else if (c == 0x00AFu || c == '_' || c == '[' || c == ']' ||
                     c == '|' || c == '/' || c == '#' || c == 0x2192u || c == 0x2190u) c = ' ';
            else if (c == 0x201Cu || c == 0x201Du) c = '"';
            else if (c == 0x2018u || c == 0x2019u || c == 0x00B4u || c == '`') c = '\'';
            else if (c == '@') {
                if (!st3_cp_push_ascii(&raw, " at ")) { free(raw.data); return Q4_AUD_ERR_OOM; }
                continue;
            }
            if (!st3_cp_push(&raw, c)) { free(raw.data); return Q4_AUD_ERR_OOM; }
        }
    }

    /* Expand e.g., / i.e., and fix punctuation spacing + duplicate quotes + whitespace */
    st3_cp_vec_t clean = { NULL, 0u, 0u };
    for (size_t i = 0u; i < raw.len; i++) {
        if (i + 5u <= raw.len &&
            raw.data[i] == 'e' && raw.data[i + 1u] == '.' &&
            raw.data[i + 2u] == 'g' && raw.data[i + 3u] == '.' && raw.data[i + 4u] == ',') {
            if (!st3_cp_push_ascii(&clean, "for example, ")) {
                free(raw.data); free(clean.data); return Q4_AUD_ERR_OOM;
            }
            i += 4u;
            continue;
        }
        if (i + 5u <= raw.len &&
            raw.data[i] == 'i' && raw.data[i + 1u] == '.' &&
            raw.data[i + 2u] == 'e' && raw.data[i + 3u] == '.' && raw.data[i + 4u] == ',') {
            if (!st3_cp_push_ascii(&clean, "that is, ")) {
                free(raw.data); free(clean.data); return Q4_AUD_ERR_OOM;
            }
            i += 4u;
            continue;
        }
        uint32_t c = raw.data[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') c = ' ';
        /* Collapse duplicate spaces */
        if (c == ' ' && (clean.len == 0u || clean.data[clean.len - 1u] == ' ')) continue;
        /* Strip space before , . ! ? ; : ' */
        if ((c == ',' || c == '.' || c == '!' || c == '?' || c == ';' || c == ':' || c == '\'') &&
            clean.len > 0u && clean.data[clean.len - 1u] == ' ') {
            clean.len--;
        }
        /* Collapse duplicate quotes */
        if ((c == '"' || c == '\'') && clean.len > 0u && clean.data[clean.len - 1u] == c) continue;
        if (!st3_cp_push(&clean, c)) {
            free(raw.data); free(clean.data); return Q4_AUD_ERR_OOM;
        }
    }
    while (clean.len > 0u && clean.data[clean.len - 1u] == ' ') clean.len--;
    if (clean.len == 0u || !st3_is_ending_punct(clean.data[clean.len - 1u])) {
        if (!st3_cp_push(&clean, '.')) {
            free(raw.data); free(clean.data); return Q4_AUD_ERR_OOM;
        }
    }

    /* Emit "<lang>" + UTF-8(clean) + "</lang>" */
    size_t wpos = 0u;
    int hlen = snprintf(out_buf, out_cap, "<%s>", lang);
    if (hlen < 0 || (size_t)hlen >= out_cap) {
        free(raw.data); free(clean.data); return Q4_AUD_ERR_ARG;
    }
    wpos = (size_t)hlen;
    for (size_t i = 0u; i < clean.len; i++) {
        char u8[4];
        size_t nb = st3_utf8_encode(clean.data[i], u8);
        if (wpos + nb + 8u >= out_cap) break;
        memcpy(out_buf + wpos, u8, nb);
        wpos += nb;
    }
    int tlen = snprintf(out_buf + wpos, out_cap - wpos, "</%s>", lang);
    free(raw.data);
    free(clean.data);
    if (tlen < 0 || wpos + (size_t)tlen >= out_cap) return Q4_AUD_ERR_ARG;
    return Q4_AUD_OK;
}

int q4_tts_supertonic3_encode_text(const q4_tts_st3_ctx_t *ctx,
                                   const char *utf8_in,
                                   const char *lang_opt,
                                   uint32_t *out_ids,
                                   size_t max_ids,
                                   size_t *out_len) {
    if (!ctx || !ctx->unicode_indexer || !utf8_in || !out_ids || max_ids == 0u || !out_len) {
        return Q4_AUD_ERR_ARG;
    }
    const size_t norm_cap = strlen(utf8_in) * 4u + 64u;
    char *norm = (char *)malloc(norm_cap);
    if (!norm) return Q4_AUD_ERR_OOM;
    int rc = q4_tts_supertonic3_normalize_text(utf8_in, lang_opt, norm, norm_cap);
    if (rc != Q4_AUD_OK) {
        free(norm);
        return rc;
    }
    const size_t nlen = strlen(norm);
    size_t pos = 0u;
    size_t n_out = 0u;
    while (pos < nlen && n_out < max_ids) {
        uint32_t cp = 0u;
        size_t adv = st3_utf8_decode(norm + pos, nlen - pos, &cp);
        if (adv == 0u) break;
        pos += adv;
        if (cp < ST3_INDEXER_LEN) {
            int16_t id = ctx->unicode_indexer[cp];
            if (id >= 0 && (uint32_t)id < ctx->vocab_size) {
                out_ids[n_out++] = (uint32_t)id;
            }
        }
    }
    free(norm);
    if (n_out == 0u) {
        int16_t dot = ctx->unicode_indexer[(uint32_t)'.'];
        out_ids[0] = (dot >= 0 && (uint32_t)dot < ctx->vocab_size) ? (uint32_t)dot : 0u;
        n_out = 1u;
    }
    *out_len = n_out;
    return Q4_AUD_OK;
}

/* =========================================================================
 * 9. Tensor Lookup, Loading & Fail-Closed Q4AU (`model_kind = 5`) Open
 * ========================================================================= */

static int st3_cmp_tensor_idx(const void *a, const void *b) {
    const st3_tensor_idx_t *ia = (const st3_tensor_idx_t *)a;
    const st3_tensor_idx_t *ib = (const st3_tensor_idx_t *)b;
    return strcmp(ia->te->name, ib->te->name);
}

static const q4_audio_tensor_entry_t *st3_find_tensor(const q4_tts_st3_ctx_t *ctx, const char *name) {
    if (!ctx || !ctx->sorted_idx || !name) return NULL;
    size_t lo = 0u;
    size_t hi = (size_t)ctx->hdr.n_tensors;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        int c = strcmp(ctx->sorted_idx[mid].te->name, name);
        if (c == 0) return ctx->sorted_idx[mid].te;
        if (c < 0) lo = mid + 1u;
        else hi = mid;
    }
    return NULL;
}

static bool st3_bind_mat(const q4_tts_st3_ctx_t *ctx, const char *name,
                         uint32_t exp_rows, uint32_t exp_cols, st3_mat_t *out) {
    const q4_audio_tensor_entry_t *te = st3_find_tensor(ctx, name);
    if (!te || te->n_dims != 2u || te->dims[0] != exp_rows || te->dims[1] != exp_cols) {
        return false;
    }
    out->data = ctx->map_base + te->data_off;
    out->qtype = te->qtype;
    out->rows = exp_rows;
    out->cols = exp_cols;
    return true;
}

static float *st3_load_f32_tensor(const q4_tts_st3_ctx_t *ctx, const char *name,
                                  uint32_t exp_ndims, const uint32_t *exp_dims) {
    const q4_audio_tensor_entry_t *te = st3_find_tensor(ctx, name);
    if (!te || te->n_dims != exp_ndims) return NULL;
    size_t outer = 1u;
    for (uint32_t i = 0u; i < exp_ndims; i++) {
        if (te->dims[i] != exp_dims[i]) return NULL;
        if (i + 1u < exp_ndims) {
            if (!st3_mul_size(outer, (size_t)exp_dims[i], &outer)) return NULL;
        }
    }
    const uint32_t inner = exp_dims[exp_ndims - 1u];
    size_t total = 0u;
    if (!st3_mul_size(outer, (size_t)inner, &total)) return NULL;
    float *buf = (float *)st3_calloc_checked(total, sizeof(float));
    if (!buf) return NULL;
    const size_t rstride = st3_row_stride(te->qtype, inner);
    const uint8_t *base = ctx->map_base + te->data_off;
    for (size_t r = 0u; r < outer; r++) {
        st3_dequant_row(base + r * rstride, te->qtype, inner, buf + r * inner);
    }
    for (size_t i = 0u; i < total; i++) {
        if (!isfinite(buf[i])) {
            free(buf);
            return NULL;
        }
    }
    return buf;
}

static bool st3_load_convnext(const q4_tts_st3_ctx_t *ctx, const char *pfx,
                              uint32_t dim, uint32_t inter, uint32_t k, uint32_t dil,
                              st3_convnext_w_t *out) {
    char nm[96];
    uint32_t d1[1] = { dim };
    uint32_t di[1] = { inter };
    uint32_t dck[2] = { dim, k };

    out->dim = dim;
    out->inter = inter;
    out->kernel_k = k;
    out->dilation = dil;

    snprintf(nm, sizeof(nm), "%s.dw.w", pfx);
    float *dw_ck = st3_load_f32_tensor(ctx, nm, 2u, dck);
    if (!dw_ck) return false;
    out->dw_kc = (float *)st3_calloc_checked((size_t)k * dim, sizeof(float));
    if (!out->dw_kc) { free(dw_ck); return false; }
    for (uint32_t c = 0u; c < dim; c++) {
        for (uint32_t j = 0u; j < k; j++) {
            out->dw_kc[(size_t)j * dim + c] = dw_ck[(size_t)c * k + j];
        }
    }
    free(dw_ck);

    snprintf(nm, sizeof(nm), "%s.dw.b", pfx);
    if (!(out->dw_b = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    snprintf(nm, sizeof(nm), "%s.norm.w", pfx);
    if (!(out->norm_w = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    snprintf(nm, sizeof(nm), "%s.norm.b", pfx);
    if (!(out->norm_b = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    snprintf(nm, sizeof(nm), "%s.pw1.w", pfx);
    if (!st3_bind_mat(ctx, nm, inter, dim, &out->pw1_w)) return false;
    snprintf(nm, sizeof(nm), "%s.pw1.b", pfx);
    if (!(out->pw1_b = st3_load_f32_tensor(ctx, nm, 1u, di))) return false;
    snprintf(nm, sizeof(nm), "%s.pw2.w", pfx);
    if (!st3_bind_mat(ctx, nm, dim, inter, &out->pw2_w)) return false;
    snprintf(nm, sizeof(nm), "%s.pw2.b", pfx);
    if (!(out->pw2_b = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    snprintf(nm, sizeof(nm), "%s.gamma", pfx);
    if (!(out->gamma = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    return true;
}

static void st3_free_convnext(st3_convnext_w_t *cn) {
    free(cn->dw_kc);  cn->dw_kc  = NULL;
    free(cn->dw_b);   cn->dw_b   = NULL;
    free(cn->norm_w); cn->norm_w = NULL;
    free(cn->norm_b); cn->norm_b = NULL;
    free(cn->pw1_b);  cn->pw1_b  = NULL;
    free(cn->pw2_b);  cn->pw2_b  = NULL;
    free(cn->gamma);  cn->gamma  = NULL;
}

static bool st3_load_rel_attn(const q4_tts_st3_ctx_t *ctx, const char *pfx,
                              uint32_t dim, uint32_t heads, uint32_t ffn, uint32_t win,
                              st3_rel_attn_w_t *out) {
    char nm[96];
    uint32_t d1[1] = { dim };
    uint32_t df[1] = { ffn };
    uint32_t dr[2] = { 2u * win + 1u, dim / heads };

    snprintf(nm, sizeof(nm), "%s.rel_k", pfx);
    if (!(out->rel_k = st3_load_f32_tensor(ctx, nm, 2u, dr))) return false;
    snprintf(nm, sizeof(nm), "%s.rel_v", pfx);
    if (!(out->rel_v = st3_load_f32_tensor(ctx, nm, 2u, dr))) return false;
    snprintf(nm, sizeof(nm), "%s.q.w", pfx); if (!st3_bind_mat(ctx, nm, dim, dim, &out->q_w)) return false;
    snprintf(nm, sizeof(nm), "%s.q.b", pfx); if (!(out->q_b = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    snprintf(nm, sizeof(nm), "%s.k.w", pfx); if (!st3_bind_mat(ctx, nm, dim, dim, &out->k_w)) return false;
    snprintf(nm, sizeof(nm), "%s.k.b", pfx); if (!(out->k_b = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    snprintf(nm, sizeof(nm), "%s.v.w", pfx); if (!st3_bind_mat(ctx, nm, dim, dim, &out->v_w)) return false;
    snprintf(nm, sizeof(nm), "%s.v.b", pfx); if (!(out->v_b = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    snprintf(nm, sizeof(nm), "%s.o.w", pfx); if (!st3_bind_mat(ctx, nm, dim, dim, &out->o_w)) return false;
    snprintf(nm, sizeof(nm), "%s.o.b", pfx); if (!(out->o_b = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    snprintf(nm, sizeof(nm), "%s.n1.w", pfx); if (!(out->n1_w = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    snprintf(nm, sizeof(nm), "%s.n1.b", pfx); if (!(out->n1_b = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    snprintf(nm, sizeof(nm), "%s.ff1.w", pfx); if (!st3_bind_mat(ctx, nm, ffn, dim, &out->ff1_w)) return false;
    snprintf(nm, sizeof(nm), "%s.ff1.b", pfx); if (!(out->ff1_b = st3_load_f32_tensor(ctx, nm, 1u, df))) return false;
    snprintf(nm, sizeof(nm), "%s.ff2.w", pfx); if (!st3_bind_mat(ctx, nm, dim, ffn, &out->ff2_w)) return false;
    snprintf(nm, sizeof(nm), "%s.ff2.b", pfx); if (!(out->ff2_b = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    snprintf(nm, sizeof(nm), "%s.n2.w", pfx); if (!(out->n2_w = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    snprintf(nm, sizeof(nm), "%s.n2.b", pfx); if (!(out->n2_b = st3_load_f32_tensor(ctx, nm, 1u, d1))) return false;
    return true;
}

static void st3_free_rel_attn(st3_rel_attn_w_t *ra) {
    free(ra->rel_k); ra->rel_k = NULL;
    free(ra->rel_v); ra->rel_v = NULL;
    free(ra->q_b);   ra->q_b   = NULL;
    free(ra->k_b);   ra->k_b   = NULL;
    free(ra->v_b);   ra->v_b   = NULL;
    free(ra->o_b);   ra->o_b   = NULL;
    free(ra->n1_w);  ra->n1_w  = NULL;
    free(ra->n1_b);  ra->n1_b  = NULL;
    free(ra->ff1_b); ra->ff1_b = NULL;
    free(ra->ff2_b); ra->ff2_b = NULL;
    free(ra->n2_w);  ra->n2_w  = NULL;
    free(ra->n2_b);  ra->n2_b  = NULL;
}

static bool st3_load_cross_attn(const q4_tts_st3_ctx_t *ctx, const char *pfx,
                                uint32_t q_in_d, uint32_t kv_in_d, uint32_t units, bool has_norm,
                                st3_cross_attn_w_t *out) {
    char nm[96];
    uint32_t du[1] = { units };
    uint32_t dq[1] = { q_in_d };

    snprintf(nm, sizeof(nm), "%s.q.w", pfx); if (!st3_bind_mat(ctx, nm, units, q_in_d, &out->q_w)) return false;
    snprintf(nm, sizeof(nm), "%s.q.b", pfx); if (!(out->q_b = st3_load_f32_tensor(ctx, nm, 1u, du))) return false;
    snprintf(nm, sizeof(nm), "%s.k.w", pfx); if (!st3_bind_mat(ctx, nm, units, kv_in_d, &out->k_w)) return false;
    snprintf(nm, sizeof(nm), "%s.k.b", pfx); if (!(out->k_b = st3_load_f32_tensor(ctx, nm, 1u, du))) return false;
    snprintf(nm, sizeof(nm), "%s.v.w", pfx); if (!st3_bind_mat(ctx, nm, units, kv_in_d, &out->v_w)) return false;
    snprintf(nm, sizeof(nm), "%s.v.b", pfx); if (!(out->v_b = st3_load_f32_tensor(ctx, nm, 1u, du))) return false;
    snprintf(nm, sizeof(nm), "%s.o.w", pfx); if (!st3_bind_mat(ctx, nm, q_in_d, units, &out->o_w)) return false;
    snprintf(nm, sizeof(nm), "%s.o.b", pfx); if (!(out->o_b = st3_load_f32_tensor(ctx, nm, 1u, dq))) return false;
    if (has_norm) {
        snprintf(nm, sizeof(nm), "%s.norm.w", pfx);
        if (!(out->norm_w = st3_load_f32_tensor(ctx, nm, 1u, dq))) return false;
        snprintf(nm, sizeof(nm), "%s.norm.b", pfx);
        if (!(out->norm_b = st3_load_f32_tensor(ctx, nm, 1u, dq))) return false;
    }
    return true;
}

static void st3_free_cross_attn(st3_cross_attn_w_t *ca) {
    free(ca->q_b);    ca->q_b    = NULL;
    free(ca->k_b);    ca->k_b    = NULL;
    free(ca->v_b);    ca->v_b    = NULL;
    free(ca->o_b);    ca->o_b    = NULL;
    free(ca->norm_w); ca->norm_w = NULL;
    free(ca->norm_b); ca->norm_b = NULL;
}

void q4_tts_supertonic3_close(q4_tts_st3_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->dp_sentence_token);
    for (uint32_t i = 0u; i < ST3_MAX_LAYERS; i++) st3_free_convnext(&ctx->dp_conv[i]);
    for (uint32_t i = 0u; i < ST3_MAX_LAYERS; i++) st3_free_rel_attn(&ctx->dp_attn[i]);
    free(ctx->dp_pred_fc0_b);
    free(ctx->dp_pred_fc1_b);

    for (uint32_t i = 0u; i < ST3_MAX_LAYERS; i++) st3_free_convnext(&ctx->te_conv[i]);
    for (uint32_t i = 0u; i < ST3_MAX_LAYERS; i++) st3_free_rel_attn(&ctx->te_attn[i]);
    free(ctx->te_style_key);
    st3_free_cross_attn(&ctx->te_spte_a1);
    st3_free_cross_attn(&ctx->te_spte_a2);
    free(ctx->te_spte_norm_w);
    free(ctx->te_spte_norm_b);

    free(ctx->ve_uncond_text);
    free(ctx->ve_uncond_skey);
    free(ctx->ve_uncond_sval);
    free(ctx->ve_time_fc0_b);
    free(ctx->ve_time_fc2_b);
    for (uint32_t b = 0u; b < ST3_MAX_BLOCKS; b++) {
        for (uint32_t ci = 0u; ci < ST3_MAX_LAYERS; ci++) st3_free_convnext(&ctx->ve_blocks[b].c0[ci]);
        free(ctx->ve_blocks[b].time_b);
        st3_free_convnext(&ctx->ve_blocks[b].c1);
        st3_free_cross_attn(&ctx->ve_blocks[b].tattn);
        st3_free_convnext(&ctx->ve_blocks[b].c2);
        st3_free_cross_attn(&ctx->ve_blocks[b].sattn);
    }
    for (uint32_t i = 0u; i < ST3_MAX_LAYERS; i++) st3_free_convnext(&ctx->ve_last[i]);

    free(ctx->voc_latent_mean);
    free(ctx->voc_latent_std);
    free(ctx->voc_embed_b);
    for (uint32_t i = 0u; i < ST3_MAX_LAYERS; i++) st3_free_convnext(&ctx->voc_conv[i]);
    free(ctx->voc_bn_w);
    free(ctx->voc_bn_b);
    free(ctx->voc_bn_mean);
    free(ctx->voc_bn_var);
    free(ctx->voc_head1_b);

    for (uint32_t i = 0u; i < ST3_MAX_VOICES; i++) {
        free(ctx->voices[i].ttl);
        free(ctx->voices[i].dp);
    }

    free(ctx->unicode_indexer);
    free(ctx->meta_json);
    free(ctx->sorted_idx);
    free(ctx->tensors);
    if (ctx->map_base) {
        if (ctx->is_mmap) munmap(ctx->map_base, ctx->file_size);
        else free(ctx->map_base);
    }
    if (ctx->fd >= 0) close(ctx->fd);
    free(ctx);
}

void q4_tts_supertonic3_advise_dontneed(q4_tts_st3_ctx_t *ctx) {
    if (!ctx || !ctx->is_mmap || !ctx->map_base || ctx->file_size == 0u) return;
#if defined(MADV_DONTNEED)
    (void)madvise(ctx->map_base, ctx->file_size, MADV_DONTNEED);
#endif
}

static bool st3_check_geom_bounds(const q4_tts_st3_ctx_t *ctx) {
    if (ctx->sample_rate < 8000u || ctx->sample_rate > 96000u) return false;
    if (ctx->base_chunk_size == 0u || ctx->base_chunk_size > 4096u) return false;
    if (ctx->chunk_compress_factor == 0u || ctx->chunk_compress_factor > 32u) return false;
    if (ctx->latent_dim == 0u || ctx->latent_dim > 256u) return false;
    if (ctx->normalizer_scale <= 0.0f || !isfinite(ctx->normalizer_scale)) return false;
    if (ctx->cfg_scale < 0.0f || ctx->cfg_scale > 20.0f || !isfinite(ctx->cfg_scale)) return false;
    if (ctx->default_steps == 0u || ctx->default_steps > Q4_ST3_MAX_STEPS) return false;
    if (!isfinite(ctx->default_speed) || ctx->default_speed < Q4_ST3_MIN_SPEED || ctx->default_speed > Q4_ST3_MAX_SPEED) return false;
    if (!isfinite(ctx->ve_rotary_base) || ctx->ve_rotary_base <= 1.0f) return false;
    if (!isfinite(ctx->ve_rotary_scale) || ctx->ve_rotary_scale <= 0.0f) return false;
    if (ctx->vocab_size == 0u || ctx->vocab_size > 65536u) return false;
    if (ctx->n_style_ttl == 0u || ctx->n_style_ttl > ST3_MAX_STYLE_TOKENS) return false;
    if (ctx->style_ttl_dim == 0u || ctx->style_ttl_dim > ST3_MAX_DIM) return false;
    if (ctx->n_style_dp == 0u || ctx->n_style_dp > ST3_MAX_STYLE_TOKENS) return false;
    if (ctx->style_dp_dim == 0u || ctx->style_dp_dim > ST3_MAX_DIM) return false;

    if (ctx->dp_dim == 0u || ctx->dp_dim > ST3_MAX_DIM) return false;
    if (ctx->dp_conv_layers == 0u || ctx->dp_conv_layers > ST3_MAX_LAYERS) return false;
    if (ctx->dp_conv_k == 0u || ctx->dp_conv_k > 31u || (ctx->dp_conv_k & 1u) == 0u) return false;
    if (ctx->dp_conv_inter == 0u || ctx->dp_conv_inter > ST3_MAX_INTER) return false;
    if (ctx->dp_attn_layers == 0u || ctx->dp_attn_layers > ST3_MAX_LAYERS) return false;
    if (ctx->dp_attn_heads == 0u || (ctx->dp_dim % ctx->dp_attn_heads) != 0u) return false;
    if (ctx->dp_attn_ffn == 0u || ctx->dp_attn_ffn > ST3_MAX_INTER) return false;
    if (ctx->dp_attn_rel_win == 0u || ctx->dp_attn_rel_win > 32u) return false;
    if (ctx->dp_pred_hdim == 0u || ctx->dp_pred_hdim > ST3_MAX_INTER) return false;

    if (ctx->te_dim == 0u || ctx->te_dim > ST3_MAX_DIM) return false;
    if (ctx->te_conv_layers == 0u || ctx->te_conv_layers > ST3_MAX_LAYERS) return false;
    if (ctx->te_conv_k == 0u || ctx->te_conv_k > 31u || (ctx->te_conv_k & 1u) == 0u) return false;
    if (ctx->te_conv_inter == 0u || ctx->te_conv_inter > ST3_MAX_INTER) return false;
    if (ctx->te_attn_layers == 0u || ctx->te_attn_layers > ST3_MAX_LAYERS) return false;
    if (ctx->te_attn_heads == 0u || (ctx->te_dim % ctx->te_attn_heads) != 0u) return false;
    if (ctx->te_attn_ffn == 0u || ctx->te_attn_ffn > ST3_MAX_INTER) return false;
    if (ctx->te_attn_rel_win == 0u || ctx->te_attn_rel_win > 32u) return false;
    if (ctx->te_spte_heads == 0u || ctx->te_spte_units == 0u ||
        ctx->te_spte_units != ctx->te_dim || (ctx->te_spte_units % ctx->te_spte_heads) != 0u) return false;

    if (ctx->ve_dim == 0u || ctx->ve_dim > ST3_MAX_DIM) return false;
    if (ctx->ve_time_dim < 2u || (ctx->ve_time_dim & 1u) != 0u || ctx->ve_time_dim > ST3_MAX_DIM) return false;
    if (ctx->ve_time_hdim == 0u || ctx->ve_time_hdim > ST3_MAX_INTER) return false;
    if (ctx->ve_n_blocks == 0u || ctx->ve_n_blocks > ST3_MAX_BLOCKS) return false;
    if (ctx->ve_c0_layers == 0u || ctx->ve_c0_layers > ST3_MAX_LAYERS) return false;
    if (ctx->ve_conv_k == 0u || ctx->ve_conv_k > 31u || (ctx->ve_conv_k & 1u) == 0u) return false;
    if (ctx->ve_conv_inter == 0u || ctx->ve_conv_inter > ST3_MAX_INTER) return false;
    if (ctx->ve_tattn_heads == 0u || ctx->ve_tattn_units == 0u ||
        (ctx->ve_tattn_units % ctx->ve_tattn_heads) != 0u ||
        ((ctx->ve_tattn_units / ctx->ve_tattn_heads) & 1u) != 0u) return false;
    if (ctx->ve_sattn_heads == 0u || ctx->ve_sattn_units == 0u ||
        (ctx->ve_sattn_units % ctx->ve_sattn_heads) != 0u) return false;
    if (ctx->ve_last_layers == 0u || ctx->ve_last_layers > ST3_MAX_LAYERS) return false;

    if (ctx->voc_dim == 0u || ctx->voc_dim > ST3_MAX_DIM) return false;
    if (ctx->voc_embed_k == 0u || ctx->voc_embed_k > 31u) return false;
    if (ctx->voc_conv_layers == 0u || ctx->voc_conv_layers > ST3_MAX_LAYERS) return false;
    if (ctx->voc_conv_k == 0u || ctx->voc_conv_k > 31u) return false;
    if (ctx->voc_conv_inter == 0u || ctx->voc_conv_inter > ST3_MAX_INTER) return false;
    if (ctx->voc_head1_k == 0u || ctx->voc_head1_k > 15u) return false;
    if (ctx->voc_head_hdim == 0u || ctx->voc_head_hdim > ST3_MAX_INTER) return false;
    return true;
}

typedef struct st3_span_s {
    uint64_t start;
    uint64_t end;
} st3_span_t;

static int st3_cmp_span(const void *a, const void *b) {
    const st3_span_t *sa = (const st3_span_t *)a;
    const st3_span_t *sb = (const st3_span_t *)b;
    if (sa->start < sb->start) return -1;
    if (sa->start > sb->start) return 1;
    if (sa->end < sb->end) return -1;
    if (sa->end > sb->end) return 1;
    return 0;
}

static bool st3_check_dilations(const uint32_t *dils, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) {
        if (dils[i] == 0u || dils[i] > 64u) return false;
    }
    return true;
}

int q4_tts_supertonic3_open(const char *q4aud_path,
                            bool verify_sha256,
                            int n_threads,
                            q4_tts_st3_ctx_t **out_ctx,
                            char *err_buf,
                            size_t err_cap) {
    if (out_ctx) *out_ctx = NULL;
    if (!q4aud_path || !q4aud_path[0] || !out_ctx) {
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: invalid arguments");
        return Q4_AUD_ERR_ARG;
    }

    int fd = open(q4aud_path, O_RDONLY);
    if (fd < 0) {
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: cannot open file");
        return Q4_AUD_ERR_IO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)Q4_AUD_HEADER_BYTES) {
        close(fd);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: file missing, non-regular, or < 128 B");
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
            st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: OOM");
            return Q4_AUD_ERR_OOM;
        }
        size_t got = 0u;
        while (got < fsz) {
            ssize_t r = read(fd, base + got, fsz - got);
            if (r <= 0) {
                free(base);
                close(fd);
                st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: read failed");
                return Q4_AUD_ERR_IO;
            }
            got += (size_t)r;
        }
    }

    q4_audio_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (hdr.magic[0] != Q4_AUD_MAGIC_0 || hdr.magic[1] != Q4_AUD_MAGIC_1 ||
        hdr.magic[2] != Q4_AUD_MAGIC_2 || hdr.magic[3] != Q4_AUD_MAGIC_3) {
        if (is_mmap) munmap(base, fsz); else free(base);
        close(fd);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: bad Q4AU magic");
        return Q4_AUD_ERR_FORMAT;
    }
    if (hdr.version != Q4_AUD_FORMAT_VERSION) {
        if (is_mmap) munmap(base, fsz); else free(base);
        close(fd);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: unsupported Q4AU version");
        return Q4_AUD_ERR_FORMAT;
    }
    if (hdr.model_kind != Q4_AUD_MODEL_SUPERTONIC3) {
        if (is_mmap) munmap(base, fsz); else free(base);
        close(fd);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: expected model_kind=5 (Supertonic-3)");
        return Q4_AUD_ERR_UNSUP;
    }
    if (hdr.reserved0 != 0u || hdr.n_tensors == 0u || hdr.n_tensors > Q4_AUD_MAX_TENSORS) {
        if (is_mmap) munmap(base, fsz); else free(base);
        close(fd);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: invalid header reserved0 or n_tensors");
        return Q4_AUD_ERR_FORMAT;
    }
    if (hdr.meta_json_len == 0u || hdr.meta_json_len > Q4_AUD_MAX_META_BYTES ||
        hdr.meta_json_off < (uint64_t)Q4_AUD_HEADER_BYTES ||
        hdr.meta_json_off > (uint64_t)fsz ||
        hdr.meta_json_len > (uint64_t)fsz - hdr.meta_json_off) {
        if (is_mmap) munmap(base, fsz); else free(base);
        close(fd);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: meta_json missing or out of bounds");
        return Q4_AUD_ERR_FORMAT;
    }
    if (hdr.vocab_len != (uint64_t)ST3_INDEXER_LEN * 2ULL ||
        hdr.vocab_off < (uint64_t)Q4_AUD_HEADER_BYTES ||
        hdr.vocab_off > (uint64_t)fsz ||
        hdr.vocab_len > (uint64_t)fsz - hdr.vocab_off) {
        if (is_mmap) munmap(base, fsz); else free(base);
        close(fd);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: unicode_indexer vocab blob invalid");
        return Q4_AUD_ERR_FORMAT;
    }
    const uint64_t tbl_bytes = (uint64_t)hdr.n_tensors * (uint64_t)Q4_AUD_TENSOR_ENTRY_SIZE;
    if (hdr.tensor_table_off < (uint64_t)Q4_AUD_HEADER_BYTES ||
        hdr.tensor_table_off > (uint64_t)fsz ||
        tbl_bytes > (uint64_t)fsz - hdr.tensor_table_off) {
        if (is_mmap) munmap(base, fsz); else free(base);
        close(fd);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: tensor table out of bounds");
        return Q4_AUD_ERR_FORMAT;
    }

    bool sha_ok = false;
    if (verify_sha256) {
        bool nonzero = false;
        for (int i = 0; i < 32; i++) {
            if (hdr.sha256[i] != 0u) { nonzero = true; break; }
        }
        if ((hdr.flags & Q4_AUD_FLAG_HAS_SHA256) == 0u || !nonzero) {
            if (is_mmap) munmap(base, fsz); else free(base);
            close(fd);
            st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: missing mandatory SHA-256 digest");
            return Q4_AUD_ERR_SHA256;
        }
        uint8_t digest[32];
        st3_sha256(base + Q4_AUD_HEADER_BYTES, fsz - Q4_AUD_HEADER_BYTES, digest);
        uint8_t diff = 0u;
        for (int i = 0; i < 32; i++) diff |= (uint8_t)(digest[i] ^ hdr.sha256[i]);
        if (diff != 0u) {
            if (is_mmap) munmap(base, fsz); else free(base);
            close(fd);
            st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: SHA-256 payload mismatch");
            return Q4_AUD_ERR_SHA256;
        }
        sha_ok = true;
    }

    q4_tts_st3_ctx_t *ctx = (q4_tts_st3_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        if (is_mmap) munmap(base, fsz); else free(base);
        close(fd);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: OOM");
        return Q4_AUD_ERR_OOM;
    }
    ctx->fd = fd;
    ctx->map_base = base;
    ctx->file_size = fsz;
    ctx->is_mmap = is_mmap;
    ctx->sha256_verified = sha_ok;
    ctx->hdr = hdr;
    ctx->n_threads = (n_threads > 0) ? (n_threads > ST3_MAX_THREADS ? ST3_MAX_THREADS : n_threads) : 1;
    atomic_init(&ctx->abort_requested, false);

    ctx->tensors = (q4_audio_tensor_entry_t *)calloc(hdr.n_tensors, sizeof(*ctx->tensors));
    ctx->sorted_idx = (st3_tensor_idx_t *)calloc(hdr.n_tensors, sizeof(*ctx->sorted_idx));
    ctx->meta_json = (char *)malloc((size_t)hdr.meta_json_len + 1u);
    ctx->unicode_indexer = (int16_t *)malloc(ST3_INDEXER_LEN * sizeof(int16_t));
    if (!ctx->tensors || !ctx->sorted_idx || !ctx->meta_json || !ctx->unicode_indexer) {
        q4_tts_supertonic3_close(ctx);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: OOM allocating tables");
        return Q4_AUD_ERR_OOM;
    }

    memcpy(ctx->meta_json, base + hdr.meta_json_off, (size_t)hdr.meta_json_len);
    ctx->meta_json[hdr.meta_json_len] = '\0';
    memcpy(ctx->unicode_indexer, base + hdr.vocab_off, ST3_INDEXER_LEN * sizeof(int16_t));

    /* Validate every tensor entry strictly (bounds, alignment, size, NUL-name, uniqueness) */
    memcpy(ctx->tensors, base + hdr.tensor_table_off, (size_t)tbl_bytes);
    for (uint32_t i = 0u; i < hdr.n_tensors; i++) {
        const q4_audio_tensor_entry_t *te = &ctx->tensors[i];
        if (te->name[0] == '\0' || te->name[63] != '\0') {
            q4_tts_supertonic3_close(ctx);
            st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: invalid tensor name");
            return Q4_AUD_ERR_FORMAT;
        }
        if (te->qtype > (uint32_t)Q4_AUD_QT_BF16 || te->n_dims == 0u || te->n_dims > 4u) {
            q4_tts_supertonic3_close(ctx);
            st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: invalid tensor qtype or n_dims");
            return Q4_AUD_ERR_FORMAT;
        }
        if (te->data_off < (uint64_t)Q4_AUD_HEADER_BYTES || (te->data_off & 63ULL) != 0ULL) {
            q4_tts_supertonic3_close(ctx);
            st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: misaligned tensor offset");
            return Q4_AUD_ERR_FORMAT;
        }
        const size_t exp_b = st3_expected_bytes(te->qtype, te->n_dims, te->dims);
        if (exp_b == 0u || te->byte_size != (uint64_t)exp_b ||
            te->data_off > (uint64_t)fsz || te->byte_size > (uint64_t)fsz - te->data_off) {
            q4_tts_supertonic3_close(ctx);
            st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: tensor payload bounds/size mismatch");
            return Q4_AUD_ERR_FORMAT;
        }
        ctx->sorted_idx[i].te = te;
    }
    qsort(ctx->sorted_idx, hdr.n_tensors, sizeof(*ctx->sorted_idx), st3_cmp_tensor_idx);
    for (uint32_t i = 1u; i < hdr.n_tensors; i++) {
        if (strcmp(ctx->sorted_idx[i - 1u].te->name, ctx->sorted_idx[i].te->name) == 0) {
            q4_tts_supertonic3_close(ctx);
            st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: duplicate tensor name");
            return Q4_AUD_ERR_FORMAT;
        }
    }

    /* Fail-closed non-overlapping span verification across header/meta/vocab/table/tensors */
    {
        const size_t n_spans = (size_t)hdr.n_tensors + 4u;
        st3_span_t *spans = (st3_span_t *)st3_calloc_checked(n_spans, sizeof(*spans));
        if (!spans) {
            q4_tts_supertonic3_close(ctx);
            st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: OOM verifying spans");
            return Q4_AUD_ERR_OOM;
        }
        spans[0] = (st3_span_t){ 0ULL, (uint64_t)Q4_AUD_HEADER_BYTES };
        spans[1] = (st3_span_t){ hdr.meta_json_off, hdr.meta_json_off + hdr.meta_json_len };
        spans[2] = (st3_span_t){ hdr.vocab_off, hdr.vocab_off + hdr.vocab_len };
        spans[3] = (st3_span_t){ hdr.tensor_table_off, hdr.tensor_table_off + tbl_bytes };
        for (uint32_t i = 0u; i < hdr.n_tensors; i++) {
            spans[4u + i] = (st3_span_t){
                ctx->tensors[i].data_off,
                ctx->tensors[i].data_off + ctx->tensors[i].byte_size
            };
        }
        qsort(spans, n_spans, sizeof(*spans), st3_cmp_span);
        bool overlap = false;
        for (size_t i = 1u; i < n_spans; i++) {
            if (spans[i - 1u].end > spans[i].start) {
                overlap = true;
                break;
            }
        }
        free(spans);
        if (overlap) {
            q4_tts_supertonic3_close(ctx);
            st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: overlapping container spans");
            return Q4_AUD_ERR_FORMAT;
        }
    }

    /* Parse metadata JSON & enforce BigScience Open RAIL-M notice */
    const char *mj = ctx->meta_json;
    if (!st3_json_get_str(mj, "model_id", ctx->model_name, sizeof(ctx->model_name))) {
        snprintf(ctx->model_name, sizeof(ctx->model_name), "supertone-oss-archive/supertonic-3");
    }
    char lic_buf[64] = { 0 };
    if (!st3_json_get_str(mj, "license", lic_buf, sizeof(lic_buf)) ||
        strcmp(lic_buf, "BigScience-Open-RAIL-M") != 0 ||
        !st3_json_get_str(mj, "open_rail_m_notice", ctx->license_notice, sizeof(ctx->license_notice)) ||
        ctx->license_notice[0] == '\0') {
        q4_tts_supertonic3_close(ctx);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: missing Open RAIL-M license/notice metadata");
        return Q4_AUD_ERR_FORMAT;
    }
    ctx->has_open_rail_m_notice = true;

    ctx->sample_rate = hdr.sample_rate;
    ctx->base_chunk_size = 512u;
    ctx->chunk_compress_factor = 6u;
    ctx->latent_dim = 24u;
    ctx->normalizer_scale = 0.25f;
    ctx->cfg_scale = 3.0f;
    ctx->default_steps = Q4_ST3_DEFAULT_STEPS;
    ctx->default_speed = Q4_ST3_DEFAULT_SPEED;
    ctx->vocab_size = 8322u;
    ctx->n_style_ttl = 50u;
    ctx->style_ttl_dim = 256u;
    ctx->n_style_dp = 8u;
    ctx->style_dp_dim = 16u;
    ctx->ve_rotary_base = 10000.0f;
    ctx->ve_rotary_scale = 10.0f;

    (void)st3_json_get_u32(mj, "sample_rate", &ctx->sample_rate);
    (void)st3_json_get_u32(mj, "base_chunk_size", &ctx->base_chunk_size);
    (void)st3_json_get_u32(mj, "chunk_compress_factor", &ctx->chunk_compress_factor);
    (void)st3_json_get_u32(mj, "latent_dim", &ctx->latent_dim);
    (void)st3_json_get_f32(mj, "normalizer_scale", &ctx->normalizer_scale);
    (void)st3_json_get_f32(mj, "cfg_scale", &ctx->cfg_scale);
    (void)st3_json_get_u32(mj, "default_steps", &ctx->default_steps);
    (void)st3_json_get_f32(mj, "default_speed", &ctx->default_speed);
    (void)st3_json_get_u32(mj, "vocab_size", &ctx->vocab_size);
    (void)st3_json_get_u32(mj, "n_style_ttl", &ctx->n_style_ttl);
    (void)st3_json_get_u32(mj, "style_ttl_dim", &ctx->style_ttl_dim);
    (void)st3_json_get_u32(mj, "n_style_dp", &ctx->n_style_dp);
    (void)st3_json_get_u32(mj, "style_dp_dim", &ctx->style_dp_dim);

    bool ok = true;
    ok &= st3_json_get_u32(mj, "dp_dim", &ctx->dp_dim);
    ok &= st3_json_get_u32(mj, "dp_conv_layers", &ctx->dp_conv_layers);
    ok &= st3_json_get_u32(mj, "dp_conv_k", &ctx->dp_conv_k);
    ok &= st3_json_get_u32(mj, "dp_conv_inter", &ctx->dp_conv_inter);
    ok &= st3_json_get_u32(mj, "dp_attn_layers", &ctx->dp_attn_layers);
    ok &= st3_json_get_u32(mj, "dp_attn_heads", &ctx->dp_attn_heads);
    ok &= st3_json_get_u32(mj, "dp_attn_ffn", &ctx->dp_attn_ffn);
    ok &= st3_json_get_u32(mj, "dp_attn_rel_window", &ctx->dp_attn_rel_win);
    ok &= st3_json_get_u32(mj, "dp_pred_hdim", &ctx->dp_pred_hdim);

    ok &= st3_json_get_u32(mj, "te_dim", &ctx->te_dim);
    ok &= st3_json_get_u32(mj, "te_conv_layers", &ctx->te_conv_layers);
    ok &= st3_json_get_u32(mj, "te_conv_k", &ctx->te_conv_k);
    ok &= st3_json_get_u32(mj, "te_conv_inter", &ctx->te_conv_inter);
    ok &= st3_json_get_u32(mj, "te_attn_layers", &ctx->te_attn_layers);
    ok &= st3_json_get_u32(mj, "te_attn_heads", &ctx->te_attn_heads);
    ok &= st3_json_get_u32(mj, "te_attn_ffn", &ctx->te_attn_ffn);
    ok &= st3_json_get_u32(mj, "te_attn_rel_window", &ctx->te_attn_rel_win);
    ok &= st3_json_get_u32(mj, "te_spte_heads", &ctx->te_spte_heads);
    ok &= st3_json_get_u32(mj, "te_spte_units", &ctx->te_spte_units);

    ok &= st3_json_get_u32(mj, "ve_dim", &ctx->ve_dim);
    ok &= st3_json_get_u32(mj, "ve_time_dim", &ctx->ve_time_dim);
    ok &= st3_json_get_u32(mj, "ve_time_hdim", &ctx->ve_time_hdim);
    ok &= st3_json_get_u32(mj, "ve_n_blocks", &ctx->ve_n_blocks);
    ok &= st3_json_get_u32(mj, "ve_c0_layers", &ctx->ve_c0_layers);
    ok &= st3_json_get_u32(mj, "ve_conv_k", &ctx->ve_conv_k);
    ok &= st3_json_get_u32(mj, "ve_conv_inter", &ctx->ve_conv_inter);
    ok &= st3_json_get_u32(mj, "ve_tattn_heads", &ctx->ve_tattn_heads);
    ok &= st3_json_get_u32(mj, "ve_tattn_units", &ctx->ve_tattn_units);
    (void)st3_json_get_f32(mj, "ve_tattn_rotary_base", &ctx->ve_rotary_base);
    (void)st3_json_get_f32(mj, "ve_tattn_rotary_scale", &ctx->ve_rotary_scale);
    ok &= st3_json_get_u32(mj, "ve_sattn_heads", &ctx->ve_sattn_heads);
    ok &= st3_json_get_u32(mj, "ve_sattn_units", &ctx->ve_sattn_units);
    ok &= st3_json_get_u32(mj, "ve_last_layers", &ctx->ve_last_layers);

    ok &= st3_json_get_u32(mj, "voc_dim", &ctx->voc_dim);
    ok &= st3_json_get_u32(mj, "voc_embed_k", &ctx->voc_embed_k);
    ok &= st3_json_get_u32(mj, "voc_conv_layers", &ctx->voc_conv_layers);
    ok &= st3_json_get_u32(mj, "voc_conv_k", &ctx->voc_conv_k);
    ok &= st3_json_get_u32(mj, "voc_conv_inter", &ctx->voc_conv_inter);
    ok &= st3_json_get_u32(mj, "voc_head1_k", &ctx->voc_head1_k);
    ok &= st3_json_get_u32(mj, "voc_head_hdim", &ctx->voc_head_hdim);

    if (!ok || !st3_check_geom_bounds(ctx)) {
        q4_tts_supertonic3_close(ctx);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: invalid or out-of-bounds architecture geometry");
        return Q4_AUD_ERR_FORMAT;
    }

    if (st3_json_get_u32_array(mj, "dp_conv_dilations", ctx->dp_conv_dil, ST3_MAX_LAYERS) != ctx->dp_conv_layers ||
        st3_json_get_u32_array(mj, "te_conv_dilations", ctx->te_conv_dil, ST3_MAX_LAYERS) != ctx->te_conv_layers ||
        st3_json_get_u32_array(mj, "ve_c0_dilations", ctx->ve_c0_dil, ST3_MAX_LAYERS) != ctx->ve_c0_layers ||
        st3_json_get_u32_array(mj, "ve_last_dilations", ctx->ve_last_dil, ST3_MAX_LAYERS) != ctx->ve_last_layers ||
        st3_json_get_u32_array(mj, "voc_conv_dilations", ctx->voc_conv_dil, ST3_MAX_LAYERS) != ctx->voc_conv_layers ||
        !st3_check_dilations(ctx->dp_conv_dil, ctx->dp_conv_layers) ||
        !st3_check_dilations(ctx->te_conv_dil, ctx->te_conv_layers) ||
        !st3_check_dilations(ctx->ve_c0_dil, ctx->ve_c0_layers) ||
        !st3_check_dilations(ctx->ve_last_dil, ctx->ve_last_layers) ||
        !st3_check_dilations(ctx->voc_conv_dil, ctx->voc_conv_layers)) {
        q4_tts_supertonic3_close(ctx);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: invalid dilation arrays in metadata");
        return Q4_AUD_ERR_FORMAT;
    }

    /* Bind & validate all weight tensors fail-closed */
    char pfx[64];
    uint32_t d1[1], d2[2];
    bool w_ok = true;

    /* 1. Duration Predictor */
    d1[0] = ctx->dp_dim;
    w_ok &= ((ctx->dp_sentence_token = st3_load_f32_tensor(ctx, "dp.sentence_token", 1u, d1)) != NULL);
    w_ok &= st3_bind_mat(ctx, "dp.char_emb.weight", ctx->vocab_size, ctx->dp_dim, &ctx->dp_char_emb);
    for (uint32_t i = 0u; i < ctx->dp_conv_layers && w_ok; i++) {
        snprintf(pfx, sizeof(pfx), "dp.conv.%u", i);
        w_ok &= st3_load_convnext(ctx, pfx, ctx->dp_dim, ctx->dp_conv_inter, ctx->dp_conv_k, ctx->dp_conv_dil[i], &ctx->dp_conv[i]);
    }
    for (uint32_t i = 0u; i < ctx->dp_attn_layers && w_ok; i++) {
        snprintf(pfx, sizeof(pfx), "dp.attn.%u", i);
        w_ok &= st3_load_rel_attn(ctx, pfx, ctx->dp_dim, ctx->dp_attn_heads, ctx->dp_attn_ffn, ctx->dp_attn_rel_win, &ctx->dp_attn[i]);
    }
    w_ok &= st3_bind_mat(ctx, "dp.proj_out.w", ctx->dp_dim, ctx->dp_dim, &ctx->dp_proj_out);
    w_ok &= st3_bind_mat(ctx, "dp.pred.fc0.w", ctx->dp_pred_hdim, ctx->dp_dim + ctx->n_style_dp * ctx->style_dp_dim, &ctx->dp_pred_fc0);
    d1[0] = ctx->dp_pred_hdim;
    w_ok &= ((ctx->dp_pred_fc0_b = st3_load_f32_tensor(ctx, "dp.pred.fc0.b", 1u, d1)) != NULL);
    d1[0] = 1u;
    float *dp_prelu_p = st3_load_f32_tensor(ctx, "dp.pred.prelu", 1u, d1);
    if (dp_prelu_p) { ctx->dp_pred_prelu = dp_prelu_p[0]; free(dp_prelu_p); } else { w_ok = false; }
    w_ok &= st3_bind_mat(ctx, "dp.pred.fc1.w", 1u, ctx->dp_pred_hdim, &ctx->dp_pred_fc1);
    w_ok &= ((ctx->dp_pred_fc1_b = st3_load_f32_tensor(ctx, "dp.pred.fc1.b", 1u, d1)) != NULL);

    /* 2. Text Encoder + SPTE */
    w_ok &= st3_bind_mat(ctx, "te.char_emb.weight", ctx->vocab_size, ctx->te_dim, &ctx->te_char_emb);
    for (uint32_t i = 0u; i < ctx->te_conv_layers && w_ok; i++) {
        snprintf(pfx, sizeof(pfx), "te.conv.%u", i);
        w_ok &= st3_load_convnext(ctx, pfx, ctx->te_dim, ctx->te_conv_inter, ctx->te_conv_k, ctx->te_conv_dil[i], &ctx->te_conv[i]);
    }
    for (uint32_t i = 0u; i < ctx->te_attn_layers && w_ok; i++) {
        snprintf(pfx, sizeof(pfx), "te.attn.%u", i);
        w_ok &= st3_load_rel_attn(ctx, pfx, ctx->te_dim, ctx->te_attn_heads, ctx->te_attn_ffn, ctx->te_attn_rel_win, &ctx->te_attn[i]);
    }
    d2[0] = ctx->n_style_ttl; d2[1] = ctx->style_ttl_dim;
    w_ok &= ((ctx->te_style_key = st3_load_f32_tensor(ctx, "te.style_key", 2u, d2)) != NULL);
    w_ok &= st3_load_cross_attn(ctx, "te.spte.a1", ctx->te_dim, ctx->style_ttl_dim, ctx->te_spte_units, false, &ctx->te_spte_a1);
    w_ok &= st3_load_cross_attn(ctx, "te.spte.a2", ctx->te_dim, ctx->style_ttl_dim, ctx->te_spte_units, false, &ctx->te_spte_a2);
    d1[0] = ctx->te_dim;
    w_ok &= ((ctx->te_spte_norm_w = st3_load_f32_tensor(ctx, "te.spte.norm.w", 1u, d1)) != NULL);
    w_ok &= ((ctx->te_spte_norm_b = st3_load_f32_tensor(ctx, "te.spte.norm.b", 1u, d1)) != NULL);

    /* 3. Vector Estimator */
    const uint32_t c_lat = ctx->latent_dim * ctx->chunk_compress_factor;
    d1[0] = ctx->te_dim;
    w_ok &= ((ctx->ve_uncond_text = st3_load_f32_tensor(ctx, "ve.uncond.text", 1u, d1)) != NULL);
    d2[0] = ctx->n_style_ttl; d2[1] = ctx->style_ttl_dim;
    w_ok &= ((ctx->ve_uncond_skey = st3_load_f32_tensor(ctx, "ve.uncond.skey", 2u, d2)) != NULL);
    w_ok &= ((ctx->ve_uncond_sval = st3_load_f32_tensor(ctx, "ve.uncond.sval", 2u, d2)) != NULL);
    w_ok &= st3_bind_mat(ctx, "ve.proj_in.w", ctx->ve_dim, c_lat, &ctx->ve_proj_in);
    w_ok &= st3_bind_mat(ctx, "ve.time.fc0.w", ctx->ve_time_hdim, ctx->ve_time_dim, &ctx->ve_time_fc0);
    d1[0] = ctx->ve_time_hdim;
    w_ok &= ((ctx->ve_time_fc0_b = st3_load_f32_tensor(ctx, "ve.time.fc0.b", 1u, d1)) != NULL);
    w_ok &= st3_bind_mat(ctx, "ve.time.fc2.w", ctx->ve_time_dim, ctx->ve_time_hdim, &ctx->ve_time_fc2);
    d1[0] = ctx->ve_time_dim;
    w_ok &= ((ctx->ve_time_fc2_b = st3_load_f32_tensor(ctx, "ve.time.fc2.b", 1u, d1)) != NULL);

    for (uint32_t b = 0u; b < ctx->ve_n_blocks && w_ok; b++) {
        st3_ve_block_w_t *B = &ctx->ve_blocks[b];
        B->n_c0 = ctx->ve_c0_layers;
        for (uint32_t ci = 0u; ci < ctx->ve_c0_layers && w_ok; ci++) {
            snprintf(pfx, sizeof(pfx), "ve.b%u.c0.%u", b, ci);
            w_ok &= st3_load_convnext(ctx, pfx, ctx->ve_dim, ctx->ve_conv_inter, ctx->ve_conv_k, ctx->ve_c0_dil[ci], &B->c0[ci]);
        }
        snprintf(pfx, sizeof(pfx), "ve.b%u.time.w", b);
        w_ok &= st3_bind_mat(ctx, pfx, ctx->ve_dim, ctx->ve_time_dim, &B->time_w);
        snprintf(pfx, sizeof(pfx), "ve.b%u.time.b", b);
        d1[0] = ctx->ve_dim;
        w_ok &= ((B->time_b = st3_load_f32_tensor(ctx, pfx, 1u, d1)) != NULL);
        snprintf(pfx, sizeof(pfx), "ve.b%u.c1", b);
        w_ok &= st3_load_convnext(ctx, pfx, ctx->ve_dim, ctx->ve_conv_inter, ctx->ve_conv_k, 1u, &B->c1);
        snprintf(pfx, sizeof(pfx), "ve.b%u.tattn", b);
        w_ok &= st3_load_cross_attn(ctx, pfx, ctx->ve_dim, ctx->te_dim, ctx->ve_tattn_units, true, &B->tattn);
        snprintf(pfx, sizeof(pfx), "ve.b%u.c2", b);
        w_ok &= st3_load_convnext(ctx, pfx, ctx->ve_dim, ctx->ve_conv_inter, ctx->ve_conv_k, 1u, &B->c2);
        snprintf(pfx, sizeof(pfx), "ve.b%u.sattn", b);
        w_ok &= st3_load_cross_attn(ctx, pfx, ctx->ve_dim, ctx->style_ttl_dim, ctx->ve_sattn_units, true, &B->sattn);
    }
    for (uint32_t li = 0u; li < ctx->ve_last_layers && w_ok; li++) {
        snprintf(pfx, sizeof(pfx), "ve.last.%u", li);
        w_ok &= st3_load_convnext(ctx, pfx, ctx->ve_dim, ctx->ve_conv_inter, ctx->ve_conv_k, ctx->ve_last_dil[li], &ctx->ve_last[li]);
    }
    w_ok &= st3_bind_mat(ctx, "ve.proj_out.w", c_lat, ctx->ve_dim, &ctx->ve_proj_out);

    /* 4. Vocoder */
    d1[0] = ctx->latent_dim;
    w_ok &= ((ctx->voc_latent_mean = st3_load_f32_tensor(ctx, "voc.latent_mean", 1u, d1)) != NULL);
    w_ok &= ((ctx->voc_latent_std = st3_load_f32_tensor(ctx, "voc.latent_std", 1u, d1)) != NULL);
    w_ok &= st3_bind_mat(ctx, "voc.embed.w", ctx->voc_dim, ctx->voc_embed_k * ctx->latent_dim, &ctx->voc_embed_w);
    d1[0] = ctx->voc_dim;
    w_ok &= ((ctx->voc_embed_b = st3_load_f32_tensor(ctx, "voc.embed.b", 1u, d1)) != NULL);
    for (uint32_t i = 0u; i < ctx->voc_conv_layers && w_ok; i++) {
        snprintf(pfx, sizeof(pfx), "voc.conv.%u", i);
        w_ok &= st3_load_convnext(ctx, pfx, ctx->voc_dim, ctx->voc_conv_inter, ctx->voc_conv_k, ctx->voc_conv_dil[i], &ctx->voc_conv[i]);
    }
    w_ok &= ((ctx->voc_bn_w = st3_load_f32_tensor(ctx, "voc.bn.w", 1u, d1)) != NULL);
    w_ok &= ((ctx->voc_bn_b = st3_load_f32_tensor(ctx, "voc.bn.b", 1u, d1)) != NULL);
    w_ok &= ((ctx->voc_bn_mean = st3_load_f32_tensor(ctx, "voc.bn.mean", 1u, d1)) != NULL);
    w_ok &= ((ctx->voc_bn_var = st3_load_f32_tensor(ctx, "voc.bn.var", 1u, d1)) != NULL);
    if (ctx->voc_bn_var) {
        for (uint32_t c = 0u; c < ctx->voc_dim; c++) {
            if (ctx->voc_bn_var[c] < 0.0f) { w_ok = false; break; }
        }
    }
    w_ok &= st3_bind_mat(ctx, "voc.head1.w", ctx->voc_head_hdim, ctx->voc_head1_k * ctx->voc_dim, &ctx->voc_head1_w);
    d1[0] = ctx->voc_head_hdim;
    w_ok &= ((ctx->voc_head1_b = st3_load_f32_tensor(ctx, "voc.head1.b", 1u, d1)) != NULL);
    d1[0] = 1u;
    float *voc_prelu_p = st3_load_f32_tensor(ctx, "voc.head_prelu", 1u, d1);
    if (voc_prelu_p) { ctx->voc_head_prelu = voc_prelu_p[0]; free(voc_prelu_p); } else { w_ok = false; }
    w_ok &= st3_bind_mat(ctx, "voc.head2.w", ctx->base_chunk_size, ctx->voc_head_hdim, &ctx->voc_head2_w);

    /* 5. Load available preset voices (`M1..M5`, `F1..F5`) */
    static const char *const k_preset_voices[Q4_ST3_NUM_VOICES] = {
        "M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"
    };
    uint32_t d_ttl[2] = { ctx->n_style_ttl, ctx->style_ttl_dim };
    uint32_t d_dp[2] = { ctx->n_style_dp, ctx->style_dp_dim };
    ctx->n_voices = 0u;
    for (uint32_t vi = 0u; vi < Q4_ST3_NUM_VOICES && w_ok; vi++) {
        char nm_ttl[64], nm_dp[64];
        snprintf(nm_ttl, sizeof(nm_ttl), "style.%s.ttl", k_preset_voices[vi]);
        snprintf(nm_dp, sizeof(nm_dp), "style.%s.dp", k_preset_voices[vi]);
        if (st3_find_tensor(ctx, nm_ttl) && st3_find_tensor(ctx, nm_dp)) {
            st3_voice_t *v = &ctx->voices[ctx->n_voices];
            snprintf(v->name, sizeof(v->name), "%s", k_preset_voices[vi]);
            v->ttl = st3_load_f32_tensor(ctx, nm_ttl, 2u, d_ttl);
            v->dp  = st3_load_f32_tensor(ctx, nm_dp, 2u, d_dp);
            if (!v->ttl || !v->dp) { w_ok = false; break; }
            ctx->n_voices++;
        }
    }
    if (!w_ok || ctx->n_voices == 0u) {
        q4_tts_supertonic3_close(ctx);
        st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: missing or mismatched Supertonic-3 tensors");
        return Q4_AUD_ERR_FORMAT;
    }

    *out_ctx = ctx;
    return Q4_AUD_OK;
}

/* =========================================================================
 * 10. Introspection & Abort Helpers
 * ========================================================================= */

void q4_tts_supertonic3_default_params(q4_tts_st3_params_t *out_params) {
    if (!out_params) return;
    out_params->voice = "M1";
    out_params->lang = "na";
    out_params->speed = Q4_ST3_DEFAULT_SPEED;
    out_params->steps = Q4_ST3_DEFAULT_STEPS;
    out_params->seed = 0ULL;
    out_params->target_sample_rate = 0u;
    out_params->silence_sec = Q4_ST3_DEFAULT_SILENCE_S;
}

bool q4_tts_supertonic3_get_geom(const q4_tts_st3_ctx_t *ctx, q4_tts_st3_geom_t *out_geom) {
    if (!ctx || !out_geom) return false;
    out_geom->sample_rate = ctx->sample_rate;
    out_geom->base_chunk_size = ctx->base_chunk_size;
    out_geom->chunk_compress_factor = ctx->chunk_compress_factor;
    out_geom->latent_dim = ctx->latent_dim;
    out_geom->vocab_size = ctx->vocab_size;
    out_geom->dp_dim = ctx->dp_dim;
    out_geom->te_dim = ctx->te_dim;
    out_geom->ve_dim = ctx->ve_dim;
    out_geom->ve_n_blocks = ctx->ve_n_blocks;
    out_geom->voc_dim = ctx->voc_dim;
    out_geom->voc_conv_layers = ctx->voc_conv_layers;
    out_geom->n_voices = ctx->n_voices;
    out_geom->default_steps = ctx->default_steps;
    out_geom->normalizer_scale = ctx->normalizer_scale;
    out_geom->cfg_scale = ctx->cfg_scale;
    out_geom->has_open_rail_m_notice = ctx->has_open_rail_m_notice;
    out_geom->sha256_verified = ctx->sha256_verified;
    out_geom->file_size = ctx->file_size;
    return true;
}

const char *q4_tts_supertonic3_model_name(const q4_tts_st3_ctx_t *ctx) {
    return ctx ? ctx->model_name : "unknown";
}

const char *q4_tts_supertonic3_license_notice(const q4_tts_st3_ctx_t *ctx) {
    return ctx ? ctx->license_notice : "";
}

uint32_t q4_tts_supertonic3_list_voices(const q4_tts_st3_ctx_t *ctx,
                                        const char **out_names,
                                        uint32_t max_voices) {
    if (!ctx) return 0u;
    if (!out_names || max_voices == 0u) return ctx->n_voices;
    const uint32_t n = (ctx->n_voices < max_voices) ? ctx->n_voices : max_voices;
    for (uint32_t i = 0u; i < n; i++) out_names[i] = ctx->voices[i].name;
    return n;
}

void q4_tts_supertonic3_request_abort(q4_tts_st3_ctx_t *ctx) {
    if (ctx) atomic_store_explicit(&ctx->abort_requested, true, memory_order_release);
}

static const st3_voice_t *st3_select_voice(const q4_tts_st3_ctx_t *ctx, const char *voice_opt) {
    if (!ctx || ctx->n_voices == 0u) return NULL;
    if (!voice_opt || !voice_opt[0]) return &ctx->voices[0];
    for (uint32_t i = 0u; i < ctx->n_voices; i++) {
        if (strcmp(ctx->voices[i].name, voice_opt) == 0) return &ctx->voices[i];
    }
    return NULL;
}

/* =========================================================================
 * 11. Core Supertonic-3 Inference Stages (DP -> TextEnc -> VE -> Vocoder)
 * ========================================================================= */

static void st3_gather_embedding(const st3_mat_t *emb, const uint32_t *ids,
                                 size_t n_ids, float *dst) {
    const uint32_t D = emb->cols;
    const size_t rstride = st3_row_stride(emb->qtype, D);
    for (size_t i = 0u; i < n_ids; i++) {
        uint32_t id = ids[i];
        if (id >= emb->rows) id = 0u;
        st3_dequant_row(emb->data + (size_t)id * rstride, emb->qtype, D, dst + i * D);
    }
}

static int st3_run_duration_predictor(const q4_tts_st3_ctx_t *ctx,
                                      const uint32_t *text_ids,
                                      size_t L,
                                      const st3_voice_t *voice,
                                      float speed,
                                      float *out_dur_sec) {
    const uint32_t T = (uint32_t)L + 1u;
    const uint32_t D = ctx->dp_dim;
    float *x_conv = (float *)st3_calloc_checked((size_t)T * D, sizeof(float));
    float *x_attn = (float *)st3_calloc_checked((size_t)T * D, sizeof(float));
    float *tmp_c  = (float *)st3_calloc_checked((size_t)T * D, sizeof(float));
    float *tmp_i  = (float *)st3_calloc_checked((size_t)T * ctx->dp_conv_inter, sizeof(float));
    if (!x_conv || !x_attn || !tmp_c || !tmp_i) {
        free(x_conv); free(x_attn); free(tmp_c); free(tmp_i);
        return Q4_AUD_ERR_OOM;
    }

    memcpy(x_conv, ctx->dp_sentence_token, (size_t)D * sizeof(float));
    st3_gather_embedding(&ctx->dp_char_emb, text_ids, L, x_conv + D);

    int rc = Q4_AUD_OK;
    for (uint32_t i = 0u; i < ctx->dp_conv_layers && rc == Q4_AUD_OK; i++) {
        rc = st3_run_convnext(x_conv, &ctx->dp_conv[i], T, false, ctx->n_threads, tmp_c, tmp_i);
    }
    if (rc == Q4_AUD_OK) {
        rc = st3_run_rel_attn_encoder(x_conv, x_attn, ctx->dp_attn, ctx->dp_attn_layers,
                                      T, D, ctx->dp_attn_heads, ctx->dp_attn_ffn,
                                      ctx->dp_attn_rel_win, ctx->n_threads);
    }
    if (rc == Q4_AUD_OK) {
        /* Outer skip at sentence token slot 0 + proj_out + concat(style_dp) + 2L PRelu MLP */
        const uint32_t st_flat = ctx->n_style_dp * ctx->style_dp_dim;
        float *s0_in  = (float *)st3_calloc_checked(D, sizeof(float));
        float *cat_in = (float *)st3_calloc_checked((size_t)D + st_flat, sizeof(float));
        float *h_mid  = (float *)st3_calloc_checked(ctx->dp_pred_hdim, sizeof(float));
        if (!s0_in || !cat_in || !h_mid) {
            free(s0_in); free(cat_in); free(h_mid);
            rc = Q4_AUD_ERR_OOM;
        } else {
            for (uint32_t d = 0u; d < D; d++) s0_in[d] = x_attn[d] + x_conv[d];
            rc = st3_gemm(&ctx->dp_proj_out, NULL, s0_in, cat_in, 1u, 1);
            if (rc == Q4_AUD_OK) {
                memcpy(cat_in + D, voice->dp, (size_t)st_flat * sizeof(float));
                rc = st3_gemm(&ctx->dp_pred_fc0, ctx->dp_pred_fc0_b, cat_in, h_mid, 1u, 1);
            }
            if (rc == Q4_AUD_OK) {
                for (uint32_t i = 0u; i < ctx->dp_pred_hdim; i++) {
                    if (h_mid[i] < 0.0f) h_mid[i] *= ctx->dp_pred_prelu;
                }
                float log_dur = 0.0f;
                rc = st3_gemm(&ctx->dp_pred_fc1, ctx->dp_pred_fc1_b, h_mid, &log_dur, 1u, 1);
                if (rc == Q4_AUD_OK) {
                    if (!isfinite(log_dur)) log_dur = 0.0f;
                    if (log_dur > 4.0f) log_dur = 4.0f;   /* safety cap (~54s max per chunk) */
                    if (log_dur < -8.0f) log_dur = -8.0f;
                    *out_dur_sec = expf(log_dur) / speed;
                }
            }
            free(s0_in); free(cat_in); free(h_mid);
        }
    }

    free(x_conv); free(x_attn); free(tmp_c); free(tmp_i);
    return rc;
}

static int st3_run_text_encoder(const q4_tts_st3_ctx_t *ctx,
                                const uint32_t *text_ids,
                                size_t L,
                                const st3_voice_t *voice,
                                float *out_text_emb) {
    const uint32_t T = (uint32_t)L;
    const uint32_t D = ctx->te_dim;
    const uint32_t Tk = ctx->n_style_ttl;
    const uint32_t U = ctx->te_spte_units;

    float *x_conv = (float *)st3_calloc_checked((size_t)T * D, sizeof(float));
    float *x_attn = (float *)st3_calloc_checked((size_t)T * D, sizeof(float));
    float *tmp_c  = (float *)st3_calloc_checked((size_t)T * D, sizeof(float));
    float *tmp_i  = (float *)st3_calloc_checked((size_t)T * ctx->te_conv_inter, sizeof(float));
    float *k_buf  = (float *)st3_calloc_checked((size_t)Tk * U, sizeof(float));
    float *v_buf  = (float *)st3_calloc_checked((size_t)Tk * U, sizeof(float));
    float *h1     = (float *)st3_calloc_checked((size_t)T * D, sizeof(float));
    if (!x_conv || !x_attn || !tmp_c || !tmp_i || !k_buf || !v_buf || !h1) {
        free(x_conv); free(x_attn); free(tmp_c); free(tmp_i); free(k_buf); free(v_buf); free(h1);
        return Q4_AUD_ERR_OOM;
    }

    st3_gather_embedding(&ctx->te_char_emb, text_ids, L, x_conv);

    int rc = Q4_AUD_OK;
    for (uint32_t i = 0u; i < ctx->te_conv_layers && rc == Q4_AUD_OK; i++) {
        rc = st3_run_convnext(x_conv, &ctx->te_conv[i], T, false, ctx->n_threads, tmp_c, tmp_i);
    }
    if (rc == Q4_AUD_OK) {
        rc = st3_run_rel_attn_encoder(x_conv, x_attn, ctx->te_attn, ctx->te_attn_layers,
                                      T, D, ctx->te_attn_heads, ctx->te_attn_ffn,
                                      ctx->te_attn_rel_win, ctx->n_threads);
    }
    if (rc == Q4_AUD_OK) {
        /* Outer skip: te_base = te_attn + te_conv (stored in x_conv) */
        for (size_t idx = 0u; idx < (size_t)T * D; idx++) x_conv[idx] += x_attn[idx];

        /* SPTE attention1: Q=te_base, K=tanh(W_k(style_key)), V=W_v(style_ttl) */
        rc = st3_gemm(&ctx->te_spte_a1.k_w, ctx->te_spte_a1.k_b, ctx->te_style_key, k_buf, Tk, ctx->n_threads);
        if (rc == Q4_AUD_OK) {
            for (size_t idx = 0u; idx < (size_t)Tk * U; idx++) k_buf[idx] = tanhf(k_buf[idx]);
            rc = st3_gemm(&ctx->te_spte_a1.v_w, ctx->te_spte_a1.v_b, voice->ttl, v_buf, Tk, ctx->n_threads);
        }
        if (rc == Q4_AUD_OK) {
            rc = st3_style_cross_attn_precomp(x_conv, T, k_buf, v_buf, Tk,
                                              &ctx->te_spte_a1, ctx->te_spte_heads, U,
                                              tmp_c, ctx->n_threads);
        }
        if (rc == Q4_AUD_OK) {
            for (size_t idx = 0u; idx < (size_t)T * D; idx++) h1[idx] = x_conv[idx] + tmp_c[idx];

            /* SPTE attention2: Q=h1, residual added to ORIGINAL x_conv (verbatim ONNX node 1930!) */
            rc = st3_gemm(&ctx->te_spte_a2.k_w, ctx->te_spte_a2.k_b, ctx->te_style_key, k_buf, Tk, ctx->n_threads);
            if (rc == Q4_AUD_OK) {
                for (size_t idx = 0u; idx < (size_t)Tk * U; idx++) k_buf[idx] = tanhf(k_buf[idx]);
                rc = st3_gemm(&ctx->te_spte_a2.v_w, ctx->te_spte_a2.v_b, voice->ttl, v_buf, Tk, ctx->n_threads);
            }
            if (rc == Q4_AUD_OK) {
                rc = st3_style_cross_attn_precomp(h1, T, k_buf, v_buf, Tk,
                                                  &ctx->te_spte_a2, ctx->te_spte_heads, U,
                                                  out_text_emb, ctx->n_threads);
            }
            if (rc == Q4_AUD_OK) {
                for (size_t idx = 0u; idx < (size_t)T * D; idx++) out_text_emb[idx] += x_conv[idx];
                st3_layernorm(out_text_emb, ctx->te_spte_norm_w, ctx->te_spte_norm_b, T, D, 1e-6f);
            }
        }
    }

    free(x_conv); free(x_attn); free(tmp_c); free(tmp_i); free(k_buf); free(v_buf); free(h1);
    return rc;
}

typedef struct st3_ve_kv_cache_s {
    float *tk_cond[ST3_MAX_BLOCKS];
    float *tv_cond[ST3_MAX_BLOCKS];
    float *tk_uncond[ST3_MAX_BLOCKS];
    float *tv_uncond[ST3_MAX_BLOCKS];
    float *sk_cond[ST3_MAX_BLOCKS];
    float *sv_cond[ST3_MAX_BLOCKS];
    float *sk_uncond[ST3_MAX_BLOCKS];
    float *sv_uncond[ST3_MAX_BLOCKS];
} st3_ve_kv_cache_t;

static void st3_ve_kv_cache_free(st3_ve_kv_cache_t *c, uint32_t n_blocks) {
    for (uint32_t b = 0u; b < n_blocks; b++) {
        free(c->tk_cond[b]);   free(c->tv_cond[b]);
        free(c->tk_uncond[b]); free(c->tv_uncond[b]);
        free(c->sk_cond[b]);   free(c->sv_cond[b]);
        free(c->sk_uncond[b]); free(c->sv_uncond[b]);
    }
}

static int st3_ve_single_pass(const q4_tts_st3_ctx_t *ctx,
                              const float *xt,
                              uint32_t T_lat,
                              uint32_t L,
                              const float *time_emb,
                              const float *rope_theta,
                              const st3_ve_kv_cache_t *kv,
                              bool is_cond,
                              float *v_out,
                              float *h,
                              float *tmp_c,
                              float *tmp_i,
                              float *t_add) {
    const uint32_t D = ctx->ve_dim;
    const uint32_t Tk = ctx->n_style_ttl;
    int rc = st3_gemm(&ctx->ve_proj_in, NULL, xt, h, T_lat, ctx->n_threads);
    if (rc != Q4_AUD_OK) return rc;

    for (uint32_t b = 0u; b < ctx->ve_n_blocks; b++) {
        const st3_ve_block_w_t *B = &ctx->ve_blocks[b];
        for (uint32_t ci = 0u; ci < B->n_c0; ci++) {
            rc = st3_run_convnext(h, &B->c0[ci], T_lat, false, ctx->n_threads, tmp_c, tmp_i);
            if (rc != Q4_AUD_OK) return rc;
        }
        /* Time conditioning broadcast add */
        rc = st3_gemm(&B->time_w, B->time_b, time_emb, t_add, 1u, 1);
        if (rc != Q4_AUD_OK) return rc;
        for (uint32_t t = 0u; t < T_lat; t++) {
            float *hr = h + (size_t)t * D;
            for (uint32_t c = 0u; c < D; c++) hr[c] += t_add[c];
        }
        rc = st3_run_convnext(h, &B->c1, T_lat, false, ctx->n_threads, tmp_c, tmp_i);
        if (rc != Q4_AUD_OK) return rc;

        /* Text RoPE cross-attention + post-norm */
        const float *tk = is_cond ? kv->tk_cond[b] : kv->tk_uncond[b];
        const float *tv = is_cond ? kv->tv_cond[b] : kv->tv_uncond[b];
        if (!tk || !tv) return Q4_AUD_ERR_INTERNAL;
        rc = st3_text_cross_attn_precomp(h, T_lat, tk, tv, L, &B->tattn,
                                         ctx->ve_tattn_heads, ctx->ve_tattn_units,
                                         rope_theta, tmp_c, ctx->n_threads);
        if (rc != Q4_AUD_OK) return rc;
        for (size_t idx = 0u; idx < (size_t)T_lat * D; idx++) h[idx] += tmp_c[idx];
        st3_layernorm(h, B->tattn.norm_w, B->tattn.norm_b, T_lat, D, 1e-6f);

        rc = st3_run_convnext(h, &B->c2, T_lat, false, ctx->n_threads, tmp_c, tmp_i);
        if (rc != Q4_AUD_OK) return rc;

        /* Style cross-attention + post-norm */
        const float *sk = is_cond ? kv->sk_cond[b] : kv->sk_uncond[b];
        const float *sv = is_cond ? kv->sv_cond[b] : kv->sv_uncond[b];
        if (!sk || !sv) return Q4_AUD_ERR_INTERNAL;
        rc = st3_style_cross_attn_precomp(h, T_lat, sk, sv, Tk, &B->sattn,
                                          ctx->ve_sattn_heads, ctx->ve_sattn_units,
                                          tmp_c, ctx->n_threads);
        if (rc != Q4_AUD_OK) return rc;
        for (size_t idx = 0u; idx < (size_t)T_lat * D; idx++) h[idx] += tmp_c[idx];
        st3_layernorm(h, B->sattn.norm_w, B->sattn.norm_b, T_lat, D, 1e-6f);
    }

    for (uint32_t li = 0u; li < ctx->ve_last_layers; li++) {
        rc = st3_run_convnext(h, &ctx->ve_last[li], T_lat, false, ctx->n_threads, tmp_c, tmp_i);
        if (rc != Q4_AUD_OK) return rc;
    }
    return st3_gemm(&ctx->ve_proj_out, NULL, h, v_out, T_lat, ctx->n_threads);
}

static int st3_run_vector_estimator(q4_tts_st3_ctx_t *ctx,
                                    float *xt,
                                    uint32_t T_lat,
                                    const float *text_emb,
                                    uint32_t L,
                                    const st3_voice_t *voice,
                                    uint32_t total_steps) {
    const uint32_t D = ctx->ve_dim;
    const uint32_t c_lat = ctx->latent_dim * ctx->chunk_compress_factor;
    const uint32_t td = ctx->ve_time_dim;
    const uint32_t half_t = td / 2u;
    const uint32_t t_dh = ctx->ve_tattn_units / ctx->ve_tattn_heads;
    const uint32_t half_r = t_dh / 2u;
    const uint32_t Tk = ctx->n_style_ttl;

    float *sin_freq = (float *)st3_calloc_checked(half_t, sizeof(float));
    float *rope_theta = (float *)st3_calloc_checked(half_r, sizeof(float));
    float *uncond_txt = (float *)st3_calloc_checked((size_t)L * ctx->te_dim, sizeof(float));
    float *h = (float *)st3_calloc_checked((size_t)T_lat * D, sizeof(float));
    float *tmp_c = (float *)st3_calloc_checked((size_t)T_lat * D, sizeof(float));
    float *tmp_i = (float *)st3_calloc_checked((size_t)T_lat * ctx->ve_conv_inter, sizeof(float));
    float *t_add = (float *)st3_calloc_checked(D, sizeof(float));
    float *v_cond = (float *)st3_calloc_checked((size_t)T_lat * c_lat, sizeof(float));
    float *v_uncond = (float *)st3_calloc_checked((size_t)T_lat * c_lat, sizeof(float));
    float *sin_emb = (float *)st3_calloc_checked(td, sizeof(float));
    float *t_h = (float *)st3_calloc_checked(ctx->ve_time_hdim, sizeof(float));
    float *t_emb = (float *)st3_calloc_checked(td, sizeof(float));
    st3_ve_kv_cache_t kv;
    memset(&kv, 0, sizeof(kv));

    if (!sin_freq || !rope_theta || !uncond_txt || !h || !tmp_c || !tmp_i ||
        !t_add || !v_cond || !v_uncond || !sin_emb || !t_h || !t_emb) {
        free(sin_freq); free(rope_theta); free(uncond_txt); free(h); free(tmp_c);
        free(tmp_i); free(t_add); free(v_cond); free(v_uncond); free(sin_emb);
        free(t_h); free(t_emb);
        return Q4_AUD_ERR_OOM;
    }

    const float log10000 = logf(10000.0f);
    const float denom_f = (half_t > 1u) ? (float)(half_t - 1u) : 1.0f;
    for (uint32_t i = 0u; i < half_t; i++) {
        sin_freq[i] = expf(-log10000 * (float)i / denom_f);
    }
    for (uint32_t i = 0u; i < half_r; i++) {
        rope_theta[i] = ctx->ve_rotary_scale * powf(ctx->ve_rotary_base, -2.0f * (float)i / (float)t_dh);
    }
    for (uint32_t i = 0u; i < L; i++) {
        memcpy(uncond_txt + (size_t)i * ctx->te_dim, ctx->ve_uncond_text, (size_t)ctx->te_dim * sizeof(float));
    }

    /* Precompute K/V across all ve_n_blocks ONCE before Euler ODE loop (0-ULP exact!) */
    int rc = Q4_AUD_OK;
    for (uint32_t b = 0u; b < ctx->ve_n_blocks && rc == Q4_AUD_OK; b++) {
        const st3_ve_block_w_t *B = &ctx->ve_blocks[b];
        const size_t t_elems = (size_t)L * ctx->ve_tattn_units;
        const size_t s_elems = (size_t)Tk * ctx->ve_sattn_units;
        kv.tk_cond[b]   = (float *)st3_calloc_checked(t_elems, sizeof(float));
        kv.tv_cond[b]   = (float *)st3_calloc_checked(t_elems, sizeof(float));
        kv.tk_uncond[b] = (float *)st3_calloc_checked(t_elems, sizeof(float));
        kv.tv_uncond[b] = (float *)st3_calloc_checked(t_elems, sizeof(float));
        kv.sk_cond[b]   = (float *)st3_calloc_checked(s_elems, sizeof(float));
        kv.sv_cond[b]   = (float *)st3_calloc_checked(s_elems, sizeof(float));
        kv.sk_uncond[b] = (float *)st3_calloc_checked(s_elems, sizeof(float));
        kv.sv_uncond[b] = (float *)st3_calloc_checked(s_elems, sizeof(float));
        if (!kv.tk_cond[b] || !kv.tv_cond[b] || !kv.tk_uncond[b] || !kv.tv_uncond[b] ||
            !kv.sk_cond[b] || !kv.sv_cond[b] || !kv.sk_uncond[b] || !kv.sv_uncond[b]) {
            rc = Q4_AUD_ERR_OOM;
            break;
        }
        rc = st3_gemm(&B->tattn.k_w, B->tattn.k_b, text_emb, kv.tk_cond[b], L, ctx->n_threads);
        if (rc == Q4_AUD_OK) st3_apply_len_rope(kv.tk_cond[b], L, ctx->ve_tattn_heads, t_dh, rope_theta);
        if (rc == Q4_AUD_OK) rc = st3_gemm(&B->tattn.v_w, B->tattn.v_b, text_emb, kv.tv_cond[b], L, ctx->n_threads);
        if (rc == Q4_AUD_OK) rc = st3_gemm(&B->tattn.k_w, B->tattn.k_b, uncond_txt, kv.tk_uncond[b], L, ctx->n_threads);
        if (rc == Q4_AUD_OK) st3_apply_len_rope(kv.tk_uncond[b], L, ctx->ve_tattn_heads, t_dh, rope_theta);
        if (rc == Q4_AUD_OK) rc = st3_gemm(&B->tattn.v_w, B->tattn.v_b, uncond_txt, kv.tv_uncond[b], L, ctx->n_threads);

        if (rc == Q4_AUD_OK) rc = st3_gemm(&B->sattn.k_w, B->sattn.k_b, ctx->te_style_key, kv.sk_cond[b], Tk, ctx->n_threads);
        if (rc == Q4_AUD_OK) {
            for (size_t idx = 0u; idx < s_elems; idx++) kv.sk_cond[b][idx] = tanhf(kv.sk_cond[b][idx]);
            rc = st3_gemm(&B->sattn.v_w, B->sattn.v_b, voice->ttl, kv.sv_cond[b], Tk, ctx->n_threads);
        }
        if (rc == Q4_AUD_OK) rc = st3_gemm(&B->sattn.k_w, B->sattn.k_b, ctx->ve_uncond_skey, kv.sk_uncond[b], Tk, ctx->n_threads);
        if (rc == Q4_AUD_OK) {
            for (size_t idx = 0u; idx < s_elems; idx++) kv.sk_uncond[b][idx] = tanhf(kv.sk_uncond[b][idx]);
            rc = st3_gemm(&B->sattn.v_w, B->sattn.v_b, ctx->ve_uncond_sval, kv.sv_uncond[b], Tk, ctx->n_threads);
        }
    }

    const float dt = 1.0f / (float)total_steps;
    const float w_cond = ctx->cfg_scale + 1.0f;
    const float w_uncond = ctx->cfg_scale;

    for (uint32_t step = 0u; step < total_steps && rc == Q4_AUD_OK; step++) {
        if (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
            rc = Q4_AUD_ERR_ABORT;
            break;
        }
        const float t_val = (float)step / (float)total_steps;
        for (uint32_t i = 0u; i < half_t; i++) {
            const float ang = t_val * 1000.0f * sin_freq[i];
            sin_emb[i] = sinf(ang);
            sin_emb[i + half_t] = cosf(ang);
        }
        rc = st3_gemm(&ctx->ve_time_fc0, ctx->ve_time_fc0_b, sin_emb, t_h, 1u, 1);
        if (rc != Q4_AUD_OK) break;
        for (uint32_t i = 0u; i < ctx->ve_time_hdim; i++) {
            const float z = t_h[i];
            const float sp = (z > 20.0f) ? z : log1pf(expf(z));
            t_h[i] = z * tanhf(sp); /* Mish */
        }
        rc = st3_gemm(&ctx->ve_time_fc2, ctx->ve_time_fc2_b, t_h, t_emb, 1u, 1);
        if (rc != Q4_AUD_OK) break;

        rc = st3_ve_single_pass(ctx, xt, T_lat, L, t_emb, rope_theta, &kv, true, v_cond, h, tmp_c, tmp_i, t_add);
        if (rc != Q4_AUD_OK) break;
        if (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
            rc = Q4_AUD_ERR_ABORT;
            break;
        }
        rc = st3_ve_single_pass(ctx, xt, T_lat, L, t_emb, rope_theta, &kv, false, v_uncond, h, tmp_c, tmp_i, t_add);
        if (rc != Q4_AUD_OK) break;

        const size_t n_lat = (size_t)T_lat * c_lat;
        for (size_t idx = 0u; idx < n_lat; idx++) {
            const float v_cfg = w_cond * v_cond[idx] - w_uncond * v_uncond[idx];
            xt[idx] += dt * v_cfg;
        }
    }

    st3_ve_kv_cache_free(&kv, ctx->ve_n_blocks);
    free(sin_freq); free(rope_theta); free(uncond_txt); free(h); free(tmp_c);
    free(tmp_i); free(t_add); free(v_cond); free(v_uncond); free(sin_emb);
    free(t_h); free(t_emb);
    return rc;
}

static int st3_run_vocoder(q4_tts_st3_ctx_t *ctx,
                           const float *xt_tlat_clat,
                           uint32_t T_lat,
                           float **out_pcm,
                           size_t *out_n_samples) {
    const uint32_t cf = ctx->chunk_compress_factor;
    const uint32_t ldim = ctx->latent_dim;
    const uint32_t T_voc = T_lat * cf;
    const uint32_t D = ctx->voc_dim;
    const float inv_scale = 1.0f / ctx->normalizer_scale;

    float *u = (float *)st3_calloc_checked((size_t)T_voc * ldim, sizeof(float));
    float *vh = (float *)st3_calloc_checked((size_t)T_voc * D, sizeof(float));
    float *tmp_c = (float *)st3_calloc_checked((size_t)T_voc * D, sizeof(float));
    float *tmp_i = (float *)st3_calloc_checked((size_t)T_voc * ctx->voc_conv_inter, sizeof(float));
    float *head1 = (float *)st3_calloc_checked((size_t)T_voc * ctx->voc_head_hdim, sizeof(float));
    const size_t n_pcm = (size_t)T_voc * ctx->base_chunk_size;
    float *pcm = (float *)st3_calloc_checked(n_pcm, sizeof(float));

    if (!u || !vh || !tmp_c || !tmp_i || !head1 || !pcm) {
        free(u); free(vh); free(tmp_c); free(tmp_i); free(head1); free(pcm);
        return Q4_AUD_ERR_OOM;
    }

    /* Uncompress [T_lat, ldim * cf] -> [T_lat * cf, ldim] & denormalize */
    const uint32_t c_lat = ldim * cf;
    for (uint32_t t = 0u; t < T_lat; t++) {
        const float *xr = xt_tlat_clat + (size_t)t * c_lat;
        for (uint32_t s = 0u; s < cf; s++) {
            float *ur = u + ((size_t)t * cf + s) * ldim;
            for (uint32_t c = 0u; c < ldim; c++) {
                ur[c] = (xr[c * cf + s] * inv_scale) * ctx->voc_latent_std[c] + ctx->voc_latent_mean[c];
            }
        }
    }

    int rc = st3_conv1d_causal_im2col(u, T_voc, ldim, ctx->voc_embed_k,
                                      &ctx->voc_embed_w, ctx->voc_embed_b, vh, ctx->n_threads);
    for (uint32_t i = 0u; i < ctx->voc_conv_layers && rc == Q4_AUD_OK; i++) {
        if (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
            rc = Q4_AUD_ERR_ABORT;
            break;
        }
        rc = st3_run_convnext(vh, &ctx->voc_conv[i], T_voc, true, ctx->n_threads, tmp_c, tmp_i);
    }
    if (rc == Q4_AUD_OK) {
        /* Final BatchNorm (eps = 1e-5 verbatim from vocoder.onnx) */
        for (uint32_t c = 0u; c < D; c++) {
            const float inv = 1.0f / sqrtf(ctx->voc_bn_var[c] + 1e-5f);
            const float sc = ctx->voc_bn_w[c] * inv;
            const float sh = ctx->voc_bn_b[c] - ctx->voc_bn_mean[c] * sc;
            for (uint32_t t = 0u; t < T_voc; t++) {
                vh[(size_t)t * D + c] = vh[(size_t)t * D + c] * sc + sh;
            }
        }
        rc = st3_conv1d_causal_im2col(vh, T_voc, D, ctx->voc_head1_k,
                                      &ctx->voc_head1_w, ctx->voc_head1_b, head1, ctx->n_threads);
    }
    if (rc == Q4_AUD_OK) {
        const size_t nh1 = (size_t)T_voc * ctx->voc_head_hdim;
        for (size_t idx = 0u; idx < nh1; idx++) {
            if (head1[idx] < 0.0f) head1[idx] *= ctx->voc_head_prelu;
        }
        rc = st3_gemm(&ctx->voc_head2_w, NULL, head1, pcm, T_voc, ctx->n_threads);
    }

    free(u); free(vh); free(tmp_c); free(tmp_i); free(head1);
    if (rc != Q4_AUD_OK) {
        free(pcm);
        return rc;
    }
    *out_pcm = pcm;
    *out_n_samples = n_pcm;
    return Q4_AUD_OK;
}

/* =========================================================================
 * 12. Deterministic Gaussian PRNG, Resampler, PCM16 & WAV Writer
 * ========================================================================= */

static uint64_t st3_xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static void st3_fill_randn(float *dst, size_t n, uint64_t seed) {
    uint64_t st = (seed != 0ULL) ? seed : ST3_DEFAULT_SEED;
    const double two_pi = 6.28318530717958647692;
    size_t i = 0u;
    while (i < n) {
        uint64_t r1 = st3_xorshift64(&st);
        uint64_t r2 = st3_xorshift64(&st);
        double u1 = ((double)(r1 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(r2 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        if (u1 < 1e-12) u1 = 1e-12;
        double mag = sqrt(-2.0 * log(u1));
        dst[i++] = (float)(mag * cos(two_pi * u2));
        if (i < n) dst[i++] = (float)(mag * sin(two_pi * u2));
    }
}

static int16_t st3_f32_to_pcm16(float v) {
    if (!isfinite(v)) return 0;
    if (v >  1.0f) v =  1.0f;
    if (v < -1.0f) v = -1.0f;
    long q = lrintf(v * 32767.0f);
    if (q >  32767L) q =  32767L;
    if (q < -32768L) q = -32768L;
    return (int16_t)q;
}

static int st3_resample_f32(const float *in, size_t n_in, uint32_t sr_in,
                            uint32_t sr_out, float **out_p, size_t *out_n) {
    if (!in || n_in == 0u || sr_in == 0u || sr_out == 0u) return Q4_AUD_ERR_ARG;
    if (sr_in == sr_out) {
        float *cp = (float *)malloc(n_in * sizeof(float));
        if (!cp) return Q4_AUD_ERR_OOM;
        memcpy(cp, in, n_in * sizeof(float));
        *out_p = cp;
        *out_n = n_in;
        return Q4_AUD_OK;
    }
    const size_t n_out = (size_t)(((uint64_t)n_in * (uint64_t)sr_out + (uint64_t)(sr_in / 2u)) / (uint64_t)sr_in);
    const size_t n_eff = (n_out > 0u) ? n_out : 1u;
    float *buf = (float *)malloc(n_eff * sizeof(float));
    if (!buf) return Q4_AUD_ERR_OOM;
    const double ratio = (double)sr_in / (double)sr_out;
    for (size_t i = 0u; i < n_eff; i++) {
        double src = (double)i * ratio;
        size_t i0 = (size_t)src;
        if (i0 + 1u >= n_in) {
            buf[i] = in[n_in - 1u];
        } else {
            float frac = (float)(src - (double)i0);
            buf[i] = in[i0] * (1.0f - frac) + in[i0 + 1u] * frac;
        }
    }
    *out_p = buf;
    *out_n = n_eff;
    return Q4_AUD_OK;
}

static int st3_write_wav_pcm16(const char *path, const int16_t *pcm, size_t n_samples, uint32_t sr) {
    if (!path || !pcm || n_samples == 0u || sr == 0u) return Q4_AUD_ERR_ARG;
    if (n_samples > (size_t)(UINT32_MAX / 2u - 44u)) return Q4_AUD_ERR_ARG;
    FILE *fp = fopen(path, "wb");
    if (!fp) return Q4_AUD_ERR_IO;
    const uint32_t data_bytes = (uint32_t)(n_samples * 2u);
    const uint32_t riff_size = 36u + data_bytes;
    const uint32_t byte_rate = sr * 2u;
    uint8_t hdr[44];
    memcpy(hdr + 0,  "RIFF", 4);
    memcpy(hdr + 4,  &riff_size, 4);
    memcpy(hdr + 8,  "WAVEfmt ", 8);
    uint32_t fmt_sz = 16u;
    uint16_t audio_fmt = 1u, n_ch = 1u, block_align = 2u, bps = 16u;
    memcpy(hdr + 16, &fmt_sz, 4);
    memcpy(hdr + 20, &audio_fmt, 2);
    memcpy(hdr + 22, &n_ch, 2);
    memcpy(hdr + 24, &sr, 4);
    memcpy(hdr + 28, &byte_rate, 4);
    memcpy(hdr + 32, &block_align, 2);
    memcpy(hdr + 34, &bps, 2);
    memcpy(hdr + 36, "data", 4);
    memcpy(hdr + 40, &data_bytes, 4);
    bool ok = (fwrite(hdr, 1u, 44u, fp) == 44u) &&
              (fwrite(pcm, sizeof(int16_t), n_samples, fp) == n_samples);
    if (fclose(fp) != 0) ok = false;
    return ok ? Q4_AUD_OK : Q4_AUD_ERR_IO;
}

/* =========================================================================
 * 13. Public Synthesis APIs
 * ========================================================================= */

int q4_tts_supertonic3_forward_parity(q4_tts_st3_ctx_t *ctx,
                                      const uint32_t *text_ids,
                                      size_t n_text_ids,
                                      const char *voice_name,
                                      float speed,
                                      uint32_t steps,
                                      const float *z0_tl_clat,
                                      uint32_t t_lat,
                                      float *out_duration_sec,
                                      float *out_latent_opt,
                                      float **out_pcm_f32,
                                      size_t *out_n_samples) {
    if (!ctx || !text_ids || n_text_ids == 0u || n_text_ids > ST3_MAX_TEXT_IDS ||
        !z0_tl_clat || t_lat == 0u || t_lat > ST3_MAX_LATENT_FRAMES ||
        !out_pcm_f32 || !out_n_samples) {
        return Q4_AUD_ERR_ARG;
    }
    *out_pcm_f32 = NULL;
    *out_n_samples = 0u;
    atomic_store_explicit(&ctx->abort_requested, false, memory_order_release);

    const st3_voice_t *voice = st3_select_voice(ctx, voice_name);
    if (!voice) return Q4_AUD_ERR_NOTFOUND;
    if (!isfinite(speed)) return Q4_AUD_ERR_ARG;
    if (speed <= 0.0f) speed = ctx->default_speed;
    if (speed < Q4_ST3_MIN_SPEED || speed > Q4_ST3_MAX_SPEED) return Q4_AUD_ERR_ARG;
    if (steps == 0u) steps = ctx->default_steps;
    if (steps > Q4_ST3_MAX_STEPS) return Q4_AUD_ERR_ARG;
    const size_t z0_elems = (size_t)t_lat * (size_t)ctx->latent_dim * (size_t)ctx->chunk_compress_factor;
    for (size_t i = 0u; i < z0_elems; i++) {
        if (!isfinite(z0_tl_clat[i])) return Q4_AUD_ERR_ARG;
    }

    float dur = 0.0f;
    int rc = st3_run_duration_predictor(ctx, text_ids, n_text_ids, voice, speed, &dur);
    if (rc != Q4_AUD_OK) return rc;
    if (out_duration_sec) *out_duration_sec = dur;

    float *text_emb = (float *)st3_calloc_checked(n_text_ids * ctx->te_dim, sizeof(float));
    const uint32_t c_lat = ctx->latent_dim * ctx->chunk_compress_factor;
    float *xt = (float *)st3_calloc_checked((size_t)t_lat * c_lat, sizeof(float));
    if (!text_emb || !xt) {
        free(text_emb); free(xt);
        return Q4_AUD_ERR_OOM;
    }

    rc = st3_run_text_encoder(ctx, text_ids, n_text_ids, voice, text_emb);
    if (rc == Q4_AUD_OK) {
        memcpy(xt, z0_tl_clat, (size_t)t_lat * c_lat * sizeof(float));
        rc = st3_run_vector_estimator(ctx, xt, t_lat, text_emb, (uint32_t)n_text_ids, voice, steps);
    }
    if (rc == Q4_AUD_OK) {
        if (out_latent_opt) memcpy(out_latent_opt, xt, (size_t)t_lat * c_lat * sizeof(float));
        rc = st3_run_vocoder(ctx, xt, t_lat, out_pcm_f32, out_n_samples);
    }

    free(text_emb);
    free(xt);
    return rc;
}

int q4_tts_supertonic3_synthesize_f32(q4_tts_st3_ctx_t *ctx,
                                      const char *utf8_text,
                                      const q4_tts_st3_params_t *params_opt,
                                      float **out_pcm_f32,
                                      size_t *out_n_samples,
                                      uint32_t *out_sample_rate,
                                      q4_tts_stats_t *out_stats) {
    if (!ctx || !utf8_text || !out_pcm_f32 || !out_n_samples || !out_sample_rate) {
        return Q4_AUD_ERR_ARG;
    }
    *out_pcm_f32 = NULL;
    *out_n_samples = 0u;
    *out_sample_rate = ctx->sample_rate;

    q4_tts_st3_params_t p;
    if (params_opt) p = *params_opt;
    else q4_tts_supertonic3_default_params(&p);

    if (!isfinite(p.speed)) return Q4_AUD_ERR_ARG;
    const float speed = (p.speed > 0.0f) ? p.speed : ctx->default_speed;
    if (speed < Q4_ST3_MIN_SPEED || speed > Q4_ST3_MAX_SPEED) return Q4_AUD_ERR_ARG;
    const uint32_t steps = (p.steps > 0u) ? p.steps : ctx->default_steps;
    if (steps == 0u || steps > Q4_ST3_MAX_STEPS) return Q4_AUD_ERR_ARG;
    const st3_voice_t *voice = st3_select_voice(ctx, p.voice);
    if (!voice) return Q4_AUD_ERR_NOTFOUND;
    const uint32_t target_sr = (p.target_sample_rate > 0u) ? p.target_sample_rate : ctx->sample_rate;
    if (target_sr < 8000u || target_sr > 192000u) return Q4_AUD_ERR_ARG;

    atomic_store_explicit(&ctx->abort_requested, false, memory_order_release);
    const uint64_t t0_ns = st3_now_ns();

    uint32_t *ids = (uint32_t *)malloc(ST3_MAX_TEXT_IDS * sizeof(uint32_t));
    if (!ids) return Q4_AUD_ERR_OOM;
    size_t n_ids = 0u;
    int rc = q4_tts_supertonic3_encode_text(ctx, utf8_text, p.lang, ids, ST3_MAX_TEXT_IDS, &n_ids);
    if (rc != Q4_AUD_OK) {
        free(ids);
        return rc;
    }

    float dur_sec = 0.0f;
    rc = st3_run_duration_predictor(ctx, ids, n_ids, voice, speed, &dur_sec);
    if (rc != Q4_AUD_OK) {
        free(ids);
        return rc;
    }

    const uint32_t chunk_size = ctx->base_chunk_size * ctx->chunk_compress_factor;
    size_t wav_len_est = (size_t)(dur_sec * (float)ctx->sample_rate);
    if (wav_len_est < 1u) wav_len_est = 1u;
    uint32_t t_lat = (uint32_t)((wav_len_est + chunk_size - 1u) / chunk_size);
    if (t_lat < 1u) t_lat = 1u;
    if (t_lat > ST3_MAX_LATENT_FRAMES) t_lat = ST3_MAX_LATENT_FRAMES;

    const uint32_t c_lat = ctx->latent_dim * ctx->chunk_compress_factor;
    float *z0 = (float *)st3_calloc_checked((size_t)t_lat * c_lat, sizeof(float));
    float *text_emb = (float *)st3_calloc_checked(n_ids * ctx->te_dim, sizeof(float));
    if (!z0 || !text_emb) {
        free(ids); free(z0); free(text_emb);
        return Q4_AUD_ERR_OOM;
    }

    st3_fill_randn(z0, (size_t)t_lat * c_lat, p.seed);
    rc = st3_run_text_encoder(ctx, ids, n_ids, voice, text_emb);
    if (rc == Q4_AUD_OK) {
        rc = st3_run_vector_estimator(ctx, z0, t_lat, text_emb, (uint32_t)n_ids, voice, steps);
    }

    float *native_pcm = NULL;
    size_t native_n = 0u;
    if (rc == Q4_AUD_OK) {
        rc = st3_run_vocoder(ctx, z0, t_lat, &native_pcm, &native_n);
    }
    free(ids);
    free(z0);
    free(text_emb);
    if (rc != Q4_AUD_OK) return rc;

    float *final_pcm = native_pcm;
    size_t final_n = native_n;
    if (target_sr != ctx->sample_rate) {
        rc = st3_resample_f32(native_pcm, native_n, ctx->sample_rate, target_sr, &final_pcm, &final_n);
        free(native_pcm);
        if (rc != Q4_AUD_OK) return rc;
    }

    const uint64_t t1_ns = st3_now_ns();
    const double elapsed_ms = (double)(t1_ns - t0_ns) * 1e-6;
    const double audio_sec = (double)final_n / (double)target_sr;

    *out_pcm_f32 = final_pcm;
    *out_n_samples = final_n;
    *out_sample_rate = target_sr;
    if (out_stats) {
        out_stats->audio_sec = audio_sec;
        out_stats->elapsed_ms = elapsed_ms;
        out_stats->rtf = (audio_sec > 0.0) ? ((elapsed_ms * 1e-3) / audio_sec) : 0.0;
        out_stats->n_frames = t_lat * ctx->chunk_compress_factor;
        out_stats->n_steps = steps;
        out_stats->sample_rate = target_sr;
    }
    return Q4_AUD_OK;
}

int q4_tts_supertonic3_synthesize_pcm16(q4_tts_st3_ctx_t *ctx,
                                        const char *utf8_text,
                                        const q4_tts_st3_params_t *params_opt,
                                        int16_t **out_pcm16,
                                        size_t *out_n_samples,
                                        uint32_t *out_sample_rate,
                                        q4_tts_stats_t *out_stats) {
    if (!out_pcm16 || !out_n_samples || !out_sample_rate) return Q4_AUD_ERR_ARG;
    *out_pcm16 = NULL;
    *out_n_samples = 0u;
    float *pcm_f32 = NULL;
    size_t n_samp = 0u;
    uint32_t sr = 0u;
    int rc = q4_tts_supertonic3_synthesize_f32(ctx, utf8_text, params_opt, &pcm_f32, &n_samp, &sr, out_stats);
    if (rc != Q4_AUD_OK) return rc;
    int16_t *pcm16 = (int16_t *)malloc(n_samp * sizeof(int16_t));
    if (!pcm16) {
        free(pcm_f32);
        return Q4_AUD_ERR_OOM;
    }
    for (size_t i = 0u; i < n_samp; i++) pcm16[i] = st3_f32_to_pcm16(pcm_f32[i]);
    free(pcm_f32);
    *out_pcm16 = pcm16;
    *out_n_samples = n_samp;
    *out_sample_rate = sr;
    return Q4_AUD_OK;
}

int q4_tts_supertonic3_synthesize_to_wav(q4_tts_st3_ctx_t *ctx,
                                         const char *utf8_text,
                                         const q4_tts_st3_params_t *params_opt,
                                         const char *out_wav_path,
                                         q4_tts_stats_t *out_stats) {
    if (!out_wav_path || !out_wav_path[0]) return Q4_AUD_ERR_ARG;
    int16_t *pcm16 = NULL;
    size_t n_samp = 0u;
    uint32_t sr = 0u;
    int rc = q4_tts_supertonic3_synthesize_pcm16(ctx, utf8_text, params_opt, &pcm16, &n_samp, &sr, out_stats);
    if (rc != Q4_AUD_OK) return rc;
    rc = st3_write_wav_pcm16(out_wav_path, pcm16, n_samp, sr);
    free(pcm16);
    return rc;
}

int q4_tts_supertonic3_synthesize_stream(q4_tts_st3_ctx_t *ctx,
                                         const char *utf8_text,
                                         const q4_tts_st3_params_t *params_opt,
                                         q4_pcm_chunk_cb_t cb,
                                         void *user,
                                         q4_tts_stats_t *out_stats) {
    if (!ctx || !utf8_text || !cb) return Q4_AUD_ERR_ARG;
    int16_t *pcm16 = NULL;
    size_t n_samp = 0u;
    uint32_t sr = 0u;
    int rc = q4_tts_supertonic3_synthesize_pcm16(ctx, utf8_text, params_opt, &pcm16, &n_samp, &sr, out_stats);
    if (rc != Q4_AUD_OK) return rc;

    /* Emit 50 Hz (20 ms) chunks with immediate barge-in abort check */
    const size_t chunk = (sr >= 50u) ? (size_t)(sr / 50u) : 1u;
    size_t off = 0u;
    while (off < n_samp) {
        if (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
            rc = Q4_AUD_ERR_ABORT;
            break;
        }
        size_t take = (n_samp - off < chunk) ? (n_samp - off) : chunk;
        bool is_final = (off + take >= n_samp);
        if (!cb(pcm16 + off, take, sr, is_final, user)) {
            rc = Q4_AUD_ERR_ABORT;
            break;
        }
        off += take;
    }
    free(pcm16);
    return rc;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
