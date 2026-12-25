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
        bool all_finite = true;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < lim; i++) {
            const float v = x[base + i];
            if (!isfinite(v)) {
                all_finite = false;
                continue;
            }
            const float av = fabsf(v);
            if (av > amax) amax = av;
        }
        const float d = all_finite ? (amax / 127.0f) : 0.0f;
        /* Guard against subnormal d where 1.0f / d overflows to +INF (producing NaN on 0 * +INF) */
        const float inv_d = (all_finite && isfinite(d) && d >= 1e-30f) ? (1.0f / d) : 0.0f;
        xs[b] = (inv_d > 0.0f) ? d : 0.0f;
        int8_t *dst = xq + (size_t)b * 32u;
        if (inv_d > 0.0f) {
            for (uint32_t i = 0u; i < lim; i++) {
                const float scaled = x[base + i] * inv_d;
                long q = isfinite(scaled) ? lrintf(scaled) : 0L;
                if (q < -127L) q = -127L;
                if (q >  127L) q =  127L;
                dst[i] = (int8_t)q;
            }
            for (uint32_t i = lim; i < 32u; i++) dst[i] = 0;
        } else {
            memset(dst, 0, 32u);
        }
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

/* Complete Unicode 15.0.0 BMP NFKD table (3881 entries, 7002 pool u16; Hangul algorithmic) */

static const uint16_t k_st3_nfkd_cp[3881] = {
    0x00A0u, 0x00A8u, 0x00AAu, 0x00AFu, 0x00B2u, 0x00B3u, 0x00B4u, 0x00B5u, 0x00B8u, 0x00B9u, 0x00BAu, 0x00BCu,
    0x00BDu, 0x00BEu, 0x00C0u, 0x00C1u, 0x00C2u, 0x00C3u, 0x00C4u, 0x00C5u, 0x00C7u, 0x00C8u, 0x00C9u, 0x00CAu,
    0x00CBu, 0x00CCu, 0x00CDu, 0x00CEu, 0x00CFu, 0x00D1u, 0x00D2u, 0x00D3u, 0x00D4u, 0x00D5u, 0x00D6u, 0x00D9u,
    0x00DAu, 0x00DBu, 0x00DCu, 0x00DDu, 0x00E0u, 0x00E1u, 0x00E2u, 0x00E3u, 0x00E4u, 0x00E5u, 0x00E7u, 0x00E8u,
    0x00E9u, 0x00EAu, 0x00EBu, 0x00ECu, 0x00EDu, 0x00EEu, 0x00EFu, 0x00F1u, 0x00F2u, 0x00F3u, 0x00F4u, 0x00F5u,
    0x00F6u, 0x00F9u, 0x00FAu, 0x00FBu, 0x00FCu, 0x00FDu, 0x00FFu, 0x0100u, 0x0101u, 0x0102u, 0x0103u, 0x0104u,
    0x0105u, 0x0106u, 0x0107u, 0x0108u, 0x0109u, 0x010Au, 0x010Bu, 0x010Cu, 0x010Du, 0x010Eu, 0x010Fu, 0x0112u,
    0x0113u, 0x0114u, 0x0115u, 0x0116u, 0x0117u, 0x0118u, 0x0119u, 0x011Au, 0x011Bu, 0x011Cu, 0x011Du, 0x011Eu,
    0x011Fu, 0x0120u, 0x0121u, 0x0122u, 0x0123u, 0x0124u, 0x0125u, 0x0128u, 0x0129u, 0x012Au, 0x012Bu, 0x012Cu,
    0x012Du, 0x012Eu, 0x012Fu, 0x0130u, 0x0132u, 0x0133u, 0x0134u, 0x0135u, 0x0136u, 0x0137u, 0x0139u, 0x013Au,
    0x013Bu, 0x013Cu, 0x013Du, 0x013Eu, 0x013Fu, 0x0140u, 0x0143u, 0x0144u, 0x0145u, 0x0146u, 0x0147u, 0x0148u,
    0x0149u, 0x014Cu, 0x014Du, 0x014Eu, 0x014Fu, 0x0150u, 0x0151u, 0x0154u, 0x0155u, 0x0156u, 0x0157u, 0x0158u,
    0x0159u, 0x015Au, 0x015Bu, 0x015Cu, 0x015Du, 0x015Eu, 0x015Fu, 0x0160u, 0x0161u, 0x0162u, 0x0163u, 0x0164u,
    0x0165u, 0x0168u, 0x0169u, 0x016Au, 0x016Bu, 0x016Cu, 0x016Du, 0x016Eu, 0x016Fu, 0x0170u, 0x0171u, 0x0172u,
    0x0173u, 0x0174u, 0x0175u, 0x0176u, 0x0177u, 0x0178u, 0x0179u, 0x017Au, 0x017Bu, 0x017Cu, 0x017Du, 0x017Eu,
    0x017Fu, 0x01A0u, 0x01A1u, 0x01AFu, 0x01B0u, 0x01C4u, 0x01C5u, 0x01C6u, 0x01C7u, 0x01C8u, 0x01C9u, 0x01CAu,
    0x01CBu, 0x01CCu, 0x01CDu, 0x01CEu, 0x01CFu, 0x01D0u, 0x01D1u, 0x01D2u, 0x01D3u, 0x01D4u, 0x01D5u, 0x01D6u,
    0x01D7u, 0x01D8u, 0x01D9u, 0x01DAu, 0x01DBu, 0x01DCu, 0x01DEu, 0x01DFu, 0x01E0u, 0x01E1u, 0x01E2u, 0x01E3u,
    0x01E6u, 0x01E7u, 0x01E8u, 0x01E9u, 0x01EAu, 0x01EBu, 0x01ECu, 0x01EDu, 0x01EEu, 0x01EFu, 0x01F0u, 0x01F1u,
    0x01F2u, 0x01F3u, 0x01F4u, 0x01F5u, 0x01F8u, 0x01F9u, 0x01FAu, 0x01FBu, 0x01FCu, 0x01FDu, 0x01FEu, 0x01FFu,
    0x0200u, 0x0201u, 0x0202u, 0x0203u, 0x0204u, 0x0205u, 0x0206u, 0x0207u, 0x0208u, 0x0209u, 0x020Au, 0x020Bu,
    0x020Cu, 0x020Du, 0x020Eu, 0x020Fu, 0x0210u, 0x0211u, 0x0212u, 0x0213u, 0x0214u, 0x0215u, 0x0216u, 0x0217u,
    0x0218u, 0x0219u, 0x021Au, 0x021Bu, 0x021Eu, 0x021Fu, 0x0226u, 0x0227u, 0x0228u, 0x0229u, 0x022Au, 0x022Bu,
    0x022Cu, 0x022Du, 0x022Eu, 0x022Fu, 0x0230u, 0x0231u, 0x0232u, 0x0233u, 0x02B0u, 0x02B1u, 0x02B2u, 0x02B3u,
    0x02B4u, 0x02B5u, 0x02B6u, 0x02B7u, 0x02B8u, 0x02D8u, 0x02D9u, 0x02DAu, 0x02DBu, 0x02DCu, 0x02DDu, 0x02E0u,
    0x02E1u, 0x02E2u, 0x02E3u, 0x02E4u, 0x0340u, 0x0341u, 0x0343u, 0x0344u, 0x0374u, 0x037Au, 0x037Eu, 0x0384u,
    0x0385u, 0x0386u, 0x0387u, 0x0388u, 0x0389u, 0x038Au, 0x038Cu, 0x038Eu, 0x038Fu, 0x0390u, 0x03AAu, 0x03ABu,
    0x03ACu, 0x03ADu, 0x03AEu, 0x03AFu, 0x03B0u, 0x03CAu, 0x03CBu, 0x03CCu, 0x03CDu, 0x03CEu, 0x03D0u, 0x03D1u,
    0x03D2u, 0x03D3u, 0x03D4u, 0x03D5u, 0x03D6u, 0x03F0u, 0x03F1u, 0x03F2u, 0x03F4u, 0x03F5u, 0x03F9u, 0x0400u,
    0x0401u, 0x0403u, 0x0407u, 0x040Cu, 0x040Du, 0x040Eu, 0x0419u, 0x0439u, 0x0450u, 0x0451u, 0x0453u, 0x0457u,
    0x045Cu, 0x045Du, 0x045Eu, 0x0476u, 0x0477u, 0x04C1u, 0x04C2u, 0x04D0u, 0x04D1u, 0x04D2u, 0x04D3u, 0x04D6u,
    0x04D7u, 0x04DAu, 0x04DBu, 0x04DCu, 0x04DDu, 0x04DEu, 0x04DFu, 0x04E2u, 0x04E3u, 0x04E4u, 0x04E5u, 0x04E6u,
    0x04E7u, 0x04EAu, 0x04EBu, 0x04ECu, 0x04EDu, 0x04EEu, 0x04EFu, 0x04F0u, 0x04F1u, 0x04F2u, 0x04F3u, 0x04F4u,
    0x04F5u, 0x04F8u, 0x04F9u, 0x0587u, 0x0622u, 0x0623u, 0x0624u, 0x0625u, 0x0626u, 0x0675u, 0x0676u, 0x0677u,
    0x0678u, 0x06C0u, 0x06C2u, 0x06D3u, 0x0929u, 0x0931u, 0x0934u, 0x0958u, 0x0959u, 0x095Au, 0x095Bu, 0x095Cu,
    0x095Du, 0x095Eu, 0x095Fu, 0x09CBu, 0x09CCu, 0x09DCu, 0x09DDu, 0x09DFu, 0x0A33u, 0x0A36u, 0x0A59u, 0x0A5Au,
    0x0A5Bu, 0x0A5Eu, 0x0B48u, 0x0B4Bu, 0x0B4Cu, 0x0B5Cu, 0x0B5Du, 0x0B94u, 0x0BCAu, 0x0BCBu, 0x0BCCu, 0x0C48u,
    0x0CC0u, 0x0CC7u, 0x0CC8u, 0x0CCAu, 0x0CCBu, 0x0D4Au, 0x0D4Bu, 0x0D4Cu, 0x0DDAu, 0x0DDCu, 0x0DDDu, 0x0DDEu,
    0x0E33u, 0x0EB3u, 0x0EDCu, 0x0EDDu, 0x0F0Cu, 0x0F43u, 0x0F4Du, 0x0F52u, 0x0F57u, 0x0F5Cu, 0x0F69u, 0x0F73u,
    0x0F75u, 0x0F76u, 0x0F77u, 0x0F78u, 0x0F79u, 0x0F81u, 0x0F93u, 0x0F9Du, 0x0FA2u, 0x0FA7u, 0x0FACu, 0x0FB9u,
    0x1026u, 0x10FCu, 0x1B06u, 0x1B08u, 0x1B0Au, 0x1B0Cu, 0x1B0Eu, 0x1B12u, 0x1B3Bu, 0x1B3Du, 0x1B40u, 0x1B41u,
    0x1B43u, 0x1D2Cu, 0x1D2Du, 0x1D2Eu, 0x1D30u, 0x1D31u, 0x1D32u, 0x1D33u, 0x1D34u, 0x1D35u, 0x1D36u, 0x1D37u,
    0x1D38u, 0x1D39u, 0x1D3Au, 0x1D3Cu, 0x1D3Du, 0x1D3Eu, 0x1D3Fu, 0x1D40u, 0x1D41u, 0x1D42u, 0x1D43u, 0x1D44u,
    0x1D45u, 0x1D46u, 0x1D47u, 0x1D48u, 0x1D49u, 0x1D4Au, 0x1D4Bu, 0x1D4Cu, 0x1D4Du, 0x1D4Fu, 0x1D50u, 0x1D51u,
    0x1D52u, 0x1D53u, 0x1D54u, 0x1D55u, 0x1D56u, 0x1D57u, 0x1D58u, 0x1D59u, 0x1D5Au, 0x1D5Bu, 0x1D5Cu, 0x1D5Du,
    0x1D5Eu, 0x1D5Fu, 0x1D60u, 0x1D61u, 0x1D62u, 0x1D63u, 0x1D64u, 0x1D65u, 0x1D66u, 0x1D67u, 0x1D68u, 0x1D69u,
    0x1D6Au, 0x1D78u, 0x1D9Bu, 0x1D9Cu, 0x1D9Du, 0x1D9Eu, 0x1D9Fu, 0x1DA0u, 0x1DA1u, 0x1DA2u, 0x1DA3u, 0x1DA4u,
    0x1DA5u, 0x1DA6u, 0x1DA7u, 0x1DA8u, 0x1DA9u, 0x1DAAu, 0x1DABu, 0x1DACu, 0x1DADu, 0x1DAEu, 0x1DAFu, 0x1DB0u,
    0x1DB1u, 0x1DB2u, 0x1DB3u, 0x1DB4u, 0x1DB5u, 0x1DB6u, 0x1DB7u, 0x1DB8u, 0x1DB9u, 0x1DBAu, 0x1DBBu, 0x1DBCu,
    0x1DBDu, 0x1DBEu, 0x1DBFu, 0x1E00u, 0x1E01u, 0x1E02u, 0x1E03u, 0x1E04u, 0x1E05u, 0x1E06u, 0x1E07u, 0x1E08u,
    0x1E09u, 0x1E0Au, 0x1E0Bu, 0x1E0Cu, 0x1E0Du, 0x1E0Eu, 0x1E0Fu, 0x1E10u, 0x1E11u, 0x1E12u, 0x1E13u, 0x1E14u,
    0x1E15u, 0x1E16u, 0x1E17u, 0x1E18u, 0x1E19u, 0x1E1Au, 0x1E1Bu, 0x1E1Cu, 0x1E1Du, 0x1E1Eu, 0x1E1Fu, 0x1E20u,
    0x1E21u, 0x1E22u, 0x1E23u, 0x1E24u, 0x1E25u, 0x1E26u, 0x1E27u, 0x1E28u, 0x1E29u, 0x1E2Au, 0x1E2Bu, 0x1E2Cu,
    0x1E2Du, 0x1E2Eu, 0x1E2Fu, 0x1E30u, 0x1E31u, 0x1E32u, 0x1E33u, 0x1E34u, 0x1E35u, 0x1E36u, 0x1E37u, 0x1E38u,
    0x1E39u, 0x1E3Au, 0x1E3Bu, 0x1E3Cu, 0x1E3Du, 0x1E3Eu, 0x1E3Fu, 0x1E40u, 0x1E41u, 0x1E42u, 0x1E43u, 0x1E44u,
    0x1E45u, 0x1E46u, 0x1E47u, 0x1E48u, 0x1E49u, 0x1E4Au, 0x1E4Bu, 0x1E4Cu, 0x1E4Du, 0x1E4Eu, 0x1E4Fu, 0x1E50u,
    0x1E51u, 0x1E52u, 0x1E53u, 0x1E54u, 0x1E55u, 0x1E56u, 0x1E57u, 0x1E58u, 0x1E59u, 0x1E5Au, 0x1E5Bu, 0x1E5Cu,
    0x1E5Du, 0x1E5Eu, 0x1E5Fu, 0x1E60u, 0x1E61u, 0x1E62u, 0x1E63u, 0x1E64u, 0x1E65u, 0x1E66u, 0x1E67u, 0x1E68u,
    0x1E69u, 0x1E6Au, 0x1E6Bu, 0x1E6Cu, 0x1E6Du, 0x1E6Eu, 0x1E6Fu, 0x1E70u, 0x1E71u, 0x1E72u, 0x1E73u, 0x1E74u,
    0x1E75u, 0x1E76u, 0x1E77u, 0x1E78u, 0x1E79u, 0x1E7Au, 0x1E7Bu, 0x1E7Cu, 0x1E7Du, 0x1E7Eu, 0x1E7Fu, 0x1E80u,
    0x1E81u, 0x1E82u, 0x1E83u, 0x1E84u, 0x1E85u, 0x1E86u, 0x1E87u, 0x1E88u, 0x1E89u, 0x1E8Au, 0x1E8Bu, 0x1E8Cu,
    0x1E8Du, 0x1E8Eu, 0x1E8Fu, 0x1E90u, 0x1E91u, 0x1E92u, 0x1E93u, 0x1E94u, 0x1E95u, 0x1E96u, 0x1E97u, 0x1E98u,
    0x1E99u, 0x1E9Au, 0x1E9Bu, 0x1EA0u, 0x1EA1u, 0x1EA2u, 0x1EA3u, 0x1EA4u, 0x1EA5u, 0x1EA6u, 0x1EA7u, 0x1EA8u,
    0x1EA9u, 0x1EAAu, 0x1EABu, 0x1EACu, 0x1EADu, 0x1EAEu, 0x1EAFu, 0x1EB0u, 0x1EB1u, 0x1EB2u, 0x1EB3u, 0x1EB4u,
    0x1EB5u, 0x1EB6u, 0x1EB7u, 0x1EB8u, 0x1EB9u, 0x1EBAu, 0x1EBBu, 0x1EBCu, 0x1EBDu, 0x1EBEu, 0x1EBFu, 0x1EC0u,
    0x1EC1u, 0x1EC2u, 0x1EC3u, 0x1EC4u, 0x1EC5u, 0x1EC6u, 0x1EC7u, 0x1EC8u, 0x1EC9u, 0x1ECAu, 0x1ECBu, 0x1ECCu,
    0x1ECDu, 0x1ECEu, 0x1ECFu, 0x1ED0u, 0x1ED1u, 0x1ED2u, 0x1ED3u, 0x1ED4u, 0x1ED5u, 0x1ED6u, 0x1ED7u, 0x1ED8u,
    0x1ED9u, 0x1EDAu, 0x1EDBu, 0x1EDCu, 0x1EDDu, 0x1EDEu, 0x1EDFu, 0x1EE0u, 0x1EE1u, 0x1EE2u, 0x1EE3u, 0x1EE4u,
    0x1EE5u, 0x1EE6u, 0x1EE7u, 0x1EE8u, 0x1EE9u, 0x1EEAu, 0x1EEBu, 0x1EECu, 0x1EEDu, 0x1EEEu, 0x1EEFu, 0x1EF0u,
    0x1EF1u, 0x1EF2u, 0x1EF3u, 0x1EF4u, 0x1EF5u, 0x1EF6u, 0x1EF7u, 0x1EF8u, 0x1EF9u, 0x1F00u, 0x1F01u, 0x1F02u,
    0x1F03u, 0x1F04u, 0x1F05u, 0x1F06u, 0x1F07u, 0x1F08u, 0x1F09u, 0x1F0Au, 0x1F0Bu, 0x1F0Cu, 0x1F0Du, 0x1F0Eu,
    0x1F0Fu, 0x1F10u, 0x1F11u, 0x1F12u, 0x1F13u, 0x1F14u, 0x1F15u, 0x1F18u, 0x1F19u, 0x1F1Au, 0x1F1Bu, 0x1F1Cu,
    0x1F1Du, 0x1F20u, 0x1F21u, 0x1F22u, 0x1F23u, 0x1F24u, 0x1F25u, 0x1F26u, 0x1F27u, 0x1F28u, 0x1F29u, 0x1F2Au,
    0x1F2Bu, 0x1F2Cu, 0x1F2Du, 0x1F2Eu, 0x1F2Fu, 0x1F30u, 0x1F31u, 0x1F32u, 0x1F33u, 0x1F34u, 0x1F35u, 0x1F36u,
    0x1F37u, 0x1F38u, 0x1F39u, 0x1F3Au, 0x1F3Bu, 0x1F3Cu, 0x1F3Du, 0x1F3Eu, 0x1F3Fu, 0x1F40u, 0x1F41u, 0x1F42u,
    0x1F43u, 0x1F44u, 0x1F45u, 0x1F48u, 0x1F49u, 0x1F4Au, 0x1F4Bu, 0x1F4Cu, 0x1F4Du, 0x1F50u, 0x1F51u, 0x1F52u,
    0x1F53u, 0x1F54u, 0x1F55u, 0x1F56u, 0x1F57u, 0x1F59u, 0x1F5Bu, 0x1F5Du, 0x1F5Fu, 0x1F60u, 0x1F61u, 0x1F62u,
    0x1F63u, 0x1F64u, 0x1F65u, 0x1F66u, 0x1F67u, 0x1F68u, 0x1F69u, 0x1F6Au, 0x1F6Bu, 0x1F6Cu, 0x1F6Du, 0x1F6Eu,
    0x1F6Fu, 0x1F70u, 0x1F71u, 0x1F72u, 0x1F73u, 0x1F74u, 0x1F75u, 0x1F76u, 0x1F77u, 0x1F78u, 0x1F79u, 0x1F7Au,
    0x1F7Bu, 0x1F7Cu, 0x1F7Du, 0x1F80u, 0x1F81u, 0x1F82u, 0x1F83u, 0x1F84u, 0x1F85u, 0x1F86u, 0x1F87u, 0x1F88u,
    0x1F89u, 0x1F8Au, 0x1F8Bu, 0x1F8Cu, 0x1F8Du, 0x1F8Eu, 0x1F8Fu, 0x1F90u, 0x1F91u, 0x1F92u, 0x1F93u, 0x1F94u,
    0x1F95u, 0x1F96u, 0x1F97u, 0x1F98u, 0x1F99u, 0x1F9Au, 0x1F9Bu, 0x1F9Cu, 0x1F9Du, 0x1F9Eu, 0x1F9Fu, 0x1FA0u,
    0x1FA1u, 0x1FA2u, 0x1FA3u, 0x1FA4u, 0x1FA5u, 0x1FA6u, 0x1FA7u, 0x1FA8u, 0x1FA9u, 0x1FAAu, 0x1FABu, 0x1FACu,
    0x1FADu, 0x1FAEu, 0x1FAFu, 0x1FB0u, 0x1FB1u, 0x1FB2u, 0x1FB3u, 0x1FB4u, 0x1FB6u, 0x1FB7u, 0x1FB8u, 0x1FB9u,
    0x1FBAu, 0x1FBBu, 0x1FBCu, 0x1FBDu, 0x1FBEu, 0x1FBFu, 0x1FC0u, 0x1FC1u, 0x1FC2u, 0x1FC3u, 0x1FC4u, 0x1FC6u,
    0x1FC7u, 0x1FC8u, 0x1FC9u, 0x1FCAu, 0x1FCBu, 0x1FCCu, 0x1FCDu, 0x1FCEu, 0x1FCFu, 0x1FD0u, 0x1FD1u, 0x1FD2u,
    0x1FD3u, 0x1FD6u, 0x1FD7u, 0x1FD8u, 0x1FD9u, 0x1FDAu, 0x1FDBu, 0x1FDDu, 0x1FDEu, 0x1FDFu, 0x1FE0u, 0x1FE1u,
    0x1FE2u, 0x1FE3u, 0x1FE4u, 0x1FE5u, 0x1FE6u, 0x1FE7u, 0x1FE8u, 0x1FE9u, 0x1FEAu, 0x1FEBu, 0x1FECu, 0x1FEDu,
    0x1FEEu, 0x1FEFu, 0x1FF2u, 0x1FF3u, 0x1FF4u, 0x1FF6u, 0x1FF7u, 0x1FF8u, 0x1FF9u, 0x1FFAu, 0x1FFBu, 0x1FFCu,
    0x1FFDu, 0x1FFEu, 0x2000u, 0x2001u, 0x2002u, 0x2003u, 0x2004u, 0x2005u, 0x2006u, 0x2007u, 0x2008u, 0x2009u,
    0x200Au, 0x2011u, 0x2017u, 0x2024u, 0x2025u, 0x2026u, 0x202Fu, 0x2033u, 0x2034u, 0x2036u, 0x2037u, 0x203Cu,
    0x203Eu, 0x2047u, 0x2048u, 0x2049u, 0x2057u, 0x205Fu, 0x2070u, 0x2071u, 0x2074u, 0x2075u, 0x2076u, 0x2077u,
    0x2078u, 0x2079u, 0x207Au, 0x207Bu, 0x207Cu, 0x207Du, 0x207Eu, 0x207Fu, 0x2080u, 0x2081u, 0x2082u, 0x2083u,
    0x2084u, 0x2085u, 0x2086u, 0x2087u, 0x2088u, 0x2089u, 0x208Au, 0x208Bu, 0x208Cu, 0x208Du, 0x208Eu, 0x2090u,
    0x2091u, 0x2092u, 0x2093u, 0x2094u, 0x2095u, 0x2096u, 0x2097u, 0x2098u, 0x2099u, 0x209Au, 0x209Bu, 0x209Cu,
    0x20A8u, 0x2100u, 0x2101u, 0x2102u, 0x2103u, 0x2105u, 0x2106u, 0x2107u, 0x2109u, 0x210Au, 0x210Bu, 0x210Cu,
    0x210Du, 0x210Eu, 0x210Fu, 0x2110u, 0x2111u, 0x2112u, 0x2113u, 0x2115u, 0x2116u, 0x2119u, 0x211Au, 0x211Bu,
    0x211Cu, 0x211Du, 0x2120u, 0x2121u, 0x2122u, 0x2124u, 0x2126u, 0x2128u, 0x212Au, 0x212Bu, 0x212Cu, 0x212Du,
    0x212Fu, 0x2130u, 0x2131u, 0x2133u, 0x2134u, 0x2135u, 0x2136u, 0x2137u, 0x2138u, 0x2139u, 0x213Bu, 0x213Cu,
    0x213Du, 0x213Eu, 0x213Fu, 0x2140u, 0x2145u, 0x2146u, 0x2147u, 0x2148u, 0x2149u, 0x2150u, 0x2151u, 0x2152u,
    0x2153u, 0x2154u, 0x2155u, 0x2156u, 0x2157u, 0x2158u, 0x2159u, 0x215Au, 0x215Bu, 0x215Cu, 0x215Du, 0x215Eu,
    0x215Fu, 0x2160u, 0x2161u, 0x2162u, 0x2163u, 0x2164u, 0x2165u, 0x2166u, 0x2167u, 0x2168u, 0x2169u, 0x216Au,
    0x216Bu, 0x216Cu, 0x216Du, 0x216Eu, 0x216Fu, 0x2170u, 0x2171u, 0x2172u, 0x2173u, 0x2174u, 0x2175u, 0x2176u,
    0x2177u, 0x2178u, 0x2179u, 0x217Au, 0x217Bu, 0x217Cu, 0x217Du, 0x217Eu, 0x217Fu, 0x2189u, 0x219Au, 0x219Bu,
    0x21AEu, 0x21CDu, 0x21CEu, 0x21CFu, 0x2204u, 0x2209u, 0x220Cu, 0x2224u, 0x2226u, 0x222Cu, 0x222Du, 0x222Fu,
    0x2230u, 0x2241u, 0x2244u, 0x2247u, 0x2249u, 0x2260u, 0x2262u, 0x226Du, 0x226Eu, 0x226Fu, 0x2270u, 0x2271u,
    0x2274u, 0x2275u, 0x2278u, 0x2279u, 0x2280u, 0x2281u, 0x2284u, 0x2285u, 0x2288u, 0x2289u, 0x22ACu, 0x22ADu,
    0x22AEu, 0x22AFu, 0x22E0u, 0x22E1u, 0x22E2u, 0x22E3u, 0x22EAu, 0x22EBu, 0x22ECu, 0x22EDu, 0x2329u, 0x232Au,
    0x2460u, 0x2461u, 0x2462u, 0x2463u, 0x2464u, 0x2465u, 0x2466u, 0x2467u, 0x2468u, 0x2469u, 0x246Au, 0x246Bu,
    0x246Cu, 0x246Du, 0x246Eu, 0x246Fu, 0x2470u, 0x2471u, 0x2472u, 0x2473u, 0x2474u, 0x2475u, 0x2476u, 0x2477u,
    0x2478u, 0x2479u, 0x247Au, 0x247Bu, 0x247Cu, 0x247Du, 0x247Eu, 0x247Fu, 0x2480u, 0x2481u, 0x2482u, 0x2483u,
    0x2484u, 0x2485u, 0x2486u, 0x2487u, 0x2488u, 0x2489u, 0x248Au, 0x248Bu, 0x248Cu, 0x248Du, 0x248Eu, 0x248Fu,
    0x2490u, 0x2491u, 0x2492u, 0x2493u, 0x2494u, 0x2495u, 0x2496u, 0x2497u, 0x2498u, 0x2499u, 0x249Au, 0x249Bu,
    0x249Cu, 0x249Du, 0x249Eu, 0x249Fu, 0x24A0u, 0x24A1u, 0x24A2u, 0x24A3u, 0x24A4u, 0x24A5u, 0x24A6u, 0x24A7u,
    0x24A8u, 0x24A9u, 0x24AAu, 0x24ABu, 0x24ACu, 0x24ADu, 0x24AEu, 0x24AFu, 0x24B0u, 0x24B1u, 0x24B2u, 0x24B3u,
    0x24B4u, 0x24B5u, 0x24B6u, 0x24B7u, 0x24B8u, 0x24B9u, 0x24BAu, 0x24BBu, 0x24BCu, 0x24BDu, 0x24BEu, 0x24BFu,
    0x24C0u, 0x24C1u, 0x24C2u, 0x24C3u, 0x24C4u, 0x24C5u, 0x24C6u, 0x24C7u, 0x24C8u, 0x24C9u, 0x24CAu, 0x24CBu,
    0x24CCu, 0x24CDu, 0x24CEu, 0x24CFu, 0x24D0u, 0x24D1u, 0x24D2u, 0x24D3u, 0x24D4u, 0x24D5u, 0x24D6u, 0x24D7u,
    0x24D8u, 0x24D9u, 0x24DAu, 0x24DBu, 0x24DCu, 0x24DDu, 0x24DEu, 0x24DFu, 0x24E0u, 0x24E1u, 0x24E2u, 0x24E3u,
    0x24E4u, 0x24E5u, 0x24E6u, 0x24E7u, 0x24E8u, 0x24E9u, 0x24EAu, 0x2A0Cu, 0x2A74u, 0x2A75u, 0x2A76u, 0x2ADCu,
    0x2C7Cu, 0x2C7Du, 0x2D6Fu, 0x2E9Fu, 0x2EF3u, 0x2F00u, 0x2F01u, 0x2F02u, 0x2F03u, 0x2F04u, 0x2F05u, 0x2F06u,
    0x2F07u, 0x2F08u, 0x2F09u, 0x2F0Au, 0x2F0Bu, 0x2F0Cu, 0x2F0Du, 0x2F0Eu, 0x2F0Fu, 0x2F10u, 0x2F11u, 0x2F12u,
    0x2F13u, 0x2F14u, 0x2F15u, 0x2F16u, 0x2F17u, 0x2F18u, 0x2F19u, 0x2F1Au, 0x2F1Bu, 0x2F1Cu, 0x2F1Du, 0x2F1Eu,
    0x2F1Fu, 0x2F20u, 0x2F21u, 0x2F22u, 0x2F23u, 0x2F24u, 0x2F25u, 0x2F26u, 0x2F27u, 0x2F28u, 0x2F29u, 0x2F2Au,
    0x2F2Bu, 0x2F2Cu, 0x2F2Du, 0x2F2Eu, 0x2F2Fu, 0x2F30u, 0x2F31u, 0x2F32u, 0x2F33u, 0x2F34u, 0x2F35u, 0x2F36u,
    0x2F37u, 0x2F38u, 0x2F39u, 0x2F3Au, 0x2F3Bu, 0x2F3Cu, 0x2F3Du, 0x2F3Eu, 0x2F3Fu, 0x2F40u, 0x2F41u, 0x2F42u,
    0x2F43u, 0x2F44u, 0x2F45u, 0x2F46u, 0x2F47u, 0x2F48u, 0x2F49u, 0x2F4Au, 0x2F4Bu, 0x2F4Cu, 0x2F4Du, 0x2F4Eu,
    0x2F4Fu, 0x2F50u, 0x2F51u, 0x2F52u, 0x2F53u, 0x2F54u, 0x2F55u, 0x2F56u, 0x2F57u, 0x2F58u, 0x2F59u, 0x2F5Au,
    0x2F5Bu, 0x2F5Cu, 0x2F5Du, 0x2F5Eu, 0x2F5Fu, 0x2F60u, 0x2F61u, 0x2F62u, 0x2F63u, 0x2F64u, 0x2F65u, 0x2F66u,
    0x2F67u, 0x2F68u, 0x2F69u, 0x2F6Au, 0x2F6Bu, 0x2F6Cu, 0x2F6Du, 0x2F6Eu, 0x2F6Fu, 0x2F70u, 0x2F71u, 0x2F72u,
    0x2F73u, 0x2F74u, 0x2F75u, 0x2F76u, 0x2F77u, 0x2F78u, 0x2F79u, 0x2F7Au, 0x2F7Bu, 0x2F7Cu, 0x2F7Du, 0x2F7Eu,
    0x2F7Fu, 0x2F80u, 0x2F81u, 0x2F82u, 0x2F83u, 0x2F84u, 0x2F85u, 0x2F86u, 0x2F87u, 0x2F88u, 0x2F89u, 0x2F8Au,
    0x2F8Bu, 0x2F8Cu, 0x2F8Du, 0x2F8Eu, 0x2F8Fu, 0x2F90u, 0x2F91u, 0x2F92u, 0x2F93u, 0x2F94u, 0x2F95u, 0x2F96u,
    0x2F97u, 0x2F98u, 0x2F99u, 0x2F9Au, 0x2F9Bu, 0x2F9Cu, 0x2F9Du, 0x2F9Eu, 0x2F9Fu, 0x2FA0u, 0x2FA1u, 0x2FA2u,
    0x2FA3u, 0x2FA4u, 0x2FA5u, 0x2FA6u, 0x2FA7u, 0x2FA8u, 0x2FA9u, 0x2FAAu, 0x2FABu, 0x2FACu, 0x2FADu, 0x2FAEu,
    0x2FAFu, 0x2FB0u, 0x2FB1u, 0x2FB2u, 0x2FB3u, 0x2FB4u, 0x2FB5u, 0x2FB6u, 0x2FB7u, 0x2FB8u, 0x2FB9u, 0x2FBAu,
    0x2FBBu, 0x2FBCu, 0x2FBDu, 0x2FBEu, 0x2FBFu, 0x2FC0u, 0x2FC1u, 0x2FC2u, 0x2FC3u, 0x2FC4u, 0x2FC5u, 0x2FC6u,
    0x2FC7u, 0x2FC8u, 0x2FC9u, 0x2FCAu, 0x2FCBu, 0x2FCCu, 0x2FCDu, 0x2FCEu, 0x2FCFu, 0x2FD0u, 0x2FD1u, 0x2FD2u,
    0x2FD3u, 0x2FD4u, 0x2FD5u, 0x3000u, 0x3036u, 0x3038u, 0x3039u, 0x303Au, 0x304Cu, 0x304Eu, 0x3050u, 0x3052u,
    0x3054u, 0x3056u, 0x3058u, 0x305Au, 0x305Cu, 0x305Eu, 0x3060u, 0x3062u, 0x3065u, 0x3067u, 0x3069u, 0x3070u,
    0x3071u, 0x3073u, 0x3074u, 0x3076u, 0x3077u, 0x3079u, 0x307Au, 0x307Cu, 0x307Du, 0x3094u, 0x309Bu, 0x309Cu,
    0x309Eu, 0x309Fu, 0x30ACu, 0x30AEu, 0x30B0u, 0x30B2u, 0x30B4u, 0x30B6u, 0x30B8u, 0x30BAu, 0x30BCu, 0x30BEu,
    0x30C0u, 0x30C2u, 0x30C5u, 0x30C7u, 0x30C9u, 0x30D0u, 0x30D1u, 0x30D3u, 0x30D4u, 0x30D6u, 0x30D7u, 0x30D9u,
    0x30DAu, 0x30DCu, 0x30DDu, 0x30F4u, 0x30F7u, 0x30F8u, 0x30F9u, 0x30FAu, 0x30FEu, 0x30FFu, 0x3131u, 0x3132u,
    0x3133u, 0x3134u, 0x3135u, 0x3136u, 0x3137u, 0x3138u, 0x3139u, 0x313Au, 0x313Bu, 0x313Cu, 0x313Du, 0x313Eu,
    0x313Fu, 0x3140u, 0x3141u, 0x3142u, 0x3143u, 0x3144u, 0x3145u, 0x3146u, 0x3147u, 0x3148u, 0x3149u, 0x314Au,
    0x314Bu, 0x314Cu, 0x314Du, 0x314Eu, 0x314Fu, 0x3150u, 0x3151u, 0x3152u, 0x3153u, 0x3154u, 0x3155u, 0x3156u,
    0x3157u, 0x3158u, 0x3159u, 0x315Au, 0x315Bu, 0x315Cu, 0x315Du, 0x315Eu, 0x315Fu, 0x3160u, 0x3161u, 0x3162u,
    0x3163u, 0x3164u, 0x3165u, 0x3166u, 0x3167u, 0x3168u, 0x3169u, 0x316Au, 0x316Bu, 0x316Cu, 0x316Du, 0x316Eu,
    0x316Fu, 0x3170u, 0x3171u, 0x3172u, 0x3173u, 0x3174u, 0x3175u, 0x3176u, 0x3177u, 0x3178u, 0x3179u, 0x317Au,
    0x317Bu, 0x317Cu, 0x317Du, 0x317Eu, 0x317Fu, 0x3180u, 0x3181u, 0x3182u, 0x3183u, 0x3184u, 0x3185u, 0x3186u,
    0x3187u, 0x3188u, 0x3189u, 0x318Au, 0x318Bu, 0x318Cu, 0x318Du, 0x318Eu, 0x3192u, 0x3193u, 0x3194u, 0x3195u,
    0x3196u, 0x3197u, 0x3198u, 0x3199u, 0x319Au, 0x319Bu, 0x319Cu, 0x319Du, 0x319Eu, 0x319Fu, 0x3200u, 0x3201u,
    0x3202u, 0x3203u, 0x3204u, 0x3205u, 0x3206u, 0x3207u, 0x3208u, 0x3209u, 0x320Au, 0x320Bu, 0x320Cu, 0x320Du,
    0x320Eu, 0x320Fu, 0x3210u, 0x3211u, 0x3212u, 0x3213u, 0x3214u, 0x3215u, 0x3216u, 0x3217u, 0x3218u, 0x3219u,
    0x321Au, 0x321Bu, 0x321Cu, 0x321Du, 0x321Eu, 0x3220u, 0x3221u, 0x3222u, 0x3223u, 0x3224u, 0x3225u, 0x3226u,
    0x3227u, 0x3228u, 0x3229u, 0x322Au, 0x322Bu, 0x322Cu, 0x322Du, 0x322Eu, 0x322Fu, 0x3230u, 0x3231u, 0x3232u,
    0x3233u, 0x3234u, 0x3235u, 0x3236u, 0x3237u, 0x3238u, 0x3239u, 0x323Au, 0x323Bu, 0x323Cu, 0x323Du, 0x323Eu,
    0x323Fu, 0x3240u, 0x3241u, 0x3242u, 0x3243u, 0x3244u, 0x3245u, 0x3246u, 0x3247u, 0x3250u, 0x3251u, 0x3252u,
    0x3253u, 0x3254u, 0x3255u, 0x3256u, 0x3257u, 0x3258u, 0x3259u, 0x325Au, 0x325Bu, 0x325Cu, 0x325Du, 0x325Eu,
    0x325Fu, 0x3260u, 0x3261u, 0x3262u, 0x3263u, 0x3264u, 0x3265u, 0x3266u, 0x3267u, 0x3268u, 0x3269u, 0x326Au,
    0x326Bu, 0x326Cu, 0x326Du, 0x326Eu, 0x326Fu, 0x3270u, 0x3271u, 0x3272u, 0x3273u, 0x3274u, 0x3275u, 0x3276u,
    0x3277u, 0x3278u, 0x3279u, 0x327Au, 0x327Bu, 0x327Cu, 0x327Du, 0x327Eu, 0x3280u, 0x3281u, 0x3282u, 0x3283u,
    0x3284u, 0x3285u, 0x3286u, 0x3287u, 0x3288u, 0x3289u, 0x328Au, 0x328Bu, 0x328Cu, 0x328Du, 0x328Eu, 0x328Fu,
    0x3290u, 0x3291u, 0x3292u, 0x3293u, 0x3294u, 0x3295u, 0x3296u, 0x3297u, 0x3298u, 0x3299u, 0x329Au, 0x329Bu,
    0x329Cu, 0x329Du, 0x329Eu, 0x329Fu, 0x32A0u, 0x32A1u, 0x32A2u, 0x32A3u, 0x32A4u, 0x32A5u, 0x32A6u, 0x32A7u,
    0x32A8u, 0x32A9u, 0x32AAu, 0x32ABu, 0x32ACu, 0x32ADu, 0x32AEu, 0x32AFu, 0x32B0u, 0x32B1u, 0x32B2u, 0x32B3u,
    0x32B4u, 0x32B5u, 0x32B6u, 0x32B7u, 0x32B8u, 0x32B9u, 0x32BAu, 0x32BBu, 0x32BCu, 0x32BDu, 0x32BEu, 0x32BFu,
    0x32C0u, 0x32C1u, 0x32C2u, 0x32C3u, 0x32C4u, 0x32C5u, 0x32C6u, 0x32C7u, 0x32C8u, 0x32C9u, 0x32CAu, 0x32CBu,
    0x32CCu, 0x32CDu, 0x32CEu, 0x32CFu, 0x32D0u, 0x32D1u, 0x32D2u, 0x32D3u, 0x32D4u, 0x32D5u, 0x32D6u, 0x32D7u,
    0x32D8u, 0x32D9u, 0x32DAu, 0x32DBu, 0x32DCu, 0x32DDu, 0x32DEu, 0x32DFu, 0x32E0u, 0x32E1u, 0x32E2u, 0x32E3u,
    0x32E4u, 0x32E5u, 0x32E6u, 0x32E7u, 0x32E8u, 0x32E9u, 0x32EAu, 0x32EBu, 0x32ECu, 0x32EDu, 0x32EEu, 0x32EFu,
    0x32F0u, 0x32F1u, 0x32F2u, 0x32F3u, 0x32F4u, 0x32F5u, 0x32F6u, 0x32F7u, 0x32F8u, 0x32F9u, 0x32FAu, 0x32FBu,
    0x32FCu, 0x32FDu, 0x32FEu, 0x32FFu, 0x3300u, 0x3301u, 0x3302u, 0x3303u, 0x3304u, 0x3305u, 0x3306u, 0x3307u,
    0x3308u, 0x3309u, 0x330Au, 0x330Bu, 0x330Cu, 0x330Du, 0x330Eu, 0x330Fu, 0x3310u, 0x3311u, 0x3312u, 0x3313u,
    0x3314u, 0x3315u, 0x3316u, 0x3317u, 0x3318u, 0x3319u, 0x331Au, 0x331Bu, 0x331Cu, 0x331Du, 0x331Eu, 0x331Fu,
    0x3320u, 0x3321u, 0x3322u, 0x3323u, 0x3324u, 0x3325u, 0x3326u, 0x3327u, 0x3328u, 0x3329u, 0x332Au, 0x332Bu,
    0x332Cu, 0x332Du, 0x332Eu, 0x332Fu, 0x3330u, 0x3331u, 0x3332u, 0x3333u, 0x3334u, 0x3335u, 0x3336u, 0x3337u,
    0x3338u, 0x3339u, 0x333Au, 0x333Bu, 0x333Cu, 0x333Du, 0x333Eu, 0x333Fu, 0x3340u, 0x3341u, 0x3342u, 0x3343u,
    0x3344u, 0x3345u, 0x3346u, 0x3347u, 0x3348u, 0x3349u, 0x334Au, 0x334Bu, 0x334Cu, 0x334Du, 0x334Eu, 0x334Fu,
    0x3350u, 0x3351u, 0x3352u, 0x3353u, 0x3354u, 0x3355u, 0x3356u, 0x3357u, 0x3358u, 0x3359u, 0x335Au, 0x335Bu,
    0x335Cu, 0x335Du, 0x335Eu, 0x335Fu, 0x3360u, 0x3361u, 0x3362u, 0x3363u, 0x3364u, 0x3365u, 0x3366u, 0x3367u,
    0x3368u, 0x3369u, 0x336Au, 0x336Bu, 0x336Cu, 0x336Du, 0x336Eu, 0x336Fu, 0x3370u, 0x3371u, 0x3372u, 0x3373u,
    0x3374u, 0x3375u, 0x3376u, 0x3377u, 0x3378u, 0x3379u, 0x337Au, 0x337Bu, 0x337Cu, 0x337Du, 0x337Eu, 0x337Fu,
    0x3380u, 0x3381u, 0x3382u, 0x3383u, 0x3384u, 0x3385u, 0x3386u, 0x3387u, 0x3388u, 0x3389u, 0x338Au, 0x338Bu,
    0x338Cu, 0x338Du, 0x338Eu, 0x338Fu, 0x3390u, 0x3391u, 0x3392u, 0x3393u, 0x3394u, 0x3395u, 0x3396u, 0x3397u,
    0x3398u, 0x3399u, 0x339Au, 0x339Bu, 0x339Cu, 0x339Du, 0x339Eu, 0x339Fu, 0x33A0u, 0x33A1u, 0x33A2u, 0x33A3u,
    0x33A4u, 0x33A5u, 0x33A6u, 0x33A7u, 0x33A8u, 0x33A9u, 0x33AAu, 0x33ABu, 0x33ACu, 0x33ADu, 0x33AEu, 0x33AFu,
    0x33B0u, 0x33B1u, 0x33B2u, 0x33B3u, 0x33B4u, 0x33B5u, 0x33B6u, 0x33B7u, 0x33B8u, 0x33B9u, 0x33BAu, 0x33BBu,
    0x33BCu, 0x33BDu, 0x33BEu, 0x33BFu, 0x33C0u, 0x33C1u, 0x33C2u, 0x33C3u, 0x33C4u, 0x33C5u, 0x33C6u, 0x33C7u,
    0x33C8u, 0x33C9u, 0x33CAu, 0x33CBu, 0x33CCu, 0x33CDu, 0x33CEu, 0x33CFu, 0x33D0u, 0x33D1u, 0x33D2u, 0x33D3u,
    0x33D4u, 0x33D5u, 0x33D6u, 0x33D7u, 0x33D8u, 0x33D9u, 0x33DAu, 0x33DBu, 0x33DCu, 0x33DDu, 0x33DEu, 0x33DFu,
    0x33E0u, 0x33E1u, 0x33E2u, 0x33E3u, 0x33E4u, 0x33E5u, 0x33E6u, 0x33E7u, 0x33E8u, 0x33E9u, 0x33EAu, 0x33EBu,
    0x33ECu, 0x33EDu, 0x33EEu, 0x33EFu, 0x33F0u, 0x33F1u, 0x33F2u, 0x33F3u, 0x33F4u, 0x33F5u, 0x33F6u, 0x33F7u,
    0x33F8u, 0x33F9u, 0x33FAu, 0x33FBu, 0x33FCu, 0x33FDu, 0x33FEu, 0x33FFu, 0xA69Cu, 0xA69Du, 0xA770u, 0xA7F2u,
    0xA7F3u, 0xA7F4u, 0xA7F8u, 0xA7F9u, 0xAB5Cu, 0xAB5Du, 0xAB5Eu, 0xAB5Fu, 0xAB69u, 0xF900u, 0xF901u, 0xF902u,
    0xF903u, 0xF904u, 0xF905u, 0xF906u, 0xF907u, 0xF908u, 0xF909u, 0xF90Au, 0xF90Bu, 0xF90Cu, 0xF90Du, 0xF90Eu,
    0xF90Fu, 0xF910u, 0xF911u, 0xF912u, 0xF913u, 0xF914u, 0xF915u, 0xF916u, 0xF917u, 0xF918u, 0xF919u, 0xF91Au,
    0xF91Bu, 0xF91Cu, 0xF91Du, 0xF91Eu, 0xF91Fu, 0xF920u, 0xF921u, 0xF922u, 0xF923u, 0xF924u, 0xF925u, 0xF926u,
    0xF927u, 0xF928u, 0xF929u, 0xF92Au, 0xF92Bu, 0xF92Cu, 0xF92Du, 0xF92Eu, 0xF92Fu, 0xF930u, 0xF931u, 0xF932u,
    0xF933u, 0xF934u, 0xF935u, 0xF936u, 0xF937u, 0xF938u, 0xF939u, 0xF93Au, 0xF93Bu, 0xF93Cu, 0xF93Du, 0xF93Eu,
    0xF93Fu, 0xF940u, 0xF941u, 0xF942u, 0xF943u, 0xF944u, 0xF945u, 0xF946u, 0xF947u, 0xF948u, 0xF949u, 0xF94Au,
    0xF94Bu, 0xF94Cu, 0xF94Du, 0xF94Eu, 0xF94Fu, 0xF950u, 0xF951u, 0xF952u, 0xF953u, 0xF954u, 0xF955u, 0xF956u,
    0xF957u, 0xF958u, 0xF959u, 0xF95Au, 0xF95Bu, 0xF95Cu, 0xF95Du, 0xF95Eu, 0xF95Fu, 0xF960u, 0xF961u, 0xF962u,
    0xF963u, 0xF964u, 0xF965u, 0xF966u, 0xF967u, 0xF968u, 0xF969u, 0xF96Au, 0xF96Bu, 0xF96Cu, 0xF96Du, 0xF96Eu,
    0xF96Fu, 0xF970u, 0xF971u, 0xF972u, 0xF973u, 0xF974u, 0xF975u, 0xF976u, 0xF977u, 0xF978u, 0xF979u, 0xF97Au,
    0xF97Bu, 0xF97Cu, 0xF97Du, 0xF97Eu, 0xF97Fu, 0xF980u, 0xF981u, 0xF982u, 0xF983u, 0xF984u, 0xF985u, 0xF986u,
    0xF987u, 0xF988u, 0xF989u, 0xF98Au, 0xF98Bu, 0xF98Cu, 0xF98Du, 0xF98Eu, 0xF98Fu, 0xF990u, 0xF991u, 0xF992u,
    0xF993u, 0xF994u, 0xF995u, 0xF996u, 0xF997u, 0xF998u, 0xF999u, 0xF99Au, 0xF99Bu, 0xF99Cu, 0xF99Du, 0xF99Eu,
    0xF99Fu, 0xF9A0u, 0xF9A1u, 0xF9A2u, 0xF9A3u, 0xF9A4u, 0xF9A5u, 0xF9A6u, 0xF9A7u, 0xF9A8u, 0xF9A9u, 0xF9AAu,
    0xF9ABu, 0xF9ACu, 0xF9ADu, 0xF9AEu, 0xF9AFu, 0xF9B0u, 0xF9B1u, 0xF9B2u, 0xF9B3u, 0xF9B4u, 0xF9B5u, 0xF9B6u,
    0xF9B7u, 0xF9B8u, 0xF9B9u, 0xF9BAu, 0xF9BBu, 0xF9BCu, 0xF9BDu, 0xF9BEu, 0xF9BFu, 0xF9C0u, 0xF9C1u, 0xF9C2u,
    0xF9C3u, 0xF9C4u, 0xF9C5u, 0xF9C6u, 0xF9C7u, 0xF9C8u, 0xF9C9u, 0xF9CAu, 0xF9CBu, 0xF9CCu, 0xF9CDu, 0xF9CEu,
    0xF9CFu, 0xF9D0u, 0xF9D1u, 0xF9D2u, 0xF9D3u, 0xF9D4u, 0xF9D5u, 0xF9D6u, 0xF9D7u, 0xF9D8u, 0xF9D9u, 0xF9DAu,
    0xF9DBu, 0xF9DCu, 0xF9DDu, 0xF9DEu, 0xF9DFu, 0xF9E0u, 0xF9E1u, 0xF9E2u, 0xF9E3u, 0xF9E4u, 0xF9E5u, 0xF9E6u,
    0xF9E7u, 0xF9E8u, 0xF9E9u, 0xF9EAu, 0xF9EBu, 0xF9ECu, 0xF9EDu, 0xF9EEu, 0xF9EFu, 0xF9F0u, 0xF9F1u, 0xF9F2u,
    0xF9F3u, 0xF9F4u, 0xF9F5u, 0xF9F6u, 0xF9F7u, 0xF9F8u, 0xF9F9u, 0xF9FAu, 0xF9FBu, 0xF9FCu, 0xF9FDu, 0xF9FEu,
    0xF9FFu, 0xFA00u, 0xFA01u, 0xFA02u, 0xFA03u, 0xFA04u, 0xFA05u, 0xFA06u, 0xFA07u, 0xFA08u, 0xFA09u, 0xFA0Au,
    0xFA0Bu, 0xFA0Cu, 0xFA0Du, 0xFA10u, 0xFA12u, 0xFA15u, 0xFA16u, 0xFA17u, 0xFA18u, 0xFA19u, 0xFA1Au, 0xFA1Bu,
    0xFA1Cu, 0xFA1Du, 0xFA1Eu, 0xFA20u, 0xFA22u, 0xFA25u, 0xFA26u, 0xFA2Au, 0xFA2Bu, 0xFA2Cu, 0xFA2Du, 0xFA2Eu,
    0xFA2Fu, 0xFA30u, 0xFA31u, 0xFA32u, 0xFA33u, 0xFA34u, 0xFA35u, 0xFA36u, 0xFA37u, 0xFA38u, 0xFA39u, 0xFA3Au,
    0xFA3Bu, 0xFA3Cu, 0xFA3Du, 0xFA3Eu, 0xFA3Fu, 0xFA40u, 0xFA41u, 0xFA42u, 0xFA43u, 0xFA44u, 0xFA45u, 0xFA46u,
    0xFA47u, 0xFA48u, 0xFA49u, 0xFA4Au, 0xFA4Bu, 0xFA4Cu, 0xFA4Du, 0xFA4Eu, 0xFA4Fu, 0xFA50u, 0xFA51u, 0xFA52u,
    0xFA53u, 0xFA54u, 0xFA55u, 0xFA56u, 0xFA57u, 0xFA58u, 0xFA59u, 0xFA5Au, 0xFA5Bu, 0xFA5Cu, 0xFA5Du, 0xFA5Eu,
    0xFA5Fu, 0xFA60u, 0xFA61u, 0xFA62u, 0xFA63u, 0xFA64u, 0xFA65u, 0xFA66u, 0xFA67u, 0xFA68u, 0xFA69u, 0xFA6Au,
    0xFA6Bu, 0xFA6Du, 0xFA70u, 0xFA71u, 0xFA72u, 0xFA73u, 0xFA74u, 0xFA75u, 0xFA76u, 0xFA77u, 0xFA78u, 0xFA79u,
    0xFA7Au, 0xFA7Bu, 0xFA7Cu, 0xFA7Du, 0xFA7Eu, 0xFA7Fu, 0xFA80u, 0xFA81u, 0xFA82u, 0xFA83u, 0xFA84u, 0xFA85u,
    0xFA86u, 0xFA87u, 0xFA88u, 0xFA89u, 0xFA8Au, 0xFA8Bu, 0xFA8Cu, 0xFA8Du, 0xFA8Eu, 0xFA8Fu, 0xFA90u, 0xFA91u,
    0xFA92u, 0xFA93u, 0xFA94u, 0xFA95u, 0xFA96u, 0xFA97u, 0xFA98u, 0xFA99u, 0xFA9Au, 0xFA9Bu, 0xFA9Cu, 0xFA9Du,
    0xFA9Eu, 0xFA9Fu, 0xFAA0u, 0xFAA1u, 0xFAA2u, 0xFAA3u, 0xFAA4u, 0xFAA5u, 0xFAA6u, 0xFAA7u, 0xFAA8u, 0xFAA9u,
    0xFAAAu, 0xFAABu, 0xFAACu, 0xFAADu, 0xFAAEu, 0xFAAFu, 0xFAB0u, 0xFAB1u, 0xFAB2u, 0xFAB3u, 0xFAB4u, 0xFAB5u,
    0xFAB6u, 0xFAB7u, 0xFAB8u, 0xFAB9u, 0xFABAu, 0xFABBu, 0xFABCu, 0xFABDu, 0xFABEu, 0xFABFu, 0xFAC0u, 0xFAC1u,
    0xFAC2u, 0xFAC3u, 0xFAC4u, 0xFAC5u, 0xFAC6u, 0xFAC7u, 0xFAC8u, 0xFAC9u, 0xFACAu, 0xFACBu, 0xFACCu, 0xFACDu,
    0xFACEu, 0xFAD2u, 0xFAD3u, 0xFAD4u, 0xFAD8u, 0xFAD9u, 0xFB00u, 0xFB01u, 0xFB02u, 0xFB03u, 0xFB04u, 0xFB05u,
    0xFB06u, 0xFB13u, 0xFB14u, 0xFB15u, 0xFB16u, 0xFB17u, 0xFB1Du, 0xFB1Fu, 0xFB20u, 0xFB21u, 0xFB22u, 0xFB23u,
    0xFB24u, 0xFB25u, 0xFB26u, 0xFB27u, 0xFB28u, 0xFB29u, 0xFB2Au, 0xFB2Bu, 0xFB2Cu, 0xFB2Du, 0xFB2Eu, 0xFB2Fu,
    0xFB30u, 0xFB31u, 0xFB32u, 0xFB33u, 0xFB34u, 0xFB35u, 0xFB36u, 0xFB38u, 0xFB39u, 0xFB3Au, 0xFB3Bu, 0xFB3Cu,
    0xFB3Eu, 0xFB40u, 0xFB41u, 0xFB43u, 0xFB44u, 0xFB46u, 0xFB47u, 0xFB48u, 0xFB49u, 0xFB4Au, 0xFB4Bu, 0xFB4Cu,
    0xFB4Du, 0xFB4Eu, 0xFB4Fu, 0xFB50u, 0xFB51u, 0xFB52u, 0xFB53u, 0xFB54u, 0xFB55u, 0xFB56u, 0xFB57u, 0xFB58u,
    0xFB59u, 0xFB5Au, 0xFB5Bu, 0xFB5Cu, 0xFB5Du, 0xFB5Eu, 0xFB5Fu, 0xFB60u, 0xFB61u, 0xFB62u, 0xFB63u, 0xFB64u,
    0xFB65u, 0xFB66u, 0xFB67u, 0xFB68u, 0xFB69u, 0xFB6Au, 0xFB6Bu, 0xFB6Cu, 0xFB6Du, 0xFB6Eu, 0xFB6Fu, 0xFB70u,
    0xFB71u, 0xFB72u, 0xFB73u, 0xFB74u, 0xFB75u, 0xFB76u, 0xFB77u, 0xFB78u, 0xFB79u, 0xFB7Au, 0xFB7Bu, 0xFB7Cu,
    0xFB7Du, 0xFB7Eu, 0xFB7Fu, 0xFB80u, 0xFB81u, 0xFB82u, 0xFB83u, 0xFB84u, 0xFB85u, 0xFB86u, 0xFB87u, 0xFB88u,
    0xFB89u, 0xFB8Au, 0xFB8Bu, 0xFB8Cu, 0xFB8Du, 0xFB8Eu, 0xFB8Fu, 0xFB90u, 0xFB91u, 0xFB92u, 0xFB93u, 0xFB94u,
    0xFB95u, 0xFB96u, 0xFB97u, 0xFB98u, 0xFB99u, 0xFB9Au, 0xFB9Bu, 0xFB9Cu, 0xFB9Du, 0xFB9Eu, 0xFB9Fu, 0xFBA0u,
    0xFBA1u, 0xFBA2u, 0xFBA3u, 0xFBA4u, 0xFBA5u, 0xFBA6u, 0xFBA7u, 0xFBA8u, 0xFBA9u, 0xFBAAu, 0xFBABu, 0xFBACu,
    0xFBADu, 0xFBAEu, 0xFBAFu, 0xFBB0u, 0xFBB1u, 0xFBD3u, 0xFBD4u, 0xFBD5u, 0xFBD6u, 0xFBD7u, 0xFBD8u, 0xFBD9u,
    0xFBDAu, 0xFBDBu, 0xFBDCu, 0xFBDDu, 0xFBDEu, 0xFBDFu, 0xFBE0u, 0xFBE1u, 0xFBE2u, 0xFBE3u, 0xFBE4u, 0xFBE5u,
    0xFBE6u, 0xFBE7u, 0xFBE8u, 0xFBE9u, 0xFBEAu, 0xFBEBu, 0xFBECu, 0xFBEDu, 0xFBEEu, 0xFBEFu, 0xFBF0u, 0xFBF1u,
    0xFBF2u, 0xFBF3u, 0xFBF4u, 0xFBF5u, 0xFBF6u, 0xFBF7u, 0xFBF8u, 0xFBF9u, 0xFBFAu, 0xFBFBu, 0xFBFCu, 0xFBFDu,
    0xFBFEu, 0xFBFFu, 0xFC00u, 0xFC01u, 0xFC02u, 0xFC03u, 0xFC04u, 0xFC05u, 0xFC06u, 0xFC07u, 0xFC08u, 0xFC09u,
    0xFC0Au, 0xFC0Bu, 0xFC0Cu, 0xFC0Du, 0xFC0Eu, 0xFC0Fu, 0xFC10u, 0xFC11u, 0xFC12u, 0xFC13u, 0xFC14u, 0xFC15u,
    0xFC16u, 0xFC17u, 0xFC18u, 0xFC19u, 0xFC1Au, 0xFC1Bu, 0xFC1Cu, 0xFC1Du, 0xFC1Eu, 0xFC1Fu, 0xFC20u, 0xFC21u,
    0xFC22u, 0xFC23u, 0xFC24u, 0xFC25u, 0xFC26u, 0xFC27u, 0xFC28u, 0xFC29u, 0xFC2Au, 0xFC2Bu, 0xFC2Cu, 0xFC2Du,
    0xFC2Eu, 0xFC2Fu, 0xFC30u, 0xFC31u, 0xFC32u, 0xFC33u, 0xFC34u, 0xFC35u, 0xFC36u, 0xFC37u, 0xFC38u, 0xFC39u,
    0xFC3Au, 0xFC3Bu, 0xFC3Cu, 0xFC3Du, 0xFC3Eu, 0xFC3Fu, 0xFC40u, 0xFC41u, 0xFC42u, 0xFC43u, 0xFC44u, 0xFC45u,
    0xFC46u, 0xFC47u, 0xFC48u, 0xFC49u, 0xFC4Au, 0xFC4Bu, 0xFC4Cu, 0xFC4Du, 0xFC4Eu, 0xFC4Fu, 0xFC50u, 0xFC51u,
    0xFC52u, 0xFC53u, 0xFC54u, 0xFC55u, 0xFC56u, 0xFC57u, 0xFC58u, 0xFC59u, 0xFC5Au, 0xFC5Bu, 0xFC5Cu, 0xFC5Du,
    0xFC5Eu, 0xFC5Fu, 0xFC60u, 0xFC61u, 0xFC62u, 0xFC63u, 0xFC64u, 0xFC65u, 0xFC66u, 0xFC67u, 0xFC68u, 0xFC69u,
    0xFC6Au, 0xFC6Bu, 0xFC6Cu, 0xFC6Du, 0xFC6Eu, 0xFC6Fu, 0xFC70u, 0xFC71u, 0xFC72u, 0xFC73u, 0xFC74u, 0xFC75u,
    0xFC76u, 0xFC77u, 0xFC78u, 0xFC79u, 0xFC7Au, 0xFC7Bu, 0xFC7Cu, 0xFC7Du, 0xFC7Eu, 0xFC7Fu, 0xFC80u, 0xFC81u,
    0xFC82u, 0xFC83u, 0xFC84u, 0xFC85u, 0xFC86u, 0xFC87u, 0xFC88u, 0xFC89u, 0xFC8Au, 0xFC8Bu, 0xFC8Cu, 0xFC8Du,
    0xFC8Eu, 0xFC8Fu, 0xFC90u, 0xFC91u, 0xFC92u, 0xFC93u, 0xFC94u, 0xFC95u, 0xFC96u, 0xFC97u, 0xFC98u, 0xFC99u,
    0xFC9Au, 0xFC9Bu, 0xFC9Cu, 0xFC9Du, 0xFC9Eu, 0xFC9Fu, 0xFCA0u, 0xFCA1u, 0xFCA2u, 0xFCA3u, 0xFCA4u, 0xFCA5u,
    0xFCA6u, 0xFCA7u, 0xFCA8u, 0xFCA9u, 0xFCAAu, 0xFCABu, 0xFCACu, 0xFCADu, 0xFCAEu, 0xFCAFu, 0xFCB0u, 0xFCB1u,
    0xFCB2u, 0xFCB3u, 0xFCB4u, 0xFCB5u, 0xFCB6u, 0xFCB7u, 0xFCB8u, 0xFCB9u, 0xFCBAu, 0xFCBBu, 0xFCBCu, 0xFCBDu,
    0xFCBEu, 0xFCBFu, 0xFCC0u, 0xFCC1u, 0xFCC2u, 0xFCC3u, 0xFCC4u, 0xFCC5u, 0xFCC6u, 0xFCC7u, 0xFCC8u, 0xFCC9u,
    0xFCCAu, 0xFCCBu, 0xFCCCu, 0xFCCDu, 0xFCCEu, 0xFCCFu, 0xFCD0u, 0xFCD1u, 0xFCD2u, 0xFCD3u, 0xFCD4u, 0xFCD5u,
    0xFCD6u, 0xFCD7u, 0xFCD8u, 0xFCD9u, 0xFCDAu, 0xFCDBu, 0xFCDCu, 0xFCDDu, 0xFCDEu, 0xFCDFu, 0xFCE0u, 0xFCE1u,
    0xFCE2u, 0xFCE3u, 0xFCE4u, 0xFCE5u, 0xFCE6u, 0xFCE7u, 0xFCE8u, 0xFCE9u, 0xFCEAu, 0xFCEBu, 0xFCECu, 0xFCEDu,
    0xFCEEu, 0xFCEFu, 0xFCF0u, 0xFCF1u, 0xFCF2u, 0xFCF3u, 0xFCF4u, 0xFCF5u, 0xFCF6u, 0xFCF7u, 0xFCF8u, 0xFCF9u,
    0xFCFAu, 0xFCFBu, 0xFCFCu, 0xFCFDu, 0xFCFEu, 0xFCFFu, 0xFD00u, 0xFD01u, 0xFD02u, 0xFD03u, 0xFD04u, 0xFD05u,
    0xFD06u, 0xFD07u, 0xFD08u, 0xFD09u, 0xFD0Au, 0xFD0Bu, 0xFD0Cu, 0xFD0Du, 0xFD0Eu, 0xFD0Fu, 0xFD10u, 0xFD11u,
    0xFD12u, 0xFD13u, 0xFD14u, 0xFD15u, 0xFD16u, 0xFD17u, 0xFD18u, 0xFD19u, 0xFD1Au, 0xFD1Bu, 0xFD1Cu, 0xFD1Du,
    0xFD1Eu, 0xFD1Fu, 0xFD20u, 0xFD21u, 0xFD22u, 0xFD23u, 0xFD24u, 0xFD25u, 0xFD26u, 0xFD27u, 0xFD28u, 0xFD29u,
    0xFD2Au, 0xFD2Bu, 0xFD2Cu, 0xFD2Du, 0xFD2Eu, 0xFD2Fu, 0xFD30u, 0xFD31u, 0xFD32u, 0xFD33u, 0xFD34u, 0xFD35u,
    0xFD36u, 0xFD37u, 0xFD38u, 0xFD39u, 0xFD3Au, 0xFD3Bu, 0xFD3Cu, 0xFD3Du, 0xFD50u, 0xFD51u, 0xFD52u, 0xFD53u,
    0xFD54u, 0xFD55u, 0xFD56u, 0xFD57u, 0xFD58u, 0xFD59u, 0xFD5Au, 0xFD5Bu, 0xFD5Cu, 0xFD5Du, 0xFD5Eu, 0xFD5Fu,
    0xFD60u, 0xFD61u, 0xFD62u, 0xFD63u, 0xFD64u, 0xFD65u, 0xFD66u, 0xFD67u, 0xFD68u, 0xFD69u, 0xFD6Au, 0xFD6Bu,
    0xFD6Cu, 0xFD6Du, 0xFD6Eu, 0xFD6Fu, 0xFD70u, 0xFD71u, 0xFD72u, 0xFD73u, 0xFD74u, 0xFD75u, 0xFD76u, 0xFD77u,
    0xFD78u, 0xFD79u, 0xFD7Au, 0xFD7Bu, 0xFD7Cu, 0xFD7Du, 0xFD7Eu, 0xFD7Fu, 0xFD80u, 0xFD81u, 0xFD82u, 0xFD83u,
    0xFD84u, 0xFD85u, 0xFD86u, 0xFD87u, 0xFD88u, 0xFD89u, 0xFD8Au, 0xFD8Bu, 0xFD8Cu, 0xFD8Du, 0xFD8Eu, 0xFD8Fu,
    0xFD92u, 0xFD93u, 0xFD94u, 0xFD95u, 0xFD96u, 0xFD97u, 0xFD98u, 0xFD99u, 0xFD9Au, 0xFD9Bu, 0xFD9Cu, 0xFD9Du,
    0xFD9Eu, 0xFD9Fu, 0xFDA0u, 0xFDA1u, 0xFDA2u, 0xFDA3u, 0xFDA4u, 0xFDA5u, 0xFDA6u, 0xFDA7u, 0xFDA8u, 0xFDA9u,
    0xFDAAu, 0xFDABu, 0xFDACu, 0xFDADu, 0xFDAEu, 0xFDAFu, 0xFDB0u, 0xFDB1u, 0xFDB2u, 0xFDB3u, 0xFDB4u, 0xFDB5u,
    0xFDB6u, 0xFDB7u, 0xFDB8u, 0xFDB9u, 0xFDBAu, 0xFDBBu, 0xFDBCu, 0xFDBDu, 0xFDBEu, 0xFDBFu, 0xFDC0u, 0xFDC1u,
    0xFDC2u, 0xFDC3u, 0xFDC4u, 0xFDC5u, 0xFDC6u, 0xFDC7u, 0xFDF0u, 0xFDF1u, 0xFDF2u, 0xFDF3u, 0xFDF4u, 0xFDF5u,
    0xFDF6u, 0xFDF7u, 0xFDF8u, 0xFDF9u, 0xFDFAu, 0xFDFBu, 0xFDFCu, 0xFE10u, 0xFE11u, 0xFE12u, 0xFE13u, 0xFE14u,
    0xFE15u, 0xFE16u, 0xFE17u, 0xFE18u, 0xFE19u, 0xFE30u, 0xFE31u, 0xFE32u, 0xFE33u, 0xFE34u, 0xFE35u, 0xFE36u,
    0xFE37u, 0xFE38u, 0xFE39u, 0xFE3Au, 0xFE3Bu, 0xFE3Cu, 0xFE3Du, 0xFE3Eu, 0xFE3Fu, 0xFE40u, 0xFE41u, 0xFE42u,
    0xFE43u, 0xFE44u, 0xFE47u, 0xFE48u, 0xFE49u, 0xFE4Au, 0xFE4Bu, 0xFE4Cu, 0xFE4Du, 0xFE4Eu, 0xFE4Fu, 0xFE50u,
    0xFE51u, 0xFE52u, 0xFE54u, 0xFE55u, 0xFE56u, 0xFE57u, 0xFE58u, 0xFE59u, 0xFE5Au, 0xFE5Bu, 0xFE5Cu, 0xFE5Du,
    0xFE5Eu, 0xFE5Fu, 0xFE60u, 0xFE61u, 0xFE62u, 0xFE63u, 0xFE64u, 0xFE65u, 0xFE66u, 0xFE68u, 0xFE69u, 0xFE6Au,
    0xFE6Bu, 0xFE70u, 0xFE71u, 0xFE72u, 0xFE74u, 0xFE76u, 0xFE77u, 0xFE78u, 0xFE79u, 0xFE7Au, 0xFE7Bu, 0xFE7Cu,
    0xFE7Du, 0xFE7Eu, 0xFE7Fu, 0xFE80u, 0xFE81u, 0xFE82u, 0xFE83u, 0xFE84u, 0xFE85u, 0xFE86u, 0xFE87u, 0xFE88u,
    0xFE89u, 0xFE8Au, 0xFE8Bu, 0xFE8Cu, 0xFE8Du, 0xFE8Eu, 0xFE8Fu, 0xFE90u, 0xFE91u, 0xFE92u, 0xFE93u, 0xFE94u,
    0xFE95u, 0xFE96u, 0xFE97u, 0xFE98u, 0xFE99u, 0xFE9Au, 0xFE9Bu, 0xFE9Cu, 0xFE9Du, 0xFE9Eu, 0xFE9Fu, 0xFEA0u,
    0xFEA1u, 0xFEA2u, 0xFEA3u, 0xFEA4u, 0xFEA5u, 0xFEA6u, 0xFEA7u, 0xFEA8u, 0xFEA9u, 0xFEAAu, 0xFEABu, 0xFEACu,
    0xFEADu, 0xFEAEu, 0xFEAFu, 0xFEB0u, 0xFEB1u, 0xFEB2u, 0xFEB3u, 0xFEB4u, 0xFEB5u, 0xFEB6u, 0xFEB7u, 0xFEB8u,
    0xFEB9u, 0xFEBAu, 0xFEBBu, 0xFEBCu, 0xFEBDu, 0xFEBEu, 0xFEBFu, 0xFEC0u, 0xFEC1u, 0xFEC2u, 0xFEC3u, 0xFEC4u,
    0xFEC5u, 0xFEC6u, 0xFEC7u, 0xFEC8u, 0xFEC9u, 0xFECAu, 0xFECBu, 0xFECCu, 0xFECDu, 0xFECEu, 0xFECFu, 0xFED0u,
    0xFED1u, 0xFED2u, 0xFED3u, 0xFED4u, 0xFED5u, 0xFED6u, 0xFED7u, 0xFED8u, 0xFED9u, 0xFEDAu, 0xFEDBu, 0xFEDCu,
    0xFEDDu, 0xFEDEu, 0xFEDFu, 0xFEE0u, 0xFEE1u, 0xFEE2u, 0xFEE3u, 0xFEE4u, 0xFEE5u, 0xFEE6u, 0xFEE7u, 0xFEE8u,
    0xFEE9u, 0xFEEAu, 0xFEEBu, 0xFEECu, 0xFEEDu, 0xFEEEu, 0xFEEFu, 0xFEF0u, 0xFEF1u, 0xFEF2u, 0xFEF3u, 0xFEF4u,
    0xFEF5u, 0xFEF6u, 0xFEF7u, 0xFEF8u, 0xFEF9u, 0xFEFAu, 0xFEFBu, 0xFEFCu, 0xFF01u, 0xFF02u, 0xFF03u, 0xFF04u,
    0xFF05u, 0xFF06u, 0xFF07u, 0xFF08u, 0xFF09u, 0xFF0Au, 0xFF0Bu, 0xFF0Cu, 0xFF0Du, 0xFF0Eu, 0xFF0Fu, 0xFF10u,
    0xFF11u, 0xFF12u, 0xFF13u, 0xFF14u, 0xFF15u, 0xFF16u, 0xFF17u, 0xFF18u, 0xFF19u, 0xFF1Au, 0xFF1Bu, 0xFF1Cu,
    0xFF1Du, 0xFF1Eu, 0xFF1Fu, 0xFF20u, 0xFF21u, 0xFF22u, 0xFF23u, 0xFF24u, 0xFF25u, 0xFF26u, 0xFF27u, 0xFF28u,
    0xFF29u, 0xFF2Au, 0xFF2Bu, 0xFF2Cu, 0xFF2Du, 0xFF2Eu, 0xFF2Fu, 0xFF30u, 0xFF31u, 0xFF32u, 0xFF33u, 0xFF34u,
    0xFF35u, 0xFF36u, 0xFF37u, 0xFF38u, 0xFF39u, 0xFF3Au, 0xFF3Bu, 0xFF3Cu, 0xFF3Du, 0xFF3Eu, 0xFF3Fu, 0xFF40u,
    0xFF41u, 0xFF42u, 0xFF43u, 0xFF44u, 0xFF45u, 0xFF46u, 0xFF47u, 0xFF48u, 0xFF49u, 0xFF4Au, 0xFF4Bu, 0xFF4Cu,
    0xFF4Du, 0xFF4Eu, 0xFF4Fu, 0xFF50u, 0xFF51u, 0xFF52u, 0xFF53u, 0xFF54u, 0xFF55u, 0xFF56u, 0xFF57u, 0xFF58u,
    0xFF59u, 0xFF5Au, 0xFF5Bu, 0xFF5Cu, 0xFF5Du, 0xFF5Eu, 0xFF5Fu, 0xFF60u, 0xFF61u, 0xFF62u, 0xFF63u, 0xFF64u,
    0xFF65u, 0xFF66u, 0xFF67u, 0xFF68u, 0xFF69u, 0xFF6Au, 0xFF6Bu, 0xFF6Cu, 0xFF6Du, 0xFF6Eu, 0xFF6Fu, 0xFF70u,
    0xFF71u, 0xFF72u, 0xFF73u, 0xFF74u, 0xFF75u, 0xFF76u, 0xFF77u, 0xFF78u, 0xFF79u, 0xFF7Au, 0xFF7Bu, 0xFF7Cu,
    0xFF7Du, 0xFF7Eu, 0xFF7Fu, 0xFF80u, 0xFF81u, 0xFF82u, 0xFF83u, 0xFF84u, 0xFF85u, 0xFF86u, 0xFF87u, 0xFF88u,
    0xFF89u, 0xFF8Au, 0xFF8Bu, 0xFF8Cu, 0xFF8Du, 0xFF8Eu, 0xFF8Fu, 0xFF90u, 0xFF91u, 0xFF92u, 0xFF93u, 0xFF94u,
    0xFF95u, 0xFF96u, 0xFF97u, 0xFF98u, 0xFF99u, 0xFF9Au, 0xFF9Bu, 0xFF9Cu, 0xFF9Du, 0xFF9Eu, 0xFF9Fu, 0xFFA0u,
    0xFFA1u, 0xFFA2u, 0xFFA3u, 0xFFA4u, 0xFFA5u, 0xFFA6u, 0xFFA7u, 0xFFA8u, 0xFFA9u, 0xFFAAu, 0xFFABu, 0xFFACu,
    0xFFADu, 0xFFAEu, 0xFFAFu, 0xFFB0u, 0xFFB1u, 0xFFB2u, 0xFFB3u, 0xFFB4u, 0xFFB5u, 0xFFB6u, 0xFFB7u, 0xFFB8u,
    0xFFB9u, 0xFFBAu, 0xFFBBu, 0xFFBCu, 0xFFBDu, 0xFFBEu, 0xFFC2u, 0xFFC3u, 0xFFC4u, 0xFFC5u, 0xFFC6u, 0xFFC7u,
    0xFFCAu, 0xFFCBu, 0xFFCCu, 0xFFCDu, 0xFFCEu, 0xFFCFu, 0xFFD2u, 0xFFD3u, 0xFFD4u, 0xFFD5u, 0xFFD6u, 0xFFD7u,
    0xFFDAu, 0xFFDBu, 0xFFDCu, 0xFFE0u, 0xFFE1u, 0xFFE2u, 0xFFE3u, 0xFFE4u, 0xFFE5u, 0xFFE6u, 0xFFE8u, 0xFFE9u,
    0xFFEAu, 0xFFEBu, 0xFFECu, 0xFFEDu, 0xFFEEu
};

static const uint32_t k_st3_nfkd_desc[3881] = {
    0x000001u, 0x000022u, 0x000061u, 0x000082u, 0x0000C1u, 0x0000E1u, 0x000102u, 0x000141u, 0x000162u, 0x0001A1u,
    0x0001C1u, 0x0001E3u, 0x000243u, 0x0002A3u, 0x000302u, 0x000342u, 0x000382u, 0x0003C2u, 0x000402u, 0x000442u,
    0x000482u, 0x0004C2u, 0x000502u, 0x000542u, 0x000582u, 0x0005C2u, 0x000602u, 0x000642u, 0x000682u, 0x0006C2u,
    0x000702u, 0x000742u, 0x000782u, 0x0007C2u, 0x000802u, 0x000842u, 0x000882u, 0x0008C2u, 0x000902u, 0x000942u,
    0x000982u, 0x0009C2u, 0x000A02u, 0x000A42u, 0x000A82u, 0x000AC2u, 0x000B02u, 0x000B42u, 0x000B82u, 0x000BC2u,
    0x000C02u, 0x000C42u, 0x000C82u, 0x000CC2u, 0x000D02u, 0x000D42u, 0x000D82u, 0x000DC2u, 0x000E02u, 0x000E42u,
    0x000E82u, 0x000EC2u, 0x000F02u, 0x000F42u, 0x000F82u, 0x000FC2u, 0x001002u, 0x001042u, 0x001082u, 0x0010C2u,
    0x001102u, 0x001142u, 0x001182u, 0x0011C2u, 0x001202u, 0x001242u, 0x001282u, 0x0012C2u, 0x001302u, 0x001342u,
    0x001382u, 0x0013C2u, 0x001402u, 0x001442u, 0x001482u, 0x0014C2u, 0x001502u, 0x001542u, 0x001582u, 0x0015C2u,
    0x001602u, 0x001642u, 0x001682u, 0x0016C2u, 0x001702u, 0x001742u, 0x001782u, 0x0017C2u, 0x001802u, 0x001842u,
    0x001882u, 0x0018C2u, 0x001902u, 0x001942u, 0x001982u, 0x0019C2u, 0x001A02u, 0x001A42u, 0x001A82u, 0x001AC2u,
    0x001B02u, 0x001B42u, 0x001B82u, 0x001BC2u, 0x001C02u, 0x001C42u, 0x001C82u, 0x001CC2u, 0x001D02u, 0x001D42u,
    0x001D82u, 0x001DC2u, 0x001E02u, 0x001E42u, 0x001E82u, 0x001EC2u, 0x001F02u, 0x001F42u, 0x001F82u, 0x001FC2u,
    0x002002u, 0x002042u, 0x002082u, 0x0020C2u, 0x002102u, 0x002142u, 0x002182u, 0x0021C2u, 0x002202u, 0x002242u,
    0x002282u, 0x0022C2u, 0x002302u, 0x002342u, 0x002382u, 0x0023C2u, 0x002402u, 0x002442u, 0x002482u, 0x0024C2u,
    0x002502u, 0x002542u, 0x002582u, 0x0025C2u, 0x002602u, 0x002642u, 0x002682u, 0x0026C2u, 0x002702u, 0x002742u,
    0x002782u, 0x0027C2u, 0x002802u, 0x002842u, 0x002882u, 0x0028C2u, 0x002902u, 0x002942u, 0x002982u, 0x0029C2u,
    0x002A02u, 0x002A42u, 0x002A82u, 0x002AC2u, 0x002B02u, 0x002B42u, 0x002B82u, 0x002BC2u, 0x002C02u, 0x002C42u,
    0x002C81u, 0x002CA2u, 0x002CE2u, 0x002D22u, 0x002D62u, 0x002DA3u, 0x002E03u, 0x002E63u, 0x002EC2u, 0x002F02u,
    0x002F42u, 0x002F82u, 0x002FC2u, 0x003002u, 0x003042u, 0x003082u, 0x0030C2u, 0x003102u, 0x003142u, 0x003182u,
    0x0031C2u, 0x003202u, 0x003243u, 0x0032A3u, 0x003303u, 0x003363u, 0x0033C3u, 0x003423u, 0x003483u, 0x0034E3u,
    0x003543u, 0x0035A3u, 0x003603u, 0x003663u, 0x0036C2u, 0x003702u, 0x003742u, 0x003782u, 0x0037C2u, 0x003802u,
    0x003842u, 0x003882u, 0x0038C3u, 0x003923u, 0x003982u, 0x0039C2u, 0x003A02u, 0x003A42u, 0x003A82u, 0x003AC2u,
    0x003B02u, 0x003B42u, 0x003B82u, 0x003BC2u, 0x003C03u, 0x003C63u, 0x003CC2u, 0x003D02u, 0x003D42u, 0x003D82u,
    0x003DC2u, 0x003E02u, 0x003E42u, 0x003E82u, 0x003EC2u, 0x003F02u, 0x003F42u, 0x003F82u, 0x003FC2u, 0x004002u,
    0x004042u, 0x004082u, 0x0040C2u, 0x004102u, 0x004142u, 0x004182u, 0x0041C2u, 0x004202u, 0x004242u, 0x004282u,
    0x0042C2u, 0x004302u, 0x004342u, 0x004382u, 0x0043C2u, 0x004402u, 0x004442u, 0x004482u, 0x0044C2u, 0x004502u,
    0x004542u, 0x004582u, 0x0045C2u, 0x004602u, 0x004643u, 0x0046A3u, 0x004703u, 0x004763u, 0x0047C2u, 0x004802u,
    0x004843u, 0x0048A3u, 0x004902u, 0x004942u, 0x004981u, 0x0049A1u, 0x0049C1u, 0x0049E1u, 0x004A01u, 0x004A21u,
    0x004A41u, 0x004A61u, 0x004A81u, 0x004AA2u, 0x004AE2u, 0x004B22u, 0x004B62u, 0x004BA2u, 0x004BE2u, 0x004C21u,
    0x004C41u, 0x004C61u, 0x004C81u, 0x004CA1u, 0x004CC1u, 0x004CE1u, 0x004D01u, 0x004D22u, 0x004D61u, 0x004D82u,
    0x004DC1u, 0x004DE2u, 0x004E23u, 0x004E82u, 0x004EC1u, 0x004EE2u, 0x004F22u, 0x004F62u, 0x004FA2u, 0x004FE2u,
    0x005022u, 0x005063u, 0x0050C2u, 0x005102u, 0x005142u, 0x005182u, 0x0051C2u, 0x005202u, 0x005243u, 0x0052A2u,
    0x0052E2u, 0x005322u, 0x005362u, 0x0053A2u, 0x0053E1u, 0x005401u, 0x005421u, 0x005442u, 0x005482u, 0x0054C1u,
    0x0054E1u, 0x005501u, 0x005521u, 0x005541u, 0x005561u, 0x005581u, 0x0055A1u, 0x0055C2u, 0x005602u, 0x005642u,
    0x005682u, 0x0056C2u, 0x005702u, 0x005742u, 0x005782u, 0x0057C2u, 0x005802u, 0x005842u, 0x005882u, 0x0058C2u,
    0x005902u, 0x005942u, 0x005982u, 0x0059C2u, 0x005A02u, 0x005A42u, 0x005A82u, 0x005AC2u, 0x005B02u, 0x005B42u,
    0x005B82u, 0x005BC2u, 0x005C02u, 0x005C42u, 0x005C82u, 0x005CC2u, 0x005D02u, 0x005D42u, 0x005D82u, 0x005DC2u,
    0x005E02u, 0x005E42u, 0x005E82u, 0x005EC2u, 0x005F02u, 0x005F42u, 0x005F82u, 0x005FC2u, 0x006002u, 0x006042u,
    0x006082u, 0x0060C2u, 0x006102u, 0x006142u, 0x006182u, 0x0061C2u, 0x006202u, 0x006242u, 0x006282u, 0x0062C2u,
    0x006302u, 0x006342u, 0x006382u, 0x0063C2u, 0x006402u, 0x006442u, 0x006482u, 0x0064C2u, 0x006502u, 0x006542u,
    0x006582u, 0x0065C2u, 0x006602u, 0x006642u, 0x006682u, 0x0066C2u, 0x006702u, 0x006742u, 0x006782u, 0x0067C2u,
    0x006802u, 0x006842u, 0x006882u, 0x0068C2u, 0x006902u, 0x006942u, 0x006982u, 0x0069C2u, 0x006A02u, 0x006A42u,
    0x006A82u, 0x006AC2u, 0x006B02u, 0x006B42u, 0x006B82u, 0x006BC2u, 0x006C02u, 0x006C42u, 0x006C82u, 0x006CC2u,
    0x006D02u, 0x006D42u, 0x006D82u, 0x006DC2u, 0x006E02u, 0x006E42u, 0x006E82u, 0x006EC2u, 0x006F03u, 0x006F62u,
    0x006FA2u, 0x006FE2u, 0x007022u, 0x007062u, 0x0070A3u, 0x007102u, 0x007142u, 0x007182u, 0x0071C2u, 0x007202u,
    0x007241u, 0x007262u, 0x0072A2u, 0x0072E2u, 0x007322u, 0x007362u, 0x0073A2u, 0x0073E2u, 0x007422u, 0x007462u,
    0x0074A3u, 0x007502u, 0x007543u, 0x0075A2u, 0x0075E2u, 0x007622u, 0x007662u, 0x0076A2u, 0x0076E2u, 0x007722u,
    0x007762u, 0x0077A1u, 0x0077C2u, 0x007802u, 0x007842u, 0x007882u, 0x0078C2u, 0x007902u, 0x007942u, 0x007982u,
    0x0079C2u, 0x007A02u, 0x007A42u, 0x007A81u, 0x007AA1u, 0x007AC1u, 0x007AE1u, 0x007B01u, 0x007B21u, 0x007B41u,
    0x007B61u, 0x007B81u, 0x007BA1u, 0x007BC1u, 0x007BE1u, 0x007C01u, 0x007C21u, 0x007C41u, 0x007C61u, 0x007C81u,
    0x007CA1u, 0x007CC1u, 0x007CE1u, 0x007D01u, 0x007D21u, 0x007D41u, 0x007D61u, 0x007D81u, 0x007DA1u, 0x007DC1u,
    0x007DE1u, 0x007E01u, 0x007E21u, 0x007E41u, 0x007E61u, 0x007E81u, 0x007EA1u, 0x007EC1u, 0x007EE1u, 0x007F01u,
    0x007F21u, 0x007F41u, 0x007F61u, 0x007F81u, 0x007FA1u, 0x007FC1u, 0x007FE1u, 0x008001u, 0x008021u, 0x008041u,
    0x008061u, 0x008081u, 0x0080A1u, 0x0080C1u, 0x0080E1u, 0x008101u, 0x008121u, 0x008141u, 0x008161u, 0x008181u,
    0x0081A1u, 0x0081C1u, 0x0081E1u, 0x008201u, 0x008221u, 0x008241u, 0x008261u, 0x008281u, 0x0082A1u, 0x0082C1u,
    0x0082E1u, 0x008301u, 0x008321u, 0x008341u, 0x008361u, 0x008381u, 0x0083A1u, 0x0083C1u, 0x0083E1u, 0x008401u,
    0x008421u, 0x008441u, 0x008461u, 0x008481u, 0x0084A1u, 0x0084C1u, 0x0084E1u, 0x008501u, 0x008521u, 0x008541u,
    0x008561u, 0x008581u, 0x0085A1u, 0x0085C1u, 0x0085E1u, 0x008601u, 0x008621u, 0x008641u, 0x008661u, 0x008681u,
    0x0086A1u, 0x0086C2u, 0x008702u, 0x008742u, 0x008782u, 0x0087C2u, 0x008802u, 0x008842u, 0x008882u, 0x0088C3u,
    0x008923u, 0x008982u, 0x0089C2u, 0x008A02u, 0x008A42u, 0x008A82u, 0x008AC2u, 0x008B02u, 0x008B42u, 0x008B82u,
    0x008BC2u, 0x008C03u, 0x008C63u, 0x008CC3u, 0x008D23u, 0x008D82u, 0x008DC2u, 0x008E02u, 0x008E42u, 0x008E83u,
    0x008EE3u, 0x008F42u, 0x008F82u, 0x008FC2u, 0x009002u, 0x009042u, 0x009082u, 0x0090C2u, 0x009102u, 0x009142u,
    0x009182u, 0x0091C2u, 0x009202u, 0x009242u, 0x009282u, 0x0092C2u, 0x009302u, 0x009343u, 0x0093A3u, 0x009402u,
    0x009442u, 0x009482u, 0x0094C2u, 0x009502u, 0x009542u, 0x009582u, 0x0095C2u, 0x009603u, 0x009663u, 0x0096C2u,
    0x009702u, 0x009742u, 0x009782u, 0x0097C2u, 0x009802u, 0x009842u, 0x009882u, 0x0098C2u, 0x009902u, 0x009942u,
    0x009982u, 0x0099C2u, 0x009A02u, 0x009A42u, 0x009A82u, 0x009AC2u, 0x009B02u, 0x009B43u, 0x009BA3u, 0x009C03u,
    0x009C63u, 0x009CC3u, 0x009D23u, 0x009D83u, 0x009DE3u, 0x009E42u, 0x009E82u, 0x009EC2u, 0x009F02u, 0x009F42u,
    0x009F82u, 0x009FC2u, 0x00A002u, 0x00A043u, 0x00A0A3u, 0x00A102u, 0x00A142u, 0x00A182u, 0x00A1C2u, 0x00A202u,
    0x00A242u, 0x00A283u, 0x00A2E3u, 0x00A343u, 0x00A3A3u, 0x00A403u, 0x00A463u, 0x00A4C2u, 0x00A502u, 0x00A542u,
    0x00A582u, 0x00A5C2u, 0x00A602u, 0x00A642u, 0x00A682u, 0x00A6C2u, 0x00A702u, 0x00A742u, 0x00A782u, 0x00A7C2u,
    0x00A802u, 0x00A843u, 0x00A8A3u, 0x00A903u, 0x00A963u, 0x00A9C2u, 0x00AA02u, 0x00AA42u, 0x00AA82u, 0x00AAC2u,
    0x00AB02u, 0x00AB42u, 0x00AB82u, 0x00ABC2u, 0x00AC02u, 0x00AC42u, 0x00AC82u, 0x00ACC2u, 0x00AD02u, 0x00AD42u,
    0x00AD82u, 0x00ADC2u, 0x00AE02u, 0x00AE42u, 0x00AE82u, 0x00AEC2u, 0x00AF02u, 0x00AF42u, 0x00AF82u, 0x00AFC2u,
    0x00B002u, 0x00B042u, 0x00B082u, 0x00B0C2u, 0x00B102u, 0x00B142u, 0x00B182u, 0x00B1C2u, 0x00B202u, 0x00B242u,
    0x00B282u, 0x00B2C3u, 0x00B323u, 0x00B383u, 0x00B3E3u, 0x00B443u, 0x00B4A3u, 0x00B503u, 0x00B563u, 0x00B5C3u,
    0x00B623u, 0x00B683u, 0x00B6E3u, 0x00B743u, 0x00B7A3u, 0x00B803u, 0x00B863u, 0x00B8C3u, 0x00B923u, 0x00B983u,
    0x00B9E3u, 0x00BA42u, 0x00BA82u, 0x00BAC2u, 0x00BB02u, 0x00BB42u, 0x00BB82u, 0x00BBC3u, 0x00BC23u, 0x00BC83u,
    0x00BCE3u, 0x00BD43u, 0x00BDA3u, 0x00BE03u, 0x00BE63u, 0x00BEC3u, 0x00BF23u, 0x00BF82u, 0x00BFC2u, 0x00C002u,
    0x00C042u, 0x00C082u, 0x00C0C2u, 0x00C102u, 0x00C142u, 0x00C183u, 0x00C1E3u, 0x00C243u, 0x00C2A3u, 0x00C303u,
    0x00C363u, 0x00C3C3u, 0x00C423u, 0x00C483u, 0x00C4E3u, 0x00C543u, 0x00C5A3u, 0x00C603u, 0x00C663u, 0x00C6C3u,
    0x00C723u, 0x00C783u, 0x00C7E3u, 0x00C843u, 0x00C8A3u, 0x00C902u, 0x00C942u, 0x00C982u, 0x00C9C2u, 0x00CA03u,
    0x00CA63u, 0x00CAC3u, 0x00CB23u, 0x00CB83u, 0x00CBE3u, 0x00CC43u, 0x00CCA3u, 0x00CD03u, 0x00CD63u, 0x00CDC2u,
    0x00CE02u, 0x00CE42u, 0x00CE82u, 0x00CEC2u, 0x00CF02u, 0x00CF42u, 0x00CF82u, 0x00CFC2u, 0x00D002u, 0x00D043u,
    0x00D0A3u, 0x00D103u, 0x00D163u, 0x00D1C3u, 0x00D223u, 0x00D282u, 0x00D2C2u, 0x00D303u, 0x00D363u, 0x00D3C3u,
    0x00D423u, 0x00D483u, 0x00D4E3u, 0x00D542u, 0x00D582u, 0x00D5C3u, 0x00D623u, 0x00D683u, 0x00D6E3u, 0x00D742u,
    0x00D782u, 0x00D7C3u, 0x00D823u, 0x00D883u, 0x00D8E3u, 0x00D942u, 0x00D982u, 0x00D9C3u, 0x00DA23u, 0x00DA83u,
    0x00DAE3u, 0x00DB43u, 0x00DBA3u, 0x00DC02u, 0x00DC42u, 0x00DC83u, 0x00DCE3u, 0x00DD43u, 0x00DDA3u, 0x00DE03u,
    0x00DE63u, 0x00DEC2u, 0x00DF02u, 0x00DF43u, 0x00DFA3u, 0x00E003u, 0x00E063u, 0x00E0C3u, 0x00E123u, 0x00E182u,
    0x00E1C2u, 0x00E203u, 0x00E263u, 0x00E2C3u, 0x00E323u, 0x00E383u, 0x00E3E3u, 0x00E442u, 0x00E482u, 0x00E4C3u,
    0x00E523u, 0x00E583u, 0x00E5E3u, 0x00E642u, 0x00E682u, 0x00E6C3u, 0x00E723u, 0x00E783u, 0x00E7E3u, 0x00E842u,
    0x00E882u, 0x00E8C3u, 0x00E923u, 0x00E983u, 0x00E9E3u, 0x00EA43u, 0x00EAA3u, 0x00EB02u, 0x00EB43u, 0x00EBA3u,
    0x00EC03u, 0x00EC62u, 0x00ECA2u, 0x00ECE3u, 0x00ED43u, 0x00EDA3u, 0x00EE03u, 0x00EE63u, 0x00EEC3u, 0x00EF22u,
    0x00EF62u, 0x00EFA3u, 0x00F003u, 0x00F063u, 0x00F0C3u, 0x00F123u, 0x00F183u, 0x00F1E2u, 0x00F222u, 0x00F262u,
    0x00F2A2u, 0x00F2E2u, 0x00F322u, 0x00F362u, 0x00F3A2u, 0x00F3E2u, 0x00F422u, 0x00F462u, 0x00F4A2u, 0x00F4E2u,
    0x00F522u, 0x00F563u, 0x00F5C3u, 0x00F624u, 0x00F6A4u, 0x00F724u, 0x00F7A4u, 0x00F824u, 0x00F8A4u, 0x00F923u,
    0x00F983u, 0x00F9E4u, 0x00FA64u, 0x00FAE4u, 0x00FB64u, 0x00FBE4u, 0x00FC64u, 0x00FCE3u, 0x00FD43u, 0x00FDA4u,
    0x00FE24u, 0x00FEA4u, 0x00FF24u, 0x00FFA4u, 0x010024u, 0x0100A3u, 0x010103u, 0x010164u, 0x0101E4u, 0x010264u,
    0x0102E4u, 0x010364u, 0x0103E4u, 0x010463u, 0x0104C3u, 0x010524u, 0x0105A4u, 0x010624u, 0x0106A4u, 0x010724u,
    0x0107A4u, 0x010823u, 0x010883u, 0x0108E4u, 0x010964u, 0x0109E4u, 0x010A64u, 0x010AE4u, 0x010B64u, 0x010BE2u,
    0x010C22u, 0x010C63u, 0x010CC2u, 0x010D03u, 0x010D62u, 0x010DA3u, 0x010E02u, 0x010E42u, 0x010E82u, 0x010EC2u,
    0x010F02u, 0x010F42u, 0x010F81u, 0x010FA2u, 0x010FE2u, 0x011023u, 0x011083u, 0x0110E2u, 0x011123u, 0x011182u,
    0x0111C3u, 0x011222u, 0x011262u, 0x0112A2u, 0x0112E2u, 0x011322u, 0x011363u, 0x0113C3u, 0x011423u, 0x011482u,
    0x0114C2u, 0x011503u, 0x011563u, 0x0115C2u, 0x011603u, 0x011662u, 0x0116A2u, 0x0116E2u, 0x011722u, 0x011763u,
    0x0117C3u, 0x011823u, 0x011882u, 0x0118C2u, 0x011903u, 0x011963u, 0x0119C2u, 0x011A02u, 0x011A42u, 0x011A83u,
    0x011AE2u, 0x011B22u, 0x011B62u, 0x011BA2u, 0x011BE2u, 0x011C23u, 0x011C83u, 0x011CE1u, 0x011D03u, 0x011D62u,
    0x011DA3u, 0x011E02u, 0x011E43u, 0x011EA2u, 0x011EE2u, 0x011F22u, 0x011F62u, 0x011FA2u, 0x011FE2u, 0x012022u,
    0x012061u, 0x012081u, 0x0120A1u, 0x0120C1u, 0x0120E1u, 0x012101u, 0x012121u, 0x012141u, 0x012161u, 0x012181u,
    0x0121A1u, 0x0121C1u, 0x0121E2u, 0x012221u, 0x012242u, 0x012283u, 0x0122E1u, 0x012302u, 0x012343u, 0x0123A2u,
    0x0123E3u, 0x012442u, 0x012482u, 0x0124C2u, 0x012502u, 0x012542u, 0x012584u, 0x012601u, 0x012621u, 0x012641u,
    0x012661u, 0x012681u, 0x0126A1u, 0x0126C1u, 0x0126E1u, 0x012701u, 0x012721u, 0x012741u, 0x012761u, 0x012781u,
    0x0127A1u, 0x0127C1u, 0x0127E1u, 0x012801u, 0x012821u, 0x012841u, 0x012861u, 0x012881u, 0x0128A1u, 0x0128C1u,
    0x0128E1u, 0x012901u, 0x012921u, 0x012941u, 0x012961u, 0x012981u, 0x0129A1u, 0x0129C1u, 0x0129E1u, 0x012A01u,
    0x012A21u, 0x012A41u, 0x012A61u, 0x012A81u, 0x012AA1u, 0x012AC1u, 0x012AE1u, 0x012B01u, 0x012B21u, 0x012B41u,
    0x012B62u, 0x012BA3u, 0x012C03u, 0x012C61u, 0x012C82u, 0x012CC3u, 0x012D23u, 0x012D81u, 0x012DA2u, 0x012DE1u,
    0x012E01u, 0x012E21u, 0x012E41u, 0x012E61u, 0x012E81u, 0x012EA1u, 0x012EC1u, 0x012EE1u, 0x012F01u, 0x012F21u,
    0x012F42u, 0x012F81u, 0x012FA1u, 0x012FC1u, 0x012FE1u, 0x013001u, 0x013022u, 0x013063u, 0x0130C2u, 0x013101u,
    0x013121u, 0x013141u, 0x013161u, 0x013182u, 0x0131C1u, 0x0131E1u, 0x013201u, 0x013221u, 0x013241u, 0x013261u,
    0x013281u, 0x0132A1u, 0x0132C1u, 0x0132E1u, 0x013301u, 0x013321u, 0x013343u, 0x0133A1u, 0x0133C1u, 0x0133E1u,
    0x013401u, 0x013421u, 0x013441u, 0x013461u, 0x013481u, 0x0134A1u, 0x0134C1u, 0x0134E3u, 0x013543u, 0x0135A4u,
    0x013623u, 0x013683u, 0x0136E3u, 0x013743u, 0x0137A3u, 0x013803u, 0x013863u, 0x0138C3u, 0x013923u, 0x013983u,
    0x0139E3u, 0x013A43u, 0x013AA2u, 0x013AE1u, 0x013B02u, 0x013B43u, 0x013BA2u, 0x013BE1u, 0x013C02u, 0x013C43u,
    0x013CA4u, 0x013D22u, 0x013D61u, 0x013D82u, 0x013DC3u, 0x013E21u, 0x013E41u, 0x013E61u, 0x013E81u, 0x013EA1u,
    0x013EC2u, 0x013F03u, 0x013F62u, 0x013FA1u, 0x013FC2u, 0x014003u, 0x014064u, 0x0140E2u, 0x014121u, 0x014142u,
    0x014183u, 0x0141E1u, 0x014201u, 0x014221u, 0x014241u, 0x014263u, 0x0142C2u, 0x014302u, 0x014342u, 0x014382u,
    0x0143C2u, 0x014402u, 0x014442u, 0x014482u, 0x0144C2u, 0x014502u, 0x014542u, 0x014582u, 0x0145C3u, 0x014622u,
    0x014663u, 0x0146C2u, 0x014702u, 0x014742u, 0x014782u, 0x0147C2u, 0x014802u, 0x014842u, 0x014882u, 0x0148C2u,
    0x014902u, 0x014942u, 0x014982u, 0x0149C2u, 0x014A02u, 0x014A42u, 0x014A82u, 0x014AC2u, 0x014B02u, 0x014B42u,
    0x014B82u, 0x014BC2u, 0x014C02u, 0x014C42u, 0x014C82u, 0x014CC2u, 0x014D02u, 0x014D42u, 0x014D82u, 0x014DC2u,
    0x014E02u, 0x014E42u, 0x014E82u, 0x014EC2u, 0x014F01u, 0x014F21u, 0x014F41u, 0x014F61u, 0x014F81u, 0x014FA1u,
    0x014FC1u, 0x014FE1u, 0x015001u, 0x015021u, 0x015041u, 0x015062u, 0x0150A2u, 0x0150E2u, 0x015122u, 0x015162u,
    0x0151A2u, 0x0151E2u, 0x015222u, 0x015262u, 0x0152A2u, 0x0152E2u, 0x015323u, 0x015383u, 0x0153E3u, 0x015443u,
    0x0154A3u, 0x015503u, 0x015563u, 0x0155C3u, 0x015623u, 0x015684u, 0x015704u, 0x015784u, 0x015804u, 0x015884u,
    0x015904u, 0x015984u, 0x015A04u, 0x015A84u, 0x015B04u, 0x015B84u, 0x015C02u, 0x015C42u, 0x015C82u, 0x015CC2u,
    0x015D02u, 0x015D42u, 0x015D82u, 0x015DC2u, 0x015E02u, 0x015E43u, 0x015EA3u, 0x015F03u, 0x015F63u, 0x015FC3u,
    0x016023u, 0x016083u, 0x0160E3u, 0x016143u, 0x0161A3u, 0x016203u, 0x016263u, 0x0162C3u, 0x016323u, 0x016383u,
    0x0163E3u, 0x016443u, 0x0164A3u, 0x016503u, 0x016563u, 0x0165C3u, 0x016623u, 0x016683u, 0x0166E3u, 0x016743u,
    0x0167A3u, 0x016803u, 0x016863u, 0x0168C3u, 0x016923u, 0x016983u, 0x0169E3u, 0x016A43u, 0x016AA3u, 0x016B03u,
    0x016B63u, 0x016BC3u, 0x016C21u, 0x016C41u, 0x016C61u, 0x016C81u, 0x016CA1u, 0x016CC1u, 0x016CE1u, 0x016D01u,
    0x016D21u, 0x016D41u, 0x016D61u, 0x016D81u, 0x016DA1u, 0x016DC1u, 0x016DE1u, 0x016E01u, 0x016E21u, 0x016E41u,
    0x016E61u, 0x016E81u, 0x016EA1u, 0x016EC1u, 0x016EE1u, 0x016F01u, 0x016F21u, 0x016F41u, 0x016F61u, 0x016F81u,
    0x016FA1u, 0x016FC1u, 0x016FE1u, 0x017001u, 0x017021u, 0x017041u, 0x017061u, 0x017081u, 0x0170A1u, 0x0170C1u,
    0x0170E1u, 0x017101u, 0x017121u, 0x017141u, 0x017161u, 0x017181u, 0x0171A1u, 0x0171C1u, 0x0171E1u, 0x017201u,
    0x017221u, 0x017241u, 0x017261u, 0x017281u, 0x0172A1u, 0x0172C4u, 0x017343u, 0x0173A2u, 0x0173E3u, 0x017442u,
    0x017481u, 0x0174A1u, 0x0174C1u, 0x0174E1u, 0x017501u, 0x017521u, 0x017541u, 0x017561u, 0x017581u, 0x0175A1u,
    0x0175C1u, 0x0175E1u, 0x017601u, 0x017621u, 0x017641u, 0x017661u, 0x017681u, 0x0176A1u, 0x0176C1u, 0x0176E1u,
    0x017701u, 0x017721u, 0x017741u, 0x017761u, 0x017781u, 0x0177A1u, 0x0177C1u, 0x0177E1u, 0x017801u, 0x017821u,
    0x017841u, 0x017861u, 0x017881u, 0x0178A1u, 0x0178C1u, 0x0178E1u, 0x017901u, 0x017921u, 0x017941u, 0x017961u,
    0x017981u, 0x0179A1u, 0x0179C1u, 0x0179E1u, 0x017A01u, 0x017A21u, 0x017A41u, 0x017A61u, 0x017A81u, 0x017AA1u,
    0x017AC1u, 0x017AE1u, 0x017B01u, 0x017B21u, 0x017B41u, 0x017B61u, 0x017B81u, 0x017BA1u, 0x017BC1u, 0x017BE1u,
    0x017C01u, 0x017C21u, 0x017C41u, 0x017C61u, 0x017C81u, 0x017CA1u, 0x017CC1u, 0x017CE1u, 0x017D01u, 0x017D21u,
    0x017D41u, 0x017D61u, 0x017D81u, 0x017DA1u, 0x017DC1u, 0x017DE1u, 0x017E01u, 0x017E21u, 0x017E41u, 0x017E61u,
    0x017E81u, 0x017EA1u, 0x017EC1u, 0x017EE1u, 0x017F01u, 0x017F21u, 0x017F41u, 0x017F61u, 0x017F81u, 0x017FA1u,
    0x017FC1u, 0x017FE1u, 0x018001u, 0x018021u, 0x018041u, 0x018061u, 0x018081u, 0x0180A1u, 0x0180C1u, 0x0180E1u,
    0x018101u, 0x018121u, 0x018141u, 0x018161u, 0x018181u, 0x0181A1u, 0x0181C1u, 0x0181E1u, 0x018201u, 0x018221u,
    0x018241u, 0x018261u, 0x018281u, 0x0182A1u, 0x0182C1u, 0x0182E1u, 0x018301u, 0x018321u, 0x018341u, 0x018361u,
    0x018381u, 0x0183A1u, 0x0183C1u, 0x0183E1u, 0x018401u, 0x018421u, 0x018441u, 0x018461u, 0x018481u, 0x0184A1u,
    0x0184C1u, 0x0184E1u, 0x018501u, 0x018521u, 0x018541u, 0x018561u, 0x018581u, 0x0185A1u, 0x0185C1u, 0x0185E1u,
    0x018601u, 0x018621u, 0x018641u, 0x018661u, 0x018681u, 0x0186A1u, 0x0186C1u, 0x0186E1u, 0x018701u, 0x018721u,
    0x018741u, 0x018761u, 0x018781u, 0x0187A1u, 0x0187C1u, 0x0187E1u, 0x018801u, 0x018821u, 0x018841u, 0x018861u,
    0x018881u, 0x0188A1u, 0x0188C1u, 0x0188E1u, 0x018901u, 0x018921u, 0x018941u, 0x018961u, 0x018981u, 0x0189A1u,
    0x0189C1u, 0x0189E1u, 0x018A01u, 0x018A21u, 0x018A41u, 0x018A61u, 0x018A81u, 0x018AA1u, 0x018AC1u, 0x018AE1u,
    0x018B01u, 0x018B21u, 0x018B41u, 0x018B61u, 0x018B81u, 0x018BA1u, 0x018BC1u, 0x018BE1u, 0x018C01u, 0x018C21u,
    0x018C41u, 0x018C61u, 0x018C81u, 0x018CA1u, 0x018CC1u, 0x018CE1u, 0x018D01u, 0x018D21u, 0x018D41u, 0x018D61u,
    0x018D81u, 0x018DA1u, 0x018DC1u, 0x018DE1u, 0x018E01u, 0x018E21u, 0x018E41u, 0x018E61u, 0x018E81u, 0x018EA1u,
    0x018EC1u, 0x018EE1u, 0x018F01u, 0x018F21u, 0x018F41u, 0x018F61u, 0x018F81u, 0x018FA1u, 0x018FC1u, 0x018FE1u,
    0x019001u, 0x019021u, 0x019041u, 0x019061u, 0x019082u, 0x0190C2u, 0x019102u, 0x019142u, 0x019182u, 0x0191C2u,
    0x019202u, 0x019242u, 0x019282u, 0x0192C2u, 0x019302u, 0x019342u, 0x019382u, 0x0193C2u, 0x019402u, 0x019442u,
    0x019482u, 0x0194C2u, 0x019502u, 0x019542u, 0x019582u, 0x0195C2u, 0x019602u, 0x019642u, 0x019682u, 0x0196C2u,
    0x019702u, 0x019742u, 0x019782u, 0x0197C2u, 0x019802u, 0x019842u, 0x019882u, 0x0198C2u, 0x019902u, 0x019942u,
    0x019982u, 0x0199C2u, 0x019A02u, 0x019A42u, 0x019A82u, 0x019AC2u, 0x019B02u, 0x019B42u, 0x019B82u, 0x019BC2u,
    0x019C02u, 0x019C42u, 0x019C82u, 0x019CC2u, 0x019D02u, 0x019D42u, 0x019D82u, 0x019DC2u, 0x019E02u, 0x019E42u,
    0x019E82u, 0x019EC2u, 0x019F02u, 0x019F42u, 0x019F82u, 0x019FC2u, 0x01A001u, 0x01A021u, 0x01A041u, 0x01A061u,
    0x01A081u, 0x01A0A1u, 0x01A0C1u, 0x01A0E1u, 0x01A101u, 0x01A121u, 0x01A141u, 0x01A161u, 0x01A181u, 0x01A1A1u,
    0x01A1C1u, 0x01A1E1u, 0x01A201u, 0x01A221u, 0x01A241u, 0x01A261u, 0x01A281u, 0x01A2A1u, 0x01A2C1u, 0x01A2E1u,
    0x01A301u, 0x01A321u, 0x01A341u, 0x01A361u, 0x01A381u, 0x01A3A1u, 0x01A3C1u, 0x01A3E1u, 0x01A401u, 0x01A421u,
    0x01A441u, 0x01A461u, 0x01A481u, 0x01A4A1u, 0x01A4C1u, 0x01A4E1u, 0x01A501u, 0x01A521u, 0x01A541u, 0x01A561u,
    0x01A581u, 0x01A5A1u, 0x01A5C1u, 0x01A5E1u, 0x01A601u, 0x01A621u, 0x01A641u, 0x01A661u, 0x01A681u, 0x01A6A1u,
    0x01A6C1u, 0x01A6E1u, 0x01A701u, 0x01A721u, 0x01A741u, 0x01A761u, 0x01A781u, 0x01A7A1u, 0x01A7C1u, 0x01A7E1u,
    0x01A801u, 0x01A821u, 0x01A841u, 0x01A861u, 0x01A881u, 0x01A8A1u, 0x01A8C1u, 0x01A8E1u, 0x01A901u, 0x01A921u,
    0x01A941u, 0x01A961u, 0x01A981u, 0x01A9A1u, 0x01A9C1u, 0x01A9E1u, 0x01AA01u, 0x01AA21u, 0x01AA41u, 0x01AA61u,
    0x01AA81u, 0x01AAA1u, 0x01AAC1u, 0x01AAE1u, 0x01AB01u, 0x01AB21u, 0x01AB41u, 0x01AB61u, 0x01AB81u, 0x01ABA1u,
    0x01ABC1u, 0x01ABE1u, 0x01AC01u, 0x01AC21u, 0x01AC41u, 0x01AC61u, 0x01AC81u, 0x01ACA1u, 0x01ACC1u, 0x01ACE1u,
    0x01AD01u, 0x01AD21u, 0x01AD41u, 0x01AD61u, 0x01AD83u, 0x01ADE3u, 0x01AE43u, 0x01AEA3u, 0x01AF03u, 0x01AF63u,
    0x01AFC3u, 0x01B023u, 0x01B083u, 0x01B0E3u, 0x01B143u, 0x01B1A3u, 0x01B203u, 0x01B263u, 0x01B2C4u, 0x01B344u,
    0x01B3C4u, 0x01B444u, 0x01B4C4u, 0x01B544u, 0x01B5C4u, 0x01B644u, 0x01B6C4u, 0x01B744u, 0x01B7C4u, 0x01B844u,
    0x01B8C4u, 0x01B944u, 0x01B9C4u, 0x01BA47u, 0x01BB26u, 0x01BBE3u, 0x01BC43u, 0x01BCA3u, 0x01BD03u, 0x01BD63u,
    0x01BDC3u, 0x01BE23u, 0x01BE83u, 0x01BEE3u, 0x01BF43u, 0x01BFA3u, 0x01C003u, 0x01C063u, 0x01C0C3u, 0x01C123u,
    0x01C183u, 0x01C1E3u, 0x01C243u, 0x01C2A3u, 0x01C303u, 0x01C363u, 0x01C3C3u, 0x01C423u, 0x01C483u, 0x01C4E3u,
    0x01C543u, 0x01C5A3u, 0x01C603u, 0x01C663u, 0x01C6C3u, 0x01C723u, 0x01C783u, 0x01C7E3u, 0x01C843u, 0x01C8A3u,
    0x01C903u, 0x01C961u, 0x01C981u, 0x01C9A1u, 0x01C9C1u, 0x01C9E3u, 0x01CA42u, 0x01CA82u, 0x01CAC2u, 0x01CB02u,
    0x01CB42u, 0x01CB82u, 0x01CBC2u, 0x01CC02u, 0x01CC42u, 0x01CC82u, 0x01CCC2u, 0x01CD02u, 0x01CD42u, 0x01CD82u,
    0x01CDC2u, 0x01CE01u, 0x01CE21u, 0x01CE41u, 0x01CE61u, 0x01CE81u, 0x01CEA1u, 0x01CEC1u, 0x01CEE1u, 0x01CF01u,
    0x01CF21u, 0x01CF41u, 0x01CF61u, 0x01CF81u, 0x01CFA1u, 0x01CFC2u, 0x01D002u, 0x01D042u, 0x01D082u, 0x01D0C2u,
    0x01D102u, 0x01D142u, 0x01D182u, 0x01D1C2u, 0x01D202u, 0x01D242u, 0x01D282u, 0x01D2C2u, 0x01D302u, 0x01D345u,
    0x01D3E4u, 0x01D462u, 0x01D4A1u, 0x01D4C1u, 0x01D4E1u, 0x01D501u, 0x01D521u, 0x01D541u, 0x01D561u, 0x01D581u,
    0x01D5A1u, 0x01D5C1u, 0x01D5E1u, 0x01D601u, 0x01D621u, 0x01D641u, 0x01D661u, 0x01D681u, 0x01D6A1u, 0x01D6C1u,
    0x01D6E1u, 0x01D701u, 0x01D721u, 0x01D741u, 0x01D761u, 0x01D781u, 0x01D7A1u, 0x01D7C1u, 0x01D7E1u, 0x01D801u,
    0x01D821u, 0x01D841u, 0x01D861u, 0x01D881u, 0x01D8A1u, 0x01D8C1u, 0x01D8E1u, 0x01D901u, 0x01D921u, 0x01D941u,
    0x01D961u, 0x01D981u, 0x01D9A1u, 0x01D9C1u, 0x01D9E1u, 0x01DA01u, 0x01DA21u, 0x01DA41u, 0x01DA61u, 0x01DA81u,
    0x01DAA1u, 0x01DAC2u, 0x01DB02u, 0x01DB42u, 0x01DB82u, 0x01DBC2u, 0x01DC02u, 0x01DC42u, 0x01DC82u, 0x01DCC2u,
    0x01DD02u, 0x01DD42u, 0x01DD82u, 0x01DDC2u, 0x01DE02u, 0x01DE42u, 0x01DE82u, 0x01DEC2u, 0x01DF02u, 0x01DF42u,
    0x01DF82u, 0x01DFC2u, 0x01E002u, 0x01E042u, 0x01E082u, 0x01E0C3u, 0x01E123u, 0x01E183u, 0x01E1E2u, 0x01E223u,
    0x01E282u, 0x01E2C3u, 0x01E321u, 0x01E341u, 0x01E361u, 0x01E381u, 0x01E3A1u, 0x01E3C1u, 0x01E3E1u, 0x01E401u,
    0x01E421u, 0x01E441u, 0x01E461u, 0x01E481u, 0x01E4A1u, 0x01E4C1u, 0x01E4E1u, 0x01E501u, 0x01E521u, 0x01E541u,
    0x01E561u, 0x01E581u, 0x01E5A1u, 0x01E5C1u, 0x01E5E1u, 0x01E601u, 0x01E621u, 0x01E641u, 0x01E661u, 0x01E681u,
    0x01E6A1u, 0x01E6C1u, 0x01E6E1u, 0x01E701u, 0x01E721u, 0x01E741u, 0x01E761u, 0x01E781u, 0x01E7A1u, 0x01E7C1u,
    0x01E7E1u, 0x01E801u, 0x01E821u, 0x01E841u, 0x01E861u, 0x01E881u, 0x01E8A1u, 0x01E8C1u, 0x01E8E1u, 0x01E902u,
    0x01E945u, 0x01E9E4u, 0x01EA65u, 0x01EB03u, 0x01EB65u, 0x01EC03u, 0x01EC63u, 0x01ECC6u, 0x01ED84u, 0x01EE03u,
    0x01EE63u, 0x01EEC3u, 0x01EF24u, 0x01EFA4u, 0x01F024u, 0x01F0A4u, 0x01F124u, 0x01F1A4u, 0x01F224u, 0x01F2A6u,
    0x01F362u, 0x01F3A6u, 0x01F466u, 0x01F525u, 0x01F5C4u, 0x01F646u, 0x01F706u, 0x01F7C4u, 0x01F843u, 0x01F8A3u,
    0x01F904u, 0x01F984u, 0x01FA05u, 0x01FAA5u, 0x01FB43u, 0x01FBA3u, 0x01FC04u, 0x01FC83u, 0x01FCE3u, 0x01FD42u,
    0x01FD82u, 0x01FDC3u, 0x01FE23u, 0x01FE86u, 0x01FF44u, 0x01FFC5u, 0x020066u, 0x020124u, 0x0201A3u, 0x020203u,
    0x020266u, 0x020324u, 0x0203A6u, 0x020463u, 0x0204C5u, 0x020563u, 0x0205C4u, 0x020643u, 0x0206A4u, 0x020725u,
    0x0207C4u, 0x020845u, 0x0208E4u, 0x020962u, 0x0209A5u, 0x020A43u, 0x020AA3u, 0x020B04u, 0x020B83u, 0x020BE3u,
    0x020C43u, 0x020CA5u, 0x020D44u, 0x020DC2u, 0x020E06u, 0x020EC3u, 0x020F25u, 0x020FC4u, 0x021044u, 0x0210C3u,
    0x021123u, 0x021184u, 0x021202u, 0x021244u, 0x0212C5u, 0x021362u, 0x0213A6u, 0x021463u, 0x0214C2u, 0x021502u,
    0x021542u, 0x021582u, 0x0215C2u, 0x021602u, 0x021642u, 0x021682u, 0x0216C2u, 0x021702u, 0x021743u, 0x0217A3u,
    0x021803u, 0x021863u, 0x0218C3u, 0x021923u, 0x021983u, 0x0219E3u, 0x021A43u, 0x021AA3u, 0x021B03u, 0x021B63u,
    0x021BC3u, 0x021C23u, 0x021C83u, 0x021CE3u, 0x021D42u, 0x021D82u, 0x021DC3u, 0x021E22u, 0x021E62u, 0x021EA2u,
    0x021EE3u, 0x021F43u, 0x021FA2u, 0x021FE2u, 0x022022u, 0x022062u, 0x0220A2u, 0x0220E4u, 0x022162u, 0x0221A2u,
    0x0221E2u, 0x022222u, 0x022262u, 0x0222A2u, 0x0222E2u, 0x022322u, 0x022363u, 0x0223C4u, 0x022442u, 0x022482u,
    0x0224C2u, 0x022502u, 0x022542u, 0x022582u, 0x0225C2u, 0x022603u, 0x022663u, 0x0226C3u, 0x022723u, 0x022782u,
    0x0227C2u, 0x022802u, 0x022842u, 0x022882u, 0x0228C2u, 0x022902u, 0x022942u, 0x022982u, 0x0229C2u, 0x022A03u,
    0x022A63u, 0x022AC2u, 0x022B03u, 0x022B63u, 0x022BC3u, 0x022C22u, 0x022C63u, 0x022CC3u, 0x022D24u, 0x022DA2u,
    0x022DE3u, 0x022E43u, 0x022EA3u, 0x022F03u, 0x022F65u, 0x023006u, 0x0230C2u, 0x023102u, 0x023142u, 0x023182u,
    0x0231C2u, 0x023202u, 0x023242u, 0x023282u, 0x0232C2u, 0x023302u, 0x023342u, 0x023382u, 0x0233C2u, 0x023402u,
    0x023442u, 0x023482u, 0x0234C2u, 0x023502u, 0x023544u, 0x0235C2u, 0x023602u, 0x023642u, 0x023684u, 0x023703u,
    0x023762u, 0x0237A2u, 0x0237E2u, 0x023822u, 0x023862u, 0x0238A2u, 0x0238E2u, 0x023922u, 0x023962u, 0x0239A2u,
    0x0239E3u, 0x023A42u, 0x023A82u, 0x023AC3u, 0x023B23u, 0x023B82u, 0x023BC4u, 0x023C43u, 0x023CA2u, 0x023CE2u,
    0x023D22u, 0x023D62u, 0x023DA3u, 0x023E03u, 0x023E62u, 0x023EA2u, 0x023EE2u, 0x023F22u, 0x023F62u, 0x023FA2u,
    0x023FE2u, 0x024022u, 0x024062u, 0x0240A3u, 0x024103u, 0x024163u, 0x0241C3u, 0x024223u, 0x024283u, 0x0242E3u,
    0x024343u, 0x0243A3u, 0x024403u, 0x024463u, 0x0244C3u, 0x024523u, 0x024583u, 0x0245E3u, 0x024643u, 0x0246A3u,
    0x024703u, 0x024763u, 0x0247C3u, 0x024823u, 0x024883u, 0x0248E3u, 0x024941u, 0x024961u, 0x024981u, 0x0249A1u,
    0x0249C1u, 0x0249E1u, 0x024A01u, 0x024A21u, 0x024A41u, 0x024A61u, 0x024A81u, 0x024AA1u, 0x024AC1u, 0x024AE1u,
    0x024B01u, 0x024B21u, 0x024B41u, 0x024B61u, 0x024B81u, 0x024BA1u, 0x024BC1u, 0x024BE1u, 0x024C01u, 0x024C21u,
    0x024C41u, 0x024C61u, 0x024C81u, 0x024CA1u, 0x024CC1u, 0x024CE1u, 0x024D01u, 0x024D21u, 0x024D41u, 0x024D61u,
    0x024D81u, 0x024DA1u, 0x024DC1u, 0x024DE1u, 0x024E01u, 0x024E21u, 0x024E41u, 0x024E61u, 0x024E81u, 0x024EA1u,
    0x024EC1u, 0x024EE1u, 0x024F01u, 0x024F21u, 0x024F41u, 0x024F61u, 0x024F81u, 0x024FA1u, 0x024FC1u, 0x024FE1u,
    0x025001u, 0x025021u, 0x025041u, 0x025061u, 0x025081u, 0x0250A1u, 0x0250C1u, 0x0250E1u, 0x025101u, 0x025121u,
    0x025141u, 0x025161u, 0x025181u, 0x0251A1u, 0x0251C1u, 0x0251E1u, 0x025201u, 0x025221u, 0x025241u, 0x025261u,
    0x025281u, 0x0252A1u, 0x0252C1u, 0x0252E1u, 0x025301u, 0x025321u, 0x025341u, 0x025361u, 0x025381u, 0x0253A1u,
    0x0253C1u, 0x0253E1u, 0x025401u, 0x025421u, 0x025441u, 0x025461u, 0x025481u, 0x0254A1u, 0x0254C1u, 0x0254E1u,
    0x025501u, 0x025521u, 0x025541u, 0x025561u, 0x025581u, 0x0255A1u, 0x0255C1u, 0x0255E1u, 0x025601u, 0x025621u,
    0x025641u, 0x025661u, 0x025681u, 0x0256A1u, 0x0256C1u, 0x0256E1u, 0x025701u, 0x025721u, 0x025741u, 0x025761u,
    0x025781u, 0x0257A1u, 0x0257C1u, 0x0257E1u, 0x025801u, 0x025821u, 0x025841u, 0x025861u, 0x025881u, 0x0258A1u,
    0x0258C1u, 0x0258E1u, 0x025901u, 0x025921u, 0x025941u, 0x025961u, 0x025981u, 0x0259A1u, 0x0259C1u, 0x0259E1u,
    0x025A01u, 0x025A21u, 0x025A41u, 0x025A61u, 0x025A81u, 0x025AA1u, 0x025AC1u, 0x025AE1u, 0x025B01u, 0x025B21u,
    0x025B41u, 0x025B61u, 0x025B81u, 0x025BA1u, 0x025BC1u, 0x025BE1u, 0x025C01u, 0x025C21u, 0x025C41u, 0x025C61u,
    0x025C81u, 0x025CA1u, 0x025CC1u, 0x025CE1u, 0x025D01u, 0x025D21u, 0x025D41u, 0x025D61u, 0x025D81u, 0x025DA1u,
    0x025DC1u, 0x025DE1u, 0x025E01u, 0x025E21u, 0x025E41u, 0x025E61u, 0x025E81u, 0x025EA1u, 0x025EC1u, 0x025EE1u,
    0x025F01u, 0x025F21u, 0x025F41u, 0x025F61u, 0x025F81u, 0x025FA1u, 0x025FC1u, 0x025FE1u, 0x026001u, 0x026021u,
    0x026041u, 0x026061u, 0x026081u, 0x0260A1u, 0x0260C1u, 0x0260E1u, 0x026101u, 0x026121u, 0x026141u, 0x026161u,
    0x026181u, 0x0261A1u, 0x0261C1u, 0x0261E1u, 0x026201u, 0x026221u, 0x026241u, 0x026261u, 0x026281u, 0x0262A1u,
    0x0262C1u, 0x0262E1u, 0x026301u, 0x026321u, 0x026341u, 0x026361u, 0x026381u, 0x0263A1u, 0x0263C1u, 0x0263E1u,
    0x026401u, 0x026421u, 0x026441u, 0x026461u, 0x026481u, 0x0264A1u, 0x0264C1u, 0x0264E1u, 0x026501u, 0x026521u,
    0x026541u, 0x026561u, 0x026581u, 0x0265A1u, 0x0265C1u, 0x0265E1u, 0x026601u, 0x026621u, 0x026641u, 0x026661u,
    0x026681u, 0x0266A1u, 0x0266C1u, 0x0266E1u, 0x026701u, 0x026721u, 0x026741u, 0x026761u, 0x026781u, 0x0267A1u,
    0x0267C1u, 0x0267E1u, 0x026801u, 0x026821u, 0x026841u, 0x026861u, 0x026881u, 0x0268A1u, 0x0268C1u, 0x0268E1u,
    0x026901u, 0x026921u, 0x026941u, 0x026961u, 0x026981u, 0x0269A1u, 0x0269C1u, 0x0269E1u, 0x026A01u, 0x026A21u,
    0x026A41u, 0x026A61u, 0x026A81u, 0x026AA1u, 0x026AC1u, 0x026AE1u, 0x026B01u, 0x026B21u, 0x026B41u, 0x026B61u,
    0x026B81u, 0x026BA1u, 0x026BC1u, 0x026BE1u, 0x026C01u, 0x026C21u, 0x026C41u, 0x026C61u, 0x026C81u, 0x026CA1u,
    0x026CC1u, 0x026CE1u, 0x026D01u, 0x026D21u, 0x026D41u, 0x026D61u, 0x026D81u, 0x026DA1u, 0x026DC1u, 0x026DE1u,
    0x026E01u, 0x026E21u, 0x026E41u, 0x026E61u, 0x026E81u, 0x026EA1u, 0x026EC1u, 0x026EE1u, 0x026F01u, 0x026F21u,
    0x026F41u, 0x026F61u, 0x026F81u, 0x026FA1u, 0x026FC1u, 0x026FE1u, 0x027001u, 0x027021u, 0x027041u, 0x027061u,
    0x027081u, 0x0270A1u, 0x0270C1u, 0x0270E1u, 0x027101u, 0x027121u, 0x027141u, 0x027161u, 0x027181u, 0x0271A1u,
    0x0271C1u, 0x0271E1u, 0x027201u, 0x027221u, 0x027241u, 0x027261u, 0x027281u, 0x0272A1u, 0x0272C1u, 0x0272E1u,
    0x027301u, 0x027321u, 0x027341u, 0x027361u, 0x027381u, 0x0273A1u, 0x0273C1u, 0x0273E1u, 0x027401u, 0x027421u,
    0x027441u, 0x027461u, 0x027481u, 0x0274A1u, 0x0274C1u, 0x0274E1u, 0x027501u, 0x027521u, 0x027541u, 0x027561u,
    0x027581u, 0x0275A1u, 0x0275C1u, 0x0275E1u, 0x027601u, 0x027621u, 0x027641u, 0x027661u, 0x027681u, 0x0276A1u,
    0x0276C1u, 0x0276E1u, 0x027701u, 0x027721u, 0x027741u, 0x027761u, 0x027781u, 0x0277A1u, 0x0277C1u, 0x0277E1u,
    0x027801u, 0x027821u, 0x027841u, 0x027861u, 0x027881u, 0x0278A1u, 0x0278C1u, 0x0278E1u, 0x027901u, 0x027921u,
    0x027941u, 0x027961u, 0x027981u, 0x0279A1u, 0x0279C1u, 0x0279E1u, 0x027A01u, 0x027A21u, 0x027A41u, 0x027A61u,
    0x027A81u, 0x027AA1u, 0x027AC1u, 0x027AE1u, 0x027B01u, 0x027B21u, 0x027B41u, 0x027B61u, 0x027B81u, 0x027BA1u,
    0x027BC1u, 0x027BE1u, 0x027C01u, 0x027C21u, 0x027C41u, 0x027C61u, 0x027C81u, 0x027CA1u, 0x027CC1u, 0x027CE1u,
    0x027D01u, 0x027D21u, 0x027D41u, 0x027D61u, 0x027D81u, 0x027DA1u, 0x027DC1u, 0x027DE1u, 0x027E01u, 0x027E21u,
    0x027E41u, 0x027E61u, 0x027E81u, 0x027EA1u, 0x027EC1u, 0x027EE1u, 0x027F01u, 0x027F21u, 0x027F41u, 0x027F61u,
    0x027F81u, 0x027FA1u, 0x027FC1u, 0x027FE1u, 0x028001u, 0x028021u, 0x028041u, 0x028061u, 0x028081u, 0x0280A1u,
    0x0280C1u, 0x0280E1u, 0x028101u, 0x028121u, 0x028141u, 0x028161u, 0x028181u, 0x0281A1u, 0x0281C1u, 0x0281E1u,
    0x028201u, 0x028221u, 0x028241u, 0x028261u, 0x028281u, 0x0282A1u, 0x0282C1u, 0x0282E1u, 0x028301u, 0x028321u,
    0x028341u, 0x028361u, 0x028382u, 0x0283C2u, 0x028402u, 0x028443u, 0x0284A3u, 0x028502u, 0x028542u, 0x028582u,
    0x0285C2u, 0x028602u, 0x028642u, 0x028682u, 0x0286C2u, 0x028702u, 0x028741u, 0x028761u, 0x028781u, 0x0287A1u,
    0x0287C1u, 0x0287E1u, 0x028801u, 0x028821u, 0x028841u, 0x028861u, 0x028882u, 0x0288C2u, 0x028903u, 0x028963u,
    0x0289C2u, 0x028A02u, 0x028A42u, 0x028A82u, 0x028AC2u, 0x028B02u, 0x028B42u, 0x028B82u, 0x028BC2u, 0x028C02u,
    0x028C42u, 0x028C82u, 0x028CC2u, 0x028D02u, 0x028D42u, 0x028D82u, 0x028DC2u, 0x028E02u, 0x028E42u, 0x028E82u,
    0x028EC2u, 0x028F02u, 0x028F42u, 0x028F82u, 0x028FC2u, 0x029002u, 0x029042u, 0x029082u, 0x0290C2u, 0x029101u,
    0x029121u, 0x029141u, 0x029161u, 0x029181u, 0x0291A1u, 0x0291C1u, 0x0291E1u, 0x029201u, 0x029221u, 0x029241u,
    0x029261u, 0x029281u, 0x0292A1u, 0x0292C1u, 0x0292E1u, 0x029301u, 0x029321u, 0x029341u, 0x029361u, 0x029381u,
    0x0293A1u, 0x0293C1u, 0x0293E1u, 0x029401u, 0x029421u, 0x029441u, 0x029461u, 0x029481u, 0x0294A1u, 0x0294C1u,
    0x0294E1u, 0x029501u, 0x029521u, 0x029541u, 0x029561u, 0x029581u, 0x0295A1u, 0x0295C1u, 0x0295E1u, 0x029601u,
    0x029621u, 0x029641u, 0x029661u, 0x029681u, 0x0296A1u, 0x0296C1u, 0x0296E1u, 0x029701u, 0x029721u, 0x029741u,
    0x029761u, 0x029781u, 0x0297A1u, 0x0297C1u, 0x0297E1u, 0x029801u, 0x029821u, 0x029841u, 0x029861u, 0x029881u,
    0x0298A1u, 0x0298C1u, 0x0298E1u, 0x029901u, 0x029921u, 0x029941u, 0x029961u, 0x029981u, 0x0299A1u, 0x0299C1u,
    0x0299E1u, 0x029A01u, 0x029A21u, 0x029A41u, 0x029A61u, 0x029A81u, 0x029AA1u, 0x029AC1u, 0x029AE1u, 0x029B01u,
    0x029B21u, 0x029B41u, 0x029B61u, 0x029B82u, 0x029BC2u, 0x029C01u, 0x029C21u, 0x029C41u, 0x029C61u, 0x029C81u,
    0x029CA1u, 0x029CC1u, 0x029CE1u, 0x029D01u, 0x029D21u, 0x029D42u, 0x029D82u, 0x029DC1u, 0x029DE1u, 0x029E01u,
    0x029E21u, 0x029E41u, 0x029E61u, 0x029E81u, 0x029EA1u, 0x029EC1u, 0x029EE1u, 0x029F02u, 0x029F41u, 0x029F61u,
    0x029F81u, 0x029FA1u, 0x029FC1u, 0x029FE1u, 0x02A001u, 0x02A021u, 0x02A041u, 0x02A061u, 0x02A081u, 0x02A0A1u,
    0x02A0C3u, 0x02A123u, 0x02A183u, 0x02A1E3u, 0x02A243u, 0x02A2A3u, 0x02A303u, 0x02A363u, 0x02A3C3u, 0x02A423u,
    0x02A483u, 0x02A4E3u, 0x02A543u, 0x02A5A3u, 0x02A603u, 0x02A663u, 0x02A6C3u, 0x02A723u, 0x02A781u, 0x02A7A1u,
    0x02A7C1u, 0x02A7E1u, 0x02A803u, 0x02A863u, 0x02A8C3u, 0x02A923u, 0x02A983u, 0x02A9E2u, 0x02AA22u, 0x02AA62u,
    0x02AAA2u, 0x02AAE2u, 0x02AB22u, 0x02AB62u, 0x02ABA2u, 0x02ABE2u, 0x02AC22u, 0x02AC62u, 0x02ACA2u, 0x02ACE2u,
    0x02AD22u, 0x02AD62u, 0x02ADA2u, 0x02ADE2u, 0x02AE22u, 0x02AE62u, 0x02AEA2u, 0x02AEE2u, 0x02AF22u, 0x02AF62u,
    0x02AFA2u, 0x02AFE2u, 0x02B022u, 0x02B062u, 0x02B0A2u, 0x02B0E2u, 0x02B122u, 0x02B162u, 0x02B1A2u, 0x02B1E2u,
    0x02B222u, 0x02B262u, 0x02B2A2u, 0x02B2E2u, 0x02B322u, 0x02B362u, 0x02B3A2u, 0x02B3E2u, 0x02B422u, 0x02B462u,
    0x02B4A2u, 0x02B4E2u, 0x02B522u, 0x02B562u, 0x02B5A2u, 0x02B5E2u, 0x02B622u, 0x02B662u, 0x02B6A2u, 0x02B6E2u,
    0x02B722u, 0x02B762u, 0x02B7A2u, 0x02B7E2u, 0x02B822u, 0x02B862u, 0x02B8A2u, 0x02B8E2u, 0x02B922u, 0x02B962u,
    0x02B9A2u, 0x02B9E2u, 0x02BA22u, 0x02BA62u, 0x02BAA2u, 0x02BAE2u, 0x02BB22u, 0x02BB62u, 0x02BBA2u, 0x02BBE2u,
    0x02BC22u, 0x02BC62u, 0x02BCA2u, 0x02BCE2u, 0x02BD22u, 0x02BD62u, 0x02BDA2u, 0x02BDE2u, 0x02BE22u, 0x02BE62u,
    0x02BEA2u, 0x02BEE2u, 0x02BF22u, 0x02BF62u, 0x02BFA2u, 0x02BFE2u, 0x02C023u, 0x02C083u, 0x02C0E3u, 0x02C143u,
    0x02C1A3u, 0x02C203u, 0x02C263u, 0x02C2C3u, 0x02C323u, 0x02C383u, 0x02C3E3u, 0x02C443u, 0x02C4A2u, 0x02C4E2u,
    0x02C522u, 0x02C562u, 0x02C5A2u, 0x02C5E2u, 0x02C622u, 0x02C662u, 0x02C6A2u, 0x02C6E2u, 0x02C722u, 0x02C762u,
    0x02C7A2u, 0x02C7E2u, 0x02C822u, 0x02C862u, 0x02C8A2u, 0x02C8E2u, 0x02C922u, 0x02C962u, 0x02C9A2u, 0x02C9E2u,
    0x02CA22u, 0x02CA62u, 0x02CAA2u, 0x02CAE2u, 0x02CB22u, 0x02CB62u, 0x02CBA2u, 0x02CBE2u, 0x02CC22u, 0x02CC62u,
    0x02CCA2u, 0x02CCE2u, 0x02CD22u, 0x02CD62u, 0x02CDA2u, 0x02CDE2u, 0x02CE22u, 0x02CE62u, 0x02CEA2u, 0x02CEE2u,
    0x02CF22u, 0x02CF62u, 0x02CFA2u, 0x02CFE3u, 0x02D043u, 0x02D0A3u, 0x02D103u, 0x02D163u, 0x02D1C2u, 0x02D202u,
    0x02D242u, 0x02D282u, 0x02D2C2u, 0x02D302u, 0x02D342u, 0x02D382u, 0x02D3C2u, 0x02D402u, 0x02D442u, 0x02D482u,
    0x02D4C2u, 0x02D502u, 0x02D542u, 0x02D582u, 0x02D5C2u, 0x02D602u, 0x02D642u, 0x02D682u, 0x02D6C2u, 0x02D702u,
    0x02D742u, 0x02D782u, 0x02D7C2u, 0x02D802u, 0x02D842u, 0x02D882u, 0x02D8C2u, 0x02D902u, 0x02D942u, 0x02D982u,
    0x02D9C2u, 0x02DA02u, 0x02DA42u, 0x02DA82u, 0x02DAC2u, 0x02DB02u, 0x02DB42u, 0x02DB82u, 0x02DBC2u, 0x02DC02u,
    0x02DC42u, 0x02DC82u, 0x02DCC2u, 0x02DD02u, 0x02DD42u, 0x02DD82u, 0x02DDC2u, 0x02DE02u, 0x02DE42u, 0x02DE82u,
    0x02DEC2u, 0x02DF02u, 0x02DF42u, 0x02DF82u, 0x02DFC2u, 0x02E002u, 0x02E042u, 0x02E082u, 0x02E0C2u, 0x02E102u,
    0x02E142u, 0x02E182u, 0x02E1C2u, 0x02E202u, 0x02E242u, 0x02E283u, 0x02E2E3u, 0x02E342u, 0x02E382u, 0x02E3C2u,
    0x02E402u, 0x02E442u, 0x02E482u, 0x02E4C2u, 0x02E502u, 0x02E542u, 0x02E582u, 0x02E5C2u, 0x02E602u, 0x02E642u,
    0x02E682u, 0x02E6C2u, 0x02E702u, 0x02E742u, 0x02E783u, 0x02E7E3u, 0x02E843u, 0x02E8A2u, 0x02E8E2u, 0x02E922u,
    0x02E962u, 0x02E9A2u, 0x02E9E2u, 0x02EA22u, 0x02EA62u, 0x02EAA2u, 0x02EAE2u, 0x02EB22u, 0x02EB62u, 0x02EBA2u,
    0x02EBE2u, 0x02EC22u, 0x02EC62u, 0x02ECA2u, 0x02ECE2u, 0x02ED22u, 0x02ED62u, 0x02EDA2u, 0x02EDE2u, 0x02EE22u,
    0x02EE62u, 0x02EEA2u, 0x02EEE2u, 0x02EF22u, 0x02EF62u, 0x02EFA2u, 0x02EFE2u, 0x02F022u, 0x02F062u, 0x02F0A2u,
    0x02F0E2u, 0x02F122u, 0x02F162u, 0x02F1A2u, 0x02F1E2u, 0x02F222u, 0x02F262u, 0x02F2A2u, 0x02F2E2u, 0x02F322u,
    0x02F362u, 0x02F3A2u, 0x02F3E2u, 0x02F422u, 0x02F462u, 0x02F4A2u, 0x02F4E2u, 0x02F522u, 0x02F562u, 0x02F5A2u,
    0x02F5E2u, 0x02F622u, 0x02F662u, 0x02F6A2u, 0x02F6E2u, 0x02F722u, 0x02F762u, 0x02F7A2u, 0x02F7E2u, 0x02F822u,
    0x02F862u, 0x02F8A2u, 0x02F8E2u, 0x02F922u, 0x02F962u, 0x02F9A2u, 0x02F9E2u, 0x02FA22u, 0x02FA62u, 0x02FAA2u,
    0x02FAE3u, 0x02FB43u, 0x02FBA3u, 0x02FC03u, 0x02FC63u, 0x02FCC3u, 0x02FD23u, 0x02FD83u, 0x02FDE3u, 0x02FE43u,
    0x02FEA3u, 0x02FF03u, 0x02FF63u, 0x02FFC3u, 0x030023u, 0x030083u, 0x0300E3u, 0x030143u, 0x0301A3u, 0x030203u,
    0x030263u, 0x0302C3u, 0x030323u, 0x030383u, 0x0303E3u, 0x030443u, 0x0304A3u, 0x030503u, 0x030563u, 0x0305C3u,
    0x030623u, 0x030683u, 0x0306E3u, 0x030743u, 0x0307A3u, 0x030803u, 0x030863u, 0x0308C3u, 0x030923u, 0x030983u,
    0x0309E3u, 0x030A43u, 0x030AA3u, 0x030B03u, 0x030B63u, 0x030BC3u, 0x030C23u, 0x030C83u, 0x030CE3u, 0x030D43u,
    0x030DA3u, 0x030E03u, 0x030E63u, 0x030EC3u, 0x030F23u, 0x030F83u, 0x030FE3u, 0x031043u, 0x0310A3u, 0x031103u,
    0x031163u, 0x0311C3u, 0x031223u, 0x031283u, 0x0312E3u, 0x031343u, 0x0313A3u, 0x031403u, 0x031463u, 0x0314C3u,
    0x031523u, 0x031583u, 0x0315E3u, 0x031643u, 0x0316A3u, 0x031703u, 0x031763u, 0x0317C3u, 0x031823u, 0x031883u,
    0x0318E3u, 0x031943u, 0x0319A3u, 0x031A03u, 0x031A63u, 0x031AC3u, 0x031B23u, 0x031B83u, 0x031BE3u, 0x031C43u,
    0x031CA3u, 0x031D03u, 0x031D63u, 0x031DC3u, 0x031E23u, 0x031E83u, 0x031EE3u, 0x031F43u, 0x031FA3u, 0x032003u,
    0x032063u, 0x0320C3u, 0x032123u, 0x032183u, 0x0321E3u, 0x032243u, 0x0322A3u, 0x032303u, 0x032363u, 0x0323C3u,
    0x032423u, 0x032483u, 0x0324E3u, 0x032543u, 0x0325A3u, 0x032603u, 0x032663u, 0x0326C3u, 0x032723u, 0x032783u,
    0x0327E4u, 0x032864u, 0x0328E4u, 0x032964u, 0x0329E4u, 0x032A64u, 0x032AE4u, 0x032B63u, 0x032BD2u, 0x032E08u,
    0x032F04u, 0x032F81u, 0x032FA1u, 0x032FC1u, 0x032FE1u, 0x033001u, 0x033021u, 0x033041u, 0x033061u, 0x033081u,
    0x0330A3u, 0x033102u, 0x033141u, 0x033161u, 0x033181u, 0x0331A1u, 0x0331C1u, 0x0331E1u, 0x033201u, 0x033221u,
    0x033241u, 0x033261u, 0x033281u, 0x0332A1u, 0x0332C1u, 0x0332E1u, 0x033301u, 0x033321u, 0x033341u, 0x033361u,
    0x033381u, 0x0333A1u, 0x0333C1u, 0x0333E1u, 0x033402u, 0x033442u, 0x033482u, 0x0334C2u, 0x033501u, 0x033521u,
    0x033541u, 0x033561u, 0x033581u, 0x0335A1u, 0x0335C1u, 0x0335E1u, 0x033601u, 0x033621u, 0x033641u, 0x033661u,
    0x033681u, 0x0336A1u, 0x0336C1u, 0x0336E1u, 0x033701u, 0x033721u, 0x033741u, 0x033761u, 0x033781u, 0x0337A1u,
    0x0337C1u, 0x0337E1u, 0x033801u, 0x033821u, 0x033841u, 0x033861u, 0x033881u, 0x0338A2u, 0x0338E2u, 0x033922u,
    0x033962u, 0x0339A2u, 0x0339E2u, 0x033A22u, 0x033A62u, 0x033AA2u, 0x033AE2u, 0x033B22u, 0x033B62u, 0x033BA2u,
    0x033BE2u, 0x033C21u, 0x033C42u, 0x033C82u, 0x033CC2u, 0x033D02u, 0x033D42u, 0x033D82u, 0x033DC2u, 0x033E02u,
    0x033E42u, 0x033E82u, 0x033EC2u, 0x033F02u, 0x033F41u, 0x033F61u, 0x033F81u, 0x033FA1u, 0x033FC1u, 0x033FE1u,
    0x034001u, 0x034021u, 0x034041u, 0x034061u, 0x034081u, 0x0340A1u, 0x0340C1u, 0x0340E1u, 0x034101u, 0x034121u,
    0x034141u, 0x034161u, 0x034181u, 0x0341A1u, 0x0341C1u, 0x0341E1u, 0x034201u, 0x034221u, 0x034241u, 0x034261u,
    0x034281u, 0x0342A1u, 0x0342C1u, 0x0342E1u, 0x034301u, 0x034321u, 0x034341u, 0x034361u, 0x034381u, 0x0343A1u,
    0x0343C1u, 0x0343E1u, 0x034401u, 0x034421u, 0x034441u, 0x034461u, 0x034481u, 0x0344A1u, 0x0344C1u, 0x0344E1u,
    0x034501u, 0x034521u, 0x034541u, 0x034561u, 0x034581u, 0x0345A1u, 0x0345C1u, 0x0345E1u, 0x034601u, 0x034621u,
    0x034641u, 0x034661u, 0x034681u, 0x0346A1u, 0x0346C1u, 0x0346E1u, 0x034701u, 0x034721u, 0x034741u, 0x034761u,
    0x034781u, 0x0347A1u, 0x0347C1u, 0x0347E1u, 0x034801u, 0x034821u, 0x034841u, 0x034861u, 0x034881u, 0x0348A1u,
    0x0348C1u, 0x0348E1u, 0x034901u, 0x034921u, 0x034941u, 0x034961u, 0x034981u, 0x0349A1u, 0x0349C1u, 0x0349E1u,
    0x034A01u, 0x034A21u, 0x034A41u, 0x034A61u, 0x034A81u, 0x034AA1u, 0x034AC1u, 0x034AE1u, 0x034B01u, 0x034B21u,
    0x034B41u, 0x034B61u, 0x034B81u, 0x034BA1u, 0x034BC1u, 0x034BE1u, 0x034C01u, 0x034C21u, 0x034C43u, 0x034CA3u,
    0x034D03u, 0x034D63u, 0x034DC3u, 0x034E23u, 0x034E82u, 0x034EC2u, 0x034F01u, 0x034F21u, 0x034F41u, 0x034F61u,
    0x034F81u, 0x034FA1u, 0x034FC1u, 0x034FE1u, 0x035001u, 0x035021u, 0x035041u, 0x035061u, 0x035081u, 0x0350A1u,
    0x0350C1u, 0x0350E1u, 0x035101u, 0x035121u, 0x035141u, 0x035161u, 0x035181u, 0x0351A1u, 0x0351C1u, 0x0351E1u,
    0x035201u, 0x035221u, 0x035241u, 0x035261u, 0x035281u, 0x0352A1u, 0x0352C1u, 0x0352E1u, 0x035301u, 0x035321u,
    0x035341u, 0x035361u, 0x035381u, 0x0353A1u, 0x0353C1u, 0x0353E1u, 0x035401u, 0x035421u, 0x035441u, 0x035461u,
    0x035481u, 0x0354A1u, 0x0354C1u, 0x0354E1u, 0x035501u, 0x035521u, 0x035541u, 0x035561u, 0x035581u, 0x0355A1u,
    0x0355C1u, 0x0355E1u, 0x035601u, 0x035621u, 0x035641u, 0x035661u, 0x035681u, 0x0356A1u, 0x0356C1u, 0x0356E1u,
    0x035701u, 0x035721u, 0x035741u, 0x035761u, 0x035781u, 0x0357A1u, 0x0357C1u, 0x0357E1u, 0x035801u, 0x035821u,
    0x035841u, 0x035861u, 0x035881u, 0x0358A1u, 0x0358C1u, 0x0358E1u, 0x035901u, 0x035921u, 0x035941u, 0x035961u,
    0x035981u, 0x0359A1u, 0x0359C1u, 0x0359E1u, 0x035A01u, 0x035A21u, 0x035A41u, 0x035A61u, 0x035A81u, 0x035AA1u,
    0x035AC1u, 0x035AE1u, 0x035B01u, 0x035B21u, 0x035B41u, 0x035B61u, 0x035B81u, 0x035BA1u, 0x035BC1u, 0x035BE1u,
    0x035C01u, 0x035C21u, 0x035C41u, 0x035C61u, 0x035C81u, 0x035CA1u, 0x035CC1u, 0x035CE1u, 0x035D01u, 0x035D21u,
    0x035D41u, 0x035D61u, 0x035D81u, 0x035DA1u, 0x035DC1u, 0x035DE1u, 0x035E01u, 0x035E21u, 0x035E41u, 0x035E61u,
    0x035E81u, 0x035EA1u, 0x035EC1u, 0x035EE1u, 0x035F01u, 0x035F21u, 0x035F41u, 0x035F61u, 0x035F81u, 0x035FA1u,
    0x035FC1u, 0x035FE1u, 0x036001u, 0x036021u, 0x036041u, 0x036061u, 0x036081u, 0x0360A1u, 0x0360C1u, 0x0360E1u,
    0x036101u, 0x036121u, 0x036141u, 0x036161u, 0x036181u, 0x0361A1u, 0x0361C1u, 0x0361E1u, 0x036201u, 0x036221u,
    0x036241u, 0x036261u, 0x036281u, 0x0362A1u, 0x0362C1u, 0x0362E1u, 0x036301u, 0x036321u, 0x036341u, 0x036361u,
    0x036381u, 0x0363A1u, 0x0363C1u, 0x0363E1u, 0x036401u, 0x036421u, 0x036441u, 0x036461u, 0x036481u, 0x0364A1u,
    0x0364C1u, 0x0364E1u, 0x036501u, 0x036521u, 0x036541u, 0x036561u, 0x036581u, 0x0365A1u, 0x0365C1u, 0x0365E1u,
    0x036601u, 0x036621u, 0x036641u, 0x036661u, 0x036681u, 0x0366A1u, 0x0366C1u, 0x0366E1u, 0x036701u, 0x036721u,
    0x036741u, 0x036761u, 0x036781u, 0x0367A1u, 0x0367C1u, 0x0367E1u, 0x036801u, 0x036821u, 0x036841u, 0x036861u,
    0x036881u, 0x0368A1u, 0x0368C1u, 0x0368E1u, 0x036901u, 0x036921u, 0x036941u, 0x036961u, 0x036981u, 0x0369A1u,
    0x0369C2u, 0x036A01u, 0x036A21u, 0x036A41u, 0x036A61u, 0x036A81u, 0x036AA1u, 0x036AC1u, 0x036AE1u, 0x036B01u,
    0x036B21u
};

static const uint16_t k_st3_nfkd_pool[7002] = {
    0x0020u, 0x0020u, 0x0308u, 0x0061u, 0x0020u, 0x0304u, 0x0032u, 0x0033u, 0x0020u, 0x0301u, 0x03BCu, 0x0020u,
    0x0327u, 0x0031u, 0x006Fu, 0x0031u, 0x2044u, 0x0034u, 0x0031u, 0x2044u, 0x0032u, 0x0033u, 0x2044u, 0x0034u,
    0x0041u, 0x0300u, 0x0041u, 0x0301u, 0x0041u, 0x0302u, 0x0041u, 0x0303u, 0x0041u, 0x0308u, 0x0041u, 0x030Au,
    0x0043u, 0x0327u, 0x0045u, 0x0300u, 0x0045u, 0x0301u, 0x0045u, 0x0302u, 0x0045u, 0x0308u, 0x0049u, 0x0300u,
    0x0049u, 0x0301u, 0x0049u, 0x0302u, 0x0049u, 0x0308u, 0x004Eu, 0x0303u, 0x004Fu, 0x0300u, 0x004Fu, 0x0301u,
    0x004Fu, 0x0302u, 0x004Fu, 0x0303u, 0x004Fu, 0x0308u, 0x0055u, 0x0300u, 0x0055u, 0x0301u, 0x0055u, 0x0302u,
    0x0055u, 0x0308u, 0x0059u, 0x0301u, 0x0061u, 0x0300u, 0x0061u, 0x0301u, 0x0061u, 0x0302u, 0x0061u, 0x0303u,
    0x0061u, 0x0308u, 0x0061u, 0x030Au, 0x0063u, 0x0327u, 0x0065u, 0x0300u, 0x0065u, 0x0301u, 0x0065u, 0x0302u,
    0x0065u, 0x0308u, 0x0069u, 0x0300u, 0x0069u, 0x0301u, 0x0069u, 0x0302u, 0x0069u, 0x0308u, 0x006Eu, 0x0303u,
    0x006Fu, 0x0300u, 0x006Fu, 0x0301u, 0x006Fu, 0x0302u, 0x006Fu, 0x0303u, 0x006Fu, 0x0308u, 0x0075u, 0x0300u,
    0x0075u, 0x0301u, 0x0075u, 0x0302u, 0x0075u, 0x0308u, 0x0079u, 0x0301u, 0x0079u, 0x0308u, 0x0041u, 0x0304u,
    0x0061u, 0x0304u, 0x0041u, 0x0306u, 0x0061u, 0x0306u, 0x0041u, 0x0328u, 0x0061u, 0x0328u, 0x0043u, 0x0301u,
    0x0063u, 0x0301u, 0x0043u, 0x0302u, 0x0063u, 0x0302u, 0x0043u, 0x0307u, 0x0063u, 0x0307u, 0x0043u, 0x030Cu,
    0x0063u, 0x030Cu, 0x0044u, 0x030Cu, 0x0064u, 0x030Cu, 0x0045u, 0x0304u, 0x0065u, 0x0304u, 0x0045u, 0x0306u,
    0x0065u, 0x0306u, 0x0045u, 0x0307u, 0x0065u, 0x0307u, 0x0045u, 0x0328u, 0x0065u, 0x0328u, 0x0045u, 0x030Cu,
    0x0065u, 0x030Cu, 0x0047u, 0x0302u, 0x0067u, 0x0302u, 0x0047u, 0x0306u, 0x0067u, 0x0306u, 0x0047u, 0x0307u,
    0x0067u, 0x0307u, 0x0047u, 0x0327u, 0x0067u, 0x0327u, 0x0048u, 0x0302u, 0x0068u, 0x0302u, 0x0049u, 0x0303u,
    0x0069u, 0x0303u, 0x0049u, 0x0304u, 0x0069u, 0x0304u, 0x0049u, 0x0306u, 0x0069u, 0x0306u, 0x0049u, 0x0328u,
    0x0069u, 0x0328u, 0x0049u, 0x0307u, 0x0049u, 0x004Au, 0x0069u, 0x006Au, 0x004Au, 0x0302u, 0x006Au, 0x0302u,
    0x004Bu, 0x0327u, 0x006Bu, 0x0327u, 0x004Cu, 0x0301u, 0x006Cu, 0x0301u, 0x004Cu, 0x0327u, 0x006Cu, 0x0327u,
    0x004Cu, 0x030Cu, 0x006Cu, 0x030Cu, 0x004Cu, 0x00B7u, 0x006Cu, 0x00B7u, 0x004Eu, 0x0301u, 0x006Eu, 0x0301u,
    0x004Eu, 0x0327u, 0x006Eu, 0x0327u, 0x004Eu, 0x030Cu, 0x006Eu, 0x030Cu, 0x02BCu, 0x006Eu, 0x004Fu, 0x0304u,
    0x006Fu, 0x0304u, 0x004Fu, 0x0306u, 0x006Fu, 0x0306u, 0x004Fu, 0x030Bu, 0x006Fu, 0x030Bu, 0x0052u, 0x0301u,
    0x0072u, 0x0301u, 0x0052u, 0x0327u, 0x0072u, 0x0327u, 0x0052u, 0x030Cu, 0x0072u, 0x030Cu, 0x0053u, 0x0301u,
    0x0073u, 0x0301u, 0x0053u, 0x0302u, 0x0073u, 0x0302u, 0x0053u, 0x0327u, 0x0073u, 0x0327u, 0x0053u, 0x030Cu,
    0x0073u, 0x030Cu, 0x0054u, 0x0327u, 0x0074u, 0x0327u, 0x0054u, 0x030Cu, 0x0074u, 0x030Cu, 0x0055u, 0x0303u,
    0x0075u, 0x0303u, 0x0055u, 0x0304u, 0x0075u, 0x0304u, 0x0055u, 0x0306u, 0x0075u, 0x0306u, 0x0055u, 0x030Au,
    0x0075u, 0x030Au, 0x0055u, 0x030Bu, 0x0075u, 0x030Bu, 0x0055u, 0x0328u, 0x0075u, 0x0328u, 0x0057u, 0x0302u,
    0x0077u, 0x0302u, 0x0059u, 0x0302u, 0x0079u, 0x0302u, 0x0059u, 0x0308u, 0x005Au, 0x0301u, 0x007Au, 0x0301u,
    0x005Au, 0x0307u, 0x007Au, 0x0307u, 0x005Au, 0x030Cu, 0x007Au, 0x030Cu, 0x0073u, 0x004Fu, 0x031Bu, 0x006Fu,
    0x031Bu, 0x0055u, 0x031Bu, 0x0075u, 0x031Bu, 0x0044u, 0x005Au, 0x030Cu, 0x0044u, 0x007Au, 0x030Cu, 0x0064u,
    0x007Au, 0x030Cu, 0x004Cu, 0x004Au, 0x004Cu, 0x006Au, 0x006Cu, 0x006Au, 0x004Eu, 0x004Au, 0x004Eu, 0x006Au,
    0x006Eu, 0x006Au, 0x0041u, 0x030Cu, 0x0061u, 0x030Cu, 0x0049u, 0x030Cu, 0x0069u, 0x030Cu, 0x004Fu, 0x030Cu,
    0x006Fu, 0x030Cu, 0x0055u, 0x030Cu, 0x0075u, 0x030Cu, 0x0055u, 0x0308u, 0x0304u, 0x0075u, 0x0308u, 0x0304u,
    0x0055u, 0x0308u, 0x0301u, 0x0075u, 0x0308u, 0x0301u, 0x0055u, 0x0308u, 0x030Cu, 0x0075u, 0x0308u, 0x030Cu,
    0x0055u, 0x0308u, 0x0300u, 0x0075u, 0x0308u, 0x0300u, 0x0041u, 0x0308u, 0x0304u, 0x0061u, 0x0308u, 0x0304u,
    0x0041u, 0x0307u, 0x0304u, 0x0061u, 0x0307u, 0x0304u, 0x00C6u, 0x0304u, 0x00E6u, 0x0304u, 0x0047u, 0x030Cu,
    0x0067u, 0x030Cu, 0x004Bu, 0x030Cu, 0x006Bu, 0x030Cu, 0x004Fu, 0x0328u, 0x006Fu, 0x0328u, 0x004Fu, 0x0328u,
    0x0304u, 0x006Fu, 0x0328u, 0x0304u, 0x01B7u, 0x030Cu, 0x0292u, 0x030Cu, 0x006Au, 0x030Cu, 0x0044u, 0x005Au,
    0x0044u, 0x007Au, 0x0064u, 0x007Au, 0x0047u, 0x0301u, 0x0067u, 0x0301u, 0x004Eu, 0x0300u, 0x006Eu, 0x0300u,
    0x0041u, 0x030Au, 0x0301u, 0x0061u, 0x030Au, 0x0301u, 0x00C6u, 0x0301u, 0x00E6u, 0x0301u, 0x00D8u, 0x0301u,
    0x00F8u, 0x0301u, 0x0041u, 0x030Fu, 0x0061u, 0x030Fu, 0x0041u, 0x0311u, 0x0061u, 0x0311u, 0x0045u, 0x030Fu,
    0x0065u, 0x030Fu, 0x0045u, 0x0311u, 0x0065u, 0x0311u, 0x0049u, 0x030Fu, 0x0069u, 0x030Fu, 0x0049u, 0x0311u,
    0x0069u, 0x0311u, 0x004Fu, 0x030Fu, 0x006Fu, 0x030Fu, 0x004Fu, 0x0311u, 0x006Fu, 0x0311u, 0x0052u, 0x030Fu,
    0x0072u, 0x030Fu, 0x0052u, 0x0311u, 0x0072u, 0x0311u, 0x0055u, 0x030Fu, 0x0075u, 0x030Fu, 0x0055u, 0x0311u,
    0x0075u, 0x0311u, 0x0053u, 0x0326u, 0x0073u, 0x0326u, 0x0054u, 0x0326u, 0x0074u, 0x0326u, 0x0048u, 0x030Cu,
    0x0068u, 0x030Cu, 0x0041u, 0x0307u, 0x0061u, 0x0307u, 0x0045u, 0x0327u, 0x0065u, 0x0327u, 0x004Fu, 0x0308u,
    0x0304u, 0x006Fu, 0x0308u, 0x0304u, 0x004Fu, 0x0303u, 0x0304u, 0x006Fu, 0x0303u, 0x0304u, 0x004Fu, 0x0307u,
    0x006Fu, 0x0307u, 0x004Fu, 0x0307u, 0x0304u, 0x006Fu, 0x0307u, 0x0304u, 0x0059u, 0x0304u, 0x0079u, 0x0304u,
    0x0068u, 0x0266u, 0x006Au, 0x0072u, 0x0279u, 0x027Bu, 0x0281u, 0x0077u, 0x0079u, 0x0020u, 0x0306u, 0x0020u,
    0x0307u, 0x0020u, 0x030Au, 0x0020u, 0x0328u, 0x0020u, 0x0303u, 0x0020u, 0x030Bu, 0x0263u, 0x006Cu, 0x0073u,
    0x0078u, 0x0295u, 0x0300u, 0x0301u, 0x0313u, 0x0308u, 0x0301u, 0x02B9u, 0x0020u, 0x0345u, 0x003Bu, 0x0020u,
    0x0301u, 0x0020u, 0x0308u, 0x0301u, 0x0391u, 0x0301u, 0x00B7u, 0x0395u, 0x0301u, 0x0397u, 0x0301u, 0x0399u,
    0x0301u, 0x039Fu, 0x0301u, 0x03A5u, 0x0301u, 0x03A9u, 0x0301u, 0x03B9u, 0x0308u, 0x0301u, 0x0399u, 0x0308u,
    0x03A5u, 0x0308u, 0x03B1u, 0x0301u, 0x03B5u, 0x0301u, 0x03B7u, 0x0301u, 0x03B9u, 0x0301u, 0x03C5u, 0x0308u,
    0x0301u, 0x03B9u, 0x0308u, 0x03C5u, 0x0308u, 0x03BFu, 0x0301u, 0x03C5u, 0x0301u, 0x03C9u, 0x0301u, 0x03B2u,
    0x03B8u, 0x03A5u, 0x03A5u, 0x0301u, 0x03A5u, 0x0308u, 0x03C6u, 0x03C0u, 0x03BAu, 0x03C1u, 0x03C2u, 0x0398u,
    0x03B5u, 0x03A3u, 0x0415u, 0x0300u, 0x0415u, 0x0308u, 0x0413u, 0x0301u, 0x0406u, 0x0308u, 0x041Au, 0x0301u,
    0x0418u, 0x0300u, 0x0423u, 0x0306u, 0x0418u, 0x0306u, 0x0438u, 0x0306u, 0x0435u, 0x0300u, 0x0435u, 0x0308u,
    0x0433u, 0x0301u, 0x0456u, 0x0308u, 0x043Au, 0x0301u, 0x0438u, 0x0300u, 0x0443u, 0x0306u, 0x0474u, 0x030Fu,
    0x0475u, 0x030Fu, 0x0416u, 0x0306u, 0x0436u, 0x0306u, 0x0410u, 0x0306u, 0x0430u, 0x0306u, 0x0410u, 0x0308u,
    0x0430u, 0x0308u, 0x0415u, 0x0306u, 0x0435u, 0x0306u, 0x04D8u, 0x0308u, 0x04D9u, 0x0308u, 0x0416u, 0x0308u,
    0x0436u, 0x0308u, 0x0417u, 0x0308u, 0x0437u, 0x0308u, 0x0418u, 0x0304u, 0x0438u, 0x0304u, 0x0418u, 0x0308u,
    0x0438u, 0x0308u, 0x041Eu, 0x0308u, 0x043Eu, 0x0308u, 0x04E8u, 0x0308u, 0x04E9u, 0x0308u, 0x042Du, 0x0308u,
    0x044Du, 0x0308u, 0x0423u, 0x0304u, 0x0443u, 0x0304u, 0x0423u, 0x0308u, 0x0443u, 0x0308u, 0x0423u, 0x030Bu,
    0x0443u, 0x030Bu, 0x0427u, 0x0308u, 0x0447u, 0x0308u, 0x042Bu, 0x0308u, 0x044Bu, 0x0308u, 0x0565u, 0x0582u,
    0x0627u, 0x0653u, 0x0627u, 0x0654u, 0x0648u, 0x0654u, 0x0627u, 0x0655u, 0x064Au, 0x0654u, 0x0627u, 0x0674u,
    0x0648u, 0x0674u, 0x06C7u, 0x0674u, 0x064Au, 0x0674u, 0x06D5u, 0x0654u, 0x06C1u, 0x0654u, 0x06D2u, 0x0654u,
    0x0928u, 0x093Cu, 0x0930u, 0x093Cu, 0x0933u, 0x093Cu, 0x0915u, 0x093Cu, 0x0916u, 0x093Cu, 0x0917u, 0x093Cu,
    0x091Cu, 0x093Cu, 0x0921u, 0x093Cu, 0x0922u, 0x093Cu, 0x092Bu, 0x093Cu, 0x092Fu, 0x093Cu, 0x09C7u, 0x09BEu,
    0x09C7u, 0x09D7u, 0x09A1u, 0x09BCu, 0x09A2u, 0x09BCu, 0x09AFu, 0x09BCu, 0x0A32u, 0x0A3Cu, 0x0A38u, 0x0A3Cu,
    0x0A16u, 0x0A3Cu, 0x0A17u, 0x0A3Cu, 0x0A1Cu, 0x0A3Cu, 0x0A2Bu, 0x0A3Cu, 0x0B47u, 0x0B56u, 0x0B47u, 0x0B3Eu,
    0x0B47u, 0x0B57u, 0x0B21u, 0x0B3Cu, 0x0B22u, 0x0B3Cu, 0x0B92u, 0x0BD7u, 0x0BC6u, 0x0BBEu, 0x0BC7u, 0x0BBEu,
    0x0BC6u, 0x0BD7u, 0x0C46u, 0x0C56u, 0x0CBFu, 0x0CD5u, 0x0CC6u, 0x0CD5u, 0x0CC6u, 0x0CD6u, 0x0CC6u, 0x0CC2u,
    0x0CC6u, 0x0CC2u, 0x0CD5u, 0x0D46u, 0x0D3Eu, 0x0D47u, 0x0D3Eu, 0x0D46u, 0x0D57u, 0x0DD9u, 0x0DCAu, 0x0DD9u,
    0x0DCFu, 0x0DD9u, 0x0DCFu, 0x0DCAu, 0x0DD9u, 0x0DDFu, 0x0E4Du, 0x0E32u, 0x0ECDu, 0x0EB2u, 0x0EABu, 0x0E99u,
    0x0EABu, 0x0EA1u, 0x0F0Bu, 0x0F42u, 0x0FB7u, 0x0F4Cu, 0x0FB7u, 0x0F51u, 0x0FB7u, 0x0F56u, 0x0FB7u, 0x0F5Bu,
    0x0FB7u, 0x0F40u, 0x0FB5u, 0x0F71u, 0x0F72u, 0x0F71u, 0x0F74u, 0x0FB2u, 0x0F80u, 0x0FB2u, 0x0F71u, 0x0F80u,
    0x0FB3u, 0x0F80u, 0x0FB3u, 0x0F71u, 0x0F80u, 0x0F71u, 0x0F80u, 0x0F92u, 0x0FB7u, 0x0F9Cu, 0x0FB7u, 0x0FA1u,
    0x0FB7u, 0x0FA6u, 0x0FB7u, 0x0FABu, 0x0FB7u, 0x0F90u, 0x0FB5u, 0x1025u, 0x102Eu, 0x10DCu, 0x1B05u, 0x1B35u,
    0x1B07u, 0x1B35u, 0x1B09u, 0x1B35u, 0x1B0Bu, 0x1B35u, 0x1B0Du, 0x1B35u, 0x1B11u, 0x1B35u, 0x1B3Au, 0x1B35u,
    0x1B3Cu, 0x1B35u, 0x1B3Eu, 0x1B35u, 0x1B3Fu, 0x1B35u, 0x1B42u, 0x1B35u, 0x0041u, 0x00C6u, 0x0042u, 0x0044u,
    0x0045u, 0x018Eu, 0x0047u, 0x0048u, 0x0049u, 0x004Au, 0x004Bu, 0x004Cu, 0x004Du, 0x004Eu, 0x004Fu, 0x0222u,
    0x0050u, 0x0052u, 0x0054u, 0x0055u, 0x0057u, 0x0061u, 0x0250u, 0x0251u, 0x1D02u, 0x0062u, 0x0064u, 0x0065u,
    0x0259u, 0x025Bu, 0x025Cu, 0x0067u, 0x006Bu, 0x006Du, 0x014Bu, 0x006Fu, 0x0254u, 0x1D16u, 0x1D17u, 0x0070u,
    0x0074u, 0x0075u, 0x1D1Du, 0x026Fu, 0x0076u, 0x1D25u, 0x03B2u, 0x03B3u, 0x03B4u, 0x03C6u, 0x03C7u, 0x0069u,
    0x0072u, 0x0075u, 0x0076u, 0x03B2u, 0x03B3u, 0x03C1u, 0x03C6u, 0x03C7u, 0x043Du, 0x0252u, 0x0063u, 0x0255u,
    0x00F0u, 0x025Cu, 0x0066u, 0x025Fu, 0x0261u, 0x0265u, 0x0268u, 0x0269u, 0x026Au, 0x1D7Bu, 0x029Du, 0x026Du,
    0x1D85u, 0x029Fu, 0x0271u, 0x0270u, 0x0272u, 0x0273u, 0x0274u, 0x0275u, 0x0278u, 0x0282u, 0x0283u, 0x01ABu,
    0x0289u, 0x028Au, 0x1D1Cu, 0x028Bu, 0x028Cu, 0x007Au, 0x0290u, 0x0291u, 0x0292u, 0x03B8u, 0x0041u, 0x0325u,
    0x0061u, 0x0325u, 0x0042u, 0x0307u, 0x0062u, 0x0307u, 0x0042u, 0x0323u, 0x0062u, 0x0323u, 0x0042u, 0x0331u,
    0x0062u, 0x0331u, 0x0043u, 0x0327u, 0x0301u, 0x0063u, 0x0327u, 0x0301u, 0x0044u, 0x0307u, 0x0064u, 0x0307u,
    0x0044u, 0x0323u, 0x0064u, 0x0323u, 0x0044u, 0x0331u, 0x0064u, 0x0331u, 0x0044u, 0x0327u, 0x0064u, 0x0327u,
    0x0044u, 0x032Du, 0x0064u, 0x032Du, 0x0045u, 0x0304u, 0x0300u, 0x0065u, 0x0304u, 0x0300u, 0x0045u, 0x0304u,
    0x0301u, 0x0065u, 0x0304u, 0x0301u, 0x0045u, 0x032Du, 0x0065u, 0x032Du, 0x0045u, 0x0330u, 0x0065u, 0x0330u,
    0x0045u, 0x0327u, 0x0306u, 0x0065u, 0x0327u, 0x0306u, 0x0046u, 0x0307u, 0x0066u, 0x0307u, 0x0047u, 0x0304u,
    0x0067u, 0x0304u, 0x0048u, 0x0307u, 0x0068u, 0x0307u, 0x0048u, 0x0323u, 0x0068u, 0x0323u, 0x0048u, 0x0308u,
    0x0068u, 0x0308u, 0x0048u, 0x0327u, 0x0068u, 0x0327u, 0x0048u, 0x032Eu, 0x0068u, 0x032Eu, 0x0049u, 0x0330u,
    0x0069u, 0x0330u, 0x0049u, 0x0308u, 0x0301u, 0x0069u, 0x0308u, 0x0301u, 0x004Bu, 0x0301u, 0x006Bu, 0x0301u,
    0x004Bu, 0x0323u, 0x006Bu, 0x0323u, 0x004Bu, 0x0331u, 0x006Bu, 0x0331u, 0x004Cu, 0x0323u, 0x006Cu, 0x0323u,
    0x004Cu, 0x0323u, 0x0304u, 0x006Cu, 0x0323u, 0x0304u, 0x004Cu, 0x0331u, 0x006Cu, 0x0331u, 0x004Cu, 0x032Du,
    0x006Cu, 0x032Du, 0x004Du, 0x0301u, 0x006Du, 0x0301u, 0x004Du, 0x0307u, 0x006Du, 0x0307u, 0x004Du, 0x0323u,
    0x006Du, 0x0323u, 0x004Eu, 0x0307u, 0x006Eu, 0x0307u, 0x004Eu, 0x0323u, 0x006Eu, 0x0323u, 0x004Eu, 0x0331u,
    0x006Eu, 0x0331u, 0x004Eu, 0x032Du, 0x006Eu, 0x032Du, 0x004Fu, 0x0303u, 0x0301u, 0x006Fu, 0x0303u, 0x0301u,
    0x004Fu, 0x0303u, 0x0308u, 0x006Fu, 0x0303u, 0x0308u, 0x004Fu, 0x0304u, 0x0300u, 0x006Fu, 0x0304u, 0x0300u,
    0x004Fu, 0x0304u, 0x0301u, 0x006Fu, 0x0304u, 0x0301u, 0x0050u, 0x0301u, 0x0070u, 0x0301u, 0x0050u, 0x0307u,
    0x0070u, 0x0307u, 0x0052u, 0x0307u, 0x0072u, 0x0307u, 0x0052u, 0x0323u, 0x0072u, 0x0323u, 0x0052u, 0x0323u,
    0x0304u, 0x0072u, 0x0323u, 0x0304u, 0x0052u, 0x0331u, 0x0072u, 0x0331u, 0x0053u, 0x0307u, 0x0073u, 0x0307u,
    0x0053u, 0x0323u, 0x0073u, 0x0323u, 0x0053u, 0x0301u, 0x0307u, 0x0073u, 0x0301u, 0x0307u, 0x0053u, 0x030Cu,
    0x0307u, 0x0073u, 0x030Cu, 0x0307u, 0x0053u, 0x0323u, 0x0307u, 0x0073u, 0x0323u, 0x0307u, 0x0054u, 0x0307u,
    0x0074u, 0x0307u, 0x0054u, 0x0323u, 0x0074u, 0x0323u, 0x0054u, 0x0331u, 0x0074u, 0x0331u, 0x0054u, 0x032Du,
    0x0074u, 0x032Du, 0x0055u, 0x0324u, 0x0075u, 0x0324u, 0x0055u, 0x0330u, 0x0075u, 0x0330u, 0x0055u, 0x032Du,
    0x0075u, 0x032Du, 0x0055u, 0x0303u, 0x0301u, 0x0075u, 0x0303u, 0x0301u, 0x0055u, 0x0304u, 0x0308u, 0x0075u,
    0x0304u, 0x0308u, 0x0056u, 0x0303u, 0x0076u, 0x0303u, 0x0056u, 0x0323u, 0x0076u, 0x0323u, 0x0057u, 0x0300u,
    0x0077u, 0x0300u, 0x0057u, 0x0301u, 0x0077u, 0x0301u, 0x0057u, 0x0308u, 0x0077u, 0x0308u, 0x0057u, 0x0307u,
    0x0077u, 0x0307u, 0x0057u, 0x0323u, 0x0077u, 0x0323u, 0x0058u, 0x0307u, 0x0078u, 0x0307u, 0x0058u, 0x0308u,
    0x0078u, 0x0308u, 0x0059u, 0x0307u, 0x0079u, 0x0307u, 0x005Au, 0x0302u, 0x007Au, 0x0302u, 0x005Au, 0x0323u,
    0x007Au, 0x0323u, 0x005Au, 0x0331u, 0x007Au, 0x0331u, 0x0068u, 0x0331u, 0x0074u, 0x0308u, 0x0077u, 0x030Au,
    0x0079u, 0x030Au, 0x0061u, 0x02BEu, 0x0073u, 0x0307u, 0x0041u, 0x0323u, 0x0061u, 0x0323u, 0x0041u, 0x0309u,
    0x0061u, 0x0309u, 0x0041u, 0x0302u, 0x0301u, 0x0061u, 0x0302u, 0x0301u, 0x0041u, 0x0302u, 0x0300u, 0x0061u,
    0x0302u, 0x0300u, 0x0041u, 0x0302u, 0x0309u, 0x0061u, 0x0302u, 0x0309u, 0x0041u, 0x0302u, 0x0303u, 0x0061u,
    0x0302u, 0x0303u, 0x0041u, 0x0323u, 0x0302u, 0x0061u, 0x0323u, 0x0302u, 0x0041u, 0x0306u, 0x0301u, 0x0061u,
    0x0306u, 0x0301u, 0x0041u, 0x0306u, 0x0300u, 0x0061u, 0x0306u, 0x0300u, 0x0041u, 0x0306u, 0x0309u, 0x0061u,
    0x0306u, 0x0309u, 0x0041u, 0x0306u, 0x0303u, 0x0061u, 0x0306u, 0x0303u, 0x0041u, 0x0323u, 0x0306u, 0x0061u,
    0x0323u, 0x0306u, 0x0045u, 0x0323u, 0x0065u, 0x0323u, 0x0045u, 0x0309u, 0x0065u, 0x0309u, 0x0045u, 0x0303u,
    0x0065u, 0x0303u, 0x0045u, 0x0302u, 0x0301u, 0x0065u, 0x0302u, 0x0301u, 0x0045u, 0x0302u, 0x0300u, 0x0065u,
    0x0302u, 0x0300u, 0x0045u, 0x0302u, 0x0309u, 0x0065u, 0x0302u, 0x0309u, 0x0045u, 0x0302u, 0x0303u, 0x0065u,
    0x0302u, 0x0303u, 0x0045u, 0x0323u, 0x0302u, 0x0065u, 0x0323u, 0x0302u, 0x0049u, 0x0309u, 0x0069u, 0x0309u,
    0x0049u, 0x0323u, 0x0069u, 0x0323u, 0x004Fu, 0x0323u, 0x006Fu, 0x0323u, 0x004Fu, 0x0309u, 0x006Fu, 0x0309u,
    0x004Fu, 0x0302u, 0x0301u, 0x006Fu, 0x0302u, 0x0301u, 0x004Fu, 0x0302u, 0x0300u, 0x006Fu, 0x0302u, 0x0300u,
    0x004Fu, 0x0302u, 0x0309u, 0x006Fu, 0x0302u, 0x0309u, 0x004Fu, 0x0302u, 0x0303u, 0x006Fu, 0x0302u, 0x0303u,
    0x004Fu, 0x0323u, 0x0302u, 0x006Fu, 0x0323u, 0x0302u, 0x004Fu, 0x031Bu, 0x0301u, 0x006Fu, 0x031Bu, 0x0301u,
    0x004Fu, 0x031Bu, 0x0300u, 0x006Fu, 0x031Bu, 0x0300u, 0x004Fu, 0x031Bu, 0x0309u, 0x006Fu, 0x031Bu, 0x0309u,
    0x004Fu, 0x031Bu, 0x0303u, 0x006Fu, 0x031Bu, 0x0303u, 0x004Fu, 0x031Bu, 0x0323u, 0x006Fu, 0x031Bu, 0x0323u,
    0x0055u, 0x0323u, 0x0075u, 0x0323u, 0x0055u, 0x0309u, 0x0075u, 0x0309u, 0x0055u, 0x031Bu, 0x0301u, 0x0075u,
    0x031Bu, 0x0301u, 0x0055u, 0x031Bu, 0x0300u, 0x0075u, 0x031Bu, 0x0300u, 0x0055u, 0x031Bu, 0x0309u, 0x0075u,
    0x031Bu, 0x0309u, 0x0055u, 0x031Bu, 0x0303u, 0x0075u, 0x031Bu, 0x0303u, 0x0055u, 0x031Bu, 0x0323u, 0x0075u,
    0x031Bu, 0x0323u, 0x0059u, 0x0300u, 0x0079u, 0x0300u, 0x0059u, 0x0323u, 0x0079u, 0x0323u, 0x0059u, 0x0309u,
    0x0079u, 0x0309u, 0x0059u, 0x0303u, 0x0079u, 0x0303u, 0x03B1u, 0x0313u, 0x03B1u, 0x0314u, 0x03B1u, 0x0313u,
    0x0300u, 0x03B1u, 0x0314u, 0x0300u, 0x03B1u, 0x0313u, 0x0301u, 0x03B1u, 0x0314u, 0x0301u, 0x03B1u, 0x0313u,
    0x0342u, 0x03B1u, 0x0314u, 0x0342u, 0x0391u, 0x0313u, 0x0391u, 0x0314u, 0x0391u, 0x0313u, 0x0300u, 0x0391u,
    0x0314u, 0x0300u, 0x0391u, 0x0313u, 0x0301u, 0x0391u, 0x0314u, 0x0301u, 0x0391u, 0x0313u, 0x0342u, 0x0391u,
    0x0314u, 0x0342u, 0x03B5u, 0x0313u, 0x03B5u, 0x0314u, 0x03B5u, 0x0313u, 0x0300u, 0x03B5u, 0x0314u, 0x0300u,
    0x03B5u, 0x0313u, 0x0301u, 0x03B5u, 0x0314u, 0x0301u, 0x0395u, 0x0313u, 0x0395u, 0x0314u, 0x0395u, 0x0313u,
    0x0300u, 0x0395u, 0x0314u, 0x0300u, 0x0395u, 0x0313u, 0x0301u, 0x0395u, 0x0314u, 0x0301u, 0x03B7u, 0x0313u,
    0x03B7u, 0x0314u, 0x03B7u, 0x0313u, 0x0300u, 0x03B7u, 0x0314u, 0x0300u, 0x03B7u, 0x0313u, 0x0301u, 0x03B7u,
    0x0314u, 0x0301u, 0x03B7u, 0x0313u, 0x0342u, 0x03B7u, 0x0314u, 0x0342u, 0x0397u, 0x0313u, 0x0397u, 0x0314u,
    0x0397u, 0x0313u, 0x0300u, 0x0397u, 0x0314u, 0x0300u, 0x0397u, 0x0313u, 0x0301u, 0x0397u, 0x0314u, 0x0301u,
    0x0397u, 0x0313u, 0x0342u, 0x0397u, 0x0314u, 0x0342u, 0x03B9u, 0x0313u, 0x03B9u, 0x0314u, 0x03B9u, 0x0313u,
    0x0300u, 0x03B9u, 0x0314u, 0x0300u, 0x03B9u, 0x0313u, 0x0301u, 0x03B9u, 0x0314u, 0x0301u, 0x03B9u, 0x0313u,
    0x0342u, 0x03B9u, 0x0314u, 0x0342u, 0x0399u, 0x0313u, 0x0399u, 0x0314u, 0x0399u, 0x0313u, 0x0300u, 0x0399u,
    0x0314u, 0x0300u, 0x0399u, 0x0313u, 0x0301u, 0x0399u, 0x0314u, 0x0301u, 0x0399u, 0x0313u, 0x0342u, 0x0399u,
    0x0314u, 0x0342u, 0x03BFu, 0x0313u, 0x03BFu, 0x0314u, 0x03BFu, 0x0313u, 0x0300u, 0x03BFu, 0x0314u, 0x0300u,
    0x03BFu, 0x0313u, 0x0301u, 0x03BFu, 0x0314u, 0x0301u, 0x039Fu, 0x0313u, 0x039Fu, 0x0314u, 0x039Fu, 0x0313u,
    0x0300u, 0x039Fu, 0x0314u, 0x0300u, 0x039Fu, 0x0313u, 0x0301u, 0x039Fu, 0x0314u, 0x0301u, 0x03C5u, 0x0313u,
    0x03C5u, 0x0314u, 0x03C5u, 0x0313u, 0x0300u, 0x03C5u, 0x0314u, 0x0300u, 0x03C5u, 0x0313u, 0x0301u, 0x03C5u,
    0x0314u, 0x0301u, 0x03C5u, 0x0313u, 0x0342u, 0x03C5u, 0x0314u, 0x0342u, 0x03A5u, 0x0314u, 0x03A5u, 0x0314u,
    0x0300u, 0x03A5u, 0x0314u, 0x0301u, 0x03A5u, 0x0314u, 0x0342u, 0x03C9u, 0x0313u, 0x03C9u, 0x0314u, 0x03C9u,
    0x0313u, 0x0300u, 0x03C9u, 0x0314u, 0x0300u, 0x03C9u, 0x0313u, 0x0301u, 0x03C9u, 0x0314u, 0x0301u, 0x03C9u,
    0x0313u, 0x0342u, 0x03C9u, 0x0314u, 0x0342u, 0x03A9u, 0x0313u, 0x03A9u, 0x0314u, 0x03A9u, 0x0313u, 0x0300u,
    0x03A9u, 0x0314u, 0x0300u, 0x03A9u, 0x0313u, 0x0301u, 0x03A9u, 0x0314u, 0x0301u, 0x03A9u, 0x0313u, 0x0342u,
    0x03A9u, 0x0314u, 0x0342u, 0x03B1u, 0x0300u, 0x03B1u, 0x0301u, 0x03B5u, 0x0300u, 0x03B5u, 0x0301u, 0x03B7u,
    0x0300u, 0x03B7u, 0x0301u, 0x03B9u, 0x0300u, 0x03B9u, 0x0301u, 0x03BFu, 0x0300u, 0x03BFu, 0x0301u, 0x03C5u,
    0x0300u, 0x03C5u, 0x0301u, 0x03C9u, 0x0300u, 0x03C9u, 0x0301u, 0x03B1u, 0x0313u, 0x0345u, 0x03B1u, 0x0314u,
    0x0345u, 0x03B1u, 0x0313u, 0x0300u, 0x0345u, 0x03B1u, 0x0314u, 0x0300u, 0x0345u, 0x03B1u, 0x0313u, 0x0301u,
    0x0345u, 0x03B1u, 0x0314u, 0x0301u, 0x0345u, 0x03B1u, 0x0313u, 0x0342u, 0x0345u, 0x03B1u, 0x0314u, 0x0342u,
    0x0345u, 0x0391u, 0x0313u, 0x0345u, 0x0391u, 0x0314u, 0x0345u, 0x0391u, 0x0313u, 0x0300u, 0x0345u, 0x0391u,
    0x0314u, 0x0300u, 0x0345u, 0x0391u, 0x0313u, 0x0301u, 0x0345u, 0x0391u, 0x0314u, 0x0301u, 0x0345u, 0x0391u,
    0x0313u, 0x0342u, 0x0345u, 0x0391u, 0x0314u, 0x0342u, 0x0345u, 0x03B7u, 0x0313u, 0x0345u, 0x03B7u, 0x0314u,
    0x0345u, 0x03B7u, 0x0313u, 0x0300u, 0x0345u, 0x03B7u, 0x0314u, 0x0300u, 0x0345u, 0x03B7u, 0x0313u, 0x0301u,
    0x0345u, 0x03B7u, 0x0314u, 0x0301u, 0x0345u, 0x03B7u, 0x0313u, 0x0342u, 0x0345u, 0x03B7u, 0x0314u, 0x0342u,
    0x0345u, 0x0397u, 0x0313u, 0x0345u, 0x0397u, 0x0314u, 0x0345u, 0x0397u, 0x0313u, 0x0300u, 0x0345u, 0x0397u,
    0x0314u, 0x0300u, 0x0345u, 0x0397u, 0x0313u, 0x0301u, 0x0345u, 0x0397u, 0x0314u, 0x0301u, 0x0345u, 0x0397u,
    0x0313u, 0x0342u, 0x0345u, 0x0397u, 0x0314u, 0x0342u, 0x0345u, 0x03C9u, 0x0313u, 0x0345u, 0x03C9u, 0x0314u,
    0x0345u, 0x03C9u, 0x0313u, 0x0300u, 0x0345u, 0x03C9u, 0x0314u, 0x0300u, 0x0345u, 0x03C9u, 0x0313u, 0x0301u,
    0x0345u, 0x03C9u, 0x0314u, 0x0301u, 0x0345u, 0x03C9u, 0x0313u, 0x0342u, 0x0345u, 0x03C9u, 0x0314u, 0x0342u,
    0x0345u, 0x03A9u, 0x0313u, 0x0345u, 0x03A9u, 0x0314u, 0x0345u, 0x03A9u, 0x0313u, 0x0300u, 0x0345u, 0x03A9u,
    0x0314u, 0x0300u, 0x0345u, 0x03A9u, 0x0313u, 0x0301u, 0x0345u, 0x03A9u, 0x0314u, 0x0301u, 0x0345u, 0x03A9u,
    0x0313u, 0x0342u, 0x0345u, 0x03A9u, 0x0314u, 0x0342u, 0x0345u, 0x03B1u, 0x0306u, 0x03B1u, 0x0304u, 0x03B1u,
    0x0300u, 0x0345u, 0x03B1u, 0x0345u, 0x03B1u, 0x0301u, 0x0345u, 0x03B1u, 0x0342u, 0x03B1u, 0x0342u, 0x0345u,
    0x0391u, 0x0306u, 0x0391u, 0x0304u, 0x0391u, 0x0300u, 0x0391u, 0x0301u, 0x0391u, 0x0345u, 0x0020u, 0x0313u,
    0x03B9u, 0x0020u, 0x0313u, 0x0020u, 0x0342u, 0x0020u, 0x0308u, 0x0342u, 0x03B7u, 0x0300u, 0x0345u, 0x03B7u,
    0x0345u, 0x03B7u, 0x0301u, 0x0345u, 0x03B7u, 0x0342u, 0x03B7u, 0x0342u, 0x0345u, 0x0395u, 0x0300u, 0x0395u,
    0x0301u, 0x0397u, 0x0300u, 0x0397u, 0x0301u, 0x0397u, 0x0345u, 0x0020u, 0x0313u, 0x0300u, 0x0020u, 0x0313u,
    0x0301u, 0x0020u, 0x0313u, 0x0342u, 0x03B9u, 0x0306u, 0x03B9u, 0x0304u, 0x03B9u, 0x0308u, 0x0300u, 0x03B9u,
    0x0308u, 0x0301u, 0x03B9u, 0x0342u, 0x03B9u, 0x0308u, 0x0342u, 0x0399u, 0x0306u, 0x0399u, 0x0304u, 0x0399u,
    0x0300u, 0x0399u, 0x0301u, 0x0020u, 0x0314u, 0x0300u, 0x0020u, 0x0314u, 0x0301u, 0x0020u, 0x0314u, 0x0342u,
    0x03C5u, 0x0306u, 0x03C5u, 0x0304u, 0x03C5u, 0x0308u, 0x0300u, 0x03C5u, 0x0308u, 0x0301u, 0x03C1u, 0x0313u,
    0x03C1u, 0x0314u, 0x03C5u, 0x0342u, 0x03C5u, 0x0308u, 0x0342u, 0x03A5u, 0x0306u, 0x03A5u, 0x0304u, 0x03A5u,
    0x0300u, 0x03A5u, 0x0301u, 0x03A1u, 0x0314u, 0x0020u, 0x0308u, 0x0300u, 0x0020u, 0x0308u, 0x0301u, 0x0060u,
    0x03C9u, 0x0300u, 0x0345u, 0x03C9u, 0x0345u, 0x03C9u, 0x0301u, 0x0345u, 0x03C9u, 0x0342u, 0x03C9u, 0x0342u,
    0x0345u, 0x039Fu, 0x0300u, 0x039Fu, 0x0301u, 0x03A9u, 0x0300u, 0x03A9u, 0x0301u, 0x03A9u, 0x0345u, 0x0020u,
    0x0301u, 0x0020u, 0x0314u, 0x0020u, 0x0020u, 0x0020u, 0x0020u, 0x0020u, 0x0020u, 0x0020u, 0x0020u, 0x0020u,
    0x0020u, 0x0020u, 0x2010u, 0x0020u, 0x0333u, 0x002Eu, 0x002Eu, 0x002Eu, 0x002Eu, 0x002Eu, 0x002Eu, 0x0020u,
    0x2032u, 0x2032u, 0x2032u, 0x2032u, 0x2032u, 0x2035u, 0x2035u, 0x2035u, 0x2035u, 0x2035u, 0x0021u, 0x0021u,
    0x0020u, 0x0305u, 0x003Fu, 0x003Fu, 0x003Fu, 0x0021u, 0x0021u, 0x003Fu, 0x2032u, 0x2032u, 0x2032u, 0x2032u,
    0x0020u, 0x0030u, 0x0069u, 0x0034u, 0x0035u, 0x0036u, 0x0037u, 0x0038u, 0x0039u, 0x002Bu, 0x2212u, 0x003Du,
    0x0028u, 0x0029u, 0x006Eu, 0x0030u, 0x0031u, 0x0032u, 0x0033u, 0x0034u, 0x0035u, 0x0036u, 0x0037u, 0x0038u,
    0x0039u, 0x002Bu, 0x2212u, 0x003Du, 0x0028u, 0x0029u, 0x0061u, 0x0065u, 0x006Fu, 0x0078u, 0x0259u, 0x0068u,
    0x006Bu, 0x006Cu, 0x006Du, 0x006Eu, 0x0070u, 0x0073u, 0x0074u, 0x0052u, 0x0073u, 0x0061u, 0x002Fu, 0x0063u,
    0x0061u, 0x002Fu, 0x0073u, 0x0043u, 0x00B0u, 0x0043u, 0x0063u, 0x002Fu, 0x006Fu, 0x0063u, 0x002Fu, 0x0075u,
    0x0190u, 0x00B0u, 0x0046u, 0x0067u, 0x0048u, 0x0048u, 0x0048u, 0x0068u, 0x0127u, 0x0049u, 0x0049u, 0x004Cu,
    0x006Cu, 0x004Eu, 0x004Eu, 0x006Fu, 0x0050u, 0x0051u, 0x0052u, 0x0052u, 0x0052u, 0x0053u, 0x004Du, 0x0054u,
    0x0045u, 0x004Cu, 0x0054u, 0x004Du, 0x005Au, 0x03A9u, 0x005Au, 0x004Bu, 0x0041u, 0x030Au, 0x0042u, 0x0043u,
    0x0065u, 0x0045u, 0x0046u, 0x004Du, 0x006Fu, 0x05D0u, 0x05D1u, 0x05D2u, 0x05D3u, 0x0069u, 0x0046u, 0x0041u,
    0x0058u, 0x03C0u, 0x03B3u, 0x0393u, 0x03A0u, 0x2211u, 0x0044u, 0x0064u, 0x0065u, 0x0069u, 0x006Au, 0x0031u,
    0x2044u, 0x0037u, 0x0031u, 0x2044u, 0x0039u, 0x0031u, 0x2044u, 0x0031u, 0x0030u, 0x0031u, 0x2044u, 0x0033u,
    0x0032u, 0x2044u, 0x0033u, 0x0031u, 0x2044u, 0x0035u, 0x0032u, 0x2044u, 0x0035u, 0x0033u, 0x2044u, 0x0035u,
    0x0034u, 0x2044u, 0x0035u, 0x0031u, 0x2044u, 0x0036u, 0x0035u, 0x2044u, 0x0036u, 0x0031u, 0x2044u, 0x0038u,
    0x0033u, 0x2044u, 0x0038u, 0x0035u, 0x2044u, 0x0038u, 0x0037u, 0x2044u, 0x0038u, 0x0031u, 0x2044u, 0x0049u,
    0x0049u, 0x0049u, 0x0049u, 0x0049u, 0x0049u, 0x0049u, 0x0056u, 0x0056u, 0x0056u, 0x0049u, 0x0056u, 0x0049u,
    0x0049u, 0x0056u, 0x0049u, 0x0049u, 0x0049u, 0x0049u, 0x0058u, 0x0058u, 0x0058u, 0x0049u, 0x0058u, 0x0049u,
    0x0049u, 0x004Cu, 0x0043u, 0x0044u, 0x004Du, 0x0069u, 0x0069u, 0x0069u, 0x0069u, 0x0069u, 0x0069u, 0x0069u,
    0x0076u, 0x0076u, 0x0076u, 0x0069u, 0x0076u, 0x0069u, 0x0069u, 0x0076u, 0x0069u, 0x0069u, 0x0069u, 0x0069u,
    0x0078u, 0x0078u, 0x0078u, 0x0069u, 0x0078u, 0x0069u, 0x0069u, 0x006Cu, 0x0063u, 0x0064u, 0x006Du, 0x0030u,
    0x2044u, 0x0033u, 0x2190u, 0x0338u, 0x2192u, 0x0338u, 0x2194u, 0x0338u, 0x21D0u, 0x0338u, 0x21D4u, 0x0338u,
    0x21D2u, 0x0338u, 0x2203u, 0x0338u, 0x2208u, 0x0338u, 0x220Bu, 0x0338u, 0x2223u, 0x0338u, 0x2225u, 0x0338u,
    0x222Bu, 0x222Bu, 0x222Bu, 0x222Bu, 0x222Bu, 0x222Eu, 0x222Eu, 0x222Eu, 0x222Eu, 0x222Eu, 0x223Cu, 0x0338u,
    0x2243u, 0x0338u, 0x2245u, 0x0338u, 0x2248u, 0x0338u, 0x003Du, 0x0338u, 0x2261u, 0x0338u, 0x224Du, 0x0338u,
    0x003Cu, 0x0338u, 0x003Eu, 0x0338u, 0x2264u, 0x0338u, 0x2265u, 0x0338u, 0x2272u, 0x0338u, 0x2273u, 0x0338u,
    0x2276u, 0x0338u, 0x2277u, 0x0338u, 0x227Au, 0x0338u, 0x227Bu, 0x0338u, 0x2282u, 0x0338u, 0x2283u, 0x0338u,
    0x2286u, 0x0338u, 0x2287u, 0x0338u, 0x22A2u, 0x0338u, 0x22A8u, 0x0338u, 0x22A9u, 0x0338u, 0x22ABu, 0x0338u,
    0x227Cu, 0x0338u, 0x227Du, 0x0338u, 0x2291u, 0x0338u, 0x2292u, 0x0338u, 0x22B2u, 0x0338u, 0x22B3u, 0x0338u,
    0x22B4u, 0x0338u, 0x22B5u, 0x0338u, 0x3008u, 0x3009u, 0x0031u, 0x0032u, 0x0033u, 0x0034u, 0x0035u, 0x0036u,
    0x0037u, 0x0038u, 0x0039u, 0x0031u, 0x0030u, 0x0031u, 0x0031u, 0x0031u, 0x0032u, 0x0031u, 0x0033u, 0x0031u,
    0x0034u, 0x0031u, 0x0035u, 0x0031u, 0x0036u, 0x0031u, 0x0037u, 0x0031u, 0x0038u, 0x0031u, 0x0039u, 0x0032u,
    0x0030u, 0x0028u, 0x0031u, 0x0029u, 0x0028u, 0x0032u, 0x0029u, 0x0028u, 0x0033u, 0x0029u, 0x0028u, 0x0034u,
    0x0029u, 0x0028u, 0x0035u, 0x0029u, 0x0028u, 0x0036u, 0x0029u, 0x0028u, 0x0037u, 0x0029u, 0x0028u, 0x0038u,
    0x0029u, 0x0028u, 0x0039u, 0x0029u, 0x0028u, 0x0031u, 0x0030u, 0x0029u, 0x0028u, 0x0031u, 0x0031u, 0x0029u,
    0x0028u, 0x0031u, 0x0032u, 0x0029u, 0x0028u, 0x0031u, 0x0033u, 0x0029u, 0x0028u, 0x0031u, 0x0034u, 0x0029u,
    0x0028u, 0x0031u, 0x0035u, 0x0029u, 0x0028u, 0x0031u, 0x0036u, 0x0029u, 0x0028u, 0x0031u, 0x0037u, 0x0029u,
    0x0028u, 0x0031u, 0x0038u, 0x0029u, 0x0028u, 0x0031u, 0x0039u, 0x0029u, 0x0028u, 0x0032u, 0x0030u, 0x0029u,
    0x0031u, 0x002Eu, 0x0032u, 0x002Eu, 0x0033u, 0x002Eu, 0x0034u, 0x002Eu, 0x0035u, 0x002Eu, 0x0036u, 0x002Eu,
    0x0037u, 0x002Eu, 0x0038u, 0x002Eu, 0x0039u, 0x002Eu, 0x0031u, 0x0030u, 0x002Eu, 0x0031u, 0x0031u, 0x002Eu,
    0x0031u, 0x0032u, 0x002Eu, 0x0031u, 0x0033u, 0x002Eu, 0x0031u, 0x0034u, 0x002Eu, 0x0031u, 0x0035u, 0x002Eu,
    0x0031u, 0x0036u, 0x002Eu, 0x0031u, 0x0037u, 0x002Eu, 0x0031u, 0x0038u, 0x002Eu, 0x0031u, 0x0039u, 0x002Eu,
    0x0032u, 0x0030u, 0x002Eu, 0x0028u, 0x0061u, 0x0029u, 0x0028u, 0x0062u, 0x0029u, 0x0028u, 0x0063u, 0x0029u,
    0x0028u, 0x0064u, 0x0029u, 0x0028u, 0x0065u, 0x0029u, 0x0028u, 0x0066u, 0x0029u, 0x0028u, 0x0067u, 0x0029u,
    0x0028u, 0x0068u, 0x0029u, 0x0028u, 0x0069u, 0x0029u, 0x0028u, 0x006Au, 0x0029u, 0x0028u, 0x006Bu, 0x0029u,
    0x0028u, 0x006Cu, 0x0029u, 0x0028u, 0x006Du, 0x0029u, 0x0028u, 0x006Eu, 0x0029u, 0x0028u, 0x006Fu, 0x0029u,
    0x0028u, 0x0070u, 0x0029u, 0x0028u, 0x0071u, 0x0029u, 0x0028u, 0x0072u, 0x0029u, 0x0028u, 0x0073u, 0x0029u,
    0x0028u, 0x0074u, 0x0029u, 0x0028u, 0x0075u, 0x0029u, 0x0028u, 0x0076u, 0x0029u, 0x0028u, 0x0077u, 0x0029u,
    0x0028u, 0x0078u, 0x0029u, 0x0028u, 0x0079u, 0x0029u, 0x0028u, 0x007Au, 0x0029u, 0x0041u, 0x0042u, 0x0043u,
    0x0044u, 0x0045u, 0x0046u, 0x0047u, 0x0048u, 0x0049u, 0x004Au, 0x004Bu, 0x004Cu, 0x004Du, 0x004Eu, 0x004Fu,
    0x0050u, 0x0051u, 0x0052u, 0x0053u, 0x0054u, 0x0055u, 0x0056u, 0x0057u, 0x0058u, 0x0059u, 0x005Au, 0x0061u,
    0x0062u, 0x0063u, 0x0064u, 0x0065u, 0x0066u, 0x0067u, 0x0068u, 0x0069u, 0x006Au, 0x006Bu, 0x006Cu, 0x006Du,
    0x006Eu, 0x006Fu, 0x0070u, 0x0071u, 0x0072u, 0x0073u, 0x0074u, 0x0075u, 0x0076u, 0x0077u, 0x0078u, 0x0079u,
    0x007Au, 0x0030u, 0x222Bu, 0x222Bu, 0x222Bu, 0x222Bu, 0x003Au, 0x003Au, 0x003Du, 0x003Du, 0x003Du, 0x003Du,
    0x003Du, 0x003Du, 0x2ADDu, 0x0338u, 0x006Au, 0x0056u, 0x2D61u, 0x6BCDu, 0x9F9Fu, 0x4E00u, 0x4E28u, 0x4E36u,
    0x4E3Fu, 0x4E59u, 0x4E85u, 0x4E8Cu, 0x4EA0u, 0x4EBAu, 0x513Fu, 0x5165u, 0x516Bu, 0x5182u, 0x5196u, 0x51ABu,
    0x51E0u, 0x51F5u, 0x5200u, 0x529Bu, 0x52F9u, 0x5315u, 0x531Au, 0x5338u, 0x5341u, 0x535Cu, 0x5369u, 0x5382u,
    0x53B6u, 0x53C8u, 0x53E3u, 0x56D7u, 0x571Fu, 0x58EBu, 0x5902u, 0x590Au, 0x5915u, 0x5927u, 0x5973u, 0x5B50u,
    0x5B80u, 0x5BF8u, 0x5C0Fu, 0x5C22u, 0x5C38u, 0x5C6Eu, 0x5C71u, 0x5DDBu, 0x5DE5u, 0x5DF1u, 0x5DFEu, 0x5E72u,
    0x5E7Au, 0x5E7Fu, 0x5EF4u, 0x5EFEu, 0x5F0Bu, 0x5F13u, 0x5F50u, 0x5F61u, 0x5F73u, 0x5FC3u, 0x6208u, 0x6236u,
    0x624Bu, 0x652Fu, 0x6534u, 0x6587u, 0x6597u, 0x65A4u, 0x65B9u, 0x65E0u, 0x65E5u, 0x66F0u, 0x6708u, 0x6728u,
    0x6B20u, 0x6B62u, 0x6B79u, 0x6BB3u, 0x6BCBu, 0x6BD4u, 0x6BDBu, 0x6C0Fu, 0x6C14u, 0x6C34u, 0x706Bu, 0x722Au,
    0x7236u, 0x723Bu, 0x723Fu, 0x7247u, 0x7259u, 0x725Bu, 0x72ACu, 0x7384u, 0x7389u, 0x74DCu, 0x74E6u, 0x7518u,
    0x751Fu, 0x7528u, 0x7530u, 0x758Bu, 0x7592u, 0x7676u, 0x767Du, 0x76AEu, 0x76BFu, 0x76EEu, 0x77DBu, 0x77E2u,
    0x77F3u, 0x793Au, 0x79B8u, 0x79BEu, 0x7A74u, 0x7ACBu, 0x7AF9u, 0x7C73u, 0x7CF8u, 0x7F36u, 0x7F51u, 0x7F8Au,
    0x7FBDu, 0x8001u, 0x800Cu, 0x8012u, 0x8033u, 0x807Fu, 0x8089u, 0x81E3u, 0x81EAu, 0x81F3u, 0x81FCu, 0x820Cu,
    0x821Bu, 0x821Fu, 0x826Eu, 0x8272u, 0x8278u, 0x864Du, 0x866Bu, 0x8840u, 0x884Cu, 0x8863u, 0x897Eu, 0x898Bu,
    0x89D2u, 0x8A00u, 0x8C37u, 0x8C46u, 0x8C55u, 0x8C78u, 0x8C9Du, 0x8D64u, 0x8D70u, 0x8DB3u, 0x8EABu, 0x8ECAu,
    0x8F9Bu, 0x8FB0u, 0x8FB5u, 0x9091u, 0x9149u, 0x91C6u, 0x91CCu, 0x91D1u, 0x9577u, 0x9580u, 0x961Cu, 0x96B6u,
    0x96B9u, 0x96E8u, 0x9751u, 0x975Eu, 0x9762u, 0x9769u, 0x97CBu, 0x97EDu, 0x97F3u, 0x9801u, 0x98A8u, 0x98DBu,
    0x98DFu, 0x9996u, 0x9999u, 0x99ACu, 0x9AA8u, 0x9AD8u, 0x9ADFu, 0x9B25u, 0x9B2Fu, 0x9B32u, 0x9B3Cu, 0x9B5Au,
    0x9CE5u, 0x9E75u, 0x9E7Fu, 0x9EA5u, 0x9EBBu, 0x9EC3u, 0x9ECDu, 0x9ED1u, 0x9EF9u, 0x9EFDu, 0x9F0Eu, 0x9F13u,
    0x9F20u, 0x9F3Bu, 0x9F4Au, 0x9F52u, 0x9F8Du, 0x9F9Cu, 0x9FA0u, 0x0020u, 0x3012u, 0x5341u, 0x5344u, 0x5345u,
    0x304Bu, 0x3099u, 0x304Du, 0x3099u, 0x304Fu, 0x3099u, 0x3051u, 0x3099u, 0x3053u, 0x3099u, 0x3055u, 0x3099u,
    0x3057u, 0x3099u, 0x3059u, 0x3099u, 0x305Bu, 0x3099u, 0x305Du, 0x3099u, 0x305Fu, 0x3099u, 0x3061u, 0x3099u,
    0x3064u, 0x3099u, 0x3066u, 0x3099u, 0x3068u, 0x3099u, 0x306Fu, 0x3099u, 0x306Fu, 0x309Au, 0x3072u, 0x3099u,
    0x3072u, 0x309Au, 0x3075u, 0x3099u, 0x3075u, 0x309Au, 0x3078u, 0x3099u, 0x3078u, 0x309Au, 0x307Bu, 0x3099u,
    0x307Bu, 0x309Au, 0x3046u, 0x3099u, 0x0020u, 0x3099u, 0x0020u, 0x309Au, 0x309Du, 0x3099u, 0x3088u, 0x308Au,
    0x30ABu, 0x3099u, 0x30ADu, 0x3099u, 0x30AFu, 0x3099u, 0x30B1u, 0x3099u, 0x30B3u, 0x3099u, 0x30B5u, 0x3099u,
    0x30B7u, 0x3099u, 0x30B9u, 0x3099u, 0x30BBu, 0x3099u, 0x30BDu, 0x3099u, 0x30BFu, 0x3099u, 0x30C1u, 0x3099u,
    0x30C4u, 0x3099u, 0x30C6u, 0x3099u, 0x30C8u, 0x3099u, 0x30CFu, 0x3099u, 0x30CFu, 0x309Au, 0x30D2u, 0x3099u,
    0x30D2u, 0x309Au, 0x30D5u, 0x3099u, 0x30D5u, 0x309Au, 0x30D8u, 0x3099u, 0x30D8u, 0x309Au, 0x30DBu, 0x3099u,
    0x30DBu, 0x309Au, 0x30A6u, 0x3099u, 0x30EFu, 0x3099u, 0x30F0u, 0x3099u, 0x30F1u, 0x3099u, 0x30F2u, 0x3099u,
    0x30FDu, 0x3099u, 0x30B3u, 0x30C8u, 0x1100u, 0x1101u, 0x11AAu, 0x1102u, 0x11ACu, 0x11ADu, 0x1103u, 0x1104u,
    0x1105u, 0x11B0u, 0x11B1u, 0x11B2u, 0x11B3u, 0x11B4u, 0x11B5u, 0x111Au, 0x1106u, 0x1107u, 0x1108u, 0x1121u,
    0x1109u, 0x110Au, 0x110Bu, 0x110Cu, 0x110Du, 0x110Eu, 0x110Fu, 0x1110u, 0x1111u, 0x1112u, 0x1161u, 0x1162u,
    0x1163u, 0x1164u, 0x1165u, 0x1166u, 0x1167u, 0x1168u, 0x1169u, 0x116Au, 0x116Bu, 0x116Cu, 0x116Du, 0x116Eu,
    0x116Fu, 0x1170u, 0x1171u, 0x1172u, 0x1173u, 0x1174u, 0x1175u, 0x1160u, 0x1114u, 0x1115u, 0x11C7u, 0x11C8u,
    0x11CCu, 0x11CEu, 0x11D3u, 0x11D7u, 0x11D9u, 0x111Cu, 0x11DDu, 0x11DFu, 0x111Du, 0x111Eu, 0x1120u, 0x1122u,
    0x1123u, 0x1127u, 0x1129u, 0x112Bu, 0x112Cu, 0x112Du, 0x112Eu, 0x112Fu, 0x1132u, 0x1136u, 0x1140u, 0x1147u,
    0x114Cu, 0x11F1u, 0x11F2u, 0x1157u, 0x1158u, 0x1159u, 0x1184u, 0x1185u, 0x1188u, 0x1191u, 0x1192u, 0x1194u,
    0x119Eu, 0x11A1u, 0x4E00u, 0x4E8Cu, 0x4E09u, 0x56DBu, 0x4E0Au, 0x4E2Du, 0x4E0Bu, 0x7532u, 0x4E59u, 0x4E19u,
    0x4E01u, 0x5929u, 0x5730u, 0x4EBAu, 0x0028u, 0x1100u, 0x0029u, 0x0028u, 0x1102u, 0x0029u, 0x0028u, 0x1103u,
    0x0029u, 0x0028u, 0x1105u, 0x0029u, 0x0028u, 0x1106u, 0x0029u, 0x0028u, 0x1107u, 0x0029u, 0x0028u, 0x1109u,
    0x0029u, 0x0028u, 0x110Bu, 0x0029u, 0x0028u, 0x110Cu, 0x0029u, 0x0028u, 0x110Eu, 0x0029u, 0x0028u, 0x110Fu,
    0x0029u, 0x0028u, 0x1110u, 0x0029u, 0x0028u, 0x1111u, 0x0029u, 0x0028u, 0x1112u, 0x0029u, 0x0028u, 0x1100u,
    0x1161u, 0x0029u, 0x0028u, 0x1102u, 0x1161u, 0x0029u, 0x0028u, 0x1103u, 0x1161u, 0x0029u, 0x0028u, 0x1105u,
    0x1161u, 0x0029u, 0x0028u, 0x1106u, 0x1161u, 0x0029u, 0x0028u, 0x1107u, 0x1161u, 0x0029u, 0x0028u, 0x1109u,
    0x1161u, 0x0029u, 0x0028u, 0x110Bu, 0x1161u, 0x0029u, 0x0028u, 0x110Cu, 0x1161u, 0x0029u, 0x0028u, 0x110Eu,
    0x1161u, 0x0029u, 0x0028u, 0x110Fu, 0x1161u, 0x0029u, 0x0028u, 0x1110u, 0x1161u, 0x0029u, 0x0028u, 0x1111u,
    0x1161u, 0x0029u, 0x0028u, 0x1112u, 0x1161u, 0x0029u, 0x0028u, 0x110Cu, 0x116Eu, 0x0029u, 0x0028u, 0x110Bu,
    0x1169u, 0x110Cu, 0x1165u, 0x11ABu, 0x0029u, 0x0028u, 0x110Bu, 0x1169u, 0x1112u, 0x116Eu, 0x0029u, 0x0028u,
    0x4E00u, 0x0029u, 0x0028u, 0x4E8Cu, 0x0029u, 0x0028u, 0x4E09u, 0x0029u, 0x0028u, 0x56DBu, 0x0029u, 0x0028u,
    0x4E94u, 0x0029u, 0x0028u, 0x516Du, 0x0029u, 0x0028u, 0x4E03u, 0x0029u, 0x0028u, 0x516Bu, 0x0029u, 0x0028u,
    0x4E5Du, 0x0029u, 0x0028u, 0x5341u, 0x0029u, 0x0028u, 0x6708u, 0x0029u, 0x0028u, 0x706Bu, 0x0029u, 0x0028u,
    0x6C34u, 0x0029u, 0x0028u, 0x6728u, 0x0029u, 0x0028u, 0x91D1u, 0x0029u, 0x0028u, 0x571Fu, 0x0029u, 0x0028u,
    0x65E5u, 0x0029u, 0x0028u, 0x682Au, 0x0029u, 0x0028u, 0x6709u, 0x0029u, 0x0028u, 0x793Eu, 0x0029u, 0x0028u,
    0x540Du, 0x0029u, 0x0028u, 0x7279u, 0x0029u, 0x0028u, 0x8CA1u, 0x0029u, 0x0028u, 0x795Du, 0x0029u, 0x0028u,
    0x52B4u, 0x0029u, 0x0028u, 0x4EE3u, 0x0029u, 0x0028u, 0x547Cu, 0x0029u, 0x0028u, 0x5B66u, 0x0029u, 0x0028u,
    0x76E3u, 0x0029u, 0x0028u, 0x4F01u, 0x0029u, 0x0028u, 0x8CC7u, 0x0029u, 0x0028u, 0x5354u, 0x0029u, 0x0028u,
    0x796Du, 0x0029u, 0x0028u, 0x4F11u, 0x0029u, 0x0028u, 0x81EAu, 0x0029u, 0x0028u, 0x81F3u, 0x0029u, 0x554Fu,
    0x5E7Cu, 0x6587u, 0x7B8Fu, 0x0050u, 0x0054u, 0x0045u, 0x0032u, 0x0031u, 0x0032u, 0x0032u, 0x0032u, 0x0033u,
    0x0032u, 0x0034u, 0x0032u, 0x0035u, 0x0032u, 0x0036u, 0x0032u, 0x0037u, 0x0032u, 0x0038u, 0x0032u, 0x0039u,
    0x0033u, 0x0030u, 0x0033u, 0x0031u, 0x0033u, 0x0032u, 0x0033u, 0x0033u, 0x0033u, 0x0034u, 0x0033u, 0x0035u,
    0x1100u, 0x1102u, 0x1103u, 0x1105u, 0x1106u, 0x1107u, 0x1109u, 0x110Bu, 0x110Cu, 0x110Eu, 0x110Fu, 0x1110u,
    0x1111u, 0x1112u, 0x1100u, 0x1161u, 0x1102u, 0x1161u, 0x1103u, 0x1161u, 0x1105u, 0x1161u, 0x1106u, 0x1161u,
    0x1107u, 0x1161u, 0x1109u, 0x1161u, 0x110Bu, 0x1161u, 0x110Cu, 0x1161u, 0x110Eu, 0x1161u, 0x110Fu, 0x1161u,
    0x1110u, 0x1161u, 0x1111u, 0x1161u, 0x1112u, 0x1161u, 0x110Eu, 0x1161u, 0x11B7u, 0x1100u, 0x1169u, 0x110Cu,
    0x116Eu, 0x110Bu, 0x1174u, 0x110Bu, 0x116Eu, 0x4E00u, 0x4E8Cu, 0x4E09u, 0x56DBu, 0x4E94u, 0x516Du, 0x4E03u,
    0x516Bu, 0x4E5Du, 0x5341u, 0x6708u, 0x706Bu, 0x6C34u, 0x6728u, 0x91D1u, 0x571Fu, 0x65E5u, 0x682Au, 0x6709u,
    0x793Eu, 0x540Du, 0x7279u, 0x8CA1u, 0x795Du, 0x52B4u, 0x79D8u, 0x7537u, 0x5973u, 0x9069u, 0x512Au, 0x5370u,
    0x6CE8u, 0x9805u, 0x4F11u, 0x5199u, 0x6B63u, 0x4E0Au, 0x4E2Du, 0x4E0Bu, 0x5DE6u, 0x53F3u, 0x533Bu, 0x5B97u,
    0x5B66u, 0x76E3u, 0x4F01u, 0x8CC7u, 0x5354u, 0x591Cu, 0x0033u, 0x0036u, 0x0033u, 0x0037u, 0x0033u, 0x0038u,
    0x0033u, 0x0039u, 0x0034u, 0x0030u, 0x0034u, 0x0031u, 0x0034u, 0x0032u, 0x0034u, 0x0033u, 0x0034u, 0x0034u,
    0x0034u, 0x0035u, 0x0034u, 0x0036u, 0x0034u, 0x0037u, 0x0034u, 0x0038u, 0x0034u, 0x0039u, 0x0035u, 0x0030u,
    0x0031u, 0x6708u, 0x0032u, 0x6708u, 0x0033u, 0x6708u, 0x0034u, 0x6708u, 0x0035u, 0x6708u, 0x0036u, 0x6708u,
    0x0037u, 0x6708u, 0x0038u, 0x6708u, 0x0039u, 0x6708u, 0x0031u, 0x0030u, 0x6708u, 0x0031u, 0x0031u, 0x6708u,
    0x0031u, 0x0032u, 0x6708u, 0x0048u, 0x0067u, 0x0065u, 0x0072u, 0x0067u, 0x0065u, 0x0056u, 0x004Cu, 0x0054u,
    0x0044u, 0x30A2u, 0x30A4u, 0x30A6u, 0x30A8u, 0x30AAu, 0x30ABu, 0x30ADu, 0x30AFu, 0x30B1u, 0x30B3u, 0x30B5u,
    0x30B7u, 0x30B9u, 0x30BBu, 0x30BDu, 0x30BFu, 0x30C1u, 0x30C4u, 0x30C6u, 0x30C8u, 0x30CAu, 0x30CBu, 0x30CCu,
    0x30CDu, 0x30CEu, 0x30CFu, 0x30D2u, 0x30D5u, 0x30D8u, 0x30DBu, 0x30DEu, 0x30DFu, 0x30E0u, 0x30E1u, 0x30E2u,
    0x30E4u, 0x30E6u, 0x30E8u, 0x30E9u, 0x30EAu, 0x30EBu, 0x30ECu, 0x30EDu, 0x30EFu, 0x30F0u, 0x30F1u, 0x30F2u,
    0x4EE4u, 0x548Cu, 0x30A2u, 0x30CFu, 0x309Au, 0x30FCu, 0x30C8u, 0x30A2u, 0x30EBu, 0x30D5u, 0x30A1u, 0x30A2u,
    0x30F3u, 0x30D8u, 0x309Au, 0x30A2u, 0x30A2u, 0x30FCu, 0x30EBu, 0x30A4u, 0x30CBu, 0x30F3u, 0x30AFu, 0x3099u,
    0x30A4u, 0x30F3u, 0x30C1u, 0x30A6u, 0x30A9u, 0x30F3u, 0x30A8u, 0x30B9u, 0x30AFu, 0x30FCu, 0x30C8u, 0x3099u,
    0x30A8u, 0x30FCu, 0x30ABu, 0x30FCu, 0x30AAu, 0x30F3u, 0x30B9u, 0x30AAu, 0x30FCu, 0x30E0u, 0x30ABu, 0x30A4u,
    0x30EAu, 0x30ABu, 0x30E9u, 0x30C3u, 0x30C8u, 0x30ABu, 0x30EDu, 0x30EAu, 0x30FCu, 0x30ABu, 0x3099u, 0x30EDu,
    0x30F3u, 0x30ABu, 0x3099u, 0x30F3u, 0x30DEu, 0x30ADu, 0x3099u, 0x30ABu, 0x3099u, 0x30ADu, 0x3099u, 0x30CBu,
    0x30FCu, 0x30ADu, 0x30E5u, 0x30EAu, 0x30FCu, 0x30ADu, 0x3099u, 0x30EBu, 0x30BFu, 0x3099u, 0x30FCu, 0x30ADu,
    0x30EDu, 0x30ADu, 0x30EDu, 0x30AFu, 0x3099u, 0x30E9u, 0x30E0u, 0x30ADu, 0x30EDu, 0x30E1u, 0x30FCu, 0x30C8u,
    0x30EBu, 0x30ADu, 0x30EDu, 0x30EFu, 0x30C3u, 0x30C8u, 0x30AFu, 0x3099u, 0x30E9u, 0x30E0u, 0x30AFu, 0x3099u,
    0x30E9u, 0x30E0u, 0x30C8u, 0x30F3u, 0x30AFu, 0x30EBu, 0x30BBu, 0x3099u, 0x30A4u, 0x30EDu, 0x30AFu, 0x30EDu,
    0x30FCu, 0x30CDu, 0x30B1u, 0x30FCu, 0x30B9u, 0x30B3u, 0x30EBu, 0x30CAu, 0x30B3u, 0x30FCu, 0x30DBu, 0x309Au,
    0x30B5u, 0x30A4u, 0x30AFu, 0x30EBu, 0x30B5u, 0x30F3u, 0x30C1u, 0x30FCu, 0x30E0u, 0x30B7u, 0x30EAu, 0x30F3u,
    0x30AFu, 0x3099u, 0x30BBu, 0x30F3u, 0x30C1u, 0x30BBu, 0x30F3u, 0x30C8u, 0x30BFu, 0x3099u, 0x30FCu, 0x30B9u,
    0x30C6u, 0x3099u, 0x30B7u, 0x30C8u, 0x3099u, 0x30EBu, 0x30C8u, 0x30F3u, 0x30CAu, 0x30CEu, 0x30CEu, 0x30C3u,
    0x30C8u, 0x30CFu, 0x30A4u, 0x30C4u, 0x30CFu, 0x309Au, 0x30FCu, 0x30BBu, 0x30F3u, 0x30C8u, 0x30CFu, 0x309Au,
    0x30FCu, 0x30C4u, 0x30CFu, 0x3099u, 0x30FCu, 0x30ECu, 0x30EBu, 0x30D2u, 0x309Au, 0x30A2u, 0x30B9u, 0x30C8u,
    0x30EBu, 0x30D2u, 0x309Au, 0x30AFu, 0x30EBu, 0x30D2u, 0x309Au, 0x30B3u, 0x30D2u, 0x3099u, 0x30EBu, 0x30D5u,
    0x30A1u, 0x30E9u, 0x30C3u, 0x30C8u, 0x3099u, 0x30D5u, 0x30A3u, 0x30FCu, 0x30C8u, 0x30D5u, 0x3099u, 0x30C3u,
    0x30B7u, 0x30A7u, 0x30EBu, 0x30D5u, 0x30E9u, 0x30F3u, 0x30D8u, 0x30AFu, 0x30BFu, 0x30FCu, 0x30EBu, 0x30D8u,
    0x309Au, 0x30BDu, 0x30D8u, 0x309Au, 0x30CBu, 0x30D2u, 0x30D8u, 0x30EBu, 0x30C4u, 0x30D8u, 0x309Au, 0x30F3u,
    0x30B9u, 0x30D8u, 0x309Au, 0x30FCu, 0x30B7u, 0x3099u, 0x30D8u, 0x3099u, 0x30FCu, 0x30BFu, 0x30DBu, 0x309Au,
    0x30A4u, 0x30F3u, 0x30C8u, 0x30DBu, 0x3099u, 0x30EBu, 0x30C8u, 0x30DBu, 0x30F3u, 0x30DBu, 0x309Au, 0x30F3u,
    0x30C8u, 0x3099u, 0x30DBu, 0x30FCu, 0x30EBu, 0x30DBu, 0x30FCu, 0x30F3u, 0x30DEu, 0x30A4u, 0x30AFu, 0x30EDu,
    0x30DEu, 0x30A4u, 0x30EBu, 0x30DEu, 0x30C3u, 0x30CFu, 0x30DEu, 0x30EBu, 0x30AFu, 0x30DEu, 0x30F3u, 0x30B7u,
    0x30E7u, 0x30F3u, 0x30DFu, 0x30AFu, 0x30EDu, 0x30F3u, 0x30DFu, 0x30EAu, 0x30DFu, 0x30EAu, 0x30CFu, 0x3099u,
    0x30FCu, 0x30EBu, 0x30E1u, 0x30ABu, 0x3099u, 0x30E1u, 0x30ABu, 0x3099u, 0x30C8u, 0x30F3u, 0x30E1u, 0x30FCu,
    0x30C8u, 0x30EBu, 0x30E4u, 0x30FCu, 0x30C8u, 0x3099u, 0x30E4u, 0x30FCu, 0x30EBu, 0x30E6u, 0x30A2u, 0x30F3u,
    0x30EAu, 0x30C3u, 0x30C8u, 0x30EBu, 0x30EAu, 0x30E9u, 0x30EBu, 0x30D2u, 0x309Au, 0x30FCu, 0x30EBu, 0x30FCu,
    0x30D5u, 0x3099u, 0x30EBu, 0x30ECu, 0x30E0u, 0x30ECu, 0x30F3u, 0x30C8u, 0x30B1u, 0x3099u, 0x30F3u, 0x30EFu,
    0x30C3u, 0x30C8u, 0x0030u, 0x70B9u, 0x0031u, 0x70B9u, 0x0032u, 0x70B9u, 0x0033u, 0x70B9u, 0x0034u, 0x70B9u,
    0x0035u, 0x70B9u, 0x0036u, 0x70B9u, 0x0037u, 0x70B9u, 0x0038u, 0x70B9u, 0x0039u, 0x70B9u, 0x0031u, 0x0030u,
    0x70B9u, 0x0031u, 0x0031u, 0x70B9u, 0x0031u, 0x0032u, 0x70B9u, 0x0031u, 0x0033u, 0x70B9u, 0x0031u, 0x0034u,
    0x70B9u, 0x0031u, 0x0035u, 0x70B9u, 0x0031u, 0x0036u, 0x70B9u, 0x0031u, 0x0037u, 0x70B9u, 0x0031u, 0x0038u,
    0x70B9u, 0x0031u, 0x0039u, 0x70B9u, 0x0032u, 0x0030u, 0x70B9u, 0x0032u, 0x0031u, 0x70B9u, 0x0032u, 0x0032u,
    0x70B9u, 0x0032u, 0x0033u, 0x70B9u, 0x0032u, 0x0034u, 0x70B9u, 0x0068u, 0x0050u, 0x0061u, 0x0064u, 0x0061u,
    0x0041u, 0x0055u, 0x0062u, 0x0061u, 0x0072u, 0x006Fu, 0x0056u, 0x0070u, 0x0063u, 0x0064u, 0x006Du, 0x0064u,
    0x006Du, 0x0032u, 0x0064u, 0x006Du, 0x0033u, 0x0049u, 0x0055u, 0x5E73u, 0x6210u, 0x662Du, 0x548Cu, 0x5927u,
    0x6B63u, 0x660Eu, 0x6CBBu, 0x682Au, 0x5F0Fu, 0x4F1Au, 0x793Eu, 0x0070u, 0x0041u, 0x006Eu, 0x0041u, 0x03BCu,
    0x0041u, 0x006Du, 0x0041u, 0x006Bu, 0x0041u, 0x004Bu, 0x0042u, 0x004Du, 0x0042u, 0x0047u, 0x0042u, 0x0063u,
    0x0061u, 0x006Cu, 0x006Bu, 0x0063u, 0x0061u, 0x006Cu, 0x0070u, 0x0046u, 0x006Eu, 0x0046u, 0x03BCu, 0x0046u,
    0x03BCu, 0x0067u, 0x006Du, 0x0067u, 0x006Bu, 0x0067u, 0x0048u, 0x007Au, 0x006Bu, 0x0048u, 0x007Au, 0x004Du,
    0x0048u, 0x007Au, 0x0047u, 0x0048u, 0x007Au, 0x0054u, 0x0048u, 0x007Au, 0x03BCu, 0x006Cu, 0x006Du, 0x006Cu,
    0x0064u, 0x006Cu, 0x006Bu, 0x006Cu, 0x0066u, 0x006Du, 0x006Eu, 0x006Du, 0x03BCu, 0x006Du, 0x006Du, 0x006Du,
    0x0063u, 0x006Du, 0x006Bu, 0x006Du, 0x006Du, 0x006Du, 0x0032u, 0x0063u, 0x006Du, 0x0032u, 0x006Du, 0x0032u,
    0x006Bu, 0x006Du, 0x0032u, 0x006Du, 0x006Du, 0x0033u, 0x0063u, 0x006Du, 0x0033u, 0x006Du, 0x0033u, 0x006Bu,
    0x006Du, 0x0033u, 0x006Du, 0x2215u, 0x0073u, 0x006Du, 0x2215u, 0x0073u, 0x0032u, 0x0050u, 0x0061u, 0x006Bu,
    0x0050u, 0x0061u, 0x004Du, 0x0050u, 0x0061u, 0x0047u, 0x0050u, 0x0061u, 0x0072u, 0x0061u, 0x0064u, 0x0072u,
    0x0061u, 0x0064u, 0x2215u, 0x0073u, 0x0072u, 0x0061u, 0x0064u, 0x2215u, 0x0073u, 0x0032u, 0x0070u, 0x0073u,
    0x006Eu, 0x0073u, 0x03BCu, 0x0073u, 0x006Du, 0x0073u, 0x0070u, 0x0056u, 0x006Eu, 0x0056u, 0x03BCu, 0x0056u,
    0x006Du, 0x0056u, 0x006Bu, 0x0056u, 0x004Du, 0x0056u, 0x0070u, 0x0057u, 0x006Eu, 0x0057u, 0x03BCu, 0x0057u,
    0x006Du, 0x0057u, 0x006Bu, 0x0057u, 0x004Du, 0x0057u, 0x006Bu, 0x03A9u, 0x004Du, 0x03A9u, 0x0061u, 0x002Eu,
    0x006Du, 0x002Eu, 0x0042u, 0x0071u, 0x0063u, 0x0063u, 0x0063u, 0x0064u, 0x0043u, 0x2215u, 0x006Bu, 0x0067u,
    0x0043u, 0x006Fu, 0x002Eu, 0x0064u, 0x0042u, 0x0047u, 0x0079u, 0x0068u, 0x0061u, 0x0048u, 0x0050u, 0x0069u,
    0x006Eu, 0x004Bu, 0x004Bu, 0x004Bu, 0x004Du, 0x006Bu, 0x0074u, 0x006Cu, 0x006Du, 0x006Cu, 0x006Eu, 0x006Cu,
    0x006Fu, 0x0067u, 0x006Cu, 0x0078u, 0x006Du, 0x0062u, 0x006Du, 0x0069u, 0x006Cu, 0x006Du, 0x006Fu, 0x006Cu,
    0x0050u, 0x0048u, 0x0070u, 0x002Eu, 0x006Du, 0x002Eu, 0x0050u, 0x0050u, 0x004Du, 0x0050u, 0x0052u, 0x0073u,
    0x0072u, 0x0053u, 0x0076u, 0x0057u, 0x0062u, 0x0056u, 0x2215u, 0x006Du, 0x0041u, 0x2215u, 0x006Du, 0x0031u,
    0x65E5u, 0x0032u, 0x65E5u, 0x0033u, 0x65E5u, 0x0034u, 0x65E5u, 0x0035u, 0x65E5u, 0x0036u, 0x65E5u, 0x0037u,
    0x65E5u, 0x0038u, 0x65E5u, 0x0039u, 0x65E5u, 0x0031u, 0x0030u, 0x65E5u, 0x0031u, 0x0031u, 0x65E5u, 0x0031u,
    0x0032u, 0x65E5u, 0x0031u, 0x0033u, 0x65E5u, 0x0031u, 0x0034u, 0x65E5u, 0x0031u, 0x0035u, 0x65E5u, 0x0031u,
    0x0036u, 0x65E5u, 0x0031u, 0x0037u, 0x65E5u, 0x0031u, 0x0038u, 0x65E5u, 0x0031u, 0x0039u, 0x65E5u, 0x0032u,
    0x0030u, 0x65E5u, 0x0032u, 0x0031u, 0x65E5u, 0x0032u, 0x0032u, 0x65E5u, 0x0032u, 0x0033u, 0x65E5u, 0x0032u,
    0x0034u, 0x65E5u, 0x0032u, 0x0035u, 0x65E5u, 0x0032u, 0x0036u, 0x65E5u, 0x0032u, 0x0037u, 0x65E5u, 0x0032u,
    0x0038u, 0x65E5u, 0x0032u, 0x0039u, 0x65E5u, 0x0033u, 0x0030u, 0x65E5u, 0x0033u, 0x0031u, 0x65E5u, 0x0067u,
    0x0061u, 0x006Cu, 0x044Au, 0x044Cu, 0xA76Fu, 0x0043u, 0x0046u, 0x0051u, 0x0126u, 0x0153u, 0xA727u, 0xAB37u,
    0x026Bu, 0xAB52u, 0x028Du, 0x8C48u, 0x66F4u, 0x8ECAu, 0x8CC8u, 0x6ED1u, 0x4E32u, 0x53E5u, 0x9F9Cu, 0x9F9Cu,
    0x5951u, 0x91D1u, 0x5587u, 0x5948u, 0x61F6u, 0x7669u, 0x7F85u, 0x863Fu, 0x87BAu, 0x88F8u, 0x908Fu, 0x6A02u,
    0x6D1Bu, 0x70D9u, 0x73DEu, 0x843Du, 0x916Au, 0x99F1u, 0x4E82u, 0x5375u, 0x6B04u, 0x721Bu, 0x862Du, 0x9E1Eu,
    0x5D50u, 0x6FEBu, 0x85CDu, 0x8964u, 0x62C9u, 0x81D8u, 0x881Fu, 0x5ECAu, 0x6717u, 0x6D6Au, 0x72FCu, 0x90CEu,
    0x4F86u, 0x51B7u, 0x52DEu, 0x64C4u, 0x6AD3u, 0x7210u, 0x76E7u, 0x8001u, 0x8606u, 0x865Cu, 0x8DEFu, 0x9732u,
    0x9B6Fu, 0x9DFAu, 0x788Cu, 0x797Fu, 0x7DA0u, 0x83C9u, 0x9304u, 0x9E7Fu, 0x8AD6u, 0x58DFu, 0x5F04u, 0x7C60u,
    0x807Eu, 0x7262u, 0x78CAu, 0x8CC2u, 0x96F7u, 0x58D8u, 0x5C62u, 0x6A13u, 0x6DDAu, 0x6F0Fu, 0x7D2Fu, 0x7E37u,
    0x964Bu, 0x52D2u, 0x808Bu, 0x51DCu, 0x51CCu, 0x7A1Cu, 0x7DBEu, 0x83F1u, 0x9675u, 0x8B80u, 0x62CFu, 0x6A02u,
    0x8AFEu, 0x4E39u, 0x5BE7u, 0x6012u, 0x7387u, 0x7570u, 0x5317u, 0x78FBu, 0x4FBFu, 0x5FA9u, 0x4E0Du, 0x6CCCu,
    0x6578u, 0x7D22u, 0x53C3u, 0x585Eu, 0x7701u, 0x8449u, 0x8AAAu, 0x6BBAu, 0x8FB0u, 0x6C88u, 0x62FEu, 0x82E5u,
    0x63A0u, 0x7565u, 0x4EAEu, 0x5169u, 0x51C9u, 0x6881u, 0x7CE7u, 0x826Fu, 0x8AD2u, 0x91CFu, 0x52F5u, 0x5442u,
    0x5973u, 0x5EECu, 0x65C5u, 0x6FFEu, 0x792Au, 0x95ADu, 0x9A6Au, 0x9E97u, 0x9ECEu, 0x529Bu, 0x66C6u, 0x6B77u,
    0x8F62u, 0x5E74u, 0x6190u, 0x6200u, 0x649Au, 0x6F23u, 0x7149u, 0x7489u, 0x79CAu, 0x7DF4u, 0x806Fu, 0x8F26u,
    0x84EEu, 0x9023u, 0x934Au, 0x5217u, 0x52A3u, 0x54BDu, 0x70C8u, 0x88C2u, 0x8AAAu, 0x5EC9u, 0x5FF5u, 0x637Bu,
    0x6BAEu, 0x7C3Eu, 0x7375u, 0x4EE4u, 0x56F9u, 0x5BE7u, 0x5DBAu, 0x601Cu, 0x73B2u, 0x7469u, 0x7F9Au, 0x8046u,
    0x9234u, 0x96F6u, 0x9748u, 0x9818u, 0x4F8Bu, 0x79AEu, 0x91B4u, 0x96B8u, 0x60E1u, 0x4E86u, 0x50DAu, 0x5BEEu,
    0x5C3Fu, 0x6599u, 0x6A02u, 0x71CEu, 0x7642u, 0x84FCu, 0x907Cu, 0x9F8Du, 0x6688u, 0x962Eu, 0x5289u, 0x677Bu,
    0x67F3u, 0x6D41u, 0x6E9Cu, 0x7409u, 0x7559u, 0x786Bu, 0x7D10u, 0x985Eu, 0x516Du, 0x622Eu, 0x9678u, 0x502Bu,
    0x5D19u, 0x6DEAu, 0x8F2Au, 0x5F8Bu, 0x6144u, 0x6817u, 0x7387u, 0x9686u, 0x5229u, 0x540Fu, 0x5C65u, 0x6613u,
    0x674Eu, 0x68A8u, 0x6CE5u, 0x7406u, 0x75E2u, 0x7F79u, 0x88CFu, 0x88E1u, 0x91CCu, 0x96E2u, 0x533Fu, 0x6EBAu,
    0x541Du, 0x71D0u, 0x7498u, 0x85FAu, 0x96A3u, 0x9C57u, 0x9E9Fu, 0x6797u, 0x6DCBu, 0x81E8u, 0x7ACBu, 0x7B20u,
    0x7C92u, 0x72C0u, 0x7099u, 0x8B58u, 0x4EC0u, 0x8336u, 0x523Au, 0x5207u, 0x5EA6u, 0x62D3u, 0x7CD6u, 0x5B85u,
    0x6D1Eu, 0x66B4u, 0x8F3Bu, 0x884Cu, 0x964Du, 0x898Bu, 0x5ED3u, 0x5140u, 0x55C0u, 0x585Au, 0x6674u, 0x51DEu,
    0x732Au, 0x76CAu, 0x793Cu, 0x795Eu, 0x7965u, 0x798Fu, 0x9756u, 0x7CBEu, 0x7FBDu, 0x8612u, 0x8AF8u, 0x9038u,
    0x90FDu, 0x98EFu, 0x98FCu, 0x9928u, 0x9DB4u, 0x90DEu, 0x96B7u, 0x4FAEu, 0x50E7u, 0x514Du, 0x52C9u, 0x52E4u,
    0x5351u, 0x559Du, 0x5606u, 0x5668u, 0x5840u, 0x58A8u, 0x5C64u, 0x5C6Eu, 0x6094u, 0x6168u, 0x618Eu, 0x61F2u,
    0x654Fu, 0x65E2u, 0x6691u, 0x6885u, 0x6D77u, 0x6E1Au, 0x6F22u, 0x716Eu, 0x722Bu, 0x7422u, 0x7891u, 0x793Eu,
    0x7949u, 0x7948u, 0x7950u, 0x7956u, 0x795Du, 0x798Du, 0x798Eu, 0x7A40u, 0x7A81u, 0x7BC0u, 0x7DF4u, 0x7E09u,
    0x7E41u, 0x7F72u, 0x8005u, 0x81EDu, 0x8279u, 0x8279u, 0x8457u, 0x8910u, 0x8996u, 0x8B01u, 0x8B39u, 0x8CD3u,
    0x8D08u, 0x8FB6u, 0x9038u, 0x96E3u, 0x97FFu, 0x983Bu, 0x6075u, 0x8218u, 0x4E26u, 0x51B5u, 0x5168u, 0x4F80u,
    0x5145u, 0x5180u, 0x52C7u, 0x52FAu, 0x559Du, 0x5555u, 0x5599u, 0x55E2u, 0x585Au, 0x58B3u, 0x5944u, 0x5954u,
    0x5A62u, 0x5B28u, 0x5ED2u, 0x5ED9u, 0x5F69u, 0x5FADu, 0x60D8u, 0x614Eu, 0x6108u, 0x618Eu, 0x6160u, 0x61F2u,
    0x6234u, 0x63C4u, 0x641Cu, 0x6452u, 0x6556u, 0x6674u, 0x6717u, 0x671Bu, 0x6756u, 0x6B79u, 0x6BBAu, 0x6D41u,
    0x6EDBu, 0x6ECBu, 0x6F22u, 0x701Eu, 0x716Eu, 0x77A7u, 0x7235u, 0x72AFu, 0x732Au, 0x7471u, 0x7506u, 0x753Bu,
    0x761Du, 0x761Fu, 0x76CAu, 0x76DBu, 0x76F4u, 0x774Au, 0x7740u, 0x78CCu, 0x7AB1u, 0x7BC0u, 0x7C7Bu, 0x7D5Bu,
    0x7DF4u, 0x7F3Eu, 0x8005u, 0x8352u, 0x83EFu, 0x8779u, 0x8941u, 0x8986u, 0x8996u, 0x8ABFu, 0x8AF8u, 0x8ACBu,
    0x8B01u, 0x8AFEu, 0x8AEDu, 0x8B39u, 0x8B8Au, 0x8D08u, 0x8F38u, 0x9072u, 0x9199u, 0x9276u, 0x967Cu, 0x96E3u,
    0x9756u, 0x97DBu, 0x97FFu, 0x980Bu, 0x983Bu, 0x9B12u, 0x9F9Cu, 0x3B9Du, 0x4018u, 0x4039u, 0x9F43u, 0x9F8Eu,
    0x0066u, 0x0066u, 0x0066u, 0x0069u, 0x0066u, 0x006Cu, 0x0066u, 0x0066u, 0x0069u, 0x0066u, 0x0066u, 0x006Cu,
    0x0073u, 0x0074u, 0x0073u, 0x0074u, 0x0574u, 0x0576u, 0x0574u, 0x0565u, 0x0574u, 0x056Bu, 0x057Eu, 0x0576u,
    0x0574u, 0x056Du, 0x05D9u, 0x05B4u, 0x05F2u, 0x05B7u, 0x05E2u, 0x05D0u, 0x05D3u, 0x05D4u, 0x05DBu, 0x05DCu,
    0x05DDu, 0x05E8u, 0x05EAu, 0x002Bu, 0x05E9u, 0x05C1u, 0x05E9u, 0x05C2u, 0x05E9u, 0x05BCu, 0x05C1u, 0x05E9u,
    0x05BCu, 0x05C2u, 0x05D0u, 0x05B7u, 0x05D0u, 0x05B8u, 0x05D0u, 0x05BCu, 0x05D1u, 0x05BCu, 0x05D2u, 0x05BCu,
    0x05D3u, 0x05BCu, 0x05D4u, 0x05BCu, 0x05D5u, 0x05BCu, 0x05D6u, 0x05BCu, 0x05D8u, 0x05BCu, 0x05D9u, 0x05BCu,
    0x05DAu, 0x05BCu, 0x05DBu, 0x05BCu, 0x05DCu, 0x05BCu, 0x05DEu, 0x05BCu, 0x05E0u, 0x05BCu, 0x05E1u, 0x05BCu,
    0x05E3u, 0x05BCu, 0x05E4u, 0x05BCu, 0x05E6u, 0x05BCu, 0x05E7u, 0x05BCu, 0x05E8u, 0x05BCu, 0x05E9u, 0x05BCu,
    0x05EAu, 0x05BCu, 0x05D5u, 0x05B9u, 0x05D1u, 0x05BFu, 0x05DBu, 0x05BFu, 0x05E4u, 0x05BFu, 0x05D0u, 0x05DCu,
    0x0671u, 0x0671u, 0x067Bu, 0x067Bu, 0x067Bu, 0x067Bu, 0x067Eu, 0x067Eu, 0x067Eu, 0x067Eu, 0x0680u, 0x0680u,
    0x0680u, 0x0680u, 0x067Au, 0x067Au, 0x067Au, 0x067Au, 0x067Fu, 0x067Fu, 0x067Fu, 0x067Fu, 0x0679u, 0x0679u,
    0x0679u, 0x0679u, 0x06A4u, 0x06A4u, 0x06A4u, 0x06A4u, 0x06A6u, 0x06A6u, 0x06A6u, 0x06A6u, 0x0684u, 0x0684u,
    0x0684u, 0x0684u, 0x0683u, 0x0683u, 0x0683u, 0x0683u, 0x0686u, 0x0686u, 0x0686u, 0x0686u, 0x0687u, 0x0687u,
    0x0687u, 0x0687u, 0x068Du, 0x068Du, 0x068Cu, 0x068Cu, 0x068Eu, 0x068Eu, 0x0688u, 0x0688u, 0x0698u, 0x0698u,
    0x0691u, 0x0691u, 0x06A9u, 0x06A9u, 0x06A9u, 0x06A9u, 0x06AFu, 0x06AFu, 0x06AFu, 0x06AFu, 0x06B3u, 0x06B3u,
    0x06B3u, 0x06B3u, 0x06B1u, 0x06B1u, 0x06B1u, 0x06B1u, 0x06BAu, 0x06BAu, 0x06BBu, 0x06BBu, 0x06BBu, 0x06BBu,
    0x06D5u, 0x0654u, 0x06D5u, 0x0654u, 0x06C1u, 0x06C1u, 0x06C1u, 0x06C1u, 0x06BEu, 0x06BEu, 0x06BEu, 0x06BEu,
    0x06D2u, 0x06D2u, 0x06D2u, 0x0654u, 0x06D2u, 0x0654u, 0x06ADu, 0x06ADu, 0x06ADu, 0x06ADu, 0x06C7u, 0x06C7u,
    0x06C6u, 0x06C6u, 0x06C8u, 0x06C8u, 0x06C7u, 0x0674u, 0x06CBu, 0x06CBu, 0x06C5u, 0x06C5u, 0x06C9u, 0x06C9u,
    0x06D0u, 0x06D0u, 0x06D0u, 0x06D0u, 0x0649u, 0x0649u, 0x064Au, 0x0654u, 0x0627u, 0x064Au, 0x0654u, 0x0627u,
    0x064Au, 0x0654u, 0x06D5u, 0x064Au, 0x0654u, 0x06D5u, 0x064Au, 0x0654u, 0x0648u, 0x064Au, 0x0654u, 0x0648u,
    0x064Au, 0x0654u, 0x06C7u, 0x064Au, 0x0654u, 0x06C7u, 0x064Au, 0x0654u, 0x06C6u, 0x064Au, 0x0654u, 0x06C6u,
    0x064Au, 0x0654u, 0x06C8u, 0x064Au, 0x0654u, 0x06C8u, 0x064Au, 0x0654u, 0x06D0u, 0x064Au, 0x0654u, 0x06D0u,
    0x064Au, 0x0654u, 0x06D0u, 0x064Au, 0x0654u, 0x0649u, 0x064Au, 0x0654u, 0x0649u, 0x064Au, 0x0654u, 0x0649u,
    0x06CCu, 0x06CCu, 0x06CCu, 0x06CCu, 0x064Au, 0x0654u, 0x062Cu, 0x064Au, 0x0654u, 0x062Du, 0x064Au, 0x0654u,
    0x0645u, 0x064Au, 0x0654u, 0x0649u, 0x064Au, 0x0654u, 0x064Au, 0x0628u, 0x062Cu, 0x0628u, 0x062Du, 0x0628u,
    0x062Eu, 0x0628u, 0x0645u, 0x0628u, 0x0649u, 0x0628u, 0x064Au, 0x062Au, 0x062Cu, 0x062Au, 0x062Du, 0x062Au,
    0x062Eu, 0x062Au, 0x0645u, 0x062Au, 0x0649u, 0x062Au, 0x064Au, 0x062Bu, 0x062Cu, 0x062Bu, 0x0645u, 0x062Bu,
    0x0649u, 0x062Bu, 0x064Au, 0x062Cu, 0x062Du, 0x062Cu, 0x0645u, 0x062Du, 0x062Cu, 0x062Du, 0x0645u, 0x062Eu,
    0x062Cu, 0x062Eu, 0x062Du, 0x062Eu, 0x0645u, 0x0633u, 0x062Cu, 0x0633u, 0x062Du, 0x0633u, 0x062Eu, 0x0633u,
    0x0645u, 0x0635u, 0x062Du, 0x0635u, 0x0645u, 0x0636u, 0x062Cu, 0x0636u, 0x062Du, 0x0636u, 0x062Eu, 0x0636u,
    0x0645u, 0x0637u, 0x062Du, 0x0637u, 0x0645u, 0x0638u, 0x0645u, 0x0639u, 0x062Cu, 0x0639u, 0x0645u, 0x063Au,
    0x062Cu, 0x063Au, 0x0645u, 0x0641u, 0x062Cu, 0x0641u, 0x062Du, 0x0641u, 0x062Eu, 0x0641u, 0x0645u, 0x0641u,
    0x0649u, 0x0641u, 0x064Au, 0x0642u, 0x062Du, 0x0642u, 0x0645u, 0x0642u, 0x0649u, 0x0642u, 0x064Au, 0x0643u,
    0x0627u, 0x0643u, 0x062Cu, 0x0643u, 0x062Du, 0x0643u, 0x062Eu, 0x0643u, 0x0644u, 0x0643u, 0x0645u, 0x0643u,
    0x0649u, 0x0643u, 0x064Au, 0x0644u, 0x062Cu, 0x0644u, 0x062Du, 0x0644u, 0x062Eu, 0x0644u, 0x0645u, 0x0644u,
    0x0649u, 0x0644u, 0x064Au, 0x0645u, 0x062Cu, 0x0645u, 0x062Du, 0x0645u, 0x062Eu, 0x0645u, 0x0645u, 0x0645u,
    0x0649u, 0x0645u, 0x064Au, 0x0646u, 0x062Cu, 0x0646u, 0x062Du, 0x0646u, 0x062Eu, 0x0646u, 0x0645u, 0x0646u,
    0x0649u, 0x0646u, 0x064Au, 0x0647u, 0x062Cu, 0x0647u, 0x0645u, 0x0647u, 0x0649u, 0x0647u, 0x064Au, 0x064Au,
    0x062Cu, 0x064Au, 0x062Du, 0x064Au, 0x062Eu, 0x064Au, 0x0645u, 0x064Au, 0x0649u, 0x064Au, 0x064Au, 0x0630u,
    0x0670u, 0x0631u, 0x0670u, 0x0649u, 0x0670u, 0x0020u, 0x064Cu, 0x0651u, 0x0020u, 0x064Du, 0x0651u, 0x0020u,
    0x064Eu, 0x0651u, 0x0020u, 0x064Fu, 0x0651u, 0x0020u, 0x0650u, 0x0651u, 0x0020u, 0x0651u, 0x0670u, 0x064Au,
    0x0654u, 0x0631u, 0x064Au, 0x0654u, 0x0632u, 0x064Au, 0x0654u, 0x0645u, 0x064Au, 0x0654u, 0x0646u, 0x064Au,
    0x0654u, 0x0649u, 0x064Au, 0x0654u, 0x064Au, 0x0628u, 0x0631u, 0x0628u, 0x0632u, 0x0628u, 0x0645u, 0x0628u,
    0x0646u, 0x0628u, 0x0649u, 0x0628u, 0x064Au, 0x062Au, 0x0631u, 0x062Au, 0x0632u, 0x062Au, 0x0645u, 0x062Au,
    0x0646u, 0x062Au, 0x0649u, 0x062Au, 0x064Au, 0x062Bu, 0x0631u, 0x062Bu, 0x0632u, 0x062Bu, 0x0645u, 0x062Bu,
    0x0646u, 0x062Bu, 0x0649u, 0x062Bu, 0x064Au, 0x0641u, 0x0649u, 0x0641u, 0x064Au, 0x0642u, 0x0649u, 0x0642u,
    0x064Au, 0x0643u, 0x0627u, 0x0643u, 0x0644u, 0x0643u, 0x0645u, 0x0643u, 0x0649u, 0x0643u, 0x064Au, 0x0644u,
    0x0645u, 0x0644u, 0x0649u, 0x0644u, 0x064Au, 0x0645u, 0x0627u, 0x0645u, 0x0645u, 0x0646u, 0x0631u, 0x0646u,
    0x0632u, 0x0646u, 0x0645u, 0x0646u, 0x0646u, 0x0646u, 0x0649u, 0x0646u, 0x064Au, 0x0649u, 0x0670u, 0x064Au,
    0x0631u, 0x064Au, 0x0632u, 0x064Au, 0x0645u, 0x064Au, 0x0646u, 0x064Au, 0x0649u, 0x064Au, 0x064Au, 0x064Au,
    0x0654u, 0x062Cu, 0x064Au, 0x0654u, 0x062Du, 0x064Au, 0x0654u, 0x062Eu, 0x064Au, 0x0654u, 0x0645u, 0x064Au,
    0x0654u, 0x0647u, 0x0628u, 0x062Cu, 0x0628u, 0x062Du, 0x0628u, 0x062Eu, 0x0628u, 0x0645u, 0x0628u, 0x0647u,
    0x062Au, 0x062Cu, 0x062Au, 0x062Du, 0x062Au, 0x062Eu, 0x062Au, 0x0645u, 0x062Au, 0x0647u, 0x062Bu, 0x0645u,
    0x062Cu, 0x062Du, 0x062Cu, 0x0645u, 0x062Du, 0x062Cu, 0x062Du, 0x0645u, 0x062Eu, 0x062Cu, 0x062Eu, 0x0645u,
    0x0633u, 0x062Cu, 0x0633u, 0x062Du, 0x0633u, 0x062Eu, 0x0633u, 0x0645u, 0x0635u, 0x062Du, 0x0635u, 0x062Eu,
    0x0635u, 0x0645u, 0x0636u, 0x062Cu, 0x0636u, 0x062Du, 0x0636u, 0x062Eu, 0x0636u, 0x0645u, 0x0637u, 0x062Du,
    0x0638u, 0x0645u, 0x0639u, 0x062Cu, 0x0639u, 0x0645u, 0x063Au, 0x062Cu, 0x063Au, 0x0645u, 0x0641u, 0x062Cu,
    0x0641u, 0x062Du, 0x0641u, 0x062Eu, 0x0641u, 0x0645u, 0x0642u, 0x062Du, 0x0642u, 0x0645u, 0x0643u, 0x062Cu,
    0x0643u, 0x062Du, 0x0643u, 0x062Eu, 0x0643u, 0x0644u, 0x0643u, 0x0645u, 0x0644u, 0x062Cu, 0x0644u, 0x062Du,
    0x0644u, 0x062Eu, 0x0644u, 0x0645u, 0x0644u, 0x0647u, 0x0645u, 0x062Cu, 0x0645u, 0x062Du, 0x0645u, 0x062Eu,
    0x0645u, 0x0645u, 0x0646u, 0x062Cu, 0x0646u, 0x062Du, 0x0646u, 0x062Eu, 0x0646u, 0x0645u, 0x0646u, 0x0647u,
    0x0647u, 0x062Cu, 0x0647u, 0x0645u, 0x0647u, 0x0670u, 0x064Au, 0x062Cu, 0x064Au, 0x062Du, 0x064Au, 0x062Eu,
    0x064Au, 0x0645u, 0x064Au, 0x0647u, 0x064Au, 0x0654u, 0x0645u, 0x064Au, 0x0654u, 0x0647u, 0x0628u, 0x0645u,
    0x0628u, 0x0647u, 0x062Au, 0x0645u, 0x062Au, 0x0647u, 0x062Bu, 0x0645u, 0x062Bu, 0x0647u, 0x0633u, 0x0645u,
    0x0633u, 0x0647u, 0x0634u, 0x0645u, 0x0634u, 0x0647u, 0x0643u, 0x0644u, 0x0643u, 0x0645u, 0x0644u, 0x0645u,
    0x0646u, 0x0645u, 0x0646u, 0x0647u, 0x064Au, 0x0645u, 0x064Au, 0x0647u, 0x0640u, 0x064Eu, 0x0651u, 0x0640u,
    0x064Fu, 0x0651u, 0x0640u, 0x0650u, 0x0651u, 0x0637u, 0x0649u, 0x0637u, 0x064Au, 0x0639u, 0x0649u, 0x0639u,
    0x064Au, 0x063Au, 0x0649u, 0x063Au, 0x064Au, 0x0633u, 0x0649u, 0x0633u, 0x064Au, 0x0634u, 0x0649u, 0x0634u,
    0x064Au, 0x062Du, 0x0649u, 0x062Du, 0x064Au, 0x062Cu, 0x0649u, 0x062Cu, 0x064Au, 0x062Eu, 0x0649u, 0x062Eu,
    0x064Au, 0x0635u, 0x0649u, 0x0635u, 0x064Au, 0x0636u, 0x0649u, 0x0636u, 0x064Au, 0x0634u, 0x062Cu, 0x0634u,
    0x062Du, 0x0634u, 0x062Eu, 0x0634u, 0x0645u, 0x0634u, 0x0631u, 0x0633u, 0x0631u, 0x0635u, 0x0631u, 0x0636u,
    0x0631u, 0x0637u, 0x0649u, 0x0637u, 0x064Au, 0x0639u, 0x0649u, 0x0639u, 0x064Au, 0x063Au, 0x0649u, 0x063Au,
    0x064Au, 0x0633u, 0x0649u, 0x0633u, 0x064Au, 0x0634u, 0x0649u, 0x0634u, 0x064Au, 0x062Du, 0x0649u, 0x062Du,
    0x064Au, 0x062Cu, 0x0649u, 0x062Cu, 0x064Au, 0x062Eu, 0x0649u, 0x062Eu, 0x064Au, 0x0635u, 0x0649u, 0x0635u,
    0x064Au, 0x0636u, 0x0649u, 0x0636u, 0x064Au, 0x0634u, 0x062Cu, 0x0634u, 0x062Du, 0x0634u, 0x062Eu, 0x0634u,
    0x0645u, 0x0634u, 0x0631u, 0x0633u, 0x0631u, 0x0635u, 0x0631u, 0x0636u, 0x0631u, 0x0634u, 0x062Cu, 0x0634u,
    0x062Du, 0x0634u, 0x062Eu, 0x0634u, 0x0645u, 0x0633u, 0x0647u, 0x0634u, 0x0647u, 0x0637u, 0x0645u, 0x0633u,
    0x062Cu, 0x0633u, 0x062Du, 0x0633u, 0x062Eu, 0x0634u, 0x062Cu, 0x0634u, 0x062Du, 0x0634u, 0x062Eu, 0x0637u,
    0x0645u, 0x0638u, 0x0645u, 0x0627u, 0x064Bu, 0x0627u, 0x064Bu, 0x062Au, 0x062Cu, 0x0645u, 0x062Au, 0x062Du,
    0x062Cu, 0x062Au, 0x062Du, 0x062Cu, 0x062Au, 0x062Du, 0x0645u, 0x062Au, 0x062Eu, 0x0645u, 0x062Au, 0x0645u,
    0x062Cu, 0x062Au, 0x0645u, 0x062Du, 0x062Au, 0x0645u, 0x062Eu, 0x062Cu, 0x0645u, 0x062Du, 0x062Cu, 0x0645u,
    0x062Du, 0x062Du, 0x0645u, 0x064Au, 0x062Du, 0x0645u, 0x0649u, 0x0633u, 0x062Du, 0x062Cu, 0x0633u, 0x062Cu,
    0x062Du, 0x0633u, 0x062Cu, 0x0649u, 0x0633u, 0x0645u, 0x062Du, 0x0633u, 0x0645u, 0x062Du, 0x0633u, 0x0645u,
    0x062Cu, 0x0633u, 0x0645u, 0x0645u, 0x0633u, 0x0645u, 0x0645u, 0x0635u, 0x062Du, 0x062Du, 0x0635u, 0x062Du,
    0x062Du, 0x0635u, 0x0645u, 0x0645u, 0x0634u, 0x062Du, 0x0645u, 0x0634u, 0x062Du, 0x0645u, 0x0634u, 0x062Cu,
    0x064Au, 0x0634u, 0x0645u, 0x062Eu, 0x0634u, 0x0645u, 0x062Eu, 0x0634u, 0x0645u, 0x0645u, 0x0634u, 0x0645u,
    0x0645u, 0x0636u, 0x062Du, 0x0649u, 0x0636u, 0x062Eu, 0x0645u, 0x0636u, 0x062Eu, 0x0645u, 0x0637u, 0x0645u,
    0x062Du, 0x0637u, 0x0645u, 0x062Du, 0x0637u, 0x0645u, 0x0645u, 0x0637u, 0x0645u, 0x064Au, 0x0639u, 0x062Cu,
    0x0645u, 0x0639u, 0x0645u, 0x0645u, 0x0639u, 0x0645u, 0x0645u, 0x0639u, 0x0645u, 0x0649u, 0x063Au, 0x0645u,
    0x0645u, 0x063Au, 0x0645u, 0x064Au, 0x063Au, 0x0645u, 0x0649u, 0x0641u, 0x062Eu, 0x0645u, 0x0641u, 0x062Eu,
    0x0645u, 0x0642u, 0x0645u, 0x062Du, 0x0642u, 0x0645u, 0x0645u, 0x0644u, 0x062Du, 0x0645u, 0x0644u, 0x062Du,
    0x064Au, 0x0644u, 0x062Du, 0x0649u, 0x0644u, 0x062Cu, 0x062Cu, 0x0644u, 0x062Cu, 0x062Cu, 0x0644u, 0x062Eu,
    0x0645u, 0x0644u, 0x062Eu, 0x0645u, 0x0644u, 0x0645u, 0x062Du, 0x0644u, 0x0645u, 0x062Du, 0x0645u, 0x062Du,
    0x062Cu, 0x0645u, 0x062Du, 0x0645u, 0x0645u, 0x062Du, 0x064Au, 0x0645u, 0x062Cu, 0x062Du, 0x0645u, 0x062Cu,
    0x0645u, 0x0645u, 0x062Eu, 0x062Cu, 0x0645u, 0x062Eu, 0x0645u, 0x0645u, 0x062Cu, 0x062Eu, 0x0647u, 0x0645u,
    0x062Cu, 0x0647u, 0x0645u, 0x0645u, 0x0646u, 0x062Du, 0x0645u, 0x0646u, 0x062Du, 0x0649u, 0x0646u, 0x062Cu,
    0x0645u, 0x0646u, 0x062Cu, 0x0645u, 0x0646u, 0x062Cu, 0x0649u, 0x0646u, 0x0645u, 0x064Au, 0x0646u, 0x0645u,
    0x0649u, 0x064Au, 0x0645u, 0x0645u, 0x064Au, 0x0645u, 0x0645u, 0x0628u, 0x062Eu, 0x064Au, 0x062Au, 0x062Cu,
    0x064Au, 0x062Au, 0x062Cu, 0x0649u, 0x062Au, 0x062Eu, 0x064Au, 0x062Au, 0x062Eu, 0x0649u, 0x062Au, 0x0645u,
    0x064Au, 0x062Au, 0x0645u, 0x0649u, 0x062Cu, 0x0645u, 0x064Au, 0x062Cu, 0x062Du, 0x0649u, 0x062Cu, 0x0645u,
    0x0649u, 0x0633u, 0x062Eu, 0x0649u, 0x0635u, 0x062Du, 0x064Au, 0x0634u, 0x062Du, 0x064Au, 0x0636u, 0x062Du,
    0x064Au, 0x0644u, 0x062Cu, 0x064Au, 0x0644u, 0x0645u, 0x064Au, 0x064Au, 0x062Du, 0x064Au, 0x064Au, 0x062Cu,
    0x064Au, 0x064Au, 0x0645u, 0x064Au, 0x0645u, 0x0645u, 0x064Au, 0x0642u, 0x0645u, 0x064Au, 0x0646u, 0x062Du,
    0x064Au, 0x0642u, 0x0645u, 0x062Du, 0x0644u, 0x062Du, 0x0645u, 0x0639u, 0x0645u, 0x064Au, 0x0643u, 0x0645u,
    0x064Au, 0x0646u, 0x062Cu, 0x062Du, 0x0645u, 0x062Eu, 0x064Au, 0x0644u, 0x062Cu, 0x0645u, 0x0643u, 0x0645u,
    0x0645u, 0x0644u, 0x062Cu, 0x0645u, 0x0646u, 0x062Cu, 0x062Du, 0x062Cu, 0x062Du, 0x064Au, 0x062Du, 0x062Cu,
    0x064Au, 0x0645u, 0x062Cu, 0x064Au, 0x0641u, 0x0645u, 0x064Au, 0x0628u, 0x062Du, 0x064Au, 0x0643u, 0x0645u,
    0x0645u, 0x0639u, 0x062Cu, 0x0645u, 0x0635u, 0x0645u, 0x0645u, 0x0633u, 0x062Eu, 0x064Au, 0x0646u, 0x062Cu,
    0x064Au, 0x0635u, 0x0644u, 0x06D2u, 0x0642u, 0x0644u, 0x06D2u, 0x0627u, 0x0644u, 0x0644u, 0x0647u, 0x0627u,
    0x0643u, 0x0628u, 0x0631u, 0x0645u, 0x062Du, 0x0645u, 0x062Fu, 0x0635u, 0x0644u, 0x0639u, 0x0645u, 0x0631u,
    0x0633u, 0x0648u, 0x0644u, 0x0639u, 0x0644u, 0x064Au, 0x0647u, 0x0648u, 0x0633u, 0x0644u, 0x0645u, 0x0635u,
    0x0644u, 0x0649u, 0x0635u, 0x0644u, 0x0649u, 0x0020u, 0x0627u, 0x0644u, 0x0644u, 0x0647u, 0x0020u, 0x0639u,
    0x0644u, 0x064Au, 0x0647u, 0x0020u, 0x0648u, 0x0633u, 0x0644u, 0x0645u, 0x062Cu, 0x0644u, 0x0020u, 0x062Cu,
    0x0644u, 0x0627u, 0x0644u, 0x0647u, 0x0631u, 0x06CCu, 0x0627u, 0x0644u, 0x002Cu, 0x3001u, 0x3002u, 0x003Au,
    0x003Bu, 0x0021u, 0x003Fu, 0x3016u, 0x3017u, 0x002Eu, 0x002Eu, 0x002Eu, 0x002Eu, 0x002Eu, 0x2014u, 0x2013u,
    0x005Fu, 0x005Fu, 0x0028u, 0x0029u, 0x007Bu, 0x007Du, 0x3014u, 0x3015u, 0x3010u, 0x3011u, 0x300Au, 0x300Bu,
    0x3008u, 0x3009u, 0x300Cu, 0x300Du, 0x300Eu, 0x300Fu, 0x005Bu, 0x005Du, 0x0020u, 0x0305u, 0x0020u, 0x0305u,
    0x0020u, 0x0305u, 0x0020u, 0x0305u, 0x005Fu, 0x005Fu, 0x005Fu, 0x002Cu, 0x3001u, 0x002Eu, 0x003Bu, 0x003Au,
    0x003Fu, 0x0021u, 0x2014u, 0x0028u, 0x0029u, 0x007Bu, 0x007Du, 0x3014u, 0x3015u, 0x0023u, 0x0026u, 0x002Au,
    0x002Bu, 0x002Du, 0x003Cu, 0x003Eu, 0x003Du, 0x005Cu, 0x0024u, 0x0025u, 0x0040u, 0x0020u, 0x064Bu, 0x0640u,
    0x064Bu, 0x0020u, 0x064Cu, 0x0020u, 0x064Du, 0x0020u, 0x064Eu, 0x0640u, 0x064Eu, 0x0020u, 0x064Fu, 0x0640u,
    0x064Fu, 0x0020u, 0x0650u, 0x0640u, 0x0650u, 0x0020u, 0x0651u, 0x0640u, 0x0651u, 0x0020u, 0x0652u, 0x0640u,
    0x0652u, 0x0621u, 0x0627u, 0x0653u, 0x0627u, 0x0653u, 0x0627u, 0x0654u, 0x0627u, 0x0654u, 0x0648u, 0x0654u,
    0x0648u, 0x0654u, 0x0627u, 0x0655u, 0x0627u, 0x0655u, 0x064Au, 0x0654u, 0x064Au, 0x0654u, 0x064Au, 0x0654u,
    0x064Au, 0x0654u, 0x0627u, 0x0627u, 0x0628u, 0x0628u, 0x0628u, 0x0628u, 0x0629u, 0x0629u, 0x062Au, 0x062Au,
    0x062Au, 0x062Au, 0x062Bu, 0x062Bu, 0x062Bu, 0x062Bu, 0x062Cu, 0x062Cu, 0x062Cu, 0x062Cu, 0x062Du, 0x062Du,
    0x062Du, 0x062Du, 0x062Eu, 0x062Eu, 0x062Eu, 0x062Eu, 0x062Fu, 0x062Fu, 0x0630u, 0x0630u, 0x0631u, 0x0631u,
    0x0632u, 0x0632u, 0x0633u, 0x0633u, 0x0633u, 0x0633u, 0x0634u, 0x0634u, 0x0634u, 0x0634u, 0x0635u, 0x0635u,
    0x0635u, 0x0635u, 0x0636u, 0x0636u, 0x0636u, 0x0636u, 0x0637u, 0x0637u, 0x0637u, 0x0637u, 0x0638u, 0x0638u,
    0x0638u, 0x0638u, 0x0639u, 0x0639u, 0x0639u, 0x0639u, 0x063Au, 0x063Au, 0x063Au, 0x063Au, 0x0641u, 0x0641u,
    0x0641u, 0x0641u, 0x0642u, 0x0642u, 0x0642u, 0x0642u, 0x0643u, 0x0643u, 0x0643u, 0x0643u, 0x0644u, 0x0644u,
    0x0644u, 0x0644u, 0x0645u, 0x0645u, 0x0645u, 0x0645u, 0x0646u, 0x0646u, 0x0646u, 0x0646u, 0x0647u, 0x0647u,
    0x0647u, 0x0647u, 0x0648u, 0x0648u, 0x0649u, 0x0649u, 0x064Au, 0x064Au, 0x064Au, 0x064Au, 0x0644u, 0x0627u,
    0x0653u, 0x0644u, 0x0627u, 0x0653u, 0x0644u, 0x0627u, 0x0654u, 0x0644u, 0x0627u, 0x0654u, 0x0644u, 0x0627u,
    0x0655u, 0x0644u, 0x0627u, 0x0655u, 0x0644u, 0x0627u, 0x0644u, 0x0627u, 0x0021u, 0x0022u, 0x0023u, 0x0024u,
    0x0025u, 0x0026u, 0x0027u, 0x0028u, 0x0029u, 0x002Au, 0x002Bu, 0x002Cu, 0x002Du, 0x002Eu, 0x002Fu, 0x0030u,
    0x0031u, 0x0032u, 0x0033u, 0x0034u, 0x0035u, 0x0036u, 0x0037u, 0x0038u, 0x0039u, 0x003Au, 0x003Bu, 0x003Cu,
    0x003Du, 0x003Eu, 0x003Fu, 0x0040u, 0x0041u, 0x0042u, 0x0043u, 0x0044u, 0x0045u, 0x0046u, 0x0047u, 0x0048u,
    0x0049u, 0x004Au, 0x004Bu, 0x004Cu, 0x004Du, 0x004Eu, 0x004Fu, 0x0050u, 0x0051u, 0x0052u, 0x0053u, 0x0054u,
    0x0055u, 0x0056u, 0x0057u, 0x0058u, 0x0059u, 0x005Au, 0x005Bu, 0x005Cu, 0x005Du, 0x005Eu, 0x005Fu, 0x0060u,
    0x0061u, 0x0062u, 0x0063u, 0x0064u, 0x0065u, 0x0066u, 0x0067u, 0x0068u, 0x0069u, 0x006Au, 0x006Bu, 0x006Cu,
    0x006Du, 0x006Eu, 0x006Fu, 0x0070u, 0x0071u, 0x0072u, 0x0073u, 0x0074u, 0x0075u, 0x0076u, 0x0077u, 0x0078u,
    0x0079u, 0x007Au, 0x007Bu, 0x007Cu, 0x007Du, 0x007Eu, 0x2985u, 0x2986u, 0x3002u, 0x300Cu, 0x300Du, 0x3001u,
    0x30FBu, 0x30F2u, 0x30A1u, 0x30A3u, 0x30A5u, 0x30A7u, 0x30A9u, 0x30E3u, 0x30E5u, 0x30E7u, 0x30C3u, 0x30FCu,
    0x30A2u, 0x30A4u, 0x30A6u, 0x30A8u, 0x30AAu, 0x30ABu, 0x30ADu, 0x30AFu, 0x30B1u, 0x30B3u, 0x30B5u, 0x30B7u,
    0x30B9u, 0x30BBu, 0x30BDu, 0x30BFu, 0x30C1u, 0x30C4u, 0x30C6u, 0x30C8u, 0x30CAu, 0x30CBu, 0x30CCu, 0x30CDu,
    0x30CEu, 0x30CFu, 0x30D2u, 0x30D5u, 0x30D8u, 0x30DBu, 0x30DEu, 0x30DFu, 0x30E0u, 0x30E1u, 0x30E2u, 0x30E4u,
    0x30E6u, 0x30E8u, 0x30E9u, 0x30EAu, 0x30EBu, 0x30ECu, 0x30EDu, 0x30EFu, 0x30F3u, 0x3099u, 0x309Au, 0x1160u,
    0x1100u, 0x1101u, 0x11AAu, 0x1102u, 0x11ACu, 0x11ADu, 0x1103u, 0x1104u, 0x1105u, 0x11B0u, 0x11B1u, 0x11B2u,
    0x11B3u, 0x11B4u, 0x11B5u, 0x111Au, 0x1106u, 0x1107u, 0x1108u, 0x1121u, 0x1109u, 0x110Au, 0x110Bu, 0x110Cu,
    0x110Du, 0x110Eu, 0x110Fu, 0x1110u, 0x1111u, 0x1112u, 0x1161u, 0x1162u, 0x1163u, 0x1164u, 0x1165u, 0x1166u,
    0x1167u, 0x1168u, 0x1169u, 0x116Au, 0x116Bu, 0x116Cu, 0x116Du, 0x116Eu, 0x116Fu, 0x1170u, 0x1171u, 0x1172u,
    0x1173u, 0x1174u, 0x1175u, 0x00A2u, 0x00A3u, 0x00ACu, 0x0020u, 0x0304u, 0x00A6u, 0x00A5u, 0x20A9u, 0x2502u,
    0x2190u, 0x2191u, 0x2192u, 0x2193u, 0x25A0u, 0x25CBu
};

/* Complete Unicode 15.0.0 BMP Canonical Combining Class table (707 entries) */

static const uint16_t k_st3_ccc_cp[707] = {
    0x0300u, 0x0301u, 0x0302u, 0x0303u, 0x0304u, 0x0305u, 0x0306u, 0x0307u, 0x0308u, 0x0309u, 0x030Au, 0x030Bu,
    0x030Cu, 0x030Du, 0x030Eu, 0x030Fu, 0x0310u, 0x0311u, 0x0312u, 0x0313u, 0x0314u, 0x0315u, 0x0316u, 0x0317u,
    0x0318u, 0x0319u, 0x031Au, 0x031Bu, 0x031Cu, 0x031Du, 0x031Eu, 0x031Fu, 0x0320u, 0x0321u, 0x0322u, 0x0323u,
    0x0324u, 0x0325u, 0x0326u, 0x0327u, 0x0328u, 0x0329u, 0x032Au, 0x032Bu, 0x032Cu, 0x032Du, 0x032Eu, 0x032Fu,
    0x0330u, 0x0331u, 0x0332u, 0x0333u, 0x0334u, 0x0335u, 0x0336u, 0x0337u, 0x0338u, 0x0339u, 0x033Au, 0x033Bu,
    0x033Cu, 0x033Du, 0x033Eu, 0x033Fu, 0x0340u, 0x0341u, 0x0342u, 0x0343u, 0x0344u, 0x0345u, 0x0346u, 0x0347u,
    0x0348u, 0x0349u, 0x034Au, 0x034Bu, 0x034Cu, 0x034Du, 0x034Eu, 0x0350u, 0x0351u, 0x0352u, 0x0353u, 0x0354u,
    0x0355u, 0x0356u, 0x0357u, 0x0358u, 0x0359u, 0x035Au, 0x035Bu, 0x035Cu, 0x035Du, 0x035Eu, 0x035Fu, 0x0360u,
    0x0361u, 0x0362u, 0x0363u, 0x0364u, 0x0365u, 0x0366u, 0x0367u, 0x0368u, 0x0369u, 0x036Au, 0x036Bu, 0x036Cu,
    0x036Du, 0x036Eu, 0x036Fu, 0x0483u, 0x0484u, 0x0485u, 0x0486u, 0x0487u, 0x0591u, 0x0592u, 0x0593u, 0x0594u,
    0x0595u, 0x0596u, 0x0597u, 0x0598u, 0x0599u, 0x059Au, 0x059Bu, 0x059Cu, 0x059Du, 0x059Eu, 0x059Fu, 0x05A0u,
    0x05A1u, 0x05A2u, 0x05A3u, 0x05A4u, 0x05A5u, 0x05A6u, 0x05A7u, 0x05A8u, 0x05A9u, 0x05AAu, 0x05ABu, 0x05ACu,
    0x05ADu, 0x05AEu, 0x05AFu, 0x05B0u, 0x05B1u, 0x05B2u, 0x05B3u, 0x05B4u, 0x05B5u, 0x05B6u, 0x05B7u, 0x05B8u,
    0x05B9u, 0x05BAu, 0x05BBu, 0x05BCu, 0x05BDu, 0x05BFu, 0x05C1u, 0x05C2u, 0x05C4u, 0x05C5u, 0x05C7u, 0x0610u,
    0x0611u, 0x0612u, 0x0613u, 0x0614u, 0x0615u, 0x0616u, 0x0617u, 0x0618u, 0x0619u, 0x061Au, 0x064Bu, 0x064Cu,
    0x064Du, 0x064Eu, 0x064Fu, 0x0650u, 0x0651u, 0x0652u, 0x0653u, 0x0654u, 0x0655u, 0x0656u, 0x0657u, 0x0658u,
    0x0659u, 0x065Au, 0x065Bu, 0x065Cu, 0x065Du, 0x065Eu, 0x065Fu, 0x0670u, 0x06D6u, 0x06D7u, 0x06D8u, 0x06D9u,
    0x06DAu, 0x06DBu, 0x06DCu, 0x06DFu, 0x06E0u, 0x06E1u, 0x06E2u, 0x06E3u, 0x06E4u, 0x06E7u, 0x06E8u, 0x06EAu,
    0x06EBu, 0x06ECu, 0x06EDu, 0x0711u, 0x0730u, 0x0731u, 0x0732u, 0x0733u, 0x0734u, 0x0735u, 0x0736u, 0x0737u,
    0x0738u, 0x0739u, 0x073Au, 0x073Bu, 0x073Cu, 0x073Du, 0x073Eu, 0x073Fu, 0x0740u, 0x0741u, 0x0742u, 0x0743u,
    0x0744u, 0x0745u, 0x0746u, 0x0747u, 0x0748u, 0x0749u, 0x074Au, 0x07EBu, 0x07ECu, 0x07EDu, 0x07EEu, 0x07EFu,
    0x07F0u, 0x07F1u, 0x07F2u, 0x07F3u, 0x07FDu, 0x0816u, 0x0817u, 0x0818u, 0x0819u, 0x081Bu, 0x081Cu, 0x081Du,
    0x081Eu, 0x081Fu, 0x0820u, 0x0821u, 0x0822u, 0x0823u, 0x0825u, 0x0826u, 0x0827u, 0x0829u, 0x082Au, 0x082Bu,
    0x082Cu, 0x082Du, 0x0859u, 0x085Au, 0x085Bu, 0x0898u, 0x0899u, 0x089Au, 0x089Bu, 0x089Cu, 0x089Du, 0x089Eu,
    0x089Fu, 0x08CAu, 0x08CBu, 0x08CCu, 0x08CDu, 0x08CEu, 0x08CFu, 0x08D0u, 0x08D1u, 0x08D2u, 0x08D3u, 0x08D4u,
    0x08D5u, 0x08D6u, 0x08D7u, 0x08D8u, 0x08D9u, 0x08DAu, 0x08DBu, 0x08DCu, 0x08DDu, 0x08DEu, 0x08DFu, 0x08E0u,
    0x08E1u, 0x08E3u, 0x08E4u, 0x08E5u, 0x08E6u, 0x08E7u, 0x08E8u, 0x08E9u, 0x08EAu, 0x08EBu, 0x08ECu, 0x08EDu,
    0x08EEu, 0x08EFu, 0x08F0u, 0x08F1u, 0x08F2u, 0x08F3u, 0x08F4u, 0x08F5u, 0x08F6u, 0x08F7u, 0x08F8u, 0x08F9u,
    0x08FAu, 0x08FBu, 0x08FCu, 0x08FDu, 0x08FEu, 0x08FFu, 0x093Cu, 0x094Du, 0x0951u, 0x0952u, 0x0953u, 0x0954u,
    0x09BCu, 0x09CDu, 0x09FEu, 0x0A3Cu, 0x0A4Du, 0x0ABCu, 0x0ACDu, 0x0B3Cu, 0x0B4Du, 0x0BCDu, 0x0C3Cu, 0x0C4Du,
    0x0C55u, 0x0C56u, 0x0CBCu, 0x0CCDu, 0x0D3Bu, 0x0D3Cu, 0x0D4Du, 0x0DCAu, 0x0E38u, 0x0E39u, 0x0E3Au, 0x0E48u,
    0x0E49u, 0x0E4Au, 0x0E4Bu, 0x0EB8u, 0x0EB9u, 0x0EBAu, 0x0EC8u, 0x0EC9u, 0x0ECAu, 0x0ECBu, 0x0F18u, 0x0F19u,
    0x0F35u, 0x0F37u, 0x0F39u, 0x0F71u, 0x0F72u, 0x0F74u, 0x0F7Au, 0x0F7Bu, 0x0F7Cu, 0x0F7Du, 0x0F80u, 0x0F82u,
    0x0F83u, 0x0F84u, 0x0F86u, 0x0F87u, 0x0FC6u, 0x1037u, 0x1039u, 0x103Au, 0x108Du, 0x135Du, 0x135Eu, 0x135Fu,
    0x1714u, 0x1715u, 0x1734u, 0x17D2u, 0x17DDu, 0x18A9u, 0x1939u, 0x193Au, 0x193Bu, 0x1A17u, 0x1A18u, 0x1A60u,
    0x1A75u, 0x1A76u, 0x1A77u, 0x1A78u, 0x1A79u, 0x1A7Au, 0x1A7Bu, 0x1A7Cu, 0x1A7Fu, 0x1AB0u, 0x1AB1u, 0x1AB2u,
    0x1AB3u, 0x1AB4u, 0x1AB5u, 0x1AB6u, 0x1AB7u, 0x1AB8u, 0x1AB9u, 0x1ABAu, 0x1ABBu, 0x1ABCu, 0x1ABDu, 0x1ABFu,
    0x1AC0u, 0x1AC1u, 0x1AC2u, 0x1AC3u, 0x1AC4u, 0x1AC5u, 0x1AC6u, 0x1AC7u, 0x1AC8u, 0x1AC9u, 0x1ACAu, 0x1ACBu,
    0x1ACCu, 0x1ACDu, 0x1ACEu, 0x1B34u, 0x1B44u, 0x1B6Bu, 0x1B6Cu, 0x1B6Du, 0x1B6Eu, 0x1B6Fu, 0x1B70u, 0x1B71u,
    0x1B72u, 0x1B73u, 0x1BAAu, 0x1BABu, 0x1BE6u, 0x1BF2u, 0x1BF3u, 0x1C37u, 0x1CD0u, 0x1CD1u, 0x1CD2u, 0x1CD4u,
    0x1CD5u, 0x1CD6u, 0x1CD7u, 0x1CD8u, 0x1CD9u, 0x1CDAu, 0x1CDBu, 0x1CDCu, 0x1CDDu, 0x1CDEu, 0x1CDFu, 0x1CE0u,
    0x1CE2u, 0x1CE3u, 0x1CE4u, 0x1CE5u, 0x1CE6u, 0x1CE7u, 0x1CE8u, 0x1CEDu, 0x1CF4u, 0x1CF8u, 0x1CF9u, 0x1DC0u,
    0x1DC1u, 0x1DC2u, 0x1DC3u, 0x1DC4u, 0x1DC5u, 0x1DC6u, 0x1DC7u, 0x1DC8u, 0x1DC9u, 0x1DCAu, 0x1DCBu, 0x1DCCu,
    0x1DCDu, 0x1DCEu, 0x1DCFu, 0x1DD0u, 0x1DD1u, 0x1DD2u, 0x1DD3u, 0x1DD4u, 0x1DD5u, 0x1DD6u, 0x1DD7u, 0x1DD8u,
    0x1DD9u, 0x1DDAu, 0x1DDBu, 0x1DDCu, 0x1DDDu, 0x1DDEu, 0x1DDFu, 0x1DE0u, 0x1DE1u, 0x1DE2u, 0x1DE3u, 0x1DE4u,
    0x1DE5u, 0x1DE6u, 0x1DE7u, 0x1DE8u, 0x1DE9u, 0x1DEAu, 0x1DEBu, 0x1DECu, 0x1DEDu, 0x1DEEu, 0x1DEFu, 0x1DF0u,
    0x1DF1u, 0x1DF2u, 0x1DF3u, 0x1DF4u, 0x1DF5u, 0x1DF6u, 0x1DF7u, 0x1DF8u, 0x1DF9u, 0x1DFAu, 0x1DFBu, 0x1DFCu,
    0x1DFDu, 0x1DFEu, 0x1DFFu, 0x20D0u, 0x20D1u, 0x20D2u, 0x20D3u, 0x20D4u, 0x20D5u, 0x20D6u, 0x20D7u, 0x20D8u,
    0x20D9u, 0x20DAu, 0x20DBu, 0x20DCu, 0x20E1u, 0x20E5u, 0x20E6u, 0x20E7u, 0x20E8u, 0x20E9u, 0x20EAu, 0x20EBu,
    0x20ECu, 0x20EDu, 0x20EEu, 0x20EFu, 0x20F0u, 0x2CEFu, 0x2CF0u, 0x2CF1u, 0x2D7Fu, 0x2DE0u, 0x2DE1u, 0x2DE2u,
    0x2DE3u, 0x2DE4u, 0x2DE5u, 0x2DE6u, 0x2DE7u, 0x2DE8u, 0x2DE9u, 0x2DEAu, 0x2DEBu, 0x2DECu, 0x2DEDu, 0x2DEEu,
    0x2DEFu, 0x2DF0u, 0x2DF1u, 0x2DF2u, 0x2DF3u, 0x2DF4u, 0x2DF5u, 0x2DF6u, 0x2DF7u, 0x2DF8u, 0x2DF9u, 0x2DFAu,
    0x2DFBu, 0x2DFCu, 0x2DFDu, 0x2DFEu, 0x2DFFu, 0x302Au, 0x302Bu, 0x302Cu, 0x302Du, 0x302Eu, 0x302Fu, 0x3099u,
    0x309Au, 0xA66Fu, 0xA674u, 0xA675u, 0xA676u, 0xA677u, 0xA678u, 0xA679u, 0xA67Au, 0xA67Bu, 0xA67Cu, 0xA67Du,
    0xA69Eu, 0xA69Fu, 0xA6F0u, 0xA6F1u, 0xA806u, 0xA82Cu, 0xA8C4u, 0xA8E0u, 0xA8E1u, 0xA8E2u, 0xA8E3u, 0xA8E4u,
    0xA8E5u, 0xA8E6u, 0xA8E7u, 0xA8E8u, 0xA8E9u, 0xA8EAu, 0xA8EBu, 0xA8ECu, 0xA8EDu, 0xA8EEu, 0xA8EFu, 0xA8F0u,
    0xA8F1u, 0xA92Bu, 0xA92Cu, 0xA92Du, 0xA953u, 0xA9B3u, 0xA9C0u, 0xAAB0u, 0xAAB2u, 0xAAB3u, 0xAAB4u, 0xAAB7u,
    0xAAB8u, 0xAABEu, 0xAABFu, 0xAAC1u, 0xAAF6u, 0xABEDu, 0xFB1Eu, 0xFE20u, 0xFE21u, 0xFE22u, 0xFE23u, 0xFE24u,
    0xFE25u, 0xFE26u, 0xFE27u, 0xFE28u, 0xFE29u, 0xFE2Au, 0xFE2Bu, 0xFE2Cu, 0xFE2Du, 0xFE2Eu, 0xFE2Fu
};

static const uint8_t k_st3_ccc_val[707] = {
    230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u,
    230u, 230u, 230u, 230u, 230u, 232u, 220u, 220u, 220u, 220u, 232u, 216u, 220u, 220u, 220u, 220u,
    220u, 202u, 202u, 220u, 220u, 220u, 220u, 202u, 202u, 220u, 220u, 220u, 220u, 220u, 220u, 220u,
    220u, 220u, 220u, 220u, 1u, 1u, 1u, 1u, 1u, 220u, 220u, 220u, 220u, 230u, 230u, 230u,
    230u, 230u, 230u, 230u, 230u, 240u, 230u, 220u, 220u, 220u, 230u, 230u, 230u, 220u, 220u, 230u,
    230u, 230u, 220u, 220u, 220u, 220u, 230u, 232u, 220u, 220u, 230u, 233u, 234u, 234u, 233u, 234u,
    234u, 233u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u,
    230u, 230u, 230u, 230u, 220u, 230u, 230u, 230u, 230u, 220u, 230u, 230u, 230u, 222u, 220u, 230u,
    230u, 230u, 230u, 230u, 230u, 220u, 220u, 220u, 220u, 220u, 220u, 230u, 230u, 220u, 230u, 230u,
    222u, 228u, 230u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u, 19u, 19u, 20u, 21u,
    22u, 23u, 24u, 25u, 230u, 220u, 18u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 30u,
    31u, 32u, 27u, 28u, 29u, 30u, 31u, 32u, 33u, 34u, 230u, 230u, 220u, 220u, 230u, 230u,
    230u, 230u, 230u, 220u, 230u, 230u, 220u, 35u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u,
    230u, 230u, 230u, 220u, 230u, 230u, 230u, 220u, 230u, 230u, 220u, 36u, 230u, 220u, 230u, 230u,
    220u, 230u, 230u, 220u, 220u, 220u, 230u, 220u, 220u, 230u, 220u, 230u, 230u, 230u, 220u, 230u,
    220u, 230u, 220u, 230u, 220u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 220u, 230u,
    220u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u,
    230u, 230u, 230u, 230u, 230u, 230u, 220u, 220u, 220u, 230u, 220u, 220u, 220u, 230u, 230u, 230u,
    230u, 230u, 230u, 230u, 230u, 230u, 220u, 220u, 220u, 220u, 220u, 230u, 230u, 230u, 230u, 230u,
    230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 220u, 230u, 230u, 220u, 230u, 230u, 220u,
    230u, 230u, 230u, 220u, 220u, 220u, 27u, 28u, 29u, 230u, 230u, 230u, 220u, 230u, 230u, 220u,
    220u, 230u, 230u, 230u, 230u, 230u, 7u, 9u, 230u, 220u, 230u, 230u, 7u, 9u, 230u, 7u,
    9u, 7u, 9u, 7u, 9u, 9u, 7u, 9u, 84u, 91u, 7u, 9u, 9u, 9u, 9u, 9u,
    103u, 103u, 9u, 107u, 107u, 107u, 107u, 118u, 118u, 9u, 122u, 122u, 122u, 122u, 220u, 220u,
    220u, 220u, 216u, 129u, 130u, 132u, 130u, 130u, 130u, 130u, 130u, 230u, 230u, 9u, 230u, 230u,
    220u, 7u, 9u, 9u, 220u, 230u, 230u, 230u, 9u, 9u, 9u, 9u, 230u, 228u, 222u, 230u,
    220u, 230u, 220u, 9u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 220u, 230u, 230u, 230u,
    230u, 230u, 220u, 220u, 220u, 220u, 220u, 220u, 230u, 230u, 220u, 220u, 220u, 230u, 230u, 220u,
    220u, 230u, 230u, 230u, 230u, 230u, 220u, 230u, 230u, 230u, 230u, 7u, 9u, 230u, 220u, 230u,
    230u, 230u, 230u, 230u, 230u, 230u, 9u, 9u, 7u, 9u, 9u, 7u, 230u, 230u, 230u, 1u,
    220u, 220u, 220u, 220u, 220u, 230u, 230u, 220u, 220u, 220u, 220u, 230u, 1u, 1u, 1u, 1u,
    1u, 1u, 1u, 220u, 230u, 230u, 230u, 230u, 230u, 220u, 230u, 230u, 230u, 230u, 230u, 230u,
    230u, 220u, 230u, 230u, 234u, 214u, 220u, 202u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u,
    230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u,
    230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 232u, 228u, 228u,
    220u, 218u, 230u, 233u, 220u, 230u, 220u, 230u, 230u, 1u, 1u, 230u, 230u, 230u, 230u, 1u,
    1u, 1u, 230u, 230u, 230u, 1u, 1u, 230u, 220u, 230u, 1u, 1u, 220u, 220u, 220u, 220u,
    230u, 230u, 230u, 230u, 9u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u,
    230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u,
    230u, 230u, 230u, 230u, 230u, 218u, 228u, 232u, 222u, 224u, 224u, 8u, 8u, 230u, 230u, 230u,
    230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 9u, 9u, 9u, 230u,
    230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 230u,
    230u, 220u, 220u, 220u, 9u, 7u, 9u, 230u, 230u, 230u, 220u, 230u, 230u, 230u, 230u, 230u,
    9u, 9u, 26u, 230u, 230u, 230u, 230u, 230u, 230u, 230u, 220u, 220u, 220u, 220u, 220u, 220u,
    220u, 230u, 230u
};

static uint8_t st3_unicode_ccc(uint32_t cp) {
    if (cp < 0x0300u || cp > 0xFFFFu) return 0u;
    size_t lo = 0u;
    size_t hi = sizeof(k_st3_ccc_cp) / sizeof(k_st3_ccc_cp[0]);
    const uint16_t key = (uint16_t)cp;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2u;
        if (k_st3_ccc_cp[mid] == key) return k_st3_ccc_val[mid];
        if (k_st3_ccc_cp[mid] < key) lo = mid + 1u;
        else hi = mid;
    }
    return 0u;
}

/* Complete Unicode BMP NFKD decomposition (algorithmic Hangul + binary-searched BMP table) */
static bool st3_nfkd_push_cp(st3_cp_vec_t *out, uint32_t cp) {
    if (cp >= 0xAC00u && cp <= 0xD7A3u) {
        const uint32_t s_idx = cp - 0xAC00u;
        const uint32_t l_idx = s_idx / 588u;
        const uint32_t v_idx = (s_idx % 588u) / 28u;
        const uint32_t t_idx = s_idx % 28u;
        if (!st3_cp_push(out, 0x1100u + l_idx)) return false;
        if (!st3_cp_push(out, 0x1161u + v_idx)) return false;
        if (t_idx > 0u && !st3_cp_push(out, 0x11A7u + t_idx)) return false;
        return true;
    }
    if (cp >= 0x00A0u && cp <= 0xFFFFu) {
        size_t lo = 0u;
        size_t hi = sizeof(k_st3_nfkd_cp) / sizeof(k_st3_nfkd_cp[0]);
        const uint16_t key = (uint16_t)cp;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2u;
            if (k_st3_nfkd_cp[mid] == key) {
                const uint32_t desc = k_st3_nfkd_desc[mid];
                const uint32_t off = desc >> 5;
                const uint32_t len = desc & 31u;
                for (uint32_t i = 0u; i < len; i++) {
                    if (!st3_cp_push(out, (uint32_t)k_st3_nfkd_pool[off + i])) return false;
                }
                return true;
            }
            if (k_st3_nfkd_cp[mid] < key) lo = mid + 1u;
            else hi = mid;
        }
    }
    return st3_cp_push(out, cp);
}

/* Unicode Canonical Ordering Algorithm: stable sort combining runs by CCC ascending */
static void st3_canonical_order(st3_cp_vec_t *v) {
    size_t i = 0u;
    while (i < v->len) {
        if (st3_unicode_ccc(v->data[i]) == 0u) {
            i++;
            continue;
        }
        size_t j = i;
        while (j < v->len && st3_unicode_ccc(v->data[j]) > 0u) j++;
        for (size_t a = i + 1u; a < j; a++) {
            const uint32_t cp = v->data[a];
            const uint8_t ccc = st3_unicode_ccc(cp);
            size_t b = a;
            while (b > i && st3_unicode_ccc(v->data[b - 1u]) > ccc) {
                v->data[b] = v->data[b - 1u];
                b--;
            }
            v->data[b] = cp;
        }
        i = j;
    }
}

static bool st3_is_whitespace_cp(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' ||
           c == '\v' || c == '\f' || c == 0x00A0u || c == 0x3000u ||
           (c >= 0x2000u && c <= 0x200Au);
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

int q4_tts_supertonic3_normalize_text(const char *utf8_in,
                                      const char *lang_opt,
                                      char *out_buf,
                                      size_t out_cap) {
    if (!utf8_in || !out_buf || out_cap < 8u) return Q4_AUD_ERR_ARG;
    const char *lang = (lang_opt && lang_opt[0]) ? lang_opt : "na";
    if (!q4_tts_supertonic3_is_lang_supported(lang)) return Q4_AUD_ERR_UNSUP;

    /* Pass 1: Full Unicode BMP NFKD decomposition + Canonical Combining Class ordering */
    st3_cp_vec_t nfkd = { NULL, 0u, 0u };
    const size_t in_len = strlen(utf8_in);
    size_t pos = 0u;
    while (pos < in_len) {
        uint32_t cp = 0u;
        size_t adv = st3_utf8_decode(utf8_in + pos, in_len - pos, &cp);
        if (adv == 0u) break;
        pos += adv;
        if (!st3_nfkd_push_cp(&nfkd, cp)) {
            free(nfkd.data);
            return Q4_AUD_ERR_OOM;
        }
    }
    st3_canonical_order(&nfkd);

    /* Pass 2: Emoji strip, Alif Wasla fold, symbol normalization, special strip, @ expansion */
    st3_cp_vec_t raw = { NULL, 0u, 0u };
    for (size_t i = 0u; i < nfkd.len; i++) {
        uint32_t c = nfkd.data[i];
        if (st3_is_emoji(c) || st3_is_special_strip(c)) continue;
        if (c == 0x0671u) c = 0x0627u; /* Colab L4 fix: Supertonic-3 maps U+0671 (Alif Wasla) to -1 (OOV); fold -> U+0627 (Alif) */
        else if (c == 0x2013u || c == 0x2011u || c == 0x2014u) c = '-';
        else if (c == '_' || c == '[' || c == ']' ||
                 c == '|' || c == '/' || c == '#' || c == 0x2192u || c == 0x2190u) c = ' ';
        else if (c == 0x201Cu || c == 0x201Du) c = '"';
        else if (c == 0x2018u || c == 0x2019u || c == '`') c = '\'';
        else if (c == '@') {
            if (!st3_cp_push_ascii(&raw, " at ")) { free(nfkd.data); free(raw.data); return Q4_AUD_ERR_OOM; }
            continue;
        }
        if (!st3_cp_push(&raw, c)) { free(nfkd.data); free(raw.data); return Q4_AUD_ERR_OOM; }
    }
    free(nfkd.data);

    /* Pass 3: Expand e.g., / i.e., collapse whitespace, strip space before punct, dedup quotes */
    st3_cp_vec_t exp = { NULL, 0u, 0u };
    for (size_t i = 0u; i < raw.len; i++) {
        if (i + 5u <= raw.len &&
            raw.data[i] == 'e' && raw.data[i + 1u] == '.' &&
            raw.data[i + 2u] == 'g' && raw.data[i + 3u] == '.' && raw.data[i + 4u] == ',') {
            if (!st3_cp_push_ascii(&exp, "for example, ")) {
                free(raw.data); free(exp.data); return Q4_AUD_ERR_OOM;
            }
            i += 4u;
            continue;
        }
        if (i + 5u <= raw.len &&
            raw.data[i] == 'i' && raw.data[i + 1u] == '.' &&
            raw.data[i + 2u] == 'e' && raw.data[i + 3u] == '.' && raw.data[i + 4u] == ',') {
            if (!st3_cp_push_ascii(&exp, "that is, ")) {
                free(raw.data); free(exp.data); return Q4_AUD_ERR_OOM;
            }
            i += 4u;
            continue;
        }
        uint32_t c = raw.data[i];
        if (st3_is_whitespace_cp(c)) c = ' ';
        if (c == ' ' && exp.len > 0u && exp.data[exp.len - 1u] == ' ') continue;
        if (!st3_cp_push(&exp, c)) {
            free(raw.data); free(exp.data); return Q4_AUD_ERR_OOM;
        }
    }
    free(raw.data);

    st3_cp_vec_t clean = { NULL, 0u, 0u };
    for (size_t i = 0u; i < exp.len; i++) {
        uint32_t c = exp.data[i];
        /* Strip space before , . ! ? ; : ' */
        if ((c == ',' || c == '.' || c == '!' || c == '?' || c == ';' || c == ':' || c == '\'') &&
            clean.len > 0u && clean.data[clean.len - 1u] == ' ') {
            clean.len--;
        }
        /* Collapse duplicate quotes */
        if ((c == '"' || c == '\'') && clean.len > 0u && clean.data[clean.len - 1u] == c) continue;
        /* Collapse any leading or adjacent spaces */
        if (c == ' ' && (clean.len == 0u || clean.data[clean.len - 1u] == ' ')) continue;
        if (!st3_cp_push(&clean, c)) {
            free(exp.data); free(clean.data); return Q4_AUD_ERR_OOM;
        }
    }
    free(exp.data);
    while (clean.len > 0u && clean.data[clean.len - 1u] == ' ') clean.len--;
    if (clean.len == 0u || !st3_is_ending_punct(clean.data[clean.len - 1u])) {
        if (!st3_cp_push(&clean, '.')) {
            free(clean.data); return Q4_AUD_ERR_OOM;
        }
    }

    /* Emit "<lang>" + UTF-8(clean) + "</lang>" */
    size_t wpos = 0u;
    int hlen = snprintf(out_buf, out_cap, "<%s>", lang);
    if (hlen < 0 || (size_t)hlen >= out_cap) {
        free(clean.data); return Q4_AUD_ERR_ARG;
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
    const size_t in_bytes = strlen(utf8_in);
    if (in_bytes > 65536u) return Q4_AUD_ERR_ARG;
    const size_t norm_cap = in_bytes * 16u + 64u;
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

static bool st3_validate_mat_finite(const uint8_t *base, uint32_t qtype,
                                    uint32_t rows, uint32_t cols) {
    const size_t rstride = st3_row_stride(qtype, cols);
    if (rstride == 0u) return false;
    if (qtype == Q4_AUD_QT_Q8_0_G32 || qtype == Q4_AUD_QT_Q4_0_G32) {
        const size_t bbytes = (qtype == Q4_AUD_QT_Q8_0_G32) ? Q4_AUD_Q8_BLOCK_BYTES : Q4_AUD_Q4_BLOCK_BYTES;
        const uint32_t nb = (cols + 31u) >> 5;
        for (uint32_t r = 0u; r < rows; r++) {
            const uint8_t *row = base + (size_t)r * rstride;
            for (uint32_t b = 0u; b < nb; b++) {
                uint16_t dh = 0u;
                memcpy(&dh, row + (size_t)b * bbytes, 2u);
                if ((dh & 0x7C00u) == 0x7C00u) return false; /* FP16 NaN or Inf scale */
            }
        }
        return true;
    }
    if (qtype == Q4_AUD_QT_F16) {
        for (uint32_t r = 0u; r < rows; r++) {
            const uint8_t *row = base + (size_t)r * rstride;
            for (uint32_t c = 0u; c < cols; c++) {
                uint16_t h = 0u;
                memcpy(&h, row + (size_t)c * 2u, 2u);
                if ((h & 0x7C00u) == 0x7C00u) return false;
            }
        }
        return true;
    }
    if (qtype == Q4_AUD_QT_BF16) {
        for (uint32_t r = 0u; r < rows; r++) {
            const uint8_t *row = base + (size_t)r * rstride;
            for (uint32_t c = 0u; c < cols; c++) {
                uint16_t b = 0u;
                memcpy(&b, row + (size_t)c * 2u, 2u);
                if ((b & 0x7F80u) == 0x7F80u) return false;
            }
        }
        return true;
    }
    if (qtype == Q4_AUD_QT_F32) {
        for (uint32_t r = 0u; r < rows; r++) {
            const uint8_t *row = base + (size_t)r * rstride;
            for (uint32_t c = 0u; c < cols; c++) {
                float f = 0.0f;
                memcpy(&f, row + (size_t)c * 4u, 4u);
                if (!isfinite(f)) return false;
            }
        }
        return true;
    }
    return false;
}

static bool st3_bind_mat(const q4_tts_st3_ctx_t *ctx, const char *name,
                         uint32_t exp_rows, uint32_t exp_cols, st3_mat_t *out) {
    const q4_audio_tensor_entry_t *te = st3_find_tensor(ctx, name);
    if (!te || te->n_dims != 2u || te->dims[0] != exp_rows || te->dims[1] != exp_cols) {
        return false;
    }
    const uint8_t *data = ctx->map_base + te->data_off;
    if (!st3_validate_mat_finite(data, te->qtype, exp_rows, exp_cols)) {
        return false;
    }
    out->data = data;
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
        ctx->ve_tattn_units > ST3_MAX_DIM ||
        (ctx->ve_tattn_units % ctx->ve_tattn_heads) != 0u ||
        ((ctx->ve_tattn_units / ctx->ve_tattn_heads) & 1u) != 0u) return false;
    if (ctx->ve_sattn_heads == 0u || ctx->ve_sattn_units == 0u ||
        ctx->ve_sattn_units > ST3_MAX_DIM ||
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

    {
        uint32_t meta_sr = hdr.sample_rate;
        if (st3_json_get_u32(mj, "sample_rate", &meta_sr) && meta_sr != hdr.sample_rate) {
            q4_tts_supertonic3_close(ctx);
            st3_set_err(err_buf, err_cap, "q4_tts_supertonic3_open: meta_json sample_rate mismatch vs header");
            return Q4_AUD_ERR_FORMAT;
        }
        ctx->sample_rate = hdr.sample_rate;
    }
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
    for (size_t i = 0u; i < n_pcm; i++) {
        if (!isfinite(pcm[i])) {
            free(pcm);
            return Q4_AUD_ERR_INTERNAL;
        }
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

#define ST3_MAX_TEXT_CHUNKS 256u

typedef struct st3_text_span_s {
    const char *ptr;
    size_t      len;
} st3_text_span_t;

static bool st3_is_sent_end_cp(uint32_t cp) {
    return cp == '.' || cp == '!' || cp == '?' || cp == ';' ||
           cp == 0x3002u || cp == 0xFF01u || cp == 0xFF1Fu || cp == 0x061Fu;
}

static bool st3_is_clause_sep_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
           cp == ',' || cp == 0x3001u || cp == 0x060Cu || cp == 0xFF0Cu;
}

/* Upstream-compatible text chunker (`max_len = 120` for ko/ja, `300` otherwise),
 * splitting on blank-line paragraphs then sentence/clause boundaries without breaking `<tag>`. */
static size_t st3_split_text_chunks(const char *utf8_text,
                                    const char *lang,
                                    st3_text_span_t *out_chunks,
                                    size_t max_chunks) {
    const size_t total_bytes = strlen(utf8_text);
    const size_t max_cps = (strcmp(lang, "ko") == 0 || strcmp(lang, "ja") == 0) ? 120u : 300u;

    /* Fast path: single chunk with no blank-line paragraph break & <= max_cps codepoints */
    bool has_para_break = (strstr(utf8_text, "\n\n") != NULL);
    if (!has_para_break) {
        size_t pos = 0u, cps = 0u;
        while (pos < total_bytes) {
            uint32_t cp = 0u;
            size_t adv = st3_utf8_decode(utf8_text + pos, total_bytes - pos, &cp);
            if (adv == 0u) break;
            pos += adv;
            cps++;
        }
        if (cps <= max_cps) {
            out_chunks[0].ptr = utf8_text;
            out_chunks[0].len = total_bytes;
            return 1u;
        }
    }

    size_t n_out = 0u;
    size_t p = 0u;
    while (p < total_bytes && n_out < max_chunks) {
        /* Trim leading whitespace */
        while (p < total_bytes && (utf8_text[p] == ' ' || utf8_text[p] == '\t' ||
                                   utf8_text[p] == '\r' || utf8_text[p] == '\n')) {
            p++;
        }
        if (p >= total_bytes) break;

        /* Find end of current paragraph (next "\n\n" or end of string) */
        const char *para_sep = strstr(utf8_text + p, "\n\n");
        size_t para_end = para_sep ? (size_t)(para_sep - utf8_text) : total_bytes;
        while (para_end > p && (utf8_text[para_end - 1u] == ' ' || utf8_text[para_end - 1u] == '\t' ||
                                utf8_text[para_end - 1u] == '\r' || utf8_text[para_end - 1u] == '\n')) {
            para_end--;
        }

        size_t cur = p;
        while (cur < para_end && n_out < max_chunks) {
            while (cur < para_end && (utf8_text[cur] == ' ' || utf8_text[cur] == '\t' ||
                                      utf8_text[cur] == '\r' || utf8_text[cur] == '\n')) {
                cur++;
            }
            if (cur >= para_end) break;

            size_t scan = cur;
            size_t cps = 0u;
            size_t last_sent_end = 0u;
            size_t last_clause_end = 0u;
            size_t last_safe_end = 0u;
            bool in_tag = false;

            while (scan < para_end && cps < max_cps) {
                uint32_t cp = 0u;
                size_t adv = st3_utf8_decode(utf8_text + scan, para_end - scan, &cp);
                if (adv == 0u) break;
                if (cp == '<') in_tag = true;
                scan += adv;
                cps++;
                if (cp == '>') in_tag = false;
                if (!in_tag) {
                    last_safe_end = scan;
                    if (st3_is_sent_end_cp(cp)) last_sent_end = scan;
                    else if (st3_is_clause_sep_cp(cp)) last_clause_end = scan;
                }
            }

            size_t cut = scan;
            if (scan < para_end) {
                if (last_sent_end > cur) cut = last_sent_end;
                else if (last_clause_end > cur) cut = last_clause_end;
                else if (last_safe_end > cur) cut = last_safe_end;
            }
            size_t end_trim = cut;
            while (end_trim > cur && (utf8_text[end_trim - 1u] == ' ' || utf8_text[end_trim - 1u] == '\t' ||
                                      utf8_text[end_trim - 1u] == '\r' || utf8_text[end_trim - 1u] == '\n')) {
                end_trim--;
            }
            if (end_trim > cur) {
                out_chunks[n_out].ptr = utf8_text + cur;
                out_chunks[n_out].len = end_trim - cur;
                n_out++;
            }
            cur = (cut > cur) ? cut : para_end;
        }
        p = para_sep ? (size_t)(para_sep - utf8_text) + 2u : total_bytes;
    }

    if (n_out == 0u) {
        out_chunks[0].ptr = utf8_text;
        out_chunks[0].len = total_bytes;
        return 1u;
    }
    return n_out;
}

static int st3_synth_one_chunk_f32(q4_tts_st3_ctx_t *ctx,
                                   const char *chunk_utf8,
                                   const char *lang,
                                   const st3_voice_t *voice,
                                   float speed,
                                   uint32_t steps,
                                   uint64_t seed,
                                   float **out_pcm,
                                   size_t *out_n,
                                   uint32_t *out_t_lat) {
    uint32_t *ids = (uint32_t *)malloc(ST3_MAX_TEXT_IDS * sizeof(uint32_t));
    if (!ids) return Q4_AUD_ERR_OOM;
    size_t n_ids = 0u;
    int rc = q4_tts_supertonic3_encode_text(ctx, chunk_utf8, lang, ids, ST3_MAX_TEXT_IDS, &n_ids);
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

    st3_fill_randn(z0, (size_t)t_lat * c_lat, seed);
    rc = st3_run_text_encoder(ctx, ids, n_ids, voice, text_emb);
    if (rc == Q4_AUD_OK) {
        rc = st3_run_vector_estimator(ctx, z0, t_lat, text_emb, (uint32_t)n_ids, voice, steps);
    }
    if (rc == Q4_AUD_OK) {
        rc = st3_run_vocoder(ctx, z0, t_lat, out_pcm, out_n);
    }
    free(ids);
    free(z0);
    free(text_emb);
    if (rc == Q4_AUD_OK && out_t_lat) *out_t_lat = t_lat;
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

    const char *lang = (p.lang && p.lang[0]) ? p.lang : "na";
    if (!q4_tts_supertonic3_is_lang_supported(lang)) return Q4_AUD_ERR_UNSUP;
    if (!isfinite(p.speed)) return Q4_AUD_ERR_ARG;
    const float speed = (p.speed > 0.0f) ? p.speed : ctx->default_speed;
    if (speed < Q4_ST3_MIN_SPEED || speed > Q4_ST3_MAX_SPEED) return Q4_AUD_ERR_ARG;
    if (!isfinite(p.silence_sec) || p.silence_sec > 10.0f) return Q4_AUD_ERR_ARG;
    const float silence_sec = (p.silence_sec < 0.0f) ? Q4_ST3_DEFAULT_SILENCE_S : p.silence_sec;
    const uint32_t steps = (p.steps > 0u) ? p.steps : ctx->default_steps;
    if (steps == 0u || steps > Q4_ST3_MAX_STEPS) return Q4_AUD_ERR_ARG;
    const st3_voice_t *voice = st3_select_voice(ctx, p.voice);
    if (!voice) return Q4_AUD_ERR_NOTFOUND;
    const uint32_t target_sr = (p.target_sample_rate > 0u) ? p.target_sample_rate : ctx->sample_rate;
    if (target_sr < 8000u || target_sr > 192000u) return Q4_AUD_ERR_ARG;

    atomic_store_explicit(&ctx->abort_requested, false, memory_order_release);
    const uint64_t t0_ns = st3_now_ns();

    st3_text_span_t chunks[ST3_MAX_TEXT_CHUNKS];
    const size_t n_chunks = st3_split_text_chunks(utf8_text, lang, chunks, ST3_MAX_TEXT_CHUNKS);
    const size_t silence_samples = (size_t)llround((double)silence_sec * (double)ctx->sample_rate);

    float *native_pcm = NULL;
    size_t native_n = 0u;
    uint32_t total_t_lat = 0u;
    int rc = Q4_AUD_OK;

    if (n_chunks == 1u) {
        rc = st3_synth_one_chunk_f32(ctx, utf8_text, lang, voice, speed, steps, p.seed,
                                     &native_pcm, &native_n, &total_t_lat);
    } else {
        const uint64_t base_seed = (p.seed != 0ULL) ? p.seed : ST3_DEFAULT_SEED;
        for (size_t ci = 0u; ci < n_chunks && rc == Q4_AUD_OK; ci++) {
            if (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
                rc = Q4_AUD_ERR_ABORT;
                break;
            }
            char *chunk_str = (char *)malloc(chunks[ci].len + 1u);
            if (!chunk_str) { rc = Q4_AUD_ERR_OOM; break; }
            memcpy(chunk_str, chunks[ci].ptr, chunks[ci].len);
            chunk_str[chunks[ci].len] = '\0';

            float *c_pcm = NULL;
            size_t c_n = 0u;
            uint32_t c_tlat = 0u;
            const uint64_t c_seed = (ci == 0u) ? p.seed : (base_seed + (uint64_t)ci * 0x9E3779B97F4A7C15ULL);
            rc = st3_synth_one_chunk_f32(ctx, chunk_str, lang, voice, speed, steps, c_seed,
                                         &c_pcm, &c_n, &c_tlat);
            free(chunk_str);
            if (rc != Q4_AUD_OK) {
                free(c_pcm);
                break;
            }
            total_t_lat += c_tlat;
            const size_t gap = (ci > 0u) ? silence_samples : 0u;
            if (gap > SIZE_MAX - native_n || c_n > SIZE_MAX - (native_n + gap)) {
                free(c_pcm);
                rc = Q4_AUD_ERR_OOM;
                break;
            }
            const size_t new_n = native_n + gap + c_n;
            size_t new_bytes = 0u;
            if (!st3_mul_size(new_n, sizeof(float), &new_bytes)) {
                free(c_pcm);
                rc = Q4_AUD_ERR_OOM;
                break;
            }
            float *grown = (float *)realloc(native_pcm, new_bytes);
            if (!grown) {
                free(c_pcm);
                rc = Q4_AUD_ERR_OOM;
                break;
            }
            native_pcm = grown;
            if (gap > 0u) {
                memset(native_pcm + native_n, 0, gap * sizeof(float));
                native_n += gap;
            }
            if (c_n > 0u) {
                memcpy(native_pcm + native_n, c_pcm, c_n * sizeof(float));
                native_n += c_n;
            }
            free(c_pcm);
        }
    }

    if (rc != Q4_AUD_OK) {
        free(native_pcm);
        return rc;
    }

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
        out_stats->n_frames = total_t_lat * ctx->chunk_compress_factor;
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

static int st3_stream_emit_pcm16(q4_tts_st3_ctx_t *ctx,
                                 const int16_t *pcm16,
                                 size_t n_samp,
                                 uint32_t sr,
                                 size_t chunk_sz,
                                 int16_t *pending,
                                 size_t *pending_len,
                                 bool flush_final,
                                 q4_pcm_chunk_cb_t cb,
                                 void *user,
                                 size_t *total_emitted) {
    size_t off = 0u;
    if (*pending_len > 0u && n_samp > 0u) {
        const size_t need = chunk_sz - *pending_len;
        const size_t take = (n_samp < need) ? n_samp : need;
        memcpy(pending + *pending_len, pcm16, take * sizeof(int16_t));
        *pending_len += take;
        off += take;
        if (*pending_len == chunk_sz) {
            if (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
                return Q4_AUD_ERR_ABORT;
            }
            const bool is_final = flush_final && (off >= n_samp);
            if (!cb(pending, chunk_sz, sr, is_final, user)) {
                return Q4_AUD_ERR_ABORT;
            }
            *total_emitted += chunk_sz;
            *pending_len = 0u;
        }
    }
    while (off + chunk_sz <= n_samp) {
        if (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
            return Q4_AUD_ERR_ABORT;
        }
        const bool is_final = flush_final && (off + chunk_sz >= n_samp);
        if (!cb(pcm16 + off, chunk_sz, sr, is_final, user)) {
            return Q4_AUD_ERR_ABORT;
        }
        *total_emitted += chunk_sz;
        off += chunk_sz;
    }
    if (off < n_samp) {
        const size_t rem = n_samp - off;
        memcpy(pending + *pending_len, pcm16 + off, rem * sizeof(int16_t));
        *pending_len += rem;
    }
    if (flush_final && *pending_len > 0u) {
        if (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
            return Q4_AUD_ERR_ABORT;
        }
        if (!cb(pending, *pending_len, sr, true, user)) {
            return Q4_AUD_ERR_ABORT;
        }
        *total_emitted += *pending_len;
        *pending_len = 0u;
    }
    return Q4_AUD_OK;
}

int q4_tts_supertonic3_synthesize_stream(q4_tts_st3_ctx_t *ctx,
                                         const char *utf8_text,
                                         const q4_tts_st3_params_t *params_opt,
                                         q4_pcm_chunk_cb_t cb,
                                         void *user,
                                         q4_tts_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!ctx || !utf8_text || !cb) return Q4_AUD_ERR_ARG;

    q4_tts_st3_params_t p;
    if (params_opt) p = *params_opt;
    else q4_tts_supertonic3_default_params(&p);

    const char *lang = (p.lang && p.lang[0]) ? p.lang : "na";
    if (!q4_tts_supertonic3_is_lang_supported(lang)) return Q4_AUD_ERR_UNSUP;
    if (!isfinite(p.speed)) return Q4_AUD_ERR_ARG;
    const float speed = (p.speed > 0.0f) ? p.speed : ctx->default_speed;
    if (speed < Q4_ST3_MIN_SPEED || speed > Q4_ST3_MAX_SPEED) return Q4_AUD_ERR_ARG;
    if (!isfinite(p.silence_sec) || p.silence_sec > 10.0f) return Q4_AUD_ERR_ARG;
    const float silence_sec = (p.silence_sec < 0.0f) ? Q4_ST3_DEFAULT_SILENCE_S : p.silence_sec;
    const uint32_t steps = (p.steps > 0u) ? p.steps : ctx->default_steps;
    if (steps == 0u || steps > Q4_ST3_MAX_STEPS) return Q4_AUD_ERR_ARG;
    const st3_voice_t *voice = st3_select_voice(ctx, p.voice);
    if (!voice) return Q4_AUD_ERR_NOTFOUND;
    const uint32_t target_sr = (p.target_sample_rate > 0u) ? p.target_sample_rate : ctx->sample_rate;
    if (target_sr < 8000u || target_sr > 192000u) return Q4_AUD_ERR_ARG;

    st3_text_span_t chunks[ST3_MAX_TEXT_CHUNKS];
    const size_t n_chunks = st3_split_text_chunks(utf8_text, lang, chunks, ST3_MAX_TEXT_CHUNKS);
    const size_t chunk_sz = (target_sr >= 50u) ? (size_t)(target_sr / 50u) : 1u;

    /* Single-chunk fast path: 0-ULP bit-identical to synthesize_pcm16 + 50 Hz emit */
    if (n_chunks <= 1u) {
        int16_t *pcm16 = NULL;
        size_t n_samp = 0u;
        uint32_t sr = 0u;
        int rc = q4_tts_supertonic3_synthesize_pcm16(ctx, utf8_text, params_opt, &pcm16, &n_samp, &sr, out_stats);
        if (rc != Q4_AUD_OK) return rc;
        size_t off = 0u;
        while (off < n_samp) {
            if (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
                rc = Q4_AUD_ERR_ABORT;
                break;
            }
            const size_t take = (n_samp - off < chunk_sz) ? (n_samp - off) : chunk_sz;
            const bool is_final = (off + take >= n_samp);
            if (!cb(pcm16 + off, take, sr, is_final, user)) {
                rc = Q4_AUD_ERR_ABORT;
                break;
            }
            off += take;
        }
        free(pcm16);
        return rc;
    }

    /* Multi-chunk low-TTFA streaming: synthesize & stream each text chunk incrementally,
     * checking lock-free atomic barge-in abort every ODE step, vocoder layer & 20 ms PCM chunk. */
    atomic_store_explicit(&ctx->abort_requested, false, memory_order_release);
    const uint64_t t0_ns = st3_now_ns();
    const uint64_t base_seed = (p.seed != 0ULL) ? p.seed : ST3_DEFAULT_SEED;
    const size_t silence_samples = (size_t)llround((double)silence_sec * (double)target_sr);

    int16_t *pending = (int16_t *)malloc(chunk_sz * sizeof(int16_t));
    if (!pending) return Q4_AUD_ERR_OOM;
    size_t pending_len = 0u;
    size_t total_emitted = 0u;
    uint32_t total_t_lat = 0u;
    int rc = Q4_AUD_OK;

    for (size_t ci = 0u; ci < n_chunks && rc == Q4_AUD_OK; ci++) {
        if (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
            rc = Q4_AUD_ERR_ABORT;
            break;
        }
        char *chunk_str = (char *)malloc(chunks[ci].len + 1u);
        if (!chunk_str) { rc = Q4_AUD_ERR_OOM; break; }
        memcpy(chunk_str, chunks[ci].ptr, chunks[ci].len);
        chunk_str[chunks[ci].len] = '\0';

        float *c_pcm = NULL;
        size_t c_n = 0u;
        uint32_t c_tlat = 0u;
        const uint64_t c_seed = (ci == 0u) ? p.seed : (base_seed + (uint64_t)ci * 0x9E3779B97F4A7C15ULL);
        rc = st3_synth_one_chunk_f32(ctx, chunk_str, lang, voice, speed, steps, c_seed,
                                     &c_pcm, &c_n, &c_tlat);
        free(chunk_str);
        if (rc != Q4_AUD_OK) {
            free(c_pcm);
            break;
        }
        total_t_lat += c_tlat;

        float *f_emit = c_pcm;
        size_t n_emit = c_n;
        if (target_sr != ctx->sample_rate) {
            rc = st3_resample_f32(c_pcm, c_n, ctx->sample_rate, target_sr, &f_emit, &n_emit);
            free(c_pcm);
            if (rc != Q4_AUD_OK) break;
        }

        if (ci > 0u && silence_samples > 0u) {
            int16_t *zeros = (int16_t *)calloc(silence_samples, sizeof(int16_t));
            if (!zeros) { free(f_emit); rc = Q4_AUD_ERR_OOM; break; }
            rc = st3_stream_emit_pcm16(ctx, zeros, silence_samples, target_sr, chunk_sz,
                                       pending, &pending_len, false, cb, user, &total_emitted);
            free(zeros);
            if (rc != Q4_AUD_OK) { free(f_emit); break; }
        }

        int16_t *pcm16 = (int16_t *)malloc(n_emit * sizeof(int16_t));
        if (!pcm16) { free(f_emit); rc = Q4_AUD_ERR_OOM; break; }
        for (size_t i = 0u; i < n_emit; i++) pcm16[i] = st3_f32_to_pcm16(f_emit[i]);
        free(f_emit);

        const bool is_last_text = (ci + 1u == n_chunks);
        rc = st3_stream_emit_pcm16(ctx, pcm16, n_emit, target_sr, chunk_sz,
                                   pending, &pending_len, is_last_text, cb, user, &total_emitted);
        free(pcm16);
    }

    free(pending);
    if (out_stats) {
        const double elapsed_ms = (double)(st3_now_ns() - t0_ns) * 1e-6;
        const double audio_sec  = (double)total_emitted / (double)target_sr;
        out_stats->audio_sec    = audio_sec;
        out_stats->elapsed_ms   = elapsed_ms;
        out_stats->rtf          = (audio_sec > 0.0) ? ((elapsed_ms * 1e-3) / audio_sec) : 0.0;
        out_stats->n_frames     = total_t_lat * ctx->chunk_compress_factor;
        out_stats->n_steps      = steps;
        out_stats->sample_rate  = target_sr;
    }
    return rc;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
