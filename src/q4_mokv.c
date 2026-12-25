/* SPDX-License-Identifier: Apache-2.0 */
/*
 * q4_mokv.c - Unified Split-KV MoKV (Mixture of KV) Host C11 Implementation
 *
 * Clean-room, zero-external-dependency ISO C11 implementation adapted from
 * yoroxi-lab/yoroxi-mokv v0.3.1 (MIT License, Isao Shibuya & yoroxi-lab,
 * DOI: 10.5281/zenodo.25616974) for Harmony's 10-layer QSA KV cache.
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_mokv.h"
#include "q4_ipc.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#ifndef Q4_KV_FMT_FP16
#define Q4_KV_FMT_FP16     0u
#define Q4_KV_FMT_INT8_SYM 1u
#define Q4_KV_FMT_BF16     2u
#define Q4_KV_FMT_K8V4_G64 3u
#endif

/* =========================================================================
 * 0. Low-Level Helpers (Overflow-Safe Math, LE Wire I/O, FP16, SHA-256, CRC32)
 * ========================================================================= */

static inline bool mokv_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool mokv_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline uint16_t mokv_rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline void mokv_wr_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline uint32_t mokv_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline void mokv_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint64_t mokv_rd_u64_le(const uint8_t *p) {
    return (uint64_t)mokv_rd_u32_le(p) | ((uint64_t)mokv_rd_u32_le(p + 4u) << 32);
}

static inline void mokv_wr_u64_le(uint8_t *p, uint64_t v) {
    mokv_wr_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    mokv_wr_u32_le(p + 4u, (uint32_t)(v >> 32));
}

static inline float mokv_finite_f32(float x) {
    return isfinite(x) ? x : 0.0f;
}

static inline int32_t mokv_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline int32_t mokv_round_ties_to_even_clamp(float x, int32_t lo, int32_t hi) {
    if (!isfinite(x)) return 0;
    if (x <= (float)lo) return lo;
    if (x >= (float)hi) return hi;
    /* Portable IEEE round-half-to-even (matches numpy.rint regardless of FE_* mode) */
    float fl = floorf(x);
    float diff = x - fl;
    int32_t r = (int32_t)fl;
    if (diff > 0.5f) {
        r += 1;
    } else if (diff == 0.5f && ((r & 1) != 0)) {
        r += 1;
    }
    return mokv_clamp_i32(r, lo, hi);
}

static inline int32_t mokv_round_away_clamp(float x, int32_t lo, int32_t hi) {
    if (!isfinite(x)) return 0;
    if (x <= (float)lo) return lo;
    if (x >= (float)hi) return hi;
    return mokv_clamp_i32((int32_t)lrintf(x), lo, hi);
}

/* Exact IEEE-754 binary16 <-> binary32 (non-FTZ, preserves subnormals, RNE) */
static float mokv_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    uint32_t u = 0u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (man << 13);
    } else if (exp5 == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            uint32_t scale_u = 0x33800000u; /* 2^-24 exact */
            float scale_f = 0.0f;
            memcpy(&scale_f, &scale_u, sizeof(scale_f));
            float mag = (float)man * scale_f;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t mokv_f32_to_f16(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t        exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? ((mant >> 13) | 1u) : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t rb = 1u << (shift - 1u);
        uint32_t m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > rb || (rem == rb && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x0400u) {
            m = 0u;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

/* Self-contained FIPS 180-4 SHA-256 (0 external link deps) */
typedef struct mokv_sha256_ctx {
    uint32_t st[8];
    uint64_t total_len;
    uint8_t  buf[64];
    uint32_t buf_len;
} mokv_sha256_ctx_t;

static const uint32_t kMokvSha256K[64] = {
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

static inline uint32_t mokv_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void mokv_sha256_transform(mokv_sha256_ctx_t *ctx, const uint8_t blk[64]) {
    uint32_t w[64];
    for (uint32_t i = 0u; i < 16u; i++) {
        w[i] = ((uint32_t)blk[i * 4u + 0u] << 24)
             | ((uint32_t)blk[i * 4u + 1u] << 16)
             | ((uint32_t)blk[i * 4u + 2u] << 8)
             | ((uint32_t)blk[i * 4u + 3u]);
    }
    for (uint32_t i = 16u; i < 64u; i++) {
        uint32_t s0 = mokv_rotr32(w[i - 15u], 7u) ^ mokv_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
        uint32_t s1 = mokv_rotr32(w[i - 2u], 17u) ^ mokv_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = ctx->st[0], b = ctx->st[1], c = ctx->st[2], d = ctx->st[3];
    uint32_t e = ctx->st[4], f = ctx->st[5], g = ctx->st[6], h = ctx->st[7];
    for (uint32_t i = 0u; i < 64u; i++) {
        uint32_t S1 = mokv_rotr32(e, 6u) ^ mokv_rotr32(e, 11u) ^ mokv_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + kMokvSha256K[i] + w[i];
        uint32_t S0 = mokv_rotr32(a, 2u) ^ mokv_rotr32(a, 13u) ^ mokv_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->st[0] += a; ctx->st[1] += b; ctx->st[2] += c; ctx->st[3] += d;
    ctx->st[4] += e; ctx->st[5] += f; ctx->st[6] += g; ctx->st[7] += h;
}

static void mokv_sha256_init(mokv_sha256_ctx_t *ctx) {
    ctx->st[0] = 0x6a09e667u; ctx->st[1] = 0xbb67ae85u;
    ctx->st[2] = 0x3c6ef372u; ctx->st[3] = 0xa54ff53au;
    ctx->st[4] = 0x510e527fu; ctx->st[5] = 0x9b05688cu;
    ctx->st[6] = 0x1f83d9abu; ctx->st[7] = 0x5be0cd19u;
    ctx->total_len = 0ULL;
    ctx->buf_len = 0u;
}

static void mokv_sha256_update(mokv_sha256_ctx_t *ctx, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    if (!p || len == 0u) return;
    ctx->total_len += (uint64_t)len;
    if (ctx->buf_len > 0u) {
        size_t take = 64u - ctx->buf_len;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buf_len, p, take);
        ctx->buf_len += (uint32_t)take;
        p += take;
        len -= take;
        if (ctx->buf_len == 64u) {
            mokv_sha256_transform(ctx, ctx->buf);
            ctx->buf_len = 0u;
        }
    }
    while (len >= 64u) {
        mokv_sha256_transform(ctx, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0u) {
        memcpy(ctx->buf, p, len);
        ctx->buf_len = (uint32_t)len;
    }
}

static void mokv_sha256_final(const mokv_sha256_ctx_t *in_ctx, uint8_t out[32]) {
    mokv_sha256_ctx_t ctx = *in_ctx;
    uint64_t bit_len = ctx.total_len * 8ULL;
    ctx.buf[ctx.buf_len++] = 0x80u;
    if (ctx.buf_len > 56u) {
        memset(ctx.buf + ctx.buf_len, 0, 64u - ctx.buf_len);
        mokv_sha256_transform(&ctx, ctx.buf);
        ctx.buf_len = 0u;
    }
    memset(ctx.buf + ctx.buf_len, 0, 56u - ctx.buf_len);
    for (uint32_t i = 0u; i < 8u; i++) {
        ctx.buf[56u + i] = (uint8_t)(bit_len >> (56u - i * 8u));
    }
    mokv_sha256_transform(&ctx, ctx.buf);
    for (uint32_t i = 0u; i < 8u; i++) {
        out[i * 4u + 0u] = (uint8_t)(ctx.st[i] >> 24);
        out[i * 4u + 1u] = (uint8_t)(ctx.st[i] >> 16);
        out[i * 4u + 2u] = (uint8_t)(ctx.st[i] >> 8);
        out[i * 4u + 3u] = (uint8_t)(ctx.st[i] & 0xFFu);
    }
}

static void mokv_bytes_to_hex(const uint8_t *in, size_t n, char *out_hex) {
    static const char kHex[17] = "0123456789abcdef";
    for (size_t i = 0u; i < n; i++) {
        out_hex[i * 2u + 0u] = kHex[(in[i] >> 4) & 0x0Fu];
        out_hex[i * 2u + 1u] = kHex[in[i] & 0x0Fu];
    }
    out_hex[n * 2u] = '\0';
}

/* Standard IEEE 802.3 CRC32 (matches Python zlib.crc32 bit-for-bit) */
static uint32_t mokv_crc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static uint64_t mokv_fnv1a_64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t mokv_fnv1a_u32(const uint32_t *arr, size_t count) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < count; i++) {
        uint32_t v = arr[i];
        h ^= (uint64_t)(v & 0xFFu);         h *= 1099511628211ULL;
        h ^= (uint64_t)((v >> 8)  & 0xFFu); h *= 1099511628211ULL;
        h ^= (uint64_t)((v >> 16) & 0xFFu); h *= 1099511628211ULL;
        h ^= (uint64_t)((v >> 24) & 0xFFu); h *= 1099511628211ULL;
    }
    return h;
}

/* =========================================================================
 * Public Metadata & RAM Tier Presets
 * ========================================================================= */

const char *q4_mokv_quant_name(q4_mokv_quant_t qt) {
    switch (qt) {
        case Q4_MOKV_QT_FP16:         return "fp16";
        case Q4_MOKV_QT_INT8_PER_ROW: return "int8";
        case Q4_MOKV_QT_INT4_G32:     return "int4";
        case Q4_MOKV_QT_K8V4_G64:     return "k8v4";
        default:                      return "unknown";
    }
}

static bool mokv_streq_ci(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++;
        b++;
    }
    return (*a == '\0' && *b == '\0');
}

bool q4_mokv_parse_quant(const char *name, q4_mokv_quant_t *out_qt) {
    if (!name || !out_qt) return false;
    while (*name && isspace((unsigned char)*name)) name++;
    size_t len = strlen(name);
    while (len > 0u && isspace((unsigned char)name[len - 1u])) len--;
    if (len == 0u || len >= 32u) return false;
    char tmp[32];
    memcpy(tmp, name, len);
    tmp[len] = '\0';
    if (mokv_streq_ci(tmp, "fp16") || mokv_streq_ci(tmp, "f16")) {
        *out_qt = Q4_MOKV_QT_FP16;
        return true;
    }
    if (mokv_streq_ci(tmp, "int8") || mokv_streq_ci(tmp, "q8") ||
        mokv_streq_ci(tmp, "int8_per_row")) {
        *out_qt = Q4_MOKV_QT_INT8_PER_ROW;
        return true;
    }
    if (mokv_streq_ci(tmp, "int4") || mokv_streq_ci(tmp, "q4") ||
        mokv_streq_ci(tmp, "int4_g32")) {
        *out_qt = Q4_MOKV_QT_INT4_G32;
        return true;
    }
    if (mokv_streq_ci(tmp, "k8v4") || mokv_streq_ci(tmp, "k8v4_g64")) {
        *out_qt = Q4_MOKV_QT_K8V4_G64;
        return true;
    }
    return false;
}

void q4_mokv_tier_budget_for_ram(q4_mokv_ram_tier_t tier, q4_mokv_tier_budget_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->lazy_alloc = true;
    switch (tier) {
        case Q4_MOKV_TIER_8GB:
            out->kv_capacity_toks = 512u;
            out->top_k            = 1u;
            out->lru_max_bytes    = 4ULL * 1024ULL * 1024ULL;
            break;
        case Q4_MOKV_TIER_12GB:
            out->kv_capacity_toks = 1024u;
            out->top_k            = 2u;
            out->lru_max_bytes    = 8ULL * 1024ULL * 1024ULL;
            break;
        case Q4_MOKV_TIER_16GB:
        default:
            out->kv_capacity_toks = 1024u;
            out->top_k            = 2u;
            out->lru_max_bytes    = 16ULL * 1024ULL * 1024ULL;
            break;
    }
    /* 10 QSA layers x capacity x 800 B/tok (512 K8 + 256 V4 + 32 S16) */
    out->bank_k8v4_bytes = (uint64_t)Q4_MOKV_QWEN4_QSA_LAYERS *
                           (uint64_t)out->kv_capacity_toks * 800ULL;
}

/* =========================================================================
 * 1. Binary Format YRNKV002 v2 Codec & Model Binding
 * ========================================================================= */

static bool mokv_quant_valid(uint32_t qt) {
    return qt == (uint32_t)Q4_MOKV_QT_FP16 ||
           qt == (uint32_t)Q4_MOKV_QT_INT8_PER_ROW ||
           qt == (uint32_t)Q4_MOKV_QT_INT4_G32 ||
           qt == (uint32_t)Q4_MOKV_QT_K8V4_G64;
}

int q4_mokv_compute_model_identify(const char *model_family,
                                   const char *weight_identity,
                                   const char *layout_tag,
                                   const uint32_t *kv_layer_ids,
                                   uint32_t n_layers,
                                   q4_mokv_quant_t quant_format,
                                   uint8_t out_digest[Q4_MOKV_MODEL_ID_BYTES],
                                   char out_hex[Q4_MOKV_MODEL_ID_HEX_LEN + 1u]) {
    if (!model_family || !weight_identity || !layout_tag || !out_digest) return -1;
    if (n_layers > 0u && !kv_layer_ids) return -1;
    if (!mokv_quant_valid((uint32_t)quant_format)) return -1;

    mokv_sha256_ctx_t sha;
    mokv_sha256_init(&sha);
    mokv_sha256_update(&sha, model_family, strlen(model_family));
    mokv_sha256_update(&sha, "|", 1u);
    mokv_sha256_update(&sha, weight_identity, strlen(weight_identity));
    mokv_sha256_update(&sha, "|", 1u);
    mokv_sha256_update(&sha, layout_tag, strlen(layout_tag));
    mokv_sha256_update(&sha, "|", 1u);
    const char *qname = q4_mokv_quant_name(quant_format);
    mokv_sha256_update(&sha, qname, strlen(qname));
    mokv_sha256_update(&sha, "|", 1u);
    char num[16];
    for (uint32_t i = 0u; i < n_layers; i++) {
        if (i > 0u) mokv_sha256_update(&sha, ",", 1u);
        int n = snprintf(num, sizeof(num), "%u", kv_layer_ids[i]);
        if (n <= 0 || (size_t)n >= sizeof(num)) return -1;
        mokv_sha256_update(&sha, num, (size_t)n);
    }
    mokv_sha256_final(&sha, out_digest);
    if (out_hex) mokv_bytes_to_hex(out_digest, Q4_MOKV_MODEL_ID_BYTES, out_hex);
    return 0;
}

int q4_mokv_tensor_quant_bytes(uint32_t n_heads,
                               uint32_t seq_len,
                               uint32_t head_dim,
                               q4_mokv_quant_t qt,
                               bool is_value,
                               uint64_t *out_bytes) {
    if (!out_bytes) return -1;
    *out_bytes = 0ULL;
    if (!mokv_quant_valid((uint32_t)qt)) return -1;
    if (n_heads == 0u || n_heads > Q4_MOKV_MAX_HEADS ||
        head_dim == 0u || head_dim > Q4_MOKV_MAX_HEAD_DIM ||
        seq_len > Q4_MOKV_MAX_SEQ_LEN) {
        return -1;
    }
    if (qt == Q4_MOKV_QT_INT4_G32 && (head_dim % 32u) != 0u) return -1;
    if (qt == Q4_MOKV_QT_K8V4_G64 && (head_dim % 64u) != 0u) return -1;
    if (seq_len == 0u) return 0;

    uint64_t n_rows = 0ULL, total = 0ULL;
    if (!mokv_mul_u64(n_heads, seq_len, &n_rows) ||
        !mokv_mul_u64(n_rows, head_dim, &total)) {
        return -1;
    }

    if (qt == Q4_MOKV_QT_FP16) {
        return mokv_mul_u64(total, 2ULL, out_bytes) ? 0 : -1;
    }
    if (qt == Q4_MOKV_QT_INT8_PER_ROW) {
        uint64_t sb = 0ULL;
        if (!mokv_mul_u64(n_rows, 2ULL, &sb)) return -1;
        return mokv_add_u64(sb, total, out_bytes) ? 0 : -1;
    }
    if (qt == Q4_MOKV_QT_INT4_G32) {
        uint64_t sb = (total / 32ULL) * 2ULL;
        uint64_t pb = total / 2ULL;
        return mokv_add_u64(sb, pb, out_bytes) ? 0 : -1;
    }
    /* Q4_MOKV_QT_K8V4_G64 */
    uint64_t sb = (total / 64ULL) * 2ULL;
    uint64_t pb = is_value ? (total / 2ULL) : total;
    return mokv_add_u64(sb, pb, out_bytes) ? 0 : -1;
}

void q4_mokv_snapshot_free(q4_mokv_snapshot_t *snap) {
    if (!snap) return;
    free(snap->key_matrix);
    if (snap->layers) {
        for (uint32_t i = 0u; i < snap->n_layers; i++) {
            free(snap->layers[i].k);
            free(snap->layers[i].v);
        }
        free(snap->layers);
    }
    memset(snap, 0, sizeof(*snap));
}

static void mokv_quantize_tensor_into(const float *src,
                                      uint32_t n_heads,
                                      uint32_t seq_len,
                                      uint32_t head_dim,
                                      q4_mokv_quant_t qt,
                                      bool is_value,
                                      uint8_t *dst) {
    const size_t n_rows = (size_t)n_heads * (size_t)seq_len;
    const size_t total  = n_rows * (size_t)head_dim;
    if (total == 0u) return;

    if (qt == Q4_MOKV_QT_FP16) {
        for (size_t i = 0u; i < total; i++) {
            mokv_wr_u16_le(dst + i * 2u, mokv_f32_to_f16(mokv_finite_f32(src[i])));
        }
        return;
    }

    if (qt == Q4_MOKV_QT_INT8_PER_ROW) {
        uint8_t *s_dst = dst;
        int8_t  *q_dst = (int8_t *)(dst + n_rows * 2u);
        for (size_t r = 0u; r < n_rows; r++) {
            const float *row = src + r * (size_t)head_dim;
            float amax = 0.0f;
            for (uint32_t d = 0u; d < head_dim; d++) {
                float a = fabsf(mokv_finite_f32(row[d]));
                if (a > amax) amax = a;
            }
            float raw_s = amax / 127.0f;
            if (raw_s < 1e-8f) raw_s = 1e-8f;
            uint16_t s16 = mokv_f32_to_f16(raw_s);
            mokv_wr_u16_le(s_dst + r * 2u, s16);
            float sq = mokv_f16_to_f32(s16);
            float inv = (sq > 1e-12f) ? (1.0f / sq) : 0.0f;
            int8_t *qr = q_dst + r * (size_t)head_dim;
            for (uint32_t d = 0u; d < head_dim; d++) {
                qr[d] = (int8_t)mokv_round_ties_to_even_clamp(
                    mokv_finite_f32(row[d]) * inv, -127, 127);
            }
        }
        return;
    }

    if (qt == Q4_MOKV_QT_INT4_G32) {
        const size_t n_groups = total / 32u;
        uint8_t *s_dst = dst;
        uint8_t *p_dst = dst + n_groups * 2u;
        for (size_t g = 0u; g < n_groups; g++) {
            const float *grp = src + g * 32u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; i++) {
                float a = fabsf(mokv_finite_f32(grp[i]));
                if (a > amax) amax = a;
            }
            float raw_s = amax / 7.0f;
            if (raw_s < 1e-8f) raw_s = 1e-8f;
            uint16_t s16 = mokv_f32_to_f16(raw_s);
            mokv_wr_u16_le(s_dst + g * 2u, s16);
            float sq = mokv_f16_to_f32(s16);
            float inv = (sq > 1e-12f) ? (1.0f / sq) : 0.0f;
            uint8_t *pg = p_dst + g * 16u;
            for (uint32_t i = 0u; i < 16u; i++) {
                int32_t q0 = mokv_round_ties_to_even_clamp(
                    mokv_finite_f32(grp[2u * i]) * inv, -7, 7) + 8;
                int32_t q1 = mokv_round_ties_to_even_clamp(
                    mokv_finite_f32(grp[2u * i + 1u]) * inv, -7, 7) + 8;
                pg[i] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
        return;
    }

    /* Q4_MOKV_QT_K8V4_G64 */
    const size_t n_groups = total / 64u;
    uint8_t *s_dst = dst;
    uint8_t *p_dst = dst + n_groups * 2u;
    for (size_t g = 0u; g < n_groups; g++) {
        const float *grp = src + g * 64u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 64u; i++) {
            float a = fabsf(mokv_finite_f32(grp[i]));
            if (a > amax) amax = a;
        }
        float div = is_value ? 7.5f : 127.0f;
        uint16_t s16 = mokv_f32_to_f16(amax / div);
        mokv_wr_u16_le(s_dst + g * 2u, s16);
        float sq = mokv_f16_to_f32(s16);
        float inv = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
        if (!is_value) {
            int8_t *kg = (int8_t *)(p_dst + g * 64u);
            for (uint32_t i = 0u; i < 64u; i++) {
                kg[i] = (int8_t)mokv_round_away_clamp(
                    mokv_finite_f32(grp[i]) * inv, -127, 127);
            }
        } else {
            uint8_t *vg = p_dst + g * 32u;
            for (uint32_t i = 0u; i < 32u; i++) {
                int32_t q0 = mokv_round_away_clamp(
                    mokv_finite_f32(grp[2u * i]) * inv + 7.5f, 0, 15);
                int32_t q1 = mokv_round_away_clamp(
                    mokv_finite_f32(grp[2u * i + 1u]) * inv + 7.5f, 0, 15);
                vg[i] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
}

static void mokv_dequantize_tensor_from(const uint8_t *src,
                                        size_t src_len,
                                        uint32_t n_heads,
                                        uint32_t seq_len,
                                        uint32_t head_dim,
                                        q4_mokv_quant_t qt,
                                        bool is_value,
                                        float *dst) {
    const size_t n_rows = (size_t)n_heads * (size_t)seq_len;
    const size_t total  = n_rows * (size_t)head_dim;
    if (total == 0u || !src) return;

    if (qt == Q4_MOKV_QT_FP16) {
        if (total > src_len / 2u) return;
        for (size_t i = 0u; i < total; i++) {
            dst[i] = mokv_f16_to_f32(mokv_rd_u16_le(src + i * 2u));
        }
        return;
    }

    if (qt == Q4_MOKV_QT_INT8_PER_ROW) {
        const size_t s_bytes = n_rows * 2u;
        if (s_bytes > src_len || total > src_len - s_bytes) return;
        const uint8_t *s_src = src;
        const int8_t  *q_src = (const int8_t *)(src + s_bytes);
        for (size_t r = 0u; r < n_rows; r++) {
            float sc = mokv_f16_to_f32(mokv_rd_u16_le(s_src + r * 2u));
            const int8_t *qr = q_src + r * (size_t)head_dim;
            float *dr = dst + r * (size_t)head_dim;
            for (uint32_t d = 0u; d < head_dim; d++) {
                dr[d] = (float)qr[d] * sc;
            }
        }
        return;
    }

    if (qt == Q4_MOKV_QT_INT4_G32) {
        const size_t n_groups = total / 32u;
        const size_t s_bytes  = n_groups * 2u;
        const size_t p_bytes  = n_groups * 16u;
        if (s_bytes > src_len || p_bytes > src_len - s_bytes) return;
        const uint8_t *s_src = src;
        const uint8_t *p_src = src + s_bytes;
        for (size_t g = 0u; g < n_groups; g++) {
            float sc = mokv_f16_to_f32(mokv_rd_u16_le(s_src + g * 2u));
            const uint8_t *pg = p_src + g * 16u;
            float *dg = dst + g * 32u;
            for (uint32_t i = 0u; i < 16u; i++) {
                int32_t lo = (int32_t)(pg[i] & 0x0Fu) - 8;
                int32_t hi = (int32_t)((pg[i] >> 4) & 0x0Fu) - 8;
                dg[2u * i]      = (float)lo * sc;
                dg[2u * i + 1u] = (float)hi * sc;
            }
        }
        return;
    }

    /* Q4_MOKV_QT_K8V4_G64 */
    const size_t n_groups = total / 64u;
    const size_t s_bytes  = n_groups * 2u;
    const size_t p_bytes  = is_value ? (n_groups * 32u) : (n_groups * 64u);
    if (n_groups == 0u || s_bytes > src_len || p_bytes > src_len - s_bytes) return;
    const uint8_t *s_src = src;
    const uint8_t *p_src = src + s_bytes;
    for (size_t g = 0u; g < n_groups; g++) {
        if (g * 2u + 2u > src_len) break;
        float sc = mokv_f16_to_f32(mokv_rd_u16_le(s_src + g * 2u));
        float *dg = dst + g * 64u;
        if (!is_value) {
            const int8_t *kg = (const int8_t *)(p_src + g * 64u);
            for (uint32_t i = 0u; i < 64u; i++) {
                dg[i] = (float)kg[i] * sc;
            }
        } else {
            float sv_half = 0.5f * sc;
            const uint8_t *vg = p_src + g * 32u;
            for (uint32_t i = 0u; i < 32u; i++) {
                int32_t q0 = (int32_t)(vg[i] & 0x0Fu);
                int32_t q1 = (int32_t)((vg[i] >> 4) & 0x0Fu);
                dg[2u * i]      = (float)(2 * q0 - 15) * sv_half;
                dg[2u * i + 1u] = (float)(2 * q1 - 15) * sv_half;
            }
        }
    }
}

int q4_mokv_serialize(const q4_mokv_snapshot_t *snap,
                      uint8_t **out_buf,
                      size_t *out_len) {
    if (!snap || !out_buf || !out_len) return -1;
    *out_buf = NULL;
    *out_len = 0u;

    if (!mokv_quant_valid((uint32_t)snap->quant_format)) return -1;
    if (snap->n_layers > Q4_MOKV_MAX_LAYERS ||
        snap->seq_len > Q4_MOKV_MAX_SEQ_LEN ||
        snap->n_key_tokens > Q4_MOKV_MAX_KEY_TOKS ||
        snap->addr_dim > Q4_MOKV_MAX_ADDR_DIM) {
        return -1;
    }
    if (snap->n_layers > 0u && !snap->layers) return -1;
    if (snap->n_key_tokens > 0u && snap->addr_dim > 0u && !snap->key_matrix) return -1;

    uint64_t key_elems = 0ULL, key_bytes = 0ULL, total_bytes = Q4_MOKV_HEADER_BYTES;
    if (!mokv_mul_u64(snap->n_key_tokens, snap->addr_dim, &key_elems) ||
        !mokv_mul_u64(key_elems, 2ULL, &key_bytes) ||
        !mokv_add_u64(total_bytes, key_bytes, &total_bytes)) {
        return -1;
    }

    for (uint32_t i = 0u; i < snap->n_layers; i++) {
        const q4_mokv_layer_kv_t *L = &snap->layers[i];
        uint64_t kb = 0ULL, vb = 0ULL;
        if (q4_mokv_tensor_quant_bytes(L->n_heads, L->seq_len, L->head_dim,
                                       snap->quant_format, false, &kb) != 0 ||
            q4_mokv_tensor_quant_bytes(L->n_heads, L->seq_len, L->head_dim,
                                       snap->quant_format, true, &vb) != 0) {
            return -1;
        }
        if (L->seq_len > 0u && (!L->k || !L->v)) return -1;
        if (!mokv_add_u64(total_bytes, Q4_MOKV_LAYER_HDR_BYTES, &total_bytes) ||
            !mokv_add_u64(total_bytes, kb, &total_bytes) ||
            !mokv_add_u64(total_bytes, vb, &total_bytes)) {
            return -1;
        }
    }
    if (total_bytes > Q4_MOKV_MAX_FILE_BYTES || total_bytes > (uint64_t)SIZE_MAX) {
        return -1;
    }

    const size_t buf_cap = (size_t)total_bytes;
    uint8_t *buf = (uint8_t *)malloc(buf_cap);
    if (!buf) return -1;

    /* 64-byte LE header */
    memcpy(buf, Q4_MOKV_MAGIC, Q4_MOKV_MAGIC_LEN);
    memcpy(buf + 8u, snap->model_identify, Q4_MOKV_MODEL_ID_BYTES);
    mokv_wr_u32_le(buf + 40u, Q4_MOKV_VERSION);
    mokv_wr_u32_le(buf + 44u, (uint32_t)snap->quant_format);
    mokv_wr_u32_le(buf + 48u, snap->n_layers);
    mokv_wr_u32_le(buf + 52u, snap->seq_len);
    mokv_wr_u32_le(buf + 56u, snap->n_key_tokens);
    mokv_wr_u32_le(buf + 60u, snap->addr_dim);

    size_t off = Q4_MOKV_HEADER_BYTES;

    /* L2-normalized row-major FP16 key_matrix */
    if (snap->n_key_tokens > 0u && snap->addr_dim > 0u) {
        for (uint32_t r = 0u; r < snap->n_key_tokens; r++) {
            const float *row = snap->key_matrix + (size_t)r * (size_t)snap->addr_dim;
            double sum2 = 0.0;
            for (uint32_t d = 0u; d < snap->addr_dim; d++) {
                float v = mokv_finite_f32(row[d]);
                sum2 += (double)v * (double)v;
            }
            double norm = sqrt(sum2);
            float inv = (norm > 1e-6) ? (float)(1.0 / norm) : 0.0f;
            for (uint32_t d = 0u; d < snap->addr_dim; d++) {
                if (off + 2u > buf_cap) {
                    free(buf);
                    return -1;
                }
                float nv = mokv_finite_f32(row[d]) * inv;
                mokv_wr_u16_le(buf + off, mokv_f32_to_f16(nv));
                off += 2u;
            }
        }
    }

    /* Per-layer KV records */
    for (uint32_t i = 0u; i < snap->n_layers; i++) {
        const q4_mokv_layer_kv_t *L = &snap->layers[i];
        uint64_t kb = 0ULL, vb = 0ULL;
        (void)q4_mokv_tensor_quant_bytes(L->n_heads, L->seq_len, L->head_dim,
                                         snap->quant_format, false, &kb);
        (void)q4_mokv_tensor_quant_bytes(L->n_heads, L->seq_len, L->head_dim,
                                         snap->quant_format, true, &vb);
        mokv_wr_u32_le(buf + off + 0u,  L->layer_id);
        mokv_wr_u32_le(buf + off + 4u,  L->n_heads);
        mokv_wr_u32_le(buf + off + 8u,  L->seq_len);
        mokv_wr_u32_le(buf + off + 12u, L->head_dim);
        off += Q4_MOKV_LAYER_HDR_BYTES;

        mokv_quantize_tensor_into(L->k, L->n_heads, L->seq_len, L->head_dim,
                                  snap->quant_format, false, buf + off);
        off += (size_t)kb;

        mokv_quantize_tensor_into(L->v, L->n_heads, L->seq_len, L->head_dim,
                                  snap->quant_format, true, buf + off);
        off += (size_t)vb;
    }

    *out_buf = buf;
    *out_len = off;
    return 0;
}

int q4_mokv_inspect_buffer(const uint8_t *buf,
                           size_t len,
                           q4_mokv_file_info_t *out_info) {
    if (!buf || !out_info) return -1;
    memset(out_info, 0, sizeof(*out_info));
    if (len < Q4_MOKV_HEADER_BYTES || (uint64_t)len > Q4_MOKV_MAX_FILE_BYTES) return -1;
    if (memcmp(buf, Q4_MOKV_MAGIC, Q4_MOKV_MAGIC_LEN) != 0) return -1;

    uint32_t ver    = mokv_rd_u32_le(buf + 40u);
    uint32_t qtid   = mokv_rd_u32_le(buf + 44u);
    uint32_t n_lay  = mokv_rd_u32_le(buf + 48u);
    uint32_t seq    = mokv_rd_u32_le(buf + 52u);
    uint32_t m_k    = mokv_rd_u32_le(buf + 56u);
    uint32_t d_a    = mokv_rd_u32_le(buf + 60u);

    if (ver != Q4_MOKV_VERSION || !mokv_quant_valid(qtid)) return -1;
    if (n_lay > Q4_MOKV_MAX_LAYERS || seq > Q4_MOKV_MAX_SEQ_LEN ||
        m_k > Q4_MOKV_MAX_KEY_TOKS || d_a > Q4_MOKV_MAX_ADDR_DIM) {
        return -1;
    }

    uint64_t key_elems = 0ULL, key_bytes = 0ULL, off = Q4_MOKV_HEADER_BYTES;
    if (!mokv_mul_u64(m_k, d_a, &key_elems) ||
        !mokv_mul_u64(key_elems, 2ULL, &key_bytes) ||
        !mokv_add_u64(off, key_bytes, &off) ||
        off > (uint64_t)len) {
        return -1;
    }

    const q4_mokv_quant_t qt = (q4_mokv_quant_t)qtid;
    for (uint32_t i = 0u; i < n_lay; i++) {
        uint64_t next_off = 0ULL;
        if (!mokv_add_u64(off, Q4_MOKV_LAYER_HDR_BYTES, &next_off) ||
            next_off > (uint64_t)len) {
            return -1;
        }
        uint32_t lid  = mokv_rd_u32_le(buf + (size_t)off + 0u);
        uint32_t nh   = mokv_rd_u32_le(buf + (size_t)off + 4u);
        uint32_t lseq = mokv_rd_u32_le(buf + (size_t)off + 8u);
        uint32_t hd   = mokv_rd_u32_le(buf + (size_t)off + 12u);
        off = next_off;

        uint64_t kb = 0ULL, vb = 0ULL;
        if (q4_mokv_tensor_quant_bytes(nh, lseq, hd, qt, false, &kb) != 0 ||
            q4_mokv_tensor_quant_bytes(nh, lseq, hd, qt, true, &vb) != 0) {
            return -1;
        }
        if (!mokv_add_u64(off, kb, &off) || !mokv_add_u64(off, vb, &off) ||
            off > (uint64_t)len) {
            return -1;
        }
        out_info->layers[i].layer_id = lid;
        out_info->layers[i].n_heads  = nh;
        out_info->layers[i].seq_len  = lseq;
        out_info->layers[i].head_dim = hd;
    }
    if (off != (uint64_t)len) return -1; /* Reject trailing garbage fail-closed */

    out_info->file_bytes   = (uint64_t)len;
    memcpy(out_info->model_identify, buf + 8u, Q4_MOKV_MODEL_ID_BYTES);
    out_info->version      = ver;
    out_info->quant_format = qt;
    out_info->n_layers     = n_lay;
    out_info->seq_len      = seq;
    out_info->n_key_tokens = m_k;
    out_info->addr_dim     = d_a;
    return 0;
}

int q4_mokv_deserialize(const uint8_t *buf,
                        size_t len,
                        const uint8_t *expected_model_id,
                        q4_mokv_snapshot_t *out_snap) {
    if (!buf || !out_snap) return -1;
    memset(out_snap, 0, sizeof(*out_snap));

    q4_mokv_file_info_t info;
    if (q4_mokv_inspect_buffer(buf, len, &info) != 0) return -1;
    if (expected_model_id &&
        memcmp(info.model_identify, expected_model_id, Q4_MOKV_MODEL_ID_BYTES) != 0) {
        return -1;
    }

    memcpy(out_snap->model_identify, info.model_identify, Q4_MOKV_MODEL_ID_BYTES);
    out_snap->quant_format = info.quant_format;
    out_snap->seq_len      = info.seq_len;
    out_snap->n_key_tokens = info.n_key_tokens;
    out_snap->addr_dim     = info.addr_dim;
    out_snap->n_layers     = info.n_layers;

    size_t off = Q4_MOKV_HEADER_BYTES;
    const size_t key_elems = (size_t)info.n_key_tokens * (size_t)info.addr_dim;
    if (key_elems > 0u) {
        out_snap->key_matrix = (float *)malloc(key_elems * sizeof(float));
        if (!out_snap->key_matrix) {
            q4_mokv_snapshot_free(out_snap);
            return -1;
        }
        for (size_t i = 0u; i < key_elems; i++) {
            if (off + 2u > len) {
                q4_mokv_snapshot_free(out_snap);
                return -1;
            }
            out_snap->key_matrix[i] = mokv_f16_to_f32(mokv_rd_u16_le(buf + off));
            off += 2u;
        }
    }

    if (info.n_layers > 0u) {
        out_snap->layers = (q4_mokv_layer_kv_t *)calloc(info.n_layers, sizeof(q4_mokv_layer_kv_t));
        if (!out_snap->layers) {
            q4_mokv_snapshot_free(out_snap);
            return -1;
        }
        for (uint32_t i = 0u; i < info.n_layers; i++) {
            q4_mokv_layer_kv_t *L = &out_snap->layers[i];
            L->layer_id = info.layers[i].layer_id;
            L->n_heads  = info.layers[i].n_heads;
            L->seq_len  = info.layers[i].seq_len;
            L->head_dim = info.layers[i].head_dim;
            off += Q4_MOKV_LAYER_HDR_BYTES;

            uint64_t kb = 0ULL, vb = 0ULL;
            (void)q4_mokv_tensor_quant_bytes(L->n_heads, L->seq_len, L->head_dim,
                                             info.quant_format, false, &kb);
            (void)q4_mokv_tensor_quant_bytes(L->n_heads, L->seq_len, L->head_dim,
                                             info.quant_format, true, &vb);
            const size_t n_elems = (size_t)L->n_heads * (size_t)L->seq_len * (size_t)L->head_dim;
            if (n_elems > 0u) {
                if (kb == 0ULL || vb == 0ULL || off > len ||
                    (uint64_t)(len - off) < kb ||
                    (uint64_t)(len - off) - kb < vb) {
                    q4_mokv_snapshot_free(out_snap);
                    return -1;
                }
                L->k = (float *)malloc(n_elems * sizeof(float));
                L->v = (float *)malloc(n_elems * sizeof(float));
                if (!L->k || !L->v) {
                    q4_mokv_snapshot_free(out_snap);
                    return -1;
                }
                mokv_dequantize_tensor_from(buf + off, (size_t)kb,
                                            L->n_heads, L->seq_len, L->head_dim,
                                            info.quant_format, false, L->k);
                off += (size_t)kb;
                mokv_dequantize_tensor_from(buf + off, (size_t)vb,
                                            L->n_heads, L->seq_len, L->head_dim,
                                            info.quant_format, true, L->v);
                off += (size_t)vb;
            }
        }
    }
    return 0;
}

static int mokv_read_whole_file(const char *path, uint8_t **out_buf, size_t *out_len) {
    if (!path || !out_buf || !out_len) return -1;
    *out_buf = NULL;
    *out_len = 0u;
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        (uint64_t)st.st_size > Q4_MOKV_MAX_FILE_BYTES) {
        close(fd);
        return -1;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz > 0u ? sz : 1u);
    if (!buf) {
        close(fd);
        return -1;
    }
    size_t done = 0u;
    while (done < sz) {
        ssize_t r = read(fd, buf + done, sz - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            free(buf);
            close(fd);
            return -1;
        }
        if (r == 0) {
            free(buf);
            close(fd);
            return -1;
        }
        done += (size_t)r;
    }
    close(fd);
    *out_buf = buf;
    *out_len = sz;
    return 0;
}

int q4_mokv_inspect_file(const char *path, q4_mokv_file_info_t *out_info) {
    if (!path || !out_info) return -1;
    uint8_t *buf = NULL;
    size_t len = 0u;
    if (mokv_read_whole_file(path, &buf, &len) != 0) return -1;
    int rc = q4_mokv_inspect_buffer(buf, len, out_info);
    free(buf);
    return rc;
}

/* =========================================================================
 * 2. Exact 64-Bit Modular-Reduced Orthogonal Partial/Full RoPE Shift
 * ========================================================================= */

int q4_mokv_build_inv_freq(uint32_t rotary_dim, double theta, double *out_inv_freq) {
    if (!out_inv_freq || rotary_dim < 2u || (rotary_dim & 1u) != 0u ||
        rotary_dim > Q4_MOKV_MAX_HEAD_DIM || !isfinite(theta) || theta <= 1.0) {
        return -1;
    }
    const uint32_t half = rotary_dim / 2u;
    for (uint32_t i = 0u; i < half; i++) {
        out_inv_freq[i] = pow(theta, -2.0 * (double)i / (double)rotary_dim);
    }
    return 0;
}

int q4_mokv_shift_rope_keys(float *k_f32,
                            uint32_t n_heads,
                            uint32_t seq_len,
                            uint32_t head_dim,
                            uint32_t rotary_dim,
                            int64_t position_offset,
                            const double *inv_freq) {
    if (!k_f32 || !inv_freq) return -1;
    if (n_heads == 0u || n_heads > Q4_MOKV_MAX_HEADS ||
        head_dim == 0u || head_dim > Q4_MOKV_MAX_HEAD_DIM ||
        seq_len > Q4_MOKV_MAX_SEQ_LEN) {
        return -1;
    }
    if (rotary_dim < 2u || (rotary_dim & 1u) != 0u || rotary_dim > head_dim) return -1;
    if (position_offset == 0 || seq_len == 0u) return 0;

    const uint32_t half = rotary_dim / 2u;
    float cos_v[Q4_MOKV_MAX_HEAD_DIM / 2u];
    float sin_v[Q4_MOKV_MAX_HEAD_DIM / 2u];
    const double two_pi = 2.0 * M_PI;
    for (uint32_t p = 0u; p < half; p++) {
        /* Exact float64 modular angle reduction safe past pos = 1,048,576+ */
        double turns = ((double)position_offset * inv_freq[p]) / two_pi;
        double frac  = turns - floor(turns);
        double angle = frac * two_pi;
        cos_v[p] = (float)cos(angle);
        sin_v[p] = (float)sin(angle);
    }

    const size_t n_rows = (size_t)n_heads * (size_t)seq_len;
    for (size_t r = 0u; r < n_rows; r++) {
        float *row = k_f32 + r * (size_t)head_dim;
        for (uint32_t p = 0u; p < half; p++) {
            float x0 = row[p];
            float x1 = row[half + p];
            float c  = cos_v[p];
            float s  = sin_v[p];
            row[p]        = x0 * c - x1 * s;
            row[half + p] = x1 * c + x0 * s;
        }
    }
    return 0;
}

/* =========================================================================
 * 3. Fixed-Capacity Reserve Bank (Harmony K8V4_G64 / INT8_SYM / FP16 Planar)
 * ========================================================================= */

struct q4_mokv_bank {
    q4_mokv_bank_config_t cfg;
    uint32_t              tok_elems; /* n_kv_heads * head_dim */
    uint32_t              n_groups;  /* tok_elems / 64 (0 for FP16) */
    uint32_t              k_bpt;
    uint32_t              v_bpt;
    uint32_t              s_bpt;
    double                inv_freq[Q4_MOKV_MAX_HEAD_DIM / 2u];

    uint8_t              *k_buf;
    uint8_t              *v_buf;
    uint16_t             *s_buf;
    float                *v_center;  /* Optional [n_layers * tok_elems] */

    uint32_t              mounted_toks;
    uint32_t              mounted_experts;
    uint64_t              reserve_epoch;
    uint64_t              alloc_ram_bytes;
    uint64_t              mount_count;
    uint64_t              trim_count;
    uint64_t              trim_bytes_reclaimed;
    int64_t               mount_base_pos;
};

void q4_mokv_bank_config_default(q4_mokv_bank_config_t *cfg, q4_mokv_ram_tier_t tier) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    q4_mokv_tier_budget_t tb;
    q4_mokv_tier_budget_for_ram(tier, &tb);
    cfg->n_layers      = Q4_MOKV_QWEN4_QSA_LAYERS;
    cfg->n_kv_heads    = Q4_MOKV_QWEN4_KV_HEADS;
    cfg->head_dim      = Q4_MOKV_QWEN4_HEAD_DIM;
    cfg->rotary_dim    = Q4_MOKV_QWEN4_ROTARY_DIM;
    cfg->rope_theta    = Q4_MOKV_QWEN4_ROPE_THETA;
    cfg->capacity_toks = tb.kv_capacity_toks;
    cfg->kv_format     = Q4_KV_FMT_K8V4_G64;
    cfg->lazy_alloc    = tb.lazy_alloc;
    for (uint32_t i = 0u; i < Q4_MOKV_QWEN4_QSA_LAYERS; i++) {
        cfg->layer_ids[i] = i * 4u + 3u; /* 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 */
    }
}

static int mokv_bank_ensure_alloc(q4_mokv_bank_t *b) {
    if (b->k_buf && b->v_buf && (b->s_bpt == 0u || b->s_buf)) return 0;

    uint64_t n_slots = 0ULL, kb = 0ULL, vb = 0ULL, sb = 0ULL, tot = 0ULL;
    if (!mokv_mul_u64(b->cfg.n_layers, b->cfg.capacity_toks, &n_slots) ||
        !mokv_mul_u64(n_slots, b->k_bpt, &kb) ||
        !mokv_mul_u64(n_slots, b->v_bpt, &vb) ||
        !mokv_mul_u64(n_slots, b->s_bpt, &sb) ||
        !mokv_add_u64(kb, vb, &tot) ||
        !mokv_add_u64(tot, sb, &tot) ||
        tot > Q4_MOKV_MAX_FILE_BYTES) {
        return -1;
    }

    uint8_t  *k_new = (uint8_t *)calloc(1u, (size_t)kb);
    uint8_t  *v_new = k_new ? (uint8_t *)calloc(1u, (size_t)vb) : NULL;
    uint16_t *s_new = (v_new && sb > 0ULL) ? (uint16_t *)calloc(1u, (size_t)sb) : NULL;
    if (!k_new || !v_new || (sb > 0ULL && !s_new)) {
        free(k_new);
        free(v_new);
        free(s_new);
        return -1;
    }
    b->k_buf = k_new;
    b->v_buf = v_new;
    b->s_buf = s_new;
    b->alloc_ram_bytes = tot;
    return 0;
}

q4_mokv_bank_t *q4_mokv_bank_create(const q4_mokv_bank_config_t *cfg) {
    if (!cfg) return NULL;
    if (cfg->n_layers == 0u || cfg->n_layers > Q4_MOKV_MAX_LAYERS ||
        cfg->n_kv_heads == 0u || cfg->n_kv_heads > Q4_MOKV_MAX_HEADS ||
        cfg->head_dim == 0u || cfg->head_dim > Q4_MOKV_MAX_HEAD_DIM ||
        cfg->rotary_dim > cfg->head_dim ||
        cfg->capacity_toks == 0u || cfg->capacity_toks > Q4_MOKV_MAX_SEQ_LEN) {
        return NULL;
    }
    if (cfg->kv_format != Q4_KV_FMT_FP16 &&
        cfg->kv_format != Q4_KV_FMT_INT8_SYM &&
        cfg->kv_format != Q4_KV_FMT_K8V4_G64) {
        return NULL;
    }
    const uint32_t tok_elems = cfg->n_kv_heads * cfg->head_dim;
    if ((cfg->kv_format == Q4_KV_FMT_K8V4_G64 || cfg->kv_format == Q4_KV_FMT_INT8_SYM) &&
        ((cfg->head_dim % 64u) != 0u || (tok_elems % 64u) != 0u)) {
        return NULL;
    }

    q4_mokv_bank_t *b = (q4_mokv_bank_t *)calloc(1u, sizeof(*b));
    if (!b) return NULL;
    b->cfg       = *cfg;
    b->tok_elems = tok_elems;
    if (q4_mokv_build_inv_freq(cfg->rotary_dim, cfg->rope_theta, b->inv_freq) != 0) {
        free(b);
        return NULL;
    }

    if (cfg->kv_format == Q4_KV_FMT_K8V4_G64) {
        b->n_groups = tok_elems / 64u;
        b->k_bpt    = tok_elems;
        b->v_bpt    = tok_elems / 2u;
        b->s_bpt    = b->n_groups * 2u * 2u; /* [0..n_groups-1]=K, [n_groups..2*n_groups-1]=V */
    } else if (cfg->kv_format == Q4_KV_FMT_INT8_SYM) {
        b->n_groups = tok_elems / 64u;
        b->k_bpt    = tok_elems;
        b->v_bpt    = tok_elems;
        b->s_bpt    = b->n_groups * 2u * 2u;
    } else {
        b->n_groups = 0u;
        b->k_bpt    = tok_elems * 2u;
        b->v_bpt    = tok_elems * 2u;
        b->s_bpt    = 0u;
    }

    if (!cfg->lazy_alloc && mokv_bank_ensure_alloc(b) != 0) {
        free(b);
        return NULL;
    }
    return b;
}

void q4_mokv_bank_destroy(q4_mokv_bank_t *bank) {
    if (!bank) return;
    free(bank->k_buf);
    free(bank->v_buf);
    free(bank->s_buf);
    free(bank->v_center);
    free(bank);
}

int q4_mokv_bank_set_v_center(q4_mokv_bank_t *bank,
                              uint32_t slot_layer,
                              const float *v_center_row) {
    if (!bank || !v_center_row || slot_layer >= bank->cfg.n_layers) return -1;
    if (!bank->v_center) {
        size_t total = (size_t)bank->cfg.n_layers * (size_t)bank->tok_elems;
        bank->v_center = (float *)calloc(total, sizeof(float));
        if (!bank->v_center) return -1;
    }
    float *dst = bank->v_center + (size_t)slot_layer * (size_t)bank->tok_elems;
    for (uint32_t i = 0u; i < bank->tok_elems; i++) {
        dst[i] = mokv_finite_f32(v_center_row[i]);
    }
    return 0;
}

/* Pack one token (k_tok[tok_elems], v_tok[tok_elems]) into planar bank slot
 * byte-identical to dsp/qsa_attn.c qsa_kv_store_ex(). */
static void mokv_bank_store_tok(q4_mokv_bank_t *b,
                                uint32_t slot_layer,
                                uint32_t tok_slot,
                                const float *k_tok,
                                const float *v_tok) {
    const uint64_t tidx = (uint64_t)slot_layer * (uint64_t)b->cfg.capacity_toks + (uint64_t)tok_slot;
    const float *vc = b->v_center ? (b->v_center + (size_t)slot_layer * (size_t)b->tok_elems) : NULL;

    if (b->cfg.kv_format == Q4_KV_FMT_FP16) {
        uint16_t *kd = (uint16_t *)(void *)(b->k_buf + (size_t)tidx * b->k_bpt);
        uint16_t *vd = (uint16_t *)(void *)(b->v_buf + (size_t)tidx * b->v_bpt);
        for (uint32_t i = 0u; i < b->tok_elems; i++) {
            kd[i] = mokv_f32_to_f16(mokv_finite_f32(k_tok[i]));
            vd[i] = mokv_f32_to_f16(mokv_finite_f32(v_tok[i]));
        }
        return;
    }

    const uint32_t ng = b->n_groups;
    uint16_t *sd = b->s_buf + (size_t)tidx * (size_t)(2u * ng);
    if (b->cfg.kv_format == Q4_KV_FMT_INT8_SYM) {
        int8_t *kd = (int8_t *)(b->k_buf + (size_t)tidx * b->k_bpt);
        int8_t *vd = (int8_t *)(b->v_buf + (size_t)tidx * b->v_bpt);
        for (uint32_t g = 0u; g < ng; g++) {
            float ak = 0.0f, av = 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                float fk = fabsf(mokv_finite_f32(k_tok[g * 64u + i]));
                float fv = fabsf(mokv_finite_f32(v_tok[g * 64u + i]));
                if (fk > ak) ak = fk;
                if (fv > av) av = fv;
            }
            uint16_t sk16 = mokv_f32_to_f16(ak / 127.0f);
            uint16_t sv16 = mokv_f32_to_f16(av / 127.0f);
            sd[g]      = sk16;
            sd[ng + g] = sv16;
            float sk = mokv_f16_to_f32(sk16);
            float sv = mokv_f16_to_f32(sv16);
            float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
            float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                kd[g * 64u + i] = (int8_t)mokv_round_away_clamp(
                    mokv_finite_f32(k_tok[g * 64u + i]) * ik, -127, 127);
                vd[g * 64u + i] = (int8_t)mokv_round_away_clamp(
                    mokv_finite_f32(v_tok[g * 64u + i]) * iv, -127, 127);
            }
        }
        return;
    }

    /* Q4_KV_FMT_K8V4_G64: matches dsp/qsa_attn.c lines 515-545 bit-for-bit! */
    int8_t  *kd = (int8_t *)(b->k_buf + (size_t)tidx * b->k_bpt);
    uint8_t *vd = b->v_buf + (size_t)tidx * b->v_bpt;
    for (uint32_t g = 0u; g < ng; g++) {
        float ak = 0.0f, av = 0.0f;
        for (uint32_t i = 0u; i < 64u; i++) {
            uint32_t idx = g * 64u + i;
            float fk = fabsf(mokv_finite_f32(k_tok[idx]));
            float v_val = mokv_finite_f32(v_tok[idx]) - (vc ? vc[idx] : 0.0f);
            float fv = fabsf(v_val);
            if (fk > ak) ak = fk;
            if (fv > av) av = fv;
        }
        uint16_t sk16 = mokv_f32_to_f16(ak / 127.0f);
        uint16_t sv16 = mokv_f32_to_f16(av / 7.5f);
        sd[g]      = sk16;
        sd[ng + g] = sv16;
        float sk = mokv_f16_to_f32(sk16);
        float sv = mokv_f16_to_f32(sv16);
        float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
        float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
        for (uint32_t i = 0u; i < 64u; i++) {
            kd[g * 64u + i] = (int8_t)mokv_round_away_clamp(
                mokv_finite_f32(k_tok[g * 64u + i]) * ik, -127, 127);
        }
        for (uint32_t i = 0u; i < 32u; i++) {
            uint32_t i0 = g * 64u + 2u * i;
            uint32_t i1 = i0 + 1u;
            float v0 = mokv_finite_f32(v_tok[i0]) - (vc ? vc[i0] : 0.0f);
            float v1 = mokv_finite_f32(v_tok[i1]) - (vc ? vc[i1] : 0.0f);
            uint8_t q0 = (uint8_t)mokv_round_away_clamp(v0 * iv + 7.5f, 0, 15);
            uint8_t q1 = (uint8_t)mokv_round_away_clamp(v1 * iv + 7.5f, 0, 15);
            vd[g * 32u + i] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

static void mokv_bank_zero_tok(q4_mokv_bank_t *b, uint32_t slot_layer, uint32_t tok_slot) {
    const uint64_t tidx = (uint64_t)slot_layer * (uint64_t)b->cfg.capacity_toks + (uint64_t)tok_slot;
    memset(b->k_buf + (size_t)tidx * b->k_bpt, 0, b->k_bpt);
    memset(b->v_buf + (size_t)tidx * b->v_bpt, 0, b->v_bpt);
    if (b->s_buf && b->s_bpt > 0u) {
        memset(b->s_buf + (size_t)tidx * (size_t)(2u * b->n_groups), 0, b->s_bpt);
    }
}

int q4_mokv_bank_mount(q4_mokv_bank_t *bank,
                       const q4_mokv_snapshot_t *const *ranked_snaps,
                       uint32_t n_snaps,
                       int64_t mount_base_pos,
                       int64_t turn_header_len) {
    if (!bank) return -1;
    if (mount_base_pos < 0 || turn_header_len < 0 ||
        mount_base_pos > (INT64_MAX - (int64_t)bank->cfg.capacity_toks)) {
        return -1;
    }
    if (n_snaps > 0u && !ranked_snaps) return -1;
    if (n_snaps == 0u) {
        bank->mounted_toks    = 0u;
        bank->mounted_experts = 0u;
        bank->mount_base_pos  = mount_base_pos;
        bank->reserve_epoch++;
        return 0;
    }
    if (mokv_bank_ensure_alloc(bank) != 0) return -1;

    /* 1. Budget capacity in rank order (rank #1 has top priority!) */
    uint32_t take_arr[Q4_MOKV_ROUTER_MAX_ACTIVE];
    const q4_mokv_snapshot_t *chosen[Q4_MOKV_ROUTER_MAX_ACTIVE];
    uint32_t n_chosen = 0u;
    uint32_t rem = bank->cfg.capacity_toks;
    const uint32_t max_in = (n_snaps < Q4_MOKV_ROUTER_MAX_ACTIVE) ? n_snaps : Q4_MOKV_ROUTER_MAX_ACTIVE;

    for (uint32_t i = 0u; i < max_in && rem > 0u; i++) {
        const q4_mokv_snapshot_t *sp = ranked_snaps[i];
        if (!sp || sp->seq_len == 0u || (sp->n_layers > 0u && !sp->layers)) continue;
        uint32_t min_l = sp->seq_len;
        for (uint32_t li = 0u; li < sp->n_layers; li++) {
            if (sp->layers[li].seq_len < min_l) min_l = sp->layers[li].seq_len;
        }
        uint32_t take = (min_l < rem) ? min_l : rem;
        if (take == 0u) continue;
        chosen[n_chosen]   = sp;
        take_arr[n_chosen] = take;
        n_chosen++;
        rem -= take;
    }

    if (n_chosen == 0u) {
        bank->mounted_toks    = 0u;
        bank->mounted_experts = 0u;
        bank->mount_base_pos  = mount_base_pos;
        bank->reserve_epoch++;
        return 0;
    }

    /* Scratch for one head-major token slice + 1-token interleaved [n_kv_heads * head_dim] */
    uint32_t max_take = 0u;
    for (uint32_t i = 0u; i < n_chosen; i++) {
        if (take_arr[i] > max_take) max_take = take_arr[i];
    }
    const size_t slice_elems = (size_t)bank->cfg.n_kv_heads * (size_t)max_take * (size_t)bank->cfg.head_dim;
    float *k_shift_buf = (float *)malloc(slice_elems * sizeof(float));
    float *k_tok_tmp   = (float *)malloc((size_t)bank->tok_elems * sizeof(float));
    float *v_tok_tmp   = (float *)malloc((size_t)bank->tok_elems * sizeof(float));
    if (!k_shift_buf || !k_tok_tmp || !v_tok_tmp) {
        free(k_shift_buf);
        free(k_tok_tmp);
        free(v_tok_tmp);
        return -1;
    }

    const uint32_t nh = bank->cfg.n_kv_heads;
    const uint32_t hd = bank->cfg.head_dim;

    /* 2. Mount in REVERSE rank order so rank #1 (chosen[0]) sits LAST (closest to queries!) */
    uint32_t dst_slot = 0u;
    for (uint32_t rev = 0u; rev < n_chosen; rev++) {
        const uint32_t ci = n_chosen - 1u - rev;
        const q4_mokv_snapshot_t *sp = chosen[ci];
        const uint32_t take = take_arr[ci];
        const int64_t shift_delta = (mount_base_pos + (int64_t)dst_slot) - turn_header_len;

        for (uint32_t sl = 0u; sl < bank->cfg.n_layers; sl++) {
            const uint32_t want_lid = bank->cfg.layer_ids[sl];
            const q4_mokv_layer_kv_t *found = NULL;
            for (uint32_t li = 0u; li < sp->n_layers; li++) {
                if (sp->layers[li].layer_id == want_lid) {
                    found = &sp->layers[li];
                    break;
                }
            }
            if (!found || found->n_heads != nh || found->head_dim != hd ||
                found->seq_len < take || !found->k || !found->v) {
                for (uint32_t t = 0u; t < take; t++) {
                    mokv_bank_zero_tok(bank, sl, dst_slot + t);
                }
                continue;
            }
            /* Copy [nh, take, hd] contiguous slice and apply exact orthogonal RoPE shift */
            for (uint32_t h = 0u; h < nh; h++) {
                const float *k_src_h = found->k + (size_t)h * (size_t)found->seq_len * (size_t)hd;
                float       *k_dst_h = k_shift_buf + (size_t)h * (size_t)take * (size_t)hd;
                memcpy(k_dst_h, k_src_h, (size_t)take * (size_t)hd * sizeof(float));
            }
            if (q4_mokv_shift_rope_keys(k_shift_buf, nh, take, hd, bank->cfg.rotary_dim,
                                        shift_delta, bank->inv_freq) != 0) {
                bank->mounted_toks    = 0u;
                bank->mounted_experts = 0u;
                bank->reserve_epoch++;
                free(k_shift_buf);
                free(k_tok_tmp);
                free(v_tok_tmp);
                return -1;
            }
            /* Pack token-major [nh, hd] into Harmony planar K/V/S slot */
            for (uint32_t t = 0u; t < take; t++) {
                for (uint32_t h = 0u; h < nh; h++) {
                    memcpy(k_tok_tmp + (size_t)h * (size_t)hd,
                           k_shift_buf + ((size_t)h * (size_t)take + (size_t)t) * (size_t)hd,
                           (size_t)hd * sizeof(float));
                    memcpy(v_tok_tmp + (size_t)h * (size_t)hd,
                           found->v + ((size_t)h * (size_t)found->seq_len + (size_t)t) * (size_t)hd,
                           (size_t)hd * sizeof(float));
                }
                mokv_bank_store_tok(bank, sl, dst_slot + t, k_tok_tmp, v_tok_tmp);
            }
        }
        dst_slot += take;
    }

    free(k_shift_buf);
    free(k_tok_tmp);
    free(v_tok_tmp);

    bank->mounted_toks    = dst_slot;
    bank->mounted_experts = n_chosen;
    bank->mount_base_pos  = mount_base_pos;
    bank->mount_count++;
    bank->reserve_epoch++;
    return 0;
}

int q4_mokv_bank_get_planar_ptrs(const q4_mokv_bank_t *bank,
                                 const void **out_k,
                                 const void **out_v,
                                 const void **out_s,
                                 uint32_t *out_mounted_toks,
                                 uint64_t *out_epoch) {
    if (!bank) return -1;
    if (out_k) *out_k = bank->k_buf;
    if (out_v) *out_v = bank->v_buf;
    if (out_s) *out_s = bank->s_buf;
    if (out_mounted_toks) *out_mounted_toks = bank->mounted_toks;
    if (out_epoch) *out_epoch = bank->reserve_epoch;
    return 0;
}

int q4_mokv_bank_read_head(const q4_mokv_bank_t *bank,
                           uint32_t slot_layer,
                           uint32_t tok_idx,
                           uint32_t kv_head,
                           float *out_k_head,
                           float *out_v_head) {
    if (!bank || !out_k_head || !out_v_head) return -1;
    if (slot_layer >= bank->cfg.n_layers || tok_idx >= bank->mounted_toks ||
        kv_head >= bank->cfg.n_kv_heads || !bank->k_buf || !bank->v_buf) {
        return -1;
    }
    const uint32_t hd   = bank->cfg.head_dim;
    const uint32_t hoff = kv_head * hd;
    const uint64_t tidx = (uint64_t)slot_layer * (uint64_t)bank->cfg.capacity_toks + (uint64_t)tok_idx;

    if (bank->cfg.kv_format == Q4_KV_FMT_FP16) {
        const uint16_t *ks = (const uint16_t *)(const void *)(bank->k_buf + (size_t)tidx * bank->k_bpt) + hoff;
        const uint16_t *vs = (const uint16_t *)(const void *)(bank->v_buf + (size_t)tidx * bank->v_bpt) + hoff;
        for (uint32_t i = 0u; i < hd; i++) {
            out_k_head[i] = mokv_f16_to_f32(ks[i]);
            out_v_head[i] = mokv_f16_to_f32(vs[i]);
        }
        return 0;
    }

    const uint32_t g_per_h = hd / 64u;
    const uint32_t ng      = bank->n_groups;
    const uint16_t *ss     = bank->s_buf + (size_t)tidx * (size_t)(2u * ng);

    if (bank->cfg.kv_format == Q4_KV_FMT_INT8_SYM) {
        const int8_t *ks = (const int8_t *)(bank->k_buf + (size_t)tidx * bank->k_bpt) + hoff;
        const int8_t *vs = (const int8_t *)(bank->v_buf + (size_t)tidx * bank->v_bpt) + hoff;
        for (uint32_t g = 0u; g < g_per_h; g++) {
            float sk = mokv_f16_to_f32(ss[kv_head * g_per_h + g]);
            float sv = mokv_f16_to_f32(ss[ng + kv_head * g_per_h + g]);
            for (uint32_t i = 0u; i < 64u; i++) {
                out_k_head[g * 64u + i] = (float)ks[g * 64u + i] * sk;
                out_v_head[g * 64u + i] = (float)vs[g * 64u + i] * sv;
            }
        }
        return 0;
    }

    /* Q4_KV_FMT_K8V4_G64 */
    const int8_t  *ks = (const int8_t *)(bank->k_buf + (size_t)tidx * bank->k_bpt) + hoff;
    const uint8_t *vs = bank->v_buf + (size_t)tidx * bank->v_bpt + (size_t)kv_head * (size_t)(hd / 2u);
    const float   *vc = bank->v_center
                      ? (bank->v_center + (size_t)slot_layer * (size_t)bank->tok_elems + hoff)
                      : NULL;
    for (uint32_t g = 0u; g < g_per_h; g++) {
        float sk      = mokv_f16_to_f32(ss[kv_head * g_per_h + g]);
        float sv_half = 0.5f * mokv_f16_to_f32(ss[ng + kv_head * g_per_h + g]);
        for (uint32_t i = 0u; i < 64u; i++) {
            out_k_head[g * 64u + i] = (float)ks[g * 64u + i] * sk;
        }
        for (uint32_t i = 0u; i < 32u; i++) {
            uint8_t b = vs[g * 32u + i];
            int32_t q0 = (int32_t)(b & 0x0Fu);
            int32_t q1 = (int32_t)(b >> 4);
            uint32_t i0 = g * 64u + 2u * i;
            out_v_head[i0]      = (float)(2 * q0 - 15) * sv_half + (vc ? vc[i0]      : 0.0f);
            out_v_head[i0 + 1u] = (float)(2 * q1 - 15) * sv_half + (vc ? vc[i0 + 1u] : 0.0f);
        }
    }
    return 0;
}

uint64_t q4_mokv_bank_trim(q4_mokv_bank_t *bank) {
    if (!bank) return 0ULL;
    uint64_t freed = bank->alloc_ram_bytes;
    free(bank->k_buf);
    free(bank->v_buf);
    free(bank->s_buf);
    bank->k_buf           = NULL;
    bank->v_buf           = NULL;
    bank->s_buf           = NULL;
    bank->alloc_ram_bytes = 0ULL;
    bank->mounted_toks    = 0u;
    bank->mounted_experts = 0u;
    bank->reserve_epoch++;
    if (freed > 0ULL) {
        bank->trim_count++;
        bank->trim_bytes_reclaimed += freed;
    }
    return freed;
}

void q4_mokv_bank_get_stats(const q4_mokv_bank_t *bank, q4_mokv_bank_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!bank) return;
    out->capacity_toks        = bank->cfg.capacity_toks;
    out->mounted_toks         = bank->mounted_toks;
    out->mounted_experts      = bank->mounted_experts;
    out->reserve_epoch        = bank->reserve_epoch;
    out->alloc_ram_bytes      = bank->alloc_ram_bytes;
    out->mount_count          = bank->mount_count;
    out->trim_count           = bank->trim_count;
    out->trim_bytes_reclaimed = bank->trim_bytes_reclaimed;
    out->mount_base_pos       = bank->mount_base_pos;
}

/* =========================================================================
 * 4. Multilingual UTF-8 (EN + 5-Block Arabic + CJK/JP) Filter, Jaccard, Chunker
 * ========================================================================= */

static size_t mokv_utf8_next(const char *s, size_t len, size_t pos, uint32_t *out_cp) {
    if (pos >= len) {
        *out_cp = 0u;
        return 0u;
    }
    uint8_t b0 = (uint8_t)s[pos];
    if (b0 < 0x80u) {
        *out_cp = (uint32_t)b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1u < len) {
        uint8_t b1 = (uint8_t)s[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
            if (cp >= 0x80u) {
                *out_cp = cp;
                return 2u;
            }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2u < len) {
        uint8_t b1 = (uint8_t)s[pos + 1u];
        uint8_t b2 = (uint8_t)s[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12)
                        | ((uint32_t)(b1 & 0x3Fu) << 6)
                        | (uint32_t)(b2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                *out_cp = cp;
                return 3u;
            }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3u < len) {
        uint8_t b1 = (uint8_t)s[pos + 1u];
        uint8_t b2 = (uint8_t)s[pos + 2u];
        uint8_t b3 = (uint8_t)s[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18)
                        | ((uint32_t)(b1 & 0x3Fu) << 12)
                        | ((uint32_t)(b2 & 0x3Fu) << 6)
                        | (uint32_t)(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                *out_cp = cp;
                return 4u;
            }
        }
    }
    *out_cp = 0xFFFDu;
    return 1u;
}

static bool mokv_is_space_cp(uint32_t cp) {
    return cp == 0x20u || cp == 0x09u || cp == 0x0Au || cp == 0x0Du ||
           cp == 0x0Bu || cp == 0x0Cu || cp == 0xA0u || cp == 0x3000u;
}

/* Canonical 5 Unicode Arabic blocks matching Harmony's Arabic tokenizer taxonomy */
static bool mokv_is_arabic_block(uint32_t cp) {
    return (cp >= 0x0600u && cp <= 0x06FFu) ||
           (cp >= 0x0750u && cp <= 0x077Fu) ||
           (cp >= 0x08A0u && cp <= 0x08FFu) ||
           (cp >= 0xFB50u && cp <= 0xFDFFu) ||
           (cp >= 0xFE70u && cp <= 0xFEFFu);
}

static bool mokv_is_arabic_diacritic_or_tatweel(uint32_t cp) {
    return (cp >= 0x064Bu && cp <= 0x065Fu) || cp == 0x0670u || cp == 0x0640u ||
           (cp >= 0x0610u && cp <= 0x061Au) || (cp >= 0x06D6u && cp <= 0x06EDu);
}

static bool mokv_is_arabic_punct(uint32_t cp) {
    return cp == 0x060Cu || cp == 0x061Bu || cp == 0x061Fu || cp == 0x066Au ||
           cp == 0x066Bu || cp == 0x066Cu || cp == 0x066Du || cp == 0x06D4u;
}

static int mokv_digit_value(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return (int)(cp - '0');
    if (cp >= 0x0660u && cp <= 0x0669u) return (int)(cp - 0x0660u); /* Eastern-Arabic */
    if (cp >= 0x06F0u && cp <= 0x06F9u) return (int)(cp - 0x06F0u); /* Extended Arabic-Indic */
    return -1;
}

static bool mokv_is_arabic_base_letter(uint32_t cp) {
    return mokv_is_arabic_block(cp) &&
           !mokv_is_arabic_diacritic_or_tatweel(cp) &&
           !mokv_is_arabic_punct(cp) &&
           mokv_digit_value(cp) < 0;
}

static bool mokv_is_cjk_or_kana(uint32_t cp) {
    return (cp >= 0x30A0u && cp <= 0x30FFu) || /* Katakana */
           (cp >= 0x3400u && cp <= 0x4DBFu) || /* CJK Ext A */
           (cp >= 0x4E00u && cp <= 0x9FFFu) || /* CJK Unified */
           (cp >= 0xAC00u && cp <= 0xD7AFu);   /* Hangul */
}

static bool mokv_is_hiragana(uint32_t cp) {
    return (cp >= 0x3040u && cp <= 0x309Fu);
}

static bool mokv_is_stopword_utf8(const char *s, size_t len) {
    /* Lowercase ASCII copy for EN stopwords; direct UTF-8 match for JA & AR */
    static const char *const kStopwords[] = {
        /* English (verbatim match to mokv/router.py:21-35) */
        "is", "in", "to", "of", "on", "at", "by", "as", "an", "be", "or", "it",
        "do", "did", "we", "he", "my", "so", "no", "up",
        "the", "and", "for", "that", "this", "with", "from", "what", "which",
        "are", "was", "were", "has", "have", "does", "use", "any", "all",
        "can", "you", "your", "not", "but", "into", "exact", "command",
        "commands", "example", "examples", "answer", "question", "log",
        "context", "more", "both", "first", "then", "give",
        /* Japanese (verbatim match to mokv/router.py:36-37) */
        "\xe3\x81\xa7\xe3\x81\x99",                         /* です */
        "\xe3\x81\xbe\xe3\x81\x99",                         /* ます */
        "\xe3\x81\x99\xe3\x82\x8b",                         /* する */
        "\xe3\x81\x97\xe3\x81\x9f",                         /* した */
        "\xe3\x81\x97\xe3\x81\xa6",                         /* して */
        "\xe3\x81\x8b\xe3\x82\x89",                         /* から */
        "\xe3\x81\xbe\xe3\x81\xa7",                         /* まで */
        "\xe3\x81\xab\xe3\x81\xa4\xe3\x81\x84\xe3\x81\xa6", /* について */
        "\xe3\x81\x8f\xe3\x81\xa0\xe3\x81\x95\xe3\x81\x84", /* ください */
        "\xe3\x81\x82\xe3\x82\x8b",                         /* ある */
        "\xe3\x81\x84\xe3\x82\x8b",                         /* いる */
        "\xe3\x81\xaa\xe3\x82\x8b",                         /* なる */
        /* Arabic high-frequency function words (Harmony Arabic extension) */
        "\xd9\x81\xd9\x8a",                                 /* في */
        "\xd9\x85\xd9\x86",                                 /* من */
        "\xd8\xb9\xd9\x84\xd9\x89",                         /* على */
        "\xd8\xa5\xd9\x84\xd9\x89",                         /* إلى */
        "\xd8\xa7\xd9\x84\xd9\x89",                         /* الى */
        "\xd8\xb9\xd9\x86",                                 /* عن */
        "\xd9\x85\xd8\xb9",                                 /* مع */
        "\xd9\x87\xd8\xb0\xd8\xa7",                         /* هذا */
        "\xd9\x87\xd8\xb0\xd9\x87",                         /* هذه */
        "\xd8\xa7\xd9\x84\xd8\xaa\xd9\x8a",                 /* التي */
        "\xd8\xa7\xd9\x84\xd8\xb0\xd9\x8a",                 /* الذي */
        "\xd9\x83\xd8\xa7\xd9\x86",                         /* كان */
        "\xd9\x87\xd9\x88",                                 /* هو */
        "\xd9\x87\xd9\x8a",                                 /* هي */
        "\xd8\xa3\xd9\x86",                                 /* أن */
        "\xd8\xa5\xd9\x86",                                 /* إن */
        "\xd8\xa7\xd9\x86",                                 /* ان */
        "\xd9\x84\xd8\xa7",                                 /* لا */
        "\xd9\x85\xd8\xa7",                                 /* ما */
        "\xd9\x84\xd9\x85",                                 /* لم */
        "\xd9\x84\xd9\x86",                                 /* لن */
        "\xd9\x82\xd8\xaf",                                 /* قد */
        "\xd8\xab\xd9\x85",                                 /* ثم */
        "\xd8\xa3\xd9\x88",                                 /* أو */
        "\xd8\xa7\xd9\x88",                                 /* او */
        "\xd9\x83\xd9\x84",                                 /* كل */
        "\xd8\xa8\xd9\x8a\xd9\x86",                         /* بين */
        "\xd8\xad\xd8\xaa\xd9\x89",                         /* حتى */
        "\xd8\xb0\xd9\x84\xd9\x83",                         /* ذلك */
        "\xd8\xaa\xd9\x84\xd9\x83"                          /* تلك */
    };
    if (len == 0u || len > 32u) return false;
    char low[36];
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        low[i] = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : (char)c;
    }
    low[len] = '\0';
    const size_t n_sw = sizeof(kStopwords) / sizeof(kStopwords[0]);
    for (size_t i = 0u; i < n_sw; i++) {
        if (strcmp(low, kStopwords[i]) == 0) return true;
    }
    return false;
}

bool q4_mokv_is_content_token(const char *utf8_tok, size_t len) {
    if (!utf8_tok || len == 0u) return false;
    /* Strip leading/trailing whitespace */
    size_t start = 0u, end = len;
    while (start < end) {
        uint32_t cp = 0u;
        size_t adv = mokv_utf8_next(utf8_tok, end, start, &cp);
        if (adv == 0u || !mokv_is_space_cp(cp)) break;
        start += adv;
    }
    while (end > start) {
        /* Scan back safely for ASCII whitespace or UTF-8 U+3000/U+00A0 */
        uint8_t b = (uint8_t)utf8_tok[end - 1u];
        if (b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f') {
            end--;
        } else if (end >= start + 2u && (uint8_t)utf8_tok[end - 2u] == 0xC2u && b == 0xA0u) {
            end -= 2u;
        } else if (end >= start + 3u && (uint8_t)utf8_tok[end - 3u] == 0xE3u &&
                   (uint8_t)utf8_tok[end - 2u] == 0x80u && b == 0x80u) {
            end -= 3u;
        } else {
            break;
        }
    }
    const size_t slen = end - start;
    if (slen == 0u) return false;
    const char *s = utf8_tok + start;
    if (mokv_is_stopword_utf8(s, slen)) return false;

    /* Check for:
     *   (a) ASCII identifier [A-Za-z][A-Za-z0-9_]{1,}
     *   (b) CJK/Katakana/Hangul >= 1 char
     *   (c) Hiragana run >= 2 chars
     *   (d) 5-block Arabic base-letter run >= 2 letters (ignoring Tashkeel/Tatweel) */
    uint32_t ascii_run  = 0u;
    bool     ascii_head = false;
    uint32_t hira_run   = 0u;
    uint32_t arab_run   = 0u;
    size_t pos = 0u;
    while (pos < slen) {
        uint32_t cp = 0u;
        size_t adv = mokv_utf8_next(s, slen, pos, &cp);
        if (adv == 0u) break;
        pos += adv;

        if (mokv_is_cjk_or_kana(cp)) return true;

        if (mokv_is_hiragana(cp)) {
            hira_run++;
            if (hira_run >= 2u) return true;
        } else {
            hira_run = 0u;
        }

        if (mokv_is_arabic_base_letter(cp)) {
            arab_run++;
            if (arab_run >= 2u) return true;
        } else if (mokv_is_arabic_diacritic_or_tatweel(cp)) {
            /* Diacritics do not break an Arabic word run */
        } else {
            arab_run = 0u;
        }

        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) {
            if (!ascii_head) {
                ascii_head = true;
                ascii_run = 1u;
            } else {
                ascii_run++;
                if (ascii_run >= 2u) return true;
            }
        } else if (ascii_head && ((cp >= '0' && cp <= '9') || cp == '_')) {
            ascii_run++;
            if (ascii_run >= 2u) return true;
        } else {
            ascii_head = false;
            ascii_run = 0u;
        }
    }
    return false;
}

size_t q4_mokv_extract_digit_token(const char *utf8_tok,
                                   size_t len,
                                   char *out_ascii_digits,
                                   size_t out_cap,
                                   bool *out_has_lead_ws) {
    if (out_has_lead_ws) *out_has_lead_ws = false;
    if (!utf8_tok || len == 0u) return 0u;

    size_t pos = 0u;
    uint32_t cp0 = 0u;
    size_t adv0 = mokv_utf8_next(utf8_tok, len, 0u, &cp0);
    if (adv0 > 0u && mokv_is_space_cp(cp0)) {
        if (out_has_lead_ws) *out_has_lead_ws = true;
    }

    /* Skip leading whitespace */
    while (pos < len) {
        uint32_t cp = 0u;
        size_t adv = mokv_utf8_next(utf8_tok, len, pos, &cp);
        if (adv == 0u || !mokv_is_space_cp(cp)) break;
        pos += adv;
    }

    size_t nd = 0u;
    bool trailing_ws = false;
    while (pos < len) {
        uint32_t cp = 0u;
        size_t adv = mokv_utf8_next(utf8_tok, len, pos, &cp);
        if (adv == 0u) break;
        pos += adv;
        if (mokv_is_space_cp(cp)) {
            trailing_ws = true;
            continue;
        }
        if (trailing_ws) return 0u; /* Disjoint digits with interior whitespace */
        int dv = mokv_digit_value(cp);
        if (dv < 0) return 0u;
        if (out_ascii_digits && nd + 1u < out_cap) {
            out_ascii_digits[nd] = (char)('0' + dv);
        }
        nd++;
    }
    if (out_ascii_digits && out_cap > 0u) {
        size_t term = (nd < out_cap) ? nd : (out_cap - 1u);
        out_ascii_digits[term] = '\0';
    }
    return nd;
}

typedef struct mokv_u64_vec {
    uint64_t *data;
    size_t    len;
    size_t    cap;
} mokv_u64_vec_t;

static int mokv_u64_vec_push(mokv_u64_vec_t *v, uint64_t x) {
    if (v->len == v->cap) {
        size_t ncap = v->cap ? (v->cap * 2u) : 64u;
        uint64_t *nd = (uint64_t *)realloc(v->data, ncap * sizeof(uint64_t));
        if (!nd) return -1;
        v->data = nd;
        v->cap  = ncap;
    }
    v->data[v->len++] = x;
    return 0;
}

static int mokv_cmp_u64(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}

static void mokv_u64_vec_dedup(mokv_u64_vec_t *v) {
    if (v->len <= 1u) return;
    qsort(v->data, v->len, sizeof(uint64_t), mokv_cmp_u64);
    size_t w = 1u;
    for (size_t i = 1u; i < v->len; i++) {
        if (v->data[i] != v->data[w - 1u]) {
            v->data[w++] = v->data[i];
        }
    }
    v->len = w;
}

/* Multilingual Jaccard tokenization:
 *  - ASCII word runs [a-z0-9_]{2,}
 *  - Arabic base-letter runs (5-block, Tashkeel/Tatweel stripped, len >= 2)
 *  - CJK/Kana bigrams (or single char for 1-char segment), matching store.py */
static int mokv_extract_jaccard_hashes(const char *text, size_t len, mokv_u64_vec_t *out) {
    memset(out, 0, sizeof(*out));
    if (!text || len == 0u) return 0;

    char     ascii_buf[256];
    memset(ascii_buf, 0, sizeof(ascii_buf));
    size_t   ascii_len = 0u;
    uint32_t arab_buf[128];
    memset(arab_buf, 0, sizeof(arab_buf));
    size_t   arab_len = 0u;
    uint32_t cjk_buf[128];
    memset(cjk_buf, 0, sizeof(cjk_buf));
    size_t   cjk_len = 0u;

    size_t pos = 0u;
    while (pos <= len) {
        uint32_t cp = 0u;
        if (pos < len) {
            size_t adv = mokv_utf8_next(text, len, pos, &cp);
            if (adv == 0u) break;
            pos += adv;
        } else {
            pos++; /* Final flush iteration with cp == 0 */
        }

        const bool is_ascii_w = (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
                                (cp >= '0' && cp <= '9') || cp == '_';
        const int  ar_dig     = (cp >= 0x0660u) ? mokv_digit_value(cp) : -1;
        const bool is_ar_base = mokv_is_arabic_base_letter(cp);
        const bool is_ar_diac = mokv_is_arabic_diacritic_or_tatweel(cp);
        const bool is_cjk     = mokv_is_cjk_or_kana(cp) || mokv_is_hiragana(cp);

        if (is_ascii_w || ar_dig >= 0) {
            if (ascii_len < sizeof(ascii_buf)) {
                char c = (ar_dig >= 0)
                       ? (char)('0' + ar_dig)
                       : (char)((cp >= 'A' && cp <= 'Z') ? (cp + 32u) : cp);
                ascii_buf[ascii_len++] = c;
            }
        } else if (ascii_len > 0u) {
            if (ascii_len >= 2u) {
                uint64_t h = mokv_fnv1a_64(ascii_buf, ascii_len) ^ 0xA5C11000ULL;
                if (mokv_u64_vec_push(out, h) != 0) { free(out->data); out->data = NULL; return -1; }
            }
            ascii_len = 0u;
        }

        if (is_ar_base) {
            if (arab_len < 128u) arab_buf[arab_len++] = cp;
        } else if (is_ar_diac) {
            /* Ignore diacritic/tatweel inside Arabic word */
        } else if (arab_len > 0u) {
            if (arab_len >= 2u) {
                uint64_t h = mokv_fnv1a_u32(arab_buf, arab_len) ^ 0xA8AB1C00ULL;
                if (mokv_u64_vec_push(out, h) != 0) { free(out->data); out->data = NULL; return -1; }
            }
            arab_len = 0u;
        }

        if (is_cjk) {
            if (cjk_len < 128u) cjk_buf[cjk_len++] = cp;
        } else if (cjk_len > 0u) {
            if (cjk_len == 1u) {
                uint64_t h = mokv_fnv1a_u32(cjk_buf, 1u) ^ 0xC1C10001ULL;
                if (mokv_u64_vec_push(out, h) != 0) { free(out->data); out->data = NULL; return -1; }
            } else {
                for (size_t i = 0u; i + 1u < cjk_len; i++) {
                    uint64_t h = mokv_fnv1a_u32(cjk_buf + i, 2u) ^ 0xC1C10002ULL;
                    if (mokv_u64_vec_push(out, h) != 0) { free(out->data); out->data = NULL; return -1; }
                }
            }
            cjk_len = 0u;
        }
    }

    mokv_u64_vec_dedup(out);
    return 0;
}

double q4_mokv_jaccard_utf8(const char *a, size_t a_len,
                            const char *b, size_t b_len) {
    if (!a || !b || a_len == 0u || b_len == 0u) return 0.0;
    mokv_u64_vec_t ha, hb;
    if (mokv_extract_jaccard_hashes(a, a_len, &ha) != 0) return 0.0;
    if (mokv_extract_jaccard_hashes(b, b_len, &hb) != 0) {
        free(ha.data);
        return 0.0;
    }
    if (ha.len == 0u || hb.len == 0u) {
        free(ha.data);
        free(hb.data);
        return 0.0;
    }
    size_t i = 0u, j = 0u, inter = 0u;
    while (i < ha.len && j < hb.len) {
        if (ha.data[i] == hb.data[j]) {
            inter++;
            i++;
            j++;
        } else if (ha.data[i] < hb.data[j]) {
            i++;
        } else {
            j++;
        }
    }
    const size_t uni = ha.len + hb.len - inter;
    free(ha.data);
    free(hb.data);
    return (uni > 0u) ? ((double)inter / (double)uni) : 0.0;
}

/* Chunker & Write Gate */
void q4_mokv_chunk_config_default(q4_mokv_chunk_config_t *cfg) {
    if (!cfg) return;
    cfg->block_separator    = Q4_MOKV_BLOCK_SEPARATOR;
    cfg->max_chars          = 2048u;
    cfg->min_chars          = 24u;
    cfg->strip_wrappers     = true;
    cfg->enable_pii_gate    = true;
    cfg->enable_filler_gate = true;
}

static bool mokv_has_pii_or_secret(const char *s, size_t len) {
    /* Detect common secret/key tokens without embedding literal sensitive samples */
    for (size_t i = 0u; i < len; i++) {
        /* Pattern 1: "sk-" + >= 20 alnum */
        if (i + 23u <= len && s[i] == 's' && s[i + 1u] == 'k' && s[i + 2u] == '-') {
            size_t run = 0u;
            while (i + 3u + run < len && isalnum((unsigned char)s[i + 3u + run])) run++;
            if (run >= 20u) return true;
        }
        /* Pattern 2: "ghp_" + >= 30 alnum */
        if (i + 34u <= len && s[i] == 'g' && s[i + 1u] == 'h' && s[i + 2u] == 'p' && s[i + 3u] == '_') {
            size_t run = 0u;
            while (i + 4u + run < len && isalnum((unsigned char)s[i + 4u + run])) run++;
            if (run >= 30u) return true;
        }
        /* Pattern 3: "AKIA" + >= 16 uppercase alnum */
        if (i + 20u <= len && s[i] == 'A' && s[i + 1u] == 'K' && s[i + 2u] == 'I' && s[i + 3u] == 'A') {
            size_t run = 0u;
            while (i + 4u + run < len) {
                unsigned char c = (unsigned char)s[i + 4u + run];
                if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z')) run++;
                else break;
            }
            if (run >= 16u) return true;
        }
        /* Pattern 4: PEM private key header "-----BEGIN " ... "PRIVATE KEY-----" */
        if (i + 27u <= len && memcmp(s + i, "-----BEGIN ", 11u) == 0) {
            size_t lim = (i + 64u < len) ? (i + 64u) : len;
            for (size_t j = i + 11u; j + 16u <= lim; j++) {
                if (memcmp(s + j, "PRIVATE KEY-----", 16u) == 0) return true;
            }
        }
    }
    return false;
}

static bool mokv_is_filler(const char *s, size_t len) {
    while (len > 0u && (s[len - 1u] == '.' || s[len - 1u] == '!' ||
                        s[len - 1u] == '?' || isspace((unsigned char)s[len - 1u]))) {
        len--;
    }
    if (len == 0u || len > 16u) return false;
    char low[20];
    for (size_t i = 0u; i < len; i++) {
        low[i] = (char)tolower((unsigned char)s[i]);
    }
    low[len] = '\0';
    static const char *const kFillers[] = {
        "ok", "okay", "thanks", "thank you", "got it",
        "sure", "yes", "no", "hello", "hi", "bye"
    };
    for (size_t i = 0u; i < sizeof(kFillers) / sizeof(kFillers[0]); i++) {
        if (strcmp(low, kFillers[i]) == 0) return true;
    }
    return false;
}

static void mokv_trim_slice(const char *s, size_t len, size_t *out_start, size_t *out_len) {
    size_t a = 0u, b = len;
    while (a < b && isspace((unsigned char)s[a])) a++;
    while (b > a && isspace((unsigned char)s[b - 1u])) b--;
    *out_start = a;
    *out_len   = b - a;
}

bool q4_mokv_should_store_block(const char *text,
                                size_t len,
                                const q4_mokv_chunk_config_t *cfg_in,
                                const char **out_reason) {
    q4_mokv_chunk_config_t def;
    q4_mokv_chunk_config_default(&def);
    const q4_mokv_chunk_config_t *cfg = cfg_in ? cfg_in : &def;
    if (!text) {
        if (out_reason) *out_reason = "too_short";
        return false;
    }
    size_t st = 0u, sl = 0u;
    mokv_trim_slice(text, len, &st, &sl);
    if (sl < cfg->min_chars) {
        if (out_reason) *out_reason = "too_short";
        return false;
    }
    if (cfg->enable_pii_gate && mokv_has_pii_or_secret(text + st, sl)) {
        if (out_reason) *out_reason = "pii_or_secret";
        return false;
    }
    if (cfg->enable_filler_gate && mokv_is_filler(text + st, sl)) {
        if (out_reason) *out_reason = "filler";
        return false;
    }
    if (out_reason) *out_reason = "accept";
    return true;
}

/* Strip chat-template control wrappers matching mokv/chunker.py:_CHAT_WRAPPER_RE */
static char *mokv_strip_chat_wrappers_alloc(const char *src, size_t len, size_t *out_len) {
    static const char *const kTags[] = {
        "<|im_start|>", "<|im_end|>", "<|start_of_turn|>",
        "<|end_of_turn|>", "<|eot_id|>", "<|begin_of_text|>"
    };
    static const char *const kRoles[] = {
        "system", "user", "assistant", "model", "tool"
    };
    char *dst = (char *)malloc(len + 1u);
    if (!dst) return NULL;
    size_t w = 0u, i = 0u;
    while (i < len) {
        bool matched = false;
        if (src[i] == '<' && i + 2u < len && src[i + 1u] == '|') {
            for (size_t ti = 0u; ti < sizeof(kTags) / sizeof(kTags[0]); ti++) {
                size_t tl = strlen(kTags[ti]);
                if (i + tl <= len && memcmp(src + i, kTags[ti], tl) == 0) {
                    i += tl;
                    for (size_t ri = 0u; ri < sizeof(kRoles) / sizeof(kRoles[0]); ri++) {
                        size_t rl = strlen(kRoles[ri]);
                        if (i + rl <= len) {
                            bool eq = true;
                            for (size_t k = 0u; k < rl; k++) {
                                if (tolower((unsigned char)src[i + k]) != (unsigned char)kRoles[ri][k]) {
                                    eq = false;
                                    break;
                                }
                            }
                            if (eq) {
                                i += rl;
                                break;
                            }
                        }
                    }
                    while (i < len && isspace((unsigned char)src[i])) i++;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) {
            dst[w++] = src[i++];
        }
    }
    size_t st = 0u, sl = 0u;
    mokv_trim_slice(dst, w, &st, &sl);
    if (st > 0u && sl > 0u) memmove(dst, dst + st, sl);
    dst[sl] = '\0';
    *out_len = sl;
    return dst;
}

static int mokv_chunk_list_append(q4_mokv_chunk_list_t *list,
                                  uint32_t *cap,
                                  const char *piece,
                                  size_t plen,
                                  const q4_mokv_chunk_config_t *cfg) {
    size_t st = 0u, sl = 0u;
    mokv_trim_slice(piece, plen, &st, &sl);
    if (sl == 0u) return 0;
    if (!q4_mokv_should_store_block(piece + st, sl, cfg, NULL)) {
        list->skipped++;
        return 0;
    }
    if (list->count == *cap) {
        uint32_t ncap = (*cap == 0u) ? 8u : (*cap * 2u);
        q4_mokv_chunk_t *ni = (q4_mokv_chunk_t *)realloc(list->items, (size_t)ncap * sizeof(*ni));
        if (!ni) return -1;
        list->items = ni;
        *cap = ncap;
    }
    char *copy = (char *)malloc(sl + 1u);
    if (!copy) return -1;
    memcpy(copy, piece + st, sl);
    copy[sl] = '\0';
    list->items[list->count].index    = list->count;
    list->items[list->count].text     = copy;
    list->items[list->count].text_len = sl;
    list->count++;
    return 0;
}

static int mokv_split_and_emit(q4_mokv_chunk_list_t *list,
                               uint32_t *cap,
                               const char *s,
                               size_t len,
                               const q4_mokv_chunk_config_t *cfg) {
    const size_t max_c = (cfg->max_chars > 0u) ? (size_t)cfg->max_chars : 2048u;
    if (len <= max_c) {
        return mokv_chunk_list_append(list, cap, s, len, cfg);
    }
    size_t pos = 0u;
    while (pos < len) {
        size_t rem = len - pos;
        if (rem <= max_c) {
            return mokv_chunk_list_append(list, cap, s + pos, rem, cfg);
        }
        /* Prefer paragraph break (\n\n), else line break (\n), else hard split at UTF-8 boundary */
        size_t cut = 0u;
        for (size_t k = max_c; k > 1u; k--) {
            if (s[pos + k - 1u] == '\n' && s[pos + k - 2u] == '\n') {
                cut = k;
                break;
            }
        }
        if (cut == 0u) {
            for (size_t k = max_c; k > 0u; k--) {
                if (s[pos + k - 1u] == '\n') {
                    cut = k;
                    break;
                }
            }
        }
        if (cut == 0u) {
            cut = max_c;
            while (cut > 1u && (((uint8_t)s[pos + cut] & 0xC0u) == 0x80u)) cut--;
        }
        if (mokv_chunk_list_append(list, cap, s + pos, cut, cfg) != 0) return -1;
        pos += cut;
        while (pos < len && isspace((unsigned char)s[pos])) pos++;
    }
    return 0;
}

int q4_mokv_chunk_text(const char *text,
                       size_t len,
                       const q4_mokv_chunk_config_t *cfg_in,
                       q4_mokv_chunk_list_t *out_list) {
    if (!out_list) return -1;
    memset(out_list, 0, sizeof(*out_list));
    if (!text || len == 0u) return 0;

    q4_mokv_chunk_config_t def;
    q4_mokv_chunk_config_default(&def);
    const q4_mokv_chunk_config_t *cfg = cfg_in ? cfg_in : &def;
    const char *sep = (cfg->block_separator && cfg->block_separator[0]) ? cfg->block_separator : NULL;
    const size_t sep_len = sep ? strlen(sep) : 0u;

    uint32_t cap = 0u;
    size_t pos = 0u;
    while (pos <= len) {
        size_t next = len;
        if (sep && sep_len > 0u) {
            for (size_t i = pos; i + sep_len <= len; i++) {
                if (memcmp(text + i, sep, sep_len) == 0) {
                    next = i;
                    break;
                }
            }
        }
        size_t blk_len = next - pos;
        if (blk_len > 0u) {
            if (cfg->strip_wrappers) {
                size_t clen = 0u;
                char *clean = mokv_strip_chat_wrappers_alloc(text + pos, blk_len, &clen);
                if (!clean) {
                    q4_mokv_chunk_list_free(out_list);
                    return -1;
                }
                int rc = (clen > 0u) ? mokv_split_and_emit(out_list, &cap, clean, clen, cfg) : 0;
                free(clean);
                if (rc != 0) {
                    q4_mokv_chunk_list_free(out_list);
                    return -1;
                }
            } else {
                if (mokv_split_and_emit(out_list, &cap, text + pos, blk_len, cfg) != 0) {
                    q4_mokv_chunk_list_free(out_list);
                    return -1;
                }
            }
        }
        if (next == len) break;
        pos = next + sep_len;
    }
    return 0;
}

void q4_mokv_chunk_list_free(q4_mokv_chunk_list_t *list) {
    if (!list) return;
    if (list->items) {
        for (uint32_t i = 0u; i < list->count; i++) {
            free(list->items[i].text);
        }
        free(list->items);
    }
    memset(list, 0, sizeof(*list));
}

/* =========================================================================
 * 5. Inverted-Index MoKV Decode Router (Z-Gate, Novelty, Hysteresis, MMR)
 * ========================================================================= */

typedef struct mokv_posting_bucket {
    int32_t   token_id;
    uint8_t   used;
    uint32_t  df;
    uint32_t *slots;
    uint32_t  slots_cap;
} mokv_posting_bucket_t;

typedef struct mokv_router_expert {
    bool      alive;
    char      mem_id[Q4_MOKV_MEM_ID_MAX_LEN + 1u];
    char      namespace_name[64];
    char      source[128];
    double    timestamp;
    int32_t  *token_set;     /* Sorted unique filtered token IDs */
    uint32_t  n_unique_toks;
    float    *key_matrix;    /* Optional [n_key_tokens * addr_dim] L2-normalized F32 */
    uint32_t  n_key_tokens;
    uint32_t  addr_dim;
} mokv_router_expert_t;

struct q4_mokv_router {
    q4_mokv_router_config_t cfg;
    q4_mokv_tok_decode_fn   tok_decoder;
    void                   *tok_decoder_user;

    mokv_router_expert_t   *experts;
    uint32_t                experts_cap;
    uint32_t                n_alive;

    mokv_posting_bucket_t  *ht;
    uint32_t                ht_cap;  /* Power of two */
    uint32_t                ht_used;
};

void q4_mokv_router_config_default(q4_mokv_router_config_t *cfg) {
    if (!cfg) return;
    cfg->top_k                = 2u;
    cfg->window_tokens        = 16u;
    cfg->z0                   = 0.0;
    cfg->min_raw              = 0.14;
    cfg->min_margin           = 0.03;
    cfg->min_hits             = 3u;
    cfg->step0_window         = 12u;
    cfg->step0_stride         = 4u;
    cfg->content_token_filter = true;
    cfg->hyst_z               = 0.65;
    cfg->switch_margin        = 0.04;
    cfg->grace_steps          = 3u;
    cfg->mmr_overlap          = 0.60;
    cfg->secondary_ratio      = 0.0;
    cfg->time_bonus           = 0.04;
    cfg->novelty_tau          = 0.35;
    cfg->step0_gamma          = 0.995;
    cfg->emb_weight           = 0.35;
}

void q4_mokv_decode_state_reset(q4_mokv_decode_state_t *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
}

void q4_mokv_route_decision_free(q4_mokv_route_decision_t *dec) {
    if (!dec) return;
    free(dec->candidates);
    memset(dec, 0, sizeof(*dec));
}

static inline uint32_t mokv_hash_i32(int32_t k) {
    uint32_t x = (uint32_t)k;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

static int mokv_ht_grow(q4_mokv_router_t *r, uint32_t new_cap) {
    mokv_posting_bucket_t *nht = (mokv_posting_bucket_t *)calloc(new_cap, sizeof(*nht));
    if (!nht) return -1;
    const uint32_t mask = new_cap - 1u;
    for (uint32_t i = 0u; i < r->ht_cap; i++) {
        if (!r->ht[i].used) continue;
        uint32_t idx = mokv_hash_i32(r->ht[i].token_id) & mask;
        while (nht[idx].used) idx = (idx + 1u) & mask;
        nht[idx] = r->ht[i];
    }
    free(r->ht);
    r->ht     = nht;
    r->ht_cap = new_cap;
    return 0;
}

static mokv_posting_bucket_t *mokv_ht_find(const q4_mokv_router_t *r, int32_t tok_id) {
    if (!r->ht || r->ht_cap == 0u) return NULL;
    const uint32_t mask = r->ht_cap - 1u;
    uint32_t idx = mokv_hash_i32(tok_id) & mask;
    for (;;) {
        if (!r->ht[idx].used) return NULL;
        if (r->ht[idx].token_id == tok_id) return &r->ht[idx];
        idx = (idx + 1u) & mask;
    }
}

static int mokv_ht_insert_slot(q4_mokv_router_t *r, int32_t tok_id, uint32_t slot_id) {
    if (!r->ht || (r->ht_used + 1u) * 10u >= r->ht_cap * 6u) {
        uint32_t ncap = (r->ht_cap == 0u) ? 256u : (r->ht_cap * 2u);
        if (mokv_ht_grow(r, ncap) != 0) return -1;
    }
    const uint32_t mask = r->ht_cap - 1u;
    uint32_t idx = mokv_hash_i32(tok_id) & mask;
    while (r->ht[idx].used && r->ht[idx].token_id != tok_id) {
        idx = (idx + 1u) & mask;
    }
    mokv_posting_bucket_t *b = &r->ht[idx];
    if (!b->used) {
        b->used      = 1u;
        b->token_id  = tok_id;
        b->df        = 0u;
        b->slots     = NULL;
        b->slots_cap = 0u;
        r->ht_used++;
    }
    if (b->df == b->slots_cap) {
        uint32_t ncap = (b->slots_cap == 0u) ? 4u : (b->slots_cap * 2u);
        uint32_t *ns = (uint32_t *)realloc(b->slots, (size_t)ncap * sizeof(uint32_t));
        if (!ns) return -1;
        b->slots     = ns;
        b->slots_cap = ncap;
    }
    b->slots[b->df++] = slot_id;
    return 0;
}

/* Linear-probing backward-shift erase (0 tombstones forever!) */
static void mokv_ht_remove_slot(q4_mokv_router_t *r, int32_t tok_id, uint32_t slot_id) {
    if (!r->ht || r->ht_cap == 0u) return;
    const uint32_t mask = r->ht_cap - 1u;
    uint32_t idx = mokv_hash_i32(tok_id) & mask;
    while (r->ht[idx].used && r->ht[idx].token_id != tok_id) {
        idx = (idx + 1u) & mask;
    }
    if (!r->ht[idx].used) return;
    mokv_posting_bucket_t *b = &r->ht[idx];
    for (uint32_t i = 0u; i < b->df; i++) {
        if (b->slots[i] == slot_id) {
            b->slots[i] = b->slots[b->df - 1u];
            b->df--;
            break;
        }
    }
    if (b->df > 0u) return;

    free(b->slots);
    b->slots = NULL;
    b->slots_cap = 0u;
    b->used = 0u;
    r->ht_used--;

    /* Backward shift subsequent clustered entries to keep linear-probe chains intact */
    uint32_t hole = idx;
    uint32_t cur  = (hole + 1u) & mask;
    while (r->ht[cur].used) {
        uint32_t home = mokv_hash_i32(r->ht[cur].token_id) & mask;
        bool should_move = (cur > hole) ? (home <= hole || home > cur)
                                        : (home <= hole && home > cur);
        if (should_move) {
            r->ht[hole] = r->ht[cur];
            r->ht[cur].used = 0u;
            r->ht[cur].slots = NULL;
            r->ht[cur].slots_cap = 0u;
            r->ht[cur].df = 0u;
            hole = cur;
        }
        cur = (cur + 1u) & mask;
    }
}

q4_mokv_router_t *q4_mokv_router_create(const q4_mokv_router_config_t *cfg,
                                        q4_mokv_tok_decode_fn tok_decoder,
                                        void *tok_decoder_user) {
    q4_mokv_router_t *r = (q4_mokv_router_t *)calloc(1u, sizeof(*r));
    if (!r) return NULL;
    if (cfg) {
        r->cfg = *cfg;
    } else {
        q4_mokv_router_config_default(&r->cfg);
    }
    if (r->cfg.top_k == 0u) r->cfg.top_k = 1u;
    if (r->cfg.top_k > Q4_MOKV_ROUTER_MAX_ACTIVE) r->cfg.top_k = Q4_MOKV_ROUTER_MAX_ACTIVE;
    r->tok_decoder      = tok_decoder;
    r->tok_decoder_user = tok_decoder_user;
    return r;
}

void q4_mokv_router_clear(q4_mokv_router_t *router) {
    if (!router) return;
    if (router->experts) {
        for (uint32_t i = 0u; i < router->experts_cap; i++) {
            free(router->experts[i].token_set);
            free(router->experts[i].key_matrix);
        }
        free(router->experts);
        router->experts     = NULL;
        router->experts_cap = 0u;
    }
    if (router->ht) {
        for (uint32_t i = 0u; i < router->ht_cap; i++) {
            if (router->ht[i].used) free(router->ht[i].slots);
        }
        free(router->ht);
        router->ht     = NULL;
        router->ht_cap = 0u;
    }
    router->n_alive = 0u;
    router->ht_used = 0u;
}

void q4_mokv_router_destroy(q4_mokv_router_t *router) {
    if (!router) return;
    q4_mokv_router_clear(router);
    free(router);
}

uint32_t q4_mokv_router_count(const q4_mokv_router_t *router) {
    return router ? router->n_alive : 0u;
}

static int mokv_cmp_i32(const void *a, const void *b) {
    int32_t va = *(const int32_t *)a;
    int32_t vb = *(const int32_t *)b;
    return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}

static bool mokv_i32_set_contains(const int32_t *sorted, uint32_t n, int32_t target) {
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (sorted[mid] == target) return true;
        if (sorted[mid] < target) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

/* Filter tokens with content-token filter + compound ASCII/Eastern-Arabic numeric coalescing
 * matching mokv/router.py:_filter_tokens() v0.3.1 (plus Harmony Arabic support). */
static int mokv_router_filter_tokens(const q4_mokv_router_t *r,
                                     const int32_t *in_toks,
                                     uint32_t n_in,
                                     int32_t **out_toks,
                                     uint32_t *out_n) {
    *out_toks = NULL;
    *out_n    = 0u;
    if (n_in == 0u) return 0;

    if (!r->cfg.content_token_filter || !r->tok_decoder) {
        int32_t *cp = (int32_t *)malloc((size_t)n_in * sizeof(int32_t));
        if (!cp) return -1;
        memcpy(cp, in_toks, (size_t)n_in * sizeof(int32_t));
        *out_toks = cp;
        *out_n    = n_in;
        return 0;
    }

    int32_t *buf = (int32_t *)malloc((size_t)(n_in + 1u) * sizeof(int32_t));
    if (!buf) return -1;
    uint32_t w = 0u;

    char   num_buf[128];
    size_t num_len = 0u;

    for (uint32_t i = 0u; i < n_in; i++) {
        size_t tlen = 0u;
        const char *tstr = r->tok_decoder(r->tok_decoder_user, in_toks[i], &tlen);
        if (!tstr) tlen = 0u;

        char dtmp[64];
        bool lead_ws = false;
        size_t nd = q4_mokv_extract_digit_token(tstr, tlen, dtmp, sizeof(dtmp), &lead_ws);
        if (nd > 0u) {
            if (lead_ws && num_len > 0u) {
                if (num_len >= 2u) {
                    uint32_t c32 = mokv_crc32(num_buf, num_len) & 0x7FFFFFFEu;
                    buf[w++] = -(int32_t)(1u + c32);
                }
                num_len = 0u;
            }
            for (size_t k = 0u; k < nd && k + 1u < sizeof(dtmp) && num_len + 1u < sizeof(num_buf); k++) {
                num_buf[num_len++] = dtmp[k];
            }
            continue;
        }
        if (num_len > 0u) {
            if (num_len >= 2u) {
                uint32_t c32 = mokv_crc32(num_buf, num_len) & 0x7FFFFFFEu;
                buf[w++] = -(int32_t)(1u + c32);
            }
            num_len = 0u;
        }
        if (q4_mokv_is_content_token(tstr, tlen)) {
            buf[w++] = in_toks[i];
        }
    }
    if (num_len >= 2u) {
        uint32_t c32 = mokv_crc32(num_buf, num_len) & 0x7FFFFFFEu;
        buf[w++] = -(int32_t)(1u + c32);
    }

    if (w == 0u) {
        /* Fallback to unfiltered tokens when all tokens were filtered (router.py:167,291) */
        memcpy(buf, in_toks, (size_t)n_in * sizeof(int32_t));
        w = n_in;
    }
    *out_toks = buf;
    *out_n    = w;
    return 0;
}

static int mokv_make_sorted_unique_i32(const int32_t *src, uint32_t n,
                                       int32_t **out_arr, uint32_t *out_n) {
    *out_arr = NULL;
    *out_n   = 0u;
    if (n == 0u) return 0;
    int32_t *a = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!a) return -1;
    memcpy(a, src, (size_t)n * sizeof(int32_t));
    qsort(a, n, sizeof(int32_t), mokv_cmp_i32);
    uint32_t w = 1u;
    for (uint32_t i = 1u; i < n; i++) {
        if (a[i] != a[w - 1u]) a[w++] = a[i];
    }
    *out_arr = a;
    *out_n   = w;
    return 0;
}

bool q4_mokv_router_remove_expert(q4_mokv_router_t *router, const char *mem_id) {
    if (!router || !mem_id || !mem_id[0]) return false;
    for (uint32_t s = 0u; s < router->experts_cap; s++) {
        mokv_router_expert_t *e = &router->experts[s];
        if (!e->alive || strcmp(e->mem_id, mem_id) != 0) continue;
        for (uint32_t i = 0u; i < e->n_unique_toks; i++) {
            mokv_ht_remove_slot(router, e->token_set[i], s);
        }
        free(e->token_set);
        free(e->key_matrix);
        memset(e, 0, sizeof(*e));
        if (router->n_alive > 0u) router->n_alive--;
        return true;
    }
    return false;
}

int q4_mokv_router_add_expert(q4_mokv_router_t *router,
                              const char *mem_id,
                              const int32_t *token_ids,
                              uint32_t n_tokens,
                              const float *key_matrix_f32,
                              uint32_t n_key_tokens,
                              uint32_t addr_dim,
                              double timestamp,
                              const char *namespace_name,
                              const char *source) {
    if (!router || !mem_id || !mem_id[0] || strlen(mem_id) > Q4_MOKV_MEM_ID_MAX_LEN) return -1;
    if (n_tokens > 0u && !token_ids) return -1;
    if (n_key_tokens > 0u && addr_dim > 0u && !key_matrix_f32) return -1;
    if (n_key_tokens > Q4_MOKV_MAX_KEY_TOKS || addr_dim > Q4_MOKV_MAX_ADDR_DIM) return -1;

    (void)q4_mokv_router_remove_expert(router, mem_id);

    /* Find free slot or grow */
    uint32_t slot = UINT32_MAX;
    for (uint32_t i = 0u; i < router->experts_cap; i++) {
        if (!router->experts[i].alive) {
            slot = i;
            break;
        }
    }
    if (slot == UINT32_MAX) {
        uint32_t ncap = (router->experts_cap == 0u) ? 32u : (router->experts_cap * 2u);
        mokv_router_expert_t *ne = (mokv_router_expert_t *)realloc(
            router->experts, (size_t)ncap * sizeof(*ne));
        if (!ne) return -1;
        memset(ne + router->experts_cap, 0,
               (size_t)(ncap - router->experts_cap) * sizeof(*ne));
        slot = router->experts_cap;
        router->experts     = ne;
        router->experts_cap = ncap;
    }

    int32_t *filt = NULL;
    uint32_t n_filt = 0u;
    if (mokv_router_filter_tokens(router, token_ids, n_tokens, &filt, &n_filt) != 0) {
        return -1;
    }
    int32_t *tset = NULL;
    uint32_t n_uniq = 0u;
    int u_rc = mokv_make_sorted_unique_i32(filt, n_filt, &tset, &n_uniq);
    free(filt);
    if (u_rc != 0) return -1;

    float *km = NULL;
    if (n_key_tokens > 0u && addr_dim > 0u) {
        size_t ke = (size_t)n_key_tokens * (size_t)addr_dim;
        km = (float *)malloc(ke * sizeof(float));
        if (!km) {
            free(tset);
            return -1;
        }
        for (uint32_t r = 0u; r < n_key_tokens; r++) {
            const float *src_r = key_matrix_f32 + (size_t)r * (size_t)addr_dim;
            float       *dst_r = km + (size_t)r * (size_t)addr_dim;
            double sum2 = 0.0;
            for (uint32_t d = 0u; d < addr_dim; d++) {
                float v = mokv_finite_f32(src_r[d]);
                sum2 += (double)v * (double)v;
            }
            double norm = sqrt(sum2);
            float inv = (norm > 1e-6) ? (float)(1.0 / norm) : 0.0f;
            for (uint32_t d = 0u; d < addr_dim; d++) {
                dst_r[d] = mokv_finite_f32(src_r[d]) * inv;
            }
        }
    }

    /* Insert posting entries (rollback on OOM!) */
    for (uint32_t i = 0u; i < n_uniq; i++) {
        if (mokv_ht_insert_slot(router, tset[i], slot) != 0) {
            for (uint32_t j = 0u; j < i; j++) {
                mokv_ht_remove_slot(router, tset[j], slot);
            }
            free(tset);
            free(km);
            return -1;
        }
    }

    mokv_router_expert_t *e = &router->experts[slot];
    memset(e, 0, sizeof(*e));
    e->alive = true;
    snprintf(e->mem_id, sizeof(e->mem_id), "%s", mem_id);
    snprintf(e->namespace_name, sizeof(e->namespace_name), "%s",
             (namespace_name && namespace_name[0]) ? namespace_name : "default");
    snprintf(e->source, sizeof(e->source), "%s", source ? source : "");
    e->timestamp     = isfinite(timestamp) ? timestamp : 0.0;
    e->token_set     = tset;
    e->n_unique_toks = n_uniq;
    e->key_matrix    = km;
    e->n_key_tokens  = (km != NULL) ? n_key_tokens : 0u;
    e->addr_dim      = (km != NULL) ? addr_dim : 0u;
    router->n_alive++;
    return 0;
}

static double mokv_router_idf(const q4_mokv_router_t *r, int32_t tok_id) {
    const double n = (double)((r->n_alive > 0u) ? r->n_alive : 1u);
    const mokv_posting_bucket_t *b = mokv_ht_find(r, tok_id);
    const double df = b ? (double)b->df : 0.0;
    return log((n + 1.0) / (df + 1.0)) + 1.0;
}

static double mokv_router_dynamic_z0(const q4_mokv_router_t *r, uint32_t n_experts) {
    if (r->cfg.z0 > 0.0) return r->cfg.z0;
    if (n_experts <= 1u) return 0.0;
    if (n_experts <= 3u) return 0.90;
    double val = 0.50 + 0.60 * sqrt(2.0 * log((double)(n_experts < 2u ? 2u : n_experts)));
    if (val < 1.35) val = 1.35;
    if (val > 4.50) val = 4.50;
    return val;
}

static double mokv_router_pair_overlap(const q4_mokv_router_t *r,
                                       const mokv_router_expert_t *a,
                                       const mokv_router_expert_t *b) {
    if (a->n_unique_toks == 0u || b->n_unique_toks == 0u) return 0.0;
    double inter_w = 0.0, w_a = 0.0, w_b = 0.0;
    uint32_t i = 0u, j = 0u;
    while (i < a->n_unique_toks && j < b->n_unique_toks) {
        if (a->token_set[i] == b->token_set[j]) {
            double w = mokv_router_idf(r, a->token_set[i]);
            inter_w += w;
            w_a += w;
            w_b += w;
            i++;
            j++;
        } else if (a->token_set[i] < b->token_set[j]) {
            w_a += mokv_router_idf(r, a->token_set[i]);
            i++;
        } else {
            w_b += mokv_router_idf(r, b->token_set[j]);
            j++;
        }
    }
    while (i < a->n_unique_toks) w_a += mokv_router_idf(r, a->token_set[i++]);
    while (j < b->n_unique_toks) w_b += mokv_router_idf(r, b->token_set[j++]);
    double denom = (w_a < w_b) ? w_a : w_b;
    return (denom > 1e-12) ? (inter_w / denom) : 0.0;
}

static double mokv_router_novelty_scale(const q4_mokv_router_t *r,
                                        const mokv_router_expert_t *e,
                                        const int32_t *open_set,
                                        uint32_t n_open) {
    const double tau = r->cfg.novelty_tau;
    if (tau <= 0.0 || n_open == 0u || e->n_unique_toks == 0u) return 1.0;
    double total_w = 0.0, novel_w = 0.0;
    for (uint32_t i = 0u; i < e->n_unique_toks; i++) {
        double w = mokv_router_idf(r, e->token_set[i]);
        total_w += w;
        if (!mokv_i32_set_contains(open_set, n_open, e->token_set[i])) {
            novel_w += w;
        }
    }
    if (total_w <= 1e-12) return 1.0;
    double ratio = (novel_w / total_w) / tau;
    return (ratio < 1.0) ? ratio : 1.0;
}

typedef struct mokv_qtok_wt {
    int32_t tok;
    double  wt;
    double  idf;
} mokv_qtok_wt_t;

typedef struct mokv_qwindow {
    mokv_qtok_wt_t *items;
    uint32_t        count;
    double          idf_sum;
} mokv_qwindow_t;

static void mokv_qwindows_free(mokv_qwindow_t *wins, uint32_t n_wins) {
    if (!wins) return;
    for (uint32_t i = 0u; i < n_wins; i++) free(wins[i].items);
    free(wins);
}

static int mokv_qwindow_build(const q4_mokv_router_t *r,
                              const int32_t *toks,
                              uint32_t n_toks,
                              double gamma,
                              mokv_qwindow_t *out_w) {
    memset(out_w, 0, sizeof(*out_w));
    if (n_toks == 0u) return 0;
    mokv_qtok_wt_t *items = (mokv_qtok_wt_t *)malloc((size_t)n_toks * sizeof(*items));
    if (!items) return -1;
    uint32_t cnt = 0u;
    for (uint32_t idx = 0u; idx < n_toks; idx++) {
        double dec = (gamma < 1.0) ? pow(gamma, (double)(n_toks - 1u - idx)) : 1.0;
        int32_t t  = toks[idx];
        bool found = false;
        for (uint32_t k = 0u; k < cnt; k++) {
            if (items[k].tok == t) {
                if (dec > items[k].wt) items[k].wt = dec;
                found = true;
                break;
            }
        }
        if (!found) {
            items[cnt].tok = t;
            items[cnt].wt  = dec;
            items[cnt].idf = mokv_router_idf(r, t);
            cnt++;
        }
    }
    double isum = 0.0;
    for (uint32_t k = 0u; k < cnt; k++) isum += items[k].idf * items[k].wt;
    out_w->items   = items;
    out_w->count   = cnt;
    out_w->idf_sum = isum;
    return 0;
}

static int mokv_cmp_f64_desc(const void *a, const void *b) {
    double va = *(const double *)a;
    double vb = *(const double *)b;
    return (va > vb) ? -1 : ((va < vb) ? 1 : 0);
}

typedef struct mokv_cand_with_slot {
    q4_mokv_route_candidate_t c;
    uint32_t                  slot;
} mokv_cand_with_slot_t;

static int mokv_cmp_cand_desc(const void *pa, const void *pb) {
    const mokv_cand_with_slot_t *a = (const mokv_cand_with_slot_t *)pa;
    const mokv_cand_with_slot_t *b = (const mokv_cand_with_slot_t *)pb;
    if (a->c.effective_score > b->c.effective_score) return -1;
    if (a->c.effective_score < b->c.effective_score) return 1;
    if (a->c.raw_score > b->c.raw_score) return -1;
    if (a->c.raw_score < b->c.raw_score) return 1;
    return strcmp(a->c.mem_id, b->c.mem_id);
}

static bool mokv_state_has_active(const q4_mokv_decode_state_t *st, const char *mem_id) {
    if (!st) return false;
    for (uint32_t i = 0u; i < st->n_active; i++) {
        if (strcmp(st->active_ids[i], mem_id) == 0) return true;
    }
    return false;
}

static double mokv_sorted_at_desc(const double *sorted_desc, uint32_t n_scored, uint32_t idx) {
    return (idx < n_scored) ? sorted_desc[idx] : 0.0;
}

int q4_mokv_router_route(const q4_mokv_router_t *router,
                         const int32_t *query_tokens,
                         uint32_t n_query_tokens,
                         const float *query_embeddings,
                         uint32_t n_query_embs,
                         uint32_t emb_dim,
                         const int32_t *open_prompt_tokens,
                         uint32_t n_open_prompt_tokens,
                         const char *namespace_filter,
                         q4_mokv_decode_state_t *state,
                         bool is_step0,
                         q4_mokv_route_decision_t *out_dec) {
    if (!router || !out_dec) return -1;
    memset(out_dec, 0, sizeof(*out_dec));
    out_dec->abstained = true;

    /* Count namespace experts and collect timestamp bounds */
    uint32_t total_n = 0u;
    double ts_min = DBL_MAX, ts_max = -DBL_MAX;
    for (uint32_t s = 0u; s < router->experts_cap; s++) {
        const mokv_router_expert_t *e = &router->experts[s];
        if (!e->alive) continue;
        if (namespace_filter && strcmp(e->namespace_name, namespace_filter) != 0) continue;
        total_n++;
        if (e->timestamp < ts_min) ts_min = e->timestamp;
        if (e->timestamp > ts_max) ts_max = e->timestamp;
    }

    if (total_n == 0u || !query_tokens || n_query_tokens == 0u) {
        out_dec->z_threshold = mokv_router_dynamic_z0(router, total_n > 0u ? total_n : 1u);
        if (state) {
            state->empty_streak++;
            if (state->empty_streak > router->cfg.grace_steps) {
                state->n_active = 0u;
            }
        }
        return 0;
    }

    /* 1. Content-token filtering + Step-0 sliding windows / rolling decode window */
    int32_t *filtered_q = NULL;
    uint32_t n_filt_q = 0u;
    if (mokv_router_filter_tokens(router, query_tokens, n_query_tokens,
                                  &filtered_q, &n_filt_q) != 0) {
        return -1;
    }

    mokv_qwindow_t *wins = NULL;
    uint32_t n_wins = 0u;
    if (is_step0 && router->cfg.step0_window > 0u && n_filt_q > router->cfg.step0_window) {
        const uint32_t sw = router->cfg.step0_window;
        const uint32_t st = (router->cfg.step0_stride > 0u) ? router->cfg.step0_stride : 1u;
        const uint32_t max_w = (n_filt_q / st) + 2u;
        wins = (mokv_qwindow_t *)calloc(max_w, sizeof(*wins));
        if (!wins) {
            free(filtered_q);
            return -1;
        }
        for (uint32_t start = 0u; start < n_filt_q; start += st) {
            uint32_t clen = (start + sw <= n_filt_q) ? sw : (n_filt_q - start);
            if (clen < 4u && start > 0u) break;
            if (mokv_qwindow_build(router, filtered_q + start, clen, 1.0, &wins[n_wins]) != 0) {
                mokv_qwindows_free(wins, n_wins);
                free(filtered_q);
                return -1;
            }
            n_wins++;
        }
    } else {
        wins = (mokv_qwindow_t *)calloc(1u, sizeof(*wins));
        if (!wins) {
            free(filtered_q);
            return -1;
        }
        const int32_t *qptr = filtered_q;
        uint32_t qlen = n_filt_q;
        double gamma = 1.0;
        if (is_step0) {
            gamma = router->cfg.step0_gamma;
        } else if (router->cfg.window_tokens > 0u && qlen > router->cfg.window_tokens) {
            qptr += (qlen - router->cfg.window_tokens);
            qlen  = router->cfg.window_tokens;
        }
        if (mokv_qwindow_build(router, qptr, qlen, gamma, &wins[0]) != 0) {
            mokv_qwindows_free(wins, 1u);
            free(filtered_q);
            return -1;
        }
        n_wins = 1u;
    }
    free(filtered_q);

    /* Open-prompt unique filtered token set for Residual-Novelty Gate */
    int32_t *open_set = NULL;
    uint32_t n_open = 0u;
    if (open_prompt_tokens && n_open_prompt_tokens > 0u && router->cfg.novelty_tau > 0.0) {
        int32_t *ofilt = NULL;
        uint32_t n_of = 0u;
        if (mokv_router_filter_tokens(router, open_prompt_tokens, n_open_prompt_tokens,
                                      &ofilt, &n_of) != 0) {
            mokv_qwindows_free(wins, n_wins);
            return -1;
        }
        int orc = mokv_make_sorted_unique_i32(ofilt, n_of, &open_set, &n_open);
        free(ofilt);
        if (orc != 0) {
            mokv_qwindows_free(wins, n_wins);
            return -1;
        }
    }

    bool any_win_min_hits = false;
    for (uint32_t wi = 0u; wi < n_wins; wi++) {
        if (wins[wi].count >= router->cfg.min_hits) {
            any_win_min_hits = true;
            break;
        }
    }
    const bool use_min_hits = (router->tok_decoder != NULL) &&
                              (router->cfg.min_hits > 1u) &&
                              any_win_min_hits;

    /* Optional normalized query embeddings */
    float   *q_emb = NULL;
    uint32_t q_emb_rows = 0u;
    if (query_embeddings && n_query_embs > 0u && emb_dim > 0u) {
        uint32_t start_r = 0u;
        q_emb_rows = n_query_embs;
        if (!is_step0 && router->cfg.window_tokens > 0u && q_emb_rows > router->cfg.window_tokens) {
            start_r = q_emb_rows - router->cfg.window_tokens;
            q_emb_rows = router->cfg.window_tokens;
        }
        q_emb = (float *)malloc((size_t)q_emb_rows * (size_t)emb_dim * sizeof(float));
        if (!q_emb) {
            free(open_set);
            mokv_qwindows_free(wins, n_wins);
            return -1;
        }
        for (uint32_t r = 0u; r < q_emb_rows; r++) {
            const float *src_r = query_embeddings + (size_t)(start_r + r) * (size_t)emb_dim;
            float       *dst_r = q_emb + (size_t)r * (size_t)emb_dim;
            double sum2 = 0.0;
            for (uint32_t d = 0u; d < emb_dim; d++) {
                float v = mokv_finite_f32(src_r[d]);
                sum2 += (double)v * (double)v;
            }
            double norm = sqrt(sum2);
            float inv = (norm > 1e-6) ? (float)(1.0 / norm) : 0.0f;
            for (uint32_t d = 0u; d < emb_dim; d++) {
                dst_r[d] = mokv_finite_f32(src_r[d]) * inv;
            }
        }
    }

    /* 2. Inverted-index candidate pruning for N > 64 when IDF-only */
    uint32_t *cand_slots = NULL;
    uint32_t  n_cand_slots = 0u;
    if (!q_emb && total_n > 64u) {
        /* Deduplicate union of query tokens across windows */
        uint32_t max_u = 0u;
        for (uint32_t wi = 0u; wi < n_wins; wi++) max_u += wins[wi].count;
        int32_t *u_raw = (int32_t *)malloc((size_t)(max_u > 0u ? max_u : 1u) * sizeof(int32_t));
        int32_t *u_set = NULL;
        uint32_t n_u   = 0u;
        uint32_t *hit_cnt = (uint32_t *)calloc(router->experts_cap, sizeof(uint32_t));
        uint32_t *touched = (uint32_t *)malloc((size_t)router->experts_cap * sizeof(uint32_t));
        if (!u_raw || !hit_cnt || !touched) {
            free(u_raw);
            free(hit_cnt);
            free(touched);
            free(q_emb);
            free(open_set);
            mokv_qwindows_free(wins, n_wins);
            return -1;
        }
        uint32_t uw = 0u;
        for (uint32_t wi = 0u; wi < n_wins; wi++) {
            for (uint32_t k = 0u; k < wins[wi].count; k++) u_raw[uw++] = wins[wi].items[k].tok;
        }
        int urc = mokv_make_sorted_unique_i32(u_raw, uw, &u_set, &n_u);
        free(u_raw);
        if (urc != 0) {
            free(hit_cnt);
            free(touched);
            free(q_emb);
            free(open_set);
            mokv_qwindows_free(wins, n_wins);
            return -1;
        }
        uint32_t n_touched = 0u;
        for (uint32_t ui = 0u; ui < n_u; ui++) {
            const mokv_posting_bucket_t *b = mokv_ht_find(router, u_set[ui]);
            if (!b) continue;
            for (uint32_t pi = 0u; pi < b->df; pi++) {
                uint32_t s = b->slots[pi];
                if (s < router->experts_cap) {
                    if (hit_cnt[s] == 0u) touched[n_touched++] = s;
                    hit_cnt[s]++;
                }
            }
        }
        free(u_set);

        const uint32_t min_req = use_min_hits ? router->cfg.min_hits : 1u;
        if (state) {
            for (uint32_t ai = 0u; ai < state->n_active; ai++) {
                for (uint32_t s = 0u; s < router->experts_cap; s++) {
                    if (router->experts[s].alive &&
                        strcmp(router->experts[s].mem_id, state->active_ids[ai]) == 0) {
                        if (hit_cnt[s] == 0u) touched[n_touched++] = s;
                        if (hit_cnt[s] < min_req) hit_cnt[s] = min_req;
                        break;
                    }
                }
            }
        }
        cand_slots = (uint32_t *)malloc((size_t)(n_touched > 0u ? n_touched : 1u) * sizeof(uint32_t));
        if (!cand_slots) {
            free(hit_cnt);
            free(touched);
            free(q_emb);
            free(open_set);
            mokv_qwindows_free(wins, n_wins);
            return -1;
        }
        for (uint32_t ti = 0u; ti < n_touched; ti++) {
            uint32_t s = touched[ti];
            const mokv_router_expert_t *e = &router->experts[s];
            if (!e->alive || hit_cnt[s] < min_req) continue;
            if (namespace_filter && strcmp(e->namespace_name, namespace_filter) != 0) continue;
            cand_slots[n_cand_slots++] = s;
        }
        free(hit_cnt);
        free(touched);
    } else {
        cand_slots = (uint32_t *)malloc((size_t)total_n * sizeof(uint32_t));
        if (!cand_slots) {
            free(q_emb);
            free(open_set);
            mokv_qwindows_free(wins, n_wins);
            return -1;
        }
        for (uint32_t s = 0u; s < router->experts_cap; s++) {
            const mokv_router_expert_t *e = &router->experts[s];
            if (!e->alive) continue;
            if (namespace_filter && strcmp(e->namespace_name, namespace_filter) != 0) continue;
            cand_slots[n_cand_slots++] = s;
        }
    }

    /* 3. Score candidate experts */
    mokv_cand_with_slot_t *cands = (mokv_cand_with_slot_t *)calloc(
        n_cand_slots > 0u ? n_cand_slots : 1u, sizeof(*cands));
    double *raw_desc = (double *)calloc(n_cand_slots > 0u ? n_cand_slots : 1u, sizeof(double));
    if (!cands || !raw_desc) {
        free(cands);
        free(raw_desc);
        free(cand_slots);
        free(q_emb);
        free(open_set);
        mokv_qwindows_free(wins, n_wins);
        return -1;
    }

    const double ts_span = ts_max - ts_min;
    for (uint32_t ci = 0u; ci < n_cand_slots; ci++) {
        const uint32_t s = cand_slots[ci];
        const mokv_router_expert_t *e = &router->experts[s];

        double best_idf = 0.0;
        for (uint32_t wi = 0u; wi < n_wins; wi++) {
            if (wins[wi].idf_sum <= 1e-12) continue;
            uint32_t hits = 0u;
            double inter_w = 0.0;
            for (uint32_t k = 0u; k < wins[wi].count; k++) {
                if (mokv_i32_set_contains(e->token_set, e->n_unique_toks, wins[wi].items[k].tok)) {
                    inter_w += wins[wi].items[k].idf * wins[wi].items[k].wt;
                    hits++;
                }
            }
            if (use_min_hits && hits < router->cfg.min_hits) continue;
            double sc = inter_w / wins[wi].idf_sum;
            if (sc > best_idf) best_idf = sc;
        }

        double emb_score = 0.0;
        bool emb_matched = (q_emb != NULL && e->key_matrix != NULL && e->addr_dim == emb_dim);
        if (emb_matched) {
            double sum_max = 0.0;
            for (uint32_t qi = 0u; qi < q_emb_rows; qi++) {
                const float *qr = q_emb + (size_t)qi * (size_t)emb_dim;
                double best_dot = -2.0;
                for (uint32_t ki = 0u; ki < e->n_key_tokens; ki++) {
                    const float *kr = e->key_matrix + (size_t)ki * (size_t)emb_dim;
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < emb_dim; d++) {
                        dot += (double)qr[d] * (double)kr[d];
                    }
                    if (dot > best_dot) best_dot = dot;
                }
                sum_max += best_dot;
            }
            emb_score = sum_max / (double)q_emb_rows;
            if (emb_score < 0.0) emb_score = 0.0;
        }

        double base = emb_matched
                    ? ((1.0 - router->cfg.emb_weight) * best_idf + router->cfg.emb_weight * emb_score)
                    : best_idf;
        double nov = mokv_router_novelty_scale(router, e, open_set, n_open);
        double raw = base * nov;
        double tb  = (router->cfg.time_bonus > 0.0 && ts_span > 1e-9)
                   ? (router->cfg.time_bonus * ((e->timestamp - ts_min) / ts_span))
                   : 0.0;

        raw_desc[ci] = raw;
        cands[ci].slot              = s;
        snprintf(cands[ci].c.mem_id, sizeof(cands[ci].c.mem_id), "%s", e->mem_id);
        snprintf(cands[ci].c.source, sizeof(cands[ci].c.source), "%s", e->source);
        cands[ci].c.raw_score       = raw;
        cands[ci].c.effective_score = raw + tb;
        cands[ci].c.idf_score       = best_idf;
        cands[ci].c.emb_score       = emb_score;
        cands[ci].c.novelty_scale   = nov;
        cands[ci].c.time_bonus      = tb;
    }

    /* 4. Exact full-bank population median + background-only mean & std (incl. n_zero zeros!) */
    if (n_cand_slots > 1u) {
        qsort(raw_desc, n_cand_slots, sizeof(double), mokv_cmp_f64_desc);
    }
    const double median_s = 0.5 * (mokv_sorted_at_desc(raw_desc, n_cand_slots, (total_n - 1u) / 2u) +
                                   mokv_sorted_at_desc(raw_desc, n_cand_slots, total_n / 2u));

    uint32_t bg_skip = 0u;
    if (total_n >= 4u) {
        uint32_t k_skip = (router->cfg.top_k > 1u) ? router->cfg.top_k : 1u;
        bg_skip = (k_skip < total_n - 2u) ? k_skip : (total_n - 2u);
    }
    const uint32_t bg_n = total_n - bg_skip;
    double sum_bg = 0.0;
    for (uint32_t i = bg_skip; i < n_cand_slots; i++) sum_bg += raw_desc[i];
    double mean_s = (bg_n > 0u) ? (sum_bg / (double)bg_n) : 0.0;

    double var_bg = 0.0;
    for (uint32_t i = bg_skip; i < n_cand_slots; i++) {
        double d = raw_desc[i] - mean_s;
        var_bg += d * d;
    }
    const uint32_t bg_zeros = (total_n > n_cand_slots)
                            ? (total_n - (bg_skip > n_cand_slots ? bg_skip : n_cand_slots))
                            : 0u;
    var_bg += (double)bg_zeros * mean_s * mean_s;
    double std_s = (bg_n > 0u) ? sqrt(var_bg / (double)bg_n) : 0.0;
    if (std_s < 0.015) std_s = 0.015;

    /* Large-bank (N >= 100) matched-candidate background std guard (router.py:379-384) */
    const uint32_t min_m = (router->cfg.top_k + 2u > 4u) ? (router->cfg.top_k + 2u) : 4u;
    if (total_n >= 100u && n_cand_slots >= min_m) {
        uint32_t m_skip = (router->cfg.top_k > 1u) ? router->cfg.top_k : 1u;
        if (m_skip > n_cand_slots - 2u) m_skip = n_cand_slots - 2u;
        uint32_t m_n = n_cand_slots - m_skip;
        double m_sum = 0.0;
        for (uint32_t i = m_skip; i < n_cand_slots; i++) m_sum += raw_desc[i];
        double m_mean = m_sum / (double)m_n;
        double m_var  = 0.0;
        for (uint32_t i = m_skip; i < n_cand_slots; i++) {
            double d = raw_desc[i] - m_mean;
            m_var += d * d;
        }
        double m_std = sqrt(m_var / (double)m_n);
        if (m_mean > mean_s) mean_s = m_mean;
        if (m_std > std_s) std_s = m_std;
    }

    const double z0 = mokv_router_dynamic_z0(router, total_n);
    const double eff_min_raw = router->cfg.min_raw +
        ((total_n > 10u) ? (0.025 * log10((double)total_n / 10.0)) : 0.0);

    for (uint32_t ci = 0u; ci < n_cand_slots; ci++) {
        cands[ci].c.z_score = (cands[ci].c.raw_score - mean_s) / std_s;
    }
    if (n_cand_slots > 1u) {
        qsort(cands, n_cand_slots, sizeof(*cands), mokv_cmp_cand_desc);
    }

    /* 5. Filter passing candidates + Asymmetric Switch Hysteresis + MMR Gate */
    uint32_t *pass_idx = (uint32_t *)malloc((size_t)(n_cand_slots > 0u ? n_cand_slots : 1u) * sizeof(uint32_t));
    if (!pass_idx) {
        free(cands);
        free(raw_desc);
        free(cand_slots);
        free(q_emb);
        free(open_set);
        mokv_qwindows_free(wins, n_wins);
        return -1;
    }
    uint32_t n_pass = 0u;
    for (uint32_t ci = 0u; ci < n_cand_slots; ci++) {
        bool is_act = mokv_state_has_active(state, cands[ci].c.mem_id);
        double eff_z = cands[ci].c.z_score + (is_act ? router->cfg.hyst_z : 0.0);
        bool ok_z   = (eff_z >= z0) || (total_n <= 2u && cands[ci].c.raw_score >= eff_min_raw);
        bool ok_raw = (cands[ci].c.raw_score >= eff_min_raw);
        bool ok_mrg = ((cands[ci].c.raw_score - median_s) >= router->cfg.min_margin) || (total_n <= 1u);
        if (ok_z && ok_raw && ok_mrg) {
            pass_idx[n_pass++] = ci;
        }
    }

    /* Asymmetric Switch Hysteresis for top-1 stability */
    if (state && state->n_active > 0u && n_pass > 0u &&
        !mokv_state_has_active(state, cands[pass_idx[0]].c.mem_id)) {
        for (uint32_t pi = 1u; pi < n_pass; pi++) {
            uint32_t bci = pass_idx[pi];
            if (mokv_state_has_active(state, cands[bci].c.mem_id)) {
                if ((cands[pass_idx[0]].c.effective_score - cands[bci].c.effective_score) <
                    router->cfg.switch_margin) {
                    memmove(pass_idx + 1u, pass_idx, (size_t)pi * sizeof(uint32_t));
                    pass_idx[0] = bci;
                    cands[bci].c.hysteresis_kept = true;
                }
                break;
            }
        }
    }

    uint32_t sel_cidx[Q4_MOKV_ROUTER_MAX_ACTIVE];
    uint32_t n_sel = 0u;
    for (uint32_t pi = 0u; pi < n_pass && n_sel < router->cfg.top_k; pi++) {
        uint32_t ci = pass_idx[pi];
        if (n_sel > 0u && router->cfg.secondary_ratio > 0.0) {
            if (cands[ci].c.raw_score < cands[sel_cidx[0]].c.raw_score * router->cfg.secondary_ratio) {
                continue;
            }
        }
        if (n_sel > 0u && router->cfg.mmr_overlap > 0.0) {
            const char *rej_by = NULL;
            const mokv_router_expert_t *ec = &router->experts[cands[ci].slot];
            for (uint32_t si = 0u; si < n_sel; si++) {
                const mokv_router_expert_t *ep = &router->experts[cands[sel_cidx[si]].slot];
                double ov = mokv_router_pair_overlap(router, ec, ep);
                if (ov >= router->cfg.mmr_overlap) {
                    rej_by = ep->mem_id;
                    break;
                }
            }
            if (rej_by) {
                snprintf(cands[ci].c.mmr_rejected_by, sizeof(cands[ci].c.mmr_rejected_by), "%s", rej_by);
                continue;
            }
        }
        cands[ci].c.selected = true;
        sel_cidx[n_sel++] = ci;
    }

    out_dec->n_selected   = n_sel;
    out_dec->abstained    = (n_sel == 0u);
    out_dec->z_threshold  = z0;
    out_dec->median_score = median_s;
    for (uint32_t si = 0u; si < n_sel; si++) {
        snprintf(out_dec->selected_ids[si], sizeof(out_dec->selected_ids[si]),
                 "%s", cands[sel_cidx[si]].c.mem_id);
    }

    if (n_cand_slots > 0u) {
        out_dec->candidates = (q4_mokv_route_candidate_t *)malloc(
            (size_t)n_cand_slots * sizeof(q4_mokv_route_candidate_t));
        if (!out_dec->candidates) {
            free(pass_idx);
            free(cands);
            free(raw_desc);
            free(cand_slots);
            free(q_emb);
            free(open_set);
            mokv_qwindows_free(wins, n_wins);
            return -1;
        }
        for (uint32_t ci = 0u; ci < n_cand_slots; ci++) {
            out_dec->candidates[ci] = cands[ci].c;
        }
        out_dec->n_candidates = n_cand_slots;
    }

    /* 6. Update decode hysteresis state + grace period */
    if (state) {
        if (n_sel > 0u) {
            state->n_active     = n_sel;
            state->empty_streak = 0u;
            for (uint32_t si = 0u; si < n_sel; si++) {
                snprintf(state->active_ids[si], sizeof(state->active_ids[si]),
                         "%s", cands[sel_cidx[si]].c.mem_id);
                state->active_raw_scores[si] = cands[sel_cidx[si]].c.raw_score;
            }
        } else {
            state->empty_streak++;
            if (state->empty_streak > router->cfg.grace_steps) {
                state->n_active = 0u;
            }
        }
    }

    free(pass_idx);
    free(cands);
    free(raw_desc);
    free(cand_slots);
    free(q_emb);
    free(open_set);
    mokv_qwindows_free(wins, n_wins);
    return 0;
}

/* =========================================================================
 * 6. Sharded Atomic Disk Store (Superseding, Exact Unlearning & Elastic LRU)
 * ========================================================================= */

#define MOKV_META_MAGIC 0x544D4B4Du /* "MKMT" LE */
#define MOKV_META_VER   1u
#define MOKV_META_HDR_B 32u

typedef struct mokv_lru_node {
    char                  mem_id[Q4_MOKV_MEM_ID_MAX_LEN + 1u];
    uint8_t              *raw_bytes;
    size_t                raw_len;
    struct mokv_lru_node *prev;
    struct mokv_lru_node *next;
} mokv_lru_node_t;

struct q4_mokv_store {
    char             root_dir[512];
    uint8_t          model_identify[Q4_MOKV_MODEL_ID_BYTES];
    char             model_hex[Q4_MOKV_MODEL_ID_HEX_LEN + 1u];
    uint64_t         lru_max_bytes;
    double           supersede_jaccard;

    mokv_lru_node_t *lru_head; /* MRU */
    mokv_lru_node_t *lru_tail; /* LRU */
    uint32_t         lru_entries;
    uint64_t         lru_bytes;
    uint64_t         tmp_seq;

    uint64_t         stat_lru_hits;
    uint64_t         stat_lru_misses;
    uint64_t         stat_lru_evictions;
    uint64_t         stat_upserts;
    uint64_t         stat_superseded;
    uint64_t         stat_forgets;
    uint64_t         stat_trims;
    uint64_t         stat_trim_bytes;
};

void q4_mokv_meta_free(q4_mokv_meta_t *meta) {
    if (!meta) return;
    free(meta->text);
    free(meta->token_ids);
    memset(meta, 0, sizeof(*meta));
}

bool q4_mokv_validate_mem_id(const char *mem_id) {
    if (!mem_id) return false;
    size_t len = strlen(mem_id);
    if (len < Q4_MOKV_MEM_ID_MIN_LEN || len > Q4_MOKV_MEM_ID_MAX_LEN) return false;
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)mem_id[i];
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                  (c >= 'A' && c <= 'F') || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

void q4_mokv_derive_mem_id(const q4_mokv_snapshot_t *snap, char out_mem_id[33]) {
    if (!out_mem_id) return;
    out_mem_id[0] = '\0';
    if (!snap) return;
    mokv_sha256_ctx_t sha;
    mokv_sha256_init(&sha);
    const size_t ke = (size_t)snap->n_key_tokens * (size_t)snap->addr_dim;
    if (ke > 0u && snap->key_matrix) {
        uint8_t le4[4];
        for (size_t i = 0u; i < ke; i++) {
            uint32_t bits = 0u;
            float v = mokv_finite_f32(snap->key_matrix[i]);
            memcpy(&bits, &v, sizeof(bits));
            mokv_wr_u32_le(le4, bits);
            mokv_sha256_update(&sha, le4, 4u);
        }
    }
    uint8_t sl4[4];
    mokv_wr_u32_le(sl4, snap->seq_len);
    mokv_sha256_update(&sha, sl4, 4u);
    uint8_t dig[32];
    mokv_sha256_final(&sha, dig);
    mokv_bytes_to_hex(dig, 16u, out_mem_id); /* 32 hex chars matching store.py */
}

static int mokv_mkdir_p(const char *path) {
    char tmp[1024];
    size_t len = strlen(path);
    if (len == 0u || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    while (len > 1u && tmp[len - 1u] == '/') tmp[--len] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int mokv_atomic_write_file(q4_mokv_store_t *st, const char *dst_path,
                                  const uint8_t *data, size_t len) {
    const char *slash = strrchr(dst_path, '/');
    if (slash && slash > dst_path) {
        char dir[1024];
        size_t dlen = (size_t)(slash - dst_path);
        if (dlen >= sizeof(dir)) return -1;
        memcpy(dir, dst_path, dlen);
        dir[dlen] = '\0';
        if (mokv_mkdir_p(dir) != 0) return -1;
    }
    char tmp_path[1152];
    st->tmp_seq++;
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.%d.%llu.tmp",
                     dst_path, (int)getpid(), (unsigned long long)st->tmp_seq);
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) return -1;

    int fd = open(tmp_path, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    size_t done = 0u;
    while (done < len) {
        ssize_t w = write(fd, data + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            close(fd);
            (void)unlink(tmp_path);
            return -1;
        }
        done += (size_t)w;
    }
    if (fsync(fd) != 0) {
        close(fd);
        (void)unlink(tmp_path);
        return -1;
    }
    if (close(fd) != 0) {
        (void)unlink(tmp_path);
        return -1;
    }
    if (rename(tmp_path, dst_path) != 0) {
        (void)unlink(tmp_path);
        return -1;
    }
    return 0;
}

static int mokv_store_build_path(const q4_mokv_store_t *st,
                                 const char *mem_id,
                                 const char *ext,
                                 char *out,
                                 size_t out_cap) {
    if (!q4_mokv_validate_mem_id(mem_id)) return -1;
    int n = snprintf(out, out_cap, "%s/%s/%c%c/%c%c/%s%s",
                     st->root_dir, st->model_hex,
                     mem_id[0], mem_id[1], mem_id[2], mem_id[3],
                     mem_id, ext);
    return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
}

/* LRU helpers */
static void mokv_lru_unlink(q4_mokv_store_t *st, mokv_lru_node_t *nd) {
    if (nd->prev) nd->prev->next = nd->next;
    else st->lru_head = nd->next;
    if (nd->next) nd->next->prev = nd->prev;
    else st->lru_tail = nd->prev;
    nd->prev = nd->next = NULL;
}

static void mokv_lru_push_front(q4_mokv_store_t *st, mokv_lru_node_t *nd) {
    nd->prev = NULL;
    nd->next = st->lru_head;
    if (st->lru_head) st->lru_head->prev = nd;
    else st->lru_tail = nd;
    st->lru_head = nd;
}

static void mokv_lru_remove_id(q4_mokv_store_t *st, const char *mem_id) {
    for (mokv_lru_node_t *cur = st->lru_head; cur; cur = cur->next) {
        if (strcmp(cur->mem_id, mem_id) == 0) {
            mokv_lru_unlink(st, cur);
            if (st->lru_bytes >= (uint64_t)cur->raw_len) st->lru_bytes -= (uint64_t)cur->raw_len;
            else st->lru_bytes = 0ULL;
            if (st->lru_entries > 0u) st->lru_entries--;
            free(cur->raw_bytes);
            free(cur);
            return;
        }
    }
}

static void mokv_lru_put(q4_mokv_store_t *st, const char *mem_id,
                         const uint8_t *raw, size_t len) {
    mokv_lru_remove_id(st, mem_id);
    if (st->lru_max_bytes == 0ULL || (uint64_t)len > st->lru_max_bytes) return;
    while (st->lru_tail && st->lru_bytes + (uint64_t)len > st->lru_max_bytes) {
        mokv_lru_node_t *vic  = st->lru_tail;
        mokv_lru_node_t *prev = (vic->prev != vic) ? vic->prev : NULL;
        st->lru_tail = prev;
        if (prev) prev->next = NULL;
        else st->lru_head = NULL;
        vic->prev = NULL;
        vic->next = NULL;
        if (st->lru_bytes >= (uint64_t)vic->raw_len) st->lru_bytes -= (uint64_t)vic->raw_len;
        else st->lru_bytes = 0ULL;
        if (st->lru_entries > 0u) st->lru_entries--;
        st->stat_lru_evictions++;
        free(vic->raw_bytes);
        free(vic);
    }
    mokv_lru_node_t *nd = (mokv_lru_node_t *)calloc(1u, sizeof(*nd));
    uint8_t *cp = nd ? (uint8_t *)malloc(len > 0u ? len : 1u) : NULL;
    if (!nd || !cp) {
        free(nd);
        free(cp);
        return;
    }
    if (len > 0u) memcpy(cp, raw, len);
    snprintf(nd->mem_id, sizeof(nd->mem_id), "%s", mem_id);
    nd->raw_bytes = cp;
    nd->raw_len   = len;
    mokv_lru_push_front(st, nd);
    st->lru_entries++;
    st->lru_bytes += (uint64_t)len;
}

static int mokv_serialize_meta(const q4_mokv_meta_t *m, uint8_t **out_buf, size_t *out_len) {
    const char  *ns_str  = m->namespace_name[0] ? m->namespace_name : "default";
    const size_t ns_len  = strlen(ns_str);
    const size_t src_len = strlen(m->source);
    const size_t txt_len = (m->text && m->text_len > 0u) ? m->text_len : 0u;
    const size_t tok_b   = (size_t)m->n_tokens * 4u;
    if (m->n_tokens > 0u && !m->token_ids) return -1;

    uint64_t tot = MOKV_META_HDR_B;
    if (!mokv_add_u64(tot, ns_len, &tot) ||
        !mokv_add_u64(tot, src_len, &tot) ||
        !mokv_add_u64(tot, txt_len, &tot) ||
        !mokv_add_u64(tot, tok_b, &tot) ||
        tot > Q4_MOKV_MAX_FILE_BYTES) {
        return -1;
    }

    uint8_t *buf = (uint8_t *)malloc((size_t)tot);
    if (!buf) return -1;
    mokv_wr_u32_le(buf + 0u, MOKV_META_MAGIC);
    mokv_wr_u32_le(buf + 4u, MOKV_META_VER);
    uint64_t ts_bits = 0ULL;
    double ts = isfinite(m->timestamp) ? m->timestamp : 0.0;
    memcpy(&ts_bits, &ts, sizeof(ts_bits));
    mokv_wr_u64_le(buf + 8u, ts_bits);
    mokv_wr_u32_le(buf + 16u, (uint32_t)ns_len);
    mokv_wr_u32_le(buf + 20u, (uint32_t)src_len);
    mokv_wr_u32_le(buf + 24u, (uint32_t)txt_len);
    mokv_wr_u32_le(buf + 28u, m->n_tokens);

    size_t off = MOKV_META_HDR_B;
    if (ns_len > 0u) { memcpy(buf + off, ns_str, ns_len); off += ns_len; }
    if (src_len > 0u) { memcpy(buf + off, m->source, src_len); off += src_len; }
    if (txt_len > 0u) { memcpy(buf + off, m->text, txt_len); off += txt_len; }
    for (uint32_t i = 0u; i < m->n_tokens; i++) {
        mokv_wr_u32_le(buf + off, (uint32_t)m->token_ids[i]);
        off += 4u;
    }
    *out_buf = buf;
    *out_len = off;
    return 0;
}

static int mokv_deserialize_meta(const uint8_t *buf, size_t len,
                                 const char *mem_id, q4_mokv_meta_t *out) {
    memset(out, 0, sizeof(*out));
    if (!buf || len < MOKV_META_HDR_B) return -1;
    if (mokv_rd_u32_le(buf + 0u) != MOKV_META_MAGIC ||
        mokv_rd_u32_le(buf + 4u) != MOKV_META_VER) {
        return -1;
    }
    uint64_t ts_bits = mokv_rd_u64_le(buf + 8u);
    double ts = 0.0;
    memcpy(&ts, &ts_bits, sizeof(ts));
    uint32_t ns_len  = mokv_rd_u32_le(buf + 16u);
    uint32_t src_len = mokv_rd_u32_le(buf + 20u);
    uint32_t txt_len = mokv_rd_u32_le(buf + 24u);
    uint32_t n_tok   = mokv_rd_u32_le(buf + 28u);

    uint64_t tok_b = 0ULL, need = MOKV_META_HDR_B;
    if (!mokv_mul_u64(n_tok, 4ULL, &tok_b) ||
        !mokv_add_u64(need, ns_len, &need) ||
        !mokv_add_u64(need, src_len, &need) ||
        !mokv_add_u64(need, txt_len, &need) ||
        !mokv_add_u64(need, tok_b, &need) ||
        need != (uint64_t)len) {
        return -1;
    }

    snprintf(out->mem_id, sizeof(out->mem_id), "%s", mem_id);
    out->timestamp = isfinite(ts) ? ts : 0.0;

    size_t off = MOKV_META_HDR_B;
    size_t cp_ns = (ns_len < sizeof(out->namespace_name) - 1u) ? ns_len : (sizeof(out->namespace_name) - 1u);
    if (cp_ns > 0u) memcpy(out->namespace_name, buf + off, cp_ns);
    out->namespace_name[cp_ns] = '\0';
    off += ns_len;

    size_t cp_src = (src_len < sizeof(out->source) - 1u) ? src_len : (sizeof(out->source) - 1u);
    if (cp_src > 0u) memcpy(out->source, buf + off, cp_src);
    out->source[cp_src] = '\0';
    off += src_len;

    if (txt_len > 0u) {
        out->text = (char *)malloc((size_t)txt_len + 1u);
        if (!out->text) { q4_mokv_meta_free(out); return -1; }
        memcpy(out->text, buf + off, txt_len);
        out->text[txt_len] = '\0';
        out->text_len = txt_len;
        off += txt_len;
    }
    if (n_tok > 0u) {
        out->token_ids = (int32_t *)malloc((size_t)n_tok * sizeof(int32_t));
        if (!out->token_ids) { q4_mokv_meta_free(out); return -1; }
        for (uint32_t i = 0u; i < n_tok; i++) {
            out->token_ids[i] = (int32_t)mokv_rd_u32_le(buf + off);
            off += 4u;
        }
        out->n_tokens = n_tok;
    }
    return 0;
}

q4_mokv_store_t *q4_mokv_store_open(const q4_mokv_store_config_t *cfg) {
    if (!cfg || !cfg->root_dir || !cfg->root_dir[0]) return NULL;
    if (strlen(cfg->root_dir) >= 510u) return NULL;

    q4_mokv_store_t *st = (q4_mokv_store_t *)calloc(1u, sizeof(*st));
    if (!st) return NULL;
    snprintf(st->root_dir, sizeof(st->root_dir), "%s", cfg->root_dir);
    size_t rlen = strlen(st->root_dir);
    while (rlen > 1u && st->root_dir[rlen - 1u] == '/') st->root_dir[--rlen] = '\0';
    memcpy(st->model_identify, cfg->model_identify, Q4_MOKV_MODEL_ID_BYTES);
    mokv_bytes_to_hex(cfg->model_identify, Q4_MOKV_MODEL_ID_BYTES, st->model_hex);
    st->lru_max_bytes     = cfg->lru_max_bytes;
    st->supersede_jaccard = (isfinite(cfg->supersede_jaccard) && cfg->supersede_jaccard >= 0.0)
                          ? cfg->supersede_jaccard
                          : 0.70;
    return st;
}

void q4_mokv_store_close(q4_mokv_store_t *store) {
    if (!store) return;
    (void)q4_mokv_store_elastic_trim(store);
    free(store);
}

int q4_mokv_store_load_meta(q4_mokv_store_t *store,
                            const char *mem_id,
                            q4_mokv_meta_t *out_meta) {
    if (out_meta) memset(out_meta, 0, sizeof(*out_meta));
    if (!store || !mem_id || !out_meta) return -1;
    char mp[1024];
    if (mokv_store_build_path(store, mem_id, ".meta", mp, sizeof(mp)) != 0) return -1;
    struct stat st;
    if (stat(mp, &st) != 0) return (errno == ENOENT) ? 0 : -1;
    uint8_t *buf = NULL;
    size_t len = 0u;
    if (mokv_read_whole_file(mp, &buf, &len) != 0) return -1;
    int rc = mokv_deserialize_meta(buf, len, mem_id, out_meta);
    free(buf);
    return (rc == 0) ? 1 : -1;
}

typedef struct mokv_id_list {
    char   (*ids)[Q4_MOKV_MEM_ID_MAX_LEN + 1u];
    uint32_t count;
    uint32_t cap;
} mokv_id_list_t;

static int mokv_id_list_push(mokv_id_list_t *l, const char *id) {
    if (l->count == l->cap) {
        uint32_t ncap = (l->cap == 0u) ? 16u : (l->cap * 2u);
        char (*ni)[Q4_MOKV_MEM_ID_MAX_LEN + 1u] = (char (*)[Q4_MOKV_MEM_ID_MAX_LEN + 1u])realloc(
            l->ids, (size_t)ncap * sizeof(*ni));
        if (!ni) return -1;
        l->ids = ni;
        l->cap = ncap;
    }
    snprintf(l->ids[l->count], Q4_MOKV_MEM_ID_MAX_LEN + 1u, "%s", id);
    l->count++;
    return 0;
}

static int mokv_cmp_id_str(const void *a, const void *b) {
    return strcmp((const char *)a, (const char *)b);
}

int q4_mokv_store_list_ids(q4_mokv_store_t *store,
                           const char *namespace_filter,
                           char (**out_ids)[Q4_MOKV_MEM_ID_MAX_LEN + 1u],
                           uint32_t *out_count) {
    if (!store || !out_ids || !out_count) return -1;
    *out_ids   = NULL;
    *out_count = 0u;

    char ns_root[768];
    int rn = snprintf(ns_root, sizeof(ns_root), "%s/%s", store->root_dir, store->model_hex);
    if (rn <= 0 || (size_t)rn >= sizeof(ns_root)) return -1;

    DIR *d0 = opendir(ns_root);
    if (!d0) return (errno == ENOENT) ? 0 : -1;

    mokv_id_list_t list;
    memset(&list, 0, sizeof(list));

    struct dirent *e0 = NULL;
    while ((e0 = readdir(d0)) != NULL) {
        if (strlen(e0->d_name) != 2u) continue;
        char p1[896];
        int n1 = snprintf(p1, sizeof(p1), "%s/%s", ns_root, e0->d_name);
        if (n1 <= 0 || (size_t)n1 >= sizeof(p1)) continue;
        DIR *d1 = opendir(p1);
        if (!d1) continue;
        struct dirent *e1 = NULL;
        while ((e1 = readdir(d1)) != NULL) {
            if (strlen(e1->d_name) != 2u) continue;
            char p2[960];
            int n2 = snprintf(p2, sizeof(p2), "%s/%s", p1, e1->d_name);
            if (n2 <= 0 || (size_t)n2 >= sizeof(p2)) continue;
            DIR *d2 = opendir(p2);
            if (!d2) continue;
            struct dirent *e2 = NULL;
            while ((e2 = readdir(d2)) != NULL) {
                size_t fnl = strlen(e2->d_name);
                if (fnl <= 5u || strcmp(e2->d_name + fnl - 5u, ".mokv") != 0) continue;
                size_t idl = fnl - 5u;
                if (idl > Q4_MOKV_MEM_ID_MAX_LEN) continue;
                char id[Q4_MOKV_MEM_ID_MAX_LEN + 1u];
                memcpy(id, e2->d_name, idl);
                id[idl] = '\0';
                if (!q4_mokv_validate_mem_id(id)) continue;
                if (namespace_filter) {
                    q4_mokv_meta_t m;
                    memset(&m, 0, sizeof(m));
                    int mrc = q4_mokv_store_load_meta(store, id, &m);
                    bool match = (mrc == 1 && strcmp(m.namespace_name, namespace_filter) == 0);
                    q4_mokv_meta_free(&m);
                    if (!match) continue;
                }
                if (mokv_id_list_push(&list, id) != 0) {
                    closedir(d2);
                    closedir(d1);
                    closedir(d0);
                    free(list.ids);
                    return -1;
                }
            }
            closedir(d2);
        }
        closedir(d1);
    }
    closedir(d0);

    if (list.count > 1u) {
        qsort(list.ids, list.count, sizeof(*list.ids), mokv_cmp_id_str);
    }
    *out_ids   = list.ids;
    *out_count = list.count;
    return 0;
}

bool q4_mokv_store_forget(q4_mokv_store_t *store, const char *mem_id) {
    if (!store || !q4_mokv_validate_mem_id(mem_id)) return false;
    mokv_lru_remove_id(store, mem_id);
    char kp[1024], mp[1024];
    bool deleted = false;
    if (mokv_store_build_path(store, mem_id, ".mokv", kp, sizeof(kp)) == 0 && unlink(kp) == 0) {
        deleted = true;
    }
    if (mokv_store_build_path(store, mem_id, ".meta", mp, sizeof(mp)) == 0 && unlink(mp) == 0) {
        deleted = true;
    }
    if (deleted) store->stat_forgets++;
    return deleted;
}

int q4_mokv_store_upsert(q4_mokv_store_t *store,
                         const q4_mokv_snapshot_t *snap,
                         const char *mem_id_in,
                         const q4_mokv_meta_t *meta,
                         char out_mem_id[Q4_MOKV_MEM_ID_MAX_LEN + 1u],
                         size_t *out_file_bytes,
                         uint32_t *out_n_superseded) {
    if (!store || !snap) return -1;
    if (memcmp(snap->model_identify, store->model_identify, Q4_MOKV_MODEL_ID_BYTES) != 0) {
        return -1;
    }

    char resolved_id[Q4_MOKV_MEM_ID_MAX_LEN + 1u];
    if (mem_id_in && mem_id_in[0]) {
        if (!q4_mokv_validate_mem_id(mem_id_in)) return -1;
        snprintf(resolved_id, sizeof(resolved_id), "%s", mem_id_in);
    } else {
        char derived[33];
        q4_mokv_derive_mem_id(snap, derived);
        snprintf(resolved_id, sizeof(resolved_id), "%s", derived);
    }

    uint8_t *raw = NULL;
    size_t raw_len = 0u;
    if (q4_mokv_serialize(snap, &raw, &raw_len) != 0) return -1;

    uint8_t *mbuf = NULL;
    size_t mlen = 0u;
    char mp[1024];
    char kp[1024];
    if (mokv_store_build_path(store, resolved_id, ".mokv", kp, sizeof(kp)) != 0) {
        free(raw);
        return -1;
    }
    if (meta) {
        if (mokv_serialize_meta(meta, &mbuf, &mlen) != 0 ||
            mokv_store_build_path(store, resolved_id, ".meta", mp, sizeof(mp)) != 0 ||
            mokv_atomic_write_file(store, mp, mbuf, mlen) != 0) {
            free(mbuf);
            free(raw);
            return -1;
        }
        free(mbuf);
    }

    if (mokv_atomic_write_file(store, kp, raw, raw_len) != 0) {
        if (meta) (void)unlink(mp);
        free(raw);
        return -1;
    }

    mokv_lru_put(store, resolved_id, raw, raw_len);
    free(raw);
    store->stat_upserts++;

    /* Write-time near-duplicate superseding AFTER atomic commit of new expert */
    uint32_t n_sup = 0u;
    if (meta && meta->text && meta->text_len > 0u && store->supersede_jaccard > 0.0) {
        char (*ids)[Q4_MOKV_MEM_ID_MAX_LEN + 1u] = NULL;
        uint32_t n_ids = 0u;
        const char *ns = meta->namespace_name[0] ? meta->namespace_name : "default";
        if (q4_mokv_store_list_ids(store, NULL, &ids, &n_ids) == 0) {
            for (uint32_t i = 0u; i < n_ids; i++) {
                if (strcmp(ids[i], resolved_id) == 0) continue;
                q4_mokv_meta_t old_m;
                memset(&old_m, 0, sizeof(old_m));
                if (q4_mokv_store_load_meta(store, ids[i], &old_m) == 1) {
                    const char *old_ns = old_m.namespace_name[0] ? old_m.namespace_name : "default";
                    if (strcmp(old_ns, ns) == 0 && old_m.text && old_m.text_len > 0u) {
                        double sim = q4_mokv_jaccard_utf8(meta->text, meta->text_len,
                                                          old_m.text, old_m.text_len);
                        if (sim >= store->supersede_jaccard) {
                            if (q4_mokv_store_forget(store, ids[i])) {
                                n_sup++;
                                store->stat_superseded++;
                            }
                        }
                    }
                }
                q4_mokv_meta_free(&old_m);
            }
            free(ids);
        }
    }

    if (out_mem_id) snprintf(out_mem_id, Q4_MOKV_MEM_ID_MAX_LEN + 1u, "%s", resolved_id);
    if (out_file_bytes) *out_file_bytes = raw_len;
    if (out_n_superseded) *out_n_superseded = n_sup;
    return 0;
}

int q4_mokv_store_remove_by_source(q4_mokv_store_t *store,
                                   const char *namespace_name,
                                   const char *source,
                                   const char *const *exclude_ids,
                                   uint32_t n_exclude) {
    if (!store || !source || !source[0]) return 0;
    const char *ns = (namespace_name && namespace_name[0]) ? namespace_name : "default";
    char (*ids)[Q4_MOKV_MEM_ID_MAX_LEN + 1u] = NULL;
    uint32_t n_ids = 0u;
    if (q4_mokv_store_list_ids(store, NULL, &ids, &n_ids) != 0) return -1;

    int removed = 0;
    for (uint32_t i = 0u; i < n_ids; i++) {
        bool excl = false;
        for (uint32_t j = 0u; j < n_exclude; j++) {
            if (exclude_ids && exclude_ids[j] && strcmp(ids[i], exclude_ids[j]) == 0) {
                excl = true;
                break;
            }
        }
        if (excl) continue;
        q4_mokv_meta_t m;
        memset(&m, 0, sizeof(m));
        if (q4_mokv_store_load_meta(store, ids[i], &m) == 1) {
            const char *m_ns = m.namespace_name[0] ? m.namespace_name : "default";
            if (strcmp(m_ns, ns) == 0 && strcmp(m.source, source) == 0) {
                if (q4_mokv_store_forget(store, ids[i])) {
                    removed++;
                    store->stat_superseded++;
                }
            }
        }
        q4_mokv_meta_free(&m);
    }
    free(ids);
    return removed;
}

int q4_mokv_store_load(q4_mokv_store_t *store,
                       const char *mem_id,
                       q4_mokv_snapshot_t *out_snap) {
    if (!store || !out_snap || !q4_mokv_validate_mem_id(mem_id)) return -1;
    memset(out_snap, 0, sizeof(*out_snap));

    for (mokv_lru_node_t *cur = store->lru_head; cur; cur = cur->next) {
        if (strcmp(cur->mem_id, mem_id) == 0) {
            mokv_lru_unlink(store, cur);
            mokv_lru_push_front(store, cur);
            store->stat_lru_hits++;
            return q4_mokv_deserialize(cur->raw_bytes, cur->raw_len,
                                       store->model_identify, out_snap);
        }
    }

    store->stat_lru_misses++;
    char kp[1024];
    if (mokv_store_build_path(store, mem_id, ".mokv", kp, sizeof(kp)) != 0) return -1;
    uint8_t *raw = NULL;
    size_t raw_len = 0u;
    if (mokv_read_whole_file(kp, &raw, &raw_len) != 0) return -1;
    int rc = q4_mokv_deserialize(raw, raw_len, store->model_identify, out_snap);
    if (rc == 0) {
        mokv_lru_put(store, mem_id, raw, raw_len);
    }
    free(raw);
    return rc;
}

uint64_t q4_mokv_store_elastic_trim(q4_mokv_store_t *store) {
    if (!store) return 0ULL;
    uint64_t freed = 0ULL;
    mokv_lru_node_t *cur = store->lru_head;
    while (cur) {
        mokv_lru_node_t *next = cur->next;
        freed += (uint64_t)cur->raw_len;
        free(cur->raw_bytes);
        free(cur);
        cur = next;
    }
    store->lru_head    = NULL;
    store->lru_tail    = NULL;
    store->lru_entries = 0u;
    store->lru_bytes   = 0ULL;
    if (freed > 0ULL) {
        store->stat_trims++;
        store->stat_trim_bytes += freed;
    }
    return freed;
}

void q4_mokv_store_get_stats(const q4_mokv_store_t *store, q4_mokv_store_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!store) return;
    char (*ids)[Q4_MOKV_MEM_ID_MAX_LEN + 1u] = NULL;
    uint32_t n_disk = 0u;
    if (q4_mokv_store_list_ids((q4_mokv_store_t *)store, NULL, &ids, &n_disk) == 0) {
        free(ids);
    }
    out->disk_experts         = n_disk;
    out->lru_entries          = store->lru_entries;
    out->lru_bytes            = store->lru_bytes;
    out->lru_max_bytes        = store->lru_max_bytes;
    out->lru_hits             = store->stat_lru_hits;
    out->lru_misses           = store->stat_lru_misses;
    out->lru_evictions        = store->stat_lru_evictions;
    out->upserts              = store->stat_upserts;
    out->superseded_count     = store->stat_superseded;
    out->forgets              = store->stat_forgets;
    out->trims                = store->stat_trims;
    out->trim_bytes_reclaimed = store->stat_trim_bytes;
}
