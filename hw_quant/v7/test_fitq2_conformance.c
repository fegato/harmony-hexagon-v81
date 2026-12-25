/* SPDX-License-Identifier: Apache-2.0 */
/*
 * test_fitq2_conformance.c — Clean-room ISO C11 0-ULP conformance suite for
 * Harmony V7 x FITQ 2.0.0 (hw_quant/v4/fitq2_ref.h + include/q4_format.h +
 * optional dsp/q4_dequant_ref.c when built with -DQ4_TEST_LINK_DEQUANT_REF).
 *
 * Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
 * Apache-2.0 / CC-BY-4.0 (FITQ 2.0.0 FORMAT.md & check_spec_20.py).
 *
 * Usage:
 *   clang -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -Ihw_quant/v4 \
 *         hw_quant/v7/test_fitq2_conformance.c -lm -o /tmp/test_fitq2
 *   /tmp/test_fitq2
 *   /tmp/test_fitq2 --plant-fault   # MUST fail loudly (exit non-zero)
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "q4_format.h"
#include "fitq2_ref.h"

#ifdef Q4_TEST_LINK_DEQUANT_REF
#include "q4_dsp_internal.h"
#endif

/* =========================================================================
 * Minimal Self-Contained FIPS 180-4 SHA-256 (Zero External Dependencies)
 * ========================================================================= */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;
} sha256_ctx_t;

static const uint32_t SHA256_K[64] = {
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

static inline uint32_t sha_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[4 * i + 0] << 24) |
               ((uint32_t)block[4 * i + 1] << 16) |
               ((uint32_t)block[4 * i + 2] << 8)  |
               ((uint32_t)block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = sha_rotr(w[i - 15], 7u) ^ sha_rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        const uint32_t s1 = sha_rotr(w[i - 2], 17u) ^ sha_rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1  = sha_rotr(e, 6u) ^ sha_rotr(e, 11u) ^ sha_rotr(e, 25u);
        const uint32_t ch  = (e & f) ^ ((~e) & g);
        const uint32_t t1  = h + S1 + ch + SHA256_K[i] + w[i];
        const uint32_t S0  = sha_rotr(a, 2u) ^ sha_rotr(a, 13u) ^ sha_rotr(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2  = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(sha256_ctx_t *ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitlen = 0ULL;
    ctx->buflen = 0u;
}

static void sha256_update(sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0u; i < len; ++i) {
        ctx->buf[ctx->buflen++] = data[i];
        if (ctx->buflen == 64u) {
            sha256_transform(ctx, ctx->buf);
            ctx->bitlen += 512ULL;
            ctx->buflen = 0u;
        }
    }
}

static void sha256_final(sha256_ctx_t *ctx, uint8_t out[32]) {
    ctx->bitlen += (uint64_t)ctx->buflen * 8ULL;
    ctx->buf[ctx->buflen++] = 0x80u;
    if (ctx->buflen > 56u) {
        while (ctx->buflen < 64u) ctx->buf[ctx->buflen++] = 0u;
        sha256_transform(ctx, ctx->buf);
        ctx->buflen = 0u;
    }
    while (ctx->buflen < 56u) ctx->buf[ctx->buflen++] = 0u;
    for (int i = 0; i < 8; ++i) {
        ctx->buf[56 + i] = (uint8_t)((ctx->bitlen >> (56 - 8 * i)) & 0xFFu);
    }
    sha256_transform(ctx, ctx->buf);
    for (int i = 0; i < 8; ++i) {
        out[4 * i + 0] = (uint8_t)((ctx->state[i] >> 24) & 0xFFu);
        out[4 * i + 1] = (uint8_t)((ctx->state[i] >> 16) & 0xFFu);
        out[4 * i + 2] = (uint8_t)((ctx->state[i] >> 8)  & 0xFFu);
        out[4 * i + 3] = (uint8_t)(ctx->state[i] & 0xFFu);
    }
}

static void sha256_hex(const uint8_t *data, size_t len, char out_hex[65]) {
    static const char HEX[] = "0123456789abcdef";
    uint8_t dig[32];
    sha256_ctx_t ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, dig);
    for (int i = 0; i < 32; ++i) {
        out_hex[2 * i + 0] = HEX[dig[i] >> 4];
        out_hex[2 * i + 1] = HEX[dig[i] & 0x0Fu];
    }
    out_hex[64] = '\0';
}

/* =========================================================================
 * Pinned 0-ULP Golden Digests from Morrowmake/fitq@v2.0.0 check_spec_20.py
 * (15 full 256-value tiles + 4 short packedrow rings = 19 golden vectors)
 * ========================================================================= */

typedef struct {
    const char *code_name;
    uint32_t    ring_vals;
    const char *q_sha256;
    const char *w_sha256; /* IEEE-754 LE FP32 bytes for (((q - centre) * unit) * 0.1375f) */
} golden_vec_t;

static const golden_vec_t GOLDEN_VECTORS[19] = {
    { "fq0p5",  256u, "3429ee2871be9cf87cdd1c86f3bf12aa5a5a8933e323b4ea5754c44c044dfb92",
                      "db92132b017a229577b1e86c84df546eb00bdfa33c28afc78595553c8c6776a9" },
    { "fq0p75", 256u, "d97f0acf9dcd636e22eb5553d94a9aa2ce1f0b2023a17e0346d8e122a236d624",
                      "3742292957419f19d8c1ae6e2e85f55d576effa08b92049db6a93f4dad9714f2" },
    { "fq1",    256u, "f58d5cefb38d2e882c843b8f4ea21bcc358c6765b84bca8da6fae498e023360d",
                      "cafe50c694ed70a8848967f88886984f409fe7706777c40549810313afa695cf" },
    { "fq1p25", 256u, "e9d1f5d10a68711ce0cb6c231580ef56aed203aea301e244e657fc2ed954f23f",
                      "bf0f9d2fbd02d2b68c835840e3fa89920ee21cc88967ad95d679e6971c7113d0" },
    { "fq1p5",  256u, "ac68a90634368983c8dd08d9459e71377a12a6ee95f1bb81f3addd0a9108731b",
                      "a9456a42e072707f9b44d0b0da685593781ebaced0c9962da779d0a5437b6fe0" },
    { "fq1p75", 256u, "0c83bae2730eed22f59ef54458fbdeb629446e25dd3ac84178da4b7712319ed8",
                      "f31df6f827422d9e9b9085458d760f702ed85c3afbd1d19f6e7a5345dd3ee942" },
    { "fq2",    256u, "7049d735be08f3ce2208a3d3211076409f632a75b0a5a1c4f35c6db107648483",
                      "fa844e8900a9e4ab643fd2846923ae66c083c53a67eb9b810a73bf65f868e101" },
    { "fq2p5",  256u, "d2317eb2897cf5b9af89a75592897b45fdb4dd0eeff9dec43d2f528ad1418c75",
                      "3c99eac242710b15eb70c1b53816e3458feb483ab1687b8b67654de29e9037a0" },
    { "fq3",    256u, "0058c66473e856b9d54c8195dc0c931c81fb22f7cfaf1d38761be0f9563d1f4c",
                      "bfdd43dd445201fdc056ebebb2de3590f55fda81b882e9f4dbc6613c02f66653" },
    { "fq3p5",  256u, "798bdbc502329de4ac41e9bacbeffd9691695d90c3565417fa54915e96e81f2e",
                      "55845df8613888b0b435763cea232e78c16a1d47d7c2ba0af2ab310999326bb1" },
    { "fq4",    256u, "cba908ecff26861cc2b2bdedc98641d49cd94ed4879a0f7d15ae75f2b3d2a719",
                      "ea2c76224546de5b09e9579ce3c7f94f2f04ff542be4bee9a2c6930cd58b614d" },
    { "fq4p5",  256u, "74adc82d45f07c60c9f1e33ac646e7d6e338b65bce0f21c4077f7a27842804e7",
                      "9a393ddc4079338fddcb0f92315c09ba3c6c562fc237f9e19140a1d87254caaa" },
    { "fq5",    256u, "0ba037af22e7e1025fd4af23c4683e46b8f0ed85ed41b0f8660612ff1e731531",
                      "159d5734e96efa6e9e92d3a58b27653237d4a9fd012d05501cedaf12fc7b1ac7" },
    { "fq5p5",  256u, "892e16325c5761d9eb48133cd98d20a2f93f232084a06d7a9d749004bcd7b5b9",
                      "43e36da55f217e9122c2eaa5d749fc68f4a165cf1ff64acc033e8efbcac44389" },
    { "fq6",    256u, "380201c357e5f8a0742edc7ec8ba8c4578319f4aaeea068b0f0fdaf5901e57b2",
                      "cec9ca152fcd8fcb7ba9c4471348e09f6c4cb616f94a66edb7f412990d02a232" },
    { "fq0p5",   64u, "6f6e39c58139fb66d2374fb37f4b732f423dbe9e19f4aeb404494c4409065ff9",
                      "2a351ce1686c53b1c2698698ee49ff9fca8fe96c96bcc1720a3bf27393da3984" },
    { "fq0p75", 192u, "44c68b1d8cd41f1409eec85ea46790b77e29981dd08e1b97cc035f883e8da16c",
                      "c881691608d590bab71c8fab20ea6b8f41bfec33f443d4a56ea1ec347815a157" },
    { "fq1",    160u, "2fb0bd800db4ff216d639ca9058fae43e4e0f7e21d44414fb47e3c29cbdae29c",
                      "19e224ff303f92c959100f836107a535619be387c0e2b3febeee62bca559dddb" },
    { "fq5p5",  128u, "f367341652c530b82572198630069d21bce4b85b72ecce73c287349c3d2fc0fa",
                      "a7219cb21457c301dc7454b0b02c746dd4d0b7c27324967a1cd25a9381eb35bf" }
};

static const char *GOLDEN_A8_SHA256 =
    "960d07e7d9fd5b8eb5143b2dfc6fec6607c00c68bd3a5463123d8d2d3753b1c4";
static const uint32_t GOLDEN_A8_S0_U32 = 0x3F800000u; /* 1.0f */
static const uint32_t GOLDEN_A8_S1_U32 = 0x2EAD26C5u; /* 1e-8f / 127.0f */

static const char *NORMATIVE_WEIGHTS_SHA256 =
    "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57";

/* Deterministic golden ring generator matching Morrowmake/fitq@v2.0.0 check_spec_20.py */
static uint32_t gen_deterministic_words(const fitq2_code_t *c, uint32_t ring_vals,
                                        uint32_t *out_words) {
    const uint32_t n_steps = ring_vals / (uint32_t)c->V;
    uint32_t wc = 0u, wf = 0u;
    fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    const uint32_t total = wc + wf;
    for (uint32_t i = 0u; i < total; ++i) {
        char key[96];
        int n = snprintf(key, sizeof(key), "fitq20-golden:%s:%u:%u", c->name, ring_vals, i);
        uint8_t dig[32];
        sha256_ctx_t ctx;
        sha256_init(&ctx);
        sha256_update(&ctx, (const uint8_t *)key, (size_t)n);
        sha256_final(&ctx, dig);
        out_words[i] = (uint32_t)dig[0] | ((uint32_t)dig[1] << 8) |
                       ((uint32_t)dig[2] << 16) | ((uint32_t)dig[3] << 24);
    }
    const uint32_t cpad = 32u * wc - n_steps * (uint32_t)c->kS_c;
    if (cpad > 0u) {
        out_words[wc - 1u] &= ~((1u << cpad) - 1u);
    }
    if (c->f_bits == 1u && (n_steps % 8u) == 4u) {
        out_words[wc + wf - 1u] &= 0x0F0F0F0Fu;
    } else if (c->f_bits == 3u && (n_steps % 8u) == 4u) {
        out_words[wc + wf - 2u] &= 0x3F3F3F3Fu;
        out_words[wc + wf - 1u] &= 0x3F3F3F3Fu;
    }
    return total;
}

static int g_pass = 0;
static int g_fail = 0;

#define EXPECT(cond, msg) do {                                           \
    if (cond) {                                                          \
        g_pass++;                                                        \
    } else {                                                             \
        g_fail++;                                                        \
        fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__);       \
    }                                                                    \
} while (0)

static void test_abi_and_enums(void) {
    /* Existing FITQ 1.0 & container ABI MUST remain 100% untouched! */
    EXPECT(Q4_QT_HVX_FITQ_T2 == 60 && Q4_QT_HVX_FITQ_T4 == 63, "FITQ 1.0 enum IDs unchanged");
    EXPECT(Q4_LAYOUT_HVX_FITQ32 == 7, "Q4_LAYOUT_HVX_FITQ32 == 7 unchanged");
    EXPECT(sizeof(q4_fitq_mat_hdr_t) == 128u, "q4_fitq_mat_hdr_t == 128 B unchanged");

    /* Additive FITQ 2.0 enums & helpers */
    EXPECT(Q4_QT_HVX_FITQ2_FQ0P5 == 80 && Q4_QT_HVX_FITQ2_FQ6 == 94 && Q4_QT_HVX_FITQ2_PLAIN8 == 95,
           "FITQ 2.0 enum IDs 80..95 contiguous");
    EXPECT(Q4_LAYOUT_HVX_FITQ2_32 == 10, "Q4_LAYOUT_HVX_FITQ2_32 == 10");
    EXPECT(sizeof(q4_fitq2_mat_hdr_t) == 128u, "q4_fitq2_mat_hdr_t == 128 B");
    EXPECT(Q4_FITQ2_MAT_MAGIC == 0x32515446u, "Q4_FITQ2_MAT_MAGIC == FTQ2");

    /* Verify exact tile byte sizes for all 9 Harmony V7 HVX candidate codes + full ladder */
    EXPECT(q4_fitq2_tile_bytes(Q4_QT_HVX_FITQ2_FQ1P5)  == FITQ2_TILE_BYTES_FQ1P5  && FITQ2_TILE_BYTES_FQ1P5  == 48u,  "fq1p5 48 B/tile");
    EXPECT(q4_fitq2_tile_bytes(Q4_QT_HVX_FITQ2_FQ1P75) == FITQ2_TILE_BYTES_FQ1P75 && FITQ2_TILE_BYTES_FQ1P75 == 56u,  "fq1p75 56 B/tile");
    EXPECT(q4_fitq2_tile_bytes(Q4_QT_HVX_FITQ2_FQ2)    == FITQ2_TILE_BYTES_FQ2    && FITQ2_TILE_BYTES_FQ2    == 64u,  "fq2 64 B/tile");
    EXPECT(q4_fitq2_tile_bytes(Q4_QT_HVX_FITQ2_FQ2P5)  == FITQ2_TILE_BYTES_FQ2P5  && FITQ2_TILE_BYTES_FQ2P5  == 80u,  "fq2p5 80 B/tile");
    EXPECT(q4_fitq2_tile_bytes(Q4_QT_HVX_FITQ2_FQ3)    == FITQ2_TILE_BYTES_FQ3    && FITQ2_TILE_BYTES_FQ3    == 96u,  "fq3 96 B/tile");
    EXPECT(q4_fitq2_tile_bytes(Q4_QT_HVX_FITQ2_FQ3P5)  == FITQ2_TILE_BYTES_FQ3P5  && FITQ2_TILE_BYTES_FQ3P5  == 112u, "fq3p5 112 B/tile");
    EXPECT(q4_fitq2_tile_bytes(Q4_QT_HVX_FITQ2_FQ4)    == FITQ2_TILE_BYTES_FQ4    && FITQ2_TILE_BYTES_FQ4    == 128u, "fq4 128 B/tile");
    EXPECT(q4_fitq2_tile_bytes(Q4_QT_HVX_FITQ2_FQ5)    == FITQ2_TILE_BYTES_FQ5    && FITQ2_TILE_BYTES_FQ5    == 160u, "fq5 160 B/tile");
    EXPECT(q4_fitq2_tile_bytes(Q4_QT_HVX_FITQ2_FQ6)    == FITQ2_TILE_BYTES_FQ6    && FITQ2_TILE_BYTES_FQ6    == 192u, "fq6 192 B/tile");

    for (uint32_t ci = 0u; ci < FITQ2_N_TRELLIS_CODES; ++ci) {
        const uint16_t qt = (uint16_t)(Q4_QT_HVX_FITQ2_FQ0P5 + ci);
        const fitq2_code_t *c = fitq2_code_by_id((int)ci);
        EXPECT(c != NULL && c->code_id == ci, "code_by_id contiguous");
        EXPECT(q4_qtype_is_fitq2(qt) == 1u && q4_qtype_is_fitq2_any(qt) == 1u, "qtype predicate");
        EXPECT(q4_fitq2_tile_words(qt) == (uint32_t)c->W, "q4_fitq2_tile_words == c->W");
        EXPECT(q4_fitq2_tile32_bytes(qt) == (uint32_t)c->W * 128u, "q4_fitq2_tile32_bytes == 128*W");
        EXPECT(fitq2_tile32_bytes((int)ci) == q4_fitq2_tile32_bytes(qt), "fitq2_ref vs q4_format match");
    }
    EXPECT(q4_qtype_is_fitq2(Q4_QT_HVX_FITQ2_PLAIN8) == 0u &&
           q4_qtype_is_fitq2_any(Q4_QT_HVX_FITQ2_PLAIN8) == 1u &&
           q4_fitq2_tile_words(Q4_QT_HVX_FITQ2_PLAIN8) == 64u, "plain8 predicates");
    EXPECT(q4_qtype_is_fitq2_any(Q4_QT_HVX_FITQ_T2) == 0u &&
           q4_qtype_is_fitq2_any(Q4_QT_HVX_FITQ_T4) == 0u &&
           q4_fitq2_tile_words(Q4_QT_HVX_FITQ_T4) == 0u, "FITQ 1.0 excluded from FITQ2 helpers");
}

static void test_unknown_legacy_and_allzero(void) {
    static const char *BAD_NAMES[] = { "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "fq7", "fq0", "" };
    for (size_t i = 0u; i < sizeof(BAD_NAMES) / sizeof(BAD_NAMES[0]); ++i) {
        EXPECT(fitq2_code_by_name(BAD_NAMES[i]) == NULL, "reject unknown/legacy code name");
    }
    EXPECT(fitq2_is_legacy_v1_name("t2") == 1 && fitq2_is_legacy_v1_name("t6") == 1 &&
           fitq2_is_legacy_v1_name("fq4") == 0, "legacy v1 detection");

    /* All-zero invariant for all 15 codes */
    static const uint32_t zeros[FITQ2_MAX_TILE_WORDS] = {0};
    uint8_t q[256];
    int8_t s8[256];
    for (uint32_t ci = 0u; ci < FITQ2_N_TRELLIS_CODES; ++ci) {
        const fitq2_code_t *c = fitq2_code_by_id((int)ci);
        EXPECT(fitq2_decode_ring_s8(c, zeros, 256u, q, s8) == FITQ2_OK, "all-zero decode ok");
        int all_z = 1;
        for (int i = 0; i < 256; ++i) {
            if (q[i] != 0u) all_z = 0;
            const int8_t exp_s8 = c->needs_xor_s8 ? (int8_t)-128 : (int8_t)0;
            if (s8[i] != exp_s8) all_z = 0;
        }
        EXPECT(all_z == 1, "all-zero invariant exact");
    }
}

static void test_pad_and_width_refusals(void) {
    uint32_t b[48];
    memset(b, 0, sizeof(b));
    /* V=16 width rule refusals (must be multiple of 64) */
    EXPECT(fitq2_check_pad_bits(fitq2_code_by_name("fq0p5"),  b, 32u)  == FITQ2_ERR_INVALID_ARG, "refuse fq0p5/32");
    EXPECT(fitq2_check_pad_bits(fitq2_code_by_name("fq0p5"),  b, 96u)  == FITQ2_ERR_INVALID_ARG, "refuse fq0p5/96");
    EXPECT(fitq2_check_pad_bits(fitq2_code_by_name("fq0p75"), b, 32u)  == FITQ2_ERR_INVALID_ARG, "refuse fq0p75/32");
    EXPECT(fitq2_check_pad_bits(fitq2_code_by_name("fq0p75"), b, 96u)  == FITQ2_ERR_INVALID_ARG, "refuse fq0p75/96");
    EXPECT(fitq2_check_pad_bits(fitq2_code_by_name("fq5"),    b, 112u) == FITQ2_ERR_INVALID_ARG, "refuse fq5/112");
    EXPECT(fitq2_check_pad_bits(fitq2_code_by_name("fq2"),    b, 0u)   == FITQ2_ERR_INVALID_ARG, "refuse ring_vals=0");
    EXPECT(fitq2_check_pad_bits(fitq2_code_by_name("fq2"),    b, 288u) == FITQ2_ERR_INVALID_ARG, "refuse ring_vals>256");

    /* Coarse pad-bit corruption refusals */
    memset(b, 0, sizeof(b)); b[7] = 1u;
    EXPECT(fitq2_check_pad_bits(fitq2_code_by_name("fq2p5"),  b, 96u)  == FITQ2_ERR_COARSE_PAD, "refuse fq2p5/96 coarse pad");
    memset(b, 0, sizeof(b)); b[5] = 1u;
    EXPECT(fitq2_check_pad_bits(fitq2_code_by_name("fq1p75"), b, 96u)  == FITQ2_ERR_COARSE_PAD, "refuse fq1p75/96 coarse pad");
    memset(b, 0, sizeof(b)); b[4] = 1u;
    EXPECT(fitq2_check_pad_bits(fitq2_code_by_name("fq0p75"), b, 192u) == FITQ2_ERR_COARSE_PAD, "refuse fq0p75/192 coarse pad");

    /* Verify decode_ring fails closed on corrupted pad bits! */
    uint8_t q[256];
    EXPECT(fitq2_decode_ring(fitq2_code_by_name("fq0p75"), b, 192u, q) == FITQ2_ERR_COARSE_PAD,
           "decode_ring refuses bad pad bits");

    /* packedrow width helper validation */
    EXPECT(fitq2_packedrow_words(fitq2_code_by_name("fq0p5"), 32u) == 0u,  "packedrow refuses V=16 d=32");
    EXPECT(fitq2_packedrow_words(fitq2_code_by_name("fq0p5"), 320u) == 5u, "packedrow fq0p5 d=320 -> 4+1=5 words");
    EXPECT(fitq2_packedrow_words(fitq2_code_by_name("fq0p75"), 448u) == 11u, "packedrow fq0p75 d=448 -> 6+5=11 words");
}

static void test_19_golden_vectors_and_signed_i8(int plant_fault) {
    uint32_t ww[FITQ2_MAX_TILE_WORDS] = {0};
    uint8_t  q[256] = {0};
    int8_t   s8[256] = {0};
    uint8_t  w_le[256 * 4] = {0};
    char     q_hex[65], w_hex[65];

    for (size_t idx = 0u; idx < 19u; ++idx) {
        const golden_vec_t *gv = &GOLDEN_VECTORS[idx];
        const fitq2_code_t *c  = fitq2_code_by_name(gv->code_name);
        EXPECT(c != NULL, "golden code lookup");
        if (!c) continue;

        gen_deterministic_words(c, gv->ring_vals, ww);
        if (plant_fault && idx == 13u) {
            /* Plant 1-bit fault in fq5p5 full-tile word 0 (mirrors check_spec_20.py --plant-fault) */
            ww[0] ^= 1u;
        }

        EXPECT(fitq2_check_pad_bits(c, ww, gv->ring_vals) == FITQ2_OK, "golden pad-bit valid");
        EXPECT(fitq2_decode_ring_s8(c, ww, gv->ring_vals, q, s8) == FITQ2_OK, "golden decode ok");

        /* Check range q[i] <= q_max & signed-i8 lowering */
        int range_ok = 1;
        const float u  = fitq2_default_unit_f32(c);
        const float sr = 0.1375f;
        for (uint32_t i = 0u; i < gv->ring_vals; ++i) {
            if (q[i] > c->q_max) range_ok = 0;
            const int8_t exp_s = fitq2_q_to_s8(q[i], (int)c->code_id);
            if (s8[i] != exp_s) range_ok = 0;
            if (!c->needs_xor_s8 && q[i] > 57u) range_ok = 0;
            const float wf = fitq2_dequant_f32(q[i], c->centre, u, sr);
            const uint32_t bits = fitq2_f32_to_u32(wf);
            w_le[4u * i + 0u] = (uint8_t)(bits & 0xFFu);
            w_le[4u * i + 1u] = (uint8_t)((bits >> 8) & 0xFFu);
            w_le[4u * i + 2u] = (uint8_t)((bits >> 16) & 0xFFu);
            w_le[4u * i + 3u] = (uint8_t)((bits >> 24) & 0xFFu);
        }
        EXPECT(range_ok == 1, "q range and signed-i8 lowering valid");

        sha256_hex(q, gv->ring_vals, q_hex);
        sha256_hex(w_le, (size_t)gv->ring_vals * 4u, w_hex);
        if (strcmp(q_hex, gv->q_sha256) != 0) {
            fprintf(stderr, "MISMATCH %s/%u q_sha256 got=%s want=%s\n",
                    gv->code_name, gv->ring_vals, q_hex, gv->q_sha256);
        }
        EXPECT(strcmp(q_hex, gv->q_sha256) == 0, "0-ULP q_sha256 parity with check_spec_20.py");
        EXPECT(strcmp(w_hex, gv->w_sha256) == 0, "0-ULP FP32 w_sha256 parity with check_spec_20.py");

        /* Exact signed-i8 factored-centre dot equivalence + dropped-centre RED control */
        int8_t av_buf[256];
        int64_t dot_u = 0, dot_s = 0, sum_a = 0;
        for (uint32_t i = 0u; i < gv->ring_vals; ++i) {
            int8_t av = (int8_t)(((int)i * 7 - 31) % 61);
            if (av == 0) av = 1;
            av_buf[i] = av;
            sum_a += (int64_t)av;
            dot_u += (int64_t)q[i] * (int64_t)av;
            dot_s += (int64_t)s8[i] * (int64_t)av;
        }
        const double exact_u = (double)dot_u - (double)c->centre * (double)sum_a;
        const double exact_s = (double)dot_s - (double)fitq2_code_centre_s8((int)c->code_id) * (double)sum_a;
        EXPECT(fabs(exact_u - exact_s) <= 1e-9, "signed-i8 factored-centre dot equivalence");
        EXPECT(sum_a == 0 || fabs((double)dot_u - exact_u) >= 1e-6, "dropped-centre RED control");

        /* Also exercise multi-block fitq2_dot_factored_blocks_f64 when ring_vals == 256 (2x128 blocks) */
        if (gv->ring_vals == 256u) {
            const float bsc[2] = { 0.015625f, 0.03125f };
            double y_s8 = 0.0;
            const double y_u8 = fitq2_dot_factored_blocks_f64(
                q, av_buf, bsc, 256u, 128u, (int)c->code_id, u, sr, &y_s8);
            EXPECT(fabs(y_u8 - y_s8) <= 1e-12, "block-128 factored-centre u8 vs s8 dot");
        }
    }

    /* Multi-piece packedrow round-trip (256 + short tail) */
    const fitq2_code_t *c_pr = fitq2_code_by_name("fq0p75");
    uint32_t pr_words[11];
    uint8_t  pr_q[448], ref_head[256], ref_tail[192];
    gen_deterministic_words(c_pr, 256u, pr_words);
    gen_deterministic_words(c_pr, 192u, pr_words + 6u);
    EXPECT(fitq2_decode_ring(c_pr, pr_words, 256u, ref_head) == FITQ2_OK, "packedrow head");
    EXPECT(fitq2_decode_ring(c_pr, pr_words + 6u, 192u, ref_tail) == FITQ2_OK, "packedrow tail");
    EXPECT(fitq2_decode_packedrow(c_pr, pr_words, 448u, pr_q) == FITQ2_OK, "packedrow decode 448");
    EXPECT(memcmp(pr_q, ref_head, 256u) == 0 && memcmp(pr_q + 256u, ref_tail, 192u) == 0,
           "packedrow head+tail bit-exact");
}

static void test_a8_block128_ties_and_floor(void) {
    float xa[256];
    memset(xa, 0, sizeof(xa));
    /* Block 0: exact half-way ties with amax=127.0 -> s_inv=1.0 exactly */
    xa[0] = 127.0f; xa[1] = 0.5f;  xa[2] = 1.5f;  xa[3] = 2.5f;
    xa[4] = -0.5f;  xa[5] = -1.5f; xa[6] = -2.5f; xa[7] = -127.0f;
    for (int i = 8; i < 128; ++i) {
        xa[i] = (float)(sin((double)i * 1.3) * 37.25);
    }
    /* Block 1: all zeros -> exact 1e-8 zero floor */
    int8_t  ao[256];
    float   so[2];
    int32_t sum_a[2];
    EXPECT(fitq2_quantize_a8_block128(xa, 256u, ao, so, sum_a) == FITQ2_OK, "A8 block128 ok");
    /* Verify exact ties-to-even values at indices 0..7 */
    EXPECT(ao[0] == 127 && ao[1] == 0 && ao[2] == 2 && ao[3] == 2 &&
           ao[4] == 0 && ao[5] == -2 && ao[6] == -2 && ao[7] == -127,
           "A8 half-way ties-to-even exact");
    char a_hex[65];
    sha256_hex((const uint8_t *)ao, 256u, a_hex);
    EXPECT(strcmp(a_hex, GOLDEN_A8_SHA256) == 0, "0-ULP A8 SHA-256 parity with check_spec_20.py");
    EXPECT(fitq2_f32_to_u32(so[0]) == GOLDEN_A8_S0_U32, "A8 block 0 scale == 1.0f exact");
    EXPECT(fitq2_f32_to_u32(so[1]) == GOLDEN_A8_S1_U32, "A8 block 1 1e-8 floor scale exact");
    EXPECT(sum_a[1] == 0, "A8 zero block sum_a == 0");

    /* Verify sum_a[0] matches manual sum */
    int32_t manual_sum = 0;
    for (int i = 0; i < 128; ++i) manual_sum += (int32_t)ao[i];
    EXPECT(sum_a[0] == manual_sum, "A8 block 0 sum_a exact");

    /* Verify b_a8 = min(a8_block_size, largest_pow2_divisor(K)) */
    EXPECT(fitq2_a8_effective_block_size(2048u, 128u) == 128u, "b_a8(2048, 128)=128");
    EXPECT(fitq2_a8_effective_block_size(192u,  128u) == 64u,  "b_a8(192, 128)=64");
    EXPECT(fitq2_a8_effective_block_size(512u,  0u)   == 512u, "b_a8(512, 0)=512 whole-token");
    EXPECT(fitq2_a8_effective_block_size(512u,  12u)  == 0u,   "b_a8 rejects non-pow2 <16");

    /* Rounding-mode immunity check across all 4 IEEE-754 rounding modes */
    static const int rmodes[4] = { FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD };
    int rmode_ok = 1;
    for (int rm = 0; rm < 4; ++rm) {
        for (int n = -128; n <= 128; ++n) {
            const float half = (float)n + 0.5f;
            const float vals[3] = { nextafterf(half, -200.0f), half, nextafterf(half, 200.0f) };
            for (int j = 0; j < 3; ++j) {
                fesetround(FE_TONEAREST);
                float r = nearbyintf(vals[j]);
                if (r < -127.0f) r = -127.0f;
                if (r > 127.0f)  r = 127.0f;
                const int8_t exp_i = (int8_t)((int)r);
                fesetround(rmodes[rm]);
                if (fitq2_round_nearest_even_clamp_i8(vals[j]) != exp_i) rmode_ok = 0;
            }
        }
    }
    fesetround(FE_TONEAREST);
    EXPECT(rmode_ok == 1, "ties-to-even immune to ambient fenv rounding mode");
}

static void test_tile32_pack_unpack_all_codes(void) {
    uint32_t tiles[32 * FITQ2_MAX_TILE_WORDS];
    uint32_t t32[FITQ2_MAX_TILE_WORDS * 32];
    uint32_t unpacked[32 * FITQ2_MAX_TILE_WORDS];
    uint8_t  q_direct[256], q_lane[256];
    int8_t   s8_direct[256], s8_lane[256];

    for (uint32_t ci = 0u; ci < FITQ2_N_TRELLIS_CODES; ++ci) {
        const fitq2_code_t *c = fitq2_code_by_id((int)ci);
        const uint32_t W = (uint32_t)c->W;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            uint32_t base_w[FITQ2_MAX_TILE_WORDS] = {0};
            gen_deterministic_words(c, 256u, base_w);
            for (uint32_t w = 0u; w < W; ++w) {
                /* Distinct deterministic data per lane (all full 256w tiles have 0 pad bits!) */
                tiles[lane * W + w] = base_w[w] ^ ((lane + 1u) * 0x01010101u + w * 0x10203040u);
            }
        }
        EXPECT(fitq2_pack_tile32_code((int)ci, tiles, t32) == FITQ2_OK, "pack_tile32_code ok");
        EXPECT(fitq2_unpack_tile32_code((int)ci, t32, unpacked) == FITQ2_OK, "unpack_tile32_code ok");
        EXPECT(memcmp(tiles, unpacked, (size_t)32u * W * sizeof(uint32_t)) == 0,
               "TILE32 pack/unpack bit-exact");

        int lane_ok = 1;
        for (uint32_t lane = 0u; lane < 32u; lane += 7u) {
            if (fitq2_decode_tile_16x16(tiles + lane * W, (int)ci, q_direct, s8_direct) != FITQ2_OK) lane_ok = 0;
            if (fitq2_decode_tile32_lane(t32, lane, (int)ci, q_lane, s8_lane) != FITQ2_OK) lane_ok = 0;
            if (memcmp(q_direct, q_lane, 256u) != 0 || memcmp(s8_direct, s8_lane, 256u) != 0) lane_ok = 0;
        }
        EXPECT(lane_ok == 1, "TILE32 lane decode == direct decode");
    }

    /* Explicitly exercise all 9 Harmony V7 named TILE32 wrappers (fq1p5..fq6) */
    uint32_t t32_b[FITQ2_MAX_TILE_WORDS * 32];
    uint32_t up_b[32 * FITQ2_MAX_TILE_WORDS];
    for (uint32_t i = 0u; i < 32u * FITQ2_MAX_TILE_WORDS; ++i) tiles[i] = 0xA5A50000u ^ (i * 2654435761u);

    #define CHECK_NAMED_T32(sfx, w_cnt) do {                                                \
        EXPECT(fitq2_pack_tile32_##sfx(tiles, t32_b) == FITQ2_OK, "pack_" #sfx);            \
        EXPECT(fitq2_unpack_tile32_##sfx(t32_b, up_b) == FITQ2_OK, "unpack_" #sfx);         \
        EXPECT(memcmp(tiles, up_b, (size_t)32u * (w_cnt) * 4u) == 0, "rt_" #sfx);           \
    } while (0)

    CHECK_NAMED_T32(fq1p5,  12u);
    CHECK_NAMED_T32(fq1p75, 14u);
    CHECK_NAMED_T32(fq2,    16u);
    CHECK_NAMED_T32(fq2p5,  20u);
    CHECK_NAMED_T32(fq3,    24u);
    CHECK_NAMED_T32(fq3p5,  28u);
    CHECK_NAMED_T32(fq4,    32u);
    CHECK_NAMED_T32(fq5,    40u);
    CHECK_NAMED_T32(fq6,    48u);
    #undef CHECK_NAMED_T32
}

static void test_normative_weights_sha256_vector(void) {
    /* FORMAT.md §1.2 float-free weights_sha256 test vector (zero float formatting!) */
    const float unit_f32 = fitq2_u32_to_f32(0x3F40BFF2u); /* fq0p5 default unit */
    char uhex[16];
    snprintf(uhex, sizeof(uhex), "%08x", fitq2_f32_to_u32(unit_f32));
    EXPECT(strcmp(uhex, "3f40bff2") == 0, "unit binary32 BE hex == 3f40bff2");

    char preimage[1024];
    const int n = snprintf(
        preimage, sizeof(preimage),
        "{\"tensor_sha256\":{"
          "\"L0.in.q\":\"1111111111111111111111111111111111111111111111111111111111111111\","
          "\"model.layers.0.self_attn.q_proj.weight\":\"2222222222222222222222222222222222222222222222222222222222222222\""
        "},\"tensors\":{"
          "\"L0.in.q\":{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":16,\"role\":\"signs\",\"shape\":[16]},"
          "\"model.layers.0.self_attn.q_proj.weight\":{"
            "\"code\":\"fq0p5\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,\"role\":\"attn\","
            "\"rot_in\":16,\"rot_out\":1,\"shape\":[16,16],\"sign_in\":\"L0.in.q\","
            "\"tile_order\":\"input_major\",\"unit\":\"%s\""
          "}"
        "}}",
        uhex
    );
    EXPECT(n > 0 && (size_t)n < sizeof(preimage), "preimage fits buffer");
    char got[65];
    sha256_hex((const uint8_t *)preimage, (size_t)n, got);
    EXPECT(strcmp(got, NORMATIVE_WEIGHTS_SHA256) == 0,
           "FORMAT.md §1.2 normative weights_sha256 exact match");
}

#ifdef Q4_TEST_LINK_DEQUANT_REF
static void test_dequant_ref_ftq2_end_to_end(void) {
    /* Exercise q4_dequant_row_ref + q4_trellis32_tile_bytes on FTQ2 blobs for ALL 15 codes
     * (testing both n_rows=32 non-512-multiple + n_rows=512, both band-major and TILE_INMAJOR,
     * unaligned buffer offset for UBSan, plain8, and fail-closed header corruption). */
    const uint32_t n_cols = 32u; /* 2 k-tiles */
    const uint32_t n_rows = 32u; /* 2 row-tiles -> 1 band with 30 zero-padded trailing lanes */
    const uint32_t n_nt = n_rows >> 4;
    const uint32_t n_kt = n_cols >> 4;

    for (uint32_t ci = 0u; ci < FITQ2_N_TRELLIS_CODES; ++ci) {
        const fitq2_code_t *c = fitq2_code_by_id((int)ci);
        const uint16_t qt = (uint16_t)(Q4_QT_HVX_FITQ2_FQ0P5 + ci);
        EXPECT(q4_trellis32_tile_bytes(qt) == (size_t)c->W * 128u, "q4_trellis32_tile_bytes FITQ2");

        const uint32_t W = (uint32_t)c->W;
        uint32_t inmajor[2 * 2 * FITQ2_MAX_TILE_WORDS];
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            for (uint32_t nt = 0u; nt < n_nt; ++nt) {
                uint32_t base_w[FITQ2_MAX_TILE_WORDS] = {0};
                gen_deterministic_words(c, 256u, base_w);
                for (uint32_t w = 0u; w < W; ++w) {
                    inmajor[(kt * n_nt + nt) * W + w] = base_w[w] ^ ((kt * 17u + nt * 31u) * 0x01020304u);
                }
            }
        }

        for (int in_major_flag = 0; in_major_flag <= 1; ++in_major_flag) {
            const uint32_t tile_bytes = 1u * n_kt * W * 128u;
            const uint32_t tiles_off  = 128u;
            const uint32_t srow_off   = tiles_off + tile_bytes;
            const uint32_t srow_pad   = q4_align_up_u32(n_rows * 4u, 128u);
            const uint32_t total_b    = srow_off + srow_pad;
            /* Deliberately offset blob by +1 byte to verify zero UB under UBSan alignment sanitizer! */
            uint8_t *raw = (uint8_t *)calloc(1u, (size_t)total_b + 16u);
            EXPECT(raw != NULL, "alloc FTQ2 blob");
            if (!raw) continue;
            uint8_t *blob = raw + 1u;

            q4_fitq2_mat_hdr_t h;
            memset(&h, 0, sizeof(h));
            h.magic         = Q4_FITQ2_MAT_MAGIC;
            h.version       = Q4_FITQ2_MAT_VERSION;
            h.code_id       = (uint16_t)ci;
            h.flags         = (uint16_t)(Q4_FITQ2_FLAG_SROW_FP32 |
                                         (in_major_flag ? Q4_FITQ2_FLAG_TILE_INMAJOR : 0u) |
                                         (c->needs_xor_s8 ? Q4_FITQ2_FLAG_SIGNED_I8 : 0u));
            h.a8_block_size = 128u;
            h.rot_in        = 16u;
            h.rot_out       = 1u;
            h.n_rows        = n_rows;
            h.n_cols        = n_cols;
            h.unit_f32      = fitq2_default_unit_f32(c);
            h.centre_f32    = c->centre;
            h.tile_words    = W;
            h.tiles_off     = tiles_off;
            h.srow_off      = srow_off;
            h.total_bytes   = total_b;
            memcpy(blob, &h, sizeof(h));

            uint32_t *t32_aligned = (uint32_t *)calloc(1u, tile_bytes);
            EXPECT(t32_aligned != NULL, "alloc t32 temp");
            EXPECT(fitq2_pack_input_major_to_tile32(inmajor, n_rows, n_cols, (int)ci,
                                                    in_major_flag, t32_aligned) == FITQ2_OK,
                   "pack_input_major_to_tile32 ok");
            memcpy(blob + tiles_off, t32_aligned, tile_bytes);
            free(t32_aligned);

            float srows[32];
            for (uint32_t r = 0u; r < n_rows; ++r) {
                srows[r] = 0.05f + 0.0075f * (float)r;
            }
            memcpy(blob + srow_off, srows, sizeof(srows));

            int exact_ok = 1;
            for (uint32_t r = 0u; r < n_rows; ++r) {
                float got_row[32];
                const int rc = q4_dequant_row_ref(qt, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0,
                                                  blob, NULL, r, n_cols, got_row);
                if (rc != Q4_OK) { exact_ok = 0; break; }
                const uint32_t nt = r >> 4;
                const uint32_t lr = r & 15u;
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    uint8_t qtile[256];
                    fitq2_decode_tile_16x16(inmajor + (kt * n_nt + nt) * W, (int)ci, qtile, NULL);
                    for (uint32_t col = 0u; col < 16u; ++col) {
                        const float exp_f = fitq2_dequant_f32(qtile[lr * 16u + col],
                                                              c->centre, h.unit_f32, srows[r]);
                        if (fitq2_f32_to_u32(got_row[kt * 16u + col]) != fitq2_f32_to_u32(exp_f)) {
                            exact_ok = 0;
                        }
                    }
                }
            }
            EXPECT(exact_ok == 1, "q4_dequant_row_ref FITQ2 0-ULP parity");

            /* Fail-closed checks on final code */
            if (ci == 14u && in_major_flag == 0) {
                float tmp[32];
                q4_fitq2_mat_hdr_t bad = h;
                bad.magic = Q4_FITQ_MAT_MAGIC; /* FTQ1 magic under FITQ2 layout MUST fail! */
                memcpy(blob, &bad, sizeof(bad));
                EXPECT(q4_dequant_row_ref(qt, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0, blob, NULL, 0u, n_cols, tmp) == Q4_ERR_BAD_MAGIC,
                       "FTQ2 rejects FTQ1 magic");

                bad = h; bad.flags &= (uint16_t)~Q4_FITQ2_FLAG_SROW_FP32;
                memcpy(blob, &bad, sizeof(bad));
                EXPECT(q4_dequant_row_ref(qt, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0, blob, NULL, 0u, n_cols, tmp) == Q4_ERR_INVALID_ARG,
                       "FTQ2 rejects missing SROW_FP32 flag");

                bad = h; bad.a8_block_size = 96u; /* non-power-of-2 */
                memcpy(blob, &bad, sizeof(bad));
                EXPECT(q4_dequant_row_ref(qt, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0, blob, NULL, 0u, n_cols, tmp) == Q4_ERR_INVALID_ARG,
                       "FTQ2 rejects invalid a8_block_size");

                bad = h; bad.total_bytes = srow_off + 4u; /* truncated s_row */
                memcpy(blob, &bad, sizeof(bad));
                EXPECT(q4_dequant_row_ref(qt, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0, blob, NULL, 0u, n_cols, tmp) == Q4_ERR_INVALID_ARG,
                       "FTQ2 rejects truncated total_bytes");

                memcpy(blob, &h, sizeof(h));
                EXPECT(q4_dequant_row_ref(Q4_QT_HVX_FITQ2_FQ2, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0, blob, NULL, 0u, n_cols, tmp) == Q4_ERR_UNSUPPORTED_QT,
                       "FTQ2 rejects qtype/code_id mismatch");
            }
            free(raw);
        }
    }

    /* Plain8 end-to-end check */
    {
        const uint32_t p8_rows = 16u, p8_cols = 32u;
        const uint32_t tiles_off = 128u;
        const uint32_t srow_off  = 128u + q4_align_up_u32(p8_rows * p8_cols, 128u);
        const uint32_t total_b   = srow_off + 128u;
        uint8_t *blob = (uint8_t *)calloc(1u, total_b);
        EXPECT(blob != NULL, "alloc plain8 blob");
        if (blob) {
            q4_fitq2_mat_hdr_t h;
            memset(&h, 0, sizeof(h));
            h.magic = Q4_FITQ2_MAT_MAGIC; h.version = Q4_FITQ2_MAT_VERSION;
            h.code_id = FITQ2_CODE_PLAIN8;
            h.flags = Q4_FITQ2_FLAG_SROW_FP32 | Q4_FITQ2_FLAG_SIGNED_I8;
            h.a8_block_size = 0u; h.rot_in = 1u; h.rot_out = 1u;
            h.n_rows = p8_rows; h.n_cols = p8_cols;
            h.unit_f32 = 1.0f; h.centre_f32 = 128.0f; h.tile_words = 64u;
            h.tiles_off = tiles_off; h.srow_off = srow_off; h.total_bytes = total_b;
            memcpy(blob, &h, sizeof(h));
            for (uint32_t i = 0u; i < p8_rows * p8_cols; ++i) blob[tiles_off + i] = (uint8_t)(i & 0xFFu);
            float sr = 0.0625f;
            for (uint32_t r = 0u; r < p8_rows; ++r) {
                float v = sr * (float)(r + 1u);
                memcpy(blob + srow_off + r * 4u, &v, 4u);
            }
            float out_r[32];
            EXPECT(q4_dequant_row_ref(Q4_QT_HVX_FITQ2_PLAIN8, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0,
                                      blob, NULL, 5u, p8_cols, out_r) == Q4_OK, "plain8 dequant ok");
            int p8_ok = 1;
            for (uint32_t c = 0u; c < p8_cols; ++c) {
                const float exp_v = (sr * 6.0f) * (float)((int32_t)((5u * p8_cols + c) & 0xFFu) - 128);
                if (fitq2_f32_to_u32(out_r[c]) != fitq2_f32_to_u32(exp_v)) p8_ok = 0;
            }
            EXPECT(p8_ok == 1, "plain8 0-ULP parity");
            free(blob);
        }
    }
}
#endif

int main(int argc, char **argv) {
    int plant_fault = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--plant-fault") == 0) {
            plant_fault = 1;
        }
    }

    test_abi_and_enums();
    test_unknown_legacy_and_allzero();
    test_pad_and_width_refusals();
    test_19_golden_vectors_and_signed_i8(plant_fault);
    test_a8_block128_ties_and_floor();
    test_tile32_pack_unpack_all_codes();
    test_normative_weights_sha256_vector();
#ifdef Q4_TEST_LINK_DEQUANT_REF
    test_dequant_ref_ftq2_end_to_end();
#endif

    printf("RESULT: %d passed, %d failed%s\n",
           g_pass, g_fail, plant_fault ? " (plant-fault mode)" : "");
    return (g_fail == 0) ? 0 : 1;
}
