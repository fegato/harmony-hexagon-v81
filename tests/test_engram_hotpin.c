/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * test_engram_hotpin.c - Standalone C11 Verification Suite for Harmony V8
 *                        0-ULP Lossless Elastic Engram & Embedding RAM Caches
 *
 * Covers both components of q4_engram_hotpin:
 *   1. `q4_ple_row_lru_t`: 64-bit `row_id`-keyed 8-way packed-nibble dynamic LRU
 *      for Q4E2 Layer-1 PLE (`P4K_Q4_LLOYD`, `P4K_Q4_SYM`, `P4K_I8`).
 *   2. `q4_embed_hotpin_t`: Optional 4-16 MiB elastic `token_id[248,320]`
 *      direct-mapped hot-pin for `embed_tokens.weight` (`BF16`, `F16`, `INT8-row`).
 *
 * Verification pillars:
 *   [1] Exhaustive 65,536/65,536 non-FTZ FP16/BF16, packed-nibble LRU8, PLE hash
 *   [2] PLE LRU 0-ULP parity across Q4_LLOYD/Q4_SYM/I8, 74/138 B/slot capacity,
 *       warm-seed (rows & tokens), 16-head PLE lookup, exact 8-way eviction
 *   [3] PLE LRU O(1) latency & synthetic SlackTier dynamic-vs-static hit replay
 *   [4] PLE LRU elastic shrink-to-0B / regrow & 8-thread TSan concurrent stress
 *   [5] Embed hot-pin 0-ULP (BF16/F16/INT8 + .q4rm), < 1 MiB LUT, Arabic+Uthmani
 *       priority, partial & full shrink/regrow, & 8-thread TSan concurrent stress
 *   [6] 5,000-iteration malformed/overflow/bounds/CRC32 fuzz suite (both APIs)
 *   [7] Optional live real-data 0-ULP parity (`--real-q4e2`, `--real-q4rm`, or
 *       `Q4_ENGRAM_HOTPIN_REAL_Q4E2` / `Q4_ENGRAM_HOTPIN_REAL_Q4RM`)
 */
#define _GNU_SOURCE

#include "q4_engram_hotpin.h"
#ifndef Q4_HOTPIN_STANDALONE_ONLY
#include "q4_engram_async.h"
#include "q4_runtime.h"
#endif

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* =========================================================================
 * Test Harness Helpers
 * ========================================================================= */

static int g_tests_passed = 0;
static int g_tests_failed = 0;
static volatile uint64_t g_bench_u64 = 0ULL;
static volatile float    g_bench_f32 = 0.0f;

#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "FAIL [%s:%d]: ", __func__, __LINE__);              \
            fprintf(stderr, __VA_ARGS__);                                       \
            fprintf(stderr, "\n");                                              \
            g_tests_failed++;                                                   \
            return false;                                                       \
        }                                                                       \
    } while (0)

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static uint32_t float_bits(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static void wr_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static int pwrite_all(int fd, const void *buf, size_t nbytes, uint64_t offset) {
    const uint8_t *src = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < nbytes) {
        ssize_t w = pwrite(fd, src + done, nbytes - done, (off_t)(offset + (uint64_t)done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

static int pread_all(int fd, void *buf, size_t nbytes, uint64_t offset) {
    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0u;
    while (done < nbytes) {
        ssize_t r = pread(fd, dst + done, nbytes - done, (off_t)(offset + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static const float kTestLloydLut16[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9423f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9423f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f
};

static const uint64_t kTestPleVocab[Q4_PLE_TOTAL_HEADS] = {
    10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
    10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
    10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
    10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
};

static void fill_valid_q4e2_header(q4_engram_q4e2_header_t *hdr,
                                   uint32_t qtype,
                                   uint64_t n_rows_active,
                                   bool with_page_crc) {
    memset(hdr, 0, sizeof(*hdr));
    hdr->magic        = Q4_MAGIC_ENGRAM_P4K;
    hdr->version      = Q4_ENGRAM_P4K_VERSION;
    hdr->header_bytes = (uint32_t)sizeof(*hdr);
    hdr->flags        = with_page_crc ? Q4_ENGRAM_Q4E2_FLAG_PAGE_CRC32 : 0u;
    hdr->qtype        = qtype;
    hdr->data_offset  = Q4_ENGRAM_P4K_PAGE_BYTES;
    hdr->n_rows_active = n_rows_active;
    hdr->row_dim      = Q4_ENGRAM_P4K_ROW_DIM;
    hdr->page_bytes   = Q4_ENGRAM_P4K_PAGE_BYTES;
    hdr->layer_id     = Q4_PLE_LAYER_ID;
    hdr->max_ngram    = Q4_PLE_MAX_NGRAM;
    hdr->heads_per_ngram = Q4_PLE_HEADS_PER_NGRAM;
    hdr->eos_token_id = Q4_TOK_ENDOFTEXT;
    hdr->image_token_id = Q4_TOK_IMAGE_PAD;
    hdr->multipliers[0] = Q4_PLE_MULT_0;
    hdr->multipliers[1] = Q4_PLE_MULT_1;
    hdr->multipliers[2] = Q4_PLE_MULT_2;
    hdr->multipliers[3] = 0ULL;

    /* Scale head vocab proportionally for synthetic small tables while keeping primes valid */
    if (n_rows_active >= 160003086ULL) {
        uint64_t off = 0ULL;
        for (uint32_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
            hdr->head_vocab[h]   = kTestPleVocab[h];
            hdr->head_offsets[h] = off;
            off += kTestPleVocab[h];
        }
    } else {
        uint64_t per_head = n_rows_active / Q4_PLE_TOTAL_HEADS;
        if (per_head == 0ULL) per_head = 1ULL;
        uint64_t off = 0ULL;
        for (uint32_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
            hdr->head_vocab[h]   = per_head;
            hdr->head_offsets[h] = off % n_rows_active;
            off += per_head;
        }
    }

    if (qtype == Q4_QT_ENGRAM_P4K_I8) {
        hdr->rows_per_page       = Q4_ENGRAM_P4K_I8_ROWS;
        hdr->row_bytes           = Q4_ENGRAM_P4K_I8_ROW_BYTES;
        hdr->data_region_offset  = Q4_ENGRAM_P4K_I8_DATA_OFFSET;
        hdr->data_region_bytes   = Q4_ENGRAM_P4K_I8_DATA_BYTES;
        hdr->scale_region_offset = Q4_ENGRAM_P4K_I8_SCALE_OFFSET;
        hdr->scale_region_bytes  = Q4_ENGRAM_P4K_I8_SCALE_BYTES;
        hdr->trailer_offset      = Q4_ENGRAM_P4K_I8_TRAILER_OFFSET;
        hdr->trailer_bytes       = Q4_ENGRAM_P4K_I8_TRAILER_BYTES;
    } else {
        hdr->rows_per_page       = Q4_ENGRAM_P4K_Q4_ROWS;
        hdr->row_bytes           = Q4_ENGRAM_P4K_Q4_ROW_BYTES;
        hdr->data_region_offset  = Q4_ENGRAM_P4K_Q4_DATA_OFFSET;
        hdr->data_region_bytes   = Q4_ENGRAM_P4K_Q4_DATA_BYTES;
        hdr->scale_region_offset = Q4_ENGRAM_P4K_Q4_SCALE_OFFSET;
        hdr->scale_region_bytes  = Q4_ENGRAM_P4K_Q4_SCALE_BYTES;
        hdr->trailer_offset      = Q4_ENGRAM_P4K_Q4_TRAILER_OFFSET;
        hdr->trailer_bytes       = Q4_ENGRAM_P4K_Q4_TRAILER_BYTES;
        if (qtype == Q4_QT_ENGRAM_P4K_Q4_LLOYD) {
            memcpy(hdr->lut16, kTestLloydLut16, sizeof(hdr->lut16));
        }
    }

    hdr->n_pages          = (n_rows_active + (uint64_t)hdr->rows_per_page - 1ULL) /
                            (uint64_t)hdr->rows_per_page;
    hdr->n_rows_padded    = hdr->n_pages * (uint64_t)hdr->rows_per_page;
    hdr->payload_bytes    = hdr->n_pages * (uint64_t)Q4_ENGRAM_P4K_PAGE_BYTES;
    hdr->total_file_bytes = hdr->data_offset + hdr->payload_bytes;
    hdr->quant_flags      = Q4_ENGRAM_P4K_QFLAG_SUBNORMAL_OK;
    hdr->scale_audit_nan_inf = 0u;
    hdr->scale_audit_min_nz  = 1.0e-5f;
    hdr->scale_audit_max     = 0.5f;
    hdr->header_crc32        = 0u;
    hdr->header_crc32        = q4_hotpin_crc32(hdr, sizeof(*hdr));
}

/* Deterministic row generator for ground-truth 0-ULP checks */
static void synth_q4e2_row_pattern(uint64_t row_id,
                                   uint32_t row_bytes,
                                   uint8_t *out_raw,
                                   uint16_t *out_scale) {
    uint64_t rng = (row_id + 1ULL) * 0x9E3779B97F4A7C15ULL ^ 0xA5A55A5A12345678ULL;
    for (uint32_t i = 0u; i < row_bytes; i++) {
        out_raw[i] = (uint8_t)(xorshift64(&rng) & 0xFFu);
    }
    /* Mix normal, subnormal, zero, and negative FP16 scales deterministically */
    if ((row_id % 37ULL) == 0ULL) {
        *out_scale = 0x0000u; /* +0.0 */
    } else if ((row_id % 19ULL) == 0ULL) {
        *out_scale = (uint16_t)(1u + (row_id % 1023ULL)); /* Subnormal FP16 */
    } else if ((row_id % 23ULL) == 0ULL) {
        *out_scale = (uint16_t)(0x8000u | (1u + (row_id % 511ULL))); /* Negative subnormal */
    } else {
        uint16_t exp5 = (uint16_t)(5u + (row_id % 14u)); /* Normal finite FP16 */
        uint16_t mant = (uint16_t)(xorshift64(&rng) & 0x03FFu);
        *out_scale = (uint16_t)((exp5 << 10) | mant);
    }
}

static bool write_synthetic_q4e2_file(const char *path,
                                      uint32_t qtype,
                                      uint64_t n_rows_active,
                                      bool with_page_crc,
                                      q4_engram_q4e2_header_t *out_hdr) {
    q4_engram_q4e2_header_t hdr;
    fill_valid_q4e2_header(&hdr, qtype, n_rows_active, with_page_crc);

    int fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) return false;
    if (pwrite_all(fd, &hdr, sizeof(hdr), 0ULL) != 0) {
        close(fd);
        return false;
    }

    uint8_t page[Q4_ENGRAM_P4K_PAGE_BYTES];
    for (uint64_t pg = 0ULL; pg < hdr.n_pages; pg++) {
        memset(page, 0, sizeof(page));
        for (uint32_t s = 0u; s < hdr.rows_per_page; s++) {
            uint64_t rid = pg * (uint64_t)hdr.rows_per_page + (uint64_t)s;
            if (rid >= n_rows_active) break;
            uint16_t sc = 0u;
            synth_q4e2_row_pattern(rid, hdr.row_bytes,
                                   page + (size_t)s * (size_t)hdr.row_bytes, &sc);
            wr_u16_le(page + hdr.scale_region_offset + (size_t)s * 2u, sc);
        }
        if (with_page_crc) {
            uint32_t crc = q4_hotpin_crc32(page, Q4_ENGRAM_P4K_PAGE_BYTES - 4u);
            wr_u32_le(page + Q4_ENGRAM_P4K_PAGE_BYTES - 4u, crc);
        }
        uint64_t off = hdr.data_offset + pg * (uint64_t)Q4_ENGRAM_P4K_PAGE_BYTES;
        if (pwrite_all(fd, page, sizeof(page), off) != 0) {
            close(fd);
            return false;
        }
    }
    close(fd);
    if (out_hdr) *out_hdr = hdr;
    return true;
}

static void synth_embed_row_pattern(uint32_t tok,
                                    uint32_t qtype,
                                    uint32_t embd_dim,
                                    uint8_t *out_raw,
                                    float *out_scale) {
    uint64_t rng = ((uint64_t)tok + 7ULL) * 0x517CC1B727220A95ULL ^ 0xC6A4A7935BD1E995ULL;
    if (qtype == Q4_QT_BF16) {
        for (uint32_t d = 0u; d < embd_dim; d++) {
            uint16_t exp8 = (uint16_t)(118u + (xorshift64(&rng) % 16u));
            uint16_t mant = (uint16_t)(xorshift64(&rng) & 0x7Fu);
            uint16_t sgn  = (uint16_t)((xorshift64(&rng) & 1u) << 15);
            wr_u16_le(out_raw + (size_t)d * 2u, (uint16_t)(sgn | (exp8 << 7) | mant));
        }
        if (out_scale) *out_scale = 1.0f;
    } else if (qtype == Q4_QT_F16) {
        for (uint32_t d = 0u; d < embd_dim; d++) {
            uint16_t h;
            if ((d % 31u) == 0u) {
                h = (uint16_t)(1u + ((tok + d) % 1023u)); /* Subnormal FP16 */
            } else {
                uint16_t exp5 = (uint16_t)(8u + (xorshift64(&rng) % 10u));
                uint16_t mant = (uint16_t)(xorshift64(&rng) & 0x3FFu);
                uint16_t sgn  = (uint16_t)((xorshift64(&rng) & 1u) << 15);
                h = (uint16_t)(sgn | (exp5 << 10) | mant);
            }
            wr_u16_le(out_raw + (size_t)d * 2u, h);
        }
        if (out_scale) *out_scale = 1.0f;
    } else {
        for (uint32_t d = 0u; d < embd_dim; d++) {
            out_raw[d] = (uint8_t)(xorshift64(&rng) & 0xFFu);
        }
        if (out_scale) {
            *out_scale = 0.0025f * (float)(1u + (tok % 37u));
        }
    }
}

static void ref_dequant_embed_row(uint32_t qtype,
                                  uint32_t embd_dim,
                                  const uint8_t *raw,
                                  float row_scale,
                                  float *out_f32) {
    if (qtype == Q4_QT_BF16) {
        for (uint32_t d = 0u; d < embd_dim; d++) {
            uint16_t b = (uint16_t)raw[2u * d] | ((uint16_t)raw[2u * d + 1u] << 8);
            out_f32[d] = q4_hotpin_bf16_to_f32(b);
        }
    } else if (qtype == Q4_QT_F16) {
        for (uint32_t d = 0u; d < embd_dim; d++) {
            uint16_t h = (uint16_t)raw[2u * d] | ((uint16_t)raw[2u * d + 1u] << 8);
            out_f32[d] = q4_hotpin_f16_to_f32(h);
        }
    } else {
        const int8_t *qs = (const int8_t *)raw;
        for (uint32_t d = 0u; d < embd_dim; d++) {
            out_f32[d] = (float)qs[d] * row_scale;
        }
    }
}

/* =========================================================================
 * Test 1: Exhaustive 65,536/65,536 Non-FTZ FP16 & BF16, LRU8, & PLE Hash
 * ========================================================================= */

static bool test1_exact_primitives(void) {
    /* 1a. Exhaustive 65,536/65,536 IEEE-754 binary16 -> binary32 */
    for (uint32_t h = 0u; h < 65536u; h++) {
        float got = q4_hotpin_f16_to_f32((uint16_t)h);
        uint32_t got_u = float_bits(got);

        uint32_t sign = (h & 0x8000u) << 16;
        uint32_t exp5 = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t ref_u = 0u;
        if (exp5 == 0x1Fu) {
            ref_u = sign | 0x7F800000u | (mant << 13);
        } else if (exp5 == 0u) {
            if (mant == 0u) {
                ref_u = sign;
            } else {
                uint32_t m = mant;
                int e = -14;
                while ((m & 0x0400u) == 0u) {
                    m <<= 1;
                    e--;
                }
                m &= 0x03FFu;
                ref_u = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
            }
        } else {
            ref_u = sign | ((exp5 + 112u) << 23) | (mant << 13);
        }
        CHECK(got_u == ref_u, "FP16 mismatch at 0x%04x: got=0x%08x ref=0x%08x", h, got_u, ref_u);
    }

    /* 1b. Exhaustive 65,536/65,536 BF16 -> binary32 */
    for (uint32_t b = 0u; b < 65536u; b++) {
        float got = q4_hotpin_bf16_to_f32((uint16_t)b);
        CHECK(float_bits(got) == (b << 16), "BF16 mismatch at 0x%04x", b);
    }

    /* 1c. Exhaustive packed-nibble 8-way LRU bijection + exact eviction order */
    uint32_t lru = Q4_PLE_LRU_INIT_ORDER;
    CHECK(q4_ple_lru8_victim(lru) == 7u, "initial victim != 7");
    for (uint32_t w = 0u; w < 8u; w++) {
        lru = q4_ple_lru8_promote(lru, w);
    }
    /* After promoting 0,1,2,3,4,5,6,7: MRU=7, LRU victim=0 */
    CHECK((lru & 0xFu) == 7u, "MRU after 0..7 != 7");
    CHECK(q4_ple_lru8_victim(lru) == 0u, "victim after 0..7 != 0");
    lru = q4_ple_lru8_promote(lru, 0u);
    CHECK((lru & 0xFu) == 0u && q4_ple_lru8_victim(lru) == 1u, "promote victim 0 failed");
    lru = q4_ple_lru8_promote(lru, 3u);
    CHECK((lru & 0xFu) == 3u && q4_ple_lru8_victim(lru) == 1u, "promote mid way 3 failed");

    uint64_t rng = 0xDEADBEEFCAFEBABEULL;
    for (uint32_t iter = 0u; iter < 10000u; iter++) {
        uint32_t w = (uint32_t)(xorshift64(&rng) & 7u);
        lru = q4_ple_lru8_promote(lru, w);
        CHECK((lru & 0xFu) == w, "MRU != promoted way %u", w);
        uint8_t seen = 0u;
        for (uint32_t pos = 0u; pos < 8u; pos++) {
            uint32_t nib = (lru >> (pos * 4u)) & 0xFu;
            CHECK(nib < 8u, "invalid nibble %u", nib);
            seen |= (uint8_t)(1u << nib);
        }
        CHECK(seen == 0xFFu, "LRU8 bijection broken: mask=0x%02x", seen);
    }

    /* 1d. PLE 16-head 64-bit hash exact parity incl. EOS context reset */
    q4_engram_q4e2_header_t hdr;
    fill_valid_q4e2_header(&hdr, Q4_QT_ENGRAM_P4K_Q4_LLOYD, 160003086ULL, true);
    uint64_t rows_a[Q4_PLE_TOTAL_HEADS], rows_b[Q4_PLE_TOTAL_HEADS];
    q4_hotpin_ple_hash(&hdr, 12345, (int32_t)Q4_TOK_ENDOFTEXT, 42, rows_a);
    q4_hotpin_ple_hash(&hdr, 99999, (int32_t)Q4_TOK_ENDOFTEXT, 42, rows_b);
    /* When t_m1 == EOS, t_m2 MUST be reset to EOS so rows_a == rows_b across all 16 heads! */
    CHECK(memcmp(rows_a, rows_b, sizeof(rows_a)) == 0, "PLE EOS context reset mismatch");
    for (uint32_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
        CHECK(rows_a[h] >= hdr.head_offsets[h] &&
              rows_a[h] < hdr.head_offsets[h] + hdr.head_vocab[h],
              "PLE hash head %u out of head range", h);
    }

    printf("[PASS] test1_exact_primitives: 65536/65536 FP16+BF16 0-ULP, 10000-iter LRU8 bijection, 16-head PLE hash\n");
    return true;
}

/* =========================================================================
 * Test 2: Component 1 (`q4_ple_row_lru_t`) 0-ULP Across Q4_LLOYD/Q4_SYM/I8,
 *         Capacity Accounting (74/138 B/slot), Warm-Seed, & Exact Eviction
 * ========================================================================= */

static bool test2_ple_lru_0ulp_and_capacity(void) {
    /* 2a. Exact capacity & RAM-tier config checks */
    uint32_t ns16_q4 = 0u, ns64_q4 = 0u, ns16_i8 = 0u, ns64_i8 = 0u;
    size_t tot16_q4 = 0u, tot64_q4 = 0u, tot16_i8 = 0u, tot64_i8 = 0u;
    uint32_t cap16_q4 = q4_ple_row_lru_estimate_capacity(
        Q4_QT_ENGRAM_P4K_Q4_LLOYD, Q4_PLE_LRU_BUDGET_8GB_DEFAULT, &ns16_q4, &tot16_q4);
    uint32_t cap64_q4 = q4_ple_row_lru_estimate_capacity(
        Q4_QT_ENGRAM_P4K_Q4_LLOYD, Q4_PLE_LRU_BUDGET_16GB_DEFAULT, &ns64_q4, &tot64_q4);
    uint32_t cap16_i8 = q4_ple_row_lru_estimate_capacity(
        Q4_QT_ENGRAM_P4K_I8, Q4_PLE_LRU_BUDGET_8GB_DEFAULT, &ns16_i8, &tot16_i8);
    uint32_t cap64_i8 = q4_ple_row_lru_estimate_capacity(
        Q4_QT_ENGRAM_P4K_I8, Q4_PLE_LRU_BUDGET_16GB_DEFAULT, &ns64_i8, &tot64_i8);

    CHECK(tot16_q4 <= Q4_PLE_LRU_BUDGET_8GB_DEFAULT && cap16_q4 >= 226000u && cap16_q4 == ns16_q4 * 8u,
          "16 MiB Q4 capacity unexpected: cap=%u tot=%zu", cap16_q4, tot16_q4);
    CHECK(tot64_q4 <= Q4_PLE_LRU_BUDGET_16GB_DEFAULT && cap64_q4 >= 906000u && cap64_q4 == ns64_q4 * 8u,
          "64 MiB Q4 capacity unexpected: cap=%u tot=%zu", cap64_q4, tot64_q4);
    CHECK(tot16_i8 <= Q4_PLE_LRU_BUDGET_8GB_DEFAULT && cap16_i8 >= 121000u && cap16_i8 == ns16_i8 * 8u,
          "16 MiB I8 capacity unexpected: cap=%u tot=%zu", cap16_i8, tot16_i8);
    CHECK(tot64_i8 <= Q4_PLE_LRU_BUDGET_16GB_DEFAULT && cap64_i8 >= 486000u && cap64_i8 == ns64_i8 * 8u,
          "64 MiB I8 capacity unexpected: cap=%u tot=%zu", cap64_i8, tot64_i8);

    q4_ple_row_lru_cfg_t tier_cfg;
    q4_ple_row_lru_cfg_for_ram_tier(&tier_cfg, 8192u);
    CHECK(tier_cfg.budget_bytes == Q4_PLE_LRU_BUDGET_8GB_DEFAULT, "8GB tier mismatch");
    q4_ple_row_lru_cfg_for_ram_tier(&tier_cfg, 12288u);
    CHECK(tier_cfg.budget_bytes == Q4_PLE_LRU_BUDGET_12GB_DEFAULT, "12GB tier mismatch");
    q4_ple_row_lru_cfg_for_ram_tier(&tier_cfg, 16384u);
    CHECK(tier_cfg.budget_bytes == Q4_PLE_LRU_BUDGET_16GB_DEFAULT, "16GB tier mismatch");

    /* 2b. 0-ULP parity across ALL 3 Q4E2 formats */
    const uint32_t qtypes[3] = {
        Q4_QT_ENGRAM_P4K_Q4_LLOYD,
        Q4_QT_ENGRAM_P4K_Q4_SYM,
        Q4_QT_ENGRAM_P4K_I8
    };
    const char *qnames[3] = { "P4K_Q4_LLOYD", "P4K_Q4_SYM", "P4K_I8" };
    const uint64_t n_rows = 2048ULL;

    for (int qi = 0; qi < 3; qi++) {
        char path[128];
        snprintf(path, sizeof(path), "/tmp/test_ple_lru_%d_%u.q4e2", (int)getpid(), qtypes[qi]);
        q4_engram_q4e2_header_t hdr;
        CHECK(write_synthetic_q4e2_file(path, qtypes[qi], n_rows, true, &hdr),
              "failed to create synthetic %s", qnames[qi]);

        q4_ple_row_lru_cfg_t cfg;
        q4_ple_row_lru_cfg_default(&cfg);
        cfg.budget_bytes = 2ULL * 1024ULL * 1024ULL; /* Plenty for all 2048 rows w/ 0 conflict */

        int err = 0;
        q4_ple_row_lru_t *lru = q4_ple_row_lru_open_q4e2(path, &cfg, &err);
        CHECK(lru != NULL && err == Q4_HOTPIN_OK, "open %s failed: err=%d", qnames[qi], err);

        q4_ple_row_lru_stats_t st;
        q4_ple_row_lru_get_stats(lru, &st);
        CHECK(st.slot_bytes == ((qtypes[qi] == Q4_QT_ENGRAM_P4K_I8)
                                ? Q4_PLE_LRU_I8_SLOT_BYTES : Q4_PLE_LRU_Q4_SLOT_BYTES),
              "slot_bytes mismatch for %s: %u", qnames[qi], st.slot_bytes);
        CHECK(st.live_total_bytes <= cfg.budget_bytes && !st.is_shrunk && st.backing_file_open,
              "stats mismatch on open for %s", qnames[qi]);

        /* Warm-seed unsorted + duplicate + OOB row_ids */
        uint64_t seed_ids[600];
        for (uint32_t i = 0u; i < 512u; i++) seed_ids[i] = (uint64_t)((i * 37u) % 512u);
        for (uint32_t i = 512u; i < 580u; i++) seed_ids[i] = (uint64_t)(i - 512u); /* dups */
        for (uint32_t i = 580u; i < 600u; i++) seed_ids[i] = n_rows + i;           /* OOB */
        int64_t seeded = q4_ple_row_lru_warm_seed_rows(lru, seed_ids, 600u);
        CHECK(seeded == 512, "warm_seed_rows %s: got %lld expected 512", qnames[qi], (long long)seeded);

        /* Warm-seed bilingual token stream */
        const int32_t tok_stream[16] = {
            101, 202, 303, 128000, 128001, 128002, 128003,
            (int32_t)Q4_TOK_ENDOFTEXT, 7, 8, 9, 10, 128500, 128501, 128502, 42
        };
        int64_t tok_seeded = q4_ple_row_lru_warm_seed_tokens(lru, tok_stream, 16u);
        CHECK(tok_seeded > 0, "warm_seed_tokens %s failed: %lld", qnames[qi], (long long)tok_seeded);

        int ref_fd = open(path, O_RDONLY);
        CHECK(ref_fd >= 0, "open ref_fd failed");

        /* Check 0-ULP bit-exact parity for seeded rows via lookup_fp32, lookup_raw, & guarded */
        q4_ple_row_lru_read_guard_t guard;
        CHECK(q4_ple_row_lru_read_begin(lru, &guard), "read_begin failed");
        for (uint64_t rid = 0ULL; rid < 512ULL; rid++) {
            float ref_f32[Q4_ENGRAM_P4K_ROW_DIM];
            uint8_t ref_raw[Q4_ENGRAM_P4K_I8_ROW_BYTES];
            uint16_t ref_sc = 0u;
            CHECK(q4_hotpin_direct_read_q4e2_row(ref_fd, &hdr, rid, true,
                                                 ref_raw, &ref_sc, ref_f32) == Q4_HOTPIN_OK,
                  "direct_read failed");

            size_t slot_idx = 0u;
            CHECK(q4_ple_row_lru_probe_guarded(&guard, rid, &slot_idx) == Q4_HOTPIN_HIT,
                  "probe_guarded miss on seeded row %llu", (unsigned long long)rid);
            float g_f32[Q4_ENGRAM_P4K_ROW_DIM];
            CHECK(q4_ple_row_lru_dequant_slot_guarded(&guard, slot_idx, rid, g_f32) == Q4_HOTPIN_HIT,
                  "dequant_slot_guarded failed");
            CHECK(memcmp(g_f32, ref_f32, sizeof(ref_f32)) == 0,
                  "0-ULP mismatch guarded %s row %llu", qnames[qi], (unsigned long long)rid);
            /* Wrong expected_row_id on same slot must safely return MISS (anti-TOCTOU) */
            CHECK(q4_ple_row_lru_dequant_slot_guarded(&guard, slot_idx, rid + 1ULL, g_f32) == Q4_HOTPIN_MISS,
                  "dequant_slot_guarded accepted mismatched expected_row_id");
            /* Combined lookup_fp32_guarded must also match 0-ULP */
            float g2_f32[Q4_ENGRAM_P4K_ROW_DIM];
            CHECK(q4_ple_row_lru_lookup_fp32_guarded(&guard, rid, g2_f32) == Q4_HOTPIN_HIT,
                  "lookup_fp32_guarded miss on seeded row %llu", (unsigned long long)rid);
            CHECK(memcmp(g2_f32, ref_f32, sizeof(ref_f32)) == 0,
                  "0-ULP mismatch lookup_fp32_guarded %s row %llu", qnames[qi], (unsigned long long)rid);
        }
        q4_ple_row_lru_read_end(&guard);

        for (uint64_t rid = 0ULL; rid < 512ULL; rid += 7ULL) {
            float ref_f32[Q4_ENGRAM_P4K_ROW_DIM], got_f32[Q4_ENGRAM_P4K_ROW_DIM];
            uint8_t ref_raw[Q4_ENGRAM_P4K_I8_ROW_BYTES], got_raw[Q4_ENGRAM_P4K_I8_ROW_BYTES];
            uint16_t ref_sc = 0u, got_sc = 0u;
            CHECK(q4_hotpin_direct_read_q4e2_row(ref_fd, &hdr, rid, true,
                                                 ref_raw, &ref_sc, ref_f32) == Q4_HOTPIN_OK,
                  "direct_read failed");
            CHECK(q4_ple_row_lru_lookup_fp32(lru, rid, got_f32) == Q4_HOTPIN_HIT, "lookup_fp32 miss");
            CHECK(memcmp(got_f32, ref_f32, sizeof(ref_f32)) == 0, "0-ULP mismatch lookup_fp32");
            CHECK(q4_ple_row_lru_lookup_raw(lru, rid, got_raw, sizeof(got_raw), &got_sc) == Q4_HOTPIN_HIT,
                  "lookup_raw miss");
            CHECK(got_sc == ref_sc && memcmp(got_raw, ref_raw, hdr.row_bytes) == 0, "lookup_raw mismatch");
        }

        /* Verify 16-head PLE lookup_token_ple_fp32 on seeded token context */
        float ple_out[Q4_PLE_TOTAL_DIM];
        uint16_t hit_mask = 0u;
        uint64_t head_rids[Q4_PLE_TOTAL_HEADS];
        uint32_t h_hits = q4_ple_row_lru_lookup_token_ple_fp32(
            lru, 128500, 128501, 128502, ple_out, &hit_mask, head_rids);
        CHECK(h_hits == Q4_PLE_TOTAL_HEADS && hit_mask == 0xFFFFu,
              "16-head PLE lookup expected 16 hits, got %u mask=0x%04x", h_hits, hit_mask);
        for (uint32_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
            float ref_f32[Q4_ENGRAM_P4K_ROW_DIM];
            CHECK(q4_hotpin_direct_read_q4e2_row(ref_fd, &hdr, head_rids[h], true,
                                                 NULL, NULL, ref_f32) == Q4_HOTPIN_OK,
                  "direct_read head failed");
            CHECK(memcmp(ple_out + (size_t)h * Q4_ENGRAM_P4K_ROW_DIM, ref_f32, sizeof(ref_f32)) == 0,
                  "16-head 0-ULP mismatch head %u", h);
        }

        /* Verify cache-aside lookup_or_fetch_fp32 (miss -> UFS fetch -> insert -> hit) */
        uint64_t cold_rid = n_rows;
        float f_miss[Q4_ENGRAM_P4K_ROW_DIM], f_hit[Q4_ENGRAM_P4K_ROW_DIM], f_ref[Q4_ENGRAM_P4K_ROW_DIM];
        for (uint64_t r = n_rows - 1ULL; r >= 512ULL; r--) {
            if (q4_ple_row_lru_lookup_fp32(lru, r, f_miss) == Q4_HOTPIN_MISS) {
                cold_rid = r;
                break;
            }
        }
        CHECK(cold_rid < n_rows, "could not find unseeded cold row");
        bool was_hit = true;
        CHECK(q4_ple_row_lru_lookup_or_fetch_fp32(lru, cold_rid, f_miss, &was_hit) == Q4_HOTPIN_OK,
              "lookup_or_fetch miss path failed");
        CHECK(!was_hit, "cold row unexpectedly hit");
        CHECK(q4_ple_row_lru_lookup_or_fetch_fp32(lru, cold_rid, f_hit, &was_hit) == Q4_HOTPIN_OK,
              "lookup_or_fetch hit path failed");
        CHECK(was_hit, "warmed row did not hit");
        CHECK(q4_hotpin_direct_read_q4e2_row(ref_fd, &hdr, cold_rid, true,
                                             NULL, NULL, f_ref) == Q4_HOTPIN_OK,
              "direct_read cold failed");
        CHECK(memcmp(f_miss, f_ref, sizeof(f_ref)) == 0 && memcmp(f_hit, f_ref, sizeof(f_ref)) == 0,
              "lookup_or_fetch 0-ULP mismatch");

        close(ref_fd);
        q4_ple_row_lru_destroy(lru);
        unlink(path);
    }

    /* 2c. Exact 8-way LRU eviction proof on a 1-set (8-row) cache */
    q4_engram_q4e2_header_t tiny_hdr;
    fill_valid_q4e2_header(&tiny_hdr, Q4_QT_ENGRAM_P4K_Q4_LLOYD, 1024ULL, false);
    q4_ple_row_lru_cfg_t tiny_cfg;
    q4_ple_row_lru_cfg_default(&tiny_cfg);
    tiny_cfg.use_mmap     = false;
    tiny_cfg.budget_bytes = 800ULL; /* Exact 1 set = 8 ways */
    int err = 0;
    q4_ple_row_lru_t *tiny = q4_ple_row_lru_create_empty(&tiny_hdr, &tiny_cfg, &err);
    CHECK(tiny != NULL && err == Q4_HOTPIN_OK, "create_empty 1-set failed: %d", err);
    q4_ple_row_lru_stats_t tst;
    q4_ple_row_lru_get_stats(tiny, &tst);
    CHECK(tst.n_sets == 1u && tst.capacity_rows == 8u, "expected 1 set / 8 rows, got %u / %u",
          tst.n_sets, tst.capacity_rows);

    uint8_t raw[Q4_ENGRAM_P4K_Q4_ROW_BYTES];
    uint16_t sc = 0u;
    for (uint64_t r = 0ULL; r < 8ULL; r++) {
        synth_q4e2_row_pattern(r, Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
        CHECK(q4_ple_row_lru_insert_raw(tiny, r, raw, sc) == Q4_HOTPIN_OK, "insert failed");
    }
    /* Promote row 0 to MRU -> row 1 becomes LRU victim! */
    float tmp_f32[Q4_ENGRAM_P4K_ROW_DIM];
    CHECK(q4_ple_row_lru_lookup_fp32(tiny, 0ULL, tmp_f32) == Q4_HOTPIN_HIT, "row 0 should hit");
    /* Insert row 8 -> MUST evict row 1 while keeping row 0 and rows 2..8 */
    synth_q4e2_row_pattern(8ULL, Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
    CHECK(q4_ple_row_lru_insert_raw(tiny, 8ULL, raw, sc) == Q4_HOTPIN_OK, "insert row 8 failed");
    CHECK(q4_ple_row_lru_lookup_fp32(tiny, 1ULL, tmp_f32) == Q4_HOTPIN_MISS, "row 1 should have been evicted");
    CHECK(q4_ple_row_lru_lookup_fp32(tiny, 0ULL, tmp_f32) == Q4_HOTPIN_HIT, "row 0 should survive");
    CHECK(q4_ple_row_lru_lookup_fp32(tiny, 8ULL, tmp_f32) == Q4_HOTPIN_HIT, "row 8 should hit");
    q4_ple_row_lru_get_stats(tiny, &tst);
    CHECK(tst.used_rows == 8u && tst.evictions == 1ULL,
          "exact eviction stats mismatch: used=%u evictions=%llu",
          tst.used_rows, (unsigned long long)tst.evictions);
    q4_ple_row_lru_destroy(tiny);

    printf("[PASS] test2_ple_lru_0ulp_and_capacity: 0-ULP across Q4_LLOYD/Q4_SYM/I8, "
           "cap16M_q4=%u (%zu B), cap64M_q4=%u (%zu B), cap16M_i8=%u, exact 8-way LRU eviction\n",
           cap16_q4, tot16_q4, cap64_q4, tot64_q4, cap16_i8);
    return true;
}

/* =========================================================================
 * Test 3: Component 1 O(1) Latency & Synthetic Dynamic-vs-Static Hit Replay
 * ========================================================================= */

static bool test3_ple_lru_latency_and_replay(void) {
    q4_engram_q4e2_header_t hdr;
    fill_valid_q4e2_header(&hdr, Q4_QT_ENGRAM_P4K_Q4_LLOYD, 160003086ULL, true);

    /* 3a. O(1) latency on 16 MiB slab (~226.7K rows) */
    q4_ple_row_lru_cfg_t cfg;
    q4_ple_row_lru_cfg_default(&cfg);
    cfg.budget_bytes = Q4_PLE_LRU_BUDGET_8GB_DEFAULT;
    int err = 0;
    q4_ple_row_lru_t *lru = q4_ple_row_lru_create_empty(&hdr, &cfg, &err);
    CHECK(lru != NULL && err == Q4_HOTPIN_OK, "create 16 MiB LRU failed: %d", err);

    const uint32_t n_probe = 16384u;
    uint64_t *hot_rids = (uint64_t *)malloc((size_t)n_probe * sizeof(uint64_t));
    if (!hot_rids) {
        q4_ple_row_lru_destroy(lru);
        CHECK(false, "oom");
    }
    uint8_t raw[Q4_ENGRAM_P4K_Q4_ROW_BYTES];
    uint16_t sc = 0u;
    uint64_t rng = 0x1122334455667788ULL;
    for (uint32_t i = 0u; i < n_probe; i++) {
        uint64_t rid = xorshift64(&rng) % hdr.n_rows_active;
        hot_rids[i] = rid;
        synth_q4e2_row_pattern(rid, Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
        if (q4_ple_row_lru_insert_raw(lru, rid, raw, sc) != Q4_HOTPIN_OK) {
            free(hot_rids);
            q4_ple_row_lru_destroy(lru);
            CHECK(false, "insert failed");
        }
    }

    /* Read-only guarded 8-way tag probe latency */
    q4_ple_row_lru_read_guard_t guard;
    if (!q4_ple_row_lru_read_begin(lru, &guard)) {
        free(hot_rids);
        q4_ple_row_lru_destroy(lru);
        CHECK(false, "read_begin failed");
    }
    const uint32_t n_iters = 500000u;
    uint64_t sink_slot = 0ULL;
    uint64_t t0 = now_ns();
    for (uint32_t i = 0u; i < n_iters; i++) {
        size_t sl = 0u;
        q4_hotpin_status_t st = q4_ple_row_lru_probe_guarded(
            &guard, hot_rids[(i + (uint32_t)(sink_slot & 1ULL)) & (n_probe - 1u)], &sl);
        sink_slot += (uint64_t)(st == Q4_HOTPIN_HIT) + (uint64_t)sl;
    }
    uint64_t t1 = now_ns();
    q4_ple_row_lru_read_end(&guard);
    double guarded_probe_ns = (double)(t1 - t0) / (double)n_iters;

    /* Full thread-safe dynamic lookup + LRU promote + 0-ULP dequant */
    float out_f32[Q4_ENGRAM_P4K_ROW_DIM];
    float sink_f = 0.0f;
    const uint32_t n_full = 100000u;
    t0 = now_ns();
    for (uint32_t i = 0u; i < n_full; i++) {
        q4_hotpin_status_t st = q4_ple_row_lru_lookup_fp32(lru, hot_rids[i & (n_probe - 1u)], out_f32);
        if (st == Q4_HOTPIN_HIT) sink_f += out_f32[0];
    }
    t1 = now_ns();
    double full_lookup_ns = (double)(t1 - t0) / (double)n_full;

    /* 16-head PLE token lookup */
    float ple_out[Q4_PLE_TOTAL_DIM];
    uint16_t mask16 = 0u;
    uint64_t rids16[Q4_PLE_TOTAL_HEADS];
    q4_hotpin_ple_hash(&hdr, 1000, 2000, 3000, rids16);
    for (uint32_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
        synth_q4e2_row_pattern(rids16[h], Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
        if (q4_ple_row_lru_insert_raw(lru, rids16[h], raw, sc) != Q4_HOTPIN_OK) {
            free(hot_rids);
            q4_ple_row_lru_destroy(lru);
            CHECK(false, "insert head failed");
        }
    }
    const uint32_t n_tok_iters = 20000u;
    t0 = now_ns();
    for (uint32_t i = 0u; i < n_tok_iters; i++) {
        uint32_t h = q4_ple_row_lru_lookup_token_ple_fp32(lru, 1000, 2000, 3000, ple_out, &mask16, NULL);
        sink_slot += (uint64_t)h;
        sink_f += ple_out[0];
    }
    t1 = now_ns();
    double ple16_ns = (double)(t1 - t0) / (double)n_tok_iters;
    g_bench_u64 += sink_slot;
    g_bench_f32 += sink_f;
    free(hot_rids);
    q4_ple_row_lru_destroy(lru);

    /* 3b. Synthetic SlackTier-style session-shifting bilingual EN+AR+Code replay:
     * Dynamic row_id LRU vs Static hot-list across 8/16/32/64 MiB budgets. */
    const uint64_t budgets[4] = {
        8ULL  * 1024ULL * 1024ULL,
        16ULL * 1024ULL * 1024ULL,
        32ULL * 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL
    };
    const uint32_t n_session_toks = 4096u;
    int32_t *session_stream = (int32_t *)malloc((size_t)n_session_toks * sizeof(int32_t));
    CHECK(session_stream != NULL, "oom");
    /* Build a synthetic 2-phase bilingual EN+AR+Code session:
     * Phase A (turns 1-2): 350 recurring Arabic+Code tokens (not in static top-K)
     * Phase B (turns 3-4): 350 recurring EN+Code symbols (reused across turns) */
    uint64_t srng = 0x55AA33CC77EE1199ULL;
    for (uint32_t i = 0u; i < n_session_toks; i++) {
        uint32_t phase = (i < n_session_toks / 2u) ? 0u : 1u;
        uint32_t r = (uint32_t)(xorshift64(&srng) % 100u);
        if (r < 65u) {
            /* Session-local repeating phrase window (32-token cyclic code/Arabic patterns) */
            uint32_t base = phase ? 90000u : 135000u;
            session_stream[i] = (int32_t)(base + (i % 48u));
        } else if (r < 90u) {
            /* Global frequent bilingual tokens */
            session_stream[i] = (int32_t)(xorshift64(&srng) % 256u);
        } else {
            /* Long-tail cold tokens */
            session_stream[i] = (int32_t)(xorshift64(&srng) % Q4_VOCAB_SIZE);
        }
    }

    double dyn_rates[4] = {0}, stat_rates[4] = {0};
    for (int bi = 0; bi < 4; bi++) {
        q4_ple_row_lru_cfg_t bcfg;
        q4_ple_row_lru_cfg_default(&bcfg);
        bcfg.budget_bytes = budgets[bi];
        q4_ple_row_lru_t *dyn = q4_ple_row_lru_create_empty(&hdr, &bcfg, &err);
        q4_ple_row_lru_t *sta = q4_ple_row_lru_create_empty(&hdr, &bcfg, &err);
        CHECK(dyn != NULL && sta != NULL, "create replay LRUs failed");

        /* Pre-seed static cache ONLY with global tokens [0..255] bigrams (no dynamic admission) */
        for (uint32_t a = 0u; a < 24u; a++) {
            for (uint32_t b = 0u; b < 24u; b++) {
                uint64_t r16[Q4_PLE_TOTAL_HEADS];
                q4_hotpin_ple_hash(&hdr, (int32_t)a, (int32_t)b, (int32_t)((a + b) & 31u), r16);
                for (uint32_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
                    synth_q4e2_row_pattern(r16[h], Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
                    (void)q4_ple_row_lru_insert_raw(sta, r16[h], raw, sc);
                }
            }
        }

        uint64_t dyn_hits = 0ULL, sta_hits = 0ULL, total_probes = 0ULL;
        for (uint32_t i = 0u; i < n_session_toks; i++) {
            int32_t t0_id  = session_stream[i];
            int32_t tm1_id = (i >= 1u) ? session_stream[i - 1u] : -1;
            int32_t tm2_id = (i >= 2u) ? session_stream[i - 2u] : -1;
            uint64_t r16[Q4_PLE_TOTAL_HEADS];
            uint16_t dmask = 0u, smask = 0u;

            uint32_t dh = q4_ple_row_lru_lookup_token_ple_fp32(dyn, tm2_id, tm1_id, t0_id, ple_out, &dmask, r16);
            uint32_t sh = q4_ple_row_lru_lookup_token_ple_fp32(sta, tm2_id, tm1_id, t0_id, ple_out, &smask, NULL);
            dyn_hits += dh;
            sta_hits += sh;
            total_probes += Q4_PLE_TOTAL_HEADS;

            /* Dynamic LRU admits misses on the fly; static does not */
            if (dmask != 0xFFFFu) {
                for (uint32_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
                    if ((dmask & (uint16_t)(1u << h)) == 0u) {
                        synth_q4e2_row_pattern(r16[h], Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
                        (void)q4_ple_row_lru_insert_raw(dyn, r16[h], raw, sc);
                    }
                }
            }
        }
        dyn_rates[bi]  = 100.0 * (double)dyn_hits / (double)total_probes;
        stat_rates[bi] = 100.0 * (double)sta_hits / (double)total_probes;
        CHECK(dyn_rates[bi] > stat_rates[bi] * 2.0,
              "expected dynamic LRU to crush static baseline at %llu MiB (dyn=%.1f%% stat=%.1f%%)",
              (unsigned long long)(budgets[bi] >> 20), dyn_rates[bi], stat_rates[bi]);

        q4_ple_row_lru_destroy(dyn);
        q4_ple_row_lru_destroy(sta);
    }
    free(session_stream);

    printf("[PASS] test3_ple_lru_latency_and_replay: guarded_probe=%.1f ns, full_lookup_dequant=%.1f ns, "
           "16head_ple=%.1f ns/tok | SYNTHETIC session replay (dyn vs static): "
           "8M=%.1f%%/%.1f%%, 16M=%.1f%%/%.1f%%, 32M=%.1f%%/%.1f%%, 64M=%.1f%%/%.1f%%\n",
           guarded_probe_ns, full_lookup_ns, ple16_ns,
           dyn_rates[0], stat_rates[0], dyn_rates[1], stat_rates[1],
           dyn_rates[2], stat_rates[2], dyn_rates[3], stat_rates[3]);
    return true;
}

/* =========================================================================
 * Test 4: Component 1 Elastic Shrink/Regrow & 8-Thread TSan Stress
 * ========================================================================= */

typedef struct ple_tsan_ctx {
    q4_ple_row_lru_t       *lru;
    q4_engram_q4e2_header_t hdr;
    _Atomic bool            stop;
    _Atomic uint64_t        ops_total;
    _Atomic uint64_t        hits_verified;
    _Atomic uint64_t        corrupt_count;
} ple_tsan_ctx_t;

static void *ple_tsan_reader_fn(void *arg) {
    ple_tsan_ctx_t *ctx = (ple_tsan_ctx_t *)arg;
    uint64_t rng = (uint64_t)(uintptr_t)pthread_self() ^ 0x9E3779B97F4A7C15ULL;
    float got_f32[Q4_ENGRAM_P4K_ROW_DIM];
    float ref_f32[Q4_ENGRAM_P4K_ROW_DIM];
    float ple_f32[Q4_PLE_TOTAL_DIM];
    uint8_t raw[Q4_ENGRAM_P4K_Q4_ROW_BYTES];
    uint16_t sc = 0u;

    while (!atomic_load_explicit(&ctx->stop, memory_order_acquire)) {
        uint64_t rid = xorshift64(&rng) % 512ULL;
        uint32_t op  = (uint32_t)(xorshift64(&rng) % 10u);
        if (op < 2u) {
            q4_hotpin_status_t st = q4_ple_row_lru_lookup_fp32(ctx->lru, rid, got_f32);
            if (st == Q4_HOTPIN_HIT) {
                synth_q4e2_row_pattern(rid, Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
                (void)q4_hotpin_dequant_row(ctx->hdr.qtype, raw, sc, ctx->hdr.lut16, ref_f32);
                if (memcmp(got_f32, ref_f32, sizeof(ref_f32)) != 0) {
                    atomic_fetch_add(&ctx->corrupt_count, 1ULL);
                } else {
                    atomic_fetch_add(&ctx->hits_verified, 1ULL);
                }
            }
        } else if (op < 4u) {
            /* Guarded probe + dequant_slot_guarded under concurrent lookup/insert/evict/shrink */
            q4_ple_row_lru_read_guard_t g;
            if (q4_ple_row_lru_read_begin(ctx->lru, &g)) {
                size_t slot_idx = 0u;
                if (q4_ple_row_lru_probe_guarded(&g, rid, &slot_idx) == Q4_HOTPIN_HIT) {
                    if (q4_ple_row_lru_dequant_slot_guarded(&g, slot_idx, rid, got_f32) == Q4_HOTPIN_HIT) {
                        synth_q4e2_row_pattern(rid, Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
                        (void)q4_hotpin_dequant_row(ctx->hdr.qtype, raw, sc, ctx->hdr.lut16, ref_f32);
                        if (memcmp(got_f32, ref_f32, sizeof(ref_f32)) != 0) {
                            atomic_fetch_add(&ctx->corrupt_count, 1ULL);
                        } else {
                            atomic_fetch_add(&ctx->hits_verified, 1ULL);
                        }
                    }
                }
                q4_ple_row_lru_read_end(&g);
            }
        } else if (op == 4u) {
            /* Combined guarded lookup_fp32_guarded under concurrent lookup/insert/evict/shrink */
            q4_ple_row_lru_read_guard_t g;
            if (q4_ple_row_lru_read_begin(ctx->lru, &g)) {
                if (q4_ple_row_lru_lookup_fp32_guarded(&g, rid, got_f32) == Q4_HOTPIN_HIT) {
                    synth_q4e2_row_pattern(rid, Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
                    (void)q4_hotpin_dequant_row(ctx->hdr.qtype, raw, sc, ctx->hdr.lut16, ref_f32);
                    if (memcmp(got_f32, ref_f32, sizeof(ref_f32)) != 0) {
                        atomic_fetch_add(&ctx->corrupt_count, 1ULL);
                    } else {
                        atomic_fetch_add(&ctx->hits_verified, 1ULL);
                    }
                }
                q4_ple_row_lru_read_end(&g);
            }
        } else if (op < 7u) {
            bool was_hit = false;
            int rc = q4_ple_row_lru_lookup_or_fetch_fp32(ctx->lru, rid, got_f32, &was_hit);
            if (rc == Q4_HOTPIN_OK) {
                synth_q4e2_row_pattern(rid, Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
                (void)q4_hotpin_dequant_row(ctx->hdr.qtype, raw, sc, ctx->hdr.lut16, ref_f32);
                if (memcmp(got_f32, ref_f32, sizeof(ref_f32)) != 0) {
                    atomic_fetch_add(&ctx->corrupt_count, 1ULL);
                } else {
                    atomic_fetch_add(&ctx->hits_verified, 1ULL);
                }
            }
        } else if (op == 7u) {
            synth_q4e2_row_pattern(rid, Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
            (void)q4_ple_row_lru_insert_raw(ctx->lru, rid, raw, sc);
        } else if (op == 8u) {
            uint16_t mask16 = 0u;
            uint64_t rids16[Q4_PLE_TOTAL_HEADS];
            int32_t t = (int32_t)(rid & 63u);
            uint32_t nh = q4_ple_row_lru_lookup_token_ple_fp32(
                ctx->lru, t, t + 1, t + 2, ple_f32, &mask16, rids16);
            for (uint32_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
                if ((mask16 & (uint16_t)(1u << h)) != 0u) {
                    synth_q4e2_row_pattern(rids16[h], Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
                    (void)q4_hotpin_dequant_row(ctx->hdr.qtype, raw, sc, ctx->hdr.lut16, ref_f32);
                    if (memcmp(ple_f32 + (size_t)h * Q4_ENGRAM_P4K_ROW_DIM, ref_f32, sizeof(ref_f32)) != 0) {
                        atomic_fetch_add(&ctx->corrupt_count, 1ULL);
                    }
                }
            }
            if (nh > 0u) atomic_fetch_add(&ctx->hits_verified, (uint64_t)nh);
        } else {
            q4_ple_row_lru_stats_t st;
            q4_ple_row_lru_get_stats(ctx->lru, &st);
            if (st.used_rows > st.capacity_rows || (st.is_shrunk && st.used_rows != 0u)) {
                atomic_fetch_add(&ctx->corrupt_count, 1ULL);
            }
        }
        atomic_fetch_add_explicit(&ctx->ops_total, 1ULL, memory_order_relaxed);
    }
    return NULL;
}

static bool test4_ple_lru_shrink_and_tsan(void) {
    char path[128];
    snprintf(path, sizeof(path), "/tmp/test_ple_tsan_%d.q4e2", (int)getpid());
    q4_engram_q4e2_header_t hdr;
    CHECK(write_synthetic_q4e2_file(path, Q4_QT_ENGRAM_P4K_Q4_LLOYD, 512ULL, true, &hdr),
          "write synthetic q4e2 failed");

    q4_ple_row_lru_cfg_t cfg;
    q4_ple_row_lru_cfg_default(&cfg);
    cfg.budget_bytes = 16ULL * 1024ULL * 1024ULL;
    int err = 0;
    q4_ple_row_lru_t *lru = q4_ple_row_lru_open_q4e2(path, &cfg, &err);
    CHECK(lru != NULL && err == Q4_HOTPIN_OK, "open 16M failed: %d", err);

    /* Warm-seed and test MADV_DONTNEED shrink + zero-mmap regrow */
    uint64_t rids[128];
    for (uint32_t i = 0u; i < 128u; i++) rids[i] = i;
    CHECK(q4_ple_row_lru_warm_seed_rows(lru, rids, 128u) == 128, "seed failed");

    uint64_t rec_madv = q4_ple_row_lru_shrink_ex(lru, true);
    q4_ple_row_lru_stats_t st;
    q4_ple_row_lru_get_stats(lru, &st);
    CHECK(rec_madv > 0ULL && st.is_shrunk && st.live_total_bytes == 0ULL && st.used_rows == 0u,
          "MADV_DONTNEED shrink failed: rec=%llu live=%llu",
          (unsigned long long)rec_madv, (unsigned long long)st.live_total_bytes);
    const uint64_t lock_16m_ns = st.last_shrink_lock_ns;
    const uint64_t wall_16m_madv_ns = st.last_shrink_ns;

    float dummy[Q4_ENGRAM_P4K_ROW_DIM];
    CHECK(q4_ple_row_lru_lookup_fp32(lru, 0ULL, dummy) == Q4_HOTPIN_MISS, "shrunk lookup must miss");

    /* Regrow at same 16 MiB (reuses parked VMA) then full munmap shrink_to_zero */
    CHECK(q4_ple_row_lru_regrow(lru, 16ULL * 1024ULL * 1024ULL) == Q4_HOTPIN_OK, "regrow 16M failed");
    uint64_t rec_unmap = q4_ple_row_lru_shrink_to_zero(lru);
    q4_ple_row_lru_get_stats(lru, &st);
    CHECK(rec_unmap > 0ULL && st.is_shrunk && st.live_total_bytes == 0ULL, "shrink_to_zero failed");
    const uint64_t wall_16m_unmap_ns = st.last_shrink_ns;

    /* Regrow to 2 MiB and verify < 0.5 ms shrink + start 8-thread TSan stress */
    CHECK(q4_ple_row_lru_regrow(lru, 2ULL * 1024ULL * 1024ULL) == Q4_HOTPIN_OK, "regrow 2M failed");
    CHECK(q4_ple_row_lru_warm_seed_rows(lru, rids, 128u) == 128, "reseed failed");

    ple_tsan_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.lru = lru;
    ctx.hdr = hdr;
    atomic_init(&ctx.stop, false);
    atomic_init(&ctx.ops_total, 0ULL);
    atomic_init(&ctx.hits_verified, 0ULL);
    atomic_init(&ctx.corrupt_count, 0ULL);

    pthread_t readers[8];
    for (int t = 0; t < 8; t++) {
        CHECK(pthread_create(&readers[t], NULL, ple_tsan_reader_fn, &ctx) == 0, "pthread_create failed");
    }

    /* Concurrent writer thread hammering shrink_ex / shrink_to_zero / regrow */
    for (int cycle = 0; cycle < 20; cycle++) {
        usleep(2000);
        if ((cycle & 1) == 0) {
            (void)q4_ple_row_lru_shrink_ex(lru, true);
        } else {
            (void)q4_ple_row_lru_shrink_to_zero(lru);
        }
        usleep(1000);
        uint64_t next_b = ((cycle % 3) == 0) ? (1ULL << 20) : (2ULL << 20);
        CHECK(q4_ple_row_lru_regrow(lru, next_b) == Q4_HOTPIN_OK, "concurrent regrow failed");
    }

    atomic_store_explicit(&ctx.stop, true, memory_order_release);
    for (int t = 0; t < 8; t++) (void)pthread_join(readers[t], NULL);

    uint64_t ops = atomic_load(&ctx.ops_total);
    uint64_t hits = atomic_load(&ctx.hits_verified);
    uint64_t corrupt = atomic_load(&ctx.corrupt_count);
    CHECK(corrupt == 0ULL && ops > 1000ULL && hits > 0ULL,
          "PLE 8-thread TSan stress failed: ops=%llu hits=%llu corrupt=%llu",
          (unsigned long long)ops, (unsigned long long)hits, (unsigned long long)corrupt);

    /* High-contention 3-set (24-row) guarded-read vs rapid insert/evict TOCTOU stress
     * directly reproducing the verifier-v8 #2362 P0 scenario (0 races, 0 corruptions). */
    {
        q4_ple_row_lru_cfg_t ccfg;
        q4_ple_row_lru_cfg_default(&ccfg);
        ccfg.use_mmap     = false;
        ccfg.budget_bytes = 2200ULL; /* n_sets == 3, capacity_rows == 24 */
        q4_ple_row_lru_t *clru = q4_ple_row_lru_create_empty(&hdr, &ccfg, &err);
        CHECK(clru != NULL && err == Q4_HOTPIN_OK, "create 3-set contention LRU failed");
        q4_ple_row_lru_stats_t cst;
        q4_ple_row_lru_get_stats(clru, &cst);
        CHECK(cst.n_sets == 3u && cst.capacity_rows == 24u,
              "expected 3 sets / 24 rows, got %u / %u", cst.n_sets, cst.capacity_rows);

        ple_tsan_ctx_t cctx;
        memset(&cctx, 0, sizeof(cctx));
        cctx.lru = clru;
        cctx.hdr = hdr;
        atomic_init(&cctx.stop, false);
        atomic_init(&cctx.ops_total, 0ULL);
        atomic_init(&cctx.hits_verified, 0ULL);
        atomic_init(&cctx.corrupt_count, 0ULL);

        pthread_t creaders[4];
        for (int t = 0; t < 4; t++) {
            CHECK(pthread_create(&creaders[t], NULL, ple_tsan_reader_fn, &cctx) == 0,
                  "contention pthread_create failed");
        }
        uint8_t raw[Q4_ENGRAM_P4K_Q4_ROW_BYTES];
        uint16_t sc = 0u;
        for (uint32_t it = 0u; it < 20000u; it++) {
            uint64_t rid = (uint64_t)(it & 63u);
            synth_q4e2_row_pattern(rid, Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
            (void)q4_ple_row_lru_insert_raw(clru, rid, raw, sc);
        }
        atomic_store_explicit(&cctx.stop, true, memory_order_release);
        for (int t = 0; t < 4; t++) (void)pthread_join(creaders[t], NULL);
        CHECK(atomic_load(&cctx.corrupt_count) == 0ULL && atomic_load(&cctx.hits_verified) > 0ULL,
              "3-set contention guarded stress failed: hits=%llu corrupt=%llu",
              (unsigned long long)atomic_load(&cctx.hits_verified),
              (unsigned long long)atomic_load(&cctx.corrupt_count));
        q4_ple_row_lru_destroy(clru);
    }

    /* Also test calloc mode (use_mmap=false) shrink-to-0B + regrow */
    q4_ple_row_lru_destroy(lru);
    cfg.use_mmap = false;
    cfg.budget_bytes = 512ULL * 1024ULL;
    lru = q4_ple_row_lru_open_q4e2(path, &cfg, &err);
    CHECK(lru != NULL && err == Q4_HOTPIN_OK, "open calloc mode failed");
    CHECK(q4_ple_row_lru_shrink_to_zero(lru) > 0ULL, "calloc shrink failed");
    CHECK(q4_ple_row_lru_regrow(lru, 512ULL * 1024ULL) == Q4_HOTPIN_OK, "calloc regrow failed");
    q4_ple_row_lru_destroy(lru);
    unlink(path);

    printf("[PASS] test4_ple_lru_shrink_and_tsan: 16M shrink lock=%.3f ms madv=%.3f ms munmap=%.3f ms | "
           "8-reader+1-writer TSan stress ops=%llu hits=%llu corrupt=0\n",
           (double)lock_16m_ns / 1e6, (double)wall_16m_madv_ns / 1e6,
           (double)wall_16m_unmap_ns / 1e6, (unsigned long long)ops, (unsigned long long)hits);
    return true;
}

/* =========================================================================
 * Test 5: Component 2 (`q4_embed_hotpin_t`) 0-ULP (BF16/F16/INT8 + .q4rm),
 *         < 1 MiB LUT, Arabic Priority, Partial & Full Shrink, 8-Thread TSan
 * ========================================================================= */

typedef struct emb_tsan_ctx {
    q4_embed_hotpin_t *eh;
    uint32_t           qtype;
    uint32_t           embd_dim;
    uint32_t           vocab_size;
    _Atomic bool       stop;
    _Atomic uint64_t   ops_total;
    _Atomic uint64_t   hits_verified;
    _Atomic uint64_t   corrupt_count;
} emb_tsan_ctx_t;

static void *emb_tsan_reader_fn(void *arg) {
    emb_tsan_ctx_t *ctx = (emb_tsan_ctx_t *)arg;
    uint64_t rng = (uint64_t)(uintptr_t)pthread_self() ^ 0xA24BAED4963EE407ULL;
    float *got_f32 = (float *)malloc((size_t)ctx->embd_dim * sizeof(float));
    float *ref_f32 = (float *)malloc((size_t)ctx->embd_dim * sizeof(float));
    uint16_t *got_bf16 = (uint16_t *)malloc((size_t)ctx->embd_dim * sizeof(uint16_t));
    uint8_t *raw_ref = (uint8_t *)malloc((size_t)ctx->embd_dim * 2u);
    if (!got_f32 || !ref_f32 || !got_bf16 || !raw_ref) {
        free(got_f32); free(ref_f32); free(got_bf16); free(raw_ref);
        atomic_fetch_add(&ctx->corrupt_count, 1ULL);
        return NULL;
    }

    while (!atomic_load_explicit(&ctx->stop, memory_order_acquire)) {
        uint32_t tok = (uint32_t)(xorshift64(&rng) % ctx->vocab_size);
        uint32_t op  = (uint32_t)(xorshift64(&rng) & 3u);
        if (op == 0u) {
            q4_hotpin_status_t st = q4_embed_hotpin_lookup_fp32(ctx->eh, tok, got_f32, ctx->embd_dim);
            if (st == Q4_HOTPIN_HIT) {
                float sc = 1.0f;
                synth_embed_row_pattern(tok, ctx->qtype, ctx->embd_dim, raw_ref, &sc);
                ref_dequant_embed_row(ctx->qtype, ctx->embd_dim, raw_ref, sc, ref_f32);
                if (memcmp(got_f32, ref_f32, (size_t)ctx->embd_dim * sizeof(float)) != 0) {
                    atomic_fetch_add(&ctx->corrupt_count, 1ULL);
                } else {
                    atomic_fetch_add(&ctx->hits_verified, 1ULL);
                }
            }
        } else if (op == 1u) {
            q4_hotpin_status_t st = q4_embed_hotpin_lookup_bf16(ctx->eh, tok, got_bf16, ctx->embd_dim);
            if (st == Q4_HOTPIN_HIT && ctx->qtype == Q4_QT_BF16) {
                float sc = 1.0f;
                synth_embed_row_pattern(tok, ctx->qtype, ctx->embd_dim, raw_ref, &sc);
                if (memcmp(got_bf16, raw_ref, (size_t)ctx->embd_dim * 2u) != 0) {
                    atomic_fetch_add(&ctx->corrupt_count, 1ULL);
                } else {
                    atomic_fetch_add(&ctx->hits_verified, 1ULL);
                }
            }
        } else if (op == 2u) {
            q4_embed_read_guard_t g;
            if (q4_embed_hotpin_read_begin(ctx->eh, &g)) {
                q4_hotpin_status_t st = q4_embed_hotpin_lookup_fp32_guarded(&g, tok, got_f32, ctx->embd_dim);
                q4_embed_hotpin_read_end(&g);
                if (st == Q4_HOTPIN_HIT) {
                    float sc = 1.0f;
                    synth_embed_row_pattern(tok, ctx->qtype, ctx->embd_dim, raw_ref, &sc);
                    ref_dequant_embed_row(ctx->qtype, ctx->embd_dim, raw_ref, sc, ref_f32);
                    if (memcmp(got_f32, ref_f32, (size_t)ctx->embd_dim * sizeof(float)) != 0) {
                        atomic_fetch_add(&ctx->corrupt_count, 1ULL);
                    } else {
                        atomic_fetch_add(&ctx->hits_verified, 1ULL);
                    }
                }
            }
        } else {
            q4_embed_hotpin_stats_t st;
            q4_embed_hotpin_get_stats(ctx->eh, &st);
            if (st.active_slots > st.capacity_slots ||
                (st.is_shrunk && st.live_total_bytes != 0ULL)) {
                atomic_fetch_add(&ctx->corrupt_count, 1ULL);
            }
        }
        atomic_fetch_add_explicit(&ctx->ops_total, 1ULL, memory_order_relaxed);
    }

    free(got_f32);
    free(ref_f32);
    free(got_bf16);
    free(raw_ref);
    return NULL;
}

static bool test5_embed_hotpin_0ulp_shrink_tsan(void) {
    /* 5a. Verify < 1 MiB LUT for 248,320 vocab + exact capacity at 4/8/16 MiB */
    const size_t lut_248k = (size_t)Q4_VOCAB_SIZE * sizeof(uint32_t);
    CHECK(lut_248k == 993280u && lut_248k < (1024u * 1024u), "LUT exceeded 1 MiB: %zu", lut_248k);
    size_t tot4 = 0u, tot8 = 0u, tot16 = 0u, tot16_i8 = 0u;
    uint32_t cap4  = q4_embed_hotpin_estimate_capacity(Q4_VOCAB_SIZE, 2048u, Q4_QT_BF16, Q4_EMBED_HOTPIN_BUDGET_4MB, &tot4);
    uint32_t cap8  = q4_embed_hotpin_estimate_capacity(Q4_VOCAB_SIZE, 2048u, Q4_QT_BF16, Q4_EMBED_HOTPIN_BUDGET_8MB, &tot8);
    uint32_t cap16 = q4_embed_hotpin_estimate_capacity(Q4_VOCAB_SIZE, 2048u, Q4_QT_BF16, Q4_EMBED_HOTPIN_BUDGET_16MB, &tot16);
    uint32_t cap16_i8 = q4_embed_hotpin_estimate_capacity(Q4_VOCAB_SIZE, 2048u, Q4_QT_Q8_0, Q4_EMBED_HOTPIN_BUDGET_16MB, &tot16_i8);
    CHECK(cap4 > 700u && tot4 <= Q4_EMBED_HOTPIN_BUDGET_4MB, "4 MiB BF16 cap=%u tot=%zu", cap4, tot4);
    CHECK(cap8 > 1700u && tot8 <= Q4_EMBED_HOTPIN_BUDGET_8MB, "8 MiB BF16 cap=%u tot=%zu", cap8, tot8);
    CHECK(cap16 > 3800u && tot16 <= Q4_EMBED_HOTPIN_BUDGET_16MB, "16 MiB BF16 cap=%u tot=%zu", cap16, tot16);
    CHECK(cap16_i8 > 7600u && tot16_i8 <= Q4_EMBED_HOTPIN_BUDGET_16MB, "16 MiB I8 cap=%u tot=%zu", cap16_i8, tot16_i8);

    /* 5b. Test all 3 qtypes (BF16, F16, 2-plane INT8_ROW) on synthetic backing files */
    const uint32_t qtypes[3] = { Q4_QT_BF16, Q4_QT_F16, Q4_QT_Q8_0 };
    const uint32_t V = 4096u;
    const uint32_t D = 256u;

    uint32_t ar_ids[256];
    for (uint32_t i = 0u; i < 256u; i++) ar_ids[i] = 3000u + i;
    uint32_t fr_perm[256];
    for (uint32_t i = 0u; i < 256u; i++) fr_perm[i] = 1000u + i;
    uint64_t freqs[4096];
    for (uint32_t v = 0u; v < V; v++) freqs[v] = (uint64_t)(V - v);

    q4_hotpin_priority_t prio;
    memset(&prio, 0, sizeof(prio));
    prio.arabic_token_ids  = ar_ids;
    prio.n_arabic_tokens   = 256u;
    prio.frspec_vocab_perm = fr_perm;
    prio.frspec_perm_len   = 256u;
    prio.token_frequencies = freqs;

    for (int qi = 0; qi < 3; qi++) {
        char path[128];
        snprintf(path, sizeof(path), "/tmp/test_emb_%d_%u.bin", (int)getpid(), qtypes[qi]);
        const uint32_t rb = q4_embed_hotpin_row_bytes(qtypes[qi], D);
        int fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0600);
        CHECK(fd >= 0, "open emb synth failed");
        uint8_t *row_buf = (uint8_t *)malloc(rb);
        float *scales = (float *)malloc((size_t)V * sizeof(float));
        CHECK(row_buf && scales, "oom");
        for (uint32_t v = 0u; v < V; v++) {
            synth_embed_row_pattern(v, qtypes[qi], D, row_buf, &scales[v]);
            CHECK(pwrite_all(fd, row_buf, rb, (uint64_t)v * (uint64_t)rb) == 0, "pwrite failed");
        }
        close(fd);

        q4_embed_hotpin_cfg_t cfg;
        q4_embed_hotpin_cfg_default(&cfg);
        cfg.vocab_size                 = V;
        cfg.embd_dim                   = D;
        cfg.qtype                      = qtypes[qi];
        cfg.budget_bytes               = 512ULL * 1024ULL;
        cfg.retain_priority_for_regrow = true;

        int err = 0;
        q4_embed_hotpin_t *eh = q4_embed_hotpin_open_file(
            path, 0ULL, (qtypes[qi] == Q4_QT_Q8_0) ? scales : NULL, &cfg, &prio, &err);
        CHECK(eh != NULL && err == Q4_HOTPIN_OK, "embed open qt=%u failed: err=%d", qtypes[qi], err);

        q4_embed_hotpin_stats_t st;
        q4_embed_hotpin_get_stats(eh, &st);
        CHECK(st.arabic_pinned_count == 256u && st.active_slots >= 512u && st.live_total_bytes <= cfg.budget_bytes,
              "embed stats mismatch qt=%u: ar=%u act=%u live=%llu",
              qtypes[qi], st.arabic_pinned_count, st.active_slots, (unsigned long long)st.live_total_bytes);

        /* Verify 0-ULP parity on Arabic + FR-Spec + freq-pinned tokens */
        float got_f32[256], ref_f32[256];
        uint16_t got_bf16[256];
        uint8_t got_raw[512];
        for (uint32_t i = 0u; i < 256u; i += 13u) {
            uint32_t tok = ar_ids[i];
            float sc_ref = 1.0f, sc_got = 0.0f;
            synth_embed_row_pattern(tok, qtypes[qi], D, row_buf, &sc_ref);
            ref_dequant_embed_row(qtypes[qi], D, row_buf, sc_ref, ref_f32);
            CHECK(q4_embed_hotpin_lookup_fp32(eh, tok, got_f32, D) == Q4_HOTPIN_HIT, "embed hit expected");
            CHECK(memcmp(got_f32, ref_f32, sizeof(ref_f32)) == 0, "embed 0-ULP fp32 mismatch");
            CHECK(q4_embed_hotpin_lookup_raw(eh, tok, got_raw, sizeof(got_raw), &sc_got) == Q4_HOTPIN_HIT,
                  "embed raw hit expected");
            CHECK(memcmp(got_raw, row_buf, rb) == 0 && float_bits(sc_got) == float_bits(sc_ref),
                  "embed raw/scale mismatch");
            CHECK(q4_embed_hotpin_lookup_bf16(eh, tok, got_bf16, D) == Q4_HOTPIN_HIT, "embed bf16 hit expected");
            if (qtypes[qi] == Q4_QT_BF16) {
                CHECK(memcmp(got_bf16, row_buf, rb) == 0, "embed exact BF16 mismatch");
            }
        }

        /* Partial shrink -> verify live_total_bytes <= target_budget_bytes AND Arabic slots survive */
        const uint64_t partial_target = 160ULL * 1024ULL;
        uint64_t rec_part = q4_embed_hotpin_shrink(eh, partial_target);
        q4_embed_hotpin_get_stats(eh, &st);
        CHECK(rec_part > 0ULL && st.live_total_bytes <= partial_target && st.active_slots > 0u,
              "partial shrink violated budget: live=%llu target=%llu",
              (unsigned long long)st.live_total_bytes, (unsigned long long)partial_target);
        CHECK(st.active_slots == st.capacity_slots, "partial shrink must lower capacity_slots");
        CHECK(q4_embed_hotpin_contains(eh, ar_ids[0]), "highest-priority Arabic token evicted prematurely");

        /* Full shrink-to-0B -> exact 0 B -> 1-arg regrow using retained priority */
        uint64_t rec_zero = q4_embed_hotpin_shrink_to_zero(eh);
        q4_embed_hotpin_get_stats(eh, &st);
        CHECK(rec_zero > 0ULL && st.is_shrunk && st.live_total_bytes == 0ULL &&
              st.live_lut_bytes == 0ULL && st.active_slots == 0u,
              "embed shrink_to_zero failed");
        CHECK(q4_embed_hotpin_lookup_fp32(eh, ar_ids[0], got_f32, D) == Q4_HOTPIN_MISS,
              "shrunk embed must miss");
        CHECK(q4_embed_hotpin_regrow(eh, cfg.budget_bytes) == Q4_HOTPIN_OK, "1-arg regrow failed");
        q4_embed_hotpin_get_stats(eh, &st);
        CHECK(!st.is_shrunk && st.arabic_pinned_count == 256u && q4_embed_hotpin_contains(eh, ar_ids[255]),
              "1-arg regrow did not restore Arabic priority band");

        q4_embed_hotpin_destroy(eh);
        free(row_buf);
        free(scales);
        unlink(path);
    }

    /* 5c. Regression test: mixed-order insert_token + partial shrink exact arabic_pinned_count */
    {
        q4_embed_hotpin_cfg_t mcfg;
        q4_embed_hotpin_cfg_default(&mcfg);
        mcfg.vocab_size   = 1024u;
        mcfg.embd_dim     = 256u;
        mcfg.qtype        = Q4_QT_BF16;
        mcfg.budget_bytes = 256ULL * 1024ULL;
        int err = 0;
        q4_embed_hotpin_t *eh = q4_embed_hotpin_create_empty(&mcfg, &err);
        CHECK(eh != NULL && err == Q4_HOTPIN_OK, "create_empty failed");
        uint8_t row[512];
        memset(row, 0x3C, sizeof(row));
        /* Insert 20 EN tokens first, then 20 Arabic tokens */
        for (uint32_t t = 0u; t < 20u; t++) {
            CHECK(q4_embed_hotpin_insert_token(eh, t, row, 1.0f, false) == Q4_HOTPIN_OK, "ins EN failed");
        }
        for (uint32_t t = 20u; t < 40u; t++) {
            CHECK(q4_embed_hotpin_insert_token(eh, t, row, 1.0f, true) == Q4_HOTPIN_OK, "ins AR failed");
        }
        /* Shrink to budget allowing <= 20 slots -> ALL 20 Arabic tokens [20..39] evicted -> arabic_pinned_count MUST be 0! */
        (void)q4_embed_hotpin_shrink(eh, 16ULL * 1024ULL);
        q4_embed_hotpin_stats_t mst;
        q4_embed_hotpin_get_stats(eh, &mst);
        CHECK(mst.live_total_bytes <= 16ULL * 1024ULL && mst.active_slots <= 20u &&
              mst.arabic_pinned_count == 0u,
              "mixed-order partial shrink arabic_pinned_count drift: act=%u ar=%u live=%llu",
              mst.active_slots, mst.arabic_pinned_count, (unsigned long long)mst.live_total_bytes);
        /* Updating an existing non-Arabic token to Arabic updates count cleanly */
        CHECK(q4_embed_hotpin_insert_token(eh, 0u, row, 1.0f, true) == Q4_HOTPIN_OK, "update flag failed");
        q4_embed_hotpin_get_stats(eh, &mst);
        CHECK(mst.arabic_pinned_count == 1u, "arabic flag update mismatch: %u", mst.arabic_pinned_count);
        q4_embed_hotpin_destroy(eh);
    }

    /* 5e. Regression tests for Q4_TID_TOKEN_EMBD tensor_dir handling in q4_embed_hotpin_open_q4rm():
     *     (a) V7 2-plane INT8 (Q4_QT_HVX_Q8_G64, n_planes=2, FP16 scales + scale_exp_bias=+7)
     *     (b) 1-plane Q4_QT_F16 (exact 1.0f decode, NOT BF16 0.0078125f!)
     *     (c) Unsupported Q4_QT_F32 -> fail closed with Q4_HOTPIN_ERR_FORMAT
     *     (d) Corrupted scale (NaN FP16) -> fail closed with Q4_HOTPIN_ERR_FORMAT */
    {
        const uint32_t tv = 64u;
        const uint32_t td_dim = 64u;
        char v7_path[128];

        /* (a) V7 2-plane INT8 (Q4_QT_HVX_Q8_G64, n_planes=2, FP16 scales in plane_off[1], bias=+7) */
        snprintf(v7_path, sizeof(v7_path), "/tmp/test_q4rm_v7i8_%d.q4rm", (int)getpid());
        {
            q4_rm_header_t rm;
            memset(&rm, 0, sizeof(rm));
            rm.magic           = Q4_MAGIC_RM;
            rm.version         = Q4_FORMAT_VERSION;
            rm.header_bytes    = (uint32_t)sizeof(rm);
            rm.vocab_size      = tv;
            rm.hidden_size     = td_dim;
            rm.tensor_dir_off  = 4096ULL;
            rm.tensor_count    = 1ULL;
            rm.embd_data_off   = 8192ULL;
            const uint32_t p0_bytes = tv * td_dim;        /* 4096 B */
            const uint32_t p1_off   = 4096u;
            const uint32_t p1_bytes = tv * 2u;            /* 128 B FP16 scales */
            rm.embd_data_bytes  = (uint64_t)p1_off + (uint64_t)p1_bytes;
            rm.total_file_bytes = rm.embd_data_off + rm.embd_data_bytes;
            rm.header_crc32     = q4_hotpin_crc32(&rm, sizeof(rm));

            q4_tensor_desc_t desc;
            memset(&desc, 0, sizeof(desc));
            desc.file_offset    = rm.embd_data_off;
            desc.byte_size      = rm.embd_data_bytes;
            desc.dims[0]        = td_dim;
            desc.dims[1]        = tv;
            desc.plane_off[0]   = 0u;
            desc.plane_size[0]  = p0_bytes;
            desc.plane_off[1]   = p1_off;
            desc.plane_size[1]  = p1_bytes;
            desc.tensor_id      = Q4_TID_TOKEN_EMBD;
            desc.layer_id       = Q4_LAYER_GLOBAL;
            desc.qtype          = Q4_QT_HVX_Q8_G64;
            desc.n_dims         = 2u;
            desc.n_planes       = 2u;
            desc.scale_dtype    = Q4_SCALE_FP16;
            desc.scale_exp_bias = 7; /* stored scale = true_scale * 2^7 */

            int fd = open(v7_path, O_CREAT | O_TRUNC | O_RDWR, 0600);
            CHECK(fd >= 0, "create v7 i8 q4rm failed");
            CHECK(pwrite_all(fd, &rm, sizeof(rm), 0ULL) == 0, "write v7 rm hdr failed");
            CHECK(pwrite_all(fd, &desc, sizeof(desc), rm.tensor_dir_off) == 0, "write v7 td failed");

            uint8_t p0[4096];
            uint8_t p1[128];
            for (uint32_t v = 0u; v < tv; v++) {
                for (uint32_t d = 0u; d < td_dim; d++) {
                    p0[v * td_dim + d] = (uint8_t)(int8_t)((int)((v + d) % 100u) - 50);
                }
                /* FP16 0x3C00 = 1.0 -> with scale_exp_bias=+7, effective scale = 1.0 * 2^-7 = 1/128 */
                uint16_t sc_f16 = (v & 1u) ? 0x4000u /* 2.0 */ : 0x3C00u /* 1.0 */;
                wr_u16_le(p1 + v * 2u, sc_f16);
            }
            CHECK(pwrite_all(fd, p0, sizeof(p0), rm.embd_data_off) == 0, "write v7 p0 failed");
            CHECK(pwrite_all(fd, p1, sizeof(p1), rm.embd_data_off + p1_off) == 0, "write v7 p1 failed");
            close(fd);

            int v_err = 0;
            q4_embed_hotpin_t *veh = q4_embed_hotpin_open_q4rm(v7_path, 65536ULL, NULL, true, &v_err);
            CHECK(veh != NULL && v_err == Q4_HOTPIN_OK, "open V7 2-plane INT8 q4rm failed: err=%d", v_err);
            q4_embed_hotpin_stats_t vst;
            q4_embed_hotpin_get_stats(veh, &vst);
            CHECK(vst.qtype == Q4_QT_HVX_Q8_G64 && vst.row_bytes == td_dim && vst.active_slots == tv,
                  "V7 INT8 q4rm stats mismatch: qt=%u rb=%u act=%u",
                  vst.qtype, vst.row_bytes, vst.active_slots);

            float got[64];
            for (uint32_t v = 0u; v < tv; v += 7u) {
                CHECK(q4_embed_hotpin_lookup_fp32(veh, v, got, td_dim) == Q4_HOTPIN_HIT, "v7 lookup miss");
                float expected_sc = ((v & 1u) ? 2.0f : 1.0f) * ldexpf(1.0f, -7);
                for (uint32_t d = 0u; d < td_dim; d++) {
                    float exp_v = (float)(int8_t)((int)((v + d) % 100u) - 50) * expected_sc;
                    CHECK(float_bits(got[d]) == float_bits(exp_v),
                          "V7 INT8 0-ULP mismatch v=%u d=%u got=%g exp=%g", v, d, got[d], exp_v);
                }
            }
            /* Verify shrink_to_zero + regrow preserves backing_row_scales & 0-ULP values */
            CHECK(q4_embed_hotpin_shrink_to_zero(veh) > 0ULL, "v7 shrink failed");
            CHECK(q4_embed_hotpin_regrow(veh, 65536ULL) == Q4_HOTPIN_OK, "v7 regrow failed");
            CHECK(q4_embed_hotpin_lookup_fp32(veh, 1u, got, td_dim) == Q4_HOTPIN_HIT, "v7 regrow miss");
            float exp1 = (float)(int8_t)((int)(1u % 100u) - 50) * (2.0f * ldexpf(1.0f, -7));
            CHECK(float_bits(got[0]) == float_bits(exp1), "v7 regrow 0-ULP mismatch");
            q4_embed_hotpin_destroy(veh);

            /* (d) Corrupt one FP16 scale to NaN (0x7E00) -> MUST fail closed with ERR_FORMAT */
            fd = open(v7_path, O_RDWR);
            CHECK(fd >= 0, "reopen v7 failed");
            uint8_t nan_b[2] = { 0x00u, 0x7Eu };
            CHECK(pwrite_all(fd, nan_b, 2u, rm.embd_data_off + p1_off) == 0, "corrupt scale failed");
            close(fd);
            veh = q4_embed_hotpin_open_q4rm(v7_path, 65536ULL, NULL, false, &v_err);
            CHECK(veh == NULL && v_err == Q4_HOTPIN_ERR_FORMAT,
                  "NaN FP16 scale in V7 q4rm must fail closed, got err=%d", v_err);
        }
        unlink(v7_path);

        /* (b) 1-plane Q4_QT_F16 .q4rm (every elem 0x3C00 == 1.0f; MUST NOT mis-decode as BF16!) */
        snprintf(v7_path, sizeof(v7_path), "/tmp/test_q4rm_f16_%d.q4rm", (int)getpid());
        {
            q4_rm_header_t rm;
            memset(&rm, 0, sizeof(rm));
            rm.magic            = Q4_MAGIC_RM;
            rm.version          = Q4_FORMAT_VERSION;
            rm.header_bytes     = (uint32_t)sizeof(rm);
            rm.vocab_size       = tv;
            rm.hidden_size      = td_dim;
            rm.tensor_dir_off   = 4096ULL;
            rm.tensor_count     = 1ULL;
            rm.embd_data_off    = 8192ULL;
            rm.embd_data_bytes  = (uint64_t)tv * (uint64_t)td_dim * 2ULL;
            rm.total_file_bytes = rm.embd_data_off + rm.embd_data_bytes;
            rm.header_crc32     = q4_hotpin_crc32(&rm, sizeof(rm));

            q4_tensor_desc_t desc;
            memset(&desc, 0, sizeof(desc));
            desc.file_offset = rm.embd_data_off;
            desc.byte_size   = rm.embd_data_bytes;
            desc.dims[0]     = td_dim;
            desc.dims[1]     = tv;
            desc.tensor_id   = Q4_TID_TOKEN_EMBD;
            desc.layer_id    = Q4_LAYER_GLOBAL;
            desc.qtype       = Q4_QT_F16;
            desc.n_dims      = 2u;
            desc.n_planes    = 1u;

            int fd = open(v7_path, O_CREAT | O_TRUNC | O_RDWR, 0600);
            CHECK(fd >= 0, "create f16 q4rm failed");
            CHECK(pwrite_all(fd, &rm, sizeof(rm), 0ULL) == 0, "write f16 hdr failed");
            CHECK(pwrite_all(fd, &desc, sizeof(desc), rm.tensor_dir_off) == 0, "write f16 td failed");
            uint8_t f16_row[128];
            for (uint32_t d = 0u; d < td_dim; d++) wr_u16_le(f16_row + d * 2u, 0x3C00u); /* 1.0f */
            for (uint32_t v = 0u; v < tv; v++) {
                CHECK(pwrite_all(fd, f16_row, sizeof(f16_row),
                                 rm.embd_data_off + (uint64_t)v * sizeof(f16_row)) == 0, "write f16 row failed");
            }
            close(fd);

            int f_err = 0;
            q4_embed_hotpin_t *feh = q4_embed_hotpin_open_q4rm(v7_path, 65536ULL, NULL, false, &f_err);
            CHECK(feh != NULL && f_err == Q4_HOTPIN_OK, "open F16 q4rm failed: err=%d", f_err);
            q4_embed_hotpin_stats_t fst;
            q4_embed_hotpin_get_stats(feh, &fst);
            CHECK(fst.qtype == Q4_QT_F16, "expected Q4_QT_F16, got %u", fst.qtype);
            float got[64];
            CHECK(q4_embed_hotpin_lookup_fp32(feh, 0u, got, td_dim) == Q4_HOTPIN_HIT, "f16 lookup miss");
            CHECK(float_bits(got[0]) == float_bits(1.0f),
                  "F16 q4rm mis-decoded: got=%g expected=1.0", got[0]);
            q4_embed_hotpin_destroy(feh);

            /* (c) Unsupported Q4_QT_F32 .q4rm MUST fail closed with Q4_HOTPIN_ERR_FORMAT */
            desc.qtype = Q4_QT_F32;
            fd = open(v7_path, O_RDWR);
            CHECK(fd >= 0, "reopen f32 test failed");
            CHECK(pwrite_all(fd, &desc, sizeof(desc), rm.tensor_dir_off) == 0, "patch f32 td failed");
            close(fd);
            feh = q4_embed_hotpin_open_q4rm(v7_path, 65536ULL, NULL, false, &f_err);
            CHECK(feh == NULL && f_err == Q4_HOTPIN_ERR_FORMAT,
                  "unsupported Q4_QT_F32 q4rm must fail closed, got err=%d", f_err);
        }
        unlink(v7_path);
    }

    /* 5d. Synthetic .q4rm opener test + inline O(1) latency + 8-thread TSan stress */
    char q4rm_path[128];
    snprintf(q4rm_path, sizeof(q4rm_path), "/tmp/test_emb_%d.q4rm", (int)getpid());
    const uint32_t rm_V = 2048u;
    const uint32_t rm_D = 512u;
    const uint32_t rm_rb = rm_D * 2u;
    {
        q4_rm_header_t rm;
        memset(&rm, 0, sizeof(rm));
        rm.magic           = Q4_MAGIC_RM;
        rm.version         = Q4_FORMAT_VERSION;
        rm.header_bytes    = (uint32_t)sizeof(rm);
        rm.vocab_size      = rm_V;
        rm.hidden_size     = rm_D;
        rm.embd_data_off   = 4096ULL;
        rm.embd_data_bytes = (uint64_t)rm_V * (uint64_t)rm_rb + 4096ULL; /* Extra 4KB tail pad! */
        rm.total_file_bytes = rm.embd_data_off + rm.embd_data_bytes;
        rm.header_crc32    = 0u;
        rm.header_crc32    = q4_hotpin_crc32(&rm, sizeof(rm));

        int fd = open(q4rm_path, O_CREAT | O_TRUNC | O_RDWR, 0600);
        CHECK(fd >= 0, "create synthetic q4rm failed");
        CHECK(pwrite_all(fd, &rm, sizeof(rm), 0ULL) == 0, "write q4rm hdr failed");
        uint8_t *row_buf = (uint8_t *)malloc(rm_rb);
        CHECK(row_buf != NULL, "oom");
        for (uint32_t v = 0u; v < rm_V; v++) {
            synth_embed_row_pattern(v, Q4_QT_BF16, rm_D, row_buf, NULL);
            CHECK(pwrite_all(fd, row_buf, rm_rb, rm.embd_data_off + (uint64_t)v * (uint64_t)rm_rb) == 0,
                  "write q4rm row failed");
        }
        uint8_t pad[4096];
        memset(pad, 0, sizeof(pad));
        CHECK(pwrite_all(fd, pad, sizeof(pad), rm.embd_data_off + (uint64_t)rm_V * (uint64_t)rm_rb) == 0,
              "write q4rm pad failed");
        free(row_buf);
        close(fd);
    }

    int err = 0;
    q4_embed_hotpin_t *eh = q4_embed_hotpin_open_q4rm(q4rm_path, 1024ULL * 1024ULL, NULL, true, &err);
    CHECK(eh != NULL && err == Q4_HOTPIN_OK, "open_q4rm failed: err=%d", err);

    /* Measure inline O(1) token_to_slot lookup latency (anti-DCE volatile sink + dep) */
    q4_embed_read_guard_t g;
    CHECK(q4_embed_hotpin_read_begin(eh, &g), "embed read_begin failed");
    uint64_t sink = 0ULL;
    const uint32_t n_fast = 2000000u;
    uint64_t t0 = now_ns();
    for (uint32_t i = 0u; i < n_fast; i++) {
        uint32_t tok = (i + (uint32_t)(sink & 1ULL)) & (rm_V - 1u);
        sink += (uint64_t)q4_embed_hotpin_lookup_slot_fast(&g, tok);
    }
    uint64_t t1 = now_ns();
    q4_embed_hotpin_read_end(&g);
    double fast_ns = (double)(t1 - t0) / (double)n_fast;
    g_bench_u64 += sink;

    /* 8-thread TSan concurrent lookup + partial/full shrink & regrow stress */
    emb_tsan_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.eh         = eh;
    ctx.qtype      = Q4_QT_BF16;
    ctx.embd_dim   = rm_D;
    ctx.vocab_size = rm_V;
    atomic_init(&ctx.stop, false);
    atomic_init(&ctx.ops_total, 0ULL);
    atomic_init(&ctx.hits_verified, 0ULL);
    atomic_init(&ctx.corrupt_count, 0ULL);

    pthread_t readers[8];
    for (int t = 0; t < 8; t++) {
        CHECK(pthread_create(&readers[t], NULL, emb_tsan_reader_fn, &ctx) == 0, "pthread_create failed");
    }

    for (int cycle = 0; cycle < 18; cycle++) {
        usleep(2000);
        if ((cycle % 3) == 0) {
            (void)q4_embed_hotpin_shrink(eh, 256ULL * 1024ULL);
        } else if ((cycle % 3) == 1) {
            (void)q4_embed_hotpin_shrink_ex(eh, 0ULL, true);
        } else {
            (void)q4_embed_hotpin_shrink_to_zero(eh);
        }
        usleep(1000);
        CHECK(q4_embed_hotpin_regrow(eh, 1024ULL * 1024ULL) == Q4_HOTPIN_OK, "concurrent embed regrow failed");
    }

    atomic_store_explicit(&ctx.stop, true, memory_order_release);
    for (int t = 0; t < 8; t++) (void)pthread_join(readers[t], NULL);

    uint64_t ops = atomic_load(&ctx.ops_total);
    uint64_t hits = atomic_load(&ctx.hits_verified);
    uint64_t corrupt = atomic_load(&ctx.corrupt_count);
    CHECK(corrupt == 0ULL && ops > 1000ULL && hits > 0ULL,
          "embed 8-thread TSan stress failed: ops=%llu hits=%llu corrupt=%llu",
          (unsigned long long)ops, (unsigned long long)hits, (unsigned long long)corrupt);

    q4_embed_hotpin_destroy(eh);
    unlink(q4rm_path);

    printf("[PASS] test5_embed_hotpin_0ulp_shrink_tsan: LUT_248k=%zu B (<1MiB), "
           "cap4/8/16M_bf16=%u/%u/%u cap16M_i8=%u, fast_slot=%.2f ns, "
           "0-ULP BF16/F16/INT8+.q4rm, 8-reader+1-writer TSan ops=%llu hits=%llu corrupt=0\n",
           lut_248k, cap4, cap8, cap16, cap16_i8, fast_ns,
           (unsigned long long)ops, (unsigned long long)hits);
    return true;
}

/* =========================================================================
 * Test 6: 5,000-Iteration Malformed / Overflow / Bounds / CRC32 Fuzz Suite
 * ========================================================================= */

static bool test6_fuzz_5000_iters(void) {
    q4_engram_q4e2_header_t base_hdr;
    fill_valid_q4e2_header(&base_hdr, Q4_QT_ENGRAM_P4K_Q4_LLOYD, 128ULL, true);

    /* Create a small valid Q4E2 file with 1 corrupted page CRC32 to verify detection */
    char corrupt_q4e2[128];
    snprintf(corrupt_q4e2, sizeof(corrupt_q4e2), "/tmp/test_corrupt_%d.q4e2", (int)getpid());
    CHECK(write_synthetic_q4e2_file(corrupt_q4e2, Q4_QT_ENGRAM_P4K_Q4_LLOYD, 128ULL, true, &base_hdr),
          "write corrupt_q4e2 failed");
    {
        int fd = open(corrupt_q4e2, O_RDWR);
        CHECK(fd >= 0, "open corrupt_q4e2 failed");
        uint8_t byte0 = 0u;
        CHECK(pread_all(fd, &byte0, 1u, base_hdr.data_offset) == 0, "pread failed");
        byte0 ^= 0x55u;
        ssize_t pw = pwrite(fd, &byte0, 1u, (off_t)base_hdr.data_offset);
        CHECK(pw == 1, "pwrite flip failed");
        close(fd);
    }

    int err = 0;
    q4_ple_row_lru_cfg_t pcfg;
    q4_ple_row_lru_cfg_default(&pcfg);
    pcfg.budget_bytes = 256ULL * 1024ULL;
    q4_ple_row_lru_t *bad_lru = q4_ple_row_lru_open_q4e2(corrupt_q4e2, &pcfg, &err);
    CHECK(bad_lru != NULL && err == Q4_HOTPIN_OK, "header is valid so open succeeds");
    uint64_t r0 = 0ULL;
    CHECK(q4_ple_row_lru_warm_seed_rows(bad_lru, &r0, 1u) == Q4_HOTPIN_ERR_FORMAT,
          "corrupted page CRC32 must fail closed in warm_seed_rows");
    float f_tmp[Q4_ENGRAM_P4K_ROW_DIM];
    CHECK(q4_ple_row_lru_lookup_or_fetch_fp32(bad_lru, 0ULL, f_tmp, NULL) == Q4_HOTPIN_ERR_FORMAT,
          "corrupted page CRC32 must fail closed in lookup_or_fetch");
    q4_ple_row_lru_destroy(bad_lru);
    unlink(corrupt_q4e2);

    /* Null / bounds / state / NaN-scale negative checks */
    CHECK(q4_ple_row_lru_open_q4e2(NULL, NULL, &err) == NULL && err == Q4_HOTPIN_ERR_ARG, "NULL path");
    CHECK(q4_ple_row_lru_open_q4e2("/nonexistent/q4e2", NULL, &err) == NULL && err == Q4_HOTPIN_ERR_IO, "missing");
    CHECK(q4_ple_row_lru_lookup_fp32(NULL, 0ULL, f_tmp) == Q4_HOTPIN_ERR_ARG, "NULL lru");
    CHECK(q4_ple_row_lru_insert_raw(NULL, 0ULL, NULL, 0u) == Q4_HOTPIN_ERR_ARG, "NULL insert");
    CHECK(q4_ple_row_lru_regrow(NULL, 4096ULL) == Q4_HOTPIN_ERR_ARG, "NULL regrow");
    CHECK(q4_embed_hotpin_open_file(NULL, 0ULL, NULL, NULL, NULL, &err) == NULL && err == Q4_HOTPIN_ERR_ARG, "NULL emb");
    CHECK(q4_embed_hotpin_open_q4rm(NULL, 4096ULL, NULL, false, &err) == NULL && err == Q4_HOTPIN_ERR_ARG, "NULL q4rm");

    q4_ple_row_lru_t *mem_lru = q4_ple_row_lru_create_empty(&base_hdr, &pcfg, &err);
    CHECK(mem_lru != NULL, "mem_lru create failed");
    CHECK(q4_ple_row_lru_lookup_or_fetch_fp32(mem_lru, 0ULL, f_tmp, NULL) == Q4_HOTPIN_ERR_STATE,
          "file-less lookup_or_fetch must return ERR_STATE");
    CHECK(q4_ple_row_lru_warm_seed_rows(mem_lru, &r0, 1u) == Q4_HOTPIN_ERR_STATE,
          "file-less warm_seed must return ERR_STATE");
    uint8_t raw64[64] = {0};
    CHECK(q4_ple_row_lru_insert_raw(mem_lru, Q4_PLE_LRU_MAX_ROW_ID + 1ULL, raw64, 0u) == Q4_HOTPIN_ERR_ARG,
          "row_id >= 2^59 must fail");
    CHECK(q4_ple_row_lru_lookup_fp32(mem_lru, UINT64_MAX, f_tmp) == Q4_HOTPIN_MISS, "UINT64_MAX miss");
    CHECK(q4_ple_row_lru_regrow(mem_lru, 100ULL) == Q4_HOTPIN_ERR_OOM, "tiny regrow must fail cleanly");

    q4_embed_hotpin_cfg_t ecfg;
    q4_embed_hotpin_cfg_default(&ecfg);
    ecfg.vocab_size   = 64u;
    ecfg.embd_dim     = 32u;
    ecfg.qtype        = Q4_QT_Q8_0;
    ecfg.budget_bytes = 32768ULL;
    q4_embed_hotpin_t *mem_emb = q4_embed_hotpin_create_empty(&ecfg, &err);
    CHECK(mem_emb != NULL, "mem_emb create failed");
    CHECK(q4_embed_hotpin_insert_token(mem_emb, 0u, raw64, NAN, false) == Q4_HOTPIN_ERR_ARG, "NaN scale rejected");
    CHECK(q4_embed_hotpin_insert_token(mem_emb, 0u, raw64, INFINITY, false) == Q4_HOTPIN_ERR_ARG, "Inf scale rejected");
    CHECK(q4_embed_hotpin_regrow(mem_emb, 65536ULL) == Q4_HOTPIN_ERR_STATE, "file-less embed regrow -> ERR_STATE");
    CHECK(q4_embed_hotpin_lookup_fp32(mem_emb, 0u, f_tmp, 16u) == Q4_HOTPIN_ERR_ARG, "small out_floats rejected");
    CHECK(q4_embed_hotpin_lookup_fp32(mem_emb, UINT32_MAX, f_tmp, 32u) == Q4_HOTPIN_MISS, "OOB token miss");

    /* 5,000-iteration fuzz loop across Q4E2 headers, Q4RM headers, capacity overflow & API edge calls */
    uint64_t rng = 0xF00DBABE1337C0DEULL;
    uint32_t valid_hdr_rejects = 0u;
    char fuzz_rm[128];
    snprintf(fuzz_rm, sizeof(fuzz_rm), "/tmp/test_fuzz_rm_%d.q4rm", (int)getpid());

    for (uint32_t iter = 0u; iter < 5000u; iter++) {
        q4_engram_q4e2_header_t fh = base_hdr;
        uint32_t mode = iter % 10u;
        if (mode == 0u) {
            /* Random byte corruption */
            uint8_t *bp = (uint8_t *)&fh;
            bp[xorshift64(&rng) % sizeof(fh)] ^= (uint8_t)(1u + (xorshift64(&rng) % 255u));
        } else if (mode == 1u) {
            /* Overflow fields WITH recomputed valid CRC32 */
            fh.n_rows_active = UINT64_MAX - (xorshift64(&rng) % 100ULL);
            fh.header_crc32 = 0u;
            fh.header_crc32 = q4_hotpin_crc32(&fh, sizeof(fh));
        } else if (mode == 2u) {
            fh.n_pages = UINT64_MAX / 4096ULL + 1ULL;
            fh.header_crc32 = 0u;
            fh.header_crc32 = q4_hotpin_crc32(&fh, sizeof(fh));
        } else if (mode == 3u) {
            fh.lut16[iter & 15u] = (iter & 16u) ? NAN : INFINITY;
            fh.header_crc32 = 0u;
            fh.header_crc32 = q4_hotpin_crc32(&fh, sizeof(fh));
        } else if (mode == 4u) {
            fh.scale_audit_nan_inf = 1u;
            fh.header_crc32 = 0u;
            fh.header_crc32 = q4_hotpin_crc32(&fh, sizeof(fh));
        } else if (mode == 5u) {
            fh.qtype = (uint32_t)(xorshift64(&rng) % 120u);
            if (fh.qtype == Q4_QT_ENGRAM_P4K_Q4_LLOYD) fh.qtype = 99u;
            fh.header_crc32 = 0u;
            fh.header_crc32 = q4_hotpin_crc32(&fh, sizeof(fh));
        } else if (mode == 6u) {
            fh.data_offset = 4097ULL; /* Unaligned */
            fh.header_crc32 = 0u;
            fh.header_crc32 = q4_hotpin_crc32(&fh, sizeof(fh));
        } else if (mode == 7u) {
            /* Extreme budgets into estimate_capacity (must never overflow or crash) */
            uint64_t b = (iter & 1u) ? UINT64_MAX : (xorshift64(&rng) % 8192ULL);
            uint32_t ns = 0u;
            size_t tot = 0u;
            (void)q4_ple_row_lru_estimate_capacity(Q4_QT_ENGRAM_P4K_Q4_LLOYD, b, &ns, &tot);
            (void)q4_embed_hotpin_estimate_capacity(Q4_VOCAB_SIZE, 2048u, Q4_QT_BF16, b, &tot);
            continue;
        } else if (mode == 8u) {
            /* Random PLE hash edge tokens (negative, INT32_MIN, INT32_MAX, EOS) */
            uint64_t out16[Q4_PLE_TOTAL_HEADS];
            q4_hotpin_ple_hash(&base_hdr,
                               (int32_t)xorshift64(&rng),
                               (int32_t)xorshift64(&rng),
                               (int32_t)xorshift64(&rng),
                               out16);
            for (uint32_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
                CHECK(out16[h] < base_hdr.n_rows_active, "fuzzed PLE hash OOB");
            }
            continue;
        } else {
            /* Malformed .q4rm file rejection (every 100th iter write to disk) */
            if ((iter % 100u) == 9u) {
                q4_rm_header_t bad_rm;
                memset(&bad_rm, 0, sizeof(bad_rm));
                bad_rm.magic           = Q4_MAGIC_RM;
                bad_rm.version         = Q4_FORMAT_VERSION;
                bad_rm.header_bytes    = (uint32_t)sizeof(bad_rm);
                bad_rm.vocab_size      = (iter & 1u) ? 0u : Q4_HOTPIN_MAX_VOCAB + 1u;
                bad_rm.hidden_size     = 2048u;
                bad_rm.embd_data_off   = 4096ULL;
                bad_rm.embd_data_bytes = 4096ULL;
                bad_rm.header_crc32    = (iter & 2u) ? 0x12345678u : q4_hotpin_crc32(&bad_rm, sizeof(bad_rm));
                int fd = open(fuzz_rm, O_CREAT | O_TRUNC | O_RDWR, 0600);
                if (fd >= 0) {
                    (void)pwrite_all(fd, &bad_rm, sizeof(bad_rm), 0ULL);
                    close(fd);
                    q4_embed_hotpin_t *bad_eh = q4_embed_hotpin_open_q4rm(fuzz_rm, 65536ULL, NULL, false, &err);
                    CHECK(bad_eh == NULL && err == Q4_HOTPIN_ERR_FORMAT,
                          "malformed q4rm not rejected: err=%d", err);
                }
            }
            continue;
        }

        int vrc = q4_hotpin_validate_q4e2_header(&fh, fh.total_file_bytes);
        if (vrc != Q4_HOTPIN_OK) {
            valid_hdr_rejects++;
            q4_ple_row_lru_t *bad = q4_ple_row_lru_create_empty(&fh, &pcfg, &err);
            CHECK(bad == NULL && err == Q4_HOTPIN_ERR_FORMAT, "create_empty accepted bad hdr");
        }
    }

    unlink(fuzz_rm);
    q4_ple_row_lru_destroy(mem_lru);
    q4_embed_hotpin_destroy(mem_emb);
    CHECK(valid_hdr_rejects > 3000u, "too few fuzz header rejects: %u", valid_hdr_rejects);

    printf("[PASS] test6_fuzz_5000_iters: 5000 iters, %u malformed Q4E2 headers rejected, "
           "corrupt page CRC32 + malformed .q4rm + NaN scales + overflow bounds all fail closed\n",
           valid_hdr_rejects);
    return true;
}

/* =========================================================================
 * Test 7: Optional Live Real-Data 0-ULP Parity (Q4E2 & Q4RM)
 * ========================================================================= */

static bool test7_real_data_parity(const char *real_q4e2, const char *real_q4rm) {
    bool ran_any = false;

    if (real_q4e2 && real_q4e2[0]) {
        ran_any = true;
        int ref_fd = open(real_q4e2, O_RDONLY);
        CHECK(ref_fd >= 0, "open real_q4e2 failed: %s", real_q4e2);
        q4_engram_q4e2_header_t hdr;
        CHECK(pread_all(ref_fd, &hdr, sizeof(hdr), 0ULL) == 0, "read real q4e2 hdr failed");
        struct stat st_file;
        CHECK(fstat(ref_fd, &st_file) == 0, "fstat real q4e2 failed");
        CHECK(q4_hotpin_validate_q4e2_header(&hdr, (uint64_t)st_file.st_size) == Q4_HOTPIN_OK,
              "real q4e2 header validation failed");

        q4_ple_row_lru_cfg_t cfg;
        q4_ple_row_lru_cfg_for_ram_tier(&cfg, 8192u); /* 16 MiB 8 GB tier */
        int err = 0;
        q4_ple_row_lru_t *lru = q4_ple_row_lru_open_q4e2(real_q4e2, &cfg, &err);
        CHECK(lru != NULL && err == Q4_HOTPIN_OK, "open real q4e2 failed: err=%d", err);

        q4_ple_row_lru_stats_t st;
        q4_ple_row_lru_get_stats(lru, &st);
        uint32_t cap64 = q4_ple_row_lru_estimate_capacity(hdr.qtype, Q4_PLE_LRU_BUDGET_16GB_DEFAULT, NULL, NULL);

        /* Warm-seed 32 bilingual tokens across ASCII/EN, Arabic/Uthmani, and special range */
        int32_t bilingual_toks[32];
        for (uint32_t i = 0u; i < 32u; i++) {
            if ((i & 1u) == 0u) bilingual_toks[i] = (int32_t)(100u + i * 17u);
            else                bilingual_toks[i] = (int32_t)(128000u + i * 31u);
        }
        int64_t seeded = q4_ple_row_lru_warm_seed_tokens(lru, bilingual_toks, 32u);
        CHECK(seeded > 0, "real q4e2 warm_seed_tokens failed: %lld", (long long)seeded);

        /* Verify 0-ULP parity on all 16 PLE heads for 8 bilingual token contexts */
        uint32_t checked_rows = 0u;
        float ple_out[Q4_PLE_TOTAL_DIM];
        for (uint32_t i = 2u; i < 10u; i++) {
            uint16_t mask16 = 0u;
            uint64_t rids16[Q4_PLE_TOTAL_HEADS];
            uint32_t hits = q4_ple_row_lru_lookup_token_ple_fp32(
                lru, bilingual_toks[i - 2u], bilingual_toks[i - 1u], bilingual_toks[i],
                ple_out, &mask16, rids16);
            CHECK(hits == Q4_PLE_TOTAL_HEADS && mask16 == 0xFFFFu,
                  "real q4e2 16-head miss: hits=%u", hits);
            for (uint32_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
                float ref_f32[Q4_ENGRAM_P4K_ROW_DIM];
                CHECK(q4_hotpin_direct_read_q4e2_row(ref_fd, &hdr, rids16[h], true,
                                                     NULL, NULL, ref_f32) == Q4_HOTPIN_OK,
                      "real direct_read failed");
                CHECK(memcmp(ple_out + (size_t)h * Q4_ENGRAM_P4K_ROW_DIM, ref_f32, sizeof(ref_f32)) == 0,
                      "real q4e2 0-ULP mismatch at row %llu", (unsigned long long)rids16[h]);
                checked_rows++;
            }
        }

        /* Also verify lookup_or_fetch across extreme row indices [0, mid, n_rows_active-1] */
        const uint64_t span_rids[4] = {
            0ULL, 1ULL, hdr.n_rows_active / 2ULL, hdr.n_rows_active - 1ULL
        };
        for (int i = 0; i < 4; i++) {
            float f_got[Q4_ENGRAM_P4K_ROW_DIM], f_ref[Q4_ENGRAM_P4K_ROW_DIM];
            bool was_hit = false;
            CHECK(q4_ple_row_lru_lookup_or_fetch_fp32(lru, span_rids[i], f_got, &was_hit) == Q4_HOTPIN_OK,
                  "real lookup_or_fetch failed at row %llu", (unsigned long long)span_rids[i]);
            CHECK(q4_hotpin_direct_read_q4e2_row(ref_fd, &hdr, span_rids[i], true,
                                                 NULL, NULL, f_ref) == Q4_HOTPIN_OK,
                  "real direct_read span failed");
            CHECK(memcmp(f_got, f_ref, sizeof(f_ref)) == 0, "real span 0-ULP mismatch");
            checked_rows++;
        }

        /* Elastic shrink & regrow check on real 16 MiB slab */
        uint64_t rec = q4_ple_row_lru_shrink_ex(lru, true);
        q4_ple_row_lru_stats_t st_sh;
        q4_ple_row_lru_get_stats(lru, &st_sh);
        CHECK(rec > 0ULL && st_sh.is_shrunk && st_sh.live_total_bytes == 0ULL, "real shrink_ex failed");
        CHECK(q4_ple_row_lru_regrow(lru, cfg.budget_bytes) == Q4_HOTPIN_OK, "real regrow failed");
        CHECK(q4_ple_row_lru_shrink_to_zero(lru) > 0ULL, "real shrink_to_zero failed");

        q4_ple_row_lru_destroy(lru);
        close(ref_fd);

        printf("[PASS] test7_real_data_q4e2: qt=%u rows_active=%llu cap16M=%u cap64M=%u "
               "seeded=%lld verified_0ulp_rows=%u shrink_lock=%.3f ms shrink_madv=%.3f ms\n",
               hdr.qtype, (unsigned long long)hdr.n_rows_active, st.capacity_rows, cap64,
               (long long)seeded, checked_rows,
               (double)st_sh.last_shrink_lock_ns / 1e6, (double)st_sh.last_shrink_ns / 1e6);
    }

    if (real_q4rm && real_q4rm[0]) {
        ran_any = true;
        int ref_fd = open(real_q4rm, O_RDONLY);
        CHECK(ref_fd >= 0, "open real_q4rm failed: %s", real_q4rm);
        q4_rm_header_t rm;
        CHECK(pread_all(ref_fd, &rm, sizeof(rm), 0ULL) == 0, "read real q4rm hdr failed");

        /* Prioritize canonical Arabic-range tokens (8,829 budget band) */
        uint32_t *ar_ids = (uint32_t *)malloc((size_t)Q4_HOTPIN_ARABIC_UTHMANI_COUNT * sizeof(uint32_t));
        CHECK(ar_ids != NULL, "oom");
        for (uint32_t i = 0u; i < Q4_HOTPIN_ARABIC_UTHMANI_COUNT; i++) {
            ar_ids[i] = 128000u + i;
        }
        q4_hotpin_priority_t prio;
        memset(&prio, 0, sizeof(prio));
        prio.arabic_token_ids = ar_ids;
        prio.n_arabic_tokens  = Q4_HOTPIN_ARABIC_UTHMANI_COUNT;

        int err = 0;
        q4_embed_hotpin_t *eh = q4_embed_hotpin_open_q4rm(
            real_q4rm, Q4_EMBED_HOTPIN_BUDGET_16MB, &prio, true, &err);
        CHECK(eh != NULL && err == Q4_HOTPIN_OK, "real open_q4rm failed: err=%d", err);

        q4_embed_hotpin_stats_t st;
        q4_embed_hotpin_get_stats(eh, &st);
        CHECK(st.vocab_size == rm.vocab_size && st.embd_dim == rm.hidden_size &&
              st.live_lut_bytes == (uint64_t)rm.vocab_size * sizeof(uint32_t) &&
              st.live_total_bytes <= Q4_EMBED_HOTPIN_BUDGET_16MB,
              "real q4rm stats unexpected");

        /* Verify 0-ULP bit-exact BF16 & FP32 parity for 128 sampled pinned rows */
        const size_t rb = (size_t)rm.hidden_size * 2u;
        uint16_t *ref_bf16 = (uint16_t *)malloc(rb);
        uint16_t *got_bf16 = (uint16_t *)malloc(rb);
        float *ref_f32     = (float *)malloc((size_t)rm.hidden_size * sizeof(float));
        float *got_f32     = (float *)malloc((size_t)rm.hidden_size * sizeof(float));
        CHECK(ref_bf16 && got_bf16 && ref_f32 && got_f32, "oom");

        uint32_t verified = 0u;
        for (uint32_t i = 0u; i < st.active_slots && verified < 128u; i += 29u) {
            uint32_t tok = ar_ids[i];
            uint64_t off = rm.embd_data_off + (uint64_t)tok * (uint64_t)rb;
            CHECK(pread_all(ref_fd, ref_bf16, rb, off) == 0, "real q4rm pread failed");
            for (uint32_t d = 0u; d < rm.hidden_size; d++) {
                ref_f32[d] = q4_hotpin_bf16_to_f32(ref_bf16[d]);
            }
            CHECK(q4_embed_hotpin_lookup_bf16(eh, tok, got_bf16, rm.hidden_size) == Q4_HOTPIN_HIT,
                  "real q4rm bf16 miss");
            CHECK(memcmp(got_bf16, ref_bf16, rb) == 0, "real q4rm BF16 0-ULP mismatch tok=%u", tok);
            CHECK(q4_embed_hotpin_lookup_fp32(eh, tok, got_f32, rm.hidden_size) == Q4_HOTPIN_HIT,
                  "real q4rm fp32 miss");
            CHECK(memcmp(got_f32, ref_f32, (size_t)rm.hidden_size * sizeof(float)) == 0,
                  "real q4rm FP32 0-ULP mismatch tok=%u", tok);
            verified++;
        }
        /* Unpinned token -> graceful MISS */
        CHECK(q4_embed_hotpin_lookup_fp32(eh, 0u, got_f32, rm.hidden_size) == Q4_HOTPIN_MISS,
              "unpinned tok 0 should miss");

        /* Elastic partial shrink (16 MiB -> 4 MiB) -> full shrink-to-0B -> regrow (8 MiB) */
        uint64_t rec_p = q4_embed_hotpin_shrink(eh, Q4_EMBED_HOTPIN_BUDGET_4MB);
        q4_embed_hotpin_stats_t st4;
        q4_embed_hotpin_get_stats(eh, &st4);
        CHECK(rec_p > 0ULL && st4.live_total_bytes <= Q4_EMBED_HOTPIN_BUDGET_4MB && st4.active_slots > 0u,
              "real q4rm partial shrink failed: live=%llu", (unsigned long long)st4.live_total_bytes);

        uint64_t rec_0 = q4_embed_hotpin_shrink_to_zero(eh);
        q4_embed_hotpin_stats_t st0;
        q4_embed_hotpin_get_stats(eh, &st0);
        CHECK(rec_0 > 0ULL && st0.is_shrunk && st0.live_total_bytes == 0ULL, "real q4rm shrink_to_zero failed");

        CHECK(q4_embed_hotpin_regrow(eh, Q4_EMBED_HOTPIN_BUDGET_8MB) == Q4_HOTPIN_OK, "real q4rm regrow 8M failed");
        CHECK(q4_embed_hotpin_lookup_bf16(eh, ar_ids[0], got_bf16, rm.hidden_size) == Q4_HOTPIN_HIT,
              "real q4rm regrow hit failed");

        free(ref_bf16);
        free(got_bf16);
        free(ref_f32);
        free(got_f32);
        free(ar_ids);
        q4_embed_hotpin_destroy(eh);
        close(ref_fd);

        printf("[PASS] test7_real_data_q4rm: vocab=%u dim=%u active16M=%u lut=%llu B "
               "verified_0ulp_rows=%u partial4M_active=%u partial_shrink=%.3f ms shrink0_lock=%.3f ms\n",
               rm.vocab_size, rm.hidden_size, st.active_slots,
               (unsigned long long)st.live_lut_bytes, verified, st4.active_slots,
               (double)st4.last_shrink_ns / 1e6, (double)st0.last_shrink_lock_ns / 1e6);
    }

    if (!ran_any) {
        printf("[SKIP] test7_real_data_parity: pass --real-q4e2 <path> / --real-q4rm <path> "
               "(or env Q4_ENGRAM_HOTPIN_REAL_Q4E2 / Q4_ENGRAM_HOTPIN_REAL_Q4RM) for live file parity\n");
    }
    return true;
}

/* =========================================================================
 * Test 8: Canonical Q4WS v1 Warm-Seed Writer & Fail-Closed Loader Matrix
 * ========================================================================= */

static bool test8_q4ws_warmseed_fail_closed(void) {
    char q4e2_path[160], ws_path[160];
    snprintf(q4e2_path, sizeof(q4e2_path), "/tmp/test_q4ws_src_%d.q4e2", (int)getpid());
    snprintf(ws_path, sizeof(ws_path), "/tmp/test_q4ws_seed_%d.q4ws", (int)getpid());

    const uint64_t n_rows = 1024ULL;
    q4_engram_q4e2_header_t hdr;
    CHECK(write_synthetic_q4e2_file(q4e2_path, Q4_QT_ENGRAM_P4K_Q4_LLOYD, n_rows, true, &hdr),
          "write synthetic Q4E2 failed");

    q4_ple_row_lru_cfg_t cfg;
    q4_ple_row_lru_cfg_default(&cfg);
    cfg.budget_bytes = 2ULL * 1024ULL * 1024ULL;
    int err = 0;
    q4_ple_row_lru_t *lru = q4_ple_row_lru_open_q4e2(q4e2_path, &cfg, &err);
    CHECK(lru != NULL && err == Q4_HOTPIN_OK, "open Q4E2 LRU failed: %d", err);

    /* 8a. Valid Q4WS v1 round-trip + 0-ULP verification */
    uint32_t valid_ids[256];
    for (uint32_t i = 0u; i < 256u; i++) valid_ids[i] = (i * 3u) % (uint32_t)n_rows;
    CHECK(q4_warmseed_v1_write_file(ws_path, valid_ids, 256u) == Q4_HOTPIN_OK,
          "q4_warmseed_v1_write_file failed");
    int64_t loaded = q4_ple_row_lru_load_warmseed_file(lru, ws_path);
    CHECK(loaded == 256, "valid Q4WS load expected 256, got %lld", (long long)loaded);

    q4_ple_row_lru_stats_t st;
    q4_ple_row_lru_get_stats(lru, &st);
    CHECK(st.warmseed_loaded && st.used_rows == 256u && st.warm_seeded_rows == 256ULL,
          "Q4WS stats mismatch: loaded=%d used=%u seeded=%llu",
          (int)st.warmseed_loaded, st.used_rows, (unsigned long long)st.warm_seeded_rows);

    int ref_fd = open(q4e2_path, O_RDONLY);
    CHECK(ref_fd >= 0, "open ref_fd failed");
    for (uint32_t i = 0u; i < 256u; i += 5u) {
        float got_f[Q4_ENGRAM_P4K_ROW_DIM], ref_f[Q4_ENGRAM_P4K_ROW_DIM];
        CHECK(q4_ple_row_lru_lookup_fp32(lru, (uint64_t)valid_ids[i], got_f) == Q4_HOTPIN_HIT,
              "Q4WS seeded row %u missed", valid_ids[i]);
        CHECK(q4_hotpin_direct_read_q4e2_row(ref_fd, &hdr, (uint64_t)valid_ids[i], true,
                                             NULL, NULL, ref_f) == Q4_HOTPIN_OK,
              "direct_read failed");
        CHECK(memcmp(got_f, ref_f, sizeof(ref_f)) == 0, "Q4WS 0-ULP mismatch row %u", valid_ids[i]);
    }
    close(ref_fd);

    /* Reset to fresh empty slab for fail-closed adversarial checks (must leave used_rows == 0!) */
    CHECK(q4_ple_row_lru_regrow(lru, cfg.budget_bytes) == Q4_HOTPIN_OK, "regrow reset failed");
    q4_ple_row_lru_get_stats(lru, &st);
    CHECK(!st.warmseed_loaded && st.used_rows == 0u, "regrow did not reset warmseed_loaded");

    /* 8b. Non-existent file -> ERR_IO */
    CHECK(q4_ple_row_lru_load_warmseed_file(lru, "/tmp/nonexistent_q4ws_file_xyz.q4ws") == Q4_HOTPIN_ERR_IO,
          "missing Q4WS must return ERR_IO");

    /* 8c. Directory path -> ERR_FORMAT */
    CHECK(q4_ple_row_lru_load_warmseed_file(lru, "/tmp") == Q4_HOTPIN_ERR_FORMAT,
          "directory Q4WS must return ERR_FORMAT");

    /* 8d. Truncated header (< 16 B) -> ERR_FORMAT */
    {
        int fd = open(ws_path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
        CHECK(fd >= 0, "open trunc hdr failed");
        uint8_t tiny[10] = { 'Q', '4', 'W', 'S', 1, 0, 0, 0, 1, 0 };
        CHECK(pwrite_all(fd, tiny, sizeof(tiny), 0ULL) == 0, "write tiny failed");
        close(fd);
        CHECK(q4_ple_row_lru_load_warmseed_file(lru, ws_path) == Q4_HOTPIN_ERR_FORMAT,
              "truncated header must fail closed");
    }

    /* 8e. Bad magic & bad version -> ERR_FORMAT */
    CHECK(q4_warmseed_v1_write_file(ws_path, valid_ids, 16u) == Q4_HOTPIN_OK, "rewrite valid");
    {
        int fd = open(ws_path, O_RDWR);
        CHECK(fd >= 0, "open bad magic failed");
        uint8_t bad_m[4] = { 'Q', '4', 'X', 'X' };
        CHECK(pwrite_all(fd, bad_m, 4u, 0ULL) == 0, "corrupt magic failed");
        close(fd);
        CHECK(q4_ple_row_lru_load_warmseed_file(lru, ws_path) == Q4_HOTPIN_ERR_FORMAT,
              "bad magic must fail closed");
    }
    CHECK(q4_warmseed_v1_write_file(ws_path, valid_ids, 16u) == Q4_HOTPIN_OK, "rewrite valid 2");
    {
        int fd = open(ws_path, O_RDWR);
        CHECK(fd >= 0, "open bad ver failed");
        uint8_t bad_v[4] = { 2u, 0u, 0u, 0u };
        CHECK(pwrite_all(fd, bad_v, 4u, 4ULL) == 0, "corrupt ver failed");
        close(fd);
        CHECK(q4_ple_row_lru_load_warmseed_file(lru, ws_path) == Q4_HOTPIN_ERR_FORMAT,
              "wrong version must fail closed");
    }

    /* 8f. count > Q4_WARMSEED_MAX_COUNT -> ERR_FORMAT */
    {
        int fd = open(ws_path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
        CHECK(fd >= 0, "open huge count failed");
        uint8_t hbuf[16];
        wr_u32_le(hbuf + 0u, Q4_WARMSEED_MAGIC);
        wr_u32_le(hbuf + 4u, Q4_WARMSEED_VERSION);
        wr_u32_le(hbuf + 8u, Q4_WARMSEED_MAX_COUNT + 1u);
        wr_u32_le(hbuf + 12u, 0u);
        CHECK(pwrite_all(fd, hbuf, 16u, 0ULL) == 0, "write huge count failed");
        close(fd);
        CHECK(q4_ple_row_lru_load_warmseed_file(lru, ws_path) == Q4_HOTPIN_ERR_FORMAT,
              "count > MAX must fail closed");
    }

    /* 8g. Truncated payload (-4 B) AND trailing garbage (+4 B) -> ERR_FORMAT */
    CHECK(q4_warmseed_v1_write_file(ws_path, valid_ids, 16u) == Q4_HOTPIN_OK, "rewrite valid 3");
    CHECK(truncate(ws_path, (off_t)(Q4_WARMSEED_HEADER_BYTES + 15u * 4u)) == 0, "truncate -4B failed");
    CHECK(q4_ple_row_lru_load_warmseed_file(lru, ws_path) == Q4_HOTPIN_ERR_FORMAT,
          "truncated payload (-4 B) must fail closed");

    CHECK(q4_warmseed_v1_write_file(ws_path, valid_ids, 16u) == Q4_HOTPIN_OK, "rewrite valid 4");
    {
        int fd = open(ws_path, O_WRONLY | O_APPEND);
        CHECK(fd >= 0, "open append failed");
        uint32_t extra = 0x12345678u;
        CHECK(write(fd, &extra, sizeof(extra)) == (ssize_t)sizeof(extra), "append failed");
        close(fd);
        CHECK(q4_ple_row_lru_load_warmseed_file(lru, ws_path) == Q4_HOTPIN_ERR_FORMAT,
              "trailing garbage (+4 B) must fail closed");
    }

    /* 8h. 1-bit payload flip & zeroed CRC32 on non-empty payload -> ERR_FORMAT */
    CHECK(q4_warmseed_v1_write_file(ws_path, valid_ids, 16u) == Q4_HOTPIN_OK, "rewrite valid 5");
    {
        int fd = open(ws_path, O_RDWR);
        CHECK(fd >= 0, "open crc flip failed");
        uint8_t b = 0u;
        CHECK(pread_all(fd, &b, 1u, Q4_WARMSEED_HEADER_BYTES + 8ULL) == 0, "pread failed");
        b ^= 0x01u;
        CHECK(pwrite_all(fd, &b, 1u, Q4_WARMSEED_HEADER_BYTES + 8ULL) == 0, "pwrite flip failed");
        close(fd);
        CHECK(q4_ple_row_lru_load_warmseed_file(lru, ws_path) == Q4_HOTPIN_ERR_FORMAT,
              "1-bit payload flip must fail closed on CRC32");
    }
    CHECK(q4_warmseed_v1_write_file(ws_path, valid_ids, 16u) == Q4_HOTPIN_OK, "rewrite valid 6");
    {
        int fd = open(ws_path, O_RDWR);
        CHECK(fd >= 0, "open zero crc failed");
        uint8_t z4[4] = { 0u, 0u, 0u, 0u };
        CHECK(pwrite_all(fd, z4, 4u, 12ULL) == 0, "zero crc write failed");
        close(fd);
        CHECK(q4_ple_row_lru_load_warmseed_file(lru, ws_path) == Q4_HOTPIN_ERR_FORMAT,
              "zeroed CRC32 on non-empty payload must fail closed");
    }

    /* 8i. OOB row_id == n_rows_active (at LAST index with valid CRC32!) & UINT32_MAX -> ERR_FORMAT, 0 rows seeded */
    {
        uint32_t oob_ids[32];
        for (uint32_t i = 0u; i < 31u; i++) oob_ids[i] = i;
        oob_ids[31] = (uint32_t)n_rows; /* Exact OOB boundary at last entry! */
        CHECK(q4_warmseed_v1_write_file(ws_path, oob_ids, 32u) == Q4_HOTPIN_OK, "write oob ws");
        CHECK(q4_ple_row_lru_load_warmseed_file(lru, ws_path) == Q4_HOTPIN_ERR_FORMAT,
              "OOB row_id == n_rows_active must fail closed");

        oob_ids[0] = UINT32_MAX;
        CHECK(q4_warmseed_v1_write_file(ws_path, oob_ids, 32u) == Q4_HOTPIN_OK, "write u32max ws");
        CHECK(q4_ple_row_lru_load_warmseed_file(lru, ws_path) == Q4_HOTPIN_ERR_FORMAT,
              "OOB row_id == UINT32_MAX must fail closed");

        /* Confirm ZERO partial poisoning of the LRU across ALL 11 adversarial rejections! */
        q4_ple_row_lru_get_stats(lru, &st);
        CHECK(!st.warmseed_loaded && st.used_rows == 0u,
              "adversarial Q4WS partially poisoned LRU: loaded=%d used=%u",
              (int)st.warmseed_loaded, st.used_rows);
    }

    /* 8j. Valid empty count=0 Q4WS -> returns 0 cleanly */
    CHECK(q4_warmseed_v1_write_file(ws_path, NULL, 0u) == Q4_HOTPIN_OK, "write empty ws");
    CHECK(q4_ple_row_lru_load_warmseed_file(lru, ws_path) == 0, "empty Q4WS must return 0");

    /* 8k. Oversized valid Q4WS (count > capacity_rows) caps cleanly to top-K capacity without crash */
    q4_ple_row_lru_cfg_t small_cfg;
    q4_ple_row_lru_cfg_default(&small_cfg);
    small_cfg.use_mmap     = false;
    small_cfg.budget_bytes = 2048ULL; /* 3 sets = 24 rows capacity */
    q4_ple_row_lru_t *small_lru = q4_ple_row_lru_open_q4e2(q4e2_path, &small_cfg, &err);
    CHECK(small_lru != NULL && err == Q4_HOTPIN_OK, "open small_lru failed");
    q4_ple_row_lru_stats_t sst;
    q4_ple_row_lru_get_stats(small_lru, &sst);
    CHECK(sst.capacity_rows > 0u && sst.capacity_rows < 256u, "small cap unexpected: %u", sst.capacity_rows);
    CHECK(q4_warmseed_v1_write_file(ws_path, valid_ids, 256u) == Q4_HOTPIN_OK, "write 256 valid ws");
    int64_t capped = q4_ple_row_lru_load_warmseed_file(small_lru, ws_path);
    CHECK(capped == (int64_t)sst.capacity_rows,
          "oversized Q4WS should cap to capacity_rows=%u, got %lld",
          sst.capacity_rows, (long long)capped);
    q4_ple_row_lru_destroy(small_lru);

    q4_ple_row_lru_destroy(lru);
    unlink(ws_path);
    unlink(q4e2_path);

    printf("[PASS] test8_q4ws_warmseed_fail_closed: valid 256-row Q4WS 0-ULP + 11 adversarial "
           "corrupt/truncated/trailing/CRC/OOB cases rejected fail-closed with 0 poisoned slots\n");
    return true;
}

#ifndef Q4_HOTPIN_STANDALONE_ONLY

/* =========================================================================
 * Test 9: Live `engram_ufs` + `q4_engram_async` Integration (Q4_LLOYD,
 *         Q4_SYM, P4K_I8, Q4WS Warm-Seed, Tier Defaults, & V7 2-Plane int8row)
 * ========================================================================= */

#define CHECK_GOTO(cond, label, ...)                                            \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "FAIL [%s:%d]: ", __func__, __LINE__);              \
            fprintf(stderr, __VA_ARGS__);                                       \
            fprintf(stderr, "\n");                                              \
            g_tests_failed++;                                                   \
            ok = false;                                                         \
            goto label;                                                         \
        }                                                                       \
    } while (0)

static uint16_t test_f32_to_f16_simple(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static bool test9_qtype_case(uint32_t qtype, const int32_t hist[28]) {
    const uint64_t n_rows = 2048ULL;
    char p_q4e2[160], p_ws[160];
    snprintf(p_q4e2, sizeof(p_q4e2), "/tmp/test_live_eng_%d_%u.q4e2", (int)getpid(), qtype);
    snprintf(p_ws, sizeof(p_ws), "/tmp/test_live_eng_%d_%u.q4ws", (int)getpid(), qtype);

    bool ok = true;
    q4_engram_ctx_t   *eg      = NULL;
    q4_engram_async_t *ea      = NULL;
    float             *ref_k24 = NULL;
    float             *got_k24 = NULL;
    float             *got_a8  = NULL;

    q4_engram_q4e2_header_t hdr;
    CHECK_GOTO(write_synthetic_q4e2_file(p_q4e2, qtype, n_rows, true, &hdr), cleanup,
               "write Q4E2 qt=%u failed", qtype);

    eg = q4_engram_open(p_q4e2, 4);
    CHECK_GOTO(eg != NULL && q4_engram_get_ple_lru(eg) != NULL, cleanup, "q4_engram_open failed");

    /* Uncached (0 MiB) ground-truth reference: both K=24 prefill (384 rows -> p4k_runs) & K=8 inline */
    ref_k24 = (float *)calloc(24u * Q4_PLE_TOTAL_DIM, sizeof(float));
    got_k24 = (float *)calloc(24u * Q4_PLE_TOTAL_DIM, sizeof(float));
    got_a8  = (float *)calloc(8u  * Q4_PLE_TOTAL_DIM, sizeof(float));
    CHECK_GOTO(ref_k24 != NULL && got_k24 != NULL && got_a8 != NULL, cleanup, "oom");

    int j_ref = q4_engram_prefetch_async(eg, hist, 28u, 4u, 24u, ref_k24, NULL);
    CHECK_GOTO(j_ref >= 0 && q4_engram_wait(eg, j_ref) == 0, cleanup, "uncached ref read failed");

    /* Out-of-range budget (> 256 MiB) MUST fail closed */
    CHECK_GOTO(q4_engram_set_cache_mb(eg, Q4_PLE_LRU_MAX_BUDGET_MB + 1u) != 0, cleanup,
               "cache_mb > 256 must fail closed");

    /* Enable default 8GB tier (16 MiB) */
    CHECK_GOTO(q4_engram_enable_default_lru(eg, 8192u) == 0, cleanup, "enable_default_lru(8192) failed");
    q4_engram_lru_stats_t ls0;
    q4_engram_get_lru_stats(eg, &ls0);
    CHECK_GOTO(ls0.ways == 8u &&
               ls0.bytes_resident == Q4_PLE_LRU_BUDGET_8GB_DEFAULT &&
               !ls0.warmseed_loaded && ls0.used_rows == 0u, cleanup,
               "default 16 MiB stats mismatch: ways=%u res=%llu",
               ls0.ways, (unsigned long long)ls0.bytes_resident);

    /* Collect all 16-head row_ids for the first 8 tokens into a Q4WS v1 warm-seed */
    uint32_t ws_rids[8u * Q4_PLE_TOTAL_HEADS];
    for (size_t t = 0u; t < 8u; t++) {
        uint64_t r16[Q4_PLE_TOTAL_HEADS];
        q4_engram_hash_token(eg, hist[4u + t - 2u], hist[4u + t - 1u], hist[4u + t], r16);
        for (size_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
            ws_rids[t * Q4_PLE_TOTAL_HEADS + h] = (uint32_t)(r16[h] % n_rows);
        }
    }
    CHECK_GOTO(q4_warmseed_v1_write_file(p_ws, ws_rids, 8u * Q4_PLE_TOTAL_HEADS) == Q4_HOTPIN_OK, cleanup,
               "write live Q4WS failed");
    int64_t ws_n = q4_engram_load_warmseed_file(eg, p_ws);
    CHECK_GOTO(ws_n > 0, cleanup, "q4_engram_load_warmseed_file failed: %lld", (long long)ws_n);

    q4_engram_lru_stats_t ls_ws;
    q4_engram_get_lru_stats(eg, &ls_ws);
    CHECK_GOTO(ls_ws.warmseed_loaded && ls_ws.warmseed_rows <= (uint64_t)ls_ws.used_rows &&
               ls_ws.warmseed_rows > 0ULL && ls_ws.used_rows > 0u, cleanup,
               "live warmseed_loaded stats mismatch");

    /* Double warm-seed reload MUST NOT inflate warmseed_rows past used_rows */
    int64_t ws_n2 = q4_engram_load_warmseed_file(eg, p_ws);
    CHECK_GOTO(ws_n2 == ws_n, cleanup, "second Q4WS reload returned %lld (exp %lld)",
               (long long)ws_n2, (long long)ws_n);
    q4_engram_lru_stats_t ls_ws2;
    q4_engram_get_lru_stats(eg, &ls_ws2);
    CHECK_GOTO(ls_ws2.warmseed_loaded &&
               ls_ws2.used_rows == ls_ws.used_rows &&
               ls_ws2.warmseed_rows <= (uint64_t)ls_ws2.used_rows &&
               ls_ws2.warmseed_rows <= (uint64_t)ls_ws2.capacity_rows, cleanup,
               "double Q4WS inflated warmseed_rows=%llu > used_rows=%u",
               (unsigned long long)ls_ws2.warmseed_rows, ls_ws2.used_rows);

    /* First-ever lookup of warm-seeded 8 tokens MUST hit 100% with 0 UFS bytes & 0-ULP parity! */
    q4_engram_stats_t es_pre, es_post;
    q4_engram_get_stats(eg, &es_pre);
    int j_ws = q4_engram_prefetch_async(eg, hist, 28u, 4u, 8u, got_k24, NULL);
    CHECK_GOTO(j_ws >= 0 && q4_engram_job_is_ready(eg, j_ws) && q4_engram_wait(eg, j_ws) == 0, cleanup,
               "warm-seeded K=8 inline lookup failed");
    q4_engram_get_stats(eg, &es_post);
    CHECK_GOTO(es_post.ufs_bytes_read == es_pre.ufs_bytes_read &&
               es_post.cache_hits > es_pre.cache_hits &&
               memcmp(got_k24, ref_k24, 8u * Q4_PLE_TOTAL_DIM * sizeof(float)) == 0, cleanup,
               "warm-seeded K=8 MUST serve 0 UFS bytes & 0-ULP bit-exact");

    /* Also verify q4_engram_async lookahead hits the exact same live PLE LRU with 0 UFS bytes! */
    q4_engram_async_cfg_t acfg;
    q4_engram_async_cfg_default(&acfg);
    acfg.num_workers = 2u;
    ea = q4_engram_async_create(eg, &acfg);
    CHECK_GOTO(ea != NULL, cleanup, "q4_engram_async_create failed");

    uint64_t tk_hit = 0ULL;
    CHECK_GOTO(q4_engram_async_submit_tokens(ea, hist, 28u, 4u, 8u, &tk_hit) == Q4_ENGRAM_ASYNC_OK &&
               q4_engram_async_collect(ea, tk_hit, got_a8, 8u * Q4_PLE_TOTAL_DIM) == Q4_ENGRAM_ASYNC_OK, cleanup,
               "async warm-seeded collect failed");
    q4_engram_async_stats_t ast1;
    q4_engram_async_get_stats(ea, &ast1);
    CHECK_GOTO(ast1.bytes_read == 0ULL && ast1.cache_hits > 0ULL && ast1.cache_misses == 0ULL &&
               memcmp(got_a8, ref_k24, 8u * Q4_PLE_TOTAL_DIM * sizeof(float)) == 0, cleanup,
               "async warm-seeded K=8 MUST read 0 UFS bytes & match 0-ULP");

    /* Full K=24 (384 rows -> exercises p4k_runs coalescing + cache insert), then repeat -> 0 extra UFS! */
    memset(got_k24, 0, 24u * Q4_PLE_TOTAL_DIM * sizeof(float));
    int j_c24 = q4_engram_prefetch_async(eg, hist, 28u, 4u, 24u, got_k24, NULL);
    CHECK_GOTO(j_c24 >= 0 && q4_engram_wait(eg, j_c24) == 0 &&
               memcmp(got_k24, ref_k24, 24u * Q4_PLE_TOTAL_DIM * sizeof(float)) == 0, cleanup,
               "live K=24 mixed warm+cold read 0-ULP mismatch");

    q4_engram_get_stats(eg, &es_pre);
    memset(got_k24, 0, 24u * Q4_PLE_TOTAL_DIM * sizeof(float));
    int j_h24 = q4_engram_prefetch_async(eg, hist, 28u, 4u, 24u, got_k24, NULL);
    CHECK_GOTO(j_h24 >= 0 && q4_engram_wait(eg, j_h24) == 0 &&
               memcmp(got_k24, ref_k24, 24u * Q4_PLE_TOTAL_DIM * sizeof(float)) == 0, cleanup,
               "live K=24 warm repeat 0-ULP mismatch");
    q4_engram_get_stats(eg, &es_post);
    CHECK_GOTO(es_post.ufs_bytes_read == es_pre.ufs_bytes_read, cleanup,
               "live K=24 warm repeat performed unexpected UFS read");

    q4_engram_lru_stats_t ls_mid;
    q4_engram_get_lru_stats(eg, &ls_mid);
    CHECK_GOTO(ls_mid.hits > 0ULL && ls_mid.misses > 0ULL &&
               ls_mid.hit_rate > 0.5 && ls_mid.hit_rate <= 1.0 &&
               ls_mid.warmseed_loaded, cleanup,
               "live LRU stats sanity failed: hits=%llu misses=%llu rate=%.3f",
               (unsigned long long)ls_mid.hits, (unsigned long long)ls_mid.misses, ls_mid.hit_rate);

    /* Elastic shrink to 0 B -> disables cleanly (0 B resident, warmseed_loaded=false), reads still 0-ULP */
    uint64_t reclaimed = q4_engram_shrink_lru_to_zero(eg);
    CHECK_GOTO(reclaimed == Q4_PLE_LRU_BUDGET_8GB_DEFAULT, cleanup, "shrink_to_zero reclaimed mismatch");
    q4_engram_lru_stats_t ls_z;
    q4_engram_get_lru_stats(eg, &ls_z);
    CHECK_GOTO(ls_z.bytes_resident == 0ULL && ls_z.capacity_rows == 0u && !ls_z.warmseed_loaded, cleanup,
               "shrink_to_zero did not clear resident bytes/warmseed");

    memset(got_k24, 0, 24u * Q4_PLE_TOTAL_DIM * sizeof(float));
    int j_z = q4_engram_prefetch_async(eg, hist, 28u, 4u, 24u, got_k24, NULL);
    CHECK_GOTO(j_z >= 0 && q4_engram_wait(eg, j_z) == 0 &&
               memcmp(got_k24, ref_k24, 24u * Q4_PLE_TOTAL_DIM * sizeof(float)) == 0, cleanup,
               "post-shrink uncached read 0-ULP mismatch");

    /* Adversarial OOB Q4WS through live engram_ufs wrapper fails closed cleanly */
    CHECK_GOTO(q4_engram_set_cache_mb(eg, 1u) == 0, cleanup, "regrow 1 MiB failed");
    ws_rids[0] = (uint32_t)n_rows + 77u;
    CHECK_GOTO(q4_warmseed_v1_write_file(p_ws, ws_rids, 16u) == Q4_HOTPIN_OK, cleanup, "write bad live ws");
    CHECK_GOTO(q4_engram_load_warmseed_file(eg, p_ws) == Q4_HOTPIN_ERR_FORMAT, cleanup,
               "live OOB Q4WS must fail closed");
    q4_engram_get_lru_stats(eg, &ls_z);
    CHECK_GOTO(!ls_z.warmseed_loaded && ls_z.used_rows == 0u, cleanup,
               "live OOB Q4WS poisoned engram_ufs LRU");

cleanup:
    if (ea) q4_engram_async_destroy(ea);
    if (eg) q4_engram_close(eg);
    free(ref_k24);
    free(got_k24);
    free(got_a8);
    unlink(p_ws);
    unlink(p_q4e2);
    return ok;
}

static bool test9_v7_2plane_case(void) {
    char p_emb[160];
    snprintf(p_emb, sizeof(p_emb), "/tmp/test_v7_2plane_i8_%d.bin", (int)getpid());
    const uint32_t vocab    = 64u;
    const uint32_t dim      = 2048u;
    const uint32_t p0_bytes = vocab * dim;
    const uint32_t p1_off   = p0_bytes;
    const uint32_t p1_bytes = vocab * 2u;
    const size_t   file_sz  = ((4096u + p0_bytes + p1_bytes + 4095u) & ~4095u);

    bool ok = true;
    uint8_t         *fbuf     = (uint8_t *)calloc(1u, file_sz);
    q4_engram_ctx_t *eg       = NULL;
    float           *ref_f32  = NULL;
    float           *got_f32  = NULL;
    uint16_t        *ref_bf16 = NULL;
    uint16_t        *got_bf16 = NULL;

    CHECK_GOTO(fbuf != NULL, cleanup, "oom");
    {
        int8_t   *qplane = (int8_t *)(fbuf + 4096u);
        uint16_t *splane = (uint16_t *)(fbuf + 4096u + p1_off);
        for (uint32_t v = 0u; v < vocab; v++) {
            float true_s = (float)(v + 1u) / 512.0f;
            splane[v] = test_f32_to_f16_simple(true_s * 128.0f); /* scale_exp_bias = +7 */
            for (uint32_t d = 0u; d < dim; d++) {
                qplane[(size_t)v * dim + d] = (int8_t)(((int)((v * 17u + d * 11u) % 251u)) - 125);
            }
        }
        int fd = open(p_emb, O_CREAT | O_TRUNC | O_WRONLY, 0600);
        int wr_rc = (fd >= 0) ? pwrite_all(fd, fbuf, file_sz, 0ULL) : -1;
        if (fd >= 0) close(fd);
        free(fbuf);
        fbuf = NULL;
        CHECK_GOTO(wr_rc == 0, cleanup, "write V7 2-plane int8row failed");
    }

    q4_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    td.file_offset    = 4096ULL;
    td.byte_size      = (uint64_t)(p0_bytes + p1_bytes);
    td.dims[0]        = dim;
    td.dims[1]        = vocab;
    td.plane_off[0]   = 0u;
    td.plane_size[0]  = p0_bytes;
    td.plane_off[1]   = p1_off;
    td.plane_size[1]  = p1_bytes;
    td.tensor_id      = Q4_TID_TOKEN_EMBD;
    td.layer_id       = Q4_LAYER_GLOBAL;
    td.qtype          = Q4_QT_HVX_Q8_G64;
    td.layout_mode    = Q4_LAYOUT_ROW_MAJOR;
    td.n_dims         = 2u;
    td.n_planes       = 2u;
    td.scale_dtype    = Q4_SCALE_FP16;
    td.group_size     = dim;
    td.scale_exp_bias = 7;

    eg = q4_engram_open(NULL, 2);
    CHECK_GOTO(eg != NULL, cleanup, "open embd-only engram_ufs failed");
    CHECK_GOTO(q4_engram_attach_token_embd_desc(eg, p_emb, &td, 4096ULL, vocab, dim) == 0, cleanup,
               "attach V7 2-plane int8row desc failed");

    const int32_t probe_ids[4] = { 0, 7, 31, 63 };
    ref_f32  = (float *)calloc(4u * dim, sizeof(float));
    got_f32  = (float *)calloc(4u * dim, sizeof(float));
    ref_bf16 = (uint16_t *)calloc(dim, sizeof(uint16_t));
    got_bf16 = (uint16_t *)calloc(dim, sizeof(uint16_t));
    CHECK_GOTO(ref_f32 != NULL && got_f32 != NULL && ref_bf16 != NULL && got_bf16 != NULL, cleanup, "oom");

    /* Uncached O_DIRECT reference */
    CHECK_GOTO(q4_engram_read_token_embd(eg, probe_ids, 4u, ref_f32, NULL) == 0, cleanup,
               "uncached 2-plane batch failed");
    CHECK_GOTO(q4_engram_read_token_embd_bf16(eg, &probe_ids[1], 1u, ref_bf16) == 0, cleanup,
               "uncached 2-plane bf16 failed");

    /* Enable live 1 MiB embed hot-pin (covers all 64 V7 2-plane int8row tokens!) */
    CHECK_GOTO(q4_engram_set_embed_hotpin_mb(eg, 1u, NULL) == 0, cleanup,
               "set_embed_hotpin_mb(1) on V7 2-plane int8row failed");

    q4_engram_stats_t s0, s1;
    q4_engram_get_stats(eg, &s0);
    CHECK_GOTO(q4_engram_read_token_embd(eg, &probe_ids[2], 1u, got_f32, NULL) == 0 &&
               memcmp(got_f32, ref_f32 + 2u * dim, dim * sizeof(float)) == 0, cleanup,
               "V7 2-plane int8row single hotpin 0-ULP mismatch");
    CHECK_GOTO(q4_engram_read_token_embd(eg, probe_ids, 4u, got_f32, NULL) == 0 &&
               memcmp(got_f32, ref_f32, 4u * dim * sizeof(float)) == 0, cleanup,
               "V7 2-plane int8row batch hotpin 0-ULP mismatch");
    CHECK_GOTO(q4_engram_read_token_embd_bf16(eg, &probe_ids[1], 1u, got_bf16) == 0 &&
               memcmp(got_bf16, ref_bf16, dim * sizeof(uint16_t)) == 0, cleanup,
               "V7 2-plane int8row bf16 hotpin 0-ULP mismatch");
    q4_engram_get_stats(eg, &s1);
    CHECK_GOTO(s1.ufs_bytes_read == s0.ufs_bytes_read, cleanup,
               "V7 2-plane int8row hotpin hit performed unexpected UFS read");

    q4_engram_lru_stats_t els;
    q4_engram_get_lru_stats(eg, &els);
    CHECK_GOTO(els.embd_hits >= 6ULL && els.embd_bytes_resident > 0ULL, cleanup,
               "V7 2-plane int8row hotpin stats mismatch: hits=%llu bytes=%llu",
               (unsigned long long)els.embd_hits, (unsigned long long)els.embd_bytes_resident);

    /* Clean disable back to 0 B */
    CHECK_GOTO(q4_engram_set_embed_hotpin_mb(eg, 0u, NULL) == 0, cleanup, "disable embed hotpin failed");
    q4_engram_get_lru_stats(eg, &els);
    CHECK_GOTO(els.embd_bytes_resident == 0ULL, cleanup, "embed hotpin disable left resident bytes");

cleanup:
    free(fbuf);
    free(ref_f32);
    free(got_f32);
    free(ref_bf16);
    free(got_bf16);
    if (eg) q4_engram_close(eg);
    unlink(p_emb);
    return ok;
}

static bool test9_live_engram_ufs_async_and_v7_2plane(void) {
    /* 9a. Tier default helper check: <= 8 GB -> 16 MiB, >= 12 GB -> 64 MiB */
    CHECK(q4_engram_lru_default_mb(0u)     == 16u &&
          q4_engram_lru_default_mb(6144u)  == 16u &&
          q4_engram_lru_default_mb(8192u)  == 16u &&
          q4_engram_lru_default_mb(11500u) == 64u &&
          q4_engram_lru_default_mb(12288u) == 64u &&
          q4_engram_lru_default_mb(16384u) == 64u,
          "q4_engram_lru_default_mb tier mapping mismatch");

    /* 9b. Live engram_ufs + q4_engram_async across Q4_LLOYD, Q4_SYM, and P4K_I8 */
    const uint32_t qtypes[3] = {
        Q4_QT_ENGRAM_P4K_Q4_LLOYD,
        Q4_QT_ENGRAM_P4K_Q4_SYM,
        Q4_QT_ENGRAM_P4K_I8
    };
    const int32_t hist[28] = {
        11, 22, 33, 44, 101, 202, 303, 404, 505, 606, 707, 808,
        128000, 128001, 128002, 128003, 128004, 128005, 128006, 128007,
        (int32_t)Q4_TOK_ENDOFTEXT, 760, 314, 9338, 369, 42, 77, 99
    };

    for (int qi = 0; qi < 3; qi++) {
        if (!test9_qtype_case(qtypes[qi], hist)) return false;
    }

    /* 9c. V7 2-plane int8row embed_tokens live hot-pin 0-ULP parity in engram_ufs.c */
    if (!test9_v7_2plane_case()) return false;

    printf("[PASS] test9_live_engram_ufs_async_and_v7_2plane: Q4_LLOYD/Q4_SYM/P4K_I8 live PLE LRU + "
           "q4_engram_async + Q4WS warmseed + V7 2-plane int8row embed hotpin all 0-ULP & 0 UFS on hits\n");
    return true;
}

/* =========================================================================
 * Test 10: Concurrent 8-Thread TSan Stress on Live `engram_ufs` +
 *          `q4_engram_async` (Heavy Eviction + Shrink/Regrow + Warm-Seed)
 * ========================================================================= */

typedef struct live_tsan_ctx {
    q4_engram_ctx_t   *eg;
    q4_engram_async_t *ea;
    const float       *ref_table; /* [n_rows * 128] exact ground truth */
    uint64_t           n_rows;
    const char        *ws_path;
    _Atomic int        stop;
    _Atomic uint64_t   ops;
    _Atomic uint64_t   corrupt;
} live_tsan_ctx_t;

typedef struct live_tsan_arg {
    live_tsan_ctx_t *ctx;
    int              tid;
} live_tsan_arg_t;

static void *live_tsan_worker(void *arg) {
    live_tsan_arg_t *ta = (live_tsan_arg_t *)arg;
    live_tsan_ctx_t *c  = ta->ctx;
    uint64_t rng = 0x13579BDF2468ACE0ULL ^ ((uint64_t)(ta->tid + 1) * 0x9E3779B97F4A7C15ULL);

    if (ta->tid == 7) {
        /* Mutator thread: repeatedly shrink-to-0B, regrow 1 MiB, and warm-seed */
        for (int cyc = 0; cyc < 16 && !atomic_load_explicit(&c->stop, memory_order_acquire); cyc++) {
            (void)q4_engram_shrink_lru_to_zero(c->eg);
            usleep(300);
            if (q4_engram_set_cache_mb(c->eg, 1u) == 0) {
                (void)q4_engram_load_warmseed_file(c->eg, c->ws_path);
            }
            usleep(600);
        }
        return NULL;
    }

    float out_rows[16u * Q4_ENGRAM_P4K_ROW_DIM];
    float out_tok[Q4_PLE_TOTAL_DIM];
    uint64_t rids[16];

    while (!atomic_load_explicit(&c->stop, memory_order_acquire)) {
        if (ta->tid < 3) {
            /* Direct sync reads across full table (forces heavy 8-way eviction in 1 MiB slab!) */
            for (int k = 0; k < 16; k++) {
                rids[k] = xorshift64(&rng) % c->n_rows;
            }
            if (q4_engram_read_rows_sync(c->eg, rids, 16u, out_rows, NULL) == 0) {
                for (int k = 0; k < 16; k++) {
                    if (memcmp(out_rows + (size_t)k * Q4_ENGRAM_P4K_ROW_DIM,
                               c->ref_table + rids[k] * Q4_ENGRAM_P4K_ROW_DIM,
                               Q4_ENGRAM_P4K_ROW_DIM * sizeof(float)) != 0) {
                        atomic_fetch_add_explicit(&c->corrupt, 1ULL, memory_order_relaxed);
                    }
                }
                atomic_fetch_add_explicit(&c->ops, 16ULL, memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&c->corrupt, 1ULL, memory_order_relaxed);
            }
        } else if (ta->tid < 5) {
            /* Async PLE token prefetch via engram_ufs worker pool */
            int32_t win[3];
            win[0] = (int32_t)(xorshift64(&rng) % 4096ULL);
            win[1] = (int32_t)(xorshift64(&rng) % 4096ULL);
            win[2] = (int32_t)(xorshift64(&rng) % 4096ULL);
            uint64_t exp_r[Q4_PLE_TOTAL_HEADS];
            q4_engram_hash_token(c->eg, win[0], win[1], win[2], exp_r);
            int jid = q4_engram_prefetch_async(c->eg, win, 3u, 2u, 1u, out_tok, NULL);
            if (jid >= 0 && q4_engram_wait(c->eg, jid) == 0) {
                for (uint32_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
                    uint64_t rid = exp_r[h] % c->n_rows;
                    if (memcmp(out_tok + (size_t)h * Q4_ENGRAM_P4K_ROW_DIM,
                               c->ref_table + rid * Q4_ENGRAM_P4K_ROW_DIM,
                               Q4_ENGRAM_P4K_ROW_DIM * sizeof(float)) != 0) {
                        atomic_fetch_add_explicit(&c->corrupt, 1ULL, memory_order_relaxed);
                    }
                }
                atomic_fetch_add_explicit(&c->ops, Q4_PLE_TOTAL_HEADS, memory_order_relaxed);
            }
        } else {
            /* Lock-free async lookahead pool (`q4_engram_async_t`) probing shared live PLE LRU */
            int32_t t_m2 = (int32_t)(xorshift64(&rng) % 4096ULL);
            int32_t t_m1 = (int32_t)(xorshift64(&rng) % 4096ULL);
            int32_t t0   = (int32_t)(xorshift64(&rng) % 4096ULL);
            uint64_t exp_r[Q4_PLE_TOTAL_HEADS];
            q4_engram_hash_token(c->eg, t_m2, t_m1, t0, exp_r);
            uint64_t tk = 0ULL;
            int src = q4_engram_async_submit_speculative(c->ea, t_m2, t_m1, &t0, 1u, &tk);
            if (src == Q4_ENGRAM_ASYNC_OK) {
                if (q4_engram_async_collect(c->ea, tk, out_tok, Q4_PLE_TOTAL_DIM) == Q4_ENGRAM_ASYNC_OK) {
                    for (uint32_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
                        uint64_t rid = exp_r[h] % c->n_rows;
                        if (memcmp(out_tok + (size_t)h * Q4_ENGRAM_P4K_ROW_DIM,
                                   c->ref_table + rid * Q4_ENGRAM_P4K_ROW_DIM,
                                   Q4_ENGRAM_P4K_ROW_DIM * sizeof(float)) != 0) {
                            atomic_fetch_add_explicit(&c->corrupt, 1ULL, memory_order_relaxed);
                        }
                    }
                    atomic_fetch_add_explicit(&c->ops, Q4_PLE_TOTAL_HEADS, memory_order_relaxed);
                } else {
                    atomic_fetch_add_explicit(&c->corrupt, 1ULL, memory_order_relaxed);
                }
            }
        }
    }
    return NULL;
}

static bool test10_live_concurrent_tsan_stress(void) {
    char p_q4[160], p_ws[160];
    snprintf(p_q4, sizeof(p_q4), "/tmp/test_live_tsan_%d.q4e2", (int)getpid());
    snprintf(p_ws, sizeof(p_ws), "/tmp/test_live_tsan_%d.q4ws", (int)getpid());

    /* 16,000 Q4_LLOYD rows (> 14,168-row 1 MiB Q4 LRU cap -> forces continuous 8-way eviction!) */
    const uint64_t n_rows = 16000ULL;
    bool ok = true;
    float             *ref_table = NULL;
    q4_engram_ctx_t   *eg        = NULL;
    q4_engram_async_t *ea        = NULL;

    q4_engram_q4e2_header_t hdr;
    CHECK_GOTO(write_synthetic_q4e2_file(p_q4, Q4_QT_ENGRAM_P4K_Q4_LLOYD, n_rows, true, &hdr), cleanup,
               "write 16000-row Q4E2 failed");

    uint32_t ws_ids[512];
    for (uint32_t i = 0u; i < 512u; i++) ws_ids[i] = i * 29u;
    CHECK_GOTO(q4_warmseed_v1_write_file(p_ws, ws_ids, 512u) == Q4_HOTPIN_OK, cleanup, "write tsan Q4WS failed");

    /* Compute exact ground-truth FP32 table once */
    ref_table = (float *)malloc((size_t)n_rows * Q4_ENGRAM_P4K_ROW_DIM * sizeof(float));
    CHECK_GOTO(ref_table != NULL, cleanup, "oom");
    for (uint64_t r = 0ULL; r < n_rows; r++) {
        uint8_t raw[Q4_ENGRAM_P4K_Q4_ROW_BYTES];
        uint16_t sc = 0u;
        synth_q4e2_row_pattern(r, Q4_ENGRAM_P4K_Q4_ROW_BYTES, raw, &sc);
        CHECK_GOTO(q4_hotpin_dequant_row(Q4_QT_ENGRAM_P4K_Q4_LLOYD, raw, sc, hdr.lut16,
                                         ref_table + r * Q4_ENGRAM_P4K_ROW_DIM) == Q4_HOTPIN_OK, cleanup,
                   "ref dequant failed");
    }

    eg = q4_engram_open(p_q4, 4);
    CHECK_GOTO(eg != NULL && q4_engram_set_cache_mb(eg, 1u) == 0, cleanup, "open+1MiB failed");
    CHECK_GOTO(q4_engram_load_warmseed_file(eg, p_ws) == 512, cleanup, "initial tsan warmseed failed");

    q4_engram_async_cfg_t acfg;
    q4_engram_async_cfg_default(&acfg);
    acfg.ring_slots  = 16u;
    acfg.num_workers = 2u;
    ea = q4_engram_async_create(eg, &acfg);
    CHECK_GOTO(ea != NULL, cleanup, "q4_engram_async_create failed");

    live_tsan_ctx_t lctx;
    lctx.eg        = eg;
    lctx.ea        = ea;
    lctx.ref_table = ref_table;
    lctx.n_rows    = n_rows;
    lctx.ws_path   = p_ws;
    atomic_init(&lctx.stop, 0);
    atomic_init(&lctx.ops, 0ULL);
    atomic_init(&lctx.corrupt, 0ULL);

    pthread_t th[8];
    live_tsan_arg_t args[8];
    int created = 0;
    for (int t = 0; t < 8; t++) {
        args[t].ctx = &lctx;
        args[t].tid = t;
        if (pthread_create(&th[t], NULL, live_tsan_worker, &args[t]) != 0) {
            atomic_store_explicit(&lctx.stop, 1, memory_order_release);
            for (int j = 0; j < created; j++) pthread_join(th[j], NULL);
            CHECK_GOTO(false, cleanup, "pthread_create failed");
        }
        created++;
    }
    /* Wait for mutator thread (tid=7) to finish all 16 shrink/regrow/warmseed cycles */
    pthread_join(th[7], NULL);
    atomic_store_explicit(&lctx.stop, 1, memory_order_release);
    for (int t = 0; t < 7; t++) {
        pthread_join(th[t], NULL);
    }

    const uint64_t total_ops = atomic_load(&lctx.ops);
    const uint64_t corrupt   = atomic_load(&lctx.corrupt);
    q4_engram_lru_stats_t lst;
    q4_engram_get_lru_stats(eg, &lst);
    CHECK_GOTO(corrupt == 0ULL && total_ops > 1000ULL, cleanup,
               "live TSan stress failed: ops=%llu corrupt=%llu",
               (unsigned long long)total_ops, (unsigned long long)corrupt);

    printf("[PASS] test10_live_concurrent_tsan_stress: 7 readers (sync+prefetch+async) + 1 shrink/regrow/warmseed "
           "mutator across 16K rows in 1 MiB LRU -> ops=%llu corrupt=0 hits=%llu misses=%llu\n",
           (unsigned long long)total_ops, (unsigned long long)lst.hits, (unsigned long long)lst.misses);

cleanup:
    if (ea) q4_engram_async_destroy(ea);
    if (eg) q4_engram_close(eg);
    free(ref_table);
    unlink(p_ws);
    unlink(p_q4);
    return ok;
}
#endif /* !Q4_HOTPIN_STANDALONE_ONLY */

/* =========================================================================
 * Main Entry Point
 * ========================================================================= */

static void run_test(const char *name, bool (*fn)(void)) {
    if (fn()) {
        g_tests_passed++;
    } else {
        fprintf(stderr, ">>> FAILED: %s\n", name);
    }
}

int main(int argc, char **argv) {
    const char *real_q4e2 = getenv("Q4_ENGRAM_HOTPIN_REAL_Q4E2");
    const char *real_q4rm = getenv("Q4_ENGRAM_HOTPIN_REAL_Q4RM");

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--real-q4e2") == 0 && i + 1 < argc) {
            real_q4e2 = argv[++i];
        } else if (strcmp(argv[i], "--real-q4rm") == 0 && i + 1 < argc) {
            real_q4rm = argv[++i];
        }
    }

    run_test("test1_exact_primitives",            test1_exact_primitives);
    run_test("test2_ple_lru_0ulp_and_capacity",   test2_ple_lru_0ulp_and_capacity);
    run_test("test3_ple_lru_latency_and_replay",  test3_ple_lru_latency_and_replay);
    run_test("test4_ple_lru_shrink_and_tsan",     test4_ple_lru_shrink_and_tsan);
    run_test("test5_embed_hotpin_0ulp_shrink_tsan", test5_embed_hotpin_0ulp_shrink_tsan);
    run_test("test6_fuzz_5000_iters",             test6_fuzz_5000_iters);
    if (test7_real_data_parity(real_q4e2, real_q4rm)) {
        g_tests_passed++;
    } else {
        fprintf(stderr, ">>> FAILED: test7_real_data_parity\n");
    }
    run_test("test8_q4ws_warmseed_fail_closed",   test8_q4ws_warmseed_fail_closed);
#ifndef Q4_HOTPIN_STANDALONE_ONLY
    run_test("test9_live_engram_ufs_async_and_v7_2plane", test9_live_engram_ufs_async_and_v7_2plane);
    run_test("test10_live_concurrent_tsan_stress",        test10_live_concurrent_tsan_stress);
#endif

    printf("SUMMARY: %d passed, %d failed\n", g_tests_passed, g_tests_failed);
    return (g_tests_failed == 0) ? 0 : 1;
}
