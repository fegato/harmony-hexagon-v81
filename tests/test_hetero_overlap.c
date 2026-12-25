/* SPDX-License-Identifier: Apache-2.0 */
/*
 * test_hetero_overlap.c - Comprehensive C11 + TSan + ASan/LSan/UBSan verification
 *                         suite for Harmony Moonshot Zero-Contention CPU<->NPU
 *                         Async Overlap:
 *
 *   1. Pure ARMv8.0 base NEON / 0-ULP non-FTZ IEEE-754 dequantizers across all
 *      65,536 FP16 bit patterns, Q4E2 (I8, Q4_SYM, Q4_LLOYD) and Q4E1 (Q8_0,
 *      Q4_0, HVX_Q8_G64, BF16, F16, F32, IQ4_NL, FP8_E4M3).
 *   2. Batched `preadv()` contiguous & small-gap 4 KiB super-page coalescing.
 *   3. Lock-free bounded async Engram PLE lookahead (`q4_engram_async_t`):
 *      0-ULP parity vs synchronous `engram_ufs.c`, DSP overlap stall hiding,
 *      speculative prefix collect, cancel/recycle, cache coherence, PAGE_CRC32
 *      fail-closed corruption handling, and inline work-steal (`num_workers=0`).
 *   4. Multi-threaded concurrent stress on `q4_engram_async_t` and
 *      `q4_hetero_token_pipe_t` + `q4_hetero_sample_and_overlap()` (0 TSan races).
 *   5. 100% bit-exact tokenizer & Arabic/Bidi/Code/Tool/Emoji streaming UTF-8
 *      detokenizer parity (incl. small-piece vs heap BPE tie-breaking, per-call
 *      piece cache, single-pass chat templates, multi-thread const-tok safety,
 *      and malformed UTF-8 U+FFFD edge cases).
 */
#define _GNU_SOURCE
#include "q4_engram_async.h"
#include "q4_runtime.h"

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;
static pthread_mutex_t g_chk_mu = PTHREAD_MUTEX_INITIALIZER;

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        pthread_mutex_lock(&g_chk_mu);                                            \
        if (cond) {                                                               \
            g_pass++;                                                             \
        } else {                                                                  \
            g_fail++;                                                             \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
        }                                                                         \
        pthread_mutex_unlock(&g_chk_mu);                                          \
    } while (0)

/* ---- Local IEEE-802.3 CRC32 & Q4E2 Synthesizer (zero external fixture deps) ---- */
static uint32_t test_crc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        c ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
    }
    return c ^ 0xFFFFFFFFu;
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

static float ref_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp5 = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (mant << 13);
    } else if (exp5 == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            float mag = ldexpf((float)mant, -24);
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static const float kTestLut16[16] = {
    -2.732596f, -2.069017f, -1.618049f, -1.256151f,
    -0.942341f, -0.656756f, -0.388055f, -0.128397f,
     0.128397f,  0.388055f,  0.656756f,  0.942341f,
     1.256151f,  1.618049f,  2.069017f,  2.732596f
};

static int synth_q4e2_file(const char *path, uint32_t qtype, uint64_t n_pages,
                           bool with_page_crc32, uint8_t **out_pages) {
    const bool is_i8 = (qtype == Q4_QT_ENGRAM_P4K_I8);
    const uint32_t rpp = is_i8 ? Q4_ENGRAM_P4K_I8_ROWS : Q4_ENGRAM_P4K_Q4_ROWS;
    const uint32_t rb  = is_i8 ? Q4_ENGRAM_P4K_I8_ROW_BYTES : Q4_ENGRAM_P4K_Q4_ROW_BYTES;
    const uint64_t n_rows = n_pages * (uint64_t)rpp;

    q4_engram_q4e2_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic               = Q4_MAGIC_ENGRAM_P4K;
    hdr.version             = Q4_ENGRAM_P4K_VERSION;
    hdr.header_bytes        = sizeof(hdr);
    hdr.flags               = with_page_crc32 ? Q4_ENGRAM_Q4E2_FLAG_PAGE_CRC32 : 0u;
    hdr.qtype               = qtype;
    hdr.data_offset         = 4096ULL;
    hdr.payload_bytes       = n_pages * 4096ULL;
    hdr.total_file_bytes    = hdr.data_offset + hdr.payload_bytes;
    hdr.n_rows_active       = n_rows;
    hdr.n_rows_padded       = n_rows;
    hdr.row_dim             = Q4_ENGRAM_P4K_ROW_DIM;
    hdr.row_bytes           = rb;
    hdr.rows_per_page       = rpp;
    hdr.layer_id            = Q4_PLE_LAYER_ID;
    hdr.max_ngram           = Q4_PLE_MAX_NGRAM;
    hdr.heads_per_ngram     = Q4_PLE_HEADS_PER_NGRAM;
    hdr.eos_token_id        = Q4_TOK_ENDOFTEXT;
    hdr.image_token_id      = Q4_TOK_IMAGE_PAD;
    hdr.page_bytes          = 4096u;
    hdr.n_pages             = n_pages;
    hdr.data_region_offset  = 0u;
    hdr.data_region_bytes   = 3968u;
    hdr.scale_region_offset = 3968u;
    hdr.scale_region_bytes  = is_i8 ? Q4_ENGRAM_P4K_I8_SCALE_BYTES : Q4_ENGRAM_P4K_Q4_SCALE_BYTES;
    hdr.trailer_offset      = is_i8 ? Q4_ENGRAM_P4K_I8_TRAILER_OFFSET : Q4_ENGRAM_P4K_Q4_TRAILER_OFFSET;
    hdr.trailer_bytes       = is_i8 ? Q4_ENGRAM_P4K_I8_TRAILER_BYTES : Q4_ENGRAM_P4K_Q4_TRAILER_BYTES;
    hdr.quant_flags         = Q4_ENGRAM_P4K_QFLAG_SUBNORMAL_OK;
    if (qtype == Q4_QT_ENGRAM_P4K_Q4_LLOYD) {
        memcpy(hdr.lut16, kTestLut16, sizeof(kTestLut16));
    }
    hdr.header_crc32 = 0u;
    hdr.header_crc32 = test_crc32(&hdr, sizeof(hdr));

    uint8_t *pages = (uint8_t *)calloc((size_t)n_pages, 4096u);
    if (!pages) return -1;

    static const uint16_t kScales[8] = {
        0x3C00u, /* 1.0 */
        0x3800u, /* 0.5 */
        0x3400u, /* 0.25 */
        0x0001u, /* 2^-24 min subnormal */
        0x03FFu, /* max subnormal */
        0x0400u, /* min normal */
        0xBC00u, /* -1.0 */
        0x8000u  /* -0.0 */
    };

    for (uint64_t pg = 0ULL; pg < n_pages; pg++) {
        uint8_t *p = pages + (size_t)pg * 4096u;
        for (uint32_t sl = 0u; sl < rpp; sl++) {
            uint64_t r = pg * (uint64_t)rpp + (uint64_t)sl;
            uint8_t *rp = p + (size_t)sl * (size_t)rb;
            for (uint32_t j = 0u; j < rb; j++) {
                rp[j] = (uint8_t)((r * 37ULL + (uint64_t)j * 13ULL + 7ULL) & 0xFFu);
            }
            uint16_t sc = kScales[(r + pg) & 7u];
            wr_u16_le(p + 3968u + ((size_t)sl << 1), sc);
        }
        if (with_page_crc32) {
            uint32_t crc = test_crc32(p, 4092u);
            wr_u32_le(p + 4092u, crc);
        }
    }

    FILE *f = fopen(path, "wb");
    if (!f) { free(pages); return -1; }
    bool ok = (fwrite(&hdr, 1, sizeof(hdr), f) == sizeof(hdr)) &&
              (fwrite(pages, 1, (size_t)n_pages * 4096u, f) == (size_t)n_pages * 4096u);
    fclose(f);
    if (!ok) { free(pages); return -1; }
    if (out_pages) *out_pages = pages;
    else free(pages);
    return 0;
}

static int synth_q4e1_bf16_file(const char *path, uint32_t n_rows) {
    q4_engram_header_t h;
    memset(&h, 0, sizeof(h));
    h.magic            = Q4_MAGIC_ENGRAM;
    h.version          = Q4_FORMAT_VERSION;
    h.header_bytes     = sizeof(h);
    h.qtype            = Q4_QT_BF16;
    h.data_offset      = 4096u;
    h.n_rows_active    = n_rows;
    h.n_rows_padded    = n_rows;
    h.row_dim          = 128u;
    h.row_bytes        = 256u;
    h.rows_per_page    = 16u;
    h.payload_bytes    = (uint64_t)n_rows * 256ULL;
    h.total_file_bytes = h.data_offset + h.payload_bytes;
    h.layer_id         = Q4_PLE_LAYER_ID;
    h.max_ngram        = Q4_PLE_MAX_NGRAM;
    h.heads_per_ngram  = Q4_PLE_HEADS_PER_NGRAM;
    h.eos_token_id     = Q4_TOK_ENDOFTEXT;

    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    bool ok = (fwrite(&h, 1, sizeof(h), f) == sizeof(h));
    uint16_t row[128];
    for (uint32_t r = 0u; r < n_rows && ok; r++) {
        for (uint32_t d = 0u; d < 128u; d++) {
            float v = (float)((int)((r * 17u + d * 3u) % 61u) - 30) * 0.125f;
            uint32_t u = 0u;
            memcpy(&u, &v, sizeof(u));
            row[d] = (uint16_t)(u >> 16);
        }
        if (fwrite(row, sizeof(uint16_t), 128u, f) != 128u) ok = false;
    }
    fclose(f);
    return ok ? 0 : -1;
}

/* ---- Test 1: Exhaustive FP16 & 0-ULP NEON Flat/Super-Page Dequantizers ---- */
static void test_neon_dequant_0ulp(void) {
    /* 1a. Exhaustive 65,536/65,536 IEEE-754 binary16 -> binary32 non-FTZ check */
    bool all_f16_exact = true;
    for (uint32_t h = 0u; h < 65536u; h++) {
        float got = q4_engram_fp16_to_fp32_exact((uint16_t)h);
        float ref = ref_fp16_to_fp32((uint16_t)h);
        uint32_t ug = 0u, ur = 0u;
        memcpy(&ug, &got, 4u);
        memcpy(&ur, &ref, 4u);
        if (ug != ur) {
            all_f16_exact = false;
            break;
        }
    }
    CHECK(all_f16_exact, "q4_engram_fp16_to_fp32_exact is 0-ULP bit-exact on all 65,536 FP16 values (incl. 2,046 subnormals & -0.0)");

    /* 1b. Q4E2 I8, Q4_SYM, Q4_LLOYD across edge FP16 scales */
    static const uint16_t kEdgeScales[10] = {
        0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x03FFu,
        0x0400u, 0x3C00u, 0xBC00u, 0x4200u, 0x7BFFu
    };
    int8_t  i8_row[128];
    uint8_t q4_row[64];
    for (uint32_t i = 0u; i < 128u; i++) i8_row[i] = (int8_t)((int)i - 64);
    for (uint32_t j = 0u; j < 64u; j++) {
        uint8_t lo = (uint8_t)((j * 5u + 1u) & 0x0Fu);
        uint8_t hi = (uint8_t)((15u - ((j * 3u + 2u) & 0x0Fu)) & 0x0Fu);
        q4_row[j] = (uint8_t)(lo | (hi << 4));
    }

    bool i8_ok = true, sym_ok = true, lloyd_ok = true;
    for (size_t si = 0u; si < 10u; si++) {
        uint16_t sc16 = kEdgeScales[si];
        float sc = ref_fp16_to_fp32(sc16);
        float got[128], ref[128];

        q4_engram_dequant_p4k_i8_neon(i8_row, sc16, got);
        for (uint32_t i = 0u; i < 128u; i++) ref[i] = (float)i8_row[i] * sc;
        if (memcmp(got, ref, sizeof(ref)) != 0) i8_ok = false;

        q4_engram_dequant_p4k_q4_sym_neon(q4_row, sc16, got);
        for (uint32_t j = 0u; j < 64u; j++) {
            ref[2u * j]      = (float)(2 * (int)(q4_row[j] & 0x0Fu) - 15) * sc;
            ref[2u * j + 1u] = (float)(2 * (int)(q4_row[j] >> 4) - 15) * sc;
        }
        if (memcmp(got, ref, sizeof(ref)) != 0) sym_ok = false;

        q4_engram_dequant_p4k_q4_lloyd_neon(q4_row, sc16, kTestLut16, got);
        for (uint32_t j = 0u; j < 64u; j++) {
            ref[2u * j]      = kTestLut16[q4_row[j] & 0x0Fu] * sc;
            ref[2u * j + 1u] = kTestLut16[q4_row[j] >> 4] * sc;
        }
        if (memcmp(got, ref, sizeof(ref)) != 0) lloyd_ok = false;
    }
    CHECK(i8_ok,    "q4_engram_dequant_p4k_i8_neon 0-ULP bit-exact across edge/subnormal/signed scales");
    CHECK(sym_ok,   "q4_engram_dequant_p4k_q4_sym_neon 0-ULP bit-exact across edge/subnormal/signed scales");
    CHECK(lloyd_ok, "q4_engram_dequant_p4k_q4_lloyd_neon 0-ULP bit-exact across edge/subnormal/signed scales");

    /* 1c. Q8_0, Q4_0, HVX_Q8_G64, and flat-batch dequant 0-ULP parity */
    uint8_t q8_buf[4u * 34u], q4_buf[4u * 18u], g64_buf[2u * 66u];
    for (uint32_t b = 0u; b < 4u; b++) {
        wr_u16_le(q8_buf + b * 34u, kEdgeScales[b + 2u]);
        for (int j = 0; j < 32; j++) q8_buf[b * 34u + 2u + (uint32_t)j] = (uint8_t)(int8_t)(j * 3 - 48);
        wr_u16_le(q4_buf + b * 18u, kEdgeScales[b + 2u]);
        for (int j = 0; j < 16; j++) q4_buf[b * 18u + 2u + (uint32_t)j] = (uint8_t)((j & 0xFu) | (((15 - j) & 0xFu) << 4));
    }
    for (uint32_t b = 0u; b < 2u; b++) {
        wr_u16_le(g64_buf + b * 66u, kEdgeScales[b + 4u]);
        for (int j = 0; j < 64; j++) g64_buf[b * 66u + 2u + (uint32_t)j] = (uint8_t)(int8_t)(j * 2 - 64);
    }

    float g_q8[128], r_q8[128], g_q4[128], r_q4[128], g_g64[128], r_g64[128];
    q4_engram_dequant_q8_0_neon(q8_buf, 128u, g_q8);
    for (uint32_t b = 0u; b < 4u; b++) {
        float d = ref_fp16_to_fp32(kEdgeScales[b + 2u]);
        for (int j = 0; j < 32; j++) r_q8[b * 32u + (uint32_t)j] = d * (float)(int8_t)q8_buf[b * 34u + 2u + (uint32_t)j];
    }
    CHECK(memcmp(g_q8, r_q8, sizeof(r_q8)) == 0, "q4_engram_dequant_q8_0_neon 0-ULP bit-exact");

    q4_engram_dequant_q4_0_neon(q4_buf, 128u, g_q4);
    for (uint32_t b = 0u; b < 4u; b++) {
        float d = ref_fp16_to_fp32(kEdgeScales[b + 2u]);
        for (int j = 0; j < 16; j++) {
            uint8_t v = q4_buf[b * 18u + 2u + (uint32_t)j];
            r_q4[b * 32u + (uint32_t)j]       = d * (float)((int)(v & 0x0Fu) - 8);
            r_q4[b * 32u + (uint32_t)j + 16u] = d * (float)((int)(v >> 4) - 8);
        }
    }
    CHECK(memcmp(g_q4, r_q4, sizeof(r_q4)) == 0, "q4_engram_dequant_q4_0_neon 0-ULP bit-exact");

    q4_engram_dequant_hvx_q8_g64_neon(g64_buf, 128u, 0.0078125f, g_g64);
    for (uint32_t b = 0u; b < 2u; b++) {
        float d = ref_fp16_to_fp32(kEdgeScales[b + 4u]) * 0.0078125f;
        for (int j = 0; j < 64; j++) r_g64[b * 64u + (uint32_t)j] = d * (float)(int8_t)g64_buf[b * 66u + 2u + (uint32_t)j];
    }
    CHECK(memcmp(g_g64, r_g64, sizeof(r_g64)) == 0, "q4_engram_dequant_hvx_q8_g64_neon 0-ULP bit-exact");

    /* Flat batch dequant check (4 rows of Q4_SYM) */
    uint8_t batch_q4[4u * 64u];
    uint16_t batch_sc[4u] = { 0x3C00u, 0x0001u, 0xBC00u, 0x3800u };
    for (size_t r = 0u; r < 4u; r++) memcpy(batch_q4 + r * 64u, q4_row, 64u);
    float batch_got[4u * 128u];
    q4_engram_dequant_flat_rows_neon(batch_q4, 64u, batch_sc, 4u, Q4_QT_ENGRAM_P4K_Q4_SYM,
                                     128u, 1.0f, NULL, batch_got);
    bool flat_ok = true;
    for (size_t r = 0u; r < 4u; r++) {
        float exp[128];
        q4_engram_dequant_p4k_q4_sym_neon(q4_row, batch_sc[r], exp);
        if (memcmp(batch_got + r * 128u, exp, sizeof(exp)) != 0) flat_ok = false;
    }
    CHECK(flat_ok, "q4_engram_dequant_flat_rows_neon 4-row batch 0-ULP exact");
}

/* ---- Test 2: Batched preadv() Contiguous & Small-Gap 4 KiB Coalescing ---- */
static void test_preadv_page_coalescing(void) {
    char p_file[160];
    snprintf(p_file, sizeof(p_file), "/tmp/q4_test_ho_preadv_%ld.q4e2", (long)getpid());
    uint8_t *ref_pages = NULL;
    CHECK(synth_q4e2_file(p_file, Q4_QT_ENGRAM_P4K_Q4_LLOYD, 48ULL, true, &ref_pages) == 0,
          "synthesized 48-page Q4E2 Q4_LLOYD file for preadv coalescing");
    if (!ref_pages) return;

    q4_engram_ctx_t *eg = q4_engram_open(p_file, 2);
    q4_engram_io_desc_t io;
    CHECK(eg != NULL && q4_engram_get_io_desc(eg, &io) && io.fd >= 0 && io.is_q4e2,
          "q4_engram_get_io_desc returns valid Q4E2 descriptor");

    void *buf_mem = NULL, *gap_mem = NULL;
    size_t palign = q4_page_align_bytes();
    if (palign < 4096u) palign = 4096u;
    CHECK(posix_memalign(&buf_mem, palign, 16u * 4096u) == 0 &&
          posix_memalign(&gap_mem, palign, 16u * 4096u) == 0,
          "allocate 4K-aligned preadv page & gap buffers");

    if (eg && buf_mem && gap_mem) {
        uint8_t *page_bufs[16];
        for (int i = 0; i < 16; i++) page_bufs[i] = (uint8_t *)buf_mem + (size_t)i * 4096u;

        /* 2a. Strictly contiguous 8-page run -> 1 syscall, 7 coalesced, 0 gap */
        const uint64_t p_contig[8] = { 4, 5, 6, 7, 8, 9, 10, 11 };
        q4_engram_preadv_stats_t st;
        int rc = q4_engram_preadv_pages(io.fd, io.o_direct, io.data_offset,
                                        p_contig, 8u, page_bufs,
                                        (uint8_t *)gap_mem, 16u * 4096u, 4u, 32u, &st);
        bool match_c = (rc == Q4_ENGRAM_ASYNC_OK);
        for (size_t i = 0u; i < 8u && match_c; i++) {
            if (memcmp(page_bufs[i], ref_pages + p_contig[i] * 4096ULL, 4096u) != 0) match_c = false;
        }
        CHECK(match_c && st.syscalls == 1ULL && st.pages_coalesced == 7ULL &&
              st.gap_pages_read == 0ULL && st.bytes_read == 8ULL * 4096ULL,
              "preadv coalesces 8 contiguous 4K pages into 1 syscall (0 gap, 100% byte-exact)");

        /* 2b. Small-gap run {0, 2, 5, 6, 9} (gaps 1, 2, 0, 2 <= 4) -> 1 syscall, 4 coalesced, 5 gap */
        const uint64_t p_gap[5] = { 0, 2, 5, 6, 9 };
        rc = q4_engram_preadv_pages(io.fd, io.o_direct, io.data_offset,
                                    p_gap, 5u, page_bufs,
                                    (uint8_t *)gap_mem, 16u * 4096u, 4u, 32u, &st);
        bool match_g = (rc == Q4_ENGRAM_ASYNC_OK);
        for (size_t i = 0u; i < 5u && match_g; i++) {
            if (memcmp(page_bufs[i], ref_pages + p_gap[i] * 4096ULL, 4096u) != 0) match_g = false;
        }
        CHECK(match_g && st.syscalls == 1ULL && st.pages_coalesced == 4ULL &&
              st.gap_pages_read == 5ULL && st.bytes_read == 10ULL * 4096ULL,
              "preadv coalesces small-gap 4K run {0,2,5,6,9} into 1 syscall (100% byte-exact)");

        /* 2c. Multi-cluster {0, 1, 20, 21, 22, 40} -> 3 syscalls, 3 coalesced */
        const uint64_t p_multi[6] = { 0, 1, 20, 21, 22, 40 };
        rc = q4_engram_preadv_pages(io.fd, io.o_direct, io.data_offset,
                                    p_multi, 6u, page_bufs,
                                    NULL, 0u, 4u, 32u, &st);
        bool match_m = (rc == Q4_ENGRAM_ASYNC_OK);
        for (size_t i = 0u; i < 6u && match_m; i++) {
            if (memcmp(page_bufs[i], ref_pages + p_multi[i] * 4096ULL, 4096u) != 0) match_m = false;
        }
        CHECK(match_m && st.syscalls == 3ULL && st.pages_coalesced == 3ULL && st.gap_pages_read == 0ULL,
              "preadv with NULL gap_scratch coalesces strictly contiguous runs into 3 syscalls (100% byte-exact)");

        /* 2d. Fail-closed invalid inputs */
        CHECK(q4_engram_preadv_pages(-1, false, 4096ULL, p_contig, 1u, page_bufs, NULL, 0u, 0u, 1u, &st) < 0 &&
              q4_engram_preadv_pages(io.fd, false, 123ULL, p_contig, 1u, page_bufs, NULL, 0u, 0u, 1u, &st) < 0,
              "preadv fails closed on invalid fd / unaligned data_offset");
    }

    free(buf_mem);
    free(gap_mem);
    q4_engram_close(eg);
    free(ref_pages);
    unlink(p_file);
}

/* ---- Test 3: Lock-Free Bounded Async Engram PLE Lookahead (0-ULP Parity & Overlap) ---- */
static void test_async_engram_lookahead(void) {
    const uint32_t qtypes[3] = {
        Q4_QT_ENGRAM_P4K_I8,
        Q4_QT_ENGRAM_P4K_Q4_LLOYD,
        Q4_QT_ENGRAM_P4K_Q4_SYM
    };
    const int32_t hist[12] = {
        760, 61445, (int32_t)Q4_TOK_ENDOFTEXT, 314,
        9338, (int32_t)Q4_TOK_IM_END, 369, 128001,
        760, 61445, 314, 9338
    };

    for (size_t qi = 0u; qi < 3u; qi++) {
        char p_file[160];
        snprintf(p_file, sizeof(p_file), "/tmp/q4_test_ho_async_qt%u_%ld.q4e2", qtypes[qi], (long)getpid());
        CHECK(synth_q4e2_file(p_file, qtypes[qi], 24ULL, true, NULL) == 0,
              "synthesized 24-page Q4E2 file for async overlap test");

        q4_engram_ctx_t *eg = q4_engram_open(p_file, 2);
        q4_engram_async_cfg_t cfg;
        q4_engram_async_cfg_default(&cfg);
        cfg.ring_slots = 8u;
        cfg.max_tokens_per_job = 16u;
        cfg.num_workers = 2u;
        q4_engram_async_t *ea = q4_engram_async_create(eg, &cfg);
        CHECK(eg != NULL && ea != NULL, "q4_engram_async_create succeeds on Q4E2");

        if (eg && ea) {
            /* 3a. 0-ULP parity vs synchronous q4_engram_prefetch_async + wait for K=1, K=4, K=12 */
            const size_t ks[3] = { 1u, 4u, 12u };
            bool all_0ulp = true;
            for (size_t ki = 0u; ki < 3u; ki++) {
                size_t k = ks[ki];
                float *ref_f32 = (float *)calloc(k * Q4_PLE_TOTAL_DIM, sizeof(float));
                float *got_f32 = (float *)calloc(k * Q4_PLE_TOTAL_DIM, sizeof(float));
                int sync_jid = q4_engram_prefetch_async(eg, hist, 12u, 0u, k, ref_f32, NULL);
                int sync_rc  = q4_engram_wait(eg, sync_jid);

                uint64_t tk = 0ULL;
                int sub_rc = q4_engram_async_submit_tokens(ea, hist, 12u, 0u, k, &tk);
                /* Simulate Hexagon DSP executing Layers 2..39 in parallel (~1 ms) */
                usleep(1000);
                int col_rc = q4_engram_async_collect(ea, tk, got_f32, k * Q4_PLE_TOTAL_DIM);
                if (sync_rc != 0 || sub_rc != Q4_ENGRAM_ASYNC_OK || col_rc != Q4_ENGRAM_ASYNC_OK ||
                    memcmp(ref_f32, got_f32, k * Q4_PLE_TOTAL_DIM * sizeof(float)) != 0) {
                    all_0ulp = false;
                }
                free(ref_f32);
                free(got_f32);
            }
            CHECK(all_0ulp, "q4_engram_async_submit_tokens + collect is 0-ULP bit-exact vs engram_ufs.c (K=1,4,12)");

            /* 3b. Speculative draft submit + prefix-matched collect (K_draft=8 -> K_acc=3) */
            int32_t draft[8] = { 314, 9338, 369, 128001, 760, 42, 77, 99 };
            uint64_t dtk = 0ULL;
            CHECK(q4_engram_async_submit_speculative(ea, 760, 61445, draft, 8u, &dtk) == Q4_ENGRAM_ASYNC_OK && dtk > 0ULL,
                  "q4_engram_async_submit_speculative queues 8 draft tokens");
            float *pref_got = (float *)calloc(3u * Q4_PLE_TOTAL_DIM, sizeof(float));
            float *pref_ref = (float *)calloc(3u * Q4_PLE_TOTAL_DIM, sizeof(float));
            int32_t full_w[5] = { 760, 61445, 314, 9338, 369 };
            int rj = q4_engram_prefetch_async(eg, full_w, 5u, 2u, 3u, pref_ref, NULL);
            CHECK(q4_engram_wait(eg, rj) == 0, "sync reference for prefix check succeeds");
            int prc = q4_engram_async_collect_prefix(ea, 760, 61445, draft, 3u, pref_got, 3u * Q4_PLE_TOTAL_DIM);
            CHECK(prc == 1 && memcmp(pref_got, pref_ref, 3u * Q4_PLE_TOTAL_DIM * sizeof(float)) == 0,
                  "q4_engram_async_collect_prefix hits K_acc=3 prefix of K_draft=8 with 0-ULP exactness");
            /* Second collect_prefix with same tokens must miss (slot already consumed!) */
            CHECK(q4_engram_async_collect_prefix(ea, 760, 61445, draft, 3u, pref_got, 3u * Q4_PLE_TOTAL_DIM) == 0,
                  "q4_engram_async_collect_prefix cleanly misses after slot consumption");
            free(pref_got);
            free(pref_ref);

            /* 3c. Cancel & full-ring recycle + cache coherence */
            uint64_t ctks[8];
            for (int c = 0; c < 8; c++) {
                CHECK(q4_engram_async_submit_speculative(ea, c, c + 1, draft, 4u, &ctks[c]) == Q4_ENGRAM_ASYNC_OK,
                      "fill all 8 ring slots");
            }
            uint64_t overflow_tk = 0ULL;
            CHECK(q4_engram_async_submit_speculative(ea, 99, 100, draft, 2u, &overflow_tk) == Q4_ENGRAM_ASYNC_ERR_FULL,
                  "bounded ring returns ERR_FULL when all 8 slots occupied (0 unbounded heap growth)");
            q4_engram_async_cancel_all(ea);
            /* Give workers a moment to drain any RUNNING_CANCEL slots */
            usleep(2000);
            uint64_t after_tk = 0ULL;
            float after_out[Q4_PLE_TOTAL_DIM];
            CHECK(q4_engram_async_submit_speculative(ea, 760, 61445, draft, 1u, &after_tk) == Q4_ENGRAM_ASYNC_OK &&
                  q4_engram_async_collect(ea, after_tk, after_out, Q4_PLE_TOTAL_DIM) == Q4_ENGRAM_ASYNC_OK,
                  "ring slots recycle cleanly after cancel_all");

            /* 3d. Cache integration with engram_ufs.c 8-way LRU cache */
            CHECK(q4_engram_set_cache_mb(eg, 4u) == 0, "enable 4 MiB Q4E2 8-way cache");
            q4_engram_async_reset_stats(ea);
            uint64_t tk1 = 0ULL, tk2 = 0ULL;
            float out1[Q4_PLE_TOTAL_DIM], out2[Q4_PLE_TOTAL_DIM];
            CHECK(q4_engram_async_submit_speculative(ea, 760, 61445, draft, 1u, &tk1) == Q4_ENGRAM_ASYNC_OK &&
                  q4_engram_async_collect(ea, tk1, out1, Q4_PLE_TOTAL_DIM) == Q4_ENGRAM_ASYNC_OK,
                  "cache cold-fill via async worker");
            q4_engram_async_stats_t s1, s2;
            q4_engram_async_get_stats(ea, &s1);
            CHECK(q4_engram_async_submit_speculative(ea, 760, 61445, draft, 1u, &tk2) == Q4_ENGRAM_ASYNC_OK &&
                  q4_engram_async_collect(ea, tk2, out2, Q4_PLE_TOTAL_DIM) == Q4_ENGRAM_ASYNC_OK,
                  "cache warm-hit via async worker");
            q4_engram_async_get_stats(ea, &s2);
            CHECK(memcmp(out1, out2, sizeof(out1)) == 0 &&
                  s2.cache_hits > s1.cache_hits &&
                  s2.bytes_read == s1.bytes_read &&
                  s2.bounded_ram_bytes > 0u,
                  "warm async pass hits shared engram_ufs cache with 0 extra UFS bytes and 0-ULP parity");
        }

        q4_engram_async_destroy(ea);
        q4_engram_close(eg);
        unlink(p_file);
    }

    /* 3e. Legacy Q4E1 BF16 0-ULP parity + inline work-steal (num_workers=0) */
    {
        char p_bf16[160];
        snprintf(p_bf16, sizeof(p_bf16), "/tmp/q4_test_ho_bf16_%ld.q4e", (long)getpid());
        CHECK(synth_q4e1_bf16_file(p_bf16, 256u) == 0, "synthesized Q4E1 BF16 file");
        q4_engram_ctx_t *eg = q4_engram_open(p_bf16, 2);
        q4_engram_async_cfg_t cfg;
        q4_engram_async_cfg_default(&cfg);
        cfg.num_workers = 0u; /* pure inline steal mode */
        q4_engram_async_t *ea = q4_engram_async_create(eg, &cfg);
        if (eg && ea) {
            float ref[2u * Q4_PLE_TOTAL_DIM], got[2u * Q4_PLE_TOTAL_DIM];
            int jid = q4_engram_prefetch_async(eg, hist, 12u, 2u, 2u, ref, NULL);
            uint64_t tk = 0ULL;
            CHECK(q4_engram_wait(eg, jid) == 0 &&
                  q4_engram_async_submit_tokens(ea, hist, 12u, 2u, 2u, &tk) == Q4_ENGRAM_ASYNC_OK &&
                  q4_engram_async_collect(ea, tk, got, 2u * Q4_PLE_TOTAL_DIM) == Q4_ENGRAM_ASYNC_OK &&
                  memcmp(ref, got, sizeof(ref)) == 0,
                  "Q4E1 BF16 inline-steal (num_workers=0) matches synchronous engram_ufs 0-ULP");
            q4_engram_async_stats_t st;
            q4_engram_async_get_stats(ea, &st);
            CHECK(st.inline_stolen_jobs == 1ULL, "inline_stolen_jobs telemetry recorded");
        }
        q4_engram_async_destroy(ea);
        q4_engram_close(eg);
        unlink(p_bf16);
    }

    /* 3f. Fail-closed PAGE_CRC32 corruption detection in async worker */
    {
        char p_corrupt[160];
        snprintf(p_corrupt, sizeof(p_corrupt), "/tmp/q4_test_ho_crc_%ld.q4e2", (long)getpid());
        CHECK(synth_q4e2_file(p_corrupt, Q4_QT_ENGRAM_P4K_I8, 4ULL, true, NULL) == 0,
              "synthesized 4-page Q4E2 file for CRC32 corruption test");
        FILE *f = fopen(p_corrupt, "r+b");
        if (f) {
            for (int pg = 0; pg < 4; pg++) {
                fseeko(f, (off_t)(4096ULL + (uint64_t)pg * 4096ULL + 19ULL), SEEK_SET);
                uint8_t bad = 0x5Au;
                fwrite(&bad, 1, 1, f);
            }
            fclose(f);
        }
        q4_engram_ctx_t *eg = q4_engram_open(p_corrupt, 2);
        q4_engram_async_t *ea = q4_engram_async_create(eg, NULL);
        if (eg && ea) {
            uint64_t tk = 0ULL;
            float out[Q4_PLE_TOTAL_DIM];
            int32_t tok = 760;
            CHECK(q4_engram_async_submit_speculative(ea, -1, -1, &tok, 1u, &tk) == Q4_ENGRAM_ASYNC_OK &&
                  q4_engram_async_collect(ea, tk, out, Q4_PLE_TOTAL_DIM) == Q4_ENGRAM_ASYNC_ERR_IO,
                  "q4_engram_async fails closed with ERR_IO on PAGE_CRC32 corruption");
        }
        q4_engram_async_destroy(ea);
        q4_engram_close(eg);
        unlink(p_corrupt);
    }
}

/* ---- Test 4: Multi-Thread Stress (TSan 0 Data Races) & Async Token Pipe ---- */
typedef struct mt_stress_arg {
    q4_engram_async_t *ea;
    q4_engram_ctx_t   *eg;
    int                tid;
    int                iters;
    int                mismatches;
} mt_stress_arg_t;

static void *mt_stress_thread(void *p) {
    mt_stress_arg_t *arg = (mt_stress_arg_t *)p;
    float got[4u * Q4_PLE_TOTAL_DIM];
    float ref[4u * Q4_PLE_TOTAL_DIM];

    for (int it = 0; it < arg->iters; it++) {
        int32_t win[6] = {
            100 + arg->tid * 17 + it,
            200 + arg->tid * 31 + it,
            300 + (it % 19),
            400 + (it % 23),
            500 + (it % 29),
            600 + (it % 37)
        };
        size_t k = (size_t)((it % 4) + 1);
        uint64_t tk = 0ULL;
        int rc = q4_engram_async_submit_speculative(arg->ea, win[0], win[1], win + 2, k, &tk);
        if (rc == Q4_ENGRAM_ASYNC_ERR_FULL) {
            usleep(50);
            continue;
        }
        if (rc != Q4_ENGRAM_ASYNC_OK) {
            arg->mismatches++;
            continue;
        }
        if ((it & 7) == 0) {
            /* Exercise concurrent cancel path */
            (void)q4_engram_async_cancel(arg->ea, tk);
            continue;
        }
        if ((it & 3) == 1) {
            /* Exercise try_collect polling before collect */
            int tr = q4_engram_async_try_collect(arg->ea, tk, got, k * Q4_PLE_TOTAL_DIM);
            if (tr == 0) {
                rc = q4_engram_async_collect(arg->ea, tk, got, k * Q4_PLE_TOTAL_DIM);
            } else {
                rc = (tr == 1) ? Q4_ENGRAM_ASYNC_OK : tr;
            }
        } else {
            rc = q4_engram_async_collect(arg->ea, tk, got, k * Q4_PLE_TOTAL_DIM);
        }
        if (rc != Q4_ENGRAM_ASYNC_OK) {
            arg->mismatches++;
            continue;
        }
        /* Verify 0-ULP parity on periodic samples against synchronous reader */
        if ((it & 15) == 3) {
            int jid = q4_engram_prefetch_async(arg->eg, win, 2u + k, 2u, k, ref, NULL);
            if (jid < 0 || q4_engram_wait(arg->eg, jid) != 0 ||
                memcmp(got, ref, k * Q4_PLE_TOTAL_DIM * sizeof(float)) != 0) {
                arg->mismatches++;
            }
        }
    }
    return NULL;
}

typedef struct pipe_acc {
    char   reason[8192];
    size_t rlen;
    char   content[8192];
    size_t clen;
} pipe_acc_t;

static void on_pipe_text(void *user, int kind, const char *utf8, size_t len) {
    pipe_acc_t *acc = (pipe_acc_t *)user;
    if (kind == 1 && acc->rlen + len < sizeof(acc->reason)) {
        memcpy(acc->reason + acc->rlen, utf8, len);
        acc->rlen += len;
        acc->reason[acc->rlen] = '\0';
    } else if (kind == 2 && acc->clen + len < sizeof(acc->content)) {
        memcpy(acc->content + acc->clen, utf8, len);
        acc->clen += len;
        acc->content[acc->clen] = '\0';
    }
}

static void test_mt_stress_and_token_pipe(void) {
    char p_file[160];
    snprintf(p_file, sizeof(p_file), "/tmp/q4_test_ho_mt_%ld.q4e2", (long)getpid());
    CHECK(synth_q4e2_file(p_file, Q4_QT_ENGRAM_P4K_Q4_LLOYD, 16ULL, true, NULL) == 0,
          "synthesized 16-page Q4E2 file for multi-thread stress");

    q4_engram_ctx_t *eg = q4_engram_open(p_file, 2);
    CHECK(eg != NULL && q4_engram_set_cache_mb(eg, 2u) == 0, "open & enable 2 MiB cache for MT stress");
    q4_engram_async_cfg_t cfg;
    q4_engram_async_cfg_default(&cfg);
    cfg.ring_slots = 16u;
    cfg.num_workers = 2u;
    q4_engram_async_t *ea = q4_engram_async_create(eg, &cfg);
    CHECK(ea != NULL, "create async worker pool for 4-thread TSan stress");

    if (eg && ea) {
        pthread_t th[4];
        mt_stress_arg_t args[4];
        for (int t = 0; t < 4; t++) {
            args[t].ea = ea;
            args[t].eg = eg;
            args[t].tid = t;
            args[t].iters = 120;
            args[t].mismatches = 0;
            CHECK(pthread_create(&th[t], NULL, mt_stress_thread, &args[t]) == 0, "spawn MT stress thread");
        }
        int total_mis = 0;
        for (int t = 0; t < 4; t++) {
            pthread_join(th[t], NULL);
            total_mis += args[t].mismatches;
        }
        CHECK(total_mis == 0, "4-thread concurrent submit/collect/try_collect/cancel stress: 0 mismatches & 0 races");

        /* Async Post-Decode Token Pipe + Sampler Overlap (Arabic + Tashkeel + ZWNJ + Bidi + Emoji + <tool_call>) */
        q4_tokenizer_t *tok = q4_tok_create_dummy(512u);
        CHECK(tok != NULL, "create dummy byte-level tokenizer for async pipe parity");
        if (tok) {
            const char *think_txt = "تَفْكِيرٌ بِالعَرَبِيَّةِ ٠١٢٣ + English";
            const char *ans_txt   = "النتيجة: مي\xE2\x80\x8Cخواهم \xE2\x80\x8Fمرحبا\xE2\x80\x8E 🚀";
            int32_t stream_ids[512];
            int32_t n_s = 0;
            n_s += q4_tok_encode(tok, think_txt, strlen(think_txt), false, stream_ids + n_s, 512 - n_s);
            stream_ids[n_s++] = q4_tok_special_id(tok, "</think>");
            n_s += q4_tok_encode(tok, ans_txt, strlen(ans_txt), false, stream_ids + n_s, 512 - n_s);
            stream_ids[n_s++] = q4_tok_special_id(tok, "<tool_call>");
            n_s += q4_tok_encode(tok, "{\"k\":1}", 7u, false, stream_ids + n_s, 512 - n_s);
            stream_ids[n_s++] = q4_tok_special_id(tok, "</tool_call>");

            /* Reference synchronous q4_think_stream_push */
            pipe_acc_t ref_acc, got_acc;
            memset(&ref_acc, 0, sizeof(ref_acc));
            memset(&got_acc, 0, sizeof(got_acc));
            q4_think_stream_t ref_ts;
            q4_think_stream_init(&ref_ts, tok, Q4_THINK_HIGH);
            for (int32_t i = 0; i < n_s; i++) {
                char buf[128]; size_t olen = 0u;
                int k = q4_think_stream_push(&ref_ts, tok, stream_ids[i], buf, sizeof(buf), &olen);
                if (k > 0 && olen > 0u) on_pipe_text(&ref_acc, k, buf, olen);
            }
            {
                char fr[64], fc[64]; size_t lr = 0u, lc = 0u;
                q4_think_stream_flush(&ref_ts, fr, sizeof(fr), &lr, fc, sizeof(fc), &lc);
                if (lr > 0u) on_pipe_text(&ref_acc, 1, fr, lr);
                if (lc > 0u) on_pipe_text(&ref_acc, 2, fc, lc);
            }

            /* Async overlapped q4_hetero_token_pipe_t */
            q4_hetero_pipe_cfg_t pcfg;
            q4_hetero_pipe_cfg_default(&pcfg);
            pcfg.ring_cap     = 16u; /* intentionally small to exercise ring backpressure too! */
            pcfg.think_effort = (int)Q4_THINK_HIGH;
            pcfg.on_text      = on_pipe_text;
            pcfg.on_text_user = &got_acc;
            q4_hetero_token_pipe_t *pipe = q4_hetero_pipe_create(tok, ea, &pcfg);
            CHECK(pipe != NULL, "q4_hetero_pipe_create succeeds");
            if (pipe) {
                for (int32_t i = 0; i < n_s; i++) {
                    int32_t tm2 = (i >= 2) ? stream_ids[i - 2] : -1;
                    int32_t tm1 = (i >= 1) ? stream_ids[i - 1] : -1;
                    bool fire_ple = (i == n_s - 1);
                    CHECK(q4_hetero_pipe_push_token(pipe, stream_ids[i], tm2, tm1, fire_ple) == Q4_ENGRAM_ASYNC_OK,
                          "push token to async hetero pipe");
                }
                CHECK(q4_hetero_pipe_flush(pipe) == Q4_ENGRAM_ASYNC_OK, "flush async hetero pipe");
                CHECK(ref_acc.rlen == got_acc.rlen && memcmp(ref_acc.reason, got_acc.reason, ref_acc.rlen) == 0 &&
                      ref_acc.clen == got_acc.clen && memcmp(ref_acc.content, got_acc.content, ref_acc.clen) == 0 &&
                      strcmp(got_acc.reason, think_txt) == 0 &&
                      strstr(got_acc.content, ans_txt) != NULL &&
                      strstr(got_acc.content, "<tool_call>{\"k\":1}</tool_call>") != NULL,
                      "async hetero token pipe matches sync Arabic+Tashkeel+ZWNJ+Bidi+Emoji+<tool_call> 100% byte-exact");

                uint64_t ptk = q4_hetero_pipe_last_ple_ticket(pipe);
                float ple_out[Q4_PLE_TOTAL_DIM];
                CHECK(ptk > 0ULL && q4_engram_async_collect(ea, ptk, ple_out, Q4_PLE_TOTAL_DIM) == Q4_ENGRAM_ASYNC_OK,
                      "PLE lookahead triggered asynchronously by hetero pipe collects cleanly");

                /* Verify q4_hetero_sample_and_overlap exact parity with q4_sample_token_masked */
                float logits[512];
                for (int i = 0; i < 512; i++) logits[i] = -5.0f + 0.01f * (float)i;
                logits[42] = 11.5f;
                logits[43] = 11.4f;
                logits[44] = 11.3f;
                q4_sample_params_t sp;
                q4_sample_params_default(&sp);
                sp.temperature = 0.8f;
                sp.top_k = 8;
                sp.top_p = 0.95f;
                q4_rng_t r1, r2;
                q4_rng_seed(&r1, 0xCAFEBABE12345678ULL);
                q4_rng_seed(&r2, 0xCAFEBABE12345678ULL);
                int32_t t_sync = q4_sample_token_masked(logits, 512u, NULL, &sp, NULL, 0u, &r1);
                uint64_t stk = 0ULL;
                int32_t t_ovl  = q4_hetero_sample_and_overlap(logits, 512u, NULL, &sp, NULL, 0u, &r2,
                                                              760, 61445, ea, &stk, pipe);
                float s_ple[Q4_PLE_TOTAL_DIM], s_ref[Q4_PLE_TOTAL_DIM];
                int32_t swin[3] = { 760, 61445, t_ovl };
                int sj = q4_engram_prefetch_async(eg, swin, 3u, 2u, 1u, s_ref, NULL);
                CHECK(t_sync == t_ovl && stk > 0ULL &&
                      q4_engram_wait(eg, sj) == 0 &&
                      q4_engram_async_collect(ea, stk, s_ple, Q4_PLE_TOTAL_DIM) == Q4_ENGRAM_ASYNC_OK &&
                      memcmp(s_ple, s_ref, sizeof(s_ref)) == 0,
                      "q4_hetero_sample_and_overlap: 100% identical sampled token + 0-ULP overlapped PLE");

                q4_hetero_pipe_destroy(pipe);
            }
            q4_tok_free(tok);
        }
    }

    q4_engram_async_destroy(ea);
    q4_engram_close(eg);
    unlink(p_file);
}

/* ---- Test 5: 100% Bit-Exact Tokenizer & Arabic/Bidi/Code/Tool/Emoji Streaming Detok ---- */
static void write_rich_test_q4t(const char *path, bool include_non_lt_special) {
    /* Vocab: 0..255 bytes + 12 BPE merged pieces (ASCII + Arabic UTF-8 + repeats) + special tokens */
    const uint32_t vocab_size = 280u;
    const char *pieces[280];
    uint32_t plens[280];
    uint8_t  vtyp[280];
    static uint8_t single_bytes[256];
    memset(pieces, 0, sizeof(pieces));
    memset(plens, 0, sizeof(plens));
    memset(vtyp, Q4_TOK_TYPE_NORMAL, sizeof(vtyp));

    for (uint32_t b = 0u; b < 256u; b++) {
        single_bytes[b] = (uint8_t)b;
        pieces[b] = (const char *)&single_bytes[b];
        plens[b]  = 1u;
    }

    /* Merged pieces:
     * 256: "he", 257: "ll", 258: "hell", 259: "hello", 260: "aa", 261: "aaaa",
     * 262: "\xD8\xA7\xD9\x84" ("ال"), 263: "\xD8\xB9\xD8\xB1" ("عر"),
     * 264: "\xD8\xA7\xD9\x84\xD8\xB9\xD8\xB1" ("العر"),
     * 265: "function", 266: "func", 267: "tion" */
    pieces[256] = "he";   plens[256] = 2u;
    pieces[257] = "ll";   plens[257] = 2u;
    pieces[258] = "hell"; plens[258] = 4u;
    pieces[259] = "hello"; plens[259] = 5u;
    pieces[260] = "aa";   plens[260] = 2u;
    pieces[261] = "aaaa"; plens[261] = 4u;
    pieces[262] = "\xD8\xA7\xD9\x84"; plens[262] = 4u; /* ال */
    pieces[263] = "\xD8\xB9\xD8\xB1"; plens[263] = 4u; /* عر */
    pieces[264] = "\xD8\xA7\xD9\x84\xD8\xB9\xD8\xB1"; plens[264] = 8u; /* العر */
    pieces[265] = "fu";   plens[265] = 2u;
    pieces[266] = "nc";   plens[266] = 2u;
    pieces[267] = "func"; plens[267] = 4u;
    pieces[268] = "\xD8\xA7"; /* unused single-byte-already */ plens[268] = 2u;
    pieces[269] = "\xD9\x84"; plens[269] = 2u;
    pieces[270] = "\xD8\xB9"; plens[270] = 2u;
    pieces[271] = "\xD8\xB1"; plens[271] = 2u;

    /* Special tokens 272..279 */
    pieces[272] = "<|endoftext|>"; plens[272] = 13u; vtyp[272] = Q4_TOK_TYPE_CONTROL;
    pieces[273] = "<|im_start|>";  plens[273] = 12u; vtyp[273] = Q4_TOK_TYPE_CONTROL;
    pieces[274] = "<|im_end|>";    plens[274] = 10u; vtyp[274] = Q4_TOK_TYPE_CONTROL;
    pieces[275] = "<think>";       plens[275] = 7u;  vtyp[275] = Q4_TOK_TYPE_CONTROL;
    pieces[276] = "</think>";      plens[276] = 8u;  vtyp[276] = Q4_TOK_TYPE_CONTROL;
    pieces[277] = "<tool_call>";   plens[277] = 11u; vtyp[277] = Q4_TOK_TYPE_CONTROL;
    pieces[278] = "</tool_call>";  plens[278] = 12u; vtyp[278] = Q4_TOK_TYPE_CONTROL;
    if (include_non_lt_special) {
        pieces[279] = "[CTRL]";    plens[279] = 6u;  vtyp[279] = Q4_TOK_TYPE_CONTROL;
    } else {
        pieces[279] = "<|pad|>";   plens[279] = 7u;  vtyp[279] = Q4_TOK_TYPE_CONTROL;
    }

    uint32_t voff[281];
    uint32_t total_str = 0u;
    for (uint32_t i = 0u; i < vocab_size; i++) {
        voff[i] = total_str;
        total_str += plens[i];
    }
    voff[vocab_size] = total_str;

    /* Merges: (a, b, merged) in rank order */
    const uint32_t merges[][3] = {
        { 'h', 'e', 256u },
        { 'l', 'l', 257u },
        { 256u, 257u, 258u },
        { 258u, 'o', 259u },
        { 'a', 'a', 260u },
        { 260u, 260u, 261u },
        { 0xD8u, 0xA7u, 268u },
        { 0xD9u, 0x84u, 269u },
        { 268u, 269u, 262u },
        { 0xD8u, 0xB9u, 270u },
        { 0xD8u, 0xB1u, 271u },
        { 270u, 271u, 263u },
        { 262u, 263u, 264u },
        { 'f', 'u', 265u },
        { 'n', 'c', 266u },
        { 265u, 266u, 267u }
    };
    const uint32_t n_merges = (uint32_t)(sizeof(merges) / sizeof(merges[0]));

    q4_tok_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic               = Q4_MAGIC_TOK;
    hdr.version             = Q4_FORMAT_VERSION;
    hdr.header_bytes        = sizeof(hdr);
    hdr.vocab_size          = vocab_size;
    hdr.n_merges            = n_merges;
    hdr.tok_bos             = 272u;
    hdr.tok_eot             = 272u;
    hdr.tok_im_start        = 273u;
    hdr.tok_im_end          = 274u;
    hdr.tok_eos             = 274u;
    hdr.tok_think_start     = 275u;
    hdr.tok_think_end       = 276u;
    hdr.vocab_offsets_off   = sizeof(hdr);
    hdr.vocab_strings_off   = hdr.vocab_offsets_off + (uint64_t)(vocab_size + 1u) * sizeof(uint32_t);
    hdr.vocab_strings_bytes = total_str;
    hdr.token_types_off     = hdr.vocab_strings_off + (uint64_t)total_str;
    hdr.merges_off          = hdr.token_types_off + (uint64_t)vocab_size;

    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(&hdr, sizeof(hdr), 1, f);
    fwrite(voff, sizeof(uint32_t), vocab_size + 1u, f);
    for (uint32_t i = 0u; i < vocab_size; i++) fwrite(pieces[i], 1, plens[i], f);
    fwrite(vtyp, 1, vocab_size, f);
    fwrite(merges, sizeof(merges), 1, f);
    fclose(f);
}

/* Canonical RFC-3629 byte-by-byte UTF-8 stream decoder reference for 100% differential parity */
static size_t ref_utf8_stream_all(const uint8_t *in, size_t in_len, char *out, size_t out_cap) {
    static const uint8_t kRepl[3] = { 0xEF, 0xBF, 0xBD };
    uint8_t buf[8];
    size_t blen = 0u, pos = 0u;
    for (size_t i = 0u; i < in_len; i++) {
        uint8_t b = in[i];
        if (blen == 0u) {
            if (b < 0x80u) {
                if (pos + 1u < out_cap) out[pos++] = (char)b;
            } else if ((b >= 0xC2u && b <= 0xDFu) || (b >= 0xE0u && b <= 0xEFu) || (b >= 0xF0u && b <= 0xF4u)) {
                buf[blen++] = b;
            } else {
                for (int r = 0; r < 3; r++) if (pos + 1u < out_cap) out[pos++] = (char)kRepl[r];
            }
        } else {
            size_t exp = (buf[0] <= 0xDFu) ? 2u : ((buf[0] <= 0xEFu) ? 3u : 4u);
            if ((b & 0xC0u) != 0x80u) {
                for (int r = 0; r < 3; r++) if (pos + 1u < out_cap) out[pos++] = (char)kRepl[r];
                blen = 0u;
                i--;
                continue;
            }
            buf[blen++] = b;
            if (blen == exp) {
                bool valid = true;
                if (exp == 3u && ((buf[0] == 0xE0u && buf[1] < 0xA0u) || (buf[0] == 0xEDu && buf[1] >= 0xA0u))) valid = false;
                if (exp == 4u && ((buf[0] == 0xF0u && buf[1] < 0x90u) || (buf[0] == 0xF4u && buf[1] >= 0x90u))) valid = false;
                const uint8_t *src = valid ? buf : kRepl;
                size_t sn = valid ? exp : 3u;
                for (size_t r = 0u; r < sn; r++) if (pos + 1u < out_cap) out[pos++] = (char)src[r];
                blen = 0u;
            }
        }
    }
    if (blen > 0u) {
        for (int r = 0; r < 3; r++) if (pos + 1u < out_cap) out[pos++] = (char)kRepl[r];
    }
    if (out_cap > 0u) out[pos < out_cap ? pos : out_cap - 1u] = '\0';
    return pos;
}

typedef struct tok_mt_arg {
    const q4_tokenizer_t *tok;
    const char           *text;
    size_t                len;
    const int32_t        *expected_ids;
    int32_t               expected_n;
    int                   iters;
    int                   mismatches;
} tok_mt_arg_t;

static void *tok_mt_worker(void *p) {
    tok_mt_arg_t *a = (tok_mt_arg_t *)p;
    int32_t *buf = (int32_t *)malloc((size_t)(a->expected_n + 64) * sizeof(int32_t));
    if (!buf) { a->mismatches++; return NULL; }
    for (int it = 0; it < a->iters; it++) {
        int32_t n = q4_tok_encode(a->tok, a->text, a->len, (it & 1) == 0, buf, a->expected_n + 64);
        if ((it & 1) == 0) {
            if (n != a->expected_n || memcmp(buf, a->expected_ids, (size_t)n * sizeof(int32_t)) != 0) {
                a->mismatches++;
                break;
            }
        }
    }
    free(buf);
    return NULL;
}

static void test_tokenizer_exact_parity(void) {
    char p_lt[160], p_mix[160];
    snprintf(p_lt, sizeof(p_lt), "/tmp/q4_test_ho_tok_lt_%ld.q4t", (long)getpid());
    snprintf(p_mix, sizeof(p_mix), "/tmp/q4_test_ho_tok_mix_%ld.q4t", (long)getpid());
    write_rich_test_q4t(p_lt, false);
    write_rich_test_q4t(p_mix, true);

    q4_tokenizer_t *tok_lt  = q4_tok_load(p_lt);
    q4_tokenizer_t *tok_mix = q4_tok_load(p_mix);
    CHECK(tok_lt != NULL && tok_mix != NULL, "load single-lead and multi-lead test tokenizers");

    if (tok_lt && tok_mix) {
        /* 5a. Small-piece BPE tie-breaking ("aaaaa" -> [aaaa, a]; "aaaaaaa" -> [aaaa, aa, a]) & >16B heap parity */
        int32_t ids[256];
        int32_t n5 = q4_tok_encode(tok_lt, "aaaaa", 5u, false, ids, 256);
        CHECK(n5 == 2 && ids[0] == 261 && ids[1] == 'a', "small-piece BPE exact left-to-right tie-break on 'aaaaa'");

        int32_t n20 = q4_tok_encode(tok_lt, "aaaaaaaaaaaaaaaaaaaa", 20u, false, ids, 256);
        CHECK(n20 == 5 && ids[0] == 261 && ids[4] == 261, "heap BPE (>16B) exact on 20x 'a'");

        /* Arabic + Tashkeel + ZWNJ + Bidi + Eastern Arabic digits round-trip & BPE merge */
        const char *ar_mix =
            "العربيةُ بِالتَّشْكِيلِ ٠١٢٣٤٥٦٧٨٩ مي\xE2\x80\x8Cخواهم "
            "\xE2\x80\x8Fمرحبا\xE2\x80\x8E function hello it's won't 🚀 <tool_call>hi</tool_call>";
        int32_t n_sp0 = q4_tok_encode(tok_lt, ar_mix, strlen(ar_mix), false, ids, 256);
        char dec[512];
        size_t dlen = q4_tok_decode(tok_lt, ids, (size_t)n_sp0, false, dec, sizeof(dec));
        CHECK(dlen == strlen(ar_mix) && strcmp(dec, ar_mix) == 0,
              "Arabic+Tashkeel+ZWNJ+Bidi+digits+English+Emoji+<tool_call> round-trip 100% byte-exact (allow_special=false)");

        int32_t ids_sp[256];
        int32_t n_sp1 = q4_tok_encode(tok_lt, ar_mix, strlen(ar_mix), true, ids_sp, 256);
        bool saw_tool_open = false, saw_tool_close = false;
        for (int32_t i = 0; i < n_sp1; i++) {
            if (ids_sp[i] == 277) saw_tool_open = true;
            if (ids_sp[i] == 278) saw_tool_close = true;
        }
        dlen = q4_tok_decode(tok_lt, ids_sp, (size_t)n_sp1, false, dec, sizeof(dec));
        CHECK(saw_tool_open && saw_tool_close && dlen == strlen(ar_mix) && strcmp(dec, ar_mix) == 0,
              "O(1) memchr single-lead special scanner matches <tool_call> & </tool_call> exact");

        /* Multi-lead bitmap special scanner ([CTRL] + <tool_call>) */
        const char *mix_s = "hello [CTRL] العر <tool_call> [CTRL] bye";
        int32_t nm = q4_tok_encode(tok_mix, mix_s, strlen(mix_s), true, ids_sp, 256);
        int ctrl_cnt = 0, tool_cnt = 0;
        for (int32_t i = 0; i < nm; i++) {
            if (ids_sp[i] == 279) ctrl_cnt++;
            if (ids_sp[i] == 277) tool_cnt++;
        }
        q4_tok_decode(tok_mix, ids_sp, (size_t)nm, false, dec, sizeof(dec));
        CHECK(ctrl_cnt == 2 && tool_cnt == 1 && strcmp(dec, mix_s) == 0,
              "256-bit bitmap multi-lead special scanner exact on [CTRL] + <tool_call>");

        /* 5b. Long repeated prompt (> 4 KiB -> 512-slot per-call piece cache) vs per-unit exact match */
        size_t ulen = strlen(ar_mix);
        size_t reps = 60u;
        size_t big_len = ulen * reps;
        char *big_txt = (char *)malloc(big_len + 1u);
        for (size_t r = 0u; r < reps; r++) memcpy(big_txt + r * ulen, ar_mix, ulen);
        big_txt[big_len] = '\0';

        int32_t *big_ids = (int32_t *)malloc(big_len * sizeof(int32_t));
        int32_t n_big = q4_tok_encode(tok_lt, big_txt, big_len, true, big_ids, (int32_t)big_len);
        char *big_dec = (char *)malloc(big_len + 16u);
        size_t bd = q4_tok_decode(tok_lt, big_ids, (size_t)n_big, false, big_dec, big_len + 16u);
        CHECK(bd == big_len && memcmp(big_dec, big_txt, big_len) == 0,
              "512-slot per-call piece cache (>4 KiB repeated AR/EN/Code/Tool) round-trips 100% exact");

        /* Multi-threaded concurrent q4_tok_encode on shared const tokenizer (TSan 0 races!) */
        pthread_t th[4];
        tok_mt_arg_t targs[4];
        for (int t = 0; t < 4; t++) {
            targs[t].tok = tok_lt;
            targs[t].text = big_txt;
            targs[t].len = big_len;
            targs[t].expected_ids = big_ids;
            targs[t].expected_n = n_big;
            targs[t].iters = 25;
            targs[t].mismatches = 0;
            pthread_create(&th[t], NULL, tok_mt_worker, &targs[t]);
        }
        int tok_mis = 0;
        for (int t = 0; t < 4; t++) {
            pthread_join(th[t], NULL);
            tok_mis += targs[t].mismatches;
        }
        CHECK(tok_mis == 0, "4-thread concurrent q4_tok_encode on shared const tokenizer: 0 races & 100% deterministic");

        /* 5c. Single-pass chat template & chat_ex round-trip parity */
        q4_chat_msg_ex_t msgs[2] = {
            { .role = "user", .content = ar_mix },
            { .role = "assistant", .reasoning_content = "العر thinking", .content = "hello العر" }
        };
        q4_chat_encode_opts_t copts;
        q4_chat_encode_opts_default(&copts);
        int32_t *cids = NULL;
        int32_t cn = q4_tok_encode_chat_ex(tok_lt, msgs, 2u, &copts, &cids);
        char *cdec = (char *)malloc(2048u);
        size_t cdlen = q4_tok_decode(tok_lt, cids, (size_t)cn, false, cdec, 2048u);
        CHECK(cn > 0 && cdlen > 0u &&
              strstr(cdec, "<|im_start|>user\n") != NULL &&
              strstr(cdec, ar_mix) != NULL &&
              strstr(cdec, "<think>العر thinking</think>hello العر") != NULL,
              "single-pass q4_tok_encode_chat_ex preserves Arabic/Bidi/anti-injection exact");
        free(cdec);
        free(cids);

        /* 5d. Streaming UTF-8 detokenizer differential parity across chunk sizes 1, 2, 3, 5, 17, full
         *     covering valid ASCII/Arabic/Tashkeel/ZWNJ/Bidi/CJK/Emoji AND malformed UTF-8 sequences! */
        const uint8_t gnarly[] = {
            /* ASCII run (>16 B for NEON/SWAR fast path) */
            'T','h','e',' ','q','u','i','c','k',' ','b','r','o','w','n',' ','f','o','x',' ',
            /* Arabic + Tashkeel (2-byte UTF-8 run) */
            0xD8,0xA7, 0xD9,0x84, 0xD8,0xB9, 0xD9,0x8E, 0xD8,0xB1, 0xD9,0x8E, 0xD8,0xA8, 0xD9,0x90, 0xD9,0x8A,
            /* Arabic-Indic digits ٠١٢ */
            0xD9,0xA0, 0xD9,0xA1, 0xD9,0xA2,
            /* ZWNJ (U+200C) + RLM (U+200F) + LRM (U+200E) (3-byte UTF-8) */
            0xE2,0x80,0x8C, 0xE2,0x80,0x8F, 0xE2,0x80,0x8E,
            /* Emoji rocket 🚀 (4-byte UTF-8) */
            0xF0,0x9F,0x9A,0x80,
            /* Invalid leading bytes, stray continuations, overlongs, UTF-16 surrogate, >U+10FFFF, truncated */
            0x80, 0xC0, 0x80, 0xC1, 0xBF,
            0xE0, 0x80, 0x80, /* overlong 3-byte */
            0xED, 0xA0, 0x80, /* UTF-16 surrogate U+D800 */
            0xF0, 0x80, 0x80, 0x80, /* overlong 4-byte */
            0xF4, 0x90, 0x80, 0x80, /* > U+10FFFF */
            0xE2, 0x80, 'X',  /* truncated 3-byte interrupted by ASCII 'X' */
            0xF0, 0x9F        /* truncated 4-byte at EOF -> flushed to U+FFFD */
        };
        char ref_u8[512];
        size_t ref_u8_n = ref_utf8_stream_all(gnarly, sizeof(gnarly), ref_u8, sizeof(ref_u8));
        const size_t strides[6] = { 1u, 2u, 3u, 5u, 17u, sizeof(gnarly) };
        bool utf8_all_exact = true;
        for (size_t si = 0u; si < 6u; si++) {
            size_t step = strides[si];
            q4_utf8_stream_t us;
            q4_utf8_stream_init(&us);
            char got_u8[512];
            size_t pos = 0u;
            for (size_t off = 0u; off < sizeof(gnarly); off += step) {
                size_t chunk = (off + step <= sizeof(gnarly)) ? step : (sizeof(gnarly) - off);
                pos += q4_utf8_stream_push(&us, gnarly + off, chunk, got_u8 + pos, sizeof(got_u8) - pos);
            }
            pos += q4_utf8_stream_flush(&us, got_u8 + pos, sizeof(got_u8) - pos);
            if (pos != ref_u8_n || memcmp(got_u8, ref_u8, ref_u8_n + 1u) != 0) {
                utf8_all_exact = false;
            }
        }
        CHECK(utf8_all_exact, "q4_utf8_stream_push 100% byte-identical to RFC-3629 ref across all strides (1..full) & malformed UTF-8");

        free(big_dec);
        free(big_ids);
        free(big_txt);
    }

    q4_tok_free(tok_lt);
    q4_tok_free(tok_mix);
    unlink(p_lt);
    unlink(p_mix);
}

/* ---- 6. Audit Regressions (Items 1-5: Inline Steal+Cancel, Flat Dequant Bounds,
 *         Prefix Cancel Non-Resurrection, FILLING No-Hang, Small-BPE Tail Bounds) ---- */

typedef struct cancel_race_arg {
    q4_engram_async_t *ea;
    _Atomic uint64_t   ticket;
    _Atomic int        go;
    _Atomic int        stop;
    _Atomic int        done;
    _Atomic int        last_cancel_rc;
} cancel_race_arg_t;

static void *cancel_race_worker(void *p) {
    cancel_race_arg_t *arg = (cancel_race_arg_t *)p;
    int seen_go = 0;
    for (;;) {
        int g = atomic_load_explicit(&arg->go, memory_order_acquire);
        if (g == seen_go) {
            if (atomic_load_explicit(&arg->stop, memory_order_acquire)) break;
            sched_yield();
            continue;
        }
        seen_go = g;
        uint64_t tk = atomic_load_explicit(&arg->ticket, memory_order_acquire);
        int rc = q4_engram_async_cancel(arg->ea, tk);
        atomic_store_explicit(&arg->last_cancel_rc, rc, memory_order_release);
        atomic_store_explicit(&arg->done, g, memory_order_release);
    }
    return NULL;
}

typedef struct filling_race_arg {
    q4_engram_async_t *ea;
    const float       *ref;
    int                iters;
    _Atomic uint64_t   cur_tk;
    _Atomic int        cur_seq;
    _Atomic int        done_seq;
    _Atomic int        stop;
    int                corrupt;
} filling_race_arg_t;

static void *filling_race_collector(void *p) {
    filling_race_arg_t *arg = (filling_race_arg_t *)p;
    float got[2u * Q4_PLE_TOTAL_DIM];
    int seen = 0;
    for (;;) {
        int s = atomic_load_explicit(&arg->cur_seq, memory_order_acquire);
        if (s == seen) {
            if (atomic_load_explicit(&arg->stop, memory_order_acquire)) break;
            sched_yield();
            continue;
        }
        seen = s;
        uint64_t tk = atomic_load_explicit(&arg->cur_tk, memory_order_acquire);
        for (;;) {
            memset(got, 0xA5, sizeof(got));
            int rc = q4_engram_async_collect(arg->ea, tk, got, 2u * Q4_PLE_TOTAL_DIM);
            if (rc == Q4_ENGRAM_ASYNC_OK) {
                if (memcmp(got, arg->ref, 2u * Q4_PLE_TOTAL_DIM * sizeof(float)) != 0) {
                    arg->corrupt++;
                }
                break;
            }
            if (rc == Q4_ENGRAM_ASYNC_ERR_NOT_FOUND) {
                sched_yield();
                continue; /* Not yet visible; retry immediately to hit FILLING -> QUEUED */
            }
            arg->corrupt++;
            break;
        }
        atomic_store_explicit(&arg->done_seq, s, memory_order_release);
    }
    return NULL;
}

static void test_audit_regressions(void) {
    /* Reg 2 (P0): q4_engram_dequant_flat_rows_neon() fail-closed dim & stride guards */
    {
        uint8_t *src_small = (uint8_t *)malloc(128u);
        uint16_t sc1[2] = { 0x3C00u, 0x3C00u };
        float lut16[16];
        for (int k = 0; k < 16; k++) lut16[k] = (float)(k - 8) * 0.25f;
        memset(src_small, 0x5Au, 128u);

        /* dim < 128 on P4K_I8, P4K_Q4_SYM, P4K_Q4_LLOYD: must NOT overflow 64-float heap buf */
        const uint32_t p4k_qts[3] = {
            Q4_QT_ENGRAM_P4K_I8, Q4_QT_ENGRAM_P4K_Q4_SYM, Q4_QT_ENGRAM_P4K_Q4_LLOYD
        };
        bool p4k_lt_ok = true, p4k_gt_ok = true, p4k_stride_ok = true;
        for (int qi = 0; qi < 3; qi++) {
            float *d64 = (float *)malloc(64u * sizeof(float));
            memset(d64, 0x7F, 64u * sizeof(float));
            q4_engram_dequant_flat_rows_neon(src_small, 128u, sc1, 1u, p4k_qts[qi], 64u, 1.0f, lut16, d64);
            for (int j = 0; j < 64; j++) if (d64[j] != 0.0f) p4k_lt_ok = false;
            free(d64);

            float *d256 = (float *)malloc(256u * sizeof(float));
            memset(d256, 0x7F, 256u * sizeof(float));
            q4_engram_dequant_flat_rows_neon(src_small, 128u, sc1, 1u, p4k_qts[qi], 256u, 1.0f, lut16, d256);
            for (int j = 0; j < 256; j++) if (d256[j] != 0.0f) p4k_gt_ok = false;
            free(d256);

            /* Valid dim=128 but row_stride_bytes too short (32 < 64/128) */
            float *d128 = (float *)malloc(128u * sizeof(float));
            memset(d128, 0x7F, 128u * sizeof(float));
            q4_engram_dequant_flat_rows_neon(src_small, 32u, sc1, 1u, p4k_qts[qi], 128u, 1.0f, lut16, d128);
            for (int j = 0; j < 128; j++) if (d128[j] != 0.0f) p4k_stride_ok = false;
            free(d128);
        }
        CHECK(p4k_lt_ok, "Reg2: flat_rows P4K dim=64 fails closed with 0 OOB write and zeroed output");
        CHECK(p4k_gt_ok, "Reg2: flat_rows P4K dim=256 fails closed with all 256 floats zeroed");
        CHECK(p4k_stride_ok, "Reg2: flat_rows P4K short row_stride_bytes fails closed with 0 OOB read");

        /* Non-block-aligned dims on Q8_0, Q4_0, IQ4_NL (dim=40) and HVX_Q8_G64 (dim=96) */
        bool blk_guard_ok = true;
        const uint32_t b32_qts[3] = { Q4_QT_Q8_0, Q4_QT_Q4_0, Q4_QT_IQ4_NL };
        for (int qi = 0; qi < 3; qi++) {
            float *d40 = (float *)malloc(40u * sizeof(float));
            memset(d40, 0x7F, 40u * sizeof(float));
            q4_engram_dequant_flat_rows_neon(src_small, 128u, NULL, 1u, b32_qts[qi], 40u, 1.0f, NULL, d40);
            for (int j = 0; j < 40; j++) if (d40[j] != 0.0f) blk_guard_ok = false;
            free(d40);
        }
        {
            float *d96 = (float *)malloc(96u * sizeof(float));
            memset(d96, 0x7F, 96u * sizeof(float));
            q4_engram_dequant_flat_rows_neon(src_small, 128u, NULL, 1u, Q4_QT_HVX_Q8_G64, 96u, 1.0f, NULL, d96);
            for (int j = 0; j < 96; j++) if (d96[j] != 0.0f) blk_guard_ok = false;
            free(d96);
        }
        CHECK(blk_guard_ok, "Reg2: flat_rows Q8_0/Q4_0/IQ4_NL/HVX_Q8_G64 reject non-block-aligned dim");

        /* Direct block dequantizers must zero unaligned tails instead of leaving uninit floats */
        bool direct_tail_ok = true;
        {
            uint8_t blk8[34]; blk8[0] = 0x00u; blk8[1] = 0x3Cu; memset(blk8 + 2, 1, 32u);
            float *d40 = (float *)malloc(40u * sizeof(float));
            memset(d40, 0x7F, 40u * sizeof(float));
            q4_engram_dequant_q8_0_neon(blk8, 40u, d40);
            for (int j = 32; j < 40; j++) if (d40[j] != 0.0f) direct_tail_ok = false;
            free(d40);

            uint8_t blk4[18]; blk4[0] = 0x00u; blk4[1] = 0x3Cu; memset(blk4 + 2, 0x88u, 16u);
            d40 = (float *)malloc(40u * sizeof(float));
            memset(d40, 0x7F, 40u * sizeof(float));
            q4_engram_dequant_q4_0_neon(blk4, 40u, d40);
            for (int j = 32; j < 40; j++) if (d40[j] != 0.0f) direct_tail_ok = false;
            free(d40);

            uint8_t blk64[66]; blk64[0] = 0x00u; blk64[1] = 0x3Cu; memset(blk64 + 2, 1, 64u);
            float *d96 = (float *)malloc(96u * sizeof(float));
            memset(d96, 0x7F, 96u * sizeof(float));
            q4_engram_dequant_hvx_q8_g64_neon(blk64, 96u, 1.0f, d96);
            for (int j = 64; j < 96; j++) if (d96[j] != 0.0f) direct_tail_ok = false;
            free(d96);
        }
        CHECK(direct_tail_ok, "Reg2: direct Q8_0/Q4_0/HVX_Q8_G64 dequant zero-fill non-aligned tails");
        free(src_small);
    }

    /* Reg 1 (P0), Reg 3 (P1), Reg 4 (P1): num_workers=0 inline steal + concurrent cancel + FILLING */
    {
        char p_file[160];
        snprintf(p_file, sizeof(p_file), "/tmp/q4_test_ho_reg_%ld.q4e2", (long)getpid());
        CHECK(synth_q4e2_file(p_file, Q4_QT_ENGRAM_P4K_Q4_LLOYD, 16ULL, true, NULL) == 0,
              "Reg1/3/4: synthesized Q4E2 file");

        q4_engram_ctx_t *eg = q4_engram_open(p_file, 1);
        q4_engram_async_cfg_t cfg;
        q4_engram_async_cfg_default(&cfg);
        cfg.ring_slots = 8u;
        cfg.num_workers = 0u;        /* Force inline work-steal on EVERY collect */
        cfg.use_engram_cache = false; /* Force real preadv()+dequant work for wide race window */
        q4_engram_async_t *ea = q4_engram_async_create(eg, &cfg);
        CHECK(eg != NULL && ea != NULL, "Reg1/3/4: opened engram + created num_workers=0 async pool");

        if (eg && ea) {
            const size_t k16 = 16u;
            int32_t hist16[18];
            for (int i = 0; i < 18; i++) hist16[i] = 1000 + i * 37;
            float *ref16 = (float *)calloc(k16 * Q4_PLE_TOTAL_DIM, sizeof(float));
            float *got16 = (float *)calloc(k16 * Q4_PLE_TOTAL_DIM, sizeof(float));
            int jid = q4_engram_prefetch_async(eg, hist16, 18u, 2u, k16, ref16, NULL);
            CHECK(jid >= 0 && q4_engram_wait(eg, jid) == 0, "Reg1: golden 16-tok sync PLE computed");

            cancel_race_arg_t rarg;
            rarg.ea = ea;
            atomic_init(&rarg.ticket, 0ULL);
            atomic_init(&rarg.go, 0);
            atomic_init(&rarg.stop, 0);
            atomic_init(&rarg.done, 0);
            atomic_init(&rarg.last_cancel_rc, 0);
            pthread_t cth;
            CHECK(pthread_create(&cth, NULL, cancel_race_worker, &rarg) == 0, "Reg1: spawn cancel racer");

            /* Reg 1: 600 iters racing inline collect() vs concurrent cancel() */
            int ok_corrupt = 0, unexpected_rc = 0;
            for (int it = 1; it <= 600; it++) {
                uint64_t tk = 0ULL;
                if (q4_engram_async_submit_speculative(ea, hist16[0], hist16[1], hist16 + 2, k16, &tk) != Q4_ENGRAM_ASYNC_OK) {
                    unexpected_rc++;
                    break;
                }
                memset(got16, 0xA5, k16 * Q4_PLE_TOTAL_DIM * sizeof(float));
                atomic_store_explicit(&rarg.ticket, tk, memory_order_release);
                atomic_store_explicit(&rarg.go, it, memory_order_release);
                int crc = q4_engram_async_collect(ea, tk, got16, k16 * Q4_PLE_TOTAL_DIM);
                while (atomic_load_explicit(&rarg.done, memory_order_acquire) < it) { sched_yield(); }
                if (crc == Q4_ENGRAM_ASYNC_OK) {
                    if (memcmp(got16, ref16, k16 * Q4_PLE_TOTAL_DIM * sizeof(float)) != 0) ok_corrupt++;
                } else if (crc != Q4_ENGRAM_ASYNC_ERR_NOT_FOUND && crc != Q4_ENGRAM_ASYNC_ERR_CANCELLED) {
                    unexpected_rc++;
                }
            }
            CHECK(ok_corrupt == 0 && unexpected_rc == 0,
                  "Reg1 (P0): num_workers=0 inline collect vs concurrent cancel: 0 corrupted outputs");

            /* Reg 3a: 400 iters racing inline collect_prefix() match vs concurrent cancel() */
            int pref_corrupt = 0, pref_resurrected = 0;
            int go_seq = 600;
            for (int it = 0; it < 400; it++) {
                uint64_t tk = 0ULL;
                (void)q4_engram_async_submit_speculative(ea, hist16[0], hist16[1], hist16 + 2, 8u, &tk);
                memset(got16, 0xA5, 8u * Q4_PLE_TOTAL_DIM * sizeof(float));
                go_seq++;
                atomic_store_explicit(&rarg.ticket, tk, memory_order_release);
                atomic_store_explicit(&rarg.go, go_seq, memory_order_release);
                int prc = q4_engram_async_collect_prefix(ea, hist16[0], hist16[1], hist16 + 2, 8u,
                                                         got16, 8u * Q4_PLE_TOTAL_DIM);
                while (atomic_load_explicit(&rarg.done, memory_order_acquire) < go_seq) { sched_yield(); }
                if (prc == 1 && memcmp(got16, ref16, 8u * Q4_PLE_TOTAL_DIM * sizeof(float)) != 0) {
                    pref_corrupt++;
                }
                if (prc == 0) (void)q4_engram_async_cancel(ea, tk);
            }
            /* Reg 3b: 400 iters racing collect_prefix() MISMATCH (same prefix_hint) vs cancel() */
            int32_t mis_win[4] = { hist16[2], hist16[3] + 999, hist16[4], hist16[5] };
            for (int it = 0; it < 400; it++) {
                uint64_t tk = 0ULL;
                (void)q4_engram_async_submit_speculative(ea, hist16[0], hist16[1], hist16 + 2, 4u, &tk);
                go_seq++;
                atomic_store_explicit(&rarg.ticket, tk, memory_order_release);
                atomic_store_explicit(&rarg.go, go_seq, memory_order_release);
                int prc = q4_engram_async_collect_prefix(ea, hist16[0], hist16[1], mis_win, 4u,
                                                         got16, 4u * Q4_PLE_TOTAL_DIM);
                while (atomic_load_explicit(&rarg.done, memory_order_acquire) < go_seq) { sched_yield(); }
                int c_rc = atomic_load_explicit(&rarg.last_cancel_rc, memory_order_acquire);
                if (prc != 0) pref_resurrected++;
                if (c_rc == Q4_ENGRAM_ASYNC_OK) {
                    /* Cancelled slot MUST NOT have been resurrected back into QUEUED */
                    if (q4_engram_async_try_collect(ea, tk, got16, 4u * Q4_PLE_TOTAL_DIM) != Q4_ENGRAM_ASYNC_ERR_NOT_FOUND) {
                        pref_resurrected++;
                    }
                } else {
                    (void)q4_engram_async_cancel(ea, tk);
                }
            }
            atomic_store_explicit(&rarg.stop, 1, memory_order_release);
            pthread_join(cth, NULL);
            CHECK(pref_corrupt == 0 && pref_resurrected == 0,
                  "Reg3 (P1): collect_prefix inline steal + mismatch vs cancel: 0 corrupt & 0 resurrected");

            /* Reg 4 (P1): collect() racing FILLING state with num_workers=0 must NEVER hang */
            q4_engram_async_destroy(ea);
            ea = q4_engram_async_create(eg, &cfg);
            if (ea) {
                filling_race_arg_t farg;
                farg.ea = ea;
                farg.ref = ref16;
                farg.iters = 300;
                atomic_init(&farg.cur_tk, 0ULL);
                atomic_init(&farg.cur_seq, 0);
                atomic_init(&farg.done_seq, 0);
                atomic_init(&farg.stop, 0);
                farg.corrupt = 0;
                pthread_t fth;
                CHECK(pthread_create(&fth, NULL, filling_race_collector, &farg) == 0, "Reg4: spawn FILLING racer");
                for (int i = 1; i <= farg.iters; i++) {
                    /* Fresh ea has 8 free slots and only 1 job in flight per iter -> ticket == i */
                    atomic_store_explicit(&farg.cur_tk, (uint64_t)i, memory_order_release);
                    atomic_store_explicit(&farg.cur_seq, i, memory_order_release);
                    uint64_t tk = 0ULL;
                    int s_rc = q4_engram_async_submit_speculative(ea, hist16[0], hist16[1], hist16 + 2, 2u, &tk);
                    if (s_rc != Q4_ENGRAM_ASYNC_OK || tk != (uint64_t)i) {
                        farg.corrupt++;
                        break;
                    }
                    while (atomic_load_explicit(&farg.done_seq, memory_order_acquire) < i) {
                        sched_yield();
                    }
                }
                atomic_store_explicit(&farg.stop, 1, memory_order_release);
                pthread_join(fth, NULL);
                CHECK(farg.corrupt == 0, "Reg4 (P1): collect() racing EA_STATE_FILLING (num_workers=0) completes with 0 hangs & 0 corrupt");
            }
            free(ref16);
            free(got16);
        }
        q4_engram_async_destroy(ea);
        q4_engram_close(eg);
        unlink(p_file);
    }

    /* Reg 5 (P1): encode_piece_small_bpe() boundary tails (len=2,3,4,5,31,32; tail=0,1,>1) */
    {
        char p_tok[160];
        snprintf(p_tok, sizeof(p_tok), "/tmp/q4_test_ho_bpe_reg_%ld.q4t", (long)getpid());
        write_rich_test_q4t(p_tok, true);
        q4_tokenizer_t *tok = q4_tok_load(p_tok);
        CHECK(tok != NULL, "Reg5: synthesized & loaded Q4T for small-piece BPE tail bounds");
        if (tok) {
            const char *cases[] = {
                "ab", "abc", "abcd", "abx", "xab", "abab", "hello",
                "abababababababababababababababa",   /* 31 B */
                "abababababababababababababababab",  /* 32 B */
                "hellohellohellohellohellohellohe"   /* 32 B */
            };
            bool all_ok = true;
            for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
                int32_t ids[64];
                char dec[128];
                size_t slen = strlen(cases[ci]);
                int32_t n = q4_tok_encode(tok, cases[ci], slen, false, ids, 64);
                size_t dn = q4_tok_decode(tok, ids, (size_t)n, false, dec, sizeof(dec));
                if (n <= 0 || dn != slen || memcmp(dec, cases[ci], slen) != 0) all_ok = false;
            }
            CHECK(all_ok, "Reg5 (P1): small-piece BPE tail=0/1/>1 & len=2..32 bit-exact with 0 uninit memmove");
            q4_tok_free(tok);
        }
        unlink(p_tok);
    }
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== Harmony Moonshot Hetero CPU<->NPU Async Overlap Verification Suite ===\n");
    test_neon_dequant_0ulp();
    test_preadv_page_coalescing();
    test_async_engram_lookahead();
    test_mt_stress_and_token_pipe();
    test_tokenizer_exact_parity();
    test_audit_regressions();
    printf("HETERO OVERLAP RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
