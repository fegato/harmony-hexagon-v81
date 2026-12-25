/* SPDX-License-Identifier: Apache-2.0
 *
 * test_vlocr_unit.c — Comprehensive Unit, Fuzz, E2E & PDF Bridge Suite for Q4VLOCR v1 ("Q4VO")
 *
 * Verifies:
 *   1. Q4VO v1 binary ABI (4096B header, CRC32 @ 544, 64B tensor descriptors, dtype byte math)
 *   2. Both 24L OvisOCR3 (18 GDN + 6 GQA, 0x00888888) AND 26L Nuqta-Arabic-OCR-0.8B
 *      (18 GDN + 8 GQA, 0x03111888) end-to-end C11 ViT + hybrid GDN+GQA inference!
 *   3. Exact lazy ViT mmap -> MADV_DONTNEED + munmap (vit_mapped_bytes == 0 after encode)
 *   4. Streaming valid-UTF-8 token reassembly across split multi-byte Arabic codepoints,
 *      repetition-loop guard, and caller cancellation
 *   5. Fail-closed security & 120-iteration malformed .q4vo fuzz rejection (CRC32, SHA-256,
 *      O_NOFOLLOW symlink block, truncation, overflow, overlapping spans)
 *   6. Native [0, 1000) grounding bbox JSON / inline / Markdown / HTML RTL Arabic table /
 *      LaTeX parser -> Searchable PDF 1.4 export (q4_ocr_pdf.c bridge)
 *   7. Optional CLI mode `--eval-q4vo <path>` for live Python-packed -> C11 round-trip verification.
 */

#define _POSIX_C_SOURCE 200809L
#include "q4_vlocr.h"
#include "test_vlocr_builder.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                             \
    if (cond) {                                                           \
        g_pass++;                                                         \
    } else {                                                              \
        g_fail++;                                                         \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);  \
    }                                                                     \
} while (0)

/* =========================================================================
 * Test 1: ABI, Layer Mask (OvisOCR3 24L & Nuqta 26L), Smart Resize & Rep Guard
 * ========================================================================= */

static void test_abi_and_masks(void) {
    printf("[vlocr-test] 1. ABI, gqa_layer_mask (24L OvisOCR3 + 26L Nuqta), Smart Resize & Rep Guard...\n");
    CHECK(sizeof(q4_vlocr_header_t) == 4096u, "header size == 4096");
    CHECK(offsetof(q4_vlocr_header_t, header_crc32) == 544u, "header_crc32 offset == 544");
    CHECK(sizeof(q4_vlocr_tensor_desc_t) == 64u, "tensor desc size == 64");
    CHECK(q4_vlocr_crc32("123456789", 9u) == 0xCBF43926u, "IEEE CRC32 standard vector");

    /* Exact byte sizing */
    CHECK(q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F32, 8u, 64u) == 2048ULL, "F32 bytes");
    CHECK(q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_F16, 8u, 64u) == 1024ULL, "F16 bytes");
    CHECK(q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_Q8_0, 4u, 48u) == 4ULL * 2ULL * 34ULL, "Q8_0 odd-tail bytes");
    CHECK(q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_Q8_ROW, 8u, 64u) == 544ULL, "Q8_ROW bytes");
    CHECK(q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_W4_G64, 8u, 128u) == 8ULL * 2ULL * 34ULL, "W4_G64 bytes");
    CHECK(q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_W4_G64, 8u, 48u) == 0ULL, "W4_G64 rejects cols%64!=0");

    /* Verify OvisOCR3 24L = 18 GDN + 6 GQA */
    q4_vlocr_header_t ho;
    memset(&ho, 0, sizeof(ho));
    ho.llm_num_layers = 24u;
    ho.gqa_layer_mask = Q4_VLOCR_OVISOCR3_GQA_MASK;
    uint32_t ogdn = 0u, ogqa = 0u;
    for (uint32_t l = 0u; l < 24u; l++) {
        if (q4_vlocr_layer_is_gqa(&ho, l)) ogqa++; else ogdn++;
    }
    CHECK(ogdn == 18u && ogqa == 6u, "OvisOCR3 24L mask = 18 GDN + 6 GQA");

    /* Verify Nuqta-Arabic-OCR-0.8B 26L = 18 GDN + 8 GQA (exact {3,7,11,12,16,20,24,25}) */
    q4_vlocr_header_t hn;
    memset(&hn, 0, sizeof(hn));
    hn.llm_num_layers = 26u;
    hn.gqa_layer_mask = Q4_VLOCR_NUQTA_08B_GQA_MASK;
    uint32_t ngdn = 0u, ngqa = 0u;
    for (uint32_t l = 0u; l < 26u; l++) {
        if (q4_vlocr_layer_is_gqa(&hn, l)) ngqa++; else ngdn++;
    }
    CHECK(ngdn == 18u && ngqa == 8u &&
          q4_vlocr_layer_is_gqa(&hn, 12u) && q4_vlocr_layer_is_gqa(&hn, 25u) &&
          !q4_vlocr_layer_is_gqa(&hn, 13u),
          "Nuqta-0.8B 26L mask = 18 GDN + 8 GQA incl. L12 & L25");

    /* Smart resize aspect preservation */
    uint32_t rw = 0u, rh = 0u;
    CHECK(q4_vlocr_smart_resize(2480u, 3508u, 32u, 65536u, 1048576u, &rw, &rh) == Q4_VLOCR_OK &&
          (rw % 32u) == 0u && (rh % 32u) == 0u &&
          (uint64_t)rw * (uint64_t)rh <= 1048576ULL && rh > rw,
          "A4 300DPI smart_resize preserves portrait ratio <= 1M px");

    /* Repetition-loop guard */
    const int32_t rep1[6] = { 10, 20, 7, 7, 7, 7 };
    const int32_t rep3[14] = { 1, 2, 5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6, 7 };
    const int32_t clean[10] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    CHECK(q4_vlocr_detect_repetition_loop(rep1, 6u, 32u, 4u), "rep guard catches period-1 x4");
    CHECK(q4_vlocr_detect_repetition_loop(rep3, 14u, 32u, 4u), "rep guard catches period-3 x4");
    CHECK(!q4_vlocr_detect_repetition_loop(clean, 10u, 32u, 4u), "rep guard allows non-repeating text");
}

/* =========================================================================
 * Test 2: Full E2E C11 Inference (24L OvisOCR3 + 26L Nuqta) & Lazy ViT Unmap
 * ========================================================================= */

typedef struct stream_acc {
    uint32_t calls;
    size_t   bytes;
    bool     all_valid_utf8;
    uint32_t cancel_after;
    char     buf[4096];
} stream_acc_t;

static bool is_valid_utf8_buf(const uint8_t *s, size_t n) {
    size_t i = 0u;
    while (i < n) {
        if (s[i] < 0x80u) { i += 1u; }
        else if ((s[i] & 0xE0u) == 0xC0u && i + 2u <= n && (s[i + 1u] & 0xC0u) == 0x80u) { i += 2u; }
        else if ((s[i] & 0xF0u) == 0xE0u && i + 3u <= n &&
                 (s[i + 1u] & 0xC0u) == 0x80u && (s[i + 2u] & 0xC0u) == 0x80u) { i += 3u; }
        else if ((s[i] & 0xF8u) == 0xF0u && i + 4u <= n &&
                 (s[i + 1u] & 0xC0u) == 0x80u && (s[i + 2u] & 0xC0u) == 0x80u &&
                 (s[i + 3u] & 0xC0u) == 0x80u) { i += 4u; }
        else return false;
    }
    return true;
}

static int test_stream_cb(int32_t tok_id, const char *piece, size_t len, void *user) {
    (void)tok_id;
    stream_acc_t *acc = (stream_acc_t *)user;
    acc->calls++;
    if (len > 0u && acc->bytes + len < sizeof(acc->buf)) {
        memcpy(acc->buf + acc->bytes, piece, len);
        acc->buf[acc->bytes + len] = '\0';
    }
    acc->bytes += len;
    if (len > 0u && !is_valid_utf8_buf((const uint8_t *)piece, len)) {
        acc->all_valid_utf8 = false;
    }
    if (acc->cancel_after > 0u && acc->calls >= acc->cancel_after) return 1;
    return 0;
}

static void test_e2e_ovis_and_nuqta(void) {
    printf("[vlocr-test] 2. E2E 24L OvisOCR3 + 26L Nuqta Inference, Lazy ViT Unmap & Streaming...\n");
    const uint32_t img_w = 16u, img_h = 16u;
    uint8_t rgba[16u * 16u * 4u];
    for (uint32_t y = 0u; y < img_h; y++) {
        for (uint32_t x = 0u; x < img_w; x++) {
            const size_t idx = ((size_t)y * img_w + x) * 4u;
            rgba[idx + 0u] = (uint8_t)((x * 16u + y * 5u) & 255u);
            rgba[idx + 1u] = (uint8_t)((y * 16u + 30u) & 255u);
            rgba[idx + 2u] = (uint8_t)(((x ^ y) * 19u) & 255u);
            rgba[idx + 3u] = 255u;
        }
    }

    const struct {
        const char *tag;
        uint32_t    layers;
        uint64_t    mask;
        uint32_t    exp_gdn;
        uint32_t    exp_gqa;
        uint32_t    head_qt;
        bool        tied;
    } cases[2] = {
        { "ovisocr3_24L", 24u, Q4_VLOCR_OVISOCR3_GQA_MASK,  18u, 6u, Q4_VLOCR_QT_W4_G64, true  },
        { "nuqta_26L",    26u, Q4_VLOCR_NUQTA_08B_GQA_MASK, 18u, 8u, Q4_VLOCR_QT_Q8_ROW, false },
    };

    for (int ci = 0; ci < 2; ci++) {
        char tmp_path[128];
        snprintf(tmp_path, sizeof(tmp_path), "/tmp/test_vlocr_%s_%ld.q4vo",
                 cases[ci].tag, (long)getpid());
        CHECK(write_synthetic_q4vo(tmp_path, cases[ci].layers, cases[ci].mask,
                                   cases[ci].head_qt, cases[ci].tied, 1000u + (uint32_t)ci) == 0,
              "write synthetic .q4vo");

        q4_vlocr_opts_t opts;
        q4_vlocr_opts_default(&opts);
        opts.num_threads         = 2u;
        opts.max_context_len     = 128u;
        opts.override_min_pixels = true;
        opts.img_min_pixels      = 64u;
        opts.img_max_pixels      = 1024u;
        opts.verify_sha256       = true;

        q4_vlocr_engine_t *eng = NULL;
        CHECK(q4_vlocr_open(tmp_path, &opts, &eng) == Q4_VLOCR_OK && eng != NULL,
              "q4_vlocr_open succeeds");
        if (!eng) { (void)remove(tmp_path); continue; }

        q4_vlocr_stats_t st;
        q4_vlocr_get_stats(eng, &st);
        CHECK(st.sha256_verified, "SHA-256 verified on open");
        CHECK(st.vit_mapped_bytes == 0ULL, "0 B ViT RAM mapped at rest");
        CHECK(st.gdn_layers == cases[ci].exp_gdn && st.gqa_layers == cases[ci].exp_gqa,
              "exact GDN/GQA layer split from gqa_layer_mask");

        /* Explicit ViT encode + verify immediate munmap */
        q4_vlocr_vit_emb_t emb;
        CHECK(q4_vlocr_encode_rgba(eng, rgba, img_w, img_h, &emb) == Q4_VLOCR_OK,
              "q4_vlocr_encode_rgba succeeds");
        CHECK(emb.n_tokens == 4u && emb.grid_x == 2u && emb.grid_y == 2u && emb.out_dim == 64u,
              "16x16 P=4 merge=2 -> 2x2 = 4 merged ViT tokens x 64D");
        bool all_finite = true;
        double norm2 = 0.0;
        for (uint32_t i = 0u; i < emb.n_tokens * emb.out_dim; i++) {
            if (!isfinite(emb.data[i])) all_finite = false;
            norm2 += (double)emb.data[i] * (double)emb.data[i];
        }
        CHECK(all_finite && norm2 > 1e-6, "ViT embeddings finite & non-zero");
        q4_vlocr_get_stats(eng, &st);
        CHECK(st.vit_mapped_bytes == 0ULL && st.vit_unmap_count == 1u,
              "ViT unmapped immediately after encode (0 B resident!)");
        q4_vlocr_vit_emb_free(&emb);

        /* Full end-to-end recognize with streaming callback & determinism check */
        const int32_t prefix[2] = { 58, 0 };
        const int32_t suffix[2] = { 1, 58 };
        q4_vlocr_gen_opts_t go;
        q4_vlocr_gen_opts_default(&go);
        go.max_new_tokens = 12u;

        stream_acc_t acc1 = { 0u, 0u, true, 0u, {0} };
        q4_vlocr_result_t res1;
        CHECK(q4_vlocr_recognize_rgba(eng, rgba, img_w, img_h, prefix, 2u, suffix, 2u,
                                      &go, test_stream_cb, &acc1, &res1) == Q4_VLOCR_OK,
              "recognize_rgba pass 1");
        CHECK(res1.stats.vit_mapped_bytes == 0ULL && res1.stats.vit_unmap_count == 2u,
              "0 B ViT RAM resident after recognize_rgba");
        CHECK(acc1.all_valid_utf8 && res1.text != NULL, "streaming callback emitted valid UTF-8");
        CHECK(res1.n_tokens > 0u && res1.n_tokens <= 12u, "generated tokens within bound");

        /* Deterministic repeatability across state reset */
        q4_vlocr_result_t res2;
        CHECK(q4_vlocr_recognize_rgba(eng, rgba, img_w, img_h, prefix, 2u, suffix, 2u,
                                      &go, NULL, NULL, &res2) == Q4_VLOCR_OK,
              "recognize_rgba pass 2");
        CHECK(res1.n_tokens == res2.n_tokens &&
              memcmp(res1.token_ids, res2.token_ids, (size_t)res1.n_tokens * sizeof(int32_t)) == 0,
              "deterministic greedy output across reset");

        /* Streaming caller cancel test */
        stream_acc_t acc_c = { 0u, 0u, true, 2u, {0} };
        q4_vlocr_result_t res_c;
        CHECK(q4_vlocr_recognize_rgba(eng, rgba, img_w, img_h, prefix, 2u, suffix, 2u,
                                      &go, test_stream_cb, &acc_c, &res_c) == Q4_VLOCR_OK,
              "recognize_rgba cancel run");
        CHECK(res_c.stopped_by_cancel || res_c.n_tokens <= 2u, "caller cancel stops decode cleanly");

        q4_vlocr_result_free(&res1);
        q4_vlocr_result_free(&res2);
        q4_vlocr_result_free(&res_c);
        q4_vlocr_close(eng);
        (void)remove(tmp_path);
    }
}

/* =========================================================================
 * Test 3: Malformed .q4vo Security & 120-Iter Fuzz Rejection
 * ========================================================================= */

static void test_malformed_and_fuzz(void) {
    printf("[vlocr-test] 3. Malformed .q4vo Security (CRC32, SHA-256, O_NOFOLLOW) & 120-Iter Fuzz...\n");
    char good_path[128], bad_path[128], sym_path[128];
    snprintf(good_path, sizeof(good_path), "/tmp/test_vlocr_good_%ld.q4vo", (long)getpid());
    snprintf(bad_path,  sizeof(bad_path),  "/tmp/test_vlocr_bad_%ld.q4vo",  (long)getpid());
    snprintf(sym_path,  sizeof(sym_path),  "/tmp/test_vlocr_sym_%ld.q4vo",  (long)getpid());

    CHECK(write_synthetic_q4vo(good_path, 4u, 0x08ULL, Q4_VLOCR_QT_W4_G64, true, 4242u) == 0,
          "create golden .q4vo for fuzz");

    FILE *fp = fopen(good_path, "rb");
    CHECK(fp != NULL, "read golden .q4vo");
    if (!fp) return;
    fseek(fp, 0, SEEK_END);
    const long fsz_l = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    const size_t fsz = (fsz_l > 0) ? (size_t)fsz_l : 0u;
    uint8_t *orig = (fsz >= sizeof(q4_vlocr_header_t)) ? (uint8_t *)malloc(fsz) : NULL;
    CHECK(orig != NULL && fread(orig, 1u, fsz, fp) == fsz, "buffer golden .q4vo");
    fclose(fp);
    if (!orig || fsz < sizeof(q4_vlocr_header_t)) { free(orig); (void)remove(good_path); return; }

    /* O_NOFOLLOW symlink rejection */
    (void)remove(sym_path);
    if (symlink(good_path, sym_path) == 0) {
        q4_vlocr_engine_t *eng = NULL;
        CHECK(q4_vlocr_open(sym_path, NULL, &eng) != Q4_VLOCR_OK && eng == NULL,
              "O_NOFOLLOW rejects symlink .q4vo");
        (void)remove(sym_path);
    }

    /* Targeted corruptions: truncated, bad magic, header pad, dir CRC, ViT payload, LLM payload */
    q4_vlocr_header_t hdr;
    memcpy(&hdr, orig, sizeof(hdr));
    const size_t flip_pos[6] = {
        0u,                                   /* magic */
        600u,                                 /* reserved header pad */
        (size_t)hdr.vit_dir_off + 16u,        /* dir CRC32 */
        (size_t)hdr.vit_data_off + 4u,        /* ViT payload SHA-256 */
        (size_t)hdr.llm_data_off + 4u,        /* LLM payload SHA-256 */
        fsz - 1u                              /* final byte SHA-256 */
    };
    uint8_t *mut = (uint8_t *)malloc(fsz);
    CHECK(mut != NULL, "alloc mut buffer");
    if (mut) {
        for (int k = 0; k < 6; k++) {
            memcpy(mut, orig, fsz);
            mut[flip_pos[k]] ^= 0x01u;
            FILE *bf = fopen(bad_path, "wb");
            if (bf) { (void)fwrite(mut, 1u, fsz, bf); fclose(bf); }
            q4_vlocr_engine_t *eng = NULL;
            CHECK(q4_vlocr_open(bad_path, NULL, &eng) != Q4_VLOCR_OK && eng == NULL,
                  "targeted 1-bit tamper rejected fail-closed");
        }
        /* Truncation cases */
        const size_t truncs[4] = { 0u, 64u, 4095u, 4096u };
        for (int k = 0; k < 4; k++) {
            FILE *bf = fopen(bad_path, "wb");
            if (bf) { if (truncs[k] > 0u) (void)fwrite(orig, 1u, truncs[k], bf); fclose(bf); }
            q4_vlocr_engine_t *eng = NULL;
            CHECK(q4_vlocr_open(bad_path, NULL, &eng) != Q4_VLOCR_OK && eng == NULL,
                  "truncated .q4vo rejected fail-closed");
        }

        /* 120 deterministic PRNG fuzz mutations:
         *   - 60 raw byte flips across entire container -> MUST be 60/60 rejected by CRC32/SHA-256!
         *   - 60 header-geometry/offset mutations (re-signed CRC32 to stress deep bounds parser)
         *     -> MUST never crash, leak, or trigger ASan/UBSan! */
        uint32_t rng = 0xDEADBEEFu;
        int raw_rejected = 0;
        int deep_safe = 0;
        for (int it = 0; it < 120; it++) {
            memcpy(mut, orig, fsz);
            if (it < 60) {
                const size_t nflips = 1u + (lcg_next(&rng) % 6u);
                for (size_t f = 0u; f < nflips; f++) {
                    const size_t p = lcg_next(&rng) % fsz;
                    mut[p] ^= (uint8_t)(1u + (lcg_next(&rng) % 255u));
                }
            } else {
                /* Mutate structural header fields [0..384) and re-sign header_crc32 */
                const size_t p = lcg_next(&rng) % 384u;
                mut[p] ^= (uint8_t)(1u + (lcg_next(&rng) % 255u));
                const uint32_t crc = q4_vlocr_crc32(mut, offsetof(q4_vlocr_header_t, header_crc32));
                memcpy(mut + offsetof(q4_vlocr_header_t, header_crc32), &crc, 4u);
            }
            FILE *bf = fopen(bad_path, "wb");
            if (bf) { (void)fwrite(mut, 1u, fsz, bf); fclose(bf); }
            q4_vlocr_engine_t *eng = NULL;
            const int orc = q4_vlocr_open(bad_path, NULL, &eng);
            if (it < 60) {
                if (orc != Q4_VLOCR_OK && eng == NULL) raw_rejected++;
                else if (eng) q4_vlocr_close(eng);
            } else {
                if (eng) q4_vlocr_close(eng);
                deep_safe++;
            }
        }
        CHECK(raw_rejected == 60, "60/60 raw malformed .q4vo mutations rejected fail-closed");
        CHECK(deep_safe == 60, "60/60 re-signed header structural fuzz iterations handled with 0 crash/leak");

        /* Regression 1 (P0): Header u32 overflow in gdn_k_heads * gdn_k_dim MUST fail closed */
        {
            q4_vlocr_header_t bh;
            memcpy(&bh, orig, sizeof(bh));
            bh.gdn_k_heads = 0x40000000u;
            bh.gdn_k_dim   = 2u;
            bh.gdn_v_heads = 1u;
            bh.gdn_v_dim   = 1u;
            bh.header_crc32 = q4_vlocr_crc32(&bh, offsetof(q4_vlocr_header_t, header_crc32));
            CHECK(q4_vlocr_validate_header(&bh, (uint64_t)fsz) == Q4_VLOCR_ERR_FORMAT,
                  "P0 regression: header GDN u32 overflow rejected fail-closed");
        }

        /* Regression 3 (P1): opts.verify_tensor_crc32 rejects corrupted tensor CRC32 even if verify_sha256=false */
        {
            q4_vlocr_opts_t vopts;
            q4_vlocr_opts_default(&vopts);
            vopts.verify_sha256       = false;
            vopts.verify_tensor_crc32 = true;
            q4_vlocr_engine_t *eng = NULL;
            CHECK(q4_vlocr_open(good_path, &vopts, &eng) == Q4_VLOCR_OK && eng != NULL,
                  "valid .q4vo passes opts.verify_tensor_crc32=true");
            if (eng) q4_vlocr_close(eng);

            /* Corrupt 1st ViT descriptor crc32 & re-sign dir_crc32 + header_crc32 */
            memcpy(mut, orig, fsz);
            q4_vlocr_header_t mh;
            memcpy(&mh, mut, sizeof(mh));
            q4_vlocr_tensor_desc_t td0;
            memcpy(&td0, mut + mh.vit_dir_off, sizeof(td0));
            td0.crc32 ^= 0x12345678u;
            memcpy(mut + mh.vit_dir_off, &td0, sizeof(td0));
            mh.dir_crc32 = q4_vlocr_crc32(mut + mh.vit_dir_off, (size_t)(mh.vit_data_off - mh.vit_dir_off));
            mh.header_crc32 = q4_vlocr_crc32(&mh, offsetof(q4_vlocr_header_t, header_crc32));
            memcpy(mut, &mh, sizeof(mh));
            FILE *bf = fopen(bad_path, "wb");
            if (bf) { (void)fwrite(mut, 1u, fsz, bf); fclose(bf); }
            eng = NULL;
            CHECK(q4_vlocr_open(bad_path, &vopts, &eng) == Q4_VLOCR_ERR_INTEGRITY && eng == NULL,
                  "P1 regression: corrupted ViT tensor CRC32 rejected when verify_tensor_crc32=true");

            /* Corrupt 1st LLM descriptor crc32 & re-sign dir_crc32 + header_crc32 */
            memcpy(mut, orig, fsz);
            memcpy(&mh, mut, sizeof(mh));
            memcpy(&td0, mut + mh.llm_dir_off, sizeof(td0));
            td0.crc32 ^= 0x87654321u;
            memcpy(mut + mh.llm_dir_off, &td0, sizeof(td0));
            mh.dir_crc32 = q4_vlocr_crc32(mut + mh.vit_dir_off, (size_t)(mh.vit_data_off - mh.vit_dir_off));
            mh.header_crc32 = q4_vlocr_crc32(&mh, offsetof(q4_vlocr_header_t, header_crc32));
            memcpy(mut, &mh, sizeof(mh));
            bf = fopen(bad_path, "wb");
            if (bf) { (void)fwrite(mut, 1u, fsz, bf); fclose(bf); }
            eng = NULL;
            CHECK(q4_vlocr_open(bad_path, &vopts, &eng) == Q4_VLOCR_ERR_INTEGRITY && eng == NULL,
                  "P1 regression: corrupted LLM tensor CRC32 rejected when verify_tensor_crc32=true");
        }

        /* Regression 4 (P1): 1D ViT bias with non-F32/F16 qtype (Q8_ROW, non-overlapping, valid SHA-256!) rejected fail-closed */
        {
            memcpy(mut, orig, fsz);
            q4_vlocr_header_t mh;
            memcpy(&mh, mut, sizeof(mh));
            uint64_t vit_max_end = mh.vit_data_off;
            for (uint32_t i = 0u; i < mh.vit_tensor_count; i++) {
                q4_vlocr_tensor_desc_t td;
                memcpy(&td, mut + mh.vit_dir_off + (size_t)i * sizeof(td), sizeof(td));
                if (td.file_offset + td.byte_size > vit_max_end) {
                    vit_max_end = td.file_offset + td.byte_size;
                }
            }
            const uint64_t slack_off = (vit_max_end + 63ULL) & ~63ULL;
            bool patched = false;
            for (uint32_t i = 0u; i < mh.vit_tensor_count; i++) {
                q4_vlocr_tensor_desc_t td;
                const size_t off = (size_t)mh.vit_dir_off + (size_t)i * sizeof(td);
                memcpy(&td, mut + off, sizeof(td));
                if (td.role_id == Q4_VLOCR_ROLE_VIT_PATCH_B) {
                    const uint64_t q8r_sz = q4_vlocr_tensor_expected_bytes(Q4_VLOCR_QT_Q8_ROW, td.rows, td.cols);
                    if (slack_off + q8r_sz <= mh.vit_data_off + mh.vit_data_bytes) {
                        td.qtype       = Q4_VLOCR_QT_Q8_ROW;
                        td.file_offset = slack_off;
                        td.byte_size   = q8r_sz;
                        td.crc32       = q4_vlocr_crc32(mut + slack_off, (size_t)q8r_sz);
                        memcpy(mut + off, &td, sizeof(td));
                        patched = true;
                    }
                    break;
                }
            }
            mh.dir_crc32 = q4_vlocr_crc32(mut + mh.vit_dir_off, (size_t)(mh.vit_data_off - mh.vit_dir_off));
            q4_ocr_sha256(mut + mh.vit_data_off, (size_t)(mh.total_file_bytes - mh.vit_data_off), mh.payload_sha256);
            mh.header_crc32 = q4_vlocr_crc32(&mh, offsetof(q4_vlocr_header_t, header_crc32));
            memcpy(mut, &mh, sizeof(mh));
            FILE *bf = fopen(bad_path, "wb");
            if (bf) { (void)fwrite(mut, 1u, fsz, bf); fclose(bf); }
            q4_vlocr_engine_t *eng = NULL;
            CHECK(patched && q4_vlocr_open(bad_path, NULL, &eng) == Q4_VLOCR_ERR_FORMAT && eng == NULL,
                  "P1 regression: signed non-overlapping 1D ViT bias with Q8_ROW qtype rejected fail-closed");
        }

        /* Regression 2 (P0): prefill_multimodal NULL deref + u32 total_tok / grid_y*grid_x wrap guards */
        {
            q4_vlocr_opts_t opts;
            q4_vlocr_opts_default(&opts);
            opts.max_context_len = 64u;
            q4_vlocr_engine_t *eng = NULL;
            CHECK(q4_vlocr_open(good_path, &opts, &eng) == Q4_VLOCR_OK && eng != NULL,
                  "open good .q4vo for prefill_multimodal adversarial guards");
            if (eng) {
                q4_vlocr_header_t gh;
                q4_vlocr_get_header(eng, &gh);
                float dummy_vec[64];
                memset(dummy_vec, 0, sizeof(dummy_vec));
                q4_vlocr_vit_emb_t emb;
                memset(&emb, 0, sizeof(emb));
                emb.data     = dummy_vec;
                emb.n_tokens = 1u;
                emb.grid_t   = 1u;
                emb.grid_y   = 1u;
                emb.grid_x   = 1u;
                emb.out_dim  = gh.llm_hidden_size;

                const int32_t pref[1] = { 1 };
                CHECK(q4_vlocr_prefill_multimodal(eng, NULL, 1u, &emb, NULL, 0u, NULL) == Q4_VLOCR_ERR_ARG,
                      "P0 regression: NULL prefix_tokens with n_prefix=1 rejected");
                CHECK(q4_vlocr_prefill_multimodal(eng, pref, 1u, &emb, NULL, 1u, NULL) == Q4_VLOCR_ERR_ARG,
                      "P0 regression: NULL suffix_tokens with n_suffix=1 rejected");
                CHECK(q4_vlocr_prefill_multimodal(eng, pref, 0xFFFFFFFDu, &emb, NULL, 0u, NULL) == Q4_VLOCR_ERR_CTX,
                      "P0 regression: n_prefix u32 wrap rejected with ERR_CTX");
                emb.grid_y = 0x10001u;
                emb.grid_x = 0xFFFF0001u;
                emb.n_tokens = 1u;
                CHECK(q4_vlocr_prefill_multimodal(eng, NULL, 0u, &emb, NULL, 0u, NULL) == Q4_VLOCR_ERR_ARG,
                      "P0 regression: grid_y * grid_x u32 wrap rejected with ERR_ARG");

                uint8_t tiny_rgba[16u * 16u * 4u];
                memset(tiny_rgba, 200, sizeof(tiny_rgba));
                q4_vlocr_result_t rtmp;
                CHECK(q4_vlocr_recognize_rgba(eng, tiny_rgba, 16u, 16u, NULL, 1u, NULL, 0u,
                                              NULL, NULL, NULL, &rtmp) == Q4_VLOCR_ERR_ARG,
                      "P0 regression: recognize_rgba rejects NULL prefix with n_prefix=1");
                CHECK(q4_vlocr_recognize_tiled_rgba(eng, tiny_rgba, 16u, 16u, NULL, NULL, 0u,
                                                    NULL, 1u, NULL, NULL, NULL, &rtmp) == Q4_VLOCR_ERR_ARG,
                      "P0 regression: recognize_tiled_rgba rejects NULL suffix with n_suffix=1");

                /* Regression 6a (P2): custom stop_token_ids[] terminates generation cleanly */
                q4_vlocr_gen_opts_t go;
                q4_vlocr_gen_opts_default(&go);
                go.max_new_tokens = 4u;
                q4_vlocr_result_t r1;
                if (q4_vlocr_recognize_rgba(eng, tiny_rgba, 16u, 16u, pref, 1u, NULL, 0u,
                                            &go, NULL, NULL, &r1) == Q4_VLOCR_OK && r1.n_tokens > 0u) {
                    const int32_t first_tok = r1.token_ids[0];
                    go.n_stop_tokens     = 1u;
                    go.stop_token_ids[0] = first_tok;
                    q4_vlocr_result_t r2;
                    CHECK(q4_vlocr_recognize_rgba(eng, tiny_rgba, 16u, 16u, pref, 1u, NULL, 0u,
                                                  &go, NULL, NULL, &r2) == Q4_VLOCR_OK &&
                          r2.n_tokens == 0u && r2.stopped_by_eos,
                          "P2 regression: custom stop_token_ids[] stops immediately with stopped_by_eos=true");
                    q4_vlocr_result_free(&r2);
                }
                q4_vlocr_result_free(&r1);
                q4_vlocr_close(eng);
            }
        }
        free(mut);
    }
    free(orig);
    (void)remove(good_path);
    (void)remove(bad_path);
}

/* =========================================================================
 * Test 4: [0, 1000) Grounding BBox + RTL Arabic Markdown/HTML Table -> PDF 1.4
 * ========================================================================= */

static bool find_bytes(const uint8_t *hay, size_t hay_len, const char *needle) {
    const size_t nlen = strlen(needle);
    if (nlen == 0u) return true;
    if (!hay || hay_len < nlen) return false;
    for (size_t i = 0u; i + nlen <= hay_len; i++) {
        if (memcmp(hay + i, needle, nlen) == 0) return true;
    }
    return false;
}

static void test_bbox_table_pdf_bridge(void) {
    printf("[vlocr-test] 4. [0,1000) Grounding BBox + Arabic Tashkeel + HTML/MD Table -> Searchable PDF 1.4...\n");

    /* 4a. OvisOCR3 JSON structured output (Arabic + Tashkeel + HTML table + LaTeX + \uXXXX) */
    const char *ovis_json =
        "```json\n"
        "[\n"
        "  {\"bbox\": [100, 40, 900, 110], \"type\": \"title\", \"text\": \"\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 \xD8\xA7\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 \xD8\xA7\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x92\xD9\x85\xD9\x8E\xD9\xB0\xD9\x86\xD9\x90 \xD8\xA7\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x90\xD9\x8A\xD9\x85\xD9\x90\"},\n"
        "  {\"bbox_2d\": [50, 150, 950, 450], \"category\": \"table\", \"content\": \"<table><tr><th>\xD8\xA7\xD9\x84\xD8\xA8\xD9\x8A\xD8\xA7\xD9\x86</th><th>\xD8\xA7\xD9\x84\xD9\x82\xD9\x8A\xD9\x85\xD8\xA9 &amp; \xD8\xA7\xD9\x84\xD8\xB9\xD8\xAF\xD8\xAF</th></tr><tr><td>\xD9\x83\xD8\xAA\xD8\xA7\xD8\xA8</td><td>&#x0661;&#x0660;&#x0660;</td></tr></table>\"},\n"
        "  {\"box\": [920, 600, 80, 500], \"label\": \"formula\", \"markdown\": \"$$E = mc^2$$ \\u0627\\u0644\\u0639\\u0631\\u0628\\u064A\\u0629\"}\n"
        "]\n"
        "```\n";

    q4_vlocr_doc_t doc;
    CHECK(q4_vlocr_parse_grounded_output(ovis_json, 1000u, 2000u, &doc) == Q4_OCR_OK,
          "parse OvisOCR3 JSON grounded output");
    CHECK(doc.n_blocks == 3u, "parsed 3 grounded blocks");
    if (doc.n_blocks == 3u) {
        CHECK(doc.blocks[0].type == Q4_VLOCR_BLK_HEADING &&
              fabsf(doc.blocks[0].box_px.x0 - 100.0f) < 1e-3f &&
              fabsf(doc.blocks[0].box_px.y1 - 220.0f) < 1e-3f,
              "block 0 heading bbox scaled to 1000x2000 px");
        CHECK(doc.blocks[1].type == Q4_VLOCR_BLK_TABLE &&
              strstr(doc.blocks[1].plain_text, "\t") != NULL &&
              strstr(doc.blocks[1].plain_text, "&") != NULL &&
              strstr(doc.blocks[1].plain_text, "<table") == NULL,
              "block 1 HTML table stripped & entities decoded");
        CHECK(doc.blocks[2].type == Q4_VLOCR_BLK_FORMULA &&
              fabsf(doc.blocks[2].box_px.x0 - 80.0f) < 1e-3f &&
              fabsf(doc.blocks[2].box_px.y0 - 1000.0f) < 1e-3f &&
              strstr(doc.blocks[2].plain_text, "\xD8\xA7\xD9\x84\xD8\xB9\xD8\xB1\xD8\xA8\xD9\x8A\xD8\xA9") != NULL,
              "block 2 reversed bbox normalized & JSON \\uXXXX Arabic decoded");
    }

    /* Convert doc -> page_result & verify expanded table rows */
    q4_ocr_page_result_t page;
    CHECK(q4_vlocr_doc_to_page_result(&doc, &page) == Q4_OCR_OK, "doc -> page_result");
    CHECK(page.n_lines == 4u && page.text != NULL, "3 blocks (2-row table) -> 4 searchable lines");
    q4_ocr_page_result_free(&page);
    q4_vlocr_doc_free(&doc);

    /* 4b. Inline [x1, y1, x2, y2] grounded lines */
    const char *inline_txt = "[100, 100, 900, 200] \xD8\xA7\xD9\x84\xD8\xB3\xD9\x84\xD8\xA7\xD9\x85 \xD8\xB9\xD9\x84\xD9\x8A\xD9\x83\xD9\x85\n[[100, 250, 900, 350]] Hello 2026\n";
    CHECK(q4_vlocr_parse_grounded_output(inline_txt, 800u, 1000u, &doc) == Q4_OCR_OK && doc.n_blocks == 2u,
          "inline [x1,y1,x2,y2] & [[x1,y1,x2,y2]] grounded lines parsed");
    q4_vlocr_doc_free(&doc);

    /* 4c. Ungrounded Markdown pipe table + heading fallback (per-line block types!) */
    const char *md_tbl = "# \xD8\xAA\xD9\x82\xD8\xB1\xD9\x8A\xD8\xB1\n| **\xD8\xA7\xD9\x84\xD8\xB5\xD9\x86\xD9\x81** | \xD8\xA7\xD9\x84\xD8\xB3\xD8\xB9\xD8\xB1 |\n|---|---|\n| \xD9\x82\xD9\x84\xD9\x85 | 15 |\n";
    CHECK(q4_vlocr_parse_grounded_output(md_tbl, 600u, 800u, &doc) == Q4_OCR_OK && doc.n_blocks == 3u &&
          doc.blocks[0].type == Q4_VLOCR_BLK_HEADING &&
          doc.blocks[1].type == Q4_VLOCR_BLK_TABLE &&
          doc.blocks[2].type == Q4_VLOCR_BLK_TABLE,
          "Markdown heading + pipe table parsed with accurate per-line block types");
    q4_vlocr_doc_free(&doc);

    /* 4c-reg5a (P1): Pass-3 HTML table MUST NOT double-decode cell contents or drop tabs */
    {
        const char *html_edge =
            "<table><tr><td># Title</td><td>2**3**4</td></tr>"
            "<tr><td>&lt;td&gt;X&lt;/td&gt;</td><td>---</td></tr></table>";
        CHECK(q4_vlocr_parse_grounded_output(html_edge, 800u, 1000u, &doc) == Q4_OCR_OK &&
              doc.n_blocks == 2u &&
              strcmp(doc.blocks[0].plain_text, "# Title\t2**3**4") == 0 &&
              strcmp(doc.blocks[1].plain_text, "<td>X</td>\t---") == 0,
              "P1 regression: HTML table cell contents decoded ONCE with exact tabs preserved");
        q4_vlocr_doc_free(&doc);
    }

    /* 4c-reg5b (P1): Malformed bbox in JSON recovers cleanly and preserves subsequent valid blocks */
    {
        const char *rec_json =
            "[{\"bbox\":[10,20,\"bad\",40],\"text\":\"skip\"},"
            "{\"bbox\":[50,60,300,120],\"text\":\"kept\"}]";
        CHECK(q4_vlocr_parse_grounded_output(rec_json, 800u, 1000u, &doc) == Q4_OCR_OK &&
              doc.n_blocks == 1u &&
              strcmp(doc.blocks[0].plain_text, "kept") == 0,
              "P1 regression: malformed JSON bbox recovers cleanly to parse next valid block");
        q4_vlocr_doc_free(&doc);
    }

    /* 4c-adv. Malformed / truncated JSON & huge float overflow never hang or crash */
    const char *bad_jsons[] = {
        "{\"k\":\"unterminated",
        "[{\"bbox\":[1e50,0,10,10],\"text\":\"hi\"}]",
        "[{\"a\": \"unterm",
        "[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[",
        "{\"blocks\":[{\"bbox\":[0,0,100,100],\"bad\":123,\"text\":\"ok\"}]}"
    };
    for (size_t i = 0u; i < sizeof(bad_jsons) / sizeof(bad_jsons[0]); i++) {
        q4_vlocr_doc_t bdoc;
        CHECK(q4_vlocr_parse_grounded_output(bad_jsons[i], 400u, 400u, &bdoc) == Q4_OCR_OK,
              "malformed/edge JSON terminates safely");
        q4_vlocr_doc_free(&bdoc);
    }

    /* 4d. Direct Searchable PDF 1.4 export with raw RGB scan + Arabic Tashkeel verification */
    const int pw = 120, ph = 160;
    uint8_t *rgb = (uint8_t *)malloc((size_t)pw * (size_t)ph * 3u);
    CHECK(rgb != NULL, "alloc synthetic RGB page");
    if (rgb) {
        memset(rgb, 245, (size_t)pw * (size_t)ph * 3u);
        char pdf_path[128];
        snprintf(pdf_path, sizeof(pdf_path), "/tmp/test_vlocr_bridge_%ld.pdf", (long)getpid());
        CHECK(q4_vlocr_export_searchable_pdf(ovis_json, rgb, (size_t)pw * (size_t)ph * 3u,
                                             pw, ph, pdf_path) == Q4_OCR_OK,
              "q4_vlocr_export_searchable_pdf succeeds");
        FILE *pf = fopen(pdf_path, "rb");
        CHECK(pf != NULL, "open generated PDF 1.4");
        if (pf) {
            fseek(pf, 0, SEEK_END);
            const long plen = ftell(pf);
            fseek(pf, 0, SEEK_SET);
            uint8_t *pbuf = (uint8_t *)malloc((size_t)plen);
            if (pbuf && fread(pbuf, 1u, (size_t)plen, pf) == (size_t)plen) {
                CHECK(plen > 500 && memcmp(pbuf, "%PDF-1.4\n", 9u) == 0, "valid %PDF-1.4 header");
                CHECK(find_bytes(pbuf, (size_t)plen, "/Identity-H") &&
                      find_bytes(pbuf, (size_t)plen, "/ToUnicode") &&
                      find_bytes(pbuf, (size_t)plen, "/ActualText <FEFF") &&
                      find_bytes(pbuf, (size_t)plen, "06280650") && /* Ba + Kasra UTF-16BE! */
                      find_bytes(pbuf, (size_t)plen, "xref\n0 9\n") &&
                      find_bytes(pbuf, (size_t)plen, "%%EOF"),
                      "PDF 1.4 contains Identity-H, ToUnicode, ActualText Arabic+Tashkeel & xref");
            }
            free(pbuf);
            fclose(pf);
        }
        (void)remove(pdf_path);
        free(rgb);
    }
}

/* =========================================================================
 * Test 5: Uthmani Quranic UTF-8 + Harakat + Dagger Alif + Alif Wasla + Waqf
 *         + End-of-Ayah Round-Trip & High-Res 15-Line Mushaf Strip-Tiling
 * ========================================================================= */

static void test_uthmani_quran_and_mushaf_tiling(void) {
    printf("[vlocr-test] 5. Uthmani Quranic UTF-8 (U+0670/0671/06D6..06ED/06DD) & 15-Line Mushaf Tiling...\n");

    /* Authentic Hafs Uthmani Surah Al-Fatiha + Ayat Al-Kursi excerpt containing:
     *   - Stacked Harakat (Fatha U+064E, Kasra U+0650, Damma U+064F, Shadda U+0651,
     *     Sukun U+0652, Tanween U+064B..064D)
     *   - Dagger Alif (U+0670 = D9 B0), Alif Wasla (U+0671 = D9 B1)
     *   - Waqf pause marks: Sila (U+06D6 = DB 96), Qila (U+06D7 = DB 97), Jim (U+06DA = DB 9A)
     *   - End-of-Ayah (U+06DD = DB 9D) + Arabic-Indic digits */
    const char *uthmani_ayah =
        "\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 "
        "\xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 "
        "\xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x92\xD9\x85\xD9\x8E\xD9\xB0\xD9\x86\xD9\x90 "
        "\xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x90\xD9\x8A\xD9\x85\xD9\x90 "
        "\xDB\x9D\xD9\xA1 "
        "\xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x8F \xD9\x84\xD9\x8E\xD8\xA7\xD9\x93 "
        "\xD8\xA5\xD9\x90\xD9\x84\xD9\x8E\xD9\xB0\xD9\x87\xD9\x8E \xD8\xA5\xD9\x90\xD9\x84\xD9\x91\xD9\x8E\xD8\xA7 "
        "\xD9\x87\xD9\x8F\xD9\x88\xD9\x8E \xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x8A\xD9\x91\xD9\x8F "
        "\xD9\xB1\xD9\x84\xD9\x92\xD9\x82\xD9\x8E\xD9\x8A\xD9\x91\xD9\x8F\xD9\x88\xD9\x85\xD9\x8F\xDB\x9A "
        "\xD9\x88\xD9\x8E\xD8\xB3\xD9\x90\xD8\xB9\xD9\x8E \xD9\x83\xD9\x8F\xD8\xB1\xD9\x92\xD8\xB3\xD9\x90\xD9\x8A\xD9\x91\xD9\x8F\xD9\x87\xD9\x8F\xDB\x96 "
        "\xD8\xB9\xD9\x8E\xD9\x84\xD9\x8E\xD9\x8A\xD9\x92\xD9\x87\xD9\x90\xD9\x85\xD9\x92\xDB\x97 "
        "\xDB\x9D\xD9\xA2";

    q4_vlocr_uthmani_counts_t uc;
    q4_vlocr_count_uthmani_marks(uthmani_ayah, &uc);
    CHECK(uc.base_arabic >= 40u, "Uthmani counter detects Arabic base letters");
    CHECK(uc.tashkeel >= 40u,    "Uthmani counter detects stacked Harakat/Shadda/Sukun/Maddah");
    CHECK(uc.dagger_alif == 2u,  "Uthmani counter detects U+0670 Dagger Alif (2x)");
    CHECK(uc.alif_wasla == 6u,   "Uthmani counter detects U+0671 Alif Wasla (6x)");
    CHECK(uc.waqf_marks == 3u,   "Uthmani counter detects U+06D6/U+06D7/U+06DA Waqf marks (3x)");
    CHECK(uc.end_of_ayah == 2u,  "Uthmani counter detects U+06DD End-of-Ayah (2x)");

    /* 5a. Grounded [0,1000) JSON -> Parse -> PDF 1.4 must preserve 100% of Uthmani codepoints verbatim! */
    char ujson[2048];
    snprintf(ujson, sizeof(ujson),
             "[{\"bbox\":[60,80,940,220],\"type\":\"text\",\"text\":\"%s\"}]",
             uthmani_ayah);
    q4_vlocr_doc_t udoc;
    CHECK(q4_vlocr_parse_grounded_output(ujson, 1200u, 2400u, &udoc) == Q4_OCR_OK && udoc.n_blocks == 1u,
          "parse Uthmani Quran grounded JSON");
    if (udoc.n_blocks == 1u) {
        CHECK(strcmp(udoc.blocks[0].plain_text, uthmani_ayah) == 0,
              "100% verbatim byte-for-byte Uthmani UTF-8 preservation (0 marks stripped!)");
        q4_vlocr_uthmani_counts_t uc2;
        q4_vlocr_count_uthmani_marks(udoc.blocks[0].plain_text, &uc2);
        CHECK(uc2.dagger_alif == uc.dagger_alif &&
              uc2.alif_wasla  == uc.alif_wasla &&
              uc2.tashkeel    == uc.tashkeel &&
              uc2.waqf_marks  == uc.waqf_marks &&
              uc2.end_of_ayah == uc.end_of_ayah,
              "all Uthmani marks preserved identically after parsing");
    }
    q4_vlocr_doc_free(&udoc);

    /* Export Uthmani Quran page to Searchable PDF 1.4 and verify UTF-16BE codepoints */
    {
        const int pw = 120, ph = 200;
        uint8_t *rgb = (uint8_t *)malloc((size_t)pw * (size_t)ph * 3u);
        CHECK(rgb != NULL, "alloc Quran PDF RGB page");
        if (rgb) {
            memset(rgb, 250, (size_t)pw * (size_t)ph * 3u);
            char qpdf[128];
            snprintf(qpdf, sizeof(qpdf), "/tmp/test_vlocr_uthmani_%ld.pdf", (long)getpid());
            CHECK(q4_vlocr_export_searchable_pdf(ujson, rgb, (size_t)pw * (size_t)ph * 3u,
                                                 pw, ph, qpdf) == Q4_OCR_OK,
                  "export Uthmani Quran Searchable PDF 1.4");
            FILE *pf = fopen(qpdf, "rb");
            if (pf) {
                fseek(pf, 0, SEEK_END);
                const long plen = ftell(pf);
                fseek(pf, 0, SEEK_SET);
                uint8_t *pbuf = (uint8_t *)malloc((size_t)plen);
                if (pbuf && fread(pbuf, 1u, (size_t)plen, pf) == (size_t)plen) {
                    /* Verify U+0670 (0670), U+0671 (0671), U+06D6 (06D6), U+06D7 (06D7),
                     * U+06DA (06DA), U+06DD (06DD), Shadda+Fatha (0651064E), and zero-width /W [0] */
                    CHECK(find_bytes(pbuf, (size_t)plen, "0670") &&
                          find_bytes(pbuf, (size_t)plen, "0671") &&
                          find_bytes(pbuf, (size_t)plen, "06D6") &&
                          find_bytes(pbuf, (size_t)plen, "06D7") &&
                          find_bytes(pbuf, (size_t)plen, "06DA") &&
                          find_bytes(pbuf, (size_t)plen, "06DD") &&
                          find_bytes(pbuf, (size_t)plen, "0651064E") &&
                          find_bytes(pbuf, (size_t)plen, " [0] "),
                          "Quran Searchable PDF preserves 0670/0671/06D6/06D7/06DA/06DD + zero-width /W");
                }
                free(pbuf);
                fclose(pf);
            }
            (void)remove(qpdf);
            free(rgb);
        }
    }

    /* 5b. High-Res 15-Line Mushaf Vertical Strip-Tiling (ink-valley snapping = 0 sliced lines!) */
    {
        const uint32_t mw = 1200u, mh = 2400u;
        uint8_t *mushaf = (uint8_t *)malloc((size_t)mw * (size_t)mh * 4u);
        CHECK(mushaf != NULL, "alloc synthetic 15-line 1200x2400 Mushaf page");
        if (mushaf) {
            memset(mushaf, 255, (size_t)mw * (size_t)mh * 4u);
            /* Draw 15 dense dark Arabic text bands (height 90 px each, 65 px whitespace valleys) */
            for (uint32_t line = 0u; line < 15u; line++) {
                const uint32_t y_start = 60u + line * 155u;
                for (uint32_t y = y_start; y < y_start + 90u && y < mh; y++) {
                    uint8_t *row = mushaf + (size_t)y * mw * 4u;
                    for (uint32_t x = 100u; x < mw - 100u; x++) {
                        row[x * 4u + 0u] = 20u;
                        row[x * 4u + 1u] = 20u;
                        row[x * 4u + 2u] = 20u;
                    }
                }
            }
            q4_vlocr_strip_t strips[16];
            uint32_t n_strips = 0u;
            CHECK(q4_vlocr_plan_vertical_strips(mushaf, mw, mh, 1048576u, NULL,
                                                strips, 16u, &n_strips) == Q4_VLOCR_OK,
                  "plan_vertical_strips succeeds on 15-line 1200x2400 Mushaf");
            CHECK(n_strips >= 2u && n_strips <= 8u, "1200x2400 page automatically splits into >= 2 strips");
            bool clean_valleys = (strips[0].y0 == 0u && strips[n_strips - 1u].y1 == mh);
            for (uint32_t s = 0u; s + 1u < n_strips; s++) {
                if (strips[s].valley_ink != 0u) clean_valleys = false;
                if (strips[s].y1 < strips[s + 1u].y0) clean_valleys = false; /* continuous/overlapping */
            }
            CHECK(clean_valleys, "every Mushaf strip cut lands in 0-ink whitespace valley (0 sliced diacritics!)");
            free(mushaf);
        }
    }

    /* 5c. Live end-to-end q4_vlocr_recognize_tiled_rgba() on tall multi-strip page */
    {
        char tpath[128];
        snprintf(tpath, sizeof(tpath), "/tmp/test_vlocr_tiled_%ld.q4vo", (long)getpid());
        CHECK(write_synthetic_q4vo(tpath, 26u, Q4_VLOCR_NUQTA_08B_GQA_MASK,
                                   Q4_VLOCR_QT_W4_G64, true, 9001u) == 0,
              "write 26L Nuqta .q4vo for tiled Mushaf test");
        q4_vlocr_opts_t opts;
        q4_vlocr_opts_default(&opts);
        opts.num_threads         = 2u;
        opts.max_context_len     = 128u;
        opts.override_min_pixels = true;
        opts.img_min_pixels      = 64u;
        opts.img_max_pixels      = 512u;

        q4_vlocr_engine_t *eng = NULL;
        CHECK(q4_vlocr_open(tpath, &opts, &eng) == Q4_VLOCR_OK && eng != NULL,
              "open 26L Nuqta for tiled recognize");
        if (eng) {
            const uint32_t tw = 16u, th = 48u;
            uint8_t *tall_rgba = (uint8_t *)malloc((size_t)tw * (size_t)th * 4u);
            if (tall_rgba) {
                memset(tall_rgba, 255, (size_t)tw * (size_t)th * 4u);
                for (uint32_t y = 4u; y < 12u; y++)
                    memset(tall_rgba + (size_t)y * tw * 4u, 25, (size_t)tw * 4u);
                for (uint32_t y = 32u; y < 40u; y++)
                    memset(tall_rgba + (size_t)y * tw * 4u, 25, (size_t)tw * 4u);

                q4_vlocr_strip_opts_t so;
                q4_vlocr_strip_opts_default(&so);
                so.max_strip_height = 24u;
                so.overlap_px       = 4u;
                so.valley_search_px = 6u;

                q4_vlocr_gen_opts_t go;
                q4_vlocr_gen_opts_default(&go);
                go.max_new_tokens = 4u;
                const int32_t pref[1] = { 58 };
                const int32_t suff[1] = { 1 };
                q4_vlocr_result_t tres;
                stream_acc_t sacc;
                memset(&sacc, 0, sizeof(sacc));
                sacc.all_valid_utf8 = true;
                CHECK(q4_vlocr_recognize_tiled_rgba(eng, tall_rgba, tw, th, &so,
                                                    pref, 1u, suff, 1u, &go,
                                                    test_stream_cb, &sacc, &tres) == Q4_VLOCR_OK,
                      "q4_vlocr_recognize_tiled_rgba succeeds across strips");
                CHECK(tres.stats.n_strips == 2u &&
                      tres.stats.vit_mapped_bytes == 0ULL &&
                      tres.stats.vit_unmap_count == 2u &&
                      sacc.all_valid_utf8 &&
                      strcmp(sacc.buf, tres.text) == 0,
                      "tiled Mushaf ran 2 strips, 0 B ViT resident, streamed text matches res.text with newline sep");
                q4_vlocr_result_free(&tres);
                free(tall_rgba);
            }
            q4_vlocr_close(eng);
        }
        (void)remove(tpath);
    }
}

/* =========================================================================
 * Optional CLI Mode: --eval-q4vo <path> (Python -> C11 Live Round-Trip!)
 * ========================================================================= */

static int run_eval_q4vo_cli(const char *q4vo_path) {
    q4_vlocr_opts_t opts;
    q4_vlocr_opts_default(&opts);
    opts.num_threads         = 2u;
    opts.max_context_len     = 128u;
    opts.override_min_pixels = true;
    opts.img_min_pixels      = 64u;
    opts.img_max_pixels      = 1024u;
    opts.verify_sha256       = true;

    q4_vlocr_engine_t *eng = NULL;
    int rc = q4_vlocr_open(q4vo_path, &opts, &eng);
    if (rc != Q4_VLOCR_OK || !eng) {
        fprintf(stderr, "q4_vlocr_open failed rc=%d on %s\n", rc, q4vo_path);
        return 1;
    }

    q4_vlocr_header_t hdr;
    q4_vlocr_get_header(eng, &hdr);
    uint8_t rgba[16u * 16u * 4u];
    for (uint32_t i = 0u; i < 16u * 16u; i++) {
        rgba[i * 4u + 0u] = (uint8_t)((i * 7u) & 255u);
        rgba[i * 4u + 1u] = (uint8_t)((i * 13u) & 255u);
        rgba[i * 4u + 2u] = (uint8_t)((i * 29u) & 255u);
        rgba[i * 4u + 3u] = 255u;
    }
    const int32_t pref[1] = { hdr.bos_token_id };
    const int32_t suff[1] = { 1 };
    q4_vlocr_gen_opts_t go;
    q4_vlocr_gen_opts_default(&go);
    go.max_new_tokens = 8u;

    q4_vlocr_result_t res;
    rc = q4_vlocr_recognize_rgba(eng, rgba, 16u, 16u, pref, 1u, suff, 1u, &go, NULL, NULL, &res);
    if (rc != Q4_VLOCR_OK) {
        fprintf(stderr, "q4_vlocr_recognize_rgba failed rc=%d\n", rc);
        q4_vlocr_close(eng);
        return 2;
    }
    printf("{\"ok\":true,\"arch\":\"%s\",\"llm_layers\":%u,\"gdn_layers\":%u,\"gqa_layers\":%u,"
           "\"gqa_layer_mask\":\"0x%08llx\",\"vit_mapped_bytes\":%llu,\"vit_unmap_count\":%u,"
           "\"sha256_verified\":%s,\"vit_tokens\":%u,\"generated_tokens\":%u}\n",
           hdr.arch_name,
           (unsigned int)hdr.llm_num_layers,
           (unsigned int)res.stats.gdn_layers,
           (unsigned int)res.stats.gqa_layers,
           (unsigned long long)hdr.gqa_layer_mask,
           (unsigned long long)res.stats.vit_mapped_bytes,
           (unsigned int)res.stats.vit_unmap_count,
           res.stats.sha256_verified ? "true" : "false",
           (unsigned int)res.stats.vit_tokens,
           (unsigned int)res.n_tokens);

    q4_vlocr_result_free(&res);
    q4_vlocr_close(eng);
    return 0;
}

/* =========================================================================
 * Test 6: Full C11 MushafStripTiler (Page Crop, Spine Shadow Norm, +/-2.5 deg
 *         Deskew, Diacritic-Merge Guard, Tight X Crop, Single-Pass Gate) +
 *         Anchored Arabic Uthmani Overlap Stitcher + Adversarial Fail-Closed
 * ========================================================================= */

static uint32_t count_substr_occurrences(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return 0u;
    const size_t nlen = strlen(needle);
    uint32_t cnt = 0u;
    const char *p = hay;
    while ((p = strstr(p, needle)) != NULL) {
        cnt++;
        p += nlen;
    }
    return cnt;
}

static uint32_t count_nonempty_lines(const char *s) {
    if (!s || !s[0]) return 0u;
    uint32_t n = 0u;
    const char *p = s;
    while (*p) {
        while (*p == '\r' || *p == '\n') p++;
        if (!*p) break;
        const char *st = p;
        while (*p && *p != '\r' && *p != '\n') p++;
        if (p > st) n++;
    }
    return n;
}

static void fill_rgba_rect(uint8_t *rgba, uint32_t w, uint32_t h,
                           uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                           uint8_t r, uint8_t g, uint8_t b) {
    if (x1 > w) x1 = w;
    if (y1 > h) y1 = h;
    for (uint32_t y = y0; y < y1; y++) {
        uint8_t *row = rgba + (size_t)y * (size_t)w * 4u;
        for (uint32_t x = x0; x < x1; x++) {
            row[x * 4u + 0u] = r;
            row[x * 4u + 1u] = g;
            row[x * 4u + 2u] = b;
            row[x * 4u + 3u] = 255u;
        }
    }
}

/* Rotate an upright synthetic RGBA page clockwise by tilt_deg (creating a tilted photo) */
static void tilt_synthetic_page(const uint8_t *src, uint32_t w, uint32_t h,
                                float tilt_deg, uint8_t fill_r, uint8_t fill_g, uint8_t fill_b,
                                uint8_t *dst) {
    const float rad = tilt_deg * (3.14159265358979323846f / 180.0f);
    const float c = cosf(rad);
    const float s = sinf(rad);
    const float cx = 0.5f * (float)(w - 1u);
    const float cy = 0.5f * (float)(h - 1u);
    for (uint32_t y = 0u; y < h; y++) {
        const float dy = (float)y - cy;
        uint8_t *drow = dst + (size_t)y * (size_t)w * 4u;
        for (uint32_t x = 0u; x < w; x++) {
            const float dx = (float)x - cx;
            /* Forward tilt of +tilt_deg: inverse sample rotates by -tilt_deg */
            const float xs = cx + dx * c + dy * s;
            const float ys = cy - dx * s + dy * c;
            const int ix = (int)lrintf(xs);
            const int iy = (int)lrintf(ys);
            if (ix < 0 || iy < 0 || ix >= (int)w || iy >= (int)h) {
                drow[x * 4u + 0u] = fill_r;
                drow[x * 4u + 1u] = fill_g;
                drow[x * 4u + 2u] = fill_b;
                drow[x * 4u + 3u] = 255u;
            } else {
                const uint8_t *sp = src + ((size_t)iy * w + (size_t)ix) * 4u;
                drow[x * 4u + 0u] = sp[0];
                drow[x * 4u + 1u] = sp[1];
                drow[x * 4u + 2u] = sp[2];
                drow[x * 4u + 3u] = 255u;
            }
        }
    }
}

static void test_mushaf_tiler_and_anchored_stitcher(void) {
    printf("[vlocr-test] 6. Full C11 MushafStripTiler (Crop/Shadow/Deskew/Diacritic-Merge/Tight-X) & Anchored Stitcher...\n");

    /* ---------------------------------------------------------------------
     * 6a. 15-Line Madinah Mushaf + 30 Floating Diacritic Satellite Rows
     *     + Ornamental Frame Rules -> 0 Sliced Diacritics & Tight X Crop!
     * --------------------------------------------------------------------- */
    {
        const uint32_t mw = 1200u, mh = 2400u;
        uint8_t *page = (uint8_t *)malloc((size_t)mw * (size_t)mh * 4u);
        CHECK(page != NULL, "6a: alloc 1200x2400 15-line Mushaf page with diacritic satellites");
        if (page) {
            fill_rgba_rect(page, mw, mh, 0u, 0u, mw, mh, 248u, 245u, 238u);

            /* Thin 4px ornamental Mushaf border box (should be ignored by line & tight-X detectors!) */
            fill_rgba_rect(page, mw, mh, 60u, 24u, 1140u, 28u, 45u, 40u, 35u);
            fill_rgba_rect(page, mw, mh, 60u, 2372u, 1140u, 2376u, 45u, 40u, 35u);
            fill_rgba_rect(page, mw, mh, 60u, 24u, 64u, 2376u, 45u, 40u, 35u);
            fill_rgba_rect(page, mw, mh, 1136u, 24u, 1140u, 2376u, 45u, 40u, 35u);

            uint32_t sat_top_y0[15], sat_bot_y1[15];
            for (uint32_t i = 0u; i < 15u; i++) {
                const uint32_t body_y0 = 96u + i * 150u;
                const uint32_t body_y1 = body_y0 + 56u;
                /* Floating top Tashkeel / Shadda / Dagger Alif / Waqf satellite (12px < 0.45*56px) */
                const uint32_t st_y0 = body_y0 - 20u;
                const uint32_t st_y1 = body_y0 - 8u;
                /* Floating bottom Kasra / Tanween satellite (10px < 0.45*56px) */
                const uint32_t sb_y0 = body_y1 + 7u;
                const uint32_t sb_y1 = body_y1 + 17u;
                sat_top_y0[i] = st_y0;
                sat_bot_y1[i] = sb_y1;

                /* Word blocks spanning [180 .. 1020) */
                for (uint32_t x = 180u; x < 1020u; x += 64u) {
                    const uint32_t wx1 = (x + 48u < 1020u) ? (x + 48u) : 1020u;
                    fill_rgba_rect(page, mw, mh, x, body_y0, wx1, body_y1, 22u, 22u, 24u);
                    /* Floating above-line diacritic marks (Waqf/Shadda/Dagger-Alif) */
                    fill_rgba_rect(page, mw, mh, x + 8u, st_y0, x + 28u, st_y1, 25u, 25u, 28u);
                    /* Floating below-line Kasra marks */
                    fill_rgba_rect(page, mw, mh, x + 16u, sb_y0, x + 34u, sb_y1, 25u, 25u, 28u);
                }
            }

            q4_vlocr_line_band_t lines[64];
            uint32_t n_lines = 0u, sat_merged = 0u;
            float med_h = 0.0f, med_pitch = 0.0f;
            CHECK(q4_vlocr_detect_mushaf_lines(page, mw, mh, lines, 64u,
                                               &n_lines, &sat_merged, &med_h, &med_pitch) == Q4_VLOCR_OK,
                  "6a: detect_mushaf_lines succeeds on 15-line + 30-satellite Mushaf");
            CHECK(n_lines == 15u, "6a: exact 15 Arabic lines detected (NOT 45!)");
            CHECK(sat_merged == 30u, "6a: all 30 floating diacritic satellite rows merged into parent lines");
            bool all_sats_enclosed = (n_lines == 15u);
            for (uint32_t i = 0u; i < 15u && all_sats_enclosed; i++) {
                if (lines[i].y0 > sat_top_y0[i] + 1u || lines[i].y1 + 1u < sat_bot_y1[i]) {
                    all_sats_enclosed = false;
                }
            }
            CHECK(all_sats_enclosed, "6a: every parent line band strictly encloses its above & below diacritics");

            q4_vlocr_mushaf_plan_t plan;
            CHECK(q4_vlocr_mushaf_preprocess_rgba(page, mw, mh, 1048576u, 786432u, NULL, &plan) == Q4_VLOCR_OK,
                  "6a: mushaf_preprocess_rgba succeeds on 15-line Mushaf");
            CHECK(plan.triggered_tiling && plan.n_strips == 4u && plan.n_lines == 15u,
                  "6a: 15-line Mushaf automatically tiles into 4 overlapping 5-line strips");

            bool zero_sliced_diac = true;
            bool all_diac_ge_30 = true;
            bool tight_x_trimmed = true;
            for (uint32_t s = 0u; s < plan.n_strips; s++) {
                const q4_vlocr_mushaf_strip_img_t *st = &plan.strips[s];
                if (st->est_diacritic_px < 30.0f) all_diac_ge_30 = false;
                /* Tight horizontal crop must strip decorative side frames without clipping x=180..1020 */
                if (st->src_box.x0 < 120u || st->src_box.x0 > 180u ||
                    st->src_box.x1 < 1020u || st->src_box.x1 > 1080u) {
                    tight_x_trimmed = false;
                }
                if (s + 1u < plan.n_strips && st->valley_ink != 0u) zero_sliced_diac = false;
                /* Verify strip cut y0/y1 NEVER intersects any of the 15 lines or 30 diacritic satellites! */
                for (uint32_t i = 0u; i < 15u; i++) {
                    if (st->src_box.y0 > sat_top_y0[i] && st->src_box.y0 < sat_bot_y1[i]) {
                        zero_sliced_diac = false;
                    }
                    if (st->src_box.y1 > sat_top_y0[i] && st->src_box.y1 < sat_bot_y1[i]) {
                        zero_sliced_diac = false;
                    }
                }
            }
            CHECK(zero_sliced_diac, "6a: ZERO sliced lines or diacritic satellites across all 4 strips!");
            CHECK(all_diac_ge_30, "6a: every strip preserves min_diacritic_px >= 30 px!");
            CHECK(tight_x_trimmed, "6a: per-strip tight horizontal [min_x, max_x] trims margins without clipping text!");
            q4_vlocr_mushaf_plan_free(&plan);
            free(page);
        }
    }

    /* ---------------------------------------------------------------------
     * 6b. Automatic Single-Pass vs Tiled Gate:
     *     - <= 8 lines with projected_diacritic_px >= 24.0 -> single-pass
     *     - 10 lines -> tiled (min_diacritic_px >= 30 px)
     *     - 8 small/dense lines with projected_diacritic_px < 24.0 -> tiled
     * --------------------------------------------------------------------- */
    {
        /* 7-line sparse page (1200x1400, pitch=175px -> proj_diac >= 40px) => single-pass! */
        const uint32_t sw = 1200u, sh = 1400u;
        uint8_t *sparse = (uint8_t *)malloc((size_t)sw * (size_t)sh * 4u);
        CHECK(sparse != NULL, "6b: alloc 7-line sparse Mushaf page");
        if (sparse) {
            fill_rgba_rect(sparse, sw, sh, 0u, 0u, sw, sh, 248u, 248u, 245u);
            for (uint32_t i = 0u; i < 7u; i++) {
                const uint32_t y0 = 110u + i * 175u;
                fill_rgba_rect(sparse, sw, sh, 160u, y0, 1040u, y0 + 62u, 20u, 20u, 20u);
            }
            q4_vlocr_mushaf_plan_t splan;
            CHECK(q4_vlocr_mushaf_preprocess_rgba(sparse, sw, sh, 1048576u, 786432u, NULL, &splan) == Q4_VLOCR_OK,
                  "6b: preprocess 7-line sparse page succeeds");
            CHECK(splan.n_lines == 7u && splan.projected_full_diacritic_px >= 24.0f &&
                  !splan.triggered_tiling && splan.n_strips == 1u,
                  "6b: <= 8-line page with projected_diacritic_px >= 24.0 stays single-pass");
            q4_vlocr_mushaf_plan_free(&splan);
            free(sparse);
        }

        /* 8-line dense-small page (1600x2400, tight pitch 105px -> proj_diac ~= 17px < 24px) => auto-tiles! */
        const uint32_t dw = 1600u, dh = 2400u;
        uint8_t *lowdpi = (uint8_t *)malloc((size_t)dw * (size_t)dh * 4u);
        CHECK(lowdpi != NULL, "6b: alloc 8-line small-pitch page (proj_diac < 24px)");
        if (lowdpi) {
            fill_rgba_rect(lowdpi, dw, dh, 0u, 0u, dw, dh, 248u, 248u, 245u);
            for (uint32_t i = 0u; i < 8u; i++) {
                const uint32_t y0 = 300u + i * 105u;
                fill_rgba_rect(lowdpi, dw, dh, 220u, y0, 1380u, y0 + 46u, 20u, 20u, 20u);
            }
            q4_vlocr_mushaf_plan_t dplan;
            CHECK(q4_vlocr_mushaf_preprocess_rgba(lowdpi, dw, dh, 1048576u, 786432u, NULL, &dplan) == Q4_VLOCR_OK,
                  "6b: preprocess 8-line small-pitch page succeeds");
            CHECK(dplan.n_lines == 8u && dplan.projected_full_diacritic_px < 24.0f &&
                  dplan.triggered_tiling && dplan.n_strips >= 2u &&
                  dplan.strips[0].est_diacritic_px >= 30.0f,
                  "6b: 8-line page with projected_diacritic_px < 24.0 auto-tiles to >= 30px diacritics");
            q4_vlocr_mushaf_plan_free(&dplan);
            free(lowdpi);
        }
    }

    /* ---------------------------------------------------------------------
     * 6c. Dark Desk Auto-Crop + Book-Spine Shadow Norm + +/-2.5 deg Deskew
     *     + Full Combined Smartphone Mushaf Photo End-to-End Recovery!
     * --------------------------------------------------------------------- */
    {
        /* 6c-1: Dark wooden desk border crop (never clips outer margin text!) */
        const uint32_t pw = 1000u, ph = 1400u;
        uint8_t *photo = (uint8_t *)malloc((size_t)pw * (size_t)ph * 4u);
        CHECK(photo != NULL, "6c-1: alloc dark-desk photo");
        if (photo) {
            fill_rgba_rect(photo, pw, ph, 0u, 0u, pw, ph, 32u, 26u, 20u); /* dark wood desk */
            fill_rgba_rect(photo, pw, ph, 110u, 130u, 890u, 1270u, 238u, 233u, 222u); /* bright page */
            /* Outer-margin text starting only 22px inside page edge */
            for (uint32_t i = 0u; i < 10u; i++) {
                const uint32_t y0 = 160u + i * 104u;
                fill_rgba_rect(photo, pw, ph, 132u, y0, 868u, y0 + 44u, 24u, 24u, 24u);
            }
            q4_vlocr_rect_t cbox;
            bool cropped = false;
            CHECK(q4_vlocr_detect_page_crop(photo, pw, ph, &cbox, &cropped) == Q4_VLOCR_OK && cropped,
                  "6c-1: dark desk border triggers auto foreground page crop");
            CHECK(cbox.x0 >= 80u && cbox.x0 <= 132u && cbox.x1 >= 868u && cbox.x1 <= 920u &&
                  cbox.y0 >= 95u && cbox.y0 <= 160u && cbox.y1 >= 1140u && cbox.y1 <= 1305u,
                  "6c-1: desk border stripped while preserving 100% of outer margin letters");
            free(photo);
        }

        /* 6c-2: Book-spine shadow + directional lamp gradient normalization */
        const uint32_t iw = 640u, ih = 960u;
        uint8_t *shadow = (uint8_t *)malloc((size_t)iw * (size_t)ih * 4u);
        uint8_t *normed = (uint8_t *)malloc((size_t)iw * (size_t)ih * 4u);
        CHECK(shadow != NULL && normed != NULL, "6c-2: alloc spine-shadow page");
        if (shadow && normed) {
            for (uint32_t y = 0u; y < ih; y++) {
                uint8_t *row = shadow + (size_t)y * iw * 4u;
                for (uint32_t x = 0u; x < iw; x++) {
                    /* Strong book-spine shadow on left (105) brightening to lamp on right (246) */
                    const float t = (float)x / (float)(iw - 1u);
                    const uint8_t bgv = (uint8_t)(105.0f + 141.0f * t);
                    row[x * 4u + 0u] = bgv;
                    row[x * 4u + 1u] = (uint8_t)(bgv > 4u ? bgv - 3u : bgv);
                    row[x * 4u + 2u] = (uint8_t)(bgv > 10u ? bgv - 8u : bgv);
                    row[x * 4u + 3u] = 255u;
                }
            }
            /* Add delicate 3px dark Harakat strokes on BOTH shadowed spine (x=80) & bright side (x=540) */
            fill_rgba_rect(shadow, iw, ih, 80u,  300u, 110u, 303u, 14u, 14u, 14u);
            fill_rgba_rect(shadow, iw, ih, 540u, 300u, 570u, 303u, 22u, 22u, 22u);

            const uint8_t left_paper_before  = shadow[(400u * iw + 40u) * 4u];
            const uint8_t right_paper_before = shadow[(400u * iw + 600u) * 4u];
            CHECK((int)right_paper_before - (int)left_paper_before > 100,
                  "6c-2: synthetic spine shadow spans > 100 gray levels before normalization");

            CHECK(q4_vlocr_normalize_illumination_rgba(shadow, iw, ih, normed) == Q4_VLOCR_OK,
                  "6c-2: normalize_illumination_rgba succeeds");
            const uint8_t left_paper_after  = normed[(400u * iw + 40u) * 4u];
            const uint8_t right_paper_after = normed[(400u * iw + 600u) * 4u];
            const uint8_t left_ink_after    = normed[(301u * iw + 95u) * 4u];
            const uint8_t right_ink_after   = normed[(301u * iw + 555u) * 4u];
            CHECK(abs((int)right_paper_after - (int)left_paper_after) < 18 &&
                  left_paper_after >= 225u && right_paper_after >= 225u,
                  "6c-2: book-spine shadow flattened to uniform warm-white paper (< 18 gray span)");
            CHECK(left_ink_after < 80u && right_ink_after < 80u,
                  "6c-2: delicate 3px Harakat strokes preserved sharply on BOTH shadowed & bright sides");
            free(shadow);
            free(normed);
        }

        /* 6c-3: +2.5 deg & -2.5 deg skew estimation + combined tilted/bordered/shadowed 15-line recovery! */
        const uint32_t kw = 960u, kh = 1600u;
        uint8_t *upright = (uint8_t *)malloc((size_t)kw * (size_t)kh * 4u);
        uint8_t *tilted  = (uint8_t *)malloc((size_t)kw * (size_t)kh * 4u);
        CHECK(upright != NULL && tilted != NULL, "6c-3: alloc 960x1600 deskew test page");
        if (upright && tilted) {
            fill_rgba_rect(upright, kw, kh, 0u, 0u, kw, kh, 245u, 242u, 236u);
            for (uint32_t i = 0u; i < 15u; i++) {
                const uint32_t y0 = 110u + i * 94u;
                for (uint32_t x = 140u; x < 820u; x += 56u) {
                    const uint32_t x1 = (x + 42u < 820u) ? (x + 42u) : 820u;
                    fill_rgba_rect(upright, kw, kh, x, y0, x1, y0 + 36u, 22u, 22u, 22u);
                    /* Floating 7px diacritic satellite above line */
                    fill_rgba_rect(upright, kw, kh, x + 8u, y0 - 13u, x + 24u, y0 - 6u, 26u, 26u, 26u);
                }
            }

            float deg0 = 99.0f, deg_pos = 0.0f, deg_neg = 0.0f;
            CHECK(q4_vlocr_estimate_skew_deg(upright, kw, kh, 5.0f, &deg0) == Q4_VLOCR_OK &&
                  fabsf(deg0) < 0.01f,
                  "6c-3: upright scan estimates exact 0.0 deg (no spurious rotation)");

            tilt_synthetic_page(upright, kw, kh, 2.5f, 245u, 242u, 236u, tilted);
            CHECK(q4_vlocr_estimate_skew_deg(tilted, kw, kh, 5.0f, &deg_pos) == Q4_VLOCR_OK &&
                  fabsf(deg_pos - 2.5f) <= 0.35f,
                  "6c-3: +2.5 deg tilted Mushaf photo recovered within +/-0.35 deg");

            tilt_synthetic_page(upright, kw, kh, -2.5f, 245u, 242u, 236u, tilted);
            CHECK(q4_vlocr_estimate_skew_deg(tilted, kw, kh, 5.0f, &deg_neg) == Q4_VLOCR_OK &&
                  fabsf(deg_neg - (-2.5f)) <= 0.35f,
                  "6c-3: -2.5 deg tilted Mushaf photo recovered within +/-0.35 deg");

            /* Combined smartphone torture test: dark desk + +2.5 deg tilt + spine shadow + 15 lines! */
            const uint32_t fw = 1120u, fh = 1800u;
            uint8_t *phone = (uint8_t *)malloc((size_t)fw * (size_t)fh * 4u);
            if (phone) {
                tilt_synthetic_page(upright, kw, kh, 2.5f, 245u, 242u, 236u, tilted);
                fill_rgba_rect(phone, fw, fh, 0u, 0u, fw, fh, 28u, 24u, 20u); /* dark desk */
                for (uint32_t y = 0u; y < kh; y++) {
                    const uint8_t *sr = tilted + (size_t)y * kw * 4u;
                    uint8_t *dr = phone + ((size_t)(y + 100u) * fw + 80u) * 4u;
                    for (uint32_t x = 0u; x < kw; x++) {
                        /* Apply strong left-spine shadow darkening factor 0.55..1.0 */
                        const float shad = 0.55f + 0.45f * ((float)x / (float)(kw - 1u));
                        dr[x * 4u + 0u] = (uint8_t)((float)sr[x * 4u + 0u] * shad);
                        dr[x * 4u + 1u] = (uint8_t)((float)sr[x * 4u + 1u] * shad);
                        dr[x * 4u + 2u] = (uint8_t)((float)sr[x * 4u + 2u] * shad);
                        dr[x * 4u + 3u] = 255u;
                    }
                }
                q4_vlocr_mushaf_plan_t pplan;
                CHECK(q4_vlocr_mushaf_preprocess_rgba(phone, fw, fh, 1048576u, 786432u, NULL, &pplan) == Q4_VLOCR_OK,
                      "6c-3: combined smartphone Mushaf preprocess succeeds");
                CHECK(pplan.was_page_cropped &&
                      fabsf(pplan.skew_angle_deg - 2.5f) <= 0.45f &&
                      pplan.illum_normalized &&
                      pplan.illum_span_after < pplan.illum_span_before * 0.45f &&
                      pplan.n_lines == 15u &&
                      pplan.triggered_tiling &&
                      pplan.n_strips == 4u &&
                      pplan.strips[0].est_diacritic_px >= 30.0f,
                      "6c-3: combined dark-desk + 2.5deg tilt + spine-shadow recovers 15 lines & 4 strips >= 30px!");
                q4_vlocr_mushaf_plan_free(&pplan);
                free(phone);
            }
            free(upright);
            free(tilted);
        }
    }

    /* ---------------------------------------------------------------------
     * 6d. Pure-C11 Anchored Arabic Uthmani Overlap Stitching Tests
     *     (0 duplicated lines, 0 dropped words, keeps full Uthmani diacritics!)
     * --------------------------------------------------------------------- */
    {
        /* 15 distinct authentic Uthmani Quran lines (Surah Al-Fatiha + Al-Baqarah 2:1-7) */
        static const char *const L[15] = {
            "\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 \xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 \xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x92\xD9\x85\xD9\x8E\xD9\xB0\xD9\x86\xD9\x90 \xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x90\xD9\x8A\xD9\x85\xD9\x90 \xDB\x9D\xD9\xA1",
            "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F \xD9\x84\xD9\x90\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 \xD8\xB1\xD9\x8E\xD8\xA8\xD9\x91\xD9\x90 \xD9\xB1\xD9\x84\xD9\x92\xD8\xB9\xD9\x8E\xD9\xB0\xD9\x84\xD9\x8E\xD9\x85\xD9\x90\xD9\x8A\xD9\x86\xD9\x8E \xDB\x9D\xD9\xA2",
            "\xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x92\xD9\x85\xD9\x8E\xD9\xB0\xD9\x86\xD9\x90 \xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x90\xD9\x8A\xD9\x85\xD9\x90 \xDB\x9D\xD9\xA3",
            "\xD9\x85\xD9\x8E\xD9\xB0\xD9\x84\xD9\x90\xD9\x83\xD9\x90 \xD9\x8A\xD9\x8E\xD9\x88\xD9\x92\xD9\x85\xD9\x90 \xD9\xB1\xD9\x84\xD8\xAF\xD9\x91\xD9\x90\xD9\x8A\xD9\x86\xD9\x90 \xDB\x9D\xD9\xA4",
            "\xD8\xA5\xD9\x90\xD9\x8A\xD9\x91\xD9\x8E\xD8\xA7\xD9\x83\xD9\x8E \xD9\x86\xD9\x8E\xD8\xB9\xD9\x92\xD8\xA8\xD9\x8F\xD8\xAF\xD9\x8F \xD9\x88\xD9\x8E\xD8\xA5\xD9\x90\xD9\x8A\xD9\x91\xD9\x8E\xD8\xA7\xD9\x83\xD9\x8E \xD9\x86\xD9\x8E\xD8\xB3\xD9\x92\xD8\xAA\xD9\x8E\xD8\xB9\xD9\x90\xD9\x8A\xD9\x86\xD9\x8F \xDB\x9D\xD9\xA5",
            "\xD9\xB1\xD9\x87\xD9\x92\xD8\xAF\xD9\x90\xD9\x86\xD9\x8E\xD8\xA7 \xD9\xB1\xD9\x84\xD8\xB5\xD9\x91\xD9\x90\xD8\xB1\xD9\x8E\xD9\xB0\xD8\xB7\xD9\x8E \xD9\xB1\xD9\x84\xD9\x92\xD9\x85\xD9\x8F\xD8\xB3\xD9\x92\xD8\xAA\xD9\x8E\xD9\x82\xD9\x90\xD9\x8A\xD9\x85\xD9\x8E \xDB\x9D\xD9\xA6",
            "\xD8\xB5\xD9\x90\xD8\xB1\xD9\x8E\xD9\xB0\xD8\xB7\xD9\x8E \xD9\xB1\xD9\x84\xD9\x91\xD9\x8E\xD8\xB0\xD9\x90\xD9\x8A\xD9\x86\xD9\x8E \xD8\xA3\xD9\x8E\xD9\x86\xD9\x92\xD8\xB9\xD9\x8E\xD9\x85\xD9\x92\xD8\xAA\xD9\x8E \xD8\xB9\xD9\x8E\xD9\x84\xD9\x8E\xD9\x8A\xD9\x92\xD9\x87\xD9\x90\xD9\x85\xD9\x92",
            "\xD8\xBA\xD9\x8E\xD9\x8A\xD9\x92\xD8\xB1\xD9\x90 \xD9\xB1\xD9\x84\xD9\x92\xD9\x85\xD9\x8E\xD8\xBA\xD9\x92\xD8\xB6\xD9\x8F\xD9\x88\xD8\xA8\xD9\x90 \xD8\xB9\xD9\x8E\xD9\x84\xD9\x8E\xD9\x8A\xD9\x92\xD9\x87\xD9\x90\xD9\x85\xD9\x92 \xD9\x88\xD9\x8E\xD9\x84\xD9\x8E\xD8\xA7 \xD9\xB1\xD9\x84\xD8\xB6\xD9\x91\xD9\x8E\xD8\xA7\xD9\x93\xD9\x84\xD9\x91\xD9\x90\xD9\x8A\xD9\x86\xD9\x8E \xDB\x9D\xD9\xA7",
            "\xD8\xB0\xD9\x8E\xD9\xB0\xD9\x84\xD9\x90\xD9\x83\xD9\x8E \xD9\xB1\xD9\x84\xD9\x92\xD9\x83\xD9\x90\xD8\xAA\xD9\x8E\xD9\xB0\xD8\xA8\xD9\x8F \xD9\x84\xD9\x8E\xD8\xA7 \xD8\xB1\xD9\x8E\xD9\x8A\xD9\x92\xD8\xA8\xD9\x8E\xDB\x9B \xD9\x81\xD9\x90\xD9\x8A\xD9\x87\xD9\x90\xDB\x9B \xD9\x87\xD9\x8F\xD8\xAF\xD9\x8B\xD9\x89 \xD9\x84\xD9\x91\xD9\x90\xD9\x84\xD9\x92\xD9\x85\xD9\x8F\xD8\xAA\xD9\x91\xD9\x8E\xD9\x82\xD9\x90\xD9\x8A\xD9\x86\xD9\x8E \xDB\x9D\xD9\xA2",
            "\xD9\xB1\xD9\x84\xD9\x91\xD9\x8E\xD8\xB0\xD9\x90\xD9\x8A\xD9\x86\xD9\x8E \xD9\x8A\xD9\x8F\xD8\xA4\xD9\x92\xD9\x85\xD9\x90\xD9\x86\xD9\x8F\xD9\x88\xD9\x86\xD9\x8E \xD8\xA8\xD9\x90\xD9\xB1\xD9\x84\xD9\x92\xD8\xBA\xD9\x8E\xD9\x8A\xD9\x92\xD8\xA8\xD9\x90 \xD9\x88\xD9\x8E\xD9\x8A\xD9\x8F\xD9\x82\xD9\x90\xD9\x8A\xD9\x85\xD9\x8F\xD9\x88\xD9\x86\xD9\x8E \xD9\xB1\xD9\x84\xD8\xB5\xD9\x91\xD9\x8E\xD9\x84\xD9\x8E\xD9\x88\xD9\xB0\xD8\xA9\xD9\x8E",
            "\xD9\x88\xD9\x8E\xD9\x85\xD9\x90\xD9\x85\xD9\x91\xD9\x8E\xD8\xA7 \xD8\xB1\xD9\x8E\xD8\xB2\xD9\x8E\xD9\x82\xD9\x92\xD9\x86\xD9\x8E\xD9\xB0\xD9\x87\xD9\x8F\xD9\x85\xD9\x92 \xD9\x8A\xD9\x8F\xD9\x86\xD9\x81\xD9\x90\xD9\x82\xD9\x8F\xD9\x88\xD9\x86\xD9\x8E \xDB\x9D\xD9\xA3",
            "\xD9\x88\xD9\x8E\xD9\xB1\xD9\x84\xD9\x91\xD9\x8E\xD8\xB0\xD9\x90\xD9\x8A\xD9\x86\xD9\x8E \xD9\x8A\xD9\x8F\xD8\xA4\xD9\x92\xD9\x85\xD9\x90\xD9\x86\xD9\x8F\xD9\x88\xD9\x86\xD9\x8E \xD8\xA8\xD9\x90\xD9\x85\xD9\x8E\xD8\xA7\xD9\x93 \xD8\xA3\xD9\x8F\xD9\x86\xD8\xB2\xD9\x90\xD9\x84\xD9\x8E \xD8\xA5\xD9\x90\xD9\x84\xD9\x8E\xD9\x8A\xD9\x92\xD9\x83\xD9\x8E",
            "\xD9\x88\xD9\x8E\xD9\x85\xD9\x8E\xD8\xA7\xD9\x93 \xD8\xA3\xD9\x8F\xD9\x86\xD8\xB2\xD9\x90\xD9\x84\xD9\x8E \xD9\x85\xD9\x90\xD9\x86 \xD9\x82\xD9\x8E\xD8\xA8\xD9\x92\xD9\x84\xD9\x90\xD9\x83\xD9\x8E \xD9\x88\xD9\x8E\xD8\xA8\xD9\x90\xD9\xB1\xD9\x84\xD9\x92\xD8\xA1\xD9\x8E\xD8\xA7\xD8\xAE\xD9\x90\xD8\xB1\xD9\x8E\xD8\xA9\xD9\x90 \xD9\x87\xD9\x8F\xD9\x85\xD9\x92 \xD9\x8A\xD9\x8F\xD9\x88\xD9\x82\xD9\x90\xD9\x86\xD9\x8F\xD9\x88\xD9\x86\xD9\x8E \xDB\x9D\xD9\xA4",
            "\xD8\xA3\xD9\x8F\xD9\x88\xD9\x84\xD9\x8E\xD9\xB0\xD9\x93\xD8\xA6\xD9\x90\xD9\x83\xD9\x8E \xD8\xB9\xD9\x8E\xD9\x84\xD9\x8E\xD9\x89\xD9\xB0 \xD9\x87\xD9\x8F\xD8\xAF\xD9\x8B\xD9\x89 \xD9\x85\xD9\x91\xD9\x90\xD9\x86 \xD8\xB1\xD9\x91\xD9\x8E\xD8\xA8\xD9\x91\xD9\x90\xD9\x87\xD9\x90\xD9\x85\xD9\x92\xDB\x96",
            "\xD9\x88\xD9\x8E\xD8\xA3\xD9\x8F\xD9\x88\xD9\x84\xD9\x8E\xD9\xB0\xD9\x93\xD8\xA6\xD9\x90\xD9\x83\xD9\x8E \xD9\x87\xD9\x8F\xD9\x85\xD9\x8F \xD9\xB1\xD9\x84\xD9\x92\xD9\x85\xD9\x8F\xD9\x81\xD9\x92\xD9\x84\xD9\x90\xD8\xAD\xD9\x8F\xD9\x88\xD9\x86\xD9\x8E \xDB\x9D\xD9\xA5"
        };
        /* Intentionally diacritic-degraded boundary copies (simulating edge-cropped Harakat loss) */
        const char *L4_degraded = "\xD8\xA7\xD9\x8A\xD8\xA7\xD9\x83 \xD9\x86\xD8\xB9\xD8\xA8\xD8\xAF \xD9\x88\xD8\xA7\xD9\x8A\xD8\xA7\xD9\x83 \xD9\x86\xD8\xB3\xD8\xAA\xD8\xB9\xD9\x8A\xD9\x86 \xDB\x9D\xD9\xA5";
        const char *L8_degraded = "\xD8\xB0\xD9\x84\xD9\x83 \xD8\xA7\xD9\x84\xD9\x83\xD8\xAA\xD8\xA8 \xD9\x84\xD8\xA7 \xD8\xB1\xD9\x8A\xD8\xA8 \xD9\x81\xD9\x8A\xD9\x87 \xD9\x87\xD8\xAF\xD9\x89 \xD9\x84\xD9\x84\xD9\x85\xD8\xAA\xD9\x82\xD9\x8A\xD9\x86 \xDB\x9D\xD9\xA2";

        char s0[1024], s1[1024], s2[1024], s3[1024], expected[4096];
        snprintf(s0, sizeof(s0), "```arabic\n%s\n%s\n%s\n%s\n%s\n```", L[0], L[1], L[2], L[3], L4_degraded);
        snprintf(s1, sizeof(s1), "%s\n%s\n%s\n%s\n%s", L[4], L[5], L[6], L[7], L[8]);
        snprintf(s2, sizeof(s2), "%s\n%s\n%s\n%s\n%s", L8_degraded, L[9], L[10], L[11], L[12]);
        snprintf(s3, sizeof(s3), "%s\n%s\n%s", L[12], L[13], L[14]);
        const char *footer = "\xD9\xA4\xD9\xA3"; /* standalone Arabic page number "٤٣" */

        expected[0] = '\0';
        size_t epos = 0u;
        for (int i = 0; i < 15; i++) {
            epos += (size_t)snprintf(expected + epos, sizeof(expected) - epos,
                                     "%s%s", (i > 0) ? "\n" : "", L[i]);
        }

        const char *strips_6[6] = { s0, NULL, s1, s2, s3, footer };
        char *stitched = NULL;
        CHECK(q4_vlocr_stitch_strip_texts(strips_6, 6u, NULL, &stitched) == Q4_VLOCR_OK && stitched != NULL,
              "6d-1: stitch 4 overlapping 5-line strips + NULL + page-number footer");
        if (stitched) {
            CHECK(count_nonempty_lines(stitched) == 15u,
                  "6d-1: exact 15 stitched lines (0 duplicated boundary lines, 0 dropped lines!)");
            CHECK(strcmp(stitched, expected) == 0,
                  "6d-1: 100% byte-for-byte canonical Uthmani match (degraded edge lines upgraded from interior!)");
            free(stitched);
        }

        /* 6d-2: Continuous single-paragraph VLM output with +/-1 ayah-rosette drift & anchored word overlap */
        char p0[1024], p1[1024];
        /* p0 omits nothing; p1 overlaps L[1]+L[2] with L[1]'s ayah rosette omitted and richer diacritics on L[2] */
        const char *L2_degraded = "\xD8\xA7\xD9\x84\xD8\xB1\xD8\xAD\xD9\x85\xD9\x86 \xD8\xA7\xD9\x84\xD8\xB1\xD8\xAD\xD9\x8A\xD9\x85 \xDB\x9D\xD9\xA3";
        snprintf(p0, sizeof(p0), "%s %s %s", L[0], L[1], L2_degraded);
        snprintf(p1, sizeof(p1),
                 "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F "
                 "\xD9\x84\xD9\x90\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 "
                 "\xD8\xB1\xD9\x8E\xD8\xA8\xD9\x91\xD9\x90 "
                 "\xD9\xB1\xD9\x84\xD9\x92\xD8\xB9\xD9\x8E\xD9\xB0\xD9\x84\xD9\x8E\xD9\x85\xD9\x90\xD9\x8A\xD9\x86\xD9\x8E "
                 "%s %s %s",
                 L[2], L[3], L[4]);
        const char *pstrips[2] = { p0, p1 };
        char *pstitched = NULL;
        CHECK(q4_vlocr_stitch_strip_texts(pstrips, 2u, NULL, &pstitched) == Q4_VLOCR_OK && pstitched != NULL,
              "6d-2: continuous-paragraph anchored word-overlap stitch succeeds");
        if (pstitched) {
            CHECK(count_substr_occurrences(pstitched, "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F") == 1u &&
                  count_substr_occurrences(pstitched, "\xD9\x85\xD9\x8E\xD9\xB0\xD9\x84\xD9\x90\xD9\x83\xD9\x90") == 1u &&
                  count_substr_occurrences(pstitched, "\xDB\x9D\xD9\xA3") == 1u &&
                  strstr(pstitched, L[2]) != NULL &&
                  strstr(pstitched, L[0]) != NULL &&
                  strstr(pstitched, L[4]) != NULL,
                  "6d-2: 0 duplicated words, 0 dropped words, ayah rosette ۝٣ exact x1, full Uthmani diacritics kept!");
            free(pstitched);
        }

        /* 6d-3: Ayah rosette cut off at bottom edge of strip 0 must be preserved from strip 1 */
        const char *r0 = "\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 \xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 "
                         "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F \xD9\x84\xD9\x90\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 "
                         "\xD8\xB1\xD9\x8E\xD8\xA8\xD9\x91\xD9\x90 \xD9\xB1\xD9\x84\xD9\x92\xD8\xB9\xD9\x8E\xD9\xB0\xD9\x84\xD9\x8E\xD9\x85\xD9\x90\xD9\x8A\xD9\x86\xD9\x8E";
        const char *r1 = "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F \xD9\x84\xD9\x90\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 "
                         "\xD8\xB1\xD9\x8E\xD8\xA8\xD9\x91\xD9\x90 \xD9\xB1\xD9\x84\xD9\x92\xD8\xB9\xD9\x8E\xD9\xB0\xD9\x84\xD9\x8E\xD9\x85\xD9\x90\xD9\x8A\xD9\x86\xD9\x8E "
                         "\xDB\x9D\xD9\xA2 \xD9\x85\xD9\x8E\xD9\xB0\xD9\x84\xD9\x90\xD9\x83\xD9\x90 \xD9\x8A\xD9\x8E\xD9\x88\xD9\x92\xD9\x85\xD9\x90 \xD9\xB1\xD9\x84\xD8\xAF\xD9\x91\xD9\x90\xD9\x8A\xD9\x86\xD9\x90";
        const char *rstrips[2] = { r0, r1 };
        char *rstitched = NULL;
        CHECK(q4_vlocr_stitch_strip_texts(rstrips, 2u, NULL, &rstitched) == Q4_VLOCR_OK && rstitched != NULL,
              "6d-3: edge-clipped ayah rosette stitch succeeds");
        if (rstitched) {
            CHECK(count_substr_occurrences(rstitched, "\xDB\x9D\xD9\xA2") == 1u &&
                  count_substr_occurrences(rstitched, "\xD9\xB1\xD9\x84\xD9\x92\xD8\xB9\xD9\x8E\xD9\xB0\xD9\x84\xD9\x8E\xD9\x85\xD9\x90\xD9\x8A\xD9\x86\xD9\x8E") == 1u,
                  "6d-3: edge-clipped ayah rosette ۝٢ preserved cleanly with 0 duplicated words");
            free(rstitched);
        }

        /* 6d-4: Live end-to-end q4_vlocr_recognize_tiled_rgba on 160x320 15-line Mushaf page
         *       (exercises full >= 128x128 C11 MushafStripTiler + anchored stitcher live!) */
        char mpath[128];
        snprintf(mpath, sizeof(mpath), "/tmp/test_vlocr_mushaf_e2e_%ld.q4vo", (long)getpid());
        CHECK(write_synthetic_q4vo_ex(mpath, 26u, Q4_VLOCR_NUQTA_08B_GQA_MASK,
                                      Q4_VLOCR_QT_W4_G64, true, true, 9042u) == 0,
              "6d-4: write 26L Uthmani Nuqta .q4vo for live Mushaf pipeline test");
        q4_vlocr_opts_t vopts;
        q4_vlocr_opts_default(&vopts);
        vopts.num_threads         = 2u;
        vopts.max_context_len     = 128u;
        vopts.override_min_pixels = true;
        vopts.img_min_pixels      = 64u;
        vopts.img_max_pixels      = 512u;
        q4_vlocr_engine_t *meng = NULL;
        CHECK(q4_vlocr_open(mpath, &vopts, &meng) == Q4_VLOCR_OK && meng != NULL,
              "6d-4: open 26L Uthmani Nuqta engine");
        if (meng) {
            const uint32_t ew = 160u, eh = 320u;
            uint8_t *epage = (uint8_t *)malloc((size_t)ew * (size_t)eh * 4u);
            if (epage) {
                fill_rgba_rect(epage, ew, eh, 0u, 0u, ew, eh, 246u, 244u, 238u);
                for (uint32_t i = 0u; i < 12u; i++) {
                    const uint32_t y0 = 16u + i * 24u;
                    fill_rgba_rect(epage, ew, eh, 24u, y0, 136u, y0 + 12u, 22u, 22u, 22u);
                }
                q4_vlocr_gen_opts_t go;
                q4_vlocr_gen_opts_default(&go);
                go.max_new_tokens = 4u;
                q4_vlocr_result_t eres;
                stream_acc_t eacc;
                memset(&eacc, 0, sizeof(eacc));
                eacc.all_valid_utf8 = true;
                CHECK(q4_vlocr_recognize_tiled_rgba(meng, epage, ew, eh, NULL,
                                                    NULL, 0u, NULL, 0u, &go,
                                                    test_stream_cb, &eacc, &eres) == Q4_VLOCR_OK,
                      "6d-4: live recognize_tiled_rgba runs full >=128x128 Mushaf pipeline");
                CHECK(eres.stats.n_strips >= 2u &&
                      eres.stats.vit_mapped_bytes == 0ULL &&
                      eres.stats.vit_unmap_count == eres.stats.n_strips &&
                      eacc.all_valid_utf8 &&
                      strcmp(eacc.buf, eres.text) == 0,
                      "6d-4: live Mushaf pipeline tiled >=2 strips, 0B ViT resident, streamed UTF-8 == res.text");
                q4_vlocr_result_free(&eres);
                free(epage);
            }
            q4_vlocr_close(meng);
        }
        (void)remove(mpath);
    }

    /* ---------------------------------------------------------------------
     * 6e. Adversarial Corrupt UTF-8, Huge Strings, Tiny & Huge Image Fail-Closed
     * --------------------------------------------------------------------- */
    {
        /* Corrupt UTF-8 sequences: truncated multibyte, overlong 2B, UTF-16 surrogate, >U+10FFFF */
        static const char bad_utf8_1[] = { (char)0xC0, (char)0xAF, (char)0xED, (char)0xA0, (char)0x80, (char)0xF4, (char)0x90, (char)0x80, (char)0x80, (char)0xE0, '\0' };
        static const char bad_utf8_2[] = { (char)0xFF, (char)0xFE, (char)0x80, 'a', 'b', 'c', (char)0xD8, '\0' };
        const char *bad_arr[3] = { bad_utf8_1, bad_utf8_2, "" };
        char *bout = NULL;
        CHECK(q4_vlocr_stitch_strip_texts(bad_arr, 3u, NULL, &bout) == Q4_VLOCR_OK && bout != NULL,
              "6e: stitcher handles corrupt/overlong/surrogate/truncated UTF-8 safely without OOB");
        free(bout);

        /* NULL & empty stitcher fail-closed checks */
        CHECK(q4_vlocr_stitch_strip_texts(NULL, 1u, NULL, &bout) == Q4_VLOCR_ERR_ARG &&
              q4_vlocr_stitch_strip_texts(bad_arr, 1u, NULL, NULL) == Q4_VLOCR_ERR_ARG,
              "6e: stitcher rejects NULL args fail-closed");
        CHECK(q4_vlocr_stitch_strip_texts(NULL, 0u, NULL, &bout) == Q4_VLOCR_OK &&
              bout != NULL && bout[0] == '\0',
              "6e: stitcher returns empty string for 0 strips");
        free(bout);

        /* Oversized > 4096-byte Arabic strip stress test (exercises bounded 2048-cp DP cap) */
        const size_t big_sz = 5000u;
        char *big_a = (char *)malloc(big_sz + 1u);
        char *big_b = (char *)malloc(big_sz + 1u);
        if (big_a && big_b) {
            size_t pos = 0u;
            while (pos + 8u < big_sz) {
                memcpy(big_a + pos, "\xD8\xA8\xD9\x90\xD8\xB3 ", 7u);
                pos += 7u;
            }
            big_a[pos] = '\0';
            memcpy(big_b, big_a, pos + 1u);
            const char *big_arr[2] = { big_a, big_b };
            char *big_out = NULL;
            CHECK(q4_vlocr_stitch_strip_texts(big_arr, 2u, NULL, &big_out) == Q4_VLOCR_OK && big_out != NULL,
                  "6e: oversized >4KB Arabic strips stitch safely within bounded DP memory");
            free(big_out);
        }
        free(big_a);
        free(big_b);

        /* Fail-closed invalid / huge image dims (> 8192 or > 32M pixels) & NULL pointers */
        uint8_t dummy_px[64];
        memset(dummy_px, 240, sizeof(dummy_px));
        q4_vlocr_rect_t rect;
        bool cropped = false;
        float deg = 0.0f;
        q4_vlocr_line_band_t lband[4];
        uint32_t nl = 0u;
        q4_vlocr_mushaf_plan_t plan;

        CHECK(q4_vlocr_detect_page_crop(NULL, 100u, 100u, &rect, &cropped) == Q4_VLOCR_ERR_ARG &&
              q4_vlocr_detect_page_crop(dummy_px, 0u, 100u, &rect, &cropped) == Q4_VLOCR_ERR_ARG &&
              q4_vlocr_detect_page_crop(dummy_px, 8193u, 100u, &rect, &cropped) == Q4_VLOCR_ERR_ARG &&
              q4_vlocr_detect_page_crop(dummy_px, 8192u, 8192u, &rect, &cropped) == Q4_VLOCR_ERR_ARG &&
              q4_vlocr_estimate_skew_deg(dummy_px, 8192u, 8192u, 5.0f, &deg) == Q4_VLOCR_ERR_ARG &&
              q4_vlocr_normalize_illumination_rgba(dummy_px, 0u, 10u, dummy_px) == Q4_VLOCR_ERR_ARG &&
              q4_vlocr_detect_mushaf_lines(dummy_px, 8192u, 8192u, lband, 4u, &nl, NULL, NULL, NULL) == Q4_VLOCR_ERR_ARG &&
              q4_vlocr_mushaf_preprocess_rgba(NULL, 100u, 100u, 0u, 0u, NULL, &plan) == Q4_VLOCR_ERR_ARG &&
              q4_vlocr_mushaf_preprocess_rgba(dummy_px, 8192u, 8192u, 0u, 0u, NULL, &plan) == Q4_VLOCR_ERR_ARG,
              "6e: all Mushaf APIs reject NULL, zero, >8192 dim, and >32M pixel huge images fail-closed");

        /* Tiny & degenerate valid images: 1x1, 7x7, all-black, all-white, all-transparent */
        const uint32_t tiny_dims[4][2] = { { 1u, 1u }, { 7u, 7u }, { 1u, 64u }, { 64u, 1u } };
        for (int ti = 0; ti < 4; ti++) {
            const uint32_t tw = tiny_dims[ti][0], th = tiny_dims[ti][1];
            uint8_t *tbuf = (uint8_t *)calloc((size_t)tw * (size_t)th, 4u);
            if (tbuf) {
                CHECK(q4_vlocr_mushaf_preprocess_rgba(tbuf, tw, th, 1048576u, 786432u, NULL, &plan) == Q4_VLOCR_OK &&
                      plan.n_strips == 1u && plan.strips[0].rgba != NULL,
                      "6e: tiny/1px-wide/all-transparent degenerate image handled safely");
                q4_vlocr_mushaf_plan_free(&plan);
                free(tbuf);
            }
        }
        /* All-black and all-white 128x128 pages */
        uint8_t *uni = (uint8_t *)malloc(128u * 128u * 4u);
        if (uni) {
            memset(uni, 0, 128u * 128u * 4u);
            for (size_t i = 0u; i < 128u * 128u; i++) uni[i * 4u + 3u] = 255u;
            CHECK(q4_vlocr_mushaf_preprocess_rgba(uni, 128u, 128u, 1048576u, 786432u, NULL, &plan) == Q4_VLOCR_OK &&
                  plan.n_strips == 1u && !plan.was_page_cropped,
                  "6e: all-black 128x128 page handled cleanly with 0 crash/div-by-zero");
            q4_vlocr_mushaf_plan_free(&plan);

            memset(uni, 255, 128u * 128u * 4u);
            CHECK(q4_vlocr_mushaf_preprocess_rgba(uni, 128u, 128u, 1048576u, 786432u, NULL, &plan) == Q4_VLOCR_OK &&
                  plan.n_strips == 1u && !plan.was_page_cropped && fabsf(plan.skew_angle_deg) < 0.01f,
                  "6e: all-white 128x128 page handled cleanly with 0 skew & 1 strip");
            q4_vlocr_mushaf_plan_free(&plan);
            free(uni);
        }
    }

    /* ---------------------------------------------------------------------
     * 6f. Round-2 Adversarial Regression Suite (Verifier #2429 Defects 1-4):
     *     - 6f-1: Stacked dual above-line satellites (Waqf + Shadda/Fatha)
     *             -> 0 parent inversions, 0 overlapping bands, 30/30 merged!
     *     - 6f-2: Asymmetric wide outer Quran verse lines below centered Surah
     *             headers / single-pass sparse pages -> 0 horizontal clipping!
     *     - 6f-3: Tier-2 word-overlap leading ayah rosette (no "۝١ ۝١" dup!)
     *             & stray bare numeric page header ("٤٣" never injected!)
     *     - 6f-4: force_tile consistency (triggered_tiling == (n_strips > 1))
     *             & live multi-strip early cancellation via stream_cb!
     * --------------------------------------------------------------------- */
    {
        /* 6f-1: 15-line 1200x1900 Mushaf with 2 STACKED above-line satellites per line
         *       (upper Waqf 6px + gap 6px + lower Shadda/Fatha 8px + gap 6px + body 46px) */
        const uint32_t sw = 1200u, sh = 1900u;
        uint8_t *spage = (uint8_t *)malloc((size_t)sw * (size_t)sh * 4u);
        CHECK(spage != NULL, "6f-1: alloc 1200x1900 stacked-satellite Mushaf page");
        if (spage) {
            fill_rgba_rect(spage, sw, sh, 0u, 0u, sw, sh, 248u, 245u, 238u);
            uint32_t waqf_y0[15], body_y1_arr[15];
            for (uint32_t i = 0u; i < 15u; i++) {
                /* Line 0 starts near top (waqf y=24..30 inside outer 2% margin!) */
                const uint32_t body_y0 = 50u + i * 122u;
                const uint32_t body_y1 = body_y0 + 46u;
                const uint32_t shadda_y0 = body_y0 - 14u; /* gap 6px, height 8px */
                const uint32_t shadda_y1 = body_y0 - 6u;
                const uint32_t wy0 = shadda_y0 - 12u;     /* gap 6px, height 6px */
                const uint32_t wy1 = shadda_y0 - 6u;
                waqf_y0[i]     = wy0;
                body_y1_arr[i] = body_y1;
                for (uint32_t x = 180u; x < 1020u; x += 64u) {
                    const uint32_t wx1 = (x + 48u < 1020u) ? (x + 48u) : 1020u;
                    fill_rgba_rect(spage, sw, sh, x, body_y0, wx1, body_y1, 22u, 22u, 24u);
                    fill_rgba_rect(spage, sw, sh, x + 8u, shadda_y0, x + 28u, shadda_y1, 26u, 26u, 28u);
                    fill_rgba_rect(spage, sw, sh, x + 12u, wy0, x + 32u, wy1, 28u, 28u, 30u);
                }
            }
            q4_vlocr_line_band_t slines[64];
            uint32_t snl = 0u, ssat = 0u;
            CHECK(q4_vlocr_detect_mushaf_lines(spage, sw, sh, slines, 64u,
                                               &snl, &ssat, NULL, NULL) == Q4_VLOCR_OK,
                  "6f-1: detect_mushaf_lines succeeds on 15-line stacked-satellite page");
            bool non_overlap = (snl == 15u);
            bool encloses_all = (snl == 15u);
            for (uint32_t i = 0u; i < snl; i++) {
                if (i + 1u < snl && slines[i].y1 > slines[i + 1u].y0) non_overlap = false;
                if (i < 15u && (slines[i].y0 > waqf_y0[i] + 1u || slines[i].y1 + 1u < body_y1_arr[i])) {
                    encloses_all = false;
                }
            }
            CHECK(snl == 15u && ssat == 30u && non_overlap && encloses_all,
                  "6f-1: 15 lines, 30/30 stacked satellites merged, 0 inversions/overlaps, Line 0 Waqf kept");

            q4_vlocr_mushaf_plan_t splan;
            CHECK(q4_vlocr_mushaf_preprocess_rgba(spage, sw, sh, 1048576u, 786432u, NULL, &splan) == Q4_VLOCR_OK &&
                  splan.triggered_tiling && splan.n_strips == 4u && splan.n_lines == 15u,
                  "6f-1: stacked-satellite Mushaf preprocesses cleanly into 4 non-slicing strips");
            bool zero_cut = true;
            for (uint32_t s = 0u; s < splan.n_strips; s++) {
                for (uint32_t i = 0u; i < 15u; i++) {
                    if (splan.strips[s].src_box.y0 > waqf_y0[i] && splan.strips[s].src_box.y0 < body_y1_arr[i]) {
                        zero_cut = false;
                    }
                    if (splan.strips[s].src_box.y1 > waqf_y0[i] && splan.strips[s].src_box.y1 < body_y1_arr[i]) {
                        zero_cut = false;
                    }
                }
            }
            CHECK(zero_cut, "6f-1: ZERO sliced stacked Waqf/Shadda satellites across all 4 strips");
            q4_vlocr_mushaf_plan_free(&splan);
            free(spage);
        }

        /* 6f-2a: Single-pass 6-line 1600x2400 page with 5 centered lines [450..1150]
         *        + 1 full-width verse line [160..1440] (16px outer strokes) -> 0 clipping! */
        const uint32_t aw = 1600u, ah = 2400u;
        uint8_t *apage = (uint8_t *)malloc((size_t)aw * (size_t)ah * 4u);
        CHECK(apage != NULL, "6f-2a: alloc 1600x2400 asymmetric single-pass Mushaf page");
        if (apage) {
            fill_rgba_rect(apage, aw, ah, 0u, 0u, aw, ah, 248u, 246u, 240u);
            for (uint32_t i = 0u; i < 5u; i++) {
                const uint32_t y0 = 180u + i * 330u;
                fill_rgba_rect(apage, aw, ah, 450u, y0, 1150u, y0 + 70u, 22u, 22u, 24u);
            }
            /* Line 5: wide full-width verse [160..1440] with 16px thin strokes at outer margins */
            fill_rgba_rect(apage, aw, ah, 450u, 1830u, 1150u, 1900u, 22u, 22u, 24u);
            fill_rgba_rect(apage, aw, ah, 160u, 1860u, 450u,  1876u, 22u, 22u, 24u);
            fill_rgba_rect(apage, aw, ah, 1150u, 1860u, 1440u, 1876u, 22u, 22u, 24u);

            q4_vlocr_mushaf_plan_t aplan;
            CHECK(q4_vlocr_mushaf_preprocess_rgba(apage, aw, ah, 1048576u, 786432u, NULL, &aplan) == Q4_VLOCR_OK &&
                  !aplan.triggered_tiling && aplan.n_strips == 1u &&
                  aplan.strips[0].src_box.x0 <= 160u && aplan.strips[0].src_box.x1 >= 1440u,
                  "6f-2a: single-pass tight X crop preserves 100% of outer [160..1440] 16px verse strokes");
            q4_vlocr_mushaf_plan_free(&aplan);

            /* 6f-2b: Tiled 15-line 1600x2400 Surah-header page where Strip 0 has 4 narrow centered
             *        lines [480..1120] + 1 wide verse line [150..1450] with thin 6px outer strokes! */
            fill_rgba_rect(apage, aw, ah, 0u, 0u, aw, ah, 248u, 246u, 240u);
            for (uint32_t i = 0u; i < 15u; i++) {
                const uint32_t y0 = 90u + i * 150u;
                if (i < 4u) {
                    fill_rgba_rect(apage, aw, ah, 480u, y0, 1120u, y0 + 54u, 22u, 22u, 24u);
                } else if (i == 4u) {
                    fill_rgba_rect(apage, aw, ah, 480u, y0, 1120u, y0 + 54u, 22u, 22u, 24u);
                    fill_rgba_rect(apage, aw, ah, 150u, y0 + 24u, 480u,  y0 + 30u, 22u, 22u, 24u);
                    fill_rgba_rect(apage, aw, ah, 1120u, y0 + 24u, 1450u, y0 + 30u, 22u, 22u, 24u);
                } else {
                    fill_rgba_rect(apage, aw, ah, 150u, y0, 1450u, y0 + 54u, 22u, 22u, 24u);
                }
            }
            q4_vlocr_mushaf_plan_t bplan;
            CHECK(q4_vlocr_mushaf_preprocess_rgba(apage, aw, ah, 1048576u, 786432u, NULL, &bplan) == Q4_VLOCR_OK &&
                  bplan.triggered_tiling && bplan.n_strips == 4u &&
                  bplan.strips[0].src_box.x0 <= 150u && bplan.strips[0].src_box.x1 >= 1450u,
                  "6f-2b: Surah-header Strip 0 preserves 100% of 6px-tall outer [150..1450] verse strokes");
            q4_vlocr_mushaf_plan_free(&bplan);
            free(apage);
        }

        /* 6f-3a: Tier-2 word-overlap leading ayah rosette must NEVER duplicate "۝١ ۝١" */
        const char *ro_s0 =
            "\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 \xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 "
            "\xDB\x9D\xD9\xA1 "
            "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F "
            "\xD9\x84\xD9\x90\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 "
            "\xD8\xB1\xD9\x8E\xD8\xA8\xD9\x91\xD9\x90 "
            "\xD9\xB1\xD9\x84\xD9\x92\xD8\xB9\xD9\x8E\xD9\xB0\xD9\x84\xD9\x8E\xD9\x85\xD9\x90\xD9\x8A\xD9\x86\xD9\x8E";
        const char *ro_s1 =
            "\xDB\x9D\xD9\xA1 "
            "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F "
            "\xD9\x84\xD9\x90\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 "
            "\xD8\xB1\xD9\x8E\xD8\xA8\xD9\x91\xD9\x90 "
            "\xD9\xB1\xD9\x84\xD9\x92\xD8\xB9\xD9\x8E\xD9\xB0\xD9\x84\xD9\x8E\xD9\x85\xD9\x90\xD9\x8A\xD9\x86\xD9\x8E "
            "\xDB\x9D\xD9\xA2 "
            "\xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x92\xD9\x85\xD9\x8E\xD9\xB0\xD9\x86\xD9\x90 "
            "\xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x90\xD9\x8A\xD9\x85\xD9\x90";
        const char *ro_exp =
            "\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 \xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 "
            "\xDB\x9D\xD9\xA1 "
            "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F "
            "\xD9\x84\xD9\x90\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 "
            "\xD8\xB1\xD9\x8E\xD8\xA8\xD9\x91\xD9\x90 "
            "\xD9\xB1\xD9\x84\xD9\x92\xD8\xB9\xD9\x8E\xD9\xB0\xD9\x84\xD9\x8E\xD9\x85\xD9\x90\xD9\x8A\xD9\x86\xD9\x8E "
            "\xDB\x9D\xD9\xA2 "
            "\xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x92\xD9\x85\xD9\x8E\xD9\xB0\xD9\x86\xD9\x90 "
            "\xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x90\xD9\x8A\xD9\x85\xD9\x90";
        const char *ro_arr[2] = { ro_s0, ro_s1 };
        char *ro_out = NULL;
        CHECK(q4_vlocr_stitch_strip_texts(ro_arr, 2u, NULL, &ro_out) == Q4_VLOCR_OK && ro_out != NULL,
              "6f-3a: Tier-2 leading ayah rosette stitch succeeds");
        if (ro_out) {
            CHECK(count_substr_occurrences(ro_out, "\xDB\x9D\xD9\xA1") == 1u &&
                  count_substr_occurrences(ro_out, "\xDB\x9D\xD9\xA2") == 1u &&
                  strcmp(ro_out, ro_exp) == 0,
                  "6f-3a: exact 1x ۝١ & 1x ۝٢ (ZERO duplicate rosette!) and exact byte-for-byte output");
            free(ro_out);
        }

        /* 6f-3b: Stray bare numeric page header ("٤٣") — BOTH standalone line & inline prefix! */
        const char *hdr_s0 =
            "\xD9\x82\xD9\x8F\xD9\x84\xD9\x92 \xD9\x87\xD9\x8F\xD9\x88\xD9\x8E \xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x8F \xD8\xA3\xD9\x8E\xD8\xAD\xD9\x8E\xD8\xAF\xD9\x8C\n"
            "\xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x8F \xD9\xB1\xD9\x84\xD8\xB5\xD9\x91\xD9\x8E\xD9\x85\xD9\x8E\xD8\xAF\xD9\x8F \xD9\x84\xD9\x8E\xD9\x85\xD9\x92 \xD9\x8A\xD9\x8E\xD9\x84\xD9\x90\xD8\xAF\xD9\x92 \xD9\x88\xD9\x8E\xD9\x84\xD9\x8E\xD9\x85\xD9\x92 \xD9\x8A\xD9\x8F\xD9\x88\xD9\x84\xD9\x8E\xD8\xAF\xD9\x92";
        const char *hdr_s1_ml =
            "\xD9\xA4\xD9\xA3\n"
            "\xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x8F \xD9\xB1\xD9\x84\xD8\xB5\xD9\x91\xD9\x8E\xD9\x85\xD9\x8E\xD8\xAF\xD9\x8F \xD9\x84\xD9\x8E\xD9\x85\xD9\x92 \xD9\x8A\xD9\x8E\xD9\x84\xD9\x90\xD8\xAF\xD9\x92 \xD9\x88\xD9\x8E\xD9\x84\xD9\x8E\xD9\x85\xD9\x92 \xD9\x8A\xD9\x8F\xD9\x88\xD9\x84\xD9\x8E\xD8\xAF\xD9\x92\n"
            "\xD9\x88\xD9\x8E\xD9\x84\xD9\x8E\xD9\x85\xD9\x92 \xD9\x8A\xD9\x8E\xD9\x83\xD9\x8F\xD9\x86 \xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x8F\xDB\xA5 \xD9\x83\xD9\x8F\xD9\x81\xD9\x8F\xD9\x88\xD9\x8B\xD8\xA7 \xD8\xA3\xD9\x8E\xD8\xAD\xD9\x8E\xD8\xAF\xD9\x8C";
        const char *hdr_s1_inline =
            "\xD9\xA4\xD9\xA3 "
            "\xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x8F \xD9\xB1\xD9\x84\xD8\xB5\xD9\x91\xD9\x8E\xD9\x85\xD9\x8E\xD8\xAF\xD9\x8F \xD9\x84\xD9\x8E\xD9\x85\xD9\x92 \xD9\x8A\xD9\x8E\xD9\x84\xD9\x90\xD8\xAF\xD9\x92 \xD9\x88\xD9\x8E\xD9\x84\xD9\x8E\xD9\x85\xD9\x92 \xD9\x8A\xD9\x8F\xD9\x88\xD9\x84\xD9\x8E\xD8\xAF\xD9\x92 "
            "\xD9\x88\xD9\x8E\xD9\x84\xD9\x8E\xD9\x85\xD9\x92 \xD9\x8A\xD9\x8E\xD9\x83\xD9\x8F\xD9\x86 \xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x8F\xDB\xA5 \xD9\x83\xD9\x8F\xD9\x81\xD9\x8F\xD9\x88\xD9\x8B\xD8\xA7 \xD8\xA3\xD9\x8E\xD8\xAD\xD9\x8E\xD8\xAF\xD9\x8C";
        const char *hml_arr[2] = { hdr_s0, hdr_s1_ml };
        const char *hin_arr[2] = { hdr_s0, hdr_s1_inline };
        char *hml_out = NULL, *hin_out = NULL;
        CHECK(q4_vlocr_stitch_strip_texts(hml_arr, 2u, NULL, &hml_out) == Q4_VLOCR_OK && hml_out != NULL &&
              q4_vlocr_stitch_strip_texts(hin_arr, 2u, NULL, &hin_out) == Q4_VLOCR_OK && hin_out != NULL,
              "6f-3b: bare numeric page header stitch (multiline + inline) succeeds");
        if (hml_out && hin_out) {
            CHECK(strstr(hml_out, "\xD9\xA4\xD9\xA3") == NULL &&
                  count_nonempty_lines(hml_out) == 3u &&
                  count_substr_occurrences(hml_out, "\xD9\xB1\xD9\x84\xD8\xB5\xD9\x91\xD9\x8E\xD9\x85\xD9\x8E\xD8\xAF\xD9\x8F") == 1u &&
                  strstr(hin_out, "\xD9\xA4\xD9\xA3") == NULL &&
                  count_substr_occurrences(hin_out, "\xD9\xB1\xD9\x84\xD8\xB5\xD9\x91\xD9\x8E\xD9\x85\xD9\x8E\xD8\xAF\xD9\x8F") == 1u &&
                  strstr(hin_out, "\xD9\x83\xD9\x8F\xD9\x81\xD9\x8F\xD9\x88\xD9\x8B\xD8\xA7") != NULL,
                  "6f-3b: stray page header ٤٣ NEVER injected (multiline & inline) and 0 duplicated words!");
        }
        free(hml_out);
        free(hin_out);

        /* 6f-4a: force_tile consistency on 4-line page (must split >= 2 strips!) and 1-line page */
        const uint32_t fw = 1200u, fh = 1600u;
        uint8_t *fpage = (uint8_t *)malloc((size_t)fw * (size_t)fh * 4u);
        CHECK(fpage != NULL, "6f-4a: alloc 1200x1600 force_tile page");
        if (fpage) {
            fill_rgba_rect(fpage, fw, fh, 0u, 0u, fw, fh, 248u, 246u, 240u);
            for (uint32_t i = 0u; i < 4u; i++) {
                const uint32_t y0 = 160u + i * 320u;
                fill_rgba_rect(fpage, fw, fh, 180u, y0, 1020u, y0 + 68u, 22u, 22u, 24u);
            }
            q4_vlocr_header_t fhdr;
            memset(&fhdr, 0, sizeof(fhdr));
            fhdr.img_max_pixels = 1048576u;
            q4_vlocr_strip_opts_t fso;
            q4_vlocr_strip_opts_for_page(&fhdr, fw, fh, true, 0u, &fso);
            q4_vlocr_mushaf_plan_t fplan;
            CHECK(q4_vlocr_mushaf_preprocess_rgba(fpage, fw, fh, 1048576u, 786432u, &fso, &fplan) == Q4_VLOCR_OK &&
                  fplan.n_lines == 4u && fplan.triggered_tiling && fplan.n_strips >= 2u,
                  "6f-4a: force_tile on 4-line page genuinely splits >= 2 strips (triggered_tiling consistent!)");
            q4_vlocr_mushaf_plan_free(&fplan);

            /* 1-line page with force_tile=true cannot split -> triggered_tiling MUST be false! */
            fill_rgba_rect(fpage, fw, fh, 0u, 0u, fw, fh, 248u, 246u, 240u);
            fill_rgba_rect(fpage, fw, fh, 180u, 700u, 1020u, 780u, 22u, 22u, 24u);
            CHECK(q4_vlocr_mushaf_preprocess_rgba(fpage, fw, fh, 1048576u, 786432u, &fso, &fplan) == Q4_VLOCR_OK &&
                  fplan.n_lines == 1u && !fplan.triggered_tiling && fplan.n_strips == 1u,
                  "6f-4a: force_tile on 1-line page keeps triggered_tiling == false && n_strips == 1");
            q4_vlocr_mushaf_plan_free(&fplan);
            free(fpage);
        }

        /* 6f-4b: Live multi-strip q4_vlocr_recognize_tiled_rgba early cancel via stream_cb */
        char cpath[128];
        snprintf(cpath, sizeof(cpath), "/tmp/test_vlocr_mushaf_cancel_%ld.q4vo", (long)getpid());
        CHECK(write_synthetic_q4vo_ex(cpath, 26u, Q4_VLOCR_NUQTA_08B_GQA_MASK,
                                      Q4_VLOCR_QT_W4_G64, true, true, 9043u) == 0,
              "6f-4b: write 26L Uthmani Nuqta .q4vo for multi-strip cancel test");
        q4_vlocr_opts_t copts;
        q4_vlocr_opts_default(&copts);
        copts.num_threads         = 2u;
        copts.max_context_len     = 128u;
        copts.override_min_pixels = true;
        copts.img_min_pixels      = 64u;
        copts.img_max_pixels      = 512u;
        q4_vlocr_engine_t *ceng = NULL;
        CHECK(q4_vlocr_open(cpath, &copts, &ceng) == Q4_VLOCR_OK && ceng != NULL,
              "6f-4b: open 26L Nuqta engine for multi-strip cancel test");
        if (ceng) {
            const uint32_t cw = 160u, ch = 320u;
            uint8_t *cpage = (uint8_t *)malloc((size_t)cw * (size_t)ch * 4u);
            if (cpage) {
                fill_rgba_rect(cpage, cw, ch, 0u, 0u, cw, ch, 246u, 244u, 238u);
                for (uint32_t i = 0u; i < 12u; i++) {
                    const uint32_t y0 = 16u + i * 24u;
                    fill_rgba_rect(cpage, cw, ch, 24u, y0, 136u, y0 + 12u, 22u, 22u, 22u);
                }
                q4_vlocr_gen_opts_t go;
                q4_vlocr_gen_opts_default(&go);
                go.max_new_tokens = 6u;
                q4_vlocr_result_t cres;
                stream_acc_t cacc;
                memset(&cacc, 0, sizeof(cacc));
                cacc.all_valid_utf8 = true;
                cacc.cancel_after   = 2u; /* abort mid-strip 0 before strips 1..N ever run! */
                CHECK(q4_vlocr_recognize_tiled_rgba(ceng, cpage, cw, ch, NULL,
                                                    NULL, 0u, NULL, 0u, &go,
                                                    test_stream_cb, &cacc, &cres) == Q4_VLOCR_OK,
                      "6f-4b: multi-strip recognize_tiled_rgba honors early stream_cb cancel");
                CHECK(cres.stopped_by_cancel && !cres.stopped_by_eos &&
                      cres.stats.n_strips == 1u &&
                      cres.stats.vit_unmap_count == 1u &&
                      cres.stats.vit_mapped_bytes == 0ULL,
                      "6f-4b: early cancel aborts on strip 0 (n_strips==1, vit_unmap==1, 0B ViT resident!)");
                q4_vlocr_result_free(&cres);
                free(cpage);
            }
            q4_vlocr_close(ceng);
        }
        (void)remove(cpath);

        /* 6f-5a: Detached smaller-font top Basmalah (20px + 6px floating Shadda) above
         *        14x55px vocalized lines -> MUST NOT be deleted or cropped off Strip 0! */
        const uint32_t bw = 1200u, bh = 2400u;
        uint8_t *bpage = (uint8_t *)malloc((size_t)bw * (size_t)bh * 4u);
        CHECK(bpage != NULL, "6f-5a: alloc 1200x2400 detached top-Basmalah Mushaf page");
        if (bpage) {
            fill_rgba_rect(bpage, bw, bh, 0u, 0u, bw, bh, 248u, 246u, 240u);
            /* Top 20px Basmalah at y=[140..160) with ~65% Arabic word-block fill + 6px Shadda at [128..134) */
            for (uint32_t x = 320u; x < 880u; x += 64u) {
                const uint32_t wx1 = (x + 42u < 880u) ? (x + 42u) : 880u;
                fill_rgba_rect(bpage, bw, bh, x, 140u, wx1, 160u, 22u, 22u, 24u);
                fill_rgba_rect(bpage, bw, bh, x + 8u, 128u, x + 26u, 134u, 26u, 26u, 28u);
            }
            /* 14x55px vocalized Quran lines at y = 240 + i*145 */
            for (uint32_t i = 0u; i < 14u; i++) {
                const uint32_t y0 = 240u + i * 145u;
                for (uint32_t x = 160u; x < 1040u; x += 64u) {
                    const uint32_t wx1 = (x + 42u < 1040u) ? (x + 42u) : 1040u;
                    fill_rgba_rect(bpage, bw, bh, x, y0, wx1, y0 + 55u, 22u, 22u, 24u);
                }
            }
            q4_vlocr_line_band_t blines[64];
            uint32_t bnl = 0u, bsat = 0u;
            CHECK(q4_vlocr_detect_mushaf_lines(bpage, bw, bh, blines, 64u,
                                               &bnl, &bsat, NULL, NULL) == Q4_VLOCR_OK &&
                  bnl == 15u && bsat == 1u &&
                  blines[0].y0 <= 129u && blines[0].y1 >= 159u,
                  "6f-5a: detached 20px top Basmalah + its 6px diacritic preserved as Line 0 (15/15 lines!)");
            q4_vlocr_mushaf_plan_t bp;
            CHECK(q4_vlocr_mushaf_preprocess_rgba(bpage, bw, bh, 1048576u, 786432u, NULL, &bp) == Q4_VLOCR_OK &&
                  bp.n_lines == 15u && bp.triggered_tiling && bp.n_strips == 4u &&
                  bp.strips[0].src_box.y0 <= 128u,
                  "6f-5a: Strip 0 encloses 100% of detached top Basmalah [128..160) (ZERO lost!)");
            q4_vlocr_mushaf_plan_free(&bp);
            free(bpage);
        }

        /* 6f-5b: Single-pass 6-line 1600x2400 page with 5x55px centered lines [450..1150]
         *        + 1 detached 20px wider bottom verse [160..1440] at y=[1800..1820) (~65% word fill) */
        const uint32_t ow = 1600u, oh = 2400u;
        uint8_t *opage = (uint8_t *)malloc((size_t)ow * (size_t)oh * 4u);
        CHECK(opage != NULL, "6f-5b: alloc 1600x2400 detached wide-bottom-verse page");
        if (opage) {
            fill_rgba_rect(opage, ow, oh, 0u, 0u, ow, oh, 248u, 246u, 240u);
            for (uint32_t i = 0u; i < 5u; i++) {
                const uint32_t y0 = 180u + i * 310u;
                for (uint32_t x = 450u; x < 1150u; x += 64u) {
                    const uint32_t wx1 = (x + 42u < 1150u) ? (x + 42u) : 1150u;
                    fill_rgba_rect(opage, ow, oh, x, y0, wx1, y0 + 55u, 22u, 22u, 24u);
                }
            }
            /* Detached 20px wider bottom verse spanning [160..1440] at y=[1800..1820) */
            for (uint32_t x = 160u; x < 1440u; x += 64u) {
                const uint32_t wx1 = (x + 42u < 1440u) ? (x + 42u) : 1440u;
                fill_rgba_rect(opage, ow, oh, x, 1800u, wx1, 1820u, 22u, 22u, 24u);
            }
            q4_vlocr_mushaf_plan_t op;
            CHECK(q4_vlocr_mushaf_preprocess_rgba(opage, ow, oh, 1048576u, 786432u, NULL, &op) == Q4_VLOCR_OK &&
                  op.n_lines == 6u && !op.triggered_tiling && op.n_strips == 1u &&
                  op.strips[0].src_box.x0 <= 160u && op.strips[0].src_box.x1 >= 1440u,
                  "6f-5b: detached 20px wide bottom verse preserved (n_lines=6, x=[160..1440], 0px clipped!)");
            q4_vlocr_mushaf_plan_free(&op);
            free(opage);
        }
    }
}

/* =========================================================================
 * Test 7: Community Audit Hardening (#209 PR203-1..7 & #200 PR185-1)
 * ========================================================================= */

static int rewrite_q4vo_token_table(const char *src_path, const char *dst_path,
                                    const char *default_piece,
                                    int32_t special_tok_id,
                                    const char *special_piece) {
    FILE *fp = fopen(src_path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    const long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz <= (long)Q4_VLOCR_HEADER_BYTES) { fclose(fp); return -1; }
    uint8_t *orig = (uint8_t *)malloc((size_t)fsz);
    if (!orig || fread(orig, 1u, (size_t)fsz, fp) != (size_t)fsz) {
        free(orig); fclose(fp); return -1;
    }
    fclose(fp);

    q4_vlocr_header_t hdr;
    memcpy(&hdr, orig, sizeof(hdr));
    const uint32_t V = hdr.vocab_size;

    syn_buf_t tok_tbl = { NULL, 0u, 0u };
    syn_buf_t blob    = { NULL, 0u, 0u };
    uint32_t *offs    = (uint32_t *)calloc((size_t)V + 1u, sizeof(uint32_t));
    if (!offs) { free(orig); return -1; }

    for (uint32_t i = 0u; i < V; i++) {
        offs[i] = (uint32_t)blob.len;
        const char *piece = ((int32_t)i == special_tok_id && special_piece)
                          ? special_piece : default_piece;
        sb_append(&blob, piece, strlen(piece));
    }
    offs[V] = (uint32_t)blob.len;

    const uint32_t magic_t = Q4_VLOCR_TOK_MAGIC;
    sb_append(&tok_tbl, &magic_t, 4u);
    sb_append(&tok_tbl, &V, 4u);
    sb_append(&tok_tbl, offs, ((size_t)V + 1u) * 4u);
    sb_append(&tok_tbl, blob.data, blob.len);
    free(offs);
    free(blob.data);

    /* Rebuild file with updated tok_table (shifted offsets if vit_data_off grows) */
    syn_buf_t fbuf = { NULL, 0u, 0u };
    sb_append(&fbuf, orig, (size_t)hdr.tok_table_off);
    hdr.tok_table_bytes = tok_tbl.len;
    sb_append(&fbuf, tok_tbl.data, tok_tbl.len);
    sb_pad_to(&fbuf, Q4_VLOCR_PAGE_ALIGN);
    const uint64_t new_vit_off = (uint64_t)fbuf.len;
    const int64_t  delta       = (int64_t)new_vit_off - (int64_t)hdr.vit_data_off;
    const size_t   payload_len = (size_t)(hdr.total_file_bytes - hdr.vit_data_off);
    sb_append(&fbuf, orig + hdr.vit_data_off, payload_len);

    q4_vlocr_tensor_desc_t *vd = (q4_vlocr_tensor_desc_t *)(fbuf.data + hdr.vit_dir_off);
    for (uint32_t i = 0u; i < hdr.vit_tensor_count; i++) {
        vd[i].file_offset = (uint64_t)((int64_t)vd[i].file_offset + delta);
    }
    q4_vlocr_tensor_desc_t *ld = (q4_vlocr_tensor_desc_t *)(fbuf.data + hdr.llm_dir_off);
    for (uint32_t i = 0u; i < hdr.llm_tensor_count; i++) {
        ld[i].file_offset = (uint64_t)((int64_t)ld[i].file_offset + delta);
    }

    hdr.vit_data_off     = new_vit_off;
    hdr.llm_data_off     = (uint64_t)((int64_t)hdr.llm_data_off + delta);
    hdr.total_file_bytes = (uint64_t)fbuf.len;
    hdr.dir_crc32        = q4_vlocr_crc32(fbuf.data + hdr.vit_dir_off,
                                          (size_t)(hdr.vit_data_off - hdr.vit_dir_off));
    q4_ocr_sha256(fbuf.data + hdr.vit_data_off,
                  (size_t)(hdr.total_file_bytes - hdr.vit_data_off),
                  hdr.payload_sha256);
    hdr.header_crc32 = q4_vlocr_crc32(&hdr, offsetof(q4_vlocr_header_t, header_crc32));
    memcpy(fbuf.data, &hdr, sizeof(hdr));

    FILE *wf = fopen(dst_path, "wb");
    int wrc = -1;
    if (wf) {
        if (fwrite(fbuf.data, 1u, fbuf.len, wf) == fbuf.len) wrc = 0;
        if (fclose(wf) != 0) wrc = -1;
    }
    free(tok_tbl.data);
    free(fbuf.data);
    free(orig);
    return wrc;
}

static int write_synthetic_q4vo_json_vocab(const char *path, uint32_t seed) {
    if (write_synthetic_q4vo_ex(path, 24u, Q4_VLOCR_OVISOCR3_GQA_MASK,
                                Q4_VLOCR_QT_W4_G64, true, false, seed) != 0) {
        return -1;
    }
    const char *jblk =
        "[{\"bbox\":[100,200,900,800],\"type\":\"text\",\"text\":"
        "\"\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 \xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90\"}]";
    return rewrite_q4vo_token_table(path, path, jblk, -1, NULL);
}

static int write_synthetic_q4vo_kv_oom_bomb(const char *path) {
    /* 1-layer GQA pack (~4.5 MiB on disk) whose FP32 KV cache at max_context_len=32768
     * (32 kv_heads * 1024 head_dim) demands 2 * 32768 * 32 * 1024 * 4 = 8.59 GiB! */
    const uint32_t VD = 1u, VH = 64u, VNH = 4u, VHD = 16u, VFFN = 64u;
    const uint32_t VP = 4u, VG = 4u, VMI = VH * 4u, VMH = VH * 4u;
    const uint32_t H = 64u, I = 64u, V = 64u;
    const uint32_t NQ = 32u, NKV = 32u, HD = 1024u;
    const uint32_t PK = 3u * VP * VP;

    syn_tentry_t vit[32];
    syn_tentry_t llm[16];
    memset(vit, 0, sizeof(vit));
    memset(llm, 0, sizeof(llm));
    uint32_t nv = 0u, nl = 0u, rng = 4242u;

#define ADD_BOMB_T(arr, cnt, role, lid, qt, r, c) do { \
    arr[cnt].role_id  = (role); \
    arr[cnt].layer_id = (lid); \
    arr[cnt].qtype    = (qt); \
    arr[cnt].rows     = (r); \
    arr[cnt].cols     = (c); \
    arr[cnt].bytes    = (size_t)q4_vlocr_tensor_expected_bytes((qt), (r), (c)); \
    arr[cnt].payload  = (uint8_t *)calloc(1u, arr[cnt].bytes); \
    if (!arr[cnt].payload) goto fail; \
    (cnt)++; \
} while (0)

    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_PATCH_W, -1, Q4_VLOCR_QT_F32,  VH, PK);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_PATCH_B, -1, Q4_VLOCR_QT_F32,  VH, 1u);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_POS_W,   -1, Q4_VLOCR_QT_F16,  VG * VG, VH);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_NORM1_W,  0, Q4_VLOCR_QT_F32,  VH, 1u);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_NORM1_B,  0, Q4_VLOCR_QT_F32,  VH, 1u);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_QKV_W,    0, Q4_VLOCR_QT_Q8_0, 3u * VH, VH);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_QKV_B,    0, Q4_VLOCR_QT_F32,  3u * VH, 1u);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_PROJ_W,   0, Q4_VLOCR_QT_Q8_0, VH, VH);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_PROJ_B,   0, Q4_VLOCR_QT_F32,  VH, 1u);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_NORM2_W,  0, Q4_VLOCR_QT_F32,  VH, 1u);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_NORM2_B,  0, Q4_VLOCR_QT_F32,  VH, 1u);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_FC1_W,    0, Q4_VLOCR_QT_Q8_0, VFFN, VH);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_FC1_B,    0, Q4_VLOCR_QT_F32,  VFFN, 1u);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_FC2_W,    0, Q4_VLOCR_QT_Q8_0, VH, VFFN);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_FC2_B,    0, Q4_VLOCR_QT_F32,  VH, 1u);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_NORM_W, -1, Q4_VLOCR_QT_F32, VH, 1u);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_NORM_B, -1, Q4_VLOCR_QT_F32, VH, 1u);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_FC1_W,  -1, Q4_VLOCR_QT_Q8_0, VMH, VMI);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_FC1_B,  -1, Q4_VLOCR_QT_F32,  VMH, 1u);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_FC2_W,  -1, Q4_VLOCR_QT_Q8_0, H, VMH);
    ADD_BOMB_T(vit, nv, Q4_VLOCR_ROLE_VIT_M_FC2_B,  -1, Q4_VLOCR_QT_F32,  H, 1u);

    ADD_BOMB_T(llm, nl, Q4_VLOCR_ROLE_LLM_TOKEN_EMBD,  -1, Q4_VLOCR_QT_W4_G64, V, H);
    ADD_BOMB_T(llm, nl, Q4_VLOCR_ROLE_LLM_OUTPUT_NORM, -1, Q4_VLOCR_QT_F32,    H, 1u);
    ADD_BOMB_T(llm, nl, Q4_VLOCR_ROLE_LLM_ATTN_NORM,    0, Q4_VLOCR_QT_F32,    H, 1u);
    ADD_BOMB_T(llm, nl, Q4_VLOCR_ROLE_LLM_FFN_NORM,     0, Q4_VLOCR_QT_F32,    H, 1u);
    ADD_BOMB_T(llm, nl, Q4_VLOCR_ROLE_LLM_FFN_GATE,     0, Q4_VLOCR_QT_W4_G64, I, H);
    ADD_BOMB_T(llm, nl, Q4_VLOCR_ROLE_LLM_FFN_UP,       0, Q4_VLOCR_QT_W4_G64, I, H);
    ADD_BOMB_T(llm, nl, Q4_VLOCR_ROLE_LLM_FFN_DOWN,     0, Q4_VLOCR_QT_W4_G64, H, I);
    ADD_BOMB_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_Q,        0, Q4_VLOCR_QT_W4_G64, NQ * HD, H);
    ADD_BOMB_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_K,        0, Q4_VLOCR_QT_W4_G64, NKV * HD, H);
    ADD_BOMB_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_V,        0, Q4_VLOCR_QT_W4_G64, NKV * HD, H);
    ADD_BOMB_T(llm, nl, Q4_VLOCR_ROLE_LLM_GQA_O,        0, Q4_VLOCR_QT_W4_G64, H, NQ * HD);
#undef ADD_BOMB_T
    (void)rng;

    syn_buf_t fbuf = { NULL, 0u, 0u };
    q4_vlocr_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic        = Q4_VLOCR_MAGIC;
    hdr.version      = Q4_VLOCR_VERSION;
    hdr.header_bytes = Q4_VLOCR_HEADER_BYTES;
    hdr.flags        = Q4_VLOCR_FLAG_HAS_PAYLOAD_SHA256 |
                       Q4_VLOCR_FLAG_HAS_DIR_CRC32 |
                       Q4_VLOCR_FLAG_TIED_EMBED |
                       Q4_VLOCR_FLAG_VIT_PATCH_SUMMED;
    hdr.tensor_align           = Q4_VLOCR_TENSOR_ALIGN;
    hdr.page_align             = Q4_VLOCR_PAGE_ALIGN;
    hdr.vit_depth              = VD;
    hdr.vit_hidden_size        = VH;
    hdr.vit_num_heads          = VNH;
    hdr.vit_head_dim           = VHD;
    hdr.vit_intermediate_size  = VFFN;
    hdr.vit_in_channels        = 3u;
    hdr.vit_patch_size         = VP;
    hdr.vit_temporal_patch     = 2u;
    hdr.vit_spatial_merge      = 2u;
    hdr.vit_pos_grid_size      = VG;
    hdr.vit_num_pos_embed      = VG * VG;
    hdr.vit_out_hidden_size    = H;
    hdr.vit_norm_eps           = 1e-6f;
    hdr.vit_rope_theta         = 10000.0f;
    hdr.vit_image_mean[0] = hdr.vit_image_mean[1] = hdr.vit_image_mean[2] = 0.5f;
    hdr.vit_image_std[0]  = hdr.vit_image_std[1]  = hdr.vit_image_std[2]  = 0.5f;
    hdr.img_min_pixels         = 64u;
    hdr.img_max_pixels         = 4096u;
    hdr.vit_merger_hidden_size = VMH;
    hdr.llm_num_layers         = 1u;
    hdr.llm_hidden_size        = H;
    hdr.llm_intermediate_size  = I;
    hdr.vocab_size             = V;
    hdr.pruned_vocab_size      = V;
    hdr.max_context_len        = 32768u;
    hdr.gqa_q_heads            = NQ;
    hdr.gqa_kv_heads           = NKV;
    hdr.gqa_head_dim           = HD;
    hdr.rope_rot_dim           = 8u;
    hdr.llm_rope_theta         = 10000000.0f;
    hdr.llm_rms_norm_eps       = 1e-6f;
    hdr.mrope_section[0]       = 2u;
    hdr.mrope_section[1]       = 1u;
    hdr.mrope_section[2]       = 1u;
    hdr.gdn_k_heads            = 4u;
    hdr.gdn_v_heads            = 4u;
    hdr.gdn_k_dim              = 16u;
    hdr.gdn_v_dim              = 16u;
    hdr.gdn_conv_kernel        = 4u;
    hdr.full_attn_interval     = 1u;
    hdr.gqa_layer_mask         = 1ULL;
    hdr.vit_tensor_count       = nv;
    hdr.llm_tensor_count       = nl;

    q4_vlocr_tensor_desc_t vdescs[32];
    q4_vlocr_tensor_desc_t ldescs[16];
    memset(vdescs, 0, sizeof(vdescs));
    memset(ldescs, 0, sizeof(ldescs));

    sb_append(&fbuf, &hdr, sizeof(hdr));
    hdr.vit_dir_off   = fbuf.len;
    hdr.vit_dir_bytes = (uint64_t)nv * sizeof(q4_vlocr_tensor_desc_t);
    sb_append(&fbuf, vdescs, (size_t)hdr.vit_dir_bytes);
    sb_pad_to(&fbuf, Q4_VLOCR_TENSOR_ALIGN);
    hdr.llm_dir_off   = fbuf.len;
    hdr.llm_dir_bytes = (uint64_t)nl * sizeof(q4_vlocr_tensor_desc_t);
    sb_append(&fbuf, ldescs, (size_t)hdr.llm_dir_bytes);
    sb_pad_to(&fbuf, Q4_VLOCR_PAGE_ALIGN);
    hdr.vit_data_off = fbuf.len;

    for (uint32_t i = 0u; i < nv; i++) {
        sb_pad_to(&fbuf, Q4_VLOCR_TENSOR_ALIGN);
        vdescs[i].role_id     = vit[i].role_id;
        vdescs[i].layer_id    = vit[i].layer_id;
        vdescs[i].qtype       = vit[i].qtype;
        vdescs[i].rows        = vit[i].rows;
        vdescs[i].cols        = vit[i].cols;
        vdescs[i].file_offset = fbuf.len;
        vdescs[i].byte_size   = vit[i].bytes;
        sb_append(&fbuf, vit[i].payload, vit[i].bytes);
    }
    sb_pad_to(&fbuf, Q4_VLOCR_PAGE_ALIGN);
    hdr.vit_data_bytes = fbuf.len - hdr.vit_data_off;
    hdr.llm_data_off   = fbuf.len;

    for (uint32_t i = 0u; i < nl; i++) {
        sb_pad_to(&fbuf, Q4_VLOCR_TENSOR_ALIGN);
        ldescs[i].role_id     = llm[i].role_id;
        ldescs[i].layer_id    = llm[i].layer_id;
        ldescs[i].qtype       = llm[i].qtype;
        ldescs[i].rows        = llm[i].rows;
        ldescs[i].cols        = llm[i].cols;
        ldescs[i].file_offset = fbuf.len;
        ldescs[i].byte_size   = llm[i].bytes;
        sb_append(&fbuf, llm[i].payload, llm[i].bytes);
    }
    hdr.llm_data_bytes   = fbuf.len - hdr.llm_data_off;
    hdr.total_file_bytes = fbuf.len;

    memcpy(fbuf.data + hdr.vit_dir_off, vdescs, (size_t)hdr.vit_dir_bytes);
    memcpy(fbuf.data + hdr.llm_dir_off, ldescs, (size_t)hdr.llm_dir_bytes);
    hdr.dir_crc32 = q4_vlocr_crc32(fbuf.data + hdr.vit_dir_off,
                                   (size_t)(hdr.vit_data_off - hdr.vit_dir_off));
    q4_ocr_sha256(fbuf.data + hdr.vit_data_off,
                  (size_t)(hdr.total_file_bytes - hdr.vit_data_off),
                  hdr.payload_sha256);
    hdr.header_crc32 = q4_vlocr_crc32(&hdr, offsetof(q4_vlocr_header_t, header_crc32));
    memcpy(fbuf.data, &hdr, sizeof(hdr));

    FILE *fp = fopen(path, "wb");
    int wrc = -1;
    if (fp) {
        if (fwrite(fbuf.data, 1u, fbuf.len, fp) == fbuf.len) wrc = 0;
        if (fclose(fp) != 0) wrc = -1;
    }
    free(fbuf.data);
    for (uint32_t i = 0u; i < nv; i++) free(vit[i].payload);
    for (uint32_t i = 0u; i < nl; i++) free(llm[i].payload);
    return wrc;

fail:
    for (uint32_t i = 0u; i < nv; i++) free(vit[i].payload);
    for (uint32_t i = 0u; i < nl; i++) free(llm[i].payload);
    return -1;
}

static void test_community_209_200_vlocr_hardening(const char *argv0) {
    printf("[vlocr-test] 7. Community Hardening (#209 PR203-1..7 & #200 PR185-1)...\n");

    const long pid = (long)getpid();
    char base_p[160], bypass_p[160], fifo_p[160], sym_vo[160], sym_wq[160], wq_p[160];
    snprintf(base_p,   sizeof(base_p),   "/tmp/test_vlocr_c209_base_%ld.q4vo",   pid);
    snprintf(bypass_p, sizeof(bypass_p), "/tmp/test_vlocr_c209_nosha_%ld.q4vo",  pid);
    snprintf(fifo_p,   sizeof(fifo_p),   "/tmp/test_vlocr_c209_fifo_%ld.q4vo",   pid);
    snprintf(sym_vo,   sizeof(sym_vo),   "/tmp/test_vlocr_c209_symvo_%ld.q4vo",  pid);
    snprintf(sym_wq,   sizeof(sym_wq),   "/tmp/test_vlocr_c209_symwq_%ld.q4ocr", pid);
    snprintf(wq_p,     sizeof(wq_p),     "/tmp/test_vlocr_c209_wq_%ld.q4ocr",    pid);

    CHECK(write_synthetic_q4vo_ex(base_p, 24u, Q4_VLOCR_OVISOCR3_GQA_MASK,
                                  Q4_VLOCR_QT_W4_G64, true, false, 20901u) == 0,
          "7.0 write base synthetic .q4vo");

    /* 7.1 [PR203-1] / #200 [PR185-1]: Fail-closed SHA-256 bypass attempt */
    {
        FILE *fp = fopen(base_p, "rb");
        CHECK(fp != NULL, "7.1 open base .q4vo");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            const long sz = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            uint8_t *buf = (uint8_t *)malloc((size_t)sz);
            if (buf && sz > 0 && fread(buf, 1u, (size_t)sz, fp) == (size_t)sz) {
                q4_vlocr_header_t h;
                if ((size_t)sz >= sizeof(h)) {
                    memcpy(&h, buf, sizeof(h));
                    /* Attacker clears Q4_VLOCR_FLAG_HAS_PAYLOAD_SHA256, tampers LLM weight,
                     * and updates only non-cryptographic header_crc32! */
                    h.flags &= ~Q4_VLOCR_FLAG_HAS_PAYLOAD_SHA256;
                    if (h.llm_data_off < (uint64_t)sz) {
                        buf[h.llm_data_off] ^= 0xA5u;
                    }
                    h.header_crc32 = q4_vlocr_crc32(&h, offsetof(q4_vlocr_header_t, header_crc32));
                    memcpy(buf, &h, sizeof(h));
                }

                FILE *wf = fopen(bypass_p, "wb");
                if (wf) {
                    (void)fwrite(buf, 1u, (size_t)sz, wf);
                    fclose(wf);
                }

                q4_vlocr_opts_t opts;
                q4_vlocr_opts_default(&opts); /* verify_sha256 == true by default! */
                q4_vlocr_engine_t *eng = NULL;
                int rc = q4_vlocr_open(bypass_p, &opts, &eng);
                CHECK(rc == Q4_VLOCR_ERR_INTEGRITY && eng == NULL,
                      "7.1 [PR203-1/#200] fail-closed Q4_VLOCR_ERR_INTEGRITY when SHA-256 flag stripped");
                q4_vlocr_close(eng);

                /* Explicit verify_sha256=false still allowed when caller opts out */
                opts.verify_sha256 = false;
                rc = q4_vlocr_open(bypass_p, &opts, &eng);
                CHECK(rc == Q4_VLOCR_OK && eng != NULL,
                      "7.1 [PR203-1] explicit verify_sha256=false opt-out remains functional");
                q4_vlocr_close(eng);
            }
            free(buf);
            fclose(fp);
        }
        (void)remove(bypass_p);
    }

    /* 7.2 [PR203-3]: FIFO non-blocking rejection & O_NOFOLLOW in q4_vlocr_probe_file_magic */
    {
        (void)remove(fifo_p);
        if (mkfifo(fifo_p, 0600) == 0) {
            q4_vlocr_container_kind_t k = Q4_VLOCR_CONTAINER_VLOCR;
            int prc = q4_vlocr_probe_file_magic(fifo_p, &k);
            q4_vlocr_engine_t *eng = NULL;
            int orc = q4_vlocr_open(fifo_p, NULL, &eng);
            CHECK(prc == Q4_VLOCR_ERR_FORMAT && k == Q4_VLOCR_CONTAINER_UNKNOWN &&
                  orc == Q4_VLOCR_ERR_FORMAT && eng == NULL,
                  "7.2 [PR203-3] FIFO rejected immediately (O_NONBLOCK, 0 hang) in probe_file_magic & open");
            (void)remove(fifo_p);
        }

        /* Write minimal Q4OCR001 magic file & symlink both Q4VO and Q4OCR001 */
        FILE *wf = fopen(wq_p, "wb");
        if (wf) {
            (void)fwrite("Q4OCR001", 1u, 8u, wf);
            fclose(wf);
        }
        (void)remove(sym_vo);
        (void)remove(sym_wq);
        if (symlink(base_p, sym_vo) == 0 && symlink(wq_p, sym_wq) == 0) {
            q4_vlocr_container_kind_t k1 = Q4_VLOCR_CONTAINER_VLOCR;
            q4_vlocr_container_kind_t k2 = Q4_VLOCR_CONTAINER_WARAQA;
            int rc1 = q4_vlocr_probe_file_magic(sym_vo, &k1);
            int rc2 = q4_vlocr_probe_file_magic(sym_wq, &k2);
            CHECK(rc1 == Q4_VLOCR_ERR_IO && k1 == Q4_VLOCR_CONTAINER_UNKNOWN &&
                  rc2 == Q4_VLOCR_ERR_IO && k2 == Q4_VLOCR_CONTAINER_UNKNOWN,
                  "7.2 [PR203-3] O_NOFOLLOW rejects symlinks to both Q4VO and Q4OCR001 in probe_file_magic");
        }
        (void)remove(sym_vo);
        (void)remove(sym_wq);
        (void)remove(wq_p);
    }

    /* 7.3 [PR203-4]: Multi-array JSON parsing AND Mushaf tiled grounded JSON merge + Y remap */
    {
        const char *two_arrays =
            "[{\"bbox\":[50,100,950,350],\"type\":\"text\",\"text\":\"Strip0\"}]\n"
            "[{\"bbox\":[50,600,950,900],\"type\":\"text\",\"text\":\"Strip1\"}]";
        q4_vlocr_doc_t mdoc;
        CHECK(q4_vlocr_parse_grounded_output(two_arrays, 1000u, 2000u, &mdoc) == Q4_OCR_OK &&
              mdoc.n_blocks == 2u &&
              strcmp(mdoc.blocks[0].plain_text, "Strip0") == 0 &&
              strcmp(mdoc.blocks[1].plain_text, "Strip1") == 0,
              "7.3a [PR203-4] vlocr_try_parse_json_blocks parses consecutive JSON arrays without dropping strips 1..N-1");
        q4_vlocr_doc_free(&mdoc);

        char jmodel[160], jpdf[160];
        snprintf(jmodel, sizeof(jmodel), "/tmp/test_vlocr_c209_jblk_%ld.q4vo", pid);
        snprintf(jpdf,   sizeof(jpdf),   "/tmp/test_vlocr_c209_jblk_%ld.pdf",  pid);
        CHECK(write_synthetic_q4vo_json_vocab(jmodel, 20904u) == 0,
              "7.3b write grounded-JSON-vocab synthetic .q4vo");

        q4_vlocr_opts_t jopts;
        q4_vlocr_opts_default(&jopts);
        jopts.num_threads         = 2u;
        jopts.max_context_len     = 128u;
        jopts.override_min_pixels = true;
        jopts.img_min_pixels      = 64u;
        jopts.img_max_pixels      = 512u;
        q4_vlocr_engine_t *jeng = NULL;
        CHECK(q4_vlocr_open(jmodel, &jopts, &jeng) == Q4_VLOCR_OK && jeng != NULL,
              "7.3b open grounded-JSON-vocab engine");
        if (jeng) {
            const uint32_t tw = 16u, th = 48u;
            uint8_t tall[16u * 48u * 4u];
            memset(tall, 255, sizeof(tall));
            for (uint32_t y = 4u; y < 12u; y++)
                memset(tall + (size_t)y * tw * 4u, 25, (size_t)tw * 4u);
            for (uint32_t y = 32u; y < 40u; y++)
                memset(tall + (size_t)y * tw * 4u, 25, (size_t)tw * 4u);

            q4_vlocr_strip_opts_t so;
            q4_vlocr_strip_opts_default(&so);
            so.max_strip_height = 24u;
            so.overlap_px       = 4u;
            so.valley_search_px = 6u;

            q4_vlocr_gen_opts_t go;
            q4_vlocr_gen_opts_default(&go);
            go.max_new_tokens = 1u; /* emits exactly 1 valid grounded JSON array per strip */
            const int32_t pref[1] = { 58 };
            const int32_t suff[1] = { 1 };
            q4_vlocr_result_t tres;
            CHECK(q4_vlocr_recognize_tiled_rgba(jeng, tall, tw, th, &so,
                                                pref, 1u, suff, 1u, &go,
                                                NULL, NULL, &tres) == Q4_VLOCR_OK &&
                  tres.stats.n_strips == 2u && tres.text != NULL,
                  "7.3b tiled recognize succeeds across 2 strips in grounded JSON mode");
            if (tres.text) {
                /* Must be ONE merged valid JSON array containing BOTH strips with remapped Y! */
                CHECK(tres.text[0] == '[' && strstr(tres.text, "]\n[") == NULL,
                      "7.3b [PR203-4] merged tiled JSON is a single valid JSON array");
                q4_vlocr_doc_t tdoc;
                CHECK(q4_vlocr_parse_grounded_output(tres.text, tw, th, &tdoc) == Q4_OCR_OK &&
                      tdoc.n_blocks == 2u,
                      "7.3b [PR203-4] both strip 0 and strip 1 grounded blocks preserved");
                if (tdoc.n_blocks == 2u) {
                    /* Strip 0 covers top half (y0=0, y1~22..26): remapped y1 < 500;
                     * Strip 1 covers bottom half (y0~20..24, y1=48): remapped y0 > 450 & y1 > 800! */
                    CHECK(tdoc.blocks[0].bbox_norm[1] < 200.0f &&
                          tdoc.blocks[0].bbox_norm[3] < 500.0f &&
                          tdoc.blocks[1].bbox_norm[1] > 450.0f &&
                          tdoc.blocks[1].bbox_norm[3] > 800.0f,
                          "7.3b [PR203-4] per-strip Y bboxes accurately remapped to full-page [0, 1000)");
                }
                q4_vlocr_doc_free(&tdoc);

                char *rjson = q4_vlocr_format_result_json(jeng, &tres, tw, th, 1.0);
                CHECK(rjson != NULL &&
                      count_substr_occurrences(rjson, "\"bbox_norm\":[") == 2u,
                      "7.3b [PR203-4] formatted result JSON keeps ALL strips in blocks[]/lines[]");
                free(rjson);

                CHECK(q4_vlocr_export_searchable_pdf(tres.text, tall, sizeof(tall),
                                                     (int)tw, (int)th, jpdf) == Q4_OCR_OK,
                      "7.3b [PR203-4] Searchable PDF export succeeds on merged multi-strip JSON");
                (void)remove(jpdf);
            }
            q4_vlocr_result_free(&tres);

            /* 7.3c [PR203-4 P0]: Empty grounded JSON containers ("[]", {"blocks":[]}, empty figure)
             * MUST parse as valid 0-block JSON (not non-JSON prose!), and a blank middle strip
             * returning "[]" MUST NOT abort JSON merging or destroy Y-remapping on 3-strip pages! */
            {
                q4_vlocr_doc_t ed;
                CHECK(q4_vlocr_parse_grounded_json_only("[]", 100u, 100u, &ed) == 1 && ed.n_blocks == 0u,
                      "7.3c parse_grounded_json_only accepts empty [] as valid 0-block JSON");
                q4_vlocr_doc_free(&ed);
                CHECK(q4_vlocr_parse_grounded_json_only("{\"blocks\":[]}", 100u, 100u, &ed) == 1 && ed.n_blocks == 0u,
                      "7.3c parse_grounded_json_only accepts {\"blocks\":[]} as valid 0-block JSON");
                q4_vlocr_doc_free(&ed);
                CHECK(q4_vlocr_parse_grounded_json_only("[{\"bbox\":[10,20,30,40],\"type\":\"figure\",\"text\":\"\"}]",
                                                        100u, 100u, &ed) == 1 && ed.n_blocks == 0u,
                      "7.3c parse_grounded_json_only accepts empty-text figure block as valid 0-block JSON");
                q4_vlocr_doc_free(&ed);
                CHECK(q4_vlocr_parse_grounded_json_only("```json\n[]\n```", 100u, 100u, &ed) == 1 && ed.n_blocks == 0u,
                      "7.3c parse_grounded_json_only accepts fenced empty [] as valid 0-block JSON");
                q4_vlocr_doc_free(&ed);
                CHECK(q4_vlocr_parse_grounded_json_only("[1] footnote prose", 100u, 100u, &ed) == 0 &&
                      q4_vlocr_parse_grounded_json_only("[10,20,30,40] inline", 100u, 100u, &ed) == 0 &&
                      q4_vlocr_parse_grounded_json_only("[] trailing prose", 100u, 100u, &ed) == 0 &&
                      q4_vlocr_parse_grounded_json_only("plain Arabic text", 100u, 100u, &ed) == 0,
                      "7.3c parse_grounded_json_only still rejects non-JSON prose and inline boxes");

                /* Build untied 4-layer synthetic .q4vo so opaque white vs opaque dark
                 * strips predict distinct token IDs, map blank token -> "[]" and dark
                 * token -> LineA JSON, and verify 3-strip 16x72 tiling! */
                char j3model[160];
                snprintf(j3model, sizeof(j3model), "/tmp/test_vlocr_c209_j3_%ld.q4vo", pid);
                CHECK(write_synthetic_q4vo_ex(j3model, 4u, 0x8ULL,
                                              Q4_VLOCR_QT_F16, false, false, 2u) == 0,
                      "7.3c build untied synthetic .q4vo for 3-strip empty-JSON test");
                q4_vlocr_engine_t *j3probe = NULL;
                int32_t tok_blank = -1, tok_dark = -1;
                q4_vlocr_gen_opts_t go3;
                q4_vlocr_gen_opts_default(&go3);
                go3.max_new_tokens = 1u;
                go3.stop_on_eos    = false;
                if (q4_vlocr_open(j3model, &jopts, &j3probe) == Q4_VLOCR_OK && j3probe != NULL) {
                    uint8_t s_blank[16u * 24u * 4u];
                    uint8_t s_dark[16u * 24u * 4u];
                    fill_rgba_rect(s_blank, 16u, 24u, 0u, 0u, 16u, 24u, 255u, 255u, 255u);
                    fill_rgba_rect(s_dark,  16u, 24u, 0u, 0u, 16u, 24u,  10u,  10u,  10u);
                    q4_vlocr_result_t r_bl, r_dk;
                    if (q4_vlocr_recognize_rgba(j3probe, s_blank, 16u, 24u, pref, 1u, NULL, 0u, &go3,
                                                NULL, NULL, &r_bl) == Q4_VLOCR_OK && r_bl.n_tokens == 1u) {
                        tok_blank = r_bl.token_ids[0];
                    }
                    q4_vlocr_result_free(&r_bl);
                    if (q4_vlocr_recognize_rgba(j3probe, s_dark, 16u, 24u, pref, 1u, NULL, 0u, &go3,
                                                NULL, NULL, &r_dk) == Q4_VLOCR_OK && r_dk.n_tokens == 1u) {
                        tok_dark = r_dk.token_ids[0];
                    }
                    q4_vlocr_result_free(&r_dk);
                    q4_vlocr_close(j3probe);
                }
                CHECK(tok_blank >= 0 && tok_dark >= 0 && tok_blank != tok_dark,
                      "7.3c distinct blank vs dark strip tokens for 3-strip empty-JSON repro");

                if (tok_blank >= 0 && tok_dark >= 0 && tok_blank != tok_dark) {
                    CHECK(rewrite_q4vo_token_table(j3model, j3model,
                              "[{\"bbox\":[100,200,900,800],\"type\":\"text\",\"text\":\"LineA\"}]",
                              tok_blank, "[]") == 0,
                          "7.3c write 3-strip mixed empty-JSON/LineA synthetic .q4vo");
                    q4_vlocr_engine_t *j3eng = NULL;
                    CHECK(q4_vlocr_open(j3model, &jopts, &j3eng) == Q4_VLOCR_OK && j3eng != NULL,
                          "7.3c open 3-strip mixed empty-JSON/LineA engine");
                    if (j3eng) {
                        const uint32_t w3 = 16u, h3 = 72u;
                        uint8_t p3[16u * 72u * 4u];
                        fill_rgba_rect(p3, w3, h3, 0u, 0u, w3, h3, 255u, 255u, 255u);
                        /* Strip 0 [0..24) dark, Strip 1 [24..48) blank, Strip 2 [48..72) dark */
                        fill_rgba_rect(p3, w3, h3, 0u,  0u, w3, 24u, 10u, 10u, 10u);
                        fill_rgba_rect(p3, w3, h3, 0u, 48u, w3, 72u, 10u, 10u, 10u);

                        q4_vlocr_strip_opts_t so3;
                        q4_vlocr_strip_opts_default(&so3);
                        so3.max_strip_height = 24u;
                        so3.overlap_px       = 1u; /* half_ov == 0 -> exact [0..24), [24..48), [48..72) */
                        so3.valley_search_px = 0u;
                        so3.flags           |= Q4_VLOCR_TILER_NO_PAGE_CROP |
                                               Q4_VLOCR_TILER_NO_DESKEW |
                                               Q4_VLOCR_TILER_NO_ILLUM_NORM;

                        q4_vlocr_result_t r3;
                        CHECK(q4_vlocr_recognize_tiled_rgba(j3eng, p3, w3, h3, &so3,
                                                            pref, 1u, NULL, 0u, &go3,
                                                            NULL, NULL, &r3) == Q4_VLOCR_OK &&
                              r3.stats.n_strips == 3u && r3.text != NULL,
                              "7.3c 3-strip page with blank middle \"[]\" strip succeeds");
                        if (r3.text) {
                            q4_vlocr_doc_t d3;
                            CHECK(r3.text[0] == '[' && strstr(r3.text, "]\n[") == NULL &&
                                  q4_vlocr_parse_grounded_output(r3.text, w3, h3, &d3) == Q4_OCR_OK &&
                                  d3.n_blocks == 2u &&
                                  d3.blocks[0].bbox_norm[1] < 100.0f &&
                                  d3.blocks[0].bbox_norm[3] < 350.0f &&
                                  d3.blocks[1].bbox_norm[1] > 700.0f &&
                                  d3.blocks[1].bbox_norm[3] > 900.0f,
                                  "7.3c [P0] blank middle \"[]\" strip preserves full-page Y remap & both dark strips!");
                            q4_vlocr_doc_free(&d3);
                        }
                        q4_vlocr_result_free(&r3);

                        /* All-blank 3-strip page returning "[]" on every strip -> emits "[]" */
                        fill_rgba_rect(p3, w3, h3, 0u, 0u, w3, h3, 255u, 255u, 255u);
                        q4_vlocr_result_t r_all_bl;
                        CHECK(q4_vlocr_recognize_tiled_rgba(j3eng, p3, w3, h3, &so3,
                                                            pref, 1u, NULL, 0u, &go3,
                                                            NULL, NULL, &r_all_bl) == Q4_VLOCR_OK &&
                              r_all_bl.text != NULL && strcmp(r_all_bl.text, "[]") == 0,
                              "7.3c [P0] all-blank grounded JSON strips emit clean \"[]\"");
                        q4_vlocr_result_free(&r_all_bl);
                        q4_vlocr_close(j3eng);
                    }
                }
                (void)remove(j3model);
            }

            /* 7.3d [PR203-4 P1]: Single-strip cropped Mushaf grounded JSON stream_cb == out_res->text */
            {
                const uint32_t mw = 256u, mh = 256u;
                uint8_t *mpage = (uint8_t *)malloc((size_t)mw * (size_t)mh * 4u);
                CHECK(mpage != NULL, "7.3d alloc 256x256 cropped single-strip page");
                if (mpage) {
                    /* Dark outer desk margins [0..48) & [208..256), bright inner page [48..208) with 2 text lines */
                    fill_rgba_rect(mpage, mw, mh, 0u, 0u, mw, mh, 20u, 20u, 24u);
                    fill_rgba_rect(mpage, mw, mh, 48u, 24u, 208u, 232u, 248u, 246u, 240u);
                    fill_rgba_rect(mpage, mw, mh, 70u, 70u, 186u, 96u, 22u, 22u, 24u);
                    fill_rgba_rect(mpage, mw, mh, 70u, 140u, 186u, 166u, 22u, 22u, 24u);

                    q4_vlocr_strip_opts_t sm;
                    q4_vlocr_strip_opts_default(&sm);
                    sm.flags |= Q4_VLOCR_TILER_NO_DESKEW | Q4_VLOCR_TILER_NO_ILLUM_NORM;

                    stream_acc_t macc;
                    memset(&macc, 0, sizeof(macc));
                    macc.all_valid_utf8 = true;
                    q4_vlocr_result_t mres;
                    CHECK(q4_vlocr_recognize_tiled_rgba(jeng, mpage, mw, mh, &sm,
                                                        pref, 1u, suff, 1u, &go,
                                                        test_stream_cb, &macc, &mres) == Q4_VLOCR_OK &&
                          mres.text != NULL,
                          "7.3d single-strip cropped Mushaf grounded JSON recognize succeeds");
                    if (mres.text) {
                        q4_vlocr_doc_t md;
                        CHECK(macc.all_valid_utf8 &&
                              strcmp(macc.buf, mres.text) == 0 &&
                              q4_vlocr_parse_grounded_output(mres.text, mw, mh, &md) == Q4_OCR_OK &&
                              md.n_blocks == 1u &&
                              md.blocks[0].bbox_norm[0] > 180.0f &&
                              md.blocks[0].bbox_norm[2] < 820.0f,
                              "7.3d [P1] single-strip cropped stream_cb matches remapped out_res->text byte-for-byte!");
                        q4_vlocr_doc_free(&md);
                    }
                    q4_vlocr_result_free(&mres);
                    free(mpage);
                }
            }

            q4_vlocr_close(jeng);
        }
        (void)remove(jmodel);
    }

    /* 7.4 [PR203-6]: Header pixel bounds, multi-GB LLM KV OOM bomb & ViT scratch/token cap */
    {
        FILE *fp = fopen(base_p, "rb");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            const uint64_t fsz = (uint64_t)ftell(fp);
            fseek(fp, 0, SEEK_SET);
            q4_vlocr_header_t h;
            if (fread(&h, 1u, sizeof(h), fp) == sizeof(h)) {
                q4_vlocr_header_t h1 = h;
                h1.img_min_pixels = (32u * 1024u * 1024u) + 1u;
                h1.header_crc32   = q4_vlocr_crc32(&h1, offsetof(q4_vlocr_header_t, header_crc32));
                q4_vlocr_header_t h2 = h;
                h2.img_max_pixels = (32u * 1024u * 1024u) + 1u;
                h2.header_crc32   = q4_vlocr_crc32(&h2, offsetof(q4_vlocr_header_t, header_crc32));
                q4_vlocr_header_t h3 = h;
                h3.img_min_pixels = 8192u;
                h3.img_max_pixels = 4096u;
                h3.header_crc32   = q4_vlocr_crc32(&h3, offsetof(q4_vlocr_header_t, header_crc32));
                CHECK(q4_vlocr_validate_header(&h1, fsz) == Q4_VLOCR_ERR_FORMAT &&
                      q4_vlocr_validate_header(&h2, fsz) == Q4_VLOCR_ERR_FORMAT &&
                      q4_vlocr_validate_header(&h3, fsz) == Q4_VLOCR_ERR_FORMAT,
                      "7.4a [PR203-6] validate_header bounds img_min_pixels/img_max_pixels <= 32M and min<=max");
            }
            fclose(fp);
        }

        /* 8.59 GiB KV state OOM bomb rejected fail-closed BEFORE calloc! */
        char bomb_p[160];
        snprintf(bomb_p, sizeof(bomb_p), "/tmp/test_vlocr_c209_kvbomb_%ld.q4vo", pid);
        CHECK(write_synthetic_q4vo_kv_oom_bomb(bomb_p) == 0,
              "7.4b write 1-layer 8.59 GiB KV state OOM bomb pack");
        q4_vlocr_opts_t bopts;
        q4_vlocr_opts_default(&bopts);
        bopts.max_context_len = 32768u;
        bopts.kv_fp16         = false;
        q4_vlocr_engine_t *beng = NULL;
        CHECK(q4_vlocr_open(bomb_p, &bopts, &beng) == Q4_VLOCR_ERR_OOM && beng == NULL,
              "7.4b [PR203-6] q4_vlocr_open rejects >2 GiB aggregate LLM state OOM bomb fail-closed");
        q4_vlocr_close(beng);
        (void)remove(bomb_p);

        /* ViT token/scratch OOM bomb rejected BEFORE mmap/malloc! */
        q4_vlocr_opts_t vopts;
        q4_vlocr_opts_default(&vopts);
        vopts.num_threads         = 1u;
        vopts.max_context_len     = 64u;
        vopts.override_min_pixels = true;
        vopts.img_min_pixels      = 20000000u; /* P=4 => 1.25M patches > Q4_VLOCR_MAX_VIT_TOKENS */
        vopts.img_max_pixels      = 20000000u;
        q4_vlocr_engine_t *veng = NULL;
        CHECK(q4_vlocr_open(base_p, &vopts, &veng) == Q4_VLOCR_OK && veng != NULL,
              "7.4c open engine for ViT OOM guard test");
        if (veng) {
            uint8_t tiny_rgba[16u * 16u * 4u];
            memset(tiny_rgba, 128, sizeof(tiny_rgba));
            q4_vlocr_vit_emb_t emb;
            int erc = q4_vlocr_encode_rgba(veng, tiny_rgba, 16u, 16u, &emb);
            q4_vlocr_stats_t vst;
            q4_vlocr_get_stats(veng, &vst);
            CHECK(erc == Q4_VLOCR_ERR_OOM && vst.vit_mapped_bytes == 0ULL,
                  "7.4c [PR203-6] q4_vlocr_encode_rgba caps ViT tokens/scratch before mmap/malloc");
            q4_vlocr_vit_emb_free(&emb);
            q4_vlocr_close(veng);
        }
    }

    /* 7.5 [PR203-7]: q4_vlocr_strip_opts_for_page clamps budget_h == 0 down to min_strip_h */
    {
        q4_vlocr_header_t shdr;
        memset(&shdr, 0, sizeof(shdr));
        shdr.vit_patch_size    = 4u;
        shdr.vit_spatial_merge = 2u; /* align=8, min_strip_h=16 */
        shdr.img_max_pixels    = 32u; /* budget_h = (32*156/100)/64 = 0ULL! */
        q4_vlocr_strip_opts_t sopts;
        q4_vlocr_strip_opts_for_page(&shdr, 64u, 100u, false, 0u, &sopts);
        CHECK(sopts.max_strip_height == 16u,
              "7.5 [PR203-7] budget_h==0 clamps target_h down to min_strip_h (16), NOT up to aspect_h (64)");
    }

    /* 7.6 [PR203-5 & PR203-7] CLI subprocess verification (if sibling q4-ocr-cpu is present) */
    {
        char cli_path[512];
        cli_path[0] = '\0';
        if (argv0) {
            const char *sl = strrchr(argv0, '/');
            if (sl && (size_t)(sl - argv0) + 16u < sizeof(cli_path)) {
                const size_t dlen = (size_t)(sl - argv0);
                memcpy(cli_path, argv0, dlen);
                snprintf(cli_path + dlen, sizeof(cli_path) - dlen, "/q4-ocr-cpu");
            }
        }
        if (cli_path[0] == '\0' || access(cli_path, X_OK) != 0) {
            snprintf(cli_path, sizeof(cli_path), "./src_ocr/build/q4-ocr-cpu");
        }
        if (access(cli_path, X_OK) == 0) {
            char parch_rgba[160], ascii_rgba[160], tall_rgba[160], cli_pdf[160];
            snprintf(parch_rgba, sizeof(parch_rgba), "/tmp/test_vlocr_c209_parch_%ld.rgba", pid);
            snprintf(ascii_rgba, sizeof(ascii_rgba), "/tmp/test_vlocr_c209_rgba_%ld.rgba",  pid);
            snprintf(tall_rgba,  sizeof(tall_rgba),  "/tmp/test_vlocr_c209_tall_%ld.rgba",  pid);
            snprintf(cli_pdf,    sizeof(cli_pdf),    "/tmp/test_vlocr_c209_cli_%ld.pdf",    pid);

            uint8_t r16[16u * 16u * 4u];
            for (size_t i = 0u; i < 16u * 16u; i++) {
                r16[i * 4u + 0u] = 0xFFu;
                r16[i * 4u + 1u] = 0xD8u; /* JPEG SOI magic bytes in raw parchment pixel! */
                r16[i * 4u + 2u] = 0xC0u;
                r16[i * 4u + 3u] = 0xFFu;
            }
            FILE *f1 = fopen(parch_rgba, "wb");
            if (f1) { (void)fwrite(r16, 1u, sizeof(r16), f1); fclose(f1); }

            memcpy(r16, "RGBA", 4u); /* ASCII "RGBA" header collision in raw top-left pixel! */
            FILE *f2 = fopen(ascii_rgba, "wb");
            if (f2) { (void)fwrite(r16, 1u, sizeof(r16), f2); fclose(f2); }

            uint8_t r_tall[32u * 64u * 4u];
            memset(r_tall, 240, sizeof(r_tall));
            FILE *f3 = fopen(tall_rgba, "wb");
            if (f3) { (void)fwrite(r_tall, 1u, sizeof(r_tall), f3); fclose(f3); }

            /* Subprocess helper via fork+execv (argv-safe, zero shell) */
            const char *tests_img[3] = { parch_rgba, ascii_rgba, tall_rgba };
            const char *tests_sz[3]  = { "16x16",    "16x16",    "32x64"   };
            for (int ti = 0; ti < 3; ti++) {
                pid_t cp = fork();
                if (cp == 0) {
                    int dn = open("/dev/null", O_WRONLY);
                    if (dn >= 0) {
                        if (dup2(dn, STDOUT_FILENO) < 0) _exit(126);
                        if (dup2(dn, STDERR_FILENO) < 0) _exit(126);
                        close(dn);
                    }
                    if (ti == 0) {
                        char *av[] = {
                            cli_path, "--model", base_p, "--image", (char *)tests_img[ti],
                            "--rgba-size", (char *)tests_sz[ti], "--max-tokens", "2",
                            "--pdf-out", cli_pdf, NULL
                        };
                        execv(cli_path, av);
                    } else if (ti == 1) {
                        char *av[] = {
                            cli_path, "--model", base_p, "--image", (char *)tests_img[ti],
                            "--rgba-size", (char *)tests_sz[ti], "--max-tokens", "2", NULL
                        };
                        execv(cli_path, av);
                    } else {
                        char *av[] = {
                            cli_path, "--model", base_p, "--image", (char *)tests_img[ti],
                            "--rgba-size", (char *)tests_sz[ti], "--max-pixels", "128",
                            "--max-tokens", "2", NULL
                        };
                        execv(cli_path, av);
                    }
                    _exit(127);
                }
                int st = 0;
                if (cp > 0) (void)waitpid(cp, &st, 0);
                CHECK(cp > 0 && WIFEXITED(st) && WEXITSTATUS(st) == 0,
                      (ti == 0) ? "7.6a [PR203-5] CLI --rgba-size decodes #FFD8xx raw RGBA & exports PDF"
                    : (ti == 1) ? "7.6b [PR203-5] CLI --rgba-size decodes \"RGBA\"-prefixed raw RGBA"
                                : "7.6c [PR203-7] CLI --max-pixels 128 overrides header max_pixels cleanly");
            }
            (void)remove(parch_rgba);
            (void)remove(ascii_rgba);
            (void)remove(tall_rgba);
            (void)remove(cli_pdf);
        }
    }

    (void)remove(base_p);
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--eval-q4vo") == 0) {
        return run_eval_q4vo_cli(argv[2]);
    }
    printf("=== q4-vlocr bare-metal C11 Q4VLOCR v1 (OvisOCR3 + Nuqta) unit tests ===\n");
    test_abi_and_masks();
    test_e2e_ovis_and_nuqta();
    test_malformed_and_fuzz();
    test_bbox_table_pdf_bridge();
    test_uthmani_quran_and_mushaf_tiling();
    test_mushaf_tiler_and_anchored_stitcher();
    test_community_209_200_vlocr_hardening(argv[0]);
    printf("VLOCR RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
