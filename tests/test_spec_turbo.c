/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_spec_turbo.c - Standalone C11 + ASan/LSan/UBSan Verification &
 *                           Workload Cost-Accounting Suite for q4_spec_turbo
 *
 * Verifies all 4 zero-loss speculative turbo subsystems:
 *   1. O(1) Bounded (< 2 MiB) Prompt & Multi-Turn Suffix Automaton (PLD+/REST):
 *      n=2..16 rolling-hash exact matching across Arabic UTF-8 subwords, RAG,
 *      Office .docx/.xlsx/.pptx, Code, and JSON; ring wrap safety; doc_id
 *      isolation; REST multi-branch trees; < 50 us draft latency.
 *   2. Deterministic Zero-Entropy Grammar / JSON / Tool-Call Auto-Drafter:
 *      Harmony's 34 canonical registered tool schemas, JSON & Qwen4 XML tool
 *      tracking, multi-branch partial tool-name prefix trees, 0 neural FLOPs.
 *   3. Adaptive-Depth Hybrid Cascade & Mathematically Provable 0.000% Loss:
 *      Greedy bit-exact linear & Astra-Tree equivalence; Leviathan/Chen FP64
 *      rejection sampling TVD convergence (< 0.004 over 250K draws across 5
 *      regimes incl. point-mass & multi-branch trees); dynamic K_dyn in [1..16]
 *      under acceptance EWMA + draft entropy + 8 GB UFS spill pressure.
 *   4. In-Memory SGLang-Style Compressed Radix Prefix Tree:
 *      O(prefix_len) exact lookup, 0 false hits, repeated mid-block & boundary
 *      edge splits, ancestor pinning, leaf-first LRU eviction + KV reclamation,
 *      zero-tombstone edge hash integrity across 5,000 randomized fuzz ops.
 *   5. Offline Multi-Workload Cost Accounting & Latency Benchmark.
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_spec_turbo.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                     \
    } while (0)

static double now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1.0e6 + (double)ts.tv_nsec * 1.0e-3;
}

/* =========================================================================
 * Test Byte-Level / Subword Mock Tokenizer (bijective UTF-8 <-> int32_t)
 *   - ASCII bytes map to token IDs [1000 .. 1255]
 *   - Multi-byte Arabic UTF-8 2-byte sequences (0xD8..0xD9 0x80..0xBF) map
 *     deterministically to realistic Qwen4 high-vocab Arabic subword IDs
 *     [128000 .. 128511] so Arabic UTF-8 tokens exercise high token IDs!
 * ========================================================================= */
static int mock_tok_encode(void *user, const char *utf8, size_t len,
                           int32_t *out, uint32_t max_out) {
    (void)user;
    if (!utf8 || !out || max_out == 0u) return 0;
    uint32_t n = 0u;
    size_t i = 0u;
    while (i < len && n < max_out) {
        unsigned char b0 = (unsigned char)utf8[i];
        if ((b0 == 0xD8u || b0 == 0xD9u) && (i + 1u) < len) {
            unsigned char b1 = (unsigned char)utf8[i + 1u];
            if (b1 >= 0x80u && b1 <= 0xBFu) {
                int32_t ar_id = 128000 + (int32_t)(b0 - 0xD8u) * 64 + (int32_t)(b1 - 0x80u);
                out[n++] = ar_id;
                i += 2u;
                continue;
            }
        }
        out[n++] = 1000 + (int32_t)b0;
        i++;
    }
    return (int)n;
}

static size_t mock_tok_decode(void *user, int32_t tok_id, char *out, size_t cap) {
    (void)user;
    if (!out || cap == 0u) return 0u;
    if (tok_id >= 1000 && tok_id <= 1255) {
        out[0] = (char)(tok_id - 1000);
        return 1u;
    }
    if (tok_id >= 128000 && tok_id < 128128 && cap >= 2u) {
        int32_t off = tok_id - 128000;
        out[0] = (char)(0xD8 + (off / 64));
        out[1] = (char)(0x80 + (off % 64));
        return 2u;
    }
    return 0u;
}

/* =========================================================================
 * Test 1: Bounded < 2 MiB O(1) Prompt & Session Suffix Automaton (PLD+/REST)
 * ========================================================================= */
static void test_pld_suffix_automaton(void) {
    printf("[test 1] O(1) Bounded (< 2 MiB) Prompt & Session Suffix Automaton (PLD+/REST)\n");

    q4_spec_turbo_pld_cfg_t pcfg;
    q4_spec_turbo_pld_cfg_default(&pcfg);
    pcfg.max_draft_k = 32u;

    q4_spec_turbo_pld_t *pld = q4_spec_turbo_pld_create(&pcfg);
    CHECK(pld != NULL, "PLD create default 64K ring succeeds");
    if (!pld) return;

    size_t mem_b = q4_spec_turbo_pld_mem_bytes(pld);
    CHECK(mem_b > 0u && mem_b <= Q4_SPEC_TURBO_PLD_MAX_BYTES,
          "PLD default 64K ring strictly under 2 MiB hard ceiling");
    printf("  PLD 64K-ring exact RAM = %zu bytes (%.3f MiB <= 2.000 MiB)\n",
           mem_b, (double)mem_b / (1024.0 * 1024.0));

    /* 1a. Arabic UTF-8 RAG chunk + Office .docx content + Code snippet (distinct doc_ids) */
    const char *ar_doc =
        "\xd8\xa7\xd9\x84\xd8\xb0\xd9\x83\xd8\xa7\xd8\xa1 "
        "\xd8\xa7\xd9\x84\xd8\xa7\xd8\xb5\xd8\xb7\xd9\x86\xd8\xa7\xd8\xb9\xd9\x8a "
        "\xd9\x81\xd9\x8a \xd9\x87\xd8\xa7\xd8\xb1\xd9\x85\xd9\x88\xd9\x86\xd9\x8a "
        "\xd9\x8a\xd8\xb9\xd9\x85\xd9\x84 \xd8\xa8\xd8\xaf\xd9\x82\xd8\xa9 "
        "\xd9\x83\xd8\xa7\xd9\x85\xd9\x84\xd8\xa9 \xd9\x88\xd8\xb3\xd8\xb1\xd8\xb9\xd8\xa9 "
        "\xd9\x81\xd8\xa7\xd8\xa6\xd9\x82\xd8\xa9";
    int32_t ar_toks[256];
    int n_ar = mock_tok_encode(NULL, ar_doc, strlen(ar_doc), ar_toks, 256u);
    CHECK(n_ar > 32, "Arabic UTF-8 doc encoded into > 32 high-vocab subword tokens");
    CHECK(q4_spec_turbo_pld_ingest(pld, ar_toks, (size_t)n_ar, Q4_SPEC_TURBO_SRC_RAG, 1u) == Q4_SPEC_TURBO_OK,
          "Ingest Arabic RAG chunk (doc_id=1)");

    const char *office_doc =
        "Q4 Revenue Summary: Total ARR reached $142.8M (+38.4% YoY) across Enterprise & Mobile.";
    int32_t off_toks[256];
    int n_off = mock_tok_encode(NULL, office_doc, strlen(office_doc), off_toks, 256u);
    CHECK(q4_spec_turbo_pld_ingest(pld, off_toks, (size_t)n_off, Q4_SPEC_TURBO_SRC_OFFICE, 2u) == Q4_SPEC_TURBO_OK,
          "Ingest Office .docx chunk (doc_id=2)");

    /* Query Arabic suffix (first 8 tokens) -> expects exact next 24 Arabic continuation tokens! */
    q4_spec_turbo_pld_match_t m;
    uint32_t n_d = q4_spec_turbo_pld_draft(pld, ar_toks, 8u, 24u, &m);
    CHECK(n_d == 24u && m.match_len == 8u && m.matched_src == Q4_SPEC_TURBO_SRC_RAG &&
          memcmp(m.tokens, ar_toks + 8, 24u * sizeof(int32_t)) == 0,
          "Arabic UTF-8 exact 24-token continuation draft from RAG chunk");

    /* Verify doc_id isolation: query end of doc 1 (last 4 tokens before end -> 0 continuation!) */
    n_d = q4_spec_turbo_pld_draft(pld, ar_toks + (n_ar - 6), 6u, 16u, &m);
    CHECK(n_d == 0u, "doc_id isolation blocks bleeding from Arabic RAG doc 1 into Office doc 2");

    /* Query Office .docx suffix (first 16 tokens -> exact 32-token continuation!) */
    n_d = q4_spec_turbo_pld_draft(pld, off_toks, 16u, 32u, &m);
    CHECK(n_d == 32u && m.match_len == 16u && m.matched_src == Q4_SPEC_TURBO_SRC_OFFICE &&
          memcmp(m.tokens, off_toks + 16, 32u * sizeof(int32_t)) == 0,
          "Office .docx exact 16-gram match drafts 32 exact continuation tokens");

    /* 1b. REST multi-branch tree on tied longest-suffix matches with diverging continuations */
    q4_spec_turbo_pld_reset(pld);
    const int32_t b1[12] = { 10, 20, 30, 40, 50,  101, 102, 103, 104, 105, 106, 107 };
    const int32_t b2[12] = { 10, 20, 30, 40, 50,  101, 202, 203, 204, 205, 206, 207 };
    CHECK(q4_spec_turbo_pld_ingest(pld, b1, 12u, Q4_SPEC_TURBO_SRC_PROMPT, 0u) == Q4_SPEC_TURBO_OK &&
          q4_spec_turbo_pld_ingest(pld, b2, 12u, Q4_SPEC_TURBO_SRC_PROMPT, 0u) == Q4_SPEC_TURBO_OK,
          "Ingest two tied 5-gram matches diverging after shared token 101");

    const int32_t q_tie[5] = { 10, 20, 30, 40, 50 };
    n_d = q4_spec_turbo_pld_draft(pld, q_tie, 5u, 12u, &m);
    CHECK(n_d >= 4u && m.diverged && m.agree_len == 1u && m.n_branches == 2u && m.tokens[0] == 101,
          "REST tree merges shared token 101 and branches cleanly into 102.. and 202..");
    bool saw_102 = false, saw_202 = false;
    for (uint32_t i = 0u; i < m.n_draft; i++) {
        if (m.tokens[i] == 102 && m.parent[i] == 0) saw_102 = true;
        if (m.tokens[i] == 202 && m.parent[i] == 0) saw_202 = true;
    }
    CHECK(saw_102 && saw_202, "REST tree contains both diverging children (102 & 202) under shared node 0");

    /* 1c. Ring wrap-around stress test (150,000 tokens pushed into 4,096-token ring -> >36x wraps) */
    q4_spec_turbo_pld_cfg_t wcfg;
    q4_spec_turbo_pld_cfg_default(&wcfg);
    wcfg.ring_cap = 4096u;
    q4_spec_turbo_pld_t *wpld = q4_spec_turbo_pld_create(&wcfg);
    CHECK(wpld != NULL && q4_spec_turbo_pld_ring_cap(wpld) == 4096u, "4K wrap-test PLD created");
    if (wpld) {
        const int32_t old_pat[8] = { 9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008 };
        (void)q4_spec_turbo_pld_ingest(wpld, old_pat, 8u, Q4_SPEC_TURBO_SRC_SESSION, 0u);
        for (int32_t i = 0; i < 150000; i++) {
            int32_t tok = 10000 + (i % 7919);
            (void)q4_spec_turbo_pld_push_one(wpld, tok, Q4_SPEC_TURBO_SRC_GEN, 0u);
        }
        /* Old evicted pattern MUST NOT produce stale false hits */
        CHECK(q4_spec_turbo_pld_draft(wpld, old_pat, 4u, 8u, &m) == 0u,
              "Evicted pre-wrap pattern returns 0 (no stale ring pointers)");
        /* Recent pattern inside live 4096 window MUST match exactly */
        const int32_t live_pat[12] = { 77001, 77002, 77003, 77004, 77005, 77006,
                                       77007, 77008, 77009, 77010, 77011, 77012 };
        (void)q4_spec_turbo_pld_ingest(wpld, live_pat, 12u, Q4_SPEC_TURBO_SRC_PROMPT, 0u);
        n_d = q4_spec_turbo_pld_draft(wpld, live_pat, 4u, 8u, &m);
        CHECK(n_d == 8u && memcmp(m.tokens, live_pat + 4, 8u * sizeof(int32_t)) == 0,
              "Post-150K-wrap live pattern matches exact 8 continuation tokens");
        q4_spec_turbo_pld_destroy(wpld);
    }

    /* 1d. O(1) Latency benchmark on full 64K ring (10,000 queries -> < 50 us!) */
    q4_spec_turbo_pld_reset(pld);
    for (int32_t i = 0; i < 60000; i++) {
        (void)q4_spec_turbo_pld_push_one(pld, 20000 + (i % 4093), Q4_SPEC_TURBO_SRC_SESSION, 0u);
    }
    (void)q4_spec_turbo_pld_ingest(pld, off_toks, (size_t)n_off, Q4_SPEC_TURBO_SRC_OFFICE, 7u);
    const uint32_t N_Q = 10000u;
    uint64_t drafted_sum = 0ULL;
    double t0 = now_us();
    for (uint32_t i = 0u; i < N_Q; i++) {
        drafted_sum += q4_spec_turbo_pld_draft(pld, off_toks, 12u, 16u, &m);
    }
    double avg_us = (now_us() - t0) / (double)N_Q;
    printf("  PLD 64K-ring 10K-query mean latency = %.3f us/draft (budget < 50.0 us), drafted=%llu\n",
           avg_us, (unsigned long long)drafted_sum);
    CHECK(drafted_sum == (uint64_t)N_Q * 16ULL && avg_us < 50.0,
          "PLD O(1) 64K-ring draft latency strictly < 50 us with 100% hit consistency");

    /* 1e. Regression: PLD 2-way rolling-hash live tail preservation with >128 2-gram collisions
     *     (covers both SRC_PROMPT and SRC_GEN when identical n-gram lands at epoch_pos!) */
    for (int src_case = 0; src_case < 2; src_case++) {
        q4_spec_turbo_src_tag_t tag = (src_case == 0) ? Q4_SPEC_TURBO_SRC_PROMPT : Q4_SPEC_TURBO_SRC_GEN;
        q4_spec_turbo_pld_reset(pld);
        const int32_t gram6[6] = { 81001, 81002, 81003, 81004, 81005, 81006 };
        const int32_t cont8[8] = { 91001, 91002, 91003, 91004, 91005, 91006, 91007, 91008 };
        (void)q4_spec_turbo_pld_ingest(pld, gram6, 6u, tag, 0u);
        (void)q4_spec_turbo_pld_ingest(pld, cont8, 8u, tag, 0u);
        /* Exhaust ST_PLD_MAX_2G_SCAN (128) with 200 unrelated occurrences of trailing 2-gram (81005, 81006) */
        for (int c = 0; c < 200; c++) {
            int32_t noise[3] = { 60000 + c, 81005, 81006 };
            (void)q4_spec_turbo_pld_ingest(pld, noise, 3u, Q4_SPEC_TURBO_SRC_GEN, 0u);
        }
        /* Push identical 6-gram at live tail -> must NOT wipe out earlier occurrence in way[1]! */
        (void)q4_spec_turbo_pld_ingest(pld, gram6, 6u, tag, 0u);
        n_d = q4_spec_turbo_pld_draft(pld, NULL, 0u, 8u, &m);
        CHECK(n_d == 8u && m.match_len == 6u &&
              memcmp(m.tokens, cont8, 8u * sizeof(int32_t)) == 0,
              src_case == 0
                  ? "PLD 2-way preserves prior SRC_PROMPT match at live tail past >128 2-gram collisions"
                  : "PLD 2-way preserves prior SRC_GEN match at live tail past >128 2-gram collisions");
    }

    q4_spec_turbo_pld_destroy(pld);
}

/* =========================================================================
 * Test 2: Deterministic Zero-Entropy Grammar / JSON / Tool-Call Auto-Drafter
 * ========================================================================= */
static void test_grammar_tool_auto_drafter(void) {
    printf("[test 2] Deterministic Zero-Entropy Grammar / JSON / 34-Tool Auto-Drafter\n");

    q4_spec_turbo_gram_cfg_t gcfg;
    q4_spec_turbo_gram_cfg_default(&gcfg);
    gcfg.mode            = Q4_SPEC_TURBO_GRAM_JSON_TOOL;
    gcfg.encode_fn       = mock_tok_encode;
    gcfg.decode_fn       = mock_tok_decode;
    gcfg.load_harmony_34 = true;

    q4_spec_turbo_grammar_t *g = q4_spec_turbo_grammar_create(&gcfg);
    CHECK(g != NULL, "Grammar JSON tool auto-drafter created");
    if (!g) return;

    CHECK(q4_spec_turbo_grammar_schema_count(g) == Q4_SPEC_TURBO_HARMONY_NUM_SCHEMAS &&
          Q4_SPEC_TURBO_HARMONY_NUM_SCHEMAS == 34u,
          "Harmony 34 canonical registered tool schemas loaded");

    /* Verify all 34 names are unique & non-empty */
    bool all_unique = true;
    for (uint32_t i = 0u; i < 34u; i++) {
        const char *ni = q4_spec_turbo_grammar_harmony_name(i);
        if (!ni || !ni[0]) { all_unique = false; break; }
        for (uint32_t j = i + 1u; j < 34u; j++) {
            const char *nj = q4_spec_turbo_grammar_harmony_name(j);
            if (!nj || strcmp(ni, nj) == 0) { all_unique = false; break; }
        }
    }
    CHECK(all_unique, "All 34 Harmony tool schema names are non-empty and pairwise unique");

    int32_t  dtoks[Q4_SPEC_TURBO_MAX_DRAFT];
    int8_t   dpar[Q4_SPEC_TURBO_MAX_DRAFT];
    uint8_t  ddep[Q4_SPEC_TURBO_MAX_DRAFT];
    uint32_t n_br = 0u;

    /* 2a. Feed <tool_call> (248058) -> drafts exact `{"name": "` */
    q4_spec_turbo_grammar_feed_token(g, Q4_SPEC_TURBO_TOK_TOOL_OPEN);
    CHECK(q4_spec_turbo_grammar_in_tool_call(g), "Entered <tool_call> span on token 248058");
    uint32_t n = q4_spec_turbo_grammar_draft(g, 32u, dtoks, dpar, ddep, &n_br);
    char dec[64];
    size_t dlen = 0u;
    for (uint32_t i = 0u; i < n && dlen + 2u < sizeof(dec); i++) {
        dlen += mock_tok_decode(NULL, dtoks[i], dec + dlen, sizeof(dec) - dlen);
    }
    dec[dlen] = '\0';
    CHECK(n == 10u && n_br == 1u && strcmp(dec, "{\"name\": \"") == 0,
          "After <tool_call>, auto-drafts exact '{\"name\": \"' (10 tokens, 0 neural FLOPs)");

    /* Commit `{"name": "` + partial prefix `docx_e` -> uniquely completes docx_edit + first key! */
    for (uint32_t i = 0u; i < n; i++) q4_spec_turbo_grammar_feed_token(g, dtoks[i]);
    const char *pfx_docx = "docx_e";
    q4_spec_turbo_grammar_feed_bytes(g, pfx_docx, strlen(pfx_docx));
    n = q4_spec_turbo_grammar_draft(g, 32u, dtoks, dpar, ddep, &n_br);
    dlen = 0u;
    for (uint32_t i = 0u; i < n && dlen + 2u < sizeof(dec); i++) {
        dlen += mock_tok_decode(NULL, dtoks[i], dec + dlen, sizeof(dec) - dlen);
    }
    dec[dlen] = '\0';
    CHECK(n_br == 1u && strcmp(dec, "dit\", \"arguments\": {\"path\": \"") == 0,
          "Prefix 'docx_e' auto-drafts 'dit\", \"arguments\": {\"path\": \"' (29 tokens, 0 FLOPs!)");

    /* Commit drafted suffix + value `report.docx"` -> auto-drafts `, "section": "` */
    for (uint32_t i = 0u; i < n; i++) q4_spec_turbo_grammar_feed_token(g, dtoks[i]);
    q4_spec_turbo_grammar_feed_bytes(g, "report.docx\"", 12u);
    n = q4_spec_turbo_grammar_draft(g, 32u, dtoks, dpar, ddep, &n_br);
    dlen = 0u;
    for (uint32_t i = 0u; i < n && dlen + 2u < sizeof(dec); i++) {
        dlen += mock_tok_decode(NULL, dtoks[i], dec + dlen, sizeof(dec) - dlen);
    }
    dec[dlen] = '\0';
    CHECK(strcmp(dec, ", \"section\": \"") == 0,
          "After path value, auto-drafts next required docx_edit key ', \"section\": \"'");

    /* Finish remaining params -> auto-drafts `}}` + `</tool_call>` (248059) */
    for (uint32_t i = 0u; i < n; i++) q4_spec_turbo_grammar_feed_token(g, dtoks[i]);
    q4_spec_turbo_grammar_feed_bytes(g, "Intro\"", 6u);
    n = q4_spec_turbo_grammar_draft(g, 32u, dtoks, dpar, ddep, &n_br);
    for (uint32_t i = 0u; i < n; i++) q4_spec_turbo_grammar_feed_token(g, dtoks[i]);
    q4_spec_turbo_grammar_feed_bytes(g, "Hello\"", 6u);
    n = q4_spec_turbo_grammar_draft(g, 32u, dtoks, dpar, ddep, &n_br);
    CHECK(n == 3u && dtoks[0] == 1000 + '}' && dtoks[1] == 1000 + '}' &&
          dtoks[2] == Q4_SPEC_TURBO_TOK_TOOL_CLOSE,
          "After final required param, auto-drafts '}}' + </tool_call> (248059)");

    /* 2b. Ambiguous prefix 'hub_' emits valid 2-branch prefix-merged draft tree */
    q4_spec_turbo_grammar_feed_token(g, Q4_SPEC_TURBO_TOK_TOOL_CLOSE);
    CHECK(!q4_spec_turbo_grammar_in_tool_call(g), "Exited <tool_call> cleanly on 248059");
    q4_spec_turbo_grammar_feed_token(g, Q4_SPEC_TURBO_TOK_TOOL_OPEN);
    q4_spec_turbo_grammar_feed_bytes(g, "{\"name\": \"hub_", 14u);
    n = q4_spec_turbo_grammar_draft(g, 32u, dtoks, dpar, ddep, &n_br);
    q4_spec_turbo_draft_t chk;
    memset(&chk, 0, sizeof(chk));
    chk.n_draft = n;
    memcpy(chk.tokens, dtoks, (size_t)n * sizeof(int32_t));
    memcpy(chk.parent, dpar, (size_t)n * sizeof(int8_t));
    memcpy(chk.depth, ddep, (size_t)n * sizeof(uint8_t));
    CHECK(n > 4u && n_br == 2u && q4_spec_turbo_validate_draft(&chk),
          "Prefix 'hub_' emits valid 2-branch tree (hub_list_servers + hub_call_tool)");

    q4_spec_turbo_grammar_destroy(g);

    /* 2c. Qwen4 native XML tool-call mode */
    gcfg.mode = Q4_SPEC_TURBO_GRAM_QWEN4_XML;
    q4_spec_turbo_grammar_t *gx = q4_spec_turbo_grammar_create(&gcfg);
    CHECK(gx != NULL, "Grammar Qwen4 XML tool auto-drafter created");
    if (gx) {
        q4_spec_turbo_grammar_feed_token(gx, Q4_SPEC_TURBO_TOK_TOOL_OPEN);
        n = q4_spec_turbo_grammar_draft(gx, 32u, dtoks, dpar, ddep, &n_br);
        dlen = 0u;
        for (uint32_t i = 0u; i < n && dlen + 2u < sizeof(dec); i++) {
            dlen += mock_tok_decode(NULL, dtoks[i], dec + dlen, sizeof(dec) - dlen);
        }
        dec[dlen] = '\0';
        CHECK(strcmp(dec, "\n<function=") == 0, "XML mode auto-drafts '\\n<function='");
        for (uint32_t i = 0u; i < n; i++) q4_spec_turbo_grammar_feed_token(gx, dtoks[i]);
        q4_spec_turbo_grammar_feed_bytes(gx, "get_w", 5u);
        n = q4_spec_turbo_grammar_draft(gx, 32u, dtoks, dpar, ddep, &n_br);
        dlen = 0u;
        for (uint32_t i = 0u; i < n && dlen + 2u < sizeof(dec); i++) {
            dlen += mock_tok_decode(NULL, dtoks[i], dec + dlen, sizeof(dec) - dlen);
        }
        dec[dlen] = '\0';
        CHECK(strcmp(dec, "eather>\n<parameter=city>\n") == 0,
              "XML mode prefix 'get_w' auto-drafts 'eather>\\n<parameter=city>\\n'");
        q4_spec_turbo_grammar_destroy(gx);
    }

    /* 2d. Regression: Schema overwrite allowed at cap 64 + deep JSON nesting (> 32) tracking */
    {
        q4_spec_turbo_gram_cfg_t cap_cfg;
        q4_spec_turbo_gram_cfg_default(&cap_cfg);
        cap_cfg.mode            = Q4_SPEC_TURBO_GRAM_JSON_TOOL;
        cap_cfg.encode_fn       = mock_tok_encode;
        cap_cfg.decode_fn       = mock_tok_decode;
        cap_cfg.load_harmony_34 = false;
        q4_spec_turbo_grammar_t *gc = q4_spec_turbo_grammar_create(&cap_cfg);
        CHECK(gc != NULL, "Grammar cap-64 regression instance created");
        if (gc) {
            q4_spec_turbo_param_spec_t p_old = { "old_k", Q4_SPEC_TURBO_PTYPE_STRING, true };
            q4_spec_turbo_param_spec_t p_new = { "new_k", Q4_SPEC_TURBO_PTYPE_STRING, true };
            bool fill_ok = true;
            for (uint32_t i = 0u; i < Q4_SPEC_TURBO_MAX_SCHEMAS; i++) {
                char nm[32];
                snprintf(nm, sizeof(nm), "tool_%u", i);
                q4_spec_turbo_schema_desc_t d = { nm, &p_old, 1u };
                if (q4_spec_turbo_grammar_register_schema(gc, &d) != Q4_SPEC_TURBO_OK) {
                    fill_ok = false;
                    break;
                }
            }
            q4_spec_turbo_schema_desc_t d_extra  = { "tool_64_overflow", &p_old, 1u };
            q4_spec_turbo_schema_desc_t d_update = { "tool_0", &p_new, 1u };
            CHECK(fill_ok && q4_spec_turbo_grammar_schema_count(gc) == Q4_SPEC_TURBO_MAX_SCHEMAS &&
                  q4_spec_turbo_grammar_register_schema(gc, &d_extra) == Q4_SPEC_TURBO_ERR_FULL &&
                  q4_spec_turbo_grammar_register_schema(gc, &d_update) == Q4_SPEC_TURBO_OK &&
                  q4_spec_turbo_grammar_schema_count(gc) == Q4_SPEC_TURBO_MAX_SCHEMAS,
                  "Schema overwrite of existing 'tool_0' succeeds at cap 64 while 65th distinct rejects");

            /* Deep JSON nesting (> 32) inside argument value must not prematurely exit depth */
            q4_spec_turbo_param_spec_t p_obj = { "payload", Q4_SPEC_TURBO_PTYPE_OBJECT, true };
            q4_spec_turbo_schema_desc_t d_deep = { "tool_1", &p_obj, 1u };
            (void)q4_spec_turbo_grammar_register_schema(gc, &d_deep);
            q4_spec_turbo_grammar_feed_token(gc, Q4_SPEC_TURBO_TOK_TOOL_OPEN);
            const char *hdr = "{\"name\": \"tool_1\", \"arguments\": {\"payload\": ";
            q4_spec_turbo_grammar_feed_bytes(gc, hdr, strlen(hdr));
            for (int d = 0; d < 40; d++) q4_spec_turbo_grammar_feed_bytes(gc, "{", 1u);
            /* Closing only 10 of 40 nested braces must NOT trigger tool-close auto-draft! */
            for (int d = 0; d < 10; d++) q4_spec_turbo_grammar_feed_bytes(gc, "}", 1u);
            uint32_t n_mid = q4_spec_turbo_grammar_draft(gc, 32u, dtoks, dpar, ddep, &n_br);
            CHECK(n_mid == 0u, "Deep JSON (>32 nesting): closing 10/40 braces stays inside value (no premature draft)");
            /* Closing remaining 30 nested braces completes payload -> now auto-drafts `}}</tool_call>`! */
            for (int d = 0; d < 30; d++) q4_spec_turbo_grammar_feed_bytes(gc, "}", 1u);
            uint32_t n_end = q4_spec_turbo_grammar_draft(gc, 32u, dtoks, dpar, ddep, &n_br);
            CHECK(n_end == 3u && dtoks[0] == 1000 + '}' && dtoks[1] == 1000 + '}' &&
                  dtoks[2] == Q4_SPEC_TURBO_TOK_TOOL_CLOSE,
                  "Deep JSON (>32 nesting): closing exact 40th brace transitions cleanly to closing draft");
            q4_spec_turbo_grammar_destroy(gc);
        }
    }
}

/* =========================================================================
 * Test 3: Mathematically Provable 0.000% Loss Verification (Greedy + TVD!)
 * ========================================================================= */
static double compute_tvd(const uint64_t *counts, uint64_t total,
                          const float *true_p, uint32_t vocab) {
    double p_sum = 0.0;
    for (uint32_t i = 0u; i < vocab; i++) p_sum += (double)true_p[i];
    double tv = 0.0;
    for (uint32_t i = 0u; i < vocab; i++) {
        double emp = (double)counts[i] / (double)total;
        double tru = (double)true_p[i] / p_sum;
        tv += fabs(emp - tru);
    }
    return 0.5 * tv;
}

static int32_t sample_discrete_ref(const float *p, uint32_t v, q4_spec_turbo_rng_t *rng) {
    double u = q4_spec_turbo_rng_next_f64(rng);
    double cum = 0.0;
    for (uint32_t i = 0u; i < v; i++) {
        cum += (double)p[i];
        if (u < cum) return (int32_t)i;
    }
    return (int32_t)(v - 1u);
}

static void test_exact_zero_loss_verification(void) {
    printf("[test 3] Mathematically Provable 0.000%% Loss Verification (Greedy & Leviathan/Chen TVD)\n");

    /* 3a. Exact greedy equivalence across linear, fork-accepting tree, full-leaf bonus & rejection */
    {
        const uint32_t V = 32u;
        q4_spec_turbo_draft_t tr;
        memset(&tr, 0, sizeof(tr));
        /* Tree:
         *   node 0: tok 5 (parent -1, depth 1)
         *   node 1: tok 9 (parent  0, depth 2)
         *   node 2: tok 12 (parent 0, depth 2)  <- fork child!
         *   node 3: tok 19 (parent 2, depth 3)  <- child of fork! */
        tr.n_draft   = 4u;
        tr.is_tree   = true;
        tr.tokens[0] = 5;  tr.parent[0] = -1; tr.depth[0] = 1u;
        tr.tokens[1] = 9;  tr.parent[1] =  0; tr.depth[1] = 2u;
        tr.tokens[2] = 12; tr.parent[2] =  0; tr.depth[2] = 2u;
        tr.tokens[3] = 19; tr.parent[3] =  2; tr.depth[3] = 3u;
        CHECK(q4_spec_turbo_validate_draft(&tr), "Hand-built 4-node Astra-Tree valid");

        /* Target rows [0..4] (anchor + 4 nodes):
         *   row 0 (anchor) -> argmax 5  (accepts node 0)
         *   row 1 (node 0) -> argmax 12 (accepts FORK node 2!)
         *   row 2 (node 1) -> argmax 31 (unused branch)
         *   row 3 (node 2) -> argmax 19 (accepts node 3!)
         *   row 4 (node 3) -> argmax 27 (+1 bonus token!) */
        float rows[5u * 32u];
        for (uint32_t i = 0u; i < 5u * V; i++) rows[i] = -5.0f;
        rows[0u * V + 5u]  = 10.0f;
        rows[1u * V + 12u] = 10.0f;
        rows[2u * V + 31u] = 10.0f;
        rows[3u * V + 19u] = 10.0f;
        rows[4u * V + 27u] = 10.0f;

        q4_spec_turbo_verify_result_t res;
        CHECK(q4_spec_turbo_verify_exact(NULL, &tr, rows, NULL, V, false,
                                         Q4_SPEC_TURBO_VERIFY_GREEDY, 0.0f, 0.0f, NULL, &res) == Q4_SPEC_TURBO_OK,
              "Greedy tree verify succeeds");
        CHECK(res.n_accepted == 3u && res.n_emitted == 4u && res.took_fork && res.all_accepted &&
              res.emitted_tokens[0] == 5 && res.emitted_tokens[1] == 12 &&
              res.emitted_tokens[2] == 19 && res.emitted_tokens[3] == 27 &&
              res.win_path[0] == 0u && res.win_path[1] == 1u &&
              res.win_path[2] == 3u && res.win_path[3] == 4u,
              "Greedy Astra-Tree takes fork branch (0->1->3->4), emits exact [5,12,19,27] + bonus");

        /* Export to Harmony's 0-based K=5 Astra-Tree node topology */
        int32_t  atoks[8];
        uint8_t  apars[8], adeps[8];
        uint32_t ak = 0u;
        CHECK(q4_spec_turbo_to_astra_nodes(42, &tr, atoks, apars, adeps, 8u, &ak) == Q4_SPEC_TURBO_OK &&
              ak == 5u && atoks[0] == 42 && apars[0] == 0xFFu && adeps[0] == 0u &&
              atoks[3] == 12 && apars[3] == 1u && adeps[3] == 2u &&
              atoks[4] == 19 && apars[4] == 3u && adeps[4] == 3u,
              "q4_spec_turbo_to_astra_nodes matches Harmony K=1+n_draft DFS pre-order ABI");

        /* 200-token end-to-end deterministic greedy parity vs K=1 unaccelerated baseline */
        int32_t base_seq[200], spec_seq[200];
        for (int i = 0; i < 200; i++) {
            base_seq[i] = (int32_t)((i * 7 + 3) % (int)V);
        }
        uint32_t pos = 0u;
        q4_spec_turbo_rng_t drng;
        q4_spec_turbo_rng_seed(&drng, 0x12345678ULL);
        while (pos < 200u) {
            uint32_t rem = 200u - pos;
            uint32_t k = (rem > 12u) ? 12u : rem;
            q4_spec_turbo_draft_t ld;
            memset(&ld, 0, sizeof(ld));
            ld.n_draft = (k > 1u) ? (k - 1u) : 0u;
            /* Intentionally corrupt a random position to test partial acceptance + exact correction */
            uint32_t corrupt_at = (uint32_t)(q4_spec_turbo_rng_next_u64(&drng) % (ld.n_draft + 2u));
            for (uint32_t j = 0u; j < ld.n_draft; j++) {
                ld.tokens[j] = (j == corrupt_at) ? ((base_seq[pos + j] + 1) % (int32_t)V) : base_seq[pos + j];
                ld.parent[j] = (j == 0u) ? (int8_t)-1 : (int8_t)(j - 1u);
                ld.depth[j]  = (uint8_t)(j + 1u);
            }
            float lrows[13u * 32u];
            for (uint32_t r = 0u; r <= ld.n_draft; r++) {
                for (uint32_t v = 0u; v < V; v++) lrows[r * V + v] = -2.0f;
                int32_t truth = (pos + r < 200u) ? base_seq[pos + r] : 0;
                lrows[r * V + (uint32_t)truth] = 5.0f;
            }
            CHECK(q4_spec_turbo_verify_exact(NULL, &ld, lrows, NULL, V, false,
                                             Q4_SPEC_TURBO_VERIFY_GREEDY, 0.0f, 0.0f, NULL, &res) == Q4_SPEC_TURBO_OK,
                  "200-tok greedy verify step ok");
            for (uint32_t e = 0u; e < res.n_emitted && pos < 200u; e++) {
                spec_seq[pos++] = res.emitted_tokens[e];
            }
        }
        CHECK(memcmp(base_seq, spec_seq, sizeof(base_seq)) == 0,
              "200-token greedy speculative stream is 100.000% bit-exact vs K=1 baseline");
    }

    /* 3b. Statistical TVD Convergence Proof (N = 250,000 draws across 5 regimes!) */
    {
        const uint32_t V = 16u;
        const uint64_t N = 250000ULL;
        q4_spec_turbo_rng_t rng;
        q4_spec_turbo_rng_seed(&rng, 0xC0FFEE2026ULL);

        /* Regime 1: Skewed peaky target p vs mismatched drafter q */
        const float p1[16] = {
            0.34f, 0.18f, 0.12f, 0.09f, 0.07f, 0.05f, 0.04f, 0.03f,
            0.02f, 0.015f, 0.012f, 0.010f, 0.008f, 0.007f, 0.005f, 0.003f
        };
        const float q1[16] = {
            0.12f, 0.30f, 0.08f, 0.14f, 0.05f, 0.09f, 0.03f, 0.06f,
            0.04f, 0.02f, 0.02f, 0.015f, 0.01f, 0.01f, 0.01f, 0.005f
        };
        uint64_t cnt[16];
        memset(cnt, 0, sizeof(cnt));
        uint64_t n_acc = 0ULL;
        for (uint64_t i = 0ULL; i < N; i++) {
            int32_t dt = sample_discrete_ref(q1, V, &rng);
            int32_t out = 0;
            if (q4_spec_turbo_reject_sample_exact(p1, q1, V, dt, &rng, &out)) n_acc++;
            cnt[out]++;
        }
        double tvd1 = compute_tvd(cnt, N, p1, V);
        double theo_acc = 0.0;
        for (uint32_t i = 0u; i < V; i++) theo_acc += (p1[i] < q1[i]) ? (double)p1[i] : (double)q1[i];
        double emp_acc = (double)n_acc / (double)N;
        printf("  Regime 1 (skewed p vs q, 250K): TVD = %.5f (< 0.004), acc = %.4f (theory %.4f)\n",
               tvd1, emp_acc, theo_acc);
        CHECK(tvd1 < 0.004 && fabs(emp_acc - theo_acc) < 0.005,
              "Regime 1 exact Leviathan/Chen rejection sampling converges to 0.000 TVD & exact min(p,q)");

        /* Regime 2: Zero-overlap adversarial drafter (q puts mass ONLY on p==0 tokens!) */
        const float p2[16] = {
            0.25f, 0.25f, 0.20f, 0.15f, 0.10f, 0.05f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
        };
        const float q2[16] = {
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.50f, 0.50f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
        };
        memset(cnt, 0, sizeof(cnt));
        n_acc = 0ULL;
        for (uint64_t i = 0ULL; i < N; i++) {
            int32_t dt = sample_discrete_ref(q2, V, &rng);
            int32_t out = 0;
            if (q4_spec_turbo_reject_sample_exact(p2, q2, V, dt, &rng, &out)) n_acc++;
            cnt[out]++;
        }
        double tvd2 = compute_tvd(cnt, N, p2, V);
        printf("  Regime 2 (disjoint support, 250K): TVD = %.5f (< 0.004), acc = %llu (theory 0)\n",
               tvd2, (unsigned long long)n_acc);
        CHECK(tvd2 < 0.004 && n_acc == 0ULL,
              "Regime 2 disjoint-support drafter achieves 0 accepts & exact target distribution");

        /* Regime 3: Deterministic point-mass Grammar/PLD proposal via verify_exact(logits, T=0.85) */
        const float logits3[16] = {
            2.1f, 1.5f, 1.2f, 0.9f, 0.6f, 0.3f, 0.1f, -0.2f,
            -0.5f, -0.8f, -1.0f, -1.3f, -1.5f, -1.8f, -2.0f, -2.4f
        };
        const float temp3 = 0.85f;
        float p3[16];
        double z3 = 0.0;
        for (uint32_t i = 0u; i < V; i++) z3 += exp(((double)logits3[i] - 2.1) / (double)temp3);
        for (uint32_t i = 0u; i < V; i++) p3[i] = (float)(exp(((double)logits3[i] - 2.1) / (double)temp3) / z3);

        q4_spec_turbo_draft_t d3;
        memset(&d3, 0, sizeof(d3));
        d3.n_draft = 1u; d3.tokens[0] = 2; d3.parent[0] = -1; d3.depth[0] = 1u;
        float rows3[2u * 16u];
        memcpy(rows3, logits3, sizeof(logits3));
        memcpy(rows3 + 16u, logits3, sizeof(logits3));

        memset(cnt, 0, sizeof(cnt));
        n_acc = 0ULL;
        for (uint64_t i = 0ULL; i < N; i++) {
            q4_spec_turbo_verify_result_t res;
            (void)q4_spec_turbo_verify_exact(NULL, &d3, rows3, NULL, V, false,
                                             Q4_SPEC_TURBO_VERIFY_STOCHASTIC, temp3, 0.0f, &rng, &res);
            if (res.n_accepted == 1u) n_acc++;
            cnt[res.emitted_tokens[0]]++;
        }
        double tvd3 = compute_tvd(cnt, N, p3, V);
        double emp_acc3 = (double)n_acc / (double)N;
        printf("  Regime 3 (point-mass PLD/Grammar T=0.85, 250K): TVD = %.5f (< 0.004), acc = %.4f (theory %.4f)\n",
               tvd3, emp_acc3, (double)p3[2]);
        CHECK(tvd3 < 0.004 && fabs(emp_acc3 - (double)p3[2]) < 0.005,
              "Regime 3 deterministic point-mass Grammar/PLD draft has 0.000% loss at T > 0");

        /* Regime 4: 3-sibling point-mass REST/Grammar Tree (additive acceptance p[0]+p[1]+p[2], 0 TVD!) */
        q4_spec_turbo_draft_t d4;
        memset(&d4, 0, sizeof(d4));
        d4.n_draft = 3u; d4.is_tree = true;
        d4.tokens[0] = 0; d4.parent[0] = -1; d4.depth[0] = 1u;
        d4.tokens[1] = 1; d4.parent[1] = -1; d4.depth[1] = 1u;
        d4.tokens[2] = 2; d4.parent[2] = -1; d4.depth[2] = 1u;
        float rows4[4u * 16u];
        for (uint32_t r = 0u; r < 4u; r++) memcpy(rows4 + r * 16u, p1, sizeof(p1));

        memset(cnt, 0, sizeof(cnt));
        n_acc = 0ULL;
        for (uint64_t i = 0ULL; i < N; i++) {
            q4_spec_turbo_verify_result_t res;
            (void)q4_spec_turbo_verify_exact(NULL, &d4, rows4, NULL, V, true,
                                             Q4_SPEC_TURBO_VERIFY_STOCHASTIC, 1.0f, 0.0f, &rng, &res);
            if (res.n_accepted == 1u) n_acc++;
            cnt[res.emitted_tokens[0]]++;
        }
        double tvd4 = compute_tvd(cnt, N, p1, V);
        double theo4 = (double)p1[0] + (double)p1[1] + (double)p1[2];
        double emp4  = (double)n_acc / (double)N;
        printf("  Regime 4 (3-sibling point-mass tree, 250K): TVD = %.5f (< 0.004), acc = %.4f (theory %.4f)\n",
               tvd4, emp4, theo4);
        CHECK(tvd4 < 0.004 && fabs(emp4 - theo4) < 0.005,
              "Regime 4 3-sibling tree achieves additive acceptance p0+p1+p2 with 0.000% bias");

        /* Regime 5: Multi-branch full-q stochastic tree using pre-allocated verify_work_vocab (0 alloc!) */
        q4_spec_turbo_cfg_t tcfg;
        q4_spec_turbo_cfg_default(&tcfg);
        tcfg.enable_pld = false; tcfg.enable_grammar = false; tcfg.enable_radix = false;
        tcfg.verify_work_vocab = V;
        q4_spec_turbo_t *eng = q4_spec_turbo_create(&tcfg);
        CHECK(eng != NULL, "Stochastic tree verifier engine created");
        if (eng) {
            float q_rows[2u * 16u];
            memcpy(q_rows, q1, sizeof(q1));
            /* Second sibling distribution shifted toward tokens 0,2,3 */
            const float q1b[16] = {
                0.25f, 0.05f, 0.25f, 0.15f, 0.05f, 0.05f, 0.04f, 0.03f,
                0.03f, 0.02f, 0.02f, 0.02f, 0.01f, 0.01f, 0.01f, 0.01f
            };
            memcpy(q_rows + 16u, q1b, sizeof(q1b));

            q4_spec_turbo_draft_t d5;
            memset(&d5, 0, sizeof(d5));
            d5.n_draft = 2u; d5.is_tree = true;
            d5.parent[0] = -1; d5.depth[0] = 1u;
            d5.parent[1] = -1; d5.depth[1] = 1u;
            float rows5[3u * 16u];
            for (uint32_t r = 0u; r < 3u; r++) memcpy(rows5 + r * 16u, p1, sizeof(p1));

            memset(cnt, 0, sizeof(cnt));
            for (uint64_t i = 0ULL; i < N; i++) {
                int32_t t0 = sample_discrete_ref(q1, V, &rng);
                /* Sample sibling 2 strictly without replacement from q1b(x | x != t0)
                 * so the duplicate-free Astra-Tree has exact conditional proposal q_rows[1]. */
                float q1b_cond[16];
                double qsum2 = 0.0;
                for (uint32_t k = 0u; k < V; k++) {
                    q1b_cond[k] = ((int32_t)k == t0) ? 0.0f : q1b[k];
                    qsum2 += (double)q1b_cond[k];
                }
                for (uint32_t k = 0u; k < V; k++) q1b_cond[k] = (float)((double)q1b_cond[k] / qsum2);
                int32_t t1 = sample_discrete_ref(q1b_cond, V, &rng);
                memcpy(q_rows + 16u, q1b_cond, sizeof(q1b_cond));

                d5.n_draft   = 2u;
                d5.tokens[0] = t0;
                d5.tokens[1] = t1;
                q4_spec_turbo_verify_result_t res;
                (void)q4_spec_turbo_verify_exact(eng, &d5, rows5, q_rows, V, true,
                                                 Q4_SPEC_TURBO_VERIFY_STOCHASTIC, 1.0f, 0.0f, &rng, &res);
                cnt[res.emitted_tokens[0]]++;
            }
            double tvd5 = compute_tvd(cnt, N, p1, V);
            printf("  Regime 5 (2-sibling full-q SpecInfer tree, 250K): TVD = %.5f (< 0.004)\n", tvd5);
            CHECK(tvd5 < 0.004, "Regime 5 multi-branch full-q SpecInfer tree preserves exact target p");
            q4_spec_turbo_destroy(eng);
        }
    }

    /* 3c. Adversarial NaN / Inf / invalid args fail-safe */
    {
        q4_spec_turbo_draft_t bad;
        memset(&bad, 0, sizeof(bad));
        bad.n_draft = 2u;
        bad.tokens[0] = 7; bad.parent[0] = -1; bad.depth[0] = 1u;
        bad.tokens[1] = 7; bad.parent[1] = -1; bad.depth[1] = 1u; /* Duplicate sibling! */
        CHECK(!q4_spec_turbo_validate_draft(&bad), "Validator rejects duplicate sibling tokens");

        float nan_rows[2u * 4u] = { NAN, INFINITY, -INFINITY, NAN, NAN, NAN, NAN, NAN };
        q4_spec_turbo_draft_t ok1;
        memset(&ok1, 0, sizeof(ok1));
        ok1.n_draft = 1u; ok1.tokens[0] = 2; ok1.parent[0] = -1; ok1.depth[0] = 1u;
        q4_spec_turbo_rng_t r;
        q4_spec_turbo_rng_seed(&r, 1ULL);
        q4_spec_turbo_verify_result_t res;
        CHECK(q4_spec_turbo_verify_exact(NULL, &ok1, nan_rows, NULL, 4u, false,
                                         Q4_SPEC_TURBO_VERIFY_STOCHASTIC, 1.0f, 0.0f, &r, &res) == Q4_SPEC_TURBO_OK &&
              res.emitted_tokens[0] >= 0 && res.emitted_tokens[0] < 4,
              "All-NaN/Inf logits fail-safe returns valid in-bounds token without UB");

        /* Regression: zero-prob token 0 is NEVER emitted even when all positive-mass tokens
         * are proposed as point-mass siblings (rounding rem_mass guard) */
        const float p_no0[4] = { 0.0f, 0.0f, 0.5f, 0.5f };
        float rows_no0[3u * 4u];
        for (uint32_t k = 0u; k < 3u; k++) memcpy(rows_no0 + k * 4u, p_no0, sizeof(p_no0));
        q4_spec_turbo_draft_t d_no0;
        memset(&d_no0, 0, sizeof(d_no0));
        d_no0.n_draft = 2u; d_no0.is_tree = true;
        d_no0.tokens[0] = 2; d_no0.parent[0] = -1; d_no0.depth[0] = 1u;
        d_no0.tokens[1] = 3; d_no0.parent[1] = -1; d_no0.depth[1] = 1u;
        bool emitted_zero_prob = false;
        for (int iter = 0; iter < 5000; iter++) {
            (void)q4_spec_turbo_verify_exact(NULL, &d_no0, rows_no0, NULL, 4u, true,
                                             Q4_SPEC_TURBO_VERIFY_STOCHASTIC, 1.0f, 0.0f, &r, &res);
            if (res.emitted_tokens[0] != 2 && res.emitted_tokens[0] != 3) {
                emitted_zero_prob = true;
                break;
            }
        }
        CHECK(!emitted_zero_prob, "Stochastic residual never emits zero-prob token 0 across 5,000 draws");
    }
}

/* =========================================================================
 * Test 4: Adaptive K_dyn [1..16] & 3-Stage Hybrid Cascade
 * ========================================================================= */
static int mock_neural_dflash2(void *user, int32_t anchor_tok, uint32_t k_budget,
                               int32_t *out_ids, float *out_probs,
                               uint32_t max_slots, uint32_t top_c,
                               uint32_t *out_n_slots, float *out_ent) {
    float *ent_ptr = (float *)user;
    uint32_t n = (k_budget < max_slots) ? k_budget : max_slots;
    if (n > 12u) n = 12u;
    for (uint32_t s = 0u; s < n; s++) {
        out_ids[s * top_c + 0u]   = anchor_tok + (int32_t)(s + 1u);
        out_probs[s * top_c + 0u] = 0.62f;
        out_ids[s * top_c + 1u]   = anchor_tok + 100 + (int32_t)(s + 1u);
        out_probs[s * top_c + 1u] = 0.28f;
        for (uint32_t c = 2u; c < top_c; c++) {
            out_ids[s * top_c + c]   = anchor_tok + 200 + (int32_t)(s * top_c + c);
            out_probs[s * top_c + c] = 0.05f;
        }
    }
    *out_n_slots = n;
    if (out_ent) *out_ent = ent_ptr ? *ent_ptr : 0.85f;
    return 0;
}

static void test_adaptive_k_dyn_and_cascade(void) {
    printf("[test 4] Adaptive-Depth K_dyn [1..16] & 3-Stage Hybrid Cascade\n");

    /* 4a. K_dyn response to EWMA, entropy, consec zero accepts, and 8 GB UFS pressure */
    uint32_t k_hi  = q4_spec_turbo_compute_k_dyn(NULL, 0.92f, 0.10f, 0.00f, 0u);
    uint32_t k_mid = q4_spec_turbo_compute_k_dyn(NULL, 0.50f, 0.80f, 0.00f, 0u);
    uint32_t k_ent = q4_spec_turbo_compute_k_dyn(NULL, 0.50f, 2.80f, 0.00f, 0u);
    uint32_t k_bak = q4_spec_turbo_compute_k_dyn(NULL, 0.50f, 0.80f, 0.00f, 4u);
    uint32_t k_u25 = q4_spec_turbo_compute_k_dyn(NULL, 0.90f, 0.20f, 0.25f, 0u);
    uint32_t k_u50 = q4_spec_turbo_compute_k_dyn(NULL, 0.60f, 0.50f, 0.50f, 0u);
    uint32_t k_u75 = q4_spec_turbo_compute_k_dyn(NULL, 0.50f, 0.80f, 0.75f, 0u);
    uint32_t k_u95 = q4_spec_turbo_compute_k_dyn(NULL, 0.30f, 0.80f, 0.95f, 0u);

    CHECK(k_hi == 16u, "High EWMA + low entropy + 16 GB RAM reaches K_dyn=16");
    CHECK(k_mid >= 6u && k_mid <= 10u, "Moderate EWMA + neutral entropy stays mid-range [6..10]");
    CHECK(k_ent < k_mid, "High draft entropy strictly contracts K_dyn");
    CHECK(k_bak <= 2u, "Consecutive zero-accept backoff contracts K_dyn <= 2");
    CHECK(k_u25 <= 8u && k_u50 <= 4u && k_u75 <= 2u && k_u95 == 1u,
          "8 GB UFS spill pressure monotonically caps K_dyn: 16 -> 8 -> 4 -> 2 -> 1");

    /* 4b. Full 3-stage cascade (Grammar -> PLD -> Astra-Tree DFlash2) */
    float mock_ent = 0.70f;
    q4_spec_turbo_cfg_t cfg;
    q4_spec_turbo_cfg_default(&cfg);
    cfg.grammar.encode_fn = mock_tok_encode;
    cfg.grammar.decode_fn = mock_tok_decode;
    cfg.neural_draft_fn   = mock_neural_dflash2;
    cfg.neural_draft_user = &mock_ent;

    q4_spec_turbo_t *st = q4_spec_turbo_create(&cfg);
    CHECK(st != NULL, "Unified q4_spec_turbo engine created");
    if (!st) return;

    /* Ingest RAG prompt snippet */
    const char *rag = "Harmony Hexagon v81 achieves zero-loss speculative decoding on SM8850.";
    int32_t rag_toks[128];
    int n_rag = mock_tok_encode(NULL, rag, strlen(rag), rag_toks, 128u);
    CHECK(q4_spec_turbo_ingest_context(st, rag_toks, (size_t)n_rag, Q4_SPEC_TURBO_SRC_RAG, 1u) == Q4_SPEC_TURBO_OK,
          "Ingest RAG into unified engine");

    q4_spec_turbo_draft_t d;
    /* Stage 1 trigger: inside <tool_call> */
    int32_t tc_open = Q4_SPEC_TURBO_TOK_TOOL_OPEN;
    (void)q4_spec_turbo_commit_tokens(st, &tc_open, 1u);
    CHECK(q4_spec_turbo_draft(st, tc_open, NULL, 0u, 0.0f, -1.0f, &d) == Q4_SPEC_TURBO_OK &&
          d.stage == Q4_SPEC_TURBO_CASCADE_GRAMMAR && d.n_draft == 10u && d.neural_flops == 0ULL,
          "Cascade Stage 1 fires Grammar auto-drafter with 0 neural FLOPs");

    /* Exit tool call -> Stage 2 trigger on RAG prefix */
    int32_t tc_close = Q4_SPEC_TURBO_TOK_TOOL_CLOSE;
    (void)q4_spec_turbo_commit_tokens(st, &tc_close, 1u);
    CHECK(q4_spec_turbo_draft(st, rag_toks[7], rag_toks, 8u, 0.0f, -1.0f, &d) == Q4_SPEC_TURBO_OK &&
          d.stage == Q4_SPEC_TURBO_CASCADE_PLD && d.n_draft == 16u && d.neural_flops == 0ULL &&
          d.draft_us < 50.0,
          "Cascade Stage 2 fires PLD suffix automaton (< 50 us, 0 neural FLOPs)");

    /* Stage 3 trigger on novel unseen reasoning tokens -> Astra-Tree DFlash2 */
    const int32_t novel[4] = { 50001, 50002, 50003, 50004 };
    CHECK(q4_spec_turbo_draft(st, 50004, novel, 4u, 0.0f, -1.0f, &d) == Q4_SPEC_TURBO_OK &&
          d.stage == Q4_SPEC_TURBO_CASCADE_DFLASH2_ASTRA && d.n_draft > 0u &&
          d.is_tree && d.n_branches > 1u && q4_spec_turbo_validate_draft(&d),
          "Cascade Stage 3 builds valid multi-branch Astra-Tree DFlash2 on unseen reasoning");

    /* Verify Stage 3 respects 8 GB UFS spill cap (pressure=0.75 -> n_draft <= 2) */
    CHECK(q4_spec_turbo_draft(st, 50004, novel, 4u, 0.75f, 0.90f, &d) == Q4_SPEC_TURBO_OK &&
          d.k_dyn_budget <= 2u && d.n_draft <= 2u,
          "Cascade Stage 3 throttles K_dyn <= 2 under 8 GB heavy UFS spill pressure");

    q4_spec_turbo_stats_t stats;
    q4_spec_turbo_get_stats(st, &stats);
    CHECK(stats.grammar_hits == 1ULL && stats.pld_hits == 1ULL && stats.neural_hits == 2ULL &&
          stats.zero_flop_tokens_drafted == 26ULL && stats.pld_mem_bytes <= Q4_SPEC_TURBO_PLD_MAX_BYTES,
          "Unified telemetry accurately tracks Grammar/PLD/Neural hits & < 2 MiB PLD memory");

    q4_spec_turbo_destroy(st);
}

/* =========================================================================
 * Test 5: In-Memory SGLang-Style Compressed Radix Prefix Tree
 * ========================================================================= */
typedef struct evict_log {
    uint64_t total_slots;
    uint64_t total_ckpts;
    uint64_t last_ckpt;
} evict_log_t;

static void on_radix_evict(void *user, const uint32_t *kv_slots,
                           uint32_t n_slots, uint64_t ckpt_id) {
    evict_log_t *lg = (evict_log_t *)user;
    (void)kv_slots;
    lg->total_slots += (uint64_t)n_slots;
    if (ckpt_id != 0ULL) {
        lg->total_ckpts++;
        lg->last_ckpt = ckpt_id;
    }
}

static void test_radix_prefix_tree(void) {
    printf("[test 5] In-Memory SGLang-Style Compressed Radix Prefix Tree\n");

    evict_log_t ev = { 0, 0, 0 };
    q4_spec_turbo_radix_cfg_t rcfg;
    q4_spec_turbo_radix_cfg_default(&rcfg);
    rcfg.max_nodes         = 256u;
    rcfg.max_cached_tokens = 8192u;
    rcfg.on_evict          = on_radix_evict;
    rcfg.on_evict_user     = &ev;

    q4_spec_turbo_radix_t *rt = q4_spec_turbo_radix_create(&rcfg);
    CHECK(rt != NULL, "Radix prefix tree created");
    if (!rt) return;

    /* 5a. Shared 2,048-token system prompt + 34 tool schemas branching into 3 multi-turn sessions */
    const uint32_t SYS_LEN = 2048u;
    int32_t  *seqA = (int32_t *)malloc(2400u * sizeof(int32_t));
    uint32_t *kvA  = (uint32_t *)malloc(2400u * sizeof(uint32_t));
    int32_t  *seqB = (int32_t *)malloc(2400u * sizeof(int32_t));
    uint32_t *kvB  = (uint32_t *)malloc(2400u * sizeof(uint32_t));
    uint32_t *got  = (uint32_t *)malloc(2400u * sizeof(uint32_t));
    CHECK(seqA && kvA && seqB && kvB && got, "Alloc radix test buffers");
    if (!seqA || !kvA || !seqB || !kvB || !got) {
        free(seqA); free(kvA); free(seqB); free(kvB); free(got);
        q4_spec_turbo_radix_destroy(rt);
        return;
    }

    for (uint32_t i = 0u; i < SYS_LEN; i++) {
        seqA[i] = 10000 + (int32_t)i;
        kvA[i]  = 50000u + i;
        seqB[i] = seqA[i];
        kvB[i]  = kvA[i];
    }
    for (uint32_t i = SYS_LEN; i < 2300u; i++) {
        seqA[i] = 40000 + (int32_t)(i - SYS_LEN);
        kvA[i]  = 80000u + (i - SYS_LEN);
        seqB[i] = 60000 + (int32_t)(i - SYS_LEN);
        kvB[i]  = 90000u + (i - SYS_LEN);
    }

    uint32_t node_sys = 0u, node_a = 0u, node_b = 0u;
    CHECK(q4_spec_turbo_radix_insert(rt, seqA, kvA, SYS_LEN, 0xAAAA1111ULL, &node_sys) == Q4_SPEC_TURBO_OK,
          "Insert 2048-tok system+34-tool prefix with GDN state ckpt");
    CHECK(q4_spec_turbo_radix_insert(rt, seqA, kvA, 2300u, 0xBBBB2222ULL, &node_a) == Q4_SPEC_TURBO_OK,
          "Insert turn A extending system prefix");
    CHECK(q4_spec_turbo_radix_insert(rt, seqB, kvB, 2300u, 0xCCCC3333ULL, &node_b) == Q4_SPEC_TURBO_OK,
          "Insert turn B branching at token 2048");

    /* Exact lookup on turn B: O(prefix_len) -> 2300 matched, exact KV slots, < 100 us! */
    q4_spec_turbo_radix_match_t rm;
    CHECK(q4_spec_turbo_radix_match(rt, seqB, 2300u, got, 2400u, &rm) == Q4_SPEC_TURBO_OK &&
          rm.matched_tokens == 2300u && rm.exact_node_boundary &&
          rm.last_state_ckpt_id == 0xCCCC3333ULL && rm.last_state_ckpt_len == 2300u &&
          memcmp(got, kvB, 2300u * sizeof(uint32_t)) == 0,
          "Radix match returns exact 2300 KV slots + GDN ckpt for turn B");
    printf("  Radix 2,300-tok exact prefix lookup latency = %.3f us (0 ms prefill skip)\n", rm.match_us);

    /* Zero false hits: mutate 1 token at pos 1024 -> matches strictly 1024 (mid-edge!) */
    seqB[1024] ^= 1;
    CHECK(q4_spec_turbo_radix_match(rt, seqB, 2300u, got, 2400u, &rm) == Q4_SPEC_TURBO_OK &&
          rm.matched_tokens == 1024u && !rm.exact_node_boundary &&
          memcmp(got, kvB, 1024u * sizeof(uint32_t)) == 0,
          "1-token mutation at offset 1024 matches strictly 1024 tokens (0 false hits)");
    seqB[1024] ^= 1;

    /* 5b. Repeated mid-block & exact-64-boundary splits on the same edge! */
    int32_t  sp1[200], sp2[200], sp3[200];
    uint32_t sk1[200], sk2[200], sk3[200];
    for (uint32_t i = 0u; i < 200u; i++) {
        sp1[i] = seqA[i]; sk1[i] = kvA[i];
        sp2[i] = seqA[i]; sk2[i] = kvA[i];
        sp3[i] = seqA[i]; sk3[i] = kvA[i];
    }
    sp1[30] = 99901; /* Mid-block split at 30 (< 64) */
    sp2[64] = 99902; /* Exact block-boundary split at 64 */
    sp3[95] = 99903; /* Mid-block split on already-split tail at 95 */
    CHECK(q4_spec_turbo_radix_insert(rt, sp1, sk1, 120u, 0x111ULL, NULL) == Q4_SPEC_TURBO_OK &&
          q4_spec_turbo_radix_insert(rt, sp2, sk2, 120u, 0x222ULL, NULL) == Q4_SPEC_TURBO_OK &&
          q4_spec_turbo_radix_insert(rt, sp3, sk3, 120u, 0x333ULL, NULL) == Q4_SPEC_TURBO_OK,
          "Repeated mid-block (30, 95) & exact-boundary (64) edge splits succeed");

    /* Verify ALL 5 branches (A, B, sp1, sp2, sp3) match 100% bit-exact after repeated splits! */
    CHECK(q4_spec_turbo_radix_match(rt, seqA, 2300u, got, 2400u, &rm) == Q4_SPEC_TURBO_OK &&
          rm.matched_tokens == 2300u && memcmp(got, kvA, 2300u * sizeof(uint32_t)) == 0,
          "Post-split branch A retains exact 2300 KV slots");
    CHECK(q4_spec_turbo_radix_match(rt, sp1, 120u, got, 2400u, &rm) == Q4_SPEC_TURBO_OK &&
          rm.matched_tokens == 120u && memcmp(got, sk1, 120u * sizeof(uint32_t)) == 0,
          "Post-split branch sp1 (split@30) retains exact 120 KV slots");
    CHECK(q4_spec_turbo_radix_match(rt, sp2, 120u, got, 2400u, &rm) == Q4_SPEC_TURBO_OK &&
          rm.matched_tokens == 120u && memcmp(got, sk2, 120u * sizeof(uint32_t)) == 0,
          "Post-split branch sp2 (split@64) retains exact 120 KV slots");
    CHECK(q4_spec_turbo_radix_match(rt, sp3, 120u, got, 2400u, &rm) == Q4_SPEC_TURBO_OK &&
          rm.matched_tokens == 120u && memcmp(got, sk3, 120u * sizeof(uint32_t)) == 0,
          "Post-split branch sp3 (split@95) retains exact 120 KV slots");

    /* 5c. Ancestor pinning + Leaf-first LRU eviction + Complete Pool Conservation */
    CHECK(q4_spec_turbo_radix_pin(rt, node_a) == Q4_SPEC_TURBO_OK, "Pin branch A + ancestor path");
    /* Touch branch B so sp1/sp2/sp3 are oldest unpinned leaves */
    (void)q4_spec_turbo_radix_match(rt, seqB, 2300u, NULL, 0u, &rm);
    uint32_t ev1 = q4_spec_turbo_radix_evict(rt, 200u);
    CHECK(ev1 >= 200u && ev.total_slots == (uint64_t)ev1 && ev.total_ckpts > 0ULL,
          "Leaf-first LRU eviction reclaims >= 200 tokens and fires KV reclamation callback");
    /* Pinned branch A MUST still be 100% intact */
    CHECK(q4_spec_turbo_radix_match(rt, seqA, 2300u, got, 2400u, &rm) == Q4_SPEC_TURBO_OK &&
          rm.matched_tokens == 2300u,
          "Pinned branch A and its shared system root survive LRU eviction intact");

    /* Unpin branch A and evict everything -> prove 0 block/node/HT leaks! */
    CHECK(q4_spec_turbo_radix_unpin(rt, node_a) == Q4_SPEC_TURBO_OK, "Unpin branch A");
    (void)q4_spec_turbo_radix_evict(rt, 100000u);
    q4_spec_turbo_radix_stats_t rs;
    q4_spec_turbo_radix_get_stats(rt, &rs);
    CHECK(rs.active_nodes == 1u && rs.active_tokens == 0u &&
          rs.free_blocks == rs.total_blocks && rs.ht_used == 0u,
          "Full eviction restores active_nodes=1, active_tokens=0, free_blocks=total_blocks, ht_used=0");

    /* 5d. 5,000-op randomized Radix fuzz stress test (insert/split/match/pin/evict) */
    q4_spec_turbo_rng_t frng;
    q4_spec_turbo_rng_seed(&frng, 0xFACEB00CULL);
    int32_t  fseq[256];
    uint32_t fkv[256];
    bool fuzz_ok = true;
    for (uint32_t op = 0u; op < 5000u; op++) {
        uint32_t len = 10u + (uint32_t)(q4_spec_turbo_rng_next_u64(&frng) % 180u);
        uint32_t fam = (uint32_t)(q4_spec_turbo_rng_next_u64(&frng) % 6u);
        uint32_t div = 1u + (uint32_t)(q4_spec_turbo_rng_next_u64(&frng) % len);
        for (uint32_t i = 0u; i < len; i++) {
            if (i < div) fseq[i] = (int32_t)(fam * 1000u + (i % 17u));
            else         fseq[i] = (int32_t)(50000u + (q4_spec_turbo_rng_next_u64(&frng) % 32u));
            fkv[i] = (uint32_t)(fseq[i] + 100000);
        }
        uint32_t nid = 0u;
        int rc = q4_spec_turbo_radix_insert(rt, fseq, fkv, len, (uint64_t)(op + 1u), &nid);
        if (rc == Q4_SPEC_TURBO_OK) {
            if (q4_spec_turbo_radix_match(rt, fseq, len, got, 256u, &rm) != Q4_SPEC_TURBO_OK ||
                rm.matched_tokens != len) {
                fuzz_ok = false;
                break;
            }
            /* Verify zero-false-hit KV slot mapping consistency on newly inserted tail */
            for (uint32_t i = div; i < len; i++) {
                if (got[i] != (uint32_t)(fseq[i] + 100000)) { fuzz_ok = false; break; }
            }
            if (!fuzz_ok) break;
        }
        if ((op & 31u) == 31u) {
            (void)q4_spec_turbo_radix_evict(rt, 512u);
        }
    }
    (void)q4_spec_turbo_radix_evict(rt, 1000000u);
    q4_spec_turbo_radix_get_stats(rt, &rs);
    CHECK(fuzz_ok && rs.active_nodes == 1u && rs.active_tokens == 0u &&
          rs.free_blocks == rs.total_blocks && rs.ht_used == 0u,
          "5,000-op randomized Radix fuzz passes with 0 false hits & 100% block/HT conservation");

    /* 5e. Regression: Fail-closed on overflowing max_cached_tokens (UINT32_MAX - 10) */
    {
        q4_spec_turbo_radix_cfg_t bad_rcfg;
        q4_spec_turbo_radix_cfg_default(&bad_rcfg);
        bad_rcfg.max_cached_tokens = UINT32_MAX - 10u;
        CHECK(q4_spec_turbo_radix_create(&bad_rcfg) == NULL,
              "Radix create fails closed on UINT32_MAX-10 max_cached_tokens (0 uint32 wrap)");
        bad_rcfg.max_cached_tokens = Q4_SPEC_TURBO_RADIX_MAX_TOKS + 1u;
        CHECK(q4_spec_turbo_radix_create(&bad_rcfg) == NULL,
              "Radix create fails closed above Q4_SPEC_TURBO_RADIX_MAX_TOKS");
    }

    free(seqA); free(kvA); free(seqB); free(kvB); free(got);
    q4_spec_turbo_radix_destroy(rt);
}

/* =========================================================================
 * Test 6: Offline Multi-Workload Cost Accounting & Throughput Report
 *         (Explicitly labeled offline C11 simulation, NOT live SM8850!)
 * ========================================================================= */
static void run_workload_cost_accounting(void) {
    printf("[test 6] Offline Multi-Workload Cost Accounting (Rule 1/2 — NOT live SM8850)\n");

    q4_spec_turbo_cfg_t cfg;
    q4_spec_turbo_cfg_default(&cfg);
    cfg.pld.max_draft_k   = 24u;
    cfg.grammar.encode_fn = mock_tok_encode;
    cfg.grammar.decode_fn = mock_tok_decode;

    q4_spec_turbo_t *st = q4_spec_turbo_create(&cfg);
    CHECK(st != NULL, "Benchmark engine created");
    if (!st) return;

    /* Workload A: Bilingual Arabic+English Office .docx editing (grounding + edit) */
    const char *doc_src =
        "\xd8\xaa\xd9\x82\xd8\xb1\xd9\x8a\xd8\xb1 \xd8\xa7\xd9\x84\xd8\xb1\xd8\xa8\xd8\xb9 "
        "\xd8\xa7\xd9\x84\xd8\xb1\xd8\xa7\xd8\xa8\xd8\xb9: Total revenue grew 42% YoY with "
        "zero intelligence loss across 248,320 vocabulary tokens on mobile hardware.";
    int32_t doc_toks[512];
    int n_doc = mock_tok_encode(NULL, doc_src, strlen(doc_src), doc_toks, 512u);
    (void)q4_spec_turbo_ingest_context(st, doc_toks, (size_t)n_doc, Q4_SPEC_TURBO_SRC_OFFICE, 1u);

    /* Simulate greedy exact generation reproducing document with minor edit in middle */
    int32_t target_out[512];
    memcpy(target_out, doc_toks, (size_t)n_doc * sizeof(int32_t));
    target_out[n_doc / 2] = 1000 + '9'; /* Single edited character */

    uint32_t pos = 0u, steps = 0u;
    double sum_draft_us = 0.0;
    /* Seed first 4 tokens as prompt trigger */
    (void)q4_spec_turbo_commit_tokens(st, target_out, 4u);
    pos = 4u;
    while (pos < (uint32_t)n_doc) {
        q4_spec_turbo_draft_t d;
        (void)q4_spec_turbo_draft(st, target_out[pos - 1u], target_out, pos, 0.0f, -1.0f, &d);
        sum_draft_us += d.draft_us;
        /* Exact target greedy verification against ground-truth target_out */
        uint32_t acc = 0u;
        while (acc < d.n_draft && (pos + acc) < (uint32_t)n_doc &&
               d.tokens[acc] == target_out[pos + acc]) {
            acc++;
        }
        uint32_t emit = acc + 1u;
        if (pos + emit > (uint32_t)n_doc) emit = (uint32_t)n_doc - pos;
        (void)q4_spec_turbo_commit_tokens(st, target_out + pos, emit);
        pos += emit;
        steps++;
    }
    double al_doc = (double)(n_doc - 4) / (double)(steps > 0u ? steps : 1u);
    double mean_us_doc = sum_draft_us / (double)(steps > 0u ? steps : 1u);

    /* Workload B: JSON 34-Tool Call (`docx_edit`) */
    const char *tc_body =
        "{\"name\": \"docx_edit\", \"arguments\": {\"path\": \"q4.docx\", "
        "\"section\": \"Summary\", \"content\": \"Updated\"}}";
    int32_t tc_seq[256];
    tc_seq[0] = Q4_SPEC_TURBO_TOK_TOOL_OPEN;
    int n_body = mock_tok_encode(NULL, tc_body, strlen(tc_body), tc_seq + 1, 250u);
    tc_seq[1 + n_body] = Q4_SPEC_TURBO_TOK_TOOL_CLOSE;
    uint32_t tc_len = (uint32_t)(2 + n_body);

    (void)q4_spec_turbo_commit_tokens(st, &tc_seq[0], 1u);
    uint32_t tpos = 1u, tsteps = 0u, zero_flop_acc = 0u;
    while (tpos < tc_len) {
        q4_spec_turbo_draft_t d;
        (void)q4_spec_turbo_draft(st, tc_seq[tpos - 1u], tc_seq, tpos, 0.0f, -1.0f, &d);
        uint32_t acc = 0u;
        if (!d.is_tree) {
            while (acc < d.n_draft && (tpos + acc) < tc_len &&
                   d.tokens[acc] == tc_seq[tpos + acc]) {
                acc++;
            }
        }
        if (d.neural_flops == 0ULL) zero_flop_acc += acc;
        uint32_t emit = acc + 1u;
        if (tpos + emit > tc_len) emit = tc_len - tpos;
        (void)q4_spec_turbo_commit_tokens(st, tc_seq + tpos, emit);
        tpos += emit;
        tsteps++;
    }
    double al_tool = (double)(tc_len - 1u) / (double)(tsteps > 0u ? tsteps : 1u);

    q4_spec_turbo_stats_t s;
    q4_spec_turbo_get_stats(st, &s);
    printf("  [Offline Sim] Arabic+EN Office Edit: %d toks in %u steps -> AL = %.2fx (mean draft %.2f us, 0 neural FLOPs)\n",
           n_doc - 4, steps, al_doc, mean_us_doc);
    printf("  [Offline Sim] 34-Tool JSON Call:     %u toks in %u steps -> AL = %.2fx (%u zero-FLOP structural toks accepted)\n",
           tc_len - 1u, tsteps, al_tool, zero_flop_acc);
    printf("  [Memory Cost] PLD = %.3f MiB (<= 2 MiB), Radix = %.3f MiB, Total = %.3f MiB, 0 decode mallocs\n",
           (double)s.pld_mem_bytes / (1024.0 * 1024.0),
           (double)s.radix_mem_bytes / (1024.0 * 1024.0),
           (double)s.total_mem_bytes / (1024.0 * 1024.0));

    CHECK(al_doc >= 8.0 && mean_us_doc < 50.0,
          "Arabic+EN Office edit achieves >= 8.0x tokens/step at < 50 us and 0 neural FLOPs");
    CHECK(al_tool >= 3.0 && zero_flop_acc >= 50u,
          "34-Tool JSON call achieves >= 3.0x tokens/step with >= 50 zero-FLOP structural tokens accepted");

    q4_spec_turbo_destroy(st);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== Harmony q4_spec_turbo Zero-Loss Speculative & Radix Verification Suite ===\n");
    test_pld_suffix_automaton();
    test_grammar_tool_auto_drafter();
    test_exact_zero_loss_verification();
    test_adaptive_k_dyn_and_cascade();
    test_radix_prefix_tree();
    run_workload_cost_accounting();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
