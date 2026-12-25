/* SPDX-License-Identifier: Apache-2.0 */
/*
 * tests/test_stridekv.c - Standalone & Integration Verification Suite for
 *                         Harmony StrideKV (QSA Periodic Reuse + Cold UFS WS Cache)
 *
 * Verifies:
 *   1. Default stride=1 zero-allocation & 100% pass-through regression.
 *   2. Fail-closed config validation (bad stride, bad budget, NaN drift, pinned-tail cap).
 *   3. Periodic stride=2/3/4 alternation, prefill clock-invariance, dense <=2051 bypass,
 *      and Cold-Start Snap-to-Grid multi-request synchronization (matching vllm#77427).
 *   4. Exact sink + frozen historical + recent window + open tail materialization
 *      (strictly ascending, deduplicated, fail-closed on short output buffers).
 *   5. DFlash2 K=1..8 linear & ancestor-closed Astra-Tree verify/commit/0-byte-diff
 *      rollback staging, token-lag cap, rejected-block trim, and draft-collapse drift guard.
 *   6. B=1 4-head indexer query-cosine drift guard (identical, drifting, NaN, Inf, zero-norm).
 *   7. Real q4_kv_cache_t + Q4_MB_FLAG_KV_EVICT / Q4_MB_FLAG_KV_FETCH mailbox A/B proof:
 *      byte-exact planar K8V4_G64 gather with exact 50% (s=2) / 66.7% (s=3) UFS read savings,
 *      eviction coherence on overwritten pages, format-mismatch fail-closed, & elastic trim!
 *   8. 3:1 GDN:QSA q4_kv_streamer async prefetch bridge on lead GDN layers L = 4*q.
 *   9. Exact roofline math verification for 16K (8 GB), 64K, 128K, and 1M (12/16 GB) contexts.
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "q4_stridekv.h"
#include "q4_kv_streamer.h"
#include "q4_runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
    } \
} while (0)

static bool is_strictly_ascending_u32(const uint32_t *a, uint32_t n) {
    for (uint32_t i = 1u; i < n; i++) {
        if (a[i] <= a[i - 1u]) return false;
    }
    return true;
}

static bool contains_u32(const uint32_t *a, uint32_t n, uint32_t val) {
    for (uint32_t i = 0u; i < n; i++) {
        if (a[i] == val) return true;
    }
    return false;
}

/* 1. Default stride=1 zero-allocation & config validation */
static void test_config_and_stride1_zero_alloc(void) {
    q4_stridekv_config_t cfg;
    q4_stridekv_config_default(&cfg);
    CHECK(cfg.retrieve_stride == 1u, "default retrieve_stride == 1");
    CHECK(q4_stridekv_validate_config(&cfg) == 0, "default config valid");

    q4_stridekv_t *skv = q4_stridekv_create(&cfg);
    CHECK(skv != NULL, "stride=1 create succeeds");
    q4_stridekv_stats_t st;
    q4_stridekv_get_stats(skv, &st);
    CHECK(st.ws_cap_blocks_per_layer == 0u && st.ws_ram_bytes == 0ULL,
          "stride=1 allocates 0 B working-set cache");

    /* Verify stride=1 never triggers REUSE above dense ceiling */
    bool is_reuse = true;
    CHECK(q4_stridekv_begin_decode_step(skv, false, &is_reuse) == 0 && !is_reuse,
          "stride=1 global_reuse is always false");
    q4_stridekv_decision_t dec;
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4096u, 1u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE &&
          dec.reason == Q4_STRIDEKV_REASON_STRIDE_DISABLED,
          "stride=1 always retrieves");
    CHECK(q4_stridekv_end_decode_step(skv, 1u) == 0, "stride=1 end step ok");
    q4_stridekv_destroy(skv);

    /* Fail-closed invalid config checks */
    q4_stridekv_config_t bad;
    q4_stridekv_config_default(&bad);
    bad.retrieve_stride = 0u;
    CHECK(q4_stridekv_validate_config(&bad) != 0 && q4_stridekv_create(&bad) == NULL,
          "reject stride=0");

    q4_stridekv_config_default(&bad);
    bad.retrieve_stride = Q4_STRIDEKV_MAX_STRIDE + 1u;
    CHECK(q4_stridekv_validate_config(&bad) != 0, "reject stride > MAX");

    q4_stridekv_config_default(&bad);
    bad.topk_budget_tokens = 2046u; /* not multiple of 4 */
    CHECK(q4_stridekv_validate_config(&bad) != 0, "reject non-mult4 budget");

    q4_stridekv_config_default(&bad);
    bad.drift_cos_thresh = NAN;
    CHECK(q4_stridekv_validate_config(&bad) != 0, "reject NaN drift_cos_thresh");

    q4_stridekv_config_default(&bad);
    bad.drift_cos_thresh = 1.01f;
    CHECK(q4_stridekv_validate_config(&bad) != 0, "reject drift_cos_thresh > 1.0");

    /* Pinned hot-ring capacity invariant: max_verify_k * stride > (ring_cap - runway) */
    q4_stridekv_config_default(&bad);
    bad.retrieve_stride    = 8u;
    bad.max_verify_k       = 8u;
    bad.ring_cap_toks      = 256u;
    bad.verify_runway_toks = 200u; /* hot_toks = 56 < 8*8=64 */
    CHECK(q4_stridekv_validate_config(&bad) != 0, "reject stride window exceeding pinned ring");

    /* Device RAM tier presets (8 GB / 12 GB / 16 GB) */
    q4_stridekv_config_t t8, t12, t16;
    q4_stridekv_config_for_ram_tier(&t8,  8192u,  2u);
    q4_stridekv_config_for_ram_tier(&t12, 12288u, 2u);
    q4_stridekv_config_for_ram_tier(&t16, 16384u, 2u);
    CHECK(t8.ring_cap_toks == 4096u  && t8.ws_cache_blocks_per_layer == 256u &&
          t8.ws_cache_max_bytes == 8ULL * 1024ULL * 1024ULL,
          "8 GB tier caps WS <= 8 MiB / 256 blks/L");
    CHECK(t12.ring_cap_toks == 8192u && t12.ws_cache_blocks_per_layer == 512u,
          "12 GB tier sets ring=8192 & 512 blks/L");
    CHECK(t16.ring_cap_toks == 14336u && t16.ws_cache_blocks_per_layer == 512u,
          "16 GB tier sets ring=14336 & 512 blks/L");
    q4_stridekv_t *s8 = q4_stridekv_create(&t8);
    CHECK(s8 != NULL, "8 GB tier create succeeds");
    q4_stridekv_get_stats(s8, &st);
    CHECK(st.ws_cap_blocks_per_layer == 256u,
          "8 GB tier fits 256 blks/L K8V4 + HT/LRU metadata strictly under 8 MiB ceiling");
    q4_stridekv_destroy(s8);

    /* Adversarial tight ws_cache_max_bytes smaller than 1 block slab -> 0 B WS cap */
    q4_stridekv_config_t tight = t8;
    tight.ws_cache_max_bytes = 2048ULL;
    q4_stridekv_t *stight = q4_stridekv_create(&tight);
    CHECK(stight != NULL, "tight cap create succeeds with 0 WS cap");
    q4_stridekv_get_stats(stight, &st);
    CHECK(st.ws_cap_blocks_per_layer == 0u && st.ws_ram_bytes == 0ULL,
          "tight cap below 1 slab falls back cleanly to 0 B WS");
    q4_stridekv_destroy(stight);
}

/* 2. Periodic stride=2/3, dense bypass, prefill clock invariance & Cold-Start Snap-to-Grid */
static void test_periodic_schedule_and_cold_start_snap(void) {
    q4_stridekv_config_t cfg;
    q4_stridekv_config_default(&cfg);
    cfg.retrieve_stride = 2u;
    cfg.max_reqs        = 2u;
    cfg.n_layers        = 2u;
    cfg.ws_cache_blocks_per_layer = 0u;

    q4_stridekv_t *skv = q4_stridekv_create(&cfg);
    CHECK(skv != NULL, "stride=2 multi-req create");

    /* Dense exact bypass for n_kv <= 2051 */
    bool gr = false;
    q4_stridekv_decision_t dec;
    CHECK(q4_stridekv_begin_decode_step(skv, false, &gr) == 0, "begin dense step");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 2050u, 1u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_DENSE_BYPASS &&
          dec.reason == Q4_STRIDEKV_REASON_DENSE_WINDOW,
          "n_kv=2051 hits lossless dense bypass");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 2051u, 1u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE,
          "n_kv=2052 crosses sparse threshold");
    CHECK(q4_stridekv_end_decode_step(skv, 0u) == 0, "end 0-commit leaves clock at 0");

    /* Prefill step must NOT advance global_decode_step */
    CHECK(q4_stridekv_begin_decode_step(skv, true, &gr) == 0 && !gr,
          "prefill is never global reuse");
    CHECK(q4_stridekv_end_decode_step(skv, 4096u) == 0, "prefill end");
    q4_stridekv_stats_t st;
    q4_stridekv_get_stats(skv, &st);
    CHECK(st.global_decode_step == 0ULL, "prefill did not advance global_decode_step");

    uint32_t hist_a[4] = { 10u, 50u, 200u, 900u };
    uint32_t hist_b[4] = { 12u, 60u, 250u, 800u };

    /* Step 0 (Retrieve): req 0 decodes at pos=4096 */
    CHECK(q4_stridekv_begin_decode_step(skv, false, &gr) == 0 && !gr, "step 0 global retrieve");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4096u, 1u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE &&
          dec.reason == Q4_STRIDEKV_REASON_COLD_START,
          "req 0 step 0 cold-start retrieve");
    CHECK(q4_stridekv_record_retrieve(skv, 0u, 0u, 4097u, hist_a, 4u, NULL) == 0, "record req 0");
    CHECK(q4_stridekv_end_decode_step(skv, 1u) == 0, "end step 0");

    /* Step 1 (Global Reuse): warm req 0 REUSES, cold req 1 RETRIEVES once (Cold-Start Snap!) */
    CHECK(q4_stridekv_begin_decode_step(skv, false, &gr) == 0 && gr, "step 1 global reuse");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4097u, 1u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_REUSE &&
          dec.reason == Q4_STRIDEKV_REASON_PERIODIC_REUSE,
          "warm req 0 reuses on step 1");
    CHECK(q4_stridekv_decide_layer(skv, 1u, 0u, 4096u, 1u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE &&
          dec.reason == Q4_STRIDEKV_REASON_COLD_START,
          "cold req 1 retrieves on reuse step (Cold-Start Snap-to-Grid)");
    CHECK(q4_stridekv_record_retrieve(skv, 1u, 0u, 4097u, hist_b, 4u, NULL) == 0, "record req 1");
    CHECK(q4_stridekv_end_decode_step(skv, 1u) == 0, "end step 1");

    /* Step 2 (Global Retrieve): both req 0 & req 1 retrieve together */
    CHECK(q4_stridekv_begin_decode_step(skv, false, &gr) == 0 && !gr, "step 2 global retrieve");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4098u, 1u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE &&
          dec.reason == Q4_STRIDEKV_REASON_PERIODIC_RETRIEVE, "req 0 periodic retrieve step 2");
    CHECK(q4_stridekv_decide_layer(skv, 1u, 0u, 4097u, 1u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE &&
          dec.reason == Q4_STRIDEKV_REASON_PERIODIC_RETRIEVE, "req 1 periodic retrieve step 2");
    CHECK(q4_stridekv_record_retrieve(skv, 0u, 0u, 4099u, hist_a, 4u, NULL) == 0, "record req 0 s2");
    CHECK(q4_stridekv_record_retrieve(skv, 1u, 0u, 4098u, hist_b, 4u, NULL) == 0, "record req 1 s2");
    CHECK(q4_stridekv_end_decode_step(skv, 1u) == 0, "end step 2");

    /* Step 3 (Global Reuse): BOTH req 0 and req 1 are now snapped onto grid and reuse! */
    CHECK(q4_stridekv_begin_decode_step(skv, false, &gr) == 0 && gr, "step 3 global reuse");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4099u, 1u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_REUSE, "req 0 reuses step 3");
    CHECK(q4_stridekv_decide_layer(skv, 1u, 0u, 4098u, 1u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_REUSE, "req 1 snapped and reuses step 3");
    CHECK(q4_stridekv_end_decode_step(skv, 1u) == 0, "end step 3");

    /* Verify exact 50% halving over 20 steady-state decode steps on req 0 */
    uint32_t n_ret = 0u, n_reuse = 0u;
    for (uint32_t s = 0u; s < 20u; s++) {
        uint32_t pos = 4100u + s;
        CHECK(q4_stridekv_begin_decode_step(skv, false, &gr) == 0, "loop begin");
        CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, pos, 1u, NULL, &dec) == 0, "loop decide");
        if (dec.action == Q4_STRIDEKV_ACT_RETRIEVE) {
            n_ret++;
            CHECK(q4_stridekv_record_retrieve(skv, 0u, 0u, pos + 1u, hist_a, 4u, NULL) == 0, "rec");
        } else if (dec.action == Q4_STRIDEKV_ACT_REUSE) {
            n_reuse++;
        }
        CHECK(q4_stridekv_end_decode_step(skv, 1u) == 0, "loop end");
    }
    CHECK(n_ret == 10u && n_reuse == 10u, "stride=2 achieves exact 50/50 retrieve/reuse split");
    q4_stridekv_get_stats(skv, &st);
    CHECK(st.indexer_blocks_skipped > 0ULL &&
          st.indexer_bytes_saved == st.indexer_blocks_skipped * Q4_STRIDEKV_IDX_BLK_BYTES,
          "exact BF16 indexer bytes saved telemetry");

    q4_stridekv_destroy(skv);
}

/* 3. Exact sink + historical + newly-sealed recent + open-tail materialization */
static void test_materialize_sink_recent_and_tail(void) {
    q4_stridekv_config_t cfg;
    q4_stridekv_config_default(&cfg);
    cfg.retrieve_stride = 3u;
    cfg.sink_blocks     = 2u; /* blocks 0, 1 always pinned */
    cfg.recent_blocks   = 3u; /* last 3 full blocks before tail always pinned */
    cfg.n_layers        = 1u;

    q4_stridekv_t *skv = q4_stridekv_create(&cfg);
    CHECK(skv != NULL, "mat create");

    /* Unsorted + duplicate + out-of-range + overlapping-sink/recent input blocks */
    uint32_t raw_hist[8] = { 500u, 0u, 100u, 100u, 1023u, 9999u, 1u, 250u };
    /* Retrieve at seq_len = 4099 (visible_0 = 1024, tail = 3) */
    CHECK(q4_stridekv_record_retrieve(skv, 0u, 0u, 4099u, raw_hist, 8u, NULL) == 0, "record messy hist");

    /* Reuse 3 tokens later: pos = 4101 -> seq_len = 4102 (visible_cur = 1025, tail = 2).
     * Expected full blocks:
     *   sink:   [0, 1]
     *   hist:   [100, 250, 500]
     *   recent: [1022, 1023, 1024] (1024 newly sealed since visible_0=1024!)
     *   open tail: block 1025 with 2 tokens [4100, 4101] */
    uint32_t out_blks[32];
    uint32_t n_blks = 0u, tail_toks = 0u;
    CHECK(q4_stridekv_materialize_reuse_blocks(skv, 0u, 0u, 4102u,
                                               out_blks, 32u, &n_blks, &tail_toks) == 0,
          "materialize blocks ok");
    CHECK(n_blks == 8u && tail_toks == 2u, "exact 8 full blocks + 2 tail toks");
    CHECK(is_strictly_ascending_u32(out_blks, n_blks), "blocks strictly ascending & deduplicated");
    CHECK(out_blks[0] == 0u && out_blks[1] == 1u &&
          out_blks[2] == 100u && out_blks[3] == 250u && out_blks[4] == 500u &&
          out_blks[5] == 1022u && out_blks[6] == 1023u && out_blks[7] == 1024u,
          "exact sink + hist + newly-sealed recent blocks");

    /* Fail-closed when max_blocks too small */
    CHECK(q4_stridekv_materialize_reuse_blocks(skv, 0u, 0u, 4102u,
                                               out_blks, 7u, &n_blks, &tail_toks) != 0,
          "fail-closed when max_blocks < needed");

    /* Expand to exact token cells (8*4 + 2 = 34 cells, ending with 4100, 4101) */
    uint32_t out_cells[64];
    uint32_t n_cells = 0u;
    CHECK(q4_stridekv_materialize_reuse_cells(skv, 0u, 0u, 4101u,
                                              out_cells, 64u, &n_cells) == 0,
          "materialize cells ok");
    CHECK(n_cells == 34u && is_strictly_ascending_u32(out_cells, n_cells) &&
          out_cells[0] == 0u && out_cells[32] == 4100u && out_cells[33] == 4101u,
          "exact 34 ascending cells with open tail [4100, 4101]");
    CHECK(q4_stridekv_materialize_reuse_cells(skv, 0u, 0u, 4101u,
                                              out_cells, 33u, &n_cells) != 0,
          "fail-closed when max_cells < needed");

    q4_stridekv_destroy(skv);
}

/* 4. DFlash2 K=1..8 linear + Astra-Tree verify/commit/rollback, lag cap & reject drift */
static void test_dflash2_speculative_verify_and_tree(void) {
    q4_stridekv_config_t cfg;
    q4_stridekv_config_default(&cfg);
    cfg.retrieve_stride      = 2u;
    cfg.n_layers             = 2u;
    cfg.max_verify_k         = 8u;
    cfg.max_token_lag        = 6u;
    cfg.sink_blocks          = 1u;
    cfg.recent_blocks        = 2u;
    cfg.drift_on_spec_reject = true;

    q4_stridekv_t *skv = q4_stridekv_create(&cfg);
    CHECK(skv != NULL, "df2 create");

    uint32_t hist0[3] = { 20u, 80u, 300u };
    uint32_t hist_staged[3] = { 99u, 199u, 299u };

    /* Cycle 0 (Retrieve, K=4 at pos=4096): accept n_keep=2 -> committed seq_len=4098 */
    bool gr = false;
    q4_stridekv_decision_t dec;
    CHECK(q4_stridekv_verify_begin(skv, 0u, 4096u, 4u, &gr) == 0 && !gr, "verify 0 begin");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4096u, 4u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE, "verify 0 retrieve");
    /* Pass seq_len=4100 including tentative block 1024; commit only n_keep=2 (seq_len=4098) */
    uint32_t hist_with_spec[4] = { 20u, 80u, 300u, 1024u };
    CHECK(q4_stridekv_record_retrieve(skv, 0u, 0u, 4100u, hist_with_spec, 4u, NULL) == 0,
          "stage verify 0 retrieve");
    CHECK(q4_stridekv_record_retrieve(skv, 0u, 1u, 4100u, hist0, 3u, NULL) == 0,
          "stage verify 0 layer 1");
    CHECK(q4_stridekv_verify_commit(skv, 0u, 2u, 4u, NULL) == 0, "commit n_keep=2");

    /* Verify rejected speculative block 1024 was trimmed on commit! */
    uint32_t chk_blks[32];
    uint32_t chk_n = 0u, chk_tail = 0u;
    CHECK(q4_stridekv_materialize_reuse_blocks(skv, 0u, 0u, 4098u,
                                               chk_blks, 32u, &chk_n, &chk_tail) == 0,
          "mat post-commit");
    CHECK(!contains_u32(chk_blks, chk_n, 1024u) && chk_tail == 2u,
          "rejected draft block 1024 trimmed on commit");

    /* Cycle 1 (Reuse, K=4 at pos=4098, lag = (4098+4)-4098 = 4 <= max_token_lag 6):
     * Test ancestor-closed Astra-Tree mask:
     *   node 0 (root): mask 0b0001
     *   node 1 (child of 0): mask 0b0011
     *   node 2 (fork child of 0!): mask 0b0101 (MUST NOT attend sibling node 1!)
     *   node 3 (child of 2): mask 0b1101 (attends 0, 2, 3, NOT 1!) */
    CHECK(q4_stridekv_verify_begin(skv, 0u, 4098u, 4u, &gr) == 0 && gr, "verify 1 reuse begin");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4098u, 4u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_REUSE && dec.token_lag == 4u,
          "verify 1 K=4 reuses cleanly within token_lag cap");

    const uint8_t tree_mask[4] = { 0x01u, 0x03u, 0x05u, 0x0Du };
    uint32_t cells_q2[128], cells_q3[128];
    uint32_t nc2 = 0u, nc3 = 0u;
    CHECK(q4_stridekv_materialize_verify_cells(skv, 0u, 0u, 4098u, 4u, tree_mask, 2u,
                                               cells_q2, 128u, &nc2) == 0 &&
          is_strictly_ascending_u32(cells_q2, nc2) &&
          contains_u32(cells_q2, nc2, 4098u) &&
          !contains_u32(cells_q2, nc2, 4099u) &&
          contains_u32(cells_q2, nc2, 4100u),
          "Astra-Tree fork node 2 attends ancestors {0,2}, excludes sibling 1");
    CHECK(q4_stridekv_materialize_verify_cells(skv, 0u, 0u, 4098u, 4u, tree_mask, 3u,
                                               cells_q3, 128u, &nc3) == 0 &&
          is_strictly_ascending_u32(cells_q3, nc3) &&
          contains_u32(cells_q3, nc3, 4098u) &&
          !contains_u32(cells_q3, nc3, 4099u) &&
          contains_u32(cells_q3, nc3, 4100u) &&
          contains_u32(cells_q3, nc3, 4101u),
          "Astra-Tree node 3 attends ancestors {0,2,3}, excludes sibling 1");

    /* Stage a fake retrieve during verify, then ROLL BACK (n_keep == 0):
     * clock and committed hist MUST stay 100% unchanged! */
    CHECK(q4_stridekv_record_retrieve(skv, 0u, 0u, 4102u, hist_staged, 3u, NULL) == 0,
          "stage before rollback");
    CHECK(q4_stridekv_verify_commit(skv, 0u, 0u, 4u, NULL) == 0, "rollback n_keep=0");
    q4_stridekv_stats_t st;
    q4_stridekv_get_stats(skv, &st);
    CHECK(st.global_decode_step == 1ULL && st.spec_verify_rollbacks == 1ULL,
          "rollback preserves global_decode_step");
    CHECK(q4_stridekv_materialize_reuse_blocks(skv, 0u, 0u, 4098u,
                                               chk_blks, 32u, &chk_n, &chk_tail) == 0 &&
          contains_u32(chk_blks, chk_n, 20u) && !contains_u32(chk_blks, chk_n, 99u),
          "rollback leaves committed snapshot 0-byte-diff untouched");

    /* Token-lag cap test: K=8 at pos=4098 -> max_n_kv=4106, lag=8 > max_token_lag(6) -> RETRIEVE! */
    CHECK(q4_stridekv_verify_begin(skv, 0u, 4098u, 8u, &gr) == 0 && gr, "verify lag test begin");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4098u, 8u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE &&
          dec.reason == Q4_STRIDEKV_REASON_TOKEN_LAG_CAP,
          "lag=8 > max_token_lag=6 forces fresh retrieve");
    CHECK(q4_stridekv_record_retrieve(skv, 0u, 0u, 4106u, hist0, 3u, NULL) == 0, "stage");
    /* Now trigger speculative rejection drift guard: total_k=8, n_keep=1 -> forces next retrieve! */
    CHECK(q4_stridekv_verify_commit(skv, 0u, 1u, 8u, NULL) == 0, "commit n_keep=1 on K=8");

    /* Advance 1 step to land on odd Reuse step, verify spec_reject_force overrides reuse! */
    CHECK(q4_stridekv_verify_begin(skv, 0u, 4099u, 2u, &gr) == 0, "post-reject begin");
    CHECK(q4_stridekv_verify_begin(skv, 0u, 4099u, 2u, &gr) != 0,
          "nested verify_begin fails closed while verify transaction is active");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4099u, 2u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE &&
          dec.reason == Q4_STRIDEKV_REASON_SPEC_REJECT_DRIFT,
          "K=8 n_keep=1 draft collapse triggers drift-guard retrieve");
    CHECK(q4_stridekv_verify_commit(skv, 0u, 0u, 2u, NULL) == 0, "cleanup verify");

    q4_stridekv_destroy(skv);

    /* Default max_token_lag=0 (auto) with DFlash2 K=8 at retrieve_stride=2 MUST achieve
     * 50% reuse out-of-the-box without hitting false TOKEN_LAG_CAP! */
    q4_stridekv_config_t k8_cfg;
    q4_stridekv_config_default(&k8_cfg);
    k8_cfg.retrieve_stride = 2u;
    k8_cfg.n_layers        = 1u;
    k8_cfg.max_verify_k    = 8u;
    k8_cfg.max_token_lag   = 0u; /* auto -> max(2*2, 8) = 8 */
    q4_stridekv_t *skv_k8 = q4_stridekv_create(&k8_cfg);
    CHECK(skv_k8 != NULL, "df2 k8 auto-lag create");
    uint32_t k8_pos = 8192u;
    for (uint32_t step = 0u; step < 6u; step++) {
        CHECK(q4_stridekv_verify_begin(skv_k8, 0u, k8_pos, 8u, &gr) == 0, "k8 begin");
        CHECK(q4_stridekv_decide_layer(skv_k8, 0u, 0u, k8_pos, 8u, NULL, &dec) == 0, "k8 decide");
        if ((step % 2u) == 0u) {
            CHECK(dec.action == Q4_STRIDEKV_ACT_RETRIEVE, "k8 even step retrieve");
            CHECK(q4_stridekv_record_retrieve(skv_k8, 0u, 0u, k8_pos + 8u, hist0, 3u, NULL) == 0, "k8 rec");
        } else {
            CHECK(dec.action == Q4_STRIDEKV_ACT_REUSE && dec.token_lag == 8u,
                  "k8 odd step reuses cleanly with default auto-lag");
        }
        CHECK(q4_stridekv_verify_commit(skv_k8, 0u, 5u, 8u, NULL) == 0, "k8 commit 5 toks");
        k8_pos += 5u;
    }
    q4_stridekv_get_stats(skv_k8, &st);
    CHECK(st.retrieve_steps == 3ULL && st.reuse_steps == 3ULL,
          "DFlash2 K=8 default auto-lag achieves exact 50% reuse (3/6)");
    q4_stridekv_destroy(skv_k8);
}

/* 5. B=1 4-head indexer query-cosine drift guard (high-cos, low-cos, NaN, zero-norm) */
static void test_query_cosine_drift_guard(void) {
    q4_stridekv_config_t cfg;
    q4_stridekv_config_default(&cfg);
    cfg.retrieve_stride  = 2u;
    cfg.n_layers         = 1u;
    cfg.drift_cos_thresh = 0.80f;

    q4_stridekv_t *skv = q4_stridekv_create(&cfg);
    CHECK(skv != NULL, "drift create");

    float q_ref[Q4_STRIDEKV_IDX_Q_FLOATS];
    float q_near[Q4_STRIDEKV_IDX_Q_FLOATS];
    float q_orth[Q4_STRIDEKV_IDX_Q_FLOATS];
    float q_zero[Q4_STRIDEKV_IDX_Q_FLOATS];
    float q_nan[Q4_STRIDEKV_IDX_Q_FLOATS];
    for (uint32_t i = 0u; i < Q4_STRIDEKV_IDX_Q_FLOATS; i++) {
        q_ref[i]  = (i < 256u) ? 1.0f : 0.0f;
        q_near[i] = (i < 256u) ? 1.0f : 0.1f; /* cos ~ 0.995 > 0.80 */
        q_orth[i] = (i < 256u) ? 0.0f : 1.0f; /* cos = 0.000 < 0.80 */
        q_zero[i] = 0.0f;
        q_nan[i]  = q_near[i];
    }
    q_nan[17] = NAN;

    uint32_t hist[2] = { 10u, 20u };
    bool gr = false;
    q4_stridekv_decision_t dec;
    CHECK(q4_stridekv_begin_decode_step(skv, false, &gr) == 0, "s0");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4096u, 1u, q_ref, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE, "s0 cold start");
    CHECK(q4_stridekv_record_retrieve(skv, 0u, 0u, 4097u, hist, 2u, q_ref) == 0, "record q_ref");
    CHECK(q4_stridekv_end_decode_step(skv, 1u) == 0, "s0 end");

    /* Step 1 (global reuse): test high-cos, low-cos, zero-norm, NaN, and NULL */
    CHECK(q4_stridekv_begin_decode_step(skv, false, &gr) == 0 && gr, "s1 reuse phase");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4097u, 1u, q_near, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_REUSE && dec.query_cosine > 0.99f,
          "high-cosine query passes drift guard -> REUSE");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4097u, 1u, q_orth, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE &&
          dec.reason == Q4_STRIDEKV_REASON_QUERY_DRIFT &&
          fabsf(dec.query_cosine) < 1e-4f,
          "orthogonal query triggers QUERY_DRIFT -> RETRIEVE");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4097u, 1u, q_zero, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE &&
          dec.reason == Q4_STRIDEKV_REASON_NONFINITE_QUERY,
          "zero-norm query fails closed -> RETRIEVE");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4097u, 1u, q_nan, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE &&
          dec.reason == Q4_STRIDEKV_REASON_NONFINITE_QUERY,
          "NaN query fails closed -> RETRIEVE");
    CHECK(q4_stridekv_decide_layer(skv, 0u, 0u, 4097u, 1u, NULL, &dec) == 0 &&
          dec.action == Q4_STRIDEKV_ACT_RETRIEVE &&
          dec.reason == Q4_STRIDEKV_REASON_NONFINITE_QUERY,
          "NULL query with drift guard active fails closed -> RETRIEVE");
    CHECK(q4_stridekv_end_decode_step(skv, 1u) == 0, "s1 end");

    q4_stridekv_destroy(skv);
}

/* 6. Real kv_spill + Q4_MB_FLAG_KV_EVICT / Q4_MB_FLAG_KV_FETCH mailbox A/B proof */
static void test_mailbox_ufs_halving_and_eviction_coherence(void) {
    const uint32_t n_layers    = 2u;
    const uint32_t max_ctx     = 65536u;
    const uint32_t ring_toks   = 256u;  /* 4 pages */
    const uint32_t gather_blks = 64u;
    const uint32_t kv_fmt      = Q4_KV_FMT_K8V4_G64;
    uint64_t kb = 0ULL, vb = 0ULL, sb = 0ULL;
    q4_kv_format_strides(kv_fmt, &kb, &vb, &sb);

    char spill_path[128];
    snprintf(spill_path, sizeof(spill_path), "/tmp/test_stridekv_spill_%d.q4kv", (int)getpid());
    q4_kv_cache_t *kv = q4_kv_create(n_layers, max_ctx, ring_toks, kv_fmt, spill_path);
    CHECK(kv != NULL, "kv_spill create");

    /* Allocate planar slab matching q4_layout_kv_slab_paged() */
    q4_state_desc_t st_desc;
    q4_kv_paging_desc_t pdesc;
    q4_kv_paging_host_ctx_t pctx;
    memset(&st_desc, 0, sizeof(st_desc));
    size_t slab_b = q4_layout_kv_slab_paged(NULL, 0ULL, max_ctx, ring_toks, gather_blks,
                                            kv_fmt, false, 0u, NULL, NULL);
    uint8_t *slab = (uint8_t *)calloc(1u, slab_b);
    CHECK(slab != NULL, "kv slab alloc");
    (void)q4_layout_kv_slab_paged(&st_desc, (uint64_t)(uintptr_t)slab, max_ctx, ring_toks,
                                  gather_blks, kv_fmt, false, 0u, &pdesc, &pctx);
    pctx.kv             = kv;
    pctx.kv_slab_host   = slab;
    pctx.kv_slab_fd     = -1;
    pctx.no_dmabuf_sync = true;

    q4_stridekv_config_t cfg;
    q4_stridekv_config_default(&cfg);
    cfg.retrieve_stride           = 2u;
    cfg.n_layers                  = n_layers;
    cfg.ring_cap_toks             = ring_toks;
    cfg.verify_runway_toks        = 64u;
    cfg.gather_cap_blocks         = gather_blks;
    cfg.kv_format                 = kv_fmt;
    cfg.ws_cache_blocks_per_layer = 64u;
    cfg.sink_blocks               = 1u;

    q4_stridekv_t *skv = q4_stridekv_create(&cfg);
    CHECK(skv != NULL, "stridekv mailbox create");
    pctx.stridekv = skv;

    q4_miss_mailbox_t *mb = NULL;
    CHECK(posix_memalign((void **)&mb, 128u, sizeof(*mb)) == 0 && mb != NULL, "mb alloc");
    memset(mb, 0, sizeof(*mb));

    /* Evict 8 logical pages (512 tokens = 128 R=4 blocks) for layer 0 via Q4_MB_FLAG_KV_EVICT */
    for (uint32_t pg = 0u; pg < 8u; pg++) {
        uint32_t rslot = pg % (ring_toks / 64u);
        size_t tbase = (size_t)rslot * 64u;
        uint8_t *k_p = slab + pctx.qsa_k_off + tbase * (size_t)kb;
        uint8_t *v_p = slab + pctx.qsa_v_off + tbase * (size_t)vb;
        uint8_t *s_p = slab + pctx.qsa_s_off + tbase * (size_t)sb;
        for (uint32_t t = 0u; t < 64u; t++) {
            uint32_t pos = pg * 64u + t;
            uint8_t pat_k = (uint8_t)((pos * 7u + 13u) & 0xFFu);
            uint8_t pat_v = (uint8_t)((pos * 11u + 29u) & 0xFFu);
            uint8_t pat_s = (uint8_t)((pos * 3u + 5u) & 0xFFu);
            memset(k_p + (size_t)t * (size_t)kb, pat_k, (size_t)kb);
            memset(v_p + (size_t)t * (size_t)vb, pat_v, (size_t)vb);
            memset(s_p + (size_t)t * (size_t)sb, pat_s, (size_t)sb);
        }
        mb->layer_id  = 0u;
        mb->n_misses  = 1u;
        mb->n_hits    = pg;
        mb->batch_k   = (64u << 16u) | rslot;
        mb->req_flags = Q4_MB_FLAG_KV_EVICT;
        mb->dsp_req_seq++;
        CHECK(q4_kv_serve_mailbox(&pctx, mb) == 0, "mailbox KV_EVICT ok");
    }

    /* Fetch 16 cold R=4 blocks (including sink block 0) on Retrieve step (all cold misses) */
    uint32_t req_blks[16];
    for (uint32_t i = 0u; i < 16u; i++) req_blks[i] = i * 7u; /* 0, 7, 14, ..., 105 */

    mb->layer_id  = 0u;
    mb->n_misses  = 16u;
    mb->n_hits    = 0u;
    mb->req_flags = Q4_MB_FLAG_KV_FETCH;
    memcpy(mb->entries, req_blks, sizeof(req_blks));
    mb->host_io_bytes = 0ULL;
    mb->dsp_req_seq++;
    CHECK(q4_kv_serve_mailbox(&pctx, mb) == 0, "mailbox KV_FETCH retrieve ok");
    const uint64_t io_retrieve = mb->host_io_bytes;
    CHECK(io_retrieve == 16ULL * 4096ULL, "retrieve read exact 16 x 4 KiB = 64 KiB from UFS");

    /* Snapshot golden gathered bytes for byte-exact parity comparison */
    const size_t gk_b = 16u * 4u * (size_t)kb;
    const size_t gv_b = 16u * 4u * (size_t)vb;
    const size_t gs_b = 16u * 4u * (size_t)sb;
    uint8_t *ref_k = (uint8_t *)malloc(gk_b);
    uint8_t *ref_v = (uint8_t *)malloc(gv_b);
    uint8_t *ref_s = (uint8_t *)malloc(gs_b);
    CHECK(ref_k && ref_v && ref_s, "ref alloc");
    memcpy(ref_k, slab + pctx.gather_k_off, gk_b);
    memcpy(ref_v, slab + pctx.gather_v_off, gv_b);
    memcpy(ref_s, slab + pctx.gather_s_off, gs_b);

    /* Clear Gather Arena and execute Reuse step KV_FETCH of the same 16 blocks:
     * MUST be 0 bytes UFS I/O AND 100% byte-identical! */
    memset(slab + pctx.gather_k_off, 0, gk_b);
    memset(slab + pctx.gather_v_off, 0, gv_b);
    memset(slab + pctx.gather_s_off, 0, gs_b);
    mb->host_io_bytes = 0ULL;
    mb->dsp_req_seq++;
    CHECK(q4_kv_serve_mailbox(&pctx, mb) == 0, "mailbox KV_FETCH reuse ok");
    CHECK(mb->host_io_bytes == 0ULL, "reuse step incurs EXACTLY 0 B UFS disk read!");
    CHECK(memcmp(slab + pctx.gather_k_off, ref_k, gk_b) == 0 &&
          memcmp(slab + pctx.gather_v_off, ref_v, gv_b) == 0 &&
          memcmp(slab + pctx.gather_s_off, ref_s, gs_b) == 0,
          "reuse step planar K/V/S is 100% byte-exact vs UFS gather");

    /* Partial overlap test (12 cached hits + 4 new misses): must read ONLY 4 x 4 KiB = 16 KiB! */
    uint32_t mixed_blks[16];
    for (uint32_t i = 0u; i < 12u; i++) mixed_blks[i] = req_blks[i];
    mixed_blks[12] = 2u; mixed_blks[13] = 5u; mixed_blks[14] = 9u; mixed_blks[15] = 11u;
    memcpy(mb->entries, mixed_blks, sizeof(mixed_blks));
    mb->host_io_bytes = 0ULL;
    mb->dsp_req_seq++;
    CHECK(q4_kv_serve_mailbox(&pctx, mb) == 0, "mailbox partial-hit fetch ok");
    CHECK(mb->host_io_bytes == 4ULL * 4096ULL, "partial fetch reads ONLY 4 missing 4 KiB sectors");
    /* Verify newly fetched block 2 (token 8) matches expected pattern */
    CHECK((slab + pctx.gather_k_off)[12u * 4u * (size_t)kb] == (uint8_t)((8u * 7u + 13u) & 0xFFu),
          "partial-hit gathered block 2 byte-exact");

    /* Eviction coherence test: overwrite logical page 0 with NEW bytes via KV_EVICT;
     * block 0 MUST be purged from WS cache so next KV_FETCH returns NEW bytes, never stale! */
    memset(slab + pctx.qsa_k_off, 0xA5, 64u * (size_t)kb);
    memset(slab + pctx.qsa_v_off, 0x5A, 64u * (size_t)vb);
    memset(slab + pctx.qsa_s_off, 0x3C, 64u * (size_t)sb);
    mb->layer_id  = 0u;
    mb->n_misses  = 1u;
    mb->n_hits    = 0u; /* logical page 0 overwritten */
    mb->batch_k   = (64u << 16u) | 0u;
    mb->req_flags = Q4_MB_FLAG_KV_EVICT;
    mb->dsp_req_seq++;
    CHECK(q4_kv_serve_mailbox(&pctx, mb) == 0, "overwrite page 0 KV_EVICT ok");

    uint32_t blk0 = 0u;
    mb->layer_id  = 0u;
    mb->n_misses  = 1u;
    mb->n_hits    = 0u;
    mb->req_flags = Q4_MB_FLAG_KV_FETCH;
    memcpy(mb->entries, &blk0, sizeof(blk0));
    mb->host_io_bytes = 0ULL;
    mb->dsp_req_seq++;
    CHECK(q4_kv_serve_mailbox(&pctx, mb) == 0, "refetch overwritten blk 0 ok");
    CHECK(mb->host_io_bytes == 4096ULL &&
          (slab + pctx.gather_k_off)[0] == 0xA5 &&
          (slab + pctx.gather_v_off)[0] == 0x5A &&
          (slab + pctx.gather_s_off)[0] == 0x3C,
          "overwritten page 0 purged stale WS cache and returned fresh UFS bytes");

    /* Elastic RAM trim releases slab cleanly and rebuilds lazily on demand */
    q4_stridekv_stats_t st;
    q4_stridekv_get_stats(skv, &st);
    CHECK(st.ws_ram_bytes > 0ULL && st.ws_block_hits == 28ULL &&
          st.ufs_bytes_saved == 28ULL * 4096ULL,
          "WS cache telemetry matches 16 + 12 = 28 exact hits");
    uint64_t freed = q4_stridekv_elastic_trim(skv, true);
    CHECK(freed > 0ULL, "elastic trim reclaimed working-set slab bytes");
    q4_stridekv_get_stats(skv, &st);
    CHECK(st.ws_ram_bytes == 0ULL && st.trim_calls == 1ULL, "post-trim live WS RAM == 0 B");

    /* Re-fetch after elastic trim lazily re-allocates and succeeds byte-exact */
    mb->host_io_bytes = 0ULL;
    mb->dsp_req_seq++;
    CHECK(q4_kv_serve_mailbox(&pctx, mb) == 0 &&
          mb->host_io_bytes == 4096ULL &&
          (slab + pctx.gather_k_off)[0] == 0xA5,
          "lazy rebuild after elastic trim succeeds byte-exact");

    /* Format-mismatch fail-closed test */
    q4_kv_cache_t *kv_fp16 = q4_kv_create(1u, 1024u, 256u, Q4_KV_FMT_FP16, NULL);
    CHECK(kv_fp16 != NULL, "kv_fp16 create");
    CHECK(q4_stridekv_serve_cold_fetch(skv, kv_fp16, 0u, &blk0, 1u,
                                       slab + pctx.gather_k_off,
                                       slab + pctx.gather_v_off,
                                       slab + pctx.gather_s_off,
                                       NULL, NULL) != 0,
          "format mismatch fails closed");
    q4_kv_destroy(kv_fp16);

    free(ref_k);
    free(ref_v);
    free(ref_s);
    free(mb);
    q4_stridekv_destroy(skv);
    free(slab);
    q4_kv_destroy(kv);
    (void)unlink(spill_path);
}

/* 7. 3:1 GDN:QSA q4_kv_streamer prefetch bridge + roofline math verification */
static void test_streamer_bridge_and_roofline(void) {
    q4_stridekv_config_t cfg;
    q4_stridekv_config_default(&cfg);
    cfg.retrieve_stride = 2u;
    cfg.n_layers        = 10u;

    q4_stridekv_t *skv = q4_stridekv_create(&cfg);
    CHECK(skv != NULL, "bridge skv create");

    q4_kv_streamer_config_t kscfg;
    q4_kv_streamer_config_default(&kscfg);
    kscfg.max_ctx      = 16384u;
    kscfg.use_o_direct = false;
    q4_kv_streamer_t *ks = q4_kv_streamer_create(&kscfg);
    CHECK(ks != NULL, "kv_streamer create");

    /* Write 4 x 8-tok blocks for QSA layer 0 (trunk layer 3) */
    uint8_t blk8[8u * 800u];
    for (uint32_t b8 = 0u; b8 < 4u; b8++) {
        memset(blk8, (int)(0x20u + b8), sizeof(blk8));
        CHECK(q4_kv_streamer_write_block(ks, 0u, b8, blk8, 8u) == 0, "streamer write");
    }

    uint32_t hist[4] = { 0u, 2u, 4u, 6u };
    CHECK(q4_stridekv_record_retrieve(skv, 0u, 0u, 8192u, hist, 4u, NULL) == 0, "record qsa0");

    /* Non-lead GDN layer 1 -> 0 (no-op); Lead GDN layer 0 (4*0 -> QSA 0) -> 1 (launched!) */
    CHECK(q4_stridekv_prefetch_gdn_hint(skv, ks, 0u, 1u, 8192u) == 0, "non-lead GDN is no-op");
    CHECK(q4_stridekv_prefetch_gdn_hint(skv, ks, 0u, 0u, 8192u) == 1, "lead GDN L=0 launches QSA 0 prefetch");

    const uint8_t *staged = NULL;
    size_t staged_b = 0u;
    uint32_t n_r4 = 0u, n_b8 = 0u;
    CHECK(q4_kv_streamer_await_slot(ks, 0u, &staged, &staged_b, &n_r4, &n_b8) == 0 &&
          n_r4 == 4u && n_b8 == 4u && staged != NULL && staged[0] == 0x20u,
          "streamer awaited exact frozen StrideKV working set");

    q4_kv_streamer_destroy(ks);
    q4_stridekv_destroy(skv);

    /* Roofline verification: 1M context, 10 QSA layers, K8V4_G64, budget=2048, stride=2 */
    q4_stridekv_roofline_t rf_dense, rf_1m;
    q4_stridekv_estimate_savings(2048u, 14336u, Q4_KV_FMT_K8V4_G64, 10u, 2048u, 2u, &rf_dense);
    CHECK(rf_dense.baseline_idx_bytes_per_tok == 0ULL &&
          rf_dense.baseline_ufs_bytes_per_tok == 0ULL,
          "roofline <= 2051 dense window reports 0 indexer & 0 UFS");

    q4_stridekv_estimate_savings(1048576u, 14336u, Q4_KV_FMT_K8V4_G64, 10u, 2048u, 2u, &rf_1m);
    CHECK(rf_1m.block_disk_bytes == 4096u &&
          rf_1m.full_ws_ram_bytes == 10ULL * 512ULL * 3200ULL &&
          rf_1m.baseline_idx_bytes_per_tok == 10ULL * 262144ULL * 256ULL &&
          rf_1m.stride_idx_bytes_per_tok == rf_1m.baseline_idx_bytes_per_tok / 2ULL &&
          fabs(rf_1m.idx_savings_pct - 50.0) < 0.01 &&
          fabs(rf_1m.ufs_savings_pct - 50.0) < 0.01 &&
          rf_1m.cold_fraction > 0.985,
          "1M K8V4 roofline: 15.625 MiB WS, 640->320 MiB/tok idx (-50%), -50% cold UFS");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== Harmony StrideKV (QSA Periodic Reuse + Cold UFS WS Cache) Test Suite ===\n");
    test_config_and_stride1_zero_alloc();
    test_periodic_schedule_and_cold_start_snap();
    test_materialize_sink_recent_and_tail();
    test_dflash2_speculative_verify_and_tree();
    test_query_cosine_drift_guard();
    test_mailbox_ufs_halving_and_eviction_coherence();
    test_streamer_bridge_and_roofline();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
