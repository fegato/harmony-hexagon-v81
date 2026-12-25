/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * test_allotrope_kv.c - Standalone unit & invariant test suite for
 *                       include/q4_allotrope_kv.h & src/q4_allotrope_kv.c.
 */

#include "q4_allotrope_kv.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                           \
    if (cond) {                                                         \
        g_pass++;                                                       \
    } else {                                                            \
        g_fail++;                                                       \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
    }                                                                   \
} while (0)

static uint32_t lcg_next(uint32_t *state) {
    *state = (*state) * 1664525u + 1013904223u;
    return *state;
}

static float lcg_f32(uint32_t *state, float scale) {
    uint32_t r = lcg_next(state);
    float u = ((float)(int32_t)(r >> 8) / 8388608.0f) - 1.0f;
    return u * scale;
}

static void fill_kv_vec(uint32_t seed, uint32_t kv_dim, float *k_out, float *v_out, float v_bias) {
    uint32_t s = seed;
    for (uint32_t i = 0u; i < kv_dim; i++) {
        /* Realistic RoPE[0..63] outlier band + NoPE[64..255] + per-channel V bias */
        float ks = ((i % 256u) < 64u) ? 4.5f : 1.2f;
        k_out[i] = lcg_f32(&s, ks);
        v_out[i] = lcg_f32(&s, 1.5f) + v_bias * (0.25f + (float)(i & 15u) * 0.05f);
    }
}

/* Direct unified single-pass GQA reference for mathematical verification of Cascade LSE merge. */
static void ref_gqa_direct(const q4_allotrope_kv_t *kv,
                           uint32_t seq_id,
                           uint32_t layer,
                           const float *q_f32,
                           const uint32_t *sel_pos,
                           uint32_t n_sel,
                           uint32_t q_heads,
                           uint32_t kv_heads,
                           uint32_t head_dim,
                           float attn_scale,
                           float *out_f32) {
    const uint32_t seq_len   = q4_allotrope_kv_seq_len(kv, seq_id);
    const uint32_t n_vis     = sel_pos ? n_sel : seq_len;
    const uint32_t gqa_group = q_heads / kv_heads;
    float *scores = (float *)malloc((size_t)(n_vis ? n_vis : 1u) * sizeof(float));
    float k_tmp[Q4_ALLOTROPE_MAX_HEAD_DIM];
    float v_tmp[Q4_ALLOTROPE_MAX_HEAD_DIM];
    if (!scores) return;

    for (uint32_t qh = 0u; qh < q_heads; qh++) {
        const uint32_t kh  = qh / gqa_group;
        const float   *q_h = q_f32 + (size_t)qh * head_dim;
        float         *o_h = out_f32 + (size_t)qh * head_dim;
        memset(o_h, 0, (size_t)head_dim * sizeof(float));
        if (n_vis == 0u) continue;

        float mx = -1e30f;
        for (uint32_t i = 0u; i < n_vis; i++) {
            uint32_t pos = sel_pos ? sel_pos[i] : i;
            (void)q4_allotrope_kv_read_token_head(kv, seq_id, layer, pos, kh, k_tmp, v_tmp, NULL);
            double dot = 0.0;
            for (uint32_t d = 0u; d < head_dim; d++) dot += (double)q_h[d] * (double)k_tmp[d];
            scores[i] = (float)(dot * (double)attn_scale);
            if (scores[i] > mx) mx = scores[i];
        }
        double denom = 0.0;
        for (uint32_t i = 0u; i < n_vis; i++) {
            scores[i] = expf(scores[i] - mx);
            denom += (double)scores[i];
        }
        for (uint32_t i = 0u; i < n_vis; i++) {
            uint32_t pos = sel_pos ? sel_pos[i] : i;
            (void)q4_allotrope_kv_read_token_head(kv, seq_id, layer, pos, kh, k_tmp, v_tmp, NULL);
            float w = (float)((double)scores[i] / denom);
            for (uint32_t d = 0u; d < head_dim; d++) o_h[d] += w * v_tmp[d];
        }
    }
    free(scores);
}

static void test_format_strides_and_dag(void) {
    uint32_t kb = 0u, vb = 0u, sb = 0u;
    CHECK(q4_allotrope_fmt_strides(Q4_ALLO_FMT_K8V4_G64, 2u, 256u, &kb, &vb, &sb) == 0 &&
          kb == 512u && vb == 256u && sb == 32u &&
          q4_allotrope_fmt_bytes_per_tok_layer(Q4_ALLO_FMT_K8V4_G64, 2u, 256u) == 800u,
          "K8V4_G64 = exact 800 B/tok/L (K=512 + V=256 + S=32)");
    CHECK(q4_allotrope_fmt_strides(Q4_ALLO_FMT_INT8_SYM, 2u, 256u, &kb, &vb, &sb) == 0 &&
          kb == 512u && vb == 512u && sb == 32u &&
          q4_allotrope_fmt_bytes_per_tok_layer(Q4_ALLO_FMT_INT8_SYM, 2u, 256u) == 1056u,
          "INT8_SYM = exact 1,056 B/tok/L");
    CHECK(q4_allotrope_fmt_strides(Q4_ALLO_FMT_FP16, 2u, 256u, &kb, &vb, &sb) == 0 &&
          kb == 1024u && vb == 1024u && sb == 0u &&
          q4_allotrope_fmt_bytes_per_tok_layer(Q4_ALLO_FMT_FP16, 2u, 256u) == 2048u,
          "FP16 = exact 2,048 B/tok/L");
    CHECK(q4_allotrope_fmt_strides(Q4_ALLO_FMT_K4V4_G64, 2u, 256u, &kb, &vb, &sb) == 0 &&
          kb == 256u && vb == 256u && sb == 32u &&
          q4_allotrope_fmt_bytes_per_tok_layer(Q4_ALLO_FMT_K4V4_G64, 2u, 256u) == 544u,
          "K4V4_G64 = exact 544 B/tok/L");

    /* 10L QSA per-16-tok page bytes */
    CHECK(q4_allotrope_fmt_page_bytes(Q4_ALLO_FMT_K8V4_G64, 10u, 16u, 2u, 256u) == 128000ULL &&
          q4_allotrope_fmt_page_bytes(Q4_ALLO_FMT_FP16, 10u, 16u, 2u, 256u) == 327680ULL &&
          q4_allotrope_fmt_page_bytes(Q4_ALLO_FMT_K8V4_G64, 10u, 64u, 2u, 256u) == 512000ULL &&
          q4_allotrope_fmt_page_bytes(Q4_ALLO_FMT_FP16, 10u, 64u, 2u, 256u) == 1310720ULL,
          "10L QSA 16-tok (125/320 KiB) & 64-tok (500 KiB / 1.25 MiB) exact page sizes");

    /* One-way precision DAG (Allotrope §5.1) */
    CHECK(q4_allotrope_dag_can_convert(Q4_ALLO_FMT_FP16, Q4_ALLO_FMT_K8V4_G64) &&
          q4_allotrope_dag_can_convert(Q4_ALLO_FMT_FP16, Q4_ALLO_FMT_INT8_SYM) &&
          q4_allotrope_dag_can_convert(Q4_ALLO_FMT_INT8_SYM, Q4_ALLO_FMT_K8V4_G64) &&
          q4_allotrope_dag_can_convert(Q4_ALLO_FMT_K8V4_G64, Q4_ALLO_FMT_K4V4_G64) &&
          !q4_allotrope_dag_can_convert(Q4_ALLO_FMT_K8V4_G64, Q4_ALLO_FMT_FP16) &&
          !q4_allotrope_dag_can_convert(Q4_ALLO_FMT_K4V4_G64, Q4_ALLO_FMT_INT8_SYM),
          "Allotrope §5.1 monotonic precision DAG forbids upward lossy promotion");
}

static void test_harmony_budget_tiers_and_slab_selector(void) {
    /* Harmony 8 GB (36.3 MiB -> >=4K), 12 GB (70.0 MiB -> >=8K), 16 GB (137.5 MiB -> >=16K) */
    q4_allotrope_budget_plan_t p4k, p8k, p16k;
    const uint64_t b_4k  = (uint64_t)(36.3 * 1048576.0);
    const uint64_t b_8k  = (uint64_t)(70.0 * 1048576.0);
    const uint64_t b_16k = (uint64_t)(137.5 * 1048576.0);

    CHECK(q4_allotrope_plan_budget(b_4k, 10u, 16u, 2u, 256u,
                                   Q4_ALLO_FMT_K8V4_G64, Q4_ALLO_FMT_FP16,
                                   10u, 0ULL, 4096u, &p4k) == 0 &&
          p4k.total_bytes <= b_4k && p4k.max_logical_tokens >= 4096u &&
          p4k.native_bytes == 10ULL * 327680ULL && p4k.capacity_gain_vs_fp16 > 2.2,
          "8 GB tier (36.3 MiB): 10L QSA holds >=4K ctx + 10 FP16 sink/recent pages (3.125 MiB, >2.2x FP16 cap)");

    CHECK(q4_allotrope_plan_budget(b_8k, 10u, 16u, 2u, 256u,
                                   Q4_ALLO_FMT_K8V4_G64, Q4_ALLO_FMT_FP16,
                                   20u, 0ULL, 4096u, &p8k) == 0 &&
          p8k.total_bytes <= b_8k && p8k.max_logical_tokens >= 8192u &&
          p8k.capacity_gain_vs_fp16 > 2.2,
          "12 GB tier (70.0 MiB): 10L QSA holds >=8K ctx + 20 FP16 sink/recent pages (6.25 MiB)");

    CHECK(q4_allotrope_plan_budget(b_16k, 10u, 16u, 2u, 256u,
                                   Q4_ALLO_FMT_K8V4_G64, Q4_ALLO_FMT_FP16,
                                   36u, 0ULL, 4096u, &p16k) == 0 &&
          p16k.total_bytes <= b_16k && p16k.max_logical_tokens >= 16384u &&
          p16k.capacity_gain_vs_fp16 > 2.2,
          "16 GB tier (137.5 MiB): 10L QSA holds >=16K ctx + 36 FP16 sink/recent pages (11.25 MiB)");

    /* Fail-closed insufficient budget & inverted precision formats */
    q4_allotrope_budget_plan_t pbad;
    CHECK(q4_allotrope_plan_budget(1024u, 10u, 16u, 2u, 256u,
                                   Q4_ALLO_FMT_K8V4_G64, Q4_ALLO_FMT_FP16,
                                   1u, 0ULL, 4096u, &pbad) == -1 &&
          q4_allotrope_plan_budget(b_8k, 10u, 16u, 2u, 256u,
                                   Q4_ALLO_FMT_FP16, Q4_ALLO_FMT_K8V4_G64,
                                   4u, 0ULL, 4096u, &pbad) == -1,
          "Budget planner fails closed on tiny budget and inverted backing/native precision");

    /* Allotrope §5.2 Eq. (2)-(3) optimal slab size selector W(S*) */
    uint64_t pgs[2] = { 128000ULL, 327680ULL }; /* 10L K8V4 & FP16 16-tok pages */
    uint64_t waste = 0ULL;
    uint64_t s_star = q4_allotrope_select_slab_size(b_16k, pgs, 2u, 4096ULL, &waste);
    CHECK(s_star >= 327680ULL && s_star <= b_16k && (s_star % 4096ULL) == 0ULL &&
          (double)waste / (double)b_16k < 0.05,
          "Allotrope §5.2 Eq.(2)-(3) slab selector achieves <5% bounded worst-case waste on 137.5 MiB pool");
}

static void test_sink_recent_lifecycle_and_fair_multi_seq(void) {
    q4_allotrope_config_t cfg;
    q4_allotrope_config_default(&cfg);
    cfg.n_layers                       = 2u;
    cfg.page_tokens                    = 16u;
    cfg.max_seqs                       = 4u;
    cfg.backing_fmt                    = Q4_ALLO_FMT_K8V4_G64;
    cfg.native_fmt                     = Q4_ALLO_FMT_FP16;
    cfg.num_native_slots               = 8u; /* 2 seqs * (1 sink + 2 recent) + 1 runway = 7 <= 8 */
    cfg.budget_bytes                   = 0ULL;
    cfg.max_logical_pages              = 48u;
    cfg.policy.sink_pages_per_seq      = 1u;
    cfg.policy.recent_tokens_per_seq   = 32u; /* 2 pages */
    cfg.policy.attn_hot_pages_per_seq  = 0u;
    cfg.policy.spec_runway_slots       = 1u;
    cfg.policy.fair_interleave         = true;

    q4_allotrope_kv_t *kv = q4_allotrope_kv_create(&cfg);
    CHECK(kv != NULL, "Allotrope KV pool created cleanly (single zero-malloc arena)");
    if (!kv) return;

    /* Set calibrated per-channel V-center */
    float vc[512];
    for (uint32_t i = 0u; i < 512u; i++) vc[i] = 2.0f * (0.25f + (float)(i & 15u) * 0.05f);
    CHECK(q4_allotrope_kv_set_v_center(kv, 0u, vc) == 0 &&
          q4_allotrope_kv_set_v_center(kv, 1u, vc) == 0,
          "v_center calibrated on QSA layers");

    uint32_t s0 = 99u, s1 = 99u;
    CHECK(q4_allotrope_kv_seq_alloc(kv, &s0) == 0 && q4_allotrope_kv_seq_alloc(kv, &s1) == 0 &&
          s0 != s1,
          "Allocated 2 concurrent multi-agent sequences");

    float k_in[512], v_in[512];
    /* Write 6 pages (96 tokens) to seq 0, and 4 pages (64 tokens) to seq 1 */
    for (uint32_t pos = 0u; pos < 96u; pos++) {
        fill_kv_vec(1000u + pos * 17u, 512u, k_in, v_in, 2.0f);
        for (uint32_t l = 0u; l < 2u; l++) {
            CHECK(q4_allotrope_kv_write_token(kv, s0, l, pos, k_in, v_in) == 0,
                  "write_token s0 succeeds");
        }
    }
    for (uint32_t pos = 0u; pos < 64u; pos++) {
        fill_kv_vec(5000u + pos * 13u, 512u, k_in, v_in, 2.0f);
        for (uint32_t l = 0u; l < 2u; l++) {
            CHECK(q4_allotrope_kv_write_token(kv, s1, l, pos, k_in, v_in) == 0,
                  "write_token s1 succeeds");
        }
    }
    (void)q4_allotrope_kv_policy_rebalance(kv);

    /* Sink page 0 of BOTH seq 0 and seq 1 MUST remain in native FP16! */
    uint32_t b0_sink = q4_allotrope_kv_seq_block_id(kv, s0, 0u);
    uint32_t b1_sink = q4_allotrope_kv_seq_block_id(kv, s1, 0u);
    uint32_t b0_mid  = q4_allotrope_kv_seq_block_id(kv, s0, 2u);
    uint32_t b0_tip  = q4_allotrope_kv_seq_block_id(kv, s0, 5u);
    uint32_t b1_tip  = q4_allotrope_kv_seq_block_id(kv, s1, 3u);

    uint32_t n_blks = 0u;
    const int32_t *slot_tbl = q4_allotrope_kv_native_slot_table(kv, &n_blks);
    CHECK(slot_tbl != NULL && n_blks == 48u &&
          slot_tbl[b0_sink] >= 0 && slot_tbl[b1_sink] >= 0 &&
          slot_tbl[b0_tip] >= 0 && slot_tbl[b1_tip] >= 0 &&
          slot_tbl[b0_mid] == Q4_ALLOTROPE_INVALID_SLOT,
          "Fair multi-seq policy retains sink+tip of BOTH seqs in FP16 while demoting middle page in O(1)");

    /* Explicit upward promotion of demoted middle page MUST fail (one-way DAG invariant) */
    CHECK(q4_allotrope_kv_convert_block(kv, b0_mid, Q4_ALLO_FMT_FP16) == -1 &&
          q4_allotrope_kv_convert_block(kv, b0_mid, Q4_ALLO_FMT_K8V4_G64) == 0,
          "One-way DAG blocks upward promotion of demoted page");

    /* Check numerical accuracy: sink & tip have FP16 precision (<5e-3), middle reads K8V4 backing cleanly */
    float k_got[256], v_got[256];
    bool used_nat = false;
    fill_kv_vec(1000u + 3u * 17u, 512u, k_in, v_in, 2.0f);
    CHECK(q4_allotrope_kv_read_token_head(kv, s0, 0u, 3u, 0u, k_got, v_got, &used_nat) == 0 && used_nat,
          "Sink token served from native FP16 sidecar");
    float max_err_nat = 0.0f;
    for (uint32_t d = 0u; d < 256u; d++) {
        float ek = fabsf(k_got[d] - k_in[d]);
        float ev = fabsf(v_got[d] - v_in[d]);
        if (ek > max_err_nat) max_err_nat = ek;
        if (ev > max_err_nat) max_err_nat = ev;
    }
    CHECK(max_err_nat < 5e-3f, "Native FP16 sink token error < 5e-3");

    /* Composable Mixed-Precision GQA Attention + Cascade LSE Merge parity vs direct single-pass */
    float q_f32[16 * 256];
    uint32_t qs = 0xCAFE1234u;
    for (uint32_t i = 0u; i < 16u * 256u; i++) q_f32[i] = lcg_f32(&qs, 0.5f);

    float out_allo[16 * 256], out_ref[16 * 256];
    q4_allotrope_attn_stats_t astats;
    CHECK(q4_allotrope_kv_attend_gqa(kv, s0, 0u, q_f32, NULL, 0u, 16u, 0.0625f, out_allo, &astats) == 0 &&
          astats.total_tokens == 96u && astats.native_tokens > 0u && astats.backing_tokens > 0u,
          "Composable Mixed-Attention ran across BOTH native FP16 and K8V4 backing partitions");

    ref_gqa_direct(kv, s0, 0u, q_f32, NULL, 0u, 16u, 2u, 256u, 0.0625f, out_ref);
    float max_attn_diff = 0.0f;
    for (uint32_t i = 0u; i < 16u * 256u; i++) {
        float diff = fabsf(out_allo[i] - out_ref[i]);
        if (diff > max_attn_diff) max_attn_diff = diff;
    }
    CHECK(max_attn_diff < 1e-5f,
          "Cascade LSE Merge (Eq. 4) matches exact direct single-pass GQA within <1e-5");

    /* QSA R=4 sparse selected positions attention parity */
    uint32_t sel[12] = { 0u, 1u, 2u, 3u, 32u, 33u, 34u, 35u, 92u, 93u, 94u, 95u };
    CHECK(q4_allotrope_kv_attend_gqa(kv, s0, 0u, q_f32, sel, 12u, 16u, 0.0625f, out_allo, &astats) == 0 &&
          astats.total_tokens == 12u && astats.native_tokens == 8u && astats.backing_tokens == 4u,
          "Sparse R=4 QSA selected gather blends sink(4)+tip(4) FP16 with mid(4) K8V4");
    ref_gqa_direct(kv, s0, 0u, q_f32, sel, 12u, 16u, 2u, 256u, 0.0625f, out_ref);
    float max_sparse_diff = 0.0f;
    for (uint32_t i = 0u; i < 16u * 256u; i++) {
        float diff = fabsf(out_allo[i] - out_ref[i]);
        if (diff > max_sparse_diff) max_sparse_diff = diff;
    }
    CHECK(max_sparse_diff < 1e-5f, "Sparse R=4 Cascade LSE Merge parity <1e-5");

    /* Free both sequences -> 0 leaked logical blocks & 0 leaked native slots! */
    CHECK(q4_allotrope_kv_seq_free(kv, s0) == 0 && q4_allotrope_kv_seq_free(kv, s1) == 0,
          "Freed both sequences cleanly");
    q4_allotrope_stats_t st;
    q4_allotrope_kv_get_stats(kv, &st);
    CHECK(st.used_logical_pages == 0u && st.used_native_slots == 0u && st.active_seqs == 0u,
          "Zero leaked logical blocks or native slots after seq_free");

    q4_allotrope_kv_destroy(kv);
}

static void test_dflash2_rollback_remap_and_crc32_snapshot(void) {
    q4_allotrope_config_t cfg;
    q4_allotrope_config_default(&cfg);
    cfg.n_layers                      = 2u;
    cfg.page_tokens                   = 16u;
    cfg.max_seqs                      = 2u;
    cfg.num_native_slots              = 5u;
    cfg.budget_bytes                  = 0ULL;
    cfg.max_logical_pages             = 24u;
    cfg.policy.sink_pages_per_seq     = 1u;
    cfg.policy.recent_tokens_per_seq  = 32u;
    cfg.policy.spec_runway_slots      = 1u;

    q4_allotrope_kv_t *kv = q4_allotrope_kv_create(&cfg);
    CHECK(kv != NULL, "Created pool for DFlash2 rollback & snapshot tests");
    if (!kv) return;

    uint32_t s0 = 0u;
    CHECK(q4_allotrope_kv_seq_alloc(kv, &s0) == 0, "Allocated seq 0");

    float k_in[512], v_in[512];
    /* Prefill 45 tokens (pages 0, 1, and partial page 2 [0..12]) */
    for (uint32_t pos = 0u; pos < 45u; pos++) {
        fill_kv_vec(200u + pos * 7u, 512u, k_in, v_in, 0.5f);
        for (uint32_t l = 0u; l < 2u; l++) {
            (void)q4_allotrope_kv_write_token(kv, s0, l, pos, k_in, v_in);
        }
    }
    (void)q4_allotrope_kv_policy_rebalance(kv);

    q4_allotrope_stats_t st_before;
    q4_allotrope_kv_get_stats(kv, &st_before);
    const size_t snap_sz_pre = q4_allotrope_kv_snapshot_size(kv, s0, true);
    uint8_t *snap_pre = (uint8_t *)malloc(snap_sz_pre);
    uint8_t *snap_post = (uint8_t *)malloc(snap_sz_pre);
    size_t w_pre = 0u, w_post = 0u;
    CHECK(snap_pre && snap_post &&
          q4_allotrope_kv_snapshot_save(kv, s0, true, snap_pre, snap_sz_pre, &w_pre) == 0 &&
          w_pre == snap_sz_pre,
          "Pre-spec CRC32 snapshot saved");

    /* Begin DFlash2 K=8 speculative verify spanning page boundary (pos 45..52 -> allocates page 3!) */
    CHECK(q4_allotrope_kv_begin_spec(kv, s0) == 0 &&
          q4_allotrope_kv_begin_spec(kv, s0) == -1,
          "begin_spec succeeds once and rejects nested spec");

    for (uint32_t pos = 45u; pos < 53u; pos++) {
        fill_kv_vec(9000u + pos * 31u, 512u, k_in, v_in, -1.0f);
        for (uint32_t l = 0u; l < 2u; l++) {
            CHECK(q4_allotrope_kv_write_token(kv, s0, l, pos, k_in, v_in) == 0,
                  "Speculative write across page boundary succeeds");
        }
    }
    CHECK(q4_allotrope_kv_seq_len(kv, s0) == 53u && q4_allotrope_kv_seq_page_count(kv, s0) == 4u,
          "Speculative writes extended seq_len to 53 (4 pages)");

    /* Full rollback -> MUST be 0-byte-diff identical to pre-spec snapshot! */
    CHECK(q4_allotrope_kv_rollback_spec(kv, s0) == 0, "rollback_spec succeeded");
    q4_allotrope_stats_t st_after_rb;
    q4_allotrope_kv_get_stats(kv, &st_after_rb);
    CHECK(q4_allotrope_kv_seq_len(kv, s0) == 45u &&
          q4_allotrope_kv_seq_page_count(kv, s0) == 3u &&
          st_after_rb.used_logical_pages == st_before.used_logical_pages &&
          st_after_rb.used_native_slots == st_before.used_native_slots &&
          st_after_rb.spec_rollbacks == 1ULL,
          "rollback_spec restored exact seq_len, page count, logical & native slot counts");

    CHECK(q4_allotrope_kv_snapshot_save(kv, s0, true, snap_post, snap_sz_pre, &w_post) == 0 &&
          w_post == w_pre && memcmp(snap_pre, snap_post, w_pre) == 0,
          "DFlash2 rollback is 0-BYTE-DIFF bit-exact against pre-spec snapshot");

    /* Partial commit (write 8 speculative tokens, keep 5 -> seq_len=50, 4 pages) + Astra-Tree remap */
    CHECK(q4_allotrope_kv_begin_spec(kv, s0) == 0, "begin_spec #2 succeeded");
    for (uint32_t pos = 45u; pos < 53u; pos++) {
        fill_kv_vec(7000u + pos * 19u, 512u, k_in, v_in, 0.25f);
        for (uint32_t l = 0u; l < 2u; l++) {
            (void)q4_allotrope_kv_write_token(kv, s0, l, pos, k_in, v_in);
        }
    }
    /* Remap winning Astra-Tree branch token 51 -> 47 before committing n_keep=5 */
    CHECK(q4_allotrope_kv_remap_token(kv, s0, 47u, 51u) == 0 &&
          q4_allotrope_kv_commit_spec(kv, s0, 5u) == 0 &&
          q4_allotrope_kv_seq_len(kv, s0) == 50u,
          "Astra-Tree remap_token + partial commit_spec(5) succeeded");

    float k_chk[256], v_chk[256];
    fill_kv_vec(7000u + 51u * 19u, 512u, k_in, v_in, 0.25f);
    CHECK(q4_allotrope_kv_read_token_head(kv, s0, 0u, 47u, 0u, k_chk, v_chk, NULL) == 0 &&
          fabsf(k_chk[0] - k_in[0]) < 5e-2f,
          "Remapped Astra-Tree token preserved at dst_pos=47 after commit_spec");

    /* Snapshot save/load roundtrip into seq 1 + fail-closed corrupt/truncated rejection */
    uint32_t s1 = 0u;
    CHECK(q4_allotrope_kv_seq_alloc(kv, &s1) == 0, "Allocated seq 1 for snapshot restore");
    CHECK(q4_allotrope_kv_snapshot_load(kv, s1, snap_pre, w_pre) == 0 &&
          q4_allotrope_kv_seq_len(kv, s1) == 45u,
          "Snapshot load restored seq 1 cleanly (seq_len=45)");

    /* Corrupt 1 bit in payload & header -> MUST fail closed without mutating seq 1! */
    snap_pre[w_pre - 1u] ^= 0x01u;
    CHECK(q4_allotrope_kv_snapshot_load(kv, s1, snap_pre, w_pre) == -1 &&
          q4_allotrope_kv_seq_len(kv, s1) == 45u,
          "1-bit payload corruption rejected fail-closed without mutating live seq");
    snap_pre[w_pre - 1u] ^= 0x01u;
    snap_pre[8] ^= 0x01u;
    CHECK(q4_allotrope_kv_snapshot_load(kv, s1, snap_pre, w_pre) == -1 &&
          q4_allotrope_kv_snapshot_load(kv, s1, snap_pre, 32u) == -1 &&
          q4_allotrope_kv_seq_len(kv, s1) == 45u,
          "Header corruption & truncated snapshot rejected fail-closed");

    /* NaN/Inf input sanitization check (BUG-6 safety) */
    float k_nan[512], v_nan[512];
    for (uint32_t i = 0u; i < 512u; i++) {
        k_nan[i] = (i == 0u) ? (float)NAN : ((i == 1u) ? (float)INFINITY : 0.5f);
        v_nan[i] = (i == 0u) ? (float)-INFINITY : 0.25f;
    }
    CHECK(q4_allotrope_kv_write_token(kv, s1, 0u, 45u, k_nan, v_nan) == 0 &&
          q4_allotrope_kv_read_token_head(kv, s1, 0u, 45u, 0u, k_chk, v_chk, NULL) == 0 &&
          isfinite(k_chk[0]) && isfinite(k_chk[1]) && isfinite(v_chk[0]),
          "NaN/Inf KV inputs sanitized cleanly without UB lrintf(NaN)");

    free(snap_pre);
    free(snap_post);
    q4_allotrope_kv_destroy(kv);
}

static void test_q8_sidecar_k4v4_optin_and_zero_sidecar_mode(void) {
    /* 1. INT8_SYM (Q8) native sidecar + K4V4_G64 opt-in backing + observe_attn hot retention */
    q4_allotrope_config_t cfg;
    q4_allotrope_config_default(&cfg);
    cfg.n_layers                      = 2u;
    cfg.page_tokens                   = 16u;
    cfg.max_seqs                      = 2u;
    cfg.backing_fmt                   = Q4_ALLO_FMT_K4V4_G64;
    cfg.native_fmt                    = Q4_ALLO_FMT_INT8_SYM;
    cfg.num_native_slots              = 4u;
    cfg.budget_bytes                  = 0ULL;
    cfg.max_logical_pages             = 16u;
    cfg.policy.sink_pages_per_seq     = 1u;
    cfg.policy.recent_tokens_per_seq  = 16u;
    cfg.policy.attn_hot_pages_per_seq = 1u;
    cfg.policy.spec_runway_slots      = 1u;

    q4_allotrope_kv_t *kv = q4_allotrope_kv_create(&cfg);
    CHECK(kv != NULL, "Created K4V4 backing + INT8_SYM (Q8) native sidecar pool");
    if (kv) {
        uint32_t s0 = 0u;
        CHECK(q4_allotrope_kv_seq_alloc(kv, &s0) == 0, "Allocated seq 0 in Q8/K4V4 pool");
        float k_in[512], v_in[512];
        /* Write pages 0..2 (48 tokens), observe high attention on page 1 BEFORE page 3 evicts! */
        for (uint32_t pos = 0u; pos < 48u; pos++) {
            fill_kv_vec(300u + pos * 11u, 512u, k_in, v_in, 0.3f);
            for (uint32_t l = 0u; l < 2u; l++) {
                (void)q4_allotrope_kv_write_token(kv, s0, l, pos, k_in, v_in);
            }
        }
        float scores3[3] = { 0.8f, 0.95f, 0.02f };
        CHECK(q4_allotrope_kv_observe_attn(kv, s0, scores3, 3u) == 0, "observe_attn accepted before page 3");
        for (uint32_t pos = 48u; pos < 64u; pos++) {
            fill_kv_vec(300u + pos * 11u, 512u, k_in, v_in, 0.3f);
            for (uint32_t l = 0u; l < 2u; l++) {
                (void)q4_allotrope_kv_write_token(kv, s0, l, pos, k_in, v_in);
            }
        }
        float scores4[4] = { 0.8f, 0.95f, 0.02f, 0.5f };
        CHECK(q4_allotrope_kv_observe_attn(kv, s0, scores4, 4u) == 0, "observe_attn updated after page 3");
        (void)q4_allotrope_kv_policy_rebalance(kv);
        const int32_t *stbl = q4_allotrope_kv_native_slot_table(kv, NULL);
        CHECK(stbl[q4_allotrope_kv_seq_block_id(kv, s0, 0u)] >= 0 &&
              stbl[q4_allotrope_kv_seq_block_id(kv, s0, 1u)] >= 0 &&
              stbl[q4_allotrope_kv_seq_block_id(kv, s0, 2u)] == Q4_ALLOTROPE_INVALID_SLOT &&
              stbl[q4_allotrope_kv_seq_block_id(kv, s0, 3u)] >= 0,
              "Q8 sidecar keeps sink + attn-hot page 1 + tip while demoting cold page 2 to K4V4");

        /* Compare K4V4 backing vs Q8 native read accuracy on page 1 */
        float k_nat[256], v_nat[256], k_bak[256], v_bak[256];
        bool used_nat = false;
        fill_kv_vec(300u + 16u * 11u, 512u, k_in, v_in, 0.3f);
        CHECK(q4_allotrope_kv_read_token_head(kv, s0, 0u, 16u, 0u, k_nat, v_nat, &used_nat) == 0 && used_nat &&
              q4_allotrope_kv_read_backing_head(kv, s0, 0u, 16u, 0u, k_bak, v_bak) == 0,
              "Read both Q8 native & K4V4 backing cleanly");
        double mse_nat = 0.0, mse_bak = 0.0;
        for (uint32_t d = 0u; d < 256u; d++) {
            double en = (double)k_nat[d] - (double)k_in[d];
            double eb = (double)k_bak[d] - (double)k_in[d];
            mse_nat += en * en;
            mse_bak += eb * eb;
        }
        CHECK(mse_nat < mse_bak * 0.05, "Q8 sidecar reduces K MSE by >20x vs K4V4 backing");

        /* Rewind test */
        CHECK(q4_allotrope_kv_rewind(kv, s0, 20u) == 0 &&
              q4_allotrope_kv_seq_len(kv, s0) == 20u &&
              q4_allotrope_kv_seq_page_count(kv, s0) == 2u,
              "Rewind to 20 tokens shrinks page count to 2");
        q4_allotrope_kv_destroy(kv);
    }

    /* 2. Zero-native-slots mode (num_native_slots = 0, matching vLLM #75099 native_slots: 0) */
    q4_allotrope_config_default(&cfg);
    cfg.n_layers          = 2u;
    cfg.num_native_slots  = 0u;
    cfg.budget_bytes      = 0ULL;
    cfg.max_logical_pages = 8u;
    kv = q4_allotrope_kv_create(&cfg);
    CHECK(kv != NULL, "Created zero-native-slots (backing-only) pool cleanly");
    if (kv) {
        uint32_t s0 = 0u;
        float k_in[512], v_in[512], k_out[256], v_out[256];
        bool used_nat = true;
        fill_kv_vec(42u, 512u, k_in, v_in, 0.0f);
        CHECK(q4_allotrope_kv_seq_alloc(kv, &s0) == 0 &&
              q4_allotrope_kv_write_token(kv, s0, 0u, 0u, k_in, v_in) == 0 &&
              q4_allotrope_kv_read_token_head(kv, s0, 0u, 0u, 0u, k_out, v_out, &used_nat) == 0 &&
              !used_nat,
              "Zero-native-slots pool serves compressed backing cleanly with 0 sidecar bytes");
        q4_allotrope_kv_destroy(kv);
    }
}

static void test_verifier_invariants_budget_oom_and_spec_prefix(void) {
    /* 1. Strict Single-Budget Invariant: arena_bytes <= plan.total_bytes <= cfg.budget_bytes */
    {
        q4_allotrope_config_t cfg;
        q4_allotrope_config_default(&cfg);
        cfg.max_seqs     = 16u;
        cfg.budget_bytes = 36ULL * 1024ULL * 1024ULL;
        q4_allotrope_kv_t *kv16 = q4_allotrope_kv_create(&cfg);
        CHECK(kv16 != NULL, "Created max_seqs=16 pool inside 36 MiB strict budget");
        if (kv16) {
            q4_allotrope_stats_t st;
            q4_allotrope_budget_plan_t pl;
            q4_allotrope_kv_get_stats(kv16, &st);
            q4_allotrope_kv_get_plan(kv16, &pl);
            CHECK(st.arena_bytes <= pl.total_bytes && pl.total_bytes <= cfg.budget_bytes,
                  "max_seqs=16 36 MiB: arena_bytes <= plan.total_bytes <= budget_bytes (0 B overrun)");
            q4_allotrope_kv_destroy(kv16);
        }

        /* Tight budget = exact plan.total_bytes from q4_allotrope_plan_budget() */
        q4_allotrope_budget_plan_t tight_pl;
        CHECK(q4_allotrope_plan_budget(36ULL * 1024ULL * 1024ULL, 10u, 16u, 2u, 256u,
                                       Q4_ALLO_FMT_K8V4_G64, Q4_ALLO_FMT_FP16,
                                       10u, 4096ULL, 4096u, &tight_pl) == 0,
              "Planned tight budget with 4 KiB workspace");
        q4_allotrope_config_default(&cfg);
        cfg.max_seqs        = 4u;
        cfg.budget_bytes    = tight_pl.total_bytes;
        cfg.workspace_bytes = 4096ULL;
        q4_allotrope_kv_t *kv_tight = q4_allotrope_kv_create(&cfg);
        CHECK(kv_tight != NULL, "Created max_seqs=4 pool at tight cfg.budget_bytes == plan.total_bytes");
        if (kv_tight) {
            q4_allotrope_stats_t st;
            q4_allotrope_budget_plan_t pl;
            q4_allotrope_kv_get_stats(kv_tight, &st);
            q4_allotrope_kv_get_plan(kv_tight, &pl);
            CHECK(st.arena_bytes + cfg.workspace_bytes == pl.total_bytes &&
                  pl.total_bytes <= cfg.budget_bytes,
                  "Tight budget: arena_bytes + workspace == plan.total_bytes <= budget_bytes");
            q4_allotrope_kv_destroy(kv_tight);
        }

        /* High-layer high-seq scale test (n_layers=64, max_seqs=16) */
        q4_allotrope_config_default(&cfg);
        cfg.n_layers         = 64u;
        cfg.max_seqs         = 16u;
        cfg.num_native_slots = 2u;
        cfg.budget_bytes     = 32ULL * 1024ULL * 1024ULL;
        q4_allotrope_kv_t *kv64 = q4_allotrope_kv_create(&cfg);
        CHECK(kv64 != NULL, "Created n_layers=64 max_seqs=16 pool inside 32 MiB budget");
        if (kv64) {
            q4_allotrope_stats_t st;
            q4_allotrope_budget_plan_t pl;
            q4_allotrope_kv_get_stats(kv64, &st);
            q4_allotrope_kv_get_plan(kv64, &pl);
            CHECK(st.arena_bytes <= pl.total_bytes && pl.total_bytes <= cfg.budget_bytes,
                  "n_layers=64 max_seqs=16: 0 B budget overrun");
            q4_allotrope_kv_destroy(kv64);
        }
    }

    /* 2. Atomic Multi-Page OOM: zero leaked blocks & valid snapshot load after OOM */
    {
        q4_allotrope_config_t cfg;
        q4_allotrope_config_default(&cfg);
        cfg.n_layers          = 1u;
        cfg.page_tokens       = 16u;
        cfg.max_seqs          = 2u;
        cfg.num_native_slots  = 2u;
        cfg.budget_bytes      = 0ULL;
        cfg.max_logical_pages = 5u; /* 4 usable blocks total */
        q4_allotrope_kv_t *kv = q4_allotrope_kv_create(&cfg);
        CHECK(kv != NULL, "Created tight 5-block pool for partial-OOM regression");
        if (kv) {
            uint32_t s0 = 0u, s1 = 0u;
            float k_in[512], v_in[512];
            fill_kv_vec(77u, 512u, k_in, v_in, 0.0f);
            CHECK(q4_allotrope_kv_seq_alloc(kv, &s0) == 0 &&
                  q4_allotrope_kv_seq_alloc(kv, &s1) == 0 &&
                  q4_allotrope_kv_write_token(kv, s0, 0u, 0u, k_in, v_in) == 0 &&
                  q4_allotrope_kv_write_token(kv, s1, 0u, 0u, k_in, v_in) == 0 &&
                  q4_allotrope_kv_write_token(kv, s1, 0u, 16u, k_in, v_in) == 0,
                  "s0 holds 1 block, s1 holds 2 blocks (1 free block remains)");

            /* Writing pos=48 on s0 needs 3 new blocks > 1 free -> MUST fail atomically! */
            CHECK(q4_allotrope_kv_write_token(kv, s0, 0u, 48u, k_in, v_in) == -1,
                  "OOM multi-page jump fails cleanly");
            q4_allotrope_stats_t st;
            q4_allotrope_kv_get_stats(kv, &st);
            CHECK(q4_allotrope_kv_seq_len(kv, s0) == 1u &&
                  q4_allotrope_kv_seq_page_count(kv, s0) == 1u &&
                  st.used_logical_pages == 3u,
                  "Atomic OOM leaked 0 logical blocks (s0_n_pages==1, used==3)");

            /* Snapshot save & reload on s0 MUST succeed after OOM! */
            size_t ssz = q4_allotrope_kv_snapshot_size(kv, s0, true);
            uint8_t *sbuf = (uint8_t *)malloc(ssz);
            size_t sw = 0u;
            CHECK(sbuf != NULL &&
                  q4_allotrope_kv_snapshot_save(kv, s0, true, sbuf, ssz, &sw) == 0 &&
                  q4_allotrope_kv_snapshot_load(kv, s0, sbuf, sw) == 0 &&
                  q4_allotrope_kv_seq_len(kv, s0) == 1u,
                  "Snapshot save/load roundtrips cleanly after partial OOM rejection");
            free(sbuf);
            q4_allotrope_kv_destroy(kv);
        }
    }

    /* 3. Speculative Transaction Committed-Prefix Protection (write_token & remap_token) */
    {
        q4_allotrope_config_t cfg;
        q4_allotrope_config_default(&cfg);
        cfg.n_layers          = 1u;
        cfg.page_tokens       = 16u;
        cfg.max_seqs          = 1u;
        cfg.num_native_slots  = 3u;
        cfg.budget_bytes      = 0ULL;
        cfg.max_logical_pages = 8u;
        q4_allotrope_kv_t *kv = q4_allotrope_kv_create(&cfg);
        CHECK(kv != NULL, "Created pool for spec committed-prefix guard regression");
        if (kv) {
            uint32_t s0 = 0u;
            float k_c[512], v_c[512], k_bad[512], v_bad[512], k_out[256], v_out[256];
            for (uint32_t i = 0u; i < 512u; i++) {
                k_c[i] = 1.0f; v_c[i] = 0.5f;
                k_bad[i] = -3.0f; v_bad[i] = -2.0f;
            }
            CHECK(q4_allotrope_kv_seq_alloc(kv, &s0) == 0 &&
                  q4_allotrope_kv_write_token(kv, s0, 0u, 0u, k_c, v_c) == 0 &&
                  q4_allotrope_kv_write_token(kv, s0, 0u, 1u, k_c, v_c) == 0 &&
                  q4_allotrope_kv_begin_spec(kv, s0) == 0 &&
                  q4_allotrope_kv_write_token(kv, s0, 0u, 2u, k_bad, v_bad) == 0,
                  "Committed pos 0..1 and speculative pos 2 written");

            /* Attempting to overwrite committed pos 0 or 1 via write_token or remap_token MUST fail! */
            CHECK(q4_allotrope_kv_write_token(kv, s0, 0u, 0u, k_bad, v_bad) == -1 &&
                  q4_allotrope_kv_write_token(kv, s0, 0u, 1u, k_bad, v_bad) == -1 &&
                  q4_allotrope_kv_remap_token(kv, s0, 0u, 2u) == -1 &&
                  q4_allotrope_kv_remap_token(kv, s0, 1u, 2u) == -1,
                  "Speculative write_token & remap_token fail closed on committed prefix < spec_base_seq_len");

            CHECK(q4_allotrope_kv_rollback_spec(kv, s0) == 0 &&
                  q4_allotrope_kv_seq_len(kv, s0) == 2u &&
                  q4_allotrope_kv_read_token_head(kv, s0, 0u, 0u, 0u, k_out, v_out, NULL) == 0 &&
                  fabsf(k_out[0] - 1.0f) < 1e-3f && fabsf(v_out[0] - 0.5f) < 1e-3f,
                  "After rollback_spec(), committed pos 0 retains exact original value 1.0");
            q4_allotrope_kv_destroy(kv);
        }
    }
}

int main(void) {
    test_format_strides_and_dag();
    test_harmony_budget_tiers_and_slab_selector();
    test_sink_recent_lifecycle_and_fair_multi_seq();
    test_dflash2_rollback_remap_and_crc32_snapshot();
    test_q8_sidecar_k4v4_optin_and_zero_sidecar_mode();
    test_verifier_invariants_budget_oom_and_spec_prefix();

    printf("ALLOTROPE_KV_UNIT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
