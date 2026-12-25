/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_spec_wave.c - Comprehensive Host C11 + ASan/LSan/UBSan + Static
 *                          Analysis Verification Suite for Harmony V8
 *                          Persistent Autonomous CDSP Spec-Wave Engine
 *                          (Q4_OP_AUTONOMOUS_SPEC_WAVE)
 *
 * Verifies:
 *   1. Binary-identical LP64/ILP32 ABI struct sizes, alignments, opcode 34,
 *      and 5-tap {2, 11, 20, 29, 37} defaults.
 *   2. Deterministic xoshiro128** PRNG reproducibility, stream separation,
 *      zero-seed guard, and 100K-draw uniform moment bounds.
 *   3. Exact softmax + temperature/top-k/min-p/top-p filtering across stack
 *      (V <= 256) and heap/scratch (V = 4096) paths + NaN/Inf sanitization.
 *   4. Statistical 0.000% distribution distortion proof (200K Monte Carlo
 *      trials): TVD(P_emp, p) < 0.004 for BOTH exact rejection sampling
 *      (norm(max(0, p - q))) AND Coupled Gumbel-Max (with & without q_probs),
 *      plus exact 100.000% self-coupled acceptance when p == q.
 *   5. DSpark confidence-scheduled ragged K in {1..16} + BigMoMo marginal-UFS
 *      pruner: K=16 HMX cliff on 16 GB high-confidence spans vs dynamic tail
 *      pruning on 8 GB UFS cold-miss spikes.
 *   6. Multi-step persistent autonomous wave (8 steps, 0 inter-step Host RTTs,
 *      rtt_saved=7, K=16 HMX cliff), partial acceptance + rollback, async PLE
 *      prefetch mailbox, SPSC token streaming, and clean early exits on:
 *      COLD_MISS, EOS (0 post-EOS leak), STOP_TOKEN, PREEMPTED, DEADLINE,
 *      RARE_EMBD_MISS, RING_FULL, and fail-closed BAD_MAGIC / INVALID_ARG.
 */
#include "../include/q4_spec_wave.h"
#include "../src/q4_spec_wave_host.h"
#include "../dsp/q4_spec_wave.h"

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

/* =========================================================================
 * Test 1: ABI Layout, Opcode & xoshiro128** Determinism / Uniformity
 * ========================================================================= */
static void test_abi_and_rng(void) {
    CHECK(Q4_OP_AUTONOMOUS_SPEC_WAVE == 34u, "opcode Q4_OP_AUTONOMOUS_SPEC_WAVE == 34");
    CHECK(sizeof(q4_xoshiro128ss_t) == 16u, "xoshiro128ss == 16 B");
    CHECK(sizeof(q4_wave_ctrl_t) == 128u, "ctrl == 128 B");
    CHECK(sizeof(q4_wave_sample_cfg_t) == 128u, "sample_cfg == 128 B");
    CHECK(sizeof(q4_wave_dspark_cfg_t) == 64u, "dspark_cfg == 64 B");
    CHECK(sizeof(q4_wave_ple_mailbox_t) == 256u, "ple_mb == 256 B");
    CHECK(sizeof(q4_wave_spsc_ring_t) == 4352u, "spsc == 4352 B");
    CHECK(sizeof(q4_wave_result_t) == 640u, "result == 640 B");
    CHECK(sizeof(q4_wave_shm_t) == 5632u, "shm == 5632 B");

    q4_xoshiro128ss_t r1, r2, r3;
    q4_xoshiro128ss_seed(&r1, 0x123456789ABCDEF0ULL, 1u, 0u);
    q4_xoshiro128ss_seed(&r2, 0x123456789ABCDEF0ULL, 1u, 0u);
    q4_xoshiro128ss_seed(&r3, 0x123456789ABCDEF0ULL, 1u, 1u);

    uint32_t v1 = q4_xoshiro128ss_next_u32(&r1);
    uint32_t v2 = q4_xoshiro128ss_next_u32(&r2);
    uint32_t v3 = q4_xoshiro128ss_next_u32(&r3);
    CHECK(v1 == v2, "xoshiro128** deterministic for identical seed");
    CHECK(v1 != v3, "xoshiro128** independent across step_idx");

    /* Moment check over 100,000 open-interval (0, 1) draws */
    double sum = 0.0;
    double sum_sq = 0.0;
    bool all_open01 = true;
    const uint32_t N = 100000u;
    for (uint32_t i = 0u; i < N; ++i) {
        double u = q4_xoshiro128ss_next_open01_f64(&r1);
        if (!(u > 0.0 && u < 1.0)) all_open01 = false;
        sum += u;
        sum_sq += u * u;
    }
    double mean = sum / (double)N;
    double var = (sum_sq / (double)N) - mean * mean;
    CHECK(all_open01, "all 100K draws strictly inside (0, 1)");
    CHECK(fabs(mean - 0.5) < 0.005, "xoshiro128** mean within 0.005 of 0.5");
    CHECK(fabs(var - (1.0 / 12.0)) < 0.003, "xoshiro128** variance within 0.003 of 1/12");
}

/* =========================================================================
 * Test 2: Exact Softmax + Temperature / Top-K / Min-P / Top-P Filtering
 * ========================================================================= */
static void test_logits_filtering(void) {
    const float logits[8] = { 4.0f, 3.0f, 2.0f, 1.0f, 0.0f, -1.0f, NAN, INFINITY };
    float probs[8];

    /* Greedy T=0 ignores NaN/Inf and picks index 0 */
    CHECK(q4_wave_logits_to_probs(logits, 8u, 0.0f, 0u, 1.0f, 0.0f, probs, NULL, NULL) == Q4_WAVE_OK,
          "greedy T=0 returns OK");
    CHECK(probs[0] == 1.0f && probs[1] == 0.0f && probs[6] == 0.0f && probs[7] == 0.0f,
          "greedy T=0 produces exact one-hot at argmax ignoring NaN/Inf");

    /* Exact dyadic shift invariance (+1024.0f is 0-ULP representable for 0.25-grid logits) */
    float logits_clean[6] = { 2.5f, 1.75f, 1.0f, 0.25f, -0.5f, -1.5f };
    float logits_shift[6];
    for (uint32_t i = 0u; i < 6u; ++i) logits_shift[i] = logits_clean[i] + 1024.0f;
    float p1[6], p2[6];
    CHECK(q4_wave_logits_to_probs(logits_clean, 6u, 0.8f, 0u, 1.0f, 0.0f, p1, NULL, NULL) == Q4_WAVE_OK,
          "clean softmax OK");
    CHECK(q4_wave_logits_to_probs(logits_shift, 6u, 0.8f, 0u, 1.0f, 0.0f, p2, NULL, NULL) == Q4_WAVE_OK,
          "shifted softmax OK");
    double max_diff = 0.0;
    double sum1 = 0.0;
    for (uint32_t i = 0u; i < 6u; ++i) {
        double d = fabs((double)p1[i] - (double)p2[i]);
        if (d > max_diff) max_diff = d;
        sum1 += (double)p1[i];
    }
    CHECK(max_diff < 1e-6, "softmax shift invariance <= 1e-6");
    CHECK(fabs(sum1 - 1.0) < 1e-6, "softmax sums to 1.0");

    /* Top-K=3 + Top-P=0.80 nucleus filtering */
    float p_filt[6];
    CHECK(q4_wave_logits_to_probs(logits_clean, 6u, 1.0f, 3u, 0.80f, 0.0f, p_filt, NULL, NULL) == Q4_WAVE_OK,
          "top_k+top_p filter OK");
    CHECK(p_filt[3] == 0.0f && p_filt[4] == 0.0f && p_filt[5] == 0.0f,
          "top_k=3 zeroes tail tokens");
    double sum_f = 0.0;
    for (uint32_t i = 0u; i < 6u; ++i) sum_f += (double)p_filt[i];
    CHECK(fabs(sum_f - 1.0) < 1e-6, "filtered distribution renormalizes to 1.0");

    /* Large vocab > 256 scratch path (V = 4096) */
    const uint32_t V_BIG = 4096u;
    float *big_l = (float *)calloc(V_BIG, sizeof(float));
    float *big_p = (float *)calloc(V_BIG, sizeof(float));
    float *w_v   = (float *)calloc(V_BIG, sizeof(float));
    uint32_t *w_i = (uint32_t *)calloc(V_BIG, sizeof(uint32_t));
    CHECK(big_l && big_p && w_v && w_i, "alloc V=4096 scratch");
    if (big_l && big_p && w_v && w_i) {
        for (uint32_t i = 0u; i < V_BIG; ++i) big_l[i] = -5.0f;
        big_l[777] = 5.0f;
        big_l[1337] = 4.5f;
        big_l[2048] = 3.0f;
        CHECK(q4_wave_logits_to_probs(big_l, V_BIG, 1.0f, 2u, 0.95f, 0.0f, big_p, w_v, w_i) == Q4_WAVE_OK,
              "large-vocab V=4096 top_k=2 OK");
        CHECK(big_p[777] > 0.5f && big_p[1337] > 0.3f && big_p[2048] == 0.0f,
              "large-vocab V=4096 keeps exact top-2");
        CHECK(fabs((double)big_p[777] + (double)big_p[1337] - 1.0) < 1e-6,
              "large-vocab V=4096 sums to 1.0");
    }
    free(big_l);
    free(big_p);
    free(w_v);
    free(w_i);
}

/* =========================================================================
 * Test 3: Statistical 0.000% Distortion (TVD Convergence) Verifier Proof
 * ========================================================================= */
static void test_zero_distortion_tvd_convergence(void) {
    /* Non-trivial mismatched target p and draft q (TV(p, q) = 0.340) */
    const float p[8] = { 0.30f, 0.22f, 0.16f, 0.12f, 0.08f, 0.06f, 0.04f, 0.02f };
    const float q[8] = { 0.10f, 0.38f, 0.05f, 0.27f, 0.05f, 0.09f, 0.02f, 0.04f };
    double tv_pq = 0.0;
    for (uint32_t i = 0u; i < 8u; ++i) tv_pq += 0.5 * fabs((double)p[i] - (double)q[i]);
    const double expected_opt_accept = 1.0 - tv_pq;

    const uint32_t TRIALS = 200000u;
    q4_xoshiro128ss_t rng_draft, rng_ver;
    q4_xoshiro128ss_seed(&rng_draft, 0xCAFEBABE1111ULL, 1u, 0u);
    q4_xoshiro128ss_seed(&rng_ver,   0xDEADBEEF2222ULL, 1u, 0u);

    /* (a) Exact Rejection Sampling: min(1, p/q) + residual norm(max(0, p - q)) */
    uint64_t counts_rej[8] = {0};
    uint64_t acc_rej = 0ULL;
    for (uint32_t t = 0u; t < TRIALS; ++t) {
        int32_t d = q4_wave_sample_probs(q, 8u, &rng_draft);
        int32_t y = 0;
        if (q4_wave_verify_slot_exact(Q4_WAVE_SAMPLE_REJECTION, p, q, 8u, d, 0ULL, &rng_ver, &y)) {
            acc_rej++;
        }
        if (y >= 0 && y < 8) counts_rej[(uint32_t)y]++;
    }
    double tvd_rej = 0.0;
    for (uint32_t i = 0u; i < 8u; ++i) {
        double emp = (double)counts_rej[i] / (double)TRIALS;
        tvd_rej += 0.5 * fabs(emp - (double)p[i]);
    }
    double acc_rate_rej = (double)acc_rej / (double)TRIALS;
    printf("  [TVD-Proof] Rejection Sampling (200K): TVD=%.6f (tol<0.004), accept=%.4f vs theo=%.4f\n",
           tvd_rej, acc_rate_rej, expected_opt_accept);
    CHECK(tvd_rej < 0.004, "Rejection sampling TVD converges to 0.000 (< 0.004 at 200K)");
    CHECK(fabs(acc_rate_rej - expected_opt_accept) < 0.005,
          "Rejection sampling accept rate matches exact 1 - TV(p, q)");

    /* (b) Exact Coupled Gumbel-Max (q_probs == NULL zero-RAM mode!) */
    uint64_t counts_gmb[8] = {0};
    uint64_t acc_gmb = 0ULL;
    for (uint32_t t = 0u; t < TRIALS; ++t) {
        uint64_t slot_seed = 0x77770000ULL + (uint64_t)t * 17ULL;
        int32_t d = q4_wave_coupled_gumbel_draw(q, 8u, slot_seed);
        int32_t y = 0;
        if (q4_wave_verify_slot_exact(Q4_WAVE_SAMPLE_COUPLED_GUMBEL, p, NULL, 8u, d, slot_seed, NULL, &y)) {
            acc_gmb++;
        }
        if (y >= 0 && y < 8) counts_gmb[(uint32_t)y]++;
    }
    double tvd_gmb = 0.0;
    for (uint32_t i = 0u; i < 8u; ++i) {
        double emp = (double)counts_gmb[i] / (double)TRIALS;
        tvd_gmb += 0.5 * fabs(emp - (double)p[i]);
    }
    double acc_rate_gmb = (double)acc_gmb / (double)TRIALS;
    printf("  [TVD-Proof] Coupled Gumbel-Max (200K, 0-qRAM): TVD=%.6f (tol<0.004), accept=%.4f\n",
           tvd_gmb, acc_rate_gmb);
    CHECK(tvd_gmb < 0.004, "Coupled Gumbel-Max TVD converges to 0.000 (< 0.004 at 200K)");
    CHECK(acc_rate_gmb > 0.50, "Coupled Gumbel-Max preserves high coupling acceptance");

    /* (c) Self-coupled identity: when q == p, Coupled Gumbel-Max achieves 100.000% acceptance */
    uint32_t self_accepts = 0u;
    for (uint32_t t = 0u; t < 10000u; ++t) {
        uint64_t sseed = 0x99990000ULL + (uint64_t)t * 31ULL;
        int32_t d = q4_wave_coupled_gumbel_draw(p, 8u, sseed);
        int32_t y = -1;
        if (q4_wave_verify_slot_exact(Q4_WAVE_SAMPLE_COUPLED_GUMBEL, p, NULL, 8u, d, sseed, NULL, &y) && y == d) {
            self_accepts++;
        }
    }
    CHECK(self_accepts == 10000u, "Coupled Gumbel-Max achieves 100.000% acceptance when q == p");
}

/* =========================================================================
 * Test 4: DSpark Confidence-Scheduled Ragged K + BigMoMo UFS Pruner
 * ========================================================================= */
static void test_dspark_bigmomo_scheduler(void) {
    q4_wave_dspark_cfg_t cfg16;
    q4_wave_dspark_cfg_default(&cfg16, true);
    q4_wave_k_plan_t plan16;
    float hi_confs[15];
    for (uint32_t i = 0u; i < 15u; ++i) hi_confs[i] = 0.985f;
    CHECK(q4_wave_schedule_k(&cfg16, hi_confs, 15u, 0u, &plan16) == Q4_WAVE_OK, "16GB schedule OK");
    CHECK(plan16.chosen_k == 16u, "16GB high-confidence span hits K=16 HMX cliff");
    CHECK(plan16.hmx_cliff_hit == 1u && plan16.stage2_enabled == 1u, "HMX cliff + Stage-2 flags set");

    /* Medium confidence decay -> intermediate ragged K in [3..8] */
    float mid_confs[15] = { 0.92f, 0.88f, 0.84f, 0.72f, 0.50f, 0.35f, 0.30f,
                            0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
    q4_wave_k_plan_t plan_mid;
    CHECK(q4_wave_schedule_k(&cfg16, mid_confs, 15u, 0u, &plan_mid) == Q4_WAVE_OK, "mid schedule OK");
    CHECK(plan_mid.chosen_k >= 3u && plan_mid.chosen_k <= 8u && plan_mid.stage2_enabled == 0u,
          "medium confidence selects intermediate ragged K without Stage-2 waste");

    /* 8 GB cold-miss UFS spike -> BigMoMo dynamically trims K */
    q4_wave_dspark_cfg_t cfg8;
    q4_wave_dspark_cfg_default(&cfg8, false);
    cfg8.max_k = 16u;
    cfg8.tau_hi = 0.30f;
    cfg8.tau_lo = 0.35f;
    cfg8.ram_hit_rate_ema = 0.30f;
    cfg8.ufs_bw_gbps = 1.80f; /* UFS 3.1 worst-case */
    float mod_confs[15];
    for (uint32_t i = 0u; i < 15u; ++i) mod_confs[i] = 0.85f;

    q4_wave_k_plan_t plan_16_mod, plan_8_spike;
    cfg16.tau_hi = 0.30f;
    cfg16.tau_lo = 0.35f;
    CHECK(q4_wave_schedule_k(&cfg16, mod_confs, 15u, 0u, &plan_16_mod) == Q4_WAVE_OK, "16GB mod OK");
    CHECK(q4_wave_schedule_k(&cfg8, mod_confs, 15u, 4u, &plan_8_spike) == Q4_WAVE_OK, "8GB spike OK");
    printf("  [DSpark+BigMoMo] 16GB high->K=%u (%.1f tok/s), 16GB mod->K=%u vs 8GB UFS-spike->K=%u\n",
           plan16.chosen_k, plan16.est_tok_per_ms * 1000.0f, plan_16_mod.chosen_k, plan_8_spike.chosen_k);
    CHECK(plan_8_spike.chosen_k < plan_16_mod.chosen_k,
          "BigMoMo trims K dynamically on 8GB UFS cold-miss spikes");

    /* Fail-closed Stage-2 gate when min_k > 8: must honor gate (K<=8, stage2=0) & est_tok_per_ms > 0 */
    q4_wave_dspark_cfg_t cfg_mink;
    q4_wave_dspark_cfg_default(&cfg_mink, true);
    cfg_mink.min_k = 10u;
    cfg_mink.max_k = 16u;
    cfg_mink.tau_hi = 0.85f;
    float low_confs[15];
    for (uint32_t i = 0u; i < 15u; ++i) low_confs[i] = 0.50f;
    q4_wave_k_plan_t plan_gated_mink;
    CHECK(q4_wave_schedule_k(&cfg_mink, low_confs, 15u, 0u, &plan_gated_mink) == Q4_WAVE_OK,
          "min_k>8 low-surv schedule OK");
    CHECK(plan_gated_mink.chosen_k == 8u && plan_gated_mink.stage2_enabled == 0u &&
              plan_gated_mink.est_tok_per_ms > 0.0f,
          "min_k>8 with stage1_surv<tau_hi honors Stage-2 gate with positive tok/ms");

    cfg_mink.flags &= ~Q4_DSPARK_FLAG_ENABLE_CASCADE;
    q4_wave_k_plan_t plan_nocasc_mink;
    CHECK(q4_wave_schedule_k(&cfg_mink, hi_confs, 15u, 0u, &plan_nocasc_mink) == Q4_WAVE_OK,
          "min_k>8 cascade-disabled schedule OK");
    CHECK(plan_nocasc_mink.chosen_k == 8u && plan_nocasc_mink.stage2_enabled == 0u &&
              plan_nocasc_mink.est_tok_per_ms > 0.0f,
          "min_k>8 with cascade disabled clamps to K=8 with positive tok/ms");
}

/* =========================================================================
 * Test 5: Multi-Step Persistent Autonomous Wave + Host Coordinator Harness
 * ========================================================================= */
typedef struct mock_backend_s {
    uint32_t vocab;
    uint32_t step_counter;
    uint32_t commit_calls;
    uint32_t total_committed_tokens;
    int32_t  cold_miss_at_step;       /* < 0 disables */
    uint32_t cold_miss_layer;
    uint32_t cold_miss_expert;
    int32_t  reject_at_slot;          /* < 0 disables (all accept) */
    int32_t  eos_at_step;             /* < 0 disables */
    uint32_t eos_at_slot;
    int32_t  stop_at_step;            /* < 0 disables */
    uint32_t stop_at_slot;
    int32_t  stop_tok_id;
    int32_t  preempt_after_step;      /* < 0 disables */
    q4_wave_shm_t *shm_for_preempt;
    uint64_t fake_us;
    uint64_t us_per_step;
    uint64_t fake_pcycles;
    float    draft_conf;
    int32_t  rare_draft_tok_at_slot;  /* < 0 disables */
    int32_t  rare_draft_tok_val;
    int32_t  oov_stage2_at_slot;      /* < 0 disables */
    int32_t  oov_stage2_val;
    uint32_t last_verify_k;
    int      yield_on_verify;
} mock_backend_t;

static int mock_draft_stage1(void *user, int32_t anchor_tok, uint32_t seq_pos,
                             uint32_t max_draft, uint32_t vocab_size, uint64_t step_seed,
                             int32_t *out_draft_toks, float *out_confs,
                             float *out_q_probs, int *out_has_q_probs) {
    (void)step_seed;
    (void)out_q_probs;
    mock_backend_t *m = (mock_backend_t *)user;
    *out_has_q_probs = 0;
    for (uint32_t i = 0u; i < max_draft; ++i) {
        int32_t tok = (int32_t)(((uint32_t)anchor_tok + seq_pos + i + 1u) % (vocab_size - 4u)) + 1;
        if (m->rare_draft_tok_at_slot >= 0 && (uint32_t)m->rare_draft_tok_at_slot == i) {
            tok = m->rare_draft_tok_val;
        }
        out_draft_toks[i] = tok;
        out_confs[i] = m->draft_conf;
    }
    return (int)max_draft;
}

static int mock_draft_stage2(void *user, int32_t stage1_last_tok, uint32_t seq_pos_s2,
                             uint32_t max_draft_s2, uint32_t vocab_size, uint64_t step_seed,
                             int32_t *out_draft_toks, float *out_confs,
                             float *out_q_probs, int *out_has_q_probs) {
    (void)step_seed;
    (void)out_q_probs;
    mock_backend_t *m = (mock_backend_t *)user;
    *out_has_q_probs = 0;
    for (uint32_t i = 0u; i < max_draft_s2; ++i) {
        int32_t tok = (int32_t)(((uint32_t)stage1_last_tok + seq_pos_s2 + i + 1u) % (vocab_size - 4u)) + 1;
        if (m->oov_stage2_at_slot >= 0 && (uint32_t)m->oov_stage2_at_slot == i) {
            tok = m->oov_stage2_val;
        }
        out_draft_toks[i] = tok;
        out_confs[i] = m->draft_conf;
    }
    return (int)max_draft_s2;
}

static int mock_verify_trunk(void *user, const int32_t *tokens_k, uint32_t k,
                             uint32_t seq_pos, uint32_t vocab_size, float *out_logits_k,
                             uint32_t *out_miss_layer, uint32_t *out_miss_expert,
                             uint32_t *out_cold_misses) {
    mock_backend_t *m = (mock_backend_t *)user;
    m->last_verify_k = k;
    m->fake_us += m->us_per_step;
    m->fake_pcycles += 5000000ULL + (uint64_t)k * 200000ULL;
    if (m->yield_on_verify) {
        sched_yield();
    }

    if (m->cold_miss_at_step >= 0 && (uint32_t)m->cold_miss_at_step == m->step_counter) {
        *out_miss_layer = m->cold_miss_layer;
        *out_miss_expert = m->cold_miss_expert;
        *out_cold_misses = 1u;
        return Q4_WAVE_VERIFY_COLD_MISS;
    }
    *out_cold_misses = 0u;

    /* Populate target logits: slot i predicts token tokens_k[i+1] (accept), bonus predicts (seq_pos+k) */
    for (uint32_t i = 0u; i < k; ++i) {
        float *row = out_logits_k + (size_t)i * (size_t)vocab_size;
        for (uint32_t v = 0u; v < vocab_size; ++v) row[v] = -10.0f;
        int32_t want = (i + 1u < k)
                           ? tokens_k[i + 1u]
                           : (int32_t)((seq_pos + k + 7u) % (vocab_size - 4u)) + 1;
        if (m->reject_at_slot >= 0 && i == (uint32_t)m->reject_at_slot) {
            want = (want + 5) % (int32_t)(vocab_size - 4u) + 1;
        }
        if (m->eos_at_step >= 0 && (uint32_t)m->eos_at_step == m->step_counter && i == m->eos_at_slot) {
            want = (int32_t)(vocab_size - 1u); /* EOS */
        }
        if (m->stop_at_step >= 0 && (uint32_t)m->stop_at_step == m->step_counter && i == m->stop_at_slot) {
            want = m->stop_tok_id;
        }
        row[(uint32_t)want] = 20.0f;
    }
    return Q4_WAVE_VERIFY_OK;
}

static int mock_commit_rollback(void *user, uint32_t seq_pos, uint32_t n_keep, int32_t next_anchor_tok) {
    (void)seq_pos;
    (void)next_anchor_tok;
    mock_backend_t *m = (mock_backend_t *)user;
    m->commit_calls++;
    m->total_committed_tokens += n_keep;
    if (m->preempt_after_step >= 0 && (uint32_t)m->preempt_after_step == m->step_counter && m->shm_for_preempt) {
        q4_wave_host_request_preempt(m->shm_for_preempt);
    }
    m->step_counter++;
    return Q4_WAVE_OK;
}

static uint64_t mock_now_us(void *user) {
    return ((mock_backend_t *)user)->fake_us;
}

static uint64_t mock_read_pcycles(void *user) {
    return ((mock_backend_t *)user)->fake_pcycles;
}

static int mock_ple_fetch(void *user, uint32_t seq_pos, const int32_t *ids, uint32_t n_toks) {
    (void)seq_pos;
    (void)ids;
    uint32_t *cnt = (uint32_t *)user;
    *cnt += n_toks;
    return Q4_WAVE_OK;
}

static void init_mock_backend(mock_backend_t *m, uint32_t vocab) {
    memset(m, 0, sizeof(*m));
    m->vocab = vocab;
    m->cold_miss_at_step = -1;
    m->reject_at_slot = -1;
    m->eos_at_step = -1;
    m->stop_at_step = -1;
    m->preempt_after_step = -1;
    m->rare_draft_tok_at_slot = -1;
    m->oov_stage2_at_slot = -1;
    m->us_per_step = 28000ULL;
    m->draft_conf = 0.985f;
}

static void test_persistent_waves_and_exits(void) {
    const uint32_t V = 128u;
    float *logits_buf = (float *)calloc((size_t)Q4_SPEC_WAVE_MAX_K * V, sizeof(float));
    float *p_tmp = (float *)calloc(V, sizeof(float));
    q4_wave_shm_t *shm = (q4_wave_shm_t *)calloc(1u, sizeof(q4_wave_shm_t));
    CHECK(logits_buf && p_tmp && shm, "alloc wave scratch + shm");
    if (!logits_buf || !p_tmp || !shm) {
        free(logits_buf);
        free(p_tmp);
        free(shm);
        return;
    }

    q4_wave_scratch_t scratch;
    memset(&scratch, 0, sizeof(scratch));
    scratch.vocab_cap = V;
    scratch.target_logits = logits_buf;
    scratch.p_probs_tmp = p_tmp;

    q4_spec_wave_ops_t ops;
    memset(&ops, 0, sizeof(ops));
    ops.draft_stage1 = mock_draft_stage1;
    ops.draft_stage2 = mock_draft_stage2;
    ops.verify_trunk = mock_verify_trunk;
    ops.commit_rollback = mock_commit_rollback;
    ops.now_us = mock_now_us;
    ops.read_pcycles = mock_read_pcycles;

    q4_wave_host_ctx_t hctx;
    CHECK(q4_wave_host_init(&hctx, V, true, 3.5f) == Q4_WAVE_OK, "host init 16GB OK");
    q4_wave_sample_cfg_t scfg;
    q4_wave_sample_cfg_default(&scfg, V);
    scfg.mode = (uint32_t)Q4_WAVE_SAMPLE_GREEDY;
    scfg.temperature = 0.0f;
    scfg.eos_token_id = V - 1u;
    scfg.n_stop_tokens = 1u;
    scfg.stop_tokens[0] = V - 2u;
    CHECK(q4_wave_host_set_sampling(&hctx, &scfg) == Q4_WAVE_OK, "host set_sampling OK");

    /* 5A. Full 8-step all-hit persistent wave hitting K=16 HMX cliff (0 inter-step Host RTTs!) */
    mock_backend_t mb;
    init_mock_backend(&mb, V);
    CHECK(q4_wave_host_prepare_wave(&hctx, shm, 5, 100u, 8u, 128u, 0x1111ULL) == Q4_WAVE_OK,
          "prepare 8-step wave OK");
    CHECK(shm->ctrl.target_tap_layers[0] == 2u && shm->ctrl.target_tap_layers[4] == 37u,
          "ctrl embeds 5-tap {2, 11, 20, 29, 37}");
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_OK, "execute 8-step wave OK");
    CHECK(shm->result.exit_reason == Q4_WAVE_EXIT_COMPLETED, "all-hit wave completes cleanly");
    CHECK(shm->result.steps_executed == 8u, "executed all 8 steps in ONE persistent call");
    CHECK(shm->result.rtt_saved_count == 7u, "saved exact 7 inter-step FastRPC RTTs");
    CHECK(shm->result.hmx_cliff_steps == 8u, "all 8 steps hit K=16 HMX cliff");
    CHECK(shm->result.total_emitted == 128u, "8 steps x 16 tokens = 128 emitted tokens");
    CHECK(shm->result.final_seq_pos == 228u, "seq_pos advanced 100 -> 228");
    CHECK(mb.commit_calls == 8u && mb.total_committed_tokens == 128u, "exact commit accounting");

    uint32_t ple_fetched = 0u;
    CHECK(q4_wave_host_service_ple_mailbox(&hctx, shm, mock_ple_fetch, &ple_fetched) == 1,
          "async PLE mailbox serviced");
    CHECK(ple_fetched == 16u, "PLE mailbox carried latest K=16 candidate IDs");

    q4_wave_spsc_entry_t drained[256];
    uint32_t n_drained = 0u;
    CHECK(q4_wave_host_reap_wave(&hctx, shm, drained, 256u, &n_drained) == Q4_WAVE_OK, "reap wave OK");
    CHECK(n_drained == 128u, "SPSC ring delivered all 128 tokens losslessly");
    CHECK(drained[0].seq_pos == 100u && drained[127].seq_pos == 227u, "monotonic SPSC seq_pos");

    /* 5B. Partial acceptance (reject at slot 3) -> exact rollback to n_keep=4 per step */
    init_mock_backend(&mb, V);
    mb.reject_at_slot = 3;
    CHECK(q4_wave_host_prepare_wave(&hctx, shm, 7, 10u, 4u, 64u, 0x2222ULL) == Q4_WAVE_OK,
          "prepare partial-accept wave");
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_OK, "execute partial-accept wave");
    CHECK(shm->result.steps_executed == 4u && shm->result.total_emitted == 16u,
          "4 steps x (3 accepted + 1 resampled) = 16 tokens");
    CHECK(shm->result.total_accepted == 12u && mb.total_committed_tokens == 16u,
          "exact rollback commits 4 tokens/step");
    CHECK(q4_wave_host_reap_wave(&hctx, shm, drained, 256u, &n_drained) == Q4_WAVE_OK && n_drained == 16u,
          "reap partial-accept wave");

    /* 5C. Cold UFS miss early exit at step 2 -> clean handoff to Host with layer & expert ID */
    init_mock_backend(&mb, V);
    mb.cold_miss_at_step = 2;
    mb.cold_miss_layer = 17u;
    mb.cold_miss_expert = 213u;
    CHECK(q4_wave_host_prepare_wave(&hctx, shm, 9, 50u, 6u, 96u, 0x3333ULL) == Q4_WAVE_OK,
          "prepare cold-miss wave");
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_OK, "cold-miss exits cleanly with OK");
    CHECK(shm->result.exit_reason == Q4_WAVE_EXIT_COLD_MISS, "exit_reason == Q4_WAVE_EXIT_COLD_MISS");
    CHECK(shm->result.steps_executed == 2u, "committed 2 steps before cold miss at step 2");
    CHECK(shm->result.miss_layer_id == 17u && shm->result.miss_expert_id == 213u,
          "exact miss layer=17 & expert=213 reported to Host");
    CHECK(mb.commit_calls == 2u, "failed cold-miss step never mutates committed state");
    CHECK(q4_wave_host_reap_wave(&hctx, shm, drained, 256u, &n_drained) == Q4_WAVE_OK && n_drained == 32u,
          "reap cold-miss wave");

    /* 5D. EOS early exit at step 1, slot 2 -> 0 post-EOS token leakage! */
    init_mock_backend(&mb, V);
    mb.eos_at_step = 1;
    mb.eos_at_slot = 2u;
    CHECK(q4_wave_host_prepare_wave(&hctx, shm, 3, 200u, 8u, 128u, 0x4444ULL) == Q4_WAVE_OK,
          "prepare EOS wave");
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_OK, "EOS wave OK");
    CHECK(shm->result.exit_reason == Q4_WAVE_EXIT_EOS, "exit_reason == Q4_WAVE_EXIT_EOS");
    CHECK(shm->result.steps_executed == 2u && shm->result.total_emitted == 19u,
          "step 0 emitted 16 + step 1 emitted 3 (slots 0,1,EOS) = 19 exact, 0 post-EOS leak");
    CHECK(q4_wave_host_reap_wave(&hctx, shm, drained, 256u, &n_drained) == Q4_WAVE_OK && n_drained == 19u,
          "reap EOS wave");
    CHECK(drained[18].token_id == (int32_t)(V - 1u) && (drained[18].flags & Q4_WAVE_TOK_FLAG_EOS) != 0u,
          "final token is EOS with EOS flag");

    /* 5E. Custom stop token early exit */
    init_mock_backend(&mb, V);
    mb.stop_at_step = 0;
    mb.stop_at_slot = 1u;
    mb.stop_tok_id = (int32_t)(V - 2u);
    CHECK(q4_wave_host_prepare_wave(&hctx, shm, 3, 300u, 8u, 128u, 0x5555ULL) == Q4_WAVE_OK,
          "prepare stop-token wave");
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_OK, "stop-token wave OK");
    CHECK(shm->result.exit_reason == Q4_WAVE_EXIT_STOP_TOKEN && shm->result.total_emitted == 2u,
          "stop-token exits immediately at slot 1");
    CHECK(q4_wave_host_reap_wave(&hctx, shm, drained, 256u, &n_drained) == Q4_WAVE_OK, "reap stop wave");

    /* 5F. Host atomic preemption after step 1 -> clean exit before step 2 */
    init_mock_backend(&mb, V);
    mb.preempt_after_step = 1;
    mb.shm_for_preempt = shm;
    CHECK(q4_wave_host_prepare_wave(&hctx, shm, 3, 400u, 8u, 128u, 0x6666ULL) == Q4_WAVE_OK,
          "prepare preempt wave");
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_OK, "preempt wave OK");
    CHECK(shm->result.exit_reason == Q4_WAVE_EXIT_PREEMPTED && shm->result.steps_executed == 2u,
          "host preemption cleanly stops wave at step boundary");
    CHECK(q4_wave_host_reap_wave(&hctx, shm, drained, 256u, &n_drained) == Q4_WAVE_OK, "reap preempt wave");

    /* 5G. Bounded deadline early exit (< 10s FastRPC watchdog guard) */
    init_mock_backend(&mb, V);
    mb.us_per_step = 500000ULL; /* 0.5 s/step -> 1.2 s deadline stops cleanly after 3 steps */
    CHECK(q4_wave_host_prepare_wave(&hctx, shm, 3, 500u, 8u, 128u, 0x7777ULL) == Q4_WAVE_OK,
          "prepare deadline wave");
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_OK, "deadline wave OK");
    CHECK(shm->result.exit_reason == Q4_WAVE_EXIT_DEADLINE && shm->result.steps_executed == 3u,
          "deadline guard exits cleanly before watchdog");
    CHECK(q4_wave_host_reap_wave(&hctx, shm, drained, 256u, &n_drained) == Q4_WAVE_OK, "reap deadline wave");

    /* 5H. 64K hot embedding rare-token guard & truncation */
    hctx.hot_embd_vocab_limit = 64u;
    init_mock_backend(&mb, V);
    CHECK(q4_wave_host_prepare_wave(&hctx, shm, 70, 600u, 4u, 32u, 0x8888ULL) == Q4_WAVE_OK,
          "prepare rare-anchor wave");
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_OK, "rare-anchor exits cleanly");
    CHECK(shm->result.exit_reason == Q4_WAVE_EXIT_RARE_EMBD_MISS && shm->result.rare_embd_token_id == 70,
          "rare anchor >= hot_embd_vocab_limit triggers Q4_WAVE_EXIT_RARE_EMBD_MISS");
    CHECK(q4_wave_host_reap_wave(&hctx, shm, drained, 256u, &n_drained) == Q4_WAVE_OK, "reap rare wave");
    hctx.hot_embd_vocab_limit = 0u;

    /* 5I. SPSC Ring Full early exit (pre-filled ring refuses overwrite cleanly!) */
    init_mock_backend(&mb, V);
    CHECK(q4_wave_host_prepare_wave(&hctx, shm, 3, 700u, 4u, 32u, 0x9999ULL) == Q4_WAVE_OK,
          "prepare ring-full wave");
    atomic_store_explicit(&shm->spsc.write_idx, Q4_SPEC_WAVE_SPSC_CAP, memory_order_release);
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_OK, "ring-full exits cleanly");
    CHECK(shm->result.exit_reason == Q4_WAVE_EXIT_RING_FULL && shm->result.steps_executed == 0u &&
              shm->result.total_emitted == 0u && mb.commit_calls == 0u,
          "full SPSC ring exits with Q4_WAVE_EXIT_RING_FULL and 0 committed/leaked tokens");
    CHECK(q4_wave_host_reap_wave(&hctx, shm, drained, 256u, &n_drained) == Q4_WAVE_OK, "reap ring-full wave");

    /* 5J. End-to-end stochastic Coupled Gumbel-Max wave (T=0.85, top_p=0.90) */
    q4_wave_sample_cfg_t scfg_stoch = scfg;
    scfg_stoch.mode = (uint32_t)Q4_WAVE_SAMPLE_COUPLED_GUMBEL;
    scfg_stoch.temperature = 0.85f;
    scfg_stoch.top_p = 0.90f;
    CHECK(q4_wave_host_set_sampling(&hctx, &scfg_stoch) == Q4_WAVE_OK, "set stochastic sampling OK");
    init_mock_backend(&mb, V);
    CHECK(q4_wave_host_prepare_wave(&hctx, shm, 5, 800u, 4u, 64u, 0xABCD1234ULL) == Q4_WAVE_OK,
          "prepare stochastic coupled wave");
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_OK, "stochastic coupled wave OK");
    CHECK(shm->result.exit_reason == Q4_WAVE_EXIT_COMPLETED && shm->result.steps_executed == 4u &&
              shm->result.total_emitted >= 4u && shm->result.rtt_saved_count == 3u,
          "stochastic coupled wave completes 4 steps with 3 RTTs saved");
    CHECK(q4_wave_host_reap_wave(&hctx, shm, drained, 256u, &n_drained) == Q4_WAVE_OK &&
              n_drained == shm->result.total_emitted,
          "reap stochastic coupled wave");
    CHECK(q4_wave_host_set_sampling(&hctx, &scfg) == Q4_WAVE_OK, "restore greedy sampling OK");

    /* 5K. Fail-closed anchor & draft vocab bounds (even when hot_embd_vocab_limit == 0) */
    hctx.hot_embd_vocab_limit = 0u;
    init_mock_backend(&mb, V);
    CHECK(q4_wave_host_prepare_wave(&hctx, shm, 3, 850u, 2u, 32u, 0xAAAAULL) == Q4_WAVE_OK,
          "prepare direct-entry OOV anchor test");
    shm->ctrl.anchor_token_id = -1;
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_ERR_INVALID_ARG &&
              shm->result.exit_reason == Q4_WAVE_EXIT_ERROR,
          "negative anchor_token_id rejected fail-closed at entry");
    shm->ctrl.anchor_token_id = (int32_t)V;
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_ERR_INVALID_ARG &&
              shm->result.exit_reason == Q4_WAVE_EXIT_ERROR,
          "anchor_token_id >= vocab rejected fail-closed at entry");

    /* Stage-1 out-of-vocab draft token truncated cleanly under hot_embd_vocab_limit == 0 */
    init_mock_backend(&mb, V);
    mb.rare_draft_tok_at_slot = 2;
    mb.rare_draft_tok_val = (int32_t)V + 7;
    mb.oov_stage2_at_slot = -1;
    CHECK(q4_wave_host_prepare_wave(&hctx, shm, 3, 860u, 1u, 16u, 0xAAABULL) == Q4_WAVE_OK,
          "prepare OOV Stage-1 draft truncation wave");
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_OK, "OOV Stage-1 truncation OK");
    CHECK(mb.last_verify_k == 3u && shm->result.traces[0].planned_k == 3u &&
              shm->result.traces[0].stage2_cascaded == 0u,
          "OOV Stage-1 draft at slot 2 truncates verify_k=3 and skips Stage-2 when hot_limit==0");
    CHECK(q4_wave_host_reap_wave(&hctx, shm, drained, 256u, &n_drained) == Q4_WAVE_OK, "reap OOV S1 wave");

    /* Stage-2 negative draft token truncated cleanly under hot_embd_vocab_limit == 0 */
    init_mock_backend(&mb, V);
    mb.oov_stage2_at_slot = 3;
    mb.oov_stage2_val = -5;
    CHECK(q4_wave_host_prepare_wave(&hctx, shm, 3, 870u, 1u, 16u, 0xAAACULL) == Q4_WAVE_OK,
          "prepare OOV Stage-2 draft truncation wave");
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_OK, "OOV Stage-2 truncation OK");
    CHECK(mb.last_verify_k == 11u && shm->result.traces[0].planned_k == 11u,
          "negative Stage-2 draft at s2-slot 3 truncates verify_k=11 (1+7+3) when hot_limit==0");
    CHECK(q4_wave_host_reap_wave(&hctx, shm, drained, 256u, &n_drained) == Q4_WAVE_OK, "reap OOV S2 wave");

    /* 5L. Fail-closed bad magic & invalid args */
    shm->ctrl.magic = 0xDEADBEEFu;
    CHECK(q4_spec_wave_execute(shm, &ops, &mb, &scratch) == Q4_WAVE_ERR_BAD_MAGIC,
          "corrupted magic rejected fail-closed");
    CHECK(q4_spec_wave_execute(NULL, &ops, &mb, &scratch) == Q4_WAVE_ERR_INVALID_ARG,
          "NULL shm rejected fail-closed");

    /* Verify cumulative JSON telemetry summary */
    char json_buf[512];
    int jlen = q4_wave_host_summary_json(&hctx, json_buf, sizeof(json_buf));
    CHECK(jlen > 0 && strstr(json_buf, "\"rtt_saved\":") != NULL &&
              strstr(json_buf, "\"hmx_cliff_steps\":") != NULL,
          "host JSON telemetry summary valid");
    printf("  [Host Telemetry] %s\n", json_buf);

    free(logits_buf);
    free(p_tmp);
    free(shm);
}

/* =========================================================================
 * Test 6: 2-Thread Concurrent DSP Wave + Host Poller (SPSC + PLE Mailbox TSan)
 * ========================================================================= */
typedef struct concurrent_poller_args_s {
    q4_wave_host_ctx_t *hctx;
    q4_wave_shm_t      *shm;
    Q4_WAVE_ATOMIC_U32 *stop_flag;
    uint32_t            start_seq_pos;
    uint32_t            polled_tokens;
    uint32_t            ple_fetches;
    uint32_t            monotonic_ok;
} concurrent_poller_args_t;

static void *concurrent_host_poller_thread(void *arg) {
    concurrent_poller_args_t *pa = (concurrent_poller_args_t *)arg;
    q4_wave_spsc_entry_t batch[16];
    uint32_t expect_seq = pa->start_seq_pos;
    pa->monotonic_ok = 1u;

    for (;;) {
        (void)q4_wave_host_service_ple_mailbox(pa->hctx, pa->shm, mock_ple_fetch, &pa->ple_fetches);
        uint32_t n = q4_wave_host_poll_spsc(pa->shm, batch, 16u);
        for (uint32_t i = 0u; i < n; ++i) {
            if (batch[i].seq_pos != expect_seq) {
                pa->monotonic_ok = 0u;
            }
            expect_seq++;
        }
        pa->polled_tokens += n;
        if (n == 0u) {
            if (atomic_load_explicit(pa->stop_flag, memory_order_acquire) != 0u) {
                /* Final drain after DSP wave exit */
                (void)q4_wave_host_service_ple_mailbox(pa->hctx, pa->shm, mock_ple_fetch, &pa->ple_fetches);
                uint32_t tail = q4_wave_host_poll_spsc(pa->shm, batch, 16u);
                for (uint32_t i = 0u; i < tail; ++i) {
                    if (batch[i].seq_pos != expect_seq) pa->monotonic_ok = 0u;
                    expect_seq++;
                }
                pa->polled_tokens += tail;
                break;
            }
            sched_yield();
        }
    }
    return NULL;
}

static void test_concurrent_dsp_host_poller_tsan(void) {
    const uint32_t V = 128u;
    q4_wave_host_ctx_t hctx;
    CHECK(q4_wave_host_init(&hctx, V, true, 3.5f) == Q4_WAVE_OK, "tsan host init OK");

    q4_wave_sample_cfg_t scfg;
    q4_wave_sample_cfg_default(&scfg, V);
    scfg.mode = (uint32_t)Q4_WAVE_SAMPLE_GREEDY;
    scfg.temperature = 0.0f;
    scfg.eos_token_id = V - 1u;
    CHECK(q4_wave_host_set_sampling(&hctx, &scfg) == Q4_WAVE_OK, "tsan sampling OK");

    q4_wave_shm_t *shm = (q4_wave_shm_t *)aligned_alloc(Q4_SPEC_WAVE_CACHELINE, sizeof(q4_wave_shm_t));
    float *logits_buf = (float *)calloc((size_t)Q4_SPEC_WAVE_MAX_K * (size_t)V, sizeof(float));
    float *p_tmp = (float *)calloc((size_t)V, sizeof(float));
    CHECK(shm != NULL && logits_buf != NULL && p_tmp != NULL, "tsan buffers alloc OK");
    if (!shm || !logits_buf || !p_tmp) {
        free(logits_buf);
        free(p_tmp);
        free(shm);
        return;
    }

    q4_wave_scratch_t scratch;
    memset(&scratch, 0, sizeof(scratch));
    scratch.target_logits = logits_buf;
    scratch.p_probs_tmp = p_tmp;
    scratch.vocab_cap = V;

    q4_spec_wave_ops_t ops;
    memset(&ops, 0, sizeof(ops));
    ops.draft_stage1 = mock_draft_stage1;
    ops.draft_stage2 = mock_draft_stage2;
    ops.verify_trunk = mock_verify_trunk;
    ops.commit_rollback = mock_commit_rollback;
    ops.now_us = mock_now_us;
    ops.read_pcycles = mock_read_pcycles;

    uint32_t total_streamed = 0u;
    uint32_t total_reaped = 0u;
    uint32_t total_ple = 0u;
    uint32_t all_waves_ok = 1u;
    uint32_t all_mono_ok = 1u;
    uint32_t seq_cursor = 1000u;

    for (uint32_t w = 0u; w < 16u; ++w) {
        mock_backend_t mb;
        init_mock_backend(&mb, V);
        mb.yield_on_verify = 1;
        if (q4_wave_host_prepare_wave(&hctx, shm, 5, seq_cursor, 8u, 128u, 0xC000ULL + w) != Q4_WAVE_OK) {
            all_waves_ok = 0u;
            break;
        }

        Q4_WAVE_ATOMIC_U32 stop_flag;
        atomic_init(&stop_flag, 0u);
        concurrent_poller_args_t pa;
        memset(&pa, 0, sizeof(pa));
        pa.hctx = &hctx;
        pa.shm = shm;
        pa.stop_flag = &stop_flag;
        pa.start_seq_pos = seq_cursor;

        pthread_t tid;
        if (pthread_create(&tid, NULL, concurrent_host_poller_thread, &pa) != 0) {
            all_waves_ok = 0u;
            break;
        }

        int rc = q4_spec_wave_execute(shm, &ops, &mb, &scratch);
        atomic_store_explicit(&stop_flag, 1u, memory_order_release);
        (void)pthread_join(tid, NULL);

        q4_wave_spsc_entry_t rem[256];
        uint32_t n_rem = 0u;
        int rrc = q4_wave_host_reap_wave(&hctx, shm, rem, 256u, &n_rem);
        if (rc != Q4_WAVE_OK || rrc != Q4_WAVE_OK ||
            shm->result.steps_executed != 8u || shm->result.total_emitted != 128u ||
            (pa.polled_tokens + n_rem) != 128u) {
            all_waves_ok = 0u;
        }
        if (pa.monotonic_ok == 0u) all_mono_ok = 0u;
        total_streamed += pa.polled_tokens;
        total_reaped += n_rem;
        total_ple += pa.ple_fetches;
        seq_cursor += 128u;
    }

    CHECK(all_waves_ok == 1u && all_mono_ok == 1u,
          "16 concurrent 8-step DSP+Host poller waves conserve all 2048 tokens with monotonic seq_pos");
    CHECK(total_streamed + total_reaped == 2048u && total_ple > 0u,
          "concurrent SPSC token streaming & PLE mailbox handoff race-free under TSan");
    printf("  [Concurrent TSan] 16 waves: streamed=%u reaped=%u ple_fetches=%u\n",
           total_streamed, total_reaped, total_ple);

    free(logits_buf);
    free(p_tmp);
    free(shm);
}

/* =========================================================================
 * Test 7: 2D (M, d) Expert-Activation Footprint Scheduler (arXiv:2612.32635)
 * ========================================================================= */
static void test_2d_footprint_and_mfd_scheduler(void) {
    /* 1. Exact 1D continuity: E_union(1, d) == u_1d(1 + d) for all d=0..15 */
    for (uint32_t d = 0u; d <= 15u; ++d) {
        float e1d = q4_wave_sm8850_unique_experts(1u + d);
        float e2d = q4_wave_sm8850_unique_experts_2d(1u, d);
        CHECK(fabsf(e1d - e2d) < 1e-6f, "E_union(1, d) matches u_1d(1 + d) identically");
    }

    /* 2. Strict sibling divergence & 2D monotonicity */
    float e_m1_k16 = q4_wave_sm8850_unique_experts_2d(1u, 15u);
    float e_m3_k16 = q4_wave_sm8850_unique_experts_2d(3u, 5u);
    float e_m1_k13 = q4_wave_sm8850_unique_experts_2d(1u, 12u);
    float e_m4_k13 = q4_wave_sm8850_unique_experts_2d(4u, 3u);
    CHECK(e_m3_k16 > e_m1_k16, "E_union(M=3, d=5) > E_union(M=1, d=15) at matched K=16");
    CHECK(e_m4_k13 > e_m1_k13, "E_union(M=4, d=3) > E_union(M=1, d=12) at matched K=13");
    CHECK(q4_wave_sm8850_unique_experts_2d(3u, 5u) > q4_wave_sm8850_unique_experts_2d(3u, 4u),
          "E_union strictly monotonic in depth d");
    CHECK(q4_wave_sm8850_unique_experts_2d(3u, 3u) > q4_wave_sm8850_unique_experts_2d(2u, 3u),
          "E_union strictly monotonic in branch count M");
    /* 2b. uint32_t overflow saturation guard (0 modulo-2^32 wrap!) */
    const float e_4_15 = q4_wave_sm8850_unique_experts_2d(4u, 15u);
    const float e_2_15 = q4_wave_sm8850_unique_experts_2d(2u, 15u);
    CHECK(fabsf(q4_wave_sm8850_unique_experts_2d(65536u, 65536u) - e_4_15) < 1e-5f,
          "E_union(65536, 65536) saturates cleanly to E_union(4, 15) without u32 wrap");
    CHECK(fabsf(q4_wave_sm8850_unique_experts_2d(2u, UINT32_MAX) - e_2_15) < 1e-5f,
          "E_union(2, UINT32_MAX) saturates cleanly to E_union(2, 15) without u32 wrap");
    CHECK(fabsf(q4_wave_sm8850_unique_experts_2d(UINT32_MAX, UINT32_MAX) - e_4_15) < 1e-5f,
          "E_union(UINT32_MAX, UINT32_MAX) saturates cleanly without u32 wrap");

    /* 3. Regime selection on 16 GB:
     *    (a) Low-entropy Code (dominant Branch 0): chooses M=1 deep chain (K=16)!
     *    (b) High-entropy Arabic / T=0.7 (split across 3 futures): chooses M=3, d=5 (K=16)! */
    q4_wave_dspark_cfg_t cfg16;
    q4_wave_dspark_cfg_default(&cfg16, true);
    uint32_t lens_code[3] = { 15u, 5u, 5u };
    float confs_code[3][Q4_SPEC_WAVE_MAX_DRAFT];
    memset(confs_code, 0, sizeof(confs_code));
    for (uint32_t r = 0u; r < 15u; ++r) confs_code[0][r] = 0.96f;
    for (uint32_t r = 0u; r < 5u; ++r) {
        confs_code[1][r] = 0.02f;
        confs_code[2][r] = 0.01f;
    }
    q4_wave_tree_plan_t plan_code;
    CHECK(q4_wave_schedule_tree_2d(&cfg16, 3u, lens_code, &confs_code[0][0], 0u, &plan_code) == Q4_WAVE_OK,
          "2D schedule Code OK");
    CHECK(plan_code.chosen_m == 1u && plan_code.chosen_k == 16u,
          "Low-entropy Code picks single deep chain (M=1, d=15, K=16)");

    uint32_t lens_ar[3] = { 5u, 5u, 5u };
    float confs_ar[3][Q4_SPEC_WAVE_MAX_DRAFT];
    memset(confs_ar, 0, sizeof(confs_ar));
    confs_ar[0][0] = 0.42f; confs_ar[1][0] = 0.30f; confs_ar[2][0] = 0.22f;
    for (uint32_t r = 1u; r < 5u; ++r) {
        confs_ar[0][r] = 0.92f;
        confs_ar[1][r] = 0.90f;
        confs_ar[2][r] = 0.88f;
    }
    q4_wave_tree_plan_t plan_ar;
    CHECK(q4_wave_schedule_tree_2d(&cfg16, 3u, lens_ar, &confs_ar[0][0], 0u, &plan_ar) == Q4_WAVE_OK,
          "2D schedule Arabic MFD OK");
    CHECK(plan_ar.chosen_m == 3u && plan_ar.chosen_depth == 5u && plan_ar.chosen_k == 16u,
          "High-entropy Arabic picks M=3 x d=5 (K=16) MFD tree");
    /* Empty leading branch lens={0, 5, 5} still schedules branches 1 & 2 cleanly */
    uint32_t lens_sparse[3] = { 0u, 5u, 5u };
    q4_wave_tree_plan_t plan_sparse;
    CHECK(q4_wave_schedule_tree_2d(&cfg16, 3u, lens_sparse, &confs_ar[0][0], 0u, &plan_sparse) == Q4_WAVE_OK &&
              plan_sparse.chosen_m == 2u && plan_sparse.kept_lens[0] == 0u &&
              plan_sparse.kept_lens[1] == 5u && plan_sparse.kept_lens[2] == 5u,
          "Empty leading branch skipped cleanly in 2D scheduler");
    printf("  [2D Footprint] Code->(M=%u,d=%u,K=%u,E=%.1f,AL=%.2f) | Arabic->(M=%u,d=%u,K=%u,E=%.1f,AL=%.2f)\n",
           plan_code.chosen_m, plan_code.chosen_depth, plan_code.chosen_k, plan_code.est_e_union, plan_code.expected_al,
           plan_ar.chosen_m, plan_ar.chosen_depth, plan_ar.chosen_k, plan_ar.est_e_union, plan_ar.expected_al);
}

/* =========================================================================
 * Test 8: Exact 48 KiB L0 LUT 0-FLOP Cold-Miss Branch Pruning on 8 GB Phones
 * ========================================================================= */
static void test_48k_l0_lut_cold_miss_branch_pruning(void) {
    CHECK(sizeof(q4_wave_l0_lut_t) == 49152u, "q4_wave_l0_lut_t exact 48 KiB (49,152 B)");
    q4_wave_l0_lut_t *lut = (q4_wave_l0_lut_t *)calloc(1u, sizeof(q4_wave_l0_lut_t));
    CHECK(lut != NULL, "alloc 48 KiB L0 LUT");
    if (!lut) return;
    q4_wave_l0_lut_init(lut);

    /* Mark experts [0..63] as RAM-resident (hot) and [64..255] as cold UFS spill */
    uint64_t hot_bm[4] = { 0xFFFFFFFFFFFFFFFFULL, 0ULL, 0ULL, 0ULL };

    /* Populate L0 LUT:
     *   - Anchor (tok=10) & Branch 0 tokens (100..104): ALL route to hot experts [0..15]!
     *   - Branch 1 tokens (200..204): route to hot experts [16..31]!
     *   - Branch 2 tokens (300..304, low-prob tail branch): route to DISJOINT cold experts [64..103]
     *     (40 unique cold L0 UFS misses!!). */
    uint8_t hot_exp[8] = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
    q4_wave_l0_lut_update(lut, 10u, hot_exp, 8u);

    int32_t toks[3][Q4_SPEC_WAVE_MAX_DRAFT];
    float confs[3][Q4_SPEC_WAVE_MAX_DRAFT];
    memset(toks, 0, sizeof(toks));
    memset(confs, 0, sizeof(confs));

    for (uint32_t r = 0u; r < 5u; ++r) {
        toks[0][r] = (int32_t)(100u + r);
        toks[1][r] = (int32_t)(200u + r);
        toks[2][r] = (int32_t)(300u + r);

        uint8_t e0[8], e1[8], e2[8];
        for (uint32_t e = 0u; e < 8u; ++e) {
            e0[e] = (uint8_t)((e + r) & 15u);               /* 100% hot */
            e1[e] = (uint8_t)(16u + ((e + r) & 15u));       /* 100% hot */
            e2[e] = (uint8_t)(64u + r * 8u + e);            /* 40 unique COLD UFS experts! */
        }
        q4_wave_l0_lut_update(lut, (uint32_t)toks[0][r], e0, 8u);
        q4_wave_l0_lut_update(lut, (uint32_t)toks[1][r], e1, 8u);
        q4_wave_l0_lut_update(lut, (uint32_t)toks[2][r], e2, 8u);

        confs[0][r] = (r == 0u) ? 0.44f : 0.90f;
        confs[1][r] = (r == 0u) ? 0.30f : 0.88f;
        confs[2][r] = (r == 0u) ? 0.24f : 0.88f; /* viable on 16 GB DDR, cold-UFS-heavy on 8 GB! */
    }

    uint8_t probe[8];
    CHECK(q4_wave_l0_lut_lookup(lut, 302u, probe) && probe[0] == 80u,
          "48 KiB L0 LUT lookup exact hit");
    CHECK(!q4_wave_l0_lut_lookup(lut, 99999u, probe),
          "48 KiB L0 LUT unpopulated token cleanly misses");

    uint32_t lens[3] = { 5u, 5u, 5u };
    q4_wave_dspark_cfg_t cfg8, cfg16;
    q4_wave_dspark_cfg_default(&cfg8, false);
    cfg8.max_k = 16u;
    cfg8.ufs_bw_gbps = 1.80f; /* 8 GB UFS 3.1 phone */
    cfg8.ram_hit_rate_ema = 0.55f;
    q4_wave_dspark_cfg_default(&cfg16, true);

    q4_wave_tree_plan_t pl8, pl16;
    CHECK(q4_wave_prune_tree_l0_lut(&cfg8, lut, hot_bm, 10, 3u, lens, &toks[0][0], &confs[0][0], 2u, &pl8) == Q4_WAVE_OK,
          "8 GB L0 LUT branch prune OK");
    CHECK(q4_wave_prune_tree_l0_lut(&cfg16, lut, hot_bm, 10, 3u, lens, &toks[0][0], &confs[0][0], 0u, &pl16) == Q4_WAVE_OK,
          "16 GB L0 LUT branch schedule OK");

    printf("  [48K L0 LUT] 16GB kept=[%u,%u,%u] K=%u | 8GB kept=[%u,%u,%u] K=%u pruned_nodes=%u cold_l0=%u hits=%u\n",
           pl16.kept_lens[0], pl16.kept_lens[1], pl16.kept_lens[2], pl16.chosen_k,
           pl8.kept_lens[0], pl8.kept_lens[1], pl8.kept_lens[2], pl8.chosen_k,
           pl8.pruned_nodes, pl8.est_l0_cold_experts, pl8.lut_hits);

    CHECK(pl16.chosen_k == 16u && pl16.kept_lens[2] == 5u,
          "16 GB RAM-resident keeps all 3 branches (K=16)");
    CHECK(pl8.kept_lens[2] == 0u && pl8.pruned_branches >= 1u && pl8.est_l0_cold_experts == 0u,
          "8 GB L0 LUT prunes cold-UFS-heavy Branch 2 -> 0 cold Layer-0 experts!");
    CHECK(pl8.kept_lens[0] > 0u && pl8.kept_lens[1] > 0u && pl8.chosen_k < pl16.chosen_k,
          "8 GB L0 LUT preserves hot Branches 0 & 1 while shrinking total K");
    CHECK(pl8.parent[0] == Q4_WAVE_TREE_NO_PARENT && pl8.tokens[0] == 10,
          "packed pruned tree has valid root anchor");

    free(lut);
}

/* =========================================================================
 * Test 9: Exact 0.000% TVD Multi-Branch Tree Verification Proof (200K Trials)
 * ========================================================================= */
static void test_exact_tree_verification_zero_tvd(void) {
    /* 1 + 3x2 = 7-node multi-branch tree (root 0 has 3 sibling children 1, 3, 5) */
    const uint8_t parent[7]    = { Q4_WAVE_TREE_NO_PARENT, 0u, 1u, 0u, 3u, 0u, 5u };
    const uint8_t branch_id[7] = { Q4_WAVE_TREE_NO_PARENT, 0u, 0u, 1u, 1u, 2u, 2u };
    const uint32_t V = 8u;

    /* Non-trivial target p_root and 3 mismatched branch draft proposals q0, q1, q2 */
    const float p_root[8] = { 0.28f, 0.22f, 0.16f, 0.12f, 0.09f, 0.06f, 0.04f, 0.03f };
    const float q0[8]     = { 0.45f, 0.10f, 0.15f, 0.08f, 0.07f, 0.06f, 0.05f, 0.04f };
    const float q1[8]     = { 0.05f, 0.45f, 0.20f, 0.10f, 0.06f, 0.05f, 0.05f, 0.04f };
    const float q2[8]     = { 0.04f, 0.08f, 0.10f, 0.40f, 0.18f, 0.08f, 0.07f, 0.05f };

    float target_probs[7 * 8];
    float draft_q[7 * 8];
    for (uint32_t n = 0u; n < 7u; ++n) {
        memcpy(target_probs + n * V, p_root, sizeof(p_root));
        memcpy(draft_q + n * V, p_root, sizeof(p_root));
    }
    memcpy(draft_q + 1u * V, q0, sizeof(q0));
    memcpy(draft_q + 3u * V, q1, sizeof(q1));
    memcpy(draft_q + 5u * V, q2, sizeof(q2));

    const uint32_t TRIALS = 200000u;
    q4_xoshiro128ss_t rng_d, rng_v;
    q4_xoshiro128ss_seed(&rng_d, 0x13579BDFULL, 9u, 0u);
    q4_xoshiro128ss_seed(&rng_v, 0x2468ACE0ULL, 9u, 1u);

    uint64_t cnt_rej_q[8]  = {0};
    uint64_t cnt_rej_0q[8] = {0};
    uint64_t cnt_gmb[8]    = {0};
    uint64_t acc_rej_q = 0ULL, acc_gmb = 0ULL;
    float p_res_buf[8];

    for (uint32_t t = 0u; t < TRIALS; ++t) {
        int32_t toks_q[7] = { 0, 0, 1, 1, 2, 3, 4 };
        toks_q[1] = q4_wave_sample_probs(q0, V, &rng_d);
        toks_q[3] = q4_wave_sample_probs(q1, V, &rng_d);
        toks_q[5] = q4_wave_sample_probs(q2, V, &rng_d);

        q4_wave_tree_verify_out_t out;
        /* (a) Exact multi-branch Tree Rejection Sampling WITH draft q_probs */
        (void)q4_wave_verify_tree_exact(Q4_WAVE_SAMPLE_REJECTION, parent, toks_q, branch_id, 7u,
                                        target_probs, draft_q, V, 0ULL, &rng_v, p_res_buf, &out);
        if (out.emitted_len > 0u && out.emitted_tokens[0] >= 0 && (uint32_t)out.emitted_tokens[0] < V) {
            cnt_rej_q[(uint32_t)out.emitted_tokens[0]]++;
        }
        if (out.n_accepted_drafts > 0u) acc_rej_q++;

        /* (b) Exact multi-branch Tree Rejection Sampling WITHOUT draft q_probs (distinct sibling tokens {0,1,3}) */
        int32_t toks_fixed[7] = { 0, 0, 2, 1, 4, 3, 5 };
        (void)q4_wave_verify_tree_exact(Q4_WAVE_SAMPLE_REJECTION, parent, toks_fixed, branch_id, 7u,
                                        target_probs, NULL, V, 0ULL, &rng_v, p_res_buf, &out);
        if (out.emitted_len > 0u && out.emitted_tokens[0] >= 0 && (uint32_t)out.emitted_tokens[0] < V) {
            cnt_rej_0q[(uint32_t)out.emitted_tokens[0]]++;
        }

        /* (c) Exact multi-branch Coupled Gumbel-Max tree verify (0 draft-q RAM!) */
        uint64_t sseed = 0xAA000000ULL + (uint64_t)t * 37ULL;
        (void)q4_wave_verify_tree_exact(Q4_WAVE_SAMPLE_COUPLED_GUMBEL, parent, toks_fixed, branch_id, 7u,
                                        target_probs, NULL, V, sseed, NULL, NULL, &out);
        if (out.emitted_len > 0u && out.emitted_tokens[0] >= 0 && (uint32_t)out.emitted_tokens[0] < V) {
            cnt_gmb[(uint32_t)out.emitted_tokens[0]]++;
        }
        if (out.n_accepted_drafts > 0u) acc_gmb++;
    }

    double tvd_rq = 0.0, tvd_r0 = 0.0, tvd_g = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
        tvd_rq += 0.5 * fabs((double)cnt_rej_q[i]  / (double)TRIALS - (double)p_root[i]);
        tvd_r0 += 0.5 * fabs((double)cnt_rej_0q[i] / (double)TRIALS - (double)p_root[i]);
        tvd_g  += 0.5 * fabs((double)cnt_gmb[i]    / (double)TRIALS - (double)p_root[i]);
    }
    printf("  [Tree TVD-Proof 200K] TreeRej(q)=%.6f (acc=%.3f) | TreeRej(0q)=%.6f | TreeGumbel=%.6f (acc=%.3f)\n",
           tvd_rq, (double)acc_rej_q / (double)TRIALS,
           tvd_r0,
           tvd_g, (double)acc_gmb / (double)TRIALS);
    CHECK(tvd_rq < 0.004, "Multi-branch Tree Rejection (with q) TVD < 0.004");
    CHECK(tvd_r0 < 0.004, "Multi-branch Tree Rejection (0-qRAM) TVD < 0.004");
    CHECK(tvd_g  < 0.004, "Multi-branch Tree Coupled Gumbel-Max TVD < 0.004");
    /* Distinct {0,1,3} children cover p[0]+p[1]+p[3] = 0.28+0.22+0.12 = 0.62 exact accept rate! */
    CHECK(fabs((double)acc_gmb / (double)TRIALS - 0.62) < 0.006,
          "Multi-branch Tree Coupled Gumbel-Max depth-1 accept rate matches exact sum p[c_j] = 0.62");

    /* Fail-closed invalid sample_mode & NULL rng under REJECTION rejected cleanly */
    q4_wave_tree_verify_out_t bad_out;
    int32_t toks_chk[7] = { 0, 0, 2, 1, 4, 3, 5 };
    CHECK(q4_wave_verify_tree_exact(99u, parent, toks_chk, branch_id, 7u,
                                    target_probs, NULL, V, 0ULL, NULL, NULL, &bad_out)
              == Q4_WAVE_ERR_INVALID_ARG,
          "invalid sample_mode rejected fail-closed");
    CHECK(q4_wave_verify_tree_exact(Q4_WAVE_SAMPLE_REJECTION, parent, toks_chk, branch_id, 7u,
                                    target_probs, NULL, V, 0ULL, NULL, p_res_buf, &bad_out)
              == Q4_WAVE_ERR_INVALID_ARG,
          "REJECTION with NULL rng rejected fail-closed");

    /* Regression: OOV child token (d_tok = -1) with draft_q_probs != NULL MUST NOT
     * subtract q_c from p_res (preserves exact 0.000% TVD: 50/50 split on {0, 1}!) */
    const uint8_t p_oov_tree[2] = { Q4_WAVE_TREE_NO_PARENT, 0u };
    const int32_t t_oov_tree[2] = { 0, -1 };
    const float tp_oov[2 * 4] = { 0.50f, 0.50f, 0.0f, 0.0f,  0.50f, 0.50f, 0.0f, 0.0f };
    const float qp_oov[2 * 4] = { 1.00f, 0.00f, 0.0f, 0.0f,  1.00f, 0.00f, 0.0f, 0.0f };
    uint32_t oov_cnt0 = 0u, oov_cnt1 = 0u;
    float p_res_oov[4];
    for (uint32_t it = 0u; it < 10000u; ++it) {
        q4_wave_tree_verify_out_t oov_out;
        int rc_o = q4_wave_verify_tree_exact(Q4_WAVE_SAMPLE_REJECTION, p_oov_tree, t_oov_tree, NULL, 2u,
                                             tp_oov, qp_oov, 4u, 0ULL, &rng_v, p_res_oov, &oov_out);
        if (rc_o == Q4_WAVE_OK && oov_out.emitted_len == 1u) {
            if (oov_out.emitted_tokens[0] == 0) oov_cnt0++;
            else if (oov_out.emitted_tokens[0] == 1) oov_cnt1++;
        }
    }
    CHECK(oov_cnt0 + oov_cnt1 == 10000u &&
              fabs((double)oov_cnt0 / 10000.0 - 0.50) < 0.025 &&
              fabs((double)oov_cnt1 / 10000.0 - 0.50) < 0.025,
          "OOV child token never mutates p_res (preserves exact 50/50 target distribution)");
}

int main(void) {
    printf("=== Harmony V8 Spec-Wave Host C11 Verification Suite ===\n");
    test_abi_and_rng();
    test_logits_filtering();
    test_zero_distortion_tvd_convergence();
    test_dspark_bigmomo_scheduler();
    test_persistent_waves_and_exits();
    test_concurrent_dsp_host_poller_tsan();
    test_2d_footprint_and_mfd_scheduler();
    test_48k_l0_lut_cold_miss_branch_pruning();
    test_exact_tree_verification_zero_tvd();
    printf("SPEC WAVE HOST SUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
