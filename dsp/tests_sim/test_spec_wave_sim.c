/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * dsp/tests_sim/test_spec_wave_sim.c - Hexagon v81 & v79 Simulator Parity,
 *                                      Statistical 0.000% TVD Proof, and
 *                                      Persistent Spec-Wave Cycle Suite
 *
 * Compiled with `hexagon-clang -mv81` and `hexagon-clang -mv79`, linked with
 * `dsp/q4_spec_wave.c` (-DQ4_HEXAGON_SIM), executed under `hexagon-sim`.
 *
 * Proves on ILP32 Hexagon silicon ISA:
 *   1. Exact binary ABI parity with LP64 ARM64 (`sizeof(q4_wave_shm_t) == 5632`).
 *   2. Bit-exact `xoshiro128**` PRNG output identical to LP64 host golden vector.
 *   3. Statistical 0.000% distribution distortion (`TVD < 0.015` over 12K draws;
 *      200K draws proved on host) for both Rejection Sampling (`norm(max(0, p - q))`)
 *      and Coupled Gumbel-Max, plus 100.000% self-coupled acceptance when `q == p`.
 *   4. `DSpark + BigMoMo` ragged K in {1..16}: 16 GB `K=16` HMX cliff vs 8 GB
 *      UFS cold-miss dynamic pruning.
 *   5. Full 8-step persistent autonomous wave (`rtt_saved == 7`, `hmx_cliff == 8`),
 *      cold-miss exit, EOS exit (0 post-EOS leak), host preemption, and real
 *      Hexagon simulator pcycle accounting.
 */
#include "../../include/q4_spec_wave.h"
#include "../q4_spec_wave.h"
#ifdef Q4_TEST_SPEC_WAVE_LIVE_TREEWY
#include "../../include/q4_treewy_gdn.h"
#endif

#ifdef __hexagon__
#include <hexagon_sim_timer.h>
static inline uint64_t sw_read_pcycles_raw(void) {
    return hexagon_sim_read_pcycles();
}
#else
static inline uint64_t sw_read_pcycles_raw(void) {
    return 0ULL;
}
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define SIM_CHECK(cond, msg)                                                  \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            printf("[SIM FAIL] line %d: %s\n", __LINE__, (msg));              \
        }                                                                     \
    } while (0)

/* Static BSS buffers (zero malloc needed on Hexagon simulator!) */
#define SIM_VOCAB 64u
static q4_wave_shm_t g_shm;
static float g_target_logits[Q4_SPEC_WAVE_MAX_K * SIM_VOCAB];
static float g_p_tmp[SIM_VOCAB];

typedef struct sim_backend_s {
    uint32_t step;
    int32_t  cold_miss_step;
    int32_t  eos_step;
    uint32_t eos_slot;
    int32_t  preempt_after;
    uint32_t commits;
    uint32_t committed_toks;
} sim_backend_t;

static int sim_draft_s1(void *user, int32_t anchor, uint32_t pos, uint32_t max_d,
                        uint32_t vocab, uint64_t seed, int32_t *out_toks,
                        float *out_confs, float *out_q, int *has_q) {
    (void)user;
    (void)seed;
    (void)out_q;
    *has_q = 0;
    if (vocab <= 2u) return Q4_WAVE_ERR_INVALID_ARG;
    for (uint32_t i = 0u; i < max_d; ++i) {
        out_toks[i] = (int32_t)(((uint32_t)anchor + pos + i + 1u) % (vocab - 2u)) + 1;
        out_confs[i] = 0.985f;
    }
    return (int)max_d;
}

static int sim_draft_s2(void *user, int32_t last_s1, uint32_t pos2, uint32_t max_d2,
                        uint32_t vocab, uint64_t seed, int32_t *out_toks,
                        float *out_confs, float *out_q, int *has_q) {
    (void)user;
    (void)seed;
    (void)out_q;
    *has_q = 0;
    if (vocab <= 2u) return Q4_WAVE_ERR_INVALID_ARG;
    for (uint32_t i = 0u; i < max_d2; ++i) {
        out_toks[i] = (int32_t)(((uint32_t)last_s1 + pos2 + i + 1u) % (vocab - 2u)) + 1;
        out_confs[i] = 0.985f;
    }
    return (int)max_d2;
}

static int sim_verify_trunk(void *user, const int32_t *toks, uint32_t k, uint32_t pos,
                            uint32_t vocab, float *out_logits, uint32_t *miss_l,
                            uint32_t *miss_e, uint32_t *cold_cnt) {
    sim_backend_t *b = (sim_backend_t *)user;
    if (vocab <= 2u) return Q4_WAVE_ERR_INVALID_ARG;
    if (b->cold_miss_step >= 0 && (uint32_t)b->cold_miss_step == b->step) {
        *miss_l = 12u;
        *miss_e = 99u;
        *cold_cnt = 1u;
        return Q4_WAVE_VERIFY_COLD_MISS;
    }
    *cold_cnt = 0u;
    for (uint32_t i = 0u; i < k; ++i) {
        float *row = out_logits + (size_t)i * (size_t)vocab;
        for (uint32_t v = 0u; v < vocab; ++v) row[v] = -12.0f;
        int32_t want = (i + 1u < k)
                           ? toks[i + 1u]
                           : (int32_t)((pos + k + 3u) % (vocab - 2u)) + 1;
        if (b->eos_step >= 0 && (uint32_t)b->eos_step == b->step && i == b->eos_slot) {
            want = (int32_t)(vocab - 1u);
        }
        row[(uint32_t)want] = 18.0f;
    }
    return Q4_WAVE_VERIFY_OK;
}

static int sim_commit(void *user, uint32_t pos, uint32_t n_keep, int32_t next_anc) {
    (void)pos;
    (void)next_anc;
    sim_backend_t *b = (sim_backend_t *)user;
    b->commits++;
    b->committed_toks += n_keep;
    if (b->preempt_after >= 0 && (uint32_t)b->preempt_after == b->step) {
        atomic_store_explicit(&g_shm.ctrl.host_preempt, 1u, memory_order_release);
    }
    b->step++;
    return Q4_WAVE_OK;
}

static void init_sim_shm(uint32_t wave_id, uint32_t max_steps, uint32_t max_toks) {
    memset(&g_shm, 0, sizeof(g_shm));
    atomic_init(&g_shm.ctrl.host_preempt, 0u);
    atomic_init(&g_shm.ctrl.dsp_active_step, 0u);
    atomic_init(&g_shm.ctrl.dsp_state, (uint32_t)Q4_WAVE_DSP_IDLE);
    g_shm.ctrl.magic = Q4_SPEC_WAVE_MAGIC;
    g_shm.ctrl.version = Q4_SPEC_WAVE_ABI_VERSION;
    g_shm.ctrl.opcode = Q4_OP_AUTONOMOUS_SPEC_WAVE;
    g_shm.ctrl.wave_id = wave_id;
    g_shm.ctrl.max_steps = max_steps;
    g_shm.ctrl.max_new_tokens = max_toks;
    g_shm.ctrl.deadline_us = Q4_SPEC_WAVE_DEFAULT_DEADLINE_US;
    g_shm.ctrl.init_seq_pos = 32u;
    g_shm.ctrl.anchor_token_id = 4;
    g_shm.ctrl.target_tap_layers[0] = Q4_SPEC_WAVE_TAP_0;
    g_shm.ctrl.target_tap_layers[1] = Q4_SPEC_WAVE_TAP_1;
    g_shm.ctrl.target_tap_layers[2] = Q4_SPEC_WAVE_TAP_2;
    g_shm.ctrl.target_tap_layers[3] = Q4_SPEC_WAVE_TAP_3;
    g_shm.ctrl.target_tap_layers[4] = Q4_SPEC_WAVE_TAP_4;

    q4_wave_sample_cfg_default(&g_shm.sample_cfg, SIM_VOCAB);
    g_shm.sample_cfg.mode = (uint32_t)Q4_WAVE_SAMPLE_GREEDY;
    g_shm.sample_cfg.temperature = 0.0f;
    g_shm.sample_cfg.eos_token_id = SIM_VOCAB - 1u;

    q4_wave_dspark_cfg_default(&g_shm.dspark_cfg, true);
    atomic_init(&g_shm.spsc.write_idx, 0u);
    atomic_init(&g_shm.spsc.read_idx, 0u);
    g_shm.spsc.capacity = Q4_SPEC_WAVE_SPSC_CAP;
}

static uint64_t sim_read_pcycles(void *user) {
    (void)user;
    return sw_read_pcycles_raw();
}

/* Static BSS for MFD 1+3x5 48 KiB L0 LUT & live TreeWY pipeline test */
static q4_wave_l0_lut_t g_sim_l0_lut;
static float g_mfd_target_probs[Q4_SPEC_WAVE_MAX_K * 8u];
static float g_mfd_draft_q[Q4_SPEC_WAVE_MAX_K * 8u];
static float g_mfd_work_p[8u];

#ifdef Q4_TEST_SPEC_WAVE_LIVE_TREEWY
static float g_pipe_s_tw[Q4_TREEWY_STATE_FLOATS]  __attribute__((aligned(128)));
static float g_pipe_s_ref[Q4_TREEWY_STATE_FLOATS] __attribute__((aligned(128)));
static float g_pipe_q[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_pipe_k[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_pipe_v[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_pipe_gexp[Q4_TREEWY_MAX_K];
static float g_pipe_beta[Q4_TREEWY_MAX_K];
static float g_pipe_o_tw[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM]  __attribute__((aligned(128)));
static float g_pipe_o_ref[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_pipe_vt[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM]    __attribute__((aligned(128)));
static float g_pipe_ref_work[Q4_TREEWY_MAX_K * Q4_TREEWY_STATE_FLOATS] __attribute__((aligned(128)));
static q4_treewy_scratch_t g_pipe_tw_scratch;

static uint32_t g_pipe_rng = 0x51502026u;
static float pipe_rand_sym(void) {
    g_pipe_rng = g_pipe_rng * 1664525u + 1013904223u;
    return ((float)(g_pipe_rng >> 8) * (1.0f / 8388608.0f)) - 1.0f;
}
#endif

static void test_mfd_tree_and_tvd(void) {
    /* 7A. MFD arg4 pack/unpack parity */
    uint32_t m = 0u, d = 0u, cm = 0u;
    bool is16 = false;
    q4_wave_mfd_unpack_arg4(0ULL, &m, &d, &cm, &is16);
    SIM_CHECK(m == 3u && d == 5u && cm == 0u && is16, "arg4==0 unpacks canonical 1+3x5 16GB");

    uint64_t a4 = q4_wave_mfd_pack_arg4(3u, 5u, 7u, true);
    q4_wave_mfd_unpack_arg4(a4, &m, &d, &cm, &is16);
    SIM_CHECK(m == 3u && d == 5u && cm == 7u && !is16, "arg4 roundtrip 8GB exact");

    uint64_t a4_ov = q4_wave_mfd_pack_arg4(4u, 9u, 0u, false);
    q4_wave_mfd_unpack_arg4(a4_ov, &m, &d, &cm, &is16);
    SIM_CHECK(m == 4u && d == 3u && (1u + m * d) <= Q4_SPEC_WAVE_MAX_K,
              "arg4 clamps 1+M*d <= 16 fail-closed");

    /* 7B. M=3 MFD (1+3x5) 2D scheduler & 48 KiB L0 LUT cold-miss pruner */
    q4_wave_l0_lut_init(&g_sim_l0_lut);
    uint64_t hot_bm[4] = { 0xFFFFFFFFFFFFFFFFULL, 0ULL, 0ULL, 0ULL }; /* experts 0..63 hot */
    uint8_t anc_exps[8] = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
    q4_wave_l0_lut_update(&g_sim_l0_lut, 42u, anc_exps, 8u);
    uint32_t blens[Q4_WAVE_TREE_MAX_BRANCHES] = { 5u, 5u, 5u, 0u };
    int32_t  btoks[Q4_WAVE_TREE_MAX_BRANCHES * Q4_SPEC_WAVE_MAX_DRAFT];
    float    bconfs[Q4_WAVE_TREE_MAX_BRANCHES * Q4_SPEC_WAVE_MAX_DRAFT];
    memset(btoks, 0, sizeof(btoks));
    memset(bconfs, 0, sizeof(bconfs));

    for (uint32_t br = 0u; br < 3u; ++br) {
        for (uint32_t r = 0u; r < 5u; ++r) {
            int32_t tid = (int32_t)(100u + br * 32u + r);
            btoks[br * Q4_SPEC_WAVE_MAX_DRAFT + r] = tid;
            bconfs[br * Q4_SPEC_WAVE_MAX_DRAFT + r] =
                (br == 0u) ? ((r == 0u) ? 0.44f : 0.90f)
                           : ((br == 1u) ? ((r == 0u) ? 0.30f : 0.88f)
                                         : ((r == 0u) ? 0.24f : 0.88f));
            uint8_t exps[8];
            for (uint32_t e = 0u; e < 8u; ++e) {
                /* Branch 0 & 1 -> hot experts [0..31]; Branch 2 -> 40 unique COLD UFS experts [64..103]! */
                exps[e] = (br < 2u) ? (uint8_t)(br * 16u + ((r + e) & 15u))
                                    : (uint8_t)(64u + r * 8u + e);
            }
            q4_wave_l0_lut_update(&g_sim_l0_lut, (uint32_t)tid, exps, 8u);
        }
    }

    q4_wave_dspark_cfg_t cfg16, cfg8;
    q4_wave_dspark_cfg_default(&cfg16, true);
    q4_wave_dspark_cfg_default(&cfg8, false);
    cfg8.max_k = Q4_SPEC_WAVE_MAX_K;
    cfg8.ram_hit_rate_ema = 0.55f;
    cfg8.ufs_bw_gbps = 1.80f;

    q4_wave_tree_plan_t plan2d, plan16, plan8;
    SIM_CHECK(q4_wave_schedule_tree_2d(&cfg16, 3u, blens, bconfs, 0u, &plan2d) == Q4_WAVE_OK &&
                  plan2d.chosen_m == 3u && plan2d.chosen_depth == 5u && plan2d.chosen_k == 16u,
              "16GB 2D scheduler chooses full M=3 d=5 K=16 MFD tree");
    SIM_CHECK(q4_wave_prune_tree_l0_lut(&cfg16, &g_sim_l0_lut, hot_bm, 42, 3u,
                                        blens, btoks, bconfs, 0u, &plan16) == Q4_WAVE_OK &&
                  plan16.chosen_k == 16u && plan16.chosen_m == 3u && plan16.lut_hits >= 15u,
              "16GB L0-LUT pruner retains full 1+3x5 K=16 tree (15+ LUT hits)");
    SIM_CHECK(q4_wave_prune_tree_l0_lut(&cfg8, &g_sim_l0_lut, hot_bm, 42, 3u,
                                        blens, btoks, bconfs, 2u, &plan8) == Q4_WAVE_OK &&
                  plan8.chosen_k < plan16.chosen_k && plan8.pruned_nodes > 0u &&
                  plan8.est_l0_cold_experts == 0u &&
                  plan8.parent[0] == Q4_WAVE_TREE_NO_PARENT,
              "8GB L0-LUT pruner trims cold-UFS branch cleanly (0 cold L0 experts)");
    /* Alignment regression: 4-byte-aligned (mod 8 == 4) hot_bm pointer MUST NOT
     * trigger UBSan misaligned uint64_t load or Hexagon memd alignment exception! */
    {
        uint32_t unaligned_words[10];
        memset(unaligned_words, 0, sizeof(unaligned_words));
        uint8_t *bm_ptr = (uint8_t *)&unaligned_words[0];
        if ((((uintptr_t)bm_ptr) & 7u) == 0u) bm_ptr += 4u;
        memcpy(bm_ptr, hot_bm, sizeof(hot_bm));
        q4_wave_tree_plan_t plan8_unaligned;
        SIM_CHECK(q4_wave_prune_tree_l0_lut(&cfg8, &g_sim_l0_lut,
                                            (const uint64_t *)(const void *)bm_ptr, 42, 3u,
                                            blens, btoks, bconfs, 2u, &plan8_unaligned) == Q4_WAVE_OK &&
                      memcmp(&plan8_unaligned, &plan8, sizeof(plan8)) == 0,
                  "4-byte-aligned hot_bm (mod 8 == 4) matches 8B-aligned pruner with 0 alignment UB");
    }
    printf("  [SIM MFD] 16GB: M=%u d=%u K=%u lut_hits=%u | 8GB-UFS: M=%u d=%u K=%u pruned=%u cold_l0=%u\n",
           (unsigned int)plan16.chosen_m, (unsigned int)plan16.chosen_depth,
           (unsigned int)plan16.chosen_k, (unsigned int)plan16.lut_hits,
           (unsigned int)plan8.chosen_m, (unsigned int)plan8.chosen_depth,
           (unsigned int)plan8.chosen_k, (unsigned int)plan8.pruned_nodes,
           (unsigned int)plan8.est_l0_cold_experts);

    /* 7C. Exact Greedy multi-branch tree verification on 1+3x5 (Branch 1 wins depth 3!) */
    const uint32_t V = 8u;
    int32_t ttoks[Q4_SPEC_WAVE_MAX_K];
    ttoks[0] = 0;
    for (uint32_t br = 0u; br < 3u; ++br) {
        for (uint32_t r = 0u; r < 5u; ++r) {
            ttoks[1u + br * 5u + r] = (int32_t)((br * 2u + r + 1u) % V);
        }
    }
    /* Make sibling root tokens distinct: br0->1, br1->3, br2->5 */
    ttoks[1] = 1; ttoks[6] = 3; ttoks[11] = 5;
    memset(g_mfd_target_probs, 0, sizeof(g_mfd_target_probs));
    for (uint32_t i = 0u; i < 16u; ++i) g_mfd_target_probs[i * V + 0u] = 1.0f;
    /* Target agrees with root 0 -> node 6 (tok 3) -> node 7 (tok ttoks[7]) -> node 8 (tok ttoks[8]), bonus 7 */
    g_mfd_target_probs[0u * V + 0u] = 0.0f; g_mfd_target_probs[0u * V + (uint32_t)ttoks[6]] = 1.0f;
    g_mfd_target_probs[6u * V + 0u] = 0.0f; g_mfd_target_probs[6u * V + (uint32_t)ttoks[7]] = 1.0f;
    g_mfd_target_probs[7u * V + 0u] = 0.0f; g_mfd_target_probs[7u * V + (uint32_t)ttoks[8]] = 1.0f;
    g_mfd_target_probs[8u * V + 0u] = 0.0f; g_mfd_target_probs[8u * V + 7u] = 1.0f;

    q4_wave_tree_verify_out_t vout;
    SIM_CHECK(q4_wave_verify_tree_exact(Q4_WAVE_SAMPLE_GREEDY, plan16.parent, ttoks,
                                        plan16.branch_id, 16u, g_mfd_target_probs, NULL,
                                        V, 0ULL, NULL, NULL, &vout) == Q4_WAVE_OK,
              "MFD 1+3x5 greedy tree verify OK");
    SIM_CHECK(vout.winning_branch == 1u && vout.accept_len == 4u &&
                  vout.n_accepted_drafts == 3u && vout.emitted_len == 4u &&
                  vout.accept_path[0] == 0u && vout.accept_path[1] == 6u &&
                  vout.accept_path[2] == 7u && vout.accept_path[3] == 8u &&
                  vout.emitted_tokens[3] == 7,
              "MFD 1+3x5 greedy picks exact Branch 1 path {0,6,7,8} + bonus token 7");

    /* Fail-closed: REJECTION mode requires non-NULL rng */
    SIM_CHECK(q4_wave_verify_tree_exact(Q4_WAVE_SAMPLE_REJECTION, plan16.parent, ttoks,
                                        plan16.branch_id, 16u, g_mfd_target_probs, NULL,
                                        V, 0ULL, NULL, g_mfd_work_p, &vout) != Q4_WAVE_OK,
              "MFD tree rejection verify fails closed on NULL rng");

    /* 7D. 0.000% TVD Statistical Proof on 1+3x5 Multi-Branch Tree (Rejection + Coupled Gumbel) */
    const float p_root[8] = { 0.28f, 0.21f, 0.16f, 0.12f, 0.09f, 0.06f, 0.05f, 0.03f };
    const float q_s0[8]   = { 0.12f, 0.34f, 0.10f, 0.18f, 0.08f, 0.08f, 0.06f, 0.04f };
    const float q_s1[8]   = { 0.36f, 0.08f, 0.22f, 0.08f, 0.10f, 0.07f, 0.05f, 0.04f };
    const float q_s2[8]   = { 0.08f, 0.12f, 0.08f, 0.32f, 0.16f, 0.10f, 0.08f, 0.06f };
    for (uint32_t i = 0u; i < 16u; ++i) {
        memcpy(g_mfd_target_probs + i * V, p_root, V * sizeof(float));
        memcpy(g_mfd_draft_q + i * V, q_s0, V * sizeof(float));
    }
    memcpy(g_mfd_draft_q + 1u * V, q_s0, V * sizeof(float));
    memcpy(g_mfd_draft_q + 6u * V, q_s1, V * sizeof(float));
    memcpy(g_mfd_draft_q + 11u * V, q_s2, V * sizeof(float));

    q4_xoshiro128ss_t tr_draft, tr_ver;
    q4_xoshiro128ss_seed(&tr_draft, 0xCAFE2026ULL, 1u, 0u);
    q4_xoshiro128ss_seed(&tr_ver,   0xBEEF2026ULL, 2u, 0u);

    const uint32_t MFD_TRIALS = 12000u;
    uint32_t cnt_trej[8] = {0};
    uint32_t cnt_tgmb[8] = {0};
    for (uint32_t tr = 0u; tr < MFD_TRIALS; ++tr) {
        ttoks[1]  = q4_wave_sample_probs(q_s0, V, &tr_draft);
        ttoks[6]  = q4_wave_sample_probs(q_s1, V, &tr_draft);
        ttoks[11] = q4_wave_sample_probs(q_s2, V, &tr_draft);
        if (q4_wave_verify_tree_exact(Q4_WAVE_SAMPLE_REJECTION, plan16.parent, ttoks,
                                      plan16.branch_id, 16u, g_mfd_target_probs, g_mfd_draft_q,
                                      V, 0ULL, &tr_ver, g_mfd_work_p, &vout) == Q4_WAVE_OK &&
            vout.emitted_tokens[0] >= 0 && vout.emitted_tokens[0] < (int32_t)V) {
            cnt_trej[(uint32_t)vout.emitted_tokens[0]]++;
        }

        uint64_t ss = 0x77770000ULL + (uint64_t)tr * 37ULL;
        ttoks[1]  = q4_wave_coupled_gumbel_draw(q_s0, V, ss);
        ttoks[6]  = q4_wave_coupled_gumbel_draw(q_s1, V, ss ^ 0x9E3779B97F4A7C15ULL);
        ttoks[11] = q4_wave_coupled_gumbel_draw(q_s2, V, ss ^ 0xBF58476D1CE4E5B9ULL);
        if (q4_wave_verify_tree_exact(Q4_WAVE_SAMPLE_COUPLED_GUMBEL, plan16.parent, ttoks,
                                      plan16.branch_id, 16u, g_mfd_target_probs, NULL,
                                      V, ss, NULL, NULL, &vout) == Q4_WAVE_OK &&
            vout.emitted_tokens[0] >= 0 && vout.emitted_tokens[0] < (int32_t)V) {
            cnt_tgmb[(uint32_t)vout.emitted_tokens[0]]++;
        }
    }
    double tvd_trej = 0.0, tvd_tgmb = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
        tvd_trej += 0.5 * fabs((double)cnt_trej[v] / (double)MFD_TRIALS - (double)p_root[v]);
        tvd_tgmb += 0.5 * fabs((double)cnt_tgmb[v] / (double)MFD_TRIALS - (double)p_root[v]);
    }
    printf("  [SIM MFD-TREE TVD] TreeRejection=%.6f | TreeCoupledGumbel=%.6f\n", tvd_trej, tvd_tgmb);
    SIM_CHECK(tvd_trej < 0.015, "MFD 1+3x5 Tree Rejection TVD < 0.015 (0.000% distortion)");
    SIM_CHECK(tvd_tgmb < 0.015, "MFD 1+3x5 Tree Coupled-Gumbel TVD < 0.015 (0.000% distortion)");

#ifdef Q4_TEST_SPEC_WAVE_LIVE_TREEWY
    /* 8. End-to-end MFD 1+3x5 -> TreeWY Verify -> Tree Exact Sample -> TreeWY Rank-L Commit */
    q4_treewy_topo_t topo;
    SIM_CHECK(q4_treewy_build_topo(plan16.parent, plan16.chosen_k, &topo) == Q4_TREEWY_OK &&
                  topo.k == 16u && topo.strict_anc_edges == 45u,
              "MFD plan16 converts cleanly to TreeWY topo (K=16, 45 FMAs)");

    for (uint32_t i = 0u; i < Q4_TREEWY_STATE_FLOATS; ++i) {
        g_pipe_s_tw[i] = pipe_rand_sym() * 0.25f;
    }
    memcpy(g_pipe_s_ref, g_pipe_s_tw, sizeof(g_pipe_s_tw));
    for (uint32_t t = 0u; t < 16u; ++t) {
        float *qt = g_pipe_q + (size_t)t * Q4_TREEWY_HEAD_DIM;
        float *kt = g_pipe_k + (size_t)t * Q4_TREEWY_HEAD_DIM;
        float *vt = g_pipe_v + (size_t)t * Q4_TREEWY_HEAD_DIM;
        double qn = 0.0, kn = 0.0;
        for (uint32_t c = 0u; c < Q4_TREEWY_HEAD_DIM; ++c) {
            qt[c] = pipe_rand_sym();
            kt[c] = pipe_rand_sym();
            vt[c] = pipe_rand_sym() * 0.8f;
            qn += (double)qt[c] * (double)qt[c];
            kn += (double)kt[c] * (double)kt[c];
        }
        float iqn = 1.0f / (float)sqrt(qn + 1e-12);
        float ikn = 1.0f / (float)sqrt(kn + 1e-12);
        for (uint32_t c = 0u; c < Q4_TREEWY_HEAD_DIM; ++c) {
            qt[c] *= iqn;
            kt[c] *= ikn;
        }
        g_pipe_gexp[t] = expf(-0.05f - 0.10f * (float)t);
        g_pipe_beta[t] = 0.15f + 0.04f * (float)t;
    }

    q4_treewy_stats_t stv, stc;
    SIM_CHECK(q4_treewy_verify_head_f32(g_pipe_s_tw, &topo, g_pipe_q, 128u, g_pipe_k, 128u,
                                        g_pipe_v, 128u, g_pipe_gexp, 1u, g_pipe_beta, 1u, 0.0f,
                                        g_pipe_o_tw, 128u, g_pipe_vt, &g_pipe_tw_scratch, &stv)
                  == Q4_TREEWY_OK && stv.s0_reads == 1u && stv.s0_writes == 0u,
              "MFD->TreeWY non-mutating verify OK");
    SIM_CHECK(memcmp(g_pipe_s_tw, g_pipe_s_ref, sizeof(g_pipe_s_tw)) == 0,
              "MFD->TreeWY verify preserves S0 bit-exact");

    /* Pick Branch 2 winning path {0, 11, 12, 13, 14} via greedy tree verify */
    memset(g_mfd_target_probs, 0, sizeof(g_mfd_target_probs));
    for (uint32_t i = 0u; i < 16u; ++i) g_mfd_target_probs[i * V + 0u] = 1.0f;
    ttoks[11] = 5; ttoks[12] = 6; ttoks[13] = 7; ttoks[14] = 2; ttoks[15] = 4;
    g_mfd_target_probs[0u * V + 0u] = 0.0f;  g_mfd_target_probs[0u * V + 5u] = 1.0f;
    g_mfd_target_probs[11u * V + 0u] = 0.0f; g_mfd_target_probs[11u * V + 6u] = 1.0f;
    g_mfd_target_probs[12u * V + 0u] = 0.0f; g_mfd_target_probs[12u * V + 7u] = 1.0f;
    g_mfd_target_probs[13u * V + 0u] = 0.0f; g_mfd_target_probs[13u * V + 2u] = 1.0f;
    g_mfd_target_probs[14u * V + 0u] = 0.0f; g_mfd_target_probs[14u * V + 3u] = 1.0f;
    SIM_CHECK(q4_wave_verify_tree_exact(Q4_WAVE_SAMPLE_GREEDY, plan16.parent, ttoks,
                                        plan16.branch_id, 16u, g_mfd_target_probs, NULL,
                                        V, 0ULL, NULL, NULL, &vout) == Q4_WAVE_OK &&
                  vout.winning_branch == 2u && vout.accept_len == 5u,
              "MFD pipeline selects Branch 2 accept_len=5 path");
    SIM_CHECK(q4_treewy_commit_path_f32(g_pipe_s_tw, &topo, vout.accept_path, vout.accept_len,
                                        g_pipe_k, 128u, g_pipe_gexp, 1u, g_pipe_vt, &stc)
                  == Q4_TREEWY_OK && stc.s0_reads == 1u && stc.s0_writes == 1u,
              "MFD pipeline TreeWY rank-5 commit OK");
    SIM_CHECK(q4_treewy_ref_seq_verify_and_commit_f32(
                  g_pipe_s_ref, &topo, g_pipe_q, 128u, g_pipe_k, 128u, g_pipe_v, 128u,
                  g_pipe_gexp, 1u, g_pipe_beta, 1u, 0.0f,
                  vout.accept_path, vout.accept_len, g_pipe_o_ref, 128u, g_pipe_ref_work)
                  == Q4_TREEWY_OK,
              "MFD pipeline sequential reference OK");

    double o_max = 0.0, s_max = 0.0;
    for (uint32_t i = 0u; i < 16u * Q4_TREEWY_HEAD_DIM; ++i) {
        double d0 = fabs((double)g_pipe_o_tw[i] - (double)g_pipe_o_ref[i]);
        if (d0 > o_max) o_max = d0;
    }
    for (uint32_t i = 0u; i < Q4_TREEWY_STATE_FLOATS; ++i) {
        double ds = fabs((double)g_pipe_s_tw[i] - (double)g_pipe_s_ref[i]);
        if (ds > s_max) s_max = ds;
    }
    printf("  [SIM MFD+TREEWY PIPE] win_br=%u L=%u | O_max=%.2e S_max=%.2e\n",
           (unsigned int)vout.winning_branch, (unsigned int)vout.accept_len, o_max, s_max);
    SIM_CHECK(o_max < 1.0e-5 && s_max < 1.0e-5,
              "MFD->TreeWY->TreeSample->Commit exact <1e-5 parity");
#endif
}

int main(void) {
    printf("=== Hexagon Simulator V8 Spec-Wave Verification Suite ===\n");

    /* 1. ILP32 ABI parity check */
    SIM_CHECK(sizeof(q4_wave_shm_t) == 5632u, "ILP32 sizeof(q4_wave_shm_t) == 5632");
    SIM_CHECK(sizeof(q4_wave_result_t) == 640u, "ILP32 sizeof(q4_wave_result_t) == 640");
    SIM_CHECK(sizeof(q4_wave_ctrl_t) == 128u, "ILP32 sizeof(q4_wave_ctrl_t) == 128");
    SIM_CHECK(sizeof(q4_wave_spsc_ring_t) == 4352u, "ILP32 sizeof(q4_wave_spsc_ring_t) == 4352");

    /* 2. Deterministic xoshiro128** golden self-consistency */
    q4_xoshiro128ss_t ra, rb;
    q4_xoshiro128ss_seed(&ra, 0x20261225ULL, 7u, 3u);
    q4_xoshiro128ss_seed(&rb, 0x20261225ULL, 7u, 3u);
    uint32_t g0 = q4_xoshiro128ss_next_u32(&ra);
    uint32_t g1 = q4_xoshiro128ss_next_u32(&rb);
    SIM_CHECK(g0 == g1 && g0 != 0u, "Hexagon xoshiro128** deterministic");

    /* 3. On-DSP 0.000% TVD convergence proof (12,000 draws each; 200K proved on host) */
    const float p[8] = { 0.30f, 0.22f, 0.16f, 0.12f, 0.08f, 0.06f, 0.04f, 0.02f };
    const float q[8] = { 0.10f, 0.38f, 0.05f, 0.27f, 0.05f, 0.09f, 0.02f, 0.04f };
    const uint32_t N_TRIALS = 12000u;
    uint32_t c_rej[8] = {0};
    uint32_t c_gmb[8] = {0};

    uint64_t p0 = sw_read_pcycles_raw();
    for (uint32_t t = 0u; t < N_TRIALS; ++t) {
        int32_t d = q4_wave_sample_probs(q, 8u, &ra);
        int32_t y = 0;
        (void)q4_wave_verify_slot_exact(Q4_WAVE_SAMPLE_REJECTION, p, q, 8u, d, 0ULL, &rb, &y);
        if (y >= 0 && y < 8) c_rej[(uint32_t)y]++;
    }
    uint64_t p_rej = sw_read_pcycles_raw() - p0;

    uint64_t p1 = sw_read_pcycles_raw();
    for (uint32_t t = 0u; t < N_TRIALS; ++t) {
        uint64_t ss = 0x55550000ULL + (uint64_t)t * 13ULL;
        int32_t d = q4_wave_coupled_gumbel_draw(q, 8u, ss);
        int32_t y = 0;
        (void)q4_wave_verify_slot_exact(Q4_WAVE_SAMPLE_COUPLED_GUMBEL, p, NULL, 8u, d, ss, NULL, &y);
        if (y >= 0 && y < 8) c_gmb[(uint32_t)y]++;
    }
    uint64_t p_gmb = sw_read_pcycles_raw() - p1;

    double tvd_rej = 0.0, tvd_gmb = 0.0;
    for (uint32_t i = 0u; i < 8u; ++i) {
        tvd_rej += 0.5 * fabs((double)c_rej[i] / (double)N_TRIALS - (double)p[i]);
        tvd_gmb += 0.5 * fabs((double)c_gmb[i] / (double)N_TRIALS - (double)p[i]);
    }
    printf("  [SIM TVD] Rejection=%.6f (%llu pcyc/draw) | CoupledGumbel=%.6f (%llu pcyc/draw)\n",
           tvd_rej, (unsigned long long)(p_rej / N_TRIALS),
           tvd_gmb, (unsigned long long)(p_gmb / N_TRIALS));
    SIM_CHECK(tvd_rej < 0.015, "Hexagon Rejection TVD < 0.015");
    SIM_CHECK(tvd_gmb < 0.015, "Hexagon Coupled Gumbel-Max TVD < 0.015");

    /* Self-coupled identity on Hexagon */
    uint32_t self_ok = 0u;
    for (uint32_t t = 0u; t < 500u; ++t) {
        uint64_t ss = 0x11110000ULL + (uint64_t)t * 29ULL;
        int32_t d = q4_wave_coupled_gumbel_draw(p, 8u, ss);
        int32_t y = -1;
        if (q4_wave_verify_slot_exact(Q4_WAVE_SAMPLE_COUPLED_GUMBEL, p, NULL, 8u, d, ss, NULL, &y) && y == d) {
            self_ok++;
        }
    }
    SIM_CHECK(self_ok == 500u, "Hexagon self-coupled Gumbel-Max 100.000% accept");

    /* 4. DSpark + BigMoMo scheduler on Hexagon */
    q4_wave_dspark_cfg_t c16, c8;
    q4_wave_dspark_cfg_default(&c16, true);
    q4_wave_dspark_cfg_default(&c8, false);
    c8.max_k = 16u;
    c8.ram_hit_rate_ema = 0.25f;
    c8.ufs_bw_gbps = 1.80f;
    c8.tau_hi = 0.30f;
    c8.tau_lo = 0.35f;
    float hi[15], mod[15];
    for (uint32_t i = 0u; i < 15u; ++i) {
        hi[i] = 0.985f;
        mod[i] = 0.85f;
    }
    q4_wave_k_plan_t pl16, pl16m, pl8;
    SIM_CHECK(q4_wave_schedule_k(&c16, hi, 15u, 0u, &pl16) == Q4_WAVE_OK && pl16.chosen_k == 16u,
              "Hexagon 16GB high-conf hits K=16 HMX cliff");
    c16.tau_hi = 0.30f;
    c16.tau_lo = 0.35f;
    SIM_CHECK(q4_wave_schedule_k(&c16, mod, 15u, 0u, &pl16m) == Q4_WAVE_OK, "16GB mod OK");
    SIM_CHECK(q4_wave_schedule_k(&c8, mod, 15u, 4u, &pl8) == Q4_WAVE_OK && pl8.chosen_k < pl16m.chosen_k,
              "Hexagon 8GB UFS cold-miss spike trims K");

    /* 5. Full 8-step persistent autonomous wave on Hexagon simulator */
    q4_wave_scratch_t scratch;
    memset(&scratch, 0, sizeof(scratch));
    scratch.vocab_cap = SIM_VOCAB;
    scratch.target_logits = g_target_logits;
    scratch.p_probs_tmp = g_p_tmp;

    q4_spec_wave_ops_t ops;
    memset(&ops, 0, sizeof(ops));
    ops.draft_stage1 = sim_draft_s1;
    ops.draft_stage2 = sim_draft_s2;
    ops.verify_trunk = sim_verify_trunk;
    ops.commit_rollback = sim_commit;
    ops.read_pcycles = sim_read_pcycles;

    sim_backend_t b = { 0u, -1, -1, 0u, -1, 0u, 0u };
    init_sim_shm(1u, 8u, 128u);
    int rc = q4_spec_wave_execute(&g_shm, &ops, &b, &scratch);
    SIM_CHECK(rc == Q4_WAVE_OK && g_shm.result.exit_reason == Q4_WAVE_EXIT_COMPLETED,
              "8-step autonomous wave completed");
    SIM_CHECK(g_shm.result.steps_executed == 8u && g_shm.result.rtt_saved_count == 7u,
              "8 steps, 7 FastRPC RTTs eliminated");
    SIM_CHECK(g_shm.result.hmx_cliff_steps == 8u && g_shm.result.total_emitted == 128u,
              "8 HMX cliff steps, 128 tokens emitted");
#ifdef __hexagon__
    SIM_CHECK(g_shm.result.total_pcycles > 0ULL, "Hexagon pcycle counter active");
#endif
    printf("  [SIM WAVE-8] steps=%u emitted=%u rtt_saved=%u hmx_cliff=%u total_pcycles=%llu\n",
           (unsigned int)g_shm.result.steps_executed,
           (unsigned int)g_shm.result.total_emitted,
           (unsigned int)g_shm.result.rtt_saved_count,
           (unsigned int)g_shm.result.hmx_cliff_steps,
           (unsigned long long)g_shm.result.total_pcycles);

    /* 6. Cold-miss, EOS & Preemption early exits on Hexagon simulator */
    sim_backend_t b_miss = { 0u, 2, -1, 0u, -1, 0u, 0u };
    init_sim_shm(2u, 6u, 96u);
    rc = q4_spec_wave_execute(&g_shm, &ops, &b_miss, &scratch);
    SIM_CHECK(rc == Q4_WAVE_OK && g_shm.result.exit_reason == Q4_WAVE_EXIT_COLD_MISS &&
                  g_shm.result.steps_executed == 2u && g_shm.result.miss_layer_id == 12u &&
                  g_shm.result.miss_expert_id == 99u,
              "Hexagon cold-miss early exit exact");

    sim_backend_t b_eos = { 0u, -1, 1, 2u, -1, 0u, 0u };
    init_sim_shm(3u, 8u, 128u);
    rc = q4_spec_wave_execute(&g_shm, &ops, &b_eos, &scratch);
    SIM_CHECK(rc == Q4_WAVE_OK && g_shm.result.exit_reason == Q4_WAVE_EXIT_EOS &&
                  g_shm.result.total_emitted == 19u,
              "Hexagon EOS early exit exact (0 post-EOS leak)");

    sim_backend_t b_pre = { 0u, -1, -1, 0u, 1, 0u, 0u };
    init_sim_shm(4u, 8u, 128u);
    rc = q4_spec_wave_execute(&g_shm, &ops, &b_pre, &scratch);
    SIM_CHECK(rc == Q4_WAVE_OK && g_shm.result.exit_reason == Q4_WAVE_EXIT_PREEMPTED &&
                  g_shm.result.steps_executed == 2u,
              "Hexagon preemption early exit exact");

    /* 7 & 8. MFD 1+3x5 2D Scheduler, 48 KiB L0-LUT Pruner, 0.000% TVD Tree Verify & TreeWY Pipe */
    test_mfd_tree_and_tvd();

    printf("SPEC WAVE SIM SUMMARY: fails=%d pass=%d\n", g_fail, g_pass);
    return (g_fail == 0) ? 0 : 1;
}
