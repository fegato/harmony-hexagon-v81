/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * dsp/q4_spec_wave.h - DSP / Portable C11 Interface for Persistent Multi-Step
 *                      Autonomous Speculative Wave (Q4_OP_AUTONOMOUS_SPEC_WAVE)
 *
 * Compiles identically on Hexagon v79/v81 cDSP (ILP32, hexagon-clang -mv81)
 * and LP64 ARM64 / x86-64 hosts (GCC/Clang -std=c11 -Wall -Wextra -Werror).
 *
 * Exposes:
 *   1. On-DSP exact logit-to-probability filtering (temperature, top-k,
 *      min-p, top-p) with zero heap allocations on hot paths.
 *   2. Exact zero-distortion (`0.000%` TVD) speculative verifiers:
 *        - Greedy argmax (`Q4_WAVE_SAMPLE_GREEDY`)
 *        - Exact rejection sampling + residual `norm(max(0, p - q))`
 *          (`Q4_WAVE_SAMPLE_REJECTION`)
 *        - Exact Coupled Gumbel-Max / Exponential-Race sampling
 *          (`Q4_WAVE_SAMPLE_COUPLED_GUMBEL`)
 *   3. `DSpark` (`arXiv:2607.05147`) dynamic ragged `K in {1..16}` + `BigMoMo`
 *      (`arXiv:2609.14643`) marginal-UFS cost scheduler.
 *   4. Persistent `1..8`-step autonomous wave loop (`q4_spec_wave_execute`)
 *      with zero inter-step Host FastRPC RTTs on `all_hit` turns and clean
 *      early exit on cold UFS miss, EOS, stop-token, preemption, rare >64K
 *      embedding miss, SPSC ring full, or <= 1.5 s deadline.
 */
#ifndef Q4_DSP_SPEC_WAVE_H
#define Q4_DSP_SPEC_WAVE_H

#include "../include/q4_spec_wave.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Return codes for verify_trunk callback */
#define Q4_WAVE_VERIFY_OK         0
#define Q4_WAVE_VERIFY_COLD_MISS  1

/* Output of DSpark + BigMoMo ragged K scheduler */
typedef struct q4_wave_k_plan_s {
    uint32_t chosen_k;          /* Dynamic K in [min_k .. max_k] <= 16 */
    uint32_t n_draft;           /* chosen_k - 1 (0..15) */
    uint32_t stage2_enabled;    /* 1 iff Stage-2 K=8+8 cascade authorized */
    uint32_t hmx_cliff_hit;     /* 1 iff chosen_k >= hmx_cliff_k (16) */
    float    expected_al;       /* Expected accepted tokens E[AL(K)] */
    float    est_step_ms;       /* Modeled DDR + UFS + draft latency (ms) */
    float    est_tok_per_ms;    /* Modeled E[AL(K)] / T_step(K) */
    float    stage1_survival;   /* Cumulative survival across Stage-1 slots */
} q4_wave_k_plan_t;

/* Caller-owned scratch workspace (zero malloc in the persistent wave hot loop!) */
typedef struct q4_wave_scratch_s {
    uint32_t vocab_cap;         /* Allocated vocab capacity (>= sample_cfg.vocab_size) */
    float   *target_logits;     /* [Q4_SPEC_WAVE_MAX_K * vocab_cap] */
    float   *draft_q_probs;     /* Optional: [Q4_SPEC_WAVE_MAX_DRAFT * vocab_cap] or NULL */
    float   *p_probs_tmp;       /* [vocab_cap] */
    float   *work_vals;         /* [vocab_cap] (sorting/filtering scratch) */
    uint32_t *work_ids;         /* [vocab_cap] (token ID scratch) */
} q4_wave_scratch_t;

/* Dependency-injected DSP backend callbacks for Q4_OP_AUTONOMOUS_SPEC_WAVE */
typedef struct q4_spec_wave_ops_s {
    /* Stage-1 DFlash2 block draft (up to max_draft <= 7).
     * Writes draft token IDs to out_draft_toks[0..n-1] and DSpark confidences
     * in [0, 1] to out_confs[0..n-1]. Optionally fills out_q_probs (row stride
     * vocab_size) and sets *out_has_q_probs = 1; otherwise leaves *out_has_q_probs = 0.
     * Returns count drafted (0..max_draft), or negative Q4_WAVE_ERR_*. */
    int (*draft_stage1)(void *user,
                        int32_t anchor_tok,
                        uint32_t seq_pos,
                        uint32_t max_draft,
                        uint32_t vocab_size,
                        uint64_t step_seed,
                        int32_t *out_draft_toks,
                        float *out_confs,
                        float *out_q_probs,
                        int *out_has_q_probs);

    /* Optional Stage-2 cascaded DFlash2 draft (up to max_draft_s2 <= 8) when
     * DSpark Stage-1 survival >= tau_hi. May be NULL if single-stage only. */
    int (*draft_stage2)(void *user,
                        int32_t stage1_last_tok,
                        uint32_t seq_pos_s2,
                        uint32_t max_draft_s2,
                        uint32_t vocab_size,
                        uint64_t step_seed,
                        int32_t *out_draft_toks,
                        float *out_confs,
                        float *out_q_probs,
                        int *out_has_q_probs);

    /* Non-mutating target trunk verification for tokens_k[0..k-1] at seq_pos.
     * Writes target logits [k, vocab_size] to out_logits_k.
     * On cold UFS miss, sets *out_miss_layer, *out_miss_expert, *out_cold_misses
     * and returns Q4_WAVE_VERIFY_COLD_MISS without mutating committed KV/GDN state.
     * On success, sets *out_cold_misses (e.g. 0 on all_hit) and returns Q4_WAVE_VERIFY_OK. */
    int (*verify_trunk)(void *user,
                        const int32_t *tokens_k,
                        uint32_t k,
                        uint32_t seq_pos,
                        uint32_t vocab_size,
                        float *out_logits_k,
                        uint32_t *out_miss_layer,
                        uint32_t *out_miss_expert,
                        uint32_t *out_cold_misses);

    /* Commit exact n_keep tokens [1..k] and roll back any rejected draft slots. */
    int (*commit_rollback)(void *user,
                           uint32_t seq_pos,
                           uint32_t n_keep,
                           int32_t next_anchor_tok);

    /* Optional monotonic time in microseconds (NULL -> pcycle estimate / 0) */
    uint64_t (*now_us)(void *user);

    /* Optional Hexagon pcycle counter (NULL -> hexagon_sim / HAP_perf / 0) */
    uint64_t (*read_pcycles)(void *user);
} q4_spec_wave_ops_t;

/* =========================================================================
 * Public DSP / Portable C11 Spec-Wave Functions
 * ========================================================================= */

/* SM8850 V7 fq1p5 unique routed expert occupancy u(K) for K in [1..16]. */
float q4_wave_sm8850_unique_experts(uint32_t k);

/* DSpark confidence-scheduled ragged K in [1..16] + BigMoMo UFS cost pruner. */
int q4_wave_schedule_k(const q4_wave_dspark_cfg_t *cfg,
                       const float *slot_confs,
                       uint32_t n_confs,
                       uint32_t recent_cold_misses,
                       q4_wave_k_plan_t *out_plan);

/* Exact temperature / top-k / min-p / top-p filtered softmax -> out_probs[0..vocab-1].
 * work_vals and work_ids must have length >= vocab (used when vocab > 256). */
int q4_wave_logits_to_probs(const float *logits,
                            uint32_t vocab,
                            float temperature,
                            uint32_t top_k,
                            float top_p,
                            float min_p,
                            float *out_probs,
                            float *work_vals,
                            uint32_t *work_ids);

/* Exact argmax with deterministic lowest-ID tie-breaking (NaN/Inf safe). */
int32_t q4_wave_argmax_f32(const float *logits, uint32_t vocab);

/* Exact categorical sample from normalized probs[0..vocab-1] via xoshiro128**. */
int32_t q4_wave_sample_probs(const float *probs, uint32_t vocab, q4_xoshiro128ss_t *rng);

/* Exact Coupled Gumbel-Max / Exponential-Race draw from probs[0..vocab-1]
 * keyed by deterministic slot_seed: P(Y = k) == probs[k] identically (0.000% bias). */
int32_t q4_wave_coupled_gumbel_draw(const float *probs, uint32_t vocab, uint64_t slot_seed);

/* Exact single-slot speculative verification (0.000% marginal distortion):
 *   - Q4_WAVE_SAMPLE_GREEDY:         exact argmax match
 *   - Q4_WAVE_SAMPLE_REJECTION:      accept w.p. min(1, p[d]/q[d]), else sample norm(max(0, p - q))
 *   - Q4_WAVE_SAMPLE_COUPLED_GUMBEL: maximal coupling when q_probs != NULL, or exact shared-seed
 *                                    Exponential-Race / Gumbel-Max coupling when q_probs == NULL.
 * Returns true if draft_tok was accepted, false if rejected (resampled token in *out_tok). */
bool q4_wave_verify_slot_exact(uint32_t sample_mode,
                               const float *p_target_probs,
                               const float *q_draft_probs,
                               uint32_t vocab,
                               int32_t draft_tok,
                               uint64_t slot_seed,
                               q4_xoshiro128ss_t *rng,
                               int32_t *out_tok);

/* Persistent multi-step autonomous CDSP spec-wave executor (Q4_OP_AUTONOMOUS_SPEC_WAVE).
 * Executes up to shm->ctrl.max_steps (1..8) consecutive draft -> verify -> exact sample ->
 * commit/rollback steps in ONE persistent invocation with zero inter-step Host RTTs. */
int q4_spec_wave_execute(q4_wave_shm_t *shm,
                         const q4_spec_wave_ops_t *ops,
                         void *ops_user,
                         q4_wave_scratch_t *scratch);

#ifdef __cplusplus
}
#endif

#endif /* Q4_DSP_SPEC_WAVE_H */
