/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * dsp/q4_spec_wave.c - Harmony V8 Persistent Multi-Step Autonomous CDSP
 *                      Spec-Wave Engine (Q4_OP_AUTONOMOUS_SPEC_WAVE)
 *
 * Strictly valid ISO C11 (zero dynamic allocations on the hot wave loop,
 * zero UB, zero compiler warnings under -Wall -Wextra -Werror on GCC, Clang,
 * ARM64 NDK, and Hexagon v79/v81 hexagon-clang).
 *
 * Implements:
 *   1. On-DSP exact temperature/top-k/min-p/top-p softmax filtering.
 *   2. Exact zero-distortion (`0.000%` TVD) verifiers:
 *        - Greedy argmax
 *        - Rejection sampling + residual norm(max(0, p - q)) via xoshiro128**
 *        - Coupled Gumbel-Max / Exponential-Race sampling via deterministic
 *          per-(step_seed, token_id) xoshiro128** streams
 *   3. DSpark confidence-scheduled ragged K in {1..16} + BigMoMo marginal-UFS
 *      cost pruner matching live SM8850 Qwen4-35B-A3B V7 fq1p5 rooflines.
 *   4. Single persistent wave loop running 1..8 consecutive draft -> verify ->
 *      sample -> commit/rollback steps with 0 inter-step Host FastRPC RTTs,
 *      lock-free SPSC token streaming, async PLE prefetch mailbox posting, and
 *      fail-closed early exit on cold UFS miss, EOS, stop-token, preemption,
 *      rare >64K embedding miss, SPSC ring full, or <= 1.5 s deadline.
 */
#include "q4_spec_wave.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
#if defined(Q4_HEXAGON_SIM)
#include <hexagon_sim_timer.h>
static inline uint64_t q4_wave_default_pcycles(void) {
    return hexagon_sim_read_pcycles();
}
static inline void wave_dcache_clean(const void *p, size_t n) { (void)p; (void)n; }
static inline void wave_dcache_inv(const void *p, size_t n)   { (void)p; (void)n; }
#else
extern void q4_dcache_clean(const void *ptr, size_t bytes);
extern void q4_dcache_invalidate(const void *ptr, size_t bytes);
static inline uint64_t q4_wave_default_pcycles(void) {
    uint64_t p = 0ULL;
    __asm__ volatile("%0 = upcycle" : "=r"(p));
    return p;
}
static inline void wave_dcache_clean(const void *p, size_t n) { q4_dcache_clean(p, n); }
static inline void wave_dcache_inv(const void *p, size_t n)   { q4_dcache_invalidate(p, n); }
#endif
#else
static inline uint64_t q4_wave_default_pcycles(void) {
    return 0ULL;
}
static inline void wave_dcache_clean(const void *p, size_t n) { (void)p; (void)n; }
static inline void wave_dcache_inv(const void *p, size_t n)   { (void)p; (void)n; }
#endif

/* =========================================================================
 * 1. SM8850 V7 fq1p5 Unique-Expert Fanout & DSpark + BigMoMo Scheduler
 * ========================================================================= */

/* Verbatim SM8850 Qwen4-35B-A3B unique routed experts/layer u(K) (K=0..16):
 * K=1 -> 8.0, K=4 -> 18.1, K=8 -> 30.2, K=16 -> 50.3 */
static const float k_sm8850_unique_experts[Q4_SPEC_WAVE_MAX_K + 1u] = {
    0.0f,  /* K=0 */
    8.0f,  /* K=1 */
    11.8f, /* K=2 */
    15.1f, /* K=3 */
    18.1f, /* K=4 */
    21.3f, /* K=5 */
    24.4f, /* K=6 */
    27.3f, /* K=7 */
    30.2f, /* K=8 */
    32.9f, /* K=9 */
    35.5f, /* K=10 */
    38.1f, /* K=11 */
    40.6f, /* K=12 */
    43.1f, /* K=13 */
    45.5f, /* K=14 */
    47.9f, /* K=15 */
    50.3f  /* K=16 (HMX activation cliff) */
};

static inline float wave_clampf(float x, float lo, float hi) {
    if (!isfinite(x)) return lo;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

float q4_wave_sm8850_unique_experts(uint32_t k) {
    if (k == 0u) return 0.0f;
    if (k > Q4_SPEC_WAVE_MAX_K) k = Q4_SPEC_WAVE_MAX_K;
    return k_sm8850_unique_experts[k];
}

int q4_wave_schedule_k(const q4_wave_dspark_cfg_t *cfg,
                       const float *slot_confs,
                       uint32_t n_confs,
                       uint32_t recent_cold_misses,
                       q4_wave_k_plan_t *out_plan) {
    if (!cfg || !out_plan) return Q4_WAVE_ERR_INVALID_ARG;
    memset(out_plan, 0, sizeof(*out_plan));

    uint32_t min_k = cfg->min_k;
    uint32_t max_k = cfg->max_k;
    if (min_k < Q4_SPEC_WAVE_MIN_K) min_k = Q4_SPEC_WAVE_MIN_K;
    if (min_k > Q4_SPEC_WAVE_MAX_K) min_k = Q4_SPEC_WAVE_MAX_K;
    if (max_k < min_k) max_k = min_k;
    if (max_k > Q4_SPEC_WAVE_MAX_K) max_k = Q4_SPEC_WAVE_MAX_K;

    const bool enable_cascade = (cfg->flags & Q4_DSPARK_FLAG_ENABLE_CASCADE) != 0u;
    const bool enable_bigmomo = (cfg->flags & Q4_DSPARK_FLAG_BIGMOMO_PRUNE) != 0u;
    const bool is_16gb        = (cfg->flags & Q4_DSPARK_FLAG_16GB_RESIDENT) != 0u;
    const bool snap_hmx_cliff = (cfg->flags & Q4_DSPARK_FLAG_HMX_CLIFF_SNAP) != 0u;

    const float tau_hi = wave_clampf(cfg->tau_hi, 0.0f, 1.0f);
    const float tau_lo = wave_clampf(cfg->tau_lo, 0.0f, 1.0f);
    const float ufs_bw = (isfinite(cfg->ufs_bw_gbps) && cfg->ufs_bw_gbps > 0.25f)
                             ? cfg->ufs_bw_gbps
                             : 3.551f;
    const float dense_ms = (isfinite(cfg->dense_verify_ms) && cfg->dense_verify_ms > 0.5f)
                               ? cfg->dense_verify_ms
                               : 16.80f;
    const float s1_ms = (isfinite(cfg->draft_stage1_ms) && cfg->draft_stage1_ms >= 0.0f)
                            ? cfg->draft_stage1_ms
                            : 4.30f;
    const float s2_ms = (isfinite(cfg->draft_stage2_ms) && cfg->draft_stage2_ms >= 0.0f)
                            ? cfg->draft_stage2_ms
                            : 4.30f;
    const float accept_ema = wave_clampf(cfg->accept_rate_ema, 0.05f, 0.995f);

    /* Build cumulative prefix survival S[j] = prod_{i=0}^{j} p_hat[i] for j=0..14.
     * When only Stage-1 confidences (n_confs > 0, e.g. 7) are available so far,
     * extrapolate Stage-2 slots j >= n_confs using the observed Stage-1 geometric
     * mean per-slot confidence rather than a cold-start accept_ema prior! */
    float surv[Q4_SPEC_WAVE_MAX_DRAFT];
    float acc_p = 1.0f;
    const uint32_t n_obs = (slot_confs && n_confs > 0u)
                               ? ((n_confs <= Q4_SPEC_WAVE_MAX_DRAFT) ? n_confs : Q4_SPEC_WAVE_MAX_DRAFT)
                               : 0u;
    for (uint32_t j = 0u; j < n_obs; ++j) {
        const float pj = wave_clampf(slot_confs[j], 0.0f, 1.0f);
        acc_p *= pj;
        surv[j] = acc_p;
    }
    float tail_p = accept_ema;
    if (n_obs > 0u) {
        const float s_obs = surv[n_obs - 1u];
        tail_p = (s_obs > 1.0e-6f) ? powf(s_obs, 1.0f / (float)n_obs) : 0.0f;
    }
    for (uint32_t j = n_obs; j < Q4_SPEC_WAVE_MAX_DRAFT; ++j) {
        acc_p *= tail_p;
        surv[j] = acc_p;
    }

    const uint32_t s1_tail_idx = (n_confs > 0u && n_confs < Q4_SPEC_WAVE_STAGE1_MAX_DRAFT)
                                     ? (n_confs - 1u)
                                     : (Q4_SPEC_WAVE_STAGE1_MAX_DRAFT - 1u);
    const float stage1_surv = surv[s1_tail_idx];
    const bool allow_stage2 = enable_cascade && (stage1_surv >= tau_hi);
    if (!allow_stage2 && max_k > 8u) {
        max_k = 8u;
    }
    if (min_k > max_k) {
        min_k = max_k;
    }

    /* Effective UFS cold-miss fraction under BigMoMo marginal-cost accounting */
    float eff_miss_frac = 0.0f;
    if (enable_bigmomo && !is_16gb) {
        const float hit_ema = wave_clampf(cfg->ram_hit_rate_ema, 0.0f, 1.0f);
        eff_miss_frac = 1.0f - hit_ema;
        if (recent_cold_misses > 0u) {
            const float pen = wave_clampf(cfg->cold_miss_spike_penalty, 0.0f, 1.0f);
            eff_miss_frac = wave_clampf(eff_miss_frac + pen * (float)recent_cold_misses, 0.0f, 1.0f);
        }
    }

    uint32_t best_k = min_k;
    float best_rate = -1.0f;
    float best_eal = 1.0f;
    float best_ms = dense_ms + (185.0f * 1.048576f / 62.46f);
    float rate_at_16 = -1.0f;
    float eal_at_16 = 0.0f;
    float ms_at_16 = 0.0f;
    bool k16_feasible = false;

    for (uint32_t k = min_k; k <= max_k; ++k) {
        /* DSpark confidence floor on tail draft position */
        if (k > 1u && k > min_k) {
            if (surv[k - 2u] < tau_lo) {
                break;
            }
        }
        /* Stage-2 cascade gate (K > 8 requires Stage-1 survival >= tau_hi) */
        if (k > 8u && !allow_stage2) {
            break;
        }

        float eal_k = 1.0f;
        for (uint32_t j = 0u; j + 1u < k; ++j) {
            eal_k += surv[j];
        }

        /* Exact SM8850 V7 fq1p5 (592 KiB/exp) MoE DDR + UFS + draft time model */
        const float u_k = q4_wave_sm8850_unique_experts(k);
        const float moe_mib = 40.0f * u_k * (592.0f / 1024.0f);
        const float t_ddr = dense_ms + (moe_mib * 1.048576f / 62.46f);
        const float t_ufs = (eff_miss_frac > 0.0f)
                                ? ((moe_mib * eff_miss_frac * 1.048576f) / ufs_bw)
                                : 0.0f;
        const float t_draft = (k <= 1u) ? 0.0f : ((k <= 8u) ? s1_ms : (s1_ms + s2_ms));
        const float t_tot = fmaxf(t_ddr + t_ufs + t_draft, 1.0e-3f);
        const float rate = eal_k / t_tot;

        if (k == Q4_SPEC_WAVE_HMX_CLIFF_K) {
            k16_feasible = true;
            rate_at_16 = rate;
            eal_at_16 = eal_k;
            ms_at_16 = t_tot;
        }
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
            best_eal = eal_k;
            best_ms = t_tot;
        }
    }

    /* On 16 GB high-confidence spans, snap near-optimal K >= 14 cleanly onto HMX M=16 cliff */
    if (snap_hmx_cliff && is_16gb && k16_feasible && best_k >= 14u &&
        rate_at_16 >= 0.98f * best_rate) {
        best_k = Q4_SPEC_WAVE_HMX_CLIFF_K;
        best_rate = rate_at_16;
        best_eal = eal_at_16;
        best_ms = ms_at_16;
    }

    const uint32_t cliff_k = (cfg->hmx_cliff_k >= 2u && cfg->hmx_cliff_k <= Q4_SPEC_WAVE_MAX_K)
                                 ? cfg->hmx_cliff_k
                                 : Q4_SPEC_WAVE_HMX_CLIFF_K;

    out_plan->chosen_k = best_k;
    out_plan->n_draft = (best_k > 0u) ? (best_k - 1u) : 0u;
    out_plan->stage2_enabled = (best_k > 8u) ? 1u : 0u;
    out_plan->hmx_cliff_hit = (best_k >= cliff_k) ? 1u : 0u;
    out_plan->expected_al = best_eal;
    out_plan->est_step_ms = best_ms;
    out_plan->est_tok_per_ms = best_rate;
    out_plan->stage1_survival = stage1_surv;
    return Q4_WAVE_OK;
}

/* =========================================================================
 * 2. Exact On-DSP Softmax / Top-K / Min-P / Top-P Filtering
 * ========================================================================= */

int32_t q4_wave_argmax_f32(const float *logits, uint32_t vocab) {
    if (!logits || vocab == 0u) return 0;
    uint32_t best_id = 0u;
    float best_val = -FLT_MAX;
    bool found = false;
    for (uint32_t i = 0u; i < vocab; ++i) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        if (!found || v > best_val) {
            best_val = v;
            best_id = i;
            found = true;
        }
    }
    return (int32_t)best_id;
}

/* Iterative O(n log n) heapsort of parallel (vals[], ids[]) descending by val
 * (lowest token ID wins exact ties). Zero recursion, zero heap allocation! */
static inline bool wave_pair_less_priority(float va, uint32_t ia, float vb, uint32_t ib) {
    /* True iff element a should appear AFTER element b in descending order */
    return (va < vb) || (va == vb && ia > ib);
}

static void wave_heapsort_desc(float *vals, uint32_t *ids, uint32_t n) {
    if (n <= 1u) return;
    /* Build min-heap (smallest priority at root -> ends up at tail after pop) */
    for (uint32_t start = n / 2u; start > 0u; --start) {
        uint32_t root = start - 1u;
        for (;;) {
            uint32_t left = 2u * root + 1u;
            if (left >= n) break;
            uint32_t swap_i = root;
            if (wave_pair_less_priority(vals[left], ids[left], vals[swap_i], ids[swap_i])) {
                swap_i = left;
            }
            uint32_t right = left + 1u;
            if (right < n && wave_pair_less_priority(vals[right], ids[right], vals[swap_i], ids[swap_i])) {
                swap_i = right;
            }
            if (swap_i == root) break;
            float tv = vals[root];
            vals[root] = vals[swap_i];
            vals[swap_i] = tv;
            uint32_t ti = ids[root];
            ids[root] = ids[swap_i];
            ids[swap_i] = ti;
            root = swap_i;
        }
    }
    /* Extract smallest to back -> resulting array is strictly descending */
    for (uint32_t end = n; end > 1u; --end) {
        uint32_t last = end - 1u;
        float tv = vals[0];
        vals[0] = vals[last];
        vals[last] = tv;
        uint32_t ti = ids[0];
        ids[0] = ids[last];
        ids[last] = ti;

        uint32_t root = 0u;
        for (;;) {
            uint32_t left = 2u * root + 1u;
            if (left >= last) break;
            uint32_t swap_i = root;
            if (wave_pair_less_priority(vals[left], ids[left], vals[swap_i], ids[swap_i])) {
                swap_i = left;
            }
            uint32_t right = left + 1u;
            if (right < last && wave_pair_less_priority(vals[right], ids[right], vals[swap_i], ids[swap_i])) {
                swap_i = right;
            }
            if (swap_i == root) break;
            float sv = vals[root];
            vals[root] = vals[swap_i];
            vals[swap_i] = sv;
            uint32_t si = ids[root];
            ids[root] = ids[swap_i];
            ids[swap_i] = si;
            root = swap_i;
        }
    }
}

int q4_wave_logits_to_probs(const float *logits,
                            uint32_t vocab,
                            float temperature,
                            uint32_t top_k,
                            float top_p,
                            float min_p,
                            float *out_probs,
                            float *work_vals,
                            uint32_t *work_ids) {
    if (!logits || !out_probs || vocab == 0u) return Q4_WAVE_ERR_INVALID_ARG;

    memset(out_probs, 0, (size_t)vocab * sizeof(float));

    /* Greedy limit (temperature <= 0 or non-finite) -> exact one-hot at argmax */
    if (!isfinite(temperature) || temperature <= 0.0f) {
        int32_t best = q4_wave_argmax_f32(logits, vocab);
        out_probs[(uint32_t)best] = 1.0f;
        return Q4_WAVE_OK;
    }

    float stack_vals[256];
    uint32_t stack_ids[256];
    if (vocab <= 256u) {
        memset(stack_vals, 0, sizeof(stack_vals));
        memset(stack_ids, 0, sizeof(stack_ids));
    }
    float *vals = (vocab <= 256u) ? stack_vals : work_vals;
    uint32_t *ids = (vocab <= 256u) ? stack_ids : work_ids;
    if (!vals || !ids) return Q4_WAVE_ERR_INVALID_ARG;

    const double inv_t = 1.0 / (double)temperature;
    double max_raw = -DBL_MAX;
    uint32_t n_finite = 0u;
    for (uint32_t i = 0u; i < vocab; ++i) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        if ((double)v > max_raw) max_raw = (double)v;
        vals[n_finite] = v;
        ids[n_finite] = i;
        n_finite++;
    }
    if (n_finite == 0u) {
        out_probs[0] = 1.0f;
        return Q4_WAVE_OK;
    }

    /* Subtract max_raw BEFORE scaling by 1/T so vals[] stays near 0.0 with full mantissa */
    for (uint32_t i = 0u; i < n_finite; ++i) {
        vals[i] = (float)(((double)vals[i] - max_raw) * inv_t);
    }

    const bool need_sort = (top_k > 0u && top_k < n_finite) ||
                           (isfinite(top_p) && top_p > 0.0f && top_p < 1.0f) ||
                           (isfinite(min_p) && min_p > 0.0f);

    if (!need_sort) {
        double sum_e = 0.0;
        for (uint32_t i = 0u; i < n_finite; ++i) {
            const float df = vals[i];
            const double e = (df > -88.0f) ? (double)expf(df) : 0.0;
            vals[i] = (float)e;
            sum_e += e;
        }
        if (!(sum_e > 0.0) || !isfinite(sum_e)) {
            out_probs[ids[0]] = 1.0f;
            return Q4_WAVE_OK;
        }
        const double inv_sum = 1.0 / sum_e;
        for (uint32_t i = 0u; i < n_finite; ++i) {
            out_probs[ids[i]] = (float)((double)vals[i] * inv_sum);
        }
        return Q4_WAVE_OK;
    }

    /* Sort descending so top-k, min-p, and top-p are exact and deterministic */
    wave_heapsort_desc(vals, ids, n_finite);
    uint32_t kept = n_finite;
    if (top_k > 0u && top_k < kept) {
        kept = top_k;
    }

    double sum_e = 0.0;
    const float top_scaled = vals[0];
    for (uint32_t i = 0u; i < kept; ++i) {
        const float df = vals[i] - top_scaled;
        const double e = (df > -88.0f) ? (double)expf(df) : 0.0;
        vals[i] = (float)e;
        sum_e += e;
    }
    if (!(sum_e > 0.0) || !isfinite(sum_e)) {
        out_probs[ids[0]] = 1.0f;
        return Q4_WAVE_OK;
    }

    /* Normalize initial candidate probabilities */
    const double inv_sum0 = 1.0 / sum_e;
    for (uint32_t i = 0u; i < kept; ++i) {
        vals[i] = (float)((double)vals[i] * inv_sum0);
    }

    /* Apply min-p cutoff (always keeps at least top-1 token) */
    if (isfinite(min_p) && min_p > 0.0f && min_p < 1.0f) {
        const float p_thresh = min_p * vals[0];
        uint32_t new_kept = 1u;
        while (new_kept < kept && vals[new_kept] >= p_thresh) {
            new_kept++;
        }
        kept = new_kept;
    }

    /* Apply top-p nucleus cutoff (minimal prefix with cumulative prob >= top_p) */
    if (isfinite(top_p) && top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        uint32_t new_kept = 0u;
        for (uint32_t i = 0u; i < kept; ++i) {
            cum += (double)vals[i];
            new_kept = i + 1u;
            if (cum >= (double)top_p) {
                break;
            }
        }
        if (new_kept == 0u) new_kept = 1u;
        kept = new_kept;
    }

    /* Exact final renormalization over kept nucleus */
    double renorm = 0.0;
    for (uint32_t i = 0u; i < kept; ++i) {
        renorm += (double)vals[i];
    }
    if (!(renorm > 0.0) || !isfinite(renorm)) {
        out_probs[ids[0]] = 1.0f;
        return Q4_WAVE_OK;
    }
    const double inv_renorm = 1.0 / renorm;
    for (uint32_t i = 0u; i < kept; ++i) {
        out_probs[ids[i]] = (float)((double)vals[i] * inv_renorm);
    }
    return Q4_WAVE_OK;
}

/* =========================================================================
 * 3. On-DSP Exact Zero-Distortion Speculative Verifiers (0.000% TVD)
 * ========================================================================= */

int32_t q4_wave_sample_probs(const float *probs, uint32_t vocab, q4_xoshiro128ss_t *rng) {
    if (!probs || vocab == 0u) return 0;
    const double u = rng ? q4_xoshiro128ss_next_open01_f64(rng) : 0.0;
    double cum = 0.0;
    int32_t last_nz = -1;
    for (uint32_t i = 0u; i < vocab; ++i) {
        const float p = probs[i];
        if (p > 0.0f && isfinite(p)) {
            last_nz = (int32_t)i;
            cum += (double)p;
            if (u < cum) {
                return (int32_t)i;
            }
        }
    }
    return (last_nz >= 0) ? last_nz : q4_wave_argmax_f32(probs, vocab);
}

/* Exact self-contained FP64 -log(u) for u in (0, 1) (< 2e-14 rel err, bit-identical across
 * Hexagon ILP32 & ARM64/x86-64 LP64, zero Dinkumware `_Log` UND symbol dependency on cDSP PD!). */
static double wave_neg_log_open01(double u) {
    if (!(u > 0.0)) return DBL_MAX;
    if (u >= 1.0) return 0.0;
    int exp2 = 0;
    uint64_t bits = 0ULL;
    memcpy(&bits, &u, sizeof(bits));
    if (((bits >> 52) & 0x7FFULL) == 0ULL) {
        u *= 4503599627370496.0; /* 2^52 normalize subnormals */
        exp2 -= 52;
        memcpy(&bits, &u, sizeof(bits));
    }
    exp2 += (int)((bits >> 52) & 0x7FFULL) - 1023;
    const uint64_t mbits = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m = 0.0;
    memcpy(&m, &mbits, sizeof(m));
    if (m >= 1.4142135623730950488) {
        m *= 0.5;
        exp2 += 1;
    }
    const double t = (m - 1.0) / (m + 1.0);
    const double s = t * t;
    const double poly = 1.0 + s * ((1.0 / 3.0) + s * ((1.0 / 5.0) + s * ((1.0 / 7.0)
                      + s * ((1.0 / 9.0) + s * ((1.0 / 11.0) + s * ((1.0 / 13.0)
                      + s * (1.0 / 15.0)))))));
    const double ln_u = 2.0 * t * poly + (double)exp2 * 0.693147180559945309417232121458176568;
    return (ln_u < 0.0) ? -ln_u : 0.0;
}

int32_t q4_wave_coupled_gumbel_draw(const float *probs, uint32_t vocab, uint64_t slot_seed) {
    if (!probs || vocab == 0u) return 0;
    /* Exact Exponential-Race / Gumbel-Max identity:
     *   E_i = -log(u_i) ~ Exp(1), u_i in (0, 1) deterministic from (slot_seed, i).
     *   argmin_i (E_i / p_i) == argmax_i (log(p_i) + G_i), G_i ~ Gumbel(0, 1).
     *   Exact marginal: P(Y = k) == p_k / sum_j p_j (0.000% bias!). */
    int32_t best_id = 0;
    double best_key = DBL_MAX;
    bool found = false;
    for (uint32_t i = 0u; i < vocab; ++i) {
        const float p = probs[i];
        if (!(p > 0.0f) || !isfinite(p)) continue;
        const double u = q4_wave_coupled_u01_for_token(slot_seed, i);
        const double exp1 = wave_neg_log_open01(u);
        const double key = exp1 / (double)p;
        if (!found || key < best_key) {
            best_key = key;
            best_id = (int32_t)i;
            found = true;
        }
    }
    return found ? best_id : q4_wave_argmax_f32(probs, vocab);
}

static bool wave_exact_rejection_step(const float *p_probs,
                                      const float *q_probs,
                                      uint32_t vocab,
                                      int32_t draft_tok,
                                      q4_xoshiro128ss_t *rng,
                                      int32_t *out_tok) {
    if (draft_tok < 0 || (uint32_t)draft_tok >= vocab) {
        *out_tok = q4_wave_sample_probs(p_probs, vocab, rng);
        return false;
    }

    const float p_d = p_probs[(uint32_t)draft_tok];
    const float q_d = q_probs ? q_probs[(uint32_t)draft_tok] : 1.0f;

    /* Accept with exact probability min(1, p(d) / q(d)) in FP64 */
    if (p_d > 0.0f && isfinite(p_d)) {
        if (!isfinite(q_d) || q_d <= 0.0f || p_d >= q_d) {
            *out_tok = draft_tok;
            return true;
        }
        const double u = rng ? q4_xoshiro128ss_next_open01_f64(rng) : 0.0;
        if (u * (double)q_d < (double)p_d) {
            *out_tok = draft_tok;
            return true;
        }
    }

    /* Rejected -> exact residual distribution norm(max(0, p(x) - q(x))) */
    double res_sum = 0.0;
    for (uint32_t i = 0u; i < vocab; ++i) {
        const float pi = (p_probs[i] > 0.0f && isfinite(p_probs[i])) ? p_probs[i] : 0.0f;
        const float qi = q_probs
                             ? ((q_probs[i] > 0.0f && isfinite(q_probs[i])) ? q_probs[i] : 0.0f)
                             : (((int32_t)i == draft_tok) ? 1.0f : 0.0f);
        const double diff = (double)pi - (double)qi;
        if (diff > 0.0) {
            res_sum += diff;
        }
    }

    if (res_sum <= 1.0e-12) {
        *out_tok = q4_wave_sample_probs(p_probs, vocab, rng);
        return false;
    }

    const double u_res = (rng ? q4_xoshiro128ss_next_open01_f64(rng) : 0.0) * res_sum;
    double cum = 0.0;
    int32_t last_pos = -1;
    for (uint32_t i = 0u; i < vocab; ++i) {
        const float pi = (p_probs[i] > 0.0f && isfinite(p_probs[i])) ? p_probs[i] : 0.0f;
        const float qi = q_probs
                             ? ((q_probs[i] > 0.0f && isfinite(q_probs[i])) ? q_probs[i] : 0.0f)
                             : (((int32_t)i == draft_tok) ? 1.0f : 0.0f);
        const double diff = (double)pi - (double)qi;
        if (diff > 0.0) {
            last_pos = (int32_t)i;
            cum += diff;
            if (u_res < cum) {
                *out_tok = (int32_t)i;
                return false;
            }
        }
    }
    *out_tok = (last_pos >= 0) ? last_pos : q4_wave_sample_probs(p_probs, vocab, rng);
    return false;
}

bool q4_wave_verify_slot_exact(uint32_t sample_mode,
                               const float *p_target_probs,
                               const float *q_draft_probs,
                               uint32_t vocab,
                               int32_t draft_tok,
                               uint64_t slot_seed,
                               q4_xoshiro128ss_t *rng,
                               int32_t *out_tok) {
    if (!p_target_probs || vocab == 0u || !out_tok) return false;

    if (sample_mode == (uint32_t)Q4_WAVE_SAMPLE_GREEDY) {
        const int32_t greedy = q4_wave_argmax_f32(p_target_probs, vocab);
        *out_tok = greedy;
        return (greedy == draft_tok);
    }

    if (sample_mode == (uint32_t)Q4_WAVE_SAMPLE_COUPLED_GUMBEL) {
        if (q_draft_probs != NULL) {
            /* Maximal coupling achieves optimal P(accept) = 1 - TV(p, q) with 0.000% distortion */
            return wave_exact_rejection_step(p_target_probs, q_draft_probs, vocab, draft_tok, rng, out_tok);
        }
        /* Zero-q_probs Exponential-Race / Gumbel-Max coupling (exact marginal p!) */
        const int32_t y = q4_wave_coupled_gumbel_draw(p_target_probs, vocab, slot_seed);
        *out_tok = y;
        return (y == draft_tok);
    }

    /* Q4_WAVE_SAMPLE_REJECTION */
    return wave_exact_rejection_step(p_target_probs, q_draft_probs, vocab, draft_tok, rng, out_tok);
}

/* =========================================================================
 * 4. Persistent Multi-Step Autonomous Wave Executor
 * ========================================================================= */

static bool wave_is_stop_token(const q4_wave_sample_cfg_t *scfg, int32_t tok, bool *out_is_eos) {
    if (out_is_eos) *out_is_eos = false;
    if (tok < 0) return false;
    if ((uint32_t)tok == scfg->eos_token_id) {
        if (out_is_eos) *out_is_eos = true;
        return true;
    }
    const uint32_t n_stop = (scfg->n_stop_tokens <= Q4_SPEC_WAVE_MAX_STOP_TOKENS)
                                ? scfg->n_stop_tokens
                                : Q4_SPEC_WAVE_MAX_STOP_TOKENS;
    for (uint32_t i = 0u; i < n_stop; ++i) {
        if ((uint32_t)tok == scfg->stop_tokens[i]) {
            return true;
        }
    }
    return false;
}

static bool wave_spsc_push(q4_wave_spsc_ring_t *r, const q4_wave_spsc_entry_t *entry) {
    if (!r || !entry || r->capacity == 0u || r->capacity > Q4_SPEC_WAVE_SPSC_CAP) {
        return false;
    }
    /* Invalidate Host-owned consumer cacheline before reading read_idx on cached cDSP DDR. */
    wave_dcache_inv(&r->read_idx, Q4_SPEC_WAVE_CACHELINE);
    if (q4_wave_spsc_available_write(r) == 0u) {
        r->dropped++;
        wave_dcache_clean(&r->write_idx, Q4_SPEC_WAVE_CACHELINE);
        return false;
    }
    const uint32_t w = atomic_load_explicit(&r->write_idx, memory_order_relaxed);
    const uint32_t slot = w & Q4_SPEC_WAVE_SPSC_MASK;
    r->entries[slot] = *entry;
    /* Clean entry payload to DDR strictly before publishing write_idx (DSP-owned line ONLY!). */
    wave_dcache_clean(&r->entries[slot], sizeof(*entry));
    atomic_store_explicit(&r->write_idx, w + 1u, memory_order_release);
    wave_dcache_clean(&r->write_idx, Q4_SPEC_WAVE_CACHELINE);
    return true;
}

static void wave_post_ple_prefetch(q4_wave_ple_mailbox_t *mb,
                                   uint32_t step_idx,
                                   uint32_t seq_pos,
                                   const int32_t *tokens_k,
                                   uint32_t k) {
    if (!mb || !tokens_k || k == 0u) return;
    const uint32_t prev = atomic_load_explicit(&mb->req_seq, memory_order_relaxed);
    /* Invalidate Host-owned ack cacheline before checking ownership handoff. */
    wave_dcache_inv(&mb->ack_seq, Q4_SPEC_WAVE_CACHELINE);
    /* Non-blocking slot ownership handoff: skip posting while Host still owns
     * the previous request (release->acquire happens-before via ack_seq). */
    if (atomic_load_explicit(&mb->ack_seq, memory_order_acquire) != prev) {
        return;
    }
    if (k > Q4_SPEC_WAVE_MAX_K) k = Q4_SPEC_WAVE_MAX_K;
    mb->wave_step = step_idx;
    mb->seq_pos = seq_pos;
    mb->n_tokens = k;
    for (uint32_t i = 0u; i < k; ++i) {
        mb->token_ids[i] = tokens_k[i];
    }
    atomic_store_explicit(&mb->req_seq, prev + 1u, memory_order_release);
    /* Clean ONLY the DSP-owned producer cacheline (first 128 B); never overwrite Host ack_seq. */
    wave_dcache_clean(mb, Q4_SPEC_WAVE_CACHELINE);
}

static uint64_t wave_derive_slot_seed(uint64_t base_seed,
                                      uint32_t wave_id,
                                      uint32_t step_idx,
                                      uint32_t slot_idx) {
    uint64_t z = base_seed
               ^ ((uint64_t)wave_id * 0xD1B54A32D192ED03ULL)
               ^ ((uint64_t)step_idx * 0x9E3779B97F4A7C15ULL)
               ^ ((uint64_t)slot_idx * 0xBF58476D1CE4E5B9ULL);
    return q4_wave_splitmix64(&z);
}

int q4_spec_wave_execute(q4_wave_shm_t *shm,
                         const q4_spec_wave_ops_t *ops,
                         void *ops_user,
                         q4_wave_scratch_t *scratch) {
    if (!shm || !ops || !scratch || !ops->draft_stage1 || !ops->verify_trunk ||
        !ops->commit_rollback || !scratch->target_logits || !scratch->p_probs_tmp) {
        if (shm) {
            shm->result.magic = Q4_SPEC_WAVE_MAGIC;
            shm->result.version = Q4_SPEC_WAVE_ABI_VERSION;
            shm->result.exit_reason = (uint32_t)Q4_WAVE_EXIT_ERROR;
            shm->result.status = Q4_WAVE_ERR_INVALID_ARG;
            wave_dcache_inv(&shm->ctrl, Q4_SPEC_WAVE_CACHELINE);
            atomic_store_explicit(&shm->ctrl.dsp_state, (uint32_t)Q4_WAVE_DSP_FAULT, memory_order_release);
            wave_dcache_clean(&shm->ctrl, Q4_SPEC_WAVE_CACHELINE);
            wave_dcache_clean(&shm->result, sizeof(shm->result));
        }
        return Q4_WAVE_ERR_INVALID_ARG;
    }

    if (shm->ctrl.magic != Q4_SPEC_WAVE_MAGIC ||
        shm->ctrl.version != Q4_SPEC_WAVE_ABI_VERSION ||
        shm->ctrl.opcode != Q4_OP_AUTONOMOUS_SPEC_WAVE) {
        shm->result.magic = Q4_SPEC_WAVE_MAGIC;
        shm->result.version = Q4_SPEC_WAVE_ABI_VERSION;
        shm->result.exit_reason = (uint32_t)Q4_WAVE_EXIT_ERROR;
        shm->result.status = Q4_WAVE_ERR_BAD_MAGIC;
        wave_dcache_inv(&shm->ctrl, Q4_SPEC_WAVE_CACHELINE);
        atomic_store_explicit(&shm->ctrl.dsp_state, (uint32_t)Q4_WAVE_DSP_FAULT, memory_order_release);
        wave_dcache_clean(&shm->ctrl, Q4_SPEC_WAVE_CACHELINE);
        wave_dcache_clean(&shm->result, sizeof(shm->result));
        return Q4_WAVE_ERR_BAD_MAGIC;
    }

    const uint32_t vocab = shm->sample_cfg.vocab_size;
    if (vocab == 0u || vocab > scratch->vocab_cap ||
        (vocab > 256u && (!scratch->work_vals || !scratch->work_ids)) ||
        shm->ctrl.anchor_token_id < 0 ||
        (uint32_t)shm->ctrl.anchor_token_id >= vocab) {
        shm->result.magic = Q4_SPEC_WAVE_MAGIC;
        shm->result.version = Q4_SPEC_WAVE_ABI_VERSION;
        shm->result.exit_reason = (uint32_t)Q4_WAVE_EXIT_ERROR;
        shm->result.status = Q4_WAVE_ERR_INVALID_ARG;
        wave_dcache_inv(&shm->ctrl, Q4_SPEC_WAVE_CACHELINE);
        atomic_store_explicit(&shm->ctrl.dsp_state, (uint32_t)Q4_WAVE_DSP_FAULT, memory_order_release);
        wave_dcache_clean(&shm->ctrl, Q4_SPEC_WAVE_CACHELINE);
        wave_dcache_clean(&shm->result, sizeof(shm->result));
        return Q4_WAVE_ERR_INVALID_ARG;
    }

    memset(&shm->result, 0, sizeof(shm->result));
    shm->result.magic = Q4_SPEC_WAVE_MAGIC;
    shm->result.version = Q4_SPEC_WAVE_ABI_VERSION;
    shm->result.wave_id = shm->ctrl.wave_id;
    shm->result.exit_reason = (uint32_t)Q4_WAVE_EXIT_COMPLETED;
    shm->result.status = Q4_WAVE_OK;

    uint32_t max_steps = shm->ctrl.max_steps;
    if (max_steps == 0u) max_steps = 1u;
    if (max_steps > Q4_SPEC_WAVE_MAX_STEPS) max_steps = Q4_SPEC_WAVE_MAX_STEPS;

    uint32_t max_new_tokens = shm->ctrl.max_new_tokens;
    if (max_new_tokens == 0u) max_new_tokens = max_steps * Q4_SPEC_WAVE_MAX_K;

    uint32_t deadline_us = shm->ctrl.deadline_us;
    if (deadline_us == 0u || deadline_us > Q4_SPEC_WAVE_MAX_DEADLINE_US) {
        deadline_us = Q4_SPEC_WAVE_DEFAULT_DEADLINE_US;
    }

    const uint32_t hot_limit = shm->ctrl.hot_embd_vocab_limit;
    uint32_t seq_pos = shm->ctrl.init_seq_pos;
    int32_t anchor_tok = shm->ctrl.anchor_token_id;
    q4_wave_dspark_cfg_t dspark_live = shm->dspark_cfg;
    uint32_t recent_cold_misses = 0u;

    const uint64_t t_start_us = ops->now_us ? ops->now_us(ops_user) : 0ULL;
    const uint64_t p_start = ops->read_pcycles ? ops->read_pcycles(ops_user) : q4_wave_default_pcycles();

#if !defined(__hexagon__) || defined(Q4_HEXAGON_SIM)
    atomic_store_explicit(&shm->ctrl.dsp_state, (uint32_t)Q4_WAVE_DSP_RUNNING, memory_order_release);
#endif

    uint32_t steps_done = 0u;
    uint32_t total_drafted = 0u;
    uint32_t total_accepted = 0u;
    uint32_t total_emitted = 0u;
    uint32_t total_cold_misses = 0u;
    uint32_t hmx_cliff_steps = 0u;
    uint32_t exit_reason = (uint32_t)Q4_WAVE_EXIT_COMPLETED;
    int final_status = Q4_WAVE_OK;

    for (uint32_t step = 0u; step < max_steps; ++step) {
        /* 1. Preemption check before starting step.
         * On cached Hexagon cDSP DDR, host_preempt shares cacheline 0 with dsp_active_step
         * and dsp_state; invalidate line 0 before polling host_preempt and avoid dirtying
         * line 0 mid-wave so an L1D/L2 eviction can never overwrite a concurrent Host preempt! */
        wave_dcache_inv(&shm->ctrl, Q4_SPEC_WAVE_CACHELINE);
        if (atomic_load_explicit(&shm->ctrl.host_preempt, memory_order_acquire) != 0u) {
            exit_reason = (uint32_t)Q4_WAVE_EXIT_PREEMPTED;
            break;
        }
#if !defined(__hexagon__) || defined(Q4_HEXAGON_SIM)
        atomic_store_explicit(&shm->ctrl.dsp_active_step, step, memory_order_release);
#endif

        /* 2. Bounded deadline check (stays well below 10.0 s FastRPC timeout) */
        if (ops->now_us) {
            const uint64_t now_u = ops->now_us(ops_user);
            if (now_u >= t_start_us && (now_u - t_start_us) >= (uint64_t)deadline_us) {
                exit_reason = (uint32_t)Q4_WAVE_EXIT_DEADLINE;
                break;
            }
        }

        /* 3. Token budget check */
        if (total_emitted >= max_new_tokens) {
            exit_reason = (uint32_t)Q4_WAVE_EXIT_COMPLETED;
            break;
        }

        /* 4. 64K hot on-DSP embedding table guard for anchor token */
        if (hot_limit > 0u && (anchor_tok < 0 || (uint32_t)anchor_tok >= hot_limit)) {
            shm->result.rare_embd_token_id = anchor_tok;
            exit_reason = (uint32_t)Q4_WAVE_EXIT_RARE_EMBD_MISS;
            break;
        }

        const uint64_t p_step0 = ops->read_pcycles ? ops->read_pcycles(ops_user) : q4_wave_default_pcycles();
        q4_wave_step_trace_t *tr = &shm->result.traces[step];
        memset(tr, 0, sizeof(*tr));
        tr->step_idx = step;

        /* 5. Seed deterministic xoshiro128** per-step PRNG */
        q4_xoshiro128ss_t step_rng;
        q4_xoshiro128ss_seed(&step_rng, shm->sample_cfg.base_seed, shm->ctrl.wave_id, step);
        const uint64_t step_seed = wave_derive_slot_seed(
            shm->sample_cfg.base_seed, shm->ctrl.wave_id, step, 0xFFFFu);

        const uint32_t rem_tokens = max_new_tokens - total_emitted;
        uint32_t max_k_allowed = dspark_live.max_k;
        if (max_k_allowed < Q4_SPEC_WAVE_MIN_K) max_k_allowed = Q4_SPEC_WAVE_MIN_K;
        if (max_k_allowed > Q4_SPEC_WAVE_MAX_K) max_k_allowed = Q4_SPEC_WAVE_MAX_K;
        if (rem_tokens < max_k_allowed) max_k_allowed = rem_tokens;

        int32_t draft_toks[Q4_SPEC_WAVE_MAX_DRAFT];
        float draft_confs[Q4_SPEC_WAVE_MAX_DRAFT];
        memset(draft_toks, 0, sizeof(draft_toks));
        memset(draft_confs, 0, sizeof(draft_confs));
        int has_q_s1 = 0;
        int has_q_s2 = 0;
        uint32_t n_s1 = 0u;
        uint32_t n_total_draft = 0u;
        uint32_t stage2_fired = 0u;

        const uint32_t eff_draft_limit =
            (hot_limit > 0u && hot_limit < vocab) ? hot_limit : vocab;

        /* 6. Stage-1 DFlash2 block draft (up to 7 tokens) */
        if (max_k_allowed > 1u) {
            uint32_t req_s1 = max_k_allowed - 1u;
            if (req_s1 > Q4_SPEC_WAVE_STAGE1_MAX_DRAFT) req_s1 = Q4_SPEC_WAVE_STAGE1_MAX_DRAFT;
            int rc_s1 = ops->draft_stage1(ops_user, anchor_tok, seq_pos, req_s1, vocab, step_seed,
                                          draft_toks, draft_confs, scratch->draft_q_probs, &has_q_s1);
            if (rc_s1 < 0) {
                exit_reason = (uint32_t)Q4_WAVE_EXIT_ERROR;
                final_status = rc_s1;
                break;
            }
            n_s1 = ((uint32_t)rc_s1 <= req_s1) ? (uint32_t)rc_s1 : req_s1;
            /* Fail-closed vocab & hot-embedding truncation BEFORE Stage-2 uses draft_toks[n_s1-1] */
            for (uint32_t i = 0u; i < n_s1; ++i) {
                if (draft_toks[i] < 0 || (uint32_t)draft_toks[i] >= eff_draft_limit) {
                    n_s1 = i;
                    break;
                }
            }
            n_total_draft = n_s1;
        }

        /* 7. Initial DSpark + BigMoMo schedule to decide whether Stage-2 K=8+8 cascade fires */
        q4_wave_dspark_cfg_t step_dspark = dspark_live;
        if (step_dspark.max_k > max_k_allowed) step_dspark.max_k = max_k_allowed;
        if (step_dspark.min_k > step_dspark.max_k) step_dspark.min_k = step_dspark.max_k;

        q4_wave_k_plan_t plan;
        (void)q4_wave_schedule_k(&step_dspark, draft_confs, n_s1, recent_cold_misses, &plan);

        if (plan.stage2_enabled != 0u &&
            ops->draft_stage2 != NULL &&
            n_s1 == Q4_SPEC_WAVE_STAGE1_MAX_DRAFT &&
            max_k_allowed > 8u) {
            uint32_t req_s2 = max_k_allowed - 1u - n_s1;
            if (req_s2 > Q4_SPEC_WAVE_STAGE2_MAX_DRAFT) req_s2 = Q4_SPEC_WAVE_STAGE2_MAX_DRAFT;
            float *q_s2_ptr = scratch->draft_q_probs
                                  ? (scratch->draft_q_probs + (size_t)n_s1 * (size_t)vocab)
                                  : NULL;
            int rc_s2 = ops->draft_stage2(ops_user,
                                          draft_toks[n_s1 - 1u],
                                          seq_pos + n_s1,
                                          req_s2,
                                          vocab,
                                          step_seed ^ 0x5A5A5A5AULL,
                                          draft_toks + n_s1,
                                          draft_confs + n_s1,
                                          q_s2_ptr,
                                          &has_q_s2);
            if (rc_s2 < 0) {
                exit_reason = (uint32_t)Q4_WAVE_EXIT_ERROR;
                final_status = rc_s2;
                break;
            }
            uint32_t n_s2 = ((uint32_t)rc_s2 <= req_s2) ? (uint32_t)rc_s2 : req_s2;
            for (uint32_t i = 0u; i < n_s2; ++i) {
                if (draft_toks[n_s1 + i] < 0 || (uint32_t)draft_toks[n_s1 + i] >= eff_draft_limit) {
                    n_s2 = i;
                    break;
                }
            }
            if (n_s2 > 0u) {
                n_total_draft = n_s1 + n_s2;
                stage2_fired = 1u;
                /* Re-evaluate ragged K with full Stage-1 + Stage-2 DSpark confidences */
                (void)q4_wave_schedule_k(&step_dspark, draft_confs, n_total_draft, recent_cold_misses, &plan);
            }
        }

        /* Clamp planned verify batch K to available drafted tokens + 1 anchor */
        uint32_t verify_k = plan.chosen_k;
        if (verify_k > n_total_draft + 1u) verify_k = n_total_draft + 1u;
        if (verify_k < 1u) verify_k = 1u;
        if (verify_k > max_k_allowed) verify_k = max_k_allowed;

        /* Fail-closed vocab & 64K hot-embedding guard: never pass out-of-vocab or rare IDs */
        if (verify_k > 1u) {
            for (uint32_t i = 0u; i + 1u < verify_k; ++i) {
                if (draft_toks[i] < 0 || (uint32_t)draft_toks[i] >= eff_draft_limit) {
                    verify_k = i + 1u;
                    break;
                }
            }
        }

        const uint32_t n_draft_used = verify_k - 1u;
        int32_t verify_tokens[Q4_SPEC_WAVE_MAX_K];
        verify_tokens[0] = anchor_tok;
        for (uint32_t i = 0u; i < n_draft_used; ++i) {
            verify_tokens[1u + i] = draft_toks[i];
        }

        /* 8. Fire-and-forget async PLE prefetch mailbox before Layer 0 */
        wave_post_ple_prefetch(&shm->ple_mb, step, seq_pos, verify_tokens, verify_k);

        /* 9. Execute non-mutating target trunk verification over verify_tokens[0..verify_k-1] */
        uint32_t miss_layer = 0u;
        uint32_t miss_expert = 0u;
        uint32_t step_cold_misses = 0u;
        int vrc = ops->verify_trunk(ops_user, verify_tokens, verify_k, seq_pos, vocab,
                                    scratch->target_logits, &miss_layer, &miss_expert, &step_cold_misses);
        if (vrc == Q4_WAVE_VERIFY_COLD_MISS) {
            shm->result.miss_layer_id = miss_layer;
            shm->result.miss_expert_id = miss_expert;
            total_cold_misses += (step_cold_misses > 0u) ? step_cold_misses : 1u;
            tr->planned_k = verify_k;
            tr->n_drafted = n_draft_used;
            tr->cold_misses = (step_cold_misses > 0u) ? step_cold_misses : 1u;
            tr->stage2_cascaded = stage2_fired;
            tr->step_exit_reason = (uint32_t)Q4_WAVE_EXIT_COLD_MISS;
            tr->step_pcycles = (ops->read_pcycles ? ops->read_pcycles(ops_user) : q4_wave_default_pcycles()) - p_step0;
            exit_reason = (uint32_t)Q4_WAVE_EXIT_COLD_MISS;
            break;
        }
        if (vrc != Q4_WAVE_VERIFY_OK) {
            exit_reason = (uint32_t)Q4_WAVE_EXIT_ERROR;
            final_status = vrc;
            break;
        }

        recent_cold_misses = step_cold_misses;
        total_cold_misses += step_cold_misses;

        /* 10. On-DSP exact verification & emission (0.000% distribution distortion) */
        const uint32_t eff_mode = (!isfinite(shm->sample_cfg.temperature) || shm->sample_cfg.temperature <= 0.0f)
                                      ? (uint32_t)Q4_WAVE_SAMPLE_GREEDY
                                      : shm->sample_cfg.mode;
        const bool have_all_q = (scratch->draft_q_probs != NULL) &&
                                (has_q_s1 != 0) &&
                                (n_draft_used <= n_s1 || has_q_s2 != 0);

        uint32_t step_accepted = 0u;
        uint32_t step_emitted = 0u;
        int32_t last_tok = anchor_tok;
        bool step_stopped = false;
        uint32_t step_stop_reason = (uint32_t)Q4_WAVE_EXIT_COMPLETED;
        bool rejected = false;

        for (uint32_t i = 0u; i < n_draft_used; ++i) {
            const float *row_logits = scratch->target_logits + (size_t)i * (size_t)vocab;
            int prc = q4_wave_logits_to_probs(row_logits, vocab,
                                              shm->sample_cfg.temperature,
                                              shm->sample_cfg.top_k,
                                              shm->sample_cfg.top_p,
                                              shm->sample_cfg.min_p,
                                              scratch->p_probs_tmp,
                                              scratch->work_vals,
                                              scratch->work_ids);
            if (prc != Q4_WAVE_OK) {
                exit_reason = (uint32_t)Q4_WAVE_EXIT_ERROR;
                final_status = prc;
                step_stopped = true;
                step_stop_reason = exit_reason;
                break;
            }

            const float *q_row = have_all_q
                                     ? (scratch->draft_q_probs + (size_t)i * (size_t)vocab)
                                     : NULL;
            const uint64_t slot_seed = wave_derive_slot_seed(
                shm->sample_cfg.base_seed, shm->ctrl.wave_id, step, i);
            int32_t out_tok = 0;
            const bool acc = q4_wave_verify_slot_exact(
                eff_mode, scratch->p_probs_tmp, q_row, vocab, draft_toks[i], slot_seed, &step_rng, &out_tok);

            bool is_eos = false;
            const bool is_stop = wave_is_stop_token(&shm->sample_cfg, out_tok, &is_eos);
            q4_wave_spsc_entry_t ent;
            ent.token_id = out_tok;
            ent.seq_pos = seq_pos + step_emitted;
            ent.wave_step = (uint16_t)step;
            ent.draft_slot = acc ? (uint16_t)i : 0xFFFFu;
            ent.flags = (acc ? Q4_WAVE_TOK_FLAG_ACCEPTED_DRAFT : Q4_WAVE_TOK_FLAG_BONUS_OR_RESAMP)
                      | (is_eos ? Q4_WAVE_TOK_FLAG_EOS : 0u)
                      | ((is_stop && !is_eos) ? Q4_WAVE_TOK_FLAG_STOP : 0u);

            if (!wave_spsc_push(&shm->spsc, &ent)) {
                step_stopped = true;
                step_stop_reason = (uint32_t)Q4_WAVE_EXIT_RING_FULL;
                break;
            }
            step_emitted++;
            last_tok = out_tok;
            if (acc) {
                step_accepted++;
            } else {
                rejected = true;
            }

            if (is_stop) {
                step_stopped = true;
                step_stop_reason = is_eos ? (uint32_t)Q4_WAVE_EXIT_EOS
                                          : (uint32_t)Q4_WAVE_EXIT_STOP_TOKEN;
                break;
            }
            if (rejected || (total_emitted + step_emitted) >= max_new_tokens) {
                break;
            }
        }

        /* 11. All drafted tokens accepted (or K==1) -> emit exact bonus token from slot n_draft_used */
        if (!rejected && !step_stopped && (total_emitted + step_emitted) < max_new_tokens) {
            const float *bonus_logits = scratch->target_logits + (size_t)n_draft_used * (size_t)vocab;
            int prc = q4_wave_logits_to_probs(bonus_logits, vocab,
                                              shm->sample_cfg.temperature,
                                              shm->sample_cfg.top_k,
                                              shm->sample_cfg.top_p,
                                              shm->sample_cfg.min_p,
                                              scratch->p_probs_tmp,
                                              scratch->work_vals,
                                              scratch->work_ids);
            if (prc != Q4_WAVE_OK) {
                exit_reason = (uint32_t)Q4_WAVE_EXIT_ERROR;
                final_status = prc;
                step_stopped = true;
                step_stop_reason = exit_reason;
            } else {
                int32_t bonus_tok = 0;
                if (eff_mode == (uint32_t)Q4_WAVE_SAMPLE_GREEDY) {
                    bonus_tok = q4_wave_argmax_f32(scratch->p_probs_tmp, vocab);
                } else if (eff_mode == (uint32_t)Q4_WAVE_SAMPLE_COUPLED_GUMBEL) {
                    const uint64_t bseed = wave_derive_slot_seed(
                        shm->sample_cfg.base_seed, shm->ctrl.wave_id, step, n_draft_used);
                    bonus_tok = q4_wave_coupled_gumbel_draw(scratch->p_probs_tmp, vocab, bseed);
                } else {
                    bonus_tok = q4_wave_sample_probs(scratch->p_probs_tmp, vocab, &step_rng);
                }

                bool is_eos = false;
                const bool is_stop = wave_is_stop_token(&shm->sample_cfg, bonus_tok, &is_eos);
                q4_wave_spsc_entry_t ent;
                ent.token_id = bonus_tok;
                ent.seq_pos = seq_pos + step_emitted;
                ent.wave_step = (uint16_t)step;
                ent.draft_slot = 0xFFFFu;
                ent.flags = Q4_WAVE_TOK_FLAG_BONUS_OR_RESAMP
                          | (is_eos ? Q4_WAVE_TOK_FLAG_EOS : 0u)
                          | ((is_stop && !is_eos) ? Q4_WAVE_TOK_FLAG_STOP : 0u);
                if (!wave_spsc_push(&shm->spsc, &ent)) {
                    step_stopped = true;
                    step_stop_reason = (uint32_t)Q4_WAVE_EXIT_RING_FULL;
                } else {
                    step_emitted++;
                    last_tok = bonus_tok;
                    if (is_stop) {
                        step_stopped = true;
                        step_stop_reason = is_eos ? (uint32_t)Q4_WAVE_EXIT_EOS
                                                  : (uint32_t)Q4_WAVE_EXIT_STOP_TOKEN;
                    }
                }
            }
        }

        /* 12. Commit exact n_keep tokens & roll back rejected draft state (0-byte diff!) */
        if (final_status == Q4_WAVE_OK && step_emitted > 0u) {
            uint32_t n_keep = step_emitted;
            if (n_keep > verify_k) n_keep = verify_k;
            int crc = ops->commit_rollback(ops_user, seq_pos, n_keep, last_tok);
            if (crc != Q4_WAVE_OK) {
                exit_reason = (uint32_t)Q4_WAVE_EXIT_ERROR;
                final_status = crc;
                step_stopped = true;
                step_stop_reason = exit_reason;
            }
        }
        if (step_stopped && step_emitted == 0u) {
            exit_reason = step_stop_reason;
            break;
        }

        /* 13. Update running EMAs for next step in the SAME persistent wave */
        const float alpha = wave_clampf(dspark_live.ema_alpha, 0.05f, 0.90f);
        if (n_draft_used > 0u) {
            const float step_rate = (float)step_accepted / (float)n_draft_used;
            dspark_live.accept_rate_ema = (1.0f - alpha) * dspark_live.accept_rate_ema + alpha * step_rate;
        }
        {
            const float exp_total = fmaxf(40.0f * q4_wave_sm8850_unique_experts(verify_k), 1.0f);
            const float step_hit = wave_clampf(1.0f - ((float)step_cold_misses / exp_total), 0.0f, 1.0f);
            dspark_live.ram_hit_rate_ema = (1.0f - alpha) * dspark_live.ram_hit_rate_ema + alpha * step_hit;
        }

        /* Record rich per-step diagnostics */
        float mean_c = 0.0f;
        float prod_c = 1.0f;
        for (uint32_t i = 0u; i < n_draft_used; ++i) {
            float c = wave_clampf(draft_confs[i], 0.0f, 1.0f);
            mean_c += c;
            prod_c *= c;
        }
        if (n_draft_used > 0u) mean_c /= (float)n_draft_used;

        const uint64_t p_step1 = ops->read_pcycles ? ops->read_pcycles(ops_user) : q4_wave_default_pcycles();
        tr->planned_k = verify_k;
        tr->n_drafted = n_draft_used;
        tr->n_accepted = step_accepted;
        tr->n_emitted = step_emitted;
        tr->cold_misses = step_cold_misses;
        tr->stage2_cascaded = stage2_fired;
        tr->hmx_cliff_hit = (verify_k >= Q4_SPEC_WAVE_HMX_CLIFF_K) ? 1u : 0u;
        tr->next_anchor_tok = last_tok;
        tr->step_exit_reason = step_stopped ? step_stop_reason : (uint32_t)Q4_WAVE_EXIT_COMPLETED;
        tr->mean_conf = mean_c;
        tr->prefix_survival = prod_c;
        tr->bigmomo_tok_per_ms = plan.est_tok_per_ms;
        tr->step_pcycles = p_step1 - p_step0;

        if (tr->hmx_cliff_hit != 0u) hmx_cliff_steps++;
        steps_done++;
        total_drafted += n_draft_used;
        total_accepted += step_accepted;
        total_emitted += step_emitted;
        seq_pos += step_emitted;
        anchor_tok = last_tok;

        if (step_stopped) {
            exit_reason = step_stop_reason;
            break;
        }
    }

    const uint64_t t_end_us = ops->now_us ? ops->now_us(ops_user) : 0ULL;
    const uint64_t p_end = ops->read_pcycles ? ops->read_pcycles(ops_user) : q4_wave_default_pcycles();

    shm->result.exit_reason = exit_reason;
    shm->result.status = final_status;
    shm->result.steps_executed = steps_done;
    shm->result.total_drafted = total_drafted;
    shm->result.total_accepted = total_accepted;
    shm->result.total_emitted = total_emitted;
    shm->result.final_seq_pos = seq_pos;
    shm->result.final_anchor_token = anchor_tok;
    shm->result.rtt_saved_count = (steps_done > 1u) ? (steps_done - 1u) : 0u;
    shm->result.hmx_cliff_steps = hmx_cliff_steps;
    shm->result.total_pcycles = p_end - p_start;
    shm->result.total_elapsed_us = (t_end_us >= t_start_us) ? (t_end_us - t_start_us) : 0ULL;
    shm->result.mean_accepted_len = (steps_done > 0u)
                                        ? ((float)total_emitted / (float)steps_done)
                                        : 0.0f;
    shm->result.updated_accept_ema = dspark_live.accept_rate_ema;
    shm->result.updated_hit_rate_ema = dspark_live.ram_hit_rate_ema;
    shm->result.total_cold_misses = total_cold_misses;

#if defined(__hexagon__) && !defined(Q4_HEXAGON_SIM)
    /* Refresh line 0 once at wave exit to preserve host_preempt before publishing final state. */
    wave_dcache_inv(&shm->ctrl, Q4_SPEC_WAVE_CACHELINE);
    atomic_store_explicit(&shm->ctrl.dsp_active_step,
                          (steps_done > 0u) ? (steps_done - 1u) : 0u,
                          memory_order_release);
#endif
    atomic_store_explicit(&shm->ctrl.dsp_state,
                          (final_status == Q4_WAVE_OK) ? (uint32_t)Q4_WAVE_DSP_EXITED
                                                       : (uint32_t)Q4_WAVE_DSP_FAULT,
                          memory_order_release);
    wave_dcache_clean(&shm->ctrl, Q4_SPEC_WAVE_CACHELINE);
    wave_dcache_clean(&shm->result, sizeof(shm->result));
    return final_status;
}

/* =========================================================================
 * 5. Additive V8 TreeWY-MFD-Footprint Extensions:
 *    - Exact 48 KiB L0 Hot-Token-to-Expert LUT (0-FLOP lookup)
 *    - 2D (M, d) Expert-Activation Footprint E_union(M, d) Scheduler
 *    - 0-FLOP Cold-Miss Branch Pruner for 8 GB Phones
 *    - Exact 0.000% TVD Multi-Branch Tree Verifier (Rejection & Coupled Gumbel)
 * ========================================================================= */

void q4_wave_l0_lut_init(q4_wave_l0_lut_t *lut) {
    if (!lut) return;
    for (uint32_t i = 0u; i < Q4_WAVE_L0_LUT_ENTRIES; ++i) {
        lut->entries[i].tag_token_id = Q4_WAVE_L0_LUT_EMPTY_TAG;
        memset(lut->entries[i].top8_experts, 0, sizeof(lut->entries[i].top8_experts));
    }
}

void q4_wave_l0_lut_update(q4_wave_l0_lut_t *lut,
                           uint32_t token_id,
                           const uint8_t *experts,
                           uint32_t n_experts) {
    if (!lut || !experts || n_experts == 0u || token_id == Q4_WAVE_L0_LUT_EMPTY_TAG) {
        return;
    }
    const uint32_t slot = q4_wave_l0_lut_slot(token_id);
    q4_wave_l0_lut_entry_t *e = &lut->entries[slot];
    e->tag_token_id = token_id;
    const uint32_t copy_n = (n_experts < Q4_WAVE_L0_LUT_TOP_K) ? n_experts : Q4_WAVE_L0_LUT_TOP_K;
    memcpy(e->top8_experts, experts, copy_n);
    for (uint32_t i = copy_n; i < Q4_WAVE_L0_LUT_TOP_K; ++i) {
        e->top8_experts[i] = experts[copy_n - 1u];
    }
}

bool q4_wave_l0_lut_lookup(const q4_wave_l0_lut_t *lut,
                           uint32_t token_id,
                           uint8_t out_top8[Q4_WAVE_L0_LUT_TOP_K]) {
    if (!lut || token_id == Q4_WAVE_L0_LUT_EMPTY_TAG) return false;
    const uint32_t slot = q4_wave_l0_lut_slot(token_id);
    const q4_wave_l0_lut_entry_t *e = &lut->entries[slot];
    if (e->tag_token_id != token_id) return false;
    if (out_top8) {
        memcpy(out_top8, e->top8_experts, Q4_WAVE_L0_LUT_TOP_K);
    }
    return true;
}

static inline uint32_t wave_popcount_u64(uint64_t x) {
    uint32_t c = 0u;
    while (x != 0ULL) {
        x &= (x - 1ULL);
        c++;
    }
    return c;
}

static inline uint32_t wave_popcount_256(const uint64_t bm[4]) {
    return wave_popcount_u64(bm[0]) + wave_popcount_u64(bm[1]) +
           wave_popcount_u64(bm[2]) + wave_popcount_u64(bm[3]);
}

float q4_wave_sm8850_unique_experts_2d(uint32_t m_branches, uint32_t branch_depth) {
    if (m_branches == 0u || branch_depth == 0u) {
        return q4_wave_sm8850_unique_experts(1u);
    }
    /* Compute in uint64_t & clamp before multiplication so arbitrary uint32_t
     * inputs saturate monotonically without modulo-2^32 wrap! */
    const uint64_t k64 = 1ULL + (uint64_t)m_branches * (uint64_t)branch_depth;
    const uint32_t k = (k64 > (uint64_t)Q4_SPEC_WAVE_MAX_K)
                           ? Q4_SPEC_WAVE_MAX_K
                           : (uint32_t)k64;
    const float u_1d = q4_wave_sm8850_unique_experts(k);
    if (m_branches <= 1u) {
        return u_1d;
    }

    const uint64_t br_k64 = 1ULL + (uint64_t)branch_depth;
    const uint32_t br_k = (br_k64 > (uint64_t)Q4_SPEC_WAVE_MAX_K)
                              ? Q4_SPEC_WAVE_MAX_K
                              : (uint32_t)br_k64;
    const uint32_t m_eff = (m_branches > Q4_WAVE_TREE_MAX_BRANCHES)
                               ? Q4_WAVE_TREE_MAX_BRANCHES
                               : m_branches;
    const float u_br = fmaxf(q4_wave_sm8850_unique_experts(br_k) - 8.0f, 0.0f);
    double p_miss = 1.0 - ((double)u_br / 248.0);
    if (p_miss < 0.0) p_miss = 0.0;
    const double u_indep_tree = 256.0 - 248.0 * pow(p_miss, (double)m_eff);

    const float div_alpha = 0.25f + 0.10f * (float)(m_eff - 2u);
    const float excess = (u_indep_tree > (double)u_1d)
                             ? (float)(u_indep_tree - (double)u_1d)
                             : 0.0f;
    return wave_clampf(u_1d + div_alpha * excess, u_1d, 256.0f);
}

/* Compute ragged-tree 2D unique expert footprint for arbitrary per-branch lengths kept[0..n_b-1]. */
static float wave_ragged_tree_e_union(uint32_t n_branches, const uint32_t kept[Q4_WAVE_TREE_MAX_BRANCHES]) {
    uint32_t total_draft = 0u;
    uint32_t active_m = 0u;
    double prod_miss = 1.0;

    for (uint32_t m = 0u; m < n_branches; ++m) {
        if (kept[m] == 0u) continue;
        active_m++;
        total_draft += kept[m];
        uint32_t br_k = 1u + kept[m];
        if (br_k > Q4_SPEC_WAVE_MAX_K) br_k = Q4_SPEC_WAVE_MAX_K;
        const float u_br = fmaxf(q4_wave_sm8850_unique_experts(br_k) - 8.0f, 0.0f);
        double pm = 1.0 - ((double)u_br / 248.0);
        if (pm < 0.0) pm = 0.0;
        prod_miss *= pm;
    }

    uint32_t total_k = 1u + total_draft;
    if (total_k > Q4_SPEC_WAVE_MAX_K) total_k = Q4_SPEC_WAVE_MAX_K;
    const float u_1d = q4_wave_sm8850_unique_experts(total_k);
    if (active_m <= 1u) {
        return u_1d;
    }

    const double u_indep = 256.0 - 248.0 * prod_miss;
    const float m_clamp = (active_m > Q4_WAVE_TREE_MAX_BRANCHES)
                              ? (float)Q4_WAVE_TREE_MAX_BRANCHES
                              : (float)active_m;
    const float div_alpha = 0.25f + 0.10f * (m_clamp - 2.0f);
    const float excess = (u_indep > (double)u_1d) ? (float)(u_indep - (double)u_1d) : 0.0f;
    return wave_clampf(u_1d + div_alpha * excess, u_1d, 256.0f);
}

typedef struct wave_tree_eval_s {
    uint32_t active_m;
    uint32_t max_d;
    uint32_t total_k;
    uint32_t lut_hits;
    uint32_t lut_misses;
    uint32_t l0_cold_experts;
    float    e_union;
    float    eal;
    float    step_ms;
    float    tok_per_ms;
} wave_tree_eval_t;

static void wave_eval_tree_candidate(const q4_wave_dspark_cfg_t *cfg,
                                     const q4_wave_l0_lut_t *l0_lut,
                                     const uint64_t l0_hot_bm[4],
                                     int32_t anchor_tok,
                                     uint32_t n_branches,
                                     const uint32_t kept[Q4_WAVE_TREE_MAX_BRANCHES],
                                     const int32_t *branch_tokens,
                                     const float *surv,
                                     uint32_t recent_cold_misses,
                                     wave_tree_eval_t *out) {
    memset(out, 0, sizeof(*out));
    const bool enable_bigmomo = (cfg->flags & Q4_DSPARK_FLAG_BIGMOMO_PRUNE) != 0u;
    const bool is_16gb        = (cfg->flags & Q4_DSPARK_FLAG_16GB_RESIDENT) != 0u;
    const float ufs_bw = (isfinite(cfg->ufs_bw_gbps) && cfg->ufs_bw_gbps > 0.25f)
                             ? cfg->ufs_bw_gbps
                             : 3.551f;
    const float dense_ms = (isfinite(cfg->dense_verify_ms) && cfg->dense_verify_ms > 0.5f)
                               ? cfg->dense_verify_ms
                               : 16.80f;
    const float s1_ms = (isfinite(cfg->draft_stage1_ms) && cfg->draft_stage1_ms >= 0.0f)
                            ? cfg->draft_stage1_ms
                            : 4.30f;

    uint32_t active_m = 0u;
    uint32_t max_d = 0u;
    uint32_t total_draft = 0u;
    float eal = 1.0f;

    uint64_t union_all[4]  = { 0ULL, 0ULL, 0ULL, 0ULL };
    uint64_t union_cold[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    uint64_t hot_bm_aligned[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    const bool has_hot_bm = (l0_hot_bm != NULL);
    if (has_hot_bm) {
        memcpy(hot_bm_aligned, (const void *)l0_hot_bm, sizeof(hot_bm_aligned));
    }
    uint32_t lut_hits = 0u;
    uint32_t lut_misses = 0u;

    /* 0-FLOP anchor lookup in 48 KiB L0 LUT */
    if (l0_lut && has_hot_bm && anchor_tok >= 0) {
        uint8_t top8[Q4_WAVE_L0_LUT_TOP_K];
        if (q4_wave_l0_lut_lookup(l0_lut, (uint32_t)anchor_tok, top8)) {
            lut_hits++;
            for (uint32_t e = 0u; e < Q4_WAVE_L0_LUT_TOP_K; ++e) {
                const uint32_t eid = (uint32_t)top8[e];
                const uint32_t w = eid >> 6;
                const uint64_t bit = 1ULL << (eid & 63u);
                union_all[w] |= bit;
                if ((hot_bm_aligned[w] & bit) == 0ULL) {
                    union_cold[w] |= bit;
                }
            }
        } else {
            lut_misses++;
        }
    }

    for (uint32_t m = 0u; m < n_branches; ++m) {
        if (kept[m] == 0u) continue;
        active_m++;
        if (kept[m] > max_d) max_d = kept[m];
        total_draft += kept[m];
        for (uint32_t r = 0u; r < kept[m]; ++r) {
            const size_t idx_mr = (size_t)m * Q4_SPEC_WAVE_MAX_DRAFT + r;
            eal += surv[idx_mr];
            if (l0_lut && has_hot_bm && branch_tokens != NULL && branch_tokens[idx_mr] >= 0) {
                uint8_t top8[Q4_WAVE_L0_LUT_TOP_K];
                if (q4_wave_l0_lut_lookup(l0_lut, (uint32_t)branch_tokens[idx_mr], top8)) {
                    lut_hits++;
                    for (uint32_t e = 0u; e < Q4_WAVE_L0_LUT_TOP_K; ++e) {
                        const uint32_t eid = (uint32_t)top8[e];
                        const uint32_t w = eid >> 6;
                        const uint64_t bit = 1ULL << (eid & 63u);
                        union_all[w] |= bit;
                        if ((hot_bm_aligned[w] & bit) == 0ULL) {
                            union_cold[w] |= bit;
                        }
                    }
                } else {
                    lut_misses++;
                }
            }
        }
    }

    const uint32_t total_k = 1u + total_draft;
    const float e_union = wave_ragged_tree_e_union(n_branches, kept);
    const uint32_t l0_all_cnt  = wave_popcount_256(union_all);
    const uint32_t l0_cold_cnt = wave_popcount_256(union_cold);

    /* Base EMA cold-miss fraction for 8 GB phones */
    float ema_miss_frac = 0.0f;
    if (enable_bigmomo && !is_16gb) {
        const float hit_ema = wave_clampf(cfg->ram_hit_rate_ema, 0.0f, 1.0f);
        ema_miss_frac = 1.0f - hit_ema;
        if (recent_cold_misses > 0u) {
            const float pen = wave_clampf(cfg->cold_miss_spike_penalty, 0.0f, 1.0f);
            ema_miss_frac = wave_clampf(ema_miss_frac + pen * (float)recent_cold_misses, 0.0f, 1.0f);
        }
    }

    /* Combine exact 0-FLOP L0 LUT cold-miss ratio with EMA prior on 8 GB UFS-streaming devices */
    float eff_miss_frac = ema_miss_frac;
    if (enable_bigmomo && !is_16gb && l0_lut && l0_hot_bm && l0_all_cnt > 0u) {
        const float l0_cold_frac = (float)l0_cold_cnt / (float)l0_all_cnt;
        const float lut_cov = (float)lut_hits / (float)(lut_hits + lut_misses);
        /* Exact L0 coverage directly informs Layer-0 + correlated shallow-layer UFS spill */
        eff_miss_frac = wave_clampf(lut_cov * l0_cold_frac + (1.0f - lut_cov) * ema_miss_frac, 0.0f, 1.0f);
    }

    const float moe_mib = 40.0f * e_union * (592.0f / 1024.0f);
    const float t_ddr = dense_ms + (moe_mib * 1.048576f / 62.46f);
    /* Add exact L0 cold-miss burst penalty + 39-layer scaled UFS spill */
    float t_ufs = 0.0f;
    if (enable_bigmomo && !is_16gb) {
        t_ufs = (moe_mib * eff_miss_frac * 1.048576f) / ufs_bw;
        if (l0_lut && l0_hot_bm && l0_cold_cnt > 0u) {
            /* Direct Layer-0 exact cold UFS read cost (592 KiB/expert) */
            const float l0_cold_mib = (float)l0_cold_cnt * (592.0f / 1024.0f);
            t_ufs += (l0_cold_mib * 1.048576f) / ufs_bw;
        }
    }
    /* Single-pass B=16 MFD tree forward costs 1 DFlash2 draft pass (s1_ms) regardless of M! */
    const float t_draft = (total_k <= 1u) ? 0.0f : s1_ms;
    const float t_tot = fmaxf(t_ddr + t_ufs + t_draft, 1.0e-3f);

    out->active_m = active_m;
    out->max_d = max_d;
    out->total_k = total_k;
    out->lut_hits = lut_hits;
    out->lut_misses = lut_misses;
    out->l0_cold_experts = l0_cold_cnt;
    out->e_union = e_union;
    out->eal = eal;
    out->step_ms = t_tot;
    out->tok_per_ms = eal / t_tot;
}

static void wave_build_normalized_tree_surv(uint32_t n_branches,
                                            const uint32_t *branch_lens,
                                            const float *branch_confs,
                                            float *out_surv) {
    memset(out_surv, 0, sizeof(float) * Q4_WAVE_TREE_MAX_BRANCHES * Q4_SPEC_WAVE_MAX_DRAFT);
    float root_sum = 0.0f;
    for (uint32_t m = 0u; m < n_branches; ++m) {
        if (branch_lens[m] > 0u) {
            root_sum += wave_clampf(branch_confs[(size_t)m * Q4_SPEC_WAVE_MAX_DRAFT], 0.0f, 1.0f);
        }
    }
    const float root_norm = (root_sum > 1.0f) ? (1.0f / root_sum) : 1.0f;
    for (uint32_t m = 0u; m < n_branches; ++m) {
        uint32_t lim = branch_lens[m];
        if (lim > Q4_SPEC_WAVE_MAX_DRAFT) lim = Q4_SPEC_WAVE_MAX_DRAFT;
        float acc = root_norm;
        const size_t base = (size_t)m * Q4_SPEC_WAVE_MAX_DRAFT;
        for (uint32_t r = 0u; r < lim; ++r) {
            acc *= wave_clampf(branch_confs[base + r], 0.0f, 1.0f);
            out_surv[base + r] = acc;
        }
    }
}

int q4_wave_schedule_tree_2d(const q4_wave_dspark_cfg_t *cfg,
                             uint32_t n_branches,
                             const uint32_t *branch_lens,
                             const float *branch_confs,
                             uint32_t recent_cold_misses,
                             q4_wave_tree_plan_t *out_plan) {
    if (!cfg || !branch_lens || !branch_confs || !out_plan ||
        n_branches == 0u || n_branches > Q4_WAVE_TREE_MAX_BRANCHES) {
        return Q4_WAVE_ERR_INVALID_ARG;
    }
    memset(out_plan, 0, sizeof(*out_plan));

    uint32_t min_k = cfg->min_k;
    uint32_t max_k = cfg->max_k;
    if (min_k < Q4_SPEC_WAVE_MIN_K) min_k = Q4_SPEC_WAVE_MIN_K;
    if (min_k > Q4_SPEC_WAVE_MAX_K) min_k = Q4_SPEC_WAVE_MAX_K;
    if (max_k < min_k) max_k = min_k;
    if (max_k > Q4_SPEC_WAVE_MAX_K) max_k = Q4_SPEC_WAVE_MAX_K;

    float surv[Q4_WAVE_TREE_MAX_BRANCHES * Q4_SPEC_WAVE_MAX_DRAFT];
    wave_build_normalized_tree_surv(n_branches, branch_lens, branch_confs, surv);

    /* Collect non-empty branches cleanly so empty leading branches (e.g. lens={0,5,5}) work */
    uint32_t active_idx[Q4_WAVE_TREE_MAX_BRANCHES];
    uint32_t n_active = 0u;
    for (uint32_t m = 0u; m < n_branches; ++m) {
        if (branch_lens[m] > 0u) {
            active_idx[n_active++] = m;
        }
    }

    uint32_t best_kept[Q4_WAVE_TREE_MAX_BRANCHES] = { 0u, 0u, 0u, 0u };
    wave_tree_eval_t best_ev;
    wave_eval_tree_candidate(cfg, NULL, NULL, -1, n_branches, best_kept, NULL, surv, recent_cold_misses, &best_ev);
    bool have_min_k = (best_ev.total_k >= min_k);

    /* Score all symmetric 2D (M branches x depth d, K = 1 + M*d <= max_k) topologies */
    for (uint32_t m_cand = 1u; m_cand <= n_active; ++m_cand) {
        uint32_t max_d_avail = Q4_SPEC_WAVE_MAX_DRAFT;
        for (uint32_t a = 0u; a < m_cand; ++a) {
            const uint32_t orig_m = active_idx[a];
            if (branch_lens[orig_m] < max_d_avail) max_d_avail = branch_lens[orig_m];
        }
        const uint32_t max_d_budget = (max_k > 1u) ? ((max_k - 1u) / m_cand) : 0u;
        const uint32_t max_d = (max_d_avail < max_d_budget) ? max_d_avail : max_d_budget;

        for (uint32_t d_cand = 1u; d_cand <= max_d; ++d_cand) {
            uint32_t kept[Q4_WAVE_TREE_MAX_BRANCHES] = { 0u, 0u, 0u, 0u };
            for (uint32_t a = 0u; a < m_cand; ++a) kept[active_idx[a]] = d_cand;

            wave_tree_eval_t ev;
            wave_eval_tree_candidate(cfg, NULL, NULL, -1, n_branches, kept, NULL, surv, recent_cold_misses, &ev);
            const bool meets_min = (ev.total_k >= min_k);
            if ((meets_min && !have_min_k) ||
                (meets_min == have_min_k && ev.tok_per_ms > best_ev.tok_per_ms)) {
                best_ev = ev;
                memcpy(best_kept, kept, sizeof(best_kept));
                have_min_k = meets_min;
            }
        }
    }

    /* Populate packed parent-indexed topology metadata */
    out_plan->chosen_m = best_ev.active_m;
    out_plan->chosen_depth = best_ev.max_d;
    out_plan->chosen_k = best_ev.total_k;
    out_plan->est_e_union = best_ev.e_union;
    out_plan->expected_al = best_ev.eal;
    out_plan->est_step_ms = best_ev.step_ms;
    out_plan->est_tok_per_ms = best_ev.tok_per_ms;

    uint32_t orig_total = 0u;
    uint32_t orig_active = 0u;
    for (uint32_t m = 0u; m < n_branches; ++m) {
        uint32_t bl = (branch_lens[m] <= Q4_SPEC_WAVE_MAX_DRAFT) ? branch_lens[m] : Q4_SPEC_WAVE_MAX_DRAFT;
        orig_total += bl;
        if (bl > 0u) orig_active++;
        out_plan->kept_lens[m] = best_kept[m];
    }
    const uint32_t kept_draft = (best_ev.total_k > 0u) ? (best_ev.total_k - 1u) : 0u;
    out_plan->pruned_nodes = (orig_total > kept_draft) ? (orig_total - kept_draft) : 0u;
    out_plan->pruned_branches = (orig_active > best_ev.active_m) ? (orig_active - best_ev.active_m) : 0u;

    out_plan->parent[0] = Q4_WAVE_TREE_NO_PARENT;
    out_plan->branch_id[0] = Q4_WAVE_TREE_NO_PARENT;
    uint32_t idx = 1u;
    for (uint32_t m = 0u; m < n_branches; ++m) {
        for (uint32_t r = 0u; r < best_kept[m]; ++r) {
            out_plan->parent[idx] = (r == 0u) ? 0u : (uint8_t)(idx - 1u);
            out_plan->branch_id[idx] = (uint8_t)m;
            idx++;
        }
    }
    return Q4_WAVE_OK;
}

int q4_wave_prune_tree_l0_lut(const q4_wave_dspark_cfg_t *cfg,
                              const q4_wave_l0_lut_t *l0_lut,
                              const uint64_t l0_hot_expert_bitmap[4],
                              int32_t anchor_token_id,
                              uint32_t n_branches,
                              const uint32_t *branch_lens,
                              const int32_t *branch_tokens,
                              const float *branch_confs,
                              uint32_t recent_cold_misses,
                              q4_wave_tree_plan_t *out_plan) {
    if (!cfg || !branch_lens || !branch_tokens || !branch_confs || !out_plan ||
        n_branches == 0u || n_branches > Q4_WAVE_TREE_MAX_BRANCHES) {
        return Q4_WAVE_ERR_INVALID_ARG;
    }
    memset(out_plan, 0, sizeof(*out_plan));

    uint32_t min_k = cfg->min_k;
    uint32_t max_k = cfg->max_k;
    if (min_k < Q4_SPEC_WAVE_MIN_K) min_k = Q4_SPEC_WAVE_MIN_K;
    if (min_k > Q4_SPEC_WAVE_MAX_K) min_k = Q4_SPEC_WAVE_MAX_K;
    if (max_k < min_k) max_k = min_k;
    if (max_k > Q4_SPEC_WAVE_MAX_K) max_k = Q4_SPEC_WAVE_MAX_K;

    float surv[Q4_WAVE_TREE_MAX_BRANCHES * Q4_SPEC_WAVE_MAX_DRAFT];
    wave_build_normalized_tree_surv(n_branches, branch_lens, branch_confs, surv);

    uint32_t kept[Q4_WAVE_TREE_MAX_BRANCHES] = { 0u, 0u, 0u, 0u };
    uint32_t orig_total_draft = 0u;
    uint32_t orig_active_branches = 0u;
    for (uint32_t m = 0u; m < n_branches; ++m) {
        uint32_t bl = branch_lens[m];
        if (bl > Q4_SPEC_WAVE_MAX_DRAFT) bl = Q4_SPEC_WAVE_MAX_DRAFT;
        kept[m] = bl;
        orig_total_draft += bl;
        if (bl > 0u) orig_active_branches++;
    }

    /* Enforce hard K <= max_k ceiling first by trimming lowest-survival leaf */
    for (;;) {
        uint32_t sum_d = 0u;
        for (uint32_t m = 0u; m < n_branches; ++m) sum_d += kept[m];
        if (1u + sum_d <= max_k) break;
        int best_trim_m = -1;
        float lowest_surv = 2.0f;
        for (uint32_t m = 0u; m < n_branches; ++m) {
            if (kept[m] == 0u) continue;
            const float s_tail = surv[(size_t)m * Q4_SPEC_WAVE_MAX_DRAFT + (kept[m] - 1u)];
            if (best_trim_m < 0 || s_tail < lowest_surv) {
                lowest_surv = s_tail;
                best_trim_m = (int)m;
            }
        }
        if (best_trim_m < 0) break;
        kept[(uint32_t)best_trim_m]--;
    }

    wave_tree_eval_t cur_ev;
    wave_eval_tree_candidate(cfg, l0_lut, l0_hot_expert_bitmap, anchor_token_id,
                             n_branches, kept, branch_tokens, surv, recent_cold_misses, &cur_ev);

    /* Greedy exact lossless pruning: iteratively test dropping any branch tail OR
     * an entire cold-UFS-heavy branch whenever doing so strictly raises E[AL] / T_step! */
    const bool allow_prune = ((cfg->flags & Q4_DSPARK_FLAG_BIGMOMO_PRUNE) != 0u);
    if (allow_prune) {
        for (uint32_t iter = 0u; iter < Q4_SPEC_WAVE_MAX_DRAFT; ++iter) {
            if (cur_ev.total_k <= min_k) break;
            bool improved = false;
            uint32_t next_kept[Q4_WAVE_TREE_MAX_BRANCHES];
            memcpy(next_kept, kept, sizeof(next_kept));
            wave_tree_eval_t next_ev = cur_ev;

            /* Candidate A: drop an entire branch m (captures cold-miss branch spikes!) */
            for (uint32_t m = 0u; m < n_branches; ++m) {
                if (kept[m] == 0u) continue;
                if (cur_ev.total_k - kept[m] < min_k) continue;
                uint32_t cand[Q4_WAVE_TREE_MAX_BRANCHES];
                memcpy(cand, kept, sizeof(cand));
                cand[m] = 0u;
                wave_tree_eval_t ev;
                wave_eval_tree_candidate(cfg, l0_lut, l0_hot_expert_bitmap, anchor_token_id,
                                         n_branches, cand, branch_tokens, surv, recent_cold_misses, &ev);
                if (ev.tok_per_ms > next_ev.tok_per_ms + 1.0e-6f) {
                    next_ev = ev;
                    memcpy(next_kept, cand, sizeof(next_kept));
                    improved = true;
                }
            }

            /* Candidate B: trim 1 tail node from any active branch m */
            for (uint32_t m = 0u; m < n_branches; ++m) {
                if (kept[m] == 0u) continue;
                if (cur_ev.total_k - 1u < min_k) continue;
                uint32_t cand[Q4_WAVE_TREE_MAX_BRANCHES];
                memcpy(cand, kept, sizeof(cand));
                cand[m]--;
                wave_tree_eval_t ev;
                wave_eval_tree_candidate(cfg, l0_lut, l0_hot_expert_bitmap, anchor_token_id,
                                         n_branches, cand, branch_tokens, surv, recent_cold_misses, &ev);
                if (ev.tok_per_ms > next_ev.tok_per_ms + 1.0e-6f) {
                    next_ev = ev;
                    memcpy(next_kept, cand, sizeof(next_kept));
                    improved = true;
                }
            }

            if (!improved) break;
            memcpy(kept, next_kept, sizeof(kept));
            cur_ev = next_ev;
        }
    }

    /* Pack surviving nodes into compact parent-indexed K <= 16 tree */
    out_plan->chosen_m = cur_ev.active_m;
    out_plan->chosen_depth = cur_ev.max_d;
    out_plan->chosen_k = cur_ev.total_k;
    out_plan->lut_hits = cur_ev.lut_hits;
    out_plan->lut_misses = cur_ev.lut_misses;
    out_plan->est_l0_cold_experts = cur_ev.l0_cold_experts;
    out_plan->est_e_union = cur_ev.e_union;
    out_plan->expected_al = cur_ev.eal;
    out_plan->est_step_ms = cur_ev.step_ms;
    out_plan->est_tok_per_ms = cur_ev.tok_per_ms;

    const uint32_t kept_draft = (cur_ev.total_k > 0u) ? (cur_ev.total_k - 1u) : 0u;
    out_plan->pruned_nodes = (orig_total_draft > kept_draft) ? (orig_total_draft - kept_draft) : 0u;
    out_plan->pruned_branches = (orig_active_branches > cur_ev.active_m)
                                    ? (orig_active_branches - cur_ev.active_m)
                                    : 0u;
    for (uint32_t m = 0u; m < Q4_WAVE_TREE_MAX_BRANCHES; ++m) {
        out_plan->kept_lens[m] = (m < n_branches) ? kept[m] : 0u;
    }

    out_plan->tokens[0] = anchor_token_id;
    out_plan->parent[0] = Q4_WAVE_TREE_NO_PARENT;
    out_plan->branch_id[0] = Q4_WAVE_TREE_NO_PARENT;
    uint32_t idx = 1u;
    for (uint32_t m = 0u; m < n_branches; ++m) {
        for (uint32_t r = 0u; r < kept[m]; ++r) {
            out_plan->tokens[idx] = branch_tokens[(size_t)m * Q4_SPEC_WAVE_MAX_DRAFT + r];
            out_plan->parent[idx] = (r == 0u) ? 0u : (uint8_t)(idx - 1u);
            out_plan->branch_id[idx] = (uint8_t)m;
            idx++;
        }
    }
    return Q4_WAVE_OK;
}

int q4_wave_verify_tree_exact(uint32_t sample_mode,
                              const uint8_t *parent,
                              const int32_t *tree_tokens,
                              const uint8_t *branch_id,
                              uint32_t k,
                              const float *target_probs,
                              const float *draft_q_probs,
                              uint32_t vocab,
                              uint64_t step_seed,
                              q4_xoshiro128ss_t *rng,
                              float *work_p_res,
                              q4_wave_tree_verify_out_t *out_res) {
    if (!parent || !tree_tokens || !target_probs || !out_res ||
        k == 0u || k > Q4_SPEC_WAVE_MAX_K || vocab == 0u ||
        sample_mode > (uint32_t)Q4_WAVE_SAMPLE_COUPLED_GUMBEL) {
        return Q4_WAVE_ERR_INVALID_ARG;
    }
    if (parent[0] != Q4_WAVE_TREE_NO_PARENT) {
        return Q4_WAVE_ERR_INVALID_ARG;
    }
    for (uint32_t i = 1u; i < k; ++i) {
        if (parent[i] >= i) return Q4_WAVE_ERR_INVALID_ARG;
    }

    float stack_p_res[256];
    float *p_res = work_p_res;
    if (sample_mode == (uint32_t)Q4_WAVE_SAMPLE_REJECTION) {
        if (!rng) {
            return Q4_WAVE_ERR_INVALID_ARG;
        }
        if (!p_res) {
            if (vocab <= 256u) {
                p_res = stack_p_res;
            } else {
                return Q4_WAVE_ERR_INVALID_ARG;
            }
        }
    }

    memset(out_res, 0, sizeof(*out_res));
    out_res->winning_branch = Q4_WAVE_TREE_NO_PARENT;

    uint32_t cur = 0u;
    uint32_t depth = 0u;
    out_res->accept_path[0] = 0u;
    out_res->accept_len = 1u;

    for (;;) {
        /* Collect all direct children of cur in deterministic ascending node order */
        uint8_t children[Q4_SPEC_WAVE_MAX_K];
        uint32_t n_children = 0u;
        for (uint32_t i = cur + 1u; i < k; ++i) {
            if (parent[i] == (uint8_t)cur) {
                children[n_children++] = (uint8_t)i;
            }
        }

        const float *p_cur = target_probs + (size_t)cur * (size_t)vocab;
        uint64_t z_seed = step_seed ^ ((uint64_t)depth * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)cur * 0xBF58476D1CE4E5B9ULL);
        const uint64_t slot_seed = q4_wave_splitmix64(&z_seed);

        if (n_children == 0u) {
            /* Leaf reached: emit exact bonus token from p_cur */
            int32_t bonus_tok = 0;
            if (sample_mode == (uint32_t)Q4_WAVE_SAMPLE_GREEDY) {
                bonus_tok = q4_wave_argmax_f32(p_cur, vocab);
            } else if (sample_mode == (uint32_t)Q4_WAVE_SAMPLE_COUPLED_GUMBEL) {
                bonus_tok = q4_wave_coupled_gumbel_draw(p_cur, vocab, slot_seed);
            } else {
                bonus_tok = q4_wave_sample_probs(p_cur, vocab, rng);
            }
            if (out_res->emitted_len < Q4_SPEC_WAVE_MAX_K) {
                out_res->emitted_tokens[out_res->emitted_len++] = bonus_tok;
            }
            break;
        }

        if (sample_mode == (uint32_t)Q4_WAVE_SAMPLE_GREEDY ||
            sample_mode == (uint32_t)Q4_WAVE_SAMPLE_COUPLED_GUMBEL) {
            /* Exact single draw Y ~ p_cur (0.000% TVD); accept matching child if present! */
            const int32_t y = (sample_mode == (uint32_t)Q4_WAVE_SAMPLE_GREEDY)
                                  ? q4_wave_argmax_f32(p_cur, vocab)
                                  : q4_wave_coupled_gumbel_draw(p_cur, vocab, slot_seed);
            int matched_child = -1;
            for (uint32_t ci = 0u; ci < n_children; ++ci) {
                const uint32_t c_idx = (uint32_t)children[ci];
                if (tree_tokens[c_idx] == y) {
                    matched_child = (int)c_idx;
                    break;
                }
            }
            if (out_res->emitted_len < Q4_SPEC_WAVE_MAX_K) {
                out_res->emitted_tokens[out_res->emitted_len++] = y;
            }
            if (matched_child >= 0) {
                cur = (uint32_t)matched_child;
                out_res->accept_path[out_res->accept_len++] = (uint8_t)cur;
                out_res->n_accepted_drafts++;
                if (branch_id && branch_id[cur] != Q4_WAVE_TREE_NO_PARENT) {
                    out_res->winning_branch = (uint32_t)branch_id[cur];
                }
                depth++;
                continue;
            }
            break;
        }

        /* Q4_WAVE_SAMPLE_REJECTION: Exact multi-branch sequential residual tree rejection
         * sampling (0.000% marginal TVD for arbitrary sibling count b >= 1!). */
        memcpy(p_res, p_cur, (size_t)vocab * sizeof(float));
        bool accepted_any = false;
        uint32_t accepted_child = 0u;

        for (uint32_t ci = 0u; ci < n_children; ++ci) {
            const uint32_t c_idx = (uint32_t)children[ci];
            const int32_t d_tok = tree_tokens[c_idx];
            /* Skip out-of-vocab child tokens BEFORE mutating p_res (preserves 0.000% TVD!) */
            if (d_tok < 0 || (uint32_t)d_tok >= vocab) {
                continue;
            }
            const float *q_c = draft_q_probs
                                   ? (draft_q_probs + (size_t)c_idx * (size_t)vocab)
                                   : NULL;
            {
                const float p_d = (p_res[(uint32_t)d_tok] > 0.0f && isfinite(p_res[(uint32_t)d_tok]))
                                      ? p_res[(uint32_t)d_tok]
                                      : 0.0f;
                const float q_d = q_c
                                      ? ((q_c[(uint32_t)d_tok] > 0.0f && isfinite(q_c[(uint32_t)d_tok]))
                                             ? q_c[(uint32_t)d_tok]
                                             : 0.0f)
                                      : 1.0f;
                if (p_d > 0.0f) {
                    bool acc_c = false;
                    if (q_d <= 0.0f || p_d >= q_d) {
                        acc_c = true;
                    } else {
                        const double u = q4_xoshiro128ss_next_open01_f64(rng);
                        if (u * (double)q_d < (double)p_d) {
                            acc_c = true;
                        }
                    }
                    if (acc_c) {
                        accepted_any = true;
                        accepted_child = c_idx;
                        break;
                    }
                }
            }

            /* Child c_idx rejected -> update p_res <- norm(max(0, p_res - q_c)) */
            double res_sum = 0.0;
            for (uint32_t v = 0u; v < vocab; ++v) {
                const float pv = (p_res[v] > 0.0f && isfinite(p_res[v])) ? p_res[v] : 0.0f;
                const float qv = q_c
                                     ? ((q_c[v] > 0.0f && isfinite(q_c[v])) ? q_c[v] : 0.0f)
                                     : (((int32_t)v == d_tok) ? 1.0f : 0.0f);
                const double diff = (double)pv - (double)qv;
                if (diff > 0.0) {
                    p_res[v] = (float)diff;
                    res_sum += diff;
                } else {
                    p_res[v] = 0.0f;
                }
            }
            if (res_sum > 1.0e-12) {
                const double inv_s = 1.0 / res_sum;
                for (uint32_t v = 0u; v < vocab; ++v) {
                    if (p_res[v] > 0.0f) {
                        p_res[v] = (float)((double)p_res[v] * inv_s);
                    }
                }
            } else {
                /* Residual collapsed (numerical edge): restore p_cur & stop child loop */
                memcpy(p_res, p_cur, (size_t)vocab * sizeof(float));
                break;
            }
        }

        if (accepted_any) {
            if (out_res->emitted_len < Q4_SPEC_WAVE_MAX_K) {
                out_res->emitted_tokens[out_res->emitted_len++] = tree_tokens[accepted_child];
            }
            cur = accepted_child;
            out_res->accept_path[out_res->accept_len++] = (uint8_t)cur;
            out_res->n_accepted_drafts++;
            if (branch_id && branch_id[cur] != Q4_WAVE_TREE_NO_PARENT) {
                out_res->winning_branch = (uint32_t)branch_id[cur];
            }
            depth++;
            continue;
        }

        /* All children rejected -> sample exact correction token from final p_res! */
        const int32_t resamp = q4_wave_sample_probs(p_res, vocab, rng);
        if (out_res->emitted_len < Q4_SPEC_WAVE_MAX_K) {
            out_res->emitted_tokens[out_res->emitted_len++] = resamp;
        }
        break;
    }

    return Q4_WAVE_OK;
}
