/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * spec_decode.c - Prefill + lossless speculative decoding orchestrator
 *
 * Supports:
 *   - Q4_SPEC_OFF     : K=1 autoregressive decode
 *   - Q4_SPEC_MTP     : Dec 7 2026 blk.40 MTP (draft_n = 1..3), exact lossless
 *                       rejection sampling / greedy match + DeltaNet rollback
 *   - Q4_SPEC_DFLASH2 : K=8 anchor + 7 parallel proposals conditioned on target
 *                       hidden block-input taps [20,24,28,32,36], exact block verify +
 *                       DeltaNet & DFlash2 sliding-window KV rollback
 *   - Q4_SPEC_AUTO    : Cache-hit-rate & acceptance-rate aware mode / K policy
 *                       (shrinks K when expert cache is cold to minimize UFS
 *                        cold-miss fanout U(K), expands to DFlash2/MTP-3 when hot!)
 */
#define _GNU_SOURCE
#include "q4_runtime.h"
#include "think_loop_breaker.h"
#include "sam_spec.h"
#include "thermal_guard.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

void q4_gen_params_default(q4_gen_params_t *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    q4_sample_params_default(&p->sample);
    /* Priority default Dec 7 native MTP (draft_n=2, low MoE cold-expert fan-out; #20/#37) */
    p->spec_mode       = Q4_SPEC_MTP;
    p->draft_n         = 0; /* 0 -> mode default (2 for MTP, 7 for DFlash2) */
    p->max_tokens      = 1024;
    p->think_effort    = Q4_THINK_LOW; /* B8 (#114/#134): default low avoids think-off amnesia */
    p->thinking_budget = 0;            /* 0 = unlimited */
    p->prefill_chunk   = 0;            /* 0 = engine default (32) */
    p->mtp_window           = 4096u;   /* #150/#154: cap MTP prompt catch-up to trailing 4K tokens (0=unlimited) */
    p->ignore_eos           = false;
    p->draft_temp_scale     = 1.0f;    /* #351: 1.0 = bit-exact unchanged; <1 sharper draft q(x)^gamma */
    p->draft_temp_scale_set = false;
    p->draft_reach_min      = 0.0f;    /* #364: 0.0 = bit-exact unchanged; >0 truncates low-reach DFlash2 tails */
    p->spec_schedule        = Q4_SPEC_SCHED_OFF; /* #407: default off until live A/B promotes dspark */
    p->draft_adaptive       = false;   /* Wave-14C-1 (v0.9.0): opt-in EMA-adaptive K in {4, 6, 8} DFlash2 */
    p->draft_tree           = false;   /* Wave-14C-2: opt-in 1-2 fork K=8 spine tree (auto-gated on DSP cap) */
    p->draft_tree_mode      = Q4_DRAFT_TREE_AUTO; /* EG-B3: Astra-Tree K=8 when DSP cap set, else Spine K=8 */
    p->no_astra_tree        = false;
    p->drafter_policy       = (uint8_t)Q4_DRAFTER_DEFAULT; /* #1689 D6b: --drafter auto|dflash2|mtp */
    p->coupled_sampling     = true;                        /* #1689 D6b: exact 0-bias coupled T>0 sampling */
    p->think_eos_ban             = true;                         /* #1693 (Strata#10013): ban EOS inside <think> */
    p->think_soft_landing_window = Q4_THINK_SOFT_LANDING_WINDOW; /* #1693 (Strata#7148): 32-tok smooth </think> landing */
    p->dmtp_conf_min             = Q4_DMTP_DEFAULT_CONF_MIN;     /* #1701 D4b (DMTP): MTP T1 confidence threshold (0.65) */
}

bool q4_dmtp_should_dual_anchor(float mtp_p1,
                                float conf_min,
                                bool has_dflash2,
                                uint32_t draft_n) {
    if (!has_dflash2 || draft_n < 2u) return false;
    if (!isfinite(mtp_p1) || mtp_p1 < 0.0f) return false;
    const float thr = (isfinite(conf_min) && conf_min > 0.0f && conf_min <= 1.0f)
                    ? conf_min : Q4_DMTP_DEFAULT_CONF_MIN;
    return mtp_p1 >= thr;
}

const char *q4_drafter_policy_to_str(q4_drafter_policy_t p) {
    switch (p) {
        case Q4_DRAFTER_AUTO:    return "auto";
        case Q4_DRAFTER_DFLASH2: return "dflash2";
        case Q4_DRAFTER_MTP:     return "mtp";
        default:                 return "default";
    }
}

bool q4_drafter_policy_from_str(const char *s, q4_drafter_policy_t *out) {
    if (!s || !out) return false;
    if (strcmp(s, "auto") == 0)                       { *out = Q4_DRAFTER_AUTO;    return true; }
    if (strcmp(s, "dflash2") == 0 || strcmp(s, "df2") == 0) { *out = Q4_DRAFTER_DFLASH2; return true; }
    if (strcmp(s, "mtp") == 0)                        { *out = Q4_DRAFTER_MTP;     return true; }
    if (strcmp(s, "default") == 0)                    { *out = Q4_DRAFTER_DEFAULT; return true; }
    return false;
}

q4_spec_mode_t q4_spec_resolve_drafter_auto(q4_drafter_policy_t policy,
                                            const q4_hw_info_t *hw,
                                            float temperature,
                                            q4_spec_mode_t requested_spec_mode) {
    if (policy == Q4_DRAFTER_DEFAULT || !hw) return requested_spec_mode;
    if (policy == Q4_DRAFTER_DFLASH2) {
        return hw->has_dflash2 ? Q4_SPEC_DFLASH2 : requested_spec_mode;
    }
    if (policy == Q4_DRAFTER_MTP) {
        return hw->has_mtp ? Q4_SPEC_MTP : requested_spec_mode;
    }
    /* Q4_DRAFTER_AUTO: keep explicit non-model modes intact; otherwise DFlash2 for T==0, MTP for T>0 */
    if (requested_spec_mode == Q4_SPEC_OFF ||
        requested_spec_mode == Q4_SPEC_SAM ||
        requested_spec_mode == Q4_SPEC_NGRAM) {
        return requested_spec_mode;
    }
    if (hw->has_dflash2 && hw->has_mtp) {
        return (temperature <= 0.0f) ? Q4_SPEC_DFLASH2 : Q4_SPEC_MTP;
    }
    if (hw->has_dflash2) return Q4_SPEC_DFLASH2;
    if (hw->has_mtp)     return Q4_SPEC_MTP;
    return requested_spec_mode;
}

const char *q4_spec_schedule_to_str(q4_spec_schedule_t s) {
    return (s == Q4_SPEC_SCHED_DSPARK) ? "dspark" : "off";
}

bool q4_spec_schedule_from_str(const char *s, q4_spec_schedule_t *out) {
    if (!s || !out) return false;
    if (strcmp(s, "off") == 0 || strcmp(s, "none") == 0) {
        *out = Q4_SPEC_SCHED_OFF;
        return true;
    }
    if (strcmp(s, "dspark") == 0) {
        *out = Q4_SPEC_SCHED_DSPARK;
        return true;
    }
    return false;
}

void q4_spec_make_draft_sample(const q4_sample_params_t *target,
                               float draft_temp_scale,
                               bool scale_set,
                               q4_sample_params_t *out) {
    if (!out) return;
    if (target) *out = *target;
    else q4_sample_params_default(out);
    if (out->temperature <= 0.0f) return;
    if (!isfinite(draft_temp_scale) || draft_temp_scale < 0.0f) return;
    if (!scale_set && draft_temp_scale == 0.0f) return; /* zero-initialized struct -> default 1.0 */
    if (draft_temp_scale == 1.0f) return;               /* bit-exact unchanged at 1.0 */
    out->temperature = (draft_temp_scale <= 0.0f) ? 0.0f : (out->temperature * draft_temp_scale);
}

static bool spec_logit_norm(const float *logits, uint32_t vocab, float temp,
                            float *out_max_l, float *out_inv_t, double *out_sum) {
    if (!logits || vocab == 0u) return false;
    float inv_t = (isfinite(temp) && temp > 0.0f) ? (1.0f / temp) : 1.0f;
    float max_l = -FLT_MAX;
    for (uint32_t i = 0u; i < vocab; i++) {
        float v = logits[i];
        if (v > max_l) max_l = v;
    }
    if (!isfinite(max_l)) return false;
    double sum = 0.0;
    for (uint32_t i = 0u; i < vocab; i++) {
        float z = (logits[i] - max_l) * inv_t;
        if (!(z >= -24.0f)) continue; /* exp(-24) = 3.77e-11: skips >99.9% of V=248K & NaNs */
        sum += (z == 0.0f) ? 1.0 : (double)expf(z);
    }
    if (!(sum > 0.0) || !isfinite(sum)) return false;
    *out_max_l = max_l;
    *out_inv_t = inv_t;
    *out_sum   = sum;
    return true;
}

float q4_spec_logit_prob(const float *logits, uint32_t vocab, int32_t tok, float temp) {
    if (!logits || vocab == 0u) return 1.0f;
    if (tok < 0 || (uint32_t)tok >= vocab) return 0.0f;
    float max_l = 0.0f, inv_t = 1.0f;
    double sum = 0.0;
    if (!spec_logit_norm(logits, vocab, temp, &max_l, &inv_t, &sum)) return 1.0f;
    float z = (logits[tok] - max_l) * inv_t;
    double num = (z >= -88.0f) ? (double)expf(z) : 0.0;
    double p = num / sum;
    if (!isfinite(p) || p > 1.0) p = 1.0;
    if (p < 0.0) p = 0.0;
    return (float)p;
}

uint32_t q4_spec_reach_cutoff(const float *probs, uint32_t n_draft, float draft_reach_min) {
    if (n_draft == 0u) return 0u;
    if (!probs || !isfinite(draft_reach_min) || draft_reach_min <= 0.0f) return n_draft;
    double cum = 1.0;
    uint32_t keep = 0u;
    for (uint32_t d = 0u; d < n_draft; d++) {
        float p = probs[d];
        if (!isfinite(p) || p > 1.0f) p = 1.0f;
        if (p < 0.0f) p = 0.0f;
        cum *= (double)p;
        if (d > 0u && cum < (double)draft_reach_min) break;
        keep = d + 1u;
        if (cum < (double)draft_reach_min) break; /* d==0 kept; further tokens cannot raise cum */
    }
    return keep;
}

/* #407: Zero-training DSpark (arXiv:2607.05147 §3.2 + App. A) R=1 MoE-aware causal prefix truncation.
 * U(K) = 256 * (1 - (1 - 8*eta/256)^K), eta = 0.60 (Qwen4-35B-A3B correlated MoE expert union). */
double q4_dspark_moe_unique_experts(uint32_t k) {
    if (k == 0u) return 0.0;
    const double eta = 0.60;
    const double p = (8.0 * eta) / 256.0;
    return 256.0 * (1.0 - pow(1.0 - p, (double)k));
}

void q4_dspark_record_timing(q4_spec_cost_t *cost,
                             uint32_t verify_k,
                             double draft_ms,
                             double verify_ms) {
    if (!cost) return;
    if (draft_ms > 0.0 && isfinite(draft_ms)) {
        cost->ema_df_draft_ms = (cost->n_df == 0u)
            ? draft_ms : (0.70 * cost->ema_df_draft_ms + 0.30 * draft_ms);
        if (cost->n_df == 0u) cost->n_df = 1u;
    }
    if (verify_k >= 1u && verify_k <= 8u && verify_ms > 0.0 && isfinite(verify_ms)) {
        uint32_t n = cost->n_ver_by_k[verify_k];
        cost->ema_ver_ms_by_k[verify_k] = (n == 0u)
            ? verify_ms : (0.70 * cost->ema_ver_ms_by_k[verify_k] + 0.30 * verify_ms);
        cost->n_ver_by_k[verify_k] = n + 1u;
    }
}

void q4_dspark_build_cost_curve(const q4_spec_cost_t *cost,
                                double cache_hit_pct,
                                double *out_t_draft_ms,
                                double out_t_verify_ms[9]) {
    /* Bootstrap Qwen4-35B-A3B SM8850 MoE verify cost model (calibrated to live dma40 + UFS 4.1):
     *   T_model(K) = T_fixed + c_tok * K + (h * c_hit + (1 - h) * c_miss) * U(K)
     * Note: cache_hit_pct <= 0.0 indicates RAM-resident / no-miss regime -> h = 1.0. */
    double h = (cache_hit_pct > 0.0) ? (cache_hit_pct * 0.01) : 1.0;
    if (h < 0.0) h = 0.0;
    if (h > 1.0) h = 1.0;

    const double t_fixed = 38.5;
    const double c_tok   = 3.0;
    const double c_hit   = 1.15;
    const double c_miss  = 13.0;
    const double c_exp   = h * c_hit + (1.0 - h) * c_miss;

    double model_t[9];
    model_t[0] = 0.0;
    for (uint32_t k = 1u; k <= 8u; k++) {
        model_t[k] = t_fixed + c_tok * (double)k + c_exp * q4_dspark_moe_unique_experts(k);
    }

    /* Scale bootstrap model proportionally to observed hardware wall-time if any K has live EMA */
    double scale = 1.0;
    if (cost) {
        double ratio_wsum = 0.0, wsum = 0.0;
        for (uint32_t k = 1u; k <= 8u; k++) {
            if (cost->n_ver_by_k[k] > 0u && cost->ema_ver_ms_by_k[k] > 0.0 && model_t[k] > 0.0) {
                double w = (double)(cost->n_ver_by_k[k] < 8u ? cost->n_ver_by_k[k] : 8u);
                ratio_wsum += w * (cost->ema_ver_ms_by_k[k] / model_t[k]);
                wsum += w;
            }
        }
        if (wsum > 0.0) {
            scale = ratio_wsum / wsum;
            if (!isfinite(scale) || scale <= 1e-6) scale = 1.0;
        }
    }

    double t_draft = 15.0 * scale;
    if (cost && cost->n_df > 0u && cost->ema_df_draft_ms > 0.0 && isfinite(cost->ema_df_draft_ms)) {
        t_draft = cost->ema_df_draft_ms;
    }
    if (out_t_draft_ms) *out_t_draft_ms = t_draft;

    if (out_t_verify_ms) {
        out_t_verify_ms[0] = 0.0;
        for (uint32_t k = 1u; k <= 8u; k++) {
            double sm = model_t[k] * scale;
            double v  = sm;
            if (cost && cost->n_ver_by_k[k] > 0u && cost->ema_ver_ms_by_k[k] > 0.0 &&
                isfinite(cost->ema_ver_ms_by_k[k])) {
                double w = (double)cost->n_ver_by_k[k] / ((double)cost->n_ver_by_k[k] + 2.0);
                v = w * cost->ema_ver_ms_by_k[k] + (1.0 - w) * sm;
            }
            /* Enforce strict physical monotonicity T(K) > T(K-1) against noisy jitter */
            if (k > 1u) {
                double min_dt = 0.25 * (model_t[k] - model_t[k - 1u]) * scale;
                if (min_dt < 1e-6) min_dt = 1e-6;
                if (v < out_t_verify_ms[k - 1u] + min_dt) {
                    v = out_t_verify_ms[k - 1u] + min_dt;
                }
            }
            out_t_verify_ms[k] = v;
        }
    }
}

/* Single causal slot admission step (l = slot_idx + 1, verify K = 1 + l = slot_idx + 2).
 * Exact algebraic equivalence to Theta(l) > Theta(l - 1):
 *   admit iff a_hat_l > Theta(l - 1) * (T_verify(1 + l) - T_verify(l)).
 * Caller MUST break immediately on false (DSpark App. A non-anticipating losslessness!). */
static bool dspark_step_admit(double c_hat, uint32_t slot_idx,
                              double t_draft_ms, const double t_verify_ms[9],
                              double *io_a_hat, double *io_tau, double *io_theta) {
    if (slot_idx >= 7u) return false;
    if (!isfinite(c_hat) || c_hat > 1.0) c_hat = 1.0;
    if (c_hat < 0.0) c_hat = 0.0;
    const double a_next = (*io_a_hat) * c_hat;
    double dt_ver = t_verify_ms[slot_idx + 2u] - t_verify_ms[slot_idx + 1u];
    if (dt_ver < 0.0) dt_ver = 0.0;
    if (!(a_next > (*io_theta) * dt_ver)) return false;
    *io_a_hat = a_next;
    *io_tau  += a_next;
    const double denom = t_draft_ms + t_verify_ms[slot_idx + 2u];
    *io_theta = (denom > 0.0) ? ((*io_tau) / denom) : 0.0;
    return true;
}

uint32_t q4_dspark_causal_prefix_cutoff(const float *conf_probs,
                                        uint32_t n_draft,
                                        double t_draft_ms,
                                        const double t_verify_ms[9],
                                        bool *out_trimmed) {
    if (out_trimmed) *out_trimmed = false;
    if (!conf_probs || !t_verify_ms || n_draft == 0u) return 0u;
    if (n_draft > 7u) n_draft = 7u;
    if (!(t_draft_ms >= 0.0) || !isfinite(t_draft_ms)) t_draft_ms = 0.0;
    const double d0 = t_draft_ms + t_verify_ms[1];
    if (!(d0 > 0.0) || !isfinite(d0)) return n_draft;

    double a_hat = 1.0;
    double tau   = 1.0;
    double theta = tau / d0;
    uint32_t keep = 0u;
    for (uint32_t d = 0u; d < n_draft; d++) {
        if (!dspark_step_admit((double)conf_probs[d], d, t_draft_ms, t_verify_ms,
                               &a_hat, &tau, &theta)) {
            if (out_trimmed) *out_trimmed = true;
            break; /* Strict causal break: ZERO lookahead past slot d! */
        }
        keep = d + 1u;
    }
    return keep;
}

uint32_t q4_mtp_catchup_start(uint32_t n_prompt, uint32_t mtp_window) {
    if (mtp_window == 0u || n_prompt <= mtp_window) return 0u;
    /* Round down to R=4 QSA indexer block boundary so ix_tail starts clean */
    return (n_prompt - mtp_window) & ~3u;
}

uint32_t q4_ngram_draft(const int32_t *hist, size_t hist_len,
                        uint32_t max_draft, uint32_t min_n, uint32_t max_n,
                        int32_t *out_drafts) {
    if (!hist || !out_drafts || max_draft == 0u || min_n == 0u || hist_len <= (size_t)min_n) {
        return 0u;
    }
    if (max_n < min_n) max_n = min_n;
    if ((size_t)max_n >= hist_len) max_n = (uint32_t)(hist_len - 1u);
    const size_t Q4_NGRAM_WINDOW = 16384u;
    const size_t win_start = (hist_len > Q4_NGRAM_WINDOW) ? (hist_len - Q4_NGRAM_WINDOW) : 0u;

    for (uint32_t n = max_n; n >= min_n; n--) {
        if (hist_len - (size_t)n <= win_start) continue;
        const int32_t *needle = hist + hist_len - (size_t)n;
        const int32_t last_tok = needle[n - 1u];
        for (size_t i = hist_len - (size_t)n; i-- > win_start; ) {
            if (hist[i + (size_t)n - 1u] != last_tok) continue;
            if (n > 1u && memcmp(hist + i, needle, (size_t)(n - 1u) * sizeof(int32_t)) != 0) {
                continue;
            }
            size_t avail = hist_len - (i + (size_t)n);
            uint32_t take = (avail < (size_t)max_draft) ? (uint32_t)avail : max_draft;
            memcpy(out_drafts, hist + i + (size_t)n, (size_t)take * sizeof(int32_t));
            return take;
        }
    }
    return 0u;
}

/* ============================================================================
 * #877 Clean-Room Dual-SAM v2.1: Intrusive Reverse-Chain Suffix Matcher
 *   - Replaces bounded 65K Blumer SAM / 16K rebuild stall with a growable
 *     intrusive reverse-chain prev_same[i] (O(1) incremental append, zero
 *     rebuild stalls, scales cleanly to 1M+ contexts; 528 KiB initial RAM).
 *   - Bounded <= 512-hit reverse scan over 2-gram hash chains (< 20 us).
 *   - Dual-source origin tracking: prompt-confirmed matches (p + 1 < prompt_end)
 *     are prioritized over intra-gen matches on equal suffix length.
 *   - last_divergence truncation: when >= 2 tied longest-suffix matches share a
 *     non-empty continuation prefix and disagree at earliest offset d >= 1,
 *     truncates proposed draft length to d to avoid wasting verify slots past
 *     renamed variables/identifiers.
 * ============================================================================ */
#define Q4_SAM_HT_CAP        131072u /* power of 2 -> 512 KiB L2-resident head table */
#define Q4_SAM_HT_MASK       (Q4_SAM_HT_CAP - 1u)
#define Q4_SAM_INIT_CAP      4096u
#define Q4_SAM_NONE_POS      0xFFFFFFFFu
#define Q4_SAM_MAX_SCAN_HITS 512u
#define Q4_SAM_MAX_MATCH_LEN 256u
#define Q4_SAM_MAX_TIED      16u

struct q4_sam {
    uint32_t *head_2g;        /* [Q4_SAM_HT_CAP] newest pos for 2-gram hash bucket */
    uint32_t *prev_same;      /* [cap] intrusive reverse chain to prior pos in bucket */
    size_t    cap;            /* allocated entries in prev_same */
    size_t    n_tok;          /* number of indexed tokens [0 .. n_tok - 1] */
    size_t    prompt_end;     /* dual-source boundary: p + 1 < prompt_end => prompt-origin */
    uint32_t  best_len;       /* longest prior suffix match length at latest push */
    uint32_t  best_endpos;    /* chosen match end position in hist */
    uint32_t  best_agree_len; /* last_divergence cap (<= Q4_SAM_MAX_DRAFT_K) */
    bool      best_is_prompt; /* true iff chosen match originates strictly inside prompt */
    bool      best_diverged;  /* true iff tied longest matches diverged at d >= 1 */
};

static inline uint32_t sam_hash2(int32_t prev_tok, int32_t cur_tok) {
    uint64_t x = ((uint64_t)(uint32_t)prev_tok << 32) ^ (uint64_t)(uint32_t)cur_tok;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return (uint32_t)(x ^ (x >> 31)) & Q4_SAM_HT_MASK;
}

static bool sam_ensure_cap(q4_sam_t *s, size_t need) {
    if (need <= s->cap) return true;
    size_t nc = (s->cap > 0u) ? s->cap : Q4_SAM_INIT_CAP;
    while (nc < need) {
        if (nc > (SIZE_MAX / 2u) / sizeof(uint32_t)) return false;
        nc *= 2u;
    }
    uint32_t *np = (uint32_t *)realloc(s->prev_same, nc * sizeof(uint32_t));
    if (!np) return false;
    s->prev_same = np;
    s->cap       = nc;
    return true;
}

void q4_sam_reset(q4_sam_t *s) {
    if (!s) return;
    memset(s->head_2g, 0xFF, Q4_SAM_HT_CAP * sizeof(uint32_t));
    s->n_tok          = 0u;
    s->prompt_end     = 0u;
    s->best_len       = 0u;
    s->best_endpos    = 0u;
    s->best_agree_len = Q4_SAM_MAX_DRAFT_K;
    s->best_is_prompt = false;
    s->best_diverged  = false;
}

q4_sam_t *q4_sam_create(void) {
    q4_sam_t *s = (q4_sam_t *)calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->head_2g   = (uint32_t *)malloc(Q4_SAM_HT_CAP * sizeof(uint32_t));
    s->prev_same = (uint32_t *)malloc(Q4_SAM_INIT_CAP * sizeof(uint32_t));
    if (!s->head_2g || !s->prev_same) {
        q4_sam_destroy(s);
        return NULL;
    }
    s->cap = Q4_SAM_INIT_CAP;
    q4_sam_reset(s);
    return s;
}

void q4_sam_destroy(q4_sam_t *s) {
    if (!s) return;
    free(s->head_2g);
    free(s->prev_same);
    free(s);
}

void q4_sam_mark_prompt_end(q4_sam_t *s, size_t prompt_len) {
    if (!s) return;
    s->prompt_end = prompt_len;
    if (s->best_len > 0u && (size_t)s->best_endpos + 1u < prompt_len) {
        s->best_is_prompt = true;
    }
}

static inline void sam_append_only(q4_sam_t *s, const int32_t *hist, size_t pos) {
    if (pos == 0u) {
        s->prev_same[0] = Q4_SAM_NONE_POS;
    } else {
        uint32_t h = sam_hash2(hist[pos - 1u], hist[pos]);
        s->prev_same[pos] = s->head_2g[h];
        s->head_2g[h]     = (uint32_t)pos;
    }
    s->n_tok = pos + 1u;
}

static void sam_check_divergence_list(const int32_t *hist, size_t hist_len,
                                      uint32_t best_pos,
                                      const uint32_t *tied_pos, uint32_t n_tied,
                                      uint32_t *io_agree_cap, bool *io_diverged) {
    for (uint32_t ti = 0u; ti < n_tied; ti++) {
        uint32_t tp = tied_pos[ti];
        if (tp == best_pos) continue;
        uint32_t d = 0u;
        uint32_t cap = *io_agree_cap;
        while (d < cap &&
               (size_t)best_pos + 1u + d < hist_len &&
               (size_t)tp + 1u + d < hist_len) {
            if (hist[best_pos + 1u + d] != hist[tp + 1u + d]) {
                if (d > 0u) {
                    *io_agree_cap = d;
                    *io_diverged  = true;
                }
                break;
            }
            d++;
        }
    }
}

static void sam_query_at(q4_sam_t *s, const int32_t *hist, size_t pos) {
    s->best_len       = 0u;
    s->best_endpos    = 0u;
    s->best_agree_len = Q4_SAM_MAX_DRAFT_K;
    s->best_is_prompt = false;
    s->best_diverged  = false;
    if (pos < 2u) return;

    const int32_t cur_tok  = hist[pos];
    const int32_t prev_tok = hist[pos - 1u];
    const uint32_t h       = sam_hash2(prev_tok, cur_tok);

    uint32_t p_best_len = 0u, p_best_pos = 0u, p_n_tied = 0u;
    uint32_t a_best_len = 0u, a_best_pos = 0u, a_n_tied = 0u;
    uint32_t p_tied[Q4_SAM_MAX_TIED];
    uint32_t a_tied[Q4_SAM_MAX_TIED];

    uint32_t p = s->head_2g[h];
    for (uint32_t steps = 0u; p != Q4_SAM_NONE_POS && steps < Q4_SAM_MAX_SCAN_HITS; steps++) {
        uint32_t next_p = (p < s->n_tok) ? s->prev_same[p] : Q4_SAM_NONE_POS;
        if (p >= 1u && (size_t)p < pos &&
            hist[p] == cur_tok && hist[p - 1u] == prev_tok) {
            uint32_t L = 2u;
            uint32_t max_back = (p < Q4_SAM_MAX_MATCH_LEN) ? p : Q4_SAM_MAX_MATCH_LEN;
            while (L <= max_back && hist[p - L] == hist[pos - L]) {
                L++;
            }

            if (L > a_best_len) {
                a_best_len = L;
                a_best_pos = p;
                a_tied[0]  = p;
                a_n_tied   = 1u;
            } else if (L == a_best_len && a_n_tied < Q4_SAM_MAX_TIED) {
                a_tied[a_n_tied++] = p;
            }

            if (s->prompt_end > 0u && (size_t)p + 1u < s->prompt_end) {
                if (L > p_best_len) {
                    p_best_len = L;
                    p_best_pos = p;
                    p_tied[0]  = p;
                    p_n_tied   = 1u;
                } else if (L == p_best_len && p_n_tied < Q4_SAM_MAX_TIED) {
                    p_tied[p_n_tied++] = p;
                }
            }
        }
        p = next_p;
    }

    if (a_best_len == 0u) return;

    /* Dual-source priority: prefer prompt-confirmed match when tied on longest length */
    uint32_t best_len = a_best_len;
    uint32_t best_pos = a_best_pos;
    bool     is_pr    = false;
    if (p_best_len >= a_best_len && p_best_len > 0u) {
        best_len = p_best_len;
        best_pos = p_best_pos;
        is_pr    = true;
    }

    /* last_divergence truncation across tied longest-suffix matches */
    const size_t hist_len = pos + 1u;
    uint32_t agree_cap    = Q4_SAM_MAX_DRAFT_K;
    bool     diverged     = false;
    sam_check_divergence_list(hist, hist_len, best_pos, a_tied, a_n_tied, &agree_cap, &diverged);
    if (is_pr && p_n_tied > 1u) {
        sam_check_divergence_list(hist, hist_len, best_pos, p_tied, p_n_tied, &agree_cap, &diverged);
    }

    s->best_len       = best_len;
    s->best_endpos    = best_pos;
    s->best_agree_len = agree_cap;
    s->best_is_prompt = is_pr;
    s->best_diverged  = diverged;
}

void q4_sam_push(q4_sam_t *s, const int32_t *hist, size_t hist_len_after_tok) {
    if (!s || !hist || hist_len_after_tok == 0u) return;
    if (hist_len_after_tok > (size_t)(Q4_SAM_NONE_POS - 1u)) return;
    const size_t pos = hist_len_after_tok - 1u;
    if (pos < s->n_tok) {
        size_t saved_pe = s->prompt_end;
        q4_sam_reset(s);
        s->prompt_end = (saved_pe <= hist_len_after_tok) ? saved_pe : 0u;
    }
    if (!sam_ensure_cap(s, hist_len_after_tok)) return;
    while (s->n_tok < pos) {
        sam_append_only(s, hist, s->n_tok);
    }
    sam_query_at(s, hist, pos);
    sam_append_only(s, hist, pos);
}

void q4_sam_push_batch(q4_sam_t *s, const int32_t *hist, size_t n_tok) {
    if (!s || !hist || n_tok == 0u) return;
    if (n_tok > (size_t)(Q4_SAM_NONE_POS - 1u)) return;
    if (n_tok <= s->n_tok) {
        size_t saved_pe = s->prompt_end;
        q4_sam_reset(s);
        s->prompt_end = (saved_pe <= n_tok) ? saved_pe : 0u;
    }
    if (!sam_ensure_cap(s, n_tok)) return;
    const size_t last_pos = n_tok - 1u;
    while (s->n_tok < last_pos) {
        sam_append_only(s, hist, s->n_tok);
    }
    sam_query_at(s, hist, last_pos);
    sam_append_only(s, hist, last_pos);
}

uint32_t q4_sam_last_match_len(const q4_sam_t *s) {
    return s ? s->best_len : 0u;
}

bool q4_sam_last_match_is_prompt(const q4_sam_t *s) {
    return s ? s->best_is_prompt : false;
}

bool q4_sam_last_diverged(const q4_sam_t *s) {
    return s ? s->best_diverged : false;
}

uint32_t q4_sam_last_agree_len(const q4_sam_t *s) {
    return s ? s->best_agree_len : 0u;
}

size_t q4_sam_indexed_len(const q4_sam_t *s) {
    return s ? s->n_tok : 0u;
}

bool q4_loop_guard_triggered(const int32_t *gen_toks, size_t n_gen, uint32_t min_repeats) {
    if (!gen_toks || min_repeats < 2u) return false;
    for (size_t pat = 4u; pat <= 64u; pat++) {
        size_t need = pat * (size_t)min_repeats;
        if (n_gen < need) break;
        const int32_t *tail = gen_toks + (n_gen - pat);
        bool match = true;
        for (uint32_t r = 1u; r < min_repeats; r++) {
            const int32_t *prev = tail - (size_t)r * pat;
            if (memcmp(prev, tail, pat * sizeof(int32_t)) != 0) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

bool q4_post_think_loop_triggered(const int32_t *post_toks, size_t n_post, uint32_t min_repeats) {
    if (!post_toks || min_repeats < 2u) return false;
    if (q4_loop_guard_triggered(post_toks, n_post, min_repeats)) return true;
    /* BUG-7 (QwenLM/Qwen4#34): Non-overlapping 32-gram stagnation (>= 4 total hits inside
     * trailing 512 post-think tokens) catches alternating paragraph loops where 1 token varies. */
    const size_t gram = 32u;
    if (n_post < 4u * gram) return false;
    const size_t win_start = (n_post > 512u) ? (n_post - 512u) : 0u;
    const int32_t *tail    = post_toks + (n_post - gram);
    const size_t limit     = n_post - 2u * gram;
    uint32_t prior_hits    = 0u;
    size_t j = win_start;
    while (j <= limit) {
        if (post_toks[j] == tail[0] &&
            post_toks[j + gram - 1u] == tail[gram - 1u] &&
            memcmp(post_toks + j, tail, gram * sizeof(int32_t)) == 0) {
            prior_hits++;
            if (prior_hits >= 3u) return true; /* >= 4 total non-overlapping occurrences */
            j += gram;
        } else {
            j++;
        }
    }
    return false;
}

uint32_t q4_sam_draft(const q4_sam_t *s, const int32_t *hist, size_t hist_len,
                      uint32_t max_draft, uint32_t min_n, int32_t *out_drafts) {
    if (!s || !hist || !out_drafts || max_draft == 0u || s->best_len < min_n) return 0u;
    size_t start = (size_t)s->best_endpos + 1u;
    if (start >= hist_len) return 0u;
    size_t avail = hist_len - start;
    uint32_t take = (avail < (size_t)max_draft) ? (uint32_t)avail : max_draft;
    if (s->best_diverged && take > s->best_agree_len) {
        take = s->best_agree_len;
    }
    if (take == 0u) return 0u;
    memcpy(out_drafts, hist + start, (size_t)take * sizeof(int32_t));
    return take;
}

/* #432 (strata#9255): exact commit clamp guaranteeing GDN/QSA n_keep never exceeds emitted tokens */
uint32_t q4_spec_safe_commit_n_keep(uint32_t accepted,
                                    uint32_t emitted_drafts,
                                    uint32_t verify_k) {
    uint32_t eff = (emitted_drafts < accepted) ? emitted_drafts : accepted;
    uint32_t n_keep = 1u + eff;
    if (verify_k > 0u && n_keep > verify_k) n_keep = verify_k;
    return n_keep;
}

/* #432 (radbrad86/Strata 7afbfa4c): lossless suffix copy-ahead (>= 8 tok) DFlash2 skip */
uint32_t q4_sam_try_skip_dflash2(const q4_sam_t *sam,
                                 const int32_t *hist, size_t hist_len,
                                 uint32_t max_draft, uint32_t min_match_len,
                                 int32_t *out_drafts) {
    uint32_t gate = min_match_len ? min_match_len : Q4_SAM_SKIP_DF2_MIN_LEN;
    if (!sam || q4_sam_last_match_len(sam) < gate) return 0u;
    return q4_sam_draft(sam, hist, hist_len, max_draft, gate, out_drafts);
}

/* #432 (nefon PR #9): AdaptiveSpecController hysteresis guard for DFlash2 + DSpark */
void q4_adapt_spec_reset(q4_adapt_spec_ctrl_t *c) {
    if (!c) return;
    memset(c, 0, sizeof(*c));
}

uint32_t q4_adapt_spec_cap_draft_n(const q4_adapt_spec_ctrl_t *c, uint32_t req_dn) {
    if (c && c->backoff_rem > 0u && req_dn > 1u) return 1u; /* M=1 (K=2) backoff */
    return req_dn;
}

void q4_adapt_spec_record(q4_adapt_spec_ctrl_t *c, uint32_t actual_dn, uint32_t accepted) {
    if (!c) return;
    if (c->backoff_rem > 0u) {
        c->backoff_steps++;
        c->backoff_rem--;
        c->consec_zero_accept = 0u;
        return;
    }
    if (actual_dn >= 1u) {
        if (accepted == 0u) {
            c->consec_zero_accept++;
            if (c->consec_zero_accept >= Q4_ADAPT_SPEC_ZERO_STREAK_TRIG) {
                c->backoff_rem = Q4_ADAPT_SPEC_BACKOFF_STEPS;
                c->consec_zero_accept = 0u;
                c->backoff_triggers++;
            }
        } else {
            c->consec_zero_accept = 0u;
        }
    }
}

/* #1630 EG-A8 (unsloth#24543): --spec auto Disk-Spill Stand-Down Controller.
 * Progressive K throttle ladder: level 0 -> K=8, 1 -> K=4, 2 -> K=2, 3 -> K=1 (OFF). */
static const uint32_t k_spill_k_ladder[4] = { 8u, 4u, 2u, 1u };

void q4_spec_spill_guard_init(q4_spec_spill_guard_t *g) {
    if (!g) return;
    memset(g, 0, sizeof(*g));
}

uint32_t q4_spec_spill_guard_max_k(const q4_spec_spill_guard_t *g) {
    if (!g) return 8u;
    uint32_t lv = (g->level < 4u) ? g->level : 3u;
    return k_spill_k_ladder[lv];
}

uint32_t q4_spec_spill_guard_observe(q4_spec_spill_guard_t *g, double cache_hit_pct) {
    if (!g) return 8u;
    if (!isfinite(cache_hit_pct)) return q4_spec_spill_guard_max_k(g);

    /* cache_hit_pct <= 0.0 means RAM-resident / uncached-telemetry mode -> treat as warm */
    if (cache_hit_pct <= 0.0 || cache_hit_pct >= Q4_SPEC_SPILL_RECOVER_HIT_PCT) {
        g->cold_streak = 0u;
        if (g->level > 0u) {
            g->warm_streak++;
            if (g->warm_streak >= Q4_SPEC_SPILL_RECOVER_STEPS) {
                g->level--;
                g->warm_streak = 0u;
                g->step_ups++;
            }
        }
    } else if (cache_hit_pct < Q4_SPEC_SPILL_LOW_HIT_PCT) {
        g->warm_streak = 0u;
        g->cold_streak++;
        if (g->cold_streak >= Q4_SPEC_SPILL_DECAY_STEPS && g->level < 3u) {
            g->level++;
            g->cold_streak = 0u;
            g->step_downs++;
        }
    } else {
        /* Hysteresis deadband [70%, 75%): hold current K steady without oscillation */
        g->cold_streak = 0u;
        g->warm_streak = 0u;
    }
    return q4_spec_spill_guard_max_k(g);
}

void q4_spec_spill_guard_apply(q4_spec_spill_guard_t *g,
                               q4_spec_mode_t requested_spec_mode,
                               q4_spec_mode_t *io_mode,
                               uint32_t *io_draft_n) {
    if (!g || requested_spec_mode != Q4_SPEC_AUTO || !io_mode || !io_draft_n) return;
    const uint32_t max_k = q4_spec_spill_guard_max_k(g);
    if (max_k >= 8u) return;
    if (max_k <= 1u) {
        *io_mode    = Q4_SPEC_OFF;
        *io_draft_n = 0u;
        g->standdown_steps++;
        return;
    }
    if (*io_draft_n > max_k - 1u) {
        *io_draft_n = max_k - 1u;
    }
}

/* #245: HybridSpec (arXiv:2611.04055) discrete dynamic draft depth m in {1,2,3,4,6,7}
 * Maximizes expected accepted tokens AL(m) / MoE cold-miss verification cost. */
uint32_t q4_hybridspec_choose_m(double ema_accept_rate, double cache_hit_pct, uint32_t max_m) {
    static const uint32_t k_cand[6] = { 1u, 2u, 3u, 4u, 6u, 7u };
    if (max_m <= 1u) return max_m;
    double a = ema_accept_rate;
    if (a < 0.05) a = 0.05;
    if (a > 0.96) a = 0.96;
    double hit = (cache_hit_pct > 0.0) ? (cache_hit_pct * 0.01) : 0.85;
    if (hit < 0.0) hit = 0.0;
    if (hit > 1.0) hit = 1.0;
    double miss = 1.0 - hit;
    double step_cost = 0.14 + 0.95 * miss;
    uint32_t best_m = 1u;
    double best_score = -1.0;
    for (uint32_t i = 0u; i < 6u; i++) {
        uint32_t m = k_cand[i];
        if (m > max_m) break;
        double a_pow = pow(a, (double)(m + 1u));
        double al = (1.0 - a_pow) / (1.0 - a);
        double cost = 1.0 + step_cost * (double)m;
        double score = al / cost;
        if (score > best_score) {
            best_score = score;
            best_m = m;
        }
    }
    return best_m;
}

uint32_t q4_heterospec_choose_k(const float *draft_logits,
                                uint32_t vocab,
                                uint32_t n_draft,
                                double cache_hit_pct,
                                double ema_accept_rate) {
    if (n_draft == 0u) return 0u;
    uint32_t chosen_k = 8u;
    if (draft_logits && vocab > 0u) {
        /* Compute mean normalized top-8 Shannon entropy across draft steps [0..n_draft-1].
         * Low entropy = sharp/confident draft -> full K=8; high entropy -> throttle K! */
        double h_sum = 0.0;
        const uint32_t topn = (vocab < 8u) ? vocab : 8u;
        const double denom = (topn > 1u) ? log2((double)topn) : 1.0;
        for (uint32_t d = 0u; d < n_draft; d++) {
            const float *row = draft_logits + (size_t)d * vocab;
            float top[8];
            for (uint32_t i = 0u; i < topn; i++) top[i] = -FLT_MAX;
            for (uint32_t v = 0u; v < vocab; v++) {
                float x = row[v];
                if (x <= top[topn - 1u]) continue;
                uint32_t pos = topn - 1u;
                while (pos > 0u && x > top[pos - 1u]) {
                    top[pos] = top[pos - 1u];
                    pos--;
                }
                top[pos] = x;
            }
            float m = top[0];
            double esum = 0.0;
            double e[8] = {0};
            for (uint32_t i = 0u; i < topn; i++) {
                float z = top[i] - m;
                e[i] = (z > -80.0f) ? (double)expf(z) : 0.0;
                esum += e[i];
            }
            double hd = 0.0;
            if (esum > 0.0) {
                for (uint32_t i = 0u; i < topn; i++) {
                    double p = e[i] / esum;
                    if (p > 1e-12) hd -= p * log2(p);
                }
            }
            h_sum += (hd / denom);
        }
        double avg_h = h_sum / (double)n_draft;
        bool warm = (cache_hit_pct <= 0.0 || cache_hit_pct >= 72.0);
        if (avg_h <= 0.30 && warm)       chosen_k = 8u;
        else if (avg_h <= 0.55)          chosen_k = 4u;
        else if (avg_h <= 0.80)          chosen_k = 2u;
        else                             chosen_k = 0u;
    } else {
        /* Argmax-only greedy path: gate via cache hit rate + EMA acceptance */
        bool warm = (cache_hit_pct <= 0.0 || cache_hit_pct >= 75.0);
        if (ema_accept_rate >= 0.55 && warm) chosen_k = 8u;
        else if (ema_accept_rate >= 0.35)    chosen_k = 4u;
        else if (ema_accept_rate >= 0.15)    chosen_k = 2u;
        else                                 chosen_k = 0u;
    }
    if (chosen_k > 1u + n_draft) chosen_k = 1u + n_draft;
    return chosen_k;
}

bool q4_spec_can_use_greedy_inline(bool greedy,
                                    const q4_sample_params_t *sp,
                                    bool step_needs_logits,
                                    bool want_full_logits,
                                    uint32_t out_rows) {
    if (!greedy || !sp || step_needs_logits || want_full_logits) return false;
    if (out_rows == 0u || out_rows > 8u) return false;
    if (sp->repetition_penalty != 1.0f || sp->presence_penalty != 0.0f || sp->frequency_penalty != 0.0f) return false;
    return true;
}

/* Wave-9 A3: Quantize DFlash2 verify K to HMX-tile-aligned {0,1,2,4,8} so MoE verification
 * never falls off the K=5 (4+1 tile tail) cliff unless ema_accept >= 0.80 and empirical
 * ema_ver_ms_by_k[5] demonstrably beats K=4 throughput! */
uint32_t q4_spec_quantize_df2_k(uint32_t raw_k,
                                double ema_accept_rate,
                                const q4_spec_cost_t *cost) {
    if (raw_k <= 2u) return raw_k;
    if (raw_k == 3u) return 2u;
    if (raw_k == 4u) return 4u;
    if (raw_k == 5u && ema_accept_rate >= 0.80 && cost &&
        cost->n_ver_by_k[5] > 0u && cost->n_ver_by_k[4] > 0u &&
        cost->ema_ver_ms_by_k[5] > 0.0 && cost->ema_ver_ms_by_k[4] > 0.0) {
        double a = ema_accept_rate;
        if (a > 0.99) a = 0.99;
        double al4 = (1.0 - pow(a, 4.0)) / (1.0 - a);
        double al5 = (1.0 - pow(a, 5.0)) / (1.0 - a);
        double td  = (cost->n_df > 0u && cost->ema_df_draft_ms > 0.0) ? cost->ema_df_draft_ms : 0.0;
        if (al5 / (td + cost->ema_ver_ms_by_k[5]) > al4 / (td + cost->ema_ver_ms_by_k[4])) {
            return 5u;
        }
    }
    if (raw_k >= 8u && ema_accept_rate >= 0.80) return 8u;
    return 4u;
}

void q4_spec_hybrid_hyst_init(q4_spec_hybrid_hyst_t *h) {
    if (!h) return;
    memset(h, 0, sizeof(*h));
    h->prefer_mtp    = false;
    h->ema_df_accept = 0.65;
}

void q4_spec_hybrid_hyst_record(q4_spec_hybrid_hyst_t *h,
                                q4_spec_mode_t mode,
                                uint32_t actual_dn,
                                uint32_t accepted) {
    if (!h || actual_dn == 0u) return;
    double step_rate = (double)accepted / (double)actual_dn;
    if (step_rate < 0.0) step_rate = 0.0;
    if (step_rate > 1.0) step_rate = 1.0;

    if (mode == Q4_SPEC_DFLASH2) {
        h->ema_df_accept = (h->df_samples == 0u)
                         ? step_rate
                         : (0.70 * h->ema_df_accept + 0.30 * step_rate);
        h->df_samples++;
        h->mtp_steps_since_df = 0u;
        if (!h->prefer_mtp && h->ema_df_accept < 0.45) {
            h->prefer_mtp = true;
            h->switches_to_mtp++;
        } else if (h->prefer_mtp && h->ema_df_accept >= 0.55) {
            h->prefer_mtp = false;
            h->switches_to_df2++;
        }
    } else if (mode == Q4_SPEC_MTP && h->prefer_mtp) {
        h->mtp_steps_since_df++;
        if (step_rate >= 0.55) {
            h->ema_df_accept = 0.85 * h->ema_df_accept + 0.15 * step_rate;
            if (h->ema_df_accept >= 0.55) {
                h->prefer_mtp = false;
                h->switches_to_df2++;
                h->mtp_steps_since_df = 0u;
            }
        }
    }
}

void q4_spec_hybrid_hyst_apply(const q4_spec_hybrid_hyst_t *h,
                               const q4_hw_info_t *hw,
                               q4_loop_mode_t active_loop_mode,
                               q4_spec_mode_t *io_mode,
                               uint32_t *io_draft_n) {
    if (!h || !hw || !io_mode || !io_draft_n) return;
    if (!hw->has_mtp || !hw->has_dflash2) return;

    if (active_loop_mode != Q4_LOOP_OFF) {
        if (*io_mode == Q4_SPEC_DFLASH2) {
            *io_mode = Q4_SPEC_MTP;
            if (*io_draft_n == 0u || *io_draft_n > 2u) *io_draft_n = 2u;
        }
        return;
    }

    if (h->prefer_mtp && *io_mode == Q4_SPEC_DFLASH2) {
        if (h->mtp_steps_since_df >= 24u) {
            /* Gentle periodic re-probe at aligned K=4 (draft_n=3) to detect recovery */
            *io_draft_n = 3u;
        } else {
            *io_mode    = Q4_SPEC_MTP;
            *io_draft_n = 2u;
        }
        return;
    }

    if (!h->prefer_mtp && *io_mode == Q4_SPEC_DFLASH2) {
        if (*io_draft_n > 3u && h->ema_df_accept < 0.80) {
            *io_draft_n = 3u;
        }
    }
}

void q4_spec_auto_choose(const q4_hw_info_t *hw,
                         double cache_hit_pct,
                         double ema_accept_rate,
                         q4_spec_mode_t *out_mode,
                         uint32_t *out_draft_n) {
    bool has_df    = hw && hw->has_dflash2;
    bool has_dfly2 = hw && hw->has_dfly2;
    bool has_mtp   = hw && hw->has_mtp;
    const bool has_block_df = has_df || has_dfly2;
    const q4_spec_mode_t block_df_mode = has_df ? Q4_SPEC_DFLASH2 : Q4_SPEC_DFLY2;

    if (!has_block_df && !has_mtp) {
        *out_mode = Q4_SPEC_OFF;
        *out_draft_n = 0;
        return;
    }

    /* When expert cache is cold (<55% RAM hit), large K blows up unique cold experts
     * read from UFS per step; use light Dec 7 MTP-1 until warm (per #20)! */
    if (cache_hit_pct > 0.0 && cache_hit_pct < 55.0) {
        if (has_mtp) { *out_mode = Q4_SPEC_MTP; *out_draft_n = 1; }
        else         { *out_mode = block_df_mode; *out_draft_n = 2; }
        return;
    }

    /* Moderate cache hit rate (55-78%): prioritize Dec 7 MTP-1/2 (beats DFlash2
     * on chat & prose with much lower MoE cold-expert fan-out M=2..3 vs M=8!). */
    if (cache_hit_pct > 0.0 && cache_hit_pct < 78.0) {
        if (has_mtp) { *out_mode = Q4_SPEC_MTP; *out_draft_n = (ema_accept_rate >= 0.45) ? 2u : 1u; }
        else         { *out_mode = block_df_mode; *out_draft_n = 4u; }
        return;
    }

    /* Warm cache (>=78% RAM hit, or uncached/resident mode where hit_pct==0): */
    if (has_block_df && ema_accept_rate >= 0.35) {
        *out_mode = block_df_mode;
        if (ema_accept_rate >= 0.60)      *out_draft_n = 7; /* full K=8 block */
        else if (ema_accept_rate >= 0.45) *out_draft_n = 5;
        else                              *out_draft_n = 3;
        return;
    }

    if (has_mtp) {
        *out_mode = Q4_SPEC_MTP;
        if (ema_accept_rate >= 0.55)      *out_draft_n = 3;
        else if (ema_accept_rate >= 0.30) *out_draft_n = 2;
        else                              *out_draft_n = 1;
        return;
    }

    *out_mode = Q4_SPEC_OFF;
    *out_draft_n = 0;
}

/* #1744 EG-B5: --spec auto long-context crossover policy:
 *   - !hw->has_dfly2: 100% pass-through (0-byte diff for existing DFlash2/MTP/OFF paths!)
 *   - BOTH DFlash2 & DFly2 loaded:
 *       * pos <  32768 -> DFlash2 + Astra-Tree (short/medium context)
 *       * pos >= 32768 -> Zero-KV DFly2 (long context, K=8 block verify, no tree)
 *   - ONLY DFly2 loaded (!has_dflash2): use DFly2 directly (when base_mode != OFF) */
q4_spec_mode_t q4_spec_resolve_auto_dfly2_crossover(const q4_hw_info_t *hw,
                                                    uint32_t pos,
                                                    q4_spec_mode_t base_mode,
                                                    uint32_t *io_draft_n,
                                                    bool *out_use_tree) {
    if (!hw || !hw->has_dfly2) {
        if (out_use_tree) *out_use_tree = (base_mode == Q4_SPEC_DFLASH2);
        return base_mode;
    }
    if (base_mode == Q4_SPEC_OFF || base_mode == Q4_SPEC_SAM || base_mode == Q4_SPEC_NGRAM) {
        if (out_use_tree) *out_use_tree = false;
        return base_mode;
    }
    if (hw->has_dflash2) {
        if (pos >= Q4_DFLY2_AUTO_CROSSOVER_POS) {
            if (io_draft_n) {
                uint32_t d = *io_draft_n;
                if (d == 0u || d > Q4_DFLY2_MAX_DRAFT) d = Q4_DFLY2_MAX_DRAFT;
                *io_draft_n = d;
            }
            if (out_use_tree) *out_use_tree = false;
            return Q4_SPEC_DFLY2;
        }
        if (out_use_tree) *out_use_tree = (base_mode == Q4_SPEC_DFLASH2);
        return base_mode;
    }
    /* Only DFly2 loaded (no DFlash2): route block-drafter directly to DFly2 */
    if (base_mode == Q4_SPEC_DFLASH2 || base_mode == Q4_SPEC_DFLY2) {
        if (io_draft_n) {
            uint32_t d = *io_draft_n;
            if (d == 0u || d > Q4_DFLY2_MAX_DRAFT) d = Q4_DFLY2_MAX_DRAFT;
            *io_draft_n = d;
        }
        if (out_use_tree) *out_use_tree = false;
        return Q4_SPEC_DFLY2;
    }
    if (out_use_tree) *out_use_tree = false;
    return base_mode;
}

/* #255: Adaptive SAM cap when chained with MoE verification (avoids K=15 unique-expert
 * union UFS thrashing when cache hit < 92%, while honoring explicit --sam-max-k 1..15). */
uint32_t q4_sam_adaptive_cap(uint32_t explicit_max_k, bool chained, double cache_hit_pct) {
    if (explicit_max_k > 0u) {
        return (explicit_max_k > Q4_SAM_MAX_DRAFT_K) ? Q4_SAM_MAX_DRAFT_K : explicit_max_k;
    }
    if (chained) {
        if (cache_hit_pct >= 92.0) return 12u;
        if (cache_hit_pct > 0.0 && cache_hit_pct < 75.0) return 4u;
        return 6u; /* default 6 for --ngram-first on MoE (#255) */
    }
    if (cache_hit_pct <= 0.0 || cache_hit_pct >= 92.0) return Q4_SAM_MAX_DRAFT_K;
    if (cache_hit_pct >= 75.0) return 6u;
    return 4u;
}

static uint32_t hybridspec_choose_m_with_draft(double ema_accept_rate,
                                               double cache_hit_pct,
                                               uint32_t max_m,
                                               double fixed_draft_ratio,
                                               double per_tok_draft_ratio) {
    static const uint32_t k_cand[6] = { 1u, 2u, 3u, 4u, 6u, 7u };
    if (max_m <= 1u) return max_m;
    double a = ema_accept_rate;
    if (a < 0.05) a = 0.05;
    if (a > 0.96) a = 0.96;
    double hit = (cache_hit_pct > 0.0) ? (cache_hit_pct * 0.01) : 0.85;
    if (hit < 0.0) hit = 0.0;
    if (hit > 1.0) hit = 1.0;
    double step_cost = 0.14 + 0.95 * (1.0 - hit) + ((per_tok_draft_ratio > 0.0) ? per_tok_draft_ratio : 0.0);
    double base_cost = 1.0 + ((fixed_draft_ratio > 0.0) ? fixed_draft_ratio : 0.0);
    uint32_t best_m = 1u;
    double best_score = -1.0;
    for (uint32_t i = 0u; i < 6u; i++) {
        uint32_t m = k_cand[i];
        if (m > max_m) break;
        double al = (1.0 - pow(a, (double)(m + 1u))) / (1.0 - a);
        double score = al / (base_cost + step_cost * (double)m);
        if (score > best_score) {
            best_score = score;
            best_m = m;
        }
    }
    return best_m;
}

void q4_loop_apply_spec_gate(q4_loop_mode_t loop_mode,
                             double ema_accept_rate,
                             float base_reach_min,
                             uint32_t req_dn,
                             q4_adapt_spec_ctrl_t *adapt_ctrl,
                             float *out_eff_reach_min,
                             uint32_t *out_eff_dn) {
    float eff_reach = (isfinite(base_reach_min) && base_reach_min > 0.0f) ? base_reach_min : 0.0f;
    uint32_t eff_dn = req_dn;
    if (loop_mode != Q4_LOOP_OFF) {
        /* WAVE6_P12_AND_LOOPED_SPEC.md §2.3: Strict margin draft gating under looped execution */
        if (eff_reach < 0.35f) eff_reach = 0.35f;
        const uint32_t max_dn = (loop_mode == Q4_LOOP_T3) ? 2u : 4u;
        if (eff_dn > max_dn) eff_dn = max_dn;
        if (ema_accept_rate < 0.45) {
            eff_dn = 0u; /* Clean fallback to K=1 when accept rate < 0.45 */
        } else if (ema_accept_rate < 0.65) {
            if (adapt_ctrl) {
                if (adapt_ctrl->backoff_rem == 0u) {
                    adapt_ctrl->backoff_rem = Q4_ADAPT_SPEC_BACKOFF_STEPS;
                    adapt_ctrl->backoff_triggers++;
                }
                eff_dn = q4_adapt_spec_cap_draft_n(adapt_ctrl, eff_dn);
            } else if (eff_dn > 1u) {
                eff_dn = 1u;
            }
        } else if (adapt_ctrl && adapt_ctrl->backoff_rem > 0u) {
            eff_dn = q4_adapt_spec_cap_draft_n(adapt_ctrl, eff_dn);
        }
    }
    if (out_eff_reach_min) *out_eff_reach_min = eff_reach;
    if (out_eff_dn)        *out_eff_dn        = eff_dn;
}

static double ema_upd(double cur, double val, uint32_t n_prev) {
    return (n_prev == 0u) ? val : (0.65 * cur + 0.35 * val);
}

void q4_spec_cost_record(q4_spec_cost_t *c, q4_spec_mode_t mode,
                         double draft_ms, double verify_ms,
                         uint32_t n_draft, uint32_t accepted) {
    if (!c) return;
    if (draft_ms < 0.0) draft_ms = 0.0;
    if (verify_ms < 0.0) verify_ms = 0.0;
    double al = 1.0 + (double)accepted;
    if (mode == Q4_SPEC_OFF) {
        if (verify_ms > 0.0) {
            c->ema_off_ms = ema_upd(c->ema_off_ms, verify_ms, c->n_off);
            c->n_off++;
        }
        if (c->df_cooldown > 0u) {
            c->df_cooldown--;
            if (c->df_cooldown == 0u && !c->df_disabled) c->df_need_reprobe = true;
        }
        if (c->mtp_cooldown > 0u) {
            c->mtp_cooldown--;
            if (c->mtp_cooldown == 0u) c->mtp_need_reprobe = true;
        }
        return;
    }
    if ((mode == Q4_SPEC_DFLASH2 || mode == Q4_SPEC_DFLY2) && n_draft > 0u) {
        uint32_t n_prev = c->df_need_reprobe ? 0u : c->n_df;
        c->df_need_reprobe = false;
        c->ema_df_draft_ms = ema_upd(c->ema_df_draft_ms, draft_ms, n_prev);
        c->ema_df_ver_ms   = ema_upd(c->ema_df_ver_ms, verify_ms, n_prev);
        c->ema_df_al       = ema_upd(c->ema_df_al, al, n_prev);
        c->n_df++;
        if (c->mtp_cooldown > 0u) {
            c->mtp_cooldown--;
            if (c->mtp_cooldown == 0u) c->mtp_need_reprobe = true;
        }
        double base = (c->n_off > 0u && c->ema_off_ms > 0.0) ? c->ema_off_ms : 0.0;
        double tok_ms = (c->ema_df_draft_ms + c->ema_df_ver_ms) / ((c->ema_df_al > 1.0) ? c->ema_df_al : 1.0);
        if (base > 0.0) {
            if (c->ema_df_draft_ms > 1.8 * base) {
                c->df_disabled = true; /* structurally slow draft (e.g. #254 400ms vs 128ms off) */
                c->df_cooldown = 64u;
            } else if (tok_ms > 1.08 * base) {
                c->df_cooldown = (tok_ms > 1.5 * base) ? 32u : 16u;
            } else {
                c->df_cooldown = 0u;
                c->df_disabled = false;
            }
        } else if (c->ema_df_ver_ms > 0.0 && c->ema_df_draft_ms > 1.15 * c->ema_df_ver_ms) {
            c->df_cooldown = 32u;
        }
        return;
    }
    if (mode == Q4_SPEC_MTP && n_draft > 0u) {
        uint32_t n_prev = c->mtp_need_reprobe ? 0u : c->n_mtp;
        c->mtp_need_reprobe = false;
        double per_tok = draft_ms / (double)n_draft;
        c->ema_mtp_draft_ms = ema_upd(c->ema_mtp_draft_ms, per_tok, n_prev);
        c->ema_mtp_ver_ms   = ema_upd(c->ema_mtp_ver_ms, verify_ms, n_prev);
        c->ema_mtp_al       = ema_upd(c->ema_mtp_al, al, n_prev);
        c->n_mtp++;
        if (c->df_cooldown > 0u && !c->df_disabled) {
            c->df_cooldown--;
            if (c->df_cooldown == 0u) c->df_need_reprobe = true;
        }
        double base = (c->n_off > 0u && c->ema_off_ms > 0.0) ? c->ema_off_ms : 0.0;
        double tot_draft = c->ema_mtp_draft_ms * (double)n_draft;
        double tok_ms = (tot_draft + c->ema_mtp_ver_ms) / ((c->ema_mtp_al > 1.0) ? c->ema_mtp_al : 1.0);
        if (base > 0.0 && tok_ms > 1.12 * base) {
            c->mtp_cooldown = (tok_ms > 1.5 * base) ? 32u : 16u;
        } else if (base > 0.0) {
            c->mtp_cooldown = 0u;
        }
    }
}

void q4_spec_auto_choose_cost(const q4_hw_info_t *hw,
                              double cache_hit_pct,
                              double ema_accept_rate,
                              const q4_spec_cost_t *cost,
                              bool hybrid_spec,
                              q4_spec_mode_t *out_mode,
                              uint32_t *out_draft_n) {
    q4_spec_mode_t base_mode = Q4_SPEC_OFF;
    uint32_t base_dn = 0u;
    q4_spec_auto_choose(hw, cache_hit_pct, ema_accept_rate, &base_mode, &base_dn);
    const bool has_block_df = hw && (hw->has_dflash2 || hw->has_dfly2);
    const q4_spec_mode_t block_df_mode = (hw && hw->has_dflash2) ? Q4_SPEC_DFLASH2 : Q4_SPEC_DFLY2;
    if (!hw || (!has_block_df && !hw->has_mtp)) {
        *out_mode = Q4_SPEC_OFF; *out_draft_n = 0u; return;
    }
    if (!cost || (cost->n_off == 0u && cost->n_df == 0u && cost->n_mtp == 0u)) {
        if (hybrid_spec && base_mode != Q4_SPEC_OFF) {
            base_dn = q4_hybridspec_choose_m(ema_accept_rate, cache_hit_pct,
                                             (base_mode == Q4_SPEC_DFLASH2 || base_mode == Q4_SPEC_DFLY2)
                                             ? 7u : (Q4_MAX_DRAFT_K - 1u));
        }
        *out_mode = base_mode;
        *out_draft_n = base_dn;
        return;
    }

    const double base_ms = (cost->n_off > 0u && cost->ema_off_ms > 0.0) ? cost->ema_off_ms : 0.0;
    const bool df_avail  = has_block_df && !cost->df_disabled && cost->df_cooldown == 0u;
    const bool mtp_avail = hw->has_mtp && cost->mtp_cooldown == 0u;

    /* Evaluate measured ms/tok for DFlash2/DFly2 and MTP; re-probe cleanly once cooldown expires
     * (fixes permanent OFF lockout when stale pre-cooldown miss-spike EMA remained active). */
    const bool df_measured   = (cost->n_df > 0u && (cost->ema_df_draft_ms + cost->ema_df_ver_ms) > 0.0);
    const bool mtp_measured  = (cost->n_mtp > 0u && (cost->ema_mtp_draft_ms + cost->ema_mtp_ver_ms) > 0.0);
    const bool df_probe_due  = !df_measured || cost->df_need_reprobe;
    const bool mtp_probe_due = !mtp_measured || cost->mtp_need_reprobe;
    double df_tok_ms = 1e18, mtp_tok_ms = 1e18;
    bool df_wins = false, mtp_wins = false;

    if (df_avail && df_measured && !cost->df_need_reprobe) {
        double al = (cost->ema_df_al > 1.0) ? cost->ema_df_al : 1.0;
        df_tok_ms = (cost->ema_df_draft_ms + cost->ema_df_ver_ms) / al;
        double ref = (base_ms > 0.0) ? base_ms
                   : (cost->ema_df_ver_ms / (1.0 + (0.14 + 0.95 * (1.0 - ((cache_hit_pct > 0.0 ? cache_hit_pct : 85.0) * 0.01))) * (double)(base_dn ? base_dn : 4u)));
        df_wins = (cost->ema_df_draft_ms <= 1.8 * ref) && (df_tok_ms <= 1.08 * ref);
    }
    if (mtp_avail && mtp_measured && !cost->mtp_need_reprobe) {
        double al = (cost->ema_mtp_al > 1.0) ? cost->ema_mtp_al : 1.0;
        double est_m = (al > 1.0) ? (al - 1.0) : 1.0;
        if (est_m < 1.0) est_m = 1.0;
        mtp_tok_ms = (cost->ema_mtp_draft_ms * est_m + cost->ema_mtp_ver_ms) / al;
        double ref = (base_ms > 0.0) ? base_ms
                   : (cost->ema_mtp_ver_ms / (1.0 + (0.14 + 0.95 * (1.0 - ((cache_hit_pct > 0.0 ? cache_hit_pct : 85.0) * 0.01))) * est_m));
        mtp_wins = (mtp_tok_ms <= 1.12 * ref);
    }

    /* Probe preferred unmeasured or cooldown-expired backend first (block drafter only if warm per base_mode) */
    if ((base_mode == Q4_SPEC_DFLASH2 || base_mode == Q4_SPEC_DFLY2) && df_avail && df_probe_due) {
        *out_mode = block_df_mode;
        *out_draft_n = hybrid_spec ? q4_hybridspec_choose_m(ema_accept_rate, cache_hit_pct, 7u) : base_dn;
        if (*out_draft_n > 3u && (cost->n_df == 0u || cost->df_need_reprobe)) *out_draft_n = 3u;
        return;
    }
    if (mtp_avail && mtp_probe_due && (base_mode == Q4_SPEC_MTP || !df_avail || (df_measured && !df_wins))) {
        *out_mode = Q4_SPEC_MTP;
        *out_draft_n = hybrid_spec ? q4_hybridspec_choose_m(ema_accept_rate, cache_hit_pct, 3u)
                                   : ((base_mode == Q4_SPEC_MTP && base_dn > 0u) ? base_dn : 2u);
        return;
    }

    /* Pick fastest winning measured backend vs baseline K=1 off */
    if (df_wins && (!mtp_wins || df_tok_ms <= mtp_tok_ms)) {
        *out_mode = block_df_mode;
        double dr = (base_ms > 0.0) ? (cost->ema_df_draft_ms / base_ms) : 0.0;
        *out_draft_n = hybrid_spec
                     ? hybridspec_choose_m_with_draft(ema_accept_rate, cache_hit_pct, 7u, dr, 0.0)
                     : (((base_mode == Q4_SPEC_DFLASH2 || base_mode == Q4_SPEC_DFLY2) && base_dn > 0u) ? base_dn : 4u);
        return;
    }
    if (mtp_wins) {
        *out_mode = Q4_SPEC_MTP;
        double pr = (base_ms > 0.0) ? (cost->ema_mtp_draft_ms / base_ms) : 0.0;
        *out_draft_n = hybrid_spec
                     ? hybridspec_choose_m_with_draft(ema_accept_rate, cache_hit_pct, Q4_MAX_DRAFT_K - 1u, 0.0, pr)
                     : ((base_mode == Q4_SPEC_MTP && base_dn > 0u) ? base_dn : 2u);
        return;
    }

    /* Both measured backends slower than plain K=1 off -> auto-fallback to OFF! */
    *out_mode = Q4_SPEC_OFF;
    *out_draft_n = 0u;
}

void q4_df2_adapt_k_init(q4_df2_adapt_k_t *c) {
    if (!c) return;
    memset(c, 0, sizeof(*c));
    /* Unbiased Ratio-of-EMAs prior (alpha=0.25): ema_trials=3.0, ema_acc=2.16 -> p_hat=0.72
     * (< 0.86 -> starts safely at K=4 / draft_n=3, zero OpenChat/CodeGen regression!). */
    c->ema_trials = 3.0;
    c->ema_acc    = Q4_DF2_ADAPT_INIT_P_HAT * c->ema_trials;
    c->p_hat      = Q4_DF2_ADAPT_INIT_P_HAT;
}

uint32_t q4_df2_adapt_k_choose_draft_n(const q4_df2_adapt_k_t *c,
                                       uint32_t max_rem_tokens,
                                       uint32_t max_ctx_rem,
                                       uint32_t df_ctx_rem) {
    if (!c) return 0u;
    if (max_rem_tokens <= 1u || max_ctx_rem <= 1u || df_ctx_rem <= 1u) return 0u;
    uint32_t dn = 3u; /* K = 4 */
    if (c->p_hat >= Q4_DF2_ADAPT_THRESH_K8)      dn = 7u; /* K = 8 */
    else if (c->p_hat >= Q4_DF2_ADAPT_THRESH_K6) dn = 5u; /* K = 6 */

    if (dn > max_rem_tokens - 1u) dn = max_rem_tokens - 1u;
    if (dn > max_ctx_rem - 1u)    dn = max_ctx_rem - 1u;
    if (dn > df_ctx_rem - 1u)     dn = df_ctx_rem - 1u;
    if (dn > Q4_MAX_DRAFT_K - 1u) dn = Q4_MAX_DRAFT_K - 1u;
    return dn;
}

void q4_df2_adapt_k_record(q4_df2_adapt_k_t *c, uint32_t actual_dn, uint32_t accepted) {
    if (!c || actual_dn == 0u) return;
    if (accepted > actual_dn) accepted = actual_dn;
    if (actual_dn >= 6u)      c->k8_cycles++;
    else if (actual_dn >= 4u) c->k6_cycles++;
    else                      c->k4_cycles++;

    /* Unbiased truncated-geometric Bernoulli trial count:
     * E[accepted] / E[n_trials] == p1 exactly for all actual_dn in [1..7] & p1 in [0,1]. */
    const uint32_t n_trials = (accepted < actual_dn) ? (accepted + 1u) : actual_dn;
    c->ema_acc    = (1.0 - Q4_DF2_ADAPT_ALPHA) * c->ema_acc    + Q4_DF2_ADAPT_ALPHA * (double)accepted;
    c->ema_trials = (1.0 - Q4_DF2_ADAPT_ALPHA) * c->ema_trials + Q4_DF2_ADAPT_ALPHA * (double)n_trials;
    double p = (c->ema_trials > 1e-9) ? (c->ema_acc / c->ema_trials) : Q4_DF2_ADAPT_INIT_P_HAT;
    if (!isfinite(p)) p = Q4_DF2_ADAPT_INIT_P_HAT;
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;
    c->p_hat = p;
}

/* ============================================================================
 * Wave-14C-2: Confidence-Adaptive 1-2 Fork K=8 Spine Tree (Strict DFS Pre-Order)
 * ============================================================================ */
bool q4_tree_validate(const q4_spec_tree_t *tree) {
    if (!tree || tree->k_nodes == 0u || tree->k_nodes > Q4_TREE_MAX_NODES) return false;
    if (tree->parent_idx[0] != 0xFFu || tree->depth[0] != 0u) return false;

    uint8_t out_deg[Q4_TREE_MAX_NODES];
    memset(out_deg, 0, sizeof(out_deg));
    for (uint32_t t = 1u; t < tree->k_nodes; t++) {
        uint8_t p = tree->parent_idx[t];
        if (p >= t) return false;
        if (tree->depth[t] != (uint8_t)(tree->depth[p] + 1u)) return false;
        out_deg[p]++;
    }

    uint32_t forks = 0u;
    for (uint32_t t = 0u; t < tree->k_nodes; t++) {
        if (out_deg[t] >= 2u) forks++;
    }
    if (forks > Q4_TREE_MAX_FORKS || forks != tree->n_forks) return false;

    /* Exact DSP Section 3.3 LIFO fork-stack simulation: guarantees contiguous child
     * subtrees and stack depth <= 2 (strict DFS pre-order with zero non-DFS backtrack). */
    uint8_t fork_node[Q4_TREE_MAX_FORKS];
    uint8_t fork_rem[Q4_TREE_MAX_FORKS];
    int sp = 0;
    for (uint32_t t = 0u; t < tree->k_nodes; t++) {
        if (t > 0u && tree->parent_idx[t] != (uint8_t)(t - 1u)) {
            if (sp <= 0 || fork_node[sp - 1] != tree->parent_idx[t]) return false;
            if (--fork_rem[sp - 1] == 0u) sp--;
        }
        if (out_deg[t] >= 2u) {
            if (sp >= (int)Q4_TREE_MAX_FORKS) return false;
            fork_node[sp] = (uint8_t)t;
            fork_rem[sp]  = (uint8_t)(out_deg[t] - 1u);
            sp++;
        }
    }
    return (sp == 0);
}

/* EG-B3 (#1655): General ancestor-closed K<=8 Astra-Tree validator.
 * Accepts ANY ancestor-closed topology (parent[0]=0xFF, depth[0]=0, parent[t] < t,
 * depth[t] == depth[parent[t]] + 1, unique sibling tokens per parent) — including arbitrary
 * multi-way branching at slot 0/1/... and non-DFS best-first BFS ordering! */
bool q4_tree_validate_general(const q4_spec_tree_t *tree) {
    if (!tree || tree->k_nodes == 0u || tree->k_nodes > Q4_TREE_MAX_NODES) return false;
    if (tree->parent_idx[0] != 0xFFu || tree->depth[0] != 0u) return false;
    if (tree->is_fork_child[0] != 0u) return false;

    for (uint32_t t = 1u; t < tree->k_nodes; t++) {
        const uint8_t p = tree->parent_idx[t];
        if (p >= (uint8_t)t) return false;
        if (tree->depth[t] != (uint8_t)(tree->depth[p] + 1u)) return false;
        if (tree->depth[t] >= Q4_TREE_MAX_NODES) return false;
        /* Deduplicated sibling token IDs guarantee unambiguous greedy winning-path match */
        for (uint32_t s = (uint32_t)p + 1u; s < t; s++) {
            if (tree->parent_idx[s] == p && tree->tokens[s] == tree->tokens[t]) {
                return false;
            }
        }
    }
    return true;
}

bool q4_tree_is_linear(const q4_spec_tree_t *tree) {
    if (!q4_tree_validate_general(tree)) return false;
    for (uint32_t t = 1u; t < tree->k_nodes; t++) {
        if (tree->parent_idx[t] != (uint8_t)(t - 1u)) return false;
    }
    return true;
}

int q4_tree_from_topology(uint32_t anchor_tok,
                          const int32_t *node_toks,
                          const uint8_t *parent_idx,
                          const uint8_t *depth,
                          uint32_t k_nodes,
                          uint32_t vocab_size,
                          q4_spec_tree_t *out) {
    if (!node_toks || !parent_idx || !depth || !out ||
        k_nodes == 0u || k_nodes > Q4_TREE_MAX_NODES) {
        return -1;
    }
    if (vocab_size > 0u && anchor_tok >= vocab_size) return -1;

    q4_spec_tree_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    for (uint32_t i = 0u; i < Q4_TREE_MAX_NODES; i++) {
        tmp.parent_idx[i] = 0xFFu;
        tmp.slot_idx[i]   = 0xFFu;
    }
    tmp.k_nodes        = k_nodes;
    tmp.tree_kind      = Q4_TREE_KIND_ASTRA;
    tmp.tokens[0]      = (int32_t)anchor_tok;
    tmp.parent_idx[0]  = 0xFFu;
    tmp.depth[0]       = 0u;
    tmp.is_fork_child[0] = 0u;
    tmp.slot_idx[0]    = 0xFFu;
    if (parent_idx[0] != 0xFFu || depth[0] != 0u) return -1;

    uint8_t out_deg[Q4_TREE_MAX_NODES] = { 0 };
    for (uint32_t t = 1u; t < k_nodes; t++) {
        const int32_t tok = node_toks[t];
        if (tok < 0 || (vocab_size > 0u && (uint32_t)tok >= vocab_size)) return -1;
        const uint8_t p = parent_idx[t];
        if (p >= (uint8_t)t) return -1;
        if (depth[t] != (uint8_t)(tmp.depth[p] + 1u)) return -1;
        tmp.tokens[t]        = tok;
        tmp.parent_idx[t]    = p;
        tmp.depth[t]         = depth[t];
        tmp.is_fork_child[t] = (out_deg[p] > 0u) ? 1u : 0u;
        tmp.slot_idx[t]      = (uint8_t)(depth[t] - 1u);
        out_deg[p]++;
    }
    uint32_t nf = 0u;
    for (uint32_t t = 0u; t < k_nodes; t++) {
        if (out_deg[t] >= 2u) nf += (uint32_t)(out_deg[t] - 1u);
    }
    tmp.n_forks = nf;
    if (!q4_tree_validate_general(&tmp)) return -1;
    *out = tmp;
    return 0;
}

int q4_tree_build_astra_k8(uint32_t anchor_tok,
                           const uint32_t *cand_ids,
                           const float *cand_probs,
                           uint32_t n_slots,
                           uint32_t top_c,
                           uint32_t max_nodes,
                           uint32_t max_branch,
                           q4_spec_tree_t *out) {
    if (!out || max_nodes == 0u) return -1;
    if (max_nodes > Q4_TREE_MAX_NODES) max_nodes = Q4_TREE_MAX_NODES;
    if (max_nodes > 1u && n_slots > 0u && (!cand_ids || !cand_probs || top_c == 0u)) return -1;

    q4_spec_tree_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    for (uint32_t i = 0u; i < Q4_TREE_MAX_NODES; i++) {
        tmp.parent_idx[i] = 0xFFu;
        tmp.slot_idx[i]   = 0xFFu;
    }
    tmp.tokens[0]        = (int32_t)anchor_tok;
    tmp.parent_idx[0]    = 0xFFu;
    tmp.depth[0]         = 0u;
    tmp.is_fork_child[0] = 0u;
    tmp.slot_idx[0]      = 0xFFu;
    tmp.k_nodes          = 1u;
    tmp.tree_kind        = Q4_TREE_KIND_ASTRA;
    if (max_nodes == 1u || n_slots == 0u || top_c == 0u) {
        *out = tmp;
        return 0;
    }

    uint32_t b_lim = (max_branch == 0u || max_branch > top_c) ? top_c : max_branch;
    if (b_lim > Q4_TREE_MAX_NODES) b_lim = Q4_TREE_MAX_NODES;

    typedef struct astra_cand {
        double   reach;
        uint32_t depth;
        uint32_t parent_id;
        uint32_t cand_rank;
        uint32_t tok;
        bool     used;
    } astra_cand_t;

    astra_cand_t heap[Q4_TREE_MAX_NODES * Q4_TREE_MAX_NODES];
    uint32_t n_heap = 0u;
    double   node_reach[Q4_TREE_MAX_NODES];
    uint8_t  out_deg[Q4_TREE_MAX_NODES] = { 0 };
    node_reach[0] = 1.0;

    uint32_t expanded = 0u;
    while (tmp.k_nodes < max_nodes) {
        /* Push children of all newly added nodes (starting with root 0) */
        while (expanded < tmp.k_nodes) {
            const uint32_t pid  = expanded++;
            const uint32_t slot = tmp.depth[pid];
            if (slot >= n_slots) continue;

            const uint32_t *row_ids = cand_ids   + (size_t)slot * top_c;
            const float    *row_p   = cand_probs + (size_t)slot * top_c;

            /* Pick up to b_lim highest-probability distinct tokens for this parent */
            uint32_t picked_tok[Q4_TREE_MAX_NODES];
            uint32_t n_picked = 0u;
            bool     picked_idx[64];
            const uint32_t scan_c = (top_c <= 64u) ? top_c : 64u;
            memset(picked_idx, 0, sizeof(picked_idx));

            for (uint32_t b = 0u; b < b_lim && n_heap < (uint32_t)(sizeof(heap) / sizeof(heap[0])); b++) {
                uint32_t best_c = scan_c;
                float    best_p = -1.0f;
                for (uint32_t c = 0u; c < scan_c; c++) {
                    if (picked_idx[c]) continue;
                    float p = row_p[c];
                    if (!isfinite(p) || p < 0.0f) p = 0.0f;
                    if (best_c == scan_c || p > best_p) {
                        best_p = p;
                        best_c = c;
                    }
                }
                if (best_c >= scan_c || best_p <= 0.0f) break;
                picked_idx[best_c] = true;
                const uint32_t tok = row_ids[best_c];
                bool dup = false;
                for (uint32_t j = 0u; j < n_picked; j++) {
                    if (picked_tok[j] == tok) { dup = true; break; }
                }
                if (dup) continue;
                picked_tok[n_picked++] = tok;

                astra_cand_t *hc = &heap[n_heap++];
                hc->reach     = node_reach[pid] * (double)best_p;
                hc->depth     = slot + 1u;
                hc->parent_id = pid;
                hc->cand_rank = best_c;
                hc->tok       = tok;
                hc->used      = false;
            }
        }

        /* Pop highest-reach candidate (deterministic tie-break: depth, parent_id, cand_rank) */
        uint32_t best_h = n_heap;
        for (uint32_t h = 0u; h < n_heap; h++) {
            if (heap[h].used) continue;
            if (best_h == n_heap) {
                best_h = h;
                continue;
            }
            const astra_cand_t *a = &heap[h];
            const astra_cand_t *b = &heap[best_h];
            bool better = false;
            if (a->reach > b->reach) {
                better = true;
            } else if (a->reach == b->reach) {
                if (a->depth < b->depth) better = true;
                else if (a->depth == b->depth && a->parent_id < b->parent_id) better = true;
                else if (a->depth == b->depth && a->parent_id == b->parent_id &&
                         a->cand_rank < b->cand_rank) better = true;
            }
            if (better) best_h = h;
        }
        if (best_h >= n_heap) break;

        heap[best_h].used = true;
        const uint32_t nid = tmp.k_nodes++;
        const uint8_t  pid = (uint8_t)heap[best_h].parent_id;
        tmp.tokens[nid]        = (int32_t)heap[best_h].tok;
        tmp.parent_idx[nid]    = pid;
        tmp.depth[nid]         = (uint8_t)heap[best_h].depth;
        tmp.is_fork_child[nid] = (out_deg[pid] > 0u) ? 1u : 0u;
        tmp.slot_idx[nid]      = (uint8_t)(heap[best_h].depth - 1u);
        node_reach[nid]        = heap[best_h].reach;
        out_deg[pid]++;
    }

    uint32_t nf = 0u;
    for (uint32_t t = 0u; t < tmp.k_nodes; t++) {
        if (out_deg[t] >= 2u) nf += (uint32_t)(out_deg[t] - 1u);
    }
    tmp.n_forks = nf;
    if (!q4_tree_validate_general(&tmp)) return -1;
    *out = tmp;
    return 0;
}

int q4_tree_clamp_stop_and_depth(const q4_spec_tree_t *in,
                                 uint32_t max_depth,
                                 q4_tree_is_stop_fn is_stop_fn,
                                 void *is_stop_user,
                                 q4_spec_tree_t *out) {
    if (!in || !out || !q4_tree_validate_general(in)) return -1;
    q4_spec_tree_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    for (uint32_t i = 0u; i < Q4_TREE_MAX_NODES; i++) {
        tmp.parent_idx[i] = 0xFFu;
        tmp.slot_idx[i]   = 0xFFu;
    }

    int8_t  old_to_new[Q4_TREE_MAX_NODES];
    bool    old_is_stop[Q4_TREE_MAX_NODES];
    uint8_t out_deg[Q4_TREE_MAX_NODES];
    for (uint32_t i = 0u; i < Q4_TREE_MAX_NODES; i++) {
        old_to_new[i]  = -1;
        old_is_stop[i] = false;
        out_deg[i]     = 0u;
    }

    tmp.tokens[0]        = in->tokens[0];
    tmp.parent_idx[0]    = 0xFFu;
    tmp.depth[0]         = 0u;
    tmp.is_fork_child[0] = 0u;
    tmp.slot_idx[0]      = 0xFFu;
    tmp.tree_kind        = in->tree_kind;
    old_to_new[0]        = 0;
    uint32_t out_k       = 1u;

    for (uint32_t i = 1u; i < in->k_nodes; i++) {
        const uint8_t old_p = in->parent_idx[i];
        if (old_p >= i || old_to_new[old_p] < 0) continue;
        if (old_is_stop[old_p]) continue; /* B6: never verify descendants of an EOS/stop node */
        if (in->depth[i] > max_depth) continue;

        const uint8_t  new_p = (uint8_t)old_to_new[old_p];
        const uint32_t nid   = out_k++;
        tmp.tokens[nid]        = in->tokens[i];
        tmp.parent_idx[nid]    = new_p;
        tmp.depth[nid]         = (uint8_t)(tmp.depth[new_p] + 1u);
        tmp.is_fork_child[nid] = (out_deg[new_p] > 0u) ? 1u : 0u;
        tmp.slot_idx[nid]      = (uint8_t)(tmp.depth[nid] - 1u);
        out_deg[new_p]++;
        old_to_new[i] = (int8_t)nid;
        if (is_stop_fn && is_stop_fn(is_stop_user, in->tokens[i])) {
            old_is_stop[i] = true;
        }
    }

    uint32_t nf = 0u;
    for (uint32_t i = 0u; i < out_k; i++) {
        if (out_deg[i] >= 2u) nf += (uint32_t)(out_deg[i] - 1u);
    }
    tmp.k_nodes = out_k;
    tmp.n_forks = nf;
    *out = tmp;
    return 0;
}

int q4_tree_build_spine_k8(uint32_t anchor_tok,
                           const uint32_t tok1[7],
                           const uint32_t tok2[7],
                           const float p1[7],
                           const float p2[7],
                           uint32_t max_nodes,
                           q4_spec_tree_t *out) {
    if (!out || max_nodes == 0u) return -1;
    if (max_nodes > Q4_TREE_MAX_NODES) max_nodes = Q4_TREE_MAX_NODES;
    if (max_nodes > 1u && (!tok1 || !tok2 || !p1 || !p2)) return -1;

    memset(out, 0, sizeof(*out));
    for (uint32_t i = 0u; i < Q4_TREE_MAX_NODES; i++) {
        out->slot_idx[i] = 0xFFu;
    }

    bool fork_at[7];
    memset(fork_at, 0, sizeof(fork_at));
    uint32_t used      = 1u; /* root 0 = anchor_tok */
    uint32_t spine_len = 0u;
    uint32_t n_forks   = 0u;

    for (uint32_t d = 0u; d < 7u && used < max_nodes; d++) {
        spine_len = d + 1u;
        used++;
        if (n_forks < Q4_TREE_MAX_FORKS && used < max_nodes &&
            isfinite(p1[d]) && isfinite(p2[d]) &&
            p1[d] < Q4_TREE_FORK_P1_MAX && p2[d] >= Q4_TREE_FORK_P2_MIN &&
            tok2[d] != tok1[d]) {
            fork_at[d] = true;
            n_forks++;
            used++;
        }
    }

    /* Emit primary spine in strict DFS pre-order: 0 -> 1 -> ... -> spine_len */
    out->tokens[0]        = (int32_t)anchor_tok;
    out->parent_idx[0]    = 0xFFu;
    out->depth[0]         = 0u;
    out->is_fork_child[0] = 0u;
    out->slot_idx[0]      = 0xFFu;

    uint32_t idx = 1u;
    for (uint32_t d = 0u; d < spine_len; d++) {
        out->tokens[idx]        = (int32_t)tok1[d];
        out->parent_idx[idx]    = (uint8_t)d;
        out->depth[idx]         = (uint8_t)(d + 1u);
        out->is_fork_child[idx] = 0u;
        out->slot_idx[idx]      = (uint8_t)d;
        idx++;
    }

    /* Unwind deepest fork first -> guarantees strict LIFO DFS pre-order (stack depth <= 2) */
    for (int d = (int)spine_len - 1; d >= 0; d--) {
        if (!fork_at[d]) continue;
        out->tokens[idx]        = (int32_t)tok2[d];
        out->parent_idx[idx]    = (uint8_t)d;
        out->depth[idx]         = (uint8_t)(d + 1);
        out->is_fork_child[idx] = 1u;
        out->slot_idx[idx]      = (uint8_t)d;
        idx++;
    }

    out->k_nodes = idx;
    out->n_forks = n_forks;
    return q4_tree_validate(out) ? 0 : -1;
}

/* ============================================================================
 * v2.0 M6: Routing-Aware Lossless MoE-Spec Union Budgeting (B=4..12),
 *          SoloSpec Prediction Carry, & Zero-Weight <think> Limit-Cycle Escape
 *   - 100% pre-verify pruning/fork gating -> 100% lossless bit-exact target verify!
 *   - NEVER mutates q4_dspark_* or q4_tree_build_spine_k8 (legacy unit locks intact).
 * ============================================================================ */

double q4_moe_spec_unique_experts_v5a(uint32_t k) {
    /* Empirical Harmony V5-A unique experts/layer U(K) for K=8/256 MoE (#1216/#1225):
     * K=1: 8.00, K=4: 18.26, K=8: 27.86, K=12: 35.60 (monotone sublinear!). */
    static const double kV5aU[Q4_MOE_SPEC_MAX_B + 1u] = {
        0.00,  /* K=0  */
        8.00,  /* K=1  */
        12.15, /* K=2  */
        15.48, /* K=3  */
        18.26, /* K=4  (measured V5-A) */
        21.05, /* K=5  */
        23.58, /* K=6  */
        25.84, /* K=7  */
        27.86, /* K=8  (measured V5-A) */
        29.98, /* K=9  */
        31.98, /* K=10 */
        33.85, /* K=11 */
        35.60  /* K=12 (measured V5-A) */
    };
    if (k <= Q4_MOE_SPEC_MAX_B) return kV5aU[k];
    double u = kV5aU[Q4_MOE_SPEC_MAX_B] + 1.65 * (double)(k - Q4_MOE_SPEC_MAX_B);
    return (u > 256.0) ? 256.0 : u;
}

void q4_moe_spec_budget_init(q4_moe_spec_budget_t *b, bool is_m1_m3_hmx) {
    if (!b) return;
    memset(b, 0, sizeof(*b));
    for (uint32_t k = 0u; k <= Q4_MOE_SPEC_MAX_B; k++) {
        b->ema_u_by_k[k] = q4_moe_spec_unique_experts_v5a(k);
    }
    b->is_m1_m3_hmx = is_m1_m3_hmx;
}

void q4_moe_spec_budget_record(q4_moe_spec_budget_t *b,
                               uint32_t verify_k,
                               double unique_exp_per_layer,
                               double verify_ms) {
    if (!b || verify_k == 0u || verify_k > Q4_MOE_SPEC_MAX_B) return;
    if (isfinite(unique_exp_per_layer) && unique_exp_per_layer >= 1.0 && unique_exp_per_layer <= 256.0) {
        if (b->n_u_by_k[verify_k] == 0u) {
            b->ema_u_by_k[verify_k] = 0.5 * b->ema_u_by_k[verify_k] + 0.5 * unique_exp_per_layer;
        } else {
            b->ema_u_by_k[verify_k] = 0.8 * b->ema_u_by_k[verify_k] + 0.2 * unique_exp_per_layer;
        }
        b->n_u_by_k[verify_k]++;
    }
    if (isfinite(verify_ms) && verify_ms > 0.0) {
        if (b->n_ver_by_k[verify_k] == 0u) {
            b->ema_ver_ms_by_k[verify_k] = verify_ms;
        } else {
            b->ema_ver_ms_by_k[verify_k] = 0.8 * b->ema_ver_ms_by_k[verify_k] + 0.2 * verify_ms;
        }
        b->n_ver_by_k[verify_k]++;
    }
}

double q4_moe_spec_budget_predict_u(const q4_moe_spec_budget_t *b, uint32_t k) {
    if (!b || k > Q4_MOE_SPEC_MAX_B) return q4_moe_spec_unique_experts_v5a(k);
    return b->ema_u_by_k[k];
}

uint32_t q4_moe_spec_budget_max_k(const q4_moe_spec_budget_t *b,
                                  double cache_hit_pct,
                                  double mem_total_mb,
                                  bool allow_k12) {
    double u_max = Q4_MOE_SPEC_U_MAX_16GB_DEF;
    if (b && b->u_max_override > 0.0) {
        u_max = b->u_max_override;
    } else if (cache_hit_pct > 0.0 && cache_hit_pct < Q4_DF2_ADAPT_CACHE_HIT_MIN_PCT) {
        u_max = Q4_MOE_SPEC_U_MAX_12GB_DEF;
    } else if (mem_total_mb > 0.0 && mem_total_mb < Q4_PREFIX_RAM_MIN_TOTAL_MB) {
        u_max = (cache_hit_pct >= 96.0) ? 24.5 : Q4_MOE_SPEC_U_MAX_12GB_DEF;
    } else if (allow_k12 && b && b->is_m1_m3_hmx && (cache_hit_pct == 0.0 || cache_hit_pct >= 98.0)) {
        u_max = 36.5;
    }

    const uint32_t top_k = allow_k12 ? Q4_MOE_SPEC_MAX_B : 8u;
    for (uint32_t k = top_k; k >= 2u; k--) {
        if (q4_moe_spec_budget_predict_u(b, k) <= u_max) return k;
    }
    return 1u;
}

bool q4_moe_spec_budget_admit_fork(const q4_moe_spec_budget_t *b,
                                   uint32_t cur_k,
                                   float p1,
                                   float p2,
                                   double cache_hit_pct) {
    if (cur_k >= Q4_TREE_MAX_NODES || !isfinite(p1) || !isfinite(p2) || p2 <= 0.0f) return false;
    if (b && b->u_max_override > 0.0 &&
        q4_moe_spec_budget_predict_u(b, cur_k + 1u) > b->u_max_override) {
        return false;
    }
    if (cache_hit_pct > 0.0 && cache_hit_pct < Q4_DF2_ADAPT_CACHE_HIT_MIN_PCT) {
        /* Cold UFS miss regime: require strong runner-up payoff before adding extra MoE union */
        return (p1 < 0.72f && p2 >= 0.28f);
    }
    const double u_cur  = q4_moe_spec_budget_predict_u(b, cur_k);
    const double u_next = q4_moe_spec_budget_predict_u(b, cur_k + 1u);
    const double du     = (u_next > u_cur) ? (u_next - u_cur) : 2.0;
    const double fixed_eq = (b && b->is_m1_m3_hmx) ? 26.0 : 40.0;
    const double cost_frac = du / (u_cur + fixed_eq);
    return ((double)p2 >= cost_frac * 2.5);
}

/* ============================================================================
 * #1689 D6a (tarkh DynamicVerifyGuard Hazard-K* + hyperflare#1241/#1288 UCB):
 *   - Per-position conditional survival h_j = P(acc_j | acc_{1..j-1}) with
 *     32-token half-life + monotonic bounded UCB (prod_{i<=j} ucb_i).
 *   - Occupancy-tagged wall-clock cost ratio c_eff(K) = t(K) / t(0).
 *   - Closed-form K* = argmax_{K in 0..K_max} (1 + sum_{j=1}^K prod_{i=1}^j h_i) / c_eff(K)
 *     with K*=0 pure-AR fallback, periodic K=2 re-probe, & 1.02x AR guard!
 * ============================================================================ */
void q4_hazard_k_guard_init(q4_hazard_k_guard_t *g) {
    if (!g) return;
    memset(g, 0, sizeof(*g));
    for (uint32_t j = 0u; j < Q4_HAZARD_MAX_K; j++) {
        g->s_pos[j] = 1.5; /* Weak Beta(1.5, 0.5) survival prior (mean 0.75) */
        g->n_pos[j] = 2.0;
    }
    static const double kSlopeByOcc[Q4_HAZARD_OCC_BUCKETS] = {
        0.095, /* occ=0: >=95% hit (100%-RAM / hot) */
        0.145, /* occ=1: 85..95% hit */
        0.230, /* occ=2: 70..85% hit */
        0.380  /* occ=3: <70% hit (heavy UFS spill) */
    };
    for (uint32_t o = 0u; o < Q4_HAZARD_OCC_BUCKETS; o++) {
        for (uint32_t k = 0u; k <= Q4_HAZARD_MAX_K; k++) {
            g->t_ms_ema[o][k]  = 1.0 + kSlopeByOcc[o] * (double)k;
            g->t_samples[o][k] = 0u;
        }
    }
    g->ucb_coeff         = 0.35;
    g->ar_guard_min_gain = Q4_HAZARD_AR_GUARD_MIN_GAIN;
    g->reprobe_period    = Q4_HAZARD_REPROBE_PERIOD;
}

uint32_t q4_hazard_k_occ_bucket(double cache_hit_pct) {
    if (cache_hit_pct <= 0.0 || cache_hit_pct >= 95.0) return 0u;
    if (cache_hit_pct >= 85.0) return 1u;
    if (cache_hit_pct >= 70.0) return 2u;
    return 3u;
}

double q4_hazard_k_survival_ucb(const q4_hazard_k_guard_t *g, uint32_t pos_idx) {
    if (!g || pos_idx >= Q4_HAZARD_MAX_K) return 0.0;
    const double n = g->n_pos[pos_idx];
    const double s = g->s_pos[pos_idx];
    double h = (n > 1e-9) ? (s / n) : 0.5;
    if (h < 0.0) h = 0.0;
    if (h > 1.0) h = 1.0;
    const double bonus = g->ucb_coeff * sqrt(log(2.0 + (double)g->total_steps) / (1.0 + n));
    double u = h + bonus;
    if (u < 0.0) u = 0.0;
    if (u > 1.0) u = 1.0;
    return u;
}

double q4_hazard_k_cost_ratio(const q4_hazard_k_guard_t *g, uint32_t occ_bucket, uint32_t k) {
    if (!g || k == 0u) return 1.0;
    if (occ_bucket >= Q4_HAZARD_OCC_BUCKETS) occ_bucket = Q4_HAZARD_OCC_BUCKETS - 1u;
    if (k > Q4_HAZARD_MAX_K) k = Q4_HAZARD_MAX_K;
    const double t0 = (g->t_ms_ema[occ_bucket][0] > 1e-6) ? g->t_ms_ema[occ_bucket][0] : 1.0;
    /* Enforce monotonic occupancy-clamped cost c_eff(k) >= c_eff(k-1) >= 1.0 */
    double c_mon = 1.0;
    for (uint32_t j = 1u; j <= k; j++) {
        double cj = g->t_ms_ema[occ_bucket][j] / t0;
        if (!isfinite(cj) || cj < c_mon) cj = c_mon;
        c_mon = cj;
    }
    return c_mon;
}

uint32_t q4_hazard_k_guard_choose_draft_n(q4_hazard_k_guard_t *g,
                                          uint32_t occ_bucket,
                                          uint32_t k_max,
                                          uint32_t rem_tokens,
                                          uint32_t ctx_rem,
                                          uint32_t df_ctx_rem,
                                          bool *out_is_reprobe) {
    if (out_is_reprobe) *out_is_reprobe = false;
    if (!g || rem_tokens <= 1u || k_max == 0u) return 0u;
    if (occ_bucket >= Q4_HAZARD_OCC_BUCKETS) occ_bucket = Q4_HAZARD_OCC_BUCKETS - 1u;

    uint32_t eff_max = k_max;
    if (eff_max > Q4_HAZARD_MAX_K) eff_max = Q4_HAZARD_MAX_K;
    if (eff_max >= rem_tokens) eff_max = rem_tokens - 1u;
    if (ctx_rem > 0u && eff_max >= ctx_rem) eff_max = (ctx_rem > 1u) ? (ctx_rem - 1u) : 0u;
    if (df_ctx_rem > 0u && eff_max > df_ctx_rem) eff_max = df_ctx_rem;
    if (eff_max == 0u) return 0u;

    /* Closed-form Hazard-K*: maximize (1 + sum_{j=1}^K prod_{i=0}^{j-1} ucb_i) / c_eff(K).
     * Monotonic bounded UCB guarantees S_ucb(j) = prod_{i<j} ucb_i is strictly non-increasing! */
    uint32_t best_k   = 0u;
    double   best_ev  = 1.0; /* EV(0) = 1.0 / 1.0 */
    double   prod_ucb = 1.0;
    double   exp_acc  = 0.0;
    const double min_gain = (g->ar_guard_min_gain > 1.0) ? g->ar_guard_min_gain : Q4_HAZARD_AR_GUARD_MIN_GAIN;

    for (uint32_t k = 1u; k <= eff_max; k++) {
        prod_ucb *= q4_hazard_k_survival_ucb(g, k - 1u);
        exp_acc  += prod_ucb;
        const double c_eff = q4_hazard_k_cost_ratio(g, occ_bucket, k);
        const double ev    = (1.0 + exp_acc) / c_eff;
        if (ev >= min_gain && ev > best_ev) {
            best_ev = ev;
            best_k  = k;
        }
    }

    if (best_k == 0u) {
        g->in_ar_fallback = true;
        g->ar_steps_since_probe++;
        const uint32_t per = g->reprobe_period ? g->reprobe_period : Q4_HAZARD_REPROBE_PERIOD;
        if (g->ar_steps_since_probe >= per) {
            g->ar_steps_since_probe = 0u;
            g->reprobe_steps++;
            uint32_t pk = (Q4_HAZARD_REPROBE_K <= eff_max) ? Q4_HAZARD_REPROBE_K : eff_max;
            g->last_chosen_k = pk;
            g->k_hist[pk]++;
            if (out_is_reprobe) *out_is_reprobe = true;
            return pk;
        }
        g->ar_fallback_steps++;
        g->last_chosen_k = 0u;
        g->k_hist[0]++;
        return 0u;
    }

    g->in_ar_fallback       = false;
    g->ar_steps_since_probe = 0u;
    g->last_chosen_k        = best_k;
    g->k_hist[best_k]++;
    return best_k;
}

void q4_hazard_k_guard_record(q4_hazard_k_guard_t *g,
                              uint32_t occ_bucket,
                              uint32_t actual_dn,
                              uint32_t accepted,
                              double step_ms) {
    if (!g) return;
    if (occ_bucket >= Q4_HAZARD_OCC_BUCKETS) occ_bucket = Q4_HAZARD_OCC_BUCKETS - 1u;
    if (actual_dn > Q4_HAZARD_MAX_K) actual_dn = Q4_HAZARD_MAX_K;
    if (accepted > actual_dn) accepted = actual_dn;

    /* Fast 32-token half-life exponential decay over conditional survival posteriors */
    const double emit_toks = (double)(1u + accepted);
    const double gamma     = pow(0.5, emit_toks / Q4_HAZARD_HALF_LIFE_TOKS);
    for (uint32_t j = 0u; j < Q4_HAZARD_MAX_K; j++) {
        g->s_pos[j] *= gamma;
        g->n_pos[j] *= gamma;
    }
    if (actual_dn > 0u) {
        for (uint32_t j = 0u; j < accepted; j++) {
            g->s_pos[j] += 1.0;
            g->n_pos[j] += 1.0;
        }
        if (accepted < actual_dn) {
            g->n_pos[accepted] += 1.0;
        }
    }

    if (isfinite(step_ms) && step_ms > 0.0) {
        const uint32_t k_idx = actual_dn;
        if (g->t_samples[occ_bucket][k_idx] == 0u) {
            if (k_idx == 0u) {
                /* Anchor unmeasured k>0 priors to the first live t(0) wall-clock scale */
                const double old_t0 = (g->t_ms_ema[occ_bucket][0] > 1e-6) ? g->t_ms_ema[occ_bucket][0] : 1.0;
                const double scale  = step_ms / old_t0;
                g->t_ms_ema[occ_bucket][0] = step_ms;
                for (uint32_t k = 1u; k <= Q4_HAZARD_MAX_K; k++) {
                    if (g->t_samples[occ_bucket][k] == 0u) {
                        g->t_ms_ema[occ_bucket][k] *= scale;
                    }
                }
            } else {
                g->t_ms_ema[occ_bucket][k_idx] = step_ms;
            }
        } else {
            g->t_ms_ema[occ_bucket][k_idx] = 0.75 * g->t_ms_ema[occ_bucket][k_idx] + 0.25 * step_ms;
        }
        g->t_samples[occ_bucket][k_idx]++;
    }
    g->total_steps++;
}

/* ============================================================================
 * #1689 D5 (Aldrise#11 Q4_SAM_FULL_REBOUND + MobiInfer#382 EV Preemption Gate
 *           + K=12..16 Copy-Ahead / Seamless Chunked K=8 Verify Planner)
 * ============================================================================ */
void q4_sam_rebound_init(q4_sam_rebound_t *r, uint32_t min_width, uint32_t full_width) {
    if (!r) return;
    memset(r, 0, sizeof(*r));
    if (min_width == 0u) min_width = 2u;
    if (full_width < min_width) full_width = min_width;
    if (full_width > Q4_SAM_COPY_AHEAD_MAX_K) full_width = Q4_SAM_COPY_AHEAD_MAX_K;
    r->min_width  = min_width;
    r->full_width = full_width;
    r->cur_width  = full_width;
}

uint32_t q4_sam_rebound_width(const q4_sam_rebound_t *r) {
    if (!r) return 4u;
    return (r->cur_width >= r->min_width) ? r->cur_width : r->min_width;
}

void q4_sam_rebound_record(q4_sam_rebound_t *r, uint32_t proposed, uint32_t accepted) {
    if (!r || proposed == 0u) return;
    if (accepted >= proposed) {
        /* Aldrise#11 Q4_SAM_FULL_REBOUND: immediate jump straight back to full draft width! */
        if (r->cur_width < r->full_width) r->full_rebounds++;
        r->cur_width      = r->full_width;
        r->consec_rejects = 0u;
        r->cooldown_rem   = 0u;
    } else if (accepted > 0u) {
        r->consec_rejects = 0u;
        if (r->cooldown_rem > 0u) r->cooldown_rem--;
        uint32_t next = accepted + 2u;
        if (next < r->min_width)  next = r->min_width;
        if (next > r->full_width) next = r->full_width;
        if (next > r->cur_width)  r->cur_width = next;
    } else {
        r->consec_rejects++;
        uint32_t halved = r->cur_width >> 1u;
        if (halved < r->min_width) halved = r->min_width;
        r->cur_width = halved;
        if (r->consec_rejects >= 2u) r->cooldown_rem = 4u;
    }
}

void q4_sam_ev_gate_init(q4_sam_ev_gate_t *g) {
    if (!g) return;
    memset(g, 0, sizeof(*g));
    g->ema_sam_al      = 4.0;
    g->ema_sam_step_ms = 24.0;
    g->ema_df2_al      = 3.0;
    g->ema_df2_step_ms = 34.0; /* Includes neural DFlash2 draft overhead */
}

void q4_sam_ev_gate_record_sam(q4_sam_ev_gate_t *g, uint32_t accepted, double step_ms) {
    if (!g) return;
    if (g->n_sam == 0u) {
        g->ema_sam_al = (double)accepted;
        if (isfinite(step_ms) && step_ms > 0.05) g->ema_sam_step_ms = step_ms;
    } else {
        g->ema_sam_al = 0.70 * g->ema_sam_al + 0.30 * (double)accepted;
        if (isfinite(step_ms) && step_ms > 0.05) {
            g->ema_sam_step_ms = 0.75 * g->ema_sam_step_ms + 0.25 * step_ms;
        }
    }
    g->n_sam++;
}

void q4_sam_ev_gate_record_df2(q4_sam_ev_gate_t *g, uint32_t accepted, double step_ms) {
    if (!g) return;
    if (g->n_df2 == 0u) {
        g->ema_df2_al = (double)accepted;
        if (isfinite(step_ms) && step_ms > 0.05) g->ema_df2_step_ms = step_ms;
    } else {
        g->ema_df2_al = 0.75 * g->ema_df2_al + 0.25 * (double)accepted;
        if (isfinite(step_ms) && step_ms > 0.05) {
            g->ema_df2_step_ms = 0.75 * g->ema_df2_step_ms + 0.25 * step_ms;
        }
    }
    g->n_df2++;
}

bool q4_sam_ev_gate_should_preempt(q4_sam_ev_gate_t *g,
                                   uint32_t match_len,
                                   uint32_t sam_draft_k,
                                   double *out_rel_tps_sam,
                                   double *out_rel_tps_df2) {
    if (out_rel_tps_sam) *out_rel_tps_sam = 0.0;
    if (out_rel_tps_df2) *out_rel_tps_df2 = 0.0;
    if (!g || sam_draft_k == 0u) return false;

    /* Empirical acceptance probability scales smoothly with suffix match length (>= 8 -> high copy confidence) */
    const double conf       = (match_len >= 12u) ? 0.92 : ((match_len >= 8u) ? 0.78 : 0.45);
    const double proj_al    = (g->n_sam >= 2u)
                            ? (0.50 * g->ema_sam_al + 0.50 * (conf * (double)sam_draft_k))
                            : (conf * (double)sam_draft_k);
    const double sam_ms     = (g->ema_sam_step_ms > 0.05) ? g->ema_sam_step_ms : 24.0;
    const double df2_ms     = (g->ema_df2_step_ms > 0.05) ? g->ema_df2_step_ms : 34.0;
    const double rel_sam    = (1.0 + proj_al) / sam_ms;
    const double rel_df2    = (1.0 + g->ema_df2_al) / df2_ms;

    if (out_rel_tps_sam) *out_rel_tps_sam = rel_sam;
    if (out_rel_tps_df2) *out_rel_tps_df2 = rel_df2;
    if (rel_sam > rel_df2) {
        g->sam_preemptions++;
        return true;
    }
    g->df2_retained++;
    return false;
}

void q4_sam_plan_copy_ahead(float temperature,
                            uint32_t match_len,
                            uint32_t avail_continuation,
                            uint32_t rem_tokens,
                            uint32_t dsp_max_verify_k,
                            q4_sam_copy_plan_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (avail_continuation == 0u || rem_tokens <= 1u) return;

    const uint32_t max_rem_draft = rem_tokens - 1u;
    const bool unlock_wide = (temperature <= 0.0f && match_len >= Q4_SAM_COPY_AHEAD_MIN_LEN);
    const uint32_t cap_k   = unlock_wide ? Q4_SAM_COPY_AHEAD_MAX_K : (Q4_MAX_DRAFT_K - 1u);
    uint32_t total = avail_continuation;
    if (total > cap_k) total = cap_k;
    if (total > max_rem_draft) total = max_rem_draft;
    if (total == 0u) return;

    const uint32_t max_wave_draft = (dsp_max_verify_k >= 2u) ? (dsp_max_verify_k - 1u) : (Q4_MAX_DRAFT_K - 1u);
    out->total_draft_k   = total;
    out->used_copy_ahead = unlock_wide && (total >= Q4_SAM_COPY_AHEAD_MIN_LEN);
    uint32_t left = total;
    while (left > 0u && out->n_chunks < 4u) {
        uint32_t w = (left <= max_wave_draft) ? left : max_wave_draft;
        out->chunk_k[out->n_chunks++] = w;
        left -= w;
    }
}

void q4_pred_carry_init(q4_pred_carry_t *pc) {
    if (!pc) return;
    memset(pc, 0, sizeof(*pc));
    pc->ema_accept_rate        = 0.65;
    pc->ema_fork_rescue_rate   = 0.25;
    pc->last_rejected_target   = -1;
    pc->last_rejected_runnerup = -1;
}

void q4_pred_carry_record(q4_pred_carry_t *pc,
                          uint32_t proposed,
                          uint32_t accepted,
                          bool took_fork,
                          bool had_fork_opportunity,
                          int32_t rejected_target_tok,
                          int32_t runner_up_tok) {
    if (!pc || proposed == 0u) return;
    const double rate = (accepted > proposed) ? 1.0 : ((double)accepted / (double)proposed);
    pc->ema_accept_rate = 0.75 * pc->ema_accept_rate + 0.25 * rate;
    if (accepted >= 3u) {
        pc->consec_high_accept++;
        pc->consec_low_accept = 0u;
    } else if (accepted == 0u) {
        pc->consec_low_accept++;
        pc->consec_high_accept = 0u;
    } else {
        pc->consec_high_accept = 0u;
        pc->consec_low_accept  = 0u;
    }
    const bool runner_hit = (rejected_target_tok >= 0 && runner_up_tok >= 0 &&
                             rejected_target_tok == runner_up_tok);
    if (took_fork) pc->fork_rescues++;
    if (runner_hit) pc->runnerup_matches++;
    if (had_fork_opportunity || took_fork) {
        const double rescue = (took_fork || runner_hit) ? 1.0 : 0.0;
        pc->ema_fork_rescue_rate = 0.80 * pc->ema_fork_rescue_rate + 0.20 * rescue;
    }
    pc->last_rejected_target   = rejected_target_tok;
    pc->last_rejected_runnerup = runner_up_tok;
    pc->total_steps++;
}

void q4_pred_carry_fork_policy(const q4_pred_carry_t *pc,
                               bool in_think,
                               float *out_p1_max,
                               float *out_p2_min,
                               uint32_t *out_max_forks) {
    float    p1_max    = Q4_TREE_FORK_P1_MAX;
    float    p2_min    = Q4_TREE_FORK_P2_MIN;
    uint32_t max_forks = Q4_TREE_MAX_FORKS;
    if (pc && pc->total_steps >= 2u) {
        if (pc->ema_fork_rescue_rate >= 0.30 || (in_think && pc->ema_accept_rate < 0.70)) {
            p1_max    = 0.90f;
            p2_min    = 0.10f;
            max_forks = 2u;
        } else if (pc->consec_high_accept >= 3u && pc->ema_accept_rate >= 0.88 &&
                   pc->ema_fork_rescue_rate < 0.15) {
            p1_max    = 0.72f;
            p2_min    = 0.18f;
            max_forks = 1u;
        } else if (pc->consec_low_accept >= 2u) {
            p1_max    = 0.80f;
            p2_min    = 0.15f;
            max_forks = 1u;
        }
    }
    if (out_p1_max)    *out_p1_max    = p1_max;
    if (out_p2_min)    *out_p2_min    = p2_min;
    if (out_max_forks) *out_max_forks = max_forks;
}

int q4_tree_build_spine_budgeted(uint32_t anchor_tok,
                                 const uint32_t tok1[7],
                                 const uint32_t tok2[7],
                                 const float p1[7],
                                 const float p2[7],
                                 uint32_t max_nodes,
                                 q4_moe_spec_budget_t *budget,
                                 const q4_pred_carry_t *carry,
                                 double cache_hit_pct,
                                 bool in_think,
                                 q4_spec_tree_t *out) {
    if (!tok1 || !out) return -1;
    memset(out, 0, sizeof(*out));
    for (uint32_t i = 0u; i < Q4_TREE_MAX_NODES; i++) {
        out->slot_idx[i] = 0xFFu;
    }
    if (max_nodes < 1u) return -1;
    if (max_nodes > Q4_TREE_MAX_NODES) max_nodes = Q4_TREE_MAX_NODES;

    out->tokens[0]        = (int32_t)anchor_tok;
    out->parent_idx[0]    = 0xFFu;
    out->depth[0]         = 0u;
    out->is_fork_child[0] = 0u;
    out->slot_idx[0]      = 0xFFu;
    if (max_nodes == 1u) {
        out->k_nodes = 1u;
        out->n_forks = 0u;
        return 0;
    }

    float    p1_max    = Q4_TREE_FORK_P1_MAX;
    float    p2_min    = Q4_TREE_FORK_P2_MIN;
    uint32_t max_forks = Q4_TREE_MAX_FORKS;
    q4_pred_carry_fork_policy(carry, in_think, &p1_max, &p2_min, &max_forks);

    bool     fork_at[7] = { false, false, false, false, false, false, false };
    uint32_t n_forks    = 0u;

    if (tok2 && p1 && p2 && max_nodes >= 3u && max_forks > 0u) {
        uint32_t cand_slots[7];
        float    cand_score[7];
        uint32_t n_cand = 0u;
        for (uint32_t d = 0u; d < 7u; d++) {
            if (d + 2u > max_nodes) break;
            if (!isfinite(p1[d]) || !isfinite(p2[d])) continue;
            if (tok2[d] == tok1[d]) continue;
            if (p1[d] < p1_max && p2[d] >= p2_min) {
                cand_slots[n_cand] = d;
                cand_score[n_cand] = p2[d] * (1.0f - p1[d]);
                n_cand++;
            }
        }
        /* Pick top-scoring candidate fork slots gated by MoE-Spec union ROI */
        for (uint32_t f = 0u; f < max_forks && f < n_cand; f++) {
            uint32_t best_ci = f;
            for (uint32_t ci = f + 1u; ci < n_cand; ci++) {
                if (cand_score[ci] > cand_score[best_ci] ||
                    (cand_score[ci] == cand_score[best_ci] && cand_slots[ci] < cand_slots[best_ci])) {
                    best_ci = ci;
                }
            }
            if (best_ci != f) {
                uint32_t ts = cand_slots[f]; cand_slots[f] = cand_slots[best_ci]; cand_slots[best_ci] = ts;
                float    sc = cand_score[f]; cand_score[f] = cand_score[best_ci]; cand_score[best_ci] = sc;
            }
            const uint32_t sd = cand_slots[f];
            const uint32_t cur_k = (max_nodes > 1u) ? (max_nodes - 1u) : 1u;
            if (!q4_moe_spec_budget_admit_fork(budget, cur_k, p1[sd], p2[sd], cache_hit_pct)) {
                if (budget) budget->budget_fork_skips++;
                continue;
            }
            uint32_t cand_spine = max_nodes - 1u - (n_forks + 1u);
            if (sd >= cand_spine) continue;
            fork_at[sd] = true;
            n_forks++;
        }
        /* Ensure every kept fork slot stays strictly within final spine_len */
        uint32_t spine_cap = max_nodes - 1u - n_forks;
        for (uint32_t d = spine_cap; d < 7u; d++) {
            if (fork_at[d]) {
                fork_at[d] = false;
                n_forks--;
            }
        }
    }

    const uint32_t spine_len = max_nodes - 1u - n_forks;
    uint32_t idx = 1u;
    for (uint32_t d = 0u; d < spine_len; d++) {
        out->tokens[idx]        = (int32_t)tok1[d];
        out->parent_idx[idx]    = (uint8_t)d;
        out->depth[idx]         = (uint8_t)(d + 1u);
        out->is_fork_child[idx] = 0u;
        out->slot_idx[idx]      = (uint8_t)d;
        idx++;
    }
    for (int d = (int)spine_len - 1; d >= 0; d--) {
        if (!fork_at[d]) continue;
        out->tokens[idx]        = (int32_t)tok2[d];
        out->parent_idx[idx]    = (uint8_t)d;
        out->depth[idx]         = (uint8_t)(d + 1);
        out->is_fork_child[idx] = 1u;
        out->slot_idx[idx]      = (uint8_t)d;
        idx++;
    }
    out->k_nodes = idx;
    out->n_forks = n_forks;
    return q4_tree_validate(out) ? 0 : -1;
}

bool q4_think_loop_escape_triggered(const int32_t *think_toks, size_t n_think) {
    if (!think_toks || n_think < 12u) return false;
    /* Rule 1: >= 3 consecutive repeats of any 4..32-token period span at tail */
    const size_t max_p = (n_think / 3u < 32u) ? (n_think / 3u) : 32u;
    for (size_t p = 4u; p <= max_p; p++) {
        const int32_t *a = think_toks + n_think - p;
        const int32_t *b = think_toks + n_think - 2u * p;
        const int32_t *c = think_toks + n_think - 3u * p;
        if (memcmp(a, b, p * sizeof(int32_t)) == 0 &&
            memcmp(a, c, p * sizeof(int32_t)) == 0) {
            return true;
        }
    }
    /* Rule 2 (#1222): Exact non-overlapping 32-gram repeat anywhere within trailing 256 think tokens */
    if (n_think >= 64u) {
        const size_t gram = 32u;
        const size_t win_start = (n_think > 256u) ? (n_think - 256u) : 0u;
        const int32_t *tail = think_toks + (n_think - gram);
        const size_t limit = n_think - 2u * gram;
        for (size_t j = win_start; j <= limit; j++) {
            if (think_toks[j] == tail[0] &&
                think_toks[j + gram - 1u] == tail[gram - 1u] &&
                memcmp(think_toks + j, tail, gram * sizeof(int32_t)) == 0) {
                return true;
            }
        }
    }
    return false;
}

static bool spec_id_in_list(int32_t tid, const int32_t *ids, size_t n_ids) {
    if (!ids || tid < 0) return false;
    for (size_t i = 0u; i < n_ids; i++) {
        if (ids[i] >= 0 && ids[i] == tid) return true;
    }
    return false;
}

static bool spec_is_think_banned_tok(const q4_tokenizer_t *tok,
                                     int32_t tid,
                                     bool ignore_eos,
                                     int32_t tool_open_id,
                                     int32_t tool_close_id) {
    if (!ignore_eos && tok && q4_tok_is_stop(tok, tid)) return true;
    if (tool_open_id >= 0 && tid == tool_open_id) return true;
    if (tool_close_id >= 0 && tid == tool_close_id) return true;
    return false;
}

int q4_tree_extract_winning_path_ex2(const q4_spec_tree_t *tree,
                                     const int32_t *target_argmax,
                                     uint32_t max_draft_accept,
                                     bool in_think,
                                     bool think_eos_ban,
                                     int32_t think_close_id,
                                     const int32_t *think_ban_ids,
                                     size_t n_think_ban,
                                     q4_tree_is_stop_fn is_stop_fn,
                                     void *is_stop_user,
                                     q4_tree_win_path_t *out) {
    if (!tree || !target_argmax || !out || !q4_tree_validate_general(tree)) return -1;
    memset(out, 0, sizeof(*out));
    out->win_path[0] = 0u;
    out->n_keep      = 1u;
    out->n_accepted  = 0u;

    bool cur_in_think = in_think;
    uint32_t curr = 0u;
    while (out->n_accepted < max_draft_accept) {
        int32_t pred = target_argmax[curr];
        if (cur_in_think && think_eos_ban && think_close_id >= 0 &&
            ((is_stop_fn && is_stop_fn(is_stop_user, pred)) ||
             spec_id_in_list(pred, think_ban_ids, n_think_ban))) {
            pred = think_close_id;
        }
        uint32_t matched = Q4_TREE_MAX_NODES;
        for (uint32_t c = curr + 1u; c < tree->k_nodes; c++) {
            if (tree->parent_idx[c] == (uint8_t)curr && tree->tokens[c] == pred) {
                matched = c;
                break;
            }
        }
        if (matched >= tree->k_nodes) {
            out->next_tok = pred;
            return 0;
        }
        out->win_path[out->n_keep++]          = (uint8_t)matched;
        out->accepted_toks[out->n_accepted++] = tree->tokens[matched];
        if (tree->is_fork_child[matched]) out->took_fork = true;
        if (think_close_id >= 0 && tree->tokens[matched] == think_close_id) {
            cur_in_think = false;
        }
        if (is_stop_fn && is_stop_fn(is_stop_user, tree->tokens[matched])) {
            out->hit_eos  = true;
            out->next_tok = tree->tokens[matched];
            return 0;
        }
        curr = matched;
    }
    int32_t bonus = target_argmax[curr];
    if (cur_in_think && think_eos_ban && think_close_id >= 0 &&
        ((is_stop_fn && is_stop_fn(is_stop_user, bonus)) ||
         spec_id_in_list(bonus, think_ban_ids, n_think_ban))) {
        bonus = think_close_id;
    }
    out->next_tok = bonus;
    return 0;
}

int q4_tree_extract_winning_path_ex(const q4_spec_tree_t *tree,
                                    const int32_t *target_argmax,
                                    uint32_t max_draft_accept,
                                    bool in_think,
                                    bool think_eos_ban,
                                    int32_t think_close_id,
                                    q4_tree_is_stop_fn is_stop_fn,
                                    void *is_stop_user,
                                    q4_tree_win_path_t *out) {
    return q4_tree_extract_winning_path_ex2(tree, target_argmax, max_draft_accept,
                                            in_think, think_eos_ban, think_close_id,
                                            NULL, 0u, is_stop_fn, is_stop_user, out);
}

int q4_tree_extract_winning_path(const q4_spec_tree_t *tree,
                                 const int32_t *target_argmax,
                                 uint32_t max_draft_accept,
                                 q4_tree_is_stop_fn is_stop_fn,
                                 void *is_stop_user,
                                 q4_tree_win_path_t *out) {
    return q4_tree_extract_winning_path_ex(tree, target_argmax, max_draft_accept,
                                           false, false, -1,
                                           is_stop_fn, is_stop_user, out);
}

static bool tree_tok_is_stop_cb(void *user, int32_t token_id) {
    return q4_tok_is_stop((const q4_tokenizer_t *)user, token_id);
}

static void populate_timings(q4_engine_t *eng,
                             q4_turn_timings_t *tm,
                             uint32_t n_prompt,
                             double prompt_s,
                             uint32_t n_gen,
                             double gen_s,
                             uint64_t prefill_miss_wait_ns,
                             q4_spec_mode_t active_mode,
                             uint64_t spec_steps,
                             uint64_t spec_proposed,
                             uint64_t spec_accepted,
                             bool read_sys) {
    const q4_hw_info_t *hw = q4_engine_hw_info(eng);
    tm->prompt_tokens = n_prompt;
    tm->prompt_s      = prompt_s;
    tm->read_tok_s    = (prompt_s > 1e-9 && n_prompt > 0) ? ((double)n_prompt / prompt_s) : 0.0;
    tm->gen_tokens    = n_gen;
    tm->gen_s         = gen_s;
    tm->write_tok_s   = (gen_s > 1e-9 && n_gen > 0) ? ((double)n_gen / gen_s) : 0.0;

    snprintf(tm->spec_mode, sizeof(tm->spec_mode), "%s", q4_spec_to_str(active_mode));
    tm->spec_steps      = spec_steps;
    tm->spec_proposed   = spec_proposed;
    tm->spec_accepted   = spec_accepted;
    tm->spec_accept_pct = (spec_proposed > 0) ? (100.0 * (double)spec_accepted / (double)spec_proposed) : 0.0;
    tm->spec_al         = (spec_steps > 0)
                        ? ((double)(spec_steps + spec_accepted) / (double)spec_steps)
                        : 1.0;

    q4_expert_cache_t *ec = q4_engine_ecache(eng);
    if (ec) {
        q4_expert_cache_stats_t ecs;
        q4_ecache_get_stats(ec, &ecs);
        tm->cache_hit_pct     = ecs.turn_hit_rate_pct;
        tm->t1_hit_pct        = ecs.t1_hit_rate_pct;
        tm->t2_hit_pct        = ecs.t2_hit_rate_pct;
        tm->cache_hits        = ecs.turn_hits;
        tm->t1_hits           = ecs.turn_t1_hits;
        tm->t2_hits           = ecs.turn_t2_hits;
        tm->cache_misses      = ecs.turn_misses;
        tm->cache_slots_used  = ecs.used_slots;
        tm->cache_slots_total = ecs.total_slots;
        tm->t2_slots_used     = ecs.t2_used_slots;
        tm->t2_slots_total    = ecs.t2_total_slots;
        /* #195 fix: exclude prefill UFS miss wait from decode zero_miss_tok_s! */
        uint64_t dec_miss_ns = (ecs.turn_miss_wait_ns > prefill_miss_wait_ns)
                             ? (ecs.turn_miss_wait_ns - prefill_miss_wait_ns) : 0ULL;
        tm->miss_stall_s      = (double)dec_miss_ns * 1e-9;
        tm->zero_miss_tok_s   = q4_ecache_zero_miss_tps(n_gen, gen_s, dec_miss_ns);
        tm->expert_ufs_mb     = (double)ecs.ufs_bytes_read / (1024.0 * 1024.0);
    } else {
        tm->cache_hit_pct   = 100.0;
        tm->t1_hit_pct      = 100.0;
        tm->t2_hit_pct      = 0.0;
        tm->miss_stall_s    = 0.0;
        tm->zero_miss_tok_s = tm->write_tok_s;
    }

    q4_engram_ctx_t *eg = q4_engine_engram(eng);
    if (eg) {
        q4_engram_stats_t egs;
        q4_engram_get_stats(eg, &egs);
        tm->engram_ram_mb   = egs.cache_ram_mb; /* 0.0 when --engram-cache-mb 0 (strict 0-RAM) */
        tm->engram_o_direct = egs.o_direct_active;
        tm->engram_ufs_mb   = (double)egs.ufs_bytes_read / (1024.0 * 1024.0);
    } else {
        tm->engram_ram_mb   = 0.0;
        tm->engram_o_direct = true;
    }

    if (hw) {
        tm->dma_buf_mb    = (double)hw->dma_buf_total_bytes / (1024.0 * 1024.0);
        tm->dma_buf_t1_mb = (double)hw->dma_buf_t1_bytes / (1024.0 * 1024.0);
        tm->dma_buf_t2_mb = (double)hw->dma_buf_t2_bytes / (1024.0 * 1024.0);
        tm->rpcmem_mb     = (double)hw->rpcmem_total_bytes / (1024.0 * 1024.0);
        tm->vtcm_mb       = (double)hw->vtcm_bytes / (1024.0 * 1024.0);
        snprintf(tm->quant_profile, sizeof(tm->quant_profile), "%s", hw->quant_profile);
        snprintf(tm->kv_fmt, sizeof(tm->kv_fmt), "%s", q4_kv_fmt_to_str(hw->kv_format));
        tm->moe_top_k    = hw->moe_top_k ? hw->moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
        tm->moe_norm_cal = hw->moe_norm_cal;
    }

    {
        q4_loop_mode_t lm = q4_engine_get_loop_mode(eng);
        uint64_t l_passes = 0ULL, l_p1 = 0ULL, l_p2 = 0ULL, l_toks = 0ULL;
        q4_engine_get_loop_turn_stats(eng, &l_passes, &l_p1, &l_p2, &l_toks);
        snprintf(tm->loop_mode, sizeof(tm->loop_mode), "%s", q4_loop_mode_to_str(lm));
        tm->loop_passes_total = l_passes;
        tm->loop_tokens_total = l_toks;
        tm->loop_mean_t       = (l_toks > 0ULL) ? ((double)l_passes / (double)l_toks) : 1.0;
        tm->loop_p1_pct       = (l_toks > 0ULL) ? (100.0 * (double)l_p1 / (double)l_toks) : 0.0;
    }

    {
        q4_two_pass_stats_t tps;
        q4_engine_get_two_pass_stats(eng, &tps);
        tm->two_pass_super_chunks = tps.two_pass_super_chunks;
        tm->two_pass_dma_buf_mib  = tps.two_pass_dma_buf_mib;
        tm->moe_avg_m_per_expert  = tps.moe_avg_m_per_expert;
    }

    if (read_sys) {
        q4_sys_info_t si;
        q4_read_sys_info(&si);
        tm->vm_rss_mb    = si.vm_rss_mb;
        tm->mem_avail_mb = si.mem_avail_mb;
        tm->thermal_c    = si.thermal_c;
    }
}

static bool tail_matches_stop(const char *tail, size_t tail_len,
                              const char *const *stops, int n_stops) {
    for (int i = 0; i < n_stops; i++) {
        if (!stops[i] || !stops[i][0]) continue;
        size_t sl = strlen(stops[i]);
        if (sl <= tail_len && memcmp(tail + tail_len - sl, stops[i], sl) == 0) {
            return true;
        }
    }
    return false;
}

static bool spec_text_ends_sentence(const char *s, size_t n) {
    if (!s || n == 0u) return false;
    while (n > 0u && (s[n - 1u] == ' ' || s[n - 1u] == '\t' || s[n - 1u] == '\r')) n--;
    if (n == 0u) return false;
    const char c = s[n - 1u];
    return (c == '.' || c == '!' || c == '?' || c == '\n');
}

static void spec_apply_think_controls(float *row, size_t vocab,
                                      bool in_think, bool think_eos_ban,
                                      const int32_t *eos_ids, size_t n_eos,
                                      int32_t think_close_id,
                                      uint32_t think_toks,
                                      int32_t thinking_budget,
                                      uint32_t soft_win,
                                      bool at_sentence_end) {
    if (!row || !in_think) return;
    if (think_eos_ban) {
        q4_sampler_apply_think_eos_ban(row, vocab, true, true, eos_ids, n_eos);
    }
    if (thinking_budget > 0 && think_close_id >= 0 && (size_t)think_close_id < vocab) {
        (void)q4_sampler_apply_think_soft_landing(
            row, vocab, think_close_id, think_toks,
            (uint32_t)thinking_budget, soft_win, at_sentence_end);
    }
}

typedef struct pc_import_ctx {
    q4_engine_t   *eng;
    const int32_t *prompt_ids;
    uint32_t       n_prompt;
    q4_rng_t      *rng;
    bool           warn_df2;
    uint64_t       sync_ns;
} pc_import_ctx_t;

static int pc_import_visit_cb(void *user,
                              const q4_prefix_state_t *st,
                              uint32_t matched_len,
                              uint8_t anchor_kind,
                              bool from_ram) {
    (void)anchor_kind;
    (void)from_ram;
    pc_import_ctx_t *ctx = (pc_import_ctx_t *)user;
    if (!ctx || !ctx->eng || !st || matched_len >= ctx->n_prompt) return -1;
    uint64_t ts0 = q4_now_ns();
    int rc = q4_engine_import_state(ctx->eng, st);
    ctx->sync_ns = q4_now_ns() - ts0;
    if (rc != 0) return -1;
    if (ctx->prompt_ids && matched_len > 0u) {
        q4_engine_sync_live_hist(ctx->eng, ctx->prompt_ids, matched_len);
    }
    if (st->has_rng && ctx->rng) {
        memcpy(ctx->rng->s, st->rng_state, sizeof(ctx->rng->s)); /* B11 */
    }
    if (ctx->warn_df2 && st->df_ctx_len == 0u && matched_len > 0u) {
        fprintf(stderr,
                "[q4-npu] WARN: prefix_cache hit (pos=%u) has df_ctx_len=0; "
                "DFlash2 skips uncached prefix taps until new tokens ingest\n",
                matched_len);
    }
    return 0;
}

/* #743: Select DFlash2 draft_n (1..7) honoring --draft-tree / --draft-adaptive precedence over
 * legacy --draft-n 3 (fixed K=4 default from older command templates). Explicit --draft-n > 0
 * with != 3 still acts as an upper ceiling under --draft-adaptive / --draft-tree, and as exact
 * draft_n when neither is active. */
uint32_t q4_spec_choose_df2_draft_n(const q4_gen_params_t *gp,
                                    bool tree_cap_ok,
                                    const q4_df2_adapt_k_t *df2_adapt,
                                    uint32_t rem_toks,
                                    uint32_t ctx_rem,
                                    double ema_acc,
                                    double cur_hit_pct,
                                    uint32_t default_dn) {
    if (!gp) return default_dn;
    uint32_t dn = default_dn;
    if (tree_cap_ok) {
        dn = 7u;
        if (gp->draft_n > 0 && gp->draft_n != 3 && (uint32_t)gp->draft_n < dn) {
            dn = (uint32_t)gp->draft_n;
        }
    } else if (gp->draft_adaptive) {
        dn = q4_df2_adapt_k_choose_draft_n(df2_adapt, rem_toks, ctx_rem, Q4_DF_RING_SIZE);
        /* #864 / #841 Lever #1: Cap effective draft K <= 4 (draft_n <= 3) while MoE
         * cache_hit_pct < 85% after warmup cycles so cold / 12 GB runs never double
         * UFS expert misses at K=6/K=8 (cur_hit_pct <= 0.0 -> RAM-resident/unmeasured). */
        if (df2_adapt &&
            (df2_adapt->k4_cycles + df2_adapt->k6_cycles + df2_adapt->k8_cycles) >= Q4_DF2_ADAPT_CACHE_WARMUP_STEPS &&
            cur_hit_pct > 0.0 && cur_hit_pct < Q4_DF2_ADAPT_CACHE_HIT_MIN_PCT &&
            dn > 3u) {
            dn = 3u;
        }
        if (gp->draft_n > 0 && gp->draft_n != 3 && (uint32_t)gp->draft_n < dn) {
            dn = (uint32_t)gp->draft_n;
        }
    } else if (gp->draft_n > 0) {
        dn = (uint32_t)gp->draft_n;
    } else if (gp->hybrid_spec) {
        dn = q4_hybridspec_choose_m(ema_acc, cur_hit_pct, 7u);
    }
    if (dn > 7u) dn = 7u;
    return dn;
}

/* #1413 (llama.cpp#35260): Compute earliest prompt pos requiring DFlash2 context ingest for
 * chunked prefill past P > Q4_DF_RING_SIZE (2064). Honors any upcoming prefix-cache anchor
 * so saved intermediate .q4pc snapshots retain an exact trailing DFlash2 ring window. */
uint32_t q4_spec_chunked_df2_need_from(uint32_t n_prompt,
                                       const uint32_t *anchors,
                                       size_t n_anchors,
                                       size_t next_a) {
    uint32_t target_end = n_prompt;
    if (anchors && next_a < n_anchors && anchors[next_a] < target_end) {
        target_end = anchors[next_a];
    }
    return (uint32_t)q4_two_pass_df_start_pos(0u, target_end);
}

static int32_t spec_sample_row_fsm(q4_grammar_fsm_t *fsm,
                                   const float *logits, size_t vocab,
                                   const q4_sample_params_t *sp,
                                   const int32_t *hist, size_t hist_len,
                                   q4_rng_t *rng, bool greedy) {
    (void)greedy;
    if (!fsm) {
        return q4_sample_token(logits, vocab, sp, hist, hist_len, rng);
    }
    /* #1408 W4D-3: Always evaluate exact grammar mask (~9-13 us on real 248K vocab) so Qwen4
     * keeps its native highest-logit multi-byte BPE merges (",", ":", "{", "}") aligned with
     * DFlash2; fast-path immediately when only 1 token is legal (single_tok >= 0). */
    uint32_t n_allowed = 0u;
    int32_t single_tok = -1;
    const uint64_t *mask = q4_grammar_fsm_build_mask(fsm, &n_allowed, &single_tok);
    if (single_tok >= 0 && (size_t)single_tok < vocab) {
        return single_tok;
    }
    return q4_sample_token_masked(logits, vocab, mask, sp, hist, hist_len, rng);
}

/* EG-B3 (#1655): Grammar-exact & penalty-exact winning-path extraction from full target_logits[K, V].
 * Evaluates spec_sample_row_fsm() ONLY along the matched ancestor chain starting at root 0, advancing
 * & rolling back fsm cleanly so --grammar json|cua + Astra-Tree K=8 is 100% lossless & grammar-exact! */
int q4_tree_extract_winning_path_logits_ex(const q4_spec_tree_t *tree,
                                           float *target_logits,
                                           uint32_t vocab,
                                           q4_grammar_fsm_t *fsm,
                                           const q4_sample_params_t *sample,
                                           const int32_t *hist,
                                           size_t hist_len,
                                           q4_rng_t *rng,
                                           uint32_t max_draft_accept,
                                           bool in_think,
                                           bool think_eos_ban,
                                           int32_t think_close_id,
                                           const int32_t *eos_ids,
                                           size_t n_eos,
                                           q4_tree_is_stop_fn is_stop_fn,
                                           void *is_stop_user,
                                           q4_tree_win_path_t *out) {
    if (!tree || !target_logits || vocab == 0u || !sample || !rng || !out ||
        !q4_tree_validate_general(tree)) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->win_path[0] = 0u;
    out->n_keep      = 1u;
    out->n_accepted  = 0u;

    const bool need_pen_hist = (hist != NULL &&
                                (sample->repetition_penalty != 1.0f ||
                                 sample->presence_penalty != 0.0f ||
                                 sample->frequency_penalty != 0.0f));
    int32_t *work_hist = NULL;
    if (need_pen_hist) {
        work_hist = (int32_t *)malloc((hist_len + Q4_TREE_MAX_NODES) * sizeof(int32_t));
        if (!work_hist) return -1;
        if (hist_len > 0u) memcpy(work_hist, hist, hist_len * sizeof(int32_t));
    }

    q4_gfsm_state_t fsm_saved;
    uint32_t fsm_adv = 0u;
    if (fsm) fsm_saved = q4_grammar_fsm_get_state(fsm);

    bool cur_in_think = in_think;
    uint32_t curr = 0u;
    while (out->n_accepted < max_draft_accept) {
        float         *row = target_logits + (size_t)curr * (size_t)vocab;
        if (cur_in_think && think_eos_ban && eos_ids && n_eos > 0u) {
            q4_sampler_apply_think_eos_ban(row, (size_t)vocab, true, true, eos_ids, n_eos);
        }
        const int32_t *hptr = work_hist ? work_hist : hist;
        const size_t   hlen = work_hist ? (hist_len + out->n_accepted) : hist_len;
        const int32_t  pred = spec_sample_row_fsm(fsm, row, (size_t)vocab, sample,
                                                  hptr, hlen, rng, true);
        uint32_t matched = Q4_TREE_MAX_NODES;
        for (uint32_t c = curr + 1u; c < tree->k_nodes; c++) {
            if (tree->parent_idx[c] == (uint8_t)curr && tree->tokens[c] == pred) {
                matched = c;
                break;
            }
        }
        if (matched >= tree->k_nodes) {
            out->next_tok = pred;
            goto done;
        }
        out->win_path[out->n_keep++]          = (uint8_t)matched;
        out->accepted_toks[out->n_accepted++] = tree->tokens[matched];
        if (work_hist) work_hist[hist_len + out->n_accepted - 1u] = tree->tokens[matched];
        if (tree->is_fork_child[matched]) out->took_fork = true;
        if (think_close_id >= 0 && tree->tokens[matched] == think_close_id) {
            cur_in_think = false;
        }
        if (fsm && q4_grammar_fsm_advance_token(fsm, tree->tokens[matched])) fsm_adv++;
        if (is_stop_fn && is_stop_fn(is_stop_user, tree->tokens[matched])) {
            out->hit_eos  = true;
            out->next_tok = tree->tokens[matched];
            goto done;
        }
        curr = matched;
    }

    {
        float         *row  = target_logits + (size_t)curr * (size_t)vocab;
        if (cur_in_think && think_eos_ban && eos_ids && n_eos > 0u) {
            q4_sampler_apply_think_eos_ban(row, (size_t)vocab, true, true, eos_ids, n_eos);
        }
        const int32_t *hptr = work_hist ? work_hist : hist;
        const size_t   hlen = work_hist ? (hist_len + out->n_accepted) : hist_len;
        out->next_tok = spec_sample_row_fsm(fsm, row, (size_t)vocab, sample,
                                            hptr, hlen, rng, true);
    }

done:
    if (fsm) {
        if (!q4_grammar_fsm_rollback(fsm, fsm_adv)) {
            q4_grammar_fsm_set_state(fsm, &fsm_saved);
        }
    }
    free(work_hist);
    return 0;
}

int q4_tree_extract_winning_path_logits(const q4_spec_tree_t *tree,
                                        const float *target_logits,
                                        uint32_t vocab,
                                        q4_grammar_fsm_t *fsm,
                                        const q4_sample_params_t *sample,
                                        const int32_t *hist,
                                        size_t hist_len,
                                        q4_rng_t *rng,
                                        uint32_t max_draft_accept,
                                        q4_tree_is_stop_fn is_stop_fn,
                                        void *is_stop_user,
                                        q4_tree_win_path_t *out) {
    /* think_eos_ban=false never writes to target_logits */
    return q4_tree_extract_winning_path_logits_ex(tree, (float *)(uintptr_t)target_logits,
                                                  vocab, fsm, sample, hist, hist_len, rng,
                                                  max_draft_accept, false, false, -1, NULL, 0u,
                                                  is_stop_fn, is_stop_user, out);
}

/* EG-A5 (#1643): Upload exact current-state grammar valid-token bitmask to DSP
 * before Q4_OP_DFLASH2_DRAFT (23) / Q4_OP_SPEC_COMMIT_AND_DRAFT (19) with
 * Q4_DF2_ARG7_GMASK_POS0_ONLY=1 so draft pos 0 is guaranteed 100% grammar-legal
 * on DSP without falsely masking valid future transitions at pos 1..ndraft-1;
 * host q4_grammar_fsm_guide_drafts() remains active for positions 0..ndraft-1! */
static void spec_sync_df2_grammar_mask(q4_engine_t *eng,
                                       q4_grammar_fsm_t *fsm,
                                       uint32_t vocab) {
    if (!eng) return;
    if (!fsm || !q4_engine_supports_df2_grammar_mask(eng)) {
        q4_engine_clear_df2_grammar_mask(eng);
        return;
    }
    uint32_t na = 0u;
    int32_t  st = -1;
    const uint64_t *mask = q4_grammar_fsm_build_mask(fsm, &na, &st);
    if (mask && na > 0u) {
        (void)q4_engine_set_df2_grammar_mask(eng, mask, vocab, true /* pos0_only */);
    } else {
        q4_engine_clear_df2_grammar_mask(eng);
    }
}

static uint32_t spec_adapt_8gb_eff_dn(bool used_tree_verify,
                                      const q4_spec_tree_t *tree,
                                      uint32_t actual_dn) {
    if (!used_tree_verify || !tree || tree->k_nodes <= 1u) return actual_dn;
    uint32_t max_d = 0u;
    for (uint32_t ti = 1u; ti < tree->k_nodes && ti < Q4_TREE_MAX_NODES; ti++) {
        if ((uint32_t)tree->depth[ti] > max_d) max_d = (uint32_t)tree->depth[ti];
    }
    return (max_d > 0u && max_d < actual_dn) ? max_d : actual_dn;
}

q4_finish_reason_t q4_generate(q4_engine_t *eng,
                               const int32_t *prompt_ids,
                               uint32_t n_prompt,
                               const q4_gen_params_t *params,
                               q4_token_cb_t cb,
                               void *cb_user,
                               int32_t *out_tokens,
                               uint32_t *out_n_tokens,
                               q4_turn_timings_t *out_timings) {
    if (out_n_tokens) *out_n_tokens = 0;
    if (!eng || !prompt_ids || n_prompt == 0) return Q4_FINISH_ERROR;

    q4_gen_params_t gp;
    if (params) gp = *params;
    else q4_gen_params_default(&gp);
    if (gp.max_tokens <= 0) gp.max_tokens = 1;

    const q4_hw_info_t *hw = q4_engine_hw_info(eng);
    q4_tokenizer_t *tok = q4_engine_tokenizer(eng);
    uint32_t vocab = hw->vocab_size;
    /* #1689 D6b: Resolve --drafter auto|dflash2|mtp (DFlash2 for T==0, MTP for T>0 when both loaded) */
    if (gp.drafter_policy != (uint8_t)Q4_DRAFTER_DEFAULT) {
        gp.spec_mode = q4_spec_resolve_drafter_auto(
            (q4_drafter_policy_t)gp.drafter_policy, hw, gp.sample.temperature, gp.spec_mode);
    }

    q4_engine_clear_abort(eng);
    if (q4_engine_ecache(eng)) q4_ecache_reset_turn_stats(q4_engine_ecache(eng));
    if (q4_engine_engram(eng)) q4_engram_reset_turn_stats(q4_engine_engram(eng));
    q4_engine_reset_loop_turn_stats(eng);

    const q4_loop_mode_t prev_loop_mode = q4_engine_get_loop_mode(eng);
    bool restored_loop_mode = false;
    if (gp.loop_mode_set) {
        if (q4_engine_set_loop_mode(eng, gp.loop_mode) != 0) {
            return Q4_FINISH_ERROR;
        }
        restored_loop_mode = true;
    }
    const q4_loop_mode_t active_loop_mode = q4_engine_get_loop_mode(eng);

        /* Full token history buffer (for Engram 3-gram hashing + repetition penalty + SAM) */
    size_t max_hist = (size_t)n_prompt + (size_t)gp.max_tokens + Q4_MAX_VERIFY_K + 4;
    int32_t *hist = (int32_t *)calloc(max_hist, sizeof(int32_t));
    if (!hist) {
        if (restored_loop_mode) (void)q4_engine_set_loop_mode(eng, prev_loop_mode);
        return Q4_FINISH_ERROR;
    }
    memcpy(hist, prompt_ids, (size_t)n_prompt * sizeof(int32_t));
    size_t hist_len = n_prompt;

    bool greedy = (gp.sample.temperature <= 0.0f || gp.sample.top_k == 1);
    bool has_model_draft = (hw->has_mtp || hw->has_dflash2 || hw->has_dfly2);
    const bool eff_sam_skip_df2 = gp.sam_skip_df2_explicit
        ? gp.sam_skip_df2
        : (gp.spec_mode == Q4_SPEC_AUTO || gp.ngram_first);
    bool may_sam_spec = greedy && (gp.spec_mode == Q4_SPEC_SAM ||
                                   (gp.spec_mode == Q4_SPEC_AUTO && !has_model_draft));
    bool may_ngram = (greedy && gp.spec_mode == Q4_SPEC_NGRAM) ||
                     (gp.ngram_first && gp.spec_mode != Q4_SPEC_OFF && gp.spec_mode != Q4_SPEC_SAM &&
                      (greedy || gp.spec_mode != Q4_SPEC_NGRAM)) ||
                     (eff_sam_skip_df2 && (hw->has_dflash2 || hw->has_dfly2) &&
                      (gp.spec_mode == Q4_SPEC_DFLASH2 || gp.spec_mode == Q4_SPEC_DFLY2 ||
                       gp.spec_mode == Q4_SPEC_AUTO));
    bool may_model_spec = (gp.spec_mode != Q4_SPEC_OFF && gp.spec_mode != Q4_SPEC_NGRAM &&
                           gp.spec_mode != Q4_SPEC_SAM) && has_model_draft;
    bool may_spec = may_model_spec || may_ngram || may_sam_spec;
    bool sam_chained = (gp.spec_mode != Q4_SPEC_NGRAM && gp.spec_mode != Q4_SPEC_SAM);
    uint32_t alloc_sam_cap = gp.sam_max_k ? gp.sam_max_k
                           : (sam_chained ? 12u : Q4_SAM_MAX_DRAFT_K);
    if (alloc_sam_cap > Q4_SAM_MAX_DRAFT_K) alloc_sam_cap = Q4_SAM_MAX_DRAFT_K;
    if (!greedy && alloc_sam_cap > Q4_MAX_DRAFT_K - 1u) alloc_sam_cap = Q4_MAX_DRAFT_K - 1u;
    size_t max_k = may_ngram ? (1u + (size_t)alloc_sam_cap)
                             : (may_sam_spec ? (1u + Q4_MAX_DRAFT_K)
                                             : (may_spec ? Q4_MAX_DRAFT_K : 1u));
    if (may_model_spec && max_k < Q4_MAX_DRAFT_K) max_k = Q4_MAX_DRAFT_K;

    q4_sam_t *sam = may_ngram ? q4_sam_create() : NULL;
    if (sam) {
        q4_sam_mark_prompt_end(sam, (size_t)n_prompt);
        q4_sam_push_batch(sam, hist, (size_t)n_prompt);
    }
    q4_sam_spec_t *sam_spec = NULL;
    if (may_sam_spec) {
        uint32_t sam_cap_toks = (uint32_t)max_hist;
        if (sam_cap_toks < 1024u) sam_cap_toks = 1024u;
        if (sam_cap_toks > Q4_SAM_SPEC_MAX_CAP) sam_cap_toks = Q4_SAM_SPEC_MAX_CAP;
        sam_spec = q4_sam_spec_create(sam_cap_toks);
        if (sam_spec) (void)q4_sam_spec_extend(sam_spec, hist, (size_t)n_prompt);
    }
    /* #1689 D5: Session-persistent bounded 2-4 MiB cross-turn SAM owned by engine */
    q4_sam_session_t *sam_sess = (may_sam_spec || may_ngram) ? q4_engine_sam_session(eng) : NULL;
    if (sam_sess) {
        q4_sam_session_begin_turn(sam_sess);
        (void)q4_sam_session_extend(sam_sess, hist, (size_t)n_prompt);
    }

    float *target_logits = (float *)malloc(max_k * (size_t)vocab * sizeof(float));
    float *draft_logits  = may_model_spec ? (float *)malloc((Q4_MAX_DRAFT_K - 1) * (size_t)vocab * sizeof(float)) : NULL;
    float *p_probs       = (may_spec && !greedy) ? (float *)malloc((size_t)vocab * sizeof(float)) : NULL;
    float *q_probs       = (may_model_spec && !greedy) ? (float *)malloc((size_t)vocab * sizeof(float)) : NULL;
    if (!target_logits || (may_model_spec && !draft_logits) ||
        (may_spec && !greedy && !p_probs) || (may_model_spec && !greedy && !q_probs)) {
        if (restored_loop_mode) (void)q4_engine_set_loop_mode(eng, prev_loop_mode);
        q4_sam_spec_destroy(sam_spec);
        q4_sam_destroy(sam);
        free(hist); free(target_logits); free(draft_logits); free(p_probs); free(q_probs);
        return Q4_FINISH_ERROR;
    }

    q4_rng_t rng;
    q4_rng_seed(&rng, gp.sample.seed);

    q4_think_stream_t tstream;
    q4_think_stream_init(&tstream, tok, gp.think_effort);
    q4_think_stream_set_auto_close_on_tool(&tstream, gp.think_eos_ban);

    q4_turn_timings_t tm;
    memset(&tm, 0, sizeof(tm));

    /* ---- Phase 1: BS-S1 v2 Live-Tape / DSP Slot / Q4PC Restore + Two-Pass / Chunked Prefill ---- */
    q4_engine_reset_two_pass_turn_stats(eng);

    /* #1408 W4D-2: FR-Spec 60K+V_p DynamicPromptVocabUnion (no-op when --frspec-vocab unset) */
    const bool frspec_on = q4_engine_has_frspec(eng);
    if (frspec_on) {
        q4_engine_frspec_reset_turn(eng);
        (void)q4_engine_frspec_observe(eng, prompt_ids, n_prompt, true);
    }

    const bool has_dual_vis_spans =
        (gp.vis_image_spans != NULL && gp.n_vis_image_spans > 0u) ||
        (gp.vis_video_spans != NULL && gp.n_vis_video_spans > 0u);
    const bool has_flat_vis_spans = (gp.vis_spans != NULL && gp.n_vis_spans > 0u);
    const bool has_visual_prompt = has_dual_vis_spans || has_flat_vis_spans ||
                                   q4_prefix_tokens_have_visual_pad(prompt_ids, n_prompt);
    q4_prefix_cache_t *pc = has_visual_prompt ? NULL : q4_engine_prefix_cache(eng);
    const bool need_df2_prefill = may_spec && hw->has_dflash2 &&
                                  (gp.spec_mode == Q4_SPEC_DFLASH2 ||
                                   gp.spec_mode == Q4_SPEC_DMTP ||
                                   (gp.spec_mode == Q4_SPEC_AUTO &&
                                    !(hw->has_dfly2 && n_prompt >= Q4_DFLY2_AUTO_CROSSOVER_POS)));
    const bool need_mtp_prefill = may_spec && hw->has_mtp &&
                                  (gp.spec_mode == Q4_SPEC_MTP ||
                                   gp.spec_mode == Q4_SPEC_DMTP ||
                                   gp.spec_mode == Q4_SPEC_AUTO);

    const uint32_t mtp_start = q4_mtp_catchup_start(n_prompt, gp.mtp_window);
    uint32_t pos = 0;
    uint32_t pc_restored_pos = 0u;
    uint8_t  pc_restored_kind = (uint8_t)Q4_PC_ANCHOR_EXACT;
    bool reused_live_or_slot = false;
    if (!has_visual_prompt && active_loop_mode == Q4_LOOP_OFF && n_prompt > 1u) {
        const uint32_t pc_peek_len = pc
            ? q4_prefix_cache_peek_best_len(pc, prompt_ids, n_prompt, n_prompt - 1u) : 0u;
        const uint32_t live_len = (q4_engine_kv_pos(eng) >= pc_peek_len)
            ? q4_engine_try_reuse_live_prefix(
                  eng, prompt_ids, n_prompt, n_prompt - 1u,
                  need_df2_prefill, need_mtp_prefill, mtp_start)
            : 0u;
        if (live_len > 0u && live_len >= pc_peek_len) {
            pos                 = live_len;
            pc_restored_pos     = live_len;
            reused_live_or_slot = true;
            if (pc) (void)q4_prefix_cache_note_live_hit(pc, prompt_ids, live_len);
            if (q4_engine_is_verbose(eng)) {
                fprintf(stderr,
                        "[q4-npu] bs_s1_live_tape: HIT matched=%u/%u (0.0 ms restore, 0 B copy)\n",
                        live_len, n_prompt);
            }
        } else if (q4_engine_supports_q4pc_slot(eng)) {
            uint32_t slot_len = 0u;
            uint8_t  slot_kind = 0u;
            uint32_t min_slot = (pc_peek_len > 0u) ? (pc_peek_len - 1u) : 0u;
            if (q4_engine_q4pc_slot_try_restore(eng, prompt_ids, n_prompt, n_prompt - 1u,
                                                min_slot, &slot_len, &slot_kind) == 1 &&
                slot_len > 0u && slot_len >= pc_peek_len) {
                pos                 = slot_len;
                pc_restored_pos     = slot_len;
                reused_live_or_slot = true;
                if (q4_engine_is_verbose(eng)) {
                    fprintf(stderr,
                            "[q4-npu] bs_s1_dsp_slot: HIT kind=%s matched=%u/%u (uDMA restore)\n",
                            q4_pc_anchor_kind_to_str(slot_kind), slot_len, n_prompt);
                }
            }
        }
    }
    if (!reused_live_or_slot) {
        q4_engine_reset_kv(eng);
    }

    /* #260 / #1476: transient multimodal vision context (0 bytes / untouched on text-only turns!) */
    const float **vis_rows = NULL;
    int32_t      *vis_pos3d = NULL;
    int32_t       vis_delta = 0;
    if (has_dual_vis_spans || has_flat_vis_spans) {
        vis_rows  = (const float **)calloc((size_t)n_prompt, sizeof(const float *));
        vis_pos3d = (int32_t *)malloc((size_t)n_prompt * 3u * sizeof(int32_t));
        int rc_p3 = -1, rc_mp = -1;
        if (vis_rows && vis_pos3d) {
            if (has_dual_vis_spans) {
                q4_vis_mrope_opts_t mopts;
                q4_vis_mrope_opts_default(&mopts);
                if (tok) {
                    int32_t vs = q4_tok_special_id(tok, "<|vision_start|>");
                    int32_t ip = q4_tok_special_id(tok, "<|image_pad|>");
                    int32_t vp = q4_tok_special_id(tok, "<|video_pad|>");
                    if (vs >= 0) mopts.tok_vision_start = vs;
                    if (ip >= 0) mopts.tok_image_pad    = ip;
                    if (vp >= 0) mopts.tok_video_pad    = vp;
                }
                rc_p3 = q4_vis_build_pos3d_ex(prompt_ids, n_prompt,
                                              gp.vis_image_spans, gp.n_vis_image_spans,
                                              gp.vis_video_spans, gp.n_vis_video_spans,
                                              &mopts, vis_pos3d, &vis_delta);
                if (rc_p3 == 0) {
                    rc_mp = q4_vis_map_prompt_embs_ex(prompt_ids, n_prompt,
                                                      gp.vis_image_spans, gp.n_vis_image_spans,
                                                      gp.vis_video_spans, gp.n_vis_video_spans,
                                                      &mopts, vis_rows);
                }
            } else {
                rc_p3 = q4_vis_build_pos3d(prompt_ids, n_prompt, gp.vis_spans, gp.n_vis_spans,
                                           vis_pos3d, &vis_delta);
                if (rc_p3 == 0) {
                    rc_mp = q4_vis_map_prompt_embs(prompt_ids, n_prompt, gp.vis_spans, gp.n_vis_spans,
                                                   vis_rows);
                }
            }
        }
        if (!vis_rows || !vis_pos3d || rc_p3 != 0 || rc_mp < 0) {
            free((void *)vis_rows); free(vis_pos3d);
            if (restored_loop_mode) (void)q4_engine_set_loop_mode(eng, prev_loop_mode);
            q4_sam_spec_destroy(sam_spec);
            q4_sam_destroy(sam);
            free(hist); free(target_logits); free(draft_logits); free(p_probs); free(q_probs);
            return Q4_FINISH_ERROR;
        }
        q4_engine_set_vision_ctx(eng, vis_rows, vis_pos3d, n_prompt, vis_delta);
    } else {
        q4_engine_clear_vision_ctx(eng);
    }
    uint64_t tp0 = q4_now_ns();
    double   prompt_s = 0.0;
    uint64_t td0;
    uint32_t n_gen = 0;
    uint64_t spec_steps = 0, spec_proposed = 0, spec_accepted = 0;
    uint64_t dspark_steps = 0, dspark_k_sum = 0, dspark_trimmed = 0, dspark_trimmed_toks = 0;
    uint64_t sam_df2_skips = 0ULL;
    q4_adapt_spec_ctrl_t adapt_ctrl;
    q4_adapt_spec_reset(&adapt_ctrl);
    q4_spec_spill_guard_t spill_guard;
    q4_spec_spill_guard_init(&spill_guard);
    uint64_t prev_ec_lookups = 0ULL;
    uint64_t prev_ec_hits    = 0ULL;
    const bool use_dspark = (gp.spec_schedule == Q4_SPEC_SCHED_DSPARK);
    double   ema_acc = 0.65; /* optimistic prior so AUTO tests speculation immediately */
    q4_spec_cost_t scost;
    memset(&scost, 0, sizeof(scost));
    q4_spec_hybrid_hyst_t hybrid_hyst;
    q4_spec_hybrid_hyst_init(&hybrid_hyst);
    q4_df2_adapt_k_t df2_adapt;
    q4_df2_adapt_k_init(&df2_adapt);
    q4_think_loop_breaker_t tlb;
    memset(&tlb, 0, sizeof(tlb));
    /* #1689 D6a: Hazard-K* DynamicVerifyGuard + monotonic UCB + occupancy-clamped cost + 1.02x AR guard */
    q4_hazard_k_guard_t hazard_guard;
    q4_hazard_k_guard_init(&hazard_guard);
    /* #1689 D5: Aldrise#11 Q4_SAM_FULL_REBOUND + MobiInfer#382 live EV preemption gate */
    q4_sam_rebound_t sam_rebound;
    q4_sam_rebound_init(&sam_rebound, 2u, (alloc_sam_cap > 0u) ? alloc_sam_cap : 6u);
    q4_sam_ev_gate_t sam_ev_gate;
    q4_sam_ev_gate_init(&sam_ev_gate);
    /* #1689 D6c: Early speculative bonus-token Engram prefetch scratch */
    float *bonus_ple_buf = (may_spec && q4_engine_engram(eng) && q4_engram_header(q4_engine_engram(eng)))
                         ? (float *)malloc((size_t)Q4_PLE_TOTAL_DIM * sizeof(float)) : NULL;
    int    bonus_eng_job = -1;
    q4_moe_spec_budget_t moe_budget;
    q4_moe_spec_budget_init(&moe_budget, q4_engine_supports_m1_m3_hmx_verify(eng));
    q4_pred_carry_t pred_carry;
    q4_pred_carry_init(&pred_carry);
    q4_sys_info_t init_sys;
    q4_read_sys_info(&init_sys);
    /* Harmony V7 8 GB AL-Gated Adaptive K in {8, 4, 2, 1} UFS-spill controller
     * (strictly NO-OP / K=8 unchanged on 16 GB full-resident runs!) */
    q4_8gb_adapt_k_cfg_t adapt_8gb_cfg;
    q4_8gb_adapt_k_cfg_default(&adapt_8gb_cfg);
    adapt_8gb_cfg.ram_budget_mb    = q4_engine_ram_budget_mb(eng);
    adapt_8gb_cfg.mem_total_mb     = init_sys.mem_total_mb;
    adapt_8gb_cfg.has_expert_spill = q4_engine_is_ufs_spill_mode(eng);
    adapt_8gb_cfg.full_resident    = !adapt_8gb_cfg.has_expert_spill;
    q4_8gb_adapt_k_t adapt_8gb;
    q4_8gb_adapt_k_init(&adapt_8gb, &adapt_8gb_cfg);
    /* v2.1 W4B-2: Opt-in zero-allocation JSON / CUA Action-FSM grammar sampler (default OFF = 0 overhead!) */
    q4_grammar_fsm_t *fsm = (gp.grammar_mode != Q4_GRAMMAR_OFF && tok)
                          ? q4_grammar_fsm_create(tok, gp.grammar_mode, gp.think_effort != Q4_THINK_OFF)
                          : NULL;
    if (fsm && gp.max_tokens > 0) {
        q4_grammar_fsm_set_max_tokens(fsm, (uint32_t)gp.max_tokens);
    }
    const bool auto_dual_df2_dfly2 = (gp.spec_mode == Q4_SPEC_AUTO && hw->has_dflash2 && hw->has_dfly2);
    const bool eff_draft_tree = gp.draft_tree || (auto_dual_df2_dfly2 && !gp.no_astra_tree);
    const bool tree_cap_ok = (eff_draft_tree && greedy && !gp.want_logprobs &&
                              q4_engine_supports_tree_verify(eng));
    const bool astra_cap_ok = (tree_cap_ok && !gp.no_astra_tree &&
                               gp.draft_tree_mode != Q4_DRAFT_TREE_SPINE &&
                               q4_engine_supports_astra_tree(eng));
    if (q4_engine_is_verbose(eng) && gp.draft_n > 0 && (tree_cap_ok || gp.draft_adaptive) &&
        (gp.spec_mode == Q4_SPEC_DFLASH2 || gp.spec_mode == Q4_SPEC_AUTO)) {
        if (gp.draft_n == 3) {
            fprintf(stderr,
                    "[q4-npu] %s active: ignoring legacy --draft-n 3 default (allowing K up to 8)\n",
                    tree_cap_ok ? "--draft-tree" : "--draft-adaptive");
        } else if (gp.draft_n < 7) {
            fprintf(stderr,
                    "[q4-npu] %s active: capping max draft_n=%d (K<=%d)\n",
                    tree_cap_ok ? "--draft-tree" : "--draft-adaptive",
                    gp.draft_n, gp.draft_n + 1);
        }
    }
    uint64_t tree_cycles = 0ULL, tree_fork_hits = 0ULL, tree_forks_sum = 0ULL;
    uint64_t dmtp_dual_steps = 0ULL, dmtp_fb_steps = 0ULL;
    uint64_t dfly2_steps = 0ULL;
    const bool k1_greedy_inline = (fsm == NULL) &&
                                  q4_spec_can_use_greedy_inline(greedy, &gp.sample, false, gp.want_logprobs, 1u);
    bool prefill_got_inline_tok = false;
    int32_t prefill_inline_tok = 0;
    q4_spec_mode_t cur_mode = gp.spec_mode;

    uint32_t eng_ck = q4_engine_prefill_chunk(eng);
    uint32_t max_ck = (eng_ck > Q4_DEFAULT_PREFILL_CHUNK) ? eng_ck : Q4_DEFAULT_PREFILL_CHUNK;
    if (max_ck > Q4_LIVE_MAX_BATCH_K) max_ck = Q4_LIVE_MAX_BATCH_K;
    uint32_t CHUNK = gp.prefill_chunk ? gp.prefill_chunk : eng_ck;
    if (CHUNK == 0u || CHUNK > max_ck) CHUNK = max_ck;
    bool prefill_ok = false;
    uint64_t prefill_miss_wait_ns = 0ULL;
    q4_finish_reason_t reason = Q4_FINISH_LENGTH;

    /* Stage-3b (#72/#83): optional whole-state prefix cache w/ interior pre-<think> anchor.
     * #432 (nefon PR #8): bypass prefix-cache save/load on visual prompts (identical image/video
     * pad token IDs carry distinct pixel embeddings across turns). */
    uint32_t pc_anchors[32];
    uint8_t  pc_kinds[32];
    uint32_t pc_n_anchors = 0u, pc_next_a = 0u;
    if (pc && n_prompt > 0) {
        int32_t think_id = tok ? q4_tok_special_id(tok, "<think>") : -1;
        if (think_id < 0) think_id = Q4_TOK_THINK_OPEN;
        pc_n_anchors = q4_prefix_collect_anchors(prompt_ids, n_prompt, think_id, true,
                                                 pc_anchors, pc_kinds, 32u);
        /* #643: Skip redundant trailing EXACT anchor when PRE_THINK is already within <=2 tokens
         * of n_prompt (e.g. <think> or <think></think> at prompt end -> saves ~850 ms & L1 slot!). */
        if (pc_n_anchors >= 2u &&
            pc_kinds[pc_n_anchors - 1u] == (uint8_t)Q4_PC_ANCHOR_EXACT &&
            pc_kinds[pc_n_anchors - 2u] == (uint8_t)Q4_PC_ANCHOR_PRE_THINK &&
            pc_anchors[pc_n_anchors - 1u] - pc_anchors[pc_n_anchors - 2u] <= 2u) {
            pc_n_anchors--;
        }
        /* #643: Insert L0 system-prompt boundary anchor (>=64 tok) in sorted order. */
        if (gp.system_anchor_pos >= 64u && gp.system_anchor_pos < n_prompt) {
            pc_n_anchors = q4_prefix_insert_anchor(pc_anchors, pc_kinds, pc_n_anchors, 32u,
                                                   gp.system_anchor_pos, (uint8_t)Q4_PC_ANCHOR_SYSTEM);
        }
        /* #1718 EG-B10 (vllm#75424): Dual-anchor coarse shared-prefix checkpoint at
         * floor((P - 1) / stride) * stride (default 512) compressed via EG-B8 q8_0 GDN! */
        {
            const uint32_t coarse_stride = q4_prefix_cache_get_coarse_stride(pc);
            if (coarse_stride > 0u && n_prompt > coarse_stride) {
                pc_n_anchors = q4_prefix_insert_coarse_anchor(
                    pc_anchors, pc_kinds, pc_n_anchors, 32u, n_prompt, coarse_stride);
            }
        }
        if (!reused_live_or_slot && n_prompt > 1u) {
            pc_import_ctx_t ictx;
            memset(&ictx, 0, sizeof(ictx));
            ictx.eng        = eng;
            ictx.prompt_ids = prompt_ids;
            ictx.n_prompt   = n_prompt;
            ictx.rng        = &rng;
            ictx.warn_df2   = need_df2_prefill;
            uint32_t mlen = 0u;
            uint8_t  mkind = 0u;
            bool     from_ram = false;
            uint64_t tl0 = q4_now_ns();
            int hrc = q4_prefix_cache_load_best_cb(pc, prompt_ids, n_prompt, n_prompt - 1u,
                                                   pc_import_visit_cb, &ictx,
                                                   &mlen, &mkind, &from_ram);
            uint64_t tot_ns = q4_now_ns() - tl0;
            if (hrc == 1 && mlen < n_prompt) {
                pos = mlen;
                pc_restored_pos  = mlen;
                pc_restored_kind = mkind;
                if (q4_engine_is_verbose(eng)) {
                    double sync_ms = (double)ictx.sync_ns * 1e-6;
                    double load_ms = (tot_ns > ictx.sync_ns)
                                   ? (double)(tot_ns - ictx.sync_ns) * 1e-6 : 0.0;
                    fprintf(stderr,
                            "[q4-npu] prefix_cache: hit(%s) kind=%s matched=%u/%u load_ms=%.1f sync_ms=%.1f\n",
                            from_ram ? "ram" : "disk",
                            q4_pc_anchor_kind_to_str(mkind),
                            mlen, n_prompt, load_ms, sync_ms);
                }
            }
        }
        while (pc_next_a < pc_n_anchors && pc_anchors[pc_next_a] <= pos) pc_next_a++;
    }

    {
        bool lm_df  = need_df2_prefill;
        bool lm_mtp = need_mtp_prefill;
        /* v2.0 BS-S1 + V7 Wave-13C: Unblock Two-Pass (212-500 tok/s!) for BOTH text (with
         * prefix_cache anchor segmentation) AND multimodal vision+text prompts (pc == NULL,
         * pos == 0, q4_engine_set_vision_ctx() already set; full-s_tok 3D M-RoPE QSA on
         * Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK_MROPE3D skels with automatic <=128-tok sub-chunk
         * fallback on legacy skels!). */
        if (n_prompt > pos && q4_engine_supports_two_pass(eng)) {
            while (pos < n_prompt) {
                const uint32_t seg_end = (pc && pc_next_a < pc_n_anchors) ? pc_anchors[pc_next_a] : n_prompt;
                const uint32_t seg_len = (seg_end > pos) ? (seg_end - pos) : 0u;
                const bool is_final_seg = (seg_end == n_prompt);
                /* Use Two-Pass when uncached (!pc) or segment >= 32 tokens; tiny post-hit
                 * tails (<32 tok) fall through to fast chunked path (supports k1_greedy_inline!). */
                if (seg_len == 0u || (pc != NULL && seg_len < 32u)) break;
                q4_engine_ple_prefetch_clear(eng);
                int tprc;
                if (is_final_seg && k1_greedy_inline) {
                    /* #1327: Greedy inline lm_head argmax fast path (OP=18 logits_out=0 -> ~10-15ms!) */
                    tprc = q4_engine_prefill_two_pass_greedy(eng, prompt_ids + pos, seg_len, pos,
                                                             hist, mtp_start, lm_mtp, lm_df,
                                                             &prefill_inline_tok, NULL);
                    if (tprc == 0) prefill_got_inline_tok = true;
                } else {
                    tprc = q4_engine_prefill_two_pass_ex(eng, prompt_ids + pos, seg_len, pos,
                                                         hist, mtp_start, lm_mtp, lm_df,
                                                         is_final_seg ? target_logits : NULL);
                }
                if (tprc != 0) {
                    prompt_s = (double)(q4_now_ns() - tp0) * 1e-9;
                    td0 = q4_now_ns();
                    reason = Q4_FINISH_ERROR;
                    goto cleanup;
                }
                if (lm_mtp && !is_final_seg && seg_end > mtp_start) {
                    /* tp_live_on_super_done saved R[seg_end - 1] in r_trunk_save[0]; catch up boundary! */
                    (void)q4_engine_mtp_catchup(eng, prompt_ids + seg_end, 1u, seg_end - 1u);
                }
                pos = seg_end;
                if (pc && pc_next_a < pc_n_anchors && pos == pc_anchors[pc_next_a]) {
                    uint8_t akind = pc_kinds[pc_next_a];
                    bool multi_turn_think_cont =
                        (akind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK &&
                         (pc_restored_kind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK ||
                          pc_restored_kind == (uint8_t)Q4_PC_ANCHOR_POST_THINK));
                    bool tiny_post_hit = (!multi_turn_think_cont &&
                                          pc_restored_pos > 0u &&
                                          akind != (uint8_t)Q4_PC_ANCHOR_SYSTEM &&
                                          akind != (uint8_t)Q4_PC_ANCHOR_COARSE &&
                                          pos > pc_restored_pos &&
                                          (pos - pc_restored_pos) < 64u);
                    if (!tiny_post_hit && !q4_prefix_cache_has_exact(pc, prompt_ids, pos)) {
                        q4_prefix_state_t snap;
                        if (q4_engine_export_state(eng, prompt_ids, pos, &snap) == 0) {
                            snap.has_rng = true;
                            memcpy(snap.rng_state, rng.s, sizeof(snap.rng_state));
                            (void)q4_prefix_cache_save_move(pc, prompt_ids, pos,
                                                            (q4_pc_anchor_kind_t)akind, &snap);
                        }
                    }
                    if (q4_engine_supports_q4pc_slot(eng) && pos >= 64u &&
                        !(akind == (uint8_t)Q4_PC_ANCHOR_COARSE && pc_next_a + 1u < pc_n_anchors)) {
                        uint32_t sid = (akind == (uint8_t)Q4_PC_ANCHOR_SYSTEM) ? 0u : 1u;
                        (void)q4_engine_q4pc_slot_save(eng, sid, prompt_ids, pos, akind);
                    }
                    pc_next_a++;
                }
            }
        } else if (!has_visual_prompt && !pc && !lm_df && n_prompt > pos + CHUNK && q4_engine_supports_layer_major(eng)) {
            uint32_t rem = n_prompt - pos;
            uint32_t max_nc = (rem + CHUNK - 1u) / CHUNK + 2u;
            uint32_t *clens = (uint32_t *)malloc(max_nc * sizeof(uint32_t));
            if (clens) {
                uint32_t nc = 0u, cur_p = pos;
                while (cur_p < n_prompt && nc < max_nc) {
                    uint32_t tk = n_prompt - cur_p;
                    if (tk > CHUNK) tk = CHUNK;
                    if (lm_mtp && mtp_start > cur_p && cur_p + tk > mtp_start) tk = mtp_start - cur_p;
                    clens[nc++] = tk;
                    cur_p += tk;
                }
                if (nc > 1u && cur_p == n_prompt) {
                    q4_engine_ple_prefetch_clear(eng);
                    int lrc = q4_engine_prefill_layer_major(eng, prompt_ids + pos, clens, nc, pos,
                                                            hist, mtp_start, lm_mtp, target_logits);
                    free(clens);
                    if (lrc != 0) {
                        prompt_s = (double)(q4_now_ns() - tp0) * 1e-9;
                        td0 = q4_now_ns();
                        reason = Q4_FINISH_ERROR;
                        goto cleanup;
                    }
                    pos = n_prompt;
                } else {
                    free(clens);
                }
            }
        }
    }
    while (pos < n_prompt) {
        if (q4_engine_abort_requested(eng)) {
            prompt_s = (double)(q4_now_ns() - tp0) * 1e-9;
            td0 = q4_now_ns();
            reason = Q4_FINISH_ABORT;
            goto cleanup;
        }
        uint32_t take = n_prompt - pos;
        if (take > CHUNK) take = CHUNK;
        if (pc && pc_next_a < pc_n_anchors && pos + take > pc_anchors[pc_next_a]) {
            take = pc_anchors[pc_next_a] - pos;
        }
        bool want_df_taps = need_df2_prefill;
        bool want_mtp_r   = may_spec && hw->has_mtp &&
                            (gp.spec_mode == Q4_SPEC_MTP ||
                             gp.spec_mode == Q4_SPEC_DMTP ||
                             gp.spec_mode == Q4_SPEC_AUTO);
        const uint32_t df2_need_from = want_df_taps
            ? q4_spec_chunked_df2_need_from(n_prompt, pc ? pc_anchors : NULL,
                                            pc ? pc_n_anchors : 0u, pc_next_a)
            : n_prompt;
        /* Split cleanly at df2_need_from (#1413 P > 2048 sliding window) & mtp_start (#150/#154) */
        if (want_df_taps && df2_need_from > pos && pos + take > df2_need_from) {
            take = df2_need_from - pos;
        }
        if (want_mtp_r && mtp_start > pos && pos + take > mtp_start) {
            take = mtp_start - pos;
        }
        bool is_last = (pos + take == n_prompt);
        bool need_df_chunk  = want_df_taps && (pos >= df2_need_from);
        bool need_mtp_chunk = want_mtp_r && (pos >= mtp_start);
        /* #401 Wave-4 §4.2: Double-buffered chunk c+1 2T Q4E2 O_DIRECT prefetch (eng_buf[2])
         * overlapped while Hexagon HMX runs chunk c (0 extra blocking on chunks 1..N-1!) */
        if (!is_last) {
            uint32_t next_pos  = pos + take;
            uint32_t next_take = n_prompt - next_pos;
            if (next_take > CHUNK) next_take = CHUNK;
            uint32_t next_a = pc_next_a;
            if (pc && next_a < pc_n_anchors && next_pos == pc_anchors[next_a]) next_a++;
            if (pc && next_a < pc_n_anchors && next_pos + next_take > pc_anchors[next_a]) {
                next_take = pc_anchors[next_a] - next_pos;
            }
            const uint32_t next_df2_from = want_df_taps
                ? q4_spec_chunked_df2_need_from(n_prompt, pc ? pc_anchors : NULL,
                                                pc ? pc_n_anchors : 0u, next_a)
                : n_prompt;
            if (want_df_taps && next_df2_from > next_pos && next_pos + next_take > next_df2_from) {
                next_take = next_df2_from - next_pos;
            }
            if (want_mtp_r && mtp_start > next_pos && next_pos + next_take > mtp_start) {
                next_take = mtp_start - next_pos;
            }
            if (next_take > 0u) {
                (void)q4_engine_prefetch_ple_chunk(eng, hist, (size_t)(next_pos + next_take),
                                                   next_pos, next_take, 2u);
            }
        }
        if (is_last && k1_greedy_inline) {
            if (q4_engine_forward_greedy(eng, prompt_ids + pos, take, pos,
                                         hist, (size_t)(pos + take),
                                         false, need_df_chunk || need_mtp_chunk,
                                         &prefill_inline_tok, NULL) != 0) {
                prompt_s = (double)(q4_now_ns() - tp0) * 1e-9;
                td0 = q4_now_ns();
                reason = Q4_FINISH_ERROR;
                goto cleanup;
            }
            prefill_got_inline_tok = true;
        } else if (q4_engine_forward(eng, prompt_ids + pos, take, pos,
                                     hist, (size_t)(pos + take),
                                     false, need_df_chunk || need_mtp_chunk,
                                     is_last ? target_logits : NULL) != 0) {
            prompt_s = (double)(q4_now_ns() - tp0) * 1e-9;
            td0 = q4_now_ns();
            reason = Q4_FINISH_ERROR;
            goto cleanup;
        }
        if (need_df_chunk) {
            (void)q4_engine_dflash2_ingest(eng, take, pos);
        }
        if (need_mtp_chunk) {
            /* Catch up blk.40 MTP KV for trailing mtp_window positions only */
            uint32_t n_cu = is_last ? (take > 0 ? take - 1u : 0u) : take;
            if (n_cu > 0) {
                (void)q4_engine_mtp_catchup(eng, prompt_ids + pos + 1u, n_cu, pos);
            }
        }
        pos += take;
        /* #85: Emit live prefill progress callback (kind=3, ~1 per 128-tok chunk) for SSE clients */
        if (cb && pos < n_prompt) {
            double ps_now = (double)(q4_now_ns() - tp0) * 1e-9;
            populate_timings(eng, &tm, pos, ps_now, 0u, 0.0, 0ULL, cur_mode, 0ULL, 0ULL, 0ULL, false);
            q4_engine_update_live_timings(eng, &tm, true);
            if (!cb(cb_user, -1, 3, "", 0u, &tm)) {
                prompt_s = ps_now;
                td0 = q4_now_ns();
                reason = Q4_FINISH_ABORT;
                goto cleanup;
            }
        }
        if (pc && pc_next_a < pc_n_anchors && pos == pc_anchors[pc_next_a]) {
            uint8_t akind = pc_kinds[pc_next_a];
            /* #643 + #1492: Skip redundant re-export + UFS write when exact prefix is already
             * cached, or on short non-SYSTEM suffixes after a SYSTEM hit — EXCEPT always anchor
             * new multi-turn <think>-stripped PRE_THINK continuations for 100% turn reuse! */
            bool multi_turn_think_cont =
                (akind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK &&
                 (pc_restored_kind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK ||
                  pc_restored_kind == (uint8_t)Q4_PC_ANCHOR_POST_THINK));
            bool tiny_post_hit = (!multi_turn_think_cont &&
                                  pc_restored_pos > 0u &&
                                  akind != (uint8_t)Q4_PC_ANCHOR_SYSTEM &&
                                  akind != (uint8_t)Q4_PC_ANCHOR_COARSE &&
                                  pos > pc_restored_pos &&
                                  (pos - pc_restored_pos) < 64u);
            if (!tiny_post_hit && !q4_prefix_cache_has_exact(pc, prompt_ids, pos)) {
                q4_prefix_state_t snap;
                if (q4_engine_export_state(eng, prompt_ids, pos, &snap) == 0) {
                    snap.has_rng = true;
                    memcpy(snap.rng_state, rng.s, sizeof(snap.rng_state)); /* B11 */
                    (void)q4_prefix_cache_save_move(pc, prompt_ids, pos,
                                                    (q4_pc_anchor_kind_t)akind, &snap);
                }
            }
            if (q4_engine_supports_q4pc_slot(eng) && pos >= 64u &&
                !(akind == (uint8_t)Q4_PC_ANCHOR_COARSE && pc_next_a + 1u < pc_n_anchors)) {
                uint32_t sid = (akind == (uint8_t)Q4_PC_ANCHOR_SYSTEM) ? 0u : 1u;
                (void)q4_engine_q4pc_slot_save(eng, sid, prompt_ids, pos, akind);
            }
            pc_next_a++;
        }
    }
    q4_engine_ple_prefetch_clear(eng);
    prefill_ok = true;
    prompt_s = (double)(q4_now_ns() - tp0) * 1e-9;
    if (q4_engine_ecache(eng)) {
        q4_expert_cache_stats_t pecs;
        q4_ecache_get_stats(q4_engine_ecache(eng), &pecs);
        prefill_miss_wait_ns = pecs.turn_miss_wait_ns;
        prev_ec_lookups      = pecs.turn_lookups;
        prev_ec_hits         = pecs.turn_hits;
    }

    /* ---- Phase 2: Autoregressive / Speculative Decode ---- */
    td0 = q4_now_ns();

    char stop_tail[256];
    size_t stop_tail_len = 0;
    char delta_buf[1024];

    /* #351: arXiv:2612.04869 / vllm#73762 sharper draft proposal q(x)^gamma (lossless under reject!) */
    q4_sample_params_t draft_sample;
    q4_spec_make_draft_sample(&gp.sample, gp.draft_temp_scale, gp.draft_temp_scale_set, &draft_sample);

    /* #1693 + BUG-5 (QwenLM/Qwen4#26 Shape T): Initialize thinking-control state BEFORE Token 0
     * so think_eos_ban (blocking EOS AND real special token 248058/248059 inside <think>) &
     * soft landing apply uniformly across prefill, K=1, linear verify, and tree verify. */
    uint32_t think_toks = 0u;
    bool in_think = (gp.think_effort != Q4_THINK_OFF);
    uint32_t post_think_start_gen = 0u;
    bool post_think_started = !in_think;
    bool last_think_sent_end = false;
    int32_t think_close_id = tok ? q4_tok_special_id(tok, "</think>") : -1;
    if (think_close_id < 0) think_close_id = (int32_t)Q4_TOK_THINK_CLOSE;
    int32_t tool_open_id  = tok ? q4_tok_special_id(tok, "<tool_call>")  : -1;
    int32_t tool_close_id = tok ? q4_tok_special_id(tok, "</tool_call>") : -1;
    if (tool_open_id  < 0 && vocab > Q4_TOK_TOOL_CALL_START) tool_open_id  = (int32_t)Q4_TOK_TOOL_CALL_START;
    if (tool_close_id < 0 && vocab > Q4_TOK_TOOL_CALL_END)   tool_close_id = (int32_t)Q4_TOK_TOOL_CALL_END;
    int32_t think_eos_ids[8];
    size_t n_think_eos = 0u;
    {
        const int32_t cand_eos[5] = {
            tok ? q4_tok_special_id(tok, "<|im_end|>") : -1,
            tok ? q4_tok_special_id(tok, "<|endoftext|>") : -1,
            tok ? q4_tok_special_id(tok, "<|eot_id|>") : -1,
            (int32_t)Q4_TOK_IM_END,
            (int32_t)Q4_TOK_ENDOFTEXT
        };
        for (size_t ci = 0u; ci < 5u; ci++) {
            int32_t id = cand_eos[ci];
            if (id < 0 || (uint32_t)id >= vocab) continue;
            if (tok && !q4_tok_is_stop(tok, id)) continue;
            bool dup = false;
            for (size_t ei = 0u; ei < n_think_eos; ei++) {
                if (think_eos_ids[ei] == id) { dup = true; break; }
            }
            if (!dup && n_think_eos < 6u) think_eos_ids[n_think_eos++] = id;
        }
        /* BUG-5 (QwenLM/Qwen4#26 Shape T): ban special control tokens 248058/248059 inside <think>
         * (prose "<tool_call>" uses regular BPE tokens and is unaffected). */
        const int32_t cand_tool[2] = { tool_open_id, tool_close_id };
        for (size_t ti = 0u; ti < 2u; ti++) {
            int32_t id = cand_tool[ti];
            if (id < 0 || (uint32_t)id >= vocab) continue;
            bool dup = false;
            for (size_t ei = 0u; ei < n_think_eos; ei++) {
                if (think_eos_ids[ei] == id) { dup = true; break; }
            }
            if (!dup && n_think_eos < 8u) think_eos_ids[n_think_eos++] = id;
        }
    }

    /* Sample first token directly from prefill (inline DSP greedy argmax when eligible!) */
    int32_t cur_tok = 0;
    if (prefill_got_inline_tok) {
        cur_tok = prefill_inline_tok;
        if (in_think && gp.think_eos_ban &&
            spec_is_think_banned_tok(tok, cur_tok, gp.ignore_eos, tool_open_id, tool_close_id) &&
            think_close_id >= 0 && (uint32_t)think_close_id < vocab) {
            cur_tok = think_close_id;
        }
    } else {
        spec_apply_think_controls(target_logits, vocab, in_think, gp.think_eos_ban,
                                  think_eos_ids, n_think_eos, think_close_id,
                                  think_toks, gp.thinking_budget,
                                  gp.think_soft_landing_window, last_think_sent_end);
        cur_tok = spec_sample_row_fsm(fsm, target_logits, vocab, &gp.sample, hist, hist_len, &rng, greedy);
    }
    spec_steps = 1;

    populate_timings(eng, &tm, n_prompt, prompt_s, 0, 0.0, prefill_miss_wait_ns, cur_mode, 0, 0, 0, true);
    q4_engine_update_live_timings(eng, &tm, true);

    /* Helper macro to emit one verified token and check EOS / stop / abort / max_tokens */
    bool finished = false;
    /* Wave-15A-2 & 14C-2 + EG-B3: Carry-over prefetched DFlash2 top-1/top-2/Astra-Tree from fused OP=19 */
    bool     pf_df2_valid     = false;
    bool     pf_df2_has_top2  = false;
    bool     pf_df2_has_astra = false;
    q4_spec_tree_t pf_df2_astra_tree;
    memset(&pf_df2_astra_tree, 0, sizeof(pf_df2_astra_tree));
    int32_t  pf_df2_anchor   = 0;
    uint32_t pf_df2_pos      = 0u;
    uint32_t pf_df2_n        = 0u;
    double   pf_df2_draft_ms = 0.0;
    int32_t  pf_df2_toks[Q4_MAX_DRAFT_K];
    int32_t  pf_df2_toks2[Q4_MAX_DRAFT_K];
    float    pf_df2_probs[Q4_MAX_DRAFT_K];
    float    pf_df2_probs2[Q4_MAX_DRAFT_K];
    memset(pf_df2_toks, 0, sizeof(pf_df2_toks));
    memset(pf_df2_toks2, 0, sizeof(pf_df2_toks2));
    for (uint32_t i = 0u; i < Q4_MAX_DRAFT_K; i++) {
        pf_df2_probs[i]  = 1.0f;
        pf_df2_probs2[i] = 0.0f;
    }
    uint32_t ngram_consec_rej = 0u;
    uint32_t ngram_cooldown = 0u;
    uint32_t prev_step_accepted = 0u;
    q4_tlb_init(&tlb,
                (think_close_id >= 0 && (uint32_t)think_close_id < vocab) ? think_close_id : -1,
                in_think, in_think);
    uint32_t forced_pt_idx = 0u;
    const bool has_forced_pt = (gp.forced_post_think_ids != NULL && gp.n_forced_post_think > 0u && in_think);
    #define EMIT_VERIFIED_TOKEN(TOK_ID, LOGITS_ROW) do { \
        int32_t _tid = (TOK_ID); \
        const float *_lrow = (LOGITS_ROW); \
        if (!gp.ignore_eos && q4_tok_is_stop(tok, _tid)) { \
            reason = Q4_FINISH_STOP; finished = true; break; \
        } \
        if (out_tokens && n_gen < (uint32_t)gp.max_tokens) out_tokens[n_gen] = _tid; \
        hist[hist_len++] = _tid; \
        if (sam) q4_sam_push(sam, hist, hist_len); \
        if (sam_spec) (void)q4_sam_spec_extend_one(sam_spec, _tid); \
        if (sam_sess) (void)q4_sam_session_extend_one(sam_sess, _tid); \
        if (fsm) (void)q4_grammar_fsm_advance_token(fsm, _tid); \
        if (frspec_on) (void)q4_engine_frspec_observe(eng, &_tid, 1u, false); \
        n_gen++; \
        size_t _dlen = 0; \
        int _kind = q4_think_stream_push(&tstream, tok, _tid, delta_buf, sizeof(delta_buf), &_dlen); \
        if (_tid == think_close_id || _kind == 2) { \
            in_think = false; last_think_sent_end = false; \
            if (!post_think_started) { \
                post_think_started = true; \
                post_think_start_gen = (_tid == think_close_id) ? n_gen : (n_gen - 1u); \
            } \
        } \
        else if (_kind == 1) { think_toks++; if (_dlen > 0u) last_think_sent_end = spec_text_ends_sentence(delta_buf, _dlen); } \
        (void)q4_tlb_push_token(&tlb, _tid, _kind); \
        if (gp.num_stop_strs > 0 && _kind == 2 && _dlen > 0) { \
            if (_dlen >= sizeof(stop_tail)) { \
                memcpy(stop_tail, delta_buf + _dlen - (sizeof(stop_tail) - 1), sizeof(stop_tail) - 1); \
                stop_tail_len = sizeof(stop_tail) - 1; \
            } else { \
                if (stop_tail_len + _dlen >= sizeof(stop_tail)) { \
                    size_t drop = (stop_tail_len + _dlen) - (sizeof(stop_tail) - 1); \
                    memmove(stop_tail, stop_tail + drop, stop_tail_len - drop); \
                    stop_tail_len -= drop; \
                } \
                memcpy(stop_tail + stop_tail_len, delta_buf, _dlen); \
                stop_tail_len += _dlen; \
            } \
        } \
        double _gs = (double)(q4_now_ns() - td0) * 1e-9; \
        bool _sys_tick = (n_gen == 1 || (n_gen & 7u) == 0); \
        populate_timings(eng, &tm, n_prompt, prompt_s, n_gen, _gs, prefill_miss_wait_ns, cur_mode, \
                         spec_steps, spec_proposed, spec_accepted, _sys_tick); \
        tm.adaptive_k4_cycles = df2_adapt.k4_cycles; \
        tm.adaptive_k6_cycles = df2_adapt.k6_cycles; \
        tm.adaptive_k8_cycles = df2_adapt.k8_cycles; \
        tm.ema_p_hat          = gp.draft_adaptive ? df2_adapt.p_hat : 0.0; \
        tm.tree_cycles        = tree_cycles; \
        tm.tree_fork_hits     = tree_fork_hits; \
        tm.tree_mean_forks    = (tree_cycles > 0ULL) ? ((double)tree_forks_sum / (double)tree_cycles) : 0.0; \
        tm.think_loop_broken  = tlb.broken; \
        tm.dmtp_dual_anchor_steps = dmtp_dual_steps; \
        tm.dmtp_fallback_steps    = dmtp_fb_steps; \
        tm.dfly2_steps            = dfly2_steps; \
        q4_engine_update_live_timings(eng, &tm, true); \
        if (gp.want_logprobs && gp.logprob_cb && _lrow != NULL) { \
            q4_tok_logprob_t _lp; \
            q4_compute_tok_logprob(_lrow, vocab, _tid, gp.top_logprobs, &_lp); \
            gp.logprob_cb(gp.logprob_cb_user, &_lp, _kind, delta_buf, _dlen); \
        } \
        if (cb && !cb(cb_user, _tid, _kind, delta_buf, _dlen, &tm)) { \
            reason = Q4_FINISH_ABORT; finished = true; break; \
        } \
        if (gp.num_stop_strs > 0 && _kind == 2 && \
            tail_matches_stop(stop_tail, stop_tail_len, gp.stop_strs, gp.num_stop_strs)) { \
            reason = Q4_FINISH_STOP; finished = true; break; \
        } \
        if (gp.loop_guard >= 2u && \
            q4_loop_guard_triggered(hist + n_prompt, n_gen, gp.loop_guard)) { \
            reason = Q4_FINISH_STOP; finished = true; break; \
        } \
        if (gp.post_think_loop_guard >= 2u && !in_think && post_think_started && \
            n_gen > post_think_start_gen && \
            q4_post_think_loop_triggered(hist + n_prompt + post_think_start_gen, \
                                         n_gen - post_think_start_gen, \
                                         gp.post_think_loop_guard)) { \
            reason = Q4_FINISH_STOP; finished = true; break; \
        } \
        if (n_gen >= (uint32_t)gp.max_tokens) { \
            reason = Q4_FINISH_LENGTH; finished = true; break; \
        } \
    } while (0)

    EMIT_VERIFIED_TOKEN(cur_tok, target_logits);

    while (!finished) {
        if (bonus_eng_job >= 0 && q4_engine_engram(eng)) {
            (void)q4_engram_wait(q4_engine_engram(eng), bonus_eng_job);
            bonus_eng_job = -1;
        }
        if (q4_engine_abort_requested(eng)) { reason = Q4_FINISH_ABORT; break; }
        /* #1492: Cancel-aware NDK AThermalManager guard (0 ms < SEVERE; <=5 ms cancel wakeup >= SEVERE) */
        q4_thermal_guard_t *tguard = q4_engine_thermal_guard(eng);
        if (tguard &&
            q4_thermal_guard_check_and_cooldown(tguard, q4_engine_abort_flag_ptr(eng),
                                                NULL, NULL, NULL) == Q4_THERMAL_CANCELLED) {
            reason = Q4_FINISH_ABORT;
            break;
        }
        uint32_t rem = (uint32_t)gp.max_tokens - n_gen;

        /* Select mode and draft length for this step */
        uint32_t dn = 0;
        double cur_hit_pct = 0.0;
        double adapt_8gb_hit_pct = -1.0; /* < 0.0 = no telemetry; 0.0 = genuine 100% UFS miss */
        const bool want_legacy_hit_pct = (gp.spec_mode == Q4_SPEC_AUTO || gp.hybrid_spec ||
                                          may_ngram || gp.draft_adaptive);
        if ((want_legacy_hit_pct || adapt_8gb.ufs_spill_active) &&
            q4_engine_ecache(eng)) {
            q4_expert_cache_stats_t ecs;
            q4_ecache_get_stats(q4_engine_ecache(eng), &ecs);
            if (ecs.turn_lookups > 0) {
                if (want_legacy_hit_pct) {
                    cur_hit_pct = (ecs.turn_hit_rate_pct > 0.0) ? ecs.turn_hit_rate_pct : 1e-6;
                }
                adapt_8gb_hit_pct = ecs.turn_hit_rate_pct;
            }
            /* #1630 EG-A8 (unsloth#24543): Track recent per-step delta MoE cache hit rate for
             * --spec auto Disk-Spill Stand-Down (0 change when --spec dflash2 forced or >=70%). */
            if (gp.spec_mode == Q4_SPEC_AUTO && ecs.turn_lookups > prev_ec_lookups) {
                uint64_t d_l = ecs.turn_lookups - prev_ec_lookups;
                uint64_t d_h = (ecs.turn_hits >= prev_ec_hits) ? (ecs.turn_hits - prev_ec_hits) : 0ULL;
                double step_hit_pct = (d_h > 0ULL) ? (100.0 * (double)d_h / (double)d_l) : 1e-6;
                prev_ec_lookups = ecs.turn_lookups;
                prev_ec_hits    = ecs.turn_hits;
                (void)q4_spec_spill_guard_observe(&spill_guard, step_hit_pct);
            }
        }
        uint32_t sam_cap = q4_sam_adaptive_cap(gp.sam_max_k, sam_chained, cur_hit_pct);
        if (sam_cap > alloc_sam_cap) sam_cap = alloc_sam_cap;
        if (gp.spec_mode == Q4_SPEC_OFF) {
            cur_mode = Q4_SPEC_OFF; dn = 0;
        } else if (gp.spec_mode == Q4_SPEC_MTP && hw->has_mtp) {
            cur_mode = Q4_SPEC_MTP;
            if (gp.draft_n > 0) dn = (uint32_t)gp.draft_n;
            else if (gp.hybrid_spec) dn = q4_hybridspec_choose_m(ema_acc, cur_hit_pct, Q4_MAX_DRAFT_K - 1u);
            else dn = 2u; /* Dec 7 MTP default=2; supports d1..d7 (#204) */
            if (dn > Q4_MAX_DRAFT_K - 1u) dn = Q4_MAX_DRAFT_K - 1u;
        } else if (gp.spec_mode == Q4_SPEC_DMTP && hw->has_dflash2 && hw->has_mtp) {
            cur_mode = Q4_SPEC_DMTP;
            dn = (gp.draft_n > 0) ? (uint32_t)gp.draft_n : 4u;
            if (dn > Q4_DF_MAX_DRAFT) dn = Q4_DF_MAX_DRAFT;
        } else if (gp.spec_mode == Q4_SPEC_DFLY2 && hw->has_dfly2) {
            cur_mode = Q4_SPEC_DFLY2;
            dn = (gp.draft_n > 0) ? (uint32_t)gp.draft_n : Q4_DFLY2_MAX_DRAFT;
            if (dn > Q4_DFLY2_MAX_DRAFT) dn = Q4_DFLY2_MAX_DRAFT;
        } else if ((gp.spec_mode == Q4_SPEC_DFLASH2 || gp.spec_mode == Q4_SPEC_DMTP) && hw->has_dflash2) {
            cur_mode = Q4_SPEC_DFLASH2;
            uint32_t max_ctx = q4_engine_max_context(eng);
            uint32_t ctx_rem = (max_ctx > pos) ? (max_ctx - pos) : 0u;
            dn = q4_spec_choose_df2_draft_n(&gp, tree_cap_ok, &df2_adapt, rem, ctx_rem,
                                            ema_acc, cur_hit_pct, 3u);
            if (gp.draft_adaptive && !tree_cap_ok && gp.draft_n == 0) {
                uint32_t occ = q4_hazard_k_occ_bucket(cur_hit_pct);
                uint32_t hk  = q4_hazard_k_guard_choose_draft_n(&hazard_guard, occ, 7u, rem, ctx_rem, 0u, NULL);
                dn = hk;
            }
        } else if (gp.spec_mode == Q4_SPEC_DMTP && hw->has_mtp) {
            cur_mode = Q4_SPEC_MTP;
            dn = (gp.draft_n > 0) ? (uint32_t)gp.draft_n : 2u;
            if (dn > Q4_MAX_DRAFT_K - 1u) dn = Q4_MAX_DRAFT_K - 1u;
        } else if (gp.spec_mode == Q4_SPEC_SAM) {
            cur_mode = Q4_SPEC_SAM;
            if (greedy && sam_spec) {
                dn = (gp.draft_n > 0) ? (uint32_t)gp.draft_n : 6u;
                if (dn > Q4_MAX_DRAFT_K) dn = Q4_MAX_DRAFT_K;
            } else {
                dn = 0u; /* 0-ULP exact greedy parity guard */
            }
        } else if (gp.spec_mode == Q4_SPEC_NGRAM) {
            cur_mode = Q4_SPEC_NGRAM;
            if (greedy) {
                dn = (gp.draft_n > 0) ? (uint32_t)gp.draft_n : sam_cap;
                if (dn > sam_cap) dn = sam_cap;
            } else {
                dn = 0; /* Lossless guard: SAM/n-gram self-speculation requires greedy argmax verify */
            }
        } else if (gp.spec_mode == Q4_SPEC_AUTO) {
            /* #255: calibrate 1 plain K=1 step once so dynamic EMA has exact live off_ms baseline */
            if (scost.n_off == 0u && has_model_draft && rem > 2u) {
                cur_mode = Q4_SPEC_OFF; dn = 0u;
            } else {
                q4_spec_auto_choose_cost(hw, cur_hit_pct, ema_acc, &scost, gp.hybrid_spec, &cur_mode, &dn);
                if (gp.draft_n > 0 && cur_mode != Q4_SPEC_OFF &&
                    !(cur_mode == Q4_SPEC_DFLASH2 && (tree_cap_ok || gp.draft_adaptive))) {
                    dn = (uint32_t)gp.draft_n;
                    uint32_t cap_m = (cur_mode == Q4_SPEC_DFLASH2) ? 7u : (Q4_MAX_DRAFT_K - 1u);
                    if (dn > cap_m) dn = cap_m;
                } else {
                    /* Wave-9 A3: rolling-accept MTP <-> DFlash2 hysteresis (<45% or Q4LP -> MTP; >=55% -> DF2 K=4) */
                    q4_spec_hybrid_hyst_apply(&hybrid_hyst, hw, active_loop_mode, &cur_mode, &dn);
                    if (cur_mode == Q4_SPEC_DFLASH2 && (tree_cap_ok || gp.draft_adaptive)) {
                        uint32_t max_ctx = q4_engine_max_context(eng);
                        uint32_t ctx_rem = (max_ctx > pos) ? (max_ctx - pos) : 0u;
                        dn = q4_spec_choose_df2_draft_n(&gp, tree_cap_ok, &df2_adapt, rem, ctx_rem,
                                                        ema_acc, cur_hit_pct, dn);
                    } else if (gp.draft_n > 0 && cur_mode == Q4_SPEC_MTP) {
                        dn = (uint32_t)gp.draft_n;
                        if (dn > Q4_MAX_DRAFT_K - 1u) dn = Q4_MAX_DRAFT_K - 1u;
                    }
                }
            }
            if (cur_mode == Q4_SPEC_OFF && !has_model_draft && greedy && sam_spec) {
                cur_mode = Q4_SPEC_SAM;
                dn = (gp.draft_n > 0) ? (uint32_t)gp.draft_n : 6u;
                if (dn > Q4_MAX_DRAFT_K) dn = Q4_MAX_DRAFT_K;
            } else if (cur_mode == Q4_SPEC_OFF && scost.n_off > 0u && gp.ngram_first && greedy) {
                cur_mode = Q4_SPEC_NGRAM;
                dn = (gp.draft_n > 0) ? (uint32_t)gp.draft_n : sam_cap;
                if (dn > sam_cap) dn = sam_cap;
            }
            /* #1630 EG-A8 (unsloth#24543): Apply progressive K=8->4->2->1 disk-spill stand-down
             * strictly under --spec auto (never alters forced --spec dflash2 or hit >= 70%). */
            if (scost.n_off > 0u) {
                q4_spec_spill_guard_apply(&spill_guard, gp.spec_mode, &cur_mode, &dn);
            }
            /* #1744 EG-B5: --spec auto long-context crossover (<32K DFlash2+Astra-Tree, >=32K DFly2,
             * or DFly2 standalone when only --dfly2 is loaded; 0-byte diff when !hw->has_dfly2). */
            if (hw->has_dfly2) {
                cur_mode = q4_spec_resolve_auto_dfly2_crossover(hw, pos, cur_mode, &dn, NULL);
                if (cur_mode == Q4_SPEC_DFLY2 && gp.draft_n > 0) {
                    uint32_t cap_dy = (uint32_t)gp.draft_n;
                    if (cap_dy > Q4_DFLY2_MAX_DRAFT) cap_dy = Q4_DFLY2_MAX_DRAFT;
                    dn = cap_dy;
                }
            }
        } else if (gp.ngram_first && greedy) {
            cur_mode = Q4_SPEC_NGRAM;
            dn = (gp.draft_n > 0) ? (uint32_t)gp.draft_n : sam_cap;
            if (dn > sam_cap) dn = sam_cap;
        } else {
            cur_mode = Q4_SPEC_OFF; dn = 0;
        }

        if (dn >= rem) dn = (rem > 1) ? (rem - 1) : 0;
        /* Wave-6 §2.3: Loop-Aware Strict margin draft gating when Q4LP loop is active */
        float eff_reach_min = gp.draft_reach_min;
        if (active_loop_mode != Q4_LOOP_OFF && cur_mode != Q4_SPEC_OFF && dn > 0u) {
            q4_loop_apply_spec_gate(active_loop_mode, ema_acc, gp.draft_reach_min, dn,
                                    &adapt_ctrl, &eff_reach_min, &dn);
        }
        double last_hit_pct = 0.0;
        if (gp.spec_mode == Q4_SPEC_AUTO && q4_engine_ecache(eng)) {
            q4_expert_cache_stats_t ecs;
            q4_ecache_get_stats(q4_engine_ecache(eng), &ecs);
            if (ecs.turn_lookups > 0) last_hit_pct = ecs.turn_hit_rate_pct;
        }
        /* B8 + v2.0 (#1222) + #1469: force deterministic </think> transition when thinking budget
         * expires OR Qwen4 think loop-breaker triggers strictly inside <think>! */
        bool tlb_force_close   = q4_tlb_should_inject_close(&tlb);
        bool think_loop_escape = (in_think && think_toks >= 48u &&
                                  (gp.thinking_budget > 0 || gp.loop_guard >= 2u) &&
                                  think_close_id >= 0 && (uint32_t)think_close_id < vocab &&
                                  q4_think_loop_escape_triggered(hist + n_prompt, n_gen));
        bool force_think_close = ((gp.thinking_budget > 0 && in_think &&
                                   think_toks >= (uint32_t)gp.thinking_budget &&
                                   think_close_id >= 0 && (uint32_t)think_close_id < vocab) ||
                                  think_loop_escape || tlb_force_close);
        bool force_post_think  = (has_forced_pt && !in_think &&
                                  forced_pt_idx < gp.n_forced_post_think &&
                                  gp.forced_post_think_ids[forced_pt_idx] >= 0 &&
                                  (uint32_t)gp.forced_post_think_ids[forced_pt_idx] < vocab);
        const bool soft_land_active =
            (in_think && !force_think_close && gp.thinking_budget > 0 &&
             think_close_id >= 0 && (uint32_t)think_close_id < vocab &&
             q4_sampler_think_soft_landing_bias(think_toks, (uint32_t)gp.thinking_budget,
                                                gp.think_soft_landing_window,
                                                last_think_sent_end) > 0.0f);
        if (force_think_close || force_post_think || soft_land_active) dn = 0;
        else if (has_forced_pt && in_think) dn = 0; /* stop cleanly on exact </think> boundary */
        else if (gp.thinking_budget > 0 && in_think) {
            uint32_t trem = (uint32_t)gp.thinking_budget - think_toks;
            if (dn >= trem) dn = (trem > 1u) ? (trem - 1u) : 0u;
        }
        /* v2.0 M6: Lossless pre-verify MoE-Spec expert-union budget cap (only in auto/adaptive
         * budget mode when live cache telemetry is present; never overrides explicit --draft-n
         * or the dedicated 8 GB AL-gated UFS-spill adaptive-K controller below). */
        const bool use_8gb_adapt_k = (adapt_8gb.ufs_spill_active &&
                                      (cur_mode == Q4_SPEC_DFLASH2 || cur_mode == Q4_SPEC_DFLY2));
        if (dn > 0u && gp.draft_n == 0 && cur_hit_pct > 0.0 && !use_8gb_adapt_k) {
            const bool allow_k12 = (cur_mode == Q4_SPEC_NGRAM);
            uint32_t max_b = q4_moe_spec_budget_max_k(&moe_budget, cur_hit_pct,
                                                      init_sys.mem_total_mb, allow_k12);
            if (max_b <= 1u) {
                dn = 0u;
                moe_budget.budget_trims++;
            } else if (dn > max_b - 1u) {
                dn = max_b - 1u;
                moe_budget.budget_trims++;
            }
        }
        /* Harmony V7 8 GB AL-Gated Adaptive K in {8, 4, 2, 1} UFS-spill guard
         * (active ONLY in UFS-spill / <= 8 GB budget mode; 100% untouched on 16 GB full-resident!) */
        if (adapt_8gb.ufs_spill_active && dn > 0u && gp.draft_n == 0 &&
            (cur_mode == Q4_SPEC_DFLASH2 || cur_mode == Q4_SPEC_DFLY2)) {
            dn = q4_8gb_adapt_k_cap_draft_n(&adapt_8gb, adapt_8gb_hit_pct, dn);
        }

        if (cur_mode == Q4_SPEC_OFF || dn == 0) {
            pf_df2_valid     = false;
            pf_df2_has_top2  = false;
            pf_df2_has_astra = false;
            /* Plain K=1 decode (Wave-9 A3: inline DSP greedy argmax when eligible -> 0 logits copy!) */
            uint64_t t_k1_0 = q4_now_ns();
            int32_t k1_inline_tok = 0;
            bool used_k1_inline = false;
            if (k1_greedy_inline && !force_think_close && !force_post_think && !soft_land_active) {
                if (q4_engine_forward_greedy(eng, &cur_tok, 1, pos,
                                             hist, hist_len, false, may_model_spec,
                                             &k1_inline_tok, NULL) != 0) {
                    reason = Q4_FINISH_ERROR; break;
                }
                used_k1_inline = true;
            } else if (q4_engine_forward(eng, &cur_tok, 1, pos,
                                         hist, hist_len, false, may_model_spec, target_logits) != 0) {
                reason = Q4_FINISH_ERROR; break;
            }
            double k1_ms = (double)(q4_now_ns() - t_k1_0) * 1e-6;
            if (gp.draft_adaptive) {
                q4_hazard_k_guard_record(&hazard_guard, q4_hazard_k_occ_bucket(cur_hit_pct), 0u, 0u, k1_ms);
            }
            if (adapt_8gb.ufs_spill_active &&
                (gp.spec_mode == Q4_SPEC_DFLASH2 || gp.spec_mode == Q4_SPEC_DFLY2 || gp.spec_mode == Q4_SPEC_AUTO)) {
                q4_8gb_adapt_k_observe_ar_step(&adapt_8gb, adapt_8gb_hit_pct);
            }
            if (gp.spec_mode == Q4_SPEC_AUTO) {
                if (hw->has_dflash2 && !scost.df_disabled &&
                    !(hw->has_dfly2 && pos >= Q4_DFLY2_AUTO_CROSSOVER_POS)) {
                    (void)q4_engine_dflash2_ingest(eng, 1u, pos);
                }
                q4_spec_cost_record(&scost, Q4_SPEC_OFF, 0.0, k1_ms, 0u, 0u);
            }
            pos += 1;
            spec_steps++;
            if (force_think_close) {
                cur_tok = think_close_id;
                if (tlb_force_close) {
                    q4_tlb_mark_injected(&tlb);
                } else if (think_loop_escape) {
                    tlb.broken   = true;
                    tlb.in_think = false;
                }
            } else if (force_post_think) {
                cur_tok = gp.forced_post_think_ids[forced_pt_idx++];
            } else if (used_k1_inline) {
                cur_tok = k1_inline_tok;
                if (in_think && gp.think_eos_ban &&
                    spec_is_think_banned_tok(tok, cur_tok, gp.ignore_eos, tool_open_id, tool_close_id) &&
                    think_close_id >= 0 && (uint32_t)think_close_id < vocab) {
                    cur_tok = think_close_id;
                }
            } else {
                spec_apply_think_controls(target_logits, vocab, in_think, gp.think_eos_ban,
                                          think_eos_ids, n_think_eos, think_close_id,
                                          think_toks, gp.thinking_budget,
                                          gp.think_soft_landing_window, last_think_sent_end);
                cur_tok = spec_sample_row_fsm(fsm, target_logits, vocab, &gp.sample, hist, hist_len, &rng, greedy);
            }
            EMIT_VERIFIED_TOKEN(cur_tok, target_logits);
            continue;
        }

        /* ---- Draft `dn` candidate tokens ---- */
        int32_t drafts[Q4_MAX_VERIFY_K];
        uint32_t actual_dn = 0;
        bool used_ngram = false;
        bool used_tier0 = false;
        bool used_tree_verify = false;
        bool had_fork_opp = false;
        int32_t step_runner_up[7];
        for (uint32_t ri = 0u; ri < 7u; ri++) step_runner_up[ri] = -1;
        q4_spec_tree_t step_tree;
        memset(&step_tree, 0, sizeof(step_tree));
        double step_draft_ms = 0.0;

        if (cur_mode == Q4_SPEC_SAM && (sam_spec || sam_sess)) {
            uint32_t reb_dn = (gp.draft_n > 0) ? dn : q4_sam_rebound_width(&sam_rebound);
            if (reb_dn > dn) reb_dn = dn;
            uint32_t ng_got = 0u;
            if (sam_sess) {
                ng_got = q4_sam_session_draft(sam_sess, 2u, drafts, reb_dn, NULL, NULL);
            }
            if (ng_got == 0u && sam_spec) {
                ng_got = q4_sam_spec_draft(sam_spec, 2u, drafts, reb_dn);
            }
            for (uint32_t d = 0; d < ng_got; d++) {
                actual_dn++;
                if (!gp.ignore_eos && q4_tok_is_stop(tok, drafts[d])) break; /* B6 */
            }
            used_ngram = (actual_dn > 0u);
        } else if (cur_mode == Q4_SPEC_NGRAM) {
            uint32_t ng_got = sam ? q4_sam_draft(sam, hist, hist_len, dn, 2u, drafts)
                                  : q4_ngram_draft(hist, hist_len, dn, 2u, 8u, drafts);
            for (uint32_t d = 0; d < ng_got; d++) {
                actual_dn++;
                if (!gp.ignore_eos && q4_tok_is_stop(tok, drafts[d])) break; /* B6 */
            }
            used_ngram = (actual_dn > 0u);
        } else if (gp.ngram_first && (greedy || cur_mode != Q4_SPEC_NGRAM)) {
            uint32_t ng_cap = sam_cap;
            if (!greedy && ng_cap > Q4_MAX_DRAFT_K - 1u) ng_cap = Q4_MAX_DRAFT_K - 1u;
            if (ng_cap >= rem) ng_cap = (rem > 1u) ? (rem - 1u) : 0u;
            if (gp.thinking_budget > 0 && in_think) {
                uint32_t trem = (uint32_t)gp.thinking_budget - think_toks;
                if (ng_cap >= trem) ng_cap = (trem > 1u) ? (trem - 1u) : 0u;
            }
            uint32_t min_ng = 3u;
            if (ngram_cooldown > 0u) {
                ngram_cooldown--;
                min_ng = 8u; /* #281: adaptive suffix cooldown after repeated 0-accept rejects */
            }
            uint32_t ng_got = sam ? q4_sam_draft(sam, hist, hist_len, ng_cap, min_ng, drafts)
                                  : q4_ngram_draft(hist, hist_len, ng_cap, min_ng, 8u, drafts);
            for (uint32_t d = 0; d < ng_got; d++) {
                actual_dn++;
                if (!gp.ignore_eos && q4_tok_is_stop(tok, drafts[d])) break; /* B6 */
            }
            used_ngram = (actual_dn > 0u);
            if (used_ngram) {
                pf_df2_valid     = false;
                pf_df2_has_top2  = false;
                pf_df2_has_astra = false;
            }
            if (used_ngram && cur_mode == Q4_SPEC_DFLASH2 && sam &&
                q4_sam_last_match_len(sam) >= Q4_SAM_SKIP_DF2_MIN_LEN) {
                sam_df2_skips++;
            }
        } else if (eff_sam_skip_df2 && (sam || sam_sess) && cur_mode == Q4_SPEC_DFLASH2) {
            /* #432 (radbrad86 7afbfa4c) + #1307 + #1689 D5: lossless cross-turn session SAM +
             * MobiInfer#382 live EV preemption gate (RelTPS_sam > RelTPS_df2)! */
            uint32_t ng_cap = (dn < sam_cap) ? dn : sam_cap;
            uint32_t reb_w  = q4_sam_rebound_width(&sam_rebound);
            if (reb_w < ng_cap) ng_cap = reb_w;
            if (!greedy && ng_cap > Q4_MAX_DRAFT_K - 1u) ng_cap = Q4_MAX_DRAFT_K - 1u;
            if (ng_cap >= rem) ng_cap = (rem > 1u) ? (rem - 1u) : 0u;
            if (gp.thinking_budget > 0 && in_think) {
                uint32_t trem = (uint32_t)gp.thinking_budget - think_toks;
                if (ng_cap >= trem) ng_cap = (trem > 1u) ? (trem - 1u) : 0u;
            }
            uint32_t sam_ml = 0u;
            uint32_t ng_got = 0u;
            if (sam_sess) {
                ng_got = q4_sam_session_draft(sam_sess, Q4_SAM_SKIP_DF2_MIN_LEN,
                                              drafts, ng_cap, &sam_ml, NULL);
            }
            if (ng_got == 0u && sam) {
                ng_got = q4_sam_try_skip_dflash2(sam, hist, hist_len, ng_cap,
                                                 Q4_SAM_SKIP_DF2_MIN_LEN, drafts);
                sam_ml = q4_sam_last_match_len(sam);
            }
            if (ng_got > 0u && sam_ev_gate.n_df2 >= 2u &&
                !q4_sam_ev_gate_should_preempt(&sam_ev_gate, sam_ml, ng_got, NULL, NULL)) {
                ng_got = 0u;
            }
            for (uint32_t d = 0; d < ng_got; d++) {
                actual_dn++;
                if (!gp.ignore_eos && q4_tok_is_stop(tok, drafts[d])) break; /* B6 */
            }
            if (actual_dn > 0u) {
                used_ngram       = true;
                pf_df2_valid     = false;
                pf_df2_has_top2  = false;
                pf_df2_has_astra = false;
                sam_df2_skips++;
            }
        }

        /* v2.0 M6: Pluggable confidence-gated Tier-0 proposer cascade (SAM -> Tier-0 -> DF2/MTP -> Target).
         * 0 B DDR when unregistered; thermal-gated & 100% lossless target verified when active! */
        if (!used_ngram && greedy && dn > 0u) {
            q4_spec_tier0_proposer_t t0p;
            if (q4_engine_get_tier0_proposer(eng, &t0p) &&
                q4_engine_get_thermal_status(eng) < t0p.max_thermal_status &&
                prev_step_accepted >= t0p.min_prev_accept) {
                uint32_t t0_cap = (dn < t0p.max_draft) ? dn : t0p.max_draft;
                if (t0_cap > Q4_MAX_VERIFY_K - 1u) t0_cap = Q4_MAX_VERIFY_K - 1u;
                int32_t t0_toks[Q4_MAX_VERIFY_K];
                float   t0_probs[Q4_MAX_VERIFY_K];
                uint32_t t0_got = 0u;
                uint64_t t_t0 = q4_now_ns();
                if (t0p.draft_fn(t0p.ctx, cur_tok, pos, hist, hist_len, t0_cap,
                                 t0_toks, t0_probs, &t0_got) == 0 && t0_got > 0u) {
                    if (t0_got > t0_cap) t0_got = t0_cap;
                    double psum = 0.0;
                    bool probs_ok = true;
                    for (uint32_t d = 0u; d < t0_got; d++) {
                        if (!isfinite(t0_probs[d]) || t0_probs[d] < 0.0f) { probs_ok = false; break; }
                        psum += (double)t0_probs[d];
                    }
                    double mean_p = probs_ok ? (psum / (double)t0_got) : 0.0;
                    if (probs_ok && mean_p >= (double)t0p.min_mean_prob) {
                        for (uint32_t d = 0u; d < t0_got; d++) {
                            if (t0_toks[d] < 0 || (uint32_t)t0_toks[d] >= vocab) break;
                            drafts[actual_dn++] = t0_toks[d];
                            if (!gp.ignore_eos && q4_tok_is_stop(tok, t0_toks[d])) break;
                        }
                        if (actual_dn > 0u) {
                            used_tier0       = true;
                            pf_df2_valid     = false;
                            pf_df2_has_top2  = false;
                            pf_df2_has_astra = false;
                            step_draft_ms = (double)(q4_now_ns() - t_t0) * 1e-6;
                        }
                    }
                }
            }
        }

        uint64_t couple_seeds[Q4_MAX_VERIFY_K];
        memset(couple_seeds, 0, sizeof(couple_seeds));
        const bool use_coupled_t = (!greedy && gp.coupled_sampling && !fsm);

        if (!used_ngram && !used_tier0 && cur_mode == Q4_SPEC_MTP) {
            pf_df2_valid     = false;
            pf_df2_has_top2  = false;
            pf_df2_has_astra = false;
            uint64_t t_dr0 = q4_now_ns();
            int32_t dprev = cur_tok;
            for (uint32_t d = 0; d < dn; d++) {
                float *drow = draft_logits + (size_t)d * vocab;
                if (q4_engine_mtp_draft(eng, dprev, pos + d, d, drow) != 0) break;
                int32_t dtok;
                if (use_coupled_t) {
                    couple_seeds[d] = q4_rng_next_u64(&rng);
                    dtok = q4_sample_token_coupled(drow, vocab, NULL, &draft_sample,
                                                   hist, hist_len + d, couple_seeds[d]);
                } else {
                    dtok = q4_sample_token(drow, vocab, &draft_sample, hist, hist_len + d, &rng);
                }
                drafts[d] = dtok;
                hist[hist_len + d] = dtok;
                dprev = dtok;
                actual_dn++;
                if (!gp.ignore_eos && q4_tok_is_stop(tok, dtok)) break;
            }
            step_draft_ms = (double)(q4_now_ns() - t_dr0) * 1e-6;
        } else if (!used_ngram && !used_tier0 && cur_mode == Q4_SPEC_DMTP) {
            /* #1701 D4b (sglang#55468): MTP T1 lookahead + Dual-Anchor DFlash2!
             * 1) Predict 1st lookahead token t_mtp with MTP blk.40 (~1.5 ms).
             * 2) When p1(t_mtp) >= dmtp_conf_min (default 0.65), dual-anchor DFlash2 on
             *    [cur_tok, t_mtp, MASK...] with exact lossless verification (0.0 bias on
             *    both greedy & Coupled Sampling!).
             * 3) Below threshold or on MTP failure/EOS, seamlessly fall back to standard DFlash2! */
            pf_df2_valid     = false;
            pf_df2_has_top2  = false;
            pf_df2_has_astra = false;
            uint64_t t_dr0 = q4_now_ns();
            const float eff_t = (draft_sample.temperature > 0.0f) ? draft_sample.temperature : 1.0f;
            int32_t  t_mtp = -1;
            float    p1_mtp = 0.0f;
            bool     mtp_ok = false;
            uint64_t mtp_seed0 = 0ULL;
            if (q4_engine_mtp_draft(eng, cur_tok, pos, 0u, draft_logits) == 0) {
                if (greedy) {
                    t_mtp = spec_sample_row_fsm(fsm, draft_logits, vocab, &draft_sample,
                                                hist, hist_len, &rng, true);
                } else if (use_coupled_t) {
                    mtp_seed0 = q4_rng_next_u64(&rng);
                    t_mtp = q4_sample_token_coupled(draft_logits, vocab, NULL, &draft_sample,
                                                    hist, hist_len, mtp_seed0);
                } else {
                    t_mtp = spec_sample_row_fsm(fsm, draft_logits, vocab, &draft_sample,
                                                hist, hist_len, &rng, false);
                }
                if (t_mtp >= 0 && (uint32_t)t_mtp < vocab) {
                    p1_mtp = q4_spec_logit_prob(draft_logits, vocab, t_mtp, eff_t);
                    mtp_ok = true;
                }
            }
            const bool mtp_is_stop = (mtp_ok && !gp.ignore_eos && q4_tok_is_stop(tok, t_mtp));
            const bool do_dual = (mtp_ok && !mtp_is_stop &&
                                  q4_dmtp_should_dual_anchor(p1_mtp, gp.dmtp_conf_min, hw->has_dflash2, dn));
            if (do_dual) {
                int32_t tail_toks[Q4_MAX_DRAFT_K];
                for (uint32_t i = 0u; i < Q4_MAX_DRAFT_K; i++) tail_toks[i] = -1;
                spec_sync_df2_grammar_mask(eng, fsm, vocab);
                if (q4_engine_dflash2_draft_dual_anchor(
                        eng, cur_tok, t_mtp, pos, dn,
                        greedy ? NULL : (draft_logits + (size_t)vocab),
                        greedy ? tail_toks : NULL, NULL) == 0) {
                    drafts[0] = t_mtp;
                    if (use_coupled_t) couple_seeds[0] = mtp_seed0;
                    hist[hist_len] = t_mtp;
                    actual_dn = 1u;
                    const uint32_t n_tail = dn - 1u;
                    for (uint32_t ti = 0u; ti < n_tail; ti++) {
                        int32_t dt = -1;
                        if (greedy && tail_toks[ti] >= 0 && (uint32_t)tail_toks[ti] < vocab) {
                            dt = tail_toks[ti];
                        } else if (!greedy) {
                            float *drow = draft_logits + (size_t)(1u + ti) * vocab;
                            if (use_coupled_t) {
                                couple_seeds[1u + ti] = q4_rng_next_u64(&rng);
                                dt = q4_sample_token_coupled(drow, vocab, NULL, &draft_sample,
                                                             hist, hist_len + 1u + ti, couple_seeds[1u + ti]);
                            } else {
                                dt = spec_sample_row_fsm(fsm, drow, vocab, &draft_sample,
                                                         hist, hist_len + 1u + ti, &rng, false);
                            }
                        }
                        if (dt < 0 || (uint32_t)dt >= vocab) break;
                        drafts[actual_dn] = dt;
                        hist[hist_len + actual_dn] = dt;
                        actual_dn++;
                        if (!gp.ignore_eos && q4_tok_is_stop(tok, dt)) break;
                    }
                    dmtp_dual_steps++;
                }
            }
            if (actual_dn == 0u) {
                /* Automatic fallback to standard single-anchor DFlash2 (or 1-tok MTP stop) */
                dmtp_fb_steps++;
                if (mtp_is_stop) {
                    drafts[0] = t_mtp;
                    if (use_coupled_t) couple_seeds[0] = mtp_seed0;
                    actual_dn = 1u;
                } else {
                    int32_t fb_toks[Q4_MAX_DRAFT_K];
                    for (uint32_t i = 0u; i < Q4_MAX_DRAFT_K; i++) fb_toks[i] = -1;
                    spec_sync_df2_grammar_mask(eng, fsm, vocab);
                    if (q4_engine_dflash2_draft_ex(eng, cur_tok, pos, dn,
                                                   greedy ? NULL : draft_logits,
                                                   greedy ? fb_toks : NULL, NULL) == 0) {
                        for (uint32_t d = 0u; d < dn; d++) {
                            int32_t dt = -1;
                            if (greedy && fb_toks[d] >= 0 && (uint32_t)fb_toks[d] < vocab) {
                                dt = fb_toks[d];
                            } else if (!greedy) {
                                float *drow = draft_logits + (size_t)d * vocab;
                                if (use_coupled_t) {
                                    couple_seeds[d] = q4_rng_next_u64(&rng);
                                    dt = q4_sample_token_coupled(drow, vocab, NULL, &draft_sample,
                                                                 hist, hist_len + d, couple_seeds[d]);
                                } else {
                                    dt = spec_sample_row_fsm(fsm, drow, vocab, &draft_sample,
                                                             hist, hist_len + d, &rng, false);
                                }
                            }
                            if (dt < 0 || (uint32_t)dt >= vocab) break;
                            drafts[actual_dn] = dt;
                            hist[hist_len + actual_dn] = dt;
                            actual_dn++;
                            if (!gp.ignore_eos && q4_tok_is_stop(tok, dt)) break;
                        }
                    }
                }
            }
            step_draft_ms = (double)(q4_now_ns() - t_dr0) * 1e-6;
        } else if (!used_ngram && !used_tier0 && cur_mode == Q4_SPEC_DFLY2) {
            /* #1744 EG-B5: Q4DY DFly2 zero-KV QSA drafter (0 B/tok drafter KV, 1x Stage-B W2
             * shortlist + 7x Stage-C exact row rerank + EG-A5 grammar_mask_vaddr, 0.0 TV verify!) */
            pf_df2_valid     = false;
            pf_df2_has_top2  = false;
            pf_df2_has_astra = false;
            uint64_t t_dr0 = q4_now_ns();
            int32_t dy_toks[Q4_MAX_DRAFT_K];
            float   dy_probs[Q4_MAX_DRAFT_K];
            for (uint32_t d = 0u; d < Q4_MAX_DRAFT_K; d++) {
                dy_toks[d]  = -1;
                dy_probs[d] = 1.0f;
            }
            uint32_t req_dy = (dn > Q4_DFLY2_MAX_DRAFT) ? Q4_DFLY2_MAX_DRAFT : dn;
            spec_sync_df2_grammar_mask(eng, fsm, vocab);
            if (q4_engine_dfly2_draft(eng, cur_tok, pos, req_dy, 0u /* engine configured shortlist_m */,
                                      dy_toks, dy_probs, NULL, NULL) == 0) {
                for (uint32_t d = 0u; d < req_dy; d++) {
                    if (dy_toks[d] < 0 || (uint32_t)dy_toks[d] >= vocab) break;
                    drafts[actual_dn++] = dy_toks[d];
                    if (!gp.ignore_eos && q4_tok_is_stop(tok, dy_toks[d])) break; /* B6 */
                }
                if (actual_dn > 0u) dfly2_steps++;
            }
            step_draft_ms = (double)(q4_now_ns() - t_dr0) * 1e-6;
        } else if (!used_ngram && !used_tier0 && cur_mode == Q4_SPEC_DFLASH2) {
            /* DFlash2 parallel block draft (up to 7 proposals conditioned on target taps) */
            uint64_t t_dr0 = q4_now_ns();
            int32_t sel_toks[Q4_MAX_DRAFT_K];
            float   sel_probs[Q4_MAX_DRAFT_K];
            for (uint32_t d = 0; d < Q4_MAX_DRAFT_K; d++) {
                sel_toks[d]  = -1;
                sel_probs[d] = 1.0f;
            }
            const bool use_reach = (eff_reach_min > 0.0f && isfinite(eff_reach_min));
            const float reach_temp = (draft_sample.temperature > 0.0f) ? draft_sample.temperature
                                   : ((gp.sample.temperature > 0.0f) ? gp.sample.temperature : 1.0f);
            double ds_t_draft = 15.0;
            double ds_t_ver[9] = {0};
            double ds_a_hat = 1.0, ds_tau = 1.0, ds_theta = 0.0;
            bool   ds_cut = false;
            if (use_dspark) {
                /* #432 (nefon PR #9): AdaptiveSpecController M=1 (K=2) backoff cap on 0-accept streaks */
                dn = q4_adapt_spec_cap_draft_n(&adapt_ctrl, dn);
                q4_dspark_build_cost_curve(&scost, last_hit_pct, &ds_t_draft, ds_t_ver);
                double d0 = ds_t_draft + ds_t_ver[1];
                ds_theta = (d0 > 0.0) ? (1.0 / d0) : 0.0;
            }
            bool used_prefetched_df2 = false;
            bool have_df2_draft = false;
            const bool want_tree_step = (tree_cap_ok && greedy && dn > 0u);
            if (want_tree_step && astra_cap_ok) {
                bool got_astra = false;
                if (pf_df2_valid && pf_df2_has_astra &&
                    pf_df2_anchor == cur_tok && pf_df2_pos == pos &&
                    pf_df2_astra_tree.k_nodes >= 2u) {
                    step_tree           = pf_df2_astra_tree;
                    got_astra           = true;
                    used_prefetched_df2 = true;
                    have_df2_draft      = true;
                    pf_df2_valid        = false;
                    pf_df2_has_top2     = false;
                    pf_df2_has_astra    = false;
                } else {
                    pf_df2_valid     = false;
                    pf_df2_has_top2  = false;
                    pf_df2_has_astra = false;
                    spec_sync_df2_grammar_mask(eng, fsm, vocab);
                    if (q4_engine_dflash2_draft_astra(eng, cur_tok, pos, dn,
                                                      &step_tree, &got_astra) == 0 && got_astra) {
                        have_df2_draft = true;
                    }
                }
                if (got_astra && step_tree.k_nodes >= 2u) {
                    /* Clamp max depth (max_tokens / thinking_budget / dn) & strip post-EOS descendants */
                    uint32_t max_d = dn;
                    if (max_d >= rem) max_d = (rem > 1u) ? (rem - 1u) : 0u;
                    if (gp.thinking_budget > 0 && in_think) {
                        uint32_t trem = (uint32_t)gp.thinking_budget - think_toks;
                        if (max_d >= trem) max_d = (trem > 1u) ? (trem - 1u) : 0u;
                    }
                    /* EG-A5 + EG-B3: Enforce 100% grammar-exact legality on EVERY Astra-Tree node,
                     * then clamp depth <= max_d and strip descendants of EOS/stop nodes (B6)! */
                    if (fsm) {
                        if (q4_grammar_fsm_prune_tree(fsm, &step_tree, Q4_TREE_MAX_NODES, &step_tree) != 0) {
                            step_tree.k_nodes = 1u;
                        }
                    }
                    if (step_tree.k_nodes >= 2u &&
                        q4_tree_clamp_stop_and_depth(&step_tree, max_d,
                                                     gp.ignore_eos ? NULL : tree_tok_is_stop_cb,
                                                     (void *)tok, &step_tree) != 0) {
                        step_tree.k_nodes = 1u;
                    }
                    if (step_tree.k_nodes >= 2u) {
                        used_tree_verify = true;
                        had_fork_opp     = (step_tree.n_forks > 0u);
                        actual_dn        = step_tree.k_nodes - 1u;
                        for (uint32_t d = 0u; d < actual_dn; d++) {
                            drafts[d] = step_tree.tokens[1u + d];
                        }
                    }
                }
            } else if (want_tree_step) {
                int32_t sel_toks2[Q4_MAX_DRAFT_K];
                float   sel_probs2[Q4_MAX_DRAFT_K];
                for (uint32_t d = 0u; d < Q4_MAX_DRAFT_K; d++) {
                    sel_toks2[d]  = -1;
                    sel_probs2[d] = 0.0f;
                }
                bool have_top2 = false;
                if (pf_df2_valid && !pf_df2_has_astra && pf_df2_anchor == cur_tok &&
                    pf_df2_pos == pos && pf_df2_n >= dn) {
                    for (uint32_t d = 0u; d < dn; d++) {
                        sel_toks[d]   = pf_df2_toks[d];
                        sel_probs[d]  = pf_df2_probs[d];
                        sel_toks2[d]  = pf_df2_has_top2 ? pf_df2_toks2[d] : pf_df2_toks[d];
                        sel_probs2[d] = pf_df2_has_top2 ? pf_df2_probs2[d] : 0.0f;
                    }
                    have_top2 = pf_df2_has_top2;
                    used_prefetched_df2 = true;
                    have_df2_draft = true;
                    pf_df2_valid = false;
                    pf_df2_has_top2 = false;
                    pf_df2_has_astra = false;
                } else {
                    pf_df2_valid = false;
                    pf_df2_has_top2 = false;
                    pf_df2_has_astra = false;
                    spec_sync_df2_grammar_mask(eng, fsm, vocab);
                    have_df2_draft = (q4_engine_dflash2_draft_top2(
                                          eng, cur_tok, pos, dn,
                                          sel_toks, sel_toks2, sel_probs, sel_probs2,
                                          &have_top2) == 0);
                }
                if (have_df2_draft) {
                    /* Clamp spine slots at first EOS/stop token (B6) before building DFS tree */
                    uint32_t valid_slots = 0u;
                    uint32_t t1_u32[7] = {0}, t2_u32[7] = {0};
                    float    p1_arr[7], p2_arr[7];
                    for (uint32_t d = 0u; d < 7u; d++) { p1_arr[d] = 1.0f; p2_arr[d] = 0.0f; }
                    for (uint32_t d = 0u; d < dn && d < 7u; d++) {
                        if (sel_toks[d] < 0 || (uint32_t)sel_toks[d] >= vocab) break;
                        t1_u32[d] = (uint32_t)sel_toks[d];
                        p1_arr[d] = sel_probs[d];
                        if (have_top2 && sel_toks2[d] >= 0 && (uint32_t)sel_toks2[d] < vocab) {
                            t2_u32[d] = (uint32_t)sel_toks2[d];
                            p2_arr[d] = sel_probs2[d];
                            if (sel_toks2[d] != sel_toks[d]) {
                                step_runner_up[d] = sel_toks2[d];
                                if (sel_probs2[d] >= Q4_TREE_FORK_P2_MIN) had_fork_opp = true;
                            }
                        } else {
                            t2_u32[d] = t1_u32[d];
                            p2_arr[d] = 0.0f;
                        }
                        valid_slots++;
                        if (!gp.ignore_eos && q4_tok_is_stop(tok, sel_toks[d])) break;
                    }
                    uint32_t tree_max_nodes = 1u + valid_slots;
                    if (tree_max_nodes > Q4_TREE_MAX_NODES) tree_max_nodes = Q4_TREE_MAX_NODES;
                    if (valid_slots > 0u &&
                        q4_tree_build_spine_budgeted((uint32_t)cur_tok, t1_u32, t2_u32,
                                                     p1_arr, p2_arr, tree_max_nodes,
                                                     &moe_budget, &pred_carry, cur_hit_pct, in_think,
                                                     &step_tree) == 0 &&
                        step_tree.k_nodes >= 2u) {
                        if (fsm) {
                            if (q4_grammar_fsm_prune_tree(fsm, &step_tree, tree_max_nodes, &step_tree) != 0) {
                                step_tree.k_nodes = 1u;
                            }
                        }
                        if (step_tree.k_nodes >= 2u) {
                            used_tree_verify = true;
                            actual_dn = step_tree.k_nodes - 1u;
                            for (uint32_t d = 0u; d < actual_dn; d++) {
                                drafts[d] = step_tree.tokens[1u + d];
                            }
                        }
                    }
                }
            } else {
                if (greedy && pf_df2_valid && !pf_df2_has_astra && pf_df2_anchor == cur_tok &&
                    pf_df2_pos == pos && pf_df2_n >= dn) {
                    for (uint32_t d = 0u; d < dn; d++) {
                        sel_toks[d]  = pf_df2_toks[d];
                        sel_probs[d] = pf_df2_probs[d];
                    }
                    used_prefetched_df2 = true;
                    have_df2_draft = true;
                    pf_df2_valid = false;
                    pf_df2_has_top2 = false;
                    pf_df2_has_astra = false;
                } else {
                    pf_df2_valid = false;
                    pf_df2_has_top2 = false;
                    pf_df2_has_astra = false;
                    spec_sync_df2_grammar_mask(eng, fsm, vocab);
                    have_df2_draft = (q4_engine_dflash2_draft_ex(
                                          eng, cur_tok, pos, dn, draft_logits,
                                          greedy ? sel_toks : NULL,
                                          (greedy && (use_reach || use_dspark)) ? sel_probs : NULL) == 0);
                }
            }
            if (have_df2_draft && !used_tree_verify) {
                double cum_prob = 1.0;
                q4_gfsm_state_t df_fsm_saved;
                uint32_t df_fsm_adv = 0u;
                const bool mask_df_stoch = (!greedy && fsm != NULL);
                if (mask_df_stoch) df_fsm_saved = q4_grammar_fsm_get_state(fsm);
                for (uint32_t d = 0; d < dn; d++) {
                    if (greedy && sel_toks[d] >= 0 && (uint32_t)sel_toks[d] < vocab) {
                        if (use_dspark) {
                            if (!dspark_step_admit((double)sel_probs[d], d, ds_t_draft, ds_t_ver,
                                                   &ds_a_hat, &ds_tau, &ds_theta)) {
                                ds_cut = true;
                                break;
                            }
                        }
                        if (use_reach) {
                            float p_d = sel_probs[d];
                            if (!isfinite(p_d) || p_d > 1.0f) p_d = 1.0f;
                            if (p_d < 0.0f) p_d = 0.0f;
                            cum_prob *= (double)p_d;
                            if (d > 0u && cum_prob < (double)eff_reach_min) break;
                        }
                        drafts[d] = sel_toks[d];
                        actual_dn++;
                        if (!gp.ignore_eos && q4_tok_is_stop(tok, drafts[d])) break; /* B6 */
                        if (use_reach && cum_prob < (double)eff_reach_min) break;
                    } else {
                        float *drow = draft_logits + (size_t)d * vocab;
                        float max_l = 0.0f, inv_t = 1.0f;
                        double sum_e = 0.0;
                        bool have_norm = false;
                        if (use_reach || use_dspark) {
                            have_norm = spec_logit_norm(drow, vocab, reach_temp, &max_l, &inv_t, &sum_e);
                            /* Pre-sample bound using distribution max_p_d (independent of drafts[d] draw -> lossless!) */
                            double max_p_d = have_norm ? (1.0 / sum_e) : 0.5;
                            if (use_dspark) {
                                /* #407 DSpark App. A strict causal break: strictly pre-sample max_p_d, 0 lookahead! */
                                if (!dspark_step_admit(max_p_d, d, ds_t_draft, ds_t_ver,
                                                       &ds_a_hat, &ds_tau, &ds_theta)) {
                                    ds_cut = true;
                                    break;
                                }
                            }
                            if (use_reach && have_norm && d > 0u) {
                                if (cum_prob * max_p_d < (double)eff_reach_min) break;
                            }
                        }
                        if (mask_df_stoch) {
                            drafts[d] = spec_sample_row_fsm(fsm, drow, vocab, &draft_sample,
                                                            hist, hist_len + d, &rng, false);
                            if (q4_grammar_fsm_advance_token(fsm, drafts[d])) df_fsm_adv++;
                        } else if (use_coupled_t) {
                            couple_seeds[d] = q4_rng_next_u64(&rng);
                            drafts[d] = q4_sample_token_coupled(drow, vocab, NULL, &draft_sample,
                                                                hist, hist_len + d, couple_seeds[d]);
                        } else {
                            drafts[d] = q4_sample_token(drow, vocab, &draft_sample, hist, hist_len + d, &rng);
                        }
                        hist[hist_len + d] = drafts[d];
                        actual_dn++;
                        if (!gp.ignore_eos && q4_tok_is_stop(tok, drafts[d])) break; /* B6 */
                        if (use_reach && have_norm) {
                            /* Update reach with kept drafts[d] to gate d+1 (independent of drafts[d+1] -> lossless!) */
                            double p_d = 1.0;
                            if (drafts[d] >= 0 && (uint32_t)drafts[d] < vocab) {
                                float z = (drow[drafts[d]] - max_l) * inv_t;
                                p_d = (z >= -88.0f) ? ((double)expf(z) / sum_e) : 0.0;
                            }
                            if (!isfinite(p_d) || p_d > 1.0) p_d = 1.0;
                            if (p_d < 0.0) p_d = 0.0;
                            cum_prob *= p_d;
                            if (cum_prob < (double)eff_reach_min) break;
                        }
                    }
                }
                if (mask_df_stoch) {
                    if (!q4_grammar_fsm_rollback(fsm, df_fsm_adv)) {
                        q4_grammar_fsm_set_state(fsm, &df_fsm_saved);
                    }
                }
                if (use_dspark) {
                    dspark_steps++;
                    dspark_k_sum += (uint64_t)(1u + actual_dn);
                    if (ds_cut && actual_dn < dn) {
                        dspark_trimmed++;
                        dspark_trimmed_toks += (uint64_t)(dn - actual_dn);
                    }
                }
                /* HeteroSpec (#134) + Wave-9 A3 K in {2,4,8} HMX-tile quantization (lossless verify!) */
                if (gp.spec_mode == Q4_SPEC_AUTO && !use_reach && !use_dspark && !gp.draft_adaptive && actual_dn > 0u) {
                    uint32_t hk = q4_heterospec_choose_k(greedy ? NULL : draft_logits, vocab,
                                                         actual_dn, last_hit_pct, ema_acc);
                    if (hk == 0u) actual_dn = 0u;
                    else if (hk - 1u < actual_dn) actual_dn = hk - 1u;
                }
                if (gp.draft_n == 0 && !use_reach && !gp.draft_adaptive && actual_dn > 0u) {
                    uint32_t qk = q4_spec_quantize_df2_k(1u + actual_dn, ema_acc, &scost);
                    if (qk >= 1u && (qk - 1u) < actual_dn) actual_dn = qk - 1u;
                }
            }
            step_draft_ms = used_prefetched_df2
                          ? pf_df2_draft_ms
                          : ((double)(q4_now_ns() - t_dr0) * 1e-6);
        } else {
            pf_df2_valid     = false;
            pf_df2_has_top2  = false;
            pf_df2_has_astra = false;
        }

        /* v2.1 W4B-2: Inject deterministic forced structural tokens & truncate illegal drafts
         * BEFORE target verify so DFlash2/MTP/SAM never waste verify slots on malformed JSON! */
        uint32_t grammar_ov_mask = 0u;
        uint32_t grammar_n_forced = 0u;
        if (fsm && !used_tree_verify && dn > 0u) {
            uint32_t g_max_dn = dn;
            if (g_max_dn > (uint32_t)(max_k - 1u)) g_max_dn = (uint32_t)(max_k - 1u);
            if (g_max_dn >= rem) g_max_dn = (rem > 1u) ? (rem - 1u) : 0u;
            if (g_max_dn > 0u) {
                actual_dn = q4_grammar_fsm_guide_drafts(fsm, drafts, actual_dn, g_max_dn,
                                                        &grammar_ov_mask, &grammar_n_forced);
            }
        }

        if (actual_dn == 0) {
            /* Fallback to K=1 if draft call declined (or n-gram miss) */
            uint64_t t_fb0 = q4_now_ns();
            int32_t fb_inline_tok = 0;
            bool used_fb_inline = false;
            if (k1_greedy_inline) {
                if (q4_engine_forward_greedy(eng, &cur_tok, 1, pos, hist, hist_len, false, may_model_spec,
                                             &fb_inline_tok, NULL) != 0) {
                    reason = Q4_FINISH_ERROR; break;
                }
                used_fb_inline = true;
            } else if (q4_engine_forward(eng, &cur_tok, 1, pos, hist, hist_len, false, may_model_spec, target_logits) != 0) {
                reason = Q4_FINISH_ERROR; break;
            }
            double fb_ms = (double)(q4_now_ns() - t_fb0) * 1e-6;
            if ((cur_mode == Q4_SPEC_DFLASH2 || cur_mode == Q4_SPEC_DMTP ||
                 (gp.spec_mode == Q4_SPEC_AUTO && cur_mode != Q4_SPEC_DFLY2 &&
                  !scost.df_disabled && !(hw->has_dfly2 && pos >= Q4_DFLY2_AUTO_CROSSOVER_POS))) &&
                hw->has_dflash2) {
                (void)q4_engine_dflash2_ingest(eng, 1u, pos);
            }
            if (gp.spec_mode == Q4_SPEC_AUTO) {
                q4_spec_cost_record(&scost, Q4_SPEC_OFF, 0.0, fb_ms, 0u, 0u);
            }
            if (use_dspark && cur_mode == Q4_SPEC_DFLASH2) {
                q4_dspark_record_timing(&scost, 1u, step_draft_ms, fb_ms);
                if (adapt_ctrl.backoff_rem > 0u) {
                    q4_adapt_spec_record(&adapt_ctrl, 0u, 0u);
                }
            }
            pos += 1;
            spec_steps++;
            if (used_fb_inline) {
                cur_tok = fb_inline_tok;
                if (in_think && gp.think_eos_ban &&
                    spec_is_think_banned_tok(tok, cur_tok, gp.ignore_eos, tool_open_id, tool_close_id) &&
                    think_close_id >= 0 && (uint32_t)think_close_id < vocab) {
                    cur_tok = think_close_id;
                }
            } else {
                spec_apply_think_controls(target_logits, vocab, in_think, gp.think_eos_ban,
                                          think_eos_ids, n_think_eos, think_close_id,
                                          think_toks, gp.thinking_budget,
                                          gp.think_soft_landing_window, last_think_sent_end);
                cur_tok = spec_sample_row_fsm(fsm, target_logits, vocab, &gp.sample, hist, hist_len, &rng, greedy);
            }
            EMIT_VERIFIED_TOKEN(cur_tok, target_logits);
            continue;
        }

        /* Verify block: [cur_tok, drafts[0], ..., drafts[actual_dn - 1]] (size K = 1 + actual_dn) */
        uint64_t t_ver0 = q4_now_ns();
        uint32_t K = used_tree_verify ? step_tree.k_nodes : (1u + actual_dn);
        int32_t verify_in[Q4_MAX_VERIFY_K];
        verify_in[0] = cur_tok;
        if (!used_tree_verify) {
            for (uint32_t d = 0; d < actual_dn; d++) {
                verify_in[1u + d] = drafts[d];
                hist[hist_len + d] = drafts[d]; /* temporary view for Engram 3-gram hashing */
            }
        } else {
            for (uint32_t i = 0u; i < K; i++) verify_in[i] = step_tree.tokens[i];
        }

        const bool use_nomut = q4_engine_supports_nomut_verify(eng);
        const bool ver_greedy_inline = (fsm == NULL) &&
                                       q4_spec_can_use_greedy_inline(greedy, &gp.sample, false, gp.want_logprobs, K);
        const bool need_df2_ingest = (cur_mode == Q4_SPEC_DFLASH2 || cur_mode == Q4_SPEC_DMTP ||
                                      (gp.spec_mode == Q4_SPEC_AUTO && cur_mode != Q4_SPEC_DFLY2 &&
                                       hw->has_dflash2 && !scost.df_disabled &&
                                       !(hw->has_dfly2 && pos >= Q4_DFLY2_AUTO_CROSSOVER_POS)));
        const bool use_fused_spec_cycle = (use_nomut &&
                                           cur_mode != Q4_SPEC_DMTP &&
                                           cur_mode != Q4_SPEC_DFLY2 &&
                                           (ver_greedy_inline || (fsm != NULL && greedy && K <= 8u)) &&
                                           may_model_spec && need_df2_ingest &&
                                           q4_engine_supports_spec_commit_and_draft(eng));
        int32_t ver_greedy_toks[8];
        memset(ver_greedy_toks, 0, sizeof(ver_greedy_toks));
        if (used_tree_verify) {
            if (fsm != NULL) {
                /* EG-A5 + EG-B3: Full-logit tree verify for 100% grammar-exact node masking */
                if (q4_engine_forward_verify_tree(eng, &step_tree, pos,
                                                  hist, hist_len,
                                                  may_model_spec /* capture_taps */,
                                                  false /* taps_dsp_local */,
                                                  target_logits) != 0) {
                    reason = Q4_FINISH_ERROR; break;
                }
            } else if (q4_engine_forward_verify_tree_greedy(eng, &step_tree, pos,
                                                            hist, hist_len,
                                                            may_model_spec /* capture_taps */,
                                                            use_fused_spec_cycle /* taps_dsp_local */,
                                                            ver_greedy_toks, NULL) != 0) {
                reason = Q4_FINISH_ERROR; break;
            }
        } else if (ver_greedy_inline) {
            if (use_nomut) {
                if (q4_engine_forward_verify_greedy_ex(eng, verify_in, K, pos,
                                                       hist, hist_len + actual_dn,
                                                       may_model_spec /* capture_taps */,
                                                       use_fused_spec_cycle /* taps_dsp_local */,
                                                       ver_greedy_toks, NULL) != 0) {
                    reason = Q4_FINISH_ERROR; break;
                }
            } else {
                q4_engine_state_checkpoint(eng, pos);
                if (q4_engine_forward_greedy(eng, verify_in, K, pos,
                                             hist, hist_len + actual_dn,
                                             true /* all_logits */, may_model_spec /* capture_taps */,
                                             ver_greedy_toks, NULL) != 0) {
                    reason = Q4_FINISH_ERROR; break;
                }
            }
        } else if (use_nomut) {
            /* Non-mutating 0-byte-diff verify (saves 60 MiB DeltaNet DDR checkpoint!) */
            if (q4_engine_forward_verify(eng, verify_in, K, pos,
                                         hist, hist_len + actual_dn,
                                         may_model_spec /* capture_taps */, target_logits) != 0) {
                reason = Q4_FINISH_ERROR; break;
            }
        } else {
            q4_engine_state_checkpoint(eng, pos);
            if (q4_engine_forward(eng, verify_in, K, pos,
                                  hist, hist_len + actual_dn,
                                  true /* all_logits */, may_model_spec /* capture_taps */,
                                  target_logits) != 0) {
                reason = Q4_FINISH_ERROR; break;
            }
        }
        spec_steps++;
        spec_proposed += actual_dn;

        /* Exact greedy match (tree or linear) OR lossless speculative rejection sampling */
        uint32_t accepted = 0;
        int32_t next_tok = 0;
        bool rejected = false;
        q4_tree_win_path_t tree_win;
        memset(&tree_win, 0, sizeof(tree_win));

        if (used_tree_verify) {
            int tw_rc;
            if (fsm != NULL) {
                tw_rc = q4_tree_extract_winning_path_logits_ex(&step_tree, target_logits, vocab,
                                                               fsm, &gp.sample, hist, hist_len, &rng, rem,
                                                               in_think, gp.think_eos_ban, think_close_id,
                                                               think_eos_ids, n_think_eos,
                                                               gp.ignore_eos ? NULL : tree_tok_is_stop_cb,
                                                               (void *)tok, &tree_win);
            } else {
                const int32_t tree_tool_bans[2] = { tool_open_id, tool_close_id };
                tw_rc = q4_tree_extract_winning_path_ex2(&step_tree, ver_greedy_toks, rem,
                                                         in_think, gp.think_eos_ban,
                                                         (think_close_id >= 0 && (uint32_t)think_close_id < vocab)
                                                             ? think_close_id : -1,
                                                         tree_tool_bans, 2u,
                                                         gp.ignore_eos ? NULL : tree_tok_is_stop_cb,
                                                         (void *)tok, &tree_win);
            }
            if (tw_rc != 0) {
                reason = Q4_FINISH_ERROR; break;
            }
            tree_cycles++;
            tree_forks_sum += (uint64_t)step_tree.n_forks;
            if (tree_win.took_fork) tree_fork_hits++;
            accepted = tree_win.n_accepted;
            next_tok = tree_win.next_tok;
            rejected = tree_win.hit_eos;
        } else {
            q4_gfsm_state_t ver_fsm_saved;
            uint32_t ver_fsm_adv = 0u;
            if (fsm) ver_fsm_saved = q4_grammar_fsm_get_state(fsm);
            /* #117: Track ver_in_think incrementally across speculative drafts so accepting
             * </think> clears think_eos_ban for subsequent tokens in the same verify batch! */
            bool ver_in_think = in_think;
            for (uint32_t d = 0; d < actual_dn; d++) {
                if (ver_greedy_inline) {
                    int32_t targ = ver_greedy_toks[d];
                    if (ver_in_think && gp.think_eos_ban &&
                        spec_is_think_banned_tok(tok, targ, gp.ignore_eos, tool_open_id, tool_close_id) &&
                        think_close_id >= 0 && (uint32_t)think_close_id < vocab) {
                        targ = think_close_id;
                    }
                    if (targ == drafts[d]) {
                        accepted++;
                        if (drafts[d] == think_close_id) ver_in_think = false;
                    } else {
                        next_tok = targ;
                        rejected = true;
                        break;
                    }
                } else if (greedy) {
                    float *trow = target_logits + (size_t)d * vocab;
                    if (ver_in_think && gp.think_eos_ban) {
                        q4_sampler_apply_think_eos_ban(trow, vocab, true, true, think_eos_ids, n_think_eos);
                    }
                    int32_t targ = spec_sample_row_fsm(fsm, trow, vocab, &gp.sample, hist, hist_len + d, &rng, true);
                    if (targ == drafts[d]) {
                        accepted++;
                        if (drafts[d] == think_close_id) ver_in_think = false;
                        if (fsm && q4_grammar_fsm_advance_token(fsm, drafts[d])) ver_fsm_adv++;
                    } else {
                        next_tok = targ;
                        rejected = true;
                        break;
                    }
                } else {
                    float *trow = target_logits + (size_t)d * vocab;
                    if (ver_in_think && gp.think_eos_ban) {
                        q4_sampler_apply_think_eos_ban(trow, vocab, true, true, think_eos_ids, n_think_eos);
                    }
                    const bool is_grammar_ov = (d < 32u) && ((grammar_ov_mask & (1u << d)) != 0u);
                    const uint64_t *gmask = NULL;
                    int32_t gsingle = -1;
                    if (fsm) {
                        uint32_t gna = 0u;
                        gmask = q4_grammar_fsm_build_mask(fsm, &gna, &gsingle);
                    }
                    if (gsingle >= 0 && (size_t)gsingle < vocab) {
                        memset(p_probs, 0, (size_t)vocab * sizeof(float));
                        p_probs[gsingle] = 1.0f;
                    } else {
                        q4_build_probs_masked(trow, vocab, gmask, &gp.sample, hist, hist_len + d, p_probs);
                    }
                    const float *q_use = NULL;
                    if (!used_ngram && !used_tier0 && cur_mode != Q4_SPEC_DFLY2 &&
                        !is_grammar_ov && gsingle < 0) {
                        const float *drow = draft_logits + (size_t)d * vocab;
                        q4_build_probs_masked(drow, vocab, gmask, &draft_sample, hist, hist_len + d, q_probs);
                        q_use = q_probs;
                    }
                    int32_t chosen = 0;
                    bool acc_step = false;
                    if (use_coupled_t && !used_ngram && !used_tier0 && cur_mode != Q4_SPEC_DFLY2 &&
                        !is_grammar_ov && gsingle < 0) {
                        /* #1689 D6b (tqLLM v3.3.0): Exact zero-bias Exponential-Race / Gumbel-Max
                         * coupled verify sharing couple_seeds[d] with draft (0 bias, high T>0 AL!) */
                        acc_step = q4_spec_coupled_verify_logits(
                            trow, vocab, NULL, &gp.sample, hist, hist_len + d,
                            drafts[d], couple_seeds[d], &chosen);
                    } else if (gp.coupled_sampling) {
                        acc_step = q4_spec_coupled_sample(
                            p_probs, q_use, vocab, drafts[d], couple_seeds[d], &rng, &chosen);
                    } else {
                        acc_step = q4_spec_reject_sample(
                            p_probs, q_use, vocab, drafts[d], &rng, &chosen);
                    }
                    if (acc_step) {
                        accepted++;
                        if (drafts[d] == think_close_id) ver_in_think = false;
                        if (fsm && q4_grammar_fsm_advance_token(fsm, drafts[d])) ver_fsm_adv++;
                    } else {
                        next_tok = chosen;
                        rejected = true;
                        break;
                    }
                }
            }

            /* B6 (LiteRT-LM#3439): if an accepted draft token is turn-final stop (<|im_end|>),
             * clamp `accepted` right after it so n_keep commits the stop token inclusively
             * and never over-commits post-EOS draft tokens or samples a bogus bonus token! */
            if (!gp.ignore_eos) {
                for (uint32_t d = 0; d < accepted; d++) {
                    if (q4_tok_is_stop(tok, drafts[d])) {
                        accepted = d + 1u;
                        next_tok = drafts[d];
                        rejected = true;
                        break;
                    }
                }
            }

            if (!rejected) {
                /* All `actual_dn` draft tokens accepted -> sample bonus token from slot `actual_dn`! */
                if (ver_greedy_inline) {
                    next_tok = ver_greedy_toks[actual_dn];
                    if (ver_in_think && gp.think_eos_ban &&
                        spec_is_think_banned_tok(tok, next_tok, gp.ignore_eos, tool_open_id, tool_close_id) &&
                        think_close_id >= 0 && (uint32_t)think_close_id < vocab) {
                        next_tok = think_close_id;
                    }
                } else {
                    float *bonus_row = target_logits + (size_t)actual_dn * vocab;
                    if (ver_in_think && gp.think_eos_ban) {
                        q4_sampler_apply_think_eos_ban(bonus_row, vocab, true, true, think_eos_ids, n_think_eos);
                    }
                    next_tok = spec_sample_row_fsm(fsm, bonus_row, vocab, &gp.sample,
                                                   hist, hist_len + actual_dn, &rng, greedy);
                }
            }
            if (fsm) {
                if (!q4_grammar_fsm_rollback(fsm, ver_fsm_adv)) {
                    q4_grammar_fsm_set_state(fsm, &ver_fsm_saved);
                }
            }
        }

        /* #432 (strata#9255): Emit accepted draft tokens BEFORE committing GDN/QSA state so
         * n_keep = 1 + emitted_drafts NEVER advances engine state past exact emitted tokens
         * (prevents GDN prefix-cache corruption on EOS, stop_strs, loop_guard, max_tokens, or abort!). */
        const int32_t *accepted_seq = used_tree_verify ? tree_win.accepted_toks : drafts;
        uint32_t emitted_drafts = 0u;
        bool tlb_cut_batch = false;
        for (uint32_t d = 0; d < accepted && !finished; d++) {
            uint32_t prev_gen = n_gen;
            bool is_eos_draft = (!gp.ignore_eos && q4_tok_is_stop(tok, accepted_seq[d]));
            if (!is_eos_draft) spec_accepted++;
            EMIT_VERIFIED_TOKEN(accepted_seq[d], target_logits + (size_t)d * vocab);
            if (n_gen > prev_gen) emitted_drafts++;
            if (q4_tlb_should_inject_close(&tlb)) {
                tlb_cut_batch = true;
                break;
            }
        }

        if (used_ngram) {
            q4_sam_rebound_record(&sam_rebound, actual_dn, accepted);
        }
        if (used_ngram && cur_mode != Q4_SPEC_NGRAM && cur_mode != Q4_SPEC_SAM) {
            if (accepted == 0u) {
                if (ngram_consec_rej < 2u) ngram_consec_rej++;
                if (ngram_consec_rej >= 2u) ngram_cooldown = 12u;
            } else {
                ngram_consec_rej = 0u;
                ngram_cooldown = 0u;
            }
        }
        if (!used_ngram || cur_mode == Q4_SPEC_NGRAM || cur_mode == Q4_SPEC_SAM) {
            double step_rate = (double)accepted / (double)actual_dn;
            ema_acc = 0.7 * ema_acc + 0.3 * step_rate;
        }
        if (!used_ngram && !used_tier0 &&
            ((use_dspark && cur_mode == Q4_SPEC_DFLASH2) ||
             (active_loop_mode != Q4_LOOP_OFF && (cur_mode == Q4_SPEC_DFLASH2 || cur_mode == Q4_SPEC_MTP)))) {
            q4_adapt_spec_record(&adapt_ctrl, actual_dn, accepted);
        }
        if (gp.draft_adaptive && !used_ngram && !used_tier0 && !used_tree_verify && cur_mode == Q4_SPEC_DFLASH2) {
            q4_df2_adapt_k_record(&df2_adapt, actual_dn, accepted);
        }

        /* Commit strictly the `1 + emitted_drafts` verified & emitted tokens (0-byte-diff DeltaNet/QSA/PLE!) */
        uint32_t n_keep  = q4_spec_safe_commit_n_keep(accepted, emitted_drafts, K);
        if (used_tree_verify) {
            for (uint32_t zi = n_keep; zi < Q4_TREE_MAX_NODES; zi++) tree_win.win_path[zi] = 0u;
        }
        if (tlb_cut_batch && !finished && think_close_id >= 0 && (uint32_t)think_close_id < vocab) {
            /* #1469: Runaway speculative <think> draft intercepted per committed token -> force </think> */
            next_tok = think_close_id;
            q4_tlb_mark_injected(&tlb);
            in_think = false;
        }
        uint32_t new_pos = pos + n_keep;
        bool next_tok_emitted = false;
        /* #1689 D6c: Early speculative bonus-token Engram prefetch overlapped with state commit! */
        if (!finished && !(use_nomut && use_fused_spec_cycle) &&
            bonus_ple_buf != NULL && q4_engine_engram(eng) && next_tok >= 0 &&
            (gp.ignore_eos || !q4_tok_is_stop(tok, next_tok))) {
            int32_t bm2 = (hist_len >= 2u) ? hist[hist_len - 2u] : -1;
            int32_t bm1 = (hist_len >= 1u) ? hist[hist_len - 1u] : -1;
            bonus_eng_job = q4_engram_prefetch_bonus_async(
                q4_engine_engram(eng), bm2, bm1, next_tok, bonus_ple_buf, NULL);
        }
        if (use_nomut && use_fused_spec_cycle) {
            /* Wave-15A-2: Emit replacement/bonus next_tok first so EOS/stop/max_tokens/SAM
             * state is 100% finalized before predicting next_dn for fused OP=19! */
            if (!finished) {
                cur_tok = next_tok;
                const size_t next_row_idx = tlb_cut_batch ? (size_t)emitted_drafts : (size_t)accepted;
                EMIT_VERIFIED_TOKEN(cur_tok, target_logits + next_row_idx * vocab);
            }
            next_tok_emitted = true;

            /* Record non-timing hysteresis before predicting next_mode/next_dn */
            q4_spec_hybrid_hyst_t next_hyst = hybrid_hyst;
            if (!used_ngram && !used_tier0 && (cur_mode == Q4_SPEC_DFLASH2 || cur_mode == Q4_SPEC_MTP) &&
                gp.spec_mode == Q4_SPEC_AUTO) {
                q4_spec_hybrid_hyst_record(&next_hyst, cur_mode, actual_dn, accepted);
            }

            /* Predict exact next_dn (0 on finished/abort/EOS/stop/SAM-skip/non-DF2/rem<=1) */
            uint32_t next_dn = 0u;
            if (!finished && !q4_engine_abort_requested(eng) && greedy && hw->has_dflash2) {
                uint32_t next_rem = (uint32_t)gp.max_tokens - n_gen;
                if (next_rem > 1u) {
                    bool n_think_esc = (in_think && think_toks >= 48u &&
                                        (gp.thinking_budget > 0 || gp.loop_guard >= 2u) &&
                                        think_close_id >= 0 && (uint32_t)think_close_id < vocab &&
                                        q4_think_loop_escape_triggered(hist + n_prompt, n_gen));
                    bool n_force_tc = ((gp.thinking_budget > 0 && in_think &&
                                        think_toks >= (uint32_t)gp.thinking_budget &&
                                        think_close_id >= 0 && (uint32_t)think_close_id < vocab) ||
                                       n_think_esc || q4_tlb_should_inject_close(&tlb));
                    bool n_force_pt = (has_forced_pt && !in_think &&
                                       forced_pt_idx < gp.n_forced_post_think &&
                                       gp.forced_post_think_ids[forced_pt_idx] >= 0 &&
                                       (uint32_t)gp.forced_post_think_ids[forced_pt_idx] < vocab);
                    bool n_soft_land = (in_think && !n_force_tc && gp.thinking_budget > 0 &&
                                        think_close_id >= 0 && (uint32_t)think_close_id < vocab &&
                                        q4_sampler_think_soft_landing_bias(think_toks, (uint32_t)gp.thinking_budget,
                                                                           gp.think_soft_landing_window,
                                                                           last_think_sent_end) > 0.0f);
                    if (!n_force_tc && !n_force_pt && !n_soft_land && !(has_forced_pt && in_think)) {
                        q4_spec_mode_t nmode = Q4_SPEC_OFF;
                        uint32_t nd = 0u;
                        double next_hit_pct = cur_hit_pct;
                        double next_adapt_hit_pct = adapt_8gb_hit_pct;
                        if ((gp.spec_mode == Q4_SPEC_AUTO || gp.hybrid_spec ||
                             gp.draft_adaptive || adapt_8gb.ufs_spill_active) &&
                            q4_engine_ecache(eng)) {
                            q4_expert_cache_stats_t necs;
                            q4_ecache_get_stats(q4_engine_ecache(eng), &necs);
                            if (necs.turn_lookups > 0) {
                                next_hit_pct       = (necs.turn_hit_rate_pct > 0.0) ? necs.turn_hit_rate_pct : 1e-6;
                                next_adapt_hit_pct = necs.turn_hit_rate_pct;
                            }
                        }
                        uint32_t max_ctx = q4_engine_max_context(eng);
                        uint32_t next_ctx_rem = (max_ctx > new_pos) ? (max_ctx - new_pos) : 0u;
                        if (gp.spec_mode == Q4_SPEC_DFLASH2) {
                            nmode = Q4_SPEC_DFLASH2;
                            nd = q4_spec_choose_df2_draft_n(&gp, tree_cap_ok, &df2_adapt, next_rem, next_ctx_rem,
                                                            ema_acc, next_hit_pct, 3u);
                        } else if (gp.spec_mode == Q4_SPEC_AUTO) {
                            q4_spec_auto_choose_cost(hw, next_hit_pct, ema_acc, &scost, gp.hybrid_spec, &nmode, &nd);
                            if (gp.draft_n > 0 && nmode != Q4_SPEC_OFF &&
                                !(nmode == Q4_SPEC_DFLASH2 && (tree_cap_ok || gp.draft_adaptive))) {
                                nd = (uint32_t)gp.draft_n;
                                uint32_t cap_m = (nmode == Q4_SPEC_DFLASH2) ? 7u : (Q4_MAX_DRAFT_K - 1u);
                                if (nd > cap_m) nd = cap_m;
                            } else {
                                q4_spec_hybrid_hyst_apply(&next_hyst, hw, active_loop_mode, &nmode, &nd);
                                if (nmode == Q4_SPEC_DFLASH2 && (tree_cap_ok || gp.draft_adaptive)) {
                                    nd = q4_spec_choose_df2_draft_n(&gp, tree_cap_ok, &df2_adapt, next_rem, next_ctx_rem,
                                                                    ema_acc, next_hit_pct, nd);
                                } else if (gp.draft_n > 0 && nmode == Q4_SPEC_MTP) {
                                    nd = (uint32_t)gp.draft_n;
                                    if (nd > Q4_MAX_DRAFT_K - 1u) nd = Q4_MAX_DRAFT_K - 1u;
                                }
                            }
                            uint32_t sp_max_k = q4_spec_spill_guard_max_k(&spill_guard);
                            if (sp_max_k <= 1u) {
                                nmode = Q4_SPEC_OFF;
                                nd    = 0u;
                            } else if (nd > sp_max_k - 1u) {
                                nd = sp_max_k - 1u;
                            }
                            if (hw->has_dfly2) {
                                nmode = q4_spec_resolve_auto_dfly2_crossover(hw, new_pos, nmode, &nd, NULL);
                            }
                        }
                        if (nmode == Q4_SPEC_DFLASH2 && nd > 0u) {
                            if (nd >= next_rem) nd = next_rem - 1u;
                            if (active_loop_mode != Q4_LOOP_OFF && nd > 0u) {
                                q4_adapt_spec_ctrl_t tmp_ctrl = adapt_ctrl;
                                float tmp_reach = gp.draft_reach_min;
                                q4_loop_apply_spec_gate(active_loop_mode, ema_acc, gp.draft_reach_min, nd,
                                                        &tmp_ctrl, &tmp_reach, &nd);
                            }
                            if (gp.thinking_budget > 0 && in_think) {
                                uint32_t trem = (uint32_t)gp.thinking_budget - think_toks;
                                if (nd >= trem) nd = (trem > 1u) ? (trem - 1u) : 0u;
                            }
                            if (use_dspark && nd > 0u) {
                                nd = q4_adapt_spec_cap_draft_n(&adapt_ctrl, nd);
                            }
                            if (adapt_8gb.ufs_spill_active && nd > 0u && gp.draft_n == 0) {
                                q4_8gb_adapt_k_t tmp_adapt_8gb = adapt_8gb;
                                if (!used_ngram && !used_tier0 &&
                                    (cur_mode == Q4_SPEC_DFLASH2 || cur_mode == Q4_SPEC_DFLY2)) {
                                    const uint32_t adapt_dn = spec_adapt_8gb_eff_dn(
                                        used_tree_verify, &step_tree, actual_dn);
                                    (void)q4_8gb_adapt_k_observe_step(&tmp_adapt_8gb, adapt_dn, accepted, adapt_8gb_hit_pct);
                                }
                                nd = q4_8gb_adapt_k_cap_draft_n(&tmp_adapt_8gb, next_adapt_hit_pct, nd);
                            }
                            /* Check whether SAM will skip DFlash2 on the next step */
                            if (nd > 0u && gp.ngram_first && greedy) {
                                uint32_t ng_cap = sam_cap;
                                if (ng_cap >= next_rem) ng_cap = next_rem - 1u;
                                if (gp.thinking_budget > 0 && in_think) {
                                    uint32_t trem = (uint32_t)gp.thinking_budget - think_toks;
                                    if (ng_cap >= trem) ng_cap = (trem > 1u) ? (trem - 1u) : 0u;
                                }
                                uint32_t min_ng = (ngram_cooldown > 0u) ? 8u : 3u;
                                int32_t peek_ng[Q4_MAX_VERIFY_K];
                                uint32_t ng_got = sam ? q4_sam_draft(sam, hist, hist_len, ng_cap, min_ng, peek_ng)
                                                      : q4_ngram_draft(hist, hist_len, ng_cap, min_ng, 8u, peek_ng);
                                if (ng_got > 0u) nd = 0u;
                            } else if (nd > 0u && eff_sam_skip_df2 && greedy && sam) {
                                uint32_t ng_cap = (nd < sam_cap) ? nd : sam_cap;
                                if (ng_cap >= next_rem) ng_cap = next_rem - 1u;
                                if (gp.thinking_budget > 0 && in_think) {
                                    uint32_t trem = (uint32_t)gp.thinking_budget - think_toks;
                                    if (ng_cap >= trem) ng_cap = (trem > 1u) ? (trem - 1u) : 0u;
                                }
                                int32_t peek_ng[Q4_MAX_VERIFY_K];
                                if (q4_sam_try_skip_dflash2(sam, hist, hist_len, ng_cap,
                                                            Q4_SAM_SKIP_DF2_MIN_LEN, peek_ng) > 0u) {
                                    nd = 0u;
                                }
                            }
                            next_dn = (nd <= Q4_DF_MAX_DRAFT) ? nd : Q4_DF_MAX_DRAFT;
                        }
                    }
                }
            }

            uint64_t t_fuse0 = q4_now_ns();
            uint32_t pf_got = 0u;
            bool pf_got_top2 = false;
            bool pf_got_astra = false;
            bool used_fused = false;
            const bool next_want_astra = (astra_cap_ok && next_dn > 0u);
            const bool next_want_top2  = (tree_cap_ok && !next_want_astra && next_dn > 0u);
            if (!finished && next_dn > 0u) {
                spec_sync_df2_grammar_mask(eng, fsm, vocab);
            } else {
                q4_engine_clear_df2_grammar_mask(eng);
            }
            if (q4_engine_dflash2_commit_and_draft_astra(
                    eng, n_keep, K, pos, cur_tok, next_dn,
                    ver_greedy_inline /* taps_dsp_local */,
                    used_tree_verify,
                    used_tree_verify ? tree_win.win_path : NULL,
                    next_want_astra,
                    next_want_top2,
                    pf_df2_toks,
                    next_want_top2 ? pf_df2_toks2 : NULL,
                    pf_df2_probs,
                    next_want_top2 ? pf_df2_probs2 : NULL,
                    next_want_astra ? &pf_df2_astra_tree : NULL,
                    &pf_got, &pf_got_top2, &pf_got_astra, &used_fused) != 0) {
                reason = Q4_FINISH_ERROR; break;
            }
            double fuse_ms = (double)(q4_now_ns() - t_fuse0) * 1e-6;
            if (!finished && next_dn > 0u && pf_got > 0u) {
                pf_df2_valid     = true;
                pf_df2_has_top2  = pf_got_top2;
                pf_df2_has_astra = pf_got_astra;
                pf_df2_anchor    = cur_tok;
                pf_df2_pos       = new_pos;
                pf_df2_n         = pf_got;
                pf_df2_draft_ms  = fuse_ms;
                /* #811: Kick async Engram PLE prefetch immediately after OP=19 draft selection
                 * for K=2..8 verify tokens [cur_tok, pf_df2_toks[0..pf_got-1]]! On warm CLOCK cache
                 * this completes inline in <8 us (0 worker wakeups); on cold UFS misses it overlaps
                 * MTP catchup, timing updates, loop setup, token_embd read, and Layer 0! */
                bool pf_would_fork = false;
                if (pf_got_astra) {
                    pf_would_fork = !q4_tree_is_linear(&pf_df2_astra_tree);
                } else if (pf_got_top2) {
                    for (uint32_t d = 0u; d < pf_got && d < 7u; d++) {
                        if (isfinite(pf_df2_probs[d]) && isfinite(pf_df2_probs2[d]) &&
                            pf_df2_probs[d] < Q4_TREE_FORK_P1_MAX &&
                            pf_df2_probs2[d] >= Q4_TREE_FORK_P2_MIN &&
                            pf_df2_toks2[d] != pf_df2_toks[d]) {
                            pf_would_fork = true;
                            break;
                        }
                    }
                }
                if (!pf_would_fork && hist_len == (size_t)new_pos + 1u &&
                    hist_len + (size_t)pf_got <= max_hist) {
                    for (uint32_t d = 0u; d < pf_got; d++) {
                        hist[hist_len + d] = pf_df2_toks[d];
                    }
                    (void)q4_engine_prefetch_ple_chunk(eng, hist, hist_len + (size_t)pf_got,
                                                       new_pos, 1u + pf_got, 8u);
                }
            } else {
                pf_df2_valid     = false;
                pf_df2_has_top2  = false;
                pf_df2_has_astra = false;
            }
            if ((cur_mode == Q4_SPEC_MTP || (gp.spec_mode == Q4_SPEC_AUTO && hw->has_mtp)) && emitted_drafts > 0u) {
                (void)q4_engine_mtp_catchup(eng, accepted_seq, emitted_drafts, pos);
            }
        } else if (use_nomut) {
            if (used_tree_verify) {
                if (q4_engine_state_commit_tree(eng, tree_win.win_path, n_keep, K) != 0) {
                    reason = Q4_FINISH_ERROR; break;
                }
            } else if (q4_engine_state_commit(eng, n_keep, K) != 0) {
                reason = Q4_FINISH_ERROR; break;
            }
            if (need_df2_ingest) {
                (void)q4_engine_dflash2_ingest(eng, n_keep, pos);
            }
            if ((cur_mode == Q4_SPEC_MTP || cur_mode == Q4_SPEC_DMTP ||
                 (gp.spec_mode == Q4_SPEC_AUTO && hw->has_mtp)) && emitted_drafts > 0u) {
                /* Catch up blk.40 MTP KV over emitted accepted prefix R[pos..pos+emitted_drafts-1] */
                (void)q4_engine_mtp_catchup(eng, accepted_seq, emitted_drafts, pos);
            }
        } else {
            if (emitted_drafts < actual_dn) {
                q4_engine_state_rollback(eng, pos);
                if (q4_engine_forward(eng, verify_in, n_keep, pos,
                                      hist, pos + n_keep,
                                      false, may_model_spec, NULL) != 0) {
                    reason = Q4_FINISH_ERROR; break;
                }
            }
            /* #1413 (llama.cpp#35260 / cera#561): rewind any stale DFlash2 entries past `pos`
             * and ingest exact verified taps [pos .. pos+n_keep) on both partial rejection & full accept */
            if (need_df2_ingest) {
                (void)q4_engine_dflash2_rewind(eng, pos);
                (void)q4_engine_dflash2_ingest(eng, n_keep, pos);
            }
            if (hw->has_mtp && cur_mode == Q4_SPEC_DMTP && emitted_drafts > 0u) {
                (void)q4_engine_mtp_catchup(eng, accepted_seq, emitted_drafts, pos);
            }
        }
        {
            double step_ver_ms = (double)(q4_now_ns() - t_ver0) * 1e-6;
            const double u_step = q4_engine_last_step_unique_experts(eng);
            q4_moe_spec_budget_record(&moe_budget, K, u_step, step_ver_ms);
            int32_t rej_targ = rejected ? next_tok : -1;
            int32_t rej_run  = (rejected && accepted < 7u) ? step_runner_up[accepted] : -1;
            q4_pred_carry_record(&pred_carry, actual_dn, accepted,
                                 used_tree_verify && tree_win.took_fork,
                                 had_fork_opp, rej_targ, rej_run);
            if (!used_ngram && !used_tier0 &&
                (cur_mode == Q4_SPEC_DFLASH2 || cur_mode == Q4_SPEC_DFLY2 || cur_mode == Q4_SPEC_MTP)) {
                if (gp.draft_adaptive && cur_mode == Q4_SPEC_DFLASH2) {
                    q4_hazard_k_guard_record(&hazard_guard, q4_hazard_k_occ_bucket(cur_hit_pct),
                                             actual_dn, accepted, step_draft_ms + step_ver_ms);
                }
                if (cur_mode == Q4_SPEC_DFLASH2) {
                    q4_sam_ev_gate_record_df2(&sam_ev_gate, accepted, step_draft_ms + step_ver_ms);
                }
                if (adapt_8gb.ufs_spill_active &&
                    (cur_mode == Q4_SPEC_DFLASH2 || cur_mode == Q4_SPEC_DFLY2)) {
                    const uint32_t adapt_dn = spec_adapt_8gb_eff_dn(
                        used_tree_verify, &step_tree, actual_dn);
                    (void)q4_8gb_adapt_k_observe_step(&adapt_8gb, adapt_dn, accepted, adapt_8gb_hit_pct);
                }
                if (gp.spec_mode == Q4_SPEC_AUTO) {
                    q4_spec_cost_record(&scost, cur_mode, step_draft_ms, step_ver_ms, actual_dn, accepted);
                    if (cur_mode != Q4_SPEC_DFLY2) {
                        q4_spec_hybrid_hyst_record(&hybrid_hyst, cur_mode, actual_dn, accepted);
                    }
                }
                if (use_dspark && cur_mode == Q4_SPEC_DFLASH2) {
                    q4_dspark_record_timing(&scost, K, step_draft_ms, step_ver_ms);
                }
            } else if (used_ngram) {
                q4_sam_ev_gate_record_sam(&sam_ev_gate, accepted, step_ver_ms);
            }
            prev_step_accepted = accepted;
        }
        pos = new_pos;

        /* Emit replacement / bonus `next_tok` if not already emitted or stopped during accepted drafts */
        if (!finished && !next_tok_emitted) {
            cur_tok = next_tok;
            const size_t next_row_idx = tlb_cut_batch ? (size_t)emitted_drafts : (size_t)accepted;
            EMIT_VERIFIED_TOKEN(cur_tok, target_logits + next_row_idx * vocab);
        }
    }
    #undef EMIT_VERIFIED_TOKEN

    /* Flush any buffered incomplete UTF-8 bytes at end of stream */
    if (cb && reason != Q4_FINISH_ERROR) {
        char fr[16], fc[16];
        size_t lr = 0, lc = 0;
        q4_think_stream_flush(&tstream, fr, sizeof(fr), &lr, fc, sizeof(fc), &lc);
        if (lr > 0) cb(cb_user, -1, 1, fr, lr, &tm);
        if (lc > 0) cb(cb_user, -1, 2, fc, lc, &tm);
    }

cleanup:
    if (bonus_eng_job >= 0 && q4_engine_engram(eng)) {
        (void)q4_engram_wait(q4_engine_engram(eng), bonus_eng_job);
    }
    free(bonus_ple_buf);
    q4_engine_ple_prefetch_clear(eng);
    q4_engine_clear_vision_ctx(eng);
    free((void *)vis_rows);
    free(vis_pos3d);
    {
        double final_gs = (double)(q4_now_ns() - td0) * 1e-9;
        /* #211 §8(b): never divide full n_prompt by partial abort/error elapsed time! */
        uint32_t rep_prompt = prefill_ok ? n_prompt : ((reason == Q4_FINISH_ERROR) ? 0u : pos);
        populate_timings(eng, &tm, rep_prompt, prompt_s, n_gen, final_gs, prefill_miss_wait_ns, cur_mode,
                         spec_steps, spec_proposed, spec_accepted, true);
        tm.sam_df2_skips           = sam_df2_skips;
        tm.dspark_backoff_triggers = adapt_ctrl.backoff_triggers;
        tm.dspark_backoff_steps    = adapt_ctrl.backoff_steps;
        tm.adaptive_k4_cycles      = df2_adapt.k4_cycles;
        tm.adaptive_k6_cycles      = df2_adapt.k6_cycles;
        tm.adaptive_k8_cycles      = df2_adapt.k8_cycles;
        tm.ema_p_hat               = gp.draft_adaptive ? df2_adapt.p_hat : 0.0;
        tm.tree_cycles             = tree_cycles;
        tm.tree_fork_hits          = tree_fork_hits;
        tm.tree_mean_forks         = (tree_cycles > 0ULL) ? ((double)tree_forks_sum / (double)tree_cycles) : 0.0;
        tm.think_loop_broken       = tlb.broken;
        tm.dmtp_dual_anchor_steps  = dmtp_dual_steps;
        tm.dmtp_fallback_steps     = dmtp_fb_steps;
        tm.prefix_saved_tokens     = pc_restored_pos;
        tm.prefix_hit_kind         = pc_restored_kind;
        tm.dfly2_steps             = dfly2_steps;
        if (use_dspark && dspark_steps > 0ULL) {
            tm.dspark_avg_k   = (double)dspark_k_sum / (double)dspark_steps;
            tm.dspark_trimmed = dspark_trimmed;
            tm.dspark_steps   = dspark_steps;
            if (q4_engine_is_verbose(eng)) {
                fprintf(stderr,
                        "[q4-npu] dspark: dspark_avg_k=%.2f dspark_trimmed=%llu "
                        "(steps=%llu trimmed_toks=%llu backoff_triggers=%llu backoff_steps=%llu)\n",
                        tm.dspark_avg_k,
                        (unsigned long long)dspark_trimmed,
                        (unsigned long long)dspark_steps,
                        (unsigned long long)dspark_trimmed_toks,
                        (unsigned long long)adapt_ctrl.backoff_triggers,
                        (unsigned long long)adapt_ctrl.backoff_steps);
            }
        }
        if (sam_df2_skips > 0ULL && q4_engine_is_verbose(eng)) {
            fprintf(stderr, "[q4-npu] sam-skip-df2: skipped %llu neural DFlash2 draft pass(es) (suffix>=%u)\n",
                    (unsigned long long)sam_df2_skips, Q4_SAM_SKIP_DF2_MIN_LEN);
        }
        q4_engine_update_live_timings(eng, &tm, false);
        if (out_timings) *out_timings = tm;
        if (out_n_tokens) *out_n_tokens = n_gen;
    }
    if (restored_loop_mode) {
        (void)q4_engine_set_loop_mode(eng, prev_loop_mode);
    }

    q4_engine_clear_df2_grammar_mask(eng);
    q4_grammar_fsm_destroy(fsm);
    q4_sam_spec_destroy(sam_spec);
    q4_sam_destroy(sam);
    free(hist);
    free(target_logits);
    free(draft_logits);
    free(p_probs);
    free(q_probs);
    return reason;
}
