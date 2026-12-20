/*
 * sampler.c - Zero-dependency deterministic sampler & exact speculative
 *             rejection sampling for Qwen4-35B-A3B (vocab = 248,320).
 *
 * Uses O(V + K log K) min-heap partial top-k selection instead of sorting
 * 248,320 logits on every token (~<0.3 ms on ARM64 vs ~20 ms full qsort).
 */
#define _GNU_SOURCE
#include "q4_runtime.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

/* ---- xoshiro256** + splitmix64 PRNG ---- */
static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void q4_sample_params_default(q4_sample_params_t *p) {
    if (!p) return;
    p->temperature        = 1.0f;
    p->top_p              = 0.95f;
    p->top_k              = 20;
    p->min_p              = 0.0f;
    p->repetition_penalty = 1.0f;
    p->presence_penalty   = 0.0f;
    p->rep_window         = 64;
    p->seed               = 0;
}

void q4_rng_seed(q4_rng_t *rng, uint64_t seed) {
    uint64_t x = seed ? seed : (q4_now_ns() ^ 0xA0761D6478BD642FULL);
    if (x == 0) x = 1;
    rng->s[0] = splitmix64(&x);
    rng->s[1] = splitmix64(&x);
    rng->s[2] = splitmix64(&x);
    rng->s[3] = splitmix64(&x);
}

uint64_t q4_rng_next_u64(q4_rng_t *rng) {
    const uint64_t result = rotl64(rng->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = rng->s[1] << 17;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = rotl64(rng->s[3], 45);
    return result;
}

float q4_rng_next_f32(q4_rng_t *rng) {
    /* Top 24 bits -> exact uniform float in [0, 1) */
    return (float)(q4_rng_next_u64(rng) >> 40) * (1.0f / 16777216.0f);
}

/* ---- C fallbacks for non-AArch64 builds ---- */
#if !defined(__aarch64__) || defined(Q4_NO_ASM)
void q4_bf16_to_fp32(const uint16_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t u = (uint32_t)src[i] << 16;
        memcpy(&dst[i], &u, sizeof(float));
    }
}

void q4_bf16_to_fp16(const uint16_t *src, uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t u = (uint32_t)src[i] << 16;
        uint32_t sign = (u >> 16) & 0x8000u;
        int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = (u >> 13) & 0x03FFu;
        if (exp <= 0) {
            if (exp < -10) {
                dst[i] = (uint16_t)sign;
            } else {
                uint32_t m = ((u & 0x7FFFFFu) | 0x800000u) >> (14 - exp);
                dst[i] = (uint16_t)(sign | m);
            }
        } else if (exp >= 31) {
            dst[i] = (uint16_t)(sign | 0x7C00u | (((u & 0x7FFFFFu) && ((u >> 23) & 0xFFu) == 0xFFu) ? 0x0200u : 0u));
        } else {
            dst[i] = (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
        }
    }
}

int32_t q4_fp32_argmax_simd(const float *src, size_t n) {
    if (!src || n == 0) return 0;
    float best = -FLT_MAX;
    size_t best_i = 0;
    for (size_t i = 0; i < n; i++) {
        float v = src[i];
        if (v > best) {
            best = v;
            best_i = i;
        }
    }
    return (int32_t)best_i;
}
#endif

int32_t q4_argmax_f32(const float *logits, size_t n) {
    if (!logits || n == 0) return 0;
    return q4_fp32_argmax_simd(logits, n);
}

void q4_apply_rep_penalty(float *logits, size_t vocab,
                          const int32_t *recent, size_t n_recent,
                          float penalty) {
    if (!logits || !recent || n_recent == 0 || penalty == 1.0f || penalty <= 0.0f) return;
    /* Deduplicate small repetition window without heap allocations */
    int32_t seen_stack[256];
    int32_t *seen = seen_stack;
    size_t cap = 256;
    if (n_recent > cap) {
        seen = (int32_t *)malloc(n_recent * sizeof(int32_t));
        if (!seen) return;
        cap = n_recent;
    }
    size_t n_seen = 0;
    for (size_t i = 0; i < n_recent; i++) {
        int32_t id = recent[i];
        if (id < 0 || (size_t)id >= vocab) continue;
        bool dup = false;
        for (size_t j = 0; j < n_seen; j++) {
            if (seen[j] == id) { dup = true; break; }
        }
        if (dup) continue;
        seen[n_seen++] = id;
        float v = logits[id];
        logits[id] = (v > 0.0f) ? (v / penalty) : (v * penalty);
    }
    if (seen != seen_stack) free(seen);
}

/* ---- Min-heap for fast top-k selection ---- */
typedef struct cand {
    float   val;
    int32_t id;
} cand_t;

static inline bool cand_worse(cand_t a, cand_t b) {
    /* Min-heap puts smallest val (and larger id on tie) at root */
    return (a.val < b.val) || (a.val == b.val && a.id > b.id);
}

static inline void heap_sift_down(cand_t *h, size_t n, size_t i) {
    for (;;) {
        size_t l = 2 * i + 1;
        size_t r = l + 1;
        size_t sm = i;
        if (l < n && cand_worse(h[l], h[sm])) sm = l;
        if (r < n && cand_worse(h[r], h[sm])) sm = r;
        if (sm == i) break;
        cand_t tmp = h[i];
        h[i] = h[sm];
        h[sm] = tmp;
        i = sm;
    }
}

static int cmp_cand_desc(const void *pa, const void *pb) {
    const cand_t *a = (const cand_t *)pa;
    const cand_t *b = (const cand_t *)pb;
    if (a->val > b->val) return -1;
    if (a->val < b->val) return 1;
    return (a->id < b->id) ? -1 : (a->id > b->id ? 1 : 0);
}

static inline float penalized_logit(const float *logits, int32_t id,
                                    const int32_t *uniq_rec, size_t n_uniq,
                                    float penalty, float presence_penalty) {
    float v = logits[id];
    if (n_uniq == 0) return v;
    for (size_t j = 0; j < n_uniq; j++) {
        if (uniq_rec[j] == id) {
            if (penalty != 1.0f && penalty > 0.0f) {
                v = (v > 0.0f) ? (v / penalty) : (v * penalty);
            }
            if (presence_penalty != 0.0f) {
                v -= presence_penalty;
            }
            return v;
        }
    }
    return v;
}

static size_t dedup_recent(const int32_t *recent, size_t n_recent,
                           int32_t rep_window, size_t vocab,
                           int32_t *out, size_t cap) {
    if (!recent || n_recent == 0) return 0;
    size_t start = 0;
    if (rep_window > 0 && n_recent > (size_t)rep_window) {
        start = n_recent - (size_t)rep_window;
    }
    size_t n = 0;
    for (size_t i = start; i < n_recent && n < cap; i++) {
        int32_t id = recent[i];
        if (id < 0 || (size_t)id >= vocab) continue;
        bool dup = false;
        for (size_t j = 0; j < n; j++) {
            if (out[j] == id) { dup = true; break; }
        }
        if (!dup) out[n++] = id;
    }
    return n;
}

/* Select and softmax filtered candidates into sorted array (descending prob).
 * Returns count of active candidates >= 1. */
static size_t filter_candidates(const float *logits, size_t vocab,
                                const q4_sample_params_t *params,
                                const int32_t *recent, size_t n_recent,
                                cand_t **out_cands, cand_t *stack_buf, size_t stack_cap) {
    float temp = params ? params->temperature : 1.0f;
    float top_p = params ? params->top_p : 0.95f;
    int32_t top_k = params ? params->top_k : 20;
    float min_p = params ? params->min_p : 0.0f;
    float pen = params ? params->repetition_penalty : 1.0f;
    float pres = params ? params->presence_penalty : 0.0f;
    int32_t win = (params && params->rep_window > 0) ? params->rep_window : 64;

    bool use_pen = (recent && n_recent > 0 && ((pen != 1.0f && pen > 0.0f) || pres != 0.0f));
    int32_t uniq_rec[256];
    size_t n_uniq = use_pen ? dedup_recent(recent, n_recent, win, vocab, uniq_rec, 256) : 0;

    if (temp <= 0.0f || top_k == 1) {
        int32_t best_id = 0;
        if (!use_pen) {
            best_id = q4_argmax_f32(logits, vocab);
        } else {
            float best_v = -FLT_MAX;
            for (size_t i = 0; i < vocab; i++) {
                float v = penalized_logit(logits, (int32_t)i, uniq_rec, n_uniq, pen, pres);
                if (v > best_v) { best_v = v; best_id = (int32_t)i; }
            }
        }
        stack_buf[0].id = best_id;
        stack_buf[0].val = 1.0f;
        *out_cands = stack_buf;
        return 1;
    }

    size_t k = (top_k > 0 && (size_t)top_k < vocab) ? (size_t)top_k : vocab;
    cand_t *cands = (k <= stack_cap) ? stack_buf : (cand_t *)malloc(k * sizeof(cand_t));
    if (!cands) {
        stack_buf[0].id = q4_argmax_f32(logits, vocab);
        stack_buf[0].val = 1.0f;
        *out_cands = stack_buf;
        return 1;
    }

    if (k < vocab) {
        /* Fast O(V) single-pass min-heap top-k */
        for (size_t i = 0; i < k; i++) {
            float v = use_pen ? penalized_logit(logits, (int32_t)i, uniq_rec, n_uniq, pen, pres) : logits[i];
            if (isnan(v)) v = -FLT_MAX;
            cands[i].val = v;
            cands[i].id = (int32_t)i;
        }
        for (size_t i = k / 2; i > 0; i--) heap_sift_down(cands, k, i - 1);
        float thresh = cands[0].val;
        for (size_t i = k; i < vocab; i++) {
            float raw = logits[i];
            /* Fast branch-skip when unpenalized or even if penalized cannot beat thresh */
            if (!use_pen) {
                if (raw <= thresh) continue;
                cands[0].val = raw;
                cands[0].id = (int32_t)i;
                heap_sift_down(cands, k, 0);
                thresh = cands[0].val;
            } else {
                float v = penalized_logit(logits, (int32_t)i, uniq_rec, n_uniq, pen, pres);
                if (v > thresh) {
                    cands[0].val = v;
                    cands[0].id = (int32_t)i;
                    heap_sift_down(cands, k, 0);
                    thresh = cands[0].val;
                }
            }
        }
    } else {
        for (size_t i = 0; i < vocab; i++) {
            float v = use_pen ? penalized_logit(logits, (int32_t)i, uniq_rec, n_uniq, pen, pres) : logits[i];
            if (isnan(v)) v = -FLT_MAX;
            cands[i].val = v;
            cands[i].id = (int32_t)i;
        }
    }

    qsort(cands, k, sizeof(cand_t), cmp_cand_desc);

    /* Numerically stable softmax with temperature */
    float inv_t = 1.0f / temp;
    float max_l = cands[0].val;
    double sum = 0.0;
    for (size_t i = 0; i < k; i++) {
        float z = (cands[i].val - max_l) * inv_t;
        float e = (z > -88.0f) ? expf(z) : 0.0f;
        cands[i].val = e;
        sum += (double)e;
    }
    if (sum <= 0.0) {
        cands[0].val = 1.0f;
        *out_cands = cands;
        return 1;
    }
    float inv_sum = (float)(1.0 / sum);
    for (size_t i = 0; i < k; i++) cands[i].val *= inv_sum;

    /* Optional min-p filter (relative to max probability cands[0].val) */
    size_t kept = k;
    if (min_p > 0.0f && min_p < 1.0f) {
        float cutoff = cands[0].val * min_p;
        kept = 1;
        while (kept < k && cands[kept].val >= cutoff) kept++;
    }

    /* Nucleus top-p truncation (keep minimum prefix whose cumulative prob >= top_p) */
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t n_p = 0;
        for (size_t i = 0; i < kept; i++) {
            cum += (double)cands[i].val;
            n_p = i + 1;
            if (cum >= (double)top_p) break;
        }
        kept = (n_p > 0) ? n_p : 1;
    }

    /* Renormalize kept probabilities */
    double kept_sum = 0.0;
    for (size_t i = 0; i < kept; i++) kept_sum += (double)cands[i].val;
    if (kept_sum > 0.0) {
        float inv_k = (float)(1.0 / kept_sum);
        for (size_t i = 0; i < kept; i++) cands[i].val *= inv_k;
    } else {
        cands[0].val = 1.0f;
        kept = 1;
    }

    *out_cands = cands;
    return kept;
}

int32_t q4_sample_token(const float *logits, size_t vocab,
                        const q4_sample_params_t *params,
                        const int32_t *recent, size_t n_recent,
                        q4_rng_t *rng) {
    if (!logits || vocab == 0) return 0;
    cand_t stack_buf[128];
    cand_t *cands = NULL;
    size_t kept = filter_candidates(logits, vocab, params, recent, n_recent,
                                    &cands, stack_buf, 128);
    int32_t picked = cands[0].id;
    if (kept > 1 && rng) {
        float r = q4_rng_next_f32(rng);
        double cum = 0.0;
        int32_t last_nz = cands[0].id;
        picked = cands[0].id;
        bool matched = false;
        for (size_t i = 0; i < kept; i++) {
            if (cands[i].val > 0.0f) {
                last_nz = cands[i].id;
                cum += (double)cands[i].val;
                if ((double)r < cum) {
                    picked = cands[i].id;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) picked = last_nz;
    }
    if (cands != stack_buf) free(cands);
    return picked;
}

void q4_build_probs(const float *logits, size_t vocab,
                    const q4_sample_params_t *params,
                    const int32_t *recent, size_t n_recent,
                    float *out_probs) {
    if (!logits || !out_probs || vocab == 0) return;
    memset(out_probs, 0, vocab * sizeof(float));
    cand_t stack_buf[128];
    cand_t *cands = NULL;
    size_t kept = filter_candidates(logits, vocab, params, recent, n_recent,
                                    &cands, stack_buf, 128);
    for (size_t i = 0; i < kept; i++) {
        out_probs[cands[i].id] = cands[i].val;
    }
    if (cands != stack_buf) free(cands);
}

bool q4_spec_reject_sample(const float *p_target_probs,
                           const float *q_draft_probs,
                           size_t vocab,
                           int32_t draft_tok,
                           q4_rng_t *rng,
                           int32_t *out_tok) {
    if (!p_target_probs || vocab == 0 || !out_tok) return false;
    if (draft_tok < 0 || (size_t)draft_tok >= vocab) {
        *out_tok = q4_argmax_f32(p_target_probs, vocab);
        return false;
    }

    float p = p_target_probs[draft_tok];
    float q = q_draft_probs ? q_draft_probs[draft_tok] : 1.0f;

    /* Accept with exact probability min(1, p / q) (FP64 u*q < p is exact for 24-bit floats) */
    if (p > 0.0f && (q <= 0.0f || p >= q)) {
        *out_tok = draft_tok;
        return true;
    }
    if (p > 0.0f && q > 0.0f && rng) {
        float u = q4_rng_next_f32(rng);
        if ((double)u * (double)q < (double)p) {
            *out_tok = draft_tok;
            return true;
        }
    }

    /* Rejected: exact residual distribution norm(max(0, p(x) - q(x))) */
    double res_sum = 0.0;
    for (size_t i = 0; i < vocab; i++) {
        float qi = q_draft_probs ? q_draft_probs[i] : ((int32_t)i == draft_tok ? 1.0f : 0.0f);
        float d = p_target_probs[i] - qi;
        if (d > 0.0f) res_sum += (double)d;
    }

    if (res_sum <= 1e-12) {
        /* Degenerate numerical tie: sample directly from p */
        float u = rng ? q4_rng_next_f32(rng) : 0.0f;
        double cum = 0.0;
        int32_t last_nz = 0;
        for (size_t i = 0; i < vocab; i++) {
            if (p_target_probs[i] > 0.0f) {
                last_nz = (int32_t)i;
                cum += (double)p_target_probs[i];
                if ((double)u < cum) { *out_tok = (int32_t)i; return false; }
            }
        }
        *out_tok = last_nz;
        return false;
    }

    double target_u = (rng ? (double)q4_rng_next_f32(rng) : 0.0) * res_sum;
    double cum = 0.0;
    int32_t last_pos = 0;
    for (size_t i = 0; i < vocab; i++) {
        float qi = q_draft_probs ? q_draft_probs[i] : ((int32_t)i == draft_tok ? 1.0f : 0.0f);
        float d = p_target_probs[i] - qi;
        if (d > 0.0f) {
            last_pos = (int32_t)i;
            cum += (double)d;
            if (target_u < cum) {
                *out_tok = (int32_t)i;
                return false;
            }
        }
    }
    *out_tok = last_pos;
    return false;
}

void q4_compute_tok_logprob(const float *logits, uint32_t vocab,
                            int32_t chosen_id, uint8_t top_k,
                            q4_tok_logprob_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->token_id = chosen_id;
    if (!logits || vocab == 0u) return;
    if (top_k > Q4_MAX_TOP_LOGPROBS) top_k = Q4_MAX_TOP_LOGPROBS;

    float   max_l = -INFINITY;
    int32_t top_ids[Q4_MAX_TOP_LOGPROBS];
    float   top_val[Q4_MAX_TOP_LOGPROBS];
    uint8_t nt = 0u;

    for (uint32_t i = 0u; i < vocab; i++) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        if (v > max_l) max_l = v;
        if (top_k > 0u) {
            if (nt < top_k || v > top_val[nt - 1u]) {
                uint8_t pos = nt;
                if (pos < top_k) nt++;
                else pos = (uint8_t)(top_k - 1u);
                while (pos > 0u && v > top_val[pos - 1u]) {
                    top_val[pos] = top_val[pos - 1u];
                    top_ids[pos] = top_ids[pos - 1u];
                    pos--;
                }
                top_val[pos] = v;
                top_ids[pos] = (int32_t)i;
            }
        }
    }
    if (!isfinite(max_l)) {
        out->logprob = -100.0f;
        return;
    }

    double sum_e = 0.0;
    for (uint32_t i = 0u; i < vocab; i++) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        double d = (double)v - (double)max_l;
        if (d > -700.0) sum_e += exp(d);
    }
    double lse = (double)max_l + log(sum_e > 0.0 ? sum_e : 1.0);

    if (chosen_id >= 0 && (uint32_t)chosen_id < vocab && isfinite(logits[chosen_id])) {
        double lp = (double)logits[chosen_id] - lse;
        if (lp > 0.0) lp = 0.0;
        out->logprob = (float)lp;
    } else {
        out->logprob = -100.0f;
    }

    out->n_top = nt;
    for (uint8_t j = 0u; j < nt; j++) {
        double lp = (double)top_val[j] - lse;
        if (lp > 0.0) lp = 0.0;
        out->top[j].token_id = top_ids[j];
        out->top[j].logprob  = (float)lp;
    }
}
