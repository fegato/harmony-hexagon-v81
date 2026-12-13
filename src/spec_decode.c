/*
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
 * #245: O(1) Amortized Online Blumer Suffix Automaton (SAM)
 *   - Bounded 65,536-state flat pool (0 per-token malloc; sliding rebuild over
 *     trailing 16,384 tokens once capacity is reached -> O(1) at 1M ctx!).
 *   - Open-addressed hash table (262,144 slots) + per-state singly-linked edge
 *     list so Blumer state cloning copies strictly deg(q) edges.
 *   - Separate online match cursor computes exact longest PRIOR suffix length
 *     and endpos BEFORE extending with the current token -> ~5 ns draft query!
 * ============================================================================ */
#define Q4_SAM_MAX_STATES  65534u
#define Q4_SAM_MAX_EDGES   131072u
#define Q4_SAM_HT_CAP      262144u /* power of 2; load <= 50% */
#define Q4_SAM_HT_MASK     (Q4_SAM_HT_CAP - 1u)
#define Q4_SAM_REBUILD_WIN 16384u
#define Q4_SAM_NONE_ST     0xFFFFu
#define Q4_SAM_NONE_E      0xFFFFFFFFu

typedef struct q4_sam_state {
    uint32_t len;
    uint32_t endpos;
    uint32_t head_e;
    uint16_t link;
    uint16_t pad;
} q4_sam_state_t;

typedef struct q4_sam_edge {
    int32_t  tok;
    uint32_t next_e;
    uint16_t from;
    uint16_t to;
} q4_sam_edge_t;

struct q4_sam {
    q4_sam_state_t *st;
    q4_sam_edge_t  *edges;
    uint32_t       *ht;
    uint32_t        n_states;
    uint32_t        n_edges;
    uint16_t        last;
    uint16_t        match_st;
    uint32_t        match_len;
    uint32_t        best_len;
    uint32_t        best_endpos;
};

static inline uint32_t sam_hash(uint16_t st, int32_t tok) {
    uint64_t x = ((uint64_t)st << 32) ^ (uint32_t)tok;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return (uint32_t)(x ^ (x >> 31)) & Q4_SAM_HT_MASK;
}

static inline uint32_t sam_find_edge(const q4_sam_t *s, uint16_t from, int32_t tok) {
    uint32_t slot = sam_hash(from, tok);
    for (;;) {
        uint32_t ei = s->ht[slot];
        if (ei == Q4_SAM_NONE_E) return Q4_SAM_NONE_E;
        const q4_sam_edge_t *e = &s->edges[ei];
        if (e->from == from && e->tok == tok) return ei;
        slot = (slot + 1u) & Q4_SAM_HT_MASK;
    }
}

static inline void sam_add_edge(q4_sam_t *s, uint16_t from, int32_t tok, uint16_t to) {
    if (s->n_edges >= Q4_SAM_MAX_EDGES) return;
    uint32_t ei = s->n_edges++;
    s->edges[ei].tok    = tok;
    s->edges[ei].from   = from;
    s->edges[ei].to     = to;
    s->edges[ei].next_e = s->st[from].head_e;
    s->st[from].head_e  = ei;
    uint32_t slot = sam_hash(from, tok);
    while (s->ht[slot] != Q4_SAM_NONE_E) slot = (slot + 1u) & Q4_SAM_HT_MASK;
    s->ht[slot] = ei;
}

void q4_sam_reset(q4_sam_t *s) {
    if (!s) return;
    memset(s->ht, 0xFF, Q4_SAM_HT_CAP * sizeof(uint32_t));
    s->n_states     = 1u;
    s->n_edges      = 0u;
    s->st[0].len    = 0u;
    s->st[0].endpos = 0u;
    s->st[0].head_e = Q4_SAM_NONE_E;
    s->st[0].link   = Q4_SAM_NONE_ST;
    s->last         = 0u;
    s->match_st     = 0u;
    s->match_len    = 0u;
    s->best_len     = 0u;
    s->best_endpos  = 0u;
}

q4_sam_t *q4_sam_create(void) {
    q4_sam_t *s = (q4_sam_t *)calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->st    = (q4_sam_state_t *)malloc((Q4_SAM_MAX_STATES + 2u) * sizeof(q4_sam_state_t));
    s->edges = (q4_sam_edge_t  *)malloc(Q4_SAM_MAX_EDGES * sizeof(q4_sam_edge_t));
    s->ht    = (uint32_t       *)malloc(Q4_SAM_HT_CAP * sizeof(uint32_t));
    if (!s->st || !s->edges || !s->ht) {
        q4_sam_destroy(s);
        return NULL;
    }
    q4_sam_reset(s);
    return s;
}

void q4_sam_destroy(q4_sam_t *s) {
    if (!s) return;
    free(s->st); free(s->edges); free(s->ht); free(s);
}

static void sam_extend_raw(q4_sam_t *s, int32_t tok, uint32_t pos) {
    /* 1. Advance online match cursor on `tok` against strictly PRIOR history [0..pos-1] */
    uint16_t ms = s->match_st;
    uint32_t ml = s->match_len;
    while (ms != 0u && sam_find_edge(s, ms, tok) == Q4_SAM_NONE_E) {
        ms = s->st[ms].link;
        ml = s->st[ms].len;
    }
    uint32_t mei = sam_find_edge(s, ms, tok);
    if (mei != Q4_SAM_NONE_E) {
        ms = s->edges[mei].to;
        ml++;
        s->best_len    = ml;
        s->best_endpos = s->st[ms].endpos;
    } else {
        ms = 0u;
        ml = 0u;
        s->best_len    = 0u;
        s->best_endpos = 0u;
    }
    s->match_st  = ms;
    s->match_len = ml;

    /* 2. Blumer online state extension */
    uint16_t cur = (uint16_t)(s->n_states++);
    s->st[cur].len    = s->st[s->last].len + 1u;
    s->st[cur].endpos = pos;
    s->st[cur].head_e = Q4_SAM_NONE_E;
    s->st[cur].link   = 0u;

    uint16_t p = s->last;
    uint32_t ei = Q4_SAM_NONE_E;
    while (p != Q4_SAM_NONE_ST && (ei = sam_find_edge(s, p, tok)) == Q4_SAM_NONE_E) {
        sam_add_edge(s, p, tok, cur);
        p = s->st[p].link;
    }
    if (p == Q4_SAM_NONE_ST) {
        s->st[cur].link = 0u;
    } else {
        uint16_t q = s->edges[ei].to;
        if (s->st[p].len + 1u == s->st[q].len) {
            s->st[cur].link = q;
        } else {
            uint16_t clone = (uint16_t)(s->n_states++);
            s->st[clone].len    = s->st[p].len + 1u;
            s->st[clone].endpos = s->st[q].endpos;
            s->st[clone].head_e = Q4_SAM_NONE_E;
            s->st[clone].link   = s->st[q].link;
            for (uint32_t ce = s->st[q].head_e; ce != Q4_SAM_NONE_E; ce = s->edges[ce].next_e) {
                sam_add_edge(s, clone, s->edges[ce].tok, s->edges[ce].to);
            }
            while (p != Q4_SAM_NONE_ST) {
                uint32_t pe = sam_find_edge(s, p, tok);
                if (pe == Q4_SAM_NONE_E || s->edges[pe].to != q) break;
                s->edges[pe].to = clone;
                p = s->st[p].link;
            }
            s->st[q].link = s->st[cur].link = clone;
            if (s->match_st == q && s->match_len <= s->st[clone].len) {
                s->match_st = clone;
            }
        }
    }
    /* Bounded 8-hop suffix-link endpos refresh -> prefers most-recent occurrence in strict O(1)! */
    uint16_t up = s->st[cur].link;
    for (uint32_t hops = 0u; hops < 8u && up != 0u && up != Q4_SAM_NONE_ST; hops++) {
        s->st[up].endpos = pos;
        up = s->st[up].link;
    }
    s->last = cur;
}

void q4_sam_push(q4_sam_t *s, const int32_t *hist, size_t hist_len_after_tok) {
    if (!s || !hist || hist_len_after_tok == 0u) return;
    if (s->n_states + 2u >= Q4_SAM_MAX_STATES || s->n_edges + 256u >= Q4_SAM_MAX_EDGES) {
        q4_sam_reset(s);
        size_t w0 = (hist_len_after_tok > Q4_SAM_REBUILD_WIN)
                  ? (hist_len_after_tok - Q4_SAM_REBUILD_WIN) : 0u;
        for (size_t i = w0; i < hist_len_after_tok; i++) {
            sam_extend_raw(s, hist[i], (uint32_t)i);
        }
        return;
    }
    size_t pos = hist_len_after_tok - 1u;
    sam_extend_raw(s, hist[pos], (uint32_t)pos);
}

uint32_t q4_sam_last_match_len(const q4_sam_t *s) {
    return s ? s->best_len : 0u;
}

bool q4_loop_guard_triggered(const int32_t *gen_toks, size_t n_gen, uint32_t min_repeats) {
    if (!gen_toks || min_repeats < 2u) return false;
    for (size_t pat = 4u; pat <= 32u; pat++) {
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

uint32_t q4_sam_draft(const q4_sam_t *s, const int32_t *hist, size_t hist_len,
                      uint32_t max_draft, uint32_t min_n, int32_t *out_drafts) {
    if (!s || !hist || !out_drafts || max_draft == 0u || s->best_len < min_n) return 0u;
    size_t start = (size_t)s->best_endpos + 1u;
    if (start >= hist_len) return 0u;
    size_t avail = hist_len - start;
    uint32_t take = (avail < (size_t)max_draft) ? (uint32_t)avail : max_draft;
    memcpy(out_drafts, hist + start, (size_t)take * sizeof(int32_t));
    return take;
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

void q4_spec_auto_choose(const q4_hw_info_t *hw,
                         double cache_hit_pct,
                         double ema_accept_rate,
                         q4_spec_mode_t *out_mode,
                         uint32_t *out_draft_n) {
    bool has_df  = hw && hw->has_dflash2;
    bool has_mtp = hw && hw->has_mtp;

    if (!has_df && !has_mtp) {
        *out_mode = Q4_SPEC_OFF;
        *out_draft_n = 0;
        return;
    }

    /* When expert cache is cold (<55% RAM hit), large K blows up unique cold experts
     * read from UFS per step; use light Dec 7 MTP-1 until warm (per #20)! */
    if (cache_hit_pct > 0.0 && cache_hit_pct < 55.0) {
        if (has_mtp) { *out_mode = Q4_SPEC_MTP; *out_draft_n = 1; }
        else         { *out_mode = Q4_SPEC_DFLASH2; *out_draft_n = 2; }
        return;
    }

    /* Moderate cache hit rate (55-78%): prioritize Dec 7 MTP-1/2 (beats DFlash2
     * on chat & prose with much lower MoE cold-expert fan-out M=2..3 vs M=8!). */
    if (cache_hit_pct > 0.0 && cache_hit_pct < 78.0) {
        if (has_mtp) { *out_mode = Q4_SPEC_MTP; *out_draft_n = (ema_accept_rate >= 0.45) ? 2u : 1u; }
        else         { *out_mode = Q4_SPEC_DFLASH2; *out_draft_n = 4u; }
        return;
    }

    /* Warm cache (>=78% RAM hit, or uncached/resident mode where hit_pct==0): */
    if (has_df && ema_accept_rate >= 0.35) {
        *out_mode = Q4_SPEC_DFLASH2;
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
        if (c->df_cooldown > 0u)  c->df_cooldown--;
        if (c->mtp_cooldown > 0u) c->mtp_cooldown--;
        return;
    }
    if (mode == Q4_SPEC_DFLASH2 && n_draft > 0u) {
        c->ema_df_draft_ms = ema_upd(c->ema_df_draft_ms, draft_ms, c->n_df);
        c->ema_df_ver_ms   = ema_upd(c->ema_df_ver_ms, verify_ms, c->n_df);
        c->ema_df_al       = ema_upd(c->ema_df_al, al, c->n_df);
        c->n_df++;
        if (c->mtp_cooldown > 0u) c->mtp_cooldown--;
        double base = (c->n_off > 0u && c->ema_off_ms > 0.0) ? c->ema_off_ms : 0.0;
        double tok_ms = (c->ema_df_draft_ms + c->ema_df_ver_ms) / ((c->ema_df_al > 1.0) ? c->ema_df_al : 1.0);
        if (base > 0.0) {
            if (c->ema_df_draft_ms > 1.8 * base) {
                c->df_disabled = true; /* structurally slow draft (e.g. #254 400ms vs 128ms off) */
                c->df_cooldown = 64u;
            } else if (tok_ms > 1.02 * base) {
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
        double per_tok = draft_ms / (double)n_draft;
        c->ema_mtp_draft_ms = ema_upd(c->ema_mtp_draft_ms, per_tok, c->n_mtp);
        c->ema_mtp_ver_ms   = ema_upd(c->ema_mtp_ver_ms, verify_ms, c->n_mtp);
        c->ema_mtp_al       = ema_upd(c->ema_mtp_al, al, c->n_mtp);
        c->n_mtp++;
        if (c->df_cooldown > 0u && !c->df_disabled) c->df_cooldown--;
        double base = (c->n_off > 0u && c->ema_off_ms > 0.0) ? c->ema_off_ms : 0.0;
        double tot_draft = c->ema_mtp_draft_ms * (double)n_draft;
        double tok_ms = (tot_draft + c->ema_mtp_ver_ms) / ((c->ema_mtp_al > 1.0) ? c->ema_mtp_al : 1.0);
        if (base > 0.0 && tok_ms > 1.02 * base) {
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
    if (!hw || (!hw->has_dflash2 && !hw->has_mtp)) {
        *out_mode = Q4_SPEC_OFF; *out_draft_n = 0u; return;
    }
    if (!cost || (cost->n_off == 0u && cost->n_df == 0u && cost->n_mtp == 0u)) {
        if (hybrid_spec && base_mode != Q4_SPEC_OFF) {
            base_dn = q4_hybridspec_choose_m(ema_accept_rate, cache_hit_pct,
                                             (base_mode == Q4_SPEC_DFLASH2) ? 7u : (Q4_MAX_DRAFT_K - 1u));
        }
        *out_mode = base_mode;
        *out_draft_n = base_dn;
        return;
    }

    const double base_ms = (cost->n_off > 0u && cost->ema_off_ms > 0.0) ? cost->ema_off_ms : 0.0;
    const bool df_avail  = hw->has_dflash2 && !cost->df_disabled && cost->df_cooldown == 0u;
    const bool mtp_avail = hw->has_mtp && cost->mtp_cooldown == 0u;

    /* Evaluate measured ms/tok for DFlash2 and MTP; reject any backend slower than off (1.02x guard). */
    bool df_measured = (cost->n_df > 0u && (cost->ema_df_draft_ms + cost->ema_df_ver_ms) > 0.0);
    bool mtp_measured = (cost->n_mtp > 0u && (cost->ema_mtp_draft_ms + cost->ema_mtp_ver_ms) > 0.0);
    double df_tok_ms = 1e18, mtp_tok_ms = 1e18;
    bool df_wins = false, mtp_wins = false;

    if (df_avail && df_measured) {
        double al = (cost->ema_df_al > 1.0) ? cost->ema_df_al : 1.0;
        df_tok_ms = (cost->ema_df_draft_ms + cost->ema_df_ver_ms) / al;
        double ref = (base_ms > 0.0) ? base_ms
                   : (cost->ema_df_ver_ms / (1.0 + (0.14 + 0.95 * (1.0 - ((cache_hit_pct > 0.0 ? cache_hit_pct : 85.0) * 0.01))) * (double)(base_dn ? base_dn : 4u)));
        df_wins = (cost->ema_df_draft_ms <= 1.8 * ref) && (df_tok_ms <= 1.02 * ref);
    }
    if (mtp_avail && mtp_measured) {
        double al = (cost->ema_mtp_al > 1.0) ? cost->ema_mtp_al : 1.0;
        double est_m = (al > 1.0) ? (al - 1.0) : 1.0;
        if (est_m < 1.0) est_m = 1.0;
        mtp_tok_ms = (cost->ema_mtp_draft_ms * est_m + cost->ema_mtp_ver_ms) / al;
        double ref = (base_ms > 0.0) ? base_ms
                   : (cost->ema_mtp_ver_ms / (1.0 + (0.14 + 0.95 * (1.0 - ((cache_hit_pct > 0.0 ? cache_hit_pct : 85.0) * 0.01))) * est_m));
        mtp_wins = (mtp_tok_ms <= 1.02 * ref);
    }

    /* Probe preferred unmeasured backend first (DFlash2 only if warm per base_mode) */
    if (base_mode == Q4_SPEC_DFLASH2 && df_avail && !df_measured) {
        *out_mode = Q4_SPEC_DFLASH2;
        *out_draft_n = hybrid_spec ? q4_hybridspec_choose_m(ema_accept_rate, cache_hit_pct, 7u) : base_dn;
        if (*out_draft_n > 4u && cost->n_df == 0u) *out_draft_n = 4u; /* lean 1-block initial probe */
        return;
    }
    if (mtp_avail && !mtp_measured && (base_mode == Q4_SPEC_MTP || !df_avail || (df_measured && !df_wins))) {
        *out_mode = Q4_SPEC_MTP;
        *out_draft_n = hybrid_spec ? q4_hybridspec_choose_m(ema_accept_rate, cache_hit_pct, 3u)
                                   : ((base_mode == Q4_SPEC_MTP && base_dn > 0u) ? base_dn : 2u);
        return;
    }

    /* Pick fastest winning measured backend vs baseline K=1 off */
    if (df_wins && (!mtp_wins || df_tok_ms <= mtp_tok_ms)) {
        *out_mode = Q4_SPEC_DFLASH2;
        double dr = (base_ms > 0.0) ? (cost->ema_df_draft_ms / base_ms) : 0.0;
        *out_draft_n = hybrid_spec
                     ? hybridspec_choose_m_with_draft(ema_accept_rate, cache_hit_pct, 7u, dr, 0.0)
                     : ((base_mode == Q4_SPEC_DFLASH2 && base_dn > 0u) ? base_dn : 4u);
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

    q4_engine_clear_abort(eng);
    if (q4_engine_ecache(eng)) q4_ecache_reset_turn_stats(q4_engine_ecache(eng));
    if (q4_engine_engram(eng)) q4_engram_reset_turn_stats(q4_engine_engram(eng));

    /* Full token history buffer (for Engram 3-gram hashing + repetition penalty + SAM) */
    size_t max_hist = (size_t)n_prompt + (size_t)gp.max_tokens + Q4_MAX_VERIFY_K + 4;
    int32_t *hist = (int32_t *)malloc(max_hist * sizeof(int32_t));
    if (!hist) return Q4_FINISH_ERROR;
    memcpy(hist, prompt_ids, (size_t)n_prompt * sizeof(int32_t));
    size_t hist_len = n_prompt;

    bool greedy = (gp.sample.temperature <= 0.0f || gp.sample.top_k == 1);
    bool has_model_draft = (hw->has_mtp || hw->has_dflash2);
    bool may_ngram = greedy && (gp.spec_mode == Q4_SPEC_NGRAM ||
                                (gp.ngram_first && gp.spec_mode != Q4_SPEC_OFF));
    bool may_model_spec = (gp.spec_mode != Q4_SPEC_OFF && gp.spec_mode != Q4_SPEC_NGRAM) && has_model_draft;
    bool may_spec = may_model_spec || may_ngram;
    bool sam_chained = (gp.spec_mode != Q4_SPEC_NGRAM);
    uint32_t alloc_sam_cap = gp.sam_max_k ? gp.sam_max_k
                           : (sam_chained ? 12u : Q4_SAM_MAX_DRAFT_K);
    if (alloc_sam_cap > Q4_SAM_MAX_DRAFT_K) alloc_sam_cap = Q4_SAM_MAX_DRAFT_K;
    size_t max_k = may_ngram ? (1u + (size_t)alloc_sam_cap) : (may_spec ? Q4_MAX_DRAFT_K : 1u);
    if (may_model_spec && max_k < Q4_MAX_DRAFT_K) max_k = Q4_MAX_DRAFT_K;

    q4_sam_t *sam = may_ngram ? q4_sam_create() : NULL;
    if (sam) {
        size_t s0 = (n_prompt > Q4_SAM_REBUILD_WIN) ? ((size_t)n_prompt - Q4_SAM_REBUILD_WIN) : 0u;
        for (size_t si = s0; si < (size_t)n_prompt; si++) {
            q4_sam_push(sam, hist, si + 1u);
        }
    }

    float *target_logits = (float *)malloc(max_k * (size_t)vocab * sizeof(float));
    float *draft_logits  = may_model_spec ? (float *)malloc((Q4_MAX_DRAFT_K - 1) * (size_t)vocab * sizeof(float)) : NULL;
    float *p_probs       = (may_model_spec && !greedy) ? (float *)malloc((size_t)vocab * sizeof(float)) : NULL;
    float *q_probs       = (may_model_spec && !greedy) ? (float *)malloc((size_t)vocab * sizeof(float)) : NULL;
    if (!target_logits || (may_model_spec && !draft_logits) || (may_model_spec && !greedy && (!p_probs || !q_probs))) {
        q4_sam_destroy(sam);
        free(hist); free(target_logits); free(draft_logits); free(p_probs); free(q_probs);
        return Q4_FINISH_ERROR;
    }

    q4_rng_t rng;
    q4_rng_seed(&rng, gp.sample.seed);

    q4_think_stream_t tstream;
    q4_think_stream_init(&tstream, tok, gp.think_effort);

    q4_turn_timings_t tm;
    memset(&tm, 0, sizeof(tm));

    /* ---- Phase 1: Chunked Prefill (chunk = 64 for HMX tile efficiency & fast abort) ---- */
    q4_engine_reset_kv(eng);

    /* #260: transient multimodal vision context (0 bytes / untouched on text-only turns!) */
    const float **vis_rows = NULL;
    int32_t      *vis_pos3d = NULL;
    int32_t       vis_delta = 0;
    if (gp.vis_spans && gp.n_vis_spans > 0u) {
        vis_rows  = (const float **)calloc((size_t)n_prompt, sizeof(const float *));
        vis_pos3d = (int32_t *)malloc((size_t)n_prompt * 3u * sizeof(int32_t));
        if (!vis_rows || !vis_pos3d ||
            q4_vis_build_pos3d(prompt_ids, n_prompt, gp.vis_spans, gp.n_vis_spans, vis_pos3d, &vis_delta) != 0 ||
            q4_vis_map_prompt_embs(prompt_ids, n_prompt, gp.vis_spans, gp.n_vis_spans, vis_rows) < 0) {
            free((void *)vis_rows); free(vis_pos3d);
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
    uint64_t td0 = tp0;
    uint32_t n_gen = 0;
    uint64_t spec_steps = 0, spec_proposed = 0, spec_accepted = 0;
    double   ema_acc = 0.65; /* optimistic prior so AUTO tests speculation immediately */
    q4_spec_cost_t scost;
    memset(&scost, 0, sizeof(scost));
    q4_spec_mode_t cur_mode = gp.spec_mode;

    uint32_t eng_ck = q4_engine_prefill_chunk(eng);
    uint32_t max_ck = (eng_ck > Q4_DEFAULT_PREFILL_CHUNK) ? eng_ck : Q4_DEFAULT_PREFILL_CHUNK;
    if (max_ck > Q4_LIVE_MAX_BATCH_K) max_ck = Q4_LIVE_MAX_BATCH_K;
    uint32_t CHUNK = gp.prefill_chunk ? gp.prefill_chunk : eng_ck;
    if (CHUNK == 0u || CHUNK > max_ck) CHUNK = max_ck;
    uint32_t pos = 0;
    bool prefill_ok = false;
    uint64_t prefill_miss_wait_ns = 0ULL;
    q4_finish_reason_t reason = Q4_FINISH_LENGTH;

    /* Stage-3b (#72/#83): optional whole-state prefix cache w/ interior pre-<think> anchor.
     * Strictly disabled when --prefix-cache-dir is not set (0 overhead, 0 behavior change). */
    q4_prefix_cache_t *pc = q4_engine_prefix_cache(eng);
    uint32_t pc_anchors[32];
    uint8_t  pc_kinds[32];
    uint32_t pc_n_anchors = 0u, pc_next_a = 0u;
    if (pc && n_prompt > 0) {
        int32_t think_id = tok ? q4_tok_special_id(tok, "<think>") : -1;
        if (think_id < 0) think_id = Q4_TOK_THINK_OPEN;
        pc_n_anchors = q4_prefix_collect_anchors(prompt_ids, n_prompt, think_id, true,
                                                 pc_anchors, pc_kinds, 32u);
        if (n_prompt > 1u) {
            q4_prefix_state_t rst;
            uint32_t mlen = 0u;
            uint8_t  mkind = 0u;
            if (q4_prefix_cache_load_best(pc, prompt_ids, n_prompt, n_prompt - 1u,
                                          &rst, &mlen, &mkind) == 1) {
                if (q4_engine_import_state(eng, &rst) == 0 && mlen < n_prompt) {
                    pos = mlen;
                    if (rst.has_rng) memcpy(rng.s, rst.rng_state, sizeof(rng.s)); /* B11 */
                    if (may_spec && hw->has_dflash2 &&
                        (gp.spec_mode == Q4_SPEC_DFLASH2 || gp.spec_mode == Q4_SPEC_AUTO) &&
                        rst.df_ctx_len == 0u && mlen > 0u) {
                        fprintf(stderr,
                                "[q4-npu] WARN: prefix_cache hit (pos=%u) has df_ctx_len=0; "
                                "DFlash2 skips uncached prefix taps until new tokens ingest\n",
                                mlen);
                    }
                    while (pc_next_a < pc_n_anchors && pc_anchors[pc_next_a] <= pos) pc_next_a++;
                }
                q4_prefix_state_free(&rst);
            }
        }
    }

    const uint32_t mtp_start = q4_mtp_catchup_start(n_prompt, gp.mtp_window);
    {
        bool lm_df = may_spec && hw->has_dflash2 &&
                     (gp.spec_mode == Q4_SPEC_DFLASH2 || gp.spec_mode == Q4_SPEC_AUTO);
        bool lm_mtp = may_spec && hw->has_mtp &&
                      (gp.spec_mode == Q4_SPEC_MTP || gp.spec_mode == Q4_SPEC_AUTO);
        if (!pc && !lm_df && n_prompt > pos + CHUNK && q4_engine_supports_layer_major(eng)) {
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
        bool want_df_taps = may_spec && hw->has_dflash2 &&
                            (gp.spec_mode == Q4_SPEC_DFLASH2 || gp.spec_mode == Q4_SPEC_AUTO);
        bool want_mtp_r   = may_spec && hw->has_mtp &&
                            (gp.spec_mode == Q4_SPEC_MTP || gp.spec_mode == Q4_SPEC_AUTO);
        /* Split cleanly at mtp_start so r_trunk_save[0] aligns with pos == mtp_start (#150/#154) */
        if (want_mtp_r && mtp_start > pos && pos + take > mtp_start) {
            take = mtp_start - pos;
        }
        bool is_last = (pos + take == n_prompt);
        bool need_mtp_chunk = want_mtp_r && (pos >= mtp_start);
        if (q4_engine_forward(eng, prompt_ids + pos, take, pos,
                              hist, (size_t)(pos + take),
                              false, want_df_taps || need_mtp_chunk,
                              is_last ? target_logits : NULL) != 0) {
            prompt_s = (double)(q4_now_ns() - tp0) * 1e-9;
            td0 = q4_now_ns();
            reason = Q4_FINISH_ERROR;
            goto cleanup;
        }
        if (want_df_taps) {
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
        if (pc && pc_next_a < pc_n_anchors && pos == pc_anchors[pc_next_a]) {
            q4_prefix_state_t snap;
            if (q4_engine_export_state(eng, prompt_ids, pos, &snap) == 0) {
                snap.has_rng = true;
                memcpy(snap.rng_state, rng.s, sizeof(snap.rng_state)); /* B11 */
                (void)q4_prefix_cache_save(pc, prompt_ids, pos,
                                           (q4_pc_anchor_kind_t)pc_kinds[pc_next_a], &snap);
                q4_prefix_state_free(&snap);
            }
            pc_next_a++;
        }
    }
    prefill_ok = true;
    prompt_s = (double)(q4_now_ns() - tp0) * 1e-9;
    if (q4_engine_ecache(eng)) {
        q4_expert_cache_stats_t pecs;
        q4_ecache_get_stats(q4_engine_ecache(eng), &pecs);
        prefill_miss_wait_ns = pecs.turn_miss_wait_ns;
    }

    /* ---- Phase 2: Autoregressive / Speculative Decode ---- */
    td0 = q4_now_ns();

    char stop_tail[256];
    size_t stop_tail_len = 0;
    char delta_buf[1024];

    /* #351: arXiv:2612.04869 / vllm#73762 sharper draft proposal q(x)^gamma (lossless under reject!) */
    q4_sample_params_t draft_sample;
    q4_spec_make_draft_sample(&gp.sample, gp.draft_temp_scale, gp.draft_temp_scale_set, &draft_sample);

    /* Sample first token directly from prefill logits */
    int32_t cur_tok = q4_sample_token(target_logits, vocab, &gp.sample, hist, hist_len, &rng);
    spec_steps = 1;

    populate_timings(eng, &tm, n_prompt, prompt_s, 0, 0.0, prefill_miss_wait_ns, cur_mode, 0, 0, 0, true);
    q4_engine_update_live_timings(eng, &tm, true);

    /* Helper macro to emit one verified token and check EOS / stop / abort / max_tokens */
    bool finished = false;
    uint32_t ngram_consec_rej = 0u;
    uint32_t ngram_cooldown = 0u;
    uint32_t think_toks = 0u;
    bool in_think = (gp.think_effort != Q4_THINK_OFF);
    int32_t think_close_id = tok ? q4_tok_special_id(tok, "</think>") : -1;
    if (think_close_id < 0) think_close_id = (int32_t)Q4_TOK_THINK_CLOSE;
    #define EMIT_VERIFIED_TOKEN(TOK_ID) do { \
        int32_t _tid = (TOK_ID); \
        if (!gp.ignore_eos && q4_tok_is_stop(tok, _tid)) { \
            reason = Q4_FINISH_STOP; finished = true; break; \
        } \
        if (out_tokens && n_gen < (uint32_t)gp.max_tokens) out_tokens[n_gen] = _tid; \
        hist[hist_len++] = _tid; \
        if (sam) q4_sam_push(sam, hist, hist_len); \
        n_gen++; \
        size_t _dlen = 0; \
        int _kind = q4_think_stream_push(&tstream, tok, _tid, delta_buf, sizeof(delta_buf), &_dlen); \
        if (_tid == think_close_id || _kind == 2) in_think = false; \
        else if (_kind == 1) think_toks++; \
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
        q4_engine_update_live_timings(eng, &tm, true); \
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
        if (n_gen >= (uint32_t)gp.max_tokens) { \
            reason = Q4_FINISH_LENGTH; finished = true; break; \
        } \
    } while (0)

    EMIT_VERIFIED_TOKEN(cur_tok);

    while (!finished) {
        if (q4_engine_abort_requested(eng)) { reason = Q4_FINISH_ABORT; break; }
        uint32_t rem = (uint32_t)gp.max_tokens - n_gen;

        /* Select mode and draft length for this step */
        uint32_t dn = 0;
        double cur_hit_pct = 0.0;
        if ((gp.spec_mode == Q4_SPEC_AUTO || gp.hybrid_spec || may_ngram) && q4_engine_ecache(eng)) {
            q4_expert_cache_stats_t ecs;
            q4_ecache_get_stats(q4_engine_ecache(eng), &ecs);
            if (ecs.turn_lookups > 0) cur_hit_pct = ecs.turn_hit_rate_pct;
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
        } else if (gp.spec_mode == Q4_SPEC_DFLASH2 && hw->has_dflash2) {
            cur_mode = Q4_SPEC_DFLASH2;
            if (gp.draft_n > 0) dn = (uint32_t)gp.draft_n;
            else if (gp.hybrid_spec) dn = q4_hybridspec_choose_m(ema_acc, cur_hit_pct, 7u);
            else dn = 7u;
            if (dn > 7u) dn = 7u;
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
                if (gp.draft_n > 0 && cur_mode != Q4_SPEC_OFF) {
                    dn = (uint32_t)gp.draft_n;
                    uint32_t cap_m = (cur_mode == Q4_SPEC_DFLASH2) ? 7u : (Q4_MAX_DRAFT_K - 1u);
                    if (dn > cap_m) dn = cap_m;
                }
            }
            if (cur_mode == Q4_SPEC_OFF && scost.n_off > 0u && gp.ngram_first && greedy) {
                cur_mode = Q4_SPEC_NGRAM;
                dn = (gp.draft_n > 0) ? (uint32_t)gp.draft_n : sam_cap;
                if (dn > sam_cap) dn = sam_cap;
            }
        } else if (gp.ngram_first && greedy) {
            cur_mode = Q4_SPEC_NGRAM;
            dn = (gp.draft_n > 0) ? (uint32_t)gp.draft_n : sam_cap;
            if (dn > sam_cap) dn = sam_cap;
        } else {
            cur_mode = Q4_SPEC_OFF; dn = 0;
        }

        if (dn >= rem) dn = (rem > 1) ? (rem - 1) : 0;
        double last_hit_pct = 0.0;
        if (gp.spec_mode == Q4_SPEC_AUTO && q4_engine_ecache(eng)) {
            q4_expert_cache_stats_t ecs;
            q4_ecache_get_stats(q4_engine_ecache(eng), &ecs);
            if (ecs.turn_lookups > 0) last_hit_pct = ecs.turn_hit_rate_pct;
        }
        /* B8: force deterministic </think> transition cleanly when thinking budget expires */
        bool force_think_close = (gp.thinking_budget > 0 && in_think &&
                                  think_toks >= (uint32_t)gp.thinking_budget &&
                                  think_close_id >= 0 && (uint32_t)think_close_id < vocab);
        if (force_think_close) dn = 0;
        else if (gp.thinking_budget > 0 && in_think) {
            uint32_t trem = (uint32_t)gp.thinking_budget - think_toks;
            if (dn >= trem) dn = (trem > 1u) ? (trem - 1u) : 0u;
        }

        if (cur_mode == Q4_SPEC_OFF || dn == 0) {
            /* Plain K=1 decode */
            uint64_t t_k1_0 = q4_now_ns();
            if (q4_engine_forward(eng, &cur_tok, 1, pos,
                                  hist, hist_len, false, may_model_spec, target_logits) != 0) {
                reason = Q4_FINISH_ERROR; break;
            }
            double k1_ms = (double)(q4_now_ns() - t_k1_0) * 1e-6;
            if (gp.spec_mode == Q4_SPEC_AUTO) {
                if (hw->has_dflash2 && !scost.df_disabled) {
                    (void)q4_engine_dflash2_ingest(eng, 1u, pos);
                }
                q4_spec_cost_record(&scost, Q4_SPEC_OFF, 0.0, k1_ms, 0u, 0u);
            }
            pos += 1;
            spec_steps++;
            cur_tok = force_think_close
                    ? think_close_id
                    : q4_sample_token(target_logits, vocab, &gp.sample, hist, hist_len, &rng);
            EMIT_VERIFIED_TOKEN(cur_tok);
            continue;
        }

        /* ---- Draft `dn` candidate tokens ---- */
        int32_t drafts[Q4_MAX_VERIFY_K];
        uint32_t actual_dn = 0;
        bool used_ngram = false;
        double step_draft_ms = 0.0;

        if (cur_mode == Q4_SPEC_NGRAM) {
            uint32_t ng_got = sam ? q4_sam_draft(sam, hist, hist_len, dn, 2u, drafts)
                                  : q4_ngram_draft(hist, hist_len, dn, 2u, 8u, drafts);
            for (uint32_t d = 0; d < ng_got; d++) {
                actual_dn++;
                if (!gp.ignore_eos && q4_tok_is_stop(tok, drafts[d])) break; /* B6 */
            }
            used_ngram = (actual_dn > 0u);
        } else if (gp.ngram_first && greedy) {
            uint32_t ng_cap = sam_cap;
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
        }

        if (!used_ngram && cur_mode == Q4_SPEC_MTP) {
            uint64_t t_dr0 = q4_now_ns();
            int32_t dprev = cur_tok;
            for (uint32_t d = 0; d < dn; d++) {
                float *drow = draft_logits + (size_t)d * vocab;
                if (q4_engine_mtp_draft(eng, dprev, pos + d, d, drow) != 0) break;
                int32_t dtok = q4_sample_token(drow, vocab, &draft_sample, hist, hist_len, &rng);
                drafts[d] = dtok;
                dprev = dtok;
                actual_dn++;
                if (!gp.ignore_eos && q4_tok_is_stop(tok, dtok)) break;
            }
            step_draft_ms = (double)(q4_now_ns() - t_dr0) * 1e-6;
        } else if (!used_ngram && cur_mode == Q4_SPEC_DFLASH2) {
            /* DFlash2 parallel block draft (up to 7 proposals conditioned on target taps) */
            uint64_t t_dr0 = q4_now_ns();
            int32_t sel_toks[Q4_MAX_DRAFT_K];
            float   sel_probs[Q4_MAX_DRAFT_K];
            for (uint32_t d = 0; d < Q4_MAX_DRAFT_K; d++) {
                sel_toks[d]  = -1;
                sel_probs[d] = 1.0f;
            }
            const bool use_reach = (gp.draft_reach_min > 0.0f && isfinite(gp.draft_reach_min));
            const float reach_temp = (gp.sample.temperature > 0.0f) ? gp.sample.temperature : 1.0f;
            if (q4_engine_dflash2_draft_ex(eng, cur_tok, pos, dn, draft_logits,
                                           greedy ? sel_toks : NULL,
                                           (greedy && use_reach) ? sel_probs : NULL) == 0) {
                double cum_prob = 1.0;
                for (uint32_t d = 0; d < dn; d++) {
                    if (greedy && sel_toks[d] >= 0 && (uint32_t)sel_toks[d] < vocab) {
                        if (use_reach) {
                            float p_d = sel_probs[d];
                            if (!isfinite(p_d) || p_d > 1.0f) p_d = 1.0f;
                            if (p_d < 0.0f) p_d = 0.0f;
                            cum_prob *= (double)p_d;
                            if (d > 0u && cum_prob < (double)gp.draft_reach_min) break;
                        }
                        drafts[d] = sel_toks[d];
                        actual_dn++;
                        if (!gp.ignore_eos && q4_tok_is_stop(tok, drafts[d])) break; /* B6 */
                        if (use_reach && cum_prob < (double)gp.draft_reach_min) break;
                    } else {
                        float *drow = draft_logits + (size_t)d * vocab;
                        float max_l = 0.0f, inv_t = 1.0f;
                        double sum_e = 0.0;
                        bool have_norm = false;
                        if (use_reach) {
                            have_norm = spec_logit_norm(drow, vocab, reach_temp, &max_l, &inv_t, &sum_e);
                            if (have_norm && d > 0u) {
                                /* Pre-sample bound using distribution max_p_d (independent of drafts[d] draw -> lossless!) */
                                double max_p_d = 1.0 / sum_e;
                                if (cum_prob * max_p_d < (double)gp.draft_reach_min) break;
                            }
                        }
                        drafts[d] = q4_sample_token(drow, vocab, &draft_sample, hist, hist_len, &rng);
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
                            if (cum_prob < (double)gp.draft_reach_min) break;
                        }
                    }
                }
                /* HeteroSpec (#134): dynamic K in {0,2,4,8} under --spec auto (lossless verify!) */
                if (gp.spec_mode == Q4_SPEC_AUTO && !use_reach && actual_dn > 0u) {
                    uint32_t hk = q4_heterospec_choose_k(greedy ? NULL : draft_logits, vocab,
                                                         actual_dn, last_hit_pct, ema_acc);
                    if (hk == 0u) actual_dn = 0u;
                    else if (hk - 1u < actual_dn) actual_dn = hk - 1u;
                }
            }
            step_draft_ms = (double)(q4_now_ns() - t_dr0) * 1e-6;
        }

        if (actual_dn == 0) {
            /* Fallback to K=1 if draft call declined (or n-gram miss) */
            uint64_t t_fb0 = q4_now_ns();
            if (q4_engine_forward(eng, &cur_tok, 1, pos, hist, hist_len, false, may_model_spec, target_logits) != 0) {
                reason = Q4_FINISH_ERROR; break;
            }
            double fb_ms = (double)(q4_now_ns() - t_fb0) * 1e-6;
            if (gp.spec_mode == Q4_SPEC_AUTO) {
                if (hw->has_dflash2 && !scost.df_disabled) {
                    (void)q4_engine_dflash2_ingest(eng, 1u, pos);
                }
                q4_spec_cost_record(&scost, Q4_SPEC_OFF, 0.0, fb_ms, 0u, 0u);
            }
            pos += 1;
            spec_steps++;
            cur_tok = q4_sample_token(target_logits, vocab, &gp.sample, hist, hist_len, &rng);
            EMIT_VERIFIED_TOKEN(cur_tok);
            continue;
        }

        /* Verify block: [cur_tok, drafts[0], ..., drafts[actual_dn - 1]] (size K = 1 + actual_dn) */
        uint64_t t_ver0 = q4_now_ns();
        uint32_t K = 1u + actual_dn;
        int32_t verify_in[Q4_MAX_VERIFY_K];
        verify_in[0] = cur_tok;
        for (uint32_t d = 0; d < actual_dn; d++) {
            verify_in[1u + d] = drafts[d];
            hist[hist_len + d] = drafts[d]; /* temporary view for Engram 3-gram hashing */
        }

        const bool use_nomut = q4_engine_supports_nomut_verify(eng);
        if (use_nomut) {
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

        /* Exact greedy match OR lossless speculative rejection sampling */
        uint32_t accepted = 0;
        int32_t next_tok = 0;
        bool rejected = false;

        for (uint32_t d = 0; d < actual_dn; d++) {
            const float *trow = target_logits + (size_t)d * vocab;
            if (greedy) {
                int32_t targ = q4_sample_token(trow, vocab, &gp.sample, hist, hist_len + d, &rng);
                if (targ == drafts[d]) {
                    accepted++;
                } else {
                    next_tok = targ;
                    rejected = true;
                    break;
                }
            } else {
                const float *drow = draft_logits + (size_t)d * vocab;
                q4_build_probs(trow, vocab, &gp.sample,    hist, hist_len + d, p_probs);
                q4_build_probs(drow, vocab, &draft_sample, hist, hist_len + d, q_probs);
                int32_t chosen = 0;
                if (q4_spec_reject_sample(p_probs, q_probs, vocab, drafts[d], &rng, &chosen)) {
                    accepted++;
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
            const float *bonus_row = target_logits + (size_t)actual_dn * vocab;
            next_tok = q4_sample_token(bonus_row, vocab, &gp.sample, hist, hist_len + actual_dn, &rng);
        }

        spec_accepted += accepted;
        if (used_ngram && cur_mode != Q4_SPEC_NGRAM) {
            if (accepted == 0u) {
                if (ngram_consec_rej < 2u) ngram_consec_rej++;
                if (ngram_consec_rej >= 2u) ngram_cooldown = 12u;
            } else {
                ngram_consec_rej = 0u;
                ngram_cooldown = 0u;
            }
        }
        if (!used_ngram || cur_mode == Q4_SPEC_NGRAM) {
            double step_rate = (double)accepted / (double)actual_dn;
            ema_acc = 0.7 * ema_acc + 0.3 * step_rate;
        }

        /* Commit strictly the `1 + accepted` valid tokens (0-byte-diff DeltaNet/QSA/PLE!) */
        uint32_t n_keep  = 1u + accepted;
        uint32_t new_pos = pos + n_keep;
        if (use_nomut) {
            if (q4_engine_state_commit(eng, n_keep, K) != 0) {
                reason = Q4_FINISH_ERROR; break;
            }
            if (cur_mode == Q4_SPEC_DFLASH2 || (gp.spec_mode == Q4_SPEC_AUTO && hw->has_dflash2 && !scost.df_disabled)) {
                (void)q4_engine_dflash2_ingest(eng, n_keep, pos);
            }
            if ((cur_mode == Q4_SPEC_MTP || (gp.spec_mode == Q4_SPEC_AUTO && hw->has_mtp)) && accepted > 0) {
                /* Catch up blk.40 MTP KV over accepted prefix R[pos..pos+accepted-1] with next tokens */
                (void)q4_engine_mtp_catchup(eng, verify_in + 1u, accepted, pos);
            }
        } else if (accepted < actual_dn) {
            q4_engine_state_rollback(eng, pos);
            if (q4_engine_forward(eng, verify_in, n_keep, pos,
                                  hist, hist_len + accepted,
                                  false, true, NULL) != 0) {
                reason = Q4_FINISH_ERROR; break;
            }
            if (!used_ngram && cur_mode == Q4_SPEC_DFLASH2) {
                q4_engine_dflash2_rewind(eng, new_pos);
            }
        }
        if (gp.spec_mode == Q4_SPEC_AUTO && !used_ngram &&
            (cur_mode == Q4_SPEC_DFLASH2 || cur_mode == Q4_SPEC_MTP)) {
            double step_ver_ms = (double)(q4_now_ns() - t_ver0) * 1e-6;
            q4_spec_cost_record(&scost, cur_mode, step_draft_ms, step_ver_ms, actual_dn, accepted);
        }
        pos = new_pos;

        /* Emit accepted draft tokens, followed by replacement / bonus `next_tok` */
        for (uint32_t d = 0; d < accepted && !finished; d++) {
            EMIT_VERIFIED_TOKEN(drafts[d]);
        }
        if (!finished) {
            cur_tok = next_tok;
            EMIT_VERIFIED_TOKEN(cur_tok);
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
    q4_engine_clear_vision_ctx(eng);
    free((void *)vis_rows);
    free(vis_pos3d);
    {
        double final_gs = (double)(q4_now_ns() - td0) * 1e-9;
        /* #211 §8(b): never divide full n_prompt by partial abort/error elapsed time! */
        uint32_t rep_prompt = prefill_ok ? n_prompt : ((reason == Q4_FINISH_ERROR) ? 0u : pos);
        populate_timings(eng, &tm, rep_prompt, prompt_s, n_gen, final_gs, prefill_miss_wait_ns, cur_mode,
                         spec_steps, spec_proposed, spec_accepted, true);
        q4_engine_update_live_timings(eng, &tm, false);
        if (out_timings) *out_timings = tm;
        if (out_n_tokens) *out_n_tokens = n_gen;
    }

    q4_sam_destroy(sam);
    free(hist);
    free(target_logits);
    free(draft_logits);
    free(p_probs);
    free(q_probs);
    return reason;
}
