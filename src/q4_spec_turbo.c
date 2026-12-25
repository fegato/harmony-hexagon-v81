/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_spec_turbo.c - Harmony Zero-Loss Multi-Source Hybrid Speculative Decoding
 *                   & In-Memory Radix Prefix Tree Engine
 *
 * Zero-middleware, zero-decode-allocation ISO C11 implementation:
 *   - Subsystem 1: Bounded (< 2 MiB) O(1) Prompt & Multi-Turn Session Suffix
 *     Automaton / Rolling-Hash Multi-Length N-Gram Index (n = 2..16, PLD+/REST).
 *   - Subsystem 2: Deterministic Zero-Entropy Grammar / JSON / Tool-Call
 *     Auto-Drafter supporting Harmony's 34 canonical tool schemas + custom schemas.
 *   - Subsystem 3: Adaptive-Depth Confidence-Gated Hybrid Cascade
 *     (Grammar -> PLD+/REST -> Dynamic-Depth Astra-Tree DFlash2, K_dyn in [1..16])
 *     with mathematically provable 0.000% loss Greedy + Leviathan/Chen FP64
 *     residual rejection sampling (linear + multi-branch trees).
 *   - Subsystem 4: SGLang-style Compressed In-Memory Radix Prefix Tree with
 *     O(prefix_len) exact lookup, zero-tombstone backward-shift edge hashing,
 *     64-token zero-fragmentation block pool, ancestor pinning, and leaf-first
 *     LRU eviction.
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_spec_turbo.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* =========================================================================
 * 0. Internal Timing, Hashing & PRNG Helpers
 * ========================================================================= */

static double st_now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1.0e6 + (double)ts.tv_nsec * 1.0e-3;
}

static inline uint64_t st_rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t st_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t st_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static uint32_t st_next_pow2_u32(uint32_t v) {
    if (v <= 1u) return 1u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return (v == UINT32_MAX) ? 0x80000000u : (v + 1u);
}

void q4_spec_turbo_rng_seed(q4_spec_turbo_rng_t *rng, uint64_t seed) {
    if (!rng) return;
    uint64_t x = seed ? seed : 0xA0761D6478BD642FULL;
    rng->s[0] = st_splitmix64(&x);
    rng->s[1] = st_splitmix64(&x);
    rng->s[2] = st_splitmix64(&x);
    rng->s[3] = st_splitmix64(&x);
    if ((rng->s[0] | rng->s[1] | rng->s[2] | rng->s[3]) == 0ULL) {
        rng->s[0] = 0x9E3779B97F4A7C15ULL;
    }
}

uint64_t q4_spec_turbo_rng_next_u64(q4_spec_turbo_rng_t *rng) {
    if (!rng) return 0ULL;
    const uint64_t result = st_rotl64(rng->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t      = rng->s[1] << 17;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = st_rotl64(rng->s[3], 45);
    return result;
}

double q4_spec_turbo_rng_next_f64(q4_spec_turbo_rng_t *rng) {
    /* Exact 53-bit uniform double in [0.0, 1.0) */
    return (double)(q4_spec_turbo_rng_next_u64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

/* Prefix-merging branch insertion into an ancestor-closed draft tree (0..max_k-1).
 * Preserves parent[i] < i, depth[i] == depth[parent[i]] + 1, and unique sibling tokens. */
static uint32_t st_tree_merge_branch(int32_t *tree_toks,
                                     int8_t *tree_parent,
                                     uint8_t *tree_depth,
                                     float *tree_probs,
                                     uint32_t *io_n_nodes,
                                     uint32_t max_nodes,
                                     const int32_t *branch_toks,
                                     const float *branch_probs,
                                     uint32_t branch_len) {
    if (!tree_toks || !tree_parent || !tree_depth || !io_n_nodes || !branch_toks || branch_len == 0u) {
        return 0u;
    }
    if (max_nodes > Q4_SPEC_TURBO_MAX_DRAFT) max_nodes = Q4_SPEC_TURBO_MAX_DRAFT;

    int8_t cur_parent = -1;
    uint8_t cur_depth = 0u;
    uint32_t added = 0u;

    for (uint32_t i = 0u; i < branch_len; i++) {
        int32_t tok = branch_toks[i];
        int found = -1;
        for (uint32_t j = 0u; j < *io_n_nodes; j++) {
            if (tree_parent[j] == cur_parent && tree_toks[j] == tok) {
                found = (int)j;
                break;
            }
        }
        if (found >= 0) {
            cur_parent = (int8_t)found;
            cur_depth  = tree_depth[found];
            continue;
        }
        if (*io_n_nodes >= max_nodes) break;
        uint32_t idx = *io_n_nodes;
        tree_toks[idx]   = tok;
        tree_parent[idx] = cur_parent;
        tree_depth[idx]  = (uint8_t)(cur_depth + 1u);
        if (tree_probs) {
            float p = branch_probs ? branch_probs[i] : 1.0f;
            if (!isfinite(p) || p <= 0.0f) p = 1.0f;
            if (p > 1.0f) p = 1.0f;
            tree_probs[idx] = p;
        }
        (*io_n_nodes)++;
        added++;
        cur_parent = (int8_t)idx;
        cur_depth  = tree_depth[idx];
    }
    return added;
}

static uint32_t st_tree_count_leaves(const int8_t *parent, uint32_t n_nodes) {
    if (!parent || n_nodes == 0u) return 0u;
    uint32_t has_child_mask = 0u;
    for (uint32_t i = 0u; i < n_nodes && i < 32u; i++) {
        if (parent[i] >= 0 && (uint32_t)parent[i] < n_nodes) {
            has_child_mask |= (1u << (uint32_t)parent[i]);
        }
    }
    uint32_t leaves = 0u;
    for (uint32_t i = 0u; i < n_nodes && i < 32u; i++) {
        if ((has_child_mask & (1u << i)) == 0u) leaves++;
    }
    return leaves;
}

/* =========================================================================
 * 1. Subsystem 1: Bounded < 2 MiB O(1) Suffix / Multi-Length N-Gram Automaton
 * ========================================================================= */

#define ST_PLD_NG_BUCKETS_MAX  32768u /* 32K x 2-way x 8 B = 512 KiB */
#define ST_PLD_HT2_CAP_MAX     32768u /* 32K x 4 B = 128 KiB */
#define ST_PLD_NONE_POS        0u     /* 0 = empty (stored logical positions are 1-based) */
#define ST_PLD_MAX_EXTEND_BACK 64u    /* Extra exact backward verification beyond n=16 */
#define ST_PLD_MAX_2G_SCAN     128u   /* Bounded reverse 2-gram fallback scan */
#define ST_PLD_MAX_REST_CANDS  8u

typedef struct st_pld_ng_slot {
    uint32_t sig;     /* 0 = empty; high 32 bits of mixed (n, rolling_hash) */
    uint32_t pos_1b;  /* 1-based logical stream position in [1 .. epoch_total] */
} st_pld_ng_slot_t;

typedef struct st_pld_ng_bucket {
    st_pld_ng_slot_t way[2]; /* way[0]=newest overall, way[1]=newest corpus or collision victim */
} st_pld_ng_bucket_t;

struct q4_spec_turbo_pld {
    q4_spec_turbo_pld_cfg_t cfg;
    uint32_t                ring_cap;    /* power of 2 <= 65536 */
    uint32_t                ring_mask;
    uint32_t                ht2_cap;     /* power of 2 <= 32768 */
    uint32_t                ht2_mask;
    uint32_t                ng_cap;      /* power of 2 <= 32768 */
    uint32_t                ng_mask;
    uint64_t                total_pushed;
    uint32_t                epoch_pos;   /* 1-based monotonic pos; rebased safely at 0xF0000000 */
    size_t                  alloc_bytes;

    /* All arrays allocated ONCE at create(); strictly 0 reallocs during decode! */
    int32_t                *tokens;      /* [ring_cap] */
    uint8_t                *src_tags;    /* [ring_cap] */
    uint16_t               *doc_ids;     /* [ring_cap] */
    uint32_t               *prev_2g;     /* [ring_cap] intrusive reverse chain */
    uint32_t               *head_2g;     /* [ht2_cap] newest 1-based pos per 2-gram bucket */
    st_pld_ng_bucket_t     *ng_table;    /* [ng_cap] 2-way multi-length rolling-hash index */
};

static inline uint32_t pld_hash2(int32_t a, int32_t b, uint32_t mask) {
    uint64_t x = ((uint64_t)(uint32_t)a << 32) ^ (uint64_t)(uint32_t)b;
    return (uint32_t)st_mix64(x) & mask;
}

static inline bool pld_pos_alive(const q4_spec_turbo_pld_t *pld, uint32_t pos_1b) {
    if (pos_1b == ST_PLD_NONE_POS || pos_1b > pld->epoch_pos) return false;
    return (pld->epoch_pos - pos_1b) < pld->ring_cap;
}

static inline uint32_t pld_ring_idx(const q4_spec_turbo_pld_t *pld, uint32_t pos_1b) {
    return (pos_1b - 1u) & pld->ring_mask;
}

static inline void pld_ng_key(uint64_t rolling_h, uint32_t n, uint32_t ng_mask,
                              uint32_t *out_bucket, uint32_t *out_sig) {
    uint64_t hk = st_mix64(rolling_h ^ ((uint64_t)n << 56));
    uint32_t sig = (uint32_t)(hk >> 32);
    if (sig == 0u) sig = 1u;
    *out_bucket = (uint32_t)(hk & (uint64_t)ng_mask);
    *out_sig    = sig;
}

void q4_spec_turbo_pld_cfg_default(q4_spec_turbo_pld_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->ring_cap         = Q4_SPEC_TURBO_PLD_DEFAULT_RING_CAP;
    cfg->min_match_len    = Q4_SPEC_TURBO_PLD_DEFAULT_MIN_N;
    cfg->max_match_len    = Q4_SPEC_TURBO_MAX_NGRAM;
    cfg->max_draft_k      = Q4_SPEC_TURBO_PLD_DEFAULT_MAX_K;
    cfg->prefer_corpus    = true;
    cfg->enable_rest_tree = true;
    cfg->respect_doc_id   = true;
}

static size_t pld_calc_bytes(uint32_t ring_cap, uint32_t ht2_cap, uint32_t ng_cap) {
    return sizeof(q4_spec_turbo_pld_t)
         + (size_t)ring_cap * (sizeof(int32_t) + sizeof(uint8_t) + sizeof(uint16_t) + sizeof(uint32_t))
         + (size_t)ht2_cap * sizeof(uint32_t)
         + (size_t)ng_cap * sizeof(st_pld_ng_bucket_t);
}

q4_spec_turbo_pld_t *q4_spec_turbo_pld_create(const q4_spec_turbo_pld_cfg_t *cfg_in) {
    q4_spec_turbo_pld_cfg_t cfg;
    if (cfg_in) cfg = *cfg_in;
    else q4_spec_turbo_pld_cfg_default(&cfg);

    if (cfg.ring_cap < 1024u) cfg.ring_cap = 1024u;
    if (cfg.ring_cap > 65536u) cfg.ring_cap = 65536u;
    cfg.ring_cap = st_next_pow2_u32(cfg.ring_cap);
    if (cfg.ring_cap > 65536u) cfg.ring_cap = 65536u;

    if (cfg.min_match_len < Q4_SPEC_TURBO_MIN_NGRAM) cfg.min_match_len = Q4_SPEC_TURBO_MIN_NGRAM;
    if (cfg.min_match_len > Q4_SPEC_TURBO_MAX_NGRAM) cfg.min_match_len = Q4_SPEC_TURBO_MAX_NGRAM;
    if (cfg.max_match_len < cfg.min_match_len) cfg.max_match_len = cfg.min_match_len;
    if (cfg.max_match_len > Q4_SPEC_TURBO_MAX_NGRAM) cfg.max_match_len = Q4_SPEC_TURBO_MAX_NGRAM;
    if (cfg.max_draft_k == 0u) cfg.max_draft_k = Q4_SPEC_TURBO_PLD_DEFAULT_MAX_K;
    if (cfg.max_draft_k > Q4_SPEC_TURBO_MAX_DRAFT) cfg.max_draft_k = Q4_SPEC_TURBO_MAX_DRAFT;

    uint32_t ht2_cap = (cfg.ring_cap >= 65536u) ? ST_PLD_HT2_CAP_MAX : (cfg.ring_cap / 2u);
    if (ht2_cap < 512u) ht2_cap = 512u;
    uint32_t ng_cap = (cfg.ring_cap >= 65536u) ? ST_PLD_NG_BUCKETS_MAX : (cfg.ring_cap / 2u);
    if (ng_cap < 512u) ng_cap = 512u;

    /* Enforce hard < 2 MiB memory ceiling unconditionally */
    while (pld_calc_bytes(cfg.ring_cap, ht2_cap, ng_cap) > Q4_SPEC_TURBO_PLD_MAX_BYTES) {
        if (ng_cap > 512u) ng_cap >>= 1u;
        else if (ht2_cap > 512u) ht2_cap >>= 1u;
        else if (cfg.ring_cap > 1024u) cfg.ring_cap >>= 1u;
        else break;
    }

    q4_spec_turbo_pld_t *pld = (q4_spec_turbo_pld_t *)calloc(1u, sizeof(*pld));
    if (!pld) return NULL;

    pld->cfg         = cfg;
    pld->ring_cap    = cfg.ring_cap;
    pld->ring_mask   = cfg.ring_cap - 1u;
    pld->ht2_cap     = ht2_cap;
    pld->ht2_mask    = ht2_cap - 1u;
    pld->ng_cap      = ng_cap;
    pld->ng_mask     = ng_cap - 1u;
    pld->alloc_bytes = pld_calc_bytes(cfg.ring_cap, ht2_cap, ng_cap);

    pld->tokens   = (int32_t *)calloc(pld->ring_cap, sizeof(int32_t));
    pld->src_tags = (uint8_t *)calloc(pld->ring_cap, sizeof(uint8_t));
    pld->doc_ids  = (uint16_t *)calloc(pld->ring_cap, sizeof(uint16_t));
    pld->prev_2g  = (uint32_t *)calloc(pld->ring_cap, sizeof(uint32_t));
    pld->head_2g  = (uint32_t *)calloc(pld->ht2_cap, sizeof(uint32_t));
    pld->ng_table = (st_pld_ng_bucket_t *)calloc(pld->ng_cap, sizeof(st_pld_ng_bucket_t));

    if (!pld->tokens || !pld->src_tags || !pld->doc_ids ||
        !pld->prev_2g || !pld->head_2g || !pld->ng_table) {
        q4_spec_turbo_pld_destroy(pld);
        return NULL;
    }
    return pld;
}

void q4_spec_turbo_pld_destroy(q4_spec_turbo_pld_t *pld) {
    if (!pld) return;
    free(pld->tokens);
    free(pld->src_tags);
    free(pld->doc_ids);
    free(pld->prev_2g);
    free(pld->head_2g);
    free(pld->ng_table);
    free(pld);
}

void q4_spec_turbo_pld_reset(q4_spec_turbo_pld_t *pld) {
    if (!pld) return;
    memset(pld->head_2g, 0, (size_t)pld->ht2_cap * sizeof(uint32_t));
    memset(pld->ng_table, 0, (size_t)pld->ng_cap * sizeof(st_pld_ng_bucket_t));
    memset(pld->prev_2g, 0, (size_t)pld->ring_cap * sizeof(uint32_t));
    pld->total_pushed = 0ULL;
    pld->epoch_pos    = 0u;
}

size_t q4_spec_turbo_pld_mem_bytes(const q4_spec_turbo_pld_t *pld) {
    return pld ? pld->alloc_bytes : 0u;
}

uint64_t q4_spec_turbo_pld_total_pushed(const q4_spec_turbo_pld_t *pld) {
    return pld ? pld->total_pushed : 0ULL;
}

uint32_t q4_spec_turbo_pld_ring_cap(const q4_spec_turbo_pld_t *pld) {
    return pld ? pld->ring_cap : 0u;
}

/* Safe rebase if 32-bit epoch_pos approaches wrap (~4B tokens in one session). */
static void pld_maybe_rebase_epoch(q4_spec_turbo_pld_t *pld) {
    if (pld->epoch_pos < 0xF0000000u) return;
    /* Keep the active ring_cap window intact by clearing stale hash pointers */
    memset(pld->head_2g, 0, (size_t)pld->ht2_cap * sizeof(uint32_t));
    memset(pld->ng_table, 0, (size_t)pld->ng_cap * sizeof(st_pld_ng_bucket_t));
    memset(pld->prev_2g, 0, (size_t)pld->ring_cap * sizeof(uint32_t));
    pld->epoch_pos = 0u;
}

int q4_spec_turbo_pld_push_one(q4_spec_turbo_pld_t *pld,
                               int32_t token,
                               q4_spec_turbo_src_tag_t src_tag,
                               uint16_t doc_id) {
    if (!pld) return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    pld_maybe_rebase_epoch(pld);

    const uint32_t pos_1b = pld->epoch_pos + 1u;
    const uint32_t ridx   = pld_ring_idx(pld, pos_1b);
    pld->tokens[ridx]     = token;
    pld->src_tags[ridx]   = (uint8_t)src_tag;
    pld->doc_ids[ridx]    = doc_id;
    pld->prev_2g[ridx]    = ST_PLD_NONE_POS;
    pld->epoch_pos        = pos_1b;
    pld->total_pushed++;

    if (pos_1b < 2u) return Q4_SPEC_TURBO_OK;

    const uint32_t prev_1b  = pos_1b - 1u;
    const uint32_t prev_idx = pld_ring_idx(pld, prev_1b);
    if (!pld->cfg.respect_doc_id || pld->doc_ids[prev_idx] == doc_id) {
        const uint32_t h2 = pld_hash2(pld->tokens[prev_idx], token, pld->ht2_mask);
        pld->prev_2g[ridx] = pld->head_2g[h2];
        pld->head_2g[h2]   = pos_1b;
    }

    /* Update O(1) multi-length rolling-hash index for n = 2 .. max_match_len */
    const uint32_t max_n = (pos_1b < pld->cfg.max_match_len) ? pos_1b : pld->cfg.max_match_len;
    const bool is_corpus = (src_tag != Q4_SPEC_TURBO_SRC_GEN);
    uint64_t h = 0x9E3779B97F4A7C15ULL;

    for (uint32_t k = 0u; k < max_n; k++) {
        const uint32_t p = pos_1b - k;
        if (!pld_pos_alive(pld, p)) break;
        const uint32_t idx = pld_ring_idx(pld, p);
        if (k > 0u && pld->cfg.respect_doc_id && pld->doc_ids[idx] != doc_id) {
            break;
        }
        const int32_t tk = pld->tokens[idx];
        h = st_mix64(h ^ ((uint64_t)(uint32_t)tk + 0x517CC1B727220A95ULL * (uint64_t)(k + 1u)));

        const uint32_t n = k + 1u;
        if (n >= Q4_SPEC_TURBO_MIN_NGRAM) {
            uint32_t bkt = 0u, sig = 0u;
            pld_ng_key(h, n, pld->ng_mask, &bkt, &sig);
            st_pld_ng_bucket_t *bk = &pld->ng_table[bkt];

            if (bk->way[0].sig == sig) {
                /* Never store identical pos_1b in both ways; preserve prior occurrence in way[1]
                 * so live tail queries (exclude_pos_1b == pos_1b) still hit the earlier match. */
                if (bk->way[0].pos_1b != pos_1b && pld_pos_alive(pld, bk->way[0].pos_1b)) {
                    bool way0_is_corpus =
                        (pld->src_tags[pld_ring_idx(pld, bk->way[0].pos_1b)] != (uint8_t)Q4_SPEC_TURBO_SRC_GEN);
                    bool way1_is_live_corpus_same =
                        (bk->way[1].sig == sig &&
                         bk->way[1].pos_1b != pos_1b &&
                         pld_pos_alive(pld, bk->way[1].pos_1b) &&
                         pld->src_tags[pld_ring_idx(pld, bk->way[1].pos_1b)] != (uint8_t)Q4_SPEC_TURBO_SRC_GEN);
                    if (way0_is_corpus || !way1_is_live_corpus_same || !pld->cfg.prefer_corpus) {
                        bk->way[1] = bk->way[0];
                    }
                }
                bk->way[0].pos_1b = pos_1b;
            } else {
                if (bk->way[0].sig != 0u &&
                    bk->way[0].pos_1b != pos_1b &&
                    pld_pos_alive(pld, bk->way[0].pos_1b)) {
                    /* Preserve way[1] only if it already holds a distinct live occurrence for sig. */
                    if (!(bk->way[1].sig == sig &&
                          bk->way[1].pos_1b != pos_1b &&
                          pld_pos_alive(pld, bk->way[1].pos_1b))) {
                        bk->way[1] = bk->way[0];
                    }
                }
                bk->way[0].sig    = sig;
                bk->way[0].pos_1b = pos_1b;
            }
            (void)is_corpus;
        }
    }

    return Q4_SPEC_TURBO_OK;
}

int q4_spec_turbo_pld_ingest(q4_spec_turbo_pld_t *pld,
                             const int32_t *tokens,
                             size_t n_tokens,
                             q4_spec_turbo_src_tag_t src_tag,
                             uint16_t doc_id) {
    if (!pld || (!tokens && n_tokens > 0u)) return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    for (size_t i = 0u; i < n_tokens; i++) {
        int rc = q4_spec_turbo_pld_push_one(pld, tokens[i], src_tag, doc_id);
        if (rc != Q4_SPEC_TURBO_OK) return rc;
    }
    return Q4_SPEC_TURBO_OK;
}

/* Verify exact suffix equality at candidate `cand_1b` against `qbuf[0..qlen-1]` and
 * extend backwards up to `qlen` (or `ST_PLD_MAX_EXTEND_BACK`) to get true exact match_len. */
static uint32_t pld_exact_match_len(const q4_spec_turbo_pld_t *pld,
                                    uint32_t cand_1b,
                                    uint32_t exclude_pos_1b,
                                    const int32_t *qbuf,
                                    uint32_t qlen) {
    if (cand_1b == ST_PLD_NONE_POS || cand_1b == exclude_pos_1b) return 0u;
    if (!pld_pos_alive(pld, cand_1b)) return 0u;
    /* Must have at least 1 valid continuation token after cand_1b */
    if (cand_1b >= pld->epoch_pos) return 0u;
    if (!pld_pos_alive(pld, cand_1b + 1u)) return 0u;

    const uint32_t cand_idx = pld_ring_idx(pld, cand_1b);
    const uint16_t cand_doc = pld->doc_ids[cand_idx];
    if (pld->cfg.respect_doc_id &&
        pld->doc_ids[pld_ring_idx(pld, cand_1b + 1u)] != cand_doc) {
        return 0u;
    }

    uint32_t max_check = qlen;
    if (max_check > ST_PLD_MAX_EXTEND_BACK) max_check = ST_PLD_MAX_EXTEND_BACK;
    if (max_check > cand_1b) max_check = cand_1b;

    uint32_t matched = 0u;
    while (matched < max_check) {
        uint32_t p = cand_1b - matched;
        if (!pld_pos_alive(pld, p)) break;
        uint32_t ridx = pld_ring_idx(pld, p);
        if (matched > 0u && pld->cfg.respect_doc_id && pld->doc_ids[ridx] != cand_doc) {
            break;
        }
        if (pld->tokens[ridx] != qbuf[qlen - 1u - matched]) break;
        matched++;
    }
    return matched;
}

typedef struct st_pld_cand {
    uint32_t pos_1b;
    uint32_t match_len;
    bool     is_corpus;
} st_pld_cand_t;

static void pld_record_cand(st_pld_cand_t *cands, uint32_t *io_n,
                            uint32_t pos_1b, uint32_t mlen, bool is_corpus) {
    for (uint32_t i = 0u; i < *io_n; i++) {
        if (cands[i].pos_1b == pos_1b) return;
    }
    if (*io_n < ST_PLD_MAX_REST_CANDS) {
        cands[*io_n].pos_1b    = pos_1b;
        cands[*io_n].match_len = mlen;
        cands[*io_n].is_corpus = is_corpus;
        (*io_n)++;
    } else {
        /* Replace strictly worst candidate if new one is longer */
        uint32_t worst = 0u;
        for (uint32_t i = 1u; i < ST_PLD_MAX_REST_CANDS; i++) {
            if (cands[i].match_len < cands[worst].match_len ||
                (cands[i].match_len == cands[worst].match_len && cands[i].pos_1b < cands[worst].pos_1b)) {
                worst = i;
            }
        }
        if (mlen > cands[worst].match_len ||
            (mlen == cands[worst].match_len && pos_1b > cands[worst].pos_1b)) {
            cands[worst].pos_1b    = pos_1b;
            cands[worst].match_len = mlen;
            cands[worst].is_corpus = is_corpus;
        }
    }
}

static uint32_t pld_extract_continuation(const q4_spec_turbo_pld_t *pld,
                                         uint32_t cand_1b,
                                         uint32_t max_k,
                                         int32_t *out_toks) {
    const uint16_t cand_doc = pld->doc_ids[pld_ring_idx(pld, cand_1b)];
    uint32_t take = 0u;
    while (take < max_k) {
        uint32_t p = cand_1b + 1u + take;
        if (p > pld->epoch_pos || !pld_pos_alive(pld, p)) break;
        uint32_t ridx = pld_ring_idx(pld, p);
        if (pld->cfg.respect_doc_id && pld->doc_ids[ridx] != cand_doc) break;
        out_toks[take++] = pld->tokens[ridx];
    }
    return take;
}

uint32_t q4_spec_turbo_pld_draft(const q4_spec_turbo_pld_t *pld,
                                 const int32_t *query_tail,
                                 size_t query_len,
                                 uint32_t max_k,
                                 q4_spec_turbo_pld_match_t *out) {
    if (out) memset(out, 0, sizeof(*out));
    if (!pld || !out || pld->epoch_pos < 2u) return 0u;

    uint32_t eff_k = (max_k > 0u) ? max_k : pld->cfg.max_draft_k;
    if (eff_k > Q4_SPEC_TURBO_MAX_DRAFT) eff_k = Q4_SPEC_TURBO_MAX_DRAFT;

    /* Copy up to ST_PLD_MAX_EXTEND_BACK trailing query tokens onto tiny stack buffer */
    int32_t  qbuf[ST_PLD_MAX_EXTEND_BACK];
    memset(qbuf, 0, sizeof(qbuf));
    uint32_t qlen = 0u;
    uint32_t exclude_pos_1b = ST_PLD_NONE_POS;

    uint32_t min_n = pld->cfg.min_match_len;
    if (min_n < Q4_SPEC_TURBO_MIN_NGRAM) min_n = Q4_SPEC_TURBO_MIN_NGRAM;
    if (min_n > Q4_SPEC_TURBO_MAX_NGRAM) min_n = Q4_SPEC_TURBO_MAX_NGRAM;

    if (query_tail != NULL) {
        if (query_len < (size_t)min_n) return 0u;
        qlen = (query_len > (size_t)ST_PLD_MAX_EXTEND_BACK)
             ? ST_PLD_MAX_EXTEND_BACK : (uint32_t)query_len;
        memcpy(qbuf, query_tail + (query_len - (size_t)qlen), (size_t)qlen * sizeof(int32_t));
        /* If query tail matches the very latest pushed suffix, exclude epoch_pos itself */
        if (pld->tokens[pld_ring_idx(pld, pld->epoch_pos)] == qbuf[qlen - 1u]) {
            exclude_pos_1b = pld->epoch_pos;
        }
    } else {
        /* Query directly against live trailing ring stream */
        uint32_t avail = (pld->epoch_pos < pld->ring_cap) ? pld->epoch_pos : pld->ring_cap;
        if (avail < min_n) return 0u;
        qlen = (avail > ST_PLD_MAX_EXTEND_BACK) ? ST_PLD_MAX_EXTEND_BACK : avail;
        uint32_t start_1b = pld->epoch_pos - qlen + 1u;
        for (uint32_t i = 0u; i < qlen; i++) {
            qbuf[i] = pld->tokens[pld_ring_idx(pld, start_1b + i)];
        }
        exclude_pos_1b = pld->epoch_pos;
    }

    if (qlen < Q4_SPEC_TURBO_MIN_NGRAM || qlen > ST_PLD_MAX_EXTEND_BACK) return 0u;

    uint32_t max_n = pld->cfg.max_match_len;
    if (max_n > Q4_SPEC_TURBO_MAX_NGRAM) max_n = Q4_SPEC_TURBO_MAX_NGRAM;
    if (max_n > qlen) max_n = qlen;
    if (max_n < min_n) return 0u;

    /* Compute all 15 rolling suffix hashes H(2..max_n) in one O(max_n) pass */
    uint64_t hashes[Q4_SPEC_TURBO_MAX_NGRAM + 1u];
    memset(hashes, 0, sizeof(hashes));
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (uint32_t k = 0u; k < max_n; k++) {
        int32_t tk = qbuf[qlen - 1u - k];
        h = st_mix64(h ^ ((uint64_t)(uint32_t)tk + 0x517CC1B727220A95ULL * (uint64_t)(k + 1u)));
        hashes[k + 1u] = h;
    }

    st_pld_cand_t cands[ST_PLD_MAX_REST_CANDS];
    uint32_t n_cands = 0u;
    uint32_t best_len = 0u;

    /* 1. O(1) multi-length rolling-hash probes from longest n down to min_n */
    for (uint32_t n = max_n; n >= min_n; n--) {
        if (best_len > n && n_cands >= 2u) break;
        uint32_t bkt = 0u, sig = 0u;
        pld_ng_key(hashes[n], n, pld->ng_mask, &bkt, &sig);
        const st_pld_ng_bucket_t *bk = &pld->ng_table[bkt];
        for (uint32_t w = 0u; w < 2u; w++) {
            if (bk->way[w].sig != sig) continue;
            uint32_t pos = bk->way[w].pos_1b;
            uint32_t mlen = pld_exact_match_len(pld, pos, exclude_pos_1b, qbuf, qlen);
            if (mlen >= min_n) {
                bool is_corp = (pld->src_tags[pld_ring_idx(pld, pos)] != (uint8_t)Q4_SPEC_TURBO_SRC_GEN);
                pld_record_cand(cands, &n_cands, pos, mlen, is_corp);
                if (mlen > best_len) best_len = mlen;
            }
        }
        if (n == min_n) break;
    }

    /* 2. Bounded 2-gram reverse-chain backup (catches hash evictions & finds REST siblings) */
    if (best_len == 0u || (pld->cfg.enable_rest_tree && n_cands < 2u)) {
        const uint32_t h2 = pld_hash2(qbuf[qlen - 2u], qbuf[qlen - 1u], pld->ht2_mask);
        uint32_t p = pld->head_2g[h2];
        for (uint32_t steps = 0u; p != ST_PLD_NONE_POS && steps < ST_PLD_MAX_2G_SCAN; steps++) {
            if (!pld_pos_alive(pld, p)) break;
            uint32_t next_p = pld->prev_2g[pld_ring_idx(pld, p)];
            uint32_t mlen = pld_exact_match_len(pld, p, exclude_pos_1b, qbuf, qlen);
            if (mlen >= min_n && mlen >= best_len) {
                bool is_corp = (pld->src_tags[pld_ring_idx(pld, p)] != (uint8_t)Q4_SPEC_TURBO_SRC_GEN);
                pld_record_cand(cands, &n_cands, p, mlen, is_corp);
                if (mlen > best_len) best_len = mlen;
            }
            if (next_p >= p) break; /* Guard against wrap cycles */
            p = next_p;
        }
    }

    if (n_cands == 0u || best_len < min_n) return 0u;

    /* Select primary winner among longest exact matches (corpus tie-break, else newest) */
    uint32_t best_i = 0u;
    for (uint32_t i = 0u; i < n_cands; i++) {
        if (cands[i].match_len > cands[best_i].match_len) {
            best_i = i;
        } else if (cands[i].match_len == cands[best_i].match_len) {
            if (pld->cfg.prefer_corpus && cands[i].is_corpus != cands[best_i].is_corpus) {
                if (cands[i].is_corpus) best_i = i;
            } else if (cands[i].pos_1b > cands[best_i].pos_1b) {
                best_i = i;
            }
        }
    }

    int32_t primary_toks[Q4_SPEC_TURBO_MAX_DRAFT];
    uint32_t primary_len = pld_extract_continuation(pld, cands[best_i].pos_1b, eff_k, primary_toks);
    if (primary_len == 0u) return 0u;

    /* Check divergence against tied longest-suffix matches */
    uint32_t agree_len = primary_len;
    bool diverged = false;
    uint32_t tied_alts[ST_PLD_MAX_REST_CANDS];
    uint32_t n_alts = 0u;

    for (uint32_t i = 0u; i < n_cands; i++) {
        if (i == best_i || cands[i].match_len != cands[best_i].match_len) continue;
        int32_t alt_toks[Q4_SPEC_TURBO_MAX_DRAFT];
        uint32_t alt_len = pld_extract_continuation(pld, cands[i].pos_1b, eff_k, alt_toks);
        if (alt_len == 0u) continue;
        uint32_t d = 0u;
        uint32_t lim = (alt_len < primary_len) ? alt_len : primary_len;
        while (d < lim && alt_toks[d] == primary_toks[d]) d++;
        if (d < lim) {
            diverged = true;
            if (d < agree_len) agree_len = d;
            tied_alts[n_alts++] = i;
        }
    }

    float base_conf = 0.70f + 0.025f * (float)(best_len > 12u ? 12u : best_len);
    if (base_conf > 0.99f) base_conf = 0.99f;

    float primary_probs[Q4_SPEC_TURBO_MAX_DRAFT];
    for (uint32_t i = 0u; i < primary_len; i++) {
        primary_probs[i] = base_conf;
    }

    uint32_t n_nodes = 0u;
    if (pld->cfg.enable_rest_tree && n_alts > 0u && eff_k >= 2u) {
        /* Build a clean REST-style prefix-merged tree combining primary + diverging tied matches */
        uint32_t primary_budget = eff_k;
        if (n_alts >= 1u && eff_k >= 4u) {
            /* Reserve room so at least 1-2 alternate branches fit cleanly */
            uint32_t reserve = (n_alts * 2u < eff_k / 2u) ? (n_alts * 2u) : (eff_k / 2u);
            if (reserve > 0u && eff_k > reserve) primary_budget = eff_k - reserve;
        }
        uint32_t take_p = (primary_len < primary_budget) ? primary_len : primary_budget;
        (void)st_tree_merge_branch(out->tokens, out->parent, out->depth, out->confidence,
                                   &n_nodes, eff_k, primary_toks, primary_probs, take_p);
        for (uint32_t ai = 0u; ai < n_alts && n_nodes < eff_k; ai++) {
            int32_t alt_toks[Q4_SPEC_TURBO_MAX_DRAFT];
            uint32_t alt_len = pld_extract_continuation(pld, cands[tied_alts[ai]].pos_1b, eff_k, alt_toks);
            if (alt_len == 0u) continue;
            float alt_probs[Q4_SPEC_TURBO_MAX_DRAFT];
            for (uint32_t j = 0u; j < alt_len; j++) alt_probs[j] = base_conf * 0.85f;
            (void)st_tree_merge_branch(out->tokens, out->parent, out->depth, out->confidence,
                                       &n_nodes, eff_k, alt_toks, alt_probs, alt_len);
        }
    } else {
        /* Linear chain (truncate at agree_len if diverged and non-empty common prefix) */
        uint32_t take_p = primary_len;
        if (diverged && agree_len > 0u && agree_len < take_p) {
            take_p = agree_len;
        }
        (void)st_tree_merge_branch(out->tokens, out->parent, out->depth, out->confidence,
                                   &n_nodes, eff_k, primary_toks, primary_probs, take_p);
    }

    out->n_draft     = n_nodes;
    out->match_len   = best_len;
    out->n_branches  = st_tree_count_leaves(out->parent, n_nodes);
    out->matched_src = (q4_spec_turbo_src_tag_t)pld->src_tags[pld_ring_idx(pld, cands[best_i].pos_1b)];
    out->diverged    = diverged;
    out->agree_len   = agree_len;
    return n_nodes;
}

/* =========================================================================
 * 2. Subsystem 2: Deterministic Zero-Entropy Grammar / JSON / Tool Auto-Drafter
 * ========================================================================= */

typedef struct st_tok_seq {
    int32_t  toks[Q4_SPEC_TURBO_MAX_PHRASE_TOKS];
    uint32_t len;
} st_tok_seq_t;

typedef struct st_gram_param {
    char                       name[Q4_SPEC_TURBO_MAX_NAME_LEN];
    uint32_t                   name_len;
    q4_spec_turbo_param_type_t type;
    bool                       required;
    /* Pre-tokenized structural entries (0 decode-time allocations!) */
    st_tok_seq_t               json_first_entry; /* "\"key\": " or "\"key\": \"" */
    st_tok_seq_t               json_next_entry;  /* ", \"key\": " or ", \"key\": \"" */
    st_tok_seq_t               xml_entry;        /* "<parameter=key>\n" */
} st_gram_param_t;

typedef struct st_gram_schema {
    char            name[Q4_SPEC_TURBO_MAX_NAME_LEN];
    uint32_t        name_len;
    st_gram_param_t params[Q4_SPEC_TURBO_MAX_PARAMS];
    uint32_t        n_params;
    st_tok_seq_t    json_full_header; /* "name\", \"arguments\": {" + optional first key */
    st_tok_seq_t    xml_full_header;  /* "name>\n" + optional first parameter */
} st_gram_schema_t;

typedef enum st_gtool_phase {
    GTOOL_OUTSIDE = 0,
    GTOOL_OPEN,        /* Just saw <tool_call>; expecting {"name": " or \n<function= */
    GTOOL_NAME,        /* Inside tool name string / <function=NAME */
    GTOOL_AFTER_NAME,  /* Saw closing " after name; expecting , "arguments": { */
    GTOOL_ARGS_KEY,    /* Inside arguments object expecting key or } */
    GTOOL_ARGS_COLON,  /* Finished key string, expecting : */
    GTOOL_ARGS_VAL,    /* Inside argument value (string/number/bool/nested) */
    GTOOL_ARGS_AFTER,  /* Just finished a value at depth==1; expecting , or } */
    GTOOL_XML_BODY,    /* Inside Qwen4 XML <parameter=...> value */
    GTOOL_XML_AFTER_P, /* Just saw </parameter> in Qwen4 XML */
    GTOOL_CLOSING      /* Expecting </tool_call> */
} st_gtool_phase_t;

struct q4_spec_turbo_grammar {
    q4_spec_turbo_gram_cfg_t cfg;
    st_gram_schema_t         schemas[Q4_SPEC_TURBO_MAX_SCHEMAS];
    uint32_t                 n_schemas;

    /* Pre-tokenized structural boilerplate (populated at create()) */
    st_tok_seq_t             seq_json_open;        /* {"name": " */
    st_tok_seq_t             seq_json_args_open;   /* ", "arguments": { */
    st_tok_seq_t             seq_json_args_after;  /* , "arguments": { */
    st_tok_seq_t             seq_json_colon_val;   /* :  */
    st_tok_seq_t             seq_json_colon_str;   /* : " */
    st_tok_seq_t             seq_json_close_tool;  /* }} + </tool_call> */
    st_tok_seq_t             seq_xml_open;         /* \n<function= */
    st_tok_seq_t             seq_xml_close_tool;   /* \n</function>\n + </tool_call> */

    /* Live zero-alloc parser state */
    st_gtool_phase_t         phase;
    bool                     in_tool_call;
    int                      active_schema;        /* -1 if unresolved */
    uint32_t                 seen_params_mask;
    uint32_t                 json_depth;
    uint32_t                 json_overflow_depth; /* Extra nesting past Q4_SPEC_TURBO_MAX_JSON_DEPTH */
    uint8_t                  json_stack[Q4_SPEC_TURBO_MAX_JSON_DEPTH]; /* '{' or '[' */
    bool                     in_str;
    bool                     str_escape;
    char                     prefix_buf[Q4_SPEC_TURBO_MAX_NAME_LEN];
    uint32_t                 prefix_len;
    char                     cur_key[Q4_SPEC_TURBO_MAX_NAME_LEN];
    uint32_t                 cur_key_len;
    uint8_t                  close_braces_seen;
    char                     xml_tail[32];
    uint32_t                 xml_tail_len;
};

/* Harmony's 34 canonical registered tool schemas */
typedef struct st_builtin_schema_def {
    const char                *name;
    uint32_t                   n_params;
    q4_spec_turbo_param_spec_t params[4];
} st_builtin_schema_def_t;

static const st_builtin_schema_def_t k_harmony_34_schemas[Q4_SPEC_TURBO_HARMONY_NUM_SCHEMAS] = {
    { "read_file",       3u, { {"path", Q4_SPEC_TURBO_PTYPE_STRING, true},  {"start_line", Q4_SPEC_TURBO_PTYPE_NUMBER, false}, {"end_line", Q4_SPEC_TURBO_PTYPE_NUMBER, false} } },
    { "write_file",      2u, { {"path", Q4_SPEC_TURBO_PTYPE_STRING, true},  {"content", Q4_SPEC_TURBO_PTYPE_STRING, true} } },
    { "edit_file",       3u, { {"path", Q4_SPEC_TURBO_PTYPE_STRING, true},  {"target", Q4_SPEC_TURBO_PTYPE_STRING, true},     {"replacement", Q4_SPEC_TURBO_PTYPE_STRING, true} } },
    { "list_dir",        2u, { {"path", Q4_SPEC_TURBO_PTYPE_STRING, true},  {"recursive", Q4_SPEC_TURBO_PTYPE_BOOL, false} } },
    { "grep_search",     2u, { {"pattern", Q4_SPEC_TURBO_PTYPE_STRING, true},{"path", Q4_SPEC_TURBO_PTYPE_STRING, false} } },
    { "docx_read",       1u, { {"path", Q4_SPEC_TURBO_PTYPE_STRING, true} } },
    { "docx_edit",       3u, { {"path", Q4_SPEC_TURBO_PTYPE_STRING, true},  {"section", Q4_SPEC_TURBO_PTYPE_STRING, true},    {"content", Q4_SPEC_TURBO_PTYPE_STRING, true} } },
    { "xlsx_read",       3u, { {"path", Q4_SPEC_TURBO_PTYPE_STRING, true},  {"sheet", Q4_SPEC_TURBO_PTYPE_STRING, false},     {"range", Q4_SPEC_TURBO_PTYPE_STRING, false} } },
    { "xlsx_edit",       4u, { {"path", Q4_SPEC_TURBO_PTYPE_STRING, true},  {"sheet", Q4_SPEC_TURBO_PTYPE_STRING, true},      {"cell", Q4_SPEC_TURBO_PTYPE_STRING, true}, {"value", Q4_SPEC_TURBO_PTYPE_STRING, true} } },
    { "pptx_read",       2u, { {"path", Q4_SPEC_TURBO_PTYPE_STRING, true},  {"slide", Q4_SPEC_TURBO_PTYPE_NUMBER, false} } },
    { "pptx_edit",       4u, { {"path", Q4_SPEC_TURBO_PTYPE_STRING, true},  {"slide", Q4_SPEC_TURBO_PTYPE_NUMBER, true},      {"title", Q4_SPEC_TURBO_PTYPE_STRING, true}, {"body", Q4_SPEC_TURBO_PTYPE_STRING, true} } },
    { "pdf_extract",     2u, { {"path", Q4_SPEC_TURBO_PTYPE_STRING, true},  {"pages", Q4_SPEC_TURBO_PTYPE_STRING, false} } },
    { "ocr_read",        2u, { {"image_path", Q4_SPEC_TURBO_PTYPE_STRING, true}, {"language", Q4_SPEC_TURBO_PTYPE_STRING, false} } },
    { "screen_capture",  3u, { {"target_tokens", Q4_SPEC_TURBO_PTYPE_NUMBER, false}, {"som", Q4_SPEC_TURBO_PTYPE_BOOL, false}, {"compact", Q4_SPEC_TURBO_PTYPE_BOOL, false} } },
    { "ui_click",        3u, { {"som_id", Q4_SPEC_TURBO_PTYPE_NUMBER, false}, {"x", Q4_SPEC_TURBO_PTYPE_NUMBER, false},       {"y", Q4_SPEC_TURBO_PTYPE_NUMBER, false} } },
    { "ui_type",         2u, { {"text", Q4_SPEC_TURBO_PTYPE_STRING, true},  {"submit", Q4_SPEC_TURBO_PTYPE_BOOL, false} } },
    { "gui_batch",       1u, { {"actions", Q4_SPEC_TURBO_PTYPE_ARRAY, true} } },
    { "shell_exec",      2u, { {"command", Q4_SPEC_TURBO_PTYPE_STRING, true},{"timeout_ms", Q4_SPEC_TURBO_PTYPE_NUMBER, false} } },
    { "code_eval",       2u, { {"language", Q4_SPEC_TURBO_PTYPE_STRING, true},{"code", Q4_SPEC_TURBO_PTYPE_STRING, true} } },
    { "search_web",      2u, { {"query", Q4_SPEC_TURBO_PTYPE_STRING, true}, {"max_results", Q4_SPEC_TURBO_PTYPE_NUMBER, false} } },
    { "fetch_url",       2u, { {"url", Q4_SPEC_TURBO_PTYPE_STRING, true},   {"max_bytes", Q4_SPEC_TURBO_PTYPE_NUMBER, false} } },
    { "get_weather",     3u, { {"city", Q4_SPEC_TURBO_PTYPE_STRING, true},  {"days", Q4_SPEC_TURBO_PTYPE_NUMBER, false},      {"metric", Q4_SPEC_TURBO_PTYPE_BOOL, false} } },
    { "calculator",      1u, { {"expression", Q4_SPEC_TURBO_PTYPE_STRING, true} } },
    { "calendar_list",   2u, { {"start_date", Q4_SPEC_TURBO_PTYPE_STRING, true}, {"end_date", Q4_SPEC_TURBO_PTYPE_STRING, false} } },
    { "calendar_create", 3u, { {"title", Q4_SPEC_TURBO_PTYPE_STRING, true}, {"start_time", Q4_SPEC_TURBO_PTYPE_STRING, true}, {"duration_min", Q4_SPEC_TURBO_PTYPE_NUMBER, false} } },
    { "contacts_search", 1u, { {"query", Q4_SPEC_TURBO_PTYPE_STRING, true} } },
    { "send_message",    2u, { {"recipient", Q4_SPEC_TURBO_PTYPE_STRING, true}, {"body", Q4_SPEC_TURBO_PTYPE_STRING, true} } },
    { "notes_create",    2u, { {"title", Q4_SPEC_TURBO_PTYPE_STRING, true}, {"content", Q4_SPEC_TURBO_PTYPE_STRING, true} } },
    { "notes_search",    1u, { {"query", Q4_SPEC_TURBO_PTYPE_STRING, true} } },
    { "alarm_set",       2u, { {"time", Q4_SPEC_TURBO_PTYPE_STRING, true},  {"label", Q4_SPEC_TURBO_PTYPE_STRING, false} } },
    { "memory_store",    2u, { {"key", Q4_SPEC_TURBO_PTYPE_STRING, true},   {"value", Q4_SPEC_TURBO_PTYPE_STRING, true} } },
    { "memory_search",   2u, { {"query", Q4_SPEC_TURBO_PTYPE_STRING, true}, {"top_k", Q4_SPEC_TURBO_PTYPE_NUMBER, false} } },
    { "hub_list_servers",0u, { {NULL, Q4_SPEC_TURBO_PTYPE_STRING, false} } },
    { "hub_call_tool",   3u, { {"server", Q4_SPEC_TURBO_PTYPE_STRING, true},{"tool", Q4_SPEC_TURBO_PTYPE_STRING, true},       {"arguments", Q4_SPEC_TURBO_PTYPE_OBJECT, true} } }
};

static uint32_t gram_encode_str(const q4_spec_turbo_grammar_t *g,
                                const char *s, size_t len,
                                int32_t *out, uint32_t max_out) {
    if (!g || !g->cfg.encode_fn || !s || len == 0u || !out || max_out == 0u) return 0u;
    int n = g->cfg.encode_fn(g->cfg.tok_user, s, len, out, max_out);
    return (n > 0) ? ((uint32_t)n <= max_out ? (uint32_t)n : max_out) : 0u;
}

static void gram_encode_seq(const q4_spec_turbo_grammar_t *g,
                            const char *s, st_tok_seq_t *seq) {
    memset(seq, 0, sizeof(*seq));
    if (!s || !s[0]) return;
    seq->len = gram_encode_str(g, s, strlen(s), seq->toks, Q4_SPEC_TURBO_MAX_PHRASE_TOKS);
}

static void gram_append_tok(st_tok_seq_t *seq, int32_t tok) {
    if (seq->len < Q4_SPEC_TURBO_MAX_PHRASE_TOKS) {
        seq->toks[seq->len++] = tok;
    }
}

void q4_spec_turbo_gram_cfg_default(q4_spec_turbo_gram_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->mode            = Q4_SPEC_TURBO_GRAM_JSON_TOOL;
    cfg->tok_tool_open   = Q4_SPEC_TURBO_TOK_TOOL_OPEN;
    cfg->tok_tool_close  = Q4_SPEC_TURBO_TOK_TOOL_CLOSE;
    cfg->load_harmony_34 = true;
}

q4_spec_turbo_grammar_t *q4_spec_turbo_grammar_create(const q4_spec_turbo_gram_cfg_t *cfg_in) {
    q4_spec_turbo_grammar_t *g = (q4_spec_turbo_grammar_t *)calloc(1u, sizeof(*g));
    if (!g) return NULL;
    if (cfg_in) g->cfg = *cfg_in;
    else q4_spec_turbo_gram_cfg_default(&g->cfg);

    if (g->cfg.tok_tool_open == 0)  g->cfg.tok_tool_open  = Q4_SPEC_TURBO_TOK_TOOL_OPEN;
    if (g->cfg.tok_tool_close == 0) g->cfg.tok_tool_close = Q4_SPEC_TURBO_TOK_TOOL_CLOSE;

    /* Pre-tokenize structural templates once at creation time */
    gram_encode_seq(g, "{\"name\": \"", &g->seq_json_open);
    gram_encode_seq(g, "\", \"arguments\": {", &g->seq_json_args_open);
    gram_encode_seq(g, ", \"arguments\": {", &g->seq_json_args_after);
    gram_encode_seq(g, ": ", &g->seq_json_colon_val);
    gram_encode_seq(g, ": \"", &g->seq_json_colon_str);
    gram_encode_seq(g, "}}", &g->seq_json_close_tool);
    if (g->cfg.tok_tool_close > 0) gram_append_tok(&g->seq_json_close_tool, g->cfg.tok_tool_close);

    gram_encode_seq(g, "\n<function=", &g->seq_xml_open);
    gram_encode_seq(g, "\n</function>\n", &g->seq_xml_close_tool);
    if (g->cfg.tok_tool_close > 0) gram_append_tok(&g->seq_xml_close_tool, g->cfg.tok_tool_close);

    g->active_schema = -1;
    if (g->cfg.load_harmony_34) {
        (void)q4_spec_turbo_grammar_register_harmony_34(g);
    }
    return g;
}

void q4_spec_turbo_grammar_destroy(q4_spec_turbo_grammar_t *g) {
    free(g);
}

void q4_spec_turbo_grammar_reset(q4_spec_turbo_grammar_t *g) {
    if (!g) return;
    g->phase            = GTOOL_OUTSIDE;
    g->in_tool_call     = false;
    g->active_schema    = -1;
    g->seen_params_mask    = 0u;
    g->json_depth          = 0u;
    g->json_overflow_depth = 0u;
    g->in_str              = false;
    g->str_escape       = false;
    g->prefix_len       = 0u;
    g->cur_key_len      = 0u;
    g->close_braces_seen = 0u;
    g->xml_tail_len     = 0u;
    g->prefix_buf[0]    = '\0';
    g->cur_key[0]       = '\0';
    g->xml_tail[0]      = '\0';
}

static void gram_fmt_param_entry(char *dst, size_t cap,
                                 const char *prefix, const char *key,
                                 q4_spec_turbo_param_type_t ptype) {
    const char *open_val = "";
    if (ptype == Q4_SPEC_TURBO_PTYPE_STRING) open_val = "\"";
    else if (ptype == Q4_SPEC_TURBO_PTYPE_OBJECT) open_val = "{";
    else if (ptype == Q4_SPEC_TURBO_PTYPE_ARRAY) open_val = "[";

    size_t pos = 0u;
    const char *parts[5] = { prefix, "\"", key, "\": ", open_val };
    for (int i = 0; i < 5; i++) {
        size_t plen = strlen(parts[i]);
        if (pos + plen >= cap) plen = (cap > pos + 1u) ? (cap - pos - 1u) : 0u;
        if (plen > 0u) {
            memcpy(dst + pos, parts[i], plen);
            pos += plen;
        }
    }
    dst[pos] = '\0';
}

int q4_spec_turbo_grammar_register_schema(q4_spec_turbo_grammar_t *g,
                                          const q4_spec_turbo_schema_desc_t *desc) {
    if (!g || !desc || !desc->name || !desc->name[0]) return Q4_SPEC_TURBO_ERR_INVALID_ARG;

    size_t nlen = strlen(desc->name);
    if (nlen >= Q4_SPEC_TURBO_MAX_NAME_LEN) nlen = Q4_SPEC_TURBO_MAX_NAME_LEN - 1u;

    /* Overwrite in-place if duplicate name already registered (allowed even at cap 64) */
    uint32_t slot = g->n_schemas;
    for (uint32_t i = 0u; i < g->n_schemas; i++) {
        if (g->schemas[i].name_len == (uint32_t)nlen &&
            memcmp(g->schemas[i].name, desc->name, nlen) == 0) {
            slot = i;
            break;
        }
    }
    if (slot == g->n_schemas && g->n_schemas >= Q4_SPEC_TURBO_MAX_SCHEMAS) {
        return Q4_SPEC_TURBO_ERR_FULL;
    }

    st_gram_schema_t *sc = &g->schemas[slot];
    memset(sc, 0, sizeof(*sc));
    memcpy(sc->name, desc->name, nlen);
    sc->name[nlen] = '\0';
    sc->name_len   = (uint32_t)nlen;

    uint32_t np = desc->n_params;
    if (np > Q4_SPEC_TURBO_MAX_PARAMS) np = Q4_SPEC_TURBO_MAX_PARAMS;
    for (uint32_t p = 0u; p < np; p++) {
        if (!desc->params || !desc->params[p].name || !desc->params[p].name[0]) continue;
        st_gram_param_t *pm = &sc->params[sc->n_params];
        size_t klen = strlen(desc->params[p].name);
        if (klen >= Q4_SPEC_TURBO_MAX_NAME_LEN) klen = Q4_SPEC_TURBO_MAX_NAME_LEN - 1u;
        memcpy(pm->name, desc->params[p].name, klen);
        pm->name[klen] = '\0';
        pm->name_len   = (uint32_t)klen;
        pm->type       = desc->params[p].type;
        pm->required   = desc->params[p].required;

        char tmp[160];
        gram_fmt_param_entry(tmp, sizeof(tmp), "", pm->name, pm->type);
        gram_encode_seq(g, tmp, &pm->json_first_entry);
        gram_fmt_param_entry(tmp, sizeof(tmp), ", ", pm->name, pm->type);
        gram_encode_seq(g, tmp, &pm->json_next_entry);

        /* XML parameter header: "<parameter=KEY>\n" */
        size_t xp = 0u;
        const char *xparts[3] = { "<parameter=", pm->name, ">\n" };
        for (int k = 0; k < 3; k++) {
            size_t xl = strlen(xparts[k]);
            if (xp + xl >= sizeof(tmp)) xl = (sizeof(tmp) > xp + 1u) ? (sizeof(tmp) - xp - 1u) : 0u;
            if (xl > 0u) { memcpy(tmp + xp, xparts[k], xl); xp += xl; }
        }
        tmp[xp] = '\0';
        gram_encode_seq(g, tmp, &pm->xml_entry);
        sc->n_params++;
    }

    if (slot == g->n_schemas) g->n_schemas++;
    return Q4_SPEC_TURBO_OK;
}

int q4_spec_turbo_grammar_register_harmony_34(q4_spec_turbo_grammar_t *g) {
    if (!g) return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    for (uint32_t i = 0u; i < Q4_SPEC_TURBO_HARMONY_NUM_SCHEMAS; i++) {
        q4_spec_turbo_schema_desc_t d;
        d.name     = k_harmony_34_schemas[i].name;
        d.params   = k_harmony_34_schemas[i].params;
        d.n_params = k_harmony_34_schemas[i].n_params;
        int rc = q4_spec_turbo_grammar_register_schema(g, &d);
        if (rc != Q4_SPEC_TURBO_OK) return rc;
    }
    return Q4_SPEC_TURBO_OK;
}

uint32_t q4_spec_turbo_grammar_schema_count(const q4_spec_turbo_grammar_t *g) {
    return g ? g->n_schemas : 0u;
}

const char *q4_spec_turbo_grammar_harmony_name(uint32_t idx) {
    if (idx >= Q4_SPEC_TURBO_HARMONY_NUM_SCHEMAS) return NULL;
    return k_harmony_34_schemas[idx].name;
}

static int gram_find_exact_schema(const q4_spec_turbo_grammar_t *g, const char *name, uint32_t len) {
    for (uint32_t i = 0u; i < g->n_schemas; i++) {
        if (g->schemas[i].name_len == len && memcmp(g->schemas[i].name, name, len) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static int gram_find_param_idx(const st_gram_schema_t *sc, const char *key, uint32_t len) {
    for (uint32_t i = 0u; i < sc->n_params; i++) {
        if (sc->params[i].name_len == len && memcmp(sc->params[i].name, key, len) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static int gram_next_unseen_param(const q4_spec_turbo_grammar_t *g) {
    if (g->active_schema < 0 || (uint32_t)g->active_schema >= g->n_schemas) return -1;
    const st_gram_schema_t *sc = &g->schemas[g->active_schema];
    /* Required parameters first, then optional in schema declaration order */
    for (uint32_t i = 0u; i < sc->n_params; i++) {
        if (sc->params[i].required && (g->seen_params_mask & (1u << i)) == 0u) {
            return (int)i;
        }
    }
    for (uint32_t i = 0u; i < sc->n_params; i++) {
        if ((g->seen_params_mask & (1u << i)) == 0u) {
            return (int)i;
        }
    }
    return -1;
}

static void gram_push_prefix_char(q4_spec_turbo_grammar_t *g, char c) {
    if (g->prefix_len + 1u < Q4_SPEC_TURBO_MAX_NAME_LEN) {
        g->prefix_buf[g->prefix_len++] = c;
        g->prefix_buf[g->prefix_len]   = '\0';
    }
}

static void gram_feed_byte_json_tool(q4_spec_turbo_grammar_t *g, char c) {
    if (!g->in_tool_call) return;

    switch (g->phase) {
        case GTOOL_OPEN: {
            static const char k_open_hdr[] = "{\"name\": \"";
            const uint32_t k_open_len = 10u;
            /* Ignore leading whitespace before '{' */
            if (g->prefix_len == 0u && (c == ' ' || c == '\n' || c == '\r' || c == '\t')) return;
            gram_push_prefix_char(g, c);
            if (g->prefix_len == k_open_len && memcmp(g->prefix_buf, k_open_hdr, k_open_len) == 0) {
                g->phase      = GTOOL_NAME;
                g->prefix_len = 0u;
                g->prefix_buf[0] = '\0';
            } else if (g->prefix_len >= k_open_len) {
                /* Flexible fallback: match ending `"` after `"name"` with any whitespace */
                if (c == '"' && strstr(g->prefix_buf, "name") != NULL) {
                    g->phase = GTOOL_NAME;
                    g->prefix_len = 0u;
                    g->prefix_buf[0] = '\0';
                }
            }
            break;
        }
        case GTOOL_NAME: {
            if (c == '"') {
                g->active_schema = gram_find_exact_schema(g, g->prefix_buf, g->prefix_len);
                g->phase         = GTOOL_AFTER_NAME;
                g->prefix_len    = 0u;
                g->prefix_buf[0] = '\0';
            } else {
                gram_push_prefix_char(g, c);
            }
            break;
        }
        case GTOOL_AFTER_NAME: {
            gram_push_prefix_char(g, c);
            if (c == '{') {
                g->phase               = GTOOL_ARGS_KEY;
                g->json_depth          = 1u;
                g->json_overflow_depth = 0u;
                g->json_stack[0]       = '{';
                g->prefix_len          = 0u;
                g->prefix_buf[0]       = '\0';
            }
            break;
        }
        case GTOOL_ARGS_KEY: {
            if (!g->in_str) {
                if (c == '"') {
                    g->in_str       = true;
                    g->str_escape   = false;
                    g->cur_key_len  = 0u;
                    g->cur_key[0]   = '\0';
                } else if (c == '}') {
                    if (g->json_depth > 0u) g->json_depth--;
                    if (g->json_depth == 0u) g->phase = GTOOL_CLOSING;
                }
            } else {
                if (g->str_escape) {
                    g->str_escape = false;
                } else if (c == '\\') {
                    g->str_escape = true;
                } else if (c == '"') {
                    g->in_str = false;
                    if (g->active_schema >= 0 && (uint32_t)g->active_schema < g->n_schemas) {
                        int pi = gram_find_param_idx(&g->schemas[g->active_schema],
                                                     g->cur_key, g->cur_key_len);
                        if (pi >= 0 && pi < 32) g->seen_params_mask |= (1u << (uint32_t)pi);
                    }
                    g->phase = GTOOL_ARGS_COLON;
                } else if (g->cur_key_len + 1u < Q4_SPEC_TURBO_MAX_NAME_LEN) {
                    g->cur_key[g->cur_key_len++] = c;
                    g->cur_key[g->cur_key_len]   = '\0';
                }
            }
            break;
        }
        case GTOOL_ARGS_COLON: {
            if (c == ':') {
                g->phase = GTOOL_ARGS_VAL;
                g->in_str = false;
                g->str_escape = false;
            }
            break;
        }
        case GTOOL_ARGS_VAL: {
            if (g->in_str) {
                if (g->str_escape) {
                    g->str_escape = false;
                } else if (c == '\\') {
                    g->str_escape = true;
                } else if (c == '"') {
                    g->in_str = false;
                    if (g->json_depth == 1u) g->phase = GTOOL_ARGS_AFTER;
                }
                break;
            }
            if (c == '"') {
                g->in_str = true;
                g->str_escape = false;
            } else if (c == '{' || c == '[') {
                if (g->json_depth < Q4_SPEC_TURBO_MAX_JSON_DEPTH) {
                    g->json_stack[g->json_depth++] = (uint8_t)c;
                } else {
                    g->json_overflow_depth++;
                }
            } else if (c == '}' || c == ']') {
                if (g->json_overflow_depth > 0u) {
                    g->json_overflow_depth--;
                } else if (g->json_depth > 1u) {
                    g->json_depth--;
                    if (g->json_depth == 1u) g->phase = GTOOL_ARGS_AFTER;
                } else if (g->json_depth == 1u && c == '}') {
                    g->json_depth = 0u;
                    g->phase = GTOOL_CLOSING;
                }
            } else if (c == ',' && g->json_depth == 1u && g->json_overflow_depth == 0u) {
                g->phase = GTOOL_ARGS_KEY;
            }
            break;
        }
        case GTOOL_ARGS_AFTER: {
            if (c == ',') {
                g->phase = GTOOL_ARGS_KEY;
            } else if (c == '}') {
                if (g->json_depth > 0u) g->json_depth--;
                if (g->json_depth == 0u) g->phase = GTOOL_CLOSING;
            }
            break;
        }
        case GTOOL_CLOSING: {
            if (c == '}') g->close_braces_seen++;
            break;
        }
        default:
            break;
    }
}

static void gram_feed_byte_xml(q4_spec_turbo_grammar_t *g, char c) {
    if (!g->in_tool_call) return;

    /* Track trailing 24 bytes for tag detection */
    if (g->xml_tail_len >= 24u) {
        memmove(g->xml_tail, g->xml_tail + 1u, 23u);
        g->xml_tail[23] = c;
        g->xml_tail[24] = '\0';
    } else {
        g->xml_tail[g->xml_tail_len++] = c;
        g->xml_tail[g->xml_tail_len]   = '\0';
    }

    if (g->phase == GTOOL_OPEN) {
        gram_push_prefix_char(g, c);
        if (g->xml_tail_len >= 10u &&
            memcmp(g->xml_tail + g->xml_tail_len - 10u, "<function=", 10u) == 0) {
            g->phase = GTOOL_NAME;
            g->prefix_len = 0u;
            g->prefix_buf[0] = '\0';
        }
    } else if (g->phase == GTOOL_NAME) {
        if (c == '>') {
            g->active_schema = gram_find_exact_schema(g, g->prefix_buf, g->prefix_len);
            g->phase         = GTOOL_XML_BODY;
            g->prefix_len    = 0u;
            g->prefix_buf[0] = '\0';
        } else {
            gram_push_prefix_char(g, c);
        }
    } else if (g->phase == GTOOL_XML_BODY || g->phase == GTOOL_XML_AFTER_P) {
        if (g->xml_tail_len >= 11u &&
            memcmp(g->xml_tail + g->xml_tail_len - 11u, "<parameter=", 11u) == 0) {
            g->cur_key_len = 0u;
            g->cur_key[0]  = '\0';
            g->phase       = GTOOL_ARGS_KEY;
        } else if (g->xml_tail_len >= 12u &&
                   memcmp(g->xml_tail + g->xml_tail_len - 12u, "</parameter>", 12u) == 0) {
            g->phase = GTOOL_XML_AFTER_P;
        } else if (g->xml_tail_len >= 11u &&
                   memcmp(g->xml_tail + g->xml_tail_len - 11u, "</function>", 11u) == 0) {
            g->phase = GTOOL_CLOSING;
        }
    } else if (g->phase == GTOOL_ARGS_KEY) {
        if (c == '>') {
            if (g->active_schema >= 0 && (uint32_t)g->active_schema < g->n_schemas) {
                int pi = gram_find_param_idx(&g->schemas[g->active_schema],
                                             g->cur_key, g->cur_key_len);
                if (pi >= 0 && pi < 32) g->seen_params_mask |= (1u << (uint32_t)pi);
            }
            g->phase = GTOOL_XML_BODY;
        } else if (g->cur_key_len + 1u < Q4_SPEC_TURBO_MAX_NAME_LEN) {
            g->cur_key[g->cur_key_len++] = c;
            g->cur_key[g->cur_key_len]   = '\0';
        }
    }
}

static void gram_feed_byte_json_obj(q4_spec_turbo_grammar_t *g, char c) {
    if (g->phase == GTOOL_OUTSIDE) {
        if (c == '{') {
            g->phase               = GTOOL_ARGS_KEY;
            g->json_depth          = 1u;
            g->json_overflow_depth = 0u;
            g->json_stack[0]       = '{';
            g->in_str              = false;
            g->str_escape          = false;
        }
        return;
    }
    if (g->phase == GTOOL_ARGS_KEY) {
        if (!g->in_str) {
            if (c == '"') {
                g->in_str      = true;
                g->str_escape  = false;
                g->cur_key_len = 0u;
                g->cur_key[0]  = '\0';
            } else if (c == '}') {
                if (g->json_overflow_depth > 0u) {
                    g->json_overflow_depth--;
                } else {
                    if (g->json_depth > 0u) g->json_depth--;
                    g->phase = (g->json_depth == 0u) ? GTOOL_OUTSIDE : GTOOL_ARGS_AFTER;
                }
            }
        } else {
            if (g->str_escape) g->str_escape = false;
            else if (c == '\\') g->str_escape = true;
            else if (c == '"') {
                g->in_str = false;
                g->phase  = GTOOL_ARGS_COLON;
            } else if (g->cur_key_len + 1u < Q4_SPEC_TURBO_MAX_NAME_LEN) {
                g->cur_key[g->cur_key_len++] = c;
                g->cur_key[g->cur_key_len]   = '\0';
            }
        }
    } else if (g->phase == GTOOL_ARGS_COLON) {
        if (c == ':') {
            g->phase  = GTOOL_ARGS_VAL;
            g->in_str = false;
        }
    } else if (g->phase == GTOOL_ARGS_VAL) {
        if (g->in_str) {
            if (g->str_escape) g->str_escape = false;
            else if (c == '\\') g->str_escape = true;
            else if (c == '"') {
                g->in_str = false;
                if (g->json_overflow_depth == 0u) g->phase = GTOOL_ARGS_AFTER;
            }
        } else if (c == '"') {
            g->in_str = true;
        } else if (c == '{') {
            if (g->json_depth < Q4_SPEC_TURBO_MAX_JSON_DEPTH && g->json_overflow_depth == 0u) {
                g->json_stack[g->json_depth++] = '{';
                g->phase = GTOOL_ARGS_KEY;
            } else {
                g->json_overflow_depth++;
            }
        } else if (c == '[') {
            if (g->json_depth < Q4_SPEC_TURBO_MAX_JSON_DEPTH && g->json_overflow_depth == 0u) {
                g->json_stack[g->json_depth++] = '[';
            } else {
                g->json_overflow_depth++;
            }
        } else if (c == '}' || c == ']') {
            if (g->json_overflow_depth > 0u) {
                g->json_overflow_depth--;
            } else {
                if (g->json_depth > 0u) g->json_depth--;
                g->phase = (g->json_depth == 0u) ? GTOOL_OUTSIDE : GTOOL_ARGS_AFTER;
            }
        } else if (c == ',') {
            if (g->json_overflow_depth == 0u &&
                g->json_depth > 0u && g->json_stack[g->json_depth - 1u] == '{') {
                g->phase = GTOOL_ARGS_KEY;
            }
        }
    } else if (g->phase == GTOOL_ARGS_AFTER) {
        if (c == ',') {
            if (g->json_overflow_depth == 0u &&
                g->json_depth > 0u && g->json_stack[g->json_depth - 1u] == '{') {
                g->phase = GTOOL_ARGS_KEY;
            } else {
                g->phase = GTOOL_ARGS_VAL;
            }
        } else if (c == '}' || c == ']') {
            if (g->json_overflow_depth > 0u) {
                g->json_overflow_depth--;
            } else {
                if (g->json_depth > 0u) g->json_depth--;
                if (g->json_depth == 0u) g->phase = GTOOL_OUTSIDE;
            }
        }
    }
}

void q4_spec_turbo_grammar_feed_bytes(q4_spec_turbo_grammar_t *g,
                                      const char *utf8,
                                      size_t len) {
    if (!g || !utf8 || len == 0u || g->cfg.mode == Q4_SPEC_TURBO_GRAM_OFF) return;

    /* Handle literal <tool_call> / </tool_call> strings if passed directly as bytes */
    if (len == 11u && memcmp(utf8, "<tool_call>", 11u) == 0) {
        q4_spec_turbo_grammar_reset(g);
        g->in_tool_call = true;
        g->phase        = GTOOL_OPEN;
        return;
    }
    if (len == 12u && memcmp(utf8, "</tool_call>", 12u) == 0) {
        q4_spec_turbo_grammar_reset(g);
        return;
    }

    for (size_t i = 0u; i < len; i++) {
        if (g->cfg.mode == Q4_SPEC_TURBO_GRAM_JSON_TOOL) {
            gram_feed_byte_json_tool(g, utf8[i]);
        } else if (g->cfg.mode == Q4_SPEC_TURBO_GRAM_QWEN4_XML) {
            gram_feed_byte_xml(g, utf8[i]);
        } else if (g->cfg.mode == Q4_SPEC_TURBO_GRAM_JSON_OBJ) {
            gram_feed_byte_json_obj(g, utf8[i]);
        }
    }
}

void q4_spec_turbo_grammar_feed_token(q4_spec_turbo_grammar_t *g, int32_t token_id) {
    if (!g || g->cfg.mode == Q4_SPEC_TURBO_GRAM_OFF) return;
    if (token_id == g->cfg.tok_tool_open) {
        q4_spec_turbo_grammar_reset(g);
        g->in_tool_call = true;
        g->phase        = GTOOL_OPEN;
        return;
    }
    if (token_id == g->cfg.tok_tool_close) {
        q4_spec_turbo_grammar_reset(g);
        return;
    }
    if (!g->cfg.decode_fn) return;

    char piece[128];
    size_t plen = g->cfg.decode_fn(g->cfg.tok_user, token_id, piece, sizeof(piece));
    if (plen > 0u) {
        if (plen > sizeof(piece)) plen = sizeof(piece);
        q4_spec_turbo_grammar_feed_bytes(g, piece, plen);
    }
}

bool q4_spec_turbo_grammar_in_tool_call(const q4_spec_turbo_grammar_t *g) {
    return g ? g->in_tool_call : false;
}

int q4_spec_turbo_grammar_active_schema(const q4_spec_turbo_grammar_t *g) {
    return g ? g->active_schema : -1;
}

/* Helper: compose exact UTF-8 tail string for a schema name completion and encode it */
static uint32_t gram_encode_name_completion(const q4_spec_turbo_grammar_t *g,
                                            const st_gram_schema_t *sc,
                                            uint32_t already_len,
                                            bool xml_mode,
                                            int32_t *out_toks,
                                            uint32_t max_toks) {
    char buf[256];
    size_t pos = 0u;
    if (already_len < sc->name_len) {
        size_t rem = (size_t)(sc->name_len - already_len);
        if (pos + rem < sizeof(buf)) {
            memcpy(buf + pos, sc->name + already_len, rem);
            pos += rem;
        }
    }
    if (!xml_mode) {
        const char *mid = "\", \"arguments\": {";
        size_t mlen = strlen(mid);
        if (pos + mlen < sizeof(buf)) { memcpy(buf + pos, mid, mlen); pos += mlen; }
        if (sc->n_params > 0u) {
            char pbuf[128];
            gram_fmt_param_entry(pbuf, sizeof(pbuf), "", sc->params[0].name, sc->params[0].type);
            size_t plen = strlen(pbuf);
            if (pos + plen < sizeof(buf)) { memcpy(buf + pos, pbuf, plen); pos += plen; }
        } else {
            if (pos + 2u < sizeof(buf)) { buf[pos++] = '}'; buf[pos++] = '}'; }
        }
        buf[pos] = '\0';
        uint32_t n = gram_encode_str(g, buf, pos, out_toks, max_toks);
        if (sc->n_params == 0u && n < max_toks && g->cfg.tok_tool_close > 0) {
            out_toks[n++] = g->cfg.tok_tool_close;
        }
        return n;
    } else {
        const char *mid = ">\n";
        size_t mlen = 2u;
        if (pos + mlen < sizeof(buf)) { memcpy(buf + pos, mid, mlen); pos += mlen; }
        if (sc->n_params > 0u) {
            const char *p1 = "<parameter=";
            size_t l1 = strlen(p1);
            size_t l2 = (size_t)sc->params[0].name_len;
            if (pos + l1 + l2 + 2u < sizeof(buf)) {
                memcpy(buf + pos, p1, l1); pos += l1;
                memcpy(buf + pos, sc->params[0].name, l2); pos += l2;
                buf[pos++] = '>';
                buf[pos++] = '\n';
            }
        } else {
            const char *cl = "</function>\n";
            size_t lcl = strlen(cl);
            if (pos + lcl < sizeof(buf)) { memcpy(buf + pos, cl, lcl); pos += lcl; }
        }
        buf[pos] = '\0';
        uint32_t n = gram_encode_str(g, buf, pos, out_toks, max_toks);
        if (sc->n_params == 0u && n < max_toks && g->cfg.tok_tool_close > 0) {
            out_toks[n++] = g->cfg.tok_tool_close;
        }
        return n;
    }
}

uint32_t q4_spec_turbo_grammar_draft(const q4_spec_turbo_grammar_t *g,
                                     uint32_t max_k,
                                     int32_t *out_tokens,
                                     int8_t *out_parent,
                                     uint8_t *out_depth,
                                     uint32_t *out_n_branches) {
    if (out_n_branches) *out_n_branches = 0u;
    if (!g || !out_tokens || !out_parent || !out_depth || max_k == 0u) return 0u;
    if (g->cfg.mode == Q4_SPEC_TURBO_GRAM_OFF || !g->cfg.encode_fn) return 0u;
    if (max_k > Q4_SPEC_TURBO_MAX_DRAFT) max_k = Q4_SPEC_TURBO_MAX_DRAFT;

    uint32_t n_nodes = 0u;
    int32_t  seq[Q4_SPEC_TURBO_MAX_DRAFT];
    uint32_t seq_len = 0u;

    if (g->cfg.mode == Q4_SPEC_TURBO_GRAM_JSON_TOOL) {
        if (!g->in_tool_call) return 0u;

        if (g->phase == GTOOL_OPEN) {
            static const char k_open_hdr[] = "{\"name\": \"";
            const uint32_t k_open_len = 10u;
            if (g->prefix_len < k_open_len &&
                (g->prefix_len == 0u || memcmp(g->prefix_buf, k_open_hdr, g->prefix_len) == 0)) {
                seq_len = gram_encode_str(g, k_open_hdr + g->prefix_len,
                                          (size_t)(k_open_len - g->prefix_len), seq, max_k);
            }
        } else if (g->phase == GTOOL_NAME) {
            /* Match partial prefix against registered tool schemas (1 -> exact chain, 2..4 -> tree) */
            uint32_t matches[4];
            uint32_t n_match = 0u;
            for (uint32_t i = 0u; i < g->n_schemas; i++) {
                if (g->schemas[i].name_len >= g->prefix_len &&
                    (g->prefix_len == 0u ||
                     memcmp(g->schemas[i].name, g->prefix_buf, g->prefix_len) == 0)) {
                    if (n_match < 4u) matches[n_match++] = i;
                    else { n_match = 5u; break; }
                }
            }
            if (n_match >= 1u && n_match <= 4u && (g->prefix_len > 0u || n_match == 1u)) {
                uint32_t branch_cap = (n_match > 1u) ? (max_k / n_match) : max_k;
                if (branch_cap < 4u) branch_cap = 4u;
                for (uint32_t m = 0u; m < n_match && n_nodes < max_k; m++) {
                    int32_t btoks[Q4_SPEC_TURBO_MAX_DRAFT];
                    uint32_t blen = gram_encode_name_completion(
                        g, &g->schemas[matches[m]], g->prefix_len, false, btoks, branch_cap);
                    if (blen > 0u) {
                        (void)st_tree_merge_branch(out_tokens, out_parent, out_depth, NULL,
                                                   &n_nodes, max_k, btoks, NULL, blen);
                    }
                }
                if (out_n_branches) *out_n_branches = st_tree_count_leaves(out_parent, n_nodes);
                return n_nodes;
            }
            return 0u;
        } else if (g->phase == GTOOL_AFTER_NAME) {
            static const char k_after[] = ", \"arguments\": {";
            const uint32_t k_alen = 16u;
            if (g->prefix_len < k_alen &&
                (g->prefix_len == 0u || memcmp(g->prefix_buf, k_after, g->prefix_len) == 0)) {
                char buf[160];
                size_t pos = (size_t)(k_alen - g->prefix_len);
                memcpy(buf, k_after + g->prefix_len, pos);
                int next_p = gram_next_unseen_param(g);
                if (next_p >= 0) {
                    const st_gram_param_t *pm = &g->schemas[g->active_schema].params[next_p];
                    char pbuf[128];
                    gram_fmt_param_entry(pbuf, sizeof(pbuf), "", pm->name, pm->type);
                    size_t pl = strlen(pbuf);
                    if (pos + pl < sizeof(buf)) { memcpy(buf + pos, pbuf, pl); pos += pl; }
                }
                buf[pos] = '\0';
                seq_len = gram_encode_str(g, buf, pos, seq, max_k);
            }
        } else if (g->phase == GTOOL_ARGS_KEY && !g->in_str) {
            int next_p = gram_next_unseen_param(g);
            if (next_p >= 0) {
                const st_gram_param_t *pm = &g->schemas[g->active_schema].params[next_p];
                seq_len = (pm->json_first_entry.len <= max_k) ? pm->json_first_entry.len : max_k;
                if (seq_len > 0u) memcpy(seq, pm->json_first_entry.toks, (size_t)seq_len * sizeof(int32_t));
            } else if (g->active_schema >= 0) {
                seq_len = (g->seq_json_close_tool.len <= max_k) ? g->seq_json_close_tool.len : max_k;
                if (seq_len > 0u) memcpy(seq, g->seq_json_close_tool.toks, (size_t)seq_len * sizeof(int32_t));
            }
        } else if (g->phase == GTOOL_ARGS_COLON) {
            bool expect_str = false;
            if (g->active_schema >= 0 && (uint32_t)g->active_schema < g->n_schemas) {
                int pi = gram_find_param_idx(&g->schemas[g->active_schema],
                                             g->cur_key, g->cur_key_len);
                if (pi >= 0 && g->schemas[g->active_schema].params[pi].type == Q4_SPEC_TURBO_PTYPE_STRING) {
                    expect_str = true;
                }
            }
            const st_tok_seq_t *src = expect_str ? &g->seq_json_colon_str : &g->seq_json_colon_val;
            seq_len = (src->len <= max_k) ? src->len : max_k;
            if (seq_len > 0u) memcpy(seq, src->toks, (size_t)seq_len * sizeof(int32_t));
        } else if (g->phase == GTOOL_ARGS_AFTER) {
            int next_p = gram_next_unseen_param(g);
            if (next_p >= 0) {
                const st_gram_param_t *pm = &g->schemas[g->active_schema].params[next_p];
                seq_len = (pm->json_next_entry.len <= max_k) ? pm->json_next_entry.len : max_k;
                if (seq_len > 0u) memcpy(seq, pm->json_next_entry.toks, (size_t)seq_len * sizeof(int32_t));
            } else if (g->active_schema >= 0) {
                seq_len = (g->seq_json_close_tool.len <= max_k) ? g->seq_json_close_tool.len : max_k;
                if (seq_len > 0u) memcpy(seq, g->seq_json_close_tool.toks, (size_t)seq_len * sizeof(int32_t));
            }
        } else if (g->phase == GTOOL_CLOSING) {
            if (g->cfg.tok_tool_close > 0) {
                if (g->close_braces_seen == 0u) {
                    seq_len = gram_encode_str(g, "}", 1u, seq, max_k);
                }
                if (seq_len < max_k) seq[seq_len++] = g->cfg.tok_tool_close;
            }
        }
    } else if (g->cfg.mode == Q4_SPEC_TURBO_GRAM_QWEN4_XML) {
        if (!g->in_tool_call) return 0u;

        if (g->phase == GTOOL_OPEN) {
            static const char k_xopen[] = "\n<function=";
            const uint32_t k_xlen = 11u;
            if (g->prefix_len < k_xlen &&
                (g->prefix_len == 0u || memcmp(g->prefix_buf, k_xopen, g->prefix_len) == 0)) {
                seq_len = gram_encode_str(g, k_xopen + g->prefix_len,
                                          (size_t)(k_xlen - g->prefix_len), seq, max_k);
            }
        } else if (g->phase == GTOOL_NAME) {
            uint32_t matches[4];
            uint32_t n_match = 0u;
            for (uint32_t i = 0u; i < g->n_schemas; i++) {
                if (g->schemas[i].name_len >= g->prefix_len &&
                    (g->prefix_len == 0u ||
                     memcmp(g->schemas[i].name, g->prefix_buf, g->prefix_len) == 0)) {
                    if (n_match < 4u) matches[n_match++] = i;
                    else { n_match = 5u; break; }
                }
            }
            if (n_match >= 1u && n_match <= 4u && (g->prefix_len > 0u || n_match == 1u)) {
                uint32_t branch_cap = (n_match > 1u) ? (max_k / n_match) : max_k;
                if (branch_cap < 4u) branch_cap = 4u;
                for (uint32_t m = 0u; m < n_match && n_nodes < max_k; m++) {
                    int32_t btoks[Q4_SPEC_TURBO_MAX_DRAFT];
                    uint32_t blen = gram_encode_name_completion(
                        g, &g->schemas[matches[m]], g->prefix_len, true, btoks, branch_cap);
                    if (blen > 0u) {
                        (void)st_tree_merge_branch(out_tokens, out_parent, out_depth, NULL,
                                                   &n_nodes, max_k, btoks, NULL, blen);
                    }
                }
                if (out_n_branches) *out_n_branches = st_tree_count_leaves(out_parent, n_nodes);
                return n_nodes;
            }
            return 0u;
        } else if (g->phase == GTOOL_XML_AFTER_P) {
            int next_p = gram_next_unseen_param(g);
            if (next_p >= 0) {
                char buf[128];
                const st_gram_param_t *pm = &g->schemas[g->active_schema].params[next_p];
                size_t pos = 0u;
                const char *parts[3] = { "\n<parameter=", pm->name, ">\n" };
                for (int k = 0; k < 3; k++) {
                    size_t l = strlen(parts[k]);
                    if (pos + l < sizeof(buf)) { memcpy(buf + pos, parts[k], l); pos += l; }
                }
                buf[pos] = '\0';
                seq_len = gram_encode_str(g, buf, pos, seq, max_k);
            } else if (g->active_schema >= 0) {
                seq_len = (g->seq_xml_close_tool.len <= max_k) ? g->seq_xml_close_tool.len : max_k;
                if (seq_len > 0u) memcpy(seq, g->seq_xml_close_tool.toks, (size_t)seq_len * sizeof(int32_t));
            }
        } else if (g->phase == GTOOL_CLOSING && g->cfg.tok_tool_close > 0) {
            seq[0]  = g->cfg.tok_tool_close;
            seq_len = 1u;
        }
    } else if (g->cfg.mode == Q4_SPEC_TURBO_GRAM_JSON_OBJ) {
        if (g->phase == GTOOL_ARGS_COLON) {
            seq_len = (g->seq_json_colon_val.len <= max_k) ? g->seq_json_colon_val.len : max_k;
            if (seq_len > 0u) memcpy(seq, g->seq_json_colon_val.toks, (size_t)seq_len * sizeof(int32_t));
        }
    }

    if (seq_len == 0u) return 0u;
    (void)st_tree_merge_branch(out_tokens, out_parent, out_depth, NULL,
                               &n_nodes, max_k, seq, NULL, seq_len);
    if (out_n_branches) *out_n_branches = st_tree_count_leaves(out_parent, n_nodes);
    return n_nodes;
}

/* =========================================================================
 * 3. Subsystem 3: Dynamic K_dyn, Astra-Tree Builder & Exact Verification
 * ========================================================================= */

static void st_adapt_cfg_default(q4_spec_turbo_adapt_cfg_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->k_min               = Q4_SPEC_TURBO_K_DYN_MIN;
    cfg->k_max               = Q4_SPEC_TURBO_K_DYN_MAX;
    cfg->k_init              = 8u;
    cfg->ewma_alpha          = 0.25f;
    cfg->low_entropy_nats    = 0.35f;
    cfg->high_entropy_nats   = 1.50f;
    cfg->zero_accept_backoff = 2u;
}

uint32_t q4_spec_turbo_compute_k_dyn(const q4_spec_turbo_adapt_cfg_t *cfg_in,
                                     float accept_ewma,
                                     float draft_entropy_nats,
                                     float ufs_spill_pressure,
                                     uint32_t consec_zero_accept) {
    q4_spec_turbo_adapt_cfg_t cfg;
    if (cfg_in) cfg = *cfg_in;
    else st_adapt_cfg_default(&cfg);

    if (cfg.k_min < Q4_SPEC_TURBO_K_DYN_MIN) cfg.k_min = Q4_SPEC_TURBO_K_DYN_MIN;
    if (cfg.k_max > Q4_SPEC_TURBO_K_DYN_MAX) cfg.k_max = Q4_SPEC_TURBO_K_DYN_MAX;
    if (cfg.k_max < cfg.k_min) cfg.k_max = cfg.k_min;

    if (!isfinite(accept_ewma) || accept_ewma < 0.0f) accept_ewma = 0.0f;
    if (accept_ewma > 1.0f) accept_ewma = 1.0f;
    if (!isfinite(ufs_spill_pressure) || ufs_spill_pressure < 0.0f) ufs_spill_pressure = 0.0f;
    if (ufs_spill_pressure > 1.0f) ufs_spill_pressure = 1.0f;

    /* 1. Base depth mapped from live acceptance EWMA in [k_min .. k_max] */
    float k_f = (float)cfg.k_min + (float)(cfg.k_max - cfg.k_min) * accept_ewma;

    /* 2. Draft-entropy modulation (low entropy -> expand, high entropy -> contract) */
    if (isfinite(draft_entropy_nats) && draft_entropy_nats >= 0.0f) {
        if (draft_entropy_nats < cfg.low_entropy_nats) {
            float boost = (cfg.low_entropy_nats - draft_entropy_nats) /
                          (cfg.low_entropy_nats > 1e-4f ? cfg.low_entropy_nats : 1.0f);
            k_f += 3.0f * boost;
        } else if (draft_entropy_nats > cfg.high_entropy_nats) {
            float excess = draft_entropy_nats - cfg.high_entropy_nats;
            float shrink = 1.0f / (1.0f + 0.75f * excess);
            k_f *= shrink;
        }
    }

    /* 3. Fast hysteresis backoff on consecutive zero-acceptance steps */
    if (cfg.zero_accept_backoff > 0u && consec_zero_accept >= cfg.zero_accept_backoff) {
        uint32_t extra = consec_zero_accept - cfg.zero_accept_backoff + 1u;
        float div = (float)(1u << (extra > 3u ? 3u : extra));
        k_f /= div;
    }

    /* 4. 8 GB UFS expert spill pressure ceiling (bounds MoE cold-expert fanout U(K)) */
    uint32_t ufs_cap = cfg.k_max;
    if (ufs_spill_pressure >= 0.85f) {
        ufs_cap = (accept_ewma >= 0.80f) ? 2u : 1u;
    } else if (ufs_spill_pressure >= 0.60f) {
        ufs_cap = (accept_ewma >= 0.85f) ? 4u : 2u;
    } else if (ufs_spill_pressure >= 0.35f) {
        ufs_cap = (accept_ewma >= 0.85f) ? 6u : 4u;
    } else if (ufs_spill_pressure >= 0.15f) {
        ufs_cap = 8u;
    }

    uint32_t k_out = (uint32_t)lroundf(k_f);
    if (k_out > ufs_cap) k_out = ufs_cap;
    if (k_out < cfg.k_min) k_out = cfg.k_min;
    if (k_out > cfg.k_max) k_out = cfg.k_max;
    return k_out;
}

bool q4_spec_turbo_validate_draft(const q4_spec_turbo_draft_t *draft) {
    if (!draft) return false;
    if (draft->n_draft > Q4_SPEC_TURBO_MAX_DRAFT) return false;
    for (uint32_t i = 0u; i < draft->n_draft; i++) {
        int8_t p = draft->parent[i];
        if (p < -1 || p >= (int8_t)i) return false;
        uint8_t exp_depth = (p < 0) ? 1u : (uint8_t)(draft->depth[p] + 1u);
        if (draft->depth[i] != exp_depth) return false;
        /* Check no duplicate sibling token IDs under the same parent */
        for (uint32_t j = 0u; j < i; j++) {
            if (draft->parent[j] == p && draft->tokens[j] == draft->tokens[i]) {
                return false;
            }
        }
    }
    return true;
}

int q4_spec_turbo_build_astra_tree(const int32_t *cand_ids,
                                   const float *cand_probs,
                                   uint32_t n_slots,
                                   uint32_t top_c,
                                   uint32_t max_nodes,
                                   uint32_t max_branch,
                                   q4_spec_turbo_draft_t *out) {
    if (!cand_ids || !cand_probs || !out || n_slots == 0u || top_c == 0u || max_nodes == 0u) {
        return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    if (max_nodes > Q4_SPEC_TURBO_K_DYN_MAX) max_nodes = Q4_SPEC_TURBO_K_DYN_MAX;
    if (max_branch == 0u) max_branch = 2u;
    if (max_branch > top_c) max_branch = top_c;
    if (n_slots > max_nodes) n_slots = max_nodes;

    /* 1. Lay down primary spine along top-1 candidates up to spine_len */
    uint32_t spine_len = n_slots;
    if (spine_len > max_nodes) spine_len = max_nodes;
    /* Reserve up to 2..4 fork slots when slots have strong runner-up probabilities */
    uint32_t wanted_forks = 0u;
    for (uint32_t s = 0u; s < n_slots && s < 6u; s++) {
        const size_t row_off = (size_t)s * (size_t)top_c;
        float p1 = cand_probs[row_off + 0u];
        if (top_c >= 2u && isfinite(p1) && p1 < 0.72f) {
            float p2 = cand_probs[row_off + 1u];
            if (isfinite(p2) && p2 >= 0.18f) wanted_forks++;
        }
    }
    if (wanted_forks > max_nodes / 3u) wanted_forks = max_nodes / 3u;
    if (spine_len + wanted_forks > max_nodes && spine_len > 1u) {
        spine_len = max_nodes - wanted_forks;
    }

    uint32_t n_nodes = 0u;
    int8_t spine_idx[Q4_SPEC_TURBO_K_DYN_MAX];
    for (uint32_t s = 0u; s < spine_len && n_nodes < max_nodes; s++) {
        const size_t row_off = (size_t)s * (size_t)top_c;
        int32_t tok = cand_ids[row_off + 0u];
        float   pr  = cand_probs[row_off + 0u];
        if (!isfinite(pr) || pr <= 0.0f) pr = 1e-4f;
        if (pr > 1.0f) pr = 1.0f;

        out->tokens[n_nodes]      = tok;
        out->parent[n_nodes]      = (s == 0u) ? (int8_t)-1 : spine_idx[s - 1u];
        out->depth[n_nodes]       = (uint8_t)(s + 1u);
        out->draft_probs[n_nodes] = pr;
        spine_idx[s]              = (int8_t)n_nodes;
        n_nodes++;
    }

    /* 2. Greedily attach highest-reach runner-up branches (ancestor-closed BFS/DFS valid) */
    double cum_reach = 1.0;
    for (uint32_t s = 0u; s < spine_len && n_nodes < max_nodes; s++) {
        const size_t row_off = (size_t)s * (size_t)top_c;
        int8_t par = (s == 0u) ? (int8_t)-1 : spine_idx[s - 1u];
        for (uint32_t c = 1u; c < max_branch && n_nodes < max_nodes; c++) {
            float pr = cand_probs[row_off + (size_t)c];
            if (!isfinite(pr) || pr < 0.15f) continue;
            if (cum_reach * (double)pr < 0.08) continue;
            int32_t tok = cand_ids[row_off + (size_t)c];
            /* Avoid duplicate sibling tokens under same parent */
            bool dup = false;
            for (uint32_t j = 0u; j < n_nodes; j++) {
                if (out->parent[j] == par && out->tokens[j] == tok) { dup = true; break; }
            }
            if (dup) continue;
            if (pr > 1.0f) pr = 1.0f;
            out->tokens[n_nodes]      = tok;
            out->parent[n_nodes]      = par;
            out->depth[n_nodes]       = (uint8_t)(s + 1u);
            out->draft_probs[n_nodes] = pr;
            n_nodes++;
        }
        float p1 = cand_probs[row_off + 0u];
        if (isfinite(p1) && p1 > 0.0f && p1 <= 1.0f) cum_reach *= (double)p1;
    }

    out->stage      = Q4_SPEC_TURBO_CASCADE_DFLASH2_ASTRA;
    out->n_draft    = n_nodes;
    out->n_branches = st_tree_count_leaves(out->parent, n_nodes);
    out->is_tree    = (out->n_branches > 1u);
    return Q4_SPEC_TURBO_OK;
}

int q4_spec_turbo_to_astra_nodes(int32_t anchor_tok,
                                 const q4_spec_turbo_draft_t *draft,
                                 int32_t *out_tokens,
                                 uint8_t *out_parent_idx,
                                 uint8_t *out_depth,
                                 uint32_t max_k,
                                 uint32_t *out_k_nodes) {
    if (!draft || !out_tokens || !out_parent_idx || !out_depth || max_k == 0u) {
        return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    }
    if (!q4_spec_turbo_validate_draft(draft)) return Q4_SPEC_TURBO_ERR_INVALID_ARG;

    uint32_t need = 1u + draft->n_draft;
    if (need > max_k) need = max_k;

    out_tokens[0]     = anchor_tok;
    out_parent_idx[0] = 0xFFu;
    out_depth[0]      = 0u;

    for (uint32_t i = 0u; i + 1u < need; i++) {
        out_tokens[i + 1u]     = draft->tokens[i];
        out_parent_idx[i + 1u] = (draft->parent[i] < 0) ? 0u : (uint8_t)(draft->parent[i] + 1);
        out_depth[i + 1u]      = draft->depth[i];
    }
    if (out_k_nodes) *out_k_nodes = need;
    return Q4_SPEC_TURBO_OK;
}

/* ---- Exact Target Softmax & Argmax Helpers (FP64-accumulated, 0 heap alloc) ---- */

static int32_t st_row_argmax(const float *row, uint32_t vocab) {
    float best = -FLT_MAX;
    int32_t best_i = 0;
    bool found = false;
    for (uint32_t i = 0u; i < vocab; i++) {
        float v = row[i];
        if (!isfinite(v)) continue;
        if (!found || v > best) {
            best   = v;
            best_i = (int32_t)i;
            found  = true;
        }
    }
    return best_i;
}

static bool st_compute_softmax_norm(const float *row, uint32_t vocab,
                                    bool inputs_are_probs, float temp,
                                    double *out_max_l, double *out_inv_t, double *out_z) {
    if (inputs_are_probs) {
        double sum = 0.0;
        for (uint32_t i = 0u; i < vocab; i++) {
            float v = row[i];
            if (isfinite(v) && v > 0.0f) sum += (double)v;
        }
        if (!(sum > 0.0) || !isfinite(sum)) return false;
        *out_max_l = 0.0;
        *out_inv_t = 1.0;
        *out_z     = sum;
        return true;
    }

    if (!isfinite(temp) || temp <= 0.0f) return false;
    double inv_t = 1.0 / (double)temp;
    double max_l = -DBL_MAX;
    bool found = false;
    for (uint32_t i = 0u; i < vocab; i++) {
        float v = row[i];
        if (isfinite(v) && (!found || (double)v > max_l)) {
            max_l = (double)v;
            found = true;
        }
    }
    if (!found) return false;

    double sum = 0.0;
    for (uint32_t i = 0u; i < vocab; i++) {
        float v = row[i];
        if (!isfinite(v)) continue;
        double z = ((double)v - max_l) * inv_t;
        if (z >= -700.0) sum += exp(z);
    }
    if (!(sum > 0.0) || !isfinite(sum)) return false;
    *out_max_l = max_l;
    *out_inv_t = inv_t;
    *out_z     = sum;
    return true;
}

static inline double st_prob_at(const float *row, uint32_t idx,
                                bool inputs_are_probs,
                                double max_l, double inv_t, double z) {
    float v = row[idx];
    if (!isfinite(v)) return 0.0;
    if (inputs_are_probs) {
        return (v > 0.0f) ? ((double)v / z) : 0.0;
    }
    double a = ((double)v - max_l) * inv_t;
    return (a >= -700.0) ? (exp(a) / z) : 0.0;
}

static int32_t st_sample_from_row(const float *row, uint32_t vocab,
                                  bool inputs_are_probs, float temp,
                                  q4_spec_turbo_rng_t *rng) {
    double max_l = 0.0, inv_t = 1.0, z = 1.0;
    if (!st_compute_softmax_norm(row, vocab, inputs_are_probs, temp, &max_l, &inv_t, &z)) {
        return st_row_argmax(row, vocab);
    }
    double target_u = q4_spec_turbo_rng_next_f64(rng);
    double cum = 0.0;
    int32_t last_pos = -1;
    for (uint32_t i = 0u; i < vocab; i++) {
        double p = st_prob_at(row, i, inputs_are_probs, max_l, inv_t, z);
        if (p > 0.0) {
            last_pos = (int32_t)i;
            cum += p;
            if (target_u < cum) return (int32_t)i;
        }
    }
    return (last_pos >= 0) ? last_pos : st_row_argmax(row, vocab);
}

/* Exact Leviathan/Chen single-step rejection sampler in FP64 (0 heap allocations!) */
bool q4_spec_turbo_reject_sample_exact(const float *p_target_probs,
                                       const float *q_draft_probs,
                                       uint32_t vocab,
                                       int32_t draft_tok,
                                       q4_spec_turbo_rng_t *rng,
                                       int32_t *out_tok) {
    if (!p_target_probs || vocab == 0u || !rng || !out_tok) return false;

    double p_sum = 0.0;
    for (uint32_t i = 0u; i < vocab; i++) {
        float v = p_target_probs[i];
        if (isfinite(v) && v > 0.0f) p_sum += (double)v;
    }
    if (!(p_sum > 0.0) || !isfinite(p_sum)) {
        *out_tok = 0;
        return false;
    }

    double q_sum = 1.0;
    if (q_draft_probs != NULL) {
        q_sum = 0.0;
        for (uint32_t i = 0u; i < vocab; i++) {
            float v = q_draft_probs[i];
            if (isfinite(v) && v > 0.0f) q_sum += (double)v;
        }
        if (!(q_sum > 0.0) || !isfinite(q_sum)) {
            /* Invalid draft distribution -> sample directly from exact target p */
            *out_tok = st_sample_from_row(p_target_probs, vocab, true, 1.0f, rng);
            return false;
        }
    }

    if (draft_tok >= 0 && (uint32_t)draft_tok < vocab) {
        float pv = p_target_probs[(uint32_t)draft_tok];
        double p_x = (isfinite(pv) && pv > 0.0f) ? ((double)pv / p_sum) : 0.0;
        double q_x = 1.0;
        if (q_draft_probs != NULL) {
            float qv = q_draft_probs[(uint32_t)draft_tok];
            q_x = (isfinite(qv) && qv > 0.0f) ? ((double)qv / q_sum) : 0.0;
        }

        if (q_x > 0.0) {
            /* Accept iff u * q_x < p_x -> exact acceptance probability min(1, p_x / q_x) */
            double u = q4_spec_turbo_rng_next_f64(rng);
            if (u * q_x < p_x) {
                *out_tok = draft_tok;
                return true;
            }
        }
    }

    /* Rejected: draw from exact FP64 residual r(i) = norm(max(0, p(i) - q(i))) */
    double z_res = 0.0;
    for (uint32_t i = 0u; i < vocab; i++) {
        float pv = p_target_probs[i];
        double pi = (isfinite(pv) && pv > 0.0f) ? ((double)pv / p_sum) : 0.0;
        double qi = 0.0;
        if (q_draft_probs != NULL) {
            float qv = q_draft_probs[i];
            qi = (isfinite(qv) && qv > 0.0f) ? ((double)qv / q_sum) : 0.0;
        } else {
            qi = ((int32_t)i == draft_tok) ? 1.0 : 0.0;
        }
        double d = pi - qi;
        if (d > 0.0) z_res += d;
    }

    if (!(z_res > 0.0) || !isfinite(z_res)) {
        *out_tok = st_sample_from_row(p_target_probs, vocab, true, 1.0f, rng);
        return false;
    }

    double target_u = q4_spec_turbo_rng_next_f64(rng) * z_res;
    double cum = 0.0;
    int32_t last_pos = -1;
    for (uint32_t i = 0u; i < vocab; i++) {
        float pv = p_target_probs[i];
        double pi = (isfinite(pv) && pv > 0.0f) ? ((double)pv / p_sum) : 0.0;
        double qi = 0.0;
        if (q_draft_probs != NULL) {
            float qv = q_draft_probs[i];
            qi = (isfinite(qv) && qv > 0.0f) ? ((double)qv / q_sum) : 0.0;
        } else {
            qi = ((int32_t)i == draft_tok) ? 1.0 : 0.0;
        }
        double d = pi - qi;
        if (d > 0.0) {
            last_pos = (int32_t)i;
            cum += d;
            if (target_u < cum) {
                *out_tok = (int32_t)i;
                return false;
            }
        }
    }
    *out_tok = (last_pos >= 0) ? last_pos : st_sample_from_row(p_target_probs, vocab, true, 1.0f, rng);
    return false;
}

/* =========================================================================
 * 4. Subsystem 4: In-Memory Compressed Radix Prefix Tree (SGLang-Style)
 * ========================================================================= */

#define ST_RADIX_NONE_BLK  0xFFFFFFFFu
#define ST_RADIX_ROOT_ID   0u

typedef struct st_radix_blk {
    int32_t  tokens[Q4_SPEC_TURBO_RADIX_BLOCK_TOKS];
    uint32_t kv_slots[Q4_SPEC_TURBO_RADIX_BLOCK_TOKS];
    uint32_t next_blk; /* Next block in edge chain, or ST_RADIX_NONE_BLK */
    uint16_t len;      /* Exact valid tokens in this block [1 .. 64] */
    uint16_t pad;
} st_radix_blk_t;

typedef struct st_radix_node {
    bool     in_use;
    uint32_t parent_id;
    uint32_t n_children;
    uint32_t ref_count;       /* >0 means pinned by active request(s) */
    uint32_t head_blk;        /* Head of 64-token chunk chain for edge tokens */
    uint32_t edge_len;        /* Exact token length on edge from parent -> this node */
    int32_t  first_tok;       /* Cached first token on edge (key in edge hash table) */
    uint64_t state_ckpt_id;   /* Optional GDN/whole-state checkpoint at this node boundary */
    uint64_t last_access_tick;/* Monotonic LRU timestamp */
    uint32_t next_free;       /* Intrusive free-list pointer when !in_use */
} st_radix_node_t;

typedef struct st_radix_ht_entry {
    uint32_t parent_id;
    int32_t  first_tok;
    uint32_t child_id; /* 0 == empty (root is node 0 and never a child!) */
} st_radix_ht_entry_t;

struct q4_spec_turbo_radix {
    q4_spec_turbo_radix_cfg_t cfg;
    uint32_t                  max_nodes;
    uint32_t                  active_nodes;
    uint32_t                  max_cached_tokens;
    uint32_t                  active_tokens;
    uint32_t                  total_blocks;
    uint32_t                  free_blocks;
    uint32_t                  blk_free_head;
    uint32_t                  node_free_head;
    uint32_t                  ht_cap;
    uint32_t                  ht_mask;
    uint32_t                  ht_used;
    uint64_t                  clock_tick;
    size_t                    alloc_bytes;

    st_radix_node_t          *nodes;
    st_radix_blk_t           *blocks;
    st_radix_ht_entry_t      *ht;

    uint64_t                  stat_lookups;
    uint64_t                  stat_prefix_hits;
    uint64_t                  stat_tokens_matched;
    uint64_t                  stat_inserts;
    uint64_t                  stat_splits;
    uint64_t                  stat_evictions;
    uint64_t                  stat_tokens_evicted;
};

static inline uint32_t radix_edge_hash(uint32_t parent_id, int32_t first_tok) {
    uint64_t x = ((uint64_t)parent_id << 32) ^ (uint64_t)(uint32_t)first_tok;
    return (uint32_t)st_mix64(x);
}

static uint32_t radix_ht_find(const q4_spec_turbo_radix_t *rt,
                              uint32_t parent_id, int32_t first_tok) {
    uint32_t idx = radix_edge_hash(parent_id, first_tok) & rt->ht_mask;
    for (uint32_t probes = 0u; probes < rt->ht_cap; probes++) {
        const st_radix_ht_entry_t *e = &rt->ht[idx];
        if (e->child_id == 0u) return 0u;
        if (e->parent_id == parent_id && e->first_tok == first_tok) return e->child_id;
        idx = (idx + 1u) & rt->ht_mask;
    }
    return 0u;
}

static bool radix_ht_put(q4_spec_turbo_radix_t *rt,
                         uint32_t parent_id, int32_t first_tok, uint32_t child_id) {
    if (child_id == 0u) return false;
    uint32_t idx = radix_edge_hash(parent_id, first_tok) & rt->ht_mask;
    for (uint32_t probes = 0u; probes < rt->ht_cap; probes++) {
        st_radix_ht_entry_t *e = &rt->ht[idx];
        if (e->child_id == 0u) {
            e->parent_id = parent_id;
            e->first_tok = first_tok;
            e->child_id  = child_id;
            rt->ht_used++;
            return true;
        }
        if (e->parent_id == parent_id && e->first_tok == first_tok) {
            e->child_id = child_id;
            return true;
        }
        idx = (idx + 1u) & rt->ht_mask;
    }
    return false;
}

/* Zero-tombstone Knuth Algorithm R backward-shift deletion */
static void radix_ht_remove(q4_spec_turbo_radix_t *rt,
                            uint32_t parent_id, int32_t first_tok) {
    uint32_t mask = rt->ht_mask;
    uint32_t idx  = radix_edge_hash(parent_id, first_tok) & mask;
    for (uint32_t probes = 0u; probes < rt->ht_cap; probes++) {
        if (rt->ht[idx].child_id == 0u) return;
        if (rt->ht[idx].parent_id == parent_id && rt->ht[idx].first_tok == first_tok) {
            uint32_t hole = idx;
            uint32_t j    = (hole + 1u) & mask;
            while (rt->ht[j].child_id != 0u) {
                uint32_t natural   = radix_edge_hash(rt->ht[j].parent_id, rt->ht[j].first_tok) & mask;
                uint32_t dist_j    = (j - natural) & mask;
                uint32_t dist_hole = (hole - natural) & mask;
                if (dist_hole < dist_j) {
                    rt->ht[hole] = rt->ht[j];
                    hole = j;
                }
                j = (j + 1u) & mask;
            }
            rt->ht[hole].parent_id = 0u;
            rt->ht[hole].first_tok = 0;
            rt->ht[hole].child_id  = 0u;
            if (rt->ht_used > 0u) rt->ht_used--;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

static uint32_t radix_alloc_blk(q4_spec_turbo_radix_t *rt) {
    if (rt->blk_free_head == ST_RADIX_NONE_BLK) return ST_RADIX_NONE_BLK;
    uint32_t b = rt->blk_free_head;
    rt->blk_free_head = rt->blocks[b].next_blk;
    rt->blocks[b].next_blk = ST_RADIX_NONE_BLK;
    rt->blocks[b].len      = 0u;
    rt->free_blocks--;
    return b;
}

static void radix_free_blk_chain(q4_spec_turbo_radix_t *rt, uint32_t head) {
    uint32_t b = head;
    while (b != ST_RADIX_NONE_BLK) {
        uint32_t next = rt->blocks[b].next_blk;
        rt->blocks[b].next_blk = rt->blk_free_head;
        rt->blk_free_head = b;
        rt->free_blocks++;
        b = next;
    }
}

static uint32_t radix_alloc_node(q4_spec_turbo_radix_t *rt) {
    if (rt->node_free_head == ST_RADIX_NONE_BLK) return 0u;
    uint32_t id = rt->node_free_head;
    rt->node_free_head = rt->nodes[id].next_free;
    memset(&rt->nodes[id], 0, sizeof(st_radix_node_t));
    rt->nodes[id].in_use   = true;
    rt->nodes[id].head_blk = ST_RADIX_NONE_BLK;
    rt->active_nodes++;
    return id;
}

static void radix_free_node(q4_spec_turbo_radix_t *rt, uint32_t id) {
    if (id == ST_RADIX_ROOT_ID || id >= rt->max_nodes || !rt->nodes[id].in_use) return;
    rt->nodes[id].in_use    = false;
    rt->nodes[id].head_blk  = ST_RADIX_NONE_BLK;
    rt->nodes[id].next_free = rt->node_free_head;
    rt->node_free_head      = id;
    if (rt->active_nodes > 1u) rt->active_nodes--;
}

static uint32_t radix_blocks_needed(uint32_t n_toks) {
    if (n_toks == 0u) return 0u;
    return ((n_toks - 1u) / Q4_SPEC_TURBO_RADIX_BLOCK_TOKS) + 1u;
}

static uint32_t radix_build_blk_chain(q4_spec_turbo_radix_t *rt,
                                      const int32_t *toks,
                                      const uint32_t *kv_slots,
                                      uint32_t len) {
    if (len == 0u) return ST_RADIX_NONE_BLK;
    uint32_t head = ST_RADIX_NONE_BLK;
    uint32_t tail = ST_RADIX_NONE_BLK;
    uint32_t off  = 0u;
    while (off < len) {
        uint32_t b = radix_alloc_blk(rt);
        if (b == ST_RADIX_NONE_BLK) {
            radix_free_blk_chain(rt, head);
            return ST_RADIX_NONE_BLK;
        }
        uint32_t take = len - off;
        if (take > Q4_SPEC_TURBO_RADIX_BLOCK_TOKS) take = Q4_SPEC_TURBO_RADIX_BLOCK_TOKS;
        memcpy(rt->blocks[b].tokens, toks + off, (size_t)take * sizeof(int32_t));
        memcpy(rt->blocks[b].kv_slots, kv_slots + off, (size_t)take * sizeof(uint32_t));
        rt->blocks[b].len = (uint16_t)take;
        if (head == ST_RADIX_NONE_BLK) head = b;
        else rt->blocks[tail].next_blk = b;
        tail = b;
        off += take;
    }
    return head;
}

/* Evict one unpinned leaf with smallest last_access_tick. Returns tokens evicted (0 if none). */
static uint32_t radix_evict_one_leaf(q4_spec_turbo_radix_t *rt) {
    uint32_t victim = 0u;
    uint64_t best_tick = UINT64_MAX;
    for (uint32_t i = 1u; i < rt->max_nodes; i++) {
        const st_radix_node_t *nd = &rt->nodes[i];
        if (!nd->in_use || nd->n_children > 0u || nd->ref_count > 0u) continue;
        if (victim == 0u || nd->last_access_tick < best_tick) {
            best_tick = nd->last_access_tick;
            victim    = i;
        }
    }
    if (victim == 0u) return 0u;

    st_radix_node_t *nd = &rt->nodes[victim];
    uint32_t freed_toks = nd->edge_len;
    uint64_t ckpt_id    = nd->state_ckpt_id;

    /* Notify caller of exact evicted KV slots (chunk-by-chunk, 0 heap alloc!) */
    if (rt->cfg.on_evict && freed_toks > 0u) {
        uint32_t b   = nd->head_blk;
        bool sent_ckpt = false;
        while (b != ST_RADIX_NONE_BLK) {
            uint32_t take = (uint32_t)rt->blocks[b].len;
            if (take > 0u) {
                rt->cfg.on_evict(rt->cfg.on_evict_user,
                                 rt->blocks[b].kv_slots,
                                 take,
                                 sent_ckpt ? 0ULL : ckpt_id);
                sent_ckpt = true;
            }
            b = rt->blocks[b].next_blk;
        }
    }

    radix_ht_remove(rt, nd->parent_id, nd->first_tok);
    if (nd->parent_id < rt->max_nodes && rt->nodes[nd->parent_id].n_children > 0u) {
        rt->nodes[nd->parent_id].n_children--;
    }
    radix_free_blk_chain(rt, nd->head_blk);
    radix_free_node(rt, victim);

    if (rt->active_tokens >= freed_toks) rt->active_tokens -= freed_toks;
    else rt->active_tokens = 0u;
    rt->stat_evictions++;
    rt->stat_tokens_evicted += (uint64_t)freed_toks;
    return freed_toks;
}

void q4_spec_turbo_radix_cfg_default(q4_spec_turbo_radix_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_nodes         = Q4_SPEC_TURBO_RADIX_DEF_MAX_NODES;
    cfg->max_cached_tokens = Q4_SPEC_TURBO_RADIX_DEF_MAX_TOKS;
}

q4_spec_turbo_radix_t *q4_spec_turbo_radix_create(const q4_spec_turbo_radix_cfg_t *cfg_in) {
    q4_spec_turbo_radix_cfg_t cfg;
    if (cfg_in) cfg = *cfg_in;
    else q4_spec_turbo_radix_cfg_default(&cfg);

    if (cfg.max_nodes < 16u) cfg.max_nodes = 16u;
    if (cfg.max_nodes > 65536u) cfg.max_nodes = 65536u;
    if (cfg.max_cached_tokens > Q4_SPEC_TURBO_RADIX_MAX_TOKS) {
        /* Fail closed on absurd/overflowing token cache budget */
        return NULL;
    }
    if (cfg.max_cached_tokens < Q4_SPEC_TURBO_RADIX_BLOCK_TOKS) {
        cfg.max_cached_tokens = Q4_SPEC_TURBO_RADIX_BLOCK_TOKS;
    }

    /* Provision enough blocks for max_cached_tokens PLUS up to 2 partial blocks per node (overflow-safe) */
    uint64_t total_blocks64 = (uint64_t)radix_blocks_needed(cfg.max_cached_tokens)
                            + 2ULL * (uint64_t)cfg.max_nodes;
    if (total_blocks64 > (uint64_t)UINT32_MAX ||
        total_blocks64 > (uint64_t)(SIZE_MAX / 2u) / (uint64_t)sizeof(st_radix_blk_t)) {
        return NULL;
    }
    uint32_t total_blocks = (uint32_t)total_blocks64;
    uint32_t ht_cap       = st_next_pow2_u32(cfg.max_nodes * 2u);
    if (ht_cap < 32u) ht_cap = 32u;

    q4_spec_turbo_radix_t *rt = (q4_spec_turbo_radix_t *)calloc(1u, sizeof(*rt));
    if (!rt) return NULL;

    rt->cfg               = cfg;
    rt->max_nodes         = cfg.max_nodes;
    rt->max_cached_tokens = cfg.max_cached_tokens;
    rt->total_blocks      = total_blocks;
    rt->ht_cap            = ht_cap;
    rt->ht_mask           = ht_cap - 1u;
    rt->alloc_bytes       = sizeof(q4_spec_turbo_radix_t)
                          + (size_t)cfg.max_nodes * sizeof(st_radix_node_t)
                          + (size_t)total_blocks * sizeof(st_radix_blk_t)
                          + (size_t)ht_cap * sizeof(st_radix_ht_entry_t);

    rt->nodes  = (st_radix_node_t *)calloc(cfg.max_nodes, sizeof(st_radix_node_t));
    rt->blocks = (st_radix_blk_t *)calloc(total_blocks, sizeof(st_radix_blk_t));
    rt->ht     = (st_radix_ht_entry_t *)calloc(ht_cap, sizeof(st_radix_ht_entry_t));

    if (!rt->nodes || !rt->blocks || !rt->ht) {
        q4_spec_turbo_radix_destroy(rt);
        return NULL;
    }

    q4_spec_turbo_radix_reset(rt);
    return rt;
}

void q4_spec_turbo_radix_destroy(q4_spec_turbo_radix_t *rt) {
    if (!rt) return;
    free(rt->nodes);
    free(rt->blocks);
    free(rt->ht);
    free(rt);
}

void q4_spec_turbo_radix_reset(q4_spec_turbo_radix_t *rt) {
    if (!rt) return;
    memset(rt->nodes, 0, (size_t)rt->max_nodes * sizeof(st_radix_node_t));
    memset(rt->ht, 0, (size_t)rt->ht_cap * sizeof(st_radix_ht_entry_t));

    /* Node 0 is permanent root */
    rt->nodes[0].in_use   = true;
    rt->nodes[0].head_blk = ST_RADIX_NONE_BLK;
    rt->active_nodes      = 1u;
    rt->active_tokens     = 0u;
    rt->ht_used           = 0u;
    rt->clock_tick        = 0ULL;

    /* Link node free-list [1 .. max_nodes - 1] */
    rt->node_free_head = (rt->max_nodes > 1u) ? 1u : ST_RADIX_NONE_BLK;
    for (uint32_t i = 1u; i < rt->max_nodes; i++) {
        rt->nodes[i].next_free = (i + 1u < rt->max_nodes) ? (i + 1u) : ST_RADIX_NONE_BLK;
    }

    /* Link block free-list [0 .. total_blocks - 1] */
    rt->blk_free_head = (rt->total_blocks > 0u) ? 0u : ST_RADIX_NONE_BLK;
    for (uint32_t b = 0u; b < rt->total_blocks; b++) {
        rt->blocks[b].next_blk = (b + 1u < rt->total_blocks) ? (b + 1u) : ST_RADIX_NONE_BLK;
    }
    rt->free_blocks = rt->total_blocks;
}

int q4_spec_turbo_radix_match(q4_spec_turbo_radix_t *rt,
                              const int32_t *tokens,
                              uint32_t n_tokens,
                              uint32_t *out_kv_slots,
                              uint32_t out_kv_cap,
                              q4_spec_turbo_radix_match_t *out_match) {
    if (!rt || (!tokens && n_tokens > 0u) || !out_match) {
        return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    }
    memset(out_match, 0, sizeof(*out_match));
    double t0 = st_now_us();

    rt->stat_lookups++;
    rt->clock_tick++;
    uint64_t tick = rt->clock_tick;

    uint32_t cur_node = ST_RADIX_ROOT_ID;
    uint32_t pos      = 0u;
    bool exact_bound  = true;

    while (pos < n_tokens) {
        uint32_t child = radix_ht_find(rt, cur_node, tokens[pos]);
        if (child == 0u || child >= rt->max_nodes || !rt->nodes[child].in_use) {
            break;
        }
        st_radix_node_t *nd = &rt->nodes[child];
        nd->last_access_tick = tick;

        /* Compare exact token-by-token along compressed edge blocks */
        uint32_t b        = nd->head_blk;
        uint32_t edge_pos = 0u;
        bool diverged     = false;

        while (b != ST_RADIX_NONE_BLK && pos < n_tokens) {
            const st_radix_blk_t *blk = &rt->blocks[b];
            const uint32_t chunk      = (uint32_t)blk->len;
            for (uint32_t k = 0u; k < chunk && pos < n_tokens; k++) {
                if (blk->tokens[k] != tokens[pos]) {
                    diverged = true;
                    break;
                }
                if (out_kv_slots && pos < out_kv_cap) {
                    out_kv_slots[pos] = blk->kv_slots[k];
                }
                pos++;
                edge_pos++;
            }
            if (diverged) break;
            b = blk->next_blk;
        }

        cur_node = child;
        if (edge_pos < nd->edge_len) {
            exact_bound = false;
            break;
        }
        /* Reached exact child node boundary */
        exact_bound = true;
        if (nd->state_ckpt_id != 0ULL) {
            out_match->last_state_ckpt_id  = nd->state_ckpt_id;
            out_match->last_state_ckpt_len = pos;
        }
    }

    if (pos > 0u) {
        rt->stat_prefix_hits++;
        rt->stat_tokens_matched += (uint64_t)pos;
    }

    out_match->matched_tokens      = pos;
    out_match->matched_node_id     = cur_node;
    out_match->exact_node_boundary = exact_bound;
    out_match->match_us            = st_now_us() - t0;
    return Q4_SPEC_TURBO_OK;
}

/* Split node `child_id` at offset `split_off` (0 < split_off < child.edge_len).
 * Returns new internal parent node ID (or 0 on OOM/pool exhaustion). */
static uint32_t radix_split_edge(q4_spec_turbo_radix_t *rt,
                                 uint32_t child_id,
                                 uint32_t split_off,
                                 uint64_t tick) {
    st_radix_node_t *child = &rt->nodes[child_id];
    if (split_off == 0u || split_off >= child->edge_len) return 0u;

    uint32_t mid_id = radix_alloc_node(rt);
    if (mid_id == 0u) return 0u;

    /* Locate the block containing index `split_off` using exact per-block len */
    uint32_t rem_to_split = split_off;
    uint32_t cur_b        = child->head_blk;
    uint32_t prev_b       = ST_RADIX_NONE_BLK;
    while (cur_b != ST_RADIX_NONE_BLK && rem_to_split >= (uint32_t)rt->blocks[cur_b].len) {
        rem_to_split -= (uint32_t)rt->blocks[cur_b].len;
        prev_b = cur_b;
        cur_b  = rt->blocks[cur_b].next_blk;
    }
    if (cur_b == ST_RADIX_NONE_BLK) {
        radix_free_node(rt, mid_id);
        return 0u;
    }

    uint32_t tail_head_blk = ST_RADIX_NONE_BLK;
    int32_t  tail_first_tok = 0;

    if (rem_to_split == 0u) {
        /* Split cleanly on a block boundary (0 extra blocks!) */
        tail_head_blk  = cur_b;
        tail_first_tok = rt->blocks[cur_b].tokens[0];
        if (prev_b != ST_RADIX_NONE_BLK) {
            rt->blocks[prev_b].next_blk = ST_RADIX_NONE_BLK;
        }
    } else {
        /* Split mid-block: allocate 1 fresh block for suffix portion [rem_to_split .. blk_len-1] */
        uint32_t new_b = radix_alloc_blk(rt);
        if (new_b == ST_RADIX_NONE_BLK) {
            radix_free_node(rt, mid_id);
            return 0u;
        }
        uint32_t blk_len  = (uint32_t)rt->blocks[cur_b].len;
        uint32_t copy_len = blk_len - rem_to_split;

        memcpy(rt->blocks[new_b].tokens,
               rt->blocks[cur_b].tokens + rem_to_split,
               (size_t)copy_len * sizeof(int32_t));
        memcpy(rt->blocks[new_b].kv_slots,
               rt->blocks[cur_b].kv_slots + rem_to_split,
               (size_t)copy_len * sizeof(uint32_t));
        rt->blocks[new_b].len       = (uint16_t)copy_len;
        rt->blocks[new_b].next_blk  = rt->blocks[cur_b].next_blk;
        rt->blocks[cur_b].len       = (uint16_t)rem_to_split;
        rt->blocks[cur_b].next_blk  = ST_RADIX_NONE_BLK;

        tail_head_blk  = new_b;
        tail_first_tok = rt->blocks[new_b].tokens[0];
    }

    /* Wire mid_id between old parent and child_id */
    uint32_t old_parent = child->parent_id;
    int32_t  old_first  = child->first_tok;

    st_radix_node_t *mid = &rt->nodes[mid_id];
    mid->parent_id        = old_parent;
    mid->n_children       = 1u;
    mid->ref_count        = child->ref_count; /* Preserve ancestor pin invariant! */
    mid->head_blk         = child->head_blk;
    mid->edge_len         = split_off;
    mid->first_tok        = old_first;
    mid->state_ckpt_id    = 0ULL;
    mid->last_access_tick = (child->last_access_tick > tick) ? child->last_access_tick : tick;

    child->parent_id      = mid_id;
    child->head_blk       = tail_head_blk;
    child->edge_len      -= split_off;
    child->first_tok      = tail_first_tok;

    /* Update edge hash table: (old_parent, old_first) -> mid_id, and (mid_id, tail_first) -> child_id */
    (void)radix_ht_put(rt, old_parent, old_first, mid_id);
    (void)radix_ht_put(rt, mid_id, tail_first_tok, child_id);
    rt->stat_splits++;
    return mid_id;
}

static bool radix_ensure_resources(q4_spec_turbo_radix_t *rt,
                                   uint32_t need_nodes,
                                   uint32_t need_tokens,
                                   uint32_t need_blocks) {
    while ((rt->max_nodes - rt->active_nodes) < need_nodes ||
           rt->active_tokens > rt->max_cached_tokens ||
           need_tokens > (rt->max_cached_tokens - rt->active_tokens) ||
           rt->free_blocks < need_blocks) {
        if (radix_evict_one_leaf(rt) == 0u) {
            return false;
        }
    }
    return true;
}

int q4_spec_turbo_radix_insert(q4_spec_turbo_radix_t *rt,
                               const int32_t *tokens,
                               const uint32_t *kv_slots,
                               uint32_t n_tokens,
                               uint64_t state_ckpt_id,
                               uint32_t *out_node_id) {
    if (out_node_id) *out_node_id = ST_RADIX_ROOT_ID;
    if (!rt || (!tokens && n_tokens > 0u) || (!kv_slots && n_tokens > 0u)) {
        return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    }
    if (n_tokens == 0u) return Q4_SPEC_TURBO_OK;
    if (n_tokens > rt->max_cached_tokens) return Q4_SPEC_TURBO_ERR_FULL;

    rt->stat_inserts++;
    rt->clock_tick++;
    uint64_t tick = rt->clock_tick;

    /* First walk to see how much already matches (and protect matched ancestor path temporarily) */
    uint32_t cur_node = ST_RADIX_ROOT_ID;
    uint32_t pos      = 0u;
    uint32_t split_child = 0u;
    uint32_t split_off   = 0u;

    while (pos < n_tokens) {
        uint32_t child = radix_ht_find(rt, cur_node, tokens[pos]);
        if (child == 0u || child >= rt->max_nodes || !rt->nodes[child].in_use) break;
        st_radix_node_t *nd = &rt->nodes[child];
        nd->last_access_tick = tick;

        uint32_t b        = nd->head_blk;
        uint32_t edge_pos = 0u;
        bool diverged     = false;

        while (b != ST_RADIX_NONE_BLK && pos < n_tokens) {
            const st_radix_blk_t *blk = &rt->blocks[b];
            const uint32_t chunk      = (uint32_t)blk->len;
            for (uint32_t k = 0u; k < chunk && pos < n_tokens; k++) {
                if (blk->tokens[k] != tokens[pos]) {
                    diverged = true;
                    break;
                }
                pos++;
                edge_pos++;
            }
            if (diverged) break;
            b = blk->next_blk;
        }

        if (edge_pos < nd->edge_len) {
            split_child = child;
            split_off   = edge_pos;
            break;
        }
        cur_node = child;
    }

    uint32_t new_toks   = n_tokens - pos;
    uint32_t need_nodes = (split_child ? 1u : 0u) + (new_toks > 0u ? 1u : 0u);
    uint32_t need_blks  = (split_child ? 1u : 0u) + radix_blocks_needed(new_toks);

    /* Temporarily pin cur_node / split_child ancestor chain so eviction never destroys our attach point */
    uint32_t pin_target = split_child ? split_child : cur_node;
    if (pin_target != ST_RADIX_ROOT_ID) (void)q4_spec_turbo_radix_pin(rt, pin_target);

    if (need_nodes > 0u || new_toks > 0u) {
        if (!radix_ensure_resources(rt, need_nodes, new_toks, need_blks)) {
            if (pin_target != ST_RADIX_ROOT_ID) (void)q4_spec_turbo_radix_unpin(rt, pin_target);
            return Q4_SPEC_TURBO_ERR_FULL;
        }
    }

    if (split_child != 0u) {
        uint32_t mid = radix_split_edge(rt, split_child, split_off, tick);
        if (mid == 0u) {
            if (pin_target != ST_RADIX_ROOT_ID) (void)q4_spec_turbo_radix_unpin(rt, pin_target);
            return Q4_SPEC_TURBO_ERR_FULL;
        }
        cur_node = mid;
    }

    uint32_t term_node = cur_node;
    if (new_toks > 0u) {
        uint32_t leaf_id = radix_alloc_node(rt);
        if (leaf_id == 0u) {
            if (pin_target != ST_RADIX_ROOT_ID) (void)q4_spec_turbo_radix_unpin(rt, pin_target);
            return Q4_SPEC_TURBO_ERR_FULL;
        }
        uint32_t blk_chain = radix_build_blk_chain(rt, tokens + pos, kv_slots + pos, new_toks);
        if (blk_chain == ST_RADIX_NONE_BLK) {
            radix_free_node(rt, leaf_id);
            if (pin_target != ST_RADIX_ROOT_ID) (void)q4_spec_turbo_radix_unpin(rt, pin_target);
            return Q4_SPEC_TURBO_ERR_FULL;
        }
        st_radix_node_t *leaf = &rt->nodes[leaf_id];
        leaf->parent_id        = cur_node;
        leaf->n_children       = 0u;
        leaf->ref_count        = 0u;
        leaf->head_blk         = blk_chain;
        leaf->edge_len         = new_toks;
        leaf->first_tok        = tokens[pos];
        leaf->state_ckpt_id    = state_ckpt_id;
        leaf->last_access_tick = tick;

        if (!radix_ht_put(rt, cur_node, leaf->first_tok, leaf_id)) {
            radix_free_blk_chain(rt, blk_chain);
            radix_free_node(rt, leaf_id);
            if (pin_target != ST_RADIX_ROOT_ID) (void)q4_spec_turbo_radix_unpin(rt, pin_target);
            return Q4_SPEC_TURBO_ERR_FULL;
        }
        rt->nodes[cur_node].n_children++;
        rt->active_tokens += new_toks;
        term_node = leaf_id;
    } else if (state_ckpt_id != 0ULL && term_node != ST_RADIX_ROOT_ID) {
        rt->nodes[term_node].state_ckpt_id = state_ckpt_id;
    }

    if (pin_target != ST_RADIX_ROOT_ID) (void)q4_spec_turbo_radix_unpin(rt, pin_target);
    if (out_node_id) *out_node_id = term_node;
    return Q4_SPEC_TURBO_OK;
}

int q4_spec_turbo_radix_pin(q4_spec_turbo_radix_t *rt, uint32_t node_id) {
    if (!rt || node_id >= rt->max_nodes || !rt->nodes[node_id].in_use) {
        return Q4_SPEC_TURBO_ERR_NOT_FOUND;
    }
    uint32_t cur = node_id;
    uint32_t guard = 0u;
    while (cur != ST_RADIX_ROOT_ID && cur < rt->max_nodes && guard < rt->max_nodes) {
        rt->nodes[cur].ref_count++;
        cur = rt->nodes[cur].parent_id;
        guard++;
    }
    return Q4_SPEC_TURBO_OK;
}

int q4_spec_turbo_radix_unpin(q4_spec_turbo_radix_t *rt, uint32_t node_id) {
    if (!rt || node_id >= rt->max_nodes || !rt->nodes[node_id].in_use) {
        return Q4_SPEC_TURBO_ERR_NOT_FOUND;
    }
    uint32_t cur = node_id;
    uint32_t guard = 0u;
    while (cur != ST_RADIX_ROOT_ID && cur < rt->max_nodes && guard < rt->max_nodes) {
        if (rt->nodes[cur].ref_count > 0u) rt->nodes[cur].ref_count--;
        cur = rt->nodes[cur].parent_id;
        guard++;
    }
    return Q4_SPEC_TURBO_OK;
}

uint32_t q4_spec_turbo_radix_evict(q4_spec_turbo_radix_t *rt, uint32_t target_tokens) {
    if (!rt || target_tokens == 0u) return 0u;
    uint32_t evicted = 0u;
    while (evicted < target_tokens) {
        uint32_t n = radix_evict_one_leaf(rt);
        if (n == 0u) break;
        evicted += n;
    }
    return evicted;
}

void q4_spec_turbo_radix_get_stats(const q4_spec_turbo_radix_t *rt,
                                   q4_spec_turbo_radix_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!rt) return;
    out->max_nodes            = rt->max_nodes;
    out->active_nodes         = rt->active_nodes;
    out->max_cached_tokens    = rt->max_cached_tokens;
    out->active_tokens        = rt->active_tokens;
    out->free_blocks          = rt->free_blocks;
    out->total_blocks         = rt->total_blocks;
    out->ht_used              = rt->ht_used;
    out->ht_cap               = rt->ht_cap;
    out->alloc_bytes          = rt->alloc_bytes;
    out->total_lookups        = rt->stat_lookups;
    out->total_prefix_hits    = rt->stat_prefix_hits;
    out->total_tokens_matched = rt->stat_tokens_matched;
    out->total_inserts        = rt->stat_inserts;
    out->total_splits         = rt->stat_splits;
    out->total_evictions      = rt->stat_evictions;
    out->total_tokens_evicted = rt->stat_tokens_evicted;
}

/* =========================================================================
 * 5. Unified Engine Orchestrator (Grammar -> PLD+/REST -> Dynamic Astra-Tree)
 * ========================================================================= */

struct q4_spec_turbo {
    q4_spec_turbo_cfg_t      cfg;
    q4_spec_turbo_pld_t     *pld;
    q4_spec_turbo_grammar_t *grammar;
    q4_spec_turbo_radix_t   *radix;

    double                  *verify_work_p;
    uint32_t                 verify_work_vocab;

    float                    accept_ewma;
    float                    mean_accepted_ewma;
    uint32_t                 current_k_dyn;
    uint32_t                 consec_zero_accept;

    uint64_t                 stat_draft_calls;
    uint64_t                 stat_grammar_hits;
    uint64_t                 stat_pld_hits;
    uint64_t                 stat_hybrid_hits;
    uint64_t                 stat_neural_hits;
    uint64_t                 stat_empty_drafts;
    uint64_t                 stat_zero_flop_toks;
    uint64_t                 stat_neural_toks;
    uint64_t                 stat_verify_calls;
    uint64_t                 stat_total_drafted;
    uint64_t                 stat_total_accepted;
    uint64_t                 stat_total_emitted;
    uint64_t                 stat_greedy_verifies;
    uint64_t                 stat_stochastic_verifies;
    uint64_t                 stat_fork_accepts;
};

void q4_spec_turbo_cfg_default(q4_spec_turbo_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    q4_spec_turbo_pld_cfg_default(&cfg->pld);
    q4_spec_turbo_gram_cfg_default(&cfg->grammar);
    st_adapt_cfg_default(&cfg->adapt);
    q4_spec_turbo_radix_cfg_default(&cfg->radix);
    cfg->enable_grammar      = true;
    cfg->enable_pld          = true;
    cfg->enable_radix        = true;
    cfg->enable_hybrid_chain = true;
    cfg->verify_work_vocab   = 0u;
}

q4_spec_turbo_t *q4_spec_turbo_create(const q4_spec_turbo_cfg_t *cfg_in) {
    q4_spec_turbo_t *st = (q4_spec_turbo_t *)calloc(1u, sizeof(*st));
    if (!st) return NULL;
    if (cfg_in) st->cfg = *cfg_in;
    else q4_spec_turbo_cfg_default(&st->cfg);

    if (st->cfg.enable_pld) {
        st->pld = q4_spec_turbo_pld_create(&st->cfg.pld);
        if (!st->pld) { q4_spec_turbo_destroy(st); return NULL; }
    }
    if (st->cfg.enable_grammar) {
        st->grammar = q4_spec_turbo_grammar_create(&st->cfg.grammar);
        if (!st->grammar) { q4_spec_turbo_destroy(st); return NULL; }
    }
    if (st->cfg.enable_radix) {
        st->radix = q4_spec_turbo_radix_create(&st->cfg.radix);
        if (!st->radix) { q4_spec_turbo_destroy(st); return NULL; }
    }
    if (st->cfg.verify_work_vocab > 0u) {
        st->verify_work_p = (double *)calloc(st->cfg.verify_work_vocab, sizeof(double));
        if (!st->verify_work_p) { q4_spec_turbo_destroy(st); return NULL; }
        st->verify_work_vocab = st->cfg.verify_work_vocab;
    }

    st->accept_ewma        = 0.50f;
    st->mean_accepted_ewma = 2.0f;
    st->current_k_dyn      = (st->cfg.adapt.k_init >= Q4_SPEC_TURBO_K_DYN_MIN &&
                              st->cfg.adapt.k_init <= Q4_SPEC_TURBO_K_DYN_MAX)
                           ? st->cfg.adapt.k_init : 8u;
    return st;
}

void q4_spec_turbo_destroy(q4_spec_turbo_t *st) {
    if (!st) return;
    q4_spec_turbo_pld_destroy(st->pld);
    q4_spec_turbo_grammar_destroy(st->grammar);
    q4_spec_turbo_radix_destroy(st->radix);
    free(st->verify_work_p);
    free(st);
}

void q4_spec_turbo_reset_session(q4_spec_turbo_t *st) {
    if (!st) return;
    if (st->pld) q4_spec_turbo_pld_reset(st->pld);
    if (st->grammar) q4_spec_turbo_grammar_reset(st->grammar);
    if (st->radix) q4_spec_turbo_radix_reset(st->radix);
    st->accept_ewma        = 0.50f;
    st->mean_accepted_ewma = 2.0f;
    st->consec_zero_accept = 0u;
    st->current_k_dyn      = (st->cfg.adapt.k_init >= Q4_SPEC_TURBO_K_DYN_MIN &&
                              st->cfg.adapt.k_init <= Q4_SPEC_TURBO_K_DYN_MAX)
                           ? st->cfg.adapt.k_init : 8u;
}

q4_spec_turbo_pld_t *q4_spec_turbo_get_pld(q4_spec_turbo_t *st) {
    return st ? st->pld : NULL;
}

q4_spec_turbo_grammar_t *q4_spec_turbo_get_grammar(q4_spec_turbo_t *st) {
    return st ? st->grammar : NULL;
}

q4_spec_turbo_radix_t *q4_spec_turbo_get_radix(q4_spec_turbo_t *st) {
    return st ? st->radix : NULL;
}

int q4_spec_turbo_ingest_context(q4_spec_turbo_t *st,
                                 const int32_t *tokens,
                                 size_t n_tokens,
                                 q4_spec_turbo_src_tag_t src_tag,
                                 uint16_t doc_id) {
    if (!st) return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    if (!st->pld) return Q4_SPEC_TURBO_OK;
    return q4_spec_turbo_pld_ingest(st->pld, tokens, n_tokens, src_tag, doc_id);
}

int q4_spec_turbo_commit_tokens(q4_spec_turbo_t *st,
                                const int32_t *tokens,
                                size_t n_tokens) {
    if (!st || (!tokens && n_tokens > 0u)) return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    for (size_t i = 0u; i < n_tokens; i++) {
        if (st->grammar) q4_spec_turbo_grammar_feed_token(st->grammar, tokens[i]);
        if (st->pld) {
            int rc = q4_spec_turbo_pld_push_one(st->pld, tokens[i], Q4_SPEC_TURBO_SRC_GEN, 0u);
            if (rc != Q4_SPEC_TURBO_OK) return rc;
        }
    }
    return Q4_SPEC_TURBO_OK;
}

int q4_spec_turbo_draft(q4_spec_turbo_t *st,
                        int32_t anchor_tok,
                        const int32_t *query_tail,
                        size_t query_len,
                        float ufs_spill_pressure,
                        float draft_entropy_hint,
                        q4_spec_turbo_draft_t *out_draft) {
    if (!st || !out_draft) return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    memset(out_draft, 0, sizeof(*out_draft));
    double t0 = st_now_us();

    st->stat_draft_calls++;
    uint32_t k_dyn = q4_spec_turbo_compute_k_dyn(&st->cfg.adapt,
                                                 st->accept_ewma,
                                                 draft_entropy_hint,
                                                 ufs_spill_pressure,
                                                 st->consec_zero_accept);
    st->current_k_dyn       = k_dyn;
    out_draft->k_dyn_budget = k_dyn;

    /* Compute UFS-aware zero-FLOP draft cap (up to 32 when RAM-resident, throttled on 8GB spill) */
    uint32_t zero_flop_cap = st->cfg.pld.max_draft_k;
    if (zero_flop_cap == 0u) zero_flop_cap = Q4_SPEC_TURBO_PLD_DEFAULT_MAX_K;
    if (zero_flop_cap > Q4_SPEC_TURBO_MAX_DRAFT) zero_flop_cap = Q4_SPEC_TURBO_MAX_DRAFT;
    if (isfinite(ufs_spill_pressure) && ufs_spill_pressure >= 0.60f && zero_flop_cap > 8u) {
        zero_flop_cap = 8u;
    } else if (isfinite(ufs_spill_pressure) && ufs_spill_pressure >= 0.35f && zero_flop_cap > 12u) {
        zero_flop_cap = 12u;
    }

    /* ---- Stage 1: Deterministic Zero-Entropy Grammar / JSON / Tool Auto-Drafter ---- */
    if (st->cfg.enable_grammar && st->grammar) {
        uint32_t gram_branches = 0u;
        uint32_t n_g = q4_spec_turbo_grammar_draft(st->grammar,
                                                   zero_flop_cap,
                                                   out_draft->tokens,
                                                   out_draft->parent,
                                                   out_draft->depth,
                                                   &gram_branches);
        if (n_g > 0u) {
            for (uint32_t i = 0u; i < n_g; i++) out_draft->draft_probs[i] = 1.0f;
            out_draft->stage        = Q4_SPEC_TURBO_CASCADE_GRAMMAR;
            out_draft->n_draft      = n_g;
            out_draft->n_branches   = gram_branches;
            out_draft->is_tree      = (gram_branches > 1u);
            out_draft->neural_flops = 0ULL;

            /* Optional hybrid chain: if linear short grammar draft < zero_flop_cap, try PLD tail */
            if (st->cfg.enable_hybrid_chain && st->cfg.enable_pld && st->pld &&
                !out_draft->is_tree && n_g < zero_flop_cap) {
                int32_t synth_q[ST_PLD_MAX_EXTEND_BACK];
                uint32_t sq = 0u;
                if (query_tail && query_len > 0u) {
                    uint32_t copy_q = (query_len > (size_t)(ST_PLD_MAX_EXTEND_BACK - n_g))
                                    ? (ST_PLD_MAX_EXTEND_BACK - n_g) : (uint32_t)query_len;
                    memcpy(synth_q, query_tail + (query_len - (size_t)copy_q), (size_t)copy_q * sizeof(int32_t));
                    sq = copy_q;
                }
                memcpy(synth_q + sq, out_draft->tokens, (size_t)n_g * sizeof(int32_t));
                sq += n_g;

                q4_spec_turbo_pld_match_t pm;
                uint32_t n_p = q4_spec_turbo_pld_draft(st->pld, synth_q, (size_t)sq,
                                                       zero_flop_cap - n_g, &pm);
                if (n_p > 0u && pm.n_branches == 1u) {
                    int8_t par = (int8_t)(n_g - 1u);
                    uint8_t dep = out_draft->depth[n_g - 1u];
                    for (uint32_t j = 0u; j < n_p && out_draft->n_draft < zero_flop_cap; j++) {
                        uint32_t idx = out_draft->n_draft;
                        out_draft->tokens[idx]      = pm.tokens[j];
                        out_draft->parent[idx]      = par;
                        out_draft->depth[idx]       = (uint8_t)(dep + 1u);
                        out_draft->draft_probs[idx] = pm.confidence[j];
                        par = (int8_t)idx;
                        dep++;
                        out_draft->n_draft++;
                    }
                    out_draft->stage         = Q4_SPEC_TURBO_CASCADE_HYBRID;
                    out_draft->pld_match_len = pm.match_len;
                    st->stat_hybrid_hits++;
                    st->stat_zero_flop_toks += (uint64_t)out_draft->n_draft;
                    out_draft->draft_us = st_now_us() - t0;
                    return Q4_SPEC_TURBO_OK;
                }
            }

            st->stat_grammar_hits++;
            st->stat_zero_flop_toks += (uint64_t)out_draft->n_draft;
            out_draft->draft_us = st_now_us() - t0;
            return Q4_SPEC_TURBO_OK;
        }
    }

    /* ---- Stage 2: O(1) Prompt & Multi-Turn Session Suffix Automaton (PLD+ / REST) ---- */
    if (st->cfg.enable_pld && st->pld) {
        q4_spec_turbo_pld_match_t pm;
        uint32_t n_p = q4_spec_turbo_pld_draft(st->pld, query_tail, query_len, zero_flop_cap, &pm);
        if (n_p > 0u) {
            out_draft->stage         = Q4_SPEC_TURBO_CASCADE_PLD;
            out_draft->n_draft       = n_p;
            out_draft->n_branches    = pm.n_branches;
            out_draft->pld_match_len = pm.match_len;
            out_draft->is_tree       = (pm.n_branches > 1u);
            out_draft->neural_flops  = 0ULL;
            memcpy(out_draft->tokens, pm.tokens, (size_t)n_p * sizeof(int32_t));
            memcpy(out_draft->parent, pm.parent, (size_t)n_p * sizeof(int8_t));
            memcpy(out_draft->depth, pm.depth, (size_t)n_p * sizeof(uint8_t));
            memcpy(out_draft->draft_probs, pm.confidence, (size_t)n_p * sizeof(float));

            st->stat_pld_hits++;
            st->stat_zero_flop_toks += (uint64_t)n_p;
            out_draft->draft_us = st_now_us() - t0;
            return Q4_SPEC_TURBO_OK;
        }
    }

    /* ---- Stage 3: Dynamic-Depth Astra-Tree DFlash2 Neural Drafter ---- */
    if (st->cfg.neural_draft_fn) {
        const uint32_t top_c = 4u;
        int32_t cand_ids[Q4_SPEC_TURBO_K_DYN_MAX * 4u];
        float   cand_probs[Q4_SPEC_TURBO_K_DYN_MAX * 4u];
        uint32_t n_slots = 0u;
        float ent_nats   = draft_entropy_hint;

        if (st->cfg.neural_draft_fn(st->cfg.neural_draft_user,
                                    anchor_tok,
                                    k_dyn,
                                    cand_ids,
                                    cand_probs,
                                    k_dyn,
                                    top_c,
                                    &n_slots,
                                    &ent_nats) == 0 && n_slots > 0u) {
            if (n_slots > k_dyn) n_slots = k_dyn;
            /* Re-tighten K_dyn with live neural draft entropy if newly reported */
            uint32_t k_eff = q4_spec_turbo_compute_k_dyn(&st->cfg.adapt,
                                                         st->accept_ewma,
                                                         ent_nats,
                                                         ufs_spill_pressure,
                                                         st->consec_zero_accept);
            st->current_k_dyn = k_eff;
            uint32_t max_br = (isfinite(ent_nats) && ent_nats > st->cfg.adapt.high_entropy_nats) ? 3u : 2u;
            if (q4_spec_turbo_build_astra_tree(cand_ids, cand_probs, n_slots, top_c,
                                               k_eff, max_br, out_draft) == Q4_SPEC_TURBO_OK &&
                out_draft->n_draft > 0u) {
                out_draft->k_dyn_budget = k_eff;
                out_draft->neural_flops = 1ULL; /* Non-zero marker: neural drafter ran */
                st->stat_neural_hits++;
                st->stat_neural_toks += (uint64_t)out_draft->n_draft;
                out_draft->draft_us = st_now_us() - t0;
                return Q4_SPEC_TURBO_OK;
            }
        }
    }

    st->stat_empty_drafts++;
    out_draft->draft_us = st_now_us() - t0;
    return Q4_SPEC_TURBO_OK;
}

/* Exact stochastic tree verification at a node with 1+ children.
 *   - Point-mass children (`draft_q_rows == NULL`): 0 heap allocations, exact additive
 *     acceptance sum_j p(x_j), exact residual sampling over remaining unrejected tokens!
 *   - Full-q single child: 0 heap allocations, exact Leviathan/Chen p/q + FP64 residual.
 *   - Full-q multi-child: uses pre-allocated `work_p` (or temp buffer if `work_vocab < vocab`)
 *     updating p_cur <- norm(max(0, p_cur - q_j)) after each rejected sibling! */
static bool st_verify_children_stochastic(const q4_spec_turbo_draft_t *draft,
                                          int8_t cur_node,
                                          const float *target_row,
                                          const float *draft_q_rows,
                                          uint32_t vocab,
                                          bool inputs_are_probs,
                                          float temperature,
                                          double *work_p,
                                          uint32_t work_vocab,
                                          q4_spec_turbo_rng_t *rng,
                                          int8_t *out_accepted_child,
                                          int32_t *out_corr_tok) {
    /* Gather direct children of cur_node in order */
    uint8_t children[Q4_SPEC_TURBO_MAX_DRAFT];
    uint32_t n_ch = 0u;
    for (uint32_t i = 0u; i < draft->n_draft; i++) {
        if (draft->parent[i] == cur_node) {
            children[n_ch++] = (uint8_t)i;
        }
    }
    if (n_ch == 0u) {
        *out_accepted_child = -1;
        *out_corr_tok       = st_sample_from_row(target_row, vocab, inputs_are_probs, temperature, rng);
        return false;
    }

    double max_l = 0.0, inv_t = 1.0, z = 1.0;
    if (!st_compute_softmax_norm(target_row, vocab, inputs_are_probs, temperature, &max_l, &inv_t, &z)) {
        *out_accepted_child = -1;
        *out_corr_tok       = st_row_argmax(target_row, vocab);
        return false;
    }

    /* Fast exact path A: deterministic point-mass proposals (Grammar / PLD / REST, 0 alloc!) */
    if (draft_q_rows == NULL) {
        int32_t rej_toks[Q4_SPEC_TURBO_MAX_DRAFT];
        uint32_t n_rej = 0u;
        double rem_mass = 1.0;

        for (uint32_t ci = 0u; ci < n_ch; ci++) {
            uint8_t idx = children[ci];
            int32_t tok = draft->tokens[idx];
            if (tok < 0 || (uint32_t)tok >= vocab) continue;

            double p_x = st_prob_at(target_row, (uint32_t)tok, inputs_are_probs, max_l, inv_t, z);
            double p_cur_x = (rem_mass > 0.0) ? (p_x / rem_mass) : 0.0;
            if (p_cur_x > 1.0) p_cur_x = 1.0;

            double u = q4_spec_turbo_rng_next_f64(rng);
            if (u < p_cur_x) {
                *out_accepted_child = (int8_t)idx;
                *out_corr_tok       = tok;
                return true;
            }
            rej_toks[n_rej++] = tok;
            rem_mass -= p_x;
            if (rem_mass < 0.0) rem_mass = 0.0;
        }

        /* All point-mass children rejected -> sample from exact residual excluding rej_toks */
        if (!(rem_mass > 0.0)) {
            *out_accepted_child = -1;
            *out_corr_tok       = st_sample_from_row(target_row, vocab, inputs_are_probs, temperature, rng);
            return false;
        }
        double target_u = q4_spec_turbo_rng_next_f64(rng) * rem_mass;
        double cum = 0.0;
        int32_t last_pos = -1;
        for (uint32_t i = 0u; i < vocab; i++) {
            bool is_rej = false;
            for (uint32_t r = 0u; r < n_rej; r++) {
                if (rej_toks[r] == (int32_t)i) { is_rej = true; break; }
            }
            if (is_rej) continue;
            double p = st_prob_at(target_row, i, inputs_are_probs, max_l, inv_t, z);
            if (p > 0.0) {
                last_pos = (int32_t)i;
                cum += p;
                if (target_u < cum) {
                    *out_accepted_child = -1;
                    *out_corr_tok       = (int32_t)i;
                    return false;
                }
            }
        }
        *out_accepted_child = -1;
        *out_corr_tok       = (last_pos >= 0)
                            ? last_pos
                            : st_sample_from_row(target_row, vocab, inputs_are_probs, temperature, rng);
        return false;
    }

    /* Fast exact path B: single child with full draft q(x) (0 alloc!) */
    if (n_ch == 1u) {
        uint8_t idx = children[0];
        int32_t tok = draft->tokens[idx];
        const float *q_row = draft_q_rows + (size_t)idx * (size_t)vocab;

        if (inputs_are_probs) {
            int32_t sampled = 0;
            bool acc = q4_spec_turbo_reject_sample_exact(target_row, q_row, vocab, tok, rng, &sampled);
            *out_accepted_child = acc ? (int8_t)idx : (int8_t)-1;
            *out_corr_tok       = sampled;
            return acc;
        }

        double q_sum = 0.0;
        for (uint32_t i = 0u; i < vocab; i++) {
            float qv = q_row[i];
            if (isfinite(qv) && qv > 0.0f) q_sum += (double)qv;
        }
        if (!(q_sum > 0.0) || !isfinite(q_sum)) {
            *out_accepted_child = -1;
            *out_corr_tok       = st_sample_from_row(target_row, vocab, false, temperature, rng);
            return false;
        }

        if (tok >= 0 && (uint32_t)tok < vocab) {
            double p_x = st_prob_at(target_row, (uint32_t)tok, false, max_l, inv_t, z);
            float qv   = q_row[(uint32_t)tok];
            double q_x = (isfinite(qv) && qv > 0.0f) ? ((double)qv / q_sum) : 0.0;
            if (q_x > 0.0 && q4_spec_turbo_rng_next_f64(rng) * q_x < p_x) {
                *out_accepted_child = (int8_t)idx;
                *out_corr_tok       = tok;
                return true;
            }
        }

        double z_res = 0.0;
        for (uint32_t i = 0u; i < vocab; i++) {
            double pi = st_prob_at(target_row, i, false, max_l, inv_t, z);
            float qv  = q_row[i];
            double qi = (isfinite(qv) && qv > 0.0f) ? ((double)qv / q_sum) : 0.0;
            if (pi > qi) z_res += (pi - qi);
        }
        if (!(z_res > 0.0)) {
            *out_accepted_child = -1;
            *out_corr_tok       = st_sample_from_row(target_row, vocab, false, temperature, rng);
            return false;
        }
        double target_u = q4_spec_turbo_rng_next_f64(rng) * z_res;
        double cum = 0.0;
        int32_t last_pos = -1;
        for (uint32_t i = 0u; i < vocab; i++) {
            double pi = st_prob_at(target_row, i, false, max_l, inv_t, z);
            float qv  = q_row[i];
            double qi = (isfinite(qv) && qv > 0.0f) ? ((double)qv / q_sum) : 0.0;
            if (pi > qi) {
                last_pos = (int32_t)i;
                cum += (pi - qi);
                if (target_u < cum) {
                    *out_accepted_child = -1;
                    *out_corr_tok       = (int32_t)i;
                    return false;
                }
            }
        }
        *out_accepted_child = -1;
        *out_corr_tok       = (last_pos >= 0)
                            ? last_pos
                            : st_sample_from_row(target_row, vocab, false, temperature, rng);
        return false;
    }

    /* Exact path C: multi-child tree with full draft distributions q_j(x) */
    double *p_cur = NULL;
    bool owned_p  = false;
    if (work_p != NULL && work_vocab >= vocab) {
        p_cur = work_p;
    } else {
        p_cur = (double *)malloc((size_t)vocab * sizeof(double));
        if (!p_cur) {
            *out_accepted_child = -1;
            *out_corr_tok       = st_sample_from_row(target_row, vocab, inputs_are_probs, temperature, rng);
            return false;
        }
        owned_p = true;
    }

    for (uint32_t i = 0u; i < vocab; i++) {
        p_cur[i] = st_prob_at(target_row, i, inputs_are_probs, max_l, inv_t, z);
    }

    for (uint32_t ci = 0u; ci < n_ch; ci++) {
        uint8_t idx = children[ci];
        int32_t tok = draft->tokens[idx];
        const float *q_row = draft_q_rows + (size_t)idx * (size_t)vocab;

        double q_sum = 0.0;
        for (uint32_t i = 0u; i < vocab; i++) {
            float qv = q_row[i];
            if (isfinite(qv) && qv > 0.0f) q_sum += (double)qv;
        }
        if (!(q_sum > 0.0) || !isfinite(q_sum)) continue;

        if (tok >= 0 && (uint32_t)tok < vocab) {
            double p_x = p_cur[(uint32_t)tok];
            float qv   = q_row[(uint32_t)tok];
            double q_x = (isfinite(qv) && qv > 0.0f) ? ((double)qv / q_sum) : 0.0;
            if (q_x > 0.0 && q4_spec_turbo_rng_next_f64(rng) * q_x < p_x) {
                if (owned_p) free(p_cur);
                *out_accepted_child = (int8_t)idx;
                *out_corr_tok       = tok;
                return true;
            }
        }

        /* Update residual p_cur <- norm(max(0, p_cur - q_j)) */
        double z_res = 0.0;
        for (uint32_t i = 0u; i < vocab; i++) {
            float qv  = q_row[i];
            double qi = (isfinite(qv) && qv > 0.0f) ? ((double)qv / q_sum) : 0.0;
            double d  = p_cur[i] - qi;
            p_cur[i]  = (d > 0.0) ? d : 0.0;
            z_res    += p_cur[i];
        }
        if (!(z_res > 0.0)) {
            if (owned_p) free(p_cur);
            *out_accepted_child = -1;
            *out_corr_tok       = st_sample_from_row(target_row, vocab, inputs_are_probs, temperature, rng);
            return false;
        }
        double inv_z = 1.0 / z_res;
        for (uint32_t i = 0u; i < vocab; i++) p_cur[i] *= inv_z;
    }

    /* Sample correction token from final residual p_cur */
    double target_u = q4_spec_turbo_rng_next_f64(rng);
    double cum = 0.0;
    int32_t last_pos = -1;
    for (uint32_t i = 0u; i < vocab; i++) {
        if (p_cur[i] > 0.0) {
            last_pos = (int32_t)i;
            cum += p_cur[i];
            if (target_u < cum) {
                last_pos = (int32_t)i;
                break;
            }
        }
    }
    if (owned_p) free(p_cur);
    *out_accepted_child = -1;
    *out_corr_tok       = (last_pos >= 0)
                        ? last_pos
                        : st_sample_from_row(target_row, vocab, inputs_are_probs, temperature, rng);
    return false;
}

int q4_spec_turbo_verify_exact(q4_spec_turbo_t *st,
                               const q4_spec_turbo_draft_t *draft,
                               const float *target_rows,
                               const float *draft_q_rows,
                               uint32_t vocab,
                               bool inputs_are_probs,
                               q4_spec_turbo_verify_mode_t mode,
                               float temperature,
                               float ufs_spill_pressure,
                               q4_spec_turbo_rng_t *rng,
                               q4_spec_turbo_verify_result_t *out_res) {
    if (!draft || !target_rows || vocab == 0u || !out_res) {
        return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    }
    if (!q4_spec_turbo_validate_draft(draft)) {
        return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    }
    if (mode == Q4_SPEC_TURBO_VERIFY_STOCHASTIC) {
        if (!rng) return Q4_SPEC_TURBO_ERR_INVALID_ARG;
        if (!inputs_are_probs && (!isfinite(temperature) || temperature <= 0.0f)) {
            return Q4_SPEC_TURBO_ERR_INVALID_ARG;
        }
    }

    memset(out_res, 0, sizeof(*out_res));
    out_res->win_path[0]  = 0u; /* Anchor node 0 */
    out_res->win_path_len = 1u;

    int8_t cur_node = -1; /* -1 = anchor (target row 0) */
    uint32_t n_acc  = 0u;
    bool took_fork  = false;
    int32_t final_tok = 0;
    bool reached_leaf = false;

    for (;;) {
        const size_t row_idx   = (cur_node < 0) ? 0u : ((size_t)cur_node + 1u);
        const float *t_row     = target_rows + row_idx * (size_t)vocab;

        /* Check if cur_node has any children */
        bool has_child = false;
        int8_t first_child = -1;
        for (uint32_t i = 0u; i < draft->n_draft; i++) {
            if (draft->parent[i] == cur_node) {
                has_child = true;
                if (first_child < 0) first_child = (int8_t)i;
                break;
            }
        }

        if (!has_child) {
            /* Leaf reached: draw exact +1 bonus token from leaf target row */
            reached_leaf = true;
            if (mode == Q4_SPEC_TURBO_VERIFY_GREEDY) {
                final_tok = st_row_argmax(t_row, vocab);
            } else {
                final_tok = st_sample_from_row(t_row, vocab, inputs_are_probs, temperature, rng);
            }
            break;
        }

        if (mode == Q4_SPEC_TURBO_VERIFY_GREEDY) {
            int32_t argm = st_row_argmax(t_row, vocab);
            int8_t matched_child = -1;
            for (uint32_t i = 0u; i < draft->n_draft; i++) {
                if (draft->parent[i] == cur_node && draft->tokens[i] == argm) {
                    matched_child = (int8_t)i;
                    break;
                }
            }
            if (matched_child >= 0) {
                if (matched_child != first_child) took_fork = true;
                out_res->emitted_tokens[n_acc] = argm;
                out_res->win_path[1u + n_acc]  = (uint8_t)(matched_child + 1);
                n_acc++;
                cur_node = matched_child;
            } else {
                final_tok = argm;
                break;
            }
        } else {
            int8_t acc_child = -1;
            int32_t corr_tok = 0;
            bool acc = st_verify_children_stochastic(
                draft, cur_node, t_row, draft_q_rows, vocab,
                inputs_are_probs, temperature,
                st ? st->verify_work_p : NULL,
                st ? st->verify_work_vocab : 0u,
                rng, &acc_child, &corr_tok);
            if (acc && acc_child >= 0) {
                if (acc_child != first_child) took_fork = true;
                out_res->emitted_tokens[n_acc] = corr_tok;
                out_res->win_path[1u + n_acc]  = (uint8_t)(acc_child + 1);
                n_acc++;
                cur_node = acc_child;
            } else {
                final_tok = corr_tok;
                break;
            }
        }
    }

    out_res->emitted_tokens[n_acc] = final_tok;
    out_res->n_accepted            = n_acc;
    out_res->n_emitted             = n_acc + 1u;
    out_res->win_path_len          = n_acc + 1u;
    out_res->bonus_or_corr_token   = final_tok;
    out_res->took_fork             = took_fork;
    out_res->all_accepted          = reached_leaf;

    /* Update live EWMA acceptance telemetry & dynamic K_dyn controller */
    if (st) {
        st->stat_verify_calls++;
        st->stat_total_drafted  += (uint64_t)draft->n_draft;
        st->stat_total_accepted += (uint64_t)n_acc;
        st->stat_total_emitted  += (uint64_t)out_res->n_emitted;
        if (mode == Q4_SPEC_TURBO_VERIFY_GREEDY) st->stat_greedy_verifies++;
        else st->stat_stochastic_verifies++;
        if (took_fork) st->stat_fork_accepts++;

        if (draft->n_draft > 0u) {
            float alpha = st->cfg.adapt.ewma_alpha;
            if (!isfinite(alpha) || alpha <= 0.0f || alpha > 1.0f) alpha = 0.25f;

            /* Normalize acceptance ratio against max tree depth (not total nodes) */
            uint32_t max_d = 1u;
            for (uint32_t i = 0u; i < draft->n_draft; i++) {
                if (draft->depth[i] > max_d) max_d = draft->depth[i];
            }
            float step_rate = (float)n_acc / (float)max_d;
            if (step_rate > 1.0f) step_rate = 1.0f;

            st->accept_ewma        = (1.0f - alpha) * st->accept_ewma + alpha * step_rate;
            st->mean_accepted_ewma = (1.0f - alpha) * st->mean_accepted_ewma + alpha * (float)n_acc;
            if (n_acc == 0u) st->consec_zero_accept++;
            else st->consec_zero_accept = 0u;

            st->current_k_dyn = q4_spec_turbo_compute_k_dyn(&st->cfg.adapt,
                                                            st->accept_ewma,
                                                            -1.0f,
                                                            ufs_spill_pressure,
                                                            st->consec_zero_accept);
        }
    }

    return Q4_SPEC_TURBO_OK;
}

void q4_spec_turbo_get_stats(const q4_spec_turbo_t *st, q4_spec_turbo_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!st) return;

    out->draft_calls              = st->stat_draft_calls;
    out->grammar_hits             = st->stat_grammar_hits;
    out->pld_hits                 = st->stat_pld_hits;
    out->hybrid_hits              = st->stat_hybrid_hits;
    out->neural_hits              = st->stat_neural_hits;
    out->empty_drafts             = st->stat_empty_drafts;
    out->zero_flop_tokens_drafted = st->stat_zero_flop_toks;
    out->neural_tokens_drafted    = st->stat_neural_toks;
    out->verify_calls             = st->stat_verify_calls;
    out->total_drafted            = st->stat_total_drafted;
    out->total_accepted           = st->stat_total_accepted;
    out->total_emitted            = st->stat_total_emitted;
    out->greedy_verifies          = st->stat_greedy_verifies;
    out->stochastic_verifies      = st->stat_stochastic_verifies;
    out->fork_accepts             = st->stat_fork_accepts;
    out->accept_ewma              = st->accept_ewma;
    out->mean_accepted_ewma       = st->mean_accepted_ewma;
    out->current_k_dyn            = st->current_k_dyn;
    out->consec_zero_accept       = st->consec_zero_accept;
    out->pld_mem_bytes            = st->pld ? q4_spec_turbo_pld_mem_bytes(st->pld) : 0u;
    if (st->radix) {
        q4_spec_turbo_radix_stats_t rs;
        q4_spec_turbo_radix_get_stats(st->radix, &rs);
        out->radix_mem_bytes = rs.alloc_bytes;
    }
    out->total_mem_bytes = sizeof(q4_spec_turbo_t)
                         + out->pld_mem_bytes
                         + (st->grammar ? sizeof(q4_spec_turbo_grammar_t) : 0u)
                         + out->radix_mem_bytes
                         + (size_t)st->verify_work_vocab * sizeof(double);
}
