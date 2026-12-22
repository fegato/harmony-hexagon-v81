/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * sam_spec.c - Native Online Token Suffix Automaton (SAM) with Link-Cut Tree Endpos
 */
#include "sam_spec.h"

#include <stdlib.h>
#include <string.h>

#define SAM_ROOT_STATE 1u /* 0 is sentinel null for states, edges, and LCT links */

typedef struct sam_state {
    uint32_t len;
    uint32_t link;
    uint32_t edge;
    uint32_t child[2]; /* LCT auxiliary tree children */
    uint32_t parent;   /* LCT auxiliary tree parent or path-parent */
    uint32_t latest;   /* 1-based latest end position in tokens[]; 0 = none */
    uint32_t pending;  /* Lazy assignment tag for LCT subtree */
} sam_state_t;

typedef struct sam_edge {
    uint32_t token;
    uint32_t to;
    uint32_t next;
} sam_edge_t;

typedef struct sam_ht_slot {
    uint64_t key; /* ((uint64_t)from << 32) | (uint32_t)token; 0 = empty (from >= 1) */
    uint32_t val; /* 1-based edge index */
} sam_ht_slot_t;

struct q4_sam_spec {
    uint32_t       max_tokens;
    int32_t       *tokens;
    uint32_t       tok_len;
    uint32_t       tok_cap;

    sam_state_t   *states;
    uint32_t       state_len;
    uint32_t       state_cap;

    sam_edge_t    *edges;
    uint32_t       edge_len;
    uint32_t       edge_cap;

    sam_ht_slot_t *ht;
    uint32_t       ht_cap;  /* power of two */
    uint32_t       ht_used;

    uint32_t       last;
    uint32_t       match_len;
    uint32_t       match_end;
    /* #1689 D5: Read-only match cursor for querying frozen prior-turn SAM without mutating states */
    uint32_t       match_cur_state;
    uint32_t       match_cur_len;
    uint32_t       match_cur_end;
};

static inline uint64_t sam_make_key(uint32_t from, uint32_t tok) {
    return ((uint64_t)from << 32) | (uint64_t)tok;
}

static inline uint32_t sam_hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (uint32_t)x;
}

static bool sam_ht_grow(q4_sam_spec_t *s, uint32_t min_cap) {
    uint32_t ncap = s->ht_cap ? (s->ht_cap * 2u) : 128u;
    while (ncap < min_cap) {
        if (ncap > (1u << 28)) return false;
        ncap *= 2u;
    }
    sam_ht_slot_t *nht = (sam_ht_slot_t *)calloc(ncap, sizeof(sam_ht_slot_t));
    if (!nht) return false;
    const uint32_t mask = ncap - 1u;
    for (uint32_t i = 0u; i < s->ht_cap; i++) {
        if (s->ht[i].key == 0ULL) continue;
        uint32_t idx = sam_hash64(s->ht[i].key) & mask;
        while (nht[idx].key != 0ULL) idx = (idx + 1u) & mask;
        nht[idx] = s->ht[i];
    }
    free(s->ht);
    s->ht     = nht;
    s->ht_cap = ncap;
    return true;
}

static uint32_t sam_ht_get(const q4_sam_spec_t *s, uint32_t from, uint32_t tok) {
    if (!s->ht || s->ht_cap == 0u) return 0u;
    const uint64_t k    = sam_make_key(from, tok);
    const uint32_t mask = s->ht_cap - 1u;
    uint32_t idx        = sam_hash64(k) & mask;
    while (s->ht[idx].key != 0ULL) {
        if (s->ht[idx].key == k) return s->ht[idx].val;
        idx = (idx + 1u) & mask;
    }
    return 0u;
}

static bool sam_ht_put(q4_sam_spec_t *s, uint32_t from, uint32_t tok, uint32_t edge_id) {
    /* Maintain <= 65% load factor for fast O(1) linear probing */
    if (s->ht_cap == 0u || (uint64_t)(s->ht_used + 1u) * 10ULL >= (uint64_t)s->ht_cap * 6ULL) {
        if (!sam_ht_grow(s, s->ht_cap ? (s->ht_cap * 2u) : 128u)) return false;
    }
    const uint64_t k    = sam_make_key(from, tok);
    const uint32_t mask = s->ht_cap - 1u;
    uint32_t idx        = sam_hash64(k) & mask;
    while (s->ht[idx].key != 0ULL) {
        if (s->ht[idx].key == k) {
            s->ht[idx].val = edge_id;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    s->ht[idx].key = k;
    s->ht[idx].val = edge_id;
    s->ht_used++;
    return true;
}

static bool sam_ensure_state(q4_sam_spec_t *s, uint32_t need) {
    if (need <= s->state_cap) return true;
    uint32_t ncap = s->state_cap ? s->state_cap : 64u;
    while (ncap < need) ncap *= 2u;
    sam_state_t *ns = (sam_state_t *)realloc(s->states, (size_t)ncap * sizeof(sam_state_t));
    if (!ns) return false;
    s->states    = ns;
    s->state_cap = ncap;
    return true;
}

static bool sam_ensure_edge(q4_sam_spec_t *s, uint32_t need) {
    if (need <= s->edge_cap) return true;
    uint32_t ncap = s->edge_cap ? s->edge_cap : 128u;
    while (ncap < need) ncap *= 2u;
    sam_edge_t *ne = (sam_edge_t *)realloc(s->edges, (size_t)ncap * sizeof(sam_edge_t));
    if (!ne) return false;
    s->edges    = ne;
    s->edge_cap = ncap;
    return true;
}

static bool sam_ensure_tok(q4_sam_spec_t *s, uint32_t need) {
    if (need <= s->tok_cap) return true;
    uint32_t ncap = s->tok_cap ? s->tok_cap : 64u;
    while (ncap < need) {
        if (ncap >= s->max_tokens) { ncap = s->max_tokens; break; }
        ncap *= 2u;
    }
    if (ncap < need) ncap = need;
    int32_t *nt = (int32_t *)realloc(s->tokens, (size_t)ncap * sizeof(int32_t));
    if (!nt) return false;
    s->tokens  = nt;
    s->tok_cap = ncap;
    return true;
}

static uint32_t sam_add_state(q4_sam_spec_t *s, uint32_t len, uint32_t link, uint32_t latest) {
    if (!sam_ensure_state(s, s->state_len + 1u)) return 0u;
    const uint32_t id = s->state_len++;
    sam_state_t *st   = &s->states[id];
    memset(st, 0, sizeof(*st));
    st->len    = len;
    st->link   = link;
    st->parent = link;
    st->latest = latest;
    return id;
}

static bool sam_add_edge(q4_sam_spec_t *s, uint32_t from, uint32_t tok, uint32_t to) {
    if (!sam_ensure_edge(s, s->edge_len + 1u)) return false;
    const uint32_t id = s->edge_len++;
    s->edges[id].token    = tok;
    s->edges[id].to       = to;
    s->edges[id].next     = s->states[from].edge;
    if (!sam_ht_put(s, from, tok, id)) return false;
    s->states[from].edge = id;
    return true;
}

/* ---- Rooted Link-Cut Tree for amortized O(log n) suffix-link path assignment ---- */
static inline void lct_apply(sam_state_t *st, uint32_t x, uint32_t pos) {
    if (x != 0u) {
        st[x].latest  = pos;
        st[x].pending = pos;
    }
}

static inline void lct_push(sam_state_t *st, uint32_t x) {
    const uint32_t pend = st[x].pending;
    if (pend != 0u) {
        lct_apply(st, st[x].child[0], pend);
        lct_apply(st, st[x].child[1], pend);
        st[x].pending = 0u;
    }
}

static inline bool lct_is_aux_root(const sam_state_t *st, uint32_t x) {
    const uint32_t p = st[x].parent;
    return p == 0u || (st[p].child[0] != x && st[p].child[1] != x);
}

static void lct_rotate(sam_state_t *st, uint32_t x) {
    const uint32_t p     = st[x].parent;
    const uint32_t g     = st[p].parent;
    const uint32_t side  = (st[p].child[1] == x) ? 1u : 0u;
    const uint32_t inner = st[x].child[1u - side];
    if (!lct_is_aux_root(st, p)) {
        st[g].child[(st[g].child[1] == p) ? 1u : 0u] = x;
    }
    st[x].parent          = g;
    st[x].child[1u - side] = p;
    st[p].parent          = x;
    st[p].child[side]     = inner;
    if (inner != 0u) st[inner].parent = p;
}

static void lct_splay(sam_state_t *st, uint32_t x) {
    while (!lct_is_aux_root(st, x)) {
        const uint32_t p = st[x].parent;
        if (!lct_is_aux_root(st, p)) {
            const uint32_t g = st[p].parent;
            lct_push(st, g);
            lct_push(st, p);
            lct_push(st, x);
            const bool zigzig = ((st[g].child[0] == p) == (st[p].child[0] == x));
            lct_rotate(st, zigzig ? p : x);
        } else {
            lct_push(st, p);
            lct_push(st, x);
        }
        lct_rotate(st, x);
    }
    lct_push(st, x);
}

static void lct_expose(sam_state_t *st, uint32_t x) {
    uint32_t below = 0u;
    uint32_t y     = x;
    while (y != 0u) {
        lct_splay(st, y);
        st[y].child[1] = below;
        below          = y;
        y              = st[y].parent;
    }
    lct_splay(st, x);
}

q4_sam_spec_t *q4_sam_spec_create(uint32_t max_tokens) {
    if (max_tokens == 0u || max_tokens > Q4_SAM_SPEC_MAX_CAP) return NULL;
    q4_sam_spec_t *s = (q4_sam_spec_t *)calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->max_tokens = max_tokens;
    if (!sam_ensure_state(s, 64u) || !sam_ensure_edge(s, 128u) ||
        !sam_ensure_tok(s, (max_tokens < 64u) ? max_tokens : 64u) ||
        !sam_ht_grow(s, 128u)) {
        q4_sam_spec_destroy(s);
        return NULL;
    }
    q4_sam_spec_reset(s);
    return s;
}

void q4_sam_spec_destroy(q4_sam_spec_t *s) {
    if (!s) return;
    free(s->tokens);
    free(s->states);
    free(s->edges);
    free(s->ht);
    free(s);
}

void q4_sam_spec_reset(q4_sam_spec_t *s) {
    if (!s) return;
    s->tok_len   = 0u;
    s->state_len = 2u; /* [0] = null, [1] = root */
    memset(&s->states[0], 0, 2u * sizeof(sam_state_t));
    s->edge_len  = 1u; /* [0] = null */
    if (s->ht && s->ht_cap > 0u) {
        memset(s->ht, 0, (size_t)s->ht_cap * sizeof(sam_ht_slot_t));
    }
    s->ht_used   = 0u;
    s->last            = SAM_ROOT_STATE;
    s->match_len       = 0u;
    s->match_end       = 0u;
    s->match_cur_state = SAM_ROOT_STATE;
    s->match_cur_len   = 0u;
    s->match_cur_end   = 0u;
}

static bool sam_extend_one_internal(q4_sam_spec_t *s, int32_t token_i32) {
    const uint32_t tok = (uint32_t)token_i32;
    if (!sam_ensure_tok(s, s->tok_len + 1u)) return false;
    s->tokens[s->tok_len++] = token_i32;
    const uint32_t end = s->tok_len; /* 1-based end position */

    const uint32_t cur = sam_add_state(s, end, SAM_ROOT_STATE, end);
    if (cur == 0u) return false;

    uint32_t p      = s->last;
    uint32_t suffix = SAM_ROOT_STATE;
    while (p != 0u) {
        const uint32_t eid = sam_ht_get(s, p, tok);
        if (eid != 0u) {
            const uint32_t q   = s->edges[eid].to;
            const uint32_t len = s->states[p].len + 1u;
            if (len == s->states[q].len) {
                suffix = q;
            } else {
                lct_expose(s->states, q);
                const uint32_t q_link   = s->states[q].link;
                const uint32_t q_latest = s->states[q].latest;
                const uint32_t clone    = sam_add_state(s, len, q_link, q_latest);
                if (clone == 0u) return false;
                uint32_t ce = s->states[q].edge;
                while (ce != 0u) {
                    const uint32_t etok = s->edges[ce].token;
                    const uint32_t eto  = s->edges[ce].to;
                    const uint32_t enxt = s->edges[ce].next;
                    if (!sam_add_edge(s, clone, etok, eto)) return false;
                    ce = enxt;
                }
                while (p != 0u) {
                    const uint32_t redir = sam_ht_get(s, p, tok);
                    if (redir == 0u || s->edges[redir].to != q) break;
                    s->edges[redir].to = clone;
                    p = s->states[p].link;
                }
                /* Cut q's old suffix-link parent in LCT and re-attach to clone */
                sam_state_t *st = s->states;
                if (st[q].child[0] != 0u) {
                    st[st[q].child[0]].parent = 0u;
                    st[q].child[0] = 0u;
                }
                st[q].link   = clone;
                st[q].parent = clone;
                suffix       = clone;
            }
            break;
        }
        if (!sam_add_edge(s, p, tok, cur)) return false;
        p = s->states[p].link;
    }

    sam_state_t *st = s->states;
    if (suffix == SAM_ROOT_STATE) {
        s->match_len = 0u;
        s->match_end = 0u;
    } else {
        lct_expose(st, suffix);
        s->match_len = st[suffix].len;
        s->match_end = st[suffix].latest;
        lct_apply(st, suffix, end);
    }
    st[cur].link   = suffix;
    st[cur].parent = suffix;
    s->last        = cur;
    return true;
}

int q4_sam_spec_extend(q4_sam_spec_t *s, const int32_t *tokens, size_t n_tokens) {
    if (!s) return -1;
    if (n_tokens == 0u) return 0;
    if (!tokens) return -1;
    if (n_tokens > (size_t)(s->max_tokens - s->tok_len)) return -1;
    for (size_t i = 0u; i < n_tokens; i++) {
        if (!sam_extend_one_internal(s, tokens[i])) {
            q4_sam_spec_reset(s);
            return -1;
        }
    }
    return 0;
}

int q4_sam_spec_extend_one(q4_sam_spec_t *s, int32_t token) {
    return q4_sam_spec_extend(s, &token, 1u);
}

uint32_t q4_sam_spec_draft(const q4_sam_spec_t *s,
                           uint32_t min_match_len,
                           int32_t *out_drafts,
                           uint32_t max_k) {
    if (!s || !out_drafts || max_k == 0u) return 0u;
    if (s->match_end == 0u || s->match_len < min_match_len) return 0u;
    if (s->match_end >= s->tok_len) return 0u;
    const uint32_t avail = s->tok_len - s->match_end;
    const uint32_t count = (avail < max_k) ? avail : max_k;
    memcpy(out_drafts, s->tokens + s->match_end, (size_t)count * sizeof(int32_t));
    return count;
}

uint32_t q4_sam_spec_match_len(const q4_sam_spec_t *s) { return s ? s->match_len : 0u; }
uint32_t q4_sam_spec_match_end(const q4_sam_spec_t *s) { return s ? s->match_end : 0u; }
size_t   q4_sam_spec_len(const q4_sam_spec_t *s)       { return s ? (size_t)s->tok_len : 0u; }
uint32_t q4_sam_spec_capacity(const q4_sam_spec_t *s)  { return s ? s->max_tokens : 0u; }
const int32_t *q4_sam_spec_history(const q4_sam_spec_t *s) { return s ? s->tokens : NULL; }

size_t q4_sam_spec_bytes(const q4_sam_spec_t *s) {
    if (!s) return 0u;
    return sizeof(*s)
         + (size_t)s->tok_cap   * sizeof(int32_t)
         + (size_t)s->state_cap * sizeof(sam_state_t)
         + (size_t)s->edge_cap  * sizeof(sam_edge_t)
         + (size_t)s->ht_cap    * sizeof(sam_ht_slot_t);
}

void q4_sam_spec_match_reset(q4_sam_spec_t *s) {
    if (!s) return;
    s->match_cur_state = SAM_ROOT_STATE;
    s->match_cur_len   = 0u;
    s->match_cur_end   = 0u;
}

void q4_sam_spec_match_advance(q4_sam_spec_t *s, int32_t token) {
    if (!s || s->tok_len == 0u || s->state_len <= SAM_ROOT_STATE) return;
    const uint32_t tok = (uint32_t)token;
    uint32_t st  = s->match_cur_state ? s->match_cur_state : SAM_ROOT_STATE;
    uint32_t len = s->match_cur_len;
    if (st >= s->state_len) {
        st  = SAM_ROOT_STATE;
        len = 0u;
    }
    while (st != SAM_ROOT_STATE && sam_ht_get(s, st, tok) == 0u) {
        st  = s->states[st].link;
        if (st == 0u) st = SAM_ROOT_STATE;
        len = s->states[st].len;
    }
    const uint32_t eid = sam_ht_get(s, st, tok);
    if (eid != 0u) {
        st = s->edges[eid].to;
        len++;
        lct_expose(s->states, st);
        s->match_cur_state = st;
        s->match_cur_len   = len;
        s->match_cur_end   = s->states[st].latest;
    } else {
        s->match_cur_state = SAM_ROOT_STATE;
        s->match_cur_len   = 0u;
        s->match_cur_end   = 0u;
    }
}

uint32_t q4_sam_spec_match_cursor_len(const q4_sam_spec_t *s) {
    return s ? s->match_cur_len : 0u;
}

uint32_t q4_sam_spec_match_cursor_draft(const q4_sam_spec_t *s,
                                        uint32_t min_match_len,
                                        int32_t *out_drafts,
                                        uint32_t max_k) {
    if (!s || !out_drafts || max_k == 0u) return 0u;
    if (s->match_cur_end == 0u || s->match_cur_len < min_match_len) return 0u;
    if (s->match_cur_end >= s->tok_len) return 0u;
    const uint32_t avail = s->tok_len - s->match_cur_end;
    const uint32_t count = (avail < max_k) ? avail : max_k;
    memcpy(out_drafts, s->tokens + s->match_cur_end, (size_t)count * sizeof(int32_t));
    return count;
}

/* ============================================================================
 * #1689 D5 (chonk.cpp v2.0.0 MIT): Bounded 2-4 MiB Cross-Turn Session SAM
 * ============================================================================ */
struct q4_sam_session {
    q4_sam_spec_t *prior_idx;
    q4_sam_spec_t *cur_idx;
    size_t         max_bytes;
    uint32_t       per_idx_cap_toks;
    uint32_t       turn_count;
    uint64_t       prior_hits;
    uint64_t       cur_hits;
};

static uint32_t sam_next_pow2_min(uint32_t v, uint32_t min_pow2) {
    uint32_t p = min_pow2;
    while (p < v && p < (1u << 28)) p <<= 1u;
    return p;
}

static size_t sam_worst_case_index_bytes(uint32_t cap_toks) {
    /* Exact worst-case power-of-2 allocation bound for a SAM holding cap_toks tokens:
     *   states <= 2*N + 2, edges <= 3*N + 1, ht load <= 60% (grow when (used+1)*10 >= cap*6). */
    const uint32_t max_st  = 2u * cap_toks + 2u;
    const uint32_t max_ed  = 3u * cap_toks + 2u;
    const uint32_t st_cap  = sam_next_pow2_min(max_st, 64u);
    const uint32_t ed_cap  = sam_next_pow2_min(max_ed, 128u);
    uint32_t ht_cap        = 128u;
    while ((uint64_t)(max_ed + 1u) * 10ULL >= (uint64_t)ht_cap * 6ULL && ht_cap < (1u << 28)) {
        ht_cap <<= 1u;
    }
    return sizeof(struct q4_sam_spec)
         + (size_t)cap_toks * sizeof(int32_t)
         + (size_t)st_cap   * sizeof(sam_state_t)
         + (size_t)ed_cap   * sizeof(sam_edge_t)
         + (size_t)ht_cap   * sizeof(sam_ht_slot_t);
}

static uint32_t sam_session_cap_for_budget(size_t max_bytes) {
    uint32_t lo = 64u;
    uint32_t hi = 16384u;
    uint32_t best = 64u;
    while (lo <= hi) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        size_t worst = sizeof(struct q4_sam_session) + 2u * sam_worst_case_index_bytes(mid);
        if (worst <= max_bytes) {
            best = mid;
            lo   = mid + 1u;
        } else {
            if (mid == 0u) break;
            hi = mid - 1u;
        }
    }
    return best;
}

q4_sam_session_t *q4_sam_session_create(size_t max_bytes) {
    if (max_bytes == 0u) max_bytes = Q4_SAM_SESSION_DEF_BYTES;
    if (max_bytes < Q4_SAM_SESSION_MIN_BYTES) max_bytes = Q4_SAM_SESSION_MIN_BYTES;
    if (max_bytes > Q4_SAM_SESSION_MAX_BYTES) max_bytes = Q4_SAM_SESSION_MAX_BYTES;

    const uint32_t per_cap = sam_session_cap_for_budget(max_bytes);
    q4_sam_session_t *sess = (q4_sam_session_t *)calloc(1, sizeof(*sess));
    if (!sess) return NULL;
    sess->prior_idx = q4_sam_spec_create(per_cap);
    sess->cur_idx   = q4_sam_spec_create(per_cap);
    if (!sess->prior_idx || !sess->cur_idx) {
        q4_sam_session_destroy(sess);
        return NULL;
    }
    sess->max_bytes        = max_bytes;
    sess->per_idx_cap_toks = per_cap;
    sess->turn_count       = 0u;
    return sess;
}

void q4_sam_session_destroy(q4_sam_session_t *sess) {
    if (!sess) return;
    q4_sam_spec_destroy(sess->prior_idx);
    q4_sam_spec_destroy(sess->cur_idx);
    free(sess);
}

void q4_sam_session_begin_turn(q4_sam_session_t *sess) {
    if (!sess) return;
    if (sess->cur_idx && q4_sam_spec_len(sess->cur_idx) > 0u) {
        q4_sam_spec_t *tmp = sess->prior_idx;
        sess->prior_idx    = sess->cur_idx;
        sess->cur_idx      = tmp;
        q4_sam_spec_reset(sess->cur_idx);
    }
    if (sess->prior_idx) q4_sam_spec_match_reset(sess->prior_idx);
    sess->turn_count++;
}

int q4_sam_session_extend_one(q4_sam_session_t *sess, int32_t token) {
    if (!sess || !sess->cur_idx) return -1;
    /* Rotate bounded dual arenas seamlessly if cur_idx reaches its strict per-index cap */
    if (q4_sam_spec_len(sess->cur_idx) >= sess->per_idx_cap_toks) {
        q4_sam_spec_t *tmp = sess->prior_idx;
        sess->prior_idx    = sess->cur_idx;
        sess->cur_idx      = tmp;
        q4_sam_spec_reset(sess->cur_idx);
        q4_sam_spec_match_reset(sess->prior_idx);
    }
    if (sess->prior_idx && q4_sam_spec_len(sess->prior_idx) > 0u) {
        q4_sam_spec_match_advance(sess->prior_idx, token);
    }
    return q4_sam_spec_extend_one(sess->cur_idx, token);
}

int q4_sam_session_extend(q4_sam_session_t *sess, const int32_t *tokens, size_t n_tokens) {
    if (!sess) return -1;
    if (n_tokens == 0u) return 0;
    if (!tokens) return -1;
    for (size_t i = 0u; i < n_tokens; i++) {
        if (q4_sam_session_extend_one(sess, tokens[i]) != 0) return -1;
    }
    return 0;
}

uint32_t q4_sam_session_draft(q4_sam_session_t *sess,
                              uint32_t min_match_len,
                              int32_t *out_drafts,
                              uint32_t max_k,
                              uint32_t *out_match_len,
                              bool *out_from_prior) {
    if (out_match_len)  *out_match_len  = 0u;
    if (out_from_prior) *out_from_prior = false;
    if (!sess || !out_drafts || max_k == 0u) return 0u;

    int32_t  cur_buf[32], prior_buf[32];
    const uint32_t k_lim = (max_k <= 32u) ? max_k : 32u;
    uint32_t cur_n   = 0u;
    uint32_t cur_ml  = 0u;
    uint32_t pri_n   = 0u;
    uint32_t pri_ml  = 0u;

    if (sess->cur_idx) {
        cur_ml = q4_sam_spec_match_len(sess->cur_idx);
        if (cur_ml >= min_match_len) {
            cur_n = q4_sam_spec_draft(sess->cur_idx, min_match_len, cur_buf, k_lim);
        }
    }
    if (sess->prior_idx) {
        pri_ml = q4_sam_spec_match_cursor_len(sess->prior_idx);
        if (pri_ml >= min_match_len) {
            pri_n = q4_sam_spec_match_cursor_draft(sess->prior_idx, min_match_len, prior_buf, k_lim);
        }
    }

    if (cur_n == 0u && pri_n == 0u) return 0u;
    /* Prefer longer suffix match; tie-break in favor of cur_idx (recency), else prior_idx */
    const bool use_prior = (pri_n > 0u) && (cur_n == 0u || pri_ml > cur_ml);
    if (use_prior) {
        memcpy(out_drafts, prior_buf, (size_t)pri_n * sizeof(int32_t));
        if (out_match_len)  *out_match_len  = pri_ml;
        if (out_from_prior) *out_from_prior = true;
        sess->prior_hits++;
        return pri_n;
    }
    memcpy(out_drafts, cur_buf, (size_t)cur_n * sizeof(int32_t));
    if (out_match_len)  *out_match_len  = cur_ml;
    if (out_from_prior) *out_from_prior = false;
    sess->cur_hits++;
    return cur_n;
}

void q4_sam_session_get_stats(const q4_sam_session_t *sess,
                              q4_sam_session_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!sess) return;
    out->max_bytes        = sess->max_bytes;
    out->alloc_bytes      = sizeof(*sess)
                          + q4_sam_spec_bytes(sess->prior_idx)
                          + q4_sam_spec_bytes(sess->cur_idx);
    out->per_idx_cap_toks = sess->per_idx_cap_toks;
    out->turn_count       = sess->turn_count;
    out->prior_tokens     = q4_sam_spec_len(sess->prior_idx);
    out->cur_tokens       = q4_sam_spec_len(sess->cur_idx);
    out->prior_hits       = sess->prior_hits;
    out->cur_hits         = sess->cur_hits;
}
