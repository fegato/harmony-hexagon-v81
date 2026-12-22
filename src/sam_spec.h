/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * sam_spec.h - Native Online Token Suffix Automaton (SAM) for Zero-Draft-Model Speculation
 *
 * Exact online suffix automaton over token IDs with a rooted Link-Cut Tree maintaining
 * exact latest prior occurrence positions (`endpos`) in amortized O(log n) per token,
 * yielding O(1) draft extraction of the continuation following the latest prior match
 * of the longest repeated suffix (bounded capacity, zero-alloc reuse via reset()).
 *
 * Ideal when DFlash2 is not loaded (code editing, JSON tool-call schemas, Cookbook
 * .pptx/HTML output, multi-turn edits) with 0-ULP exact greedy parity via target verify!
 */
#ifndef Q4_SAM_SPEC_H
#define Q4_SAM_SPEC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_SAM_SPEC_DEFAULT_CAP  32768u
#define Q4_SAM_SPEC_MAX_CAP      (1u << 20) /* 1M tokens upper safety bound */

typedef struct q4_sam_spec q4_sam_spec_t;

/* Create a bounded-capacity online token Suffix Automaton (1..Q4_SAM_SPEC_MAX_CAP). */
q4_sam_spec_t *q4_sam_spec_create(uint32_t max_tokens);

/* Free all memory owned by `s`. */
void q4_sam_spec_destroy(q4_sam_spec_t *s);

/* Clear indexed history while retaining allocated buffers for zero-churn reuse. */
void q4_sam_spec_reset(q4_sam_spec_t *s);

/* Append committed tokens to the automaton.
 * Returns 0 on success, -1 if capacity would be exceeded (leaving state untouched)
 * or on invalid args / OOM (resetting safely to empty on OOM). */
int q4_sam_spec_extend(q4_sam_spec_t *s, const int32_t *tokens, size_t n_tokens);
int q4_sam_spec_extend_one(q4_sam_spec_t *s, int32_t token);

/* Copy up to `max_k` draft continuation tokens following the latest *prior*
 * occurrence of the longest repeated suffix (if match_len >= min_match_len).
 * Returns exact number of drafted tokens written to `out_drafts`. */
uint32_t q4_sam_spec_draft(const q4_sam_spec_t *s,
                           uint32_t min_match_len,
                           int32_t *out_drafts,
                           uint32_t max_k);

/* Introspection helpers */
uint32_t       q4_sam_spec_match_len(const q4_sam_spec_t *s);
uint32_t       q4_sam_spec_match_end(const q4_sam_spec_t *s);
size_t         q4_sam_spec_len(const q4_sam_spec_t *s);
uint32_t       q4_sam_spec_capacity(const q4_sam_spec_t *s);
const int32_t *q4_sam_spec_history(const q4_sam_spec_t *s);
size_t         q4_sam_spec_bytes(const q4_sam_spec_t *s);

/* Read-only automaton cursor for querying a frozen prior-turn SAM index without mutating states */
void     q4_sam_spec_match_reset(q4_sam_spec_t *s);
void     q4_sam_spec_match_advance(q4_sam_spec_t *s, int32_t token);
uint32_t q4_sam_spec_match_cursor_len(const q4_sam_spec_t *s);
uint32_t q4_sam_spec_match_cursor_draft(const q4_sam_spec_t *s,
                                        uint32_t min_match_len,
                                        int32_t *out_drafts,
                                        uint32_t max_k);

/* ============================================================================
 * #1689 D5 (chonk.cpp v2.0.0 MIT): Bounded 2-4 MiB Cross-Turn Session SAM
 *   - Maintains rotating bounded dual arenas (prior_idx + cur_idx) strictly
 *     capped to max_bytes (default 3 MiB, hard cap 4 MiB) for O(1) cross-turn
 *     copy-ahead on multi-turn edits, tool outputs, and iterative codegen.
 * ============================================================================ */
#define Q4_SAM_SESSION_MIN_BYTES (2u * 1024u * 1024u)
#define Q4_SAM_SESSION_DEF_BYTES (3u * 1024u * 1024u)
#define Q4_SAM_SESSION_MAX_BYTES (4u * 1024u * 1024u)

typedef struct q4_sam_session q4_sam_session_t;

typedef struct q4_sam_session_stats {
    size_t   max_bytes;
    size_t   alloc_bytes;
    uint32_t per_idx_cap_toks;
    uint32_t turn_count;
    size_t   prior_tokens;
    size_t   cur_tokens;
    uint64_t prior_hits;
    uint64_t cur_hits;
} q4_sam_session_stats_t;

q4_sam_session_t *q4_sam_session_create(size_t max_bytes);
void              q4_sam_session_destroy(q4_sam_session_t *sess);
void              q4_sam_session_begin_turn(q4_sam_session_t *sess);
int               q4_sam_session_extend_one(q4_sam_session_t *sess, int32_t token);
int               q4_sam_session_extend(q4_sam_session_t *sess, const int32_t *tokens, size_t n_tokens);
uint32_t          q4_sam_session_draft(q4_sam_session_t *sess,
                                       uint32_t min_match_len,
                                       int32_t *out_drafts,
                                       uint32_t max_k,
                                       uint32_t *out_match_len,
                                       bool *out_from_prior);
void              q4_sam_session_get_stats(const q4_sam_session_t *sess,
                                           q4_sam_session_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_SAM_SPEC_H */
