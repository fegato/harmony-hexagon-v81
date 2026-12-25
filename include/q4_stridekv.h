/* SPDX-License-Identifier: Apache-2.0 */
/*
 * q4_stridekv.h - Periodic Top-K Block Reuse & Cold KV Working-Set Cache
 *                 for Qwen4-35B-A3B 10L QSA Sparse Attention & 1M UFS Paging
 *
 * Clean-room C11 adaptation of StrideKV ("StrideKV: Accelerating Batched
 * Long-Context Decoding via Periodic Reuse of Retrieved KV Cache",
 * arXiv:2612.35527, Apache-2.0) and vLLM HiSparse QSA periodic reuse
 * (vllm#77427), hardened for Harmony's mobile Hexagon v81 + UFS 4.1 engine:
 *
 *   - Exact Qwen4-35B-A3B 10L QSA geometry: budget = 2,048 tokens, R = 4
 *     compressed indexer blocks (<= 512 historical blocks/layer, 256 B/blk
 *     BF16 indexer keys), 64-token UFS spill pages (16 x R=4 blocks), and
 *     K8V4_G64 / INT8_SYM / FP16 / BF16 planar KV layouts.
 *   - Default retrieve_stride == 1: 0 B working-set allocation, 0 copies,
 *     100% bit-identical pass-through to existing QSA + kv_spill paths.
 *   - retrieve_stride > 1 (recommended s = 2):
 *       * Global decode step clock (prefill steps never drift decode phase)
 *         + Cold-Start Snap-to-Grid admission across up to 16 concurrent
 *         request / agent slots.
 *       * Unconditional dense-window bypass (n_kv <= dense_exact_max = 2051).
 *       * Always-included sink blocks [0 .. sink_blocks-1], newly sealed +
 *         recent local R=4 blocks from the pinned hot ring, and exact open
 *         unfinished tail tokens.
 *       * Full DFlash2 K=1..8 linear & ancestor-closed Astra-Tree speculative
 *         verify / commit / 0-byte-diff rollback staging, token-lag cap
 *         (max_token_lag), and optional draft-collapse drift trigger.
 *       * Optional B=1 4-head indexer query-cosine drift guard (fail-closed
 *         on NaN/Inf/zero-norm queries).
 *       * Hot-ring eviction coherence (Q4_MB_FLAG_KV_EVICT invalidation +
 *         stale-page working-set purge) and fixed-budget planar cold-KV
 *         working-set cache servicing Q4_MB_FLAG_KV_FETCH with 0 UFS I/O on
 *         reuse steps and elastic RAM trim (< 1 ms).
 */
#ifndef Q4_STRIDEKV_H
#define Q4_STRIDEKV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Forward declarations to keep this header lightweight and collision-free. */
struct q4_kv_cache;
struct q4_kv_streamer;

/* =========================================================================
 * Architecture & Capacity Constants
 * ========================================================================= */

#define Q4_STRIDEKV_QSA_LAYERS           10u   /* Qwen4 trunk layers 3,7,...,39 */
#define Q4_STRIDEKV_MAX_LAYERS           16u   /* 10 trunk + 1 MTP + headroom */
#define Q4_STRIDEKV_BLOCK_RATIO          4u    /* R=4 QSA indexer block size */
#define Q4_STRIDEKV_PAGE_TOKS            64u   /* 16 x R=4 blocks per UFS spill page */
#define Q4_STRIDEKV_BLOCKS_PER_PAGE      (Q4_STRIDEKV_PAGE_TOKS / Q4_STRIDEKV_BLOCK_RATIO)
#define Q4_STRIDEKV_IDX_HEADS            4u    /* QSA indexer query heads */
#define Q4_STRIDEKV_IDX_DIM              128u  /* QSA indexer head dimension */
#define Q4_STRIDEKV_IDX_Q_FLOATS         (Q4_STRIDEKV_IDX_HEADS * Q4_STRIDEKV_IDX_DIM) /* 512 */
#define Q4_STRIDEKV_IDX_BLK_BYTES        256u  /* BF16 ix_pooled_bf16 bytes/block */
#define Q4_STRIDEKV_DEFAULT_BUDGET       2048u /* QSA top_k_tokens */
#define Q4_STRIDEKV_MAX_TOPK_BLOCKS      512u  /* 2048 / 4 */
#define Q4_STRIDEKV_MAX_SINK_BLOCKS      16u   /* <= 64 pinned sink tokens */
#define Q4_STRIDEKV_MAX_RECENT_BLOCKS    64u   /* <= 256 pinned recent tokens */
#define Q4_STRIDEKV_MAX_STRIDE           16u   /* Hard upper bound on retrieve_stride */
#define Q4_STRIDEKV_MAX_VERIFY_K         8u    /* DFlash2 K=1..8 linear & Astra-Tree */
#define Q4_STRIDEKV_MAX_REQS             16u   /* Concurrent agent / request slots */
#define Q4_STRIDEKV_MAX_ATTEND_BLOCKS    640u  /* 512 hist + 16 sink + 64 recent + stride tail */
#define Q4_STRIDEKV_MAX_ATTEND_CELLS     (Q4_STRIDEKV_MAX_ATTEND_BLOCKS * Q4_STRIDEKV_BLOCK_RATIO)
#define Q4_STRIDEKV_MAX_WS_BLKS_LAYER    1024u /* Max cached cold R=4 blocks per layer */

/* Exact lossless R=4 dense QSA ceiling matching dsp/qsa_attn.c qsa_dense_exact_max_nkv(). */
static inline uint32_t q4_stridekv_dense_exact_max_nkv(uint32_t budget_tokens) {
    uint32_t b = (budget_tokens > Q4_STRIDEKV_DEFAULT_BUDGET)
               ? Q4_STRIDEKV_DEFAULT_BUDGET : budget_tokens;
    return ((b >> 2u) << 2u) + 3u; /* 2051 for budget = 2048 */
}

/* =========================================================================
 * Configuration, Decisions, Roofline & Telemetry Types
 * ========================================================================= */

typedef enum q4_stridekv_action {
    Q4_STRIDEKV_ACT_DENSE_BYPASS = 0, /* n_kv <= dense_exact_max: exact dense QSA (0 idx cost) */
    Q4_STRIDEKV_ACT_RETRIEVE     = 1, /* Run QSA indexer top-K and refresh working set */
    Q4_STRIDEKV_ACT_REUSE        = 2  /* Skip indexer top-K; reuse frozen hist + sink + recent + tail */
} q4_stridekv_action_t;

typedef enum q4_stridekv_reason {
    Q4_STRIDEKV_REASON_DENSE_WINDOW      = 0,
    Q4_STRIDEKV_REASON_STRIDE_DISABLED   = 1,
    Q4_STRIDEKV_REASON_PERIODIC_RETRIEVE = 2,
    Q4_STRIDEKV_REASON_PERIODIC_REUSE    = 3,
    Q4_STRIDEKV_REASON_COLD_START        = 4,
    Q4_STRIDEKV_REASON_EVICT_INVALIDATED = 5,
    Q4_STRIDEKV_REASON_TOKEN_LAG_CAP     = 6,
    Q4_STRIDEKV_REASON_QUERY_DRIFT       = 7,
    Q4_STRIDEKV_REASON_NONFINITE_QUERY   = 8,
    Q4_STRIDEKV_REASON_SPEC_REJECT_DRIFT = 9,
    Q4_STRIDEKV_REASON_FORCE_INVALIDATED = 10
} q4_stridekv_reason_t;

typedef struct q4_stridekv_config {
    uint32_t retrieve_stride;            /* 1 = OFF (default, 0 B alloc); 2 = recommended; 1..16 */
    uint32_t n_layers;                   /* Default 10 (10 QSA; 11 with MTP blk.40) */
    uint32_t max_reqs;                   /* Default 1 (1..16 concurrent request/agent slots) */
    uint32_t topk_budget_tokens;         /* Default 2048 (multiple of 4, <= 2048) */
    uint32_t ring_cap_toks;              /* Hot-ring tokens (14336 on 16GB, 4096 on 8GB, 0=unpaged) */
    uint32_t verify_runway_toks;         /* Default 64 (reserved for non-mutating verify) */
    uint32_t gather_cap_blocks;          /* Default 4096 (Shared Gather Arena R=4 block cap) */
    uint32_t max_verify_k;               /* Default 8 (DFlash2 K=1..8) */
    uint32_t sink_blocks;                /* Default 1 (pinned sink R=4 blocks [0..sink_blocks-1]) */
    uint32_t recent_blocks;              /* Default 4 (pinned recent full R=4 blocks before tail) */
    uint32_t max_token_lag;              /* 0 = auto (max(stride*2, max_verify_k), <=16); caps DFlash2 lag */
    float    drift_cos_thresh;           /* 0.0f = pure periodic; (0,1] = B=1 query cosine drift guard */
    bool     drift_on_spec_reject;       /* Default true: force retrieve if K>=4 accepts <=1 token */
    uint32_t kv_format;                  /* Q4_KV_FMT_K8V4_G64 (3) / INT8_SYM (1) / FP16 (0) / BF16 (2) */
    uint32_t ws_cache_blocks_per_layer;  /* 0 = auto (0 at stride=1; 512 at stride>1); 0..1024 */
    uint64_t ws_cache_max_bytes;         /* Optional hard RAM cap in bytes (0 = no extra cap) */
    bool     enable_ws_cache_at_stride1; /* Default false (guarantees 0 B RAM when stride==1) */
} q4_stridekv_config_t;

typedef struct q4_stridekv_decision {
    q4_stridekv_action_t action;
    q4_stridekv_reason_t reason;
    uint64_t             global_step;
    uint32_t             token_lag;
    uint32_t             n_cached_hist_blocks;
    float                query_cosine;   /* 1.0f if unchecked; [-1,1] if checked; 0.0f if invalid */
} q4_stridekv_decision_t;

typedef struct q4_stridekv_stats {
    uint32_t retrieve_stride;
    uint32_t n_layers;
    uint32_t max_reqs;
    uint32_t ws_cap_blocks_per_layer;
    uint64_t ws_ram_bytes;               /* Live allocated RAM for cold KV working-set cache */
    uint64_t global_decode_step;
    uint64_t dense_bypass_steps;
    uint64_t retrieve_steps;
    uint64_t reuse_steps;
    uint64_t cold_start_retrieves;
    uint64_t eviction_invalidations;
    uint64_t token_lag_forced_retrieves;
    uint64_t drift_forced_retrieves;
    uint64_t nonfinite_query_retrieves;
    uint64_t spec_reject_forced_retrieves;
    uint64_t spec_verify_commits;
    uint64_t spec_verify_rollbacks;
    uint64_t indexer_blocks_scored;
    uint64_t indexer_blocks_skipped;
    uint64_t indexer_bytes_saved;        /* Exact BF16 indexer scan bytes avoided (256 B/blk) */
    uint64_t ws_block_hits;              /* Cold R=4 KV blocks served from RAM (0 UFS I/O!) */
    uint64_t ws_block_misses;            /* Cold R=4 KV blocks fetched from UFS / kv_spill */
    uint64_t ufs_bytes_read;             /* Actual UFS disk bytes read via kv_spill */
    uint64_t ufs_bytes_saved;            /* Exact 4 KiB-aligned UFS disk bytes avoided via WS hits */
    uint64_t trim_calls;
    uint64_t trim_bytes_reclaimed;
} q4_stridekv_stats_t;

typedef struct q4_stridekv_roofline {
    uint32_t ctx_len;
    uint32_t ring_cap_toks;
    uint32_t retrieve_stride;
    uint32_t n_qsa_layers;
    uint32_t block_disk_bytes;           /* 4096 B (K8V4) / 8192 B (INT8/FP16) */
    double   cold_fraction;              /* Fraction of context evicted below hot ring */
    uint64_t baseline_idx_bytes_per_tok; /* 10L BF16 indexer scan bytes/tok at stride=1 */
    uint64_t stride_idx_bytes_per_tok;   /* Average indexer scan bytes/tok at retrieve_stride */
    uint64_t baseline_ufs_bytes_per_tok; /* Expected cold 4 KiB UFS bytes/tok at stride=1 */
    uint64_t stride_ufs_bytes_per_tok;   /* Average cold UFS bytes/tok at retrieve_stride */
    uint64_t full_ws_ram_bytes;          /* 10L x 512 R=4 blocks RAM working-set cost */
    double   idx_savings_pct;            /* Exact % indexer scan reduction */
    double   ufs_savings_pct;            /* Exact % cold UFS read reduction */
} q4_stridekv_roofline_t;

typedef struct q4_stridekv q4_stridekv_t;

/* =========================================================================
 * Lifecycle & Configuration
 * ========================================================================= */

void q4_stridekv_config_default(q4_stridekv_config_t *cfg);

/* Device-RAM-tier preset (8 GB / 12 GB / 16 GB+):
 *   - total_ram_mb < 10000 (8 GB):  ring=4096,  ws_max=8 MiB  (<=256 blks/L K8V4)
 *   - total_ram_mb < 14500 (12 GB): ring=8192,  ws_max=16 MiB (<=512 blks/L K8V4)
 *   - total_ram_mb >= 14500 (16GB): ring=14336, ws_max=16 MiB (<=512 blks/L K8V4)
 * When retrieve_stride <= 1, ws_cache_blocks_per_layer = 0 (strict 0 B overhead). */
void q4_stridekv_config_for_ram_tier(q4_stridekv_config_t *cfg,
                                     uint32_t total_ram_mb,
                                     uint32_t retrieve_stride);

/* Fail-closed config validation. Returns 0 if valid, -1 on any invariant violation. */
int q4_stridekv_validate_config(const q4_stridekv_config_t *cfg);

q4_stridekv_t *q4_stridekv_create(const q4_stridekv_config_t *cfg);
void           q4_stridekv_destroy(q4_stridekv_t *skv);

/* Reset all requests, layers, decode clock, and cold working-set cache (epoch++). */
void q4_stridekv_reset(q4_stridekv_t *skv);

/* Reset a single request / agent slot (completion, preemption, or agent switch). */
void q4_stridekv_reset_req(q4_stridekv_t *skv, uint32_t req_id);

/* Rewind / Q4PC prefix-restore invalidation: invalidates any layer snapshot past
 * new_seq_len and purges working-set cache entries with block start >= new_seq_len. */
void q4_stridekv_invalidate_from(q4_stridekv_t *skv, uint32_t req_id, uint32_t new_seq_len);

/* =========================================================================
 * Decode Step Clock & Speculative Verify / Commit / Rollback (DFlash2 K=1..8)
 * ========================================================================= */

/* Open a standard (non-speculative) prefill or decode step.
 * Pure prefill steps (is_prefill=true) never advance global_decode_step. */
int q4_stridekv_begin_decode_step(q4_stridekv_t *skv,
                                  bool is_prefill,
                                  bool *out_is_global_reuse);

/* Complete a standard step; advances global_decode_step iff !is_prefill && committed_tokens > 0. */
int q4_stridekv_end_decode_step(q4_stridekv_t *skv, uint32_t committed_tokens);

/* Open a non-mutating speculative verify step (Q4_STEP_FLAG_VERIFY_NOMUT, K=1..8).
 * Any retrieve snapshots recorded during verify are staged in pending buffers and
 * never clobber committed state until q4_stridekv_verify_commit(n_keep > 0). */
int q4_stridekv_verify_begin(q4_stridekv_t *skv,
                             uint32_t req_id,
                             uint32_t pos_start,
                             uint32_t batch_k,
                             bool *out_is_global_reuse);

/* Commit (n_keep > 0) or roll back (n_keep == 0) an active speculative verify step.
 * win_path_opt may be NULL for linear verify, or winning tree node indices [0..n_keep-1]. */
int q4_stridekv_verify_commit(q4_stridekv_t *skv,
                              uint32_t req_id,
                              uint32_t n_keep,
                              uint32_t total_k,
                              const uint8_t *win_path_opt);

/* =========================================================================
 * Per-Layer Decision, Retrieve Snapshot & Exact Reuse Materialization
 * ========================================================================= */

/* Decide DENSE_BYPASS / RETRIEVE / REUSE for (req_id, layer) at [pos_start .. pos_start+batch_k-1].
 * qi_4x128_opt may be NULL (skips cosine check if drift_cos_thresh == 0; forces RETRIEVE if > 0). */
int q4_stridekv_decide_layer(q4_stridekv_t *skv,
                             uint32_t req_id,
                             uint32_t layer,
                             uint32_t pos_start,
                             uint32_t batch_k,
                             const float *qi_4x128_opt,
                             q4_stridekv_decision_t *out);

/* Snapshot historical top-K R=4 blocks (< seq_len >> 2) after a RETRIEVE step.
 * Blocks are deduplicated & sorted strictly ascending; blocks >= (seq_len >> 2) are ignored. */
int q4_stridekv_record_retrieve(q4_stridekv_t *skv,
                                uint32_t req_id,
                                uint32_t layer,
                                uint32_t seq_len,
                                const uint32_t *hist_blocks,
                                uint32_t n_hist_blocks,
                                const float *qi_4x128_opt);

/* Materialize strictly-ascending, deduplicated full R=4 blocks for a REUSE step at seq_len:
 *   Union( sink[0..sink_blocks), cached_hist, recent/newly-sealed [recent_start..visible_cur) )
 * Sets *out_tail_toks = seq_len & 3u (open unfinished tail block visible_cur). */
int q4_stridekv_materialize_reuse_blocks(const q4_stridekv_t *skv,
                                         uint32_t req_id,
                                         uint32_t layer,
                                         uint32_t seq_len,
                                         uint32_t *out_blocks,
                                         uint32_t max_blocks,
                                         uint32_t *out_n_blocks,
                                         uint32_t *out_tail_toks);

/* Materialize strictly-ascending token cell IDs (0..pos) for a single-token REUSE step. */
int q4_stridekv_materialize_reuse_cells(const q4_stridekv_t *skv,
                                        uint32_t req_id,
                                        uint32_t layer,
                                        uint32_t pos,
                                        uint32_t *out_cells,
                                        uint32_t max_cells,
                                        uint32_t *out_n_cells);

/* Materialize strictly-ascending token cell IDs for query q_idx (0..batch_k-1) inside a
 * DFlash2 K=1..8 verify step (linear when tree_attn_mask_opt == NULL, or ancestor-closed
 * Astra-Tree when tree_attn_mask_opt != NULL). Prefix cells are strictly < pos_start;
 * verify suffix cells obey exact causal / ancestor-closed tree bitmasks. */
int q4_stridekv_materialize_verify_cells(const q4_stridekv_t *skv,
                                         uint32_t req_id,
                                         uint32_t layer,
                                         uint32_t pos_start,
                                         uint32_t batch_k,
                                         const uint8_t *tree_attn_mask_opt,
                                         uint32_t q_idx,
                                         uint32_t *out_cells,
                                         uint32_t max_cells,
                                         uint32_t *out_n_cells);

/* =========================================================================
 * 1M UFS KV Paging Integration (Q4_MB_FLAG_KV_EVICT / KV_FETCH) & Streamer
 * ========================================================================= */

/* Notify StrideKV that hot-ring page(s) up to new_evicted_pages have been evicted to UFS.
 * Purges any stale working-set cache blocks for the overwritten page(s) and invalidates
 * any request snapshot whose hot-ring assumption was invalidated by ring advance. */
void q4_stridekv_notify_ring_evict(q4_stridekv_t *skv,
                                   uint32_t layer,
                                   uint32_t new_evicted_pages);

/* Service a cold R=4 block gather for Q4_MB_FLAG_KV_FETCH using the fixed-budget planar
 * RAM working-set cache, delegating only true misses to q4_kv_gather_blocks_planar().
 * Never holds skv's internal mutex across blocking UFS I/O! */
int q4_stridekv_serve_cold_fetch(q4_stridekv_t *skv,
                                 struct q4_kv_cache *kv,
                                 uint32_t layer,
                                 const uint32_t *blk_ids,
                                 uint32_t n_blocks,
                                 void *out_k,
                                 void *out_v,
                                 void *out_s,
                                 uint32_t *out_hits,
                                 uint64_t *out_ufs_read_bytes);

/* Bridge frozen working-set blocks W_{t-1}[q] to q4_kv_streamer_hint_gdn_layer()
 * on lead GDN layer L = 4*q (0, 4, 8, ..., 36) for 3:1 GDN:QSA async overlap!
 * Returns 1 if an async prefetch was launched, 0 if skipped/not ready, -1 on error. */
int q4_stridekv_prefetch_gdn_hint(const q4_stridekv_t *skv,
                                  struct q4_kv_streamer *ks,
                                  uint32_t req_id,
                                  uint32_t trunk_layer,
                                  uint32_t n_kv_tokens);

/* Elastic RAM trim: clears working-set cache entries and releases/advises backing RAM.
 * Safe under memory pressure; cache re-allocates lazily on next cold fetch if needed. */
uint64_t q4_stridekv_elastic_trim(q4_stridekv_t *skv, bool release_buffers);

void q4_stridekv_get_stats(const q4_stridekv_t *skv, q4_stridekv_stats_t *out);

/* Exact zero-guessing analytical roofline savings estimator for Qwen4 QSA paging. */
void q4_stridekv_estimate_savings(uint32_t ctx_len,
                                  uint32_t ring_cap_toks,
                                  uint32_t kv_format,
                                  uint32_t n_qsa_layers,
                                  uint32_t budget_tokens,
                                  uint32_t retrieve_stride,
                                  q4_stridekv_roofline_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_STRIDEKV_H */
