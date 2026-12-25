/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * q4_allotrope_kv.h - Page-Wise Mixed-Precision KV Cache & Composable Attention
 *
 * Clean-room C11 implementation inspired by:
 *   - Allotrope (arXiv:2612.14202 §5.1-§5.3): Policy Abstraction (formats,
 *     per-page format assignment A(b,g)=f, monotonic precision DAG, observe/
 *     convert lifecycle), Unified Slab Sizing W(S) (Eq. 2-3), and Composable
 *     Mixed-Attention Wrapper with exact Cascade online-softmax LSE merge (Eq. 4).
 *   - vLLM PR #75099 (ROCM_MIXED_KV): Single-budget capacity planning
 *     (backing + bounded native sidecar + VPT map + workspace), permanent
 *     compressed backing with write-through native sidecar, O(1) zero-copy
 *     demotion, and fair multi-request round-robin sidecar sharing.
 *
 * Tailored specifically to Harmony's Qwen4-35B-A3B 10L QSA geometry
 * (2 KV heads, 16 Q heads, head_dim=256, RoPE[0..63]/NoPE[64..255], R=4 sparse
 * block gather, centered K8V4_G64 = 800 B/tok/L, Q8 = 1,056 B/tok/L,
 * FP16 = 2,048 B/tok/L) while resolving the key gaps in both vLLM #75099 and
 * Harmony's single-agent EG-B9 ring:
 *   1. Attention-sink page pinning (BOS + system prompt pages retained at
 *      native FP16/Q8 precision alongside rolling recent pages).
 *   2. Multi-agent fair round-robin sidecar sharing (B >= 1 concurrent lanes).
 *   3. Zero-malloc fixed-budget runtime pool (all backing, native sidecar,
 *      VPT, free stacks, and undo metadata allocated once at create()).
 *   4. Transactional DFlash2 / Astra-Tree speculative rollback & token remap
 *      with 0-byte-diff restoration and zero native-slot leaks.
 *   5. Fail-closed IEEE CRC32 prefix-snapshot serialization ("Q4AL") compatible
 *      with Q4PC / Q4KS workflows.
 */

#ifndef Q4_ALLOTROPE_KV_H
#define Q4_ALLOTROPE_KV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Canonical Geometry & Limits (Qwen4-35B-A3B 10L QSA Defaults)
 * ========================================================================= */

#define Q4_ALLOTROPE_QSA_LAYERS        10u   /* blk.3,7,11,15,19,23,27,31,35,39 */
#define Q4_ALLOTROPE_MAX_LAYERS        64u
#define Q4_ALLOTROPE_KV_HEADS          2u    /* Qwen4 QSA KV heads */
#define Q4_ALLOTROPE_Q_HEADS           16u   /* Qwen4 QSA Q heads (GQA 8:1) */
#define Q4_ALLOTROPE_MAX_KV_HEADS      16u
#define Q4_ALLOTROPE_HEAD_DIM          256u  /* RoPE[0..63] + NoPE[64..255] */
#define Q4_ALLOTROPE_MAX_HEAD_DIM      512u
#define Q4_ALLOTROPE_GROUP_SIZE        64u   /* Exact RoPE/NoPE g=64 boundary */
#define Q4_ALLOTROPE_DEFAULT_PAGE_TOKS 16u   /* 4x QSA R=4 blocks (also supports 4..64) */
#define Q4_ALLOTROPE_MAX_PAGE_TOKS     64u   /* Matches src/kv_spill.c 64-tok spill page */
#define Q4_ALLOTROPE_MAX_SEQS          16u   /* Supports multi-agent pools (1..16 lanes) */
#define Q4_ALLOTROPE_MAX_SPEC_K        16u   /* DFlash2 K=8 / Astra-Tree / MTP runway */
#define Q4_ALLOTROPE_INVALID_SLOT      (-1)
#define Q4_ALLOTROPE_NULL_BLOCK        0u    /* Logical block 0 reserved as null block */

#define Q4_ALLOTROPE_SNAP_MAGIC        0x4C413451u /* "Q4AL" LE */
#define Q4_ALLOTROPE_SNAP_VER          1u

/* =========================================================================
 * Allotrope §5.1 Format Abstraction & Precision DAG
 * ========================================================================= */

typedef enum q4_allotrope_fmt {
    Q4_ALLO_FMT_FP16     = 0, /* Native IEEE-754 FP16 K & V (2,048 B/tok/L @ 2x256, rank 3) */
    Q4_ALLO_FMT_INT8_SYM = 1, /* Harmony INT8_SYM g=64 K & V + FP16 scales (1,056 B/tok/L, rank 2) */
    Q4_ALLO_FMT_K8V4_G64 = 2, /* Harmony K8V4_G64 + kv_v_center (800 B/tok/L, rank 1 — default) */
    Q4_ALLO_FMT_K4V4_G64 = 3, /* Opt-in extreme K4V4_G64 mid-riser (544 B/tok/L, rank 0) */
    Q4_ALLO_FMT_COUNT    = 4
} q4_allotrope_fmt_t;

/* Per-logical-block VPT status flags */
#define Q4_ALLO_PAGE_IN_USE          (1u << 0)
#define Q4_ALLO_PAGE_UNWRITTEN       (1u << 1)
#define Q4_ALLO_PAGE_SINK_PINNED     (1u << 2)
#define Q4_ALLO_PAGE_SPEC_TENTATIVE  (1u << 3)
#define Q4_ALLO_PAGE_ATTN_HOT        (1u << 4)

/* =========================================================================
 * Capacity Planning (vLLM #75099 MixedKVCapacity + Allotrope §5.2 Eq. 2-3)
 * ========================================================================= */

typedef struct q4_allotrope_budget_plan {
    uint32_t num_logical_pages;     /* Total logical pages incl. null block 0 (>= 2) */
    uint32_t usable_logical_pages;  /* num_logical_pages - 1 */
    uint32_t max_logical_tokens;    /* usable_logical_pages * page_tokens */
    uint32_t num_native_slots;      /* Fixed native high-precision sidecar pages */
    uint32_t page_tokens;           /* Tokens per logical page (multiple of 4, <= 64) */
    uint64_t backing_page_bytes;    /* Exact bytes/page across all n_layers in backing_fmt */
    uint64_t native_page_bytes;     /* Exact bytes/page across all n_layers in native_fmt */
    uint64_t packed_bytes;          /* num_logical_pages * backing_page_bytes */
    uint64_t native_bytes;          /* num_native_slots * native_page_bytes */
    uint64_t metadata_bytes;        /* VPT + int32 native_slot_by_block + free stacks */
    uint64_t workspace_bytes;       /* Reserved attention / restore scratch */
    uint64_t packed_padding_bytes;  /* Alignment padding charged to budget */
    uint64_t total_bytes;           /* Sum of all components (strictly <= budget_bytes) */
    double   capacity_gain_vs_fp16; /* usable_tokens / pure_fp16_usable_tokens_in_budget */
} q4_allotrope_budget_plan_t;

typedef struct q4_allotrope_policy_cfg {
    uint32_t sink_pages_per_seq;       /* Initial pages pinned in native sidecar (e.g. 2 = 32 tok) */
    uint32_t recent_tokens_per_seq;    /* Rolling recency window in tokens (e.g. 128..512) */
    uint32_t attn_hot_pages_per_seq;   /* Extra attention-scored native pages to retain (0 = off) */
    uint32_t spec_runway_slots;        /* Reserved free native slots for DFlash2 verify (default 1) */
    bool     fair_interleave;          /* Round-robin interleave across concurrent sequences */
} q4_allotrope_policy_cfg_t;

typedef struct q4_allotrope_config {
    uint32_t                  n_layers;          /* Default Q4_ALLOTROPE_QSA_LAYERS (10) */
    uint32_t                  kv_heads;          /* Default Q4_ALLOTROPE_KV_HEADS (2) */
    uint32_t                  head_dim;          /* Default Q4_ALLOTROPE_HEAD_DIM (256) */
    uint32_t                  page_tokens;       /* Default Q4_ALLOTROPE_DEFAULT_PAGE_TOKS (16) */
    uint32_t                  max_seqs;          /* Default 4 (1..Q4_ALLOTROPE_MAX_SEQS) */
    q4_allotrope_fmt_t        backing_fmt;       /* Default Q4_ALLO_FMT_K8V4_G64 */
    q4_allotrope_fmt_t        native_fmt;        /* Default Q4_ALLO_FMT_FP16 */
    uint32_t                  num_native_slots;  /* Fixed sidecar pages (0 = backing-only) */
    uint64_t                  budget_bytes;      /* Strict byte cap (0 = size from max_logical_pages) */
    uint32_t                  max_logical_pages; /* Used only when budget_bytes == 0 (incl. null block) */
    uint64_t                  workspace_bytes;   /* Reserved workspace bytes charged to budget */
    uint32_t                  packed_alignment;  /* Backing alignment (power of 2, default 4096) */
    q4_allotrope_policy_cfg_t policy;
} q4_allotrope_config_t;

typedef struct q4_allotrope_vpt_entry {
    uint8_t  fmt;           /* Active format (native_fmt if native_slot >= 0 else backing_fmt) */
    uint8_t  flags;         /* Q4_ALLO_PAGE_* bitmask */
    uint16_t seq_id;        /* Owning sequence slot (0..max_seqs-1) */
    uint32_t seq_page_idx;  /* Logical page index within owning sequence */
    uint32_t epoch;         /* Monotonic generation counter (invalidates stale refs) */
    int32_t  native_slot;   /* -1 = compressed backing only; >= 0 = native sidecar index */
    float    attn_score;    /* Observed attention importance signal (Allotrope observe()) */
} q4_allotrope_vpt_entry_t;

typedef struct q4_allotrope_stats {
    uint32_t num_logical_pages;
    uint32_t used_logical_pages;
    uint32_t num_native_slots;
    uint32_t used_native_slots;
    uint32_t sink_pinned_pages;
    uint32_t active_seqs;
    uint64_t arena_bytes;           /* Exact single-pool bytes allocated */
    uint64_t total_writes;
    uint64_t native_write_throughs;
    uint64_t native_admissions;
    uint64_t native_demotions;      /* O(1) zero-copy native -> backing demotions */
    uint64_t spec_begins;
    uint64_t spec_commits;
    uint64_t spec_rollbacks;
    uint64_t attn_native_tokens;
    uint64_t attn_backing_tokens;
} q4_allotrope_stats_t;

typedef struct q4_allotrope_attn_stats {
    uint32_t total_tokens;
    uint32_t native_tokens;
    uint32_t backing_tokens;
    double   native_ratio;
} q4_allotrope_attn_stats_t;

typedef struct q4_allotrope_kv q4_allotrope_kv_t;

/* =========================================================================
 * Format, Budget & Slab Helpers (Pure, Zero-Alloc)
 * ========================================================================= */

const char *q4_allotrope_fmt_name(q4_allotrope_fmt_t fmt);

/* Precision rank (higher = higher fidelity): FP16(3) > INT8(2) > K8V4(1) > K4V4(0). */
uint32_t q4_allotrope_fmt_precision_rank(q4_allotrope_fmt_t fmt);

/* Returns true iff src_fmt -> dst_fmt is legal along Allotrope's one-way precision DAG. */
bool q4_allotrope_dag_can_convert(q4_allotrope_fmt_t src_fmt, q4_allotrope_fmt_t dst_fmt);

/* Exact per-token per-layer byte strides (K, V, Scales). Returns 0 on success, -1 invalid. */
int q4_allotrope_fmt_strides(q4_allotrope_fmt_t fmt,
                             uint32_t kv_heads,
                             uint32_t head_dim,
                             uint32_t *out_k_bpt,
                             uint32_t *out_v_bpt,
                             uint32_t *out_s_bpt);

uint32_t q4_allotrope_fmt_bytes_per_tok_layer(q4_allotrope_fmt_t fmt,
                                              uint32_t kv_heads,
                                              uint32_t head_dim);

uint64_t q4_allotrope_fmt_page_bytes(q4_allotrope_fmt_t fmt,
                                     uint32_t n_layers,
                                     uint32_t page_tokens,
                                     uint32_t kv_heads,
                                     uint32_t head_dim);

/* Single-budget planner charging backing + native sidecar + VPT map + workspace
 * + alignment padding to budget_bytes (vLLM #75099 MixedKVCapacity.from_budget).
 * Returns 0 on success, -1 on invalid inputs or insufficient budget. */
int q4_allotrope_plan_budget(uint64_t budget_bytes,
                             uint32_t n_layers,
                             uint32_t page_tokens,
                             uint32_t kv_heads,
                             uint32_t head_dim,
                             q4_allotrope_fmt_t backing_fmt,
                             q4_allotrope_fmt_t native_fmt,
                             uint32_t num_native_slots,
                             uint64_t workspace_bytes,
                             uint32_t packed_alignment,
                             q4_allotrope_budget_plan_t *out_plan);

/* Allotrope §5.2 Eq. (2)-(3) offline optimal slab size selector S* minimizing:
 *   W(S) = (M mod S) + floor(M / S) * max_f(S mod P_f) + (|F| - 1) * S
 * Returns optimal slab size S* (0 on invalid input) and writes W(S*) to out_waste_bytes. */
uint64_t q4_allotrope_select_slab_size(uint64_t pool_bytes,
                                       const uint64_t *page_sizes,
                                       uint32_t n_formats,
                                       uint64_t align_bytes,
                                       uint64_t *out_waste_bytes);

/* Populate Harmony 10L QSA default config (K8V4_G64 backing + FP16 sidecar,
 * page_tokens=16, sink=2 pages [32 tok], recent=128 tok, spec_runway=1). */
void q4_allotrope_config_default(q4_allotrope_config_t *cfg);

/* =========================================================================
 * Pool Lifecycle & Optional Per-Channel V-Center Calibration
 * ========================================================================= */

q4_allotrope_kv_t *q4_allotrope_kv_create(const q4_allotrope_config_t *cfg);
void               q4_allotrope_kv_destroy(q4_allotrope_kv_t *kv);
void               q4_allotrope_kv_reset(q4_allotrope_kv_t *kv);

/* Set optional per-channel V-center[kv_heads * head_dim] for a QSA layer
 * (exact 1:1 match to Harmony Q4_TID_KV_V_CENTER in dsp/qsa_attn.c). */
int q4_allotrope_kv_set_v_center(q4_allotrope_kv_t *kv,
                                 uint32_t layer,
                                 const float *v_center);

/* =========================================================================
 * Sequence Management & Policy Observe/Convert Primitives
 * ========================================================================= */

int      q4_allotrope_kv_seq_alloc(q4_allotrope_kv_t *kv, uint32_t *out_seq_id);
int      q4_allotrope_kv_seq_free(q4_allotrope_kv_t *kv, uint32_t seq_id);
uint32_t q4_allotrope_kv_seq_len(const q4_allotrope_kv_t *kv, uint32_t seq_id);
uint32_t q4_allotrope_kv_seq_page_count(const q4_allotrope_kv_t *kv, uint32_t seq_id);

/* Return logical block ID for (seq_id, seq_page_idx), or Q4_ALLOTROPE_NULL_BLOCK if OOB. */
uint32_t q4_allotrope_kv_seq_block_id(const q4_allotrope_kv_t *kv,
                                      uint32_t seq_id,
                                      uint32_t seq_page_idx);

/* Inspect flat int32_t native_slot_by_block[num_logical_pages] table (read-only). */
const int32_t *q4_allotrope_kv_native_slot_table(const q4_allotrope_kv_t *kv,
                                                 uint32_t *out_num_blocks);

/* Inspect VPT entry for logical block bid. Returns 0 on success, -1 if OOB. */
int q4_allotrope_kv_get_vpt(const q4_allotrope_kv_t *kv,
                            uint32_t block_id,
                            q4_allotrope_vpt_entry_t *out_entry);

/* Allotrope §5.1 observe(): feed per-page attention importance scores for seq_id. */
int q4_allotrope_kv_observe_attn(q4_allotrope_kv_t *kv,
                                 uint32_t seq_id,
                                 const float *page_scores,
                                 uint32_t n_pages);

/* Allotrope §5.1 convert(): explicitly demote a logical block along the one-way
 * precision DAG from native sidecar to compressed backing (O(1), 0-copy).
 * Returns 0 on success (no-op if already backing), -1 on invalid arg or illegal promotion. */
int q4_allotrope_kv_convert_block(q4_allotrope_kv_t *kv,
                                  uint32_t block_id,
                                  q4_allotrope_fmt_t target_fmt);

/* Step-boundary policy rebalance across all active sequences (fair round-robin
 * retention of sink pages + rolling recent pages + top attention-scored native pages).
 * Returns number of demotions performed. */
uint32_t q4_allotrope_kv_policy_rebalance(q4_allotrope_kv_t *kv);

/* =========================================================================
 * Zero-Malloc Token Write / Read & Composable Mixed-Precision GQA Attention
 * ========================================================================= */

/* Write one token's K[kv_heads * head_dim] and V[kv_heads * head_dim] at (seq_id, layer, pos).
 * Always writes permanent compressed backing; writes through to native sidecar iff the
 * logical page holds a native slot (automatically admitting fresh sink/recent pages). */
int q4_allotrope_kv_write_token(q4_allotrope_kv_t *kv,
                                uint32_t seq_id,
                                uint32_t layer,
                                uint32_t pos,
                                const float *k_f32,
                                const float *v_f32);

/* Read one KV head kh (0..kv_heads-1) of token (seq_id, layer, pos) into k_out[head_dim],
 * v_out[head_dim]. Transparently reads native sidecar if resident, else compressed backing.
 * Sets *out_used_native (optional) to true iff served from native sidecar. */
int q4_allotrope_kv_read_token_head(const q4_allotrope_kv_t *kv,
                                    uint32_t seq_id,
                                    uint32_t layer,
                                    uint32_t pos,
                                    uint32_t kh,
                                    float *k_out,
                                    float *v_out,
                                    bool *out_used_native);

/* Read directly from permanent compressed backing (for A/B parity & snapshot checks). */
int q4_allotrope_kv_read_backing_head(const q4_allotrope_kv_t *kv,
                                      uint32_t seq_id,
                                      uint32_t layer,
                                      uint32_t pos,
                                      uint32_t kh,
                                      float *k_out,
                                      float *v_out);

/* Allotrope §5.3 Composable Mixed-Attention Wrapper (Eq. 4 Cascade LSE Merge):
 * Evaluates GQA attention for query q_f32[q_heads * head_dim] against either:
 *   - Dense visible prefix [0 .. seq_len - 1] (when sel_positions == NULL), OR
 *   - QSA sparse R=4 selected positions sel_positions[0 .. n_sel - 1].
 * Partitions visible tokens into native-sidecar vs compressed-backing subsets,
 * runs online softmax on each partition, and merges (O_f, lse_f) via exact
 * Cascade LSE rescaling. Zero heap allocations. */
int q4_allotrope_kv_attend_gqa(q4_allotrope_kv_t *kv,
                               uint32_t seq_id,
                               uint32_t layer,
                               const float *q_f32,
                               const uint32_t *sel_positions,
                               uint32_t n_sel,
                               uint32_t q_heads,
                               float attn_scale,
                               float *out_f32,
                               q4_allotrope_attn_stats_t *out_attn_stats);

/* =========================================================================
 * DFlash2 / Astra-Tree Transactional Speculative Rollback & Token Remap
 * ========================================================================= */

/* Begin a speculative verification transaction on seq_id (0 malloc).
 * Protects committed native slots against eviction until commit/rollback. */
int q4_allotrope_kv_begin_spec(q4_allotrope_kv_t *kv, uint32_t seq_id);

/* Commit the first n_keep speculative tokens beyond spec_base_seq_len and
 * release any excess tentative pages/native slots. */
int q4_allotrope_kv_commit_spec(q4_allotrope_kv_t *kv, uint32_t seq_id, uint32_t n_keep);

/* Roll back all speculative writes since begin_spec() (0-byte-diff state restore,
 * 0 leaked logical blocks, 0 leaked native slots). */
int q4_allotrope_kv_rollback_spec(q4_allotrope_kv_t *kv, uint32_t seq_id);

/* Rewind seq_id to new_seq_len <= current seq_len (frees trailing pages/native slots). */
int q4_allotrope_kv_rewind(q4_allotrope_kv_t *kv, uint32_t seq_id, uint32_t new_seq_len);

/* Remap/copy one token src_pos -> dst_pos across all layers (Astra-Tree path compaction). */
int q4_allotrope_kv_remap_token(q4_allotrope_kv_t *kv,
                                uint32_t seq_id,
                                uint32_t dst_pos,
                                uint32_t src_pos);

/* =========================================================================
 * Fail-Closed CRC32 Prefix Snapshot Serialization ("Q4AL")
 * ========================================================================= */

uint32_t q4_allotrope_crc32(const void *data, size_t len);

/* Compute exact serialized byte size for seq_id (returns 0 if invalid/empty). */
size_t q4_allotrope_kv_snapshot_size(const q4_allotrope_kv_t *kv,
                                     uint32_t seq_id,
                                     bool include_native);

/* Serialize seq_id into caller buffer with IEEE 802.3 header & payload CRC32. */
int q4_allotrope_kv_snapshot_save(const q4_allotrope_kv_t *kv,
                                  uint32_t seq_id,
                                  bool include_native,
                                  uint8_t *out_buf,
                                  size_t out_cap,
                                  size_t *out_written);

/* Fail-closed deserialize snapshot into seq_id (verifies magic, version, header CRC32,
 * geometry, exact payload length, and payload CRC32 BEFORE modifying seq_id!). */
int q4_allotrope_kv_snapshot_load(q4_allotrope_kv_t *kv,
                                  uint32_t seq_id,
                                  const uint8_t *buf,
                                  size_t buf_len);

/* =========================================================================
 * Telemetry & Exact Budget Inspection
 * ========================================================================= */

void q4_allotrope_kv_get_stats(const q4_allotrope_kv_t *kv, q4_allotrope_stats_t *out);
void q4_allotrope_kv_get_plan(const q4_allotrope_kv_t *kv, q4_allotrope_budget_plan_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_ALLOTROPE_KV_H */
