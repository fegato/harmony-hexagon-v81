/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * q4_salient_kv.h - Pure-Forward O(1) Salient-Hippocampus QSA KV Engine,
 *                   Regime-3 Ambient Noise Gate, Decoupled 144 B Whole-Symbol
 *                   Bloom SPILL Router, and Incremental O(delta) Diff Engine
 *
 * 100% clean-room ISO C11, zero external dependencies, zero backpropagation.
 * Designed for Harmony V8 on 8 GB / 12 GB / 16 GB Snapdragon mobile devices
 * running Qwen4-35B-A3B (30L GDN recurrent state + 10L QSA sparse attention,
 * 2 KV heads, head_dim=256, K8V4_G64 backing + Allotrope FP16 sink/recent):
 *
 *   1. Regime-3 Ambient Noise Gate (q4_skv_noise_gate_scan):
 *      Sliding-window Shannon H0 + pure-C11 LZ77 compressibility estimator
 *      clamped via min(lz_bpb, H0) so short tails/small blocks never false-shed,
 *      paired with a 16/64-byte flanking prefix-sum guard and sustained
 *      hex/base64/minified-hash flood detector (0 NPU cycles, < 5 ms for 64 KiB).
 *
 *   2. Bilingual EN+AR+Code Intrinsic + Window-Integral Salient Span Selector
 *      (q4_skv_select_spans):
 *      Combines optional free GDN value-prediction residual ||delta_t||_2,
 *      optional QSA attention/entropy signals, document self-information,
 *      EN+AR+Code structural anchors, and O(L) prefix-sum macro/micro window
 *      integrals with NMS and clause/block boundary merging, strictly capped
 *      at O(1) active tokens (default 2,048 -> <= 18.77 MiB QSA KV across
 *      4k..128k contexts, 0 B R=4 indexer RAM via dense bypass).
 *
 *   3. Decoupled 144 B (1,152-bit) Whole-Symbol Bloom SPILL + >50% Saturation
 *      Fuse (q4_skv_query_spill):
 *      Kirsch-Mitzenmacher k=4 double hashing (SipHash-2-4 + FNV-1a/SplitMix64)
 *      over normalized EN+AR+Code whole symbols (>= 3 bytes), decoupling:
 *        - Q4_SKV_ROUTE_FAST_O1         (served directly from O(1) KV register)
 *        - Q4_SKV_ROUTE_TARGETED_FETCH  (exact [byte_start, byte_end) spill fetch)
 *        - Q4_SKV_ROUTE_GLOBAL_ESCALATE (fail-closed ONLY on >50% saturation or
 *                                        spill-directory overflow; 0 silent drops)
 *
 *   4. Incremental O(delta) Diff Engine (q4_skv_apply_diff):
 *      Re-scans ONLY the dirty edit window + flanking overlap via a compact
 *      block index, updates salient spans and Bloom/spill metadata cleanly,
 *      and reports exact dirty token ranges for QSA/GDN prefix reuse.
 *
 *   5. Exact O(1) Memory Budget Planner (q4_skv_plan_budget) & Fail-Closed
 *      CRC32 Snapshot Serialization ("Q4SK").
 *
 * Scope Disclosure:
 *   Standalone thread-safe host C11 library (zero edits to dsp/ or live
 *   fastrpc_bridge.c). Live host/DSP integration is wired separately.
 */

#ifndef Q4_SALIENT_KV_H
#define Q4_SALIENT_KV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Canonical Constants & Hard Bounds (Qwen4-35B-A3B 10L QSA Defaults)
 * ========================================================================= */

#define Q4_SKV_QSA_LAYERS_DEFAULT       10u
#define Q4_SKV_KV_HEADS_DEFAULT         2u     /* Qwen4-35B-A3B num_key_value_heads=2 */
#define Q4_SKV_HEAD_DIM_DEFAULT         256u
#define Q4_SKV_GROUP_SIZE               64u
#define Q4_SKV_DENSE_BYPASS_MAX_TOKS    2051u  /* ((2048 >> 2) << 2) + 3 exact QSA ceiling */
#define Q4_SKV_DEFAULT_BUDGET_TOKS      2048u  /* 15.625 MiB K8V4_G64 + 0 B R=4 indexer */
#define Q4_SKV_DEFAULT_SIDECAR_TOKS     160u   /* 2 sink + 8 recent Allotrope FP16 pages */
#define Q4_SKV_DEFAULT_METADATA_BYTES   16384u /* 16 KiB span table + Bloom + spill meta */
#define Q4_SKV_8GB_KV_CAP_BYTES         (32ULL * 1024ULL * 1024ULL)

/* Regime-3 Ambient Noise Gate defaults */
#define Q4_SKV_NOISE_CHUNK_DEFAULT      64u
#define Q4_SKV_NOISE_CHUNK_MIN          16u
#define Q4_SKV_NOISE_CHUNK_MAX          4096u
#define Q4_SKV_NOISE_WINDOW_DEFAULT     512u
#define Q4_SKV_NOISE_FLANK_INNER        16u
#define Q4_SKV_NOISE_FLANK_OUTER        64u
#define Q4_SKV_NOISE_ENTROPY_THRESH     5.45f

/* Salient span selection limits */
#define Q4_SKV_MAX_SPANS                64u
#define Q4_SKV_DEFAULT_MAX_SPANS        48u
#define Q4_SKV_DEFAULT_SINK_TOKS        32u
#define Q4_SKV_DEFAULT_RECENT_TOKS      128u
#define Q4_SKV_DEFAULT_MACRO_WIN        24u
#define Q4_SKV_DEFAULT_MICRO_WIN        6u
#define Q4_SKV_DEFAULT_MAX_SPAN_TOKS    48u
#define Q4_SKV_DEFAULT_MAX_MERGE_TOKS   80u
#define Q4_SKV_DEFAULT_MERGE_GAP_TOKS   8u

/* 144 B (1,152-bit) Whole-Symbol Bloom Filter + Spill Directory */
#define Q4_SKV_BLOOM_BYTES              144u
#define Q4_SKV_BLOOM_BITS               1152u
#define Q4_SKV_BLOOM_HASHES             4u
#define Q4_SKV_BLOOM_SAT_BITS           576u   /* > 576 bits (> 50.0%) trips fuse */
#define Q4_SKV_MAX_SPILL_ENTRIES        512u
#define Q4_SKV_MAX_QUERY_MATCHES        16u
#define Q4_SKV_MAX_SYMBOL_NORM_LEN      64u

/* Fail-closed limits */
#define Q4_SKV_MAX_DOC_BYTES            (16u * 1024u * 1024u)
#define Q4_SKV_MAX_TOKENS               (1024u * 1024u)
#define Q4_SKV_SNAP_MAGIC               0x4B533451u /* "Q4SK" LE */
#define Q4_SKV_SNAP_VERSION             1u

/* =========================================================================
 * 1. Regime-3 Ambient Noise Gate Types & API
 * ========================================================================= */

typedef enum q4_skv_chunk_verdict {
    Q4_SKV_CHUNK_KEEP       = 0,
    Q4_SKV_CHUNK_SHED_NOISE = 1
} q4_skv_chunk_verdict_t;

typedef struct q4_skv_noise_cfg {
    uint32_t chunk_bytes;          /* Output bitmask granularity (default 64 B) */
    uint32_t window_bytes;         /* Sliding entropy/LZ window (default 512 B) */
    uint32_t flank_inner_bytes;    /* Inner flanking gap (default 16 B) */
    uint32_t flank_outer_bytes;    /* Outer flanking extent (default 64 B) */
    float    entropy_thresh_bpb;   /* Sustained min(lz_bpb, H0) threshold (default 5.45) */
    uint32_t min_base64_run_bytes; /* Contiguous base64 flood run min (default 128 B) */
    uint32_t min_hex_run_bytes;    /* Contiguous hex flood run min (default 128 B) */
    uint32_t min_hash_flood_lines; /* Consecutive hash-heavy lines min (default 4) */
    uint32_t min_minified_line;    /* Minified high-entropy line min (default 1024 B) */
    bool     enable_flank_guard;   /* Default true: 16/64 B flanking prefix-sum guard */
    bool     enable_struct_flood;  /* Default true: hex/base64/minified-hash detector */
} q4_skv_noise_cfg_t;

typedef struct q4_skv_noise_stats {
    size_t   total_bytes;
    size_t   kept_bytes;
    size_t   shed_bytes;
    uint32_t chunk_bytes;
    uint32_t num_chunks;
    uint32_t shed_chunks;
    float    shed_ratio;
    float    mean_h0_bpb;
    float    mean_lz_bpb;
    float    mean_eff_bpb;
    size_t   entropy_flood_bytes;
    size_t   base64_flood_bytes;
    size_t   hex_flood_bytes;
    size_t   minified_flood_bytes;
} q4_skv_noise_stats_t;

void q4_skv_noise_cfg_default(q4_skv_noise_cfg_t *cfg);

/* Required bitmask buffer size in bytes for input of len bytes at chunk_bytes. */
size_t q4_skv_noise_mask_bytes(size_t len, uint32_t chunk_bytes);

/* Inline helper: returns true iff chunk chunk_idx is flagged SHED_NOISE. */
static inline bool q4_skv_chunk_is_shed(const uint8_t *shed_mask, uint32_t chunk_idx) {
    if (!shed_mask) return false;
    return ((shed_mask[chunk_idx >> 3u] >> (chunk_idx & 7u)) & 1u) != 0u;
}

/* Pure-C11 Regime-3 Ambient Noise Gate scan.
 * Writes 1 bit per chunk into out_shed_mask (0=KEEP, 1=SHED_NOISE) when non-NULL.
 * out_shed_mask_cap must be >= q4_skv_noise_mask_bytes(len, cfg->chunk_bytes) when
 * out_shed_mask != NULL. Returns 0 on success, -1 on invalid arguments or OOM. */
int q4_skv_noise_gate_scan(const uint8_t *data,
                           size_t len,
                           const q4_skv_noise_cfg_t *cfg,
                           uint8_t *out_shed_mask,
                           size_t out_shed_mask_cap,
                           q4_skv_noise_stats_t *out_stats);

/* Compact input data by copying only KEEP chunks into out_buf (up to out_cap).
 * Writes exact output byte count to *out_written. Returns 0 on success, -1 on error. */
int q4_skv_noise_gate_compact(const uint8_t *data,
                              size_t len,
                              const uint8_t *shed_mask,
                              uint32_t chunk_bytes,
                              uint8_t *out_buf,
                              size_t out_cap,
                              size_t *out_written);

/* =========================================================================
 * 2. Bilingual EN+AR+Code Normalizer & UTF-8 Tokenizer
 * ========================================================================= */

/* Normalize a UTF-8 word/identifier for bilingual hashing & symbol lookup:
 *   - Validates UTF-8 strictly (no overlong/surrogate/>U+10FFFF reads).
 *   - Lowercases ASCII A-Z.
 *   - Strips Arabic Tashkeel/Harakat (U+0610..061A, U+064B..065F, U+0670,
 *     U+06D6..06ED) and Tatweel (U+0640).
 *   - Normalizes Alef variants (U+0622/0623/0625/0671 -> U+0627),
 *     Ta-Marbuta (U+0629 -> U+0647), Alef Maksura (U+0649 -> U+064A),
 *     Hamza-on-Waw/Ya (U+0624 -> U+0648, U+0626 -> U+064A).
 *   - Maps Eastern-Arabic / Extended Arabic-Indic digits (U+0660..0669,
 *     U+06F0..06F9) to ASCII '0'..'9'.
 * Writes NUL-terminated normalized UTF-8 into out_norm[out_cap] and returns
 * normalized byte length (excluding NUL). Safe on malformed UTF-8. */
size_t q4_skv_normalize_symbol(const char *utf8_in,
                               size_t in_len,
                               char *out_norm,
                               size_t out_cap);

/* Returns true iff normalized symbol is a common EN/AR stopword (excluded from
 * Bloom pollution and noise-free spill tracking). */
bool q4_skv_is_stopword_norm(const char *norm_utf8, size_t norm_len);

/* Deterministic 64-bit keyed SipHash-2-4 digest for normalized symbols. */
uint64_t q4_skv_siphash24(const uint8_t *data, size_t len, uint64_t k0, uint64_t k1);

typedef struct q4_skv_token_span {
    uint32_t byte_start;
    uint32_t byte_end;
    int32_t  token_id; /* Optional BPE token ID (-1 if standalone UTF-8 mode) */
} q4_skv_token_span_t;

/* Built-in deterministic UTF-8 word/code/Arabic tokenizer mapping byte ranges.
 * If out_tokens == NULL, counts tokens and stores total in *out_count.
 * Returns 0 on success, -1 on invalid args. */
int q4_skv_tokenize_utf8(const char *text,
                         size_t text_len,
                         q4_skv_token_span_t *out_tokens,
                         uint32_t max_tokens,
                         uint32_t *out_count);

/* =========================================================================
 * 3. Decoupled 144 B (1,152-Bit) Whole-Symbol Bloom Filter + Saturation Fuse
 * ========================================================================= */

typedef struct q4_skv_bloom {
    uint8_t  bits[Q4_SKV_BLOOM_BYTES]; /* Exact 144 B (1,152-bit) bitset */
    uint32_t inserted_count;           /* Distinct/total whole-symbol insertions */
    uint32_t bit_popcount;             /* Exact number of 1-bits in [0..1152] */
    uint32_t flags;                    /* bit0 = saturated (>50% fill ratio) */
} q4_skv_bloom_t;

#define Q4_SKV_BLOOM_FLAG_SATURATED (1u << 0)

void  q4_skv_bloom_init(q4_skv_bloom_t *bloom);
void  q4_skv_bloom_insert_raw(q4_skv_bloom_t *bloom, const uint8_t *key, size_t key_len);
bool  q4_skv_bloom_contains_raw(const q4_skv_bloom_t *bloom, const uint8_t *key, size_t key_len);
bool  q4_skv_bloom_insert_symbol(q4_skv_bloom_t *bloom, const char *utf8_sym, size_t sym_len);
bool  q4_skv_bloom_contains_symbol(const q4_skv_bloom_t *bloom, const char *utf8_sym, size_t sym_len);
float q4_skv_bloom_fill_ratio(const q4_skv_bloom_t *bloom);
bool  q4_skv_bloom_is_saturated(const q4_skv_bloom_t *bloom);
void  q4_skv_bloom_merge_or(q4_skv_bloom_t *dst, const q4_skv_bloom_t *src);

/* =========================================================================
 * 4. Salient Span Selection & Decoupled Spill Routing Types
 * ========================================================================= */

typedef enum q4_skv_span_kind {
    Q4_SKV_SPAN_SINK    = 0, /* Pinned BOS/system prompt prefix */
    Q4_SKV_SPAN_SALIENT = 1, /* Window-integral / GDN / structural peak span */
    Q4_SKV_SPAN_RECENT  = 2  /* Pinned rolling recency suffix */
} q4_skv_span_kind_t;

typedef struct q4_skv_span {
    uint32_t           tok_start;
    uint32_t           tok_end;    /* Exclusive */
    uint32_t           byte_start;
    uint32_t           byte_end;   /* Exclusive */
    float              score;      /* Peak window-integral + intrinsic salience */
    float              gdn_peak;   /* Max GDN ||delta_t||_2 inside span (0 if absent) */
    q4_skv_span_kind_t kind;
} q4_skv_span_t;

typedef struct q4_skv_spill_entry {
    uint64_t symbol_hash; /* 64-bit SipHash-2-4 of normalized whole symbol */
    uint32_t byte_start;  /* Enclosing passage start for <1 ms UFS/MoKV fetch */
    uint32_t byte_end;    /* Enclosing passage end (exclusive) */
    uint32_t tok_start;
    uint32_t tok_end;
    float    salience;
} q4_skv_spill_entry_t;

typedef struct q4_skv_signals {
    const float   *gdn_delta_l2;      /* Optional [n_tokens] free GDN ||delta_t||_2 */
    const float   *qsa_attn_score;    /* Optional [n_tokens] QSA attention/indexer mass */
    const float   *tok_entropy;       /* Optional [n_tokens] token surprisal/entropy */
    uint32_t       n_tokens;          /* Must match token count when any signal != NULL */
    const uint8_t *noise_shed_mask;   /* Optional precomputed Regime-3 shed bitmask */
    uint32_t       noise_chunk_bytes; /* Granularity of noise_shed_mask */
} q4_skv_signals_t;

typedef struct q4_skv_config {
    uint32_t           max_salient_tokens; /* Hard O(1) active token budget (default 2048) */
    uint32_t           sink_tokens;        /* Pinned prefix tokens (default 32) */
    uint32_t           recent_tokens;      /* Pinned suffix tokens (default 128) */
    uint32_t           max_spans;          /* Max salient middle spans (default 48, <= 64) */
    uint32_t           macro_window_toks;  /* Macro sliding integral window (default 24) */
    uint32_t           micro_window_toks;  /* Micro sliding integral window (default 6) */
    uint32_t           max_span_toks;      /* Max single expanded span (default 48) */
    uint32_t           max_merge_toks;     /* Max merged span (default 80) */
    uint32_t           merge_gap_toks;     /* Max gap to merge adjacent spans (default 8) */
    uint32_t           min_symbol_bytes;   /* Min normalized bytes for Bloom (default 3) */
    uint32_t           diff_flank_bytes;   /* Dirty window flank for apply_diff (default 1024) */
    float              gdn_weight;         /* Weight on GDN ||delta_t||_2 excess (default 3.5) */
    float              qsa_weight;         /* Weight on QSA attention excess (default 2.0) */
    float              entropy_weight;     /* Weight on token entropy excess (default 1.5) */
    bool               auto_noise_gate;    /* Run Regime-3 noise gate automatically (true) */
    q4_skv_noise_cfg_t noise_cfg;
} q4_skv_config_t;

typedef struct q4_skv_selection {
    q4_skv_span_t        spans[Q4_SKV_MAX_SPANS + 2u]; /* Sink + middle salient + recent */
    uint32_t             num_spans;
    uint32_t             total_doc_tokens;
    uint32_t             active_token_count;           /* Strictly <= max_salient_tokens */
    uint32_t             evicted_token_count;
    q4_skv_bloom_t       evicted_bloom;                /* 144 B whole-symbol Bloom */
    q4_skv_spill_entry_t spill_dir[Q4_SKV_MAX_SPILL_ENTRIES];
    uint32_t             spill_dir_count;
    bool                 spill_dir_overflowed;
    q4_skv_noise_stats_t noise_stats;
} q4_skv_selection_t;

typedef enum q4_skv_route {
    Q4_SKV_ROUTE_FAST_O1         = 0, /* Serve directly from O(1) active register */
    Q4_SKV_ROUTE_TARGETED_FETCH  = 1, /* Evicted symbol hit Bloom -> <1 ms span fetch */
    Q4_SKV_ROUTE_GLOBAL_ESCALATE = 2  /* Bloom >50% saturated or spill overflow -> fail closed */
} q4_skv_route_t;

typedef struct q4_skv_spill_query_result {
    q4_skv_route_t       route;
    uint32_t             query_symbol_count;
    uint32_t             active_register_hits;
    uint32_t             bloom_hits;
    float                bloom_fill_ratio;
    bool                 bloom_saturated;
    bool                 spill_dir_overflowed;
    q4_skv_spill_entry_t fetch_spans[Q4_SKV_MAX_QUERY_MATCHES];
    uint32_t             fetch_span_count;
} q4_skv_spill_query_result_t;

/* Pure-forward salient span selector (standalone, zero side effects).
 * tokens may be NULL (auto-tokenizes UTF-8 text). signals may be NULL.
 * Returns 0 on success, -1 on invalid args or OOM. */
int q4_skv_select_spans(const char *text,
                        size_t text_len,
                        const q4_skv_token_span_t *tokens,
                        uint32_t n_tokens,
                        const q4_skv_signals_t *signals,
                        const q4_skv_config_t *cfg,
                        q4_skv_selection_t *out_sel);

void q4_skv_config_default(q4_skv_config_t *cfg);

/* Device-RAM-tier preset (8 GB / 12 GB / 16 GB+):
 *   - 8 GB  (<10000 MB): budget=2048 (18.77 MiB QSA KV), auto compact > 4k
 *   - 12 GB (<14500 MB): budget=2048 (18.77 MiB QSA KV), auto compact > 8k
 *   - 16 GB (>=14500 MB): budget=2048 (18.77 MiB QSA KV), noise gate always ON */
void q4_skv_config_for_ram_tier(q4_skv_config_t *cfg,
                                uint32_t total_ram_mb,
                                uint32_t *out_compact_threshold_toks);

/* =========================================================================
 * 5. Exact O(1) Memory Budget Planner (Qwen4-35B-A3B 10L QSA)
 * ========================================================================= */

typedef struct q4_skv_budget_cfg {
    uint32_t n_qsa_layers;        /* Default 10 (Qwen4 trunk QSA layers) */
    uint32_t kv_heads;            /* Default 2 (Qwen4-35B-A3B num_key_value_heads) */
    uint32_t head_dim;            /* Default 256 (multiple of 64) */
    uint32_t salient_budget_toks; /* Default 2048 (<= 2051 -> 0 B R=4 indexer!) */
    uint32_t fp16_sidecar_toks;   /* Default 160 (Allotrope FP16 sink + recent) */
    uint32_t metadata_bytes;      /* Default 16384 (16 KiB span + Bloom + spill) */
    uint32_t context_len_toks;    /* Target context length (e.g. 4096..131072) */
} q4_skv_budget_cfg_t;

typedef struct q4_skv_budget_plan {
    uint32_t n_qsa_layers;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t salient_budget_toks;
    uint32_t fp16_sidecar_toks;
    uint32_t context_len_toks;
    uint32_t k8v4_bytes_per_tok_layer;
    uint32_t fp16_bytes_per_tok_layer;
    uint64_t k8v4_backing_bytes;
    uint64_t allotrope_fp16_sidecar_bytes;
    uint64_t r4_indexer_bytes;
    uint64_t metadata_bytes;
    uint64_t bloom_bytes;
    uint64_t total_o1_qsa_kv_bytes;
    double   total_o1_qsa_kv_mib;
    uint64_t full_fp16_qsa_kv_bytes;
    uint64_t full_fp16_plus_idx_bytes;
    double   full_fp16_qsa_kv_gib;
    double   compression_ratio_vs_fp16;
    uint64_t ufs_kv_decode_bytes_per_step;
    bool     dense_bypass_active;
    bool     fits_8gb_32mib_cap;
} q4_skv_budget_plan_t;

void q4_skv_budget_cfg_qwen4_default(q4_skv_budget_cfg_t *cfg, uint32_t context_len_toks);

/* Overflow-safe exact byte budget computation. Returns 0 on success, -1 on invalid args. */
int q4_skv_plan_budget(const q4_skv_budget_cfg_t *cfg, q4_skv_budget_plan_t *out_plan);

/* =========================================================================
 * 6. Thread-Safe Stateful Engine, Incremental O(delta) Diff & Spill Router
 * ========================================================================= */

typedef struct q4_skv_diff_result {
    uint32_t dirty_byte_start;
    uint32_t dirty_byte_end_old;
    uint32_t dirty_byte_end_new;
    uint32_t dirty_tok_start;        /* Exact token index where edit invalidates KV */
    uint32_t dirty_tok_end_old;
    uint32_t dirty_tok_end_new;
    uint32_t prefix_reusable_tokens; /* Exact QSA/GDN prefix length reusable 0-recompute */
    uint32_t total_tokens_after;
    uint32_t active_tokens_after;
    uint32_t spans_kept_before;
    uint32_t spans_shifted_after;
    uint32_t spans_recomputed;
    size_t   rescanned_bytes;        /* O(delta) bytes actually re-scanned */
    bool     noise_only_edit;        /* True if edit landed strictly inside shed noise */
    bool     noop_edit;
    float    bloom_fill_ratio;
} q4_skv_diff_result_t;

typedef struct q4_skv_engine_stats {
    uint64_t ingests;
    uint64_t diffs_applied;
    uint64_t spill_queries;
    uint64_t route_fast_o1_count;
    uint64_t route_targeted_fetch_count;
    uint64_t route_global_escalate_count;
    size_t   doc_bytes;
    uint32_t doc_tokens;
    uint32_t active_tokens;
    uint32_t num_spans;
    uint32_t spill_dir_count;
    float    bloom_fill_ratio;
    bool     bloom_saturated;
    bool     spill_dir_overflowed;
    float    noise_shed_ratio;
} q4_skv_engine_stats_t;

typedef struct q4_skv_engine q4_skv_engine_t;

q4_skv_engine_t *q4_skv_engine_create(const q4_skv_config_t *cfg);
void             q4_skv_engine_destroy(q4_skv_engine_t *eng);
void             q4_skv_engine_reset(q4_skv_engine_t *eng);

/* Full initial document ingest (thread-safe write lock).
 * signals may be NULL (host-only pure-forward mode). Returns 0 on success, -1 on error. */
int q4_skv_ingest(q4_skv_engine_t *eng,
                  const char *text,
                  size_t text_len,
                  const q4_skv_signals_t *signals);

/* Incremental O(delta) document edit: replaces [edit_start, old_end) with
 * new_bytes[0..new_len). Re-scans ONLY the dirty window + flanking overlap,
 * updates salient spans + evicted Bloom/spill directory, and outputs exact
 * dirty token ranges for QSA/GDN prefix reuse. Thread-safe write lock. */
int q4_skv_apply_diff(q4_skv_engine_t *eng,
                      size_t edit_start,
                      size_t old_end,
                      const char *new_bytes,
                      size_t new_len,
                      q4_skv_diff_result_t *out_res);

/* Decoupled whole-symbol spill query (thread-safe concurrent read lock!).
 * Evaluates query_text[0..query_len) against the active O(1) register, the
 * 144 B Bloom filter, the spill byte-offset directory, and the >50% saturation
 * fuse. Returns 0 on success, -1 on invalid args. */
int q4_skv_query_spill(q4_skv_engine_t *eng,
                       const char *query_text,
                       size_t query_len,
                       q4_skv_spill_query_result_t *out_res);

/* Thread-safe read-only inspection APIs. */
int    q4_skv_get_spans(q4_skv_engine_t *eng,
                        q4_skv_span_t *out_spans,
                        uint32_t max_spans,
                        uint32_t *out_count);
int    q4_skv_get_bloom(q4_skv_engine_t *eng, q4_skv_bloom_t *out_bloom);
int    q4_skv_get_stats(q4_skv_engine_t *eng, q4_skv_engine_stats_t *out_stats);
bool   q4_skv_active_contains_symbol(q4_skv_engine_t *eng, const char *utf8_sym, size_t sym_len);

/* Extract concatenated UTF-8 text of all kept O(1) salient spans (with "\n"
 * separators between disjoint spans) for parity/verification checks. */
int q4_skv_extract_active_text(q4_skv_engine_t *eng,
                               char *out_buf,
                               size_t out_cap,
                               size_t *out_written);

/* Copy a byte slice [byte_start, byte_end) from the engine's backing document
 * (simulates <1 ms targeted UFS/MoKV passage retrieval after TARGETED_FETCH). */
int q4_skv_read_doc_slice(q4_skv_engine_t *eng,
                          uint32_t byte_start,
                          uint32_t byte_end,
                          char *out_buf,
                          size_t out_cap,
                          size_t *out_written);

/* =========================================================================
 * 7. Fail-Closed IEEE CRC32 Snapshot Serialization ("Q4SK")
 * ========================================================================= */

uint32_t q4_skv_crc32(const void *data, size_t len);
size_t   q4_skv_snapshot_size(q4_skv_engine_t *eng);
int      q4_skv_snapshot_save(q4_skv_engine_t *eng,
                              uint8_t *out_buf,
                              size_t out_cap,
                              size_t *out_written);
int      q4_skv_snapshot_load(q4_skv_engine_t *eng,
                              const uint8_t *buf,
                              size_t buf_len);

#ifdef __cplusplus
}
#endif

#endif /* Q4_SALIENT_KV_H */
