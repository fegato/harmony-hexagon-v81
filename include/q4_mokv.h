/* SPDX-License-Identifier: Apache-2.0 */
/*
 * q4_mokv.h - Unified Split-KV MoKV (Mixture of KV) Host C11 Subsystem
 *
 * Clean-room, zero-external-dependency ISO C11 implementation adapted for
 * Harmony's 10-layer QSA KV cache (Qwen4-35B-A3B: 30L GDN + 10L QSA,
 * 2 KV heads, head_dim=256, partial IMRoPE N_ROT=64, theta=1e7).
 *
 * Attribution:
 *   Architecture, YRNKV002 v2 binary format, and routing controls adapted from
 *   yoroxi-lab/yoroxi-mokv v0.3.1 (MIT License, Isao Shibuya & yoroxi-lab,
 *   DOI: 10.5281/zenodo.25616974).
 *
 * Harmony Extensions & Fixes over Upstream Python Reference:
 *   1. Native Harmony K8V4_G64 reserve bank layout byte-identical to
 *      dsp/qsa_attn.c (K=INT8 g=64 protecting RoPE[0..63], V=INT4 g=64
 *      mid-riser w/ optional v_center[512]: 7.81 MiB for 1,024 slots across
 *      all 10 QSA layers; 3.91 MiB for 512 slots on 8 GB; 0 B lazy idle).
 *   2. Exact 64-bit modular-reduced orthogonal partial/full NeoX RoPE shift
 *      R(p + delta) = R(delta) R(p), safe past pos = 1,048,576+.
 *   3. Full 5-block Arabic UTF-8 + Tashkeel + Eastern-Arabic numeral support
 *      in content-token filtering, compound numeric coalescing, and write-time
 *      Jaccard superseding (fixing upstream's ASCII+CJK-only Arabic blind spot).
 *   4. Monotonic reserve_epoch counter for zero-conflict StrideKV / Allotrope
 *      interoperability, plus 8/12/16 GB RAM-tier budgets and <1 ms elastic trim.
 *
 * Scope Disclosure:
 *   Standalone host C11 library (binary codec, RoPE shifter, K8V4_G64 reserve
 *   bank, multilingual inverted-index router, sharded atomic UFS store, chunker).
 *   Live dsp/qsa_attn.c Split-KV attention dispatch is wired separately in Phase 2.
 */
#ifndef Q4_MOKV_H
#define Q4_MOKV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Wire Constants, Safety Caps & Qwen4-35B-A3B Geometry Defaults
 * ========================================================================= */

#define Q4_MOKV_MAGIC              "YRNKV002"
#define Q4_MOKV_MAGIC_LEN          8u
#define Q4_MOKV_VERSION            2u
#define Q4_MOKV_HEADER_BYTES       64u
#define Q4_MOKV_LAYER_HDR_BYTES    16u
#define Q4_MOKV_MODEL_ID_BYTES     32u
#define Q4_MOKV_MODEL_ID_HEX_LEN   64u
#define Q4_MOKV_MEM_ID_MIN_LEN     4u
#define Q4_MOKV_MEM_ID_MAX_LEN     64u

/* Canonical Qwen4-35B-A3B 10L QSA KV geometry */
#define Q4_MOKV_QWEN4_QSA_LAYERS   10u
#define Q4_MOKV_QWEN4_KV_HEADS     2u
#define Q4_MOKV_QWEN4_HEAD_DIM     256u
#define Q4_MOKV_QWEN4_ROTARY_DIM   64u
#define Q4_MOKV_QWEN4_ROPE_THETA   10000000.0

/* Fail-closed parser bounds (prevent OOM / 32-bit wrap DoS on corrupt files) */
#define Q4_MOKV_MAX_LAYERS         64u
#define Q4_MOKV_MAX_HEADS          64u
#define Q4_MOKV_MAX_HEAD_DIM       512u
#define Q4_MOKV_MAX_SEQ_LEN        16384u
#define Q4_MOKV_MAX_KEY_TOKS       16384u
#define Q4_MOKV_MAX_ADDR_DIM       8192u
#define Q4_MOKV_MAX_FILE_BYTES     (256ULL * 1024ULL * 1024ULL)

/* Minimum reserve capacity recommended to avoid 2-file recall cliff (<64) */
#define Q4_MOKV_MIN_SAFE_CAPACITY  64u

/* Default chunk separator honoring upstream yoroxi-mokv */
#define Q4_MOKV_BLOCK_SEPARATOR    "<|yoroxi_block|>"

/* Quantization format IDs (1..3 match YRNKV002 v2 wire spec bit-for-bit) */
typedef enum q4_mokv_quant {
    Q4_MOKV_QT_FP16         = 1, /* Raw LE IEEE-754 binary16 */
    Q4_MOKV_QT_INT8_PER_ROW = 2, /* fp16 scales[H*S] + int8[H*S*D] */
    Q4_MOKV_QT_INT4_G32     = 3, /* fp16 scales[total/32] + u4 packed[total/2], D%32==0 */
    Q4_MOKV_QT_K8V4_G64     = 4  /* Harmony native: K=i8 g64, V=u4 mid-riser g64, fp16 scales */
} q4_mokv_quant_t;

/* Device RAM tier presets aligned with Harmony V7 8 GB / 12 GB / 16 GB budgets */
typedef enum q4_mokv_ram_tier {
    Q4_MOKV_TIER_8GB  = 0, /* 512 slots (3.91 MiB K8V4), 4 MiB droppable LRU, 0 B idle */
    Q4_MOKV_TIER_12GB = 1, /* 1024 slots (7.81 MiB K8V4), 8 MiB droppable LRU */
    Q4_MOKV_TIER_16GB = 2  /* 1024 slots (7.81 MiB K8V4), 16 MiB droppable LRU */
} q4_mokv_ram_tier_t;

typedef struct q4_mokv_tier_budget {
    uint32_t kv_capacity_toks;
    uint32_t top_k;
    uint64_t lru_max_bytes;
    uint64_t bank_k8v4_bytes; /* Exact 10L QSA K8V4_G64 reserve bank RAM when active */
    bool     lazy_alloc;
} q4_mokv_tier_budget_t;

const char *q4_mokv_quant_name(q4_mokv_quant_t qt);
bool        q4_mokv_parse_quant(const char *name, q4_mokv_quant_t *out_qt);
void        q4_mokv_tier_budget_for_ram(q4_mokv_ram_tier_t tier,
                                        q4_mokv_tier_budget_t *out);

/* =========================================================================
 * 1. Binary Format YRNKV002 v2 Codec & Model Binding
 * ========================================================================= */

typedef struct q4_mokv_layer_kv {
    uint32_t layer_id;
    uint32_t n_heads;
    uint32_t seq_len;
    uint32_t head_dim;
    float   *k; /* [n_heads * seq_len * head_dim] float32, owned */
    float   *v; /* [n_heads * seq_len * head_dim] float32, owned */
} q4_mokv_layer_kv_t;

typedef struct q4_mokv_snapshot {
    uint8_t             model_identify[Q4_MOKV_MODEL_ID_BYTES];
    q4_mokv_quant_t     quant_format;
    uint32_t            seq_len;
    uint32_t            n_key_tokens;
    uint32_t            addr_dim;
    float              *key_matrix; /* [n_key_tokens * addr_dim] float32, owned (may be NULL if 0) */
    uint32_t            n_layers;
    q4_mokv_layer_kv_t *layers;     /* [n_layers], owned */
} q4_mokv_snapshot_t;

typedef struct q4_mokv_layer_info {
    uint32_t layer_id;
    uint32_t n_heads;
    uint32_t seq_len;
    uint32_t head_dim;
} q4_mokv_layer_info_t;

typedef struct q4_mokv_file_info {
    uint64_t             file_bytes;
    uint8_t              model_identify[Q4_MOKV_MODEL_ID_BYTES];
    uint32_t             version;
    q4_mokv_quant_t      quant_format;
    uint32_t             n_layers;
    uint32_t             seq_len;
    uint32_t             n_key_tokens;
    uint32_t             addr_dim;
    q4_mokv_layer_info_t layers[Q4_MOKV_MAX_LAYERS];
} q4_mokv_file_info_t;

/* Compute 32-byte SHA-256 (and optional 65-byte NUL-terminated hex) binding:
 * SHA-256("<family>|<weight_id>|<layout_tag>|<quant_short>|<l0,l1,...>") */
int q4_mokv_compute_model_identify(const char *model_family,
                                   const char *weight_identity,
                                   const char *layout_tag,
                                   const uint32_t *kv_layer_ids,
                                   uint32_t n_layers,
                                   q4_mokv_quant_t quant_format,
                                   uint8_t out_digest[Q4_MOKV_MODEL_ID_BYTES],
                                   char out_hex[Q4_MOKV_MODEL_ID_HEX_LEN + 1u]);

/* Overflow-safe quantized byte size for ONE tensor (K or V).
 * For Q4_MOKV_QT_K8V4_G64, pass is_value=false for K (INT8+scales) and true for V (INT4+scales). */
int q4_mokv_tensor_quant_bytes(uint32_t n_heads,
                               uint32_t seq_len,
                               uint32_t head_dim,
                               q4_mokv_quant_t qt,
                               bool is_value,
                               uint64_t *out_bytes);

void q4_mokv_snapshot_free(q4_mokv_snapshot_t *snap);

/* Serialize snapshot to newly malloc()'d YRNKV002 v2 binary buffer (caller frees). */
int q4_mokv_serialize(const q4_mokv_snapshot_t *snap,
                      uint8_t **out_buf,
                      size_t *out_len);

/* Deserialize YRNKV002 v2 binary buffer (fail-closed on truncation/bad magic/model_id mismatch).
 * Pass expected_model_id == NULL to accept any model_identify. */
int q4_mokv_deserialize(const uint8_t *buf,
                        size_t len,
                        const uint8_t *expected_model_id,
                        q4_mokv_snapshot_t *out_snap);

/* Fast zero-dequant inspection validating full header, key matrix, and layer table bounds. */
int q4_mokv_inspect_buffer(const uint8_t *buf,
                           size_t len,
                           q4_mokv_file_info_t *out_info);

int q4_mokv_inspect_file(const char *path,
                         q4_mokv_file_info_t *out_info);

/* =========================================================================
 * 2. Exact 64-Bit Modular-Reduced Orthogonal Partial/Full RoPE Shift
 * ========================================================================= */

/* Build exact double-precision NeoX inv_freq[rotary_dim / 2] = theta^(-2i/rotary_dim). */
int q4_mokv_build_inv_freq(uint32_t rotary_dim,
                           double theta,
                           double *out_inv_freq);

/* In-place orthogonal RoPE shift R(p + delta) = R(delta) R(p) over [n_heads, seq_len, head_dim].
 * Uses double-precision modular 2*pi reduction (exact past pos = 1,048,576+).
 * Leaves non-rotary tail [rotary_dim .. head_dim) untouched. */
int q4_mokv_shift_rope_keys(float *k_f32,
                            uint32_t n_heads,
                            uint32_t seq_len,
                            uint32_t head_dim,
                            uint32_t rotary_dim,
                            int64_t position_offset,
                            const double *inv_freq);

/* =========================================================================
 * 3. Fixed-Capacity Reserve Bank (Harmony K8V4_G64 / INT8_SYM / FP16 Planar)
 * ========================================================================= */

typedef struct q4_mokv_bank_config {
    uint32_t n_layers;        /* Default: 10 (Qwen4 QSA layers) */
    uint32_t n_kv_heads;      /* Default: 2 */
    uint32_t head_dim;        /* Default: 256 */
    uint32_t rotary_dim;      /* Default: 64 */
    double   rope_theta;      /* Default: 1e7 */
    uint32_t capacity_toks;   /* Default: 1024 (512 on 8 GB) */
    uint32_t kv_format;       /* Q4_KV_FMT_K8V4_G64(3) | INT8_SYM(1) | FP16(0) */
    uint32_t layer_ids[Q4_MOKV_MAX_LAYERS]; /* Model layer IDs (default 3,7,...,39) */
    bool     lazy_alloc;      /* True => 0 B allocated until first mount */
} q4_mokv_bank_config_t;

typedef struct q4_mokv_bank_stats {
    uint32_t capacity_toks;
    uint32_t mounted_toks;
    uint32_t mounted_experts;
    uint64_t reserve_epoch;       /* Monotonic counter incremented on every mount/clear */
    uint64_t alloc_ram_bytes;     /* Live resident bytes (0 when trimmed/lazy-idle) */
    uint64_t mount_count;
    uint64_t trim_count;
    uint64_t trim_bytes_reclaimed;
    int64_t  mount_base_pos;      /* Logical sequence position of reserve slot 0 */
} q4_mokv_bank_stats_t;

typedef struct q4_mokv_bank q4_mokv_bank_t;

void q4_mokv_bank_config_default(q4_mokv_bank_config_t *cfg, q4_mokv_ram_tier_t tier);

q4_mokv_bank_t *q4_mokv_bank_create(const q4_mokv_bank_config_t *cfg);
void            q4_mokv_bank_destroy(q4_mokv_bank_t *bank);

/* Optional per-layer V-cache center [n_kv_heads * head_dim] matching dsp/qsa_attn.c K8V4_G64. */
int q4_mokv_bank_set_v_center(q4_mokv_bank_t *bank,
                              uint32_t slot_layer,
                              const float *v_center_row);

/* Mount ranked snapshots[0..n_snaps-1] (index 0 = rank #1 highest priority):
 *   1. Budgets capacity_toks in rank order (rank #1 prioritized, truncates tail).
 *   2. Reverses slice mount order so rank #1 sits LAST (closest to query tokens!).
 *   3. Applies exact orthogonal RoPE shift (cur_pos - turn_header_len) per slice.
 *   4. Packs directly into planar Harmony K8V4_G64 / INT8_SYM / FP16 buffers.
 *   5. Increments reserve_epoch (notifying StrideKV / downstream readers).
 * Passing n_snaps == 0 clears the active mount (mounted_toks = 0) and bumps epoch. */
int q4_mokv_bank_mount(q4_mokv_bank_t *bank,
                       const q4_mokv_snapshot_t *const *ranked_snaps,
                       uint32_t n_snaps,
                       int64_t mount_base_pos,
                       int64_t turn_header_len);

/* Zero-copy read-only planar pointers matching dsp/qsa_attn.c layout for Phase-2 DSP binding.
 * Layout:
 *   K8V4_G64: K[slot*cap*512] i8, V[slot*cap*256] u8, S[slot*cap*16] u16 (fp16)
 *   INT8_SYM: K[slot*cap*512] i8, V[slot*cap*512] i8, S[slot*cap*16] u16 (fp16)
 *   FP16:     K[slot*cap*512] u16, V[slot*cap*512] u16, S=NULL */
int q4_mokv_bank_get_planar_ptrs(const q4_mokv_bank_t *bank,
                                 const void **out_k,
                                 const void **out_v,
                                 const void **out_s,
                                 uint32_t *out_mounted_toks,
                                 uint64_t *out_epoch);

/* Dequantize one mounted reserve slot (tok_idx < mounted_toks) for one KV head into F32. */
int q4_mokv_bank_read_head(const q4_mokv_bank_t *bank,
                           uint32_t slot_layer,
                           uint32_t tok_idx,
                           uint32_t kv_head,
                           float *out_k_head,
                           float *out_v_head);

/* Elastic RAM trim: frees planar KV backing buffers (<1 ms), resets mounted_toks=0,
 * bumps reserve_epoch, and returns bytes reclaimed. Re-allocates lazily on next mount. */
uint64_t q4_mokv_bank_trim(q4_mokv_bank_t *bank);
void     q4_mokv_bank_get_stats(const q4_mokv_bank_t *bank, q4_mokv_bank_stats_t *out);

/* =========================================================================
 * 4. Multilingual (EN + 5-Block Arabic + CJK/JP) Content Filter & Chunker
 * ========================================================================= */

/* Returns true iff UTF-8 token carries lexical content (EN len>=2, 5-block Arabic
 * base len>=2 ignoring Tashkeel/Tatweel, CJK/Katakana len>=1, Hiragana len>=2)
 * and is not an EN/AR/JA stopword. */
bool q4_mokv_is_content_token(const char *utf8_tok, size_t len);

/* Extract normalized ASCII digits from an ASCII or Eastern-Arabic (U+0660..0669 /
 * U+06F0..06F9) digit-only token. Returns digit count (>0) if token is purely digits
 * (with optional surrounding whitespace), or 0 otherwise. */
size_t q4_mokv_extract_digit_token(const char *utf8_tok,
                                   size_t len,
                                   char *out_ascii_digits,
                                   size_t out_cap,
                                   bool *out_has_lead_ws);

/* Multilingual UTF-8 Jaccard similarity (EN words + normalized 5-block Arabic words
 * + CJK bigrams) used for write-time near-duplicate superseding (default >= 0.70). */
double q4_mokv_jaccard_utf8(const char *a, size_t a_len,
                            const char *b, size_t b_len);

typedef struct q4_mokv_chunk_config {
    const char *block_separator;    /* Default: "<|yoroxi_block|>" */
    uint32_t    max_chars;          /* Default: 2048 */
    uint32_t    min_chars;          /* Default: 24 */
    bool        strip_wrappers;     /* Default: true */
    bool        enable_pii_gate;    /* Default: true (rejects sk-, ghp_, AKIA, PEM keys) */
    bool        enable_filler_gate; /* Default: true (rejects ok/thanks/yes/no/etc.) */
} q4_mokv_chunk_config_t;

typedef struct q4_mokv_chunk {
    uint32_t index;
    char    *text;     /* NUL-terminated, owned */
    size_t   text_len;
} q4_mokv_chunk_t;

typedef struct q4_mokv_chunk_list {
    q4_mokv_chunk_t *items;
    uint32_t         count;
    uint32_t         skipped;
} q4_mokv_chunk_list_t;

void q4_mokv_chunk_config_default(q4_mokv_chunk_config_t *cfg);
bool q4_mokv_should_store_block(const char *text,
                                size_t len,
                                const q4_mokv_chunk_config_t *cfg,
                                const char **out_reason);
int  q4_mokv_chunk_text(const char *text,
                        size_t len,
                        const q4_mokv_chunk_config_t *cfg,
                        q4_mokv_chunk_list_t *out_list);
void q4_mokv_chunk_list_free(q4_mokv_chunk_list_t *list);

/* =========================================================================
 * 5. Inverted-Index MoKV Decode Router (Z-Gate, Novelty, Hysteresis, MMR)
 * ========================================================================= */

typedef const char *(*q4_mokv_tok_decode_fn)(void *user, int32_t tok_id, size_t *out_len);

typedef struct q4_mokv_router_config {
    uint32_t top_k;                /* Default: 2 (1..8) */
    uint32_t window_tokens;        /* Default: 16 */
    double   z0;                   /* Default: 0.0 => auto clamp(0.50+0.60*sqrt(2*ln(N)), 1.35, 4.50) */
    double   min_raw;              /* Default: 0.14 (+0.025*log10(N/10) for N>10) */
    double   min_margin;           /* Default: 0.03 */
    uint32_t min_hits;             /* Default: 3 */
    uint32_t step0_window;         /* Default: 12 */
    uint32_t step0_stride;         /* Default: 4 */
    bool     content_token_filter; /* Default: true (when token_decoder is provided) */
    double   hyst_z;               /* Default: 0.65 */
    double   switch_margin;        /* Default: 0.04 */
    uint32_t grace_steps;          /* Default: 3 */
    double   mmr_overlap;          /* Default: 0.60 */
    double   secondary_ratio;      /* Default: 0.0 (optional e.g. 0.65 for top_k>=2) */
    double   time_bonus;           /* Default: 0.04 */
    double   novelty_tau;          /* Default: 0.35 */
    double   step0_gamma;          /* Default: 0.995 */
    double   emb_weight;           /* Default: 0.35 */
} q4_mokv_router_config_t;

#define Q4_MOKV_ROUTER_MAX_ACTIVE 8u

typedef struct q4_mokv_decode_state {
    char     active_ids[Q4_MOKV_ROUTER_MAX_ACTIVE][Q4_MOKV_MEM_ID_MAX_LEN + 1u];
    double   active_raw_scores[Q4_MOKV_ROUTER_MAX_ACTIVE];
    uint32_t n_active;
    uint32_t empty_streak;
} q4_mokv_decode_state_t;

typedef struct q4_mokv_route_candidate {
    char   mem_id[Q4_MOKV_MEM_ID_MAX_LEN + 1u];
    char   source[128];
    double raw_score;
    double effective_score;
    double z_score;
    double idf_score;
    double emb_score;
    double novelty_scale;
    double time_bonus;
    bool   selected;
    bool   hysteresis_kept;
    char   mmr_rejected_by[Q4_MOKV_MEM_ID_MAX_LEN + 1u];
} q4_mokv_route_candidate_t;

typedef struct q4_mokv_route_decision {
    char                       selected_ids[Q4_MOKV_ROUTER_MAX_ACTIVE][Q4_MOKV_MEM_ID_MAX_LEN + 1u];
    uint32_t                   n_selected;
    bool                       abstained;
    double                     z_threshold;
    double                     median_score;
    q4_mokv_route_candidate_t *candidates;   /* Owned array [n_candidates], sorted desc */
    uint32_t                   n_candidates;
} q4_mokv_route_decision_t;

typedef struct q4_mokv_router q4_mokv_router_t;

void q4_mokv_router_config_default(q4_mokv_router_config_t *cfg);
void q4_mokv_decode_state_reset(q4_mokv_decode_state_t *st);
void q4_mokv_route_decision_free(q4_mokv_route_decision_t *dec);

q4_mokv_router_t *q4_mokv_router_create(const q4_mokv_router_config_t *cfg,
                                        q4_mokv_tok_decode_fn tok_decoder,
                                        void *tok_decoder_user);
void              q4_mokv_router_destroy(q4_mokv_router_t *router);
void              q4_mokv_router_clear(q4_mokv_router_t *router);
uint32_t          q4_mokv_router_count(const q4_mokv_router_t *router);

/* Register or replace an expert in the inverted index.
 * key_matrix_f32 [n_key_tokens * addr_dim] is optional (pass NULL / 0 for IDF-only). */
int q4_mokv_router_add_expert(q4_mokv_router_t *router,
                              const char *mem_id,
                              const int32_t *token_ids,
                              uint32_t n_tokens,
                              const float *key_matrix_f32,
                              uint32_t n_key_tokens,
                              uint32_t addr_dim,
                              double timestamp,
                              const char *namespace_name,
                              const char *source);

bool q4_mokv_router_remove_expert(q4_mokv_router_t *router, const char *mem_id);

/* Execute one routing step (step-0 sliding-window scan or decode rolling-window scan).
 * query_embeddings [n_query_embs * emb_dim], open_prompt_tokens, namespace_filter,
 * and state are all optional (pass NULL when unused). */
int q4_mokv_router_route(const q4_mokv_router_t *router,
                         const int32_t *query_tokens,
                         uint32_t n_query_tokens,
                         const float *query_embeddings,
                         uint32_t n_query_embs,
                         uint32_t emb_dim,
                         const int32_t *open_prompt_tokens,
                         uint32_t n_open_prompt_tokens,
                         const char *namespace_filter,
                         q4_mokv_decode_state_t *state,
                         bool is_step0,
                         q4_mokv_route_decision_t *out_dec);

/* =========================================================================
 * 6. Sharded Atomic Disk Store (Superseding, Exact Unlearning & Elastic LRU)
 * ========================================================================= */

typedef struct q4_mokv_store_config {
    const char *root_dir;
    uint8_t     model_identify[Q4_MOKV_MODEL_ID_BYTES];
    uint64_t    lru_max_bytes;     /* Default: 16 MiB (4 MiB on 8 GB, 0 = disk-only) */
    double      supersede_jaccard; /* Default: 0.70 (0.0 disables near-dup superseding) */
} q4_mokv_store_config_t;

typedef struct q4_mokv_meta {
    char     mem_id[Q4_MOKV_MEM_ID_MAX_LEN + 1u];
    char     namespace_name[64];
    char     source[128];
    double   timestamp;
    char    *text;       /* Optional UTF-8 text (owned) */
    size_t   text_len;
    int32_t *token_ids;  /* Optional token IDs (owned) */
    uint32_t n_tokens;
} q4_mokv_meta_t;

typedef struct q4_mokv_store_stats {
    uint32_t disk_experts;
    uint32_t lru_entries;
    uint64_t lru_bytes;
    uint64_t lru_max_bytes;
    uint64_t lru_hits;
    uint64_t lru_misses;
    uint64_t lru_evictions;
    uint64_t upserts;
    uint64_t superseded_count;
    uint64_t forgets;
    uint64_t trims;
    uint64_t trim_bytes_reclaimed;
} q4_mokv_store_stats_t;

typedef struct q4_mokv_store q4_mokv_store_t;

void q4_mokv_meta_free(q4_mokv_meta_t *meta);
bool q4_mokv_validate_mem_id(const char *mem_id);

/* Derive deterministic 32-hex-char mem_id from key_matrix + seq_len (matching store.py). */
void q4_mokv_derive_mem_id(const q4_mokv_snapshot_t *snap,
                           char out_mem_id[33]);

q4_mokv_store_t *q4_mokv_store_open(const q4_mokv_store_config_t *cfg);
void             q4_mokv_store_close(q4_mokv_store_t *store);

/* Atomic upsert (.tmp -> fsync -> rename) + optional near-duplicate superseding.
 * If mem_id_in == NULL, derives mem_id deterministically via q4_mokv_derive_mem_id.
 * Writes resolved ID to out_mem_id[65] and superseded count to out_n_superseded (optional). */
int q4_mokv_store_upsert(q4_mokv_store_t *store,
                         const q4_mokv_snapshot_t *snap,
                         const char *mem_id_in,
                         const q4_mokv_meta_t *meta,
                         char out_mem_id[Q4_MOKV_MEM_ID_MAX_LEN + 1u],
                         size_t *out_file_bytes,
                         uint32_t *out_n_superseded);

/* Atomic parent-source retirement: deletes all prior experts matching (namespace, source)
 * except any IDs listed in exclude_ids[0..n_exclude-1]. Returns count deleted, or -1 on error. */
int q4_mokv_store_remove_by_source(q4_mokv_store_t *store,
                                   const char *namespace_name,
                                   const char *source,
                                   const char *const *exclude_ids,
                                   uint32_t n_exclude);

/* Load snapshot from LRU cache or sharded disk path (deep-copied into out_snap). */
int q4_mokv_store_load(q4_mokv_store_t *store,
                       const char *mem_id,
                       q4_mokv_snapshot_t *out_snap);

/* Load sidecar metadata (returns 1 if present, 0 if absent, -1 on error). */
int q4_mokv_store_load_meta(q4_mokv_store_t *store,
                            const char *mem_id,
                            q4_mokv_meta_t *out_meta);

/* Instant exact unlearning: deletes .mokv + .meta from disk and evicts from LRU.
 * Returns true if at least one artifact existed and was deleted. */
bool q4_mokv_store_forget(q4_mokv_store_t *store, const char *mem_id);

/* List valid mem_ids under this model namespace (optionally filtered by namespace_filter).
 * Caller frees (*out_ids) with free(). */
int q4_mokv_store_list_ids(q4_mokv_store_t *store,
                           const char *namespace_filter,
                           char (**out_ids)[Q4_MOKV_MEM_ID_MAX_LEN + 1u],
                           uint32_t *out_count);

/* Elastic trim: immediately drops all in-RAM LRU snapshots (<1 ms), returning bytes freed. */
uint64_t q4_mokv_store_elastic_trim(q4_mokv_store_t *store);
void     q4_mokv_store_get_stats(const q4_mokv_store_t *store, q4_mokv_store_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_MOKV_H */
