/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_reflex.h — Standalone Bare-Metal ARM64 I8MM + SDOT Tier-0 Reflex Runtime API
 *
 * Zero-dependency ISO C11 + AArch64 assembly runtime for Qwen3.5-0.8B
 * (18 Gated DeltaNet [FP32 state S] + 6 GQA, 64K-pruned Q8 LM head + W4_G64/Q4_0 body,
 * ~380 MB RSS, 0% Hexagon NPU / VTCM lock).
 *
 * Key systems features:
 *   - Load-time ARMv8-A HW SHA-256 + header CRC32 + strict bounds verification
 *   - 2p-4p mid-core pinning (sched_setaffinity cores [2..5] on 8-core Snapdragon SoCs)
 *   - Multi-slot lightweight state pool (1..4 hot slots sharing 1x mmap weights, < 0.05 ms switch)
 *   - Dynamic LPDDR5X Bus-Contention Token Pacer (q4_reflex_set_tps_cap / set_bus_pace)
 *   - Per-layer lock-free atomic preempt/cancel (< 1 ms abort + interruptible pacer sleep)
 *   - Zero-malloc fast intent/tool JSON router ({"route":"...","handle":"..."})
 *   - Strictly zero-malloc single-token decode (all states/scratch pre-allocated at open)
 */

#ifndef Q4_REFLEX_H
#define Q4_REFLEX_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_reflex_format.h"
#include "q4_reflex_fastpath.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Return Codes & CPU Backend Identification
 * ========================================================================= */

typedef enum q4_reflex_rc_e {
    Q4_RF_OK          =  0,
    Q4_RF_ERR_ARG     = -1,
    Q4_RF_ERR_IO      = -2,
    Q4_RF_ERR_FORMAT  = -3,
    Q4_RF_ERR_SHA256  = -4,
    Q4_RF_ERR_CRC32   = -5,
    Q4_RF_ERR_OOM     = -6,
    Q4_RF_ERR_CTX     = -7,
    Q4_RF_ERR_UNSUP   = -8,
    Q4_RF_ERR_CANCEL  = -9,
    Q4_RF_ERR_FULL    = -10,
    Q4_RF_ERR_STATE   = -11
} q4_reflex_rc_t;

typedef enum q4_reflex_backend_e {
    Q4_RF_BACKEND_SCALAR     = 0,
    Q4_RF_BACKEND_ARM64_SDOT = 1,
    Q4_RF_BACKEND_ARM64_I8MM = 2
} q4_reflex_backend_t;

/* Default 2p-4p mid-core affinity mask: cores 2, 3, 4, 5 (bits 2..5 = 0x3C) */
#define Q4_RF_DEFAULT_MID_CORE_MASK  0x3Cu
#define Q4_RF_DEFAULT_THREADS        4u

/* Multi-slot lightweight state pool capacity (1..4 hot resident slots):
 *   Slot 0 = Always-On User Voice/Chat (auto-created & selected at open)
 *   Slot 1 = Background CUA / Screen Watchdog
 *   Slot 2 = Notification / MCP Triage
 *   Slot 3 = Fast Intent Router */
#define Q4_RF_MAX_SLOTS              4u

typedef struct q4_reflex_slot {
    int32_t  slot_id;              /* 0..Q4_RF_MAX_SLOTS-1 */
    bool     in_use;
    bool     is_active;
    uint32_t pos;                  /* per-slot sequence position */
    uint64_t state_bytes;          /* GDN FP32 S_mat + conv_hist + GQA KV bytes */
    uint64_t last_active_ns;       /* monotonic timestamp of last select/step */
} q4_reflex_slot_t;

/* =========================================================================
 * Configuration, Telemetry & Sampling Structures
 * ========================================================================= */

typedef struct q4_reflex_cfg {
    uint32_t num_threads;          /* 0 => default 4 (clamped to [1..8]) */
    uint32_t max_context_len;      /* 0 => min(header.max_context_len, 4096) */
    uint64_t core_affinity_mask;   /* 0 => default 0x3C (mid cores [2..5] when online); ~0ULL = unpinned */
    float    bus_pace_max_tok_s;   /* 0.0f => unthrottled; >0.0f => cap decode tok/s (e.g. 15..20 during NPU DiT) */
    bool     verify_sha256;        /* default true: enforce payload SHA-256 at load */
    bool     use_mmap;             /* default true: MAP_PRIVATE mmap with pread fallback */
    bool     kv_fp16;              /* default true: FP16 GQA KV cache (false = FP32) */
} q4_reflex_cfg_t;

#define Q4_RF_MAX_STOP_TOKENS       8u
#define Q4_RF_QWEN35_EOS_TOKEN_ID   248044
#define Q4_RF_QWEN35_IM_END_ID      248046

typedef struct q4_reflex_sample_cfg {
    float    temperature;          /* <= 0.0f => exact greedy argmax */
    uint32_t top_k;                /* 0 => disabled */
    float    top_p;                /* <= 0.0f or >= 1.0f => disabled */
    uint64_t seed;                 /* SplitMix64 seed */
    /* Extra stop tokens & repetition / loop guards (zero-initialized = safe defaults) */
    int32_t  stop_token_ids[Q4_RF_MAX_STOP_TOKENS];
    uint32_t n_stop_tokens;        /* 0 => default (hdr.eos_token_id + Qwen3.5 <|im_end|> 248046) */
    float    repeat_penalty;       /* <= 1.0f (incl. 0.0f) => disabled; > 1.0f penalizes recent tokens */
    uint32_t repeat_last_n;        /* 0 => default 64 when repeat_penalty > 1.0f */
    bool     ignore_eos;           /* true => ignore EOS, <|im_end|>, and stop_token_ids */
    bool     disable_loop_guard;   /* true => disable degenerate n-gram repetition loop stop */
} q4_reflex_sample_cfg_t;

typedef struct q4_reflex_stats {
    double   load_ms;
    double   sha256_ms;
    double   prefill_ms;
    double   decode_ms;
    double   paced_sleep_ms;
    double   prefill_tok_s;
    double   decode_tok_s;         /* effective wall tok/s including pacer sleeps */
    double   decode_compute_tok_s; /* pure compute tok/s excluding pacer sleeps */
    float    bus_pace_max_tok_s;
    uint32_t prefill_tokens;
    uint32_t decode_tokens;
    uint32_t pos;                  /* current sequence position */
    uint32_t num_threads;
    uint64_t applied_core_mask;
    uint64_t model_file_bytes;
    uint64_t state_alloc_bytes;
    uint64_t scratch_alloc_bytes;
    uint64_t decode_alloc_count;   /* MUST remain 0 during decode (zero-malloc guarantee) */
    bool     sha256_hw_used;
    bool     sha256_verified;
    char     backend_name[32];
    int32_t  active_slot;          /* currently selected slot ID [0..Q4_RF_MAX_SLOTS-1] */
    uint32_t live_slots;           /* number of resident slots currently allocated [1..4] */
    uint64_t slot_switches;        /* total O(1) slot pointer swaps */
    uint64_t last_slot_switch_ns;  /* measured wall time of most recent slot switch */
    uint64_t cancel_aborts;        /* total cooperative per-layer / sleep cancel aborts */
} q4_reflex_stats_t;

typedef struct q4_reflex_engine q4_reflex_engine_t;

/* Optional streaming token callback (return false to stop generation early) */
typedef bool (*q4_reflex_token_cb)(int32_t canonical_token_id,
                                   uint32_t step_idx,
                                   void *user);

/* Optional per-layer hook invoked at the start of every transformer layer
 * (before the lock-free atomic cancel check; NULL in normal inference). */
typedef void (*q4_reflex_layer_cb)(uint32_t layer_idx,
                                   uint32_t num_layers,
                                   void *user);

/* =========================================================================
 * Public Engine Lifecycle & Inference API (q4_reflex_engine.c)
 * ========================================================================= */

void q4_reflex_cfg_default(q4_reflex_cfg_t *cfg);
void q4_reflex_sample_cfg_default(q4_reflex_sample_cfg_t *scfg);

int  q4_reflex_open(const char *q4rf_path,
                    const q4_reflex_cfg_t *cfg_opt,
                    q4_reflex_engine_t **out_eng,
                    char *err_buf,
                    size_t err_cap);
void q4_reflex_close(q4_reflex_engine_t *eng);

/* Reset active slot's GDN FP32 states, conv1d histories, GQA KV caches & position to 0 (0 mallocs) */
void q4_reflex_reset(q4_reflex_engine_t *eng);

/* Multi-slot state pool API (1..4 independent resident states sharing 1x mmap weights):
 *   - Slot 0 is automatically created and selected in q4_reflex_open().
 *   - q4_reflex_slot_select() is an O(1) pointer swap (< 0.05 ms, 0 mallocs).
 *   - q4_reflex_slot_reset() zeroes only the target slot's recurrent/KV state (0 mallocs).
 *   - q4_reflex_slot_destroy() frees a slot's state (cannot destroy the final remaining slot). */
int      q4_reflex_slot_create(q4_reflex_engine_t *eng, int32_t *out_slot_id);
int      q4_reflex_slot_reset(q4_reflex_engine_t *eng, int32_t slot_id);
int      q4_reflex_slot_select(q4_reflex_engine_t *eng, int32_t slot_id);
int      q4_reflex_slot_destroy(q4_reflex_engine_t *eng, int32_t slot_id);
int32_t  q4_reflex_slot_active(const q4_reflex_engine_t *eng);
uint32_t q4_reflex_slot_count(const q4_reflex_engine_t *eng);
int      q4_reflex_slot_get_info(const q4_reflex_engine_t *eng,
                                 int32_t slot_id,
                                 q4_reflex_slot_t *out_info);

/* Thread-safe dynamic LPDDR5X bus-contention token pacer:
 *   max_tps <= 0.0f  -> unthrottled (110-160+ tok/s when NPU idle)
 *   max_tps = 15..20 -> <= 17% DRAM BW cap while Hexagon HMX DiT runs
 *   max_tps = 10..12 -> Adreno VAE coexistence cap */
int   q4_reflex_set_bus_pace(q4_reflex_engine_t *eng, float max_tok_s);
float q4_reflex_get_bus_pace(const q4_reflex_engine_t *eng);
int   q4_reflex_set_tps_cap(q4_reflex_engine_t *eng, float max_tps);
float q4_reflex_get_tps_cap(const q4_reflex_engine_t *eng);

/* Dynamic mid-core affinity update (returns effective applied CPU mask) */
int   q4_reflex_set_core_affinity(q4_reflex_engine_t *eng,
                                  uint64_t core_mask,
                                  uint64_t *out_applied_mask);

/* Lock-free atomic preempt/cancel (checked before EVERY layer & during paced sleep, < 1 ms abort) */
void  q4_reflex_cancel(q4_reflex_engine_t *eng);
void  q4_reflex_clear_cancel(q4_reflex_engine_t *eng);
bool  q4_reflex_is_canceled(const q4_reflex_engine_t *eng);
void  q4_reflex_set_layer_cb(q4_reflex_engine_t *eng, q4_reflex_layer_cb cb, void *user);

/* Multi-token prefill: processes token_ids[0..n_tokens-1] (canonical Qwen4 IDs).
 * Computes LM-head logits for the LAST token into internal logits buffer (and copies
 * to out_logits_opt if non-NULL; length = header.pruned_vocab_size). */
int  q4_reflex_prefill(q4_reflex_engine_t *eng,
                       const int32_t *token_ids,
                       uint32_t n_tokens,
                       float *out_logits_opt,
                       uint32_t logits_cap);

/* Single-token decode step (STRICTLY ZERO MALLOC):
 * Processes canonical token_id, applies bus pacer if enabled, computes logits,
 * and returns next sampled canonical token ID in *out_next_token (if non-NULL). */
int  q4_reflex_step(q4_reflex_engine_t *eng,
                    int32_t token_id,
                    const q4_reflex_sample_cfg_t *sample_opt,
                    float *out_logits_opt,
                    uint32_t logits_cap,
                    int32_t *out_next_token);

/* End-to-end prefill + autoregressive decode loop */
int  q4_reflex_generate(q4_reflex_engine_t *eng,
                        const int32_t *prompt_ids,
                        uint32_t n_prompt,
                        uint32_t max_new_tokens,
                        const q4_reflex_sample_cfg_t *sample_opt,
                        q4_reflex_token_cb cb_opt,
                        void *cb_user,
                        int32_t *out_tokens,
                        uint32_t *out_n_generated);

/* Inspection & telemetry helpers */
void q4_reflex_get_header(const q4_reflex_engine_t *eng, q4_rf_header_t *out_hdr);
void q4_reflex_get_stats(const q4_reflex_engine_t *eng, q4_reflex_stats_t *out_stats);
const char *q4_reflex_last_error(const q4_reflex_engine_t *eng);
int32_t q4_reflex_pruned_to_canonical(const q4_reflex_engine_t *eng, uint32_t pruned_idx);
int32_t q4_reflex_canonical_to_pruned(const q4_reflex_engine_t *eng, int32_t canonical_id);
const float *q4_reflex_logits_ptr(const q4_reflex_engine_t *eng, uint32_t *out_len);
char *q4_reflex_format_stats_json(const q4_reflex_engine_t *eng);

/* =========================================================================
 * Zero-Alloc Fast Intent/Tool Router JSON Mode
 *   Exact output schema:
 *     {"route":"tier0|tier1|mcp|media","handle":"@pc|@me|none"}
 * ========================================================================= */

typedef enum q4_rf_route_e {
    Q4_RF_ROUTE_TIER0 = 0, /* "tier0" — answer directly on CPU Reflex */
    Q4_RF_ROUTE_TIER1 = 1, /* "tier1" — escalate to Tier-1 Hexagon Qwen4 */
    Q4_RF_ROUTE_MCP   = 2, /* "mcp"   — dispatch to remote MCP @handle */
    Q4_RF_ROUTE_MEDIA = 3, /* "media" — escalate to Tier-2 FLUX/Ming/OCR */
    Q4_RF_ROUTE_COUNT = 4
} q4_rf_route_t;

typedef enum q4_rf_handle_e {
    Q4_RF_HANDLE_PC    = 0, /* "@pc"  */
    Q4_RF_HANDLE_ME    = 1, /* "@me"  */
    Q4_RF_HANDLE_NONE  = 2, /* "none" */
    Q4_RF_HANDLE_COUNT = 3
} q4_rf_handle_t;

typedef enum q4_rf_router_stage_e {
    Q4_RF_RSTAGE_ROUTE  = 0,
    Q4_RF_RSTAGE_HANDLE = 1,
    Q4_RF_RSTAGE_DONE   = 2
} q4_rf_router_stage_t;

#define Q4_RF_ROUTE_JSON_MIN_CAP 64u

typedef struct q4_rf_json_router {
    int32_t              route_canon_toks[Q4_RF_ROUTE_COUNT];
    int32_t              handle_canon_toks[Q4_RF_HANDLE_COUNT];
    q4_rf_router_stage_t stage;
    q4_rf_route_t        route;
    q4_rf_handle_t       handle;
    float                route_prob;
    float                handle_prob;
    bool                 enforce_none_for_local;
} q4_rf_json_router_t;

typedef struct q4_rf_route_result {
    q4_rf_route_t  route;
    q4_rf_handle_t handle;
    int32_t        route_token_id;
    int32_t        handle_token_id;
    float          route_prob;
    float          handle_prob;
    double         elapsed_ms;
    char           json[Q4_RF_ROUTE_JSON_MIN_CAP];
} q4_rf_route_result_t;

const char *q4_reflex_route_name(q4_rf_route_t route);
const char *q4_reflex_handle_name(q4_rf_handle_t handle);

int  q4_reflex_router_init(q4_rf_json_router_t *r,
                           const int32_t route_canon_toks[Q4_RF_ROUTE_COUNT],
                           const int32_t handle_canon_toks[Q4_RF_HANDLE_COUNT],
                           bool enforce_none_for_local);
int  q4_reflex_router_mask_logits(const q4_reflex_engine_t *eng,
                                  const q4_rf_json_router_t *r,
                                  float *logits,
                                  uint32_t n_logits);
int  q4_reflex_router_step_logits(const q4_reflex_engine_t *eng,
                                  q4_rf_json_router_t *r,
                                  const float *logits,
                                  uint32_t n_logits,
                                  int32_t *out_selected_canon_tok);
int  q4_reflex_router_format_json(const q4_rf_json_router_t *r,
                                  char *out_buf,
                                  size_t out_cap);
int  q4_reflex_router_validate_json(const char *json,
                                    q4_rf_route_t *out_route,
                                    q4_rf_handle_t *out_handle);
int  q4_reflex_route_intent(q4_reflex_engine_t *eng,
                            const int32_t *prompt_ids,
                            uint32_t n_prompt,
                            const int32_t route_canon_toks[Q4_RF_ROUTE_COUNT],
                            const int32_t handle_canon_toks[Q4_RF_HANDLE_COUNT],
                            bool enforce_none_for_local,
                            q4_rf_route_result_t *out_res);

/* =========================================================================
 * CPU Detection, Thread Pool, Timing, SHA-256, CRC32 & Math (q4_reflex_math.c)
 * ========================================================================= */

q4_reflex_backend_t q4_reflex_detect_backend(void);
const char         *q4_reflex_backend_name(q4_reflex_backend_t b);
bool                q4_reflex_has_hw_sha256(void);
uint64_t            q4_reflex_now_ns(void);
void                q4_reflex_sleep_ns(uint64_t ns);

/* FIPS 180-4 SHA-256 (ARMv8-A HW crypto accelerated when available) & CRC32 */
typedef struct q4_rf_sha256_ctx {
    uint32_t state[8];
    uint64_t total_bytes;
    uint8_t  buf[64];
    size_t   buf_len;
    bool     use_hw;
} q4_rf_sha256_ctx_t;

void     q4_rf_sha256_init(q4_rf_sha256_ctx_t *ctx);
void     q4_rf_sha256_update(q4_rf_sha256_ctx_t *ctx, const void *data, size_t len);
void     q4_rf_sha256_final(q4_rf_sha256_ctx_t *ctx, uint8_t out_digest[32]);
void     q4_rf_sha256_buf(const void *data, size_t len, uint8_t out_digest[32], bool *out_hw_used);
uint32_t q4_rf_crc32(uint32_t crc_init, const void *data, size_t len);

/* IEEE-754 binary16 <-> float32 exact conversions */
float    q4_rf_fp16_to_f32(uint16_t h);
uint16_t q4_rf_f32_to_fp16(float f);

/* Thread pool with mid-core affinity pinning */
typedef struct q4_rf_tpool q4_rf_tpool_t;
typedef void (*q4_rf_par_fn)(void *arg, uint32_t tid, uint32_t n_threads);

q4_rf_tpool_t *q4_rf_tpool_create(uint32_t num_threads,
                                  uint64_t core_affinity_mask,
                                  uint64_t *out_applied_mask);
void           q4_rf_tpool_destroy(q4_rf_tpool_t *pool);
uint32_t       q4_rf_tpool_size(const q4_rf_tpool_t *pool);
int            q4_rf_tpool_set_affinity(q4_rf_tpool_t *pool,
                                        uint64_t core_affinity_mask,
                                        uint64_t *out_applied_mask);
void           q4_rf_tpool_run(q4_rf_tpool_t *pool,
                               uint32_t n_tasks,
                               q4_rf_par_fn fn,
                               void *arg);

/* Pre-allocated zero-malloc GEMM/GEMV scratch buffer */
typedef struct q4_rf_gemm_scratch {
    int8_t *a_q8;          /* quantized activations [max_M * max_K_pad] */
    float  *a_scales;      /* per-row or per-group scales */
    size_t  a_q8_cap;
    size_t  a_scales_cap;
    int8_t *tile_bufs;     /* per-thread SMMLA/SDOT pack scratch [max_threads * tile_stride] */
    size_t  tile_stride;   /* bytes per thread */
    uint32_t max_threads;
} q4_rf_gemm_scratch_t;

int  q4_rf_gemm_scratch_init(q4_rf_gemm_scratch_t *sc,
                             uint32_t max_threads,
                             uint32_t max_M,
                             uint32_t max_K);
void q4_rf_gemm_scratch_free(q4_rf_gemm_scratch_t *sc);

/* Quantization packers (also used by offline tools & host unit tests) */
int  q4_rf_quantize_q8_row(const float *w_f32, uint32_t rows, uint32_t cols, uint8_t *dst);
int  q4_rf_quantize_w4_g64(const float *w_f32, uint32_t rows, uint32_t cols, uint8_t *dst);
int  q4_rf_quantize_q4_0(const float *w_f32, uint32_t rows, uint32_t cols, uint8_t *dst);
int  q4_rf_dequantize_row(uint32_t qtype, const uint8_t *w_data, uint32_t row,
                          uint32_t rows, uint32_t cols, float *out_f32);

/* Core quantized linear projection:
 *   Y[m, n] = (accum ? Y[m, n] : 0) + sum_k X[m, k] * dequant(W[n, k])
 * Strictly zero-malloc when scratch is pre-allocated! */
int  q4_rf_linear(q4_rf_tpool_t *pool,
                  q4_reflex_backend_t backend,
                  q4_rf_gemm_scratch_t *scratch,
                  const float *X,         /* [M, K] */
                  uint32_t qtype,
                  const uint8_t *W,       /* [N, K] quantized payload */
                  float *Y,               /* [M, N] */
                  uint32_t M,
                  uint32_t N,
                  uint32_t K,
                  bool accum);

/* Fused SwiGLU projection in a single activation quant + single parallel barrier:
 *   Out[m, n] = SiLU((X @ W_gate^T)[m, n]) * (X @ W_up^T)[m, n]
 * Strictly zero-malloc when scratch is pre-allocated. */
int  q4_rf_linear_fused_swiglu(q4_rf_tpool_t *pool,
                               q4_reflex_backend_t backend,
                               q4_rf_gemm_scratch_t *scratch,
                               const float *X,          /* [M, K] */
                               uint32_t qtype,
                               const uint8_t *W_gate,   /* [N, K] */
                               const uint8_t *W_up,     /* [N, K] */
                               float *Out,              /* [M, N] */
                               float *Tmp_up,           /* [M, N] scratch (used if M > 1) */
                               uint32_t M,
                               uint32_t N,
                               uint32_t K);

/* Fused multi-projection sharing identical input X [M, K] and identical qtype
 * (up to 3 projections in ONE activation quantization + ONE parallel barrier). */
typedef struct q4_rf_linear_proj {
    const uint8_t *W;
    float         *Y;
    uint32_t       N;
    bool           accum;
} q4_rf_linear_proj_t;

int  q4_rf_linear_multi(q4_rf_tpool_t *pool,
                        q4_reflex_backend_t backend,
                        q4_rf_gemm_scratch_t *scratch,
                        const float *X,         /* [M, K] */
                        uint32_t qtype,
                        uint32_t M,
                        uint32_t K,
                        const q4_rf_linear_proj_t *projs,
                        uint32_t n_projs);

/* Exact sparse-row M=1 projection (computes ONLY row_indices[0..n_rows-1] of W[N_total, K]).
 * Used by q4_reflex_route_intent() to avoid scanning all 65,536 LM-head rows! */
int  q4_rf_linear_sparse_rows(q4_rf_gemm_scratch_t *scratch,
                              const float *X,           /* [K] */
                              uint32_t qtype,
                              const uint8_t *W,         /* [N_total, K] */
                              uint32_t N_total,
                              uint32_t K,
                              const uint32_t *row_indices,
                              uint32_t n_rows,
                              float *out_vals);

/* Fast SIMD vector FP16/FP32 dot, AXPY & bulk conversion primitives (base ARMv8.0-A safe) */
float q4_rf_dot_f32_f32(const float *a, const float *b, uint32_t n);
void  q4_rf_axpy_f32_f32(float *dst, float scale, const float *src, uint32_t n);
float q4_rf_dot_f32_f16(const float *a, const uint16_t *b, uint32_t n);
void  q4_rf_axpy_f32_f16(float *dst, float scale, const uint16_t *src, uint32_t n);
void  q4_rf_fp16_to_f32_vec(const uint16_t *src, float *dst, uint32_t n);
void  q4_rf_f32_to_fp16_vec(const float *src, uint16_t *dst, uint32_t n);
void  q4_rf_rope_neox_apply_cs(float *x, uint32_t rot_dim,
                               const float *cos_tbl, const float *sin_tbl);

/* Core neural primitives (NEON / scalar) */
void q4_rf_rmsnorm(const float *x, const float *gamma, float *y,
                   uint32_t dim, float eps, bool plus_one);
void q4_rf_l2norm(const float *x, float *y, uint32_t dim, float eps);
void q4_rf_silu_mul(const float *gate, const float *up, float *out, uint32_t n);
float q4_rf_silu_scalar(float x);
float q4_rf_sigmoid_scalar(float x);
float q4_rf_softplus_scalar(float x);
void q4_rf_rope_neox_partial(float *x, uint32_t n_heads, uint32_t head_dim,
                             uint32_t rot_dim, uint32_t pos, float rope_theta);

/* Gated DeltaNet single-token step (strictly FP32 state S[hv, dk, dv]!) */
void q4_rf_gdn_step_f32(float *S_mat,           /* [hv, dk, dv] FP32 in/out */
                        float *conv_hist,       /* [2*hk*dk + hv*dv, conv_k-1] FP32 in/out */
                        const float *qkv_in,    /* [2*hk*dk + hv*dv] */
                        const float *z_in,      /* [hv * dv] */
                        const float *beta_raw,  /* [hv] */
                        const float *alpha_raw, /* [hv] */
                        const float *conv_w,    /* [2*hk*dk + hv*dv, conv_k] */
                        const float *ssm_a,     /* [hv] (already -exp(A_log)) */
                        const float *dt_bias,   /* [hv] */
                        const float *ssm_norm,  /* [dv] */
                        float *out_y,           /* [hv * dv] */
                        float *tmp_h,           /* scratch [2*hk*dk + hv*dv] */
                        uint32_t hk,
                        uint32_t hv,
                        uint32_t dk,
                        uint32_t dv,
                        uint32_t conv_k,
                        float eps,
                        bool gate_sigmoid,
                        bool pair_grouped);

/* L1D-cache-blocked tiled multi-token Gated DeltaNet recurrence (EG-A6):
 *   - Strictly FP32 state S[hv, dk, dv] (NEVER FP16/BF16!)
 *   - Parallelized across independent hv heads via pool (NULL => 1T inline)
 *   - Tiles S across DV_TILE=16 (64 B = 1 cache line, 4 NEON regs) & DK_TILE=32 blocks;
 *     for T >= 2 and dk <= 256, packs each [dk, 16] strip (8 KiB @ dk=128) contiguously
 *     into L1D ONCE across up to 64 tokens (zero L1D set conflicts, up to T x less DRAM BW)
 *   - Strictly zero heap allocations (caller supplies tmp_h[T * (2*hk*dk + hv*dv)]). */
void q4_rf_gdn_chunk_f32(q4_rf_tpool_t *pool,
                         float *S_mat,           /* [hv, dk, dv] FP32 in/out */
                         float *conv_hist,       /* [2*hk*dk + hv*dv, conv_k-1] FP32 in/out */
                         const float *qkv_in,    /* [T, 2*hk*dk + hv*dv] */
                         const float *z_in,      /* [T, hv * dv] */
                         const float *beta_raw,  /* [T, hv] */
                         const float *alpha_raw, /* [T, hv] */
                         const float *conv_w,    /* [2*hk*dk + hv*dv, conv_k] */
                         const float *ssm_a,     /* [hv] (already -exp(A_log)) */
                         const float *dt_bias,   /* [hv] */
                         const float *ssm_norm,  /* [dv] */
                         float *out_y,           /* [T, hv * dv] */
                         float *tmp_h,           /* scratch [T * (2*hk*dk + hv*dv)] */
                         uint32_t T,
                         uint32_t hk,
                         uint32_t hv,
                         uint32_t dk,
                         uint32_t dv,
                         uint32_t conv_k,
                         float eps,
                         bool gate_sigmoid,
                         bool pair_grouped);

/* Hand-written ARM64 assembly microkernels (asm/reflex_gemm_aarch64.S) */
#if defined(__aarch64__)
void q4rf_gemm_i8_smmla_aarch64(const int8_t *a_pack,
                                const int8_t *b_pack,
                                float *c_out,
                                uint32_t k_blocks8,
                                size_t ldc_floats,
                                const float *a_scales,
                                const float *b_scales,
                                uint32_t accum);

void q4rf_gemm_i8_sdot_aarch64(const int8_t *a_pack,
                               const int8_t *b_pack,
                               float *c_out,
                               uint32_t k_blocks4,
                               size_t ldc_floats,
                               const float *a_scales,
                               const float *b_scales,
                               uint32_t accum);

void q4rf_gemv_q8_sdot_aarch64(const int8_t *w_base,
                               size_t row_stride,
                               const int8_t *x_q8,
                               uint32_t k_blocks16,
                               float a_scale,
                               const float *b_scales4,
                               float *out4,
                               uint32_t accum);

void q4rf_gemv_w4g64_sdot_aarch64(const uint8_t *w_base,
                                  size_t row_stride_bytes,
                                  const int8_t *x_q8,
                                  const float *x_scales,
                                  uint32_t n_groups64,
                                  float *out4,
                                  uint32_t accum);

void q4rf_gemv_q4_0_sdot_aarch64(const uint8_t *w_base,
                                 size_t row_stride_bytes,
                                 const int8_t *x_q8,
                                 const float *x_scales,
                                 uint32_t n_groups32,
                                 float *out4,
                                 uint32_t accum);

void q4rf_sha256_blocks_arm64(uint32_t state[8],
                              const uint8_t *data,
                              size_t nblocks,
                              const uint32_t k_tbl[64]);
#endif

#ifdef __cplusplus
}
#endif

#endif /* Q4_REFLEX_H */
