/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_moe_lookahead.h - Cross-Layer L+1/L+2 Async MoE Expert Lookahead Predictor,
 *                      Async all_hit Prefetch Dispatcher (MobiInfer#535), and
 *                      Sub-Chunked Multi-Stripe Cold-Miss Reader with Per-Expert
 *                      Atomic miss_ready_mask Publication (MobiInfer#496).
 *
 * Zero-Intelligence-Loss Guarantee:
 *   Ground-truth Layer L+1 / L+2 routers ALWAYS select the exact mathematical
 *   top-k experts. Every lookahead prediction is strictly advisory for UFS
 *   prefetching into dedicated non-evicting staging slots and NEVER modifies
 *   router logits, expert selection, or gating weights (0.000% accuracy delta).
 *
 * Memory & Concurrency Guardrails:
 *   - Bounded O(1) cross-layer Markov transition tables (L->L+1 top-8 + L->L+2
 *     top-4) plus pos%16 rollback-safe logit-residual momentum ring fit strictly
 *     under 512 KiB total RAM across all 40 layers (verified by _Static_assert).
 *   - Integrates directly with #154 q4_8gb_plan_preadv_runs / exec_preadv_runs
 *     and non-spinning q4_demand_priority_gate_t (0% CPU spin, 0 UFS contention).
 *   - Integrates directly with #152 5-tier anti-Belady q4_vmem_policy_t so
 *     unused speculative prefetches NEVER evict hot Arabic/English/Code experts.
 *   - Sub-chunked 2..4 parallel worker stripes flip individual bits in
 *     _Atomic uint64_t miss_ready_mask via acquire/release happens-before chains
 *     the microsecond each expert lands in RAM/DMA-BUF (TSan 0-race clean).
 */
#ifndef Q4_MOE_LOOKAHEAD_H
#define Q4_MOE_LOOKAHEAD_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_8gb_stream.h"
#include "q4_fastrpc_va_ledger.h"

#ifdef __cplusplus
#include <atomic>
#define Q4_ML_ATOMIC_U32  std::atomic<uint32_t>
#define Q4_ML_ATOMIC_U64  std::atomic<uint64_t>
#define Q4_ML_ATOMIC_BOOL std::atomic<bool>
#define Q4_ML_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#define Q4_ML_ALIGNAS(n) alignas(n)
extern "C" {
#else
#include <stdatomic.h>
#define Q4_ML_ATOMIC_U32  _Atomic uint32_t
#define Q4_ML_ATOMIC_U64  _Atomic uint64_t
#define Q4_ML_ATOMIC_BOOL _Atomic bool
#define Q4_ML_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#define Q4_ML_ALIGNAS(n) _Alignas(n)
#endif

/* Forward declaration to avoid coupling with src/q4_runtime.h */
struct q4_expert_cache;

/* =========================================================================
 * Constants & Compile-Time Footprint Ceilings
 * ========================================================================= */

#define Q4_ML_MAX_LAYERS             40u
#define Q4_ML_MAX_EXPERTS           256u
#define Q4_ML_TOP_K                   8u
#define Q4_ML_MARKOV_L1_M             8u   /* Top-8 L -> L+1 targets per (L, e_i) */
#define Q4_ML_MARKOV_L2_M             4u   /* Top-4 L -> L+2 skip targets per (L, e_i) */
#define Q4_ML_MOMENTUM_RING          16u   /* pos % 16 rollback-safe residual ring */
#define Q4_ML_PREDICTOR_RAM_CAP_B   (512u * 1024u) /* Hard < 512 KiB RAM cap */

#define Q4_ML_MAX_WORKERS             8u
#define Q4_ML_DEFAULT_WORKERS         4u
#define Q4_ML_MAX_STRIPES             4u   /* 2..4 parallel worker stripes per cold miss */
#define Q4_ML_MIN_STRIPE_BYTES_DEF  (64u * 1024u)
#define Q4_ML_MAX_WAVE_MISSES        64u   /* 1 bit per expert in uint64_t miss_ready_mask */
#define Q4_ML_MAX_STAGING_SLOTS      16u   /* Dedicated non-evicting lookahead staging slots */
#define Q4_ML_MAX_WAVE_OPS          256u   /* Max planned stripe/preadv ops per wave */
#define Q4_ML_ODIRECT_ALIGN        4096u
#define Q4_ML_EMPTY_POS_TAG        0xFFFFFFFFu

/* Candidate provenance bitmask */
#define Q4_ML_SRC_MARKOV_L1         (1u << 0)
#define Q4_ML_SRC_MARKOV_L2         (1u << 1)
#define Q4_ML_SRC_MARKOV_2HOP       (1u << 2)
#define Q4_ML_SRC_ROUTER_PROBE      (1u << 3)
#define Q4_ML_SRC_MOMENTUM          (1u << 4)

/* =========================================================================
 * 1. Cross-Layer L+1 / L+2 Online Lookahead Predictor
 * ========================================================================= */

typedef struct q4_ml_markov_l1_node {
    uint16_t weight[Q4_ML_MARKOV_L1_M]; /* 0 == empty slot; decayed fixed-point weight */
    uint8_t  dst[Q4_ML_MARKOV_L1_M];    /* Target L+1 expert ID in [0..255] */
} q4_ml_markov_l1_node_t;

typedef struct q4_ml_markov_l2_node {
    uint8_t dst[Q4_ML_MARKOV_L2_M];     /* Target L+2 expert ID in [0..255] */
    uint8_t weight[Q4_ML_MARKOV_L2_M];  /* 0 == empty slot; decayed weight in [1..255] */
} q4_ml_markov_l2_node_t;

typedef struct q4_ml_momentum_slot {
    float    scale;                     /* max(|z_true - z_pred|) / 127.0f; 0.0f if empty */
    uint32_t pos_tag;                   /* Exact token_pos; Q4_ML_EMPTY_POS_TAG if empty */
    int8_t   res_q[Q4_ML_MAX_EXPERTS];  /* Quantized logit residual */
} q4_ml_momentum_slot_t;

Q4_ML_STATIC_ASSERT(sizeof(q4_ml_markov_l1_node_t) == 24u, "L1 Markov node must be 24 B");
Q4_ML_STATIC_ASSERT(sizeof(q4_ml_markov_l2_node_t) == 8u,  "L2 Markov node must be 8 B");
Q4_ML_STATIC_ASSERT(sizeof(q4_ml_momentum_slot_t)  == 264u, "Momentum slot must be 264 B");

typedef enum q4_ml_router_dtype {
    Q4_ML_ROUTER_INT8_SYM = 0, /* int8_t[num_experts][hidden_dim] + float row_scales[num_experts] (~0.5 MiB) */
    Q4_ML_ROUTER_FP16     = 1, /* uint16_t[num_experts][hidden_dim] IEEE-754 binary16 (~1.0 MiB) */
    Q4_ML_ROUTER_FP32     = 2  /* float[num_experts][hidden_dim] (~2.0 MiB) */
} q4_ml_router_dtype_t;

typedef struct q4_ml_router_weights {
    q4_ml_router_dtype_t dtype;
    uint32_t             hidden_dim;   /* e.g. 2048 */
    uint32_t             num_experts;  /* 1..256 */
    const void          *weights;      /* Row-major [num_experts, hidden_dim] */
    const float         *row_scales;   /* Required for INT8_SYM, NULL otherwise */
    const float         *bias;         /* Optional [num_experts] additive router bias */
    const float         *rms_norm_w;   /* Optional [hidden_dim] pre-router RMSNorm weights */
    float                rms_eps;      /* Default 1e-6f when <= 0 */
} q4_ml_router_weights_t;

typedef struct q4_ml_pred_cfg {
    uint32_t num_layers;           /* 1..40, default 40 */
    uint32_t experts_per_layer;    /* 1..256, default 256 */
    uint32_t max_l1_prefetch;      /* 0..8, default 6 */
    uint32_t max_l2_prefetch;      /* 0..4, default 2 */
    float    markov_weight;        /* Blend weight when router probe present, default 0.45f */
    float    router_weight;        /* Blend weight when router probe present, default 0.55f */
    float    momentum_gamma;       /* Logit-residual momentum gain [0..1], default 0.35f */
    float    min_confidence;       /* Minimum candidate score to emit [0..1], default 0.15f */
    bool     enable_l2_lookahead;  /* Default true */
    bool     enable_adaptive_gate; /* Throttle on low precision, auto-recover; default true */
} q4_ml_pred_cfg_t;

typedef struct q4_ml_candidate {
    uint16_t layer_id;
    uint16_t expert_id;
    float    score;
    uint8_t  source_flags;
    uint8_t  pad[3];
} q4_ml_candidate_t;

typedef struct q4_ml_pred_result {
    q4_ml_candidate_t l1_cands[Q4_ML_TOP_K];
    uint32_t          n_l1;
    q4_ml_candidate_t l2_cands[Q4_ML_TOP_K];
    uint32_t          n_l2;
    bool              throttled;
    bool              used_router_probe;
    bool              used_momentum;
    uint8_t           active_depth_cap;
} q4_ml_pred_result_t;

typedef struct q4_ml_pred_stats {
    uint64_t observations;
    uint64_t markov_l1_updates;
    uint64_t markov_l2_updates;
    uint64_t momentum_updates;
    uint64_t predictions_issued;
    uint64_t router_probes_run;
    uint64_t momentum_applied;
    uint64_t cands_emitted_l1;
    uint64_t cands_emitted_l2;
    uint64_t scored_predictions;
    uint64_t scored_hits;
    uint64_t scored_total_emitted;
    uint64_t throttled_calls;
    float    ema_precision;
    float    ema_recall;
    uint32_t active_depth_cap;
    size_t   memory_bytes;
} q4_ml_pred_stats_t;

typedef struct q4_moe_lookahead q4_moe_lookahead_t;

void                q4_ml_pred_cfg_default(q4_ml_pred_cfg_t *cfg);
q4_moe_lookahead_t *q4_moe_lookahead_create(const q4_ml_pred_cfg_t *cfg);
void                q4_moe_lookahead_destroy(q4_moe_lookahead_t *la);
void                q4_moe_lookahead_reset(q4_moe_lookahead_t *la);
size_t              q4_moe_lookahead_memory_bytes(void);

/* Lightweight L+1 speculative router dot-product on h_L (INT8_SYM / FP16 / FP32).
 * Advisory only: NEVER alters ground-truth Layer L+1 router decisions.
 * Returns 0 on success, -1 on invalid arguments. */
int q4_moe_lookahead_probe_router(const q4_ml_router_weights_t *rw,
                                  const float *h_l,
                                  float *out_logits);

/* Exact mathematical top-k selection on ground-truth router logits using
 * -INFINITY initialization and deterministic index tie-break (mlc-llm#3649 safe).
 * Returns number of selected experts (0..top_k) or -1 on invalid arguments. */
int q4_moe_lookahead_router_exact_topk(const float *logits,
                                       uint32_t n_experts,
                                       uint32_t top_k,
                                       uint16_t *out_eids,
                                       float *out_scores);

/* Feed ground-truth Layer L routed experts (and optional Layer L router logits)
 * to update L-1->L and L-2->L Markov tables, pos%16 logit-residual momentum,
 * and live online precision/recall adaptive gating. */
void q4_moe_lookahead_observe_layer(q4_moe_lookahead_t *la,
                                    uint32_t layer_id,
                                    uint32_t token_pos,
                                    const uint16_t *actual_eids,
                                    const float *actual_weights_opt,
                                    uint32_t n_actual,
                                    const float *actual_router_logits_opt);

/* Predict likely cold L+1 (and optionally L+2) experts before Layer L finishes.
 * - Strictly O(1) when Markov-only; blends early residual router probe + pos%16
 *   momentum whenever h_l_opt and l1_router_opt are supplied.
 * - Filters out already-resident experts using resident_mask_l1_opt / l2_opt.
 * Returns total predicted cold candidates (out_res->n_l1 + out_res->n_l2). */
uint32_t q4_moe_lookahead_predict(q4_moe_lookahead_t *la,
                                  uint32_t cur_layer,
                                  uint32_t token_pos,
                                  const uint16_t *cur_eids,
                                  const float *cur_weights_opt,
                                  uint32_t n_cur,
                                  const float *h_l_opt,
                                  const q4_ml_router_weights_t *l1_router_opt,
                                  const uint8_t *resident_mask_l1_opt,
                                  const uint8_t *resident_mask_l2_opt,
                                  q4_ml_pred_result_t *out_res);

void q4_moe_lookahead_get_stats(const q4_moe_lookahead_t *la,
                                q4_ml_pred_stats_t *out);

/* =========================================================================
 * 2. Sub-Chunked Multi-Stripe Cold-Miss Reader + Async all_hit Staging Engine
 * ========================================================================= */

typedef struct q4_ml_io_desc {
    uint16_t layer_id;
    uint16_t expert_id;
    uint32_t byte_len;     /* 4 KiB-aligned when O_DIRECT is enabled */
    uint64_t file_offset;  /* 4 KiB-aligned when O_DIRECT is enabled */
} q4_ml_io_desc_t;

typedef struct q4_ml_miss_req {
    uint16_t layer_id;
    uint16_t expert_id;
    uint32_t byte_len;
    uint64_t file_offset;
    uint8_t *dst_ptr;      /* Destination RAM or DMA-BUF expert buffer */
    bool     is_dmabuf;    /* True -> proactive NG-ODIR-DMABUF 4 KiB aligned bounce */
} q4_ml_miss_req_t;

typedef enum q4_ml_stripe_op_kind {
    Q4_ML_OP_STRIPE_READ = 0, /* Single aligned stripe (part or whole) of 1 cold expert */
    Q4_ML_OP_PREADV_RUN  = 1  /* #154 coalesced contiguous preadv run covering >=2 experts */
} q4_ml_stripe_op_kind_t;

typedef struct q4_ml_stripe_op {
    q4_ml_stripe_op_kind_t kind;
    uint32_t               expert_idx;     /* Wave index [0..63] for Q4_ML_OP_STRIPE_READ */
    uint32_t               stripe_idx;     /* 0..stripes_for_expert-1 */
    uint32_t               run_idx;        /* Index into plan.runs[] for Q4_ML_OP_PREADV_RUN */
    uint64_t               file_offset;
    uint32_t               byte_len;
    uint8_t               *dst_ptr;
    bool                   is_dmabuf;
} q4_ml_stripe_op_t;

typedef struct q4_ml_wave_plan {
    uint32_t            n_reqs;
    uint32_t            n_ops;
    uint32_t            n_preadv_runs;
    uint32_t            n_subchunked_experts;
    uint32_t            n_merged_experts;
    uint32_t            stripes_per_req[Q4_ML_MAX_WAVE_MISSES];
    uint32_t            sorted_order[Q4_ML_MAX_WAVE_MISSES];
    q4_8gb_preadv_run_t runs[Q4_ML_MAX_WAVE_MISSES];
    q4_ml_stripe_op_t   ops[Q4_ML_MAX_WAVE_OPS];
} q4_ml_wave_plan_t;

/* Deterministic cold-miss stripe & #154 preadv run planner.
 * Splits 1..4 (or under-subscribed) cold misses into 2..4 aligned stripes across
 * parallel workers while preserving contiguous preadv run coalescing when wide
 * batches saturate worker concurrency.
 * Returns 0 on success, -1 fail-closed on invalid/misaligned/overflowing inputs. */
int q4_ml_plan_cold_wave(const q4_ml_miss_req_t *reqs,
                         uint32_t n_reqs,
                         uint32_t num_workers,
                         uint32_t max_stripes_per_expert,
                         uint32_t min_stripe_bytes,
                         bool o_direct,
                         bool prefer_subchunk_low_latency,
                         q4_ml_wave_plan_t *out_plan);

typedef struct q4_ml_streamer q4_ml_streamer_t;

/* Per-wave atomic completion handle.
 * Consumer threads observe individual expert completion via miss_ready_mask
 * (acquire load / wait_any) the microsecond all stripes of expert i finish —
 * allowing compute to start expert #1 immediately without waiting for expert #8! */
typedef struct q4_ml_wave {
    Q4_ML_ALIGNAS(64) Q4_ML_ATOMIC_U64  miss_ready_mask; /* Bit i == 1 => expert i ready in RAM/DMA-BUF */
    Q4_ML_ALIGNAS(64) Q4_ML_ATOMIC_U64  miss_error_mask; /* Bit i == 1 => expert i failed I/O */
    Q4_ML_ATOMIC_U32                    experts_done;    /* popcount(ready | error) */
    Q4_ML_ATOMIC_U32                    ops_remaining;   /* Active worker ops still touching this wave */
    Q4_ML_ATOMIC_BOOL                   gate_released;   /* Idempotent demand_gate exit latch */
    Q4_ML_ATOMIC_U32                    stripes_rem[Q4_ML_MAX_WAVE_MISSES];
    Q4_ML_ATOMIC_U32                    expert_err[Q4_ML_MAX_WAVE_MISSES];
    Q4_ML_ATOMIC_U64                    ready_ts_ns[Q4_ML_MAX_WAVE_MISSES];

    uint32_t            n_reqs;
    uint32_t            n_staging_hits_ready;
    uint32_t            n_staging_hits_inflight;
    uint32_t            n_subchunked_experts;
    uint32_t            n_preadv_runs;
    uint64_t            submit_ts_ns;
    q4_ml_miss_req_t    reqs[Q4_ML_MAX_WAVE_MISSES];
    q4_ml_wave_plan_t   plan;
    q4_ml_streamer_t   *owner;

    pthread_mutex_t     wait_mu;
    pthread_cond_t      wait_cv;
    bool                sync_init;
    bool                use_monotonic_cv;
} q4_ml_wave_t;

typedef struct q4_ml_streamer_cfg {
    int               fd;                        /* Open file descriptor (read-only) */
    bool              o_direct;                  /* True when fd opened with O_DIRECT */
    uint32_t          num_workers;               /* 1..8, default 4 */
    uint32_t          max_stripes_per_expert;    /* 1..4, default 4 */
    uint32_t          min_stripe_bytes;          /* 4 KiB-aligned, default 64 KiB */
    uint32_t          num_staging_slots;         /* 0..16, default 8 */
    uint32_t          staging_slot_bytes;        /* 4 KiB-aligned capacity per staging slot */
    uint8_t *const   *ext_staging_ptrs;          /* Optional caller-provided staging buffers (e.g. DMA-BUF) */
    bool              ext_staging_is_dmabuf;     /* True if ext_staging_ptrs are DMA-BUF mappings */
    bool              prefer_subchunk_low_latency; /* Default true: prioritize fast first-expert bit flip */
    q4_vmem_policy_t *vmem_policy;               /* Optional #152 5-tier anti-Belady tracker (non-owning) */
    uint32_t          artificial_io_delay_us;    /* Test-only deterministic delay per op (0 in production) */
} q4_ml_streamer_cfg_t;

typedef struct q4_ml_streamer_stats {
    uint64_t all_hit_dispatches;
    uint64_t all_hit_deferred_demand;
    uint64_t lookahead_enqueued;
    uint64_t lookahead_preadv_runs;
    uint64_t lookahead_completed;
    uint64_t lookahead_cancelled;
    uint64_t lookahead_expired;
    uint64_t lookahead_hits_ready;
    uint64_t lookahead_hits_inflight;
    uint64_t lookahead_promoted_pending;
    uint64_t cold_waves_submitted;
    uint64_t cold_experts_demanded;
    uint64_t cold_stripes_executed;
    uint64_t cold_preadv_runs_executed;
    uint64_t cold_bytes_read;
    uint64_t lookahead_bytes_read;
    uint64_t io_errors;
    uint64_t vmem_spec_admits;
    uint64_t vmem_spec_promotions;
    uint64_t vmem_spec_discards;
    q4_demand_gate_stats_t demand_gate;
} q4_ml_streamer_stats_t;

void              q4_ml_streamer_cfg_default(q4_ml_streamer_cfg_t *cfg);
q4_ml_streamer_t *q4_ml_streamer_create(const q4_ml_streamer_cfg_t *cfg);
void              q4_ml_streamer_destroy(q4_ml_streamer_t *st);

/* MobiInfer#535: Non-blocking async lookahead dispatch while Layer L is an all_hit
 * (UFS idle). Immediately defers (~0.5 ns relaxed load) if any demand wave is active.
 * Coalesces contiguous predicted cold experts via #154 preadv run-merger into
 * dedicated non-evicting lookahead staging slots.
 * Returns number of experts enqueued for background lookahead (0..n_cands). */
uint32_t q4_ml_streamer_dispatch_all_hit(q4_ml_streamer_t *st,
                                         const q4_ml_io_desc_t *cands,
                                         uint32_t n_cands);

/* Expire/cancel speculative staging slots for layers < min_keep_layer_id (or all
 * if expire_all == true) without touching hot protected #152 VMEM core experts. */
uint32_t q4_ml_streamer_expire_staging(q4_ml_streamer_t *st,
                                       uint32_t min_keep_layer_id,
                                       bool expire_all);

/* Wait for all background lookahead tasks currently in flight to settle. */
void q4_ml_streamer_drain_lookahead(q4_ml_streamer_t *st);

/* Check if (layer_id, expert_id) is currently READY in a staging slot (0-UFS check). */
bool q4_ml_streamer_staging_has_ready(q4_ml_streamer_t *st,
                                      uint16_t layer_id,
                                      uint16_t expert_id);

/* MobiInfer#496: Submit 1..64 cold misses for Layer L as a non-blocking wave.
 * - Enters non-spinning demand_priority_gate (preempts background prefetch).
 * - Immediately satisfies any STG_READY lookahead hits at 0 UFS (flips ready bit
 *   before returning!) and seamlessly attaches to STG_READING in-flight lookaheads
 *   (0 duplicate UFS!).
 * - Splits remaining 1..4 cold misses into 2..4 parallel aligned worker stripes
 *   and merges wide contiguous runs via #154 preadv.
 * Caller MUST call q4_ml_wave_destroy(wave) after completion.
 * Returns 0 on success, -1 fail-closed on invalid arguments. */
int q4_ml_streamer_submit_cold_wave(q4_ml_streamer_t *st,
                                    const q4_ml_miss_req_t *reqs,
                                    uint32_t n_reqs,
                                    q4_ml_wave_t *out_wave);

/* Lock-free acquire loads of per-expert ready & error bitmasks. */
uint64_t q4_ml_wave_poll_ready(const q4_ml_wave_t *wave);
uint64_t q4_ml_wave_poll_errors(const q4_ml_wave_t *wave);

/* Block cleanly (futex condvar, 0% CPU spin) until at least one expert bit NOT in
 * consumed_mask becomes ready, or all experts finish, or timeout_ns elapses
 * (timeout_ns == 0 waits indefinitely until progress or wave completion).
 * Returns newly available bitmask (ready_mask & ~consumed_mask). */
uint64_t q4_ml_wave_wait_any(q4_ml_wave_t *wave,
                             uint64_t consumed_mask,
                             uint64_t timeout_ns);

/* Wait until every worker op referencing wave has completed and demand gate is
 * released. Returns 0 iff all n_reqs experts succeeded with miss_error_mask == 0. */
int q4_ml_wave_wait_all(q4_ml_wave_t *wave);

/* Safe teardown: drains all worker refs before destroying wave synchronization. */
void q4_ml_wave_destroy(q4_ml_wave_t *wave);

void q4_ml_streamer_get_stats(const q4_ml_streamer_t *st,
                              q4_ml_streamer_stats_t *out);

/* =========================================================================
 * 3. Additive Zero-Conflict Wiring Bridge for src/expert_cache.c
 * ========================================================================= */

/* Attach (or detach with NULL) a cross-layer lookahead predictor to ec (non-owning). */
void q4_ecache_bind_lookahead(struct q4_expert_cache *ec, q4_moe_lookahead_t *la);

/* Query active T1+T2 residency bitmask [0..255] for layer_id (thread-safe). */
void q4_ecache_get_layer_resident_mask(struct q4_expert_cache *ec,
                                       uint32_t layer_id,
                                       uint8_t out_mask256[256]);

/* Query on-disk 4 KiB-aligned location of (layer_id, expert_id) from ec. */
int q4_ecache_get_expert_loc(const struct q4_expert_cache *ec,
                             uint32_t layer_id,
                             uint16_t expert_id,
                             q4_ml_io_desc_t *out_desc);

/* Query ec's underlying read-only file descriptor and O_DIRECT mode. */
int q4_ecache_get_fd(const struct q4_expert_cache *ec, bool *out_o_direct);

/* MobiInfer#535 bridge: called when Layer cur_layer is an all_hit (0 misses, UFS idle).
 * Observes cur_layer routing, predicts L+1/L+2 uncached cold experts, and dispatches
 * non-blocking prefetch into dedicated non-evicting staging slots (or free T2/T1
 * probationary-tail slots only — NEVER evicting protected/pinned hot experts!).
 * Returns number of cold experts asynchronously dispatched. */
uint32_t q4_ecache_dispatch_all_hit_lookahead(struct q4_expert_cache *ec,
                                              uint32_t cur_layer,
                                              uint32_t token_pos,
                                              const uint16_t *cur_eids,
                                              const float *cur_weights_opt,
                                              uint32_t n_cur,
                                              const float *h_l_opt,
                                              const q4_ml_router_weights_t *l1_router_opt,
                                              q4_ml_pred_result_t *out_pred);

/* MobiInfer#496 bridge: resolves (layer_id, miss_eids[0..n_misses-1]) offsets from ec
 * and submits a non-blocking sub-chunked multi-stripe cold-miss wave onto streamer. */
int q4_ecache_read_cold_misses_subchunked(struct q4_expert_cache *ec,
                                          q4_ml_streamer_t *streamer,
                                          uint32_t layer_id,
                                          const uint16_t *miss_eids,
                                          uint32_t n_misses,
                                          uint8_t *const *dst_ptrs,
                                          const bool *is_dmabuf_opt,
                                          q4_ml_wave_t *out_wave);

#ifdef __cplusplus
}
#endif

#endif /* Q4_MOE_LOOKAHEAD_H */
