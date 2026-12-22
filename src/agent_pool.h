/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * agent_pool.h - Host Multi-Slot Q4State Pool & P0-Preempting Continuous Micro-Batch Scheduler
 *
 * Strictly inside src/ — integrates with src/prefix_cache.c (.q4pc LRU spill/reload),
 * src/grammar_fsm.c (per-slot grammar FSM handles), and src/http_server.c
 * (X-Harmony-Agent-Id / X-Harmony-Priority, GET /api/v1/agents, POST /api/v1/agents/{id}/cancel).
 */
#ifndef Q4_HOST_AGENT_POOL_H
#define Q4_HOST_AGENT_POOL_H

#include "q4_runtime.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_AGENT_POOL_MAX_SLOTS      8u
#define Q4_AGENT_POOL_MAX_BATCH      4u
#define Q4_AGENT_ID_MAX              64u
#define Q4_AGENT_AGING_THRESHOLD     4u    /* Rounds waited before P2 ages to P1 (never beats P0) */
#define Q4_AGENT_SLOT_INVALID        UINT32_MAX

/* Return codes for turn acquisition & pool operations */
#define Q4_AGENT_OK                  0
#define Q4_AGENT_ERR_INVALID        -1
#define Q4_AGENT_ERR_CANCELLED      -2
#define Q4_AGENT_ERR_FULL           -3
#define Q4_AGENT_ERR_NOT_FOUND      -4
#define Q4_AGENT_ERR_IO             -5

typedef enum q4_agent_prio {
    Q4_AGENT_PRIO_P0_USER_VOICE      = 0, /* Foreground user / voice: instant preemption */
    Q4_AGENT_PRIO_P1_INTERACTIVE_CUA = 1, /* Interactive CUA / tool loop */
    Q4_AGENT_PRIO_P2_BACKGROUND      = 2  /* Background research / triage */
} q4_agent_prio_t;

typedef enum q4_host_agent_state {
    Q4_HAGENT_IDLE      = 0,
    Q4_HAGENT_HOT       = 1, /* Resident Q4State in RAM (<0.1 ms hot switch) */
    Q4_HAGENT_RUNNING   = 2, /* Currently executing on engine */
    Q4_HAGENT_PREEMPTED = 3, /* Yielded cleanly for P0; ready to resume w/ 0 lost tokens */
    Q4_HAGENT_SPILLED   = 4  /* LRU-evicted to .q4pc prefix cache; reloadable on demand */
} q4_host_agent_state_t;

typedef struct q4_agent_slot_info {
    uint32_t              slot_id;
    bool                  in_use;
    char                  agent_id[Q4_AGENT_ID_MAX];
    q4_agent_prio_t       priority;
    q4_host_agent_state_t state;
    uint32_t              token_pos;
    uint32_t              queued_k_tokens;
    uint32_t              preempted_at_layer;
    uint32_t              pending_k_tokens;
    uint32_t              radix_node_id;
    uint32_t              age_ticks;
    uint64_t              l0_prefix_hash;
    uint64_t              state_bytes;
    uint64_t              dsp_arena_bytes;
    uint64_t              last_active_ns;
    double                last_switch_us;
    uint64_t              preempt_count;
    uint64_t              resume_count;
    uint64_t              spill_count;
    uint64_t              reload_count;
    bool                  has_hot_state;
    bool                  dsp_slot_bound;
    bool                  spilled_to_pc;
    bool                  has_grammar_fsm;
    bool                  cancelled;
    /* EG-B8 (#1669): Per-slot q8_0 GDN snapshot compaction state */
    uint32_t              gdn_state_dtype;     /* 0=FP32, 1=FP16, 2=Q8_0 */
    uint64_t              gdn_q8_saved_bytes;  /* RAM bytes saved in this slot's hot_state */
    bool                  gdn_state_compacted; /* true iff hot_state GDN S is stored in q8_0 */
} q4_agent_slot_info_t;

typedef struct q4_agent_pool_stats {
    uint32_t max_slots;
    uint32_t max_hot_slots;
    uint32_t active_slots;
    uint32_t hot_slots;
    uint32_t preempted_slots;
    uint32_t spilled_slots;
    uint32_t running_slot_id;
    uint32_t queue_depth;
    uint32_t p0_waiters;
    bool     p0_preempt_requested;
    uint64_t p0_interrupt_seq;
    uint64_t total_hot_bytes;
    uint64_t total_preemptions;
    uint64_t total_resumes;
    uint64_t total_hot_switches;
    uint64_t total_spills;
    uint64_t total_reloads;
    uint64_t total_cancels;
    uint64_t total_microbatches;
    double   last_switch_us;
    double   max_hot_switch_us;
    /* EG-B8 (#1669): Opt-in q8_0 GDN state compaction accounting */
    uint32_t gdn_q8_mode;              /* q4_gdn_state_q8_mode_t */
    uint32_t gdn_q8_compacted_slots;   /* Resident hot slots currently compacted in q8_0 */
    uint64_t gdn_q8_live_saved_bytes;  /* Live RAM bytes saved across compacted resident slots */
    uint64_t total_gdn_q8_compactions; /* Cumulative FP32 -> q8_0 slot compactions */
    uint64_t total_gdn_q8_bytes_saved; /* Cumulative bytes saved across compactions */
    /* #1689 D6c (llm.asm#575): Chunked-prefill P0 decode interleaving counter */
    uint64_t total_prefill_interleaves;
} q4_agent_pool_stats_t;

/* Continuous micro-batch plan (B=1..4, e.g., B=2xK=4 or B=4xK=1 sharing 1 weight pass) */
typedef struct q4_agent_microbatch {
    uint32_t        batch_b;
    uint32_t        total_k_tokens;
    uint32_t        slot_ids[Q4_AGENT_POOL_MAX_BATCH];
    uint32_t        k_tokens[Q4_AGENT_POOL_MAX_BATCH];
    q4_agent_prio_t prios[Q4_AGENT_POOL_MAX_BATCH];
    uint64_t        l0_prefix_hashes[Q4_AGENT_POOL_MAX_BATCH];
    bool            shared_l0_prefix;
    bool            p0_present;
} q4_agent_microbatch_t;

typedef struct q4_agent_pool q4_agent_pool_t;

/* Optional thread-safe abort callback invoked by P0 preemption / cancel without taking gen_mu */
typedef void (*q4_agent_abort_cb_t)(void *user);

/* Pure RAM-budget selector: 12 GB -> 2 hot slots (+ .q4pc LRU spill); 16 GB+ -> 4..8 hot slots */
uint32_t q4_agent_pool_select_hot_budget(double mem_total_mb,
                                         double mem_avail_mb,
                                         uint32_t requested_hot_slots);
/* EG-B8 (#1669): q8_0-aware RAM budget selector (12 GB unlocks 4 compacted hot slots = ~63.75 MiB!) */
uint32_t q4_agent_pool_select_hot_budget_ex(double mem_total_mb,
                                            double mem_avail_mb,
                                            uint32_t requested_hot_slots,
                                            q4_gdn_state_q8_mode_t gdn_q8_mode);

/* Priority & state string helpers */
q4_agent_prio_t q4_agent_parse_prio(const char *s, q4_agent_prio_t def_val);
const char     *q4_agent_prio_name(q4_agent_prio_t p);
const char     *q4_agent_slot_state_name(q4_host_agent_state_t st);
uint64_t        q4_agent_hash_l0_prefix(const int32_t *tokens, uint32_t n_tokens);

/* Pool lifecycle */
q4_agent_pool_t *q4_agent_pool_create(uint32_t max_hot_slots, q4_prefix_cache_t *spill_pc);
void             q4_agent_pool_destroy(q4_agent_pool_t *pool);
void             q4_agent_pool_set_spill_cache(q4_agent_pool_t *pool, q4_prefix_cache_t *spill_pc);
void             q4_agent_pool_set_abort_cb(q4_agent_pool_t *pool, q4_agent_abort_cb_t cb, void *user);
void             q4_agent_pool_set_hot_budget(q4_agent_pool_t *pool, uint32_t max_hot_slots);
void             q4_agent_pool_set_gdn_q8_mode(q4_agent_pool_t *pool, q4_gdn_state_q8_mode_t mode);
q4_gdn_state_q8_mode_t q4_agent_pool_get_gdn_q8_mode(const q4_agent_pool_t *pool);
int              q4_agent_pool_copy_slot_state_fp32(const q4_agent_pool_t *pool,
                                                    uint32_t slot_id,
                                                    q4_prefix_state_t *out_state);

/* Slot management (up to Q4_AGENT_POOL_MAX_SLOTS = 8 concurrent logical agents) */
int  q4_agent_pool_register_or_get(q4_agent_pool_t *pool,
                                   const char *agent_id,
                                   q4_agent_prio_t priority,
                                   uint32_t *out_slot_id);
int  q4_agent_pool_find_by_agent_id(const q4_agent_pool_t *pool,
                                    const char *agent_id,
                                    uint32_t *out_slot_id);
int  q4_agent_pool_release_slot(q4_agent_pool_t *pool, uint32_t slot_id);
int  q4_agent_pool_set_grammar_fsm(q4_agent_pool_t *pool,
                                   uint32_t slot_id,
                                   q4_grammar_fsm_t *fsm,
                                   bool take_ownership);
q4_grammar_fsm_t *q4_agent_pool_get_grammar_fsm(q4_agent_pool_t *pool, uint32_t slot_id);
int  q4_agent_pool_set_prefix_lineage(q4_agent_pool_t *pool,
                                      uint32_t slot_id,
                                      uint64_t l0_prefix_hash,
                                      uint32_t radix_node_id,
                                      uint32_t token_pos);
int  q4_agent_pool_set_queued_k(q4_agent_pool_t *pool, uint32_t slot_id, uint32_t k_tokens);

/* Q4State residency, LRU .q4pc spill/reload & <0.1 ms hot slot switch */
int  q4_agent_pool_save_slot_state(q4_agent_pool_t *pool,
                                   uint32_t slot_id,
                                   const int32_t *tokens,
                                   uint32_t n_tokens,
                                   q4_prefix_state_t *move_state);
int  q4_agent_pool_switch_to_slot(q4_agent_pool_t *pool,
                                  q4_engine_t *eng,
                                  uint32_t slot_id,
                                  double *out_switch_us);

/* P0-preempting turn scheduler & cooperative yield/resume */
int  q4_agent_pool_acquire_turn(q4_agent_pool_t *pool,
                                uint32_t slot_id,
                                q4_agent_prio_t priority);
bool q4_agent_pool_should_yield(const q4_agent_pool_t *pool, uint32_t slot_id);
bool q4_agent_pool_is_cancelled(const q4_agent_pool_t *pool, uint32_t slot_id);
int  q4_agent_pool_mark_preempted(q4_agent_pool_t *pool,
                                  uint32_t slot_id,
                                  const int32_t *tokens,
                                  uint32_t n_tokens,
                                  q4_prefix_state_t *move_state);
int  q4_agent_pool_release_turn(q4_agent_pool_t *pool,
                                uint32_t slot_id,
                                bool keep_hot_state);
/* #1689 D6c (llm.asm#575): Chunked-prefill P0 decode interleaving between non-final chunks */
bool q4_agent_pool_should_interleave_p0_decode(const q4_agent_pool_t *pool,
                                               uint32_t prefill_slot_id,
                                               uint32_t chunk_idx,
                                               uint32_t total_chunks);
int  q4_agent_pool_prefill_chunk_yield(q4_agent_pool_t *pool,
                                       uint32_t prefill_slot_id,
                                       uint32_t chunk_idx,
                                       uint32_t total_chunks,
                                       const int32_t *prefilled_tokens,
                                       uint32_t n_prefilled,
                                       q4_prefix_state_t *move_state);

/* Continuous micro-batch planner (B=1..4) with P0 priority, L0 prefix grouping & aging */
int  q4_agent_pool_plan_microbatch(q4_agent_pool_t *pool,
                                   uint32_t max_b,
                                   uint32_t max_total_k,
                                   q4_agent_microbatch_t *out_batch);

/* #1693 (Strata#10035/#10283): Batched multi-slot DFlash2 draft_slots() planner */
typedef struct q4_agent_draft_slot_plan {
    uint32_t        n_slots;
    uint32_t        max_batch;
    uint32_t        verify_max_t;       /* base per-slot verify cap = min(1+desired_draft_n, max_batch/n_slots) */
    uint32_t        total_verify_tokens;
    bool            dflash2_preserved;  /* true iff >=1 slot receives draft_k >= 1 under B >= 2 */
    uint32_t        slot_ids[Q4_AGENT_POOL_MAX_BATCH];
    uint32_t        slot_draft_k[Q4_AGENT_POOL_MAX_BATCH];   /* speculative draft tokens assigned */
    uint32_t        slot_verify_k[Q4_AGENT_POOL_MAX_BATCH];  /* 1 anchor + slot_draft_k */
    q4_agent_prio_t slot_prio[Q4_AGENT_POOL_MAX_BATCH];
} q4_agent_draft_slot_plan_t;

int  q4_agent_pool_plan_draft_slots(q4_agent_pool_t *pool,
                                    uint32_t max_b,
                                    uint32_t max_batch,
                                    uint32_t desired_draft_n,
                                    bool has_dflash2,
                                    q4_agent_draft_slot_plan_t *out_plan);

/* Wave-4E (#1452): Live DSP op=40/41/42 Integration (zero-overhead when unused!) */
typedef struct q4_agent_mb_slot_io {
    uint64_t token_ids_va;
    uint64_t embd_in_va;
    uint64_t ple_emb_va;
    uint64_t logits_out_va;
    uint64_t out_tokens_va;
    uint32_t entry_flags; /* Q4_MB_ENTRY_FLAG_* (0 defaults to Q4_MB_ENTRY_FLAG_EMIT_LOGITS) */
} q4_agent_mb_slot_io_t;

typedef struct q4_agent_mb_dispatch_opts {
    uint32_t max_b;            /* 1..4 */
    uint32_t max_total_k;      /* e.g. 8 for B=2xK=4 or 4 for B=4xK=1 */
    uint32_t req_flags;        /* Q4_MB_REQ_FLAG_* */
    uint32_t step_flags;       /* Q4_STEP_FLAG_* */
    uint32_t start_layer;      /* 0 for fresh microbatch; >0 for Form-A resume */
    uint32_t end_layer;        /* 0 = full trunk (n_layers - 1) */
    uint64_t extra_arg7;       /* dtype flags */
    uint64_t hidden_out_va;    /* optional [K_tot, 2048] collapsed hidden output */
    bool     force_sequential; /* true -> explicit single-slot SLOT_BIND + forward fallback */
} q4_agent_mb_dispatch_opts_t;

void     q4_agent_pool_attach_dsp(q4_agent_pool_t *pool, q4_engine_t *eng);
uint32_t q4_agent_pool_signal_dsp_p0_preempt(q4_agent_pool_t *pool,
                                             uint32_t preempt_reason,
                                             uint32_t preempt_after_layer);
int      q4_agent_pool_mark_dsp_preempted(q4_agent_pool_t *pool,
                                          uint32_t slot_id,
                                          uint32_t preempted_at_layer,
                                          uint32_t pending_k_tokens);
int      q4_agent_pool_dsp_bind_slot(q4_agent_pool_t *pool,
                                     q4_engine_t *eng,
                                     uint32_t slot_id,
                                     uint32_t max_ctx_len,
                                     uint32_t max_k_tokens,
                                     uint32_t kv_format,
                                     uint32_t slot_flags,
                                     bool bind_preempt_ctrl,
                                     q4_cpl_t *out_cpl);
int      q4_agent_pool_dsp_resume_slot(q4_agent_pool_t *pool,
                                       q4_engine_t *eng,
                                       uint32_t slot_id,
                                       uint32_t step_flags,
                                       uint64_t logits_out_va,
                                       uint64_t hidden_out_va,
                                       uint64_t out_tokens_va,
                                       q4_cpl_t *out_cpl);
int      q4_agent_pool_dispatch_microbatch(q4_agent_pool_t *pool,
                                           q4_engine_t *eng,
                                           const q4_agent_mb_dispatch_opts_t *opts,
                                           const q4_agent_mb_slot_io_t slot_io[Q4_AGENT_POOL_MAX_SLOTS],
                                           q4_agent_microbatch_t *out_plan,
                                           q4_cpl_t *out_cpl);

/* Instant per-slot & all-background kill switches */
int      q4_agent_pool_cancel(q4_agent_pool_t *pool, uint32_t slot_id);
int      q4_agent_pool_cancel_by_agent_id(q4_agent_pool_t *pool,
                                          const char *agent_id,
                                          uint32_t *out_slot_id);
uint32_t q4_agent_pool_cancel_all_background(q4_agent_pool_t *pool);

/* Telemetry & JSON formatting for GET /api/v1/agents */
void q4_agent_pool_get_stats(const q4_agent_pool_t *pool, q4_agent_pool_stats_t *out);
int  q4_agent_pool_get_slot_info(const q4_agent_pool_t *pool,
                                 uint32_t slot_id,
                                 q4_agent_slot_info_t *out);
int  q4_agent_pool_format_json(const q4_agent_pool_t *pool, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* Q4_HOST_AGENT_POOL_H */
