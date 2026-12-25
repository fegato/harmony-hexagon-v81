/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/q4_cdsp_hypervisor.h — Intra-PD Single-VTCM Multi-Modality Hypervisor
 *
 * Manages Hexagon v79/v81/v85 single-PD VTCM ownership across LLM, ViT,
 * Audio ASR (Cohere FastConformer), Audio TTS (Audar + NeuCodec), Image DiT,
 * and OCR with:
 *   - Sub-0.1 ms atomic intra-PD VTCM modality switching (0 dual-PD deadlock)
 *   - 4 MiB TLB-page-safe 8 MiB / 12 MiB VTCM planner & formal validator
 *   - #2095-safe DCVS/CENG MIN idle governor (ZERO HAP_power_set_HMX_v2(FALSE))
 *   - Cooperative <= 20 ms preemption mailbox for barge-in turn-taking
 *   - Safe DDR-only dcache boundary wrappers (blocks invalid cache ops on VTCM)
 *
 * Portable ISO C11: compiles identically on Hexagon v81/v79/v85, ARM64 Android,
 * and x86_64 host unit/sanitizer/TSan suites with zero dynamic allocation.
 */
#ifndef Q4_DSP_CDSP_HYPERVISOR_H
#define Q4_DSP_CDSP_HYPERVISOR_H

#include "../include/q4_cdsp_hypervisor.h"
#include <stdatomic.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Platform callbacks (real HAP/QuRT on cDSP; deterministic mock/accounting in host/sim tests). */
typedef struct q4_hyp_power_ops_s {
    /* Called ONCE at single-PD init to power up HVX + HMX + initial clocks. */
    int32_t  (*power_up_hvx_hmx_once)(void *ctx);
    /* Called ONLY at final PD teardown (NEVER during idle or modality switches!). */
    int32_t  (*power_down_hvx_hmx_final)(void *ctx);

    /* Turbo <-> Idle MIN transitions (preserves HMX & VTCM state across wake, #2095-safe!). */
    int32_t  (*set_dcvs_turbo)(void *ctx);
    int32_t  (*set_dcvs_idle_min)(void *ctx);
    int32_t  (*set_ceng_turbo)(void *ctx);
    int32_t  (*set_ceng_idle_min)(void *ctx);
    int32_t  (*set_hmx_clock_turbo)(void *ctx);
    int32_t  (*set_hmx_clock_idle_gate)(void *ctx); /* set_power=FALSE, pick_default=TRUE ONLY */
    int32_t  (*set_sleep_latency)(void *ctx, uint32_t latency_us);

    /* Safe DDR cache maintenance & VTCM fence (syncht on Hexagon). */
    void     (*dcache_clean)(void *ctx, const void *ptr, size_t bytes);
    void     (*dcache_invalidate)(void *ctx, const void *ptr, size_t bytes);
    void     (*dcache_flush_inv)(void *ctx, const void *ptr, size_t bytes);
    void     (*vtcm_fence)(void *ctx);

    /* Cycle counter for sub-0.1 ms switch profiling. */
    uint64_t (*read_pcycles)(void *ctx);
} q4_hyp_power_ops_t;

typedef struct q4_cdsp_hypervisor_s {
    _Atomic uint32_t   lock;
    uint32_t           initialized;

    uintptr_t          vtcm_base;
    uint32_t           vtcm_bytes;
    uint32_t           pinned_bytes;
    uint8_t            vtcm_tier_mb;
    uint8_t            pad0[3];

    q4_hyp_power_ops_t ops;
    void              *ops_ctx;
    q4_hyp_shm_ctrl_t *shm_ctrl; /* Optional mirrored 256B shared control block */

    /* Active modality & ownership state (protected by `lock`; mirrored atomically for lock-free polls) */
    q4_hyp_modality_t    active_mod;
    q4_hyp_power_state_t power_state;
    uint32_t             active_owner_id;
    uint32_t             active_priority;
    uint32_t             active_ops;
    uint32_t             lease_gen;
    q4_hyp_vtcm_plan_t   active_plan;

    /* Lock-free atomic preemption fields for <= 20 ms inner-loop polling */
    _Atomic uint32_t   preempt_req;
    _Atomic uint32_t   preempt_target_mod;
    _Atomic uint32_t   preempt_seq;
    _Atomic uint32_t   preempt_ack_seq;
    _Atomic uint32_t   preempt_requester_id;
    _Atomic uint64_t   preempt_requested_us;
    _Atomic uint64_t   preempt_deadline_us;

    /* Idle power governor bookkeeping */
    uint32_t           idle_timeout_ms;
    uint64_t           idle_timeout_us;
    uint64_t           last_activity_us;

    /* Exact vote ledger (invariant: all 0 on SHUTDOWN; hmx_power_off_calls == 0 while live!) */
    uint32_t           dcvs_votes;
    uint32_t           ceng_votes;
    uint32_t           hvx_power_votes;
    uint32_t           hmx_power_votes;
    uint32_t           hmx_clock_turbo;
    uint32_t           latency_voted;
    uint32_t           hmx_lock_depth;

    /* Telemetry counters */
    uint32_t           mod_switches;
    uint32_t           preempt_yields;
    uint32_t           idle_entries;
    uint32_t           idle_wakeups;
    uint32_t           hmx_power_off_calls; /* Hard #2095 guardrail: MUST stay 0 while live */
    uint32_t           hvx_power_off_calls; /* Hard #2095 guardrail: MUST stay 0 while live */
    uint32_t           dcache_clean_calls;
    uint32_t           dcache_inv_calls;
    uint32_t           dcache_rejected_vtcm;
    uint64_t           last_switch_pcycles;
    uint64_t           max_switch_pcycles;
    uint64_t           last_preempt_us;
    uint64_t           max_preempt_us;
} q4_cdsp_hypervisor_t;

/* =========================================================================
 * VTCM Partition Planner & Formal 4 MiB TLB-Page Validator
 * ========================================================================= */

int  q4_hyp_vtcm_plan_modality(uintptr_t vtcm_base,
                               uint32_t vtcm_bytes,
                               q4_hyp_modality_t modality,
                               q4_hyp_vtcm_plan_t *out_plan);

int  q4_hyp_vtcm_validate_plan(const q4_hyp_vtcm_plan_t *plan);

int  q4_hyp_vtcm_bind_audio(const q4_hyp_vtcm_plan_t *plan,
                            q4_hyp_audio_vtcm_t *out_audio);

/* =========================================================================
 * Single-PD Hypervisor Lifecycle, Atomic Leasing, Preemption & Power Control
 * ========================================================================= */

int  q4_hyp_init(q4_cdsp_hypervisor_t *h,
                 uintptr_t vtcm_base,
                 uint32_t vtcm_bytes,
                 const q4_hyp_power_ops_t *ops,
                 void *ops_ctx,
                 q4_hyp_shm_ctrl_t *shm_ctrl_opt,
                 uint32_t idle_timeout_ms,
                 uint64_t now_us);

int  q4_hyp_shutdown(q4_cdsp_hypervisor_t *h);

/* Acquire an exclusive modality lease (sub-0.1 ms intra-PD VTCM switch).
 * Fails closed with Q4_HYP_ERR_BUSY if another modality has active_ops > 0. */
int  q4_hyp_acquire_lease(q4_cdsp_hypervisor_t *h,
                          q4_hyp_modality_t mod,
                          uint32_t owner_id,
                          uint32_t priority,
                          uint64_t now_us,
                          q4_hyp_lease_t *out_lease);

/* Release an active modality lease (validates owner_id, mod, and lease_gen). */
int  q4_hyp_release_lease(q4_cdsp_hypervisor_t *h,
                          q4_hyp_lease_t *lease,
                          uint64_t now_us);

/* Nested HMX lock depth accounting inside an active lease (must be 0 before release/switch/idle). */
int  q4_hyp_hmx_lock_enter(q4_cdsp_hypervisor_t *h, const q4_hyp_lease_t *lease);
int  q4_hyp_hmx_lock_exit(q4_cdsp_hypervisor_t *h, const q4_hyp_lease_t *lease);

/* Cooperative <= 20 ms preemption API (barge-in Voice <-> LLM turn-taking). */
int  q4_hyp_request_preempt(q4_cdsp_hypervisor_t *h,
                            q4_hyp_modality_t target_mod,
                            uint32_t requester_id,
                            uint64_t budget_us,
                            uint64_t now_us);

void q4_hyp_clear_preempt(q4_cdsp_hypervisor_t *h);

/* Lock-free fast check safe to invoke at every layer/tile boundary inside DSP kernels. */
bool q4_hyp_should_yield(const q4_cdsp_hypervisor_t *h,
                         const q4_hyp_lease_t *lease,
                         uint64_t now_us);

/* #2095-safe idle power governor: drops DCVS/CENG to MIN while keeping HMX/VTCM intact. */
int  q4_hyp_enter_idle_power(q4_cdsp_hypervisor_t *h, uint64_t now_us);
int  q4_hyp_poll_idle_power(q4_cdsp_hypervisor_t *h, uint64_t now_us);
int  q4_hyp_set_idle_timeout_ms(q4_cdsp_hypervisor_t *h, uint32_t timeout_ms, uint64_t now_us);

/* Safe DDR-only dcache boundaries (rejects NULL, overflow, and VTCM addresses!). */
int  q4_hyp_dcache_clean(q4_cdsp_hypervisor_t *h, const void *ptr, size_t bytes);
int  q4_hyp_dcache_invalidate(q4_cdsp_hypervisor_t *h, const void *ptr, size_t bytes);
int  q4_hyp_dcache_flush_inv(q4_cdsp_hypervisor_t *h, const void *ptr, size_t bytes);
void q4_hyp_vtcm_fence(q4_cdsp_hypervisor_t *h);

/* Snapshot current state/counters into caller's q4_hyp_shm_ctrl_t (lock-safe). */
int  q4_hyp_snapshot_ctrl(q4_cdsp_hypervisor_t *h, q4_hyp_shm_ctrl_t *out_ctrl);

/* Check zero-leak vote invariant (returns true iff all votes are valid for current state). */
bool q4_hyp_verify_vote_invariants(q4_cdsp_hypervisor_t *h);

#ifdef __cplusplus
}
#endif

#endif /* Q4_DSP_CDSP_HYPERVISOR_H */
