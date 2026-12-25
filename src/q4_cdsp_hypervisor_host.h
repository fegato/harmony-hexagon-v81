/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * src/q4_cdsp_hypervisor_host.h — Host-Side Single-PD CDSP Lease Coordinator
 *                                 & <= 20 ms Barge-In Preemption Hook
 *
 * Coordinates concurrent host threads across Harmony's 5 pillars (LLM, ViT,
 * Voice ASR/TTS, Image DiT, OCR) sharing ONE persistent Hexagon CDSP UserPD:
 *   - Strict priority-ordered VTCM modality leasing (no dual-PD VTCM deadlock)
 *   - Lock-free inner-loop preemption polling (<= 20 ms Voice barge-in turn-taking)
 *   - #2095-safe DCVS/CENG MIN idle power stepping (0 HMX/HVX power-off calls)
 *   - Zero heap allocations inside acquire/release/preempt hot paths
 *   - ThreadSanitizer-clean pthread_mutex + pthread_cond + C11 stdatomic sync
 */
#ifndef Q4_CDSP_HYPERVISOR_HOST_H
#define Q4_CDSP_HYPERVISOR_HOST_H

#include "q4_cdsp_hypervisor.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_HYP_HOST_MAX_WAITERS 32u

/* Optional backend bridge hooks (e.g. FastRPC ring / DSP hypervisor dispatch).
 * All callbacks may be NULL for standalone / simulated operation. */
typedef struct q4_hyp_host_backend_s {
    int  (*on_switch_modality)(void *ctx,
                               q4_hyp_modality_t prev_mod,
                               q4_hyp_modality_t next_mod,
                               uint32_t owner_id,
                               uint32_t lease_gen);
    int  (*on_release_modality)(void *ctx,
                                q4_hyp_modality_t mod,
                                uint32_t owner_id,
                                uint32_t lease_gen);
    void (*on_preempt_signal)(void *ctx,
                              q4_hyp_modality_t target_mod,
                              uint32_t requester_id,
                              uint64_t deadline_us);
    int  (*on_set_power_idle_min)(void *ctx); /* DCVS/CENG MIN ONLY (0 HMX power-off!) */
    int  (*on_set_power_turbo)(void *ctx);    /* DCVS/CENG MAX wake */
    uint64_t (*now_us)(void *ctx);            /* Optional monotonic clock override */
} q4_hyp_host_backend_t;

typedef struct q4_hyp_host_waiter_s {
    uint8_t           in_use;
    uint8_t           pad[3];
    uint32_t          priority;
    uint32_t          owner_id;
    q4_hyp_modality_t modality;
    uint64_t          enqueue_seq;
} q4_hyp_host_waiter_t;

typedef struct q4_hyp_host_stats_s {
    q4_hyp_modality_t    active_mod;
    q4_hyp_power_state_t power_state;
    uint32_t             active_owner_id;
    uint32_t             active_priority;
    uint32_t             lease_gen;
    uint32_t             vtcm_bytes;
    uint32_t             vtcm_tier_mb;
    uint32_t             mod_switches;
    uint32_t             lease_acquires;
    uint32_t             preempt_requests;
    uint32_t             preempt_yields;
    uint32_t             barge_in_within_20ms;
    uint32_t             barge_in_over_20ms;
    uint32_t             idle_entries;
    uint32_t             idle_wakeups;
    uint32_t             hmx_power_off_calls; /* Hard #2095 invariant: ALWAYS 0 */
    uint32_t             hvx_power_off_calls; /* Hard #2095 invariant: ALWAYS 0 */
    uint32_t             dcvs_votes;
    uint32_t             ceng_votes;
    uint32_t             hvx_power_votes;
    uint32_t             hmx_power_votes;
    uint64_t             last_switch_us;
    uint64_t             max_switch_us;
    uint64_t             last_preempt_us;
    uint64_t             max_preempt_us;
} q4_hyp_host_stats_t;

typedef struct q4_hyp_host_coord_s {
    pthread_mutex_t       mu;
    pthread_cond_t        cv;
    bool                  cond_uses_monotonic;
    bool                  initialized;
    bool                  shutting_down;

    uintptr_t             vtcm_base;
    uint32_t              vtcm_bytes;
    uint8_t               vtcm_tier_mb;
    uint8_t               pad0[3];

    q4_hyp_host_backend_t backend;
    void                 *backend_ctx;
    q4_hyp_shm_ctrl_t    *shm_ctrl; /* Optional mirrored 256B shared control block */

    /* Protected by mu */
    q4_hyp_modality_t     active_mod;
    q4_hyp_power_state_t  power_state;
    uint32_t              active_owner_id;
    uint32_t              active_priority;
    uint32_t              active_ops;
    uint32_t              lease_gen;
    uint64_t              next_enqueue_seq;
    q4_hyp_host_waiter_t  waiters[Q4_HYP_HOST_MAX_WAITERS];

    /* Lock-free atomic preemption fields for zero-lock worker polling */
    _Atomic uint32_t      preempt_req;
    _Atomic uint32_t      preempt_target_mod;
    _Atomic uint32_t      preempt_seq;
    _Atomic uint32_t      preempt_ack_seq;
    _Atomic uint32_t      preempt_requester_id;
    _Atomic uint64_t      preempt_requested_us;
    _Atomic uint64_t      preempt_deadline_us;

    /* Idle power & vote accounting (protected by mu) */
    uint32_t              idle_timeout_ms;
    uint64_t              idle_timeout_us;
    uint64_t              last_activity_us;
    uint32_t              dcvs_votes;
    uint32_t              ceng_votes;
    uint32_t              hvx_power_votes;
    uint32_t              hmx_power_votes;

    /* Telemetry (protected by mu) */
    uint32_t              mod_switches;
    uint32_t              lease_acquires;
    uint32_t              preempt_requests;
    uint32_t              preempt_yields;
    uint32_t              barge_in_within_20ms;
    uint32_t              barge_in_over_20ms;
    uint32_t              idle_entries;
    uint32_t              idle_wakeups;
    uint32_t              hmx_power_off_calls;
    uint32_t              hvx_power_off_calls;
    uint64_t              last_switch_us;
    uint64_t              max_switch_us;
    uint64_t              last_preempt_us;
    uint64_t              max_preempt_us;
} q4_hyp_host_coord_t;

/* Lifecycle */
int  q4_hyp_host_init(q4_hyp_host_coord_t *hc,
                      uintptr_t vtcm_base,
                      uint32_t vtcm_bytes,
                      const q4_hyp_host_backend_t *backend_opt,
                      void *backend_ctx,
                      q4_hyp_shm_ctrl_t *shm_ctrl_opt,
                      uint32_t idle_timeout_ms);

int  q4_hyp_host_destroy(q4_hyp_host_coord_t *hc);

/* Priority-aware exclusive lease acquisition (blocks up to timeout_ms; 0 = try-once).
 * Automatically signals <= 20 ms preemption when priority > current holder's priority. */
int  q4_hyp_host_acquire_lease(q4_hyp_host_coord_t *hc,
                               q4_hyp_modality_t mod,
                               uint32_t owner_id,
                               uint32_t priority,
                               uint32_t timeout_ms,
                               q4_hyp_lease_t *out_lease);

/* Release lease & immediately wake highest-priority waiter. */
int  q4_hyp_host_release_lease(q4_hyp_host_coord_t *hc,
                               q4_hyp_lease_t *lease);

/* Explicit <= 20 ms barge-in preemption signal & cancellation. */
int  q4_hyp_host_trigger_barge_in(q4_hyp_host_coord_t *hc,
                                  q4_hyp_modality_t target_mod,
                                  uint32_t requester_id,
                                  uint64_t budget_us);

void q4_hyp_host_clear_preempt(q4_hyp_host_coord_t *hc);

/* Lock-free fast preemption poll for active LLM/DiT/ViT workers (safe inside hot loops). */
bool q4_hyp_host_poll_preempt(const q4_hyp_host_coord_t *hc,
                              const q4_hyp_lease_t *lease);

/* #2095-safe DCVS/CENG MIN idle power control (0 calls to HMX power-off!). */
int  q4_hyp_host_force_idle_power(q4_hyp_host_coord_t *hc);
int  q4_hyp_host_check_idle(q4_hyp_host_coord_t *hc);

/* Thread-safe telemetry snapshot. */
int  q4_hyp_host_get_stats(q4_hyp_host_coord_t *hc,
                           q4_hyp_host_stats_t *out_stats);

/* Monotonic host timestamp helper in microseconds. */
uint64_t q4_hyp_host_monotonic_us(void);

#ifdef __cplusplus
}
#endif

#endif /* Q4_CDSP_HYPERVISOR_HOST_H */
