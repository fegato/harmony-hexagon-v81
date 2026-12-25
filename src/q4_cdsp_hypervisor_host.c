/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * src/q4_cdsp_hypervisor_host.c — Host-Side Single-PD CDSP Lease Coordinator
 *                                 & <= 20 ms Barge-In Preemption Engine
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "q4_cdsp_hypervisor_host.h"

#include <errno.h>
#include <string.h>
#include <time.h>

uint64_t q4_hyp_host_monotonic_us(void) {
    struct timespec ts;
    memset(&ts, 0, sizeof(ts));
#if defined(CLOCK_MONOTONIC)
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
    }
#endif
    if (clock_gettime(CLOCK_REALTIME, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
    }
    return 0ULL;
}

static inline uint64_t hc_now_us(const q4_hyp_host_coord_t *hc) {
    if (hc && hc->backend.now_us) {
        return hc->backend.now_us(hc->backend_ctx);
    }
    return q4_hyp_host_monotonic_us();
}

static void hc_compute_abs_timeout(const q4_hyp_host_coord_t *hc,
                                   uint32_t timeout_ms,
                                   struct timespec *out_ts) {
    memset(out_ts, 0, sizeof(*out_ts));
#if defined(CLOCK_MONOTONIC)
    const clockid_t clk = hc->cond_uses_monotonic ? CLOCK_MONOTONIC : CLOCK_REALTIME;
#else
    (void)hc;
    const clockid_t clk = CLOCK_REALTIME;
#endif
    (void)clock_gettime(clk, out_ts);
    const uint64_t add_ns = (uint64_t)timeout_ms * 1000000ULL;
    const uint64_t total_ns = (uint64_t)out_ts->tv_nsec + add_ns;
    out_ts->tv_sec  += (time_t)(total_ns / 1000000000ULL);
    out_ts->tv_nsec  = (long)(total_ns % 1000000000ULL);
}

static void hc_sync_shm_locked(q4_hyp_host_coord_t *hc) {
    if (!hc->shm_ctrl) return;
    q4_hyp_shm_ctrl_t *s = hc->shm_ctrl;
    s->magic                = Q4_HYP_ABI_MAGIC;
    s->version              = Q4_HYP_ABI_VERSION;
    s->preempt_req          = atomic_load_explicit(&hc->preempt_req, memory_order_relaxed);
    s->preempt_target_mod   = atomic_load_explicit(&hc->preempt_target_mod, memory_order_relaxed);
    s->preempt_seq          = atomic_load_explicit(&hc->preempt_seq, memory_order_relaxed);
    s->preempt_requester_id = atomic_load_explicit(&hc->preempt_requester_id, memory_order_relaxed);
    s->preempt_deadline_us  = atomic_load_explicit(&hc->preempt_deadline_us, memory_order_relaxed);
    s->idle_timeout_ms      = hc->idle_timeout_ms;

    s->active_mod           = (uint32_t)hc->active_mod;
    s->power_state          = (uint32_t)hc->power_state;
    s->active_owner_id      = hc->active_owner_id;
    s->active_ops           = hc->active_ops;
    s->lease_gen            = hc->lease_gen;
    s->preempt_ack_seq      = atomic_load_explicit(&hc->preempt_ack_seq, memory_order_relaxed);
    s->vtcm_bytes           = hc->vtcm_bytes;
    s->vtcm_tier_mb         = hc->vtcm_tier_mb;

    s->mod_switches         = hc->mod_switches;
    s->preempt_yields       = hc->preempt_yields;
    s->idle_entries         = hc->idle_entries;
    s->idle_wakeups         = hc->idle_wakeups;
    s->hmx_power_off_calls  = hc->hmx_power_off_calls;
    s->hvx_power_off_calls  = hc->hvx_power_off_calls;
    s->last_preempt_us      = hc->last_preempt_us;
    s->max_preempt_us       = hc->max_preempt_us;

    s->dcvs_votes           = hc->dcvs_votes;
    s->ceng_votes           = hc->ceng_votes;
    s->hvx_power_votes      = hc->hvx_power_votes;
    s->hmx_power_votes      = hc->hmx_power_votes;
}

static inline uint64_t hc_sat_add_u64(uint64_t a, uint64_t b) {
    return (UINT64_MAX - a < b) ? UINT64_MAX : (a + b);
}

static void hc_signal_preempt_locked(q4_hyp_host_coord_t *hc,
                                     q4_hyp_modality_t target_mod,
                                     uint32_t requester_id,
                                     uint64_t budget_us,
                                     uint64_t now_us) {
    if (budget_us == 0ULL || budget_us > Q4_HYP_DEFAULT_PREEMPT_BUDGET_US) {
        budget_us = Q4_HYP_DEFAULT_PREEMPT_BUDGET_US;
    }
    const uint64_t deadline = hc_sat_add_u64(now_us, budget_us);
    const uint32_t already_req = atomic_load_explicit(&hc->preempt_req, memory_order_relaxed);
    atomic_store_explicit(&hc->preempt_target_mod, (uint32_t)target_mod, memory_order_relaxed);
    atomic_store_explicit(&hc->preempt_requester_id, requester_id, memory_order_relaxed);
    if (!already_req) {
        atomic_store_explicit(&hc->preempt_requested_us, now_us, memory_order_relaxed);
    }
    atomic_store_explicit(&hc->preempt_deadline_us, deadline, memory_order_relaxed);
    atomic_fetch_add_explicit(&hc->preempt_seq, 1u, memory_order_acq_rel);
    atomic_store_explicit(&hc->preempt_req, 1u, memory_order_release);
    hc->preempt_requests++;
    hc_sync_shm_locked(hc);

    if (hc->backend.on_preempt_signal) {
        hc->backend.on_preempt_signal(hc->backend_ctx, target_mod, requester_id, deadline);
    }
}

/* Reconcile sticky preempt_req when an implicitly-preempting waiter departs (BUSY/TIMEOUT/err).
 * If another higher-priority waiter remains queued, retarget preemption to it; otherwise clear! */
static void hc_reconcile_preempt_on_depart_locked(q4_hyp_host_coord_t *hc,
                                                  uint32_t departing_owner_id,
                                                  bool had_triggered_preempt) {
    if (!had_triggered_preempt) return;
    if (atomic_load_explicit(&hc->preempt_req, memory_order_acquire) == 0u) return;
    const uint32_t req_id = atomic_load_explicit(&hc->preempt_requester_id, memory_order_relaxed);
    if (req_id != departing_owner_id) return;

    uint32_t best_idx = Q4_HYP_HOST_MAX_WAITERS;
    for (uint32_t i = 0u; i < Q4_HYP_HOST_MAX_WAITERS; ++i) {
        if (!hc->waiters[i].in_use) continue;
        if (hc->active_ops > 0u && hc->waiters[i].priority <= hc->active_priority) continue;
        if (best_idx >= Q4_HYP_HOST_MAX_WAITERS ||
            hc->waiters[i].priority > hc->waiters[best_idx].priority ||
            (hc->waiters[i].priority == hc->waiters[best_idx].priority &&
             hc->waiters[i].enqueue_seq < hc->waiters[best_idx].enqueue_seq)) {
            best_idx = i;
        }
    }
    if (best_idx < Q4_HYP_HOST_MAX_WAITERS) {
        atomic_store_explicit(&hc->preempt_target_mod, (uint32_t)hc->waiters[best_idx].modality, memory_order_relaxed);
        atomic_store_explicit(&hc->preempt_requester_id, hc->waiters[best_idx].owner_id, memory_order_relaxed);
    } else {
        atomic_store_explicit(&hc->preempt_req, 0u, memory_order_release);
    }
    hc_sync_shm_locked(hc);
}

static bool hc_waiter_is_best_locked(const q4_hyp_host_coord_t *hc, uint32_t my_idx) {
    const q4_hyp_host_waiter_t *me = &hc->waiters[my_idx];
    for (uint32_t i = 0u; i < Q4_HYP_HOST_MAX_WAITERS; ++i) {
        if (i == my_idx || !hc->waiters[i].in_use) continue;
        if (hc->waiters[i].priority > me->priority) return false;
        if (hc->waiters[i].priority == me->priority &&
            hc->waiters[i].enqueue_seq < me->enqueue_seq) {
            return false;
        }
    }
    return true;
}

static int hc_apply_idle_min_locked(q4_hyp_host_coord_t *hc, uint64_t now_us) {
    if (hc->active_ops > 0u) return Q4_HYP_ERR_BUSY;
    if (hc->power_state == Q4_HYP_PWR_IDLE_MIN) return Q4_HYP_OK;

    /* #2095 SAFE: ONLY DCVS/CENG MIN step-down; NEVER HMX/HVX power-off! */
    if (hc->backend.on_set_power_idle_min) {
        int rc = hc->backend.on_set_power_idle_min(hc->backend_ctx);
        if (rc != Q4_HYP_OK) return rc;
    }
    hc->dcvs_votes       = 0u;
    hc->ceng_votes       = 0u;
    hc->power_state      = Q4_HYP_PWR_IDLE_MIN;
    hc->idle_entries++;
    if (now_us > hc->last_activity_us) hc->last_activity_us = now_us;
    hc_sync_shm_locked(hc);
    return Q4_HYP_OK;
}

int q4_hyp_host_init(q4_hyp_host_coord_t *hc,
                     uintptr_t vtcm_base,
                     uint32_t vtcm_bytes,
                     const q4_hyp_host_backend_t *backend_opt,
                     void *backend_ctx,
                     q4_hyp_shm_ctrl_t *shm_ctrl_opt,
                     uint32_t idle_timeout_ms) {
    if (!hc) return Q4_HYP_ERR_ARG;
    if (vtcm_base == 0u || (vtcm_base & (Q4_HYP_ALIGN_HMX_CROUTON - 1u)) != 0u) {
        return Q4_HYP_ERR_ALIGN;
    }
    if (vtcm_bytes < Q4_HYP_VTCM_MIN_BYTES) {
        return Q4_HYP_ERR_VTCM;
    }
    if (vtcm_base + (uintptr_t)vtcm_bytes < vtcm_base) {
        return Q4_HYP_ERR_VTCM;
    }

    memset(hc, 0, sizeof(*hc));
    if (pthread_mutex_init(&hc->mu, NULL) != 0) {
        return Q4_HYP_ERR_STATE;
    }

    pthread_condattr_t cattr;
    if (pthread_condattr_init(&cattr) != 0) {
        (void)pthread_mutex_destroy(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
#if defined(CLOCK_MONOTONIC)
    if (pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC) == 0) {
        hc->cond_uses_monotonic = true;
    }
#endif
    if (pthread_cond_init(&hc->cv, &cattr) != 0) {
        (void)pthread_condattr_destroy(&cattr);
        (void)pthread_mutex_destroy(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
    (void)pthread_condattr_destroy(&cattr);

    atomic_init(&hc->preempt_req, 0u);
    atomic_init(&hc->preempt_target_mod, (uint32_t)Q4_HYP_MOD_IDLE);
    atomic_init(&hc->preempt_seq, 0u);
    atomic_init(&hc->preempt_ack_seq, 0u);
    atomic_init(&hc->preempt_requester_id, 0u);
    atomic_init(&hc->preempt_requested_us, 0ULL);
    atomic_init(&hc->preempt_deadline_us, 0ULL);

    hc->vtcm_base    = vtcm_base;
    hc->vtcm_bytes   = vtcm_bytes;
    hc->vtcm_tier_mb = q4_hyp_vtcm_tier_mb(vtcm_bytes);
    if (backend_opt) hc->backend = *backend_opt;
    hc->backend_ctx  = backend_ctx;
    hc->shm_ctrl     = shm_ctrl_opt;

    if (idle_timeout_ms > Q4_HYP_MAX_IDLE_TIMEOUT_MS) {
        idle_timeout_ms = Q4_HYP_MAX_IDLE_TIMEOUT_MS;
    }
    hc->idle_timeout_ms  = idle_timeout_ms;
    hc->idle_timeout_us  = (uint64_t)idle_timeout_ms * 1000ULL;
    hc->last_activity_us = hc_now_us(hc);
    hc->active_mod       = Q4_HYP_MOD_IDLE;
    hc->power_state      = Q4_HYP_PWR_TURBO;
    hc->dcvs_votes       = 1u;
    hc->ceng_votes       = 1u;
    hc->hvx_power_votes  = 1u;
    hc->hmx_power_votes  = 1u;
    hc->initialized      = true;

    hc_sync_shm_locked(hc);
    return Q4_HYP_OK;
}

int q4_hyp_host_destroy(q4_hyp_host_coord_t *hc) {
    if (!hc) return Q4_HYP_ERR_ARG;

    (void)pthread_mutex_lock(&hc->mu);
    if (!hc->initialized) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
    if (hc->active_ops > 0u) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_BUSY;
    }
    for (uint32_t i = 0u; i < Q4_HYP_HOST_MAX_WAITERS; ++i) {
        if (hc->waiters[i].in_use) {
            (void)pthread_mutex_unlock(&hc->mu);
            return Q4_HYP_ERR_BUSY;
        }
    }

    hc->shutting_down = true;
    (void)pthread_cond_broadcast(&hc->cv);

    /* Ensure zero leaked votes on final shutdown */
    hc->dcvs_votes      = 0u;
    hc->ceng_votes      = 0u;
    hc->hvx_power_votes = 0u;
    hc->hmx_power_votes = 0u;
    hc->active_mod      = Q4_HYP_MOD_IDLE;
    hc->power_state     = Q4_HYP_PWR_SHUTDOWN;
    hc->initialized     = false;
    atomic_store_explicit(&hc->preempt_req, 0u, memory_order_release);
    hc_sync_shm_locked(hc);

    (void)pthread_mutex_unlock(&hc->mu);
    (void)pthread_cond_destroy(&hc->cv);
    (void)pthread_mutex_destroy(&hc->mu);
    return Q4_HYP_OK;
}

int q4_hyp_host_acquire_lease(q4_hyp_host_coord_t *hc,
                              q4_hyp_modality_t mod,
                              uint32_t owner_id,
                              uint32_t priority,
                              uint32_t timeout_ms,
                              q4_hyp_lease_t *out_lease) {
    if (!hc || !out_lease || owner_id == 0u || !q4_hyp_modality_is_compute(mod)) {
        return Q4_HYP_ERR_ARG;
    }
    memset(out_lease, 0, sizeof(*out_lease));

    if (priority == 0u) {
        priority = (uint32_t)q4_hyp_default_priority(mod);
    }

    (void)pthread_mutex_lock(&hc->mu);
    if (!hc->initialized || hc->shutting_down) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }

    /* Register waiter slot for strict priority ordering + FIFO tie-breaking */
    uint32_t wslot = Q4_HYP_HOST_MAX_WAITERS;
    for (uint32_t i = 0u; i < Q4_HYP_HOST_MAX_WAITERS; ++i) {
        if (!hc->waiters[i].in_use) {
            wslot = i;
            break;
        }
    }
    if (wslot >= Q4_HYP_HOST_MAX_WAITERS) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_OOM;
    }

    hc->waiters[wslot].in_use      = 1u;
    hc->waiters[wslot].priority    = priority;
    hc->waiters[wslot].owner_id    = owner_id;
    hc->waiters[wslot].modality    = mod;
    hc->waiters[wslot].enqueue_seq = ++hc->next_enqueue_seq;

    struct timespec abs_ts;
    if (timeout_ms > 0u) {
        hc_compute_abs_timeout(hc, timeout_ms, &abs_ts);
    }

    bool triggered_preempt = false;
    while (hc->initialized && !hc->shutting_down) {
        if (hc->active_ops == 0u && hc_waiter_is_best_locked(hc, wslot)) {
            break;
        }

        /* Higher-priority modality (e.g. Voice barge-in) signals <= 20 ms cooperative yield */
        if (hc->active_ops > 0u && priority > hc->active_priority && !triggered_preempt) {
            const uint64_t now_us = hc_now_us(hc);
            hc_signal_preempt_locked(hc, mod, owner_id, Q4_HYP_DEFAULT_PREEMPT_BUDGET_US, now_us);
            triggered_preempt = true;
        }

        if (timeout_ms == 0u) {
            hc->waiters[wslot].in_use = 0u;
            hc_reconcile_preempt_on_depart_locked(hc, owner_id, triggered_preempt);
            if (hc->active_ops == 0u) {
                (void)pthread_cond_broadcast(&hc->cv);
            }
            (void)pthread_mutex_unlock(&hc->mu);
            return Q4_HYP_ERR_BUSY;
        }

        int wrc = pthread_cond_timedwait(&hc->cv, &hc->mu, &abs_ts);
        if (wrc == ETIMEDOUT) {
            if (hc->active_ops == 0u && hc_waiter_is_best_locked(hc, wslot)) {
                break;
            }
            hc->waiters[wslot].in_use = 0u;
            hc_reconcile_preempt_on_depart_locked(hc, owner_id, triggered_preempt);
            if (hc->active_ops == 0u) {
                (void)pthread_cond_broadcast(&hc->cv);
            }
            (void)pthread_mutex_unlock(&hc->mu);
            return Q4_HYP_ERR_TIMEOUT;
        }
    }

    hc->waiters[wslot].in_use = 0u;
    if (!hc->initialized || hc->shutting_down) {
        hc_reconcile_preempt_on_depart_locked(hc, owner_id, triggered_preempt);
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }

    const uint64_t t0 = hc_now_us(hc);

    /* Wake DCVS/CENG if currently in #2095-safe IDLE_MIN */
    if (hc->power_state == Q4_HYP_PWR_IDLE_MIN) {
        if (hc->backend.on_set_power_turbo) {
            int prc = hc->backend.on_set_power_turbo(hc->backend_ctx);
            if (prc != Q4_HYP_OK) {
                hc_reconcile_preempt_on_depart_locked(hc, owner_id, triggered_preempt);
                hc_sync_shm_locked(hc);
                (void)pthread_cond_broadcast(&hc->cv);
                (void)pthread_mutex_unlock(&hc->mu);
                return prc;
            }
        }
        hc->dcvs_votes  = 1u;
        hc->ceng_votes  = 1u;
        hc->power_state = Q4_HYP_PWR_TURBO;
        hc->idle_wakeups++;
    }

    const q4_hyp_modality_t prev_mod = hc->active_mod;
    const uint32_t next_gen = hc->lease_gen + 1u;
    if (hc->backend.on_switch_modality) {
        int brc = hc->backend.on_switch_modality(hc->backend_ctx, prev_mod, mod, owner_id, next_gen);
        if (brc != Q4_HYP_OK) {
            hc_reconcile_preempt_on_depart_locked(hc, owner_id, triggered_preempt);
            hc_sync_shm_locked(hc);
            (void)pthread_cond_broadcast(&hc->cv);
            (void)pthread_mutex_unlock(&hc->mu);
            return brc;
        }
    }

    const uint64_t t1 = hc_now_us(hc);
    if (prev_mod != mod) {
        hc->mod_switches++;
        const uint64_t sw_us = (t1 >= t0) ? (t1 - t0) : 0ULL;
        hc->last_switch_us = sw_us;
        if (sw_us > hc->max_switch_us) hc->max_switch_us = sw_us;
    }

    hc->active_mod       = mod;
    hc->active_owner_id  = owner_id;
    hc->active_priority  = priority;
    hc->active_ops       = 1u;
    hc->lease_gen        = next_gen;
    hc->lease_acquires++;
    hc->last_activity_us = t1;

    /* Complete preemption telemetry if this acquire satisfies an active preemption */
    if (atomic_load_explicit(&hc->preempt_req, memory_order_acquire) != 0u &&
        atomic_load_explicit(&hc->preempt_target_mod, memory_order_relaxed) == (uint32_t)mod) {
        const uint32_t req_id = atomic_load_explicit(&hc->preempt_requester_id, memory_order_relaxed);
        if (req_id == 0u || req_id == owner_id) {
            const uint64_t req_us = atomic_load_explicit(&hc->preempt_requested_us, memory_order_relaxed);
            const uint64_t lat_us = (t1 >= req_us && req_us > 0ULL) ? (t1 - req_us) : 0ULL;
            hc->last_preempt_us = lat_us;
            if (lat_us > hc->max_preempt_us) hc->max_preempt_us = lat_us;
            if (lat_us <= Q4_HYP_DEFAULT_PREEMPT_BUDGET_US) {
                hc->barge_in_within_20ms++;
            } else {
                hc->barge_in_over_20ms++;
            }
            const uint32_t seq = atomic_load_explicit(&hc->preempt_seq, memory_order_relaxed);
            atomic_store_explicit(&hc->preempt_ack_seq, seq, memory_order_relaxed);
            atomic_store_explicit(&hc->preempt_req, 0u, memory_order_release);
        }
    }

    out_lease->modality    = mod;
    out_lease->owner_id    = owner_id;
    out_lease->priority    = priority;
    out_lease->lease_gen   = next_gen;
    out_lease->acquired_us = t1;
    out_lease->vtcm_base   = hc->vtcm_base;
    out_lease->vtcm_bytes  = hc->vtcm_bytes;
    out_lease->active      = 1u;

    hc_sync_shm_locked(hc);
    (void)pthread_mutex_unlock(&hc->mu);
    return Q4_HYP_OK;
}

int q4_hyp_host_release_lease(q4_hyp_host_coord_t *hc,
                              q4_hyp_lease_t *lease) {
    if (!hc || !lease) return Q4_HYP_ERR_ARG;

    (void)pthread_mutex_lock(&hc->mu);
    if (!hc->initialized) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
    if (!lease->active ||
        hc->active_ops == 0u ||
        hc->active_mod != lease->modality ||
        hc->active_owner_id != lease->owner_id ||
        hc->lease_gen != lease->lease_gen) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STALE_LEASE;
    }

    if (hc->backend.on_release_modality) {
        (void)hc->backend.on_release_modality(hc->backend_ctx,
                                              lease->modality,
                                              lease->owner_id,
                                              lease->lease_gen);
    }

    hc->active_ops       = 0u;
    hc->active_owner_id  = 0u;
    hc->active_priority  = 0u;
    hc->last_activity_us = hc_now_us(hc);

    if (atomic_load_explicit(&hc->preempt_req, memory_order_acquire) != 0u) {
        hc->preempt_yields++;
    }

    lease->active = 0u;
    hc_sync_shm_locked(hc);
    (void)pthread_cond_broadcast(&hc->cv);
    (void)pthread_mutex_unlock(&hc->mu);
    return Q4_HYP_OK;
}

int q4_hyp_host_trigger_barge_in(q4_hyp_host_coord_t *hc,
                                 q4_hyp_modality_t target_mod,
                                 uint32_t requester_id,
                                 uint64_t budget_us) {
    if (!hc || requester_id == 0u || !q4_hyp_modality_is_compute(target_mod)) {
        return Q4_HYP_ERR_ARG;
    }

    (void)pthread_mutex_lock(&hc->mu);
    if (!hc->initialized || hc->shutting_down) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
    const uint64_t now_us = hc_now_us(hc);
    hc_signal_preempt_locked(hc, target_mod, requester_id, budget_us, now_us);
    (void)pthread_mutex_unlock(&hc->mu);
    return Q4_HYP_OK;
}

void q4_hyp_host_clear_preempt(q4_hyp_host_coord_t *hc) {
    if (!hc) return;
    (void)pthread_mutex_lock(&hc->mu);
    if (hc->initialized) {
        atomic_store_explicit(&hc->preempt_req, 0u, memory_order_release);
        hc_sync_shm_locked(hc);
    }
    (void)pthread_mutex_unlock(&hc->mu);
}

bool q4_hyp_host_poll_preempt(const q4_hyp_host_coord_t *hc,
                              const q4_hyp_lease_t *lease) {
    if (!hc || !lease || !lease->active) return false;
    if (atomic_load_explicit(&hc->preempt_req, memory_order_acquire) == 0u) {
        return false;
    }
    const uint32_t target = atomic_load_explicit(&hc->preempt_target_mod, memory_order_relaxed);
    if (target == (uint32_t)lease->modality) {
        const uint32_t req_id = atomic_load_explicit(&hc->preempt_requester_id, memory_order_relaxed);
        return (req_id != lease->owner_id);
    }
    return true;
}

int q4_hyp_host_force_idle_power(q4_hyp_host_coord_t *hc) {
    if (!hc) return Q4_HYP_ERR_ARG;
    (void)pthread_mutex_lock(&hc->mu);
    if (!hc->initialized) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
    int rc = hc_apply_idle_min_locked(hc, hc_now_us(hc));
    (void)pthread_mutex_unlock(&hc->mu);
    return rc;
}

int q4_hyp_host_check_idle(q4_hyp_host_coord_t *hc) {
    if (!hc) return Q4_HYP_ERR_ARG;
    (void)pthread_mutex_lock(&hc->mu);
    if (!hc->initialized) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
    int rc = Q4_HYP_OK;
    const uint64_t now_us = hc_now_us(hc);
    if (hc->power_state == Q4_HYP_PWR_TURBO &&
        hc->active_ops == 0u &&
        hc->idle_timeout_us > 0ULL &&
        now_us >= hc->last_activity_us &&
        (now_us - hc->last_activity_us) >= hc->idle_timeout_us) {
        rc = hc_apply_idle_min_locked(hc, now_us);
    }
    (void)pthread_mutex_unlock(&hc->mu);
    return rc;
}

int q4_hyp_host_get_stats(q4_hyp_host_coord_t *hc,
                          q4_hyp_host_stats_t *out_stats) {
    if (!hc || !out_stats) return Q4_HYP_ERR_ARG;
    memset(out_stats, 0, sizeof(*out_stats));

    (void)pthread_mutex_lock(&hc->mu);
    out_stats->active_mod           = hc->active_mod;
    out_stats->power_state          = hc->power_state;
    out_stats->active_owner_id      = hc->active_owner_id;
    out_stats->active_priority      = hc->active_priority;
    out_stats->lease_gen            = hc->lease_gen;
    out_stats->vtcm_bytes           = hc->vtcm_bytes;
    out_stats->vtcm_tier_mb         = hc->vtcm_tier_mb;
    out_stats->mod_switches         = hc->mod_switches;
    out_stats->lease_acquires       = hc->lease_acquires;
    out_stats->preempt_requests     = hc->preempt_requests;
    out_stats->preempt_yields       = hc->preempt_yields;
    out_stats->barge_in_within_20ms = hc->barge_in_within_20ms;
    out_stats->barge_in_over_20ms   = hc->barge_in_over_20ms;
    out_stats->idle_entries         = hc->idle_entries;
    out_stats->idle_wakeups         = hc->idle_wakeups;
    out_stats->hmx_power_off_calls  = hc->hmx_power_off_calls;
    out_stats->hvx_power_off_calls  = hc->hvx_power_off_calls;
    out_stats->dcvs_votes           = hc->dcvs_votes;
    out_stats->ceng_votes           = hc->ceng_votes;
    out_stats->hvx_power_votes      = hc->hvx_power_votes;
    out_stats->hmx_power_votes      = hc->hmx_power_votes;
    out_stats->last_switch_us       = hc->last_switch_us;
    out_stats->max_switch_us        = hc->max_switch_us;
    out_stats->last_preempt_us      = hc->last_preempt_us;
    out_stats->max_preempt_us       = hc->max_preempt_us;
    (void)pthread_mutex_unlock(&hc->mu);
    return Q4_HYP_OK;
}
