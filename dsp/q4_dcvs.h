/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * q4_dcvs.h — Deterministic CDSP Idle-Sleep & DCVS/HVX/HMX/DDR Vote Manager
 *
 * Implements SM8850-verified CDSP idle-sleep release semantics:
 *   - Releases active CDSP clock/bus/DDR/latency locks after configurable idle timeout
 *     (default 2000 ms, armed only after q4_dsp_init_session() completes) or explicit
 *     Voice/Audio turn-taking release_idle RPC hook (Q4_OP_SET_POWER_MODE):
 *       1. Quiesce async HMX queue & verify hmx_lock_depth == 0
 *       2. Release persistent HVX worker locks (zero overhead on active decode)
 *       3. Lower HMX clock floor (HAP_power_set_HMX_v2 set_power=FALSE, set_clock=TRUE,
 *          pick_default=TRUE, min=MIN, max=MAX) while keeping HVX & HMX power safely
 *          attached to our active HAP_compute_res VTCM context! (SM8850 hardware rule:
 *          calling HAP_power_set_HMX_v2(power_up=FALSE) / HAP_power_set_HVX(FALSE) while
 *          HAP_compute_res/VTCM remains acquired corrupts HMX/VTCM -> permanent cos=-nan!)
 *       4. Clear CENG bus vote (HAP_DCVS_VCORNER_DISABLE)
 *       5. Release DCVS_v3 (VCORNER_DISABLE, POWER_SAVER_MODE, LPM_ENABLE_ALL,
 *          DDR perf mode=0, protected bus corners=0)
 *       6. Release sticky sleep latency vote (65535 us)
 *   - Keeps VTCM + HVX/HMX power attachment intact across deep sleep (0 VTCM/HMX corruption)
 *     and releases HVX/HMX power ONLY on q4_dcvs_shutdown() after q4_vtcm_release().
 *   - Automatically re-acquires full turbo votes in exact reverse order on the
 *     next inference command before locking HVX/HMX (0 leaked votes, idempotent).
 *
 * Header-only ISO C11 (matches q4_dma_pace.h & q4_smmu_quarantine.h; zero dynamic
 * allocation; compiled on Hexagon cDSP and all host/CI/Static Analyzer suites).
 */
#ifndef Q4_DCVS_H
#define Q4_DCVS_H

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Non-destructive Q4_OP_PING capability bit (cpl->flags) advertising D1 auto idle deep sleep
 * (uses bit 26 to stay disjoint from bit 25 Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK_MROPE3D). */
#ifndef Q4_DSP_CAP_IDLE_DEEP_SLEEP
#define Q4_DSP_CAP_IDLE_DEEP_SLEEP       (1u << 26)
#endif

#ifndef Q4_DSP_SFLAG_NO_DCVS_LATENCY
#define Q4_DSP_SFLAG_NO_DCVS_LATENCY     (1u << 31)
#endif

/* Q4_OP_SET_POWER_MODE cmd->power_mode values (zero FastRPC ABI breaks) */
#define Q4_POWER_MODE_DEEP_SLEEP         0u /* Immediate full CDSP/HVX/HMX/DDR deep sleep */
#define Q4_POWER_MODE_TURBO              1u /* Active turbo DCVS_v3 MAX + CENG + HVX + HMX */
#define Q4_POWER_MODE_RELEASE_IDLE       2u /* Explicit Voice/Audio turn-taking release_idle hook */

/* Optional Q4_OP_SET_POWER_MODE idle timeout control tag:
 *   cmd->arg[2] == Q4_DCVS_IDLE_CTRL_MAGIC
 *   cmd->arg[3] == idle_timeout_ms (0 = disable auto timer; 1..3600000 ms) */
#define Q4_DCVS_IDLE_CTRL_MAGIC          0x44435653u /* "DCVS" */
#define Q4_DCVS_DEFAULT_IDLE_TIMEOUT_MS  2000u       /* 2.0 s default (llama.cpp#35557) */
#define Q4_DCVS_MAX_IDLE_TIMEOUT_MS      3600000u    /* 1 hour upper clamp */
#define Q4_DCVS_WATCH_MAX_CHUNK_US       250000ULL   /* 250 ms bounded wake chunk for clean close */

/* Canonical HAP_DCVS_VCORNER numeric equivalents for portable state reporting */
#define Q4_DCVS_CORNER_DISABLE           0u
#define Q4_DCVS_CORNER_MAX               255u
#define Q4_DCVS_SLEEP_LATENCY_DEFAULT_US 65535u

typedef enum q4_dcvs_state_e {
    Q4_DCVS_STATE_UNINIT     = 0,
    Q4_DCVS_STATE_ACTIVE     = 1,
    Q4_DCVS_STATE_DEEP_SLEEP = 2
} q4_dcvs_state_t;

typedef enum q4_dcvs_poll_action_e {
    Q4_DCVS_POLL_PARK        = 0, /* Sleep indefinitely on futex (already asleep, busy, or disabled) */
    Q4_DCVS_POLL_SLEEP_US    = 1, /* Wait *out_sleep_us then re-check */
    Q4_DCVS_POLL_ENTER_SLEEP = 2  /* Idle timeout elapsed while active & idle -> release now */
} q4_dcvs_poll_action_t;

/* Platform callbacks (real HAP/QuRT on Hexagon cDSP; deterministic mock in host unit tests).
 *
 * SM8850 hardware safety invariant:
 *   - set_hvx_power / set_hmx_power attach/detach session-lifetime HVX & HMX power votes:
 *     called ONCE on q4_dcvs_init() (power_up=1) and ONCE on q4_dcvs_shutdown() (power_up=0,
 *     strictly AFTER q4_vtcm_release() releases HAP_compute_res). NEVER called with power_up=0
 *     during idle deep sleep while HAP_compute_res / VTCM remains active!
 *   - set_hmx_clock adjusts HMX clock floor cleanly across idle sleep <-> wake
 *     (HAP_power_set_HMX_v2 set_power=FALSE, set_clock=TRUE) with 0 VTCM/HMX corruption. */
typedef struct q4_dcvs_ops_s {
    int32_t (*quiesce_workers)(void *ctx);
    void    (*resume_workers)(void *ctx);
    int32_t (*set_dcvs_active)(void *ctx, uint32_t session_flags, int want_latency);
    int32_t (*set_dcvs_release)(void *ctx);
    int32_t (*reset_sleep_latency)(void *ctx, uint32_t latency_us);
    int32_t (*set_ceng_active)(void *ctx);
    int32_t (*set_ceng_release)(void *ctx);
    int32_t (*set_hvx_power)(void *ctx, int power_up);
    int32_t (*set_hmx_power)(void *ctx, int power_up);
    int32_t (*set_hmx_clock)(void *ctx, int turbo);
} q4_dcvs_ops_t;

typedef struct q4_dcvs_mgr_s {
    q4_dcvs_ops_t   ops;
    void           *ops_ctx;
    q4_dcvs_state_t state;
    uint32_t        session_flags;
    uint32_t        dcvs_corner;
    int32_t         last_power_rc;

    /* Active sleep-releasable turbo vote flags (5 total w/ latency; sum == 0 strictly in
     * DEEP_SLEEP and UNINIT; verified by q4_dcvs_vote_balance()). */
    uint8_t         dcvs_active;
    uint8_t         ceng_voted;
    uint8_t         hmx_clock_voted;
    uint8_t         workers_active;
    uint8_t         dcvs_latency_voted;
    /* Session-lifetime HVX/HMX power attachment flags (1 while open & HAP_compute_res active;
     * released to 0 ONLY in q4_dcvs_shutdown() after q4_vtcm_release()). */
    uint8_t         hvx_power_on;
    uint8_t         hmx_power_on;
    uint8_t         pad[1];

    /* Active command refcount & idle timer bookkeeping (all accessed under caller's pwr_lock) */
    uint32_t        active_cmds;
    uint32_t        idle_timeout_ms;
    uint64_t        idle_timeout_us;
    uint64_t        last_activity_us;

    /* Telemetry counters */
    uint32_t        deep_sleep_entries;
    uint32_t        deep_sleep_wakeups;
    uint32_t        aborted_sleeps;
    uint32_t        explicit_releases;
} q4_dcvs_mgr_t;

static inline uint32_t q4_dcvs_clamp_timeout_ms(uint32_t ms) {
    if (ms > Q4_DCVS_MAX_IDLE_TIMEOUT_MS) return Q4_DCVS_MAX_IDLE_TIMEOUT_MS;
    return ms;
}

static inline int q4_dcvs_want_latency(uint32_t session_flags) {
    return ((session_flags & Q4_DSP_SFLAG_NO_DCVS_LATENCY) == 0u) ? 1 : 0;
}

static inline int32_t q4_dcvs_apply_active_votes(q4_dcvs_mgr_t *m) {
    const int want_latency = q4_dcvs_want_latency(m->session_flags);
    int32_t rc = 0;

    if (m->ops.set_dcvs_active) {
        rc = m->ops.set_dcvs_active(m->ops_ctx, m->session_flags, want_latency);
    }
    m->dcvs_active = 1u;
    m->dcvs_corner = Q4_DCVS_CORNER_MAX;
    if (want_latency) {
        m->dcvs_latency_voted = 1u;
    } else if (m->dcvs_latency_voted) {
        if (m->ops.reset_sleep_latency) {
            (void)m->ops.reset_sleep_latency(m->ops_ctx, Q4_DCVS_SLEEP_LATENCY_DEFAULT_US);
        }
        m->dcvs_latency_voted = 0u;
    }

    if (!m->ceng_voted) {
        if (m->ops.set_ceng_active) {
            (void)m->ops.set_ceng_active(m->ops_ctx);
        }
        m->ceng_voted = 1u;
    }

    /* Session-lifetime HVX & HMX power attachment: acquire ONCE on init, NEVER re-toggle on wake. */
    if (!m->hvx_power_on) {
        if (m->ops.set_hvx_power) {
            (void)m->ops.set_hvx_power(m->ops_ctx, 1);
        }
        m->hvx_power_on = 1u;
    }

    if (!m->hmx_power_on) {
        if (m->ops.set_hmx_power) {
            (void)m->ops.set_hmx_power(m->ops_ctx, 1);
        }
        m->hmx_power_on    = 1u;
        m->hmx_clock_voted = 1u;
    } else if (!m->hmx_clock_voted) {
        if (m->ops.set_hmx_clock) {
            (void)m->ops.set_hmx_clock(m->ops_ctx, 1);
        }
        m->hmx_clock_voted = 1u;
    }

    if (!m->workers_active) {
        if (m->ops.resume_workers) {
            m->ops.resume_workers(m->ops_ctx);
        }
        m->workers_active = 1u;
    }

    m->state         = Q4_DCVS_STATE_ACTIVE;
    m->last_power_rc = rc;
    return rc;
}

static inline int32_t q4_dcvs_apply_release_votes(q4_dcvs_mgr_t *m) {
    int32_t rc = 0;

    /* Exact SM8850-safe reverse release order (keeps HVX & HMX power attached to active VTCM):
     *   workers quiesced -> HMX clock pick_default/MIN -> CENG DISABLE -> DCVS_v3 DISABLE +
     *   LPM_ENABLE_ALL + DDR perf=0 -> latency reset (65535 us). */
    m->workers_active = 0u;

    if (m->hmx_clock_voted) {
        if (m->ops.set_hmx_clock) {
            (void)m->ops.set_hmx_clock(m->ops_ctx, 0);
        }
        m->hmx_clock_voted = 0u;
    }

    if (m->ceng_voted) {
        if (m->ops.set_ceng_release) {
            (void)m->ops.set_ceng_release(m->ops_ctx);
        }
        m->ceng_voted = 0u;
    }

    if (m->dcvs_active) {
        if (m->ops.set_dcvs_release) {
            rc = m->ops.set_dcvs_release(m->ops_ctx);
        }
        m->dcvs_active = 0u;
    }
    m->dcvs_corner = Q4_DCVS_CORNER_DISABLE;

    if (m->dcvs_latency_voted) {
        if (m->ops.reset_sleep_latency) {
            (void)m->ops.reset_sleep_latency(m->ops_ctx, Q4_DCVS_SLEEP_LATENCY_DEFAULT_US);
        }
        m->dcvs_latency_voted = 0u;
    }

    m->state         = Q4_DCVS_STATE_DEEP_SLEEP;
    m->last_power_rc = rc;
    return rc;
}

/* Initialize manager and acquire initial active turbo votes (0 -> 1). */
static inline int32_t q4_dcvs_init(q4_dcvs_mgr_t *m,
                                   const q4_dcvs_ops_t *ops,
                                   void *ops_ctx,
                                   uint32_t session_flags,
                                   uint32_t idle_timeout_ms,
                                   uint64_t now_us) {
    if (!m) return -1;
    memset(m, 0, sizeof(*m));
    if (ops) m->ops = *ops;
    m->ops_ctx          = ops_ctx;
    m->session_flags    = session_flags;
    m->idle_timeout_ms  = q4_dcvs_clamp_timeout_ms(idle_timeout_ms);
    m->idle_timeout_us  = (uint64_t)m->idle_timeout_ms * 1000ULL;
    m->last_activity_us = now_us;
    return q4_dcvs_apply_active_votes(m);
}

/* Update session_flags (e.g. NO_DCVS_LATENCY A/B opt-out after open). */
static inline int32_t q4_dcvs_set_session_flags(q4_dcvs_mgr_t *m,
                                                uint32_t session_flags,
                                                uint64_t now_us) {
    if (!m || m->state == Q4_DCVS_STATE_UNINIT) return -1;
    m->session_flags = session_flags;
    if (m->state == Q4_DCVS_STATE_ACTIVE) {
        const int want_latency = q4_dcvs_want_latency(m->session_flags);
        if ((want_latency ? 1u : 0u) != m->dcvs_latency_voted) {
            m->last_activity_us = now_us;
            return q4_dcvs_apply_active_votes(m);
        }
    }
    return 0;
}

/* Configure auto idle timeout in ms (0 disables auto timer; >MAX clamped to MAX). */
static inline void q4_dcvs_set_idle_timeout_ms(q4_dcvs_mgr_t *m,
                                               uint32_t timeout_ms,
                                               uint64_t now_us) {
    if (!m) return;
    m->idle_timeout_ms = q4_dcvs_clamp_timeout_ms(timeout_ms);
    m->idle_timeout_us = (uint64_t)m->idle_timeout_ms * 1000ULL;
    if (m->state == Q4_DCVS_STATE_ACTIVE && now_us > m->last_activity_us) {
        m->last_activity_us = now_us;
    }
}

/* Mark start of an active inference command: wakes CDSP from DEEP_SLEEP if needed,
 * increments active_cmds, and updates last_activity_us. */
static inline int32_t q4_dcvs_begin_active(q4_dcvs_mgr_t *m, uint64_t now_us) {
    if (!m || m->state == Q4_DCVS_STATE_UNINIT) return -1;
    int32_t rc = 0;
    if (m->state == Q4_DCVS_STATE_DEEP_SLEEP) {
        rc = q4_dcvs_apply_active_votes(m);
        m->deep_sleep_wakeups++;
    }
    m->active_cmds++;
    m->last_activity_us = now_us;
    return rc;
}

/* Mark end of an active inference command: updates last_activity_us and decrements active_cmds.
 * Returns 1 if active_cmds reached 0 while ACTIVE with auto-idle enabled (caller should wake
 * the idle watcher thread), else 0. */
static inline int q4_dcvs_end_active(q4_dcvs_mgr_t *m, uint64_t now_us) {
    if (!m || m->state == Q4_DCVS_STATE_UNINIT) return 0;
    if (m->active_cmds > 0u) {
        m->active_cmds--;
    }
    if (now_us >= m->last_activity_us) {
        m->last_activity_us = now_us;
    }
    return (m->active_cmds == 0u &&
            m->state == Q4_DCVS_STATE_ACTIVE &&
            m->idle_timeout_us > 0ULL) ? 1 : 0;
}

/* Enter full CDSP deep sleep (idempotent; refuses safely if active_cmds > 0 or workers busy).
 * Returns 0 on success (now in DEEP_SLEEP), 1 if deferred/aborted due to active work, <0 on error. */
static inline int32_t q4_dcvs_enter_deep_sleep(q4_dcvs_mgr_t *m,
                                               uint64_t now_us,
                                               int is_explicit) {
    if (!m || m->state == Q4_DCVS_STATE_UNINIT) return -1;
    if (m->state == Q4_DCVS_STATE_DEEP_SLEEP) {
        if (is_explicit) m->explicit_releases++;
        return 0; /* Idempotent: 0 duplicate HAP_power_set calls */
    }
    if (m->active_cmds > 0u) {
        m->aborted_sleeps++;
        return 1;
    }
    if (m->ops.quiesce_workers) {
        int32_t qrc = m->ops.quiesce_workers(m->ops_ctx);
        if (qrc != 0) {
            if (m->ops.resume_workers) {
                m->ops.resume_workers(m->ops_ctx);
            }
            m->aborted_sleeps++;
            return 1;
        }
    }
    int32_t rc = q4_dcvs_apply_release_votes(m);
    m->deep_sleep_entries++;
    if (is_explicit) m->explicit_releases++;
    if (now_us > m->last_activity_us) {
        m->last_activity_us = now_us;
    }
    return rc;
}

/* Explicitly wake / re-acquire active turbo votes (idempotent if already ACTIVE). */
static inline int32_t q4_dcvs_reacquire_active(q4_dcvs_mgr_t *m, uint64_t now_us) {
    if (!m || m->state == Q4_DCVS_STATE_UNINIT) return -1;
    m->last_activity_us = now_us;
    if (m->state == Q4_DCVS_STATE_ACTIVE) {
        return 0; /* Idempotent: already at full turbo */
    }
    int32_t rc = q4_dcvs_apply_active_votes(m);
    m->deep_sleep_wakeups++;
    return rc;
}

/* Handle Q4_OP_SET_POWER_MODE transitions cleanly (0=DEEP_SLEEP, 1=TURBO, 2=RELEASE_IDLE).
 * Caller must drop ring-loop active_cmds/HVX lock before calling for sleep modes (0/2). */
static inline int32_t q4_dcvs_set_power_mode(q4_dcvs_mgr_t *m,
                                             uint32_t power_mode,
                                             uint64_t now_us) {
    if (!m || m->state == Q4_DCVS_STATE_UNINIT) return -1;
    if (power_mode == Q4_POWER_MODE_TURBO) {
        return q4_dcvs_reacquire_active(m, now_us);
    }
    const int is_explicit = (power_mode == Q4_POWER_MODE_RELEASE_IDLE) ? 1 : 0;
    return q4_dcvs_enter_deep_sleep(m, now_us, is_explicit);
}

/* Returns 1 when CDSP is in DEEP_SLEEP and q4_dsp_run_ring_loop MUST exit immediately
 * instead of spinning or calling deferrable qurt_sleep() under LPM_ENABLE_ALL. */
static inline int q4_dcvs_should_exit_ring_loop(const q4_dcvs_mgr_t *m) {
    return (!m || m->state == Q4_DCVS_STATE_DEEP_SLEEP) ? 1 : 0;
}

/* Evaluate what the idle watcher thread should do at time now_us (caller holds pwr_lock). */
static inline q4_dcvs_poll_action_t q4_dcvs_poll_check(const q4_dcvs_mgr_t *m,
                                                       uint64_t now_us,
                                                       uint64_t *out_sleep_us) {
    if (out_sleep_us) *out_sleep_us = 0ULL;
    if (!m || m->state != Q4_DCVS_STATE_ACTIVE ||
        m->active_cmds > 0u || m->idle_timeout_us == 0ULL) {
        return Q4_DCVS_POLL_PARK;
    }
    const uint64_t elapsed = (now_us >= m->last_activity_us)
                           ? (now_us - m->last_activity_us) : 0ULL;
    if (elapsed >= m->idle_timeout_us) {
        return Q4_DCVS_POLL_ENTER_SLEEP;
    }
    uint64_t rem = m->idle_timeout_us - elapsed;
    if (rem > Q4_DCVS_WATCH_MAX_CHUNK_US) {
        rem = Q4_DCVS_WATCH_MAX_CHUNK_US;
    }
    if (rem == 0ULL) rem = 1000ULL;
    if (out_sleep_us) *out_sleep_us = rem;
    return Q4_DCVS_POLL_SLEEP_US;
}

/* Release all held power votes prior to HAP_power_destroy() on session close (0 leaked votes).
 * MUST be called strictly AFTER q4_vtcm_release() releases HAP_compute_res on cDSP! */
static inline void q4_dcvs_shutdown(q4_dcvs_mgr_t *m) {
    if (!m || m->state == Q4_DCVS_STATE_UNINIT) return;
    if (m->state == Q4_DCVS_STATE_ACTIVE) {
        (void)q4_dcvs_apply_release_votes(m);
    }
    if (m->hmx_power_on) {
        if (m->ops.set_hmx_power) {
            (void)m->ops.set_hmx_power(m->ops_ctx, 0);
        }
        m->hmx_power_on = 0u;
    }
    if (m->hvx_power_on) {
        if (m->ops.set_hvx_power) {
            (void)m->ops.set_hvx_power(m->ops_ctx, 0);
        }
        m->hvx_power_on = 0u;
    }
    m->state       = Q4_DCVS_STATE_UNINIT;
    m->active_cmds = 0u;
}

/* Exact count of currently held active/sleep-releasable votes (strictly 0 in DEEP_SLEEP / UNINIT). */
static inline uint32_t q4_dcvs_vote_balance(const q4_dcvs_mgr_t *m) {
    if (!m) return 0u;
    return (uint32_t)m->dcvs_active +
           (uint32_t)m->ceng_voted +
           (uint32_t)m->hmx_clock_voted +
           (uint32_t)m->workers_active +
           (uint32_t)m->dcvs_latency_voted;
}

/* Exact count of session-lifetime HVX/HMX power attachments (2 while open, strictly 0 after shutdown). */
static inline uint32_t q4_dcvs_session_power_balance(const q4_dcvs_mgr_t *m) {
    if (!m) return 0u;
    return (uint32_t)m->hvx_power_on + (uint32_t)m->hmx_power_on;
}

/* Exact total power votes across active + session-lifetime (strictly 0 after q4_dcvs_shutdown). */
static inline uint32_t q4_dcvs_total_vote_balance(const q4_dcvs_mgr_t *m) {
    return q4_dcvs_vote_balance(m) + q4_dcvs_session_power_balance(m);
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_DCVS_H */
