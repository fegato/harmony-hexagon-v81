/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * q4_dcvs.c — Portable Deterministic CDSP Idle-Sleep & DCVS Vote State Machine
 *
 * Guarantees exact 1:1 vote symmetry across acquire / deep-sleep / wake / close:
 *   Acquire order:  DCVS_v3(MAX) -> CENG(MAX) -> HVX(ON) -> HMX(ON) -> resume_workers
 *   Release order:  quiesce_workers -> HMX(OFF) -> HVX(OFF) -> CENG(DISABLE)
 *                   -> DCVS_v3(DISABLE, LPM_ENABLE_ALL, ddr_perf=0) -> sleep_latency(65535)
 */
#include "q4_dcvs.h"
#include "q4_dsp_internal.h"

#include <string.h>

static uint32_t q4_dcvs_clamp_timeout_ms(uint32_t ms) {
    if (ms > Q4_DCVS_MAX_IDLE_TIMEOUT_MS) return Q4_DCVS_MAX_IDLE_TIMEOUT_MS;
    return ms;
}

static int32_t q4_dcvs_apply_active_votes(q4_dcvs_mgr_t *m) {
    const int want_latency = q4_power_dcvs_want_latency(1, m->session_flags);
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
        m->hmx_power_on = 1u;
    }

    if (m->ops.resume_workers) {
        m->ops.resume_workers(m->ops_ctx);
    }

    m->state         = Q4_DCVS_STATE_ACTIVE;
    m->last_power_rc = rc;
    return rc;
}

static int32_t q4_dcvs_apply_release_votes(q4_dcvs_mgr_t *m) {
    int32_t rc = 0;

    /* Exact reverse release order (llama.cpp#35557):
     *   HMX off -> HVX off -> CENG DISABLE -> DCVS_v3 DISABLE + LPM_ENABLE_ALL -> latency reset */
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

int32_t q4_dcvs_init(q4_dcvs_mgr_t *m,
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

int32_t q4_dcvs_set_session_flags(q4_dcvs_mgr_t *m, uint32_t session_flags, uint64_t now_us) {
    if (!m || m->state == Q4_DCVS_STATE_UNINIT) return -1;
    m->session_flags = session_flags;
    if (m->state == Q4_DCVS_STATE_ACTIVE) {
        const int want_latency = q4_power_dcvs_want_latency(1, m->session_flags);
        if ((want_latency ? 1u : 0u) != m->dcvs_latency_voted) {
            m->last_activity_us = now_us;
            return q4_dcvs_apply_active_votes(m);
        }
    }
    return 0;
}

void q4_dcvs_set_idle_timeout_ms(q4_dcvs_mgr_t *m, uint32_t timeout_ms, uint64_t now_us) {
    if (!m) return;
    m->idle_timeout_ms = q4_dcvs_clamp_timeout_ms(timeout_ms);
    m->idle_timeout_us = (uint64_t)m->idle_timeout_ms * 1000ULL;
    if (m->state == Q4_DCVS_STATE_ACTIVE && now_us > m->last_activity_us) {
        m->last_activity_us = now_us;
    }
}

int32_t q4_dcvs_begin_active(q4_dcvs_mgr_t *m, uint64_t now_us) {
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

int q4_dcvs_end_active(q4_dcvs_mgr_t *m, uint64_t now_us) {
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

int32_t q4_dcvs_enter_deep_sleep(q4_dcvs_mgr_t *m, uint64_t now_us, int is_explicit) {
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

int32_t q4_dcvs_reacquire_active(q4_dcvs_mgr_t *m, uint64_t now_us) {
    if (!m || m->state == Q4_DCVS_STATE_UNINIT) return -1;
    m->last_activity_us = now_us;
    if (m->state == Q4_DCVS_STATE_ACTIVE) {
        return 0; /* Idempotent: already at full turbo */
    }
    int32_t rc = q4_dcvs_apply_active_votes(m);
    m->deep_sleep_wakeups++;
    return rc;
}

q4_dcvs_poll_action_t q4_dcvs_poll_check(const q4_dcvs_mgr_t *m,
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

void q4_dcvs_shutdown(q4_dcvs_mgr_t *m) {
    if (!m || m->state == Q4_DCVS_STATE_UNINIT) return;
    if (m->state == Q4_DCVS_STATE_ACTIVE) {
        (void)q4_dcvs_apply_release_votes(m);
    }
    m->state       = Q4_DCVS_STATE_UNINIT;
    m->active_cmds = 0u;
}

uint32_t q4_dcvs_vote_balance(const q4_dcvs_mgr_t *m) {
    if (!m) return 0u;
    return (uint32_t)m->dcvs_active +
           (uint32_t)m->ceng_voted +
           (uint32_t)m->hvx_power_on +
           (uint32_t)m->hmx_power_on +
           (uint32_t)m->dcvs_latency_voted;
}
