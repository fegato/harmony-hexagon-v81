/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * q4_dcvs.h — Deterministic CDSP Idle-Sleep & DCVS/HVX/HMX/DDR Vote Manager
 *
 * Implements llama.cpp#35557 / #35320 CDSP deep-sleep release semantics:
 *   - Releases ALL CDSP power locks after configurable idle timeout (default 2000 ms)
 *     or explicit Voice/Audio turn-taking release_idle RPC hook (Q4_OP_SET_POWER_MODE):
 *       1. Quiesce async HMX queue & verify hmx_lock_depth == 0
 *       2. Release persistent HVX worker locks (zero overhead on active decode)
 *       3. Power off HMX (HAP_power_set_HMX_v2 power_up=FALSE / legacy fallback)
 *       4. Power off HVX (HAP_power_set_HVX power_up=FALSE)
 *       5. Clear CENG bus vote (HAP_DCVS_VCORNER_DISABLE)
 *       6. Release DCVS_v3 (VCORNER_DISABLE, POWER_SAVER_MODE, sleep_disable=0,
 *          DDR perf mode=0, protected bus corners=0)
 *       7. Release sticky sleep latency vote (65535 us)
 *   - Keeps VTCM allocation intact across deep sleep (0 VTCM corruption).
 *   - Automatically re-acquires full turbo votes in exact reverse order on the
 *     next inference command before locking HVX/HMX (0 leaked votes, idempotent).
 *
 * Strictly valid ISO C11 (zero dynamic allocation, compiles on both Hexagon cDSP
 * and native host unit / ASan+UBSan / Clang Static Analyzer test suites).
 */
#ifndef Q4_DCVS_H
#define Q4_DCVS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Non-destructive Q4_OP_PING capability bit (cpl->flags) advertising D1 auto idle deep sleep
 * (uses bit 26 to stay disjoint from bit 25 Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK_MROPE3D). */
#ifndef Q4_DSP_CAP_IDLE_DEEP_SLEEP
#define Q4_DSP_CAP_IDLE_DEEP_SLEEP       (1u << 26)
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

/* Platform callbacks (real HAP/QuRT on Hexagon cDSP; deterministic mock in host unit tests). */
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
} q4_dcvs_ops_t;

typedef struct q4_dcvs_mgr_s {
    q4_dcvs_ops_t   ops;
    void           *ops_ctx;
    q4_dcvs_state_t state;
    uint32_t        session_flags;
    uint32_t        dcvs_corner;
    int32_t         last_power_rc;

    /* Exact per-resource vote flags (0 or 1; sum == 0 strictly whenever sleeping or shut down) */
    uint8_t         dcvs_active;
    uint8_t         ceng_voted;
    uint8_t         hvx_power_on;
    uint8_t         hmx_power_on;
    uint8_t         dcvs_latency_voted;
    uint8_t         pad[3];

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

/* Initialize manager and acquire initial active turbo votes (0 -> 1). */
int32_t q4_dcvs_init(q4_dcvs_mgr_t *m,
                     const q4_dcvs_ops_t *ops,
                     void *ops_ctx,
                     uint32_t session_flags,
                     uint32_t idle_timeout_ms,
                     uint64_t now_us);

/* Update session_flags (e.g. NO_DCVS_LATENCY A/B opt-out after open). */
int32_t q4_dcvs_set_session_flags(q4_dcvs_mgr_t *m, uint32_t session_flags, uint64_t now_us);

/* Configure auto idle timeout in ms (0 disables auto timer; >MAX clamped to MAX). */
void q4_dcvs_set_idle_timeout_ms(q4_dcvs_mgr_t *m, uint32_t timeout_ms, uint64_t now_us);

/* Mark start of an active inference command: wakes CDSP from DEEP_SLEEP if needed,
 * increments active_cmds, and updates last_activity_us. */
int32_t q4_dcvs_begin_active(q4_dcvs_mgr_t *m, uint64_t now_us);

/* Mark end of an active inference command: updates last_activity_us and decrements active_cmds.
 * Returns 1 if active_cmds reached 0 while ACTIVE with auto-idle enabled (caller should wake
 * the idle watcher thread), else 0. */
int q4_dcvs_end_active(q4_dcvs_mgr_t *m, uint64_t now_us);

/* Enter full CDSP deep sleep (idempotent; refuses safely if active_cmds > 0 or workers busy).
 * Returns 0 on success (now in DEEP_SLEEP), 1 if deferred/aborted due to active work, <0 on error. */
int32_t q4_dcvs_enter_deep_sleep(q4_dcvs_mgr_t *m, uint64_t now_us, int is_explicit);

/* Explicitly wake / re-acquire active turbo votes (idempotent if already ACTIVE). */
int32_t q4_dcvs_reacquire_active(q4_dcvs_mgr_t *m, uint64_t now_us);

/* Evaluate what the idle watcher thread should do at time now_us (caller holds pwr_lock). */
q4_dcvs_poll_action_t q4_dcvs_poll_check(const q4_dcvs_mgr_t *m,
                                         uint64_t now_us,
                                         uint64_t *out_sleep_us);

/* Release all held power votes prior to HAP_power_destroy() on session close (0 leaked votes). */
void q4_dcvs_shutdown(q4_dcvs_mgr_t *m);

/* Exact count of currently held power votes (strictly 0 in DEEP_SLEEP / UNINIT). */
uint32_t q4_dcvs_vote_balance(const q4_dcvs_mgr_t *m);

#ifdef __cplusplus
}
#endif

#endif /* Q4_DCVS_H */
