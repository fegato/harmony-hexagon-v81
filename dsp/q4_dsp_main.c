/* SPDX-License-Identifier: Apache-2.0 */
/* q4_dsp_main.c - FastRPC remote_handle64 entrypoints, DCVS power voting,
 * 8 MB VTCM + HMX locking, multi-fd RPCMEM DMA-BUF fd->VA resolution (HAP_mmap_get),
 * persistent QuRT HVX 128B worker pool, and zero-copy atomic q4_ipc_ring_t server loop.
 *
 * SM8850 real-silicon rules (#25):
 *   - Core DCVS_v3(MAX) + CENG_bus(MAX) + HVX(TRUE) + HMX_v2(EXP_MAX) -> 2,112 / 1,785 MHz.
 *   - NEVER call HAP_power_set_mips_bw without MIPS (drops core 2,112 -> 1,824 MHz).
 *   - Caller thread MUST hold qurt_hvx_lock(QURT_HVX_MODE_128B) before launching uDMA!
 */
#include "q4_dsp_internal.h"
#include "q4_smmu_quarantine.h"
#include "q4_dcvs.h"
#include "q4_dsp.h"
#include "q4_treewy_gdn.h"
#include "q4_spec_wave.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>

#include <qurt.h>
#include <qurt_hvx.h>
#include <qurt_hmx.h>
#include <HAP_power.h>
#include <HAP_dcvs.h>
#include <HAP_compute_res.h>
#include <HAP_perf.h>
#include <HAP_mem.h>
#include <HAP_farf.h>

/* Weak declarations for DMA-BUF fd -> cDSP VA resolution (available on SM8850 Unsigned PD). */
#pragma weak HAP_mem_request
extern int HAP_mmap_get(int fd, void **vaddr, uint64 *paddr) __attribute__((weak));
extern int HAP_mmap_put(int fd) __attribute__((weak));

typedef struct {
    int32_t  fd;
    uint8_t  in_use;
    uint8_t  needs_unmap; /* 1 = mapped via HAP_MEM_MAP (DELAYED_EXT=18), 0 = GET_FD_INFO (EXT=17) */
    uint8_t  is_wb;       /* 1 = HAP_MEM_CACHE_WRITEBACK, 0 = HAP_MEM_CACHE_NON_SHARED */
    uint8_t  quarantined; /* 1 = unconfirmed unmap; NEVER clear or reuse VA/fd until reclaimed! */
    int32_t  last_unmap_rc;
    uint64_t dsp_va;
    uint64_t len;
} q4_ext_map_entry_t;

#define Q4_WORKER_STACK_BYTES     65536u
#define Q4_IDLE_WATCH_STACK_BYTES 16384u
#define Q4_IDLE_WATCH_PRIORITY    200u
#define Q4_HMX_QUEUE_CAP          16u
#define Q4_HMX_QUEUE_MASK     (Q4_HMX_QUEUE_CAP - 1u)
#define Q4_HMX_QUEUE_STACK    32768u
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ <= 79)
#define HMX_QUEUE_POLL_COUNT  1u
#else
#define HMX_QUEUE_POLL_COUNT  2000u
#endif

typedef struct {
    q4_dsp_session_t *sess;
    uint32_t          worker_id;
    qurt_thread_t     tid;
    uint8_t          *stack;
} q4_worker_t;

typedef struct {
    q4_hmx_job_fn_t fn;
    void           *arg;
} q4_hmx_slot_t;

/* B1: Lazy-started, lock-checked SPSC async HMX worker queue.
 * NEVER spawned on K=1..8 HVX decode (0 threads, 0 overhead).
 * Locks BOTH HVX-128B and HMX before executing any callback, and unlocks BOTH
 * before qurt_futex_wait / suspend / exit so all 8 HVX units + HMX stay free. */
typedef struct {
    q4_dsp_session_t *sess;
    qurt_thread_t     tid;
    uint8_t          *stack;
    int               started;
    q4_hmx_slot_t     slots[Q4_HMX_QUEUE_CAP];
    _Atomic uint32_t  head        __attribute__((aligned(64)));
    _Atomic uint32_t  tail        __attribute__((aligned(64)));
    _Atomic uint32_t  inflight    __attribute__((aligned(64)));
    _Atomic uint32_t  holding_hmx __attribute__((aligned(64)));
    _Atomic uint32_t  sleeping;
    _Atomic uint32_t  suspend_req;
    _Atomic uint32_t  stop_req;
    _Atomic int32_t   last_err;
} q4_hmx_queue_t;

struct q4_dsp_session {
    void            *pwr_ctx;
    int32_t          power_rc;
    uint32_t         dcvs_corner;
    int32_t          hmx_lock_rc;
    int              hmx_lock_via_hap; /* 1 = HAP_compute_res_hmx_lock, 0 = qurt_hmx_lock */
    int              hmx_available;
    int              hmx_lock_depth;   /* Arm 6: re-entrant lock avoids ~450 syscalls/prefill */
    uint32_t         hw_threads;
    uint32_t         hvx_128b_units;
    uint32_t         hmx_units;
    uint32_t         session_flags;
    uint32_t         dcvs_latency_voted; /* 1 when client holds active DCVS_v3 latency=2 us vote */
    int              initialized;

    /* D1: Auto 2.0s idle CDSP/DCVS/CENG/HMX-clock/DDR sleep manager & futex lock */
    q4_dcvs_mgr_t    dcvs;
    _Atomic uint32_t pwr_lock            __attribute__((aligned(64)));
    _Atomic uint32_t dcvs_sleeping       __attribute__((aligned(64)));
    qurt_thread_t    idle_watch_tid;
    uint8_t         *idle_watch_stack;
    int              idle_watch_started;
    _Atomic uint32_t idle_watch_stop     __attribute__((aligned(64)));
    _Atomic uint32_t idle_watch_seq      __attribute__((aligned(64)));
    _Atomic uint32_t idle_watch_in_timer __attribute__((aligned(64)));

    q4_vtcm_arena_t  vtcm;
    q4_dma_ctx_t     dma;
    q4_engine_ctx_t  engine;

    /* Multi-fd RPCMEM DMA-BUF region table (mirrored from q4_ipc_ring_t.regions) */
    q4_mem_region_t      regions[Q4_MAX_MEM_REGIONS];
    q4_ext_map_entry_t   ext_maps[Q4_MAX_MEM_REGIONS];
    q4_smmu_quarantine_t smmu_q; /* Unconfirmed-unmap SMMU SSR quarantine guard */
    q4_state_desc_t      state;
    q4_prof_t            cum_prof;

    /* Persistent QuRT HVX 128B worker pool (64B cacheline-separated to prevent false sharing!) */
    uint32_t         n_workers;
    int              pool_started;
    q4_worker_t      workers[Q4_DSP_MAX_WORKERS];
    _Atomic uint32_t job_epoch      __attribute__((aligned(64)));
    _Atomic uint32_t pool_stop;
    q4_work_fn_t     job_fn;
    void            *job_arg;
    _Atomic uint32_t job_done       __attribute__((aligned(64)));
    _Atomic uint32_t n_sleepers     __attribute__((aligned(64)));
    _Atomic uint32_t pool_hvx_held  __attribute__((aligned(64)));
    _Atomic uint32_t pool_sleep_req __attribute__((aligned(64)));

    /* B1: Lazy lock-checked async HMX worker queue (spawned ONLY on batch_k>=16 / ViT!) */
    q4_hmx_queue_t   hmx_q;

    /* Zero-copy shared-memory atomic ring buffer (uncached RPCMEM, 64 KiB) */
    q4_ipc_ring_t   *ring;
    uint32_t         ring_bytes;
    _Atomic uint32_t ring_stop;
    _Atomic uint32_t ring_closing;
    _Atomic uint32_t ring_active;
};

static void q4_wait_ring_exit(q4_dsp_session_t *s) {
    if (!s) return;
    atomic_store_explicit(&s->ring_stop,    1u, memory_order_seq_cst);
    atomic_store_explicit(&s->ring_closing, 1u, memory_order_seq_cst);
    for (;;) {
        uint32_t act = atomic_load_explicit(&s->ring_active, memory_order_acquire);
        if (act == 0u) break;
        (void)qurt_futex_wait((void *)&s->ring_active, act);
    }
}

static int q4_try_enter_ring_user(q4_dsp_session_t *s) {
    if (!s) return 0;
    if (atomic_load_explicit(&s->ring_closing, memory_order_acquire) != 0u) return 0;
    atomic_fetch_add_explicit(&s->ring_active, 1u, memory_order_seq_cst);
    if (atomic_load_explicit(&s->ring_closing, memory_order_seq_cst) != 0u) {
        if (atomic_fetch_sub_explicit(&s->ring_active, 1u, memory_order_seq_cst) == 1u) {
            (void)qurt_futex_wake((void *)&s->ring_active, 2);
        }
        return 0;
    }
    return 1;
}

static void q4_leave_ring_user(q4_dsp_session_t *s) {
    if (!s) return;
    if (atomic_fetch_sub_explicit(&s->ring_active, 1u, memory_order_seq_cst) == 1u) {
        (void)qurt_futex_wake((void *)&s->ring_active, 2);
    }
}

/* 3-state futex mutex using ONLY allowed QuRT futex primitives (zero new UND syms). */
static void q4_futex_lock(_Atomic uint32_t *m) {
    uint32_t c = 0u;
    if (atomic_compare_exchange_strong_explicit(
            m, &c, 1u, memory_order_acquire, memory_order_relaxed)) {
        return;
    }
    for (;;) {
        if (c == 2u || atomic_compare_exchange_strong_explicit(
                m, &c, 2u, memory_order_acquire, memory_order_relaxed)) {
            (void)qurt_futex_wait((void *)m, 2u);
        }
        c = 0u;
        if (atomic_compare_exchange_strong_explicit(
                m, &c, 2u, memory_order_acquire, memory_order_relaxed)) {
            return;
        }
    }
}

static void q4_futex_unlock(_Atomic uint32_t *m) {
    if (atomic_fetch_sub_explicit(m, 1u, memory_order_release) != 1u) {
        atomic_store_explicit(m, 0u, memory_order_release);
        (void)qurt_futex_wake((void *)m, 1);
    }
}

static void q4_idle_watch_nudge_locked(q4_dsp_session_t *s) {
    atomic_fetch_add_explicit(&s->idle_watch_seq, 1u, memory_order_release);
    (void)qurt_futex_wake((void *)&s->idle_watch_seq, 2);
}

static inline void q4_session_sync_dcvs_mirrors_locked(q4_dsp_session_t *s) {
    s->power_rc           = s->dcvs.last_power_rc;
    s->dcvs_corner        = s->dcvs.dcvs_corner;
    s->dcvs_latency_voted = s->dcvs.dcvs_latency_voted;
    atomic_store_explicit(&s->dcvs_sleeping,
                          (s->dcvs.state == Q4_DCVS_STATE_DEEP_SLEEP) ? 1u : 0u,
                          memory_order_release);
}

/* D1 (SM8850 silicon-verified): Platform HAP/QuRT power callbacks for q4_dcvs_mgr_t.
 *   Session open:  HVX(TRUE) + HMX_v2(power_up=TRUE, EXP_MAX, PERF_HIGH) — kept attached
 *                  across idle sleep while HAP_compute_res/VTCM is open; powered OFF ONLY
 *                  in q4_dcvs_shutdown() AFTER q4_vtcm_release()!
 *   Active turbo:  DCVS_v3(MAX, LPM_LEVEL1, latency=2us unless NO_DCVS_LATENCY, ddr_perf=1)
 *                  + CENG_bus(MAX, HAP_CLK_PERF_HIGH) + HMX_v2(set_power=FALSE, EXP_MAX, PERF_HIGH)
 *   Idle sleep:    Quiesce worker HVX + HMX locks -> HMX_v2(set_power=FALSE, pick_default=TRUE, MIN)
 *                  -> CENG_bus(DISABLE) -> DCVS_v3(DISABLE, POWER_SAVER, LPM_ENABLE_ALL, ddr_perf=0)
 *                  -> sleep_latency(65535 us). Preserves 100% VTCM/HMX state (0 cos=-nan!).
 *   NEVER call HAP_power_set_mips_bw without MIPS (drops core 2,112 -> 1,824 MHz per #25!). */
static int32_t q4_dcvs_cb_quiesce_workers(void *ctx) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)ctx;
    if (!s) return -1;
    if (s->hmx_lock_depth > 0) return -1;

    /* Ensure async HMX worker has zero inflight jobs and is NOT holding HMX lock. */
    q4_hmx_queue_t *q = &s->hmx_q;
    if (q->started) {
        if (atomic_load_explicit(&q->inflight, memory_order_acquire) != 0u) {
            return -1;
        }
        atomic_store_explicit(&q->suspend_req, 1u, memory_order_seq_cst);
        for (uint32_t it = 0u; it < 200000u; it++) {
            if (atomic_load_explicit(&q->inflight, memory_order_acquire) != 0u) {
                atomic_store_explicit(&q->suspend_req, 0u, memory_order_release);
                return -1;
            }
            if (atomic_load_explicit(&q->holding_hmx, memory_order_acquire) == 0u) {
                break;
            }
            __asm__ volatile("pause(#16)" ::: "memory");
        }
        const uint32_t still_hmx = atomic_load_explicit(&q->holding_hmx, memory_order_acquire);
        atomic_store_explicit(&q->suspend_req, 0u, memory_order_release);
        if (still_hmx != 0u) return -1;
    }

    /* Request persistent HVX workers 1..N-1 to drop qurt_hvx_unlock() and park on futex. */
    if (s->pool_started && s->n_workers > 1u) {
        atomic_store_explicit(&s->pool_sleep_req, 1u, memory_order_seq_cst);
        for (;;) {
            uint32_t held = atomic_load_explicit(&s->pool_hvx_held, memory_order_acquire);
            if (held == 0u) break;
            (void)qurt_futex_wait((void *)&s->pool_hvx_held, held);
        }
    }
    return 0;
}

static void q4_dcvs_cb_resume_workers(void *ctx) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)ctx;
    if (!s) return;
    atomic_store_explicit(&s->pool_sleep_req, 0u, memory_order_release);
}

static int32_t q4_dcvs_cb_set_dcvs_active(void *ctx, uint32_t session_flags, int want_latency) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)ctx;
    (void)session_flags;
    HAP_power_request_t req;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    memset(&req, 0, sizeof(req));
    req.type    = HAP_power_set_apptype;
    req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    (void)HAP_power_set(s->pwr_ctx, &req);
#endif
    memset(&req, 0, sizeof(req));
    req.type                             = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable          = TRUE;
    req.dcvs_v3.dcvs_enable              = FALSE;
    req.dcvs_v3.dcvs_option              = HAP_DCVS_V2_PERFORMANCE_MODE;
    req.dcvs_v3.set_bus_params           = TRUE;
    req.dcvs_v3.bus_params.min_corner    = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.max_corner    = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params          = TRUE;
    req.dcvs_v3.core_params.min_corner   = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.max_corner   = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner= HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable        = TRUE;
    req.dcvs_v3.sleep_disable            = HAP_DCVS_LPM_LEVEL1;
    if (want_latency) {
        req.dcvs_v3.set_latency          = TRUE;
        req.dcvs_v3.latency              = Q4_DSP_DCVS_TURBO_LATENCY_US;
    } else {
        req.dcvs_v3.set_latency          = FALSE;
    }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    (void)HAP_set_dcvs_v3_protected_bus_corners(&req, 1u);
    (void)HAP_set_ddr_perf_mode(&req, 1u);
#endif
    return (int32_t)HAP_power_set(s->pwr_ctx, &req);
}

static int32_t q4_dcvs_cb_set_dcvs_release(void *ctx) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)ctx;
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type                             = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable          = TRUE;
    req.dcvs_v3.dcvs_enable              = TRUE;
    req.dcvs_v3.dcvs_option              = HAP_DCVS_V2_POWER_SAVER_MODE;
    req.dcvs_v3.set_bus_params           = TRUE;
    req.dcvs_v3.bus_params.min_corner    = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.bus_params.max_corner    = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.set_core_params          = TRUE;
    req.dcvs_v3.core_params.min_corner   = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.core_params.max_corner   = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.core_params.target_corner= HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.set_sleep_disable        = TRUE;
    req.dcvs_v3.sleep_disable            = HAP_DCVS_LPM_ENABLE_ALL; /* FALSE = full power collapse */
    req.dcvs_v3.set_latency              = FALSE;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    (void)HAP_set_dcvs_v3_protected_bus_corners(&req, 0u);
    (void)HAP_set_ddr_perf_mode(&req, 0u);
#endif
    return (int32_t)HAP_power_set(s->pwr_ctx, &req);
}

static int32_t q4_dcvs_cb_reset_sleep_latency(void *ctx, uint32_t latency_us) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)ctx;
    return (int32_t)HAP_power_set_sleep_latency(s->pwr_ctx, latency_us);
}

static int32_t q4_dcvs_cb_set_ceng_active(void *ctx) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)ctx;
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type                   = HAP_power_set_CENG_bus;
    req.ceng_bus.min_corner    = HAP_DCVS_VCORNER_MAX;
    req.ceng_bus.max_corner    = HAP_DCVS_VCORNER_MAX;
    req.ceng_bus.target_corner = HAP_DCVS_VCORNER_MAX;
    req.ceng_bus.perf_mode     = HAP_CLK_PERF_HIGH;
    return (int32_t)HAP_power_set(s->pwr_ctx, &req);
}

static int32_t q4_dcvs_cb_set_ceng_release(void *ctx) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)ctx;
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type                   = HAP_power_set_CENG_bus;
    req.ceng_bus.min_corner    = HAP_DCVS_VCORNER_DISABLE;
    req.ceng_bus.max_corner    = HAP_DCVS_VCORNER_DISABLE;
    req.ceng_bus.target_corner = HAP_DCVS_VCORNER_DISABLE;
    return (int32_t)HAP_power_set(s->pwr_ctx, &req);
}

static int32_t q4_dcvs_cb_set_hvx_power(void *ctx, int power_up) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)ctx;
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type         = HAP_power_set_HVX;
    req.hvx.power_up = power_up ? TRUE : FALSE;
    return (int32_t)HAP_power_set(s->pwr_ctx, &req);
}

static int32_t q4_dcvs_cb_set_hmx_power(void *ctx, int power_up) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)ctx;
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HMX_v2;
    if (power_up) {
        req.hmx_v2.set_power     = TRUE;
        req.hmx_v2.power_up      = TRUE;
        req.hmx_v2.set_clock     = TRUE;
        req.hmx_v2.pick_default  = FALSE;
        req.hmx_v2.min_corner    = HAP_DCVS_EXP_VCORNER_MAX;
        req.hmx_v2.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
        req.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
        req.hmx_v2.perf_mode     = HAP_CLK_PERF_HIGH;
    } else {
        req.hmx_v2.set_power     = TRUE;
        req.hmx_v2.power_up      = FALSE;
        req.hmx_v2.set_clock     = FALSE;
    }
    int32_t rc = (int32_t)HAP_power_set(s->pwr_ctx, &req);
    if (rc != 0) {
        memset(&req, 0, sizeof(req));
        req.type         = HAP_power_set_HMX;
        req.hmx.power_up = power_up ? TRUE : FALSE;
        rc = (int32_t)HAP_power_set(s->pwr_ctx, &req);
    }
    return rc;
}

static int32_t q4_dcvs_cb_set_hmx_clock(void *ctx, int turbo) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)ctx;
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type             = HAP_power_set_HMX_v2;
    req.hmx_v2.set_power = FALSE; /* Keep HMX power safely attached to active HAP_compute_res/VTCM! */
    req.hmx_v2.set_clock = TRUE;
    if (turbo) {
        req.hmx_v2.pick_default  = FALSE;
        req.hmx_v2.min_corner    = HAP_DCVS_EXP_VCORNER_MAX;
        req.hmx_v2.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
        req.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
        req.hmx_v2.perf_mode     = HAP_CLK_PERF_HIGH;
    } else {
        req.hmx_v2.pick_default  = TRUE; /* tracks Q6 core corner; target_corner must be 0 */
        req.hmx_v2.target_corner = (HAP_dcvs_exp_voltage_corner_t)0;
        req.hmx_v2.min_corner    = HAP_DCVS_EXP_VCORNER_MIN;
        req.hmx_v2.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
    }
    return (int32_t)HAP_power_set(s->pwr_ctx, &req);
}

static const q4_dcvs_ops_t k_q4_dcvs_hap_ops = {
    .quiesce_workers     = q4_dcvs_cb_quiesce_workers,
    .resume_workers      = q4_dcvs_cb_resume_workers,
    .set_dcvs_active     = q4_dcvs_cb_set_dcvs_active,
    .set_dcvs_release    = q4_dcvs_cb_set_dcvs_release,
    .reset_sleep_latency = q4_dcvs_cb_reset_sleep_latency,
    .set_ceng_active     = q4_dcvs_cb_set_ceng_active,
    .set_ceng_release    = q4_dcvs_cb_set_ceng_release,
    .set_hvx_power       = q4_dcvs_cb_set_hvx_power,
    .set_hmx_power       = q4_dcvs_cb_set_hmx_power,
    .set_hmx_clock       = q4_dcvs_cb_set_hmx_clock,
};

static int q4_session_cmd_needs_active_power(const q4_cmd_t *cmd) {
    if (!cmd) return 0;
    switch (cmd->opcode) {
        case Q4_OP_NOP:
        case Q4_OP_PING:
        case Q4_OP_GET_TELEMETRY:
        case Q4_OP_SET_POWER_MODE:
        case Q4_OP_SHUTDOWN:
            return 0;
        default:
            return 1;
    }
}

static void q4_session_power_begin_active(q4_dsp_session_t *s) {
    if (!s) return;
    q4_futex_lock(&s->pwr_lock);
    (void)q4_dcvs_begin_active(&s->dcvs, HAP_perf_get_time_us());
    q4_session_sync_dcvs_mirrors_locked(s);
    q4_futex_unlock(&s->pwr_lock);
}

static void q4_session_power_end_active(q4_dsp_session_t *s) {
    if (!s) return;
    q4_futex_lock(&s->pwr_lock);
    int nudge = q4_dcvs_end_active(&s->dcvs, HAP_perf_get_time_us());
    q4_session_sync_dcvs_mirrors_locked(s);
    if (nudge) q4_idle_watch_nudge_locked(s);
    q4_futex_unlock(&s->pwr_lock);
}

/* Lightweight idle-sleep watcher thread (16 KiB stack, prio 200, 0 HVX/HMX locks).
 * Parks indefinitely on futex once CDSP enters DEEP_SLEEP (0 wakeups -> 100% power collapse). */
static void q4_idle_watch_entry(void *arg) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)arg;
    for (;;) {
        if (atomic_load_explicit(&s->idle_watch_stop, memory_order_acquire) != 0u) {
            break;
        }
        q4_futex_lock(&s->pwr_lock);
        if (atomic_load_explicit(&s->idle_watch_stop, memory_order_acquire) != 0u) {
            q4_futex_unlock(&s->pwr_lock);
            break;
        }
        uint64_t now_us   = HAP_perf_get_time_us();
        uint64_t sleep_us = 0ULL;
        q4_dcvs_poll_action_t act = q4_dcvs_poll_check(&s->dcvs, now_us, &sleep_us);
        if (act == Q4_DCVS_POLL_ENTER_SLEEP) {
            (void)q4_dcvs_enter_deep_sleep(&s->dcvs, now_us, 0);
            q4_session_sync_dcvs_mirrors_locked(s);
            q4_futex_unlock(&s->pwr_lock);
            continue;
        }
        if (act == Q4_DCVS_POLL_PARK) {
            uint32_t seq = atomic_load_explicit(&s->idle_watch_seq, memory_order_acquire);
            q4_futex_unlock(&s->pwr_lock);
            if (atomic_load_explicit(&s->idle_watch_stop, memory_order_acquire) == 0u) {
                (void)qurt_futex_wait((void *)&s->idle_watch_seq, seq);
            }
            continue;
        }
        q4_futex_unlock(&s->pwr_lock);
        if (sleep_us > 0ULL &&
            atomic_load_explicit(&s->idle_watch_stop, memory_order_acquire) == 0u) {
            /* Cap each countdown sleep step to 100 ms so q4_dsp_close() joins promptly
             * regardless of idle_timeout_ms; DEEP_SLEEP / active use Q4_DCVS_POLL_PARK (0 wakeups). */
            if (sleep_us > 100000ULL) sleep_us = 100000ULL;
            atomic_store_explicit(&s->idle_watch_in_timer, 1u, memory_order_release);
            qurt_sleep((qurt_timer_duration_t)sleep_us);
            atomic_store_explicit(&s->idle_watch_in_timer, 0u, memory_order_release);
        }
    }
}

static void q4_idle_watch_start(q4_dsp_session_t *s) {
    if (!s || s->idle_watch_started) return;
    atomic_store_explicit(&s->idle_watch_stop,     0u, memory_order_relaxed);
    atomic_store_explicit(&s->idle_watch_seq,      0u, memory_order_relaxed);
    atomic_store_explicit(&s->idle_watch_in_timer, 0u, memory_order_relaxed);
    s->idle_watch_stack = (uint8_t *)memalign(16u, Q4_IDLE_WATCH_STACK_BYTES);
    if (!s->idle_watch_stack) return;
    qurt_thread_attr_t ta;
    qurt_thread_attr_init(&ta);
    qurt_thread_attr_set_name(&ta, "q4_idle_pwr");
    qurt_thread_attr_set_stack_addr(&ta, s->idle_watch_stack);
    qurt_thread_attr_set_stack_size(&ta, Q4_IDLE_WATCH_STACK_BYTES);
    qurt_thread_attr_set_priority(&ta, Q4_IDLE_WATCH_PRIORITY);
    if (qurt_thread_create(&s->idle_watch_tid, &ta, q4_idle_watch_entry, s) != QURT_EOK) {
        free(s->idle_watch_stack);
        s->idle_watch_stack = NULL;
        return;
    }
    s->idle_watch_started = 1;
}

static void q4_idle_watch_stop(q4_dsp_session_t *s) {
    if (!s || !s->idle_watch_started) return;
    q4_futex_lock(&s->pwr_lock);
    atomic_store_explicit(&s->idle_watch_stop, 1u, memory_order_seq_cst);
    /* If the watcher happened to be inside deferrable qurt_sleep() when explicit
     * Q4_OP_SET_POWER_MODE(0) enabled LPM_ENABLE_ALL, lift LPM briefly so join completes <=100 ms. */
    if (atomic_load_explicit(&s->idle_watch_in_timer, memory_order_acquire) != 0u &&
        s->dcvs.state == Q4_DCVS_STATE_DEEP_SLEEP) {
        (void)q4_dcvs_reacquire_active(&s->dcvs, HAP_perf_get_time_us());
        q4_session_sync_dcvs_mirrors_locked(s);
    }
    q4_idle_watch_nudge_locked(s);
    q4_futex_unlock(&s->pwr_lock);
    int st = 0;
    (void)qurt_thread_join(s->idle_watch_tid, &st);
    free(s->idle_watch_stack);
    s->idle_watch_stack   = NULL;
    s->idle_watch_started = 0;
}

uint32_t q4_session_n_workers(const q4_dsp_session_t *s) {
    return (s && s->pool_started && s->n_workers > 0u) ? s->n_workers : 1u;
}

uint32_t q4_session_flags(const q4_dsp_session_t *s) {
    return s ? s->session_flags : 0u;
}

uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) {
    if (s && s->ring && s->ring->watchdog_max_pcycles > 0ULL) {
        return s->ring->watchdog_max_pcycles;
    }
    return Q4_DEFAULT_WATCHDOG_PCYCLES;
}

int q4_session_abort_requested(const q4_dsp_session_t *s) {
    if (!s) return 0;
    if (atomic_load_explicit(&s->ring_stop, memory_order_acquire)) return 1;
    if (s->ring) {
        /* Host-only cacheline [128..255] (NG-ISA-10 / #71): invalidate before reading. */
        q4_dcache_invalidate(&s->ring->cmd_head, Q4_IPC_CACHELINE);
        if (__atomic_load_n(&s->ring->abort_miss_wait, __ATOMIC_ACQUIRE)) return 1;
        if (__atomic_load_n(&s->ring->shutdown_req, __ATOMIC_ACQUIRE)) return 1;
    }
    return 0;
}

/* #854: Lightweight live-silicon stage breadcrumb in shared ring DSP control cacheline.
 * Writes stage tag (0x101..0x10E, never Q4_DSP_FAULT=6) to BOTH last_error and dsp_state
 * and cleans cacheline to DDR so BOTH --bench-gdn-hmx-pp (dsp_state) and OP=16 (dsp_state +
 * last_err) report the exact stage on a PD trap. stage == 0 restores last_error=0 & BUSY. */
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t stage) {
    if (!s || !s->ring) return;
    q4_ipc_ring_t *r = s->ring;
    if (stage != 0u) {
        __atomic_store_n(&r->last_error, (int32_t)stage, __ATOMIC_RELAXED);
        __atomic_store_n(&r->dsp_state, stage, __ATOMIC_RELEASE);
    } else {
        __atomic_store_n(&r->last_error, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&r->dsp_state, (uint32_t)Q4_DSP_BUSY, __ATOMIC_RELEASE);
    }
    q4_dcache_clean(&r->cmd_tail, Q4_IPC_CACHELINE);
}

q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s) { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)  { return s ? &s->dma  : NULL; }

static inline int q4_raw_hmx_lock(q4_dsp_session_t *s) {
    return s->hmx_lock_via_hap
         ? HAP_compute_res_hmx_lock(s->vtcm.res_ctx_id)
         : qurt_hmx_lock();
}

static inline void q4_raw_hmx_unlock(q4_dsp_session_t *s) {
    if (s->hmx_lock_via_hap) {
        (void)HAP_compute_res_hmx_unlock(s->vtcm.res_ctx_id);
    } else {
        (void)qurt_hmx_unlock();
    }
}

/* Pure-HMX async dispatch worker (thread 9 on 12-HW-thread SM8850).
 * Locks ONLY HMX (NEVER HVX — workers[0..7] already hold all 8/8 hardware HVX units,
 * and every submitted HMX callback executes zero HVX instructions!). */
static void q4_session_hmx_thread_entry(void *arg) {
    q4_hmx_queue_t *q = (q4_hmx_queue_t *)arg;
    q4_dsp_session_t *s = q->sess;
    int have_hmx = 0;
    uint32_t tail = 0u;
    uint32_t spins = 0u;

    for (;;) {
        if (atomic_load_explicit(&q->stop_req, memory_order_acquire)) {
            break;
        }

        /* Drain all already-queued HMX jobs BEFORE honoring suspend_req so
         * q4_session_lock_hmx() waiting on (inflight==0 && holding_hmx==0)
         * can NEVER mutually deadlock with a queued job! */
        uint32_t head = atomic_load_explicit(&q->head, memory_order_acquire);
        if (tail != head) {
            if (atomic_load_explicit(&q->stop_req, memory_order_acquire)) {
                break;
            }
            spins = 0u;
            q4_hmx_slot_t slot = q->slots[tail & Q4_HMX_QUEUE_MASK];
            if (!have_hmx) {
                if (q4_raw_hmx_lock(s) != 0) {
                    atomic_store_explicit(&q->last_err, Q4_ERR_HMX_LOCK, memory_order_release);
                    tail++;
                    atomic_store_explicit(&q->tail, tail, memory_order_release);
                    atomic_fetch_sub_explicit(&q->inflight, 1u, memory_order_release);
                    continue;
                }
                have_hmx = 1;
                atomic_store_explicit(&q->holding_hmx, 1u, memory_order_release);
            }
            if (slot.fn) {
                q4_hmx_syncht();
                slot.fn(slot.arg);
                q4_hmx_syncht();
            }
            tail++;
            atomic_store_explicit(&q->tail, tail, memory_order_release);
            atomic_fetch_sub_explicit(&q->inflight, 1u, memory_order_release);
            continue;
        }

        if (atomic_load_explicit(&q->suspend_req, memory_order_acquire)) {
            if (have_hmx) {
                q4_raw_hmx_unlock(s);
                have_hmx = 0;
                atomic_store_explicit(&q->holding_hmx, 0u, memory_order_release);
            }
            __asm__ volatile("pause(#32)" ::: "memory");
            spins = 0u;
            continue;
        }

        if (++spins < HMX_QUEUE_POLL_COUNT) {
            __asm__ volatile("pause(#32)" ::: "memory");
            continue;
        }

        /* Idle timeout: MUST unlock HMX before sleeping on futex! */
        if (have_hmx) {
            q4_raw_hmx_unlock(s);
            have_hmx = 0;
            atomic_store_explicit(&q->holding_hmx, 0u, memory_order_release);
        }
        /* Dekker seq_cst sleep protocol on &q->head */
        atomic_store_explicit(&q->sleeping, 1u, memory_order_seq_cst);
        __asm__ volatile("barrier" ::: "memory");
        uint32_t cur_h = atomic_load_explicit(&q->head, memory_order_seq_cst);
        if (cur_h == tail &&
            !atomic_load_explicit(&q->stop_req, memory_order_seq_cst)) {
            (void)qurt_futex_wait((void *)&q->head, cur_h);
        }
        atomic_store_explicit(&q->sleeping, 0u, memory_order_release);
        if (atomic_load_explicit(&q->stop_req, memory_order_acquire)) {
            break;
        }
        spins = 0u;
    }

    if (have_hmx) {
        q4_raw_hmx_unlock(s);
        atomic_store_explicit(&q->holding_hmx, 0u, memory_order_release);
    }
}

static int q4_hmx_queue_ensure_started(q4_dsp_session_t *s) {
    if (!s || !s->hmx_available) return Q4_ERR_HMX_LOCK;
    q4_hmx_queue_t *q = &s->hmx_q;
    if (q->started) return Q4_OK;

    q->sess = s;
    atomic_store_explicit(&q->head,        0u, memory_order_relaxed);
    atomic_store_explicit(&q->tail,        0u, memory_order_relaxed);
    atomic_store_explicit(&q->inflight,    0u, memory_order_relaxed);
    atomic_store_explicit(&q->holding_hmx, 0u, memory_order_relaxed);
    atomic_store_explicit(&q->sleeping,    0u, memory_order_relaxed);
    atomic_store_explicit(&q->suspend_req, 0u, memory_order_relaxed);
    atomic_store_explicit(&q->stop_req,    0u, memory_order_relaxed);
    atomic_store_explicit(&q->last_err,    Q4_OK, memory_order_relaxed);

    q->stack = (uint8_t *)memalign(16u, Q4_HMX_QUEUE_STACK);
    if (!q->stack) return Q4_ERR_HMX_LOCK;

    qurt_thread_attr_t ta;
    qurt_thread_attr_init(&ta);
    qurt_thread_attr_set_stack_addr(&ta, q->stack);
    qurt_thread_attr_set_stack_size(&ta, Q4_HMX_QUEUE_STACK);
    qurt_thread_attr_set_priority(&ta, 100u);
    if (qurt_thread_create(&q->tid, &ta, q4_session_hmx_thread_entry, q) != QURT_EOK) {
        free(q->stack);
        q->stack = NULL;
        return Q4_ERR_HMX_LOCK;
    }
    q->started = 1;
    return Q4_OK;
}

static void q4_hmx_queue_stop(q4_dsp_session_t *s) {
    if (!s) return;
    q4_hmx_queue_t *q = &s->hmx_q;
    if (!q->started) return;
    (void)q4_session_hmx_wait(s);
    atomic_store_explicit(&q->suspend_req, 0u, memory_order_seq_cst);
    atomic_store_explicit(&q->stop_req,    1u, memory_order_seq_cst);
    atomic_fetch_add_explicit(&q->head,    1u, memory_order_seq_cst);
    (void)qurt_futex_wake((void *)&q->head, 2);
    int st = 0;
    (void)qurt_thread_join(q->tid, &st);
    for (uint32_t i = 0u; i < Q4_HMX_QUEUE_CAP; i++) {
        q->slots[i].fn  = NULL;
        q->slots[i].arg = NULL;
    }
    free(q->stack);
    q->stack   = NULL;
    q->started = 0;
    atomic_store_explicit(&q->inflight,    0u, memory_order_relaxed);
    atomic_store_explicit(&q->holding_hmx, 0u, memory_order_relaxed);
}

int q4_session_hmx_available(const q4_dsp_session_t *s) {
    return (s && s->hmx_available) ? 1 : 0;
}

int q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    if (!s || !fn || !s->hmx_available) return Q4_ERR_HMX_LOCK;
    if (s->hmx_lock_depth > 0) {
        q4_hmx_syncht();
        fn(arg);
        q4_hmx_syncht();
        return Q4_OK;
    }
    int rc = q4_hmx_queue_ensure_started(s);
    if (rc != Q4_OK) return rc;

    q4_hmx_queue_t *q = &s->hmx_q;
    uint32_t h = atomic_load_explicit(&q->head, memory_order_relaxed);
    while ((h - atomic_load_explicit(&q->tail, memory_order_acquire)) >= Q4_HMX_QUEUE_CAP) {
        __asm__ volatile("pause(#8)" ::: "memory");
    }
    q->slots[h & Q4_HMX_QUEUE_MASK].fn  = fn;
    q->slots[h & Q4_HMX_QUEUE_MASK].arg = arg;
    q4_hmx_syncht();
    atomic_fetch_add_explicit(&q->inflight, 1u, memory_order_release);
    atomic_store_explicit(&q->head, h + 1u, memory_order_seq_cst);
    __asm__ volatile("barrier" ::: "memory");
    if (__builtin_expect(atomic_load_explicit(&q->sleeping, memory_order_seq_cst) != 0u, 0)) {
        (void)qurt_futex_wake((void *)&q->head, 1);
    }
    return Q4_OK;
}

int q4_session_hmx_wait(q4_dsp_session_t *s) {
    if (!s) return Q4_OK;
    q4_hmx_queue_t *q = &s->hmx_q;
    if (!q->started) return Q4_OK;
    while (atomic_load_explicit(&q->inflight, memory_order_acquire) != 0u) {
        __asm__ volatile("pause(#8)" ::: "memory");
    }
    return atomic_exchange_explicit(&q->last_err, Q4_OK, memory_order_acq_rel);
}

int q4_session_lock_hmx(q4_dsp_session_t *s) {
    if (!s || !s->hmx_available) return Q4_ERR_HMX_LOCK;
    if (s->hmx_lock_depth > 0) {
        s->hmx_lock_depth++;
        return Q4_OK;
    }
    /* B1 zero-syscall atomic fast-path when async HMX queue is idle / unspawned (K=1..8!). */
    q4_hmx_queue_t *q = &s->hmx_q;
    if (__builtin_expect(
            atomic_load_explicit(&q->inflight,    memory_order_acquire) != 0u ||
            atomic_load_explicit(&q->holding_hmx, memory_order_acquire) != 0u, 0)) {
        atomic_store_explicit(&q->suspend_req, 1u, memory_order_seq_cst);
        while (atomic_load_explicit(&q->inflight,    memory_order_acquire) != 0u ||
               atomic_load_explicit(&q->holding_hmx, memory_order_acquire) != 0u) {
            __asm__ volatile("pause(#16)" ::: "memory");
        }
    }
    int rc = q4_raw_hmx_lock(s);
    if (rc == 0) {
        s->hmx_lock_depth = 1;
        return Q4_OK;
    }
    atomic_store_explicit(&q->suspend_req, 0u, memory_order_release);
    return Q4_ERR_HMX_LOCK;
}

void q4_session_unlock_hmx(q4_dsp_session_t *s) {
    if (!s || !s->hmx_available || s->hmx_lock_depth <= 0) return;
    if (--s->hmx_lock_depth > 0) return;
    q4_raw_hmx_unlock(s);
    if (__builtin_expect(atomic_load_explicit(&s->hmx_q.suspend_req, memory_order_relaxed) != 0u, 0)) {
        atomic_store_explicit(&s->hmx_q.suspend_req, 0u, memory_order_release);
    }
}

static uint32_t q4_get_clk_mhz(q4_dsp_session_t *s) {
    if (!s || atomic_load_explicit(&s->dcvs_sleeping, memory_order_acquire) != 0u) {
        return 0u;
    }
    HAP_power_response_t resp;
    memset(&resp, 0, sizeof(resp));
    resp.type = HAP_power_get_clk_Freq;
    if (HAP_power_get(s->pwr_ctx, &resp) == 0) {
        return resp.clkFreqHz / 1000000u;
    }
    return 0u;
}

static void q4_worker_entry(void *arg) {
    q4_worker_t *w = (q4_worker_t *)arg;
    q4_dsp_session_t *s = w->sess;
    int have_hvx = 0;

    uint32_t seen = 0u;
    for (;;) {
        uint32_t cur = atomic_load_explicit(&s->job_epoch, memory_order_acquire);
        uint32_t spins = 0u;
        while (cur == seen) {
            if (atomic_load_explicit(&s->pool_stop, memory_order_acquire)) {
                goto out;
            }
            const uint32_t sleep_req = atomic_load_explicit(&s->pool_sleep_req, memory_order_acquire);
            if (!have_hvx || sleep_req != 0u || ++spins > 65536u) {
                /* D1: Release HVX lock BEFORE parking on futex so CDSP enters 100% deep sleep.
                 * Active decode bursts stay in spins <= 65536u with have_hvx == 1 (0 syscalls). */
                if (have_hvx) {
                    (void)qurt_hvx_unlock();
                    have_hvx = 0;
                    if (atomic_fetch_sub_explicit(&s->pool_hvx_held, 1u, memory_order_acq_rel) == 1u) {
                        (void)qurt_futex_wake((void *)&s->pool_hvx_held, 2);
                    }
                }
                /* Dekker seq_cst protocol: publish sleeper BEFORE re-reading epoch/stop. */
                atomic_fetch_add_explicit(&s->n_sleepers, 1u, memory_order_seq_cst);
                cur = atomic_load_explicit(&s->job_epoch, memory_order_seq_cst);
                if (cur == seen &&
                    !atomic_load_explicit(&s->pool_stop, memory_order_seq_cst)) {
                    (void)qurt_futex_wait((void *)&s->job_epoch, seen);
                }
                atomic_fetch_sub_explicit(&s->n_sleepers, 1u, memory_order_acq_rel);
                spins = 0u;
            } else {
                __asm__ volatile("pause(#16)" ::: "memory");
            }
            cur = atomic_load_explicit(&s->job_epoch, memory_order_acquire);
        }
        seen = cur;
        if (atomic_load_explicit(&s->pool_stop, memory_order_acquire)) {
            goto out;
        }
        q4_work_fn_t fn   = s->job_fn;
        void        *jarg = s->job_arg;
        if (fn) {
            if (!have_hvx) {
                if (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK) {
                    have_hvx = 1;
                    atomic_fetch_add_explicit(&s->pool_hvx_held, 1u, memory_order_release);
                }
            }
            fn(jarg, w->worker_id, s->n_workers);
        }
        atomic_fetch_add_explicit(&s->job_done, 1u, memory_order_release);
    }

out:
    if (have_hvx) {
        (void)qurt_hvx_unlock();
        if (atomic_fetch_sub_explicit(&s->pool_hvx_held, 1u, memory_order_acq_rel) == 1u) {
            (void)qurt_futex_wake((void *)&s->pool_hvx_held, 2);
        }
    }
}

static void q4_pool_stop(q4_dsp_session_t *s) {
    if (!s->pool_started) return;
    s->job_fn  = NULL;
    s->job_arg = NULL;
    atomic_store_explicit(&s->pool_stop, 1u, memory_order_seq_cst);
    atomic_fetch_add_explicit(&s->job_epoch, 1u, memory_order_seq_cst);
    (void)qurt_futex_wake((void *)&s->job_epoch, (int)s->n_workers);
    for (uint32_t i = 1u; i < s->n_workers; i++) {
        int st = 0;
        (void)qurt_thread_join(s->workers[i].tid, &st);
        free(s->workers[i].stack);
        s->workers[i].stack = NULL;
    }
    s->pool_started = 0;
    s->n_workers = 0u;
}

static int q4_pool_start(q4_dsp_session_t *s, uint32_t n_workers) {
    q4_pool_stop(s);
    if (n_workers < 1u) n_workers = 1u;
    if (n_workers > Q4_DSP_MAX_WORKERS) n_workers = Q4_DSP_MAX_WORKERS;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
    {
#if (__HEXAGON_ARCH__ <= 75)
        uint32_t max_hvx = s->hvx_128b_units ? s->hvx_128b_units : 4u;
#else
        uint32_t max_hvx = s->hvx_128b_units ? s->hvx_128b_units : 6u;
#endif
        if (n_workers > max_hvx) n_workers = max_hvx;
    }
#endif

    atomic_store(&s->job_epoch, 0u);
    atomic_store(&s->job_done, 0u);
    atomic_store(&s->n_sleepers, 0u);
    atomic_store(&s->pool_stop, 0u);
    atomic_store(&s->pool_hvx_held, 0u);
    atomic_store(&s->pool_sleep_req, 0u);
    s->job_fn    = NULL;
    s->job_arg   = NULL;
    s->n_workers = n_workers;

    for (uint32_t i = 1u; i < n_workers; i++) {
        q4_worker_t *w = &s->workers[i];
        w->sess      = s;
        w->worker_id = i;
        w->stack     = (uint8_t *)memalign(16u, Q4_WORKER_STACK_BYTES);
        if (!w->stack) {
            s->n_workers    = i;
            s->pool_started = 1;
            q4_pool_stop(s);
            return Q4_ERR_INTERNAL;
        }
        qurt_thread_attr_t ta;
        qurt_thread_attr_init(&ta);
        qurt_thread_attr_set_stack_addr(&ta, w->stack);
        qurt_thread_attr_set_stack_size(&ta, Q4_WORKER_STACK_BYTES);
        qurt_thread_attr_set_priority(&ta, 100u);
        if (qurt_thread_create(&w->tid, &ta, q4_worker_entry, w) != QURT_EOK) {
            free(w->stack);
            w->stack        = NULL;
            s->n_workers    = i;
            s->pool_started = 1;
            q4_pool_stop(s);
            return Q4_ERR_INTERNAL;
        }
    }
    s->pool_started = 1;
    return Q4_OK;
}

void q4_pool_dispatch(q4_dsp_session_t *s, q4_work_fn_t fn, void *arg) {
    if (!s || !fn) return;
    if (!s->pool_started || s->n_workers <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    s->job_fn  = fn;
    s->job_arg = arg;
    atomic_store_explicit(&s->job_done, 0u, memory_order_release);
    atomic_fetch_add_explicit(&s->job_epoch, 1u, memory_order_seq_cst);
    /* Zero QuRT kernel traps during active decode: wake ONLY when >=1 worker sleeps. */
    if (__builtin_expect(atomic_load_explicit(&s->n_sleepers, memory_order_seq_cst) > 0u, 0)) {
        (void)qurt_futex_wake((void *)&s->job_epoch, (int)(s->n_workers - 1u));
    }

    fn(arg, 0u, s->n_workers);

    uint32_t expect = s->n_workers - 1u;
    while (atomic_load_explicit(&s->job_done, memory_order_acquire) < expect) {
        __asm__ volatile("pause(#8)" ::: "memory");
    }
    s->job_fn  = NULL;
    s->job_arg = NULL;
}

/* ---- Local A/B kernel microbench helper (C ref vs v81 VLIW .S) ---- */
static float q4_ref_sum_sq_f32(const float *x, uint32_t n) {
    float acc = 0.0f;
    for (uint32_t i = 0u; i < n; i++) acc += x[i] * x[i];
    return acc;
}

static float q4_ref_dot_f32(const float *a, const float *b, uint32_t n) {
    float acc = 0.0f;
    for (uint32_t i = 0u; i < n; i++) acc += a[i] * b[i];
    return acc;
}

static int32_t q4_ref_dot_i8(const int8_t *a, const int8_t *b, uint32_t n) {
    int32_t acc = 0;
    for (uint32_t i = 0u; i < n; i++) acc += (int32_t)a[i] * (int32_t)b[i];
    return acc;
}

static int32_t q4_ref_dot_u8_i8(const uint8_t *a, const int8_t *b, uint32_t n) {
    int32_t acc = 0;
    for (uint32_t i = 0u; i < n; i++) acc += (int32_t)a[i] * (int32_t)b[i];
    return acc;
}

static int32_t q4_ref_w1_popcnt(const uint8_t *a, const uint8_t *b, uint32_t n_bytes) {
    int32_t mm = 0;
    for (uint32_t i = 0u; i < n_bytes; i++) mm += __builtin_popcount((uint32_t)(a[i] ^ b[i]));
    return (int32_t)(n_bytes * 8u) - 2 * mm;
}

static int q4_run_bench_kernel(q4_dsp_session_t *s, uint32_t kernel_id,
                               uint32_t k, uint32_t iters, uint32_t use_ref,
                               int have_hvx_lock,
                               uint64_t *usec, uint64_t *pcycles, float *checksum) {
    if (!s || !s->vtcm.moe.expert_buf[0] || !s->vtcm.moe.expert_buf[1]) return Q4_ERR_OOM_VTCM;
    const uint32_t k_raw = k;
    if (iters == 0u) iters = 1u;
    const uint32_t max_k = (s->vtcm.moe.expert_buf_bytes / (uint32_t)sizeof(float)) & ~127u;
    if (max_k < 128u) return Q4_ERR_OOM_VTCM;
    if (k < 128u) k = 2048u;
    k &= ~127u;
    if (k > max_k) k = max_k;

    if (!have_hvx_lock) {
        if (qurt_hvx_lock(QURT_HVX_MODE_128B) != QURT_EOK) return Q4_ERR_INTERNAL;
    }

    uint8_t *buf_a = s->vtcm.moe.expert_buf[0];
    uint8_t *buf_b = s->vtcm.moe.expert_buf[1];
    float acc = 0.0f;
    uint64_t u0 = HAP_perf_get_time_us();
    uint64_t c0 = HAP_perf_get_pcycles();

    if (kernel_id == 0u) {
        for (uint32_t it = 0u; it < iters; it++) {
            int32_t r = use_ref ? q4_ref_dot_i8((const int8_t *)buf_a, (const int8_t *)buf_b, k)
                                : q4_hvx_dot_i8_i8_v81((const int8_t *)buf_a, (const int8_t *)buf_b, k);
            acc += (float)r;
        }
    } else if (kernel_id == 1u) {
        for (uint32_t it = 0u; it < iters; it++) {
            acc += use_ref ? q4_ref_sum_sq_f32((const float *)buf_a, k)
                           : q4_hvx_sum_sq_f32_v81((const float *)buf_a, k);
        }
    } else if (kernel_id == 2u) {
        uint32_t n = k & ~511u;
        for (uint32_t it = 0u; it < iters; it++) {
            acc += (float)q4_hvx_stream_read_nt_v81(buf_a, n);
        }
    } else if (kernel_id == 3u) {
        for (uint32_t it = 0u; it < iters; it++) {
            acc += q4_hvx_dot_f16_f16_v81((const uint16_t *)buf_a, (const uint16_t *)buf_b, k);
        }
    } else if (kernel_id == 4u) {
        for (uint32_t it = 0u; it < iters; it++) {
            acc += q4_hvx_dot_bf16_bf16_v81((const uint16_t *)buf_a, (const uint16_t *)buf_b, k);
        }
    } else if (kernel_id == 5u) {
        for (uint32_t it = 0u; it < iters; it++) {
            acc += use_ref ? q4_ref_dot_f32((const float *)buf_a, (const float *)buf_b, k)
                           : q4_hvx_dot_f32_f32_v81((const float *)buf_a, (const float *)buf_b, k);
        }
    } else if (kernel_id == 6u) {
        for (uint32_t it = 0u; it < iters; it++) {
            acc += (float)(use_ref ? q4_ref_dot_u8_i8(buf_a, (const int8_t *)buf_b, k)
                                   : q4_hvx_dot_u8_i8_v81(buf_a, (const int8_t *)buf_b, k));
        }
    } else if (kernel_id == 7u) {
        uint32_t nb = (k >> 3) & ~127u;
        if (nb < 128u) nb = 128u;
        for (uint32_t it = 0u; it < iters; it++) {
            acc += (float)(use_ref ? q4_ref_w1_popcnt(buf_a, buf_b, nb)
                                   : q4_hvx_xnor_popcnt_w1_v81(buf_a, buf_b, nb));
        }
    } else if (kernel_id == 8u) {
        for (uint32_t it = 0u; it < iters; it++) {
            if (use_ref) (void)q4_fwht_apply_ref((float *)buf_a, k, 64u, 0u, 0u);
            else         q4_hvx_fwht64_f32_v81((float *)buf_a, k >> 6);
        }
        acc = ((const float *)buf_a)[0];
    } else if (kernel_id == 9u) {
        for (uint32_t it = 0u; it < iters; it++) {
            q4_hvx_unpack_tile32_w4_f16_magic_v81((uint16_t *)buf_b, buf_a);
        }
        acc = (float)((const uint16_t *)buf_b)[0];
    } else if (kernel_id == 10u) {
        /* Live-silicon NG-ISA-11 + TILE32 .S self-test (#147/#148):
         * returns Q4_OK & *checksum == 0.0f iff every zero-lane, mixed-zero, subnormal FP16,
         * W4/W6/Q8 fused dot, and qf32 reduction matches exact IEEE-754 reference! */
        uint32_t fmask = 0u;
        int32_t  *dots = (int32_t  *)(buf_a + 0u);
        int32_t  *xsum = (int32_t  *)(buf_a + 512u);
        uint16_t *sr   = (uint16_t *)(buf_a + 1024u);
        float    *xd   = (float    *)(buf_a + 1536u);
        float    *zf   = (float    *)(buf_a + 2048u);
        uint16_t *zh   = (uint16_t *)(buf_a + 2560u);
        uint8_t  *wraw = (uint8_t  *)(buf_b + 0u);
        int8_t   *xq   = (int8_t   *)(buf_b + 4096u);
        uint8_t  *unp  = (uint8_t  *)(buf_b + 8192u);
        int32_t  *dref = (int32_t  *)(buf_b + 12288u);
        memset(dots, 0, 256u); memset(xsum, 0, 256u);
        memset(sr, 0, 256u);   memset(xd, 0, 256u);
        memset(zf, 0, 512u);   memset(zh, 0, 512u);
        /* Bit 0: all-zero scale_dot must be exact 0.0f (NOT 0x76800001!) */
        if (q4_hvx_scale_dot_g64_32_v81(dots, xsum, sr, xd, 0, 1u) != 0.0f) fmask |= 1u;
        /* Bit 1: 1 nonzero lane (1e-6) + 31 zero lanes */
        dots[0] = 1; sr[0] = 0x3C00u; xd[0] = 1e-6f;
        if (fabsf(q4_hvx_scale_dot_g64_32_v81(dots, xsum, sr, xd, 0, 1u) - 1e-6f) > 1e-11f) fmask |= 2u;
        /* Bit 2: min FP16 subnormal 0x0001 (non-FTZ: 2^-24 * 1000000) */
        dots[0] = 1000000; sr[0] = 0x0001u; xd[0] = 1.0f;
        float exp_sub = q4_f16_to_f32_bits(0x0001u) * 1000000.0f;
        if (fabsf(q4_hvx_scale_dot_g64_32_v81(dots, xsum, sr, xd, 0, 1u) - exp_sub) > 1e-6f) fmask |= 4u;
        /* Bit 3: odd row sr_hi_half=1 & bias_c=63 & n_vec32=2 */
        for (uint32_t g = 0u; g < 64u; g++) {
            dots[g] = ((g & 3u) == 0u) ? 0 : (int32_t)(g * 31u - 500);
            xsum[g] = (int32_t)(g * 7u - 100);
            sr[g]   = q4_f32_to_f16_bits(((g & 1u) ? -0.02f : 0.03f) * (float)(1u + (g & 7u)));
            xd[g]   = 0.05f;
        }
        float ref_hi = 0.0f, ref_nv2 = 0.0f;
        for (uint32_t g = 0u; g < 32u; g++) {
            ref_hi += (q4_f16_to_f32_bits(sr[32u + g]) * xd[g]) * (float)(2 * dots[g] - 63 * xsum[g]);
        }
        for (uint32_t g = 0u; g < 64u; g++) {
            ref_nv2 += (q4_f16_to_f32_bits(sr[g]) * xd[g]) * (float)(2 * dots[g] - 15 * xsum[g]);
        }
        if (fabsf(q4_hvx_scale_dot_g64_32_v81(dots, xsum, sr, xd, 63, 0x80000001u) - ref_hi) > 1e-3f) fmask |= 8u;
        if (fabsf(q4_hvx_scale_dot_g64_32_v81(dots, xsum, sr, xd, 15, 2u) - ref_nv2) > 1e-3f) fmask |= 16u;
        /* Bit 4: fused W4, W6, Q8 exact int32 dot parity */
        for (uint32_t i = 0u; i < 2048u; i++) {
            wraw[i] = (uint8_t)((i * 53u + 17u) & 0xFFu);
            xq[i]   = (int8_t)(((int)(i * 19u + 3u) % 251) - 125);
        }
        q4_hvx_dot_t32_w4_g64_v81(wraw, xq, 8u, dots);
        for (uint32_t b = 0u; b < 8u; b++) {
            q4_hvx_unpack_tile32_w4_u8_v81(unp, wraw + b * 128u);
            q4_hvx_dot_u8_g64_pairs_v81(unp, xq + b * 256u, 2u, dref + b * 4u);
        }
        if (memcmp(dots, dref, 32u * sizeof(int32_t)) != 0) fmask |= 32u;
        q4_hvx_dot_t32_w6_g64_v81(wraw, wraw + 1024u, xq, 4u, dots);
        for (uint32_t b = 0u; b < 4u; b++) {
            q4_hvx_unpack_tile32_w6_u8_v81(unp, wraw + b * 256u, wraw + 1024u + b * 128u);
            q4_hvx_dot_u8_g64_pairs_v81(unp, xq + b * 512u, 4u, dref + b * 8u);
        }
        if (memcmp(dots, dref, 32u * sizeof(int32_t)) != 0) fmask |= 64u;
        q4_hvx_dot_i8_g64_pairs_v81((const int8_t *)wraw, xq, 16u, dots);
        for (uint32_t g = 0u; g < 32u; g++) {
            int32_t sv = 0;
            for (uint32_t c = 0u; c < 64u; c++) sv += (int32_t)((const int8_t *)wraw)[g * 64u + c] * (int32_t)xq[g * 64u + c];
            if (dots[g] != sv) { fmask |= 128u; break; }
        }
        /* Bit 8: all other 5 qf32 reduction kernels return exact 0.0f on all-zero */
        if (q4_hvx_dot_f32_f32_v81(zf, zf, 128u) != 0.0f ||
            q4_hvx_dot_f16_f16_v81(zh, zh, 128u) != 0.0f ||
            q4_hvx_dot_bf16_bf16_v81(zh, zh, 128u) != 0.0f ||
            q4_hvx_dot_bf16_f32_v81(zh, zf, 128u) != 0.0f ||
            q4_hvx_sum_sq_f32_v81(zf, 128u) != 0.0f) {
            fmask |= 256u;
        }
        acc = (float)fmask;
        if (fmask != 0u) {
            uint64_t c1e = HAP_perf_get_pcycles();
            uint64_t u1e = HAP_perf_get_time_us();
            if (!have_hvx_lock) (void)qurt_hvx_unlock();
            *usec = u1e - u0; *pcycles = c1e - c0; *checksum = acc;
            return Q4_ERR_INTERNAL;
        }
    } else if (kernel_id == 11u) {
        /* Live-silicon Arm 5 Deep-HMX INT8 (W8A16 + U8xS8 + dual-:deep + mxswapacc)
         * parity self-test vs exact scalar FP32/INT32 reference!
         * Returns Q4_OK and *checksum = max_abs_err iff fmask == 0; else Q4_ERR_INTERNAL
         * and *checksum = (float)fmask (bits 0..4 pinpoint exact failing sub-check). */
        if (q4_session_lock_hmx(s) != Q4_OK) {
            if (!have_hvx_lock) (void)qurt_hvx_unlock();
            *usec = 0u; *pcycles = 0u; *checksum = -1.0f;
            return Q4_ERR_INTERNAL;
        }
        float max_err = 0.0f;
        uint32_t fmask = 0u;
        int st_rc = q4_hmx_i8_selftest_vtcm(&s->vtcm, &max_err, &fmask);
        q4_session_unlock_hmx(s);
        if (st_rc != Q4_OK || fmask != 0u) {
            uint64_t c1e = HAP_perf_get_pcycles();
            uint64_t u1e = HAP_perf_get_time_us();
            if (!have_hvx_lock) (void)qurt_hvx_unlock();
            *usec = u1e - u0; *pcycles = c1e - c0; *checksum = (float)fmask;
            return Q4_ERR_INTERNAL;
        }
        acc = max_err;
    } else if (kernel_id == 12u) {
        /* Engine v1.1.0 Upgrade B: Live-silicon A/B GDN prefill benchmark & parity gate!
         *   k_raw in [16..128] -> batch_k=k_raw (default 64)
         *   use_ref == 1 -> 8T HVX bt32 WY baseline; use_ref == 0 -> 2-Group Ping-Pong HMX GDN + parity cos! */
        uint32_t bk = (k_raw >= 16u && k_raw <= 128u) ? k_raw : 64u;
        uint32_t mode = use_ref ? 0u : 1u;
        uint64_t gdn_pcyc = 0ULL;
        uint64_t gdn_usec = 0ULL;
        float    gdn_cos  = 0.0f;
        int gdn_rc = q4_deltanet_hmx_pp_bench(s, bk, mode, &gdn_pcyc, &gdn_usec, &gdn_cos);
        if (gdn_rc != Q4_OK) {
            uint64_t c1e = HAP_perf_get_pcycles();
            uint64_t u1e = HAP_perf_get_time_us();
            if (!have_hvx_lock) (void)qurt_hvx_unlock();
            *usec = gdn_usec ? gdn_usec : (u1e - u0);
            *pcycles = gdn_pcyc ? gdn_pcyc : (c1e - c0);
            *checksum = gdn_cos;
            return gdn_rc;
        }
        if (!have_hvx_lock) (void)qurt_hvx_unlock();
        *usec = gdn_usec; *pcycles = gdn_pcyc; *checksum = gdn_cos;
        return Q4_OK;
    }

    uint64_t c1 = HAP_perf_get_pcycles();
    uint64_t u1 = HAP_perf_get_time_us();
    if (!have_hvx_lock) {
        (void)qurt_hvx_unlock();
    }

    *usec     = u1 - u0;
    *pcycles  = c1 - c0;
    *checksum = acc;
    return Q4_OK;
}

static void q4_accum_prof(q4_prof_t *dst, const q4_prof_t *src) {
    dst->total_pcycles           += src->total_pcycles;
    dst->hc_pcycles              += src->hc_pcycles;
    dst->gdn_proj_pcycles        += src->gdn_proj_pcycles;
    dst->gdn_conv_pcycles        += src->gdn_conv_pcycles;
    dst->gdn_rec_pcycles         += src->gdn_rec_pcycles;
    dst->gdn_norm_gate_pcycles   += src->gdn_norm_gate_pcycles;
    dst->qsa_proj_pcycles        += src->qsa_proj_pcycles;
    dst->qsa_idx_pcycles         += src->qsa_idx_pcycles;
    dst->qsa_attn_pcycles        += src->qsa_attn_pcycles;
    dst->ple_pcycles             += src->ple_pcycles;
    dst->moe_router_pcycles      += src->moe_router_pcycles;
    dst->moe_shared_pcycles      += src->moe_shared_pcycles;
    dst->moe_routed_hit_pcycles  += src->moe_routed_hit_pcycles;
    dst->moe_miss_wait_pcycles   += src->moe_miss_wait_pcycles;
    dst->moe_routed_miss_pcycles += src->moe_routed_miss_pcycles;
    dst->lm_head_pcycles         += src->lm_head_pcycles;
    dst->mtp_pcycles             += src->mtp_pcycles;
    dst->dflash2_pcycles         += src->dflash2_pcycles;
    dst->dma_wait_pcycles        += src->dma_wait_pcycles;
    dst->fwht_pcycles            += src->fwht_pcycles;
    dst->hmx_pcycles             += src->hmx_pcycles;
    dst->ddr_bytes_read          += src->ddr_bytes_read;
    dst->ufs_bytes_read          += src->ufs_bytes_read;
    dst->exp_hits                += src->exp_hits;
    dst->exp_misses              += src->exp_misses;
    dst->exp_sme_offloaded       += src->exp_sme_offloaded;
    dst->exp_unique_total        += src->exp_unique_total;
    dst->scalar_fallbacks        += src->scalar_fallbacks;
    dst->tile32_scalar_fallbacks += src->tile32_scalar_fallbacks;
    {
        uint32_t sp = q4_prof_get_loop_passes(src);
        uint32_t se = q4_prof_get_loop_exits_p1_p2(src);
        if (sp || se) {
            q4_prof_add_loop_stats(dst, sp, (se >> 16) & 0xFFFFu, se & 0xFFFFu);
        }
    }
}

static int q4_smmu_reclaim_cb(void *user, int32_t fd, uint64_t dsp_va,
                              uint64_t len, uint8_t is_ext40) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)user;
    int rc = -99;
    if (is_ext40) {
        if (!HAP_mem_request || dsp_va == 0ULL || len == 0ULL) return -99;
        HAP_mem_req_payload_t p;
        memset(&p, 0, sizeof(p));
        p.request_id    = HAP_MEM_UNMAP;
        p.munmap.dsp_va = dsp_va;
        p.munmap.len    = len;
        rc = HAP_mem_request(&p);
    } else {
        if (!HAP_mmap_put || fd < 0) return -98;
        rc = HAP_mmap_put((int)fd);
    }
    /* Single-owner cleanup: clear matching quarantined ext_maps slot when reclaim succeeds. */
    if (rc == 0 && s) {
        for (uint32_t i = 0u; i < Q4_MAX_MEM_REGIONS; i++) {
            q4_ext_map_entry_t *e = &s->ext_maps[i];
            if (e->in_use && e->quarantined &&
                ((is_ext40 && e->dsp_va == dsp_va && e->len == len) ||
                 (!is_ext40 && e->fd == fd))) {
                memset(e, 0, sizeof(*e));
                break;
            }
        }
    }
    return rc;
}

static void q4_ext_map_record(q4_dsp_session_t *s, int32_t fd, uint64_t va,
                              uint64_t len, uint8_t needs_unmap, uint8_t is_wb) {
    if (!s || fd < 0 || va == 0ULL) return;
    int free_idx = -1;
    for (uint32_t i = 0u; i < Q4_MAX_MEM_REGIONS; i++) {
        if (s->ext_maps[i].in_use && !s->ext_maps[i].quarantined && s->ext_maps[i].fd == fd) {
            s->ext_maps[i].dsp_va        = va;
            s->ext_maps[i].len           = len;
            s->ext_maps[i].needs_unmap   = needs_unmap;
            s->ext_maps[i].is_wb         = is_wb;
            s->ext_maps[i].last_unmap_rc = 0;
            return;
        }
        if (!s->ext_maps[i].in_use && free_idx < 0) free_idx = (int)i;
    }
    if (free_idx >= 0) {
        q4_ext_map_entry_t *e = &s->ext_maps[free_idx];
        e->fd            = fd;
        e->in_use        = 1u;
        e->needs_unmap   = needs_unmap;
        e->is_wb         = is_wb;
        e->quarantined   = 0u;
        e->last_unmap_rc = 0;
        e->dsp_va        = va;
        e->len           = len;
    }
}

/* Resolve or map a 40-bit extended-VA DMA-BUF fd via weak HAP_mem_request (#131/#134/#137):
 *   - FASTRPC_MAP_FD_EXTENDED=17: HAP_GET_FD_INFO returns live 40-bit VA (needs_unmap=0).
 *   - FASTRPC_MAP_FD_DELAYED_EXTENDED=18: tries HAP_MEM_CACHE_WRITEBACK|READ first,
 *     falling back to HAP_MEM_CACHE_NON_SHARED|READ (both w/ EXTENDED_MAP=2, needs_unmap=1). */
static int q4_ext_map_fd_va(q4_dsp_session_t *s, int32_t fd, uint64_t hint_len,
                            int32_t *out_rc, uint64_t *out_va, uint64_t *out_pa) {
    *out_rc = -99;
    *out_va = 0ULL;
    *out_pa = 0ULL;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
    /* SM8750 (v79) CDSP MMU lacks 40-bit extended VA (HAP_MEM_FLAGS_EXTENDED_MAP). */
    (void)s; (void)fd; (void)hint_len;
    *out_rc = (int32_t)Q4_ERR_DMA_FAULT;
    return (int)Q4_ERR_DMA_FAULT;
#else
    if (!HAP_mem_request) return -99;
    if (s && q4_smmu_quarantine_is_fd_blocked(&s->smmu_q, fd)) {
        (void)q4_smmu_quarantine_try_reclaim(&s->smmu_q, q4_smmu_reclaim_cb, s);
        if (q4_smmu_quarantine_is_fd_blocked(&s->smmu_q, fd)) {
            *out_rc = (int32_t)Q4_ERR_DMA_FAULT;
            return (int)Q4_ERR_DMA_FAULT;
        }
    }

    HAP_mem_req_payload_t g;
    memset(&g, 0, sizeof(g));
    g.request_id = HAP_GET_FD_INFO;
    g.getfd.fd   = (int)fd;
    int grc = HAP_mem_request(&g);
    if (grc == 0 && g.getfd.va != 0ULL) {
        *out_rc = 0;
        *out_va = g.getfd.va;
        *out_pa = g.getfd.pa;
        if (q4_va_is_ext40(g.getfd.va)) {
            q4_ext_map_record(s, fd, g.getfd.va, g.getfd.len ? g.getfd.len : hint_len, 0u, 0u);
        }
        return 0;
    }

    uint64_t map_len = (grc == 0 && g.getfd.len > 0ULL) ? g.getfd.len : hint_len;
    if (map_len == 0ULL) {
        *out_rc = (grc != 0) ? (int32_t)grc : -1;
        return *out_rc;
    }

    /* Try WRITEBACK|READ first (to test recovering 62.5 -> 71.4 GB/s on sid=13 per #131/#134),
     * then fall back to live-verified NON_SHARED|READ. */
    const uint32_t prots[2] = {
        (uint32_t)(HAP_MEM_CACHE_WRITEBACK  | HAP_PROT_READ),
        (uint32_t)(HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ)
    };
    int mrc = -1;
    for (int attempt = 0; attempt < 2; attempt++) {
        HAP_mem_req_payload_t p;
        memset(&p, 0, sizeof(p));
        p.request_id  = HAP_MEM_MAP;
        p.mmap.addr   = 0ULL;
        p.mmap.len    = map_len;
        p.mmap.fd     = (int)fd;
        p.mmap.dsp_pa = 0ULL;
        p.mmap.prot   = prots[attempt];
        p.mmap.flags  = HAP_MEM_FLAGS_EXTENDED_MAP;
        mrc = HAP_mem_request(&p);
        if (mrc == 0 && p.mmap.dsp_va != 0ULL) {
            if (s && q4_smmu_quarantine_is_va_blocked(&s->smmu_q, p.mmap.dsp_va, map_len)) {
                *out_rc = (int32_t)Q4_ERR_DMA_FAULT;
                return (int)Q4_ERR_DMA_FAULT;
            }
            uint64_t pa = p.mmap.dsp_pa;
            if (pa == 0ULL) {
                memset(&g, 0, sizeof(g));
                g.request_id = HAP_GET_FD_INFO;
                g.getfd.fd   = (int)fd;
                if (HAP_mem_request(&g) == 0) pa = g.getfd.pa;
            }
            q4_ext_map_record(s, fd, p.mmap.dsp_va, map_len, 1u, (attempt == 0) ? 1u : 0u);
            *out_rc = 0;
            *out_va = p.mmap.dsp_va;
            *out_pa = pa;
            return 0;
        }
    }
    *out_rc = (int32_t)mrc;
    return mrc;
#endif
}

static void q4_ext_unmap_all(q4_dsp_session_t *s) {
    if (!s) return;
    /* Retry any previously quarantined unmaps first before walking active mappings. */
    (void)q4_smmu_quarantine_try_reclaim(&s->smmu_q, q4_smmu_reclaim_cb, s);
    for (uint32_t i = 0u; i < Q4_MAX_MEM_REGIONS; i++) {
        q4_ext_map_entry_t *e = &s->ext_maps[i];
        if (!e->in_use) continue;
        /* Single-owner rule: slots owned by smmu_q have needs_unmap==0; never double-unmap! */
        if (e->quarantined && !e->needs_unmap) continue;
        int urc = 0;
        if (e->needs_unmap && HAP_mem_request && e->dsp_va != 0ULL && e->len > 0ULL) {
            HAP_mem_req_payload_t p;
            memset(&p, 0, sizeof(p));
            p.request_id    = HAP_MEM_UNMAP;
            p.munmap.dsp_va = e->dsp_va;
            p.munmap.len    = e->len;
            urc = HAP_mem_request(&p);
        }
        if (urc == 0) {
            memset(e, 0, sizeof(*e));
        } else {
            /* SMMU SSR guard: transfer unmap ownership to smmu_q when tracked. */
            int tracked = q4_smmu_quarantine_add(&s->smmu_q, e->fd, e->dsp_va, e->len, (int32_t)urc, 1u);
            e->quarantined   = 1u;
            e->last_unmap_rc = (int32_t)urc;
            e->needs_unmap   = tracked ? 0u : 1u;
        }
    }
}

static size_t q4_ckpt_total_bytes(const q4_state_desc_t *st) {
    if (!st) return 0u;
    size_t n = sizeof(uint32_t);
    if (st->gdn_s_vaddr) {
        size_t el = (st->gdn_state_dtype == 1u) ? 2u : 4u;
        n += (size_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * el;
    }
    if (st->gdn_conv_vaddr) {
        n += (size_t)Q4_GDN_LAYERS * (Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM * sizeof(float);
    }
    if (st->ple_conv_hist_vaddr) {
        n += (size_t)Q4_PLE_CONV_HIST * Q4_GDN_QKV_DIM * sizeof(float);
    }
    return n;
}

static inline void q4_sync_ring_state(q4_ipc_ring_t *ring, const q4_state_desc_t *st) {
    if (!ring || !st) return;
    ring->state = *st;
    q4_dcache_clean(&ring->state, sizeof(ring->state));
}

/* ---- V8 Persistent Autonomous Multi-Step Spec-Wave Live Backend (Q4_OP_AUTONOMOUS_SPEC_WAVE) ---- */
typedef struct {
    q4_dsp_session_t *sess;
    q4_ipc_ring_t    *ring;
    const q4_cmd_t   *orig_cmd;
    uint32_t          step_flags;
    uint32_t          max_verify_k;
} q4_dsp_wave_ctx_t;

static int q4_dsp_wave_draft_common(q4_dsp_wave_ctx_t *wc,
                                    int32_t anchor_tok, uint32_t seq_pos,
                                    uint32_t max_draft, uint32_t vocab_size,
                                    int32_t *out_draft_toks, float *out_confs,
                                    int *out_has_q_probs) {
    if (out_has_q_probs) *out_has_q_probs = 0;
    if (!wc || !wc->sess || !out_draft_toks || !out_confs || max_draft == 0u || anchor_tok < 0) {
        return 0;
    }
    q4_engine_ctx_t *eng = &wc->sess->engine;
    uint32_t req = max_draft;
    if (req > Q4_SPEC_WAVE_STAGE2_MAX_DRAFT) req = Q4_SPEC_WAVE_STAGE2_MAX_DRAFT;
    uint32_t u32_toks[Q4_DFLY2_MAX_DRAFT];
    uint32_t produced = 0u;
    uint32_t cur_anchor = (uint32_t)anchor_tok;

    if (eng->dfly2.loaded) {
        while (produced < req) {
            uint32_t chunk = req - produced;
            if (chunk > Q4_DFLY2_MAX_DRAFT) chunk = Q4_DFLY2_MAX_DRAFT;
            memset(u32_toks, 0, sizeof(u32_toks));
            int rc = q4_dfly2_draft_block_ref(eng, cur_anchor, seq_pos + produced,
                                              NULL, NULL, chunk, Q4_DFLY2_DEFAULT_SHORTLIST_M,
                                              wc->step_flags, 0ULL, u32_toks,
                                              out_confs + produced,
                                              NULL, NULL, NULL, NULL);
            if (rc != Q4_OK) break;
            uint32_t got = 0u;
            for (uint32_t i = 0u; i < chunk; ++i) {
                if (u32_toks[i] >= vocab_size) break;
                out_draft_toks[produced + i] = (int32_t)u32_toks[i];
                got++;
            }
            produced += got;
            if (got < chunk) break;
            cur_anchor = (uint32_t)out_draft_toks[produced - 1u];
        }
        return (int)produced;
    }

    if (eng->df_hdr != NULL && eng->state && eng->state->df_kv_ring_vaddr != 0ULL) {
        while (produced < req) {
            uint32_t chunk = req - produced;
            if (chunk > Q4_DF_MAX_DRAFT) chunk = Q4_DF_MAX_DRAFT;
            memset(u32_toks, 0, sizeof(u32_toks));
            q4_cmd_t dcmd;
            q4_cpl_t dcpl;
            memset(&dcmd, 0, sizeof(dcmd));
            memset(&dcpl, 0, sizeof(dcpl));
            dcmd.opcode           = Q4_OP_DFLASH2_DRAFT;
            dcmd.flags            = wc->step_flags;
            dcmd.pos_start        = seq_pos + produced;
            dcmd.anchor_token_id  = cur_anchor;
            dcmd.draft_steps      = chunk;
            dcmd.out_tokens_vaddr = (uint64_t)(uintptr_t)u32_toks;
            dcmd.top16_vals_vaddr = (uint64_t)(uintptr_t)(out_confs + produced);
            int rc = q4_spec_dflash2_draft(eng, &dcmd, &dcpl);
            if (rc != Q4_OK) break;
            uint32_t got = 0u;
            for (uint32_t i = 0u; i < chunk; ++i) {
                if (u32_toks[i] >= vocab_size) break;
                out_draft_toks[produced + i] = (int32_t)u32_toks[i];
                got++;
            }
            produced += got;
            if (got < chunk) break;
            cur_anchor = (uint32_t)out_draft_toks[produced - 1u];
        }
        return (int)produced;
    }

    /* No drafter loaded -> clean K=1 anchor-only step (100% backwards compatible). */
    return 0;
}

static int q4_dsp_wave_draft_s1(void *user, int32_t anchor_tok, uint32_t seq_pos,
                                uint32_t max_draft, uint32_t vocab_size, uint64_t step_seed,
                                int32_t *out_draft_toks, float *out_confs,
                                float *out_q_probs, int *out_has_q_probs) {
    (void)step_seed;
    (void)out_q_probs;
    return q4_dsp_wave_draft_common((q4_dsp_wave_ctx_t *)user, anchor_tok, seq_pos,
                                    max_draft, vocab_size, out_draft_toks, out_confs,
                                    out_has_q_probs);
}

static int q4_dsp_wave_draft_s2(void *user, int32_t s1_last_tok, uint32_t seq_pos_s2,
                                uint32_t max_draft_s2, uint32_t vocab_size, uint64_t step_seed,
                                int32_t *out_draft_toks, float *out_confs,
                                float *out_q_probs, int *out_has_q_probs) {
    (void)step_seed;
    (void)out_q_probs;
    return q4_dsp_wave_draft_common((q4_dsp_wave_ctx_t *)user, s1_last_tok, seq_pos_s2,
                                    max_draft_s2, vocab_size, out_draft_toks, out_confs,
                                    out_has_q_probs);
}

static int q4_dsp_wave_verify_trunk(void *user, const int32_t *tokens_k, uint32_t k,
                                    uint32_t seq_pos, uint32_t vocab_size, float *out_logits_k,
                                    uint32_t *out_miss_layer, uint32_t *out_miss_expert,
                                    uint32_t *out_cold_misses) {
    q4_dsp_wave_ctx_t *wc = (q4_dsp_wave_ctx_t *)user;
    if (!wc || !wc->sess || !tokens_k || !out_logits_k || k == 0u || k > Q4_SPEC_WAVE_MAX_K) {
        return Q4_WAVE_ERR_INVALID_ARG;
    }
    q4_engine_ctx_t *eng = &wc->sess->engine;
    if (k > wc->max_verify_k || k > eng->max_batch_k) {
        return Q4_WAVE_ERR_INVALID_ARG;
    }
    if (out_miss_layer)  *out_miss_layer  = 0u;
    if (out_miss_expert) *out_miss_expert = 0u;
    if (out_cold_misses) *out_cold_misses = 0u;

    uint32_t u32_toks[Q4_SPEC_WAVE_MAX_K];
    for (uint32_t i = 0u; i < k; ++i) {
        if (tokens_k[i] < 0 || (uint32_t)tokens_k[i] >= vocab_size) {
            return Q4_WAVE_ERR_INVALID_ARG;
        }
        u32_toks[i] = (uint32_t)tokens_k[i];
    }

    /* Clear stale miss metadata before synchronous verify so prior commands can never leak. */
    if (wc->ring) {
        wc->ring->miss_mb.n_misses             = 0u;
        wc->ring->miss_mb.layer_id             = 0u;
        wc->ring->miss_mb.entries[0].layer_id  = 0u;
        wc->ring->miss_mb.entries[0].expert_id = 0u;
    }

    uint32_t vflags = wc->step_flags | Q4_STEP_FLAG_VERIFY_NOMUT |
                      Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_ALL_LOGITS |
                      Q4_STEP_FLAG_SYNC_ONLY_MISS;
    if (!eng->dfly2.loaded && eng->df_hdr != NULL && eng->state &&
        eng->state->df_taps_vaddr != 0ULL) {
        vflags |= Q4_STEP_FLAG_CAPTURE_TAPS;
    }

    q4_cmd_t vcmd;
    q4_cpl_t vcpl;
    memset(&vcmd, 0, sizeof(vcmd));
    memset(&vcpl, 0, sizeof(vcpl));
    vcmd.opcode           = Q4_OP_FORWARD_TRUNK;
    vcmd.batch_k          = k;
    vcmd.pos_start        = seq_pos;
    vcmd.flags            = vflags;
    vcmd.tokens_vaddr     = (uint64_t)(uintptr_t)u32_toks;
    vcmd.logits_out_vaddr = (uint64_t)(uintptr_t)out_logits_k;

    int rc = q4_engine_forward_trunk(eng, &vcmd, &vcpl);
    if (out_cold_misses) *out_cold_misses = vcpl.prof.exp_misses;
    if (rc == Q4_OK) return Q4_WAVE_VERIFY_OK;
    if (rc == Q4_ERR_MISS_IO_FAIL || vcpl.prof.exp_misses > 0u) {
        if (wc->ring && wc->ring->miss_mb.n_misses > 0u) {
            if (out_miss_layer)  *out_miss_layer  = wc->ring->miss_mb.entries[0].layer_id;
            if (out_miss_expert) *out_miss_expert = wc->ring->miss_mb.entries[0].expert_id;
        }
        return Q4_WAVE_VERIFY_COLD_MISS;
    }
    return Q4_WAVE_ERR_INTERNAL;
}

static int q4_dsp_wave_commit(void *user, uint32_t seq_pos, uint32_t n_keep, int32_t next_anchor) {
    (void)next_anchor;
    q4_dsp_wave_ctx_t *wc = (q4_dsp_wave_ctx_t *)user;
    if (!wc || !wc->sess) return Q4_WAVE_ERR_INVALID_ARG;
    q4_engine_ctx_t *eng = &wc->sess->engine;
    int rc = q4_engine_commit_state(eng, n_keep);
    if (rc != Q4_OK) return Q4_WAVE_ERR_INTERNAL;
    /* Keep DFlash2 KV context ring synchronized across consecutive steps in the same wave. */
    if (!eng->dfly2.loaded && n_keep > 0u && n_keep <= Q4_SPEC_WAVE_MAX_K &&
        eng->df_hdr != NULL && eng->state &&
        eng->state->df_taps_vaddr != 0ULL && eng->state->df_kv_ring_vaddr != 0ULL) {
        uint32_t positions[Q4_SPEC_WAVE_MAX_K];
        for (uint32_t i = 0u; i < n_keep; ++i) {
            positions[i] = seq_pos + i;
        }
        int irc = q4_spec_dflash2_ingest_ref(
            eng, (const float *)(uintptr_t)eng->state->df_taps_vaddr,
            positions, n_keep, wc->step_flags);
        if (irc != Q4_OK) return Q4_WAVE_ERR_INTERNAL;
    }
    return Q4_WAVE_OK;
}

static uint64_t q4_dsp_wave_now_us(void *user) {
    (void)user;
    return HAP_perf_get_time_us();
}

static uint64_t q4_dsp_wave_read_pcycles(void *user) {
    (void)user;
    return HAP_perf_get_pcycles();
}

static __attribute__((noinline)) int32_t q4_dsp_exec_spec_wave(
        q4_dsp_session_t *s, q4_ipc_ring_t *ring,
        const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!s || !s->initialized || !s->engine.ready) return Q4_ERR_NOT_INIT;
    if (!cmd || cmd->aux_vaddr == 0ULL || cmd->logits_out_vaddr == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }
    q4_wave_shm_t *shm = (q4_wave_shm_t *)(uintptr_t)cmd->aux_vaddr;
    q4_dcache_invalidate(shm, sizeof(*shm));
    if (shm->ctrl.magic != Q4_SPEC_WAVE_MAGIC ||
        shm->ctrl.version != Q4_SPEC_WAVE_ABI_VERSION ||
        shm->ctrl.opcode != Q4_OP_AUTONOMOUS_SPEC_WAVE) {
        return Q4_ERR_BAD_MAGIC;
    }
    const uint32_t vocab = shm->sample_cfg.vocab_size;
    const uint32_t lm_v  = s->engine.global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
    if (vocab == 0u || (lm_v > 0u && vocab != lm_v) || vocab > 524288u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (s->engine.max_batch_k == 0u) {
        return Q4_ERR_NOT_INIT;
    }

    /* Fail-closed K ceiling: clamp wave verify_k to both s->engine.max_batch_k and caller's
     * logits_out_vaddr row capacity (cmd->batch_k rows or cmd->arg[0] bytes). */
    uint32_t logits_cap_k = s->engine.max_batch_k;
    if (cmd->batch_k > 0u) {
        logits_cap_k = cmd->batch_k;
    } else if (cmd->arg[0] > 0ULL) {
        const uint64_t row_bytes = (uint64_t)vocab * sizeof(float);
        if (cmd->arg[0] < row_bytes) return Q4_ERR_INVALID_ARG;
        const uint64_t cap64 = cmd->arg[0] / row_bytes;
        logits_cap_k = (cap64 > (uint64_t)Q4_SPEC_WAVE_MAX_K)
                     ? Q4_SPEC_WAVE_MAX_K : (uint32_t)cap64;
    }
    uint32_t eff_max_k = Q4_SPEC_WAVE_MAX_K;
    if (s->engine.max_batch_k < eff_max_k) eff_max_k = s->engine.max_batch_k;
    if (logits_cap_k < eff_max_k)          eff_max_k = logits_cap_k;
    if (eff_max_k == 0u) return Q4_ERR_INVALID_ARG;

    float    *p_probs = (float *)memalign(128u, (size_t)vocab * sizeof(float));
    float    *w_vals  = (vocab > 256u) ? (float *)memalign(128u, (size_t)vocab * sizeof(float)) : NULL;
    uint32_t *w_ids   = (vocab > 256u) ? (uint32_t *)memalign(128u, (size_t)vocab * sizeof(uint32_t)) : NULL;
    if (!p_probs || (vocab > 256u && (!w_vals || !w_ids))) {
        free(p_probs);
        free(w_vals);
        free(w_ids);
        return Q4_ERR_INTERNAL;
    }

    q4_wave_scratch_t wscratch;
    memset(&wscratch, 0, sizeof(wscratch));
    wscratch.vocab_cap     = vocab;
    wscratch.target_logits = (float *)(uintptr_t)cmd->logits_out_vaddr;
    wscratch.p_probs_tmp   = p_probs;
    wscratch.work_vals     = w_vals;
    wscratch.work_ids      = w_ids;

    q4_dsp_wave_ctx_t wctx;
    wctx.sess         = s;
    wctx.ring         = ring;
    wctx.orig_cmd     = cmd;
    wctx.step_flags   = cmd->flags & (Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_REF_C_KERNELS |
                                      Q4_STEP_FLAG_NOP_PERTURB | Q4_STEP_FLAG_TAPS_DSP_LOCAL);
    wctx.max_verify_k = eff_max_k;

    q4_spec_wave_ops_t ops;
    memset(&ops, 0, sizeof(ops));
    ops.draft_stage1    = q4_dsp_wave_draft_s1;
    ops.draft_stage2    = q4_dsp_wave_draft_s2;
    ops.verify_trunk    = q4_dsp_wave_verify_trunk;
    ops.commit_rollback = q4_dsp_wave_commit;
    ops.now_us          = q4_dsp_wave_now_us;
    ops.read_pcycles    = q4_dsp_wave_read_pcycles;

    const q4_wave_dspark_cfg_t orig_dcfg = shm->dspark_cfg;
    if (shm->dspark_cfg.max_k == 0u || shm->dspark_cfg.max_k > eff_max_k) {
        shm->dspark_cfg.max_k = eff_max_k;
    }
    if (shm->dspark_cfg.min_k > shm->dspark_cfg.max_k) {
        shm->dspark_cfg.min_k = shm->dspark_cfg.max_k;
    }
    if (eff_max_k <= 8u) {
        shm->dspark_cfg.flags &= ~Q4_DSPARK_FLAG_ENABLE_CASCADE;
    }

    int wrc = q4_spec_wave_execute(shm, &ops, &wctx, &wscratch);
    shm->dspark_cfg = orig_dcfg;
    /* Clean strictly DSP-owned cachelines only (never overwrite Host-owned ctrl.host_preempt,
     * ple_mb.ack_seq, or spsc.read_idx!). q4_spec_wave_execute already cleaned ctrl & entries. */
    q4_dcache_clean(&shm->ple_mb, Q4_SPEC_WAVE_CACHELINE);
    q4_dcache_clean(&shm->spsc.write_idx, Q4_SPEC_WAVE_CACHELINE);
    q4_dcache_clean(&shm->result, sizeof(shm->result));
    free(p_probs);
    free(w_vals);
    free(w_ids);

    if (cpl) {
        cpl->n_out      = shm->result.total_emitted;
        cpl->out_val[0] = (uint64_t)shm->result.exit_reason;
        cpl->out_val[1] = (uint64_t)shm->result.steps_executed;
        cpl->out_val[2] = (uint64_t)shm->result.rtt_saved_count;
        cpl->out_val[3] = (uint64_t)(uint32_t)shm->result.final_anchor_token;
    }
    return (wrc == Q4_WAVE_OK) ? Q4_OK : wrc;
}

/* ---- Atomic command dispatcher for q4_ipc_ring_t (caller holds HVX 128B lock!) ---- */
static void q4_dispatch_cmd(q4_dsp_session_t *s, q4_ipc_ring_t *ring,
                            const q4_cmd_t *cmd, q4_cpl_t *cpl, int have_hvx_lock) {
    memset(cpl, 0, sizeof(*cpl));
    cpl->seq    = cmd->seq;
    cpl->opcode = cmd->opcode;

    uint64_t u0 = HAP_perf_get_time_us();
    uint64_t c0 = HAP_perf_get_pcycles();
    int32_t  st = Q4_OK;
    if (s->initialized && s->engine.ready) {
        __atomic_store_n(&s->engine.scalar_fallbacks, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&s->engine.tile32_scalar_fallbacks, 0u, __ATOMIC_RELAXED);
    }
    /* Decode-only DMA pacing guard (0 overhead when mode==0; hard bypass on prefill/ViT!). */
    if (__builtin_expect(s->dma.pace.mode != Q4_DMA_PACE_MODE_OFF, 0)) {
        uint32_t pace_tok = 0u;
        switch (cmd->opcode) {
            case Q4_OP_FORWARD_TRUNK:
            case Q4_OP_LM_HEAD_ONLY:
            case Q4_OP_MTP_CATCHUP:
            case Q4_OP_DFLY2_DRAFT:
                pace_tok = (cmd->batch_k > 0u) ? cmd->batch_k : Q4_DFLY2_BLOCK_SIZE;
                break;
            case Q4_OP_DFLASH2_DRAFT:
            case Q4_OP_SPEC_COMMIT_AND_DRAFT:
            case Q4_OP_AUTONOMOUS_SPEC_WAVE:
                pace_tok = (cmd->batch_k > 0u) ? cmd->batch_k : 1u;
                break;
            default:
                /* TWO_PASS_PREFILL, TWO_PASS_EPILOGUE, VISION_VIT_ENCODE, etc. => 0 (bypass!) */
                pace_tok = 0u;
                break;
        }
        q4_dma_pace_set_batch(&s->dma.pace, pace_tok);
    }

    switch (cmd->opcode) {
        case Q4_OP_NOP:
            break;
        case Q4_OP_PING:
            cpl->out_val[0] = (uint64_t)q4_get_clk_mhz(s);
            cpl->out_val[1] = (uint64_t)s->vtcm.usable_size;
            cpl->out_val[2] = (uint64_t)s->n_workers;
            cpl->out_val[3] = (uint64_t)s->hmx_available;
            cpl->flags     |= Q4_DSP_CAP_SPEC_COMMIT_DRAFT | Q4_DSP_CAP_TWO_PASS_DENSE |
                              Q4_DSP_CAP_TREE_VERIFY_K8 | Q4_DSP_CAP_TWO_PASS_K2048 |
                              Q4_DSP_CAP_TWO_PASS_GPU_FUSE | Q4_DSP_CAP_PREFETCH_D05 |
                              Q4_DSP_CAP_Q4PC_SLOT | Q4_DSP_CAP_M1_M3_HMX_VERIFY |
                              Q4_DSP_CAP_TWO_PASS_GDN_FULL_STOK |
                              Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK |
                              Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK_MROPE3D |
                              Q4_DSP_CAP_DF2_GRAMMAR_MASK |
                              Q4_DSP_CAP_ASTRA_TREE_K8 |
                              Q4_DSP_CAP_HC_FFN_PREFETCH |
                              Q4_DSP_CAP_DFLY2 |
                              Q4_DSP_CAP_IDLE_DEEP_SLEEP |
                              Q4_DSP_CAP_TREEWY_GDN |
                              Q4_DSP_CAP_SPEC_WAVE_MFD |
                              (s->vtcm.is_v85_12mb ? Q4_DSP_CAP_V85_12MB_VTCM : 0u);
            break;
        case Q4_OP_INIT: {
            if (ring) {
                /* NG-ISA-10 (#71 / #74): invalidate host-populated header, regions, state,
                 * AND miss_mb line 0 (cpu_{x_moe,y_out}_dsp_vaddr) + line 1 once at INIT! */
                q4_dcache_invalidate(ring, Q4_IPC_CACHELINE);
                q4_dcache_invalidate(ring->regions, sizeof(ring->regions));
                q4_dcache_invalidate(&ring->state, sizeof(ring->state));
                q4_dcache_invalidate(&ring->miss_mb, Q4_IPC_CACHELINE);
                q4_dcache_invalidate(&ring->miss_mb.host_ack_seq, Q4_IPC_CACHELINE);
                memcpy(s->regions, ring->regions, sizeof(s->regions));
                memcpy(&s->state, &ring->state, sizeof(s->state));
                if (ring->requested_threads > 0u && ring->requested_threads != s->n_workers) {
                    st = q4_pool_start(s, ring->requested_threads);
                }
            }
            /* Invalidate metadata tables & expert slot table headers in case of PD reuse. */
            if (s->state.rm_header_vaddr) {
                const q4_rm_header_t *rh = (const q4_rm_header_t *)(uintptr_t)s->state.rm_header_vaddr;
                q4_dcache_invalidate(rh, sizeof(*rh));
                if (rh->magic == Q4_MAGIC_RM) {
                    if (s->state.tensor_dir_vaddr && rh->tensor_count > 0ULL && rh->tensor_count <= 65536ULL) {
                        q4_dcache_invalidate((const void *)(uintptr_t)s->state.tensor_dir_vaddr,
                                             (size_t)rh->tensor_count * sizeof(q4_tensor_desc_t));
                    }
                    if (s->state.expert_dir_vaddr && rh->expert_count > 0ULL && rh->expert_count <= 65536ULL) {
                        q4_dcache_invalidate((const void *)(uintptr_t)s->state.expert_dir_vaddr,
                                             (size_t)rh->expert_count * sizeof(q4_expert_desc_t));
                    }
                }
            }
            if (s->state.df_header_vaddr) {
                const q4_dflash2_header_t *dh = (const q4_dflash2_header_t *)(uintptr_t)s->state.df_header_vaddr;
                q4_dcache_invalidate(dh, sizeof(*dh));
                if (dh->magic == Q4_MAGIC_DFLASH2 && s->state.df_tensor_dir_vaddr &&
                    dh->tensor_count > 0ULL && dh->tensor_count <= 4096ULL) {
                    q4_dcache_invalidate((const void *)(uintptr_t)s->state.df_tensor_dir_vaddr,
                                         (size_t)dh->tensor_count * sizeof(q4_tensor_desc_t));
                }
            }
            if (s->state.exp_cache_hdr_vaddr) {
                const q4_exp_cache_hdr_t *ch = (const q4_exp_cache_hdr_t *)(uintptr_t)s->state.exp_cache_hdr_vaddr;
                q4_dcache_invalidate(ch, sizeof(*ch));
                if (ch->magic == 0x43584534u) {
                    const uint64_t lkp_b64 = (uint64_t)ch->n_layers_indexed *
                                             (uint64_t)ch->n_experts_per_layer *
                                             (uint64_t)sizeof(uint32_t);
                    const uint64_t slt_b64 = (uint64_t)ch->max_slots *
                                             (uint64_t)sizeof(q4_exp_slot_t);
                    if (ch->n_layers_indexed <= Q4_MAX_LAYERS_TOTAL &&
                        ch->n_experts_per_layer <= 4096u &&
                        ch->lookup_table_off >= (uint32_t)sizeof(q4_exp_cache_hdr_t) &&
                        lkp_b64 > 0ULL && lkp_b64 <= (64ULL * 1024ULL * 1024ULL)) {
                        q4_dcache_invalidate((const uint8_t *)ch + ch->lookup_table_off, (size_t)lkp_b64);
                    }
                    if (ch->max_slots > 0u && ch->max_slots <= 65536u &&
                        ch->slots_off >= (uint32_t)sizeof(q4_exp_cache_hdr_t) &&
                        slt_b64 > 0ULL && slt_b64 <= (64ULL * 1024ULL * 1024ULL)) {
                        q4_dcache_invalidate((const uint8_t *)ch + ch->slots_off, (size_t)slt_b64);
                    }
                }
            }
            {
                uint64_t lbind_va = q4_state_get_loop_bind_vaddr(&s->state);
                if (lbind_va != 0ULL) {
                    const q4_loop_bind_desc_t *lb = (const q4_loop_bind_desc_t *)(uintptr_t)lbind_va;
                    q4_dcache_invalidate(lb, sizeof(*lb));
                    if (lb->magic == Q4_LOOP_BIND_MAGIC && lb->q4lp_dsp_vaddr != 0ULL &&
                        lb->q4lp_bytes >= Q4_LOOP_HDR_BYTES &&
                        lb->q4lp_bytes <= 128ULL * 1024ULL * 1024ULL) {
                        q4_dcache_invalidate((const void *)(uintptr_t)lb->q4lp_dsp_vaddr,
                                             (size_t)lb->q4lp_bytes);
                    }
                }
            }
            if (st == Q4_OK) {
                uint32_t max_k = (cmd->batch_k > 0u && cmd->batch_k <= Q4_MAX_BATCH_K)
                               ? cmd->batch_k : 8u;
                st = q4_engine_init(&s->engine, s, s->regions, &s->state,
                                    ring ? &ring->miss_mb : NULL, max_k);
                if (st == Q4_OK) s->initialized = 1;
            }
            cpl->out_val[0] = s->vtcm.usable_size;
            cpl->out_val[1] = s->n_workers;
            break;
        }
        case Q4_OP_REGISTER_MEM:
            if (ring && cmd->region_id < Q4_MAX_MEM_REGIONS) {
                q4_dcache_invalidate(&ring->regions[cmd->region_id], sizeof(q4_mem_region_t));
                q4_mem_region_t reg = ring->regions[cmd->region_id];
                if ((reg.flags & Q4_RGN_FLAG_EXT_VA40) && reg.dsp_vaddr == 0ULL &&
                    reg.dmabuf_fd >= 0 && reg.size_bytes > 0ULL) {
                    int32_t  mrc = 0;
                    uint64_t dva = 0ULL, dpa = 0ULL;
                    if (q4_ext_map_fd_va(s, reg.dmabuf_fd, reg.size_bytes, &mrc, &dva, &dpa) == 0) {
                        reg.dsp_vaddr = dva;
                        ring->regions[cmd->region_id].dsp_vaddr = dva;
                        q4_dcache_clean(&ring->regions[cmd->region_id], sizeof(q4_mem_region_t));
                        cpl->out_val[0] = dva;
                        cpl->out_val[1] = dpa;
                    } else {
                        cpl->hw_err_code = mrc;
                        st = Q4_ERR_DMA_FAULT;
                    }
                }
                s->regions[cmd->region_id] = reg;
            } else {
                st = Q4_ERR_INVALID_ARG;
            }
            break;
        case Q4_OP_RESET_STATE:
            if (s->initialized && s->engine.ready) {
                st = q4_engine_reset_state(&s->engine);
            } else {
                s->state.seq_len          = 0u;
                s->state.mtp_seq_len      = 0u;
                s->state.df_ctx_len       = 0u;
                s->state.pending_verify_k = 0u;
                s->state.df_epoch++;
            }
            q4_sync_ring_state(ring, &s->state);
            break;
        case Q4_OP_STATE_SAVE:
            if (s->initialized && s->engine.ready) {
                q4_deltanet_materialize_s_f32(&s->engine, 0x3FFFFFFFu);
                if (s->state.gdn_s_vaddr && s->engine.gdn_s_dma_written) {
                    const size_t el = (s->state.gdn_state_dtype == 1u) ? 2u : 4u;
                    const size_t lb = (size_t)Q4_GDN_HEADS_V * 128u * 128u * el;
                    uint8_t *gb = (uint8_t *)(uintptr_t)s->state.gdn_s_vaddr;
                    for (uint32_t g = 0u; g < Q4_GDN_LAYERS; ++g) {
                        if (s->engine.gdn_s_dma_written & (1u << g)) {
                            q4_dcache_invalidate(gb + (size_t)g * lb, lb);
                        }
                    }
                    s->engine.gdn_s_dma_written = 0u;
                }
            }
            st = q4_deltanet_state_save(&s->state, (void *)(uintptr_t)cmd->aux_vaddr);
            if (st == Q4_OK && cmd->aux_vaddr) {
                q4_dcache_clean((const void *)(uintptr_t)cmd->aux_vaddr, q4_ckpt_total_bytes(&s->state));
            }
            break;
        case Q4_OP_STATE_RESTORE:
            if (cmd->aux_vaddr) {
                q4_dcache_invalidate((const void *)(uintptr_t)cmd->aux_vaddr, q4_ckpt_total_bytes(&s->state));
            }
            st = q4_deltanet_state_restore(&s->state, (const void *)(uintptr_t)cmd->aux_vaddr);
            if (s->initialized && s->engine.ready) {
                s->engine.gdn_s_f16_packed  = 0u;
                s->engine.gdn_s_f16_banned  = 0u;
                s->engine.gdn_s_dma_written = 0u;
                s->engine.gdn_s_l2_dirty    = (1u << Q4_GDN_LAYERS) - 1u;
            }
            q4_sync_ring_state(ring, &s->state);
            break;
        case Q4_OP_FORWARD_TRUNK:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                const uint32_t K = cmd->batch_k;
                const uint32_t n_lay = s->engine.rm_hdr ? s->engine.rm_hdr->n_layers : Q4_TRUNK_LAYERS;
                const int is_range   = (cmd->flags & Q4_STEP_FLAG_LAYER_RANGE) ? 1 : 0;
                const uint32_t sl    = is_range ? (uint32_t)cmd->start_layer : 0u;
                const uint32_t el    = is_range
                                     ? ((cmd->end_layer == 0u) ? n_lay : (uint32_t)cmd->end_layer)
                                     : n_lay;
                const int is_first_slice = (sl == 0u);
                const int is_final_slice = (el >= n_lay) &&
                                           !((cmd->flags & Q4_STEP_FLAG_STOP_AFTER_LAYER) &&
                                             cmd->layer_id + 1u < n_lay);
                const int has_ple_layer  = (sl <= Q4_PLE_LAYER_ID && Q4_PLE_LAYER_ID < el);
                if (K > 0u && K <= s->engine.max_batch_k) {
                    if (is_first_slice && cmd->tokens_vaddr) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->tokens_vaddr,
                                             (size_t)K * sizeof(uint32_t));
                    }
                    if (is_first_slice &&
                        (cmd->flags & (Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE)) &&
                        cmd->embd_in_vaddr) {
                        const int is_16 = ((cmd->arg[7] & 1ULL) != 0ULL) ||
                                          (((cmd->flags & Q4_STEP_FLAG_EMBD_OVERRIDE) != 0u) &&
                                           ((cmd->arg[7] & 4ULL) != 0ULL));
                        size_t el_b = is_16 ? sizeof(uint16_t) : sizeof(float);
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->embd_in_vaddr,
                                             (size_t)K * Q4_HIDDEN_SIZE * el_b);
                    }
                    if (!is_first_slice && (cmd->flags & Q4_STEP_FLAG_RESIDUAL_IN) && cmd->embd_in_vaddr) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->embd_in_vaddr,
                                             (size_t)K * 8192u * sizeof(float));
                    }
                    if (has_ple_layer && (cmd->flags & Q4_STEP_FLAG_HAS_PLE_EMB)) {
                        uint64_t pva = cmd->ple_emb_vaddr ? cmd->ple_emb_vaddr : s->state.ple_emb_in_vaddr;
                        if (pva) {
                            size_t el_b = (cmd->arg[7] & 2ULL) ? sizeof(uint16_t) : sizeof(float);
                            q4_dcache_invalidate((const void *)(uintptr_t)pva,
                                                 (size_t)K * Q4_HIDDEN_SIZE * el_b);
                        }
                    }
                    if ((cmd->mrope_mode || (cmd->flags & Q4_STEP_FLAG_MROPE_3D)) && cmd->pos_3d_vaddr) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->pos_3d_vaddr,
                                             (size_t)K * 3u * sizeof(int32_t));
                    }
                }
                if (cmd->dump_vaddr && cmd->debug_point) {
                    s->engine.dbg.point    = cmd->debug_point;
                    s->engine.dbg.layer_id = cmd->layer_id;
                    s->engine.dbg.buf      = (uint8_t *)(uintptr_t)cmd->dump_vaddr;
                    s->engine.dbg.cap      = cmd->dump_max_bytes;
                    s->engine.dbg.written  = 0u;
                    s->engine.dbg.captured = 0;
                }
                st = q4_engine_forward_trunk(&s->engine, cmd, cpl);
                if (s->engine.dbg.captured) {
                    if (s->engine.dbg.buf && s->engine.dbg.written > 0u) {
                        q4_dcache_clean(s->engine.dbg.buf, s->engine.dbg.written);
                    }
                    cpl->out_val[0] = s->engine.dbg.written;
                }
                s->engine.dbg.buf = NULL;
                if (st == Q4_OK && K > 0u && K <= s->engine.max_batch_k) {
                    if ((cmd->flags & Q4_STEP_FLAG_CAPTURE_TAPS) &&
                        !(cmd->flags & Q4_STEP_FLAG_TAPS_DSP_LOCAL) &&
                        s->state.df_taps_vaddr &&
                        (is_final_slice || (sl <= 36u && el > 19u))) {
                        q4_dcache_clean((const void *)(uintptr_t)s->state.df_taps_vaddr,
                                        (size_t)K * 10240u * sizeof(float));
                    }
                    if (is_final_slice && (cmd->flags & Q4_STEP_FLAG_SAVE_R_TRUNK) &&
                        s->state.r_trunk_save_vaddr) {
                        q4_dcache_clean((const void *)(uintptr_t)s->state.r_trunk_save_vaddr,
                                        (size_t)K * 8192u * sizeof(float));
                    }
                    if (!is_final_slice && (cmd->flags & Q4_STEP_FLAG_RESIDUAL_OUT) && cmd->hidden_out_vaddr) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->hidden_out_vaddr,
                                        (size_t)K * 8192u * sizeof(float));
                    }
                    if (is_final_slice && cmd->hidden_out_vaddr) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->hidden_out_vaddr,
                                        (size_t)K * Q4_HIDDEN_SIZE * sizeof(float));
                    }
                    if (is_final_slice && (cmd->flags & Q4_STEP_FLAG_COMPUTE_LOGITS) &&
                        !(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD)) {
                        const uint32_t out_rows = (cmd->flags & Q4_STEP_FLAG_ALL_LOGITS) ? K : 1u;
                        const uint32_t V = s->engine.global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
                        const q4_tensor_view_t *w2v = &s->engine.global_t[Q4_TID_LM_HEAD_2BIT];
                        const int w2_greedy_skip_logits = (
                            (cmd->flags & Q4_STEP_FLAG_GREEDY_ARGMAX) &&
                            !(cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                            !s->engine.dbg.on_tensor && !s->engine.dbg.buf &&
                            w2v->data != NULL && w2v->qtype == Q4_QT_HVX_W2_LMHEAD &&
                            w2v->layout_mode == Q4_LAYOUT_HVX_TILE128_W2 &&
                            w2v->n_rows == V && (V & 127u) == 0u) ? 1 : 0;
                        if (cmd->logits_out_vaddr && V > 0u && !w2_greedy_skip_logits) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->logits_out_vaddr,
                                            (size_t)out_rows * V * sizeof(float));
                        }
                        if (cmd->out_tokens_vaddr) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->out_tokens_vaddr,
                                            (size_t)out_rows * sizeof(uint32_t));
                        }
                        if (cmd->flags & Q4_STEP_FLAG_TOP16_LOGITS) {
                            if (cmd->top16_ids_vaddr) {
                                q4_dcache_clean((const void *)(uintptr_t)cmd->top16_ids_vaddr,
                                                (size_t)out_rows * 16u * sizeof(uint32_t));
                            }
                            if (cmd->top16_vals_vaddr) {
                                q4_dcache_clean((const void *)(uintptr_t)cmd->top16_vals_vaddr,
                                                (size_t)out_rows * 16u * sizeof(float));
                            }
                        }
                    }
                }
                q4_sync_ring_state(ring, &s->state);
            }
            break;
        case Q4_OP_COMMIT_STATE:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else if (cmd->flags & Q4_STEP_FLAG_TREE_VERIFY) {
                uint8_t wp[8];
                st = q4_tree_validate_win_path(&s->engine, cmd->n_keep, cmd->arg[0], wp);
                if (st == Q4_OK) {
                    const uint32_t inv_k = s->engine.shadow.batch_k;
                    const uint8_t  had_taps = s->engine.shadow.captured_taps;
                    const uint8_t  had_rsav = s->engine.shadow.saved_r_trunk;
                    if (!(cmd->flags & Q4_STEP_FLAG_TAPS_DSP_LOCAL) &&
                        had_taps && inv_k > 0u && inv_k <= Q4_MAX_BATCH_K &&
                        s->state.df_taps_vaddr != 0ULL) {
                        q4_dcache_invalidate((const void *)(uintptr_t)s->state.df_taps_vaddr,
                                             (size_t)inv_k * 10240u * sizeof(float));
                    }
                    st = q4_engine_commit_state_ex(&s->engine, cmd->n_keep, wp);
                    if (st == Q4_OK) {
                        if (!(cmd->flags & Q4_STEP_FLAG_TAPS_DSP_LOCAL) &&
                            had_taps && cmd->n_keep > 0u && s->state.df_taps_vaddr != 0ULL) {
                            q4_dcache_clean((const void *)(uintptr_t)s->state.df_taps_vaddr,
                                            (size_t)cmd->n_keep * 10240u * sizeof(float));
                        }
                        if (had_rsav && cmd->n_keep > 0u && s->state.r_trunk_save_vaddr != 0ULL) {
                            q4_dcache_clean((const void *)(uintptr_t)s->state.r_trunk_save_vaddr,
                                            (size_t)cmd->n_keep * 8192u * sizeof(float));
                        }
                    }
                }
            } else {
                st = q4_engine_commit_state(&s->engine, cmd->n_keep);
            }
            q4_sync_ring_state(ring, &s->state);
            break;
        case Q4_OP_LM_HEAD_ONLY:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                uint32_t nr = cmd->batch_k ? cmd->batch_k : 1u;
                if (cmd->hidden_out_vaddr) {
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->hidden_out_vaddr,
                                         (size_t)nr * Q4_HIDDEN_SIZE * sizeof(float));
                }
                const float *xf = cmd->hidden_out_vaddr
                                ? (const float *)(uintptr_t)cmd->hidden_out_vaddr
                                : s->engine.buf_mixed;
                uint32_t am_stk[Q4_MAX_BATCH_K];
                float    am_vals[8];
                uint32_t *am_ptr = cmd->out_tokens_vaddr
                                 ? (uint32_t *)(uintptr_t)cmd->out_tokens_vaddr
                                 : (((cmd->flags & Q4_STEP_FLAG_GREEDY_ARGMAX) && nr <= Q4_MAX_BATCH_K) ? am_stk : NULL);
                float    *am_vp  = (am_ptr && nr <= 8u) ? am_vals : NULL;
                st = q4_engine_lm_head_ex2(
                    &s->engine, xf, nr, cmd->flags,
                    cmd->logits_out_vaddr ? (float *)(uintptr_t)cmd->logits_out_vaddr : NULL,
                    am_ptr, am_vp,
                    cmd->top16_ids_vaddr  ? (uint32_t *)(uintptr_t)cmd->top16_ids_vaddr : NULL,
                    cmd->top16_vals_vaddr ? (float *)(uintptr_t)cmd->top16_vals_vaddr : NULL,
                    &cpl->prof, 0);
                if (st == Q4_OK) {
                    if (am_ptr) {
                        cpl->n_out      = nr;
                        cpl->out_val[3] = am_ptr[nr - 1u];
                        if ((cmd->flags & Q4_STEP_FLAG_GREEDY_ARGMAX) && nr <= 8u) {
                            cpl->flags |= Q4_CPL_FLAG_GREEDY_INLINE;
                            for (uint32_t r = 0u; r < nr; r++) {
                                cpl->greedy_toks[r]     = am_ptr[r];
                                cpl->greedy_top1_f16[r] = q4_f32_to_f16_bits(am_vals[r]);
                            }
                        }
                    }
                    const uint32_t V = s->engine.global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
                    const q4_tensor_view_t *w2v = &s->engine.global_t[Q4_TID_LM_HEAD_2BIT];
                    const int w2_greedy_skip_logits = (
                        (cmd->flags & Q4_STEP_FLAG_GREEDY_ARGMAX) &&
                        !(cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                        !s->engine.dbg.on_tensor && !s->engine.dbg.buf &&
                        am_ptr != NULL &&
                        w2v->data != NULL && w2v->qtype == Q4_QT_HVX_W2_LMHEAD &&
                        w2v->layout_mode == Q4_LAYOUT_HVX_TILE128_W2 &&
                        w2v->n_rows == V && (V & 127u) == 0u) ? 1 : 0;
                    if (cmd->logits_out_vaddr && V > 0u && !w2_greedy_skip_logits) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->logits_out_vaddr,
                                        (size_t)nr * V * sizeof(float));
                    }
                    if (cmd->out_tokens_vaddr) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->out_tokens_vaddr,
                                        (size_t)nr * sizeof(uint32_t));
                    }
                    if (cmd->top16_ids_vaddr) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->top16_ids_vaddr,
                                        (size_t)nr * 16u * sizeof(uint32_t));
                    }
                    if (cmd->top16_vals_vaddr) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->top16_vals_vaddr,
                                        (size_t)nr * 16u * sizeof(float));
                    }
                }
                cpl->n_out = nr;
            }
            break;
        case Q4_OP_SYNC_STATE:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                const uint32_t dir = (uint32_t)cmd->arg[0];
                void *aux_ptr      = cmd->aux_vaddr ? (void *)(uintptr_t)cmd->aux_vaddr : NULL;
                const size_t aux_c = (size_t)cmd->arg[1];
                uint32_t aux_w     = 0u;
                if (dir == 1u && ring) {
                    q4_dcache_invalidate(&ring->state, sizeof(ring->state));
                    s->state.seq_len     = ring->state.seq_len;
                    s->state.mtp_seq_len = ring->state.mtp_seq_len;
                    s->state.df_ctx_len  = ring->state.df_ctx_len;
                    s->state.df_epoch    = ring->state.df_epoch;
                    if (ring->state.df_ring_tag_vaddr != 0ULL) {
                        s->state.df_ring_tag_vaddr = ring->state.df_ring_tag_vaddr;
                    }
                }
                st = q4_engine_sync_state(&s->engine, dir, aux_ptr, aux_c, &aux_w);
                if (st == Q4_OK) {
                    cpl->out_val[0] = (uint64_t)aux_w;
                }
                q4_sync_ring_state(ring, &s->state);
            }
            break;
        case Q4_OP_Q4PC_SLOT_OP:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                st = q4_engine_q4pc_slot_op(&s->engine, cmd, cpl);
                q4_sync_ring_state(ring, &s->state);
            }
            break;
        case Q4_OP_TWO_PASS_PASS_A:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                const uint32_t sk = cmd->batch_k;
                const uint32_t l  = cmd->layer_id;
                const uint32_t n_lay = s->engine.rm_hdr ? s->engine.rm_hdr->n_layers : Q4_TRUNK_LAYERS;
                const uint32_t hdr_tk = (s->engine.rm_hdr && s->engine.rm_hdr->n_experts_used > 0u)
                                      ? s->engine.rm_hdr->n_experts_used : Q4_TOP_K_EXPERTS;
                const uint32_t top_k  = cmd->moe_top_k ? (uint32_t)cmd->moe_top_k : hdr_tk;
                const int is_dense_batched = (cmd->flags & Q4_STEP_FLAG_DENSE_BATCHED) ? 1 : 0;
                const uint64_t qmask_pa = s->engine.rm_hdr ? s->engine.rm_hdr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;
                const int is_qsa_pa = (l < n_lay && q4_layer_is_qsa(qmask_pa, l)) ? 1 : 0;
                const int is_mr_pa  = (cmd->mrope_mode || (cmd->flags & Q4_STEP_FLAG_MROPE_3D)) ? 1 : 0;
                const uint32_t max_sk_pa = (is_dense_batched &&
                                            (!is_qsa_pa || !is_mr_pa || cmd->pos_3d_vaddr != 0ULL))
                                         ? Q4_TWO_PASS_MAX_STOK : s->engine.max_batch_k;
                if (sk > 0u && sk <= max_sk_pa && l < n_lay) {
                    if (!is_dense_batched && l == 0u && cmd->arg[0]) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->arg[0],
                                             (size_t)sk * 8192u * sizeof(float));
                    }
                    if (!is_dense_batched && l == Q4_PLE_LAYER_ID && (cmd->flags & Q4_STEP_FLAG_HAS_PLE_EMB)) {
                        uint64_t pva = cmd->ple_emb_vaddr ? cmd->ple_emb_vaddr : s->state.ple_emb_in_vaddr;
                        if (pva) {
                            size_t el_b = (cmd->arg[7] & 2ULL) ? sizeof(uint16_t) : sizeof(float);
                            q4_dcache_invalidate((const void *)(uintptr_t)pva,
                                                 (size_t)sk * Q4_HIDDEN_SIZE * el_b);
                        }
                    }
                    if (is_qsa_pa && is_mr_pa && cmd->pos_3d_vaddr) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->pos_3d_vaddr,
                                             (size_t)sk * 3u * sizeof(int32_t));
                    }
                }
                st = q4_engine_two_pass_pass_a(&s->engine, cmd, cpl);
                if (!is_dense_batched && st == Q4_OK && sk > 0u && sk <= s->engine.max_batch_k &&
                    top_k <= Q4_MOE_MAX_TOP_K) {
                    if ((cmd->accel_mask & Q4_ACCEL_GPU_PREFILL_MOE) && cmd->arg[1]) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->arg[1],
                                        (size_t)sk * Q4_HIDDEN_SIZE * sizeof(float));
                    }
                    if (cmd->arg[2]) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->arg[2],
                                        (size_t)sk * top_k * sizeof(uint16_t));
                    }
                    if (cmd->arg[3]) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->arg[3],
                                        (size_t)sk * top_k * sizeof(float));
                    }
                    if ((cmd->flags & Q4_STEP_FLAG_CAPTURE_TAPS) &&
                        !(cmd->flags & Q4_STEP_FLAG_TAPS_DSP_LOCAL)) {
                        uint64_t tva = cmd->aux_vaddr ? cmd->aux_vaddr : s->state.df_taps_vaddr;
                        if (tva) {
                            uint32_t tl[Q4_DF_NUM_TAPS] = { 19u, 23u, 27u, 31u, 35u };
                            uint32_t ts = Q4_DF_TAP_BLOCK_INPUT;
                            if (s->engine.df_hdr && s->engine.df_hdr->n_target_layers == Q4_DF_NUM_TAPS) {
                                for (uint32_t i = 0u; i < Q4_DF_NUM_TAPS; ++i) tl[i] = s->engine.df_hdr->target_layer_ids[i];
                                ts = s->engine.df_hdr->tap_style;
                            }
                            if (ts == Q4_DF_TAP_BLOCK_INPUT) {
                                for (uint32_t ti = 0u; ti < Q4_DF_NUM_TAPS; ++ti) {
                                    if (l == tl[ti] + 1u) {
                                        q4_dcache_clean((const void *)(uintptr_t)tva,
                                                        (size_t)sk * 10240u * sizeof(float));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            break;
        case Q4_OP_TWO_PASS_DENSE_PRE:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                const uint32_t s_tok = cmd->batch_k;
                const uint32_t l     = cmd->layer_id;
                const uint32_t n_lay = s->engine.rm_hdr ? s->engine.rm_hdr->n_layers : Q4_TRUNK_LAYERS;
                if (s_tok > 0u && s_tok <= Q4_TWO_PASS_MAX_STOK && l < n_lay) {
                    if (l == 0u && cmd->arg[0]) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->arg[0],
                                             (size_t)s_tok * 8192u * sizeof(float));
                    }
                    if (l == Q4_PLE_LAYER_ID && (cmd->flags & Q4_STEP_FLAG_HAS_PLE_EMB)) {
                        uint64_t pva = cmd->ple_emb_vaddr ? cmd->ple_emb_vaddr : s->state.ple_emb_in_vaddr;
                        if (pva) {
                            size_t el_b = (cmd->arg[7] & 2ULL) ? sizeof(uint16_t) : sizeof(float);
                            q4_dcache_invalidate((const void *)(uintptr_t)pva,
                                                 (size_t)s_tok * Q4_HIDDEN_SIZE * el_b);
                        }
                    }
                }
                st = q4_engine_two_pass_dense_pre(&s->engine, cmd, cpl);
                if (st == Q4_OK && s_tok > 0u && s_tok <= Q4_TWO_PASS_MAX_STOK &&
                    (cmd->flags & Q4_STEP_FLAG_CAPTURE_TAPS) &&
                    !(cmd->flags & Q4_STEP_FLAG_TAPS_DSP_LOCAL)) {
                    uint64_t tva = cmd->aux_vaddr ? cmd->aux_vaddr : s->state.df_taps_vaddr;
                    if (tva) {
                        uint32_t tl[Q4_DF_NUM_TAPS] = { 19u, 23u, 27u, 31u, 35u };
                        uint32_t ts = Q4_DF_TAP_BLOCK_INPUT;
                        if (s->engine.df_hdr && s->engine.df_hdr->n_target_layers == Q4_DF_NUM_TAPS) {
                            for (uint32_t i = 0u; i < Q4_DF_NUM_TAPS; ++i) tl[i] = s->engine.df_hdr->target_layer_ids[i];
                            ts = s->engine.df_hdr->tap_style;
                        }
                        if (ts == Q4_DF_TAP_BLOCK_INPUT) {
                            for (uint32_t ti = 0u; ti < Q4_DF_NUM_TAPS; ++ti) {
                                if (l == tl[ti] + 1u) {
                                    q4_dcache_clean((const void *)(uintptr_t)tva,
                                                    (size_t)s_tok * 10240u * sizeof(float));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            break;
        case Q4_OP_TWO_PASS_DENSE_POST:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                const uint32_t s_tok  = cmd->batch_k;
                const uint32_t hdr_tk = (s->engine.rm_hdr && s->engine.rm_hdr->n_experts_used > 0u)
                                      ? s->engine.rm_hdr->n_experts_used : Q4_TOP_K_EXPERTS;
                const uint32_t top_k  = cmd->moe_top_k ? (uint32_t)cmd->moe_top_k : hdr_tk;
                st = q4_engine_two_pass_dense_post(&s->engine, cmd, cpl);
                if (st == Q4_OK && s_tok > 0u && s_tok <= Q4_TWO_PASS_MAX_STOK && top_k <= Q4_MOE_MAX_TOP_K) {
                    if (cmd->accel_mask & Q4_ACCEL_GPU_PREFILL_MOE) {
                        if (cmd->arg[3]) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->arg[3],
                                            (size_t)s_tok * Q4_HIDDEN_SIZE * sizeof(float));
                        }
                        if (cmd->arg[1]) {
                            q4_dcache_invalidate((const void *)(uintptr_t)cmd->arg[1],
                                                 (size_t)s_tok * Q4_HIDDEN_SIZE * sizeof(float));
                        }
                    }
                    if (cmd->arg[5]) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->arg[5],
                                        (size_t)s_tok * top_k * sizeof(uint16_t));
                    }
                    if (cmd->arg[6]) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->arg[6],
                                        (size_t)s_tok * top_k * sizeof(float));
                    }
                }
            }
            break;
        case Q4_OP_TWO_PASS_PASS_B:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                const uint32_t s_tok = cmd->batch_k;
                const uint32_t n_exp = s->engine.rm_hdr ? s->engine.rm_hdr->n_experts : Q4_NUM_EXPERTS;
                if (s_tok > 0u && s_tok <= Q4_TWO_PASS_MAX_STOK && n_exp > 0u && n_exp <= Q4_NUM_EXPERTS &&
                    cmd->arg[2] && cmd->arg[3] && cmd->arg[4]) {
                    const uint32_t *csr_off = (const uint32_t *)(uintptr_t)cmd->arg[2];
                    q4_dcache_invalidate(csr_off, (size_t)(n_exp + 1u) * sizeof(uint32_t));
                    const uint32_t total_pairs = csr_off[n_exp];
                    if (total_pairs > 0u && total_pairs <= s_tok * Q4_MOE_MAX_TOP_K) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->arg[3],
                                             (size_t)total_pairs * sizeof(uint16_t));
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->arg[4],
                                             (size_t)total_pairs * sizeof(float));
                    }
                }
                st = q4_engine_two_pass_pass_b(&s->engine, cmd, cpl);
            }
            break;
        case Q4_OP_TWO_PASS_EPILOGUE:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                const uint32_t s_tok = cmd->batch_k;
                const uint32_t l     = cmd->layer_id;
                const uint32_t n_lay = s->engine.rm_hdr ? s->engine.rm_hdr->n_layers : Q4_TRUNK_LAYERS;
                if (s_tok > 0u && s_tok <= Q4_TWO_PASS_MAX_STOK && cmd->arg[3] != 0ULL) {
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->arg[3],
                                         (size_t)s_tok * Q4_HIDDEN_SIZE * sizeof(float));
                }
                st = q4_engine_two_pass_epilogue(&s->engine, cmd, cpl);
                if (st == Q4_OK && s_tok > 0u && s_tok <= Q4_TWO_PASS_MAX_STOK) {
                    if ((cmd->flags & Q4_STEP_FLAG_CAPTURE_TAPS) &&
                        !(cmd->flags & Q4_STEP_FLAG_TAPS_DSP_LOCAL)) {
                        uint64_t tva = cmd->aux_vaddr ? cmd->aux_vaddr : s->state.df_taps_vaddr;
                        if (tva) {
                            uint32_t tl[Q4_DF_NUM_TAPS] = { 19u, 23u, 27u, 31u, 35u };
                            uint32_t ts = Q4_DF_TAP_BLOCK_INPUT;
                            if (s->engine.df_hdr && s->engine.df_hdr->n_target_layers == Q4_DF_NUM_TAPS) {
                                for (uint32_t i = 0u; i < Q4_DF_NUM_TAPS; ++i) tl[i] = s->engine.df_hdr->target_layer_ids[i];
                                ts = s->engine.df_hdr->tap_style;
                            }
                            if (ts == Q4_DF_TAP_BLOCK_OUTPUT) {
                                for (uint32_t ti = 0u; ti < Q4_DF_NUM_TAPS; ++ti) {
                                    if (l == tl[ti]) {
                                        q4_dcache_clean((const void *)(uintptr_t)tva,
                                                        (size_t)s_tok * 10240u * sizeof(float));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (l + 1u == n_lay) {
                        if (cmd->arg[0]) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->arg[0],
                                            (size_t)s_tok * 8192u * sizeof(float));
                        }
                        if ((cmd->flags & Q4_STEP_FLAG_SAVE_R_TRUNK) && s->state.r_trunk_save_vaddr) {
                            q4_dcache_clean((const void *)(uintptr_t)s->state.r_trunk_save_vaddr,
                                            8192u * sizeof(float));
                        }
                        const uint32_t out_rows = (cmd->flags & Q4_STEP_FLAG_ALL_LOGITS) ? s_tok : 1u;
                        if (cmd->hidden_out_vaddr) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->hidden_out_vaddr,
                                            (size_t)out_rows * Q4_HIDDEN_SIZE * sizeof(float));
                        }
                        if ((cmd->flags & Q4_STEP_FLAG_COMPUTE_LOGITS) &&
                            !(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD)) {
                            const uint32_t V = s->engine.global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
                            if (cmd->logits_out_vaddr && V > 0u) {
                                q4_dcache_clean((const void *)(uintptr_t)cmd->logits_out_vaddr,
                                                (size_t)out_rows * V * sizeof(float));
                            }
                            if (cmd->out_tokens_vaddr) {
                                q4_dcache_clean((const void *)(uintptr_t)cmd->out_tokens_vaddr,
                                                (size_t)out_rows * sizeof(uint32_t));
                            }
                            if (cmd->flags & Q4_STEP_FLAG_TOP16_LOGITS) {
                                if (cmd->top16_ids_vaddr) {
                                    q4_dcache_clean((const void *)(uintptr_t)cmd->top16_ids_vaddr,
                                                    (size_t)out_rows * 16u * sizeof(uint32_t));
                                }
                                if (cmd->top16_vals_vaddr) {
                                    q4_dcache_clean((const void *)(uintptr_t)cmd->top16_vals_vaddr,
                                                    (size_t)out_rows * 16u * sizeof(float));
                                }
                            }
                        }
                        q4_sync_ring_state(ring, &s->state);
                    }
                }
            }
            break;
        case Q4_OP_SPEC_COMMIT_AND_DRAFT:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                if (!(cmd->flags & Q4_STEP_FLAG_TAPS_DSP_LOCAL) &&
                    cmd->n_keep > 0u && cmd->n_keep <= Q4_MAX_BATCH_K &&
                    s->state.df_taps_vaddr != 0ULL) {
                    const uint32_t inv_k = (cmd->flags & Q4_STEP_FLAG_TREE_VERIFY)
                                         ? s->engine.shadow.batch_k : cmd->n_keep;
                    if (inv_k > 0u && inv_k <= Q4_MAX_BATCH_K) {
                        q4_dcache_invalidate((const void *)(uintptr_t)s->state.df_taps_vaddr,
                                             (size_t)inv_k * 10240u * sizeof(float));
                    }
                }
                if (cmd->draft_steps > 0u && cmd->draft_steps <= Q4_DF_MAX_DRAFT) {
                    const size_t el = (cmd->arg[7] & 1ULL) ? sizeof(uint16_t) : sizeof(float);
                    const uint8_t want_mode = (cmd->arg[7] & 1ULL) ? 2u : 1u;
                    if (cmd->embd_in_vaddr != 0ULL) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->embd_in_vaddr,
                                             (size_t)Q4_HIDDEN_SIZE * el);
                    }
                    if (cmd->arg[1] != 0ULL &&
                        (s->engine.df_mask_embd_valid != want_mode ||
                         s->engine.df_mask_embd_va != cmd->arg[1])) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->arg[1],
                                             (size_t)Q4_HIDDEN_SIZE * el);
                    }
                    if (cmd->grammar_mask_vaddr != 0ULL) {
                        const uint32_t Vg = s->engine.global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
                        if (Vg > 0u) {
                            q4_dcache_invalidate((const void *)(uintptr_t)cmd->grammar_mask_vaddr,
                                                 (size_t)Q4_GRAMMAR_MASK_BYTES(Vg));
                        }
                    }
                    if (((cmd->arg[7] & Q4_DF2_ARG7_ASTRA_TREE_K8) != 0ULL) &&
                        !(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) &&
                        cmd->aux_vaddr != 0ULL) {
                        /* Preserve host-written hdr fields & verified_tokens before DSP updates hdr/draft slots */
                        q4_dcache_invalidate((const uint8_t *)(uintptr_t)cmd->aux_vaddr, 128u);
                        q4_dcache_invalidate((const uint8_t *)(uintptr_t)cmd->aux_vaddr + 384u, 128u);
                    }
                }
                st = q4_engine_spec_commit_and_draft(&s->engine, cmd, cpl);
                if (s->engine.dbg.captured && s->engine.dbg.buf && s->engine.dbg.written > 0u) {
                    q4_dcache_clean(s->engine.dbg.buf, s->engine.dbg.written);
                    s->engine.dbg.buf = NULL;
                }
                if (st == Q4_OK && (cpl->flags & Q4_CPL_FLAG_ASTRA_TREE) && cmd->aux_vaddr != 0ULL) {
                    q4_dcache_clean((const uint8_t *)(uintptr_t)cmd->aux_vaddr, 256u);
                    q4_dcache_clean((const uint8_t *)(uintptr_t)cmd->aux_vaddr + 384u, 128u);
                }
                if (st == Q4_OK && cpl->n_out > 0u) {
                    const uint32_t nd = cpl->n_out;
                    const uint32_t V  = s->engine.global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
                    if ((cpl->flags & Q4_CPL_FLAG_DRAFT_TOP2) && cmd->aux_vaddr != 0ULL) {
                        q4_dcache_clean((const uint8_t *)(uintptr_t)cmd->aux_vaddr + 384u, 128u);
                    }
                    if (cmd->hidden_out_vaddr != 0ULL) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->hidden_out_vaddr,
                                        (size_t)Q4_DF_BLOCK_SIZE * Q4_HIDDEN_SIZE * sizeof(float));
                    }
                    if (!(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD)) {
                        if (cmd->logits_out_vaddr != 0ULL && V > 0u) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->logits_out_vaddr,
                                            (size_t)nd * V * sizeof(float));
                        }
                        if (cmd->out_tokens_vaddr != 0ULL) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->out_tokens_vaddr,
                                            (size_t)nd * sizeof(uint32_t));
                        }
                        if (cmd->top16_vals_vaddr != 0ULL) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->top16_vals_vaddr,
                                            (size_t)nd * sizeof(float));
                        }
                    }
                }
            }
            q4_sync_ring_state(ring, &s->state);
            break;
        case Q4_OP_MTP_CATCHUP:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                const uint32_t K = cmd->batch_k;
                if (K > 0u) {
                    if (cmd->tokens_vaddr) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->tokens_vaddr,
                                             (size_t)K * sizeof(uint32_t));
                    }
                    if ((cmd->flags & (Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE)) &&
                        cmd->embd_in_vaddr) {
                        const int is_16 = ((cmd->arg[7] & 1ULL) != 0ULL) ||
                                          (((cmd->flags & Q4_STEP_FLAG_EMBD_OVERRIDE) != 0u) &&
                                           ((cmd->arg[7] & 4ULL) != 0ULL));
                        size_t el = is_16 ? sizeof(uint16_t) : sizeof(float);
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->embd_in_vaddr,
                                             (size_t)K * Q4_HIDDEN_SIZE * el);
                    }
                    if ((cmd->mrope_mode || (cmd->flags & Q4_STEP_FLAG_MROPE_3D)) && cmd->pos_3d_vaddr) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->pos_3d_vaddr,
                                             (size_t)K * 3u * sizeof(int32_t));
                    }
                    if (cmd->aux_vaddr) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->aux_vaddr,
                                             (size_t)K * 8192u * sizeof(float));
                    }
                }
                st = q4_spec_mtp_catchup(&s->engine, cmd, cpl);
            }
            q4_sync_ring_state(ring, &s->state);
            break;
        case Q4_OP_MTP_DRAFT:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                if ((cmd->flags & (Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE)) &&
                    cmd->embd_in_vaddr) {
                    const int is_16 = ((cmd->arg[7] & 1ULL) != 0ULL) ||
                                      (((cmd->flags & Q4_STEP_FLAG_EMBD_OVERRIDE) != 0u) &&
                                       ((cmd->arg[7] & 4ULL) != 0ULL));
                    size_t el = is_16 ? sizeof(uint16_t) : sizeof(float);
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->embd_in_vaddr,
                                         (size_t)Q4_HIDDEN_SIZE * el);
                }
                if ((cmd->mrope_mode || (cmd->flags & Q4_STEP_FLAG_MROPE_3D)) && cmd->pos_3d_vaddr) {
                    uint32_t dsteps = cmd->draft_steps ? cmd->draft_steps : 1u;
                    if (dsteps > 8u) dsteps = 8u;
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->pos_3d_vaddr,
                                         (size_t)dsteps * 3u * sizeof(int32_t));
                }
                if (cmd->aux_vaddr && cmd->aux_vaddr != 0xFFFFFFFFULL) {
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->aux_vaddr,
                                         8192u * sizeof(float));
                }
                st = q4_spec_mtp_draft(&s->engine, cmd, cpl);
                if (st == Q4_OK) {
                    uint32_t steps = cmd->draft_steps ? cmd->draft_steps : 1u;
                    if (steps > 8u) steps = 8u;
                    const uint32_t V = s->engine.global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
                    if (cmd->hidden_out_vaddr) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->hidden_out_vaddr,
                                        (size_t)steps * Q4_HIDDEN_SIZE * sizeof(float));
                    }
                    if (!(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD)) {
                        if (cmd->logits_out_vaddr && V > 0u) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->logits_out_vaddr,
                                            (size_t)steps * V * sizeof(float));
                        }
                        if (cmd->out_tokens_vaddr) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->out_tokens_vaddr,
                                            (size_t)steps * sizeof(uint32_t));
                        }
                    }
                }
            }
            q4_sync_ring_state(ring, &s->state);
            break;
        case Q4_OP_DFLASH2_CONTEXT:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                if (cmd->batch_k > 0u && cmd->batch_k <= Q4_MAX_BATCH_K &&
                    cmd->aux_vaddr && !(cmd->flags & Q4_STEP_FLAG_TAPS_DSP_LOCAL)) {
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->aux_vaddr,
                                         (size_t)cmd->batch_k * 10240u * sizeof(float));
                }
                st = q4_spec_dflash2_context(&s->engine, cmd, cpl);
            }
            q4_sync_ring_state(ring, &s->state);
            break;
        case Q4_OP_DFLASH2_DRAFT:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                const int want_astra = (!(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) &&
                                        ((cmd->arg[7] & Q4_DF2_ARG7_ASTRA_TREE_K8) != 0ULL));
                const int want_top2 = (!(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) &&
                                       !want_astra &&
                                       (cmd->flags & Q4_STEP_FLAG_TOP16_LOGITS) &&
                                       cmd->aux_vaddr != 0ULL);
                const int single_row = (want_top2 || (want_astra && cmd->arg[1] != 0ULL));
                if ((cmd->flags & Q4_STEP_FLAG_HAS_EMBD_IN) && cmd->embd_in_vaddr) {
                    const size_t el = (cmd->arg[7] & 1ULL) ? sizeof(uint16_t) : sizeof(float);
                    const size_t rows_inv = single_row ? 1u : (size_t)Q4_DF_BLOCK_SIZE;
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->embd_in_vaddr,
                                         rows_inv * Q4_HIDDEN_SIZE * el);
                }
                if (single_row && cmd->arg[1] != 0ULL) {
                    const size_t el = (cmd->arg[7] & 1ULL) ? sizeof(uint16_t) : sizeof(float);
                    const uint8_t want_mode = (cmd->arg[7] & 1ULL) ? 2u : 1u;
                    if (s->engine.df_mask_embd_valid != want_mode ||
                        s->engine.df_mask_embd_va != cmd->arg[1]) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->arg[1],
                                             (size_t)Q4_HIDDEN_SIZE * el);
                    }
                }
                if (want_astra && cmd->aux_vaddr != 0ULL) {
                    q4_dcache_invalidate((const uint8_t *)(uintptr_t)cmd->aux_vaddr, 128u);
                    q4_dcache_invalidate((const uint8_t *)(uintptr_t)cmd->aux_vaddr + 384u, 128u);
                }
                if (cmd->grammar_mask_vaddr != 0ULL) {
                    const uint32_t Vg = s->engine.global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
                    if (Vg > 0u) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->grammar_mask_vaddr,
                                             (size_t)Q4_GRAMMAR_MASK_BYTES(Vg));
                    }
                }
                st = q4_spec_dflash2_draft(&s->engine, cmd, cpl);
                if (s->engine.dbg.captured && s->engine.dbg.buf && s->engine.dbg.written > 0u) {
                    q4_dcache_clean(s->engine.dbg.buf, s->engine.dbg.written);
                    s->engine.dbg.buf = NULL;
                }
                if (st == Q4_OK) {
                    uint32_t nd = cmd->draft_steps ? cmd->draft_steps : Q4_DF_MAX_DRAFT;
                    if (nd > Q4_DF_MAX_DRAFT) nd = Q4_DF_MAX_DRAFT;
                    const uint32_t V = s->engine.global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
                    if ((cpl->flags & Q4_CPL_FLAG_ASTRA_TREE) && cmd->aux_vaddr != 0ULL) {
                        q4_dcache_clean((const uint8_t *)(uintptr_t)cmd->aux_vaddr, 256u);
                        q4_dcache_clean((const uint8_t *)(uintptr_t)cmd->aux_vaddr + 384u, 128u);
                    } else if ((cpl->flags & Q4_CPL_FLAG_DRAFT_TOP2) && cmd->aux_vaddr != 0ULL) {
                        q4_dcache_clean((const uint8_t *)(uintptr_t)cmd->aux_vaddr + 384u, 128u);
                    }
                    if (cmd->hidden_out_vaddr) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->hidden_out_vaddr,
                                        (size_t)Q4_DF_BLOCK_SIZE * Q4_HIDDEN_SIZE * sizeof(float));
                    }
                    if (!(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD)) {
                        if (cmd->logits_out_vaddr && V > 0u) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->logits_out_vaddr,
                                            (size_t)nd * V * sizeof(float));
                        }
                        if (cmd->out_tokens_vaddr) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->out_tokens_vaddr,
                                            (size_t)nd * sizeof(uint32_t));
                        }
                    }
                    if (cmd->top16_vals_vaddr) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->top16_vals_vaddr,
                                        (size_t)nd * sizeof(float));
                    }
                }
            }
            q4_sync_ring_state(ring, &s->state);
            break;
        case Q4_OP_DFLY2_LOAD:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                const void *q4dy_ptr = cmd->aux_vaddr ? (const void *)(uintptr_t)cmd->aux_vaddr : NULL;
                const size_t q4dy_sz = (size_t)cmd->arg[0];
                if (q4dy_ptr && q4dy_sz >= Q4DY_HEADER_BYTES &&
                    q4dy_sz <= (512ULL * 1024ULL * 1024ULL)) {
                    q4_dcache_invalidate(q4dy_ptr, q4dy_sz);
                }
                st = q4_dfly2_load(&s->engine, q4dy_ptr, q4dy_sz, cmd->arg[1]);
                if (st == Q4_OK) {
                    if (s->engine.dfly2.loaded) {
                        const q4_dfly2_header_t *dh = &s->engine.dfly2.hdr;
                        cpl->out_val[0] = (uint64_t)dh->variant_id;
                        cpl->out_val[1] = (uint64_t)dh->n_layers | ((uint64_t)dh->tensor_count << 32);
                        cpl->out_val[2] = (uint64_t)dh->block_size | ((uint64_t)dh->n_draft_tokens << 32);
                        cpl->out_val[3] = (uint64_t)dh->flags;
                    } else {
                        cpl->out_val[0] = 0ULL;
                        cpl->out_val[1] = 0ULL;
                        cpl->out_val[2] = 0ULL;
                        cpl->out_val[3] = 0ULL;
                    }
                }
            }
            break;
        case Q4_OP_DFLY2_DRAFT:
            if (!s->initialized || !s->engine.ready || !s->engine.dfly2.loaded) {
                st = Q4_ERR_NOT_INIT;
            } else {
                const uint32_t H = s->engine.dfly2.hdr.hidden_size;
                const size_t el = (cmd->arg[7] & Q4_DF2_ARG7_EMBD_BF16) ? sizeof(uint16_t) : sizeof(float);
                if ((cmd->flags & Q4_STEP_FLAG_HAS_EMBD_IN) && cmd->embd_in_vaddr) {
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->embd_in_vaddr, (size_t)H * el);
                }
                if (cmd->arg[1] != 0ULL) {
                    const size_t ph_fl = (s->engine.dfly2.hdr.variant_id == Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L)
                                       ? ((size_t)4u * H) : (size_t)H;
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->arg[1], ph_fl * sizeof(float));
                }
                if (cmd->arg[2] != 0ULL) {
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->arg[2], (size_t)H * el);
                }
                if (cmd->grammar_mask_vaddr != 0ULL) {
                    const uint32_t Vg = s->engine.global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
                    if (Vg > 0u) {
                        q4_dcache_invalidate((const void *)(uintptr_t)cmd->grammar_mask_vaddr,
                                             (size_t)Q4_GRAMMAR_MASK_BYTES(Vg));
                    }
                }
                if ((cmd->arg[3] & Q4_DFLY2_DRAFT_MFD_TREE) != 0ULL && cmd->arg[6] != 0ULL) {
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->arg[6],
                                         sizeof(q4_wave_l0_lut_t) + 32u);
                }
                st = q4_dfly2_draft_cmd(&s->engine, cmd, cpl);
                if (st == Q4_OK) {
                    const int is_mfd = ((cpl->flags & Q4_CPL_FLAG_MFD_TREE) != 0u) ? 1 : 0;
                    uint32_t nd = is_mfd ? cpl->n_out : (cpl->n_out ? cpl->n_out : Q4_DFLY2_MAX_DRAFT);
                    const uint32_t nd_lim = is_mfd ? Q4_SPEC_WAVE_MAX_DRAFT : Q4_DFLY2_MAX_DRAFT;
                    if (nd > nd_lim) nd = nd_lim;
                    if (is_mfd && cmd->aux_vaddr != 0ULL &&
                        cmd->arg[5] >= (uint64_t)sizeof(q4_wave_tree_plan_t)) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->aux_vaddr,
                                        sizeof(q4_wave_tree_plan_t));
                    } else if ((cpl->flags & Q4_CPL_FLAG_DRAFT_TOP2) && cmd->aux_vaddr != 0ULL) {
                        q4_dcache_clean((const uint8_t *)(uintptr_t)cmd->aux_vaddr + 384u, 128u);
                    }
                    if (!is_mfd && cmd->hidden_out_vaddr != 0ULL && nd > 0u) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->hidden_out_vaddr,
                                        (size_t)nd * H * sizeof(float));
                    }
                    if (cmd->out_tokens_vaddr != 0ULL && nd > 0u) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->out_tokens_vaddr,
                                        (size_t)nd * sizeof(uint32_t));
                    }
                    if (!is_mfd && cmd->top16_vals_vaddr != 0ULL && nd > 0u) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->top16_vals_vaddr,
                                        (size_t)nd * sizeof(float));
                    }
                }
            }
            q4_sync_ring_state(ring, &s->state);
            break;
        case Q4_OP_AUTONOMOUS_SPEC_WAVE:
            st = q4_dsp_exec_spec_wave(s, ring, cmd, cpl);
            q4_sync_ring_state(ring, &s->state);
            break;
        case Q4_OP_SET_POWER_MODE: {
            uint64_t now_us = HAP_perf_get_time_us();
            q4_futex_lock(&s->pwr_lock);
            if ((uint32_t)cmd->arg[2] == Q4_DCVS_IDLE_CTRL_MAGIC) {
                q4_dcvs_set_idle_timeout_ms(&s->dcvs, (uint32_t)cmd->arg[3], now_us);
                q4_idle_watch_nudge_locked(s);
            }
            (void)q4_dcvs_set_power_mode(&s->dcvs, cmd->power_mode, now_us);
            if (cmd->power_mode == Q4_POWER_MODE_TURBO) {
                q4_idle_watch_nudge_locked(s);
            }
            q4_session_sync_dcvs_mirrors_locked(s);
            const uint32_t is_active     = (s->dcvs.state == Q4_DCVS_STATE_ACTIVE) ? 1u : 0u;
            const uint32_t sleep_entries = s->dcvs.deep_sleep_entries;
            const uint32_t corner_now    = s->dcvs.dcvs_corner;
            const int32_t  pwr_rc        = s->dcvs.last_power_rc;
            q4_futex_unlock(&s->pwr_lock);

            if ((uint32_t)cmd->arg[1] == Q4_DMA_PACE_CTRL_MAGIC) {
                q4_dma_pace_set_mode(&s->dma.pace, (uint32_t)(cmd->arg[0] & 0x3u));
            }
            uint32_t clk_now = q4_get_clk_mhz(s);
            if (ring) {
                ring->dsp_clk_mhz = clk_now;
                q4_dcache_clean(&ring->cmd_tail, Q4_IPC_CACHELINE);
            }
            cpl->hw_err_code = pwr_rc;
            cpl->out_val[0]  = (uint64_t)clk_now;
            cpl->out_val[1]  = (uint64_t)corner_now;
            cpl->out_val[2]  = ((uint64_t)sleep_entries << 32) | (uint64_t)is_active;
            cpl->out_val[3]  = ((uint64_t)s->dma.pace.mode << 32) |
                               (uint64_t)s->dma.pace.ewma_cyc_per_kib;
            break;
        }
        case Q4_OP_GET_TELEMETRY:
            cpl->prof = s->cum_prof;
            break;
        case Q4_OP_BENCH_KERNEL: {
            uint64_t bu = 0u, bc = 0u;
            float cs = 0.0f;
            uint32_t use_ref = (cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1u : 0u;
            st = q4_run_bench_kernel(s, cmd->debug_point,
                                     (uint32_t)cmd->arg[3],
                                     (uint32_t)cmd->arg[4],
                                     use_ref, have_hvx_lock, &bu, &bc, &cs);
            cpl->out_val[0] = bc;
            cpl->out_val[1] = bu;
            uint32_t cs_u = 0u;
            memcpy(&cs_u, &cs, 4);
            cpl->out_val[2] = cs_u;
            break;
        }
        case Q4_OP_DEBUG_DUMP_TENSOR:
            if (cmd->debug_point == Q4_DBG_GDN_STATE_HASH) {
                cpl->out_val[0] = q4_deltanet_state_hash(&s->state);
            } else if (s->initialized && s->engine.ready && cmd->dump_vaddr && cmd->dump_max_bytes) {
                /* Direct dump of last final_hidden / final_residual / arm next capture */
                if (cmd->debug_point == Q4_DBG_FINAL_HIDDEN) {
                    size_t n = 2048u * sizeof(float);
                    if (n > cmd->dump_max_bytes) n = (size_t)cmd->dump_max_bytes;
                    memcpy((void *)(uintptr_t)cmd->dump_vaddr, s->engine.buf_mixed, n);
                    q4_dcache_clean((const void *)(uintptr_t)cmd->dump_vaddr, n);
                    cpl->n_out = (uint32_t)n;
                } else if (cmd->debug_point == Q4_DBG_POST_LAYER_H) {
                    size_t n = 8192u * sizeof(float);
                    if (n > cmd->dump_max_bytes) n = (size_t)cmd->dump_max_bytes;
                    memcpy((void *)(uintptr_t)cmd->dump_vaddr, s->engine.buf_R, n);
                    q4_dcache_clean((const void *)(uintptr_t)cmd->dump_vaddr, n);
                    cpl->n_out = (uint32_t)n;
                } else {
                    s->engine.dbg.point    = cmd->debug_point;
                    s->engine.dbg.layer_id = cmd->layer_id;
                    s->engine.dbg.buf      = (uint8_t *)(uintptr_t)cmd->dump_vaddr;
                    s->engine.dbg.cap      = cmd->dump_max_bytes;
                    s->engine.dbg.written  = 0u;
                    s->engine.dbg.captured = 0;
                }
            } else {
                st = Q4_ERR_INVALID_ARG;
            }
            break;
        case Q4_OP_VISION_VIT_ENCODE: {
            const uint32_t n_patches = (uint32_t)cmd->arg[0];
            const uint32_t enc_flags = (uint32_t)cmd->arg[3];
            const uint32_t patch_dim = (enc_flags & Q4_VIS_ENC_FLAG_VIDEO) ? 1536u : 768u;
            if (cmd->embd_in_vaddr && n_patches > 0u && n_patches <= 4096u) {
                q4_dcache_invalidate((const void *)(uintptr_t)cmd->embd_in_vaddr,
                                     (size_t)n_patches * patch_dim * sizeof(float));
            }
            st = q4_vision_vit_encode(s, cmd, cpl);
            if (st == Q4_OK && cmd->hidden_out_vaddr && cpl->n_out > 0u) {
                q4_dcache_clean((const void *)(uintptr_t)cmd->hidden_out_vaddr,
                                (size_t)cpl->n_out * Q4_HIDDEN_SIZE * sizeof(float));
            }
            break;
        }
        case Q4_OP_AGENT_SLOT_BIND:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                if (cmd->aux_vaddr != 0ULL) {
                    const size_t inv_b = ((cmd->arg[2] & 1ULL) != 0ULL)
                                       ? ((size_t)Q4_AGENT_MAX_SLOTS * sizeof(q4_agent_slot_desc_t))
                                       : sizeof(q4_agent_slot_desc_t);
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->aux_vaddr, inv_b);
                }
                if (cmd->arg[1] != 0ULL && cmd->arg[1] != 0xFFFFFFFFFFFFFFFFULL) {
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->arg[1], sizeof(q4_preempt_ctrl_t));
                }
                st = q4_engine_agent_slot_bind(&s->engine, cmd, cpl);
                q4_sync_ring_state(ring, &s->state);
            }
            break;
        case Q4_OP_AGENT_MICROBATCH:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                if (cmd->aux_vaddr != 0ULL) {
                    const q4_microbatch_req_t *mreq =
                        (const q4_microbatch_req_t *)(uintptr_t)cmd->aux_vaddr;
                    q4_dcache_invalidate(mreq, sizeof(*mreq));
                    if (mreq->magic == Q4_AGENT_POOL_MAGIC &&
                        mreq->batch_b >= 1u && mreq->batch_b <= Q4_AGENT_MAX_MICROBATCH) {
                        if (mreq->slot_table_va != 0ULL) {
                            q4_dcache_invalidate((const void *)(uintptr_t)mreq->slot_table_va,
                                                 (size_t)Q4_AGENT_MAX_SLOTS * sizeof(q4_agent_slot_desc_t));
                        }
                        if (mreq->preempt_ctrl_va != 0ULL) {
                            q4_dcache_invalidate((const void *)(uintptr_t)mreq->preempt_ctrl_va,
                                                 sizeof(q4_preempt_ctrl_t));
                        }
                        for (uint32_t b = 0u; b < mreq->batch_b; b++) {
                            const q4_microbatch_entry_t *e = &mreq->entries[b];
                            const uint32_t kb = e->k_tokens;
                            if (kb == 0u || kb > Q4_AGENT_MAX_PREFILL_KTOT) continue;
                            if (e->token_ids_va != 0ULL) {
                                q4_dcache_invalidate((const void *)(uintptr_t)e->token_ids_va,
                                                     (size_t)kb * sizeof(uint32_t));
                            }
                            if (e->embd_in_va != 0ULL) {
                                const size_t eb = (cmd->arg[7] & 5ULL) ? sizeof(uint16_t) : sizeof(float);
                                q4_dcache_invalidate((const void *)(uintptr_t)e->embd_in_va,
                                                     (size_t)kb * Q4_HIDDEN_SIZE * eb);
                            }
                            if (e->ple_emb_va != 0ULL) {
                                const size_t pb = (cmd->arg[7] & 2ULL) ? sizeof(uint16_t) : sizeof(float);
                                q4_dcache_invalidate((const void *)(uintptr_t)e->ple_emb_va,
                                                     (size_t)kb * Q4_HIDDEN_SIZE * pb);
                            }
                            if (((e->entry_flags & Q4_MB_ENTRY_FLAG_RESUME_MID_LAYER) ||
                                 mreq->start_layer > 0u) &&
                                mreq->slot_table_va != 0ULL && e->slot_id < Q4_AGENT_MAX_SLOTS) {
                                const q4_agent_slot_desc_t *stbl =
                                    (const q4_agent_slot_desc_t *)(uintptr_t)mreq->slot_table_va;
                                if (stbl[e->slot_id].r_mid_vaddr != 0ULL) {
                                    q4_dcache_invalidate((const void *)(uintptr_t)stbl[e->slot_id].r_mid_vaddr,
                                                         (size_t)kb * 8192u * sizeof(float));
                                }
                            }
                        }
                    }
                }
                st = q4_engine_agent_microbatch(&s->engine, cmd, cpl);
                q4_sync_ring_state(ring, &s->state);
            }
            break;
        case Q4_OP_AGENT_RESUME_LAYER:
            if (!s->initialized || !s->engine.ready) {
                st = Q4_ERR_NOT_INIT;
            } else {
                if (cmd->aux_vaddr != 0ULL) {
                    const size_t inv_b = ((cmd->arg[2] & 1ULL) != 0ULL)
                                       ? ((size_t)Q4_AGENT_MAX_SLOTS * sizeof(q4_agent_slot_desc_t))
                                       : sizeof(q4_agent_slot_desc_t);
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->aux_vaddr, inv_b);
                    uint32_t maybe_magic = 0u;
                    memcpy(&maybe_magic, (const void *)(uintptr_t)cmd->aux_vaddr, sizeof(maybe_magic));
                    if (maybe_magic == Q4_AGENT_POOL_MAGIC) {
                        const q4_microbatch_req_t *mreq =
                            (const q4_microbatch_req_t *)(uintptr_t)cmd->aux_vaddr;
                        if (mreq->slot_table_va != 0ULL) {
                            q4_dcache_invalidate((const void *)(uintptr_t)mreq->slot_table_va,
                                                 (size_t)Q4_AGENT_MAX_SLOTS * sizeof(q4_agent_slot_desc_t));
                            const q4_agent_slot_desc_t *stbl =
                                (const q4_agent_slot_desc_t *)(uintptr_t)mreq->slot_table_va;
                            for (uint32_t b = 0u; b < mreq->batch_b && b < Q4_AGENT_MAX_MICROBATCH; b++) {
                                const uint32_t sid = mreq->entries[b].slot_id;
                                const uint32_t kb  = mreq->entries[b].k_tokens;
                                if (sid < Q4_AGENT_MAX_SLOTS && kb > 0u &&
                                    kb <= Q4_AGENT_MAX_PREFILL_KTOT &&
                                    stbl[sid].r_mid_vaddr != 0ULL) {
                                    q4_dcache_invalidate((const void *)(uintptr_t)stbl[sid].r_mid_vaddr,
                                                         (size_t)kb * 8192u * sizeof(float));
                                }
                            }
                        }
                        if (mreq->preempt_ctrl_va != 0ULL) {
                            q4_dcache_invalidate((const void *)(uintptr_t)mreq->preempt_ctrl_va,
                                                 sizeof(q4_preempt_ctrl_t));
                        }
                    }
                }
                if (cmd->arg[1] != 0ULL && cmd->arg[1] != 0xFFFFFFFFFFFFFFFFULL) {
                    q4_dcache_invalidate((const void *)(uintptr_t)cmd->arg[1], sizeof(q4_preempt_ctrl_t));
                }
                st = q4_engine_agent_resume_layer(&s->engine, cmd, cpl);
                if (st == Q4_OK && cmd->batch_k > 0u && cmd->batch_k <= s->engine.max_batch_k) {
                    const uint32_t K = cmd->batch_k;
                    if (cmd->hidden_out_vaddr) {
                        q4_dcache_clean((const void *)(uintptr_t)cmd->hidden_out_vaddr,
                                        (size_t)K * Q4_HIDDEN_SIZE * sizeof(float));
                    }
                    if ((cmd->flags & Q4_STEP_FLAG_COMPUTE_LOGITS) &&
                        !(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD)) {
                        const uint32_t out_rows = (cmd->flags & Q4_STEP_FLAG_ALL_LOGITS) ? K : 1u;
                        const uint32_t V = s->engine.global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
                        const q4_tensor_view_t *w2v = &s->engine.global_t[Q4_TID_LM_HEAD_2BIT];
                        const int w2_greedy_skip_logits = (
                            (cmd->flags & Q4_STEP_FLAG_GREEDY_ARGMAX) &&
                            !(cmd->flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                            !s->engine.dbg.on_tensor && !s->engine.dbg.buf &&
                            w2v->data != NULL && w2v->qtype == Q4_QT_HVX_W2_LMHEAD &&
                            w2v->layout_mode == Q4_LAYOUT_HVX_TILE128_W2 &&
                            w2v->n_rows == V && (V & 127u) == 0u) ? 1 : 0;
                        if (cmd->logits_out_vaddr && V > 0u && !w2_greedy_skip_logits) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->logits_out_vaddr,
                                            (size_t)out_rows * V * sizeof(float));
                        }
                        if (cmd->out_tokens_vaddr) {
                            q4_dcache_clean((const void *)(uintptr_t)cmd->out_tokens_vaddr,
                                            (size_t)out_rows * sizeof(uint32_t));
                        }
                    }
                }
                q4_sync_ring_state(ring, &s->state);
            }
            break;
        case Q4_OP_SHUTDOWN:
            atomic_store_explicit(&s->ring_stop, 1u, memory_order_release);
            break;
        default:
            st = Q4_ERR_BAD_OPCODE;
            break;
    }

    uint64_t c1 = HAP_perf_get_pcycles();
    uint64_t u1 = HAP_perf_get_time_us();
    cpl->status              = st;
    cpl->dsp_time_us         = u1 - u0;
    cpl->out_seq_len         = s->state.seq_len;
    cpl->out_mtp_seq_len     = s->state.mtp_seq_len;
    cpl->out_df_ctx_len      = s->state.df_ctx_len;
    cpl->prof.total_pcycles  = c1 - c0;
    cpl->prof.dsp_clk_mhz    = q4_get_clk_mhz(s);
    cpl->prof.vtcm_used_kib  = s->vtcm.usable_size >> 10;
    cpl->prof.dcvs_corner    = s->dcvs_corner;
    cpl->prof.active_threads = s->n_workers;
    if (cmd->opcode != Q4_OP_GET_TELEMETRY && s->initialized && s->engine.ready) {
        cpl->prof.scalar_fallbacks        = __atomic_load_n(&s->engine.scalar_fallbacks, __ATOMIC_RELAXED);
        cpl->prof.tile32_scalar_fallbacks = __atomic_load_n(&s->engine.tile32_scalar_fallbacks, __ATOMIC_RELAXED);
    }
    if (cmd->opcode != Q4_OP_GET_TELEMETRY) {
        q4_accum_prof(&s->cum_prof, &cpl->prof);
    }
}

/* ---- FastRPC remote_handle64 entrypoints ---- */

int q4_dsp_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    q4_dsp_session_t *s = (q4_dsp_session_t *)memalign(64u, sizeof(*s));
    if (!s) return AEE_ENOMEMORY;
    memset(s, 0, sizeof(*s));

    s->pwr_ctx = (void *)s;
    atomic_store_explicit(&s->pwr_lock,            0u, memory_order_relaxed);
    atomic_store_explicit(&s->dcvs_sleeping,       0u, memory_order_relaxed);
    atomic_store_explicit(&s->pool_hvx_held,       0u, memory_order_relaxed);
    atomic_store_explicit(&s->pool_sleep_req,      0u, memory_order_relaxed);
    atomic_store_explicit(&s->idle_watch_stop,     0u, memory_order_relaxed);
    atomic_store_explicit(&s->idle_watch_seq,      0u, memory_order_relaxed);
    atomic_store_explicit(&s->idle_watch_in_timer, 0u, memory_order_relaxed);
    (void)q4_dcvs_init(&s->dcvs, &k_q4_dcvs_hap_ops, s, 0u,
                       Q4_DCVS_DEFAULT_IDLE_TIMEOUT_MS, HAP_perf_get_time_us());
    q4_session_sync_dcvs_mirrors_locked(s);

    qurt_sysenv_max_hthreads_t mh;
    memset(&mh, 0, sizeof(mh));
    (void)qurt_sysenv_get_max_hw_threads(&mh);
    s->hw_threads = mh.max_hthreads;

    uint32_t hvx_raw  = (uint32_t)qurt_hvx_get_units();
    s->hvx_128b_units = (hvx_raw >> 8) & 0xFFu;
    s->hmx_units      = 1u;

    q4_smmu_quarantine_init(&s->smmu_q);
    (void)q4_vtcm_acquire(&s->vtcm, 0u, 1024u * 1024u, 1);
    /* Enable real-silicon 75.36 GB/s hardware uDMA (2x deeper ring on 12 MiB v85!). */
    q4_dma_init(&s->dma, s->vtcm.is_v85_12mb ? 256u : 128u, 1);

    /* SM8850 reports HMX_SUPPORT_DEPTH=0 even though HMX works at 27.41 TFLOPS. */
    if (s->vtcm.res_ctx_id && HAP_compute_res_hmx_lock(s->vtcm.res_ctx_id) == 0) {
        s->hmx_lock_rc      = 0;
        s->hmx_lock_via_hap = 1;
        s->hmx_available    = 1;
        (void)HAP_compute_res_hmx_unlock(s->vtcm.res_ctx_id);
    } else {
        s->hmx_lock_rc = qurt_hmx_lock();
        if (s->hmx_lock_rc == QURT_EOK) {
            s->hmx_lock_via_hap = 0;
            s->hmx_available    = 1;
            (void)qurt_hmx_unlock();
        }
    }

    /* Do NOT start q4_idle_watch here: host model loading takes 2.5-6.0 s before
     * q4_dsp_init_session() completes; arming the idle watcher at the end of
     * q4_dsp_init_session() prevents premature deep-sleep before the first op! */

    *h = (remote_handle64)(uintptr_t)s;
    return AEE_SUCCESS;
}

int q4_dsp_close(remote_handle64 h) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)(uintptr_t)h;
    if (!s) return AEE_SUCCESS;
    q4_wait_ring_exit(s);
    q4_idle_watch_stop(s);
    /* Serialize worker/HMX teardown against q4_idle_watch_entry without waking CDSP if asleep
     * (neither worker thread ever acquires pwr_lock, so deadlock-free). */
    q4_futex_lock(&s->pwr_lock);
    q4_hmx_queue_stop(s);
    q4_pool_stop(s);
    q4_futex_unlock(&s->pwr_lock);
    q4_engine_destroy(&s->engine);
    q4_ext_unmap_all(s);
    q4_dma_destroy(&s->dma);
    q4_vtcm_release(&s->vtcm);
    q4_futex_lock(&s->pwr_lock);
    q4_dcvs_shutdown(&s->dcvs);
    q4_session_sync_dcvs_mirrors_locked(s);
    q4_futex_unlock(&s->pwr_lock);
    (void)HAP_power_destroy(s->pwr_ctx);
    free(s);
    return AEE_SUCCESS;
}

int q4_dsp_get_caps(
    remote_handle64 h,
    uint32 *abi_version,
    uint32 *hw_threads,
    uint32 *hvx_128b_units,
    uint32 *hmx_units,
    uint32 *vtcm_locked_bytes,
    uint32 *core_clk_mhz,
    int32  *power_rc,
    int32  *hmx_lock_rc
) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)(uintptr_t)h;
    if (!s) return AEE_EBADPARM;
    *abi_version       = Q4_IPC_ABI_VERSION;
    *hw_threads        = s->hw_threads;
    *hvx_128b_units    = s->hvx_128b_units;
    *hmx_units         = s->hmx_units;
    *vtcm_locked_bytes = s->vtcm.usable_size;
    *core_clk_mhz      = q4_get_clk_mhz(s);
    *power_rc          = s->power_rc;
    *hmx_lock_rc       = s->hmx_lock_rc;
    return AEE_SUCCESS;
}

int q4_dsp_init_session(
    remote_handle64 h,
    uint64 ring_dsp_va,
    uint32 ring_bytes,
    uint32 n_workers,
    uint32 flags,
    uint32 *active_workers
) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)(uintptr_t)h;
    if (!s) return AEE_EBADPARM;
    s->session_flags = flags;
    q4_futex_lock(&s->pwr_lock);
    (void)q4_dcvs_set_session_flags(&s->dcvs, flags, HAP_perf_get_time_us());
    q4_session_sync_dcvs_mirrors_locked(s);
    q4_futex_unlock(&s->pwr_lock);
    if (flags & Q4_SESSION_FLAG_DMA_PACE_AGGR) {
        q4_dma_pace_set_mode(&s->dma.pace, Q4_DMA_PACE_MODE_AGGRESSIVE);
    } else if (flags & Q4_SESSION_FLAG_DMA_PACE_AUTO) {
        q4_dma_pace_set_mode(&s->dma.pace, Q4_DMA_PACE_MODE_AUTO);
    } else {
        q4_dma_pace_set_mode(&s->dma.pace, Q4_DMA_PACE_MODE_OFF);
    }

    q4_wait_ring_exit(s);

    if (ring_dsp_va != 0u) {
        if (ring_bytes < sizeof(q4_ipc_ring_t)) return AEE_EBADPARM;
        q4_ipc_ring_t *r = (q4_ipc_ring_t *)(uintptr_t)ring_dsp_va;
        /* NG-ISA-10 (#71): invalidate entire ring before inspecting host-written header. */
        q4_dcache_invalidate(r, sizeof(q4_ipc_ring_t));
        if (r->magic != Q4_IPC_MAGIC || r->abi_version != Q4_IPC_ABI_VERSION) {
            return AEE_EBADPARM;
        }
        s->ring       = r;
        s->ring_bytes = ring_bytes;
    } else {
        s->ring       = NULL;
        s->ring_bytes = 0u;
    }

    atomic_store_explicit(&s->ring_stop,    0u, memory_order_release);
    atomic_store_explicit(&s->ring_closing, 0u, memory_order_release);
    if (n_workers == 0u) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ <= 75)
        n_workers = s->hvx_128b_units ? s->hvx_128b_units : 4u; /* 4x 128B HVX on SM8650 v75 / SM8550 v73 */
#elif defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
        n_workers = s->hvx_128b_units ? s->hvx_128b_units : 6u; /* 6x 128B HVX on SM8750 v79 */
#else
        n_workers = s->hvx_128b_units ? s->hvx_128b_units : 8u; /* 8x 128B HVX on SM8850 */
#endif
    }
    /* D1: Hold active power across q4_pool_start() + ring clock publish so
     * q4_idle_watch_entry cannot race pool_started/n_workers/pool_sleep_req and
     * s->ring->dsp_clk_mhz never reports a deep-sleep clock if >2s elapsed after open. */
    q4_session_power_begin_active(s);
    if (q4_pool_start(s, n_workers) != Q4_OK) {
        *active_workers = 0u;
        q4_session_power_end_active(s);
        return AEE_EFAILED;
    }

    if (s->ring) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 85)
        s->ring->dsp_arch_rev  = 0x85u;
#elif defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ == 75)
        s->ring->dsp_arch_rev  = 0x75u;
#elif defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ == 73)
        s->ring->dsp_arch_rev  = 0x73u;
#elif defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
        s->ring->dsp_arch_rev  = 0x79u;
#else
        s->ring->dsp_arch_rev  = 0x81u;
#endif
        s->ring->dsp_clk_mhz   = q4_get_clk_mhz(s);
        s->ring->vtcm_bytes    = s->vtcm.usable_size;
        s->ring->hvx_threads   = s->n_workers;
        s->ring->hmx_available = (uint32_t)s->hmx_available;
        /* Report BOOTING until q4_dsp_run_ring_loop actually enters and transitions to IDLE. */
        __atomic_store_n(&s->ring->dsp_state, (uint32_t)Q4_DSP_BOOTING, __ATOMIC_RELEASE);
        q4_dcache_clean(&s->ring->cmd_tail, Q4_IPC_CACHELINE);
    }
    *active_workers = s->n_workers;
    q4_session_power_end_active(s);
    /* Arm auto-idle watcher ONLY after q4_dsp_init_session() completes (with fresh
     * last_activity_us from q4_session_power_end_active above). */
    q4_idle_watch_start(s);
    return AEE_SUCCESS;
}

int q4_dsp_shutdown_session(remote_handle64 h) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)(uintptr_t)h;
    if (!s) return AEE_EBADPARM;
    q4_wait_ring_exit(s);
    q4_idle_watch_stop(s);
    if (s->ring) {
        __atomic_store_n(&s->ring->dsp_state, (uint32_t)Q4_DSP_SHUTDOWN, __ATOMIC_RELEASE);
        q4_dcache_clean(&s->ring->cmd_tail, Q4_IPC_CACHELINE);
        s->ring       = NULL;
        s->ring_bytes = 0u;
    }
    /* Serialize worker/HMX teardown against q4_idle_watch_entry without waking CDSP if asleep
     * (neither worker thread ever acquires pwr_lock, so deadlock-free). */
    q4_futex_lock(&s->pwr_lock);
    q4_hmx_queue_stop(s);
    q4_pool_stop(s);
    q4_futex_unlock(&s->pwr_lock);
    q4_engine_destroy(&s->engine);
    memset(s->regions, 0, sizeof(s->regions));
    s->initialized = 0;
    return AEE_SUCCESS;
}

int q4_dsp_register_slab(
    remote_handle64 h,
    uint32 slab_id,
    uint64 dsp_va,
    uint64 size_bytes,
    uint32 flags
) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)(uintptr_t)h;
    if (!s || slab_id >= Q4_MAX_MEM_REGIONS || size_bytes == 0u) return AEE_EBADPARM;
    if (q4_smmu_quarantine_is_va_blocked(&s->smmu_q, dsp_va, size_bytes)) {
        return AEE_EBADPARM;
    }
    s->regions[slab_id].region_id  = slab_id;
    s->regions[slab_id].dsp_vaddr  = dsp_va;
    s->regions[slab_id].size_bytes = size_bytes;
    s->regions[slab_id].flags      = flags | Q4_RGN_FLAG_VALID;
    return AEE_SUCCESS;
}

int q4_dsp_unregister_slab(remote_handle64 h, uint32 slab_id) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)(uintptr_t)h;
    if (!s || slab_id >= Q4_MAX_MEM_REGIONS) return AEE_EBADPARM;
    memset(&s->regions[slab_id], 0, sizeof(s->regions[slab_id]));
    return AEE_SUCCESS;
}

int q4_dsp_map_fd_va(
    remote_handle64 h,
    int32   fd,
    int32  *map_rc,
    uint64 *dsp_va,
    uint64 *dsp_pa
) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)(uintptr_t)h;
    if (!map_rc || !dsp_va || !dsp_pa) return AEE_EBADPARM;
    *dsp_va = 0ULL;
    *dsp_pa = 0ULL;

    /* SMMU SSR guard: refuse remapping an fd that failed a prior unmap unless reclaim succeeds. */
    if (s && q4_smmu_quarantine_is_fd_blocked(&s->smmu_q, fd)) {
        (void)q4_smmu_quarantine_try_reclaim(&s->smmu_q, q4_smmu_reclaim_cb, s);
        if (q4_smmu_quarantine_is_fd_blocked(&s->smmu_q, fd)) {
            *map_rc = (int32)Q4_ERR_DMA_FAULT;
            return AEE_SUCCESS;
        }
    }

    /* Check HAP_GET_FD_INFO first (no refcount change!) so 40-bit FASTRPC_MAP_FD_EXTENDED=17
     * mappings are NEVER truncated by 32-bit HAP_mmap_get(void **). (v81+ only!) */
#if !defined(__HEXAGON_ARCH__) || (__HEXAGON_ARCH__ >= 81)
    if (HAP_mem_request) {
        HAP_mem_req_payload_t g;
        memset(&g, 0, sizeof(g));
        g.request_id = HAP_GET_FD_INFO;
        g.getfd.fd   = (int)fd;
        if (HAP_mem_request(&g) == 0 && q4_va_is_ext40(g.getfd.va)) {
            q4_ext_map_record(s, fd, g.getfd.va, g.getfd.len, 0u, 0u);
            *map_rc = 0;
            *dsp_va = g.getfd.va;
            *dsp_pa = g.getfd.pa;
            return AEE_SUCCESS;
        }
    }
#endif

    int rc32 = -98;
    if (HAP_mmap_get) {
        void  *va = NULL;
        uint64 pa = 0ULL;
        rc32 = HAP_mmap_get((int)fd, &va, &pa);
        if (rc32 == 0) {
            uint64_t full_va = (uint64)(uintptr_t)va;
            /* Check HAP_GET_FD_INFO in case HAP_mmap_get truncated a 40-bit VA
             * (e.g. 0x0100000000 has low 32 bits == 0!). */
#if !defined(__HEXAGON_ARCH__) || (__HEXAGON_ARCH__ >= 81)
            if (HAP_mem_request) {
                HAP_mem_req_payload_t g2;
                memset(&g2, 0, sizeof(g2));
                g2.request_id = HAP_GET_FD_INFO;
                g2.getfd.fd   = (int)fd;
                if (HAP_mem_request(&g2) == 0 && q4_va_is_ext40(g2.getfd.va)) {
                    full_va = g2.getfd.va;
                    if (pa == 0ULL) pa = g2.getfd.pa;
                }
            }
#endif
            if (full_va != 0ULL) {
                if (s && q4_smmu_quarantine_is_va_blocked(&s->smmu_q, full_va, 4096ULL)) {
                    *map_rc = (int32)Q4_ERR_DMA_FAULT;
                    return AEE_SUCCESS;
                }
                *map_rc = 0;
                *dsp_va = full_va;
                *dsp_pa = pa;
                return AEE_SUCCESS;
            }
        }
    }

    /* Fallback for FASTRPC_MAP_FD_DELAYED_EXTENDED=18 (40-bit sid=13, WB|R then NS|R; v81+ only). */
#if !defined(__HEXAGON_ARCH__) || (__HEXAGON_ARCH__ >= 81)
    if (HAP_mem_request) {
        int32_t  erc = -1;
        uint64_t eva = 0ULL, epa = 0ULL;
        if (q4_ext_map_fd_va(s, fd, 0ULL, &erc, &eva, &epa) == 0) {
            *map_rc = 0;
            *dsp_va = eva;
            *dsp_pa = epa;
            return AEE_SUCCESS;
        }
        *map_rc = (int32)erc;
        return AEE_SUCCESS;
    }
#else
    (void)s;
#endif

    *map_rc = (int32)rc32;
    return HAP_mmap_get ? AEE_SUCCESS : AEE_EUNSUPPORTED;
}

int q4_dsp_unmap_fd_va(
    remote_handle64 h,
    int32  fd,
    int32 *unmap_rc
) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)(uintptr_t)h;
    if (!unmap_rc) return AEE_EBADPARM;

    if (s) {
        (void)q4_smmu_quarantine_try_reclaim(&s->smmu_q, q4_smmu_reclaim_cb, s);
        for (uint32_t i = 0u; i < Q4_MAX_MEM_REGIONS; i++) {
            q4_ext_map_entry_t *e = &s->ext_maps[i];
            if (!e->in_use || e->fd != fd) continue;
            if (e->quarantined && !e->needs_unmap) {
                /* Already owned by smmu_q and still failed reclaim above; do not double-unmap! */
                *unmap_rc = (int32)(e->last_unmap_rc ? e->last_unmap_rc : -1);
                return AEE_SUCCESS;
            }
            int rc = 0;
            if (e->needs_unmap && HAP_mem_request && e->dsp_va != 0ULL && e->len > 0ULL) {
                HAP_mem_req_payload_t p;
                memset(&p, 0, sizeof(p));
                p.request_id    = HAP_MEM_UNMAP;
                p.munmap.dsp_va = e->dsp_va;
                p.munmap.len    = e->len;
                rc = HAP_mem_request(&p);
            }
            if (rc == 0) {
                memset(e, 0, sizeof(*e));
            } else {
                /* SMMU SSR guard: transfer unmap ownership to smmu_q when tracked. */
                int tracked = q4_smmu_quarantine_add(&s->smmu_q, fd, e->dsp_va, e->len, (int32_t)rc, 1u);
                e->quarantined   = 1u;
                e->last_unmap_rc = (int32_t)rc;
                e->needs_unmap   = tracked ? 0u : 1u;
            }
            *unmap_rc = (int32)rc;
            return AEE_SUCCESS;
        }
    }

    if (!HAP_mmap_put) {
        *unmap_rc = -98;
        return AEE_EUNSUPPORTED;
    }
    int rc32 = HAP_mmap_put((int)fd);
    if (rc32 != 0 && s) {
        (void)q4_smmu_quarantine_add(&s->smmu_q, fd, 0ULL, 0ULL, (int32_t)rc32, 0u);
    }
    *unmap_rc = (int32)rc32;
    return AEE_SUCCESS;
}

int q4_dsp_submit_sync(
    remote_handle64 h,
    uint32 opcode,
    const uint8 *req, int reqLen,
    uint8 *rsp, int rspLen
) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)(uintptr_t)h;
    if (!s) return AEE_EBADPARM;
    if (!q4_try_enter_ring_user(s)) return AEE_EFAILED;

    q4_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    if (req && reqLen >= (int)sizeof(q4_cmd_t)) {
        memcpy(&cmd, req, sizeof(q4_cmd_t));
    } else {
        cmd.opcode = opcode;
    }

    q4_cpl_t cpl;
    if (q4_session_cmd_needs_active_power(&cmd)) {
        /* D1: Re-acquire DCVS/HVX/HMX power BEFORE qurt_hvx_lock(); release after unlock! */
        q4_session_power_begin_active(s);
        int hvx_locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK);
        q4_dispatch_cmd(s, s->ring, &cmd, &cpl, hvx_locked);
        if (hvx_locked) (void)qurt_hvx_unlock();
        q4_session_power_end_active(s);
    } else {
        q4_dispatch_cmd(s, s->ring, &cmd, &cpl, 0);
    }
    q4_leave_ring_user(s);

    if (rsp && rspLen >= (int)sizeof(q4_cpl_t)) {
        memcpy(rsp, &cpl, sizeof(q4_cpl_t));
    } else if (rsp && rspLen > 0) {
        memset(rsp, 0, (size_t)rspLen);
    }
    return (cpl.status == Q4_OK) ? AEE_SUCCESS : AEE_EFAILED;
}

int q4_dsp_run_ring_loop(
    remote_handle64 h,
    uint32 spin_us,
    uint32 max_cmds,
    uint64 *cmds_done,
    uint64 *total_pcycles
) {
    (void)spin_us;
    q4_dsp_session_t *s = (q4_dsp_session_t *)(uintptr_t)h;
    if (!s || !cmds_done || !total_pcycles) return AEE_EBADPARM;
    if (!q4_try_enter_ring_user(s)) {
        *cmds_done     = 0ULL;
        *total_pcycles = 0ULL;
        return AEE_EFAILED;
    }
    q4_ipc_ring_t *r = s->ring;
    if (!r) {
        q4_leave_ring_user(s);
        return AEE_EBADPARM;
    }

    /* D1: Lazily acquire active power + HVX 128B lock ONLY on active compute commands,
     * keeping both warm across back-to-back commands and releasing cleanly on idle/sleep/exit! */
    int hvx_locked = 0;
    int pwr_active = 0;

    /* NG-ISA-10 (#71): refresh static header & DSP control indices from DDR on entry. */
    q4_dcache_invalidate(r, Q4_IPC_CACHELINE);
    q4_dcache_invalidate(&r->cmd_tail, Q4_IPC_CACHELINE);

    uint64_t c0           = HAP_perf_get_pcycles();
    uint64_t loop_t0_us   = HAP_perf_get_time_us();
    uint64_t last_act_us  = loop_t0_us;
    /* NG-FASTRPC-10S-WDOG (#104/#363): keep total RPC stay <= 1.5s and idle stay <= 250ms,
     * and break immediately after any --ref-c or >= 250ms command so NO slow op=10 slice or
     * unsliced K=3 verify ever inherits stale watchdog time toward SM8850's 10.0s PD kill! */
    const uint64_t slice_us     = 1500000ULL;
    uint64_t       idle_exit_us = 250000ULL;
    {
        q4_futex_lock(&s->pwr_lock);
        uint64_t cfg_us = s->dcvs.idle_timeout_us;
        q4_futex_unlock(&s->pwr_lock);
        if (cfg_us > 0ULL && cfg_us < idle_exit_us) {
            idle_exit_us = (cfg_us >= 5000ULL) ? cfg_us : 5000ULL;
        }
    }
    const uint64_t slow_cmd_us  = 250000ULL;
    int      is_shutdown = 0;
    uint64_t done       = 0u;
    uint32_t db_mode    = r->doorbell_mode;
    uint32_t spin_limit = r->spin_iters_before_yield ? r->spin_iters_before_yield : 50000u;
    uint32_t idle_spins = 0u;
    uint64_t tail       = r->cmd_tail;
    uint64_t cpl_h      = r->cpl_head;

    __atomic_store_n(&r->heartbeat_pcycles, c0, __ATOMIC_RELAXED);
    __atomic_store_n(&r->dsp_state, (uint32_t)Q4_DSP_IDLE, __ATOMIC_RELEASE);
    q4_dcache_clean(&r->cmd_tail, Q4_IPC_CACHELINE);

    for (;;) {
        if (atomic_load_explicit(&s->ring_stop, memory_order_acquire)) {
            is_shutdown = 1;
            break;
        }
        /* Host-owned cacheline [128..255]: NEVER written by DSP; invalidate each poll! */
        q4_dcache_invalidate(&r->cmd_head, Q4_IPC_CACHELINE);
        if (__atomic_load_n(&r->shutdown_req, __ATOMIC_ACQUIRE)) {
            is_shutdown = 1;
            break;
        }

        uint64_t head = __atomic_load_n(&r->cmd_head, __ATOMIC_ACQUIRE);

        if (tail == head) {
            /* NEVER spin or call deferrable qurt_sleep(100u) inside a FastRPC call while
             * CDSP is in DEEP_SLEEP (HAP_DCVS_LPM_ENABLE_ALL): per QuRT qurt_thread.h,
             * deferrable timers stall across power collapse -> host 5s timeout (rc=-13)
             * and SM8850 10s FastRPC PD kill (0x8000040d). Exit cleanly so host parks
             * on pthread_cond_wait with 0 open FastRPC calls! */
            if (atomic_load_explicit(&s->dcvs_sleeping, memory_order_acquire) != 0u) {
                break;
            }
            if ((++idle_spins & 0xFFu) == 0u) {
                uint64_t now_us = HAP_perf_get_time_us();
                if ((now_us - loop_t0_us) >= slice_us || (now_us - last_act_us) >= idle_exit_us) {
                    break;
                }
                if ((idle_spins & 0xFFFu) == 0u) {
                    __atomic_store_n(&r->heartbeat_pcycles, HAP_perf_get_pcycles(), __ATOMIC_RELAXED);
                    q4_dcache_clean(&r->cmd_tail, Q4_IPC_CACHELINE);
                }
            }
            if (db_mode == Q4_DOORBELL_ADAPTIVE && idle_spins >= spin_limit) {
                if (hvx_locked) {
                    (void)qurt_hvx_unlock();
                    hvx_locked = 0;
                }
                if (pwr_active) {
                    q4_session_power_end_active(s);
                    pwr_active = 0;
                }
                if (atomic_load_explicit(&s->dcvs_sleeping, memory_order_acquire) != 0u) {
                    break;
                }
                qurt_sleep(100u);
                uint64_t now_us = HAP_perf_get_time_us();
                if ((now_us - loop_t0_us) >= slice_us || (now_us - last_act_us) >= idle_exit_us) {
                    break;
                }
            } else {
                __asm__ volatile("pause(#32)" ::: "memory");
            }
            continue;
        }

        idle_spins = 0u;
        __atomic_store_n(&r->dsp_state, (uint32_t)Q4_DSP_BUSY, __ATOMIC_RELEASE);
        q4_dcache_clean(&r->cmd_tail, Q4_IPC_CACHELINE);

        uint32_t cidx = (uint32_t)(tail & Q4_IPC_RING_MASK);
        q4_dcache_invalidate(&r->cmds[cidx], sizeof(q4_cmd_t));
        q4_cmd_t cmd_local = r->cmds[cidx];

        if (q4_session_cmd_needs_active_power(&cmd_local)) {
            if (!pwr_active) {
                q4_session_power_begin_active(s);
                pwr_active = 1;
            }
            if (!hvx_locked) {
                hvx_locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK);
            }
        } else if (cmd_local.opcode == Q4_OP_SET_POWER_MODE ||
                   cmd_local.opcode == Q4_OP_SHUTDOWN) {
            if (hvx_locked) {
                (void)qurt_hvx_unlock();
                hvx_locked = 0;
            }
            if (pwr_active) {
                q4_session_power_end_active(s);
                pwr_active = 0;
            }
        }

        uint64_t cmd_t0_us = HAP_perf_get_time_us();
        const int commit_was_ref = (cmd_local.opcode == Q4_OP_COMMIT_STATE &&
                                    s->engine.shadow_was_ref != 0u) ? 1 : 0;
        q4_cpl_t *cpl = &r->cpls[(uint32_t)(cpl_h & Q4_IPC_RING_MASK)];
        q4_dispatch_cmd(s, r, &cmd_local, cpl, hvx_locked);
        uint64_t cmd_t1_us = HAP_perf_get_time_us();
        last_act_us = cmd_t1_us;

        /* Flush completion slot (384 B, 128B-aligned) to DDR BEFORE advancing cpl_head! */
        q4_dcache_clean(cpl, sizeof(q4_cpl_t));

        tail++;
        cpl_h++;
        if (cpl->status != Q4_OK) {
            __atomic_store_n(&r->last_error, cpl->status, __ATOMIC_RELAXED);
        }
        __atomic_store_n(&r->heartbeat_pcycles, HAP_perf_get_pcycles(), __ATOMIC_RELAXED);
        __atomic_store_n(&r->cmd_tail, tail, __ATOMIC_RELEASE);
        __atomic_store_n(&r->cpl_head, cpl_h, __ATOMIC_RELEASE);
        __atomic_store_n(&r->dsp_state, (uint32_t)Q4_DSP_IDLE, __ATOMIC_RELEASE);
        q4_dcache_clean(&r->cmd_tail, Q4_IPC_CACHELINE);

        done++;
        if (max_cmds > 0u && done >= (uint64_t)max_cmds) break;
        if ((cmd_local.flags & Q4_STEP_FLAG_REF_C_KERNELS) != 0u || commit_was_ref) break;
        if ((cmd_t1_us - cmd_t0_us) >= slow_cmd_us) break;
        if ((cmd_t1_us - loop_t0_us) >= slice_us) break;
        /* D1: Exit FastRPC ring slice immediately after entering or remaining in DEEP_SLEEP
         * (e.g. Q4_OP_SET_POWER_MODE(0/2) or non-active command while asleep) so zero RPCs
         * stay open during power collapse and next command wakes CDSP via fresh FastRPC! */
        if (atomic_load_explicit(&s->dcvs_sleeping, memory_order_acquire) != 0u) break;
        if (cmd_local.opcode == Q4_OP_SET_POWER_MODE &&
            cmd_local.power_mode != Q4_POWER_MODE_TURBO) break;
    }

    if (hvx_locked) (void)qurt_hvx_unlock();
    if (pwr_active) q4_session_power_end_active(s);

    /* Only report SHUTDOWN on explicit ring_stop/shutdown_req; slice/max_cmds exits keep IDLE. */
    if (is_shutdown) {
        __atomic_store_n(&r->dsp_state, (uint32_t)Q4_DSP_SHUTDOWN, __ATOMIC_RELEASE);
        q4_dcache_clean(&r->cmd_tail, Q4_IPC_CACHELINE);
    }
    *cmds_done     = done;
    *total_pcycles = HAP_perf_get_pcycles() - c0;
    q4_leave_ring_user(s);
    return AEE_SUCCESS;
}

int q4_dsp_stop_ring(remote_handle64 h) {
    q4_dsp_session_t *s = (q4_dsp_session_t *)(uintptr_t)h;
    if (!s) return AEE_EBADPARM;
    /* Only set DSP-local s->ring_stop; NEVER write host-owned r->shutdown_req [128..255]
     * from DSP (NG-ISA-10: writing would dirty host_ctrl line on Hexagon!). */
    atomic_store_explicit(&s->ring_stop, 1u, memory_order_release);
    return AEE_SUCCESS;
}

int q4_dsp_bench_kernel(
    remote_handle64 h,
    uint32 kernel_id,
    uint32 m, uint32 n, uint32 k,
    uint32 iters,
    uint32 use_ref,
    uint64 *usec,
    uint64 *pcycles,
    float  *checksum
) {
    (void)m; (void)n;
    q4_dsp_session_t *s = (q4_dsp_session_t *)(uintptr_t)h;
    if (!s) return AEE_EBADPARM;
    q4_session_power_begin_active(s);
    int rc = q4_run_bench_kernel(s, kernel_id, k, iters, use_ref, 0, usec, pcycles, checksum);
    q4_session_power_end_active(s);
    return (rc == Q4_OK) ? AEE_SUCCESS : AEE_EFAILED;
}
