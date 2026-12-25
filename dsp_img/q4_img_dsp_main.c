/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_dsp_main.c — FastRPC remote_handle64 runtime, DCVS_v3 MAX power voting,
 *                     8 MiB VTCM + HMX lock, 32-bit/40-bit dma40 DMA-BUF mapping,
 *                     persistent QuRT HVX 128B worker pool, lazy Thread-9 HMX
 *                     queue, and full DiT / TE block orchestration for
 *                     libq4_img_skel.so (v81) & libq4_img_skel_v79.so (v79).
 */

#include "q4_img_internal.h"
#include "q4_img_dsp.h"
#include "q4_smmu_quarantine.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include <qurt.h>
#include <qurt_hvx.h>
#include <qurt_hmx.h>
#include <HAP_power.h>
#include <HAP_dcvs.h>
#include <HAP_compute_res.h>
#include <HAP_perf.h>
#include <HAP_mem.h>

extern void *memalign(size_t alignment, size_t size);

#pragma weak HAP_mem_request
extern int HAP_mmap_get(int fd, void **vaddr, uint64 *paddr) __attribute__((weak));
extern int HAP_mmap_put(int fd) __attribute__((weak));

#define Q4_IMG_WORKER_STACK_BYTES 65536u
#define Q4_IMG_HMX_QUEUE_CAP      16u
#define Q4_IMG_HMX_QUEUE_MASK     (Q4_IMG_HMX_QUEUE_CAP - 1u)
#define Q4_IMG_HMX_QUEUE_STACK    32768u
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ <= 79)
#define Q4_IMG_HMX_POLL_COUNT     1u
#else
#define Q4_IMG_HMX_POLL_COUNT     200000u
#endif

typedef struct {
    int32_t  fd;
    uint8_t  in_use;
    uint8_t  needs_unmap;
    uint8_t  is_wb;
    uint8_t  quarantined;
    int32_t  last_unmap_rc;
    uint64_t dsp_va;
    uint64_t len;
} q4_img_ext_map_t;

typedef struct {
    q4_img_session_t *sess;
    uint32_t          worker_id;
    qurt_thread_t     tid;
    uint8_t          *stack;
} q4_img_worker_t;

typedef struct {
    q4_hmx_job_fn_t fn;
    void           *arg;
} q4_img_hmx_slot_t;

typedef struct {
    q4_img_session_t *sess;
    qurt_thread_t     tid;
    uint8_t          *stack;
    int               started;
    q4_img_hmx_slot_t slots[Q4_IMG_HMX_QUEUE_CAP];
    _Atomic uint32_t  head        __attribute__((aligned(64)));
    _Atomic uint32_t  tail        __attribute__((aligned(64)));
    _Atomic uint32_t  inflight    __attribute__((aligned(64)));
    _Atomic uint32_t  holding_hmx __attribute__((aligned(64)));
    _Atomic uint32_t  sleeping;
    _Atomic uint32_t  stop_req;
    _Atomic int32_t   last_err;
} q4_img_hmx_queue_t;

struct q4_img_session_s {
    void               *pwr_ctx;
    int32_t             power_rc;
    uint32_t            dcvs_corner;
    int32_t             hmx_lock_rc;
    int                 hmx_lock_via_hap;
    int                 hmx_available;
    uint32_t            hw_threads;
    uint32_t            hvx_128b_units;
    uint32_t            hmx_units;

    q4_vtcm_arena_t      vtcm;
    q4_dma_ctx_t         dma;
    q4_img_ext_map_t     ext_maps[Q4_IMG_MAX_EXT_MAPS];
    q4_smmu_quarantine_t smmu_q;

    uint8_t            *worker_scr_pool;
    uint32_t            worker_scr_stride;

    uint32_t            n_workers;
    uint32_t            target_workers;
    int                 pool_started;
    q4_img_worker_t     workers[Q4_IMG_MAX_WORKERS];
    _Atomic uint32_t    job_epoch  __attribute__((aligned(64)));
    _Atomic uint32_t    pool_stop;
    q4_work_fn_t        job_fn;
    void               *job_arg;
    _Atomic uint32_t    job_done   __attribute__((aligned(64)));
    _Atomic uint32_t    n_sleepers __attribute__((aligned(64)));

    /* v2.1 step-boundary VTCM yield & zero-overhead preemption state */
    _Atomic uint32_t    yield_state       __attribute__((aligned(64))); /* 0=ACTIVE, 1=TRANS, 2=YIELDED */
    _Atomic uint32_t    active_ops        __attribute__((aligned(64)));
    _Atomic uint32_t    preempt_flags     __attribute__((aligned(64)));
    _Atomic uint32_t    preempt_ctrl_va32;

    q4_img_hmx_queue_t  hmx_q;
};

/* =========================================================================
 * 1. DCVS_v3 MAX + CENG MAX + HVX + HMX_v2 Power Voting (0 mips_bw traps!)
 * ========================================================================= */

static int32_t img_set_power_turbo(q4_img_session_t *s) {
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
    req.dcvs_v3.set_latency              = TRUE;
    req.dcvs_v3.latency                  = 2u; /* strictly > 1 per HAP_power.h */
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    (void)HAP_set_dcvs_v3_protected_bus_corners(&req, 1u);
    (void)HAP_set_ddr_perf_mode(&req, 1u);
#endif
    int32_t rc = (int32_t)HAP_power_set(s->pwr_ctx, &req);
    s->dcvs_corner = (uint32_t)HAP_DCVS_VCORNER_MAX;

    memset(&req, 0, sizeof(req));
    req.type                   = HAP_power_set_CENG_bus;
    req.ceng_bus.min_corner    = HAP_DCVS_VCORNER_MAX;
    req.ceng_bus.max_corner    = HAP_DCVS_VCORNER_MAX;
    req.ceng_bus.target_corner = HAP_DCVS_VCORNER_MAX;
    (void)HAP_power_set(s->pwr_ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type         = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    (void)HAP_power_set(s->pwr_ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type                 = HAP_power_set_HMX_v2;
    req.hmx_v2.set_power     = TRUE;
    req.hmx_v2.power_up      = TRUE;
    req.hmx_v2.set_clock     = TRUE;
    req.hmx_v2.pick_default  = FALSE;
    req.hmx_v2.min_corner    = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.perf_mode     = HAP_CLK_PERF_HIGH;
    if (HAP_power_set(s->pwr_ctx, &req) != 0) {
        memset(&req, 0, sizeof(req));
        req.type         = HAP_power_set_HMX;
        req.hmx.power_up = TRUE;
        (void)HAP_power_set(s->pwr_ctx, &req);
    }
    return rc;
}

static void img_set_power_idle(q4_img_session_t *s, uint32_t flags) {
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type                             = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable          = TRUE;
    req.dcvs_v3.dcvs_enable              = TRUE;
    req.dcvs_v3.dcvs_option              = HAP_DCVS_V2_POWER_SAVER_MODE;
    req.dcvs_v3.set_bus_params           = TRUE;
    req.dcvs_v3.bus_params.min_corner    = HAP_DCVS_VCORNER_SVS2;
    req.dcvs_v3.bus_params.max_corner    = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_SVS2;
    req.dcvs_v3.set_core_params          = TRUE;
    req.dcvs_v3.core_params.min_corner   = HAP_DCVS_VCORNER_SVS2;
    req.dcvs_v3.core_params.max_corner   = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner= HAP_DCVS_VCORNER_SVS2;
    req.dcvs_v3.set_sleep_disable        = TRUE;
    req.dcvs_v3.sleep_disable            = HAP_DCVS_LPM_ENABLE_ALL;
    req.dcvs_v3.set_latency              = TRUE;
    req.dcvs_v3.latency                  = 65535u;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    (void)HAP_set_dcvs_v3_protected_bus_corners(&req, 0u);
    (void)HAP_set_ddr_perf_mode(&req, 0u);
#endif
    (void)HAP_power_set(s->pwr_ctx, &req);
    (void)HAP_power_set_sleep_latency(s->pwr_ctx, 65535u);
    s->dcvs_corner = (uint32_t)HAP_DCVS_VCORNER_SVS2;

    memset(&req, 0, sizeof(req));
    req.type                   = HAP_power_set_CENG_bus;
    req.ceng_bus.min_corner    = HAP_DCVS_VCORNER_SVS2;
    req.ceng_bus.max_corner    = HAP_DCVS_VCORNER_MAX;
    req.ceng_bus.target_corner = HAP_DCVS_VCORNER_SVS2;
    (void)HAP_power_set(s->pwr_ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type                 = HAP_power_set_HMX_v2;
    req.hmx_v2.set_power     = (flags & Q4_IMG_YIELD_FLAG_POWER_DOWN_COPR) ? TRUE : FALSE;
    req.hmx_v2.power_up      = FALSE;
    req.hmx_v2.set_clock     = TRUE;
    req.hmx_v2.pick_default  = TRUE;
    req.hmx_v2.target_corner = (HAP_dcvs_exp_voltage_corner_t)0;
    req.hmx_v2.min_corner    = HAP_DCVS_EXP_VCORNER_MIN;
    req.hmx_v2.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
    (void)HAP_power_set(s->pwr_ctx, &req);

    if (flags & Q4_IMG_YIELD_FLAG_POWER_DOWN_COPR) {
        memset(&req, 0, sizeof(req));
        req.type         = HAP_power_set_HVX;
        req.hvx.power_up = FALSE;
        (void)HAP_power_set(s->pwr_ctx, &req);
    }
}

static void img_probe_hmx_lock(q4_img_session_t *s) {
    s->hmx_available    = 0;
    s->hmx_lock_via_hap = 0;
    s->hmx_lock_rc      = Q4_ERR_HMX_LOCK;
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
}

static uint32_t img_get_clk_mhz(const q4_img_session_t *s) {
    HAP_power_response_t resp;
    memset(&resp, 0, sizeof(resp));
    resp.type = HAP_power_get_clk_Freq;
    if (HAP_power_get(s->pwr_ctx, &resp) == 0) {
        return resp.clkFreqHz / 1000000u;
    }
    return 0u;
}

/* =========================================================================
 * 2. Lazy Pure-HMX Thread-9 Queue (Locks ONLY HMX — NEVER HVX!)
 * ========================================================================= */

static inline int img_raw_hmx_lock(q4_img_session_t *s) {
    return s->hmx_lock_via_hap
         ? HAP_compute_res_hmx_lock(s->vtcm.res_ctx_id)
         : qurt_hmx_lock();
}

static inline void img_raw_hmx_unlock(q4_img_session_t *s) {
    if (s->hmx_lock_via_hap) {
        (void)HAP_compute_res_hmx_unlock(s->vtcm.res_ctx_id);
    } else {
        (void)qurt_hmx_unlock();
    }
}

static void img_hmx_thread_entry(void *arg) {
    q4_img_hmx_queue_t *q = (q4_img_hmx_queue_t *)arg;
    q4_img_session_t   *s = q->sess;
    int      have_hmx = 0;
    uint32_t tail     = 0u;
    uint32_t spins    = 0u;

    for (;;) {
        if (atomic_load_explicit(&q->stop_req, memory_order_acquire)) break;
        uint32_t head = atomic_load_explicit(&q->head, memory_order_acquire);
        if (tail != head) {
            if (atomic_load_explicit(&q->stop_req, memory_order_acquire)) break;
            spins = 0u;
            q4_img_hmx_slot_t slot = q->slots[tail & Q4_IMG_HMX_QUEUE_MASK];
            if (!have_hmx) {
                if (img_raw_hmx_lock(s) != 0) {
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
        if (++spins < Q4_IMG_HMX_POLL_COUNT) {
            __asm__ volatile("pause(#32)" ::: "memory");
            continue;
        }
        if (have_hmx) {
            img_raw_hmx_unlock(s);
            have_hmx = 0;
            atomic_store_explicit(&q->holding_hmx, 0u, memory_order_release);
        }
        atomic_store_explicit(&q->sleeping, 1u, memory_order_seq_cst);
        __asm__ volatile("barrier" ::: "memory");
        uint32_t cur_h = atomic_load_explicit(&q->head, memory_order_seq_cst);
        if (cur_h == tail && !atomic_load_explicit(&q->stop_req, memory_order_seq_cst)) {
            (void)qurt_futex_wait((void *)&q->head, cur_h);
        }
        atomic_store_explicit(&q->sleeping, 0u, memory_order_release);
        if (atomic_load_explicit(&q->stop_req, memory_order_acquire)) break;
        spins = 0u;
    }

    if (have_hmx) {
        img_raw_hmx_unlock(s);
        atomic_store_explicit(&q->holding_hmx, 0u, memory_order_release);
    }
}

static int img_hmx_queue_ensure_started(q4_img_session_t *s) {
    if (!s || !s->hmx_available) return Q4_ERR_HMX_LOCK;
    q4_img_hmx_queue_t *q = &s->hmx_q;
    if (q->started) return Q4_OK;

    q->sess = s;
    atomic_store_explicit(&q->head,        0u, memory_order_relaxed);
    atomic_store_explicit(&q->tail,        0u, memory_order_relaxed);
    atomic_store_explicit(&q->inflight,    0u, memory_order_relaxed);
    atomic_store_explicit(&q->holding_hmx, 0u, memory_order_relaxed);
    atomic_store_explicit(&q->sleeping,    0u, memory_order_relaxed);
    atomic_store_explicit(&q->stop_req,    0u, memory_order_relaxed);
    atomic_store_explicit(&q->last_err,    Q4_OK, memory_order_relaxed);

    q->stack = (uint8_t *)memalign(16u, Q4_IMG_HMX_QUEUE_STACK);
    if (!q->stack) return Q4_ERR_HMX_LOCK;

    qurt_thread_attr_t ta;
    qurt_thread_attr_init(&ta);
    qurt_thread_attr_set_stack_addr(&ta, q->stack);
    qurt_thread_attr_set_stack_size(&ta, Q4_IMG_HMX_QUEUE_STACK);
    qurt_thread_attr_set_priority(&ta, 100u);
    if (qurt_thread_create(&q->tid, &ta, img_hmx_thread_entry, q) != QURT_EOK) {
        free(q->stack);
        q->stack = NULL;
        return Q4_ERR_HMX_LOCK;
    }
    q->started = 1;
    return Q4_OK;
}

static void img_hmx_queue_stop(q4_img_session_t *s) {
    if (!s || !s->hmx_q.started) return;
    q4_img_hmx_queue_t *q = &s->hmx_q;
    (void)q4_img_session_hmx_wait(s);
    atomic_store_explicit(&q->stop_req, 1u, memory_order_seq_cst);
    atomic_fetch_add_explicit(&q->head, 1u, memory_order_seq_cst);
    (void)qurt_futex_wake((void *)&q->head, 2);
    int st = 0;
    (void)qurt_thread_join(q->tid, &st);
    free(q->stack);
    q->stack   = NULL;
    q->started = 0;
}

/* =========================================================================
 * 3. Persistent QuRT HVX 128B Worker Pool + Session Accessors
 * ========================================================================= */

static void img_worker_entry(void *arg) {
    q4_img_worker_t  *w = (q4_img_worker_t *)arg;
    q4_img_session_t *s = w->sess;
    (void)qurt_hvx_lock(QURT_HVX_MODE_128B);

    uint32_t seen = 0u;
    for (;;) {
        uint32_t cur   = atomic_load_explicit(&s->job_epoch, memory_order_acquire);
        uint32_t spins = 0u;
        while (cur == seen) {
            if (atomic_load_explicit(&s->pool_stop, memory_order_acquire)) goto out;
            if (++spins > 65536u) {
                atomic_fetch_add_explicit(&s->n_sleepers, 1u, memory_order_seq_cst);
                cur = atomic_load_explicit(&s->job_epoch, memory_order_seq_cst);
                if (cur == seen && !atomic_load_explicit(&s->pool_stop, memory_order_seq_cst)) {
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
        if (atomic_load_explicit(&s->pool_stop, memory_order_acquire)) goto out;
        q4_work_fn_t fn  = s->job_fn;
        void        *a   = s->job_arg;
        if (fn) fn(a, w->worker_id, s->n_workers);
        atomic_fetch_add_explicit(&s->job_done, 1u, memory_order_release);
    }

out:
    (void)qurt_hvx_unlock();
}

static void img_pool_stop(q4_img_session_t *s) {
    if (!s || !s->pool_started) return;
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
    s->n_workers    = 0u;
}

static int img_pool_start(q4_img_session_t *s, uint32_t n_workers) {
    img_pool_stop(s);
    if (n_workers < 1u) n_workers = 1u;
    if (n_workers > Q4_IMG_MAX_WORKERS) n_workers = Q4_IMG_MAX_WORKERS;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
    {
        uint32_t max_hvx = s->hvx_128b_units ? s->hvx_128b_units : 6u;
        if (n_workers > max_hvx) n_workers = max_hvx;
    }
#endif
    atomic_store(&s->job_epoch,  0u);
    atomic_store(&s->job_done,   0u);
    atomic_store(&s->n_sleepers, 0u);
    atomic_store(&s->pool_stop,  0u);
    s->job_fn    = NULL;
    s->job_arg   = NULL;
    s->n_workers = n_workers;

    for (uint32_t i = 1u; i < n_workers; i++) {
        q4_img_worker_t *w = &s->workers[i];
        w->sess      = s;
        w->worker_id = i;
        w->stack     = (uint8_t *)memalign(16u, Q4_IMG_WORKER_STACK_BYTES);
        if (!w->stack) {
            s->n_workers    = i;
            s->pool_started = 1;
            img_pool_stop(s);
            return Q4_ERR_INTERNAL;
        }
        qurt_thread_attr_t ta;
        qurt_thread_attr_init(&ta);
        qurt_thread_attr_set_stack_addr(&ta, w->stack);
        qurt_thread_attr_set_stack_size(&ta, Q4_IMG_WORKER_STACK_BYTES);
        qurt_thread_attr_set_priority(&ta, 100u);
        if (qurt_thread_create(&w->tid, &ta, img_worker_entry, w) != QURT_EOK) {
            free(w->stack);
            w->stack        = NULL;
            s->n_workers    = i;
            s->pool_started = 1;
            img_pool_stop(s);
            return Q4_ERR_INTERNAL;
        }
    }
    s->pool_started = 1;
    return Q4_OK;
}

void q4_img_pool_dispatch(q4_img_session_t *s, q4_work_fn_t fn, void *arg) {
    if (!s || !fn) return;
    if (!s->pool_started || s->n_workers <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    s->job_fn  = fn;
    s->job_arg = arg;
    atomic_store_explicit(&s->job_done, 0u, memory_order_release);
    atomic_fetch_add_explicit(&s->job_epoch, 1u, memory_order_seq_cst);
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

uint32_t q4_img_session_n_workers(const q4_img_session_t *s) {
    return (s && s->pool_started && s->n_workers > 0u) ? s->n_workers : 1u;
}
q4_vtcm_arena_t *q4_img_session_vtcm(q4_img_session_t *s) { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_img_session_dma(q4_img_session_t *s)  { return s ? &s->dma  : NULL; }
int q4_img_session_hmx_available(const q4_img_session_t *s) { return (s && s->hmx_available) ? 1 : 0; }
uint8_t *q4_img_session_worker_scr(q4_img_session_t *s, uint32_t wid) {
    if (!s || !s->worker_scr_pool || wid >= Q4_IMG_MAX_WORKERS) return NULL;
    return s->worker_scr_pool + (size_t)wid * s->worker_scr_stride;
}
uint32_t q4_img_session_worker_scr_bytes(const q4_img_session_t *s) {
    return s ? s->worker_scr_stride : 0u;
}

int q4_img_session_hmx_submit(q4_img_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    if (!s || !fn || !s->hmx_available) return Q4_ERR_HMX_LOCK;
    int rc = img_hmx_queue_ensure_started(s);
    if (rc != Q4_OK) return rc;
    q4_img_hmx_queue_t *q = &s->hmx_q;
    uint32_t h = atomic_load_explicit(&q->head, memory_order_relaxed);
    while ((h - atomic_load_explicit(&q->tail, memory_order_acquire)) >= Q4_IMG_HMX_QUEUE_CAP) {
        __asm__ volatile("pause(#8)" ::: "memory");
    }
    q->slots[h & Q4_IMG_HMX_QUEUE_MASK].fn  = fn;
    q->slots[h & Q4_IMG_HMX_QUEUE_MASK].arg = arg;
    q4_hmx_syncht();
    atomic_fetch_add_explicit(&q->inflight, 1u, memory_order_release);
    atomic_store_explicit(&q->head, h + 1u, memory_order_seq_cst);
    __asm__ volatile("barrier" ::: "memory");
    if (__builtin_expect(atomic_load_explicit(&q->sleeping, memory_order_seq_cst) != 0u, 0)) {
        (void)qurt_futex_wake((void *)&q->head, 1);
    }
    return Q4_OK;
}

int q4_img_session_hmx_wait(q4_img_session_t *s) {
    if (!s || !s->hmx_q.started) return Q4_OK;
    q4_img_hmx_queue_t *q = &s->hmx_q;
    while (atomic_load_explicit(&q->inflight, memory_order_acquire) != 0u) {
        __asm__ volatile("pause(#8)" ::: "memory");
    }
    return atomic_exchange_explicit(&q->last_err, Q4_OK, memory_order_acq_rel);
}

int q4_img_session_is_yielded(const q4_img_session_t *s) {
    return (s && atomic_load_explicit(&s->yield_state, memory_order_acquire) != 0u) ? 1 : 0;
}

int q4_img_session_should_yield(q4_img_session_t *s) {
    if (!s) return 0;
    uint32_t pf = atomic_load_explicit(&s->preempt_flags, memory_order_relaxed);
    if (__builtin_expect((pf & Q4_IMG_PREEMPT_CANCEL) != 0u, 0)) return 1;
    uint32_t va32 = atomic_load_explicit(&s->preempt_ctrl_va32, memory_order_acquire);
    if (__builtin_expect(va32 == 0u, 1)) return 0;
    const void *p = (const void *)(uintptr_t)va32;
    q4_dcache_invalidate(p, 128u);
    q4_hmx_syncht();
    uint32_t v = __atomic_load_n((const uint32_t *)p, __ATOMIC_ACQUIRE);
    if (__builtin_expect((v & Q4_IMG_PREEMPT_CANCEL) != 0u, 0)) {
        if ((v & Q4_IMG_PREEMPT_AUTO_YIELD) != 0u) {
            atomic_fetch_or_explicit(&s->preempt_flags, Q4_IMG_PREEMPT_AUTO_YIELD,
                                     memory_order_release);
        }
        return 1;
    }
    return 0;
}

int q4_img_session_yield_vtcm(q4_img_session_t *s, uint32_t flags,
                              uint32_t *out_released_bytes) {
    if (out_released_bytes) *out_released_bytes = 0u;
    if (!s) return Q4_ERR_INVALID_ARG;

    for (;;) {
        uint32_t st = atomic_load_explicit(&s->yield_state, memory_order_acquire);
        if (st == 2u) return Q4_OK; /* Already cleanly yielded (idempotent) */
        if (st == 1u) {
            __asm__ volatile("pause(#32)" ::: "memory");
            continue;
        }
        if (atomic_compare_exchange_weak_explicit(&s->yield_state, &st, 1u,
                                                  memory_order_acq_rel,
                                                  memory_order_acquire)) {
            break;
        }
    }

    if ((flags & Q4_IMG_YIELD_FLAG_FORCE_CANCEL) != 0u ||
        atomic_load_explicit(&s->active_ops, memory_order_acquire) > 0u) {
        atomic_fetch_or_explicit(&s->preempt_flags, Q4_IMG_PREEMPT_CANCEL,
                                 memory_order_release);
    }

    /* Wait for any in-flight compute RPC to retire at its outer sub-stage boundary
     * before reclaiming VTCM/HMX/HVX (bounded ~1 s pcycle watchdog, never strands). */
    const uint64_t t0 = HAP_perf_get_pcycles();
    while (atomic_load_explicit(&s->active_ops, memory_order_acquire) != 0u) {
        if ((HAP_perf_get_pcycles() - t0) > 2000000000ULL) {
            /* Clear Q4_IMG_PREEMPT_CANCEL so timed-out yield does not permanently latch cancel. */
            atomic_fetch_and_explicit(&s->preempt_flags, ~Q4_IMG_PREEMPT_CANCEL,
                                      memory_order_release);
            atomic_store_explicit(&s->yield_state, 0u, memory_order_release);
            return Q4_ERR_TIMEOUT;
        }
        __asm__ volatile("pause(#64)" ::: "memory");
    }

    /* Deterministic zero-leak teardown: unlock HMX, unlock worker HVX, drain/destroy uDMA,
     * release 8 MiB VTCM, drop clocks to idle; preserve all DMA-BUF ext_maps & worker_scr! */
    img_hmx_queue_stop(s);
    img_pool_stop(s);
    if (s->dma.udma_enabled && qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK) {
        (void)q4_dma_wait_all(&s->dma);
        (void)qurt_hvx_unlock();
    }
    q4_dma_destroy(&s->dma);

    const uint32_t rel = s->vtcm.usable_size;
    q4_vtcm_release(&s->vtcm);
    s->hmx_available    = 0;
    s->hmx_lock_via_hap = 0;
    s->hmx_lock_rc      = Q4_ERR_HMX_LOCK;
    img_set_power_idle(s, flags);

    atomic_store_explicit(&s->yield_state, 2u, memory_order_release);
    if (out_released_bytes) *out_released_bytes = rel;
    return Q4_OK;
}

int q4_img_session_resume_vtcm(q4_img_session_t *s, uint32_t flags,
                               uint32_t *out_locked_bytes, int32_t *out_hmx_rc) {
    (void)flags;
    if (out_locked_bytes) *out_locked_bytes = 0u;
    if (out_hmx_rc)       *out_hmx_rc       = Q4_ERR_HMX_LOCK;
    if (!s) return Q4_ERR_INVALID_ARG;

    for (;;) {
        uint32_t st = atomic_load_explicit(&s->yield_state, memory_order_acquire);
        if (st == 0u) {
            atomic_fetch_and_explicit(&s->preempt_flags,
                                      ~(Q4_IMG_PREEMPT_CANCEL | Q4_IMG_PREEMPT_AUTO_YIELD),
                                      memory_order_release);
            if (out_locked_bytes) *out_locked_bytes = s->vtcm.usable_size;
            if (out_hmx_rc)       *out_hmx_rc       = s->hmx_lock_rc;
            return Q4_OK;
        }
        if (st == 1u) {
            __asm__ volatile("pause(#32)" ::: "memory");
            continue;
        }
        if (atomic_compare_exchange_weak_explicit(&s->yield_state, &st, 1u,
                                                  memory_order_acq_rel,
                                                  memory_order_acquire)) {
            break;
        }
    }

    s->power_rc = img_set_power_turbo(s);
    int vrc = q4_vtcm_acquire(&s->vtcm, 0u, 1024u * 1024u, 1);
    if (vrc != Q4_OK || s->vtcm.usable_size == 0u || !s->vtcm.overlay_base) {
        q4_vtcm_release(&s->vtcm);
        img_set_power_idle(s, 0u);
        atomic_store_explicit(&s->yield_state, 2u, memory_order_release);
        return Q4_ERR_OOM_VTCM;
    }

    q4_dma_init(&s->dma, 128u, 1);
    img_probe_hmx_lock(s);
    (void)img_pool_start(s, s->target_workers ? s->target_workers : 8u);
    atomic_fetch_and_explicit(&s->preempt_flags,
                              ~(Q4_IMG_PREEMPT_CANCEL | Q4_IMG_PREEMPT_AUTO_YIELD),
                              memory_order_release);
    atomic_store_explicit(&s->yield_state, 0u, memory_order_release);

    if (out_locked_bytes) *out_locked_bytes = s->vtcm.usable_size;
    if (out_hmx_rc)       *out_hmx_rc       = s->hmx_lock_rc;
    return Q4_OK;
}

/* =========================================================================
 * 4. 32-bit T1 & 40-bit dma40 Extended-VA Mapping Helpers
 * ========================================================================= */

static int img_smmu_reclaim_cb(void *user, int32_t fd, uint64_t dsp_va,
                               uint64_t len, uint8_t is_ext40) {
    q4_img_session_t *s = (q4_img_session_t *)user;
    int rc = -1;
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
    if (rc == 0 && s) {
        for (uint32_t i = 0u; i < Q4_IMG_MAX_EXT_MAPS; i++) {
            q4_img_ext_map_t *e = &s->ext_maps[i];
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

static void img_ext_map_record(q4_img_session_t *s, int32_t fd, uint64_t va,
                               uint64_t len, uint8_t needs_unmap, uint8_t is_wb) {
    if (!s || fd < 0 || va == 0ULL) return;
    int free_idx = -1;
    for (uint32_t i = 0u; i < Q4_IMG_MAX_EXT_MAPS; i++) {
        if (s->ext_maps[i].in_use && s->ext_maps[i].fd == fd) {
            if (s->ext_maps[i].quarantined) return; /* never overwrite quarantined slot */
            s->ext_maps[i].dsp_va      = va;
            s->ext_maps[i].len         = len;
            s->ext_maps[i].needs_unmap = needs_unmap;
            s->ext_maps[i].is_wb       = is_wb;
            return;
        }
        if (!s->ext_maps[i].in_use && free_idx < 0) free_idx = (int)i;
    }
    if (free_idx >= 0) {
        q4_img_ext_map_t *e = &s->ext_maps[free_idx];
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

static void img_ext_unmap_all(q4_img_session_t *s) {
    if (!s) return;
    (void)q4_smmu_quarantine_try_reclaim(&s->smmu_q, img_smmu_reclaim_cb, s);
    for (uint32_t i = 0u; i < Q4_IMG_MAX_EXT_MAPS; i++) {
        q4_img_ext_map_t *e = &s->ext_maps[i];
        if (!e->in_use) continue;
        /* Single-owner rule: entries owned by smmu_q have needs_unmap==0; do not double-unmap! */
        if (e->quarantined && !e->needs_unmap) continue;
        int rc = 0;
        if (e->needs_unmap && HAP_mem_request && e->dsp_va != 0ULL && e->len > 0ULL) {
            HAP_mem_req_payload_t p;
            memset(&p, 0, sizeof(p));
            p.request_id    = HAP_MEM_UNMAP;
            p.munmap.dsp_va = e->dsp_va;
            p.munmap.len    = e->len;
            rc = HAP_mem_request(&p);
        }
        if (rc != 0) {
            int tracked = q4_smmu_quarantine_add(&s->smmu_q, e->fd, e->dsp_va, e->len, (int32_t)rc, 1u);
            e->quarantined   = 1u;
            e->last_unmap_rc = rc;
            e->needs_unmap   = tracked ? 0u : 1u;
        } else {
            memset(e, 0, sizeof(*e));
        }
    }
}

/* =========================================================================
 * 5. DiT & Text Encoder Block Orchestration Helpers
 * ========================================================================= */

typedef struct {
    uint8_t *base;
    size_t   cap;
    size_t   off;
} img_arena_t;

static float *img_arena_alloc_f32(img_arena_t *a, size_t n_floats) {
    size_t bytes = 0u, off = 0u;
    if (!a || !q4_img_mul_size(n_floats, sizeof(float), &bytes)) return NULL;
    if (!q4_img_align_size(a->off, 128u, &off)) return NULL;
    if (off > a->cap || bytes > a->cap - off) return NULL;
    float *p = (float *)(a->base + off);
    a->off = off + bytes;
    return p;
}

static float *img_arena_alloc_f32_2d(img_arena_t *a, size_t n_a, size_t n_b) {
    size_t ne = 0u;
    if (!q4_img_mul_size(n_a, n_b, &ne)) return NULL;
    return img_arena_alloc_f32(a, ne);
}

typedef struct {
    float       *dst;
    const float *src;
    const float *w;
    uint32_t     n_rows;
    uint32_t     d;
    float        eps;
    int          plus_one;
    int          use_ref;
} img_rmsnorm_job_t;

static void img_rmsnorm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_rmsnorm_job_t *j = (const img_rmsnorm_job_t *)arg;
    const float inv_d = 1.0f / (float)j->d;
    for (uint32_t r = wid; r < j->n_rows; r += nw) {
        float       *dr = j->dst + (size_t)r * j->d;
        const float *sr = j->src + (size_t)r * j->d;
        if (!j->use_ref && (j->d & 31u) == 0u) {
            if (j->plus_one) q4_hvx_rmsnorm_p1_f32_v81(dr, sr, j->w, j->d, inv_d, j->eps);
            else             q4_hvx_rmsnorm_f32_v81(dr, sr, j->w, j->d, inv_d, j->eps);
            continue;
        }
        double ss = 0.0;
        for (uint32_t i = 0u; i < j->d; i++) ss += (double)sr[i] * (double)sr[i];
        float inv = 1.0f / sqrtf((float)(ss / (double)j->d) + j->eps);
        for (uint32_t i = 0u; i < j->d; i++) {
            float wi = j->plus_one ? (1.0f + j->w[i]) : j->w[i];
            dr[i] = sr[i] * inv * wi;
        }
    }
}

typedef struct {
    float       *x;
    const float *w;
    uint32_t     n_heads;
    float        eps;
    uint32_t     plus_one;
    int          use_ref;
} img_qk_norm_job_t;

static void img_qk_norm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_qk_norm_job_t *j = (const img_qk_norm_job_t *)arg;
    const uint32_t hpw = (j->n_heads + nw - 1u) / nw;
    const uint32_t h0  = wid * hpw;
    if (h0 >= j->n_heads) return;
    const uint32_t h1  = (h0 + hpw < j->n_heads) ? (h0 + hpw) : j->n_heads;
    const uint32_t cnt = h1 - h0;
    if (!j->use_ref) {
        q4_img_hvx_qk_rmsnorm_hd128_f32_v81(j->x + (size_t)h0 * 128u, j->w,
                                            cnt, j->eps, j->plus_one);
        return;
    }
    for (uint32_t h = h0; h < h1; h++) {
        float *xr = j->x + (size_t)h * 128u;
        double ss = 0.0;
        for (uint32_t i = 0u; i < 128u; i++) ss += (double)xr[i] * (double)xr[i];
        float inv = 1.0f / sqrtf((float)(ss / 128.0) + j->eps);
        for (uint32_t i = 0u; i < 128u; i++) {
            float wi = j->plus_one ? (1.0f + j->w[i]) : j->w[i];
            xr[i] = xr[i] * inv * wi;
        }
    }
}

typedef struct {
    const float *src;
    float       *dst;
    uint32_t     n_tok;
    uint32_t     src_stride;
    uint32_t     dst_stride;
    uint32_t     src_off;
    uint32_t     dst_off;
    uint32_t     copy_len;
} img_slice_copy_job_t;

static void img_slice_copy_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_slice_copy_job_t *j = (const img_slice_copy_job_t *)arg;
    for (uint32_t t = wid; t < j->n_tok; t += nw) {
        memcpy(j->dst + (size_t)t * j->dst_stride + j->dst_off,
               j->src + (size_t)t * j->src_stride + j->src_off,
               (size_t)j->copy_len * sizeof(float));
    }
}

typedef struct {
    const float *gate_up;
    float       *out;
    uint32_t     n_tok;
    uint32_t     mlp_dim;
    uint32_t     src_stride;
    uint32_t     gate_off;
    uint32_t     up_off;
    uint32_t     dst_stride;
    uint32_t     dst_off;
    int          use_ref;
} img_swiglu_job_t;

static void img_swiglu_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_swiglu_job_t *j = (const img_swiglu_job_t *)arg;
    const uint32_t d_str = j->dst_stride ? j->dst_stride : j->mlp_dim;
    for (uint32_t t = wid; t < j->n_tok; t += nw) {
        const float *g = j->gate_up + (size_t)t * j->src_stride + j->gate_off;
        const float *u = j->gate_up + (size_t)t * j->src_stride + j->up_off;
        float       *o = j->out     + (size_t)t * d_str + j->dst_off;
        if (o != g) memcpy(o, g, (size_t)j->mlp_dim * sizeof(float));
        if (!j->use_ref && (j->mlp_dim & 31u) == 0u &&
            (((uintptr_t)o | (uintptr_t)u) & 127u) == 0u) {
            q4_hvx_silu_mul_f32_v81(o, u, j->mlp_dim);
            continue;
        }
        for (uint32_t i = 0u; i < j->mlp_dim; i++) {
            float gv = o[i];
            float s  = gv / (1.0f + expf(-gv));
            o[i] = s * u[i];
        }
    }
}

typedef struct {
    float       *dst;
    const float *x_in;
    const float *add;
    uint32_t     n_elems;
    int          use_ref;
} img_vec_add_job_t;

static void img_vec_add_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_vec_add_job_t *j = (const img_vec_add_job_t *)arg;
    uint32_t chunk = ((j->n_elems + nw - 1u) / nw + 31u) & ~31u;
    uint32_t i0 = wid * chunk;
    if (i0 >= j->n_elems) return;
    uint32_t i1 = (i0 + chunk < j->n_elems) ? (i0 + chunk) : j->n_elems;
    uint32_t n  = i1 - i0;
    if (!j->use_ref && (n & 31u) == 0u &&
        (((uintptr_t)(j->dst + i0) | (uintptr_t)(j->x_in + i0) |
          (uintptr_t)(j->add + i0)) & 127u) == 0u) {
        q4_hvx_vec_add_f32_v81(j->dst + i0, j->x_in + i0, j->add + i0, n);
        return;
    }
    for (uint32_t i = i0; i < i1; i++) j->dst[i] = j->x_in[i] + j->add[i];
}

typedef struct {
    float       *dst;
    const float *x_in;
    const float *gate;
    const float *y;
    uint32_t     n_tok;
    uint32_t     H;
    int          use_ref;
} img_gate_res_out_job_t;

static void img_gate_res_out_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_gate_res_out_job_t *j = (const img_gate_res_out_job_t *)arg;
    for (uint32_t t = wid; t < j->n_tok; t += nw) {
        float       *dr = j->dst  + (size_t)t * j->H;
        const float *xr = j->x_in + (size_t)t * j->H;
        const float *yr = j->y    + (size_t)t * j->H;
        if (!j->use_ref && (j->H & 31u) == 0u) {
            if (dr == xr) {
                q4_hvx_gate_res_add_f32_v81(dr, j->gate, yr, j->H);
            } else {
                q4_img_hvx_gate_res_add_out_f32_v81(dr, xr, j->gate, yr, j->H);
            }
            continue;
        }
        for (uint32_t d = 0u; d < j->H; d++) dr[d] = xr[d] + j->gate[d] * yr[d];
    }
}

typedef struct {
    float       *dst;
    const float *src;
    uint32_t     n_elems;
    int          use_ref;
} img_copy_f32_job_t;

static void img_copy_f32_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_copy_f32_job_t *j = (const img_copy_f32_job_t *)arg;
    uint32_t chunk = ((j->n_elems + nw - 1u) / nw + 31u) & ~31u;
    uint32_t i0 = wid * chunk;
    if (i0 >= j->n_elems) return;
    uint32_t i1 = (i0 + chunk < j->n_elems) ? (i0 + chunk) : j->n_elems;
    uint32_t n  = i1 - i0;
    if (!j->use_ref && (n & 31u) == 0u) {
        q4_img_hvx_copy_f32_v81(j->dst + i0, j->src + i0, n);
        return;
    }
    memcpy(j->dst + i0, j->src + i0, (size_t)n * sizeof(float));
}

static int img_run_gemm_helper(q4_img_session_t *s, const q4_img_weight_ref_t *w,
                               const float *x, float *y, uint32_t m, uint32_t flags) {
    q4_img_gemm_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.w        = *w;
    gp.x_va     = (uint64_t)(uintptr_t)x;
    gp.y_va     = (uint64_t)(uintptr_t)y;
    gp.m_tokens = m;
    gp.y_stride = w->n_rows;
    gp.flags    = flags;
    return q4_img_gemm_run(s, &gp);
}

static int img_run_adaln_helper(q4_img_session_t *s, float *dst, const float *x,
                                const float *shift, const float *scale, const float *gate,
                                uint32_t n_tok, uint32_t hidden, float eps,
                                uint32_t op_kind, uint32_t flags) {
    q4_img_adaln_params_t ap;
    memset(&ap, 0, sizeof(ap));
    ap.dst_va      = (uint64_t)(uintptr_t)dst;
    ap.x_va        = (uint64_t)(uintptr_t)x;
    ap.shift_va    = (uint64_t)(uintptr_t)shift;
    ap.scale_va    = (uint64_t)(uintptr_t)scale;
    ap.gate_va     = (uint64_t)(uintptr_t)gate;
    ap.n_tok       = n_tok;
    ap.hidden_size = hidden;
    ap.eps         = eps;
    ap.op_kind     = op_kind;
    ap.per_tok_mod = 0u;
    ap.flags       = flags;
    return q4_img_adaln_run(s, &ap);
}

static int img_exec_double_block(q4_img_session_t *s, const q4_img_double_block_params_t *p) {
    const uint32_t H     = p->hidden_size;
    const uint32_t M_mlp = p->mlp_dim;
    const uint32_t n_img = p->n_img;
    const uint32_t n_txt = p->n_txt;
    if (n_txt > UINT32_MAX - n_img) return Q4_ERR_INVALID_ARG;
    const uint32_t n_tot = n_txt + n_img;
    if (H == 0u || M_mlp == 0u || n_tot == 0u || p->head_dim != 128u ||
        (uint64_t)p->n_heads * 128ULL != (uint64_t)H ||
        n_tot > UINT32_MAX / p->n_heads ||
        3ULL * (uint64_t)H > (uint64_t)UINT32_MAX ||
        2ULL * (uint64_t)M_mlp > (uint64_t)UINT32_MAX ||
        !p->scratch_va ||
        (n_img > 0u && (!p->img_va || !p->mod_img_va)) ||
        (n_txt > 0u && (!p->txt_va || !p->mod_txt_va))) {
        return Q4_ERR_INVALID_ARG;
    }

    size_t txt_bytes = 0u, img_bytes = 0u;
    if ((n_txt > 0u && !q4_img_f32_bytes(n_txt, H, &txt_bytes)) ||
        (n_img > 0u && !q4_img_f32_bytes(n_img, H, &img_bytes))) {
        return Q4_ERR_INVALID_ARG;
    }

    const size_t scr_cap = ((uint64_t)p->scratch_bytes > (uint64_t)SIZE_MAX)
                         ? SIZE_MAX : (size_t)p->scratch_bytes;
    img_arena_t ar = { (uint8_t *)(uintptr_t)p->scratch_va, scr_cap, 0u };
    float *q_all   = img_arena_alloc_f32_2d(&ar, (size_t)n_tot, (size_t)H);
    float *k_all   = img_arena_alloc_f32_2d(&ar, (size_t)n_tot, (size_t)H);
    float *v_all   = img_arena_alloc_f32_2d(&ar, (size_t)n_tot, (size_t)H);
    float *o_all   = img_arena_alloc_f32_2d(&ar, (size_t)n_tot, (size_t)H);
    const size_t max_tok = (n_img > n_txt) ? (size_t)n_img : (size_t)n_txt;
    float *mod_buf = img_arena_alloc_f32_2d(&ar, max_tok, (size_t)H);
    float *qkv_tmp = img_arena_alloc_f32_2d(&ar, max_tok, (size_t)(3u * H));
    float *mlp_up  = img_arena_alloc_f32_2d(&ar, max_tok, (size_t)(2u * M_mlp));
    float *mlp_act = img_arena_alloc_f32_2d(&ar, max_tok, (size_t)M_mlp);
    if (!q_all || !k_all || !v_all || !o_all || !mod_buf || !qkv_tmp || !mlp_up || !mlp_act) {
        return Q4_ERR_INVALID_ARG;
    }

    float       *img      = (float       *)(uintptr_t)p->img_va;
    float       *txt      = (float       *)(uintptr_t)p->txt_va;
    const float *mod_img  = (const float *)(uintptr_t)p->mod_img_va;
    const float *mod_txt  = (const float *)(uintptr_t)p->mod_txt_va;
    const int    use_ref  = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    const int    norm_p1  = (p->flags & Q4_IMG_OP_FLAG_NORM_P1) ? 1 : 0;
    const uint32_t op_f   = use_ref ? Q4_IMG_OP_FLAG_REF_C : 0u;
    int rc = Q4_OK;

    /* 1. Text stream AdaLN-Zero(1) + zero-copy split3 QKV into [0 .. n_txt-1] */
    if (n_txt > 0u) {
        rc = img_run_adaln_helper(s, mod_buf, txt, mod_txt + 0u * H, mod_txt + 1u * H, NULL,
                                  n_txt, H, p->norm_eps, 0u, op_f);
        if (rc != Q4_OK) return rc;
        if ((H & 63u) == 0u && p->w_txt_qkv.n_rows == 3u * H) {
            q4_img_gemm_params_t gp;
            memset(&gp, 0, sizeof(gp));
            gp.w        = p->w_txt_qkv;
            gp.x_va     = (uint64_t)(uintptr_t)mod_buf;
            gp.m_tokens = n_txt;
            gp.y_stride = 3u * H;
            gp.flags    = op_f;
            rc = q4_img_gemm_run_split3(s, &gp, q_all, k_all, v_all, H);
            if (rc != Q4_OK) return rc;
        } else {
            rc = img_run_gemm_helper(s, &p->w_txt_qkv, mod_buf, qkv_tmp, n_txt, op_f);
            if (rc != Q4_OK) return rc;
            img_slice_copy_job_t cj = { qkv_tmp, q_all, n_txt, 3u * H, H, 0u * H, 0u, H };
            q4_img_pool_dispatch(s, img_slice_copy_worker, &cj);
            cj.dst = k_all; cj.src_off = 1u * H; q4_img_pool_dispatch(s, img_slice_copy_worker, &cj);
            cj.dst = v_all; cj.src_off = 2u * H; q4_img_pool_dispatch(s, img_slice_copy_worker, &cj);
        }
        if (p->txt_q_norm_va) {
            img_qk_norm_job_t rj = { q_all, (const float *)(uintptr_t)p->txt_q_norm_va,
                                     n_txt * p->n_heads, p->norm_eps, (uint32_t)norm_p1, use_ref };
            q4_img_pool_dispatch(s, img_qk_norm_worker, &rj);
        }
        if (p->txt_k_norm_va) {
            img_qk_norm_job_t rj = { k_all, (const float *)(uintptr_t)p->txt_k_norm_va,
                                     n_txt * p->n_heads, p->norm_eps, (uint32_t)norm_p1, use_ref };
            q4_img_pool_dispatch(s, img_qk_norm_worker, &rj);
        }
    }

    /* 2. Image stream AdaLN-Zero(1) + zero-copy split3 QKV into [n_txt .. n_tot-1] */
    if (__builtin_expect(q4_img_session_should_yield(s) != 0, 0)) return Q4_IMG_ERR_PREEMPTED;
    if (n_img > 0u) {
        rc = img_run_adaln_helper(s, mod_buf, img, mod_img + 0u * H, mod_img + 1u * H, NULL,
                                  n_img, H, p->norm_eps, 0u, op_f);
        if (rc != Q4_OK) return rc;
        float *q_img = q_all + (size_t)n_txt * H;
        float *k_img = k_all + (size_t)n_txt * H;
        float *v_img = v_all + (size_t)n_txt * H;
        if ((H & 63u) == 0u && p->w_img_qkv.n_rows == 3u * H) {
            q4_img_gemm_params_t gp;
            memset(&gp, 0, sizeof(gp));
            gp.w        = p->w_img_qkv;
            gp.x_va     = (uint64_t)(uintptr_t)mod_buf;
            gp.m_tokens = n_img;
            gp.y_stride = 3u * H;
            gp.flags    = op_f;
            rc = q4_img_gemm_run_split3(s, &gp, q_img, k_img, v_img, H);
            if (rc != Q4_OK) return rc;
        } else {
            rc = img_run_gemm_helper(s, &p->w_img_qkv, mod_buf, qkv_tmp, n_img, op_f);
            if (rc != Q4_OK) return rc;
            img_slice_copy_job_t cj = { qkv_tmp, q_img, n_img, 3u * H, H, 0u * H, 0u, H };
            q4_img_pool_dispatch(s, img_slice_copy_worker, &cj);
            cj.dst = k_img; cj.src_off = 1u * H; q4_img_pool_dispatch(s, img_slice_copy_worker, &cj);
            cj.dst = v_img; cj.src_off = 2u * H; q4_img_pool_dispatch(s, img_slice_copy_worker, &cj);
        }
        if (p->img_q_norm_va) {
            img_qk_norm_job_t rj = { q_img, (const float *)(uintptr_t)p->img_q_norm_va,
                                     n_img * p->n_heads, p->norm_eps, (uint32_t)norm_p1, use_ref };
            q4_img_pool_dispatch(s, img_qk_norm_worker, &rj);
        }
        if (p->img_k_norm_va) {
            img_qk_norm_job_t rj = { k_img, (const float *)(uintptr_t)p->img_k_norm_va,
                                     n_img * p->n_heads, p->norm_eps, (uint32_t)norm_p1, use_ref };
            q4_img_pool_dispatch(s, img_qk_norm_worker, &rj);
        }
    }

    /* 3. Joint N-axis mRoPE on Q_all and K_all */
    if (p->cos_va && p->sin_va) {
        q4_img_mrope_params_t mp;
        memset(&mp, 0, sizeof(mp));
        mp.cos_va  = p->cos_va;
        mp.sin_va  = p->sin_va;
        mp.n_tok   = n_tot;
        mp.n_heads = p->n_heads;
        mp.is_neox = 0u;
        mp.flags   = op_f;
        mp.x_va = (uint64_t)(uintptr_t)q_all;
        rc = q4_img_mrope_run(s, &mp);
        if (rc != Q4_OK) return rc;
        mp.x_va = (uint64_t)(uintptr_t)k_all;
        rc = q4_img_mrope_run(s, &mp);
        if (rc != Q4_OK) return rc;
    }

    /* 4. Joint Bidirectional HMX FlashAttention */
    if (__builtin_expect(q4_img_session_should_yield(s) != 0, 0)) return Q4_IMG_ERR_PREEMPTED;
    q4_img_attn_params_t att;
    memset(&att, 0, sizeof(att));
    att.q_va       = (uint64_t)(uintptr_t)q_all;
    att.k_va       = (uint64_t)(uintptr_t)k_all;
    att.v_va       = (uint64_t)(uintptr_t)v_all;
    att.o_va       = (uint64_t)(uintptr_t)o_all;
    att.n_q        = n_tot;
    att.n_kv       = n_tot;
    att.n_heads    = p->n_heads;
    att.n_kv_heads = p->n_heads;
    att.head_dim   = 128u;
    att.mode       = Q4_IMG_ATTN_FULL;
    att.flags      = op_f | (p->flags & IMG_ATTN_FLAG_SAGE_INT8_QK);
    rc = q4_img_attn_run(s, &att);
    if (rc != Q4_OK) return rc;

    /* 5. Output proj + out-of-place gate1 residual + AdaLN(2) + fused SwiGLU MLP + gate2 residual.
     * Stage txt_work in dead q_all and img_work in dead k_all (both >= n_tot*H, 128B-aligned)
     * so neither caller txt nor caller img is mutated if preempted or errored mid-Stage-5.
     * Out-of-place HVX gate_res_add eliminates 3 of 4 scalar DDR memcpys; final txt commit
     * (when n_img > 0) uses 8-thread HVX vector copy. */
    (void)txt_bytes;
    (void)img_bytes;
    if (__builtin_expect(q4_img_session_should_yield(s) != 0, 0)) return Q4_IMG_ERR_PREEMPTED;
    float *txt_work = q_all;
    float *img_work = k_all;
    if (n_txt > 0u) {
        rc = img_run_gemm_helper(s, &p->w_txt_proj, o_all, mod_buf, n_txt, op_f);
        if (rc != Q4_OK) return rc;
        {
            img_gate_res_out_job_t gj = { txt_work, txt, mod_txt + 2u * H, mod_buf, n_txt, H, use_ref };
            q4_img_pool_dispatch(s, img_gate_res_out_worker, &gj);
        }
        rc = img_run_adaln_helper(s, mod_buf, txt_work, mod_txt + 3u * H, mod_txt + 4u * H, NULL,
                                  n_txt, H, p->norm_eps, 0u, op_f);
        if (rc != Q4_OK) return rc;
        const int fuse_txt_up = ((M_mlp & 63u) == 0u && p->w_txt_mlp_up.n_rows == 2u * M_mlp &&
                                 !(p->w_txt_mlp_up.flags & Q4_IMG_TFLAG_HAS_SVD_LOWRANK) &&
                                 (p->w_txt_mlp_up.qtype == Q4_IMG_QT_FP8_E4M3 ||
                                  p->w_txt_mlp_up.qtype == Q4_QT_BF16         ||
                                  p->w_txt_mlp_up.qtype == Q4_QT_F32          ||
                                  (p->w_txt_mlp_up.qtype == Q4_QT_HVX_Q8_G64 &&
                                   (p->w_txt_mlp_up.layout_mode == Q4_LAYOUT_ROW_MAJOR || n_txt >= 32u))))
                                ? 1 : 0;
        if (fuse_txt_up) {
            q4_img_gemm_multi_out_t mouts[2];
            memset(mouts, 0, sizeof(mouts));
            rc = q4_img_gemm_prep_rowslice_out(&p->w_txt_mlp_up, 0u, M_mlp, &mouts[0]);
            if (rc == Q4_OK) rc = q4_img_gemm_prep_rowslice_out(&p->w_txt_mlp_up, M_mlp, M_mlp, &mouts[1]);
            if (rc != Q4_OK) return rc;
            mouts[0].y = mlp_act; mouts[0].y_stride = M_mlp; mouts[0].epilogue_mul = 1.0f;
            mouts[1].y = mlp_act; mouts[1].y_stride = M_mlp; mouts[1].swiglu_inplace = 1; mouts[1].epilogue_mul = 1.0f;
            rc = q4_img_gemm_run_multi(s, mod_buf, n_txt, mouts, 2u, op_f);
            if (rc != Q4_OK) return rc;
        } else {
            rc = img_run_gemm_helper(s, &p->w_txt_mlp_up, mod_buf, mlp_up, n_txt, op_f);
            if (rc != Q4_OK) return rc;
            img_swiglu_job_t sj = { mlp_up, mlp_act, n_txt, M_mlp, 2u * M_mlp, 0u, M_mlp, M_mlp, 0u, use_ref };
            q4_img_pool_dispatch(s, img_swiglu_worker, &sj);
        }
        rc = img_run_gemm_helper(s, &p->w_txt_mlp_down, mlp_act, mod_buf, n_txt, op_f);
        if (rc != Q4_OK) return rc;
        {
            float *txt_dst = (n_img == 0u) ? txt : txt_work;
            img_gate_res_out_job_t gj = { txt_dst, txt_work, mod_txt + 5u * H, mod_buf, n_txt, H, use_ref };
            q4_img_pool_dispatch(s, img_gate_res_out_worker, &gj);
        }
    }

    if (__builtin_expect(q4_img_session_should_yield(s) != 0, 0)) return Q4_IMG_ERR_PREEMPTED;
    if (n_img > 0u) {
        rc = img_run_gemm_helper(s, &p->w_img_proj, o_all + (size_t)n_txt * H, mod_buf, n_img, op_f);
        if (rc != Q4_OK) return rc;
        {
            img_gate_res_out_job_t gj = { img_work, img, mod_img + 2u * H, mod_buf, n_img, H, use_ref };
            q4_img_pool_dispatch(s, img_gate_res_out_worker, &gj);
        }
        rc = img_run_adaln_helper(s, mod_buf, img_work, mod_img + 3u * H, mod_img + 4u * H, NULL,
                                  n_img, H, p->norm_eps, 0u, op_f);
        if (rc != Q4_OK) return rc;
        const int fuse_img_up = ((M_mlp & 63u) == 0u && p->w_img_mlp_up.n_rows == 2u * M_mlp &&
                                 !(p->w_img_mlp_up.flags & Q4_IMG_TFLAG_HAS_SVD_LOWRANK) &&
                                 (p->w_img_mlp_up.qtype == Q4_IMG_QT_FP8_E4M3 ||
                                  p->w_img_mlp_up.qtype == Q4_QT_BF16         ||
                                  p->w_img_mlp_up.qtype == Q4_QT_F32          ||
                                  (p->w_img_mlp_up.qtype == Q4_QT_HVX_Q8_G64 &&
                                   (p->w_img_mlp_up.layout_mode == Q4_LAYOUT_ROW_MAJOR || n_img >= 32u))))
                                ? 1 : 0;
        if (fuse_img_up) {
            q4_img_gemm_multi_out_t mouts[2];
            memset(mouts, 0, sizeof(mouts));
            rc = q4_img_gemm_prep_rowslice_out(&p->w_img_mlp_up, 0u, M_mlp, &mouts[0]);
            if (rc == Q4_OK) rc = q4_img_gemm_prep_rowslice_out(&p->w_img_mlp_up, M_mlp, M_mlp, &mouts[1]);
            if (rc != Q4_OK) return rc;
            mouts[0].y = mlp_act; mouts[0].y_stride = M_mlp; mouts[0].epilogue_mul = 1.0f;
            mouts[1].y = mlp_act; mouts[1].y_stride = M_mlp; mouts[1].swiglu_inplace = 1; mouts[1].epilogue_mul = 1.0f;
            rc = q4_img_gemm_run_multi(s, mod_buf, n_img, mouts, 2u, op_f);
            if (rc != Q4_OK) return rc;
        } else {
            rc = img_run_gemm_helper(s, &p->w_img_mlp_up, mod_buf, mlp_up, n_img, op_f);
            if (rc != Q4_OK) return rc;
            img_swiglu_job_t sj = { mlp_up, mlp_act, n_img, M_mlp, 2u * M_mlp, 0u, M_mlp, M_mlp, 0u, use_ref };
            q4_img_pool_dispatch(s, img_swiglu_worker, &sj);
        }
        rc = img_run_gemm_helper(s, &p->w_img_mlp_down, mlp_act, mod_buf, n_img, op_f);
        if (rc != Q4_OK) return rc;
        /* Final fallible op succeeded: commit img directly out-of-place & txt via 8T HVX copy! */
        {
            img_gate_res_out_job_t gj = { img, img_work, mod_img + 5u * H, mod_buf, n_img, H, use_ref };
            q4_img_pool_dispatch(s, img_gate_res_out_worker, &gj);
        }
        if (n_txt > 0u) {
            img_copy_f32_job_t cj = { txt, txt_work, n_txt * H, use_ref };
            q4_img_pool_dispatch(s, img_copy_f32_worker, &cj);
        }
    }
    return Q4_OK;
}

static int img_exec_single_block(q4_img_session_t *s, const q4_img_single_block_params_t *p) {
    const uint32_t H      = p->hidden_size;
    const uint32_t M_mlp  = p->mlp_dim;
    const uint32_t n_tot  = p->n_tot;
    const uint64_t lin1_64 = 3ULL * (uint64_t)H + 2ULL * (uint64_t)M_mlp;
    const uint64_t lin2_64 = (uint64_t)H + (uint64_t)M_mlp;
    if (H == 0u || M_mlp == 0u || n_tot == 0u || p->head_dim != 128u ||
        (uint64_t)p->n_heads * 128ULL != (uint64_t)H ||
        n_tot > UINT32_MAX / p->n_heads ||
        lin1_64 > (uint64_t)UINT32_MAX || lin2_64 > (uint64_t)UINT32_MAX ||
        !p->scratch_va || !p->x_va || !p->mod_va) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t lin1_n = (uint32_t)lin1_64;
    const uint32_t lin2_k = (uint32_t)lin2_64;

    /* #1169 Bug #5 + #1199/#1200 Fix #3: Zero-lin1_tmp output-row-split FLUX.2 single_block! */
    const size_t scr_cap = ((uint64_t)p->scratch_bytes > (uint64_t)SIZE_MAX)
                         ? SIZE_MAX : (size_t)p->scratch_bytes;
    img_arena_t ar = { (uint8_t *)(uintptr_t)p->scratch_va, scr_cap, 0u };
    float *q_buf   = img_arena_alloc_f32_2d(&ar, (size_t)n_tot, (size_t)H);
    float *k_buf   = img_arena_alloc_f32_2d(&ar, (size_t)n_tot, (size_t)H);
    float *v_buf   = img_arena_alloc_f32_2d(&ar, (size_t)n_tot, (size_t)H);
    float *o_buf   = img_arena_alloc_f32_2d(&ar, (size_t)n_tot, (size_t)H);
    float *cat_in  = img_arena_alloc_f32_2d(&ar, (size_t)n_tot, (size_t)lin2_k);
    if (!q_buf || !k_buf || !v_buf || !o_buf || !cat_in) {
        return Q4_ERR_INVALID_ARG;
    }

    float       *x       = (float       *)(uintptr_t)p->x_va;
    const float *mod     = (const float *)(uintptr_t)p->mod_va;
    const int    use_ref = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    const int    norm_p1 = (p->flags & Q4_IMG_OP_FLAG_NORM_P1) ? 1 : 0;
    const uint32_t op_f  = use_ref ? Q4_IMG_OP_FLAG_REF_C : 0u;
    const int can_rowsplit = ((H & 63u) == 0u && (M_mlp & 63u) == 0u &&
                              !(p->w_linear1.flags & Q4_IMG_TFLAG_HAS_SVD_LOWRANK) &&
                              (p->w_linear1.qtype == Q4_IMG_QT_FP8_E4M3 ||
                               p->w_linear1.qtype == Q4_QT_BF16         ||
                               p->w_linear1.qtype == Q4_QT_F32          ||
                               (p->w_linear1.qtype == Q4_QT_HVX_Q8_G64 &&
                                (p->w_linear1.layout_mode == Q4_LAYOUT_ROW_MAJOR || n_tot >= 32u))))
                             ? 1 : 0;
    int rc = Q4_OK;

    if (can_rowsplit) {
        /* 1. Shared-activation 3-slice linear1 (packs VTCM act_crot ONCE -> -67% act_pack & FWHT!) */
        float *x_mod = o_buf;
        rc = img_run_adaln_helper(s, x_mod, x, mod + 0u * H, mod + 1u * H, NULL,
                                  n_tot, H, p->norm_eps, 0u, op_f);
        if (rc != Q4_OK) return rc;

        q4_img_gemm_multi_out_t lin1_outs[3];
        memset(lin1_outs, 0, sizeof(lin1_outs));
        rc = q4_img_gemm_prep_rowslice_out(&p->w_linear1, 0u, 3u * H, &lin1_outs[0]);
        if (rc == Q4_OK) rc = q4_img_gemm_prep_rowslice_out(&p->w_linear1, 3u * H, M_mlp, &lin1_outs[1]);
        if (rc == Q4_OK) rc = q4_img_gemm_prep_rowslice_out(&p->w_linear1, 3u * H + M_mlp, M_mlp, &lin1_outs[2]);
        if (rc != Q4_OK) return rc;

        lin1_outs[0].y_split[0]     = q_buf;
        lin1_outs[0].y_split[1]     = k_buf;
        lin1_outs[0].y_split[2]     = v_buf;
        lin1_outs[0].y_split_stride = H;
        lin1_outs[0].epilogue_mul   = 1.0f;

        lin1_outs[1].y              = cat_in + H;
        lin1_outs[1].y_stride       = lin2_k;
        lin1_outs[1].epilogue_mul   = 1.0f;

        lin1_outs[2].y              = cat_in + H;
        lin1_outs[2].y_stride       = lin2_k;
        lin1_outs[2].swiglu_inplace = 1;
        lin1_outs[2].epilogue_mul   = 1.0f;

        rc = q4_img_gemm_run_multi(s, x_mod, n_tot, lin1_outs, 3u, op_f);
        if (rc != Q4_OK) return rc;
    } else {
        size_t lin1_tok_f = 0u, lin1_tok_b = 0u;
        if (!q4_img_add_size((size_t)H, (size_t)lin1_n, &lin1_tok_f) ||
            !q4_img_mul_size(lin1_tok_f, sizeof(float), &lin1_tok_b)) {
            return Q4_ERR_INVALID_ARG;
        }
        const size_t rem_b   = (ar.cap > ar.off && ar.cap - ar.off > 512u)
                             ? (ar.cap - ar.off - 512u) : 0u;
        const size_t cap_tok = rem_b / lin1_tok_b;
        if (cap_tok == 0u) return Q4_ERR_INVALID_ARG;
        uint32_t lin1_chunk = (cap_tok < (size_t)n_tot) ? (uint32_t)cap_tok : n_tot;
        if (lin1_chunk > 512u) lin1_chunk = 512u;
        if (lin1_chunk > 64u && lin1_chunk < n_tot) lin1_chunk &= ~31u;

        float *x_mod    = img_arena_alloc_f32_2d(&ar, (size_t)lin1_chunk, (size_t)H);
        float *lin1_tmp = img_arena_alloc_f32_2d(&ar, (size_t)lin1_chunk, (size_t)lin1_n);
        if (!x_mod || !lin1_tmp) return Q4_ERR_INVALID_ARG;

        /* 1. Chunked fallback for W4/W6/SVD -> Q/K/V split + direct SwiGLU into cat_in[:, H..] */
        for (uint32_t t0 = 0u; t0 < n_tot; t0 += lin1_chunk) {
            if (__builtin_expect(q4_img_session_should_yield(s) != 0, 0)) return Q4_IMG_ERR_PREEMPTED;
            const uint32_t tc = (t0 + lin1_chunk <= n_tot) ? lin1_chunk : (n_tot - t0);
            rc = img_run_adaln_helper(s, x_mod, x + (size_t)t0 * H,
                                      mod + 0u * H, mod + 1u * H, NULL,
                                      tc, H, p->norm_eps, 0u, op_f);
            if (rc != Q4_OK) return rc;

            rc = img_run_gemm_helper(s, &p->w_linear1, x_mod, lin1_tmp, tc, op_f);
            if (rc != Q4_OK) return rc;

            img_slice_copy_job_t cj = { lin1_tmp, q_buf + (size_t)t0 * H, tc, lin1_n, H, 0u * H, 0u, H };
            q4_img_pool_dispatch(s, img_slice_copy_worker, &cj);
            cj.dst = k_buf + (size_t)t0 * H; cj.src_off = 1u * H; q4_img_pool_dispatch(s, img_slice_copy_worker, &cj);
            cj.dst = v_buf + (size_t)t0 * H; cj.src_off = 2u * H; q4_img_pool_dispatch(s, img_slice_copy_worker, &cj);

            img_swiglu_job_t sj = {
                lin1_tmp, cat_in + (size_t)t0 * lin2_k, tc, M_mlp,
                lin1_n, 3u * H, 3u * H + M_mlp, lin2_k, H, use_ref
            };
            q4_img_pool_dispatch(s, img_swiglu_worker, &sj);
        }
    }

    /* 2. Batched 128-dim QK-RMSNorm + N-axis mRoPE + Attention */
    if (p->q_norm_va) {
        img_qk_norm_job_t rj = { q_buf, (const float *)(uintptr_t)p->q_norm_va,
                                 n_tot * p->n_heads, p->norm_eps, (uint32_t)norm_p1, use_ref };
        q4_img_pool_dispatch(s, img_qk_norm_worker, &rj);
    }
    if (p->k_norm_va) {
        img_qk_norm_job_t rj = { k_buf, (const float *)(uintptr_t)p->k_norm_va,
                                 n_tot * p->n_heads, p->norm_eps, (uint32_t)norm_p1, use_ref };
        q4_img_pool_dispatch(s, img_qk_norm_worker, &rj);
    }

    if (p->cos_va && p->sin_va) {
        q4_img_mrope_params_t mp;
        memset(&mp, 0, sizeof(mp));
        mp.cos_va  = p->cos_va;
        mp.sin_va  = p->sin_va;
        mp.n_tok   = n_tot;
        mp.n_heads = p->n_heads;
        mp.is_neox = 0u;
        mp.flags   = op_f;
        mp.x_va = (uint64_t)(uintptr_t)q_buf;
        rc = q4_img_mrope_run(s, &mp);
        if (rc != Q4_OK) return rc;
        mp.x_va = (uint64_t)(uintptr_t)k_buf;
        rc = q4_img_mrope_run(s, &mp);
        if (rc != Q4_OK) return rc;
    }

    /* Direct-to-cat_in Attention (o_tok_stride = lin2_k -> kills 18.9 MB cat_o DDR copy!) */
    if (__builtin_expect(q4_img_session_should_yield(s) != 0, 0)) return Q4_IMG_ERR_PREEMPTED;
    q4_img_attn_params_t att;
    memset(&att, 0, sizeof(att));
    att.q_va        = (uint64_t)(uintptr_t)q_buf;
    att.k_va        = (uint64_t)(uintptr_t)k_buf;
    att.v_va        = (uint64_t)(uintptr_t)v_buf;
    att.o_va        = (uint64_t)(uintptr_t)cat_in;
    att.k_prefix_va = p->k_prefix_va;
    att.v_prefix_va = p->v_prefix_va;
    att.n_q         = n_tot;
    att.n_kv        = n_tot;
    att.n_prefix    = p->n_prefix;
    att.n_heads     = p->n_heads;
    att.n_kv_heads  = p->n_heads;
    att.head_dim    = 128u;
    att.mode        = p->attn_mode;
    att.flags       = op_f | (p->flags & IMG_ATTN_FLAG_SAGE_INT8_QK);
    rc = q4_img_attn_run_ex(s, &att, NULL, lin2_k);
    if (rc != Q4_OK) return rc;

    /* 3. linear2(cat_in -> q_buf) -> gated residual (0 cat_o copy!) */
    if (__builtin_expect(q4_img_session_should_yield(s) != 0, 0)) return Q4_IMG_ERR_PREEMPTED;
    rc = img_run_gemm_helper(s, &p->w_linear2, cat_in, q_buf, n_tot, op_f);
    if (rc != Q4_OK) return rc;

    return img_run_adaln_helper(s, x, q_buf, NULL, NULL, mod + 2u * H,
                                n_tot, H, p->norm_eps, 1u, op_f);
}

static int img_exec_te_layer(q4_img_session_t *s, const q4_img_te_layer_params_t *p) {
    const uint32_t H      = p->hidden_size;
    const uint32_t M_mlp  = p->mlp_dim;
    const uint32_t n_tok  = p->n_tok;
    if (H == 0u || M_mlp == 0u || n_tok == 0u || p->head_dim != 128u ||
        p->n_heads == 0u || p->n_kv_heads == 0u || (p->n_heads % p->n_kv_heads) != 0u ||
        (uint64_t)p->n_heads * 128ULL > (uint64_t)UINT32_MAX ||
        (uint64_t)p->n_kv_heads * 128ULL > (uint64_t)UINT32_MAX ||
        n_tok > UINT32_MAX / H || n_tok > UINT32_MAX / p->n_heads ||
        !p->scratch_va || !p->x_va || !p->in_norm_va || !p->post_norm_va) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t q_dim  = p->n_heads * 128u;
    const uint32_t kv_dim = p->n_kv_heads * 128u;
    size_t x_bytes = 0u;
    if (!q4_img_f32_bytes(n_tok, H, &x_bytes)) {
        return Q4_ERR_INVALID_ARG;
    }

    /* #1182/#1187: optional right-padding valid KV count in flags[31:16] (0 => full n_tok). */
    uint32_t n_kv = (p->flags & Q4_IMG_TE_VALID_KV_MASK) >> Q4_IMG_TE_VALID_KV_SHIFT;
    if (n_kv == 0u || n_kv > n_tok) n_kv = n_tok;

    const int use_ref     = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    const int norm_p1     = (p->flags & Q4_IMG_OP_FLAG_NORM_P1) ? 1 : 0;
    const int is_bidir    = (p->flags & Q4_IMG_TE_FLAG_BIDIRECTIONAL) ? 1 : 0;
    const uint32_t op_f   = use_ref ? Q4_IMG_OP_FLAG_REF_C : 0u;
    const int fuse_swiglu = ((p->w_up.qtype == Q4_IMG_QT_FP8_E4M3 ||
                              p->w_up.qtype == Q4_QT_HVX_Q8_G64   ||
                              p->w_up.qtype == Q4_QT_BF16         ||
                              p->w_up.qtype == Q4_QT_F32) &&
                             !(p->w_up.flags & Q4_IMG_TFLAG_HAS_SVD_LOWRANK)) ? 1 : 0;

    const size_t scr_cap = ((uint64_t)p->scratch_bytes > (uint64_t)SIZE_MAX)
                         ? SIZE_MAX : (size_t)p->scratch_bytes;
    img_arena_t ar = { (uint8_t *)(uintptr_t)p->scratch_va, scr_cap, 0u };
    float *x_norm  = img_arena_alloc_f32_2d(&ar, (size_t)n_tok, (size_t)H);
    const size_t phase_base = ar.off;
    float *q_buf   = img_arena_alloc_f32_2d(&ar, (size_t)n_tok, (size_t)q_dim);
    float *k_buf   = img_arena_alloc_f32_2d(&ar, (size_t)n_kv,  (size_t)kv_dim);
    float *v_buf   = img_arena_alloc_f32_2d(&ar, (size_t)n_kv,  (size_t)kv_dim);
    float *o_buf   = img_arena_alloc_f32_2d(&ar, (size_t)n_tok, (size_t)q_dim);
    if (!x_norm || !q_buf || !k_buf || !v_buf || !o_buf) {
        return Q4_ERR_INVALID_ARG;
    }

    float *x = (float *)(uintptr_t)p->x_va;

    /* 1. Zero-memcpy Input RMSNorm -> Q (n_tok), K/V (n_kv) */
    img_rmsnorm_job_t rn = { x_norm, x, (const float *)(uintptr_t)p->in_norm_va,
                             n_tok, H, p->norm_eps, norm_p1, use_ref };
    q4_img_pool_dispatch(s, img_rmsnorm_worker, &rn);

    int rc = Q4_OK;
    if (n_kv == n_tok) {
        q4_img_gemm_multi_out_t qkv_outs[3];
        memset(qkv_outs, 0, sizeof(qkv_outs));
        qkv_outs[0].w = p->w_q; qkv_outs[0].y = q_buf; qkv_outs[0].y_stride = p->w_q.n_rows; qkv_outs[0].epilogue_mul = 1.0f;
        qkv_outs[1].w = p->w_k; qkv_outs[1].y = k_buf; qkv_outs[1].y_stride = p->w_k.n_rows; qkv_outs[1].epilogue_mul = 1.0f;
        qkv_outs[2].w = p->w_v; qkv_outs[2].y = v_buf; qkv_outs[2].y_stride = p->w_v.n_rows; qkv_outs[2].epilogue_mul = 1.0f;
        rc = q4_img_gemm_run_multi(s, x_norm, n_tok, qkv_outs, 3u, op_f);
        if (rc != Q4_OK) return rc;
    } else {
        rc = img_run_gemm_helper(s, &p->w_q, x_norm, q_buf, n_tok, op_f);
        if (rc != Q4_OK) return rc;
        q4_img_gemm_multi_out_t kv_outs[2];
        memset(kv_outs, 0, sizeof(kv_outs));
        kv_outs[0].w = p->w_k; kv_outs[0].y = k_buf; kv_outs[0].y_stride = p->w_k.n_rows; kv_outs[0].epilogue_mul = 1.0f;
        kv_outs[1].w = p->w_v; kv_outs[1].y = v_buf; kv_outs[1].y_stride = p->w_v.n_rows; kv_outs[1].epilogue_mul = 1.0f;
        rc = q4_img_gemm_run_multi(s, x_norm, n_kv, kv_outs, 2u, op_f);
        if (rc != Q4_OK) return rc;
    }

    if (p->q_norm_va) {
        img_qk_norm_job_t qn = { q_buf, (const float *)(uintptr_t)p->q_norm_va,
                                 n_tok * p->n_heads, p->norm_eps, (uint32_t)norm_p1, use_ref };
        q4_img_pool_dispatch(s, img_qk_norm_worker, &qn);
    }
    if (p->k_norm_va) {
        img_qk_norm_job_t kn = { k_buf, (const float *)(uintptr_t)p->k_norm_va,
                                 n_kv * p->n_kv_heads, p->norm_eps, (uint32_t)norm_p1, use_ref };
        q4_img_pool_dispatch(s, img_qk_norm_worker, &kn);
    }

    if (p->cos_va && p->sin_va) {
        q4_img_mrope_params_t mp;
        memset(&mp, 0, sizeof(mp));
        mp.cos_va  = p->cos_va;
        mp.sin_va  = p->sin_va;
        mp.is_neox = 1u;
        mp.flags   = op_f;
        mp.x_va    = (uint64_t)(uintptr_t)q_buf;
        mp.n_tok   = n_tok;
        mp.n_heads = p->n_heads;
        rc = q4_img_mrope_run(s, &mp);
        if (rc != Q4_OK) return rc;
        mp.x_va    = (uint64_t)(uintptr_t)k_buf;
        mp.n_tok   = n_kv;
        mp.n_heads = p->n_kv_heads;
        rc = q4_img_mrope_run(s, &mp);
        if (rc != Q4_OK) return rc;
    }

    /* 2. Causal / Bidirectional (#1179) GQA HMX FlashAttention -> O proj + residual */
    if (__builtin_expect(q4_img_session_should_yield(s) != 0, 0)) return Q4_IMG_ERR_PREEMPTED;
    q4_img_attn_params_t att;
    memset(&att, 0, sizeof(att));
    att.q_va          = (uint64_t)(uintptr_t)q_buf;
    att.k_va          = (uint64_t)(uintptr_t)k_buf;
    att.v_va          = (uint64_t)(uintptr_t)v_buf;
    att.o_va          = (uint64_t)(uintptr_t)o_buf;
    att.n_q           = n_tok;
    att.n_kv          = n_kv;
    att.n_heads       = p->n_heads;
    att.n_kv_heads    = p->n_kv_heads;
    att.head_dim      = 128u;
    att.mode          = is_bidir ? Q4_IMG_ATTN_FULL : Q4_IMG_ATTN_CAUSAL;
    att.causal_offset = 0;
    att.flags         = op_f;
    rc = q4_img_attn_run(s, &att);
    if (rc != Q4_OK) return rc;

    rc = img_run_gemm_helper(s, &p->w_o, o_buf, x_norm, n_tok, op_f);
    if (rc != Q4_OK) return rc;

    /* 3. Zero-memcpy Post-Attn RMSNorm -> Fused SwiGLU MLP -> atomic commit to x.
     * Check yield BEFORE any mutation and stage x_work (scratch or aligned heap fallback)
     * so caller x is never partially mutated on preemption or mid-MLP failure. */
    if (__builtin_expect(q4_img_session_should_yield(s) != 0, 0)) return Q4_IMG_ERR_PREEMPTED;
    ar.off = phase_base;
    float *gate_b = img_arena_alloc_f32_2d(&ar, (size_t)n_tok, (size_t)M_mlp);
    float *up_b   = fuse_swiglu ? NULL : img_arena_alloc_f32_2d(&ar, (size_t)n_tok, (size_t)M_mlp);
    if (!gate_b || (!fuse_swiglu && !up_b)) return Q4_ERR_INVALID_ARG;

    float *x_work_heap = NULL;
    float *x_work      = img_arena_alloc_f32_2d(&ar, (size_t)n_tok, (size_t)H);
    if (!x_work) {
        size_t sz_al = 0u;
        if (!q4_img_align_size(x_bytes, 128u, &sz_al)) return Q4_ERR_INVALID_ARG;
        x_work_heap = (float *)memalign(128u, sz_al);
        if (!x_work_heap) return Q4_ERR_INTERNAL;
        x_work = x_work_heap;
    }

    /* Out-of-place x_work = x + x_norm (eliminates 1st scalar memcpy(x_work, x)!) */
    img_vec_add_job_t aj = { x_work, x, x_norm, n_tok * H, use_ref };
    q4_img_pool_dispatch(s, img_vec_add_worker, &aj);

    rn.src = x_work;
    rn.w   = (const float *)(uintptr_t)p->post_norm_va;
    q4_img_pool_dispatch(s, img_rmsnorm_worker, &rn);

    {
        q4_img_gemm_multi_out_t mlp_outs[2];
        memset(mlp_outs, 0, sizeof(mlp_outs));
        mlp_outs[0].w              = p->w_gate;
        mlp_outs[0].y              = gate_b;
        mlp_outs[0].y_stride       = M_mlp;
        mlp_outs[0].epilogue_mul   = 1.0f;
        mlp_outs[1].w              = p->w_up;
        mlp_outs[1].y              = fuse_swiglu ? gate_b : up_b;
        mlp_outs[1].y_stride       = M_mlp;
        mlp_outs[1].swiglu_inplace = fuse_swiglu;
        mlp_outs[1].epilogue_mul   = 1.0f;
        rc = q4_img_gemm_run_multi(s, x_norm, n_tok, mlp_outs, 2u, op_f);
        if (rc != Q4_OK) {
            free(x_work_heap);
            return rc;
        }
        if (!fuse_swiglu) {
            for (uint32_t t = 0u; t < n_tok; t++) {
                float       *g = gate_b + (size_t)t * M_mlp;
                const float *u = up_b   + (size_t)t * M_mlp;
                if (!use_ref && (M_mlp & 31u) == 0u) {
                    q4_hvx_silu_mul_f32_v81(g, u, M_mlp);
                } else {
                    for (uint32_t i = 0u; i < M_mlp; i++) {
                        g[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
                    }
                }
            }
        }
    }

    rc = img_run_gemm_helper(s, &p->w_down, gate_b, x_norm, n_tok, op_f);
    if (rc != Q4_OK) {
        free(x_work_heap);
        return rc;
    }
    /* Final fallible op succeeded: out-of-place x = x_work + x_norm (eliminates 2nd memcpy!) */
    aj.dst  = x;
    aj.x_in = x_work;
    q4_img_pool_dispatch(s, img_vec_add_worker, &aj);
    free(x_work_heap);
    return Q4_OK;
}

/* =========================================================================
 * 6. FastRPC remote_handle64 Entrypoints
 * ========================================================================= */

int q4_img_dsp_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    q4_img_session_t *s = (q4_img_session_t *)memalign(64u, sizeof(*s));
    if (!s) return AEE_ENOMEMORY;
    memset(s, 0, sizeof(*s));

    s->pwr_ctx  = (void *)s;
    s->power_rc = img_set_power_turbo(s);

    qurt_sysenv_max_hthreads_t mh;
    memset(&mh, 0, sizeof(mh));
    (void)qurt_sysenv_get_max_hw_threads(&mh);
    s->hw_threads = mh.max_hthreads;

    uint32_t hvx_raw  = (uint32_t)qurt_hvx_get_units();
    s->hvx_128b_units = (hvx_raw >> 8) & 0xFFu;
    s->hmx_units      = 1u;

    (void)q4_vtcm_acquire(&s->vtcm, 0u, 1024u * 1024u, 1);
    q4_dma_init(&s->dma, 128u, 1);
    q4_smmu_quarantine_init(&s->smmu_q);
    img_probe_hmx_lock(s);

    s->worker_scr_stride = Q4_IMG_WORKER_SCR_BYTES;
    s->worker_scr_pool   = (uint8_t *)memalign(128u, (size_t)Q4_IMG_MAX_WORKERS * s->worker_scr_stride);
    if (!s->worker_scr_pool) {
        q4_dma_destroy(&s->dma);
        q4_vtcm_release(&s->vtcm);
        (void)HAP_power_destroy(s->pwr_ctx);
        free(s);
        return AEE_ENOMEMORY;
    }

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
    uint32_t nw = s->hvx_128b_units ? s->hvx_128b_units : 6u;
#else
    uint32_t nw = s->hvx_128b_units ? s->hvx_128b_units : 8u;
#endif
    s->target_workers = nw;
    atomic_store_explicit(&s->yield_state,       0u, memory_order_relaxed);
    atomic_store_explicit(&s->active_ops,        0u, memory_order_relaxed);
    atomic_store_explicit(&s->preempt_flags,     0u, memory_order_relaxed);
    atomic_store_explicit(&s->preempt_ctrl_va32, 0u, memory_order_relaxed);
    (void)img_pool_start(s, nw);

    *h = (remote_handle64)(uintptr_t)s;
    return AEE_SUCCESS;
}

int q4_img_dsp_close(remote_handle64 h) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s) return AEE_SUCCESS;
    img_hmx_queue_stop(s);
    img_pool_stop(s);
    img_ext_unmap_all(s);
    q4_dma_destroy(&s->dma);
    q4_vtcm_release(&s->vtcm);
    (void)HAP_power_destroy(s->pwr_ctx);
    free(s->worker_scr_pool);
    free(s);
    return AEE_SUCCESS;
}

int q4_img_dsp_get_caps(remote_handle64 h, uint32 *abi_version, uint32 *arch_rev,
                        uint32 *hw_threads, uint32 *hvx_128b_units, uint32 *hmx_units,
                        uint32 *vtcm_locked_bytes, uint32 *core_clk_mhz,
                        int32 *power_rc, int32 *hmx_lock_rc) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s) return AEE_EBADPARM;
    *abi_version       = Q4_IMG_ABI_VERSION;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
    *arch_rev          = 0x79u;
#elif defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 85)
    *arch_rev          = 0x85u;
#else
    *arch_rev          = 0x81u;
#endif
    *hw_threads        = s->hw_threads;
    *hvx_128b_units    = s->hvx_128b_units;
    *hmx_units         = s->hmx_units;
    *vtcm_locked_bytes = s->vtcm.usable_size;
    *core_clk_mhz      = img_get_clk_mhz(s);
    *power_rc          = s->power_rc;
    *hmx_lock_rc       = s->hmx_lock_rc;
    return AEE_SUCCESS;
}

int q4_img_dsp_map_fd_va(remote_handle64 h, int32 fd, int32 *map_rc,
                         uint64 *dsp_va, uint64 *dsp_pa) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!map_rc || !dsp_va || !dsp_pa) return AEE_EBADPARM;
    *dsp_va = 0ULL;
    *dsp_pa = 0ULL;

    if (s) {
        (void)q4_smmu_quarantine_try_reclaim(&s->smmu_q, img_smmu_reclaim_cb, s);
        if (q4_smmu_quarantine_is_fd_blocked(&s->smmu_q, fd)) {
            *map_rc = (int32)Q4_ERR_DMA_FAULT;
            return AEE_SUCCESS;
        }
        for (uint32_t i = 0u; i < Q4_IMG_MAX_EXT_MAPS; i++) {
            if (s->ext_maps[i].in_use && s->ext_maps[i].fd == fd && s->ext_maps[i].quarantined) {
                *map_rc = (int32)(s->ext_maps[i].last_unmap_rc ? s->ext_maps[i].last_unmap_rc
                                                               : Q4_ERR_DMA_FAULT);
                return AEE_SUCCESS;
            }
        }
    }

#if !defined(__HEXAGON_ARCH__) || (__HEXAGON_ARCH__ >= 81)
    if (HAP_mem_request) {
        HAP_mem_req_payload_t g;
        memset(&g, 0, sizeof(g));
        g.request_id = HAP_GET_FD_INFO;
        g.getfd.fd   = (int)fd;
        if (HAP_mem_request(&g) == 0 && (g.getfd.va >> 32) != 0ULL) {
            if (s && q4_smmu_quarantine_is_va_blocked(&s->smmu_q, g.getfd.va, g.getfd.len)) {
                *map_rc = (int32)Q4_ERR_DMA_FAULT;
                return AEE_SUCCESS;
            }
            img_ext_map_record(s, fd, g.getfd.va, g.getfd.len, 0u, 0u);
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
            uint64_t full_va = (uint64_t)(uintptr_t)va;
            uint64_t full_len = 0ULL;
#if !defined(__HEXAGON_ARCH__) || (__HEXAGON_ARCH__ >= 81)
            if (HAP_mem_request) {
                HAP_mem_req_payload_t g2;
                memset(&g2, 0, sizeof(g2));
                g2.request_id = HAP_GET_FD_INFO;
                g2.getfd.fd   = (int)fd;
                if (HAP_mem_request(&g2) == 0) {
                    full_len = g2.getfd.len;
                    if ((g2.getfd.va >> 32) != 0ULL) {
                        full_va = g2.getfd.va;
                        if (pa == 0ULL) pa = g2.getfd.pa;
                    }
                }
            }
#endif
            if (full_va != 0ULL) {
                if (s && q4_smmu_quarantine_is_va_blocked(&s->smmu_q, full_va,
                                                          full_len ? full_len : 4096ULL)) {
                    if (HAP_mmap_put) (void)HAP_mmap_put((int)fd);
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

#if !defined(__HEXAGON_ARCH__) || (__HEXAGON_ARCH__ >= 81)
    if (HAP_mem_request) {
        HAP_mem_req_payload_t g;
        memset(&g, 0, sizeof(g));
        g.request_id = HAP_GET_FD_INFO;
        g.getfd.fd   = (int)fd;
        if (HAP_mem_request(&g) == 0 && g.getfd.len > 0ULL) {
            const uint32_t prots[2] = {
                (uint32_t)(HAP_MEM_CACHE_WRITEBACK  | HAP_PROT_READ),
                (uint32_t)(HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ)
            };
            for (int a = 0; a < 2; a++) {
                HAP_mem_req_payload_t p;
                memset(&p, 0, sizeof(p));
                p.request_id  = HAP_MEM_MAP;
                p.mmap.len    = g.getfd.len;
                p.mmap.fd     = (int)fd;
                p.mmap.prot   = prots[a];
                p.mmap.flags  = HAP_MEM_FLAGS_EXTENDED_MAP;
                if (HAP_mem_request(&p) == 0 && p.mmap.dsp_va != 0ULL) {
                    if (s && q4_smmu_quarantine_is_va_blocked(&s->smmu_q, p.mmap.dsp_va, g.getfd.len)) {
                        HAP_mem_req_payload_t up;
                        memset(&up, 0, sizeof(up));
                        up.request_id    = HAP_MEM_UNMAP;
                        up.munmap.dsp_va = p.mmap.dsp_va;
                        up.munmap.len    = g.getfd.len;
                        (void)HAP_mem_request(&up);
                        *map_rc = (int32)Q4_ERR_DMA_FAULT;
                        return AEE_SUCCESS;
                    }
                    img_ext_map_record(s, fd, p.mmap.dsp_va, g.getfd.len, 1u, (a == 0) ? 1u : 0u);
                    *map_rc = 0;
                    *dsp_va = p.mmap.dsp_va;
                    *dsp_pa = p.mmap.dsp_pa;
                    return AEE_SUCCESS;
                }
            }
        }
    }
#else
    (void)s;
#endif
    *map_rc = (int32)rc32;
    return HAP_mmap_get ? AEE_SUCCESS : AEE_EUNSUPPORTED;
}

int q4_img_dsp_unmap_fd_va(remote_handle64 h, int32 fd, int32 *unmap_rc) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!unmap_rc) return AEE_EBADPARM;
    if (s) {
        (void)q4_smmu_quarantine_try_reclaim(&s->smmu_q, img_smmu_reclaim_cb, s);
        for (uint32_t i = 0u; i < Q4_IMG_MAX_EXT_MAPS; i++) {
            q4_img_ext_map_t *e = &s->ext_maps[i];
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
            if (rc != 0) {
                int tracked = q4_smmu_quarantine_add(&s->smmu_q, e->fd, e->dsp_va, e->len, (int32_t)rc, 1u);
                e->quarantined   = 1u;
                e->last_unmap_rc = rc;
                e->needs_unmap   = tracked ? 0u : 1u;
            } else {
                memset(e, 0, sizeof(*e));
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

static inline void img_dcache_clean_or_flush_inv(uint64_t va, size_t n_bytes, int rc) {
    if (va == 0ULL || (va >> 32) != 0ULL || n_bytes == 0u) return;
    if (rc == Q4_OK) {
        q4_dcache_clean((const void *)(uintptr_t)va, n_bytes);
    } else if (rc != Q4_ERR_INVALID_ARG) {
        q4_dcache_flush_inv((const void *)(uintptr_t)va, n_bytes);
    }
}

/* Inter-layer L2-residency-aware cache exit: skips clean on Q4_OK only when caller sets
 * Q4_IMG_BLK_FLAG_X_OUT_DSP_RESIDENT; fail-closed flushes dirty L2 lines on ANY error
 * (including Q4_ERR_INVALID_ARG when X_IN_DSP_RESIDENT was set by the prior block!). */
static inline void img_dcache_finish_io_buf(uint64_t va, size_t n_bytes,
                                            uint32_t blk_flags, int rc) {
    if (va == 0ULL || (va >> 32) != 0ULL || n_bytes == 0u) return;
    if (rc == Q4_OK) {
        if ((blk_flags & Q4_IMG_BLK_FLAG_X_OUT_DSP_RESIDENT) == 0u) {
            q4_dcache_clean((const void *)(uintptr_t)va, n_bytes);
        }
    } else if (rc == Q4_ERR_INVALID_ARG) {
        if ((blk_flags & Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT) != 0u) {
            q4_dcache_flush_inv((const void *)(uintptr_t)va, n_bytes);
        }
    } else {
        q4_dcache_flush_inv((const void *)(uintptr_t)va, n_bytes);
    }
}

static inline void img_dcache_flush_inv_scratch(uint64_t scr_va, uint64_t scr_bytes, int rc) {
    if (rc == Q4_OK || rc == Q4_ERR_INVALID_ARG) return;
    if (scr_va == 0ULL || (scr_va >> 32) != 0ULL || scr_bytes == 0ULL) return;
    const size_t n_b = (scr_bytes > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)scr_bytes;
    q4_dcache_flush_inv((const void *)(uintptr_t)scr_va, n_b);
}

/* Hexagon QuRT qurt_mem_cache_clean(..., QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE)
 * runs dcinva(r2) and returns without syncht; enforce explicit syncht before any worker
 * or scalar load dereferences invalidated DDR buffers. */
static inline void img_dcache_inv_sync(void) {
    q4_hmx_syncht();
}

static void img_dcache_inv_weight_meta(const q4_img_weight_ref_t *w) {
    if (!w) return;
    if (w->bias_va64 != 0ULL && w->n_rows > 0u) {
        q4_dcache_invalidate((const void *)(uintptr_t)w->bias_va64,
                             (size_t)w->n_rows * sizeof(float));
    }
    if ((w->qtype == Q4_IMG_QT_FP8_E4M3 ||
         (w->qtype == Q4_QT_HVX_Q8_G64 && w->layout_mode == Q4_LAYOUT_ROW_MAJOR)) &&
        w->is_va40 == 0u && w->base_va64 != 0ULL && w->n_rows > 0u && w->k_cols > 0u) {
        const uint64_t sc_off   = ((uint64_t)w->n_rows * (uint64_t)w->k_cols + 127ULL) & ~127ULL;
        const size_t   sc_count = (w->qtype == Q4_IMG_QT_FP8_E4M3 && w->scale_group == 64u)
                                ? ((size_t)w->n_rows * (w->k_cols >> 6))
                                : (size_t)w->n_rows;
        q4_dcache_invalidate((const void *)(uintptr_t)(w->base_va64 + sc_off),
                             sc_count * sizeof(float));
    }
}

static int img_rpc_enter(q4_img_session_t *s, int *out_hvx_locked) {
    *out_hvx_locked = 0;
    if (__builtin_expect(atomic_load_explicit(&s->yield_state, memory_order_acquire) != 0u, 0)) {
        return Q4_ERR_OOM_VTCM;
    }
    atomic_fetch_add_explicit(&s->active_ops, 1u, memory_order_acq_rel);
    if (__builtin_expect(atomic_load_explicit(&s->yield_state, memory_order_acquire) != 0u, 0)) {
        atomic_fetch_sub_explicit(&s->active_ops, 1u, memory_order_release);
        return Q4_ERR_OOM_VTCM;
    }
    if (__builtin_expect(q4_img_session_should_yield(s) != 0, 0)) {
        atomic_fetch_sub_explicit(&s->active_ops, 1u, memory_order_release);
        if ((atomic_load_explicit(&s->preempt_flags, memory_order_acquire) &
             Q4_IMG_PREEMPT_AUTO_YIELD) != 0u &&
            atomic_load_explicit(&s->yield_state, memory_order_acquire) == 0u) {
            (void)q4_img_session_yield_vtcm(s, 0u, NULL);
        }
        return Q4_IMG_ERR_PREEMPTED;
    }
    *out_hvx_locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK) ? 1 : 0;
    return Q4_OK;
}

static void img_rpc_leave(q4_img_session_t *s, int hvx_locked, int rc) {
    if (rc != Q4_OK) {
        (void)q4_img_session_hmx_wait(s);
        if (hvx_locked && s->dma.udma_enabled) {
            (void)q4_dma_wait_all(&s->dma);
        }
    }
    if (hvx_locked) (void)qurt_hvx_unlock();
    atomic_fetch_sub_explicit(&s->active_ops, 1u, memory_order_release);
    if (__builtin_expect(rc == Q4_IMG_ERR_PREEMPTED, 0)) {
        if ((atomic_load_explicit(&s->preempt_flags, memory_order_acquire) &
             Q4_IMG_PREEMPT_AUTO_YIELD) != 0u &&
            atomic_load_explicit(&s->yield_state, memory_order_acquire) == 0u) {
            (void)q4_img_session_yield_vtcm(s, 0u, NULL);
        }
    }
}

int q4_img_dsp_gemm(remote_handle64 h, const uint8 *params, int paramsLen,
                    int32 *status, uint64 *pcycles) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !params || paramsLen < (int)offsetof(q4_img_gemm_params_t, svd_a_va) ||
        !status || !pcycles) {
        return AEE_EBADPARM;
    }
    int hvx_locked = 0;
    int enter_rc = img_rpc_enter(s, &hvx_locked);
    if (__builtin_expect(enter_rc != Q4_OK, 0)) {
        *status  = (int32)enter_rc;
        *pcycles = 0ULL;
        return AEE_SUCCESS;
    }
    q4_img_gemm_params_t p;
    memset(&p, 0, sizeof(p));
    size_t copy_len = ((size_t)paramsLen < sizeof(p)) ? (size_t)paramsLen : sizeof(p);
    memcpy(&p, params, copy_len);
    uint64_t c0 = HAP_perf_get_pcycles();
    if (p.x_va && p.m_tokens && p.w.k_cols) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.x_va,
                             (size_t)p.m_tokens * p.w.k_cols * sizeof(float));
    }
    if (p.y_va && p.m_tokens && (p.flags & Q4_IMG_OP_FLAG_ACCUM_Y) != 0u) {
        uint32_t ys = p.y_stride ? p.y_stride : p.w.n_rows;
        if (ys > 0u) {
            q4_dcache_invalidate((const void *)(uintptr_t)p.y_va,
                                 (size_t)p.m_tokens * ys * sizeof(float));
        }
    }
    img_dcache_inv_weight_meta(&p.w);
    img_dcache_inv_sync();
    int rc = q4_img_gemm_run(s, &p);
    if (p.y_va && p.m_tokens) {
        uint32_t ys = p.y_stride ? p.y_stride : p.w.n_rows;
        size_t yb = 0u;
        if (ys > 0u && q4_img_f32_bytes((size_t)p.m_tokens, (size_t)ys, &yb)) {
            img_dcache_clean_or_flush_inv(p.y_va, yb, rc);
        }
    }
    uint64_t c1 = HAP_perf_get_pcycles();
    img_rpc_leave(s, hvx_locked, rc);
    *status  = (int32)rc;
    *pcycles = c1 - c0;
    return AEE_SUCCESS;
}


int q4_img_dsp_attn(remote_handle64 h, const uint8 *params, int paramsLen,
                    int32 *status, uint64 *pcycles) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !params || paramsLen < (int)sizeof(q4_img_attn_params_t) || !status || !pcycles) {
        return AEE_EBADPARM;
    }
    int hvx_locked = 0;
    int enter_rc = img_rpc_enter(s, &hvx_locked);
    if (__builtin_expect(enter_rc != Q4_OK, 0)) {
        *status  = (int32)enter_rc;
        *pcycles = 0ULL;
        return AEE_SUCCESS;
    }
    q4_img_attn_params_t p;
    memcpy(&p, params, sizeof(p));
    uint64_t c0 = HAP_perf_get_pcycles();
    if (p.q_va) q4_dcache_invalidate((const void *)(uintptr_t)p.q_va,
                                     (size_t)p.n_q * p.n_heads * p.head_dim * sizeof(float));
    if (p.k_va && p.n_kv) q4_dcache_invalidate((const void *)(uintptr_t)p.k_va,
                                               (size_t)p.n_kv * p.n_kv_heads * p.head_dim * sizeof(float));
    if (p.v_va && p.n_kv) q4_dcache_invalidate((const void *)(uintptr_t)p.v_va,
                                               (size_t)p.n_kv * p.n_kv_heads * p.head_dim * sizeof(float));
    img_dcache_inv_sync();
    int rc = q4_img_attn_run(s, &p);
    if (p.o_va) {
        size_t qh = 0u, ob = 0u;
        if (q4_img_mul_size((size_t)p.n_q, (size_t)p.n_heads, &qh) &&
            q4_img_f32_bytes(qh, (size_t)p.head_dim, &ob)) {
            img_dcache_clean_or_flush_inv(p.o_va, ob, rc);
        }
    }
    uint64_t c1 = HAP_perf_get_pcycles();
    img_rpc_leave(s, hvx_locked, rc);
    *status  = (int32)rc;
    *pcycles = c1 - c0;
    return AEE_SUCCESS;
}


int q4_img_dsp_mrope(remote_handle64 h, const uint8 *params, int paramsLen,
                     int32 *status, uint64 *pcycles) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !params || paramsLen < (int)sizeof(q4_img_mrope_params_t) || !status || !pcycles) {
        return AEE_EBADPARM;
    }
    int hvx_locked = 0;
    int enter_rc = img_rpc_enter(s, &hvx_locked);
    if (__builtin_expect(enter_rc != Q4_OK, 0)) {
        *status  = (int32)enter_rc;
        *pcycles = 0ULL;
        return AEE_SUCCESS;
    }
    q4_img_mrope_params_t p;
    memcpy(&p, params, sizeof(p));
    uint64_t c0 = HAP_perf_get_pcycles();
    if (p.x_va) q4_dcache_invalidate((const void *)(uintptr_t)p.x_va,
                                     (size_t)p.n_tok * p.n_heads * 128u * sizeof(float));
    if (p.cos_va && p.n_tok) q4_dcache_invalidate((const void *)(uintptr_t)p.cos_va,
                                                  (size_t)p.n_tok * 64u * sizeof(float));
    if (p.sin_va && p.n_tok) q4_dcache_invalidate((const void *)(uintptr_t)p.sin_va,
                                                  (size_t)p.n_tok * 64u * sizeof(float));
    img_dcache_inv_sync();
    int rc = q4_img_mrope_run(s, &p);
    if (p.x_va) {
        size_t th = 0u, xb = 0u;
        if (q4_img_mul_size((size_t)p.n_tok, (size_t)p.n_heads, &th) &&
            q4_img_f32_bytes(th, 128u, &xb)) {
            img_dcache_clean_or_flush_inv(p.x_va, xb, rc);
        }
    }
    uint64_t c1 = HAP_perf_get_pcycles();
    img_rpc_leave(s, hvx_locked, rc);
    *status  = (int32)rc;
    *pcycles = c1 - c0;
    return AEE_SUCCESS;
}


int q4_img_dsp_adaln(remote_handle64 h, const uint8 *params, int paramsLen,
                     int32 *status, uint64 *pcycles) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !params || paramsLen < (int)sizeof(q4_img_adaln_params_t) || !status || !pcycles) {
        return AEE_EBADPARM;
    }
    int hvx_locked = 0;
    int enter_rc = img_rpc_enter(s, &hvx_locked);
    if (__builtin_expect(enter_rc != Q4_OK, 0)) {
        *status  = (int32)enter_rc;
        *pcycles = 0ULL;
        return AEE_SUCCESS;
    }
    q4_img_adaln_params_t p;
    memcpy(&p, params, sizeof(p));
    uint64_t c0 = HAP_perf_get_pcycles();
    if (p.x_va) q4_dcache_invalidate((const void *)(uintptr_t)p.x_va,
                                     (size_t)p.n_tok * p.hidden_size * sizeof(float));
    img_dcache_inv_sync();
    int rc = q4_img_adaln_run(s, &p);
    if (p.dst_va) {
        size_t db = 0u;
        if (q4_img_f32_bytes((size_t)p.n_tok, (size_t)p.hidden_size, &db)) {
            img_dcache_clean_or_flush_inv(p.dst_va, db, rc);
        }
    }
    uint64_t c1 = HAP_perf_get_pcycles();
    img_rpc_leave(s, hvx_locked, rc);
    *status  = (int32)rc;
    *pcycles = c1 - c0;
    return AEE_SUCCESS;
}


int q4_img_dsp_double_block(remote_handle64 h, const uint8 *params, int paramsLen,
                            int32 *status, uint64 *pcycles) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !params || paramsLen < (int)sizeof(q4_img_double_block_params_t) || !status || !pcycles) {
        return AEE_EBADPARM;
    }
    q4_img_double_block_params_t p;
    memcpy(&p, params, sizeof(p));
    int hvx_locked = 0;
    int enter_rc = img_rpc_enter(s, &hvx_locked);
    if (__builtin_expect(enter_rc != Q4_OK, 0)) {
        if ((p.flags & Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT) != 0u) {
            size_t ib = 0u, tb = 0u;
            if (p.img_va && p.n_img && q4_img_f32_bytes((size_t)p.n_img, (size_t)p.hidden_size, &ib)) {
                img_dcache_finish_io_buf(p.img_va, ib, p.flags, Q4_ERR_INVALID_ARG);
            }
            if (p.txt_va && p.n_txt && q4_img_f32_bytes((size_t)p.n_txt, (size_t)p.hidden_size, &tb)) {
                img_dcache_finish_io_buf(p.txt_va, tb, p.flags, Q4_ERR_INVALID_ARG);
            }
        }
        *status  = (int32)enter_rc;
        *pcycles = 0ULL;
        return AEE_SUCCESS;
    }
    uint64_t c0 = HAP_perf_get_pcycles();
    const int x_in_res    = (p.flags & Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT) != 0u;
    const int rope_in_res = (p.flags & Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT) != 0u;
    if (!x_in_res) {
        if (p.img_va && p.n_img) q4_dcache_invalidate((const void *)(uintptr_t)p.img_va,
                                                      (size_t)p.n_img * p.hidden_size * sizeof(float));
        if (p.txt_va && p.n_txt) q4_dcache_invalidate((const void *)(uintptr_t)p.txt_va,
                                                      (size_t)p.n_txt * p.hidden_size * sizeof(float));
    }
    if (p.mod_img_va && p.hidden_size) q4_dcache_invalidate((const void *)(uintptr_t)p.mod_img_va,
                                                            6u * (size_t)p.hidden_size * sizeof(float));
    if (p.mod_txt_va && p.hidden_size) q4_dcache_invalidate((const void *)(uintptr_t)p.mod_txt_va,
                                                            6u * (size_t)p.hidden_size * sizeof(float));
    if (!rope_in_res) {
        if (p.cos_va && (p.n_txt + p.n_img)) {
            q4_dcache_invalidate((const void *)(uintptr_t)p.cos_va,
                                 (size_t)(p.n_txt + p.n_img) * 64u * sizeof(float));
        }
        if (p.sin_va && (p.n_txt + p.n_img)) {
            q4_dcache_invalidate((const void *)(uintptr_t)p.sin_va,
                                 (size_t)(p.n_txt + p.n_img) * 64u * sizeof(float));
        }
    }
    if (p.img_q_norm_va) q4_dcache_invalidate((const void *)(uintptr_t)p.img_q_norm_va, 128u * sizeof(float));
    if (p.img_k_norm_va) q4_dcache_invalidate((const void *)(uintptr_t)p.img_k_norm_va, 128u * sizeof(float));
    if (p.txt_q_norm_va) q4_dcache_invalidate((const void *)(uintptr_t)p.txt_q_norm_va, 128u * sizeof(float));
    if (p.txt_k_norm_va) q4_dcache_invalidate((const void *)(uintptr_t)p.txt_k_norm_va, 128u * sizeof(float));
    img_dcache_inv_weight_meta(&p.w_img_qkv);
    img_dcache_inv_weight_meta(&p.w_img_proj);
    img_dcache_inv_weight_meta(&p.w_img_mlp_up);
    img_dcache_inv_weight_meta(&p.w_img_mlp_down);
    img_dcache_inv_weight_meta(&p.w_txt_qkv);
    img_dcache_inv_weight_meta(&p.w_txt_proj);
    img_dcache_inv_weight_meta(&p.w_txt_mlp_up);
    img_dcache_inv_weight_meta(&p.w_txt_mlp_down);
    img_dcache_inv_sync();
    int rc = img_exec_double_block(s, &p);
    {
        size_t ib = 0u, tb = 0u;
        if (p.img_va && p.n_img && q4_img_f32_bytes((size_t)p.n_img, (size_t)p.hidden_size, &ib)) {
            img_dcache_finish_io_buf(p.img_va, ib, p.flags, rc);
        }
        if (p.txt_va && p.n_txt && q4_img_f32_bytes((size_t)p.n_txt, (size_t)p.hidden_size, &tb)) {
            img_dcache_finish_io_buf(p.txt_va, tb, p.flags, rc);
        }
        img_dcache_flush_inv_scratch(p.scratch_va, p.scratch_bytes, rc);
    }
    uint64_t c1 = HAP_perf_get_pcycles();
    img_rpc_leave(s, hvx_locked, rc);
    *status  = (int32)rc;
    *pcycles = c1 - c0;
    return AEE_SUCCESS;
}


int q4_img_dsp_single_block(remote_handle64 h, const uint8 *params, int paramsLen,
                            int32 *status, uint64 *pcycles) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !params || paramsLen < (int)sizeof(q4_img_single_block_params_t) || !status || !pcycles) {
        return AEE_EBADPARM;
    }
    q4_img_single_block_params_t p;
    memcpy(&p, params, sizeof(p));
    int hvx_locked = 0;
    int enter_rc = img_rpc_enter(s, &hvx_locked);
    if (__builtin_expect(enter_rc != Q4_OK, 0)) {
        if ((p.flags & Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT) != 0u) {
            size_t xb = 0u;
            if (p.x_va && p.n_tot && q4_img_f32_bytes((size_t)p.n_tot, (size_t)p.hidden_size, &xb)) {
                img_dcache_finish_io_buf(p.x_va, xb, p.flags, Q4_ERR_INVALID_ARG);
            }
        }
        *status  = (int32)enter_rc;
        *pcycles = 0ULL;
        return AEE_SUCCESS;
    }
    uint64_t c0 = HAP_perf_get_pcycles();
    const int x_in_res    = (p.flags & Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT) != 0u;
    const int rope_in_res = (p.flags & Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT) != 0u;
    if (!x_in_res && p.x_va && p.n_tot) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.x_va,
                             (size_t)p.n_tot * p.hidden_size * sizeof(float));
    }
    if (p.mod_va && p.hidden_size) q4_dcache_invalidate((const void *)(uintptr_t)p.mod_va,
                                                        3u * (size_t)p.hidden_size * sizeof(float));
    if (!rope_in_res) {
        if (p.cos_va && p.n_tot) q4_dcache_invalidate((const void *)(uintptr_t)p.cos_va,
                                                      (size_t)p.n_tot * 64u * sizeof(float));
        if (p.sin_va && p.n_tot) q4_dcache_invalidate((const void *)(uintptr_t)p.sin_va,
                                                      (size_t)p.n_tot * 64u * sizeof(float));
    }
    if (p.q_norm_va) q4_dcache_invalidate((const void *)(uintptr_t)p.q_norm_va, 128u * sizeof(float));
    if (p.k_norm_va) q4_dcache_invalidate((const void *)(uintptr_t)p.k_norm_va, 128u * sizeof(float));
    img_dcache_inv_weight_meta(&p.w_linear1);
    img_dcache_inv_weight_meta(&p.w_linear2);
    img_dcache_inv_sync();
    int rc = img_exec_single_block(s, &p);
    {
        size_t xb = 0u;
        if (p.x_va && p.n_tot && q4_img_f32_bytes((size_t)p.n_tot, (size_t)p.hidden_size, &xb)) {
            img_dcache_finish_io_buf(p.x_va, xb, p.flags, rc);
        }
        img_dcache_flush_inv_scratch(p.scratch_va, p.scratch_bytes, rc);
    }
    uint64_t c1 = HAP_perf_get_pcycles();
    img_rpc_leave(s, hvx_locked, rc);
    *status  = (int32)rc;
    *pcycles = c1 - c0;
    return AEE_SUCCESS;
}


int q4_img_dsp_te_layer(remote_handle64 h, const uint8 *params, int paramsLen,
                        int32 *status, uint64 *pcycles) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !params || paramsLen < (int)sizeof(q4_img_te_layer_params_t) || !status || !pcycles) {
        return AEE_EBADPARM;
    }
    q4_img_te_layer_params_t p;
    memcpy(&p, params, sizeof(p));
    int hvx_locked = 0;
    int enter_rc = img_rpc_enter(s, &hvx_locked);
    if (__builtin_expect(enter_rc != Q4_OK, 0)) {
        if ((p.flags & Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT) != 0u) {
            size_t xb = 0u;
            if (p.x_va && p.n_tok && q4_img_f32_bytes((size_t)p.n_tok, (size_t)p.hidden_size, &xb)) {
                img_dcache_finish_io_buf(p.x_va, xb, p.flags, Q4_ERR_INVALID_ARG);
            }
        }
        *status  = (int32)enter_rc;
        *pcycles = 0ULL;
        return AEE_SUCCESS;
    }
    uint64_t c0 = HAP_perf_get_pcycles();
    const int x_in_res    = (p.flags & Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT) != 0u;
    const int rope_in_res = (p.flags & Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT) != 0u;
    if (!x_in_res && p.x_va && p.n_tok) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.x_va,
                             (size_t)p.n_tok * p.hidden_size * sizeof(float));
    }
    if (p.in_norm_va && p.hidden_size) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.in_norm_va, (size_t)p.hidden_size * sizeof(float));
    }
    if (p.post_norm_va && p.hidden_size) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.post_norm_va, (size_t)p.hidden_size * sizeof(float));
    }
    if (p.q_norm_va) q4_dcache_invalidate((const void *)(uintptr_t)p.q_norm_va, 128u * sizeof(float));
    if (p.k_norm_va) q4_dcache_invalidate((const void *)(uintptr_t)p.k_norm_va, 128u * sizeof(float));
    if (!rope_in_res) {
        if (p.cos_va && p.n_tok) q4_dcache_invalidate((const void *)(uintptr_t)p.cos_va,
                                                      (size_t)p.n_tok * 64u * sizeof(float));
        if (p.sin_va && p.n_tok) q4_dcache_invalidate((const void *)(uintptr_t)p.sin_va,
                                                      (size_t)p.n_tok * 64u * sizeof(float));
    }
    img_dcache_inv_weight_meta(&p.w_q);
    img_dcache_inv_weight_meta(&p.w_k);
    img_dcache_inv_weight_meta(&p.w_v);
    img_dcache_inv_weight_meta(&p.w_o);
    img_dcache_inv_weight_meta(&p.w_gate);
    img_dcache_inv_weight_meta(&p.w_up);
    img_dcache_inv_weight_meta(&p.w_down);
    img_dcache_inv_sync();
    int rc = img_exec_te_layer(s, &p);
    {
        size_t xb = 0u;
        if (p.x_va && p.n_tok && q4_img_f32_bytes((size_t)p.n_tok, (size_t)p.hidden_size, &xb)) {
            img_dcache_finish_io_buf(p.x_va, xb, p.flags, rc);
        }
        img_dcache_flush_inv_scratch(p.scratch_va, p.scratch_bytes, rc);
    }
    uint64_t c1 = HAP_perf_get_pcycles();
    img_rpc_leave(s, hvx_locked, rc);
    *status  = (int32)rc;
    *pcycles = c1 - c0;
    return AEE_SUCCESS;
}


int q4_img_dsp_s3_block(remote_handle64 h, const uint8 *params, int paramsLen,
                        int32 *status, uint64 *pcycles) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !params || paramsLen < (int)sizeof(q4_img_s3_block_params_t) ||
        !status || !pcycles) {
        return AEE_EBADPARM;
    }
    q4_img_s3_block_params_t p;
    memcpy(&p, params, sizeof(p));
    int hvx_locked = 0;
    int enter_rc = img_rpc_enter(s, &hvx_locked);
    if (__builtin_expect(enter_rc != Q4_OK, 0)) {
        if ((p.flags & Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT) != 0u) {
            size_t xb = 0u;
            if (p.x_va && p.n_tot && p.hidden_size &&
                q4_img_f32_bytes((size_t)p.n_tot, (size_t)p.hidden_size, &xb)) {
                img_dcache_finish_io_buf(p.x_va, xb, p.flags, Q4_ERR_INVALID_ARG);
            }
        }
        *status  = (int32)enter_rc;
        *pcycles = 0ULL;
        return AEE_SUCCESS;
    }
    uint64_t c0 = HAP_perf_get_pcycles();
    const size_t hb       = (size_t)p.hidden_size * sizeof(float);
    const int x_in_res    = (p.flags & Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT) != 0u;
    const int rope_in_res = (p.flags & Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT) != 0u;
    if (!x_in_res && p.x_va && p.n_tot && p.hidden_size) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.x_va, (size_t)p.n_tot * hb);
    }
    if (p.has_adaln && p.mod_va && p.hidden_size) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.mod_va, 4u * hb);
    }
    if (!rope_in_res) {
        if (p.cos_va && p.n_tot) {
            q4_dcache_invalidate((const void *)(uintptr_t)p.cos_va,
                                 (size_t)p.n_tot * 64u * sizeof(float));
        }
        if (p.sin_va && p.n_tot) {
            q4_dcache_invalidate((const void *)(uintptr_t)p.sin_va,
                                 (size_t)p.n_tot * 64u * sizeof(float));
        }
        if (p.kv_mask_va && p.n_tot) {
            q4_dcache_invalidate((const void *)(uintptr_t)p.kv_mask_va, (size_t)p.n_tot);
        }
    }
    if (p.attn_norm1_va && hb) q4_dcache_invalidate((const void *)(uintptr_t)p.attn_norm1_va, hb);
    if (p.attn_norm2_va && hb) q4_dcache_invalidate((const void *)(uintptr_t)p.attn_norm2_va, hb);
    if (p.ffn_norm1_va  && hb) q4_dcache_invalidate((const void *)(uintptr_t)p.ffn_norm1_va,  hb);
    if (p.ffn_norm2_va  && hb) q4_dcache_invalidate((const void *)(uintptr_t)p.ffn_norm2_va,  hb);
    if (p.q_norm_va) q4_dcache_invalidate((const void *)(uintptr_t)p.q_norm_va, 128u * sizeof(float));
    if (p.k_norm_va) q4_dcache_invalidate((const void *)(uintptr_t)p.k_norm_va, 128u * sizeof(float));
    img_dcache_inv_weight_meta(&p.w_qkv);
    img_dcache_inv_weight_meta(&p.w_o);
    img_dcache_inv_weight_meta(&p.w_w1);
    img_dcache_inv_weight_meta(&p.w_w3);
    img_dcache_inv_weight_meta(&p.w_w2);
    img_dcache_inv_sync();

    int rc = q4_img_s3_block_run(s, &p);
    {
        size_t xb = 0u;
        if (p.x_va && p.n_tot && p.hidden_size &&
            q4_img_f32_bytes((size_t)p.n_tot, (size_t)p.hidden_size, &xb)) {
            img_dcache_finish_io_buf(p.x_va, xb, p.flags, rc);
        }
        img_dcache_flush_inv_scratch(p.scratch_va, p.scratch_bytes, rc);
    }
    uint64_t c1 = HAP_perf_get_pcycles();
    img_rpc_leave(s, hvx_locked, rc);
    *status  = (int32)rc;
    *pcycles = c1 - c0;
    return AEE_SUCCESS;
}


int q4_img_dsp_moe_chunk(remote_handle64 h, const uint8 *params, int paramsLen,
                         int32 *status, uint64 *pcycles) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !params || paramsLen < (int)sizeof(q4_img_moe_chunk_params_t) ||
        !status || !pcycles) {
        return AEE_EBADPARM;
    }
    int hvx_locked = 0;
    int enter_rc = img_rpc_enter(s, &hvx_locked);
    if (__builtin_expect(enter_rc != Q4_OK, 0)) {
        *status  = (int32)enter_rc;
        *pcycles = 0ULL;
        return AEE_SUCCESS;
    }
    q4_img_moe_chunk_params_t p;
    memcpy(&p, params, sizeof(p));
    uint64_t c0 = HAP_perf_get_pcycles();
    const size_t xy_b = (size_t)p.n_tok * (size_t)p.hidden_size * sizeof(float);
    if (p.x_va && xy_b) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.x_va, xy_b);
    }
    if (p.y_va && xy_b && (p.flags & Q4_IMG_OP_FLAG_ACCUM_Y) != 0u) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.y_va, xy_b);
    }
    if (p.exp_meta_va && p.n_experts) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.exp_meta_va,
                             (size_t)p.n_experts * sizeof(q4_img_moe_exp_desc_t));
        img_dcache_inv_sync();
    }
    if (p.tok_idx_va && p.total_pairs) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.tok_idx_va,
                             (size_t)p.total_pairs * sizeof(uint32_t));
    }
    if (p.tok_w_va && p.total_pairs) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.tok_w_va,
                             (size_t)p.total_pairs * sizeof(float));
    }
    if ((p.qtype == Q4_IMG_QT_FP8_E4M3 ||
         (p.qtype == Q4_QT_HVX_Q8_G64 && p.layout_mode == Q4_LAYOUT_ROW_MAJOR)) &&
        p.is_va40 == 0u && p.slab_va64 != 0ULL && p.exp_meta_va != 0ULL && p.n_experts <= 256u) {
        const q4_img_moe_exp_desc_t *em =
            (const q4_img_moe_exp_desc_t *)(uintptr_t)p.exp_meta_va;
        const uint64_t gu_sc_off = ((uint64_t)p.inter_dim * (uint64_t)p.hidden_size + 127ULL) & ~127ULL;
        for (uint32_t e = 0u; e < p.n_experts; e++) {
            if (em[e].pair_count == 0u) continue;
            q4_dcache_invalidate((const void *)(uintptr_t)(p.slab_va64 + em[e].gate_rel_off + gu_sc_off),
                                 (size_t)p.inter_dim * sizeof(float));
            q4_dcache_invalidate((const void *)(uintptr_t)(p.slab_va64 + em[e].up_rel_off + gu_sc_off),
                                 (size_t)p.inter_dim * sizeof(float));
            q4_dcache_invalidate((const void *)(uintptr_t)(p.slab_va64 + em[e].down_rel_off + gu_sc_off),
                                 (size_t)p.hidden_size * sizeof(float));
        }
    }

    img_dcache_inv_sync();

    int rc = q4_img_moe_chunk_run(s, &p);
    {
        size_t yb = 0u;
        if (p.y_va && q4_img_f32_bytes((size_t)p.n_tok, (size_t)p.hidden_size, &yb)) {
            img_dcache_clean_or_flush_inv(p.y_va, yb, rc);
        }
        img_dcache_flush_inv_scratch(p.scratch_va, p.scratch_bytes, rc);
    }
    uint64_t c1 = HAP_perf_get_pcycles();
    img_rpc_leave(s, hvx_locked, rc);
    *status  = (int32)rc;
    *pcycles = c1 - c0;
    return AEE_SUCCESS;
}


int q4_img_dsp_yield_vtcm(remote_handle64 h, uint32 flags, int32 *status,
                          uint32 *vtcm_released_bytes) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !status || !vtcm_released_bytes) return AEE_EBADPARM;
    uint32_t rel = 0u;
    int rc = q4_img_session_yield_vtcm(s, (uint32_t)flags, &rel);
    *status              = (int32)rc;
    *vtcm_released_bytes = (uint32)rel;
    return AEE_SUCCESS;
}

int q4_img_dsp_resume_vtcm(remote_handle64 h, uint32 flags, int32 *status,
                           uint32 *vtcm_locked_bytes, int32 *hmx_lock_rc) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !status || !vtcm_locked_bytes || !hmx_lock_rc) return AEE_EBADPARM;
    uint32_t locked = 0u;
    int32_t  hrc    = Q4_ERR_HMX_LOCK;
    int rc = q4_img_session_resume_vtcm(s, (uint32_t)flags, &locked, &hrc);
    *status            = (int32)rc;
    *vtcm_locked_bytes = (uint32)locked;
    *hmx_lock_rc       = (int32)hrc;
    return AEE_SUCCESS;
}

int q4_img_dsp_set_preempt_ctrl(remote_handle64 h, uint64 ctrl_va, uint32 ctrl_flags,
                                int32 *status, uint32 *prev_flags) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !status || !prev_flags) return AEE_EBADPARM;
    if ((ctrl_flags & Q4_IMG_PREEMPT_KEEP_CTRL_VA) == 0u) {
        if (ctrl_va != 0ULL && ((ctrl_va >> 32) != 0ULL || (ctrl_va & 3ULL) != 0ULL)) {
            *prev_flags = (uint32)atomic_load_explicit(&s->preempt_flags, memory_order_acquire);
            *status     = (int32)Q4_ERR_INVALID_ARG;
            return AEE_SUCCESS;
        }
        atomic_store_explicit(&s->preempt_ctrl_va32, (uint32_t)ctrl_va, memory_order_release);
    }
    const uint32_t new_f = (uint32_t)(ctrl_flags & ~Q4_IMG_PREEMPT_KEEP_CTRL_VA);
    uint32_t old_f = atomic_exchange_explicit(&s->preempt_flags, new_f, memory_order_acq_rel);
    *prev_flags = (uint32)old_f;
    *status     = (int32)Q4_OK;
    return AEE_SUCCESS;
}

static void img_dcache_inv_ocr_w(const q4_img_weight_ref_t *w, uint64_t override_sc_va) {
    if (!w) return;
    if (override_sc_va != 0ULL && w->n_rows > 0u) {
        if (w->bias_va64 != 0ULL) {
            q4_dcache_invalidate((const void *)(uintptr_t)w->bias_va64,
                                 (size_t)w->n_rows * sizeof(float));
        }
        if ((override_sc_va >> 32) == 0ULL) {
            q4_dcache_invalidate((const void *)(uintptr_t)override_sc_va,
                                 (size_t)w->n_rows * sizeof(float));
        }
    } else {
        img_dcache_inv_weight_meta(w);
    }
}

int q4_img_dsp_ocr_reader_run(remote_handle64 h, const uint8 *params, int paramsLen,
                              int32 *status, uint64 *pcycles) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !params || paramsLen < (int)sizeof(q4_img_ocr_reader_params_t) ||
        !status || !pcycles) {
        return AEE_EBADPARM;
    }
    int hvx_locked = 0;
    int enter_rc = img_rpc_enter(s, &hvx_locked);
    if (__builtin_expect(enter_rc != Q4_OK, 0)) {
        *status  = (int32)enter_rc;
        *pcycles = 0ULL;
        return AEE_SUCCESS;
    }

    q4_img_ocr_reader_params_t p;
    memcpy(&p, params, sizeof(p));
    uint64_t c0 = HAP_perf_get_pcycles();

    static const uint32_t def_sc[8] = { 32u, 64u, 96u, 96u, 96u, 128u, 128u, 128u };
    uint32_t sc[8];
    for (uint32_t i = 0u; i < 8u; i++) sc[i] = p.stem_c[i] ? p.stem_c[i] : def_sc[i];

    const uint32_t T         = p.w_pad >> 2;
    const uint32_t BT        = p.batch_lines * T;
    const uint32_t D         = p.d_model;
    const size_t   d_bytes   = (size_t)D * sizeof(float);
    const int      skip_stem = (p.flags & Q4_IMG_OCR_FLAG_SKIP_STEM) ? 1 : 0;
    const int      skip_head = (p.flags & Q4_IMG_OCR_FLAG_SKIP_HEAD) ? 1 : 0;
    const size_t   ink_bytes = (p.ink_va && p.batch_lines && p.line_height && p.w_pad)
                             ? (skip_stem
                                ? ((size_t)BT * (size_t)(sc[7] * (p.line_height >> 3)) * sizeof(float))
                                : ((size_t)p.batch_lines * p.line_height * p.w_pad * sizeof(float)))
                             : 0u;
    const size_t   vl_bytes  = (p.valid_lens_va && p.batch_lines)
                             ? ((size_t)p.batch_lines * sizeof(uint32_t))
                             : 0u;
    const uint32_t out_cols  = skip_head ? D : p.n_classes;
    const size_t   out_bytes = (p.logits_va && BT && out_cols)
                             ? ((size_t)BT * (size_t)out_cols * sizeof(float))
                             : 0u;
    const size_t   min_scr   = q4_img_ocr_reader_scratch_bytes(
                                   p.batch_lines, p.line_height, p.w_pad, D, p.ffn_dim, p.stem_c);

    if (ink_bytes) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.ink_va, ink_bytes);
    }
    if (vl_bytes) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.valid_lens_va, vl_bytes);
    }
    if (!skip_stem) {
        if (p.stem_w_va[0]) {
            q4_dcache_invalidate((const void *)(uintptr_t)p.stem_w_va[0],
                                 (size_t)sc[0] * 9u * sizeof(float));
        }
        if (p.stem_b_va[0]) {
            q4_dcache_invalidate((const void *)(uintptr_t)p.stem_b_va[0],
                                 (size_t)sc[0] * sizeof(float));
        }
        for (uint32_t i = 1u; i < 8u; i++) {
            if (p.stem_w_va[i]) {
                q4_dcache_invalidate((const void *)(uintptr_t)p.stem_w_va[i],
                                     (size_t)sc[i] * (size_t)sc[i - 1u] * 9u);
            }
            if (p.stem_sc_va[i]) {
                q4_dcache_invalidate((const void *)(uintptr_t)p.stem_sc_va[i],
                                     (size_t)sc[i] * sizeof(float));
            }
            if (p.stem_b_va[i]) {
                q4_dcache_invalidate((const void *)(uintptr_t)p.stem_b_va[i],
                                     (size_t)sc[i] * sizeof(float));
            }
        }
    }
    img_dcache_inv_ocr_w(&p.w_proj, p.proj_sc_va);
    if (p.pos_w_va && d_bytes) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.pos_w_va, 9u * d_bytes);
    }
    if (p.pos_b_va && d_bytes) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.pos_b_va, d_bytes);
    }
    if (p.layers_va && p.n_layers > 0u && p.n_layers <= Q4_IMG_OCR_MAX_LAYERS) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.layers_va,
                             (size_t)p.n_layers * sizeof(q4_img_ocr_enc_layer_t));
        img_dcache_inv_sync();
        const q4_img_ocr_enc_layer_t *ls =
            (const q4_img_ocr_enc_layer_t *)(uintptr_t)p.layers_va;
        for (uint32_t l = 0u; l < p.n_layers; l++) {
            if (ls[l].norm1_w_va && d_bytes) q4_dcache_invalidate((const void *)(uintptr_t)ls[l].norm1_w_va, d_bytes);
            if (ls[l].norm1_b_va && d_bytes) q4_dcache_invalidate((const void *)(uintptr_t)ls[l].norm1_b_va, d_bytes);
            if (ls[l].norm2_w_va && d_bytes) q4_dcache_invalidate((const void *)(uintptr_t)ls[l].norm2_w_va, d_bytes);
            if (ls[l].norm2_b_va && d_bytes) q4_dcache_invalidate((const void *)(uintptr_t)ls[l].norm2_b_va, d_bytes);
            img_dcache_inv_ocr_w(&ls[l].w_in_proj,  ls[l].in_proj_sc_va);
            img_dcache_inv_ocr_w(&ls[l].w_out_proj, ls[l].out_proj_sc_va);
            img_dcache_inv_ocr_w(&ls[l].w_lin1,     ls[l].lin1_sc_va);
            img_dcache_inv_ocr_w(&ls[l].w_lin2,     ls[l].lin2_sc_va);
        }
    }
    if (p.norm_w_va && d_bytes) q4_dcache_invalidate((const void *)(uintptr_t)p.norm_w_va, d_bytes);
    if (p.norm_b_va && d_bytes) q4_dcache_invalidate((const void *)(uintptr_t)p.norm_b_va, d_bytes);
    if (!skip_head) img_dcache_inv_ocr_w(&p.w_head, p.head_sc_va);
    img_dcache_inv_sync();

    int rc = q4_img_ocr_reader_run(s, &p);

    /* Multi-bucket / multi-page io_arena cache teardown (NG-ISA-10):
     * Host reuses one contiguous DMA-BUF across variable-shape OCR buckets with shifted
     * vl_off/log_off/scr_off. Because Hexagon QuRT dcinva flushes dirty lines back to DDR
     * before invalidating, ANY dirty scratch_va line left resident in Hexagon L1D/L2 after
     * Bucket 1 overwrites ARM64's fresh Bucket 0 ink_va/valid_lens_va on the next call.
     * Unconditionally flush+invalidate logits, scratch, ink, and valid_lens before exit
     * (covering both Q4_OK and preemption/runtime errors) so 0 io_arena lines linger in L2. */
    if (rc != Q4_ERR_INVALID_ARG && min_scr > 0u && (size_t)p.scratch_bytes >= min_scr) {
        if (out_bytes) {
            q4_dcache_flush_inv((const void *)(uintptr_t)p.logits_va, out_bytes);
        }
        if (p.scratch_va && (p.scratch_va >> 32) == 0ULL) {
            const size_t min_scr_128 = (min_scr + 127u) & ~(size_t)127u;
            const size_t scr_clean   = (min_scr_128 < (size_t)p.scratch_bytes)
                                     ? min_scr_128 : (size_t)p.scratch_bytes;
            if (scr_clean > 0u) {
                q4_dcache_flush_inv((const void *)(uintptr_t)p.scratch_va, scr_clean);
            }
        }
        if (ink_bytes) {
            q4_dcache_flush_inv((const void *)(uintptr_t)p.ink_va, ink_bytes);
        }
        if (vl_bytes) {
            q4_dcache_flush_inv((const void *)(uintptr_t)p.valid_lens_va, vl_bytes);
        }
    }

    uint64_t c1 = HAP_perf_get_pcycles();
    img_rpc_leave(s, hvx_locked, rc);
    *status  = (int32)rc;
    *pcycles = c1 - c0;
    return AEE_SUCCESS;
}

int q4_img_dsp_video_dit_block_run(remote_handle64 h, const uint8 *params, int paramsLen,
                                   int32 *status, uint64 *pcycles) {
    q4_img_session_t *s = (q4_img_session_t *)(uintptr_t)h;
    if (!s || !params || paramsLen < (int)sizeof(q4_img_video_dit_params_t) ||
        !status || !pcycles) {
        return AEE_EBADPARM;
    }
    int hvx_locked = 0;
    int enter_rc = img_rpc_enter(s, &hvx_locked);
    if (__builtin_expect(enter_rc != Q4_OK, 0)) {
        *status  = (int32)enter_rc;
        *pcycles = 0ULL;
        return AEE_SUCCESS;
    }

    q4_img_video_dit_params_t p;
    memcpy(&p, params, sizeof(p));
    uint64_t c0 = HAP_perf_get_pcycles();

    const uint32_t D       = p.hidden_size;
    const uint32_t ctx_dim = p.ctx_dim ? p.ctx_dim : D;
    const size_t   d_bytes = (size_t)D * sizeof(float);
    const size_t   qn_b    = ((p.flags & Q4_IMG_VID_FLAG_FULL_D_QKNORM) ? (size_t)D : (size_t)p.head_dim)
                           * sizeof(float);
    if (p.x_va && p.n_vid && d_bytes) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.x_va, (size_t)p.n_vid * d_bytes);
    }
    if (p.ctx_va && p.n_ctx && ctx_dim) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.ctx_va,
                             (size_t)p.n_ctx * ctx_dim * sizeof(float));
    }
    if (p.ctx_mask_va && p.n_ctx) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.ctx_mask_va, (size_t)p.n_ctx);
    }
    if (p.mod_va && d_bytes) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.mod_va, 6u * d_bytes);
    }
    if (p.cos_va && p.n_vid && p.head_dim) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.cos_va,
                             (size_t)p.n_vid * (p.head_dim >> 1) * sizeof(float));
    }
    if (p.sin_va && p.n_vid && p.head_dim) {
        q4_dcache_invalidate((const void *)(uintptr_t)p.sin_va,
                             (size_t)p.n_vid * (p.head_dim >> 1) * sizeof(float));
    }
    if (p.sa_q_norm_va && qn_b) q4_dcache_invalidate((const void *)(uintptr_t)p.sa_q_norm_va, qn_b);
    if (p.sa_k_norm_va && qn_b) q4_dcache_invalidate((const void *)(uintptr_t)p.sa_k_norm_va, qn_b);
    if (p.ca_q_norm_va && qn_b) q4_dcache_invalidate((const void *)(uintptr_t)p.ca_q_norm_va, qn_b);
    if (p.ca_k_norm_va && qn_b) q4_dcache_invalidate((const void *)(uintptr_t)p.ca_k_norm_va, qn_b);
    if (p.ca_norm_w_va && d_bytes) q4_dcache_invalidate((const void *)(uintptr_t)p.ca_norm_w_va, d_bytes);
    if (p.ca_norm_b_va && d_bytes) q4_dcache_invalidate((const void *)(uintptr_t)p.ca_norm_b_va, d_bytes);
    img_dcache_inv_weight_meta(&p.w_sa_q);
    img_dcache_inv_weight_meta(&p.w_sa_k);
    img_dcache_inv_weight_meta(&p.w_sa_v);
    img_dcache_inv_weight_meta(&p.w_sa_o);
    if (p.n_ctx && !(p.flags & Q4_IMG_VID_FLAG_SKIP_CROSS_ATTN)) {
        img_dcache_inv_weight_meta(&p.w_ca_q);
        img_dcache_inv_weight_meta(&p.w_ca_k);
        img_dcache_inv_weight_meta(&p.w_ca_v);
        img_dcache_inv_weight_meta(&p.w_ca_o);
    }
    img_dcache_inv_weight_meta(&p.w_ff_in);
    img_dcache_inv_weight_meta(&p.w_ff_out);
    img_dcache_inv_sync();

    int rc = q4_img_video_dit_block_run(s, &p);
    {
        size_t xb = 0u;
        if (p.x_va && p.n_vid && D && q4_img_f32_bytes((size_t)p.n_vid, (size_t)D, &xb)) {
            img_dcache_clean_or_flush_inv(p.x_va, xb, rc);
        }
        if (p.xattn_stats_va) {
            img_dcache_clean_or_flush_inv(p.xattn_stats_va, 2u * sizeof(uint32_t), rc);
        }
        img_dcache_flush_inv_scratch(p.scratch_va, p.scratch_bytes, rc);
    }

    uint64_t c1 = HAP_perf_get_pcycles();
    img_rpc_leave(s, hvx_locked, rc);
    *status  = (int32)rc;
    *pcycles = c1 - c0;
    return AEE_SUCCESS;
}

