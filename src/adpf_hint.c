/*
 * adpf_hint.c - BS-A1 Android 16 ADPF (APerformanceHint) CPU+GPU session helper
 *
 * Clones src/vision_enc.c's proven runtime dlopen("libandroid.so") pattern with
 * zero extra DT_NEEDED, protecting background Hermes/Termux :8080/v1 inference
 * from Android 16 Doze/EAS little-core throttling while strictly preserving
 * battery life via setPreferPowerEfficiency(true) on idle or thermal >= 2.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 */
#define _GNU_SOURCE
#include "adpf_hint.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/syscall.h>
#endif

#if defined(__ANDROID__)
#include <dlfcn.h>

typedef struct APerformanceHintManager APerformanceHintManager;
typedef struct APerformanceHintSession APerformanceHintSession;

typedef APerformanceHintManager *(*q4_adpf_get_mgr_fn)(void);
typedef APerformanceHintSession *(*q4_adpf_create_fn)(
    APerformanceHintManager *, const int32_t *, size_t, int64_t);
typedef void    (*q4_adpf_close_fn)(APerformanceHintSession *);
typedef int     (*q4_adpf_report_fn)(APerformanceHintSession *, int64_t);
typedef int64_t (*q4_adpf_rate_fn)(APerformanceHintManager *);
typedef int     (*q4_adpf_pref_eff_fn)(APerformanceHintSession *, bool);
typedef int     (*q4_adpf_workload_inc_fn)(APerformanceHintSession *, bool, bool, const char *);
typedef int     (*q4_adpf_set_threads_fn)(APerformanceHintSession *, const int32_t *, size_t);
#endif

#define Q4_ADPF_TARGET_NS        4000000LL   /* 4 ms target -> immediate OPP boost for active turns */
#define Q4_ADPF_MIN_INTERVAL_NS  1000000LL   /* >= 1 ms floor */
#define Q4_ADPF_MAX_INTERVAL_NS 10000000LL   /* <= 10 ms ceiling */

struct q4_adpf_hint {
    pthread_mutex_t mu;
    bool            has_gpu;
    bool            in_work;
    bool            prefer_power_eff;
    int             thermal_lvl;
    int32_t         base_tid;
    int32_t         last_worker_tid;
    int64_t         target_ns;
    int64_t         min_interval_ns;
    int64_t         last_report_ns;
#if defined(__ANDROID__)
    void                    *dl;
    APerformanceHintSession *sess;
    q4_adpf_close_fn         fn_close;
    q4_adpf_report_fn        fn_report;
    q4_adpf_pref_eff_fn      fn_pref_eff;
    q4_adpf_workload_inc_fn  fn_workload_inc;
    q4_adpf_set_threads_fn   fn_set_threads;
#endif
};

static int64_t adpf_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

int32_t q4_adpf_current_tid(void) {
#if defined(__linux__) || defined(__ANDROID__)
    return (int32_t)syscall(SYS_gettid);
#else
    return 0;
#endif
}

q4_adpf_hint_t *q4_adpf_hint_create(bool has_gpu) {
    q4_adpf_hint_t *h = (q4_adpf_hint_t *)calloc(1, sizeof(*h));
    if (!h) return NULL;
    pthread_mutex_init(&h->mu, NULL);
    h->has_gpu          = has_gpu;
    h->in_work          = false;
    h->prefer_power_eff = true;
    h->thermal_lvl      = 0;
    h->target_ns        = Q4_ADPF_TARGET_NS;
    h->min_interval_ns  = Q4_ADPF_MAX_INTERVAL_NS;
    return h;
}

#if defined(__ANDROID__)
static void adpf_open_locked(q4_adpf_hint_t *h, int32_t tid) {
    if (h->sess || tid <= 0) return;
    void *dl = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl) return;

    q4_adpf_get_mgr_fn get_mgr = (q4_adpf_get_mgr_fn)(uintptr_t)dlsym(dl, "APerformanceHint_getManager");
    q4_adpf_create_fn  create  = (q4_adpf_create_fn)(uintptr_t)dlsym(dl, "APerformanceHint_createSession");
    q4_adpf_close_fn   close_f = (q4_adpf_close_fn)(uintptr_t)dlsym(dl, "APerformanceHint_closeSession");
    APerformanceHintManager *mgr = (get_mgr && create && close_f) ? get_mgr() : NULL;
    int32_t tids[1] = { tid };
    APerformanceHintSession *sess = mgr ? create(mgr, tids, 1u, h->target_ns) : NULL;
    if (!sess) {
        dlclose(dl);
        return;
    }

    h->dl              = dl;
    h->sess            = sess;
    h->fn_close        = close_f;
    h->fn_report       = (q4_adpf_report_fn)(uintptr_t)dlsym(dl, "APerformanceHint_reportActualWorkDuration");
    h->fn_pref_eff     = (q4_adpf_pref_eff_fn)(uintptr_t)dlsym(dl, "APerformanceHint_setPreferPowerEfficiency");
    h->fn_workload_inc = (q4_adpf_workload_inc_fn)(uintptr_t)dlsym(dl, "APerformanceHint_notifyWorkloadIncrease");
    h->fn_set_threads  = (q4_adpf_set_threads_fn)(uintptr_t)dlsym(dl, "APerformanceHint_setThreads");

    q4_adpf_rate_fn rate_f = (q4_adpf_rate_fn)(uintptr_t)dlsym(dl, "APerformanceHint_getPreferredUpdateRateNanos");
    if (rate_f) {
        int64_t r = rate_f(mgr);
        if (r > 0) {
            if (r < Q4_ADPF_MIN_INTERVAL_NS) r = Q4_ADPF_MIN_INTERVAL_NS;
            if (r > Q4_ADPF_MAX_INTERVAL_NS) r = Q4_ADPF_MAX_INTERVAL_NS;
            h->min_interval_ns = r;
        }
    }

    h->last_worker_tid = tid;
    if (h->fn_pref_eff) {
        (void)h->fn_pref_eff(h->sess, h->prefer_power_eff);
    }
}

static void adpf_close_locked(q4_adpf_hint_t *h) {
    if (h->sess && h->fn_close) {
        if (h->fn_pref_eff) (void)h->fn_pref_eff(h->sess, true);
        h->fn_close(h->sess);
        h->sess = NULL;
    }
    if (h->dl) {
        dlclose(h->dl);
        h->dl = NULL;
    }
    h->fn_close        = NULL;
    h->fn_report       = NULL;
    h->fn_pref_eff     = NULL;
    h->fn_workload_inc = NULL;
    h->fn_set_threads  = NULL;
    h->last_worker_tid = 0;
}
#endif

void q4_adpf_hint_attach_base_tid(q4_adpf_hint_t *h, int32_t tid) {
    if (!h) return;
    if (tid <= 0) tid = q4_adpf_current_tid();
    pthread_mutex_lock(&h->mu);
    h->base_tid = tid;
#if defined(__ANDROID__)
    adpf_open_locked(h, tid);
#endif
    pthread_mutex_unlock(&h->mu);
}

void q4_adpf_hint_close_session(q4_adpf_hint_t *h) {
    if (!h) return;
    pthread_mutex_lock(&h->mu);
    h->in_work          = false;
    h->prefer_power_eff = true;
#if defined(__ANDROID__)
    adpf_close_locked(h);
#endif
    pthread_mutex_unlock(&h->mu);
}

void q4_adpf_hint_destroy(q4_adpf_hint_t *h) {
    if (!h) return;
    q4_adpf_hint_close_session(h);
    pthread_mutex_destroy(&h->mu);
    free(h);
}

void q4_adpf_hint_begin_work(q4_adpf_hint_t *h, int32_t worker_tid) {
    if (!h) return;
    if (worker_tid <= 0) worker_tid = q4_adpf_current_tid();
    pthread_mutex_lock(&h->mu);
    h->in_work = true;
    const bool eff = (h->thermal_lvl >= 2);
    h->prefer_power_eff = eff;
#if defined(__ANDROID__)
    if (!h->sess && worker_tid > 0) {
        if (h->base_tid <= 0) h->base_tid = worker_tid;
        adpf_open_locked(h, h->base_tid);
    }
    if (h->sess) {
        if (h->fn_set_threads && worker_tid > 0 && worker_tid != h->last_worker_tid) {
            int32_t tids[2];
            size_t nt = 0u;
            if (h->base_tid > 0) tids[nt++] = h->base_tid;
            if (nt == 0u || tids[0] != worker_tid) tids[nt++] = worker_tid;
            if (nt > 0u) (void)h->fn_set_threads(h->sess, tids, nt);
            h->last_worker_tid = worker_tid;
        }
        if (h->fn_pref_eff) {
            (void)h->fn_pref_eff(h->sess, eff);
        }
        if (!eff) {
            if (h->fn_workload_inc) {
                (void)h->fn_workload_inc(h->sess, true, h->has_gpu, "q4_eng");
            }
            if (h->fn_report) {
                (void)h->fn_report(h->sess, h->target_ns * 4LL);
                h->last_report_ns = adpf_now_ns();
            }
        }
    }
#else
    (void)worker_tid;
#endif
    pthread_mutex_unlock(&h->mu);
}

void q4_adpf_hint_report_work(q4_adpf_hint_t *h, int64_t work_ns) {
    if (!h) return;
#if defined(__ANDROID__)
    pthread_mutex_lock(&h->mu);
    if (h->sess && h->fn_report && h->in_work && !h->prefer_power_eff && h->thermal_lvl < 2) {
        int64_t now = adpf_now_ns();
        if (now - h->last_report_ns >= h->min_interval_ns) {
            int64_t dur = (work_ns > 0LL) ? work_ns : (h->target_ns * 4LL);
            (void)h->fn_report(h->sess, dur);
            h->last_report_ns = now;
        }
    }
    pthread_mutex_unlock(&h->mu);
#else
    (void)work_ns;
#endif
}

void q4_adpf_hint_end_work(q4_adpf_hint_t *h) {
    if (!h) return;
    pthread_mutex_lock(&h->mu);
    h->in_work          = false;
    h->prefer_power_eff = true;
#if defined(__ANDROID__)
    if (h->sess) {
        if (h->fn_pref_eff) {
            (void)h->fn_pref_eff(h->sess, true);
        }
        if (h->fn_set_threads && h->base_tid > 0 && h->last_worker_tid != h->base_tid) {
            int32_t tids[1] = { h->base_tid };
            (void)h->fn_set_threads(h->sess, tids, 1u);
            h->last_worker_tid = h->base_tid;
        }
    }
#endif
    pthread_mutex_unlock(&h->mu);
}

void q4_adpf_hint_set_thermal(q4_adpf_hint_t *h, int android_thermal_status) {
    if (!h) return;
    if (android_thermal_status < 0) android_thermal_status = 0;
    pthread_mutex_lock(&h->mu);
    h->thermal_lvl = android_thermal_status;
    const bool eff = (h->thermal_lvl >= 2) || !h->in_work;
    h->prefer_power_eff = eff;
#if defined(__ANDROID__)
    if (h->sess && h->fn_pref_eff) {
        (void)h->fn_pref_eff(h->sess, eff);
    }
#endif
    pthread_mutex_unlock(&h->mu);
}

bool q4_adpf_hint_is_power_eff(const q4_adpf_hint_t *h) {
    if (!h) return true;
    q4_adpf_hint_t *mh = (q4_adpf_hint_t *)h;
    pthread_mutex_lock(&mh->mu);
    bool v = mh->prefer_power_eff;
    pthread_mutex_unlock(&mh->mu);
    return v;
}

bool q4_adpf_hint_is_in_work(const q4_adpf_hint_t *h) {
    if (!h) return false;
    q4_adpf_hint_t *mh = (q4_adpf_hint_t *)h;
    pthread_mutex_lock(&mh->mu);
    bool v = mh->in_work;
    pthread_mutex_unlock(&mh->mu);
    return v;
}

int q4_adpf_hint_thermal_level(const q4_adpf_hint_t *h) {
    if (!h) return 0;
    q4_adpf_hint_t *mh = (q4_adpf_hint_t *)h;
    pthread_mutex_lock(&mh->mu);
    int v = mh->thermal_lvl;
    pthread_mutex_unlock(&mh->mu);
    return v;
}
