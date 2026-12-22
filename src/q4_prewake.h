/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_prewake.h - Zero-stall Linux futex / condvar post-NPU worker pre-wake helper
 *
 * Clean-room C11 synchronization primitive designed to wake host worker pools
 * (248K NEON sampler, 128K QSA KV streamer, Tier-2 workers) cleanly as NPU
 * completion approaches with zero busy-spin waste and sub-50us wake jitter:
 *   - Linux/Android: direct SYS_futex (FUTEX_WAIT_PRIVATE / FUTEX_WAKE_PRIVATE)
 *     with seq_cst Dekker ordering (provably zero lost wakeups) and 0-syscall
 *     fast path when no waiter is parked.
 *   - Portable POSIX fallback: pthread_mutex_t + pthread_cond_t on non-Linux hosts.
 */
#ifndef Q4_PREWAKE_H
#define Q4_PREWAKE_H

#include <errno.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#define Q4_PREWAKE_USE_FUTEX 1
#else
#include <pthread.h>
#define Q4_PREWAKE_USE_FUTEX 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_PREWAKE_SHUTDOWN (-1)
#define Q4_PREWAKE_TIMEOUT  (0)
#define Q4_PREWAKE_WOKEN    (1)

typedef struct q4_prewake_stats {
    uint64_t signals;      /* Total q4_prewake_signal() invocations */
    uint64_t kernel_wakes; /* Kernel futex/cond wakeups issued (waiters > 0) */
    uint64_t fast_skips;   /* Signals eliding kernel wake (waiters == 0 -> 0 syscalls!) */
    uint64_t waits;        /* Total blocking waits entered */
    uint32_t current_epoch;
    bool     uses_futex;
} q4_prewake_stats_t;

typedef struct q4_prewake {
    _Atomic uint32_t epoch;
    _Atomic uint32_t waiters;
    _Atomic uint32_t shutdown;
    _Atomic uint64_t stat_signals;
    _Atomic uint64_t stat_kernel_wakes;
    _Atomic uint64_t stat_fast_skips;
    _Atomic uint64_t stat_waits;
#if !Q4_PREWAKE_USE_FUTEX
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
#endif
} q4_prewake_t;

static inline void q4_prewake_init(q4_prewake_t *pw) {
    if (!pw) return;
    atomic_init(&pw->epoch, 0u);
    atomic_init(&pw->waiters, 0u);
    atomic_init(&pw->shutdown, 0u);
    atomic_init(&pw->stat_signals, 0ULL);
    atomic_init(&pw->stat_kernel_wakes, 0ULL);
    atomic_init(&pw->stat_fast_skips, 0ULL);
    atomic_init(&pw->stat_waits, 0ULL);
#if !Q4_PREWAKE_USE_FUTEX
    pthread_mutex_init(&pw->mu, NULL);
    pthread_cond_init(&pw->cv, NULL);
#endif
}

static inline void q4_prewake_destroy(q4_prewake_t *pw) {
    if (!pw) return;
#if !Q4_PREWAKE_USE_FUTEX
    pthread_cond_destroy(&pw->cv);
    pthread_mutex_destroy(&pw->mu);
#endif
}

static inline uint32_t q4_prewake_epoch(const q4_prewake_t *pw) {
    if (!pw) return 0u;
    return atomic_load_explicit(&pw->epoch, memory_order_acquire);
}

static inline bool q4_prewake_is_shutdown(const q4_prewake_t *pw) {
    if (!pw) return true;
    return atomic_load_explicit(&pw->shutdown, memory_order_acquire) != 0u;
}

static inline uint32_t q4_prewake_signal(q4_prewake_t *pw) {
    if (!pw) return 0u;
    atomic_fetch_add_explicit(&pw->stat_signals, 1ULL, memory_order_relaxed);
#if Q4_PREWAKE_USE_FUTEX
    uint32_t next = atomic_fetch_add_explicit(&pw->epoch, 1u, memory_order_release) + 1u;
    /* Dekker barrier pairs with waiter's seq_cst fetch_add(waiters) -> load(epoch) */
    atomic_thread_fence(memory_order_seq_cst);
    if (atomic_load_explicit(&pw->waiters, memory_order_acquire) > 0u) {
        atomic_fetch_add_explicit(&pw->stat_kernel_wakes, 1ULL, memory_order_relaxed);
        (void)syscall(SYS_futex, (uint32_t *)&pw->epoch, FUTEX_WAKE_PRIVATE,
                      INT_MAX, NULL, NULL, 0);
    } else {
        atomic_fetch_add_explicit(&pw->stat_fast_skips, 1ULL, memory_order_relaxed);
    }
    return next;
#else
    pthread_mutex_lock(&pw->mu);
    uint32_t next = atomic_fetch_add_explicit(&pw->epoch, 1u, memory_order_release) + 1u;
    if (atomic_load_explicit(&pw->waiters, memory_order_acquire) > 0u) {
        atomic_fetch_add_explicit(&pw->stat_kernel_wakes, 1ULL, memory_order_relaxed);
        pthread_cond_broadcast(&pw->cv);
    } else {
        atomic_fetch_add_explicit(&pw->stat_fast_skips, 1ULL, memory_order_relaxed);
    }
    pthread_mutex_unlock(&pw->mu);
    return next;
#endif
}

static inline void q4_prewake_shutdown(q4_prewake_t *pw) {
    if (!pw) return;
#if Q4_PREWAKE_USE_FUTEX
    atomic_store_explicit(&pw->shutdown, 1u, memory_order_release);
    (void)atomic_fetch_add_explicit(&pw->epoch, 1u, memory_order_release);
    atomic_thread_fence(memory_order_seq_cst);
    (void)syscall(SYS_futex, (uint32_t *)&pw->epoch, FUTEX_WAKE_PRIVATE,
                  INT_MAX, NULL, NULL, 0);
#else
    pthread_mutex_lock(&pw->mu);
    atomic_store_explicit(&pw->shutdown, 1u, memory_order_release);
    (void)atomic_fetch_add_explicit(&pw->epoch, 1u, memory_order_release);
    pthread_cond_broadcast(&pw->cv);
    pthread_mutex_unlock(&pw->mu);
#endif
}

static inline uint64_t q4_prewake_mono_ns_(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* Wait until epoch != seen_epoch, shutdown is signaled, or optional timeout_us elapses
 * (timeout_us == 0 waits indefinitely). Zero busy-spin; returns Q4_PREWAKE_{WOKEN,TIMEOUT,SHUTDOWN}. */
static inline int q4_prewake_wait(q4_prewake_t *pw,
                                  uint32_t seen_epoch,
                                  uint32_t timeout_us,
                                  uint32_t *out_new_epoch) {
    if (!pw) return Q4_PREWAKE_SHUTDOWN;
    uint32_t cur = atomic_load_explicit(&pw->epoch, memory_order_acquire);
    if (atomic_load_explicit(&pw->shutdown, memory_order_acquire) != 0u) {
        if (out_new_epoch) *out_new_epoch = cur;
        return Q4_PREWAKE_SHUTDOWN;
    }
    if (cur != seen_epoch) {
        if (out_new_epoch) *out_new_epoch = cur;
        return Q4_PREWAKE_WOKEN;
    }

    atomic_fetch_add_explicit(&pw->stat_waits, 1ULL, memory_order_relaxed);
    const uint64_t deadline_ns = (timeout_us > 0u)
                               ? (q4_prewake_mono_ns_() + (uint64_t)timeout_us * 1000ULL)
                               : 0ULL;

#if Q4_PREWAKE_USE_FUTEX
    atomic_fetch_add_explicit(&pw->waiters, 1u, memory_order_seq_cst);
    int rc = Q4_PREWAKE_WOKEN;
    for (;;) {
        cur = atomic_load_explicit(&pw->epoch, memory_order_acquire);
        if (atomic_load_explicit(&pw->shutdown, memory_order_acquire) != 0u) {
            rc = Q4_PREWAKE_SHUTDOWN;
            break;
        }
        if (cur != seen_epoch) {
            rc = Q4_PREWAKE_WOKEN;
            break;
        }
        struct timespec rel;
        const struct timespec *rel_ptr = NULL;
        if (deadline_ns > 0ULL) {
            uint64_t now = q4_prewake_mono_ns_();
            if (now >= deadline_ns) {
                rc = Q4_PREWAKE_TIMEOUT;
                break;
            }
            uint64_t rem_ns = deadline_ns - now;
            rel.tv_sec  = (time_t)(rem_ns / 1000000000ULL);
            rel.tv_nsec = (long)(rem_ns % 1000000000ULL);
            rel_ptr = &rel;
        }
        long fr = syscall(SYS_futex, (uint32_t *)&pw->epoch, FUTEX_WAIT_PRIVATE,
                          seen_epoch, rel_ptr, NULL, 0);
        if (fr == -1 && errno == ETIMEDOUT) {
            cur = atomic_load_explicit(&pw->epoch, memory_order_acquire);
            if (atomic_load_explicit(&pw->shutdown, memory_order_acquire) != 0u) {
                rc = Q4_PREWAKE_SHUTDOWN;
            } else if (cur != seen_epoch) {
                rc = Q4_PREWAKE_WOKEN;
            } else {
                rc = Q4_PREWAKE_TIMEOUT;
            }
            break;
        }
    }
    atomic_fetch_sub_explicit(&pw->waiters, 1u, memory_order_release);
    if (out_new_epoch) *out_new_epoch = cur;
    return rc;
#else
    pthread_mutex_lock(&pw->mu);
    atomic_fetch_add_explicit(&pw->waiters, 1u, memory_order_seq_cst);
    int rc = Q4_PREWAKE_WOKEN;
    for (;;) {
        cur = atomic_load_explicit(&pw->epoch, memory_order_acquire);
        if (atomic_load_explicit(&pw->shutdown, memory_order_acquire) != 0u) {
            rc = Q4_PREWAKE_SHUTDOWN;
            break;
        }
        if (cur != seen_epoch) {
            rc = Q4_PREWAKE_WOKEN;
            break;
        }
        if (deadline_ns > 0ULL) {
            struct timespec abs_ts;
            clock_gettime(CLOCK_REALTIME, &abs_ts);
            uint64_t now = q4_prewake_mono_ns_();
            if (now >= deadline_ns) {
                rc = Q4_PREWAKE_TIMEOUT;
                break;
            }
            uint64_t rem_ns = deadline_ns - now;
            uint64_t nsec = (uint64_t)abs_ts.tv_nsec + rem_ns;
            abs_ts.tv_sec  += (time_t)(nsec / 1000000000ULL);
            abs_ts.tv_nsec  = (long)(nsec % 1000000000ULL);
            int cr = pthread_cond_timedwait(&pw->cv, &pw->mu, &abs_ts);
            if (cr == ETIMEDOUT) {
                cur = atomic_load_explicit(&pw->epoch, memory_order_acquire);
                rc = (cur != seen_epoch) ? Q4_PREWAKE_WOKEN : Q4_PREWAKE_TIMEOUT;
                break;
            }
        } else {
            pthread_cond_wait(&pw->cv, &pw->mu);
        }
    }
    atomic_fetch_sub_explicit(&pw->waiters, 1u, memory_order_release);
    pthread_mutex_unlock(&pw->mu);
    if (out_new_epoch) *out_new_epoch = cur;
    return rc;
#endif
}

static inline void q4_prewake_get_stats(const q4_prewake_t *pw, q4_prewake_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!pw) return;
    out->signals       = atomic_load_explicit(&pw->stat_signals, memory_order_relaxed);
    out->kernel_wakes  = atomic_load_explicit(&pw->stat_kernel_wakes, memory_order_relaxed);
    out->fast_skips    = atomic_load_explicit(&pw->stat_fast_skips, memory_order_relaxed);
    out->waits         = atomic_load_explicit(&pw->stat_waits, memory_order_relaxed);
    out->current_epoch = atomic_load_explicit(&pw->epoch, memory_order_acquire);
    out->uses_futex    = (Q4_PREWAKE_USE_FUTEX != 0);
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_PREWAKE_H */
