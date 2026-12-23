/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * thermal_guard.c - Cancel-aware NDK AThermalManager guard (dlopen-only),
 *                   RAM-tiered ZRAM watermarks, exact .q4rm dense probe,
 *                   non-Prime worker pinning, and KMP_BLOCKTIME=0 init.
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "thermal_guard.h"
#include "q4_runtime.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef void *(*pfn_athermal_acquire_t)(void);
typedef int32_t (*pfn_athermal_get_status_t)(void *mgr);
typedef void (*pfn_athermal_release_t)(void *mgr);

struct q4_thermal_guard {
    void                      *dl_handle;
    void                      *mgr;
    pfn_athermal_acquire_t     fn_acquire;
    pfn_athermal_get_status_t  fn_get_status;
    pfn_athermal_release_t     fn_release;
    bool                       ndk_loaded;

    uint32_t                   poll_interval_ms;
    uint32_t                   severe_ms;
    uint32_t                   critical_ms;
    uint32_t                   emergency_ms;

    _Atomic int32_t            mock_status;       /* -1 = disabled */
    _Atomic int32_t            cached_status;
    _Atomic uint64_t           last_poll_ns;
    _Atomic uint64_t           stat_checks;
    _Atomic uint64_t           stat_cooldowns;
    _Atomic uint64_t           stat_cancels;
    _Atomic uint64_t           stat_sleep_ms;
};

static void tg_sleep_ms(uint32_t ms) {
    if (ms == 0u) return;
    struct timespec req;
    req.tv_sec  = (time_t)(ms / 1000u);
    req.tv_nsec = (long)((ms % 1000u) * 1000000u);
    while (nanosleep(&req, &req) == -1 && errno == EINTR) {
        /* resume remaining slice */
    }
}

q4_thermal_guard_t *q4_thermal_guard_create(void) {
    q4_thermal_guard_t *g = (q4_thermal_guard_t *)calloc(1u, sizeof(*g));
    if (!g) return NULL;

    g->poll_interval_ms = Q4_THERMAL_DEFAULT_POLL_MS;
    g->severe_ms        = Q4_THERMAL_SEVERE_COOLDOWN_MS;
    g->critical_ms      = Q4_THERMAL_CRIT_COOLDOWN_MS;
    g->emergency_ms     = Q4_THERMAL_EMERG_COOLDOWN_MS;

    atomic_init(&g->mock_status, -1);
    atomic_init(&g->cached_status, Q4_THERMAL_NONE);
    atomic_init(&g->last_poll_ns, 0ULL);
    atomic_init(&g->stat_checks, 0ULL);
    atomic_init(&g->stat_cooldowns, 0ULL);
    atomic_init(&g->stat_cancels, 0ULL);
    atomic_init(&g->stat_sleep_ms, 0ULL);

    /* Strictly runtime dlopen("libandroid.so") -> ZERO extra DT_NEEDED on any binary! */
    void *h = dlopen("libandroid.so", RTLD_LAZY | RTLD_LOCAL);
    if (h) {
        pfn_athermal_acquire_t    fa = (pfn_athermal_acquire_t)dlsym(h, "AThermal_acquireManager");
        pfn_athermal_get_status_t fg = (pfn_athermal_get_status_t)dlsym(h, "AThermal_getCurrentThermalStatus");
        pfn_athermal_release_t    fr = (pfn_athermal_release_t)dlsym(h, "AThermal_releaseManager");
        if (fa && fg && fr) {
            void *mgr = fa();
            if (mgr) {
                g->dl_handle     = h;
                g->mgr           = mgr;
                g->fn_acquire    = fa;
                g->fn_get_status = fg;
                g->fn_release    = fr;
                g->ndk_loaded    = true;
                return g;
            }
        }
        dlclose(h);
    }
    return g;
}

void q4_thermal_guard_destroy(q4_thermal_guard_t *g) {
    if (!g) return;
    if (g->mgr && g->fn_release) {
        g->fn_release(g->mgr);
    }
    if (g->dl_handle) {
        dlclose(g->dl_handle);
    }
    free(g);
}

void q4_thermal_guard_configure(q4_thermal_guard_t *g,
                                uint32_t poll_interval_ms,
                                uint32_t severe_ms,
                                uint32_t critical_ms,
                                uint32_t emergency_ms) {
    if (!g) return;
    g->poll_interval_ms = poll_interval_ms;
    if (severe_ms > 0u)    g->severe_ms    = severe_ms;
    if (critical_ms > 0u)  g->critical_ms  = critical_ms;
    if (emergency_ms > 0u) g->emergency_ms = emergency_ms;
}

void q4_thermal_guard_set_mock_status(q4_thermal_guard_t *g, int32_t mock_status) {
    if (!g) return;
    atomic_store_explicit(&g->mock_status, mock_status, memory_order_release);
    if (mock_status >= 0) {
        atomic_store_explicit(&g->cached_status, mock_status, memory_order_release);
    }
}

int32_t q4_thermal_guard_status(q4_thermal_guard_t *g) {
    if (!g) return Q4_THERMAL_NONE;
    int32_t mock = atomic_load_explicit(&g->mock_status, memory_order_acquire);
    if (mock >= 0) {
        atomic_store_explicit(&g->cached_status, mock, memory_order_relaxed);
        return mock;
    }
    if (!g->ndk_loaded || !g->mgr || !g->fn_get_status) {
        return Q4_THERMAL_NONE;
    }

    uint64_t now = q4_now_ns();
    uint64_t prev = atomic_load_explicit(&g->last_poll_ns, memory_order_relaxed);
    uint64_t interval_ns = (uint64_t)g->poll_interval_ms * 1000000ULL;
    if (prev != 0ULL && interval_ns > 0ULL && (now - prev) < interval_ns) {
        return atomic_load_explicit(&g->cached_status, memory_order_relaxed);
    }

    int32_t st = g->fn_get_status(g->mgr);
    if (st < Q4_THERMAL_NONE) st = Q4_THERMAL_NONE;
    atomic_store_explicit(&g->cached_status, st, memory_order_release);
    atomic_store_explicit(&g->last_poll_ns, now, memory_order_relaxed);
    return st;
}

static inline bool tg_is_cancelled(const _Atomic bool *cancel_flag,
                                   q4_thermal_cancel_cb_t cancel_cb,
                                   void *cancel_user) {
    if (cancel_flag && atomic_load_explicit(cancel_flag, memory_order_acquire)) return true;
    if (cancel_cb && cancel_cb(cancel_user)) return true;
    return false;
}

q4_thermal_wait_rc_t q4_thermal_guard_check_and_cooldown(q4_thermal_guard_t *g,
                                                         const _Atomic bool *cancel_flag,
                                                         q4_thermal_cancel_cb_t cancel_cb,
                                                         void *cancel_user,
                                                         uint32_t *out_slept_ms) {
    if (out_slept_ms) *out_slept_ms = 0u;
    if (!g) return Q4_THERMAL_OK;
    atomic_fetch_add_explicit(&g->stat_checks, 1ULL, memory_order_relaxed);

    int32_t st = q4_thermal_guard_status(g);
    /* Zero overhead below SEVERE (0 ms sleep, fast return!) */
    if (st < Q4_THERMAL_SEVERE) {
        return Q4_THERMAL_OK;
    }

    uint32_t target_ms = g->severe_ms;
    if (st >= Q4_THERMAL_EMERGENCY) target_ms = g->emergency_ms;
    else if (st >= Q4_THERMAL_CRITICAL) target_ms = g->critical_ms;

    atomic_fetch_add_explicit(&g->stat_cooldowns, 1ULL, memory_order_relaxed);

    uint64_t t0_ns = q4_now_ns();
    uint32_t rem_ms = target_ms;
    while (rem_ms > 0u) {
        if (tg_is_cancelled(cancel_flag, cancel_cb, cancel_user)) {
            uint32_t elapsed = (uint32_t)((q4_now_ns() - t0_ns) / 1000000ULL);
            atomic_fetch_add_explicit(&g->stat_cancels, 1ULL, memory_order_relaxed);
            atomic_fetch_add_explicit(&g->stat_sleep_ms, (uint64_t)elapsed, memory_order_relaxed);
            if (out_slept_ms) *out_slept_ms = elapsed;
            return Q4_THERMAL_CANCELLED;
        }
        uint32_t slice = (rem_ms > Q4_THERMAL_POLL_SLICE_MS) ? Q4_THERMAL_POLL_SLICE_MS : rem_ms;
        tg_sleep_ms(slice);
        rem_ms -= slice;
    }

    if (tg_is_cancelled(cancel_flag, cancel_cb, cancel_user)) {
        uint32_t elapsed = (uint32_t)((q4_now_ns() - t0_ns) / 1000000ULL);
        atomic_fetch_add_explicit(&g->stat_cancels, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&g->stat_sleep_ms, (uint64_t)elapsed, memory_order_relaxed);
        if (out_slept_ms) *out_slept_ms = elapsed;
        return Q4_THERMAL_CANCELLED;
    }

    uint32_t elapsed = (uint32_t)((q4_now_ns() - t0_ns) / 1000000ULL);
    atomic_fetch_add_explicit(&g->stat_sleep_ms, (uint64_t)elapsed, memory_order_relaxed);
    if (out_slept_ms) *out_slept_ms = elapsed;
    return Q4_THERMAL_COOLED;
}

void q4_thermal_guard_get_stats(const q4_thermal_guard_t *g,
                                q4_thermal_guard_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!g) return;
    out->ndk_loaded      = g->ndk_loaded;
    out->last_status     = atomic_load_explicit(&g->cached_status, memory_order_acquire);
    out->checks          = atomic_load_explicit(&g->stat_checks, memory_order_relaxed);
    out->cooldown_events = atomic_load_explicit(&g->stat_cooldowns, memory_order_relaxed);
    out->cancel_breaks   = atomic_load_explicit(&g->stat_cancels, memory_order_relaxed);
    out->total_sleep_ms  = atomic_load_explicit(&g->stat_sleep_ms, memory_order_relaxed);
}

/* ============================================================================
 * RAM-Tiered ZRAM-Safe Hysteresis Watermarks
 * ============================================================================ */
void q4_mem_watermarks_for_tier(double mem_total_mb,
                                bool streaming_kv,
                                q4_mem_watermarks_t *out) {
    if (!out) return;
    const bool is_16g = (mem_total_mb >= Q4_MEM_TIER_16GB_MIN_MB);
    double low  = is_16g ? Q4_MEM_WM_16GB_LOW_MB  : Q4_MEM_WM_12GB_LOW_MB;
    double high = is_16g ? Q4_MEM_WM_16GB_HIGH_MB : Q4_MEM_WM_12GB_HIGH_MB;
    if (streaming_kv) {
        if (low  < Q4_MEM_WM_STREAM_KV_LOW_MB)  low  = Q4_MEM_WM_STREAM_KV_LOW_MB;
        if (high < Q4_MEM_WM_STREAM_KV_HIGH_MB) high = Q4_MEM_WM_STREAM_KV_HIGH_MB;
    }
    out->low_mb       = low;
    out->high_mb      = high;
    out->is_16gb_plus = is_16g;
    out->streaming_kv = streaming_kv;
}

bool q4_mem_watermark_eval(double mem_avail_mb,
                           const q4_mem_watermarks_t *wm,
                           bool prev_under_pressure) {
    /* Negative or non-finite values indicate an unreadable/unknown reading;
     * 0.0 MiB is a valid critical low-memory reading and MUST trigger pressure. */
    if (!wm || !isfinite(mem_avail_mb) || mem_avail_mb < 0.0) return prev_under_pressure;
    if (!prev_under_pressure) {
        return mem_avail_mb < wm->low_mb;
    }
    return mem_avail_mb < wm->high_mb;
}

/* ============================================================================
 * Exact .q4rm Header + Tensor Directory Dense-Byte Probe
 * ============================================================================ */
int q4_rm_probe_exact_dense_bytes(const char *q4rm_path, q4_rm_dense_probe_t *out) {
    if (!q4rm_path || !q4rm_path[0] || !out) return -1;
    memset(out, 0, sizeof(*out));

    int fd = open(q4rm_path, O_RDONLY);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(q4_rm_header_t)) {
        close(fd);
        return -1;
    }
    out->file_total_bytes = (uint64_t)st.st_size;

    q4_rm_header_t hdr;
    ssize_t nr = pread(fd, &hdr, sizeof(hdr), 0);
    if (nr != (ssize_t)sizeof(hdr) ||
        hdr.magic != Q4_MAGIC_RM ||
        hdr.version != Q4_FORMAT_VERSION ||
        hdr.header_bytes != sizeof(q4_rm_header_t)) {
        close(fd);
        return -1;
    }

    out->hdr_dense_data_bytes  = hdr.dense_data_bytes;
    out->hdr_expert_data_bytes = hdr.expert_data_bytes;

    if (hdr.tensor_count > 0ULL && hdr.tensor_count <= 65536ULL) {
        const uint64_t dir_bytes = hdr.tensor_count * (uint64_t)sizeof(q4_tensor_desc_t);
        if (hdr.tensor_dir_off <= out->file_total_bytes &&
            dir_bytes <= out->file_total_bytes - hdr.tensor_dir_off) {
            q4_tensor_desc_t *tds = (q4_tensor_desc_t *)malloc((size_t)dir_bytes);
            if (!tds) {
                (void)q4_fadvise_dontneed(fd, 0, 0);
                close(fd);
                return -1;
            }
            size_t got = 0u;
            bool ok = true;
            while (got < (size_t)dir_bytes) {
                ssize_t r = pread(fd, (uint8_t *)tds + got, (size_t)dir_bytes - got,
                                  (off_t)(hdr.tensor_dir_off + (uint64_t)got));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    break;
                }
                if (r == 0) { ok = false; break; }
                got += (size_t)r;
            }
            if (!ok) {
                free(tds);
                (void)q4_fadvise_dontneed(fd, 0, 0);
                close(fd);
                return -1;
            }

            uint64_t trunk_b = 0ULL, lm_b = 0ULL, mtp_b = 0ULL, stream_b = 0ULL;
            uint32_t n_res = 0u, n_str = 0u;
            for (uint64_t i = 0ULL; i < hdr.tensor_count; i++) {
                const q4_tensor_desc_t *td = &tds[i];
                const bool is_stream = ((td->flags & Q4_TFLAG_ODIRECT_STREAM) != 0u) ||
                                       (td->tensor_id == Q4_TID_TOKEN_EMBD) ||
                                       (td->region_hint == Q4_MHINT_EMBD_ODIRECT);
                if (is_stream) {
                    stream_b += td->byte_size;
                    n_str++;
                    continue;
                }
                n_res++;
                if (td->tensor_id == Q4_TID_OUTPUT_LM_HEAD ||
                    td->region_hint == Q4_MHINT_LM_HEAD) {
                    lm_b += td->byte_size;
                } else if (td->layer_id == Q4_MTP_LAYER_ID ||
                           td->region_hint == Q4_MHINT_MTP_DENSE) {
                    mtp_b += td->byte_size;
                } else {
                    trunk_b += td->byte_size;
                }
            }
            free(tds);

            out->trunk_dense_bytes          = trunk_b;
            out->lm_head_bytes              = lm_b;
            out->mtp_dense_bytes            = mtp_b;
            out->odirect_stream_bytes       = stream_b;
            out->exact_resident_dense_bytes = trunk_b + lm_b + mtp_b;
            out->n_resident_tensors         = n_res;
            out->n_streamed_tensors         = n_str;
            out->used_tensor_dir            = true;
        }
    }

    if (!out->used_tensor_dir) {
        /* Fallback ONLY when tensor_count == 0 (synthetic minimal header): use header fields,
         * NEVER total file size! */
        out->trunk_dense_bytes          = hdr.dense_data_bytes;
        out->lm_head_bytes              = hdr.lm_head_data_bytes;
        out->mtp_dense_bytes            = hdr.mtp_data_bytes;
        out->odirect_stream_bytes       = hdr.embd_data_bytes;
        out->exact_resident_dense_bytes = hdr.dense_data_bytes + hdr.lm_head_data_bytes + hdr.mtp_data_bytes;
    }

    (void)q4_fadvise_dontneed(fd, 0, 0);
    close(fd);
    return 0;
}

/* ============================================================================
 * Non-Prime & cpu0-IRQ-Safe Worker Pinning + nice(+4) + KMP_BLOCKTIME=0 Init
 * ============================================================================ */
static uint32_t popcount_u64(uint64_t x) {
    uint32_t c = 0u;
    while (x != 0ULL) {
        x &= (x - 1ULL);
        c++;
    }
    return c;
}

uint64_t q4_cpu_build_irq_safe_mask(uint32_t n_cpus) {
    if (n_cpus == 0u) return 0ULL;
    if (n_cpus > 64u) n_cpus = 64u;
    uint64_t full_mask = (n_cpus == 64u) ? UINT64_MAX : ((1ULL << n_cpus) - 1ULL);
    /* #1519: Avoid Linux IRQ core cpu0 whenever n_cpus >= 4; graceful fallback on small hosts */
    if (n_cpus >= 4u) {
        return full_mask & ~1ULL;
    }
    return full_mask;
}

uint64_t q4_cpu_build_non_prime_mask(const uint64_t *max_freq_khz, uint32_t n_cpus) {
    if (!max_freq_khz || n_cpus == 0u) return 0ULL;
    if (n_cpus > 64u) n_cpus = 64u;

    uint64_t full_mask = (n_cpus == 64u) ? UINT64_MAX : ((1ULL << n_cpus) - 1ULL);
    if (n_cpus <= 2u) return full_mask;

    uint64_t max_f = 0ULL;
    uint64_t min_f = UINT64_MAX;
    uint32_t valid = 0u;
    for (uint32_t i = 0u; i < n_cpus; i++) {
        if (max_freq_khz[i] > 0ULL) {
            if (max_freq_khz[i] > max_f) max_f = max_freq_khz[i];
            if (max_freq_khz[i] < min_f) min_f = max_freq_khz[i];
            valid++;
        }
    }

    uint64_t mask = full_mask;
    if (valid >= 3u && max_f > 0ULL && max_f != min_f) {
        uint64_t non_prime = 0ULL;
        uint32_t np_count  = 0u;
        for (uint32_t i = 0u; i < n_cpus; i++) {
            if (max_freq_khz[i] > 0ULL && max_freq_khz[i] < max_f) {
                non_prime |= (1ULL << i);
                np_count++;
            }
        }
        if (np_count >= 2u) mask = non_prime;
    }

    /* #1519: Strictly avoid Linux IRQ core cpu0 when n_cpus >= 4 and >= 2 cores remain */
    if (n_cpus >= 4u && (mask & 1ULL) != 0ULL && popcount_u64(mask & ~1ULL) >= 2u) {
        mask &= ~1ULL;
    }
    return mask;
}

static pthread_once_t g_np_mask_once = PTHREAD_ONCE_INIT;
static uint64_t       g_np_mask      = 0ULL;
static uint32_t       g_np_ncpus     = 0u;

static void detect_non_prime_once(void) {
    long n_on = sysconf(_SC_NPROCESSORS_CONF);
    if (n_on <= 0L) n_on = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_on <= 0L) n_on = 1L;
    if (n_on > 64L) n_on = 64L;
    g_np_ncpus = (uint32_t)n_on;

    uint64_t freqs[64];
    memset(freqs, 0, sizeof(freqs));
    for (uint32_t i = 0u; i < g_np_ncpus; i++) {
        char path[96];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", i);
        FILE *f = fopen(path, "r");
        if (f) {
            unsigned long long khz = 0ULL;
            if (fscanf(f, "%llu", &khz) == 1) freqs[i] = (uint64_t)khz;
            fclose(f);
        }
    }
    g_np_mask = q4_cpu_build_non_prime_mask(freqs, g_np_ncpus);
}

uint64_t q4_cpu_detect_non_prime_mask(uint32_t *out_n_cpus) {
    pthread_once(&g_np_mask_once, detect_non_prime_once);
    if (out_n_cpus) *out_n_cpus = g_np_ncpus;
    return g_np_mask;
}

int q4_thread_pin_non_prime(bool is_io_worker) {
    uint32_t ncpus = 0u;
    uint64_t mask = q4_cpu_detect_non_prime_mask(&ncpus);
    uint64_t full = (ncpus >= 64u) ? UINT64_MAX : ((ncpus > 0u) ? ((1ULL << ncpus) - 1ULL) : 0ULL);

#if defined(__linux__) || defined(__ANDROID__)
    if (mask != 0ULL && mask != full) {
        cpu_set_t cur, cs;
        bool has_cur = (sched_getaffinity(0, sizeof(cur), &cur) == 0);
        CPU_ZERO(&cs);
        for (uint32_t i = 0u; i < ncpus && i < (uint32_t)CPU_SETSIZE; i++) {
            if ((mask & (1ULL << i)) != 0ULL && (!has_cur || CPU_ISSET((int)i, &cur))) {
                CPU_SET((int)i, &cs);
            }
        }
        if (CPU_COUNT(&cs) > 0) {
            (void)sched_setaffinity(0, sizeof(cs), &cs);
        }
    }
    if (is_io_worker) {
        (void)setpriority(PRIO_PROCESS, 0, 4);
    }
#else
    (void)mask;
    (void)full;
    (void)is_io_worker;
#endif
    return 0;
}

int q4_thread_pin_avoid_cpu0(void) {
#if defined(__linux__) || defined(__ANDROID__)
    uint32_t ncpus = 0u;
    (void)q4_cpu_detect_non_prime_mask(&ncpus);
    if (ncpus < 4u) return 0;
    cpu_set_t cur;
    if (sched_getaffinity(0, sizeof(cur), &cur) != 0) return 0;
    if (CPU_ISSET(0, &cur) && CPU_COUNT(&cur) >= 2) {
        CPU_CLR(0, &cur);
        (void)sched_setaffinity(0, sizeof(cur), &cur);
    }
#endif
    return 0;
}

static pthread_once_t g_env_init_once = PTHREAD_ONCE_INIT;

static void runtime_init_env_once(void) {
    /* Prevent OpenMP / libomp worker pools from busy-spinning on big/Prime cores */
    (void)setenv("KMP_BLOCKTIME", "0", 0);
}

void q4_runtime_init_env(void) {
    pthread_once(&g_env_init_once, runtime_init_env_once);
}
