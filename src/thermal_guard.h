/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * thermal_guard.h - Cancel-aware NDK AThermalManager guard (dlopen-only),
 *                   RAM-tiered ZRAM-safe watermarks, exact .q4rm dense probe,
 *                   non-Prime worker pinning, and KMP_BLOCKTIME=0 runtime init.
 *
 * Clean-room C11 module with 0 extra DT_NEEDED dependencies:
 *   - Dynamically resolves AThermal_acquireManager / AThermal_getCurrentThermalStatus /
 *     AThermal_releaseManager via dlopen("libandroid.so", RTLD_LAZY) + dlsym().
 *   - 0 ms overhead below SEVERE (status < 3); cancel-interruptible cooldown
 *     (<= 5 ms wakeup latency) at >= SEVERE.
 *   - RAM-tiered /proc/meminfo MemAvailable hysteresis watermarks preventing ZRAM storms.
 *   - Exact .q4rm header + tensor directory dense-byte probe (no file-size heuristics).
 *   - Heterogeneous SoC non-Prime CPU pinning + nice(+4) for background I/O workers.
 */
#ifndef Q4_THERMAL_GUARD_H
#define Q4_THERMAL_GUARD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical Android NDK AThermalStatus enum values */
#define Q4_THERMAL_NONE       0
#define Q4_THERMAL_LIGHT      1
#define Q4_THERMAL_MODERATE   2
#define Q4_THERMAL_SEVERE     3
#define Q4_THERMAL_CRITICAL   4
#define Q4_THERMAL_EMERGENCY  5
#define Q4_THERMAL_SHUTDOWN   6

#define Q4_THERMAL_POLL_SLICE_MS        5u
#define Q4_THERMAL_DEFAULT_POLL_MS    250u
#define Q4_THERMAL_SEVERE_COOLDOWN_MS  50u
#define Q4_THERMAL_CRIT_COOLDOWN_MS   200u
#define Q4_THERMAL_EMERG_COOLDOWN_MS  500u

typedef enum q4_thermal_wait_rc {
    Q4_THERMAL_OK        = 0, /* Below SEVERE (0 ms) or cooldown completed cleanly */
    Q4_THERMAL_COOLED    = 1, /* Slept full cooldown window cleanly */
    Q4_THERMAL_CANCELLED = 2  /* Cooldown interrupted immediately by cancel flag/cb */
} q4_thermal_wait_rc_t;

typedef bool (*q4_thermal_cancel_cb_t)(void *user);

typedef struct q4_thermal_guard q4_thermal_guard_t;

typedef struct q4_thermal_guard_stats {
    bool     ndk_loaded;        /* true iff libandroid.so AThermal_* symbols resolved */
    int32_t  last_status;       /* Last observed AThermalStatus (0..6) */
    uint64_t checks;            /* Total check_and_cooldown calls */
    uint64_t cooldown_events;   /* Number of >= SEVERE cooldown sleeps entered */
    uint64_t cancel_breaks;     /* Number of cooldowns interrupted by cancellation */
    uint64_t total_sleep_ms;    /* Cumulative cooldown milliseconds slept */
} q4_thermal_guard_stats_t;

q4_thermal_guard_t *q4_thermal_guard_create(void);
void                q4_thermal_guard_destroy(q4_thermal_guard_t *g);

/* Configure poll cache interval and cooldown durations (ms). 0 keeps default for cooldowns. */
void q4_thermal_guard_configure(q4_thermal_guard_t *g,
                                uint32_t poll_interval_ms,
                                uint32_t severe_ms,
                                uint32_t critical_ms,
                                uint32_t emergency_ms);

/* Mock/override status for deterministic testing (-1 restores real dlopen NDK polling). */
void q4_thermal_guard_set_mock_status(q4_thermal_guard_t *g, int32_t mock_status);

/* Query current thermal status (cached within poll_interval_ms; <20 ns fast path). */
int32_t q4_thermal_guard_status(q4_thermal_guard_t *g);

/* Check thermal state; returns Q4_THERMAL_OK immediately (0 ms) if status < SEVERE.
 * If status >= SEVERE, sleeps in <=5 ms cancel-interruptible slices checking cancel_flag
 * and cancel_cb; returns Q4_THERMAL_CANCELLED immediately upon abort/peer-disconnect. */
q4_thermal_wait_rc_t q4_thermal_guard_check_and_cooldown(q4_thermal_guard_t *g,
                                                         const _Atomic bool *cancel_flag,
                                                         q4_thermal_cancel_cb_t cancel_cb,
                                                         void *cancel_user,
                                                         uint32_t *out_slept_ms);

void q4_thermal_guard_get_stats(const q4_thermal_guard_t *g,
                                q4_thermal_guard_stats_t *out);

/* ============================================================================
 * RAM-Tiered ZRAM-Safe Hysteresis Watermarks (/proc/meminfo MemAvailable)
 * ============================================================================ */
#define Q4_MEM_TIER_16GB_MIN_MB        14500.0 /* 16 GB phones report ~14.8-15.6 GiB MemTotal */
#define Q4_MEM_WM_16GB_LOW_MB           1200.0
#define Q4_MEM_WM_16GB_HIGH_MB          1800.0
#define Q4_MEM_WM_12GB_LOW_MB            950.0
#define Q4_MEM_WM_12GB_HIGH_MB          1450.0
#define Q4_MEM_WM_STREAM_KV_LOW_MB      1600.0
#define Q4_MEM_WM_STREAM_KV_HIGH_MB     2400.0

typedef struct q4_mem_watermarks {
    double low_mb;          /* Enter pressure / trim below this MemAvailable */
    double high_mb;         /* Exit pressure / resume caching at or above this MemAvailable */
    bool   is_16gb_plus;    /* True if MemTotal >= 14500 MiB */
    bool   streaming_kv;    /* True if streaming 128K KV floor applied */
} q4_mem_watermarks_t;

void q4_mem_watermarks_for_tier(double mem_total_mb,
                                bool streaming_kv,
                                q4_mem_watermarks_t *out);

bool q4_mem_watermark_eval(double mem_avail_mb,
                           const q4_mem_watermarks_t *wm,
                           bool prev_under_pressure);

/* ============================================================================
 * Exact .q4rm Header + Tensor Directory Dense-Byte Probe (0 heuristics!)
 * ============================================================================ */
typedef struct q4_rm_dense_probe {
    uint64_t exact_resident_dense_bytes; /* Sum of resident dense trunk + lm_head (+ MTP dense) bytes */
    uint64_t trunk_dense_bytes;          /* Resident trunk dense tensors (excl. lm_head/embd/MTP) */
    uint64_t lm_head_bytes;              /* output.weight bytes */
    uint64_t mtp_dense_bytes;            /* blk.40 MTP dense bytes */
    uint64_t odirect_stream_bytes;       /* O_DIRECT streamed tensors (e.g. token_embd -> 0 RAM) */
    uint64_t hdr_dense_data_bytes;       /* Header dense_data_bytes field */
    uint64_t hdr_expert_data_bytes;      /* Header expert_data_bytes field (paged T1/T2/UFS) */
    uint64_t file_total_bytes;           /* Actual file size on disk (for audit comparison only) */
    uint32_t n_resident_tensors;         /* Count of resident dense descriptors summed */
    uint32_t n_streamed_tensors;         /* Count of O_DIRECT streamed descriptors excluded */
    bool     used_tensor_dir;            /* true if summed directly from q4_tensor_desc_t[] */
} q4_rm_dense_probe_t;

/* Reads canonical .q4rm header + tensor directory to compute exact resident dense bytes.
 * Returns 0 on success, -1 on I/O or invalid magic/header. Never uses file-size heuristics! */
int q4_rm_probe_exact_dense_bytes(const char *q4rm_path, q4_rm_dense_probe_t *out);

/* ============================================================================
 * Non-Prime & cpu0-IRQ-Safe Worker Pinning + nice(+4) + KMP_BLOCKTIME=0 Init
 * ============================================================================ */

/* Pure helper: given max_freq_khz[0..n_cpus-1], returns bitmask of non-Prime cores
 * (excluding highest-frequency Prime cores when heterogeneous) AND excludes cpu0
 * (Linux IRQ core) whenever n_cpus >= 4 and >= 2 eligible cores remain. */
uint64_t q4_cpu_build_non_prime_mask(const uint64_t *max_freq_khz, uint32_t n_cpus);

/* Pure helper (#1519): returns IRQ-safe compute bitmask keeping Prime cores eligible
 * while strictly avoiding cpu0 whenever n_cpus >= 4 (graceful fallback on n_cpus < 4). */
uint64_t q4_cpu_build_irq_safe_mask(uint32_t n_cpus);

/* Detects online CPU max frequencies from /sys/devices/system/cpu and returns cached mask. */
uint64_t q4_cpu_detect_non_prime_mask(uint32_t *out_n_cpus);

/* Pins calling thread to non-Prime + cpu0-avoiding cores (when n_cpus >= 4) and sets
 * nice(+4) when is_io_worker is true so background I/O/prefetch avoids UI jank & cpu0 IRQs.
 * Returns 0 on success/no-op, -1 only on unexpected error. */
int q4_thread_pin_non_prime(bool is_io_worker);

/* Pins hot compute/sampler/streamer calling thread off cpu0 when n_cpus >= 4 while keeping
 * all other online cores (including Prime cores) eligible. Graceful no-op on n_cpus < 4. */
int q4_thread_pin_avoid_cpu0(void);

/* Idempotent runtime environment setup: sets KMP_BLOCKTIME=0 (if unset) so OpenMP/libomp
 * threads do not spin-wait on big/Prime cores between decode steps. */
void q4_runtime_init_env(void);

#ifdef __cplusplus
}
#endif

#endif /* Q4_THERMAL_GUARD_H */
