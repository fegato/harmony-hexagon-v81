/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_8gb_stream.h - Harmony V7 8 GB RAM UFS Streaming, Adaptive-K DFlash2,
 *                   Clustered preadv Run-Merger, Non-Spinning Atomic Demand
 *                   Priority Gate (NG-PERF-DEKKER-VIS compliant), 48 KiB L0
 *                   Token-ID LUT, Progressive Boot Window, and Arabic-Pinned
 *                   64K FR-Spec Hot lm_head Invariant Helpers.
 *
 * Clean, zero-allocation hot-path ISO C11 module designed for 8 GB / 12 GB
 * UFS-streaming mobile deployments while preserving 100% unchanged K=8
 * flagship behavior on 16 GB full-resident runs.
 */
#ifndef Q4_8GB_STREAM_H
#define Q4_8GB_STREAM_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <atomic>
#define Q4_8GB_ATOMIC_U32 std::atomic<uint32_t>
#define Q4_8GB_ATOMIC_U64 std::atomic<uint64_t>
#define Q4_8GB_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#define Q4_8GB_ALIGNAS(n) alignas(n)
extern "C" {
#else
#include <stdatomic.h>
#define Q4_8GB_ATOMIC_U32 _Atomic uint32_t
#define Q4_8GB_ATOMIC_U64 _Atomic uint64_t
#define Q4_8GB_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#define Q4_8GB_ALIGNAS(n) _Alignas(n)
#endif

/* Forward declarations to avoid header coupling */
struct q4_frspec_vocab;
struct q4_tokenizer;

/* =========================================================================
 * 1. AL-Gated Adaptive K in {8, 4, 2, 1} DFlash2 UFS-Spill Controller
 *
 * Physics (Qwen4-35B-A3B 256-expert top-8 MoE on 8 GB UFS 3.1/4.x):
 *   - High AL (>= 4.0, e.g. Code/JSON/bilingual-tuned DFlash2): K=8 amortizes
 *     dense + hot-ring DDR and raises per-layer cold UFS queue depth -> net win.
 *   - Moderate AL (2.6..3.9): K=4 balances amortization vs cold fan-out.
 *   - Low AL (2.05..2.59, e.g. untuned Arabic AL=2.23): K=8 pulls ~5.0-7.3x
 *     unique cold experts per pass -> 2.3-2.5x UFS amplification cliff!
 *     Stepping down to K=2 or K=1 prevents -30%..-52% UFS regression.
 *   - Full-resident 16 GB runs (!ufs_spill_active): ALWAYS K=8 (100% untouched).
 * ========================================================================= */

#define Q4_8GB_STREAM_BUDGET_CEIL_MB     8192u  /* <= 8 GiB budget triggers low-RAM spill policy */
#define Q4_8GB_FLAGSHIP_RAM_MIN_MB      14500.0 /* >= 16 GB marketed phones (~14.5+ GiB MemTotal) */

/* Default hysteresis thresholds for K in {8, 4, 2, 1} */
#define Q4_8GB_AL_DOWN_K8_TO_K4          3.80   /* Step down K=8 -> K=4 below this EMA AL */
#define Q4_8GB_AL_UP_K4_TO_K8            4.20   /* Step up   K=4 -> K=8 at/above this EMA AL */
#define Q4_8GB_AL_DOWN_K4_TO_K2          2.55   /* Step down K=4 -> K=2 below this EMA AL */
#define Q4_8GB_AL_UP_K2_TO_K4            2.95   /* Step up   K=2 -> K=4 at/above this EMA AL */
#define Q4_8GB_AL_DOWN_K2_TO_K1          2.05   /* Step down K=2 -> K=1 at/below this EMA AL */
#define Q4_8GB_AL_UP_K1_TO_K2            2.35   /* Step up   K=1 -> K=2 at/above this EMA AL */

#define Q4_8GB_UFS_AMP_CLIFF_RATIO       1.15   /* UFS I/O amp > 1.15x K=1 forces step-down */
#define Q4_8GB_K4_HOLD_P_HAT_MIN         0.70   /* Hold K=4 under UFS miss when p_hat >= 0.70 (high-AL Code) */
#define Q4_8GB_K4_HOLD_AL_MIN            2.80   /* Hold K=4 under UFS miss when EMA AL >= 2.80 */
#define Q4_8GB_ADAPT_EMA_ALPHA           0.35
#define Q4_8GB_ADAPT_HYST_STREAK         2u     /* Consecutive steps required before rung change */
#define Q4_8GB_ADAPT_REPROBE_PERIOD     16u     /* K=1 AR steps between gentle K=2 re-probes */

typedef struct q4_8gb_adapt_k_cfg {
    uint32_t ram_budget_mb;       /* Explicit --ram-budget-mb (0 = auto) */
    double   mem_total_mb;        /* Host /proc/meminfo MemTotal MiB (0 = unknown) */
    bool     has_expert_spill;    /* True iff expert cache cannot hold 100% of experts in RAM */
    bool     full_resident;       /* True iff 100% experts pinned in RAM (16 GB flagship lock) */
    bool     force_ufs_spill;     /* Explicit override for deterministic testing / policy */
    double   temp_corr;           /* Consecutive-token cold-expert temporal correlation [0..0.5], def 0.25 */
    uint32_t hyst_streak;         /* Consecutive steps before switching rung (0 -> default 2) */
    uint32_t reprobe_period;      /* K=1 steps before emitting a K=2 re-probe (0 -> default 16) */
} q4_8gb_adapt_k_cfg_t;

typedef struct q4_8gb_adapt_k {
    bool     ufs_spill_active;    /* False on 16 GB full-resident -> always returns K=8 */
    uint32_t current_k;           /* Active rung in {8, 4, 2, 1} */
    uint32_t hyst_streak;
    uint32_t reprobe_period;
    double   temp_corr;

    /* Zero-allocation deterministic EMA state */
    double   ema_al;              /* Rolling effective acceptance length [1.0 .. 8.0] */
    double   ema_acc;             /* Unbiased truncated-geometric accepted EMA */
    double   ema_trials;          /* Unbiased truncated-geometric trial-count EMA */
    double   ema_miss_rate;       /* Rolling MoE cache miss rate [0.0 .. 1.0] */
    double   last_ufs_amp_ratio;  /* Last computed cold-UFS amplification ratio vs K=1 */
    bool     has_al_sample;
    bool     has_miss_sample;

    /* Hysteresis & re-probe counters */
    uint32_t down_streak;
    uint32_t up_streak;
    uint32_t ar_steps_since_probe;
    bool     pending_reprobe;

    /* Telemetry counters */
    uint64_t total_updates;
    uint64_t step_downs;
    uint64_t step_ups;
    uint64_t reprobes;
    uint64_t cycles_k8;
    uint64_t cycles_k4;
    uint64_t cycles_k2;
    uint64_t cycles_k1;
} q4_8gb_adapt_k_t;

void     q4_8gb_adapt_k_cfg_default(q4_8gb_adapt_k_cfg_t *cfg);
void     q4_8gb_adapt_k_init(q4_8gb_adapt_k_t *c, const q4_8gb_adapt_k_cfg_t *cfg);
void     q4_8gb_adapt_k_reset(q4_8gb_adapt_k_t *c);

/* Model cold-expert UFS amplification ratio = U_cold(K) / (AL * U_cold(1)).
 * Values <= 1.0 mean batch K saves UFS bytes/tok vs K=1; values > 1.15 indicate UFS cliff. */
double   q4_8gb_ufs_amp_ratio(uint32_t k, double al, double temp_corr);

/* Select current verify K in {8, 4, 2, 1} (returns 8 unconditionally when !ufs_spill_active). */
uint32_t q4_8gb_adapt_k_choose_k(const q4_8gb_adapt_k_t *c);

/* Clamp requested draft_n (= K - 1) to active adaptive ceiling; returns 0 when K == 1.
 * Pass cache_hit_pct in [0.0 .. 100.0] when live ecache lookups exist (0.0 == 100% UFS miss),
 * or cache_hit_pct < 0.0 (e.g. -1.0) when no cache telemetry is available. */
uint32_t q4_8gb_adapt_k_cap_draft_n(q4_8gb_adapt_k_t *c,
                                    double cache_hit_pct,
                                    uint32_t req_draft_n);

/* Update controller directly from measured Acceptance Length (AL >= 1.0) & cache_hit_pct
 * ([0.0 .. 100.0], or < 0.0 if telemetry unavailable). */
uint32_t q4_8gb_adapt_k_observe_al(q4_8gb_adapt_k_t *c,
                                   double observed_al,
                                   double cache_hit_pct);

/* Update controller from a live speculative verify step (actual_dn in 1..7, accepted <= actual_dn).
 * Pass cache_hit_pct in [0.0 .. 100.0], or < 0.0 if telemetry unavailable. */
uint32_t q4_8gb_adapt_k_observe_step(q4_8gb_adapt_k_t *c,
                                     uint32_t actual_dn,
                                     uint32_t accepted,
                                     double cache_hit_pct);

/* Record a K=1 pure-AR step so periodic K=2 re-probe can detect prompt-regime recovery.
 * Pass cache_hit_pct in [0.0 .. 100.0], or < 0.0 if telemetry unavailable. */
void     q4_8gb_adapt_k_observe_ar_step(q4_8gb_adapt_k_t *c, double cache_hit_pct);

/* =========================================================================
 * 2. Clustered preadv Contiguous Run-Merger (O_DIRECT 4 KiB Aligned)
 *
 * Coalesces adjacent cold-expert reads over 2 MiB clustered .q4rm layouts
 * into minimal scatter-gather preadv() syscalls, with automatic Android GKI
 * VM_PFNMAP EFAULT aligned bounce fallback (NG-ODIR-DMABUF).
 * ========================================================================= */

#define Q4_8GB_ODIRECT_ALIGN         4096u
#define Q4_8GB_MAX_BATCH_REQS        256u
#define Q4_8GB_MAX_RUN_IOV           64u
#define Q4_8GB_DEFAULT_MAX_RUN_BYTES (2u * 1024u * 1024u) /* 2 MiB clustered expert page */
#define Q4_8GB_MAX_RUN_BYTES_CAP     (4u * 1024u * 1024u) /* 4 MiB hard cap */

typedef struct q4_8gb_io_req {
    uint64_t file_offset; /* Byte offset in .q4rm (must be 4 KiB-aligned for O_DIRECT) */
    uint32_t byte_len;    /* Read length in bytes (must be 4 KiB-aligned & >0 for O_DIRECT) */
    uint32_t req_id;      /* Caller-opaque index/tag preserved through sort & merge */
    uint8_t *dst_ptr;     /* Destination buffer (may be heap or DMA-BUF) */
    bool     is_dmabuf;   /* True -> proactively use aligned bounce under O_DIRECT (NG-ODIR-DMABUF) */
} q4_8gb_io_req_t;

typedef struct q4_8gb_preadv_run {
    uint64_t file_offset;  /* Start byte offset of merged contiguous run */
    uint32_t total_bytes;  /* Sum of contiguous request lengths (<= max_run_bytes) */
    uint32_t first_sorted; /* Start index in sorted_order[] */
    uint32_t count;        /* Number of requests merged into this single preadv() */
    bool     any_dmabuf;   /* True iff any request in run targets DMA-BUF */
} q4_8gb_preadv_run_t;

typedef struct q4_8gb_preadv_stats {
    uint32_t total_reqs;
    uint32_t total_runs;
    uint32_t syscalls_saved; /* total_reqs - total_runs when all succeed */
    uint32_t efault_bounces;
    uint32_t fallback_singles;
    uint64_t bytes_read;
} q4_8gb_preadv_stats_t;

/* Validate 4 KiB O_DIRECT alignment and overflow safety for a single request. */
bool     q4_8gb_io_req_is_4k_aligned(const q4_8gb_io_req_t *req);

/* Sort requests by ascending file_offset and merge strictly contiguous spans
 * (next.file_offset == prev.file_offset + prev.byte_len) up to max_run_bytes
 * and Q4_8GB_MAX_RUN_IOV segments per run.
 * Fail-closed: returns -1 on invalid/misaligned/overlapping/overflowing inputs,
 * else returns number of merged runs written to out_runs (0 if n_reqs == 0). */
int      q4_8gb_plan_preadv_runs(const q4_8gb_io_req_t *reqs,
                                 uint32_t n_reqs,
                                 uint32_t max_run_bytes,
                                 bool require_4k_align,
                                 uint32_t *out_sorted_order,
                                 q4_8gb_preadv_run_t *out_runs,
                                 uint32_t max_runs);

/* Execute planned contiguous runs via preadv() with partial-read resume, EINTR retry,
 * optional O_DIRECT DMA-BUF aligned bounce (NG-ODIR-DMABUF), and per-req fallback.
 * Returns 0 if every request was read in full, else -1. */
int      q4_8gb_exec_preadv_runs(int fd,
                                 bool o_direct,
                                 const q4_8gb_io_req_t *reqs,
                                 uint32_t n_reqs,
                                 const uint32_t *sorted_order,
                                 const q4_8gb_preadv_run_t *runs,
                                 uint32_t n_runs,
                                 q4_8gb_preadv_stats_t *out_stats);

/* =========================================================================
 * 3. Non-Spinning Atomic Demand Priority Gate (0 Head-of-Line Blocking)
 *
 * NG-PERF-DEKKER-VIS compliant: ZERO seq_cst fences, ZERO sched_yield()
 * spin loops, ZERO Doze big-core burn.
 *   - Uncontended prefetcher check between syscalls: single memory_order_relaxed
 *     atomic load (~0.5 ns, 0 mutexes, 0 fences).
 *   - Contended prefetcher: either defers immediately (max_wait_ms == 0) or
 *     parks cleanly on kernel futex condvar (0% CPU burn) until demand exits.
 * ========================================================================= */

typedef struct q4_demand_priority_gate {
    Q4_8GB_ALIGNAS(64) Q4_8GB_ATOMIC_U32 demand_active;
    Q4_8GB_ALIGNAS(64) Q4_8GB_ATOMIC_U32 prefetch_active;
    Q4_8GB_ATOMIC_U32                    waiters;
    Q4_8GB_ALIGNAS(64) Q4_8GB_ATOMIC_U64 demand_entries;
    Q4_8GB_ATOMIC_U64                    prefetch_admits;
    Q4_8GB_ATOMIC_U64                    prefetch_yields;
    Q4_8GB_ATOMIC_U64                    prefetch_preemptions;
    pthread_mutex_t                      wait_mu;
    pthread_cond_t                       wait_cv;
    bool                                 sync_init;
    bool                                 use_monotonic_cv;
} q4_demand_priority_gate_t;

typedef struct q4_demand_gate_stats {
    uint32_t demand_active;
    uint32_t prefetch_active;
    uint64_t demand_entries;
    uint64_t prefetch_admits;
    uint64_t prefetch_yields;
    uint64_t prefetch_preemptions;
} q4_demand_gate_stats_t;

void     q4_demand_gate_init(q4_demand_priority_gate_t *g);
void     q4_demand_gate_destroy(q4_demand_priority_gate_t *g);
void     q4_demand_gate_wake_all(q4_demand_priority_gate_t *g);
void     q4_demand_gate_enter(q4_demand_priority_gate_t *g);
void     q4_demand_gate_exit(q4_demand_priority_gate_t *g);
bool     q4_demand_gate_has_demand(const q4_demand_priority_gate_t *g);
bool     q4_demand_gate_try_prefetch_enter(q4_demand_priority_gate_t *g);
void     q4_demand_gate_prefetch_exit(q4_demand_priority_gate_t *g);
bool     q4_demand_gate_prefetch_should_yield(const q4_demand_priority_gate_t *g);
/* Non-spinning wait helper for background prefetchers:
 * - Fast path (demand_active == 0): 1 relaxed atomic load, returns true (0 syscalls).
 * - max_wait_ms == 0: non-blocking check, records yield & returns false immediately.
 * - max_wait_ms > 0: parks cleanly on futex condvar (0% CPU spin) up to max_wait_ms;
 *   returns true iff demand cleared before timeout. */
bool     q4_demand_gate_wait_if_demand(q4_demand_priority_gate_t *g, uint32_t max_wait_ms);
void     q4_demand_gate_get_stats(const q4_demand_priority_gate_t *g,
                                  q4_demand_gate_stats_t *out);

/* =========================================================================
 * 4. Exact 48 KiB L0 Token-ID Hot LUT & Progressive Boot Window (boot_window=64)
 * ========================================================================= */

#define Q4_8GB_L0_LUT_ENTRIES   4096u
#define Q4_8GB_L0_LUT_TOP_K     8u
#define Q4_8GB_L0_LUT_EMPTY_TAG 0xFFFFFFFFu
#define Q4_8GB_L0_LUT_BYTES     49152u /* Exact 48 KiB: 4096 * 12 B */

typedef struct q4_8gb_l0_lut_entry {
    uint32_t tag_token_id;                   /* 4 B: exact token ID, or 0xFFFFFFFFu if empty */
    uint8_t  top8_experts[Q4_8GB_L0_LUT_TOP_K]; /* 8 B: Layer-0 top-8 routed expert IDs (0..255) */
} q4_8gb_l0_lut_entry_t;

Q4_8GB_STATIC_ASSERT(sizeof(q4_8gb_l0_lut_entry_t) == 12u, "L0 LUT entry must be 12 bytes");

typedef struct q4_8gb_l0_lut {
    q4_8gb_l0_lut_entry_t entries[Q4_8GB_L0_LUT_ENTRIES];
} q4_8gb_l0_lut_t;

Q4_8GB_STATIC_ASSERT(sizeof(q4_8gb_l0_lut_t) == Q4_8GB_L0_LUT_BYTES,
                     "L0 Token-ID LUT must be exact 48 KiB (49,152 B)");

typedef struct q4_8gb_l0_lut_stats {
    uint64_t lookups;
    uint64_t hits;
    uint64_t misses;
    uint64_t updates;
    uint64_t overwrites;
} q4_8gb_l0_lut_stats_t;

void     q4_8gb_l0_lut_init(q4_8gb_l0_lut_t *lut);
uint32_t q4_8gb_l0_lut_slot(uint32_t token_id);
void     q4_8gb_l0_lut_update(q4_8gb_l0_lut_t *lut,
                              uint32_t token_id,
                              const uint8_t *experts,
                              uint32_t n_experts,
                              q4_8gb_l0_lut_stats_t *stats);
bool     q4_8gb_l0_lut_lookup(const q4_8gb_l0_lut_t *lut,
                              uint32_t token_id,
                              uint8_t out_top8[Q4_8GB_L0_LUT_TOP_K],
                              q4_8gb_l0_lut_stats_t *stats);

/* Progressive Boot Window Controller (boot_window=64 -> fast 8 GB cold TTFT) */
#define Q4_8GB_PROG_BOOT_WINDOW_DEFAULT  64u
#define Q4_8GB_PROG_BOOT_STEP_DEFAULT     8u
#define Q4_8GB_PROG_BOOT_BUDGET_MS       25.0
#define Q4_8GB_PROG_BOOT_RESERVE_MB     750.0

typedef struct q4_8gb_prog_boot {
    uint32_t target_total_slots;  /* Full hot-expert preload target across layers */
    uint32_t boot_window_slots;   /* Synchronous boot window (default 64) */
    uint32_t step_slots;          /* Background slots per step (default 8) */
    uint32_t loaded_slots;        /* Slots currently loaded */
    double   step_budget_ms;      /* Max background slice time per step (default 25 ms) */
    double   mem_reserve_mb;      /* Stop growth if MemAvailable < reserve (default 750 MiB) */
    bool     sync_boot_done;
    bool     paused_mem_pressure;
    uint64_t bg_steps_run;
    uint64_t bg_yields_demand;
    uint64_t bg_pauses_mem;
} q4_8gb_prog_boot_t;

void     q4_8gb_prog_boot_init(q4_8gb_prog_boot_t *pb,
                               uint32_t target_total_slots,
                               uint32_t boot_window_slots,
                               uint32_t step_slots,
                               double mem_reserve_mb);
uint32_t q4_8gb_prog_boot_sync_target(const q4_8gb_prog_boot_t *pb);
void     q4_8gb_prog_boot_mark_sync_loaded(q4_8gb_prog_boot_t *pb, uint32_t loaded);
uint32_t q4_8gb_prog_boot_next_bg_batch(q4_8gb_prog_boot_t *pb,
                                        double mem_avail_mb,
                                        const q4_demand_priority_gate_t *gate);
void     q4_8gb_prog_boot_record_bg_loaded(q4_8gb_prog_boot_t *pb, uint32_t loaded);
bool     q4_8gb_prog_boot_is_complete(const q4_8gb_prog_boot_t *pb);

/* =========================================================================
 * 5. Arabic-Pinned 64K FR-Spec Hot lm_head Verifier & Candidate Partitioner
 *
 * Guarantees 100.0% of all Arabic script & Tashkeel tokens (all 8,826 5-block
 * Arabic tokens + 3 Bidi/ZWNJ joiner tokens + 256 single-byte UTF-8 tokens for
 * Eastern-Arabic digits 0..9 in Qwen4-35B-A3B) reside inside the RAM-resident
 * 64K FR-Spec hot lm_head -> 0% cold-vocab UFS latency penalty on Arabic!
 * ========================================================================= */

#define Q4_8GB_HOT_LMHEAD_MAX_V          65536u  /* 64K hot lm_head ceiling */
#define Q4_8GB_HOT_LMHEAD_DEF_STATIC     60000u  /* TILE32-aligned static core */
#define Q4_8GB_QWEN4_ARABIC_5BLK_COUNT    8826u  /* Canonical Qwen4-35B-A3B 5-block Arabic count */
#define Q4_8GB_QWEN4_ARABIC_BIDI_EXTRA       3u  /* Qwen4 Bidi/ZWNJ {51766, 75557, 86288} */
#define Q4_8GB_QWEN4_ARABIC_TOTAL_PIN     8829u  /* 8,826 + 3 = 8,829 Arabic+Bidi tokens */
#define Q4_8GB_W6_G64_ROW_BYTES           1600u  /* (2048/64)*50 B = 1,600 B/row exact */

typedef struct q4_8gb_arabic_vocab_audit {
    bool     valid_bijection;
    bool     valid_64k_tile32;
    bool     all_arabic_pinned;    /* Hard invariant: arabic_cold_misses == 0 */
    bool     all_tashkeel_pinned;  /* Hard invariant: tashkeel_cold_misses == 0 */
    bool     all_bidi_pinned;      /* Hard invariant: bidi_cold_misses == 0 */
    bool     all_bytes_pinned;     /* Hard invariant: byte_cold_misses == 0 (covers ٠..٩/۰..۹) */
    uint32_t vocab_size;
    uint32_t v_eff;
    uint32_t m_static;
    uint32_t arabic_total;
    uint32_t arabic_hot;
    uint32_t arabic_cold_misses;
    uint32_t tashkeel_total;
    uint32_t tashkeel_hot;
    uint32_t tashkeel_cold_misses;
    uint32_t bidi_total;
    uint32_t bidi_hot;
    uint32_t bidi_cold_misses;
    uint32_t byte_total;
    uint32_t byte_hot;
    uint32_t byte_cold_misses;
    int32_t  first_cold_arabic_id; /* -1 if all pinned, else first offending raw token ID */
    uint64_t hot_w6_bytes;         /* m_static * 1,600 B */
    uint64_t arabic_w6_bytes;      /* arabic_total * 1,600 B (~13.47 MiB for 8,826..8,829) */
    uint64_t saved_vs_full_w6_bytes; /* (vocab_size - v_eff) * 1,600 B (~278.91 MiB for 64K) */
} q4_8gb_arabic_vocab_audit_t;

/* Pure-C11 Unicode classifiers matching hw_quant/v7/build_stratified_frspec_vocab.py */
bool     q4_8gb_cp_is_arabic(uint32_t cp);
bool     q4_8gb_cp_is_tashkeel(uint32_t cp);
bool     q4_8gb_cp_is_arabic_bidi(uint32_t cp);
bool     q4_8gb_utf8_classify_arabic(const uint8_t *bytes,
                                     size_t len,
                                     bool *out_is_arabic,
                                     bool *out_has_tashkeel,
                                     bool *out_has_bidi);

/* Verify a loaded Q4VP permutation against a live q4_tokenizer_t: scans every token piece
 * and asserts 100% of Arabic script, Tashkeel, Bidi/ZWNJ, and 256 single-byte tokens map
 * to old_to_new[tid] < m_static (<= 65536). Returns 0 iff all hard invariants pass, else -1. */
int      q4_8gb_frspec_verify_arabic_tokenizer(const struct q4_frspec_vocab *vp,
                                               const struct q4_tokenizer *tok,
                                               q4_8gb_arabic_vocab_audit_t *out);

/* Verify explicit raw Arabic/Tashkeel/Bidi/single-byte token ID lists against a Q4VP
 * permutation (used when tokenizer is absent or for exhaustive 8,826+3 ID invariant tests).
 * Returns 0 iff bijection, 64K TILE32 bounds, and 100% pinning all pass, else -1. */
int      q4_8gb_frspec_verify_arabic_id_sets(const struct q4_frspec_vocab *vp,
                                             const uint32_t *arabic_ids,
                                             uint32_t n_arabic,
                                             const uint32_t *tashkeel_ids,
                                             uint32_t n_tashkeel,
                                             const uint32_t *bidi_ids,
                                             uint32_t n_bidi,
                                             const uint32_t *byte_ids,
                                             uint32_t n_byte,
                                             q4_8gb_arabic_vocab_audit_t *out);

/* Partition Stage-1 W2 shortlist candidate token IDs into RAM-resident hot 64K rows vs
 * cold UFS O_DIRECT tail rows (zero allocation, O(n_cands)). */
void     q4_8gb_lmhead_split_candidates(const struct q4_frspec_vocab *vp,
                                        const uint32_t *cand_raw_ids,
                                        uint32_t n_cands,
                                        uint32_t *out_hot_raw_ids,
                                        uint32_t *out_hot_perm_ids,
                                        uint32_t *out_n_hot,
                                        uint32_t *out_cold_raw_ids,
                                        uint32_t *out_n_cold);

/* Build a deterministic bijective 64K FR-Spec permutation with all provided pinned IDs
 * (ctrl + 256 bytes + Arabic/Tashkeel + Bidi) placed contiguously in [0..m_static).
 * Caller allocates out_new_to_old[vocab_size] and out_old_to_new[vocab_size]. Returns 0 on ok. */
int      q4_8gb_frspec_build_pinned_perm(uint32_t vocab_size,
                                         uint32_t m_static,
                                         const uint32_t *pinned_ids,
                                         uint32_t n_pinned,
                                         uint32_t *out_new_to_old,
                                         uint32_t *out_old_to_new);

#ifdef __cplusplus
}
#endif

#endif /* Q4_8GB_STREAM_H */
