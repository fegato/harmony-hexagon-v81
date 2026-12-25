/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_fastrpc_va_ledger.h — Deterministic Arch-Aware FastRPC VA Ledger &
 *                          5-Tier O(1) MRU Anti-Belady VMEM Eviction Policy
 *
 * Implements verified Qualcomm FastRPC hardware guardrails across Snapdragon
 * Hexagon DSP generations (v73, v75, v79, v81, v85):
 *   1. Session Poisoning Prevention (Zero Probe-to-OOM):
 *      On Qualcomm CDSP FastRPC, a SINGLE failed fastrpc_mmap() permanently
 *      poisons the DSP session even after fastrpc_munmap() + rpcmem_free().
 *      Every map request is therefore deterministically validated against the
 *      arch VA budget, single-slab limit, slot table limit, and ext40 capability
 *      BEFORE invoking fastrpc_mmap(). If an unexpected kernel/SMMU fastrpc_mmap
 *      error ever occurs, the ledger permanently latches session poison state
 *      so subsequent calls fail closed immediately.
 *   2. Arch-Aware Slab Granularity & +473 MiB 32-Bit VA Recovery:
 *      - arch < 79 (Hexagon v73 SM8550/SM8635, v75 SM8650/SM8735):
 *        Switches expert slab granularity from 512 MiB-class down to 128 MiB
 *        static slabs, packing 31 x 128 MiB = 3,968 MiB (3.875 GiB, 48.4% of
 *        the 64-slot hardware mapping table) strictly below the 4 GiB 32-bit
 *        ceiling, recovering +384 MiB vs 7 x 512 MiB (3,584 MiB / 3.50 GiB)
 *        and +473 MiB vs legacy 7 x 499.28 MiB (~3,495 MiB) fragmented slabs!
 *      - arch >= 79 (Hexagon v79 SM8750, v81 SM8850/SM8845, v85 SM8950/SM8975):
 *        Preserves the verified 3.50 GiB (3,520 MiB guarded) 32-bit Tier-1
 *        layout and 512 MiB slab ceiling; enables 40-bit extended VA (dma40 /
 *        uDMA desc_type=10) strictly on v81+ (never on 32-bit v73/v75/v79).
 *   3. 5-Tier O(1) MRU Anti-Belady VMEM Eviction Policy (q4_vmem_policy_t):
 *      Prevents Belady 0%-hit sequential thrashing on 40-layer cyclic sweeps
 *      when working set exceeds mapped 32-bit DSP VA:
 *        Tier 0: Mature cyclic medium slabs [32 MiB, 384 MiB) -> EVICT MRU (head)
 *        Tier 1: Young / non-cyclic medium slabs [32 MiB, 384 MiB) -> EVICT LRU (tail)
 *        Tier 2: High-hotness medium slabs (hits >= hot_threshold) -> EVICT LRU (tail)
 *        Tier 3: Small protected slabs (< 32 MiB: KV/GDN/scratch)  -> EVICT LRU (tail)
 *        Tier 4: Huge protected slabs (>= 384 MiB: dense/lm_head)  -> EVICT LRU (tail)
 *      Pinned / active (ref_count > 0) slabs are detached from all evictable
 *      tiers so select_victim() is strictly O(1).
 *
 * Strictly valid ISO C11 (zero dynamic allocation, ASan/UBSan & host/DSP clean).
 */

#ifndef Q4_FASTRPC_VA_LEDGER_H
#define Q4_FASTRPC_VA_LEDGER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_ipc.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Architecture Constants & Byte Budgets
 * ========================================================================= */

#define Q4_VA_MIB(n)                    ((uint64_t)(n) * 1024ULL * 1024ULL)
#define Q4_VA_GIB(n)                    ((uint64_t)(n) * 1024ULL * 1024ULL * 1024ULL)

#define Q4_VA_PAGE_BYTES                4096ULL
#define Q4_VA_SLAB_64M                  Q4_VA_MIB(64)
#define Q4_VA_SLAB_128M                 Q4_VA_MIB(128)
#define Q4_VA_SLAB_256M                 Q4_VA_MIB(256)
#define Q4_VA_SLAB_512M                 Q4_VA_MIB(512)
#define Q4_VA_SLAB_1024M                Q4_VA_MIB(1024)

/* 32-bit VA ceilings (strictly below 4,096 MiB hardware 32-bit wrap limit) */
#define Q4_VA32_V73_V75_MAX_SLABS       31u
#define Q4_VA32_CEILING_V73_V75         ((uint64_t)Q4_VA32_V73_V75_MAX_SLABS * Q4_VA_SLAB_128M) /* 3,968 MiB = 3.875 GiB */
#define Q4_VA32_CEILING_FLAGSHIP        Q4_SM8850_DSP_VA_LIMIT                                  /* 3,584 MiB = 3.500 GiB */
#define Q4_VA32_GUARD_MARGIN_FLAGSHIP   Q4_VA_MIB(64)
#define Q4_VA32_SAFE_BUDGET_FLAGSHIP    (Q4_VA32_CEILING_FLAGSHIP - Q4_VA32_GUARD_MARGIN_FLAGSHIP) /* 3,520 MiB */

/* Reference fragmented 512 MiB-class slab footprint (7 x 499.28 MiB = 3,495 MiB) */
#define Q4_VA32_LEGACY_499M_SLAB_BYTES  523535974ULL /* ~499.28 MiB: 7 slabs = 3,495 MiB -> 3,968 - 3,495 = +473 MiB */

/* Per-arch deterministic expert VMEM caps (MobiInfer verified multi-SoC policy) */
#define Q4_VA_EXPERT_CAP_V73            Q4_VA_MIB(2304) /* 18 x 128 MiB */
#define Q4_VA_EXPERT_CAP_V75            Q4_VA_MIB(2560) /* 20 x 128 MiB */
#define Q4_VA_EXPERT_CAP_V79            Q4_VA32_SAFE_BUDGET_FLAGSHIP /* 3,520 MiB single-session 32-bit cap */
#define Q4_VA_EXPERT_CAP_V81_V85        Q4_VA_MIB(4608) /* Baseline; dma40 scales with RAM budget up to VA40 ceiling */

/* 40-bit extended VA hard guardrail on Hexagon v81/v85 */
#define Q4_VA40_HARD_CEILING_BYTES      Q4_VA_GIB(16)   /* 16 GiB deterministic upper bound */
#define Q4_VA32_HAP_MMAP_MAX_BYTES      (Q4_VA_GIB(2) - Q4_VA_MIB(1)) /* v73 HAP_mmap signed-int <2 GiB limit */

/* Hardware FastRPC slot table & ledger tracking capacities */
#define Q4_FASTRPC_HW_MAX_SLOTS         64u
#define Q4_VA_LEDGER_MAX_ENTRIES        64u

/* =========================================================================
 * Architecture Classification & Policy Table
 * ========================================================================= */

typedef enum q4_va_arch_id_e {
    Q4_VA_ARCH_UNKNOWN = 0,
    Q4_VA_ARCH_V73     = 73, /* Snapdragon 8 Gen 2 / 8s Gen 3 / 7+ Gen 3 (SM8550/SM8635/SM7675) */
    Q4_VA_ARCH_V75     = 75, /* Snapdragon 8 Gen 3 / 8s Gen 4 (SM8650/SM8735) */
    Q4_VA_ARCH_V79     = 79, /* Snapdragon 8 Elite (SM8750) */
    Q4_VA_ARCH_V81     = 81, /* Snapdragon 8 Elite Gen 5 / 8 Gen 5 (SM8850/SM8845) */
    Q4_VA_ARCH_V85     = 85  /* Snapdragon 8 Elite Gen 6 / Extreme (SM8950/SM8975) */
} q4_va_arch_id_t;

typedef struct q4_va_arch_policy_s {
    q4_va_arch_id_t arch_id;
    uint32_t        canonical_arch_ver;          /* 0x8073, 0x8075, 0x8079, 0x8081, 0x8085 */
    const char     *arch_name;                   /* "hexagon-v73" .. "hexagon-v85" */
    const char     *skel_name;                   /* Default skel filename for this arch */
    uint32_t        default_hvx_units;           /* 4 (v73/v75), 6 (v79), 8 (v81/v85) */
    uint32_t        default_vtcm_mb;             /* 8 (v73..v81), 12 (v85) */
    uint32_t        va_bits;                     /* 32 (v73/v75/v79), 40 (v81/v85) */
    bool            supports_ext_va40;           /* false on v73/v75/v79; true on v81/v85 */
    bool            uses_legacy_hap_mmap;        /* true on v73 (<2 GiB HAP_mmap) */
    bool            uses_16bit_udma_2d;          /* true on v73 (desc_type=0 16-bit 2D uDMA) */
    bool            needs_vmem_anti_belady;      /* true on 32-bit v73/v75/v79 */
    bool            strict_pre_split_segments;   /* true on v73/v75 (never probe oversized single map) */
    uint32_t        max_fastrpc_slots;           /* 64 hardware FastRPC mapping slots */
    uint32_t        max_static_expert_slabs;     /* 31 on v73/v75 (48.4% of 64), 32 on flagship */
    uint64_t        t1_expert_slab_bytes;        /* 128 MiB on v73/v75; 256 MiB default T1 on v79/v81/v85 */
    uint64_t        t1_max_single_slab_bytes;    /* 128 MiB on v73/v75; 512 MiB on v79/v81/v85 */
    uint64_t        t1_max_segment_slab_bytes;   /* 128 MiB on v73/v75 (split cap); 2047 MiB on v79/v81/v85 */
    uint64_t        t2_max_single_slab_bytes;    /* 128 MiB on v73/v75; 512 MiB on v79; 1024 MiB on v81/v85 */
    uint64_t        va32_hard_ceiling_bytes;     /* 3,968 MiB on v73/v75; 3,584 MiB on v79/v81/v85 */
    uint64_t        va32_safe_budget_bytes;      /* 3,968 MiB on v73/v75; 3,520 MiB on v79/v81/v85 */
    uint64_t        expert_vmem_cap_bytes;       /* 2,304 MiB v73; 2,560 MiB v75; 3,520 v79; 4,608+ v81/v85 */
    uint64_t        va40_hard_ceiling_bytes;     /* 0 on v73/v75/v79; 16 GiB on v81/v85 */
} q4_va_arch_policy_t;

typedef struct q4_va_slab_packing_s {
    uint64_t va_ceiling_bytes;
    uint64_t slab_bytes;
    uint32_t max_slots;
    uint32_t packed_slabs;
    uint64_t usable_bytes;
    uint64_t stranded_bytes;
    double   slot_utilization_pct;
} q4_va_slab_packing_t;

/* =========================================================================
 * Deterministic FastRPC VA Ledger (Zero Over-Commit / Zero Session Poisoning)
 * ========================================================================= */

typedef enum q4_va_deny_reason_e {
    Q4_VA_ALLOW                  = 0,
    Q4_VA_DENY_INVALID_ARG       = 1,
    Q4_VA_DENY_UNSUPPORTED_ARCH  = 2,
    Q4_VA_DENY_ZERO_SIZE         = 3,
    Q4_VA_DENY_SESSION_POISONED  = 4,
    Q4_VA_DENY_EXT40_UNSUPPORTED = 5,
    Q4_VA_DENY_SLAB_TOO_LARGE    = 6,
    Q4_VA_DENY_SLOTS_EXHAUSTED   = 7,
    Q4_VA_DENY_VA32_OVERFLOW     = 8,
    Q4_VA_DENY_EXPERT_CAP        = 9,
    Q4_VA_DENY_VA40_OVERFLOW     = 10,
    Q4_VA_DENY_DUPLICATE_FD      = 11
} q4_va_deny_reason_t;

typedef struct q4_va_ledger_entry_s {
    int32_t  dmabuf_fd;
    uint32_t kind;
    uint64_t dsp_va;
    uint64_t size_bytes;
    uint8_t  is_ext40;
    uint8_t  active;
    uint8_t  pad[6];
} q4_va_ledger_entry_t;

typedef struct q4_fastrpc_va_ledger_s {
    q4_va_arch_policy_t  policy;
    bool                 initialized;
    bool                 runtime_ext40_enabled;
    bool                 enforce_expert_subcap;
    bool                 poisoned;
    int32_t              poison_rc;

    uint64_t             va32_budget_bytes;      /* <= policy.va32_hard_ceiling_bytes */
    uint64_t             va32_used_bytes;
    uint64_t             va32_peak_bytes;
    uint64_t             va32_expert_used_bytes;
    uint64_t             va32_expert_cap_bytes;

    uint64_t             va40_budget_bytes;      /* <= policy.va40_hard_ceiling_bytes */
    uint64_t             va40_used_bytes;
    uint64_t             va40_peak_bytes;

    uint32_t             max_tracked_slots;      /* <= Q4_VA_LEDGER_MAX_ENTRIES */
    uint32_t             active_slots_va32;
    uint32_t             active_slots_va40;
    uint32_t             active_slots_total;

    uint64_t             map_allowed_count;
    uint64_t             map_refused_count;
    uint64_t             unmap_count;
    q4_va_deny_reason_t  last_deny_reason;

    q4_va_ledger_entry_t entries[Q4_VA_LEDGER_MAX_ENTRIES];
} q4_fastrpc_va_ledger_t;

/* Classify decimal (73/75/79/81/83/85) or FastRPC BCD/hex (0x73/0x8073..0x8085) arch_ver. */
q4_va_arch_id_t q4_va_arch_classify(uint32_t arch_ver, uint32_t hvx_128b_units);

/* Populate static policy for arch_id; returns false only for Q4_VA_ARCH_UNKNOWN or NULL out. */
bool q4_va_arch_policy_get(q4_va_arch_id_t arch_id, q4_va_arch_policy_t *out);

/* Compute exact static slab packing capacity & stranded fragment under va_ceiling_bytes. */
bool q4_va_slab_packing_analyze(uint64_t va_ceiling_bytes,
                                uint64_t slab_bytes,
                                uint32_t max_slots,
                                q4_va_slab_packing_t *out);

/* Compute recovered bytes: usable(new_slab) - usable(old_slab) (clamped >= 0). */
uint64_t q4_va_slab_recovery_bytes(uint64_t va_ceiling_bytes,
                                   uint64_t new_slab_bytes,
                                   uint64_t old_slab_bytes,
                                   uint32_t max_slots);

/* Initialize a deterministic FastRPC VA ledger for a session.
 *   total_ram_budget_bytes == 0 => use full architecture safe VA ceiling.
 *   enforce_expert_subcap: defaults false on init so callers can opt in or set cap explicitly
 *   via q4_va_ledger_set_expert_subcap(), while va32_budget_bytes ALWAYS enforces hard VA cap. */
bool q4_va_ledger_init(q4_fastrpc_va_ledger_t *ledger,
                       uint32_t arch_ver,
                       uint32_t hvx_128b_units,
                       bool runtime_ext40_ok,
                       uint64_t total_ram_budget_bytes);

/* Optionally enforce a stricter expert-pool sub-cap inside 32-bit VA (e.g. 2304M v73 / 2560M v75). */
void q4_va_ledger_set_expert_subcap(q4_fastrpc_va_ledger_t *ledger,
                                    bool enforce,
                                    uint64_t cap_bytes);

/* Override maximum tracked slot count (clamped to [1, policy.max_fastrpc_slots]). */
void q4_va_ledger_set_max_slots(q4_fastrpc_va_ledger_t *ledger, uint32_t max_slots);

/* Pure admission check BEFORE invoking fastrpc_mmap(). Never mutates ledger state. */
bool q4_va_ledger_can_map(const q4_fastrpc_va_ledger_t *ledger,
                          uint32_t kind,
                          uint64_t size_bytes,
                          bool is_ext40,
                          int32_t dmabuf_fd,
                          q4_va_deny_reason_t *out_reason);

/* Validate and atomically account a mapping into the ledger.
 * Returns true on admission + record; returns false and increments map_refused_count on deny. */
bool q4_va_ledger_record_map(q4_fastrpc_va_ledger_t *ledger,
                             uint32_t kind,
                             uint64_t size_bytes,
                             bool is_ext40,
                             int32_t dmabuf_fd,
                             uint64_t dsp_va,
                             q4_va_deny_reason_t *out_reason);

/* Account an unmap by fd (if >= 0) or dsp_va; returns true if a matching active entry was removed. */
bool q4_va_ledger_record_unmap(q4_fastrpc_va_ledger_t *ledger,
                               int32_t dmabuf_fd,
                               uint64_t dsp_va);

/* Permanently latch session poison state after any unexpected kernel fastrpc_mmap failure. */
void q4_va_ledger_mark_poisoned(q4_fastrpc_va_ledger_t *ledger, int32_t fastrpc_rc);

/* Query arch-aware Tier-1 expert slab allocation sizes (descending) and max single slab. */
uint32_t q4_va_ledger_t1_slab_schedule(const q4_fastrpc_va_ledger_t *ledger,
                                       uint64_t out_sizes[4]);
uint64_t q4_va_ledger_max_single_slab(const q4_fastrpc_va_ledger_t *ledger,
                                      uint32_t kind,
                                      bool is_ext40);
uint64_t q4_va_ledger_va32_remaining(const q4_fastrpc_va_ledger_t *ledger);
uint64_t q4_va_ledger_va40_remaining(const q4_fastrpc_va_ledger_t *ledger);
const char *q4_va_ledger_deny_str(q4_va_deny_reason_t reason);

/* =========================================================================
 * 5-Tier O(1) MRU Anti-Belady VMEM Eviction Policy (q4_vmem_policy_t)
 * ========================================================================= */

#define Q4_VMEM_MAX_ENTRIES             256u
#define Q4_VMEM_HASH_BUCKETS            512u /* Power of two >= 2 * MAX_ENTRIES (open addressing) */
#define Q4_VMEM_HASH_MASK               (Q4_VMEM_HASH_BUCKETS - 1u)
#define Q4_VMEM_IDX_NONE                0xFFFFu

/* Size thresholds matching verified 32-bit VMEM anti-fragmentation / anti-thrash bands */
#define Q4_VMEM_SMALL_THRESHOLD_BYTES   Q4_VA_MIB(32)  /* < 32 MiB: KV/GDN/scratch (Tier 3 protected) */
#define Q4_VMEM_HUGE_THRESHOLD_BYTES    Q4_VA_MIB(384) /* >= 384 MiB: dense/lm_head (Tier 4 protected) */
#define Q4_VMEM_DEFAULT_MATURE_AGE      1u             /* Ticks before young medium slab joins Tier 0 MRU */
#define Q4_VMEM_DEFAULT_HOT_THRESHOLD   3u             /* Hits to promote medium slab to Tier 2 Hot LRU */

typedef enum q4_vmem_tier_e {
    Q4_VMEM_TIER_CYCLIC_MRU       = 0, /* Evict 1st (MRU head): mature cyclic medium [32..384 MiB) */
    Q4_VMEM_TIER_YOUNG_MEDIUM_LRU = 1, /* Evict 2nd (LRU tail): young/non-cyclic medium [32..384 MiB) */
    Q4_VMEM_TIER_HOT_MEDIUM_LRU   = 2, /* Evict 3rd (LRU tail): high-hotness medium [32..384 MiB) */
    Q4_VMEM_TIER_SMALL_PROT_LRU   = 3, /* Evict 4th (LRU tail): small < 32 MiB (avoid syscall storms) */
    Q4_VMEM_TIER_HUGE_PROT_LRU    = 4, /* Evict 5th (LRU tail): huge >= 384 MiB (avoid VA holes) */
    Q4_VMEM_NUM_TIERS             = 5,
    Q4_VMEM_TIER_DETACHED         = 255 /* Pinned or ref_count > 0: NEVER evictable */
} q4_vmem_tier_t;

#define Q4_VMEM_FLAG_PINNED             (1u << 0) /* Permanently non-evictable until unpinned */
#define Q4_VMEM_FLAG_NON_CYCLIC         (1u << 1) /* Keep medium slab in Tier 1 LRU rather than Tier 0 MRU */

typedef struct q4_vmem_list_s {
    uint16_t head; /* MRU end */
    uint16_t tail; /* LRU end */
    uint16_t count;
    uint16_t pad;
} q4_vmem_list_t;

typedef struct q4_vmem_entry_s {
    uint64_t key;             /* Caller-defined unique slab key (e.g., slab_id or (layer<<16)|chunk) */
    uint64_t size_bytes;
    uint64_t last_touch_tick;
    uint32_t hit_count;
    uint32_t ref_count;       /* > 0 => actively in-flight on DSP, detached from evictable tiers */
    uint16_t prev;
    uint16_t next;
    uint8_t  tier;            /* q4_vmem_tier_t */
    uint8_t  flags;           /* Q4_VMEM_FLAG_* */
    uint8_t  in_use;
    uint8_t  pad;
} q4_vmem_entry_t;

typedef struct q4_vmem_stats_s {
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t tier_evictions[Q4_VMEM_NUM_TIERS];
    uint64_t mapped_bytes;
    uint64_t pinned_bytes;
    uint64_t capacity_bytes;
    uint32_t active_entries;
    uint32_t tier_counts[Q4_VMEM_NUM_TIERS];
    uint32_t pinned_count;
} q4_vmem_stats_t;

typedef struct q4_vmem_policy_s {
    uint64_t        capacity_bytes;
    uint64_t        mapped_bytes;
    uint64_t        pinned_bytes;
    uint64_t        now_tick;
    uint32_t        mature_age_ticks;
    uint32_t        hot_hit_threshold;
    uint32_t        max_entries;
    uint32_t        active_entries;
    uint32_t        pinned_count;

    uint64_t        hits;
    uint64_t        misses;
    uint64_t        evictions;
    uint64_t        tier_evictions[Q4_VMEM_NUM_TIERS];

    q4_vmem_list_t  tiers[Q4_VMEM_NUM_TIERS];
    uint16_t        free_head;
    uint16_t        pad_free;

    /* Open-addressing hash map with backward-shift deletion (0xFFFF = empty, zero tombstones) */
    uint64_t        ht_keys[Q4_VMEM_HASH_BUCKETS];
    uint16_t        ht_vals[Q4_VMEM_HASH_BUCKETS];

    q4_vmem_entry_t entries[Q4_VMEM_MAX_ENTRIES];
} q4_vmem_policy_t;

/* Initialize 5-tier VMEM eviction policy.
 *   capacity_bytes: target mapped VMEM byte budget (0 => unbounded, evict only on explicit call).
 *   mature_age_ticks: 0 uses Q4_VMEM_DEFAULT_MATURE_AGE (1); hot_hit_threshold: 0 disables Tier 2 promotion
 *                     or use Q4_VMEM_DEFAULT_HOT_THRESHOLD (3). Pass UINT32_MAX for pure MRU without Tier 2. */
bool q4_vmem_policy_init(q4_vmem_policy_t *p,
                         uint64_t capacity_bytes,
                         uint32_t mature_age_ticks,
                         uint32_t hot_hit_threshold);

/* O(1) lookup by key; returns true if resident, optionally writing tier & size. */
bool q4_vmem_policy_contains(const q4_vmem_policy_t *p,
                             uint64_t key,
                             q4_vmem_tier_t *out_tier,
                             uint64_t *out_size_bytes);

/* O(1) access/touch: if resident, records a hit, advances clock, updates MRU position and
 * promotes mature/hot tiers in O(1), returning true. If absent, records a miss and returns false. */
bool q4_vmem_policy_touch(q4_vmem_policy_t *p, uint64_t key);

/* O(1) select next eviction victim (strictly Tier 0 MRU -> Tier 1..4 LRU, never pinned/in-use).
 * Does NOT remove the victim (caller inspects/unmaps then calls q4_vmem_policy_remove or evict_one). */
bool q4_vmem_policy_peek_victim(q4_vmem_policy_t *p,
                                uint64_t *out_key,
                                uint64_t *out_size_bytes,
                                q4_vmem_tier_t *out_tier);

/* O(1) pop and remove the highest-priority eviction victim. */
bool q4_vmem_policy_evict_one(q4_vmem_policy_t *p,
                              uint64_t *out_key,
                              uint64_t *out_size_bytes,
                              q4_vmem_tier_t *out_tier);

/* O(1) insert a newly mapped slab (caller ensures capacity or uses q4_vmem_policy_admit). */
bool q4_vmem_policy_insert(q4_vmem_policy_t *p,
                           uint64_t key,
                           uint64_t size_bytes,
                           uint8_t flags);

/* Atomically verify whether (key, size_bytes) can be admitted within capacity_bytes, entry cap,
 * and (when out_evicted_keys != NULL) max_evicted. Performs ZERO destructive evictions on failure.
 * When feasible, evicts exact required victims, records all evicted keys into out_evicted_keys,
 * and inserts (key, size_bytes, flags). */
bool q4_vmem_policy_admit(q4_vmem_policy_t *p,
                          uint64_t key,
                          uint64_t size_bytes,
                          uint8_t flags,
                          uint64_t *out_evicted_keys,
                          uint32_t max_evicted,
                          uint32_t *out_n_evicted);

/* O(1) remove an arbitrary entry by key. */
bool q4_vmem_policy_remove(q4_vmem_policy_t *p, uint64_t key);

/* O(1) in-flight refcount pin/unpin (detaches from evictable tiers while ref_count > 0). */
bool q4_vmem_policy_acquire(q4_vmem_policy_t *p, uint64_t key);
bool q4_vmem_policy_release(q4_vmem_policy_t *p, uint64_t key);

/* O(1) static pin toggle (Q4_VMEM_FLAG_PINNED). */
bool q4_vmem_policy_set_pinned(q4_vmem_policy_t *p, uint64_t key, bool pinned);

/* Snapshot current statistics. */
void q4_vmem_policy_get_stats(const q4_vmem_policy_t *p, q4_vmem_stats_t *out);

const char *q4_vmem_tier_name(q4_vmem_tier_t tier);

#ifdef __cplusplus
}
#endif

#endif /* Q4_FASTRPC_VA_LEDGER_H */
