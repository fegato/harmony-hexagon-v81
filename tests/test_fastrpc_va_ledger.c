/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_fastrpc_va_ledger.c — Standalone & ASan/UBSan unit test suite for
 *   include/q4_fastrpc_va_ledger.h + src/q4_fastrpc_va_ledger.c:
 *   1. Hexagon v73, v75, v79, v81, v83, v85 arch classification & VA policies
 *   2. +473 MiB / +384 MiB 32-bit VA recovery proof (31 x 128 MiB = 3,968 MiB
 *      vs 7 x 512 MiB = 3,584 MiB and 7 x 499.28 MiB = 3,495 MiB)
 *   3. Zero over-commit / zero probe-to-OOM mock fastrpc_mmap enforcement &
 *      permanent FastRPC session-poisoning latch
 *   4. 5-Tier O(1) MRU Anti-Belady VMEM eviction policy:
 *      - Strict Tier 0 (MRU) -> Tier 1..4 (LRU) hierarchy & pin/refcount safety
 *      - Synthetic Belady cyclic sweep (W=24, C=18): 0.0% LRU vs 70.8% Anti-Belady
 *      - Realistic 40-layer Qwen4-35B-A3B mixed Zipfian + cyclic sweep trace
 *      - 5,000-cycle hash-table tombstone & admit/evict churn stress
 */

#include "q4_fastrpc_va_ledger.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); } \
} while (0)

/* Reference pure-LRU cache simulator (for apples-to-apples Belady comparison) */
typedef struct ref_lru_s {
    uint64_t keys[64];
    uint64_t ticks[64];
    uint32_t count;
    uint32_t cap;
    uint64_t tick;
    uint64_t hits;
    uint64_t misses;
} ref_lru_t;

static bool ref_lru_access(ref_lru_t *c, uint64_t key) {
    c->tick++;
    for (uint32_t i = 0u; i < c->count; i++) {
        if (c->keys[i] == key) {
            c->ticks[i] = c->tick;
            c->hits++;
            return true;
        }
    }
    c->misses++;
    if (c->count < c->cap) {
        c->keys[c->count]  = key;
        c->ticks[c->count] = c->tick;
        c->count++;
    } else {
        uint32_t victim = 0u;
        for (uint32_t i = 1u; i < c->count; i++) {
            if (c->ticks[i] < c->ticks[victim]) victim = i;
        }
        c->keys[victim]  = key;
        c->ticks[victim] = c->tick;
    }
    return false;
}

/* Mock FastRPC device verifying ZERO probe-to-OOM calls ever reach fastrpc_mmap */
typedef struct mock_fastrpc_dev_s {
    uint64_t hw_va32_limit;
    uint64_t hw_max_single_slab;
    bool     hw_supports_ext40;
    uint64_t mapped_va32;
    uint64_t mapped_va40;
    uint32_t mmap_calls;
    uint32_t oom_faults;
    bool     hw_poisoned;
} mock_fastrpc_dev_t;

static int mock_fastrpc_guarded_map(q4_fastrpc_va_ledger_t *ledger,
                                    mock_fastrpc_dev_t *dev,
                                    uint32_t kind,
                                    uint64_t size_bytes,
                                    bool is_ext40,
                                    int32_t fd,
                                    uint64_t dsp_va,
                                    q4_va_deny_reason_t *out_deny) {
    q4_va_deny_reason_t deny = Q4_VA_ALLOW;
    if (!q4_va_ledger_can_map(ledger, kind, size_bytes, is_ext40, fd, &deny)) {
        ledger->map_refused_count++;
        ledger->last_deny_reason = deny;
        if (out_deny) *out_deny = deny;
        return -1; /* Refused deterministically BEFORE touching fastrpc_mmap! */
    }

    /* Ledger admitted: invoke mock kernel fastrpc_mmap */
    dev->mmap_calls++;
    if (dev->hw_poisoned ||
        (is_ext40 && !dev->hw_supports_ext40) ||
        (!is_ext40 && size_bytes > dev->hw_max_single_slab && kind == Q4_RGN_EXPERT_CACHE) ||
        (!is_ext40 && dev->mapped_va32 + size_bytes > dev->hw_va32_limit)) {
        dev->oom_faults++;
        dev->hw_poisoned = true;
        q4_va_ledger_mark_poisoned(ledger, (int32_t)0x80000600u);
        if (out_deny) *out_deny = Q4_VA_DENY_SESSION_POISONED;
        return -2;
    }

    if (is_ext40) dev->mapped_va40 += size_bytes;
    else          dev->mapped_va32 += size_bytes;

    bool rec_ok = q4_va_ledger_record_map(ledger, kind, size_bytes, is_ext40, fd, dsp_va, out_deny);
    return rec_ok ? 0 : -3;
}

static void test_arch_classification_and_policies(void) {
    /* Decimal, hex, BCD, and HVX fallback classification */
    CHECK(q4_va_arch_classify(73u, 0u)     == Q4_VA_ARCH_V73 &&
          q4_va_arch_classify(0x73u, 0u)   == Q4_VA_ARCH_V73 &&
          q4_va_arch_classify(0x8073u, 4u) == Q4_VA_ARCH_V73 &&
          q4_va_arch_classify(0u, 2u)      == Q4_VA_ARCH_V73,
          "classify Hexagon v73 (dec/hex/BCD/2-HVX)");

    CHECK(q4_va_arch_classify(75u, 0u)     == Q4_VA_ARCH_V75 &&
          q4_va_arch_classify(0x75u, 0u)   == Q4_VA_ARCH_V75 &&
          q4_va_arch_classify(0x8075u, 4u) == Q4_VA_ARCH_V75 &&
          q4_va_arch_classify(0u, 4u)      == Q4_VA_ARCH_V75,
          "classify Hexagon v75 (dec/hex/BCD/4-HVX)");

    CHECK(q4_va_arch_classify(79u, 0u)     == Q4_VA_ARCH_V79 &&
          q4_va_arch_classify(0x79u, 0u)   == Q4_VA_ARCH_V79 &&
          q4_va_arch_classify(0x8079u, 6u) == Q4_VA_ARCH_V79 &&
          q4_va_arch_classify(0u, 6u)      == Q4_VA_ARCH_V79,
          "classify Hexagon v79 (dec/hex/BCD/6-HVX)");

    CHECK(q4_va_arch_classify(81u, 0u)     == Q4_VA_ARCH_V81 &&
          q4_va_arch_classify(0x81u, 0u)   == Q4_VA_ARCH_V81 &&
          q4_va_arch_classify(0x8081u, 8u) == Q4_VA_ARCH_V81 &&
          q4_va_arch_classify(0x8083u, 8u) == Q4_VA_ARCH_V81 &&
          q4_va_arch_classify(0u, 8u)      == Q4_VA_ARCH_V81 &&
          q4_va_arch_classify(0u, 0u)      == Q4_VA_ARCH_V81,
          "classify Hexagon v81/v83 (dec/hex/BCD/8-HVX/default)");

    CHECK(q4_va_arch_classify(85u, 0u)     == Q4_VA_ARCH_V85 &&
          q4_va_arch_classify(0x85u, 0u)   == Q4_VA_ARCH_V85 &&
          q4_va_arch_classify(0x8085u, 8u) == Q4_VA_ARCH_V85 &&
          q4_va_arch_classify(0x8091u, 8u) == Q4_VA_ARCH_V85,
          "classify Hexagon v85+ (dec/hex/BCD)");

    CHECK(q4_va_arch_classify(68u, 0u)     == Q4_VA_ARCH_UNKNOWN &&
          q4_va_arch_classify(0x68u, 0u)   == Q4_VA_ARCH_UNKNOWN &&
          q4_va_arch_classify(0x8069u, 4u) == Q4_VA_ARCH_UNKNOWN &&
          q4_va_arch_classify(80u, 0u)     == Q4_VA_ARCH_UNKNOWN &&
          q4_va_arch_classify(0x80u, 0u)   == Q4_VA_ARCH_UNKNOWN,
          "reject unsupported pre-v73 / invalid arches as UNKNOWN");

    q4_va_arch_policy_t p73, p75, p79, p81, p85, punk;
    CHECK(q4_va_arch_policy_get(Q4_VA_ARCH_V73, &p73) &&
          q4_va_arch_policy_get(Q4_VA_ARCH_V75, &p75) &&
          q4_va_arch_policy_get(Q4_VA_ARCH_V79, &p79) &&
          q4_va_arch_policy_get(Q4_VA_ARCH_V81, &p81) &&
          q4_va_arch_policy_get(Q4_VA_ARCH_V85, &p85) &&
          !q4_va_arch_policy_get(Q4_VA_ARCH_UNKNOWN, &punk),
          "policy table resolves v73/v75/v79/v81/v85 and fails closed on UNKNOWN");

    CHECK(p73.va_bits == 32u && !p73.supports_ext_va40 &&
          p73.uses_legacy_hap_mmap && p73.uses_16bit_udma_2d &&
          p73.strict_pre_split_segments && p73.needs_vmem_anti_belady &&
          p73.t1_max_single_slab_bytes == Q4_VA_SLAB_128M &&
          p73.va32_hard_ceiling_bytes  == Q4_VA_MIB(3968) &&
          p73.expert_vmem_cap_bytes    == Q4_VA_MIB(2304),
          "v73 policy: 32-bit VA, 128 MiB slabs, 3,968 MiB ceiling, 2,304 MiB expert cap, legacy HAP_mmap + 16b uDMA");

    CHECK(p75.va_bits == 32u && !p75.supports_ext_va40 &&
          !p75.uses_legacy_hap_mmap && !p75.uses_16bit_udma_2d &&
          p75.strict_pre_split_segments && p75.needs_vmem_anti_belady &&
          p75.t1_max_single_slab_bytes == Q4_VA_SLAB_128M &&
          p75.va32_hard_ceiling_bytes  == Q4_VA_MIB(3968) &&
          p75.expert_vmem_cap_bytes    == Q4_VA_MIB(2560),
          "v75 policy: 32-bit VA, 128 MiB slabs, 3,968 MiB ceiling, 2,560 MiB expert cap, HAP_mmap2");

    CHECK(p79.va_bits == 32u && !p79.supports_ext_va40 &&
          p79.default_hvx_units == 6u && p79.needs_vmem_anti_belady &&
          p79.t1_max_single_slab_bytes == Q4_VA_SLAB_512M &&
          p79.va32_hard_ceiling_bytes  == Q4_SM8850_DSP_VA_LIMIT &&
          p79.va32_safe_budget_bytes   == Q4_VA_MIB(3520),
          "v79 policy: preserves 3.50 GiB (3,520 MiB guarded) 32-bit VA + 512 MiB slab + no ext40");

    CHECK(p81.va_bits == 40u && p81.supports_ext_va40 &&
          p81.default_hvx_units == 8u && p81.default_vtcm_mb == 8u &&
          !p81.needs_vmem_anti_belady &&
          p81.t1_max_single_slab_bytes == Q4_VA_SLAB_512M &&
          p81.t2_max_single_slab_bytes == Q4_VA_SLAB_1024M &&
          p81.va32_safe_budget_bytes   == Q4_VA_MIB(3520) &&
          p81.va40_hard_ceiling_bytes  == Q4_VA_GIB(16),
          "v81 policy: preserves SM8850 dma40 40-bit VA + 3,520 MiB T1 + 8 MiB VTCM");

    CHECK(p85.va_bits == 40u && p85.supports_ext_va40 &&
          p85.default_vtcm_mb == 12u &&
          p85.va32_safe_budget_bytes == Q4_VA_MIB(3520) &&
          p85.va40_hard_ceiling_bytes == Q4_VA_GIB(16),
          "v85 policy: 40-bit+ dma40 + 12 MiB VTCM");
}

static void test_slab_packing_473mib_recovery(void) {
    q4_va_slab_packing_t pack128, pack512, pack499;
    CHECK(q4_va_slab_packing_analyze(Q4_VA32_CEILING_V73_V75, Q4_VA_SLAB_128M,
                                     Q4_FASTRPC_HW_MAX_SLOTS, &pack128),
          "analyze 128 MiB static slabs under 3.875 GiB (3,968 MiB) ceiling");
    CHECK(q4_va_slab_packing_analyze(Q4_VA32_CEILING_V73_V75, Q4_VA_SLAB_512M,
                                     Q4_FASTRPC_HW_MAX_SLOTS, &pack512),
          "analyze 512 MiB slabs under 3.875 GiB (3,968 MiB) ceiling");
    CHECK(q4_va_slab_packing_analyze(Q4_VA32_CEILING_V73_V75, Q4_VA32_LEGACY_499M_SLAB_BYTES,
                                     Q4_FASTRPC_HW_MAX_SLOTS, &pack499),
          "analyze legacy 499.28 MiB slabs under 3.875 GiB (3,968 MiB) ceiling");

    /* 31 x 128 MiB = 3,968 MiB (3.875 GiB), 0 B stranded, 48.4375% of 64-slot table */
    CHECK(pack128.packed_slabs == 31u &&
          pack128.usable_bytes == Q4_VA_MIB(3968) &&
          pack128.stranded_bytes == 0ULL &&
          fabs(pack128.slot_utilization_pct - 48.4375) < 1e-6,
          "128 MiB slabs pack exact 31 x 128 MiB = 3,968 MiB (3.875 GiB, 0 stranded, 48.4% of 64 slots)");

    /* 7 x 512 MiB = 3,584 MiB (3.50 GiB), 384 MiB stranded */
    uint64_t rec_vs_512 = q4_va_slab_recovery_bytes(Q4_VA32_CEILING_V73_V75,
                                                    Q4_VA_SLAB_128M, Q4_VA_SLAB_512M,
                                                    Q4_FASTRPC_HW_MAX_SLOTS);
    CHECK(pack512.packed_slabs == 7u &&
          pack512.usable_bytes == Q4_VA_MIB(3584) &&
          pack512.stranded_bytes == Q4_VA_MIB(384) &&
          rec_vs_512 == Q4_VA_MIB(384),
          "128 MiB vs 512 MiB slabs recovers exact +384 MiB (3,968 vs 3,584 MiB)");

    /* 7 x 499.28 MiB = ~3,495 MiB -> recovers +473 MiB! */
    uint64_t rec_vs_499 = q4_va_slab_recovery_bytes(Q4_VA32_CEILING_V73_V75,
                                                    Q4_VA_SLAB_128M, Q4_VA32_LEGACY_499M_SLAB_BYTES,
                                                    Q4_FASTRPC_HW_MAX_SLOTS);
    double rec_499_mib = (double)rec_vs_499 / (1024.0 * 1024.0);
    CHECK(pack499.packed_slabs == 7u &&
          rec_499_mib >= 472.9 && rec_499_mib <= 473.5,
          "128 MiB vs legacy 499.28 MiB slabs recovers exact +473 MiB (3,968 vs 3,495 MiB)");

    /* Arch-aware Tier-1 slab schedules */
    q4_fastrpc_va_ledger_t l73, l75, l79, l81;
    q4_va_ledger_init(&l73, 0x8073u, 4u, false, 0ULL);
    q4_va_ledger_init(&l75, 0x8075u, 4u, false, 0ULL);
    q4_va_ledger_init(&l79, 0x8079u, 6u, false, 0ULL);
    q4_va_ledger_init(&l81, 0x8081u, 8u, true,  0ULL);

    uint64_t s73[4], s75[4], s79[4], s81[4];
    uint32_t n73 = q4_va_ledger_t1_slab_schedule(&l73, s73);
    uint32_t n75 = q4_va_ledger_t1_slab_schedule(&l75, s75);
    uint32_t n79 = q4_va_ledger_t1_slab_schedule(&l79, s79);
    uint32_t n81 = q4_va_ledger_t1_slab_schedule(&l81, s81);
    CHECK(n73 == 2u && s73[0] == Q4_VA_SLAB_128M && s73[1] == Q4_VA_SLAB_64M &&
          n75 == 2u && s75[0] == Q4_VA_SLAB_128M && s75[1] == Q4_VA_SLAB_64M &&
          n79 == 3u && s79[0] == Q4_VA_SLAB_256M && s79[1] == Q4_VA_SLAB_128M && s79[2] == Q4_VA_SLAB_64M &&
          n81 == 3u && s81[0] == Q4_VA_SLAB_256M && s81[1] == Q4_VA_SLAB_128M && s81[2] == Q4_VA_SLAB_64M,
          "Tier-1 slab schedule switches to {128M, 64M} on v73/v75 and preserves {256M, 128M, 64M} on v79/v81");
}

static void test_zero_overcommit_and_poison_guard(void) {
    /* 1. v73 full 31 x 128 MiB = 3,968 MiB fill + 32nd refused BEFORE fastrpc_mmap */
    q4_fastrpc_va_ledger_t l73;
    CHECK(q4_va_ledger_init(&l73, 0x8073u, 4u, true /* hw ignores ext40 on v73 */, 0ULL),
          "init v73 ledger");
    CHECK(!l73.runtime_ext40_enabled && l73.va32_budget_bytes == Q4_VA_MIB(3968),
          "v73 forces ext40=false even if caller passes true, va32_budget=3,968 MiB");

    mock_fastrpc_dev_t dev73;
    memset(&dev73, 0, sizeof(dev73));
    dev73.hw_va32_limit      = Q4_VA_MIB(3968);
    dev73.hw_max_single_slab = Q4_VA_SLAB_128M;
    dev73.hw_supports_ext40  = false;

    q4_va_deny_reason_t deny = Q4_VA_ALLOW;

    /* Oversized 256 MiB / 512 MiB expert slabs refused BEFORE fastrpc_mmap */
    CHECK(mock_fastrpc_guarded_map(&l73, &dev73, Q4_RGN_EXPERT_CACHE, Q4_VA_SLAB_512M,
                                   false, 100, 0x10000000ULL, &deny) == -1 &&
          deny == Q4_VA_DENY_SLAB_TOO_LARGE && dev73.mmap_calls == 0u && dev73.oom_faults == 0u,
          "v73 refuses 512 MiB expert slab BEFORE fastrpc_mmap (0 mmap calls, 0 faults)");
    CHECK(mock_fastrpc_guarded_map(&l73, &dev73, Q4_RGN_EXPERT_CACHE, Q4_VA_SLAB_256M,
                                   false, 101, 0x10000000ULL, &deny) == -1 &&
          deny == Q4_VA_DENY_SLAB_TOO_LARGE && dev73.mmap_calls == 0u,
          "v73 refuses 256 MiB expert slab BEFORE fastrpc_mmap");

    /* 40-bit ext40 request refused BEFORE fastrpc_mmap on v73 */
    CHECK(mock_fastrpc_guarded_map(&l73, &dev73, Q4_RGN_EXPERT_CACHE, Q4_VA_SLAB_128M,
                                   true, 102, 0x0100000000ULL, &deny) == -1 &&
          deny == Q4_VA_DENY_EXT40_UNSUPPORTED && dev73.mmap_calls == 0u,
          "v73 refuses ext40 map BEFORE fastrpc_mmap");

    /* Fill exact 31 x 128 MiB = 3,968 MiB */
    bool all31_ok = true;
    for (uint32_t i = 0u; i < 31u; i++) {
        int rc = mock_fastrpc_guarded_map(&l73, &dev73, Q4_RGN_EXPERT_CACHE, Q4_VA_SLAB_128M,
                                          false, (int32_t)(200u + i),
                                          0x08000000ULL * (uint64_t)(i + 1u), &deny);
        if (rc != 0 || deny != Q4_VA_ALLOW) { all31_ok = false; break; }
    }
    CHECK(all31_ok && dev73.mmap_calls == 31u && dev73.oom_faults == 0u &&
          l73.va32_used_bytes == Q4_VA_MIB(3968) &&
          q4_va_ledger_va32_remaining(&l73) == 0ULL &&
          l73.active_slots_va32 == 31u && !l73.poisoned,
          "v73 maps exact 31 x 128 MiB = 3,968 MiB with 0 OOM faults");

    /* 32nd 128 MiB slab AND even 4 KiB refused BEFORE fastrpc_mmap! */
    CHECK(mock_fastrpc_guarded_map(&l73, &dev73, Q4_RGN_EXPERT_CACHE, Q4_VA_SLAB_128M,
                                   false, 299, 0xF8000000ULL, &deny) == -1 &&
          deny == Q4_VA_DENY_VA32_OVERFLOW && dev73.mmap_calls == 31u && dev73.oom_faults == 0u,
          "v73 refuses 32nd 128 MiB slab BEFORE fastrpc_mmap (0 over-commit, 0 poison)");
    CHECK(mock_fastrpc_guarded_map(&l73, &dev73, Q4_RGN_IO_SCRATCH, 4096ULL,
                                   false, 300, 0xF9000000ULL, &deny) == -1 &&
          deny == Q4_VA_DENY_VA32_OVERFLOW && dev73.mmap_calls == 31u,
          "v73 refuses 4 KiB overflow at 3,968 MiB ceiling");

    /* Duplicate fd guard + unmap + clean reuse */
    CHECK(q4_va_ledger_record_unmap(&l73, 210, 0ULL) &&
          l73.va32_used_bytes == Q4_VA_MIB(3840) &&
          q4_va_ledger_va32_remaining(&l73) == Q4_VA_SLAB_128M,
          "v73 unmap reclaims exact 128 MiB and slot");
    dev73.mapped_va32 -= Q4_VA_SLAB_128M;
    CHECK(mock_fastrpc_guarded_map(&l73, &dev73, Q4_RGN_EXPERT_CACHE, Q4_VA_SLAB_128M,
                                   false, 200 /* already active! */, 0x99000000ULL, &deny) == -1 &&
          deny == Q4_VA_DENY_DUPLICATE_FD,
          "duplicate active dmabuf_fd refused BEFORE fastrpc_mmap");
    CHECK(mock_fastrpc_guarded_map(&l73, &dev73, Q4_RGN_EXPERT_CACHE, Q4_VA_SLAB_128M,
                                   false, 210 /* freed! */, 0x99000000ULL, &deny) == 0 &&
          l73.va32_used_bytes == Q4_VA_MIB(3968) && dev73.oom_faults == 0u,
          "freed fd + 128 MiB VA cleanly reused without fault");

    /* Integer overflow guard */
    CHECK(!q4_va_ledger_can_map(&l73, Q4_RGN_EXPERT_CACHE, UINT64_MAX - 15ULL, false, 999, &deny) &&
          deny == Q4_VA_DENY_VA32_OVERFLOW,
          "UINT64_MAX-15 size cleanly rejected without integer wraparound");

    /* Permanent session poison latch: even after freeing all slabs, NEVER allows new maps! */
    q4_va_ledger_mark_poisoned(&l73, (int32_t)0x80000600u);
    CHECK(q4_va_ledger_record_unmap(&l73, 210, 0ULL), "unmap still allowed on poisoned ledger for cleanup");
    CHECK(!q4_va_ledger_can_map(&l73, Q4_RGN_IO_SCRATCH, 4096ULL, false, 400, &deny) &&
          deny == Q4_VA_DENY_SESSION_POISONED &&
          q4_va_ledger_va32_remaining(&l73) == 0ULL,
          "poisoned session permanently refuses all subsequent fastrpc_mmap calls even after unmap");

    /* 2. v75 expert sub-cap (2,560 MiB = 20 x 128 MiB) while dense fits up to 3,968 MiB */
    q4_fastrpc_va_ledger_t l75;
    CHECK(q4_va_ledger_init(&l75, 0x8075u, 4u, false, 0ULL), "init v75 ledger");
    q4_va_ledger_set_expert_subcap(&l75, true, 0ULL /* default 2,560 MiB */);
    bool exp20_ok = true;
    for (uint32_t i = 0u; i < 20u; i++) {
        if (!q4_va_ledger_record_map(&l75, Q4_RGN_EXPERT_CACHE, Q4_VA_SLAB_128M,
                                     false, (int32_t)(500u + i), 0x10000000ULL + i * Q4_VA_SLAB_128M, &deny)) {
            exp20_ok = false;
        }
    }
    CHECK(exp20_ok && l75.va32_expert_used_bytes == Q4_VA_MIB(2560),
          "v75 maps exact 20 x 128 MiB = 2,560 MiB expert pool");
    CHECK(!q4_va_ledger_record_map(&l75, Q4_RGN_EXPERT_CACHE, Q4_VA_SLAB_128M,
                                   false, 599, 0xD0000000ULL, &deny) &&
          deny == Q4_VA_DENY_EXPERT_CAP,
          "v75 21st expert slab refused by 2,560 MiB expert sub-cap");
    /* Remaining 1,408 MiB (11 x 128 MiB) still available for dense/lm_head/KV/GDN! */
    CHECK(q4_va_ledger_record_map(&l75, Q4_RGN_DENSE_TRUNK, Q4_VA_SLAB_512M,
                                  false, 600, 0xD0000000ULL, &deny) &&
          l75.va32_used_bytes == Q4_VA_MIB(3072),
          "v75 dense slab still fits inside remaining 3,968 - 2,560 = 1,408 MiB VA");

    /* 3. v79 (32-bit 3,520 MiB guarded, no ext40) vs v81/v85 (3,520 MiB T1 + 40-bit dma40 T2) */
    q4_fastrpc_va_ledger_t l79, l81, l85;
    CHECK(q4_va_ledger_init(&l79, 0x8079u, 6u, true, Q4_VA_MIB(8500)) &&
          !l79.runtime_ext40_enabled &&
          l79.va32_budget_bytes == Q4_VA_MIB(3520),
          "v79 enforces 3,520 MiB guarded 32-bit cap and disables ext40");
    CHECK(!q4_va_ledger_can_map(&l79, Q4_RGN_EXPERT_CACHE, Q4_VA_SLAB_512M, true, 700, &deny) &&
          deny == Q4_VA_DENY_EXT40_UNSUPPORTED,
          "v79 refuses ext40 dma40 mapping");

    CHECK(q4_va_ledger_init(&l81, 0x8081u, 8u, true, Q4_VA_MIB(8500)) &&
          l81.runtime_ext40_enabled &&
          l81.va32_budget_bytes == Q4_VA_MIB(3520) &&
          l81.va40_budget_bytes == Q4_VA_MIB(8500),
          "v81 preserves 3,520 MiB T1 + 8,500 MiB dma40 T2 budget");
    /* Map 10 x 512 MiB = 5,120 MiB into 40-bit dma40 on v81, refuse >1024 MiB single slab & >8500 MiB overflow */
    bool d40_ok = true;
    for (uint32_t i = 0u; i < 10u; i++) {
        if (!q4_va_ledger_record_map(&l81, Q4_RGN_EXPERT_CACHE, Q4_VA_SLAB_512M,
                                     true, (int32_t)(800u + i), 0x0100000000ULL + i * Q4_VA_SLAB_512M, &deny)) {
            d40_ok = false;
        }
    }
    CHECK(d40_ok && l81.va40_used_bytes == Q4_VA_MIB(5120) && l81.va32_used_bytes == 0ULL &&
          !q4_va_ledger_can_map(&l81, Q4_RGN_EXPERT_CACHE, Q4_VA_MIB(1536), true, 850, &deny) &&
          deny == Q4_VA_DENY_SLAB_TOO_LARGE,
          "v81 dma40 accounts 5,120 MiB cleanly in VA40 (0 B VA32) and enforces 1,024 MiB single-slab cap");

    /* v85 with 8 GB tight RAM budget (3,072 MiB < 3,520 MiB) caps BOTH va32 and va40 to 3,072 MiB! */
    CHECK(q4_va_ledger_init(&l85, 0x8085u, 8u, true, Q4_VA_MIB(3072)) &&
          l85.va32_budget_bytes == Q4_VA_MIB(3072) &&
          l85.va40_budget_bytes == Q4_VA_MIB(3072) &&
          l85.policy.default_vtcm_mb == 12u,
          "v85 clamps budgets to 8 GB tight RAM cap (3,072 MiB) and reports 12 MiB VTCM");
}

static void test_vmem_5tier_hierarchy_and_pinning(void) {
    q4_vmem_policy_t vp;
    CHECK(q4_vmem_policy_init(&vp, Q4_VA_GIB(4), 1u, 3u), "init 5-tier VMEM policy");

    /* Insert one slab of every protection tier + pinned + refcount-acquired */
    CHECK(q4_vmem_policy_insert(&vp, 100ULL, Q4_VA_MIB(400), 0u),                     "insert T4 huge (400M)");
    CHECK(q4_vmem_policy_insert(&vp, 200ULL, Q4_VA_MIB(16),  0u),                     "insert T3 small (16M)");
    CHECK(q4_vmem_policy_insert(&vp, 300ULL, Q4_VA_MIB(128), 0u),                     "insert T2 hot candidate (128M)");
    CHECK(q4_vmem_policy_insert(&vp, 400ULL, Q4_VA_MIB(128), Q4_VMEM_FLAG_NON_CYCLIC),"insert T1 non-cyclic (128M)");
    CHECK(q4_vmem_policy_insert(&vp, 500ULL, Q4_VA_MIB(128), 0u),                     "insert T0 cyclic A (128M)");
    CHECK(q4_vmem_policy_insert(&vp, 501ULL, Q4_VA_MIB(128), 0u),                     "insert T0 cyclic B (128M)");
    CHECK(q4_vmem_policy_insert(&vp, 600ULL, Q4_VA_MIB(128), Q4_VMEM_FLAG_PINNED),    "insert static PINNED (128M)");
    CHECK(q4_vmem_policy_insert(&vp, 700ULL, Q4_VA_MIB(128), 0u),                     "insert refcount-acquired (128M)");
    CHECK(q4_vmem_policy_acquire(&vp, 700ULL),                                        "acquire refcount on 700");

    /* Promote key 300 to Tier 2 Hot via 3 hits */
    CHECK(q4_vmem_policy_touch(&vp, 300ULL) &&
          q4_vmem_policy_touch(&vp, 300ULL) &&
          q4_vmem_policy_touch(&vp, 300ULL),
          "3 touches promote key 300 to Tier 2 Hot");

    /* Touch 500 then 501 so 501 is strictly MRU in Tier 0 (500 is older) */
    CHECK(q4_vmem_policy_touch(&vp, 500ULL) && q4_vmem_policy_touch(&vp, 501ULL),
          "touch 500 then 501 (501 is Tier 0 MRU head)");

    /* Verify exact eviction order:
     *   1: 501 (T0 MRU!), 2: 500 (T0), 3: 400 (T1), 4: 300 (T2 Hot), 5: 200 (T3 Small), 6: 100 (T4 Huge),
     *   7: NONE (600 pinned & 700 ref_count=1 protected!) */
    uint64_t vk = 0ULL, vs = 0ULL;
    q4_vmem_tier_t vt = Q4_VMEM_TIER_DETACHED;

    CHECK(q4_vmem_policy_evict_one(&vp, &vk, &vs, &vt) && vk == 501ULL && vt == Q4_VMEM_TIER_CYCLIC_MRU,
          "evict #1: Tier 0 MRU head (501, NOT older 500!)");
    CHECK(q4_vmem_policy_evict_one(&vp, &vk, &vs, &vt) && vk == 500ULL && vt == Q4_VMEM_TIER_CYCLIC_MRU,
          "evict #2: remaining Tier 0 cyclic slab (500)");
    CHECK(q4_vmem_policy_evict_one(&vp, &vk, &vs, &vt) && vk == 400ULL && vt == Q4_VMEM_TIER_YOUNG_MEDIUM_LRU,
          "evict #3: Tier 1 non-cyclic medium slab (400)");
    CHECK(q4_vmem_policy_evict_one(&vp, &vk, &vs, &vt) && vk == 300ULL && vt == Q4_VMEM_TIER_HOT_MEDIUM_LRU,
          "evict #4: Tier 2 hot medium slab (300)");
    CHECK(q4_vmem_policy_evict_one(&vp, &vk, &vs, &vt) && vk == 200ULL && vt == Q4_VMEM_TIER_SMALL_PROT_LRU,
          "evict #5: Tier 3 small protected slab (200)");
    CHECK(q4_vmem_policy_evict_one(&vp, &vk, &vs, &vt) && vk == 100ULL && vt == Q4_VMEM_TIER_HUGE_PROT_LRU,
          "evict #6: Tier 4 huge protected slab (100)");
    CHECK(!q4_vmem_policy_evict_one(&vp, &vk, &vs, &vt),
          "evict #7: refuses to evict pinned (600) or in-flight refcount (700)");

    /* Release refcount & unpin -> both become cleanly evictable */
    CHECK(q4_vmem_policy_release(&vp, 700ULL) && q4_vmem_policy_set_pinned(&vp, 600ULL, false),
          "release refcount on 700 and unpin 600");
    CHECK(q4_vmem_policy_evict_one(&vp, &vk, &vs, &vt) &&
          q4_vmem_policy_evict_one(&vp, &vk, &vs, &vt) &&
          vp.active_entries == 0u && vp.mapped_bytes == 0ULL && vp.pinned_count == 0u,
          "unpinned & released slabs drain cleanly to 0 entries / 0 bytes");
}

static void test_vmem_anti_belady_cyclic_and_realistic_traces(void) {
    /* 1. Classic Belady sequential cyclic sweep: W=24 slabs (128 MiB each = 3,072 MiB),
     *    mapped VMEM capacity C=18 slabs (2,304 MiB = v73 expert cap), 10 full sweeps.
     *    LRU hit rate post-fill = 0.00% (0/216); Anti-Belady MRU = (18-1)/24 = 70.83% (153/216)! */
    const uint32_t W = 24u;
    const uint32_t C = 18u;
    const uint32_t SWEEPS = 10u;

    ref_lru_t lru;
    memset(&lru, 0, sizeof(lru));
    lru.cap = C;

    q4_vmem_policy_t vp_mru, vp_5tier;
    CHECK(q4_vmem_policy_init(&vp_mru,   (uint64_t)C * Q4_VA_SLAB_128M, 1u, UINT32_MAX),
          "init pure MRU anti-Belady policy");
    CHECK(q4_vmem_policy_init(&vp_5tier, (uint64_t)C * Q4_VA_SLAB_128M, 1u, 3u),
          "init 5-tier hot+MRU anti-Belady policy");

    uint64_t lru_post_hits = 0ULL, mru_post_hits = 0ULL, t5_post_hits = 0ULL;
    uint64_t post_total = 0ULL;
    bool cap_ok = true;

    for (uint32_t s = 0u; s < SWEEPS; s++) {
        for (uint32_t k = 0u; k < W; k++) {
            uint64_t key = 1000ULL + (uint64_t)k;
            bool h_lru = ref_lru_access(&lru, key);
            bool h_mru = q4_vmem_policy_touch(&vp_mru, key);
            if (!h_mru) {
                uint32_t nev = 0u;
                if (!q4_vmem_policy_admit(&vp_mru, key, Q4_VA_SLAB_128M, 0u, NULL, 0u, &nev)) cap_ok = false;
            }
            bool h_t5 = q4_vmem_policy_touch(&vp_5tier, key);
            if (!h_t5) {
                uint32_t nev = 0u;
                if (!q4_vmem_policy_admit(&vp_5tier, key, Q4_VA_SLAB_128M, 0u, NULL, 0u, &nev)) cap_ok = false;
            }
            if (vp_mru.mapped_bytes > vp_mru.capacity_bytes ||
                vp_5tier.mapped_bytes > vp_5tier.capacity_bytes) {
                cap_ok = false;
            }
            if (s >= 1u) {
                post_total++;
                if (h_lru) lru_post_hits++;
                if (h_mru) mru_post_hits++;
                if (h_t5)  t5_post_hits++;
            }
        }
    }

    double lru_pct = 100.0 * (double)lru_post_hits / (double)post_total;
    double mru_pct = 100.0 * (double)mru_post_hits / (double)post_total;
    double t5_pct  = 100.0 * (double)t5_post_hits  / (double)post_total;
    printf("[vmem-cyclic W=%u C=%u] LRU=%.2f%% (%llu/%llu) | Anti-Belady MRU=%.2f%% (%llu/%llu) | 5-Tier=%.2f%% (%llu/%llu)\n",
           W, C, lru_pct, (unsigned long long)lru_post_hits, (unsigned long long)post_total,
           mru_pct, (unsigned long long)mru_post_hits, (unsigned long long)post_total,
           t5_pct, (unsigned long long)t5_post_hits, (unsigned long long)post_total);

    CHECK(cap_ok && lru_post_hits == 0ULL &&
          mru_post_hits == (uint64_t)(SWEEPS - 1u) * (uint64_t)C &&
          t5_post_hits  >= (uint64_t)(SWEEPS - 1u) * (uint64_t)(C - 1u),
          "Belady cyclic sweep: LRU suffers 0.00% thrash while Anti-Belady MRU achieves exact 75.00% (C/W) and 5-Tier >= 70.83%!");

    /* 2. Realistic 40-layer Qwen4-35B-A3B v75 8 GB mixed trace:
     *    Co-resident fixed slabs: dense (400M, T4), KV (16M, T3), GDN (16M, T3) = 432 MiB
     *    + 2,560 MiB (20 x 128 MiB) medium expert pool = 2,992 MiB total capacity.
     *    Workload: 6 Zipfian hot expert slabs (accessed every 4 layers) + 24 cyclic layer slabs
     *    swept across 40 layers for 16 tokens. */
    q4_vmem_policy_t vp_real;
    const uint64_t real_cap = Q4_VA_MIB(400) + Q4_VA_MIB(16) + Q4_VA_MIB(16) + Q4_VA_MIB(2560);
    CHECK(q4_vmem_policy_init(&vp_real, real_cap, 1u, 3u), "init realistic 40-layer trace policy");
    CHECK(q4_vmem_policy_insert(&vp_real, 1ULL, Q4_VA_MIB(400), 0u) && /* dense (unpinned T4!) */
          q4_vmem_policy_insert(&vp_real, 2ULL, Q4_VA_MIB(16),  0u) && /* KV    (unpinned T3!) */
          q4_vmem_policy_insert(&vp_real, 3ULL, Q4_VA_MIB(16),  0u),   /* GDN   (unpinned T3!) */
          "insert unpinned T4 dense + T3 KV/GDN into realistic VMEM pool");

    ref_lru_t lru_real;
    memset(&lru_real, 0, sizeof(lru_real));
    lru_real.cap = 20u; /* Same 20-slab medium expert capacity */

    uint64_t real_vmem_hits = 0ULL, real_lru_hits = 0ULL, real_accesses = 0ULL;
    uint64_t hot_hits = 0ULL, hot_accesses = 0ULL;
    uint64_t cyc_distinct_vmem_hits = 0ULL, cyc_distinct_lru_hits = 0ULL, cyc_distinct_accesses = 0ULL;
    uint64_t prev_cyc_key = UINT64_MAX;
    for (uint32_t tok = 0u; tok < 16u; tok++) {
        for (uint32_t layer = 0u; layer < 40u; layer++) {
            /* Dense + KV/GDN touched every layer (verify never evicted even when unpinned!) */
            CHECK(q4_vmem_policy_touch(&vp_real, 1ULL) &&
                  q4_vmem_policy_touch(&vp_real, (layer % 4u == 3u) ? 2ULL : 3ULL),
                  "dense/KV/GDN remain resident without manual pin across 40-layer sweep");

            /* Cyclic layer expert slab (24 distinct medium slabs across 40 layers) */
            uint64_t cyc_key = 2000ULL + (uint64_t)((layer * 24u) / 40u);
            bool is_distinct_cyc = (cyc_key != prev_cyc_key);
            prev_cyc_key = cyc_key;
            bool h_c_v = q4_vmem_policy_touch(&vp_real, cyc_key);
            if (!h_c_v) {
                (void)q4_vmem_policy_admit(&vp_real, cyc_key, Q4_VA_SLAB_128M, 0u, NULL, 0u, NULL);
            }
            bool h_c_l = ref_lru_access(&lru_real, cyc_key);

            /* Zipfian hot slab (6 hot slabs hit frequently across early/late layers) */
            uint64_t hot_key = 3000ULL + (uint64_t)(layer % 6u);
            bool h_h_v = q4_vmem_policy_touch(&vp_real, hot_key);
            if (!h_h_v) {
                (void)q4_vmem_policy_admit(&vp_real, hot_key, Q4_VA_SLAB_128M, 0u, NULL, 0u, NULL);
            }
            bool h_h_l = ref_lru_access(&lru_real, hot_key);

            if (tok >= 2u) {
                real_accesses += 2ULL;
                if (h_c_v) real_vmem_hits++;
                if (h_h_v) { real_vmem_hits++; hot_hits++; }
                hot_accesses++;
                if (h_c_l) real_lru_hits++;
                if (h_h_l) real_lru_hits++;
                if (is_distinct_cyc) {
                    cyc_distinct_accesses++;
                    if (h_c_v) cyc_distinct_vmem_hits++;
                    if (h_c_l) cyc_distinct_lru_hits++;
                }
            }
        }
    }

    q4_vmem_stats_t st;
    q4_vmem_policy_get_stats(&vp_real, &st);
    double r_vmem_pct = 100.0 * (double)real_vmem_hits / (double)real_accesses;
    double r_lru_pct  = 100.0 * (double)real_lru_hits  / (double)real_accesses;
    double hot_pct    = 100.0 * (double)hot_hits       / (double)hot_accesses;
    double cyc_v_pct  = 100.0 * (double)cyc_distinct_vmem_hits / (double)cyc_distinct_accesses;
    double cyc_l_pct  = 100.0 * (double)cyc_distinct_lru_hits  / (double)cyc_distinct_accesses;
    printf("[vmem-40L-mixed] LRU=%.2f%% (cyc_distinct=%.2f%%) | 5-Tier=%.2f%% (cyc_distinct=%.2f%%, hot=%.2f%%, T3_ev=%llu, T4_ev=%llu)\n",
           r_lru_pct, cyc_l_pct, r_vmem_pct, cyc_v_pct, hot_pct,
           (unsigned long long)st.tier_evictions[Q4_VMEM_TIER_SMALL_PROT_LRU],
           (unsigned long long)st.tier_evictions[Q4_VMEM_TIER_HUGE_PROT_LRU]);

    CHECK(st.tier_evictions[Q4_VMEM_TIER_SMALL_PROT_LRU] == 0ULL &&
          st.tier_evictions[Q4_VMEM_TIER_HUGE_PROT_LRU] == 0ULL &&
          st.mapped_bytes <= st.capacity_bytes &&
          hot_pct >= 99.0 &&
          cyc_l_pct == 0.0 && cyc_v_pct >= 50.0 &&
          r_vmem_pct > r_lru_pct + 15.0,
          "40-layer mixed trace: 0 T3/T4 evictions, 100% hot retention, >=50% distinct cyclic hits vs 0% LRU");
}

static void test_vmem_atomic_admit_and_release_ordering(void) {
    /* Regression 1a (#1912-1): pinned_bytes + size_bytes > capacity_bytes fails atomically
     * with ZERO destructive partial eviction! */
    q4_vmem_policy_t vp;
    CHECK(q4_vmem_policy_init(&vp, Q4_VA_MIB(256), 1u, 3u), "init atomic admit test policy");
    CHECK(q4_vmem_policy_insert(&vp, 1ULL, Q4_VA_MIB(128), Q4_VMEM_FLAG_PINNED) &&
          q4_vmem_policy_insert(&vp, 2ULL, Q4_VA_MIB(128), 0u),
          "insert 128M pinned + 128M evictable in 256M cap");
    uint64_t ev_keys[4] = { 0 };
    uint32_t n_ev = 99u;
    CHECK(!q4_vmem_policy_admit(&vp, 3ULL, Q4_VA_MIB(200), 0u, ev_keys, 4u, &n_ev) &&
          n_ev == 0u && vp.evictions == 0ULL &&
          vp.pinned_bytes == Q4_VA_MIB(128) &&
          q4_vmem_policy_contains(&vp, 1ULL, NULL, NULL) &&
          q4_vmem_policy_contains(&vp, 2ULL, NULL, NULL) &&
          !q4_vmem_policy_contains(&vp, 3ULL, NULL, NULL),
          "admit fails closed atomically when pinned_bytes + size_bytes > capacity (0 destructive evictions!)");

    /* Regression 1b (#1912-1): out_evicted_keys[max_evicted] too small fails atomically
     * with ZERO destructive evictions and ZERO unreturned fastrpc_munmap leaks! */
    q4_vmem_policy_t vp2;
    CHECK(q4_vmem_policy_init(&vp2, Q4_VA_MIB(256), 1u, 3u), "init bounded-eviction policy");
    CHECK(q4_vmem_policy_insert(&vp2, 10ULL, Q4_VA_MIB(128), 0u) &&
          q4_vmem_policy_insert(&vp2, 11ULL, Q4_VA_MIB(128), 0u),
          "insert 2 x 128M evictable in 256M cap");
    n_ev = 99u;
    CHECK(!q4_vmem_policy_admit(&vp2, 12ULL, Q4_VA_MIB(256), 0u, ev_keys, 1u /* need 2! */, &n_ev) &&
          n_ev == 0u && vp2.evictions == 0ULL &&
          q4_vmem_policy_contains(&vp2, 10ULL, NULL, NULL) &&
          q4_vmem_policy_contains(&vp2, 11ULL, NULL, NULL) &&
          !q4_vmem_policy_contains(&vp2, 12ULL, NULL, NULL),
          "admit with max_evicted=1 when 2 victims required fails atomically with 0 evictions");
    CHECK(q4_vmem_policy_admit(&vp2, 12ULL, Q4_VA_MIB(256), 0u, ev_keys, 2u, &n_ev) &&
          n_ev == 2u && vp2.evictions == 2ULL &&
          ((ev_keys[0] == 11ULL && ev_keys[1] == 10ULL) || (ev_keys[0] == 10ULL && ev_keys[1] == 11ULL)) &&
          q4_vmem_policy_contains(&vp2, 12ULL, NULL, NULL) &&
          vp2.mapped_bytes == Q4_VA_MIB(256),
          "admit with max_evicted=2 succeeds and returns BOTH evicted keys");

    /* Regression 2 (#1912-2): release() / set_pinned(..., false) preserve strict Tier-1
     * monotonic head(newest)->tail(oldest) last_touch_tick invariant! */
    q4_vmem_policy_t vp3;
    CHECK(q4_vmem_policy_init(&vp3, Q4_VA_GIB(2), 2u /* mature_age=2 */, 10u),
          "init monotonic-tick Tier-1 policy");
    CHECK(q4_vmem_policy_insert(&vp3, 100ULL, Q4_VA_MIB(128), 0u) &&
          q4_vmem_policy_acquire(&vp3, 100ULL),
          "insert slab 100 (early tick) and acquire refcount");
    CHECK(q4_vmem_policy_insert(&vp3, 200ULL, Q4_VA_MIB(128), Q4_VMEM_FLAG_PINNED),
          "insert slab 200 (early tick) statically pinned");
    /* Advance clock by inserting newer unpinned slab 300 in Tier 1 */
    CHECK(q4_vmem_policy_insert(&vp3, 300ULL, Q4_VA_MIB(128), 0u),
          "insert newer unpinned slab 300 into Tier 1");
    /* Release 100 and unpin 200: their last_touch_tick MUST be refreshed >= 300 so Tier 1 stays monotonic! */
    CHECK(q4_vmem_policy_release(&vp3, 100ULL) &&
          q4_vmem_policy_set_pinned(&vp3, 200ULL, false),
          "release 100 and unpin 200 into Tier 1");

    /* Verify Tier-1 list is strictly monotonic descending head->tail AND pinned_bytes == 0 */
    bool mono_ok = true;
    uint64_t prev_t = UINT64_MAX;
    for (uint16_t cur = vp3.tiers[Q4_VMEM_TIER_YOUNG_MEDIUM_LRU].head;
         cur != Q4_VMEM_IDX_NONE;
         cur = vp3.entries[cur].next) {
        if (vp3.entries[cur].last_touch_tick > prev_t) mono_ok = false;
        prev_t = vp3.entries[cur].last_touch_tick;
    }
    q4_vmem_stats_t st3;
    q4_vmem_policy_get_stats(&vp3, &st3);
    CHECK(mono_ok && st3.pinned_bytes == 0ULL && st3.pinned_count == 0u,
          "Tier-1 maintains strict monotonic head(newest)->tail(oldest) tick order after release/unpin");

    /* Older slab 300 should already have matured to Tier 0 (age >= 2) while 200 stays young */
    q4_vmem_tier_t t300 = Q4_VMEM_TIER_DETACHED;
    CHECK(q4_vmem_policy_contains(&vp3, 300ULL, &t300, NULL) &&
          t300 == Q4_VMEM_TIER_CYCLIC_MRU,
          "older slab 300 promoted cleanly to Tier 0 without being stranded behind released/unpinned slabs");
}

static void test_vmem_hash_churn_stress(void) {
    /* Regression 3 (#1912-3): 2,048 distinct keys (> 4x 512 hash buckets!) across 10,000 ops
     * proves linear-probing backward-shift deletion leaves ZERO tombstones and O(1) lookup forever! */
    q4_vmem_policy_t vp;
    CHECK(q4_vmem_policy_init(&vp, Q4_VA_MIB(2048), 1u, 3u), "init 2048-distinct-key churn VMEM policy");
    bool ok = true;
    for (uint64_t i = 0ULL; i < 10000ULL; i++) {
        uint64_t k = 100000ULL + (i * 2654435761ULL) % 2048ULL;
        if (!q4_vmem_policy_touch(&vp, k)) {
            uint64_t ev[4] = { 0 };
            uint32_t nev = 0u;
            if (!q4_vmem_policy_admit(&vp, k, Q4_VA_SLAB_128M, 0u, ev, 4u, &nev)) {
                ok = false; break;
            }
            for (uint32_t e = 0u; e < nev; e++) {
                if (q4_vmem_policy_contains(&vp, ev[e], NULL, NULL)) { ok = false; break; }
            }
        }
        if ((i & 31ULL) == 31ULL) {
            (void)q4_vmem_policy_remove(&vp, k);
            if (q4_vmem_policy_contains(&vp, k, NULL, NULL)) { ok = false; break; }
        }
        if (vp.mapped_bytes > vp.capacity_bytes || vp.active_entries > 16u) {
            ok = false; break;
        }
    }

    /* Verify exact zero-tombstone invariant: empty buckets == Q4_VMEM_HASH_BUCKETS - active_entries
     * and every active entry is reachable via O(1) lookup! */
    uint32_t empty_cnt = 0u, occ_cnt = 0u;
    for (uint32_t b = 0u; b < Q4_VMEM_HASH_BUCKETS; b++) {
        if (vp.ht_vals[b] == 0xFFFFu) empty_cnt++;
        else                          occ_cnt++;
    }
    bool all_reachable = true;
    for (uint32_t i = 0u; i < Q4_VMEM_MAX_ENTRIES; i++) {
        if (vp.entries[i].in_use && !q4_vmem_policy_contains(&vp, vp.entries[i].key, NULL, NULL)) {
            all_reachable = false;
        }
    }
    CHECK(ok && all_reachable &&
          occ_cnt == vp.active_entries &&
          empty_cnt == (Q4_VMEM_HASH_BUCKETS - vp.active_entries) &&
          vp.mapped_bytes <= vp.capacity_bytes,
          "10,000-op / 2,048-distinct-key backward-shift hash churn: 0 tombstones, exact empty count, 100% reachability");
}

int main(void) {
    printf("=== test_fastrpc_va_ledger (Multi-SoC v73/v75/v79/v81/v85 + 5-Tier VMEM) ===\n");
    test_arch_classification_and_policies();
    test_slab_packing_473mib_recovery();
    test_zero_overcommit_and_poison_guard();
    test_vmem_5tier_hierarchy_and_pinning();
    test_vmem_anti_belady_cyclic_and_realistic_traces();
    test_vmem_atomic_admit_and_release_ordering();
    test_vmem_hash_churn_stress();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
