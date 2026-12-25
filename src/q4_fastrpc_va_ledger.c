/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_fastrpc_va_ledger.c — Deterministic Arch-Aware FastRPC VA Ledger &
 *                          5-Tier O(1) MRU Anti-Belady VMEM Eviction Policy
 */

#include "q4_fastrpc_va_ledger.h"

#include <string.h>

#define Q4_VMEM_HT_EMPTY     0xFFFFu

static inline uint64_t va_align_up_4k(uint64_t n) {
    if (n == 0ULL) return 0ULL;
    if (n > UINT64_MAX - (Q4_VA_PAGE_BYTES - 1ULL)) return UINT64_MAX;
    return (n + (Q4_VA_PAGE_BYTES - 1ULL)) & ~(Q4_VA_PAGE_BYTES - 1ULL);
}

/* =========================================================================
 * Architecture Classification & Policy Table
 * ========================================================================= */

q4_va_arch_id_t q4_va_arch_classify(uint32_t arch_ver, uint32_t hvx_128b_units) {
    if (arch_ver == 0u) {
        if (hvx_128b_units == 6u) return Q4_VA_ARCH_V79;
        if (hvx_128b_units == 4u) return Q4_VA_ARCH_V75;
        if (hvx_128b_units == 2u) return Q4_VA_ARCH_V73;
        return Q4_VA_ARCH_V81;
    }

    if (arch_ver < 100u) {
        /* Plain decimal Hexagon arch revision (e.g., 73, 75, 79, 81, 83, 85) */
        if (arch_ver == 73u) return Q4_VA_ARCH_V73;
        if (arch_ver == 75u) return Q4_VA_ARCH_V75;
        if (arch_ver == 79u) return Q4_VA_ARCH_V79;
        if (arch_ver >= 85u) return Q4_VA_ARCH_V85;
        if (arch_ver >= 81u) return Q4_VA_ARCH_V81;
        return Q4_VA_ARCH_UNKNOWN;
    }

    /* FastRPC BCD/hex ARCH_VER (e.g., 0x73/0x8073, 0x75/0x8075, 0x79/0x8079, 0x81/0x8081, 0x8083, 0x8085) */
    const uint32_t lo = arch_ver & 0xFFu;
    if (lo == 0x73u) return Q4_VA_ARCH_V73;
    if (lo == 0x75u) return Q4_VA_ARCH_V75;
    if (lo == 0x79u) return Q4_VA_ARCH_V79;
    if (lo >= 0x85u) return Q4_VA_ARCH_V85;
    if (lo >= 0x81u) return Q4_VA_ARCH_V81;
    return Q4_VA_ARCH_UNKNOWN;
}

bool q4_va_arch_policy_get(q4_va_arch_id_t arch_id, q4_va_arch_policy_t *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));

    switch (arch_id) {
        case Q4_VA_ARCH_V73:
            out->arch_id                   = Q4_VA_ARCH_V73;
            out->canonical_arch_ver        = 0x8073u;
            out->arch_name                 = "hexagon-v73";
            out->skel_name                 = "libq4_dsp_skel_v73.so";
            out->default_hvx_units         = 4u;
            out->default_vtcm_mb           = 8u;
            out->va_bits                   = 32u;
            out->supports_ext_va40         = false;
            out->uses_legacy_hap_mmap      = true;
            out->uses_16bit_udma_2d        = true;
            out->needs_vmem_anti_belady    = true;
            out->strict_pre_split_segments = true;
            out->max_fastrpc_slots         = Q4_FASTRPC_HW_MAX_SLOTS;
            out->max_static_expert_slabs   = Q4_VA32_V73_V75_MAX_SLABS; /* 31 slabs = 48.4% of 64 */
            out->t1_expert_slab_bytes      = Q4_VA_SLAB_128M;
            out->t1_max_single_slab_bytes  = Q4_VA_SLAB_128M;
            out->t1_max_segment_slab_bytes = Q4_VA_SLAB_512M; /* single unsplittable tensor (e.g. lm_head) < 2 GiB */
            out->t2_max_single_slab_bytes  = Q4_VA_SLAB_128M;
            out->va32_hard_ceiling_bytes   = Q4_VA32_CEILING_V73_V75; /* 3,968 MiB = 3.875 GiB */
            out->va32_safe_budget_bytes    = Q4_VA32_CEILING_V73_V75;
            out->expert_vmem_cap_bytes     = Q4_VA_EXPERT_CAP_V73;    /* 2,304 MiB (18 x 128 MiB) */
            out->va40_hard_ceiling_bytes   = 0ULL;
            return true;

        case Q4_VA_ARCH_V75:
            out->arch_id                   = Q4_VA_ARCH_V75;
            out->canonical_arch_ver        = 0x8075u;
            out->arch_name                 = "hexagon-v75";
            out->skel_name                 = "libq4_dsp_skel_v75.so";
            out->default_hvx_units         = 4u;
            out->default_vtcm_mb           = 8u;
            out->va_bits                   = 32u;
            out->supports_ext_va40         = false;
            out->uses_legacy_hap_mmap      = false;
            out->uses_16bit_udma_2d        = false;
            out->needs_vmem_anti_belady    = true;
            out->strict_pre_split_segments = true;
            out->max_fastrpc_slots         = Q4_FASTRPC_HW_MAX_SLOTS;
            out->max_static_expert_slabs   = Q4_VA32_V73_V75_MAX_SLABS; /* 31 slabs = 48.4% of 64 */
            out->t1_expert_slab_bytes      = Q4_VA_SLAB_128M;
            out->t1_max_single_slab_bytes  = Q4_VA_SLAB_128M;
            out->t1_max_segment_slab_bytes = Q4_VA_SLAB_512M;
            out->t2_max_single_slab_bytes  = Q4_VA_SLAB_128M;
            out->va32_hard_ceiling_bytes   = Q4_VA32_CEILING_V73_V75; /* 3,968 MiB = 3.875 GiB */
            out->va32_safe_budget_bytes    = Q4_VA32_CEILING_V73_V75;
            out->expert_vmem_cap_bytes     = Q4_VA_EXPERT_CAP_V75;    /* 2,560 MiB (20 x 128 MiB) */
            out->va40_hard_ceiling_bytes   = 0ULL;
            return true;

        case Q4_VA_ARCH_V79:
            out->arch_id                   = Q4_VA_ARCH_V79;
            out->canonical_arch_ver        = 0x8079u;
            out->arch_name                 = "hexagon-v79";
            out->skel_name                 = "libq4_dsp_skel_v79.so";
            out->default_hvx_units         = 6u;
            out->default_vtcm_mb           = 8u;
            out->va_bits                   = 32u;
            out->supports_ext_va40         = false; /* SM8750 CDSP MMU lacks desc_type=10 EXT_VA40 */
            out->uses_legacy_hap_mmap      = false;
            out->uses_16bit_udma_2d        = false;
            out->needs_vmem_anti_belady    = true;
            out->strict_pre_split_segments = false;
            out->max_fastrpc_slots         = Q4_FASTRPC_HW_MAX_SLOTS;
            out->max_static_expert_slabs   = Q4_MAX_MEM_REGIONS;
            out->t1_expert_slab_bytes      = Q4_VA_SLAB_256M;
            out->t1_max_single_slab_bytes  = Q4_VA_SLAB_512M;
            out->t1_max_segment_slab_bytes = Q4_VA32_HAP_MMAP_MAX_BYTES;
            out->t2_max_single_slab_bytes  = Q4_VA_SLAB_512M;
            out->va32_hard_ceiling_bytes   = Q4_VA32_CEILING_FLAGSHIP;     /* 3,584 MiB = 3.50 GiB */
            out->va32_safe_budget_bytes    = Q4_VA32_SAFE_BUDGET_FLAGSHIP; /* 3,520 MiB */
            out->expert_vmem_cap_bytes     = Q4_VA_EXPERT_CAP_V79;
            out->va40_hard_ceiling_bytes   = 0ULL;
            return true;

        case Q4_VA_ARCH_V81:
            out->arch_id                   = Q4_VA_ARCH_V81;
            out->canonical_arch_ver        = 0x8081u;
            out->arch_name                 = "hexagon-v81";
            out->skel_name                 = "libq4_dsp_skel.so";
            out->default_hvx_units         = 8u;
            out->default_vtcm_mb           = 8u;
            out->va_bits                   = 40u;
            out->supports_ext_va40         = true;
            out->uses_legacy_hap_mmap      = false;
            out->uses_16bit_udma_2d        = false;
            out->needs_vmem_anti_belady    = false;
            out->strict_pre_split_segments = false;
            out->max_fastrpc_slots         = Q4_FASTRPC_HW_MAX_SLOTS;
            out->max_static_expert_slabs   = Q4_MAX_MEM_REGIONS;
            out->t1_expert_slab_bytes      = Q4_VA_SLAB_256M;
            out->t1_max_single_slab_bytes  = Q4_VA_SLAB_512M;
            out->t1_max_segment_slab_bytes = Q4_VA32_HAP_MMAP_MAX_BYTES;
            out->t2_max_single_slab_bytes  = Q4_VA_SLAB_1024M;
            out->va32_hard_ceiling_bytes   = Q4_VA32_CEILING_FLAGSHIP;     /* 3,584 MiB = 3.50 GiB */
            out->va32_safe_budget_bytes    = Q4_VA32_SAFE_BUDGET_FLAGSHIP; /* 3,520 MiB */
            out->expert_vmem_cap_bytes     = Q4_VA_EXPERT_CAP_V81_V85;
            out->va40_hard_ceiling_bytes   = Q4_VA40_HARD_CEILING_BYTES;   /* 16 GiB */
            return true;

        case Q4_VA_ARCH_V85:
            out->arch_id                   = Q4_VA_ARCH_V85;
            out->canonical_arch_ver        = 0x8085u;
            out->arch_name                 = "hexagon-v85";
            out->skel_name                 = "libq4_dsp_skel_v85.so";
            out->default_hvx_units         = 8u;
            out->default_vtcm_mb           = 12u;
            out->va_bits                   = 40u;
            out->supports_ext_va40         = true;
            out->uses_legacy_hap_mmap      = false;
            out->uses_16bit_udma_2d        = false;
            out->needs_vmem_anti_belady    = false;
            out->strict_pre_split_segments = false;
            out->max_fastrpc_slots         = Q4_FASTRPC_HW_MAX_SLOTS;
            out->max_static_expert_slabs   = Q4_MAX_MEM_REGIONS;
            out->t1_expert_slab_bytes      = Q4_VA_SLAB_256M;
            out->t1_max_single_slab_bytes  = Q4_VA_SLAB_512M;
            out->t1_max_segment_slab_bytes = Q4_VA32_HAP_MMAP_MAX_BYTES;
            out->t2_max_single_slab_bytes  = Q4_VA_SLAB_1024M;
            out->va32_hard_ceiling_bytes   = Q4_VA32_CEILING_FLAGSHIP;     /* 3,584 MiB = 3.50 GiB */
            out->va32_safe_budget_bytes    = Q4_VA32_SAFE_BUDGET_FLAGSHIP; /* 3,520 MiB */
            out->expert_vmem_cap_bytes     = Q4_VA_EXPERT_CAP_V81_V85;
            out->va40_hard_ceiling_bytes   = Q4_VA40_HARD_CEILING_BYTES;   /* 16 GiB */
            return true;

        case Q4_VA_ARCH_UNKNOWN:
        default:
            out->arch_id   = Q4_VA_ARCH_UNKNOWN;
            out->arch_name = "hexagon-unknown";
            out->skel_name = "";
            return false;
    }
}

bool q4_va_slab_packing_analyze(uint64_t va_ceiling_bytes,
                                uint64_t slab_bytes,
                                uint32_t max_slots,
                                q4_va_slab_packing_t *out) {
    if (!out || slab_bytes == 0ULL || max_slots == 0u) return false;
    memset(out, 0, sizeof(*out));
    out->va_ceiling_bytes = va_ceiling_bytes;
    out->slab_bytes       = slab_bytes;
    out->max_slots        = max_slots;

    uint64_t n = va_ceiling_bytes / slab_bytes;
    if (n > (uint64_t)max_slots) n = (uint64_t)max_slots;
    out->packed_slabs         = (uint32_t)n;
    out->usable_bytes         = n * slab_bytes;
    out->stranded_bytes       = (va_ceiling_bytes >= out->usable_bytes)
                                ? (va_ceiling_bytes - out->usable_bytes) : 0ULL;
    out->slot_utilization_pct = (100.0 * (double)out->packed_slabs) / (double)max_slots;
    return true;
}

uint64_t q4_va_slab_recovery_bytes(uint64_t va_ceiling_bytes,
                                   uint64_t new_slab_bytes,
                                   uint64_t old_slab_bytes,
                                   uint32_t max_slots) {
    q4_va_slab_packing_t p_new, p_old;
    if (!q4_va_slab_packing_analyze(va_ceiling_bytes, new_slab_bytes, max_slots, &p_new) ||
        !q4_va_slab_packing_analyze(va_ceiling_bytes, old_slab_bytes, max_slots, &p_old)) {
        return 0ULL;
    }
    return (p_new.usable_bytes > p_old.usable_bytes)
         ? (p_new.usable_bytes - p_old.usable_bytes) : 0ULL;
}

/* =========================================================================
 * Deterministic FastRPC VA Ledger
 * ========================================================================= */

bool q4_va_ledger_init(q4_fastrpc_va_ledger_t *ledger,
                       uint32_t arch_ver,
                       uint32_t hvx_128b_units,
                       bool runtime_ext40_ok,
                       uint64_t total_ram_budget_bytes) {
    if (!ledger) return false;
    memset(ledger, 0, sizeof(*ledger));
    for (uint32_t i = 0u; i < Q4_VA_LEDGER_MAX_ENTRIES; i++) {
        ledger->entries[i].dmabuf_fd = -1;
    }

    q4_va_arch_id_t aid = q4_va_arch_classify(arch_ver, hvx_128b_units);
    if (!q4_va_arch_policy_get(aid, &ledger->policy)) {
        ledger->last_deny_reason = Q4_VA_DENY_UNSUPPORTED_ARCH;
        return false;
    }

    /* Preserve exact canonical hex revision for forward arches like v83/v91 */
    if (arch_ver != 0u && (aid == Q4_VA_ARCH_V81 || aid == Q4_VA_ARCH_V85)) {
        uint32_t bcd = (arch_ver < 100u)
                     ? (((arch_ver / 10u) << 4u) | (arch_ver % 10u))
                     : (arch_ver & 0xFFu);
        ledger->policy.canonical_arch_ver = 0x8000u | (bcd & 0xFFu);
    }

    ledger->runtime_ext40_enabled = ledger->policy.supports_ext_va40 && runtime_ext40_ok;
    ledger->max_tracked_slots     = ledger->policy.max_fastrpc_slots;
    if (ledger->max_tracked_slots > Q4_VA_LEDGER_MAX_ENTRIES) {
        ledger->max_tracked_slots = Q4_VA_LEDGER_MAX_ENTRIES;
    }

    uint64_t va32_cap = ledger->policy.va32_safe_budget_bytes;
    if (total_ram_budget_bytes > 0ULL && total_ram_budget_bytes < va32_cap) {
        va32_cap = total_ram_budget_bytes;
    }
    if (va32_cap > ledger->policy.va32_hard_ceiling_bytes) {
        va32_cap = ledger->policy.va32_hard_ceiling_bytes;
    }
    ledger->va32_budget_bytes = va32_cap;

    ledger->va32_expert_cap_bytes = ledger->policy.expert_vmem_cap_bytes;
    if (ledger->va32_expert_cap_bytes > ledger->va32_budget_bytes) {
        ledger->va32_expert_cap_bytes = ledger->va32_budget_bytes;
    }
    ledger->enforce_expert_subcap = false;

    if (ledger->runtime_ext40_enabled) {
        uint64_t va40_cap = ledger->policy.va40_hard_ceiling_bytes;
        if (total_ram_budget_bytes > 0ULL && total_ram_budget_bytes < va40_cap) {
            va40_cap = total_ram_budget_bytes;
        }
        ledger->va40_budget_bytes = va40_cap;
    } else {
        ledger->va40_budget_bytes = 0ULL;
    }

    ledger->initialized = true;
    return true;
}

void q4_va_ledger_set_expert_subcap(q4_fastrpc_va_ledger_t *ledger,
                                    bool enforce,
                                    uint64_t cap_bytes) {
    if (!ledger || !ledger->initialized) return;
    ledger->enforce_expert_subcap = enforce;
    if (cap_bytes == 0ULL) {
        cap_bytes = ledger->policy.expert_vmem_cap_bytes;
    }
    if (cap_bytes > ledger->va32_budget_bytes) {
        cap_bytes = ledger->va32_budget_bytes;
    }
    ledger->va32_expert_cap_bytes = cap_bytes;
}

void q4_va_ledger_set_max_slots(q4_fastrpc_va_ledger_t *ledger, uint32_t max_slots) {
    if (!ledger || !ledger->initialized) return;
    uint32_t hard = ledger->policy.max_fastrpc_slots;
    if (hard > Q4_VA_LEDGER_MAX_ENTRIES) hard = Q4_VA_LEDGER_MAX_ENTRIES;
    if (max_slots == 0u) max_slots = 1u;
    if (max_slots > hard) max_slots = hard;
    ledger->max_tracked_slots = max_slots;
}

uint64_t q4_va_ledger_max_single_slab(const q4_fastrpc_va_ledger_t *ledger,
                                      uint32_t kind,
                                      bool is_ext40) {
    if (!ledger || !ledger->initialized) return 0ULL;
    if (is_ext40) {
        return ledger->runtime_ext40_enabled ? ledger->policy.t2_max_single_slab_bytes : 0ULL;
    }
    /* Monolithic read-only weight segments (e.g. DENSE_TRUNK, LM_HEAD, MTP, DFLASH2) may hold
     * single tensors > 128 MiB (such as full 248K W6_G64 lm_head ~379 MiB), while multi-tensor
     * segments on arch < 79 still pre-split at t1_max_single_slab_bytes (128 MiB). */
    if (kind == Q4_RGN_DENSE_TRUNK || kind == Q4_RGN_LM_HEAD ||
        kind == Q4_RGN_MTP_DENSE   || kind == Q4_RGN_DFLASH2 ||
        kind == Q4_RGN_VISION_WEIGHTS) {
        return ledger->policy.t1_max_segment_slab_bytes;
    }
    return ledger->policy.t1_max_single_slab_bytes;
}

bool q4_va_ledger_can_map(const q4_fastrpc_va_ledger_t *ledger,
                          uint32_t kind,
                          uint64_t size_bytes,
                          bool is_ext40,
                          int32_t dmabuf_fd,
                          q4_va_deny_reason_t *out_reason) {
    q4_va_deny_reason_t why = Q4_VA_ALLOW;

    if (!ledger) {
        why = Q4_VA_DENY_INVALID_ARG;
        goto done;
    }
    if (!ledger->initialized || ledger->policy.arch_id == Q4_VA_ARCH_UNKNOWN) {
        why = Q4_VA_DENY_UNSUPPORTED_ARCH;
        goto done;
    }
    if (ledger->poisoned) {
        why = Q4_VA_DENY_SESSION_POISONED;
        goto done;
    }
    if (size_bytes == 0ULL) {
        why = Q4_VA_DENY_ZERO_SIZE;
        goto done;
    }

    uint64_t aligned = va_align_up_4k(size_bytes);
    if (aligned == UINT64_MAX) {
        why = is_ext40 ? Q4_VA_DENY_VA40_OVERFLOW : Q4_VA_DENY_VA32_OVERFLOW;
        goto done;
    }

    if (is_ext40 && !ledger->runtime_ext40_enabled) {
        why = Q4_VA_DENY_EXT40_UNSUPPORTED;
        goto done;
    }

    uint64_t max_single = q4_va_ledger_max_single_slab(ledger, kind, is_ext40);
    if (aligned > max_single) {
        why = Q4_VA_DENY_SLAB_TOO_LARGE;
        goto done;
    }

    if (ledger->active_slots_total >= ledger->max_tracked_slots) {
        why = Q4_VA_DENY_SLOTS_EXHAUSTED;
        goto done;
    }

    if (dmabuf_fd >= 0) {
        for (uint32_t i = 0u; i < Q4_VA_LEDGER_MAX_ENTRIES; i++) {
            if (ledger->entries[i].active && ledger->entries[i].dmabuf_fd == dmabuf_fd) {
                why = Q4_VA_DENY_DUPLICATE_FD;
                goto done;
            }
        }
    }

    if (is_ext40) {
        if (aligned > ledger->va40_budget_bytes ||
            ledger->va40_used_bytes > ledger->va40_budget_bytes - aligned) {
            why = Q4_VA_DENY_VA40_OVERFLOW;
            goto done;
        }
    } else {
        if (aligned > ledger->va32_budget_bytes ||
            ledger->va32_used_bytes > ledger->va32_budget_bytes - aligned) {
            why = Q4_VA_DENY_VA32_OVERFLOW;
            goto done;
        }
        /* Hard architecture ceiling guard (belt-and-suspenders against manual budget drift) */
        if (aligned > ledger->policy.va32_hard_ceiling_bytes ||
            ledger->va32_used_bytes > ledger->policy.va32_hard_ceiling_bytes - aligned) {
            why = Q4_VA_DENY_VA32_OVERFLOW;
            goto done;
        }
        if (ledger->enforce_expert_subcap && kind == Q4_RGN_EXPERT_CACHE) {
            if (aligned > ledger->va32_expert_cap_bytes ||
                ledger->va32_expert_used_bytes > ledger->va32_expert_cap_bytes - aligned) {
                why = Q4_VA_DENY_EXPERT_CAP;
                goto done;
            }
        }
    }

done:
    if (out_reason) *out_reason = why;
    return (why == Q4_VA_ALLOW);
}

bool q4_va_ledger_record_map(q4_fastrpc_va_ledger_t *ledger,
                             uint32_t kind,
                             uint64_t size_bytes,
                             bool is_ext40,
                             int32_t dmabuf_fd,
                             uint64_t dsp_va,
                             q4_va_deny_reason_t *out_reason) {
    q4_va_deny_reason_t why = Q4_VA_ALLOW;
    if (!q4_va_ledger_can_map(ledger, kind, size_bytes, is_ext40, dmabuf_fd, &why)) {
        if (ledger) {
            ledger->map_refused_count++;
            ledger->last_deny_reason = why;
        }
        if (out_reason) *out_reason = why;
        return false;
    }

    uint32_t free_idx = Q4_VA_LEDGER_MAX_ENTRIES;
    for (uint32_t i = 0u; i < Q4_VA_LEDGER_MAX_ENTRIES; i++) {
        if (!ledger->entries[i].active) {
            free_idx = i;
            break;
        }
    }
    if (free_idx >= Q4_VA_LEDGER_MAX_ENTRIES) {
        ledger->map_refused_count++;
        ledger->last_deny_reason = Q4_VA_DENY_SLOTS_EXHAUSTED;
        if (out_reason) *out_reason = Q4_VA_DENY_SLOTS_EXHAUSTED;
        return false;
    }

    uint64_t aligned = va_align_up_4k(size_bytes);
    q4_va_ledger_entry_t *e = &ledger->entries[free_idx];
    e->dmabuf_fd  = dmabuf_fd;
    e->kind       = kind;
    e->dsp_va     = dsp_va;
    e->size_bytes = aligned;
    e->is_ext40   = is_ext40 ? 1u : 0u;
    e->active     = 1u;

    if (is_ext40) {
        ledger->va40_used_bytes += aligned;
        if (ledger->va40_used_bytes > ledger->va40_peak_bytes) {
            ledger->va40_peak_bytes = ledger->va40_used_bytes;
        }
        ledger->active_slots_va40++;
    } else {
        ledger->va32_used_bytes += aligned;
        if (ledger->va32_used_bytes > ledger->va32_peak_bytes) {
            ledger->va32_peak_bytes = ledger->va32_used_bytes;
        }
        if (kind == Q4_RGN_EXPERT_CACHE) {
            ledger->va32_expert_used_bytes += aligned;
        }
        ledger->active_slots_va32++;
    }
    ledger->active_slots_total++;
    ledger->map_allowed_count++;
    if (out_reason) *out_reason = Q4_VA_ALLOW;
    return true;
}

bool q4_va_ledger_record_unmap(q4_fastrpc_va_ledger_t *ledger,
                               int32_t dmabuf_fd,
                               uint64_t dsp_va) {
    if (!ledger || !ledger->initialized) return false;
    for (uint32_t i = 0u; i < Q4_VA_LEDGER_MAX_ENTRIES; i++) {
        q4_va_ledger_entry_t *e = &ledger->entries[i];
        if (!e->active) continue;
        bool match = false;
        if (dmabuf_fd >= 0 && e->dmabuf_fd == dmabuf_fd) match = true;
        else if (dmabuf_fd < 0 && dsp_va != 0ULL && e->dsp_va == dsp_va) match = true;
        if (!match) continue;

        if (e->is_ext40) {
            ledger->va40_used_bytes = (ledger->va40_used_bytes >= e->size_bytes)
                                    ? (ledger->va40_used_bytes - e->size_bytes) : 0ULL;
            if (ledger->active_slots_va40 > 0u) ledger->active_slots_va40--;
        } else {
            ledger->va32_used_bytes = (ledger->va32_used_bytes >= e->size_bytes)
                                    ? (ledger->va32_used_bytes - e->size_bytes) : 0ULL;
            if (e->kind == Q4_RGN_EXPERT_CACHE) {
                ledger->va32_expert_used_bytes = (ledger->va32_expert_used_bytes >= e->size_bytes)
                                               ? (ledger->va32_expert_used_bytes - e->size_bytes) : 0ULL;
            }
            if (ledger->active_slots_va32 > 0u) ledger->active_slots_va32--;
        }
        if (ledger->active_slots_total > 0u) ledger->active_slots_total--;
        ledger->unmap_count++;

        e->dmabuf_fd  = -1;
        e->kind       = 0u;
        e->dsp_va     = 0ULL;
        e->size_bytes = 0ULL;
        e->is_ext40   = 0u;
        e->active     = 0u;
        return true;
    }
    return false;
}

void q4_va_ledger_mark_poisoned(q4_fastrpc_va_ledger_t *ledger, int32_t fastrpc_rc) {
    if (!ledger) return;
    ledger->poisoned         = true;
    ledger->poison_rc        = fastrpc_rc;
    ledger->last_deny_reason = Q4_VA_DENY_SESSION_POISONED;
}

uint32_t q4_va_ledger_t1_slab_schedule(const q4_fastrpc_va_ledger_t *ledger,
                                       uint64_t out_sizes[4]) {
    if (!out_sizes) return 0u;
    if (ledger && ledger->initialized &&
        (ledger->policy.arch_id == Q4_VA_ARCH_V73 ||
         ledger->policy.arch_id == Q4_VA_ARCH_V75)) {
        /* arch < 79: strictly <= 128 MiB static slabs (recovers +473 MiB over 512M-class) */
        out_sizes[0] = Q4_VA_SLAB_128M;
        out_sizes[1] = Q4_VA_SLAB_64M;
        out_sizes[2] = 0ULL;
        out_sizes[3] = 0ULL;
        return 2u;
    }
    /* arch >= 79 (v79/v81/v85): preserve verified flagship Tier-1 slab schedule */
    out_sizes[0] = Q4_VA_SLAB_256M;
    out_sizes[1] = Q4_VA_SLAB_128M;
    out_sizes[2] = Q4_VA_SLAB_64M;
    out_sizes[3] = 0ULL;
    return 3u;
}

uint64_t q4_va_ledger_va32_remaining(const q4_fastrpc_va_ledger_t *ledger) {
    if (!ledger || !ledger->initialized || ledger->poisoned) return 0ULL;
    return (ledger->va32_budget_bytes > ledger->va32_used_bytes)
         ? (ledger->va32_budget_bytes - ledger->va32_used_bytes) : 0ULL;
}

uint64_t q4_va_ledger_va40_remaining(const q4_fastrpc_va_ledger_t *ledger) {
    if (!ledger || !ledger->initialized || ledger->poisoned || !ledger->runtime_ext40_enabled) {
        return 0ULL;
    }
    return (ledger->va40_budget_bytes > ledger->va40_used_bytes)
         ? (ledger->va40_budget_bytes - ledger->va40_used_bytes) : 0ULL;
}

const char *q4_va_ledger_deny_str(q4_va_deny_reason_t reason) {
    switch (reason) {
        case Q4_VA_ALLOW:                  return "ALLOW";
        case Q4_VA_DENY_INVALID_ARG:       return "INVALID_ARG";
        case Q4_VA_DENY_UNSUPPORTED_ARCH:  return "UNSUPPORTED_ARCH";
        case Q4_VA_DENY_ZERO_SIZE:         return "ZERO_SIZE";
        case Q4_VA_DENY_SESSION_POISONED:  return "SESSION_POISONED";
        case Q4_VA_DENY_EXT40_UNSUPPORTED: return "EXT40_UNSUPPORTED";
        case Q4_VA_DENY_SLAB_TOO_LARGE:    return "SLAB_TOO_LARGE";
        case Q4_VA_DENY_SLOTS_EXHAUSTED:   return "SLOTS_EXHAUSTED";
        case Q4_VA_DENY_VA32_OVERFLOW:     return "VA32_OVERFLOW";
        case Q4_VA_DENY_EXPERT_CAP:        return "EXPERT_CAP";
        case Q4_VA_DENY_VA40_OVERFLOW:     return "VA40_OVERFLOW";
        case Q4_VA_DENY_DUPLICATE_FD:      return "DUPLICATE_FD";
        default:                           return "UNKNOWN";
    }
}

/* =========================================================================
 * 5-Tier O(1) MRU Anti-Belady VMEM Eviction Policy
 * ========================================================================= */

static inline uint32_t vmem_hash_u64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return (uint32_t)k & Q4_VMEM_HASH_MASK;
}

static uint16_t vmem_ht_find(const q4_vmem_policy_t *p, uint64_t key) {
    uint32_t b = vmem_hash_u64(key);
    for (uint32_t step = 0u; step < Q4_VMEM_HASH_BUCKETS; step++) {
        uint32_t idx = (b + step) & Q4_VMEM_HASH_MASK;
        uint16_t val = p->ht_vals[idx];
        if (val == Q4_VMEM_HT_EMPTY) return Q4_VMEM_IDX_NONE;
        if (p->ht_keys[idx] == key) return val;
    }
    return Q4_VMEM_IDX_NONE;
}

static bool vmem_ht_insert(q4_vmem_policy_t *p, uint64_t key, uint16_t entry_idx) {
    uint32_t b = vmem_hash_u64(key);
    for (uint32_t step = 0u; step < Q4_VMEM_HASH_BUCKETS; step++) {
        uint32_t idx = (b + step) & Q4_VMEM_HASH_MASK;
        uint16_t val = p->ht_vals[idx];
        if (val == Q4_VMEM_HT_EMPTY) {
            p->ht_keys[idx] = key;
            p->ht_vals[idx] = entry_idx;
            return true;
        }
        if (p->ht_keys[idx] == key) {
            p->ht_vals[idx] = entry_idx;
            return true;
        }
    }
    return false;
}

/* Linear-probing backward-shift deletion: leaves ZERO tombstones so lookup/insert remain
 * strictly O(1) across arbitrarily many distinct keys (load factor <= 256/512 = 50%). */
static void vmem_ht_erase(q4_vmem_policy_t *p, uint64_t key) {
    uint32_t b = vmem_hash_u64(key);
    uint32_t hole = Q4_VMEM_HASH_BUCKETS;
    for (uint32_t step = 0u; step < Q4_VMEM_HASH_BUCKETS; step++) {
        uint32_t idx = (b + step) & Q4_VMEM_HASH_MASK;
        uint16_t val = p->ht_vals[idx];
        if (val == Q4_VMEM_HT_EMPTY) return;
        if (p->ht_keys[idx] == key) {
            hole = idx;
            break;
        }
    }
    if (hole >= Q4_VMEM_HASH_BUCKETS) return;

    uint32_t cur = (hole + 1u) & Q4_VMEM_HASH_MASK;
    for (uint32_t step = 0u; step < Q4_VMEM_HASH_BUCKETS; step++) {
        uint16_t val = p->ht_vals[cur];
        if (val == Q4_VMEM_HT_EMPTY) break;
        uint32_t natural   = vmem_hash_u64(p->ht_keys[cur]);
        uint32_t dist_cur  = (cur  - natural) & Q4_VMEM_HASH_MASK;
        uint32_t dist_hole = (hole - natural) & Q4_VMEM_HASH_MASK;
        if (dist_hole < dist_cur) {
            p->ht_keys[hole] = p->ht_keys[cur];
            p->ht_vals[hole] = val;
            hole = cur;
        }
        cur = (cur + 1u) & Q4_VMEM_HASH_MASK;
    }
    p->ht_vals[hole] = Q4_VMEM_HT_EMPTY;
    p->ht_keys[hole] = 0ULL;
}

static void vmem_list_unlink(q4_vmem_policy_t *p, uint16_t idx) {
    q4_vmem_entry_t *e = &p->entries[idx];
    if (e->tier >= Q4_VMEM_NUM_TIERS) return;
    q4_vmem_list_t *lst = &p->tiers[e->tier];

    if (e->prev != Q4_VMEM_IDX_NONE) {
        p->entries[e->prev].next = e->next;
    } else {
        lst->head = e->next;
    }
    if (e->next != Q4_VMEM_IDX_NONE) {
        p->entries[e->next].prev = e->prev;
    } else {
        lst->tail = e->prev;
    }
    if (lst->count > 0u) lst->count--;
    e->prev = Q4_VMEM_IDX_NONE;
    e->next = Q4_VMEM_IDX_NONE;
    e->tier = (uint8_t)Q4_VMEM_TIER_DETACHED;
}

static void vmem_list_push_head(q4_vmem_policy_t *p, uint8_t tier, uint16_t idx) {
    q4_vmem_entry_t *e = &p->entries[idx];
    q4_vmem_list_t *lst = &p->tiers[tier];
    e->tier = tier;
    e->prev = Q4_VMEM_IDX_NONE;
    e->next = lst->head;
    if (lst->head != Q4_VMEM_IDX_NONE) {
        p->entries[lst->head].prev = idx;
    } else {
        lst->tail = idx;
    }
    lst->head = idx;
    lst->count++;
}

static uint8_t vmem_classify_tier(const q4_vmem_policy_t *p, const q4_vmem_entry_t *e) {
    if ((e->flags & Q4_VMEM_FLAG_PINNED) != 0u || e->ref_count > 0u) {
        return (uint8_t)Q4_VMEM_TIER_DETACHED;
    }
    if (e->size_bytes < Q4_VMEM_SMALL_THRESHOLD_BYTES) {
        return (uint8_t)Q4_VMEM_TIER_SMALL_PROT_LRU;
    }
    if (e->size_bytes >= Q4_VMEM_HUGE_THRESHOLD_BYTES) {
        return (uint8_t)Q4_VMEM_TIER_HUGE_PROT_LRU;
    }
    /* Medium slab [32 MiB, 384 MiB): Tier 2 Hot LRU > Tier 1 Young/Non-Cyclic > Tier 0 Cyclic MRU */
    if (p->hot_hit_threshold != UINT32_MAX && p->hot_hit_threshold > 0u &&
        e->hit_count >= p->hot_hit_threshold) {
        return (uint8_t)Q4_VMEM_TIER_HOT_MEDIUM_LRU;
    }
    if ((e->flags & Q4_VMEM_FLAG_NON_CYCLIC) != 0u) {
        return (uint8_t)Q4_VMEM_TIER_YOUNG_MEDIUM_LRU;
    }
    uint64_t age = (p->now_tick >= e->last_touch_tick) ? (p->now_tick - e->last_touch_tick) : 0ULL;
    if (age >= (uint64_t)p->mature_age_ticks) {
        return (uint8_t)Q4_VMEM_TIER_CYCLIC_MRU;
    }
    return (uint8_t)Q4_VMEM_TIER_YOUNG_MEDIUM_LRU;
}

/* Amortized O(1): promote mature cyclic medium slabs from Tier 1 LRU tail to Tier 0 MRU head.
 * Because Tier 1 is maintained in strict monotonic last_touch_tick order (newest at head,
 * oldest at tail), stopping at the first non-mature cyclic tail guarantees exactness! */
static void vmem_promote_mature_young(q4_vmem_policy_t *p) {
    q4_vmem_list_t *young = &p->tiers[Q4_VMEM_TIER_YOUNG_MEDIUM_LRU];
    uint16_t cur = young->tail;
    uint32_t guard = 0u;
    while (cur != Q4_VMEM_IDX_NONE && guard < Q4_VMEM_MAX_ENTRIES) {
        guard++;
        q4_vmem_entry_t *e = &p->entries[cur];
        uint16_t prev_cur = e->prev;
        if ((e->flags & Q4_VMEM_FLAG_NON_CYCLIC) != 0u) {
            /* Non-cyclic medium slabs stay in Tier 1; skip past them safely */
            cur = prev_cur;
            continue;
        }
        uint64_t age = (p->now_tick >= e->last_touch_tick) ? (p->now_tick - e->last_touch_tick) : 0ULL;
        if (age < (uint64_t)p->mature_age_ticks) {
            /* All entries ahead of cur in Tier 1 are even newer => stop immediately! */
            break;
        }
        vmem_list_unlink(p, cur);
        vmem_list_push_head(p, (uint8_t)Q4_VMEM_TIER_CYCLIC_MRU, cur);
        cur = prev_cur;
    }
}

bool q4_vmem_policy_init(q4_vmem_policy_t *p,
                         uint64_t capacity_bytes,
                         uint32_t mature_age_ticks,
                         uint32_t hot_hit_threshold) {
    if (!p) return false;
    memset(p, 0, sizeof(*p));
    p->capacity_bytes    = capacity_bytes;
    p->mature_age_ticks  = (mature_age_ticks == 0u) ? Q4_VMEM_DEFAULT_MATURE_AGE : mature_age_ticks;
    p->hot_hit_threshold = hot_hit_threshold;
    p->max_entries       = Q4_VMEM_MAX_ENTRIES;

    for (uint32_t t = 0u; t < Q4_VMEM_NUM_TIERS; t++) {
        p->tiers[t].head  = Q4_VMEM_IDX_NONE;
        p->tiers[t].tail  = Q4_VMEM_IDX_NONE;
        p->tiers[t].count = 0u;
    }
    for (uint32_t b = 0u; b < Q4_VMEM_HASH_BUCKETS; b++) {
        p->ht_vals[b] = Q4_VMEM_HT_EMPTY;
    }
    p->free_head = 0u;
    for (uint16_t i = 0u; i < (uint16_t)Q4_VMEM_MAX_ENTRIES; i++) {
        p->entries[i].prev = Q4_VMEM_IDX_NONE;
        p->entries[i].next = (i + 1u < Q4_VMEM_MAX_ENTRIES) ? (uint16_t)(i + 1u) : Q4_VMEM_IDX_NONE;
        p->entries[i].tier = (uint8_t)Q4_VMEM_TIER_DETACHED;
    }
    return true;
}

bool q4_vmem_policy_contains(const q4_vmem_policy_t *p,
                             uint64_t key,
                             q4_vmem_tier_t *out_tier,
                             uint64_t *out_size_bytes) {
    if (!p) return false;
    uint16_t idx = vmem_ht_find(p, key);
    if (idx == Q4_VMEM_IDX_NONE || !p->entries[idx].in_use) return false;
    if (out_tier)       *out_tier       = (q4_vmem_tier_t)p->entries[idx].tier;
    if (out_size_bytes) *out_size_bytes = p->entries[idx].size_bytes;
    return true;
}

bool q4_vmem_policy_touch(q4_vmem_policy_t *p, uint64_t key) {
    if (!p) return false;
    p->now_tick++;
    vmem_promote_mature_young(p);

    uint16_t idx = vmem_ht_find(p, key);
    if (idx == Q4_VMEM_IDX_NONE || !p->entries[idx].in_use) {
        p->misses++;
        return false;
    }

    q4_vmem_entry_t *e = &p->entries[idx];
    p->hits++;
    if (e->hit_count < UINT32_MAX) e->hit_count++;
    e->last_touch_tick = p->now_tick;

    /* If already detached (pinned or ref_count > 0), keep detached. Otherwise refresh tier & MRU head. */
    if ((e->flags & Q4_VMEM_FLAG_PINNED) == 0u && e->ref_count == 0u) {
        uint8_t cur_tier = e->tier;
        uint8_t new_tier = vmem_classify_tier(p, e);
        /* Once a cyclic medium slab has matured into Tier 0, touching it keeps it at Tier 0 MRU head
         * (unless it promoted to Tier 2 Hot LRU) so cyclic sweep recency stays exact! */
        if (cur_tier == (uint8_t)Q4_VMEM_TIER_CYCLIC_MRU &&
            new_tier == (uint8_t)Q4_VMEM_TIER_YOUNG_MEDIUM_LRU) {
            new_tier = (uint8_t)Q4_VMEM_TIER_CYCLIC_MRU;
        }
        vmem_list_unlink(p, idx);
        if (new_tier < Q4_VMEM_NUM_TIERS) {
            vmem_list_push_head(p, new_tier, idx);
        }
    }
    return true;
}

static uint16_t vmem_select_victim_idx(q4_vmem_policy_t *p) {
    vmem_promote_mature_young(p);
    /* Tier 0: MRU eviction (head!) — breaks Belady sequential thrashing! */
    if (p->tiers[Q4_VMEM_TIER_CYCLIC_MRU].head != Q4_VMEM_IDX_NONE) {
        return p->tiers[Q4_VMEM_TIER_CYCLIC_MRU].head;
    }
    /* Tiers 1..4: LRU eviction (tail!) in strict tier protection order */
    for (uint32_t t = (uint32_t)Q4_VMEM_TIER_YOUNG_MEDIUM_LRU; t < Q4_VMEM_NUM_TIERS; t++) {
        if (p->tiers[t].tail != Q4_VMEM_IDX_NONE) {
            return p->tiers[t].tail;
        }
    }
    return Q4_VMEM_IDX_NONE;
}

bool q4_vmem_policy_peek_victim(q4_vmem_policy_t *p,
                                uint64_t *out_key,
                                uint64_t *out_size_bytes,
                                q4_vmem_tier_t *out_tier) {
    if (!p) return false;
    uint16_t idx = vmem_select_victim_idx(p);
    if (idx == Q4_VMEM_IDX_NONE) return false;
    const q4_vmem_entry_t *e = &p->entries[idx];
    if (out_key)        *out_key        = e->key;
    if (out_size_bytes) *out_size_bytes = e->size_bytes;
    if (out_tier)       *out_tier       = (q4_vmem_tier_t)e->tier;
    return true;
}

static void vmem_free_entry(q4_vmem_policy_t *p, uint16_t idx) {
    q4_vmem_entry_t *e = &p->entries[idx];
    bool was_pinned = ((e->flags & Q4_VMEM_FLAG_PINNED) != 0u || e->ref_count > 0u);
    vmem_list_unlink(p, idx);
    vmem_ht_erase(p, e->key);

    p->mapped_bytes = (p->mapped_bytes >= e->size_bytes) ? (p->mapped_bytes - e->size_bytes) : 0ULL;
    if (p->active_entries > 0u) p->active_entries--;
    if (was_pinned) {
        if (p->pinned_count > 0u) p->pinned_count--;
        p->pinned_bytes = (p->pinned_bytes >= e->size_bytes) ? (p->pinned_bytes - e->size_bytes) : 0ULL;
    }

    memset(e, 0, sizeof(*e));
    e->tier      = (uint8_t)Q4_VMEM_TIER_DETACHED;
    e->prev      = Q4_VMEM_IDX_NONE;
    e->next      = p->free_head;
    p->free_head = idx;
}

bool q4_vmem_policy_evict_one(q4_vmem_policy_t *p,
                              uint64_t *out_key,
                              uint64_t *out_size_bytes,
                              q4_vmem_tier_t *out_tier) {
    if (!p) return false;
    uint16_t idx = vmem_select_victim_idx(p);
    if (idx == Q4_VMEM_IDX_NONE) return false;

    const uint64_t       k = p->entries[idx].key;
    const uint64_t       s = p->entries[idx].size_bytes;
    const q4_vmem_tier_t t = (q4_vmem_tier_t)p->entries[idx].tier;

    vmem_free_entry(p, idx);
    p->evictions++;
    if ((uint32_t)t < Q4_VMEM_NUM_TIERS) {
        p->tier_evictions[t]++;
    }
    if (out_key)        *out_key        = k;
    if (out_size_bytes) *out_size_bytes = s;
    if (out_tier)       *out_tier       = t;
    return true;
}

bool q4_vmem_policy_insert(q4_vmem_policy_t *p,
                           uint64_t key,
                           uint64_t size_bytes,
                           uint8_t flags) {
    if (!p || size_bytes == 0ULL) return false;
    if (vmem_ht_find(p, key) != Q4_VMEM_IDX_NONE) return false;
    if (p->free_head == Q4_VMEM_IDX_NONE) return false;
    if (p->capacity_bytes > 0ULL &&
        (size_bytes > p->capacity_bytes || p->mapped_bytes > p->capacity_bytes - size_bytes)) {
        return false;
    }

    p->now_tick++;
    vmem_promote_mature_young(p);

    uint16_t idx = p->free_head;
    p->free_head = p->entries[idx].next;

    q4_vmem_entry_t *e = &p->entries[idx];
    memset(e, 0, sizeof(*e));
    e->key             = key;
    e->size_bytes      = size_bytes;
    e->last_touch_tick = p->now_tick;
    e->hit_count       = 0u;
    e->ref_count       = 0u;
    e->prev            = Q4_VMEM_IDX_NONE;
    e->next            = Q4_VMEM_IDX_NONE;
    e->tier            = (uint8_t)Q4_VMEM_TIER_DETACHED;
    e->flags           = flags;
    e->in_use          = 1u;

    if (!vmem_ht_insert(p, key, idx)) {
        e->in_use    = 0u;
        e->next      = p->free_head;
        p->free_head = idx;
        return false;
    }

    p->mapped_bytes += size_bytes;
    p->active_entries++;
    if ((flags & Q4_VMEM_FLAG_PINNED) != 0u) {
        p->pinned_count++;
        p->pinned_bytes += size_bytes;
    } else {
        uint8_t tier = vmem_classify_tier(p, e);
        if (tier < Q4_VMEM_NUM_TIERS) {
            vmem_list_push_head(p, tier, idx);
        }
    }
    return true;
}

/* Read-only feasibility check matching the exact Tier 0 (MRU head) -> Tier 1..4 (LRU tail)
 * victim sequence. Ensures q4_vmem_policy_admit NEVER performs destructive partial evictions
 * when pinned_bytes + size_bytes > capacity_bytes or when out_evicted_keys[max_evicted] is too small. */
static bool vmem_plan_evictions(const q4_vmem_policy_t *p,
                                uint64_t size_bytes,
                                bool enforce_max_evicted,
                                uint32_t max_evicted,
                                uint32_t *out_needed_victims) {
    if (out_needed_victims) *out_needed_victims = 0u;
    bool need_slot = (p->free_head == Q4_VMEM_IDX_NONE);
    uint64_t need_bytes = 0ULL;
    if (p->capacity_bytes > 0ULL) {
        if (size_bytes > p->capacity_bytes) return false;
        if (p->pinned_bytes > p->capacity_bytes ||
            size_bytes > p->capacity_bytes - p->pinned_bytes) {
            return false;
        }
        uint64_t limit = p->capacity_bytes - size_bytes;
        if (p->mapped_bytes > limit) {
            need_bytes = p->mapped_bytes - limit;
        }
    }
    if (!need_slot && need_bytes == 0ULL) {
        return true;
    }

    uint64_t freed_bytes = 0ULL;
    uint32_t victims = 0u;

    /* Tier 0: MRU head -> tail */
    for (uint16_t cur = p->tiers[Q4_VMEM_TIER_CYCLIC_MRU].head;
         cur != Q4_VMEM_IDX_NONE && victims < Q4_VMEM_MAX_ENTRIES;
         cur = p->entries[cur].next) {
        freed_bytes += p->entries[cur].size_bytes;
        victims++;
        if (enforce_max_evicted && victims > max_evicted) return false;
        if (freed_bytes >= need_bytes && (!need_slot || victims >= 1u)) {
            if (out_needed_victims) *out_needed_victims = victims;
            return true;
        }
    }

    /* Tiers 1..4: LRU tail -> head */
    for (uint32_t t = (uint32_t)Q4_VMEM_TIER_YOUNG_MEDIUM_LRU; t < Q4_VMEM_NUM_TIERS; t++) {
        for (uint16_t cur = p->tiers[t].tail;
             cur != Q4_VMEM_IDX_NONE && victims < Q4_VMEM_MAX_ENTRIES;
             cur = p->entries[cur].prev) {
            freed_bytes += p->entries[cur].size_bytes;
            victims++;
            if (enforce_max_evicted && victims > max_evicted) return false;
            if (freed_bytes >= need_bytes && (!need_slot || victims >= 1u)) {
                if (out_needed_victims) *out_needed_victims = victims;
                return true;
            }
        }
    }
    return false;
}

bool q4_vmem_policy_admit(q4_vmem_policy_t *p,
                          uint64_t key,
                          uint64_t size_bytes,
                          uint8_t flags,
                          uint64_t *out_evicted_keys,
                          uint32_t max_evicted,
                          uint32_t *out_n_evicted) {
    if (out_n_evicted) *out_n_evicted = 0u;
    if (!p || size_bytes == 0ULL) return false;
    if (p->capacity_bytes > 0ULL &&
        (size_bytes > p->capacity_bytes ||
         p->pinned_bytes > p->capacity_bytes ||
         size_bytes > p->capacity_bytes - p->pinned_bytes)) {
        return false;
    }
    if (p->free_head == Q4_VMEM_IDX_NONE && p->pinned_count >= p->max_entries) {
        return false;
    }
    if (vmem_ht_find(p, key) != Q4_VMEM_IDX_NONE) return false;

    /* Advance tick & promote mature Tier 1 slabs BEFORE read-only feasibility check so the
     * planned victim order matches q4_vmem_policy_evict_one() 1:1 (now_tick stays monotonic). */
    p->now_tick++;
    vmem_promote_mature_young(p);

    uint32_t needed_victims = 0u;
    const bool enforce_bound = (out_evicted_keys != NULL);
    if (!vmem_plan_evictions(p, size_bytes, enforce_bound, max_evicted, &needed_victims)) {
        return false;
    }

    uint32_t n_ev = 0u;
    while (n_ev < needed_victims) {
        uint64_t ev_k = 0ULL;
        if (!q4_vmem_policy_evict_one(p, &ev_k, NULL, NULL)) {
            if (out_n_evicted) *out_n_evicted = n_ev;
            return false;
        }
        if (out_evicted_keys && n_ev < max_evicted) {
            out_evicted_keys[n_ev] = ev_k;
        }
        n_ev++;
    }
    if (out_n_evicted) *out_n_evicted = n_ev;

    /* Insert directly using current now_tick (already incremented above) */
    uint16_t idx = p->free_head;
    p->free_head = p->entries[idx].next;

    q4_vmem_entry_t *e = &p->entries[idx];
    memset(e, 0, sizeof(*e));
    e->key             = key;
    e->size_bytes      = size_bytes;
    e->last_touch_tick = p->now_tick;
    e->prev            = Q4_VMEM_IDX_NONE;
    e->next            = Q4_VMEM_IDX_NONE;
    e->tier            = (uint8_t)Q4_VMEM_TIER_DETACHED;
    e->flags           = flags;
    e->in_use          = 1u;

    if (!vmem_ht_insert(p, key, idx)) {
        e->in_use    = 0u;
        e->next      = p->free_head;
        p->free_head = idx;
        return false;
    }

    p->mapped_bytes += size_bytes;
    p->active_entries++;
    if ((flags & Q4_VMEM_FLAG_PINNED) != 0u) {
        p->pinned_count++;
        p->pinned_bytes += size_bytes;
    } else {
        uint8_t tier = vmem_classify_tier(p, e);
        if (tier < Q4_VMEM_NUM_TIERS) {
            vmem_list_push_head(p, tier, idx);
        }
    }
    return true;
}

bool q4_vmem_policy_remove(q4_vmem_policy_t *p, uint64_t key) {
    if (!p) return false;
    uint16_t idx = vmem_ht_find(p, key);
    if (idx == Q4_VMEM_IDX_NONE || !p->entries[idx].in_use) return false;
    vmem_free_entry(p, idx);
    return true;
}

bool q4_vmem_policy_acquire(q4_vmem_policy_t *p, uint64_t key) {
    if (!p) return false;
    uint16_t idx = vmem_ht_find(p, key);
    if (idx == Q4_VMEM_IDX_NONE || !p->entries[idx].in_use) return false;
    q4_vmem_entry_t *e = &p->entries[idx];
    bool was_detached = ((e->flags & Q4_VMEM_FLAG_PINNED) != 0u || e->ref_count > 0u);
    if (e->ref_count < UINT32_MAX) e->ref_count++;
    if (!was_detached) {
        vmem_list_unlink(p, idx);
        p->pinned_count++;
        p->pinned_bytes += e->size_bytes;
    }
    return true;
}

bool q4_vmem_policy_release(q4_vmem_policy_t *p, uint64_t key) {
    if (!p) return false;
    uint16_t idx = vmem_ht_find(p, key);
    if (idx == Q4_VMEM_IDX_NONE || !p->entries[idx].in_use) return false;
    q4_vmem_entry_t *e = &p->entries[idx];
    if (e->ref_count == 0u) return false;
    e->ref_count--;
    if (e->ref_count == 0u && (e->flags & Q4_VMEM_FLAG_PINNED) == 0u) {
        if (p->pinned_count > 0u) p->pinned_count--;
        p->pinned_bytes = (p->pinned_bytes >= e->size_bytes) ? (p->pinned_bytes - e->size_bytes) : 0ULL;
        /* Refresh clock & last_touch_tick before pushing to tier head so Tier 1 maintains
         * strict monotonic head(newest)->tail(oldest) ordering for vmem_promote_mature_young. */
        p->now_tick++;
        vmem_promote_mature_young(p);
        e->last_touch_tick = p->now_tick;
        uint8_t tier = vmem_classify_tier(p, e);
        if (tier < Q4_VMEM_NUM_TIERS) {
            vmem_list_push_head(p, tier, idx);
        }
    }
    return true;
}

bool q4_vmem_policy_set_pinned(q4_vmem_policy_t *p, uint64_t key, bool pinned) {
    if (!p) return false;
    uint16_t idx = vmem_ht_find(p, key);
    if (idx == Q4_VMEM_IDX_NONE || !p->entries[idx].in_use) return false;
    q4_vmem_entry_t *e = &p->entries[idx];
    bool was_detached = ((e->flags & Q4_VMEM_FLAG_PINNED) != 0u || e->ref_count > 0u);
    if (pinned) {
        e->flags |= Q4_VMEM_FLAG_PINNED;
        if (!was_detached) {
            vmem_list_unlink(p, idx);
            p->pinned_count++;
            p->pinned_bytes += e->size_bytes;
        }
    } else {
        e->flags &= (uint8_t)~Q4_VMEM_FLAG_PINNED;
        if (was_detached && e->ref_count == 0u) {
            if (p->pinned_count > 0u) p->pinned_count--;
            p->pinned_bytes = (p->pinned_bytes >= e->size_bytes) ? (p->pinned_bytes - e->size_bytes) : 0ULL;
            /* Refresh clock & last_touch_tick before pushing to tier head to preserve
             * Tier 1 monotonic-tick invariant and accurate LRU recency across T2..T4. */
            p->now_tick++;
            vmem_promote_mature_young(p);
            e->last_touch_tick = p->now_tick;
            uint8_t tier = vmem_classify_tier(p, e);
            if (tier < Q4_VMEM_NUM_TIERS) {
                vmem_list_push_head(p, tier, idx);
            }
        }
    }
    return true;
}

void q4_vmem_policy_get_stats(const q4_vmem_policy_t *p, q4_vmem_stats_t *out) {
    if (!p || !out) return;
    memset(out, 0, sizeof(*out));
    out->hits           = p->hits;
    out->misses         = p->misses;
    out->evictions      = p->evictions;
    out->mapped_bytes   = p->mapped_bytes;
    out->pinned_bytes   = p->pinned_bytes;
    out->capacity_bytes = p->capacity_bytes;
    out->active_entries = p->active_entries;
    out->pinned_count   = p->pinned_count;
    for (uint32_t t = 0u; t < Q4_VMEM_NUM_TIERS; t++) {
        out->tier_evictions[t] = p->tier_evictions[t];
        out->tier_counts[t]    = p->tiers[t].count;
    }
}

const char *q4_vmem_tier_name(q4_vmem_tier_t tier) {
    switch (tier) {
        case Q4_VMEM_TIER_CYCLIC_MRU:       return "T0_CYCLIC_MRU";
        case Q4_VMEM_TIER_YOUNG_MEDIUM_LRU: return "T1_YOUNG_MEDIUM_LRU";
        case Q4_VMEM_TIER_HOT_MEDIUM_LRU:   return "T2_HOT_MEDIUM_LRU";
        case Q4_VMEM_TIER_SMALL_PROT_LRU:   return "T3_SMALL_PROT_LRU";
        case Q4_VMEM_TIER_HUGE_PROT_LRU:    return "T4_HUGE_PROT_LRU";
        case Q4_VMEM_TIER_DETACHED:         return "DETACHED_PINNED";
        default:                            return "UNKNOWN";
    }
}
