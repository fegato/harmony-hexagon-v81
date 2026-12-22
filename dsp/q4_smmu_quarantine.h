/*
 * q4_smmu_quarantine.h — Unconfirmed-Unmap CDSP SMMU Quarantine Guard
 *
 * Prevents Qualcomm CDSP SMMU Sub-System Restart (SSR) when HAP_MEM_UNMAP or
 * HAP_mmap_put returns a non-zero error code: instead of silently clearing the
 * tracking slot and allowing the same fd or overlapping DSP VA to be remapped
 * or targeted by uDMA while the SMMU still holds a stale mapping, failed unmaps
 * are quarantined, blocked from reuse, and retried safely on subsequent teardown
 * or map attempts.
 *
 * Clean-room Apache-2.0, portable ISO C11 (unit-testable on host & Hexagon DSP).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef Q4_SMMU_QUARANTINE_H
#define Q4_SMMU_QUARANTINE_H

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_SMMU_QUARANTINE_CAP 32u

typedef struct q4_smmu_quarantine_entry_s {
    int32_t  fd;
    int32_t  last_rc;
    uint64_t dsp_va;
    uint64_t len;
    uint32_t retry_count;
    uint8_t  active;
    uint8_t  is_ext40;
    uint8_t  pad[2];
} q4_smmu_quarantine_entry_t;

typedef struct q4_smmu_quarantine_s {
    q4_smmu_quarantine_entry_t slots[Q4_SMMU_QUARANTINE_CAP];
    uint32_t active_count;
    uint32_t total_quarantined;
    uint32_t total_recovered;
    uint32_t overflow_drops;
} q4_smmu_quarantine_t;

/* Callback used by q4_smmu_quarantine_try_reclaim(); must return 0 iff unmap succeeded. */
typedef int (*q4_smmu_unmap_fn_t)(void *user, int32_t fd, uint64_t dsp_va,
                                  uint64_t len, uint8_t is_ext40);

static inline void q4_smmu_quarantine_init(q4_smmu_quarantine_t *q) {
    if (!q) return;
    memset(q, 0, sizeof(*q));
}

/* Record a failed unmap into the quarantine table.
 * Returns 1 if tracked (inserted or updated), 0 if quarantine table is full. */
static inline int q4_smmu_quarantine_add(q4_smmu_quarantine_t *q,
                                         int32_t fd, uint64_t dsp_va,
                                         uint64_t len, int32_t unmap_rc,
                                         uint8_t is_ext40) {
    if (!q) return 0;
    int free_idx = -1;
    for (uint32_t i = 0u; i < Q4_SMMU_QUARANTINE_CAP; ++i) {
        q4_smmu_quarantine_entry_t *e = &q->slots[i];
        if (e->active) {
            if ((dsp_va != 0ULL && e->dsp_va == dsp_va) ||
                (fd >= 0 && e->fd == fd && e->is_ext40 == is_ext40)) {
                e->last_rc = unmap_rc;
                if (len > e->len) e->len = len;
                e->retry_count++;
                return 1;
            }
        } else if (free_idx < 0) {
            free_idx = (int)i;
        }
    }
    if (free_idx < 0) {
        q->overflow_drops++;
        return 0;
    }
    q4_smmu_quarantine_entry_t *e = &q->slots[free_idx];
    e->fd          = fd;
    e->last_rc     = unmap_rc;
    e->dsp_va      = dsp_va;
    e->len         = len;
    e->retry_count = 0u;
    e->active      = 1u;
    e->is_ext40    = is_ext40;
    q->active_count++;
    q->total_quarantined++;
    return 1;
}

static inline int q4_smmu_quarantine_is_fd_blocked(const q4_smmu_quarantine_t *q, int32_t fd) {
    if (!q || fd < 0 || q->active_count == 0u) return 0;
    for (uint32_t i = 0u; i < Q4_SMMU_QUARANTINE_CAP; ++i) {
        const q4_smmu_quarantine_entry_t *e = &q->slots[i];
        if (e->active && e->fd == fd) return 1;
    }
    return 0;
}

static inline int q4_smmu_quarantine_is_va_blocked(const q4_smmu_quarantine_t *q,
                                                   uint64_t va, uint64_t len) {
    if (!q || va == 0ULL || q->active_count == 0u) return 0;
    const uint64_t eff_len = (len > 0ULL) ? len : 1ULL;
    const uint64_t va_end  = (va <= UINT64_MAX - eff_len) ? (va + eff_len) : UINT64_MAX;
    for (uint32_t i = 0u; i < Q4_SMMU_QUARANTINE_CAP; ++i) {
        const q4_smmu_quarantine_entry_t *e = &q->slots[i];
        if (!e->active || e->dsp_va == 0ULL) continue;
        const uint64_t e_len = (e->len > 0ULL) ? e->len : 1ULL;
        const uint64_t e_end = (e->dsp_va <= UINT64_MAX - e_len) ? (e->dsp_va + e_len) : UINT64_MAX;
        if (va < e_end && e->dsp_va < va_end) return 1;
    }
    return 0;
}

/* Retry unmapping all quarantined slots. Only clears slots whose unmap_fn returns 0.
 * Returns number of newly reclaimed slots. */
static inline uint32_t q4_smmu_quarantine_try_reclaim(q4_smmu_quarantine_t *q,
                                                      q4_smmu_unmap_fn_t unmap_fn,
                                                      void *user) {
    if (!q || !unmap_fn || q->active_count == 0u) return 0u;
    uint32_t reclaimed = 0u;
    for (uint32_t i = 0u; i < Q4_SMMU_QUARANTINE_CAP; ++i) {
        q4_smmu_quarantine_entry_t *e = &q->slots[i];
        if (!e->active) continue;
        int rc = unmap_fn(user, e->fd, e->dsp_va, e->len, e->is_ext40);
        if (rc == 0) {
            memset(e, 0, sizeof(*e));
            if (q->active_count > 0u) q->active_count--;
            q->total_recovered++;
            reclaimed++;
        } else {
            e->last_rc = (int32_t)rc;
            e->retry_count++;
        }
    }
    return reclaimed;
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_SMMU_QUARANTINE_H */
