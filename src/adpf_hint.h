/*
 * adpf_hint.h - BS-A1 Android 16 ADPF (APerformanceHint) CPU+GPU session helper
 *
 * Uses runtime dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL) so neither q4-npu
 * nor libharmony_engine.so acquires any new DT_NEEDED entries. Compiles as a
 * clean thread-safe state-tracked no-op on non-Android hosts.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 */
#ifndef Q4_ADPF_HINT_H
#define Q4_ADPF_HINT_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_adpf_hint q4_adpf_hint_t;

int32_t          q4_adpf_current_tid(void);
q4_adpf_hint_t  *q4_adpf_hint_create(bool has_gpu);
void             q4_adpf_hint_destroy(q4_adpf_hint_t *h);

/* Open/close the APerformanceHintSession anchored to the server/driver thread TID. */
void             q4_adpf_hint_attach_base_tid(q4_adpf_hint_t *h, int32_t tid);
void             q4_adpf_hint_close_session(q4_adpf_hint_t *h);

/* Active request lifecycle: lifts uclamp_min via notifyWorkloadIncrease(cpu=true,
 * gpu=has_gpu) + initial overrun report, and restores setPreferPowerEfficiency(true)
 * on end_work / idle / Android thermal status >= 2 (MODERATE). */
void             q4_adpf_hint_begin_work(q4_adpf_hint_t *h, int32_t worker_tid);
void             q4_adpf_hint_report_work(q4_adpf_hint_t *h, int64_t work_ns);
void             q4_adpf_hint_end_work(q4_adpf_hint_t *h);
void             q4_adpf_hint_set_thermal(q4_adpf_hint_t *h, int android_thermal_status);

/* Inspection helpers (used by unit tests & telemetry). */
bool             q4_adpf_hint_is_power_eff(const q4_adpf_hint_t *h);
bool             q4_adpf_hint_is_in_work(const q4_adpf_hint_t *h);
int              q4_adpf_hint_thermal_level(const q4_adpf_hint_t *h);

#ifdef __cplusplus
}
#endif

#endif /* Q4_ADPF_HINT_H */
