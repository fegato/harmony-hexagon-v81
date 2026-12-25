/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/q4_spec_wave_host.h - Host-Side Coordinator for Harmony V8 Persistent
 *                           Autonomous CDSP Spec-Wave (Q4_OP_AUTONOMOUS_SPEC_WAVE)
 *
 * Self-contained ISO C11 host module (communicates strictly over the binary-
 * identical shared ABI in include/q4_spec_wave.h with zero unresolved DSP
 * link dependencies).
 *
 * Responsibilities:
 *   1. Fail-closed wave preparation (`q4_wave_host_prepare_wave`): validates
 *      and sanitizes max_steps (1..8), deadline_us (<= 1.5 s), DSpark/BigMoMo
 *      bounds, 5-tap `{2, 11, 20, 29, 37}` metadata, SPSC ring reset, and PLE
 *      mailbox reset.
 *   2. Real-time lock-free SPSC token polling (`q4_wave_host_poll_spsc`) so
 *      Android UI streams emitted tokens with zero DSP stalls.
 *   3. Fire-and-forget async `PLE` prefetch servicing
 *      (`q4_wave_host_service_ple_mailbox`) on Oryon Perf cores.
 *   4. Atomic preemption signaling (`q4_wave_host_request_preempt`) for user
 *      cancel or voice barge-in.
 *   5. Wave reaping & cumulative telemetry (`q4_wave_host_reap_wave`,
 *      `q4_wave_host_summary_json`): propagates EMA state across waves and
 *      tracks exact RTTs saved, HMX M=16 cliff hits, and exit-reason counts.
 */
#ifndef Q4_SPEC_WAVE_HOST_H
#define Q4_SPEC_WAVE_HOST_H

#include "../include/q4_spec_wave.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_wave_host_stats_s {
    uint64_t waves_submitted;
    uint64_t waves_completed;
    uint64_t total_steps;
    uint64_t total_drafted;
    uint64_t total_accepted;
    uint64_t total_emitted;
    uint64_t total_rtt_saved;
    uint64_t total_hmx_cliff_steps;
    uint64_t total_cold_miss_exits;
    uint64_t total_eos_exits;
    uint64_t total_stop_exits;
    uint64_t total_preempt_exits;
    uint64_t total_deadline_exits;
    uint64_t total_rare_embd_exits;
    uint64_t total_ple_prefetches;
    uint64_t total_ple_tokens_prefetched;
    double   estimated_rtt_ms_saved;
} q4_wave_host_stats_t;

typedef struct q4_wave_host_ctx_s {
    bool                 initialized;
    bool                 is_16gb_resident;
    uint32_t             next_wave_id;
    uint32_t             default_max_steps;
    uint32_t             default_deadline_us;
    uint32_t             hot_embd_vocab_limit;
    float                rtt_ms_per_step_est;
    q4_wave_sample_cfg_t sample_cfg;
    q4_wave_dspark_cfg_t dspark_cfg;
    q4_wave_host_stats_t stats;
} q4_wave_host_ctx_t;

/* Callback invoked when DSP posts K candidate IDs to the async PLE mailbox.
 * Returns Q4_WAVE_OK (0) on success or negative error code. */
typedef int (*q4_wave_ple_fetch_fn)(void *user,
                                    uint32_t seq_pos,
                                    const int32_t *token_ids,
                                    uint32_t n_tokens);

/* Initialize host wave coordinator (is_16gb_resident=true enables K<=16 HMX cliff;
 * false enables 8 GB BigMoMo UFS pruning profile). */
int q4_wave_host_init(q4_wave_host_ctx_t *ctx,
                      uint32_t vocab_size,
                      bool is_16gb_resident,
                      float rtt_ms_per_step_est);

/* Configure sampling parameters (validated fail-closed). */
int q4_wave_host_set_sampling(q4_wave_host_ctx_t *ctx,
                              const q4_wave_sample_cfg_t *sample_cfg);

/* Configure DSpark + BigMoMo policy (validated fail-closed). */
int q4_wave_host_set_dspark(q4_wave_host_ctx_t *ctx,
                            const q4_wave_dspark_cfg_t *dspark_cfg);

/* Populate shared-memory descriptor for the next Q4_OP_AUTONOMOUS_SPEC_WAVE call. */
int q4_wave_host_prepare_wave(q4_wave_host_ctx_t *ctx,
                              q4_wave_shm_t *shm,
                              int32_t anchor_token_id,
                              uint32_t seq_pos,
                              uint32_t max_steps,
                              uint32_t max_new_tokens,
                              uint64_t seed_override);

/* Signal atomic preemption to an active DSP wave (clean exit at step boundary). */
void q4_wave_host_request_preempt(q4_wave_shm_t *shm);

/* Lock-free SPSC consumer: drains up to max_entries emitted tokens from shm->spsc.
 * Returns number of entries drained (0..max_entries). */
uint32_t q4_wave_host_poll_spsc(q4_wave_shm_t *shm,
                                q4_wave_spsc_entry_t *out_entries,
                                uint32_t max_entries);

/* Service a pending DSP PLE prefetch request if ple_mb.req_seq > ple_mb.ack_seq.
 * Returns 1 if a request was serviced, 0 if idle, or negative on invalid args. */
int q4_wave_host_service_ple_mailbox(q4_wave_host_ctx_t *ctx,
                                     q4_wave_shm_t *shm,
                                     q4_wave_ple_fetch_fn fetch_fn,
                                     void *fetch_user);

/* Reap completed wave result, drain remaining SPSC tokens, validate ABI invariants,
 * propagate updated accept/hit EMAs into ctx->dspark_cfg, and accumulate telemetry. */
int q4_wave_host_reap_wave(q4_wave_host_ctx_t *ctx,
                           q4_wave_shm_t *shm,
                           q4_wave_spsc_entry_t *out_remaining,
                           uint32_t max_remaining,
                           uint32_t *out_remaining_count);

/* Format compact JSON telemetry summary (returns bytes written or negative error). */
int q4_wave_host_summary_json(const q4_wave_host_ctx_t *ctx,
                              char *buf,
                              size_t buf_cap);

/* Human-readable exit reason string (never returns NULL). */
const char *q4_wave_exit_reason_name(uint32_t exit_reason);

#ifdef __cplusplus
}
#endif

#endif /* Q4_SPEC_WAVE_HOST_H */
