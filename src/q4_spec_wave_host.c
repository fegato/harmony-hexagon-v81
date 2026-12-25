/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/q4_spec_wave_host.c - Host-Side Persistent CDSP Spec-Wave Coordinator
 *
 * Strictly valid ISO C11, zero heap allocations, fail-closed validation,
 * lock-free acquire/release SPSC consumer & async PLE prefetch mailbox driver.
 */
#include "q4_spec_wave_host.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static inline float host_clampf(float x, float lo, float hi) {
    if (!isfinite(x)) return lo;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

const char *q4_wave_exit_reason_name(uint32_t exit_reason) {
    switch (exit_reason) {
        case Q4_WAVE_EXIT_COMPLETED:      return "completed";
        case Q4_WAVE_EXIT_COLD_MISS:      return "cold_miss";
        case Q4_WAVE_EXIT_EOS:            return "eos";
        case Q4_WAVE_EXIT_STOP_TOKEN:     return "stop_token";
        case Q4_WAVE_EXIT_PREEMPTED:      return "preempted";
        case Q4_WAVE_EXIT_DEADLINE:       return "deadline";
        case Q4_WAVE_EXIT_RARE_EMBD_MISS: return "rare_embd_miss";
        case Q4_WAVE_EXIT_RING_FULL:      return "ring_full";
        case Q4_WAVE_EXIT_ERROR:          return "error";
        default:                          return "unknown";
    }
}

int q4_wave_host_init(q4_wave_host_ctx_t *ctx,
                      uint32_t vocab_size,
                      bool is_16gb_resident,
                      float rtt_ms_per_step_est) {
    if (!ctx || vocab_size == 0u) return Q4_WAVE_ERR_INVALID_ARG;
    memset(ctx, 0, sizeof(*ctx));
    ctx->initialized = true;
    ctx->is_16gb_resident = is_16gb_resident;
    ctx->next_wave_id = 1u;
    ctx->default_max_steps = Q4_SPEC_WAVE_MAX_STEPS;
    ctx->default_deadline_us = Q4_SPEC_WAVE_DEFAULT_DEADLINE_US;
    ctx->hot_embd_vocab_limit = 0u; /* 0 = full vocab resident; caller sets 65536 for 64K slab */
    ctx->rtt_ms_per_step_est = (isfinite(rtt_ms_per_step_est) && rtt_ms_per_step_est >= 0.0f)
                                   ? rtt_ms_per_step_est
                                   : 3.5f;
    q4_wave_sample_cfg_default(&ctx->sample_cfg, vocab_size);
    q4_wave_dspark_cfg_default(&ctx->dspark_cfg, is_16gb_resident);
    return Q4_WAVE_OK;
}

int q4_wave_host_set_sampling(q4_wave_host_ctx_t *ctx,
                              const q4_wave_sample_cfg_t *sample_cfg) {
    if (!ctx || !ctx->initialized || !sample_cfg || sample_cfg->vocab_size == 0u) {
        return Q4_WAVE_ERR_INVALID_ARG;
    }
    if (sample_cfg->mode > (uint32_t)Q4_WAVE_SAMPLE_COUPLED_GUMBEL) {
        return Q4_WAVE_ERR_INVALID_ARG;
    }
    if (sample_cfg->n_stop_tokens > Q4_SPEC_WAVE_MAX_STOP_TOKENS) {
        return Q4_WAVE_ERR_INVALID_ARG;
    }
    q4_wave_sample_cfg_t clean = *sample_cfg;
    if (!isfinite(clean.temperature) || clean.temperature < 0.0f) {
        clean.temperature = 0.0f;
    }
    clean.top_p = host_clampf(clean.top_p, 1.0e-4f, 1.0f);
    clean.min_p = host_clampf(clean.min_p, 0.0f, 0.9999f);
    ctx->sample_cfg = clean;
    return Q4_WAVE_OK;
}

int q4_wave_host_set_dspark(q4_wave_host_ctx_t *ctx,
                            const q4_wave_dspark_cfg_t *dspark_cfg) {
    if (!ctx || !ctx->initialized || !dspark_cfg) return Q4_WAVE_ERR_INVALID_ARG;
    q4_wave_dspark_cfg_t clean = *dspark_cfg;
    if (clean.min_k < Q4_SPEC_WAVE_MIN_K) clean.min_k = Q4_SPEC_WAVE_MIN_K;
    if (clean.min_k > Q4_SPEC_WAVE_MAX_K) clean.min_k = Q4_SPEC_WAVE_MAX_K;
    if (clean.max_k < clean.min_k) clean.max_k = clean.min_k;
    if (clean.max_k > Q4_SPEC_WAVE_MAX_K) clean.max_k = Q4_SPEC_WAVE_MAX_K;
    if (clean.hmx_cliff_k < 2u || clean.hmx_cliff_k > Q4_SPEC_WAVE_MAX_K) {
        clean.hmx_cliff_k = Q4_SPEC_WAVE_HMX_CLIFF_K;
    }
    clean.tau_hi = host_clampf(clean.tau_hi, 0.0f, 1.0f);
    clean.tau_lo = host_clampf(clean.tau_lo, 0.0f, 1.0f);
    clean.ema_alpha = host_clampf(clean.ema_alpha, 0.05f, 0.90f);
    clean.ufs_bw_gbps = host_clampf(clean.ufs_bw_gbps, 0.25f, 20.0f);
    clean.dense_verify_ms = host_clampf(clean.dense_verify_ms, 0.5f, 500.0f);
    clean.draft_stage1_ms = host_clampf(clean.draft_stage1_ms, 0.0f, 100.0f);
    clean.draft_stage2_ms = host_clampf(clean.draft_stage2_ms, 0.0f, 100.0f);
    clean.ram_hit_rate_ema = host_clampf(clean.ram_hit_rate_ema, 0.0f, 1.0f);
    clean.accept_rate_ema = host_clampf(clean.accept_rate_ema, 0.05f, 0.995f);
    clean.cold_miss_spike_penalty = host_clampf(clean.cold_miss_spike_penalty, 0.0f, 1.0f);
    ctx->dspark_cfg = clean;
    ctx->is_16gb_resident = (clean.flags & Q4_DSPARK_FLAG_16GB_RESIDENT) != 0u;
    return Q4_WAVE_OK;
}

int q4_wave_host_prepare_wave(q4_wave_host_ctx_t *ctx,
                              q4_wave_shm_t *shm,
                              int32_t anchor_token_id,
                              uint32_t seq_pos,
                              uint32_t max_steps,
                              uint32_t max_new_tokens,
                              uint64_t seed_override) {
    if (!ctx || !ctx->initialized || !shm || anchor_token_id < 0 ||
        (uint32_t)anchor_token_id >= ctx->sample_cfg.vocab_size) {
        return Q4_WAVE_ERR_INVALID_ARG;
    }

    uint32_t eff_steps = (max_steps == 0u) ? ctx->default_max_steps : max_steps;
    if (eff_steps > Q4_SPEC_WAVE_MAX_STEPS) eff_steps = Q4_SPEC_WAVE_MAX_STEPS;
    if (eff_steps == 0u) eff_steps = 1u;

    uint32_t eff_deadline = ctx->default_deadline_us;
    if (eff_deadline == 0u || eff_deadline > Q4_SPEC_WAVE_MAX_DEADLINE_US) {
        eff_deadline = Q4_SPEC_WAVE_DEFAULT_DEADLINE_US;
    }

    memset(shm, 0, sizeof(*shm));
    atomic_init(&shm->ctrl.host_preempt, 0u);
    atomic_init(&shm->ctrl.dsp_active_step, 0u);
    atomic_init(&shm->ctrl.dsp_state, (uint32_t)Q4_WAVE_DSP_IDLE);

    shm->ctrl.magic = Q4_SPEC_WAVE_MAGIC;
    shm->ctrl.version = Q4_SPEC_WAVE_ABI_VERSION;
    shm->ctrl.opcode = Q4_OP_AUTONOMOUS_SPEC_WAVE;
    shm->ctrl.wave_id = ctx->next_wave_id++;
    shm->ctrl.max_steps = eff_steps;
    shm->ctrl.max_new_tokens = (max_new_tokens == 0u)
                                   ? (eff_steps * Q4_SPEC_WAVE_MAX_K)
                                   : max_new_tokens;
    shm->ctrl.deadline_us = eff_deadline;
    shm->ctrl.init_seq_pos = seq_pos;
    shm->ctrl.anchor_token_id = anchor_token_id;
    shm->ctrl.hot_embd_vocab_limit = ctx->hot_embd_vocab_limit;
    shm->ctrl.target_tap_layers[0] = Q4_SPEC_WAVE_TAP_0;
    shm->ctrl.target_tap_layers[1] = Q4_SPEC_WAVE_TAP_1;
    shm->ctrl.target_tap_layers[2] = Q4_SPEC_WAVE_TAP_2;
    shm->ctrl.target_tap_layers[3] = Q4_SPEC_WAVE_TAP_3;
    shm->ctrl.target_tap_layers[4] = Q4_SPEC_WAVE_TAP_4;

    shm->sample_cfg = ctx->sample_cfg;
    if (seed_override != 0ULL) {
        shm->sample_cfg.base_seed = seed_override;
    }
    shm->dspark_cfg = ctx->dspark_cfg;

    atomic_init(&shm->ple_mb.req_seq, 0u);
    atomic_init(&shm->ple_mb.ack_seq, 0u);

    atomic_init(&shm->spsc.write_idx, 0u);
    atomic_init(&shm->spsc.read_idx, 0u);
    shm->spsc.capacity = Q4_SPEC_WAVE_SPSC_CAP;
    shm->spsc.dropped = 0u;

    ctx->stats.waves_submitted++;
    return Q4_WAVE_OK;
}

void q4_wave_host_request_preempt(q4_wave_shm_t *shm) {
    if (!shm) return;
    atomic_store_explicit(&shm->ctrl.host_preempt, 1u, memory_order_release);
}

uint32_t q4_wave_host_poll_spsc(q4_wave_shm_t *shm,
                                q4_wave_spsc_entry_t *out_entries,
                                uint32_t max_entries) {
    if (!shm || !out_entries || max_entries == 0u) return 0u;
    q4_wave_spsc_ring_t *r = &shm->spsc;
    const uint32_t w = atomic_load_explicit(&r->write_idx, memory_order_acquire);
    uint32_t rd = atomic_load_explicit(&r->read_idx, memory_order_relaxed);
    uint32_t avail = w - rd;
    if (avail > Q4_SPEC_WAVE_SPSC_CAP) avail = Q4_SPEC_WAVE_SPSC_CAP;
    uint32_t to_read = (avail < max_entries) ? avail : max_entries;

    for (uint32_t i = 0u; i < to_read; ++i) {
        out_entries[i] = r->entries[(rd + i) & Q4_SPEC_WAVE_SPSC_MASK];
    }
    if (to_read > 0u) {
        atomic_store_explicit(&r->read_idx, rd + to_read, memory_order_release);
    }
    return to_read;
}

int q4_wave_host_service_ple_mailbox(q4_wave_host_ctx_t *ctx,
                                     q4_wave_shm_t *shm,
                                     q4_wave_ple_fetch_fn fetch_fn,
                                     void *fetch_user) {
    if (!ctx || !ctx->initialized || !shm) return Q4_WAVE_ERR_INVALID_ARG;
    q4_wave_ple_mailbox_t *mb = &shm->ple_mb;
    const uint32_t req = atomic_load_explicit(&mb->req_seq, memory_order_acquire);
    const uint32_t ack = atomic_load_explicit(&mb->ack_seq, memory_order_relaxed);
    if (req == ack) return 0;

    uint32_t n_toks = mb->n_tokens;
    if (n_toks > Q4_SPEC_WAVE_MAX_K) n_toks = Q4_SPEC_WAVE_MAX_K;
    int32_t local_ids[Q4_SPEC_WAVE_MAX_K];
    for (uint32_t i = 0u; i < n_toks; ++i) {
        local_ids[i] = mb->token_ids[i];
    }
    const uint32_t seq_pos = mb->seq_pos;

    int rc = Q4_WAVE_OK;
    if (fetch_fn && n_toks > 0u) {
        rc = fetch_fn(fetch_user, seq_pos, local_ids, n_toks);
    }

    mb->last_fetched_count = (rc == Q4_WAVE_OK) ? n_toks : 0u;
    mb->last_status = (rc == Q4_WAVE_OK) ? 0u : 1u;
    atomic_store_explicit(&mb->ack_seq, req, memory_order_release);

    ctx->stats.total_ple_prefetches++;
    if (rc == Q4_WAVE_OK) {
        ctx->stats.total_ple_tokens_prefetched += (uint64_t)n_toks;
    }
    return 1;
}

int q4_wave_host_reap_wave(q4_wave_host_ctx_t *ctx,
                           q4_wave_shm_t *shm,
                           q4_wave_spsc_entry_t *out_remaining,
                           uint32_t max_remaining,
                           uint32_t *out_remaining_count) {
    if (out_remaining_count) *out_remaining_count = 0u;
    if (!ctx || !ctx->initialized || !shm) return Q4_WAVE_ERR_INVALID_ARG;

    if (shm->result.magic != Q4_SPEC_WAVE_MAGIC ||
        shm->result.version != Q4_SPEC_WAVE_ABI_VERSION ||
        shm->result.wave_id != shm->ctrl.wave_id) {
        return Q4_WAVE_ERR_BAD_MAGIC;
    }

    if (out_remaining && max_remaining > 0u) {
        uint32_t drained = q4_wave_host_poll_spsc(shm, out_remaining, max_remaining);
        if (out_remaining_count) *out_remaining_count = drained;
    }

    const q4_wave_result_t *res = &shm->result;
    ctx->stats.waves_completed++;
    ctx->stats.total_steps += (uint64_t)res->steps_executed;
    ctx->stats.total_drafted += (uint64_t)res->total_drafted;
    ctx->stats.total_accepted += (uint64_t)res->total_accepted;
    ctx->stats.total_emitted += (uint64_t)res->total_emitted;
    ctx->stats.total_rtt_saved += (uint64_t)res->rtt_saved_count;
    ctx->stats.total_hmx_cliff_steps += (uint64_t)res->hmx_cliff_steps;
    ctx->stats.estimated_rtt_ms_saved += (double)res->rtt_saved_count * (double)ctx->rtt_ms_per_step_est;

    switch (res->exit_reason) {
        case Q4_WAVE_EXIT_COLD_MISS:      ctx->stats.total_cold_miss_exits++; break;
        case Q4_WAVE_EXIT_EOS:            ctx->stats.total_eos_exits++;       break;
        case Q4_WAVE_EXIT_STOP_TOKEN:     ctx->stats.total_stop_exits++;      break;
        case Q4_WAVE_EXIT_PREEMPTED:      ctx->stats.total_preempt_exits++;   break;
        case Q4_WAVE_EXIT_DEADLINE:       ctx->stats.total_deadline_exits++;  break;
        case Q4_WAVE_EXIT_RARE_EMBD_MISS: ctx->stats.total_rare_embd_exits++; break;
        default: break;
    }

    /* Propagate updated EMAs into the next wave's DSpark + BigMoMo policy */
    if (res->steps_executed > 0u) {
        ctx->dspark_cfg.accept_rate_ema = host_clampf(res->updated_accept_ema, 0.05f, 0.995f);
        ctx->dspark_cfg.ram_hit_rate_ema = host_clampf(res->updated_hit_rate_ema, 0.0f, 1.0f);
    }

    return res->status;
}

int q4_wave_host_summary_json(const q4_wave_host_ctx_t *ctx,
                              char *buf,
                              size_t buf_cap) {
    if (!ctx || !ctx->initialized || !buf || buf_cap == 0u) {
        return Q4_WAVE_ERR_INVALID_ARG;
    }
    const q4_wave_host_stats_t *st = &ctx->stats;
    const double mean_al = (st->total_steps > 0ULL)
                               ? ((double)st->total_emitted / (double)st->total_steps)
                               : 0.0;
    int n = snprintf(
        buf, buf_cap,
        "{\"waves\":%llu,\"steps\":%llu,\"emitted\":%llu,\"accepted\":%llu,"
        "\"mean_al\":%.4f,\"rtt_saved\":%llu,\"est_rtt_ms_saved\":%.2f,"
        "\"hmx_cliff_steps\":%llu,\"cold_miss_exits\":%llu,\"eos_exits\":%llu,"
        "\"preempt_exits\":%llu,\"ple_prefetches\":%llu}",
        (unsigned long long)st->waves_submitted,
        (unsigned long long)st->total_steps,
        (unsigned long long)st->total_emitted,
        (unsigned long long)st->total_accepted,
        mean_al,
        (unsigned long long)st->total_rtt_saved,
        st->estimated_rtt_ms_saved,
        (unsigned long long)st->total_hmx_cliff_steps,
        (unsigned long long)st->total_cold_miss_exits,
        (unsigned long long)st->total_eos_exits,
        (unsigned long long)st->total_preempt_exits,
        (unsigned long long)st->total_ple_prefetches);
    if (n < 0 || (size_t)n >= buf_cap) return Q4_WAVE_ERR_INTERNAL;
    return n;
}
