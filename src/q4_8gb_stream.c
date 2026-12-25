/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_8gb_stream.c - Harmony V7 8 GB RAM UFS Streaming & Adaptive-K Accelerator
 *
 * Implements:
 *   1. AL-Gated Adaptive K in {8, 4, 2, 1} DFlash2 UFS-Spill Controller
 *   2. Clustered preadv Contiguous Run-Merger with 4 KiB O_DIRECT & EFAULT bounce safety
 *   3. Non-Spinning Atomic Demand Priority Gate (NG-PERF-DEKKER-VIS compliant)
 *   4. Exact 48 KiB L0 Token-ID Hot LUT & Progressive Boot Window (boot_window=64)
 *   5. Arabic-Pinned 64K FR-Spec Hot lm_head Verifier & Candidate Partitioner
 */
#define _GNU_SOURCE
#include "q4_8gb_stream.h"
#include "q4_runtime.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

/* =========================================================================
 * 1. AL-Gated Adaptive K in {8, 4, 2, 1} DFlash2 UFS-Spill Controller
 * ========================================================================= */

void q4_8gb_adapt_k_cfg_default(q4_8gb_adapt_k_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->temp_corr      = 0.25;
    cfg->hyst_streak    = Q4_8GB_ADAPT_HYST_STREAK;
    cfg->reprobe_period = Q4_8GB_ADAPT_REPROBE_PERIOD;
}

void q4_8gb_adapt_k_init(q4_8gb_adapt_k_t *c, const q4_8gb_adapt_k_cfg_t *cfg) {
    if (!c) return;
    memset(c, 0, sizeof(*c));
    q4_8gb_adapt_k_cfg_t d;
    if (cfg) d = *cfg;
    else q4_8gb_adapt_k_cfg_default(&d);

    bool spill = false;
    if (d.force_ufs_spill) {
        spill = true;
    } else if (d.full_resident) {
        spill = false;
    } else if (d.ram_budget_mb > 0u && d.ram_budget_mb <= Q4_8GB_STREAM_BUDGET_CEIL_MB) {
        spill = true;
    } else if (d.has_expert_spill) {
        spill = true;
    } else if (d.mem_total_mb > 0.0 && d.mem_total_mb <= 8500.0) {
        spill = true;
    }

    c->ufs_spill_active = spill;
    c->current_k        = 8u;
    c->hyst_streak      = (d.hyst_streak > 0u) ? d.hyst_streak : Q4_8GB_ADAPT_HYST_STREAK;
    c->reprobe_period   = (d.reprobe_period > 0u) ? d.reprobe_period : Q4_8GB_ADAPT_REPROBE_PERIOD;
    c->temp_corr        = (isfinite(d.temp_corr) && d.temp_corr >= 0.0 && d.temp_corr <= 0.8)
                        ? d.temp_corr : 0.25;
    c->ema_al           = 4.5;
    c->ema_trials       = 3.0;
    c->ema_acc          = 2.25;
    c->ema_miss_rate    = spill ? 0.50 : 0.0;
    c->last_ufs_amp_ratio = 1.0;
}

void q4_8gb_adapt_k_reset(q4_8gb_adapt_k_t *c) {
    if (!c) return;
    const bool     spill   = c->ufs_spill_active;
    const uint32_t hyst    = c->hyst_streak;
    const uint32_t reprobe = c->reprobe_period;
    const double   tcorr   = c->temp_corr;
    memset(c, 0, sizeof(*c));
    c->ufs_spill_active   = spill;
    c->current_k          = 8u;
    c->hyst_streak        = hyst ? hyst : Q4_8GB_ADAPT_HYST_STREAK;
    c->reprobe_period     = reprobe ? reprobe : Q4_8GB_ADAPT_REPROBE_PERIOD;
    c->temp_corr          = tcorr;
    c->ema_al             = 4.5;
    c->ema_trials         = 3.0;
    c->ema_acc            = 2.25;
    c->ema_miss_rate      = spill ? 0.50 : 0.0;
    c->last_ufs_amp_ratio = 1.0;
}

/* Zipf-Mandelbrot cold-expert fan-out ratio U_cold(K)/U_cold(1) anchored to real
 * Qwen4-35B-A3B expert_stats_40x256.npz routing stats (1024 MiB fq1p5 ring). */
static double cold_unique_ratio_for_k(uint32_t k, double temp_corr) {
    double indep = 1.0;
    if (k <= 1u)      indep = 1.00;
    else if (k == 2u) indep = 1.91;
    else if (k <= 4u) indep = 3.65;
    else              indep = 6.60;
    double c = temp_corr;
    if (!isfinite(c) || c < 0.0) c = 0.0;
    if (c > 0.8) c = 0.8;
    return 1.0 + (1.0 - c) * (indep - 1.0);
}

double q4_8gb_ufs_amp_ratio(uint32_t k, double al, double temp_corr) {
    if (k <= 1u) return 1.0;
    if (!isfinite(al) || al < 1.0) al = 1.0;
    return cold_unique_ratio_for_k(k, temp_corr) / al;
}

static uint32_t adapt_k_next_down(uint32_t k) {
    if (k >= 8u) return 4u;
    if (k >= 4u) return 2u;
    return 1u;
}

static uint32_t adapt_k_next_up(uint32_t k) {
    if (k <= 1u) return 2u;
    if (k <= 2u) return 4u;
    return 8u;
}

static void adapt_k_count_cycle(q4_8gb_adapt_k_t *c, uint32_t k) {
    if (k >= 8u)      c->cycles_k8++;
    else if (k >= 4u) c->cycles_k4++;
    else if (k >= 2u) c->cycles_k2++;
    else              c->cycles_k1++;
}

static void adapt_k_update_miss(q4_8gb_adapt_k_t *c, double cache_hit_pct) {
    /* < 0.0 (or non-finite) is the "no telemetry" sentinel; 0.0 is a genuine 100% UFS miss! */
    if (!isfinite(cache_hit_pct) || cache_hit_pct < 0.0) return;
    double h = cache_hit_pct * 0.01;
    if (h < 0.0) h = 0.0;
    if (h > 1.0) h = 1.0;
    const double miss = 1.0 - h;
    if (!c->has_miss_sample) {
        c->ema_miss_rate   = miss;
        c->has_miss_sample = true;
    } else {
        c->ema_miss_rate = (1.0 - Q4_8GB_ADAPT_EMA_ALPHA) * c->ema_miss_rate
                         + Q4_8GB_ADAPT_EMA_ALPHA * miss;
    }
}

static void adapt_k_eval_transitions(q4_8gb_adapt_k_t *c,
                                     double eff_al,
                                     double p_hat,
                                     bool step_saturated) {
    const double miss = c->ema_miss_rate;
    const double amp  = q4_8gb_ufs_amp_ratio(c->current_k, eff_al, c->temp_corr);
    c->last_ufs_amp_ratio = amp;

    if (!isfinite(p_hat) || p_hat < 0.0) p_hat = 0.0;
    if (p_hat > 0.999) p_hat = 0.999;

    /* High cache hit rate (>= 95% -> miss <= 0.05) acts like RAM-resident: keep K=8! */
    const bool heavy_spill = (miss >= 0.15);
    const bool severe_ufs  = (miss >= 0.65);

    bool want_down = false;
    bool want_up   = false;

    if (!heavy_spill) {
        want_up = (c->current_k < 8u);
    } else if (c->current_k == 8u) {
        if (eff_al < Q4_8GB_AL_DOWN_K8_TO_K4 || amp > Q4_8GB_UFS_AMP_CLIFF_RATIO) {
            want_down = true;
        }
    } else if (c->current_k == 4u) {
        /* Preserve K=4 on high-AL Code (p_hat >= 0.70, EMA AL >= 2.80, or saturated step) even
         * under severe UFS miss (91% miss on 2800 MiB), keeping low-AL Arabic step-down intact. */
        const bool high_al_hold_k4 = step_saturated ||
                                     (p_hat >= Q4_8GB_K4_HOLD_P_HAT_MIN) ||
                                     (eff_al >= Q4_8GB_K4_HOLD_AL_MIN);
        if (!high_al_hold_k4 &&
            (eff_al < Q4_8GB_AL_DOWN_K4_TO_K2 ||
             (severe_ufs && amp > Q4_8GB_UFS_AMP_CLIFF_RATIO))) {
            want_down = true;
        } else if (eff_al >= Q4_8GB_AL_UP_K4_TO_K8 &&
                   q4_8gb_ufs_amp_ratio(8u, eff_al, c->temp_corr) <= Q4_8GB_UFS_AMP_CLIFF_RATIO) {
            want_up = true;
        }
    } else if (c->current_k == 2u) {
        const bool high_p_hat  = (p_hat >= Q4_8GB_K4_HOLD_P_HAT_MIN);
        const bool high_acc_k2 = step_saturated || high_p_hat;
        if (!high_acc_k2 &&
            (eff_al <= Q4_8GB_AL_DOWN_K2_TO_K1 ||
             (severe_ufs && eff_al < 2.30))) {
            want_down = true;
        } else if (eff_al >= Q4_8GB_AL_UP_K2_TO_K4 ||
                   (high_p_hat && eff_al >= Q4_8GB_AL_DOWN_K4_TO_K2)) {
            want_up = true;
        }
    } else {
        /* current_k == 1u */
        if (eff_al >= Q4_8GB_AL_UP_K1_TO_K2) {
            want_up = true;
        }
    }

    if (want_down) {
        c->up_streak = 0u;
        c->down_streak++;
        if (c->down_streak >= c->hyst_streak && c->current_k > 1u) {
            c->current_k            = adapt_k_next_down(c->current_k);
            c->down_streak          = 0u;
            c->ar_steps_since_probe = 0u;
            c->pending_reprobe      = false;
            c->step_downs++;
        }
    } else if (want_up) {
        c->down_streak = 0u;
        c->up_streak++;
        if (c->up_streak >= c->hyst_streak && c->current_k < 8u) {
            c->current_k            = adapt_k_next_up(c->current_k);
            c->up_streak            = 0u;
            c->ar_steps_since_probe = 0u;
            c->pending_reprobe      = false;
            c->step_ups++;
        }
    } else {
        /* Inside hysteresis deadband: hold current rung steady without oscillation */
        c->down_streak = 0u;
        c->up_streak   = 0u;
    }
}

uint32_t q4_8gb_adapt_k_choose_k(const q4_8gb_adapt_k_t *c) {
    if (!c || !c->ufs_spill_active) return 8u;
    if (c->current_k == 1u && c->pending_reprobe) return 2u;
    return c->current_k;
}

uint32_t q4_8gb_adapt_k_cap_draft_n(q4_8gb_adapt_k_t *c,
                                    double cache_hit_pct,
                                    uint32_t req_draft_n) {
    if (!c || !c->ufs_spill_active) return req_draft_n;
    adapt_k_update_miss(c, cache_hit_pct);
    const uint32_t k = q4_8gb_adapt_k_choose_k(c);
    if (k <= 1u) return 0u;
    const uint32_t max_dn = k - 1u;
    return (req_draft_n > max_dn) ? max_dn : req_draft_n;
}

uint32_t q4_8gb_adapt_k_observe_al(q4_8gb_adapt_k_t *c,
                                   double observed_al,
                                   double cache_hit_pct) {
    if (!c) return 8u;
    if (!c->ufs_spill_active) {
        c->total_updates++;
        c->cycles_k8++;
        return 8u;
    }
    adapt_k_update_miss(c, cache_hit_pct);
    if (!isfinite(observed_al) || observed_al < 1.0) observed_al = 1.0;
    if (observed_al > 8.0) observed_al = 8.0;

    if (!c->has_al_sample) {
        c->ema_al        = observed_al;
        c->has_al_sample = true;
    } else {
        c->ema_al = (1.0 - Q4_8GB_ADAPT_EMA_ALPHA) * c->ema_al
                  + Q4_8GB_ADAPT_EMA_ALPHA * observed_al;
    }
    c->pending_reprobe = false;
    c->total_updates++;
    const double implied_p_hat = (c->ema_al > 1.0) ? ((c->ema_al - 1.0) / c->ema_al) : 0.0;
    adapt_k_eval_transitions(c, c->ema_al, implied_p_hat, false);
    adapt_k_count_cycle(c, c->current_k);
    return c->current_k;
}

uint32_t q4_8gb_adapt_k_observe_step(q4_8gb_adapt_k_t *c,
                                     uint32_t actual_dn,
                                     uint32_t accepted,
                                     double cache_hit_pct) {
    if (!c) return 8u;
    if (!c->ufs_spill_active) {
        c->total_updates++;
        c->cycles_k8++;
        return 8u;
    }
    if (actual_dn == 0u) {
        q4_8gb_adapt_k_observe_ar_step(c, cache_hit_pct);
        return q4_8gb_adapt_k_choose_k(c);
    }
    if (actual_dn > 7u) actual_dn = 7u;
    if (accepted > actual_dn) accepted = actual_dn;

    adapt_k_update_miss(c, cache_hit_pct);

    const double step_al = 1.0 + (double)accepted;
    /* Unbiased truncated-geometric per-token acceptance probability p_hat:
     * allows K=2 and K=4 to detect saturation (accepted == actual_dn) and promote up! */
    const uint32_t n_trials = (accepted < actual_dn) ? (accepted + 1u) : actual_dn;
    c->ema_acc    = (1.0 - Q4_8GB_ADAPT_EMA_ALPHA) * c->ema_acc    + Q4_8GB_ADAPT_EMA_ALPHA * (double)accepted;
    c->ema_trials = (1.0 - Q4_8GB_ADAPT_EMA_ALPHA) * c->ema_trials + Q4_8GB_ADAPT_EMA_ALPHA * (double)n_trials;

    double p_hat = (c->ema_trials > 1e-9) ? (c->ema_acc / c->ema_trials) : 0.65;
    if (!isfinite(p_hat) || p_hat < 0.0) p_hat = 0.0;
    if (p_hat > 0.999) p_hat = 0.999;

    const double al_proj8 = (p_hat >= 0.998)
                          ? 8.0
                          : ((1.0 - pow(p_hat, 8.0)) / (1.0 - p_hat));

    /* When capped at actual_dn < 7 and saturated, feed projected AL_8 so K=2->4->8 can recover */
    const double sample_al = (actual_dn < 7u && accepted == actual_dn && al_proj8 > step_al)
                           ? al_proj8 : step_al;
    if (!c->has_al_sample) {
        c->ema_al        = sample_al;
        c->has_al_sample = true;
    } else {
        c->ema_al = (1.0 - Q4_8GB_ADAPT_EMA_ALPHA) * c->ema_al
                  + Q4_8GB_ADAPT_EMA_ALPHA * sample_al;
    }

    c->pending_reprobe = false;
    c->total_updates++;
    adapt_k_eval_transitions(c, c->ema_al, p_hat, accepted == actual_dn);
    adapt_k_count_cycle(c, c->current_k);
    return c->current_k;
}

void q4_8gb_adapt_k_observe_ar_step(q4_8gb_adapt_k_t *c, double cache_hit_pct) {
    if (!c || !c->ufs_spill_active) return;
    adapt_k_update_miss(c, cache_hit_pct);
    c->total_updates++;
    c->cycles_k1++;
    if (c->current_k == 1u) {
        c->ar_steps_since_probe++;
        if (c->ar_steps_since_probe >= c->reprobe_period) {
            c->ar_steps_since_probe = 0u;
            c->pending_reprobe      = true;
            c->reprobes++;
        }
    }
}

/* =========================================================================
 * 2. Clustered preadv Contiguous Run-Merger (O_DIRECT 4 KiB Aligned)
 * ========================================================================= */

bool q4_8gb_io_req_is_4k_aligned(const q4_8gb_io_req_t *req) {
    if (!req || req->byte_len == 0u || !req->dst_ptr) return false;
    if ((req->file_offset & (uint64_t)(Q4_8GB_ODIRECT_ALIGN - 1u)) != 0ULL) return false;
    if ((req->byte_len & (Q4_8GB_ODIRECT_ALIGN - 1u)) != 0u) return false;
    if (req->file_offset > (uint64_t)INT64_MAX - (uint64_t)req->byte_len) return false;
    return true;
}

int q4_8gb_plan_preadv_runs(const q4_8gb_io_req_t *reqs,
                            uint32_t n_reqs,
                            uint32_t max_run_bytes,
                            bool require_4k_align,
                            uint32_t *out_sorted_order,
                            q4_8gb_preadv_run_t *out_runs,
                            uint32_t max_runs) {
    if (n_reqs == 0u) return 0;
    if (!reqs || !out_sorted_order || !out_runs || n_reqs > Q4_8GB_MAX_BATCH_REQS) {
        return -1;
    }

    uint32_t run_cap = (max_run_bytes > 0u) ? max_run_bytes : Q4_8GB_DEFAULT_MAX_RUN_BYTES;
    if (run_cap > Q4_8GB_MAX_RUN_BYTES_CAP) run_cap = Q4_8GB_MAX_RUN_BYTES_CAP;
    if (require_4k_align) {
        run_cap &= ~(Q4_8GB_ODIRECT_ALIGN - 1u);
        if (run_cap < Q4_8GB_ODIRECT_ALIGN) run_cap = Q4_8GB_ODIRECT_ALIGN;
    }

    /* Validate all requests fail-closed & initialize index order */
    for (uint32_t i = 0u; i < n_reqs; i++) {
        if (!reqs[i].dst_ptr || reqs[i].byte_len == 0u ||
            reqs[i].byte_len > Q4_8GB_MAX_RUN_BYTES_CAP) {
            return -1;
        }
        if (reqs[i].file_offset > (uint64_t)INT64_MAX - (uint64_t)reqs[i].byte_len) return -1;
        if (require_4k_align && !q4_8gb_io_req_is_4k_aligned(&reqs[i])) return -1;
        out_sorted_order[i] = i;
    }

    /* Deterministic insertion sort by (file_offset ASC, req_id ASC) — zero heap alloc! */
    for (uint32_t i = 1u; i < n_reqs; i++) {
        const uint32_t key_idx = out_sorted_order[i];
        const uint64_t key_off = reqs[key_idx].file_offset;
        const uint32_t key_id  = reqs[key_idx].req_id;
        uint32_t j = i;
        while (j > 0u) {
            const uint32_t prev_idx = out_sorted_order[j - 1u];
            const uint64_t prev_off = reqs[prev_idx].file_offset;
            if (prev_off < key_off || (prev_off == key_off && reqs[prev_idx].req_id <= key_id)) {
                break;
            }
            out_sorted_order[j] = prev_idx;
            j--;
        }
        out_sorted_order[j] = key_idx;
    }

    /* Fail-closed overlap rejection after ascending offset sort */
    for (uint32_t i = 1u; i < n_reqs; i++) {
        const q4_8gb_io_req_t *prev = &reqs[out_sorted_order[i - 1u]];
        const q4_8gb_io_req_t *cur  = &reqs[out_sorted_order[i]];
        if (cur->file_offset < prev->file_offset + (uint64_t)prev->byte_len) {
            return -1;
        }
    }

    /* Merge strictly contiguous spans up to run_cap and Q4_8GB_MAX_RUN_IOV */
    uint32_t n_runs = 0u;
    uint32_t i = 0u;
    while (i < n_reqs) {
        if (n_runs >= max_runs) return -1;
        const q4_8gb_io_req_t *first = &reqs[out_sorted_order[i]];
        uint64_t cur_end    = first->file_offset + (uint64_t)first->byte_len;
        uint32_t run_bytes  = first->byte_len;
        uint32_t cnt        = 1u;
        bool     any_dmabuf = first->is_dmabuf;

        while (i + cnt < n_reqs && cnt < Q4_8GB_MAX_RUN_IOV) {
            const q4_8gb_io_req_t *nxt = &reqs[out_sorted_order[i + cnt]];
            if (nxt->file_offset != cur_end) break;
            if (nxt->byte_len > run_cap || run_bytes > run_cap - nxt->byte_len) break;
            cur_end   += (uint64_t)nxt->byte_len;
            run_bytes += nxt->byte_len;
            if (nxt->is_dmabuf) any_dmabuf = true;
            cnt++;
        }

        out_runs[n_runs].file_offset  = first->file_offset;
        out_runs[n_runs].total_bytes  = run_bytes;
        out_runs[n_runs].first_sorted = i;
        out_runs[n_runs].count        = cnt;
        out_runs[n_runs].any_dmabuf   = any_dmabuf;
        n_runs++;
        i += cnt;
    }

    return (int)n_runs;
}

static ssize_t pread_exact_loop(int fd, uint8_t *dst, size_t len, uint64_t off,
                                bool o_direct, int *out_errno) {
    if (out_errno) *out_errno = 0;
    size_t done = 0u;
    while (done < len) {
        ssize_t r = pread(fd, dst + done, len - done, (off_t)(off + (uint64_t)done));
        if (r < 0) {
            int e = errno;
            if (e == EINTR) continue;
            if (out_errno) *out_errno = e;
            return -1;
        }
        if (r == 0) {
            if (out_errno) *out_errno = EIO;
            return -1;
        }
        done += (size_t)r;
    }
    if (!o_direct && done > 0u) {
        (void)q4_fadvise_dontneed(fd, off, (uint64_t)done);
    }
    return (ssize_t)done;
}

static int preadv_exact_run(int fd,
                            bool o_direct,
                            const q4_8gb_io_req_t *reqs,
                            const uint32_t *sorted_order,
                            const q4_8gb_preadv_run_t *run,
                            int *out_errno) {
    if (out_errno) *out_errno = 0;
    if (run->count == 0u || run->count > Q4_8GB_MAX_RUN_IOV) return -1;

    struct iovec iovs[Q4_8GB_MAX_RUN_IOV];
    for (uint32_t k = 0u; k < run->count; k++) {
        const q4_8gb_io_req_t *rq = &reqs[sorted_order[run->first_sorted + k]];
        iovs[k].iov_base = rq->dst_ptr;
        iovs[k].iov_len  = (size_t)rq->byte_len;
    }

    uint32_t cur_iov  = 0u;
    size_t   done     = 0u;
    const size_t want = (size_t)run->total_bytes;

    while (done < want && cur_iov < run->count) {
        ssize_t r = preadv(fd, &iovs[cur_iov], (int)(run->count - cur_iov),
                           (off_t)(run->file_offset + (uint64_t)done));
        if (r < 0) {
            int e = errno;
            if (e == EINTR) continue;
            if (out_errno) *out_errno = e;
            return -1;
        }
        if (r == 0) {
            if (out_errno) *out_errno = EIO;
            return -1;
        }
        size_t adv = (size_t)r;
        done += adv;
        while (adv > 0u && cur_iov < run->count) {
            if (adv >= iovs[cur_iov].iov_len) {
                adv -= iovs[cur_iov].iov_len;
                cur_iov++;
            } else {
                iovs[cur_iov].iov_base = (uint8_t *)iovs[cur_iov].iov_base + adv;
                iovs[cur_iov].iov_len -= adv;
                adv = 0u;
            }
        }
    }

    if (!o_direct && done > 0u) {
        (void)q4_fadvise_dontneed(fd, run->file_offset, (uint64_t)done);
    }
    return (done == want) ? 0 : -1;
}

static int ensure_aligned_bounce(uint8_t **io_bounce, size_t *io_bounce_cap, size_t min_bytes) {
    size_t need = (min_bytes + (size_t)(Q4_8GB_ODIRECT_ALIGN - 1u))
                & ~(size_t)(Q4_8GB_ODIRECT_ALIGN - 1u);
    if (need < Q4_8GB_ODIRECT_ALIGN) need = Q4_8GB_ODIRECT_ALIGN;
    if (!(*io_bounce) || *io_bounce_cap < need) {
        size_t palign = q4_page_align_bytes();
        if (palign < Q4_8GB_ODIRECT_ALIGN) palign = Q4_8GB_ODIRECT_ALIGN;
        void *nb = NULL;
        if (posix_memalign(&nb, palign, need) != 0 || !nb) return -1;
        free(*io_bounce);
        *io_bounce     = (uint8_t *)nb;
        *io_bounce_cap = need;
    }
    return 0;
}

static int bounce_read_single(int fd,
                              bool o_direct,
                              const q4_8gb_io_req_t *rq,
                              uint8_t **io_bounce,
                              size_t *io_bounce_cap) {
    if (!rq || !rq->dst_ptr || rq->byte_len == 0u ||
        rq->byte_len > Q4_8GB_MAX_RUN_BYTES_CAP) {
        return -1;
    }
    if (ensure_aligned_bounce(io_bounce, io_bounce_cap, (size_t)rq->byte_len) != 0) {
        return -1;
    }
    ssize_t r = pread_exact_loop(fd, *io_bounce, (size_t)rq->byte_len,
                                 rq->file_offset, o_direct, NULL);
    if (r != (ssize_t)rq->byte_len) return -1;
    memcpy(rq->dst_ptr, *io_bounce, (size_t)rq->byte_len);
    return 0;
}

static int bounce_read_run(int fd,
                           bool o_direct,
                           const q4_8gb_io_req_t *reqs,
                           const uint32_t *sorted_order,
                           const q4_8gb_preadv_run_t *run,
                           uint8_t **io_bounce,
                           size_t *io_bounce_cap) {
    if (ensure_aligned_bounce(io_bounce, io_bounce_cap, (size_t)run->total_bytes) != 0) {
        return -1;
    }

    ssize_t r = pread_exact_loop(fd, *io_bounce, (size_t)run->total_bytes,
                                 run->file_offset, o_direct, NULL);
    if (r != (ssize_t)run->total_bytes) return -1;

    size_t off = 0u;
    for (uint32_t k = 0u; k < run->count; k++) {
        const q4_8gb_io_req_t *rq = &reqs[sorted_order[run->first_sorted + k]];
        if (!rq->dst_ptr || rq->byte_len > run->total_bytes ||
            off > (size_t)run->total_bytes - (size_t)rq->byte_len) {
            return -1;
        }
        memcpy(rq->dst_ptr, (*io_bounce) + off, (size_t)rq->byte_len);
        off += (size_t)rq->byte_len;
    }
    return 0;
}

int q4_8gb_exec_preadv_runs(int fd,
                            bool o_direct,
                            const q4_8gb_io_req_t *reqs,
                            uint32_t n_reqs,
                            const uint32_t *sorted_order,
                            const q4_8gb_preadv_run_t *runs,
                            uint32_t n_runs,
                            q4_8gb_preadv_stats_t *out_stats) {
    q4_8gb_preadv_stats_t st;
    memset(&st, 0, sizeof(st));
    st.total_reqs = n_reqs;
    st.total_runs = n_runs;
    if (n_reqs == 0u) {
        if (out_stats) *out_stats = st;
        return 0;
    }
    if (n_runs == 0u || fd < 0 || !reqs || !sorted_order || !runs) {
        if (out_stats) *out_stats = st;
        return -1;
    }

    uint8_t *bounce = NULL;
    size_t   bounce_cap = 0u;
    int      rc = 0;

    for (uint32_t r = 0u; r < n_runs; r++) {
        const q4_8gb_preadv_run_t *run = &runs[r];
        if (run->first_sorted >= n_reqs || run->count == 0u ||
            run->count > n_reqs - run->first_sorted ||
            run->count > Q4_8GB_MAX_RUN_IOV ||
            run->total_bytes == 0u || run->total_bytes > Q4_8GB_MAX_RUN_BYTES_CAP ||
            run->file_offset > (uint64_t)INT64_MAX - (uint64_t)run->total_bytes) {
            rc = -1;
            break;
        }
        uint64_t sum_bytes = 0ULL;
        uint64_t expected_off = run->file_offset;
        bool run_meta_ok = true;
        for (uint32_t k = 0u; k < run->count; k++) {
            const uint32_t idx = sorted_order[run->first_sorted + k];
            if (idx >= n_reqs || !reqs[idx].dst_ptr || reqs[idx].byte_len == 0u ||
                reqs[idx].file_offset != expected_off) {
                run_meta_ok = false;
                break;
            }
            expected_off += (uint64_t)reqs[idx].byte_len;
            sum_bytes    += (uint64_t)reqs[idx].byte_len;
        }
        if (!run_meta_ok || sum_bytes != (uint64_t)run->total_bytes) {
            rc = -1;
            break;
        }

        bool run_ok = false;
        if (o_direct && run->any_dmabuf) {
            /* Proactive NG-ODIR-DMABUF bounce: single aligned pread() + scatter memcpy */
            if (bounce_read_run(fd, o_direct, reqs, sorted_order, run, &bounce, &bounce_cap) == 0) {
                run_ok = true;
                st.efault_bounces++;
                st.bytes_read += (uint64_t)run->total_bytes;
                if (run->count > 1u) st.syscalls_saved += (run->count - 1u);
            }
        } else {
            int pv_err = 0;
            if (preadv_exact_run(fd, o_direct, reqs, sorted_order, run, &pv_err) == 0) {
                run_ok = true;
                st.bytes_read += (uint64_t)run->total_bytes;
                if (run->count > 1u) st.syscalls_saved += (run->count - 1u);
            } else if (o_direct && (pv_err == EFAULT || pv_err == EINVAL)) {
                /* Automatic VM_PFNMAP / unaligned-dst O_DIRECT bounce recovery */
                if (bounce_read_run(fd, o_direct, reqs, sorted_order, run, &bounce, &bounce_cap) == 0) {
                    run_ok = true;
                    st.efault_bounces++;
                    st.bytes_read += (uint64_t)run->total_bytes;
                    if (run->count > 1u) st.syscalls_saved += (run->count - 1u);
                }
            }
        }

        if (!run_ok) {
            /* Per-request fallback to isolate failures cleanly (NG-ODIR-DMABUF safe!) */
            bool all_singles_ok = true;
            for (uint32_t k = 0u; k < run->count; k++) {
                const q4_8gb_io_req_t *rq = &reqs[sorted_order[run->first_sorted + k]];
                bool single_ok = false;
                if (o_direct && rq->is_dmabuf) {
                    if (bounce_read_single(fd, o_direct, rq, &bounce, &bounce_cap) == 0) {
                        single_ok = true;
                        st.efault_bounces++;
                    }
                } else {
                    int pe = 0;
                    ssize_t got = pread_exact_loop(fd, rq->dst_ptr, (size_t)rq->byte_len,
                                                   rq->file_offset, o_direct, &pe);
                    if (got == (ssize_t)rq->byte_len) {
                        single_ok = true;
                    } else if (o_direct && (pe == EFAULT || pe == EINVAL)) {
                        if (bounce_read_single(fd, o_direct, rq, &bounce, &bounce_cap) == 0) {
                            single_ok = true;
                            st.efault_bounces++;
                        }
                    }
                }
                if (!single_ok) {
                    all_singles_ok = false;
                } else {
                    st.fallback_singles++;
                    st.bytes_read += (uint64_t)rq->byte_len;
                }
            }
            if (!all_singles_ok) rc = -1;
        }
    }

    free(bounce);
    if (out_stats) *out_stats = st;
    return rc;
}

/* =========================================================================
 * 3. Non-Spinning Atomic Demand Priority Gate (NG-PERF-DEKKER-VIS Compliant)
 *    - ZERO seq_cst fences, ZERO sched_yield() spin loops, ZERO Doze burn!
 *    - Uncontended prefetcher check: 1 relaxed atomic load (~0.5 ns).
 *    - Contended prefetcher: instant defer (max_wait_ms==0) or futex condvar sleep.
 * ========================================================================= */

void q4_demand_gate_init(q4_demand_priority_gate_t *g) {
    if (!g) return;
    memset(g, 0, sizeof(*g));
    atomic_init(&g->demand_active, 0u);
    atomic_init(&g->prefetch_active, 0u);
    atomic_init(&g->waiters, 0u);
    atomic_init(&g->demand_entries, 0ULL);
    atomic_init(&g->prefetch_admits, 0ULL);
    atomic_init(&g->prefetch_yields, 0ULL);
    atomic_init(&g->prefetch_preemptions, 0ULL);

    if (pthread_mutex_init(&g->wait_mu, NULL) == 0) {
        pthread_condattr_t attr;
        bool mono = false;
        int cv_rc = -1;
        if (pthread_condattr_init(&attr) == 0) {
#if defined(CLOCK_MONOTONIC)
            if (pthread_condattr_setclock(&attr, CLOCK_MONOTONIC) == 0) {
                mono = true;
            }
#endif
            cv_rc = pthread_cond_init(&g->wait_cv, &attr);
            pthread_condattr_destroy(&attr);
        } else {
            cv_rc = pthread_cond_init(&g->wait_cv, NULL);
        }
        if (cv_rc == 0) {
            g->sync_init        = true;
            g->use_monotonic_cv = mono;
        } else {
            pthread_mutex_destroy(&g->wait_mu);
        }
    }
}

void q4_demand_gate_destroy(q4_demand_priority_gate_t *g) {
    if (!g || !g->sync_init) return;
    pthread_cond_destroy(&g->wait_cv);
    pthread_mutex_destroy(&g->wait_mu);
    g->sync_init        = false;
    g->use_monotonic_cv = false;
}

void q4_demand_gate_wake_all(q4_demand_priority_gate_t *g) {
    if (!g || !g->sync_init) return;
    pthread_mutex_lock(&g->wait_mu);
    if (atomic_load_explicit(&g->waiters, memory_order_relaxed) > 0u) {
        pthread_cond_broadcast(&g->wait_cv);
    }
    pthread_mutex_unlock(&g->wait_mu);
}

void q4_demand_gate_enter(q4_demand_priority_gate_t *g) {
    if (!g) return;
    atomic_fetch_add_explicit(&g->demand_active, 1u, memory_order_release);
    atomic_fetch_add_explicit(&g->demand_entries, 1ULL, memory_order_relaxed);
}

void q4_demand_gate_exit(q4_demand_priority_gate_t *g) {
    if (!g) return;
    uint32_t cur = atomic_load_explicit(&g->demand_active, memory_order_acquire);
    while (cur > 0u) {
        if (atomic_compare_exchange_weak_explicit(
                &g->demand_active, &cur, cur - 1u,
                memory_order_acq_rel, memory_order_acquire)) {
            if (cur == 1u && g->sync_init) {
                /* Transitioned 1 -> 0: synchronize under wait_mu so zero lost wakeups */
                pthread_mutex_lock(&g->wait_mu);
                if (atomic_load_explicit(&g->waiters, memory_order_relaxed) > 0u) {
                    pthread_cond_broadcast(&g->wait_cv);
                }
                pthread_mutex_unlock(&g->wait_mu);
            }
            return;
        }
    }
}

bool q4_demand_gate_has_demand(const q4_demand_priority_gate_t *g) {
    if (!g) return false;
    return atomic_load_explicit(&g->demand_active, memory_order_relaxed) != 0u;
}

bool q4_demand_gate_try_prefetch_enter(q4_demand_priority_gate_t *g) {
    if (!g) return true;
    /* Non-spinning relaxed check: immediately defer if demand is active */
    if (atomic_load_explicit(&g->demand_active, memory_order_relaxed) != 0u) {
        atomic_fetch_add_explicit(&g->prefetch_yields, 1ULL, memory_order_relaxed);
        return false;
    }
    atomic_fetch_add_explicit(&g->prefetch_active, 1u, memory_order_acq_rel);
    if (atomic_load_explicit(&g->demand_active, memory_order_acquire) != 0u) {
        atomic_fetch_sub_explicit(&g->prefetch_active, 1u, memory_order_release);
        atomic_fetch_add_explicit(&g->prefetch_preemptions, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&g->prefetch_yields, 1ULL, memory_order_relaxed);
        return false;
    }
    atomic_fetch_add_explicit(&g->prefetch_admits, 1ULL, memory_order_relaxed);
    return true;
}

void q4_demand_gate_prefetch_exit(q4_demand_priority_gate_t *g) {
    if (!g) return;
    uint32_t cur = atomic_load_explicit(&g->prefetch_active, memory_order_acquire);
    while (cur > 0u) {
        if (atomic_compare_exchange_weak_explicit(
                &g->prefetch_active, &cur, cur - 1u,
                memory_order_acq_rel, memory_order_acquire)) {
            return;
        }
    }
}

bool q4_demand_gate_prefetch_should_yield(const q4_demand_priority_gate_t *g) {
    if (!g) return false;
    return atomic_load_explicit(&g->demand_active, memory_order_relaxed) != 0u;
}

bool q4_demand_gate_wait_if_demand(q4_demand_priority_gate_t *g, uint32_t max_wait_ms) {
    if (!g) return true;
    /* Uncontended fast path: 1 relaxed atomic load, 0 mutexes, 0 fences, 0 yields */
    if (atomic_load_explicit(&g->demand_active, memory_order_relaxed) == 0u) {
        return true;
    }
    atomic_fetch_add_explicit(&g->prefetch_yields, 1ULL, memory_order_relaxed);
    if (max_wait_ms == 0u || !g->sync_init) {
        return false;
    }

    struct timespec ts;
    memset(&ts, 0, sizeof(ts));
#if defined(CLOCK_MONOTONIC)
    clockid_t clk = g->use_monotonic_cv ? CLOCK_MONOTONIC : CLOCK_REALTIME;
#else
    clockid_t clk = CLOCK_REALTIME;
#endif
    if (clock_gettime(clk, &ts) != 0) {
        return atomic_load_explicit(&g->demand_active, memory_order_acquire) == 0u;
    }
    const uint64_t add_ns = (uint64_t)max_wait_ms * 1000000ULL;
    const uint64_t tot_ns = (uint64_t)ts.tv_nsec + add_ns;
    ts.tv_sec += (time_t)(tot_ns / 1000000000ULL);
    ts.tv_nsec = (long)(tot_ns % 1000000000ULL);

    pthread_mutex_lock(&g->wait_mu);
    atomic_fetch_add_explicit(&g->waiters, 1u, memory_order_relaxed);
    while (atomic_load_explicit(&g->demand_active, memory_order_acquire) != 0u) {
        int rc = pthread_cond_timedwait(&g->wait_cv, &g->wait_mu, &ts);
        if (rc == ETIMEDOUT || (rc != 0 && rc != EINTR)) {
            break;
        }
    }
    atomic_fetch_sub_explicit(&g->waiters, 1u, memory_order_relaxed);
    pthread_mutex_unlock(&g->wait_mu);

    return atomic_load_explicit(&g->demand_active, memory_order_acquire) == 0u;
}

void q4_demand_gate_get_stats(const q4_demand_priority_gate_t *g,
                              q4_demand_gate_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!g) return;
    out->demand_active        = atomic_load_explicit(&g->demand_active, memory_order_acquire);
    out->prefetch_active      = atomic_load_explicit(&g->prefetch_active, memory_order_acquire);
    out->demand_entries       = atomic_load_explicit(&g->demand_entries, memory_order_relaxed);
    out->prefetch_admits      = atomic_load_explicit(&g->prefetch_admits, memory_order_relaxed);
    out->prefetch_yields      = atomic_load_explicit(&g->prefetch_yields, memory_order_relaxed);
    out->prefetch_preemptions = atomic_load_explicit(&g->prefetch_preemptions, memory_order_relaxed);
}

/* =========================================================================
 * 4. Exact 48 KiB L0 Token-ID Hot LUT & Progressive Boot Window (boot_window=64)
 * ========================================================================= */

void q4_8gb_l0_lut_init(q4_8gb_l0_lut_t *lut) {
    if (!lut) return;
    for (uint32_t i = 0u; i < Q4_8GB_L0_LUT_ENTRIES; i++) {
        lut->entries[i].tag_token_id = Q4_8GB_L0_LUT_EMPTY_TAG;
        memset(lut->entries[i].top8_experts, 0, sizeof(lut->entries[i].top8_experts));
    }
}

uint32_t q4_8gb_l0_lut_slot(uint32_t token_id) {
    /* Knuth golden-ratio multiplicative hash into [0 .. 4095] */
    return (uint32_t)((token_id * 2654435761u) >> 20u) & (Q4_8GB_L0_LUT_ENTRIES - 1u);
}

void q4_8gb_l0_lut_update(q4_8gb_l0_lut_t *lut,
                          uint32_t token_id,
                          const uint8_t *experts,
                          uint32_t n_experts,
                          q4_8gb_l0_lut_stats_t *stats) {
    if (!lut || !experts || n_experts == 0u || token_id == Q4_8GB_L0_LUT_EMPTY_TAG) return;
    const uint32_t slot = q4_8gb_l0_lut_slot(token_id);
    q4_8gb_l0_lut_entry_t *e = &lut->entries[slot];
    if (stats) {
        stats->updates++;
        if (e->tag_token_id != Q4_8GB_L0_LUT_EMPTY_TAG && e->tag_token_id != token_id) {
            stats->overwrites++;
        }
    }
    e->tag_token_id = token_id;
    const uint32_t copy_n = (n_experts < Q4_8GB_L0_LUT_TOP_K) ? n_experts : Q4_8GB_L0_LUT_TOP_K;
    memcpy(e->top8_experts, experts, copy_n);
    for (uint32_t i = copy_n; i < Q4_8GB_L0_LUT_TOP_K; i++) {
        e->top8_experts[i] = experts[copy_n - 1u];
    }
}

bool q4_8gb_l0_lut_lookup(const q4_8gb_l0_lut_t *lut,
                          uint32_t token_id,
                          uint8_t out_top8[Q4_8GB_L0_LUT_TOP_K],
                          q4_8gb_l0_lut_stats_t *stats) {
    if (!lut || token_id == Q4_8GB_L0_LUT_EMPTY_TAG) return false;
    if (stats) stats->lookups++;
    const uint32_t slot = q4_8gb_l0_lut_slot(token_id);
    const q4_8gb_l0_lut_entry_t *e = &lut->entries[slot];
    if (e->tag_token_id != token_id) {
        if (stats) stats->misses++;
        return false;
    }
    if (out_top8) {
        memcpy(out_top8, e->top8_experts, Q4_8GB_L0_LUT_TOP_K);
    }
    if (stats) stats->hits++;
    return true;
}

void q4_8gb_prog_boot_init(q4_8gb_prog_boot_t *pb,
                           uint32_t target_total_slots,
                           uint32_t boot_window_slots,
                           uint32_t step_slots,
                           double mem_reserve_mb) {
    if (!pb) return;
    memset(pb, 0, sizeof(*pb));
    pb->target_total_slots = target_total_slots;
    uint32_t bw = (boot_window_slots > 0u) ? boot_window_slots : Q4_8GB_PROG_BOOT_WINDOW_DEFAULT;
    if (bw > target_total_slots) bw = target_total_slots;
    pb->boot_window_slots  = bw;
    pb->step_slots         = (step_slots > 0u) ? step_slots : Q4_8GB_PROG_BOOT_STEP_DEFAULT;
    pb->step_budget_ms     = Q4_8GB_PROG_BOOT_BUDGET_MS;
    pb->mem_reserve_mb     = (isfinite(mem_reserve_mb) && mem_reserve_mb > 0.0)
                           ? mem_reserve_mb : Q4_8GB_PROG_BOOT_RESERVE_MB;
}

uint32_t q4_8gb_prog_boot_sync_target(const q4_8gb_prog_boot_t *pb) {
    if (!pb) return 0u;
    return pb->boot_window_slots;
}

void q4_8gb_prog_boot_mark_sync_loaded(q4_8gb_prog_boot_t *pb, uint32_t loaded) {
    if (!pb) return;
    if (loaded > pb->target_total_slots) loaded = pb->target_total_slots;
    pb->loaded_slots   = loaded;
    pb->sync_boot_done = true;
}

uint32_t q4_8gb_prog_boot_next_bg_batch(q4_8gb_prog_boot_t *pb,
                                        double mem_avail_mb,
                                        const q4_demand_priority_gate_t *gate) {
    if (!pb || pb->loaded_slots >= pb->target_total_slots) return 0u;
    if (gate && q4_demand_gate_has_demand(gate)) {
        pb->bg_yields_demand++;
        return 0u;
    }
    if (isfinite(mem_avail_mb) && mem_avail_mb > 0.0 && mem_avail_mb < pb->mem_reserve_mb) {
        pb->paused_mem_pressure = true;
        pb->bg_pauses_mem++;
        return 0u;
    }
    pb->paused_mem_pressure = false;
    const uint32_t rem = pb->target_total_slots - pb->loaded_slots;
    return (rem < pb->step_slots) ? rem : pb->step_slots;
}

void q4_8gb_prog_boot_record_bg_loaded(q4_8gb_prog_boot_t *pb, uint32_t loaded) {
    if (!pb || loaded == 0u) return;
    if (loaded > pb->target_total_slots - pb->loaded_slots) {
        pb->loaded_slots = pb->target_total_slots;
    } else {
        pb->loaded_slots += loaded;
    }
    pb->bg_steps_run++;
}

bool q4_8gb_prog_boot_is_complete(const q4_8gb_prog_boot_t *pb) {
    return (!pb || pb->loaded_slots >= pb->target_total_slots);
}

/* =========================================================================
 * 5. Arabic-Pinned 64K FR-Spec Hot lm_head Verifier & Candidate Partitioner
 * ========================================================================= */

bool q4_8gb_cp_is_arabic(uint32_t cp) {
    return ((cp >= 0x0600u && cp <= 0x06FFu) || /* Arabic (letters, Tashkeel, digits, punct) */
            (cp >= 0x0750u && cp <= 0x077Fu) || /* Arabic Supplement */
            (cp >= 0x08A0u && cp <= 0x08FFu) || /* Arabic Extended-A */
            (cp >= 0xFB50u && cp <= 0xFDFFu) || /* Arabic Presentation Forms-A */
            (cp >= 0xFE70u && cp <= 0xFEFFu));  /* Arabic Presentation Forms-B */
}

bool q4_8gb_cp_is_tashkeel(uint32_t cp) {
    return ((cp >= 0x0610u && cp <= 0x061Au) || /* Arabic honorifics/diacritics */
            (cp >= 0x064Bu && cp <= 0x065Fu) || /* Fathatan..Wavy Hamza Below (core Tashkeel) */
            (cp == 0x0670u)                  || /* Superscript Alef */
            (cp >= 0x06D6u && cp <= 0x06DCu) || /* Quranic annotation marks */
            (cp >= 0x06DFu && cp <= 0x06E4u) ||
            (cp == 0x06E7u || cp == 0x06E8u) ||
            (cp >= 0x06EAu && cp <= 0x06EDu) ||
            (cp >= 0x08D3u && cp <= 0x08FFu));  /* Arabic Extended-A combining marks */
}

bool q4_8gb_cp_is_arabic_bidi(uint32_t cp) {
    return (cp == 0x061Cu || /* Arabic Letter Mark (ALM) */
            cp == 0x200Cu || /* Zero Width Non-Joiner (ZWNJ) */
            cp == 0x200Du || /* Zero Width Joiner (ZWJ) */
            cp == 0x200Eu || /* Left-to-Right Mark (LRM) */
            cp == 0x200Fu || /* Right-to-Left Mark (RLM) */
            (cp >= 0x202Au && cp <= 0x202Eu) || /* BiDi embedding/override controls */
            (cp >= 0x2066u && cp <= 0x2069u));  /* BiDi isolate controls (RLI/LRI/FSI/PDI) */
}

static size_t s8_utf8_decode(const uint8_t *s, size_t len, uint32_t *out_cp) {
    if (len == 0u) { *out_cp = 0u; return 0u; }
    const uint8_t c0 = s[0];
    if (c0 < 0x80u) { *out_cp = (uint32_t)c0; return 1u; }
    if ((c0 & 0xE0u) == 0xC0u && len >= 2u && (s[1] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(c0 & 0x1Fu) << 6u) | (uint32_t)(s[1] & 0x3Fu);
        if (cp >= 0x80u) { *out_cp = cp; return 2u; }
    } else if ((c0 & 0xF0u) == 0xE0u && len >= 3u &&
               (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(c0 & 0x0Fu) << 12u) |
                      ((uint32_t)(s[1] & 0x3Fu) << 6u)  |
                      (uint32_t)(s[2] & 0x3Fu);
        if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) { *out_cp = cp; return 3u; }
    } else if ((c0 & 0xF8u) == 0xF0u && len >= 4u &&
               (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(c0 & 0x07u) << 18u) |
                      ((uint32_t)(s[1] & 0x3Fu) << 12u) |
                      ((uint32_t)(s[2] & 0x3Fu) << 6u)  |
                      (uint32_t)(s[3] & 0x3Fu);
        if (cp >= 0x10000u && cp <= 0x10FFFFu) { *out_cp = cp; return 4u; }
    }
    *out_cp = 0xFFFDu;
    return 1u;
}

bool q4_8gb_utf8_classify_arabic(const uint8_t *bytes,
                                 size_t len,
                                 bool *out_is_arabic,
                                 bool *out_has_tashkeel,
                                 bool *out_has_bidi) {
    bool is_ar = false, has_tash = false, has_bidi = false;
    if (bytes && len > 0u) {
        size_t i = 0u;
        while (i < len) {
            uint32_t cp = 0u;
            size_t adv = s8_utf8_decode(bytes + i, len - i, &cp);
            if (adv == 0u) break;
            if (q4_8gb_cp_is_arabic(cp))      is_ar    = true;
            if (q4_8gb_cp_is_tashkeel(cp))    has_tash = true;
            if (q4_8gb_cp_is_arabic_bidi(cp)) has_bidi = true;
            i += adv;
        }
    }
    if (out_is_arabic)    *out_is_arabic    = is_ar;
    if (out_has_tashkeel) *out_has_tashkeel = has_tash;
    if (out_has_bidi)     *out_has_bidi     = has_bidi;
    return is_ar || has_tash;
}

static bool frspec_verify_core_structure(const q4_frspec_vocab_t *vp,
                                         q4_8gb_arabic_vocab_audit_t *a) {
    if (!vp || !vp->new_to_old || !vp->old_to_new || vp->vocab_size == 0u) return false;
    a->vocab_size = vp->vocab_size;
    a->v_eff      = vp->v_eff;
    a->m_static   = vp->m_static;
    a->first_cold_arabic_id = -1;

    a->valid_64k_tile32 = (vp->m_static > 0u &&
                           (vp->m_static & 31u) == 0u &&
                           vp->m_static <= vp->v_eff &&
                           vp->v_eff <= Q4_8GB_HOT_LMHEAD_MAX_V &&
                           vp->v_eff <= vp->vocab_size);

    bool bij_ok = true;
    for (uint32_t i = 0u; i < vp->vocab_size; i++) {
        const uint32_t oi = vp->new_to_old[i];
        const uint32_t ni = vp->old_to_new[i];
        if (oi >= vp->vocab_size || ni >= vp->vocab_size ||
            vp->old_to_new[oi] != i || vp->new_to_old[ni] != i) {
            bij_ok = false;
            break;
        }
    }
    a->valid_bijection = bij_ok;
    a->hot_w6_bytes    = (uint64_t)vp->m_static * (uint64_t)Q4_8GB_W6_G64_ROW_BYTES;
    if (vp->vocab_size > vp->v_eff) {
        a->saved_vs_full_w6_bytes = (uint64_t)(vp->vocab_size - vp->v_eff)
                                  * (uint64_t)Q4_8GB_W6_G64_ROW_BYTES;
    }
    return (a->valid_bijection && a->valid_64k_tile32);
}

int q4_8gb_frspec_verify_arabic_tokenizer(const struct q4_frspec_vocab *vp,
                                          const struct q4_tokenizer *tok,
                                          q4_8gb_arabic_vocab_audit_t *out) {
    q4_8gb_arabic_vocab_audit_t a;
    memset(&a, 0, sizeof(a));
    a.first_cold_arabic_id = -1;
    if (!vp || !tok) {
        if (out) *out = a;
        return -1;
    }
    const bool struct_ok = frspec_verify_core_structure(vp, &a);
    const uint32_t tok_v = q4_tok_vocab_size(tok);
    if (tok_v == 0u) {
        if (out) *out = a;
        return -1;
    }

    for (uint32_t tid = 0u; tid < tok_v && tid <= (uint32_t)INT32_MAX; tid++) {
        const uint8_t *piece = NULL;
        const size_t plen = q4_tok_piece(tok, (int32_t)tid, &piece);
        if (!piece || plen == 0u) continue;

        const bool in_hot = (tid < vp->vocab_size && vp->old_to_new &&
                             vp->old_to_new[tid] < vp->m_static);
        if (plen == 1u) {
            a.byte_total++;
            if (in_hot) a.byte_hot++;
            else        a.byte_cold_misses++;
        }

        bool is_ar = false, has_tash = false, has_bidi = false;
        (void)q4_8gb_utf8_classify_arabic(piece, plen, &is_ar, &has_tash, &has_bidi);
        if (is_ar) {
            a.arabic_total++;
            if (in_hot) {
                a.arabic_hot++;
            } else {
                a.arabic_cold_misses++;
                if (a.first_cold_arabic_id < 0 && tid <= (uint32_t)INT32_MAX) {
                    a.first_cold_arabic_id = (int32_t)tid;
                }
            }
        }
        if (has_tash) {
            a.tashkeel_total++;
            if (in_hot) {
                a.tashkeel_hot++;
            } else {
                a.tashkeel_cold_misses++;
                if (a.first_cold_arabic_id < 0 && tid <= (uint32_t)INT32_MAX) {
                    a.first_cold_arabic_id = (int32_t)tid;
                }
            }
        }
        if (has_bidi) {
            a.bidi_total++;
            if (in_hot) a.bidi_hot++;
            else        a.bidi_cold_misses++;
        }
    }

    a.all_arabic_pinned   = (a.arabic_cold_misses == 0u);
    a.all_tashkeel_pinned = (a.tashkeel_cold_misses == 0u);
    a.all_bidi_pinned     = (a.bidi_cold_misses == 0u);
    a.all_bytes_pinned    = (a.byte_cold_misses == 0u);
    a.arabic_w6_bytes     = (uint64_t)a.arabic_total * (uint64_t)Q4_8GB_W6_G64_ROW_BYTES;

    if (out) *out = a;
    return (struct_ok && a.all_arabic_pinned && a.all_tashkeel_pinned &&
            a.all_bidi_pinned && a.all_bytes_pinned) ? 0 : -1;
}

int q4_8gb_frspec_verify_arabic_id_sets(const struct q4_frspec_vocab *vp,
                                        const uint32_t *arabic_ids,
                                        uint32_t n_arabic,
                                        const uint32_t *tashkeel_ids,
                                        uint32_t n_tashkeel,
                                        const uint32_t *bidi_ids,
                                        uint32_t n_bidi,
                                        const uint32_t *byte_ids,
                                        uint32_t n_byte,
                                        q4_8gb_arabic_vocab_audit_t *out) {
    q4_8gb_arabic_vocab_audit_t a;
    memset(&a, 0, sizeof(a));
    a.first_cold_arabic_id = -1;
    if (!vp ||
        (n_arabic > 0u && !arabic_ids) ||
        (n_tashkeel > 0u && !tashkeel_ids) ||
        (n_bidi > 0u && !bidi_ids) ||
        (n_byte > 0u && !byte_ids)) {
        if (out) *out = a;
        return -1;
    }
    const bool struct_ok = frspec_verify_core_structure(vp, &a);

    if (arabic_ids && n_arabic > 0u) {
        a.arabic_total = n_arabic;
        for (uint32_t i = 0u; i < n_arabic; i++) {
            const uint32_t tid = arabic_ids[i];
            if (tid < vp->vocab_size && vp->old_to_new && vp->old_to_new[tid] < vp->m_static) {
                a.arabic_hot++;
            } else {
                a.arabic_cold_misses++;
                if (a.first_cold_arabic_id < 0 && tid <= (uint32_t)INT32_MAX) {
                    a.first_cold_arabic_id = (int32_t)tid;
                }
            }
        }
    }
    if (tashkeel_ids && n_tashkeel > 0u) {
        a.tashkeel_total = n_tashkeel;
        for (uint32_t i = 0u; i < n_tashkeel; i++) {
            const uint32_t tid = tashkeel_ids[i];
            if (tid < vp->vocab_size && vp->old_to_new && vp->old_to_new[tid] < vp->m_static) {
                a.tashkeel_hot++;
            } else {
                a.tashkeel_cold_misses++;
                if (a.first_cold_arabic_id < 0 && tid <= (uint32_t)INT32_MAX) {
                    a.first_cold_arabic_id = (int32_t)tid;
                }
            }
        }
    }
    if (bidi_ids && n_bidi > 0u) {
        a.bidi_total = n_bidi;
        for (uint32_t i = 0u; i < n_bidi; i++) {
            const uint32_t tid = bidi_ids[i];
            if (tid < vp->vocab_size && vp->old_to_new && vp->old_to_new[tid] < vp->m_static) {
                a.bidi_hot++;
            } else {
                a.bidi_cold_misses++;
            }
        }
    }
    if (byte_ids && n_byte > 0u) {
        a.byte_total = n_byte;
        for (uint32_t i = 0u; i < n_byte; i++) {
            const uint32_t tid = byte_ids[i];
            if (tid < vp->vocab_size && vp->old_to_new && vp->old_to_new[tid] < vp->m_static) {
                a.byte_hot++;
            } else {
                a.byte_cold_misses++;
            }
        }
    }

    a.all_arabic_pinned   = (a.arabic_cold_misses == 0u);
    a.all_tashkeel_pinned = (a.tashkeel_cold_misses == 0u);
    a.all_bidi_pinned     = (a.bidi_cold_misses == 0u);
    a.all_bytes_pinned    = (a.byte_cold_misses == 0u);
    a.arabic_w6_bytes     = (uint64_t)a.arabic_total * (uint64_t)Q4_8GB_W6_G64_ROW_BYTES;

    if (out) *out = a;
    return (struct_ok && a.all_arabic_pinned && a.all_tashkeel_pinned &&
            a.all_bidi_pinned && a.all_bytes_pinned) ? 0 : -1;
}

void q4_8gb_lmhead_split_candidates(const struct q4_frspec_vocab *vp,
                                    const uint32_t *cand_raw_ids,
                                    uint32_t n_cands,
                                    uint32_t *out_hot_raw_ids,
                                    uint32_t *out_hot_perm_ids,
                                    uint32_t *out_n_hot,
                                    uint32_t *out_cold_raw_ids,
                                    uint32_t *out_n_cold) {
    uint32_t nh = 0u, nc = 0u;
    if (cand_raw_ids && n_cands > 0u) {
        const bool has_perm = (vp && vp->old_to_new && vp->vocab_size > 0u && vp->m_static > 0u);
        for (uint32_t i = 0u; i < n_cands; i++) {
            const uint32_t raw = cand_raw_ids[i];
            if (has_perm) {
                /* Drop OOB raw token IDs fail-closed rather than emitting into hot array */
                if (raw >= vp->vocab_size) continue;
                const uint32_t pid = vp->old_to_new[raw];
                if (pid < vp->m_static) {
                    if (out_hot_raw_ids)  out_hot_raw_ids[nh]  = raw;
                    if (out_hot_perm_ids) out_hot_perm_ids[nh] = pid;
                    nh++;
                } else {
                    if (out_cold_raw_ids) out_cold_raw_ids[nc] = raw;
                    nc++;
                }
            } else {
                /* No permutation attached -> full resident fallback (all hot) */
                if (out_hot_raw_ids)  out_hot_raw_ids[nh]  = raw;
                if (out_hot_perm_ids) out_hot_perm_ids[nh] = raw;
                nh++;
            }
        }
    }
    if (out_n_hot)  *out_n_hot  = nh;
    if (out_n_cold) *out_n_cold = nc;
}

int q4_8gb_frspec_build_pinned_perm(uint32_t vocab_size,
                                    uint32_t m_static,
                                    const uint32_t *pinned_ids,
                                    uint32_t n_pinned,
                                    uint32_t *out_new_to_old,
                                    uint32_t *out_old_to_new) {
    if (vocab_size == 0u || m_static == 0u || m_static > vocab_size ||
        !out_new_to_old || !out_old_to_new) {
        return -1;
    }
    if (n_pinned > 0u && !pinned_ids) return -1;

    uint8_t *used = (uint8_t *)calloc((size_t)vocab_size, 1u);
    if (!used) return -1;

    uint32_t cursor = 0u;
    for (uint32_t i = 0u; i < n_pinned; i++) {
        const uint32_t raw = pinned_ids[i];
        if (raw >= vocab_size) {
            free(used);
            return -1;
        }
        if (used[raw]) continue;
        if (cursor >= m_static) {
            free(used);
            return -1;
        }
        used[raw] = 1u;
        out_new_to_old[cursor] = raw;
        out_old_to_new[raw]    = cursor;
        cursor++;
    }

    for (uint32_t raw = 0u; raw < vocab_size; raw++) {
        if (used[raw]) continue;
        out_new_to_old[cursor] = raw;
        out_old_to_new[raw]    = cursor;
        cursor++;
    }

    free(used);
    return (cursor == vocab_size) ? 0 : -1;
}
