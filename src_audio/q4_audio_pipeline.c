/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_audio_pipeline.c — Zero-Stall Async Pipelined Streaming NeuCodec Worker
 *
 * Pure ISO C11 + POSIX pthreads + <stdatomic.h>. Zero external dependencies,
 * zero global mutable state, zero leaks under ASan/LSan/UBSan, and base ARMv8.0-A
 * ISA containment on AArch64.
 */

#define _GNU_SOURCE
#include "q4_audio_pipeline.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct pipe_job_s {
    uint32_t *codes;       /* heap-owned copy of [ctx_start .. ctx_end), or NULL for final flush */
    uint32_t  n_codes;     /* ctx_left + new_toks + ctx_right (0 => final tail flush) */
    uint32_t  ctx_left;
    uint32_t  new_toks;
    uint32_t  ctx_right;
    uint32_t  pushed_mark; /* total producer tokens pushed when chunk was queued (for TTFA) */
    bool      is_final;
} pipe_job_t;

struct q4_audio_pipeline_s {
    q4_aud_pipe_cfg_t cfg;

    /* Bounded FIFO ring buffer protected by `mu` */
    pthread_mutex_t   mu;
    pthread_cond_t    cv_not_empty;
    pthread_cond_t    cv_not_full;
    pthread_cond_t    cv_worker_done;
    bool              mu_init;
    bool              cv_ne_init;
    bool              cv_nf_init;
    bool              cv_wd_init;

    pipe_job_t       *ring;
    uint32_t          ring_cap;
    uint32_t          ring_head;
    uint32_t          ring_tail;
    uint32_t          ring_count;
    uint32_t          ring_high_water;
    bool              producer_eof;
    bool              finished_called;
    bool              worker_done;
    int               fatal_err;

    /* Dedicated consumer worker thread (ASYNC mode only) */
    pthread_t         worker;
    bool              worker_started;
    bool              worker_joined;

    /* Producer-only utterance token history & window cursor */
    uint32_t         *code_hist;
    uint32_t          hist_len;
    uint32_t          hist_cap;
    uint32_t          emitted_dispatched;

    /* Consumer-only overlap-add Hann crossfade & 50 Hz PCM16 chunker state */
    float            *hann_w;
    float            *prev_tail;
    size_t            prev_tail_cap;
    size_t            prev_tail_len;
    float            *xfade_scratch;
    bool              has_prev_tail;
    int16_t          *pcm16_buf;
    size_t            pcm16_chunk_samples;
    size_t            pcm16_fill;

    /* Atomic barge-in abort & mutex-synchronized timing telemetry */
    _Atomic bool      abort_flag;
    _Atomic uint64_t  abort_req_ns;
    _Atomic uint64_t  abort_ack_ns;
    uint64_t          create_ns;
    uint64_t          end_ns;
    uint64_t          first_emit_ns;
    uint32_t          tokens_pushed_stat;
    uint32_t          tokens_decoded;
    uint32_t          chunks_dispatched;
    uint32_t          chunks_completed;
    uint32_t          ttfa_tokens;
    size_t            pcm_samples_emitted;
    double            producer_wait_ms;
    double            vocoder_ms;
};

static uint64_t pipe_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static bool pipe_mul_size(size_t a, size_t b, size_t *out) {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return true;
    }
    if (b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline int16_t pipe_f32_to_pcm16(float x) {
    if (!isfinite(x)) return 0;
    if (x > 1.0f) x = 1.0f;
    else if (x < -1.0f) x = -1.0f;
    long v = lrintf(x * 32767.0f);
    if (v > 32767L) v = 32767L;
    else if (v < -32768L) v = -32768L;
    return (int16_t)v;
}

static inline bool pipe_is_aborted_const(const q4_audio_pipeline_t *p) {
    if (atomic_load_explicit(&p->abort_flag, memory_order_acquire)) return true;
    if (p->cfg.external_abort != NULL &&
        atomic_load_explicit(p->cfg.external_abort, memory_order_acquire)) {
        return true;
    }
    return false;
}

static inline bool pipe_is_aborted(q4_audio_pipeline_t *p) {
    if (atomic_load_explicit(&p->abort_flag, memory_order_acquire)) return true;
    if (p->cfg.external_abort != NULL &&
        atomic_load_explicit(p->cfg.external_abort, memory_order_acquire)) {
        uint64_t zero = 0ULL;
        const uint64_t now = pipe_now_ns();
        (void)atomic_compare_exchange_strong_explicit(
            &p->abort_req_ns, &zero, now, memory_order_acq_rel, memory_order_acquire);
        atomic_store_explicit(&p->abort_flag, true, memory_order_release);
        return true;
    }
    return false;
}

static void pipe_record_abort_ack(q4_audio_pipeline_t *p) {
    uint64_t zero = 0ULL;
    const uint64_t now = pipe_now_ns();
    (void)atomic_compare_exchange_strong_explicit(
        &p->abort_ack_ns, &zero, now, memory_order_acq_rel, memory_order_acquire);
}

static void pipe_trigger_abort_internal(q4_audio_pipeline_t *p) {
    if (!p) return;
    uint64_t zero = 0ULL;
    const uint64_t now = pipe_now_ns();
    (void)atomic_compare_exchange_strong_explicit(
        &p->abort_req_ns, &zero, now, memory_order_acq_rel, memory_order_acquire);
    atomic_store_explicit(&p->abort_flag, true, memory_order_release);
    if (p->mu_init) {
        pthread_mutex_lock(&p->mu);
        if (p->cv_ne_init) pthread_cond_broadcast(&p->cv_not_empty);
        if (p->cv_nf_init) pthread_cond_broadcast(&p->cv_not_full);
        pthread_mutex_unlock(&p->mu);
    }
}

static void pipe_apply_affinity_hint(uint64_t mask) {
#if defined(__linux__) || defined(__ANDROID__)
    if (mask == 0ULL) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int cpu = 0; cpu < 64 && cpu < CPU_SETSIZE; cpu++) {
        if ((mask & (1ULL << (unsigned)cpu)) != 0ULL) {
            CPU_SET(cpu, &set);
        }
    }
    (void)sched_setaffinity(0, sizeof(set), &set);
#else
    (void)mask;
#endif
}

static void pipe_stat_record_emit(q4_audio_pipeline_t *p,
                                  size_t emit_cnt,
                                  uint32_t pushed_mark,
                                  bool count_samples) {
    pthread_mutex_lock(&p->mu);
    if (p->first_emit_ns == 0ULL) {
        p->first_emit_ns = pipe_now_ns();
        p->ttfa_tokens   = pushed_mark;
    }
    if (count_samples) p->pcm_samples_emitted += emit_cnt;
    pthread_mutex_unlock(&p->mu);
}

static int pipe_emit_pcm_samples(q4_audio_pipeline_t *p,
                                 const float *samples,
                                 size_t n_samples,
                                 uint32_t pushed_mark,
                                 bool is_last) {
    if (pipe_is_aborted(p)) {
        pipe_record_abort_ack(p);
        return Q4_AUD_OK;
    }

    if (p->cfg.pcm_f32_cb != NULL && n_samples > 0u) {
        pipe_stat_record_emit(p, n_samples, pushed_mark, (p->cfg.pcm16_cb == NULL));
        if (!p->cfg.pcm_f32_cb(samples, n_samples, p->cfg.sample_rate, is_last, p->cfg.user)) {
            pipe_trigger_abort_internal(p);
            pipe_record_abort_ack(p);
            return Q4_AUD_OK;
        }
    }

    if (p->cfg.pcm16_cb != NULL) {
        if (n_samples > 0u && samples != NULL) {
            for (size_t i = 0u; i < n_samples; i++) {
                p->pcm16_buf[p->pcm16_fill++] = pipe_f32_to_pcm16(samples[i]);
                const bool at_final = (is_last && (i + 1u == n_samples));
                if (p->pcm16_fill == p->pcm16_chunk_samples || at_final) {
                    const size_t emit_cnt = p->pcm16_fill;
                    p->pcm16_fill = 0u;
                    pipe_stat_record_emit(p, emit_cnt, pushed_mark, true);
                    if (!p->cfg.pcm16_cb(p->pcm16_buf, emit_cnt, p->cfg.sample_rate, at_final, p->cfg.user)) {
                        pipe_trigger_abort_internal(p);
                        pipe_record_abort_ack(p);
                        return Q4_AUD_OK;
                    }
                    if (pipe_is_aborted(p)) {
                        pipe_record_abort_ack(p);
                        return Q4_AUD_OK;
                    }
                }
            }
        } else if (is_last && p->pcm16_fill > 0u) {
            const size_t emit_cnt = p->pcm16_fill;
            p->pcm16_fill = 0u;
            pipe_stat_record_emit(p, emit_cnt, pushed_mark, true);
            if (!p->cfg.pcm16_cb(p->pcm16_buf, emit_cnt, p->cfg.sample_rate, true, p->cfg.user)) {
                pipe_trigger_abort_internal(p);
                pipe_record_abort_ack(p);
            }
        }
    }
    return Q4_AUD_OK;
}

static int pipe_process_job(q4_audio_pipeline_t *p, const pipe_job_t *job) {
    if (pipe_is_aborted(p)) {
        pipe_record_abort_ack(p);
        return Q4_AUD_OK;
    }

    const size_t xfade = (size_t)p->cfg.xfade_samples;
    if (job->n_codes == 0u) {
        if (job->is_final) {
            if (p->has_prev_tail && p->prev_tail_len > 0u) {
                const size_t flush_n = p->prev_tail_len;
                p->has_prev_tail = false;
                p->prev_tail_len = 0u;
                return pipe_emit_pcm_samples(p, p->prev_tail, flush_n, job->pushed_mark, true);
            }
            return pipe_emit_pcm_samples(p, NULL, 0u, job->pushed_mark, true);
        }
        return Q4_AUD_OK;
    }

    /* Validate window geometry before invoking vocoder */
    size_t trim_left = 0u;
    size_t emit_samps = 0u;
    size_t need_samps = 0u;
    if (!pipe_mul_size((size_t)job->ctx_left, (size_t)p->cfg.hop_samples, &trim_left) ||
        !pipe_mul_size((size_t)job->new_toks, (size_t)p->cfg.hop_samples, &emit_samps) ||
        trim_left > SIZE_MAX - emit_samps) {
        return Q4_AUD_ERR_INTERNAL;
    }
    need_samps = trim_left + emit_samps;

    /* In ASYNC mode always pass &p->abort_flag so both q4_aud_pipe_request_abort() /
     * q4_aud_pipe_destroy() AND mirrored external_abort stop decode_fn within <= 20 ms.
     * In SYNC mode (no worker thread), pass external_abort directly when configured. */
    const _Atomic bool *abort_ptr = &p->abort_flag;
    if (p->cfg.exec_mode == Q4_AUD_PIPE_MODE_SYNC && p->cfg.external_abort != NULL &&
        !atomic_load_explicit(&p->abort_flag, memory_order_acquire)) {
        abort_ptr = p->cfg.external_abort;
    }

    float *win_pcm = NULL;
    size_t win_n = 0u;
    const uint64_t tv0 = pipe_now_ns();
    int rc = p->cfg.decode_fn(job->codes,
                              job->n_codes,
                              job->ctx_left,
                              job->ctx_right,
                              abort_ptr,
                              &win_pcm,
                              &win_n,
                              p->cfg.user);
    const uint64_t tv1 = pipe_now_ns();
    pthread_mutex_lock(&p->mu);
    p->vocoder_ms     += (double)(tv1 - tv0) * 1e-6;
    p->tokens_decoded += job->n_codes;
    pthread_mutex_unlock(&p->mu);

    if (rc != Q4_AUD_OK) {
        free(win_pcm);
        return rc;
    }
    if (pipe_is_aborted(p) || win_pcm == NULL) {
        free(win_pcm);
        if (pipe_is_aborted(p)) {
            pipe_record_abort_ack(p);
            return Q4_AUD_OK;
        }
        return Q4_AUD_ERR_INTERNAL;
    }
    if (win_n < need_samps) {
        free(win_pcm);
        return Q4_AUD_ERR_INTERNAL;
    }

    /* 1. Flush/crossfade stashed previous tail before current chunk core */
    if (p->has_prev_tail && p->prev_tail_len > 0u) {
        const size_t tail_n = p->prev_tail_len;
        const float *tail_src = p->prev_tail;
        if (xfade > 0u && tail_n == xfade) {
            if (trim_left >= xfade) {
                const float *lead = win_pcm + (trim_left - xfade);
                for (size_t j = 0u; j < xfade; j++) {
                    const float w = p->hann_w[j];
                    p->xfade_scratch[j] = (1.0f - w) * p->prev_tail[j] + w * lead[j];
                }
            } else {
                memcpy(p->xfade_scratch, p->prev_tail, xfade * sizeof(float));
            }
            tail_src = p->xfade_scratch;
        }
        p->has_prev_tail = false;
        p->prev_tail_len = 0u;
        rc = pipe_emit_pcm_samples(p, tail_src, tail_n, job->pushed_mark,
                                   job->is_final && (emit_samps == 0u));
        if (rc != Q4_AUD_OK || pipe_is_aborted(p)) {
            free(win_pcm);
            return rc;
        }
    }

    /* 2. Emit core [trim_left .. trim_left + emit_samps), stashing final tail on non-EOF so
     *    even exact chunk boundaries (R=0, xfade=0) emit a non-empty is_final=true callback. */
    if (emit_samps > 0u) {
        const float *core = win_pcm + trim_left;
        const size_t stash_n = (xfade > 0u) ? xfade : (size_t)p->cfg.hop_samples;
        if (!job->is_final && stash_n > 0u && emit_samps >= stash_n && stash_n <= p->prev_tail_cap) {
            const size_t send_n = emit_samps - stash_n;
            memcpy(p->prev_tail, core + send_n, stash_n * sizeof(float));
            p->prev_tail_len = stash_n;
            p->has_prev_tail = true;
            if (send_n > 0u) {
                rc = pipe_emit_pcm_samples(p, core, send_n, job->pushed_mark, false);
            }
        } else {
            rc = pipe_emit_pcm_samples(p, core, emit_samps, job->pushed_mark, job->is_final);
        }
    } else if (job->is_final) {
        rc = pipe_emit_pcm_samples(p, NULL, 0u, job->pushed_mark, true);
    }

    free(win_pcm);
    if (rc == Q4_AUD_OK && !pipe_is_aborted(p)) {
        pthread_mutex_lock(&p->mu);
        p->chunks_completed++;
        pthread_mutex_unlock(&p->mu);
    }
    return rc;
}

static void *pipe_consumer_main(void *arg) {
    q4_audio_pipeline_t *p = (q4_audio_pipeline_t *)arg;
    pipe_apply_affinity_hint(p->cfg.vocoder_cpu_mask);

    for (;;) {
        pipe_job_t job;
        memset(&job, 0, sizeof(job));

        pthread_mutex_lock(&p->mu);
        while (p->ring_count == 0u && !p->producer_eof && p->fatal_err == Q4_AUD_OK && !pipe_is_aborted(p)) {
            if (p->cfg.external_abort != NULL) {
                /* Poll external atomic flag at <= 2 ms cadence without busy-spinning */
                struct timespec ts;
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += 2000000L;
                if (ts.tv_nsec >= 1000000000L) {
                    ts.tv_sec += 1;
                    ts.tv_nsec -= 1000000000L;
                }
                (void)pthread_cond_timedwait(&p->cv_not_empty, &p->mu, &ts);
            } else {
                pthread_cond_wait(&p->cv_not_empty, &p->mu);
            }
        }

        if (pipe_is_aborted(p) || p->fatal_err != Q4_AUD_OK) {
            if (pipe_is_aborted(p)) pipe_record_abort_ack(p);
            pthread_cond_broadcast(&p->cv_not_full);
            pthread_mutex_unlock(&p->mu);
            break;
        }
        if (p->ring_count == 0u && p->producer_eof) {
            pthread_mutex_unlock(&p->mu);
            break;
        }

        job = p->ring[p->ring_head];
        memset(&p->ring[p->ring_head], 0, sizeof(pipe_job_t));
        p->ring_head = (p->ring_head + 1u) % p->ring_cap;
        p->ring_count--;
        pthread_cond_signal(&p->cv_not_full);
        pthread_mutex_unlock(&p->mu);

        int rc = pipe_process_job(p, &job);
        free(job.codes);

        if (rc != Q4_AUD_OK) {
            pthread_mutex_lock(&p->mu);
            if (p->fatal_err == Q4_AUD_OK) p->fatal_err = rc;
            pthread_cond_broadcast(&p->cv_not_full);
            pthread_mutex_unlock(&p->mu);
            break;
        }
        if (pipe_is_aborted(p)) {
            pipe_record_abort_ack(p);
            pthread_mutex_lock(&p->mu);
            pthread_cond_broadcast(&p->cv_not_full);
            pthread_mutex_unlock(&p->mu);
            break;
        }
    }
    pthread_mutex_lock(&p->mu);
    p->worker_done = true;
    pthread_cond_broadcast(&p->cv_worker_done);
    pthread_mutex_unlock(&p->mu);
    return NULL;
}

static int pipe_enqueue_or_run(q4_audio_pipeline_t *p, pipe_job_t *job) {
    if (p->cfg.exec_mode == Q4_AUD_PIPE_MODE_SYNC) {
        pthread_mutex_lock(&p->mu);
        p->chunks_dispatched++;
        pthread_mutex_unlock(&p->mu);
        int rc = pipe_process_job(p, job);
        free(job->codes);
        job->codes = NULL;
        if (rc != Q4_AUD_OK) {
            pthread_mutex_lock(&p->mu);
            if (p->fatal_err == Q4_AUD_OK) p->fatal_err = rc;
            pthread_mutex_unlock(&p->mu);
        }
        return rc;
    }

    const uint64_t tw0 = pipe_now_ns();
    pthread_mutex_lock(&p->mu);
    while (p->ring_count == p->ring_cap && p->fatal_err == Q4_AUD_OK && !pipe_is_aborted(p)) {
        if (p->cfg.external_abort != NULL) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 2000000L;
            if (ts.tv_nsec >= 1000000000L) {
                ts.tv_sec += 1;
                ts.tv_nsec -= 1000000000L;
            }
            (void)pthread_cond_timedwait(&p->cv_not_full, &p->mu, &ts);
        } else {
            pthread_cond_wait(&p->cv_not_full, &p->mu);
        }
    }
    const uint64_t tw1 = pipe_now_ns();
    p->producer_wait_ms += (double)(tw1 - tw0) * 1e-6;

    if (p->fatal_err != Q4_AUD_OK) {
        const int err = p->fatal_err;
        pthread_mutex_unlock(&p->mu);
        free(job->codes);
        job->codes = NULL;
        return err;
    }
    if (pipe_is_aborted(p)) {
        pipe_record_abort_ack(p);
        pthread_mutex_unlock(&p->mu);
        free(job->codes);
        job->codes = NULL;
        return Q4_AUD_OK;
    }

    p->ring[p->ring_tail] = *job;
    job->codes = NULL; /* ring now owns job->codes */
    p->ring_tail = (p->ring_tail + 1u) % p->ring_cap;
    p->ring_count++;
    if (p->ring_count > p->ring_high_water) p->ring_high_water = p->ring_count;
    p->chunks_dispatched++;
    pthread_cond_signal(&p->cv_not_empty);
    pthread_mutex_unlock(&p->mu);
    return Q4_AUD_OK;
}

static int pipe_dispatch_window(q4_audio_pipeline_t *p, uint32_t new_end, bool is_final) {
    const uint32_t new_start = p->emitted_dispatched;
    if (new_end < new_start || new_end > p->hist_len) return Q4_AUD_ERR_INTERNAL;

    pipe_job_t job;
    memset(&job, 0, sizeof(job));
    job.pushed_mark = p->hist_len;
    job.is_final    = is_final;

    const uint32_t new_toks = new_end - new_start;
    if (new_toks > 0u) {
        const uint32_t ctx_start = (new_start >= p->cfg.left_ctx_toks)
                                 ? (new_start - p->cfg.left_ctx_toks)
                                 : 0u;
        const uint32_t ctx_left  = new_start - ctx_start;
        uint32_t ctx_end = new_end;
        if (!is_final) {
            const uint32_t want_end = new_end + p->cfg.right_ctx_toks;
            ctx_end = (want_end <= p->hist_len) ? want_end : p->hist_len;
        }
        const uint32_t ctx_right = ctx_end - new_end;
        const uint32_t win_len   = ctx_end - ctx_start;

        size_t cbytes = 0u;
        if (!pipe_mul_size((size_t)win_len, sizeof(uint32_t), &cbytes)) return Q4_AUD_ERR_OOM;
        uint32_t *copy = (uint32_t *)malloc(cbytes);
        if (!copy) return Q4_AUD_ERR_OOM;
        memcpy(copy, p->code_hist + ctx_start, cbytes);

        job.codes     = copy;
        job.n_codes   = win_len;
        job.ctx_left  = ctx_left;
        job.new_toks  = new_toks;
        job.ctx_right = ctx_right;
        p->emitted_dispatched = new_end;
    }

    return pipe_enqueue_or_run(p, &job);
}

static int pipe_maybe_dispatch_ready(q4_audio_pipeline_t *p) {
    while (!pipe_is_aborted(p)) {
        const uint32_t step = (p->emitted_dispatched == 0u)
                            ? p->cfg.first_chunk_toks
                            : p->cfg.steady_chunk_toks;
        if (p->emitted_dispatched > UINT32_MAX - step) return Q4_AUD_ERR_INTERNAL;
        const uint32_t next_end = p->emitted_dispatched + step;
        if (next_end > UINT32_MAX - p->cfg.right_ctx_toks) return Q4_AUD_ERR_INTERNAL;
        const uint32_t trigger = next_end + p->cfg.right_ctx_toks;
        if (p->hist_len < trigger) break;

        int rc = pipe_dispatch_window(p, next_end, false);
        if (rc != Q4_AUD_OK) return rc;
    }
    return Q4_AUD_OK;
}

/* =========================================================================
 * Public API
 * ========================================================================= */

void q4_aud_pipe_cfg_default(q4_aud_pipe_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->sample_rate       = Q4_AUD_PIPE_DEFAULT_SAMPLE_RATE;
    cfg->hop_samples       = Q4_AUD_PIPE_DEFAULT_HOP_SAMPLES;
    cfg->first_chunk_toks  = Q4_AUD_PIPE_DEFAULT_FIRST_CHUNK_TOKS;
    cfg->steady_chunk_toks = Q4_AUD_PIPE_DEFAULT_STEADY_CHUNK_TOKS;
    cfg->left_ctx_toks     = Q4_AUD_PIPE_DEFAULT_LEFT_CTX_TOKS;
    cfg->right_ctx_toks    = Q4_AUD_PIPE_DEFAULT_RIGHT_CTX_TOKS;
    cfg->xfade_samples     = Q4_AUD_PIPE_DEFAULT_XFADE_SAMPLES;
    cfg->ring_capacity     = Q4_AUD_PIPE_DEFAULT_RING_CAPACITY;
    cfg->exec_mode         = Q4_AUD_PIPE_MODE_ASYNC;
    cfg->backend           = Q4_AUD_PIPE_BACKEND_CPU_DISJOINT;
    cfg->vocoder_threads   = 2;
    cfg->vocoder_cpu_mask  = 0ULL;
}

int q4_aud_pipe_create(const q4_aud_pipe_cfg_t *cfg, q4_audio_pipeline_t **out_pipe) {
    if (out_pipe) *out_pipe = NULL;
    if (!cfg || !out_pipe) return Q4_AUD_ERR_ARG;
    if (cfg->sample_rate < 50u || cfg->sample_rate > 192000u) return Q4_AUD_ERR_ARG;
    if (cfg->hop_samples == 0u || cfg->hop_samples > 65536u) return Q4_AUD_ERR_ARG;
    if (cfg->first_chunk_toks == 0u || cfg->steady_chunk_toks == 0u) return Q4_AUD_ERR_ARG;
    if (cfg->xfade_samples > cfg->hop_samples) return Q4_AUD_ERR_ARG;
    if (cfg->ring_capacity == 0u || cfg->ring_capacity > Q4_AUD_PIPE_MAX_RING_CAPACITY) {
        return Q4_AUD_ERR_ARG;
    }
    if (cfg->exec_mode != Q4_AUD_PIPE_MODE_ASYNC && cfg->exec_mode != Q4_AUD_PIPE_MODE_SYNC) {
        return Q4_AUD_ERR_ARG;
    }
    if (cfg->decode_fn == NULL) return Q4_AUD_ERR_ARG;
    if (cfg->pcm16_cb == NULL && cfg->pcm_f32_cb == NULL) return Q4_AUD_ERR_ARG;

    q4_audio_pipeline_t *p = (q4_audio_pipeline_t *)calloc(1u, sizeof(*p));
    if (!p) return Q4_AUD_ERR_OOM;

    p->cfg       = *cfg;
    p->ring_cap  = cfg->ring_capacity;
    p->fatal_err = Q4_AUD_OK;
    p->create_ns = pipe_now_ns();
    atomic_init(&p->abort_flag, false);
    atomic_init(&p->abort_req_ns, 0ULL);
    atomic_init(&p->abort_ack_ns, 0ULL);

    if (pthread_mutex_init(&p->mu, NULL) != 0) {
        q4_aud_pipe_destroy(p);
        return Q4_AUD_ERR_INTERNAL;
    }
    p->mu_init = true;
    if (pthread_cond_init(&p->cv_not_empty, NULL) != 0) {
        q4_aud_pipe_destroy(p);
        return Q4_AUD_ERR_INTERNAL;
    }
    p->cv_ne_init = true;
    if (pthread_cond_init(&p->cv_not_full, NULL) != 0) {
        q4_aud_pipe_destroy(p);
        return Q4_AUD_ERR_INTERNAL;
    }
    p->cv_nf_init = true;
    if (pthread_cond_init(&p->cv_worker_done, NULL) != 0) {
        q4_aud_pipe_destroy(p);
        return Q4_AUD_ERR_INTERNAL;
    }
    p->cv_wd_init = true;

    p->ring = (pipe_job_t *)calloc(p->ring_cap, sizeof(pipe_job_t));
    if (!p->ring) {
        q4_aud_pipe_destroy(p);
        return Q4_AUD_ERR_OOM;
    }

    const size_t stash_cap = (cfg->xfade_samples > 0u)
                           ? (size_t)cfg->xfade_samples
                           : (size_t)cfg->hop_samples;
    p->prev_tail = (float *)calloc(stash_cap, sizeof(float));
    if (!p->prev_tail) {
        q4_aud_pipe_destroy(p);
        return Q4_AUD_ERR_OOM;
    }
    p->prev_tail_cap = stash_cap;

    if (cfg->xfade_samples > 0u) {
        const size_t xf = (size_t)cfg->xfade_samples;
        p->hann_w        = (float *)malloc(xf * sizeof(float));
        p->xfade_scratch = (float *)malloc(xf * sizeof(float));
        if (!p->hann_w || !p->xfade_scratch) {
            q4_aud_pipe_destroy(p);
            return Q4_AUD_ERR_OOM;
        }
        for (size_t j = 0u; j < xf; j++) {
            p->hann_w[j] = 0.5f * (1.0f - cosf((float)M_PI * ((float)j + 0.5f) / (float)xf));
        }
    }

    if (cfg->pcm16_cb != NULL) {
        size_t cs = (size_t)(cfg->sample_rate / 50u);
        if (cs == 0u) cs = 1u;
        p->pcm16_chunk_samples = cs;
        p->pcm16_buf = (int16_t *)malloc(cs * sizeof(int16_t));
        if (!p->pcm16_buf) {
            q4_aud_pipe_destroy(p);
            return Q4_AUD_ERR_OOM;
        }
    }

    if (cfg->exec_mode == Q4_AUD_PIPE_MODE_ASYNC) {
        if (pthread_create(&p->worker, NULL, pipe_consumer_main, p) != 0) {
            q4_aud_pipe_destroy(p);
            return Q4_AUD_ERR_INTERNAL;
        }
        p->worker_started = true;
    }

    *out_pipe = p;
    return Q4_AUD_OK;
}

int q4_aud_pipe_push_codes(q4_audio_pipeline_t *pipe, const uint32_t *codes, size_t n_codes) {
    if (!pipe) return Q4_AUD_ERR_ARG;
    if (n_codes == 0u) return Q4_AUD_OK;
    if (!codes) return Q4_AUD_ERR_ARG;
    if (pipe->finished_called) return Q4_AUD_ERR_ARG;
    if (pipe_is_aborted(pipe)) {
        pipe_record_abort_ack(pipe);
        return Q4_AUD_OK;
    }
    if (n_codes > (size_t)(UINT32_MAX - pipe->hist_len)) return Q4_AUD_ERR_OOM;

    const uint32_t need = pipe->hist_len + (uint32_t)n_codes;
    if (need > pipe->hist_cap) {
        uint32_t ncap = (pipe->hist_cap > 0u) ? pipe->hist_cap : 128u;
        while (ncap < need) {
            if (ncap > UINT32_MAX / 2u) {
                ncap = need;
                break;
            }
            ncap *= 2u;
        }
        size_t alloc_b = 0u;
        if (!pipe_mul_size((size_t)ncap, sizeof(uint32_t), &alloc_b)) return Q4_AUD_ERR_OOM;
        uint32_t *nb = (uint32_t *)realloc(pipe->code_hist, alloc_b);
        if (!nb) return Q4_AUD_ERR_OOM;
        pipe->code_hist = nb;
        pipe->hist_cap  = ncap;
    }

    memcpy(pipe->code_hist + pipe->hist_len, codes, n_codes * sizeof(uint32_t));
    pipe->hist_len = need;
    pthread_mutex_lock(&pipe->mu);
    pipe->tokens_pushed_stat = need;
    pthread_mutex_unlock(&pipe->mu);

    return pipe_maybe_dispatch_ready(pipe);
}

int q4_aud_pipe_push_code(q4_audio_pipeline_t *pipe, uint32_t code) {
    return q4_aud_pipe_push_codes(pipe, &code, 1u);
}

int q4_aud_pipe_finish(q4_audio_pipeline_t *pipe) {
    if (!pipe) return Q4_AUD_ERR_ARG;
    if (pipe->finished_called) {
        pthread_mutex_lock(&pipe->mu);
        const int err = pipe->fatal_err;
        pthread_mutex_unlock(&pipe->mu);
        return err;
    }
    pipe->finished_called = true;

    pthread_mutex_lock(&pipe->mu);
    const int pre_err = pipe->fatal_err;
    pthread_mutex_unlock(&pipe->mu);

    int rc = pre_err;
    if (!pipe_is_aborted(pipe) && rc == Q4_AUD_OK) {
        if (pipe->hist_len > pipe->emitted_dispatched) {
            rc = pipe_dispatch_window(pipe, pipe->hist_len, true);
        } else if (pipe->hist_len > 0u) {
            /* Flush any stashed Hann crossfade tail or residual PCM16 buffer */
            rc = pipe_dispatch_window(pipe, pipe->emitted_dispatched, true);
        }
    }

    if (pipe->cfg.exec_mode == Q4_AUD_PIPE_MODE_ASYNC) {
        pthread_mutex_lock(&pipe->mu);
        pipe->producer_eof = true;
        if (rc != Q4_AUD_OK && pipe->fatal_err == Q4_AUD_OK) pipe->fatal_err = rc;
        pthread_cond_broadcast(&pipe->cv_not_empty);
        pthread_mutex_unlock(&pipe->mu);

        if (pipe->worker_started && !pipe->worker_joined) {
            if (pipe->cfg.external_abort != NULL) {
                pthread_mutex_lock(&pipe->mu);
                while (!pipe->worker_done) {
                    if (pipe_is_aborted(pipe)) {
                        pthread_cond_broadcast(&pipe->cv_not_empty);
                        pthread_cond_broadcast(&pipe->cv_not_full);
                    }
                    struct timespec ts;
                    clock_gettime(CLOCK_REALTIME, &ts);
                    ts.tv_nsec += 2000000L;
                    if (ts.tv_nsec >= 1000000000L) {
                        ts.tv_sec += 1;
                        ts.tv_nsec -= 1000000000L;
                    }
                    (void)pthread_cond_timedwait(&pipe->cv_worker_done, &pipe->mu, &ts);
                }
                pthread_mutex_unlock(&pipe->mu);
            }
            (void)pthread_join(pipe->worker, NULL);
            pipe->worker_joined = true;
        }
        pthread_mutex_lock(&pipe->mu);
        if (pipe->fatal_err != Q4_AUD_OK) rc = pipe->fatal_err;
        pthread_mutex_unlock(&pipe->mu);
    }

    if (pipe_is_aborted(pipe)) pipe_record_abort_ack(pipe);
    pthread_mutex_lock(&pipe->mu);
    pipe->end_ns = pipe_now_ns();
    pthread_mutex_unlock(&pipe->mu);
    return rc;
}

void q4_aud_pipe_request_abort(q4_audio_pipeline_t *pipe) {
    pipe_trigger_abort_internal(pipe);
}

bool q4_aud_pipe_is_aborted(const q4_audio_pipeline_t *pipe) {
    if (!pipe) return false;
    return pipe_is_aborted_const(pipe);
}

void q4_aud_pipe_get_stats(const q4_audio_pipeline_t *pipe, q4_aud_pipe_stats_t *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!pipe) return;

    q4_audio_pipeline_t *mp = (q4_audio_pipeline_t *)(uintptr_t)pipe;
    pthread_mutex_lock(&mp->mu);
    const uint64_t end_t = (pipe->end_ns > 0ULL) ? pipe->end_ns : pipe_now_ns();
    const double wall_ms = (end_t >= pipe->create_ns)
                         ? ((double)(end_t - pipe->create_ns) * 1e-6)
                         : 0.0;

    out_stats->tokens_pushed       = pipe->tokens_pushed_stat;
    out_stats->tokens_decoded      = pipe->tokens_decoded;
    out_stats->chunks_dispatched   = pipe->chunks_dispatched;
    out_stats->chunks_completed    = pipe->chunks_completed;
    out_stats->ttfa_tokens         = pipe->ttfa_tokens;
    out_stats->ring_high_water     = pipe->ring_high_water;
    out_stats->pcm_samples_emitted = pipe->pcm_samples_emitted;
    out_stats->ttfa_ms             = (pipe->first_emit_ns >= pipe->create_ns && pipe->first_emit_ns > 0ULL)
                                   ? ((double)(pipe->first_emit_ns - pipe->create_ns) * 1e-6)
                                   : 0.0;
    out_stats->producer_wait_ms    = pipe->producer_wait_ms;
    out_stats->vocoder_ms          = pipe->vocoder_ms;
    out_stats->wall_ms             = wall_ms;
    if (pipe->vocoder_ms > 1e-6 && pipe->cfg.exec_mode == Q4_AUD_PIPE_MODE_ASYNC) {
        const double exposed = pipe->producer_wait_ms;
        double hidden = 1.0 - (exposed / pipe->vocoder_ms);
        if (hidden < 0.0) hidden = 0.0;
        if (hidden > 1.0) hidden = 1.0;
        out_stats->vocoder_overlap_pct = hidden * 100.0;
    } else {
        out_stats->vocoder_overlap_pct = 0.0;
    }
    out_stats->last_error = pipe->fatal_err;
    pthread_mutex_unlock(&mp->mu);

    const uint64_t areq = atomic_load_explicit(&pipe->abort_req_ns, memory_order_acquire);
    const uint64_t aack = atomic_load_explicit(&pipe->abort_ack_ns, memory_order_acquire);
    out_stats->aborted = pipe_is_aborted_const(pipe);
    if (areq > 0ULL && aack >= areq) {
        out_stats->abort_latency_ms = (double)(aack - areq) * 1e-6;
    } else if (areq > 0ULL && end_t >= areq) {
        out_stats->abort_latency_ms = (double)(end_t - areq) * 1e-6;
    }
}

void q4_aud_pipe_destroy(q4_audio_pipeline_t *pipe) {
    if (!pipe) return;
    if (pipe->worker_started && !pipe->worker_joined) {
        pipe_trigger_abort_internal(pipe);
        pthread_mutex_lock(&pipe->mu);
        pipe->producer_eof = true;
        pthread_cond_broadcast(&pipe->cv_not_empty);
        pthread_cond_broadcast(&pipe->cv_not_full);
        pthread_mutex_unlock(&pipe->mu);
        (void)pthread_join(pipe->worker, NULL);
        pipe->worker_joined = true;
    }
    if (pipe->ring) {
        for (uint32_t i = 0u; i < pipe->ring_cap; i++) {
            free(pipe->ring[i].codes);
            pipe->ring[i].codes = NULL;
        }
        free(pipe->ring);
    }
    free(pipe->code_hist);
    free(pipe->hann_w);
    free(pipe->prev_tail);
    free(pipe->xfade_scratch);
    free(pipe->pcm16_buf);
    if (pipe->cv_wd_init) pthread_cond_destroy(&pipe->cv_worker_done);
    if (pipe->cv_nf_init) pthread_cond_destroy(&pipe->cv_not_full);
    if (pipe->cv_ne_init) pthread_cond_destroy(&pipe->cv_not_empty);
    if (pipe->mu_init)    pthread_mutex_destroy(&pipe->mu);
    free(pipe);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
