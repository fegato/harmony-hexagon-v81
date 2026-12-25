/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * kv_spill.c - Lazy-growing paged QSA KV cache with 4 KiB-aligned R=4 block
 *              64-bit UFS 4.1 O_DIRECT spill & parallel QD8 planar gather
 *              for native 1,048,576 (1M) token context on 16 GB Redmagic 11 Pro.
 *
 * Wave-9 Pillar 1 layout invariants (WAVE9_DECODE_AND_1M_KV_SPEC.md §1.2-1.3):
 *   - 30 Gated DeltaNet layers have constant ~31-60 MiB state independent of context.
 *   - Only 10 QSA full-attention layers (+ optional 1 MTP layer) need a KV cache.
 *   - Supports K8V4 + 20 KiB kv_v_center (800 B/tok/layer; R=4 block = 3,200 B ->
 *     4,096 B single 4 KiB UFS sector -> 10x less read amp at 1M!),
 *     INT8_SYM (1,056 B/tok/layer; R=4 = 4,224 B -> 8,192 B),
 *     FP16/BF16 (2,048 B/tok/layer; R=4 = 8,192 B -> 8,192 B).
 *   - 64-token page = 16 R=4 blocks -> sequential 64 KiB (K8V4) / 128 KiB (INT8/FP16)
 *     single O_DIRECT pwrite on eviction, selective 4 KiB-sector QD8 parallel pread on gather!
 *   - Lazy page allocation & lazy QD8 thread pool: 0 bytes RAM, 0 threads, and
 *     0 bytes disk allocated at startup or whenever seq_len <= resident/hot-ring cap!
 *   - All file offsets use strict uint64_t (zero 32-bit overflow past 4 GiB!).
 *   - Includes q4_kv_serve_mailbox() handling Q4_MB_FLAG_KV_EVICT (1<<2) and
 *     Q4_MB_FLAG_KV_FETCH (1<<3) directly on the shared q4_miss_mailbox_t.
 *   - Includes exact double-precision modular-reduced RoPE cos/sin generator safe at pos=1M+!
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "q4_runtime.h"
#include "q4_stridekv.h"
#include "thermal_guard.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#endif
#include <unistd.h>

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

#define Q4_KV_PAGE_TOKS      64u    /* 16 QSA indexer blocks of R=4 tokens */
#define Q4_KV_BLOCK_RATIO    4u     /* Q4_QSA_IDX_BLOCK_RATIO */
#define Q4_KV_BLOCKS_PER_PG  (Q4_KV_PAGE_TOKS / Q4_KV_BLOCK_RATIO)
#define Q4_KV_INVALID_U32    0xFFFFFFFFu
#define Q4_KV_POOL_WORKERS   7u     /* + calling thread = QD8 parallel O_DIRECT gather */
#define Q4_KV_MAX_FETCH_BLKS 2048u  /* 256 * 32B entries[] = 8,192 B = 2048 uint32_t blk_ids */

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

static inline void kv_arm64_dsb_osh(void) {
#if defined(__aarch64__) && !defined(Q4_NO_ASM)
    __asm__ volatile("dsb osh" ::: "memory");
#endif
}

/* Exact double-precision RoPE angle reduction safe past pos = 1,048,576! */
void q4_rope_sincos_f64(uint32_t pos, uint32_t pair_idx, uint32_t rotary_dim,
                        double theta, float *out_cos, float *out_sin) {
    double inv_freq = pow(theta, -2.0 * (double)pair_idx / (double)rotary_dim);
    double two_pi   = 2.0 * M_PI;
    /* Modular wrap in float64 BEFORE float32 trig to keep full ~53-bit mantissa */
    double turns    = ((double)pos * inv_freq) / two_pi;
    double frac     = turns - floor(turns);
    double angle    = frac * two_pi;
    if (out_cos) *out_cos = (float)cos(angle);
    if (out_sin) *out_sin = (float)sin(angle);
}

void q4_kv_format_strides(uint32_t kv_fmt, uint64_t *k_bpt, uint64_t *v_bpt, uint64_t *s_bpt) {
    uint64_t kb = 1024ULL, vb = 1024ULL, sb = 0ULL;
    if (kv_fmt == Q4_KV_FMT_K8V4_G64) {
        kb = 512ULL; vb = 256ULL; sb = 32ULL;
    } else if (kv_fmt == Q4_KV_FMT_INT8_SYM) {
        kb = 512ULL; vb = 512ULL; sb = 32ULL;
    }
    if (k_bpt) *k_bpt = kb;
    if (v_bpt) *v_bpt = vb;
    if (s_bpt) *s_bpt = sb;
}

uint32_t q4_kv_bytes_per_tok_layer(uint32_t kv_fmt) {
    uint64_t kb = 0ULL, vb = 0ULL, sb = 0ULL;
    q4_kv_format_strides(kv_fmt, &kb, &vb, &sb);
    return (uint32_t)(kb + vb + sb);
}

uint32_t q4_kv_block_disk_bytes(uint32_t kv_fmt) {
    return q4_align_up_u32(q4_kv_bytes_per_tok_layer(kv_fmt) * Q4_KV_BLOCK_RATIO, 4096u);
}

typedef enum kv_pg_state {
    KV_PG_UNALLOC  = 0,
    KV_PG_RESIDENT = 1,
    KV_PG_SPILLED  = 2
} kv_pg_state_t;

typedef struct kv_page_meta {
    uint8_t  state;
    uint8_t  dirty;
    uint16_t pin_cnt;
    uint32_t ram_slot;   /* index into ram_bufs[] when RESIDENT */
    uint64_t disk_off;   /* 4KB-aligned uint64_t byte offset in spill file (zero 32b overflow!) */
    uint32_t lru_prev;
    uint32_t lru_next;
} kv_page_meta_t;

typedef struct blk_req {
    uint32_t out_idx;
    uint32_t page_in_layer;
    uint32_t blk_in_page;
    uint64_t blk_disk_off; /* exact 4 KiB-aligned R=4 sector offset on disk! */
} blk_req_t;

typedef struct kv_disk_run {
    uint64_t disk_off;
    uint32_t n_disk_blocks; /* 1..16 contiguous R=4 blocks (<= page_disk_bytes) */
    uint32_t req_start;
    uint32_t req_count;
} kv_disk_run_t;

typedef struct kv_gather_job {
    int                   spill_fd;
    bool                  o_direct;
    uint32_t              tok_bytes;
    uint32_t              block_bytes;
    uint32_t              block_disk_bytes;
    uint32_t              k_bpt;
    uint32_t              v_bpt;
    uint32_t              s_bpt;
    const kv_disk_run_t  *runs;
    uint32_t              n_runs;
    const blk_req_t      *reqs;
    bool                  planar;
    uint8_t              *out_flat;
    uint8_t              *out_k;
    uint8_t              *out_v;
    uint8_t              *out_s;
    _Atomic uint32_t      next_run;
    _Atomic int           err_flag;
    _Atomic uint64_t      bytes_read;
} kv_gather_job_t;

typedef struct kv_pool_worker_arg {
    q4_kv_cache_t *kv;
    uint32_t       worker_idx;
} kv_pool_worker_arg_t;

struct q4_kv_cache {
    uint32_t n_layers;
    uint32_t max_ctx;
    uint32_t resident_toks;
    uint32_t kv_format;
    uint32_t k_bpt;
    uint32_t v_bpt;
    uint32_t s_bpt;
    uint32_t tok_bytes;          /* bytes per token per layer */
    uint32_t block_bytes;        /* 4 * tok_bytes */
    uint32_t block_disk_bytes;   /* ceil_4k(block_bytes): 4096 B K8V4 / 8192 B INT8|FP16 */
    uint32_t page_payload_bytes; /* 64 * tok_bytes */
    uint32_t page_disk_bytes;    /* 16 * block_disk_bytes (65,536 B K8V4 / 131,072 B INT8|FP16) */
    uint32_t pages_per_layer;
    uint32_t total_pages;

    /* Lazy RAM page pool (allocated one 4KB-aligned page at a time as needed!) */
    uint32_t  max_ram_slots;
    uint32_t  alloc_ram_slots;
    uint8_t **ram_bufs;         /* [max_ram_slots], each page_disk_bytes (16 x block_disk_bytes) */
    uint32_t *ram_owner;        /* page_idx owning each ram_slot */

    /* Sparse directory indexed by (layer * pages_per_layer + page_in_layer) */
    kv_page_meta_t *pages;
    uint32_t        lru_head;   /* MRU page_idx */
    uint32_t        lru_tail;   /* LRU page_idx (eviction victim) */
    uint32_t        resident_count;
    uint32_t        spilled_count;
    uint32_t        seq_len;

    /* Spill file (created lazily ONLY when seq_len exceeds resident/hot-ring cap!) */
    char      spill_path[512];
    bool      owns_spill_file;
    bool      want_unlink_on_open;
    bool      unlinked_on_open;
    int       spill_fd;
    bool      spill_o_direct;
    uint64_t  next_disk_off;

    /* Optional 20 KiB K8V4 per-channel V-cache center [n_layers * 512] FP32 */
    float    *v_center;

    /* Reusable 4KB-aligned scratch for single-thread pwrite/pread */
    uint8_t  *io_scratch;

    /* Lazy QD8 parallel gather thread pool (0 threads & 0 B until first multi-run cold gather!) */
    bool                  pool_started;
    bool                  pool_shutdown;
    uint32_t              pool_n_workers;
    pthread_t             pool_threads[Q4_KV_POOL_WORKERS];
    kv_pool_worker_arg_t  pool_args[Q4_KV_POOL_WORKERS];
    uint8_t              *pool_scratch[Q4_KV_POOL_WORKERS];
    pthread_mutex_t       pool_mu;
    pthread_cond_t        pool_cv_work;
    pthread_cond_t        pool_cv_done;
    uint64_t              pool_epoch;
    uint32_t              pool_active;
    kv_gather_job_t      *pool_job;

    /* Telemetry */
    uint64_t  stat_spills;
    uint64_t  stat_reloads;
    uint64_t  stat_ram_hits;
    uint64_t  stat_disk_read_bytes;
    uint64_t  stat_disk_write_bytes;
    bool      mu_init;
    pthread_mutex_t mu;
};

static inline void lru_remove(q4_kv_cache_t *kv, uint32_t pid) {
    kv_page_meta_t *m = &kv->pages[pid];
    if (m->lru_prev != Q4_KV_INVALID_U32) kv->pages[m->lru_prev].lru_next = m->lru_next;
    else kv->lru_head = m->lru_next;
    if (m->lru_next != Q4_KV_INVALID_U32) kv->pages[m->lru_next].lru_prev = m->lru_prev;
    else kv->lru_tail = m->lru_prev;
    m->lru_prev = m->lru_next = Q4_KV_INVALID_U32;
}

static inline void lru_push_front(q4_kv_cache_t *kv, uint32_t pid) {
    kv_page_meta_t *m = &kv->pages[pid];
    m->lru_prev = Q4_KV_INVALID_U32;
    m->lru_next = kv->lru_head;
    if (kv->lru_head != Q4_KV_INVALID_U32) kv->pages[kv->lru_head].lru_prev = pid;
    else kv->lru_tail = pid;
    kv->lru_head = pid;
}

static inline size_t kv_tok_offset_in_page(const q4_kv_cache_t *kv, uint32_t t_in_p) {
    const uint32_t bip  = t_in_p / Q4_KV_BLOCK_RATIO;
    const uint32_t lane = t_in_p % Q4_KV_BLOCK_RATIO;
    return (size_t)bip * (size_t)kv->block_disk_bytes + (size_t)lane * (size_t)kv->tok_bytes;
}

static void kv_pack_planar_into_page(const q4_kv_cache_t *kv, uint8_t *page_buf,
                                     const uint8_t *k_in, const uint8_t *v_in, const uint8_t *s_in,
                                     uint32_t valid_toks) {
    memset(page_buf, 0, kv->page_disk_bytes);
    const uint32_t kb = kv->k_bpt;
    const uint32_t vb = kv->v_bpt;
    const uint32_t sb = kv->s_bpt;
    for (uint32_t t = 0u; t < valid_toks; t++) {
        uint8_t *dst = page_buf + kv_tok_offset_in_page(kv, t);
        if (k_in && kb) memcpy(dst, k_in + (size_t)t * kb, kb);
        if (v_in && vb) memcpy(dst + kb, v_in + (size_t)t * vb, vb);
        if (s_in && sb) memcpy(dst + kb + vb, s_in + (size_t)t * sb, sb);
    }
}

static void kv_unpack_block_to_planar(uint32_t tok_bytes, uint32_t kb, uint32_t vb, uint32_t sb,
                                      const uint8_t *blk_src, uint32_t out_blk_idx,
                                      uint8_t *out_k, uint8_t *out_v, uint8_t *out_s) {
    const size_t base_tok = (size_t)out_blk_idx * Q4_KV_BLOCK_RATIO;
    for (uint32_t lane = 0u; lane < Q4_KV_BLOCK_RATIO; lane++) {
        const uint8_t *src = blk_src + (size_t)lane * tok_bytes;
        const size_t t = base_tok + lane;
        if (out_k && kb) memcpy(out_k + t * kb, src, kb);
        if (out_v && vb) memcpy(out_v + t * vb, src + kb, vb);
        if (out_s && sb) memcpy(out_s + t * sb, src + kb + vb, sb);
    }
}

static void kv_zero_block_planar(uint32_t kb, uint32_t vb, uint32_t sb,
                                 uint32_t out_blk_idx,
                                 uint8_t *out_k, uint8_t *out_v, uint8_t *out_s) {
    const size_t base_tok = (size_t)out_blk_idx * Q4_KV_BLOCK_RATIO;
    if (out_k && kb) memset(out_k + base_tok * kb, 0, (size_t)Q4_KV_BLOCK_RATIO * kb);
    if (out_v && vb) memset(out_v + base_tok * vb, 0, (size_t)Q4_KV_BLOCK_RATIO * vb);
    if (out_s && sb) memset(out_s + base_tok * sb, 0, (size_t)Q4_KV_BLOCK_RATIO * sb);
}

static int ensure_spill_file(q4_kv_cache_t *kv) {
    if (kv->spill_fd >= 0) return 0;
    if (!kv->spill_path[0]) {
        snprintf(kv->spill_path, sizeof(kv->spill_path),
                 "/tmp/q4_kv_spill_%d.bin", (int)getpid());
        kv->owns_spill_file = true;
    }
#if O_DIRECT != 0
    int fd = open(kv->spill_path, O_CREAT | O_RDWR | O_TRUNC | O_DIRECT, 0600);
    if (fd >= 0) {
        kv->spill_fd = fd;
        kv->spill_o_direct = true;
        if (kv->want_unlink_on_open && unlink(kv->spill_path) == 0) {
            kv->unlinked_on_open = true;
        }
        return 0;
    }
#endif
    int fd2 = open(kv->spill_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd2 < 0) return -1;
    kv->spill_fd = fd2;
    kv->spill_o_direct = false;
    if (kv->want_unlink_on_open && unlink(kv->spill_path) == 0) {
        kv->unlinked_on_open = true;
    }
    return 0;
}

static int kv_pwrite_page(q4_kv_cache_t *kv, uint64_t off, const uint8_t *buf) {
    size_t done = 0, total = kv->page_disk_bytes;
    while (done < total) {
        ssize_t r = pwrite(kv->spill_fd, buf + done, total - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
#if defined(POSIX_FADV_DONTNEED)
    if (!kv->spill_o_direct) {
        (void)posix_fadvise(kv->spill_fd, (off_t)off, (off_t)total, POSIX_FADV_DONTNEED);
    }
#endif
    kv->stat_disk_write_bytes += total;
    return 0;
}

static int kv_pread_bytes(int fd, bool o_direct, uint64_t off, uint8_t *buf, size_t total) {
    size_t done = 0;
    while (done < total) {
        ssize_t r = pread(fd, buf + done, total - done, (off_t)(off + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
#if defined(POSIX_FADV_DONTNEED)
    if (!o_direct) {
        (void)posix_fadvise(fd, (off_t)off, (off_t)total, POSIX_FADV_DONTNEED);
    }
#else
    (void)o_direct;
#endif
    return 0;
}

static int kv_pread_page(q4_kv_cache_t *kv, uint64_t off, uint8_t *buf) {
    if (kv_pread_bytes(kv->spill_fd, kv->spill_o_direct, off, buf, kv->page_disk_bytes) != 0) {
        return -1;
    }
    kv->stat_disk_read_bytes += kv->page_disk_bytes;
    return 0;
}

static void kv_exec_gather_runs(kv_gather_job_t *job, uint8_t *scratch) {
    for (;;) {
        uint32_t ri = atomic_fetch_add_explicit(&job->next_run, 1u, memory_order_relaxed);
        if (ri >= job->n_runs) break;
        if (atomic_load_explicit(&job->err_flag, memory_order_relaxed) != 0) break;

        const kv_disk_run_t *run = &job->runs[ri];
        const size_t run_bytes = (size_t)run->n_disk_blocks * (size_t)job->block_disk_bytes;
        if (kv_pread_bytes(job->spill_fd, job->o_direct, run->disk_off, scratch, run_bytes) != 0) {
            atomic_store_explicit(&job->err_flag, -1, memory_order_relaxed);
            break;
        }
        atomic_fetch_add_explicit(&job->bytes_read, (uint64_t)run_bytes, memory_order_relaxed);

        for (uint32_t k = 0u; k < run->req_count; k++) {
            const blk_req_t *rq = &job->reqs[run->req_start + k];
            const size_t rel = (size_t)(rq->blk_disk_off - run->disk_off);
            const uint8_t *blk_src = scratch + rel;
            if (!job->planar) {
                memcpy(job->out_flat + (size_t)rq->out_idx * job->block_bytes,
                       blk_src, job->block_bytes);
            } else {
                kv_unpack_block_to_planar(job->tok_bytes, job->k_bpt, job->v_bpt, job->s_bpt,
                                          blk_src, rq->out_idx,
                                          job->out_k, job->out_v, job->out_s);
            }
        }
    }
}

static void *kv_pool_worker_fn(void *arg) {
    kv_pool_worker_arg_t *wa = (kv_pool_worker_arg_t *)arg;
    q4_kv_cache_t *kv = wa->kv;
    uint8_t *scratch = kv->pool_scratch[wa->worker_idx];
    uint64_t seen_epoch = 0ULL;
    (void)q4_thread_pin_non_prime(true);

    pthread_mutex_lock(&kv->pool_mu);
    for (;;) {
        while (!kv->pool_shutdown && kv->pool_epoch == seen_epoch) {
            pthread_cond_wait(&kv->pool_cv_work, &kv->pool_mu);
        }
        if (kv->pool_shutdown) break;
        seen_epoch = kv->pool_epoch;
        kv_gather_job_t *job = kv->pool_job;
        pthread_mutex_unlock(&kv->pool_mu);

        if (job && scratch) {
            kv_exec_gather_runs(job, scratch);
        }

        pthread_mutex_lock(&kv->pool_mu);
        if (kv->pool_active > 0u) kv->pool_active--;
        if (kv->pool_active == 0u) {
            pthread_cond_signal(&kv->pool_cv_done);
        }
    }
    pthread_mutex_unlock(&kv->pool_mu);
    return NULL;
}

static void kv_ensure_pool_locked(q4_kv_cache_t *kv) {
    if (kv->pool_started) return;
    kv->pool_started  = true;
    kv->pool_shutdown = false;
    kv->pool_epoch    = 0ULL;
    kv->pool_active   = 0u;
    kv->pool_job      = NULL;
    pthread_mutex_init(&kv->pool_mu, NULL);
    pthread_cond_init(&kv->pool_cv_work, NULL);
    pthread_cond_init(&kv->pool_cv_done, NULL);

    const size_t palign = q4_page_align_bytes();
    uint32_t created = 0u;
    for (uint32_t i = 0u; i < Q4_KV_POOL_WORKERS; i++) {
        void *sc = NULL;
        if (posix_memalign(&sc, palign, kv->page_disk_bytes) != 0 || !sc) break;
        kv->pool_scratch[created] = (uint8_t *)sc;
        kv->pool_args[created].kv = kv;
        kv->pool_args[created].worker_idx = created;
        if (pthread_create(&kv->pool_threads[created], NULL, kv_pool_worker_fn,
                           &kv->pool_args[created]) != 0) {
            free(sc);
            kv->pool_scratch[created] = NULL;
            break;
        }
        created++;
    }
    kv->pool_n_workers = created;
}

static void kv_destroy_pool(q4_kv_cache_t *kv) {
    if (!kv || !kv->pool_started) return;
    pthread_mutex_lock(&kv->pool_mu);
    kv->pool_shutdown = true;
    pthread_cond_broadcast(&kv->pool_cv_work);
    pthread_mutex_unlock(&kv->pool_mu);
    for (uint32_t i = 0u; i < kv->pool_n_workers; i++) {
        pthread_join(kv->pool_threads[i], NULL);
        free(kv->pool_scratch[i]);
        kv->pool_scratch[i] = NULL;
    }
    kv->pool_n_workers = 0u;
    pthread_cond_destroy(&kv->pool_cv_done);
    pthread_cond_destroy(&kv->pool_cv_work);
    pthread_mutex_destroy(&kv->pool_mu);
    kv->pool_started = false;
}

q4_kv_cache_t *q4_kv_create(uint32_t n_layers, uint32_t max_ctx,
                            uint32_t resident_toks, uint32_t kv_format,
                            const char *spill_path) {
    if (n_layers == 0 || max_ctx == 0) return NULL;
    if (resident_toks < Q4_KV_PAGE_TOKS) resident_toks = Q4_KV_PAGE_TOKS;
    if (resident_toks > max_ctx) resident_toks = max_ctx;

    q4_kv_cache_t *kv = (q4_kv_cache_t *)calloc(1, sizeof(*kv));
    if (!kv) return NULL;
    uint64_t kb = 0ULL, vb = 0ULL, sb = 0ULL;
    q4_kv_format_strides(kv_format, &kb, &vb, &sb);
    kv->n_layers           = n_layers;
    kv->max_ctx            = max_ctx;
    kv->resident_toks      = resident_toks;
    kv->kv_format          = kv_format;
    kv->k_bpt              = (uint32_t)kb;
    kv->v_bpt              = (uint32_t)vb;
    kv->s_bpt              = (uint32_t)sb;
    kv->tok_bytes          = (uint32_t)(kb + vb + sb);
    kv->block_bytes        = kv->tok_bytes * Q4_KV_BLOCK_RATIO;
    kv->block_disk_bytes   = q4_align_up_u32(kv->block_bytes, 4096u);
    kv->page_payload_bytes = kv->tok_bytes * Q4_KV_PAGE_TOKS;
    kv->page_disk_bytes    = Q4_KV_BLOCKS_PER_PG * kv->block_disk_bytes;
    kv->pages_per_layer    = (max_ctx + Q4_KV_PAGE_TOKS - 1u) / Q4_KV_PAGE_TOKS;
    kv->total_pages        = kv->n_layers * kv->pages_per_layer;
    kv->max_ram_slots      = kv->n_layers * ((resident_toks + Q4_KV_PAGE_TOKS - 1u) / Q4_KV_PAGE_TOKS);
    if (kv->max_ram_slots < kv->n_layers) kv->max_ram_slots = kv->n_layers;
    kv->spill_fd           = -1;
    kv->lru_head           = Q4_KV_INVALID_U32;
    kv->lru_tail           = Q4_KV_INVALID_U32;
    if (spill_path && spill_path[0]) {
        /* Delete any stale orphan spill file left by an earlier SIGKILL/lmkd crash */
        (void)unlink(spill_path);
        snprintf(kv->spill_path, sizeof(kv->spill_path), "%s", spill_path);
        kv->owns_spill_file = true;
    }

    kv->pages     = (kv_page_meta_t *)calloc(kv->total_pages, sizeof(kv_page_meta_t));
    kv->ram_bufs  = (uint8_t **)calloc(kv->max_ram_slots, sizeof(uint8_t *));
    kv->ram_owner = (uint32_t *)malloc(kv->max_ram_slots * sizeof(uint32_t));
    void *sc = NULL;
    const size_t palign = q4_page_align_bytes();
    if (!kv->pages || !kv->ram_bufs || !kv->ram_owner ||
        posix_memalign(&sc, palign, kv->page_disk_bytes) != 0) {
        free(sc);
        q4_kv_destroy(kv);
        return NULL;
    }
    kv->io_scratch = (uint8_t *)sc;
    for (uint32_t i = 0; i < kv->total_pages; i++) {
        kv->pages[i].ram_slot = Q4_KV_INVALID_U32;
        kv->pages[i].disk_off = UINT64_MAX;
        kv->pages[i].lru_prev = Q4_KV_INVALID_U32;
        kv->pages[i].lru_next = Q4_KV_INVALID_U32;
    }
    for (uint32_t i = 0; i < kv->max_ram_slots; i++) kv->ram_owner[i] = Q4_KV_INVALID_U32;
    pthread_mutex_init(&kv->mu, NULL);
    kv->mu_init = true;
    return kv;
}

void q4_kv_destroy(q4_kv_cache_t *kv) {
    if (!kv) return;
    kv_destroy_pool(kv);
    if (kv->ram_bufs) {
        for (uint32_t i = 0; i < kv->alloc_ram_slots; i++) free(kv->ram_bufs[i]);
        free(kv->ram_bufs);
    }
    free(kv->ram_owner);
    free(kv->pages);
    free(kv->v_center);
    free(kv->io_scratch);
    if (kv->spill_fd >= 0) {
        close(kv->spill_fd);
    }
    if (kv->owns_spill_file && !kv->unlinked_on_open && kv->spill_path[0]) {
        (void)unlink(kv->spill_path);
    }
    if (kv->mu_init) {
        pthread_mutex_destroy(&kv->mu);
    }
    free(kv);
}

void q4_kv_set_unlink_on_open(q4_kv_cache_t *kv, bool enable) {
    if (!kv) return;
    pthread_mutex_lock(&kv->mu);
    kv->want_unlink_on_open = enable;
    if (enable && kv->spill_fd >= 0 && !kv->unlinked_on_open && kv->spill_path[0]) {
        if (unlink(kv->spill_path) == 0) {
            kv->unlinked_on_open = true;
        }
    }
    pthread_mutex_unlock(&kv->mu);
}

bool q4_kv_is_unlinked_on_open(const q4_kv_cache_t *kv) {
    if (!kv) return false;
    q4_kv_cache_t *m = (q4_kv_cache_t *)kv;
    pthread_mutex_lock(&m->mu);
    bool v = m->unlinked_on_open;
    pthread_mutex_unlock(&m->mu);
    return v;
}

uint32_t q4_clamp_max_context(int32_t requested) {
    if (requested <= 0) return Q4_DEFAULT_MAX_CTX;
    uint32_t v = (uint32_t)requested;
    if (v < Q4_MIN_CONTEXT_TOKS) return Q4_MIN_CONTEXT_TOKS;
    if (v > Q4_MAX_CONTEXT_TOKS) return Q4_MAX_CONTEXT_TOKS;
    return v;
}

char *q4_build_sibling_kv_spill_path(const char *model_path) {
    if (!model_path || !model_path[0]) return NULL;
    static const char kSpillName[] = ".harmony_kv_spill.q4kv";
    const char *slash = strrchr(model_path, '/');
    if (!slash) {
        return strdup(kSpillName);
    }
    if (slash == model_path) {
        size_t need = 1u + sizeof(kSpillName);
        char *p = (char *)malloc(need);
        if (!p) return NULL;
        snprintf(p, need, "/%s", kSpillName);
        return p;
    }
    size_t dlen = (size_t)(slash - model_path);
    size_t need = dlen + 1u + sizeof(kSpillName);
    char *p = (char *)malloc(need);
    if (!p) return NULL;
    snprintf(p, need, "%.*s/%s", (int)dlen, model_path, kSpillName);
    return p;
}

void q4_kv_reset(q4_kv_cache_t *kv) {
    if (!kv) return;
    pthread_mutex_lock(&kv->mu);
    for (uint32_t i = 0; i < kv->total_pages; i++) {
        kv->pages[i].state    = KV_PG_UNALLOC;
        kv->pages[i].dirty    = 0;
        kv->pages[i].pin_cnt  = 0;
        kv->pages[i].ram_slot = Q4_KV_INVALID_U32;
        kv->pages[i].disk_off = UINT64_MAX;
        kv->pages[i].lru_prev = Q4_KV_INVALID_U32;
        kv->pages[i].lru_next = Q4_KV_INVALID_U32;
    }
    for (uint32_t i = 0; i < kv->alloc_ram_slots; i++) kv->ram_owner[i] = Q4_KV_INVALID_U32;
    kv->lru_head = kv->lru_tail = Q4_KV_INVALID_U32;
    kv->resident_count = kv->spilled_count = kv->seq_len = 0;
    kv->next_disk_off = 0;
    pthread_mutex_unlock(&kv->mu);
}

int q4_kv_set_v_center(q4_kv_cache_t *kv, uint32_t layer, const float *center_512) {
    if (!kv || !center_512 || layer >= kv->n_layers) return -1;
    if (!kv->v_center) {
        kv->v_center = (float *)calloc((size_t)kv->n_layers * 512u, sizeof(float));
        if (!kv->v_center) return -1;
    }
    memcpy(kv->v_center + (size_t)layer * 512u, center_512, 512u * sizeof(float));
    return 0;
}

static int acquire_ram_slot_locked(q4_kv_cache_t *kv, uint32_t *out_slot) {
    /* 1. Reuse any already-allocated free slot (e.g. after reset) */
    for (uint32_t i = 0; i < kv->alloc_ram_slots; i++) {
        if (kv->ram_owner[i] == Q4_KV_INVALID_U32) { *out_slot = i; return 0; }
    }
    /* 2. Lazy-grow a new 4KB-aligned RAM page up to max_ram_slots */
    if (kv->alloc_ram_slots < kv->max_ram_slots) {
        void *p = NULL;
        if (posix_memalign(&p, q4_page_align_bytes(), kv->page_disk_bytes) != 0) return -1;
        memset(p, 0, kv->page_disk_bytes);
        uint32_t s = kv->alloc_ram_slots++;
        kv->ram_bufs[s] = (uint8_t *)p;
        *out_slot = s;
        return 0;
    }
    /* 3. Evict LRU unpinned page -> spill 64 KiB/128 KiB 4KB-block-aligned page to UFS O_DIRECT! */
    uint32_t vic = kv->lru_tail;
    while (vic != Q4_KV_INVALID_U32 && kv->pages[vic].pin_cnt > 0) {
        vic = kv->pages[vic].lru_prev;
    }
    if (vic == Q4_KV_INVALID_U32) return -1;

    kv_page_meta_t *vm = &kv->pages[vic];
    uint32_t s = vm->ram_slot;
    if (vm->dirty || vm->disk_off == UINT64_MAX) {
        if (ensure_spill_file(kv) != 0) return -1;
        if (vm->disk_off == UINT64_MAX) {
            vm->disk_off = kv->next_disk_off;
            kv->next_disk_off += (uint64_t)kv->page_disk_bytes;
        }
        if (kv_pwrite_page(kv, vm->disk_off, kv->ram_bufs[s]) != 0) return -1;
        vm->dirty = 0;
        kv->stat_spills++;
    }
    lru_remove(kv, vic);
    vm->state    = KV_PG_SPILLED;
    vm->ram_slot = Q4_KV_INVALID_U32;
    kv->ram_owner[s] = Q4_KV_INVALID_U32;
    kv->resident_count--;
    kv->spilled_count++;
    *out_slot = s;
    return 0;
}

int q4_kv_put_token(q4_kv_cache_t *kv, uint32_t layer, uint32_t pos, const void *tok_bytes_in) {
    if (!kv || !tok_bytes_in || layer >= kv->n_layers || pos >= kv->max_ctx) return -1;
    uint32_t p_in_l = pos / Q4_KV_PAGE_TOKS;
    uint32_t t_in_p = pos % Q4_KV_PAGE_TOKS;
    uint32_t pid    = layer * kv->pages_per_layer + p_in_l;

    pthread_mutex_lock(&kv->mu);
    kv_page_meta_t *m = &kv->pages[pid];
    if (m->state == KV_PG_UNALLOC) {
        uint32_t slot = 0;
        if (acquire_ram_slot_locked(kv, &slot) != 0) { pthread_mutex_unlock(&kv->mu); return -1; }
        memset(kv->ram_bufs[slot], 0, kv->page_disk_bytes);
        m->state = KV_PG_RESIDENT;
        m->ram_slot = slot;
        kv->ram_owner[slot] = pid;
        kv->resident_count++;
        lru_push_front(kv, pid);
    } else if (m->state == KV_PG_SPILLED) {
        uint32_t slot = 0;
        if (acquire_ram_slot_locked(kv, &slot) != 0) { pthread_mutex_unlock(&kv->mu); return -1; }
        if (kv_pread_page(kv, m->disk_off, kv->ram_bufs[slot]) != 0) {
            pthread_mutex_unlock(&kv->mu); return -1;
        }
        m->state = KV_PG_RESIDENT;
        m->ram_slot = slot;
        kv->ram_owner[slot] = pid;
        kv->spilled_count--;
        kv->resident_count++;
        kv->stat_reloads++;
        lru_push_front(kv, pid);
    } else {
        lru_remove(kv, pid);
        lru_push_front(kv, pid);
    }

    memcpy(kv->ram_bufs[m->ram_slot] + kv_tok_offset_in_page(kv, t_in_p),
           tok_bytes_in, kv->tok_bytes);
    m->dirty = 1;
    if (pos + 1u > kv->seq_len) kv->seq_len = pos + 1u;
    pthread_mutex_unlock(&kv->mu);
    return 0;
}

int q4_kv_put_page(q4_kv_cache_t *kv, uint32_t layer, uint32_t page_idx,
                   const void *page_bytes_in, uint32_t valid_toks) {
    if (!kv || !page_bytes_in || layer >= kv->n_layers || page_idx >= kv->pages_per_layer) {
        return -1;
    }
    if (valid_toks == 0 || valid_toks > Q4_KV_PAGE_TOKS) valid_toks = Q4_KV_PAGE_TOKS;
    uint32_t pid = layer * kv->pages_per_layer + page_idx;

    pthread_mutex_lock(&kv->mu);
    kv_page_meta_t *m = &kv->pages[pid];
    if (m->state == KV_PG_RESIDENT) {
        lru_remove(kv, pid);
        lru_push_front(kv, pid);
    } else {
        uint32_t slot = 0;
        if (acquire_ram_slot_locked(kv, &slot) != 0) {
            pthread_mutex_unlock(&kv->mu);
            return -1;
        }
        if (m->state == KV_PG_SPILLED) {
            kv->spilled_count--;
        }
        m->state = KV_PG_RESIDENT;
        m->ram_slot = slot;
        kv->ram_owner[slot] = pid;
        kv->resident_count++;
        lru_push_front(kv, pid);
    }
    uint8_t *dst_pg = kv->ram_bufs[m->ram_slot];
    memset(dst_pg, 0, kv->page_disk_bytes);
    const uint8_t *src_pg = (const uint8_t *)page_bytes_in;
    for (uint32_t t = 0u; t < valid_toks; t++) {
        memcpy(dst_pg + kv_tok_offset_in_page(kv, t),
               src_pg + (size_t)t * kv->tok_bytes,
               kv->tok_bytes);
    }
    m->dirty = 1;
    uint32_t end_pos = page_idx * Q4_KV_PAGE_TOKS + valid_toks;
    if (end_pos > kv->max_ctx) end_pos = kv->max_ctx;
    if (end_pos > kv->seq_len) kv->seq_len = end_pos;
    pthread_mutex_unlock(&kv->mu);
    return 0;
}

int q4_kv_put_page_planar(q4_kv_cache_t *kv, uint32_t layer, uint32_t page_idx,
                          const void *k_in, const void *v_in, const void *s_in,
                          uint32_t valid_toks, bool spill_immediately) {
    if (!kv || !k_in || !v_in || layer >= kv->n_layers || page_idx >= kv->pages_per_layer) {
        return -1;
    }
    if (valid_toks == 0u || valid_toks > Q4_KV_PAGE_TOKS) valid_toks = Q4_KV_PAGE_TOKS;
    uint32_t pid = layer * kv->pages_per_layer + page_idx;

    pthread_mutex_lock(&kv->mu);
    kv_page_meta_t *m = &kv->pages[pid];

    if (spill_immediately) {
        /* Direct 0-extra-RAM UFS spill path used by Q4_MB_FLAG_KV_EVICT (DSP Hot Ring owns RAM!).
         * Perform all I/O BEFORE releasing the resident RAM slot so any open/pwrite failure
         * leaves the resident page intact instead of corrupting m->ram_slot = 0xFFFFFFFF. */
        if (ensure_spill_file(kv) != 0) {
            pthread_mutex_unlock(&kv->mu);
            return -1;
        }
        const bool alloc_new_off = (m->disk_off == UINT64_MAX);
        const uint64_t target_off = alloc_new_off ? kv->next_disk_off : m->disk_off;
        kv_pack_planar_into_page(kv, kv->io_scratch,
                                 (const uint8_t *)k_in,
                                 (const uint8_t *)v_in,
                                 (const uint8_t *)s_in,
                                 valid_toks);
        if (kv_pwrite_page(kv, target_off, kv->io_scratch) != 0) {
            pthread_mutex_unlock(&kv->mu);
            return -1;
        }
        if (alloc_new_off) {
            m->disk_off = target_off;
            kv->next_disk_off += (uint64_t)kv->page_disk_bytes;
        }
        if (m->state == KV_PG_RESIDENT) {
            uint32_t s = m->ram_slot;
            lru_remove(kv, pid);
            if (s < kv->alloc_ram_slots) kv->ram_owner[s] = Q4_KV_INVALID_U32;
            m->ram_slot = Q4_KV_INVALID_U32;
            if (kv->resident_count > 0u) kv->resident_count--;
        }
        if (m->state != KV_PG_SPILLED) {
            kv->spilled_count++;
        }
        m->state = KV_PG_SPILLED;
        m->dirty = 0;
        kv->stat_spills++;
    } else {
        if (m->state == KV_PG_RESIDENT) {
            lru_remove(kv, pid);
            lru_push_front(kv, pid);
        } else {
            uint32_t slot = 0;
            if (acquire_ram_slot_locked(kv, &slot) != 0) {
                pthread_mutex_unlock(&kv->mu);
                return -1;
            }
            if (m->state == KV_PG_SPILLED && kv->spilled_count > 0u) {
                kv->spilled_count--;
            }
            m->state = KV_PG_RESIDENT;
            m->ram_slot = slot;
            kv->ram_owner[slot] = pid;
            kv->resident_count++;
            lru_push_front(kv, pid);
        }
        kv_pack_planar_into_page(kv, kv->ram_bufs[m->ram_slot],
                                 (const uint8_t *)k_in,
                                 (const uint8_t *)v_in,
                                 (const uint8_t *)s_in,
                                 valid_toks);
        m->dirty = 1;
    }

    uint32_t end_pos = page_idx * Q4_KV_PAGE_TOKS + valid_toks;
    if (end_pos > kv->max_ctx) end_pos = kv->max_ctx;
    if (end_pos > kv->seq_len) kv->seq_len = end_pos;
    pthread_mutex_unlock(&kv->mu);
    return 0;
}

static int cmp_blk_req_off(const void *pa, const void *pb) {
    const blk_req_t *a = (const blk_req_t *)pa;
    const blk_req_t *b = (const blk_req_t *)pb;
    if (a->blk_disk_off < b->blk_disk_off) return -1;
    if (a->blk_disk_off > b->blk_disk_off) return 1;
    return (a->out_idx < b->out_idx) ? -1 : (a->out_idx > b->out_idx ? 1 : 0);
}

static int kv_gather_blocks_impl(q4_kv_cache_t *kv, uint32_t layer,
                                 const uint32_t *block_ids, uint32_t n_blocks,
                                 bool planar,
                                 uint8_t *out_flat,
                                 uint8_t *out_k, uint8_t *out_v, uint8_t *out_s) {
    if (!kv || !block_ids || layer >= kv->n_layers) return -1;
    if (!planar && !out_flat) return -1;
    if (planar && (!out_k || !out_v)) return -1;
    if (n_blocks == 0u) return 0;

    blk_req_t stack_reqs[512];
    kv_disk_run_t stack_runs[512];
    blk_req_t *disk_reqs = (n_blocks <= 512u)
                         ? stack_reqs
                         : (blk_req_t *)malloc((size_t)n_blocks * sizeof(blk_req_t));
    if (!disk_reqs) return -1;
    uint32_t n_disk = 0u;

    pthread_mutex_lock(&kv->mu);
    for (uint32_t i = 0u; i < n_blocks; i++) {
        uint32_t bid = block_ids[i];
        uint32_t pil = bid / Q4_KV_BLOCKS_PER_PG;
        uint32_t bip = bid % Q4_KV_BLOCKS_PER_PG;
        if (pil >= kv->pages_per_layer) {
            if (!planar) memset(out_flat + (size_t)i * kv->block_bytes, 0, kv->block_bytes);
            else kv_zero_block_planar(kv->k_bpt, kv->v_bpt, kv->s_bpt, i, out_k, out_v, out_s);
            continue;
        }
        uint32_t pid = layer * kv->pages_per_layer + pil;
        kv_page_meta_t *m = &kv->pages[pid];
        if (m->state == KV_PG_RESIDENT) {
            const uint8_t *blk_src = kv->ram_bufs[m->ram_slot] +
                                     (size_t)bip * (size_t)kv->block_disk_bytes;
            if (!planar) {
                memcpy(out_flat + (size_t)i * kv->block_bytes, blk_src, kv->block_bytes);
            } else {
                kv_unpack_block_to_planar(kv->tok_bytes, kv->k_bpt, kv->v_bpt, kv->s_bpt,
                                          blk_src, i, out_k, out_v, out_s);
            }
            kv->stat_ram_hits++;
        } else if (m->state == KV_PG_SPILLED && m->disk_off != UINT64_MAX) {
            disk_reqs[n_disk].out_idx       = i;
            disk_reqs[n_disk].page_in_layer = pil;
            disk_reqs[n_disk].blk_in_page   = bip;
            disk_reqs[n_disk].blk_disk_off  = m->disk_off +
                                              (uint64_t)bip * (uint64_t)kv->block_disk_bytes;
            n_disk++;
        } else {
            if (!planar) memset(out_flat + (size_t)i * kv->block_bytes, 0, kv->block_bytes);
            else kv_zero_block_planar(kv->k_bpt, kv->v_bpt, kv->s_bpt, i, out_k, out_v, out_s);
        }
    }

    int rc = 0;
    if (n_disk > 0u) {
        if (kv->spill_fd < 0) {
            rc = -1;
        } else {
            if (n_disk > 1u) qsort(disk_reqs, n_disk, sizeof(blk_req_t), cmp_blk_req_off);

            /* Coalesce adjacent/duplicate 4 KiB R=4 block reads into contiguous runs <= page_disk_bytes */
            kv_disk_run_t *runs = (n_disk <= 512u)
                                ? stack_runs
                                : (kv_disk_run_t *)malloc((size_t)n_disk * sizeof(kv_disk_run_t));
            if (!runs) {
                rc = -1;
            } else {
                uint32_t n_runs = 0u;
                const uint64_t blk_db = (uint64_t)kv->block_disk_bytes;
                const uint64_t max_run_b = (uint64_t)kv->page_disk_bytes;
                uint32_t j = 0u;
                while (j < n_disk) {
                    uint64_t r_start_off = disk_reqs[j].blk_disk_off;
                    uint64_t r_end_off   = r_start_off + blk_db;
                    uint32_t r_req0      = j;
                    j++;
                    while (j < n_disk) {
                        uint64_t o = disk_reqs[j].blk_disk_off;
                        if (o < r_end_off) {
                            j++; /* duplicate block_id already covered by current run */
                        } else if (o == r_end_off && (r_end_off - r_start_off) + blk_db <= max_run_b) {
                            r_end_off += blk_db;
                            j++;
                        } else {
                            break;
                        }
                    }
                    runs[n_runs].disk_off      = r_start_off;
                    runs[n_runs].n_disk_blocks = (uint32_t)((r_end_off - r_start_off) / blk_db);
                    runs[n_runs].req_start     = r_req0;
                    runs[n_runs].req_count     = j - r_req0;
                    n_runs++;
                }

                kv_gather_job_t job;
                memset(&job, 0, sizeof(job));
                job.spill_fd         = kv->spill_fd;
                job.o_direct         = kv->spill_o_direct;
                job.tok_bytes        = kv->tok_bytes;
                job.block_bytes      = kv->block_bytes;
                job.block_disk_bytes = kv->block_disk_bytes;
                job.k_bpt            = kv->k_bpt;
                job.v_bpt            = kv->v_bpt;
                job.s_bpt            = kv->s_bpt;
                job.runs             = runs;
                job.n_runs           = n_runs;
                job.reqs             = disk_reqs;
                job.planar           = planar;
                job.out_flat         = out_flat;
                job.out_k            = out_k;
                job.out_v            = out_v;
                job.out_s            = out_s;
                atomic_init(&job.next_run, 0u);
                atomic_init(&job.err_flag, 0);
                atomic_init(&job.bytes_read, 0ULL);

                if (n_runs >= 4u) {
                    kv_ensure_pool_locked(kv);
                    if (kv->pool_n_workers > 0u) {
                        pthread_mutex_lock(&kv->pool_mu);
                        kv->pool_job    = &job;
                        kv->pool_active = kv->pool_n_workers;
                        kv->pool_epoch++;
                        pthread_cond_broadcast(&kv->pool_cv_work);
                        pthread_mutex_unlock(&kv->pool_mu);

                        /* Calling thread participates as 8th worker (QD8!) */
                        kv_exec_gather_runs(&job, kv->io_scratch);

                        pthread_mutex_lock(&kv->pool_mu);
                        while (kv->pool_active > 0u) {
                            pthread_cond_wait(&kv->pool_cv_done, &kv->pool_mu);
                        }
                        kv->pool_job = NULL;
                        pthread_mutex_unlock(&kv->pool_mu);
                    } else {
                        kv_exec_gather_runs(&job, kv->io_scratch);
                    }
                } else {
                    kv_exec_gather_runs(&job, kv->io_scratch);
                }

                kv->stat_disk_read_bytes += atomic_load_explicit(&job.bytes_read, memory_order_relaxed);
                kv->stat_reloads         += n_runs;
                rc = atomic_load_explicit(&job.err_flag, memory_order_relaxed);

                if (runs != stack_runs) free(runs);
            }
        }
    }
    pthread_mutex_unlock(&kv->mu);

    if (disk_reqs != stack_reqs) free(disk_reqs);
    return rc;
}

/* Selective gather for QSA sparse attention: copies ONLY `block_ids[0..n_blocks-1]`
 * (each block = 4 tokens = 4 * tok_bytes) into `out_buf`, reading ONLY the selected
 * 4 KiB-aligned R=4 sectors via coalesced parallel QD8 O_DIRECT preads! */
int q4_kv_gather_blocks(q4_kv_cache_t *kv, uint32_t layer,
                        const uint32_t *block_ids, uint32_t n_blocks,
                        void *out_buf) {
    return kv_gather_blocks_impl(kv, layer, block_ids, n_blocks, false,
                                 (uint8_t *)out_buf, NULL, NULL, NULL);
}

/* Wave-9 Pillar 1: Parallel QD8 selective gather directly into planar Shared Gather Arena */
int q4_kv_gather_blocks_planar(q4_kv_cache_t *kv, uint32_t layer,
                               const uint32_t *block_ids, uint32_t n_blocks,
                               void *out_k, void *out_v, void *out_s) {
    return kv_gather_blocks_impl(kv, layer, block_ids, n_blocks, true,
                                 NULL, (uint8_t *)out_k, (uint8_t *)out_v, (uint8_t *)out_s);
}

/* Wave-9 Pillar 1: Service Q4_MB_FLAG_KV_EVICT (1<<2) and Q4_MB_FLAG_KV_FETCH (1<<3) */
int q4_kv_serve_mailbox(q4_kv_paging_host_ctx_t *pctx, q4_miss_mailbox_t *mb) {
    if (!mb) return -1;
    const uint64_t rseq = __atomic_load_n(&mb->dsp_req_seq, __ATOMIC_ACQUIRE);
    const uint64_t aseq = __atomic_load_n(&mb->host_ack_seq, __ATOMIC_RELAXED);
    if (rseq == aseq) return 0;

    const uint64_t t0 = q4_now_ns();
    const uint32_t rflags = __atomic_load_n(&mb->req_flags, __ATOMIC_ACQUIRE);
    int rc = 0;
    int err_no = 0;
    uint64_t io_bytes = 0ULL;

    if (!pctx || !pctx->kv || !pctx->kv_slab_host) {
        rc = -1;
        err_no = ENODEV;
    } else if (rflags & Q4_MB_FLAG_KV_EVICT) {
        const uint32_t slot = mb->layer_id;
        const uint32_t evict_logical_page = mb->n_hits;
        const uint32_t ring_page_slot = mb->batch_k & 0xFFFFu;
        uint32_t valid_toks = (mb->batch_k >> 16) & 0xFFFFu;
        if (valid_toks == 0u || valid_toks > Q4_KV_PAGE_TOKS) valid_toks = Q4_KV_PAGE_TOKS;

        const uint32_t ring_pages = pctx->ring_cap_toks / Q4_KV_PAGE_TOKS;
        const uint32_t max_slots  = Q4_QSA_LAYERS + (pctx->has_mtp ? 1u : 0u);
        if (slot >= max_slots || ring_page_slot >= ring_pages) {
            rc = -1;
            err_no = EINVAL;
        } else {
            uint64_t kb = 0ULL, vb = 0ULL, sb = 0ULL;
            q4_kv_format_strides(pctx->kv_format, &kb, &vb, &sb);
            if (!pctx->no_dmabuf_sync && pctx->sync_cb && pctx->kv_slab_fd >= 0) {
                pctx->sync_cb(pctx->kv_slab_fd, false);
            }
            const size_t tok_start = (size_t)ring_page_slot * Q4_KV_PAGE_TOKS;
            const uint8_t *k_ptr = NULL;
            const uint8_t *v_ptr = NULL;
            const uint8_t *s_ptr = NULL;
            if (slot < Q4_QSA_LAYERS) {
                const size_t tbase = (size_t)slot * (size_t)pctx->ring_cap_toks + tok_start;
                k_ptr = pctx->kv_slab_host + pctx->qsa_k_off + tbase * (size_t)kb;
                v_ptr = pctx->kv_slab_host + pctx->qsa_v_off + tbase * (size_t)vb;
                s_ptr = sb ? (pctx->kv_slab_host + pctx->qsa_s_off + tbase * (size_t)sb) : NULL;
            } else {
                k_ptr = pctx->kv_slab_host + pctx->mtp_k_off + tok_start * (size_t)kb;
                v_ptr = pctx->kv_slab_host + pctx->mtp_v_off + tok_start * (size_t)vb;
                s_ptr = sb ? (pctx->kv_slab_host + pctx->mtp_s_off + tok_start * (size_t)sb) : NULL;
            }
            if (q4_kv_put_page_planar(pctx->kv, slot, evict_logical_page,
                                      k_ptr, v_ptr, s_ptr, valid_toks, true) != 0) {
                rc = -1;
                err_no = errno ? errno : EIO;
            } else {
                io_bytes = (uint64_t)pctx->kv->page_disk_bytes;
                if (pctx->stridekv) {
                    q4_stridekv_notify_ring_evict(pctx->stridekv, slot, evict_logical_page + 1u);
                }
            }
        }
    } else if (rflags & Q4_MB_FLAG_KV_FETCH) {
        const uint32_t slot = mb->layer_id;
        const uint32_t n_cold = mb->n_misses;
        const uint32_t dst_blk_off = mb->n_hits;
        const uint32_t max_slots = Q4_QSA_LAYERS + (pctx->has_mtp ? 1u : 0u);
        if (n_cold == 0u) {
            rc = 0;
        } else if (slot >= max_slots || n_cold > Q4_KV_MAX_FETCH_BLKS ||
                   dst_blk_off > pctx->gather_cap_blocks ||
                   n_cold > pctx->gather_cap_blocks - dst_blk_off) {
            rc = -1;
            err_no = EINVAL;
        } else {
            uint64_t kb = 0ULL, vb = 0ULL, sb = 0ULL;
            q4_kv_format_strides(pctx->kv_format, &kb, &vb, &sb);
            uint32_t blk_ids[Q4_KV_MAX_FETCH_BLKS];
            memcpy(blk_ids, (const void *)mb->entries, (size_t)n_cold * sizeof(uint32_t));
            const size_t dst_tok = (size_t)dst_blk_off * Q4_KV_BLOCK_RATIO;
            uint8_t *dst_k = pctx->kv_slab_host + pctx->gather_k_off + dst_tok * (size_t)kb;
            uint8_t *dst_v = pctx->kv_slab_host + pctx->gather_v_off + dst_tok * (size_t)vb;
            uint8_t *dst_s = sb ? (pctx->kv_slab_host + pctx->gather_s_off + dst_tok * (size_t)sb) : NULL;
            const uint64_t prev_rd = pctx->kv->stat_disk_read_bytes;
            int grc;
            if (pctx->stridekv) {
                grc = q4_stridekv_serve_cold_fetch(pctx->stridekv, pctx->kv, slot,
                                                   blk_ids, n_cold,
                                                   dst_k, dst_v, dst_s, NULL, NULL);
            } else {
                grc = q4_kv_gather_blocks_planar(pctx->kv, slot, blk_ids, n_cold,
                                                 dst_k, dst_v, dst_s);
            }
            if (grc != 0) {
                rc = -1;
                err_no = errno ? errno : EIO;
            } else {
                const uint64_t now_rd = pctx->kv->stat_disk_read_bytes;
                io_bytes = (now_rd >= prev_rd) ? (now_rd - prev_rd) : 0ULL;
                if (!pctx->no_dmabuf_sync && pctx->sync_cb && pctx->kv_slab_fd >= 0) {
                    pctx->sync_cb(pctx->kv_slab_fd, true);
                }
            }
        }
    } else {
        rc = -1;
        err_no = EINVAL;
    }

    mb->host_io_bytes += io_bytes;
    mb->host_io_ns    += (q4_now_ns() - t0);
    if (rc != 0) {
        __atomic_fetch_add(&mb->host_err_count, 1u, __ATOMIC_RELAXED);
        mb->host_last_errno = err_no ? err_no : EIO;
    }
    kv_arm64_dsb_osh();
    __atomic_store_n(&mb->host_ack_seq, rseq, __ATOMIC_RELEASE);
    kv_arm64_dsb_osh();
    return rc;
}

void q4_kv_get_stats(const q4_kv_cache_t *kv, q4_kv_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!kv) return;
    q4_kv_cache_t *m = (q4_kv_cache_t *)kv;
    pthread_mutex_lock(&m->mu);
    out->max_ctx            = kv->max_ctx;
    out->resident_toks      = kv->resident_toks;
    out->seq_len            = kv->seq_len;
    out->kv_format          = kv->kv_format;
    out->page_toks          = Q4_KV_PAGE_TOKS;
    out->block_disk_bytes   = kv->block_disk_bytes;
    out->page_payload_bytes = kv->page_payload_bytes;
    out->page_disk_bytes    = kv->page_disk_bytes;
    out->resident_pages     = kv->resident_count;
    out->spilled_pages      = kv->spilled_count;
    out->alloc_ram_bytes    = (uint64_t)kv->alloc_ram_slots * (uint64_t)kv->page_disk_bytes;
    out->spill_file_bytes   = kv->next_disk_off;
    out->spills             = kv->stat_spills;
    out->reloads            = kv->stat_reloads;
    out->ram_hits           = kv->stat_ram_hits;
    out->disk_read_bytes    = kv->stat_disk_read_bytes;
    out->disk_write_bytes   = kv->stat_disk_write_bytes;
    out->o_direct_active    = kv->spill_o_direct;
    out->unlinked_on_open   = kv->unlinked_on_open;
    pthread_mutex_unlock(&m->mu);
}

/* #1541 V2.2-2: Elastic RAM arena shrink/reclaim via madvise(MADV_DONTNEED).
 * Spills dirty unpinned resident pages cleanly to backing file (preserving 100% KV state!),
 * then advises all released 4 KiB-aligned RAM page slots & I/O scratch buffers back to OS. */
static uint64_t kv_madvise_dontneed_aligned(void *ptr, size_t len) {
#if defined(MADV_DONTNEED)
    if (!ptr || len == 0u) return 0ULL;
    const size_t ps = q4_page_align_bytes();
    uintptr_t lo = ((uintptr_t)ptr + (ps - 1u)) & ~(ps - 1u);
    uintptr_t hi = ((uintptr_t)ptr + len) & ~(ps - 1u);
    if (hi > lo) {
        size_t adv = (size_t)(hi - lo);
        if (madvise((void *)lo, adv, MADV_DONTNEED) == 0) {
            return (uint64_t)adv;
        }
    }
#else
    (void)ptr; (void)len;
#endif
    return 0ULL;
}

uint64_t q4_kv_elastic_shrink(q4_kv_cache_t *kv) {
    if (!kv) return 0ULL;
    uint64_t reclaimed = 0ULL;
    pthread_mutex_lock(&kv->mu);

    /* 1. Spill & evict all unpinned resident pages so zero KV state is lost */
    uint32_t pid = kv->lru_tail;
    while (pid != Q4_KV_INVALID_U32) {
        uint32_t prev_pid = kv->pages[pid].lru_prev;
        kv_page_meta_t *vm = &kv->pages[pid];
        if (vm->state == KV_PG_RESIDENT && vm->pin_cnt == 0u) {
            uint32_t s = vm->ram_slot;
            bool spilled_ok = true;
            if (vm->dirty || vm->disk_off == UINT64_MAX) {
                if (ensure_spill_file(kv) != 0) {
                    spilled_ok = false;
                } else {
                    if (vm->disk_off == UINT64_MAX) {
                        vm->disk_off = kv->next_disk_off;
                        kv->next_disk_off += (uint64_t)kv->page_disk_bytes;
                    }
                    if (kv_pwrite_page(kv, vm->disk_off, kv->ram_bufs[s]) != 0) {
                        spilled_ok = false;
                    } else {
                        vm->dirty = 0;
                        kv->stat_spills++;
                    }
                }
            }
            if (spilled_ok) {
                lru_remove(kv, pid);
                vm->state = KV_PG_SPILLED;
                vm->ram_slot = Q4_KV_INVALID_U32;
                kv->ram_owner[s] = Q4_KV_INVALID_U32;
                if (kv->resident_count > 0u) kv->resident_count--;
                kv->spilled_count++;
            }
        }
        pid = prev_pid;
    }

    /* 2. MADV_DONTNEED all unowned RAM page slots + scratch buffers (pointers remain valid!) */
    for (uint32_t s = 0u; s < kv->alloc_ram_slots; s++) {
        if (kv->ram_owner[s] == Q4_KV_INVALID_U32 && kv->ram_bufs[s]) {
            reclaimed += kv_madvise_dontneed_aligned(kv->ram_bufs[s], kv->page_disk_bytes);
        }
    }
    if (kv->io_scratch) {
        reclaimed += kv_madvise_dontneed_aligned(kv->io_scratch, kv->page_disk_bytes);
    }
    for (uint32_t w = 0u; w < kv->pool_n_workers && w < Q4_KV_POOL_WORKERS; w++) {
        if (kv->pool_scratch[w]) {
            reclaimed += kv_madvise_dontneed_aligned(kv->pool_scratch[w], kv->page_disk_bytes);
        }
    }
    pthread_mutex_unlock(&kv->mu);
    return reclaimed;
}

void q4_kv_elastic_reclaim(q4_kv_cache_t *kv) {
    /* Virtual page slots remain mapped & zero-initialized on demand-fault; nothing to realloc. */
    (void)kv;
}
