/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_kv_streamer.c - 3:1 cadence double-buffered 128K QSA KV streamer
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "q4_kv_streamer.h"
#include "thermal_guard.h"
#include "q4_prewake.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

typedef struct kvs_gather_job {
    uint32_t        qsa_idx;
    uint32_t        slot_idx;
    uint32_t        n_r4;
    uint32_t        r4_ids[Q4_KV_STREAMER_MAX_GATHER_R4];
    uint32_t        n_unique_blk8;
    uint32_t        unique_blk8[Q4_KV_STREAMER_MAX_GATHER_R4];
    _Atomic uint32_t next_blk;
    _Atomic int      err;
    _Atomic uint64_t bytes_read;
    _Atomic uint32_t blocks_read;
} kvs_gather_job_t;

typedef struct kvs_stage_slot {
    uint8_t *buf;                /* Packed R=4 gathered staging buffer (page-aligned) */
    size_t   cap_bytes;
    uint8_t *blk_scratch;        /* Scratch for deduplicated unique blk8 reads */
    size_t   blk_scratch_cap;
    int32_t  loaded_qsa_idx;     /* -1 = empty/trimmed */
    uint32_t n_r4_gathered;
    uint32_t unique_blk8_read;
    size_t   valid_bytes;
    bool     inflight;
    int      last_rc;
} kvs_stage_slot_t;

typedef struct kvs_worker_arg {
    q4_kv_streamer_t *ks;
    uint32_t          worker_idx;
} kvs_worker_arg_t;

struct q4_kv_streamer {
    uint32_t n_qsa_layers;
    uint32_t max_ctx;
    uint32_t kv_format;
    uint32_t tok_bytes;          /* Bytes per token per QSA layer */
    uint32_t r4_bytes;           /* 4 * tok_bytes */
    uint32_t blk8_payload_bytes; /* 8 * tok_bytes */
    uint32_t blk8_disk_bytes;    /* ceil_4k(8 * tok_bytes) */
    uint32_t blocks_per_layer;   /* ceil(max_ctx / 8) */
    uint32_t bitset_words_per_layer;
    uint32_t stage_cap_tokens;

    /* Inline-bitset KV cell metadata (3 bits per 8-token block -> 60 KiB @ 128K x 10L!) */
    _Atomic uint64_t *alloc_bits; /* [n_qsa_layers * bitset_words_per_layer] */
    uint64_t *resident_bits;     /* [n_qsa_layers * bitset_words_per_layer] */
    uint64_t *dirty_bits;        /* [n_qsa_layers * bitset_words_per_layer] */
    uint64_t  meta_bytes;

    /* Double-buffered 2-slot Full-Attn KV staging pool */
    kvs_stage_slot_t slots[Q4_KV_STREAMER_STAGE_SLOTS];

    /* Backing file (lazy open on first write/read; O_DIRECT strictly into aligned host bounce) */
    char     backing_path[512];
    bool     owns_backing_file;
    bool     want_o_direct;
    bool     o_direct_active;
    bool     want_unlink_on_open;
    bool     unlinked_on_open;
    int      fd;
    uint8_t *write_bounce;       /* 4 KiB-aligned private host bounce buffer for writes */

    /* Background mt_pread worker pool (NEVER io_uring; pinned off Prime + nice(+4)!) */
    uint32_t         n_workers;
    bool             pool_started;
    bool             pool_shutdown;
    pthread_t        workers[Q4_KV_STREAMER_MAX_WORKERS];
    kvs_worker_arg_t worker_args[Q4_KV_STREAMER_MAX_WORKERS];
    uint8_t         *worker_bounce[Q4_KV_STREAMER_MAX_WORKERS]; /* Private 4 KiB-aligned bounce */
    pthread_mutex_t  mu;
    pthread_cond_t   cv_done;
    q4_prewake_t     prewake;
    uint64_t         job_epoch;
    uint32_t         active_workers;
    bool             job_active;
    kvs_gather_job_t cur_job;

    /* Telemetry */
    uint64_t stat_prefetches;
    uint64_t stat_gathers;
    uint64_t stat_blocks_written;
    uint64_t stat_blocks_read;
    uint64_t stat_disk_bytes_read;
    uint64_t stat_disk_bytes_written;
    uint64_t stat_trims;
    uint64_t stat_trim_reclaimed;
};

static inline void bitset_set(uint64_t *bits, uint32_t words_per_l, uint32_t l, uint32_t b) {
    bits[(size_t)l * words_per_l + (b >> 6u)] |= (1ULL << (b & 63u));
}

static inline void bitset_set_atomic(_Atomic uint64_t *bits, uint32_t words_per_l, uint32_t l, uint32_t b) {
    atomic_fetch_or_explicit(&bits[(size_t)l * words_per_l + (b >> 6u)],
                             1ULL << (b & 63u), memory_order_release);
}

static inline bool bitset_test_atomic(const _Atomic uint64_t *bits, uint32_t words_per_l, uint32_t l, uint32_t b) {
    uint64_t w = atomic_load_explicit(&bits[(size_t)l * words_per_l + (b >> 6u)], memory_order_acquire);
    return ((w >> (b & 63u)) & 1ULL) != 0ULL;
}

static inline bool bitset_test(const uint64_t *bits, uint32_t words_per_l, uint32_t l, uint32_t b) {
    return ((bits[(size_t)l * words_per_l + (b >> 6u)] >> (b & 63u)) & 1ULL) != 0ULL;
}

static inline void bitset_clear_layer(uint64_t *bits, uint32_t words_per_l, uint32_t l) {
    memset(bits + (size_t)l * words_per_l, 0, (size_t)words_per_l * sizeof(uint64_t));
}

static inline uint64_t kvs_blk_disk_off(const q4_kv_streamer_t *ks, uint32_t qsa_idx, uint32_t blk8_idx) {
    return ((uint64_t)qsa_idx * (uint64_t)ks->blocks_per_layer + (uint64_t)blk8_idx)
         * (uint64_t)ks->blk8_disk_bytes;
}

void q4_kv_streamer_config_default(q4_kv_streamer_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_qsa_layers     = Q4_KV_STREAMER_QSA_LAYERS;
    cfg->max_ctx          = Q4_KV_STREAMER_DEFAULT_CTX;
    cfg->kv_format        = Q4_KV_FMT_K8V4_G64;
    cfg->n_workers        = 2u;
    cfg->stage_cap_tokens = Q4_QSA_TOP_K_TOKENS; /* 2048 -> O(1) sparse staging */
    cfg->use_o_direct     = true;
    cfg->unlink_on_open   = true;
}

int32_t q4_kv_streamer_layer_to_qsa_idx(uint32_t trunk_layer) {
    if (trunk_layer >= Q4_TRUNK_LAYERS) return -1;
    if (((Q4_QSA_LAYER_MASK_DEF >> trunk_layer) & 1ULL) == 0ULL) return -1;
    return (int32_t)(trunk_layer >> 2u); /* 3->0, 7->1, ..., 39->9 */
}

int32_t q4_kv_streamer_prefetch_target_for_gdn(uint32_t trunk_layer) {
    if (trunk_layer >= Q4_TRUNK_LAYERS) return -1;
    if (((Q4_QSA_LAYER_MASK_DEF >> trunk_layer) & 1ULL) != 0ULL) return -1;
    int32_t q = (int32_t)(trunk_layer >> 2u); /* layers 0,1,2 -> QSA 0 (L=3); 4,5,6 -> QSA 1 (L=7) */
    return (q >= 0 && q < (int32_t)Q4_KV_STREAMER_QSA_LAYERS) ? q : -1;
}

static int kvs_ensure_fd_locked(q4_kv_streamer_t *ks) {
    if (ks->fd >= 0) return 0;
    if (!ks->backing_path[0]) {
        snprintf(ks->backing_path, sizeof(ks->backing_path),
                 "/tmp/q4_kv_stream_%d_%p.bin", (int)getpid(), (void *)ks);
        ks->owns_backing_file = true;
    }
#if O_DIRECT != 0
    if (ks->want_o_direct) {
        int fd = open(ks->backing_path, O_CREAT | O_RDWR | O_TRUNC | O_DIRECT, 0600);
        if (fd >= 0) {
            ks->fd = fd;
            ks->o_direct_active = true;
            if (ks->want_unlink_on_open && unlink(ks->backing_path) == 0) {
                ks->unlinked_on_open = true;
            }
            return 0;
        }
    }
#endif
    int fd2 = open(ks->backing_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd2 < 0) return -1;
    ks->fd = fd2;
    ks->o_direct_active = false;
    if (ks->want_unlink_on_open && unlink(ks->backing_path) == 0) {
        ks->unlinked_on_open = true;
    }
    return 0;
}

static int kvs_pwrite_exact(int fd, const void *buf, size_t len, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t r = pwrite(fd, p + done, len - done, (off_t)(off + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int kvs_pread_exact(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, (off_t)(off + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) {
            memset(p + done, 0, len - done);
            return 0;
        }
        done += (size_t)r;
    }
    return 0;
}

static int kvs_ensure_slot_buffers_locked(q4_kv_streamer_t *ks, uint32_t slot_idx) {
    kvs_stage_slot_t *sl = &ks->slots[slot_idx];
    const size_t align = q4_page_align_bytes();
    const size_t want_out = (size_t)Q4_KV_STREAMER_MAX_GATHER_R4 * (size_t)ks->r4_bytes;
    const size_t want_blk = (size_t)Q4_KV_STREAMER_MAX_GATHER_R4 * (size_t)ks->blk8_payload_bytes;

    if (!sl->buf) {
        void *p = NULL;
        size_t alloc_b = (want_out + align - 1u) & ~(align - 1u);
        if (posix_memalign(&p, align, alloc_b) != 0 || !p) return -1;
        sl->buf       = (uint8_t *)p;
        sl->cap_bytes = alloc_b;
    }
    if (!sl->blk_scratch) {
        void *p = NULL;
        size_t alloc_b = (want_blk + align - 1u) & ~(align - 1u);
        if (posix_memalign(&p, align, alloc_b) != 0 || !p) return -1;
        sl->blk_scratch     = (uint8_t *)p;
        sl->blk_scratch_cap = alloc_b;
    }
    return 0;
}

static void kvs_run_worker_slice(q4_kv_streamer_t *ks, kvs_gather_job_t *job, uint8_t *bounce) {
    kvs_stage_slot_t *sl = &ks->slots[job->slot_idx];
    for (;;) {
        if (atomic_load_explicit(&job->err, memory_order_relaxed) != 0) break;
        uint32_t ui = atomic_fetch_add_explicit(&job->next_blk, 1u, memory_order_relaxed);
        if (ui >= job->n_unique_blk8) break;
        uint32_t blk8 = job->unique_blk8[ui];
        uint8_t *dst = sl->blk_scratch + (size_t)ui * (size_t)ks->blk8_payload_bytes;

        if (blk8 >= ks->blocks_per_layer ||
            !bitset_test_atomic(ks->alloc_bits, ks->bitset_words_per_layer, job->qsa_idx, blk8)) {
            memset(dst, 0, ks->blk8_payload_bytes);
            continue;
        }
        uint64_t off = kvs_blk_disk_off(ks, job->qsa_idx, blk8);
        /* Safe mobile I/O: ALWAYS read into 4 KiB-aligned private host bounce buffer! */
        if (kvs_pread_exact(ks->fd, bounce, ks->blk8_disk_bytes, off) != 0) {
            atomic_store_explicit(&job->err, -1, memory_order_relaxed);
            break;
        }
        memcpy(dst, bounce, ks->blk8_payload_bytes);
        atomic_fetch_add_explicit(&job->bytes_read, (uint64_t)ks->blk8_disk_bytes, memory_order_relaxed);
        atomic_fetch_add_explicit(&job->blocks_read, 1u, memory_order_relaxed);
    }
}

static void kvs_scatter_r4_output(q4_kv_streamer_t *ks, const kvs_gather_job_t *job) {
    kvs_stage_slot_t *sl = &ks->slots[job->slot_idx];
    /* Map each requested R=4 block ID -> half of its deduplicated 8-token block */
    for (uint32_t i = 0u; i < job->n_r4; i++) {
        uint32_t r4 = job->r4_ids[i];
        uint32_t blk8 = r4 >> 1u;
        uint32_t half = r4 & 1u;
        /* Binary search sorted unique_blk8[] */
        uint32_t lo = 0u, hi = job->n_unique_blk8;
        uint32_t found = UINT32_MAX;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1u);
            if (job->unique_blk8[mid] == blk8) { found = mid; break; }
            if (job->unique_blk8[mid] < blk8) lo = mid + 1u;
            else hi = mid;
        }
        uint8_t *out_r4 = sl->buf + (size_t)i * (size_t)ks->r4_bytes;
        if (found != UINT32_MAX) {
            const uint8_t *src = sl->blk_scratch
                               + (size_t)found * (size_t)ks->blk8_payload_bytes
                               + (size_t)half * (size_t)ks->r4_bytes;
            memcpy(out_r4, src, ks->r4_bytes);
        } else {
            memset(out_r4, 0, ks->r4_bytes);
        }
    }
}

static void *kvs_worker_main(void *arg) {
    kvs_worker_arg_t *wa = (kvs_worker_arg_t *)arg;
    q4_kv_streamer_t *ks = wa->ks;
    uint8_t *bounce = ks->worker_bounce[wa->worker_idx];

    /* Pin background mt_pread I/O worker off Prime cores & cpu0 + nice(+4) */
    (void)q4_thread_pin_non_prime(true);

    uint64_t seen_epoch = 0ULL;
    for (;;) {
        uint32_t pw_ep = q4_prewake_epoch(&ks->prewake);
        pthread_mutex_lock(&ks->mu);
        if (ks->pool_shutdown) {
            pthread_mutex_unlock(&ks->mu);
            break;
        }
        if (ks->job_epoch == seen_epoch) {
            pthread_mutex_unlock(&ks->mu);
            int wrc = q4_prewake_wait(&ks->prewake, pw_ep, 0u, NULL);
            if (wrc == Q4_PREWAKE_SHUTDOWN) break;
            continue;
        }
        seen_epoch = ks->job_epoch;
        kvs_gather_job_t *job = &ks->cur_job;
        pthread_mutex_unlock(&ks->mu);

        kvs_run_worker_slice(ks, job, bounce);

        pthread_mutex_lock(&ks->mu);
        ks->active_workers--;
        if (ks->active_workers == 0u) {
            /* Last worker finishes R=4 scatter and marks slot ready */
            kvs_stage_slot_t *sl = &ks->slots[job->slot_idx];
            int rc = atomic_load_explicit(&job->err, memory_order_acquire);
            if (rc == 0) {
                kvs_scatter_r4_output(ks, job);
                if (sl->loaded_qsa_idx >= 0 && (uint32_t)sl->loaded_qsa_idx < ks->n_qsa_layers) {
                    bitset_clear_layer(ks->resident_bits, ks->bitset_words_per_layer,
                                       (uint32_t)sl->loaded_qsa_idx);
                }
                sl->loaded_qsa_idx   = (int32_t)job->qsa_idx;
                sl->n_r4_gathered    = job->n_r4;
                sl->unique_blk8_read = job->n_unique_blk8;
                sl->valid_bytes      = (size_t)job->n_r4 * (size_t)ks->r4_bytes;
                for (uint32_t ui = 0u; ui < job->n_unique_blk8; ui++) {
                    if (job->unique_blk8[ui] < ks->blocks_per_layer) {
                        bitset_set(ks->resident_bits, ks->bitset_words_per_layer,
                                   job->qsa_idx, job->unique_blk8[ui]);
                    }
                }
                ks->stat_blocks_read     += atomic_load_explicit(&job->blocks_read, memory_order_relaxed);
                ks->stat_disk_bytes_read += atomic_load_explicit(&job->bytes_read, memory_order_relaxed);
                ks->stat_gathers++;
            }
            sl->last_rc    = rc;
            sl->inflight   = false;
            ks->job_active = false;
            pthread_cond_broadcast(&ks->cv_done);
        }
        pthread_mutex_unlock(&ks->mu);
    }
    return NULL;
}

static int kvs_ensure_pool_locked(q4_kv_streamer_t *ks) {
    if (ks->pool_started) return 0;
    const size_t align = q4_page_align_bytes();
    for (uint32_t w = 0u; w < ks->n_workers; w++) {
        if (ks->worker_bounce[w] != NULL) continue;
        void *p = NULL;
        size_t sz = (ks->blk8_disk_bytes + align - 1u) & ~(align - 1u);
        if (posix_memalign(&p, align, sz) != 0 || !p) {
            return -1;
        }
        ks->worker_bounce[w] = (uint8_t *)p;
    }
    ks->pool_shutdown = false;
    uint32_t created = 0u;
    for (uint32_t w = 0u; w < ks->n_workers; w++) {
        ks->worker_args[w].ks         = ks;
        ks->worker_args[w].worker_idx = w;
        if (pthread_create(&ks->workers[w], NULL, kvs_worker_main, &ks->worker_args[w]) != 0) {
            break;
        }
        created++;
    }
    if (created == 0u) return -1;
    ks->n_workers    = created;
    ks->pool_started = true;
    return 0;
}

static int cmp_u32_asc(const void *pa, const void *pb) {
    uint32_t a = *(const uint32_t *)pa;
    uint32_t b = *(const uint32_t *)pb;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

q4_kv_streamer_t *q4_kv_streamer_create(const q4_kv_streamer_config_t *cfg) {
    q4_kv_streamer_config_t local;
    if (cfg) local = *cfg;
    else q4_kv_streamer_config_default(&local);

    if (local.n_qsa_layers == 0u || local.n_qsa_layers > 64u) {
        local.n_qsa_layers = Q4_KV_STREAMER_QSA_LAYERS;
    }
    if (local.max_ctx == 0u) local.max_ctx = Q4_KV_STREAMER_DEFAULT_CTX;
    if (local.n_workers == 0u) local.n_workers = 2u;
    if (local.n_workers > Q4_KV_STREAMER_MAX_WORKERS) local.n_workers = Q4_KV_STREAMER_MAX_WORKERS;
    if (local.stage_cap_tokens == 0u) local.stage_cap_tokens = Q4_QSA_TOP_K_TOKENS;

    q4_kv_streamer_t *ks = (q4_kv_streamer_t *)calloc(1u, sizeof(*ks));
    if (!ks) return NULL;

    ks->n_qsa_layers       = local.n_qsa_layers;
    ks->max_ctx            = local.max_ctx;
    ks->kv_format          = local.kv_format;
    ks->tok_bytes          = q4_kv_bytes_per_tok_layer(local.kv_format);
    ks->r4_bytes           = 4u * ks->tok_bytes;
    ks->blk8_payload_bytes = Q4_KV_STREAMER_BLOCK_TOKENS * ks->tok_bytes;
    ks->blk8_disk_bytes    = q4_align_up_u32(ks->blk8_payload_bytes, 4096u);
    ks->blocks_per_layer   = (ks->max_ctx + Q4_KV_STREAMER_BLOCK_TOKENS - 1u) / Q4_KV_STREAMER_BLOCK_TOKENS;
    ks->bitset_words_per_layer = (ks->blocks_per_layer + 63u) >> 6u;
    ks->stage_cap_tokens   = local.stage_cap_tokens;
    ks->n_workers          = local.n_workers;
    ks->want_o_direct      = local.use_o_direct;
    ks->want_unlink_on_open = local.unlink_on_open;
    ks->fd                 = -1;

    if (local.backing_path && local.backing_path[0]) {
        snprintf(ks->backing_path, sizeof(ks->backing_path), "%s", local.backing_path);
        ks->owns_backing_file = false;
    }

    const size_t total_words = (size_t)ks->n_qsa_layers * (size_t)ks->bitset_words_per_layer;
    ks->alloc_bits    = (_Atomic uint64_t *)calloc(total_words, sizeof(_Atomic uint64_t));
    ks->resident_bits = (uint64_t *)calloc(total_words, sizeof(uint64_t));
    ks->dirty_bits    = (uint64_t *)calloc(total_words, sizeof(uint64_t));
    ks->meta_bytes    = 3ULL * (uint64_t)total_words * sizeof(uint64_t);
    if (ks->alloc_bits) {
        for (size_t i = 0u; i < total_words; i++) atomic_init(&ks->alloc_bits[i], 0ULL);
    }

    const size_t align = q4_page_align_bytes();
    void *wb = NULL;
    size_t wb_sz = (ks->blk8_disk_bytes + align - 1u) & ~(align - 1u);
    if (!ks->alloc_bits || !ks->resident_bits || !ks->dirty_bits ||
        posix_memalign(&wb, align, wb_sz) != 0 || !wb) {
        free(wb);
        free(ks->alloc_bits);
        free(ks->resident_bits);
        free(ks->dirty_bits);
        free(ks);
        return NULL;
    }
    ks->write_bounce = (uint8_t *)wb;

    for (uint32_t s = 0u; s < Q4_KV_STREAMER_STAGE_SLOTS; s++) {
        ks->slots[s].loaded_qsa_idx = -1;
    }

    pthread_mutex_init(&ks->mu, NULL);
    pthread_cond_init(&ks->cv_done, NULL);
    q4_prewake_init(&ks->prewake);
    return ks;
}

void q4_kv_streamer_destroy(q4_kv_streamer_t *ks) {
    if (!ks) return;
    pthread_mutex_lock(&ks->mu);
    while (ks->job_active) {
        pthread_cond_wait(&ks->cv_done, &ks->mu);
    }
    if (ks->pool_started) {
        ks->pool_shutdown = true;
        pthread_mutex_unlock(&ks->mu);
        q4_prewake_shutdown(&ks->prewake);
        for (uint32_t w = 0u; w < ks->n_workers; w++) {
            (void)pthread_join(ks->workers[w], NULL);
        }
        pthread_mutex_lock(&ks->mu);
    }
    pthread_mutex_unlock(&ks->mu);

    for (uint32_t w = 0u; w < Q4_KV_STREAMER_MAX_WORKERS; w++) {
        free(ks->worker_bounce[w]);
    }
    for (uint32_t s = 0u; s < Q4_KV_STREAMER_STAGE_SLOTS; s++) {
        free(ks->slots[s].buf);
        free(ks->slots[s].blk_scratch);
    }
    if (ks->fd >= 0) {
        (void)q4_fadvise_dontneed(ks->fd, 0, 0);
        close(ks->fd);
    }
    if (ks->owns_backing_file && !ks->unlinked_on_open && ks->backing_path[0]) {
        (void)unlink(ks->backing_path);
    }
    free(ks->write_bounce);
    free(ks->alloc_bits);
    free(ks->resident_bits);
    free(ks->dirty_bits);
    q4_prewake_destroy(&ks->prewake);
    pthread_cond_destroy(&ks->cv_done);
    pthread_mutex_destroy(&ks->mu);
    free(ks);
}

int q4_kv_streamer_write_block(q4_kv_streamer_t *ks,
                               uint32_t qsa_idx,
                               uint32_t blk8_idx,
                               const uint8_t *payload,
                               uint32_t valid_tokens) {
    if (!ks || !payload || qsa_idx >= ks->n_qsa_layers || blk8_idx >= ks->blocks_per_layer) {
        return -1;
    }
    if (valid_tokens == 0u || valid_tokens > Q4_KV_STREAMER_BLOCK_TOKENS) {
        valid_tokens = Q4_KV_STREAMER_BLOCK_TOKENS;
    }

    pthread_mutex_lock(&ks->mu);
    /* Wait for any active background pread workers to finish before touching ks->fd
     * (especially O_DIRECT close/reopen fallback) or mutating alloc_bits. */
    while (ks->job_active) {
        pthread_cond_wait(&ks->cv_done, &ks->mu);
    }
    if (kvs_ensure_fd_locked(ks) != 0) {
        pthread_mutex_unlock(&ks->mu);
        return -1;
    }

    const size_t copy_bytes = (size_t)valid_tokens * (size_t)ks->tok_bytes;
    memcpy(ks->write_bounce, payload, copy_bytes);
    if (copy_bytes < ks->blk8_disk_bytes) {
        memset(ks->write_bounce + copy_bytes, 0, ks->blk8_disk_bytes - copy_bytes);
    }

    const uint64_t off = kvs_blk_disk_off(ks, qsa_idx, blk8_idx);
    int rc = kvs_pwrite_exact(ks->fd, ks->write_bounce, ks->blk8_disk_bytes, off);
    if (rc != 0 && ks->o_direct_active) {
        /* Fallback to buffered I/O if virtual/tmpfs rejects O_DIRECT pwrite.
         * Prefer clearing O_DIRECT in-place via F_SETFL so an already-unlinked inode
         * (unlink_on_open) keeps all prior blocks intact without reopening a path! */
#if O_DIRECT != 0
        int fl = fcntl(ks->fd, F_GETFL, 0);
        if (fl >= 0 && fcntl(ks->fd, F_SETFL, fl & ~O_DIRECT) == 0) {
            ks->o_direct_active = false;
            rc = kvs_pwrite_exact(ks->fd, ks->write_bounce, ks->blk8_disk_bytes, off);
        } else if (!ks->unlinked_on_open) {
            close(ks->fd);
            ks->fd = open(ks->backing_path, O_CREAT | O_RDWR, 0600);
            ks->o_direct_active = false;
            if (ks->fd >= 0) {
                rc = kvs_pwrite_exact(ks->fd, ks->write_bounce, ks->blk8_disk_bytes, off);
            }
        }
#endif
    }
    if (rc == 0) {
        bitset_set_atomic(ks->alloc_bits, ks->bitset_words_per_layer, qsa_idx, blk8_idx);
        ks->stat_blocks_written++;
        ks->stat_disk_bytes_written += (uint64_t)ks->blk8_disk_bytes;
    }
    pthread_mutex_unlock(&ks->mu);
    return rc;
}

int q4_kv_streamer_prefetch_async(q4_kv_streamer_t *ks,
                                  uint32_t qsa_idx,
                                  const uint32_t *r4_blk_ids,
                                  uint32_t n_r4_blocks) {
    if (!ks || qsa_idx >= ks->n_qsa_layers) return -1;
    if (n_r4_blocks > 0u && !r4_blk_ids) return -1;

    /* Cap sparse gather at Q4_KV_STREAMER_MAX_GATHER_R4 (512 R=4 blocks = 2048 tokens) -> O(1) I/O! */
    uint32_t capped_n = (n_r4_blocks > Q4_KV_STREAMER_MAX_GATHER_R4)
                      ? Q4_KV_STREAMER_MAX_GATHER_R4 : n_r4_blocks;
    const uint32_t slot_idx = qsa_idx & 1u;

    pthread_mutex_lock(&ks->mu);
    /* Wait for any previous async job to complete before dispatching next */
    while (ks->job_active) {
        pthread_cond_wait(&ks->cv_done, &ks->mu);
    }
    if (kvs_ensure_fd_locked(ks) != 0 ||
        kvs_ensure_slot_buffers_locked(ks, slot_idx) != 0 ||
        kvs_ensure_pool_locked(ks) != 0) {
        pthread_mutex_unlock(&ks->mu);
        return -1;
    }

    kvs_gather_job_t *job = &ks->cur_job;
    job->qsa_idx  = qsa_idx;
    job->slot_idx = slot_idx;
    job->n_r4     = capped_n;

    uint32_t raw_blk8[Q4_KV_STREAMER_MAX_GATHER_R4];
    for (uint32_t i = 0u; i < capped_n; i++) {
        job->r4_ids[i] = r4_blk_ids[i];
        raw_blk8[i]    = r4_blk_ids[i] >> 1u; /* 2 adjacent R=4 blocks coalesce to 1 blk8! */
    }
    uint32_t nu = 0u;
    if (capped_n > 0u) {
        qsort(raw_blk8, capped_n, sizeof(uint32_t), cmp_u32_asc);
        for (uint32_t i = 0u; i < capped_n; i++) {
            if (nu == 0u || raw_blk8[i] != job->unique_blk8[nu - 1u]) {
                job->unique_blk8[nu++] = raw_blk8[i];
            }
        }
    }
    job->n_unique_blk8 = nu;
    atomic_store_explicit(&job->next_blk, 0u, memory_order_relaxed);
    atomic_store_explicit(&job->err, 0, memory_order_relaxed);
    atomic_store_explicit(&job->bytes_read, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&job->blocks_read, 0u, memory_order_relaxed);

    ks->slots[slot_idx].inflight = true;
    ks->slots[slot_idx].last_rc  = 0;
    ks->stat_prefetches++;

    if (nu == 0u) {
        kvs_stage_slot_t *sl = &ks->slots[slot_idx];
        if (sl->loaded_qsa_idx >= 0 && (uint32_t)sl->loaded_qsa_idx < ks->n_qsa_layers) {
            bitset_clear_layer(ks->resident_bits, ks->bitset_words_per_layer,
                               (uint32_t)sl->loaded_qsa_idx);
        }
        sl->loaded_qsa_idx   = (int32_t)qsa_idx;
        sl->n_r4_gathered    = 0u;
        sl->unique_blk8_read = 0u;
        sl->valid_bytes      = 0u;
        sl->inflight         = false;
        pthread_mutex_unlock(&ks->mu);
        return 0;
    }

    ks->job_active     = true;
    ks->active_workers = ks->n_workers;
    ks->job_epoch++;
    pthread_mutex_unlock(&ks->mu);
    (void)q4_prewake_signal(&ks->prewake);
    return 0;
}

void q4_kv_streamer_prewake(q4_kv_streamer_t *ks) {
    if (!ks) return;
    (void)q4_prewake_signal(&ks->prewake);
}

int q4_kv_streamer_hint_gdn_layer(q4_kv_streamer_t *ks,
                                  uint32_t trunk_layer,
                                  uint32_t n_kv_tokens,
                                  const uint32_t *r4_blk_ids,
                                  uint32_t n_r4_blocks) {
    if (!ks) return 0;
    /* Resident <= 2048-token QSA window requires zero disk gather */
    if (n_kv_tokens <= (Q4_KV_STREAMER_MAX_GATHER_R4 * 4u)) return 0;
    /* Trigger strictly once on lead GDN layer L = 4*q of each 3:1 GDN:QSA block */
    if ((trunk_layer & 3u) != 0u) return 0;
    int32_t target_qsa = q4_kv_streamer_prefetch_target_for_gdn(trunk_layer);
    if (target_qsa < 0 || (uint32_t)target_qsa >= ks->n_qsa_layers) return 0;
    if (!r4_blk_ids || n_r4_blocks == 0u) return 0;
    int rc = q4_kv_streamer_prefetch_async(ks, (uint32_t)target_qsa, r4_blk_ids, n_r4_blocks);
    return (rc == 0) ? 1 : -1;
}

int q4_kv_streamer_await_slot(q4_kv_streamer_t *ks,
                              uint32_t qsa_idx,
                              const uint8_t **out_buf,
                              size_t *out_bytes,
                              uint32_t *out_n_r4_gathered,
                              uint32_t *out_unique_blk8_read) {
    if (out_buf) *out_buf = NULL;
    if (out_bytes) *out_bytes = 0u;
    if (out_n_r4_gathered) *out_n_r4_gathered = 0u;
    if (out_unique_blk8_read) *out_unique_blk8_read = 0u;
    if (!ks || qsa_idx >= ks->n_qsa_layers) return -1;

    const uint32_t slot_idx = qsa_idx & 1u;
    pthread_mutex_lock(&ks->mu);
    while (ks->slots[slot_idx].inflight) {
        pthread_cond_wait(&ks->cv_done, &ks->mu);
    }
    kvs_stage_slot_t *sl = &ks->slots[slot_idx];
    if (sl->last_rc != 0 || sl->loaded_qsa_idx != (int32_t)qsa_idx) {
        pthread_mutex_unlock(&ks->mu);
        return -1;
    }
    if (out_buf) *out_buf = sl->buf;
    if (out_bytes) *out_bytes = sl->valid_bytes;
    if (out_n_r4_gathered) *out_n_r4_gathered = sl->n_r4_gathered;
    if (out_unique_blk8_read) *out_unique_blk8_read = sl->unique_blk8_read;
    pthread_mutex_unlock(&ks->mu);
    return 0;
}

uint64_t q4_kv_streamer_trim(q4_kv_streamer_t *ks, bool release_all_slots) {
    if (!ks) return 0ULL;
    uint64_t reclaimed = 0ULL;
    pthread_mutex_lock(&ks->mu);
    while (ks->job_active) {
        pthread_cond_wait(&ks->cv_done, &ks->mu);
    }
    for (uint32_t s = 0u; s < Q4_KV_STREAMER_STAGE_SLOTS; s++) {
        kvs_stage_slot_t *sl = &ks->slots[s];
        if (!release_all_slots && s == 0u && sl->loaded_qsa_idx >= 0) {
            /* Moderate trim: keep slot 0 warm if loaded, release slot 1 + blk_scratch */
            if (sl->blk_scratch) {
                reclaimed += sl->blk_scratch_cap;
                free(sl->blk_scratch);
                sl->blk_scratch = NULL;
                sl->blk_scratch_cap = 0u;
            }
            continue;
        }
        if (sl->loaded_qsa_idx >= 0 && (uint32_t)sl->loaded_qsa_idx < ks->n_qsa_layers) {
            bitset_clear_layer(ks->resident_bits, ks->bitset_words_per_layer,
                               (uint32_t)sl->loaded_qsa_idx);
        }
        if (sl->buf) {
            reclaimed += sl->cap_bytes;
            free(sl->buf);
            sl->buf = NULL;
            sl->cap_bytes = 0u;
        }
        if (sl->blk_scratch) {
            reclaimed += sl->blk_scratch_cap;
            free(sl->blk_scratch);
            sl->blk_scratch = NULL;
            sl->blk_scratch_cap = 0u;
        }
        sl->loaded_qsa_idx   = -1;
        sl->n_r4_gathered    = 0u;
        sl->unique_blk8_read = 0u;
        sl->valid_bytes      = 0u;
    }
    if (ks->fd >= 0) {
        (void)q4_fadvise_dontneed(ks->fd, 0, 0);
    }
    ks->stat_trims++;
    ks->stat_trim_reclaimed += reclaimed;
    pthread_mutex_unlock(&ks->mu);
    return reclaimed;
}

void q4_kv_streamer_get_stats(const q4_kv_streamer_t *ks, q4_kv_streamer_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ks) return;
    q4_kv_streamer_t *m = (q4_kv_streamer_t *)ks;
    pthread_mutex_lock(&m->mu);
    out->n_qsa_layers          = m->n_qsa_layers;
    out->stage_slots           = Q4_KV_STREAMER_STAGE_SLOTS;
    out->block_tokens          = Q4_KV_STREAMER_BLOCK_TOKENS;
    out->blocks_per_layer      = m->blocks_per_layer;
    out->block_disk_bytes      = m->blk8_disk_bytes;
    out->metadata_bitset_bytes = m->meta_bytes;
    out->naive_cell_meta_bytes = (uint64_t)m->n_qsa_layers * (uint64_t)m->max_ctx * 16ULL;

    uint64_t live_stage = 0ULL;
    for (uint32_t s = 0u; s < Q4_KV_STREAMER_STAGE_SLOTS; s++) {
        live_stage += (uint64_t)m->slots[s].cap_bytes + (uint64_t)m->slots[s].blk_scratch_cap;
    }
    /* Report active staging footprint vs equivalent full 10-layer Full-Attn resident KV */
    uint64_t per_layer_full = (uint64_t)m->max_ctx * (uint64_t)m->tok_bytes;
    out->staging_ram_bytes      = live_stage ? live_stage
                                : ((uint64_t)Q4_KV_STREAMER_STAGE_SLOTS * (uint64_t)m->stage_cap_tokens * (uint64_t)m->tok_bytes);
    out->full_10layer_ram_bytes = (uint64_t)m->n_qsa_layers * per_layer_full;
    out->async_prefetches       = m->stat_prefetches;
    out->sparse_gathers         = m->stat_gathers;
    out->blocks_written         = m->stat_blocks_written;
    out->blocks_read            = m->stat_blocks_read;
    out->disk_bytes_read        = m->stat_disk_bytes_read;
    out->disk_bytes_written     = m->stat_disk_bytes_written;
    out->trims_performed        = m->stat_trims;
    out->trim_bytes_reclaimed   = m->stat_trim_reclaimed;
    out->o_direct_bounce_active = m->o_direct_active;
    out->unlinked_on_open       = m->unlinked_on_open;
    pthread_mutex_unlock(&m->mu);
}
