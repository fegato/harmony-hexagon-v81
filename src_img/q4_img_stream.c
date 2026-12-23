/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_stream.c — 2-Buffer Async O_DIRECT UFS 4.1 Block Streamer
 *
 * Implements ComfyUI-GGUF#489 (8 MiB aligned chunked reads) + sd.cpp#2553
 * (immediate per-segment staging release) so peak host RAM stays <= 1.8 GB
 * even while streaming 20.4B FireRed-Image-Edit-1.1 / Qwen-Image-2512 models
 * across Hexagon v81 dma40 (or v79 pinned T1) ping-pong buffers.
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

typedef enum stream_slot_state_e {
    SLOT_IDLE  = 0,
    SLOT_BUSY  = 1,
    SLOT_READY = 2,
    SLOT_ERR   = 3
} stream_slot_state_t;

typedef struct stream_slot {
    uint8_t            *host_ptr;
    uint64_t            dsp_va;
    int32_t             dmabuf_fd;
    size_t              cap_bytes;
    size_t              valid_bytes;
    uint64_t            file_offset;
    bool                is_va40;
    bool                from_rpc;
    stream_slot_state_t state;
    int                 last_rc;

    /* Pending job parameters */
    const q4_img_file_t *job_file;
    uint64_t             job_off;
    size_t               job_bytes;
} stream_slot_t;

struct q4_img_stream {
    q4_img_fastrpc_t *rpc;
    size_t            default_slot_bytes;
    size_t            chunk_bytes;
    stream_slot_t     slots[2];

    pthread_mutex_t   mu;
    pthread_cond_t    job_cv;
    pthread_cond_t    done_cv;
    pthread_t         worker_th;
    bool              worker_running;
    bool              stop_req;

    /* Stats guarded by mu */
    uint64_t          bytes_read;
    uint64_t          chunks_read;
    uint64_t          async_hits;
    uint64_t          peak_staging_bytes;
    uint64_t          active_staging_bytes;
    bool              odirect_active;
    bool              dma40_active;
};

static size_t align_up_sz(size_t v, size_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

static void slot_free_storage_locked(q4_img_stream_t *st, stream_slot_t *sl) {
    if (!sl->host_ptr) return;
    if (st->active_staging_bytes >= sl->cap_bytes) {
        st->active_staging_bytes -= sl->cap_bytes;
    } else {
        st->active_staging_bytes = 0ULL;
    }
    if (sl->from_rpc && st->rpc) {
        q4_img_fastrpc_free_buf(st->rpc, sl->host_ptr, sl->dmabuf_fd, sl->cap_bytes, sl->is_va40);
    } else {
        free(sl->host_ptr);
    }
    sl->host_ptr    = NULL;
    sl->dsp_va      = 0ULL;
    sl->dmabuf_fd   = -1;
    sl->cap_bytes   = 0u;
    sl->valid_bytes = 0u;
    sl->file_offset = 0ULL;
    sl->is_va40     = false;
    sl->from_rpc    = false;
}

static int slot_ensure_storage_locked(q4_img_stream_t *st, stream_slot_t *sl, size_t need_bytes) {
    size_t target = (need_bytes > st->default_slot_bytes) ? need_bytes : st->default_slot_bytes;
    size_t aligned = align_up_sz(target, Q4_IMG_STREAM_ALIGN_BYTES);
    if (aligned == 0u) aligned = Q4_IMG_STREAM_ALIGN_BYTES;
    if (sl->host_ptr && sl->cap_bytes >= align_up_sz(need_bytes, Q4_IMG_STREAM_ALIGN_BYTES)) {
        return Q4_IMG_OK;
    }

    if (sl->host_ptr) slot_free_storage_locked(st, sl);

    if (st->active_staging_bytes + (uint64_t)aligned > Q4_IMG_STREAM_MAX_RAM_BYTES) {
        return Q4_IMG_ERR_OOM;
    }

    if (st->rpc) {
        void *hp = NULL;
        int32_t fd = -1;
        uint64_t dva = 0ULL;
        bool is_va40 = false;
        int rc = q4_img_fastrpc_alloc_buf(st->rpc, aligned, true, &hp, &fd, &dva, &is_va40);
        if (rc == Q4_IMG_OK && hp) {
            sl->host_ptr  = (uint8_t *)hp;
            sl->dmabuf_fd = fd;
            sl->dsp_va    = dva;
            sl->cap_bytes = aligned;
            sl->is_va40   = is_va40;
            sl->from_rpc  = true;
            if (is_va40) st->dma40_active = true;
            st->active_staging_bytes += (uint64_t)aligned;
            if (st->active_staging_bytes > st->peak_staging_bytes) {
                st->peak_staging_bytes = st->active_staging_bytes;
            }
            return Q4_IMG_OK;
        }
    }

    void *hp = NULL;
    if (posix_memalign(&hp, Q4_IMG_STREAM_ALIGN_BYTES, aligned) != 0 || !hp) {
        return Q4_IMG_ERR_OOM;
    }
    sl->host_ptr  = (uint8_t *)hp;
    sl->dmabuf_fd = -1;
    sl->dsp_va    = 0ULL;
    sl->cap_bytes = aligned;
    sl->is_va40   = false;
    sl->from_rpc  = false;
    st->active_staging_bytes += (uint64_t)aligned;
    if (st->active_staging_bytes > st->peak_staging_bytes) {
        st->peak_staging_bytes = st->active_staging_bytes;
    }
    return Q4_IMG_OK;
}

static int read_chunked_odirect_or_fallback(const q4_img_file_t *file,
                                            uint64_t offset,
                                            uint8_t *dst,
                                            size_t byte_size,
                                            size_t chunk_bytes,
                                            bool *out_used_odirect,
                                            uint64_t *out_chunks) {
    if (out_used_odirect) *out_used_odirect = false;
    if (out_chunks) *out_chunks = 0ULL;
    if (!file || !dst || byte_size == 0u) return Q4_IMG_ERR_ARG;
    if (offset > file->file_size || (uint64_t)byte_size > (file->file_size - offset)) {
        return Q4_IMG_ERR_FORMAT;
    }
    if (chunk_bytes < Q4_IMG_STREAM_ALIGN_BYTES) chunk_bytes = Q4_IMG_STREAM_CHUNK_BYTES;

    const bool can_odirect = file->odirect_ok && file->odirect_fd >= 0 &&
                             ((offset & 4095ULL) == 0ULL) &&
                             (((uintptr_t)dst & 4095u) == 0u);
    const size_t full_aligned = byte_size & ~((size_t)4095u);
    size_t done = 0u;
    uint64_t chunks = 0ULL;
    bool od_ok = can_odirect && (full_aligned > 0u);

    /* Sequential QD1 O_DIRECT pread (with 2 MiB heap bounce on Android 16 VM_PFNMAP EFAULT) */
    if (od_ok) {
        bool use_bounce = false;
        while (done < full_aligned) {
            size_t step = full_aligned - done;
            if (step > chunk_bytes) step = chunk_bytes;
            step &= ~((size_t)4095u);
            if (step == 0u) break;
            ssize_t r = pread(file->odirect_fd, dst + done, step, (off_t)(offset + (uint64_t)done));
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EFAULT) { use_bounce = true; break; }
                /* Transparent fallback on filesystems rejecting O_DIRECT (e.g. tmpfs) */
                od_ok = false;
                break;
            }
            if (r == 0) {
                od_ok = false;
                break;
            }
            done += (size_t)r;
            chunks++;
            if ((done & 4095u) != 0u) { od_ok = false; break; }
        }
        if (use_bounce && done < full_aligned && (done & 4095u) == 0u) {
            const size_t bcap = 4u * 1024u * 1024u;
            void *bmem = NULL;
            if (posix_memalign(&bmem, 4096u, bcap) == 0 && bmem) {
                uint8_t *bounce = (uint8_t *)bmem;
                while (done < full_aligned) {
                    size_t step = full_aligned - done;
                    if (step > bcap) step = bcap;
                    step &= ~((size_t)4095u);
                    if (step == 0u) break;
                    ssize_t r = pread(file->odirect_fd, bounce, step, (off_t)(offset + (uint64_t)done));
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        od_ok = false;
                        break;
                    }
                    if (r == 0) { od_ok = false; break; }
                    memcpy(dst + done, bounce, (size_t)r);
                    done += (size_t)r;
                    chunks++;
                    if ((done & 4095u) != 0u) { od_ok = false; break; }
                }
                free(bmem);
            } else {
                od_ok = false;
            }
        }
    }

    if (od_ok && out_used_odirect) *out_used_odirect = true;

    /* Tail bytes (< 4096 B) or full buffered fallback if O_DIRECT wasn't supported */
    while (done < byte_size) {
        size_t step = byte_size - done;
        if (step > chunk_bytes) step = chunk_bytes;
        ssize_t r = pread(file->fd, dst + done, step, (off_t)(offset + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return Q4_IMG_ERR_IO;
        }
        if (r == 0) return Q4_IMG_ERR_IO;
        done += (size_t)r;
        chunks++;
    }

    if (out_chunks) *out_chunks = chunks;
    return Q4_IMG_OK;
}

static void *stream_worker_fn(void *arg) {
    q4_img_stream_t *st = (q4_img_stream_t *)arg;
    for (;;) {
        pthread_mutex_lock(&st->mu);
        int pick = -1;
        while (!st->stop_req) {
            for (int i = 0; i < 2; i++) {
                if (st->slots[i].state == SLOT_BUSY) {
                    pick = i;
                    break;
                }
            }
            if (pick >= 0) break;
            pthread_cond_wait(&st->job_cv, &st->mu);
        }
        if (st->stop_req && pick < 0) {
            pthread_mutex_unlock(&st->mu);
            break;
        }
        stream_slot_t *sl = &st->slots[pick];
        const q4_img_file_t *file = sl->job_file;
        uint64_t off   = sl->job_off;
        size_t   bytes = sl->job_bytes;
        uint8_t *dst   = sl->host_ptr;
        int32_t  dfd   = sl->dmabuf_fd;
        size_t   chunk = st->chunk_bytes;
        pthread_mutex_unlock(&st->mu);

        bool used_od = false;
        uint64_t nchunks = 0ULL;
        int rc = read_chunked_odirect_or_fallback(file, off, dst, bytes, chunk, &used_od, &nchunks);
        if (rc == Q4_IMG_OK && dfd >= 0) q4_img_fastrpc_sync_dmabuf_write(dfd);

        pthread_mutex_lock(&st->mu);
        sl->last_rc = rc;
        if (rc == Q4_IMG_OK) {
            sl->file_offset = off;
            sl->valid_bytes = bytes;
            sl->state       = SLOT_READY;
            st->bytes_read  += (uint64_t)bytes;
            st->chunks_read += nchunks;
            st->async_hits  += 1ULL;
            if (used_od) st->odirect_active = true;
        } else {
            sl->valid_bytes = 0u;
            sl->state       = SLOT_ERR;
        }
        pthread_cond_broadcast(&st->done_cv);
        pthread_mutex_unlock(&st->mu);
    }
    return NULL;
}

q4_img_stream_t *q4_img_stream_create(q4_img_fastrpc_t *rpc,
                                      size_t slot_bytes,
                                      size_t chunk_bytes) {
    q4_img_stream_t *st = (q4_img_stream_t *)calloc(1u, sizeof(*st));
    if (!st) return NULL;
    st->rpc = rpc;
    st->default_slot_bytes = (slot_bytes >= Q4_IMG_STREAM_ALIGN_BYTES)
                           ? align_up_sz(slot_bytes, Q4_IMG_STREAM_ALIGN_BYTES)
                           : (16u * 1024u * 1024u);
    st->chunk_bytes = (chunk_bytes >= Q4_IMG_STREAM_ALIGN_BYTES)
                    ? align_up_sz(chunk_bytes, Q4_IMG_STREAM_ALIGN_BYTES)
                    : Q4_IMG_STREAM_CHUNK_BYTES;
    st->slots[0].dmabuf_fd = -1;
    st->slots[1].dmabuf_fd = -1;
    pthread_mutex_init(&st->mu, NULL);
    pthread_cond_init(&st->job_cv, NULL);
    pthread_cond_init(&st->done_cv, NULL);

    if (pthread_create(&st->worker_th, NULL, stream_worker_fn, st) == 0) {
        st->worker_running = true;
    }
    return st;
}

void q4_img_stream_destroy(q4_img_stream_t *st) {
    if (!st) return;
    pthread_mutex_lock(&st->mu);
    st->stop_req = true;
    pthread_cond_broadcast(&st->job_cv);
    pthread_mutex_unlock(&st->mu);
    if (st->worker_running) {
        pthread_join(st->worker_th, NULL);
        st->worker_running = false;
    }
    pthread_mutex_lock(&st->mu);
    slot_free_storage_locked(st, &st->slots[0]);
    slot_free_storage_locked(st, &st->slots[1]);
    pthread_mutex_unlock(&st->mu);
    pthread_cond_destroy(&st->done_cv);
    pthread_cond_destroy(&st->job_cv);
    pthread_mutex_destroy(&st->mu);
    free(st);
}

int q4_img_stream_prefetch(q4_img_stream_t *st,
                           const q4_img_file_t *file,
                           uint64_t file_offset,
                           size_t byte_size,
                           int slot_idx) {
    if (!st || !file || byte_size == 0u || (slot_idx != 0 && slot_idx != 1)) {
        return Q4_IMG_ERR_ARG;
    }
    pthread_mutex_lock(&st->mu);
    stream_slot_t *sl = &st->slots[slot_idx];
    while (sl->state == SLOT_BUSY) {
        pthread_cond_wait(&st->done_cv, &st->mu);
    }
    int arc = slot_ensure_storage_locked(st, sl, byte_size);
    if (arc != Q4_IMG_OK) {
        pthread_mutex_unlock(&st->mu);
        return arc;
    }
    if (!st->worker_running) {
        uint8_t *dst = sl->host_ptr;
        int32_t  dfd = sl->dmabuf_fd;
        size_t chunk = st->chunk_bytes;
        pthread_mutex_unlock(&st->mu);
        bool used_od = false;
        uint64_t nchunks = 0ULL;
        int rc = read_chunked_odirect_or_fallback(file, file_offset, dst, byte_size,
                                                  chunk, &used_od, &nchunks);
        if (rc == Q4_IMG_OK && dfd >= 0) q4_img_fastrpc_sync_dmabuf_write(dfd);
        pthread_mutex_lock(&st->mu);
        sl->last_rc     = rc;
        sl->file_offset = file_offset;
        sl->valid_bytes = (rc == Q4_IMG_OK) ? byte_size : 0u;
        sl->state       = (rc == Q4_IMG_OK) ? SLOT_READY : SLOT_ERR;
        if (rc == Q4_IMG_OK) {
            st->bytes_read  += (uint64_t)byte_size;
            st->chunks_read += nchunks;
            if (used_od) st->odirect_active = true;
        }
        pthread_mutex_unlock(&st->mu);
        return rc;
    }
    sl->job_file    = file;
    sl->job_off     = file_offset;
    sl->job_bytes   = byte_size;
    sl->valid_bytes = 0u;
    sl->last_rc     = Q4_IMG_OK;
    sl->state       = SLOT_BUSY;
    pthread_cond_signal(&st->job_cv);
    pthread_mutex_unlock(&st->mu);
    return Q4_IMG_OK;
}

int q4_img_stream_wait(q4_img_stream_t *st,
                       int slot_idx,
                       q4_img_stream_buf_t *out_buf) {
    if (out_buf) memset(out_buf, 0, sizeof(*out_buf));
    if (!st || (slot_idx != 0 && slot_idx != 1) || !out_buf) return Q4_IMG_ERR_ARG;

    pthread_mutex_lock(&st->mu);
    stream_slot_t *sl = &st->slots[slot_idx];
    while (sl->state == SLOT_BUSY) {
        pthread_cond_wait(&st->done_cv, &st->mu);
    }
    int rc = (sl->state == SLOT_READY) ? Q4_IMG_OK : (sl->last_rc != 0 ? sl->last_rc : Q4_IMG_ERR_IO);
    if (rc == Q4_IMG_OK) {
        out_buf->host_ptr    = sl->host_ptr;
        out_buf->dsp_va      = sl->dsp_va;
        out_buf->dmabuf_fd   = sl->dmabuf_fd;
        out_buf->cap_bytes   = sl->cap_bytes;
        out_buf->valid_bytes = sl->valid_bytes;
        out_buf->file_offset = sl->file_offset;
        out_buf->is_va40     = sl->is_va40;
        out_buf->slot_idx    = slot_idx;
    }
    pthread_mutex_unlock(&st->mu);
    return rc;
}

void q4_img_stream_release_slot(q4_img_stream_t *st, int slot_idx) {
    if (!st || (slot_idx != 0 && slot_idx != 1)) return;
    pthread_mutex_lock(&st->mu);
    stream_slot_t *sl = &st->slots[slot_idx];
    while (sl->state == SLOT_BUSY) {
        pthread_cond_wait(&st->done_cv, &st->mu);
    }
    /* sd.cpp#2553: immediate per-segment staging release keeps peak RAM tightly bounded */
    slot_free_storage_locked(st, sl);
    sl->state   = SLOT_IDLE;
    sl->last_rc = Q4_IMG_OK;
    pthread_mutex_unlock(&st->mu);
}

void q4_img_stream_release_all(q4_img_stream_t *st) {
    if (!st) return;
    q4_img_stream_release_slot(st, 0);
    q4_img_stream_release_slot(st, 1);
}

void q4_img_stream_get_stats(const q4_img_stream_t *st, q4_img_stream_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!st) return;
    q4_img_stream_t *mst = (q4_img_stream_t *)st;
    pthread_mutex_lock(&mst->mu);
    out->bytes_read           = mst->bytes_read;
    out->chunks_read          = mst->chunks_read;
    out->async_hits           = mst->async_hits;
    out->peak_staging_bytes   = mst->peak_staging_bytes;
    out->active_staging_bytes = mst->active_staging_bytes;
    out->odirect_active       = mst->odirect_active;
    out->dma40_active         = mst->dma40_active;
    pthread_mutex_unlock(&mst->mu);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
