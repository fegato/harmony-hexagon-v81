/*
 * engram_ufs.c - 0-RAM O_DIRECT multi-threaded UFS reader aligned to include/q4_format.h
 *
 * Reads:
 *   1. Qwen4 20.48B Engram/PLE table (engram_*.q4e, canonical 4,096 B q4_engram_header_t):
 *      supports BF16 (256 B/row), FP16, F32, Q8_0 (136 B/row), IQ4_NL (72 B/row),
 *      Q4_0 (72 B/row), HVX_Q8_G64 (132 B/row), and HVX_FP8_E4M3 (128 B/row + global_scale).
 *   2. Qwen4 token_embd.weight inside .q4rm (970 MiB BF16, 4,096 B exact row!).
 *
 * Exact 64-bit Qwen4 PLE n-gram hashing (QWEN4_MATH_SPEC.md §4.1-4.2):
 *   - mult[3] = { 23703573157769ULL, 20109073645365ULL, 8052911324071ULL }
 *   - 16 consecutive primes >= 10,000,000 (10000019 .. 10000339), sum = 160,003,086
 *   - EOS_ple = 248044 (<|endoftext|>) resets older context; 248046 (<|im_end|>) does NOT!
 *   - Pure 64-bit unsigned integer arithmetic (never cast via float!).
 *
 * Uses O_RDONLY | O_DIRECT with tiny per-worker 4KB-aligned scratch buffers
 * (zero Linux page-cache bloat; VmRSS for 41 GB Engram stays ~0 MB!).
 */
#define _GNU_SOURCE
#include "q4_runtime.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

static const uint64_t kDefaultPleMult[3] = {
    Q4_PLE_MULT_0, Q4_PLE_MULT_1, Q4_PLE_MULT_2
};

static const uint64_t kDefaultPleVocab[Q4_PLE_TOTAL_HEADS] = {
    10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
    10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
    10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
    10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
};

static const int8_t kIQ4NLValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

void q4_engram_default_params(uint64_t out_mult[3],
                              uint64_t out_vocab[Q4_PLE_TOTAL_HEADS],
                              uint64_t out_offsets[Q4_PLE_TOTAL_HEADS]) {
    if (out_mult) memcpy(out_mult, kDefaultPleMult, sizeof(kDefaultPleMult));
    uint64_t acc = 0;
    for (uint32_t i = 0; i < Q4_PLE_TOTAL_HEADS; i++) {
        if (out_vocab)   out_vocab[i]   = kDefaultPleVocab[i];
        if (out_offsets) out_offsets[i] = acc;
        acc += kDefaultPleVocab[i];
    }
}

static inline float fp16_to_fp32_scalar(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float fp8_e4m3_to_fp32_scalar(uint8_t b) {
    /* OCP FP8 E4M3FN: bias=7, 0x7F/0xFF = NaN -> map NaN to 0 */
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    float v;
    if (e == 0) {
        v = ldexpf((float)m, -9); /* subnormal: m * 2^-3 * 2^-6 */
    } else if (e == 15 && m == 7) {
        v = 0.0f;
    } else {
        v = ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
    }
    return s ? -v : v;
}

static void dequant_row_to_fp32(const uint8_t *src, uint32_t qtype,
                                uint32_t dim, float global_scale, float *dst) {
    switch (qtype) {
        case Q4_QT_BF16:
            q4_bf16_to_fp32((const uint16_t *)src, dst, dim);
            break;
        case Q4_QT_F16: {
            const uint16_t *h = (const uint16_t *)src;
            for (uint32_t i = 0; i < dim; i++) dst[i] = fp16_to_fp32_scalar(h[i]);
            break;
        }
        case Q4_QT_F32:
            memcpy(dst, src, dim * sizeof(float));
            break;
        case Q4_QT_Q8_0: {
            uint32_t nb = dim / 32u;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + b * 34u;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = fp16_to_fp32_scalar(dh);
                const int8_t *qs = (const int8_t *)(blk + 2);
                float *out = dst + b * 32u;
                for (int j = 0; j < 32; j++) out[j] = d * (float)qs[j];
            }
            break;
        }
        case Q4_QT_Q4_0: {
            uint32_t nb = dim / 32u;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + b * 18u;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = fp16_to_fp32_scalar(dh);
                const uint8_t *qs = blk + 2;
                float *out = dst + b * 32u;
                for (int j = 0; j < 16; j++) {
                    out[j]      = d * (float)((int)(qs[j] & 0x0Fu) - 8);
                    out[j + 16] = d * (float)((int)(qs[j] >> 4) - 8);
                }
            }
            break;
        }
        case Q4_QT_IQ4_NL: {
            uint32_t nb = dim / 32u;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + b * 18u;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = fp16_to_fp32_scalar(dh);
                const uint8_t *qs = blk + 2;
                float *out = dst + b * 32u;
                for (int j = 0; j < 16; j++) {
                    out[j]      = d * (float)kIQ4NLValues[qs[j] & 0x0Fu];
                    out[j + 16] = d * (float)kIQ4NLValues[qs[j] >> 4];
                }
            }
            break;
        }
        case Q4_QT_HVX_Q8_G64: {
            /* Per-row AoS: nb * (2B fp16 d + 64B i8) = 66B/grp (or 2*nb scales + 64*nb q8) */
            uint32_t nb = dim / 64u;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + b * 66u;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = fp16_to_fp32_scalar(dh);
                const int8_t *qs = (const int8_t *)(blk + 2);
                float *out = dst + b * 64u;
                for (int j = 0; j < 64; j++) out[j] = d * (float)qs[j];
            }
            break;
        }
        case Q4_QT_HVX_FP8_E4M3: {
            float gs = (global_scale > 0.0f) ? global_scale : 1.0f;
            for (uint32_t i = 0; i < dim; i++) dst[i] = fp8_e4m3_to_fp32_scalar(src[i]) * gs;
            break;
        }
        default:
            memset(dst, 0, dim * sizeof(float));
            break;
    }
}

static bool verify_odirect_page(const char *path, int od_fd) {
    struct stat st;
    if (fstat(od_fd, &st) != 0 || st.st_size < 4096) return true;
    off_t off = (off_t)(((uint64_t)(st.st_size / 2)) & ~4095ULL);
    int bfd = open(path, O_RDONLY);
    if (bfd < 0) return true;
    void *obuf = NULL;
    uint8_t bbuf[4096];
    bool ok = true;
    if (posix_memalign(&obuf, 4096, 4096) == 0 && obuf) {
        ssize_t r1 = pread(od_fd, obuf, 4096, off);
        ssize_t r2 = pread(bfd, bbuf, 4096, off);
        if (r1 != 4096 || r2 != 4096 || memcmp(obuf, bbuf, 4096) != 0) ok = false;
        free(obuf);
    }
#if defined(POSIX_FADV_DONTNEED)
    (void)posix_fadvise(bfd, off, 4096, POSIX_FADV_DONTNEED);
#endif
    close(bfd);
    return ok;
}

static int open_odirect(const char *path, bool *out_odirect) {
    *out_odirect = false;
#if O_DIRECT != 0
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        if (verify_odirect_page(path, fd)) {
            *out_odirect = true;
            return fd;
        }
        fprintf(stderr, "[engram_ufs] WARNING: O_DIRECT 4 KiB self-test mismatch on '%s'; falling back to buffered+DONTNEED\n", path);
        close(fd);
        fd = open(path, O_RDONLY);
        if (fd >= 0) {
#if defined(POSIX_FADV_RANDOM)
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
            return fd;
        }
        return -1;
    }
    if (errno == EINVAL || errno == EPERM || errno == ENOTSUP) {
        fd = open(path, O_RDONLY);
        if (fd >= 0) {
#if defined(POSIX_FADV_RANDOM)
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
            return fd;
        }
    }
    return -1;
#else
    return open(path, O_RDONLY);
#endif
}

int q4_engram_verify_odirect_file(const char *path) {
    if (!path || !path[0]) return -1;
#if O_DIRECT != 0
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        bool ok = verify_odirect_page(path, fd);
        close(fd);
        return ok ? 1 : -1;
    }
    if (errno == EINVAL || errno == EPERM || errno == ENOTSUP) {
        fd = open(path, O_RDONLY);
        if (fd >= 0) {
            close(fd);
            return 0;
        }
    }
    return -1;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    close(fd);
    return 0;
#endif
}

static ssize_t pread_aligned(int fd, bool o_direct,
                             uint64_t byte_off, uint32_t byte_len,
                             uint8_t *scratch, size_t scratch_cap,
                             const uint8_t **out_slice,
                             uint64_t *out_ufs_bytes) {
    if (byte_len == 0u || byte_off > UINT64_MAX - (uint64_t)byte_len ||
        byte_off > UINT64_MAX - 8191ULL) return -1;
    uint64_t a_off  = byte_off & ~4095ULL;
    size_t   in_off = (size_t)(byte_off - a_off);
    size_t   a_len  = (in_off + byte_len + 4095u) & ~4095u;
    if (a_len > scratch_cap) return -1;

    ssize_t got = pread(fd, scratch, a_len, (off_t)a_off);
    if (got < 0 || (size_t)got < in_off + byte_len) return -1;
#if defined(POSIX_FADV_DONTNEED)
    if (!o_direct) {
        (void)posix_fadvise(fd, (off_t)a_off, (off_t)a_len, POSIX_FADV_DONTNEED);
    }
#endif
    *out_slice = scratch + in_off;
    if (out_ufs_bytes) *out_ufs_bytes += (uint64_t)got;
    return (ssize_t)byte_len;
}

#define Q4_ENG_MAX_JOBS 8
#define Q4_ENG_LRU_NONE 0xFFFFFFFFu

typedef struct eng_lru_entry {
    uint64_t row_id;
    uint32_t lru_prev;
    uint32_t lru_next;
    uint32_t hash_next;
    uint8_t  valid;
    uint8_t  pad[3];
} eng_lru_entry_t;

typedef struct eng_job {
    bool            active;
    bool            done;
    int             err;
    bool            use_cache;      /* true iff reading main Engram table w/ LRU enabled */
    uint64_t       *row_ids;        /* normalized input row IDs [n_rows] */
    size_t         *unique_indices; /* canonical output indices to fetch [n_unique] */
    size_t         *dup_src;        /* SIZE_MAX if unique, else canonical first idx [n_rows] */
    size_t          n_rows;
    size_t          n_unique;
    _Atomic size_t  next_idx;
    _Atomic size_t  completed;
    float          *out_fp32;
    uint8_t        *out_raw;
    int             fd;
    bool            o_direct;
    uint64_t        data_offset;
    uint64_t        num_rows_max;
    uint32_t        qtype;
    uint32_t        dim;
    uint32_t        row_bytes;
    uint32_t        row_stride;
    float           global_scale;
    size_t          img_pad_save_tok; /* #260: SIZE_MAX or token idx with (248056,248056,248056) */
} eng_job_t;

struct q4_engram_ctx {
    int                fd;
    bool               o_direct;
    q4_engram_header_t hdr;

    /* Optional attached token_embd.weight inside .q4rm (0-RAM O_DIRECT) */
    int                embd_fd;
    bool               embd_o_direct;
    uint64_t           embd_offset;
    uint32_t           embd_vocab;
    uint32_t           embd_dim;
    uint32_t           embd_qtype;
    uint32_t           embd_row_bytes;
    uint32_t           embd_row_stride;
    pthread_mutex_t    embd_mu;
    uint8_t           *embd_scratch;
    size_t             embd_scratch_size;

    /* #260: 1-entry cache for repeated (<|image_pad|>=248056)^3 interior PLE lookup (j>=2) */
    bool               img_pad_rids_valid;
    uint64_t           img_pad_rids[Q4_PLE_TOTAL_HEADS];
    bool               img_pad_val_valid;
    float              img_pad_val[Q4_PLE_TOTAL_DIM];

    /* Optional bounded raw-row LRU cache (--engram-cache-mb, default 0 = strict 0-RAM!) */
    pthread_mutex_t    cache_mu;
    eng_lru_entry_t   *lru_entries;
    uint8_t           *lru_data;
    uint32_t          *lru_buckets;
    uint32_t           lru_bucket_mask;
    uint32_t           lru_cap;
    uint32_t           lru_used;
    uint32_t           lru_head;
    uint32_t           lru_tail;
    uint32_t           lru_row_bytes;
    size_t             lru_alloc_bytes;

    int                num_threads;
    pthread_t          threads[Q4_MAX_IO_THREADS];
    uint8_t           *scratch[Q4_MAX_IO_THREADS];
    size_t             scratch_size;
    pthread_mutex_t    mu;
    pthread_cond_t     cv_work;
    pthread_cond_t     cv_done;
    bool               stop;

    eng_job_t          jobs[Q4_ENG_MAX_JOBS];
    uint32_t           job_cursor;

    _Atomic uint64_t   stat_lookups;
    _Atomic uint64_t   stat_rows;
    _Atomic uint64_t   stat_ufs_bytes;
    _Atomic uint64_t   stat_wait_ns;
    _Atomic uint64_t   stat_dedup_saved;
    _Atomic uint64_t   stat_cache_hits;
    _Atomic uint64_t   stat_cache_misses;
};

static inline uint64_t eng_hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline void eng_lru_unlink(q4_engram_ctx_t *ctx, uint32_t id) {
    eng_lru_entry_t *e = &ctx->lru_entries[id];
    if (e->lru_prev != Q4_ENG_LRU_NONE) ctx->lru_entries[e->lru_prev].lru_next = e->lru_next;
    else ctx->lru_head = e->lru_next;
    if (e->lru_next != Q4_ENG_LRU_NONE) ctx->lru_entries[e->lru_next].lru_prev = e->lru_prev;
    else ctx->lru_tail = e->lru_prev;
    e->lru_prev = e->lru_next = Q4_ENG_LRU_NONE;
}

static inline void eng_lru_push_front(q4_engram_ctx_t *ctx, uint32_t id) {
    eng_lru_entry_t *e = &ctx->lru_entries[id];
    e->lru_prev = Q4_ENG_LRU_NONE;
    e->lru_next = ctx->lru_head;
    if (ctx->lru_head != Q4_ENG_LRU_NONE) ctx->lru_entries[ctx->lru_head].lru_prev = id;
    else ctx->lru_tail = id;
    ctx->lru_head = id;
}

static inline void eng_lru_hash_remove(q4_engram_ctx_t *ctx, uint32_t id) {
    uint32_t b = (uint32_t)(eng_hash_u64(ctx->lru_entries[id].row_id) & ctx->lru_bucket_mask);
    uint32_t *pp = &ctx->lru_buckets[b];
    while (*pp != Q4_ENG_LRU_NONE) {
        if (*pp == id) {
            *pp = ctx->lru_entries[id].hash_next;
            ctx->lru_entries[id].hash_next = Q4_ENG_LRU_NONE;
            return;
        }
        pp = &ctx->lru_entries[*pp].hash_next;
    }
}

static bool eng_lru_get(q4_engram_ctx_t *ctx, uint64_t row_id, uint8_t *dst_raw, uint32_t row_bytes) {
    pthread_mutex_lock(&ctx->cache_mu);
    if (ctx->lru_cap == 0 || row_bytes != ctx->lru_row_bytes) {
        pthread_mutex_unlock(&ctx->cache_mu);
        return false;
    }
    uint32_t b = (uint32_t)(eng_hash_u64(row_id) & ctx->lru_bucket_mask);
    uint32_t cur = ctx->lru_buckets[b];
    while (cur != Q4_ENG_LRU_NONE) {
        if (ctx->lru_entries[cur].valid && ctx->lru_entries[cur].row_id == row_id) {
            memcpy(dst_raw, ctx->lru_data + (size_t)cur * row_bytes, row_bytes);
            if (cur != ctx->lru_head) {
                eng_lru_unlink(ctx, cur);
                eng_lru_push_front(ctx, cur);
            }
            pthread_mutex_unlock(&ctx->cache_mu);
            return true;
        }
        cur = ctx->lru_entries[cur].hash_next;
    }
    pthread_mutex_unlock(&ctx->cache_mu);
    return false;
}

static void eng_lru_put(q4_engram_ctx_t *ctx, uint64_t row_id, const uint8_t *src_raw, uint32_t row_bytes) {
    pthread_mutex_lock(&ctx->cache_mu);
    if (ctx->lru_cap == 0 || row_bytes != ctx->lru_row_bytes) {
        pthread_mutex_unlock(&ctx->cache_mu);
        return;
    }
    uint32_t b = (uint32_t)(eng_hash_u64(row_id) & ctx->lru_bucket_mask);
    uint32_t cur = ctx->lru_buckets[b];
    while (cur != Q4_ENG_LRU_NONE) {
        if (ctx->lru_entries[cur].valid && ctx->lru_entries[cur].row_id == row_id) {
            if (cur != ctx->lru_head) {
                eng_lru_unlink(ctx, cur);
                eng_lru_push_front(ctx, cur);
            }
            pthread_mutex_unlock(&ctx->cache_mu);
            return;
        }
        cur = ctx->lru_entries[cur].hash_next;
    }
    uint32_t slot;
    if (ctx->lru_used < ctx->lru_cap) {
        slot = ctx->lru_used++;
    } else {
        slot = ctx->lru_tail;
        eng_lru_unlink(ctx, slot);
        eng_lru_hash_remove(ctx, slot);
    }
    eng_lru_entry_t *e = &ctx->lru_entries[slot];
    e->row_id    = row_id;
    e->valid     = 1;
    e->hash_next = ctx->lru_buckets[b];
    ctx->lru_buckets[b] = slot;
    memcpy(ctx->lru_data + (size_t)slot * row_bytes, src_raw, row_bytes);
    eng_lru_push_front(ctx, slot);
    pthread_mutex_unlock(&ctx->cache_mu);
}

typedef struct eng_worker_arg {
    q4_engram_ctx_t *ctx;
    int tid;
} eng_worker_arg_t;

static void *engram_worker_main(void *p) {
    eng_worker_arg_t *wa = (eng_worker_arg_t *)p;
    q4_engram_ctx_t *ctx = wa->ctx;
    uint8_t *scratch = ctx->scratch[wa->tid];
    size_t scap = ctx->scratch_size;
    free(wa);

    for (;;) {
        eng_job_t *job = NULL;
        pthread_mutex_lock(&ctx->mu);
        for (;;) {
            for (int i = 0; i < Q4_ENG_MAX_JOBS; i++) {
                eng_job_t *j = &ctx->jobs[i];
                if (j->active && !j->done &&
                    atomic_load_explicit(&j->next_idx, memory_order_relaxed) < j->n_unique) {
                    job = j;
                    break;
                }
            }
            if (job || ctx->stop) break;
            pthread_cond_wait(&ctx->cv_work, &ctx->mu);
        }
        pthread_mutex_unlock(&ctx->mu);
        if (!job && ctx->stop) break;
        if (!job) continue;

        for (;;) {
            size_t uidx = atomic_fetch_add_explicit(&job->next_idx, 1, memory_order_relaxed);
            if (uidx >= job->n_unique) break;

            size_t idx = job->unique_indices ? job->unique_indices[uidx] : uidx;
            uint64_t row = job->row_ids[idx];
            const uint8_t *slice = NULL;
            uint64_t rb = 0;
            bool ok = false;

            if (job->use_cache && eng_lru_get(ctx, row, scratch, job->row_bytes)) {
                slice = scratch;
                ok = true;
                atomic_fetch_add_explicit(&ctx->stat_cache_hits, 1u, memory_order_relaxed);
            } else {
                if (job->use_cache) {
                    atomic_fetch_add_explicit(&ctx->stat_cache_misses, 1u, memory_order_relaxed);
                }
                uint64_t off = job->data_offset + row * (uint64_t)job->row_stride;
                ssize_t r = pread_aligned(job->fd, job->o_direct, off, job->row_bytes,
                                          scratch, scap, &slice, &rb);
                if (r >= 0) {
                    ok = true;
                    if (job->use_cache) eng_lru_put(ctx, row, slice, job->row_bytes);
                }
            }

            if (!ok) {
                job->err = -1;
                if (job->out_fp32) memset(job->out_fp32 + idx * job->dim, 0, job->dim * sizeof(float));
                if (job->out_raw)  memset(job->out_raw + idx * job->row_bytes, 0, job->row_bytes);
            } else {
                if (job->out_raw) memcpy(job->out_raw + idx * job->row_bytes, slice, job->row_bytes);
                if (job->out_fp32) {
                    dequant_row_to_fp32(slice, job->qtype, job->dim,
                                        job->global_scale, job->out_fp32 + idx * job->dim);
                }
            }
            if (rb > 0) atomic_fetch_add_explicit(&ctx->stat_ufs_bytes, rb, memory_order_relaxed);
            atomic_fetch_add_explicit(&ctx->stat_rows, 1u, memory_order_relaxed);

            size_t done_cnt = atomic_fetch_add_explicit(&job->completed, 1, memory_order_release) + 1;
            if (done_cnt == job->n_unique) {
                pthread_mutex_lock(&ctx->mu);
                job->done = true;
                pthread_cond_broadcast(&ctx->cv_done);
                pthread_mutex_unlock(&ctx->mu);
            }
        }
    }
    return NULL;
}

static void fill_missing_ple_defaults(q4_engram_header_t *h) {
    if (h->eos_token_id == 0)   h->eos_token_id   = Q4_TOK_ENDOFTEXT;
    if (h->image_token_id == 0) h->image_token_id = Q4_TOK_IMAGE_PAD;
    if (h->max_ngram == 0)      h->max_ngram      = Q4_PLE_MAX_NGRAM;
    if (h->heads_per_ngram == 0) h->heads_per_ngram = Q4_PLE_HEADS_PER_NGRAM;
    if (h->multipliers[0] == 0 && h->multipliers[1] == 0 && h->multipliers[2] == 0) {
        h->multipliers[0] = Q4_PLE_MULT_0;
        h->multipliers[1] = Q4_PLE_MULT_1;
        h->multipliers[2] = Q4_PLE_MULT_2;
    }
    if (h->head_vocab[0] == 0) {
        uint64_t dummy_m[3];
        q4_engram_default_params(dummy_m, h->head_vocab, h->head_offsets);
        if (h->n_rows_active > 0 && h->n_rows_active < Q4_PLE_ROWS_ACTIVE) {
            /* Small synthetic test table: split evenly across 16 heads */
            uint64_t per = h->n_rows_active / Q4_PLE_TOTAL_HEADS;
            if (per == 0) per = 1;
            for (uint32_t i = 0; i < Q4_PLE_TOTAL_HEADS; i++) {
                h->head_vocab[i]   = per;
                h->head_offsets[i] = (uint64_t)i * per;
            }
        }
    }
}

q4_engram_ctx_t *q4_engram_open(const char *engram_path, int num_threads) {
    if (num_threads < 1) num_threads = 4;
    if (num_threads > (int)Q4_MAX_IO_THREADS) num_threads = (int)Q4_MAX_IO_THREADS;

    q4_engram_ctx_t *ctx = (q4_engram_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->fd = -1;
    ctx->embd_fd = -1;
    ctx->num_threads = num_threads;
    ctx->scratch_size = 16384u; /* >= 4KB BF16 token_embd row + 4KB straddle headroom */

    if (engram_path && engram_path[0]) {
        ctx->fd = open_odirect(engram_path, &ctx->o_direct);
        if (ctx->fd < 0) { free(ctx); return NULL; }

        void *hbuf = NULL;
        if (posix_memalign(&hbuf, 4096, 4096) != 0) {
            close(ctx->fd); free(ctx); return NULL;
        }
        ssize_t r = pread(ctx->fd, hbuf, 4096, 0);
        if (r != 4096) {
            free(hbuf); close(ctx->fd); free(ctx); return NULL;
        }
        memcpy(&ctx->hdr, hbuf, sizeof(ctx->hdr));
        free(hbuf);

        if (ctx->hdr.magic != Q4_MAGIC_ENGRAM ||
            ctx->hdr.version != Q4_FORMAT_VERSION ||
            ctx->hdr.header_bytes != sizeof(q4_engram_header_t) ||
            ctx->hdr.row_dim == 0 ||
            ctx->hdr.row_bytes == 0 ||
            (ctx->hdr.data_offset & 4095ULL) != 0) {
            close(ctx->fd); free(ctx); return NULL;
        }
        fill_missing_ple_defaults(&ctx->hdr);
        size_t need = ((size_t)ctx->hdr.row_bytes + 8191u) & ~4095u;
        if (need > ctx->scratch_size) ctx->scratch_size = need;
    } else {
        fill_missing_ple_defaults(&ctx->hdr);
    }

    pthread_mutex_init(&ctx->mu, NULL);
    pthread_mutex_init(&ctx->cache_mu, NULL);
    pthread_mutex_init(&ctx->embd_mu, NULL);
    ctx->lru_head = Q4_ENG_LRU_NONE;
    ctx->lru_tail = Q4_ENG_LRU_NONE;
    pthread_cond_init(&ctx->cv_work, NULL);
    pthread_cond_init(&ctx->cv_done, NULL);

    for (int t = 0; t < num_threads; t++) {
        void *sb = NULL;
        if (posix_memalign(&sb, 4096, ctx->scratch_size) != 0) {
            ctx->num_threads = t;
            q4_engram_close(ctx);
            return NULL;
        }
        ctx->scratch[t] = (uint8_t *)sb;
    }

    for (int t = 0; t < num_threads; t++) {
        eng_worker_arg_t *wa = (eng_worker_arg_t *)malloc(sizeof(*wa));
        if (!wa) { ctx->num_threads = t; q4_engram_close(ctx); return NULL; }
        wa->ctx = ctx; wa->tid = t;
        if (pthread_create(&ctx->threads[t], NULL, engram_worker_main, wa) != 0) {
            free(wa); ctx->num_threads = t; q4_engram_close(ctx); return NULL;
        }
    }
    return ctx;
}

int q4_engram_set_cache_mb(q4_engram_ctx_t *ctx, uint32_t cache_mb) {
    if (!ctx) return -1;
    pthread_mutex_lock(&ctx->cache_mu);
    free(ctx->lru_entries); ctx->lru_entries = NULL;
    free(ctx->lru_data);    ctx->lru_data    = NULL;
    free(ctx->lru_buckets); ctx->lru_buckets = NULL;
    ctx->lru_cap = ctx->lru_used = ctx->lru_bucket_mask = ctx->lru_row_bytes = 0;
    ctx->lru_alloc_bytes = 0;
    ctx->lru_head = ctx->lru_tail = Q4_ENG_LRU_NONE;

    if (cache_mb == 0 || ctx->fd < 0 || ctx->hdr.row_bytes == 0) {
        pthread_mutex_unlock(&ctx->cache_mu);
        return 0;
    }
    uint32_t rb = ctx->hdr.row_bytes;
    uint64_t budget = (uint64_t)cache_mb * 1024ULL * 1024ULL;
    uint64_t per_slot = (uint64_t)rb + sizeof(eng_lru_entry_t) + 8ULL;
    uint64_t cap64 = budget / per_slot;
    if (cap64 < 64ULL) cap64 = 64ULL;
    if (cap64 > (1ULL << 26)) cap64 = (1ULL << 26);
    uint32_t cap = (uint32_t)cap64;

    uint32_t nb = 128u;
    while (nb < cap && nb < (1u << 26)) nb <<= 1;
    size_t ent_b = (size_t)cap * sizeof(eng_lru_entry_t);
    size_t dat_b = (size_t)cap * (size_t)rb;
    size_t bkt_b = (size_t)nb * sizeof(uint32_t);
    /* Shrink cap if rounding nb pushed slightly past requested budget */
    while (cap > 64u && (uint64_t)ent_b + dat_b + bkt_b > budget) {
        uint64_t rem = (budget > bkt_b) ? (budget - bkt_b) : 0ULL;
        uint32_t nc = (uint32_t)(rem / ((uint64_t)rb + sizeof(eng_lru_entry_t)));
        if (nc >= cap) nc = cap - 1u;
        cap = (nc < 64u) ? 64u : nc;
        ent_b = (size_t)cap * sizeof(eng_lru_entry_t);
        dat_b = (size_t)cap * (size_t)rb;
        break;
    }

    eng_lru_entry_t *ent = (eng_lru_entry_t *)calloc(cap, sizeof(eng_lru_entry_t));
    uint8_t         *dat = (uint8_t *)malloc(dat_b);
    uint32_t        *bkt = (uint32_t *)malloc(bkt_b);
    if (!ent || !dat || !bkt) {
        free(ent); free(dat); free(bkt);
        pthread_mutex_unlock(&ctx->cache_mu);
        return -1;
    }
    for (uint32_t i = 0; i < nb; i++) bkt[i] = Q4_ENG_LRU_NONE;
    for (uint32_t i = 0; i < cap; i++) {
        ent[i].lru_prev = ent[i].lru_next = ent[i].hash_next = Q4_ENG_LRU_NONE;
    }
    ctx->lru_entries     = ent;
    ctx->lru_data        = dat;
    ctx->lru_buckets     = bkt;
    ctx->lru_bucket_mask = nb - 1u;
    ctx->lru_cap         = cap;
    ctx->lru_row_bytes   = rb;
    ctx->lru_alloc_bytes = ent_b + dat_b + bkt_b;
    pthread_mutex_unlock(&ctx->cache_mu);
    return 0;
}

int q4_engram_attach_token_embd(q4_engram_ctx_t *ctx,
                                const char *path,
                                uint64_t data_offset,
                                uint32_t vocab_size,
                                uint32_t embd_dim,
                                uint32_t qtype,
                                uint32_t row_bytes,
                                uint32_t row_stride) {
    if (!ctx || !path || embd_dim == 0 || row_bytes == 0) return -1;
    if (ctx->embd_fd >= 0) { close(ctx->embd_fd); ctx->embd_fd = -1; }
    ctx->embd_fd = open_odirect(path, &ctx->embd_o_direct);
    if (ctx->embd_fd < 0) return -1;
    ctx->embd_offset     = data_offset;
    ctx->embd_vocab      = vocab_size;
    ctx->embd_dim        = embd_dim;
    ctx->embd_qtype      = qtype;
    ctx->embd_row_bytes  = row_bytes;
    ctx->embd_row_stride = (row_stride >= row_bytes) ? row_stride : row_bytes;
    /* Pre-allocate 1 reusable 4KB-aligned scratch page for n_tok==1 decode/draft (0 per-tok malloc!) */
    size_t need = ((size_t)row_bytes + 8191u) & ~4095u;
    pthread_mutex_lock(&ctx->embd_mu);
    if (need > ctx->embd_scratch_size) {
        void *sb = NULL;
        if (posix_memalign(&sb, 4096, need) == 0 && sb) {
            free(ctx->embd_scratch);
            ctx->embd_scratch = (uint8_t *)sb;
            ctx->embd_scratch_size = need;
        }
    }
    pthread_mutex_unlock(&ctx->embd_mu);
    return 0;
}

void q4_engram_close(q4_engram_ctx_t *ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->mu);
    ctx->stop = true;
    pthread_cond_broadcast(&ctx->cv_work);
    pthread_mutex_unlock(&ctx->mu);
    for (int t = 0; t < ctx->num_threads; t++) {
        if (ctx->threads[t]) pthread_join(ctx->threads[t], NULL);
        free(ctx->scratch[t]);
    }
    for (int i = 0; i < Q4_ENG_MAX_JOBS; i++) {
        free(ctx->jobs[i].row_ids);
        free(ctx->jobs[i].unique_indices);
        free(ctx->jobs[i].dup_src);
    }
    free(ctx->lru_entries);
    free(ctx->lru_data);
    free(ctx->lru_buckets);
    free(ctx->embd_scratch);
    pthread_mutex_destroy(&ctx->embd_mu);
    pthread_mutex_destroy(&ctx->cache_mu);
    pthread_mutex_destroy(&ctx->mu);
    pthread_cond_destroy(&ctx->cv_work);
    pthread_cond_destroy(&ctx->cv_done);
    if (ctx->fd >= 0) close(ctx->fd);
    if (ctx->embd_fd >= 0) close(ctx->embd_fd);
    free(ctx);
}

const q4_engram_header_t *q4_engram_header(const q4_engram_ctx_t *ctx) {
    return (ctx && ctx->fd >= 0) ? &ctx->hdr : NULL;
}

void q4_engram_set_hash_params(q4_engram_ctx_t *ctx,
                               const uint64_t mult[3],
                               const uint64_t vocab[Q4_PLE_TOTAL_HEADS],
                               const uint64_t offsets[Q4_PLE_TOTAL_HEADS],
                               uint32_t eos_token_id) {
    if (!ctx) return;
    if (mult) {
        ctx->hdr.multipliers[0] = mult[0];
        ctx->hdr.multipliers[1] = mult[1];
        ctx->hdr.multipliers[2] = mult[2];
    }
    if (vocab)   memcpy(ctx->hdr.head_vocab, vocab, sizeof(ctx->hdr.head_vocab));
    if (offsets) memcpy(ctx->hdr.head_offsets, offsets, sizeof(ctx->hdr.head_offsets));
    if (eos_token_id != 0) ctx->hdr.eos_token_id = eos_token_id;
}

/*
 * Exact Qwen4-35B-A3B Layer-1 Engram/PLE 64-bit hash (QWEN4_MATH_SPEC.md §4.2).
 * Only eos_id (248044, <|endoftext|>) resets older n-gram context; 248046 does NOT!
 * Products <= 248319 * 2.37e13 ~ 5.89e18 < 2^63 - 1 (zero overflow).
 */
void q4_engram_hash_token(const q4_engram_ctx_t *ctx,
                          int32_t t_m2, int32_t t_m1, int32_t t_0,
                          uint64_t out_rows[Q4_PLE_TOTAL_HEADS]) {
    uint64_t eos = (ctx && ctx->hdr.eos_token_id) ? (uint64_t)ctx->hdr.eos_token_id
                                                  : (uint64_t)Q4_TOK_ENDOFTEXT;
    uint64_t h0 = (t_0  >= 0) ? (uint64_t)t_0  : eos;
    uint64_t h1 = (t_m1 >= 0) ? (uint64_t)t_m1 : eos;
    uint64_t h2 = (t_m2 >= 0) ? (uint64_t)t_m2 : eos;

    uint64_t sh0 = h0;
    uint64_t sh1 = (h1 == eos) ? eos : h1;
    uint64_t sh2 = (h1 == eos || h2 == eos) ? eos : h2;

    const uint64_t m0 = ctx ? ctx->hdr.multipliers[0] : Q4_PLE_MULT_0;
    const uint64_t m1 = ctx ? ctx->hdr.multipliers[1] : Q4_PLE_MULT_1;
    const uint64_t m2 = ctx ? ctx->hdr.multipliers[2] : Q4_PLE_MULT_2;

    uint64_t mix2 = (sh0 * m0) ^ (sh1 * m1);
    uint64_t mix3 = mix2 ^ (sh2 * m2);

    uint64_t def_off = 0;
    for (uint32_t hh = 0; hh < Q4_PLE_HEADS_PER_NGRAM; hh++) {
        uint64_t vb = (ctx && ctx->hdr.head_vocab[hh] > 0) ? ctx->hdr.head_vocab[hh] : kDefaultPleVocab[hh];
        uint64_t ob = ctx ? ctx->hdr.head_offsets[hh] : def_off;
        def_off += kDefaultPleVocab[hh];
        out_rows[hh] = (mix2 % vb) + ob;
    }
    for (uint32_t hh = 0; hh < Q4_PLE_HEADS_PER_NGRAM; hh++) {
        uint32_t idx = Q4_PLE_HEADS_PER_NGRAM + hh;
        uint64_t vt = (ctx && ctx->hdr.head_vocab[idx] > 0) ? ctx->hdr.head_vocab[idx] : kDefaultPleVocab[idx];
        uint64_t ot = ctx ? ctx->hdr.head_offsets[idx] : def_off;
        def_off += kDefaultPleVocab[idx];
        out_rows[idx] = (mix3 % vt) + ot;
    }
}

static int submit_rows_job(q4_engram_ctx_t *ctx,
                           int fd, bool o_direct,
                           uint64_t data_offset, uint64_t num_rows_max,
                           uint32_t qtype, uint32_t dim,
                           uint32_t row_bytes, uint32_t row_stride,
                           float global_scale,
                           uint64_t *owned_row_ids, size_t n_rows,
                           float *out_fp32, uint8_t *out_raw) {
    if (!ctx || fd < 0 || n_rows == 0 || (!out_fp32 && !out_raw)) {
        free(owned_row_ids);
        return -1;
    }

    /* Normalize row indices & run zero-persistent-RAM batch duplicate dedup (#72/#83):
     * every duplicate row ID inside a batch/prefill chunk is pread at most 1x, then
     * scatter-copied byte-identically inside q4_engram_wait(). */
    for (size_t i = 0; i < n_rows; i++) {
        if (num_rows_max > 0 && owned_row_ids[i] >= num_rows_max) {
            owned_row_ids[i] %= num_rows_max;
        }
    }
    size_t *unique_indices = NULL;
    size_t *dup_src        = NULL;
    size_t  n_unique       = n_rows;
    if (n_rows > 1) {
        size_t ht_cap = 16u;
        while (ht_cap < n_rows * 2u) ht_cap <<= 1;
        size_t ht_mask = ht_cap - 1u;
        size_t *ht = (size_t *)malloc(ht_cap * sizeof(size_t));
        size_t *ui = (size_t *)malloc(n_rows * sizeof(size_t));
        size_t *ds = (size_t *)malloc(n_rows * sizeof(size_t));
        if (ht && ui && ds) {
            for (size_t k = 0; k < ht_cap; k++) ht[k] = SIZE_MAX;
            size_t nu = 0;
            for (size_t i = 0; i < n_rows; i++) {
                uint64_t r = owned_row_ids[i];
                size_t p = (size_t)eng_hash_u64(r) & ht_mask;
                size_t found = SIZE_MAX;
                while (ht[p] != SIZE_MAX) {
                    if (owned_row_ids[ht[p]] == r) { found = ht[p]; break; }
                    p = (p + 1u) & ht_mask;
                }
                if (found != SIZE_MAX) {
                    ds[i] = found;
                } else {
                    ht[p] = i;
                    ds[i] = SIZE_MAX;
                    ui[nu++] = i;
                }
            }
            if (nu < n_rows) {
                unique_indices = ui;
                dup_src        = ds;
                n_unique       = nu;
                atomic_fetch_add_explicit(&ctx->stat_dedup_saved, (uint64_t)(n_rows - nu),
                                          memory_order_relaxed);
            } else {
                free(ui);
                free(ds);
            }
        } else {
            free(ui);
            free(ds);
        }
        free(ht);
    }

    bool use_cache = (fd == ctx->fd && ctx->fd >= 0);
    if (use_cache) {
        pthread_mutex_lock(&ctx->cache_mu);
        use_cache = (ctx->lru_cap > 0 && row_bytes == ctx->lru_row_bytes);
        pthread_mutex_unlock(&ctx->cache_mu);
    }

    pthread_mutex_lock(&ctx->mu);
    int slot = -1;
    for (int k = 0; k < Q4_ENG_MAX_JOBS; k++) {
        int c = (int)((ctx->job_cursor + (uint32_t)k) % Q4_ENG_MAX_JOBS);
        if (!ctx->jobs[c].active) { slot = c; break; }
    }
    if (slot < 0) {
        pthread_mutex_unlock(&ctx->mu);
        free(owned_row_ids);
        free(unique_indices);
        free(dup_src);
        return -1;
    }
    ctx->job_cursor = (uint32_t)((slot + 1) % Q4_ENG_MAX_JOBS);

    eng_job_t *j = &ctx->jobs[slot];
    j->active         = true;
    j->done           = false;
    j->err            = 0;
    j->use_cache      = use_cache;
    j->row_ids        = owned_row_ids;
    j->unique_indices = unique_indices;
    j->dup_src        = dup_src;
    j->n_rows         = n_rows;
    j->n_unique       = n_unique;
    atomic_store_explicit(&j->next_idx, 0, memory_order_relaxed);
    atomic_store_explicit(&j->completed, 0, memory_order_relaxed);
    j->out_fp32     = out_fp32;
    j->out_raw      = out_raw;
    j->fd           = fd;
    j->o_direct     = o_direct;
    j->data_offset  = data_offset;
    j->num_rows_max = num_rows_max;
    j->qtype        = qtype;
    j->dim          = dim;
    j->row_bytes    = row_bytes;
    j->row_stride   = row_stride;
    j->global_scale = global_scale;

    pthread_cond_broadcast(&ctx->cv_work);
    pthread_mutex_unlock(&ctx->mu);
    return slot;
}

int q4_engram_prefetch_async(q4_engram_ctx_t *ctx,
                             const int32_t *hist_tokens,
                             size_t hist_len,
                             size_t start_idx,
                             size_t n_tok,
                             float *out_fp32,
                             uint8_t *out_raw) {
    if (!ctx || ctx->fd < 0 || !hist_tokens || n_tok == 0) return -1;
    size_t n_rows = n_tok * Q4_PLE_TOTAL_HEADS;
    uint64_t *rids = (uint64_t *)malloc(n_rows * sizeof(uint64_t));
    if (!rids) return -1;

    size_t first_img3 = SIZE_MAX;
    size_t n_img3 = 0u;
    for (size_t i = 0; i < n_tok; i++) {
        size_t pos = start_idx + i;
        int32_t t0  = (pos < hist_len) ? hist_tokens[pos] : -1;
        int32_t tm1 = (pos >= 1 && pos - 1 < hist_len) ? hist_tokens[pos - 1] : -1;
        int32_t tm2 = (pos >= 2 && pos - 2 < hist_len) ? hist_tokens[pos - 2] : -1;
        /* #260: QWEN4_VISION_SPEC.md Section 5.3 - hash 248056 directly (NOT zeroed!),
         * and cache repeated (248056,248056,248056) interior lookups for j>=2. */
        if (t0 == (int32_t)Q4_VIS_TOK_IMAGE_PAD &&
            tm1 == (int32_t)Q4_VIS_TOK_IMAGE_PAD &&
            tm2 == (int32_t)Q4_VIS_TOK_IMAGE_PAD) {
            if (!ctx->img_pad_rids_valid) {
                q4_engram_hash_token(ctx, tm2, tm1, t0, ctx->img_pad_rids);
                ctx->img_pad_rids_valid = true;
            }
            memcpy(rids + i * Q4_PLE_TOTAL_HEADS, ctx->img_pad_rids, sizeof(ctx->img_pad_rids));
            if (first_img3 == SIZE_MAX) first_img3 = i;
            n_img3++;
        } else {
            q4_engram_hash_token(ctx, tm2, tm1, t0, rids + i * Q4_PLE_TOTAL_HEADS);
        }
    }
    atomic_fetch_add_explicit(&ctx->stat_lookups, n_tok, memory_order_relaxed);
    if (n_img3 == n_tok && ctx->img_pad_val_valid && out_fp32 && !out_raw) {
        free(rids);
        for (size_t i = 0; i < n_tok; i++) {
            memcpy(out_fp32 + i * Q4_PLE_TOTAL_DIM, ctx->img_pad_val, sizeof(ctx->img_pad_val));
        }
        pthread_mutex_lock(&ctx->mu);
        int slot = -1;
        for (int s = 0; s < Q4_ENG_MAX_JOBS; s++) {
            if (!ctx->jobs[s].active) { slot = s; break; }
        }
        if (slot >= 0) {
            eng_job_t *j = &ctx->jobs[slot];
            memset(j, 0, sizeof(*j));
            j->active = true; j->done = true; j->err = 0;
            j->img_pad_save_tok = SIZE_MAX;
        }
        pthread_mutex_unlock(&ctx->mu);
        return slot;
    }
    uint64_t max_r = ctx->hdr.n_rows_padded ? ctx->hdr.n_rows_padded : ctx->hdr.n_rows_active;
    int slot = submit_rows_job(ctx, ctx->fd, ctx->o_direct,
                               ctx->hdr.data_offset, max_r,
                               ctx->hdr.qtype, ctx->hdr.row_dim,
                               ctx->hdr.row_bytes, ctx->hdr.row_bytes,
                               ctx->hdr.global_scale,
                               rids, n_rows, out_fp32, out_raw);
    if (slot >= 0) {
        pthread_mutex_lock(&ctx->mu);
        ctx->jobs[slot].img_pad_save_tok = (!ctx->img_pad_val_valid && out_fp32 && !out_raw) ? first_img3 : SIZE_MAX;
        pthread_mutex_unlock(&ctx->mu);
    }
    return slot;
}

int q4_engram_wait(q4_engram_ctx_t *ctx, int job_id) {
    if (!ctx || job_id < 0 || job_id >= Q4_ENG_MAX_JOBS) return -1;
    uint64_t t0 = q4_now_ns();
    pthread_mutex_lock(&ctx->mu);
    eng_job_t *j = &ctx->jobs[job_id];
    if (!j->active) { pthread_mutex_unlock(&ctx->mu); return -1; }
    while (!j->done) pthread_cond_wait(&ctx->cv_done, &ctx->mu);
    int err = j->err;
    if (j->dup_src) {
        /* Scatter-copy deduplicated duplicate rows byte-identically from canonical slot */
        for (size_t i = 0; i < j->n_rows; i++) {
            size_t src = j->dup_src[i];
            if (src != SIZE_MAX) {
                if (j->out_raw) {
                    memcpy(j->out_raw + i * j->row_bytes,
                           j->out_raw + src * j->row_bytes, j->row_bytes);
                }
                if (j->out_fp32) {
                    memcpy(j->out_fp32 + i * j->dim,
                           j->out_fp32 + src * j->dim, (size_t)j->dim * sizeof(float));
                }
            }
        }
    }
    if (err == 0 && j->out_fp32 && !ctx->img_pad_val_valid &&
        j->img_pad_save_tok != SIZE_MAX &&
        (j->img_pad_save_tok + 1u) * Q4_PLE_TOTAL_HEADS <= j->n_rows &&
        j->dim * Q4_PLE_TOTAL_HEADS == Q4_PLE_TOTAL_DIM) {
        memcpy(ctx->img_pad_val,
               j->out_fp32 + j->img_pad_save_tok * Q4_PLE_TOTAL_DIM,
               sizeof(ctx->img_pad_val));
        ctx->img_pad_val_valid = true;
    }
    j->img_pad_save_tok = SIZE_MAX;
    free(j->row_ids);
    free(j->unique_indices);
    free(j->dup_src);
    j->row_ids        = NULL;
    j->unique_indices = NULL;
    j->dup_src        = NULL;
    j->active = false;
    j->done = false;
    pthread_mutex_unlock(&ctx->mu);
    atomic_fetch_add_explicit(&ctx->stat_wait_ns, q4_now_ns() - t0, memory_order_relaxed);
    return err;
}

int q4_engram_read_rows_sync(q4_engram_ctx_t *ctx,
                             const uint64_t *row_ids,
                             size_t n_rows,
                             float *out_fp32,
                             uint8_t *out_raw) {
    if (!ctx || ctx->fd < 0 || !row_ids || n_rows == 0) return -1;
    uint64_t *cp = (uint64_t *)malloc(n_rows * sizeof(uint64_t));
    if (!cp) return -1;
    memcpy(cp, row_ids, n_rows * sizeof(uint64_t));
    uint64_t max_r = ctx->hdr.n_rows_padded ? ctx->hdr.n_rows_padded : ctx->hdr.n_rows_active;
    int jid = submit_rows_job(ctx, ctx->fd, ctx->o_direct,
                              ctx->hdr.data_offset, max_r,
                              ctx->hdr.qtype, ctx->hdr.row_dim,
                              ctx->hdr.row_bytes, ctx->hdr.row_bytes,
                              ctx->hdr.global_scale,
                              cp, n_rows, out_fp32, out_raw);
    if (jid < 0) return -1;
    return q4_engram_wait(ctx, jid);
}

int q4_engram_read_token_embd(q4_engram_ctx_t *ctx,
                              const int32_t *token_ids,
                              size_t n_tok,
                              float *out_fp32,
                              uint8_t *out_raw) {
    if (!ctx || ctx->embd_fd < 0 || !token_ids || n_tok == 0) return -1;
    if (n_tok == 1) {
        uint64_t t0 = q4_now_ns();
        uint64_t tid = (token_ids[0] >= 0 && (uint32_t)token_ids[0] < ctx->embd_vocab)
                       ? (uint64_t)token_ids[0] : 0ULL;
        uint64_t off = ctx->embd_offset + tid * (uint64_t)ctx->embd_row_stride;
        size_t need = ((size_t)ctx->embd_row_bytes + 8191u) & ~4095u;
        pthread_mutex_lock(&ctx->embd_mu);
        uint8_t *sb = ctx->embd_scratch;
        size_t sb_sz = ctx->embd_scratch_size;
        bool owned_sb = false;
        if (!sb || sb_sz < need) {
            void *tmp = NULL;
            if (posix_memalign(&tmp, 4096, need) != 0 || !tmp) {
                pthread_mutex_unlock(&ctx->embd_mu);
                return -1;
            }
            sb = (uint8_t *)tmp;
            sb_sz = need;
            owned_sb = true;
        }
        const uint8_t *slice = NULL;
        uint64_t rb = 0;
        ssize_t r = pread_aligned(ctx->embd_fd, ctx->embd_o_direct, off,
                                  ctx->embd_row_bytes, sb, sb_sz, &slice, &rb);
        if (r >= 0) {
            if (out_raw) memcpy(out_raw, slice, ctx->embd_row_bytes);
            if (out_fp32) dequant_row_to_fp32(slice, ctx->embd_qtype, ctx->embd_dim, 1.0f, out_fp32);
            atomic_fetch_add_explicit(&ctx->stat_ufs_bytes, rb, memory_order_relaxed);
            atomic_fetch_add_explicit(&ctx->stat_rows, 1, memory_order_relaxed);
        }
        if (owned_sb) free(sb);
        pthread_mutex_unlock(&ctx->embd_mu);
        atomic_fetch_add_explicit(&ctx->stat_wait_ns, q4_now_ns() - t0, memory_order_relaxed);
        return (r >= 0) ? 0 : -1;
    }

    uint64_t *rids = (uint64_t *)malloc(n_tok * sizeof(uint64_t));
    if (!rids) return -1;
    for (size_t i = 0; i < n_tok; i++) {
        rids[i] = (token_ids[i] >= 0 && (uint32_t)token_ids[i] < ctx->embd_vocab)
                  ? (uint64_t)token_ids[i] : 0ULL;
    }
    int jid = submit_rows_job(ctx, ctx->embd_fd, ctx->embd_o_direct,
                              ctx->embd_offset, ctx->embd_vocab,
                              ctx->embd_qtype, ctx->embd_dim,
                              ctx->embd_row_bytes, ctx->embd_row_stride,
                              1.0f, rids, n_tok, out_fp32, out_raw);
    if (jid < 0) return -1;
    return q4_engram_wait(ctx, jid);
}

void q4_engram_get_stats(const q4_engram_ctx_t *ctx, q4_engram_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ctx) return;
    out->lookups              = atomic_load_explicit(&ctx->stat_lookups, memory_order_relaxed);
    out->rows_read            = atomic_load_explicit(&ctx->stat_rows, memory_order_relaxed);
    out->ufs_bytes_read       = atomic_load_explicit(&ctx->stat_ufs_bytes, memory_order_relaxed);
    out->total_wait_ns        = atomic_load_explicit(&ctx->stat_wait_ns, memory_order_relaxed);
    out->dedup_saved          = atomic_load_explicit(&ctx->stat_dedup_saved, memory_order_relaxed);
    out->cache_hits           = atomic_load_explicit(&ctx->stat_cache_hits, memory_order_relaxed);
    out->cache_misses         = atomic_load_explicit(&ctx->stat_cache_misses, memory_order_relaxed);
    q4_engram_ctx_t *m = (q4_engram_ctx_t *)ctx;
    pthread_mutex_lock(&m->cache_mu);
    out->cache_entries        = ctx->lru_used;
    out->cache_cap            = ctx->lru_cap;
    out->cache_ram_mb         = (double)ctx->lru_alloc_bytes / (1024.0 * 1024.0);
    pthread_mutex_unlock(&m->cache_mu);
    out->o_direct_active      = ctx->o_direct;
    out->embd_o_direct_active = ctx->embd_o_direct;
    out->qtype                = ctx->hdr.qtype;
    out->num_threads          = (uint32_t)ctx->num_threads;
    out->scratch_ram_mb       = ((double)ctx->num_threads * (double)ctx->scratch_size) / (1024.0 * 1024.0);
}

void q4_engram_reset_turn_stats(q4_engram_ctx_t *ctx) {
    if (!ctx) return;
    atomic_store_explicit(&ctx->stat_wait_ns, 0, memory_order_relaxed);
}
