/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_dit_ming.c — Real 34-Block Ming-Image-0.2-Design S3-DiT Forward Pass
 *
 * Implements the exact upstream MIT inclusionAI/Ming-Image-0.2-Design S3-DiT
 * architecture over FP8_E4M3 + pinned BF16 .q4img packs with v1.5.1 speed wave:
 *   - Global BF16 pin (~47 MiB FP32): t_embedder, all_x_embedder.2-1 (2x2x16=64),
 *     cap_embedder (RMSNorm + Linear 2560->3840), all_final_layer.2-1.
 *   - 2-layer context_refiner (blk=1000..1001, no AdaLN, cached once per image).
 *   - 2-layer noise_refiner   (blk=2000..2001, 4-chunk tanh AdaLN-Zero).
 *   - 30-layer main S3-DiT    (blk=0..29, unified [image || caption] sequence,
 *     Sandwich-RMSNorm + tanh(gate) AdaLN, 3D [32,48,48] theta=256 interleaved
 *     mRoPE, zero-masked SageAttention, 1/16 o_proj prescale, SwiGLU FFN).
 *   - Contiguous 1-span per-block O_DIRECT I/O (~172.8 MiB / block):
 *       * Path A (12 GB+ safe): Dedicated async 2-slab dma40 ping-pong overlaps
 *         block (b+1) O_DIRECT read behind Hexagon v81 q4_img_fastrpc_s3_block(b).
 *       * Path B (16 GB+ auto): lmkd-safe per-block dma40 RAM cache keeping
 *         >= 1.80 GiB MemAvailable free (0 UFS reads on steps 2..12; 100% freed
 *         before Stage 3 WanVAE!).
 *   - Persistent in-place T1 activation buffer across all 30 main S3-DiT layers
 *     (eliminates ~14.9 GB of redundant host<->T1 memcpy across 12 steps).
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"
#include "q4_img_tokcache.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#define MING_DIT_DIM         3840u
#define MING_DIT_MLP_DIM     10240u
#define MING_DIT_HEADS       30u
#define MING_DIT_HEAD_DIM    128u
#define MING_DIT_T_DIM       256u
#define MING_DIT_T_HID       1024u
#define MING_DIT_CAP_DIM     2560u
#define MING_DIT_PATCH_DIM   64u   /* 2x2x16 */
#define MING_DIT_NORM_EPS    1e-5f
#define MING_DIT_FINAL_EPS   1e-6f
#define MING_DIT_ROPE_THETA  256.0f
#define MING_DIT_N_LAYERS    30u
#define MING_DIT_N_REFINER   2u
#define MING_DIT_CACHE_SLOTS (MING_DIT_N_REFINER + MING_DIT_N_LAYERS) /* 32 */
#define MING_DIT_OS_RESERVE  (2000ULL * 1024ULL * 1024ULL) /* 2.00 GiB lmkd floor */

typedef struct ming_blk_indices {
    bool     has_adaln;
    int32_t  cache_id;     /* -1 = never cache (ctx_ref), 0..1 = noise_ref, 2..31 = layers */
    uint32_t attn_norm1;
    uint32_t attn_norm2;
    uint32_t ffn_norm1;
    uint32_t ffn_norm2;
    uint32_t norm_q;
    uint32_t norm_k;
    uint32_t adaln_bias;
    uint32_t adaln_w;
    uint32_t qkv;
    uint32_t to_out;
    uint32_t w1;
    uint32_t w3;
    uint32_t w2;
    uint64_t span_off;     /* 4096B-aligned contiguous block file offset */
    size_t   span_bytes;   /* exact contiguous byte span of all block tensors */
} ming_blk_indices_t;

typedef struct ming_blk_slab {
    void    *host;
    int32_t  fd;
    uint64_t dsp_va;
    size_t   cap;
    bool     is_va40;
    bool     loaded;
} ming_blk_slab_t;

typedef struct ming_ram_slot {
    void  *ptr;
    size_t cap;
    bool   loaded;
} ming_ram_slot_t;

typedef struct ming_blk_io {
    pthread_mutex_t      mu;
    pthread_cond_t       job_cv;
    pthread_cond_t       done_cv;
    pthread_t            th;
    bool                 initialized;
    bool                 running;
    bool                 stop;
    bool                 busy;
    bool                 has_job;
    const q4_img_file_t *job_file;      /* non-NULL => UFS O_DIRECT read */
    const void          *job_ram_src;   /* non-NULL => RAM-cache memcpy -> dma40 ping */
    void                *job_ram_fill;  /* optional RAM-cache mirror on Step 1 UFS read */
    uint64_t             job_off;
    size_t               job_bytes;
    void                *job_dst;
    int32_t              job_dst_fd;
    int                  last_rc;
    uint64_t             bytes_read;
} ming_blk_io_t;

struct q4_img_ming_dit {
    const q4_img_file_t *file;
    q4_img_fastrpc_t    *rpc;

    /* Pinned global BF16 weights converted to FP32 (~47 MB total, freed on close) */
    float *final_adaln_b;  /* [3840] */
    float *final_adaln_w;  /* [3840, 256] */
    float *final_lin_b;    /* [64] */
    float *final_lin_w;    /* [64, 3840] */
    float *x_emb_b;        /* [3840] */
    float *x_emb_w;        /* [3840, 64] */
    float *cap_norm_w;     /* [2560] freed after prepare_caption() (lazy reload if re-called) */
    float *cap_lin_b;      /* [3840] freed after prepare_caption() */
    float *cap_lin_w;      /* [3840, 2560] = 37.5 MiB freed after prepare_caption()! */
    uint32_t cap_norm_w_idx;
    uint32_t cap_lin_b_idx;
    uint32_t cap_lin_w_idx;
    float *t_mlp0_b;       /* [1024] */
    float *t_mlp0_w;       /* [1024, 256] */
    float *t_mlp2_b;       /* [256] */
    float *t_mlp2_w;       /* [256, 1024] */
    /* Optional Ming-Image-0.2-Design-Layer learnable pad tokens (NULL when absent -> 0 B RAM) */
    float *cap_pad_token;  /* [3840] or NULL */
    float *x_pad_token;    /* [3840] or NULL */
    uint32_t layer_count;  /* g_cnt: 1 (default single image) .. Q4_IMG_MING_MAX_LAYERS (8) */

    /* Canonical validated block index tables */
    uint32_t           n_layers; /* 1..MING_DIT_N_LAYERS (30 for full Ming-Image-0.2-Design) */
    ming_blk_indices_t ctx_ref[MING_DIT_N_REFINER];
    ming_blk_indices_t noise_ref[MING_DIT_N_REFINER];
    ming_blk_indices_t layers[MING_DIT_N_LAYERS];

    /* Cached refined caption stream across all denoising steps of one image */
    float   *cap_refined;   /* [n_cap_pad, 3840] */
    uint8_t *cap_mask;      /* [n_cap_pad] */
    uint32_t n_cap_valid;
    uint32_t n_cap_pad;

    /* Optional F=2 clean reference latent for Ming-Image-0.2-Design Image Edit */
    float   *ref_latent_chw; /* [16, ref_h_lat, ref_w_lat] or NULL */
    uint32_t ref_h_lat;
    uint32_t ref_w_lat;

    /* Strictly 2 dma40 ping-pong slabs (384 MiB ION, 2 ext_maps!) +
     * anonymous mmap/MADV_HUGEPAGE host RAM cache (bypasses 4 GiB FastRPC & 32 ext_maps limits!) */
    ming_blk_io_t   io;
    ming_blk_slab_t ping[2];
    ming_ram_slot_t ram_cache[MING_DIT_CACHE_SLOTS];
    int32_t         cache_budget_mb; /* 0: auto lmkd-safe mmap cache, <0: off, >0: explicit MiB cap */
    uint64_t        cache_bytes_used;
    uint32_t        cached_blocks;
    bool            cache_exhausted;

    /* Training-free First-Block Cache (FBCache) + 1st-Order TaylorSeer (#1168 guards) */
    float    fb_thresh;          /* default 0.08f, <= 0.0f disables */
    float   *fb_prev_delta0;     /* [fb_n_img * 3840] */
    float   *fb_cached_res1_29;  /* [fb_n_img * 3840] */
    float   *fb_res1_29_deriv;   /* [fb_n_img * 3840] 1st-order Taylor dR/dstep */
    uint32_t fb_n_img;
    uint32_t fb_last_full_step;
    bool     fb_prev_valid;
    bool     fb_has_deriv;
    uint32_t fb_consec_hits;
    uint32_t fb_hits;

    /* Opt-in Token-Selective Edge & Arabic-Typography-Protected Residual Caching */
    q4_img_tokcache_cfg_t   tokcache_cfg;
    q4_img_tokcache_state_t tokcache_st;
    bool                    tokcache_st_ready;
    q4_img_tokcache_plan_t  tokcache_last_plan;

    /* Persistent 32-bit T1 activation + scratch workspace for fused Hexagon s3_block */
    void    *dsp_t1_buf;
    int32_t  dsp_t1_fd;
    uint64_t dsp_t1_va;
    size_t   dsp_t1_cap;
    bool     dsp_t1_va40;
    bool     dsp_t1_dirty_poison;

    /* Cached 3D mRoPE tables & masks across all denoising steps (eliminates 22x trig/image!) */
    float   *cache_icos;
    float   *cache_isin;
    uint8_t *cache_imask;
    float   *cache_ucos;
    float   *cache_usin;
    uint8_t *cache_umask;
    uint32_t cache_rope_g;
    uint32_t cache_rope_h;
    uint32_t cache_rope_w;
    uint32_t cache_rope_cap_pad;
    uint32_t cache_rope_cap_val;
    bool     cache_rope_has_ref;
    bool     cache_rope_valid;

    /* Snapshot of total & available RAM at create() for <10 GB auto Path-A-strict budgeting (#2020) */
    uint64_t init_mem_total_bytes;
    uint64_t init_mem_avail_bytes;

    /* Per-phase breakdown telemetry */
    double   io_ms;
    double   dsp_ms;
    double   glue_ms;
    uint64_t peak_staging_bytes;
    bool     dma40_active;
};

static size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static void slab_init(ming_blk_slab_t *s) {
    memset(s, 0, sizeof(*s));
    s->fd = -1;
}

static void slab_free(q4_img_ming_dit_t *d, ming_blk_slab_t *s) {
    if (!s || !s->host) return;
    if (d->rpc) {
        q4_img_fastrpc_free_buf(d->rpc, s->host, s->fd, s->cap, s->is_va40);
    } else {
        free(s->host);
    }
    slab_init(s);
}

static int slab_ensure(q4_img_ming_dit_t *d, ming_blk_slab_t *s, size_t need_bytes, bool prefer_va40) {
    const size_t al = align_up_sz(need_bytes, 4096u);
    if (s->host && s->cap >= al) return Q4_IMG_OK;
    if (s->host) slab_free(d, s);
    if (d->rpc) {
        void *hp = NULL;
        int32_t fd = -1;
        uint64_t va = 0ULL;
        bool is40 = false;
        int rc = q4_img_fastrpc_alloc_buf(d->rpc, al, prefer_va40, &hp, &fd, &va, &is40);
        if (rc != Q4_IMG_OK || !hp) return (rc != Q4_IMG_OK) ? rc : Q4_IMG_ERR_OOM;
        s->host    = hp;
        s->fd      = fd;
        s->dsp_va  = va;
        s->cap     = al;
        s->is_va40 = is40;
        if (is40) d->dma40_active = true;
    } else {
        void *hp = NULL;
        if (posix_memalign(&hp, 4096u, al) != 0 || !hp) return Q4_IMG_ERR_OOM;
        s->host    = hp;
        s->fd      = -1;
        s->dsp_va  = 0ULL;
        s->cap     = al;
        s->is_va40 = false;
    }
    return Q4_IMG_OK;
}

static void ram_slot_free(ming_ram_slot_t *rs) {
    if (!rs || !rs->ptr) return;
    (void)munmap(rs->ptr, rs->cap);
    rs->ptr    = NULL;
    rs->cap    = 0u;
    rs->loaded = false;
}

static bool ram_slot_alloc(ming_ram_slot_t *rs, size_t need_bytes) {
    const size_t al = align_up_sz(need_bytes, 4096u);
    if (rs->ptr && rs->cap >= al) return true;
    ram_slot_free(rs);
    void *p = mmap(NULL, al, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || !p) return false;
#if defined(MADV_HUGEPAGE)
    (void)madvise(p, al, MADV_HUGEPAGE);
#endif
    rs->ptr    = p;
    rs->cap    = al;
    rs->loaded = false;
    return true;
}

typedef struct par_memcpy_job {
    uint8_t       *dst;
    const uint8_t *src;
    size_t         len;
} par_memcpy_job_t;

static void par_memcpy_par_worker(void *arg, uint32_t tid, uint32_t nt) {
    const par_memcpy_job_t *j = (const par_memcpy_job_t *)arg;
    const size_t chunk = (j->len / nt) & ~(size_t)4095u;
    const size_t off   = (size_t)tid * chunk;
    const size_t len   = (tid + 1u == nt) ? (j->len - off) : chunk;
    if (len > 0u) memcpy(j->dst + off, j->src + off, len);
}

/* 4-thread parallel memcpy over persistent pool (zero pthread_create churn!) */
static void fast_memcpy_mt(void *dst, const void *src, size_t bytes) {
    if (bytes < (16u * 1024u * 1024u)) {
        memcpy(dst, src, bytes);
        return;
    }
    par_memcpy_job_t job = { (uint8_t *)dst, (const uint8_t *)src, bytes };
    q4_img_parallel_run(4u, par_memcpy_par_worker, &job);
}

static void *ming_io_worker(void *arg) {
    ming_blk_io_t *io = (ming_blk_io_t *)arg;
    for (;;) {
        pthread_mutex_lock(&io->mu);
        while (!io->stop && !io->has_job) {
            pthread_cond_wait(&io->job_cv, &io->mu);
        }
        if (io->stop && !io->has_job) {
            pthread_mutex_unlock(&io->mu);
            break;
        }
        const q4_img_file_t *f      = io->job_file;
        const void          *rsrc   = io->job_ram_src;
        void                *rfil   = io->job_ram_fill;
        const uint64_t       off    = io->job_off;
        const size_t         bytes  = io->job_bytes;
        void                *dst    = io->job_dst;
        const int32_t        dst_fd = io->job_dst_fd;
        io->has_job = false;
        pthread_mutex_unlock(&io->mu);

        int rc = Q4_IMG_OK;
        uint64_t ufs_read = 0ULL;
        if (rsrc) {
            fast_memcpy_mt(dst, rsrc, bytes);
            q4_img_fastrpc_sync_dmabuf_write(dst_fd);
        } else if (rfil) {
            /* Anonymous mmap rfil is NOT VM_PFNMAP -> direct 0-bounce O_DIRECT! */
            rc = q4_img_file_read_direct(f, off, rfil, bytes);
            if (rc == Q4_IMG_OK) {
                ufs_read = (uint64_t)bytes;
                fast_memcpy_mt(dst, rfil, bytes);
                q4_img_fastrpc_sync_dmabuf_write(dst_fd);
            }
        } else {
            rc = q4_img_file_read_direct(f, off, dst, bytes);
            if (rc == Q4_IMG_OK) {
                ufs_read = (uint64_t)bytes;
                q4_img_fastrpc_sync_dmabuf_write(dst_fd);
            }
        }

        pthread_mutex_lock(&io->mu);
        io->last_rc = rc;
        io->bytes_read += ufs_read;
        io->busy = false;
        pthread_cond_broadcast(&io->done_cv);
        pthread_mutex_unlock(&io->mu);
    }
    return NULL;
}

static void ming_io_init(ming_blk_io_t *io) {
    memset(io, 0, sizeof(*io));
    io->job_dst_fd = -1;
    if (pthread_mutex_init(&io->mu, NULL) != 0) return;
    if (pthread_cond_init(&io->job_cv, NULL) != 0) {
        pthread_mutex_destroy(&io->mu);
        return;
    }
    if (pthread_cond_init(&io->done_cv, NULL) != 0) {
        pthread_cond_destroy(&io->job_cv);
        pthread_mutex_destroy(&io->mu);
        return;
    }
    io->initialized = true;
    if (pthread_create(&io->th, NULL, ming_io_worker, io) == 0) {
        io->running = true;
    }
}

static void ming_io_destroy(ming_blk_io_t *io) {
    if (!io || !io->initialized) return;
    if (io->running) {
        pthread_mutex_lock(&io->mu);
        io->stop = true;
        pthread_cond_broadcast(&io->job_cv);
        pthread_mutex_unlock(&io->mu);
        pthread_join(io->th, NULL);
        io->running = false;
    }
    pthread_cond_destroy(&io->done_cv);
    pthread_cond_destroy(&io->job_cv);
    pthread_mutex_destroy(&io->mu);
    io->initialized = false;
}

static int ming_io_wait(ming_blk_io_t *io) {
    if (!io->initialized || !io->running) return io->last_rc;
    pthread_mutex_lock(&io->mu);
    while (io->busy) {
        pthread_cond_wait(&io->done_cv, &io->mu);
    }
    int rc = io->last_rc;
    pthread_mutex_unlock(&io->mu);
    return rc;
}

static int ming_io_start(ming_blk_io_t *io, const q4_img_file_t *f,
                         uint64_t off, size_t bytes, void *dst, int32_t dst_fd,
                         const void *ram_src, void *ram_fill) {
    if (!io->running) {
        int rc = Q4_IMG_OK;
        if (ram_src) {
            memcpy(dst, ram_src, bytes);
            q4_img_fastrpc_sync_dmabuf_write(dst_fd);
        } else if (ram_fill) {
            rc = q4_img_file_read_direct(f, off, ram_fill, bytes);
            if (rc == Q4_IMG_OK) {
                io->bytes_read += (uint64_t)bytes;
                memcpy(dst, ram_fill, bytes);
                q4_img_fastrpc_sync_dmabuf_write(dst_fd);
            }
        } else {
            rc = q4_img_file_read_direct(f, off, dst, bytes);
            if (rc == Q4_IMG_OK) {
                io->bytes_read += (uint64_t)bytes;
                q4_img_fastrpc_sync_dmabuf_write(dst_fd);
            }
        }
        io->last_rc = rc;
        return rc;
    }
    pthread_mutex_lock(&io->mu);
    while (io->busy) {
        pthread_cond_wait(&io->done_cv, &io->mu);
    }
    io->job_file     = f;
    io->job_ram_src  = ram_src;
    io->job_ram_fill = ram_fill;
    io->job_off      = off;
    io->job_bytes    = bytes;
    io->job_dst      = dst;
    io->job_dst_fd   = dst_fd;
    io->last_rc      = Q4_IMG_OK;
    io->has_job      = true;
    io->busy         = true;
    pthread_cond_signal(&io->job_cv);
    pthread_mutex_unlock(&io->mu);
    return Q4_IMG_OK;
}

static int load_bf16_tensor_f32(const q4_img_file_t *f, uint32_t idx,
                                uint32_t d0, uint32_t d1, float **out) {
    *out = NULL;
    if (!f || idx >= f->tensor_count) return Q4_IMG_ERR_FORMAT;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    const size_t n_el = (d1 > 0u) ? ((size_t)d0 * (size_t)d1) : (size_t)d0;
    if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != d0 || td->dims[1] != d1 ||
        td->byte_size != (uint64_t)n_el * sizeof(uint16_t)) {
        return Q4_IMG_ERR_FORMAT;
    }
    uint16_t *tmp = (uint16_t *)malloc(n_el * sizeof(uint16_t));
    float    *dst = (float *)malloc(n_el * sizeof(float));
    if (!tmp || !dst) { free(tmp); free(dst); return Q4_IMG_ERR_OOM; }
    int rc = q4_img_file_read_exact(f, td->file_offset, tmp, n_el * sizeof(uint16_t));
    if (rc != Q4_IMG_OK) { free(tmp); free(dst); return rc; }
    for (size_t i = 0u; i < n_el; i++) dst[i] = q4_img_bf16_to_f32(tmp[i]);
    free(tmp);
    *out = dst;
    return Q4_IMG_OK;
}

static void unpack_bf16_from_slab(const q4_img_file_t *f, const ming_blk_indices_t *bi,
                                  const uint8_t *slab_base, uint32_t idx,
                                  uint32_t n_el, float *dst) {
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    const size_t rel = (size_t)(td->file_offset - bi->span_off);
    const uint16_t *src = (const uint16_t *)(slab_base + rel);
    for (uint32_t i = 0u; i < n_el; i++) dst[i] = q4_img_bf16_to_f32(src[i]);
}

static bool is_qlinear_shape(const q4_img_tensor_desc_t *td, uint32_t rows, uint32_t cols) {
    return (td->dims[0] == rows && td->dims[1] == cols &&
            (td->qtype == (uint16_t)Q4_IMG_QT_FP8_E4M3 ||
             td->qtype == (uint16_t)Q4_QT_BF16 ||
             td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64 ||
             td->qtype == (uint16_t)Q4_QT_HVX_W4_G64));
}

static int bind_ming_block(const q4_img_file_t *f, int16_t blk_id, bool has_adaln,
                           int32_t cache_id, ming_blk_indices_t *out) {
    memset(out, 0, sizeof(*out));
    out->has_adaln = has_adaln;
    out->cache_id  = cache_id;

    uint32_t idx_list[16];
    uint32_t n = 0u;
    uint64_t min_off = UINT64_MAX;
    uint64_t max_end = 0ULL;
    for (uint32_t i = 0u; i < f->tensor_count; i++) {
        if (f->tensors[i].block_id == blk_id) {
            if (n >= 16u) return Q4_IMG_ERR_FORMAT;
            idx_list[n++] = i;
            if (f->tensors[i].file_offset < min_off) min_off = f->tensors[i].file_offset;
            const uint64_t end = f->tensors[i].file_offset + f->tensors[i].byte_size;
            if (end > max_end) max_end = end;
        }
    }
    const uint32_t expected = has_adaln ? 13u : 11u;
    if (n != expected || min_off >= max_end || (min_off & 4095ULL) != 0ULL) {
        return Q4_IMG_ERR_FORMAT;
    }
    const uint64_t span = max_end - min_off;
    if (span > 224ULL * 1024ULL * 1024ULL) return Q4_IMG_ERR_FORMAT;
    out->span_off   = min_off;
    out->span_bytes = (size_t)span;

    /* Canonical sort order from pack_image_q4img.py:
     *   [0..3]  attention_norm1/2, ffn_norm1/2  (BF16 [3840])
     *   [4..5]  norm_q, norm_k                  (BF16 [128])
     *   if has_adaln: [6] adaLN_bias (BF16 [15360]), [7] adaLN_w ([15360,256])
     *   tail 5: [qkv (11520,3840), to_out (3840,3840), w1 (10240,3840),
     *            w3 (10240,3840), w2 (3840,10240)] */
    out->attn_norm1 = idx_list[0];
    out->attn_norm2 = idx_list[1];
    out->ffn_norm1  = idx_list[2];
    out->ffn_norm2  = idx_list[3];
    out->norm_q     = idx_list[4];
    out->norm_k     = idx_list[5];
    uint32_t off = 6u;
    if (has_adaln) {
        out->adaln_bias = idx_list[6];
        out->adaln_w    = idx_list[7];
        off = 8u;
        if (f->tensors[out->adaln_bias].dims[0] != 4u * MING_DIT_DIM ||
            !is_qlinear_shape(&f->tensors[out->adaln_w], 4u * MING_DIT_DIM, MING_DIT_T_DIM)) {
            return Q4_IMG_ERR_FORMAT;
        }
    }
    out->qkv    = idx_list[off + 0u];
    out->to_out = idx_list[off + 1u];
    out->w1     = idx_list[off + 2u];
    out->w3     = idx_list[off + 3u];
    out->w2     = idx_list[off + 4u];

    if (f->tensors[out->attn_norm1].dims[0] != MING_DIT_DIM ||
        f->tensors[out->norm_q].dims[0]     != MING_DIT_HEAD_DIM ||
        !is_qlinear_shape(&f->tensors[out->qkv],    3u * MING_DIT_DIM, MING_DIT_DIM) ||
        !is_qlinear_shape(&f->tensors[out->to_out], MING_DIT_DIM,      MING_DIT_DIM) ||
        !is_qlinear_shape(&f->tensors[out->w1],     MING_DIT_MLP_DIM,  MING_DIT_DIM) ||
        !is_qlinear_shape(&f->tensors[out->w3],     MING_DIT_MLP_DIM,  MING_DIT_DIM) ||
        !is_qlinear_shape(&f->tensors[out->w2],     MING_DIT_DIM,      MING_DIT_MLP_DIM)) {
        return Q4_IMG_ERR_FORMAT;
    }
    return Q4_IMG_OK;
}

static bool is_dit_1d_or_1xD(const q4_img_tensor_desc_t *td, uint32_t dim) {
    if (!td || dim == 0u || td->dims[2] != 0u || td->dims[3] != 0u) return false;
    return (td->dims[0] == dim && td->dims[1] == 0u) ||
           (td->dims[0] == 1u  && td->dims[1] == dim) ||
           (td->dims[0] == dim && td->dims[1] == 1u);
}

static int load_bf16_pad_token_f32(const q4_img_file_t *f, uint32_t idx, uint32_t dim, float **out) {
    *out = NULL;
    if (!f || idx >= f->tensor_count) return Q4_IMG_ERR_FORMAT;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    if (td->qtype != (uint16_t)Q4_QT_BF16 || !is_dit_1d_or_1xD(td, dim) ||
        td->byte_size != (uint64_t)dim * sizeof(uint16_t)) {
        return Q4_IMG_ERR_FORMAT;
    }
    uint16_t *tmp = (uint16_t *)malloc((size_t)dim * sizeof(uint16_t));
    float    *dst = (float *)malloc((size_t)dim * sizeof(float));
    if (!tmp || !dst) { free(tmp); free(dst); return Q4_IMG_ERR_OOM; }
    int rc = q4_img_file_read_exact(f, td->file_offset, tmp, (size_t)dim * sizeof(uint16_t));
    if (rc != Q4_IMG_OK) { free(tmp); free(dst); return rc; }
    for (uint32_t i = 0u; i < dim; i++) dst[i] = q4_img_bf16_to_f32(tmp[i]);
    free(tmp);
    *out = dst;
    return Q4_IMG_OK;
}

typedef struct ming_dit_global_bind {
    uint32_t global_count;
    uint32_t final_adaln_b;
    uint32_t final_lin_b;
    uint32_t x_emb_b;
    uint32_t cap_lin_b;
    uint32_t cap_pad_token; /* UINT32_MAX if absent */
    uint32_t t_mlp0_b;
    uint32_t t_mlp2_b;
    uint32_t x_pad_token;   /* UINT32_MAX if absent */
    uint32_t x_emb_w;
    uint32_t cap_norm_w;
    uint32_t cap_lin_w;
    uint32_t t_mlp0_w;
    uint32_t t_mlp2_w;
    uint32_t final_adaln_w;
    uint32_t final_lin_w;
} ming_dit_global_bind_t;

static int bind_ming_dit_globals(const q4_img_file_t *f, ming_dit_global_bind_t *gb) {
    memset(gb, 0, sizeof(*gb));
    gb->cap_pad_token = UINT32_MAX;
    gb->x_pad_token   = UINT32_MAX;
    if (!f) return Q4_IMG_ERR_FORMAT;

    uint32_t r0[12];
    uint32_t n_r0 = 0u;
    uint32_t rw[12];
    uint32_t n_rw = 0u;
    for (uint32_t i = 0u; i < f->tensor_count; i++) {
        if (f->tensors[i].block_id != -1) continue;
        gb->global_count++;
        if (f->tensors[i].role_id == (uint32_t)Q4_IMG_ROLE_UNKNOWN) {
            if (n_r0 >= 12u) return Q4_IMG_ERR_FORMAT;
            r0[n_r0++] = i;
        } else {
            if (n_rw >= 12u) return Q4_IMG_ERR_FORMAT;
            rw[n_rw++] = i;
        }
    }
    /* Standard Ming-Image-0.2-Design has 6 role=0 biases + 7 weighted globals = 13.
     * Ming-Image-0.2-Design-Layer adds optional cap_pad_token & x_pad_token (role=0) -> 14 or 15. */
    if (n_r0 < 6u || n_r0 > 8u || n_rw != 7u) return Q4_IMG_ERR_FORMAT;

    /* Canonical alphabetical order within role=0 (Q4_IMG_ROLE_UNKNOWN):
     *   all_final_layer.2-1.adaLN_modulation.1.bias [3840]
     *   all_final_layer.2-1.linear.bias             [64]
     *   all_x_embedder.2-1.bias                     [3840]
     *   cap_embedder.1.bias                         [3840]
     *   (optional) cap_pad_token                    [1, 3840] or [3840]
     *   t_embedder.mlp.0.bias                       [1024]
     *   t_embedder.mlp.2.bias                       [256]
     *   (optional) x_pad_token                      [1, 3840] or [3840] */
    gb->final_adaln_b = r0[0];
    gb->final_lin_b   = r0[1];
    gb->x_emb_b       = r0[2];
    gb->cap_lin_b     = r0[3];
    uint32_t k = 4u;
    if (k < n_r0 && is_dit_1d_or_1xD(&f->tensors[r0[k]], MING_DIT_DIM)) {
        gb->cap_pad_token = r0[k++];
    }
    if (k + 2u > n_r0) return Q4_IMG_ERR_FORMAT;
    gb->t_mlp0_b = r0[k++];
    gb->t_mlp2_b = r0[k++];
    if (k < n_r0 && is_dit_1d_or_1xD(&f->tensors[r0[k]], MING_DIT_DIM)) {
        gb->x_pad_token = r0[k++];
    }
    if (k != n_r0) return Q4_IMG_ERR_FORMAT;

    gb->x_emb_w       = rw[0];
    gb->cap_norm_w    = rw[1];
    gb->cap_lin_w     = rw[2];
    gb->t_mlp0_w      = rw[3];
    gb->t_mlp2_w      = rw[4];
    gb->final_adaln_w = rw[5];
    gb->final_lin_w   = rw[6];
    return Q4_IMG_OK;
}

bool q4_img_ming_dit_file_valid(const q4_img_file_t *dit_file) {
    if (!dit_file || dit_file->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_MING_IMAGE_02) return false;
    uint32_t nl = dit_file->hdr.n_single_layers;
    if (nl == 0u) nl = MING_DIT_N_LAYERS;
    if (nl > MING_DIT_N_LAYERS) return false;
    const uint32_t min_tensors = 13u + 2u * 11u + 2u * 13u + nl * 13u; /* 451 for 30L */
    return (dit_file->tensor_count >= min_tensors &&
            dit_file->hdr.hidden_size == MING_DIT_DIM &&
            dit_file->hdr.in_channels == 16u);
}

int q4_img_ming_dit_inspect_layer_pack(const q4_img_file_t *dit_file,
                                       q4_img_ming_dit_layer_info_t *out_info) {
    if (!out_info) return Q4_IMG_ERR_ARG;
    memset(out_info, 0, sizeof(*out_info));
    if (!dit_file || dit_file->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_MING_IMAGE_02) {
        return Q4_IMG_ERR_FORMAT;
    }
    ming_dit_global_bind_t gb;
    int rc = bind_ming_dit_globals(dit_file, &gb);
    if (rc != Q4_IMG_OK) return rc;
    out_info->global_count      = gb.global_count;
    out_info->has_cap_pad_token = (gb.cap_pad_token != UINT32_MAX);
    out_info->has_x_pad_token   = (gb.x_pad_token   != UINT32_MAX);
    return Q4_IMG_OK;
}

int q4_img_ming_dit_create(const q4_img_file_t *dit_file,
                           q4_img_fastrpc_t *rpc,
                           q4_img_ming_dit_t **out_dit) {
    if (out_dit) *out_dit = NULL;
    if (!q4_img_ming_dit_file_valid(dit_file) || !out_dit) return Q4_IMG_ERR_FORMAT;

    q4_img_ming_dit_t *d = (q4_img_ming_dit_t *)calloc(1u, sizeof(*d));
    if (!d) return Q4_IMG_ERR_OOM;
    d->file        = dit_file;
    d->rpc         = rpc;
    d->dsp_t1_fd   = -1;
    d->fb_thresh   = 0.0f;  /* disabled by default (#91); enable explicitly with > 0.0f */
    d->layer_count = 1u;    /* default single image (g_cnt=1) */
    q4_img_tokcache_cfg_default(&d->tokcache_cfg);
    slab_init(&d->ping[0]);
    slab_init(&d->ping[1]);

    /* Bind & validate global blk=-1 tensors (13 standard, or 14..15 with cap_pad_token/x_pad_token) */
    ming_dit_global_bind_t gb;
    int rc = bind_ming_dit_globals(dit_file, &gb);
    if (rc != Q4_IMG_OK) goto fail;

    if ((rc = load_bf16_tensor_f32(dit_file, gb.final_adaln_b, MING_DIT_DIM,       0u,                 &d->final_adaln_b)) != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, gb.final_lin_b,   MING_DIT_PATCH_DIM, 0u,                 &d->final_lin_b))   != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, gb.x_emb_b,       MING_DIT_DIM,       0u,                 &d->x_emb_b))       != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, gb.cap_lin_b,     MING_DIT_DIM,       0u,                 &d->cap_lin_b))     != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, gb.t_mlp0_b,      MING_DIT_T_HID,     0u,                 &d->t_mlp0_b))      != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, gb.t_mlp2_b,      MING_DIT_T_DIM,     0u,                 &d->t_mlp2_b))      != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, gb.x_emb_w,       MING_DIT_DIM,       MING_DIT_PATCH_DIM, &d->x_emb_w))       != Q4_IMG_OK) goto fail;
    d->cap_norm_w_idx = gb.cap_norm_w;
    d->cap_lin_b_idx  = gb.cap_lin_b;
    d->cap_lin_w_idx  = gb.cap_lin_w;
    if ((rc = load_bf16_tensor_f32(dit_file, gb.cap_norm_w,    MING_DIT_CAP_DIM,   0u,                 &d->cap_norm_w))    != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, gb.cap_lin_w,     MING_DIT_DIM,       MING_DIT_CAP_DIM,   &d->cap_lin_w))     != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, gb.t_mlp0_w,      MING_DIT_T_HID,     MING_DIT_T_DIM,     &d->t_mlp0_w))      != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, gb.t_mlp2_w,      MING_DIT_T_DIM,     MING_DIT_T_HID,     &d->t_mlp2_w))      != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, gb.final_adaln_w, MING_DIT_DIM,       MING_DIT_T_DIM,     &d->final_adaln_w)) != Q4_IMG_OK) goto fail;
    if ((rc = load_bf16_tensor_f32(dit_file, gb.final_lin_w,   MING_DIT_PATCH_DIM, MING_DIT_DIM,       &d->final_lin_w))   != Q4_IMG_OK) goto fail;

    if (gb.cap_pad_token != UINT32_MAX) {
        if ((rc = load_bf16_pad_token_f32(dit_file, gb.cap_pad_token, MING_DIT_DIM, &d->cap_pad_token)) != Q4_IMG_OK) goto fail;
    }
    if (gb.x_pad_token != UINT32_MAX) {
        if ((rc = load_bf16_pad_token_f32(dit_file, gb.x_pad_token, MING_DIT_DIM, &d->x_pad_token)) != Q4_IMG_OK) goto fail;
    }

    d->init_mem_total_bytes = q4_img_mem_total_bytes();
    d->init_mem_avail_bytes = q4_img_mem_available_bytes();
    d->n_layers = (dit_file->hdr.n_single_layers > 0u &&
                   dit_file->hdr.n_single_layers <= MING_DIT_N_LAYERS)
                      ? dit_file->hdr.n_single_layers
                      : MING_DIT_N_LAYERS;

    /* Validate refiner + main transformer blocks (4 + d->n_layers, 34 for full 30L pack) */
    for (uint32_t i = 0u; i < MING_DIT_N_REFINER; i++) {
        if ((rc = bind_ming_block(dit_file, (int16_t)(1000 + i), false, -1,             &d->ctx_ref[i]))   != Q4_IMG_OK) goto fail;
        if ((rc = bind_ming_block(dit_file, (int16_t)(2000 + i), true,  (int32_t)i,     &d->noise_ref[i])) != Q4_IMG_OK) goto fail;
    }
    for (uint32_t i = 0u; i < d->n_layers; i++) {
        if ((rc = bind_ming_block(dit_file, (int16_t)i, true, (int32_t)(MING_DIT_N_REFINER + i), &d->layers[i])) != Q4_IMG_OK) goto fail;
    }

    ming_io_init(&d->io);
    *out_dit = d;
    return Q4_IMG_OK;

fail:
    q4_img_ming_dit_destroy(d);
    return rc;
}

void q4_img_ming_dit_set_cache_budget_mb(q4_img_ming_dit_t *d, int32_t budget_mb) {
    if (!d) return;
    d->cache_budget_mb = budget_mb;
}

void q4_img_ming_dit_set_fbcache_thresh(q4_img_ming_dit_t *d, float thresh) {
    if (!d) return;
    d->fb_thresh = (thresh > 0.0f) ? thresh : 0.0f;
}

void q4_img_ming_dit_set_tokcache_cfg(q4_img_ming_dit_t *d,
                                      const struct q4_img_tokcache_cfg *cfg) {
    if (!d) return;
    if (!cfg) {
        q4_img_tokcache_cfg_default(&d->tokcache_cfg);
    } else {
        d->tokcache_cfg = *cfg;
    }
    if (d->tokcache_st_ready) {
        q4_img_tokcache_state_reset(&d->tokcache_st);
    }
    memset(&d->tokcache_last_plan, 0, sizeof(d->tokcache_last_plan));
}

void q4_img_ming_dit_get_tokcache_stats(const q4_img_ming_dit_t *d,
                                        q4_img_tokcache_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!d) return;
    out->hits             = d->tokcache_st_ready ? d->tokcache_st.hits_total : 0u;
    out->tokens_reused    = d->tokcache_st_ready ? d->tokcache_st.tokens_reused_total : 0ULL;
    out->tokens_computed  = d->tokcache_st_ready ? d->tokcache_st.tokens_computed_total : 0ULL;
    out->last_reason      = (uint32_t)d->tokcache_last_plan.reason;
    out->last_n_active    = d->tokcache_last_plan.n_active;
    out->last_n_reuse     = d->tokcache_last_plan.n_reuse;
    out->last_edge_ratio  = d->tokcache_last_plan.edge_ratio;
    out->last_cache_ratio = d->tokcache_last_plan.cache_ratio;
}

bool q4_img_ming_dit_has_layer_pad_tokens(const q4_img_ming_dit_t *d) {
    return (d != NULL && (d->cap_pad_token != NULL || d->x_pad_token != NULL));
}

void q4_img_ming_dit_get_pad_tokens(const q4_img_ming_dit_t *d,
                                    const float **out_cap_pad,
                                    const float **out_x_pad) {
    if (out_cap_pad) *out_cap_pad = d ? d->cap_pad_token : NULL;
    if (out_x_pad)   *out_x_pad   = d ? d->x_pad_token   : NULL;
}

void q4_img_ming_dit_get_caption_state(const q4_img_ming_dit_t *d,
                                       const float **out_cap_refined,
                                       const uint8_t **out_cap_mask,
                                       uint32_t *out_n_valid,
                                       uint32_t *out_n_pad) {
    if (out_cap_refined) *out_cap_refined = d ? d->cap_refined : NULL;
    if (out_cap_mask)    *out_cap_mask    = d ? d->cap_mask    : NULL;
    if (out_n_valid)     *out_n_valid     = d ? d->n_cap_valid : 0u;
    if (out_n_pad)       *out_n_pad       = d ? d->n_cap_pad   : 0u;
}

int q4_img_ming_dit_set_layer_count(q4_img_ming_dit_t *d, uint32_t g_cnt) {
    if (!d) return Q4_IMG_ERR_ARG;
    if (g_cnt == 0u) g_cnt = 1u;
    if (g_cnt > Q4_IMG_MING_MAX_LAYERS) return Q4_IMG_ERR_ARG;
    if (d->layer_count != g_cnt) {
        d->layer_count   = g_cnt;
        d->fb_prev_valid = false;
        d->fb_has_deriv  = false;
        if (d->tokcache_st_ready) q4_img_tokcache_state_reset(&d->tokcache_st);
    }
    return Q4_IMG_OK;
}

uint32_t q4_img_ming_dit_get_layer_count(const q4_img_ming_dit_t *d) {
    return (d && d->layer_count > 0u) ? d->layer_count : 1u;
}

bool q4_img_ming_dit_cap_proj_resident(const q4_img_ming_dit_t *d) {
    return (d != NULL && d->cap_lin_w != NULL);
}

void q4_img_ming_dit_destroy(q4_img_ming_dit_t *d) {
    if (!d) return;
    ming_io_destroy(&d->io);
    for (uint32_t i = 0u; i < MING_DIT_CACHE_SLOTS; i++) ram_slot_free(&d->ram_cache[i]);
    slab_free(d, &d->ping[0]);
    slab_free(d, &d->ping[1]);
    if (d->dsp_t1_buf) {
        q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_buf, d->dsp_t1_fd, d->dsp_t1_cap, d->dsp_t1_va40);
        d->dsp_t1_buf = NULL;
    }
    q4_img_fastrpc_release_scratch(d->rpc);
    free(d->cache_icos); free(d->cache_isin); free(d->cache_imask);
    free(d->cache_ucos); free(d->cache_usin); free(d->cache_umask);
    free(d->fb_prev_delta0);
    free(d->fb_cached_res1_29);
    free(d->fb_res1_29_deriv);
    q4_img_tokcache_state_free(&d->tokcache_st);
    d->tokcache_st_ready = false;
    free(d->final_adaln_b); free(d->final_adaln_w);
    free(d->final_lin_b);   free(d->final_lin_w);
    free(d->x_emb_b);       free(d->x_emb_w);
    free(d->cap_norm_w);    free(d->cap_lin_b); free(d->cap_lin_w);
    free(d->t_mlp0_b);      free(d->t_mlp0_w);
    free(d->t_mlp2_b);      free(d->t_mlp2_w);
    free(d->cap_pad_token); free(d->x_pad_token);
    free(d->cap_refined);   free(d->cap_mask);
    free(d->ref_latent_chw);
    free(d);
}

/* Sinusoidal timestep embedding (cos first, sin second, max_period=10000) -> 2-layer SiLU MLP */
static void compute_timestep_emb(const q4_img_ming_dit_t *d, float sigma, float out_t_emb[MING_DIT_T_DIM]) {
    const float t_in = (1.0f - sigma) * 1000.0f;
    float sin_emb[MING_DIT_T_DIM];
    const uint32_t half = MING_DIT_T_DIM / 2u;
    const double log_mp = log(10000.0);
    for (uint32_t i = 0u; i < half; i++) {
        double freq = exp(-log_mp * (double)i / (double)half);
        double arg  = (double)t_in * freq;
        sin_emb[i]        = (float)cos(arg);
        sin_emb[half + i] = (float)sin(arg);
    }
    float hid[MING_DIT_T_HID];
    q4_img_gemm_f32_mt(sin_emb, d->t_mlp0_w, d->t_mlp0_b, hid, 1u, MING_DIT_T_HID, MING_DIT_T_DIM, MING_DIT_T_HID, false);
    q4_img_silu_inplace(hid, MING_DIT_T_HID);
    q4_img_gemm_f32_mt(hid, d->t_mlp2_w, d->t_mlp2_b, out_t_emb, 1u, MING_DIT_T_DIM, MING_DIT_T_HID, MING_DIT_T_DIM, false);
}

static int build_ming_3d_rope(const float *pos_3, uint32_t n_tok,
                              float **out_cos, float **out_sin) {
    static const uint32_t k_axes[4] = { 32u, 48u, 48u, 0u };
    const size_t half = MING_DIT_HEAD_DIM / 2u;
    float *c = (float *)malloc((size_t)n_tok * half * sizeof(float));
    float *s = (float *)malloc((size_t)n_tok * half * sizeof(float));
    if (!c || !s) { free(c); free(s); return Q4_IMG_ERR_OOM; }
    int rc = q4_img_build_mrope_tables(3u, k_axes, MING_DIT_ROPE_THETA, pos_3, n_tok,
                                       MING_DIT_HEAD_DIM, c, s);
    if (rc != Q4_IMG_OK) { free(c); free(s); return rc; }
    *out_cos = c;
    *out_sin = s;
    return Q4_IMG_OK;
}

static void fill_s3_weight_ref(const q4_img_tensor_desc_t *td,
                               uint64_t base_va,
                               bool is_va40,
                               q4_img_weight_ref_t *out) {
    memset(out, 0, sizeof(*out));
    out->base_va64      = base_va;
    out->n_rows         = td->dims[0];
    out->k_cols         = td->dims[1];
    out->qtype          = td->qtype;
    out->layout_mode    = td->layout_mode;
    out->scale_exp_bias = td->scale_exp_bias;
    out->flags          = td->flags;
    out->fwht_seed      = td->fwht_seed;
    out->is_va40        = is_va40 ? 1u : 0u;
    out->scale_group    = td->plane_off[2];
}

/* Always feed into one of the 2 dma40 ping slabs (ONLY 2 ext_maps, 384 MiB ION!),
 * backed by anonymous mmap/MADV_HUGEPAGE host RAM cache when MemAvailable allows! */
static ming_blk_slab_t *acquire_target_slab(q4_img_ming_dit_t *d,
                                            const ming_blk_indices_t *bi,
                                            int ping_idx,
                                            const void **out_ram_src,
                                            void **out_ram_fill,
                                            int32_t *out_fill_cid) {
    *out_ram_src  = NULL;
    *out_ram_fill = NULL;
    *out_fill_cid = -1;

    ming_blk_slab_t *ps = &d->ping[ping_idx & 1];
    if (slab_ensure(d, ps, bi->span_bytes, true) != Q4_IMG_OK) return NULL;

    if (bi->cache_id >= 0 && bi->cache_id < (int32_t)MING_DIT_CACHE_SLOTS) {
        ming_ram_slot_t *rs = &d->ram_cache[bi->cache_id];
        if (rs->loaded && rs->ptr) {
            *out_ram_src = rs->ptr;
        } else if (d->cache_budget_mb >= 0 && !d->cache_exhausted) {
            /* #2020 live SM8850 receipt: <10 GB physical RAM (or <4.5 GiB avail at init) auto-selects
             * pure O_DIRECT 2-slab Path-A-strict (1.37 GiB sys drop, +0.24% wall, 0-ULP bit-exact)! */
            const bool tight_auto_off = q4_img_should_auto_path_a_strict(d->init_mem_total_bytes,
                                                                         d->init_mem_avail_bytes,
                                                                         d->cache_budget_mb);
            if (!tight_auto_off) {
                const uint64_t slab_al = (uint64_t)align_up_sz(bi->span_bytes, 4096u);
                const uint64_t cap_b   = (d->cache_budget_mb > 0)
                                       ? ((uint64_t)d->cache_budget_mb * 1024ULL * 1024ULL)
                                       : (6400ULL * 1024ULL * 1024ULL);
                const uint64_t avail   = q4_img_mem_available_bytes();
                const bool allow_cache = (d->cache_bytes_used + slab_al <= cap_b) &&
                                         (avail == 0ULL || avail >= MING_DIT_OS_RESERVE + slab_al);
                if (allow_cache) {
                    if (ram_slot_alloc(rs, bi->span_bytes)) {
                        d->cache_bytes_used += (uint64_t)rs->cap;
                        d->cached_blocks++;
                        *out_ram_fill = rs->ptr;
                        *out_fill_cid = bi->cache_id;
                    } else {
                        d->cache_exhausted = true;
                    }
                }
            }
        }
    }
    const uint64_t tot_live = d->cache_bytes_used + d->ping[0].cap + d->ping[1].cap;
    if (tot_live > d->peak_staging_bytes) d->peak_staging_bytes = tot_live;
    return ps;
}

/* CPU-ref execution of one S3-DiT block directly from its already-loaded contiguous slab. */
static int run_ming_s3_block_cpu_from_slab(q4_img_ming_dit_t *d,
                                           const ming_blk_indices_t *bi,
                                           const ming_blk_slab_t *slab,
                                           float *X_io,
                                           uint32_t n_tok,
                                           const float *t_emb,
                                           const float *rope_cos,
                                           const float *rope_sin,
                                           const uint8_t *mask,
                                           uint64_t *io_pcycles) {
    const q4_img_file_t *f = d->file;
    const uint32_t H = MING_DIT_DIM;
    const uint32_t M_mlp = MING_DIT_MLP_DIM;
    const uint8_t *sb = (const uint8_t *)slab->host;

    float an1[MING_DIT_DIM], an2[MING_DIT_DIM], fn1[MING_DIT_DIM], fn2[MING_DIT_DIM];
    float nq[MING_DIT_HEAD_DIM], nk[MING_DIT_HEAD_DIM];
    unpack_bf16_from_slab(f, bi, sb, bi->attn_norm1, H, an1);
    unpack_bf16_from_slab(f, bi, sb, bi->attn_norm2, H, an2);
    unpack_bf16_from_slab(f, bi, sb, bi->ffn_norm1,  H, fn1);
    unpack_bf16_from_slab(f, bi, sb, bi->ffn_norm2,  H, fn2);
    unpack_bf16_from_slab(f, bi, sb, bi->norm_q,     MING_DIT_HEAD_DIM, nq);
    unpack_bf16_from_slab(f, bi, sb, bi->norm_k,     MING_DIT_HEAD_DIM, nk);

    float scale_msa[MING_DIT_DIM], gate_msa[MING_DIT_DIM];
    float scale_mlp[MING_DIT_DIM], gate_mlp[MING_DIT_DIM];
    if (bi->has_adaln && t_emb) {
        float ad_b[4u * MING_DIT_DIM];
        float mod4[4u * MING_DIT_DIM];
        unpack_bf16_from_slab(f, bi, sb, bi->adaln_bias, 4u * H, ad_b);
        const q4_img_tensor_desc_t *t_ad = &f->tensors[bi->adaln_w];
        const size_t rel_ad = (size_t)(t_ad->file_offset - bi->span_off);
        /* Route M=1 adaLN_w (15360x256 BF16) to 8T Oryon CPU NEON (#1206/#1207) */
        int rc = q4_img_linear_q(NULL, t_ad, sb + rel_ad,
                                 0ULL, false,
                                 ad_b, t_emb, mod4, 1u, 4u * H, false, NULL);
        if (rc != Q4_IMG_OK) return rc;
        for (uint32_t i = 0u; i < H; i++) {
            scale_msa[i] = 1.0f + mod4[0u * H + i];
            gate_msa[i]  = tanhf(mod4[1u * H + i]);
            scale_mlp[i] = 1.0f + mod4[2u * H + i];
            gate_mlp[i]  = tanhf(mod4[3u * H + i]);
        }
    } else {
        for (uint32_t i = 0u; i < H; i++) {
            scale_msa[i] = 1.0f; gate_msa[i] = 1.0f;
            scale_mlp[i] = 1.0f; gate_mlp[i] = 1.0f;
        }
    }

    float *h_buf = (float *)malloc((size_t)n_tok * H * sizeof(float));
    float *qkv   = (float *)malloc((size_t)n_tok * 3u * H * sizeof(float));
    float *Q     = (float *)malloc((size_t)n_tok * H * sizeof(float));
    float *K     = (float *)malloc((size_t)n_tok * H * sizeof(float));
    float *V     = (float *)malloc((size_t)n_tok * H * sizeof(float));
    float *attnO = (float *)malloc((size_t)n_tok * H * sizeof(float));
    if (!h_buf || !qkv || !Q || !K || !V || !attnO) {
        free(h_buf); free(qkv); free(Q); free(K); free(V); free(attnO);
        return Q4_IMG_ERR_OOM;
    }

    q4_img_rmsnorm_rows(X_io, an1, h_buf, n_tok, H, MING_DIT_NORM_EPS);
    if (bi->has_adaln) {
        for (uint32_t t = 0u; t < n_tok; t++) {
            float *hr = h_buf + (size_t)t * H;
            for (uint32_t i = 0u; i < H; i++) hr[i] *= scale_msa[i];
        }
    }

    const q4_img_tensor_desc_t *t_qkv = &f->tensors[bi->qkv];
    const q4_img_tensor_desc_t *t_out = &f->tensors[bi->to_out];
    const q4_img_tensor_desc_t *t_w1  = &f->tensors[bi->w1];
    const q4_img_tensor_desc_t *t_w3  = &f->tensors[bi->w3];
    const q4_img_tensor_desc_t *t_w2  = &f->tensors[bi->w2];
    const size_t r_qkv = (size_t)(t_qkv->file_offset - bi->span_off);
    const size_t r_out = (size_t)(t_out->file_offset - bi->span_off);
    const size_t r_w1  = (size_t)(t_w1->file_offset  - bi->span_off);
    const size_t r_w3  = (size_t)(t_w3->file_offset  - bi->span_off);
    const size_t r_w2  = (size_t)(t_w2->file_offset  - bi->span_off);

    int rc = q4_img_linear_q(d->rpc, t_qkv, sb + r_qkv,
                             slab->dsp_va ? (slab->dsp_va + r_qkv) : 0ULL, slab->is_va40,
                             NULL, h_buf, qkv, n_tok, 3u * H, false, io_pcycles);
    if (rc != Q4_IMG_OK) { free(h_buf); free(qkv); free(Q); free(K); free(V); free(attnO); return rc; }

    for (uint32_t t = 0u; t < n_tok; t++) {
        const float *src = qkv + (size_t)t * 3u * H;
        memcpy(Q + (size_t)t * H, src + 0u * H, (size_t)H * sizeof(float));
        memcpy(K + (size_t)t * H, src + 1u * H, (size_t)H * sizeof(float));
        memcpy(V + (size_t)t * H, src + 2u * H, (size_t)H * sizeof(float));
    }
    free(qkv);

    q4_img_rmsnorm_rows(Q, nq, Q, n_tok * MING_DIT_HEADS, MING_DIT_HEAD_DIM, MING_DIT_NORM_EPS);
    q4_img_rmsnorm_rows(K, nk, K, n_tok * MING_DIT_HEADS, MING_DIT_HEAD_DIM, MING_DIT_NORM_EPS);
    q4_img_apply_rope_interleaved(Q, rope_cos, rope_sin, n_tok, MING_DIT_HEADS, MING_DIT_HEAD_DIM);
    q4_img_apply_rope_interleaved(K, rope_cos, rope_sin, n_tok, MING_DIT_HEADS, MING_DIT_HEAD_DIM);

    if (mask) {
        for (uint32_t t = 0u; t < n_tok; t++) {
            if (!mask[t]) {
                memset(Q + (size_t)t * H, 0, (size_t)H * sizeof(float));
                memset(K + (size_t)t * H, 0, (size_t)H * sizeof(float));
                memset(V + (size_t)t * H, 0, (size_t)H * sizeof(float));
            }
        }
    }

    rc = q4_img_gqa_attention(d->rpc, Q, K, V, attnO, mask,
                              n_tok, n_tok, MING_DIT_HEADS, MING_DIT_HEADS, MING_DIT_HEAD_DIM,
                              false, true, io_pcycles);
    free(Q); free(K); free(V);
    if (rc != Q4_IMG_OK) { free(h_buf); free(attnO); return rc; }

    rc = q4_img_linear_q(d->rpc, t_out, sb + r_out,
                         slab->dsp_va ? (slab->dsp_va + r_out) : 0ULL, slab->is_va40,
                         NULL, attnO, h_buf, n_tok, H, false, io_pcycles);
    free(attnO);
    if (rc != Q4_IMG_OK) { free(h_buf); return rc; }

    q4_img_rmsnorm_rows(h_buf, an2, h_buf, n_tok, H, MING_DIT_NORM_EPS);
    for (uint32_t t = 0u; t < n_tok; t++) {
        if (mask && !mask[t]) continue;
        float *xr = X_io  + (size_t)t * H;
        const float *hr = h_buf + (size_t)t * H;
        for (uint32_t i = 0u; i < H; i++) xr[i] += gate_msa[i] * hr[i];
    }

    q4_img_rmsnorm_rows(X_io, fn1, h_buf, n_tok, H, MING_DIT_NORM_EPS);
    if (bi->has_adaln) {
        for (uint32_t t = 0u; t < n_tok; t++) {
            float *hr = h_buf + (size_t)t * H;
            for (uint32_t i = 0u; i < H; i++) hr[i] *= scale_mlp[i];
        }
    }

    float *ffn_g = (float *)malloc((size_t)n_tok * M_mlp * sizeof(float));
    if (!ffn_g) { free(h_buf); return Q4_IMG_ERR_OOM; }

    rc = q4_img_linear_q(d->rpc, t_w1, sb + r_w1,
                         slab->dsp_va ? (slab->dsp_va + r_w1) : 0ULL, slab->is_va40,
                         NULL, h_buf, ffn_g, n_tok, M_mlp, false, io_pcycles);
    if (rc != Q4_IMG_OK) { free(ffn_g); free(h_buf); return rc; }
    q4_img_silu_inplace(ffn_g, (size_t)n_tok * M_mlp);

    const uint32_t u_chunk = (n_tok > 512u) ? 512u : n_tok;
    float *u_tmp = (float *)malloc((size_t)u_chunk * M_mlp * sizeof(float));
    if (!u_tmp) { free(ffn_g); free(h_buf); return Q4_IMG_ERR_OOM; }
    for (uint32_t t0 = 0u; t0 < n_tok && rc == Q4_IMG_OK; t0 += u_chunk) {
        const uint32_t tc = (t0 + u_chunk <= n_tok) ? u_chunk : (n_tok - t0);
        rc = q4_img_linear_q(d->rpc, t_w3, sb + r_w3,
                             slab->dsp_va ? (slab->dsp_va + r_w3) : 0ULL, slab->is_va40,
                             NULL, h_buf + (size_t)t0 * H, u_tmp, tc, M_mlp, false, io_pcycles);
        if (rc == Q4_IMG_OK) {
            float *gp = ffn_g + (size_t)t0 * M_mlp;
            const size_t nel = (size_t)tc * M_mlp;
            for (size_t i = 0u; i < nel; i++) gp[i] *= u_tmp[i];
        }
    }
    free(u_tmp);
    if (rc != Q4_IMG_OK) { free(ffn_g); free(h_buf); return rc; }

    rc = q4_img_linear_q(d->rpc, t_w2, sb + r_w2,
                         slab->dsp_va ? (slab->dsp_va + r_w2) : 0ULL, slab->is_va40,
                         NULL, ffn_g, h_buf, n_tok, H, false, io_pcycles);
    free(ffn_g);
    if (rc != Q4_IMG_OK) { free(h_buf); return rc; }

    q4_img_rmsnorm_rows(h_buf, fn2, h_buf, n_tok, H, MING_DIT_NORM_EPS);
    for (uint32_t t = 0u; t < n_tok; t++) {
        if (mask && !mask[t]) {
            memset(X_io + (size_t)t * H, 0, (size_t)H * sizeof(float));
            continue;
        }
        float *xr = X_io  + (size_t)t * H;
        const float *hr = h_buf + (size_t)t * H;
        for (uint32_t i = 0u; i < H; i++) xr[i] += gate_mlp[i] * hr[i];
    }
    free(h_buf);
    return Q4_IMG_OK;
}

static bool ming_seq_can_fuse_swiglu(const q4_img_file_t *f,
                                     const ming_blk_indices_t *blks,
                                     uint32_t n_blks) {
    if (!f || !blks || n_blks == 0u) return false;
    for (uint32_t i = 0u; i < n_blks; i++) {
        if (blks[i].w3 >= f->tensor_count) return false;
        const q4_img_tensor_desc_t *tw3 = &f->tensors[blks[i].w3];
        const bool ok = ((tw3->qtype == (uint16_t)Q4_IMG_QT_FP8_E4M3 ||
                          tw3->qtype == (uint16_t)Q4_QT_HVX_Q8_G64   ||
                          tw3->qtype == (uint16_t)Q4_QT_BF16         ||
                          tw3->qtype == (uint16_t)Q4_QT_F32) &&
                         (tw3->flags & Q4_IMG_TFLAG_HAS_SVD_LOWRANK) == 0u);
        if (!ok) return false;
    }
    return true;
}

/* Compute exact minimal 32-bit T1 layout for a Ming S3-DiT sequence (zero dead qkv_tmp
 * and exact single-buffer SwiGLU sizing when EVERY block's w3 supports fused SwiGLU:
 * -31.25 MiB @ 512^2!). Note: because ffn_c switches from n_tok (<=1536) to 768 (>1536),
 * need_t1(n_tok) is NON-MONOTONIC across 1536 — callers aliasing U into dsp_t1_buf MUST
 * size dsp_t1_buf to max(need_t1(noise_ref, n_img_pad), need_t1(layers, n_tot))! */
static size_t ming_calc_t1_layout_ex(uint32_t n_tok,
                                     bool can_fuse_swiglu,
                                     bool has_mask,
                                     size_t *out_off_x, size_t *out_off_mod,
                                     size_t *out_off_cos, size_t *out_off_sin,
                                     size_t *out_off_an1, size_t *out_off_an2,
                                     size_t *out_off_fn1, size_t *out_off_fn2,
                                     size_t *out_off_nq, size_t *out_off_nk,
                                     size_t *out_off_mask, size_t *out_off_scr,
                                     size_t *out_scr_sz) {
    const uint32_t H = MING_DIT_DIM;
    const uint32_t M_mlp = MING_DIT_MLP_DIM;
    const size_t x_bytes = (size_t)n_tok * H * sizeof(float);
    const size_t r_bytes = (size_t)n_tok * (MING_DIT_HEAD_DIM / 2u) * sizeof(float);

    size_t off = 0u;
    const size_t ox   = off; off = align_up_sz(off + x_bytes, 128u);
    const size_t om   = off; off = align_up_sz(off + (size_t)4u * H * sizeof(float), 128u);
    const size_t oc   = off; off = align_up_sz(off + r_bytes, 128u);
    const size_t os   = off; off = align_up_sz(off + r_bytes, 128u);
    const size_t oan1 = off; off = align_up_sz(off + (size_t)H * sizeof(float), 128u);
    const size_t oan2 = off; off = align_up_sz(off + (size_t)H * sizeof(float), 128u);
    const size_t ofn1 = off; off = align_up_sz(off + (size_t)H * sizeof(float), 128u);
    const size_t ofn2 = off; off = align_up_sz(off + (size_t)H * sizeof(float), 128u);
    const size_t onq  = off; off = align_up_sz(off + (size_t)MING_DIT_HEAD_DIM * sizeof(float), 128u);
    const size_t onk  = off; off = align_up_sz(off + (size_t)MING_DIT_HEAD_DIM * sizeof(float), 128u);
    const size_t omsk = off; if (has_mask) off = align_up_sz(off + (size_t)n_tok, 128u);
    const size_t oscr = off;

    /* img_s3_block.c uses split3 QKV (exact Phase A peak = 4 * n_tok * H floats, 0 qkv_tmp!)
     * and fused in-place SwiGLU for FP8/Q8/BF16/F32 without SVD (Phase B = x_work + ffn_c*(H + M)). */
    const uint32_t ffn_c = (n_tok <= 1536u) ? n_tok : 768u;
    const size_t   pa_b  = (size_t)4u * n_tok * H * sizeof(float);
    const size_t   pb_b  = ((size_t)n_tok * H +
                            (size_t)ffn_c * (size_t)(H + (can_fuse_swiglu ? 1u : 2u) * M_mlp)) * sizeof(float);
    const size_t   ssz   = align_up_sz((pa_b > pb_b ? pa_b : pb_b) + (size_t)4u * H * sizeof(float) + 8192u, 4096u);
    const size_t   need  = align_up_sz(oscr + ssz, 4096u);

    if (out_off_x)    *out_off_x    = ox;
    if (out_off_mod)  *out_off_mod  = om;
    if (out_off_cos)  *out_off_cos  = oc;
    if (out_off_sin)  *out_off_sin  = os;
    if (out_off_an1)  *out_off_an1  = oan1;
    if (out_off_an2)  *out_off_an2  = oan2;
    if (out_off_fn1)  *out_off_fn1  = ofn1;
    if (out_off_fn2)  *out_off_fn2  = ofn2;
    if (out_off_nq)   *out_off_nq   = onq;
    if (out_off_nk)   *out_off_nk   = onk;
    if (out_off_mask) *out_off_mask = omsk;
    if (out_off_scr)  *out_off_scr  = oscr;
    if (out_scr_sz)   *out_scr_sz   = ssz;
    return need;
}

size_t q4_img_ming_dit_calc_t1_need_bytes(uint32_t n_tok,
                                          bool can_fuse_swiglu,
                                          bool has_mask) {
    return ming_calc_t1_layout_ex(n_tok, can_fuse_swiglu, has_mask,
                                  NULL, NULL, NULL, NULL,
                                  NULL, NULL, NULL, NULL,
                                  NULL, NULL, NULL, NULL, NULL);
}

static size_t ming_calc_t1_layout(const q4_img_file_t *f,
                                  const ming_blk_indices_t *blks,
                                  uint32_t n_blks,
                                  uint32_t n_tok,
                                  bool has_mask,
                                  size_t *out_off_x, size_t *out_off_mod,
                                  size_t *out_off_cos, size_t *out_off_sin,
                                  size_t *out_off_an1, size_t *out_off_an2,
                                  size_t *out_off_fn1, size_t *out_off_fn2,
                                  size_t *out_off_nq, size_t *out_off_nk,
                                  size_t *out_off_mask, size_t *out_off_scr,
                                  size_t *out_scr_sz) {
    const bool can_fuse_swiglu = ming_seq_can_fuse_swiglu(f, blks, n_blks);
    return ming_calc_t1_layout_ex(n_tok, can_fuse_swiglu, has_mask,
                                  out_off_x, out_off_mod, out_off_cos, out_off_sin,
                                  out_off_an1, out_off_an2, out_off_fn1, out_off_fn2,
                                  out_off_nq, out_off_nk, out_off_mask, out_off_scr,
                                  out_scr_sz);
}

static void ming_free_t1_buf(q4_img_ming_dit_t *d) {
    if (!d || !d->dsp_t1_buf) return;
    if (d->rpc) {
        q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_buf, d->dsp_t1_fd, d->dsp_t1_cap, d->dsp_t1_va40);
    }
    d->dsp_t1_buf          = NULL;
    d->dsp_t1_fd           = -1;
    d->dsp_t1_va           = 0ULL;
    d->dsp_t1_cap          = 0u;
    d->dsp_t1_va40         = false;
    d->dsp_t1_dirty_poison = false;
}

static bool ming_ensure_t1_buf(q4_img_ming_dit_t *d, size_t need_t1) {
    if (!d || !d->rpc || need_t1 == 0u) return false;
    q4_img_dsp_caps_t caps;
    q4_img_fastrpc_get_caps(d->rpc, &caps);
    if (!caps.dsp_active) return false;
    if (d->dsp_t1_cap < need_t1 || d->dsp_t1_dirty_poison) {
        ming_free_t1_buf(d);
        if (q4_img_fastrpc_alloc_buf(d->rpc, need_t1, false,
                                     &d->dsp_t1_buf, &d->dsp_t1_fd, &d->dsp_t1_va, &d->dsp_t1_va40) == Q4_IMG_OK &&
            d->dsp_t1_buf && d->dsp_t1_va != 0ULL && !d->dsp_t1_va40) {
            d->dsp_t1_cap = need_t1;
        } else if (d->dsp_t1_buf) {
            q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_buf, d->dsp_t1_fd, need_t1, d->dsp_t1_va40);
            d->dsp_t1_buf  = NULL;
            d->dsp_t1_fd   = -1;
            d->dsp_t1_va   = 0ULL;
            d->dsp_t1_va40 = false;
        }
    }
    return (d->dsp_t1_buf != NULL && d->dsp_t1_cap >= need_t1 && !d->dsp_t1_dirty_poison);
}

/* Execute a contiguous sequence of S3-DiT blocks with:
 *   - Path A async 2-slab O_DIRECT ping-pong (default) + opt-in Path B RAM cache
 *   - Persistent in-place T1 activation buffer + inter-layer DSP L2 residency
 *   - DSP-side masked-row zeroing (ZERO host<->DSP L2 ping-pong!)
 *   - Optional training-free First-Block Cache (FBCache) on main 30L sequence */
static int run_ming_s3_sequence(q4_img_ming_dit_t *d,
                                const ming_blk_indices_t *blks,
                                uint32_t n_blks,
                                float *X_io,           /* [n_tok, 3840] (may alias dsp_t1_buf!) */
                                uint32_t n_tok,
                                const float *t_emb,    /* optional [256] */
                                const float *rope_cos, /* [n_tok, 64] */
                                const float *rope_sin, /* [n_tok, 64] */
                                const uint8_t *mask,   /* optional [n_tok] */
                                bool enable_fbcache,
                                uint32_t fb_n_img,
                                uint32_t step_idx,
                                uint32_t total_steps,
                                uint64_t *io_pcycles) {
    if (n_blks == 0u) return Q4_IMG_OK;
    const q4_img_file_t *f = d->file;
    const uint32_t H = MING_DIT_DIM;
    const uint32_t M_mlp = MING_DIT_MLP_DIM;
    (void)M_mlp;

    /* Prepare FBCache + TaylorSeer-O1 staging buffers when enabled on the 30-layer main sequence.
     * #1168 measured safe guards: warmup_steps=4 (0..3 full), tail_full_steps=2 (last 2 full),
     * max_continuous_cached_steps=1, rdt=0.08 -> ~2-3 safe middle skips, zero anatomy loss! */
    const bool use_fb = (enable_fbcache && d->fb_thresh > 0.0f &&
                         n_blks >= 2u && fb_n_img > 0u && fb_n_img <= n_tok &&
                         total_steps >= 7u);
    const size_t fb_elems = use_fb ? ((size_t)fb_n_img * H) : 0u;
    float *fb_u_pre0  = NULL;
    float *fb_u_post0 = NULL;
    float *fb_delta0  = NULL;
    if (use_fb) {
        if (d->fb_n_img != fb_n_img || !d->fb_prev_delta0 ||
            !d->fb_cached_res1_29 || !d->fb_res1_29_deriv) {
            free(d->fb_prev_delta0);
            free(d->fb_cached_res1_29);
            free(d->fb_res1_29_deriv);
            d->fb_prev_delta0    = (float *)malloc(fb_elems * sizeof(float));
            d->fb_cached_res1_29 = (float *)malloc(fb_elems * sizeof(float));
            d->fb_res1_29_deriv  = (float *)malloc(fb_elems * sizeof(float));
            d->fb_n_img          = fb_n_img;
            d->fb_last_full_step = 0u;
            d->fb_prev_valid     = false;
            d->fb_has_deriv      = false;
            d->fb_consec_hits    = 0u;
        }
        fb_u_pre0  = (float *)malloc(fb_elems * sizeof(float));
        fb_u_post0 = (float *)malloc(fb_elems * sizeof(float));
        fb_delta0  = (float *)malloc(fb_elems * sizeof(float));
        if (!d->fb_prev_delta0 || !d->fb_cached_res1_29 || !d->fb_res1_29_deriv ||
            !fb_u_pre0 || !fb_u_post0 || !fb_delta0) {
            free(fb_u_pre0); free(fb_u_post0); free(fb_delta0);
            fb_u_pre0 = fb_u_post0 = fb_delta0 = NULL;
        } else {
            memcpy(fb_u_pre0, X_io, fb_elems * sizeof(float));
        }
    }
    const bool fb_active = (use_fb && fb_u_pre0 != NULL);

    /* Prepare persistent 32-bit T1 activation buffer ONCE for the entire sequence */
    const bool x_aliases_t1 = (d->dsp_t1_buf != NULL && (const void *)X_io == d->dsp_t1_buf);
    bool use_dsp = false;
    size_t off_x = 0u, off_mod = 0u, off_cos = 0u, off_sin = 0u;
    size_t off_an1 = 0u, off_an2 = 0u, off_fn1 = 0u, off_fn2 = 0u;
    size_t off_nq = 0u, off_nk = 0u, off_mask = 0u, off_scr = 0u, scr_sz = 0u;
    const size_t x_bytes = (size_t)n_tok * H * sizeof(float);
    const size_t r_bytes = (size_t)n_tok * (MING_DIT_HEAD_DIM / 2u) * sizeof(float);

    if (d->rpc) {
        const size_t need_t1 = ming_calc_t1_layout(f, blks, n_blks, n_tok, mask != NULL,
                                                   &off_x, &off_mod, &off_cos, &off_sin,
                                                   &off_an1, &off_an2, &off_fn1, &off_fn2,
                                                   &off_nq, &off_nk, &off_mask, &off_scr, &scr_sz);
        if (x_aliases_t1) {
            /* X_io aliases d->dsp_t1_buf: NEVER free/reallocate it here (eliminates UAF!).
             * Caller must have pre-sized d->dsp_t1_buf to max(noise_ref, layers). */
            if (d->dsp_t1_dirty_poison || d->dsp_t1_cap < need_t1) {
                free(fb_u_pre0); free(fb_u_post0); free(fb_delta0);
                return Q4_IMG_ERR_DSP;
            }
            q4_img_dsp_caps_t caps;
            q4_img_fastrpc_get_caps(d->rpc, &caps);
            if (caps.dsp_active && d->dsp_t1_va != 0ULL && !d->dsp_t1_va40) {
                uint64_t tg0 = q4_img_now_ns();
                uint8_t *tb = (uint8_t *)d->dsp_t1_buf;
                memcpy(tb + off_cos, rope_cos, r_bytes);
                memcpy(tb + off_sin, rope_sin, r_bytes);
                if (mask) memcpy(tb + off_mask, mask, n_tok);
                d->glue_ms += (double)(q4_img_now_ns() - tg0) * 1e-6;
                use_dsp = true;
            }
        } else if (ming_ensure_t1_buf(d, need_t1)) {
            uint64_t tg0 = q4_img_now_ns();
            uint8_t *tb = (uint8_t *)d->dsp_t1_buf;
            memcpy(tb + off_x, X_io, x_bytes);
            memcpy(tb + off_cos, rope_cos, r_bytes);
            memcpy(tb + off_sin, rope_sin, r_bytes);
            if (mask) memcpy(tb + off_mask, mask, n_tok);
            d->glue_ms += (double)(q4_img_now_ns() - tg0) * 1e-6;
            use_dsp = true;
        }
    }

    /* Kick off async UFS / RAM-cache prefetch for block 0 into ping[0] */
    const void *cur_rsrc = NULL;
    void       *cur_rfil = NULL;
    int32_t     cur_fcid = -1;
    ming_blk_slab_t *cur_slab = acquire_target_slab(d, &blks[0], 0, &cur_rsrc, &cur_rfil, &cur_fcid);
    if (!cur_slab) { free(fb_u_pre0); free(fb_u_post0); free(fb_delta0); return Q4_IMG_ERR_OOM; }
    bool    io_inflight   = false;
    int32_t inflight_fcid = -1;
    {
        int irc = ming_io_start(&d->io, f, blks[0].span_off, blks[0].span_bytes,
                                cur_slab->host, cur_slab->fd, cur_rsrc, cur_rfil);
        if (irc != Q4_IMG_OK) { free(fb_u_pre0); free(fb_u_post0); free(fb_delta0); return irc; }
        io_inflight   = true;
        inflight_fcid = cur_fcid;
    }

    int  rc = Q4_IMG_OK;
    bool fb_hit_this_step  = false;
    bool x_dsp_resident    = false;
    bool rope_dsp_resident = false;
    for (uint32_t b = 0u; b < n_blks && rc == Q4_IMG_OK; b++) {
        const ming_blk_indices_t *bi = &blks[b];

        /* 1. Wait for current block's UFS read or 55 GB/s RAM-cache memcpy */
        if (io_inflight) {
            const uint64_t tio0 = q4_img_now_ns();
            rc = ming_io_wait(&d->io);
            d->io_ms += (double)(q4_img_now_ns() - tio0) * 1e-6;
            const int32_t done_fcid = inflight_fcid;
            io_inflight   = false;
            inflight_fcid = -1;
            if (rc != Q4_IMG_OK) break;
            if (done_fcid >= 0) d->ram_cache[done_fcid].loaded = true;
        }

        /* 2. IMMEDIATELY prefetch block (b + 1) into ping[(b+1)&1] WHILE Hexagon runs block b! */
        ming_blk_slab_t *next_slab = NULL;
        const void *next_rsrc = NULL;
        void       *next_rfil = NULL;
        int32_t     next_fcid = -1;
        if (b + 1u < n_blks) {
            next_slab = acquire_target_slab(d, &blks[b + 1u], (int)((b + 1u) & 1u),
                                            &next_rsrc, &next_rfil, &next_fcid);
            if (!next_slab) { rc = Q4_IMG_ERR_OOM; break; }
            rc = ming_io_start(&d->io, f, blks[b + 1u].span_off, blks[b + 1u].span_bytes,
                               next_slab->host, next_slab->fd, next_rsrc, next_rfil);
            if (rc != Q4_IMG_OK) break;
            io_inflight   = true;
            inflight_fcid = next_fcid;
        }

        /* 3. Execute block b on Hexagon v81 (fused 1-call s3_block) or CPU-ref fallback */
        const uint64_t td0 = q4_img_now_ns();
        bool block_done_dsp = false;
        if (use_dsp && cur_slab->dsp_va != 0ULL) {
            uint8_t *tb = (uint8_t *)d->dsp_t1_buf;
            const uint8_t *sb = (const uint8_t *)cur_slab->host;
            unpack_bf16_from_slab(f, bi, sb, bi->attn_norm1, H, (float *)(tb + off_an1));
            unpack_bf16_from_slab(f, bi, sb, bi->attn_norm2, H, (float *)(tb + off_an2));
            unpack_bf16_from_slab(f, bi, sb, bi->ffn_norm1,  H, (float *)(tb + off_fn1));
            unpack_bf16_from_slab(f, bi, sb, bi->ffn_norm2,  H, (float *)(tb + off_fn2));
            unpack_bf16_from_slab(f, bi, sb, bi->norm_q,     MING_DIT_HEAD_DIM, (float *)(tb + off_nq));
            unpack_bf16_from_slab(f, bi, sb, bi->norm_k,     MING_DIT_HEAD_DIM, (float *)(tb + off_nk));

            int ad_rc = Q4_IMG_OK;
            if (bi->has_adaln && t_emb) {
                float ad_b[4u * MING_DIT_DIM];
                unpack_bf16_from_slab(f, bi, sb, bi->adaln_bias, 4u * H, ad_b);
                const q4_img_tensor_desc_t *t_ad = &f->tensors[bi->adaln_w];
                const size_t rel_ad = (size_t)(t_ad->file_offset - bi->span_off);
                /* Route M=1 adaLN_w (15360x256 BF16) to 8T Oryon CPU NEON (~0.08 ms vs
                 * ~1.5 ms FastRPC + 240-blk 32-row-padded BF16-HMX, #1206/#1207) */
                ad_rc = q4_img_linear_q(NULL, t_ad, sb + rel_ad,
                                        0ULL, false,
                                        ad_b, t_emb, (float *)(tb + off_mod), 1u, 4u * H,
                                        false, NULL);
            }
            if (ad_rc == Q4_IMG_OK) {
                const q4_img_tensor_desc_t *t_qkv = &f->tensors[bi->qkv];
                const q4_img_tensor_desc_t *t_out = &f->tensors[bi->to_out];
                const q4_img_tensor_desc_t *t_w1  = &f->tensors[bi->w1];
                const q4_img_tensor_desc_t *t_w3  = &f->tensors[bi->w3];
                const q4_img_tensor_desc_t *t_w2  = &f->tensors[bi->w2];
                const bool want_x_out_res = (b + 1u < n_blks &&
                                             next_slab != NULL && next_slab->dsp_va != 0ULL &&
                                             !(b == 0u && fb_active));

                q4_img_s3_block_params_t sp;
                memset(&sp, 0, sizeof(sp));
                sp.x_va          = d->dsp_t1_va + off_x;
                sp.mod_va        = (bi->has_adaln && t_emb) ? (d->dsp_t1_va + off_mod) : 0ULL;
                sp.cos_va        = d->dsp_t1_va + off_cos;
                sp.sin_va        = d->dsp_t1_va + off_sin;
                sp.scratch_va    = d->dsp_t1_va + off_scr;
                sp.scratch_bytes = (uint64_t)scr_sz;
                sp.attn_norm1_va = d->dsp_t1_va + off_an1;
                sp.attn_norm2_va = d->dsp_t1_va + off_an2;
                sp.ffn_norm1_va  = d->dsp_t1_va + off_fn1;
                sp.ffn_norm2_va  = d->dsp_t1_va + off_fn2;
                sp.q_norm_va     = d->dsp_t1_va + off_nq;
                sp.k_norm_va     = d->dsp_t1_va + off_nk;
                sp.kv_mask_va    = mask ? (d->dsp_t1_va + off_mask) : 0ULL;
                fill_s3_weight_ref(t_qkv, cur_slab->dsp_va + (size_t)(t_qkv->file_offset - bi->span_off), cur_slab->is_va40, &sp.w_qkv);
                fill_s3_weight_ref(t_out, cur_slab->dsp_va + (size_t)(t_out->file_offset - bi->span_off), cur_slab->is_va40, &sp.w_o);
                fill_s3_weight_ref(t_w1,  cur_slab->dsp_va + (size_t)(t_w1->file_offset  - bi->span_off), cur_slab->is_va40, &sp.w_w1);
                fill_s3_weight_ref(t_w3,  cur_slab->dsp_va + (size_t)(t_w3->file_offset  - bi->span_off), cur_slab->is_va40, &sp.w_w3);
                fill_s3_weight_ref(t_w2,  cur_slab->dsp_va + (size_t)(t_w2->file_offset  - bi->span_off), cur_slab->is_va40, &sp.w_w2);
                sp.n_tot         = n_tok;
                sp.hidden_size   = H;
                sp.mlp_dim       = M_mlp;
                sp.n_heads       = MING_DIT_HEADS;
                sp.head_dim      = MING_DIT_HEAD_DIM;
                sp.has_adaln     = (bi->has_adaln && t_emb) ? 1u : 0u;
                sp.attn_mode     = (uint32_t)Q4_IMG_ATTN_FULL;
                sp.norm_eps      = MING_DIT_NORM_EPS;
                sp.flags         = IMG_ATTN_FLAG_SAGE_INT8_QK |
                                   (mask              ? Q4_IMG_BLK_FLAG_ZERO_MASKED_X      : 0u) |
                                   (x_dsp_resident    ? Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT  : 0u) |
                                   (want_x_out_res    ? Q4_IMG_BLK_FLAG_X_OUT_DSP_RESIDENT : 0u) |
                                   (rope_dsp_resident ? Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT  : 0u);

                uint64_t pc = 0ULL;
                int s3_rc = q4_img_fastrpc_s3_block(d->rpc, &sp, &pc);
                if (s3_rc == Q4_IMG_OK) {
                    if (io_pcycles) *io_pcycles += pc;
                    x_dsp_resident    = want_x_out_res;
                    rope_dsp_resident = true;
                    block_done_dsp    = true;
                } else if (s3_rc == Q4_IMG_ERR_PREEMPTED || s3_rc == Q4_IMG_ERR_YIELDED) {
                    /* Leave x_dsp_resident intact: host-side preempt/yield may have returned
                     * before reaching DSP; post-loop flush guarantees L2 is drained! */
                    rc = s3_rc;
                    block_done_dsp = true;
                } else {
                    rope_dsp_resident = false;
                    fprintf(stderr, "[q4-img] WARNING: s3_block DSP fallback to CPU at block %u (s3_rc=%d, va40=%d)\n",
                            b, s3_rc, cur_slab->is_va40 ? 1 : 0);
                }
            } else {
                fprintf(stderr, "[q4-img] WARNING: adaLN DSP fallback to CPU at block %u (ad_rc=%d)\n", b, ad_rc);
                if (x_dsp_resident) {
                    /* Fail closed if previous block stayed L2-resident and host adaLN errored;
                     * post-loop flushes dirty L2 lines safely. */
                    rc = ad_rc;
                    block_done_dsp = true;
                }
            }
        }
        if (!block_done_dsp) {
            if (use_dsp && d->dsp_t1_buf) {
                /* Drain any DSP-resident L2 lines BEFORE CPU reads or mutates X_io/T1 */
                if (x_dsp_resident) {
                    if (q4_img_fastrpc_flush_dsp_l2_f32(d->rpc, d->dsp_t1_va + off_x, n_tok, H) != Q4_IMG_OK) {
                        d->dsp_t1_dirty_poison = true;
                        x_dsp_resident = false;
                        rc = Q4_IMG_ERR_DSP;
                        d->dsp_ms += (double)(q4_img_now_ns() - td0) * 1e-6;
                        break;
                    }
                    x_dsp_resident = false;
                }
                /* Seamless mid-sequence fallback (incl. cur_slab->dsp_va == 0ULL): sync T1 -> X_io */
                if (X_io != (float *)((uint8_t *)d->dsp_t1_buf + off_x)) {
                    memcpy(X_io, (const uint8_t *)d->dsp_t1_buf + off_x, x_bytes);
                }
                use_dsp           = false;
                rope_dsp_resident = false;
            }
            rc = run_ming_s3_block_cpu_from_slab(d, bi, cur_slab, X_io, n_tok, t_emb,
                                                 rope_cos, rope_sin, mask, io_pcycles);
        }
        d->dsp_ms += (double)(q4_img_now_ns() - td0) * 1e-6;

        /* 4. FBCache + TaylorSeer-O1 check immediately after Block 0:
         *    Lock warmup_steps=4 (0..3 full), tail_full_steps=2 (last 2 full),
         *    max_continuous_cached_steps=1, rdt=0.08 (#1168 guard). */
        if (rc == Q4_IMG_OK && b == 0u && fb_active) {
            const uint64_t tfb0 = q4_img_now_ns();
            const float *src_post0 = use_dsp ? (const float *)((const uint8_t *)d->dsp_t1_buf + off_x) : X_io;
            memcpy(fb_u_post0, src_post0, fb_elems * sizeof(float));
            for (size_t i = 0u; i < fb_elems; i++) {
                fb_delta0[i] = fb_u_post0[i] - fb_u_pre0[i];
            }
            if (step_idx >= 4u && step_idx + 2u < total_steps &&
                d->fb_prev_valid && d->fb_consec_hits < 1u) {
                double diff_l1 = 0.0, ref_l1 = 0.0;
                for (size_t i = 0u; i < fb_elems; i++) {
                    diff_l1 += fabs((double)fb_delta0[i] - (double)d->fb_prev_delta0[i]);
                    ref_l1  += fabs((double)d->fb_prev_delta0[i]);
                }
                const double rel_l1 = diff_l1 / (ref_l1 + 1e-6);
                const bool is_hit = (rel_l1 < (double)d->fb_thresh);
                fprintf(stderr, "[q4-img] fbcache step %u/%u rel_l1=%.4f thresh=%.4f -> %s\n",
                        step_idx + 1u, total_steps, rel_l1, (double)d->fb_thresh,
                        is_hit ? "HIT (TaylorSeer-O1 skip blk 1..29)" : "MISS");
                if (is_hit) {
                    const float dt = (float)(step_idx - d->fb_last_full_step);
                    if (d->fb_has_deriv) {
                        for (size_t i = 0u; i < fb_elems; i++) {
                            X_io[i] = fb_u_post0[i] + d->fb_cached_res1_29[i] + dt * d->fb_res1_29_deriv[i];
                        }
                    } else {
                        for (size_t i = 0u; i < fb_elems; i++) {
                            X_io[i] = fb_u_post0[i] + d->fb_cached_res1_29[i];
                        }
                    }
                    d->fb_hits++;
                    d->fb_consec_hits++;
                    fb_hit_this_step = true;
                    d->glue_ms += (double)(q4_img_now_ns() - tfb0) * 1e-6;
                    break;
                }
            }
            d->glue_ms += (double)(q4_img_now_ns() - tfb0) * 1e-6;
        }

        cur_slab = next_slab;
        cur_fcid = next_fcid;
    }

    if (io_inflight) {
        if (ming_io_wait(&d->io) == Q4_IMG_OK && inflight_fcid >= 0) {
            d->ram_cache[inflight_fcid].loaded = true;
        }
    }

    /* Guarantee zero dirty DSP L2 lines remain on ANY early exit (IO error, OOM, preempt,
     * yield, adaLN error) before dsp_t1_buf can ever be reused by host CPU (NG-QURT-DCINVA-FLUSH). */
    if (x_dsp_resident && d->dsp_t1_buf) {
        if (q4_img_fastrpc_flush_dsp_l2_f32(d->rpc, d->dsp_t1_va + off_x, n_tok, H) != Q4_IMG_OK) {
            d->dsp_t1_dirty_poison = true;
            if (rc == Q4_IMG_OK) rc = Q4_IMG_ERR_DSP;
        }
    }
    if (!x_aliases_t1 && d->dsp_t1_dirty_poison) {
        ming_free_t1_buf(d);
    }

    /* Download X_io ONCE from persistent T1 buffer after full block sequence (0 copy if aliased!) */
    if (rc == Q4_IMG_OK && use_dsp && !fb_hit_this_step &&
        X_io != (float *)((uint8_t *)d->dsp_t1_buf + off_x)) {
        const uint64_t tg0 = q4_img_now_ns();
        memcpy(X_io, (const uint8_t *)d->dsp_t1_buf + off_x, x_bytes);
        d->glue_ms += (double)(q4_img_now_ns() - tg0) * 1e-6;
    }

    /* Update FBCache residuals + 1st-order TaylorSeer derivative on full-compute steps */
    if (rc == Q4_IMG_OK && fb_active && !fb_hit_this_step) {
        const bool can_deriv = (d->fb_prev_valid && step_idx > d->fb_last_full_step);
        const float inv_gap  = can_deriv ? (1.0f / (float)(step_idx - d->fb_last_full_step)) : 0.0f;
        for (size_t i = 0u; i < fb_elems; i++) {
            const float new_res = X_io[i] - fb_u_post0[i];
            if (can_deriv) {
                d->fb_res1_29_deriv[i] = (new_res - d->fb_cached_res1_29[i]) * inv_gap;
            }
            d->fb_cached_res1_29[i] = new_res;
        }
        memcpy(d->fb_prev_delta0, fb_delta0, fb_elems * sizeof(float));
        d->fb_last_full_step = step_idx;
        d->fb_prev_valid     = true;
        d->fb_has_deriv      = can_deriv;
        d->fb_consec_hits    = 0u;
    }

    free(fb_u_pre0);
    free(fb_u_post0);
    free(fb_delta0);
    return rc;
}

int q4_img_ming_dit_prepare_caption(q4_img_ming_dit_t *d,
                                    const float *scale_embeds,  /* [n_scale=256, 2560] */
                                    uint32_t n_scale,
                                    const float *cap_feats_2,   /* [n_direct, 3840] */
                                    uint32_t n_direct,
                                    uint64_t *io_pcycles) {
    if (!d || (!scale_embeds && n_scale > 0u) || (!cap_feats_2 && n_direct > 0u)) {
        return Q4_IMG_ERR_ARG;
    }
    const uint64_t tg0 = q4_img_now_ns();
    const uint32_t n_cap = n_scale + n_direct;
    if (n_cap == 0u) return Q4_IMG_ERR_ARG;
    const uint32_t n_cap_pad = (n_cap + 31u) & ~31u;

    free(d->cap_refined); d->cap_refined = NULL;
    free(d->cap_mask);    d->cap_mask    = NULL;
    d->fb_prev_valid = false;
    d->fb_has_deriv  = false;
    if (d->tokcache_st_ready) q4_img_tokcache_state_reset(&d->tokcache_st);

    float   *cap  = (float *)calloc((size_t)n_cap_pad * MING_DIT_DIM, sizeof(float));
    uint8_t *mask = (uint8_t *)calloc(n_cap_pad, 1u);
    float   *pos  = (float *)calloc((size_t)n_cap_pad * 3u, sizeof(float));
    if (!cap || !mask || !pos) {
        free(cap); free(mask); free(pos);
        return Q4_IMG_ERR_OOM;
    }

    if (n_scale > 0u) {
        /* Transparent lazy reload if prepare_caption() is called a 2nd time on the same mdit */
        if (!d->cap_norm_w) {
            int lrc = load_bf16_tensor_f32(d->file, d->cap_norm_w_idx, MING_DIT_CAP_DIM, 0u, &d->cap_norm_w);
            if (lrc != Q4_IMG_OK) { free(cap); free(mask); free(pos); return lrc; }
        }
        if (!d->cap_lin_b) {
            int lrc = load_bf16_tensor_f32(d->file, d->cap_lin_b_idx, MING_DIT_DIM, 0u, &d->cap_lin_b);
            if (lrc != Q4_IMG_OK) { free(cap); free(mask); free(pos); return lrc; }
        }
        if (!d->cap_lin_w) {
            int lrc = load_bf16_tensor_f32(d->file, d->cap_lin_w_idx, MING_DIT_DIM, MING_DIT_CAP_DIM, &d->cap_lin_w);
            if (lrc != Q4_IMG_OK) { free(cap); free(mask); free(pos); return lrc; }
        }
        float *sn = (float *)malloc((size_t)n_scale * MING_DIT_CAP_DIM * sizeof(float));
        if (!sn) { free(cap); free(mask); free(pos); return Q4_IMG_ERR_OOM; }
        q4_img_rmsnorm_rows(scale_embeds, d->cap_norm_w, sn, n_scale, MING_DIT_CAP_DIM, MING_DIT_NORM_EPS);
        q4_img_gemm_f32_mt(sn, d->cap_lin_w, d->cap_lin_b, cap,
                           n_scale, MING_DIT_DIM, MING_DIT_CAP_DIM, MING_DIT_DIM, false);
        free(sn);
    }
    if (n_direct > 0u) {
        memcpy(cap + (size_t)n_scale * MING_DIT_DIM, cap_feats_2,
               (size_t)n_direct * MING_DIT_DIM * sizeof(float));
    }
    for (uint32_t i = 0u; i < n_cap; i++) {
        mask[i]          = 1u;
        pos[i * 3u + 0u] = (float)(i + 1u);
        pos[i * 3u + 1u] = 0.0f;
        pos[i * 3u + 2u] = 0.0f;
    }
    /* Ming-Image-0.2-Design-Layer: inject learnable cap_pad_token into inner-pad slots
     * [n_cap..n_cap_pad-1] when present; zero-fill & mask=0 when absent (bit-identical). */
    if (d->cap_pad_token) {
        for (uint32_t i = n_cap; i < n_cap_pad; i++) {
            memcpy(cap + (size_t)i * MING_DIT_DIM, d->cap_pad_token, MING_DIT_DIM * sizeof(float));
            mask[i]          = 1u;
            pos[i * 3u + 0u] = (float)(i + 1u);
            pos[i * 3u + 1u] = 0.0f;
            pos[i * 3u + 2u] = 0.0f;
        }
    }

    float *rcos = NULL, *rsin = NULL;
    int rc = build_ming_3d_rope(pos, n_cap_pad, &rcos, &rsin);
    free(pos);
    d->glue_ms += (double)(q4_img_now_ns() - tg0) * 1e-6;
    if (rc != Q4_IMG_OK) { free(cap); free(mask); return rc; }

    /* Run 2-layer context_refiner (blk=1000..1001, NO AdaLN) ONCE per image */
    rc = run_ming_s3_sequence(d, d->ctx_ref, MING_DIT_N_REFINER,
                              cap, n_cap_pad, NULL, rcos, rsin, mask,
                              false, 0u, 0u, 1u, io_pcycles);
    free(rcos);
    free(rsin);
    /* Release context_refiner ping slabs before Path B allocates per-step cache */
    slab_free(d, &d->ping[0]);
    slab_free(d, &d->ping[1]);
    if (rc != Q4_IMG_OK) { free(cap); free(mask); return rc; }

    d->cap_refined = cap;
    d->cap_mask    = mask;
    d->n_cap_valid = n_cap;
    d->n_cap_pad   = n_cap_pad;
    d->cache_rope_valid = false;
    d->fb_prev_valid    = false;
    d->fb_has_deriv     = false;
    if (d->tokcache_st_ready) q4_img_tokcache_state_reset(&d->tokcache_st);
    /* Free caption projection weights (~37.5 MiB) now that cap_refined is cached for all steps! */
    free(d->cap_lin_w);  d->cap_lin_w  = NULL;
    free(d->cap_norm_w); d->cap_norm_w = NULL;
    free(d->cap_lin_b);  d->cap_lin_b  = NULL;
    return Q4_IMG_OK;
}

int q4_img_ming_dit_set_ref_latent(q4_img_ming_dit_t *d,
                                   const float *ref_latents_chw,
                                   uint32_t h_lat,
                                   uint32_t w_lat) {
    if (!d) return Q4_IMG_ERR_ARG;
    free(d->ref_latent_chw);
    d->ref_latent_chw = NULL;
    d->ref_h_lat      = 0u;
    d->ref_w_lat      = 0u;
    d->fb_prev_valid  = false;
    d->fb_has_deriv   = false;
    if (d->tokcache_st_ready) q4_img_tokcache_state_reset(&d->tokcache_st);

    if (!ref_latents_chw) return Q4_IMG_OK;
    if ((h_lat & 1u) != 0u || (w_lat & 1u) != 0u || h_lat == 0u || w_lat == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t nel = 16u * (size_t)h_lat * (size_t)w_lat;
    float *copy = (float *)malloc(nel * sizeof(float));
    if (!copy) return Q4_IMG_ERR_OOM;
    memcpy(copy, ref_latents_chw, nel * sizeof(float));
    d->ref_latent_chw   = copy;
    d->ref_h_lat        = h_lat;
    d->ref_w_lat        = w_lat;
    d->cache_rope_valid = false;
    return Q4_IMG_OK;
}

bool q4_img_ming_dit_has_ref_latent(const q4_img_ming_dit_t *d,
                                    uint32_t *out_h_lat,
                                    uint32_t *out_w_lat) {
    if (out_h_lat) *out_h_lat = (d && d->ref_latent_chw) ? d->ref_h_lat : 0u;
    if (out_w_lat) *out_w_lat = (d && d->ref_latent_chw) ? d->ref_w_lat : 0u;
    return (d != NULL && d->ref_latent_chw != NULL && d->ref_h_lat > 0u && d->ref_w_lat > 0u);
}

int q4_img_ming_dit_step_vpred_layers(q4_img_ming_dit_t *d,
                                      const float *latents_gchw, /* [g_cnt, 16, h_lat, w_lat] */
                                      uint32_t g_cnt,
                                      uint32_t h_lat,
                                      uint32_t w_lat,
                                      float sigma,
                                      uint32_t step_idx,
                                      uint32_t total_steps,
                                      float *out_vpred_gchw,     /* [g_cnt, 16, h_lat, w_lat] */
                                      uint64_t *io_pcycles) {
    if (!d || !d->cap_refined || !latents_gchw || !out_vpred_gchw ||
        (h_lat & 1u) != 0u || (w_lat & 1u) != 0u || h_lat == 0u || w_lat == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const uint32_t eff_g = (g_cnt == 0u) ? (d->layer_count ? d->layer_count : 1u) : g_cnt;
    if (eff_g == 0u || eff_g > Q4_IMG_MING_MAX_LAYERS) {
        return Q4_IMG_ERR_ARG;
    }

    const uint64_t tg0 = q4_img_now_ns();
    const uint32_t hp = h_lat / 2u;
    const uint32_t wp = w_lat / 2u;
    const bool     has_ref      = (d->ref_latent_chw != NULL && d->ref_h_lat == h_lat && d->ref_w_lat == w_lat);
    const uint32_t n_frames     = eff_g + (has_ref ? 1u : 0u);
    const uint32_t n_img_frame  = hp * wp;
    const uint32_t n_target_tok = eff_g * n_img_frame;
    const uint32_t n_img        = n_frames * n_img_frame;
    const uint32_t n_img_pad    = (n_img + 31u) & ~31u;
    const uint32_t n_cap_pad    = d->n_cap_pad;
    const uint32_t n_tot        = n_img_pad + n_cap_pad;
    const size_t   lat_sp       = (size_t)h_lat * (size_t)w_lat;

    /* 1. Timestep embedding: t_in = (1 - sigma) * 1000 */
    float t_emb[MING_DIT_T_DIM];
    compute_timestep_emb(d, sigma, t_emb);

    /* 2. Build/reuse cached 3D mRoPE tables & masks (computed ONCE per resolution/caption!) */
    if (!d->cache_rope_valid ||
        d->cache_rope_g != eff_g || d->cache_rope_h != h_lat || d->cache_rope_w != w_lat ||
        d->cache_rope_has_ref != has_ref ||
        d->cache_rope_cap_pad != n_cap_pad || d->cache_rope_cap_val != d->n_cap_valid) {
        uint8_t *imask = (uint8_t *)calloc(n_img_pad, 1u);
        float   *ipos  = (float   *)calloc((size_t)n_img_pad * 3u, sizeof(float));
        uint8_t *umask = (uint8_t *)calloc(n_tot, 1u);
        float   *upos  = (float   *)calloc((size_t)n_tot * 3u, sizeof(float));
        if (!imask || !ipos || !umask || !upos) {
            free(imask); free(ipos); free(umask); free(upos);
            return Q4_IMG_ERR_OOM;
        }
        for (uint32_t f = 0u; f < n_frames; f++) {
            const float t_pos = (float)(n_cap_pad + 1u + f);
            for (uint32_t py = 0u; py < hp; py++) {
                for (uint32_t px = 0u; px < wp; px++) {
                    const uint32_t tok = f * n_img_frame + py * wp + px;
                    imask[tok]          = 1u;
                    ipos[tok * 3u + 0u] = t_pos;
                    ipos[tok * 3u + 1u] = (float)py;
                    ipos[tok * 3u + 2u] = (float)px;
                }
            }
        }
        if (d->x_pad_token) {
            for (uint32_t tok = n_img; tok < n_img_pad; tok++) imask[tok] = 1u;
        }
        memcpy(umask, imask, n_img_pad);
        memcpy(umask + n_img_pad, d->cap_mask, n_cap_pad);
        memcpy(upos, ipos, (size_t)n_img_pad * 3u * sizeof(float));
        const uint32_t cap_pos_lim = d->cap_pad_token ? n_cap_pad : d->n_cap_valid;
        for (uint32_t i = 0u; i < cap_pos_lim; i++) {
            upos[(size_t)(n_img_pad + i) * 3u + 0u] = (float)(i + 1u);
        }

        float *icos = NULL, *isin = NULL, *ucos = NULL, *usin = NULL;
        int rrc = build_ming_3d_rope(ipos, n_img_pad, &icos, &isin);
        if (rrc == Q4_IMG_OK) rrc = build_ming_3d_rope(upos, n_tot, &ucos, &usin);
        free(ipos);
        free(upos);
        if (rrc != Q4_IMG_OK) {
            free(icos); free(isin); free(ucos); free(usin);
            free(imask); free(umask);
            return rrc;
        }
        free(d->cache_icos); free(d->cache_isin); free(d->cache_imask);
        free(d->cache_ucos); free(d->cache_usin); free(d->cache_umask);
        d->cache_icos         = icos;
        d->cache_isin         = isin;
        d->cache_imask        = imask;
        d->cache_ucos         = ucos;
        d->cache_usin         = usin;
        d->cache_umask        = umask;
        d->cache_rope_g       = eff_g;
        d->cache_rope_h       = h_lat;
        d->cache_rope_w       = w_lat;
        d->cache_rope_has_ref = has_ref;
        d->cache_rope_cap_pad = n_cap_pad;
        d->cache_rope_cap_val = d->n_cap_valid;
        d->cache_rope_valid   = true;
    }

    /* 3. Single unified buffer U [n_tot, 3840]: alias directly into persistent T1 DMA-BUF
     *    when DSP is active (ZERO host U/x_img allocs & ZERO noise_ref<->layers copies!),
     *    sized to max(noise_ref(n_img_pad), layers(n_tot)) because ffn_c switches at 1536
     *    so need_t1(n_img_pad) can exceed need_t1(n_tot)! */
    float *U_heap = NULL;
    float *U      = NULL;
    if (d->rpc) {
        const size_t need_layers = ming_calc_t1_layout(d->file, d->layers, d->n_layers, n_tot, true,
                                                       NULL, NULL, NULL, NULL,
                                                       NULL, NULL, NULL, NULL,
                                                       NULL, NULL, NULL, NULL, NULL);
        const size_t need_nref   = ming_calc_t1_layout(d->file, d->noise_ref, MING_DIT_N_REFINER, n_img_pad, true,
                                                       NULL, NULL, NULL, NULL,
                                                       NULL, NULL, NULL, NULL,
                                                       NULL, NULL, NULL, NULL, NULL);
        const size_t need_t1     = (need_layers > need_nref) ? need_layers : need_nref;
        if (ming_ensure_t1_buf(d, need_t1)) {
            U = (float *)d->dsp_t1_buf; /* off_x == 0u; pre-sized for both noise_ref & layers */
        }
    }
    if (!U) {
        U_heap = (float *)malloc((size_t)n_tot * MING_DIT_DIM * sizeof(float));
        if (!U_heap) return Q4_IMG_ERR_OOM;
        U = U_heap;
    }

    float *patches = (float *)malloc((size_t)n_img * MING_DIT_PATCH_DIM * sizeof(float));
    if (!patches) {
        free(U_heap);
        return Q4_IMG_ERR_OOM;
    }
    for (uint32_t f = 0u; f < n_frames; f++) {
        const float *f_lat = (f < eff_g) ? (latents_gchw + (size_t)f * 16u * lat_sp) : d->ref_latent_chw;
        for (uint32_t py = 0u; py < hp; py++) {
            for (uint32_t px = 0u; px < wp; px++) {
                const uint32_t tok = f * n_img_frame + py * wp + px;
                float *dst = patches + (size_t)tok * MING_DIT_PATCH_DIM;
                for (uint32_t dy = 0u; dy < 2u; dy++) {
                    for (uint32_t dx = 0u; dx < 2u; dx++) {
                        const size_t pos2d = (size_t)(py * 2u + dy) * w_lat + (size_t)(px * 2u + dx);
                        float *sub = dst + (size_t)(dy * 2u + dx) * 16u;
                        for (uint32_t c = 0u; c < 16u; c++) {
                            sub[c] = f_lat[(size_t)c * lat_sp + pos2d];
                        }
                    }
                }
            }
        }
    }
    q4_img_gemm_f32_mt(patches, d->x_emb_w, d->x_emb_b, U,
                       n_img, MING_DIT_DIM, MING_DIT_PATCH_DIM, MING_DIT_DIM, false);
    free(patches);

    /* Ming-Image-0.2-Design-Layer: inject learnable x_pad_token into inner-pad slots
     * [n_img..n_img_pad-1] when present; zero-fill when absent (bit-identical). */
    if (d->x_pad_token) {
        for (uint32_t tok = n_img; tok < n_img_pad; tok++) {
            memcpy(U + (size_t)tok * MING_DIT_DIM, d->x_pad_token, MING_DIT_DIM * sizeof(float));
        }
    } else if (n_img < n_img_pad) {
        memset(U + (size_t)n_img * MING_DIT_DIM, 0, (size_t)(n_img_pad - n_img) * MING_DIT_DIM * sizeof(float));
    }
    d->glue_ms += (double)(q4_img_now_ns() - tg0) * 1e-6;

    /* 4. Run 2-layer noise_refiner (blk=2000..2001, WITH AdaLN) in-place on U[0..n_img_pad-1] */
    int rc = run_ming_s3_sequence(d, d->noise_ref, MING_DIT_N_REFINER,
                                  U, n_img_pad, t_emb, d->cache_icos, d->cache_isin, d->cache_imask,
                                  false, 0u, step_idx, total_steps, io_pcycles);
    if (rc != Q4_IMG_OK) {
        if (d->dsp_t1_dirty_poison) ming_free_t1_buf(d);
        free(U_heap);
        return rc;
    }

    /* 5. Append cached refined caption directly into U[n_img_pad..n_tot-1] (0 image copy!) */
    const uint64_t tg1 = q4_img_now_ns();
    memcpy(U + (size_t)n_img_pad * MING_DIT_DIM, d->cap_refined,
           (size_t)n_cap_pad * MING_DIT_DIM * sizeof(float));
    d->glue_ms += (double)(q4_img_now_ns() - tg1) * 1e-6;

    /* 6. Run main S3-DiT layers (blk=0..n_layers-1; 30L) in-place on T1 with L2 residency.
     *    - Default path (tokcache disabled): single fused sequence; disables whole-image FBCache
     *      on F=2 reference edits (has_ref == true) and tracks strictly target-frame n_target_tok.
     *    - Opt-in Token-Selective path (tokcache_cfg.enabled && eff_g == 1 && n_layers >= 2):
     *      runs Block 0 full, classifies per-patch edge/Arabic-glyph/halo/drifting tokens vs
     *      converged flat background, fails closed on dense-edge/ref/non-finite/warmup/tail, and
     *      compacts ONLY active + caption tokens for blocks 1..n_layers-1 with zero UAF on T1. */
    if (d->tokcache_cfg.enabled && eff_g == 1u && d->n_layers >= 2u) {
        if (!d->tokcache_st_ready ||
            d->tokcache_st.hp != hp || d->tokcache_st.wp != wp ||
            d->tokcache_st.dim != MING_DIT_DIM) {
            q4_img_tokcache_state_free(&d->tokcache_st);
            d->tokcache_st_ready = false;
            if (q4_img_tokcache_state_init(&d->tokcache_st, hp, wp, MING_DIT_DIM) == Q4_IMG_OK) {
                d->tokcache_st_ready = true;
            }
        }
        const size_t tc_el = (size_t)n_target_tok * MING_DIT_DIM;
        float *tc_pre0  = d->tokcache_st_ready ? (float *)malloc(tc_el * sizeof(float)) : NULL;
        float *tc_post0 = d->tokcache_st_ready ? (float *)malloc(tc_el * sizeof(float)) : NULL;
        if (d->tokcache_st_ready && tc_pre0 && tc_post0) {
            (void)q4_img_tokcache_build_edge_mask_latent(latents_gchw, 16u, h_lat, w_lat,
                                                         NULL, &d->tokcache_cfg, false,
                                                         d->tokcache_st.edge_mask, NULL, NULL);
            memcpy(tc_pre0, U, tc_el * sizeof(float));
            /* Block 0 runs full sequence (n_blks == 1 -> flushes L2 cleanly before host reads!) */
            rc = run_ming_s3_sequence(d, &d->layers[0], 1u,
                                      U, n_tot, t_emb, d->cache_ucos, d->cache_usin, d->cache_umask,
                                      false, 0u, step_idx, total_steps, io_pcycles);
            if (rc == Q4_IMG_OK) {
                memcpy(tc_post0, U, tc_el * sizeof(float));
                /* Fail closed unconditionally when has_ref == true until a ref-frame-preserving
                 * gather exists, so F=2 reference tokens can never be dropped even if the caller
                 * enables allow_ref_edit_with_roi. */
                q4_img_tokcache_cfg_t eff_cfg = d->tokcache_cfg;
                if (has_ref) eff_cfg.allow_ref_edit_with_roi = false;
                (void)q4_img_tokcache_plan_step(&d->tokcache_st, &eff_cfg,
                                                tc_pre0, tc_post0, d->tokcache_st.edge_mask,
                                                step_idx, total_steps, has_ref,
                                                &d->tokcache_last_plan);
                if (d->tokcache_last_plan.use_selective) {
                    if (d->tokcache_st.n_active == 0u) {
                        /* All image tokens are converged background reuse: skip blocks 1..n_layers-1 */
                        float *u_out_buf = U_heap ? U_heap : (float *)malloc(tc_el * sizeof(float));
                        if (u_out_buf) {
                            if (!U_heap) {
                                U_heap = u_out_buf;
                                U      = U_heap;
                            }
                            rc = q4_img_tokcache_scatter_and_reuse(&d->tokcache_st, tc_post0,
                                                                   NULL, step_idx, U);
                        } else {
                            rc = run_ming_s3_sequence(d, &d->layers[1], d->n_layers - 1u,
                                                      U, n_tot, t_emb, d->cache_ucos, d->cache_usin, d->cache_umask,
                                                      false, 0u, step_idx, total_steps, io_pcycles);
                            if (rc == Q4_IMG_OK) {
                                (void)q4_img_tokcache_update_full(&d->tokcache_st, tc_pre0, tc_post0, U, step_idx);
                            }
                        }
                    } else {
                        const uint32_t rope_half = MING_DIT_HEAD_DIM / 2u;
                        float   *u_comp   = (float   *)malloc((size_t)n_tot * MING_DIT_DIM * sizeof(float));
                        float   *cos_comp = (float   *)malloc((size_t)n_tot * rope_half * sizeof(float));
                        float   *sin_comp = (float   *)malloc((size_t)n_tot * rope_half * sizeof(float));
                        uint8_t *msk_comp = (uint8_t *)malloc((size_t)n_tot);
                        /* Decouple final U output from d->dsp_t1_buf BEFORE running compacted sequence
                         * so any non-monotonic T1 resize (ffn_c switch at 1536) can NEVER alias/UAF U! */
                        float   *u_out_buf = U_heap ? U_heap : (float *)malloc(tc_el * sizeof(float));
                        if (u_comp && cos_comp && sin_comp && msk_comp && u_out_buf) {
                            uint32_t n_act_pad = 0u, n_comp_tot = 0u;
                            rc = q4_img_tokcache_gather_active(&d->tokcache_st, U,
                                                               d->cache_ucos, d->cache_usin, d->cache_umask,
                                                               n_img_pad, n_cap_pad, rope_half,
                                                               u_comp, cos_comp, sin_comp, msk_comp,
                                                               &n_act_pad, &n_comp_tot);
                            if (!U_heap) {
                                U_heap = u_out_buf;
                                U      = U_heap;
                            }
                            if (rc == Q4_IMG_OK) {
                                rc = run_ming_s3_sequence(d, &d->layers[1], d->n_layers - 1u,
                                                          u_comp, n_comp_tot, t_emb,
                                                          cos_comp, sin_comp, msk_comp,
                                                          false, 0u, step_idx, total_steps, io_pcycles);
                            }
                            if (rc == Q4_IMG_OK) {
                                rc = q4_img_tokcache_scatter_and_reuse(&d->tokcache_st, tc_post0,
                                                                       u_comp, step_idx, U);
                            }
                        } else {
                            if (!U_heap) free(u_out_buf);
                            /* OOM fallback: fail closed to exact full compute on remaining blocks */
                            rc = run_ming_s3_sequence(d, &d->layers[1], d->n_layers - 1u,
                                                      U, n_tot, t_emb, d->cache_ucos, d->cache_usin, d->cache_umask,
                                                      false, 0u, step_idx, total_steps, io_pcycles);
                            if (rc == Q4_IMG_OK) {
                                (void)q4_img_tokcache_update_full(&d->tokcache_st, tc_pre0, tc_post0, U, step_idx);
                            }
                        }
                        free(msk_comp);
                        free(sin_comp);
                        free(cos_comp);
                        free(u_comp);
                    }
                } else {
                    rc = run_ming_s3_sequence(d, &d->layers[1], d->n_layers - 1u,
                                              U, n_tot, t_emb, d->cache_ucos, d->cache_usin, d->cache_umask,
                                              false, 0u, step_idx, total_steps, io_pcycles);
                    if (rc == Q4_IMG_OK) {
                        (void)q4_img_tokcache_update_full(&d->tokcache_st, tc_pre0, tc_post0, U, step_idx);
                    }
                }
            }
            free(tc_post0);
            free(tc_pre0);
        } else {
            free(tc_post0);
            free(tc_pre0);
            rc = run_ming_s3_sequence(d, d->layers, d->n_layers,
                                      U, n_tot, t_emb, d->cache_ucos, d->cache_usin, d->cache_umask,
                                      false, 0u, step_idx, total_steps, io_pcycles);
        }
    } else {
        rc = run_ming_s3_sequence(d, d->layers, d->n_layers,
                                  U, n_tot, t_emb, d->cache_ucos, d->cache_usin, d->cache_umask,
                                  !has_ref, n_target_tok, step_idx, total_steps, io_pcycles);
    }
    if (rc != Q4_IMG_OK) {
        if (d->dsp_t1_dirty_poison) ming_free_t1_buf(d);
        free(U_heap);
        return rc;
    }

    /* 7. all_final_layer.2-1 on target layer frames 0..eff_g-1 U[0..n_target_tok-1]
     *    + unpatchify + velocity flip into out_vpred_gchw[g * 16 * lat_sp] */
    const uint64_t tg2 = q4_img_now_ns();
    float t_silu[MING_DIT_T_DIM];
    memcpy(t_silu, t_emb, sizeof(t_silu));
    q4_img_silu_inplace(t_silu, MING_DIT_T_DIM);

    float f_scale[MING_DIT_DIM];
    q4_img_gemm_f32_mt(t_silu, d->final_adaln_w, d->final_adaln_b, f_scale,
                       1u, MING_DIT_DIM, MING_DIT_T_DIM, MING_DIT_DIM, false);
    for (uint32_t i = 0u; i < MING_DIT_DIM; i++) f_scale[i] += 1.0f;

    float *u_norm = (float *)malloc((size_t)n_target_tok * MING_DIT_DIM * sizeof(float));
    float *p_out  = (float *)malloc((size_t)n_target_tok * MING_DIT_PATCH_DIM * sizeof(float));
    if (!u_norm || !p_out) {
        free(u_norm); free(p_out); free(U_heap);
        return Q4_IMG_ERR_OOM;
    }
    q4_img_layernorm_noaffine_rows(U, u_norm, n_target_tok, MING_DIT_DIM, MING_DIT_FINAL_EPS);
    free(U_heap);
    for (uint32_t t = 0u; t < n_target_tok; t++) {
        float *ur = u_norm + (size_t)t * MING_DIT_DIM;
        for (uint32_t i = 0u; i < MING_DIT_DIM; i++) ur[i] *= f_scale[i];
    }
    q4_img_gemm_f32_mt(u_norm, d->final_lin_w, d->final_lin_b, p_out,
                       n_target_tok, MING_DIT_PATCH_DIM, MING_DIT_DIM, MING_DIT_PATCH_DIM, false);
    free(u_norm);

    for (uint32_t g = 0u; g < eff_g; g++) {
        float *dst_layer = out_vpred_gchw + (size_t)g * 16u * lat_sp;
        for (uint32_t py = 0u; py < hp; py++) {
            for (uint32_t px = 0u; px < wp; px++) {
                const uint32_t tok = g * n_img_frame + py * wp + px;
                const float *src = p_out + (size_t)tok * MING_DIT_PATCH_DIM;
                for (uint32_t dy = 0u; dy < 2u; dy++) {
                    for (uint32_t dx = 0u; dx < 2u; dx++) {
                        const size_t pos2d = (size_t)(py * 2u + dy) * w_lat + (size_t)(px * 2u + dx);
                        const float *sub = src + (size_t)(dy * 2u + dx) * 16u;
                        for (uint32_t c = 0u; c < 16u; c++) {
                            dst_layer[(size_t)c * lat_sp + pos2d] = -sub[c];
                        }
                    }
                }
            }
        }
    }
    free(p_out);
    d->glue_ms += (double)(q4_img_now_ns() - tg2) * 1e-6;
    return Q4_IMG_OK;
}

int q4_img_ming_dit_step_vpred_ex(q4_img_ming_dit_t *d,
                                  const float *latents_chw, /* [16, h_lat, w_lat] */
                                  uint32_t h_lat,
                                  uint32_t w_lat,
                                  float sigma,
                                  uint32_t step_idx,
                                  uint32_t total_steps,
                                  float *out_vpred_chw,     /* [16, h_lat, w_lat] */
                                  uint64_t *io_pcycles) {
    return q4_img_ming_dit_step_vpred_layers(d, latents_chw, 1u, h_lat, w_lat, sigma,
                                             step_idx, total_steps, out_vpred_chw, io_pcycles);
}

int q4_img_ming_dit_step_vpred(q4_img_ming_dit_t *d,
                               const float *latents_chw,
                               uint32_t h_lat,
                               uint32_t w_lat,
                               float sigma,
                               float *out_vpred_chw,
                               uint64_t *io_pcycles) {
    return q4_img_ming_dit_step_vpred_ex(d, latents_chw, h_lat, w_lat, sigma,
                                         0u, 1u, out_vpred_chw, io_pcycles);
}

int q4_img_ming_dit_run_single_block_test(q4_img_ming_dit_t *d,
                                          int16_t blk_id,
                                          float *X_io,
                                          uint32_t n_tok,
                                          float sigma,
                                          const float *pos_3,
                                          const uint8_t *mask,
                                          uint64_t *io_pcycles) {
    if (!d || !X_io || !pos_3 || n_tok == 0u) return Q4_IMG_ERR_ARG;
    const ming_blk_indices_t *bi = NULL;
    if (blk_id >= 0 && blk_id < (int16_t)MING_DIT_N_LAYERS) bi = &d->layers[blk_id];
    else if (blk_id >= 1000 && blk_id < 1000 + (int16_t)MING_DIT_N_REFINER) bi = &d->ctx_ref[blk_id - 1000];
    else if (blk_id >= 2000 && blk_id < 2000 + (int16_t)MING_DIT_N_REFINER) bi = &d->noise_ref[blk_id - 2000];
    else return Q4_IMG_ERR_ARG;

    float t_emb[MING_DIT_T_DIM];
    if (bi->has_adaln) compute_timestep_emb(d, sigma, t_emb);

    float *rcos = NULL, *rsin = NULL;
    int rc = build_ming_3d_rope(pos_3, n_tok, &rcos, &rsin);
    if (rc != Q4_IMG_OK) return rc;
    rc = run_ming_s3_sequence(d, bi, 1u, X_io, n_tok, bi->has_adaln ? t_emb : NULL,
                              rcos, rsin, mask, false, 0u, 0u, 1u, io_pcycles);
    free(rcos);
    free(rsin);
    return rc;
}

void q4_img_ming_dit_get_timing(const q4_img_ming_dit_t *d, q4_img_dit_timing_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!d) return;
    out->io_ms         = d->io_ms;
    out->dsp_ms        = d->dsp_ms;
    out->glue_ms       = d->glue_ms;
    out->cached_blocks = d->cached_blocks;
    out->fbcache_hits  = d->fb_hits;
}

void q4_img_ming_dit_get_stream_stats(const q4_img_ming_dit_t *d, q4_img_stream_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!d) return;
    out->bytes_read         = d->io.bytes_read;
    out->peak_staging_bytes = d->peak_staging_bytes;
    out->odirect_active     = (d->file && d->file->odirect_ok);
    out->dma40_active       = d->dma40_active;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
