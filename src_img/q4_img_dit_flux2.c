/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_dit_flux2.c — Real 25-Block FLUX.2-klein-4B DiT Forward Pass
 *
 * Implements exact upstream Apache-2.0 black-forest-labs/FLUX.2-klein-4B
 * (Flux2Transformer2DModel) over Q8_G64+FWHT64 & pinned BF16 .q4img packs (#1169):
 *   - Timestep embedding: t_in = sigma * 1000.0 (NO 1-sigma!), sinusoidal
 *     [cos || sin] (flip_sin_to_cos=True), linear_2(SiLU(linear_1(t_proj))), 0 biases.
 *   - Global shared modulations: Flux2Modulation applies SiLU(temb) BEFORE linear:
 *       mod_img [18432], mod_txt [18432], mod_sgl [9216], final_adaln [6144].
 *   - 4D interleaved mRoPE: axes=[32,32,32,32], theta=2000.0, is_neox=0,
 *     joint sequence order [txt || img (|| ref_0 || ref_1 ...)] with
 *     txt=(0,0,0,l), img=(0,h,w,0), ref_i=(10+10*i,h,w,0).
 *   - 5 double-stream blocks (q4_img_fastrpc_double_block + chunked HMX/CPU fallback).
 *   - 20 single-stream blocks (q4_img_fastrpc_single_block + chunked HMX/CPU fallback).
 *   - Slice target image tokens [n_txt .. n_txt + n_img - 1] -> AdaLayerNormContinuous
 *     with scale = emb[0:3072], shift = emb[3072:6144] (scale FIRST!) -> proj_out.
 *   - Dedicated 2-slab dma40 async O_DIRECT ping-pong + lmkd-safe anonymous mmap
 *     RAM cache (>= 2.00 GiB MemAvailable floor; <= 600 MiB peak on 12 GB phones).
 *   - FBCache strictly OFF (4-step distilled schedule).
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#define FLUX2_DIT_DIM           3072u
#define FLUX2_DIT_MLP_DIM       9216u
#define FLUX2_DIT_HEADS         24u
#define FLUX2_DIT_HEAD_DIM      128u
#define FLUX2_DIT_IN_CH         128u
#define FLUX2_DIT_TXT_DIM       7680u
#define FLUX2_DIT_T_DIM         256u
#define FLUX2_DIT_N_DOUBLE      5u
#define FLUX2_DIT_N_SINGLE      20u
#define FLUX2_DIT_CACHE_SLOTS   (FLUX2_DIT_N_DOUBLE + FLUX2_DIT_N_SINGLE) /* 25 */
#define FLUX2_DIT_MOD_FLOATS    (17u * FLUX2_DIT_DIM) /* 6H+6H+3H+2H = 52,224 */
#define FLUX2_DIT_MAX_PRE_STEPS 64u
#define FLUX2_DIT_NORM_EPS      1e-6f
#define FLUX2_DIT_ROPE_THETA    2000.0
#define FLUX2_DIT_OS_RESERVE    (2000ULL * 1024ULL * 1024ULL) /* 2.00 GiB lmkd floor */

typedef struct flux2_dbl_idx {
    int32_t  cache_id; /* 0..4 */
    uint32_t img_qkv, img_proj, img_mlp_up, img_mlp_down, img_q_norm, img_k_norm;
    uint32_t txt_qkv, txt_proj, txt_mlp_up, txt_mlp_down, txt_q_norm, txt_k_norm;
    uint64_t span_off;
    size_t   span_bytes;
} flux2_dbl_idx_t;

typedef struct flux2_sgl_idx {
    int32_t  cache_id; /* 5..24 */
    uint32_t linear1, linear2, q_norm, k_norm;
    uint64_t span_off;
    size_t   span_bytes;
} flux2_sgl_idx_t;

typedef struct flux2_slab {
    void    *host;
    int32_t  fd;
    uint64_t dsp_va;
    size_t   cap;
    bool     is_va40;
    bool     mapped;
} flux2_slab_t;

typedef struct flux2_ram_slot {
    void  *ptr;
    size_t cap;
    bool   loaded;
} flux2_ram_slot_t;

typedef struct flux2_io {
    pthread_mutex_t      mu;
    pthread_cond_t       job_cv;
    pthread_cond_t       done_cv;
    pthread_t            th;
    bool                 initialized;
    bool                 running;
    bool                 stop;
    bool                 busy;
    bool                 has_job;
    const q4_img_file_t *job_file;
    q4_img_fastrpc_t    *job_rpc;
    const void          *job_ram_src;
    void                *job_ram_fill;
    uint64_t             job_off;
    size_t               job_bytes;
    void                *job_dst;
    int32_t              job_dst_fd;
    bool                 job_alloc_dmabuf;
    /* Result of background alloc_host_dmabuf + O_DIRECT read (mapped on main thread!) */
    q4_img_fastrpc_t    *out_alloc_rpc;
    void                *out_alloc_ptr;
    int32_t              out_alloc_fd;
    size_t               out_alloc_cap;
    bool                 out_alloc_failed;
    int                  last_rc;
    uint64_t             bytes_read;
} flux2_io_t;

typedef struct flux2_ref_item {
    float   *tokens; /* [h*w, 3072] projected via img_in */
    uint32_t h;
    uint32_t w;
} flux2_ref_item_t;

struct q4_img_flux2_dit {
    const q4_img_file_t *file;
    q4_img_fastrpc_t    *rpc;

    /* Global tensor indices (block_id == -1) */
    uint32_t idx_img_in;
    uint32_t idx_txt_in;
    uint32_t idx_time0;
    uint32_t idx_time1;
    uint32_t idx_mod_img;
    uint32_t idx_mod_txt;
    uint32_t idx_mod_sgl;
    uint32_t idx_final_adaln;
    uint32_t idx_final_lin;

    /* Minimal pinned globals: img_in (1.5 MiB) + final_lin (1.5 MiB) eager;
     * time0/time1 BF16 (19.5 MiB) lazy-loaded only when pre_mods misses! */
    float    *img_in_w;    /* [3072, 128]  1.5 MiB */
    float    *final_lin_w; /* [128, 3072]  1.5 MiB */
    uint16_t *time0_bf16;  /* [3072, 256]  1.5 MiB (lazy) */
    uint16_t *time1_bf16;  /* [3072, 3072] 18.0 MiB (lazy) */

    /* Precomputed per-step modulation table (~816 KiB for 4 steps; 0 MiB steady mod weights!) */
    float    pre_sigmas[FLUX2_DIT_MAX_PRE_STEPS];
    uint32_t pre_n_steps;
    float   *pre_mods; /* [pre_n_steps, FLUX2_DIT_MOD_FLOATS] */

    /* Cached 4D mRoPE tables (recomputed/uploaded ONCE across all denoising steps!) */
    float   *rope_cos;
    float   *rope_sin;
    uint32_t rope_n_txt;
    uint32_t rope_h_lat;
    uint32_t rope_w_lat;
    uint32_t rope_n_refs;
    uint32_t rope_n_tot;
    bool     rope_t1_synced;

    flux2_dbl_idx_t dbl[FLUX2_DIT_N_DOUBLE];
    flux2_sgl_idx_t sgl[FLUX2_DIT_N_SINGLE];
    size_t          max_span_bytes;

    /* Cached projected text tokens [n_txt, 3072] */
    float   *txt_proj;
    uint32_t n_txt;

    /* Optional multi-reference photo-edit tokens (mRoPE axis0 = 10 + 10*i) */
    flux2_ref_item_t *refs;
    uint32_t          n_refs;

    /* Direct dma40 per-block cache (25 <= 32 ext_maps, 0-copy on steps 1..3!) +
     * lazy 2-slab dma40 ping-pong + anonymous mmap fallback for 12 GB / CPU-ref! */
    flux2_io_t       io;
    flux2_slab_t     dma_cache[FLUX2_DIT_CACHE_SLOTS];
    bool             dma_cache_loaded[FLUX2_DIT_CACHE_SLOTS];
    bool             dma_cache_exhausted;
    flux2_slab_t     ping[2];
    flux2_ram_slot_t ram_cache[FLUX2_DIT_CACHE_SLOTS];
    int32_t          cache_budget_mb; /* 0: auto lmkd-safe, <0: off, >0: explicit MiB cap */
    uint64_t         cache_bytes_used;
    uint32_t         cached_blocks;
    bool             cache_exhausted;

    /* Reusable 32-bit T1 activation+scratch buffer for fused double/single DSP calls */
    void    *dsp_t1_buf;
    int32_t  dsp_t1_fd;
    uint64_t dsp_t1_va;
    size_t   dsp_t1_cap;
    bool     dsp_t1_va40;
    bool     dsp_t1_failed;
    bool     dsp_t1_dirty_poison;

    /* Telemetry & init RAM snapshot for <10 GB auto Path-A-strict budgeting (#2020) */
    uint64_t init_mem_total_bytes;
    uint64_t init_mem_avail_bytes;
    double   io_ms;
    double   dsp_ms;
    double   glue_ms;
    uint64_t peak_staging_bytes;
    bool     dma40_active;
};

/* =========================================================================
 * 1. Public Math Helper: AdaLayerNormContinuous (scale FIRST, shift SECOND!)
 * ========================================================================= */

typedef struct f2_adaln_ss_job {
    float       *y;
    const float *scale;
    const float *shift;
    uint32_t     n_tok;
    uint32_t     dim;
} f2_adaln_ss_job_t;

static void f2_adaln_ss_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_adaln_ss_job_t *j = (const f2_adaln_ss_job_t *)arg;
    const uint32_t t0 = (uint32_t)(((uint64_t)j->n_tok * tid) / nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)j->n_tok * (tid + 1u)) / nt);
    const uint32_t dim = j->dim;
    const float *scale = j->scale;
    const float *shift = j->shift;
#if defined(__aarch64__)
    const float32x4_t v_one = vdupq_n_f32(1.0f);
#endif
    for (uint32_t t = t0; t < t1; t++) {
        float *yr = j->y + (size_t)t * dim;
        uint32_t d = 0u;
#if defined(__aarch64__)
        for (; d + 4u <= dim; d += 4u) {
            float32x4_t vy = vld1q_f32(yr + d);
            float32x4_t vs = vaddq_f32(v_one, vld1q_f32(scale + d));
            float32x4_t vb = vld1q_f32(shift + d);
            vst1q_f32(yr + d, vfmaq_f32(vb, vy, vs));
        }
#endif
        for (; d < dim; d++) {
            yr[d] = yr[d] * (1.0f + scale[d]) + shift[d];
        }
    }
}

void q4_img_flux2_adaln_continuous_f32(const float *x,
                                       const float *emb_2d,
                                       float *y,
                                       uint32_t n_tok,
                                       uint32_t dim,
                                       float eps) {
    if (!x || !emb_2d || !y || n_tok == 0u || dim == 0u) return;
    if (eps <= 0.0f) eps = FLUX2_DIT_NORM_EPS;
    /* #1169 §1.3: AdaLayerNormContinuous splits [scale, shift] = emb.chunk(2, dim=-1)! */
    const float *scale = emb_2d;
    const float *shift = emb_2d + dim;
    q4_img_layernorm_noaffine_rows(x, y, n_tok, dim, eps);
    f2_adaln_ss_job_t job = { y, scale, shift, n_tok, dim };
    q4_img_parallel_run((n_tok >= 32u) ? 8u : 1u, f2_adaln_ss_worker, &job);
}

/* =========================================================================
 * 2. Slab, Direct DMA-BUF Cache, mmap Fallback & Async O_DIRECT Helpers
 * ========================================================================= */

static size_t f2_align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static void f2_slab_init(flux2_slab_t *s) {
    memset(s, 0, sizeof(*s));
    s->fd = -1;
}

static void f2_slab_free(q4_img_flux2_dit_t *d, flux2_slab_t *s) {
    if (!s || !s->host) return;
    if (d->rpc) {
        if (s->mapped) {
            q4_img_fastrpc_free_buf(d->rpc, s->host, s->fd, s->cap, s->is_va40);
        } else {
            q4_img_fastrpc_free_host_dmabuf(d->rpc, s->host, s->fd);
        }
    } else {
        free(s->host);
    }
    f2_slab_init(s);
}

static int f2_slab_ensure(q4_img_flux2_dit_t *d, flux2_slab_t *s, size_t need_bytes) {
    const size_t al = f2_align_up(need_bytes, 4096u);
    if (s->host && s->cap >= al) return Q4_IMG_OK;
    if (s->host) f2_slab_free(d, s);
    if (d->rpc) {
        int rc = q4_img_fastrpc_alloc_buf(d->rpc, al, true, &s->host, &s->fd, &s->dsp_va, &s->is_va40);
        if (rc != Q4_IMG_OK || !s->host) return (rc != Q4_IMG_OK) ? rc : Q4_IMG_ERR_OOM;
        s->cap    = al;
        s->mapped = true;
        if (s->is_va40) d->dma40_active = true;
    } else {
        if (posix_memalign(&s->host, 4096u, al) != 0 || !s->host) return Q4_IMG_ERR_OOM;
        s->cap    = al;
        s->mapped = false;
    }
    return Q4_IMG_OK;
}

static void f2_update_peak_staging(q4_img_flux2_dit_t *d) {
    const uint64_t live = d->cache_bytes_used + (uint64_t)d->ping[0].cap + (uint64_t)d->ping[1].cap;
    if (live > d->peak_staging_bytes) d->peak_staging_bytes = live;
}

static void f2_ram_free(flux2_ram_slot_t *rs) {
    if (!rs || !rs->ptr) return;
    (void)munmap(rs->ptr, rs->cap);
    rs->ptr    = NULL;
    rs->cap    = 0u;
    rs->loaded = false;
}

static bool f2_ram_alloc(flux2_ram_slot_t *rs, size_t need_bytes) {
    const size_t al = f2_align_up(need_bytes, 4096u);
    if (rs->ptr && rs->cap >= al) return true;
    f2_ram_free(rs);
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

typedef struct f2_mcpy_job {
    uint8_t       *dst;
    const uint8_t *src;
    size_t         len;
} f2_mcpy_job_t;

static void f2_mcpy_par_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_mcpy_job_t *j = (const f2_mcpy_job_t *)arg;
    const size_t chunk = (j->len / nt) & ~(size_t)4095u;
    const size_t off   = (size_t)tid * chunk;
    const size_t len   = (tid + 1u == nt) ? (j->len - off) : chunk;
    if (len > 0u) memcpy(j->dst + off, j->src + off, len);
}

static void f2_parallel_memcpy(void *dst, const void *src, size_t n) {
    if (n < 16u * 1024u * 1024u) {
        memcpy(dst, src, n);
        return;
    }
    f2_mcpy_job_t job = { (uint8_t *)dst, (const uint8_t *)src, n };
    q4_img_parallel_run(4u, f2_mcpy_par_worker, &job);
}

static void f2_io_exec_job(const q4_img_file_t *f,
                           q4_img_fastrpc_t *rpc,
                           const void *rsrc,
                           void *rfill,
                           uint64_t off,
                           size_t bytes,
                           void *dst,
                           int32_t dst_fd,
                           bool alloc_dmabuf,
                           void **out_ptr,
                           int32_t *out_fd,
                           size_t *out_cap,
                           bool *out_alloc_failed,
                           uint64_t *out_ufs_bytes,
                           int *out_rc) {
    *out_ptr          = NULL;
    *out_fd           = -1;
    *out_cap          = 0u;
    *out_alloc_failed = false;
    *out_ufs_bytes    = 0ULL;
    int rc            = Q4_IMG_OK;

    if (alloc_dmabuf) {
        const size_t al = f2_align_up(bytes, 4096u);
        void   *ap  = NULL;
        int32_t afd = -1;
        if (q4_img_fastrpc_alloc_host_dmabuf(rpc, al, &ap, &afd) == Q4_IMG_OK && ap && afd >= 0) {
            rc = q4_img_file_read_direct(f, off, ap, bytes);
            if (rc == Q4_IMG_OK) {
                q4_img_fastrpc_sync_dmabuf_write(afd);
                *out_ptr       = ap;
                *out_fd        = afd;
                *out_cap       = al;
                *out_ufs_bytes = (uint64_t)bytes;
            } else {
                q4_img_fastrpc_free_host_dmabuf(rpc, ap, afd);
            }
        } else {
            /* Graceful OOM/ION-cap signal: main thread falls back to ping slab! */
            *out_alloc_failed = true;
            rc = Q4_IMG_OK;
        }
    } else if (rsrc) {
        f2_parallel_memcpy(dst, rsrc, bytes);
        q4_img_fastrpc_sync_dmabuf_write(dst_fd);
    } else if (rfill) {
        /* Anonymous mmap rfill is NOT VM_PFNMAP -> direct 0-bounce O_DIRECT! */
        rc = q4_img_file_read_direct(f, off, rfill, bytes);
        if (rc == Q4_IMG_OK) {
            *out_ufs_bytes = (uint64_t)bytes;
            f2_parallel_memcpy(dst, rfill, bytes);
            q4_img_fastrpc_sync_dmabuf_write(dst_fd);
        }
    } else {
        rc = q4_img_file_read_direct(f, off, dst, bytes);
        if (rc == Q4_IMG_OK) {
            *out_ufs_bytes = (uint64_t)bytes;
            q4_img_fastrpc_sync_dmabuf_write(dst_fd);
        }
    }
    *out_rc = rc;
}

static void *f2_io_thread(void *arg) {
    flux2_io_t *io = (flux2_io_t *)arg;
    for (;;) {
        pthread_mutex_lock(&io->mu);
        while (!io->stop && !io->has_job) pthread_cond_wait(&io->job_cv, &io->mu);
        if (io->stop) { pthread_mutex_unlock(&io->mu); break; }
        const q4_img_file_t *f            = io->job_file;
        q4_img_fastrpc_t    *rpc          = io->job_rpc;
        const void          *rsrc         = io->job_ram_src;
        void                *rfill        = io->job_ram_fill;
        uint64_t             off          = io->job_off;
        size_t               bytes        = io->job_bytes;
        void                *dst          = io->job_dst;
        int32_t              dst_fd       = io->job_dst_fd;
        bool                 alloc_dmabuf = io->job_alloc_dmabuf;
        io->has_job = false;
        pthread_mutex_unlock(&io->mu);

        void    *ap = NULL;
        int32_t  afd = -1;
        size_t   acap = 0u;
        bool     afail = false;
        uint64_t ufs_b = 0ULL;
        int      rc = Q4_IMG_OK;
        f2_io_exec_job(f, rpc, rsrc, rfill, off, bytes, dst, dst_fd, alloc_dmabuf,
                       &ap, &afd, &acap, &afail, &ufs_b, &rc);

        pthread_mutex_lock(&io->mu);
        io->bytes_read       += ufs_b;
        io->out_alloc_rpc     = rpc;
        io->out_alloc_ptr     = ap;
        io->out_alloc_fd      = afd;
        io->out_alloc_cap     = acap;
        io->out_alloc_failed  = afail;
        io->last_rc           = rc;
        io->busy              = false;
        pthread_cond_broadcast(&io->done_cv);
        pthread_mutex_unlock(&io->mu);
    }
    return NULL;
}

static void f2_io_init(flux2_io_t *io) {
    memset(io, 0, sizeof(*io));
    io->job_dst_fd   = -1;
    io->out_alloc_fd = -1;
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
    if (pthread_create(&io->th, NULL, f2_io_thread, io) == 0) io->running = true;
}

static void f2_io_destroy(flux2_io_t *io) {
    if (!io) return;
    if (io->initialized && io->running) {
        pthread_mutex_lock(&io->mu);
        io->stop = true;
        pthread_cond_broadcast(&io->job_cv);
        pthread_mutex_unlock(&io->mu);
        pthread_join(io->th, NULL);
        io->running = false;
    }
    if (io->out_alloc_ptr) {
        q4_img_fastrpc_free_host_dmabuf(io->out_alloc_rpc, io->out_alloc_ptr, io->out_alloc_fd);
        io->out_alloc_ptr = NULL;
        io->out_alloc_fd  = -1;
        io->out_alloc_cap = 0u;
    }
    if (io->initialized) {
        pthread_cond_destroy(&io->job_cv);
        pthread_cond_destroy(&io->done_cv);
        pthread_mutex_destroy(&io->mu);
        io->initialized = false;
    }
}

static int f2_io_wait_ex(flux2_io_t *io, void **out_ptr, int32_t *out_fd,
                         size_t *out_cap, bool *out_alloc_failed) {
    if (out_ptr)          *out_ptr          = NULL;
    if (out_fd)           *out_fd           = -1;
    if (out_cap)          *out_cap          = 0u;
    if (out_alloc_failed) *out_alloc_failed = false;

    if (io->running) {
        pthread_mutex_lock(&io->mu);
        while (io->busy) pthread_cond_wait(&io->done_cv, &io->mu);
    }
    int rc = io->last_rc;
    if (io->out_alloc_ptr) {
        if (out_ptr) {
            *out_ptr = io->out_alloc_ptr;
            if (out_fd)  *out_fd  = io->out_alloc_fd;
            if (out_cap) *out_cap = io->out_alloc_cap;
        } else {
            /* Caller discarded unconsumed alloc (e.g. error/abort): release cleanly! */
            q4_img_fastrpc_free_host_dmabuf(io->out_alloc_rpc, io->out_alloc_ptr, io->out_alloc_fd);
        }
        io->out_alloc_ptr = NULL;
        io->out_alloc_fd  = -1;
        io->out_alloc_cap = 0u;
    }
    if (out_alloc_failed) *out_alloc_failed = io->out_alloc_failed;
    io->out_alloc_failed = false;
    if (io->running) pthread_mutex_unlock(&io->mu);
    return rc;
}

static int f2_io_start(flux2_io_t *io, const q4_img_file_t *f,
                       uint64_t off, size_t bytes, void *dst, int32_t dst_fd,
                       const void *ram_src, void *ram_fill) {
    if (!io->running) {
        void *ap = NULL; int32_t afd = -1; size_t acap = 0u; bool afail = false;
        uint64_t ufs_b = 0ULL; int rc = Q4_IMG_OK;
        f2_io_exec_job(f, NULL, ram_src, ram_fill, off, bytes, dst, dst_fd, false,
                       &ap, &afd, &acap, &afail, &ufs_b, &rc);
        io->bytes_read       += ufs_b;
        io->out_alloc_ptr     = NULL;
        io->out_alloc_fd      = -1;
        io->out_alloc_cap     = 0u;
        io->out_alloc_failed  = false;
        io->last_rc           = rc;
        return rc;
    }
    pthread_mutex_lock(&io->mu);
    while (io->busy) pthread_cond_wait(&io->done_cv, &io->mu);
    io->job_file         = f;
    io->job_rpc          = NULL;
    io->job_ram_src      = ram_src;
    io->job_ram_fill     = ram_fill;
    io->job_off          = off;
    io->job_bytes        = bytes;
    io->job_dst          = dst;
    io->job_dst_fd       = dst_fd;
    io->job_alloc_dmabuf = false;
    io->out_alloc_failed = false;
    io->last_rc          = Q4_IMG_OK;
    io->has_job          = true;
    io->busy             = true;
    pthread_cond_signal(&io->job_cv);
    pthread_mutex_unlock(&io->mu);
    return Q4_IMG_OK;
}

static int f2_io_start_alloc_dmabuf(flux2_io_t *io, q4_img_fastrpc_t *rpc,
                                    const q4_img_file_t *f, uint64_t off, size_t bytes) {
    if (!io->running) {
        void *ap = NULL; int32_t afd = -1; size_t acap = 0u; bool afail = false;
        uint64_t ufs_b = 0ULL; int rc = Q4_IMG_OK;
        f2_io_exec_job(f, rpc, NULL, NULL, off, bytes, NULL, -1, true,
                       &ap, &afd, &acap, &afail, &ufs_b, &rc);
        io->bytes_read       += ufs_b;
        io->out_alloc_rpc     = rpc;
        io->out_alloc_ptr     = ap;
        io->out_alloc_fd      = afd;
        io->out_alloc_cap     = acap;
        io->out_alloc_failed  = afail;
        io->last_rc           = rc;
        return rc;
    }
    pthread_mutex_lock(&io->mu);
    while (io->busy) pthread_cond_wait(&io->done_cv, &io->mu);
    io->job_file         = f;
    io->job_rpc          = rpc;
    io->job_ram_src      = NULL;
    io->job_ram_fill     = NULL;
    io->job_off          = off;
    io->job_bytes        = bytes;
    io->job_dst          = NULL;
    io->job_dst_fd       = -1;
    io->job_alloc_dmabuf = true;
    io->out_alloc_failed = false;
    io->last_rc          = Q4_IMG_OK;
    io->has_job          = true;
    io->busy             = true;
    pthread_cond_signal(&io->job_cv);
    pthread_mutex_unlock(&io->mu);
    return Q4_IMG_OK;
}

static bool f2_can_alloc_dma_slot(q4_img_flux2_dit_t *d, int32_t cid, size_t need_bytes) {
    if (cid < 0 || cid >= (int32_t)FLUX2_DIT_CACHE_SLOTS) return false;
    if (d->cache_budget_mb < 0 || d->dma_cache_exhausted) return false;
    if (q4_img_should_auto_path_a_strict(d->init_mem_total_bytes, d->init_mem_avail_bytes,
                                         d->cache_budget_mb)) {
        return false;
    }
    if (d->dma_cache[cid].host) return false;

    const size_t al = f2_align_up(need_bytes, 4096u);
    if (d->cache_budget_mb > 0) {
        const uint64_t cap = (uint64_t)d->cache_budget_mb * 1024ULL * 1024ULL;
        if (d->cache_bytes_used + al > cap) {
            d->dma_cache_exhausted = true;
            return false;
        }
    }
    const uint64_t avail = q4_img_mem_available_bytes();
    const uint64_t t1_res = d->dsp_t1_buf ? 0ULL : (280ULL * 1024ULL * 1024ULL);
    if (avail > 0ULL && avail < FLUX2_DIT_OS_RESERVE + t1_res + al) {
        d->dma_cache_exhausted = true;
        return false;
    }
    return true;
}

static void f2_maybe_alloc_ram_cache(q4_img_flux2_dit_t *d, int32_t cid, size_t need_bytes) {
    if (cid < 0 || cid >= (int32_t)FLUX2_DIT_CACHE_SLOTS) return;
    if (d->cache_budget_mb < 0 || d->cache_exhausted) return;
    if (q4_img_should_auto_path_a_strict(d->init_mem_total_bytes, d->init_mem_avail_bytes,
                                         d->cache_budget_mb)) {
        return;
    }
    if (d->ram_cache[cid].ptr || d->dma_cache[cid].host) return;

    const size_t al = f2_align_up(need_bytes, 4096u);
    if (d->cache_budget_mb > 0) {
        const uint64_t cap = (uint64_t)d->cache_budget_mb * 1024ULL * 1024ULL;
        if (d->cache_bytes_used + al > cap) { d->cache_exhausted = true; return; }
    }
    const uint64_t avail = q4_img_mem_available_bytes();
    if (avail > 0ULL && avail < FLUX2_DIT_OS_RESERVE + al) {
        d->cache_exhausted = true;
        return;
    }
    if (!f2_ram_alloc(&d->ram_cache[cid], al)) {
        d->cache_exhausted = true;
        return;
    }
    d->cache_bytes_used += al;
    d->cached_blocks++;
    f2_update_peak_staging(d);
}

/* =========================================================================
 * 3. Validation, Binding & Streaming BF16 MatVec (0-RAM Tight Mode!)
 * ========================================================================= */

static bool f2_is_bf16_1d(const q4_img_tensor_desc_t *td, uint32_t len) {
    return (td->qtype == (uint16_t)Q4_QT_BF16 && td->dims[0] == len &&
            td->byte_size == (uint64_t)len * sizeof(uint16_t));
}

static bool f2_is_qlinear(const q4_img_tensor_desc_t *td, uint32_t rows, uint32_t cols) {
    return (td->dims[0] == rows && td->dims[1] == cols &&
            (td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64 ||
             td->qtype == (uint16_t)Q4_QT_HVX_W4_G64 ||
             td->qtype == (uint16_t)Q4_IMG_QT_FP8_E4M3 ||
             td->qtype == (uint16_t)Q4_QT_BF16));
}

static int f2_load_bf16_raw_aligned(const q4_img_file_t *f, uint32_t idx,
                                    uint32_t rows, uint32_t cols, uint16_t **out) {
    *out = NULL;
    if (!f || idx >= f->tensor_count) return Q4_IMG_ERR_FORMAT;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    const size_t n_el = (size_t)rows * (size_t)cols;
    const size_t bytes = n_el * sizeof(uint16_t);
    if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != rows || td->dims[1] != cols ||
        td->byte_size != (uint64_t)bytes) {
        return Q4_IMG_ERR_FORMAT;
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 4096u, f2_align_up(bytes, 4096u)) != 0 || !raw) return Q4_IMG_ERR_OOM;
    int rc = q4_img_file_read_direct(f, td->file_offset, raw, bytes);
    if (rc != Q4_IMG_OK) { free(raw); return rc; }
    *out = (uint16_t *)raw;
    return Q4_IMG_OK;
}

static int f2_load_bf16_f32(const q4_img_file_t *f, uint32_t idx,
                            uint32_t rows, uint32_t cols, float **out) {
    *out = NULL;
    uint16_t *raw = NULL;
    int rc = f2_load_bf16_raw_aligned(f, idx, rows, cols, &raw);
    if (rc != Q4_IMG_OK) return rc;
    const size_t n_el = (size_t)rows * (size_t)cols;
    float *dst = (float *)malloc(n_el * sizeof(float));
    if (!dst) { free(raw); return Q4_IMG_ERR_OOM; }
    for (size_t i = 0u; i < n_el; i++) dst[i] = q4_img_bf16_to_f32(raw[i]);
    free(raw);
    *out = dst;
    return Q4_IMG_OK;
}

typedef struct f2_bf16_matvec_job {
    const uint16_t *w_bf16; /* [n_rows, K] */
    const float    *x;      /* [K] */
    float          *y;      /* [n_rows] */
    uint32_t        n_rows;
    uint32_t        K;
} f2_bf16_matvec_job_t;

static void f2_bf16_matvec_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_bf16_matvec_job_t *j = (const f2_bf16_matvec_job_t *)arg;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->n_rows * tid) / nt);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->n_rows * (tid + 1u)) / nt);
    if (r0 >= r1) return;
    q4_arm64_bf16_matvec_f32(j->w_bf16 + (size_t)r0 * j->K,
                             j->x, NULL, j->y + r0,
                             r1 - r0, j->K, 0u);
}

static void f2_bf16_matvec_buf(const uint16_t *w_bf16, uint32_t N, uint32_t K,
                               const float *x, float *y) {
    f2_bf16_matvec_job_t job = { w_bf16, x, y, N, K };
    q4_img_parallel_run((N >= 64u) ? 8u : 1u, f2_bf16_matvec_worker, &job);
}

typedef struct f2_bf16_matvec_multi_job {
    const uint16_t *w_bf16;     /* [n_rows, K] */
    const float    *x_steps;    /* [n_steps, K] */
    float          *y_steps;    /* [n_steps, y_stride] */
    uint32_t        n_steps;
    uint32_t        y_stride;
    uint32_t        y_row_off;  /* base offset within each step row */
    uint32_t        n_rows;
    uint32_t        K;
} f2_bf16_matvec_multi_job_t;

static void f2_bf16_matvec_multi_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_bf16_matvec_multi_job_t *j = (const f2_bf16_matvec_multi_job_t *)arg;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->n_rows * tid) / nt);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->n_rows * (tid + 1u)) / nt);
    if (r0 >= r1) return;
    const uint16_t *w_sub = j->w_bf16 + (size_t)r0 * j->K;
    const uint32_t  nr    = r1 - r0;
    for (uint32_t s = 0u; s < j->n_steps; s++) {
        q4_arm64_bf16_matvec_f32(w_sub,
                                 j->x_steps + (size_t)s * j->K,
                                 NULL,
                                 j->y_steps + (size_t)s * j->y_stride + j->y_row_off + r0,
                                 nr, j->K, 0u);
    }
}

/* Stream a BF16 modulation weight ONCE in 6 MiB O_DIRECT chunks across all n_steps! */
static int f2_stream_mod_multi(const q4_img_file_t *f, uint32_t tidx,
                               const float *temb_silu_steps, uint32_t n_steps,
                               float *pre_mods, uint32_t dst_row_off,
                               uint16_t *chunk_buf, uint32_t chunk_rows) {
    const q4_img_tensor_desc_t *td = &f->tensors[tidx];
    const uint32_t N = td->dims[0], K = td->dims[1];
    for (uint32_t r0 = 0u; r0 < N; r0 += chunk_rows) {
        const uint32_t nr = (r0 + chunk_rows <= N) ? chunk_rows : (N - r0);
        int rc = q4_img_file_read_direct(f, td->file_offset + (uint64_t)r0 * K * sizeof(uint16_t),
                                         chunk_buf, (size_t)nr * K * sizeof(uint16_t));
        if (rc != Q4_IMG_OK) return rc;
        f2_bf16_matvec_multi_job_t job = {
            chunk_buf, temb_silu_steps, pre_mods,
            n_steps, FLUX2_DIT_MOD_FLOATS, dst_row_off + r0, nr, K
        };
        q4_img_parallel_run((nr >= 64u) ? 8u : 1u, f2_bf16_matvec_multi_worker, &job);
    }
    return Q4_IMG_OK;
}

/* Fallback 0-RAM chunked O_DIRECT BF16 matvec for standalone step_vpred calls */
static int f2_bf16_matvec_stream(const q4_img_file_t *f, uint32_t tidx,
                                 const float *x, float *y) {
    const q4_img_tensor_desc_t *td = &f->tensors[tidx];
    const uint32_t N = td->dims[0], K = td->dims[1];
    const uint32_t chunk_rows = 1024u;
    void *raw = NULL;
    if (posix_memalign(&raw, 4096u, f2_align_up((size_t)chunk_rows * K * sizeof(uint16_t), 4096u)) != 0 || !raw) {
        return Q4_IMG_ERR_OOM;
    }
    uint16_t *buf = (uint16_t *)raw;
    for (uint32_t r0 = 0u; r0 < N; r0 += chunk_rows) {
        const uint32_t nr = (r0 + chunk_rows <= N) ? chunk_rows : (N - r0);
        int rc = q4_img_file_read_direct(f, td->file_offset + (uint64_t)r0 * K * sizeof(uint16_t),
                                         buf, (size_t)nr * K * sizeof(uint16_t));
        if (rc != Q4_IMG_OK) { free(buf); return rc; }
        f2_bf16_matvec_buf(buf, nr, K, x, y + r0);
    }
    free(buf);
    return Q4_IMG_OK;
}

static int f2_ensure_time_weights(q4_img_flux2_dit_t *d) {
    if (!d->time0_bf16) {
        int rc = f2_load_bf16_raw_aligned(d->file, d->idx_time0,
                                          FLUX2_DIT_DIM, FLUX2_DIT_T_DIM, &d->time0_bf16);
        if (rc != Q4_IMG_OK) return rc;
    }
    if (!d->time1_bf16) {
        int rc = f2_load_bf16_raw_aligned(d->file, d->idx_time1,
                                          FLUX2_DIT_DIM, FLUX2_DIT_DIM, &d->time1_bf16);
        if (rc != Q4_IMG_OK) return rc;
    }
    return Q4_IMG_OK;
}

static int f2_compute_temb_silu(q4_img_flux2_dit_t *d, float sigma,
                                float temb_silu[FLUX2_DIT_DIM]) {
    int rc = f2_ensure_time_weights(d);
    if (rc != Q4_IMG_OK) return rc;

    float t_proj[FLUX2_DIT_T_DIM];
    const double   t_in    = (double)sigma * 1000.0;
    const uint32_t half_t  = FLUX2_DIT_T_DIM / 2u;
    const double   log_max = log(10000.0);
    for (uint32_t i = 0u; i < half_t; i++) {
        const double freq = exp(-log_max * (double)i / (double)half_t);
        const double ang  = t_in * freq;
        t_proj[i]          = (float)cos(ang); /* flip_sin_to_cos = True */
        t_proj[half_t + i] = (float)sin(ang);
    }
    float t_hid[FLUX2_DIT_DIM];
    f2_bf16_matvec_buf(d->time0_bf16, FLUX2_DIT_DIM, FLUX2_DIT_T_DIM, t_proj, t_hid);
    q4_arm64_silu_f32(t_hid, FLUX2_DIT_DIM);
    f2_bf16_matvec_buf(d->time1_bf16, FLUX2_DIT_DIM, FLUX2_DIT_DIM, t_hid, temb_silu);
    q4_arm64_silu_f32(temb_silu, FLUX2_DIT_DIM);
    return Q4_IMG_OK;
}

static int f2_bind_all(const q4_img_file_t *f, q4_img_flux2_dit_t *d) {
    if (!f || f->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_FLUX2_KLEIN_4B ||
        f->hdr.hidden_size != FLUX2_DIT_DIM ||
        f->hdr.mlp_dim != FLUX2_DIT_MLP_DIM ||
        f->hdr.in_channels != FLUX2_DIT_IN_CH ||
        f->hdr.n_heads != FLUX2_DIT_HEADS ||
        f->hdr.head_dim != FLUX2_DIT_HEAD_DIM) {
        return Q4_IMG_ERR_FORMAT;
    }

    /* 9 Global tensors at block_id == -1 */
    uint32_t gmask = 0u;
    for (uint32_t i = 0u; i < f->tensor_count; i++) {
        const q4_img_tensor_desc_t *td = &f->tensors[i];
        if (td->block_id != -1) continue;
        switch (td->role_id) {
            case Q4_IMG_ROLE_IMG_IN:
                if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != FLUX2_DIT_DIM || td->dims[1] != FLUX2_DIT_IN_CH) return Q4_IMG_ERR_FORMAT;
                d->idx_img_in = i; gmask |= 1u << 0; break;
            case Q4_IMG_ROLE_TXT_IN:
                if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != FLUX2_DIT_DIM || td->dims[1] != FLUX2_DIT_TXT_DIM) return Q4_IMG_ERR_FORMAT;
                d->idx_txt_in = i; gmask |= 1u << 1; break;
            case Q4_IMG_ROLE_TIME_IN_0:
                if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != FLUX2_DIT_DIM || td->dims[1] != FLUX2_DIT_T_DIM) return Q4_IMG_ERR_FORMAT;
                d->idx_time0 = i; gmask |= 1u << 2; break;
            case Q4_IMG_ROLE_TIME_IN_1:
                if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != FLUX2_DIT_DIM || td->dims[1] != FLUX2_DIT_DIM) return Q4_IMG_ERR_FORMAT;
                d->idx_time1 = i; gmask |= 1u << 3; break;
            case Q4_IMG_ROLE_MOD_DOUBLE_IMG:
                if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != 6u * FLUX2_DIT_DIM || td->dims[1] != FLUX2_DIT_DIM) return Q4_IMG_ERR_FORMAT;
                d->idx_mod_img = i; gmask |= 1u << 4; break;
            case Q4_IMG_ROLE_MOD_DOUBLE_TXT:
                if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != 6u * FLUX2_DIT_DIM || td->dims[1] != FLUX2_DIT_DIM) return Q4_IMG_ERR_FORMAT;
                d->idx_mod_txt = i; gmask |= 1u << 5; break;
            case Q4_IMG_ROLE_MOD_SINGLE:
                if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != 3u * FLUX2_DIT_DIM || td->dims[1] != FLUX2_DIT_DIM) return Q4_IMG_ERR_FORMAT;
                d->idx_mod_sgl = i; gmask |= 1u << 6; break;
            case Q4_IMG_ROLE_FINAL_ADALN:
                if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != 2u * FLUX2_DIT_DIM || td->dims[1] != FLUX2_DIT_DIM) return Q4_IMG_ERR_FORMAT;
                d->idx_final_adaln = i; gmask |= 1u << 7; break;
            case Q4_IMG_ROLE_FINAL_LINEAR:
                if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != FLUX2_DIT_IN_CH || td->dims[1] != FLUX2_DIT_DIM) return Q4_IMG_ERR_FORMAT;
                d->idx_final_lin = i; gmask |= 1u << 8; break;
            default:
                break;
        }
    }
    if (gmask != ((1u << 9) - 1u)) return Q4_IMG_ERR_FORMAT;

    /* 5 Double blocks (block_id = 0..4, roles 20..35 contiguous!) */
    for (uint32_t b = 0u; b < FLUX2_DIT_N_DOUBLE; b++) {
        flux2_dbl_idx_t *db = &d->dbl[b];
        memset(db, 0, sizeof(*db));
        db->cache_id = (int32_t)b;
        uint32_t mask = 0u;
        uint64_t min_off = UINT64_MAX, max_end = 0ULL;
        for (uint32_t i = 0u; i < f->tensor_count; i++) {
            const q4_img_tensor_desc_t *td = &f->tensors[i];
            if (td->block_id != (int16_t)b) continue;
            uint32_t bit = 0u;
            switch (td->role_id) {
                case Q4_IMG_ROLE_DBL_IMG_QKV:
                    if (!f2_is_qlinear(td, 3u * FLUX2_DIT_DIM, FLUX2_DIT_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->img_qkv = i; bit = 1u << 0; break;
                case Q4_IMG_ROLE_DBL_IMG_PROJ:
                    if (!f2_is_qlinear(td, FLUX2_DIT_DIM, FLUX2_DIT_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->img_proj = i; bit = 1u << 1; break;
                case Q4_IMG_ROLE_DBL_IMG_MLP_UP:
                    if (!f2_is_qlinear(td, 2u * FLUX2_DIT_MLP_DIM, FLUX2_DIT_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->img_mlp_up = i; bit = 1u << 2; break;
                case Q4_IMG_ROLE_DBL_IMG_MLP_DOWN:
                    if (!f2_is_qlinear(td, FLUX2_DIT_DIM, FLUX2_DIT_MLP_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->img_mlp_down = i; bit = 1u << 3; break;
                case Q4_IMG_ROLE_DBL_IMG_Q_NORM:
                    if (!f2_is_bf16_1d(td, FLUX2_DIT_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->img_q_norm = i; bit = 1u << 4; break;
                case Q4_IMG_ROLE_DBL_IMG_K_NORM:
                    if (!f2_is_bf16_1d(td, FLUX2_DIT_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->img_k_norm = i; bit = 1u << 5; break;
                case Q4_IMG_ROLE_DBL_TXT_QKV:
                    if (!f2_is_qlinear(td, 3u * FLUX2_DIT_DIM, FLUX2_DIT_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->txt_qkv = i; bit = 1u << 6; break;
                case Q4_IMG_ROLE_DBL_TXT_PROJ:
                    if (!f2_is_qlinear(td, FLUX2_DIT_DIM, FLUX2_DIT_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->txt_proj = i; bit = 1u << 7; break;
                case Q4_IMG_ROLE_DBL_TXT_MLP_UP:
                    if (!f2_is_qlinear(td, 2u * FLUX2_DIT_MLP_DIM, FLUX2_DIT_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->txt_mlp_up = i; bit = 1u << 8; break;
                case Q4_IMG_ROLE_DBL_TXT_MLP_DOWN:
                    if (!f2_is_qlinear(td, FLUX2_DIT_DIM, FLUX2_DIT_MLP_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->txt_mlp_down = i; bit = 1u << 9; break;
                case Q4_IMG_ROLE_DBL_TXT_Q_NORM:
                    if (!f2_is_bf16_1d(td, FLUX2_DIT_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->txt_q_norm = i; bit = 1u << 10; break;
                case Q4_IMG_ROLE_DBL_TXT_K_NORM:
                    if (!f2_is_bf16_1d(td, FLUX2_DIT_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->txt_k_norm = i; bit = 1u << 11; break;
                default:
                    continue;
            }
            mask |= bit;
            if (td->file_offset < min_off) min_off = td->file_offset;
            const uint64_t end = td->file_offset + td->byte_size;
            if (end > max_end) max_end = end;
        }
        if (mask != ((1u << 12) - 1u) || min_off >= max_end || (min_off & 4095ULL) != 0ULL) {
            return Q4_IMG_ERR_FORMAT;
        }
        const uint64_t span = max_end - min_off;
        if (span > 512ULL * 1024ULL * 1024ULL) return Q4_IMG_ERR_FORMAT;
        db->span_off   = min_off;
        db->span_bytes = (size_t)span;
        if (db->span_bytes > d->max_span_bytes) d->max_span_bytes = db->span_bytes;
    }

    /* 20 Single blocks (block_id = 0..19, roles 40..43 contiguous!) */
    for (uint32_t b = 0u; b < FLUX2_DIT_N_SINGLE; b++) {
        flux2_sgl_idx_t *sb = &d->sgl[b];
        memset(sb, 0, sizeof(*sb));
        sb->cache_id = (int32_t)(FLUX2_DIT_N_DOUBLE + b);
        uint32_t mask = 0u;
        uint64_t min_off = UINT64_MAX, max_end = 0ULL;
        for (uint32_t i = 0u; i < f->tensor_count; i++) {
            const q4_img_tensor_desc_t *td = &f->tensors[i];
            if (td->block_id != (int16_t)b) continue;
            uint32_t bit = 0u;
            switch (td->role_id) {
                case Q4_IMG_ROLE_SGL_LINEAR1:
                    if (!f2_is_qlinear(td, 3u * FLUX2_DIT_DIM + 2u * FLUX2_DIT_MLP_DIM, FLUX2_DIT_DIM)) return Q4_IMG_ERR_FORMAT;
                    sb->linear1 = i; bit = 1u << 0; break;
                case Q4_IMG_ROLE_SGL_LINEAR2:
                    if (!f2_is_qlinear(td, FLUX2_DIT_DIM, FLUX2_DIT_DIM + FLUX2_DIT_MLP_DIM)) return Q4_IMG_ERR_FORMAT;
                    sb->linear2 = i; bit = 1u << 1; break;
                case Q4_IMG_ROLE_SGL_Q_NORM:
                    if (!f2_is_bf16_1d(td, FLUX2_DIT_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    sb->q_norm = i; bit = 1u << 2; break;
                case Q4_IMG_ROLE_SGL_K_NORM:
                    if (!f2_is_bf16_1d(td, FLUX2_DIT_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    sb->k_norm = i; bit = 1u << 3; break;
                default:
                    continue;
            }
            mask |= bit;
            if (td->file_offset < min_off) min_off = td->file_offset;
            const uint64_t end = td->file_offset + td->byte_size;
            if (end > max_end) max_end = end;
        }
        if (mask != ((1u << 4) - 1u) || min_off >= max_end || (min_off & 4095ULL) != 0ULL) {
            return Q4_IMG_ERR_FORMAT;
        }
        const uint64_t span = max_end - min_off;
        if (span > 320ULL * 1024ULL * 1024ULL) return Q4_IMG_ERR_FORMAT;
        sb->span_off   = min_off;
        sb->span_bytes = (size_t)span;
        if (sb->span_bytes > d->max_span_bytes) d->max_span_bytes = sb->span_bytes;
    }

    return Q4_IMG_OK;
}

bool q4_img_flux2_dit_file_valid(const q4_img_file_t *dit_file) {
    if (!dit_file || dit_file->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_FLUX2_KLEIN_4B) return false;
    q4_img_flux2_dit_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    return (f2_bind_all(dit_file, &tmp) == Q4_IMG_OK);
}

int q4_img_flux2_dit_create(const q4_img_file_t *dit_file,
                            q4_img_fastrpc_t *rpc,
                            q4_img_flux2_dit_t **out_dit) {
    if (out_dit) *out_dit = NULL;
    if (!dit_file || !out_dit) return Q4_IMG_ERR_ARG;

    q4_img_flux2_dit_t *d = (q4_img_flux2_dit_t *)calloc(1u, sizeof(*d));
    if (!d) return Q4_IMG_ERR_OOM;
    d->file      = dit_file;
    d->rpc       = rpc;
    d->dsp_t1_fd = -1;
    f2_slab_init(&d->ping[0]);
    f2_slab_init(&d->ping[1]);
    for (uint32_t i = 0u; i < FLUX2_DIT_CACHE_SLOTS; i++) f2_slab_init(&d->dma_cache[i]);
    d->init_mem_total_bytes = q4_img_mem_total_bytes();
    d->init_mem_avail_bytes = q4_img_mem_available_bytes();

    int rc = f2_bind_all(dit_file, d);
    if (rc != Q4_IMG_OK) goto fail;

    /* Load only 3.0 MiB (img_in + final_lin) eagerly; time0/time1 lazy, mods streamed/cached! */
    if ((rc = f2_load_bf16_f32(dit_file, d->idx_img_in,    FLUX2_DIT_DIM,   FLUX2_DIT_IN_CH, &d->img_in_w))    != Q4_IMG_OK ||
        (rc = f2_load_bf16_f32(dit_file, d->idx_final_lin, FLUX2_DIT_IN_CH, FLUX2_DIT_DIM,   &d->final_lin_w)) != Q4_IMG_OK) {
        goto fail;
    }

    f2_io_init(&d->io);
    *out_dit = d;
    return Q4_IMG_OK;

fail:
    q4_img_flux2_dit_destroy(d);
    return rc;
}

static void f2_clear_refs(q4_img_flux2_dit_t *d) {
    if (!d || !d->refs) return;
    for (uint32_t i = 0u; i < d->n_refs; i++) free(d->refs[i].tokens);
    free(d->refs);
    d->refs          = NULL;
    d->n_refs        = 0u;
    d->rope_n_tot    = 0u;
    d->rope_t1_synced = false;
}

void q4_img_flux2_dit_destroy(q4_img_flux2_dit_t *d) {
    if (!d) return;
    f2_io_destroy(&d->io);
    for (uint32_t i = 0u; i < FLUX2_DIT_CACHE_SLOTS; i++) {
        f2_ram_free(&d->ram_cache[i]);
        f2_slab_free(d, &d->dma_cache[i]);
    }
    f2_slab_free(d, &d->ping[0]);
    f2_slab_free(d, &d->ping[1]);
    if (d->dsp_t1_buf) {
        q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_buf, d->dsp_t1_fd, d->dsp_t1_cap, d->dsp_t1_va40);
        d->dsp_t1_buf = NULL;
    }
    q4_img_fastrpc_release_scratch(d->rpc);
    f2_clear_refs(d);
    free(d->txt_proj);
    free(d->img_in_w);
    free(d->final_lin_w);
    free(d->time0_bf16);
    free(d->time1_bf16);
    free(d->pre_mods);
    free(d->rope_cos);
    free(d->rope_sin);
    free(d);
}

void q4_img_flux2_dit_set_cache_budget_mb(q4_img_flux2_dit_t *d, int32_t budget_mb) {
    if (!d) return;
    d->cache_budget_mb = budget_mb;
    if (budget_mb < 0) {
        d->dma_cache_exhausted = true;
        d->cache_exhausted     = true;
        for (uint32_t i = 0u; i < FLUX2_DIT_CACHE_SLOTS; i++) {
            if (d->dma_cache[i].host) {
                if (d->cache_bytes_used >= (uint64_t)d->dma_cache[i].cap) {
                    d->cache_bytes_used -= (uint64_t)d->dma_cache[i].cap;
                }
                if (d->dma_cache_loaded[i] && d->cached_blocks > 0u) d->cached_blocks--;
                f2_slab_free(d, &d->dma_cache[i]);
                d->dma_cache_loaded[i] = false;
            }
        }
    }
}

void q4_img_flux2_dit_get_timing(const q4_img_flux2_dit_t *d, q4_img_dit_timing_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!d) return;
    out->io_ms         = d->io_ms;
    out->dsp_ms        = d->dsp_ms;
    out->glue_ms       = d->glue_ms;
    out->cached_blocks = d->cached_blocks;
    out->fbcache_hits  = 0u; /* FBCache strictly OFF for 4-step FLUX.2-klein-4B */
}

void q4_img_flux2_dit_get_stream_stats(const q4_img_flux2_dit_t *d,
                                       q4_img_stream_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!d) return;
    out->bytes_read         = d->io.bytes_read;
    out->peak_staging_bytes = d->peak_staging_bytes;
    out->odirect_active     = d->file ? d->file->odirect_ok : false;
    out->dma40_active       = d->dma40_active;
}

/* =========================================================================
 * 4. Caption Projection (Hexagon HMX BF16!), Precomputed Modulations & Refs
 * ========================================================================= */

int q4_img_flux2_dit_prepare_caption(q4_img_flux2_dit_t *d,
                                     const float *prompt_embeds,
                                     uint32_t n_txt,
                                     uint64_t *io_pcycles) {
    if (!d || !prompt_embeds || n_txt == 0u || n_txt > 2048u) return Q4_IMG_ERR_ARG;

    const uint64_t t0 = q4_img_now_ns();
    float *proj = (float *)malloc((size_t)n_txt * FLUX2_DIT_DIM * sizeof(float));
    if (!proj) return Q4_IMG_ERR_OOM;

    bool done_dsp = false;
    if (d->rpc) {
        q4_img_dsp_caps_t caps;
        q4_img_fastrpc_get_caps(d->rpc, &caps);
        if (caps.dsp_active) {
            const q4_img_tensor_desc_t *td = &d->file->tensors[d->idx_txt_in];
            const size_t txt_bytes = (size_t)td->byte_size;
            flux2_slab_t *slab = NULL;
            /* Reuse dma_cache[0] (sized for Double Block 0 >= 45 MiB) when direct dma40 cache is allowed */
            if (caps.dma40_supported && d->cache_budget_mb >= 0 && !d->dma_cache_exhausted) {
                const size_t need0 = (d->dbl[0].span_bytes > txt_bytes) ? d->dbl[0].span_bytes : txt_bytes;
                if (d->dma_cache[0].host && d->dma_cache[0].mapped && d->dma_cache[0].cap >= need0) {
                    slab = &d->dma_cache[0];
                    d->dma_cache_loaded[0] = false;
                } else if (f2_can_alloc_dma_slot(d, 0, need0)) {
                    if (f2_slab_ensure(d, &d->dma_cache[0], need0) == Q4_IMG_OK &&
                        d->dma_cache[0].host && d->dma_cache[0].is_va40) {
                        d->cache_bytes_used += (uint64_t)d->dma_cache[0].cap;
                        f2_update_peak_staging(d);
                        d->dma_cache_loaded[0] = false;
                        slab = &d->dma_cache[0];
                    } else {
                        f2_slab_free(d, &d->dma_cache[0]);
                    }
                }
            }
            if (!slab) {
                const size_t need_p = (d->max_span_bytes > txt_bytes) ? d->max_span_bytes : txt_bytes;
                if (f2_slab_ensure(d, &d->ping[0], need_p) == Q4_IMG_OK && d->ping[0].host) {
                    f2_update_peak_staging(d);
                    slab = &d->ping[0];
                }
            }
            if (slab && slab->dsp_va != 0ULL) {
                if (q4_img_file_read_direct(d->file, td->file_offset, slab->host, txt_bytes) == Q4_IMG_OK) {
                    q4_img_fastrpc_sync_dmabuf_write(slab->fd);
                    if (q4_img_linear_q(d->rpc, td, (const uint8_t *)slab->host,
                                        slab->dsp_va, slab->is_va40, NULL,
                                        prompt_embeds, proj, n_txt, FLUX2_DIT_DIM,
                                        false, io_pcycles) == Q4_IMG_OK) {
                        done_dsp = true;
                    }
                }
                /* Release 21 MiB activation scratch immediately before Stage 2 Step 0! */
                q4_img_fastrpc_release_scratch(d->rpc);
            }
        }
    }

    if (!done_dsp) {
        float *txt_w = NULL;
        int rc = f2_load_bf16_f32(d->file, d->idx_txt_in, FLUX2_DIT_DIM, FLUX2_DIT_TXT_DIM, &txt_w);
        if (rc != Q4_IMG_OK) { free(proj); return rc; }
        q4_img_gemm_f32_mt(prompt_embeds, txt_w, NULL, proj,
                           n_txt, FLUX2_DIT_DIM, FLUX2_DIT_TXT_DIM, FLUX2_DIT_DIM, false);
        free(txt_w); /* Immediately freed -> 0 MB steady-state RAM! */
    }

    free(d->txt_proj);
    d->txt_proj = proj;
    d->n_txt    = n_txt;
    d->glue_ms += (double)(q4_img_now_ns() - t0) * 1e-6;
    return Q4_IMG_OK;
}

int q4_img_flux2_dit_precompute_mods(q4_img_flux2_dit_t *d,
                                     const float *sigmas,
                                     uint32_t n_steps) {
    if (!d || !sigmas || n_steps == 0u || n_steps > FLUX2_DIT_MAX_PRE_STEPS) {
        return Q4_IMG_ERR_ARG;
    }
    const uint64_t t0 = q4_img_now_ns();
    const uint32_t H  = FLUX2_DIT_DIM;

    float *temb_all = (float *)malloc((size_t)n_steps * H * sizeof(float));
    float *mods_all = (float *)malloc((size_t)n_steps * FLUX2_DIT_MOD_FLOATS * sizeof(float));
    void  *raw_chk  = NULL;
    const uint32_t chunk_rows = 1024u;
    const size_t   chunk_b    = (size_t)chunk_rows * H * sizeof(uint16_t);
    if (!temb_all || !mods_all || posix_memalign(&raw_chk, 4096u, f2_align_up(chunk_b, 4096u)) != 0 || !raw_chk) {
        free(temb_all); free(mods_all); free(raw_chk);
        return Q4_IMG_ERR_OOM;
    }

    int rc = Q4_IMG_OK;
    for (uint32_t s = 0u; s < n_steps && rc == Q4_IMG_OK; s++) {
        rc = f2_compute_temb_silu(d, sigmas[s], temb_all + (size_t)s * H);
    }
    uint16_t *cbuf = (uint16_t *)raw_chk;
    if (rc == Q4_IMG_OK) rc = f2_stream_mod_multi(d->file, d->idx_mod_img,     temb_all, n_steps, mods_all,  0u * H, cbuf, chunk_rows);
    if (rc == Q4_IMG_OK) rc = f2_stream_mod_multi(d->file, d->idx_mod_txt,     temb_all, n_steps, mods_all,  6u * H, cbuf, chunk_rows);
    if (rc == Q4_IMG_OK) rc = f2_stream_mod_multi(d->file, d->idx_mod_sgl,     temb_all, n_steps, mods_all, 12u * H, cbuf, chunk_rows);
    if (rc == Q4_IMG_OK) rc = f2_stream_mod_multi(d->file, d->idx_final_adaln, temb_all, n_steps, mods_all, 15u * H, cbuf, chunk_rows);

    free(cbuf);
    free(temb_all);
    if (rc != Q4_IMG_OK) {
        free(mods_all);
        return rc;
    }

    free(d->pre_mods);
    d->pre_mods    = mods_all;
    d->pre_n_steps = n_steps;
    for (uint32_t s = 0u; s < n_steps; s++) d->pre_sigmas[s] = sigmas[s];
    d->glue_ms += (double)(q4_img_now_ns() - t0) * 1e-6;
    return Q4_IMG_OK;
}

int q4_img_flux2_dit_export_pre_mods(const q4_img_flux2_dit_t *d,
                                     float **out_buf,
                                     size_t *out_floats) {
    if (out_buf)    *out_buf    = NULL;
    if (out_floats) *out_floats = 0u;
    if (!d || !out_buf || !out_floats || !d->pre_mods || d->pre_n_steps == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t nf = (size_t)d->pre_n_steps * FLUX2_DIT_MOD_FLOATS;
    float *copy = (float *)malloc(nf * sizeof(float));
    if (!copy) return Q4_IMG_ERR_OOM;
    memcpy(copy, d->pre_mods, nf * sizeof(float));
    *out_buf    = copy;
    *out_floats = nf;
    return Q4_IMG_OK;
}

int q4_img_flux2_dit_import_pre_mods(q4_img_flux2_dit_t *d,
                                     const float *sigmas,
                                     uint32_t n_steps,
                                     const float *buf,
                                     size_t n_floats) {
    if (!d || !sigmas || !buf || n_steps == 0u || n_steps > FLUX2_DIT_MAX_PRE_STEPS) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t expected = (size_t)n_steps * FLUX2_DIT_MOD_FLOATS;
    if (n_floats != expected) return Q4_IMG_ERR_ARG;
    float *copy = (float *)malloc(expected * sizeof(float));
    if (!copy) return Q4_IMG_ERR_OOM;
    memcpy(copy, buf, expected * sizeof(float));
    free(d->pre_mods);
    d->pre_mods    = copy;
    d->pre_n_steps = n_steps;
    for (uint32_t s = 0u; s < n_steps; s++) d->pre_sigmas[s] = sigmas[s];
    return Q4_IMG_OK;
}

int q4_img_flux2_dit_set_ref_latents(q4_img_flux2_dit_t *d,
                                     const float *const *ref_128_chw_list,
                                     const uint32_t *ref_h_list,
                                     const uint32_t *ref_w_list,
                                     uint32_t n_refs) {
    if (!d) return Q4_IMG_ERR_ARG;
    f2_clear_refs(d);
    if (n_refs == 0u || !ref_128_chw_list || !ref_h_list || !ref_w_list) return Q4_IMG_OK;
    if (n_refs > 8u) return Q4_IMG_ERR_ARG;

    d->refs = (flux2_ref_item_t *)calloc(n_refs, sizeof(flux2_ref_item_t));
    if (!d->refs) return Q4_IMG_ERR_OOM;

    for (uint32_t r = 0u; r < n_refs; r++) {
        const uint32_t rh = ref_h_list[r], rw = ref_w_list[r];
        if (!ref_128_chw_list[r] || rh == 0u || rw == 0u) { f2_clear_refs(d); return Q4_IMG_ERR_ARG; }
        const uint32_t n_tok = rh * rw;
        float *hwc = (float *)malloc((size_t)n_tok * FLUX2_DIT_IN_CH * sizeof(float));
        float *tok = (float *)malloc((size_t)n_tok * FLUX2_DIT_DIM * sizeof(float));
        if (!hwc || !tok) { free(hwc); free(tok); f2_clear_refs(d); return Q4_IMG_ERR_OOM; }
        for (uint32_t p = 0u; p < n_tok; p++) {
            for (uint32_t c = 0u; c < FLUX2_DIT_IN_CH; c++) {
                hwc[(size_t)p * FLUX2_DIT_IN_CH + c] = ref_128_chw_list[r][(size_t)c * n_tok + p];
            }
        }
        q4_img_gemm_f32_mt(hwc, d->img_in_w, NULL, tok,
                           n_tok, FLUX2_DIT_DIM, FLUX2_DIT_IN_CH, FLUX2_DIT_DIM, false);
        free(hwc);
        d->refs[r].tokens = tok;
        d->refs[r].h      = rh;
        d->refs[r].w      = rw;
        d->n_refs         = r + 1u;
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * 5. Exact 4D Interleaved mRoPE Builder & Timestep/Modulation Helpers
 * ========================================================================= */

static void f2_build_4d_mrope(uint32_t n_txt, uint32_t h_lat, uint32_t w_lat,
                              const flux2_ref_item_t *refs, uint32_t n_refs,
                              double theta, float *cos_tab, float *sin_tab) {
    /* axes_dims = [32, 32, 32, 32] -> 16 pairs per axis, total 64 pairs/token */
    double inv_freq[16];
    for (uint32_t j = 0u; j < 16u; j++) {
        inv_freq[j] = 1.0 / pow(theta, (double)(2u * j) / 32.0);
    }

    uint32_t idx = 0u;
    /* 1. Text tokens [0 .. n_txt - 1]: pos = (0, 0, 0, l) */
    for (uint32_t l = 0u; l < n_txt; l++, idx++) {
        float *ct = cos_tab + (size_t)idx * 64u;
        float *st = sin_tab + (size_t)idx * 64u;
        for (uint32_t p = 0u; p < 48u; p++) { ct[p] = 1.0f; st[p] = 0.0f; }
        for (uint32_t j = 0u; j < 16u; j++) {
            double ang = (double)l * inv_freq[j];
            ct[48u + j] = (float)cos(ang);
            st[48u + j] = (float)sin(ang);
        }
    }
    /* 2. Target image tokens [n_txt .. n_txt + h*w - 1]: pos = (0, y, x, 0) */
    for (uint32_t y = 0u; y < h_lat; y++) {
        float cy[16], sy[16];
        for (uint32_t j = 0u; j < 16u; j++) {
            double ang = (double)y * inv_freq[j];
            cy[j] = (float)cos(ang);
            sy[j] = (float)sin(ang);
        }
        for (uint32_t x = 0u; x < w_lat; x++, idx++) {
            float *ct = cos_tab + (size_t)idx * 64u;
            float *st = sin_tab + (size_t)idx * 64u;
            for (uint32_t j = 0u; j < 16u; j++) { ct[j] = 1.0f; st[j] = 0.0f; }
            for (uint32_t j = 0u; j < 16u; j++) { ct[16u + j] = cy[j]; st[16u + j] = sy[j]; }
            for (uint32_t j = 0u; j < 16u; j++) {
                double ang = (double)x * inv_freq[j];
                ct[32u + j] = (float)cos(ang);
                st[32u + j] = (float)sin(ang);
            }
            for (uint32_t j = 0u; j < 16u; j++) { ct[48u + j] = 1.0f; st[48u + j] = 0.0f; }
        }
    }
    /* 3. Optional multi-ref edit tokens: pos = (10 + 10*r, y, x, 0) */
    for (uint32_t r = 0u; r < n_refs; r++) {
        const double t_id = (double)(10u + 10u * r);
        float c0[16], s0[16];
        for (uint32_t j = 0u; j < 16u; j++) {
            double ang = t_id * inv_freq[j];
            c0[j] = (float)cos(ang);
            s0[j] = (float)sin(ang);
        }
        for (uint32_t y = 0u; y < refs[r].h; y++) {
            float cy[16], sy[16];
            for (uint32_t j = 0u; j < 16u; j++) {
                double ang = (double)y * inv_freq[j];
                cy[j] = (float)cos(ang);
                sy[j] = (float)sin(ang);
            }
            for (uint32_t x = 0u; x < refs[r].w; x++, idx++) {
                float *ct = cos_tab + (size_t)idx * 64u;
                float *st = sin_tab + (size_t)idx * 64u;
                for (uint32_t j = 0u; j < 16u; j++) { ct[0u + j]  = c0[j]; st[0u + j]  = s0[j]; }
                for (uint32_t j = 0u; j < 16u; j++) { ct[16u + j] = cy[j]; st[16u + j] = sy[j]; }
                for (uint32_t j = 0u; j < 16u; j++) {
                    double ang = (double)x * inv_freq[j];
                    ct[32u + j] = (float)cos(ang);
                    st[32u + j] = (float)sin(ang);
                }
                for (uint32_t j = 0u; j < 16u; j++) { ct[48u + j] = 1.0f; st[48u + j] = 0.0f; }
            }
        }
    }
}

static void f2_fill_wref(const q4_img_tensor_desc_t *td, uint64_t base_va,
                         bool is_va40, q4_img_weight_ref_t *w) {
    memset(w, 0, sizeof(*w));
    w->base_va64      = base_va;
    w->bias_va64      = 0ULL;
    w->n_rows         = td->dims[0];
    w->k_cols         = td->dims[1];
    w->qtype          = td->qtype;
    w->layout_mode    = td->layout_mode;
    w->scale_exp_bias = td->scale_exp_bias;
    w->flags          = td->flags;
    w->fwht_seed      = td->fwht_seed;
    w->is_va40        = is_va40 ? 1u : 0u;
    w->scale_group    = td->plane_off[2];
}

static void f2_unpack_norm(const q4_img_file_t *f, uint64_t span_off,
                           const uint8_t *slab_host, uint32_t tidx, float *dst128) {
    const q4_img_tensor_desc_t *td = &f->tensors[tidx];
    const uint16_t *src = (const uint16_t *)(slab_host + (size_t)(td->file_offset - span_off));
    for (uint32_t i = 0u; i < FLUX2_DIT_HEAD_DIM; i++) dst128[i] = q4_img_bf16_to_f32(src[i]);
}

/* Chunked linear_q keeps T1 scratch <= 64 MiB even for M=4608, N=27648 (1024^2)! */
static int f2_linear_chunked(q4_img_fastrpc_t *rpc, const q4_img_tensor_desc_t *td,
                             const uint8_t *w_host, uint64_t w_va, bool w_va40,
                             const float *X, float *Y, uint32_t M, uint64_t *io_pc) {
    const uint32_t N = td->dims[0], K = td->dims[1];
    const uint32_t chunk = (N >= 18432u) ? 512u : 1024u;
    for (uint32_t m0 = 0u; m0 < M; m0 += chunk) {
        const uint32_t mc = (m0 + chunk <= M) ? chunk : (M - m0);
        int rc = q4_img_linear_q(rpc, td, w_host, w_va, w_va40, NULL,
                                 X + (size_t)m0 * K, Y + (size_t)m0 * N,
                                 mc, N, false, io_pc);
        if (rc != Q4_IMG_OK) return rc;
    }
    return Q4_IMG_OK;
}

static void f2_adaln_mod_cpu(const float *x, const float *shift, const float *scale,
                             float *y, uint32_t n_tok, uint32_t H, float eps) {
    q4_img_layernorm_noaffine_rows(x, y, n_tok, H, eps);
    for (uint32_t t = 0u; t < n_tok; t++) {
        float *yr = y + (size_t)t * H;
        for (uint32_t d = 0u; d < H; d++) yr[d] = yr[d] * (1.0f + scale[d]) + shift[d];
    }
}

static void f2_gate_res_add_cpu(float *x, const float *y, const float *gate,
                                uint32_t n_tok, uint32_t H) {
    for (uint32_t t = 0u; t < n_tok; t++) {
        float       *xr = x + (size_t)t * H;
        const float *yr = y + (size_t)t * H;
        for (uint32_t d = 0u; d < H; d++) xr[d] += gate[d] * yr[d];
    }
}

static int f2_run_double_block_fallback(q4_img_flux2_dit_t *d, const flux2_dbl_idx_t *db,
                                        const uint8_t *s_host, uint64_t s_va, bool s_va40,
                                        float *txt, uint32_t n_txt,
                                        float *img, uint32_t n_img,
                                        const float *mod_txt, const float *mod_img,
                                        const float *cos_tab, const float *sin_tab,
                                        float norm_eps, uint64_t *io_pc) {
    const uint32_t H = FLUX2_DIT_DIM, M = FLUX2_DIT_MLP_DIM;
    const uint32_t n_tot = n_txt + n_img;
    const uint32_t max_t = (n_img > n_txt) ? n_img : n_txt;

    float *q_all   = (float *)malloc((size_t)n_tot * H * sizeof(float));
    float *k_all   = (float *)malloc((size_t)n_tot * H * sizeof(float));
    float *v_all   = (float *)malloc((size_t)n_tot * H * sizeof(float));
    float *o_all   = (float *)malloc((size_t)n_tot * H * sizeof(float));
    float *mod_buf = (float *)malloc((size_t)max_t * H * sizeof(float));
    float *qkv_tmp = (float *)malloc((size_t)max_t * 3u * H * sizeof(float));
    float *mlp_up  = (float *)malloc((size_t)max_t * 2u * M * sizeof(float));
    float *mlp_act = (float *)malloc((size_t)max_t * M * sizeof(float));
    if (!q_all || !k_all || !v_all || !o_all || !mod_buf || !qkv_tmp || !mlp_up || !mlp_act) {
        free(q_all); free(k_all); free(v_all); free(o_all);
        free(mod_buf); free(qkv_tmp); free(mlp_up); free(mlp_act);
        return Q4_IMG_ERR_OOM;
    }

    float tqn[128], tkn[128], iqn[128], ikn[128];
    f2_unpack_norm(d->file, db->span_off, s_host, db->txt_q_norm, tqn);
    f2_unpack_norm(d->file, db->span_off, s_host, db->txt_k_norm, tkn);
    f2_unpack_norm(d->file, db->span_off, s_host, db->img_q_norm, iqn);
    f2_unpack_norm(d->file, db->span_off, s_host, db->img_k_norm, ikn);

    int rc = Q4_IMG_OK;
    const q4_img_tensor_desc_t *td;
    uint64_t rel;

    /* 1. Text stream QKV -> [0..n_txt-1] */
    f2_adaln_mod_cpu(txt, mod_txt + 0u * H, mod_txt + 1u * H, mod_buf, n_txt, H, norm_eps);
    td = &d->file->tensors[db->txt_qkv]; rel = td->file_offset - db->span_off;
    rc = f2_linear_chunked(d->rpc, td, s_host + rel, s_va ? (s_va + rel) : 0ULL, s_va40, mod_buf, qkv_tmp, n_txt, io_pc);
    if (rc == Q4_IMG_OK) {
        for (uint32_t t = 0u; t < n_txt; t++) {
            memcpy(q_all + (size_t)t * H, qkv_tmp + (size_t)t * 3u * H + 0u * H, H * sizeof(float));
            memcpy(k_all + (size_t)t * H, qkv_tmp + (size_t)t * 3u * H + 1u * H, H * sizeof(float));
            memcpy(v_all + (size_t)t * H, qkv_tmp + (size_t)t * 3u * H + 2u * H, H * sizeof(float));
        }
        q4_img_rmsnorm_rows(q_all, tqn, q_all, n_txt * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);
        q4_img_rmsnorm_rows(k_all, tkn, k_all, n_txt * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);
    }

    /* 2. Image stream QKV -> [n_txt..n_tot-1] */
    if (rc == Q4_IMG_OK) {
        f2_adaln_mod_cpu(img, mod_img + 0u * H, mod_img + 1u * H, mod_buf, n_img, H, norm_eps);
        td = &d->file->tensors[db->img_qkv]; rel = td->file_offset - db->span_off;
        rc = f2_linear_chunked(d->rpc, td, s_host + rel, s_va ? (s_va + rel) : 0ULL, s_va40, mod_buf, qkv_tmp, n_img, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        float *qi = q_all + (size_t)n_txt * H;
        float *ki = k_all + (size_t)n_txt * H;
        float *vi = v_all + (size_t)n_txt * H;
        for (uint32_t t = 0u; t < n_img; t++) {
            memcpy(qi + (size_t)t * H, qkv_tmp + (size_t)t * 3u * H + 0u * H, H * sizeof(float));
            memcpy(ki + (size_t)t * H, qkv_tmp + (size_t)t * 3u * H + 1u * H, H * sizeof(float));
            memcpy(vi + (size_t)t * H, qkv_tmp + (size_t)t * 3u * H + 2u * H, H * sizeof(float));
        }
        q4_img_rmsnorm_rows(qi, iqn, qi, n_img * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);
        q4_img_rmsnorm_rows(ki, ikn, ki, n_img * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);

        /* 3. Joint 4D interleaved mRoPE + Joint Bidirectional Attention */
        q4_img_apply_rope_interleaved(q_all, cos_tab, sin_tab, n_tot, FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM);
        q4_img_apply_rope_interleaved(k_all, cos_tab, sin_tab, n_tot, FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM);
        rc = q4_img_gqa_attention(d->rpc, q_all, k_all, v_all, o_all, NULL,
                                  n_tot, n_tot, FLUX2_DIT_HEADS, FLUX2_DIT_HEADS,
                                  FLUX2_DIT_HEAD_DIM, false, false, io_pc);
    }

    /* 4. Text output proj + gate1 + SwiGLU MLP + gate2 */
    if (rc == Q4_IMG_OK) {
        td = &d->file->tensors[db->txt_proj]; rel = td->file_offset - db->span_off;
        rc = f2_linear_chunked(d->rpc, td, s_host + rel, s_va ? (s_va + rel) : 0ULL, s_va40, o_all, mod_buf, n_txt, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        f2_gate_res_add_cpu(txt, mod_buf, mod_txt + 2u * H, n_txt, H);
        f2_adaln_mod_cpu(txt, mod_txt + 3u * H, mod_txt + 4u * H, mod_buf, n_txt, H, norm_eps);
        td = &d->file->tensors[db->txt_mlp_up]; rel = td->file_offset - db->span_off;
        rc = f2_linear_chunked(d->rpc, td, s_host + rel, s_va ? (s_va + rel) : 0ULL, s_va40, mod_buf, mlp_up, n_txt, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        for (uint32_t t = 0u; t < n_txt; t++) {
            const float *g = mlp_up + (size_t)t * 2u * M;
            const float *u = g + M;
            float       *o = mlp_act + (size_t)t * M;
            memcpy(o, g, M * sizeof(float));
            q4_arm64_silu_f32(o, M);
            for (uint32_t i = 0u; i < M; i++) o[i] *= u[i];
        }
        td = &d->file->tensors[db->txt_mlp_down]; rel = td->file_offset - db->span_off;
        rc = f2_linear_chunked(d->rpc, td, s_host + rel, s_va ? (s_va + rel) : 0ULL, s_va40, mlp_act, mod_buf, n_txt, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        f2_gate_res_add_cpu(txt, mod_buf, mod_txt + 5u * H, n_txt, H);
    }

    /* 5. Image output proj + gate1 + SwiGLU MLP + gate2 */
    if (rc == Q4_IMG_OK) {
        td = &d->file->tensors[db->img_proj]; rel = td->file_offset - db->span_off;
        rc = f2_linear_chunked(d->rpc, td, s_host + rel, s_va ? (s_va + rel) : 0ULL, s_va40,
                               o_all + (size_t)n_txt * H, mod_buf, n_img, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        f2_gate_res_add_cpu(img, mod_buf, mod_img + 2u * H, n_img, H);
        f2_adaln_mod_cpu(img, mod_img + 3u * H, mod_img + 4u * H, mod_buf, n_img, H, norm_eps);
        td = &d->file->tensors[db->img_mlp_up]; rel = td->file_offset - db->span_off;
        rc = f2_linear_chunked(d->rpc, td, s_host + rel, s_va ? (s_va + rel) : 0ULL, s_va40, mod_buf, mlp_up, n_img, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        for (uint32_t t = 0u; t < n_img; t++) {
            const float *g = mlp_up + (size_t)t * 2u * M;
            const float *u = g + M;
            float       *o = mlp_act + (size_t)t * M;
            memcpy(o, g, M * sizeof(float));
            q4_arm64_silu_f32(o, M);
            for (uint32_t i = 0u; i < M; i++) o[i] *= u[i];
        }
        td = &d->file->tensors[db->img_mlp_down]; rel = td->file_offset - db->span_off;
        rc = f2_linear_chunked(d->rpc, td, s_host + rel, s_va ? (s_va + rel) : 0ULL, s_va40, mlp_act, mod_buf, n_img, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        f2_gate_res_add_cpu(img, mod_buf, mod_img + 5u * H, n_img, H);
    }

    free(q_all); free(k_all); free(v_all); free(o_all);
    free(mod_buf); free(qkv_tmp); free(mlp_up); free(mlp_act);
    return rc;
}

static int f2_run_single_block_fallback(q4_img_flux2_dit_t *d, const flux2_sgl_idx_t *sb,
                                        const uint8_t *s_host, uint64_t s_va, bool s_va40,
                                        float *x_all, uint32_t n_tot,
                                        const float *mod_sgl,
                                        const float *cos_tab, const float *sin_tab,
                                        float norm_eps, uint64_t *io_pc) {
    const uint32_t H = FLUX2_DIT_DIM, M = FLUX2_DIT_MLP_DIM;
    const uint32_t lin1_n = 3u * H + 2u * M;
    const uint32_t lin2_k = H + M;

    float *x_mod   = (float *)malloc((size_t)n_tot * H * sizeof(float));
    float *lin1    = (float *)malloc((size_t)n_tot * lin1_n * sizeof(float));
    float *q_buf   = (float *)malloc((size_t)n_tot * H * sizeof(float));
    float *k_buf   = (float *)malloc((size_t)n_tot * H * sizeof(float));
    float *v_buf   = (float *)malloc((size_t)n_tot * H * sizeof(float));
    float *o_buf   = (float *)malloc((size_t)n_tot * H * sizeof(float));
    float *cat_in  = (float *)malloc((size_t)n_tot * lin2_k * sizeof(float));
    if (!x_mod || !lin1 || !q_buf || !k_buf || !v_buf || !o_buf || !cat_in) {
        free(x_mod); free(lin1); free(q_buf); free(k_buf); free(v_buf); free(o_buf); free(cat_in);
        return Q4_IMG_ERR_OOM;
    }

    float qn[128], kn[128];
    f2_unpack_norm(d->file, sb->span_off, s_host, sb->q_norm, qn);
    f2_unpack_norm(d->file, sb->span_off, s_host, sb->k_norm, kn);

    f2_adaln_mod_cpu(x_all, mod_sgl + 0u * H, mod_sgl + 1u * H, x_mod, n_tot, H, norm_eps);

    const q4_img_tensor_desc_t *td1 = &d->file->tensors[sb->linear1];
    uint64_t rel1 = td1->file_offset - sb->span_off;
    int rc = f2_linear_chunked(d->rpc, td1, s_host + rel1, s_va ? (s_va + rel1) : 0ULL, s_va40,
                               x_mod, lin1, n_tot, io_pc);
    if (rc == Q4_IMG_OK) {
        for (uint32_t t = 0u; t < n_tot; t++) {
            const float *src = lin1 + (size_t)t * lin1_n;
            memcpy(q_buf + (size_t)t * H, src + 0u * H, H * sizeof(float));
            memcpy(k_buf + (size_t)t * H, src + 1u * H, H * sizeof(float));
            memcpy(v_buf + (size_t)t * H, src + 2u * H, H * sizeof(float));
        }
        q4_img_rmsnorm_rows(q_buf, qn, q_buf, n_tot * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);
        q4_img_rmsnorm_rows(k_buf, kn, k_buf, n_tot * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);
        q4_img_apply_rope_interleaved(q_buf, cos_tab, sin_tab, n_tot, FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM);
        q4_img_apply_rope_interleaved(k_buf, cos_tab, sin_tab, n_tot, FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM);
        rc = q4_img_gqa_attention(d->rpc, q_buf, k_buf, v_buf, o_buf, NULL,
                                  n_tot, n_tot, FLUX2_DIT_HEADS, FLUX2_DIT_HEADS,
                                  FLUX2_DIT_HEAD_DIM, false, false, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        for (uint32_t t = 0u; t < n_tot; t++) {
            const float *g = lin1 + (size_t)t * lin1_n + 3u * H;
            const float *u = g + M;
            float *dst = cat_in + (size_t)t * lin2_k;
            memcpy(dst, o_buf + (size_t)t * H, H * sizeof(float));
            float *m_dst = dst + H;
            memcpy(m_dst, g, M * sizeof(float));
            q4_arm64_silu_f32(m_dst, M);
            for (uint32_t i = 0u; i < M; i++) m_dst[i] *= u[i];
        }
        const q4_img_tensor_desc_t *td2 = &d->file->tensors[sb->linear2];
        uint64_t rel2 = td2->file_offset - sb->span_off;
        rc = f2_linear_chunked(d->rpc, td2, s_host + rel2, s_va ? (s_va + rel2) : 0ULL, s_va40,
                               cat_in, x_mod, n_tot, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        f2_gate_res_add_cpu(x_all, x_mod, mod_sgl + 2u * H, n_tot, H);
    }

    free(x_mod); free(lin1); free(q_buf); free(k_buf); free(v_buf); free(o_buf); free(cat_in);
    return rc;
}

/* =========================================================================
 * 6. Full Single Denoising Step v_pred (5 Double + 20 Single + Final Head)
 * ========================================================================= */

typedef enum f2_blk_io_mode {
    F2_IO_NONE = 0,
    F2_IO_DMA_EXISTING, /* Reading into already-mapped dma_cache[cid] (e.g. Block 0!) */
    F2_IO_DMA_ALLOC,    /* Background alloc_host_dmabuf + O_DIRECT; main thread maps! */
    F2_IO_PING          /* Reading/copying into ping[slot] */
} f2_blk_io_mode_t;

static int f2_start_block_prefetch(q4_img_flux2_dit_t *d,
                                   uint32_t blk_idx,
                                   uint32_t ping_slot,
                                   bool can_dma_cache,
                                   bool allow_bg_alloc,
                                   f2_blk_io_mode_t *out_mode) {
    *out_mode = F2_IO_NONE;
    const bool     is_dbl = (blk_idx < FLUX2_DIT_N_DOUBLE);
    const uint64_t off    = is_dbl ? d->dbl[blk_idx].span_off   : d->sgl[blk_idx - FLUX2_DIT_N_DOUBLE].span_off;
    const size_t   bytes  = is_dbl ? d->dbl[blk_idx].span_bytes : d->sgl[blk_idx - FLUX2_DIT_N_DOUBLE].span_bytes;
    const int32_t  cid    = is_dbl ? d->dbl[blk_idx].cache_id   : d->sgl[blk_idx - FLUX2_DIT_N_DOUBLE].cache_id;

    /* Fast path (Steps 1..3): already resident & mapped in dma_cache[cid] -> 0.000 ms IO! */
    if (d->dma_cache_loaded[cid] && d->dma_cache[cid].host && d->dma_cache[cid].mapped) {
        return Q4_IMG_OK;
    }

    /* Already-mapped dma_cache[cid] (e.g. dma_cache[0] pre-allocated by prepare_caption) */
    if (d->dma_cache[cid].host && d->dma_cache[cid].mapped && d->dma_cache[cid].cap >= bytes) {
        int rc = f2_io_start(&d->io, d->file, off, bytes,
                             d->dma_cache[cid].host, d->dma_cache[cid].fd, NULL, NULL);
        if (rc == Q4_IMG_OK) *out_mode = F2_IO_DMA_EXISTING;
        return rc;
    }

    /* Direct dma40 background alloc + O_DIRECT (100% overlapped behind DSP compute!) */
    if (can_dma_cache && allow_bg_alloc && f2_can_alloc_dma_slot(d, cid, bytes)) {
        int rc = f2_io_start_alloc_dmabuf(&d->io, d->rpc, d->file, off, bytes);
        if (rc == Q4_IMG_OK) *out_mode = F2_IO_DMA_ALLOC;
        return rc;
    }

    /* Fallback: lazy ping[slot] + optional anonymous mmap RAM cache */
    int rc = f2_slab_ensure(d, &d->ping[ping_slot], d->max_span_bytes);
    if (rc != Q4_IMG_OK) return rc;
    f2_maybe_alloc_ram_cache(d, cid, bytes);
    f2_update_peak_staging(d);
    flux2_ram_slot_t *rs = &d->ram_cache[cid];
    const void *rsrc  = rs->loaded ? rs->ptr : NULL;
    void       *rfill = (!rs->loaded && rs->ptr) ? rs->ptr : NULL;
    rc = f2_io_start(&d->io, d->file, off, bytes,
                     d->ping[ping_slot].host, d->ping[ping_slot].fd, rsrc, rfill);
    if (rc == Q4_IMG_OK) *out_mode = F2_IO_PING;
    return rc;
}

int q4_img_flux2_dit_step_vpred(q4_img_flux2_dit_t *d,
                                const float *latents_128_chw,
                                uint32_t h_lat,
                                uint32_t w_lat,
                                float sigma,
                                float *out_vpred_128_chw,
                                uint64_t *io_pcycles) {
    if (!d || !latents_128_chw || !out_vpred_128_chw || h_lat == 0u || w_lat == 0u || !d->txt_proj) {
        return Q4_IMG_ERR_ARG;
    }

    const uint64_t tg0 = q4_img_now_ns();
    const uint32_t H = FLUX2_DIT_DIM, M = FLUX2_DIT_MLP_DIM;
    const uint32_t n_txt        = d->n_txt;
    const uint32_t n_img_target = h_lat * w_lat;
    uint32_t n_img_all = n_img_target;
    for (uint32_t r = 0u; r < d->n_refs; r++) n_img_all += d->refs[r].h * d->refs[r].w;
    const uint32_t n_tot = n_txt + n_img_all;

    q4_img_dsp_caps_t caps;
    memset(&caps, 0, sizeof(caps));
    if (d->rpc) q4_img_fastrpc_get_caps(d->rpc, &caps);
    const bool can_dma_cache = (d->rpc && caps.dsp_active && caps.dma40_supported && d->cache_budget_mb >= 0);

    /* Step 0 Mega-Overlap: if dma_cache[0] was pre-allocated in prepare_caption (already mapped!),
     * kick off Block 0 O_DIRECT read RIGHT NOW so it overlaps behind dsp_t1_buf alloc + img_in! */
    f2_blk_io_mode_t cur_io_mode = F2_IO_NONE;
    bool blk0_started = false;
    int  rc = Q4_IMG_OK;
    if (d->dma_cache_loaded[0] && d->dma_cache[0].host && d->dma_cache[0].mapped) {
        blk0_started = true;
        cur_io_mode  = F2_IO_NONE;
    } else if (d->dma_cache[0].host && d->dma_cache[0].mapped &&
               d->dma_cache[0].cap >= d->dbl[0].span_bytes) {
        rc = f2_start_block_prefetch(d, 0u, 0u, can_dma_cache, false, &cur_io_mode);
        if (rc != Q4_IMG_OK) return rc;
        blk0_started = true;
    }

    /* 1. Lookup precomputed global modulations (0.000 ms!) or stream fallback */
    float *mod_tmp = NULL;
    const float *mod_img = NULL, *mod_txt = NULL, *mod_sgl = NULL, *mod_out = NULL;
    for (uint32_t s = 0u; s < d->pre_n_steps; s++) {
        if (fabsf(d->pre_sigmas[s] - sigma) <= 1e-6f) {
            const float *base = d->pre_mods + (size_t)s * FLUX2_DIT_MOD_FLOATS;
            mod_img = base +  0u * H;
            mod_txt = base +  6u * H;
            mod_sgl = base + 12u * H;
            mod_out = base + 15u * H;
            break;
        }
    }
    if (!mod_img) {
        float temb_silu[FLUX2_DIT_DIM];
        rc = f2_compute_temb_silu(d, sigma, temb_silu);
        if (rc == Q4_IMG_OK) {
            mod_tmp = (float *)malloc((size_t)FLUX2_DIT_MOD_FLOATS * sizeof(float));
            if (!mod_tmp) rc = Q4_IMG_ERR_OOM;
        }
        if (rc == Q4_IMG_OK) rc = f2_bf16_matvec_stream(d->file, d->idx_mod_img,     temb_silu, mod_tmp +  0u * H);
        if (rc == Q4_IMG_OK) rc = f2_bf16_matvec_stream(d->file, d->idx_mod_txt,     temb_silu, mod_tmp +  6u * H);
        if (rc == Q4_IMG_OK) rc = f2_bf16_matvec_stream(d->file, d->idx_mod_sgl,     temb_silu, mod_tmp + 12u * H);
        if (rc == Q4_IMG_OK) rc = f2_bf16_matvec_stream(d->file, d->idx_final_adaln, temb_silu, mod_tmp + 15u * H);
        if (rc != Q4_IMG_OK) {
            if (cur_io_mode != F2_IO_NONE) (void)f2_io_wait_ex(&d->io, NULL, NULL, NULL, NULL);
            free(mod_tmp);
            return rc;
        }
        mod_img = mod_tmp +  0u * H;
        mod_txt = mod_tmp +  6u * H;
        mod_sgl = mod_tmp + 12u * H;
        mod_out = mod_tmp + 15u * H;
    }

    /* 2. Cached 4D interleaved mRoPE table (built ONCE per resolution/refs!) */
    const double theta = (d->file->hdr.rope_theta > 10.0f) ? (double)d->file->hdr.rope_theta : FLUX2_DIT_ROPE_THETA;
    const float  eps   = (d->file->hdr.norm_eps   > 0.0f)  ? d->file->hdr.norm_eps           : FLUX2_DIT_NORM_EPS;
    if (!d->rope_cos || !d->rope_sin ||
        d->rope_n_txt != n_txt || d->rope_h_lat != h_lat || d->rope_w_lat != w_lat ||
        d->rope_n_refs != d->n_refs || d->rope_n_tot != n_tot) {
        float *nc = (float *)malloc((size_t)n_tot * 64u * sizeof(float));
        float *ns = (float *)malloc((size_t)n_tot * 64u * sizeof(float));
        if (!nc || !ns) {
            free(nc); free(ns); free(mod_tmp);
            if (cur_io_mode != F2_IO_NONE) (void)f2_io_wait_ex(&d->io, NULL, NULL, NULL, NULL);
            return Q4_IMG_ERR_OOM;
        }
        f2_build_4d_mrope(n_txt, h_lat, w_lat, d->refs, d->n_refs, theta, nc, ns);
        free(d->rope_cos); free(d->rope_sin);
        d->rope_cos       = nc;
        d->rope_sin       = ns;
        d->rope_n_txt     = n_txt;
        d->rope_h_lat     = h_lat;
        d->rope_w_lat     = w_lat;
        d->rope_n_refs    = d->n_refs;
        d->rope_n_tot     = n_tot;
        d->rope_t1_synced = false;
    }
    const float *cos_tab = d->rope_cos;
    const float *sin_tab = d->rope_sin;

    /* 3. Persistent 32-bit T1 workspace for fused DSP double/single blocks (246 MiB @ 512^2!) */
    bool use_fused_dsp = false;
    size_t off_x = 0u, off_mi = 0u, off_mt = 0u, off_ms = 0u;
    size_t off_cos = 0u, off_sin = 0u;
    size_t off_iqn = 0u, off_ikn = 0u, off_tqn = 0u, off_tkn = 0u;
    size_t off_scr = 0u, scr_bytes = 0u;

    if (d->rpc && !d->dsp_t1_failed && caps.dsp_active) {
        const uint32_t max_t = (n_img_all > n_txt) ? n_img_all : n_txt;
        const size_t dbl_scr = 4u * f2_align_up((size_t)n_tot * H * sizeof(float), 128u) +
                               f2_align_up((size_t)max_t * H * sizeof(float), 128u) +
                               f2_align_up((size_t)max_t * 3u * H * sizeof(float), 128u) +
                               f2_align_up((size_t)max_t * 2u * M * sizeof(float), 128u) +
                               f2_align_up((size_t)max_t * M * sizeof(float), 128u) + 4096u;
        /* Match zero-lin1_tmp row-split single-block arena (~152 MiB @ 1536 vs old 379 MiB!) */
        const size_t sgl_scr = 4u * f2_align_up((size_t)n_tot * H * sizeof(float), 128u) +
                               f2_align_up((size_t)n_tot * (H + M) * sizeof(float), 128u) +
                               f2_align_up((size_t)64u * (4u * H + 2u * M) * sizeof(float), 128u) + 4096u;
        scr_bytes = (sgl_scr > dbl_scr) ? sgl_scr : dbl_scr;

        off_x   = 0u;
        off_mi  = off_x   + f2_align_up((size_t)n_tot * H * sizeof(float), 128u);
        off_mt  = off_mi  + f2_align_up((size_t)6u * H * sizeof(float), 128u);
        off_ms  = off_mt  + f2_align_up((size_t)6u * H * sizeof(float), 128u);
        off_cos = off_ms  + f2_align_up((size_t)3u * H * sizeof(float), 128u);
        off_sin = off_cos + f2_align_up((size_t)n_tot * 64u * sizeof(float), 128u);
        off_iqn = off_sin + f2_align_up((size_t)n_tot * 64u * sizeof(float), 128u);
        off_ikn = off_iqn + f2_align_up(128u * sizeof(float), 128u);
        off_tqn = off_ikn + f2_align_up(128u * sizeof(float), 128u);
        off_tkn = off_tqn + f2_align_up(128u * sizeof(float), 128u);
        off_scr = off_tkn + f2_align_up(128u * sizeof(float), 128u);
        const size_t need_t1 = f2_align_up(off_scr + scr_bytes, 4096u);

        if (need_t1 <= 512u * 1024u * 1024u) {
            if (d->dsp_t1_buf && (d->dsp_t1_cap < need_t1 || d->dsp_t1_dirty_poison)) {
                q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_buf, d->dsp_t1_fd, d->dsp_t1_cap, d->dsp_t1_va40);
                d->dsp_t1_buf          = NULL;
                d->dsp_t1_fd           = -1;
                d->dsp_t1_va           = 0ULL;
                d->dsp_t1_cap          = 0u;
                d->dsp_t1_va40         = false;
                d->dsp_t1_dirty_poison = false;
                d->rope_t1_synced      = false;
            }
            if (!d->dsp_t1_buf) {
                if (q4_img_fastrpc_alloc_buf(d->rpc, need_t1, false,
                                             &d->dsp_t1_buf, &d->dsp_t1_fd,
                                             &d->dsp_t1_va, &d->dsp_t1_va40) == Q4_IMG_OK &&
                    d->dsp_t1_buf && d->dsp_t1_va != 0ULL && !d->dsp_t1_va40) {
                    d->dsp_t1_cap     = need_t1;
                    d->rope_t1_synced = false;
                } else {
                    if (d->dsp_t1_buf) {
                        q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_buf, d->dsp_t1_fd, need_t1, d->dsp_t1_va40);
                        d->dsp_t1_buf = NULL;
                    }
                    d->dsp_t1_failed = true;
                }
            }
            if (d->dsp_t1_buf) {
                uint8_t *t1 = (uint8_t *)d->dsp_t1_buf;
                memcpy(t1 + off_mi, mod_img, (size_t)6u * H * sizeof(float));
                memcpy(t1 + off_mt, mod_txt, (size_t)6u * H * sizeof(float));
                memcpy(t1 + off_ms, mod_sgl, (size_t)3u * H * sizeof(float));
                if (!d->rope_t1_synced) {
                    memcpy(t1 + off_cos, cos_tab, (size_t)n_tot * 64u * sizeof(float));
                    memcpy(t1 + off_sin, sin_tab, (size_t)n_tot * 64u * sizeof(float));
                    d->rope_t1_synced = true;
                }
                use_fused_dsp = true;
            }
        }
    }

    /* 4. Assemble joint [txt || img (|| refs)] directly into dsp_t1_buf (0 extra 18 MiB copy!) */
    float *x_all = NULL;
    float *x_dst = NULL;
    if (use_fused_dsp) {
        x_dst = (float *)((uint8_t *)d->dsp_t1_buf + off_x);
    } else {
        x_all = (float *)malloc((size_t)n_tot * H * sizeof(float));
        if (!x_all) {
            if (cur_io_mode != F2_IO_NONE) (void)f2_io_wait_ex(&d->io, NULL, NULL, NULL, NULL);
            free(mod_tmp);
            return Q4_IMG_ERR_OOM;
        }
        x_dst = x_all;
    }

    memcpy(x_dst, d->txt_proj, (size_t)n_txt * H * sizeof(float));
    {
        float *lat_hwc = (float *)malloc((size_t)n_img_target * FLUX2_DIT_IN_CH * sizeof(float));
        if (!lat_hwc) {
            if (cur_io_mode != F2_IO_NONE) (void)f2_io_wait_ex(&d->io, NULL, NULL, NULL, NULL);
            free(mod_tmp); free(x_all);
            return Q4_IMG_ERR_OOM;
        }
        for (uint32_t p = 0u; p < n_img_target; p++) {
            for (uint32_t c = 0u; c < FLUX2_DIT_IN_CH; c++) {
                lat_hwc[(size_t)p * FLUX2_DIT_IN_CH + c] = latents_128_chw[(size_t)c * n_img_target + p];
            }
        }
        q4_img_gemm_f32_mt(lat_hwc, d->img_in_w, NULL, x_dst + (size_t)n_txt * H,
                           n_img_target, H, FLUX2_DIT_IN_CH, H, false);
        free(lat_hwc);

        uint32_t off_r = n_txt + n_img_target;
        for (uint32_t r = 0u; r < d->n_refs; r++) {
            const uint32_t rt = d->refs[r].h * d->refs[r].w;
            memcpy(x_dst + (size_t)off_r * H, d->refs[r].tokens, (size_t)rt * H * sizeof(float));
            off_r += rt;
        }
    }
    d->glue_ms += (double)(q4_img_now_ns() - tg0) * 1e-6;

    /* 5. Stream & execute all 25 transformer blocks (Direct dma40 cache + ping-pong fallback!) */
    const uint32_t total_blks = FLUX2_DIT_N_DOUBLE + FLUX2_DIT_N_SINGLE;
    bool x_in_t1           = use_fused_dsp;
    bool x_dsp_resident    = false;
    bool rope_dsp_resident = false;

    if (!blk0_started) {
        rc = f2_start_block_prefetch(d, 0u, 0u, can_dma_cache, true, &cur_io_mode);
        if (rc != Q4_IMG_OK) {
            free(mod_tmp); free(x_all);
            return rc;
        }
    }

    for (uint32_t idx = 0u; idx < total_blks && rc == Q4_IMG_OK; idx++) {
        const uint32_t cur_slot = idx & 1u;
        const uint32_t nxt_slot = cur_slot ^ 1u;
        const bool     is_dbl   = (idx < FLUX2_DIT_N_DOUBLE);
        const uint64_t cur_off  = is_dbl ? d->dbl[idx].span_off   : d->sgl[idx - FLUX2_DIT_N_DOUBLE].span_off;
        const size_t   cur_b    = is_dbl ? d->dbl[idx].span_bytes : d->sgl[idx - FLUX2_DIT_N_DOUBLE].span_bytes;
        const int32_t  cur_cid  = is_dbl ? d->dbl[idx].cache_id   : d->sgl[idx - FLUX2_DIT_N_DOUBLE].cache_id;

        const flux2_slab_t *cur_slab = NULL;

        if (cur_io_mode == F2_IO_NONE) {
            /* Zero-copy cache hit in direct dma_cache[cur_cid] (Steps 1..3: 0.000 ms IO!) */
            cur_slab = &d->dma_cache[cur_cid];
        } else {
            const uint64_t tw0 = q4_img_now_ns();
            void   *ap = NULL;
            int32_t afd = -1;
            size_t  acap = 0u;
            bool    afail = false;
            const f2_blk_io_mode_t done_io_mode = cur_io_mode;
            rc = f2_io_wait_ex(&d->io, &ap, &afd, &acap, &afail);
            cur_io_mode = F2_IO_NONE;

            if (rc == Q4_IMG_OK) {
                if (done_io_mode == F2_IO_DMA_EXISTING) {
                    if (!d->dma_cache_loaded[cur_cid]) {
                        d->dma_cache_loaded[cur_cid] = true;
                        d->cached_blocks++;
                    }
                    cur_slab = &d->dma_cache[cur_cid];
                } else if (done_io_mode == F2_IO_DMA_ALLOC) {
                    if (!afail && ap && afd >= 0) {
                        /* DSP is idle right now: safe single-threaded map into cDSP ext_maps[]! */
                        uint64_t dva = 0ULL;
                        bool     d40 = false;
                        if (q4_img_fastrpc_map_dmabuf(d->rpc, ap, afd, acap, true, &dva, &d40) == Q4_IMG_OK &&
                            dva != 0ULL && d40) {
                            flux2_slab_t *ds = &d->dma_cache[cur_cid];
                            ds->host    = ap;
                            ds->fd      = afd;
                            ds->dsp_va  = dva;
                            ds->cap     = acap;
                            ds->is_va40 = true;
                            ds->mapped  = true;
                            d->dma40_active = true;
                            d->dma_cache_loaded[cur_cid] = true;
                            d->cache_bytes_used += (uint64_t)acap;
                            d->cached_blocks++;
                            f2_update_peak_staging(d);
                            cur_slab = ds;
                        } else {
                            /* VA40 map exhausted: copy already-read bytes into ping[cur_slot] (0 re-read!) */
                            if (dva != 0ULL) q4_img_fastrpc_free_buf(d->rpc, ap, afd, acap, d40);
                            d->dma_cache_exhausted = true;
                            rc = f2_slab_ensure(d, &d->ping[cur_slot], d->max_span_bytes);
                            if (rc == Q4_IMG_OK) {
                                if (dva == 0ULL) {
                                    f2_parallel_memcpy(d->ping[cur_slot].host, ap, cur_b);
                                    q4_img_fastrpc_sync_dmabuf_write(d->ping[cur_slot].fd);
                                    q4_img_fastrpc_free_host_dmabuf(d->rpc, ap, afd);
                                } else {
                                    rc = q4_img_file_read_direct(d->file, cur_off, d->ping[cur_slot].host, cur_b);
                                    if (rc == Q4_IMG_OK) q4_img_fastrpc_sync_dmabuf_write(d->ping[cur_slot].fd);
                                }
                                f2_update_peak_staging(d);
                                cur_slab = &d->ping[cur_slot];
                            } else if (dva == 0ULL) {
                                q4_img_fastrpc_free_host_dmabuf(d->rpc, ap, afd);
                            }
                        }
                    } else {
                        /* Background rpcmem_alloc2 hit ION limit: seamless fallback to ping[cur_slot]! */
                        d->dma_cache_exhausted = true;
                        rc = f2_slab_ensure(d, &d->ping[cur_slot], d->max_span_bytes);
                        if (rc == Q4_IMG_OK) {
                            f2_maybe_alloc_ram_cache(d, cur_cid, cur_b);
                            f2_update_peak_staging(d);
                            flux2_ram_slot_t *rs = &d->ram_cache[cur_cid];
                            if (rs->ptr) {
                                rc = q4_img_file_read_direct(d->file, cur_off, rs->ptr, cur_b);
                                if (rc == Q4_IMG_OK) {
                                    f2_parallel_memcpy(d->ping[cur_slot].host, rs->ptr, cur_b);
                                    q4_img_fastrpc_sync_dmabuf_write(d->ping[cur_slot].fd);
                                    rs->loaded = true;
                                }
                            } else {
                                rc = q4_img_file_read_direct(d->file, cur_off, d->ping[cur_slot].host, cur_b);
                                if (rc == Q4_IMG_OK) q4_img_fastrpc_sync_dmabuf_write(d->ping[cur_slot].fd);
                            }
                            cur_slab = &d->ping[cur_slot];
                        }
                    }
                } else {
                    if (d->ram_cache[cur_cid].ptr && !d->ram_cache[cur_cid].loaded) {
                        d->ram_cache[cur_cid].loaded = true;
                    }
                    cur_slab = &d->ping[cur_slot];
                }
            }
            d->io_ms += (double)(q4_img_now_ns() - tw0) * 1e-6;
            if (rc != Q4_IMG_OK || !cur_slab) break;
        }

        /* Overlap next block (alloc + O_DIRECT + sync) behind current block Hexagon compute!
         * Track launched mode in cur_io_mode immediately so ANY error/OOM break drains it (#120). */
        bool nxt_has_dsp_va = false;
        if (idx + 1u < total_blks) {
            f2_blk_io_mode_t nxt_io_mode = F2_IO_NONE;
            int prc = f2_start_block_prefetch(d, idx + 1u, nxt_slot, can_dma_cache, true, &nxt_io_mode);
            if (prc != Q4_IMG_OK) { rc = prc; break; }
            cur_io_mode = nxt_io_mode;
            const bool    nxt_is_dbl = ((idx + 1u) < FLUX2_DIT_N_DOUBLE);
            const int32_t nxt_cid    = nxt_is_dbl ? d->dbl[idx + 1u].cache_id
                                                  : d->sgl[idx + 1u - FLUX2_DIT_N_DOUBLE].cache_id;
            if ((cur_io_mode == F2_IO_NONE || cur_io_mode == F2_IO_DMA_EXISTING) &&
                nxt_cid >= 0 && d->dma_cache[nxt_cid].dsp_va != 0ULL) {
                nxt_has_dsp_va = true;
            } else if (cur_io_mode == F2_IO_PING && d->ping[nxt_slot].dsp_va != 0ULL) {
                nxt_has_dsp_va = true;
            }
        }
        const bool want_x_out_res = (idx + 1u < total_blks && nxt_has_dsp_va);

        const uint64_t tc0    = q4_img_now_ns();
        const uint8_t *s_host = (const uint8_t *)cur_slab->host;
        const uint64_t s_va   = cur_slab->dsp_va;
        const bool     s_va40 = cur_slab->is_va40;

        bool blk_done_fused = false;
        if (is_dbl) {
            const flux2_dbl_idx_t *db = &d->dbl[idx];
            if (x_in_t1 && d->dsp_t1_buf && s_va != 0ULL) {
                uint8_t *t1 = (uint8_t *)d->dsp_t1_buf;
                f2_unpack_norm(d->file, db->span_off, s_host, db->img_q_norm, (float *)(t1 + off_iqn));
                f2_unpack_norm(d->file, db->span_off, s_host, db->img_k_norm, (float *)(t1 + off_ikn));
                f2_unpack_norm(d->file, db->span_off, s_host, db->txt_q_norm, (float *)(t1 + off_tqn));
                f2_unpack_norm(d->file, db->span_off, s_host, db->txt_k_norm, (float *)(t1 + off_tkn));

                q4_img_double_block_params_t dp;
                memset(&dp, 0, sizeof(dp));
                dp.txt_va        = d->dsp_t1_va + off_x;
                dp.img_va        = d->dsp_t1_va + off_x + (uint64_t)((size_t)n_txt * H * sizeof(float));
                dp.mod_img_va    = d->dsp_t1_va + off_mi;
                dp.mod_txt_va    = d->dsp_t1_va + off_mt;
                dp.cos_va        = d->dsp_t1_va + off_cos;
                dp.sin_va        = d->dsp_t1_va + off_sin;
                dp.img_q_norm_va = d->dsp_t1_va + off_iqn;
                dp.img_k_norm_va = d->dsp_t1_va + off_ikn;
                dp.txt_q_norm_va = d->dsp_t1_va + off_tqn;
                dp.txt_k_norm_va = d->dsp_t1_va + off_tkn;
                dp.scratch_va    = d->dsp_t1_va + off_scr;
                dp.scratch_bytes = (uint64_t)scr_bytes;
                dp.n_img         = n_img_all;
                dp.n_txt         = n_txt;
                dp.hidden_size   = H;
                dp.mlp_dim       = M;
                dp.n_heads       = FLUX2_DIT_HEADS;
                dp.head_dim      = FLUX2_DIT_HEAD_DIM;
                dp.norm_eps      = eps;
                dp.flags         = IMG_ATTN_FLAG_SAGE_INT8_QK |
                                   (x_dsp_resident    ? Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT  : 0u) |
                                   (want_x_out_res    ? Q4_IMG_BLK_FLAG_X_OUT_DSP_RESIDENT : 0u) |
                                   (rope_dsp_resident ? Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT  : 0u);

                f2_fill_wref(&d->file->tensors[db->img_qkv],      s_va + (d->file->tensors[db->img_qkv].file_offset      - db->span_off), s_va40, &dp.w_img_qkv);
                f2_fill_wref(&d->file->tensors[db->img_proj],     s_va + (d->file->tensors[db->img_proj].file_offset     - db->span_off), s_va40, &dp.w_img_proj);
                f2_fill_wref(&d->file->tensors[db->img_mlp_up],   s_va + (d->file->tensors[db->img_mlp_up].file_offset   - db->span_off), s_va40, &dp.w_img_mlp_up);
                f2_fill_wref(&d->file->tensors[db->img_mlp_down], s_va + (d->file->tensors[db->img_mlp_down].file_offset - db->span_off), s_va40, &dp.w_img_mlp_down);
                f2_fill_wref(&d->file->tensors[db->txt_qkv],      s_va + (d->file->tensors[db->txt_qkv].file_offset      - db->span_off), s_va40, &dp.w_txt_qkv);
                f2_fill_wref(&d->file->tensors[db->txt_proj],     s_va + (d->file->tensors[db->txt_proj].file_offset     - db->span_off), s_va40, &dp.w_txt_proj);
                f2_fill_wref(&d->file->tensors[db->txt_mlp_up],   s_va + (d->file->tensors[db->txt_mlp_up].file_offset   - db->span_off), s_va40, &dp.w_txt_mlp_up);
                f2_fill_wref(&d->file->tensors[db->txt_mlp_down], s_va + (d->file->tensors[db->txt_mlp_down].file_offset - db->span_off), s_va40, &dp.w_txt_mlp_down);

                uint64_t pc = 0ULL;
                int drc = q4_img_fastrpc_double_block(d->rpc, &dp, &pc);
                if (drc == Q4_IMG_OK) {
                    if (io_pcycles) *io_pcycles += pc;
                    x_dsp_resident    = want_x_out_res;
                    rope_dsp_resident = true;
                    blk_done_fused    = true;
                } else if (drc == Q4_IMG_ERR_PREEMPTED || drc == Q4_IMG_ERR_YIELDED) {
                    /* Leave x_dsp_resident intact for post-loop flush in case host short-circuited! */
                    rc = drc;
                    blk_done_fused = true;
                } else {
                    rope_dsp_resident = false;
                }
            }
            if (!blk_done_fused) {
                if (x_in_t1) {
                    if (x_dsp_resident) {
                        if (q4_img_fastrpc_flush_dsp_l2_f32(d->rpc, d->dsp_t1_va + off_x, n_tot, H) != Q4_IMG_OK) {
                            d->dsp_t1_dirty_poison = true;
                            x_dsp_resident = false;
                            rc = Q4_IMG_ERR_DSP;
                            d->dsp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                            break;
                        }
                        x_dsp_resident = false;
                    }
                    if (!x_all) x_all = (float *)malloc((size_t)n_tot * H * sizeof(float));
                    if (!x_all) { rc = Q4_IMG_ERR_OOM; break; }
                    memcpy(x_all, (const uint8_t *)d->dsp_t1_buf + off_x, (size_t)n_tot * H * sizeof(float));
                    x_in_t1           = false;
                    rope_dsp_resident = false;
                }
                rc = f2_run_double_block_fallback(d, db, s_host, s_va, s_va40,
                                                  x_all, n_txt,
                                                  x_all + (size_t)n_txt * H, n_img_all,
                                                  mod_txt, mod_img, cos_tab, sin_tab, eps, io_pcycles);
            }
        } else {
            const flux2_sgl_idx_t *sb = &d->sgl[idx - FLUX2_DIT_N_DOUBLE];
            if (x_in_t1 && d->dsp_t1_buf && s_va != 0ULL) {
                uint8_t *t1 = (uint8_t *)d->dsp_t1_buf;
                f2_unpack_norm(d->file, sb->span_off, s_host, sb->q_norm, (float *)(t1 + off_iqn));
                f2_unpack_norm(d->file, sb->span_off, s_host, sb->k_norm, (float *)(t1 + off_ikn));

                q4_img_single_block_params_t sp;
                memset(&sp, 0, sizeof(sp));
                sp.x_va          = d->dsp_t1_va + off_x;
                sp.mod_va        = d->dsp_t1_va + off_ms;
                sp.cos_va        = d->dsp_t1_va + off_cos;
                sp.sin_va        = d->dsp_t1_va + off_sin;
                sp.q_norm_va     = d->dsp_t1_va + off_iqn;
                sp.k_norm_va     = d->dsp_t1_va + off_ikn;
                sp.scratch_va    = d->dsp_t1_va + off_scr;
                sp.scratch_bytes = (uint64_t)scr_bytes;
                sp.n_tot         = n_tot;
                sp.hidden_size   = H;
                sp.mlp_dim       = M;
                sp.n_heads       = FLUX2_DIT_HEADS;
                sp.head_dim      = FLUX2_DIT_HEAD_DIM;
                sp.attn_mode     = Q4_IMG_ATTN_FULL;
                sp.norm_eps      = eps;
                sp.flags         = IMG_ATTN_FLAG_SAGE_INT8_QK |
                                   (x_dsp_resident    ? Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT  : 0u) |
                                   (want_x_out_res    ? Q4_IMG_BLK_FLAG_X_OUT_DSP_RESIDENT : 0u) |
                                   (rope_dsp_resident ? Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT  : 0u);

                f2_fill_wref(&d->file->tensors[sb->linear1], s_va + (d->file->tensors[sb->linear1].file_offset - sb->span_off), s_va40, &sp.w_linear1);
                f2_fill_wref(&d->file->tensors[sb->linear2], s_va + (d->file->tensors[sb->linear2].file_offset - sb->span_off), s_va40, &sp.w_linear2);

                uint64_t pc = 0ULL;
                int src_rc = q4_img_fastrpc_single_block(d->rpc, &sp, &pc);
                if (src_rc == Q4_IMG_OK) {
                    if (io_pcycles) *io_pcycles += pc;
                    x_dsp_resident    = want_x_out_res;
                    rope_dsp_resident = true;
                    blk_done_fused    = true;
                } else if (src_rc == Q4_IMG_ERR_PREEMPTED || src_rc == Q4_IMG_ERR_YIELDED) {
                    /* Leave x_dsp_resident intact for post-loop flush in case host short-circuited! */
                    rc = src_rc;
                    blk_done_fused = true;
                } else {
                    rope_dsp_resident = false;
                }
            }
            if (!blk_done_fused) {
                if (x_in_t1) {
                    if (x_dsp_resident) {
                        if (q4_img_fastrpc_flush_dsp_l2_f32(d->rpc, d->dsp_t1_va + off_x, n_tot, H) != Q4_IMG_OK) {
                            d->dsp_t1_dirty_poison = true;
                            x_dsp_resident = false;
                            rc = Q4_IMG_ERR_DSP;
                            d->dsp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                            break;
                        }
                        x_dsp_resident = false;
                    }
                    if (!x_all) x_all = (float *)malloc((size_t)n_tot * H * sizeof(float));
                    if (!x_all) { rc = Q4_IMG_ERR_OOM; break; }
                    memcpy(x_all, (const uint8_t *)d->dsp_t1_buf + off_x, (size_t)n_tot * H * sizeof(float));
                    x_in_t1           = false;
                    rope_dsp_resident = false;
                }
                rc = f2_run_single_block_fallback(d, sb, s_host, s_va, s_va40,
                                                  x_all, n_tot, mod_sgl, cos_tab, sin_tab, eps, io_pcycles);
            }
        }
        d->dsp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
    }

    if (cur_io_mode != F2_IO_NONE) {
        (void)f2_io_wait_ex(&d->io, NULL, NULL, NULL, NULL);
        cur_io_mode = F2_IO_NONE;
    }

    /* Drain any DSP-resident L2 lines left by an early break (IO/prefetch error, OOM, preempt,
     * yield) before persistent dsp_t1_buf can be reused on the next step (NG-QURT-DCINVA-FLUSH). */
    if (x_dsp_resident && d->dsp_t1_buf) {
        if (q4_img_fastrpc_flush_dsp_l2_f32(d->rpc, d->dsp_t1_va + off_x, n_tot, H) != Q4_IMG_OK) {
            d->dsp_t1_dirty_poison = true;
            if (rc == Q4_IMG_OK) rc = Q4_IMG_ERR_DSP;
        }
    }
    if (d->dsp_t1_dirty_poison && d->dsp_t1_buf) {
        q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_buf, d->dsp_t1_fd, d->dsp_t1_cap, d->dsp_t1_va40);
        d->dsp_t1_buf          = NULL;
        d->dsp_t1_fd           = -1;
        d->dsp_t1_va           = 0ULL;
        d->dsp_t1_cap          = 0u;
        d->dsp_t1_va40         = false;
        d->dsp_t1_dirty_poison = false;
        d->rope_t1_synced      = false;
    }

    /* 6. Pull target image tokens [n_txt .. n_txt + n_img_target - 1] -> AdaLNContinuous -> proj_out */
    if (rc == Q4_IMG_OK) {
        const uint64_t tf0 = q4_img_now_ns();
        const float *h_img = x_in_t1
                           ? ((const float *)((const uint8_t *)d->dsp_t1_buf + off_x) + (size_t)n_txt * H)
                           : (x_all + (size_t)n_txt * H);
        float *h_norm = (float *)malloc((size_t)n_img_target * H * sizeof(float));
        float *v_hwc  = (float *)malloc((size_t)n_img_target * FLUX2_DIT_IN_CH * sizeof(float));
        if (!h_norm || !v_hwc) {
            free(h_norm); free(v_hwc);
            rc = Q4_IMG_ERR_OOM;
        } else {
            q4_img_flux2_adaln_continuous_f32(h_img, mod_out, h_norm, n_img_target, H, eps);
            q4_img_gemm_f32_mt(h_norm, d->final_lin_w, NULL, v_hwc,
                               n_img_target, FLUX2_DIT_IN_CH, H, FLUX2_DIT_IN_CH, false);
            for (uint32_t p = 0u; p < n_img_target; p++) {
                for (uint32_t c = 0u; c < FLUX2_DIT_IN_CH; c++) {
                    out_vpred_128_chw[(size_t)c * n_img_target + p] = v_hwc[(size_t)p * FLUX2_DIT_IN_CH + c];
                }
            }
            free(h_norm);
            free(v_hwc);
        }
        d->glue_ms += (double)(q4_img_now_ns() - tf0) * 1e-6;
    }

    free(mod_tmp);
    free(x_all);
    return rc;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
